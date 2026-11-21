#include "pipe-async-issue.h"

#include <algorithm>
#include <chrono>
#include <exception>
#include <mutex>

namespace pipe_async_issue {

poller::~poller() {
    stop();
    delete[] consumed_pub_;
}

size_t poller::add_lane(const lane & l) {
    lanes_.push_back(l);
    return lanes_.size() - 1;
}

void poller::start(lane_handler consume, lane_handler zero, fail_handler fail, int poll_us) {
    if (thread_.joinable()) {
        return;
    }
    consume_ = std::move(consume);
    zero_    = std::move(zero);
    fail_    = std::move(fail);
    poll_us_ = poll_us > 0 ? poll_us : 50;
    // consumed_pub_ mirrors lane::consumed for wait_caught_up. Sized to the lanes (added only before start()).
    delete[] consumed_pub_;
    consumed_pub_ = new std::atomic<uint64_t>[lanes_.size()];
    for (size_t i = 0; i < lanes_.size(); ++i) {
        consumed_pub_[i].store(lanes_[i].consumed, std::memory_order_release);
    }
    {
        std::lock_guard<std::mutex> lock(mu_);
        stop_   = false;
        paused_ = false;
        idle_   = false;
    }
    thread_ = std::thread([this] { run(); });
}

void poller::stop() noexcept {
    try {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (thread_.joinable()) {
            thread_.join();
        }
    } catch (...) {
    }
}

static uint64_t diag_now_ns() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

void poller::diag_set_state(int state, size_t lane, uint64_t epoch) noexcept {
    if (!diag_) {
        return;
    }
    dlane_.store(lane, std::memory_order_relaxed);
    depoch_.store(epoch, std::memory_order_relaxed);
    dsince_ns_.store(diag_now_ns(), std::memory_order_relaxed);
    dstate_.store(state, std::memory_order_relaxed);
}

void poller::diag_push(size_t lane, uint64_t epoch, uint64_t t0_ns, int kind) {
    if (!diag_) {
        return;
    }
    diag_entry e;
    e.lane  = lane;
    e.epoch = epoch;
    e.t0_ns = t0_ns;
    e.t1_ns = diag_now_ns();
    e.kind  = kind;
    std::lock_guard<std::mutex> lock(dmu_);
    if (dring_.size() < 16) {
        dring_.push_back(e);
    } else {
        dring_[dring_pos_ % 16] = e;
    }
    ++dring_pos_;
}

poller::diag_state poller::diag() const noexcept {
    diag_state d;
    d.state       = dstate_.load(std::memory_order_relaxed);
    d.since_ns    = dsince_ns_.load(std::memory_order_relaxed);
    d.lane        = dlane_.load(std::memory_order_relaxed);
    d.epoch       = depoch_.load(std::memory_order_relaxed);
    d.queue_depth = dqueue_.load(std::memory_order_relaxed);
    return d;
}

std::vector<poller::diag_entry> poller::diag_recent() const {
    std::lock_guard<std::mutex> lock(dmu_);
    std::vector<diag_entry> out;
    const size_t n = dring_.size();
    const uint64_t first = dring_pos_ > n ? dring_pos_ - n : 0;
    for (uint64_t k = first; k < dring_pos_; ++k) {
        out.push_back(dring_[k % 16]);
    }
    return out;
}

void poller::run() {
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(mu_);
            if (stop_) {
                return;
            }
            if (paused_) {
                diag_set_state(3, 0, 0);
                idle_ = true;
                cv_.notify_all();
                cv_.wait(lock, [this] { return !paused_ || stop_; });
                idle_ = false;
                continue;
            }
        }
        if (diag_) {
            uint64_t depth = 0;
            for (size_t i = 0; i < lanes_.size(); ++i) {
                const uint64_t r = __atomic_load_n(lanes_[i].ready, __ATOMIC_ACQUIRE);
                if (r > lanes_[i].consumed) {
                    depth += r - lanes_[i].consumed;
                }
            }
            dqueue_.store(depth, std::memory_order_relaxed);
        }
        diag_set_state(0, 0, 0);
        bool any = false;
        for (size_t i = 0; i < lanes_.size(); ++i) {
            lane & L = lanes_[i];
            const uint64_t ready = __atomic_load_n(L.ready, __ATOMIC_ACQUIRE);
            if (ready == L.consumed) {
                continue;
            }
            any = true;
            // wait_caught_up: set before any handler call of this lane (including the zero loop), cleared after the last.
            inside_.store(true, std::memory_order_seq_cst);
            if (ready < L.consumed) {
                // The device counter went backwards: a reset we did not order. Latch and resynchronize.
                fail_("async issue: ready epoch moved backwards");
                L.consumed = ready;
                consumed_pub_[i].store(L.consumed, std::memory_order_release);
                inside_.store(false, std::memory_order_seq_cst);
                continue;
            }
            if (ready != L.consumed + 1) {
                // Epochs in between were published but never seen: release their waits, then latch.
                fail_("async issue: epoch skipped");
                diag_set_state(2, i, L.consumed + 1);
                for (uint64_t e = L.consumed + 1; e < ready; ++e) {
                    const uint64_t t0 = diag_ ? diag_now_ns() : 0;
                    zero_(i, e);
                    diag_push(i, e, t0, 2);
                }
            }
            // Mark the epoch taken before the consume: once consume returns, its fold owns the publish. An abort
            // cannot run in between (it parks this thread first), so it never zero-publishes a taken epoch.
            L.consumed = ready;
            consumed_pub_[i].store(L.consumed, std::memory_order_release);
            diag_set_state(1, i, ready);
            const uint64_t diag_t0 = diag_ ? diag_now_ns() : 0;
            const auto t0 = std::chrono::steady_clock::now();
            try {
                consume_(i, ready);
            } catch (const std::exception & error) {
                fail_(error.what());
                zero_(i, ready);
            } catch (...) {
                fail_("async issue: unknown exception");
                zero_(i, ready);
            }
            handler_ns_.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0).count(), std::memory_order_relaxed);
            jobs_.fetch_add(1, std::memory_order_relaxed);
            diag_push(i, ready, diag_t0, 1);
            diag_set_state(0, 0, 0);
            inside_.store(false, std::memory_order_seq_cst);
        }
        if (!any) {
            const auto t0 = std::chrono::steady_clock::now();
            std::this_thread::sleep_for(std::chrono::microseconds(poll_us_));
            wait_ns_.fetch_add((uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0).count(), std::memory_order_relaxed);
        }
    }
}

void poller::abort_outstanding() noexcept {
    const bool threaded = thread_.joinable();
    if (threaded) {
        std::unique_lock<std::mutex> lock(mu_);
        paused_ = true;
        cv_.notify_all();
        cv_.wait(lock, [this] { return idle_ || stop_; });
    }
    for (size_t i = 0; i < lanes_.size(); ++i) {
        lane & L = lanes_[i];
        const uint64_t ready = __atomic_load_n(L.ready, __ATOMIC_ACQUIRE);
        for (uint64_t e = L.consumed + 1; e <= ready && e != 0; ++e) {
            try {
                zero_(i, e);
            } catch (...) {
            }
        }
        if (ready > L.consumed) {
            L.consumed = ready;
        }
        if (consumed_pub_ != nullptr) {
            consumed_pub_[i].store(L.consumed, std::memory_order_release);
        }
    }
    if (threaded) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            paused_ = false;
        }
        cv_.notify_all();
    }
}

bool poller::wait_caught_up(int timeout_ms, uint64_t * max_lag) noexcept {
    if (max_lag != nullptr) {
        *max_lag = 0;
    }
    // Without a running poller no lane can progress: the plain consumed fields are then final, and any lag is real.
    const bool running = consumed_pub_ != nullptr && thread_.joinable();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms > 0 ? timeout_ms : 0);
    for (;;) {
        // Order: all mirrors first (acquire), inside_ last (seq_cst). The poller sets inside_ = true before it stores a lane's
        // mirror, so a reader that sees the mirror at ready also sees inside_ true until that handler ends (or a later false).
        uint64_t lag = 0;
        bool lanes_caught = true;
        for (size_t i = 0; i < lanes_.size(); ++i) {
            const uint64_t ready = __atomic_load_n(lanes_[i].ready, __ATOMIC_ACQUIRE);
            const uint64_t seen  = running ? consumed_pub_[i].load(std::memory_order_acquire) : lanes_[i].consumed;
            if (ready > seen) {
                lanes_caught = false;
                lag = std::max(lag, ready - seen);
            }
        }
        const bool handling = running && inside_.load(std::memory_order_seq_cst);
        if (max_lag != nullptr && lag > *max_lag) {
            *max_lag = lag;
        }
        if (lanes_caught && !handling) {
            return true;
        }
        if (!running || std::chrono::steady_clock::now() >= deadline) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
}

}  // namespace pipe_async_issue
