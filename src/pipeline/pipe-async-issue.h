#pragma once

// WP_ASYNC_ISSUE_GPU=1 (default OFF): host half of GGML_OP_WP_ISSUE_PUBLISH.
//
// The GPU publishes one epoch per remote issue into a host-mapped ready word (ctrl->pad[1]). This poller runs on
// its own thread, never on the graph thread, and turns each newly seen epoch into one call of the consume handler.
// The handler must not throw; if it does, the poller latches a failure and zero-publishes that epoch so the
// device-side WAIT_ADD spin is released. The poller never touches a GPU.
//
// Protocol per lane (one lane = one (layer, group) issue):
//   device: ring[ids, wts, packed] <- inputs (depth 1), then ready <- epoch = ++dev_seq (ctrl->expect = epoch first)
//   host:   sees ready == consumed + 1 -> consume(lane, epoch) -> consumed = epoch
//   depth 1 is safe because publish(e+1) is stream-ordered after wait(e), and wait(e) completes only after the
//   consume for e has copied the ring out (the consume's last step enqueues the fold that publishes flag = e).
//
// abort_outstanding() parks the poller and zero-publishes every epoch in (consumed, ready]. Callers invoke it only
// after the previous graph's device work has synchronized, so no new epoch can appear while parked.
//
// wait_caught_up() is the non-parking join: it only observes (ready, consumed mirror, inside flag) and never zeroes.

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace pipe_async_issue {

struct lane {
    const uint64_t * ready = nullptr;   // host-mapped; the device release-stores the epoch here
    uint64_t         consumed = 0;      // poller-owned; read/written only by the poller or while parked
    void *           user = nullptr;    // owner data, passed back untouched
};

class poller {
public:
    using lane_handler = std::function<void(size_t lane_index, uint64_t epoch)>;
    using fail_handler = std::function<void(const char * message)>;

    poller() = default;
    ~poller();
    poller(const poller &) = delete;
    poller & operator=(const poller &) = delete;

    // Only before start(). Returns the lane index.
    size_t add_lane(const lane & l);
    // Starts the thread. poll_us is the idle sleep between scans (WP_ASYNC_ISSUE_POLL_US, default 50).
    void start(lane_handler consume, lane_handler zero, fail_handler fail, int poll_us);
    void stop() noexcept;
    // Parks the poller, zero-publishes (consumed, ready] for every lane, then resumes it.
    void abort_outstanding() noexcept;
    // Quiescence join (graph thread, only after the device work of the step synchronized, so ready is final). Returns true
    // when every lane has consumed == ready and no consume/zero handler is running. Waits at most timeout_ms. Never parks,
    // never zero-publishes. max_lag receives the largest ready - consumed seen while waiting (0 = caught up at once).
    bool wait_caught_up(int timeout_ms, uint64_t * max_lag) noexcept;
    bool running() const noexcept { return thread_.joinable(); }
    // Diagnostics (relaxed): jobs consumed, ns idle waiting for a ready word, ns inside the consume handler.
    uint64_t jobs() const noexcept { return jobs_.load(std::memory_order_relaxed); }
    uint64_t wait_ns() const noexcept { return wait_ns_.load(std::memory_order_relaxed); }
    uint64_t handler_ns() const noexcept { return handler_ns_.load(std::memory_order_relaxed); }
    lane & at(size_t index) { return lanes_[index]; }

    // WP_ASYNC_GATE_DIAG: enables the state below. Call before start(); off by default (no cost on the hot path).
    void set_diag(bool on) noexcept { diag_ = on; }
    // What the poller is doing now (relaxed reads, any thread). state: 0 scanning/idle, 1 consume, 2 zero, 3 parked.
    struct diag_state {
        int      state = 0;
        uint64_t since_ns = 0;     // steady-clock ns when the current state began
        size_t   lane = 0;         // lane of the current consume/zero (states 1 and 2)
        uint64_t epoch = 0;        // epoch of the current consume/zero (states 1 and 2)
        uint64_t queue_depth = 0;  // published-but-unconsumed epochs over all lanes, at the last scan
    };
    diag_state diag() const noexcept;
    // The last (up to 16) completed consume/zero calls, oldest first. kind: 1 consume, 2 zero.
    struct diag_entry {
        size_t   lane = 0;
        uint64_t epoch = 0;
        uint64_t t0_ns = 0;
        uint64_t t1_ns = 0;
        int      kind = 0;
    };
    std::vector<diag_entry> diag_recent() const;

private:
    void run();
    void diag_set_state(int state, size_t lane, uint64_t epoch) noexcept;
    void diag_push(size_t lane, uint64_t epoch, uint64_t t0_ns, int kind);

    std::vector<lane> lanes_;
    bool              diag_ = false;
    std::atomic<int>      dstate_{ 0 };
    std::atomic<uint64_t> dsince_ns_{ 0 };
    std::atomic<size_t>   dlane_{ 0 };
    std::atomic<uint64_t> depoch_{ 0 };
    std::atomic<uint64_t> dqueue_{ 0 };
    mutable std::mutex    dmu_;
    std::vector<diag_entry> dring_;   // fixed 16 entries, dring_pos_ = total pushed
    uint64_t              dring_pos_ = 0;
    lane_handler      consume_;
    lane_handler      zero_;
    fail_handler      fail_;
    int               poll_us_ = 50;
    std::thread       thread_;
    std::mutex        mu_;
    std::condition_variable cv_;
    bool              stop_ = false;
    bool              paused_ = false;
    bool              idle_ = false;
    std::atomic<uint64_t> jobs_{0};
    std::atomic<uint64_t> wait_ns_{0};
    std::atomic<uint64_t> handler_ns_{0};
    // wait_caught_up state. inside_: a consume or zero handler is running (or about to, for the lane being scanned).
    // consumed_pub_: atomic mirror of lane::consumed (one per lane, allocated in start()); the poller stores it after
    // every change, so the graph thread never reads the poller-owned plain field.
    std::atomic<bool>        inside_{ false };
    std::atomic<uint64_t> * consumed_pub_ = nullptr;
};

}  // namespace pipe_async_issue
