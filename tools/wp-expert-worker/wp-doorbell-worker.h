// WP_DOORBELL worker side (step 4). Design: ~/scratch/decode/struct/doorbell_integ_notes.txt (sections 3-5),
// API: ~/scratch/decode/struct/doorbell_api.txt, notes: ~/scratch/decode/struct/doorbell_worker_notes.txt.
//
// Shape of the path (only after PIPE_EXPERT_DOORBELL_ATTACH was accepted on this connection):
//   * WpDoorbellRunner owns one thread. It spins over the registered wait ctrls (round-robin), detects a new
//     request by ctrl->expect > last_seen (acquire), copies the request out of the ring, rebuilds the BEGIN
//     payload (routing from ring ids + wts + the worker's owned-expert set) and the ACTS payload (the ring's
//     packed bytes, phantom rows zeroed), and queues them. It never runs compute.
//   * The connection thread (serve_connection) keeps ownership of ALL compute. It takes the queued request as a
//     synthetic BEGIN frame followed by a synthetic ACTS frame, so the existing handler body (park gate,
//     gpu_lock, stream dispatch, stats) runs unchanged. Its PARTIAL response is written into the slot's
//     WAIT_DATA block, then ctrl->flag is release-stored = expect (WAIT_ADD observes it on the GPU).
//
// Everything in this header is inert unless a connection attaches a doorbell segment.

#pragma once

#include "ggml.h"
#include "pipe-doorbell.h"
#include "pipe-protocol.h"

#include <poll.h>
#include <sys/eventfd.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

static inline void wp_doorbell_cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

static inline int wp_doorbell_spin_ms() {
    const char * e = std::getenv("WP_DOORBELL_SPIN_MS");
    const long v = (e != nullptr && e[0] != '\0') ? std::strtol(e, nullptr, 10) : 2000L;
    return v > 0 ? (int) v : 2000;
}

// One lane: the wait ctrl the GPU spins on, the response rows, and the request inputs written by the publish op.
// Layout (token-major, matching the ggml tensors the publish op copies):
//   packed [cap x row_bytes] bytes, ids [cap x k] i32, wts [cap x k] f32, valid [cap] u8 (1 = real row).
struct WpDoorbellEntry {
    int32_t          layer     = -1;
    uint32_t         group     = 0;
    uint32_t         ring      = 0;
    ggml_wait_ctrl * ctrl      = nullptr;
    float *          data      = nullptr;   // f32 [cap x n_embd] response rows (WAIT_DATA)
    uint8_t *        packed    = nullptr;
    int32_t *        ids       = nullptr;
    float *          wts       = nullptr;
    uint8_t *        valid     = nullptr;
    uint32_t         cap       = 0;
    uint32_t         k         = 0;
    size_t           row_bytes = 0;
    uint64_t         last_seen = 0;
};

// The request's layer comes from the tag->layer table: the one OPAQUE block (layer=-1, group=0, ring_index=0),
// 4096 x int32. Entry [tag-1] = MoE layer of the publish carrying tag pad[3] (1-based). Read after ready (acquire).
static inline constexpr uint32_t kWpDoorbellTagKind = PIPE_DOORBELL_KIND_OPAQUE;

// A detected request, fully copied out of the ring. begin/acts are the exact payloads the existing frame
// decoders consume (PIPE_EXPERT_DISPATCH_BEGIN and PIPE_EXPERT_DISPATCH_ACTS).
struct WpDoorbellRequest {
    WpDoorbellEntry *    entry    = nullptr;
    uint64_t             expect   = 0;   // the request seq (= ctrl->pad[1], ready); the response flag is this value
    uint32_t             n_tokens = 0;
    int32_t              layer    = -1;
    std::vector<uint8_t> valid;          // per-row valid mask copied from the ring (n_tokens bytes)
    std::vector<uint8_t> begin_payload;
    std::vector<uint8_t> acts_payload;
    // WP_DOORBELL_STATS only (0 otherwise): steady_clock ns when the runner saw the ready word, and when the request
    // was handed to the compute side (pipeline push, or direct-path pop).
    uint64_t             t_detect_ns  = 0;
    uint64_t             t_enqueue_ns = 0;
};

// WP_DOORBELL_TRACE=1: per-request trace lines for the first WP_DOORBELL_TRACE_N (default 6) requests on a
// connection. Doorbell and socket paths print the same fields so the two runs can be diffed line by line.
static inline bool wp_doorbell_trace_on() {
    static const bool on = [] {
        const char * e = std::getenv("WP_DOORBELL_TRACE");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

static inline uint32_t wp_doorbell_trace_budget() {
    static const uint32_t n = [] {
        const char * e = std::getenv("WP_DOORBELL_TRACE_N");
        const long v = (e != nullptr && e[0] != '\0') ? std::strtol(e, nullptr, 10) : 6L;
        return v > 0 ? (uint32_t) v : 6u;
    }();
    return n;
}

// WP_DOORBELL_SERIAL=1: A/B switch back to the pre-pipelining-fix behaviour. Two things change together when it is off:
// the pipelined reader may queue up to 2 items per attached lane ahead of compute (default: 2 + 2*lanes, capped), and
// write_partial() computes the response checksum only when WP_DOORBELL_TRACE is on (serial: always). Default off.
static inline bool wp_doorbell_serial_on() {
    static const bool on = [] {
        const char * e = std::getenv("WP_DOORBELL_SERIAL");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

// WP_DOORBELL_STATS=1 (default off, read once): stall diagnostics. Off = one bool check per call site, no clock reads.
// Two periodic lines on stderr every 2 s: "WPDBG-STALL runner" (detect side, runner thread) and "WPDBG-STALL compute"
// (pipeline/compute side, compute thread). Both threads own their counters, so there are no atomics here.
static inline bool wp_doorbell_stats_on() {
    static const bool on = [] {
        const char * e = std::getenv("WP_DOORBELL_STATS");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

static inline uint64_t wp_doorbell_now_ns() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

static constexpr uint64_t kWpDoorbellStatsWindowNs = 2000000000ull;

// Count, sum and max of one interval, in ns. Reset at every log line.
struct WpDoorbellMetric {
    uint64_t n   = 0;
    uint64_t sum = 0;
    uint64_t max = 0;
    void add(uint64_t v) {
        ++n;
        sum += v;
        if (v > max) {
            max = v;
        }
    }
    double mean_us() const { return n ? (double) sum / (double) n * 1e-3 : 0.0; }
    double max_us()  const { return (double) max * 1e-3; }
};

// Runner-thread counters (the runner is the only writer).
struct WpDoorbellRunnerStats {
    WpDoorbellMetric gap;           // ns between consecutive detected requests (any lane); no GPU timestamp exists
    uint64_t         n_detect    = 0;
    uint64_t         n_empty     = 0;   // requests with no owned expert (answered as zero, not queued)
    uint64_t         n_failed    = 0;   // runner-side request errors (lane failed)
    uint64_t         n_polls     = 0;   // coarse 100 us polls (runner not armed)
    uint64_t         n_spin_to_poll = 0; // armed -> coarse poll transitions (spin budget exhausted)
    uint64_t         last_detect_ns = 0;
    uint64_t         last_log_ns    = 0;
};

// Compute-thread stats. Per request: detect->enqueue (detect to pipeline push, or to direct pop), enqueue->compute start
// (queue wait), compute (BEGIN pop -> response handed to write_partial), end->flag (write_partial copy + flag store).
struct WpDoorbellStats {
    static constexpr size_t kWorst = 5;
    struct Worst {
        uint64_t total_ns = 0;   // detect -> flag
        uint64_t req      = 0;   // per-connection request index
        int32_t  layer    = -1;
        uint32_t group    = 0;
        uint32_t ring     = 0;   // lane
        uint32_t n_tokens = 0;
        uint64_t detect_enqueue_ns = 0;
        uint64_t enqueue_start_ns  = 0;
        uint64_t compute_ns        = 0;
    };
    WpDoorbellMetric detect_enqueue;
    WpDoorbellMetric enqueue_start;
    WpDoorbellMetric compute;
    WpDoorbellMetric end_flag;
    WpDoorbellMetric total;
    uint64_t         n_req      = 0;
    uint64_t         n_failed   = 0;
    uint64_t         req_index  = 0;
    uint64_t         last_log_ns = 0;
    Worst            worst[kWorst];

    // Called by write_partial after the flag store. t_start = BEGIN pop; t_end = write_partial entry; t_flag = after flag.
    void record(const WpDoorbellRequest & r, uint64_t t_start, uint64_t t_end, uint64_t t_flag) {
        const uint64_t idx = req_index++;
        const uint64_t de  = r.t_enqueue_ns > r.t_detect_ns ? r.t_enqueue_ns - r.t_detect_ns : 0;
        const uint64_t es  = t_start > r.t_enqueue_ns ? t_start - r.t_enqueue_ns : 0;
        const uint64_t cp  = t_end > t_start ? t_end - t_start : 0;
        const uint64_t ef  = t_flag > t_end ? t_flag - t_end : 0;
        const uint64_t tot = t_flag > r.t_detect_ns ? t_flag - r.t_detect_ns : 0;
        detect_enqueue.add(de);
        enqueue_start.add(es);
        compute.add(cp);
        end_flag.add(ef);
        total.add(tot);
        ++n_req;
        // Keep the kWorst slowest requests of the window (insertion into a sorted array; kWorst is tiny).
        Worst w;
        w.total_ns = tot;
        w.req      = idx;
        w.layer    = r.layer;
        w.group    = r.entry != nullptr ? r.entry->group : 0;
        w.ring     = r.entry != nullptr ? r.entry->ring : 0;
        w.n_tokens = r.n_tokens;
        w.detect_enqueue_ns = de;
        w.enqueue_start_ns  = es;
        w.compute_ns        = cp;
        for (size_t i = 0; i < kWorst; ++i) {
            if (w.total_ns > worst[i].total_ns) {
                for (size_t j = kWorst - 1; j > i; --j) {
                    worst[j] = worst[j - 1];
                }
                worst[i] = w;
                break;
            }
        }
        maybe_log(t_flag);
    }

    void maybe_log(uint64_t now) {
        if (last_log_ns == 0) {
            last_log_ns = now;
            return;
        }
        if (now - last_log_ns < kWpDoorbellStatsWindowNs) {
            return;
        }
        std::fprintf(stderr,
                     "WPDBG-STALL compute n=%llu failed=%llu | detect->enqueue mean=%.1f max=%.1f us | "
                     "enqueue->start mean=%.1f max=%.1f us | compute mean=%.1f max=%.1f us | "
                     "end->flag mean=%.1f max=%.1f us | detect->flag mean=%.1f max=%.1f us\n",
                     (unsigned long long) n_req, (unsigned long long) n_failed,
                     detect_enqueue.mean_us(), detect_enqueue.max_us(),
                     enqueue_start.mean_us(), enqueue_start.max_us(),
                     compute.mean_us(), compute.max_us(),
                     end_flag.mean_us(), end_flag.max_us(),
                     total.mean_us(), total.max_us());
        for (size_t i = 0; i < kWorst && worst[i].total_ns != 0; ++i) {
            const Worst & w = worst[i];
            std::fprintf(stderr,
                         "WPDBG-STALL compute worst#%zu req=%llu layer=%d lane=%u group=%u n_tokens=%u "
                         "detect->flag=%.1f us (detect->enqueue %.1f, enqueue->start %.1f, compute %.1f) us\n",
                         i + 1, (unsigned long long) w.req, w.layer, w.ring, w.group, w.n_tokens,
                         (double) w.total_ns * 1e-3, (double) w.detect_enqueue_ns * 1e-3,
                         (double) w.enqueue_start_ns * 1e-3, (double) w.compute_ns * 1e-3);
        }
        n_req = 0;
        n_failed = 0;
        detect_enqueue = WpDoorbellMetric{};
        enqueue_start  = WpDoorbellMetric{};
        compute        = WpDoorbellMetric{};
        end_flag       = WpDoorbellMetric{};
        total          = WpDoorbellMetric{};
        for (Worst & w : worst) {
            w = Worst{};
        }
        last_log_ns = now;
    }
};

// Sum and sum of absolute values, in double, over n floats.
static inline void wp_doorbell_checksum(const float * v, size_t n, double * sum, double * abs_sum) {
    double s = 0.0;
    double a = 0.0;
    for (size_t i = 0; i < n; ++i) {
        s += (double) v[i];
        a += std::fabs((double) v[i]);
    }
    *sum = s;
    *abs_sum = a;
}

// One line per request. valid == nullptr means every row is real (socket path: the spine's phantom rows are not on
// the wire, so they show up as a valid-mask difference when diffing against the doorbell run).
static inline void wp_doorbell_trace_line(const char * path, uint32_t idx, int32_t layer, uint32_t n_tokens,
                                          const uint8_t * valid, const std::vector<pipe_expert_assignment> & asg,
                                          double act_sum, double act_abs, double resp_sum, double resp_abs) {
    std::string line = "WPDBG path=" + std::string(path) + " req=" + std::to_string(idx) +
                       " layer=" + std::to_string(layer) + " n_tokens=" + std::to_string(n_tokens) + " valid=";
    for (uint32_t t = 0; t < n_tokens; ++t) {
        line += (valid == nullptr || valid[t] != 0) ? '1' : '0';
    }
    line += " nassign=" + std::to_string(asg.size());
    char buf[64];
    for (const pipe_expert_assignment & a : asg) {
        line += " e" + std::to_string(a.expert_id) + "=[";
        for (size_t t = 0; t < a.weights.size(); ++t) {
            std::snprintf(buf, sizeof buf, "%s%.9g", t ? "," : "", (double) a.weights[t]);
            line += buf;
        }
        line += "]";
    }
    std::snprintf(buf, sizeof buf, " act_sum=%.12g act_abs=%.12g", act_sum, act_abs);
    line += buf;
    std::snprintf(buf, sizeof buf, " resp_sum=%.12g resp_abs=%.12g", resp_sum, resp_abs);
    line += buf;
    std::fprintf(stderr, "%s\n", line.c_str());
}

// Validates every WAIT_CTRL block of the segment against its partner blocks (WAIT_DATA, RING_PACKED, RING_IDS,
// RING_WTS, RING_VALID, all keyed by (layer, group, ring_index)) and derives the ring geometry from the block
// sizes. cap = valid bytes; k = ids bytes / (4 cap); row_bytes = packed bytes / cap, which must equal the wire
// size of one n_embd row. Returns false with *err on any gap.
static inline bool wp_doorbell_build_entries(const pipe_doorbell_segment & seg, int32_t n_embd,
                                             std::vector<WpDoorbellEntry> * out, int32_t ** tags,
                                             uint32_t * n_tags, std::string * err) {
    out->clear();
    if (n_embd <= 0) {
        *err = "doorbell: n_embd must be positive";
        return false;
    }
    const pipe_doorbell_slot * tag_blk = seg.find(kWpDoorbellTagKind, -1, 0, 0);
    if (tag_blk == nullptr || tag_blk->bytes < sizeof(int32_t)) {
        *err = "doorbell: table has no tag->layer block (OPAQUE, layer -1, group 0, ring 0)";
        return false;
    }
    *tags   = static_cast<int32_t *>(seg.host_ptr(*tag_blk));
    *n_tags = (uint32_t) (tag_blk->bytes / sizeof(int32_t));
    for (const pipe_doorbell_slot & c : seg.slots()) {
        if (c.kind != PIPE_DOORBELL_KIND_WAIT_CTRL) {
            continue;
        }
        const std::string where = "layer " + std::to_string(c.layer) + " group " + std::to_string(c.group) +
                                  " ring " + std::to_string(c.ring_index);
        const auto need = [&](uint32_t kind) -> const pipe_doorbell_slot * {
            const pipe_doorbell_slot * s = seg.find(kind, c.layer, c.group, c.ring_index);
            if (s == nullptr) {
                *err = "doorbell: missing block kind " + std::to_string(kind) + " for " + where;
            }
            return s;
        };
        if (c.bytes < sizeof(ggml_wait_ctrl)) {
            *err = "doorbell: wait ctrl too small for " + where;
            return false;
        }
        const pipe_doorbell_slot * data  = need(PIPE_DOORBELL_KIND_WAIT_DATA);
        const pipe_doorbell_slot * packd = need(PIPE_DOORBELL_KIND_RING_PACKED);
        const pipe_doorbell_slot * ids   = need(PIPE_DOORBELL_KIND_RING_IDS);
        const pipe_doorbell_slot * wts   = need(PIPE_DOORBELL_KIND_RING_WTS);
        const pipe_doorbell_slot * valid = need(PIPE_DOORBELL_KIND_RING_VALID);
        if (!data || !packd || !ids || !wts || !valid) {
            return false;
        }
        const uint64_t cap = valid->bytes;
        if (cap == 0 || cap > UINT32_MAX) {
            *err = "doorbell: bad ring capacity for " + where;
            return false;
        }
        if (ids->bytes % (4 * cap) != 0 || ids->bytes == 0 || wts->bytes != ids->bytes) {
            *err = "doorbell: ring ids/wts sizes do not factor as [k x cap] for " + where;
            return false;
        }
        if (packd->bytes % cap != 0 || packd->bytes == 0) {
            *err = "doorbell: ring packed size does not factor as [row x cap] for " + where;
            return false;
        }
        const uint64_t k   = ids->bytes / (4 * cap);
        const uint64_t row = packd->bytes / cap;
        if (data->bytes < cap * (uint64_t) n_embd * 4) {
            *err = "doorbell: WAIT_DATA too small for " + where;
            return false;
        }
        // The ring rows must be exactly the wire layout the ACTS decoder expects: one row, and the whole cap as one
        // ACTS payload (the prepacked encoder checks the length against expert_wire_bytes(n_tokens * n_embd)).
        try {
            const uint8_t * pk = static_cast<const uint8_t *>(seg.host_ptr(*packd));
            (void) pipe_encode_expert_dispatch_acts_prepacked(1, n_embd, pk, row);
            (void) pipe_encode_expert_dispatch_acts_prepacked((uint32_t) cap, n_embd, pk, packd->bytes);
        } catch (const std::exception & ex) {
            *err = "doorbell: ring row layout does not match n_embd " + std::to_string(n_embd) + " for " + where +
                   ": " + ex.what();
            return false;
        }
        WpDoorbellEntry e;
        e.layer     = c.layer;
        e.group     = c.group;
        e.ring      = c.ring_index;
        e.ctrl      = static_cast<ggml_wait_ctrl *>(seg.host_ptr(c));
        e.data      = static_cast<float *>(seg.host_ptr(*data));
        e.packed    = static_cast<uint8_t *>(seg.host_ptr(*packd));
        e.ids       = static_cast<int32_t *>(seg.host_ptr(*ids));
        e.wts       = static_cast<float *>(seg.host_ptr(*wts));
        e.valid     = static_cast<uint8_t *>(seg.host_ptr(*valid));
        e.cap       = (uint32_t) cap;
        e.k         = (uint32_t) k;
        e.row_bytes = (size_t) row;
        out->push_back(e);
    }
    if (out->empty()) {
        *err = "doorbell: table has no WAIT_CTRL blocks";
        return false;
    }
    return true;
}

// Release-stores ctrl->flag = expect after a full fence, so WAIT_ADD sees the rows written before it.
static inline void wp_doorbell_publish_flag(WpDoorbellEntry & e, uint64_t expect) {
    __atomic_thread_fence(__ATOMIC_RELEASE);
    __atomic_store_n(&e.ctrl->flag, expect, __ATOMIC_RELEASE);
}

// Marks the lane failed (ctrl->fail = 1), zeroes its rows so the add is harmless, and releases flag so WAIT_ADD
// does not spin to its timeout. The spine checks ctrl->fail after the step and aborts.
static inline void wp_doorbell_fail_lane(WpDoorbellEntry & e, uint64_t expect, int32_t n_embd,
                                         const std::string & why) {
    std::fprintf(stderr, "WARN wp expert worker: doorbell lane failed (layer %d group %u ring %u): %s\n",
                 e.layer, e.group, e.ring, why.c_str());
    std::memset(e.data, 0, (size_t) e.cap * (size_t) n_embd * sizeof(float));
    __atomic_store_n(&e.ctrl->fail, 1, __ATOMIC_RELEASE);
    wp_doorbell_publish_flag(e, expect);
}

// Runner thread: detects requests and builds their frames. Owns no compute and no connection state.
class WpDoorbellRunner {
public:
    using OwnsFn = std::function<bool(int32_t, int32_t)>;

    WpDoorbellRunner(std::vector<WpDoorbellEntry> entries, int32_t n_embd, float swiglu_clamp,
                     OwnsFn owns, int spin_ms, int32_t * tags, uint32_t n_tags)
        : entries_(std::move(entries)),
          n_embd_(n_embd),
          tags_(tags),
          n_tags_(n_tags),
          clamp_(swiglu_clamp),
          owns_(std::move(owns)),
          spin_(std::chrono::milliseconds(spin_ms > 0 ? spin_ms : 2000)) {
        wake_fd_ = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        // Requests issued before the attach was ACKed are not ours: start from the current ready value.
        for (WpDoorbellEntry & e : entries_) {
            e.last_seen = __atomic_load_n(&e.ctrl->pad[1], __ATOMIC_ACQUIRE);
        }
        stats_on_ = wp_doorbell_stats_on();   // set before the thread starts; read only on the runner thread
        thread_ = std::thread([this] { run(); });
    }

    WpDoorbellRunner(const WpDoorbellRunner &) = delete;
    WpDoorbellRunner & operator=(const WpDoorbellRunner &) = delete;

    ~WpDoorbellRunner() {
        stop_.store(true, std::memory_order_seq_cst);
        if (thread_.joinable()) {
            thread_.join();
        }
        if (wake_fd_ >= 0) {
            ::close(wake_fd_);
        }
    }

    // Connection thread: take the next queued request, if any.
    bool try_pop(WpDoorbellRequest & out) {
        if (count_.load(std::memory_order_seq_cst) == 0) {
            return false;
        }
        std::lock_guard<std::mutex> g(mu_);
        if (q_.empty()) {
            return false;
        }
        out = std::move(q_.front());
        q_.pop_front();
        count_.fetch_sub(1, std::memory_order_seq_cst);
        return true;
    }

    // Connection thread: block until a request is queued or the socket is readable. Spins briefly first.
    // Dekker-style handshake with enqueue(): sleeping_ is set before the queue is re-checked, and enqueue()
    // checks sleeping_ after publishing, so one side always sees the other (both seq_cst).
    void wait_for_work(int sock_fd) {
        for (uint32_t i = 0; i < kServeSpin; ++i) {
            if (count_.load(std::memory_order_seq_cst) != 0) {
                return;
            }
            if ((i & 63u) == 63u && sock_readable(sock_fd)) {
                return;
            }
            wp_doorbell_cpu_relax();
        }
        sleeping_.store(true, std::memory_order_seq_cst);
        if (count_.load(std::memory_order_seq_cst) != 0) {
            sleeping_.store(false, std::memory_order_seq_cst);
            return;
        }
        struct pollfd pfd[2] = { { sock_fd, POLLIN, 0 }, { wake_fd_, POLLIN, 0 } };
        (void) ::poll(pfd, wake_fd_ >= 0 ? 2 : 1, -1);
        sleeping_.store(false, std::memory_order_seq_cst);
        if (wake_fd_ >= 0) {
            uint64_t junk = 0;
            (void) ::read(wake_fd_, &junk, sizeof junk);   // EFD_NONBLOCK: EAGAIN when nothing was posted
        }
    }

    static bool sock_readable(int fd) {
        if (fd < 0) {
            return false;
        }
        struct pollfd p { fd, POLLIN, 0 };
        return ::poll(&p, 1, 0) > 0;
    }

    // Wakes a consumer blocked in wait_for_work() (used when the runner is being removed from its connection).
    void poke() {
        if (wake_fd_ >= 0) {
            const uint64_t one = 1;
            (void) ::write(wake_fd_, &one, sizeof one);
        }
    }

    uint64_t timeouts() const { return timeouts_.load(std::memory_order_relaxed); }
    uint64_t requests() const { return requests_.load(std::memory_order_relaxed); }
    size_t   n_entries() const { return entries_.size(); }

private:
    static constexpr uint32_t kServeSpin = 4096;
    using clock = std::chrono::steady_clock;

    void log_runner_stats(uint64_t now) {
        if (rs_.last_log_ns == 0) {
            rs_.last_log_ns = now;
            return;
        }
        if (now - rs_.last_log_ns < kWpDoorbellStatsWindowNs) {
            return;
        }
        std::fprintf(stderr,
                     "WPDBG-STALL runner n_detect=%llu empty=%llu failed=%llu | detect gap mean=%.1f max=%.1f us "
                     "(no GPU timestamp; gap between consecutive ready detections) | polls=%llu spin->poll=%llu\n",
                     (unsigned long long) rs_.n_detect, (unsigned long long) rs_.n_empty,
                     (unsigned long long) rs_.n_failed, rs_.gap.mean_us(), rs_.gap.max_us(),
                     (unsigned long long) rs_.n_polls, (unsigned long long) rs_.n_spin_to_poll);
        rs_.n_detect = 0;
        rs_.n_empty = 0;
        rs_.n_failed = 0;
        rs_.n_polls = 0;
        rs_.n_spin_to_poll = 0;
        rs_.gap = WpDoorbellMetric{};
        rs_.last_log_ns = now;
    }

    void run() {
        bool armed = false;
        uint32_t idle = 0;
        clock::time_point deadline{};
        while (!stop_.load(std::memory_order_seq_cst)) {
            if (stats_on_) {
                log_runner_stats(wp_doorbell_now_ns());
            }
            bool any = false;
            for (WpDoorbellEntry & e : entries_) {
                // Only doorbell publishes set ready (pad[1]); the socket path stores expect without ready.
                const uint64_t x = __atomic_load_n(&e.ctrl->pad[1], __ATOMIC_ACQUIRE);
                if (x <= e.last_seen) {
                    continue;
                }
                e.last_seen = x;
                any = true;
                handle(e, x);
            }
            if (any) {
                armed = true;
                deadline = clock::now() + spin_;
                continue;
            }
            if (armed) {
                // Spin with no sleep while a step is in flight; bounded by WP_DOORBELL_SPIN_MS.
                if ((++idle & 255u) == 0 && clock::now() >= deadline) {
                    armed = false;
                    if (stats_on_) {
                        ++rs_.n_spin_to_poll;
                    }
                    const uint64_t n = timeouts_.fetch_add(1, std::memory_order_relaxed) + 1;
                    if (n <= 8) {
                        std::fprintf(stderr,
                                     "WARN wp expert worker: doorbell spin budget (%lld ms) exhausted with no "
                                     "request; dropping to coarse polling (timeout #%llu)\n",
                                     (long long) std::chrono::duration_cast<std::chrono::milliseconds>(spin_).count(),
                                     (unsigned long long) n);
                    }
                }
                wp_doorbell_cpu_relax();
            } else {
                if (stats_on_) {
                    ++rs_.n_polls;
                }
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
        }
    }

    void handle(WpDoorbellEntry & e, uint64_t x) {
        WpDoorbellRequest r;
        r.entry  = &e;
        r.expect = x;
        if (stats_on_) {
            r.t_detect_ns = wp_doorbell_now_ns();
            if (rs_.last_detect_ns != 0) {
                rs_.gap.add(r.t_detect_ns - rs_.last_detect_ns);
            }
            rs_.last_detect_ns = r.t_detect_ns;
            ++rs_.n_detect;
        }
        try {
            // Read after ready (acquire): the publisher wrote the header before it released ready. The layer is
            // looked up through the tag (1-based) in the tag->layer table, itself acquire-loaded.
            const uint64_t tag = __atomic_load_n(&e.ctrl->pad[3], __ATOMIC_ACQUIRE);
            const uint64_t n64 = __atomic_load_n(&e.ctrl->pad[4], __ATOMIC_ACQUIRE);
            if (tag == 0 || tag > n_tags_) {
                throw std::runtime_error("request tag " + std::to_string(tag) + " outside the tag->layer table (" +
                                         std::to_string(n_tags_) + " entries)");
            }
            const int32_t layer = __atomic_load_n(&tags_[tag - 1], __ATOMIC_ACQUIRE);
            if (layer < 0) {
                throw std::runtime_error("tag " + std::to_string(tag) + " has no layer in the tag->layer table");
            }
            if (n64 == 0 || n64 > e.cap) {
                throw std::runtime_error("request n_tokens " + std::to_string(n64) + " outside ring cap " +
                                         std::to_string(e.cap));
            }
            const uint32_t n = (uint32_t) n64;
            r.n_tokens = n;
            r.layer    = layer;
            r.valid.assign(e.valid, e.valid + n);

            // ACTS: the ring's packed rows, phantom rows zeroed so no non-finite bytes reach the decoder.
            r.acts_payload.assign((size_t) n * e.row_bytes, 0);
            std::memcpy(r.acts_payload.data(), e.packed, r.acts_payload.size());
            for (uint32_t t = 0; t < n; ++t) {
                if (e.valid[t] == 0) {
                    std::memset(r.acts_payload.data() + (size_t) t * e.row_bytes, 0, e.row_bytes);
                }
            }

            // BEGIN: single-candidate routing. An expert is included iff this worker owns it; its per-token
            // weight is the ring weight of the token's slot for that expert, zero elsewhere.
            pipe_expert_dispatch_begin begin;
            begin.layer        = layer;
            begin.n_tokens     = n;
            begin.swiglu_clamp = clamp_;
            for (uint32_t t = 0; t < n; ++t) {
                if (e.valid[t] == 0) {
                    continue;
                }
                for (uint32_t j = 0; j < e.k; ++j) {
                    const size_t idx = (size_t) t * e.k + j;
                    const int32_t id = e.ids[idx];
                    if (id < 0 || !owns_(layer, id)) {
                        continue;
                    }
                    size_t a = begin.assignments.size();
                    for (size_t q = 0; q < begin.assignments.size(); ++q) {
                        if (begin.assignments[q].expert_id == id) {
                            a = q;
                            break;
                        }
                    }
                    if (a == begin.assignments.size()) {
                        pipe_expert_assignment as;
                        as.expert_id = id;
                        as.weights.assign(n, 0.0f);
                        begin.assignments.push_back(std::move(as));
                    }
                    begin.assignments[a].weights[t] = e.wts[idx];
                }
            }
            // The spine's socket and issue paths emit assignments in ascending expert id (std::map / expert_slot
            // order). Match it so the f32 accumulation order is the same.
            std::sort(begin.assignments.begin(), begin.assignments.end(),
                      [](const pipe_expert_assignment & x, const pipe_expert_assignment & y) {
                          return x.expert_id < y.expert_id;
                      });
            if (begin.assignments.empty()) {
                // Nothing for this worker in this request: the partial is exactly zero.
                std::memset(e.data, 0, (size_t) n * (size_t) n_embd_ * sizeof(float));
                wp_doorbell_publish_flag(e, x);
                requests_.fetch_add(1, std::memory_order_relaxed);
                if (stats_on_) {
                    ++rs_.n_empty;
                }
                return;
            }
            r.begin_payload = pipe_encode_expert_dispatch_begin(begin);
        } catch (const std::exception & ex) {
            if (stats_on_) {
                ++rs_.n_failed;
            }
            wp_doorbell_fail_lane(e, x, n_embd_, ex.what());
            return;
        }
        enqueue(std::move(r));
    }

    void enqueue(WpDoorbellRequest && r) {
        {
            std::lock_guard<std::mutex> g(mu_);
            q_.push_back(std::move(r));
            count_.fetch_add(1, std::memory_order_seq_cst);
        }
        requests_.fetch_add(1, std::memory_order_relaxed);
        if (sleeping_.load(std::memory_order_seq_cst) && wake_fd_ >= 0) {
            const uint64_t one = 1;
            (void) ::write(wake_fd_, &one, sizeof one);
        }
    }

    std::vector<WpDoorbellEntry> entries_;
    int32_t                      n_embd_ = 0;
    int32_t *                    tags_   = nullptr;   // tag (1-based) -> layer, see wp_doorbell_build_entries
    uint32_t                     n_tags_ = 0;
    float                        clamp_  = 0.0f;
    OwnsFn                       owns_;
    std::chrono::milliseconds    spin_{ 2000 };

    std::mutex                       mu_;
    std::deque<WpDoorbellRequest>    q_;
    std::atomic<uint64_t>            count_{ 0 };
    std::atomic<bool>                sleeping_{ false };
    std::atomic<bool>                stop_{ false };
    std::atomic<uint64_t>            timeouts_{ 0 };
    std::atomic<uint64_t>            requests_{ 0 };
    bool                             stats_on_ = false;   // WP_DOORBELL_STATS; runner thread only after construction
    WpDoorbellRunnerStats            rs_;                 // runner thread only
    int                              wake_fd_ = -1;
    std::thread                      thread_;
};

// Hand-off point between the compute thread (attach / reset install or remove the runner) and the pipelined
// reader thread (which pulls requests from it). Armed only while a runner is installed, so the default
// (no doorbell) path never takes the mutex.
struct WpDoorbellFeed {
    std::atomic<bool>                  armed{ false };
    mutable std::mutex                 mu;
    std::shared_ptr<WpDoorbellRunner>  runner;

    std::shared_ptr<WpDoorbellRunner> get() const {
        if (!armed.load(std::memory_order_acquire)) {
            return nullptr;
        }
        std::lock_guard<std::mutex> g(mu);
        return runner;
    }

    // Replaces the installed runner. The old one is poked so a reader sleeping in wait_for_work() wakes up and
    // re-reads the feed; its thread is joined when the last reference (this feed or a reader copy) drops.
    void install(std::shared_ptr<WpDoorbellRunner> next) {
        std::shared_ptr<WpDoorbellRunner> old;
        {
            std::lock_guard<std::mutex> g(mu);
            old = std::move(runner);
            runner = std::move(next);
            armed.store(runner != nullptr, std::memory_order_release);
        }
        if (old) {
            old->poke();
        }
    }
};

// Per-connection doorbell state. Declared before the serve loop; the runner is destroyed before the segment.
// `runner` and `feed.runner` are the same object. The compute thread is the only writer (via install()).
struct WpDoorbellConn {
    std::unique_ptr<pipe_doorbell_segment> seg;
    WpDoorbellFeed                         feed;     // read by the pipelined reader thread
    std::shared_ptr<WpDoorbellRunner>      runner;   // compute-thread handle; declared after seg

    int32_t n_embd = 0;

    // Serve-thread state for the request currently being handled.
    WpDoorbellRequest    cur;
    bool                 cur_valid = false;    // a doorbell request was popped and its response is not yet written
    bool                 in_acts   = false;    // the frame being handled is the doorbell's ACTS
    bool                 have_pending_acts = false;
    bool                 lane_failed = false;  // a doorbell lane was failed; see take_lane_failed()
    uint32_t             trace_seen = 0;       // requests traced on this connection (WP_DOORBELL_TRACE)
    double               last_resp_sum = 0.0;  // checksums of the rows last written by write_partial
    double               last_resp_abs = 0.0;
    std::vector<uint8_t> pending_acts;
    WpDoorbellStats      stats;                // WP_DOORBELL_STATS: compute-thread only
    uint64_t             cur_start_ns = 0;     // WP_DOORBELL_STATS: BEGIN of cur was taken by the compute thread

    bool active() const { return runner != nullptr; }

    void reset() {
        feed.install(nullptr);
        runner.reset();
        seg.reset();
        n_embd = 0;
        cur_valid = false;
        in_acts = false;
        have_pending_acts = false;
        lane_failed = false;
        trace_seen = 0;
        pending_acts.clear();
        stats = WpDoorbellStats{};
        cur_start_ns = 0;
    }

    // Compute thread: called where a doorbell BEGIN becomes cur (pipeline pop or direct pop).
    void note_begin_taken() {
        if (wp_doorbell_stats_on()) {
            cur_start_ns = wp_doorbell_now_ns();
        }
    }

    // Writes the computed partial (f32 PIPE_EXPERT_PARTIAL payload) into the lane's rows, then releases flag.
    bool write_partial(const uint8_t * data, size_t len) {
        if (!cur_valid || cur.entry == nullptr) {
            return false;
        }
        const bool stats_on = wp_doorbell_stats_on();
        const uint64_t t_end = stats_on ? wp_doorbell_now_ns() : 0;   // response handed to the lane
        WpDoorbellEntry & e = *cur.entry;
        try {
            const pipe_expert_partial p = pipe_decode_expert_partial(data, len, n_embd, false);
            const size_t n_el = (size_t) cur.n_tokens * (size_t) n_embd;
            if (p.layer != cur.layer || p.n_tokens != cur.n_tokens || p.partial.size() != n_el) {
                fail_cur("partial shape does not match the request");
                return false;
            }
            std::memcpy(e.data, p.partial.data(), n_el * sizeof(float));
            // Phantom rows (valid == 0) are zeros on the wire contract; the spine does not zero them.
            for (uint32_t t = 0; t < cur.n_tokens; ++t) {
                if (e.valid[t] == 0) {
                    std::memset(e.data + (size_t) t * (size_t) n_embd, 0, (size_t) n_embd * sizeof(float));
                }
            }
            // Only the trace reads these; computing them on every lane is serial work on the compute thread.
            if (wp_doorbell_trace_on() || wp_doorbell_serial_on()) {
                wp_doorbell_checksum(e.data, n_el, &last_resp_sum, &last_resp_abs);
            }
        } catch (const std::exception & ex) {
            fail_cur(ex.what());
            return false;
        }
        wp_doorbell_publish_flag(e, cur.expect);
        if (stats_on) {
            stats.record(cur, cur_start_ns, t_end, wp_doorbell_now_ns());
        }
        cur_valid = false;
        return true;
    }

    void fail_cur(const std::string & why) {
        if (cur_valid && cur.entry != nullptr) {
            wp_doorbell_fail_lane(*cur.entry, cur.expect, n_embd, why);
            lane_failed = true;
            if (wp_doorbell_stats_on()) {
                ++stats.n_failed;
            }
        }
        cur_valid = false;
    }

    // Serve loop: true (once) when a doorbell lane failed since the last call. The caller then keeps the connection
    // (abandons the split state and drops any pending ACTS) instead of closing it. Clears the pending ACTS, so an ACTS
    // from the failed request is never decoded afterwards.
    bool take_lane_failed() {
        if (!lane_failed) {
            return false;
        }
        lane_failed = false;
        have_pending_acts = false;
        pending_acts.clear();
        return true;
    }
};
