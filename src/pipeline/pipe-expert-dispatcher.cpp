#include "pipe-expert-dispatcher.h"
#include "pipe-span-trace.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "llama-impl.h"
#include "pipe-transport.h"
#include "pipe-reduce-simd.h"
#include "pipe-expert-shm.h"
#include "pipe-thread-pool.h"
#include "pipe-issue-trace.h"
#include "weight-pager/wp-placement.h"

// WP_DISPATCH_DEVICE_PLANE: ggml-cuda/HIP helpers, weak so a CPU-only build links and simply never engages
// (the same convention as ggml_backend_cuda_host_alloc_coherent in pipe-expert-dispatch-graph.cpp).
extern "C" {
bool ggml_backend_cuda_devplane_ipc_get_handle(void * ptr, void * handle64) __attribute__((weak));
bool ggml_backend_cuda_devplane_pci_bus_id(int device, char * out, size_t out_size) __attribute__((weak));
bool ggml_backend_cuda_devplane_unified_memory(void) __attribute__((weak));
int  ggml_backend_cuda_get_device_count(void) __attribute__((weak));
ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) __attribute__((weak));
int  ggml_backend_cuda_get_physical_device(int device) __attribute__((weak));
}

// Device ids: ggml_backend_cuda_* take a ggml device id (what devplane_pci_bus_id and buffer_type take), while the raw
// HIP calls behind pipe-doorbell's register_device() and the ml8_4 dequant entry point take the PHYSICAL ordinal.
// Every value crossing into those raw calls goes through this. -1 = unknown (no GPU build, or a bad id).
static int hip_physical_ordinal(int ggml_device) {
    if (ggml_backend_cuda_get_physical_device == nullptr || ggml_device < 0) {
        return -1;
    }
    return ggml_backend_cuda_get_physical_device(ggml_device);
}

#include <algorithm>
#include <numeric>
#include <unistd.h>
#include <array>
#include <atomic>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

// poll() for concurrent harvest of worker responses (POSIX; the dispatcher
// already assumes POSIX sockets).
#include <poll.h>
#include <arpa/inet.h>
#include <ifaddrs.h>
#include <netinet/in.h>
#include <cerrno>

namespace pipe_expert_dispatcher {
namespace {

inproc_backend_factory g_inproc_factory = nullptr;

// WP_TRUNK_INPROC_ASYNC_MIN_TOKENS (default 64; 0 disables the async path). Requests
// with n_tokens below this run synchronously at wait, as before the async engine.
int32_t inproc_async_min_tokens() {
    static const int32_t value = [] {
        const char * e = std::getenv("WP_TRUNK_INPROC_ASYNC_MIN_TOKENS");
        return (e != nullptr && e[0] != '\0') ? (int32_t) std::strtol(e, nullptr, 10) : (int32_t) 64;
    }();
    return value;
}

static bool dispatch_hash_trace_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("WP_DISPATCH_HASH_TRACE");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

static uint64_t dispatch_hash_fnv1a(const void * data, size_t size) {
    const auto * bytes = static_cast<const uint8_t *>(data);
    uint64_t hash = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < size; ++i) {
        hash ^= bytes[i];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

std::atomic<uint64_t> g_dispatch_hash_seq{0};

using dispatch_clock = std::chrono::steady_clock;

bool dispatch_stats_enabled() {
    const char * value = std::getenv("WP_DISPATCH_STATS");
    return value != nullptr && std::strcmp(value, "1") == 0;
}

bool dispatch_chunks_trace_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("WP_DISPATCH_CHUNKS_TRACE");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

bool speed_split_enabled() {
    const char * value = std::getenv("WP_DISPATCH_SPEED_SPLIT");
    return value != nullptr && std::strcmp(value, "1") == 0;
}

// WP_DISPATCH_STATIC_ASSIGN -- default ON. See choose_worker for the full
// reasoning; hoisted out of that function's local static so the prefetch-hint
// path can ask the same question, because a hint is only safe to send when the
// worker choice is predictable. ONE definition, so the two can never disagree.
bool static_assign_enabled() {
    const char * value = std::getenv("WP_DISPATCH_STATIC_ASSIGN");
    return value == nullptr || value[0] != '0';
}

// WP_HINT_INFLIGHT -- default OFF. The worker dispatch loop consumes complete
// frames and type-dispatches hints, so a hint can safely follow an outstanding
// request on the same socket. Keep the old guard unless this is enabled.
bool hint_inflight_enabled() {
    const char * value = std::getenv("WP_HINT_INFLIGHT");
    return value != nullptr && value[0] == '1';
}

// Depth of live hint_inflight_scope objects on this thread (see the header).
thread_local int hint_inflight_scope_depth = 0;

// Decode/verify (n_tokens <= max) prefer this worker port among candidates.
// DEFAULT OFF. Opt in with WP_DISPATCH_DECODE_PORT=<worker port>. This shifts
// decode onto that worker; it does not make any worker faster.
int decode_prefer_port_enabled() {
    const char * value = std::getenv("WP_DISPATCH_DECODE_PORT");
    if (value == nullptr || value[0] == '\0') {
        return 0;
    }
    return std::atoi(value);
}

uint32_t decode_max_tokens_enabled() {
    const char * value = std::getenv("WP_DISPATCH_DECODE_MAX_TOKENS");
    if (value == nullptr || value[0] == '\0') {
        return 8;
    }
    const int n = std::atoi(value);
    return n < 0 ? 0u : (uint32_t) n;
}

// Default off so existing harness flows preserve their fail-fast startup.
int dispatch_connect_retry_seconds() {
    const char * value = std::getenv("WP_DISPATCH_CONNECT_RETRY_S");
    if (value == nullptr || value[0] == '\0') {
        return 0;
    }
    const long seconds = std::strtol(value, nullptr, 10);
    return seconds > 0 ? (int) std::min(seconds, (long) INT_MAX) : 0;
}

// WP_ASYNC_ISSUE -- default OFF as of 2026-08-08 round 8. Decode measured a
// +60 ms/dispatch net regression and an unexplained multi-second stall mode;
// see docs/dev/2026-08-08-runs.txt. Opt in with WP_ASYNC_ISSUE=1 for the
// prefill retest at code2000 length.
bool async_issue_enabled() {
    const char * value = std::getenv("WP_ASYNC_ISSUE");
    return value != nullptr && value[0] != '0';
}

bool split_frame_enabled() {
    const char * value = std::getenv("WP_SPLIT_FRAME");
    return value != nullptr && value[0] != '0';
}

// WP_LOCAL_SHM=1 enables the per-worker shared-memory transport. It is only
// selected after HELLO and only for an endpoint on this host (see endpoint_is_local).
bool local_shm_enabled() {
    const char * value = std::getenv("WP_LOCAL_SHM");
    return value != nullptr && std::strcmp(value, "1") == 0;
}

// Whether a worker endpoint host is this machine: a loopback address, or an IPv4 address assigned to one of
// this host's interfaces. The router health-checks workers on their LAN/tailnet address, so a co-located
// worker listens there rather than on 127.0.0.1, and its shm ring must still be used.
bool endpoint_is_local(const std::string & host) {
    if (host == "127.0.0.1" || host == "localhost") {
        return true;
    }
    in_addr want{};
    if (inet_pton(AF_INET, host.c_str(), &want) != 1) {
        return false;
    }
    ifaddrs * ifs = nullptr;
    if (getifaddrs(&ifs) != 0) {
        return false;
    }
    bool local = false;
    for (const ifaddrs * it = ifs; it != nullptr && !local; it = it->ifa_next) {
        if (it->ifa_addr != nullptr && it->ifa_addr->sa_family == AF_INET) {
            local = ((const sockaddr_in *) it->ifa_addr)->sin_addr.s_addr == want.s_addr;
        }
    }
    freeifaddrs(ifs);
    return local;
}

// WP_CONCURRENT_ISSUE -- default OFF. Independent of, and deliberately NOT
// built on, WP_ASYNC_ISSUE's socket_writer (a FIFO queue drained by a thread
// woken per-frame via condvar, MAX_QUEUE=8 backpressure, payload moved into
// the queued frame). That shape was measured net-negative (+60 ms/dispatch,
// occasional multi-second stalls -- see async_issue_enabled() above and KG
// 777a57ff) and issue_requests() never waits for it, so a slow/wedged writer
// is only discovered lazily at the next await/enqueue.
//
// This flag instead uses a persistent one-job-slot sender per socket (see
// concurrent_sender): issue_requests() posts every worker's frame(s) without
// blocking, THEN joins every posted job before returning -- so the send wall
// time collapses from the SUM of per-link sends to the MAX, but the caller's
// contract (issue_requests returns only once every worker has been sent, and
// throws exactly as the serial path does on a failed send) is unchanged. No
// queue and nothing to grow unbounded: at most one job is ever outstanding
// per socket, because this thread posts then joins before that socket's next
// job is ever posted. No payload copy: the job holds a pointer straight into
// the request's payload/begin_payload/acts_payload vectors, which outlive the
// join.
bool concurrent_issue_enabled() {
    const char * value = std::getenv("WP_CONCURRENT_ISSUE");
    return value != nullptr && value[0] != '0';
}

// WP_DISPATCH_HARVEST=1 opts in to as-ready harvesting (poll() across all
// outstanding worker sockets, accumulate each partial the moment it arrives,
// then reduce in FIXED request order so the sum stays float-order
// deterministic regardless of arrival timing). Applies to both the harvest
// of a layer's immediate requests (see harvest_partials) and the fold of the
// previous layer's deferred requests (see collect_pending_deferred) -- both
// are the identical "await N sockets in a fixed worker order" shape.
//
// DEFAULT OFF, AND THAT IS A MEASURED DECISION, not caution. Measured
// 2026-08-02, load-matched back-to-back: 4.197 (off) vs 4.231 (on) tok/s,
// i.e. +0.8%, inside noise. The mechanism DOES work -- summed blocked time
// falls 152.72 -> 11.85 ms/token, every recv finds its data already waiting
// -- but the time simply moves into the poll wait, because the workers were
// ALREADY overlapping. Sum over layers of the MAX worker service was 74.97
// ms/token against a 155.8 ms dispatch wall, so ~81 ms/token was overhead
// that is NOT await ordering and this did not recover it. Keep the code (it
// is the instrument that measured wire latency directly: with harvest on,
// before_await minus worker service gives ~0.57-0.65 ms/request on the
// remote link and ~20 us on a same-host loopback worker) but do not pay its
// complexity by default until a re-measurement under the current dense-spine
// / remote-link topology (a different regime than the 2026-08-02 test)
// justifies flipping it.
bool harvest_enabled() {
    const char * value = std::getenv("WP_DISPATCH_HARVEST");
    return value != nullptr && value[0] == '1';
}

// WP_UNPACK_OVERLAP=1 -- DEFAULT OFF. A second, independent opt-in into the
// SAME poll_harvest_receive() mechanism as WP_DISPATCH_HARVEST above, kept as
// its own flag rather than folded into that one because the two were measured
// for different things and the record for WP_DISPATCH_HARVEST (see the block
// above: net neutral for WAIT time, because the workers were already
// overlapping and the layer still completes at max(worker arrival) either
// way -- KG 777a57ff / "HARVEST-AS-READY ... CLOSED AS NEUTRAL") should not be
// read as a verdict on THIS question.
//
// The question this flag answers is narrower: today's fixed-order path
// (accumulate_partial, one worker at a time -- block-recv worker i, THEN
// wire-decode + fold worker i, THEN move to worker i+1) pays every worker's
// decode/deserialize cost serially, back to back, even for a worker whose
// bytes had already been sitting in its socket's receive buffer for
// milliseconds while we were still blocked on an earlier worker in fixed
// order. TCP reception itself is async in the kernel regardless of when we
// call recv() -- so if worker A (early in fixed order) is this layer's long
// pole and workers B..E answer sooner but later in fixed order, the naive
// loop still decodes A, then B, then C, ... entirely after A's slow arrival,
// serializing every worker's CPU decode cost onto the tail of the slowest
// worker's network wait. poll_harvest_receive() breaks that coupling: it
// decodes each response AS SOON AS ITS SOCKET IS READY (poll(), arrival
// order), so a fast worker's bytes get wire-decoded WHILE the slow worker's
// data is still in flight over the network -- genuine overlap of spine CPU
// decode work with the remaining network wait, using the SAME dispatch
// thread that already blocks in the harvest loop (zero new threads; compare
// WP_ASYNC_ISSUE, per-socket ISSUE-side writer threads, KG 777a57ff,
// measured NET-NEGATIVE with nondeterministic multi-second stalls -- this is
// deliberately not that shape). The final SUM/fold still walks `requests` in
// the same fixed worker-registration order as always (see the "WHY SUM IN
// FIXED ORDER" note on harvest_partials), so summation order and therefore
// the teacher-forced NLL are unaffected -- only WHEN each response gets
// wire-decoded moves, never in what order the decoded values are added.
//
// Because this reuses poll_harvest_receive()/harvest_partials() -- the exact
// same code as WP_DISPATCH_HARVEST=1 -- setting either flag takes the same
// branch in finish_dispatch()/collect_pending_deferred(). They are kept as
// two names because they answer two different measurement questions and a
// future re-test of one should not be read as also re-testing the other.
//
// Timer-attribution note: with this flag on, `stats.ns_wait` (issue -> last
// raw payload observed) now reflects the true last-TO-ARRIVE worker rather
// than always the fixed-order-last worker, and per-worker decode/fold cost
// that used to land after the last fixed-order recv (visible as "unpack" in
// the forward-budget WARN line) is now spread earlier, overlapped with wait
// on a slower peer. The WARN line's ns_unpack bucket can therefore shrink
// even though no work was removed -- see the note printed at construction
// below and the one added next to the forward-budget WARN format string.
bool unpack_overlap_enabled() {
    const char * value = std::getenv("WP_UNPACK_OVERLAP");
    return value != nullptr && value[0] == '1';
}

// WP_DISPATCH_RECV_AHEAD=1 -- DEFAULT OFF. Answers a narrower question than
// either flag above: poll_harvest_receive() (WP_DISPATCH_HARVEST /
// WP_UNPACK_OVERLAP) polls per REQUEST, but a WP_DISPATCH_STREAM request is a
// WHOLE multi-chunk exchange -- once its socket is seen readable,
// receive_partial()'s stream_wire loop drains every remaining chunk with a
// blocking await_response() call each, back to back, before poll_harvest_-
// receive() (or the plain fixed-order loop) ever looks at the OTHER worker's
// socket again. A remote worker that finished streaming all of its chunks
// milliseconds ago still sits unread while a slower worker earlier in fixed
// order is drained one blocking recv at a time. See the note directly above
// poll_harvest_receive()'s definition and its `for (k ...)` loop for exactly
// where that happens.
//
// This flag adds a persistent per-worker reader thread (mirrors socket_writer's
// start/stop/failure-latch lifecycle -- see start_readers()/stop_readers()/
// reader_loop() below) that recv()s and ml8_4-decodes a stream_wire request's
// chunks the moment they land on the wire, independent of which request the
// graph thread happens to be waiting on. The graph thread still only waits
// for "request i complete" (fold_recv_ahead_result()) and still folds every
// request via scatter_add() in the SAME fixed request order as always --
// only WHEN the network read + wire decode happens moves, never the order
// partials are summed in, so the result is bit-identical.
//
// SCOPE, deliberately narrow: only WP_DISPATCH_STREAM's immediate-request
// PIPE_EXPERT_PARTIAL_CHUNK path (finish_dispatch's non-harvest fixed-order
// loop) is covered. Left on today's code path even when this is 1:
//   - the plain (non-streamed) PIPE_EXPERT_PARTIAL path and the older
//     part-indexed PIPE_EXPERT_PARTIAL_STREAM path (different mechanism,
//     folds itself incrementally already via `partials`/`received`);
//   - WP_DEFER_K's deferred fold (collect_pending_deferred) -- a deferred
//     request can share a socket with the SAME worker's next-layer immediate
//     request, and TCP FIFO order is the only thing that keeps those two
//     requests' frames from interleaving; teaching the reader thread that
//     ordering is a separate design this pass does not take on;
//   - the WP_DISPATCH_DEDUP_ACTIVATIONS retry (rare, secondary-worker-only,
//     not a stream_wire request);
//   - WP_EXPERT_WIRE_GPU_UNPACK's device dequant path
//     (ggml_cuda_expert_wire_unpack_ml8_4_fold/_download): that is process-
//     global device state, not safe to call from more than one reader thread
//     concurrently. The reader thread always calls
//     pipe_decode_expert_partial_chunk(..., keep_ml8_4_packed=false), which
//     already CPU-unpacks ml8_4 internally (see pipe_decode_expert_partial()
//     in pipe-protocol.cpp) -- the exact same arithmetic
//     WP_EXPERT_WIRE_GPU_UNPACK's own CPU fallback uses, so the floats match;
//     only the device path is skipped.
bool recv_ahead_enabled() {
    const char * value = std::getenv("WP_DISPATCH_RECV_AHEAD");
    return value != nullptr && value[0] == '1';
}

// WP_RECV_AHEAD_NO_ZERO=1 -- DEFAULT OFF, foldtail (2026-09-26). Only takes
// effect when WP_DISPATCH_RECV_AHEAD=1. run_recv_ahead_job() spends
// assign_zero_ns zero-filling job.out (job.out.assign(total_values, 0.0f))
// on every recv-ahead request, plus a fresh ~total_values*4-byte allocation.
// The zero-fill is unnecessary here specifically: a stream_wire request's
// chunk boundaries (want_start/want_end below) are computed the SAME way
// every time -- chunk_index*base .. (last ? total_rows : want_start+base) --
// so chunks 0..chunk_count-1 always tile [0, total_rows) contiguously with
// no gaps and no overlap, REGARDLESS of runtime values, as long as every
// chunk decodes successfully. When it does, every row of job.out gets
// written by some chunk's `dst_row` copy before fold_recv_ahead_result()
// ever reads it, so the zero-fill was only ever defending against a job
// that returns with has_error set -- and fold_recv_ahead_result() already
// throws BEFORE `out = std::move(job->out)` on that path (see its
// `if (job->has_error) { throw ...; }`), so a half-written buffer is never
// folded into scatter_add() whether or not it was pre-zeroed. See
// acquire_recv_ahead_buffer()/release_recv_ahead_buffer() for the paired
// buffer-reuse pool this flag also enables.
// Deliberately NOT cached in a function-local static (unlike
// layer_trace_enabled()): this is checked once per recv-ahead request/chunk,
// the same call frequency as recv_ahead_enabled() above (which is also
// uncached), and staying uncached lets a test flip this env var and see the
// new behavior within the SAME process -- no fork+exec dance required, as
// opposed to WP_DS4_LAYER_TRACE's cached knob (see run_self_submode()'s
// comment in tests/test-wp-expert-dispatcher.cpp for that hazard).
bool recv_ahead_no_zero_enabled() {
    const char * value = std::getenv("WP_RECV_AHEAD_NO_ZERO");
    return value != nullptr && value[0] == '1';
}

// WP_RECV_AHEAD_DIRECT_DECODE=1 -- NOT IMPLEMENTED. Investigated 2026-09-26:
// pipe_decode_expert_partial_chunk() (pipe-protocol.cpp) always allocates
// its OWN pipe_expert_partial::partial vector internally (via
// pipe_decode_expert_partial()'s `r.partial.resize(n_values)` and the
// dtype-specific unpack that writes into r.partial.data()) and returns it
// by value -- there is no overload that takes a caller-owned destination
// pointer/stride, so decoding straight into job.out's `dst_row` rows is not
// reachable from pipe-expert-dispatcher.cpp without changing that function's
// signature in pipe-protocol.h/.cpp. This process does not modify
// pipe-protocol.cpp (owned by a different in-flight change), so this knob is
// a documented no-op: set it and you get exactly the WP_RECV_AHEAD_NO_ZERO/
// WP_RECV_AHEAD_DECODE_THREADS behavior with no additional effect, plus one
// stderr warning. THE CHANGE THIS WOULD NEED: add an overload such as
//   pipe_expert_partial_chunk pipe_decode_expert_partial_chunk_into(
//       const uint8_t * buf, size_t len, int32_t n_embd,
//       float * dst, size_t dst_stride_values, bool keep_ml8_4_packed);
// (or a `float * out_partial` param on the existing pipe_decode_expert_-
// partial() that, when non-null, is used in place of `r.partial.resize()` +
// writes) so pipe_decode_expert_partial's per-dtype unpack branches
// (memcpy/bf16/ml8_4/q8_0/f16) write directly to `dst` instead of a fresh
// vector -- same shape checks and same non-finite check semantics, just no
// intermediate response.partial buffer or its copy into job.out. Report this
// to whoever owns pipe-protocol.cpp rather than making the change here.
void recv_ahead_direct_decode_warn_if_set() {
    const char * value = std::getenv("WP_RECV_AHEAD_DIRECT_DECODE");
    if (value == nullptr || value[0] != '1') {
        return;
    }
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true)) {
        std::fprintf(stderr,
            "pipe: WP_RECV_AHEAD_DIRECT_DECODE=1 requested but NOT IMPLEMENTED -- "
            "pipe_decode_expert_partial_chunk() has no destination-buffer overload; "
            "adding one is a pipe-protocol.cpp change this process declines to make "
            "(see recv_ahead_direct_decode_warn_if_set()'s comment for the exact "
            "signature it would need). Behavior is unchanged from this knob being 0.\n");
    }
}

// WP_RECV_AHEAD_DECODE_THREADS=N (default 1, off) -- foldtail (2026-09-26).
// Only takes effect when WP_DISPATCH_RECV_AHEAD=1. Parallelizes ONE chunk's
// copy-into-job.out + non-finite-check pass (run_recv_ahead_job()'s
// `dst_row[i] = v` loop below decode) across N threads, split by
// contiguous row range. Deliberately NOT pipe_thread_pool (pipe-thread-
// pool.h): that pool has a single outstanding-job slot and is documented as
// unsafe for two concurrent callers, but with WP_DISPATCH_RECV_AHEAD=1 there
// is one reader thread PER WORKER and two workers can each be decoding a
// chunk at the same moment -- a shared pool object would need its own
// job-queueing/synchronization to be safe for that, which is exactly the
// hazard being avoided here. Instead this spawns EPHEMERAL std::thread
// objects for the one row-range split and joins before returning, so there
// is no object shared between reader threads at all -- trivially safe under
// concurrent callers by construction. This mirrors the existing
// WP_EXPERT_WIRE_UNPACK_THREADS pattern in pipe-protocol.cpp's
// expert_wire_unpack_ml8_4() (same file family, same "ephemeral spawn, no
// shared pool state" answer to the same "called from more than one thread"
// constraint). Below k_min_rows_for_threads falls back to the plain serial
// loop so a small chunk never pays thread-spawn overhead.
// Uncached for the same reason as recv_ahead_no_zero_enabled() above.
int recv_ahead_decode_threads() {
    const char * value = std::getenv("WP_RECV_AHEAD_DECODE_THREADS");
    if (value == nullptr || value[0] == '\0') {
        return 1;
    }
    const int parsed = std::atoi(value);
    return parsed > 1 ? parsed : 1;
}

bool layer_trace_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("WP_DS4_LAYER_TRACE");
        return value != nullptr && value[0] != '\0';
    }();
    return enabled;
}

// WP_DISPATCH_REQ_LOG_TIMELINE=1 -- DEFAULT OFF. Sub-knob of WP_DISPATCH_REQ_LOG
// (has no effect unless that is also set): adds the extra per-frame/per-chunk
// timestamps needed to build a cross-host request timeline -- hdr_done_ns
// wired through await_response's pipe_recv_frame call, a CLOCK_REALTIME stamp
// alongside every req_log_/writer_log_ row (for offline clock-offset
// estimation against the worker's own WP_REQ_LOG_TIMELINE=1 rows), and the
// chunk_index carried on wire_frame so writer_log_ rows are joinable per
// stream chunk, not just per request. A branch on this latched bool is the
// only cost paid when it (or WP_DISPATCH_REQ_LOG itself) is off.
bool dispatch_req_log_timeline_enabled() {
    // Deliberately NOT cached in a static (unlike layer_trace_enabled()
    // above): req_log_ and writer_log_ themselves are read fresh from
    // getenv() on every dispatcher::impl construction (see their member
    // initializers below), and this is their sub-knob -- a test process that
    // builds several dispatchers against different WP_DISPATCH_REQ_LOG_
    // TIMELINE values in one run (e.g. test-wp-expert-dispatcher.cpp) needs
    // this to track the CURRENT environment at each construction, not
    // whatever it was the first time any dispatcher in the process was built.
    const char * value = std::getenv("WP_DISPATCH_REQ_LOG_TIMELINE");
    return value != nullptr && value[0] == '1';
}

// WP_EXPERT_WIRE_GPU_UNPACK=1 -- DEFAULT OFF. Only affects ML8_4 wire
// partials (WP_EXPERT_WIRE=ml8_4): instead of the CPU dequant
// (expert_wire_unpack_ml8_4, pipe-protocol.cpp), keep the received bytes
// packed and dequantize them on the spine GPU (ggml_cuda_expert_wire_unpack_
// ml8_4_fold/_download, ggml/src/ggml-cuda/allreduce.cu -- a plain dequant
// kernel, NOT the AllReduce unpack_accumulate kernel; see the comment there
// for why that one is unsafe to reuse). scatter_add() still does the actual
// worker-to-worker fold and gather/scatter (token_ids) on the host, unchanged
// -- this flag only moves the ml8_4 -> f32 dequant of ONE worker's partial
// off the CPU, it does not change fold order or shape checking.
bool gpu_unpack_enabled() {
    const char * value = std::getenv("WP_EXPERT_WIRE_GPU_UNPACK");
    return value != nullptr && value[0] == '1';
}

// WP_EXPERT_WIRE_GPU_UNPACK_MIN_TOKENS (default 64): below this row count for
// a given request's partial, the upload/kernel-launch/download round trip
// costs more than the CPU scalar unpack does, so stay on CPU. Matches the
// "decode ~160 ms at 8192 tokens" regime this knob targets; single-token
// decode steps are unaffected by default.
size_t gpu_unpack_min_tokens() {
    static const size_t n = [] {
        const char * value = std::getenv("WP_EXPERT_WIRE_GPU_UNPACK_MIN_TOKENS");
        if (value == nullptr || value[0] == '\0') {
            return (size_t) 64;
        }
        const long parsed = std::atol(value);
        return parsed > 0 ? (size_t) parsed : (size_t) 64;
    }();
    return n;
}

extern "C" {
__attribute__((weak)) bool ggml_cuda_expert_wire_unpack_ml8_4_fold_on(
    int device, const uint8_t * packed, int64_t ne, bool accumulate);
__attribute__((weak)) bool ggml_cuda_expert_wire_unpack_ml8_4_download(float * dst, int64_t ne);
}

// WP_EXPERT_WIRE_GPU_UNPACK_DEVICE: explicit PHYSICAL HIP ordinal of the GPU that runs the dequant. Unset = the spine
// GPU the device plane matched by PCI bus id (g_spine_device, a ggml id, converted to physical here). The dequant
// never runs on the calling thread's current device: that says nothing about where the spine lives. No spine GPU
// known (device plane off, no explicit ordinal) = the device path is not used and the CPU dequant gives the same
// values.
std::atomic<int> g_spine_device{ -1 };   // ggml device id of the spine GPU, set by devplane_alloc_slots(), -1 = none

int gpu_unpack_device() {
    static const int env_device = [] {
        const char * value = std::getenv("WP_EXPERT_WIRE_GPU_UNPACK_DEVICE");
        if (value == nullptr || value[0] == '\0') {
            return -1;
        }
        return std::atoi(value);
    }();
    if (env_device >= 0) {
        return env_device;
    }
    return hip_physical_ordinal(g_spine_device.load());
}

// Dequant on the spine GPU via the device entry point. False = the caller takes the CPU dequant (same packed bytes,
// same arithmetic), which is also what happens when the build has no device entry point.
bool gpu_unpack_fold(const uint8_t * packed, int64_t ne, bool accumulate) {
    if (ggml_cuda_expert_wire_unpack_ml8_4_fold_on == nullptr) {
        return false;
    }
    const int device = gpu_unpack_device();
    if (device < 0) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true)) {
            std::fprintf(stderr,
                         "WARN expert dispatch: WP_EXPERT_WIRE_GPU_UNPACK=1 has no spine GPU to run on (device plane "
                         "off and WP_EXPERT_WIRE_GPU_UNPACK_DEVICE unset); using the CPU dequant\n");
        }
        return false;
    }
    return ggml_cuda_expert_wire_unpack_ml8_4_fold_on(device, packed, ne, accumulate);
}

// WP_DISPATCH_UNION=1 -- measurement only, no behaviour change. Logs how many
// token rows a worker's assignments actually need versus how many it is sent.
// Read once at startup; a per-request getenv on the dispatch path would itself
// distort the thing being measured.
const bool s_union_stats = [] {
    const char * value = std::getenv("WP_DISPATCH_UNION");
    return value != nullptr && std::strcmp(value, "1") == 0;
}();

// WP_TEMPORAL_STATS=1 measures consecutive-token expert overlap. Read once so
// the disabled dispatch path only pays this boolean check.
const bool s_temporal_stats = [] {
    const char * value = std::getenv("WP_TEMPORAL_STATS");
    return value != nullptr && std::strcmp(value, "1") == 0;
}();

const char * s_routing_dump_path = [] {
    const char * value = std::getenv("WP_ROUTING_DUMP");
    return value != nullptr && value[0] != '\0' ? value : nullptr;
}();

// WP_DISPATCH_GATHER=0 disables the spine-side activation gather. DEFAULT ON.
//
// Send a worker only the token rows that route to ITS experts, instead of the
// full [n_tokens x n_embd] tensor. NUMERICALLY EXACT: a dropped row has a zero
// routing weight for every expert that worker owns, so it would contribute
// exactly 0.0f to that worker's partial. This is what makes it safe where the
// f16-partial shrink was not -- that one was reverted (071f31b92, 9d9e5e4cc)
// for putting ~5e-4 relative error at the expert->worker partition boundary.
//
// Sized by WP_DISPATCH_UNION on 2026-08-05, config of record, 659-token prefill:
// the remote workers measured here need about 68% of the rows they are sent,
// so 263 MB of the 820.6 MB crossing the wire per prefill is removable. A
// same-host worker needs about 99.8% and is left on the identity path, which is the
// right outcome -- bytes are cheap there and the gather would be pure overhead.
//
// Read once at startup; a per-request getenv on the dispatch path would itself
// distort the thing being measured.
const bool s_gather = [] {
    const char * value = std::getenv("WP_DISPATCH_GATHER");
    return value == nullptr || std::strcmp(value, "0") != 0;
}();

// WP_DISPATCH_GATHER_MAX_FRAC: gather only when a worker needs at most this
// fraction of the rows. Default 0.90 -- see the note at the use site for why a
// bare "needs fewer than all" test is not enough (it fires at 658 of 659 rows
// for a same-host worker and costs more than it saves). 1.0 restores the old behaviour.
const double s_gather_max_frac = [] {
    const char * value = std::getenv("WP_DISPATCH_GATHER_MAX_FRAC");
    if (value == nullptr || value[0] == '\0') {
        return 0.90;
    }
    const double parsed = std::atof(value);
    return parsed > 0.0 && parsed <= 1.0 ? parsed : 0.90;
}();

// WP_SLICE_SKIP_SCAN=1: on a SLICED layer, skip the touched-token union scan in
// plan_requests. In slice mode every covering worker holds every expert, so the
// broadcast puts the FULL assignment set on every worker and top-k routing
// guarantees every token has a nonzero-weight expert -- the scan therefore
// yields needed.size()==n_tokens every time (compact branch never taken), so it
// is pure spine CPU on the prefill critical path. Default OFF (opt-in for A/B);
// forced off whenever WP_DISPATCH_UNION is measuring so its per-worker union log
// still runs. Numerically a no-op in slice mode.
const bool s_slice_skip_scan = [] {
    const char * value = std::getenv("WP_SLICE_SKIP_SCAN");
    return value != nullptr && std::strcmp(value, "1") == 0;
}();

// WP_SLICE_ENCODE_ONCE=1: on a SLICED layer, build + encode the request frame
// ONCE (for the first covering worker) and reuse the bytes for the rest. In
// slice mode the covering workers' frames are byte-identical (same layer,
// n_tokens, assignments, activations, swiglu_clamp, seq_id -- no per-worker
// field on the wire), so re-deriving wire_request and re-encoding per worker is
// redundant. Default OFF (opt-in for A/B); disabled under WP_DISPATCH_UNION so
// its per-worker diagnostic still runs. Numerically a no-op (identical bytes).
const bool s_slice_encode_once = [] {
    const char * value = std::getenv("WP_SLICE_ENCODE_ONCE");
    return value != nullptr && std::strcmp(value, "1") == 0;
}();

// WP_DISPATCH_DEDUP_ACTIVATIONS=1: DEFAULT OFF. See the PIPE_VERSION 14 comment
// block in pipe-protocol.h and dedup_publish_and_ref() below for the full
// design. One-line version: on a SLICED layer wide enough to matter, two or
// more workers on the SAME machine (worker_info::machine) need the identical
// full activation tensor -- measured 2026-08-19, several workers on one remote
// machine each pulled their own 1633 MB copy of one 2322-token prefill's
// activations over the SAME link, 3266 MB for bytes that only needed to cross the wire
// once. This sends the tensor to ONE worker on the machine and has it publish
// to a local POSIX shm segment the rest read directly, instead of paying the
// wire cost twice.
const bool s_dedup_activations = [] {
    const char * value = std::getenv("WP_DISPATCH_DEDUP_ACTIVATIONS");
    return value != nullptr && std::strcmp(value, "1") == 0;
}();

// WP_DISPATCH_DEDUP_MIN_TOKENS: only engage dedup when n_tokens exceeds this.
// Default 32, matching WP_DEFER_MAX_WIDTH's decode/prefill boundary elsewhere
// in this file. Decode (a spec-verify batch, a few tokens wide) gains nothing
// -- the remote workers already finish before the local one and their wire
// time is hidden -- and every synchronization this mechanism adds (the
// publish-ack round trip, the shm rendezvous) is pure downside on a path this
// latency-sensitive. Prefill (hundreds to thousands of tokens) is where the
// multi-megabyte-per-worker cost above actually lives.
const uint32_t s_dedup_min_tokens = [] {
    const char * value = std::getenv("WP_DISPATCH_DEDUP_MIN_TOKENS");
    if (value == nullptr || value[0] == '\0') {
        return (uint32_t) 32;
    }
    const long parsed = std::atol(value);
    return parsed > 0 ? (uint32_t) parsed : (uint32_t) 32;
}();

// WP_ISSUE_WIDEST_FIRST=1: order the per-layer wire SEND so the widest-slice
// worker (most expert-compute, the long pole) is issued earliest. Bit-exact:
// only the send/enqueue order changes; planning, harvest, and the fixed-order
// partial fold are untouched (see issue_order + issue_requests). Default OFF.
const bool s_issue_widest_first = [] {
    const char * value = std::getenv("WP_ISSUE_WIDEST_FIRST");
    return value != nullptr && std::strcmp(value, "1") == 0;
}();

// WP_AWAIT_SPIN_US = microseconds to spin on poll(fd, POLLIN, 0) before
// entering the blocking recv in await_response(). Default 0 (OFF).
//
// Every pipeline socket is blocking and nothing sets SO_BUSY_POLL, so the
// dispatch thread parks in recv() for the whole worker service time and has to
// be brought back by a normal socket wakeup: softirq -> runqueue -> (possibly)
// a C-state exit on an otherwise idle core. That wakeup is tens of
// microseconds at best and can be far worse on an idling box, it happens on
// EVERY awaited request, and it lands squarely in the unattributed gap between
// what the worker's own clock reports and what the spine measures as wait --
// the worker cannot see it and the spine cannot separate it from wire time.
// Spinning on a zero-timeout poll() for the tail of the wait means the bytes
// are consumed by a thread that is already on-core.
//
// Bit-exact: this only changes WHEN we call recv, never what is received, in
// what order requests are awaited, or in what order partials are folded. On
// timeout it falls through to exactly the same blocking pipe_recv_frame the
// unspun path uses, so behaviour on the slow path is unchanged too.
//
// Cost: it burns one core for up to the configured window per request. The
// useful setting is a little above the observed per-leg service time (worker
// service is ~0.8 ms/req today), and a value that large is only sane because
// the spine has nothing else to do while blocked. Start small (e.g. 200) to
// price the wakeup itself before paying for the whole service window.
const uint32_t s_await_spin_us = [] {
    const char * value = std::getenv("WP_AWAIT_SPIN_US");
    if (value == nullptr || value[0] == '\0') {
        return (uint32_t) 0;
    }
    const long parsed = std::atol(value);
    return parsed > 0 ? (uint32_t) parsed : (uint32_t) 0;
}();

// WP_DEFER_K = number of experts computed immediately per token.
// Unset / empty / non-positive => feature off (defer nothing).
int parse_wp_defer_k() {
    const char * value = std::getenv("WP_DEFER_K");
    if (value == nullptr || value[0] == '\0') {
        return 0;
    }
    char * end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    if (end == value || *end != '\0' || parsed < 0 || parsed > 1000000L) {
        return 0;
    }
    return (int) parsed;
}

// WP_STREAM_SEND_OVERLAP=1 (default off, current behaviour unchanged). Only
// meaningful together with WP_DISPATCH_STREAM (dispatch_stream_chunks_ > 1);
// see the stream_wire encode/issue branches below.
bool stream_send_overlap_enabled() {
    const char * value = std::getenv("WP_STREAM_SEND_OVERLAP");
    return value != nullptr && value[0] == '1';
}

int dispatch_chunks_enabled() {
    const char * value = std::getenv("WP_DISPATCH_CHUNKS");
    if (value == nullptr || value[0] == '\0') {
        return 1;
    }
    const int parsed = std::atoi(value);
    return parsed == 2 ? 2 : 1;
}

// WP_DISPATCH_STREAM: transport-level token pipelining. Zero means the legacy
// one-frame request; the worker caps the active value at 64 as well.
uint32_t dispatch_stream_chunks_enabled() {
    const char * value = std::getenv("WP_DISPATCH_STREAM");
    if (value == nullptr || value[0] == '\0') {
        return 0;
    }
    char * end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    if (end == value || *end != '\0' || parsed < 2) {
        return 0;
    }
    return (uint32_t) std::min(parsed, 64L);
}

// WP_DISPATCH_STREAM_MIN_TOKENS: narrowest request that gets chunked. Default
// 64. Measured 2026-09-01 (gates54 arm C): without this floor the spec-verify
// batches during decode (a handful of tokens, n_tokens > 1) were chunked into
// single-token requests and decode fell 13.1 -> 10.1 t/s. Same width-vs-decode
// conflation as WP_DEFER_MAX_WIDTH below.
uint32_t dispatch_stream_min_tokens() {
    static const uint32_t cached = [] {
        const char * value = std::getenv("WP_DISPATCH_STREAM_MIN_TOKENS");
        if (value == nullptr || value[0] == '\0') {
            return (uint32_t) 64;
        }
        char * end = nullptr;
        const long parsed = std::strtol(value, &end, 10);
        if (end == value || *end != '\0' || parsed < 2) {
            return (uint32_t) 64;
        }
        return (uint32_t) parsed;
    }();
    return cached;
}

// WP_EXPERT_PLAN_THREADS=N (default 1, current single-threaded behaviour
// byte-for-byte). Threads the assignment->worker classification loop in
// plan_requests() (choose_worker() plus a push_back that deep-copies each
// assignment's full n_tokens-length weight vector -- up to ~n_expert
// assignments of n_tokens floats each, real bytes moved, not a cheap loop).
// Only takes effect when WP_DISPATCH_STATIC_ASSIGN is on (the 2026-08-04
// default and the production config of record): choose_worker() is then a PURE
// function of (layer, expert) and does not read assigned_counts, so which
// thread classifies which assignment cannot change the result -- see
// choose_worker's own comment. Off (or forced off with WP_DISPATCH_STATIC_ASSIGN=0)
// falls back to nt=1 with a one-time warning, because the non-static-assign
// path's residency/assigned_counts balancing is order-dependent by design and
// parallelizing it would silently change worker choice, not just wall time.
int dispatch_plan_threads_enabled(bool static_assign) {
    const char * value = std::getenv("WP_EXPERT_PLAN_THREADS");
    if (value == nullptr || value[0] == '\0') {
        return 1;
    }
    const int parsed = std::atoi(value);
    if (parsed <= 1) {
        return 1;
    }
    if (!static_assign) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true)) {
            LLAMA_LOG_WARN(
                "expert dispatch: WP_EXPERT_PLAN_THREADS=%d ignored -- requires "
                "WP_DISPATCH_STATIC_ASSIGN=1 (choose_worker must be a pure "
                "function of layer,expert for parallel classification to stay "
                "order-independent)\n",
                parsed);
        }
        return 1;
    }
    return parsed;
}

// WP_DEFER_MAX_WIDTH = upper bound on n_tokens for a dispatch to be eligible
// for WP_DEFER_K deferral. Default 32.
//
// The gate used to be n_tokens == 1, meant to mean "this is decode, not
// prefill". With speculative decoding ON, a decode forward pass is a VERIFY
// BATCH of 1 + up to 7 draft tokens, never a single token -- so n_tokens == 1
// was never true here and the whole WP_DEFER_K mechanism was dead code in
// production. A batch wider than one token is not thereby a prompt: prefill
// dispatches the full ubatch (2048 tokens) in one shot, while the decode/
// spec-verify window is at most a couple dozen tokens, so width -- not
// exact-one -- is the real prefill/decode discriminator. This is the third
// time this same width/prompt conflation has been found in this codebase.
uint32_t defer_max_width_enabled() {
    const char * value = std::getenv("WP_DEFER_MAX_WIDTH");
    if (value == nullptr || value[0] == '\0') {
        return 32;
    }
    const int n = std::atoi(value);
    return n < 0 ? 0u : (uint32_t) n;
}

uint64_t elapsed_ns(dispatch_clock::time_point begin, dispatch_clock::time_point end) {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count();
}

// CLOCK_REALTIME, nanoseconds since epoch. Only ever read when
// dispatch_req_log_timeline_enabled() -- see its comment -- so it costs a
// syscall per request/frame only in that opt-in mode, never in a normal run.
// Two machines' CLOCK_REALTIME differ (NTP skew); scripts/wp-req-timeline.py
// estimates the offset offline via the min-latency method rather than
// trusting these to already agree.
uint64_t realtime_ns_now() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

std::string endpoint_label(const endpoint & value) {
    return value.host + ":" + std::to_string(value.port);
}

std::string assignment_experts(const std::vector<pipe_expert_assignment> & assignments) {
    std::ostringstream stream;
    for (size_t i = 0; i < assignments.size(); ++i) {
        if (i != 0) {
            stream << ",";
        }
        stream << assignments[i].expert_id;
    }
    return stream.str();
}

// Sum of io_ticks (ms) over all whole hardware disks (not partitions). A whole disk has
// /sys/block/<name> and a backing /sys/block/<name>/device; a partition has no /sys/block entry.
// Field layout matches the kernel docs:
//   0-based tokens: [0]=major [1]=minor [2]=name ... [12]=io_ticks [13]=weighted_ms
// Returns false if none found or /proc/diskstats unreadable.
bool is_whole_hardware_disk(const std::string & name) {
    std::error_code ec;
    return std::filesystem::exists("/sys/block/" + name, ec) &&
           std::filesystem::exists("/sys/block/" + name + "/device", ec);
}

bool sample_nvme_io_ticks(uint64_t & io_ticks_ms_sum) {
    std::ifstream in("/proc/diskstats");
    if (!in) {
        return false;
    }
    io_ticks_ms_sum = 0;
    bool any = false;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream fields(line);
        std::vector<std::string> tok;
        std::string              t;
        while (fields >> t) {
            tok.push_back(t);
        }
        if (tok.size() < 13) {
            continue;
        }
        const std::string & name = tok[2];
        if (!is_whole_hardware_disk(name)) {
            continue;
        }
        // io_ticks is token[12] (1-based field 13). Do NOT read 11 values after
        // name and then one more -- that lands on token[14], which is nearly
        // static under pure-read loads and yields util% ~ 0.0.
        char * end = nullptr;
        const unsigned long long io_ticks = std::strtoull(tok[12].c_str(), &end, 10);
        if (end == tok[12].c_str() || *end != '\0') {
            continue;
        }
        io_ticks_ms_sum += (uint64_t) io_ticks;
        any = true;
    }
    return any;
}

// Split assignments into immediate (top K by router weight per token) and deferred.
// An expert may appear in both with complementary per-token weight masks.
// When defer_k <= 0, all experts are immediate.
void split_immediate_deferred(const std::vector<pipe_expert_assignment> & assignments,
                              uint32_t                                   n_tokens,
                              int                                        defer_k,
                              std::vector<pipe_expert_assignment> &      immediate,
                              std::vector<pipe_expert_assignment> &      deferred,
                              size_t &                                   n_deferred_count) {
    immediate.clear();
    deferred.clear();
    n_deferred_count = 0;

    if (defer_k <= 0 || assignments.empty()) {
        immediate = assignments;
        return;
    }

    // per_token_immediate[token] = set of expert ids that are immediate for that token
    std::vector<std::set<int32_t>> per_token_immediate((size_t) n_tokens);

    for (uint32_t token = 0; token < n_tokens; ++token) {
        struct ranked {
            int32_t expert_id;
            float   weight;
        };
        std::vector<ranked> ranked_experts;
        ranked_experts.reserve(assignments.size());
        for (const pipe_expert_assignment & assignment : assignments) {
            const float w = assignment.weights[(size_t) token];
            if (w != 0.0f) {
                ranked_experts.push_back({ assignment.expert_id, w });
            }
        }
        std::stable_sort(ranked_experts.begin(), ranked_experts.end(),
                         [](const ranked & a, const ranked & b) {
                             if (a.weight != b.weight) {
                                 return a.weight > b.weight;
                             }
                             return a.expert_id < b.expert_id;
                         });
        const size_t keep = std::min((size_t) defer_k, ranked_experts.size());
        for (size_t i = 0; i < keep; ++i) {
            per_token_immediate[(size_t) token].insert(ranked_experts[i].expert_id);
        }
    }

    for (const pipe_expert_assignment & assignment : assignments) {
        pipe_expert_assignment imm;
        pipe_expert_assignment def;
        imm.expert_id = assignment.expert_id;
        def.expert_id = assignment.expert_id;
        imm.weights.assign((size_t) n_tokens, 0.0f);
        def.weights.assign((size_t) n_tokens, 0.0f);
        bool any_imm = false;
        bool any_def = false;
        for (uint32_t token = 0; token < n_tokens; ++token) {
            const float w = assignment.weights[(size_t) token];
            if (w == 0.0f) {
                continue;
            }
            if (per_token_immediate[(size_t) token].count(assignment.expert_id) != 0) {
                imm.weights[(size_t) token] = w;
                any_imm                     = true;
            } else {
                def.weights[(size_t) token] = w;
                any_def                     = true;
            }
        }
        if (any_imm) {
            immediate.push_back(std::move(imm));
        }
        if (any_def) {
            deferred.push_back(std::move(def));
            ++n_deferred_count;
        }
    }

    // Safety: never leave a token with zero immediate experts when K >= 1.
    // (Can happen if K is set but a token selected fewer than K -- already handled
    // by keep = min(K, size). If all went deferred somehow, fall back.)
    if (immediate.empty() && !assignments.empty()) {
        immediate = assignments;
        deferred.clear();
        n_deferred_count = 0;
    }
}

// A fully-encoded wire frame awaiting a writer thread. Only bytes are moved;
// the request itself (assignments / token_ids) lives on the dispatch thread and
// is untouched by the writer. seq_id is echoed so a writer failure can be
// reported against the request sequence without decoding the payload.
struct wire_frame {
    pipe_frame_type      type = PIPE_HELLO;
    uint64_t             seq_id = 0;
    int32_t              layer = -1;
    std::vector<uint8_t> payload;
    dispatch_clock::time_point enqueued_at{};
    // WP_DISPATCH_STREAM chunk index for a PIPE_EXPERT_DISPATCH_CHUNK frame;
    // UINT32_MAX (the default) for every other frame type. Only set at the
    // one enqueue site that knows it (the stream_send_overlap_ chunk loop);
    // exists so writer_log_ rows are joinable per chunk, not just per
    // request, when WP_DISPATCH_REQ_LOG_TIMELINE=1.
    uint32_t              chunk_index = UINT32_MAX;
};

}  // namespace

struct dispatcher::impl {
    static constexpr size_t speed_estimate_min_samples = 3;
    static constexpr size_t speed_estimate_window       = 8;
    static constexpr size_t speed_estimate_min_spread   = 2;

    struct speed_sample {
        size_t n = 0;
        double wait_ms = 0.0;
    };

    // D1 async issue: one FIFO writer thread per socket. The dispatch thread
    // enqueues fully-encoded frames and returns; the writer moves bytes. A
    // single writer per socket is what keeps frame bytes from interleaving on
    // the wire -- do NOT pool sockets across writer threads.
    struct socket_writer {
        pipe_socket_ptr    socket;   // own ref: poison()'s reset cannot free it mid-send
        std::string        endpoint;
        std::thread        thread;
        std::mutex         mutex;
        std::condition_variable cv;
        std::deque<wire_frame> queue;
        bool               stop    = false;
        bool               done    = false;
        bool               failed  = false;
        std::string        error_msg;
        // Backpressure cap. One layer of requests is <= ~3 frames per worker
        // (<= ~60 MB worst-case prefill) on the plain async_issue path, so a
        // full queue there means a wedged worker; fail loudly rather than grow
        // without bound. WP_STREAM_SEND_OVERLAP can legitimately enqueue up to
        // WP_DISPATCH_STREAM chunks for ONE request, so start_writers() raises
        // this per-writer when that knob is on instead of using one constant
        // for both mechanisms.
        size_t             max_queue = 8;
        // Bumped by enqueue_frame, matched by completed once writer_loop's
        // pipe_send_frame call for that frame returns. flush_writer() (see
        // below) waits for completed == enqueued rather than queue.empty(),
        // because queue.empty() alone is true the instant the writer thread
        // pops the last frame -- before it has actually sent it.
        uint64_t           enqueued  = 0;
        uint64_t           completed = 0;
    };

    // WP_CONCURRENT_ISSUE: one persistent sender thread per socket, but unlike
    // socket_writer above there is no queue -- a single job slot, posted then
    // joined by issue_requests() before it returns. See concurrent_issue_enabled()
    // for why this is a different shape from WP_ASYNC_ISSUE, not a copy of it.
    struct concurrent_sender {
        pipe_socket_ptr    socket;   // own ref, same reasoning as socket_writer's
        std::thread        thread;
        std::mutex         mutex;
        std::condition_variable cv;
        bool               stop      = false;
        bool               has_job   = false;
        bool               job_done  = true;
        bool               ok        = true;
        // Job description. Valid only while has_job is true; points directly
        // into the posting request's payload vectors (no copy) which outlive
        // the join because issue_requests() does not return until job_done.
        pipe_frame_type    type1 = PIPE_HELLO;
        pipe_frame_type    type2 = PIPE_HELLO;
        bool               has_second = false;
        uint64_t           seq_id = 0;
        const uint8_t *     data1 = nullptr;
        size_t              len1  = 0;
        const uint8_t *     data2 = nullptr;
        size_t              len2  = 0;
    };

    // WP_DISPATCH_RECV_AHEAD: per-chunk bookkeeping the reader thread records
    // while decoding, so the graph thread can replay write_request_log() /
    // layer_trace / in-flight accounting itself once the job is done -- see
    // recv_ahead_job below. The reader thread never touches req_log_,
    // dispatch_state, or layer_traces_ directly; only the graph thread does,
    // exactly as without this flag, just later (at fold time) instead of at
    // decode time.
    struct chunk_capture {
        dispatch_clock::time_point await_started_at{};
        dispatch_clock::time_point await_finished_at{};
        uint64_t                   hdr_done_ns    = 0;
        uint64_t                   response_bytes = 0;
        uint64_t                   unpack_ns      = 0;
        uint64_t                   decode_ns      = 0;
        uint64_t                   copy_ns        = 0;
        uint32_t                   want_start     = 0;
        uint32_t                   want_end       = 0;
        // Foldtail instrumentation: time from await_started_at (before
        // pipe_recv_frame()) to the point decode starts on this chunk, i.e.
        // the frame-receive-and-parse cost alone, separate from decode_ns/
        // copy_ns. See layer_trace_stats::recv_frame_ns.
        uint64_t                   recv_ns        = 0;
    };

    // One read-ahead job: everything a socket_reader thread (below) needs to
    // drain and ml8_4-decode ONE stream_wire request's chunks, entirely on
    // its own thread, without touching the planned_request the graph thread
    // owns or any dispatcher-wide mutable state (dispatch_state, req_log_,
    // layer_traces_, in_flight). Every field below is either read-only after
    // the graph thread posts the job (layer/total_rows/chunk_count/token_ids/
    // endpoint/assignment_desc -- plain copies, so the reader never has to
    // read a planned_request field the graph thread might concurrently
    // touch) or written ONLY by the reader thread before it sets `done`
    // (out/chunks/has_error/error_msg) and read ONLY by the graph thread
    // after it observes `done` under `mutex` -- the mutex/condition_variable
    // pair is the full memory fence between those two phases; no atomics are
    // needed beyond it. `out` is sized once, before the reader is handed the
    // job, and never resized afterward, so there is no resize-while-writing
    // hazard.
    struct recv_ahead_job {
        std::mutex               mutex;
        std::condition_variable  cv;
        bool                     done      = false;
        bool                     has_error = false;
        std::string              error_msg;
        std::vector<float>       out;
        std::vector<chunk_capture> chunks;

        int32_t                  layer       = -1;
        uint32_t                 total_rows  = 0;
        uint32_t                 chunk_count = 0;
        uint64_t                 seq_id      = 0;   // the dispatch's seq: every response frame must echo it
        std::vector<uint32_t>    token_ids;   // copy; empty means identity rows
        std::string              endpoint;
        std::string              assignment_desc;

        // Foldtail instrumentation (WP_DS4_LAYER_TRACE), written by the
        // reader thread ONLY before `done` is published, read by the graph
        // thread ONLY after -- same fence as `out`/`chunks` above.
        //
        // assign_ns: time in job.out.assign()'s zero-fill.
        uint64_t                 assign_ns              = 0;
        // last_frame_received_at: decode_started timestamp of the LAST
        // chunk (i.e. right after that chunk's pipe_recv_frame() returns).
        // Set only when the job completes without error before that chunk.
        dispatch_clock::time_point last_frame_received_at{};
        // tail_after_last_byte_ns: elapsed(last_frame_received_at, the
        // instant reader_loop() is about to publish `done`) -- see
        // layer_trace_stats::tail_after_last_byte_ns's comment.
        uint64_t                 tail_after_last_byte_ns = 0;
    };

    // WP_DISPATCH_RECV_AHEAD: one persistent reader thread per worker socket,
    // mirroring socket_writer's lifecycle (start/stop, failure latch,
    // shutdown-on-destruction) but for the RECEIVE side. A worker answers its
    // requests strictly in the order they were sent on its socket, so the
    // reader drains `jobs` front to back, one job at a time, each exactly as
    // a lone job always was. Several are queued when up to four dispatches are open
    // on the same worker (row-group lanes). The graph thread waits on each
    // job's own mutex/cv, not this one.
    struct socket_reader {
        pipe_socket_ptr                                 socket;
        std::string                                     endpoint;
        int                                             worker_index = -1;   // WP_SPINE_SPAN_TRACE aux
        std::thread                                     thread;
        std::mutex                                      mutex;
        std::condition_variable                         cv;
        bool                                            stop   = false;
        bool                                            failed = false; // latched by a failed job: the stream is not resynced
        std::string                                     error_msg;
        std::deque<std::shared_ptr<recv_ahead_job>>     jobs;   // FIFO, front is running
    };

    // WP_DISPATCH_DEVICE_PLANE (default off): two spine-side slots on the spine GPU, shared by every worker that
    // engages. Slot 0 = group 0 / non-lane dispatches, slot 1 = group 1. Each slot is its own ggml context and
    // buffer (buffer base == tensor data, so the whole allocation is one hipMalloc and one IPC handle).
    struct devplane_slot_state {
        ggml_context *          ctx    = nullptr;
        ggml_backend_buffer_t   buf    = nullptr;
        ggml_tensor *           tensor = nullptr;
        std::array<uint8_t, 64> handle{};
    };
    static constexpr size_t k_devplane_slots = 2;   // one per K=2 dispatch chunk (WP_DISPATCH_CHUNKS max)
    std::array<devplane_slot_state, k_devplane_slots> devplane_slots_{};
    bool     devplane_slots_ready_ = false;   // slots allocated and exported
    bool     devplane_engaged_     = false;   // at least one worker accepted the attach
    int      devplane_device_      = -1;      // spine device index the slots live on
    uint32_t devplane_max_tokens_  = 0;

    struct worker {
        endpoint                                 target;
        worker_info                              info;
        pipe_expert_hello                        hello;
        std::unique_ptr<inproc_backend>          inproc;
        pipe_socket_ptr                          socket;
        std::unique_ptr<pipe_expert_shm_ring>    shm;
        bool                                     devplane = false;   // attach accepted; rows may come from the slot
        std::unique_ptr<socket_writer>           writer;
        std::unique_ptr<socket_reader>           reader;   // WP_DISPATCH_RECV_AHEAD
        std::unique_ptr<concurrent_sender>       sender;
        // D9: residency LRU as std::list + unordered_map (key = layer<<32|expert)
        // instead of an O(n_slots) vector memmove per assignment. Dispatch-thread
        // only -- the writer threads never touch it.
        std::list<std::pair<int32_t, int32_t>>   resident_lru;
        std::unordered_map<uint64_t, std::list<std::pair<int32_t, int32_t>>::iterator> resident_map;
        std::array<speed_sample, speed_estimate_window> speed_history{};
        size_t                                   speed_history_next      = 0;
        size_t                                   speed_samples            = 0;
        size_t                                   speed_n_spread            = 0;
        double                                   estimated_fixed_ms        = 0.0;
        double                                   estimated_ms_per_expert   = 0.0;
        bool                                     speed_fit_valid            = false;
    };

    struct planned_request {
        int32_t                             layer = -1;
        size_t                              worker_index = 0;
        std::vector<pipe_expert_assignment> assignments;
        std::vector<uint8_t>                payload;
        std::vector<uint8_t>                begin_payload;
        std::vector<uint8_t>                acts_payload;
        // WP_DISPATCH_STREAM: complete token-range frames sent in order on
        // this request's socket. The vector is empty on the legacy path.
        std::vector<std::vector<uint8_t>>  stream_payloads;
        bool                                stream_wire = false;
        // WP_STREAM_SEND_OVERLAP: true once plan_requests() has already
        // enqueued every entry of stream_payloads onto this worker's writer
        // FIFO (in order). issue_requests() must not resend them -- it only
        // flush_writer()s to enforce the same "not sent yet" error contract
        // before returning.
        bool                                stream_sent_via_writer = false;
        // WP_DISPATCH_DEVICE_PLANE: payload/stream_payloads are PIPE_EXPERT_DEVPLANE_REQ/_CHUNK frames (control +
        // slot reference, no activation bytes). Selects the frame type at every send site in issue_requests.
        bool                                devplane_frame = false;
        // PER-REQUEST split-frame decision (2026-08-27). WP_SPLIT_FRAME used to
        // be a connection-lifetime latch, so EVERY request paid two frames --
        // but split-frame exists only to carry WP_DISPATCH_DEDUP_ACTIVATIONS,
        // and dedup is itself gated to n_tokens > WP_DISPATCH_DEDUP_MIN_TOKENS
        // (see dedup_publish_and_ref). Decode therefore paid the second frame
        // to enable a mechanism that then declined to run.
        //
        // THROUGHPUT CLAIM RETRACTED 2026-08-28. An earlier version of this
        // comment recorded "decode 6.88 -> 7.51 tok/s (+9.1%)" for latching
        // split-frame off. That number is WITHDRAWN: it was measured across
        // two spine loads, and the spine has a decode warm-up curve (~175
        // ms/tok cold falling to ~128 ms/tok as cumulative decode crosses
        // ~1200-1700 tokens) that confounded every A/B run that night. The
        // paired prefill figure (79.5 -> 71.1 tok/s) is confounded the same
        // way. Do not cite either number; do not re-derive a lever from them.
        //
        // This gate is kept on STRUCTURAL grounds only, which stand on their
        // own: below the dedup threshold the second frame carries a mechanism
        // that then declines to run, so it is a wasted packet per request on a
        // TCP_NODELAY socket. Its throughput effect is UNMEASURED. Any future
        // measurement must warm both arms past ~1700 decode tokens since the
        // last worker cycle and state the warm-up position alongside the number.
        //
        // Set from the same n_tokens threshold dedup uses, so prefill frames
        // are byte-identical to the latched behaviour and only decode changes.
        bool                                split_wire = false;
        dispatch_clock::time_point          issued_at;
        dispatch_clock::time_point          await_started_at;
        dispatch_clock::time_point          await_finished_at;
        uint64_t                            response_bytes = 0;
        uint64_t                            unpack_ns = 0;
        uint64_t                            wait_ns = 0;
        // WP_DISPATCH_REQ_LOG_TIMELINE=1 only (0 otherwise -- see
        // dispatch_req_log_timeline_enabled()). hdr_done_ns is the response
        // frame's header-recv-return steady_clock reading (pipe_recv_frame's
        // out-param), so
        //   ns_hdr_wait = elapsed_ns(await_started_at, hdr_done_ns-as-time_point)
        // is "request wire + worker queue + worker service" up to the moment
        // the response header lands, and the remainder up to
        // await_finished_at is response body transfer. await_started_realtime_ns
        // is CLOCK_REALTIME at await_started_at, for the offline clock-offset
        // estimate in scripts/wp-req-timeline.py.
        uint64_t                            hdr_done_ns = 0;
        uint64_t                            await_started_realtime_ns = 0;
        // SPINE-SIDE GATHER (2026-08-05). When non-empty, this request carries
        // only these token rows -- token_ids[r] is the ORIGINAL token index of
        // compacted row r -- and the returned partial is [token_ids.size() x
        // n_embd], which must be SCATTERED back through this map.
        //
        // Empty means identity: the request carries all n_tokens rows and the
        // partial sums in directly. Decode (n_tokens == 1) and any worker that
        // genuinely needs every row take this path, so they are bit-for-bit
        // unchanged.
        //
        // Deliberately NOT on the wire. The worker is oblivious: its assignments'
        // weight vectors are compacted by the same map, so it just sees a
        // narrower batch and returns a narrower partial. That keeps PIPE_VERSION
        // at 4 and means no worker rebuild.
        std::vector<uint32_t>               token_ids;

        // WP_DISPATCH_DEDUP_ACTIVATIONS (see dedup_publish_and_ref()). Set only
        // for requests this mechanism sent as PIPE_EXPERT_DISPATCH_ACTS_REF
        // instead of a normal ACTS. already_issued tells issue_requests() this
        // request's BEGIN+ACTS(-variant) pair was already put on the wire by
        // dedup_publish_and_ref() -- issue_requests must not send it again.
        bool                                 already_issued        = false;
        bool                                 dedup_role_secondary  = false;
        // At most one retry per request; see receive_partial's fallback branch.
        bool                                 dedup_retried         = false;
        // Ordinary (non-dedup) ACTS payload for the SAME activations this
        // request's ACTS_REF pointed at, built once at plan time so the
        // fallback in receive_partial never has to re-touch `activations` or
        // re-derive anything -- it resends literally the bytes this request
        // would have carried had dedup never been attempted.
        std::vector<uint8_t>                dedup_fallback_acts_payload;

        // In-process trunk workers: skip encode/TCP. Dispatch runs in
        // await/finish, not issue -- HIP graph capture is still open then.
        pipe_expert_dispatch_req            inproc_wire;
        // WP_TRUNK_INPROC_ASYNC_MIN_TOKENS: nonzero when issue submitted inproc_wire to the
        // engine (moved out of inproc_wire); await_response collects it. 0 = dispatch at wait.
        uint64_t                            inproc_ticket = 0;

        // WP_DISPATCH_RECV_AHEAD: set by start_recv_ahead() right after this
        // request is issued; non-null means a reader thread is (or will be)
        // draining/decoding this request's stream chunks concurrently.
        // receive_partial() checks this FIRST and, when set, takes the
        // fold_recv_ahead_result() path instead of touching the socket
        // itself. Touched only by the graph thread -- see recv_ahead_job's
        // comment for why the reader thread never needs to see this pointer.
        std::shared_ptr<recv_ahead_job>     recv_ahead_job_;
    };

    using dispatch_handle = dispatcher::dispatch_handle;
    static constexpr dispatch_handle k_invalid_handle = 0;

    struct dispatch_state {
        dispatch_handle              handle = k_invalid_handle;
        int32_t                      layer = -1;
        uint32_t                     chunk_index = 0;
        uint32_t                     n_tokens = 0;
        uint64_t                     seq_id = 0;
        uint64_t                     activation_count = 0;
        uint64_t                     dispatch_hash_seq_ = 0;
        uint64_t                     hash_pre = 0;
        size_t                       hash_reqs = 0;
        dispatch_stats                stats;
        std::vector<planned_request>  imm_requests;
        std::vector<planned_request>  def_requests;
        std::vector<float>            folded_prev;
        std::vector<size_t>           assigned_counts;
        dispatch_clock::time_point    wait_start{};
        dispatch_clock::time_point    req_dispatch_start_{};
    };

    struct temporal_layer_stats {
        std::vector<int32_t>           previous_experts;
        uint64_t                       n_pairs = 0;
        uint64_t                       sum_overlap = 0;
        std::array<uint64_t, 9>        hist{};
    };

    mutable std::mutex                   layer_trace_mutex_;
    std::map<int32_t, layer_trace_stats> layer_traces_;

    void reset_layer_trace(int32_t layer) {
        if (!layer_trace_enabled()) {
            return;
        }
        std::lock_guard<std::mutex> lock(layer_trace_mutex_);
        layer_traces_[layer] = {};
    }

    void add_layer_trace(int32_t layer, uint64_t layer_trace_stats::* field, uint64_t ns) {
        if (!layer_trace_enabled()) {
            return;
        }
        std::lock_guard<std::mutex> lock(layer_trace_mutex_);
        layer_traces_[layer].*field += ns;
    }

    layer_trace_stats layer_trace(int32_t layer) const {
        if (!layer_trace_enabled()) {
            return {};
        }
        std::lock_guard<std::mutex> lock(layer_trace_mutex_);
        const auto it = layer_traces_.find(layer);
        return it == layer_traces_.end() ? layer_trace_stats{} : it->second;
    }

    // Deferred requests issued at layer N, collected at layer N+1's dispatch.
    struct pending_deferred_batch {
        int32_t                      layer    = -1;
        uint64_t                     seq_id   = 0;
        uint32_t                     n_tokens = 0;
        std::vector<planned_request> requests;
        // Set when the successor layer begins collecting -- anything still
        // outstanding after the successor has already returned is late.
        bool                         fold_opened = false;
        bool                         fold_closed = false;
    };

    std::vector<worker>                                 workers;
    std::vector<worker_info>                            public_workers;
    // WP_ISSUE_WIDEST_FIRST: indices into `workers`, widest expert-range first.
    // Used ONLY to order the wire send in issue_requests; planning/harvest/fold
    // all keep worker-registration order, so the summed result is bit-exact.
    std::vector<size_t>                                 issue_order;
    std::map<int32_t, std::vector<std::vector<size_t>>> routes;
    std::map<std::string, size_t>                       machine_cursor;
    std::map<int32_t, temporal_layer_stats>              temporal_layers;
    dispatch_stats                                      last_stats;
    deferral_stats                                      deferral;
    prefetch_hint_stats                                 hint_stats;
    pending_deferred_batch                              pending_def;
    size_t                                              in_flight     = 0;
    // WP_ISSUE_OFFLOAD: begin_dispatch may run on the graph dispatcher's issue
    // thread while finish_dispatch runs on the graph thread (two different
    // handles). stats_mu_ guards in_flight, the gap accounting that
    // note_in_flight_delta() maintains, last_stats and the poison() counters.
    // residency_mu_ guards each worker's residency LRU and speed fit: written
    // by update_residency()/update_speed_estimate() (finish side), read by
    // choose_worker()'s balancing branch (plan side, shared). Lock order:
    // stats_mu_ -> dispatch_map_mutex_. Nothing else is shared between the two
    // threads; see offload_safe().
    mutable std::mutex                                  stats_mu_;
    mutable std::shared_mutex                           residency_mu_;
    int32_t                                             n_embd        = 0;
    int32_t                                             n_ff_exp      = 0;
    int32_t                                             n_expert      = 0;
    // Layers whose router is narrower than n_expert (MTP/NextN
    // stages route over fewer experts than the main stack). Coverage and assignment
    // checks for such a layer stop at its own count.
    std::map<int32_t, int32_t>                          layer_n_expert_;
    int32_t layer_expert_count(int32_t layer) const {
        const auto it = layer_n_expert_.find(layer);
        return it != layer_n_expert_.end() ? it->second : n_expert;
    }
    int32_t                                             n_expert_used = 0;
    int32_t                                             last_routed_layer = -1;
    // Host-provided last main-graph MoE layer that must not defer (no successor).
    // -1 => fall back to last_routed_layer from worker HELLO. Must be set to
    // hparams.n_layer()-1 so NextN/MTP layers advertised by
    // workers are not mistaken for the fold successor of the main stack.
    int32_t                                             last_no_defer_layer = -1;
    // Slice workers each retain every expert. Their per-expert partials are
    // linearly summed by the existing dispatcher accumulator.
    //
    // PER LAYER, not global. A mixed fleet (some layer bands served by slice
    // workers, other bands by full-width classic workers) means the mode is a
    // property of the LAYER's own
    // covering-worker set, not of the dispatcher's worker list as a whole.
    // Populated by build_routes() alongside `routes`, so a layer present in
    // one map is present in the other; consumers look it up with .at(layer)
    // rather than re-deriving it.
    std::map<int32_t, bool>                             layer_slice_mode;
    // WP_LOCAL_EXPERT_OWNER: per-layer local table (1 = local). Built once in build_routes().
    // Empty map = feature off.
    std::map<int32_t, std::vector<uint8_t>>             local_expert_masks;
    // WP_DISPATCH_ALLOW_LOCAL_ONLY: last main-stack layer (n_layer-1), -1 = unknown.
    int32_t                                             local_universe_last_layer_ = -1;
    // Set by connect() when the worker connect is skipped (no remote endpoint at all).
    bool                                                no_remote_endpoints = false;
    // WP_DISPATCH_ALLOW_LOCAL_ONLY=1 with WP_LOCAL_EXPERT_OWNER: layers 0..local_universe_last_layer_ are
    // routed on top of the worker-claimed set. A layer no worker claims is legal only when the local owner holds
    // every one of its experts (build_routes then gives it an empty route table; begin_dispatch never sees it).
    bool local_only_universe_enabled() const {
        const char * gate  = std::getenv("WP_DISPATCH_ALLOW_LOCAL_ONLY");
        const char * owner = std::getenv("WP_LOCAL_EXPERT_OWNER");
        return gate != nullptr && gate[0] == '1' && owner != nullptr && owner[0] != '\0' &&
               local_universe_last_layer_ >= 0;
    }
    std::set<int32_t> local_route_layers(const std::set<int32_t> & claimed) const {
        std::set<int32_t> layers = claimed;
        if (local_only_universe_enabled()) {
            for (int32_t layer = 0; layer <= local_universe_last_layer_; ++layer) {
                layers.insert(layer);
            }
        }
        return layers;
    }
    const std::vector<uint8_t> * local_mask_of(int32_t layer) const {
        if (local_expert_masks.empty()) {
            return nullptr;
        }
        const auto it = local_expert_masks.find(layer);
        return it != local_expert_masks.end() ? &it->second : nullptr;
    }
    int                                                 defer_k_value = 0;
    uint32_t                                            defer_max_width_ = 32;
    std::string                                         model_identity;
    std::atomic<bool>                                   poisoned{ false };
    bool                                                collect_stats = false;
    bool                                                speed_split   = false;
    // WP_DISPATCH_STATIC_ASSIGN, latched once per dispatcher. Read by BOTH
    // choose_worker and send_prefetch_hints -- one field so a hint can never be
    // routed by a different rule than the request that follows it.
    bool                                                static_assign = true;
    // WP_EXPERT_PLAN_THREADS latch; see dispatch_plan_threads_enabled(). Depends
    // on static_assign, so it is declared (and constructed) after it.
    int                                                 plan_threads_ = 1;
    // WP_STREAM_SEND_OVERLAP latch (2026-09-25). See start_writers()/
    // stream_wire handling below: reuses the WP_ASYNC_ISSUE socket_writer FIFO
    // to enqueue a WP_DISPATCH_STREAM chunk the moment it is encoded, instead
    // of collecting every worker's every chunk before any send begins.
    bool                                                stream_send_overlap_ = false;
    bool                                                hint_inflight = false;
    bool                                                stats_logging = false;
    // WP_ASYNC_ISSUE latch (D1). True => issue/hint frames go through per-socket
    // writer threads instead of blocking send() on the dispatch thread.
    bool                                                async_issue = false;
    // WP_CONCURRENT_ISSUE latch. See concurrent_issue_enabled() for the design
    // note. Forced off when async_issue is also requested (mutually exclusive:
    // both would try to put THIS request's frames on the wire through a
    // different mechanism) -- enforced in the constructor, not on the dispatch
    // path.
    bool                                                concurrent_issue = false;
    // WP_UNPACK_OVERLAP latch. See unpack_overlap_enabled() for the full
    // design note. Latched once, like the other flags above, so a per-layer
    // getenv never appears on the dispatch path.
    bool                                                unpack_overlap = false;
    // WP_DISPATCH_RECV_AHEAD latch; see recv_ahead_enabled() for the full
    // design note. Latched once, like the other flags above.
    bool                                                recv_ahead_ = false;

    // WP_RECV_AHEAD_NO_ZERO buffer pool (see recv_ahead_no_zero_enabled()).
    // Generic std::vector<float> recycler: acquire_recv_ahead_buffer() pops
    // (or allocates) on a reader thread when it starts a new recv-ahead
    // job's job.out; release_recv_ahead_buffer() pushes back on the GRAPH
    // thread once scatter_add() has read a folded partial and it is provably
    // no longer referenced (see harvest_partials()/collect_pending_deferred()/
    // accumulate_partial()'s release calls right after their scatter_add()).
    // Popping happens on N reader threads concurrently (one per worker);
    // pushing happens on the one graph thread; the mutex is the only thing
    // that needs to be safe for that, and the critical section is a single
    // vector pop_back/push_back -- never a resize or touch of the buffer's
    // contents while the lock is held.
    std::mutex                                          recv_ahead_pool_mutex_;
    std::vector<std::vector<float>>                      recv_ahead_pool_;
    static constexpr size_t                              k_recv_ahead_pool_max = 8;

    std::vector<float> acquire_recv_ahead_buffer(size_t n) {
        std::vector<float> buf;
        {
            std::lock_guard<std::mutex> lock(recv_ahead_pool_mutex_);
            if (!recv_ahead_pool_.empty()) {
                buf = std::move(recv_ahead_pool_.back());
                recv_ahead_pool_.pop_back();
            }
        }
        // resize(), not assign(n, 0.0f): when the pooled buffer's capacity
        // already covers `n`, this only changes size -- no zero-fill, no
        // reallocation. If `n` exceeds the pooled buffer's old size, the
        // newly appended tail elements ARE zero-value-initialized by
        // std::vector, but that is a bounded, shrinking cost as the pool
        // warms up to the run's steady-state chunk size, not a per-request
        // full zero-fill. A cold `buf` (pool empty) default-constructs and
        // resize() then value-initializes the whole thing once -- the same
        // one-time cost assign() would have paid, just not repeated.
        buf.resize(n);
        return buf;
    }

    void release_recv_ahead_buffer(std::vector<float> && buf) {
        std::lock_guard<std::mutex> lock(recv_ahead_pool_mutex_);
        if (recv_ahead_pool_.size() < k_recv_ahead_pool_max) {
            recv_ahead_pool_.push_back(std::move(buf));
        }
    }

    bool                                                split_frame = false;
    // WP_DISPATCH_DEDUP_ACTIVATIONS latch. Requires split_frame (the mechanism
    // extends the BEGIN/ACTS split with two more per-machine-role ACTS
    // variants) and is incompatible with async_issue's writer-thread queue --
    // dedup_publish_and_ref() does its own synchronous send+recv of the
    // publish ack on the dispatch thread, which a writer thread could reorder
    // against. Both are enforced where dedup_activations is latched, in the
    // constructor, so a request never has to re-check them.
    bool                                                dedup_activations = false;
    uint32_t                                            dedup_min_tokens_ = 32;
    uint32_t                                            dispatch_stream_chunks_ = 0;
    int                                                 dispatch_chunks_ = 1;
    // machine -> indices into `workers` sharing that machine, precomputed once
    // (machine membership is a property of the worker set, not of any one
    // dispatch). Only machines with >= 2 workers matter to dedup; kept as a
    // plain map indexed by machine string, filtered per-layer against which of
    // those workers are actually covering the layer being dispatched.
    std::map<std::string, std::vector<size_t>>          machine_workers_;
    // Per-worker static-assign weight (D6.3), default 1 = current behaviour.
    // WP_DISPATCH_WEIGHTS="port=w[,port=w...]", WP_DISPATCH_BIAS_PORT=port:w
    // and the deprecated alias WP_DISPATCH_BIAS_1070=N (see parse_worker_weights). Indexed by workers[] index.
    std::vector<int>                                    worker_weights_;
    // Off unless WP_DISPATCH_DECODE_PORT is set: the ctor always assigns this from the env, so no machine's port is a default.
    int                                                 decode_prefer_port_ = 0;
    uint32_t                                            decode_max_tokens_  = 8;
    uint64_t                                            temporal_n_pairs = 0;
    uint64_t                                            temporal_sum_overlap = 0;
    std::array<uint64_t, 9>                             temporal_hist{};
    FILE *                                              routing_dump_ =
        s_routing_dump_path != nullptr ? fopen(s_routing_dump_path, "a") : nullptr;
    int32_t                                             routing_dump_last_layer_ = -1;
    uint64_t                                            routing_dump_step_ = 0;

    // Per-request wire log; see accumulate_partial. Off unless WP_DISPATCH_REQ_LOG
    // is set, so it costs nothing in a normal run.
    FILE *                                              req_log_ = [] {
        const char * p = std::getenv("WP_DISPATCH_REQ_LOG");
        return (p != nullptr && p[0] != '\0') ? fopen(p, "w") : (FILE *) nullptr;
    }();
    FILE *                                              writer_log_ = [] {
        const char * p = std::getenv("WP_DISPATCH_REQ_LOG");
        return (p != nullptr && p[0] != '\0') ? fopen((std::string(p) + ".writer").c_str(), "w") : (FILE *) nullptr;
    }();
    std::mutex                                          writer_log_mutex_;
    // See dispatch_req_log_timeline_enabled(); latched once so every log call
    // site pays only a bool read to decide whether to take the extra columns.
    const bool                                          req_log_timeline_ = dispatch_req_log_timeline_enabled();

    // Gap accounting: time spent with in_flight == 0.
    bool                       gap_at_zero = false;
    dispatch_clock::time_point gap_zero_since{};
    bool                       window_active = false;
    uint64_t                   window_io_ticks_begin = 0;
    dispatch_clock::time_point window_wall_begin{};
    bool                       window_sample_ok = false;

    explicit impl(const std::vector<endpoint> & endpoints, const std::map<int32_t, int32_t> & layer_n_expert,
                  int32_t last_layer, int32_t n_embd_hint, int32_t n_ff_exp_hint,
                  int32_t n_expert_hint, int32_t n_expert_used_hint) :
                speed_split(speed_split_enabled()),
                static_assign(static_assign_enabled()),
                plan_threads_(dispatch_plan_threads_enabled(static_assign)),
                stream_send_overlap_(stream_send_overlap_enabled()),
                hint_inflight(hint_inflight_enabled()),
                async_issue(async_issue_enabled()),
                unpack_overlap(unpack_overlap_enabled()),
                recv_ahead_(recv_ahead_enabled()),
                dispatch_stream_chunks_(dispatch_stream_chunks_enabled()),
                dispatch_chunks_(dispatch_chunks_enabled()) {
        layer_n_expert_ = layer_n_expert;
        local_universe_last_layer_ = last_layer;
        // WP_DISPATCH_ALLOW_LOCAL_ONLY: with no worker connected, n_expert is otherwise only learned from HELLO
        // (0 here), which makes every layer's expert count 0. The model's n_expert is the hint.
        if (local_only_universe_enabled()) {
            n_embd        = n_embd_hint;
            n_ff_exp      = n_ff_exp_hint;
            n_expert      = n_expert_hint;
            n_expert_used = n_expert_used_hint;
        }
        if (dispatch_chunks_ > 1) {
            if (!static_assign) {
                static_assign = true;
                LLAMA_LOG_WARN(
                             "expert dispatch: WP_DISPATCH_STATIC_ASSIGN=0 disabled while dispatch chunks are active\n");
            }
            if (async_issue) {
                async_issue = false;
                LLAMA_LOG_WARN(
                             "expert dispatch: WP_ASYNC_ISSUE=1 disabled while dispatch chunks are active\n");
            }
            if (s_dedup_activations) {
                LLAMA_LOG_WARN(
                             "expert dispatch: WP_DISPATCH_DEDUP_ACTIVATIONS=1 disabled while dispatch chunks are active\n");
            }
            if (const char * overlap = std::getenv("WP_EXPERT_OVERLAP");
                overlap != nullptr && overlap[0] == '1') {
                LLAMA_LOG_WARN(
                             "expert dispatch: WP_EXPERT_OVERLAP=1 is incompatible with chunked dispatch; "
                             "worker launch must set WP_EXPERT_OVERLAP=0\n");
            }
            LLAMA_LOG_WARN(
                         "expert dispatch: chunked dispatch requires WP_WORKER_PIPELINE=1 "
                         "in the worker launch environment; the spine cannot verify that setting\n");
        }
        decode_prefer_port_ = decode_prefer_port_enabled();
        if (unpack_overlap) {
            std::fprintf(stderr,
                         "expert dispatch: WP_UNPACK_OVERLAP=1 -- decoding worker partials as they "
                         "arrive (poll order), folding in fixed worker order (bit-exact); forward-"
                         "budget ns_wait may now include decode cost that used to show as ns_unpack\n");
        }
        if (recv_ahead_) {
            std::fprintf(stderr,
                         "expert dispatch: WP_DISPATCH_RECV_AHEAD=1 -- a per-worker reader thread "
                         "drains+decodes WP_DISPATCH_STREAM chunks as they arrive; graph thread still "
                         "folds in fixed request order (bit-exact); does NOT cover WP_DEFER_K, "
                         "dedup-retry, or WP_EXPERT_WIRE_GPU_UNPACK (see recv_ahead_enabled())\n");
        }
        concurrent_issue = concurrent_issue_enabled() && !async_issue;
        if (concurrent_issue_enabled() && !concurrent_issue) {
            std::fprintf(stderr,
                         "expert dispatch: WP_CONCURRENT_ISSUE requested but disabled "
                         "(mutually exclusive with WP_ASYNC_ISSUE)\n");
        }
        decode_max_tokens_  = decode_max_tokens_enabled();
        const int connect_retry_s = dispatch_connect_retry_seconds();
        const auto connect_deadline = dispatch_clock::now() + std::chrono::seconds(connect_retry_s);
        split_frame = split_frame_enabled();
        // See the field comment: dedup requires split_frame and is mutually
        // exclusive with async_issue by construction, not by a runtime check
        // on the dispatch path.
        dedup_activations = dispatch_chunks_ > 1 ? false :
            s_dedup_activations && split_frame && !async_issue && dispatch_stream_chunks_ == 0;
        dedup_min_tokens_ = s_dedup_min_tokens;
        if (s_dedup_activations && !dedup_activations) {
            LLAMA_LOG_WARN(
                         "expert dispatch: WP_DISPATCH_DEDUP_ACTIVATIONS requested but disabled "
                         "(requires WP_SPLIT_FRAME=1, WP_ASYNC_ISSUE unset, and WP_DISPATCH_STREAM unset)\n");
        }
        stats_logging = dispatch_stats_enabled();
        collect_stats = stats_logging || speed_split;
        defer_k_value     = parse_wp_defer_k();
        if (dispatch_chunks_ > 1 && defer_k_value > 0) {
            defer_k_value = 0;
            std::fprintf(stderr,
                         "expert dispatch: WP_DEFER_K disabled while dispatch chunks are active\n");
        }
        deferral.defer_k  = defer_k_value;
        defer_max_width_  = defer_max_width_enabled();

        if (endpoints.empty()) {
            throw std::invalid_argument("expert dispatcher requires at least one worker endpoint");
        }
        if (!pipe_transport_init()) {
            throw std::runtime_error("expert dispatcher failed to initialize TCP transport");
        }

        // WP_DISPATCH_ALLOW_LOCAL_ONLY=1: when the local owner holds every routed expert of every main-stack
        // layer, no remote worker is needed at all. Skip the connect (and so HELLO and every send) entirely.
        bool skip_connect = false;
        if (local_only_universe_enabled()) {
            const std::set<int32_t> universe = local_route_layers({});
            build_local_expert_masks(universe);
            skip_connect = true;
            for (int32_t layer : universe) {
                if (layer_expert_count(layer) <= 0) {
                    continue;
                }
                const std::vector<uint8_t> * mask = local_mask_of(layer);
                if (mask == nullptr || std::find(mask->begin(), mask->end(), (uint8_t) 0) != mask->end()) {
                    skip_connect = false;
                    break;
                }
            }
            if (skip_connect) {
                std::fprintf(stderr, "expert dispatch: WP_DISPATCH_ALLOW_LOCAL_ONLY=1: local owner holds every "
                                     "routed expert of layers 0..%d; no remote worker is connected\n",
                             (int) local_universe_last_layer_);
            }
        }

        no_remote_endpoints = skip_connect;

        std::set<std::string> seen_endpoints;
        for (endpoint target : (skip_connect ? std::vector<endpoint>{} : endpoints)) {
            if (target.host.empty() || target.port <= 0 || target.port > 65535) {
                throw std::invalid_argument("expert dispatcher has an invalid worker endpoint");
            }
            if (target.machine.empty()) {
                target.machine = target.host;
            }
            const std::string label = endpoint_label(target);
            if (!seen_endpoints.insert(label).second) {
                throw std::invalid_argument("expert dispatcher repeats worker " + label);
            }

            worker connected;
            connected.target        = target;
            connected.info.endpoint = label;
            connected.info.machine  = target.machine;
            if (g_inproc_factory != nullptr) {
                connected.inproc = g_inproc_factory(target);
            }
            if (connected.inproc) {
                connected.hello = connected.inproc->hello();
                std::fprintf(stderr,
                             "expert dispatch: in-process worker %s experts=%d..%d slots=%u layers=%zu\n",
                             label.c_str(),
                             connected.hello.expert_first, connected.hello.expert_last,
                             connected.hello.n_slots, connected.hello.layers.size());
                devplane_attach_inproc(connected, label);
            } else {
            bool retryable_connect = false;
            do {
                connected.socket = pipe_socket_t::connect(target.host.c_str(), target.port, &retryable_connect);
                if (connected.socket || !retryable_connect || connect_retry_s == 0 ||
                    dispatch_clock::now() >= connect_deadline) {
                    break;
                }
                const auto remaining = std::chrono::duration_cast<std::chrono::seconds>(
                    connect_deadline - dispatch_clock::now()).count();
                std::fprintf(stderr, "expert dispatch: waiting for workers (%llds left)\n",
                             (long long) std::max<int64_t>(0, remaining));
                const auto retry_delay = std::chrono::duration_cast<dispatch_clock::duration>(
                    std::chrono::seconds(2));
                std::this_thread::sleep_for(std::min(retry_delay,
                                                      connect_deadline - dispatch_clock::now()));
            } while (true);
            if (!connected.socket) {
                throw std::runtime_error("expert dispatcher failed to connect to worker " + label);
            }

            pipe_frame_type      type;
            uint64_t             seq_id = 0;
            std::vector<uint8_t> payload;
            if (!pipe_recv_frame(*connected.socket, type, seq_id, payload)) {
                throw std::runtime_error("expert dispatcher worker " + label + " died before HELLO");
            }
            if (type == PIPE_ERROR) {
                const pipe_error error = pipe_decode_error(payload.data(), payload.size());
                throw std::runtime_error("expert dispatcher worker " + label + " rejected HELLO: " + error.msg);
            }
            if (type != PIPE_HELLO || seq_id != 0) {
                throw std::runtime_error("expert dispatcher worker " + label + " sent an invalid HELLO frame");
            }
            try {
                connected.hello = pipe_decode_expert_hello(payload.data(), payload.size());
            } catch (const std::exception & error) {
                throw std::runtime_error("expert dispatcher worker " + label +
                                         " has an invalid HELLO: " + error.what());
            }
            if (connected.hello.role != PIPE_EXPERT_ROLE_WORKER) {
                throw std::runtime_error("expert dispatcher peer " + label + " is not an expert worker");
            }
            }
            if (connected.hello.role != PIPE_EXPERT_ROLE_WORKER) {
                throw std::runtime_error("expert dispatcher peer " + label + " is not an expert worker");
            }

            if (workers.empty()) {
                n_embd         = connected.hello.n_embd;
                n_ff_exp       = connected.hello.n_ff_exp;
                n_expert       = connected.hello.n_expert;
                n_expert_used  = connected.hello.n_expert_used;
                model_identity = connected.hello.model_identity;
            } else if (connected.hello.n_embd != n_embd || connected.hello.n_ff_exp != n_ff_exp ||
                       connected.hello.n_expert != n_expert || connected.hello.n_expert_used != n_expert_used ||
                       connected.hello.model_identity != model_identity) {
                throw std::runtime_error("expert dispatcher worker " + label +
                                         " does not match the first worker's model identity and hparams");
            }

            connected.info.expert_first   = connected.hello.expert_first;
            connected.info.expert_last    = connected.hello.expert_last;
            connected.info.n_slots        = connected.hello.n_slots;
            connected.info.layers         = connected.hello.layers;
            connected.info.shard_identity = connected.hello.shard_identity;

            if (!connected.inproc) {
            pipe_expert_hello client = connected.hello;
            client.role              = PIPE_EXPERT_ROLE_CLIENT;
            client.expert_first      = -1;
            client.expert_last       = -1;
            client.n_slots           = 0;
            client.layers.clear();
            client.coverage.clear();
            client.shm_name.clear();
            client.shm_tokens         = 0;
            // WP_DISPATCH_DEVICE_PLANE tail belongs to the worker's advertisement, not the spine's client HELLO.
            client.devplane_flags     = 0;
            client.pci_bus_id.clear();
            std::vector<uint8_t> payload = pipe_encode_expert_hello(client);
            if (!pipe_send_frame(*connected.socket, PIPE_HELLO, 0, payload.data(), payload.size())) {
                throw std::runtime_error("expert dispatcher failed to send HELLO to worker " + label);
            }

            pipe_frame_type type;
            uint64_t        seq_id = 0;
            if (!pipe_recv_frame(*connected.socket, type, seq_id, payload)) {
                throw std::runtime_error("expert dispatcher worker " + label + " died during HELLO");
            }
            if (type != PIPE_EXPERT_HELLO_ACK || seq_id != 0) {
                throw std::runtime_error("expert dispatcher worker " + label +
                                         " sent an invalid expert HELLO acknowledgement");
            }
            pipe_expert_hello_ack ack;
            try {
                ack = pipe_decode_expert_hello_ack(payload.data(), payload.size());
            } catch (const std::exception & error) {
                throw std::runtime_error("expert dispatcher worker " + label +
                                         " sent an invalid expert HELLO acknowledgement: " + error.what());
            }
            if (!ack.accepted) {
                throw std::runtime_error("expert dispatcher worker " + label +
                                         " rejected HELLO: " + ack.reason);
            }
            }

            if (local_shm_enabled() && endpoint_is_local(target.host) &&
                !connected.hello.shm_name.empty()) {
                connected.shm = pipe_expert_shm_ring::attach(connected.hello.shm_name);
                if (!connected.shm) {
                    std::fprintf(stderr,
                                 "expert dispatch: local shm attach failed for %s; using TCP\n",
                                 label.c_str());
                }
            }

            // WP_DISPATCH_DEVICE_PLANE (default off): attach the worker to the spine-side slots if it engages.
            devplane_try_attach(connected, label);

            public_workers.push_back(connected.info);
            workers.push_back(std::move(connected));
        }

        doorbell_setup();

        // WP_ISSUE_WIDEST_FIRST: precompute a widest-slice-first SEND order from
        // the width already advertised in HELLO (expert_last-expert_first+1). A
        // malformed/never-set range sorts LAST (width 0). Ties break by original
        // registration index (stable) so the order is deterministic across runs.
        // Default (flag off) keeps registration order == the endpoint-string
        // order. Send order only; the partial fold stays registration-ordered.
        issue_order.resize(workers.size());
        std::iota(issue_order.begin(), issue_order.end(), (size_t) 0);
        if (s_issue_widest_first) {
            const auto width = [this](size_t i) -> int64_t {
                const int32_t f = workers[i].info.expert_first;
                const int32_t l = workers[i].info.expert_last;
                return (f >= 0 && l >= f) ? (int64_t) l - (int64_t) f + 1 : 0;
            };
            std::stable_sort(issue_order.begin(), issue_order.end(),
                             [&](size_t a, size_t b) { return width(a) > width(b); });
        }

        for (size_t i = 0; i < workers.size(); ++i) {
            machine_workers_[workers[i].info.machine].push_back(i);
        }
        build_routes();
        parse_worker_weights();
        if (decode_prefer_port_ > 0 && decode_max_tokens_ > 0) {
            std::fprintf(stderr,
                         "expert dispatch: decode n_tokens<=%u prefers port %d (WP_DISPATCH_DECODE_PORT)\n",
                         (unsigned) decode_max_tokens_, decode_prefer_port_);
        }
        start_writers();
        start_readers();
        start_concurrent_senders();
    }

    // Normal destruction lets queued frames drain before joining writers.
    ~impl() {
        stop_writers(false);
        stop_readers(false);
        stop_concurrent_senders();
        if (req_log_ != nullptr) fclose(req_log_);
        if (writer_log_ != nullptr) fclose(writer_log_);
        if (routing_dump_ != nullptr) fclose(routing_dump_);
        devplane_free_slots();
    }

    // ---- WP_DOORBELL: shm ring shared with the single worker (pipe-doorbell.h) ----------------------------

    std::unique_ptr<pipe_doorbell_segment> doorbell_seg;
    bool                                   doorbell_engaged = false;
    float                                  doorbell_clamp   = 0.0f;

    static bool doorbell_gate_on() {
        static const bool on = [] {
            const char * e = std::getenv("WP_DOORBELL");
            return e != nullptr && std::strcmp(e, "1") == 0;
        }();
        return on;
    }

    static size_t doorbell_align(size_t v) {
        return pipe_doorbell_round_up(v, PIPE_DOORBELL_ALIGN);
    }

    static void doorbell_refuse(const std::string & why) {
        std::fprintf(stderr, "WARN expert dispatch: WP_DOORBELL refused: %s; using the socket path\n", why.c_str());
    }

    // Runs once, after every worker connected. The ring protocol carries one routing table to one worker socket, so it
    // engages only when the layout has exactly one worker socket (a protocol requirement, refused explicitly otherwise).
    // Any failure leaves the
    // connection on the socket path (doorbell_engaged stays false). Ring blocks are allocated here, for every ring entry,
    // so the table is complete at ATTACH.
    void doorbell_setup() {
        if (!doorbell_gate_on()) {
            return;
        }
        std::string why;
        if (!wp_doorbell_prereqs_ok(&why)) {
            doorbell_refuse(why);
            return;
        }
        if (workers.size() != 1 || workers[0].inproc || !workers[0].socket) {
            doorbell_refuse("needs exactly one worker socket (have " + std::to_string(workers.size()) + ")");
            return;
        }
        const int64_t depth = wp_doorbell_ring_depth();
        const int64_t cap   = wp_doorbell_ring_cap_tokens();
        if (n_embd <= 0 || n_expert_used <= 0 || depth <= 0 || cap <= 0) {
            doorbell_refuse("unknown n_embd or n_expert_used, or WP_WAIT_RING_SLOTS is 0");
            return;
        }
        const size_t n_e       = (size_t) n_embd;
        const size_t k         = (size_t) n_expert_used;
        const size_t row_bytes = pipe_expert_wire_row_bytes(n_embd);
        const size_t ucap      = (size_t) cap;
        const size_t per_entry = doorbell_align(sizeof(ggml_wait_ctrl)) + doorbell_align(ucap * n_e * 4) +
                                 doorbell_align(ucap * row_bytes) + 2 * doorbell_align(ucap * k * 4) +
                                 doorbell_align(ucap);
        const size_t tag_bytes = doorbell_align((size_t) wp_doorbell_tag_slots() * sizeof(int32_t));
        const size_t bytes = pipe_doorbell_round_up(PIPE_DOORBELL_HEADER_BYTES + (size_t) depth * per_entry + tag_bytes,
                                                    PIPE_DOORBELL_PAGE);

        static std::atomic<uint32_t> seg_seq{ 0 };
        const std::string name = "/llpp-db-" + std::to_string((long) getpid()) + "-" +
                                 std::to_string(seg_seq.fetch_add(1, std::memory_order_relaxed));
        std::string err;
        std::unique_ptr<pipe_doorbell_segment> seg = pipe_doorbell_segment::create(name, bytes, &err);
        if (!seg) {
            doorbell_refuse("shm create failed: " + err);
            return;
        }
        // Unset WP_DOORBELL_DEVICE: the spine GPU whose PCI bus id is the worker's (the device its ops run on). Same
        // bus-id match as devplane_try_attach(). An explicit WP_DOORBELL_DEVICE (a physical HIP ordinal, as
        // register_device() takes it) always wins. No default ordinal: with no match there is no device to register.
        const char * dev_env = std::getenv("WP_DOORBELL_DEVICE");
        int          device  = -1;   // physical HIP ordinal
        if (dev_env != nullptr && dev_env[0] != '\0') {
            device = std::atoi(dev_env);
        } else {
            const std::string & bus = workers[0].hello.pci_bus_id;
            const int n_devices = ggml_backend_cuda_get_device_count != nullptr ? ggml_backend_cuda_get_device_count() : 0;
            int found = -1;   // ggml device id of the matched GPU
            std::string available;
            for (int d = 0; d < n_devices; ++d) {
                char dbus[32] = {};
                if (ggml_backend_cuda_devplane_pci_bus_id == nullptr || !ggml_backend_cuda_devplane_pci_bus_id(d, dbus, sizeof(dbus))) {
                    continue;
                }
                available += (available.empty() ? "" : ", ") + std::string("device ") + std::to_string(d) + "=" + dbus;
                if (found < 0 && !bus.empty() && bus == dbus) {
                    found = d;
                }
            }
            if (found < 0) {
                throw std::runtime_error("WP_DOORBELL: no GPU has the worker's pci bus id '" + bus +
                                         "' (available: " + (available.empty() ? std::string("none") : available) +
                                         "); set WP_DOORBELL_DEVICE explicitly");
            }
            device = hip_physical_ordinal(found);
            if (device < 0) {
                throw std::runtime_error("WP_DOORBELL: GPU " + std::to_string(found) + " (pci bus id '" + bus +
                                         "') has no physical HIP ordinal; set WP_DOORBELL_DEVICE explicitly");
            }
        }
        if (device < 0 || !seg->register_device(device, &err)) {
            doorbell_refuse("register on device " + std::to_string(device) + " failed: " + err);
            return;
        }
        // The GPU ops take host pointers as device pointers. Only engage when the two address spaces coincide.
        if (seg->device_base() != seg->host_base()) {
            doorbell_refuse("device address differs from host address; the publish and wait ops need host pointers");
            return;
        }
        for (int64_t r = 0; r < depth; ++r) {
            pipe_doorbell_slot s;
            const uint32_t ri = (uint32_t) r;
            const bool ok =
                seg->alloc(sizeof(ggml_wait_ctrl), PIPE_DOORBELL_KIND_WAIT_CTRL, -1, 0, ri, &s, &err) &&
                seg->alloc(ucap * n_e * 4, PIPE_DOORBELL_KIND_WAIT_DATA, -1, 0, ri, &s, &err) &&
                seg->alloc(ucap * row_bytes, PIPE_DOORBELL_KIND_RING_PACKED, -1, 0, ri, &s, &err) &&
                seg->alloc(ucap * k * 4, PIPE_DOORBELL_KIND_RING_IDS, -1, 0, ri, &s, &err) &&
                seg->alloc(ucap * k * 4, PIPE_DOORBELL_KIND_RING_WTS, -1, 0, ri, &s, &err) &&
                seg->alloc(ucap, PIPE_DOORBELL_KIND_RING_VALID, -1, 0, ri, &s, &err);
            if (!ok) {
                doorbell_refuse("segment alloc failed: " + err);
                return;
            }
        }

        // Tag -> layer table (see the graph's publish build). Key: OPAQUE, layer -1, group 0, ring_index 0.
        {
            pipe_doorbell_slot s;
            if (!seg->alloc(tag_bytes, PIPE_DOORBELL_KIND_OPAQUE, -1, 0, 0, &s, &err)) {
                doorbell_refuse("segment alloc failed (tag table): " + err);
                return;
            }
        }

        const char * clamp_env = std::getenv("WP_DOORBELL_SWIGLU_CLAMP");
        pipe_expert_doorbell_attach attach;
        attach.shm_name    = seg->name();
        attach.shm_size    = (uint64_t) seg->size();
        attach.swiglu_clamp = (clamp_env != nullptr && clamp_env[0] != '\0') ? (float) std::atof(clamp_env) : 0.0f;
        attach.slots       = seg->slots();

        worker & w = workers[0];
        try {
            const std::vector<uint8_t> payload = pipe_encode_expert_doorbell_attach(attach);
            if (!pipe_send_frame(*w.socket, PIPE_EXPERT_DOORBELL_ATTACH, 0, payload.data(), payload.size())) {
                doorbell_refuse("failed to send DOORBELL_ATTACH");
                return;
            }
            pipe_frame_type type = PIPE_HELLO;
            uint64_t        seq_id = 0;
            std::vector<uint8_t> reply;
            if (!pipe_recv_frame(*w.socket, type, seq_id, reply) || type != PIPE_EXPERT_DOORBELL_ATTACH_ACK || seq_id != 0) {
                doorbell_refuse("worker sent no DOORBELL_ATTACH_ACK");
                return;
            }
            const pipe_expert_doorbell_attach_ack ack = pipe_decode_expert_doorbell_attach_ack(reply.data(), reply.size());
            if (!ack.accepted) {
                doorbell_refuse("worker refused: " + ack.reason);
                return;
            }
        } catch (const std::exception & e) {
            doorbell_refuse(std::string("attach exchange failed: ") + e.what());
            return;
        }
        doorbell_seg     = std::move(seg);
        doorbell_clamp   = attach.swiglu_clamp;
        doorbell_engaged = true;
        std::fprintf(stderr, "WARN expert dispatch: WP_DOORBELL engaged (shm %s, %lld ring entries x %lld tokens, device %d)\n",
                     name.c_str(), (long long) depth, (long long) cap, device);
    }

    // ---- WP_DISPATCH_DEVICE_PLANE (items 3-4) -------------------------------------------------------------

    static bool devplane_gate_on() {
        static const bool on = [] {
            const char * e = std::getenv("WP_DISPATCH_DEVICE_PLANE");
            return e != nullptr && std::strcmp(e, "1") == 0;
        }();
        return on;
    }

    // WP_DISPATCH_DEVICE_PLANE_MAX_TOKENS: slot capacity in tokens. Default 8192 (the production prefill ubatch).
    static uint32_t devplane_env_max_tokens() {
        static const uint32_t v = [] {
            const char * e = std::getenv("WP_DISPATCH_DEVICE_PLANE_MAX_TOKENS");
            const long n = (e != nullptr && e[0] != '\0') ? std::strtol(e, nullptr, 10) : 8192;
            return n > 0 ? (uint32_t) n : (uint32_t) 8192;
        }();
        return v;
    }

    // One WARN per refusal. The worker stays on the host path.
    static bool devplane_refuse(const std::string & label, const std::string & why) {
        std::fprintf(stderr, "WARN expert dispatch: WP_DISPATCH_DEVICE_PLANE refused for %s: %s; using the host path\n",
                     label.c_str(), why.c_str());
        return false;
    }

    void devplane_free_slots() {
        g_spine_device.store(-1);
        for (devplane_slot_state & s : devplane_slots_) {
            if (s.buf != nullptr) {
                ggml_backend_buffer_free(s.buf);
            }
            if (s.ctx != nullptr) {
                ggml_free(s.ctx);
            }
            s = devplane_slot_state{};
        }
        devplane_slots_ready_ = false;
    }

    // Allocates the two slots on the spine GPU `device` (plain device allocations through its CUDA buffer type) and
    // exports their base pointers. Called once, by the first worker that passes the checks in devplane_try_attach().
    bool devplane_alloc_slots(int device, std::string & why) {
        if (ggml_backend_cuda_devplane_ipc_get_handle == nullptr || ggml_backend_cuda_buffer_type == nullptr) {
            why = "this build has no HIP IPC device plane";
            return false;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_cuda_buffer_type(device);
        if (buft == nullptr) {
            why = "no CUDA buffer type for spine device " + std::to_string(device);
            return false;
        }
        const uint32_t max_tokens = devplane_env_max_tokens();
        for (devplane_slot_state & s : devplane_slots_) {
            ggml_init_params params{ ggml_tensor_overhead() + 64, nullptr, true };
            s.ctx = ggml_init(params);
            if (s.ctx == nullptr) {
                why = "ggml_init failed for a device-plane slot";
                devplane_free_slots();
                return false;
            }
            s.tensor = ggml_new_tensor_2d(s.ctx, GGML_TYPE_F32, n_embd, (int64_t) max_tokens);
            s.buf = ggml_backend_alloc_ctx_tensors_from_buft(s.ctx, buft);
            if (s.buf == nullptr || s.tensor->data == nullptr) {
                why = "device allocation of " + std::to_string((size_t) n_embd * max_tokens * sizeof(float)) +
                      " bytes failed on spine device " + std::to_string(device);
                devplane_free_slots();
                return false;
            }
            if (!ggml_backend_cuda_devplane_ipc_get_handle(s.tensor->data, s.handle.data())) {
                why = "hipIpcGetMemHandle failed for a device-plane slot";
                devplane_free_slots();
                return false;
            }
        }
        devplane_device_     = device;
        g_spine_device.store(device);
        devplane_max_tokens_ = max_tokens;
        devplane_slots_ready_ = true;
        return true;
    }

    // Attaches one freshly connected worker to the device plane. Returns true when the worker engaged; every refusal
    // logs one WARN and leaves the worker on the host path. Silent (no-op) when the gate is off or the worker is
    // in-process. Runs on the connect path, after HELLO_ACK.
    bool devplane_try_attach(worker & w, const std::string & label) {
        if (!devplane_gate_on() || w.inproc || !w.socket) {
            return false;
        }
        if ((w.hello.devplane_flags & 1u) == 0u || w.hello.pci_bus_id.empty()) {
            return devplane_refuse(label, "worker does not advertise the device plane");
        }
        if (ggml_backend_cuda_get_device_count == nullptr || ggml_backend_cuda_devplane_pci_bus_id == nullptr ||
            ggml_backend_cuda_devplane_unified_memory == nullptr) {
            return devplane_refuse(label, "this build has no HIP device plane");
        }
        int spine_device = -1;
        const int n_devices = ggml_backend_cuda_get_device_count();
        for (int d = 0; d < n_devices && spine_device < 0; ++d) {
            char bus[32] = {};
            if (ggml_backend_cuda_devplane_pci_bus_id(d, bus, sizeof(bus)) && w.hello.pci_bus_id == bus) {
                spine_device = d;
            }
        }
        if (spine_device < 0) {
            return devplane_refuse(label, "no spine GPU has pci bus id " + w.hello.pci_bus_id);
        }
        if (ggml_backend_cuda_devplane_unified_memory()) {
            return devplane_refuse(label, "GGML_CUDA_ENABLE_UNIFIED_MEMORY is on (slots need plain device allocations)");
        }
        if (devplane_slots_ready_ && spine_device != devplane_device_) {
            return devplane_refuse(label, "its GPU differs from the device of the slots already allocated");
        }
        if (!devplane_slots_ready_) {
            std::string why;
            if (!devplane_alloc_slots(spine_device, why)) {
                return devplane_refuse(label, why);
            }
        }

        pipe_expert_devplane_attach attach;
        attach.max_tokens = devplane_max_tokens_;
        attach.n_embd     = (uint32_t) n_embd;
        for (const devplane_slot_state & s : devplane_slots_) {
            attach.handles.push_back(s.handle);
        }
        const std::vector<uint8_t> payload = pipe_encode_expert_devplane_attach(attach);
        if (!pipe_send_frame(*w.socket, PIPE_EXPERT_DEVPLANE_ATTACH, 0, payload.data(), payload.size())) {
            throw std::runtime_error("expert dispatcher failed to send the device-plane attach to worker " + label);
        }
        pipe_frame_type type = PIPE_HELLO;
        uint64_t        seq_id = 0;
        std::vector<uint8_t> reply;
        if (!pipe_recv_frame(*w.socket, type, seq_id, reply)) {
            throw std::runtime_error("expert dispatcher worker " + label + " died during the device-plane attach");
        }
        if (type != PIPE_EXPERT_DEVPLANE_ATTACH_ACK || seq_id != 0) {
            throw std::runtime_error("expert dispatcher worker " + label + " sent an invalid device-plane attach reply");
        }
        const pipe_expert_devplane_attach_ack ack = pipe_decode_expert_devplane_attach_ack(reply.data(), reply.size());
        if (!ack.accepted) {
            return devplane_refuse(label, "worker refused: " + ack.reason);
        }
        w.devplane        = true;
        devplane_engaged_ = true;
        std::fprintf(stderr,
                     "WARN expert dispatch: WP_DISPATCH_DEVICE_PLANE engaged for %s (spine device %d, %d slots x %u tokens, n_embd %d)\n",
                     label.c_str(), devplane_device_, (int) devplane_slots_.size(), devplane_max_tokens_, (int) n_embd);
        return true;
    }

    // In-process worker (WP_TRUNK_INPROC): same process, same GPU as the spine. No HELLO/attach frames and no IPC: its
    // requests carry the slot's own device pointer (plan_requests). Engaged only when the worker's GPU is a spine GPU.
    bool devplane_attach_inproc(worker & w, const std::string & label) {
        if (!devplane_gate_on() || !w.inproc) {
            return false;
        }
        if (w.hello.pci_bus_id.empty()) {
            return devplane_refuse(label, "in-process worker reports no pci bus id");
        }
        if (ggml_backend_cuda_get_device_count == nullptr || ggml_backend_cuda_devplane_pci_bus_id == nullptr ||
            ggml_backend_cuda_devplane_unified_memory == nullptr) {
            return devplane_refuse(label, "this build has no HIP device plane");
        }
        int spine_device = -1;
        const int n_devices = ggml_backend_cuda_get_device_count();
        for (int d = 0; d < n_devices && spine_device < 0; ++d) {
            char bus[32] = {};
            if (ggml_backend_cuda_devplane_pci_bus_id(d, bus, sizeof(bus)) && w.hello.pci_bus_id == bus) {
                spine_device = d;
            }
        }
        if (spine_device < 0) {
            return devplane_refuse(label, "no spine GPU has pci bus id " + w.hello.pci_bus_id);
        }
        if (ggml_backend_cuda_devplane_unified_memory()) {
            return devplane_refuse(label, "GGML_CUDA_ENABLE_UNIFIED_MEMORY is on (slots need plain device allocations)");
        }
        if (devplane_slots_ready_ && spine_device != devplane_device_) {
            return devplane_refuse(label, "its GPU differs from the device of the slots already allocated");
        }
        if (!devplane_slots_ready_) {
            std::string why;
            if (!devplane_alloc_slots(spine_device, why)) {
                return devplane_refuse(label, why);
            }
        }
        w.devplane        = true;
        devplane_engaged_ = true;
        std::fprintf(stderr,
                     "WARN expert dispatch: WP_DISPATCH_DEVICE_PLANE engaged in-process for %s (spine device %d, %d slots x %u tokens)\n",
                     label.c_str(), devplane_device_, (int) devplane_slots_.size(), devplane_max_tokens_);
        return true;
    }

    // Slot tensor for `slot` (0 or 1), or nullptr when the plane is off or nothing engaged.
    ggml_tensor * devplane_slot(int32_t slot) const {
        if (!devplane_engaged_ || slot < 0 || slot >= (int32_t) devplane_slots_.size()) {
            return nullptr;
        }
        return devplane_slots_[(size_t) slot].tensor;
    }

    // Residency key (layer, expert) -> uint64 for the D9 LRU map.
    static uint64_t residency_key(int32_t layer, int32_t expert) {
        return ((uint64_t) (uint32_t) layer << 32) | (uint32_t) expert;
    }

    // Parse WP_DISPATCH_WEIGHTS, WP_DISPATCH_BIAS_PORT and WP_DISPATCH_BIAS_1070 into per-worker
    // static-assign weights (D6.3). Keyed by the port of each worker's endpoint
    // (host:port); default weight 1 = current uniform behaviour. A weight is
    // clamped to >= 1. Never throws: a malformed knob degrades to the default.
    void parse_worker_weights() {
        worker_weights_.assign(workers.size(), 1);
        auto apply_by_port = [this](int port, int weight) {
            if (port <= 0 || weight < 1) {
                return;
            }
            for (size_t i = 0; i < workers.size(); ++i) {
                const size_t colon = workers[i].info.endpoint.rfind(':');
                if (colon == std::string::npos) {
                    continue;
                }
                const int wport = std::atoi(workers[i].info.endpoint.c_str() + colon + 1);
                if (wport == port) {
                    worker_weights_[i] = std::max(worker_weights_[i], weight);
                }
            }
        };
        if (const char * w = std::getenv("WP_DISPATCH_WEIGHTS"); w != nullptr && w[0] != '\0') {
            std::istringstream stream(w);
            std::string        item;
            while (std::getline(stream, item, ',')) {
                const size_t eq = item.find('=');
                if (eq == std::string::npos || eq == 0) {
                    continue;
                }
                apply_by_port(std::atoi(item.substr(0, eq).c_str()),
                              std::atoi(item.substr(eq + 1).c_str()));
            }
        }
        // WP_DISPATCH_BIAS_PORT=<port>:<weight>: general form of the bias knob for any worker port. Malformed
        // entries are ignored, like WP_DISPATCH_WEIGHTS.
        if (const char * p = std::getenv("WP_DISPATCH_BIAS_PORT"); p != nullptr && p[0] != '\0') {
            const std::string spec(p);
            const size_t colon = spec.find(':');
            if (colon != std::string::npos && colon > 0) {
                apply_by_port(std::atoi(spec.substr(0, colon).c_str()), std::atoi(spec.substr(colon + 1).c_str()));
            }
        }
        // DEPRECATED alias: WP_DISPATCH_BIAS_1070=N == WP_DISPATCH_BIAS_PORT=<port>:N. Use WP_DISPATCH_BIAS_PORT.
        // The port comes from WP_DISPATCH_BIAS_1070_PORT when set. Unset, it is the legacy value 8803 -- kept only so
        // existing configs keep their meaning, and it is the one and only place that port literal appears.
        if (const char * b = std::getenv("WP_DISPATCH_BIAS_1070"); b != nullptr && b[0] != '\0') {
            static constexpr int k_legacy_bias_1070_port = 8803;
            const char * lp = std::getenv("WP_DISPATCH_BIAS_1070_PORT");
            const bool have_port = lp != nullptr && lp[0] != '\0';
            const int legacy_port = have_port ? std::atoi(lp) : k_legacy_bias_1070_port;
            static std::atomic<bool> warned{false};
            if (!warned.exchange(true)) {
                std::fprintf(stderr,
                             "WARN expert dispatch: WP_DISPATCH_BIAS_1070 is DEPRECATED; use WP_DISPATCH_BIAS_PORT=<port>:<weight>"
                             " instead. Applying weight %s to port %d (%s).\n",
                             b, legacy_port,
                             have_port ? "from WP_DISPATCH_BIAS_1070_PORT"
                                       : "legacy default, set WP_DISPATCH_BIAS_1070_PORT to override");
            }
            apply_by_port(legacy_port, std::atoi(b));
        }
    }

    void start_writers() {
        // WP_STREAM_SEND_OVERLAP also needs a socket_writer per worker (it
        // enqueues stream chunks to the same FIFO async_issue uses) even when
        // async_issue itself is off -- see the stream_wire encode branch in
        // plan_requests() and its issue_requests() counterpart below.
        if (!async_issue && !stream_send_overlap_) {
            return;
        }
        try {
            for (worker & value : workers) {
                if (!value.socket) {
                    continue;
                }
                value.writer.reset(new socket_writer{});
                value.writer->socket = value.socket;   // own ref for the thread
                value.writer->endpoint = value.info.endpoint;
                if (stream_send_overlap_ && dispatch_stream_chunks_ > 1) {
                    // One request can enqueue up to dispatch_stream_chunks_
                    // chunks before issue_requests's flush_writer() drains
                    // them; async_issue's 8-frame cap (sized for <=2
                    // frames/request on the split_wire path) is too small for
                    // that. +8 keeps headroom for a following request's BEGIN/
                    // ACTS or plain frame landing before the flush runs.
                    value.writer->max_queue = std::max<size_t>(8, (size_t) dispatch_stream_chunks_ + 8);
                }
                socket_writer * w = value.writer.get();
                w->thread = std::thread([this, w]() { writer_loop(w); });
            }
        } catch (...) {
            // std::thread construction can throw (rare resource exhaustion). Stop
            // whatever writers did start so no thread is left running into impl
            // storage when the constructor unwinds. Threads already joined are a
            // no-op (not joinable).
            stop_writers(true);
            throw;
        }
    }

    void stop_writers(bool immediate) {
        for (worker & value : workers) {
            socket_writer * w = value.writer.get();
            if (!w) {
                continue;
            }
            {
                std::lock_guard<std::mutex> lock(w->mutex);
                w->stop = true;
            }
            w->cv.notify_all();
        }
        const auto deadline = dispatch_clock::now() + std::chrono::seconds(3);
        if (!immediate) {
            for (worker & value : workers) {
                socket_writer * w = value.writer.get();
                if (!w) {
                    continue;
                }
                std::unique_lock<std::mutex> lock(w->mutex);
                w->cv.wait_until(lock, deadline, [w]() { return w->done; });
            }
        }
        for (worker & value : workers) {
            socket_writer * w = value.writer.get();
            if (!w) {
                continue;
            }
            std::lock_guard<std::mutex> lock(w->mutex);
            if (!w->done && w->socket) {
                w->socket->shutdown();
            }
        }
        for (worker & value : workers) {
            socket_writer * w = value.writer.get();
            if (!w) {
                continue;
            }
            if (w->thread.joinable()) {
                w->thread.join();
            }
            w->socket.reset();
        }
    }

    // Writer thread body: pop one encoded frame at a time and send it. On send
    // failure, record it and exit -- the dispatch thread observes the failure at
    // the next enqueue or await_response entry and poisons. Never throws.
    void writer_loop(socket_writer * w) {
        pipe_span::ThreadGuard span_role(pipe_span::ROLE_WRITER);
        while (true) {
            pipe_span::set_state(pipe_span::S_WR_IDLE, -1, 0, 0);
            wire_frame frame;
            bool       have = false;
            {
                std::unique_lock<std::mutex> lock(w->mutex);
                w->cv.wait(lock, [w]() {
                    return w->stop || w->failed || !w->queue.empty();
                });
                if (w->failed) {
                    break;
                }
                if (!w->queue.empty()) {
                    frame = std::move(w->queue.front());
                    w->queue.pop_front();
                    have = true;
                } else if (w->stop) {
                    break;
                }
            }
            if (!have) {
                continue;
            }
            pipe_span::set_state(pipe_span::S_WR_SEND, frame.layer, (uint32_t) frame.seq_id, (int64_t) frame.payload.size());
            const dispatch_clock::time_point send_started = dispatch_clock::now();
            const uint64_t send_started_realtime_ns = req_log_timeline_ ? realtime_ns_now() : 0;
            const bool send_ok = pipe_send_frame(*w->socket, frame.type, frame.seq_id,
                                                 frame.payload.data(), frame.payload.size());
            pipe_span::set_state(pipe_span::S_WR_BOOK, frame.layer, (uint32_t) frame.seq_id, 0);
            if (layer_trace_enabled() && frame.layer >= 0) {
                add_layer_trace(frame.layer, &layer_trace_stats::send_ns,
                                elapsed_ns(send_started, dispatch_clock::now()));
            }
            if (writer_log_ != nullptr) {
                std::lock_guard<std::mutex> log_lock(writer_log_mutex_);
                // Columns 1-6 (always): ns_queued (enqueue -> send start),
                // ns_send (send start -> send returns), frame type, seq_id,
                // payload bytes, endpoint. WP_DISPATCH_REQ_LOG_TIMELINE=1
                // appends two more: chunk_index (UINT32_MAX for non-chunk
                // frames) and CLOCK_REALTIME ns at send_started, so
                // scripts/wp-req-timeline.py can join a chunk's send against
                // the worker's own WP_REQ_LOG_TIMELINE=1 row and estimate the
                // cross-host clock offset.
                fprintf(writer_log_, "%llu %llu %u %llu %zu %s",
                        (unsigned long long) elapsed_ns(frame.enqueued_at, send_started),
                        (unsigned long long) elapsed_ns(send_started, dispatch_clock::now()),
                        (unsigned) frame.type, (unsigned long long) frame.seq_id,
                        frame.payload.size(), w->endpoint.c_str());
                if (req_log_timeline_) {
                    fprintf(writer_log_, " %u %llu", frame.chunk_index,
                            (unsigned long long) send_started_realtime_ns);
                }
                fprintf(writer_log_, "\n");
                fflush(writer_log_);
            }
            if (!send_ok) {
                std::lock_guard<std::mutex> lock(w->mutex);
                if (!w->failed) {
                    w->failed     = true;
                    w->error_msg  = "writer send failed on seq_id " + std::to_string(frame.seq_id);
                }
                break;
            }
            {
                std::lock_guard<std::mutex> lock(w->mutex);
                ++w->completed;
            }
            w->cv.notify_all();
        }
        {
            std::lock_guard<std::mutex> lock(w->mutex);
            w->done = true;
        }
        w->cv.notify_all();
    }

    // WP_DISPATCH_RECV_AHEAD: start one persistent reader thread per worker
    // socket. Mirrors start_writers()'s shape exactly (see stop_readers()/
    // reader_loop() below for the rest of the lifecycle).
    void start_readers() {
        if (!recv_ahead_) {
            return;
        }
        try {
            for (worker & value : workers) {
                if (!value.socket || value.inproc) {
                    continue;
                }
                value.reader.reset(new socket_reader{});
                value.reader->socket   = value.socket;
                value.reader->endpoint = value.info.endpoint;
                value.reader->worker_index = (int) (&value - workers.data());
                socket_reader * r = value.reader.get();
                r->thread = std::thread([this, r]() { reader_loop(r); });
            }
        } catch (...) {
            stop_readers(true);
            throw;
        }
    }

    // Mirrors stop_writers(): signal stop, optionally wait for any in-flight
    // job to finish on its own, then shutdown() any socket still mid-job so a
    // reader blocked in pipe_recv_frame wakes up, then join every thread.
    void stop_readers(bool immediate) {
        for (worker & value : workers) {
            socket_reader * r = value.reader.get();
            if (!r) {
                continue;
            }
            {
                std::lock_guard<std::mutex> lock(r->mutex);
                r->stop = true;
            }
            r->cv.notify_all();
        }
        const auto deadline = dispatch_clock::now() + std::chrono::seconds(3);
        if (!immediate) {
            for (worker & value : workers) {
                socket_reader * r = value.reader.get();
                if (!r) {
                    continue;
                }
                std::unique_lock<std::mutex> lock(r->mutex);
                r->cv.wait_until(lock, deadline, [r]() { return r->jobs.empty(); });
            }
        }
        for (worker & value : workers) {
            socket_reader * r = value.reader.get();
            if (!r) {
                continue;
            }
            std::lock_guard<std::mutex> lock(r->mutex);
            if (!r->jobs.empty() && r->socket) {
                r->socket->shutdown();
            }
        }
        for (worker & value : workers) {
            socket_reader * r = value.reader.get();
            if (!r) {
                continue;
            }
            if (r->thread.joinable()) {
                r->thread.join();
            }
            r->socket.reset();
        }
    }

    // Reader thread body: take the front queued job, run it to completion (success or
    // error -- run_recv_ahead_job() never throws), publish `done` under the
    // JOB's own mutex (not `r->mutex` -- the graph thread waits on the job
    // directly and must never have to touch a worker's reader lock), then take the next
    // one, and wait when the queue is empty. Never throws.
    void reader_loop(socket_reader * r) {
        pipe_span::ThreadGuard span_role(pipe_span::ROLE_RA_READER);
        for (;;) {
            std::shared_ptr<recv_ahead_job> job;
            pipe_span::set_state(pipe_span::S_RA_IDLE, -1, 0, r->worker_index);
            {
                std::unique_lock<std::mutex> lock(r->mutex);
                r->cv.wait(lock, [r]() { return r->stop || !r->jobs.empty(); });
                if (r->jobs.empty()) {
                    break;
                }
                job = r->jobs.front();
            }
            const int64_t span_job_t0 = pipe_span::now_ns();
            run_recv_ahead_job(*r, *job);
            pipe_span::span(pipe_span::K_RA_JOB, job->layer, (uint32_t) job->seq_id, span_job_t0, pipe_span::now_ns(), r->worker_index);
            pipe_span::set_state(pipe_span::S_RA_BOOK, job->layer, (uint32_t) job->seq_id, r->worker_index);
            // a failed job leaves its stream unread past the error, so nothing queued behind it can be
            // matched to its response: latch the reader and fail every queued job
            std::deque<std::shared_ptr<recv_ahead_job>> rest;
            std::string                                 fail_msg;
            {
                std::lock_guard<std::mutex> lock(r->mutex);
                r->jobs.pop_front();
                if (job->has_error && !r->failed) {
                    r->failed    = true;
                    r->error_msg = job->error_msg;
                }
                if (r->failed) {
                    rest.swap(r->jobs);
                    fail_msg = "expert dispatcher worker " + r->endpoint + " reader failed: " + r->error_msg;
                }
            }
            {
                std::lock_guard<std::mutex> lock(job->mutex);
                // Foldtail instrumentation: measured as late as possible,
                // right before `done` becomes visible, so it captures every
                // bit of reader_loop() bookkeeping after the last chunk's
                // bytes actually arrived (see layer_trace_stats::
                // tail_after_last_byte_ns). Zero cost when layer_trace_
                // enabled() is false (one branch, no clock read).
                if (layer_trace_enabled() && !job->has_error && !job->chunks.empty()) {
                    job->tail_after_last_byte_ns =
                        elapsed_ns(job->last_frame_received_at, dispatch_clock::now());
                }
                job->done = true;
            }
            job->cv.notify_all();
            for (const std::shared_ptr<recv_ahead_job> & queued : rest) {
                {
                    std::lock_guard<std::mutex> lock(queued->mutex);
                    queued->has_error = true;
                    queued->error_msg = fail_msg;
                    queued->done      = true;
                }
                queued->cv.notify_all();
            }
            r->cv.notify_all();   // wake stop_readers()'s wait_until on an empty queue
        }
    }

    // Post one job to a worker's reader thread, behind any jobs already queued there. Jobs go out in the
    // order the worker receives them, so its responses come back in that order too (see socket_reader).
    // start_recv_ahead() calls this right after issue_requests() sent each dispatch's immediate requests.
    // The bound covers the open dispatches on each socket (k_max_open_dispatches = 4, two jobs each), with headroom.
    static constexpr size_t k_recv_ahead_queue_max = 8;

    void post_recv_ahead_job(worker & value, std::shared_ptr<recv_ahead_job> job) {
        socket_reader * r = value.reader.get();
        if (!r) {
            throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                     " has no reader thread (WP_DISPATCH_RECV_AHEAD requires a live socket)");
        }
        {
            std::lock_guard<std::mutex> lock(r->mutex);
            if (r->failed) {
                throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                         " reader failed: " + r->error_msg);
            }
            if (r->jobs.size() >= k_recv_ahead_queue_max) {
                throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                         " reader queue is full (" + std::to_string(k_recv_ahead_queue_max) +
                                         " outstanding requests)");
            }
            r->jobs.push_back(std::move(job));
        }
        r->cv.notify_one();
    }

    // Drain and ml8_4-decode ONE stream_wire request's chunks. Runs entirely
    // on the reader thread, touching only `job` (private to this call until
    // `done` is published) and `r->socket` (this worker's socket, owned for
    // the duration of the job -- see post_recv_ahead_job()'s at-most-one-job
    // invariant). Mirrors receive_partial()'s stream_wire loop exactly for
    // the CPU (non-GPU-unpack) path -- same shape checks, same non-finite
    // check, same error text -- because pipe_decode_expert_partial_chunk()
    // is called with keep_ml8_4_packed=false here unconditionally (see
    // recv_ahead_enabled()'s note on why the GPU device-dequant path is
    // skipped rather than shared across reader threads).
    void run_recv_ahead_job(socket_reader & r, recv_ahead_job & job) {
        const uint32_t chunk_count = job.chunk_count;
        const uint32_t total_rows  = job.total_rows;
        const size_t   total_values = (size_t) total_rows * (size_t) n_embd;
        // Foldtail instrumentation: layer_trace_stats::assign_zero_ns. Cheap
        // enough (one clock read either side of an assign() we do anyway)
        // to leave ungated -- add_layer_trace() at fold time is where the
        // WP_DS4_LAYER_TRACE gate actually lives, matching decode_ns/copy_ns
        // below.
        const dispatch_clock::time_point assign_started = dispatch_clock::now();
        if (recv_ahead_no_zero_enabled()) {
            // See recv_ahead_no_zero_enabled()'s comment: chunk geometry
            // always tiles [0, total_rows) with no gaps when every chunk
            // decodes successfully, so a stale/pooled buffer is fully
            // overwritten before fold_recv_ahead_result() (which never
            // folds on job.has_error) can observe it. No zero-fill needed.
            job.out = acquire_recv_ahead_buffer(total_values);
        } else {
            job.out.assign(total_values, 0.0f);
        }
        job.assign_ns = elapsed_ns(assign_started, dispatch_clock::now());
        job.chunks.reserve(chunk_count);
        std::vector<uint8_t> payload;
        for (uint32_t chunk_index = 0; chunk_index < chunk_count; ++chunk_index) {
            chunk_capture cap;
            pipe_span::set_state(pipe_span::S_RA_RECV, job.layer, (uint32_t) job.seq_id, r.worker_index);
            cap.await_started_at = dispatch_clock::now();
            pipe_frame_type type;
            uint64_t        seq_id_recv = 0;
            uint64_t        hdr_done_ns = 0;
            if (!pipe_recv_frame(*r.socket, type, seq_id_recv, payload, &hdr_done_ns)) {
                job.has_error = true;
                job.error_msg = "expert dispatcher worker " + job.endpoint +
                                 " died while computing expert(s) " + job.assignment_desc;
                return;
            }
            if (seq_id_recv != job.seq_id) {
                job.has_error = true;
                job.error_msg = "expert dispatcher worker " + job.endpoint + " returned sequence " +
                                 std::to_string(seq_id_recv) + " while awaiting " + std::to_string(job.seq_id);
                return;
            }
            cap.hdr_done_ns = hdr_done_ns;
            if (type == PIPE_ERROR) {
                const pipe_error error = pipe_decode_error(payload.data(), payload.size());
                job.has_error = true;
                if (chunk_index == 0) {
                    job.error_msg = "expert dispatcher worker " + job.endpoint +
                                     " rejected expert(s) " + job.assignment_desc +
                                     " on layer " + std::to_string(job.layer) + " with code " +
                                     std::to_string(error.code) + ": " + error.msg;
                } else {
                    job.error_msg = "expert dispatcher worker " + job.endpoint +
                                     " rejected expert(s) " + job.assignment_desc +
                                     " on layer " + std::to_string(job.layer) + " chunk " +
                                     std::to_string(chunk_index) + " with code " +
                                     std::to_string(error.code) + ": " + error.msg;
                }
                return;
            }
            if (type != PIPE_EXPERT_PARTIAL_CHUNK) {
                job.has_error = true;
                job.error_msg = chunk_index == 0
                    ? ("expert dispatcher worker " + job.endpoint +
                       " returned a non-chunk partial for a streamed request")
                    : ("expert dispatcher worker " + job.endpoint +
                       " interleaved a non-chunk frame while sending partials");
                return;
            }
            const uint32_t base       = total_rows / chunk_count;
            const uint32_t want_start = chunk_index * base;
            const uint32_t want_end   = chunk_index + 1 == chunk_count ? total_rows : want_start + base;
            const size_t   chunk_values = (size_t) (want_end - want_start) * (size_t) n_embd;
            cap.want_start = want_start;
            cap.want_end   = want_end;

            pipe_span::set_state(pipe_span::S_RA_DECODE, job.layer, (uint32_t) job.seq_id, r.worker_index);
            const dispatch_clock::time_point decode_started = dispatch_clock::now();
            // Foldtail instrumentation: layer_trace_stats::recv_frame_ns
            // (frame-receive-and-parse cost, separate from decode/copy) and
            // recv_ahead_job::last_frame_received_at (used by reader_loop()
            // to compute tail_after_last_byte_ns once this is the last
            // chunk). Ungated for the same reason as assign_ns above.
            cap.recv_ns = elapsed_ns(cap.await_started_at, decode_started);
            if (chunk_index + 1 == chunk_count) {
                job.last_frame_received_at = decode_started;
            }
            recv_ahead_direct_decode_warn_if_set();
            pipe_expert_partial_chunk response;
            try {
                response = pipe_decode_expert_partial_chunk(payload.data(), payload.size(), n_embd,
                                                             /*keep_ml8_4_packed=*/false);
            } catch (const std::exception & error) {
                job.has_error = true;
                job.error_msg = "expert dispatcher worker " + job.endpoint +
                                 " returned an invalid streamed partial: " + std::string(error.what());
                return;
            }
            cap.decode_ns = elapsed_ns(decode_started, dispatch_clock::now());
            pipe_span::set_state(pipe_span::S_RA_COPY, job.layer, (uint32_t) job.seq_id, r.worker_index);
            if (response.chunk_index != chunk_index || response.chunk_count != chunk_count ||
                response.total_tokens != total_rows || response.token_start != want_start ||
                response.token_end != want_end || response.partial.layer != job.layer ||
                response.partial.n_tokens != want_end - want_start ||
                response.partial.partial.size() != chunk_values) {
                job.has_error = true;
                job.error_msg = "expert dispatcher worker " + job.endpoint +
                                 " returned the wrong streamed partial range";
                return;
            }
            float * dst_row = job.out.data() + (size_t) want_start * (size_t) n_embd;
            const dispatch_clock::time_point copy_started = dispatch_clock::now();
            // WP_RECV_AHEAD_DECODE_THREADS=N: split the copy+non-finite-check
            // pass across N ephemeral threads by contiguous element range --
            // see recv_ahead_decode_threads()'s comment for why this spawns
            // rather than uses a shared pool. k_min_values_for_threads mirrors
            // pipe-protocol.cpp's expert_wire_unpack_ml8_4() nb<4096 guard:
            // below it, thread-spawn overhead would exceed the serial loop's
            // own cost.
            static constexpr size_t k_min_values_for_threads = 4096;
            const int    decode_threads = recv_ahead_decode_threads();
            std::atomic<bool> non_finite{false};
            if (decode_threads > 1 && chunk_values >= k_min_values_for_threads) {
                const size_t per = (chunk_values + (size_t) decode_threads - 1) / (size_t) decode_threads;
                std::vector<std::thread> pool;
                pool.reserve((size_t) decode_threads);
                for (int t = 0; t < decode_threads; ++t) {
                    const size_t i0 = (size_t) t * per;
                    if (i0 >= chunk_values) {
                        break;
                    }
                    const size_t i1 = std::min(chunk_values, i0 + per);
                    pool.emplace_back([&response, dst_row, i0, i1, &non_finite]() {
                        for (size_t i = i0; i < i1; ++i) {
                            const float v = response.partial.partial[i];
                            if (!std::isfinite(v)) {
                                non_finite.store(true, std::memory_order_relaxed);
                                return;
                            }
                            dst_row[i] = v;
                        }
                    });
                }
                for (std::thread & th : pool) {
                    th.join();
                }
            } else {
                for (size_t i = 0; i < chunk_values; ++i) {
                    const float v = response.partial.partial[i];
                    if (!std::isfinite(v)) {
                        non_finite.store(true, std::memory_order_relaxed);
                        break;
                    }
                    dst_row[i] = v;
                }
            }
            if (non_finite.load(std::memory_order_relaxed)) {
                job.has_error = true;
                job.error_msg = "expert dispatcher worker " + job.endpoint +
                                 " returned a NON-FINITE streamed partial";
                return;
            }
            cap.copy_ns         = elapsed_ns(copy_started, dispatch_clock::now());
            cap.response_bytes  = payload.size();
            cap.await_finished_at = dispatch_clock::now();
            cap.unpack_ns       = elapsed_ns(decode_started, dispatch_clock::now());
            job.chunks.push_back(cap);
        }
    }

    // WP_DISPATCH_RECV_AHEAD: called right after issue_requests() sends this
    // layer's immediate requests. Hands off every stream_wire request to its
    // worker's reader thread. See recv_ahead_enabled() for full scope.
    void start_recv_ahead(std::vector<planned_request> & requests, dispatch_state & state, uint64_t seq_id) {
        if (!recv_ahead_) {
            return;
        }
        for (planned_request & request : requests) {
            if (!request.stream_wire || request.stream_payloads.empty()) {
                continue;
            }
            worker & value = workers[request.worker_index];
            if (value.inproc || !value.reader) {
                continue;
            }
            const uint32_t total_rows = request.token_ids.empty()
                ? state.n_tokens : (uint32_t) request.token_ids.size();
            auto job = std::make_shared<recv_ahead_job>();
            job->layer           = request.layer;
            job->total_rows      = total_rows;
            job->chunk_count     = (uint32_t) request.stream_payloads.size();
            job->seq_id          = seq_id;
            job->token_ids       = request.token_ids;
            job->endpoint        = value.info.endpoint;
            job->assignment_desc = assignment_experts(request.assignments);
            request.recv_ahead_job_   = job;
            request.await_started_at = dispatch_clock::now();
            if (req_log_timeline_) {
                request.await_started_realtime_ns = realtime_ns_now();
            }
            post_recv_ahead_job(value, std::move(job));
        }
    }

    // WP_DISPATCH_RECV_AHEAD: the graph-thread side of receive_partial() for
    // a request whose chunks a reader thread already drained/decoded (or is
    // still draining). Waits for the job, then replays -- ON THE GRAPH
    // THREAD, in the SAME order the reader recorded chunks in -- every side
    // effect receive_partial()'s stream_wire branch would have produced
    // itself: write_request_log() per chunk, layer_trace decode_ns/copy_ns,
    // and the single note_in_flight_delta(-1) the success path always does
    // exactly once (see the stream_wire branch's note_in_flight_delta calls:
    // every one but the final is on an ERROR path, replayed as the single
    // decrement below on the has_error branch). This is the only place that
    // touches dispatch_state/req_log_/layer_traces_ for this request, so
    // there is no new race versus the non-recv-ahead path -- it is just
    // deferred from decode time to fold time.
    void fold_recv_ahead_result(std::vector<float> &         out,
                                planned_request &            request,
                                int32_t                      layer,
                                dispatch_clock::time_point * last_response,
                                dispatch_state &              state) {
        std::shared_ptr<recv_ahead_job> job = std::move(request.recv_ahead_job_);
        request.recv_ahead_job_.reset();
        // Foldtail instrumentation: layer_trace_stats::fold_block_ns is the
        // GRAPH thread's own wall-clock measurement of this wait -- distinct
        // from ns_wait (stops at the reader's recorded chunk timestamp) and
        // from tail_after_last_byte_ns (the reader-side remainder); together
        // they should roughly bound the gap between ns_wait and when the
        // graph thread resumes. Gated the same as add_layer_trace() below so
        // the two now() calls cost nothing when WP_DS4_LAYER_TRACE is unset.
        const dispatch_clock::time_point block_started =
            layer_trace_enabled() ? dispatch_clock::now() : dispatch_clock::time_point{};
        {
            std::unique_lock<std::mutex> lock(job->mutex);
            job->cv.wait(lock, [&job]() { return job->done; });
        }
        if (layer_trace_enabled()) {
            add_layer_trace(layer, &layer_trace_stats::fold_block_ns,
                             elapsed_ns(block_started, dispatch_clock::now()));
            add_layer_trace(layer, &layer_trace_stats::tail_after_last_byte_ns,
                             job->tail_after_last_byte_ns);
            add_layer_trace(layer, &layer_trace_stats::assign_zero_ns, job->assign_ns);
        }
        note_in_flight_delta(state, -1);
        if (job->has_error) {
            throw std::runtime_error(job->error_msg);
        }
        out = std::move(job->out);
        for (size_t i = 0; i < job->chunks.size(); ++i) {
            const chunk_capture & cap = job->chunks[i];
            request.response_bytes    = cap.response_bytes;
            request.await_finished_at = cap.await_finished_at;
            request.unpack_ns         = cap.unpack_ns;
            request.hdr_done_ns       = cap.hdr_done_ns;
            if (req_log_ != nullptr) {
                write_request_log(request, layer, cap.want_end - cap.want_start, state, (uint32_t) i);
            }
            if (layer_trace_enabled()) {
                add_layer_trace(layer, &layer_trace_stats::decode_ns, cap.decode_ns);
                add_layer_trace(layer, &layer_trace_stats::copy_ns, cap.copy_ns);
                add_layer_trace(layer, &layer_trace_stats::recv_frame_ns, cap.recv_ns);
            }
            if (collect_stats && last_response != nullptr) {
                *last_response = cap.await_finished_at;
            }
        }
    }

    // Enqueue one frame onto a worker's writer FIFO. Throws if the writer has
    // already failed or the queue is over its cap (a wedged worker).
    void enqueue_frame(worker & value, wire_frame frame) {
        pipe_span::Scope span_enq(pipe_span::S_ISS_ENQ, frame.layer, (uint32_t) frame.seq_id, (int64_t) frame.payload.size());
        const uint64_t it_eq = wp_issue_trace::mark();
        socket_writer * w = value.writer.get();
        if (!w) {
            throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                     " has no writer (async issue off)");
        }
        {
            const uint64_t it_lk = wp_issue_trace::mark();
            std::lock_guard<std::mutex> lock(w->mutex);
            wp_issue_trace::add(wp_issue_trace::PH_IR_ENQ_LOCK, it_lk);
            if (w->failed) {
                throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                         " writer failed: " + w->error_msg);
            }
            if (w->queue.size() >= w->max_queue) {
                throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                         " writer queue overflow (worker wedged?)");
            }
            frame.enqueued_at = dispatch_clock::now();
            w->queue.push_back(std::move(frame));
            ++w->enqueued;
        }
        w->cv.notify_one();
        wp_issue_trace::add(wp_issue_trace::PH_IR_ENQUEUE, it_eq);
    }

    // WP_STREAM_SEND_OVERLAP: block until every frame enqueued to this
    // worker's writer so far has actually been sent (not merely popped off
    // the queue -- see socket_writer::enqueued/completed's comment). Throws
    // the writer's recorded error the same way join_concurrent_job's callers
    // do, so issue_requests's error contract for a failed send is unchanged
    // whether the frame went out via the plain send_frame lambda or here.
    void flush_writer(worker & value) {
        socket_writer * w = value.writer.get();
        if (!w) {
            throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                     " has no writer (stream send overlap requires WP_ASYNC_ISSUE-style writers)");
        }
        const uint64_t it_fw = wp_issue_trace::mark();
        std::unique_lock<std::mutex> lock(w->mutex);
        w->cv.wait(lock, [w]() { return w->failed || w->completed >= w->enqueued; });
        wp_issue_trace::add(wp_issue_trace::PH_IR_FLUSH_WRITER, it_fw);
        if (w->failed) {
            throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                     " writer failed: " + w->error_msg);
        }
    }

    void start_concurrent_senders() {
        if (!concurrent_issue) {
            return;
        }
        try {
            for (worker & value : workers) {
                if (!value.socket) {
                    continue;
                }
                value.sender.reset(new concurrent_sender{});
                value.sender->socket = value.socket;   // own ref, see field comment
                concurrent_sender * s = value.sender.get();
                s->thread = std::thread([this, s]() { concurrent_sender_loop(s); });
            }
        } catch (...) {
            stop_concurrent_senders();
            throw;
        }
    }

    void stop_concurrent_senders() {
        for (worker & value : workers) {
            concurrent_sender * s = value.sender.get();
            if (!s) {
                continue;
            }
            {
                std::lock_guard<std::mutex> lock(s->mutex);
                s->stop = true;
            }
            s->cv.notify_all();
        }
        for (worker & value : workers) {
            concurrent_sender * s = value.sender.get();
            if (!s) {
                continue;
            }
            if (s->thread.joinable()) {
                s->thread.join();
            }
            s->socket.reset();
        }
    }

    // Sender thread body: block for a job, run its one or two blocking sends on
    // THIS thread (so this socket's frame order is exactly as posted, matching
    // the serial path's per-socket order), report completion, go back to
    // sleep. No queue: the poster (issue_requests, via join_concurrent_job)
    // never posts a socket's next job until it has joined this one, so there is
    // at most one job in flight per socket and nothing here can back up.
    void concurrent_sender_loop(concurrent_sender * s) {
        while (true) {
            std::unique_lock<std::mutex> lock(s->mutex);
            s->cv.wait(lock, [s]() { return s->stop || s->has_job; });
            if (!s->has_job) {
                // stop with no pending job
                break;
            }
            const pipe_frame_type type1 = s->type1;
            const pipe_frame_type type2 = s->type2;
            const bool             has_second = s->has_second;
            const uint64_t          seq_id = s->seq_id;
            const uint8_t * const   data1 = s->data1;
            const size_t             len1 = s->len1;
            const uint8_t * const   data2 = s->data2;
            const size_t             len2 = s->len2;
            lock.unlock();

            bool ok = pipe_send_frame(*s->socket, type1, seq_id, data1, len1);
            if (ok && has_second) {
                ok = pipe_send_frame(*s->socket, type2, seq_id, data2, len2);
            }

            lock.lock();
            s->ok       = ok;
            s->has_job  = false;
            s->job_done = true;
            lock.unlock();
            s->cv.notify_all();
        }
    }

    // Post one frame's worth of a job (non-split path).
    void post_concurrent_job(concurrent_sender & s, pipe_frame_type type, const std::vector<uint8_t> & payload,
                             uint64_t seq_id) {
        {
            std::lock_guard<std::mutex> lock(s.mutex);
            s.type1       = type;
            s.data1       = payload.data();
            s.len1        = payload.size();
            s.has_second  = false;
            s.seq_id      = seq_id;
            s.has_job     = true;
            s.job_done    = false;
        }
        s.cv.notify_one();
    }

    // Post a two-frame job (split-frame path): BEGIN then ACTS, sent back to
    // back by the same sender thread so this socket's wire order is unchanged.
    void post_concurrent_job(concurrent_sender & s, pipe_frame_type type1, const std::vector<uint8_t> & payload1,
                             pipe_frame_type type2, const std::vector<uint8_t> & payload2, uint64_t seq_id) {
        {
            std::lock_guard<std::mutex> lock(s.mutex);
            s.type1       = type1;
            s.data1       = payload1.data();
            s.len1        = payload1.size();
            s.type2       = type2;
            s.data2       = payload2.data();
            s.len2        = payload2.size();
            s.has_second  = true;
            s.seq_id      = seq_id;
            s.has_job     = true;
            s.job_done    = false;
        }
        s.cv.notify_one();
    }

    // Block until the job posted to this socket finishes. Returns whether the
    // send(s) succeeded; the caller (issue_requests) throws with the same
    // wording the serial path uses on failure.
    bool join_concurrent_job(concurrent_sender & s) {
        std::unique_lock<std::mutex> lock(s.mutex);
        s.cv.wait(lock, [&s]() { return s.job_done; });
        return s.ok;
    }

    // WP_LOCAL_EXPERT_OWNER: local pairs come from the placement file (same parser and ownership rule as
    // the worker's --placement / --placement-owner / --placement-default).
    void build_local_expert_masks(const std::set<int32_t> & layers) {
        local_expert_masks.clear();
        const char * owner_env = std::getenv("WP_LOCAL_EXPERT_OWNER");
        if (owner_env == nullptr || owner_env[0] == '\0') {
            return;
        }
        const char * path_env = std::getenv("WP_LOCAL_EXPERT_PLACEMENT");
        if (path_env == nullptr || path_env[0] == '\0') {
            throw std::runtime_error("WP_LOCAL_EXPERT_OWNER requires WP_LOCAL_EXPERT_PLACEMENT");
        }
        const char * default_env = std::getenv("WP_LOCAL_EXPERT_PLACEMENT_DEFAULT");
        const bool is_default = default_env != nullptr && default_env[0] == '1';
        const wp::PlacementFile file = wp::load_placement_file(path_env);
        size_t n_local = 0;
        for (int32_t layer : layers) {
            const int32_t layer_n = layer_expert_count(layer);
            std::vector<wp::placement_key> universe;
            universe.reserve((size_t) layer_n);
            for (int32_t expert = 0; expert < layer_n; ++expert) {
                universe.push_back({ layer, expert });
            }
            const std::set<wp::placement_key> owned =
                wp::placement_owned_pairs(file, owner_env, is_default, universe);
            if (owned.empty()) {
                continue;
            }
            std::vector<uint8_t> mask((size_t) layer_n, 0);
            for (const wp::placement_key & key : owned) {
                mask[(size_t) key.second] = 1;
                ++n_local;
            }
            local_expert_masks.emplace(layer, std::move(mask));
        }
        if (n_local == 0) {
            throw std::runtime_error(std::string("WP_LOCAL_EXPERT_OWNER=") + owner_env +
                                     " owns no (layer, expert) pairs of this dispatch" +
                                     " (layers considered=" + std::to_string(layers.size()) +
                                     ", local_only_universe=" +
                                     (local_only_universe_enabled() ? "on" : "off") +
                                     ", last_layer=" + std::to_string(local_universe_last_layer_) +
                                     ", zero_count_layers=" + std::to_string(std::count_if(layers.begin(),
                                         layers.end(), [this](int32_t l) { return layer_expert_count(l) == 0; })) +
                                     ", layer_n_expert_entries=" + std::to_string(layer_n_expert_.size()) +
                                     ", placement_default=" + (is_default ? "1" : "0") + ")");
        }
        std::fprintf(stderr, "expert dispatch: local owner=%s default=%d local_pairs=%zu layers=%zu\n",
                     owner_env, is_default ? 1 : 0, n_local, local_expert_masks.size());
    }

    void build_routes() {
        // Per-worker explicit (layer, expert) sets, for workers that advertised
        // placement coverage. Rectangular workers leave theirs empty.
        std::vector<std::set<std::pair<int32_t, int32_t>>> explicit_pairs(workers.size());
        for (size_t i = 0; i < workers.size(); ++i) {
            explicit_pairs[i].insert(workers[i].hello.coverage.begin(), workers[i].hello.coverage.end());
        }
        std::set<int32_t> claimed_layers;
        for (const worker & value : workers) {
            claimed_layers.insert(value.hello.layers.begin(), value.hello.layers.end());
        }
        last_routed_layer = claimed_layers.empty() ? -1 : *claimed_layers.rbegin();
        layer_slice_mode.clear();
        const std::set<int32_t> route_layers = local_route_layers(claimed_layers);
        build_local_expert_masks(route_layers);
        for (int32_t layer : route_layers) {
            std::vector<std::vector<size_t>> layer_routes((size_t) n_expert);
            // Local pairs (WP_LOCAL_EXPERT_OWNER) keep an empty candidate list: no worker is asked for them.
            const std::vector<uint8_t> * local_mask = local_mask_of(layer);
            // The workers that actually advertise THIS layer -- a mixed fleet
            // has different bands of layers claimed by disjoint worker sets
            // (e.g. slice workers for 0..42, classic CPU workers for 43..45),
            // so both the slice/classic invariants below and the mode itself
            // must be decided against this set, not against `workers` as a
            // whole.
            std::vector<const worker *> covering;
            for (const worker & value : workers) {
                if (std::find(value.hello.layers.begin(), value.hello.layers.end(), layer) !=
                    value.hello.layers.end()) {
                    covering.push_back(&value);
                }
            }
            // covering is non-empty here: `layer` came from claimed_layers,
            // which is only populated from workers' own hello.layers.
            bool all_slice   = true;
            bool all_classic = true;
            for (const worker * value : covering) {
                const bool looks_slice = value->hello.expert_first == 0 &&
                                         value->hello.expert_last == n_expert - 1 &&
                                         value->hello.shard_identity.rfind("slice:", 0) == 0;
                all_slice   = all_slice && looks_slice;
                all_classic = all_classic && !looks_slice;
            }
            if (!all_slice && !all_classic) {
                throw std::runtime_error("expert dispatcher layer " + std::to_string(layer) +
                                         " is covered by a mix of slice and classic workers");
            }
            const bool layer_is_slice = all_slice;
            layer_slice_mode.emplace(layer, layer_is_slice);

            const int32_t layer_n_expert = layer_expert_count(layer);
            for (int32_t expert = 0; expert < layer_n_expert; ++expert) {
                if (local_mask != nullptr && (*local_mask)[(size_t) expert] != 0) {
                    continue;
                }
                std::set<std::string> machines;
                for (size_t i = 0; i < workers.size(); ++i) {
                    const worker & value = workers[i];
                    // Explicit placement coverage (EXP3) is the exact pair set;
                    // rectangular coverage (EXP2) is layers x [first, last].
                    const bool advertises = value.hello.coverage.empty()
                        ? (expert >= value.hello.expert_first && expert <= value.hello.expert_last &&
                           std::find(value.hello.layers.begin(), value.hello.layers.end(), layer) !=
                               value.hello.layers.end())
                        : explicit_pairs[i].count({ layer, expert }) != 0;
                    if (!advertises) {
                        continue;
                    }
                    layer_routes[(size_t) expert].push_back(i);
                    machines.insert(value.target.machine);
                }
                if (layer_routes[(size_t) expert].empty()) {
                    throw std::runtime_error("expert dispatcher coverage gap for layer " + std::to_string(layer) +
                                             " expert " + std::to_string(expert));
                }
                // Placement workers own each pair exclusively. Two candidates for
                // one explicit pair is a placement overlap, not replication.
                if (layer_routes[(size_t) expert].size() > 1) {
                    bool any_explicit = false;
                    for (size_t c : layer_routes[(size_t) expert]) {
                        any_explicit = any_explicit || !workers[c].hello.coverage.empty();
                    }
                    if (any_explicit) {
                        throw std::runtime_error("expert dispatcher placement overlap for layer " +
                                                 std::to_string(layer) + " expert " + std::to_string(expert) +
                                                 ": " + std::to_string(layer_routes[(size_t) expert].size()) +
                                                 " workers advertise it");
                    }
                }
                if (layer_is_slice && layer_routes[(size_t) expert].size() != covering.size()) {
                    throw std::runtime_error("expert slice worker does not cover layer " + std::to_string(layer) +
                                             " expert " + std::to_string(expert));
                }
                if (!layer_is_slice && machines.size() != 1) {
                    throw std::runtime_error("expert dispatcher expert " + std::to_string(expert) + " on layer " +
                                             std::to_string(layer) + " is advertised by more than one machine");
                }
            }
            routes.emplace(layer, std::move(layer_routes));
        }
    }

    void note_in_flight_delta(dispatch_state & state, int delta) {
        std::lock_guard<std::mutex> stats_lock(stats_mu_);
        if (delta > 0) {
            if (gap_at_zero) {
                deferral.ns_gap += elapsed_ns(gap_zero_since, dispatch_clock::now());
                gap_at_zero = false;
            }
            in_flight += (size_t) delta;
            if (in_flight > state.stats.max_in_flight) {
                state.stats.max_in_flight = in_flight;
            }
            std::lock_guard<std::mutex> lock(dispatch_map_mutex_);
            for (dispatch_state & slot : dispatch_slots_) {
                if (slot.handle != k_invalid_handle && in_flight > slot.stats.max_in_flight) {
                    slot.stats.max_in_flight = in_flight;
                }
            }
            return;
        }
        if (delta < 0) {
            const size_t dec = (size_t) (-delta);
            if (in_flight < dec) {
                throw std::runtime_error("expert dispatcher in-flight counter underflow");
            }
            in_flight -= dec;
            if (in_flight == 0 && !gap_at_zero) {
                gap_at_zero    = true;
                gap_zero_since = dispatch_clock::now();
            }
        }
    }

    bool is_resident(size_t worker_index, int32_t layer, int32_t expert) const {
        const worker & value = workers[worker_index];
        return value.resident_map.find(residency_key(layer, expert)) != value.resident_map.end();
    }

    int worker_port(size_t worker_index) const {
        const std::string & ep = workers[worker_index].info.endpoint;
        const size_t colon = ep.rfind(':');
        if (colon == std::string::npos) {
            return 0;
        }
        return std::atoi(ep.c_str() + colon + 1);
    }

    size_t choose_worker(int32_t                     layer,
                         int32_t                     expert,
                         const std::vector<size_t> & candidates,
                         const std::vector<size_t> & assigned_counts,
                         uint32_t                    n_tokens = 0) {
        // *** STATIC ASSIGNMENT (default ON, 2026-08-04). REPRODUCIBILITY FIX. ***
        // The balancing path below chooses from residency, in-request assigned_counts,
        // and a rotating machine_cursor -- all of which move with batch width and
        // request history. When several workers on different backends advertise the
        // same expert range, the same expert could execute on a different backend
        // from one run to the next. The
        // comment on harvest_partials already recorded the consequence: "Worker
        // ASSIGNMENT is already timing-dependent -- ~35% of requests differ between
        // identical runs". Combined with the f16 subtotals (now fixed) that silently
        // changed generated text at temperature 0 whenever the speculative draft
        // length changed.
        // Even with f32 partials a moving partition still re-associates the sum, so
        // for BITWISE reproducibility the assignment must be a PURE FUNCTION of
        // (layer, expert). A mixing hash keeps the spread without the state.
        // WP_DISPATCH_STATIC_ASSIGN=0 restores the old load-balancing behaviour --
        // faster in principle (it can prefer a worker that already holds the page)
        // but NOT reproducible. Do not turn it off for any run whose OUTPUT matters.
        // Latched per dispatcher at construction, NOT in a function-local static:
        // the prefetch-hint path asks the same question, and a process-wide
        // static would let the two answer differently for the same object.
        const bool s_static_assign = static_assign;
        if (s_static_assign && candidates.size() > 1 &&
            decode_prefer_port_ > 0 && decode_max_tokens_ > 0 &&
            n_tokens > 0 && n_tokens <= decode_max_tokens_) {
            std::vector<size_t> preferred;
            preferred.reserve(candidates.size());
            for (size_t c : candidates) {
                if (worker_port(c) == decode_prefer_port_) {
                    preferred.push_back(c);
                }
            }
            if (preferred.size() == 1) {
                return preferred[0];
            }
            if (preferred.size() > 1) {
                uint64_t h = ((uint64_t) (uint32_t) layer << 32) ^ (uint32_t) expert;
                h += 0x9E3779B97F4A7C15ull;
                h  = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
                h  = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
                h ^=  h >> 31;
                return preferred[(size_t) (h % (uint64_t) preferred.size())];
            }
        }
        if (s_static_assign && candidates.size() > 1) {
            // splitmix64 on (layer, expert): deterministic, well-spread, no state.
            uint64_t h = ((uint64_t) (uint32_t) layer << 32) ^ (uint32_t) expert;
            h += 0x9E3779B97F4A7C15ull;
            h  = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
            h  = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
            h ^=  h >> 31;
            // D6.3 weighted static assign. With default weights (all 1) this is
            // bit-for-bit the old `h % candidates.size()` pick. With a weight > 1
            // for one worker (e.g. bias a faster worker over a slower one), that
            // worker occupies that many slots in the pick table -- still a PURE
            // function of (layer, expert), so reproducibility is preserved, and
            // send_prefetch_hints calls the SAME choose_worker, so hints can
            // never disagree with dispatches.
            bool weighted = false;
            for (size_t c : candidates) {
                if (worker_weights_[c] != 1) {
                    weighted = true;
                    break;
                }
            }
            if (!weighted) {
                return candidates[(size_t) (h % (uint64_t) candidates.size())];
            }
            uint64_t total = 0;
            for (size_t c : candidates) {
                total += (uint64_t) std::max(1, worker_weights_[c]);
            }
            uint64_t pick = h % total;
            for (size_t c : candidates) {
                const uint64_t w = (uint64_t) std::max(1, worker_weights_[c]);
                if (pick < w) {
                    return c;
                }
                pick -= w;
            }
            return candidates.front();   // unreachable: total > pick by construction
        }
        if (s_static_assign) {
            return candidates.front();
        }

        // Residency and speed fits are written by finish_dispatch() on the graph thread (see residency_mu_).
        std::shared_lock<std::shared_mutex> residency_lock(residency_mu_);
        bool any_resident = false;
        for (size_t candidate : candidates) {
            any_resident = any_resident || is_resident(candidate, layer, expert);
        }

        size_t              best_count      = (size_t) -1;
        uint32_t            best_slots      = 0;
        double              best_projection = 0.0;
        std::vector<size_t> tied;
        bool                use_speed = speed_split;
        if (use_speed) {
            for (size_t candidate : candidates) {
                if (any_resident && !is_resident(candidate, layer, expert)) {
                    continue;
                }
                if (workers[candidate].speed_samples < speed_estimate_min_samples ||
                    !workers[candidate].speed_fit_valid) {
                    use_speed = false;
                    break;
                }
            }
        }
        for (size_t candidate : candidates) {
            if (any_resident && !is_resident(candidate, layer, expert)) {
                continue;
            }
            const size_t   count = assigned_counts[candidate];
            const uint32_t slots = workers[candidate].hello.n_slots;
            if (!use_speed) {
                if (count < best_count || (count == best_count && slots > best_slots)) {
                    best_count = count;
                    best_slots = slots;
                    tied.clear();
                    tied.push_back(candidate);
                } else if (count == best_count && slots == best_slots) {
                    tied.push_back(candidate);
                }
                continue;
            }

            const double projection = workers[candidate].estimated_ms_per_expert * (count + 1);
            if (tied.empty() || projection < best_projection ||
                (projection == best_projection && slots > best_slots)) {
                best_projection = projection;
                best_slots      = slots;
                tied.clear();
                tied.push_back(candidate);
            } else if (projection == best_projection && slots == best_slots) {
                tied.push_back(candidate);
            }
        }

        const std::string & machine = workers[candidates.front()].target.machine;
        size_t &            cursor  = machine_cursor[machine];
        const size_t        chosen  = tied[cursor % tied.size()];
        ++cursor;
        return chosen;
    }

    void update_speed_estimate(const planned_request & request) {
        if (!speed_split || !collect_stats || request.assignments.empty() || request.wait_ns == 0) {
            return;
        }
        std::unique_lock<std::shared_mutex> residency_lock(residency_mu_);
        worker & value = workers[request.worker_index];
        value.speed_history[value.speed_history_next] = {
            request.assignments.size(), request.wait_ns * 1.0e-6,
        };
        value.speed_history_next = (value.speed_history_next + 1) % speed_estimate_window;
        if (value.speed_samples < speed_estimate_window) {
            ++value.speed_samples;
        }

        size_t min_n = (size_t) -1;
        size_t max_n = 0;
        double sum_n = 0.0;
        double sum_wait = 0.0;
        for (size_t i = 0; i < value.speed_samples; ++i) {
            const speed_sample & sample = value.speed_history[i];
            min_n = std::min(min_n, sample.n);
            max_n = std::max(max_n, sample.n);
            sum_n += (double) sample.n;
            sum_wait += sample.wait_ms;
        }
        value.speed_n_spread = max_n - min_n;
        value.speed_fit_valid = value.speed_samples >= speed_estimate_min_samples &&
                                value.speed_n_spread >= speed_estimate_min_spread;
        if (!value.speed_fit_valid) {
            return;
        }

        const double mean_n = sum_n / (double) value.speed_samples;
        const double mean_wait = sum_wait / (double) value.speed_samples;
        double       sxx = 0.0;
        double       sxy = 0.0;
        for (size_t i = 0; i < value.speed_samples; ++i) {
            const double dn = (double) value.speed_history[i].n - mean_n;
            sxx += dn * dn;
            sxy += dn * (value.speed_history[i].wait_ms - mean_wait);
        }
        const double slope = sxy / sxx;
        if (!(slope > 0.0)) {
            value.speed_fit_valid = false;
            return;
        }
        value.estimated_ms_per_expert = slope;
        value.estimated_fixed_ms = mean_wait - slope * mean_n;
    }

    void update_speed_estimates(const std::vector<planned_request> & requests) {
        for (const planned_request & request : requests) {
            update_speed_estimate(request);
        }
    }

    void log_speed_state(const std::vector<size_t> & assigned_counts) const {
        if (!speed_split || !stats_logging) {
            return;
        }
        for (size_t i = 0; i < workers.size(); ++i) {
            std::fprintf(stderr, "expert dispatch speed worker %s a=%.4f ms b=%.4f ms/expert samples=%zu n-spread=%zu assigned=%zu\n",
                         workers[i].info.endpoint.c_str(), workers[i].estimated_fixed_ms,
                         workers[i].estimated_ms_per_expert, workers[i].speed_samples,
                         workers[i].speed_n_spread, assigned_counts[i]);
        }
    }

    void update_residency(size_t worker_index, int32_t layer, const std::vector<pipe_expert_assignment> & assignments) {
        std::unique_lock<std::shared_mutex> residency_lock(residency_mu_);
        worker & value = workers[worker_index];
        for (const pipe_expert_assignment & assignment : assignments) {
            const uint64_t key = residency_key(layer, assignment.expert_id);
            auto it = value.resident_map.find(key);
            if (it != value.resident_map.end()) {
                value.resident_lru.erase(it->second);
                value.resident_map.erase(it);
            }
            value.resident_lru.emplace_back(layer, assignment.expert_id);
            value.resident_map[key] = std::prev(value.resident_lru.end());
            while (value.resident_lru.size() > value.hello.n_slots) {
                value.resident_map.erase(residency_key(value.resident_lru.front().first,
                                                       value.resident_lru.front().second));
                value.resident_lru.pop_front();
            }
        }
    }

    void log_temporal_locality() const {
        LLAMA_LOG_WARN(
            "temporal-locality: pairs=%llu mean_overlap=%.2f hist=[%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu]\n",
            (unsigned long long) temporal_n_pairs,
            (double) temporal_sum_overlap / (double) temporal_n_pairs,
            (unsigned long long) temporal_hist[0],
            (unsigned long long) temporal_hist[1],
            (unsigned long long) temporal_hist[2],
            (unsigned long long) temporal_hist[3],
            (unsigned long long) temporal_hist[4],
            (unsigned long long) temporal_hist[5],
            (unsigned long long) temporal_hist[6],
            (unsigned long long) temporal_hist[7],
            (unsigned long long) temporal_hist[8]);

        std::vector<std::pair<int32_t, const temporal_layer_stats *>> ranked;
        ranked.reserve(temporal_layers.size());
        for (const auto & entry : temporal_layers) {
            if (entry.second.n_pairs != 0) {
                ranked.emplace_back(entry.first, &entry.second);
            }
        }
        std::sort(ranked.begin(), ranked.end(), [](const auto & a, const auto & b) {
            const double a_mean = (double) a.second->sum_overlap / (double) a.second->n_pairs;
            const double b_mean = (double) b.second->sum_overlap / (double) b.second->n_pairs;
            return a_mean != b_mean ? a_mean < b_mean : a.first < b.first;
        });

        const size_t n = std::min((size_t) 3, ranked.size());
        for (size_t i = 0; i < n; ++i) {
            const auto & entry = ranked[i];
            LLAMA_LOG_WARN("temporal-locality: layer %d mean=%.2f pairs=%llu\n",
                           entry.first,
                           (double) entry.second->sum_overlap / (double) entry.second->n_pairs,
                           (unsigned long long) entry.second->n_pairs);
        }
        for (size_t i = 0; i < n; ++i) {
            const auto & entry = ranked[ranked.size() - 1 - i];
            LLAMA_LOG_WARN("temporal-locality: layer %d mean=%.2f pairs=%llu\n",
                           entry.first,
                           (double) entry.second->sum_overlap / (double) entry.second->n_pairs,
                           (unsigned long long) entry.second->n_pairs);
        }
    }

    void add_temporal_pair(temporal_layer_stats & layer_stats, size_t overlap) {
        ++layer_stats.n_pairs;
        layer_stats.sum_overlap += overlap;
        ++layer_stats.hist[std::min(overlap, layer_stats.hist.size() - 1)];
        ++temporal_n_pairs;
        temporal_sum_overlap += overlap;
        ++temporal_hist[std::min(overlap, temporal_hist.size() - 1)];
        if (temporal_n_pairs % 4096 == 0) {
            log_temporal_locality();
        }
    }

    void add_temporal_locality(int32_t                                     layer,
                               uint32_t                                    n_tokens,
                               const std::vector<pipe_expert_assignment> & assignments) {
        if (!s_temporal_stats) {
            return;
        }

        temporal_layer_stats & layer_stats = temporal_layers[layer];
        if (n_tokens > 16) {
            layer_stats.previous_experts.clear();
            return;
        }

        std::vector<int32_t> experts;
        experts.reserve(std::min(assignments.size(), (size_t) std::max(n_expert_used, 0)));
        for (uint32_t token = 0; token < n_tokens; ++token) {
            experts.clear();
            for (const pipe_expert_assignment & assignment : assignments) {
                if (assignment.weights[(size_t) token] != 0.0f) {
                    experts.push_back(assignment.expert_id);
                }
            }
            std::sort(experts.begin(), experts.end());

            if (!layer_stats.previous_experts.empty()) {
                size_t overlap = 0;
                size_t previous = 0;
                size_t current = 0;
                while (previous < layer_stats.previous_experts.size() && current < experts.size()) {
                    const int32_t previous_expert = layer_stats.previous_experts[previous];
                    const int32_t current_expert = experts[current];
                    if (previous_expert == current_expert) {
                        ++overlap;
                        ++previous;
                        ++current;
                    } else if (previous_expert < current_expert) {
                        ++previous;
                    } else {
                        ++current;
                    }
                }
                add_temporal_pair(layer_stats, overlap);
            }

            // This also links the first token of a later dispatch. Across
            // accept/reject boundaries it is only an approximate decode order.
            layer_stats.previous_experts = experts;
        }
    }

    void dump_routing(int32_t                                     layer,
                      uint32_t                                    n_tokens,
                      const std::vector<pipe_expert_assignment> & assignments) {
        if (routing_dump_ == nullptr || n_tokens > 8) {
            return;
        }
        if (routing_dump_last_layer_ >= 0 && layer < routing_dump_last_layer_) {
            ++routing_dump_step_;
        }
        routing_dump_last_layer_ = layer;

        std::vector<int32_t> experts;
        experts.reserve(assignments.size());
        std::fprintf(routing_dump_, "B %llu %d %u", (unsigned long long) routing_dump_step_, layer, n_tokens);
        for (uint32_t token = 0; token < n_tokens; ++token) {
            experts.clear();
            for (const pipe_expert_assignment & assignment : assignments) {
                if (assignment.weights[(size_t) token] != 0.0f) {
                    experts.push_back(assignment.expert_id);
                }
            }
            std::sort(experts.begin(), experts.end());
            std::fputs(" |", routing_dump_);
            for (int32_t expert : experts) {
                std::fprintf(routing_dump_, " %d", expert);
            }
        }
        std::fputc('\n', routing_dump_);
        std::fflush(routing_dump_);
    }

    void poison() {
        poisoned  = true;
        {
            std::lock_guard<std::mutex> lock(stats_mu_);
            in_flight = 0;
            gap_at_zero = false;
        }
        pending_def = {};
        {
            std::lock_guard<std::mutex> lock(dispatch_map_mutex_);
            dispatch_slots_ = {};
        }
        // D1 async: stop and join the writer threads first, then drop sockets.
        // A writer blocked in send() unblocks when the peer's connection breaks
        // (the reason we are poisoning) or once it sees the stop flag; joining
        // here guarantees no thread is left running into impl storage. Idempotent
        // with ~impl's stop_writers() -- the threads are already joined by the
        // time the object is destroyed. Same reasoning for the concurrent-issue
        // senders.
        stop_writers(true);
        stop_readers(true);
        stop_concurrent_senders();
        for (worker & value : workers) {
            value.socket.reset();
        }
    }

    // Spin on a zero-timeout poll() until this socket has readable bytes or the
    // WP_AWAIT_SPIN_US budget is exhausted. No-op when the knob is unset. Never
    // consumes anything from the socket -- the caller's recv path is unchanged
    // whether this returns because data arrived or because it gave up.
    void spin_for_readable(pipe_socket_t & sock) {
        if (s_await_spin_us == 0) {
            return;
        }
        const int fd = sock.poll_fd();
        if (fd < 0) {
            return;
        }
        const auto deadline = dispatch_clock::now() + std::chrono::microseconds(s_await_spin_us);
        struct pollfd pfd;
        pfd.fd      = fd;
        pfd.events  = POLLIN;
        do {
            pfd.revents = 0;
            const int r = ::poll(&pfd, 1, 0);
            if (r != 0) {
                // readable, or an error the blocking recv will surface properly
                return;
            }
        } while (dispatch_clock::now() < deadline);
    }

    pipe_frame_type await_response(planned_request & request, uint64_t wanted_seq_id,
                                   std::vector<uint8_t> & payload, dispatch_state & state,
                                   uint64_t * hdr_done_ns_out = nullptr) {
        if (!state.stats.first_await_recorded) {
            state.stats.first_await_recorded  = true;
            std::lock_guard<std::mutex> lock(stats_mu_);
            state.stats.first_await_in_flight = in_flight;
        }
        pipe_frame_type type;
        uint64_t        seq_id = 0;
        worker &        value  = workers[request.worker_index];
        // D1 async: if this worker's writer thread already failed (its send did
        // not complete), the partial we are about to await will never arrive.
        // Surface that now instead of blocking on a dead socket.
        if (value.inproc) {
            pipe_expert_partial partial;
            if (request.inproc_ticket != 0) {
                const uint64_t ticket = request.inproc_ticket;
                request.inproc_ticket = 0;
                partial = value.inproc->collect(ticket);
            } else {
                partial = value.inproc->dispatch(request.inproc_wire);
            }
            payload = pipe_encode_expert_partial(partial);
            return PIPE_EXPERT_PARTIAL;
        }
        if (async_issue) {
            socket_writer * w = value.writer.get();
            if (w) {
                std::lock_guard<std::mutex> lock(w->mutex);
                if (w->failed) {
                    throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                             " writer failed: " + w->error_msg);
                }
            }
        }
        // WP_AWAIT_SPIN_US: burn the tail of the wait on-core so the response
        // is consumed without a kernel wakeup. Purely a timing change; on
        // timeout, on error, or when disabled we fall into the identical
        // blocking pipe_recv_frame below.
        spin_for_readable(*value.socket);
        if (!pipe_recv_frame(*value.socket, type, seq_id, payload, hdr_done_ns_out)) {
            throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                     " died while computing expert(s) " + assignment_experts(request.assignments));
        }
        // The throw condition is EXACTLY the original strict compare. It must
        // not also require demux_seq_id() to resolve: deferred-request
        // responses (WP_DEFER_K) are legitimately awaited AFTER their
        // dispatch's slot is released, and gates49 (2026-08-31) showed even
        // the immediate path awaits after release depending on call order --
        // gating the throw on the slot map made every await fail with
        // "returned sequence N while awaiting N". demux_seq_id() stays as the
        // routing lookup stage 4 will use to steer a response to one of two
        // open handles; until then it is not a validity check.
        if (seq_id != wanted_seq_id) {
            throw std::runtime_error("expert dispatcher worker " + value.info.endpoint + " returned sequence " +
                                     std::to_string(seq_id) + " while awaiting " + std::to_string(wanted_seq_id));
        }
        if (type == PIPE_EXPERT_SHM_PARTIAL) {
            if (value.shm == nullptr) {
                throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                         " returned a shared-memory partial without an attached ring");
            }
            const pipe_expert_shm_ref ref = pipe_decode_expert_shm_ref(payload.data(), payload.size());
            const uint8_t * shm_payload = nullptr;
            if (!value.shm->read_response(ref, &shm_payload)) {
                throw std::runtime_error("expert dispatcher local shm response failed for " +
                                         value.info.endpoint + ": " + value.shm->error());
            }
            payload.assign(shm_payload, shm_payload + ref.length);
            if (!value.shm->consume_response(ref)) {
                throw std::runtime_error("expert dispatcher local shm response consume failed for " +
                                         value.info.endpoint + ": " + value.shm->error());
            }
            type = PIPE_EXPERT_PARTIAL;
        }
        return type;
    }

    std::vector<planned_request> plan_requests(int32_t                                     layer,
                                               uint32_t                                    n_tokens,
                                               const std::vector<float> &                  activations,
                                               const std::vector<pipe_expert_assignment> & assignments,
                                               const std::vector<std::vector<size_t>> &   layer_routes,
                                               std::vector<size_t> &                       assigned_counts,
                                               float                                       swiglu_clamp,
                                               uint64_t                                    seq_id = 0,
                                               int32_t                                     devplane_slot_index = -1,
                                               int64_t                                     devplane_row0 = 0,
                                               const uint8_t *                             prepacked_all = nullptr) {
        std::vector<planned_request> by_worker(workers.size());
        for (size_t i = 0; i < workers.size(); ++i) {
            by_worker[i].worker_index = i;
            by_worker[i].layer = layer;
        }
        const uint64_t it_cl = wp_issue_trace::mark();
        const bool layer_is_slice = layer_slice_mode.at(layer);
        // WP_EXPERT_PLAN_THREADS: classify assignments to workers in parallel
        // chunks, then merge in original chunk order so each worker's
        // assignments vector ends up byte-identical to the serial loop's
        // (order matters: it becomes the wire's assignment order). Only
        // engaged when plan_threads_ > 1, which dispatch_plan_threads_enabled()
        // already gates on WP_DISPATCH_STATIC_ASSIGN=1 -- see that function's
        // comment for why choose_worker() is then order-independent. Below a
        // small assignment count the serial loop is cheaper than a pool hop.
        if (plan_threads_ > 1 && assignments.size() >= 64) {
            const size_t per_chunk = (assignments.size() + (size_t) plan_threads_ - 1) / (size_t) plan_threads_;
            const size_t n_chunks  = (assignments.size() + per_chunk - 1) / per_chunk;
            std::vector<std::vector<std::vector<pipe_expert_assignment>>> chunk_by_worker(n_chunks);
            std::vector<std::vector<size_t>> chunk_counts(n_chunks, std::vector<size_t>(workers.size(), 0));
            for (auto & cw : chunk_by_worker) {
                cw.resize(workers.size());
            }
            pipe_parallel_for(assignments.size(), (size_t) plan_threads_, [&](size_t a0, size_t a1) {
                const size_t chunk_idx = a0 / per_chunk;
                auto & cw = chunk_by_worker[chunk_idx];
                auto & cc = chunk_counts[chunk_idx];
                for (size_t i = a0; i < a1; ++i) {
                    const pipe_expert_assignment & assignment = assignments[i];
                    const std::vector<size_t> & candidates = layer_routes[(size_t) assignment.expert_id];
                    if (layer_is_slice) {
                        for (size_t worker_index : candidates) {
                            cw[worker_index].push_back(assignment);
                            ++cc[worker_index];
                        }
                        continue;
                    }
                    const size_t chosen =
                        choose_worker(layer, assignment.expert_id, candidates, assigned_counts, n_tokens);
                    cw[chosen].push_back(assignment);
                    ++cc[chosen];
                }
            });
            for (size_t c = 0; c < n_chunks; ++c) {
                for (size_t w = 0; w < workers.size(); ++w) {
                    for (pipe_expert_assignment & a : chunk_by_worker[c][w]) {
                        by_worker[w].assignments.push_back(std::move(a));
                    }
                    assigned_counts[w] += chunk_counts[c][w];
                }
            }
        } else {
            for (const pipe_expert_assignment & assignment : assignments) {
                const std::vector<size_t> & candidates = layer_routes[(size_t) assignment.expert_id];
                if (layer_is_slice) {
                    for (size_t worker_index : candidates) {
                        by_worker[worker_index].assignments.push_back(assignment);
                        ++assigned_counts[worker_index];
                    }
                    continue;
                }
                const size_t chosen = choose_worker(layer, assignment.expert_id, candidates, assigned_counts, n_tokens);
                by_worker[chosen].assignments.push_back(assignment);
                ++assigned_counts[chosen];
            }
        }

        wp_issue_trace::add(wp_issue_trace::PH_PR_CLASSIFY, it_cl);
        std::vector<planned_request> requests;
        // WP_SLICE_ENCODE_ONCE: on a sliced layer the covering workers' frames
        // are byte-identical, so build + encode once (first covering worker) and
        // reuse the bytes for the rest. Disabled under WP_DISPATCH_UNION so its
        // per-worker diagnostic still runs, and only for n_tokens>1 (the encode
        // cost this targets is a prefill cost).
        const bool slice_encode_once =
            layer_is_slice && s_slice_encode_once && !s_union_stats && n_tokens > 1 &&
            std::none_of(workers.begin(), workers.end(), [](const worker & value) {
                return value.shm != nullptr;
            }) &&
            dispatch_stream_chunks_ == 0;
        // See planned_request::split_wire. Split the frame only at a width where
        // dedup can actually engage; below it the second frame buys nothing and
        // costs a packet per request on a TCP_NODELAY socket. Uniform across a
        // layer's workers (n_tokens is a property of the ubatch), so the
        // slice_encode_once shared-payload cache below stays coherent.
        const bool split_wire_requested = split_frame && n_tokens > dedup_min_tokens_ &&
                                         dispatch_stream_chunks_ == 0;
        std::vector<uint8_t>  shared_payload, shared_begin_payload, shared_acts_payload;
        std::vector<uint32_t> shared_token_ids;
        bool have_shared = false;

        // PACK-ONCE (2026-09-25). Every worker on this layer is sent the SAME
        // activation values -- only expert assignments differ -- so the wire
        // dtype conversion (f32/bf16/q8_0/ml8_4) is redundant work when done
        // per worker, and doubly so per CHUNK under WP_DISPATCH_STREAM
        // (dispatch_stream_chunks_ workers, each re-packing the identical
        // bytes). Pack the whole [n_tokens x n_embd] matrix once here and hand
        // out byte slices of it below instead. Row-separable only when n_embd
        // is a multiple of 32 for a block dtype (q8_0/ml8_4); f32/bf16 are
        // always row-separable. See pipe_expert_wire_pack_matrix()'s header
        // comment in pipe-protocol.h for why slicing is valid at all.
        //
        // Lazy: only actually packs if some worker below takes a wire path
        // that can use it (skips inproc/shm workers and the non-separable
        // fallback, which still pack their own bytes exactly as before).
        const int32_t  wire_dtype_now = pipe_expert_wire_dtype();
        const bool     wire_pack_row_separable =
            wire_dtype_now == PIPE_HIDDEN_F32 || wire_dtype_now == PIPE_HIDDEN_BF16 ||
            (n_embd % 32) == 0;
        const uint64_t packed_row_bytes = wire_pack_row_separable ? pipe_expert_wire_row_bytes(n_embd) : 0;
        // reused across calls, same reason as compute_issue_impl's wire_activations: only sliced from below
        thread_local std::vector<uint8_t> packed_all;
        bool                 packed_all_ready = false;
        // WP_ISSUE_GPU_PACK: the caller already packed the matrix on the GPU (prepacked_all, same bytes as the pack
        // below), so this only points at it. packed_base is what every slice below reads.
        if (prepacked_all != nullptr && !wire_pack_row_separable) {
            throw std::logic_error("expert dispatcher: prepacked activations need a row-separable wire dtype");
        }
        const uint8_t * packed_base = prepacked_all;
        const auto ensure_packed_all = [&]() {
            if (packed_all_ready) {
                return;
            }
            const dispatch_clock::time_point pack_started =
                layer_trace_enabled() ? dispatch_clock::now() : dispatch_clock::time_point{};
            const uint64_t it_pk = wp_issue_trace::mark();
            if (prepacked_all == nullptr) {
                packed_all.resize((size_t) n_tokens * (size_t) packed_row_bytes);
                pipe_expert_wire_pack_matrix(packed_all.data(), activations.data(), n_tokens, n_embd);
                packed_base = packed_all.data();
            }
            packed_all_ready = true;
            wp_issue_trace::add(wp_issue_trace::PH_PR_PACK, it_pk);
            // Counts against encode_ns, same bucket the per-request pack this
            // replaces used to add to -- see the WP_DS4_LAYER_TRACE note at
            // each call site below.
            if (layer_trace_enabled()) {
                add_layer_trace(layer, &layer_trace_stats::encode_ns,
                                elapsed_ns(pack_started, dispatch_clock::now()));
            }
        };
        for (planned_request & request : by_worker) {
            if (request.assignments.empty()) {
                continue;
            }
            if (slice_encode_once && have_shared) {
                // Identical-frame fast path: copy the already-encoded bytes.
                request.token_ids = shared_token_ids;
                request.split_wire = split_wire_requested;
                if (request.split_wire) {
                    request.begin_payload = shared_begin_payload;
                    request.acts_payload  = shared_acts_payload;
                } else {
                    request.payload = shared_payload;
                }
                requests.push_back(std::move(request));
                continue;
            }
            // *** WP_DISPATCH_UNION=1: MEASUREMENT ONLY, no behaviour change. ***
            // Every worker currently receives the FULL activation tensor
            // [n_embd x n_tokens], but it only needs the token rows that route to
            // ITS assigned experts -- the workers already exploit that internally
            // via the gather path, AFTER paying to receive everything. At prefill
            // that is ~33.5 MB per request (2048 x 4096 x f32) and `issue` is 8.2 s
            // of a 26.4 s prefill dispatch, so the send path is on the critical
            // path, not incidental.
            // This logs the UNION of tokens with a nonzero routing weight across a
            // worker's assignments -- NOT the token-expert pair count, which
            // n_weight_nonzero already reports and which overcounts a token that
            // hits several of the same worker's experts. |union| / n_tokens is the
            // exact factor a spine-side gather would shrink the payload by.
            std::vector<uint32_t> needed;
            // WP_SLICE_SKIP_SCAN: skip this union scan on a sliced layer -- it
            // always yields needed.size()==n_tokens there (compact branch never
            // taken), so it is pure spine CPU. Kept when WP_DISPATCH_UNION is
            // measuring so its per-worker log still runs.
            if ((s_gather || s_union_stats) && n_tokens > 1 &&
                !(layer_is_slice && s_slice_skip_scan && !s_union_stats)) {
                std::vector<uint8_t> touched((size_t) n_tokens, 0);
                for (const pipe_expert_assignment & a : request.assignments) {
                    for (uint32_t t = 0; t < n_tokens; ++t) {
                        if (a.weights[(size_t) t] != 0.0f) {
                            touched[(size_t) t] = 1;
                        }
                    }
                }
                for (uint32_t t = 0; t < n_tokens; ++t) {
                    if (touched[(size_t) t]) {
                        needed.push_back(t);
                    }
                }
                if (s_union_stats) {
                    std::fprintf(stderr,
                        "expert dispatch union: layer=%d worker=%zu n_tokens=%u experts=%zu "
                        "tokens_needed=%zu (%.2f%%) bytes_sent=%zu bytes_needed=%zu\n",
                        layer, request.worker_index, n_tokens, request.assignments.size(),
                        needed.size(), 100.0 * (double) needed.size() / (double) n_tokens,
                        (size_t) n_tokens * (size_t) n_embd * sizeof(float),
                        needed.size() * (size_t) n_embd * sizeof(float));
                }
            }

            pipe_expert_dispatch_req wire_request;
            wire_request.layer        = layer;
            wire_request.swiglu_clamp = swiglu_clamp;
            // Everything downstream of this request that stays on the CPU as
            // real floats (inproc: dispatched locally, no wire at all; shm:
            // untouched by this change, see the note at its branch below) must
            // still get wire_request.activations populated with real f32, so
            // the gather/full-copy below is skipped ONLY when the frame will
            // actually go out packed. Decided up front, before the gather
            // branch, because both branches need it.
            const bool use_packed_activations =
                !workers[request.worker_index].inproc &&
                workers[request.worker_index].shm == nullptr &&
                wire_pack_row_separable;
            // In-process device plane: the rows are read straight from the spine's slot by the worker (same process,
            // same GPU). No host activation copy and no gather (gather needs host rows).
            const bool inproc_devplane =
                devplane_slot_index >= 0 && workers[request.worker_index].inproc &&
                workers[request.worker_index].devplane && devplane_slot(devplane_slot_index) != nullptr;
            if (prepacked_all != nullptr && !use_packed_activations) {
                throw std::logic_error("expert dispatcher: prepacked activations reached an in-process or shm worker");
            }
            const uint8_t *      packed_ptr = nullptr;
            size_t                packed_len = 0;
            std::vector<uint8_t> gathered_packed; // only used by the gather branch below

            // *** SPINE-SIDE GATHER: send only the rows this worker needs. ***
            // Skipped when it needs every row, so a worker that needs nearly every row and
            // every decode step take the identity path and stay bit-identical.
            // request.assignments keeps the FULL weights on purpose -- it is what
            // the error messages and per-request logs read expert ids from; only
            // the WIRE copy is compacted.
            // *** REQUIRE A MEANINGFUL SAVING, NOT MERELY A NONZERO ONE. ***
            // "needed < n_tokens" alone fires for a worker that needs 658 of 659
            // rows, which is the same-host case: it holds about half of n_expert, so
            // measured union is about 99.8%. It would gather to drop ONE row -- and the
            // non-gather path copies the full activation anyway, so nothing is
            // saved on the copy. What it costs is real: compacting the assignment
            // weight vectors, building a 658-entry index, and taking scatter_add's
            // row-by-row accumulate instead of the flat elementwise add over 658
            // of 659 rows. All to avoid 16 KB on a same-host link, where bytes are free.
            // The remote workers this is for sit at about 68%, far inside the
            // threshold; the fraction is structural, 1-(1-E/n_expert)^n_expert_used, so a worker
            // only clears it below roughly E=110 experts.
            const size_t gather_max_rows =
                (size_t) ((double) n_tokens * s_gather_max_frac);
            if (!inproc_devplane && s_gather && !needed.empty() && needed.size() <= gather_max_rows) {
                const size_t rows = needed.size();
                wire_request.n_tokens = (uint32_t) rows;
                wire_request.assignments.reserve(request.assignments.size());
                for (const pipe_expert_assignment & a : request.assignments) {
                    pipe_expert_assignment compact;
                    compact.expert_id = a.expert_id;
                    compact.weights.resize(rows);
                    for (size_t r = 0; r < rows; ++r) {
                        compact.weights[r] = a.weights[(size_t) needed[r]];
                    }
                    wire_request.assignments.push_back(std::move(compact));
                }
                if (use_packed_activations) {
                    // Gather PACKED row_bytes-sized slices instead of f32 rows
                    // then packing: same bytes (row-separable, see the
                    // pack-once comment above), no re-pack per worker.
                    ensure_packed_all();
                    const uint64_t it_gp = wp_issue_trace::mark();
                    gathered_packed.resize(rows * (size_t) packed_row_bytes);
                    for (size_t r = 0; r < rows; ++r) {
                        std::memcpy(gathered_packed.data() + r * (size_t) packed_row_bytes,
                                    packed_base + (size_t) needed[r] * (size_t) packed_row_bytes,
                                    (size_t) packed_row_bytes);
                    }
                    wp_issue_trace::add(wp_issue_trace::PH_PR_PACK, it_gp);
                    packed_ptr = gathered_packed.data();
                    packed_len = gathered_packed.size();
                } else {
                    wire_request.activations.resize(rows * (size_t) n_embd);
                    for (size_t r = 0; r < rows; ++r) {
                        const float * src = activations.data() + (size_t) needed[r] * (size_t) n_embd;
                        std::copy(src, src + n_embd,
                                  wire_request.activations.begin() + (ptrdiff_t) (r * (size_t) n_embd));
                    }
                }
                request.token_ids = std::move(needed);
            } else {
                wire_request.n_tokens    = n_tokens;
                wire_request.assignments = request.assignments;
                if (use_packed_activations) {
                    ensure_packed_all();
                    packed_ptr = packed_base;
                    packed_len = (size_t) n_tokens * (size_t) packed_row_bytes;
                } else if (!inproc_devplane) {
                    wire_request.activations = activations;
                }
            }
            if (workers[request.worker_index].inproc) {
                if (inproc_devplane && request.token_ids.empty()) {
                    // Rows stay in the spine's slot. The issue op's copy node has already written them (the CPU
                    // issue runs after the GPU split completes), and the slot is not rewritten before this request's
                    // collect -- the same ordering the socket device plane relies on. Row 0 of this request is
                    // devplane_row0 (identity path, no chunking for in-process workers).
                    ggml_tensor * slot = devplane_slot(devplane_slot_index);
                    wire_request.devplane       = true;
                    wire_request.devplane_slot  = (uint32_t) devplane_slot_index;
                    wire_request.devplane_row0  = (uint32_t) devplane_row0;
                    wire_request.devplane_count = (size_t) n_tokens * (size_t) n_embd;
                    wire_request.devplane_base  = slot->data;
                }
                // use_packed_activations is false whenever inproc is true, so
                // wire_request.activations already holds the real f32 rows
                // this dispatch needs -- unless the device plane supplies them.
                request.inproc_wire = std::move(wire_request);
                requests.push_back(std::move(request));
                continue;
            }
            // WP_DISPATCH_DEVICE_PLANE (item 5). An engaged worker on the identity path (token_ids empty: no gather)
            // gets control frames only. Its rows are in the spine's device slot, written by the issue op's copy node at
            // absolute row devplane_row0 of the issued tensor, so a chunk's slot row is devplane_row0 + token_start.
            // No activation bytes are encoded for it. Every other case takes the host path below.
            if (devplane_slot_index >= 0 && workers[request.worker_index].devplane && request.token_ids.empty() &&
                !workers[request.worker_index].inproc && workers[request.worker_index].shm == nullptr) {
                const uint32_t slot_index = (uint32_t) devplane_slot_index;
                if (dispatch_stream_chunks_ > 1 && n_tokens >= dispatch_stream_min_tokens()) {
                    const uint32_t total_tokens = n_tokens;
                    const uint32_t chunk_count  = std::min(dispatch_stream_chunks_, total_tokens);
                    const uint32_t chunk_rows   = total_tokens / chunk_count;
                    request.stream_payloads.assign(chunk_count, {});
                    for (uint32_t chunk_index = 0; chunk_index < chunk_count; ++chunk_index) {
                        const uint32_t token_start = chunk_index * chunk_rows;
                        const uint32_t token_end   = chunk_index + 1 == chunk_count
                            ? total_tokens : token_start + chunk_rows;
                        pipe_expert_devplane_chunk chunk;
                        chunk.chunk_index  = chunk_index;
                        chunk.chunk_count  = chunk_count;
                        chunk.total_tokens = total_tokens;
                        chunk.token_start  = token_start;
                        chunk.token_end    = token_end;
                        chunk.request.request.layer        = layer;
                        chunk.request.request.n_tokens     = token_end - token_start;
                        chunk.request.request.swiglu_clamp = swiglu_clamp;
                        for (const pipe_expert_assignment & assignment : request.assignments) {
                            pipe_expert_assignment sliced;
                            sliced.expert_id = assignment.expert_id;
                            sliced.weights.assign(assignment.weights.begin() + token_start,
                                                  assignment.weights.begin() + token_end);
                            chunk.request.request.assignments.push_back(std::move(sliced));
                        }
                        chunk.request.slot       = slot_index;
                        chunk.request.row_offset = (uint32_t) devplane_row0 + token_start;
                        request.stream_payloads[chunk_index] = pipe_encode_expert_devplane_chunk(chunk);
                    }
                    request.stream_wire    = true;
                    request.devplane_frame = true;
                    if (stream_send_overlap_ && workers[request.worker_index].socket) {
                        for (uint32_t chunk_index = 0; chunk_index < chunk_count; ++chunk_index) {
                            wire_frame frame;
                            frame.type        = PIPE_EXPERT_DEVPLANE_CHUNK;
                            frame.seq_id      = seq_id;
                            frame.layer       = layer;
                            frame.chunk_index = chunk_index;
                            frame.payload     = std::move(request.stream_payloads[chunk_index]);
                            enqueue_frame(workers[request.worker_index], std::move(frame));
                        }
                        request.stream_sent_via_writer = true;
                    }
                    requests.push_back(std::move(request));
                    continue;
                }
                pipe_expert_devplane_req plain;
                plain.request.layer        = layer;
                plain.request.n_tokens     = n_tokens;
                plain.request.swiglu_clamp = swiglu_clamp;
                plain.request.assignments  = request.assignments;
                plain.slot                 = slot_index;
                plain.row_offset           = (uint32_t) devplane_row0;
                request.payload            = pipe_encode_expert_devplane_req(plain);
                request.devplane_frame     = true;
                requests.push_back(std::move(request));
                continue;
            }
            if (dispatch_stream_chunks_ > 1 && wire_request.n_tokens >= dispatch_stream_min_tokens() &&
                workers[request.worker_index].shm == nullptr) {
                const uint32_t total_tokens = wire_request.n_tokens;
                const uint32_t chunk_count = std::min(dispatch_stream_chunks_, total_tokens);
                const uint32_t chunk_rows = total_tokens / chunk_count;
                // Sized up front (not reserve()+push_back) so WP_EXPERT_ENCODE_THREADS
                // can write chunk_index's slot from whichever thread encodes
                // it, in any completion order -- the vector's CONTENT ends up
                // identical to the serial push_back loop either way, since
                // each chunk lands at its own fixed index.
                request.stream_payloads.assign(chunk_count, {});
                const dispatch_clock::time_point stream_encode_started =
                    layer_trace_enabled() ? dispatch_clock::now() : dispatch_clock::time_point{};
                const auto encode_one_chunk = [&](uint32_t chunk_index) {
                    const uint32_t token_start = chunk_index * chunk_rows;
                    const uint32_t token_end = chunk_index + 1 == chunk_count
                        ? total_tokens : token_start + chunk_rows;
                    std::vector<pipe_expert_assignment> chunk_assignments;
                    chunk_assignments.reserve(wire_request.assignments.size());
                    for (const pipe_expert_assignment & assignment : wire_request.assignments) {
                        pipe_expert_assignment sliced;
                        sliced.expert_id = assignment.expert_id;
                        sliced.weights.assign(assignment.weights.begin() + token_start,
                                              assignment.weights.begin() + token_end);
                        chunk_assignments.push_back(std::move(sliced));
                    }
                    std::vector<uint8_t> chunk_payload;
                    if (use_packed_activations) {
                        // No per-chunk copy of f32 activations: slice the
                        // ALREADY-PACKED bytes for this worker (whole-layer or
                        // gathered, from above) by row range and write the
                        // chunk directly -- this is the per-worker, per-chunk
                        // re-pack this change targets.
                        pipe_encode_expert_dispatch_chunk_prepacked(
                            chunk_payload, chunk_index, chunk_count, total_tokens,
                            token_start, token_end, wire_request.layer, n_embd,
                            chunk_assignments, wire_request.swiglu_clamp,
                            packed_ptr + (size_t) token_start * (size_t) packed_row_bytes,
                            (size_t) (token_end - token_start) * (size_t) packed_row_bytes);
                    } else {
                        pipe_expert_dispatch_chunk chunk;
                        chunk.chunk_index  = chunk_index;
                        chunk.chunk_count  = chunk_count;
                        chunk.total_tokens = total_tokens;
                        chunk.token_start  = token_start;
                        chunk.token_end    = token_end;
                        chunk.request.layer = wire_request.layer;
                        chunk.request.n_tokens = token_end - token_start;
                        chunk.request.swiglu_clamp = wire_request.swiglu_clamp;
                        chunk.request.assignments = std::move(chunk_assignments);
                        chunk.request.activations.resize(
                            (size_t) (token_end - token_start) * (size_t) n_embd);
                        std::copy(
                            wire_request.activations.begin() + (size_t) token_start * (size_t) n_embd,
                            wire_request.activations.begin() + (size_t) token_end * (size_t) n_embd,
                            chunk.request.activations.begin());
                        chunk_payload = pipe_encode_expert_dispatch_chunk(chunk);
                    }
                    request.stream_payloads[chunk_index] = std::move(chunk_payload);
                };
                const uint64_t it_enc = wp_issue_trace::mark();
                const int encode_nt = pipe_expert_encode_threads();
                if (encode_nt > 1 && chunk_count >= 2) {
                    pipe_parallel_for((size_t) chunk_count, (size_t) encode_nt,
                                      [&](size_t c0, size_t c1) {
                                          for (size_t c = c0; c < c1; ++c) {
                                              encode_one_chunk((uint32_t) c);
                                          }
                                      });
                } else {
                    for (uint32_t chunk_index = 0; chunk_index < chunk_count; ++chunk_index) {
                        encode_one_chunk(chunk_index);
                    }
                }
                if (layer_trace_enabled()) {
                    add_layer_trace(layer, &layer_trace_stats::encode_ns,
                                    elapsed_ns(stream_encode_started, dispatch_clock::now()));
                }
                wp_issue_trace::add(wp_issue_trace::PH_PR_ENCODE, it_enc);
                request.stream_wire = true;
                // WP_STREAM_SEND_OVERLAP: hand every chunk to this worker's
                // writer FIFO right now, in chunk order, rather than waiting
                // for issue_requests() to do it after EVERY worker in this
                // dispatch has finished encoding. The chunks above may have
                // been encoded out of order (parallel), but they are only
                // ever pushed to the wire in this strict 0..chunk_count-1
                // loop, so the bytes on the socket are identical to today's
                // sequential send -- only the WALL-CLOCK moment sending
                // starts moves earlier (as soon as THIS worker's chunks are
                // ready, not after every worker's). Requires a writer thread,
                // which start_writers() only creates for non-inproc/non-shm
                // sockets, matching this branch's own preconditions.
                if (stream_send_overlap_ && workers[request.worker_index].socket) {
                    for (uint32_t chunk_index = 0; chunk_index < chunk_count; ++chunk_index) {
                        wire_frame frame;
                        frame.type        = PIPE_EXPERT_DISPATCH_CHUNK;
                        frame.seq_id      = seq_id;
                        frame.layer       = layer;
                        frame.chunk_index = chunk_index;
                        wp_issue_trace::add_bytes((uint32_t) request.worker_index,
                                                  request.stream_payloads[chunk_index].size());
                        frame.payload     = std::move(request.stream_payloads[chunk_index]);
                        enqueue_frame(workers[request.worker_index], std::move(frame));
                    }
                    request.stream_sent_via_writer = true;
                }
                requests.push_back(std::move(request));
                continue;
            }
            const uint64_t it_enc1 = wp_issue_trace::mark();
            const dispatch_clock::time_point encode_started =
                layer_trace_enabled() ? dispatch_clock::now() : dispatch_clock::time_point{};
            request.split_wire = split_wire_requested &&
                                 workers[request.worker_index].shm == nullptr;
            if (request.split_wire) {
                pipe_expert_dispatch_begin begin;
                begin.layer = wire_request.layer;
                begin.n_tokens = wire_request.n_tokens;
                begin.assignments = wire_request.assignments;
                begin.swiglu_clamp = wire_request.swiglu_clamp;
                request.begin_payload = pipe_encode_expert_dispatch_begin(begin);
                if (use_packed_activations) {
                    request.acts_payload = pipe_encode_expert_dispatch_acts_prepacked(
                        wire_request.n_tokens, n_embd, packed_ptr, packed_len);
                } else {
                    pipe_expert_dispatch_acts acts;
                    acts.activations = wire_request.activations;
                    request.acts_payload = pipe_encode_expert_dispatch_acts(acts);
                }
            } else if (use_packed_activations) {
                request.payload = pipe_encode_expert_dispatch_req_prepacked(
                    wire_request.layer, wire_request.n_tokens, n_embd, wire_request.assignments,
                    wire_request.swiglu_clamp, packed_ptr, packed_len);
            } else {
                request.payload = pipe_encode_expert_dispatch_req(wire_request);
            }
            if (layer_trace_enabled()) {
                add_layer_trace(layer, &layer_trace_stats::encode_ns,
                                elapsed_ns(encode_started, dispatch_clock::now()));
            }
            wp_issue_trace::add(wp_issue_trace::PH_PR_ENCODE, it_enc1);
            if (slice_encode_once) {
                // Stash the first covering worker's encoded frame for reuse.
                shared_token_ids = request.token_ids;
                if (request.split_wire) {
                    shared_begin_payload = request.begin_payload;
                    shared_acts_payload  = request.acts_payload;
                } else {
                    shared_payload = request.payload;
                }
                have_shared = true;
            }
            requests.push_back(std::move(request));
        }
        return requests;
    }

    // Partition `experts` across the workers that will actually be asked for
    // them and send one hint frame each. See dispatcher::send_prefetch_hints.
    size_t send_prefetch_hints(int32_t layer, const std::vector<int32_t> & experts,
                               uint32_t provenance, uint32_t n_tokens) {
        if (poisoned || experts.empty()) {
            return 0;
        }
        // The old default protects the request/response stream conservatively.
        // The worker receives complete frames and dispatches hints by type, so
        // WP_HINT_INFLIGHT=1 can safely use the same socket while a response is
        // outstanding.
        const bool sent_in_flight = in_flight != 0;
        if (sent_in_flight && !hint_inflight && hint_inflight_scope_depth == 0) {
            ++hint_stats.n_skipped_in_flight;
            return 0;
        }
        const auto route = routes.find(layer);
        if (route == routes.end()) {
            ++hint_stats.n_no_oracle;
            return 0;
        }
        // WHY THIS DECLINES INSTEAD OF GUESSING. Under WP_DISPATCH_STATIC_ASSIGN
        // (default on) choose_worker is a PURE FUNCTION of (layer, expert,
        // n_tokens) -- a splitmix64 hash, plus the decode-prefer port filter
        // when 0 < n_tokens <= WP_DISPATCH_DECODE_MAX_TOKENS -- so the hint can
        // name the exact worker the dispatch will use. Pass the SAME n_tokens
        // the request will use; n_tokens=0 skips the prefer filter. With it off, the choice moves with residency,
        // in-request counts and a rotating machine cursor, none of which exist
        // yet at hint time. A wrong guess is not neutral: when workers advertise
        // the same experts and two of them READ THE SAME SHARD OFF THE SAME DRIVE,
        // so hinting the
        // wrong one buys a wasted read AND leaves the real one cold. That is
        // precisely the wasted read that killed the 2026-07 attempt.
        if (!static_assign) {
            ++hint_stats.n_skipped_dynamic;
            return 0;
        }

        const std::vector<std::vector<size_t>> & layer_routes = route->second;
        // assigned_counts is unused under static assignment; pass a zero vector
        // so the one call site stays identical to the dispatch path's.
        const std::vector<size_t> no_counts(workers.size(), 0);
        const bool                layer_is_slice = layer_slice_mode.at(layer);

        std::vector<std::vector<int32_t>> by_worker(workers.size());
        for (int32_t expert : experts) {
            if (expert < 0 || expert >= n_expert) {
                continue;
            }
            const std::vector<size_t> & candidates = layer_routes[(size_t) expert];
            if (candidates.empty()) {
                continue;
            }
            if (layer_is_slice) {
                for (size_t worker_index : candidates) {
                    by_worker[worker_index].push_back(expert);
                }
            } else {
                by_worker[choose_worker(layer, expert, candidates, no_counts, n_tokens)].push_back(expert);
            }
        }

        size_t sent = 0;
        for (size_t i = 0; i < by_worker.size(); ++i) {
            if (by_worker[i].empty()) {
                continue;
            }
            worker & value = workers[i];
            if (!value.socket) {
                continue;
            }
            pipe_expert_prefetch_hint hint;
            hint.layer      = layer;
            hint.provenance = provenance;
            hint.expert_ids = std::move(by_worker[i]);   // already ascending: `experts` is
            const std::vector<uint8_t> payload = pipe_encode_expert_prefetch_hint(hint);
            // seq_id 0: a hint is never correlated with a response, so it must not
            // consume an id from the request sequence.
            if (async_issue) {
                // D1: hints go through the same per-socket FIFO writer queue as
                // requests. Two threads calling send() on one socket could
                // interleave bytes inside a frame -- routing everything through
                // the single writer thread makes that impossible, and the FIFO
                // preserves the wire-order invariant (a hint can never overtake a
                // request frame on the same socket).
                wire_frame frame;
                frame.type    = PIPE_EXPERT_PREFETCH_HINT;
                frame.seq_id  = 0;
                frame.payload = payload;   // small; copy is fine
                try {
                    enqueue_frame(value, std::move(frame));
                } catch (...) {
                    ++hint_stats.n_send_failed;
                    continue;
                }
            } else if (!pipe_send_frame(*value.socket, PIPE_EXPERT_PREFETCH_HINT, 0,
                                        payload.data(), payload.size())) {
                ++hint_stats.n_send_failed;
                continue;
            }
            wp_issue_trace::note_hint_frame((uint64_t) payload.size());
            ++hint_stats.n_frames;
            hint_stats.n_experts += (uint64_t) hint.expert_ids.size();
            if (sent_in_flight) {
                ++hint_stats.n_sent_in_flight;
            }
            ++sent;
        }
        return sent;
    }

    // WP_SCORE_SUMMARY=1 only: PIPE_EXPERT_SCORE_SUMMARY frames for `layer`,
    // one per CONTIGUOUS RUN of experts each worker serves on this layer. The
    // served set comes from routes (the same table that routes requests), not
    // from info.expert_first/last: a worker's advertised range need not be
    // indexable against this layer's router (scores_by_expert is indexed by
    // global expert id, length = the layer's router width). Sent after the
    // layer's request, through the same FIFO writer queue as hints, so it is
    // not subject to the hint in-flight guard. Synchronous-issue mode has no
    // writer queue and skips the frame (counted as skipped), so it never
    // interleaves bytes with an outstanding request.
    size_t send_score_summary(int32_t layer, const std::vector<uint8_t> & scores_by_expert) {
        if (scores_by_expert.empty()) {
            return 0;
        }
        const auto route_it = routes.find(layer);
        if (route_it == routes.end()) {
            hint_stats.n_score_skipped += workers.size();
            return 0;
        }
        const std::vector<std::vector<size_t>> & layer_routes = route_it->second;
        const size_t n_scored = std::min(scores_by_expert.size(), layer_routes.size());
        // Sent after the layer's request frames. Async mode queues on the
        // socket's writer FIFO behind the request. Synchronous mode writes the
        // frame on this thread, after the request bytes are fully written, so
        // the two cannot interleave. Hints use the same ordering.
        size_t sent = 0;
        for (size_t wi = 0; wi < workers.size(); ++wi) {
            worker & value = workers[wi];
            if (!value.socket || poisoned) {
                ++hint_stats.n_score_skipped;
                continue;
            }
            // Maximal contiguous [first, last] runs of experts this worker serves.
            std::vector<std::pair<size_t, size_t>> runs;
            for (size_t e = 0; e < n_scored; ++e) {
                const std::vector<size_t> & owners = layer_routes[e];
                if (std::find(owners.begin(), owners.end(), wi) == owners.end()) {
                    continue;
                }
                if (!runs.empty() && runs.back().second + 1 == e) {
                    runs.back().second = e;
                } else {
                    runs.emplace_back(e, e);
                }
            }
            if (runs.empty()) {
                ++hint_stats.n_score_skipped;
                continue;
            }
            for (const auto & run : runs) {
                const size_t first = run.first;
                const size_t last  = run.second;
                pipe_expert_score_summary summary;
                summary.layer        = layer;
                summary.expert_first = (int32_t) first;
                summary.scores.assign(scores_by_expert.begin() + (ptrdiff_t) first,
                                      scores_by_expert.begin() + (ptrdiff_t) last + 1);
                const std::vector<uint8_t> payload = pipe_encode_expert_score_summary(summary);
                if (async_issue) {
                    wire_frame frame;
                    frame.type    = PIPE_EXPERT_SCORE_SUMMARY;
                    frame.seq_id  = 0;
                    frame.payload = payload;
                    try {
                        enqueue_frame(value, std::move(frame));
                    } catch (...) {
                        ++hint_stats.n_score_skipped;
                        break;
                    }
                } else if (!pipe_send_frame(*value.socket, PIPE_EXPERT_SCORE_SUMMARY, 0,
                                            payload.data(), payload.size())) {
                    ++hint_stats.n_score_skipped;
                    break;
                }
                ++hint_stats.n_score_frames;
                ++sent;
            }
        }
        return sent;
    }

    // WP_DISPATCH_DEDUP_ACTIVATIONS. `requests` is plan_requests()'s IMMEDIATE
    // output for one layer -- one entry per worker with a non-empty
    // assignment. Group requests by machine; for every machine with >= 2
    // members here, elect the lowest worker_index as PRIMARY and send it the
    // full activations with a publish request. Synchronously await that
    // primary's publish ack (this call blocks on the primary's socket) BEFORE
    // sending anything to the rest of the group ("secondaries"):
    //
    //   ack.success == true  -> secondaries get PIPE_EXPERT_DISPATCH_ACTS_REF
    //                           (no activation bytes; they read the shm the
    //                           primary just published).
    //   ack.success == false -> secondaries get the ORDINARY full ACTS, i.e.
    //                           today's path, exactly as if dedup had never
    //                           been attempted for this group. Zero secondary-
    //                           side risk: nothing was ever promised to them.
    //
    // WHY THE ACK MUST BE AWAITED BEFORE THE REF IS SENT (this is the whole
    // safety argument, not an optimisation detail). The primary sets its shm
    // segment's ready flag and unlinks-on-last-out using a refcount seeded at
    // publish time; it can only send PIPE_EXPERT_ACTS_PUBLISH_ACK AFTER that
    // segment exists and is marked ready (see the ACTS_PUBLISH handler in
    // wp-expert-worker.cpp). The spine's own program order then makes it
    // impossible to send a REF before that ack has been read on THIS thread --
    // there is no race to win, because there is nothing to race: the REF is
    // simply never sent until the fact it depends on is already true. A
    // secondary can therefore only ever open a segment that has already been
    // created and marked ready by the time the REF that names it exists. The
    // remaining failure mode (secondary-side shm_open/mmap failure despite the
    // segment being real and ready -- a purely local fault: permissions,
    // memory pressure, a kernel shm limit) is handled by the retry in
    // receive_partial(), not here.
    //
    // COST OF THIS ORDERING: the primary's publish-ack round trip is
    // synchronous on the dispatch thread, so secondaries in a dedup group are
    // issued strictly after the primary's ack, not concurrently with it. That
    // ack is small (2 bytes of payload) and local-ish (one remote round trip to
    // the SAME machine the bytes were already being sent to), which is why
    // this is gated to n_tokens > WP_DISPATCH_DEDUP_MIN_TOKENS -- at that
    // width the ack's cost is noise next to the multi-hundred-KB-to-multi-MB
    // per-worker payload it is replacing.
    //
    // BIT-EXACTNESS. layer_is_slice callers only: in slice mode every covering
    // worker's wire activations are the FULL, un-gathered [n_tokens x n_embd]
    // tensor (WP_DISPATCH_UNION measured tokens_needed==100% for exactly this
    // reason -- see the PIPE_VERSION 14 comment in pipe-protocol.h), so the
    // primary and every secondary in a machine group are computing on
    // byte-identical activations by construction: the secondary's copy IS the
    // primary's copy, read out of the same shm bytes the primary wrote, not a
    // re-encode. request.token_ids must be empty for every group member or
    // this function declines the whole group (defensive; should be
    // unreachable for a slice-mode layer under WP_DISPATCH_GATHER, which never
    // fires there, but this is not the place to assume that silently).
    void dedup_publish_and_ref(std::vector<planned_request> & requests, uint64_t seq_id,
                               int32_t layer, uint32_t n_tokens,
                               const std::vector<float> & activations, dispatch_state & state) {
        if (!dedup_activations || n_tokens <= dedup_min_tokens_ || !layer_slice_mode.at(layer)) {
            return;
        }
        std::map<std::string, std::vector<size_t>> groups; // machine -> indices into `requests`
        for (size_t i = 0; i < requests.size(); ++i) {
            if (workers[requests[i].worker_index].inproc) {
                // In-process engines have no socket: they cannot receive a dedup
                // publish or ACTS_REF. Never group them (a primary here would send
                // to a null socket).
                continue;
            }
            if (!requests[i].token_ids.empty()) {
                // A gathered (compacted) request on a layer this function
                // otherwise treats as slice-mode-identical. Should not happen
                // (see the comment above) but bit-exactness is not something
                // to gamble on: skip dedup for this request's worker entirely
                // by simply never adding it to a group.
                continue;
            }
            groups[workers[requests[i].worker_index].info.machine].push_back(i);
        }
        for (auto & [machine, idxs] : groups) {
            if (idxs.size() < 2) {
                continue; // nothing co-located this round; ordinary path.
            }
            std::sort(idxs.begin(), idxs.end(), [&](size_t a, size_t b) {
                return requests[a].worker_index < requests[b].worker_index;
            });
            const size_t primary_i = idxs.front();
            planned_request & primary = requests[primary_i];
            worker &          primary_worker = workers[primary.worker_index];

            pipe_expert_dispatch_acts_publish publish;
            publish.n_subscribers = (uint32_t) (idxs.size() - 1);
            publish.activations   = activations; // one copy; see below for why.
            const std::vector<uint8_t> publish_payload = pipe_encode_expert_dispatch_acts_publish(publish);

            if (!pipe_send_frame(*primary_worker.socket, PIPE_EXPERT_DISPATCH_BEGIN, seq_id,
                                 primary.begin_payload.data(), primary.begin_payload.size()) ||
                !pipe_send_frame(*primary_worker.socket, PIPE_EXPERT_DISPATCH_ACTS_PUBLISH, seq_id,
                                 publish_payload.data(), publish_payload.size())) {
                throw std::runtime_error("expert dispatcher failed to send dedup publish to worker " +
                                         primary_worker.info.endpoint);
            }
            note_in_flight_delta(state, +1);
            ++state.stats.requests_issued;
            primary.already_issued = true;

            // Synchronous: block on the primary's own ack before touching any
            // secondary. This frame is NOT the primary's PIPE_EXPERT_PARTIAL --
            // that is awaited later, normally, through the regular harvest
            // path, exactly like every other request in `requests`.
            pipe_frame_type      ack_type;
            uint64_t             ack_seq = 0;
            std::vector<uint8_t> ack_payload;
            if (!pipe_recv_frame(*primary_worker.socket, ack_type, ack_seq, ack_payload)) {
                throw std::runtime_error("expert dispatcher worker " + primary_worker.info.endpoint +
                                         " died while publishing dedup activations");
            }
            if (ack_seq != seq_id || ack_type != PIPE_EXPERT_ACTS_PUBLISH_ACK) {
                throw std::runtime_error("expert dispatcher worker " + primary_worker.info.endpoint +
                                         " sent an unexpected frame in place of the dedup publish ack");
            }
            const pipe_expert_acts_publish_ack ack =
                pipe_decode_expert_acts_publish_ack(ack_payload.data(), ack_payload.size());

            // Built once regardless of ack.success: needed as the fallback
            // payload on every secondary either way (immediately, if the
            // publish failed; later from receive_partial, if a secondary's
            // own shm read fails despite success). Same bytes primary just
            // published -- pipe_encode_expert_dispatch_acts encodes the exact
            // same `activations` vector, not a re-derivation.
            pipe_expert_dispatch_acts plain;
            plain.activations = activations;
            const std::vector<uint8_t> fallback_payload = pipe_encode_expert_dispatch_acts(plain);

            pipe_expert_dispatch_acts_ref ref;
            ref.n_tokens = n_tokens;
            const std::vector<uint8_t> ref_payload = pipe_encode_expert_dispatch_acts_ref(ref);

            for (size_t k = 1; k < idxs.size(); ++k) {
                planned_request & secondary = requests[idxs[k]];
                worker &          secondary_worker = workers[secondary.worker_index];
                secondary.dedup_role_secondary       = ack.success;
                secondary.dedup_fallback_acts_payload = fallback_payload;
                const bool sent =
                    pipe_send_frame(*secondary_worker.socket, PIPE_EXPERT_DISPATCH_BEGIN, seq_id,
                                    secondary.begin_payload.data(), secondary.begin_payload.size()) &&
                    (ack.success
                         ? pipe_send_frame(*secondary_worker.socket, PIPE_EXPERT_DISPATCH_ACTS_REF, seq_id,
                                           ref_payload.data(), ref_payload.size())
                         : pipe_send_frame(*secondary_worker.socket, PIPE_EXPERT_DISPATCH_ACTS, seq_id,
                                           fallback_payload.data(), fallback_payload.size()));
                if (!sent) {
                    throw std::runtime_error("expert dispatcher failed to send dedup request to worker " +
                                             secondary_worker.info.endpoint);
                }
                note_in_flight_delta(state, +1);
                ++state.stats.requests_issued;
                secondary.already_issued = true;
            }
        }
    }

    void issue_requests(std::vector<planned_request> & requests, uint64_t seq_id, dispatch_state & state) {
        // WP_ISSUE_WIDEST_FIRST: walk `requests` in issue_order (widest slice
        // first) so the long-pole worker's bytes hit the wire earliest. requests
        // is not necessarily one-per-worker (a non-slice layer skips workers with
        // no assignment), so index by worker and skip absent entries. When the
        // flag is off, issue_order is 0,1,2,... and this reproduces the original
        // order exactly. Fold order is unaffected (harvest uses requests order).
        std::vector<planned_request *> by_worker_index(workers.size(), nullptr);
        for (planned_request & request : requests) {
            by_worker_index[request.worker_index] = &request;
        }
        // WP_CONCURRENT_ISSUE: requests posted to a socket's sender thread in
        // this pass are joined in this same fixed (issue_order) order in the
        // second pass below, once every socket's job has been posted -- so the
        // wall time this loop pays for sends collapses to the MAX per-link send
        // instead of their SUM, while still throwing on the first FAILED send
        // in the same order the serial path would have reached it.
        std::vector<std::pair<worker *, planned_request *>> concurrent_pending;
        for (size_t widx : issue_order) {
            planned_request * req_ptr = by_worker_index[widx];
            if (req_ptr == nullptr) {
                continue;
            }
            planned_request & request = *req_ptr;
            if (request.already_issued) {
                // WP_DISPATCH_DEDUP_ACTIVATIONS already put this request's
                // BEGIN+ACTS(-variant) on the wire synchronously in
                // dedup_publish_and_ref() (a secondary's ACTS_REF cannot be
                // sent before its primary's publish is acknowledged, so it
                // cannot go through this generic per-worker loop). in_flight
                // and stats.requests_issued were already updated there too.
                continue;
            }
            worker & value = workers[request.worker_index];
            if (value.inproc) {
                // Issue never computes on the spine's thread. Prefill-sized requests are
                // handed to the engine's thread now (try_submit returns at once), so the
                // expert kernels overlap the spine's own queued work. Everything else, and
                // any submit the engine declines (capture open, lanes full), computes at
                // wait/finish_dispatch as before -- the engine refuses while a HIP graph
                // capture is open, so nothing is issued into a capturing stream.
                if (collect_stats || req_log_ != nullptr) {
                    request.issued_at = dispatch_clock::now();
                }
                const int32_t min_tokens = inproc_async_min_tokens();
                if (min_tokens > 0 && (int32_t) state.n_tokens >= min_tokens) {
                    uint64_t ticket = 0;
                    const char * reason = nullptr;
                    if (value.inproc->try_submit(request.inproc_wire, ticket, &reason)) {
                        request.inproc_ticket = ticket;
                    } else {
                        std::fprintf(stderr,
                                     "WARN wp inproc async fallback: layer=%d n_tokens=%u worker=%s "
                                     "reason=%s (computed at wait)\n",
                                     request.layer, state.n_tokens, value.info.endpoint.c_str(),
                                     reason != nullptr ? reason : "unknown");
                    }
                }
                note_in_flight_delta(state, +1);
                ++state.stats.requests_issued;
                continue;
            }
            // WP_ISSUE_TRACE: bytes this request puts on the wire, taken before any
            // payload is moved out below. Dedup'd requests (already_issued) were
            // sent from dedup_publish_and_ref() and are not counted here.
            if (wp_issue_trace::cur != nullptr) {
                uint64_t nb = request.payload.size() + request.begin_payload.size() +
                              request.acts_payload.size();
                for (const std::vector<uint8_t> & sp : request.stream_payloads) {
                    nb += sp.size();
                }
                wp_issue_trace::add_bytes((uint32_t) request.worker_index, nb);
            }
            const auto send_frame = [&](pipe_frame_type type, const std::vector<uint8_t> & payload) {
                const uint64_t it_s = wp_issue_trace::mark();
                const dispatch_clock::time_point send_started =
                    layer_trace_enabled() ? dispatch_clock::now() : dispatch_clock::time_point{};
                const bool send_ok = pipe_send_frame(*value.socket, type, seq_id, payload.data(), payload.size());
                if (layer_trace_enabled()) {
                    add_layer_trace(request.layer, &layer_trace_stats::send_ns,
                                    elapsed_ns(send_started, dispatch_clock::now()));
                }
                wp_issue_trace::add(wp_issue_trace::PH_IR_SEND_BLOCK, it_s);
                return send_ok;
            };
            if (collect_stats || req_log_ != nullptr) {
                request.issued_at = dispatch_clock::now();
            }
            if (value.shm != nullptr) {
                pipe_expert_shm_ref ref;
                if (!value.shm->write_request(request.payload.data(), request.payload.size(), ref)) {
                    throw std::runtime_error("expert dispatcher local shm request failed for " +
                                             value.info.endpoint + ": " + value.shm->error());
                }
                const std::vector<uint8_t> control = pipe_encode_expert_shm_ref(ref);
                if (!send_frame(PIPE_EXPERT_SHM_DISPATCH_REQ, control)) {
                    throw std::runtime_error("expert dispatcher failed to signal local shm request to worker " +
                                             value.info.endpoint);
                }
            } else if (request.stream_wire && request.stream_sent_via_writer) {
                // WP_STREAM_SEND_OVERLAP already enqueued every chunk (in
                // order) back in plan_requests(); just confirm the writer has
                // actually finished sending all of them before this call
                // returns, with the same error contract a failed send always
                // had (throw naming this worker).
                flush_writer(value);
            } else if (request.stream_wire) {
                for (const std::vector<uint8_t> & payload : request.stream_payloads) {
                    if (!send_frame(request.devplane_frame ? PIPE_EXPERT_DEVPLANE_CHUNK : PIPE_EXPERT_DISPATCH_CHUNK,
                                    payload)) {
                        throw std::runtime_error(
                            "expert dispatcher failed to send streamed expert request to worker " +
                            value.info.endpoint);
                    }
                }
            } else if (request.split_wire && async_issue) {
                wire_frame begin;
                begin.type = PIPE_EXPERT_DISPATCH_BEGIN;
                begin.seq_id = seq_id;
                begin.layer = request.layer;
                begin.payload = std::move(request.begin_payload);
                enqueue_frame(value, std::move(begin));
                wire_frame acts;
                acts.type = PIPE_EXPERT_DISPATCH_ACTS;
                acts.seq_id = seq_id;
                acts.layer = request.layer;
                acts.payload = std::move(request.acts_payload);
                enqueue_frame(value, std::move(acts));
            } else if (request.split_wire && concurrent_issue) {
                // Scatter: post BEGIN+ACTS to this worker's persistent sender
                // thread and move on to the next worker immediately -- do NOT
                // block here. All sockets' sends run concurrently; joined below
                // once every worker in this dispatch has been posted.
                post_concurrent_job(*value.sender, PIPE_EXPERT_DISPATCH_BEGIN, request.begin_payload,
                                    PIPE_EXPERT_DISPATCH_ACTS, request.acts_payload, seq_id);
                concurrent_pending.emplace_back(&value, &request);
                continue;
            } else if (request.split_wire) {
                if (!send_frame(PIPE_EXPERT_DISPATCH_BEGIN, request.begin_payload) ||
                    !send_frame(PIPE_EXPERT_DISPATCH_ACTS, request.acts_payload)) {
                    throw std::runtime_error("expert dispatcher failed to send split expert request to worker " +
                                             value.info.endpoint);
                }
            } else if (async_issue) {
                // D1: enqueue and return. The per-socket writer thread moves the
                // bytes; the dispatch thread is free to issue the next worker /
                // layer immediately. payload is moved out (bytes only) -- the
                // request keeps its assignments/token_ids for the await path.
                wire_frame frame;
                frame.type    = request.devplane_frame ? PIPE_EXPERT_DEVPLANE_REQ : PIPE_EXPERT_DISPATCH_REQ;
                frame.seq_id  = seq_id;
                frame.layer   = request.layer;
                frame.payload = std::move(request.payload);
                enqueue_frame(value, std::move(frame));
            } else if (concurrent_issue) {
                // Scatter (non-split path); see the split_frame branch above.
                post_concurrent_job(*value.sender,
                                    request.devplane_frame ? PIPE_EXPERT_DEVPLANE_REQ : PIPE_EXPERT_DISPATCH_REQ,
                                    request.payload, seq_id);
                concurrent_pending.emplace_back(&value, &request);
                continue;
            } else if (!send_frame(request.devplane_frame ? PIPE_EXPERT_DEVPLANE_REQ : PIPE_EXPERT_DISPATCH_REQ,
                                   request.payload)) {
                throw std::runtime_error("expert dispatcher failed to send expert(s) " +
                                         assignment_experts(request.assignments) + " to worker " +
                                         value.info.endpoint);
            }
            note_in_flight_delta(state, +1);
            ++state.stats.requests_issued;
        }
        // Join pass: block on each posted job in the same fixed order the
        // requests were posted (== issue_order), so a failure surfaces against
        // the same worker the serial path would have failed on first. This is
        // where the wait for "slowest link" actually happens -- everything
        // before this point only enqueued a job.
        for (auto & [worker_ptr, request_ptr] : concurrent_pending) {
            if (!join_concurrent_job(*worker_ptr->sender)) {
                if (request_ptr->split_wire) {
                    throw std::runtime_error("expert dispatcher failed to send split expert request to worker " +
                                             worker_ptr->info.endpoint);
                }
                throw std::runtime_error("expert dispatcher failed to send expert(s) " +
                                         assignment_experts(request_ptr->assignments) + " to worker " +
                                         worker_ptr->info.endpoint);
            }
            note_in_flight_delta(state, +1);
            ++state.stats.requests_issued;
        }
    }

    // Receive ONE partial and decode it into `out` (does NOT accumulate). Split
    // out of accumulate_partial so the caller can harvest partials in ARRIVAL
    // order while still summing them in a FIXED order -- see harvest_partials.
    void write_request_log(const planned_request & request, int32_t layer, uint32_t n_tokens,
                           const dispatch_state & state,
                           uint32_t transport_chunk = UINT32_MAX) {
        if (req_log_ == nullptr) {
            return;
        }
        // Column order: layer n_tokens worker_index n_experts ns_before_await
        // ns_blocked ns_issue_done ns_await_recv resp_bytes ns_unpack
        // await_start_ns await_end_ns seq_id chunk_index.
        // WP_DISPATCH_REQ_LOG_TIMELINE=1 appends four more (0 when
        // hdr_done_ns was never stamped, e.g. this row is a retry/chunk that
        // didn't call await_response with the out-param this time):
        //   ns_hdr_wait   await_started_at -> response HEADER landing
        //                 (request wire + worker queue + worker service, up
        //                 to but not including this frame's body transfer).
        //   ns_body_wait  header landing -> await_finished_at (body transfer,
        //                 the counterpart of the worker's own ns_recv_body
        //                 but measured on THIS frame in THIS direction).
        //   epoch_await_start_ns / epoch_await_end_ns: CLOCK_REALTIME at
        //                 await_started_at / await_finished_at, for
        //                 scripts/wp-req-timeline.py's offline clock-offset
        //                 estimate against the worker's own epoch stamps.
        fprintf(req_log_, "%d %u %zu %zu %llu %llu %llu %llu %llu %llu %llu %llu %llu %u",
                layer, n_tokens, request.worker_index, request.assignments.size(),
                (unsigned long long) elapsed_ns(request.issued_at, request.await_started_at),
                (unsigned long long) elapsed_ns(request.await_started_at, request.await_finished_at),
                (unsigned long long) elapsed_ns(request.issued_at, request.await_started_at),
                (unsigned long long) elapsed_ns(request.await_started_at, request.await_finished_at),
                (unsigned long long) request.response_bytes,
                (unsigned long long) request.unpack_ns,
                (unsigned long long) elapsed_ns(state.req_dispatch_start_, request.await_started_at),
                (unsigned long long) elapsed_ns(state.req_dispatch_start_, request.await_finished_at),
                (unsigned long long) state.seq_id,
                transport_chunk == UINT32_MAX ? state.chunk_index : transport_chunk);
        if (req_log_timeline_) {
            const uint64_t await_started_ns = (uint64_t) std::chrono::duration_cast<
                std::chrono::nanoseconds>(request.await_started_at.time_since_epoch()).count();
            const uint64_t ns_hdr_wait = request.hdr_done_ns > await_started_ns
                ? request.hdr_done_ns - await_started_ns : 0;
            const uint64_t ns_total_wait =
                elapsed_ns(request.await_started_at, request.await_finished_at);
            const uint64_t ns_body_wait = ns_total_wait > ns_hdr_wait
                ? ns_total_wait - ns_hdr_wait : 0;
            const uint64_t epoch_await_end_ns = request.await_started_realtime_ns != 0
                ? request.await_started_realtime_ns + ns_total_wait : 0;
            fprintf(req_log_, " %llu %llu %llu %llu",
                    (unsigned long long) ns_hdr_wait, (unsigned long long) ns_body_wait,
                    (unsigned long long) request.await_started_realtime_ns,
                    (unsigned long long) epoch_await_end_ns);
        }
        fprintf(req_log_, "\n");
        fflush(req_log_);
    }

    void receive_partial(std::vector<float> &             out,
                         size_t                           n_values,
                         planned_request &                request,
                         uint64_t                         seq_id,
                         int32_t                          layer,
                         uint32_t                         n_tokens,
                         dispatch_clock::time_point *     last_response,
                         dispatch_state &                 state) {
        // WP_DISPATCH_RECV_AHEAD: this request's chunks are being (or already
        // were) drained/decoded on its worker's reader thread -- fold the
        // result instead of touching the socket ourselves. See
        // fold_recv_ahead_result()'s comment for exactly which side effects
        // get replayed and in what order.
        if (request.recv_ahead_job_) {
            fold_recv_ahead_result(out, request, layer, last_response, state);
            GGML_UNUSED(seq_id);
            GGML_UNUSED(n_values);
            GGML_UNUSED(n_tokens);
            return;
        }
        std::vector<uint8_t>  payload;
        // WP_DISPATCH_REQ_LOG=path: one line per request. The complete column
        // order is documented at write_request_log below.
        //
        // n_tokens added 2026-08-03: prefill (>1) vs decode (==1). Without it the
        // spine-side wire timings could not be split by phase either, so joining
        // against the worker log to get `wire = ns_blocked - worker_service` gave
        // one blended number across two workloads that differ by ~500x in tokens.
        //
        // ns_before_await is issue -> the moment we START awaiting this request;
        // the spine is doing its own work (issuing others, awaiting an earlier
        // worker) during it. ns_blocked is the recv itself. THE SPLIT IS THE
        // POINT: per-worker `wait` in the existing stats is issue -> consumed,
        // so for a worker awaited second or third it silently includes time the
        // spine spent on the first, which is why those waits sum to 287 ms
        // against a 156 ms dispatch wall. Only ns_blocked is time genuinely
        // spent waiting on the wire and the worker.
        //
        // Join offline against the worker's own WP_REQ_LOG ns_wall (same request
        // order per worker) to get wire = ns_blocked - worker_service.
        const auto wp_await_t0 = req_log_ != nullptr ? dispatch_clock::now()
                                                     : dispatch_clock::time_point();
        request.await_started_at = wp_await_t0;
        if (req_log_timeline_) {
            request.await_started_realtime_ns = realtime_ns_now();
        }
        const dispatch_clock::time_point recv_started =
            layer_trace_enabled() ? dispatch_clock::now() : dispatch_clock::time_point{};
        uint64_t         wanted_seq_id = seq_id;
        pipe_frame_type  type          = await_response(request, wanted_seq_id, payload, state,
                                                         req_log_timeline_ ? &request.hdr_done_ns : nullptr);
        const bool       streamed      = type == PIPE_EXPERT_PARTIAL_STREAM ||
                                         type == PIPE_EXPERT_PARTIAL_CHUNK;
        if (!streamed) {
            note_in_flight_delta(state, -1);
        }
        dispatch_clock::time_point response_received_at = dispatch_clock::now();
        // WP_DISPATCH_DEDUP_ACTIVATIONS FALLBACK. A secondary sent
        // PIPE_EXPERT_DISPATCH_ACTS_REF answers PIPE_ERR_ACTS_UNAVAILABLE,
        // never a partial, when its bounded local wait on the shm segment came
        // up empty (see the frame's handler in wp-expert-worker.cpp). That is
        // the ONE failure mode this mechanism is allowed to have: the primary
        // already confirmed (PIPE_EXPERT_ACTS_PUBLISH_ACK, awaited BEFORE this
        // REF was ever sent -- see dedup_publish_and_ref()) that the segment
        // was published and ready, so a secondary that still cannot read it is
        // hitting a purely LOCAL fault (permissions, memory pressure, a kernel
        // shm limit) with no route to a correct answer over this frame. Retry
        // ONCE, same worker, ordinary inline bytes -- exactly what would have
        // been sent had dedup never been attempted for this one request. This
        // is the ONLY place fallback happens; it is deliberately NOT triggered
        // by a general PIPE_ERROR (a real protocol/compute error on a normal
        // request must still throw, never silently retry with different
        // bytes) and it is bounded to one attempt so a wedged worker still
        // fails loudly rather than looping.
        if (type == PIPE_ERROR && request.dedup_role_secondary && !request.dedup_retried) {
            const pipe_error probe = pipe_decode_error(payload.data(), payload.size());
            if (probe.code == (uint32_t) PIPE_ERR_ACTS_UNAVAILABLE) {
                request.dedup_retried = true;
                worker & value = workers[request.worker_index];
                // Bit-exactness: dedup_fallback_acts_payload was encoded from the
                // SAME `activations` slice the primary published, at plan time --
                // this is not a re-derivation, it is the untouched fallback copy
                // this mechanism exists to make available. See
                // dedup_publish_and_ref() for where it is populated.
                const uint64_t retry_seq = wanted_seq_id | (1ull << 63);
                note_in_flight_delta(state, +1);
                const bool sent =
                    pipe_send_frame(*value.socket, PIPE_EXPERT_DISPATCH_BEGIN, retry_seq,
                                    request.begin_payload.data(), request.begin_payload.size()) &&
                    pipe_send_frame(*value.socket, PIPE_EXPERT_DISPATCH_ACTS, retry_seq,
                                    request.dedup_fallback_acts_payload.data(),
                                    request.dedup_fallback_acts_payload.size());
                if (!sent) {
                    throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                             " failed to send the dedup fallback for expert(s) " +
                                             assignment_experts(request.assignments));
                }
                wanted_seq_id = retry_seq;
                type = await_response(request, wanted_seq_id, payload, state,
                                      req_log_timeline_ ? &request.hdr_done_ns : nullptr);
                if (type != PIPE_EXPERT_PARTIAL_STREAM) {
                    note_in_flight_delta(state, -1);
                }
                response_received_at = dispatch_clock::now();
            }
        }
        request.await_finished_at = req_log_ != nullptr ? response_received_at
                                                         : dispatch_clock::time_point();
        request.response_bytes = req_log_ != nullptr && type != PIPE_EXPERT_PARTIAL_STREAM
            ? payload.size() : 0;
        if (collect_stats && last_response != nullptr) {
            *last_response = response_received_at;
            // per-request wait is only tracked for the primary wait loop via stats.workers
        }
        if (speed_split) {
            request.wait_ns = elapsed_ns(request.issued_at, dispatch_clock::now());
        }
        worker & value = workers[request.worker_index];
        if (type == PIPE_ERROR) {
            const pipe_error error = pipe_decode_error(payload.data(), payload.size());
            throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                     " rejected expert(s) " + assignment_experts(request.assignments) +
                                     " on layer " + std::to_string(layer) + " with code " +
                                     std::to_string(error.code) + ": " + error.msg);
        }
        if (request.stream_wire && type != PIPE_EXPERT_PARTIAL_CHUNK) {
            if (streamed) {
                note_in_flight_delta(state, -1);
            }
            throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                     " returned a non-chunk partial for a streamed request");
        }
        if (!request.stream_wire && type != PIPE_EXPERT_PARTIAL &&
            type != PIPE_EXPERT_PARTIAL_STREAM) {
            throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                     " returned frame type " + std::to_string((uint32_t) type) +
                                     " for expert(s) " + assignment_experts(request.assignments));
        }

        if (request.stream_wire) {
            const uint32_t total_rows = request.token_ids.empty()
                ? n_tokens : (uint32_t) request.token_ids.size();
            const uint32_t chunk_count = (uint32_t) request.stream_payloads.size();
            const size_t total_values = (size_t) total_rows * (size_t) n_embd;
            out.assign(total_values, 0.0f);
            for (uint32_t chunk_index = 0; chunk_index < chunk_count; ++chunk_index) {
                if (chunk_index != 0) {
                    type = await_response(request, wanted_seq_id, payload, state,
                                          req_log_timeline_ ? &request.hdr_done_ns : nullptr);
                    response_received_at = dispatch_clock::now();
                    // Mirror chunk 0's handling (above, before this stream_wire
                    // branch): a worker-side protocol rejection sent mid-stream
                    // is a PIPE_ERROR with a real code and message -- decode and
                    // surface it exactly as chunk 0 does, instead of collapsing
                    // it into the generic "interleaved a non-chunk frame"
                    // message below. That message is for the one case it can
                    // actually mean (an unrecognised/wrong frame type arrived),
                    // not for a worker that explained itself.
                    if (type == PIPE_ERROR) {
                        note_in_flight_delta(state, -1);
                        const pipe_error error = pipe_decode_error(payload.data(), payload.size());
                        throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                                 " rejected expert(s) " + assignment_experts(request.assignments) +
                                                 " on layer " + std::to_string(layer) + " chunk " +
                                                 std::to_string(chunk_index) + " with code " +
                                                 std::to_string(error.code) + ": " + error.msg);
                    }
                    if (type != PIPE_EXPERT_PARTIAL_CHUNK) {
                        note_in_flight_delta(state, -1);
                        throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                                 " interleaved a non-chunk frame while sending partials");
                    }
                }
                const uint32_t base = total_rows / chunk_count;
                const uint32_t want_start = chunk_index * base;
                const uint32_t want_end = chunk_index + 1 == chunk_count
                    ? total_rows : want_start + base;
                const size_t chunk_values = (size_t) (want_end - want_start) * (size_t) n_embd;
                // Same WP_EXPERT_WIRE_GPU_UNPACK gate as receive_partial()'s
                // plain-partial branch, sized to THIS CHUNK's rows (a stream
                // chunk is n_tokens/chunk_count rows; the default floor is 64 rows).
                const bool want_gpu_unpack =
                    gpu_unpack_enabled() && chunk_values >= gpu_unpack_min_tokens() * (size_t) n_embd;
                pipe_expert_partial_chunk response;
                const dispatch_clock::time_point decode_started =
                    layer_trace_enabled() ? dispatch_clock::now() : dispatch_clock::time_point{};
                try {
                    response = pipe_decode_expert_partial_chunk(payload.data(), payload.size(), n_embd,
                                                                want_gpu_unpack);
                } catch (const std::exception & error) {
                    note_in_flight_delta(state, -1);
                    throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                             " returned an invalid streamed partial: " + error.what());
                }
                if (response.chunk_index != chunk_index || response.chunk_count != chunk_count ||
                    response.total_tokens != total_rows || response.token_start != want_start ||
                    response.token_end != want_end || response.partial.layer != layer ||
                    response.partial.n_tokens != want_end - want_start) {
                    note_in_flight_delta(state, -1);
                    throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                             " returned the wrong streamed partial range");
                }
                float * dst_row = out.data() + (size_t) want_start * (size_t) n_embd;
                if (response.partial.dtype == PIPE_HIDDEN_ML8_4) {
                    // Kept packed: dequantize straight into `out` at this
                    // chunk's offset -- GPU dequant (or its CPU fallback, same
                    // packed bytes either way) writes directly where the plain
                    // f32 branch below would otherwise std::copy into, so
                    // there is no separate unpack-then-copy step for this path.
                    const size_t expect_bytes = (chunk_values / 32ull) * 18ull;
                    if (chunk_values % 32ull != 0 || response.partial.wire_bytes.size() != expect_bytes) {
                        note_in_flight_delta(state, -1);
                        throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                                 " returned the wrong packed ml8_4 streamed chunk size");
                    }
                    bool gpu_ok = ggml_cuda_expert_wire_unpack_ml8_4_download != nullptr &&
                                 gpu_unpack_fold(
                                     response.partial.wire_bytes.data(), (int64_t) chunk_values,
                                     /*accumulate=*/false) &&
                                 ggml_cuda_expert_wire_unpack_ml8_4_download(dst_row, (int64_t) chunk_values);
                    if (gpu_ok) {
                        static std::atomic<bool> logged{false};
                        if (!logged.exchange(true)) {
                            std::fprintf(stderr, "pipe: WP_EXPERT_WIRE_GPU_UNPACK engaged (device ml8_4 dequant, streamed chunk path)\n");
                        }
                    } else {
                        pipe_expert_wire_unpack_ml8_4(dst_row, response.partial.wire_bytes.data(), chunk_values);
                    }
                    if (layer_trace_enabled()) {
                        add_layer_trace(layer, &layer_trace_stats::decode_ns,
                                        elapsed_ns(decode_started, dispatch_clock::now()));
                    }
                    // Non-finite check on the dequantized f32 result, same
                    // message/semantics as the f32 branch below (folded into
                    // ITS single pass too -- see copy_ns's comment on
                    // layer_trace_stats for why this used to be a second,
                    // untimed full-array pass).
                    const dispatch_clock::time_point copy_started =
                        layer_trace_enabled() ? dispatch_clock::now() : dispatch_clock::time_point{};
                    for (size_t i = 0; i < chunk_values; ++i) {
                        if (std::isfinite(dst_row[i])) {
                            continue;
                        }
                        note_in_flight_delta(state, -1);
                        throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                                 " returned a NON-FINITE streamed partial");
                    }
                    if (layer_trace_enabled()) {
                        add_layer_trace(layer, &layer_trace_stats::copy_ns,
                                        elapsed_ns(copy_started, dispatch_clock::now()));
                    }
                } else {
                    if (response.partial.partial.size() != chunk_values) {
                        note_in_flight_delta(state, -1);
                        throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                                 " returned the wrong streamed partial range");
                    }
                    if (layer_trace_enabled()) {
                        add_layer_trace(layer, &layer_trace_stats::decode_ns,
                                        elapsed_ns(decode_started, dispatch_clock::now()));
                    }
                    // ONE pass instead of the previous isfinite-scan-then-
                    // std::copy: same total element count, half the memory
                    // traffic over this buffer. copy_ns times it separately
                    // from decode_ns so a live trace can see this step's cost
                    // even though it is not part of "unpack".
                    const dispatch_clock::time_point copy_started =
                        layer_trace_enabled() ? dispatch_clock::now() : dispatch_clock::time_point{};
                    for (size_t i = 0; i < chunk_values; ++i) {
                        const float v = response.partial.partial[i];
                        if (!std::isfinite(v)) {
                            note_in_flight_delta(state, -1);
                            throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                                     " returned a NON-FINITE streamed partial");
                        }
                        dst_row[i] = v;
                    }
                    if (layer_trace_enabled()) {
                        add_layer_trace(layer, &layer_trace_stats::copy_ns,
                                        elapsed_ns(copy_started, dispatch_clock::now()));
                    }
                }
                request.response_bytes = payload.size();
                request.await_finished_at = req_log_ != nullptr ? response_received_at
                                                                 : dispatch_clock::time_point();
                request.unpack_ns = elapsed_ns(decode_started, dispatch_clock::now());
                if (req_log_ != nullptr) {
                    write_request_log(request, layer, want_end - want_start, state, chunk_index);
                }
                if (collect_stats && last_response != nullptr) {
                    *last_response = response_received_at;
                }
            }
            note_in_flight_delta(state, -1);
            if (layer_trace_enabled()) {
                add_layer_trace(layer, &layer_trace_stats::recv_ns,
                                elapsed_ns(recv_started, dispatch_clock::now()));
            }
            GGML_ASSERT(out.size() == total_values);
            GGML_UNUSED(n_values);
            return;
        }

        if (type == PIPE_EXPERT_PARTIAL_STREAM) {
            std::vector<std::vector<float>> partials;
            std::vector<uint8_t> received;
            uint32_t part_count = 0;
            size_t n_received = 0;
            size_t next_fold = 0;
            dispatch_clock::time_point first_fold_at;
            dispatch_clock::time_point last_ready_at = response_received_at;
            const uint32_t want_rows = request.token_ids.empty()
                ? n_tokens : (uint32_t) request.token_ids.size();
            const size_t want_vals = (size_t) want_rows * (size_t) n_embd;
            out.assign(want_vals, 0.0f);
            for (;;) {
                const dispatch_clock::time_point frame_ready_at = response_received_at;
                if (type != PIPE_EXPERT_PARTIAL_STREAM) {
                    note_in_flight_delta(state, -1);
                    throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                             " interleaved a non-stream frame while sending partials");
                }
                pipe_expert_partial_stream stream_partial;
                try {
                    const dispatch_clock::time_point decode_started =
                        layer_trace_enabled() ? dispatch_clock::now() : dispatch_clock::time_point{};
                    stream_partial = pipe_decode_expert_partial_stream(
                        payload.data(), payload.size(), n_embd);
                    if (layer_trace_enabled()) {
                        add_layer_trace(layer, &layer_trace_stats::decode_ns,
                                        elapsed_ns(decode_started, dispatch_clock::now()));
                    }
                } catch (const std::exception & error) {
                    note_in_flight_delta(state, -1);
                    throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                             " returned an invalid streamed partial for expert(s) " +
                                             assignment_experts(request.assignments) + ": " + error.what());
                }
                if (stream_partial.part_count > 64) {
                    note_in_flight_delta(state, -1);
                    throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                             " returned too many streamed partials");
                }
                if (part_count == 0) {
                    part_count = stream_partial.part_count;
                    partials.resize(part_count);
                    received.assign(part_count, 0);
                } else if (stream_partial.part_count != part_count) {
                    note_in_flight_delta(state, -1);
                    throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                             " changed streamed partial count");
                }
                const size_t part_index = stream_partial.part_index;
                if (received[part_index] != 0) {
                    note_in_flight_delta(state, -1);
                    throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                             " repeated a streamed partial");
                }
                const pipe_expert_partial & partial = stream_partial.partial;
                if (partial.layer != layer || partial.n_tokens != want_rows ||
                    partial.partial.size() != want_vals) {
                    note_in_flight_delta(state, -1);
                    throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                             " returned the wrong streamed partial shape for expert(s) " +
                                             assignment_experts(request.assignments));
                }
                for (size_t i = 0; i < partial.partial.size(); ++i) {
                    if (std::isfinite(partial.partial[i])) {
                        continue;
                    }
                    note_in_flight_delta(state, -1);
                    const size_t row = i / (size_t) n_embd;
                    const uint32_t token = request.token_ids.empty()
                        ? (uint32_t) row : request.token_ids[row];
                    throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                             " returned a NON-FINITE streamed partial at layer " +
                                             std::to_string(layer) + " row " + std::to_string(row) +
                                             " (token " + std::to_string(token) + ") dim " +
                                             std::to_string(i % (size_t) n_embd) + " for expert(s) " +
                                             assignment_experts(request.assignments));
                }
                partials[part_index] = std::move(stream_partial.partial.partial);
                received[part_index] = 1;
                ++n_received;
                request.response_bytes += payload.size();
                last_ready_at = frame_ready_at;
                while (next_fold < part_count && received[next_fold] != 0) {
                    const bool early = n_received < part_count;
                    if (collect_stats && first_fold_at == dispatch_clock::time_point()) {
                        first_fold_at = dispatch_clock::now();
                    }
                    scatter_add(out, partials[next_fold], request);
                    if (collect_stats && early) {
                        ++state.stats.n_partials_folded_early;
                    }
                    ++next_fold;
                }
                if (n_received == part_count) {
                    note_in_flight_delta(state, -1);
                    if (collect_stats && first_fold_at != dispatch_clock::time_point() &&
                        last_ready_at > first_fold_at) {
                        state.stats.ns_fold_overlapped += elapsed_ns(first_fold_at, last_ready_at);
                    }
                    break;
                }
                type = await_response(request, wanted_seq_id, payload, state,
                                      req_log_timeline_ ? &request.hdr_done_ns : nullptr);
                response_received_at = dispatch_clock::now();
            }
            request.await_finished_at = req_log_ != nullptr ? response_received_at
                                                             : dispatch_clock::time_point();
            if (collect_stats && last_response != nullptr) {
                *last_response = response_received_at;
            }
            if (layer_trace_enabled()) {
                add_layer_trace(layer, &layer_trace_stats::recv_ns,
                                elapsed_ns(recv_started, dispatch_clock::now()));
            }
            if (dispatch_hash_trace_enabled()) {
                const uint64_t hash = dispatch_hash_fnv1a(out.data(), out.size() * sizeof(float));
                if (value.inproc) {
                    std::fprintf(stderr,
                                 "DISPPART seq=%llu layer=%d worker=inproc h=%llu\n",
                    (unsigned long long) state.dispatch_hash_seq_, layer,
                                 (unsigned long long) hash);
                } else {
                    std::fprintf(stderr,
                                 "DISPPART seq=%llu layer=%d worker=%zu h=%llu\n",
                                 (unsigned long long) state.dispatch_hash_seq_, layer,
                                 request.worker_index, (unsigned long long) hash);
                }
            }
            GGML_ASSERT(out.size() == want_vals);
            GGML_UNUSED(n_values);
            return;
        }

        if (layer_trace_enabled()) {
            add_layer_trace(layer, &layer_trace_stats::recv_ns,
                            elapsed_ns(recv_started, dispatch_clock::now()));
        }
        // Partial carries (layer, n_tokens); token identity is the layout of
        // partial[token * n_embd + dim]. Do not rely on arrival ordering across
        // workers -- each partial is a full [n_tokens * n_embd] block.
        //
        // Under the spine-side gather this request may have carried only a subset
        // of rows, so the shape we expect back is THIS REQUEST'S row count, not
        // the layer's. token_ids empty = identity = the layer's n_tokens.
        const uint32_t want_rows = request.token_ids.empty()
            ? n_tokens : (uint32_t) request.token_ids.size();
        const size_t   want_vals = (size_t) want_rows * (size_t) n_embd;
        // WP_EXPERT_WIRE_GPU_UNPACK=1: ask the decoder to leave an ML8_4
        // frame packed (wire_bytes) instead of dequantizing it on the CPU.
        // Gated on size so a single-token decode step (n_tokens==1) never
        // pays an upload/download round trip for one row.
        const bool want_gpu_unpack = gpu_unpack_enabled() && want_vals >= gpu_unpack_min_tokens() * (size_t) n_embd;
        pipe_expert_partial partial;
        try {
            const dispatch_clock::time_point decode_started =
                layer_trace_enabled() ? dispatch_clock::now() : dispatch_clock::time_point{};
            partial = pipe_decode_expert_partial(payload.data(), payload.size(), n_embd, want_gpu_unpack);
            if (layer_trace_enabled() && partial.dtype != PIPE_HIDDEN_ML8_4) {
                // GPU-unpack path (below) times itself separately, including
                // the CPU fallback branch inside it -- this bucket is only
                // for the ordinary CPU decode-to-f32 case.
                add_layer_trace(layer, &layer_trace_stats::decode_ns,
                                elapsed_ns(decode_started, dispatch_clock::now()));
            }
        } catch (const std::exception & error) {
            throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                     " returned an invalid partial for expert(s) " +
                                     assignment_experts(request.assignments) + ": " + error.what());
        }
        if (partial.layer != layer || partial.n_tokens != want_rows) {
            throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                     " returned the wrong partial shape for expert(s) " +
                                     assignment_experts(request.assignments) +
                                     " (layer=" + std::to_string(partial.layer) +
                                     " want=" + std::to_string(layer) +
                                     " n_tokens=" + std::to_string(partial.n_tokens) +
                                     " want_n_tokens=" + std::to_string(want_rows) + ")");
        }
        if (partial.dtype == PIPE_HIDDEN_ML8_4) {
            // Kept packed by the decoder above (want_gpu_unpack was true and
            // this frame really was ML8_4 -- a stale worker's f32 fallback
            // decodes to the ordinary f32 branch below instead, dtype forced
            // to PIPE_HIDDEN_F32 by pipe_decode_expert_partial()).
            // 18 bytes per 32 values (PIPE_HIDDEN_ML8_4 wire layout).
            const size_t expect_bytes = (want_vals / 32ull) * 18ull;
            if (want_vals % 32ull != 0 || partial.wire_bytes.size() != expect_bytes) {
                throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                         " returned the wrong packed ml8_4 partial size for expert(s) " +
                                         assignment_experts(request.assignments));
            }
            const dispatch_clock::time_point decode_started =
                layer_trace_enabled() ? dispatch_clock::now() : dispatch_clock::time_point{};
            out.resize(want_vals);
            bool gpu_ok = ggml_cuda_expert_wire_unpack_ml8_4_download != nullptr &&
                         gpu_unpack_fold(
                             partial.wire_bytes.data(), (int64_t) want_vals, /*accumulate=*/false) &&
                         ggml_cuda_expert_wire_unpack_ml8_4_download(out.data(), (int64_t) want_vals);
            if (gpu_ok) {
                static std::atomic<bool> logged{false};
                if (!logged.exchange(true)) {
                    std::fprintf(stderr, "pipe: WP_EXPERT_WIRE_GPU_UNPACK engaged (device ml8_4 dequant, plain partial path)\n");
                }
            } else {
                // GPU wrapper missing/failed (weak symbol null in a CPU-only
                // build, or a device error): dequantize the SAME packed bytes
                // on CPU instead of dropping the worker's answer. Same
                // centroid table and fp16 widening as the GPU kernel (see the
                // comment on ggml_cuda_expert_wire_unpack_ml8_4_fold), so this
                // is not a different result, only a slower path this once.
                pipe_expert_wire_unpack_ml8_4(out.data(), partial.wire_bytes.data(), want_vals);
            }
            if (layer_trace_enabled()) {
                add_layer_trace(layer, &layer_trace_stats::decode_ns,
                                elapsed_ns(decode_started, dispatch_clock::now()));
            }
        } else {
            if (partial.partial.size() != want_vals) {
                throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                         " returned the wrong partial shape for expert(s) " +
                                         assignment_experts(request.assignments));
            }
            out.assign(partial.partial.begin(), partial.partial.end());
        }
        if (dispatch_hash_trace_enabled()) {
            const uint64_t hash = dispatch_hash_fnv1a(out.data(), out.size() * sizeof(float));
            if (value.inproc) {
                std::fprintf(stderr,
                             "DISPPART seq=%llu layer=%d worker=inproc h=%llu\n",
                             (unsigned long long) state.dispatch_hash_seq_, layer,
                             (unsigned long long) hash);
            } else {
                std::fprintf(stderr,
                             "DISPPART seq=%llu layer=%d worker=%zu h=%llu\n",
                             (unsigned long long) state.dispatch_hash_seq_, layer,
                             request.worker_index, (unsigned long long) hash);
            }
        }
        // `out` is ALWAYS f32 here regardless of what dtype the worker put on
        // the wire (PIPE_VERSION 13's self-describing dtype tag): the tag
        // lives on the frame, and either pipe_decode_expert_partial() (CPU
        // path) or the GPU-unpack branch above does the widening/dequant
        // before this function returns. The spine does not need to know or
        // configure anything about a worker's dtype choice -- it only ever
        // operates on f32, and scatter_add below sums in f32 either way.
        // MAD-LAB DIAGNOSTIC: the spine validates every weight it SENDS (see
        // pipe-protocol.cpp, "expert dispatch has a non-finite weight") but never
        // validated a partial it RECEIVES. That asymmetry let a worker return
        // NaN rows that landed silently in ffn_moe_out via scatter_add, and only
        // surfaced one layer later as a bogus "non-finite weight" rejection --
        // blaming the spine's routing for the previous layer's corrupted output.
        // Name the worker and the row instead. Runs on the FINAL f32 result
        // regardless of which path produced it (CPU decode or GPU dequant),
        // same message/semantics either way.
        for (size_t i = 0; i < out.size(); ++i) {
            if (std::isfinite(out[i])) {
                continue;
            }
            const size_t row = i / (size_t) n_embd;
            const uint32_t token = request.token_ids.empty()
                ? (uint32_t) row : request.token_ids[row];
            throw std::runtime_error("expert dispatcher worker " + value.info.endpoint +
                                     " returned a NON-FINITE partial at layer " +
                                     std::to_string(layer) + " row " + std::to_string(row) +
                                     " (token " + std::to_string(token) + ") dim " +
                                     std::to_string(i % (size_t) n_embd) +
                                     " for expert(s) " + assignment_experts(request.assignments));
        }
        GGML_ASSERT(out.size() == want_vals);
        GGML_UNUSED(n_values);
    }

    // Original behaviour, kept for the deferred-fold path: receive and add.
    void accumulate_partial(std::vector<float> &             result,
                            planned_request &                request,
                            uint64_t                         seq_id,
                            int32_t                          layer,
                            uint32_t                         n_tokens,
                            dispatch_clock::time_point *     last_response,
                            dispatch_state &                 state) {
        std::vector<float> one;
        receive_partial(one, result.size(), request, seq_id, layer, n_tokens, last_response, state);
        const auto unpack_t0 = req_log_ != nullptr ? dispatch_clock::now()
                                                   : dispatch_clock::time_point();
        const dispatch_clock::time_point fold_started =
            layer_trace_enabled() ? dispatch_clock::now() : dispatch_clock::time_point{};
        scatter_add(result, one, request);
        if (layer_trace_enabled()) {
            add_layer_trace(layer, &layer_trace_stats::fold_ns,
                            elapsed_ns(fold_started, dispatch_clock::now()));
        }
        if (req_log_ != nullptr) {
            request.unpack_ns = elapsed_ns(unpack_t0, dispatch_clock::now());
            write_request_log(request, layer, n_tokens, state);
        }
        // WP_RECV_AHEAD_NO_ZERO: `one` is provably done being read (scatter_add
        // above already summed it into `result`) and nothing else touches it
        // below this point, so it is safe to hand back to the pool here.
        if (recv_ahead_no_zero_enabled()) {
            release_recv_ahead_buffer(std::move(one));
        }
    }

    // Add a worker's partial into the layer result. Identity (token_ids empty) is
    // a straight elementwise add; under the gather the partial's row r belongs to
    // original token token_ids[r]. Rows no worker asked for are left untouched,
    // which is correct because they had a zero routing weight everywhere and the
    // caller zero-initialises `result`.
    void scatter_add(std::vector<float> &      result,
                     const std::vector<float> & one,
                     const planned_request &    request) const {
        // WP_SIMD_UNPACK: vectorized f32 accumulate (bit-identical to the scalar
        // add; only the per-element add is vectorized, cross-partial sum ORDER is
        // still set by the caller's fixed request order, unchanged). Default off.
        const bool simd = pipe_simd_unpack_enabled() != 0;
        if (request.token_ids.empty()) {
            GGML_ASSERT(one.size() == result.size());
            // WP_EXPERT_WIRE_UNPACK_THREADS=N: split the elementwise add over
            // row blocks. Each thread owns a disjoint index range, so this is
            // bit-identical to the single-threaded loop for every element --
            // only which thread does the add changes, never the order any one
            // result[i] is summed in (unlike a tree/pairwise reduction, this
            // never combines two partial sums together).
            const int nt = pipe_expert_wire_unpack_threads();
            const size_t width = (size_t) n_embd;
            const size_t min_rows_per_thread = 64; // don't thread a tiny partial
            if (nt > 1 && result.size() >= (size_t) nt * width * min_rows_per_thread) {
                static std::atomic<bool> logged{false};
                if (!logged.exchange(true)) {
                    std::fprintf(stderr, "pipe: WP_EXPERT_WIRE_UNPACK_THREADS=%d engaged (scatter_add fold)\n", nt);
                }
                const size_t n_rows = result.size() / width;
                const size_t rows_per = (n_rows + (size_t) nt - 1) / (size_t) nt;
                std::vector<std::thread> pool;
                pool.reserve((size_t) nt);
                for (int t = 0; t < nt; ++t) {
                    const size_t r0 = (size_t) t * rows_per;
                    if (r0 >= n_rows) {
                        break;
                    }
                    const size_t r1 = std::min(n_rows, r0 + rows_per);
                    pool.emplace_back([&result, &one, simd, width, r0, r1] {
                        if (simd) {
                            pipe_simd_accumulate_f32(result.data() + r0 * width,
                                                     one.data() + r0 * width,
                                                     (r1 - r0) * width);
                        } else {
                            for (size_t i = r0 * width; i < r1 * width; ++i) {
                                result[i] += one[i];
                            }
                        }
                    });
                }
                for (std::thread & th : pool) {
                    th.join();
                }
                return;
            }
            if (simd) {
                pipe_simd_accumulate_f32(result.data(), one.data(), result.size());
            } else {
                for (size_t i = 0; i < result.size(); ++i) {
                    result[i] += one[i];
                }
            }
            return;
        }
        const size_t width = (size_t) n_embd;
        for (size_t r = 0; r < request.token_ids.size(); ++r) {
            const size_t dst = (size_t) request.token_ids[r] * width;
            const size_t src = r * width;
            GGML_ASSERT(dst + width <= result.size());
            if (simd) {
                pipe_simd_accumulate_f32(result.data() + dst, one.data() + src, width);
            } else {
                for (size_t d = 0; d < width; ++d) {
                    result[dst + d] += one[src + d];
                }
            }
        }
    }

    // Poll ALL outstanding requests' sockets and receive each partial the
    // moment it arrives, returning partials[i] indexed by REQUEST i (fixed
    // order), not arrival order. Shared by harvest_partials (this layer's
    // immediate requests) and collect_pending_deferred (the previous layer's
    // deferred requests) -- both need the identical arrival-order-receive,
    // fixed-order-reduce shape; see the WHY / WHY SUM IN FIXED ORDER notes on
    // harvest_partials below, which apply here unchanged.
    std::vector<std::vector<float>> poll_harvest_receive(std::vector<planned_request> & requests,
                                                          uint64_t                       seq_id,
                                                          int32_t                        layer,
                                                          uint32_t                       n_tokens,
                                                          dispatch_clock::time_point *   last_response,
                                                          dispatch_state &               state) {
        const size_t n = requests.size();
        std::vector<std::vector<float>> partials(n);
        if (n == 0) {
            return partials;
        }
        std::vector<char>               done(n, 0);
        size_t                          remaining = n;

        while (remaining > 0) {
            // WP_DISPATCH_RECV_AHEAD: a request whose chunks a reader owns is folded from its job, never polled.
            // Its bytes may already be drained, so a poll on its socket would wait for data that will not come.
            for (size_t i = 0; i < n; ++i) {
                if (done[i] || !requests[i].recv_ahead_job_) {
                    continue;
                }
                receive_partial(partials[i], 0, requests[i], seq_id, layer, n_tokens, last_response, state);
                done[i] = 1;
                --remaining;
            }
            if (remaining == 0) {
                break;
            }
            // Poll set = the FIRST outstanding request per socket. Two requests
            // sharing a worker must stay in FIFO order on that socket, and
            // await_response's seq_id check would throw if they were reordered.
            std::vector<struct pollfd> pfds;
            std::vector<size_t>        idx;
            std::set<int>              seen;
            for (size_t i = 0; i < n; ++i) {
                if (done[i]) {
                    continue;
                }
                worker & w = workers[requests[i].worker_index];
                if (!w.socket) {
                    pfds.clear();
                    idx.clear();
                    break;
                }
                const int fd = w.socket->poll_fd();
                if (fd < 0) {
                    pfds.clear();
                    idx.clear();
                    break;
                }
                if (!seen.insert(fd).second) {
                    continue;
                }
                struct pollfd p;
                p.fd      = fd;
                p.events  = POLLIN;
                p.revents = 0;
                pfds.push_back(p);
                idx.push_back(i);
            }
            if (pfds.empty()) {
                // No pollable descriptor: fall back to the original fixed-order
                // await so this can never be worse than what it replaced.
                for (size_t i = 0; i < n; ++i) {
                    if (done[i]) {
                        continue;
                    }
                    receive_partial(partials[i], 0, requests[i], seq_id,
                                    layer, n_tokens, last_response, state);
                    done[i] = 1;
                    --remaining;
                }
                break;
            }
            const int r = ::poll(pfds.data(), (nfds_t) pfds.size(), -1);
            if (r < 0) {
                if (errno == EINTR) {
                    continue;
                }
                throw std::runtime_error(std::string("expert dispatcher poll failed: ") +
                                         std::strerror(errno));
            }
            for (size_t k = 0; k < pfds.size(); ++k) {
                if (pfds[k].revents == 0) {
                    continue;
                }
                const size_t i = idx[k];
                receive_partial(partials[i], 0, requests[i], seq_id,
                                layer, n_tokens, last_response, state);
                done[i] = 1;
                --remaining;
            }
        }

        return partials;
    }

    // Harvest a layer's partials AS THEY ARRIVE rather than in fixed worker
    // order, then sum them in fixed order.
    //
    // WHY. Measured 2026-08-02: 149.19 of the 155.8 ms/token dispatch wall is
    // spent genuinely blocked, but the spine awaited worker 0, then 1, then 2,
    // so a worker that had already answered sat unread until its turn came. The
    // per-request log showed worker 1 blocking 9.6 us -- its response had been
    // sitting in the socket the whole time. Per layer that cost ~1.6 ms beyond
    // the slowest worker's own service, ~69 ms/token.
    //
    // WHY SUM IN FIXED ORDER. Floating-point addition is not associative, so
    // summing in arrival order would make the result depend on network timing.
    // Buffering costs 3 x n_embd floats and removes a source of run-to-run
    // variance rather than adding one. (Worker ASSIGNMENT is already timing-
    // dependent -- ~35% of requests differ between identical runs -- but that is
    // no reason to add a second such source here.)
    void harvest_partials(std::vector<float> &             result,
                          std::vector<planned_request> &   requests,
                          uint64_t                         seq_id,
                          int32_t                          layer,
                          uint32_t                         n_tokens,
                          dispatch_clock::time_point *     last_response,
                          dispatch_state &                 state) {
        const size_t n = requests.size();
        if (n == 0) {
            return;
        }
        std::vector<std::vector<float>> partials =
                poll_harvest_receive(requests, seq_id, layer, n_tokens, last_response, state);

        // Fixed request order, not arrival order -- see the note above on why the
        // sum must not depend on network timing. scatter_add keeps that property:
        // a row touched by several workers is still summed in request order.
        for (size_t i = 0; i < n; ++i) {
            const auto unpack_t0 = req_log_ != nullptr ? dispatch_clock::now()
                                                       : dispatch_clock::time_point();
            const dispatch_clock::time_point fold_started =
                layer_trace_enabled() ? dispatch_clock::now() : dispatch_clock::time_point{};
            scatter_add(result, partials[i], requests[i]);
            if (layer_trace_enabled()) {
                add_layer_trace(layer, &layer_trace_stats::fold_ns,
                                elapsed_ns(fold_started, dispatch_clock::now()));
            }
            if (req_log_ != nullptr && !requests[i].stream_wire) {
                requests[i].unpack_ns = elapsed_ns(unpack_t0, dispatch_clock::now());
                write_request_log(requests[i], layer, n_tokens, state);
            }
            // WP_RECV_AHEAD_NO_ZERO: same "provably done being read" point as
            // accumulate_partial()'s release above -- covers WP_DISPATCH_HARVEST/
            // WP_UNPACK_OVERLAP combined with WP_DISPATCH_RECV_AHEAD, where a
            // recv-ahead request's job.out can arrive here via poll_harvest_receive
            // -> receive_partial -> fold_recv_ahead_result instead of
            // accumulate_partial.
            if (recv_ahead_no_zero_enabled()) {
                release_recv_ahead_buffer(std::move(partials[i]));
            }
        }
    }

    // Collect previously-issued deferred partials and sum them. Caller must
    // already have issued the current layer's requests so N-1 deferred overlaps
    // N's in-flight reads. Marks late if the fold point was already closed.
    std::vector<float> collect_pending_deferred(bool mark_fold_open, dispatch_state & state) {
        if (pending_def.requests.empty()) {
            return {};
        }
        if (mark_fold_open) {
            pending_def.fold_opened = true;
        }
        const size_t           n_values = (size_t) pending_def.n_tokens * (size_t) n_embd;
        std::vector<float>     fold(n_values, 0.0f);
        const int32_t          layer  = pending_def.layer;
        const uint64_t         seq_id = pending_def.seq_id;
        const uint32_t         n_tok  = pending_def.n_tokens;
        std::vector<planned_request> requests = std::move(pending_def.requests);
        pending_def.requests.clear();

        // WP_DISPATCH_HARVEST=1 or WP_UNPACK_OVERLAP=1: the deferred fold has
        // the identical serial-await shape harvest_partials fixes for
        // immediate requests -- N-1's deferred requests were also issued to
        // every slice worker, then awaited worker-by-worker here. Route
        // through the same poll-and-reduce-in-fixed-order helper so both
        // await paths agree under either flag; default (both off) keeps this
        // loop's prior behaviour untouched.
        if (harvest_enabled() || unpack_overlap) {
            std::vector<std::vector<float>> partials =
                poll_harvest_receive(requests, seq_id, layer, n_tok, nullptr, state);
            for (size_t i = 0; i < requests.size(); ++i) {
                planned_request & request = requests[i];
                // If the successor layer already returned without this partial, it is late.
                if (pending_def.fold_closed) {
                    ++deferral.n_deferred_late;
                }
                scatter_add(fold, partials[i], request);
                update_speed_estimate(request);
                update_residency(request.worker_index, layer, request.assignments);
                if (recv_ahead_no_zero_enabled()) {
                    release_recv_ahead_buffer(std::move(partials[i]));
                }
            }
        } else {
            for (planned_request & request : requests) {
                // If the successor layer already returned without this partial, it is late.
                if (pending_def.fold_closed) {
                    ++deferral.n_deferred_late;
                }
                accumulate_partial(fold, request, seq_id, layer, n_tok, nullptr, state);
                update_speed_estimate(request);
                update_residency(request.worker_index, layer, request.assignments);
            }
        }
        pending_def = {};
        return fold;
    }

    // WP_ISSUE_OFFLOAD gate (see graph_dispatcher). True when begin_dispatch and
    // finish_dispatch may interleave on two threads: no deferral (pending_def
    // stays empty), no dedup (the only finish-side socket write), and every
    // in-process worker reports thread_safe_submit(). The shipped InProcessEngine
    // (tools/wp-expert-worker/wp-expert-worker.cpp, class InProcessEngine) keeps
    // the default false: its dispatch() runs worker_->dispatch() inline when
    // lanes_in_use_ == 0, after dropping mutex_, so a try_submit() from the other
    // thread can start an engine job on the same worker.
    bool offload_safe() const {
        if (dedup_activations || defer_k_value > 0) {
            return false;
        }
        for (const worker & w : workers) {
            if (w.inproc != nullptr && !w.inproc->thread_safe_submit()) {
                return false;
            }
        }
        return true;
    }

    static constexpr size_t k_max_open_dispatches = 4;   // one per row-group lane (WP_SPINE_ROW_GROUPS up to 4)

    // Guards dispatch_slots_ occupancy (allocate / look up / release) and
    // next_dispatch_handle_ only -- NOT the blocking wait in finish_dispatch()
    // (await_response() and friends), which runs after a handle's requests
    // are already on the wire. The lock is held only for slot metadata; the
    // split exists so a second handle can begin (mutate the map)
    // while the first handle's finish is parked in a blocking recv, instead
    // of one mutex forcing that recv to also block out a concurrent begin.
    std::mutex                                        dispatch_map_mutex_;
    std::array<dispatch_state, k_max_open_dispatches> dispatch_slots_{};
    dispatch_handle                                   next_dispatch_handle_ = 1;

    // Peek at slot availability WITHOUT claiming one. Throws the same
    // "already open" error when every slot is taken. Called at the very top
    // of begin_dispatch,
    // mirroring the old check's position before any of begin_dispatch's own
    // validation (route lookup, activation shape, assignment sanity) or its
    // try block: this must not mutate dispatch_slots_, because those
    // validation throws are OUTSIDE the try/catch(poison) below and must
    // leave the dispatcher exactly as reusable as they always did -- if this
    // peek instead claimed a slot up front, one of those unrelated throws
    // would leak a permanently "open" slot that nothing ever releases.
    void check_dispatch_capacity() {
        std::lock_guard<std::mutex> lock(dispatch_map_mutex_);
        for (const dispatch_state & slot : dispatch_slots_) {
            if (slot.handle == k_invalid_handle) {
                return;
            }
        }
        throw std::runtime_error("expert dispatcher begin_dispatch called while a dispatch is already open");
    }

    // Actually claim a free slot. Called only once begin_dispatch's own
    // validation and planning have fully succeeded, at the same point the
    // old singleton was set open (right before returning) -- so a handle
    // only exists once a dispatch is truly in flight, exactly as `open_disp
    // .open` only ever became true there. Unreachable in practice (capacity
    // was already confirmed by check_dispatch_capacity(), and calls on one
    // dispatcher are serialized), but throws rather than asserts so a future
    // concurrent caller fails loudly instead of corrupting a slot.
    dispatch_handle acquire_dispatch_slot() {
        std::lock_guard<std::mutex> lock(dispatch_map_mutex_);
        for (dispatch_state & slot : dispatch_slots_) {
            if (slot.handle == k_invalid_handle) {
                slot.handle = next_dispatch_handle_++;
                return slot.handle;
            }
        }
        throw std::runtime_error("expert dispatcher begin_dispatch called while a dispatch is already open");
    }

    // dispatch_slots_ is fixed-size and tiny (k_max_open_dispatches stays a
    // handful even at stage 4), so a linear scan is simpler than a real map
    // and just as cheap at this size.
    dispatch_state * find_dispatch_slot(dispatch_handle handle) {
        std::lock_guard<std::mutex> lock(dispatch_map_mutex_);
        for (dispatch_state & slot : dispatch_slots_) {
            if (slot.handle == handle) {
                return &slot;
            }
        }
        return nullptr;
    }

    dispatch_stats stats_for(dispatch_handle handle) {
        std::lock_guard<std::mutex> lock(dispatch_map_mutex_);
        for (const dispatch_state & slot : dispatch_slots_) {
            if (slot.handle == handle) {
                return slot.stats;
            }
        }
        return {};
    }

    void release_dispatch_slot(dispatch_handle handle) {
        std::lock_guard<std::mutex> lock(dispatch_map_mutex_);
        for (dispatch_state & slot : dispatch_slots_) {
            if (slot.handle == handle) {
                slot = dispatch_state{};
                return;
            }
        }
    }

    // Legacy no-arg finish_dispatch()/has_open_dispatch() need to know WHICH
    // handle is open without being told. The graph uses explicit handles when
    // two dispatches are live.
    dispatch_handle only_open_handle() {
        std::lock_guard<std::mutex> lock(dispatch_map_mutex_);
        for (const dispatch_state & slot : dispatch_slots_) {
            if (slot.handle != k_invalid_handle) {
                return slot.handle;
            }
        }
        return k_invalid_handle;
    }

    bool has_open_dispatch_slot() {
        return only_open_handle() != k_invalid_handle;
    }

    size_t open_dispatch_slots() {
        std::lock_guard<std::mutex> lock(dispatch_map_mutex_);
        size_t result = 0;
        for (const dispatch_state & slot : dispatch_slots_) {
            result += slot.handle != k_invalid_handle;
        }
        return result;
    }

    // Demultiplex a received frame's seq_id to the handle it belongs to. The
    // dedup-retry path (see receive_partial's retry_seq) resends with the
    // same seq_id OR'd with the high bit, so mask that off before matching a
    // slot's registered seq_id -- otherwise a retried response would demux to
    // "unknown" even though it answers the same handle's request. Returns
    // k_invalid_handle when no open slot claims it. The strict sequence check
    // in await_response remains the final ordering check for each handle.
    dispatch_handle demux_seq_id(uint64_t received_seq_id) {
        const uint64_t masked = received_seq_id & ~(uint64_t(1) << 63);
        std::lock_guard<std::mutex> lock(dispatch_map_mutex_);
        for (const dispatch_state & slot : dispatch_slots_) {
            if (slot.handle != k_invalid_handle && slot.seq_id == masked) {
                return slot.handle;
            }
        }
        return k_invalid_handle;
    }

    // Wire dtypes whose packed rows the GPU pack op (GGML_OP_ML8_WIRE_PACK) and the CPU encoder produce identically:
    // ml8_4 blocks and bf16 values (ggml_bf16_wire_pack). f32 and q8_0 keep the host pack.
    bool prepacked_wire_dtype_ok() const {
        const int32_t dt = pipe_expert_wire_dtype();
        return dt == PIPE_HIDDEN_ML8_4 || dt == PIPE_HIDDEN_BF16;
    }

    // Everything accepts_prepacked_activations() checks besides the wire dtype.
    bool prepacked_topology_ok(int32_t n_embd_in) const {
        const bool ok = n_embd_in > 0 && n_embd_in == n_embd && (n_embd_in % 32) == 0 && !dedup_activations && !poisoned &&
               std::none_of(workers.begin(), workers.end(), [](const worker & w) {
                   return w.inproc || w.shm != nullptr;
               });
        static const bool why_on = [] { const char * e = std::getenv("WP_PUBLISH_WHY"); return e && e[0] == '1'; }();
        static std::atomic<int> why_n{ 0 };
        if (why_on && !ok && why_n.fetch_add(1) < 4) {
            int n_inproc = 0, n_shm = 0;
            for (const worker & w : workers) { n_inproc += w.inproc ? 1 : 0; n_shm += w.shm != nullptr ? 1 : 0; }
            std::fprintf(stderr, "WP_PUBLISH_WHY topology n_embd_in=%d n_embd=%d dedup=%d poisoned=%d workers=%zu inproc=%d shm=%d\n",
                         (int) n_embd_in, (int) n_embd, (int) dedup_activations, (int) poisoned, workers.size(), n_inproc, n_shm);
        }
        return ok;
    }

    bool accepts_prepacked_activations(int32_t n_embd_in) const {
        return prepacked_wire_dtype_ok() && prepacked_topology_ok(n_embd_in);
    }

    dispatch_handle begin_dispatch(int32_t                          layer,
                        uint64_t                                    seq_id,
                        uint32_t                                    n_tokens,
                        const std::vector<float> &                  activations,
                        const std::vector<pipe_expert_assignment> & assignments,
                        float                                       swiglu_clamp,
                        uint32_t                                    chunk_index,
                        const std::vector<pipe_expert_assignment> * layer_assignments,
                        uint32_t                                    layer_n_tokens,
                        const char *                                caller_tag,
                        int32_t                                     devplane_slot_index = -1,
                        int64_t                                     devplane_row0 = 0,
                        const uint8_t *                             prepacked_activations = nullptr) {
        wp_issue_trace::note_workers((uint32_t) workers.size());
        if (dispatch_chunks_trace_enabled()) {
            LLAMA_LOG_WARN("expert dispatch chunks trace: begin_dispatch caller=%s layer=%d chunk=%u open_slots=%zu\n",
                           caller_tag != nullptr ? caller_tag : "unknown", layer, chunk_index, open_dispatch_slots());
        }
        if (!has_open_dispatch_slot()) {
            reset_layer_trace(layer);
        }
        if (poisoned) {
            throw std::runtime_error("expert dispatcher cannot be reused after a worker or protocol failure");
        }
        check_dispatch_capacity();
        if (chunk_index >= (uint32_t) dispatch_chunks_) {
            throw std::invalid_argument("expert dispatcher has an invalid chunk index");
        }
        const auto route_it = routes.find(layer);
        if (route_it == routes.end()) {
            throw std::invalid_argument("expert dispatcher has no workers for layer " + std::to_string(layer));
        }
        const uint64_t activation_count = (uint64_t) n_tokens * (uint64_t) n_embd;
        if (prepacked_activations != nullptr) {
            // WP_ISSUE_GPU_PACK: the f32 vector is not used on this path; dedup needs f32 rows and is refused.
            if (!activations.empty() || dedup_activations || n_tokens == 0) {
                throw std::invalid_argument("expert dispatcher prepacked activations need an empty f32 input and no dedup");
            }
        } else if (n_tokens == 0 || activation_count != activations.size()) {
            throw std::invalid_argument("expert dispatcher activation shape does not match n_tokens and n_embd");
        }
        if (assignments.empty()) {
            throw std::invalid_argument("expert dispatcher requires at least one activated expert");
        }

        const bool hash_trace = dispatch_hash_trace_enabled();
        const uint64_t hash_seq = hash_trace
            ? g_dispatch_hash_seq.fetch_add(1, std::memory_order_relaxed) : 0;
        const uint64_t hash_pre = hash_trace && prepacked_activations == nullptr
            ? dispatch_hash_fnv1a(activations.data(), activations.size() * sizeof(float)) : 0;

        {
            // Same validation as the former std::set<int32_t> (one node allocation per expert): a reused bitmap.
            thread_local std::vector<uint8_t> seen_experts;
            const int32_t n_exp_layer = layer_expert_count(layer);
            seen_experts.assign((size_t) std::max<int32_t>(n_exp_layer, 0), 0);
            for (const pipe_expert_assignment & assignment : assignments) {
                if (assignment.expert_id < 0 || assignment.expert_id >= n_exp_layer ||
                    seen_experts[(size_t) assignment.expert_id] != 0 || assignment.weights.size() != n_tokens) {
                    throw std::invalid_argument("expert dispatcher has an invalid or repeated expert assignment");
                }
                seen_experts[(size_t) assignment.expert_id] = 1;
            }
        }
        // WP_LOCAL_EXPERT_OWNER: the graph drops local experts before this call; a local expert here is a caller bug.
        if (const std::vector<uint8_t> * local_mask = local_mask_of(layer); local_mask != nullptr) {
            for (const pipe_expert_assignment & assignment : assignments) {
                if ((*local_mask)[(size_t) assignment.expert_id] != 0) {
                    throw std::invalid_argument("expert dispatcher received a local-owned expert");
                }
            }
        }
        if (chunk_index == 0) {
            const std::vector<pipe_expert_assignment> & routed =
                layer_assignments != nullptr ? *layer_assignments : assignments;
            const uint32_t routed_tokens = layer_n_tokens != 0 ? layer_n_tokens : n_tokens;
            const uint64_t it_loc = wp_issue_trace::mark();
            add_temporal_locality(layer, routed_tokens, routed);
            dump_routing(layer, routed_tokens, routed);
            wp_issue_trace::add(wp_issue_trace::PH_BD_LOCALITY_DUMP, it_loc);
        }

        try {
            const dispatch_handle handle = acquire_dispatch_slot();
            dispatch_state & state = *find_dispatch_slot(handle);
            state.layer              = layer;
            state.chunk_index        = chunk_index;
            state.n_tokens           = n_tokens;
            state.seq_id             = seq_id;
            state.activation_count   = activation_count;
            state.dispatch_hash_seq_ = hash_seq;
            state.hash_pre           = hash_pre;
            state.req_dispatch_start_ = req_log_ != nullptr ? dispatch_clock::now()
                                                             : dispatch_clock::time_point{};
            // Decide whether this layer may leave experts deferred.
            // The last main-graph MoE layer has no successor to fold into -- do
            // not defer it. Prefer the host-provided last_no_defer_layer
            // (hparams.n_layer()-1) over the worker HELLO max: workers also
            // advertise auxiliary stages (e.g. an MTP layer) that the main graph never
            // dispatches, which previously left every token's last main MoE
            // layer deferred and drained as n_deferred_late at end_decode.
            const int32_t no_defer_layer =
                last_no_defer_layer >= 0 ? last_no_defer_layer : last_routed_layer;
            // Decode/spec-verify only, gated on WIDTH (n_tokens <=
            // defer_max_width_, default 32 via WP_DEFER_MAX_WIDTH) rather than
            // n_tokens == 1. Prefill dispatches the full ubatch (2048 tokens);
            // decode is a spec-decode VERIFY BATCH of 1 + up to 7 draft tokens
            // -- never a single token -- so n_tokens == 1 was never true here
            // and previously left WP_DEFER_K permanently inert. See
            // defer_max_width_enabled() above for the width-vs-exact-one
            // rationale; a batch wider than one token is not thereby a
            // prompt, and this conflation has now been found three times in
            // this codebase. Prefill shrinks the last layer via
            // get_rows(out_ids) so a deferred partial from layer L with the
            // full prefill width cannot fold into layer L+1's MoE output --
            // that was a silent drop + n_deferred_late path. Spec allows
            // disabling prefill rather than half-working it; the width gate
            // is what keeps prefill (2048 tokens) out of deferral, same as
            // n_tokens == 1 did, without also excluding every decode step.
            const bool may_defer =
                defer_k_value > 0 &&
                layer != no_defer_layer &&
                n_tokens <= defer_max_width_;

            std::vector<pipe_expert_assignment> immediate;
            std::vector<pipe_expert_assignment> deferred;
            size_t                              n_def = 0;
            const uint64_t it_split = wp_issue_trace::mark();
            if (may_defer) {
                split_immediate_deferred(assignments, n_tokens, defer_k_value, immediate, deferred, n_def);
            }
            // No defer: plan straight from `assignments` (it was deep-copied per call: one heap vector per expert).
            const std::vector<pipe_expert_assignment> & immediate_ref = may_defer ? immediate : assignments;
            wp_issue_trace::add(wp_issue_trace::PH_BD_SPLIT_DEFER, it_split);
            deferral.n_deferred += n_def;

            const dispatch_clock::time_point issue_start =
                collect_stats ? dispatch_clock::now() : dispatch_clock::time_point{};

            // Shared assigned_counts so residency balancing sees both sets.
            // Note: plan runs BEFORE collect_pending_deferred, so choose_worker
            // does not yet see residency updates from the previous layer's
            // deferred drain. Residency affinity is a heuristic, not a
            // correctness property; this only shifts when deferred experts
            // refresh the LRU relative to the prior order.
            std::vector<size_t> assigned_counts(workers.size(), 0);
            const dispatch_clock::time_point plan_started =
                layer_trace_enabled() ? dispatch_clock::now() : dispatch_clock::time_point{};
            const uint64_t it_pi = wp_issue_trace::mark();
            std::vector<planned_request> imm_requests =
                plan_requests(layer, n_tokens, activations, immediate_ref, route_it->second, assigned_counts,
                              swiglu_clamp, seq_id, devplane_slot_index, devplane_row0, prepacked_activations);
            wp_issue_trace::add(wp_issue_trace::PH_BD_PLAN_IMM, it_pi);
            if (layer_trace_enabled()) {
                add_layer_trace(layer, &layer_trace_stats::plan_ns, elapsed_ns(plan_started, dispatch_clock::now()));
            }
            const uint64_t it_pd = wp_issue_trace::mark();
            std::vector<planned_request> def_requests =
                deferred.empty()
                    ? std::vector<planned_request>{}
                    : plan_requests(layer, n_tokens, activations, deferred, route_it->second, assigned_counts,
                                    swiglu_clamp, seq_id, devplane_slot_index, devplane_row0, prepacked_activations);

            wp_issue_trace::add(wp_issue_trace::PH_BD_PLAN_DEF, it_pd);
            state.stats              = {};
            state.stats.workers_used = imm_requests.size() + def_requests.size();
            for (const planned_request & request : imm_requests) {
                state.stats.workers.push_back({
                    workers[request.worker_index].info.endpoint,
                    request.assignments.size(),
                    0,
                    1,
                    request.assignments.size(),
                });
            }

            // Occupancy ordering (fetch-against-fetch):
            //   1. issue layer N immediate AND deferred   <- first
            //   2. await layer N-1 deferred               <- overlaps with (1)
            //   3. await layer N immediate
            //   4. fold N-1 deferred into result, return
            // Issuing N before collecting N-1 is the whole occupancy win: N-1's
            // deferred reads stay in flight while N's reads are also in flight.
            // Collecting first would serialise them (wait N-1 def, then issue N)
            // and leave nvme_util_pct unchanged.
            //
            // Per-worker send order within a layer: all immediate requests, then
            // all deferred. Both batches share this layer's seq_id; TCP FIFO per
            // socket plus await_response's seq_id check disambiguate. Do not
            // invent a separate seq_id band -- a mismatch throws loudly.
            // WP_DISPATCH_DEDUP_ACTIVATIONS: only the immediate set. Deferred
            // requests (WP_DEFER_K > 0) are a decode/spec-verify mechanism
            // (width-gated to n_tokens <= WP_DEFER_MAX_WIDTH, default 32) and
            // dedup is gated to n_tokens > WP_DISPATCH_DEDUP_MIN_TOKENS
            // (default 32) -- the two windows do not overlap in practice, and
            // folding dedup into the deferred-fold's own cross-layer bookkeeping
            // is not a safe thing to do without its own dedicated design.
            const uint64_t it_dd = wp_issue_trace::mark();
            dedup_publish_and_ref(imm_requests, seq_id, layer, n_tokens, activations, state);
            wp_issue_trace::add(wp_issue_trace::PH_BD_DEDUP, it_dd);
            const uint64_t it_ii = wp_issue_trace::mark();
            issue_requests(imm_requests, seq_id, state);
            wp_issue_trace::add(wp_issue_trace::PH_BD_ISSUE_IMM, it_ii);
            // WP_DISPATCH_RECV_AHEAD: hand this layer's stream_wire immediate
            // requests to their workers' reader threads NOW, right after the
            // bytes went out, so draining/decoding overlaps everything this
            // function still has to do (issuing deferred requests below,
            // collecting the previous layer's deferred fold, and whatever the
            // caller does before it next calls finish_dispatch). Deliberately
            // AFTER issue_requests(imm_requests, ...) (so the requests are
            // actually on the wire) and BEFORE def_requests is issued (so a
            // deferred request sharing a worker's socket cannot be posted to
            // that worker's reader thread by mistake -- start_recv_ahead()
            // only ever sees imm_requests).
            const uint64_t it_ra = wp_issue_trace::mark();
            start_recv_ahead(imm_requests, state, seq_id);
            wp_issue_trace::add(wp_issue_trace::PH_BD_RECV_AHEAD, it_ra);
            const uint64_t it_id = wp_issue_trace::mark();
            if (!def_requests.empty()) {
                issue_requests(def_requests, seq_id, state);
            }
            wp_issue_trace::add(wp_issue_trace::PH_BD_ISSUE_DEF, it_id);
            if (collect_stats) {
                state.stats.ns_issue = elapsed_ns(issue_start, dispatch_clock::now());
            }

            // Drain previous layer's deferred partials now that layer N is in
            // flight. Safe with existing wire format: on any worker socket that
            // carries both, N-1 deferred frames were SENT before N's frames, so
            // they ARRIVE first (TCP FIFO). await_response validates seq_id and
            // throws on mismatch -- do not weaken that check.
            const uint64_t it_cd = wp_issue_trace::mark();
            std::vector<float> folded_prev = collect_pending_deferred(/*mark_fold_open=*/true, state);
            wp_issue_trace::add(wp_issue_trace::PH_BD_COLLECT_DEFER, it_cd);

            state.hash_reqs       = imm_requests.size() + def_requests.size();
            state.imm_requests    = std::move(imm_requests);
            state.def_requests    = std::move(def_requests);
            state.folded_prev     = std::move(folded_prev);
            state.assigned_counts = std::move(assigned_counts);
            state.wait_start      = collect_stats ? dispatch_clock::now()
                                                   : dispatch_clock::time_point{};
            {
                std::lock_guard<std::mutex> lock(stats_mu_);
                last_stats = state.stats;
            }
            return handle;
        } catch (...) {
            poison();
            throw;
        }
    }

    std::vector<float> finish_dispatch() {
        const dispatch_handle handle = only_open_handle();
        if (handle == k_invalid_handle) {
            throw std::runtime_error("expert dispatcher finish_dispatch called with no open dispatch");
        }
        return finish_dispatch(handle, nullptr);
    }

    std::vector<float> finish_dispatch(dispatch_handle handle) {
        return finish_dispatch(handle, nullptr);
    }

    std::vector<float> finish_dispatch(dispatch_handle handle, dispatch_stats * completed_stats) {
        if (poisoned) {
            throw std::runtime_error("expert dispatcher cannot be reused after a worker or protocol failure");
        }
        if (handle == k_invalid_handle) {
            throw std::runtime_error("expert dispatcher finish_dispatch called with no open dispatch");
        }
        dispatch_state * state_ptr       = find_dispatch_slot(handle);
        if (state_ptr == nullptr) {
            throw std::runtime_error("expert dispatcher finish_dispatch called with an invalid handle");
        }
        dispatch_state & slot            = *state_ptr;
        const int32_t  layer            = slot.layer;
        const uint32_t n_tokens         = slot.n_tokens;
        const uint64_t seq_id           = slot.seq_id;
        const uint64_t activation_count = slot.activation_count;
        const uint64_t hash_pre         = slot.hash_pre;
        const size_t   hash_reqs        = slot.hash_reqs;
        std::vector<planned_request> imm_requests    = std::move(slot.imm_requests);
        std::vector<planned_request> def_requests    = std::move(slot.def_requests);
        std::vector<float>           folded_prev     = std::move(slot.folded_prev);
        std::vector<size_t>          assigned_counts = std::move(slot.assigned_counts);
        const dispatch_clock::time_point wait_start  = slot.wait_start;
        // The slot must stay registered through the awaits below: demux_seq_id
        // resolves an incoming response to its owning handle by looking the
        // seq_id up in dispatch_slots_, so releasing before the response has
        // been consumed orphans the seq_id and every await throws "returned
        // sequence N while awaiting N" (gates49, 2026-08-31). Release happens
        // just before the successful return; the failure path is covered by
        // poison() clearing all slots. Stage 4's requirement that a second
        // begin_dispatch not wait on this finish is met by capacity, not by
        // early release.

        try {
            std::vector<float> result((size_t) activation_count, 0.0f);
            // Fold previous deferred into this layer's output (residual path).
            // Partials carry (layer, token) via pending_def.layer + layout; the
            // vectors must agree on n_tokens * n_embd. A mismatch means the
            // fold crossed a token-count boundary (e.g. last-layer get_rows
            // shrink for out_ids during prefill). Never silent-drop: count late
            // and leave a clear trail. Callers that need late==0 must not defer
            // across that boundary (correct last_no_defer_layer + decode n_tokens).
            if (!folded_prev.empty()) {
                if (folded_prev.size() != result.size()) {
                    ++deferral.n_deferred_late;
                    // Consume is already done (partials were awaited in
                    // collect_pending_deferred); we refuse to add a mis-shaped
                    // block into the residual. This is an explicit accounting
                    // path, not a second silent approximation.
                } else {
                    for (size_t i = 0; i < result.size(); ++i) {
                        result[i] += folded_prev[i];
                    }
                }
            }

            dispatch_clock::time_point last_response;
            // See harvest_enabled() for WP_DISPATCH_HARVEST's meaning and the
            // measured default-OFF rationale, and unpack_overlap_enabled()
            // for WP_UNPACK_OVERLAP -- a second, independent opt-in into the
            // SAME poll-and-fixed-order-fold mechanism (poll_harvest_receive/
            // harvest_partials), aimed at overlapping per-worker wire-decode
            // cost with a slower peer's network wait rather than at reducing
            // wait time itself. Either flag takes this branch; both the
            // immediate-request harvest here and the deferred-fold harvest in
            // collect_pending_deferred read the SAME `unpack_overlap` latch
            // (member field, latched once at construction) so a dispatch can
            // never disagree with itself about which await shape is in
            // effect for a given run.
            const bool harvest = harvest_enabled() || unpack_overlap;
            if (harvest) {
                harvest_partials(result, imm_requests, seq_id, layer, n_tokens, &last_response, slot);
                for (size_t request_index = 0; request_index < imm_requests.size(); ++request_index) {
                    planned_request & request = imm_requests[request_index];
                    if (collect_stats) {
                        slot.stats.workers[request_index].ns_wait =
                            elapsed_ns(request.issued_at, last_response);
                    }
                    update_residency(request.worker_index, layer, request.assignments);
                }
            } else {
            for (size_t request_index = 0; request_index < imm_requests.size(); ++request_index) {
                planned_request & request = imm_requests[request_index];
                const dispatch_clock::time_point before = collect_stats ? dispatch_clock::now() : dispatch_clock::time_point{};
                accumulate_partial(result, request, seq_id, layer, n_tokens, &last_response, slot);
                if (collect_stats) {
                    slot.stats.workers[request_index].ns_wait = elapsed_ns(request.issued_at, last_response);
                    (void) before;
                }
                update_residency(request.worker_index, layer, request.assignments);
            }
            }
            if (collect_stats && !imm_requests.empty()) {
                slot.stats.ns_wait = elapsed_ns(wait_start, last_response);
            }
            update_speed_estimates(imm_requests);
            log_speed_state(assigned_counts);

            // Stash deferred requests -- do NOT wait. They stay in flight until
            // the next layer issues and then collects them (fetch-against-fetch).
            if (!def_requests.empty()) {
                // After the collect above, pending must be empty. Anything still
                // here is a bug -- force-collect and mark late before overwriting.
                if (!pending_def.requests.empty()) {
                    pending_def.fold_closed = true;
                    (void) collect_pending_deferred(/*mark_fold_open=*/false, slot);
                }
                pending_def.layer       = layer;
                pending_def.seq_id      = seq_id;
                pending_def.n_tokens    = n_tokens;
                pending_def.requests    = std::move(def_requests);
                pending_def.fold_opened = false;
                pending_def.fold_closed = false;
            }

            if (dispatch_hash_trace_enabled()) {
                const uint64_t hash_post = dispatch_hash_fnv1a(
                    result.data(), result.size() * sizeof(float));
                std::fprintf(stderr,
                             "DISPHASH seq=%llu layer=%d n=%llu pre=%llu post=%llu reqs=%zu\n",
                             (unsigned long long) slot.dispatch_hash_seq_, layer,
                             (unsigned long long) activation_count,
                             (unsigned long long) hash_pre,
                             (unsigned long long) hash_post, hash_reqs);
            }
            if (completed_stats != nullptr) {
                *completed_stats = slot.stats;
            }
            {
                std::lock_guard<std::mutex> lock(stats_mu_);
                last_stats = slot.stats;
            }
            release_dispatch_slot(handle);
            return result;
        } catch (...) {
            poison();
            throw;
        }
    }

    void begin_window() noexcept {
        window_active     = true;
        window_sample_ok  = sample_nvme_io_ticks(window_io_ticks_begin);
        window_wall_begin = dispatch_clock::now();
        // Reset per-window gap; keep cumulative n_deferred / n_deferred_late.
        deferral.ns_gap        = 0;
        deferral.nvme_util_pct = -1.0;
        gap_at_zero            = (in_flight == 0);
        if (gap_at_zero) {
            gap_zero_since = window_wall_begin;
        }
    }

    void end_window() noexcept {
        if (!window_active) {
            return;
        }
        window_active = false;
        if (gap_at_zero) {
            deferral.ns_gap += elapsed_ns(gap_zero_since, dispatch_clock::now());
            gap_at_zero = false;
        }
        if (window_sample_ok) {
            uint64_t end_ticks = 0;
            if (sample_nvme_io_ticks(end_ticks)) {
                const double wall_ms =
                    std::chrono::duration<double, std::milli>(dispatch_clock::now() - window_wall_begin).count();
                if (wall_ms > 0.0) {
                    const double busy_ms = (double) (end_ticks - window_io_ticks_begin);
                    // Average util across devices is not well-defined when
                    // summing ticks; with one device (the usual case) this is
                    // exact. Cap at 100.
                    double pct = 100.0 * busy_ms / wall_ms;
                    if (pct < 0.0) {
                        pct = 0.0;
                    }
                    if (pct > 100.0) {
                        pct = 100.0;
                    }
                    deferral.nvme_util_pct = pct;
                }
            }
        }
    }

    std::vector<float> drain() {
        if (pending_def.requests.empty()) {
            return {};
        }
        // Anything still pending at drain has missed its fold point.
        pending_def.fold_closed = true;
        dispatch_state state;
        state.layer   = pending_def.layer;
        state.seq_id  = pending_def.seq_id;
        state.n_tokens = pending_def.n_tokens;
        return collect_pending_deferred(/*mark_fold_open=*/false, state);
    }
};

void set_inproc_backend_factory(inproc_backend_factory factory) {
    g_inproc_factory = factory;
}

dispatcher::dispatcher(const std::vector<endpoint> & endpoints, const std::map<int32_t, int32_t> & layer_n_expert,
                       int32_t last_layer, int32_t n_embd_hint, int32_t n_ff_exp_hint,
                       int32_t n_expert_hint, int32_t n_expert_used_hint) :
    pimpl(new impl(endpoints, layer_n_expert, last_layer, n_embd_hint, n_ff_exp_hint, n_expert_hint,
                   n_expert_used_hint)) {}

dispatcher::~dispatcher() = default;

dispatcher::dispatcher(dispatcher &&) noexcept = default;

dispatcher & dispatcher::operator=(dispatcher &&) noexcept = default;

std::vector<float> dispatcher::dispatch(int32_t                                     layer,
                                        uint64_t                                    seq_id,
                                        uint32_t                                    n_tokens,
                                        const std::vector<float> &                  activations,
                                        const std::vector<pipe_expert_assignment> & assignments,
                                        float                                       swiglu_clamp,
                                        uint32_t                                    chunk_index) {
    const dispatch_handle handle =
        pimpl->begin_dispatch(layer, seq_id, n_tokens, activations, assignments, swiglu_clamp, chunk_index,
                              nullptr, 0, "dispatcher::dispatch");
    return pimpl->finish_dispatch(handle);
}

dispatcher::dispatch_handle dispatcher::begin_dispatch(
        int32_t layer, uint64_t seq_id, uint32_t n_tokens,
        const std::vector<float> & activations,
        const std::vector<pipe_expert_assignment> & assignments,
        float swiglu_clamp, uint32_t chunk_index,
        const std::vector<pipe_expert_assignment> * layer_assignments, uint32_t layer_n_tokens,
        const char * caller_tag, int32_t devplane_slot_index, int64_t devplane_row0,
        const uint8_t * prepacked_activations) {
    return pimpl->begin_dispatch(layer, seq_id, n_tokens, activations, assignments, swiglu_clamp, chunk_index,
                                 layer_assignments, layer_n_tokens, caller_tag, devplane_slot_index, devplane_row0,
                                 prepacked_activations);
}

bool dispatcher::accepts_prepacked_activations(int32_t n_embd_in) const {
    return pimpl->accepts_prepacked_activations(n_embd_in);
}

bool dispatcher::prepacked_wire_dtype_ok() const {
    return pimpl->prepacked_wire_dtype_ok();
}

bool dispatcher::prepacked_topology_ok(int32_t n_embd_in) const {
    return pimpl->prepacked_topology_ok(n_embd_in);
}

std::vector<float> dispatcher::finish_dispatch() {
    return pimpl->finish_dispatch();
}

std::vector<float> dispatcher::finish_dispatch(dispatch_handle handle) {
    return pimpl->finish_dispatch(handle);
}

std::vector<float> dispatcher::finish_dispatch(dispatch_handle handle, dispatch_stats * stats) {
    return pimpl->finish_dispatch(handle, stats);
}

bool dispatcher::has_open_dispatch() const {
    return pimpl->has_open_dispatch_slot();
}

bool dispatcher::has_open_dispatch(dispatch_handle handle) const {
    return pimpl->find_dispatch_slot(handle) != nullptr;
}

int dispatcher::dispatch_chunks() const {
    return pimpl->dispatch_chunks_;
}

ggml_tensor * dispatcher::devplane_slot(int32_t slot) const {
    return pimpl->devplane_slot(slot);
}

uint32_t dispatcher::devplane_max_tokens() const {
    return pimpl->devplane_engaged_ ? pimpl->devplane_max_tokens_ : 0u;
}

dispatch_stats dispatcher::stats_for(dispatch_handle handle) const {
    return pimpl->stats_for(handle);
}

layer_trace_stats dispatcher::layer_trace(int32_t layer) const {
    return pimpl->layer_trace(layer);
}

size_t dispatcher::send_prefetch_hints(int32_t layer, const std::vector<int32_t> & experts,
                                       uint32_t provenance, uint32_t n_tokens) {
    return pimpl->send_prefetch_hints(layer, experts, provenance, n_tokens);
}

size_t dispatcher::send_score_summary(int32_t layer, const std::vector<uint8_t> & scores_by_expert) {
    return pimpl->send_score_summary(layer, scores_by_expert);
}

const prefetch_hint_stats & dispatcher::get_prefetch_hint_stats() const {
    return pimpl->hint_stats;
}

int32_t dispatcher::n_embd() const {
    return pimpl->n_embd;
}

int32_t dispatcher::n_ff_exp() const {
    return pimpl->n_ff_exp;
}

int32_t dispatcher::n_expert() const {
    return pimpl->n_expert;
}

bool dispatcher::local_experts_enabled() const {
    return !pimpl->local_expert_masks.empty();
}

const std::vector<uint8_t> & dispatcher::local_expert_mask(int32_t layer) const {
    static const std::vector<uint8_t> none;
    const std::vector<uint8_t> * mask = pimpl->local_mask_of(layer);
    return mask != nullptr ? *mask : none;
}

bool dispatcher::local_skip_wait_add() const {
    // WP_LOCAL_SKIP_WAIT_ADD: default on; only "0" opts out. Read once.
    static const bool enabled = [] {
        const char * e = std::getenv("WP_LOCAL_SKIP_WAIT_ADD");
        return !(e != nullptr && e[0] == '0' && e[1] == '\0');
    }();
    return enabled && pimpl->no_remote_endpoints;
}

int32_t dispatcher::n_expert_used() const {
    return pimpl->n_expert_used;
}

const std::string & dispatcher::model_identity() const {
    return pimpl->model_identity;
}

const std::vector<worker_info> & dispatcher::workers() const {
    return pimpl->public_workers;
}

pipe_doorbell_segment * dispatcher::doorbell_segment() const {
    return pimpl->doorbell_engaged ? pimpl->doorbell_seg.get() : nullptr;
}

float dispatcher::doorbell_swiglu_clamp() const {
    return pimpl->doorbell_clamp;
}

size_t dispatcher::in_flight_requests() const {
    std::lock_guard<std::mutex> lock(pimpl->stats_mu_);
    return pimpl->in_flight;
}

bool dispatcher::offload_safe() const {
    return pimpl->offload_safe();
}

const dispatch_stats & dispatcher::last_dispatch_stats() const {
    return pimpl->last_stats;
}

const deferral_stats & dispatcher::get_deferral_stats() const {
    return pimpl->deferral;
}

int dispatcher::defer_k() const {
    return pimpl->defer_k_value;
}

int32_t dispatcher::last_no_defer_layer() const {
    return pimpl->last_no_defer_layer >= 0 ? pimpl->last_no_defer_layer : pimpl->last_routed_layer;
}

void dispatcher::set_last_no_defer_layer(int32_t layer) noexcept {
    pimpl->last_no_defer_layer = layer;
}

void dispatcher::begin_deferral_window() noexcept {
    pimpl->begin_window();
}

void dispatcher::end_deferral_window() noexcept {
    pimpl->end_window();
}

std::vector<float> dispatcher::drain_deferred() {
    return pimpl->drain();
}

hint_inflight_scope::hint_inflight_scope() {
    ++hint_inflight_scope_depth;
}

hint_inflight_scope::~hint_inflight_scope() {
    --hint_inflight_scope_depth;
}

}  // namespace pipe_expert_dispatcher
