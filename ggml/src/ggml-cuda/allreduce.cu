#include "allreduce.cuh"
#include "wp-op-profile.cuh"
#include "wp-node-trace.cuh"
#include "wp-tp-trace.cuh"
#if defined(GGML_USE_HIP)
#include "wp-wallclock.cuh"
#endif

#include <vector>

#if !defined(GGML_USE_MUSA)

#include "convert.cuh"
#include "allreduce-ml8.cuh"
#include "cpy-utils.cuh"
#include "dequantize.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <thread>

// mad-lab: MAD_META_GPUTIME
//
// Per-device wall-time attribution for the meta-backend's tensor-parallel
// step loop: for every ggml_backend_graph_compute_async() a device runs, and
// every AllReduce phase (pack/xfer/unpack) it enqueues, record a (beg,end)
// event pair on the SAME stream the work was just enqueued on. Nothing
// synchronizes during serving -- events are pooled per device and grown in
// chunks; readout (cudaEventSynchronize + cudaEventElapsedTime against a
// per-device epoch event) happens once, at atexit (mirrors
// mt_pagedattn.cu's MAD_PAGEDATTN_GPUTIME probe: RAII-free here since spans
// cross a proc-address call boundary, but the same "record on the op's
// stream, resolve at exit" contract).
//
// Why per-device and not just per-op: on a two-GPU TP prefill (rocprofv3
// kernel-trace disables the AR p2p pipeline entirely -- ar_pipeline_init
// never fires under trace -- so no vendor profiler can see this
// configuration), the question is where EACH device's wall time goes:
// compute-stream busy, AllReduce-stream busy, or idle waiting on the other
// device / the host. See ggml-backend-meta.cpp's compute()/begin_reduce()/
// end_reduce() for the COMPUTE and HOSTWAIT call sites (reached through the
// "mad_meta_gputime_mark" proc-address -- that TU is backend-agnostic and
// cannot include this header) and this file's
// ggml_cuda_ar_allreduce_begin()/_end() for the AR_PACK/AR_XFER/AR_UNPACK
// call sites (direct calls -- already the same translation unit).
namespace mad_meta_gputime {

// Kinds -- MUST stay numerically in sync with the mirror enum in
// ggml-backend-meta.cpp (mad_meta_gputime_kind_mirror) and the doc comment
// on mad_meta_gputime_mark() in allreduce.cuh.
enum Kind {
    KIND_COMPUTE  = 0,
    KIND_AR_PACK  = 1,
    KIND_AR_XFER  = 2,
    KIND_AR_UNPACK = 3,
    KIND_HOSTWAIT = 4,
};

constexpr int    MAX_DEVICES  = GGML_CUDA_MAX_DEVICES;
constexpr size_t POOL_CHUNK   = 4096;     // events allocated per growth chunk, per device
constexpr size_t MAX_ROWS     = 1 << 20;  // 1,048,576 spans; further spans are dropped and counted

struct DeviceState {
    bool                     inited       = false;
    cudaEvent_t              base_event   = nullptr; // epoch marker, recorded once on stream 0
    int64_t                  base_host_us = 0;       // host steady_clock time at the epoch
    std::vector<cudaEvent_t> free_events;             // pool of events not currently in use
    size_t                   n_created    = 0;
};

// One row per (begin,end) span. `device == -1` rows are host-only (HOSTWAIT)
// and never touch a cudaEvent; their t_*_ms are derived straight from
// host_us_beg/host_us_end relative to the global epoch at report() time.
struct Row {
    int         device      = -1;
    int         kind        = 0;
    long long   slot        = -1;
    long long   subgraph    = -1;
    long long   step        = -1;
    cudaEvent_t ev_beg       = nullptr;
    cudaEvent_t ev_end       = nullptr;
    int64_t     host_us_beg = 0;
    int64_t     host_us_end = 0;
    double      t_beg_ms    = -1.0; // resolved at report() time
    double      t_end_ms    = -1.0;
};

struct State {
    std::mutex            mu;
    DeviceState            devs[MAX_DEVICES];
    std::vector<Row>       rows;
    std::atomic<uint64_t>  dropped{0};
    bool                   atexit_armed = false;
    std::string            dump_path;
};

static State & state() {
    static State s;
    return s;
}

static bool enabled() {
    static const bool on = []() {
        const char * e = std::getenv("MAD_META_GPUTIME");
        return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
    }();
    return on;
}

static int64_t now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

static const char * kind_name(int kind) {
    switch (kind) {
        case KIND_COMPUTE:   return "COMPUTE";
        case KIND_AR_PACK:   return "AR_PACK";
        case KIND_AR_XFER:   return "AR_XFER";
        case KIND_AR_UNPACK: return "AR_UNPACK";
        case KIND_HOSTWAIT:  return "HOSTWAIT";
        default:             return "UNKNOWN";
    }
}

// Must be called with state().mu held and `dev` already cudaSetDevice()'d.
static void ensure_device_inited_locked(int dev) {
    if (dev < 0 || dev >= MAX_DEVICES) {
        return;
    }
    DeviceState & d = state().devs[dev];
    if (d.inited) {
        return;
    }
    cudaEvent_t ev = nullptr;
    if (cudaEventCreate(&ev) != cudaSuccess) {
        return;
    }
    // Stream 0 (the device's null/default stream): only used to anchor an
    // epoch on this device's timeline, never to bracket real work, so it
    // does not need to be the compute or AR stream.
    if (cudaEventRecord(ev, 0) != cudaSuccess) {
        cudaEventDestroy(ev);
        return;
    }
    d.base_event   = ev;
    d.base_host_us = now_us();
    d.inited       = true;
}

// Must be called with state().mu held and `dev` already cudaSetDevice()'d
// (cudaEventCreate binds to whatever device is current). A row's events are
// only ever returned to a device's free list at report()
// time (the whole point is "never synchronize during serving", so nothing
// recycles an event early), which means acquisitions during a run always
// drain the free list and refill it from a fresh POOL_CHUNK-sized batch
// here -- amortizing cudaEventCreate to once per POOL_CHUNK acquisitions
// per device instead of once per call, so it is off the hot path after the
// first chunk's worth of warm-up.
static cudaEvent_t acquire_event_locked(int dev) {
    DeviceState & d = state().devs[dev];
    if (d.free_events.empty()) {
        d.free_events.reserve(POOL_CHUNK);
        for (size_t i = 0; i < POOL_CHUNK; i++) {
            cudaEvent_t ev = nullptr;
            if (cudaEventCreate(&ev) != cudaSuccess) {
                break; // exhausted -- return what we managed to make, if anything
            }
            d.free_events.push_back(ev);
            d.n_created++;
        }
        if (d.free_events.empty()) {
            return nullptr;
        }
    }
    cudaEvent_t ev = d.free_events.back();
    d.free_events.pop_back();
    return ev;
}

static void report(); // fwd decl, registered with atexit()

// Must be called with state().mu held.
static void init_atexit_once_locked() {
    if (state().atexit_armed) {
        return;
    }
    state().atexit_armed = true;
    const char * p = std::getenv("MAD_META_GPUTIME_DUMP");
    state().dump_path = p != nullptr ? p : "";
    state().rows.reserve(65536);
    std::atexit([]() { mad_meta_gputime::report(); });
}

// Records the begin or end half of a span. `backend` non-null => GPU-timed
// (device + stream resolved from it); `backend` null => host-only, tagged
// with `device_hint` (often -1, "no single device"). Returns a 1-based row
// id for phase 0 (begin); the caller must pass that id back as `row_id_in`
// for the matching phase 1 (end) call. Returns 0 (and does nothing) when the
// probe is disabled, or when the row table is full (the drop is counted).
uint64_t mark(ggml_backend_t backend, long long device_hint, int kind, int phase,
              long long slot, long long subgraph, long long step, uint64_t row_id_in) {
    if (!enabled()) {
        return 0;
    }

    int          dev    = -1;
    cudaStream_t stream = nullptr;
    if (backend != nullptr) {
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
        dev    = cuda_ctx->device;
        stream = cuda_ctx->stream();
    } else {
        dev = (int) device_hint;
    }
    const int64_t t = now_us();

    std::lock_guard<std::mutex> lock(state().mu);
    init_atexit_once_locked();

    if (phase == 0) {
        if (state().rows.size() >= MAX_ROWS) {
            state().dropped.fetch_add(1, std::memory_order_relaxed);
            return 0;
        }
        Row r;
        r.device      = dev;
        r.kind        = kind;
        r.slot        = slot;
        r.subgraph    = subgraph;
        r.step        = step;
        r.host_us_beg = t;
        if (dev >= 0 && dev < MAX_DEVICES && stream != nullptr) {
            int prev_dev = 0;
            cudaGetDevice(&prev_dev);
            ggml_cuda_set_device(dev);
            ensure_device_inited_locked(dev);
            cudaEvent_t ev = acquire_event_locked(dev);
            if (ev != nullptr) {
                if (cudaEventRecord(ev, stream) == cudaSuccess) {
                    r.ev_beg = ev;
                } else {
                    cudaEventDestroy(ev);
                }
            }
            cudaSetDevice(prev_dev);
        }
        state().rows.push_back(r);
        return state().rows.size(); // 1-based
    }

    // phase == 1 (end)
    if (row_id_in == 0 || row_id_in > state().rows.size()) {
        return 0; // begin() was disabled/dropped, or a stray call -- nothing to close
    }
    Row & r = state().rows[row_id_in - 1];
    r.host_us_end = t;
    if (dev >= 0 && dev < MAX_DEVICES && stream != nullptr) {
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        ggml_cuda_set_device(dev);
        cudaEvent_t ev = acquire_event_locked(dev);
        if (ev != nullptr) {
            if (cudaEventRecord(ev, stream) == cudaSuccess) {
                r.ev_end = ev;
            } else {
                cudaEventDestroy(ev);
            }
        }
        cudaSetDevice(prev_dev);
    }
    return 0;
}

// Convenience for this TU's own call sites (AR_PACK/AR_XFER/AR_UNPACK),
// which always have `backend` in hand and never need the cross-TU
// proc-address indirection.
static inline uint64_t mark_begin(ggml_backend_t backend, int kind, long long slot, long long subgraph, long long step) {
    return mark(backend, -1, kind, /*phase=*/0, slot, subgraph, step, 0);
}
static inline void mark_end(ggml_backend_t backend, uint64_t row_id) {
    mark(backend, -1, /*kind unused on end*/ 0, /*phase=*/1, -1, -1, -1, row_id);
}

// Union of [beg,end) ms intervals -- sorts a copy, merges overlaps, returns
// total covered ms. Intervals with unresolved timestamps (t_beg_ms < 0 or
// t_end_ms < 0) are skipped.
static double union_busy_ms(std::vector<std::pair<double, double>> ivs) {
    if (ivs.empty()) {
        return 0.0;
    }
    std::sort(ivs.begin(), ivs.end());
    double total = 0.0;
    double cur_beg = ivs[0].first;
    double cur_end = ivs[0].second;
    for (size_t i = 1; i < ivs.size(); i++) {
        if (ivs[i].first <= cur_end) {
            cur_end = std::max(cur_end, ivs[i].second);
        } else {
            total += cur_end - cur_beg;
            cur_beg = ivs[i].first;
            cur_end = ivs[i].second;
        }
    }
    total += cur_end - cur_beg;
    return total;
}

// Longest run of intervals (from `ivs`, already known-good/resolved) where
// consecutive gaps stay under `gap_ms` -- the "prefill burst" heuristic.
// Returns the [beg,end] ms bounds of that run, or {-1,-1} if `ivs` is empty.
static std::pair<double, double> longest_burst(std::vector<std::pair<double, double>> ivs, double gap_ms) {
    if (ivs.empty()) {
        return {-1.0, -1.0};
    }
    std::sort(ivs.begin(), ivs.end());
    double best_beg = ivs[0].first, best_end = ivs[0].second, best_len = best_end - best_beg;
    double cur_beg  = ivs[0].first, cur_end  = ivs[0].second;
    for (size_t i = 1; i < ivs.size(); i++) {
        if (ivs[i].first - cur_end < gap_ms) {
            cur_end = std::max(cur_end, ivs[i].second);
        } else {
            cur_beg = ivs[i].first;
            cur_end = ivs[i].second;
        }
        if (cur_end - cur_beg > best_len) {
            best_len = cur_end - cur_beg;
            best_beg = cur_beg;
            best_end = cur_end;
        }
    }
    return {best_beg, best_end};
}

static void report() {
    std::lock_guard<std::mutex> lock(state().mu);
    State & s = state();
    if (s.rows.empty()) {
        return;
    }

    // Resolve every GPU-timed row's t_*_ms against its device's epoch.
    // Already-completed (long since retired) events resolve immediately;
    // this is the one place the probe synchronizes, and only once, at exit.
    int prev_dev = 0;
    cudaGetDevice(&prev_dev);
    for (Row & r : s.rows) {
        if (r.device < 0 || r.device >= MAX_DEVICES || !s.devs[r.device].inited) {
            continue; // host-only row -- resolved below via host_us_*
        }
        ggml_cuda_set_device(r.device);
        cudaEvent_t base = s.devs[r.device].base_event;
        if (r.ev_beg != nullptr) {
            if (cudaEventSynchronize(r.ev_beg) == cudaSuccess) {
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, base, r.ev_beg) == cudaSuccess) {
                    r.t_beg_ms = (double) ms;
                }
            } else {
                cudaGetLastError();
            }
        }
        if (r.ev_end != nullptr) {
            if (cudaEventSynchronize(r.ev_end) == cudaSuccess) {
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, base, r.ev_end) == cudaSuccess) {
                    r.t_end_ms = (double) ms;
                }
            } else {
                cudaGetLastError();
            }
        }
    }
    cudaSetDevice(prev_dev);

    // Global epoch (ms==0 reference for host-only rows): the earliest
    // per-device base_host_us, so host rows land on the same timeline as GPU
    // rows without needing their own device.
    int64_t global_epoch_us = -1;
    for (int d = 0; d < MAX_DEVICES; d++) {
        if (s.devs[d].inited && (global_epoch_us < 0 || s.devs[d].base_host_us < global_epoch_us)) {
            global_epoch_us = s.devs[d].base_host_us;
        }
    }
    if (global_epoch_us < 0) {
        // No GPU-timed row ever landed (host-only run, e.g. a single-device
        // world with no AllReduce) -- anchor on the first row's own host time.
        global_epoch_us = s.rows.empty() ? 0 : s.rows[0].host_us_beg;
    }
    for (Row & r : s.rows) {
        if (r.device < 0) {
            r.t_beg_ms = (double) (r.host_us_beg - global_epoch_us) / 1000.0;
            r.t_end_ms = r.host_us_end > 0 ? (double) (r.host_us_end - global_epoch_us) / 1000.0 : r.t_beg_ms;
        }
    }

    // CSV dump (optional).
    if (!s.dump_path.empty()) {
        FILE * f = std::fopen(s.dump_path.c_str(), "w");
        if (f != nullptr) {
            std::fprintf(f, "device,kind,slot,subgraph,step,t_beg_ms,t_end_ms\n");
            for (const Row & r : s.rows) {
                std::fprintf(f, "%d,%s,%lld,%lld,%lld,%.3f,%.3f\n",
                             r.device, kind_name(r.kind), r.slot, r.subgraph, r.step, r.t_beg_ms, r.t_end_ms);
            }
            std::fclose(f);
        } else {
            std::fprintf(stderr, "mad-meta-gputime: could not open MAD_META_GPUTIME_DUMP path '%s'\n",
                         s.dump_path.c_str());
        }
    }

    // stderr summary, per device.
    std::fprintf(stderr, "mad-meta-gputime: %zu records, %llu dropped\n",
                 s.rows.size(), (unsigned long long) s.dropped.load());
    for (int d = 0; d < MAX_DEVICES; d++) {
        if (!s.devs[d].inited) {
            continue;
        }
        std::vector<std::pair<double, double>> compute_iv, ar_iv, all_iv;
        std::map<long long, double> per_slot_compute_ms;
        double wall_beg = -1.0, wall_end = -1.0;
        int    n_rows   = 0;
        for (const Row & r : s.rows) {
            if (r.device != d || r.t_beg_ms < 0.0 || r.t_end_ms < 0.0) {
                continue;
            }
            n_rows++;
            if (wall_beg < 0.0 || r.t_beg_ms < wall_beg) wall_beg = r.t_beg_ms;
            if (wall_end < 0.0 || r.t_end_ms > wall_end) wall_end = r.t_end_ms;
            all_iv.emplace_back(r.t_beg_ms, r.t_end_ms);
            if (r.kind == KIND_COMPUTE) {
                compute_iv.emplace_back(r.t_beg_ms, r.t_end_ms);
                per_slot_compute_ms[r.slot] += (r.t_end_ms - r.t_beg_ms);
            } else if (r.kind == KIND_AR_PACK || r.kind == KIND_AR_XFER || r.kind == KIND_AR_UNPACK) {
                ar_iv.emplace_back(r.t_beg_ms, r.t_end_ms);
            }
        }
        if (n_rows == 0) {
            continue;
        }
        const double wall         = wall_end - wall_beg;
        const double compute_busy = union_busy_ms(compute_iv);
        const double ar_busy      = union_busy_ms(ar_iv);
        const double union_all    = union_busy_ms(all_iv);
        const double idle         = wall - union_all;
        std::fprintf(stderr,
            "mad-meta-gputime: device %d  wall=%.1fms  compute_busy=%.1fms  ar_busy=%.1fms  "
            "union_busy=%.1fms  idle=%.1fms (%.1f%%)  records=%d\n",
            d, wall, compute_busy, ar_busy, union_all, idle, wall > 0.0 ? 100.0 * idle / wall : 0.0, n_rows);
        for (const auto & kv : per_slot_compute_ms) {
            std::fprintf(stderr, "mad-meta-gputime:   device %d slot %lld compute_busy=%.1fms\n",
                         d, kv.first, kv.second);
        }

        // Longest burst (the prefill): intervals separated by < 200ms are
        // one burst; report the same summary restricted to it.
        const auto burst = longest_burst(all_iv, 200.0);
        if (burst.first >= 0.0) {
            std::vector<std::pair<double, double>> b_compute, b_ar, b_all;
            for (const Row & r : s.rows) {
                if (r.device != d || r.t_beg_ms < burst.first || r.t_end_ms > burst.second) {
                    continue;
                }
                b_all.emplace_back(r.t_beg_ms, r.t_end_ms);
                if (r.kind == KIND_COMPUTE) {
                    b_compute.emplace_back(r.t_beg_ms, r.t_end_ms);
                } else if (r.kind == KIND_AR_PACK || r.kind == KIND_AR_XFER || r.kind == KIND_AR_UNPACK) {
                    b_ar.emplace_back(r.t_beg_ms, r.t_end_ms);
                }
            }
            const double b_wall    = burst.second - burst.first;
            const double b_compute_busy = union_busy_ms(b_compute);
            const double b_ar_busy = union_busy_ms(b_ar);
            const double b_union   = union_busy_ms(b_all);
            const double b_idle    = b_wall - b_union;
            std::fprintf(stderr,
                "mad-meta-gputime:   device %d BURST[%.1f..%.1f]ms  wall=%.1fms  compute_busy=%.1fms  "
                "ar_busy=%.1fms  union_busy=%.1fms  idle=%.1fms (%.1f%%)\n",
                d, burst.first, burst.second, b_wall, b_compute_busy, b_ar_busy, b_union,
                b_idle, b_wall > 0.0 ? 100.0 * b_idle / b_wall : 0.0);
        }
    }
}

} // namespace mad_meta_gputime

// Exported: see the doc comment on this signature in allreduce.cuh.
uint64_t mad_meta_gputime_mark(ggml_backend_t backend, long long device_hint, int kind, int phase,
                                long long slot, long long subgraph, long long step, uint64_t row_id_in) {
    return mad_meta_gputime::mark(backend, device_hint, kind, phase, slot, subgraph, step, row_id_in);
}

#if defined(__linux__)
#include <unistd.h>
#include <sys/syscall.h>
#include <signal.h>
#include <execinfo.h>
static void ggml_cuda_ar_stall_bt_install();
static void ggml_cuda_ar_stall_bt_all_threads();
#include <dirent.h>
#endif // defined(__linux__)

// ---------------------------------------------------------------------------
// CUDA / HIP AllReduce for tensor-parallel inference across two GPUs.
//
// Provides an in-place sum reduction over matching tensors on two CUDA (or,
// under GGML_USE_HIP, ROCm) devices in the same process.  Used by the
// tensor-split path alongside NCCL/RCCL; targets setups without NVLink/XGMI,
// where data is exchanged between the GPUs by staging it through pinned host
// memory over PCIe.
//
// HIP notes (see the individual sites for detail):
//   * Host staging is allocated with hipHostMalloc(Portable|Mapped|Coherent)
//     where the device polls/writes it, so the mapping is fine-grained and
//     device stores land in host memory rather than in the GPU's L2.
//   * The in-kernel spin uses __builtin_amdgcn_s_sleep instead of __nanosleep.
//   * The arrival handshake uses __hip_atomic_load/store at
//     __HIP_MEMORY_SCOPE_SYSTEM instead of volatile accesses.
//   * MUSA still gets the nullptr stub at the bottom of this file.
//
// Two reduction strategies are selected per call by tensor size:
//
//   * Chunked kernel path (small reductions): a single CUDA kernel both
//     stages data through pinned host memory and performs the local sum.
//     Cross-GPU synchronization happens *inside the kernel* (busy-wait on
//     a host-memory flag), which keeps launch overhead low for the
//     latency-sensitive token-generation case.
//
//   * Copy-engine path (large reductions): the transfer is split into
//     D2H + H2D cudaMemcpyAsync chunks driven by the GPU's copy engine,
//     followed by a small device-side add kernel.  Cross-GPU
//     synchronization happens *outside the kernel*, via CUDA events
//     between streams.  This keeps the compute engine free while large
//     transfers are in flight, which matters for prefill-sized tensors.
//     Reductions larger than the per-call inner cap are processed by an
//     outer chunker that issues sequential inner calls.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Cross-GPU signal mechanism
//
// One int per (slot, rank) pair in pinned host memory.  Each AR call writes a
// strictly increasing token (= the AR call number) into its own arrival int.
// The peer spins until its read of the other's arrival int equals the token
// it expects for this call -- a mismatch means the peer hasn't arrived yet.
// Tokens never repeat over realistic call rates (32-bit int wraps in tens of
// days at thousands of ARs/sec), so arrival ints don't need to be reset
// between calls; we initialize once at pipeline init and let the values
// accumulate.
//
// There is exactly one writer (the owning GPU) and one reader (the peer), so
// we don't need atomics.  A volatile store paired with __threadfence_system()
// provides the release ordering that makes the D2H writes visible system-wide
// before the arrival token is observed.
//
// atomicAdd_system() requires hostNativeAtomicSupported, which is unavailable
// on PCIe-attached consumer GPUs without NVLink, so the volatile path is the
// portable choice.
//
// HIP: volatile is explicitly *not* a cross-agent ordering primitive in the HIP
// memory model -- it only stops the compiler from eliding the access, it does
// not control the sc0/sc1 (glc/dlc) cache bits on the generated load/store.  We
// therefore use __hip_atomic_load / __hip_atomic_store at
// __HIP_MEMORY_SCOPE_SYSTEM, which lower to relaxed-size (4 B) accesses that
// bypass/invalidate the device caches and carry the acquire/release waitcnt +
// cache-maintenance instructions.  These are plain load/store atomics (no
// read-modify-write), so they do *not* need PCIe atomics / native host atomic
// support -- unlike atomicAdd_system.
// ---------------------------------------------------------------------------

static __device__ __forceinline__ void ggml_cuda_ar_signal_set(int * p, int token) {
#if defined(GGML_USE_HIP)
    __hip_atomic_store(p, token, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    *(volatile int *)p = token;
#endif // defined(GGML_USE_HIP)
}
static __device__ __forceinline__ int ggml_cuda_ar_signal_get(const int * p) {
#if defined(GGML_USE_HIP)
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return *(const volatile int *)p;
#endif // defined(GGML_USE_HIP)
}

// Backoff inside the arrival spin loop.
//
// NVIDIA: __nanosleep(100), sm70+.
// AMD:    s_sleep, whose operand is an immediate bounded to a small range
//         (only the low bits are honoured by the hardware); s_sleep(2) parks
//         the wave for ~128 core clocks, i.e. the same tens-of-nanoseconds
//         order as __nanosleep(100).  Called from a loop, so the total wait is
//         unbounded by design -- see the note at the call site.
//
// NOTE: vendors/hip.h #defines __CUDA_ARCH__ to 1300 unconditionally (host pass
// included), so the GGML_USE_HIP branch MUST come first; a bare
// "__CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA" test is always true under HIP.
static __device__ __forceinline__ void ggml_cuda_ar_spin_pause() {
#if defined(GGML_USE_HIP)
    __builtin_amdgcn_s_sleep(2);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    __nanosleep(100);
#else
    NO_DEVICE_CODE;
#endif // defined(GGML_USE_HIP)
}

// Byte spacing between adjacent arrival ints.  64 bytes (one cache line)
// ensures each GPU/block's arrival slot lives on its own line, preventing
// false-sharing stalls on the polling GPU.
static constexpr size_t GGML_CUDA_AR_ARRIVAL_STRIDE = 64;

// Number of blocks the chunked kernel launches with.  Each block stripes a
// disjoint slice of the data and synchronizes through its own arrival-token
// slot so multiple SMs can pump PCIe stores in parallel.
static constexpr int GGML_CUDA_AR_KERNEL_BLOCKS = 8;

// ---------------------------------------------------------------------------
// Spin watchdog (GGML_CUDA_AR_SPIN_BUDGET_S).
//
// The phase-2 arrival spin below is otherwise unbounded (see the note at the
// loop). One record per device, in host-coherent pinned memory (same
// allocation pattern as `arrival` / `host_buf`) so the host can read it
// without a device round-trip after a trapped kernel is detected via a
// failed cudaEventSynchronize/cudaStreamSynchronize. Zeroed at pipeline
// init; a device only ever writes it once, immediately before trapping.
// ---------------------------------------------------------------------------
struct ggml_cuda_ar_spin_debug {
    int                fired;
    int                rank;
    int                slot;
    int                block;
    int                expected_token;
    int                observed_token;
    unsigned long long elapsed_cycles;
};

// Fill the debug record for this block and trap. Called only once the spin
// budget has been exceeded -- everything here runs at most once per kernel
// launch, so it doesn't need to be cheap.
static __device__ __forceinline__ void ggml_cuda_ar_spin_trap(
        volatile ggml_cuda_ar_spin_debug * dbg,
        int                                rank,
        int                                slot,
        int                                block,
        int                                expected_token,
        int                                observed_token,
        unsigned long long                elapsed_cycles) {
    if (dbg != nullptr) {
        dbg->rank           = rank;
        dbg->slot           = slot;
        dbg->block          = block;
        dbg->expected_token = expected_token;
        dbg->observed_token = observed_token;
        dbg->elapsed_cycles = elapsed_cycles;
        dbg->fired          = 1;
    }
    __threadfence_system();
    __trap();
}

// ---------------------------------------------------------------------------
// Chunked kernel AllReduce -- 2 GPUs, supports float, half, and bfloat16.
//
// Both GPUs run this kernel simultaneously on independent streams.  sendbuf
// and recvbuf live in T_dst (the caller's tensor type); host_mine / host_other
// carry data in T_wire (the on-wire type, possibly narrower than T_dst -- e.g.
// T_dst=F32 with T_wire=BF16 halves the bytes pushed across PCIe).  When
// T_dst == T_wire the casts below are no-ops.
//
// Each GPU runs three phases:
//
//   Phase 1 (all threads): cast sendbuf (T_dst) -> T_wire and store as
//                          single-instruction-width vectors into host_mine.
//                          __threadfence_system() commits these writes to host
//                          memory.
//   Phase 2 (thread 0):    write token to arrival_mine; spin until
//                          arrival_other == token.
//   Phase 3 (all threads): read T_wire vectors from host_other, cast
//                          each element to T_dst, and sum with the local
//                          sendbuf value (also rounded through T_wire so that
//                          both GPUs truncate identically -- this guarantees
//                          bit-equivalent results across the two devices).
//
// Multi-block: blocks stripe vectors across (gridDim.x * blockDim.x) global
// threads to keep multiple SMs issuing PCIe stores in parallel.  Each block
// has its own arrival-token slot (offset by blockIdx.x * ARRIVAL_STRIDE);
// thread 0 of each block signals/spins on that slot independently of other
// blocks.  Tail elements (the leftover < ELEMS_PER_VEC at the end) are
// handled only by block 0 to avoid cross-block writes to the same slots.
// ---------------------------------------------------------------------------
template <typename T_dst, typename T_wire>
static __global__ void ggml_cuda_ar_kernel(
        const T_dst  *              sendbuf,
        T_dst        *              recvbuf,
        T_wire       * __restrict__ host_mine,
        const T_wire * __restrict__ host_other,
        int                         count,
        int *                       arrival_mine,
        int *                       arrival_other,
        int                         token,
        int                         rank,
        int                         slot,
        volatile ggml_cuda_ar_spin_debug * dbg,
        uint64_t                    budget_cycles) {

    // Vector unit for the wire type, sized to the arch's widest single-instruction
    // copy (16 B on Volta+).  Each phase-1 iter writes one vector to host memory;
    // each phase-3 iter reads one and produces ELEMS_PER_VEC sums.
    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(T_wire);
    constexpr int ARRIVAL_INTS  = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));

    const int tid       = threadIdx.x;
    const int nt        = blockDim.x;
    const int bid       = blockIdx.x;
    const int gtid      = bid * nt + tid;
    const int gnt       = gridDim.x * nt;
    const int count_vec = count / ELEMS_PER_VEC;
    const int tail      = count_vec * ELEMS_PER_VEC;

    // Phase 1: cast sendbuf (T_dst) -> host_mine (T_wire) and store as vectors.
    {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            T_wire wire[ELEMS_PER_VEC];
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                wire[k] = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
            }
            ggml_cuda_memcpy_1<sizeof(wire)>(&host_mine[off], wire);
        }
        if (bid == 0 && tid < count - tail) {
            host_mine[tail + tid] = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
        }
    }

    // Commit this block's host writes before signalling.
    __threadfence_system();
    __syncthreads();

    // Phase 2: thread 0 of each block signals on its own arrival slot, then
    // spins for the matching slot from peer.  Per-block tokens mean blocks
    // proceed independently -- no inter-block barrier needed.
    //
    // Wave-size independence: the handshake is expressed purely in terms of
    // threadIdx.x == 0 plus __syncthreads(), with no warp-level primitives, no
    // warpSize/32 arithmetic and no ballot/shfl.  It is therefore correct for
    // both wave32 and wave64 (RDNA defaults to wave64 under HIP).  The spin
    // sits in divergent control flow inside wave 0; the remaining lanes of that
    // wave fall through to the __syncthreads() below, which is the
    // reconvergence point on both vendors.  Do NOT reintroduce any
    // warp-granular assumption here.
    if (tid == 0) {
        int       * my_slot    = arrival_mine  + bid * ARRIVAL_INTS;
        const int * other_slot = arrival_other + bid * ARRIVAL_INTS;

        ggml_cuda_ar_signal_set(my_slot, token);
        __threadfence_system(); // make our signal visible system-wide

        // Bounded by budget_cycles (GGML_CUDA_AR_SPIN_BUDGET_S; 0 = unbounded,
        // matching the original always-spin behaviour). Unlike bailing out
        // and falling through to phase 3 -- which would read a stale/partial
        // host_other, i.e. silently wrong numerics -- exceeding the budget
        // traps the kernel outright, so there is no silent-corruption risk;
        // it only turns an undiagnosable hang into a reported one. On ROCm an
        // unbounded (budget_cycles == 0) deadlock here still trips the HSA
        // queue watchdog and surfaces as a GPU fault, as before.
        int iters = 0;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
        // wall_clock64() is HIP's constant-rate device timestamp (s_memrealtime
        // on GCN/RDNA2, s_sendmsg_rtn REALTIME on RDNA3/4 where s_memrealtime
        // does not exist); its rate is hipDeviceAttributeWallClockRate (kHz),
        // queried per device on the host, so budget_cycles is already in this
        // device's ticks. Read once at loop entry and every 1024 iterations.
        const unsigned long long t_start = (budget_cycles != 0) ? wall_clock64() : 0;
#endif
        while (ggml_cuda_ar_signal_get(other_slot) != token) {
            ggml_cuda_ar_spin_pause();
            if (budget_cycles != 0) {
                ++iters;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
                if ((iters & 1023) == 0) {
                    const unsigned long long elapsed = wall_clock64() - t_start;
                    if (elapsed > budget_cycles) {
                        ggml_cuda_ar_spin_trap(dbg, rank, slot, bid, token,
                                               ggml_cuda_ar_signal_get(other_slot), elapsed);
                    }
                }
#else
                // No constant-rate device clock outside HIP -- flat iteration cap.
                if (iters >= 2000000000) {
                    ggml_cuda_ar_spin_trap(dbg, rank, slot, bid, token,
                                           ggml_cuda_ar_signal_get(other_slot), 0);
                }
#endif // defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
            }
        }
    }

    __syncthreads();

    // Acquire peer's host_other writes (this block's stripe of them).
    __threadfence_system();

    // Phase 3: read peer's T_wire vector, cast both sides through T_wire for
    // bit-equivalence, sum in T_dst precision, and write back to recvbuf.
    {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            T_wire wire[ELEMS_PER_VEC];
            ggml_cuda_memcpy_1<sizeof(wire)>(wire, &host_other[off]);
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
                recvbuf[off + k] = ggml_cuda_cast<T_dst>(
                    ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(wire[k]));
            }
        }
        if (bid == 0 && tid < count - tail) {
            const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
            recvbuf[tail + tid] = ggml_cuda_cast<T_dst>(
                ggml_cuda_cast<float>(d_low) +
                ggml_cuda_cast<float>(host_other[tail + tid]));
        }
    }
}

// ---------------------------------------------------------------------------
// Chunked kernel AllReduce, q8_0 wire -- 2 GPUs, F32 input, count % 32 == 0.
//
// Selected by GGML_CUDA_AR_CHUNK_WIRE=q8_0 (see ggml_cuda_ar_allreduce_sync).
// Same launch geometry, per-block arrival tokens, handshake and spin watchdog
// as ggml_cuda_ar_kernel; only the wire format and the phase 1 / phase 3 bodies
// differ. The chunk travels as q8_0 blocks (32 elements = one fp16 scale
// d = amax/127 plus 32 int8 q = roundf(x/d), the same arithmetic as the duplex
// codec pack kernel) in struct-of-arrays layout within host_mine / host_other:
//
//     [ fp16 scale[nb], zero-padded to 16 B | int8 qs[nb * 32] ]
//
// so the qs array starts 16 B aligned and every block's 32 bytes are contiguous.
// Work mapping: 8 consecutive threads own one q8 block, each thread 4 elements
// (one float4 of the local partial, one dword of wire qs; int8 j of the dword
// is element 4*sub + j, little-endian). Host-side traffic is therefore dword
// stores in phase 1 and dword loads in phase 3, not byte accesses across PCIe.
// Block ib belongs to thread group (gtid / 8) in both phases, so a CUDA block's
// stripe is identical on both ranks and its arrival token covers its own writes.
//
// Phase 1 (all threads): pack the local F32 partial into the wire.
// Phase 2: identical to ggml_cuda_ar_kernel.
// Phase 3 (all threads): sum = dq(q(local)) + dq(peer). The local partial is
//   re-quantized through the same q8 arithmetic before the add, so both ranks
//   add the same two rounded values and produce bit-identical F32 results.
// ---------------------------------------------------------------------------

// Bytes of a q8 wire chunk of n_blocks blocks: the fp16 scale region rounded up
// to 16 B (so the qs region that follows stays 16 B aligned), then 32 B per block.
static size_t ggml_cuda_ar_q8_wire_bytes(size_t n_blocks) {
    const size_t scale_bytes = (n_blocks * sizeof(half) + 15) & ~(size_t) 15;
    return scale_bytes + n_blocks * QK8_0;
}

// Largest multiple of QK8_0 elements whose q8 wire chunk fits in buf_bytes.
static size_t ggml_cuda_ar_q8_max_elems(size_t buf_bytes) {
    size_t nb = buf_bytes / (sizeof(half) + QK8_0);
    while (nb > 0 && ggml_cuda_ar_q8_wire_bytes(nb) > buf_bytes) {
        --nb;
    }
    return nb * QK8_0;
}

// q8_0 quantization of this thread's 4 elements of a block. The block amax is
// reduced over the 8 lanes that share the block. Arithmetic is identical to
// quantize_f32_q8_0_block and the duplex pack/unpack kernels.
static __device__ __forceinline__ void ggml_cuda_ar_q8_quant4(const float4 x, float (&q)[4], float & d) {
    float amax = fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w)));
    amax = warp_reduce_max<8>(amax);
    d = amax / ((1 << 7) - 1);
    const float id = d ? 1.0f / d : 0.0f;
    q[0] = roundf(x.x * id);
    q[1] = roundf(x.y * id);
    q[2] = roundf(x.z * id);
    q[3] = roundf(x.w * id);
}

static __global__ void ggml_cuda_ar_kernel_q8(
        const float *              sendbuf,
        float *                    recvbuf,
        char * __restrict__        host_mine,
        const char * __restrict__  host_other,
        int                        count,
        int *                      arrival_mine,
        int *                      arrival_other,
        int                        token,
        int                        rank,
        int                        slot,
        volatile ggml_cuda_ar_spin_debug * dbg,
        uint64_t                   budget_cycles) {

    constexpr int ARRIVAL_INTS = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));
    constexpr int LANES_PER_BLOCK = QK8_0 / 4;      // 8 threads, 4 elements each

    const int tid        = threadIdx.x;
    const int bid        = blockIdx.x;
    const int gtid       = bid * blockDim.x + tid;
    const int gnt        = gridDim.x * blockDim.x;
    const int sub        = gtid & (LANES_PER_BLOCK - 1);   // blockDim is a multiple of 8
    const int n_blocks   = count / QK8_0;                  // count % 32 == 0 (host-checked)
    const int ib0        = gtid / LANES_PER_BLOCK;
    const int ib_stride  = gnt / LANES_PER_BLOCK;

    const size_t scale_bytes = ((size_t) n_blocks * sizeof(half) + 15) & ~(size_t) 15;
    half           * scales_mine  = reinterpret_cast<half *>(host_mine);
    uint32_t       * qs_mine     = reinterpret_cast<uint32_t *>(host_mine + scale_bytes);
    const half     * scales_other = reinterpret_cast<const half *>(host_other);
    const uint32_t * qs_other    = reinterpret_cast<const uint32_t *>(host_other + scale_bytes);
    const float4   * src4        = reinterpret_cast<const float4 *>(sendbuf);
    float4         * dst4        = reinterpret_cast<float4 *>(recvbuf);

    // Phase 1: pack the local partial into host_mine.
    for (int ib = ib0; ib < n_blocks; ib += ib_stride) {
        float q[4], d;
        ggml_cuda_ar_q8_quant4(src4[ib * LANES_PER_BLOCK + sub], q, d);
        const uint32_t packed =
            ((uint32_t) (uint8_t) (int8_t) q[0])        |
            ((uint32_t) (uint8_t) (int8_t) q[1] <<  8)  |
            ((uint32_t) (uint8_t) (int8_t) q[2] << 16)  |
            ((uint32_t) (uint8_t) (int8_t) q[3] << 24);
        qs_mine[ib * LANES_PER_BLOCK + sub] = packed;
        if (sub == 0) {
            const half dh = d;
            scales_mine[ib] = dh;
        }
    }

    // Commit this block's host writes before signalling.
    __threadfence_system();
    __syncthreads();

    // Phase 2: identical handshake to ggml_cuda_ar_kernel (per-block token slot,
    // spin budget, trap on stall). See that kernel for the commentary.
    if (tid == 0) {
        int       * my_slot    = arrival_mine  + bid * ARRIVAL_INTS;
        const int * other_slot = arrival_other + bid * ARRIVAL_INTS;

        ggml_cuda_ar_signal_set(my_slot, token);
        __threadfence_system();

        int iters = 0;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
        const unsigned long long t_start = (budget_cycles != 0) ? wall_clock64() : 0;
#endif
        while (ggml_cuda_ar_signal_get(other_slot) != token) {
            ggml_cuda_ar_spin_pause();
            if (budget_cycles != 0) {
                ++iters;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
                if ((iters & 1023) == 0) {
                    const unsigned long long elapsed = wall_clock64() - t_start;
                    if (elapsed > budget_cycles) {
                        ggml_cuda_ar_spin_trap(dbg, rank, slot, bid, token,
                                               ggml_cuda_ar_signal_get(other_slot), elapsed);
                    }
                }
#else
                if (iters >= 2000000000) {
                    ggml_cuda_ar_spin_trap(dbg, rank, slot, bid, token,
                                           ggml_cuda_ar_signal_get(other_slot), 0);
                }
#endif // defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
            }
        }
    }

    __syncthreads();

    // Acquire the peer's host_other writes (this block's stripe of them).
    __threadfence_system();

    // Phase 3: dequantize the peer block and add the locally re-quantized block.
    for (int ib = ib0; ib < n_blocks; ib += ib_stride) {
        const int   li = ib * LANES_PER_BLOCK + sub;
        float q[4], d;
        ggml_cuda_ar_q8_quant4(src4[li], q, d);
        const half  dh   = d;
        const float ld   = (float) dh;
        const float sc   = (float) scales_other[ib];
        const uint32_t w = qs_other[li];
        float4 o;
        // Local term and peer term are separate statements so no contraction
        // can fuse them differently on the two ranks.
        const float l0 = q[0] * ld, p0 = (float) (int8_t) (w & 0xffu)         * sc;
        const float l1 = q[1] * ld, p1 = (float) (int8_t) ((w >>  8) & 0xffu) * sc;
        const float l2 = q[2] * ld, p2 = (float) (int8_t) ((w >> 16) & 0xffu) * sc;
        const float l3 = q[3] * ld, p3 = (float) (int8_t) ((w >> 24) & 0xffu) * sc;
        o.x = l0 + p0;
        o.y = l1 + p1;
        o.z = l2 + p2;
        o.w = l3 + p3;
        dst4[li] = o;
    }
}

// ---------------------------------------------------------------------------
// Replay-safe chunked kernels (GGML_CUDA_AR_REPLAY_SAFE=1).
//
// Same wire format, phases and per-block arrival handshake as ggml_cuda_ar_kernel
// and ggml_cuda_ar_kernel_q8, but nothing about the call is baked into the launch,
// so one captured graph can be replayed indefinitely:
//   * token and slot are not kernel arguments. Each rank has a device-visible seq
//     word; the AR kernel reads it, token = seq + 1, slot = token % POOL.
//     ggml_cuda_ar_seq_bump_kernel is enqueued after the AR kernel on the same
//     stream and advances seq, so every block of one AR sees the same value.
//   * overwrite guard lives in the kernel: before phase 1 writes host_mine[slot]
//     for token T, thread 0 waits until the peer's ack[slot] >= T - POOL, i.e. the
//     peer finished phase 3 of T - POOL (its last read of that slot). The ack is
//     written by ggml_cuda_ar_seq_bump_kernel after the AR kernel completed on that
//     rank, so it is stream-ordered after phase 3.
//   * no host state on the path: no acquire_slot, no events, no watchdog stores.
// The spin waits keep the budget trap of the legacy kernels.
// Token arithmetic is uint32 and wrap-safe: comparisons use the signed difference,
// arrival matching is ==, and slot = token % POOL is wrap-consistent (POOL is a power of two).
// ---------------------------------------------------------------------------

// Budgeted spin on a host-coherent word: GE=false waits for *word == target,
// GE=true waits for *word - target >= 0 (wrap-safe). Mirrors the legacy phase 2 loop.
template <bool GE>
static __device__ __forceinline__ void ggml_cuda_ar_spin_wait(
        const int * word, uint32_t target, volatile ggml_cuda_ar_spin_debug * dbg,
        int rank, int slot, int bid, uint32_t token, uint64_t budget_cycles) {
    int iters = 0;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
    const unsigned long long t_start = (budget_cycles != 0) ? wall_clock64() : 0;
#endif
    for (;;) {
        const uint32_t v = (uint32_t) ggml_cuda_ar_signal_get(word);
        if (GE ? ((int32_t) (v - target) >= 0) : (v == target)) {
            return;
        }
        ggml_cuda_ar_spin_pause();
        if (budget_cycles != 0) {
            ++iters;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
            if ((iters & 1023) == 0) {
                const unsigned long long elapsed = wall_clock64() - t_start;
                if (elapsed > budget_cycles) {
                    ggml_cuda_ar_spin_trap(dbg, rank, slot, bid, (int) token, (int) v, elapsed);
                }
            }
#else
            if (iters >= 2000000000) {
                ggml_cuda_ar_spin_trap(dbg, rank, slot, bid, (int) token, (int) v, 0);
            }
#endif // defined(__HIP_PLATFORM_AMD__) || defined(__HIP__)
        }
    }
}

// Prologue shared by the rs kernels: block-wide read of the seq word, token/slot
// derivation, and the overwrite guard (peer's ack of slot - POOL). Returns token.
static __device__ __forceinline__ uint32_t ggml_cuda_ar_rs_begin(
        const int * seq_mine, const int * ack_other, int pool, int & slot_out,
        volatile ggml_cuda_ar_spin_debug * dbg, int rank, uint64_t budget_cycles) {
    constexpr int ARRIVAL_INTS = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));
    __shared__ uint32_t s_token;
    if (threadIdx.x == 0) {
        // Same volatile/acquire system-scope load as the arrival reads.
        s_token = (uint32_t) ggml_cuda_ar_signal_get(seq_mine) + 1u;
    }
    __syncthreads();
    const uint32_t token = s_token;
    slot_out = (int) (token % (uint32_t) pool);
    if (threadIdx.x == 0) {
        // Unconditional and wrap-safe (GE compare on the difference). For token <= pool
        // the target wraps to a large negative difference and the zeroed ack words pass.
        ggml_cuda_ar_spin_wait<true>(ack_other + slot_out * ARRIVAL_INTS, token - (uint32_t) pool,
                                     dbg, rank, slot_out, blockIdx.x, token, budget_cycles);
    }
    __syncthreads();
    return token;
}

// Phase 2 of the rs kernels: same handshake as the legacy kernels, with the arrival
// rings addressed from (slot, rank) on device. Ends with the acquire fence that
// phase 3 needs.
static __device__ __forceinline__ void ggml_cuda_ar_rs_handshake(
        char * arrival_base, int n_devices, int slot, int rank, int peer, uint32_t token,
        volatile ggml_cuda_ar_spin_debug * dbg, uint64_t budget_cycles) {
    constexpr int ARRIVAL_INTS = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));
    if (threadIdx.x == 0) {
        const size_t blk_off = (size_t) GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
        int       * my_slot    = reinterpret_cast<int *>(arrival_base + ((size_t) slot * n_devices + rank) * blk_off)
                                 + blockIdx.x * ARRIVAL_INTS;
        const int * other_slot = reinterpret_cast<const int *>(arrival_base + ((size_t) slot * n_devices + peer) * blk_off)
                                 + blockIdx.x * ARRIVAL_INTS;
        ggml_cuda_ar_signal_set(my_slot, (int) token);
        __threadfence_system();
        ggml_cuda_ar_spin_wait<false>(other_slot, token, dbg, rank, slot, blockIdx.x, token, budget_cycles);
    }
    __syncthreads();
    __threadfence_system();
}

// Phase 1 (generic): cast sendbuf (T_dst) -> host_mine (T_wire). Body identical to
// ggml_cuda_ar_kernel phase 1.
template <typename T_dst, typename T_wire>
static __device__ __forceinline__ void ggml_cuda_ar_rs_cast_out(
        const T_dst * sendbuf, T_wire * __restrict__ host_mine, int count) {
    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(T_wire);
    const int tid       = threadIdx.x;
    const int gtid      = blockIdx.x * blockDim.x + tid;
    const int gnt       = gridDim.x * blockDim.x;
    const int count_vec = count / ELEMS_PER_VEC;
    const int tail      = count_vec * ELEMS_PER_VEC;
    for (int i = gtid; i < count_vec; i += gnt) {
        const int off = i * ELEMS_PER_VEC;
        T_wire wire[ELEMS_PER_VEC];
        #pragma unroll
        for (int k = 0; k < ELEMS_PER_VEC; ++k) {
            wire[k] = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
        }
        ggml_cuda_memcpy_1<sizeof(wire)>(&host_mine[off], wire);
    }
    if (blockIdx.x == 0 && tid < count - tail) {
        host_mine[tail + tid] = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
    }
}

// Phase 3 (generic): body identical to ggml_cuda_ar_kernel phase 3.
template <typename T_dst, typename T_wire>
static __device__ __forceinline__ void ggml_cuda_ar_rs_sum_in(
        const T_dst * sendbuf, T_dst * recvbuf, const T_wire * __restrict__ host_other, int count) {
    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(T_wire);
    const int tid       = threadIdx.x;
    const int gtid      = blockIdx.x * blockDim.x + tid;
    const int gnt       = gridDim.x * blockDim.x;
    const int count_vec = count / ELEMS_PER_VEC;
    const int tail      = count_vec * ELEMS_PER_VEC;
    for (int i = gtid; i < count_vec; i += gnt) {
        const int off = i * ELEMS_PER_VEC;
        T_wire wire[ELEMS_PER_VEC];
        ggml_cuda_memcpy_1<sizeof(wire)>(wire, &host_other[off]);
        #pragma unroll
        for (int k = 0; k < ELEMS_PER_VEC; ++k) {
            const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
            recvbuf[off + k] = ggml_cuda_cast<T_dst>(
                ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(wire[k]));
        }
    }
    if (blockIdx.x == 0 && tid < count - tail) {
        const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
        recvbuf[tail + tid] = ggml_cuda_cast<T_dst>(
            ggml_cuda_cast<float>(d_low) +
            ggml_cuda_cast<float>(host_other[tail + tid]));
    }
}

// Replay-safe generic chunk AR. host_mine_base / host_other_base are the rank's own
// and the peer's host_buf bases (POOL slots of buf_bytes); arrival_base is the
// arrival ring base; seq_mine / ack_other point at this rank's seq word / the peer's
// ack[0]. Pool size is passed in (kept out of this TU's early definitions).
template <typename T_dst, typename T_wire>
static __global__ void ggml_cuda_ar_kernel_rs(
        const T_dst *                    sendbuf,
        T_dst *                          recvbuf,
        char *                           host_mine_base,
        const char *                     host_other_base,
        size_t                           buf_bytes,
        int                              count,
        char *                           arrival_base,
        int                              n_devices,
        int                              rank,
        int                              peer,
        int                              pool,
        const int *                      seq_mine,
        const int *                      ack_other,
        volatile ggml_cuda_ar_spin_debug * dbg,
        uint64_t                         budget_cycles) {
    int slot = 0;
    const uint32_t token = ggml_cuda_ar_rs_begin(seq_mine, ack_other, pool, slot, dbg, rank, budget_cycles);

    T_wire       * host_mine  = reinterpret_cast<T_wire *>(host_mine_base + (size_t) slot * buf_bytes);
    const T_wire * host_other = reinterpret_cast<const T_wire *>(host_other_base + (size_t) slot * buf_bytes);

    ggml_cuda_ar_rs_cast_out<T_dst, T_wire>(sendbuf, host_mine, count);
    __threadfence_system();
    __syncthreads();

    ggml_cuda_ar_rs_handshake(arrival_base, n_devices, slot, rank, peer, token, dbg, budget_cycles);

    ggml_cuda_ar_rs_sum_in<T_dst, T_wire>(sendbuf, recvbuf, host_other, count);
}

// q8_0 phase bodies, identical to ggml_cuda_ar_kernel_q8 phases 1 and 3.
static __device__ __forceinline__ void ggml_cuda_ar_q8_rs_pack(
        const float * sendbuf, char * host_mine, int count, int gtid, int gnt) {
    constexpr int LANES_PER_BLOCK = QK8_0 / 4;
    const int sub       = gtid & (LANES_PER_BLOCK - 1);
    const int n_blocks  = count / QK8_0;
    const int ib0       = gtid / LANES_PER_BLOCK;
    const int ib_stride = gnt / LANES_PER_BLOCK;
    const size_t scale_bytes = ((size_t) n_blocks * sizeof(half) + 15) & ~(size_t) 15;
    half     * scales_mine = reinterpret_cast<half *>(host_mine);
    uint32_t * qs_mine     = reinterpret_cast<uint32_t *>(host_mine + scale_bytes);
    const float4 * src4   = reinterpret_cast<const float4 *>(sendbuf);
    for (int ib = ib0; ib < n_blocks; ib += ib_stride) {
        float q[4], d;
        ggml_cuda_ar_q8_quant4(src4[ib * LANES_PER_BLOCK + sub], q, d);
        const uint32_t packed =
            ((uint32_t) (uint8_t) (int8_t) q[0])        |
            ((uint32_t) (uint8_t) (int8_t) q[1] <<  8)  |
            ((uint32_t) (uint8_t) (int8_t) q[2] << 16)  |
            ((uint32_t) (uint8_t) (int8_t) q[3] << 24);
        qs_mine[ib * LANES_PER_BLOCK + sub] = packed;
        if (sub == 0) {
            const half dh = d;
            scales_mine[ib] = dh;
        }
    }
}

static __device__ __forceinline__ void ggml_cuda_ar_q8_rs_sum(
        const float * sendbuf, float * recvbuf, const char * host_other, int count, int gtid, int gnt) {
    constexpr int LANES_PER_BLOCK = QK8_0 / 4;
    const int sub       = gtid & (LANES_PER_BLOCK - 1);
    const int n_blocks  = count / QK8_0;
    const int ib0       = gtid / LANES_PER_BLOCK;
    const int ib_stride = gnt / LANES_PER_BLOCK;
    const size_t scale_bytes = ((size_t) n_blocks * sizeof(half) + 15) & ~(size_t) 15;
    const half     * scales_other = reinterpret_cast<const half *>(host_other);
    const uint32_t * qs_other     = reinterpret_cast<const uint32_t *>(host_other + scale_bytes);
    const float4   * src4 = reinterpret_cast<const float4 *>(sendbuf);
    float4         * dst4 = reinterpret_cast<float4 *>(recvbuf);
    for (int ib = ib0; ib < n_blocks; ib += ib_stride) {
        const int   li = ib * LANES_PER_BLOCK + sub;
        float q[4], d;
        ggml_cuda_ar_q8_quant4(src4[li], q, d);
        const half  dh   = d;
        const float ld   = (float) dh;
        const float sc   = (float) scales_other[ib];
        const uint32_t w = qs_other[li];
        float4 o;
        const float l0 = q[0] * ld, p0 = (float) (int8_t) (w & 0xffu)         * sc;
        const float l1 = q[1] * ld, p1 = (float) (int8_t) ((w >>  8) & 0xffu) * sc;
        const float l2 = q[2] * ld, p2 = (float) (int8_t) ((w >> 16) & 0xffu) * sc;
        const float l3 = q[3] * ld, p3 = (float) (int8_t) ((w >> 24) & 0xffu) * sc;
        o.x = l0 + p0;
        o.y = l1 + p1;
        o.z = l2 + p2;
        o.w = l3 + p3;
        dst4[li] = o;
    }
}

// Replay-safe q8_0 chunk AR (count % 32 == 0). Same arguments as ggml_cuda_ar_kernel_rs.
static __global__ void ggml_cuda_ar_kernel_q8_rs(
        const float *                    sendbuf,
        float *                          recvbuf,
        char *                           host_mine_base,
        const char *                     host_other_base,
        size_t                           buf_bytes,
        int                              count,
        char *                           arrival_base,
        int                              n_devices,
        int                              rank,
        int                              peer,
        int                              pool,
        const int *                      seq_mine,
        const int *                      ack_other,
        volatile ggml_cuda_ar_spin_debug * dbg,
        uint64_t                         budget_cycles) {
    int slot = 0;
    const uint32_t token = ggml_cuda_ar_rs_begin(seq_mine, ack_other, pool, slot, dbg, rank, budget_cycles);

    char       * host_mine  = host_mine_base + (size_t) slot * buf_bytes;
    const char * host_other = host_other_base + (size_t) slot * buf_bytes;
    const int gtid = blockIdx.x * blockDim.x + threadIdx.x;
    const int gnt  = gridDim.x * blockDim.x;

    ggml_cuda_ar_q8_rs_pack(sendbuf, host_mine, count, gtid, gnt);
    __threadfence_system();
    __syncthreads();

    ggml_cuda_ar_rs_handshake(arrival_base, n_devices, slot, rank, peer, token, dbg, budget_cycles);

    ggml_cuda_ar_q8_rs_sum(sendbuf, recvbuf, host_other, count, gtid, gnt);
}

// Ack + seq advance, one thread, enqueued after the AR kernel on the same stream
// (so the AR kernel has fully completed on this rank when it runs). Recomputes the
// token from seq exactly as the AR kernel did, publishes ack[slot] = token to the
// peer, then seq = token.
static __global__ void ggml_cuda_ar_seq_bump_kernel(int * seq_mine, int * ack_mine, int pool) {
    constexpr int ARRIVAL_INTS = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    const uint32_t token = (uint32_t) ggml_cuda_ar_signal_get(seq_mine) + 1u;
    ggml_cuda_ar_signal_set(ack_mine + (int) (token % (uint32_t) pool) * ARRIVAL_INTS, (int) token);
    // ack must be system-visible to the peer before seq advances on this rank.
    __threadfence_system();
    ggml_cuda_ar_signal_set(seq_mine, (int) token);
}

// Combined load-convert-add kernel.  The peer's contribution arrives as T_src
// (which may be a lower-precision type than T_dst when the BF16 round-trip is
// active).  For bit-equivalence between the two GPUs, dst is first rounded
// through T_src's precision via ggml_cuda_cast -- peer already truncated its
// own value the same way before sending -- so both sides perform identical
// arithmetic.  When T_dst == T_src the round-trip cast is a no-op.
template <typename T_dst, typename T_src>
static __global__ void ggml_cuda_ar_add_kernel(
        T_dst       * __restrict__ dst,
        const T_src * __restrict__ src,
        int count) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt  = gridDim.x * blockDim.x;
    for (int i = tid; i < count; i += nt) {
        const T_src d_low = ggml_cuda_cast<T_src>(dst[i]);
        dst[i] = ggml_cuda_cast<T_dst>(
            ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(src[i]));
    }
}

// ---------------------------------------------------------------------------
// Pipeline structure
// ---------------------------------------------------------------------------

struct ggml_cuda_ar_codec;

template <typename T_dst, typename T_src>
static void ggml_cuda_ar_dx_add(T_dst * dst, const T_src * src, int64_t ne, cudaStream_t stream);

using ggml_cuda_ar_pack_fn = void (*) (
        const void * src, ggml_type src_type, void * dst, int64_t ne, cudaStream_t stream);
using ggml_cuda_ar_unpack_accumulate_fn = void (*) (
        void * dst, ggml_type dst_type, const void * src, int64_t ne, cudaStream_t stream);

struct ggml_cuda_ar_codec {
    const char *                         name;
    ggml_type                            wire_type;
    size_t                               elements_per_block;
    size_t                               bytes_per_block;
    ggml_cuda_ar_pack_fn                 pack_fn;
    ggml_cuda_ar_unpack_accumulate_fn    unpack_accumulate_fn;
};

// Pack: one lane per element, 32 lanes per q8 block (coalesced reads; the
// block amax is a width-32 shuffle reduction). Same arithmetic as
// quantize_f32_q8_0_block. See the unpack kernel below for why.
template <typename T_src>
static __global__ void ggml_cuda_ar_codec_pack_q8_0_kernel(
        const T_src * src, block_q8_0 * dst, int n_blocks) {
    const int lane      = threadIdx.x % QK8_0;
    const int ib0       = (blockIdx.x * blockDim.x + threadIdx.x) / QK8_0;
    const int nb_stride = (gridDim.x * blockDim.x) / QK8_0;
    for (int ib = ib0; ib < n_blocks; ib += nb_stride) {
        const float x    = ggml_cuda_cast<float>(src[ib * QK8_0 + lane]);
        const float amax = warp_reduce_max<QK8_0>(fabsf(x));
        const float d    = amax / ((1 << 7) - 1);
        const float id   = d ? 1.0f / d : 0.0f;
        dst[ib].qs[lane] = (int8_t) roundf(x * id);
        if (lane == 0) {
            dst[ib].d = d;
        }
    }
}

// Unpack + accumulate: dst = dequant(quant_q8(dst)) + dequant(src). The local
// partial is requantized to q8_0 so both ranks add the same two values and
// end up bit-identical. One lane per element (32 lanes per q8 block, the
// block's amax via a width-32 shuffle reduction): consecutive lanes touch
// consecutive floats, so the 20 MB read-modify-write is coalesced. The
// previous thread-per-block mapping strided each lane 128 B apart; measured
// 2026-09-17 on qwen38-27b-q8-tp it took 0.23 ms per reduce on the other device and
// 1.6 ms on the peer-attached device, and was the critical path of the
// other device's 0.84 ms wait at every AllReduce boundary.
template <typename T_dst>
static __global__ void ggml_cuda_ar_codec_unpack_q8_0_kernel(
        T_dst * dst, const block_q8_0 * src, int n_blocks) {
    const int lane      = threadIdx.x % QK8_0;
    const int ib0       = (blockIdx.x * blockDim.x + threadIdx.x) / QK8_0;
    const int nb_stride = (gridDim.x * blockDim.x) / QK8_0;
    for (int ib = ib0; ib < n_blocks; ib += nb_stride) {
        const int   idx = ib * QK8_0 + lane;
        const float x   = ggml_cuda_cast<float>(dst[idx]);
        const float amax = warp_reduce_max<QK8_0>(fabsf(x));
        // identical arithmetic to quantize_f32_q8_0_block / dequantize_q8_0
        const float d   = amax / ((1 << 7) - 1);
        const float id  = d ? 1.0f / d : 0.0f;
        const float q   = roundf(x * id);
        const half  dh  = d;
        const float local = q * (float) dh;
        const float peer  = (float) src[ib].qs[lane] * (float) src[ib].d;
        dst[idx] = ggml_cuda_cast<T_dst>(local + peer);
    }
}

static int ggml_cuda_ar_codec_grid(int64_t n) {
    const int blocks = (int) ((n + 255) / 256);
    return std::max(1, std::min(blocks, 1024));
}

// Grid cap for the lane-per-element q8_0 codec kernels (256 lanes = 8 q8
// blocks per CTA; CTAs loop). The pack runs on the AR out-stream concurrently
// with the compute stream, so a grid that floods the CUs starves whatever
// compute kernel is running (measured 2026-09-17: an uncapped 20k-CTA pack
// made the peer-attached device's paged attention 1.9 -> 7.2 ms/call). GGML_CUDA_AR_CODEC_GRID
// overrides.
static int ggml_cuda_ar_codec_lane_grid(int64_t ne, bool unpack = false) {
    static const int pack_cap = [] {
        const char * e = std::getenv("GGML_CUDA_AR_CODEC_GRID");
        return e != nullptr && atoi(e) > 0 ? atoi(e) : 512;
    }();
    // Unpack runs on the compute stream AFTER recvd, so it does not starve
    // overlapping GEMM the way pack does (pack cap 512: 2026-09-17, 20k CTAs
    // made the peer-attached device's paged-attn 1.9 -> 7.2 ms). peer-attached quiet-link floor is ~80 us at
    // 256-1024 blocks; 4096 blocks reaches the other device's parity (quiet_link.hip).
    // GGML_CUDA_AR_UNPACK_GRID overrides; 0 = same as pack.
    static const int unpack_cap = [] {
        const char * e = std::getenv("GGML_CUDA_AR_UNPACK_GRID");
        if (e != nullptr && atoi(e) > 0) {
            return atoi(e);
        }
        return pack_cap;
    }();
    const int cap = unpack ? unpack_cap : pack_cap;
    return (int) std::max<int64_t>(1, std::min<int64_t>((ne + 255) / 256, cap));
}

template <typename T_src>
static void ggml_cuda_ar_codec_pack_q8_0(
        const void * src, void * dst, int64_t ne, cudaStream_t stream) {
    const int n_blocks = (int) (ne / QK8_0);
    const int grid = ggml_cuda_ar_codec_lane_grid(ne);
    ggml_cuda_ar_codec_pack_q8_0_kernel<T_src><<<grid, 256, 0, stream>>>(
        static_cast<const T_src *>(src), static_cast<block_q8_0 *>(dst), n_blocks);
    CUDA_CHECK(cudaGetLastError());
}

template <typename T_dst>
static void ggml_cuda_ar_codec_unpack_q8_0(
        void * dst, const void * src, int64_t ne, cudaStream_t stream) {
    const int n_blocks = (int) (ne / QK8_0);
    const int grid = ggml_cuda_ar_codec_lane_grid(ne, /*unpack=*/true);
    ggml_cuda_ar_codec_unpack_q8_0_kernel<T_dst><<<grid, 256, 0, stream>>>(
        static_cast<T_dst *>(dst), static_cast<const block_q8_0 *>(src), n_blocks);
    CUDA_CHECK(cudaGetLastError());
}

static void ggml_cuda_ar_codec_pack_bf16(
        const void * src, ggml_type src_type, void * dst, int64_t ne, cudaStream_t stream) {
    if (src_type == GGML_TYPE_BF16) {
        CUDA_CHECK(cudaMemcpyAsync(dst, src, (size_t) ne * sizeof(nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    } else {
        to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(src_type);
        to_bf16(src, static_cast<nv_bfloat16 *>(dst), ne, stream);
        CUDA_CHECK(cudaGetLastError());
    }
}

static void ggml_cuda_ar_codec_pack_f16(
        const void * src, ggml_type src_type, void * dst, int64_t ne, cudaStream_t stream) {
    if (src_type == GGML_TYPE_F16) {
        CUDA_CHECK(cudaMemcpyAsync(dst, src, (size_t) ne * sizeof(half), cudaMemcpyDeviceToDevice, stream));
    } else {
        to_fp16_cuda_t to_fp16 = ggml_get_to_fp16_cuda(src_type);
        to_fp16(src, static_cast<half *>(dst), ne, stream);
        CUDA_CHECK(cudaGetLastError());
    }
}

static void ggml_cuda_ar_codec_pack_f32(
        const void * src, ggml_type src_type, void * dst, int64_t ne, cudaStream_t stream) {
    if (src_type == GGML_TYPE_F32) {
        CUDA_CHECK(cudaMemcpyAsync(dst, src, (size_t) ne * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    } else {
        to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(src_type);
        to_fp32(src, static_cast<float *>(dst), ne, stream);
        CUDA_CHECK(cudaGetLastError());
    }
}

static void ggml_cuda_ar_codec_pack_q8_0_dispatch(
        const void * src, ggml_type src_type, void * dst, int64_t ne, cudaStream_t stream) {
    switch (src_type) {
        case GGML_TYPE_F32:  ggml_cuda_ar_codec_pack_q8_0<float>(src, dst, ne, stream); break;
        case GGML_TYPE_F16:  ggml_cuda_ar_codec_pack_q8_0<half>(src, dst, ne, stream); break;
        case GGML_TYPE_BF16: ggml_cuda_ar_codec_pack_q8_0<nv_bfloat16>(src, dst, ne, stream); break;
        default: GGML_ABORT("AllReduce q8_0 pack: unsupported source type %d", (int) src_type);
    }
}

static void ggml_cuda_ar_codec_unpack_bf16(
        void * dst, ggml_type dst_type, const void * src, int64_t ne, cudaStream_t stream) {
    switch (dst_type) {
        case GGML_TYPE_F32:  ggml_cuda_ar_dx_add<float, nv_bfloat16>(static_cast<float *>(dst), static_cast<const nv_bfloat16 *>(src), ne, stream); break;
        case GGML_TYPE_F16:  ggml_cuda_ar_dx_add<half, nv_bfloat16>(static_cast<half *>(dst), static_cast<const nv_bfloat16 *>(src), ne, stream); break;
        case GGML_TYPE_BF16: ggml_cuda_ar_dx_add<nv_bfloat16, nv_bfloat16>(static_cast<nv_bfloat16 *>(dst), static_cast<const nv_bfloat16 *>(src), ne, stream); break;
        default: GGML_ABORT("AllReduce bf16 unpack: unsupported destination type %d", (int) dst_type);
    }
}

static void ggml_cuda_ar_codec_unpack_f16(
        void * dst, ggml_type dst_type, const void * src, int64_t ne, cudaStream_t stream) {
    switch (dst_type) {
        case GGML_TYPE_F32:  ggml_cuda_ar_dx_add<float, half>(static_cast<float *>(dst), static_cast<const half *>(src), ne, stream); break;
        case GGML_TYPE_F16:  ggml_cuda_ar_dx_add<half, half>(static_cast<half *>(dst), static_cast<const half *>(src), ne, stream); break;
        case GGML_TYPE_BF16: ggml_cuda_ar_dx_add<nv_bfloat16, half>(static_cast<nv_bfloat16 *>(dst), static_cast<const half *>(src), ne, stream); break;
        default: GGML_ABORT("AllReduce f16 unpack: unsupported destination type %d", (int) dst_type);
    }
}

static void ggml_cuda_ar_codec_unpack_f32(
        void * dst, ggml_type dst_type, const void * src, int64_t ne, cudaStream_t stream) {
    switch (dst_type) {
        case GGML_TYPE_F32:  ggml_cuda_ar_dx_add<float, float>(static_cast<float *>(dst), static_cast<const float *>(src), ne, stream); break;
        case GGML_TYPE_F16:  ggml_cuda_ar_dx_add<half, float>(static_cast<half *>(dst), static_cast<const float *>(src), ne, stream); break;
        case GGML_TYPE_BF16: ggml_cuda_ar_dx_add<nv_bfloat16, float>(static_cast<nv_bfloat16 *>(dst), static_cast<const float *>(src), ne, stream); break;
        default: GGML_ABORT("AllReduce f32 unpack: unsupported destination type %d", (int) dst_type);
    }
}

static void ggml_cuda_ar_codec_unpack_q8_0_dispatch(
        void * dst, ggml_type dst_type, const void * src, int64_t ne, cudaStream_t stream) {
    switch (dst_type) {
        case GGML_TYPE_F32:  ggml_cuda_ar_codec_unpack_q8_0<float>(dst, src, ne, stream); break;
        case GGML_TYPE_F16:  ggml_cuda_ar_codec_unpack_q8_0<half>(dst, src, ne, stream); break;
        case GGML_TYPE_BF16: ggml_cuda_ar_codec_unpack_q8_0<nv_bfloat16>(dst, src, ne, stream); break;
        default: GGML_ABORT("AllReduce q8_0 unpack: unsupported destination type %d", (int) dst_type);
    }
}


// ---- ml8-k pack / unpack-accumulate ---------------------------------------
// Same rank-symmetric contract as q8_0: the LOCAL partial is re-quantized here
// before summing, so both ranks add two rounded values and produce bit-identical
// sums. Leaving the local side unrounded would be more accurate per rank and
// would make the two ranks disagree.
#define GGML_CUDA_AR_ML8_DEF(K)                                                                   \
template <typename T_src>                                                                          \
static __global__ void ggml_cuda_ar_codec_pack_ml8_##K##_kernel(                                   \
        const T_src * src, block_ml8_##K##_wire * dst, int n_blocks) {                             \
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;                                         \
    const int nt  = gridDim.x * blockDim.x;                                                        \
    for (int ib = tid; ib < n_blocks; ib += nt) {                                                  \
        float v[QK_ML8_WIRE];                                                                      \
        for (int j = 0; j < QK_ML8_WIRE; ++j) {                                                    \
            v[j] = ggml_cuda_cast<float>(src[ib * QK_ML8_WIRE + j]);                               \
        }                                                                                          \
        ml8_##K##_quantize(v, &dst[ib]);                                                           \
    }                                                                                              \
}                                                                                                  \
template <typename T_dst>                                                                          \
static __global__ void ggml_cuda_ar_codec_unpack_ml8_##K##_kernel(                                 \
        T_dst * dst, const block_ml8_##K##_wire * src, int n_blocks) {                             \
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;                                         \
    const int nt  = gridDim.x * blockDim.x;                                                        \
    for (int ib = tid; ib < n_blocks; ib += nt) {                                                  \
        float v[QK_ML8_WIRE];                                                                      \
        for (int j = 0; j < QK_ML8_WIRE; ++j) {                                                    \
            v[j] = ggml_cuda_cast<float>(dst[ib * QK_ML8_WIRE + j]);                               \
        }                                                                                          \
        block_ml8_##K##_wire local;                                                                \
        ml8_##K##_quantize(v, &local);                                                             \
        float lv[QK_ML8_WIRE];                                                                     \
        float pv[QK_ML8_WIRE];                                                                     \
        ml8_##K##_dequantize(&local,   lv);                                                        \
        ml8_##K##_dequantize(&src[ib], pv);                                                        \
        for (int j = 0; j < QK_ML8_WIRE; ++j) {                                                    \
            dst[ib * QK_ML8_WIRE + j] = ggml_cuda_cast<T_dst>(lv[j] + pv[j]);                      \
        }                                                                                          \
    }                                                                                              \
}                                                                                                  \
template <typename T_src>                                                                          \
static void ggml_cuda_ar_codec_pack_ml8_##K(                                                       \
        const void * src, void * dst, int64_t ne, cudaStream_t stream) {                           \
    const int nb = (int) (ne / QK_ML8_WIRE);                                                       \
    ggml_cuda_ar_codec_pack_ml8_##K##_kernel<T_src>                                                \
        <<<ggml_cuda_ar_codec_grid(nb), 256, 0, stream>>>(                                          \
            static_cast<const T_src *>(src), static_cast<block_ml8_##K##_wire *>(dst), nb);        \
    CUDA_CHECK(cudaGetLastError());                                                                \
}                                                                                                  \
template <typename T_dst>                                                                          \
static void ggml_cuda_ar_codec_unpack_ml8_##K(                                                     \
        void * dst, const void * src, int64_t ne, cudaStream_t stream) {                           \
    const int nb = (int) (ne / QK_ML8_WIRE);                                                       \
    ggml_cuda_ar_codec_unpack_ml8_##K##_kernel<T_dst>                                              \
        <<<ggml_cuda_ar_codec_grid(nb), 256, 0, stream>>>(                                          \
            static_cast<T_dst *>(dst), static_cast<const block_ml8_##K##_wire *>(src), nb);        \
    CUDA_CHECK(cudaGetLastError());                                                                \
}                                                                                                  \
static void ggml_cuda_ar_codec_pack_ml8_##K##_dispatch(                                            \
        const void * src, ggml_type src_type, void * dst, int64_t ne, cudaStream_t stream) {       \
    switch (src_type) {                                                                            \
        case GGML_TYPE_F32:  ggml_cuda_ar_codec_pack_ml8_##K<float>(src, dst, ne, stream); break;  \
        case GGML_TYPE_F16:  ggml_cuda_ar_codec_pack_ml8_##K<half>(src, dst, ne, stream); break;   \
        case GGML_TYPE_BF16: ggml_cuda_ar_codec_pack_ml8_##K<nv_bfloat16>(src, dst, ne, stream); break; \
        default: GGML_ABORT("AllReduce ml8-" #K " pack: unsupported source type %d", (int) src_type); \
    }                                                                                              \
}                                                                                                  \
static void ggml_cuda_ar_codec_unpack_ml8_##K##_dispatch(                                          \
        void * dst, ggml_type dst_type, const void * src, int64_t ne, cudaStream_t stream) {       \
    switch (dst_type) {                                                                            \
        case GGML_TYPE_F32:  ggml_cuda_ar_codec_unpack_ml8_##K<float>(dst, src, ne, stream); break; \
        case GGML_TYPE_F16:  ggml_cuda_ar_codec_unpack_ml8_##K<half>(dst, src, ne, stream); break;  \
        case GGML_TYPE_BF16: ggml_cuda_ar_codec_unpack_ml8_##K<nv_bfloat16>(dst, src, ne, stream); break; \
        default: GGML_ABORT("AllReduce ml8-" #K " unpack: unsupported destination type %d", (int) dst_type); \
    }                                                                                              \
}

GGML_CUDA_AR_ML8_DEF(4)
GGML_CUDA_AR_ML8_DEF(5)
GGML_CUDA_AR_ML8_DEF(6)
GGML_CUDA_AR_ML8_DEF(8)

// Host-side entry for the expert wire. The activation is already on the CPU
// when the dispatch op runs, so this uploads a chunk, packs with the same
// kernel the AllReduce uses, and downloads the 18-byte blocks. Chunked so a
// full worker GPU does not have to hold a 160 MB staging buffer.
// Optional host-side timing of one pack (worker instrumentation). Layout must
// match pipe_ml8_pack_timing in src/pipeline/pipe-protocol.h.
struct ggml_cuda_ml8_pack_timing {
    uint64_t ns_lock        = 0;
    uint64_t ns_h2d         = 0;
    uint64_t ns_kernel_sync = 0;
    uint64_t ns_d2h         = 0;
};

static inline uint64_t ggml_cuda_ml8_pack_ns_since(std::chrono::steady_clock::time_point t0) {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - t0).count();
}

// Same work and same calls as ggml_cuda_expert_wire_pack_ml8_4; `timing` (may be
// null) only adds steady_clock reads around them. No extra syncs.
GGML_BACKEND_API bool ggml_cuda_expert_wire_pack_ml8_4_timed(
        const float * src, void * dst, int64_t ne, ggml_cuda_ml8_pack_timing * timing) {
    if (src == nullptr || dst == nullptr || ne <= 0 || (ne % QK_ML8_WIRE) != 0) {
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return false;
    }
    // 1 Mi elements: 4 MB up, about 0.6 MB down. Multiple of the 32-wide block.
    constexpr int64_t k_chunk = 1 << 20;
    struct scratch {
        int            dev    = -1;
        cudaStream_t   stream = nullptr;
        float *        d_src  = nullptr;
        block_ml8_4_wire * d_dst = nullptr;
    };
    static std::mutex mu;
    // One scratch per device: the spine packs on two devices alternately, and a
    // single slot freed/re-created its buffers and stream on every switch.
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    static scratch s_dev[GGML_CUDA_MAX_DEVICES];
    scratch & s = s_dev[dev];
    const auto t_lock0 = timing != nullptr ? std::chrono::steady_clock::now()
                                           : std::chrono::steady_clock::time_point();
    std::lock_guard<std::mutex> lock(mu);
    if (timing != nullptr) {
        timing->ns_lock += ggml_cuda_ml8_pack_ns_since(t_lock0);
    }
    if (s.stream == nullptr || s.dev != dev) {
        if (s.d_src != nullptr) { cudaFree(s.d_src); s.d_src = nullptr; }
        if (s.d_dst != nullptr) { cudaFree(s.d_dst); s.d_dst = nullptr; }
        if (s.stream != nullptr) { cudaStreamDestroy(s.stream); s.stream = nullptr; }
        CUDA_CHECK(cudaSetDevice(dev));
        if (cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking) != cudaSuccess) {
            return false;
        }
        const int64_t nb_cap = k_chunk / QK_ML8_WIRE;
        if (cudaMalloc(&s.d_src, k_chunk * sizeof(float)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&s.d_dst), nb_cap * sizeof(block_ml8_4_wire)) != cudaSuccess) {
            if (s.d_src != nullptr) { cudaFree(s.d_src); s.d_src = nullptr; }
            if (s.d_dst != nullptr) { cudaFree(s.d_dst); s.d_dst = nullptr; }
            cudaStreamDestroy(s.stream);
            s.stream = nullptr;
            return false;
        }
        s.dev = dev;
        std::fprintf(stderr, "pipe: ml8_4 wire pack on GPU device %d\n", dev);
    }
    auto * out = static_cast<block_ml8_4_wire *>(dst);
    for (int64_t off = 0; off < ne; off += k_chunk) {
        const int64_t n = std::min(k_chunk, ne - off);
        const int64_t nb = n / QK_ML8_WIRE;
        const auto t_h2d = timing != nullptr ? std::chrono::steady_clock::now()
                                             : std::chrono::steady_clock::time_point();
        if (cudaMemcpyAsync(s.d_src, src + off, n * sizeof(float), cudaMemcpyHostToDevice, s.stream) != cudaSuccess) {
            return false;
        }
        if (timing != nullptr) {
            timing->ns_h2d += ggml_cuda_ml8_pack_ns_since(t_h2d);
        }
        const auto t_kern = timing != nullptr ? std::chrono::steady_clock::now()
                                              : std::chrono::steady_clock::time_point();
        ggml_cuda_ar_codec_pack_ml8_4<float>(s.d_src, s.d_dst, n, s.stream);
        if (timing != nullptr) {
            timing->ns_kernel_sync += ggml_cuda_ml8_pack_ns_since(t_kern);
        }
        const auto t_d2h = timing != nullptr ? std::chrono::steady_clock::now()
                                             : std::chrono::steady_clock::time_point();
        if (cudaMemcpyAsync(out + (off / QK_ML8_WIRE), s.d_dst, nb * sizeof(block_ml8_4_wire),
                            cudaMemcpyDeviceToHost, s.stream) != cudaSuccess) {
            return false;
        }
        if (timing != nullptr) {
            timing->ns_d2h += ggml_cuda_ml8_pack_ns_since(t_d2h);
        }
    }
    const auto t_sync = timing != nullptr ? std::chrono::steady_clock::now()
                                          : std::chrono::steady_clock::time_point();
    const bool ok = cudaStreamSynchronize(s.stream) == cudaSuccess;
    if (timing != nullptr) {
        timing->ns_kernel_sync += ggml_cuda_ml8_pack_ns_since(t_sync);
    }
    return ok;
}

GGML_BACKEND_API bool ggml_cuda_expert_wire_pack_ml8_4(const float * src, void * dst, int64_t ne) {
    return ggml_cuda_expert_wire_pack_ml8_4_timed(src, dst, ne, nullptr);
}

// GGML_OP_ML8_WIRE_PACK (WP_ISSUE_GPU_PACK): the same ml8_4 pack kernel as the two expert-pack paths above, run
// in-graph on `stream` over the whole [n_values] activation matrix. Blocks are independent 32-value groups and the
// matrix is row-major with n_embd % 32 == 0, so this yields the same bytes as the per-chunk host-driven pack.
void ggml_cuda_ml8_wire_pack_async(const float * d_src, void * d_dst, int64_t ne, cudaStream_t stream) {
    ggml_cuda_ar_codec_pack_ml8_4<float>(d_src, d_dst, ne, stream);
}

// GGML_OP_ML8_WIRE_PACK, bf16 mode (WP_EXPERT_WIRE=bf16): the same bits as ggml_compute_fp32_to_bf16() in
// ggml-impl.h, which is what the CPU encoder (pipe_expert_wire_pack_matrix -> ggml_fp32_to_bf16_row) writes:
// round to nearest even on the upper 16 bits, NaN forced quiet (| 64). Grid-stride, so any ne fits the grid cap.
static __global__ void ggml_cuda_wire_pack_bf16_kernel(const float * __restrict__ src, uint16_t * __restrict__ dst,
                                                       int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x) {
        const uint32_t u = __float_as_uint(src[i]);
        uint16_t h;
        if ((u & 0x7fffffffu) > 0x7f800000u) {
            h = (uint16_t) ((u >> 16) | 64u);
        } else {
            h = (uint16_t) ((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
        }
        dst[i] = h;
    }
}

void ggml_cuda_bf16_wire_pack_async(const float * d_src, void * d_dst, int64_t ne, cudaStream_t stream) {
    if (ne <= 0) {
        return;
    }
    const int blocks = (int) std::min<int64_t>((ne + 255) / 256, 1024);
    ggml_cuda_wire_pack_bf16_kernel<<<blocks, 256, 0, stream>>>(d_src, static_cast<uint16_t *>(d_dst), ne);
}

// src is already a device pointer (the worker's result tensor). One kernel,
// then a download of the packed blocks. No upload of the float partial.
extern "C" GGML_BACKEND_API bool ggml_cuda_expert_wire_pack_ml8_4_device(const float * src, void * dst, int64_t ne) {
    if (src == nullptr || dst == nullptr || ne <= 0 || (ne % QK_ML8_WIRE) != 0) {
        return false;
    }
#if defined(GGML_USE_HIP)
    hipPointerAttribute_t attr;
    if (hipPointerGetAttributes(&attr, src) != hipSuccess || attr.type != hipMemoryTypeDevice) {
        return false;
    }
#else
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, src) != cudaSuccess || attr.type != cudaMemoryTypeDevice) {
        return false;
    }
#endif
    const int dev = attr.device;
    constexpr int64_t k_chunk = 1 << 20;
    struct scratch {
        int                dev    = -1;
        cudaStream_t       stream = nullptr;
        block_ml8_4_wire * d_dst  = nullptr;
    };
    static std::mutex mu;
    // One scratch per device: the spine packs on two devices alternately, and a
    // single slot freed/re-created its buffers and stream on every switch.
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    static scratch s_dev[GGML_CUDA_MAX_DEVICES];
    scratch & s = s_dev[dev];
    std::lock_guard<std::mutex> lock(mu);
    if (s.stream == nullptr || s.dev != dev) {
        if (s.d_dst != nullptr) { cudaFree(s.d_dst); s.d_dst = nullptr; }
        if (s.stream != nullptr) { cudaStreamDestroy(s.stream); s.stream = nullptr; }
        CUDA_CHECK(cudaSetDevice(dev));
        if (cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking) != cudaSuccess) {
            return false;
        }
        const int64_t nb_cap = k_chunk / QK_ML8_WIRE;
        if (cudaMalloc(reinterpret_cast<void **>(&s.d_dst), nb_cap * sizeof(block_ml8_4_wire)) != cudaSuccess) {
            cudaStreamDestroy(s.stream);
            s.stream = nullptr;
            return false;
        }
        s.dev = dev;
        std::fprintf(stderr, "pipe: ml8_4 partial pack from GPU device %d\n", dev);
    }
    auto * out = static_cast<block_ml8_4_wire *>(dst);
    for (int64_t off = 0; off < ne; off += k_chunk) {
        const int64_t n = std::min(k_chunk, ne - off);
        const int64_t nb = n / QK_ML8_WIRE;
        ggml_cuda_ar_codec_pack_ml8_4<float>(src + off, s.d_dst, n, s.stream);
        if (cudaMemcpyAsync(out + (off / QK_ML8_WIRE), s.d_dst, nb * sizeof(block_ml8_4_wire),
                            cudaMemcpyDeviceToHost, s.stream) != cudaSuccess) {
            return false;
        }
    }
    return cudaStreamSynchronize(s.stream) == cudaSuccess;
}

// Device-side f32 -> bf16 bits, identical to ggml_compute_fp32_to_bf16 (ggml-impl.h):
// NaN -> (bits >> 16) | 64, otherwise round-to-nearest-even.
static __device__ __forceinline__ uint16_t ggml_cuda_expert_result_f32_to_bf16_bits(float f) {
    const uint32_t bits = __float_as_uint(f);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return (uint16_t) ((bits >> 16) | 64u);
    }
    return (uint16_t) ((bits + (0x7fffu + ((bits >> 16) & 1u))) >> 16);
}

static __global__ void ggml_cuda_expert_result_bf16_kernel(const float * __restrict__ src, uint16_t * __restrict__ dst, int64_t n) {
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        dst[i] = ggml_cuda_expert_result_f32_to_bf16_bits(src[i]);
    }
}

// src is device f32 (the worker's result tensor). Converts to bf16 bits on the device and
// downloads only the 2-byte values into h_dst (pinned or pageable host memory). Same
// scratch/stream/mutex structure as ggml_cuda_expert_wire_pack_ml8_4_device. False on any
// failure; the caller then falls back to the f32 readback.
extern "C" GGML_BACKEND_API bool ggml_cuda_expert_result_bf16_device(const float * d_src, uint16_t * h_dst, int64_t ne) {
    if (d_src == nullptr || h_dst == nullptr || ne <= 0) {
        return false;
    }
#if defined(GGML_USE_HIP)
    hipPointerAttribute_t attr;
    if (hipPointerGetAttributes(&attr, d_src) != hipSuccess || attr.type != hipMemoryTypeDevice) {
        return false;
    }
#else
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, d_src) != cudaSuccess || attr.type != cudaMemoryTypeDevice) {
        return false;
    }
#endif
    const int dev = attr.device;
    constexpr int64_t k_chunk = 1 << 20;
    constexpr int     k_threads = 256;
    constexpr int64_t k_max_blocks = 1024;
    struct scratch {
        int          dev    = -1;
        cudaStream_t stream = nullptr;
        uint16_t *   d_dst  = nullptr;
    };
    static std::mutex mu;
    if (dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    static scratch s_dev[GGML_CUDA_MAX_DEVICES];
    scratch & s = s_dev[dev];
    std::lock_guard<std::mutex> lock(mu);
    if (s.stream == nullptr || s.dev != dev) {
        if (s.d_dst != nullptr) { cudaFree(s.d_dst); s.d_dst = nullptr; }
        if (s.stream != nullptr) { cudaStreamDestroy(s.stream); s.stream = nullptr; }
        CUDA_CHECK(cudaSetDevice(dev));
        if (cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking) != cudaSuccess) {
            return false;
        }
        if (cudaMalloc(reinterpret_cast<void **>(&s.d_dst), k_chunk * sizeof(uint16_t)) != cudaSuccess) {
            cudaStreamDestroy(s.stream);
            s.stream = nullptr;
            return false;
        }
        s.dev = dev;
    }
    for (int64_t off = 0; off < ne; off += k_chunk) {
        const int64_t n = std::min(k_chunk, ne - off);
        const int64_t blocks = std::min(k_max_blocks, (n + k_threads - 1) / k_threads);
        ggml_cuda_expert_result_bf16_kernel<<<(unsigned int) blocks, k_threads, 0, s.stream>>>(
            d_src + off, s.d_dst, n);
        if (cudaGetLastError() != cudaSuccess) {
            return false;
        }
        if (cudaMemcpyAsync(h_dst + off, s.d_dst, n * sizeof(uint16_t),
                            cudaMemcpyDeviceToHost, s.stream) != cudaSuccess) {
            return false;
        }
    }
    return cudaStreamSynchronize(s.stream) == cudaSuccess;
}

// ---------------------------------------------------------------------------
// Plain ml8-4 dequant for the expert dispatch spine (WP_EXPERT_WIRE_GPU_UNPACK).
//
// This is NOT ggml_cuda_ar_codec_unpack_ml8_4_dispatch above: that one is
// typed ggml_cuda_ar_unpack_accumulate_fn and implements the AllReduce
// ring-reduce contract `dst = dequant(quantize(dst)) + dequant(src)` -- it
// RE-QUANTIZES whatever is already in dst before adding, which is correct
// there because dst is a running value both ranks re-round identically every
// step, but is NOT a plain dequant: re-quantizing an arbitrary float (e.g. a
// worker's already-dequantized partial) is not guaranteed to round-trip, so
// reusing it here would silently corrupt every fold after the first one. The
// spine has no "local" value to fold against symmetrically -- it just needs
// dst = dequant(worker_A) [+= dequant(worker_B) ...], so this kernel calls the
// SAME ml8_4_dequantize() device function (allreduce-ml8.cuh) used inside
// that macro, with no requantize step, no other new device math.
static __global__ void ggml_cuda_expert_wire_unpack_ml8_4_kernel(
        const block_ml8_4_wire * src, float * dst, int n_blocks, bool accumulate) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt  = gridDim.x * blockDim.x;
    for (int ib = tid; ib < n_blocks; ib += nt) {
        float v[QK_ML8_WIRE];
        ml8_4_dequantize(&src[ib], v);
        float * out = &dst[ib * QK_ML8_WIRE];
        if (accumulate) {
            for (int j = 0; j < QK_ML8_WIRE; ++j) {
                out[j] += v[j];
            }
        } else {
            for (int j = 0; j < QK_ML8_WIRE; ++j) {
                out[j] = v[j];
            }
        }
    }
}

// Host side: fold one worker's packed ml8_4 partial (host bytes) into a
// persistent device f32 accumulator, growing it (never shrinking) to fit the
// largest `ne` seen so far, on a dedicated stream separate from the graph's
// compute stream. accumulate=false (re)starts the accumulator at this
// partial's dequant; accumulate=true adds into whatever is already there.
// Async: no host sync here on purpose (the caller may fold several workers
// back to back); call ggml_cuda_expert_wire_unpack_ml8_4_download() once, at
// the end, to sync and pull the f32 result back to the host.
//
// The custom op this feeds (pipe-expert-dispatch-graph.cpp) runs on the CPU
// backend BETWEEN graph splits, i.e. never inside a captured HIP-graph replay
// region, so an eventual host sync in the download call below is safe here --
// it would not be inside GGML_HIP_GRAPHS=1 capture.
namespace {
struct expert_unpack_scratch {
    int                dev      = -1;
    cudaStream_t       stream   = nullptr;
    block_ml8_4_wire * d_src    = nullptr;
    float *            d_acc    = nullptr;
    int64_t            cap      = 0; // elements the buffers are sized for
};
std::mutex             g_expert_unpack_mu;
expert_unpack_scratch  g_expert_unpack_scratch;
} // namespace

// Switches the raw HIP device to `device` (physical ordinal, -1 = keep current) and restores the previous one on
// scope exit. No-op when the device already matches, so the default path is unchanged.
namespace {
struct expert_unpack_device_guard {
    int prev = -1;
    explicit expert_unpack_device_guard(int device) {
        if (cudaGetDevice(&prev) != cudaSuccess) {
            prev = -1;
        }
        if (device >= 0 && device != prev) {
            (void) cudaSetDevice(device);
        } else {
            prev = -1;   // nothing to restore
        }
    }
    ~expert_unpack_device_guard() {
        if (prev >= 0) {
            (void) cudaSetDevice(prev);
        }
    }
};
} // namespace

// device: physical HIP ordinal the dequant runs on (the expert-dequant device). -1 = the calling thread's current device.
extern "C" GGML_BACKEND_API bool ggml_cuda_expert_wire_unpack_ml8_4_fold_on(
        int device, const uint8_t * packed, int64_t ne, bool accumulate) {
    if (packed == nullptr || ne <= 0 || (ne % QK_ML8_WIRE) != 0) {
        return false;
    }
    expert_unpack_device_guard guard(device);
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_expert_unpack_mu);
    expert_unpack_scratch & s = g_expert_unpack_scratch;
    if (s.stream == nullptr || s.dev != dev) {
        if (s.d_src != nullptr) { cudaFree(s.d_src); s.d_src = nullptr; }
        if (s.d_acc != nullptr) { cudaFree(s.d_acc); s.d_acc = nullptr; }
        if (s.stream != nullptr) { cudaStreamDestroy(s.stream); s.stream = nullptr; }
        s.cap = 0;
        CUDA_CHECK(cudaSetDevice(dev));
        if (cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking) != cudaSuccess) {
            return false;
        }
        s.dev = dev;
    }
    if (ne > s.cap) {
        // Grow-only, bucketed: round up so a run that oscillates near a
        // boundary (e.g. ragged last chunk) does not reallocate every call.
        const int64_t bucket = 1 << 20; // 1 Mi elements, same bucket as the pack path
        const int64_t new_cap = ((ne + bucket - 1) / bucket) * bucket;
        block_ml8_4_wire * new_src = nullptr;
        float *            new_acc = nullptr;
        if (cudaMalloc(reinterpret_cast<void **>(&new_src),
                       (new_cap / QK_ML8_WIRE) * sizeof(block_ml8_4_wire)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&new_acc), new_cap * sizeof(float)) != cudaSuccess) {
            if (new_src != nullptr) { cudaFree(new_src); }
            if (new_acc != nullptr) { cudaFree(new_acc); }
            return false;
        }
        if (s.d_src != nullptr) { cudaFree(s.d_src); }
        if (s.d_acc != nullptr) { cudaFree(s.d_acc); }
        s.d_src = new_src;
        s.d_acc = new_acc;
        s.cap   = new_cap;
        std::fprintf(stderr, "pipe: ml8_4 spine unpack scratch grown to %lld elements on device %d\n",
                     (long long) new_cap, dev);
    }
    const int64_t nb = ne / QK_ML8_WIRE;
    if (cudaMemcpyAsync(s.d_src, packed, (size_t) nb * sizeof(block_ml8_4_wire),
                        cudaMemcpyHostToDevice, s.stream) != cudaSuccess) {
        return false;
    }
    ggml_cuda_expert_wire_unpack_ml8_4_kernel<<<ggml_cuda_ar_codec_grid((int) nb), 256, 0, s.stream>>>(
        s.d_src, s.d_acc, (int) nb, accumulate);
    return cudaGetLastError() == cudaSuccess;
}

// Legacy entry point: dequant on the calling thread's current device.
extern "C" GGML_BACKEND_API bool ggml_cuda_expert_wire_unpack_ml8_4_fold(
        const uint8_t * packed, int64_t ne, bool accumulate) {
    return ggml_cuda_expert_wire_unpack_ml8_4_fold_on(-1, packed, ne, accumulate);
}

// Sync the dedicated stream and D2H the first `ne` elements of the
// accumulator into `dst` (host). Must follow one or more _fold() calls with
// the same `ne`.
extern "C" GGML_BACKEND_API bool ggml_cuda_expert_wire_unpack_ml8_4_download(float * dst, int64_t ne) {
    if (dst == nullptr || ne <= 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_expert_unpack_mu);
    expert_unpack_scratch & s = g_expert_unpack_scratch;
    if (s.stream == nullptr || ne > s.cap) {
        return false;
    }
    // the stream and accumulator belong to s.dev: run the D2H there, whatever device the caller has current
    expert_unpack_device_guard guard(s.dev);
    if (cudaMemcpyAsync(dst, s.d_acc, (size_t) ne * sizeof(float),
                        cudaMemcpyDeviceToHost, s.stream) != cudaSuccess) {
        return false;
    }
    return cudaStreamSynchronize(s.stream) == cudaSuccess;
}


// Worker side of the same wire (WP_WORKER_WIRE_GPU_UNPACK): the request's packed ml8_4 activation goes up
// as-is and is dequantized straight into the expert graph's f32 input tensor, on the backend's compute stream
// so it orders with the previous graph that still reads the input and with the one that reads it next.
// pad_bytes after the ne values are zeroed (the io_cols padding columns). packed may be pageable: the
// pageable H2D stages synchronously, so the caller's bytes are free once this returns.
extern "C" GGML_BACKEND_API bool ggml_backend_cuda_expert_wire_unpack_ml8_4_to(
        ggml_backend_t backend, const void * packed, float * dst, int64_t ne, size_t pad_bytes) {
    if (backend == nullptr || packed == nullptr || dst == nullptr || ne <= 0 || (ne % QK_ML8_WIRE) != 0) {
        return false;
    }
    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    struct scratch {
        block_ml8_4_wire * d_src = nullptr;
        int64_t            cap   = 0;   // blocks
    };
    static std::mutex mu;
    static scratch    s_dev[GGML_CUDA_MAX_DEVICES];
    if (cuda_ctx->device < 0 || cuda_ctx->device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mu);
    scratch & s = s_dev[cuda_ctx->device];
    ggml_cuda_set_device(cuda_ctx->device);
    cudaStream_t stream = cuda_ctx->stream();
    const int64_t nb = ne / QK_ML8_WIRE;
    if (nb > s.cap) {
        const int64_t bucket  = 1 << 15;   // 1 Mi values
        const int64_t new_cap = ((nb + bucket - 1) / bucket) * bucket;
        block_ml8_4_wire * fresh = nullptr;
        // the old scratch may still feed a queued kernel on this stream
        if (cudaStreamSynchronize(stream) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void **>(&fresh), (size_t) new_cap * sizeof(block_ml8_4_wire)) != cudaSuccess) {
            return false;
        }
        if (s.d_src != nullptr) { cudaFree(s.d_src); }
        s.d_src = fresh;
        s.cap   = new_cap;
    }
    if (cudaMemcpyAsync(s.d_src, packed, (size_t) nb * sizeof(block_ml8_4_wire), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return false;
    }
    ggml_cuda_expert_wire_unpack_ml8_4_kernel<<<ggml_cuda_ar_codec_grid((int) nb), 256, 0, stream>>>(
        s.d_src, dst, (int) nb, false);
    if (pad_bytes > 0 && cudaMemsetAsync(dst + ne, 0, pad_bytes, stream) != cudaSuccess) {
        return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

// WP_WORKER_CHUNK_PIPELINE helpers (expert worker only). Everything below either enqueues on the backend's
// COMPUTE stream or records/waits on an event; none of them synchronizes the stream.

// Enqueue on the backend's compute stream: ml8_4 pack of the ne device f32 values at d_src into d_scratch
// (device, >= ne/32*18 bytes), then D2H of the packed blocks into h_dst (pinned host, >= ne/32*18 bytes),
// then record done_event (nullable) after the copy. Stream order makes later work on the same backend
// wait for the pack and copy; the host must wait on done_event before reading h_dst.
extern "C" GGML_BACKEND_API bool ggml_cuda_expert_wire_pack_ml8_4_enqueue(
        ggml_backend_t backend, const float * d_src, void * d_scratch, void * h_dst, int64_t ne, void * done_event) {
    if (backend == nullptr || d_src == nullptr || d_scratch == nullptr || h_dst == nullptr ||
            ne <= 0 || (ne % QK_ML8_WIRE) != 0) {
        return false;
    }
    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    if (cuda_ctx->device < 0 || cuda_ctx->device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    ggml_cuda_set_device(cuda_ctx->device);
    cudaStream_t stream = cuda_ctx->stream();
    const int64_t nb = ne / QK_ML8_WIRE;
    auto * d_blocks = static_cast<block_ml8_4_wire *>(d_scratch);
    ggml_cuda_ar_codec_pack_ml8_4<float>(d_src, d_blocks, ne, stream);
    if (cudaMemcpyAsync(h_dst, d_blocks, (size_t) nb * sizeof(block_ml8_4_wire),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        return false;
    }
    if (done_event != nullptr && cudaEventRecord(static_cast<cudaEvent_t>(done_event), stream) != cudaSuccess) {
        return false;
    }
    return true;
}

// WP_WORKER_FUSED_DECODE, non-zero-copy result: D2H of the packed blocks the fused combine kernel wrote into device
// scratch, then record done_event. (Same copy and event as the tail of ggml_cuda_expert_wire_pack_ml8_4_enqueue.)
extern "C" GGML_BACKEND_API bool ggml_cuda_expert_wire_d2h_enqueue(
        ggml_backend_t backend, const void * d_src, void * h_dst, size_t nbytes, void * done_event) {
    if (backend == nullptr || d_src == nullptr || h_dst == nullptr || nbytes == 0) {
        return false;
    }
    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    if (cuda_ctx->device < 0 || cuda_ctx->device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    ggml_cuda_set_device(cuda_ctx->device);
    cudaStream_t stream = cuda_ctx->stream();
    if (cudaMemcpyAsync(h_dst, d_src, nbytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        return false;
    }
    if (done_event != nullptr && cudaEventRecord(static_cast<cudaEvent_t>(done_event), stream) != cudaSuccess) {
        return false;
    }
    return true;
}

// WP_WORKER_RESULT_ZEROCOPY: single-flag completion for the pack. Written by a 1-thread kernel that is stream-ordered
// after the pack kernel, so the packed bytes are visible in host memory before the flag.
static __global__ void ggml_cuda_expert_wire_flag_kernel(volatile uint32_t * flag, uint32_t value) {
    __threadfence_system();
    *flag = value;
    __threadfence_system();
}

// Zero-copy variant of ggml_cuda_expert_wire_pack_ml8_4_enqueue: the pack kernel writes the blocks directly into
// h_dst_dev (device-visible address of pinned host memory, see ggml_backend_cuda_wp_host_dev_ptr), so there is no
// device scratch, no D2H copy command and no event. A second tiny kernel then writes `seq` to flag_dev (also pinned).
// The host polls the flag; it must wait until *flag == seq before reading the blocks.
extern "C" GGML_BACKEND_API bool ggml_cuda_expert_wire_pack_ml8_4_enqueue_zc(
        ggml_backend_t backend, const float * d_src, void * h_dst_dev, void * flag_dev, int64_t ne, uint32_t seq) {
    if (backend == nullptr || d_src == nullptr || h_dst_dev == nullptr || flag_dev == nullptr ||
            ne <= 0 || (ne % QK_ML8_WIRE) != 0) {
        return false;
    }
    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    if (cuda_ctx->device < 0 || cuda_ctx->device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    ggml_cuda_set_device(cuda_ctx->device);
    cudaStream_t stream = cuda_ctx->stream();
    ggml_cuda_ar_codec_pack_ml8_4<float>(d_src, static_cast<block_ml8_4_wire *>(h_dst_dev), ne, stream);
    ggml_cuda_expert_wire_flag_kernel<<<1, 1, 0, stream>>>(static_cast<volatile uint32_t *>(flag_dev), seq);
    return cudaGetLastError() == cudaSuccess;
}

// Host spin on an event: cudaEventQuery loop instead of cudaEventSynchronize (which parks the thread in the runtime and
// pays a wakeup). After spin_ns without completion it falls back to the blocking wait, so a stuck GPU does not burn a core.
extern "C" GGML_BACKEND_API bool ggml_backend_cuda_pipe_event_wait_spin(void * ev, uint64_t spin_ns) {
    if (ev == nullptr) {
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        const cudaError_t err = cudaEventQuery(static_cast<cudaEvent_t>(ev));
        if (err == cudaSuccess) {
            return true;
        }
        if (err != cudaErrorNotReady) {
            (void) cudaGetLastError();
            return false;
        }
        if ((uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0).count() > spin_ns) {
            break;
        }
    }
    return cudaEventSynchronize(static_cast<cudaEvent_t>(ev)) == cudaSuccess;
}

// Event handles for the pipeline. Created with timing disabled; freed by the caller.
extern "C" GGML_BACKEND_API void * ggml_backend_cuda_pipe_event_new(void) {
    cudaEvent_t ev = nullptr;
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
        return nullptr;
    }
    return ev;
}

extern "C" GGML_BACKEND_API void ggml_backend_cuda_pipe_event_free(void * ev) {
    if (ev != nullptr) {
        cudaEventDestroy(static_cast<cudaEvent_t>(ev));
    }
}

// Record ev on the backend's compute stream (completes when all work enqueued so far on it has run).
extern "C" GGML_BACKEND_API bool ggml_backend_cuda_pipe_event_record(ggml_backend_t backend, void * ev) {
    if (backend == nullptr || ev == nullptr) {
        return false;
    }
    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    if (cuda_ctx->device < 0 || cuda_ctx->device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    ggml_cuda_set_device(cuda_ctx->device);
    return cudaEventRecord(static_cast<cudaEvent_t>(ev), cuda_ctx->stream()) == cudaSuccess;
}

// Host-side wait for ev (cudaEventSynchronize). Blocks only the calling thread.
extern "C" GGML_BACKEND_API bool ggml_backend_cuda_pipe_event_wait(void * ev) {
    if (ev == nullptr) {
        return false;
    }
    return cudaEventSynchronize(static_cast<cudaEvent_t>(ev)) == cudaSuccess;
}

// ml8-8r: scale-free E4M3. Elementwise, so it needs no block machinery -- and
// rank symmetry still holds because both partials are rounded identically.
template <typename T_src>
static __global__ void ggml_cuda_ar_codec_pack_ml8_8r_kernel(const T_src * src, uint8_t * dst, int64_t ne) {
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nt  = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = tid; i < ne; i += nt) {
        ml8_8r_quantize_elem(ggml_cuda_cast<float>(src[i]), &dst[i]);
    }
}
template <typename T_dst>
static __global__ void ggml_cuda_ar_codec_unpack_ml8_8r_kernel(T_dst * dst, const uint8_t * src, int64_t ne) {
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nt  = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = tid; i < ne; i += nt) {
        const float local = ml8_8r_dequantize_elem(ml8_f32_to_e4m3(ggml_cuda_cast<float>(dst[i])));
        dst[i] = ggml_cuda_cast<T_dst>(local + ml8_8r_dequantize_elem(src[i]));
    }
}
template <typename T_src>
static void ggml_cuda_ar_codec_pack_ml8_8r(const void * src, void * dst, int64_t ne, cudaStream_t stream) {
    ggml_cuda_ar_codec_pack_ml8_8r_kernel<T_src><<<ggml_cuda_ar_codec_grid(ne), 256, 0, stream>>>(
        static_cast<const T_src *>(src), static_cast<uint8_t *>(dst), ne);
    CUDA_CHECK(cudaGetLastError());
}
template <typename T_dst>
static void ggml_cuda_ar_codec_unpack_ml8_8r(void * dst, const void * src, int64_t ne, cudaStream_t stream) {
    ggml_cuda_ar_codec_unpack_ml8_8r_kernel<T_dst><<<ggml_cuda_ar_codec_grid(ne), 256, 0, stream>>>(
        static_cast<T_dst *>(dst), static_cast<const uint8_t *>(src), ne);
    CUDA_CHECK(cudaGetLastError());
}
static void ggml_cuda_ar_codec_pack_ml8_8r_dispatch(const void * src, ggml_type src_type, void * dst, int64_t ne, cudaStream_t stream) {
    switch (src_type) {
        case GGML_TYPE_F32:  ggml_cuda_ar_codec_pack_ml8_8r<float>(src, dst, ne, stream); break;
        case GGML_TYPE_F16:  ggml_cuda_ar_codec_pack_ml8_8r<half>(src, dst, ne, stream); break;
        case GGML_TYPE_BF16: ggml_cuda_ar_codec_pack_ml8_8r<nv_bfloat16>(src, dst, ne, stream); break;
        default: GGML_ABORT("AllReduce ml8-8r pack: unsupported source type %d", (int) src_type);
    }
}
static void ggml_cuda_ar_codec_unpack_ml8_8r_dispatch(void * dst, ggml_type dst_type, const void * src, int64_t ne, cudaStream_t stream) {
    switch (dst_type) {
        case GGML_TYPE_F32:  ggml_cuda_ar_codec_unpack_ml8_8r<float>(dst, src, ne, stream); break;
        case GGML_TYPE_F16:  ggml_cuda_ar_codec_unpack_ml8_8r<half>(dst, src, ne, stream); break;
        case GGML_TYPE_BF16: ggml_cuda_ar_codec_unpack_ml8_8r<nv_bfloat16>(dst, src, ne, stream); break;
        default: GGML_ABORT("AllReduce ml8-8r unpack: unsupported destination type %d", (int) dst_type);
    }
}

static const ggml_cuda_ar_codec GGML_CUDA_AR_CODECS[] = {
    { "bf16",  GGML_TYPE_BF16,  1, sizeof(nv_bfloat16),  ggml_cuda_ar_codec_pack_bf16,           ggml_cuda_ar_codec_unpack_bf16 },
    { "f16",   GGML_TYPE_F16,   1, sizeof(half),          ggml_cuda_ar_codec_pack_f16,            ggml_cuda_ar_codec_unpack_f16  },
    { "f32",   GGML_TYPE_F32,   1, sizeof(float),         ggml_cuda_ar_codec_pack_f32,            ggml_cuda_ar_codec_unpack_f32  },
    { "q8_0",  GGML_TYPE_Q8_0, QK8_0, sizeof(block_q8_0), ggml_cuda_ar_codec_pack_q8_0_dispatch, ggml_cuda_ar_codec_unpack_q8_0_dispatch },
    // ml8 wire tiers are NOT ggml types -- they exist only on this link and are
    // never serialised. Q4_0/Q5_0/Q8_1 ids are reused as private registry keys so
    // the end() lookup by op->wire_type works; nothing else may pack those ids here.
    { "ml8_4", GGML_TYPE_Q4_0, QK_ML8_WIRE, sizeof(block_ml8_4_wire), ggml_cuda_ar_codec_pack_ml8_4_dispatch, ggml_cuda_ar_codec_unpack_ml8_4_dispatch },
    { "ml8_5", GGML_TYPE_Q5_0, QK_ML8_WIRE, sizeof(block_ml8_5_wire), ggml_cuda_ar_codec_pack_ml8_5_dispatch, ggml_cuda_ar_codec_unpack_ml8_5_dispatch },
    { "ml8_6", GGML_TYPE_Q8_1, QK_ML8_WIRE, sizeof(block_ml8_6_wire), ggml_cuda_ar_codec_pack_ml8_6_dispatch, ggml_cuda_ar_codec_unpack_ml8_6_dispatch },
    { "ml8_8", GGML_TYPE_Q4_1, QK_ML8_WIRE, sizeof(block_ml8_8_wire), ggml_cuda_ar_codec_pack_ml8_8_dispatch, ggml_cuda_ar_codec_unpack_ml8_8_dispatch },
    { "ml8_8r", GGML_TYPE_Q5_1, 1, 1, ggml_cuda_ar_codec_pack_ml8_8r_dispatch, ggml_cuda_ar_codec_unpack_ml8_8r_dispatch },
};

static_assert(sizeof(block_q8_0) == 34, "unexpected q8_0 wire block size");

static const ggml_cuda_ar_codec * ggml_cuda_ar_codec_from_name(const char * name) {
    for (const auto & codec : GGML_CUDA_AR_CODECS) {
        if (std::strcmp(codec.name, name) == 0) {
            return &codec;
        }
    }
    return nullptr;
}

static const ggml_cuda_ar_codec * ggml_cuda_ar_codec_from_type(ggml_type type) {
    for (const auto & codec : GGML_CUDA_AR_CODECS) {
        if (codec.wire_type == type) {
            return &codec;
        }
    }
    return nullptr;
}

// Number of slots in the event / arrival ring.  Two slots is sufficient:
// lockstep guarantees the two GPUs are at most one AR (or chunk) apart, so
// slot[N%2] is always safe to reuse -- peer has already consumed slot[N%2]
// from AR N-2 by the time we get to AR N.  acquire_slot's
// cudaEventSynchronize on ev.ker for both devices makes that consumption
// explicit before we overwrite host_buf[slot] for the new AR.
static constexpr int GGML_CUDA_AR_POOL_SIZE = 8; // was 2: the acquire_slot host wait paced every decode AllReduce (2026-10-22 TP decode probe)
// Replay-safe tokens are uint32 and wrap at 2^32; slot = token % POOL stays consistent
// across the wrap only if POOL divides 2^32, i.e. POOL is a power of two.
static_assert((GGML_CUDA_AR_POOL_SIZE & (GGML_CUDA_AR_POOL_SIZE - 1)) == 0,
              "replay-safe slot = token % POOL requires a power-of-two POOL");
// Replay-safe control block per rank: one seq word, then POOL ack words, each on its own
// ARRIVAL_STRIDE line (GGML_CUDA_AR_REPLAY_SAFE=1 only).
static constexpr size_t GGML_CUDA_AR_CTL_RANK_BYTES = (1 + GGML_CUDA_AR_POOL_SIZE) * GGML_CUDA_AR_ARRIVAL_STRIDE;

// Maximum chunk size (bytes per GPU) handled by one chunked kernel launch.
// Larger tensors are reduced by issuing multiple chunked launches.
static constexpr size_t GGML_CUDA_AR_MAX_BYTES = 1024 * 1024; // 1 MB

// Copy-engine path: largest tensor accepted on this path; sets host_large /
// dev_tmp allocation size.
static constexpr size_t GGML_CUDA_AR_COPY_MAX_BYTES = 32 * 1024 * 1024; // 32 MB

// AR wire size at which the copy-engine path takes over from the chunked-
// kernel path.  Override via GGML_CUDA_AR_COPY_THRESHOLD.
static constexpr size_t GGML_CUDA_AR_COPY_THRESHOLD_DEFAULT = 1024 * 1024; // 1 MB
// Per-call CE chunk-size heuristic: chunk_bytes = clamp(nbytes / 4, MIN, MAX).
// The /4 keeps ~4 chunks in flight at any moment (good D2H/H2D overlap with
// the peer); the clamps cover the cases where nbytes/4 is too small (per-
// memcpy fixed cost dominates) or too large (chunk-level pipelining stalls).
// Env var GGML_CUDA_AR_COPY_CHUNK_BYTES can override with a fixed value.
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MIN = 512 * 1024;       // 512 KB
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MAX = 2 * 1024 * 1024;  // 2 MB
// Absolute floor that an env-var override is allowed to set; this caps the
// per-slot copy-event array.  256 KB -> up to 128 chunks per 32 MB tensor.
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN = 256 * 1024;
static constexpr int GGML_CUDA_AR_COPY_MAX_CHUNKS =
    static_cast<int>((GGML_CUDA_AR_COPY_MAX_BYTES + GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN - 1) /
                    GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN);

struct ggml_cuda_ar_event_slot {
    cudaEvent_t app = nullptr;  // upstream computation complete
    cudaEvent_t cpy[GGML_CUDA_AR_COPY_MAX_CHUNKS] = {};  // copy-engine D2H chunks complete
    cudaEvent_t h2d = nullptr;  // copy-engine H2Ds complete (handoff AR stream -> compute stream)
    cudaEvent_t ker = nullptr;  // AllReduce kernel complete
};

// Mapped pinned host allocation: cudaHostAlloc + cudaHostGetDevicePointer
// in one place, with the host handle preserved for cudaFreeHost.  Used where
// the CPU never touches the buffer -- only the device reads/writes via the
// mapped device pointer.  Required on systems where cudaDevAttrCanUseHost-
// PointerForRegisteredMem is 0 and the host pointer can't be used as a
// device pointer.
//
// HIP: hipHostMalloc's *coherence* is not part of the CUDA API surface and, for
// hipHostMallocDefault, has historically been switchable by environment
// (HIP_HOST_COHERENT).  Buffers that the device polls or writes while the peer
// device concurrently reads them MUST be fine-grained, so we request
// hipHostMallocCoherent explicitly rather than trusting the default.  Buffers
// touched only by the copy engine (SDMA) are left at the default coherence --
// their ordering comes from stream/event handshakes, not from cache behaviour,
// and fine-grained mappings can cost D2H/H2D bandwidth.
enum ggml_cuda_ar_host_coherence {
    GGML_CUDA_AR_HOST_DEFAULT,   // copy-engine staging: SDMA only
    GGML_CUDA_AR_HOST_COHERENT,  // kernel-visible: device polls / stores here
};

struct ggml_cuda_ar_host_mapping {
    uint8_t * host = nullptr;   // cudaFreeHost handle; also the H-side ptr for cudaMemcpyAsync
    uint8_t * dev  = nullptr;   // device-side pointer for kernels / cudaMemset

    cudaError_t alloc(size_t bytes, ggml_cuda_ar_host_coherence coherence = GGML_CUDA_AR_HOST_DEFAULT) {
        unsigned int flags = cudaHostAllocPortable | cudaHostAllocMapped;
#if defined(GGML_USE_HIP)
        if (coherence == GGML_CUDA_AR_HOST_COHERENT) {
            flags |= hipHostMallocCoherent;
        }
#else
        GGML_UNUSED(coherence);
#endif // defined(GGML_USE_HIP)
        cudaError_t rc = cudaHostAlloc(reinterpret_cast<void **>(&host), bytes, flags);
        if (rc != cudaSuccess) {
            host = nullptr;
            return rc;
        }
        rc = cudaHostGetDevicePointer(reinterpret_cast<void **>(&dev), host, 0);
        if (rc != cudaSuccess) {
            CUDA_CHECK(cudaFreeHost(host));
            host = nullptr;
            dev  = nullptr;
        }
        return rc;
    }

    void free() {
        if (host) {
            CUDA_CHECK(cudaFreeHost(host));
            host = nullptr;
            dev  = nullptr;
        }
    }
};

// ---------------------------------------------------------------------------
// Duplex ("dx") transport -- asynchronous, event-driven, no host syncs.
//
// Roles: r1 = tx, r0 = rx (struct fields p2p_tx / p2p_rx). By default r1 = devices[1] and
// r0 = devices[0]; the peer-access query at init decides the actual direction.  Per reduce, each rank produces its
// wire-typed partial in a device-resident send buffer on its compute stream,
// then:
//
//   p2p:  r1's out-stream pushes send1 straight into a receive buffer that
//         lives in r0's memory (peer access r1 -> r0 enabled at init; the
//         reverse direction is not required and is not attempted; a plain
//         cudaMemcpyPeerAsync with the DESTINATION on r1 has been measured
//         to segfault on this link, so the push must stay this direction).
//         rx -> tx leg, selected by GGML_CUDA_AR_P2P_PULL:
//           =1: r0 does nothing in begin() -- Phase C launches a
//               dedicated coalesced copy kernel on r1's IN-STREAM that reads
//               send0 directly through the peer mapping into r1's receive
//               buffer, same as the host-staging H2D it replaces (recvd
//               event, dx_recv[1] fence) -- so this stays off r1's compute
//               stream and keeps the rolling 2-slot overlap with end().
//               Measured on the rig: this regresses 8k prefill from ~1024 to
//               ~852 t/s (the pull kernel occupies the latency-critical device's CUs
//               on a latency-bound peer read where the host-staging path
//               below uses idle DMA engines instead) -- kept for A/B, not
//               the default.
//           =2: r0 still does nothing in begin(), but there is no Phase C
//               step either -- r1's unpack_accumulate kernel in end()
//               dereferences send0 directly (no local recv copy at all).
//               This puts the transfer on r1's COMPUTE stream, serialising
//               it with end()'s unpack of the *other* in-flight slot; kept
//               for A/B against mode 1, not the default.
//           =0 (default, or peer access unavailable): r0's out-stream
//               D2H-copies send0 into pinned host staging; r1's in-stream
//               waits that (cross-device event) and H2D-copies staging into
//               r1's receive buffer -- the previously shipped behaviour.
//   host: both ranks D2H into their own staging; each rank's in-stream waits
//         the peer's D2H event and H2D-copies into its receive buffer.
//
// Both directions are issued back-to-back on separate streams so the link
// runs duplex.  end() makes the compute stream wait for "own send done" and
// "peer data landed" and runs the same add kernel as the copy-engine path,
// i.e. identical numerics: both partials rounded through the wire type, F32
// accumulate, own + peer order.  Under p2p_pull (modes 1 and 2), r0 has no
// "own send done" event to wait on (nothing was staged out in begin()); its
// send buffer is instead fenced by r1's consumption of it -- r1's pull-copy
// kernel completion (ev.recvd, mode 1) or r1's unpack kernel completion
// (ev.freed, mode 2) -- waited cross-device by the next op to reuse that
// slot, in begin()'s Phase A.
//
// Buffers are double-buffered by slot (DX_SLOTS).  Reuse of a slot is fenced
// by three events per (rank, slot): sent (out-stream), recvd (in-stream) and
// freed (compute stream, after the add kernel) -- except r0's send buffer
// under p2p_pull, which is fenced by r1's recvd or freed event instead of
// its own sent (see above).  The fences assume the caller ends op N before
// it begins op N+DX_SLOTS -- asserted at begin().
// ---------------------------------------------------------------------------
enum ggml_cuda_ar_transport {
    GGML_CUDA_AR_TRANSPORT_COPY, // legacy synchronous copy-engine host bounce (+ chunked kernel)
    GGML_CUDA_AR_TRANSPORT_P2P,  // duplex: r1 pushes into r0 memory; r1 pulls (see GGML_CUDA_AR_P2P_PULL)
    GGML_CUDA_AR_TRANSPORT_HOST, // duplex: both directions via host staging
};

// rx -> tx leg strategy, p2p transport only.  GGML_CUDA_AR_P2P_PULL env,
// default 0.  See the transport comment above for the tradeoffs.
enum ggml_cuda_ar_p2p_pull_mode {
    GGML_CUDA_AR_P2P_PULL_HOST          = 0, // host-staged D2H + H2D bounce (no peer reads at all) (default)
    GGML_CUDA_AR_P2P_PULL_COPY_KERNEL   = 1, // dedicated pull-copy kernel on r1's in-stream
    GGML_CUDA_AR_P2P_PULL_DIRECT_UNPACK = 2, // r1's unpack_accumulate kernel reads send0 directly, in end()
};

static constexpr int GGML_CUDA_AR_DX_SLOTS = 2;
// Per-op event history: events are NOT reused per buffer slot but per op
// (dx_call % DX_HIST), so a wait issued for "the op that last used this
// buffer slot" references that op's own events, and the watchdog can query
// each recent op's events without the record having moved on.
static constexpr int GGML_CUDA_AR_DX_HIST = 16;

struct ggml_cuda_ar_dx_slot {
    cudaEvent_t app   = nullptr; // compute stream: send buffer ready
    cudaEvent_t sent  = nullptr; // out-stream: outbound transfer done (send + staging/peer-recv written)
    cudaEvent_t recvd = nullptr; // in-stream:  inbound H2D into recv done (pull ranks only)
    cudaEvent_t freed = nullptr; // compute stream: add kernel done, recv slot reusable
    bool sent_valid  = false;
    bool recvd_valid = false;
    bool freed_valid = false;
};

struct ggml_cuda_ar_pipeline {
    int      n_devices;
    int      devices[GGML_CUDA_MAX_DEVICES];
    size_t   buf_bytes;    // bytes per device in host_buf[]
    size_t   copy_bytes;   // bytes per device in host_large[] / dev_tmp[]
    size_t   copy_threshold;
    size_t   copy_chunk_bytes;
    size_t   bf16_threshold; // tensors >= this size (bytes) are reduced via FP32->BF16 round-trip; 0 disables
    const struct ggml_cuda_ar_codec * wire_codec;
    bool     wire_codec_explicit;
    ggml_type chunk_wire;    // GGML_CUDA_AR_CHUNK_WIRE: GGML_TYPE_BF16 (default) or GGML_TYPE_Q8_0 for the chunked kernel
    uint64_t call_count;
    bool     replay_safe;    // GGML_CUDA_AR_REPLAY_SAFE=1: device-side seq/ack, no host acquire_slot

    // Per-device resources.
    ggml_cuda_ar_host_mapping host_buf[GGML_CUDA_MAX_DEVICES];   // pinned staging (chunked kernel)
    ggml_cuda_ar_host_mapping host_large[GGML_CUDA_MAX_DEVICES]; // pinned staging (copy-engine)
    char *                    dev_tmp[GGML_CUDA_MAX_DEVICES];    // device scratch for copy-engine path
    cudaStream_t             streams[GGML_CUDA_MAX_DEVICES];   // non-blocking
    ggml_cuda_ar_event_slot  ev_pool[GGML_CUDA_MAX_DEVICES][GGML_CUDA_AR_POOL_SIZE];

    // Copy-engine: per-device "I finished reading my peer's host_large"
    // event.  Indexed by RECORDER device.  Recorded same-device on streams[i]
    // after stage 2's last H2D from host_large[peer].  Waited cross-device
    // by peer's stage-1 stream before the next AR overwrites host_large[peer].
    cudaEvent_t              host_large_read_done[GGML_CUDA_MAX_DEVICES];
    bool                     host_large_read_done_valid;

    // Copy-engine: per-device "my add_kernel is done with dev_tmp" event.
    // Recorded on the compute stream after each add_kernel; the AR stream
    // waits on it before the next copy_impl's H2D overwrites dev_tmp.  Lets us
    // single-buffer dev_tmp despite add_kernel running on a separate stream.
    cudaEvent_t              dev_tmp_kernel_done[GGML_CUDA_MAX_DEVICES];
    bool                     dev_tmp_kernel_done_valid;

    // Raw CUDA/HIP runtime calls take the PHYSICAL ordinal; devices[] holds ggml device ids.
    int                      physical_devices[GGML_CUDA_MAX_DEVICES] = {};

    // Duplex roles of the 2-party protocol (see the transport comment above). tx is the rank whose
    // device maps rx's memory and pushes into / pulls from it. Chosen by the runtime peer-access query.
    int                      p2p_tx = 1;
    int                      p2p_rx = 0;

    // N-party path (ggml_cuda_ar_allreduce_nway, n_devices > 2). Indexed by the RECORDER device.
    cudaEvent_t              nway_app[GGML_CUDA_MAX_DEVICES]       = {}; // compute stream: reduce input ready
    cudaEvent_t              nway_d2h[GGML_CUDA_MAX_DEVICES]       = {}; // AR stream: host_large[i] holds this chunk
    cudaEvent_t              nway_read_done[GGML_CUDA_MAX_DEVICES] = {}; // AR stream: peers finished reading host_large[i]
    cudaEvent_t              nway_done[GGML_CUDA_MAX_DEVICES]      = {}; // AR stream: tensor holds the reduced chunk
    bool                     nway_read_valid = false;

    // Arrival ring: ARRIVAL_STRIDE bytes between adjacent ints.  Mapped pinned
    // memory; CPU never reads/writes -- only the kernel and cudaMemset.
    // Use ggml_cuda_ar_arrival_ptr() to index.
    ggml_cuda_ar_host_mapping arrival;
    // Replay-safe control block (ctl.dev + rank * GGML_CUDA_AR_CTL_RANK_BYTES): seq word, then ack[POOL].
    ggml_cuda_ar_host_mapping ctl;

    // Spin watchdog: one debug record per device, host-coherent pinned
    // memory (see ggml_cuda_ar_spin_debug). spin_budget_cycles is the
    // per-block phase-2 spin budget threaded into the chunked kernel launch;
    // 0 = unbounded. Set from GGML_CUDA_AR_SPIN_BUDGET_S at init.
    ggml_cuda_ar_host_mapping spin_dbg[GGML_CUDA_MAX_DEVICES];
    uint64_t                  spin_budget_cycles[GGML_CUDA_MAX_DEVICES] = {};
    int                       spin_clock_khz[GGML_CUDA_MAX_DEVICES]     = {};
    // Host-side "already printed this device's spin_dbg record" latch, set
    // by ggml_cuda_ar_acquire_slot's pre-sync check below. Distinct from
    // ggml_cuda_ar_spin_debug::fired (device-visible) -- this one lives only
    // on the host and is never written by device code, so setting it can't
    // race the kernel's one-shot write to `fired`.
    bool                      spin_dbg_reported[GGML_CUDA_MAX_DEVICES] = {};

    // Duplex transport state (unused when transport == COPY).
    ggml_cuda_ar_transport    transport;
    // rx->tx leg strategy (see ggml_cuda_ar_p2p_pull_mode above); forced
    // HOST for any transport other than P2P.
    ggml_cuda_ar_p2p_pull_mode p2p_pull_mode;
    size_t                    dx_bytes;      // bytes per slot
    uint64_t                  dx_call;       // begin() counter -> slot = dx_call % DX_SLOTS
    int                       dx_in_flight;  // begun-but-not-ended ops
    cudaStream_t              streams_in[GGML_CUDA_MAX_DEVICES];  // inbound H2D (non-blocking)
    bool                      streams_in_shared = false;           // streams_in[i] == streams[i] (see init)
    char *                    dx_send[GGML_CUDA_MAX_DEVICES];     // device: DX_SLOTS * dx_bytes, wire-typed partial
    char *                    dx_recv[GGML_CUDA_MAX_DEVICES];     // device: DX_SLOTS * dx_bytes, peer's partial
    ggml_cuda_ar_host_mapping dx_staging[GGML_CUDA_MAX_DEVICES];  // pinned host: DX_SLOTS * dx_bytes
    ggml_cuda_ar_dx_slot      dx_ev[GGML_CUDA_MAX_DEVICES][GGML_CUDA_AR_DX_HIST]; // indexed by op (dx_call % DX_HIST)

    // -----------------------------------------------------------------
    // Stall watchdog (GGML_CUDA_AR_WATCHDOG_S). All of the below is
    // written with relaxed atomics from the existing hot-path call sites
    // (begin/end/acquire_slot) -- no syscalls, no extra synchronization,
    // zero cost when the watchdog thread isn't running. See
    // ggml_cuda_ar_watchdog_touch() / ggml_cuda_ar_watchdog_main().
    // -----------------------------------------------------------------
    std::atomic<uint64_t> wd_progress_tick{0};   // bumped once per begin()/end()/acquire_slot()
    std::atomic<uint64_t> wd_last_caller_tid{0}; // pthread/gettid of the last thread to touch the pipeline
    std::atomic<size_t>   wd_last_nbytes{0};     // payload size of the most recent dx begin()
    std::atomic<int>      wd_dx_phase[GGML_CUDA_MAX_DEVICES][GGML_CUDA_AR_DX_SLOTS] = {}; // 0 idle,1 begun,2 sent,3 recvd,4 ended
    std::atomic<uint64_t> wd_dx_slot_call[GGML_CUDA_MAX_DEVICES][GGML_CUDA_AR_DX_SLOTS] = {}; // dx_call occupying the slot
    // Chunked-kernel pool bookkeeping, indexed [device][pool slot]: the call
    // index (== arrival token, see ggml_cuda_ar_acquire_slot) whose kernel was
    // last launched into that device/slot, and the token it wrote/expects.
    // launched_call > 0 doubles as "this slot has been recorded at least once".
    std::atomic<int64_t>  wd_pool_call[GGML_CUDA_MAX_DEVICES][GGML_CUDA_AR_POOL_SIZE] = {};
    std::atomic<int32_t>  wd_pool_token[GGML_CUDA_MAX_DEVICES][GGML_CUDA_AR_POOL_SIZE] = {};
    // Element count of the most recently launched chunked-kernel call (any
    // device/rank) -- for ggml_cuda_ar_dump_state's "last launched count".
    std::atomic<int64_t>  wd_last_launch_count{0};
    // Host-blocking-call marker: set immediately before, cleared immediately
    // after, every cudaEventSynchronize/cudaStreamSynchronize/
    // cudaDeviceSynchronize in this file, so the watchdog can report exactly
    // where the main thread is stuck. wd_host_wait holds a short literal (no
    // allocation) or nullptr when nothing is host-blocked.
    std::atomic<const char *> wd_host_wait{nullptr};
    std::atomic<int>          wd_host_wait_dev{-1};
    std::atomic<int>          wd_host_wait_slot{-1};
    std::thread            wd_thread;
    std::atomic<bool>      wd_stop{false};
    uint64_t                wd_seconds = 0;      // 0 = disabled
    bool                     wd_abort   = false;   // GGML_CUDA_AR_WATCHDOG_ACTION=abort
};


// ---------------------------------------------------------------------------
// Registry of live pipelines, for ggml_cuda_ar_dump_state (defined further
// below, after ggml_cuda_ar_watchdog_phase_name). A process normally owns
// exactly one internal-AllReduce pipeline (one TP group), so a small fixed
// slot table avoids a dynamic container/allocator in a path that must also
// run from a SIGABRT handler. ggml_cuda_ar_pipeline_init registers;
// ggml_cuda_ar_pipeline_free deregisters.
// ---------------------------------------------------------------------------
static constexpr int GGML_CUDA_AR_MAX_PIPELINES = 8;
static std::atomic<ggml_cuda_ar_pipeline *> g_ar_pipeline_registry[GGML_CUDA_AR_MAX_PIPELINES] = {};

static void ggml_cuda_ar_registry_add(ggml_cuda_ar_pipeline * p) {
    for (int i = 0; i < GGML_CUDA_AR_MAX_PIPELINES; ++i) {
        ggml_cuda_ar_pipeline * expected = nullptr;
        if (g_ar_pipeline_registry[i].compare_exchange_strong(expected, p)) {
            return;
        }
    }
    // Registry full -- diagnostics-only, so drop silently rather than fail
    // pipeline init over it.
}

static void ggml_cuda_ar_registry_remove(ggml_cuda_ar_pipeline * p) {
    for (int i = 0; i < GGML_CUDA_AR_MAX_PIPELINES; ++i) {
        ggml_cuda_ar_pipeline * expected = p;
        g_ar_pipeline_registry[i].compare_exchange_strong(expected, nullptr);
    }
}

// See allreduce.cuh for the contract. Linear scan of a fixed 8-slot table --
// this is not a hot-path call (once per ML8_4 GEMM's expand-cache lookahead
// at most, not per GEMM), so no need for a device->pipeline index.
cudaStream_t ggml_cuda_ar_stream_for_device(int device) {
    for (int i = 0; i < GGML_CUDA_AR_MAX_PIPELINES; ++i) {
        ggml_cuda_ar_pipeline * p = g_ar_pipeline_registry[i].load(std::memory_order_acquire);
        if (p == nullptr) {
            continue;
        }
        for (int r = 0; r < p->n_devices; ++r) {
            if (p->devices[r] == device) {
                return p->streams[r];
            }
        }
    }
    return nullptr;
}

// Raw stderr write, usable from a SIGABRT handler: write(2) of a
// pre-formatted (snprintf'd) buffer, no fprintf/iostreams (those buffer and
// lock internally and are not async-signal-safe).
static void ggml_cuda_ar_dump_write(const char * buf, size_t len) {
#if defined(__linux__)
    const ssize_t rc = write(STDERR_FILENO, buf, len);
    (void) rc; // best-effort diagnostic write; nothing sane to do on failure
#else
    fwrite(buf, 1, len, stderr);
#endif // defined(__linux__)
}

// Base pointer for the (slot, rank) per-block token block.  The kernel adds
// blockIdx.x * (ARRIVAL_STRIDE/sizeof(int)) internally to land on its own slot.
static int * ggml_cuda_ar_arrival_ptr(const ggml_cuda_ar_pipeline * p, int slot, int rank) {
    const size_t offset = ((size_t)slot * p->n_devices + rank) *
                          GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    return reinterpret_cast<int *>(p->arrival.dev + offset);
}

static uint64_t ggml_cuda_ar_env_u64(const char * name, uint64_t default_value) {
    const char * value = getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_value;
    }

    char * end = nullptr;
    const unsigned long long parsed = strtoull(value, &end, 10);
    return end != value ? (uint64_t) parsed : default_value;
}

static double ggml_cuda_ar_env_f64(const char * name, double default_value) {
    const char * value = getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_value;
    }

    char * end = nullptr;
    const double parsed = strtod(value, &end);
    return end != value ? parsed : default_value;
}

struct ggml_cuda_ar_slot_info {
    int slot;
    int token;
};

// Print the per-device spin-debug record (see ggml_cuda_ar_spin_debug).
// spin_dbg[i].host is host-coherent pinned memory, so this is a plain host
// read -- no device sync needed, which matters since this is called right
// after a host-blocking wait has already failed. fired == 0 just means the
// spin watchdog never tripped on that device (the normal case); still
// printed so a caller can tell "checked, didn't fire" from "never checked".
static void ggml_cuda_ar_spin_report(ggml_cuda_ar_pipeline * p) {
    for (int i = 0; i < p->n_devices; ++i) {
        if (!p->spin_dbg[i].host) {
            continue;
        }
        const auto * dbg = reinterpret_cast<const ggml_cuda_ar_spin_debug *>(p->spin_dbg[i].host);
        const double elapsed_ms = p->spin_clock_khz[i] > 0 ? (double) dbg->elapsed_cycles / (double) p->spin_clock_khz[i] : 0.0;
        fprintf(stderr,
            "wp ar-spin: dev=%d fired=%d rank=%d slot=%d block=%d expected=%d observed=%d elapsed_ms=%.1f\n",
            i, dbg->fired, dbg->rank, dbg->slot, dbg->block, dbg->expected_token, dbg->observed_token, elapsed_ms);
    }
}

// Cheap "we're alive" marker for the stall watchdog: a relaxed store of an
// already-cached value, no clock read and no syscall.  Called from the
// existing hot-path sites (chunked-kernel acquire_slot, dx begin/end) --
// the watchdog thread (off-path, 1 Hz) is the only reader, and it tolerates
// a torn/stale read since this is diagnostics-only.
static __forceinline__ void ggml_cuda_ar_watchdog_touch(ggml_cuda_ar_pipeline * p) {
    p->wd_progress_tick.fetch_add(1, std::memory_order_relaxed);
#if defined(__linux__)
    p->wd_last_caller_tid.store((uint64_t) syscall(SYS_gettid), std::memory_order_relaxed);
#endif // defined(__linux__)
}

static ggml_cuda_ar_slot_info ggml_cuda_ar_acquire_slot(ggml_cuda_ar_pipeline * p) {
    const int  slot        = static_cast<int>(p->call_count % GGML_CUDA_AR_POOL_SIZE);
    const bool pool_lapped = p->call_count >= GGML_CUDA_AR_POOL_SIZE;
    p->call_count++;
    ggml_cuda_ar_watchdog_touch(p);

    if (pool_lapped) {
        for (int i = 0; i < p->n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);

            // Proactive check, BEFORE the blocking sync below: spin_dbg[i]
            // is already-coherent host memory (see ggml_cuda_ar_spin_debug),
            // so this is a plain host read -- no device sync. If the kernel
            // already trapped, report it right now rather than waiting for
            // the sync below to fail: on ROCm, the async-exception-handler
            // thread can abort() the whole process before this thread
            // returns from cudaEventSynchronize, which would otherwise lose
            // the report entirely (see ggml_cuda_ar_spin_trap). Guarded by
            // the host-side spin_dbg_reported latch (not the device-visible
            // record) so this fires at most once per record.
            if (p->spin_dbg[i].host && !p->spin_dbg_reported[i]) {
                const auto * dbg = reinterpret_cast<const ggml_cuda_ar_spin_debug *>(p->spin_dbg[i].host);
                if (dbg->fired != 0) {
                    p->spin_dbg_reported[i] = true;
                    fprintf(stderr,
                        "wp ar-spin: pre-sync check rank=%d about-to-wait-on call_count=%llu slot=%d token=%d\n",
                        i, (unsigned long long) p->call_count, slot, (int) p->call_count);
                    ggml_cuda_ar_spin_report(p);
                    ggml_cuda_ar_dump_state("spin-fired-pre-sync");
                }
            }

            p->wd_host_wait_dev.store(i, std::memory_order_relaxed);
            p->wd_host_wait_slot.store(slot, std::memory_order_relaxed);
            p->wd_host_wait.store("acquire_slot:ev_pool.ker", std::memory_order_relaxed);
            const cudaError_t sync_rc = cudaEventSynchronize(p->ev_pool[i][slot].ker);
            if (sync_rc != cudaSuccess) {
                // A trapped kernel (see ggml_cuda_ar_spin_trap) surfaces here
                // as a failed sync -- report which device/block/slot tripped
                // the spin budget before the CUDA_CHECK abort below fires.
                ggml_cuda_ar_spin_report(p);
                ggml_cuda_ar_dump_state("acquire-slot-sync-failed");
            }
            p->wd_host_wait.store(nullptr, std::memory_order_relaxed);
            CUDA_CHECK(sync_rc);
        }
    }

    return { slot, (int) p->call_count };
}

// Per-AR copy-engine chunk size: env-var override if set, else heuristic
// (clamp(nbytes/4, HEURISTIC_MIN, HEURISTIC_MAX)).
static size_t ggml_cuda_ar_chunk_bytes(const ggml_cuda_ar_pipeline * p, size_t nbytes) {
    if (p->copy_chunk_bytes > 0) {
        return p->copy_chunk_bytes;
    }
    return std::min(GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MAX,
                    std::max(GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MIN, nbytes / 4));
}

static void ggml_cuda_ar_wait_for_compute(
        ggml_cuda_ar_pipeline * p, ggml_backend_cuda_context * cuda_ctx, int rank, int slot) {
    ggml_cuda_ar_event_slot & ev = p->ev_pool[rank][slot];
    CUDA_CHECK(cudaEventRecord(ev.app, cuda_ctx->stream()));
    CUDA_CHECK(cudaStreamWaitEvent(p->streams[rank], ev.app));
}

// ---------------------------------------------------------------------------
// Stall watchdog (GGML_CUDA_AR_WATCHDOG_S / GGML_CUDA_AR_WATCHDOG_ACTION).
//
// Off by default: no thread is started and the only steady-state cost is the
// handful of relaxed atomic stores added at the existing begin()/end()/
// acquire_slot() call sites above, which is noise next to the HIP calls they
// sit beside. Reads below are best-effort diagnostics -- they intentionally
// tolerate a torn/stale value rather than adding any synchronization to the
// hot path.
// ---------------------------------------------------------------------------

// gpu_busy_percent, straight from sysfs, no privileges required.  Returns -1
// if the card doesn't exist or the attribute can't be read (older/unloaded
// driver, non-AMD GPU, etc).
static int ggml_cuda_ar_watchdog_gpu_busy(int card) {
#if defined(__linux__)
    char path[128];
    snprintf(path, sizeof(path), "/sys/class/drm/card%d/device/gpu_busy_percent", card);
    FILE * f = fopen(path, "r");
    if (!f) {
        return -1;
    }
    int pct = -1;
    if (fscanf(f, "%d", &pct) != 1) {
        pct = -1;
    }
    fclose(f);
    return pct;
#else
    (void) card;
    return -1;
#endif // defined(__linux__)
}

static const char * ggml_cuda_ar_watchdog_phase_name(int phase) {
    switch (phase) {
        case 0: return "idle";
        case 1: return "begun";
        case 2: return "sent";
        case 3: return "recvd";
        case 4: return "ended";
        default: return "?";
    }
}

// cudaEventQuery status as a short label for dump output. Never aborts and
// never touches the sticky error state -- diagnostics-only, called from the
// watchdog thread while the main thread may be mid-launch/mid-sync on the
// same device. buf/buflen back the "err:<code>" case only.
static const char * ggml_cuda_ar_watchdog_event_status(cudaEvent_t ev, char * buf, size_t buflen) {
    if (ev == nullptr) {
        return "n/a";
    }
    const cudaError_t st = cudaEventQuery(ev);
    if (st == cudaSuccess) {
        return "ready";
    }
    if (st == cudaErrorNotReady) {
        return "not-ready";
    }
    snprintf(buf, buflen, "err:%d", (int) st);
    return buf;
}

// Stall diagnostics: every cudaStreamWaitEvent issued by the duplex path is
// logged (stream, event, what it is, which op) into a small ring so the
// watchdog dump can print, in issue order, which waits are still
// unsatisfied -- the only way to see WHICH edge of the cross-stream /
// cross-device dependency graph is the one that never fires.
struct ggml_cuda_ar_wait_rec {
    cudaStream_t stream = nullptr;
    cudaEvent_t  event  = nullptr;
    char         tag[80] = {0};
    uint64_t     op     = 0;
    int          dev    = -1;
};
static constexpr int GGML_CUDA_AR_WAIT_RING = 96;
static ggml_cuda_ar_wait_rec  g_ar_wait_ring[GGML_CUDA_AR_WAIT_RING];
static std::atomic<uint32_t>  g_ar_wait_head{0};
void ggml_cuda_ar_wait_logged(cudaStream_t stream, cudaEvent_t event, const char * tag, uint64_t op, int dev) {
    CUDA_CHECK(cudaStreamWaitEvent(stream, event));
    const uint32_t h = g_ar_wait_head.load(std::memory_order_relaxed);
    ggml_cuda_ar_wait_rec & r = g_ar_wait_ring[h % GGML_CUDA_AR_WAIT_RING];
    r.stream = stream; r.event = event; snprintf(r.tag, sizeof(r.tag), "%s", tag); r.op = op; r.dev = dev;
    g_ar_wait_head.store(h + 1, std::memory_order_relaxed);
}
static void ggml_cuda_ar_wait_ring_dump() {
    const uint32_t h = g_ar_wait_head.load(std::memory_order_relaxed);
    const uint32_t n = h < (uint32_t) GGML_CUDA_AR_WAIT_RING ? h : (uint32_t) GGML_CUDA_AR_WAIT_RING;
    fprintf(stderr, "wp ar-watchdog: wait-ring (oldest first, %u entries; status is the event's CURRENT record)\n", n);
    for (uint32_t k = 0; k < n; ++k) {
        const ggml_cuda_ar_wait_rec & r = g_ar_wait_ring[(h - n + k) % GGML_CUDA_AR_WAIT_RING];
        const cudaError_t st = r.event ? cudaEventQuery(r.event) : cudaErrorInvalidValue;
        (void) cudaGetLastError();
        fprintf(stderr, "wp ar-watchdog:   wait dev=%d stream=%p op=%llu %s -> %s\n",
                r.dev, (void *) r.stream, (unsigned long long) r.op, r.tag,
                st == cudaSuccess ? "ready" : st == cudaErrorNotReady ? "NOT-READY" : "err");
    }
    fflush(stderr);
}

// One self-describing dump of everything cheap we know about the pipeline's
// state, prefixed so journalctl grep for "wp ar-watchdog:" finds it. Called
// from the watchdog thread only -- never on the hot path.
static void ggml_cuda_ar_watchdog_dump(
        ggml_cuda_ar_pipeline * p, uint64_t stalled_s,
        std::chrono::steady_clock::time_point stall_start) {
    // Monotonic "ms since stall was first detected" -- read fresh for each
    // group below rather than once up front, so the prefix actually shows
    // how far apart in time the groups were queried (this is what closes the
    // TOCTOU gap between the pool and arrival reads: the pool state is now
    // queried and printed first, before anything below it can advance).
    const auto ms_since_stall = [stall_start]() {
        return (double) std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - stall_start).count();
    };

    fprintf(stderr,
        "wp ar-watchdog: STALL detected, no progress for %llu s (threshold %llu s)\n",
        (unsigned long long) stalled_s, (unsigned long long) p->wd_seconds);
    fprintf(stderr,
        "wp ar-watchdog: transport=%s wire_codec=%s last_dx_nbytes=%zu "
        "dx_call=%llu dx_in_flight=%d call_count=%llu progress_tick=%llu "
        "last_caller_tid=%llu watchdog_tid=%llu\n",
        p->transport == GGML_CUDA_AR_TRANSPORT_P2P  ? "p2p"  :
        p->transport == GGML_CUDA_AR_TRANSPORT_HOST ? "host" : "copy",
        p->wire_codec ? p->wire_codec->name : "?",
        p->wd_last_nbytes.load(std::memory_order_relaxed),
        (unsigned long long) p->dx_call,
        p->dx_in_flight,
        (unsigned long long) p->call_count,
        (unsigned long long) p->wd_progress_tick.load(std::memory_order_relaxed),
        (unsigned long long) p->wd_last_caller_tid.load(std::memory_order_relaxed),
#if defined(__linux__)
        (unsigned long long) syscall(SYS_gettid));
#else
        0ull);
#endif // defined(__linux__)

    for (int i = 0; i < p->n_devices; ++i) {
        for (int s = 0; s < GGML_CUDA_AR_DX_SLOTS; ++s) {
            const int phase = p->wd_dx_phase[i][s].load(std::memory_order_relaxed);
            fprintf(stderr,
                "wp ar-watchdog: dx_slot rank=%d slot=%d op=%llu phase=%s "
                "sent_valid=%d recvd_valid=%d freed_valid=%d\n",
                i, s,
                (unsigned long long) p->wd_dx_slot_call[i][s].load(std::memory_order_relaxed),
                ggml_cuda_ar_watchdog_phase_name(phase),
                (int) p->dx_ev[i][(p->wd_dx_slot_call[i][s].load(std::memory_order_relaxed) + GGML_CUDA_AR_DX_HIST - 1) % GGML_CUDA_AR_DX_HIST].sent_valid,
                (int) p->dx_ev[i][(p->wd_dx_slot_call[i][s].load(std::memory_order_relaxed) + GGML_CUDA_AR_DX_HIST - 1) % GGML_CUDA_AR_DX_HIST].recvd_valid,
                (int) p->dx_ev[i][(p->wd_dx_slot_call[i][s].load(std::memory_order_relaxed) + GGML_CUDA_AR_DX_HIST - 1) % GGML_CUDA_AR_DX_HIST].freed_valid);
        }
    }

    // Chunked-kernel pool: per (device, slot), what was launched and whether
    // its completion event (ev_pool[i][s].ker) has fired. Only query slots
    // that have actually had a launch recorded -- an event that was never
    // cudaEventRecord()'d has undefined query behaviour.
    //
    // Queried and printed BEFORE the arrival-ring dump below (was the other
    // way around): the arrival ring is host-mapped and free to read, so it
    // used to be dumped first and the ker_event query -- which touches the
    // device -- came later, leaving a window where the pool state could have
    // moved on from what the arrival dump just showed. Pool-first removes
    // that gap for the pairing that matters (pool launch vs. its own event).
    fprintf(stderr, "wp ar-watchdog: t=%.1fms pool:\n", ms_since_stall());
    for (int i = 0; i < p->n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE; ++s) {
            const int64_t launched_call = p->wd_pool_call[i][s].load(std::memory_order_relaxed);
            const int32_t token         = p->wd_pool_token[i][s].load(std::memory_order_relaxed);
            char err_buf[32];
            const char * status = launched_call > 0
                ? ggml_cuda_ar_watchdog_event_status(p->ev_pool[i][s].ker, err_buf, sizeof(err_buf))
                : "n/a";
            fprintf(stderr,
                "wp ar-watchdog: pool dev=%d slot=%d launched_call=%lld token=%d ker_event=%s\n",
                i, s, (long long) launched_call, (int) token, status);
        }
    }

    // Spin-debug record per device (see ggml_cuda_ar_spin_debug) -- reports
    // whether the phase-2 arrival spin in the chunked kernel itself tripped
    // its budget (GGML_CUDA_AR_SPIN_BUDGET_S), independent of whether the
    // ker_event above ever got queried as "not-ready" vs. an actual error.
    ggml_cuda_ar_spin_report(p);

    // Chunked-kernel arrival ring: host-mapped, readable without a device
    // sync (see the GGML_CUDA_AR_HOST_COHERENT comment at alloc()). Dump the
    // most recently issued slot plus its immediate predecessor for both
    // ranks -- covers the in-flight chunked AR, if any.
    fprintf(stderr, "wp ar-watchdog: t=%.1fms arrival:\n", ms_since_stall());
    if (p->arrival.host && p->call_count > 0) {
        for (int back = 0; back < 2 && (int64_t) p->call_count - 1 - back >= 0; ++back) {
            const int slot = (int) ((p->call_count - 1 - (uint64_t) back) % GGML_CUDA_AR_POOL_SIZE);
            for (int i = 0; i < p->n_devices; ++i) {
                fprintf(stderr, "wp ar-watchdog: arrival rank=%d slot=%d blocks=[",
                        i, slot);
                // ggml_cuda_ar_arrival_ptr(p, slot, rank) returns the base for
                // block 0; each block's token lives ARRIVAL_STRIDE bytes later.
                const int * base = ggml_cuda_ar_arrival_ptr(p, slot, i);
                for (int b = 0; b < GGML_CUDA_AR_KERNEL_BLOCKS; ++b) {
                    const int * word = base + (size_t) b * (GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));
                    fprintf(stderr, "%d%s", *word, b + 1 < GGML_CUDA_AR_KERNEL_BLOCKS ? "," : "");
                }
                fprintf(stderr, "]\n");
            }
        }
    }

    {
        const char * site = p->wd_host_wait.load(std::memory_order_relaxed);
        ggml_cuda_ar_wait_ring_dump();
        fprintf(stderr, "wp ar-watchdog: host_wait=%s dev=%d slot=%d\n",
                site ? site : "none",
                p->wd_host_wait_dev.load(std::memory_order_relaxed),
                p->wd_host_wait_slot.load(std::memory_order_relaxed));
    }

    // Duplex ("dx") transport events, per (device, dx slot): only queried when
    // the corresponding *_valid flag says the event has actually been
    // recorded at least once.
    for (int i = 0; i < p->n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        for (int back = 1; back <= 6 && p->dx_call >= (uint64_t) back; ++back) {
            const uint64_t op = p->dx_call - (uint64_t) back; // dx_call is the NEXT op number; op numbers as stored are pre-increment
            const ggml_cuda_ar_dx_slot & ev = p->dx_ev[i][op % GGML_CUDA_AR_DX_HIST];
            char app_buf[32], sent_buf[32], recvd_buf[32], freed_buf[32];
            const char * app   = ggml_cuda_ar_watchdog_event_status(ev.app, app_buf, sizeof(app_buf));
            const char * sent  = ev.sent_valid  ? ggml_cuda_ar_watchdog_event_status(ev.sent,  sent_buf,  sizeof(sent_buf))  : "n/a";
            const char * recvd = ev.recvd_valid ? ggml_cuda_ar_watchdog_event_status(ev.recvd, recvd_buf, sizeof(recvd_buf)) : "n/a";
            const char * freed = ev.freed_valid ? ggml_cuda_ar_watchdog_event_status(ev.freed, freed_buf, sizeof(freed_buf)) : "n/a";
            fprintf(stderr,
                "wp ar-watchdog: dx_ev dev=%d op=%llu (buffer slot %d) app=%s sent=%s recvd=%s freed=%s\n",
                i, (unsigned long long) op, (int) (op % GGML_CUDA_AR_DX_SLOTS), app, sent, recvd, freed);
        }
    }

    // Per-device node-launch ring (WP_NODE_TRACE=1 only) -- says which graph
    // node each device was last launching/completing, so a stall can be
    // attributed to a specific stuck kernel rather than just a stuck AR slot.
    for (int i = 0; i < p->n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        wp_node_trace_dump(p->devices[i]);
    }

    for (int card = 0; card < 8; ++card) {
        const int busy = ggml_cuda_ar_watchdog_gpu_busy(card);
        if (busy < 0) {
            continue;
        }
        fprintf(stderr, "wp ar-watchdog: gpu_busy_percent card=%d value=%d\n", card, busy);
    }
}

// ---------------------------------------------------------------------------
// ggml_cuda_ar_dump_state -- host-side heartbeat that survives an async
// abort (see the ggml_cuda_ar_spin_trap comment: ROCm's exception-handler
// thread can abort() the process before the main thread returns from
// cudaEventSynchronize, so the normal "sync failed -> report" path at
// ggml_cuda_ar_acquire_slot below may simply never run). This is a second,
// independent path to the same information, reachable from a SIGABRT
// handler as well as normal call sites -- see the install/handler code
// right below it.
//
// SIGABRT-safety: only plain/atomic loads of already-resident host memory
// (including the host-coherent spin_dbg record -- no device round-trip) and
// snprintf-into-stack-buffer + ggml_cuda_ar_dump_write (write(2)). No
// mutexes, no heap allocation, no fprintf/iostreams.
// ---------------------------------------------------------------------------
void ggml_cuda_ar_dump_state(const char * reason) {
    char buf[512];
    int  len;

    len = snprintf(buf, sizeof(buf), "wp ar-state[%s]: dump begin\n", reason ? reason : "?");
    if (len > 0) {
        ggml_cuda_ar_dump_write(buf, (size_t) std::min<int>(len, (int) sizeof(buf) - 1));
    }

    for (int pi = 0; pi < GGML_CUDA_AR_MAX_PIPELINES; ++pi) {
        ggml_cuda_ar_pipeline * p = g_ar_pipeline_registry[pi].load(std::memory_order_relaxed);
        if (p == nullptr) {
            continue;
        }

        const uint64_t call_count = p->call_count; // main-thread-owned; plain load, best-effort under abort
        const int      cur_slot   = (int) (call_count % GGML_CUDA_AR_POOL_SIZE);
        const char *   host_wait  = p->wd_host_wait.load(std::memory_order_relaxed);

        len = snprintf(buf, sizeof(buf),
            "wp ar-state[%s]: pipeline=%p n_devices=%d call_count=%llu cur_pool_slot=%d cur_token=%llu "
            "last_launch_count=%lld progress_tick=%llu last_caller_tid=%llu last_dx_nbytes=%zu "
            "dx_call=%llu dx_in_flight=%d host_wait=%s host_wait_dev=%d host_wait_slot=%d\n",
            reason ? reason : "?", (const void *) p, p->n_devices,
            (unsigned long long) call_count, cur_slot, (unsigned long long) call_count,
            (long long) p->wd_last_launch_count.load(std::memory_order_relaxed),
            (unsigned long long) p->wd_progress_tick.load(std::memory_order_relaxed),
            (unsigned long long) p->wd_last_caller_tid.load(std::memory_order_relaxed),
            p->wd_last_nbytes.load(std::memory_order_relaxed),
            (unsigned long long) p->dx_call, p->dx_in_flight,
            host_wait ? host_wait : "none",
            p->wd_host_wait_dev.load(std::memory_order_relaxed),
            p->wd_host_wait_slot.load(std::memory_order_relaxed));
        if (len > 0) {
            ggml_cuda_ar_dump_write(buf, (size_t) std::min<int>(len, (int) sizeof(buf) - 1));
        }

        for (int i = 0; i < p->n_devices; ++i) {
            for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE; ++s) {
                len = snprintf(buf, sizeof(buf),
                    "wp ar-state[%s]: rank=%d pool_slot=%d launched_call=%lld token=%d budget_cycles=%llu\n",
                    reason ? reason : "?", i, s,
                    (long long) p->wd_pool_call[i][s].load(std::memory_order_relaxed),
                    (int) p->wd_pool_token[i][s].load(std::memory_order_relaxed),
                    (unsigned long long) p->spin_budget_cycles[i]);
                if (len > 0) {
                    ggml_cuda_ar_dump_write(buf, (size_t) std::min<int>(len, (int) sizeof(buf) - 1));
                }
            }

            for (int s = 0; s < GGML_CUDA_AR_DX_SLOTS; ++s) {
                len = snprintf(buf, sizeof(buf),
                    "wp ar-state[%s]: rank=%d dx_slot=%d phase=%s slot_call=%llu\n",
                    reason ? reason : "?", i, s,
                    ggml_cuda_ar_watchdog_phase_name(p->wd_dx_phase[i][s].load(std::memory_order_relaxed)),
                    (unsigned long long) p->wd_dx_slot_call[i][s].load(std::memory_order_relaxed));
                if (len > 0) {
                    ggml_cuda_ar_dump_write(buf, (size_t) std::min<int>(len, (int) sizeof(buf) - 1));
                }
            }

            if (p->spin_dbg[i].host) {
                const auto * dbg = reinterpret_cast<const ggml_cuda_ar_spin_debug *>(p->spin_dbg[i].host);
                len = snprintf(buf, sizeof(buf),
                    "wp ar-state[%s]: rank=%d spin_dbg fired=%d slot=%d block=%d expected=%d observed=%d elapsed_cycles=%llu\n",
                    reason ? reason : "?", i, dbg->fired, dbg->slot, dbg->block,
                    dbg->expected_token, dbg->observed_token,
                    (unsigned long long) dbg->elapsed_cycles);
                if (len > 0) {
                    ggml_cuda_ar_dump_write(buf, (size_t) std::min<int>(len, (int) sizeof(buf) - 1));
                }
            }
        }
    }
}

#if defined(__linux__)
static struct sigaction g_ar_prev_sigaction;

// Runs in the aborting thread (which, for the ROCm async-exception case,
// is NOT the main thread) before the process dies. Chains to whatever
// SIGABRT disposition was installed before us so behaviour (core dump,
// another handler, etc.) is otherwise unchanged.
static void ggml_cuda_ar_sigabrt_handler(int sig) {
    ggml_cuda_ar_dump_state("SIGABRT");
    sigaction(SIGABRT, &g_ar_prev_sigaction, nullptr);
    raise(sig);
}
#endif // defined(__linux__)

static void ggml_cuda_ar_atexit_dump() {
    ggml_cuda_ar_dump_state("atexit");
}

// Idempotent: only the first pipeline created in the process installs these
// (a second TP pipeline, if one is ever created, is covered by the same
// process-wide handler/atexit hook).
static std::atomic<bool> g_ar_dump_handlers_installed{false};

static void ggml_cuda_ar_install_dump_handlers() {
    bool expected = false;
    if (!g_ar_dump_handlers_installed.compare_exchange_strong(expected, true)) {
        return;
    }
    std::atexit(ggml_cuda_ar_atexit_dump);
#if defined(__linux__)
    struct sigaction sa;
    std::memset(&sa, 0, sizeof(sa));
    sa.sa_handler = ggml_cuda_ar_sigabrt_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGABRT, &sa, &g_ar_prev_sigaction);
#endif // defined(__linux__)
}

static void ggml_cuda_ar_watchdog_main(ggml_cuda_ar_pipeline * p) {
    uint64_t last_tick     = p->wd_progress_tick.load(std::memory_order_relaxed);
    uint64_t stalled_since = 0; // seconds; 0 == not currently stalled
    bool     dumped_this_stall = false;
    std::chrono::steady_clock::time_point stall_start{};

    while (!p->wd_stop.load(std::memory_order_relaxed)) {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        if (p->wd_stop.load(std::memory_order_relaxed)) {
            break;
        }

        const uint64_t tick = p->wd_progress_tick.load(std::memory_order_relaxed);
        const bool     in_flight = p->dx_in_flight > 0;

        if (tick != last_tick) {
            // Progress since last check -- re-arm.
            last_tick          = tick;
            stalled_since       = 0;
            dumped_this_stall   = false;
            continue;
        }

        if (!in_flight) {
            // Nothing outstanding -- idle, not stalled.
            stalled_since = 0;
            dumped_this_stall = false;
            continue;
        }

        if (stalled_since == 0) {
            // First tick of a new stall -- anchor the "ms since stall"
            // timestamps the dump prints. Approximate: the stall actually
            // began up to 1s ago (this thread only samples once/second).
            stall_start = std::chrono::steady_clock::now();
        }
        stalled_since++;
        if (stalled_since >= p->wd_seconds && !dumped_this_stall) {
            dumped_this_stall = true;
            ggml_cuda_ar_watchdog_dump(p, stalled_since, stall_start);
            if (!p->wd_abort) {
                ggml_cuda_ar_stall_bt_all_threads();
            }
            if (p->wd_abort) {
                fprintf(stderr, "wp ar-watchdog: GGML_CUDA_AR_WATCHDOG_ACTION=abort, aborting\n");
                fflush(stderr);
                abort();
            }
        }
    }
}


// Stall diagnostics: on a watchdog stall (dump mode) every host thread is
// asked, via SIGUSR2, to print its own backtrace to stderr. ptrace is not
// available to an unprivileged catcher on this box (yama ptrace_scope), so
// the process has to introspect itself. Async-signal-safety is best-effort:
// backtrace_symbols_fd() is documented as signal-safe; the first call to
// backtrace() may dlopen libgcc, which is why one is done at install time.
static void ggml_cuda_ar_stall_bt_handler(int) {
    void * frames[48];
    const int n = backtrace(frames, 48);
    char hdr[96];
    const int len = snprintf(hdr, sizeof(hdr), "wp ar-watchdog: host-thread backtrace tid=%ld (%d frames)\n",
                             (long) syscall(SYS_gettid), n);
    if (len > 0) { (void) !write(STDERR_FILENO, hdr, (size_t) len); }
    backtrace_symbols_fd(frames, n, STDERR_FILENO);
}
static void ggml_cuda_ar_stall_bt_install() {
    void * warm[4];
    (void) backtrace(warm, 4);
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = ggml_cuda_ar_stall_bt_handler;
    sa.sa_flags   = SA_RESTART;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGUSR2, &sa, nullptr);
}
static void ggml_cuda_ar_stall_bt_all_threads() {
    DIR * d = opendir("/proc/self/task");
    if (!d) { return; }
    const long self = (long) syscall(SYS_gettid);
    struct dirent * e;
    while ((e = readdir(d)) != nullptr) {
        if (e->d_name[0] == '.') { continue; }
        const long tid = atol(e->d_name);
        if (tid <= 0 || tid == self) { continue; }
        (void) syscall(SYS_tgkill, (long) getpid(), tid, SIGUSR2);
        usleep(20000); // let each handler finish writing before the next starts
    }
    closedir(d);
}
// ---------------------------------------------------------------------------
// Init / free
// ---------------------------------------------------------------------------

// GGML_CUDA_AR_STREAM_PRIORITY=high|low: create the AllReduce out/in streams
// with a non-default priority. On ROCm CLR allocates hardware queues per
// priority class, so this moves the AR streams (which carry cross-device
// barrier packets) onto their own HW queue(s) instead of sharing the
// compute stream's queue under a small GPU_MAX_HW_QUEUES, where a barrier
// waiting for the peer blocks the other overlap slot's compute behind it.
static cudaError_t ggml_cuda_ar_stream_create(cudaStream_t * stream) {
    static const int pref = [] {
        const char * e = std::getenv("GGML_CUDA_AR_STREAM_PRIORITY");
        if (e == nullptr) return 0;
        if (std::strcmp(e, "high") == 0) return  1;
        if (std::strcmp(e, "low")  == 0) return -1;
        return 0;
    }();
    if (pref == 0) {
        return cudaStreamCreateWithFlags(stream, cudaStreamNonBlocking);
    }
    int least = 0, greatest = 0;
    cudaDeviceGetStreamPriorityRange(&least, &greatest);
    return cudaStreamCreateWithPriority(stream, cudaStreamNonBlocking, pref > 0 ? greatest : least);
}

ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(const int * devices, size_t n_devices) {

    if (n_devices < 2 || n_devices > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_DEBUG("%s: internal AllReduce needs 2..%d devices (got %zu); "
                       "falling back\n", __func__, GGML_CUDA_MAX_DEVICES, n_devices);
        return nullptr;
    }

#if defined(GGML_USE_HIP)
    // HIP: there is no cc gate equivalent to the Volta/__nanosleep one below --
    // s_sleep and system-scope load/store atomics exist on every supported
    // gfx target, and the wire path only ever *converts* through bf16 (via
    // ggml_cuda_cast), never does bf16 arithmetic, so bf16-arithmetic-less
    // bf16-arithmetic-less parts are fine.  What we do need is host-memory
    // mapping, so query it directly and fall back if it is unavailable.
    for (size_t i = 0; i < n_devices; ++i) {
        int can_map = 0;
        const cudaError_t rc = cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory,
                                                      ggml_cuda_info().devices[devices[i]].physical_device);
        if (rc != cudaSuccess || !can_map) {
            GGML_LOG_DEBUG("%s: internal AllReduce requires host-memory mapping "
                           "(device %d: rc=%d can_map=%d); falling back\n",
                           __func__, devices[i], (int) rc, can_map);
            return nullptr;
        }
    }
#else
    // The chunked kernel uses __nanosleep, which is sm70+ (Volta+).
    for (size_t i = 0; i < n_devices; ++i) {
        const int cc = ggml_cuda_info().devices[devices[i]].cc;
        if (cc < GGML_CUDA_CC_VOLTA) {
            GGML_LOG_DEBUG("%s: internal AllReduce requires compute capability >= %d "
                           "(device %d has cc=%d); falling back\n",
                           __func__, GGML_CUDA_CC_VOLTA, devices[i], cc);
            return nullptr;
        }
    }
#endif // defined(GGML_USE_HIP)

    auto * p = new ggml_cuda_ar_pipeline{};
    p->n_devices        = n_devices;
    p->copy_bytes       = GGML_CUDA_AR_COPY_MAX_BYTES;
    p->copy_threshold   = ggml_cuda_ar_env_u64("GGML_CUDA_AR_COPY_THRESHOLD", GGML_CUDA_AR_COPY_THRESHOLD_DEFAULT);
    // 0 = use the per-call heuristic (default).  Non-zero env value forces a
    // fixed chunk size for diagnostics, with a floor at COPY_CHUNK_BYTES_MIN.
    p->copy_chunk_bytes = ggml_cuda_ar_env_u64("GGML_CUDA_AR_COPY_CHUNK_BYTES", 0);
    if (p->copy_chunk_bytes > 0 && p->copy_chunk_bytes < GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN) {
        GGML_LOG_WARN("%s: GGML_CUDA_AR_COPY_CHUNK_BYTES=%zu below minimum %zu; clamping\n",
                      __func__, p->copy_chunk_bytes, GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN);
        p->copy_chunk_bytes = GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN;
    }
    // Default 1: BF16 round-trip is always on for F32 inputs (any non-zero
    // ne).  Set GGML_CUDA_AR_BF16_THRESHOLD=0 to disable, or to a larger
    // byte threshold to opt out for small tensors.
    p->bf16_threshold   = ggml_cuda_ar_env_u64("GGML_CUDA_AR_BF16_THRESHOLD", 1);
    // Chunked-kernel wire for F32 reductions: bf16 (default, unchanged) or q8_0
    // (ggml_cuda_ar_kernel_q8; count % 32 == 0 only, other shapes stay bf16).
    {
        const char * cw = getenv("GGML_CUDA_AR_CHUNK_WIRE");
        if (cw != nullptr && strcmp(cw, "q8_0") == 0) {
            p->chunk_wire = GGML_TYPE_Q8_0;
        } else {
            if (cw != nullptr && cw[0] != 0 && strcmp(cw, "bf16") != 0) {
                GGML_LOG_WARN("%s: unknown GGML_CUDA_AR_CHUNK_WIRE='%s' (expected q8_0 or bf16); using bf16\n",
                              __func__, cw);
            }
            p->chunk_wire = GGML_TYPE_BF16;
        }
    }
    // Replay-safe chunked path (default off; legacy path unchanged when off).
    {
        const char * rs = getenv("GGML_CUDA_AR_REPLAY_SAFE");
        p->replay_safe = rs != nullptr && strcmp(rs, "1") == 0;
        // GGML_META_OVERLAP=1 uses the split begin/end path, whose cross-device waits sit in
        // the same per-device streams as the spinning rs kernel (2026-09-16 freeze class).
        // Same gate as ggml_backend_meta_overlap_enabled; fall back to legacy rather than risk it.
        const char * ov = getenv("GGML_META_OVERLAP");
        if (p->replay_safe && ov != nullptr && strcmp(ov, "1") == 0) {
            GGML_LOG_WARN("%s: GGML_CUDA_AR_REPLAY_SAFE=1 ignored: GGML_META_OVERLAP=1 (legacy chunked path)\n", __func__);
            p->replay_safe = false;
        }
        if (p->replay_safe && n_devices > 2) {
            GGML_LOG_WARN("%s: GGML_CUDA_AR_REPLAY_SAFE=1 ignored: the n-party path is synchronous\n", __func__);
            p->replay_safe = false;
        }
        GGML_LOG_INFO("%s: chunked AR path: %s\n", __func__, p->replay_safe ?
                      "replay-safe (device seq/ack, compute stream, no host acquire)" :
                      "legacy (host acquire_slot)");
    }
    const char * wire_env = getenv("GGML_CUDA_AR_WIRE_TYPE");
    p->wire_codec_explicit = wire_env && wire_env[0];
    p->wire_codec = ggml_cuda_ar_codec_from_name(wire_env && wire_env[0] ? wire_env : "bf16");
    if (p->wire_codec == nullptr) {
        GGML_ABORT("%s: unknown GGML_CUDA_AR_WIRE_TYPE='%s' (expected bf16, f16, f32, q8_0, ml8_4, ml8_5, ml8_6, ml8_8, or ml8_8r)",
                   __func__, wire_env ? wire_env : "");
    }
    if (p->wire_codec->elements_per_block == 0 || p->wire_codec->bytes_per_block == 0 ||
        p->wire_codec->pack_fn == nullptr || p->wire_codec->unpack_accumulate_fn == nullptr) {
        GGML_ABORT("%s: invalid AllReduce codec '%s'", __func__, p->wire_codec->name);
    }
    p->dx_bytes = (GGML_CUDA_AR_COPY_MAX_BYTES / p->wire_codec->bytes_per_block) *
                  p->wire_codec->bytes_per_block;
    if (p->dx_bytes == 0 || p->dx_bytes % p->wire_codec->bytes_per_block != 0) {
        GGML_ABORT("%s: codec '%s' does not fit the duplex slot", __func__, p->wire_codec->name);
    }
    for (size_t i = 0; i < n_devices; ++i) {
        p->devices[i] = devices[i];
        p->physical_devices[i] = ggml_cuda_info().devices[devices[i]].physical_device;
    }

    // Per-device streams and event pools.
    for (size_t i = 0; i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);

        cudaStream_t stream = nullptr;
        if (ggml_cuda_ar_stream_create(&stream) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaStreamCreateWithFlags failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        p->streams[i] = stream;

        for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE; ++s) {
            bool ok =
                cudaEventCreateWithFlags(&p->ev_pool[i][s].app, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&p->ev_pool[i][s].h2d, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&p->ev_pool[i][s].ker, cudaEventDisableTiming) == cudaSuccess;
            for (int c = 0; ok && c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                ok = cudaEventCreateWithFlags(&p->ev_pool[i][s].cpy[c], cudaEventDisableTiming) == cudaSuccess;
            }
            if (!ok) {
                GGML_LOG_ERROR("%s: cudaEventCreate failed for device %d slot %d\n",
                               __func__, p->devices[i], s);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
        }

        if (cudaEventCreateWithFlags(&p->host_large_read_done[i], cudaEventDisableTiming) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaEventCreate for host_large_read_done failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        if (cudaEventCreateWithFlags(&p->dev_tmp_kernel_done[i], cudaEventDisableTiming) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaEventCreate for dev_tmp_kernel_done failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        if (cudaEventCreateWithFlags(&p->nway_app[i], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&p->nway_d2h[i], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&p->nway_read_done[i], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&p->nway_done[i], cudaEventDisableTiming) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaEventCreate (n-party) failed for device %d\n", __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    // Arrival ring: cache-line padded so each GPU's int is on its own line.
    const size_t arrival_bytes =
        (size_t)GGML_CUDA_AR_POOL_SIZE * n_devices *
        GGML_CUDA_AR_KERNEL_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    // Device-coherent: polled from inside the chunked kernel by both GPUs.
    if (p->arrival.alloc(arrival_bytes, GGML_CUDA_AR_HOST_COHERENT) != cudaSuccess) {
        GGML_LOG_ERROR("%s: alloc for arrival ring failed (%zu bytes)\n",
                       __func__, arrival_bytes);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }
#if defined(GGML_USE_HIP)
    // HIP: zero the ring through the host handle.  This is init time -- no
    // device work references the ring yet -- and the mapping is fine-grained,
    // so plain host stores are the cheapest and most portable way to do it.
    // (hipMemset on a host-mapped pointer is accepted but relies on the
    // pointer-attribute lookup classifying it as device-accessible.)
    std::memset(p->arrival.host, 0, arrival_bytes);
#else
    ggml_cuda_set_device(p->devices[0]);
    if (cudaMemset(p->arrival.dev, 0, arrival_bytes) != cudaSuccess) {
        GGML_LOG_ERROR("%s: cudaMemset for arrival ring failed (%zu bytes)\n",
                       __func__, arrival_bytes);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }
#endif // defined(GGML_USE_HIP)

    // Replay-safe control block: host-coherent like the arrival ring, zeroed once.
    if (p->replay_safe) {
        const size_t ctl_bytes = (size_t) n_devices * GGML_CUDA_AR_CTL_RANK_BYTES;
        if (p->ctl.alloc(ctl_bytes, GGML_CUDA_AR_HOST_COHERENT) != cudaSuccess) {
            GGML_LOG_ERROR("%s: alloc for replay-safe ctl block failed (%zu bytes)\n",
                           __func__, ctl_bytes);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
#if defined(GGML_USE_HIP)
        std::memset(p->ctl.host, 0, ctl_bytes);
#else
        ggml_cuda_set_device(p->devices[0]);
        if (cudaMemset(p->ctl.dev, 0, ctl_bytes) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaMemset for replay-safe ctl block failed (%zu bytes)\n", __func__, ctl_bytes);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
#endif
    }

    // Per-device pinned staging buffers -- POOL_SIZE-deep ring so the chunked-
    // kernel can write the next slot's data while the peer is still reading
    // the previous slot's. Indexed by (slot * buf_bytes) at the call site.
    p->buf_bytes = GGML_CUDA_AR_MAX_BYTES;
    const size_t host_buf_total = (size_t) GGML_CUDA_AR_POOL_SIZE * p->buf_bytes;
    for (size_t i = 0; i < n_devices; ++i) {
        // Device-coherent: written and read directly by the chunked kernel on
        // both GPUs (no copy engine involved on this path).
        if (p->host_buf[i].alloc(host_buf_total, GGML_CUDA_AR_HOST_COHERENT) != cudaSuccess) {
            GGML_LOG_ERROR("%s: alloc for staging failed (%zu bytes)\n",
                           __func__, host_buf_total);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    // Spin-debug ring: one ggml_cuda_ar_spin_debug record per device, same
    // host-coherent allocation pattern as host_buf above -- the chunked
    // kernel writes it (once, only if it trips the spin budget) and the host
    // reads it back without a device round-trip via ggml_cuda_ar_spin_report.
    for (size_t i = 0; i < n_devices; ++i) {
        if (p->spin_dbg[i].alloc(sizeof(ggml_cuda_ar_spin_debug), GGML_CUDA_AR_HOST_COHERENT) != cudaSuccess) {
            GGML_LOG_ERROR("%s: alloc for spin-debug record failed (%zu bytes)\n",
                           __func__, sizeof(ggml_cuda_ar_spin_debug));
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        std::memset(p->spin_dbg[i].host, 0, sizeof(ggml_cuda_ar_spin_debug));
    }

    // Copy-engine path: pinned host staging + device scratch, sized for the
    // largest tensor we accept on this path (GGML_CUDA_AR_COPY_MAX_BYTES).
    // dev_tmp is single-buffered; cross-AR safety is enforced by an explicit
    // cross-stream wait in copy_impl on the prior AR's add_kernel-done event.
    for (size_t i = 0; i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        if (p->host_large[i].alloc(p->copy_bytes) != cudaSuccess) {
            GGML_LOG_ERROR("%s: alloc for large staging failed (%zu bytes)\n",
                           __func__, p->copy_bytes);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        if (cudaMalloc(reinterpret_cast<void **>(&p->dev_tmp[i]), p->copy_bytes) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaMalloc for copy scratch failed (%zu bytes) on device %d\n",
                           __func__, p->copy_bytes, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    // The chunked kernel running on device i dereferences host_buf[peer].dev and
    // the arrival ring, i.e. mapped-host device pointers obtained while some
    // *other* device was current.  That is only sound if the mapping is a single
    // process-wide virtual address (unified addressing), which both CUDA UVA and
    // ROCm provide -- in which case cudaHostGetDevicePointer returns the host
    // pointer unchanged.  If a runtime ever hands back a per-device alias,
    // cross-device use would silently read the wrong memory, so bail out to the
    // generic AllReduce instead.
    {
        std::vector<const ggml_cuda_ar_host_mapping *> shared = { &p->arrival, &p->ctl };
        for (size_t i = 0; i < n_devices; ++i) {
            shared.push_back(&p->host_buf[i]);
        }
        for (const ggml_cuda_ar_host_mapping * m : shared) {
            if (m->dev != m->host) {
                GGML_LOG_WARN("%s: mapped host pointer is not device-uniform (host=%p dev=%p); "
                              "cross-device access would be unsafe -- falling back\n",
                              __func__, (void *) m->host, (void *) m->dev);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
        }
    }

    // Duplex transport selection.  GGML_CUDA_AR_TRANSPORT = p2p | host | copy.
    // Duplex roles come from a runtime peer-access query per ordered pair (2-party only):
    // tx (the rank whose device maps the other rank's memory and pushes into / pulls from it)
    // is devices[1] when it can reach devices[0] -- tried first, so a layout where both
    // directions work is unchanged -- else devices[0] when it can reach devices[1].
    // Default: p2p when some direction is accessible, else host.  "copy" is the legacy
    // synchronous copy-engine path, kept selectable so a baseline can be re-run.
    {
        bool peer_ok = false;
        if (n_devices == 2) {
            auto can_access = [p](int from, int to) -> bool {
                int can = 0;
                ggml_cuda_set_device(p->devices[from]);
                const bool ok = cudaDeviceCanAccessPeer(&can, p->physical_devices[from], p->physical_devices[to]) == cudaSuccess && can;
                (void) cudaGetLastError();
                return ok;
            };
            int tx = -1;
            if (can_access(1, 0)) {
                tx = 1;
            } else if (can_access(0, 1)) {
                tx = 0;
            }
            if (tx >= 0) {
                const int rx = 1 - tx;
                p->p2p_tx = tx;
                p->p2p_rx = rx;
                ggml_cuda_set_device(p->devices[tx]);
                cudaError_t rc = cudaDeviceEnablePeerAccess(p->physical_devices[rx], 0);
                if (rc == cudaErrorPeerAccessAlreadyEnabled) {
                    rc = cudaSuccess;
                }
                (void) cudaGetLastError();
                peer_ok = rc == cudaSuccess;
            }
        }

        const char * env = getenv("GGML_CUDA_AR_TRANSPORT");
        std::string  env_str = env ? env : "";
        if (env_str == "copy") {
            p->transport = GGML_CUDA_AR_TRANSPORT_COPY;
        } else if (env_str == "host") {
            p->transport = GGML_CUDA_AR_TRANSPORT_HOST;
        } else if (env_str == "p2p") {
            if (!peer_ok) {
                GGML_LOG_WARN("%s: GGML_CUDA_AR_TRANSPORT=p2p but no duplex peer-access direction is available "
                              "(n_devices=%d); using host\n", __func__, (int) n_devices);
            }
            p->transport = peer_ok ? GGML_CUDA_AR_TRANSPORT_P2P : GGML_CUDA_AR_TRANSPORT_HOST;
        } else {
            if (!env_str.empty()) {
                GGML_LOG_WARN("%s: unknown GGML_CUDA_AR_TRANSPORT value '%s'; using default\n", __func__, env);
            }
            p->transport = peer_ok ? GGML_CUDA_AR_TRANSPORT_P2P : GGML_CUDA_AR_TRANSPORT_HOST;
        }

        if (n_devices > 2 && p->transport == GGML_CUDA_AR_TRANSPORT_COPY) {
            // The n-party path (ggml_cuda_ar_allreduce_nway) runs every op; the duplex buffers are
            // allocated for any non-copy transport, so use host rather than leave them unallocated.
            GGML_LOG_WARN("%s: GGML_CUDA_AR_TRANSPORT=copy is 2-party only for n_devices=%d; using host\n",
                          __func__, (int) n_devices);
            p->transport = GGML_CUDA_AR_TRANSPORT_HOST;
        }

        // rx -> tx leg strategy.  GGML_CUDA_AR_P2P_PULL: 0 (default) =
        // host-staged bounce (the previously shipped behaviour), 1 =
        // dedicated pull-copy kernel on r1's in-stream (measured to regress
        // 8k prefill from ~1024 to ~852 t/s on the rig -- the pull kernel
        // occupies the latency-critical device's CUs on a latency-bound peer read
        // where host staging uses idle DMA engines -- kept for A/B, not the
        // default), 2 = r1's unpack kernel reads rx's send buffer directly
        // in end(). Only meaningful when p2p was actually selected above
        // (peer_ok); an A/B without a rebuild.
        {
            const char * pull_env = getenv("GGML_CUDA_AR_P2P_PULL");
            int pull_mode = 0;
            if (pull_env && pull_env[0]) {
                pull_mode = atoi(pull_env);
                if (pull_mode < 0 || pull_mode > 2) {
                    GGML_LOG_WARN("%s: GGML_CUDA_AR_P2P_PULL='%s' out of range [0,2]; using default (0)\n",
                                  __func__, pull_env);
                    pull_mode = 0;
                }
            }
            p->p2p_pull_mode = p->transport == GGML_CUDA_AR_TRANSPORT_P2P
                ? static_cast<ggml_cuda_ar_p2p_pull_mode>(pull_mode)
                : GGML_CUDA_AR_P2P_PULL_HOST;
        }

        // The duplex transports keep the same copy_threshold as the legacy
        // path: below it, small reductions still take the chunked kernel.
        //
        // This was previously forced to 0 here, routing every size class
        // through the async path, on the theory that the duplex transports
        // made the chunked kernel redundant.  Measured on 2026-09-08
        // (two-GPU rig, peer link over an external bus, 27B-class Q8, tensor split 68/32),
        // that cost decode and bought nothing:
        //
        //   arm                      pp512 t/s   tg128 t/s
        //   copy (threshold 1 MiB)      612        20.66
        //   p2p  (threshold 0)          730        17.85
        //   p2p  (threshold 1 MiB)      729        20.76
        //   host (threshold 0)          727        14.26
        //
        // The decode reduction is one token x n_embd (10 KB on the bf16 wire
        // at n_embd=5120), ~100x below the threshold, so zeroing it moved
        // decode off the chunked kernel -- whose in-kernel spin exists
        // precisely for that latency-sensitive shape -- and onto the async
        // path, for a flat ~7.4 ms/token penalty at every KV depth.  Prefill
        // is unaffected either way: at n_ubatch 512 the reduction is 5.2 MB,
        // above the threshold, so it takes the duplex path regardless.  The
        // crossover sits at ~102 tokens.
    }

    p->dx_call      = 0;
    p->dx_in_flight = 0;
    if (p->transport != GGML_CUDA_AR_TRANSPORT_COPY) {
        const size_t dx_total = (size_t) GGML_CUDA_AR_DX_SLOTS * p->dx_bytes;
        // GGML_CUDA_AR_SINGLE_STREAM (default 1, 2026-09-18): run the inbound (H2D pull /
        // peer-recv) work on the SAME stream as the outbound work instead of a third
        // stream. gfx12 gives a process ~3 usable compute queues per device before the HWS
        // time-slices (KFD num_cp_queues=4, one taken by the runtime's own queue); with
        // GPU_MAX_HW_QUEUES=2 a third stream lands on the compute queue by round-robin and
        // its cross-device waits ("in<-sent_peer") become barrier packets in front of the
        // other slot's compute. Measured on qwen38-27b-ml84-tp 8k: every extra stream on
        // the peer-attached device costs (expander side stream -160 pp; priority AR streams -50%).
        // =0 restores the separate in-stream.
        static const bool single_stream = [] {
            const char * e = std::getenv("GGML_CUDA_AR_SINGLE_STREAM");
            return e == nullptr || std::strcmp(e, "0") != 0;
        }();
        for (size_t i = 0; i < n_devices; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            if (single_stream) {
                p->streams_in[i] = p->streams[i];
                p->streams_in_shared = true;
            } else if (ggml_cuda_ar_stream_create(&p->streams_in[i]) != cudaSuccess) {
                GGML_LOG_ERROR("%s: cudaStreamCreateWithFlags (in) failed for device %d\n", __func__, p->devices[i]);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
            if (cudaMalloc(reinterpret_cast<void **>(&p->dx_send[i]), dx_total) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void **>(&p->dx_recv[i]), dx_total) != cudaSuccess) {
                GGML_LOG_ERROR("%s: cudaMalloc for duplex send/recv failed (%zu bytes) on device %d\n",
                               __func__, dx_total, p->devices[i]);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
            // SDMA-only staging: default coherence, ordering comes from events.
            if (p->dx_staging[i].alloc(dx_total) != cudaSuccess) {
                GGML_LOG_ERROR("%s: alloc for duplex staging failed (%zu bytes)\n", __func__, dx_total);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
            for (int s = 0; s < GGML_CUDA_AR_DX_HIST; ++s) {
                ggml_cuda_ar_dx_slot & ev = p->dx_ev[i][s];
                const bool ok =
                    cudaEventCreateWithFlags(&ev.app,   cudaEventDisableTiming) == cudaSuccess &&
                    cudaEventCreateWithFlags(&ev.sent,  cudaEventDisableTiming) == cudaSuccess &&
                    cudaEventCreateWithFlags(&ev.recvd, cudaEventDisableTiming) == cudaSuccess &&
                    cudaEventCreateWithFlags(&ev.freed, cudaEventDisableTiming) == cudaSuccess;
                if (!ok) {
                    GGML_LOG_ERROR("%s: cudaEventCreate (duplex) failed for device %d slot %d\n",
                                   __func__, p->devices[i], s);
                    ggml_cuda_ar_pipeline_free(p);
                    return nullptr;
                }
            }
        }
    }

    const char * transport_name = n_devices > 2 ? "n-party staged via pinned host (synchronous)" :
        p->transport == GGML_CUDA_AR_TRANSPORT_P2P  ?
            (p->p2p_pull_mode == GGML_CUDA_AR_P2P_PULL_COPY_KERNEL   ? "p2p (tx pushes into rx, tx in-stream pull-copy kernel reads rx's send buffer)" :
             p->p2p_pull_mode == GGML_CUDA_AR_P2P_PULL_DIRECT_UNPACK ? "p2p (tx pushes into rx, tx unpack-kernel reads rx's send buffer directly in end())" :
                                                                       "p2p (tx pushes into rx, tx pulls via host staging)") :
        p->transport == GGML_CUDA_AR_TRANSPORT_HOST ? "host (duplex via host staging)" :
                                                      "copy (legacy copy-engine bounce)";
    GGML_LOG_INFO("%s: initialized AllReduce pipeline: %zu GPUs, "
                  "%zu KB chunked kernel staging + %zu MB copy-engine staging per GPU, "
                  "transport=%s, copy_threshold=%zu, wire_codec=%s (%.1f bits/element), chunk_wire=%s\n",
                  __func__, n_devices, p->buf_bytes >> 10, p->copy_bytes >> 20,
                  transport_name, p->copy_threshold, p->wire_codec->name,
                  8.0 * p->wire_codec->bytes_per_block / p->wire_codec->elements_per_block,
                  ggml_type_name(p->chunk_wire));

    if (p->transport == GGML_CUDA_AR_TRANSPORT_P2P) {
        GGML_LOG_INFO("%s: duplex roles: tx=rank %d (device %d) pushes into rx=rank %d (device %d)\n",
                      __func__, p->p2p_tx, p->devices[p->p2p_tx], p->p2p_rx, p->devices[p->p2p_rx]);
    }

    // Chunked-kernel spin budget: GGML_CUDA_AR_SPIN_BUDGET_S, seconds as a
    // double; 0 disables (spin unbounded, the original behaviour). Converted
    // per device to wall_clock64() ticks (hipDeviceAttributeWallClockRate is
    // in kHz and differs between GPU generations) so the kernel launch
    // just passes a plain uint64_t.
    {
        const double spin_budget_s = ggml_cuda_ar_env_f64("GGML_CUDA_AR_SPIN_BUDGET_S", 10.0);
        for (int i = 0; i < p->n_devices; ++i) {
            int khz = 0;
#if defined(GGML_USE_HIP)
            // Raw query on the physical ordinal; wp_wall_clock_khz holds the documented 100 MHz fallback.
            khz = (int) wp_wall_clock_khz(p->physical_devices[i]);
#else
            // No wall_clock64() outside HIP: the kernel uses a flat iteration
            // cap and this rate only scales the debug-dump elapsed_ms.
            khz = 100000;
#endif // defined(GGML_USE_HIP)
            p->spin_clock_khz[i]     = khz;
            p->spin_budget_cycles[i] = spin_budget_s > 0.0 ? (uint64_t) (spin_budget_s * 1000.0 * (double) khz) : 0;
            fprintf(stderr, "wp ar-spin: dev=%d budget=%.1f s clock=%d kHz (GGML_CUDA_AR_SPIN_BUDGET_S)\n", i, spin_budget_s, khz);
        }
    }

    // Stall watchdog: off unless GGML_CUDA_AR_WATCHDOG_S is set. Started
    // last, after everything the dump reads from is already initialized.
    p->wd_seconds = ggml_cuda_ar_env_u64("GGML_CUDA_AR_WATCHDOG_S", 0);
    if (p->wd_seconds > 0) {
        const char * action = getenv("GGML_CUDA_AR_WATCHDOG_ACTION");
        p->wd_abort = action && std::string(action) == "abort";
        if (!p->wd_abort) {
            ggml_cuda_ar_stall_bt_install();
        }
        p->wd_stop.store(false, std::memory_order_relaxed);
        p->wd_thread = std::thread(ggml_cuda_ar_watchdog_main, p);
        // GGML_LOG_INFO is dropped at llama-server's default verbosity --
        // common_log_get_verbosity() maps GGML_LOG_LEVEL_INFO to
        // LOG_LEVEL_TRACE (4), which is above the LOG_DEFAULT_LLAMA (3)
        // threshold, so common_log_default_callback() never queues it. Use
        // the same raw fprintf(stderr, ...) the "wp hip-graphs" stats line
        // uses so this reaches the journal unconditionally, like that line
        // does.
        fprintf(stderr, "wp ar-watchdog: armed, N=%llu s, action=%s\n",
                      (unsigned long long) p->wd_seconds, p->wd_abort ? "abort" : "dump");
    }

    // Register for ggml_cuda_ar_dump_state and install the atexit/SIGABRT
    // hooks that call it (idempotent process-wide; see the function).
    ggml_cuda_ar_registry_add(p);
    ggml_cuda_ar_install_dump_handlers();

    return p;
}

void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * p) {
    if (!p) {
        return;
    }

    // Deregister before tearing down: the atexit/SIGABRT hooks installed by
    // ggml_cuda_ar_install_dump_handlers() read the registry at any point in
    // the process lifetime, so a freed pipeline must not be left in it.
    ggml_cuda_ar_registry_remove(p);

    if (p->wd_thread.joinable()) {
        p->wd_stop.store(true, std::memory_order_relaxed);
        p->wd_thread.join();
    }

    // Drain all in-flight kernels before tearing down resources.  wd_thread is
    // already joined above, but keep the marker discipline uniform with the
    // rest of the file.
    for (int i = 0; i < p->n_devices; ++i) {
        if (p->streams[i]) {
            ggml_cuda_set_device(p->devices[i]);
            p->wd_host_wait_dev.store(i, std::memory_order_relaxed);
            p->wd_host_wait_slot.store(-1, std::memory_order_relaxed);
            p->wd_host_wait.store("pipeline_free:streams", std::memory_order_relaxed);
            const cudaError_t sync_rc = cudaStreamSynchronize(p->streams[i]);
            if (sync_rc != cudaSuccess) {
                ggml_cuda_ar_spin_report(p);
            }
            p->wd_host_wait.store(nullptr, std::memory_order_relaxed);
            CUDA_CHECK(sync_rc);
        }
        if (p->streams_in[i]) {
            ggml_cuda_set_device(p->devices[i]);
            p->wd_host_wait_dev.store(i, std::memory_order_relaxed);
            p->wd_host_wait_slot.store(-1, std::memory_order_relaxed);
            p->wd_host_wait.store("pipeline_free:streams_in", std::memory_order_relaxed);
            const cudaError_t sync_in_rc = cudaStreamSynchronize(p->streams_in[i]);
            if (sync_in_rc != cudaSuccess) {
                ggml_cuda_ar_spin_report(p);
            }
            p->wd_host_wait.store(nullptr, std::memory_order_relaxed);
            CUDA_CHECK(sync_in_rc);
        }
    }

    for (int i = 0; i < p->n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        if (p->dx_send[i]) { cudaFree(p->dx_send[i]); }
        if (p->dx_recv[i]) { cudaFree(p->dx_recv[i]); }
        p->dx_staging[i].free();
        for (int s = 0; s < GGML_CUDA_AR_DX_HIST; ++s) {
            ggml_cuda_ar_dx_slot & ev = p->dx_ev[i][s];
            if (ev.app)   { cudaEventDestroy(ev.app); }
            if (ev.sent)  { cudaEventDestroy(ev.sent); }
            if (ev.recvd) { cudaEventDestroy(ev.recvd); }
            if (ev.freed) { cudaEventDestroy(ev.freed); }
        }
        if (p->streams_in[i] && !p->streams_in_shared) { cudaStreamDestroy(p->streams_in[i]); }
    }

    for (int i = 0; i < p->n_devices; ++i) {
        p->host_buf[i].free();
        p->host_large[i].free();
        p->spin_dbg[i].free();
        if (p->dev_tmp[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaFree(p->dev_tmp[i]));
        }
        ggml_cuda_set_device(p->devices[i]);
        for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE; ++s) {
            if (p->ev_pool[i][s].app) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].app)); }
            for (int c = 0; c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                if (p->ev_pool[i][s].cpy[c]) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].cpy[c])); }
            }
            if (p->ev_pool[i][s].h2d) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].h2d)); }
            if (p->ev_pool[i][s].ker) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].ker)); }
        }
        if (p->host_large_read_done[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventDestroy(p->host_large_read_done[i]));
        }
        if (p->dev_tmp_kernel_done[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventDestroy(p->dev_tmp_kernel_done[i]));
        }
        if (p->nway_app[i] || p->nway_d2h[i] || p->nway_read_done[i] || p->nway_done[i]) {
            ggml_cuda_set_device(p->devices[i]);
            for (cudaEvent_t ev : { p->nway_app[i], p->nway_d2h[i], p->nway_read_done[i], p->nway_done[i] }) {
                if (ev) { CUDA_CHECK(cudaEventDestroy(ev)); }
            }
        }
        if (p->streams[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamDestroy(p->streams[i]));
        }
    }
    p->arrival.free();
    p->ctl.free();
    delete p;
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

// Asymmetric copy_impl: data sent over PCIe in T_src precision (one element of
// nbytes per ne element); accumulated locally into a T_dst buffer.  When
// T_src == T_dst this is the original homogeneous reduction.  When they differ
// (e.g. BF16 wire / F32 accumulator) the add kernel rounds dst through T_src
// for bit-equivalence between GPUs and we skip the otherwise-needed
// post-conversion entirely.
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_impl(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne,
        size_t                  nbytes) {
    GGML_ASSERT(p->n_devices == 2);
    GGML_ASSERT(nbytes <= p->copy_bytes);
    GGML_ASSERT(ne <= std::numeric_limits<int>::max());

    const size_t chunk_bytes = ggml_cuda_ar_chunk_bytes(p, nbytes);
    GGML_ASSERT(chunk_bytes > 0);

    const int slot = ggml_cuda_ar_acquire_slot(p).slot;
    const size_t copy_chunks = (nbytes + chunk_bytes - 1) / chunk_bytes;
    GGML_ASSERT(copy_chunks <= GGML_CUDA_AR_COPY_MAX_CHUNKS);

    ggml_backend_cuda_context * cuda_ctx[2] = {};

    // Stage 1: both GPUs copy their local contribution to pinned host memory.
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx[i]->device == p->devices[i]);

        ggml_cuda_ar_wait_for_compute(p, cuda_ctx[i], i, slot);

        // Wait for peer's H2D from our host_large[i] (recorded in the
        // previous AR's stage 2) to complete before we overwrite host_large[i].
        // host_large_read_done[peer] = peer finished reading host_large[i].
        // No-op on the first AR -- no prior record exists.
        if (p->host_large_read_done_valid) {
            const int peer = 1 - i;
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->host_large_read_done[peer]));
        }

        if (!compute[i]) {
            CUDA_CHECK(cudaMemsetAsync(src_buf[i], 0, nbytes, p->streams[i]));
        }

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t offset = c * chunk_bytes;
            const size_t this_bytes = (nbytes - offset) < chunk_bytes ?
                (nbytes - offset) : chunk_bytes;

            CUDA_CHECK(cudaMemcpyAsync(
                p->host_large[i].host + offset, reinterpret_cast<char *>(src_buf[i]) + offset, this_bytes,
                cudaMemcpyDeviceToHost, p->streams[i]));
            CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].cpy[c], p->streams[i]));
        }
    }

    // Stage 2: each GPU waits for each peer D2H chunk, pulls that chunk back to
    // local device scratch (dev_tmp), then performs one device-local add over
    // the assembled peer tensor.  The H2Ds run on the AR stream (copy engine)
    // and the add_kernel runs on the caller's compute stream, so the AR stream
    // stays pure-copy and avoids an in-stream copy->compute engine switch every
    // AR.  dev_tmp is single-buffered: the AR stream waits cross-stream on the
    // prior AR's add_kernel-done event before overwriting it.
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);

        // Wait for the previous AR's add_kernel (on the compute stream) to
        // finish reading dev_tmp before our H2D overwrites it.  No-op on the
        // first copy_impl call.
        if (p->dev_tmp_kernel_done_valid) {
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->dev_tmp_kernel_done[i]));
        }

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t offset = c * chunk_bytes;
            const size_t this_bytes = (nbytes - offset) < chunk_bytes ?
                (nbytes - offset) : chunk_bytes;

            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->ev_pool[peer][slot].cpy[c]));
            CUDA_CHECK(cudaMemcpyAsync(
                p->dev_tmp[i] + offset, p->host_large[peer].host + offset, this_bytes,
                cudaMemcpyHostToDevice, p->streams[i]));
        }

        // Mark our reads of host_large[peer] complete so peer's next AR can
        // safely overwrite it.
        CUDA_CHECK(cudaEventRecord(p->host_large_read_done[i], p->streams[i]));

        // Hand off from AR stream (copy engine) to compute stream: compute
        // stream waits for all H2Ds to finish, then runs the add_kernel.
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].h2d, p->streams[i]));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[i][slot].h2d));

        const int block_size = 256;
        int n_blocks = (int) ((ne + block_size - 1) / block_size);
        if (n_blocks > 1024) {
            n_blocks = 1024;
        }
        ggml_cuda_ar_add_kernel<T_dst, T_src><<<n_blocks, block_size, 0, cuda_ctx[i]->stream()>>>(
            dst_buf[i],
            reinterpret_cast<const T_src *>(p->dev_tmp[i]),
            (int) ne);
        CUDA_CHECK(cudaGetLastError());

        // Record dev_tmp-released on the compute stream so the next copy_impl
        // can wait for the kernel to finish before overwriting dev_tmp.  Also
        // record AR-done as ev.ker for acquire_slot's pool-wraparound sync.
        CUDA_CHECK(cudaEventRecord(p->dev_tmp_kernel_done[i], cuda_ctx[i]->stream()));
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, cuda_ctx[i]->stream()));
    }
    p->host_large_read_done_valid = true;
    p->dev_tmp_kernel_done_valid = true;

    return true;
}

// Outer-level chunker: copy_impl handles up to copy_bytes per call (limited by
// the host_large / dev_tmp allocation size).  When the full AR exceeds that,
// slice the tensor into copy_bytes-sized pieces and call copy_impl repeatedly.
// Each slice goes through its own stage 1 -> stage 2 cycle and acquires its own
// slot, so cross-AR fences and pool wraparound work the same way as for any
// other sequence of small ARs.
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_outer(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne) {
    const int64_t outer_max_elems = (int64_t) (p->copy_bytes / sizeof(T_src));
    GGML_ASSERT(outer_max_elems > 0);

    bool ok = true;
    for (int64_t outer_start = 0; outer_start < ne && ok; outer_start += outer_max_elems) {
        const int64_t outer_ne     = std::min(outer_max_elems, ne - outer_start);
        const size_t  outer_nbytes = (size_t) outer_ne * sizeof(T_src);

        T_src * src[GGML_CUDA_MAX_DEVICES] = {};
        T_dst * dst[GGML_CUDA_MAX_DEVICES] = {};
        for (int i = 0; i < p->n_devices; ++i) {
            src[i] = src_buf[i] + outer_start;
            dst[i] = dst_buf[i] + outer_start;
        }
        ok = ggml_cuda_ar_allreduce_copy_impl<T_src, T_dst>(
            p, backends, src, dst, compute, outer_ne, outer_nbytes);
    }
    return ok;
}

// Replay-safe chunk launch on device i (GGML_CUDA_AR_REPLAY_SAFE=1): the _rs AR
// kernel then the seq bump, both on `stream`. Nothing here touches the host: no
// acquire_slot, no events, no watchdog bookkeeping, no logging. Kernel arguments
// are identical for every call, so the sequence is capturable and replayable.
static void ggml_cuda_ar_launch_rs(
        ggml_cuda_ar_pipeline * p, int i, cudaStream_t stream, void * data,
        size_t chunk_elems, ggml_type input_type, bool use_bf16, bool chunk_q8) {
    const int peer = 1 - i;
    const int count = static_cast<int>(chunk_elems);
    const size_t buf_bytes = p->buf_bytes;
    int *       seq_mine  = reinterpret_cast<int *>(p->ctl.dev + (size_t) i    * GGML_CUDA_AR_CTL_RANK_BYTES);
    int *       ack_mine  = reinterpret_cast<int *>(p->ctl.dev + (size_t) i    * GGML_CUDA_AR_CTL_RANK_BYTES
                                                   + GGML_CUDA_AR_ARRIVAL_STRIDE);
    const int * ack_other = reinterpret_cast<const int *>(p->ctl.dev + (size_t) peer * GGML_CUDA_AR_CTL_RANK_BYTES
                                                   + GGML_CUDA_AR_ARRIVAL_STRIDE);
    char *      arrival   = reinterpret_cast<char *>(p->arrival.dev);
    volatile ggml_cuda_ar_spin_debug * dbg = reinterpret_cast<volatile ggml_cuda_ar_spin_debug *>(p->spin_dbg[i].dev);
    const uint64_t budget = p->spin_budget_cycles[i];
    const int pool = GGML_CUDA_AR_POOL_SIZE;

#define LAUNCH_AR_RS_KERNEL(T_dst, T_wire) \
        ggml_cuda_ar_kernel_rs<T_dst, T_wire><<<dim3(GGML_CUDA_AR_KERNEL_BLOCKS), dim3(256), 0, stream>>>( \
            reinterpret_cast<const T_dst *>(data), \
            reinterpret_cast<T_dst *>(data), \
            reinterpret_cast<char *>(p->host_buf[i].dev), \
            reinterpret_cast<const char *>(p->host_buf[peer].dev), \
            buf_bytes, count, arrival, p->n_devices, i, peer, pool, \
            seq_mine, ack_other, dbg, budget)

    if (chunk_q8) {
        ggml_cuda_ar_kernel_q8_rs<<<dim3(GGML_CUDA_AR_KERNEL_BLOCKS), dim3(256), 0, stream>>>(
            reinterpret_cast<const float *>(data),
            reinterpret_cast<float *>(data),
            reinterpret_cast<char *>(p->host_buf[i].dev),
            reinterpret_cast<const char *>(p->host_buf[peer].dev),
            buf_bytes, count, arrival, p->n_devices, i, peer, pool,
            seq_mine, ack_other, dbg, budget);
    } else if (use_bf16) {
        GGML_ASSERT(input_type == GGML_TYPE_F32);
        LAUNCH_AR_RS_KERNEL(float, nv_bfloat16);
    } else {
        switch (input_type) {
            case GGML_TYPE_F32:  LAUNCH_AR_RS_KERNEL(float,       float);       break;
            case GGML_TYPE_F16:  LAUNCH_AR_RS_KERNEL(half,        half);        break;
            case GGML_TYPE_BF16: LAUNCH_AR_RS_KERNEL(nv_bfloat16, nv_bfloat16); break;
            default: GGML_ASSERT(false);
        }
    }
#undef LAUNCH_AR_RS_KERNEL

    ggml_cuda_ar_seq_bump_kernel<<<dim3(1), dim3(1), 0, stream>>>(seq_mine, ack_mine, pool);
    CUDA_CHECK(cudaGetLastError());
}

// Legacy synchronous entry: chunked spin kernel (small) or copy-engine host
// bounce (large), selected by use_copy_engine.  Everything is ordered on the
// caller's compute streams before this returns (host event syncs inside
// acquire_slot), so it may also serve as the fallback for calls the duplex
// transport cannot take asynchronously.
static bool ggml_cuda_ar_allreduce_sync(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors,
        const bool              use_copy_engine) {
    GGML_ASSERT(p != nullptr);

    const int n = p->n_devices;
    GGML_ASSERT(n == 2);

    const ggml_type input_type = tensors[0]->type;
    GGML_ASSERT(input_type == GGML_TYPE_F32 || input_type == GGML_TYPE_F16 || input_type == GGML_TYPE_BF16);

    const int64_t ne = ggml_nelements(tensors[0]);
    GGML_ASSERT(ne > 0);

    const size_t   input_nbytes = ggml_nbytes(tensors[0]);

    // BF16 round-trip: F32 inputs >= bf16_threshold are converted to BF16 for
    // the reduction (chunked or copy-engine), halving on-wire bytes. Matches
    // NCCL's behaviour. The pre-conversion zeroes inactive shards so the
    // inner paths see them as already-prepared compute tensors.
    // q8_0 chunked wire (GGML_CUDA_AR_CHUNK_WIRE=q8_0): chunked-kernel F32
    // reductions whose count is a whole number of q8 blocks. Everything else
    // (copy engine, other dtypes, count % 32 != 0) keeps the bf16 selection.
    const bool chunk_q8 =
        !use_copy_engine &&
        p->chunk_wire == GGML_TYPE_Q8_0 &&
        input_type == GGML_TYPE_F32 &&
        ne % QK8_0 == 0;
    const bool use_bf16 =
        !chunk_q8 &&
        input_type == GGML_TYPE_F32 &&
        p->bf16_threshold > 0 &&
        input_nbytes >= p->bf16_threshold;

    const ggml_type kernel_type = use_bf16 ? GGML_TYPE_BF16 : input_type;
    const size_t    type_size   = ggml_type_size(kernel_type);
    GGML_ASSERT(p->buf_bytes >= type_size);
    const size_t    nbytes      = (size_t) ne * type_size;

    bool compute_flag[GGML_CUDA_MAX_DEVICES] = {};
    for (int i = 0; i < n; ++i) {
        compute_flag[i] = (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    }

    // BF16 inactive-shard zeroing: when use_bf16 is on, the combined kernel
    // (chunked kernel path) and the combined add kernel (copy_engine path)
    // both accumulate into the F32 tensor data directly, so an inactive
    // shard's accumulator must start at zero.
    if (use_bf16) {
        for (int i = 0; i < n; ++i) {
            if (!compute_flag[i]) {
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                ggml_cuda_set_device(p->devices[i]);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, (size_t) ne * sizeof(float), cuda_ctx->stream()));
            }
        }
    }

    // Pre-convert F32 -> BF16 into bf16_tmp ONLY for the copy_engine + use_bf16
    // path; the chunked kernel path's combined kernel does the conversion
    // inline as it writes to host_buf.
    ggml_cuda_pool_alloc<nv_bfloat16> bf16_tmp[GGML_CUDA_MAX_DEVICES];
    void * copy_src_ptr[GGML_CUDA_MAX_DEVICES] = {};

    if (use_copy_engine && use_bf16) {
        to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
        for (int i = 0; i < n; ++i) {
            auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            GGML_ASSERT(cuda_ctx->device == p->devices[i]);
            bf16_tmp[i].pool = &cuda_ctx->pool();
            bf16_tmp[i].alloc(ne);
            ggml_cuda_set_device(p->devices[i]);
            if (compute_flag[i]) {
                to_bf16(tensors[i]->data, bf16_tmp[i].get(), ne, cuda_ctx->stream());
                CUDA_CHECK(cudaGetLastError());
            } else {
                CUDA_CHECK(cudaMemsetAsync(bf16_tmp[i].get(), 0, nbytes, cuda_ctx->stream()));
            }
            copy_src_ptr[i] = bf16_tmp[i].get();
        }
    }

    bool ok = true;
    if (use_copy_engine) {
        // After up-front BF16 conversion, the tmp buffers already hold the
        // (possibly zeroed-for-inactive) data, so the inner path can treat
        // every shard as compute.
        bool inner_compute[GGML_CUDA_MAX_DEVICES];
        for (int i = 0; i < n; ++i) {
            inner_compute[i] = use_bf16 ? true : compute_flag[i];
        }

        // Dispatch into copy_impl with explicit src/dst types.  When use_bf16
        // is on, the wire type is BF16 (src = bf16_tmp) and the accumulator
        // is F32 (dst = tensors[i]->data); the combined add kernel rounds dst
        // through BF16 for bit-equivalence and writes F32 directly, so no
        // post-conversion is needed.  Otherwise src == dst (same native type).
        if (use_bf16) {
            GGML_ASSERT(kernel_type == GGML_TYPE_BF16);
            nv_bfloat16 * src[GGML_CUDA_MAX_DEVICES] = {};
            float       * dst[GGML_CUDA_MAX_DEVICES] = {};
            for (int i = 0; i < n; ++i) {
                src[i] = static_cast<nv_bfloat16 *>(copy_src_ptr[i]);
                dst[i] = static_cast<float *>(tensors[i]->data);
            }
            ok = ggml_cuda_ar_allreduce_copy_outer<nv_bfloat16, float>(
                p, backends, src, dst, inner_compute, ne);
        } else {
            switch (kernel_type) {
                case GGML_TYPE_F32: {
                    float * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<float *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<float, float>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                case GGML_TYPE_BF16: {
                    nv_bfloat16 * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<nv_bfloat16 *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<nv_bfloat16, nv_bfloat16>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                case GGML_TYPE_F16: {
                    half * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<half *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<half, half>(
                        p, backends, buf, buf, inner_compute, ne);
                    break;
                }
                default:
                    GGML_ASSERT(false);
            }
        }
    } else {
        // host_buf carries T_wire-typed data; max_chunk_elems is the count that
        // fits in one host_buf at the wire size.
        // q8 chunks: max elements whose 34-byte-per-block wire image fits one slot.
        const size_t max_chunk_elems = chunk_q8 ?
            ggml_cuda_ar_q8_max_elems(p->buf_bytes) : p->buf_bytes / type_size;
        const size_t input_type_size = ggml_type_size(input_type);

        // Chunked kernel placement (2026-09-16, the 09-13 "cycle" finding):
        // this kernel spins in phase 2 until the PEER's arrival token lands.
        // Launched on the caller's compute stream it sits in the same FIFO as
        // the duplex path's cross-device cudaStreamWaitEvent()s (dx end()),
        // so with a dx op in flight (GGML_META_OVERLAP rolling) one rank's
        // spinner can queue behind a wait that transitively depends on the
        // other rank draining past ITS spinner -- both devices busy, neither
        // arrival ring advancing, the 09-13/09-15/09-16 freezes. Running it
        // on the pipeline's own non-blocking AR stream (the copy-engine path's
        // existing handshake: ev.app compute->AR, ev.ker AR->compute) keeps
        // the spinner out of that FIFO. GGML_CUDA_AR_CHUNK_STREAM=0 restores
        // the compute-stream launch for A/B (it measured a small tg cost on
        // 09-08, which is why the compute stream was chosen then).
        static const bool chunk_on_ar_stream = [] {
            const char * e = std::getenv("GGML_CUDA_AR_CHUNK_STREAM");
            return e != nullptr && e[0] == '1';   // default off: no effect on the 16k wedge, ~2 t/s tg cost
        }();
        for (int64_t chunk_start = 0; chunk_start < ne; chunk_start += (int64_t) max_chunk_elems) {
            const size_t remaining_elems = (size_t) (ne - chunk_start);
            const size_t chunk_elems = remaining_elems < max_chunk_elems ? remaining_elems : max_chunk_elems;
            const size_t chunk_dst_bytes  = chunk_elems * input_type_size;

            // Replay-safe: slot and token come from the device seq word; no host state.
            const auto [slot, token] = p->replay_safe ? ggml_cuda_ar_slot_info{ 0, 0 }
                                                      : ggml_cuda_ar_acquire_slot(p);
            const bool last_chunk = chunk_start + (int64_t) chunk_elems == ne;

            for (int i = 0; i < n; ++i) {
                const int peer = 1 - i;  // valid for n == 2 only
                ggml_cuda_set_device(p->devices[i]);
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                cudaStream_t compute_stream = cuda_ctx->stream();

                char * data = static_cast<char *>(tensors[i]->data) + chunk_start * (int64_t) input_type_size;

                // Match NCCL/meta-backend semantics: inactive shards contribute
                // zeros.  On the BF16 path the F32 tensor data was already
                // zeroed up-front (above), so per-chunk zeroing isn't needed.
                if (!compute_flag[i] && !use_bf16) {
                    CUDA_CHECK(cudaMemsetAsync(data, 0, chunk_dst_bytes, compute_stream));
                }

                if (p->replay_safe) {
                    // Compute stream only: no fork/join events, no watchdog/trace stores.
                    ggml_cuda_ar_launch_rs(p, i, compute_stream, data, chunk_elems,
                                           input_type, use_bf16, chunk_q8);
                    continue;
                }

                cudaStream_t stream = compute_stream;
                if (chunk_on_ar_stream) {
                    // AR stream picks up after everything queued on the compute
                    // stream so far (the reduce input is complete).
                    ggml_cuda_ar_wait_for_compute(p, cuda_ctx, i, slot);
                    stream = p->streams[i];
                }

#define LAUNCH_AR_KERNEL(T_dst, T_wire) \
                ggml_cuda_ar_kernel<T_dst, T_wire><<<dim3(GGML_CUDA_AR_KERNEL_BLOCKS), dim3(256), 0, stream>>>( \
                    reinterpret_cast<const T_dst *>(data), \
                    reinterpret_cast<T_dst *>(data), \
                    reinterpret_cast<T_wire *>(p->host_buf[i].dev + (size_t) slot * p->buf_bytes), \
                    reinterpret_cast<const T_wire *>(p->host_buf[peer].dev + (size_t) slot * p->buf_bytes), \
                    static_cast<int>(chunk_elems), \
                    ggml_cuda_ar_arrival_ptr(p, slot, i), \
                    ggml_cuda_ar_arrival_ptr(p, slot, peer), \
                    token, \
                    i, \
                    slot, \
                    reinterpret_cast<volatile ggml_cuda_ar_spin_debug *>(p->spin_dbg[i].dev), \
                    p->spin_budget_cycles[i])

                if (chunk_q8) {
                    GGML_ASSERT(chunk_elems % QK8_0 == 0);
                    ggml_cuda_ar_kernel_q8<<<dim3(GGML_CUDA_AR_KERNEL_BLOCKS), dim3(256), 0, stream>>>(
                        reinterpret_cast<const float *>(data),
                        reinterpret_cast<float *>(data),
                        reinterpret_cast<char *>(p->host_buf[i].dev + (size_t) slot * p->buf_bytes),
                        reinterpret_cast<const char *>(p->host_buf[peer].dev + (size_t) slot * p->buf_bytes),
                        static_cast<int>(chunk_elems),
                        ggml_cuda_ar_arrival_ptr(p, slot, i),
                        ggml_cuda_ar_arrival_ptr(p, slot, peer),
                        token,
                        i,
                        slot,
                        reinterpret_cast<volatile ggml_cuda_ar_spin_debug *>(p->spin_dbg[i].dev),
                        p->spin_budget_cycles[i]);
                } else if (use_bf16) {
                    GGML_ASSERT(input_type == GGML_TYPE_F32);
                    LAUNCH_AR_KERNEL(float, nv_bfloat16);
                } else {
                    switch (input_type) {
                        case GGML_TYPE_F32:  LAUNCH_AR_KERNEL(float,       float);       break;
                        case GGML_TYPE_F16:  LAUNCH_AR_KERNEL(half,        half);        break;
                        case GGML_TYPE_BF16: LAUNCH_AR_KERNEL(nv_bfloat16, nv_bfloat16); break;
                        default: GGML_ASSERT(false);
                    }
                }

#undef LAUNCH_AR_KERNEL
                CUDA_CHECK(cudaGetLastError());

                // Watchdog bookkeeping: record what this launch wrote into the
                // pool slot so ggml_cuda_ar_watchdog_dump can report it.
                p->wd_pool_call[i][slot].store((int64_t) token, std::memory_order_relaxed);
                p->wd_pool_token[i][slot].store((int32_t) token, std::memory_order_relaxed);
                p->wd_last_launch_count.store((int64_t) chunk_elems, std::memory_order_relaxed);

                // Low-rate launch log: one line every 4096 calls so a live
                // process can be sampled for "is the AR kernel still being
                // launched, and at what token/slot/size" without per-call
                // volume. Unconditional (no env gate) -- this is one line
                // per 4096 calls, not a hot-path cost.
                if ((token & 4095) == 0) {
                    fprintf(stderr,
                        "wp ar-launch: call=%d slot=%d token=%d count=%zu dtype=%s:%s budget_cycles=%llu\n",
                        token, slot, token, chunk_elems,
                        ggml_type_name(input_type), use_bf16 ? "bf16" : ggml_type_name(input_type),
                        (unsigned long long) p->spin_budget_cycles[i]);
                }

                if (chunk_on_ar_stream) {
                    // Hand the reduced chunk back: compute stream resumes only
                    // once this chunk's kernel has completed on the AR stream.
                    CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, stream));
                    CUDA_CHECK(cudaStreamWaitEvent(compute_stream, p->ev_pool[i][slot].ker));
                } else if (last_chunk) {
                    CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].ker, stream));
                }
            }
        }
    }

    return ok;
}

// ---------------------------------------------------------------------------
// Duplex transport: begin / end
// ---------------------------------------------------------------------------

template <typename T_dst, typename T_src>
static void ggml_cuda_ar_dx_add(T_dst * dst, const T_src * src, int64_t ne, cudaStream_t stream) {
    const int block_size = 256;
    int n_blocks = (int) ((ne + block_size - 1) / block_size);
    if (n_blocks > 1024) {
        n_blocks = 1024;
    }
    ggml_cuda_ar_add_kernel<T_dst, T_src><<<n_blocks, block_size, 0, stream>>>(dst, src, (int) ne);
    CUDA_CHECK(cudaGetLastError());
}

// ── PHASE 0 CEILING MEASUREMENT ONLY — DELIBERATELY MATH-INVALID ──────────
//
// GGML_CUDA_AR_WIRE_SHRINK=N transfers only nbytes/N across the link while
// leaving the send buffers, the BF16 conversion and the add kernel at full
// size, so the tail of every payload is whatever the receive slot held last.
// OUTPUT IS GARBAGE BY CONSTRUCTION.
//
// Purpose: measure the throughput ceiling of ANY wire-compression scheme
// before writing an encoder.  Encode+decode cost would land on the
// peer-attached device, which is already the contended one, so "fewer bytes
// is faster" is a hypothesis, not a given.  If a 4x byte cut does not buy
// meaningful throughput here, no encoder is worth writing.
//
// Never set this outside a benchmark.
static size_t ggml_cuda_ar_wire_shrink() {
    static const size_t shrink = []() -> size_t {
        const uint64_t v = ggml_cuda_ar_env_u64("GGML_CUDA_AR_WIRE_SHRINK", 1);
        return v < 1 ? 1 : (size_t) v;
    }();
    return shrink;
}

// ── FIDELITY CAPTURE (debug) ─────────────────────────────────────────────
//
// GGML_CUDA_AR_DUMP_PARTIALS=<dir> writes the F32 partials from BOTH ranks for
// the first GGML_CUDA_AR_DUMP_N reduces (default 8) as raw little-endian f32:
//   <dir>/ar<call>_r<rank>.f32
// plus a one-line manifest per reduce recording ne and the element count kept.
//
// These are the exact tensors a wire codec would have to encode.  The point of
// capturing REAL partials rather than synthesising activations is that the
// error a block codec makes depends on the value distribution, and the whole
// question is whether a fitted or outlier-preserving codec beats a flat one on
// THIS data.  It is also the only way to measure the error entering TWICE
// (both partials rounded before summing) which is what rank symmetry costs.
//
// Cost when unset: one getenv-backed static read per call. Off by default.
static const char * ggml_cuda_ar_dump_dir() {
    static const char * dir = getenv("GGML_CUDA_AR_DUMP_PARTIALS");
    return (dir != nullptr && dir[0] != '\0') ? dir : nullptr;
}

static void ggml_cuda_ar_dump_partials(
        ggml_cuda_ar_pipeline * p, ggml_tensor ** tensors, int n, int64_t ne) {
    const char * dir = ggml_cuda_ar_dump_dir();
    if (dir == nullptr) {
        return;
    }
    static const uint64_t max_calls = ggml_cuda_ar_env_u64("GGML_CUDA_AR_DUMP_N", 8);
    // Cap per-reduce volume; block codecs need CONTIGUOUS elements, so keep a
    // prefix rather than a stride sample.
    static const uint64_t max_elts  = ggml_cuda_ar_env_u64("GGML_CUDA_AR_DUMP_ELTS", 1u << 20);
    // Sample ACROSS DEPTH, not the first N. Reduces arrive in layer order, so
    // dumping the first N captures only early layers -- and the outlier
    // structure these codecs exploit is layer-dependent (the OL channel sets
    // were calibrated on activations POOLED ACROSS ALL LAYERS). Ranking codecs
    // on layers 0-8 could invert the answer. Stride so the sample spans the
    // model: with 2 reduces/layer x 64 layers x 8 ubatches, stride 37 walks the
    // whole prefill.
    static const uint64_t stride = ggml_cuda_ar_env_u64("GGML_CUDA_AR_DUMP_STRIDE", 1);
    static uint64_t seen = 0, call = 0;
    const uint64_t this_seen = seen++;
    if (stride > 1 && (this_seen % stride) != 0) {
        return;
    }
    if (call >= max_calls) {
        return;
    }
    const uint64_t idx  = call++;
    const size_t   keep = (size_t) std::min<uint64_t>((uint64_t) ne, max_elts);

    std::vector<float> host(keep);
    for (int i = 0; i < n; ++i) {
        if (tensors[i]->type != GGML_TYPE_F32) {
            return;  // only the F32 partial case is interesting here
        }
        ggml_cuda_set_device(p->devices[i]);
        p->wd_host_wait_dev.store(i, std::memory_order_relaxed);
        p->wd_host_wait_slot.store(-1, std::memory_order_relaxed);
        p->wd_host_wait.store("dump_partials:device_sync", std::memory_order_relaxed);
        CUDA_CHECK(cudaDeviceSynchronize());
        p->wd_host_wait.store(nullptr, std::memory_order_relaxed);
        CUDA_CHECK(cudaMemcpy(host.data(), tensors[i]->data, keep * sizeof(float),
                              cudaMemcpyDeviceToHost));
        char path[1024];
        snprintf(path, sizeof(path), "%s/ar%04llu_seen%06llu_r%d.f32", dir,
                 (unsigned long long) idx, (unsigned long long) this_seen, i);
        FILE * f = fopen(path, "wb");
        if (f == nullptr) {
            GGML_LOG_WARN("ggml_cuda_ar: cannot open %s for partial dump\n", path);
            return;
        }
        fwrite(host.data(), sizeof(float), keep, f);
        fclose(f);
    }
    GGML_LOG_INFO("ggml_cuda_ar: dumped partials %llu of reduce #%llu (ne=%lld, kept=%zu/rank)\n",
                  (unsigned long long) idx, (unsigned long long) this_seen, (long long) ne, keep);
}

// GGML_CUDA_AR_P2P_PULL=1 (not the default -- see the transport comment above
// for the measured regression that kept it opt-in): coalesced peer-read copy
// for the
// rx -> tx leg.  Launched on r1's in-stream; reads rx's send buffer
// directly through the peer mapping (tx->rx peer access) and writes it
// into r1's local receive buffer -- the plain cudaMemcpyPeerAsync this
// replaces segfaults with the destination on r1 on this link (external link,
// small BAR), so the transfer engine can't be used for this
// direction; a kernel-side peer read does work, measured ~2.4-2.5 GB/s.
//
// 128-bit (uint4) loads/stores, one lane per 16B chunk.  dx_send/dx_recv
// slot offsets are NOT guaranteed 16B-aligned (dx_bytes is rounded down to
// whole codec blocks -- e.g. 34B for q8_0 -- not to 16B), so this peels an
// unaligned byte prefix around a 16B-aligned middle region rather than
// assuming the allocator's base alignment survives the offset.  dst and src
// share the same slot_off and both allocations come from
// cudaMalloc/hipMalloc (at least 16B aligned), so they have the same
// misalignment and one prefix length serves both pointers.  Every loop is
// grid-strided so block/thread count only affects occupancy, not
// correctness. Grid capped like the codec pack/unpack kernels
// (GGML_CUDA_AR_CODEC_GRID) so it doesn't starve concurrent compute on r1.
static __global__ void ggml_cuda_ar_pull_copy_kernel(
        uint8_t * __restrict__ dst, const uint8_t * __restrict__ src, int nbytes) {
    const int64_t misalign    = (int64_t) (reinterpret_cast<uintptr_t>(dst) & 15);
    const int64_t prefix_want = misalign ? 16 - misalign : 0;
    const int64_t prefix      = prefix_want < nbytes ? prefix_want : nbytes;
    const int64_t mid_bytes   = (int64_t) nbytes - prefix;
    const int64_t n_vec       = mid_bytes / 16;
    const int64_t suffix_off  = prefix + n_vec * 16;
    const int64_t suffix      = (int64_t) nbytes - suffix_off;

    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < prefix; i += gridDim.x * blockDim.x) {
        dst[i] = src[i];
    }
    const uint4 * src4 = reinterpret_cast<const uint4 *>(src + prefix);
    uint4 *       dst4 = reinterpret_cast<uint4 *>(dst + prefix);
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_vec; i += gridDim.x * blockDim.x) {
        dst4[i] = src4[i];
    }
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < suffix; i += gridDim.x * blockDim.x) {
        dst[suffix_off + i] = src[suffix_off + i];
    }
}

static void ggml_cuda_ar_pull_copy(void * dst, const void * src, size_t nbytes, cudaStream_t stream) {
    GGML_ASSERT(nbytes <= (size_t) std::numeric_limits<int>::max());
    const int64_t n_vec_approx = (int64_t) ((nbytes + 15) / 16); // grid-sizing hint only
    const int      grid = ggml_cuda_ar_codec_lane_grid(n_vec_approx);
    ggml_cuda_ar_pull_copy_kernel<<<grid, 256, 0, stream>>>(
        static_cast<uint8_t *>(dst), static_cast<const uint8_t *>(src), (int) nbytes);
    CUDA_CHECK(cudaGetLastError());
}

// Phase C H2D into r1: one cudaMemcpyAsync of the whole payload stalls the peer-attached
// device's kernels 5.5x (h2d_size.hip, 2026-09-18). Same 100% link duty cycle at 64 KiB
// transactions is only 1.55x. GGML_CUDA_AR_H2D_CHUNK_KB=0 (default) keeps the
// single copy; set 64 to issue back-to-back 64 KiB H2Ds on the in-stream.
static size_t ggml_cuda_ar_h2d_chunk_bytes() {
    static const size_t chunk = []() -> size_t {
        const char * e = std::getenv("GGML_CUDA_AR_H2D_CHUNK_KB");
        if (e == nullptr || e[0] == '\0' || std::strcmp(e, "0") == 0) {
            return 0;
        }
        char * end = nullptr;
        const unsigned long kb = std::strtoul(e, &end, 10);
        if (end == e || *end != '\0' || kb == 0) {
            return 0;
        }
        return (size_t) kb * 1024;
    }();
    return chunk;
}

static void ggml_cuda_ar_h2d(void * dst, const void * src, size_t nbytes, cudaStream_t stream) {
    const size_t chunk = ggml_cuda_ar_h2d_chunk_bytes();
    if (chunk == 0 || nbytes <= chunk) {
        CUDA_CHECK(cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyHostToDevice, stream));
        return;
    }
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("ggml_cuda_ar: H2D chunked at %zu KiB (GGML_CUDA_AR_H2D_CHUNK_KB)\n",
                      chunk / 1024);
    }
    auto *       d = static_cast<char *>(dst);
    const auto * s = static_cast<const char *>(src);
    for (size_t off = 0; off < nbytes; ) {
        const size_t n = std::min(chunk, nbytes - off);
        CUDA_CHECK(cudaMemcpyAsync(d + off, s + off, n, cudaMemcpyHostToDevice, stream));
        off += n;
    }
}

// ---------------------------------------------------------------------------
// N-party path (n_devices > 2): synchronous, staged through pinned host memory.
//
// The duplex, chunked and copy-engine paths are 2-party protocols (peer = 1 - i, the tx/rx
// pair, two-slot fences), so begin() routes every n > 2 call here before reaching them.
// Per chunk of at most copy_bytes:
//   stage 1 (every device, on its AR stream): wait for the other devices' reads of its staging
//           buffer from the previous chunk/op, zero the chunk if the shard is inactive, D2H the
//           chunk into host_large[i], record nway_d2h[i].
//   stage 3 (every device, on its AR stream): for j = 0..n-1 in rank order: wait for nway_d2h[j]
//           (j != i); j == 0 H2Ds straight into the tensor, j > 0 H2Ds into dev_tmp and adds it.
//           Record nway_read_done[i] (this device is done reading the peers' staging buffers).
// Each compute stream waits for its nway_done[i] at the end. Nothing blocks the host.
//
// Every device evaluates the same expression c_0 + c_1 + ... + c_{n-1}, in the same order, on the
// same staged bytes, so the result is bit-identical on all devices and from run to run. The sum is
// done in the tensor's own type (no BF16 wire round-trip). Correctness first; untested on hardware
// with more than two GPUs (the development machine has two).
// ---------------------------------------------------------------------------
static bool ggml_cuda_ar_allreduce_nway(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors) {
    const int n = p->n_devices;
    GGML_ASSERT(n > 2 && n <= GGML_CUDA_MAX_DEVICES);

    const ggml_type type = tensors[0]->type;
    GGML_ASSERT(type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16);
    const int64_t ne = ggml_nelements(tensors[0]);
    GGML_ASSERT(ne > 0);
    const size_t type_size = ggml_type_size(type);

    ggml_backend_cuda_context * cuda_ctx[GGML_CUDA_MAX_DEVICES] = {};
    bool compute_flag[GGML_CUDA_MAX_DEVICES] = {};
    for (int i = 0; i < n; ++i) {
        cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx[i]->device == p->devices[i]);
        GGML_ASSERT(tensors[i]->type == type && ggml_nelements(tensors[i]) == ne);
        compute_flag[i] = (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    }
    ggml_cuda_ar_watchdog_touch(p);

    // Each AR stream starts after its compute stream has produced the reduce input.
    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        CUDA_CHECK(cudaEventRecord(p->nway_app[i], cuda_ctx[i]->stream()));
        CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->nway_app[i]));
    }

    const int64_t chunk_max = (int64_t) (p->copy_bytes / type_size);
    GGML_ASSERT(chunk_max > 0);
    for (int64_t start = 0; start < ne; start += chunk_max) {
        const int64_t this_ne    = std::min(chunk_max, ne - start);
        const size_t  this_bytes = (size_t) this_ne * type_size;
        const size_t  off        = (size_t) start * type_size;

        // Stage 1: D2H this device's chunk into its own staging buffer.
        for (int i = 0; i < n; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            cudaStream_t s = p->streams[i];
            if (p->nway_read_valid) {
                for (int j = 0; j < n; ++j) {
                    if (j != i) {
                        CUDA_CHECK(cudaStreamWaitEvent(s, p->nway_read_done[j]));
                    }
                }
            }
            char * data = static_cast<char *>(tensors[i]->data) + off;
            if (!compute_flag[i]) {
                CUDA_CHECK(cudaMemsetAsync(data, 0, this_bytes, s));
            }
            CUDA_CHECK(cudaMemcpyAsync(p->host_large[i].host, data, this_bytes, cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaEventRecord(p->nway_d2h[i], s));
        }

        // Stage 3: reduce the n staged chunks in rank order, identically on every device.
        for (int i = 0; i < n; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            cudaStream_t s = p->streams[i];
            char * data = static_cast<char *>(tensors[i]->data) + off;
            for (int j = 0; j < n; ++j) {
                if (j != i) {
                    CUDA_CHECK(cudaStreamWaitEvent(s, p->nway_d2h[j]));
                }
                if (j == 0) {
                    CUDA_CHECK(cudaMemcpyAsync(data, p->host_large[0].host, this_bytes, cudaMemcpyHostToDevice, s));
                    continue;
                }
                CUDA_CHECK(cudaMemcpyAsync(p->dev_tmp[i], p->host_large[j].host, this_bytes, cudaMemcpyHostToDevice, s));
                switch (type) {
                    case GGML_TYPE_F32:
                        ggml_cuda_ar_dx_add<float, float>(reinterpret_cast<float *>(data),
                            reinterpret_cast<const float *>(p->dev_tmp[i]), this_ne, s);
                        break;
                    case GGML_TYPE_F16:
                        ggml_cuda_ar_dx_add<half, half>(reinterpret_cast<half *>(data),
                            reinterpret_cast<const half *>(p->dev_tmp[i]), this_ne, s);
                        break;
                    case GGML_TYPE_BF16:
                        ggml_cuda_ar_dx_add<nv_bfloat16, nv_bfloat16>(reinterpret_cast<nv_bfloat16 *>(data),
                            reinterpret_cast<const nv_bfloat16 *>(p->dev_tmp[i]), this_ne, s);
                        break;
                    default:
                        GGML_ABORT("%s: unsupported type %s", __func__, ggml_type_name(type));
                }
            }
            CUDA_CHECK(cudaEventRecord(p->nway_read_done[i], s));
        }
        p->nway_read_valid = true;
    }

    // The compute streams resume only after the reduced tensors are written.
    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        CUDA_CHECK(cudaEventRecord(p->nway_done[i], p->streams[i]));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->nway_done[i]));
    }
    return true;
}

bool ggml_cuda_ar_allreduce_begin(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors,
        ggml_cuda_ar_op       * op) {
    GGML_ASSERT(p != nullptr);
    GGML_ASSERT(op != nullptr);
    op->pending = false;

    // WP_TP_TRACE_FILE only: trace_slot was set by the caller
    // (ggml_backend_cuda_comm_allreduce_begin) before this call; ubatch_idx/
    // subgraph_idx are looked up from what the meta backend last noted for
    // that slot (see wp-tp-trace.cuh).
    const bool      wp_tracing        = wp_tp_trace_enabled();
    const long long wp_trace_slot     = wp_tracing ? (long long) op->trace_slot : -1;
    const long long wp_trace_ubatch   = wp_tracing ? wp_tp_trace_current_ubatch(wp_trace_slot) : -1;
    const long long wp_trace_subgraph = wp_tracing ? wp_tp_trace_current_subgraph(wp_trace_slot) : -1;

    const int n = p->n_devices;
    if (n > 2) {
        // N-party: synchronous staged path (op stays not pending). The protocols below are 2-party.
        return ggml_cuda_ar_allreduce_nway(p, backends, tensors);
    }
    GGML_ASSERT(n == 2);

    const ggml_type input_type = tensors[0]->type;
    GGML_ASSERT(input_type == GGML_TYPE_F32 || input_type == GGML_TYPE_F16 || input_type == GGML_TYPE_BF16);

    const int64_t ne = ggml_nelements(tensors[0]);
    GGML_ASSERT(ne > 0);
    GGML_ASSERT(ne <= std::numeric_limits<int>::max());

    const size_t input_nbytes = ggml_nbytes(tensors[0]);

    // Replay-safe pipelines keep no host slot state: every size takes the device-seq
    // chunk loop in sync (the copy-engine and duplex paths call acquire_slot, which
    // would interleave a second token/slot sequence with the device seq word).
    if (p->replay_safe) {
        return ggml_cuda_ar_allreduce_sync(p, backends, tensors, false);
    }

    // Keep path selection identical to the synchronous path.  Codec packing is
    // only used by the duplex path; decode-sized reductions stay unchanged.
    const bool legacy_use_bf16 =
        input_type == GGML_TYPE_F32 &&
        p->bf16_threshold > 0 &&
        input_nbytes >= p->bf16_threshold;
    const ggml_type legacy_wire_type = legacy_use_bf16 ? GGML_TYPE_BF16 : input_type;
    const size_t    legacy_nbytes = (size_t) ne * ggml_type_size(legacy_wire_type);

    const bool chunked = p->copy_threshold > 0 && legacy_nbytes < p->copy_threshold;

    if (p->transport == GGML_CUDA_AR_TRANSPORT_COPY) {
        // Legacy semantics, unchanged: copy engine at/above the threshold, chunked kernel below.
        return ggml_cuda_ar_allreduce_sync(p, backends, tensors, !chunked);
    }
    if (chunked) {
        // Chunked kernel by explicit request.  It does not use the duplex codec.
        return ggml_cuda_ar_allreduce_sync(p, backends, tensors, !chunked);
    }

    const ggml_cuda_ar_codec * codec = p->wire_codec;
    if (!p->wire_codec_explicit) {
        if (input_type != GGML_TYPE_F32) {
            codec = ggml_cuda_ar_codec_from_type(input_type);
        } else if (!legacy_use_bf16) {
            codec = ggml_cuda_ar_codec_from_type(GGML_TYPE_F32);
        }
    }
    GGML_ASSERT(codec != nullptr);
    if (ne % (int64_t) codec->elements_per_block != 0) {
        GGML_ABORT("%s: codec '%s' requires ne divisible by %zu (got %lld)",
                   __func__, codec->name, codec->elements_per_block, (long long) ne);
    }
    const size_t nbytes = (size_t) ne / codec->elements_per_block * codec->bytes_per_block;
    if (nbytes > p->dx_bytes) {
        if (!p->wire_codec_explicit) {
            // Preserve the default oversized-payload fallback.
            return ggml_cuda_ar_allreduce_sync(p, backends, tensors, true);
        }
        GGML_ABORT("%s: codec '%s' payload %zu exceeds duplex slot %zu",
                   __func__, codec->name, nbytes, p->dx_bytes);
    }

    // Phase 0 only: bytes actually put on the wire.  Equals nbytes normally.
    const size_t shrink      = ggml_cuda_ar_wire_shrink();
    const size_t xfer_nbytes = shrink > 1 ? std::max<size_t>(nbytes / shrink, 1) : nbytes;
    if (shrink > 1) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            GGML_LOG_WARN("ggml_cuda_ar: GGML_CUDA_AR_WIRE_SHRINK=%zu ACTIVE - "
                          "transferring %zu of %zu bytes per reduce. OUTPUT IS INVALID. "
                          "Benchmark use only.\n", shrink, xfer_nbytes, nbytes);
        }
    }

    GGML_ASSERT(p->dx_in_flight < GGML_CUDA_AR_DX_SLOTS && "too many in-flight AllReduce ops (end() the oldest first)");

    const int      slot    = (int) (p->dx_call % GGML_CUDA_AR_DX_SLOTS);
    const uint64_t op_id   = p->dx_call;
    const int      h       = (int) (op_id % GGML_CUDA_AR_DX_HIST);                 // this op's events
    const int      hp      = (int) ((op_id + GGML_CUDA_AR_DX_HIST - GGML_CUDA_AR_DX_SLOTS) % GGML_CUDA_AR_DX_HIST); // previous user of this buffer slot
    const bool     hp_ok   = op_id >= (uint64_t) GGML_CUDA_AR_DX_SLOTS;
    p->dx_call++;
    p->dx_in_flight++;
    p->wd_last_nbytes.store(nbytes, std::memory_order_relaxed);
    ggml_cuda_ar_watchdog_touch(p);

    const size_t slot_off = (size_t) slot * p->dx_bytes;
    const bool   p2p      = p->transport == GGML_CUDA_AR_TRANSPORT_P2P;
    const int    tx       = p->p2p_tx;   // duplex roles (2-party): peer-memory mapper / receiver
    const int    rx       = p->p2p_rx;

    ggml_backend_cuda_context * cuda_ctx[2] = {};
    bool compute_flag[2] = {};
    for (int i = 0; i < n; ++i) {
        cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx[i]->device == p->devices[i]);
        compute_flag[i] = (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    }

    // Phase A (compute streams): materialise the wire-typed partial in
    // dx_send[i][slot].  Inactive shards contribute zeros, and their F32
    // accumulator is zeroed too since the add kernel accumulates in place.
    for (int i = 0; i < n; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        cudaStream_t cs   = cuda_ctx[i]->stream();
        char *       send = p->dx_send[i] + slot_off;
        // mad-lab: MAD_META_GPUTIME -- brackets Phase A (pack) for device i on
        // its compute stream. No-op unless MAD_META_GPUTIME=1.
        const uint64_t mgt_pack_row = mad_meta_gputime::mark_begin(
            backends[i], mad_meta_gputime::KIND_AR_PACK, op->trace_slot, -1, (long long) op_id);
        if (p2p && p->p2p_pull_mode != GGML_CUDA_AR_P2P_PULL_HOST && i == rx && hp_ok) {
            // Pull modes (1, 2): r0 never stages this slot's send buffer out
            // in Phase B/C below, so there is no same-device "out-stream
            // drained" event to ride on -- the wait has to be explicit and
            // cross-device, on whatever r1 op last consumed this slot
            // (op-2) directly: the pull-copy kernel's completion (mode 1)
            // or the unpack kernel's completion (mode 2).
            const ggml_cuda_ar_dx_slot & prev = p->dx_ev[tx][hp];
            if (p->p2p_pull_mode == GGML_CUDA_AR_P2P_PULL_COPY_KERNEL) {
                if (prev.recvd_valid) {
                    ggml_cuda_ar_wait_logged(cs, prev.recvd, "cs0<-recvd1(pull-copy,op-2)", op_id, p->devices[i]);
                }
            } else if (prev.freed_valid) {
                ggml_cuda_ar_wait_logged(cs, prev.freed, "cs0<-freed1(pull,op-2)", op_id, p->devices[i]);
            }
        }
        if (!compute_flag[i]) {
            CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, input_nbytes, cs));
            CUDA_CHECK(cudaMemsetAsync(send, 0, nbytes, cs));
        } else {
            codec->pack_fn(tensors[i]->data, input_type, send, ne, cs);
        }
        CUDA_CHECK(cudaEventRecord(p->dx_ev[i][h].app, cs));
        mad_meta_gputime::mark_end(backends[i], mgt_pack_row);
        p->wd_dx_slot_call[i][slot].store(p->dx_call, std::memory_order_relaxed);
        p->wd_dx_phase[i][slot].store(1 /* begun */, std::memory_order_relaxed);
        if (wp_tracing) {
            // p->dx_ev[i][h].app is cudaEventDisableTiming -- record our own
            // timing-enabled event on the same stream right after it instead
            // of reusing it (see wp-tp-trace.cuh).
            char extra[64];
            snprintf(extra, sizeof(extra), "op_id=%llu;bytes=%zu", (unsigned long long) op_id, xfer_nbytes);
            wp_tp_trace_log_gpu(WP_TPT_AR_PACK_DONE, wp_trace_ubatch, wp_trace_slot, wp_trace_subgraph,
                                 p->devices[i], cs, extra);
        }
    }

    ggml_cuda_ar_dump_partials(p, tensors, n, ne);

    // Phase B (out-streams): outbound transfers, both ranks back-to-back.
    for (int i = 0; i < n; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);
        cudaStream_t          out  = p->streams[i];
        ggml_cuda_ar_dx_slot & ev  = p->dx_ev[i][h];
        const char *          send = p->dx_send[i] + slot_off;

        if (p2p && p->p2p_pull_mode != GGML_CUDA_AR_P2P_PULL_HOST && i == rx) {
            // Nothing to enqueue: r1 pulls this slot itself, either via a
            // pull-copy kernel in Phase C (mode 1) or directly inside its
            // unpack kernel in end() (mode 2) -- r0 never stages it out.
            // ev.sent is intentionally left unrecorded for this op -- end()
            // must not (and does not) wait on it for i==0 in pull mode.
            ev.sent_valid = false;
            continue;
        }

        // mad-lab: MAD_META_GPUTIME -- brackets Phase B (outbound transfer)
        // for device i on its out-stream.
        const uint64_t mgt_xfer_out_row = mad_meta_gputime::mark_begin(
            backends[i], mad_meta_gputime::KIND_AR_XFER, op->trace_slot, -1, (long long) op_id);
        ggml_cuda_ar_wait_logged(out, ev.app, "out<-app(own,this op)", op_id, p->devices[i]);
        if (p2p && i == tx) {
            // Push straight into r0's receive slot.  r0's add kernel from the
            // op that last used this slot must be done reading it.
            if (hp_ok && p->dx_ev[rx][hp].freed_valid) {
                ggml_cuda_ar_wait_logged(out, p->dx_ev[rx][hp].freed, "out1<-freed0(op-2)", op_id, p->devices[i]);
            }
            CUDA_CHECK(cudaMemcpyPeerAsync(
                p->dx_recv[rx] + slot_off, p->physical_devices[rx], send, p->physical_devices[tx], xfer_nbytes, out));
        } else {
            // D2H into our staging slot.  The peer's in-stream must be done
            // pulling the previous contents of this staging slot.
            if (hp_ok && p->dx_ev[peer][hp].recvd_valid) {
                ggml_cuda_ar_wait_logged(out, p->dx_ev[peer][hp].recvd, "out<-recvd_peer(op-2)", op_id, p->devices[i]);
            }
            CUDA_CHECK(cudaMemcpyAsync(
                p->dx_staging[i].host + slot_off, send, xfer_nbytes, cudaMemcpyDeviceToHost, out));
        }
        CUDA_CHECK(cudaEventRecord(ev.sent, out));
        mad_meta_gputime::mark_end(backends[i], mgt_xfer_out_row);
        ev.sent_valid = true;
        p->wd_dx_phase[i][slot].store(2 /* sent */, std::memory_order_relaxed);
        if (wp_tracing) {
            char extra[64];
            snprintf(extra, sizeof(extra), "op_id=%llu;bytes=%zu", (unsigned long long) op_id, xfer_nbytes);
            wp_tp_trace_log_gpu(WP_TPT_AR_SENT, wp_trace_ubatch, wp_trace_slot, wp_trace_subgraph,
                                 p->devices[i], out, extra);
        }
    }

    // Phase C (in-streams): pulls the peer's partial for the ranks that are
    // not pushed into and are not doing a direct peer read in end() (r1 on
    // p2p+pull mode 1 or host transport; r1 on p2p+pull mode 2 does neither
    // -- handled entirely in end()).
    for (int i = 0; i < n; ++i) {
        if (p2p && i == rx) {
            continue;
        }
        const bool pull_copy_kernel = p2p && p->p2p_pull_mode == GGML_CUDA_AR_P2P_PULL_COPY_KERNEL && i == tx;
        if (p2p && p->p2p_pull_mode == GGML_CUDA_AR_P2P_PULL_DIRECT_UNPACK && i == tx) {
            // r1's unpack_accumulate kernel in end() reads dx_send[rx]
            // directly (peer-mapped) instead of pulling into dx_recv[1] via
            // any copy here.
            continue;
        }
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);
        cudaStream_t          in = p->streams_in[i];
        ggml_cuda_ar_dx_slot & ev = p->dx_ev[i][h];

        // mad-lab: MAD_META_GPUTIME -- brackets Phase C (inbound transfer)
        // for device i on its in-stream.
        const uint64_t mgt_xfer_in_row = mad_meta_gputime::mark_begin(
            backends[i], mad_meta_gputime::KIND_AR_XFER, op->trace_slot, -1, (long long) op_id);
        if (pull_copy_kernel) {
            // r0 recorded no "sent" event this op (Phase B skipped its D2H
            // entirely) -- wait for r0's pack kernel to have finished
            // writing dx_send[rx] instead, cross-device.
            ggml_cuda_ar_wait_logged(in, p->dx_ev[rx][h].app, "in1<-app0(pull-copy,this op)", op_id, p->devices[i]);
        } else {
            ggml_cuda_ar_wait_logged(in, p->dx_ev[peer][h].sent, "in<-sent_peer(this op)", op_id, p->devices[i]);
        }
        if (hp_ok && p->dx_ev[i][hp].freed_valid) {
            ggml_cuda_ar_wait_logged(in, p->dx_ev[i][hp].freed, "in<-freed_own(op-2)", op_id, p->devices[i]);
        }
        if (pull_copy_kernel) {
            // Coalesced peer-read copy: reads dx_send[rx] (r0, peer-mapped)
            // directly instead of an H2D from host staging -- see the
            // kernel comment above ggml_cuda_ar_pull_copy_kernel.
            ggml_cuda_ar_pull_copy(p->dx_recv[i] + slot_off, p->dx_send[rx] + slot_off, xfer_nbytes, in);
        } else {
            ggml_cuda_ar_h2d(p->dx_recv[i] + slot_off, p->dx_staging[peer].host + slot_off, xfer_nbytes, in);
        }
        CUDA_CHECK(cudaEventRecord(ev.recvd, in));
        mad_meta_gputime::mark_end(backends[i], mgt_xfer_in_row);
        ev.recvd_valid = true;
        p->wd_dx_phase[i][slot].store(3 /* recvd */, std::memory_order_relaxed);
        if (wp_tracing) {
            char extra[64];
            snprintf(extra, sizeof(extra), "op_id=%llu;bytes=%zu", (unsigned long long) op_id, xfer_nbytes);
            wp_tp_trace_log_gpu(WP_TPT_AR_RECVD, wp_trace_ubatch, wp_trace_slot, wp_trace_subgraph,
                                 p->devices[i], in, extra);
        }
    }

    op->pending   = true;
    op->slot      = slot;
    op->hist      = h;
    op->op_id     = op_id;
    op->ne        = ne;
    op->dst_type  = input_type;
    op->wire_type = codec->wire_type;
    for (int i = 0; i < n; ++i) {
        op->dst[i] = tensors[i]->data;
    }
    return true;
}

bool ggml_cuda_ar_allreduce_end(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_cuda_ar_op       * op) {
    GGML_ASSERT(p != nullptr);
    GGML_ASSERT(op != nullptr);
    if (!op->pending) {
        return true;
    }
    GGML_ASSERT(p->transport != GGML_CUDA_AR_TRANSPORT_COPY);
    GGML_ASSERT(p->dx_in_flight > 0);

    // WP_TP_TRACE_FILE only: see the matching block in ggml_cuda_ar_allreduce_begin above.
    const bool      wp_tracing        = wp_tp_trace_enabled();
    const long long wp_trace_slot     = wp_tracing ? (long long) op->trace_slot : -1;
    const long long wp_trace_ubatch   = wp_tracing ? wp_tp_trace_current_ubatch(wp_trace_slot) : -1;
    const long long wp_trace_subgraph = wp_tracing ? wp_tp_trace_current_subgraph(wp_trace_slot) : -1;

    const int    n        = p->n_devices;
    const int    slot     = op->slot;
    const size_t slot_off = (size_t) slot * p->dx_bytes;
    const bool   p2p      = p->transport == GGML_CUDA_AR_TRANSPORT_P2P;
    const int    tx       = p->p2p_tx;   // duplex roles (2-party): peer-memory mapper / receiver
    const int    rx       = p->p2p_rx;

    for (int i = 0; i < n; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx->device == p->devices[i]);
        cudaStream_t          cs = cuda_ctx->stream();
        ggml_cuda_ar_dx_slot & ev = p->dx_ev[i][op->hist];

        // Mode 2 (GGML_CUDA_AR_P2P_PULL_DIRECT_UNPACK) only: r1's unpack
        // kernel below reads dx_send[rx] directly instead of a local
        // dx_recv[1] that Phase C would otherwise have filled. Mode 1 (the
        // pull-copy kernel) already filled dx_recv[1] in Phase C on
        // r1's in-stream and recorded ev.recvd there exactly like the
        // host-staging path does, so it needs none of this special-casing --
        // end() cannot tell modes 0 and 1 apart, by design (keeps the
        // transfer off r1's compute stream either way).
        const bool direct_unpack = p2p && p->p2p_pull_mode == GGML_CUDA_AR_P2P_PULL_DIRECT_UNPACK && i == tx;

        // Own outbound done (send slot reusable, and for r0/p2p its staging
        // read is what the peer's pull ordered on) + peer data landed.
        wp_op_profile_span_begin(p->devices[i], cs);
        if (p2p && p->p2p_pull_mode != GGML_CUDA_AR_P2P_PULL_HOST && i == rx) {
            // r0 recorded no outbound event this op (Phase B skipped the D2H
            // entirely) -- send-buffer reuse is fenced instead by r1's
            // consumption of it: the pull-copy kernel's completion (mode 1,
            // ev.recvd, Phase C above) or the direct-read unpack kernel's
            // completion (mode 2, ev.freed, below) -- waited cross-device by
            // the *next* user of this slot in begin()'s Phase A. Nothing to
            // wait on here.
        } else {
            ggml_cuda_ar_wait_logged(cs, ev.sent, "cs<-sent_own(end)", op->op_id, p->devices[i]);
        }
        if (p2p && i == rx) {
            ggml_cuda_ar_wait_logged(cs, p->dx_ev[peer][op->hist].sent, "cs0<-sent1(end,r1 push)", op->op_id, p->devices[i]);
        } else if (direct_unpack) {
            // Peer data landed = r0's pack kernel finished writing dx_send[rx];
            // the unpack kernel below reads it directly (peer-mapped), so
            // there is no local recv-buffer fill to wait on.
            ggml_cuda_ar_wait_logged(cs, p->dx_ev[rx][op->hist].app, "cs1<-app0(end,pull read)", op->op_id, p->devices[i]);
        } else {
            ggml_cuda_ar_wait_logged(cs, ev.recvd, "cs<-recvd_own(end)", op->op_id, p->devices[i]);
        }
        wp_op_profile_span_end(p->devices[i], cs, "AR_END_WAIT");

        const char * recv = direct_unpack ? (p->dx_send[rx] + slot_off) : (p->dx_recv[i] + slot_off);
        const ggml_cuda_ar_codec * codec = ggml_cuda_ar_codec_from_type(op->wire_type);
        if (codec == nullptr) {
            GGML_ABORT("%s: no codec registered for wire type %d", __func__, (int) op->wire_type);
        }
        wp_op_profile_span_begin(p->devices[i], cs);
        // mad-lab: MAD_META_GPUTIME -- brackets the unpack/accumulate kernel
        // for device i on its compute stream.
        const uint64_t mgt_unpack_row = mad_meta_gputime::mark_begin(
            backends[i], mad_meta_gputime::KIND_AR_UNPACK, op->trace_slot, -1, (long long) op->op_id);
        // direct_unpack (mode 2 only): this unpack_accumulate_fn call is
        // unmodified from the non-pull path -- only `recv` differs (r0's
        // device pointer, peer-mapped, instead of r1's local dx_recv[1]).
        // Note this reads the peer link on r1's COMPUTE stream, serialising
        // with concurrent work on the other in-flight slot -- mode 1 avoids
        // that by doing the same peer read earlier, on the
        // in-stream, via ggml_cuda_ar_pull_copy_kernel in Phase C.
        codec->unpack_accumulate_fn(op->dst[i], op->dst_type, recv, op->ne, cs);
        mad_meta_gputime::mark_end(backends[i], mgt_unpack_row);
        wp_op_profile_span_end(p->devices[i], cs, "AR_END_UNPACK");

        CUDA_CHECK(cudaEventRecord(ev.freed, cs));
        ev.freed_valid = true;
        p->wd_dx_phase[i][slot].store(4 /* ended */, std::memory_order_relaxed);
        if (wp_tracing) {
            char extra[64];
            snprintf(extra, sizeof(extra), "op_id=%llu", (unsigned long long) op->op_id);
            wp_tp_trace_log_gpu(WP_TPT_AR_UNPACK_DONE, wp_trace_ubatch, wp_trace_slot, wp_trace_subgraph,
                                 p->devices[i], cs, extra);
        }
    }

    p->dx_in_flight--;
    op->pending = false;
    ggml_cuda_ar_watchdog_touch(p);
    return true;
}

bool ggml_cuda_ar_allreduce(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors) {
    ggml_cuda_ar_op op;
    if (!ggml_cuda_ar_allreduce_begin(p, backends, tensors, &op)) {
        return false;
    }
    return ggml_cuda_ar_allreduce_end(p, backends, &op);
}

#else // defined(GGML_USE_MUSA)

// MUSA has not been audited for the host-mapped pinned-memory APIs
// (cudaHostAllocPortable / cudaHostAllocMapped / cudaHostGetDevicePointer),
// the in-kernel sleep primitive, or the system-scope atomics this
// implementation relies on, so the internal AllReduce is disabled there.
// (HIP/ROCm *is* supported -- see the main implementation above.)
// The dispatcher in ggml-cuda.cu treats a nullptr pipeline as "init failed"
// and silently falls back to the meta backend's generic AllReduce.
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(const int *, size_t) {
    return nullptr;
}
void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline *) {
}
bool ggml_cuda_ar_allreduce(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **) {
    return false;
}
bool ggml_cuda_ar_allreduce_begin(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **, ggml_cuda_ar_op *) {
    return false;
}
bool ggml_cuda_ar_allreduce_end(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_cuda_ar_op *) {
    return false;
}
void ggml_cuda_ar_dump_state(const char *) {
}
cudaStream_t ggml_cuda_ar_stream_for_device(int) {
    return nullptr;
}

#endif // !defined(GGML_USE_MUSA)
