#include "wp-eval-cb.h"
#include "wp-pager.h"
#include "wp-pager-set.h"

#include "ggml-backend.h"
#include "ggml.h"
#include "llama-impl.h"  // LLAMA_LOG_*
#include "wp-gpu-runtime.h"
// Compile-time: Vulkan declarations are absent when that backend is not built.
#if defined(GGML_USE_VULKAN)
#include "ggml-vulkan.h"   // ggml_backend_vk_wp_set_expert_offsets
#endif

// Compile-time: these CUDA side-channel symbols are absent from other builds.
#if defined(GGML_USE_HIP) || defined(GGML_USE_CUDA)
// Forward decl of the ggml-cuda side channel — the actual symbol lives in
// libggml-hip.so and we link against it. Avoids dragging the full
// ggml-cuda/mmq.cuh into libllama's wp-eval-cb compilation unit.
extern "C++" void                  ggml_cuda_set_routed_expert_ptrs(const void * const * ptr);
extern "C++" void                  ggml_cuda_discard_routed_expert_ptrs();
extern "C++" void *                ggml_cuda_get_wp_compute_stream(int device);
#endif

#include <chrono>        // WP_PROFILE_EVAL host-time instrumentation
#include <ctime>         // clock_gettime(CLOCK_THREAD_CPUTIME_ID) — critical-path profile
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>       // getenv
#include <cstring>
#include <cstdio>
#include <functional>
#include <limits>        // numeric_limits — MAD-232 advise sentinel
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <map>
#include <vector>

namespace wp {

bool wp_paged_batch_enabled() {
    static const bool enabled = []() {
        const char * v = std::getenv("WP_PAGED_BATCH");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

namespace {
// Diagnostic counters. Logged only when WP_EVAL_DEBUG=1 is set in the
// environment. First few ops get verbose output; afterwards we suppress
// to keep logs readable.
struct DebugState {
    int  ops_seen   = 0;       // total ops the callback fired on (ask=true)
    int  ops_with_pages    = 0;  // ops that had at least one paged source
    int  patches_total     = 0;  // total src->data overwrites
    int  views_patched     = 0;  // of those, how many were view tensors
    int  ensures_failed    = 0;  // ensure() returned null
    int  mmid_ops_seen     = 0;  // GGML_OP_MUL_MAT_ID ops total (ask=true)
    int  mmid_consolidated = 0;  // of those, src[0] resolved to a consolidated parent
    static constexpr int kVerboseLimit = 200;  // log details for first N ops only
    int  ops_no_paged_with_weight_src = 0;  // ops where eval_cb saw a src whose name has "weight" but find_page missed
};
DebugState g_debug;

struct PagerPageKey {
    WeightPager * pager = nullptr;
    int           page  = -1;

    bool operator==(const PagerPageKey & other) const {
        return pager == other.pager && page == other.page;
    }
};

struct PagerPageKeyHash {
    size_t operator()(const PagerPageKey & key) const {
        const size_t a = std::hash<WeightPager *>{}(key.pager);
        const size_t b = std::hash<int>{}(key.page);
        return a ^ (b + (size_t) 0x9e3779b9 + (a << 6) + (a >> 2));
    }
};

bool eval_debug_enabled() {
    static const bool enabled = []() {
        const char * v = std::getenv("WP_EVAL_DEBUG");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

// WP_PROFILE_EVAL=1 (default off): accumulate host-side wall time spent inside
// weight_pager_eval_cb. Total measures the per-op callback tax injected into
// the decode critical path; the ensure-phase split isolates the Step-2
// ensure/pin/patch loop from page-resolution+other. Printed at teardown.
bool wp_profile_enabled() {
    static const bool enabled = []() {
        const char * v = std::getenv("WP_PROFILE_EVAL");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

bool wp_batch_eval_cb_enabled() {
    // Default ON. The batching is dense-only (batch_safe() requires
    // !catalog_.has_experts()) and self-gates on full residency + size-class,
    // so it only ever engages on a fully-resident dense model under
    // --weight-paging where it matches native decode speed and numerics.
    // Set WP_BATCH_EVAL_CB=0 to force the legacy per-op-sync path.
    static const bool enabled = []() {
        const char * v = std::getenv("WP_BATCH_EVAL_CB");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return enabled;
}

std::uint64_t s_prof_total_ns  = 0;  // total host time inside eval_cb (all paths past null-check)
std::uint64_t s_prof_pre_ns    = 0;  // entry -> Step 1 (discard + async drain + MUL_MAT_ID handling)
std::uint64_t s_prof_resolve_ns= 0;  // Step 1: src -> page name resolution (find_page loop)
std::uint64_t s_prof_ensure_ns = 0;  // of that, time in the Step-2 ensure/patch loop
std::uint64_t s_prof_calls     = 0;  // eval_cb invocations timed
std::uint64_t s_prof_ops_pages = 0;  // invocations that had >= 1 paged src
std::uint64_t s_prof_ensures   = 0;  // total ensure() calls (pages touched)

inline std::uint64_t wp_now_ns() {
    return (std::uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// RAII: accumulates elapsed host time into s_prof_total_ns on scope exit,
// so every return path of eval_cb past construction is counted once.
struct ProfGuard {
    bool          on;
    std::uint64_t t0;
    ~ProfGuard() {
        if (on) {
            s_prof_total_ns += wp_now_ns() - t0;
            ++s_prof_calls;
            // MAD-LAB 2026-08-21: periodic in-band dump. The profile used to
            // print only from the pager destructor, but the spine's shutdown
            // wedges indefinitely on some hosts (SIGTERM -> "cleaning up" ->
            // hang; two capture attempts lost to SIGKILL), so a live run
            // could never surface the numbers. Profile mode only; costs one
            // clock read per call against a path this flag exists to time.
            static std::uint64_t s_last_dump_ns = t0;
            const std::uint64_t now = wp_now_ns();
            if (now - s_last_dump_ns > 30ull * 1000000000ull) {
                s_last_dump_ns = now;
                weight_pager_eval_cb_print_profile();
            }
        }
    }
};

// Compile-time: the async bookkeeping stores HIP/CUDA event types.
#if defined(GGML_USE_HIP) || defined(GGML_USE_CUDA)
struct AsyncTransferEvent {
    int page_idx = -1;
    int event_handle = -1;
};

// Physical HIP ordinal (raw hip* calls) of the device a tensor lives on. Resolved
// by PCI bus id; never parsed out of the device name.
int hip_device_idx_from_tensor(const ggml_tensor * tensor) {
    if (tensor == nullptr || tensor->buffer == nullptr) {
        return -1;
    }
    return hip_ordinal_for_buft(ggml_backend_buffer_get_type(tensor->buffer));
}

// ggml device index (the id ggml_cuda_get_wp_compute_stream takes) of the device
// behind a buffer type: its position in that device's backend registry. Distinct
// from the physical HIP ordinal whenever ggml splits or reorders devices.
int ggml_device_idx_from_buft(ggml_backend_buffer_type_t buft) {
    if (buft == nullptr) {
        return -1;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (dev == nullptr) {
        return -1;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) {
        return -1;
    }
    const size_t n = ggml_backend_reg_dev_count(reg);
    for (size_t i = 0; i < n; ++i) {
        if (ggml_backend_reg_dev_get(reg, i) == dev) {
            return (int) i;
        }
    }
    return -1;
}

// ggml device index of a tensor's device (see ggml_device_idx_from_buft).
int ggml_device_idx_from_tensor(const ggml_tensor * tensor) {
    if (tensor == nullptr || tensor->buffer == nullptr) {
        return -1;
    }
    return ggml_device_idx_from_buft(ggml_backend_buffer_get_type(tensor->buffer));
}

// ggml device index of the device a pager allocates its pool on. Keyed by the
// pager's own device, never by whatever device happens to be current.
int ggml_device_idx_from_pager(const WeightPager * pager) {
    return pager != nullptr ? ggml_device_idx_from_buft(pager->device_buft()) : -1;
}

struct ScopedHipDevice {
    int prev = -1;
    hipError_t err = hipSuccess;

    explicit ScopedHipDevice(int target) {
        if (target < 0) {
            err = hipErrorInvalidDevice;
            return;
        }
        err = hipGetDevice(&prev);
        if (err != hipSuccess) {
            return;
        }
        err = hipSetDevice(target);
    }

    ~ScopedHipDevice() {
        if (err == hipSuccess && prev >= 0) {
            (void) hipSetDevice(prev);
        }
    }
};

struct PendingAsyncOp {
    WeightPager *     pager = nullptr;
    std::vector<int> pages;
    std::vector<AsyncTransferEvent> transfer_events;
    hipEvent_t       done = nullptr;
};

std::vector<int>            s_pinned_pages_prev_op;
std::vector<AsyncTransferEvent> s_async_events_prev_op;
std::vector<PendingAsyncOp> s_pending_async_ops;

// WP_PAGED_BATCH per-range pin lifecycle. Under paged-batch the callback does
// NOT unpin per-op; pins accumulate in s_range_pins across the current batch
// range, move to s_range_pins_pending when the range ends (eval_cb_op_return
// returns true), and are released at the top of the next callback — which the
// scheduler guarantees runs only after that range's compute+sync.
std::vector<int>            s_range_pins;
std::vector<int>            s_range_pins_pending;
// Bytes pinned in the current batch range — drives the reactive auto-break so a
// range never tries to pin more than fits in the pool (essential once evictions
// occur; a dense stretch has no routing boundary to bound it otherwise).
size_t                      s_range_pinned_bytes = 0;

void release_async_op(PendingAsyncOp & op) {
    WeightPager * owner = op.pager;
    for (int page_idx : op.pages) {
        if (owner != nullptr) {
            owner->unpin_page(page_idx);
        }
    }
    for (const AsyncTransferEvent & evt : op.transfer_events) {
        if (owner != nullptr) {
            owner->finish_async_transfer_event(evt.page_idx, evt.event_handle);
        }
    }
    if (op.done != nullptr) {
        (void) hipEventDestroy(op.done);
        op.done = nullptr;
    }
}
#else
std::vector<int> s_pinned_pages_prev_op;
std::vector<int> s_range_pins;
std::vector<int> s_range_pins_pending;
size_t           s_range_pinned_bytes = 0;
#endif
WeightPager * s_prev_op_pager = nullptr;
}  // namespace

void weight_pager_eval_cb_reset(WeightPager * pager) {
// Compile-time: teardown calls event APIs absent from other builds.
#if defined(GGML_USE_HIP) || defined(GGML_USE_CUDA)
    // WP_PAGED_BATCH: release any range pins still held at teardown (a range that
    // ended at a split boundary with no following callback, or reset mid-range).
    // Independent of async ensure, so do it before the async early-return.
    if (pager != nullptr && (!s_range_pins.empty() || !s_range_pins_pending.empty())) {
        for (int p : s_range_pins_pending) { pager->unpin_page(p); }
        for (int p : s_range_pins)         { pager->unpin_page(p); }
        s_range_pins.clear();
        s_range_pins_pending.clear();
    }
    s_range_pinned_bytes = 0;
    if (pager == nullptr || !pager->async_ensure_enabled()) {
        return;
    }

    for (size_t i = 0; i < s_pending_async_ops.size();) {
        PendingAsyncOp & op = s_pending_async_ops[i];
        if (op.pager != pager) {
            ++i;
            continue;
        }

        if (op.done != nullptr) {
            hipError_t st = hipEventSynchronize(op.done);
            if (st != hipSuccess) {
                LLAMA_LOG_WARN("[wp::eval_cb] async pin completion drain failed: %s\n",
                               hipGetErrorString(st));
            }
        } else {
            (void) hipDeviceSynchronize();
        }
        release_async_op(op);
        s_pending_async_ops.erase(s_pending_async_ops.begin() + (std::ptrdiff_t) i);
    }

    if (s_prev_op_pager == pager &&
        (!s_pinned_pages_prev_op.empty() || !s_async_events_prev_op.empty())) {
        // The previous op's pages live in this pager's pool, so its work was queued
        // on this pager's device.
        hipStream_t wp_stream = (hipStream_t) ggml_cuda_get_wp_compute_stream(ggml_device_idx_from_pager(pager));
        if (wp_stream != nullptr) {
            hipError_t st = hipStreamSynchronize(wp_stream);
            if (st != hipSuccess) {
                LLAMA_LOG_WARN("[wp::eval_cb] previous-op drain stream sync failed: %s\n",
                               hipGetErrorString(st));
            }
        } else {
            (void) hipDeviceSynchronize();
        }

        for (int page_idx : s_pinned_pages_prev_op) {
            pager->unpin_page(page_idx);
        }
        for (const AsyncTransferEvent & evt : s_async_events_prev_op) {
            pager->finish_async_transfer_event(evt.page_idx, evt.event_handle);
        }
        s_pinned_pages_prev_op.clear();
        s_async_events_prev_op.clear();
        s_prev_op_pager = nullptr;
    }
#else
    (void) pager;
#endif
}

void weight_pager_eval_cb_print_profile() {
    if (!wp_profile_enabled()) return;
    const double total_ms   = (double) s_prof_total_ns   / 1e6;
    const double pre_ms     = (double) s_prof_pre_ns     / 1e6;   // entry -> Step 1
    const double resolve_ms = (double) s_prof_resolve_ns / 1e6;   // Step 1 find_page loop
    const double ensure_ms  = (double) s_prof_ensure_ns  / 1e6;   // Step 2 ensure/patch
    const double other_ms   = total_ms - pre_ms - resolve_ms - ensure_ms;  // patch/tail + unaccounted
    LLAMA_LOG_WARN(
        "wp::eval_cb profile (WP_PROFILE_EVAL) — host-side callback time:\n"
        "  eval_cb_calls: %lu\n"
        "  ops_with_pages: %lu\n"
        "  ensure_calls (pages touched): %lu\n"
        "  eval_cb_host_total_ms: %.2f\n"
        "  pre_step1_ms (discard+async+mmid): %.2f\n"
        "  step1_resolve_ms (find_page loop): %.2f\n"
        "  ensure_phase_ms: %.2f\n"
        "  other_ms (patch+tail): %.2f\n"
        "  avg_us_per_eval_cb_call: %.3f\n"
        "  avg_us_pre_step1: %.3f\n"
        "  avg_us_step1_resolve: %.3f\n",
        (unsigned long) s_prof_calls,
        (unsigned long) s_prof_ops_pages,
        (unsigned long) s_prof_ensures,
        total_ms, pre_ms, resolve_ms, ensure_ms, other_ms,
        s_prof_calls ? ((double) s_prof_total_ns   / 1000.0) / (double) s_prof_calls : 0.0,
        s_prof_calls ? ((double) s_prof_pre_ns     / 1000.0) / (double) s_prof_calls : 0.0,
        s_prof_calls ? ((double) s_prof_resolve_ns / 1000.0) / (double) s_prof_calls : 0.0);
}

// Pins this pager contributed for the current op; empty when it contributed none.
static const std::vector<int> & wp_graph_pins_for(
        const std::map<WeightPager *, std::vector<int>> & pins, WeightPager * pager) {
    static const std::vector<int> s_empty;
    const auto it = pins.find(pager);
    return it == pins.end() ? s_empty : it->second;
}

// Layer (block) index carried by a GGUF tensor name "blk.<N>.<...>", or -1 when
// the name is absent or carries no block. The catalog derives the same value
// (PageMeta::block_idx); this is for the eval callback's per-op name checks.
static int block_idx_from_tensor_name(const char * name) {
    static const char prefix[] = "blk.";
    if (name == nullptr || std::strncmp(name, prefix, sizeof(prefix) - 1) != 0) {
        return -1;
    }
    const char * p = name + sizeof(prefix) - 1;
    char * end = nullptr;
    const long v = std::strtol(p, &end, 10);
    if (end == p || *end != '.' || v < 0 || v > 0x7fff) {
        return -1;
    }
    return (int) v;
}

// Lowest block index held by any page in the pager set: the first layer of the
// forward pass. Computed once per pager set (the catalog is fixed after init);
// -1 when no page carries a block.
static int first_paged_block(const WeightPagerSet * pagers) {
    static const WeightPagerSet * s_key   = nullptr;
    static int                    s_first = -1;
    if (pagers == nullptr) {
        return -1;
    }
    if (s_key == pagers) {
        return s_first;
    }
    int first = -1;
    for (const WeightPagerSet::Entry & entry : pagers->entries()) {
        const WeightPager * wp = entry.pager.get();
        if (wp == nullptr) {
            continue;
        }
        for (int i = 0; i < wp->n_pages(); ++i) {
            const int b = wp->page_meta(i).block_idx;
            if (b >= 0 && (first < 0 || b < first)) {
                first = b;
            }
        }
    }
    s_key   = pagers;
    s_first = first;
    return first;
}

bool weight_pager_eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    // Only act on the pre-execution call. The post-execution call is
    // informational and would re-trigger the same lookups.
    if (t == nullptr)     return true;
    auto * pagers = (WeightPagerSet *) user_data;
    if (pagers == nullptr || pagers->primary() == nullptr) return true;
    WeightPager * pager = pagers->primary();

    // The range-pinning batch state is intentionally single-pager. Keep the
    // established path byte-identical for one pager and use per-op routing for
    // multi-device catalogs.
    const bool batch_eval_cb = pagers->size() == 1 && wp_batch_eval_cb_enabled();
    const bool paged_batch   = batch_eval_cb && wp_paged_batch_enabled();
    // WP_PAGED_BATCH: release the previous range's pins now. The top of this
    // callback is guaranteed to run after that range's compute+sync (the
    // scheduler computes+syncs a range before it issues the next ask=true, and
    // before the ask=false on the range's last node).
    if (paged_batch && !s_range_pins_pending.empty()) {
        for (int p : s_range_pins_pending) { pager->unpin_page(p); }
        s_range_pins_pending.clear();
    }
    if (!ask)             return true;

    // --- Cross-layer prefetch (WP_PREFETCH_XLAYER), gated OFF by default -----
    // Guarded to HIP/CUDA because this block reaches for the hip*/cuda* side
    // channel (ggml_cuda_get_wp_compute_stream, keyed by the tensor's device) for an
    // async stream readback. That is an OPTIMISATION, not a requirement: the
    // only backend-specific thing this block needs is a device->host copy of two
    // small tensors, which ggml_backend_tensor_get provides on every backend.
    // So the block compiles everywhere and Vulkan devices (a Vulkan device) prefetch too.
    // Previously HIP-gated (2026-07-11, commit 3e02da766) purely because the raw
    // hip* symbols broke the multi-backend compile.
    // At the ffn_gate_inp router MUL_MAT (start of each MoE block): src[0] is
    // the router weight (host-copied once per layer), src[1] is the residual
    // `cur` (== the expert input). Predict layers L+1..L+K's experts from `cur`
    // and speculatively prefetch them while layer L computes. The default path
    // (flag unset) never enters this block, so it stays byte-identical.
    if ((pagers->xlayer_prefetch_enabled() || pagers->host_prefetch_enabled()) &&
        t->op == GGML_OP_MUL_MAT &&
        t->src[0] != nullptr && t->src[1] != nullptr) {
        // CRITICAL-PATH PROFILE. This block runs INLINE in graph execution, per
        // layer per token. Wall and thread-CPU are taken separately because they
        // answer different questions and the difference is itself the answer:
        //   cpu         = work done ON this thread (the scalar router GEMV, the
        //                 f32 conversion, the double-precision softmax)
        //   wall - cpu  = time BLOCKED or descheduled (hipStreamSynchronize)
        // CLOCK_THREAD_CPUTIME_ID does not advance while blocked in the sync and
        // does not accrue time stolen by other processes, so `cpu` is immune to
        // the host-load drift that made tok/s unusable on a shared host (20-23%
        // within-arm spread, decision da055d88). Cost is one vdso clock_gettime
        // pair against a block that already does a D2H and ~1.5 MMAC.
        const auto blk_w0 = std::chrono::steady_clock::now();
        timespec   blk_c0{};
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &blk_c0);
        struct BlockProfile {
            WeightPager * p; std::chrono::steady_clock::time_point w0; timespec c0;
            ~BlockProfile() {
                timespec c1{};
                clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c1);
                const double cpu_ms =
                    (double)(c1.tv_sec - c0.tv_sec) * 1e3 + (double)(c1.tv_nsec - c0.tv_nsec) / 1e6;
                const double wall_ms =
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - w0).count();
                p->note_cb_prefetch_cost(wall_ms, cpu_ms);
            }
        } blk_prof{pager, blk_w0, blk_c0};

        const char * w0 = ggml_get_name(t->src[0]);
        int L = -1;
        if (w0 != nullptr && std::strstr(w0, "ffn_gate_inp") != nullptr) {
            L = block_idx_from_tensor_name(w0);
        }
        if (L >= 0) {
            auto to_f32 = [](const void * src, ggml_type ty, int64_t n,
                             std::vector<float> & out) -> bool {
                out.resize((size_t) n);
                if (ty == GGML_TYPE_F32) {
                    std::memcpy(out.data(), src, (size_t) n * sizeof(float));
                    return true;
                }
                if (ty == GGML_TYPE_F16) {
                    const ggml_fp16_t * p = (const ggml_fp16_t *) src;
                    for (int64_t i = 0; i < n; ++i) out[i] = ggml_fp16_to_fp32(p[i]);
                    return true;
                }
                if (ty == GGML_TYPE_BF16) {
                    const uint16_t * p = (const uint16_t *) src;
                    for (int64_t i = 0; i < n; ++i) {
                        uint32_t b = ((uint32_t) p[i]) << 16; float f;
                        std::memcpy(&f, &b, sizeof(f)); out[i] = f;
                    }
                    return true;
                }
                return false;
            };
// Compile-time: the optional fast readback uses a CUDA-family stream API.
#if defined(GGML_USE_HIP) || defined(GGML_USE_CUDA)
            // Stream of the device the router op itself runs on (the tensor's own device).
            hipStream_t wp_stream = pager->is_vulkan()
                ? nullptr
                : (hipStream_t) ggml_cuda_get_wp_compute_stream(ggml_device_idx_from_tensor(t));
#endif
            // WP_PREFETCH_XLAYER_NOSYNC: skip the per-layer stream sync to isolate
            // its cost. h may be mid-copy => predictions can be stale, but prefetch
            // never affects decoded output, only recall — safe as a measurement.
            // Only meaningful on the async stream path; the generic readback is
            // synchronous by construction.
            static const int s_xl_nosync = [](){ const char* e=std::getenv("WP_PREFETCH_XLAYER_NOSYNC"); return (e&&e[0]=='1')?1:0; }();
            (void) s_xl_nosync;
            // Takes the TENSOR rather than a raw device pointer so the generic
            // path can go through the backend's buffer interface.
            auto d2h = [&](const struct ggml_tensor * src_t, std::vector<char> & host) -> bool {
                if (src_t == nullptr) return false;
                const size_t nb = ggml_nbytes(src_t);
                if (nb == 0) return false;
                host.resize(nb);
                // Prefer the backend's own buffer interface. On a MIXED-BACKEND box
                // (CUDA + Vulkan compiled into one binary) a compile-time branch
                // is wrong: it would run cudaMemcpy against a Vulkan tensor's data
                // pointer. The buffer knows which backend owns it; the raw stream
                // path below is only for tensors with no buffer at all.
                if (src_t->buffer != nullptr) {
                    ggml_backend_tensor_get(src_t, host.data(), 0, nb);
                    return true;
                }
// Compile-time: the raw-pointer fallback calls an API absent from other builds.
#if defined(GGML_USE_HIP) || defined(GGML_USE_CUDA)
                const void * dptr = src_t->data;
                if (dptr != nullptr) {
                    hipError_t ce;
                    if (wp_stream != nullptr) {
                        ce = hipMemcpyAsync(host.data(), dptr, nb, hipMemcpyDeviceToHost, wp_stream);
                        if (ce == hipSuccess && !s_xl_nosync) ce = hipStreamSynchronize(wp_stream);
                    } else if (!s_xl_nosync) {
                        hipDeviceSynchronize();
                        ce = hipMemcpy(host.data(), dptr, nb, hipMemcpyDeviceToHost);
                    } else {
                        ce = hipMemcpy(host.data(), dptr, nb, hipMemcpyDeviceToHost);
                    }
                    return ce == hipSuccess;
                }
#endif
                // No buffer and no HIP/CUDA raw path: decline to predict from this
                // tensor rather than guess at its memory.
                return false;
            };
            // 1) capture this layer's router weight once (n_embd x n_expert).
            if (!pagers->predictors_have_router(L)) {
                ggml_tensor * w = t->src[0];
                const int n_embd   = (int) w->ne[0];
                const int n_expert = (int) w->ne[1];
                std::vector<char>  hbuf;
                std::vector<float> wf;
                if (n_embd > 0 && n_expert > 0 &&
                    d2h(w, hbuf) &&
                    to_f32(hbuf.data(), w->type, (int64_t) n_embd * n_expert, wf)) {
                    pagers->note_router_weight(
                        L, wf.data(), n_expert, n_embd);
                }
            }
            // 2) predict + speculatively prefetch from the residual, per token
            //    row (DFlash draft rows union naturally via the pager's dedup).
            {
                ggml_tensor * hh = t->src[1];
                const int n_embd = (int) hh->ne[0];
                const int n_tok  = (int) hh->ne[1];
                std::vector<char>  hbuf;
                std::vector<float> hf;
                if (n_embd > 0 && n_tok > 0 &&
                    d2h(hh, hbuf) &&
                    to_f32(hbuf.data(), hh->type, (int64_t) n_embd * n_tok, hf)) {
                    for (int j = 0; j < n_tok; ++j) {
                        // xlayer stays INLINE: it allocates pool slots and
                        // submits to the PrefetchScheduler, neither of which is
                        // thread-safe. Only the host/RAM path moves off-thread.
                        const float * hidden =
                            hf.data() + (size_t) j * n_embd;
                        pagers->submit_xlayer_prefetch(hidden, L);
                        pagers->submit_host_prefetch(
                            hidden, n_embd, L,
                            pagers->host_prefetch_async_enabled());
                    }
                }
            }
        }
    }
    // (cross-layer prefetch: backend-generic, HIP/CUDA take an async stream fast path)
    const bool eval_debug = eval_debug_enabled();
    const uint64_t sync_fallbacks_before =
        batch_eval_cb ? pager->sync_fallback_count() : 0;
    bool routing_tls_set = false;
    auto eval_cb_op_return = [&]() -> bool {
        bool end_range;
        // WP_PAGED_BATCH: break the batch range at every routing boundary
        // (each MUL_MAT_ID and its ids-producer). Ending the range here forces
        // the scheduler's compute+sync, so the router's ids are materialized
        // before the next range reads them, and the routing op runs isolated
        // (fixes the read-before-produce H3 + TLS take-steal H4 faults).
        if (paged_batch && pager->is_routing_break(t)) {
            end_range = true;
        } else if (batch_eval_cb &&
                   pager->batch_safe() &&
                   !routing_tls_set &&
                   pager->sync_fallback_count() == sync_fallbacks_before) {
            end_range = false;
        } else {
            end_range = true;
        }
        // 5b reactive auto-break: bound the range's pinned working set so it fits
        // the pool. Without this, a dense stretch (no routing boundary) grows until
        // a pin can't be satisfied under eviction -> alloc_slot -1 -> page-in fault.
        // Break at 70% of the arena, leaving headroom for the next range's pins.
        if (paged_batch && !end_range &&
            s_range_pinned_bytes >= (pager->pool_arena_bytes() / 10) * 7) {
            end_range = true;
        }
        if (paged_batch && end_range) {
            // Range ends after this op: hand its accumulated pins to the pending
            // set, released at the top of the next callback (post-sync).
            for (int p : s_range_pins) { s_range_pins_pending.push_back(p); }
            s_range_pins.clear();
            s_range_pinned_bytes = 0;
        }
        return end_range;
    };

    // WP_PROFILE_EVAL: time the whole callback body (every return path past
    // here is counted once via the RAII guard). Zero cost when disabled.
    // prof_t0 is captured once and reused by the pre-Step1 / resolve sub-timers.
    const bool          wp_profile = wp_profile_enabled();
    const std::uint64_t prof_t0    = wp_profile ? wp_now_ns() : 0;
    ProfGuard           prof_guard{wp_profile, prof_t0};

// Compile-time: clearing the CUDA TLS requires its linked side-channel symbol.
#if defined(GGML_USE_HIP) || defined(GGML_USE_CUDA)
    // MAD-230: discard any stale routed_expert_ptrs TLS that wasn't
    // consumed by a CUDA kernel on the previous op. eval_cb fires
    // for EVERY op the scheduler dispatches, including ops that
    // land on non-CUDA backends (CPU fallback for unusual shapes,
    // multi-backend split graphs, etc). If a MoE MUL_MAT_ID op gets
    // assigned to a non-CUDA backend, eval_cb's routing block below
    // sets the TLS but no CUDA kernel consumes it. The next CUDA op
    // — which may be a totally unrelated non-MoE op — then sees a
    // stale TLS, and any kernel that peeks via
    // ggml_cuda_has_routed_expert_ptrs() (or any path that calls
    // take_) gets a pointer to expert_ptrs that have nothing to do
    // with the current op, leading to near-null GPU faults during
    // decode. Defensively discard here so the slate is clean before
    // we (maybe) set it again for this op.
    ggml_cuda_discard_routed_expert_ptrs();
#endif

// Compile-time: async pin retirement uses HIP/CUDA event APIs.
#if defined(GGML_USE_HIP) || defined(GGML_USE_CUDA)
    if (pager->async_ensure_enabled()) {
        for (size_t i = 0; i < s_pending_async_ops.size();) {
            hipError_t st = hipEventQuery(s_pending_async_ops[i].done);
            if (st == hipSuccess) {
                release_async_op(s_pending_async_ops[i]);
                s_pending_async_ops.erase(s_pending_async_ops.begin() + (std::ptrdiff_t) i);
                continue;
            }
            if (st != hipErrorNotReady) {
                LLAMA_LOG_WARN("[wp::eval_cb] async pin completion query failed: %s\n",
                               hipGetErrorString(st));
                release_async_op(s_pending_async_ops[i]);
                s_pending_async_ops.erase(s_pending_async_ops.begin() + (std::ptrdiff_t) i);
                continue;
            }
            ++i;
        }

        if (!s_pinned_pages_prev_op.empty() || !s_async_events_prev_op.empty()) {
            WeightPager * prev_owner = s_prev_op_pager != nullptr ? s_prev_op_pager : pager;
            hipStream_t wp_stream = (hipStream_t) ggml_cuda_get_wp_compute_stream(ggml_device_idx_from_pager(prev_owner));
            if (wp_stream != nullptr) {
                PendingAsyncOp op;
                op.pager = s_prev_op_pager != nullptr ? s_prev_op_pager : pager;
                op.pages = std::move(s_pinned_pages_prev_op);
                op.transfer_events = std::move(s_async_events_prev_op);
                s_pinned_pages_prev_op.clear();
                s_async_events_prev_op.clear();
                s_prev_op_pager = nullptr;

                hipError_t err = hipEventCreateWithFlags(&op.done, hipEventDisableTiming);
                if (err == hipSuccess) {
                    err = hipEventRecord(op.done, wp_stream);
                }
                if (err == hipSuccess) {
                    s_pending_async_ops.push_back(std::move(op));
                } else {
                    LLAMA_LOG_WARN("[wp::eval_cb] async pin completion record failed: %s\n",
                                   hipGetErrorString(err));
                    hipStreamSynchronize(wp_stream);
                    release_async_op(op);
                }
            } else {
                hipDeviceSynchronize();
                WeightPager * owner = s_prev_op_pager != nullptr ? s_prev_op_pager : pager;
                for (int prev_page : s_pinned_pages_prev_op) {
                    owner->unpin_page(prev_page);
                }
                for (const AsyncTransferEvent & evt : s_async_events_prev_op) {
                    owner->finish_async_transfer_event(evt.page_idx, evt.event_handle);
                }
                s_pinned_pages_prev_op.clear();
                s_async_events_prev_op.clear();
                s_prev_op_pager = nullptr;
            }
        }
    } else
#endif
    {
        // MAD-231: drain pins from the PREVIOUS op's pages now that the GPU
        // has had a full eval-cb-cycle of latency to finish reading them.
        WeightPager * owner =
            s_prev_op_pager != nullptr ? s_prev_op_pager : pager;
        for (int prev_page : s_pinned_pages_prev_op) {
            owner->unpin_page(prev_page);
        }
        s_pinned_pages_prev_op.clear();
        s_prev_op_pager = nullptr;
    }

// Compile-time: only CUDA-family builds declare the stream-wait helper below.
#if defined(GGML_USE_HIP) || defined(GGML_USE_CUDA)
    auto enqueue_async_wait_for_page = [](WeightPager * owner, int page_idx,
                                          std::vector<AsyncTransferEvent> & prev_events) {
        if (!owner->async_ensure_enabled()) return;
        const int evt = owner->take_async_transfer_event(page_idx);
        if (evt < 0) return;

        hipStream_t wp_stream = (hipStream_t) ggml_cuda_get_wp_compute_stream(ggml_device_idx_from_pager(owner));
        if (wp_stream != nullptr && owner->enqueue_async_transfer_wait(evt, wp_stream)) {
            prev_events.push_back(AsyncTransferEvent{page_idx, evt});
            return;
        }

        if (!owner->synchronize_async_transfer_event(evt)) {
            LLAMA_LOG_WARN("[wp::eval_cb] async transfer event synchronize failed for page %d\n",
                           page_idx);
        }
        owner->finish_async_transfer_event(page_idx, evt);
    };
#endif

    // Page indices are LOCAL to each pager's catalog, so pins must be kept per
    // owner. Pooling them into one vector and handing it to a single pager pins
    // the wrong pages on that pager and leaves the other pager's pages
    // unprotected against eviction while they are still in use.
    std::map<WeightPager *, std::vector<int>> graph_pins_by_pager;
    auto capture_ptr_for_page = [t, &graph_pins_by_pager](
            WeightPager * owner, int page_idx, void * current) -> void * {
        if (!owner->hip_graphs_enabled()) {
            return current;
        }
        if (!owner->try_add_graph_pin_page(
                (const void *) t, page_idx, graph_pins_by_pager[owner])) {
            return current;
        }
        const int slot = owner->slot_for_page(page_idx);
        void * base = owner->slot_base_for_capture(slot);
        return base != nullptr ? base : current;
    };

    // Layer-0 FA: (1) flush sample-oracle tid2eid I/O (free slots, then
    // protected LRU) so hash experts load under the resident device attention;
    // (2) optional sticky hist spec (WP_STICKY_SPEC=1).
    if (t->op == GGML_OP_FLASH_ATTN_EXT) {
        // "First layer of the pass" is the lowest block the catalog holds, not
        // a literal block number.
        const int first_block = first_paged_block(pagers);
        bool layer0_fa = false;
        for (int si = 0; si < GGML_MAX_SRC && first_block >= 0; ++si) {
            const struct ggml_tensor * s = t->src[si];
            if (s == nullptr) {
                break;
            }
            if (block_idx_from_tensor_name(ggml_get_name(s)) == first_block) {
                layer0_fa = true;
                break;
            }
            if (s->view_src != nullptr &&
                block_idx_from_tensor_name(ggml_get_name(s->view_src)) == first_block) {
                layer0_fa = true;
                break;
            }
        }
        if (layer0_fa) {
            (void) pagers->flush_sample_oracle_at_fa();
            static int s_sticky_spec = -1;
            if (s_sticky_spec < 0) {
                const char * e = std::getenv("WP_STICKY_SPEC");
                s_sticky_spec = (e != nullptr && e[0] == '1') ? 1 : 0;
            }
            if (s_sticky_spec == 1) {
                (void) pagers->prefetch_sticky_hot_experts();
            }
        }
    }

    // Diagnostic: detect MUL_MAT_ID ops and check whether their weight
    // source is a consolidated MoE parent. This is the entry point for
    // routing-aware paging (MAD-88 Phase 2 part 2). Currently informational
    // only — without the kernel-side scatter variant the per-expert paging
    // can't replace the consolidated tensor read, so this just counts and
    // reports what would be needed.
    if (t->op == GGML_OP_MUL_MAT_ID) {
        ++g_debug.mmid_ops_seen;
        if (t->src[0] != nullptr) {
            const WeightPagerSet::Route weight_route =
                pagers->find_page(ggml_get_name(t->src[0]));
            if (weight_route) {
                WeightPager * weight_pager = weight_route.pager;
                const int weight_page = weight_route.page_idx;
                const auto & meta = weight_pager->page_meta(weight_page);
                if (meta.is_consolidated) {
                    ++g_debug.mmid_consolidated;

                    // Count sub-experts of this parent (contiguous insertion
                    // order — see PageCatalog::add_consolidated_experts).
                    int n_subs = 0;
                    for (int i = weight_page + 1; i < weight_pager->n_pages(); ++i) {
                        const auto & sub = weight_pager->page_meta(i);
                        if (!sub.is_sub_expert || sub.parent_page_idx != weight_page) {
                            break;
                        }
                        ++n_subs;
                    }

                    if (g_debug.mmid_consolidated <= 4) {
                        LLAMA_LOG_INFO("[wp::eval_cb] MUL_MAT_ID over consolidated tensor '%s' (parent=%d, %d sub-experts)\n",
                                       ggml_get_name(t->src[0]), weight_page, n_subs);
                    }

// Ambiguous: CUDA APIs require this guard, but it also encloses Vulkan routing.
#if defined(GGML_USE_HIP) || defined(GGML_USE_CUDA)
                    // MAD-88 Phase 2-6: routing-aware paging.
                    //
                    // Read the indices tensor (t->src[2], shape
                    // [n_expert_used, n_tokens, n_seqs]), build the unique
                    // active expert set, ensure() each active sub-expert
                    // page, populate a device-side pointer array, and
                    // hand it to the kernel via the TLS side channel.
                    //
                    // The ensure()d slot pointers are valid for the
                    // duration of this op — the kernel reads them before
                    // we get the next eval_cb invocation, and the wp pool
                    // doesn't evict slots that were just ensure()d (LRU
                    // tracks insertion order).
                    //
                    // Per-device pointer cache: each HIP device needs its
                    // own device allocation for the table consumed by MMQ.
                    struct ggml_tensor * idx_tensor = t->src[2];
                    if (n_subs > 0 && idx_tensor != nullptr) {
                        const bool runtime_vulkan = weight_pager->is_vulkan();
                        {
                            // Device identity comes from the tensor's own buffer
                            // (the index tensor is the fallback), never from a name.
                            const ggml_tensor * dev_src = t;
                            if (!runtime_vulkan && hip_device_idx_from_tensor(t) < 0) {
                                dev_src = idx_tensor;
                            }
                            // target_device: physical HIP ordinal for raw hip* calls.
                            // target_ggml: ggml device index for the compute-stream accessor.
                            int target_device = runtime_vulkan ? -1 : hip_device_idx_from_tensor(dev_src);
                            const int target_ggml = runtime_vulkan ? -1 : ggml_device_idx_from_tensor(dev_src);
                            ScopedHipDevice hip_device(target_device);
                            if (!runtime_vulkan && hip_device.err != hipSuccess) {
                                LLAMA_LOG_WARN("[wp::eval_cb] hipSetDevice(%d) for expert_ptrs failed: %s\n",
                                               target_device, hipGetErrorString(hip_device.err));
                            }

                            // Per-device expert-pointer table, sized to the largest expert
                            // count seen (grown on demand; never a fixed model-shaped cap).
                            struct DevExpertPtrs { const void * * ptr = nullptr; int cap = 0; };
                            static std::unordered_map<int, DevExpertPtrs> s_dev_expert_ptrs_by_device;
                            const void * * dev_expert_ptrs = nullptr;
                            if (!runtime_vulkan && hip_device.err == hipSuccess) {
                                DevExpertPtrs & slot = s_dev_expert_ptrs_by_device[target_device];
                                if (slot.ptr != nullptr && slot.cap >= n_subs) {
                                    dev_expert_ptrs = slot.ptr;
                                } else {
                                    const int new_cap = std::max(n_subs, 2 * slot.cap);
                                    const void * * fresh = nullptr;
                                    hipError_t alloc_err = hipMalloc((void **) &fresh,
                                                                     (size_t) new_cap * sizeof(const void *));
                                    if (alloc_err == hipSuccess) {
                                        if (slot.ptr != nullptr) {
                                            // Old table may still be read by queued kernels.
                                            (void) hipDeviceSynchronize();
                                            (void) hipFree((void *) slot.ptr);
                                        }
                                        slot.ptr = fresh;
                                        slot.cap = new_cap;
                                        dev_expert_ptrs = fresh;
                                    } else {
                                        LLAMA_LOG_WARN("[wp::eval_cb] hipMalloc for expert_ptrs on device %d failed: %s\n",
                                                       target_device, hipGetErrorString(alloc_err));
                                    }
                                }
                            }

                            if (runtime_vulkan || dev_expert_ptrs != nullptr) {
                                // Pick up the GGML CUDA compute stream so all
                                // host-device transfers below are stream-ordered
                                // with the kernels that produce / consume them.
                                // GGML creates compute streams with
                                // cudaStreamNonBlocking (common.cuh:1439), so a
                                // synchronous hipMemcpy on the default stream
                                // does NOT serialize with them. If the stream
                                // is absent or belongs to another device, fall
                                // back to host-ordered synchronous copies.
                                hipStream_t wp_stream = runtime_vulkan
                                    ? nullptr
                                    : (hipStream_t) ggml_cuda_get_wp_compute_stream(target_ggml);
// Compile-time: stream-device inspection is unavailable in CUDA 12.0.
#if defined(GGML_USE_HIP)
                                if (!runtime_vulkan && wp_stream != nullptr) {
                                    hipDevice_t stream_device = -1;
                                    hipError_t stream_err = hipStreamGetDevice(wp_stream, &stream_device);
                                    if (stream_err != hipSuccess || (int) stream_device != target_device) {
                                        LLAMA_LOG_WARN("[wp::eval_cb] compute stream device mismatch for expert_ptrs "
                                                       "(target=%d, stream=%d, err=%s); using sync copies\n",
                                                       target_device, (int) stream_device, hipGetErrorString(stream_err));
                                        wp_stream = nullptr;
                                    }
                                }
#else
                                // CUDA: this verification is UNAVAILABLE, not merely skipped.
                                // cudaStreamGetDevice landed in CUDA 12.8 and we build against
                                // 12.0. Substituting cudaGetDevice would answer a different
                                // question -- the active device, which ScopedHipDevice has
                                // already set to target_device above -- making the guard
                                // tautologically true. An inert safety check is worse than an
                                // acknowledged gap, so we take neither.
                                //
                                // Accepted because the stream is device-indexed by
                                // construction: ggml_cuda_get_wp_compute_stream(target_device)
                                // returns tls_wp_compute_stream[target_device]. This guard was
                                // defence-in-depth against a bug in that accessor, and on CUDA
                                // we proceed unverified. Revisit if the build moves to CUDA
                                // 12.8+ (use cudaStreamGetDevice) or if a second CUDA device is
                                // ever paged to on one host.
#endif

                                // MAD-230 follow-up: periodic compute-stream
                                // drain so the GPU's command processor can
                                // schedule graphics-ring frames between MoE
                                // bursts. Without this, decode on a fast MoE
                                // model (a high-rate MoE decode issues thousands of MoE
                                // ops/sec) saturates the compute ring densely
                                // enough that the graphics ring times out on
                                // a display-attached GPU (MODE1 reset → system
                                // restart). Yielding every N MoE ops creates
                                // frame-rate-equivalent windows for the
                                // compositor without significantly impacting
                                // throughput (stream sync is bounded to this
                                // stream, not device-wide). Tunable via
                                // WP_YIELD_EVERY_N_OPS; 0 disables.
                                static const int s_yield_every = []() {
                                    const char * env = std::getenv("WP_YIELD_EVERY_N_OPS");
                                    if (env == nullptr) return 32;
                                    char * end = nullptr;
                                    long v = std::strtol(env, &end, 10);
                                    return (end != env && v >= 0) ? (int) v : 32;
                                }();
                                static thread_local int s_yield_ctr = 0;
                                if (wp_stream != nullptr && s_yield_every > 0) {
                                    if (++s_yield_ctr >= s_yield_every) {
                                        s_yield_ctr = 0;
                                        hipStreamSynchronize(wp_stream);
                                    }
                                }

                                // Read indices to host. Stream-ordered async
                                // D2H + stream sync waits for the router-output
                                // kernel that produced idx_tensor->data without
                                // a device-wide stall. (sync hipMemcpy on the
                                // default stream is NOT a sufficient barrier
                                // against a non-blocking compute stream — see
                                // above.)
                                const int64_t n_indices = ggml_nelements(idx_tensor);
                                std::vector<int32_t> host_indices((size_t) n_indices, 0);

                                // Vulkan tensors have no dereferenceable data
                                // pointer, so the raw hip*/cuda* readback below
                                // fails and would silently skip the whole routed
                                // block. Use the backend-neutral accessor there.
                                bool idx_read_ok = false;
                                if (runtime_vulkan && idx_tensor->buffer != nullptr) {
                                    ggml_backend_tensor_get(idx_tensor, host_indices.data(), 0,
                                                            (size_t) n_indices * sizeof(int32_t));
                                    idx_read_ok = true;
                                }
                                hipError_t mc_err = hipSuccess;
                                if (idx_read_ok) {
                                    // already have the indices
                                } else if (runtime_vulkan) {
                                    mc_err = hipErrorInvalidValue;
                                } else if (wp_stream != nullptr) {
                                    mc_err = hipMemcpyAsync(host_indices.data(),
                                                            idx_tensor->data,
                                                            (size_t) n_indices * sizeof(int32_t),
                                                            hipMemcpyDeviceToHost,
                                                            wp_stream);
                                    if (mc_err == hipSuccess) {
                                        mc_err = hipStreamSynchronize(wp_stream);
                                    }
                                } else {
                                    hipDeviceSynchronize();
                                    mc_err = hipMemcpy(host_indices.data(),
                                                       idx_tensor->data,
                                                       (size_t) n_indices * sizeof(int32_t),
                                                       hipMemcpyDeviceToHost);
                                }
                                if (mc_err == hipSuccess) {
                                    // Build active expert set first so we can
                                    // pipeline the page-ins. (MAD-88 Phase 9c.)
                                    std::vector<const void *> host_ptrs((size_t) n_subs, nullptr);
                                    std::unordered_set<int> active;
                                    for (int32_t idx : host_indices) {
                                        if (idx < 0 || idx >= n_subs) continue;
                                        active.insert((int) idx);
                                    }

                                    // WP_CAPTURE_ROUTING (read-only, gated OFF by
                                    // default): dump the router input (gate op
                                    // src[1]) + selected experts + layer, per token,
                                    // for offline cross-layer prediction analysis.
                                    // Zero effect on the paging path when unset.
                                    {
                                        static const int s_cap_routing = [](){
                                            const char* e = std::getenv("WP_CAPTURE_ROUTING");
                                            return (e && e[0]=='1') ? 1 : 0;
                                        }();
                                        // Gate projection = catalog role of the routed weight.
                                        if (s_cap_routing && t->src[1]!=nullptr && (meta.expert_role_mask & ROLE_GATE) != 0) {
                                            // Output file: WP_CAPTURE_ROUTING_PATH, default in the working directory.
                                            static FILE* s_cap_fp = [](){
                                                const char* p = std::getenv("WP_CAPTURE_ROUTING_PATH");
                                                return std::fopen((p && p[0]) ? p : "wp_routing_capture.bin", "wb");
                                            }();
                                            if (s_cap_fp!=nullptr) {
                                                ggml_tensor* ri = t->src[1];
                                                const size_t nb = ggml_nbytes(ri);
                                                std::vector<char> hbuf(nb);
                                                hipError_t ce;
                                                if (wp_stream!=nullptr) {
                                                    ce = hipMemcpyAsync(hbuf.data(), ri->data, nb, hipMemcpyDeviceToHost, wp_stream);
                                                    if (ce==hipSuccess) ce = hipStreamSynchronize(wp_stream);
                                                } else {
                                                    hipDeviceSynchronize();
                                                    ce = hipMemcpy(hbuf.data(), ri->data, nb, hipMemcpyDeviceToHost);
                                                }
                                                if (ce==hipSuccess) {
                                                    int32_t hdr[4] = { (int32_t) meta.block_idx, (int32_t) ri->type,
                                                                       (int32_t) host_indices.size(), (int32_t) n_subs };
                                                    int64_t ne[4] = { ri->ne[0], ri->ne[1], ri->ne[2], ri->ne[3] };
                                                    std::fwrite(hdr,sizeof(hdr),1,s_cap_fp);
                                                    std::fwrite(ne,sizeof(ne),1,s_cap_fp);
                                                    std::fwrite(host_indices.data(),sizeof(int32_t),host_indices.size(),s_cap_fp);
                                                    std::fwrite(hbuf.data(),1,nb,s_cap_fp);
                                                    std::fflush(s_cap_fp);
                                                }
                                            }
                                        }
                                    }

                                    // WP_ENSURE_BATCH: multi-QD P2P page-in for MoE
                                    // actives. Default ON (measured: kills sync_fallbacks
                                    // serial path). WP_ENSURE_BATCH=0 disables.
                                    static int s_ensure_batch_env = -1;
                                    if (s_ensure_batch_env < 0) {
                                        const char * eb = std::getenv("WP_ENSURE_BATCH");
                                        s_ensure_batch_env = (eb != nullptr && eb[0] == '0') ? 0 : 1;
                                    }
                                    int    n_ensures = 0;
                                    void * first_active_slot = nullptr;
                                    std::vector<int> active_pages;
                                    active_pages.reserve(active.size());
                                    for (int e : active) {
                                        active_pages.push_back(weight_page + 1 + e);
                                    }
                                    // Feed draft-hot history (recent target routing).
                                    weight_pager->record_active_expert_pages(active_pages);
                                    const bool use_ensure_batch =
                                        (s_ensure_batch_env == 1) || weight_pager->draft_window_active();
                                    if (use_ensure_batch) {
                                        // Concurrent P2P for actives. On decode-sized
                                        // sets (one token's routed set) also pull gate/up/down
                                        // sisters into the same burst (cap 18) so one
                                        // layer pays one multi-QD wait. Measured:
                                        // async-only sisters (wait this weight only)
                                        // regressed ~2.03 -> 1.68 t/s — smaller
                                        // avg_n (~3.4) and more ensure_batch calls
                                        // cost more than gate-compute hide of
                                        // sister I/O. Prefill stays actives-only.
                                        // Sister-batch eligibility. Decode-shaped active sets
                                        // (one token: at most n_expert_used experts) get the
                                        // sister tensors pulled into the same burst; prefill
                                        // (union over the whole batch, usually most experts)
                                        // stays on the actives-only path.
                                        //
                                        // The bound is read from the model, not hardcoded:
                                        // idx_tensor is [n_expert_used, n_tokens, n_seqs], so
                                        // ne[0] is the model's routed-expert count per token.
                                        // The threshold is 2 * n_expert_used, which equals the
                                        // previous fixed default (12) for top-6 routing.
                                        // WP_ENSURE_BATCH_SISTER_MAXK overrides it (0 disables).
                                        //
                                        // Cap is DERIVED: a layer's three sister tensors for the
                                        // active experts is exactly 3*|active|. WP_ENSURE_BATCH_CAP
                                        // overrides it.
                                        static int s_sister_maxk_env = -1;  // -1 => derive from model
                                        static int s_sister_cap      = -1;  // 0 => derive 3*|active|
                                        if (s_sister_maxk_env == -1 && s_sister_cap < 0) {
                                            const char * e = std::getenv("WP_ENSURE_BATCH_SISTER_MAXK");
                                            s_sister_maxk_env = (e != nullptr) ? std::max(0, atoi(e)) : -1;
                                            const char * c = std::getenv("WP_ENSURE_BATCH_CAP");
                                            s_sister_cap  = (c != nullptr) ? std::max(1, atoi(c)) : 0;
                                        }
                                        const int n_expert_used = (int) std::max<int64_t>(1, idx_tensor->ne[0]);
                                        const int sister_maxk   = s_sister_maxk_env >= 0
                                            ? s_sister_maxk_env : 2 * n_expert_used;
                                        std::vector<int> batch_pages = active_pages;
                                        if ((int) active.size() <= sister_maxk) {
                                            static std::unordered_map<
                                                PagerPageKey, std::vector<int>,
                                                PagerPageKeyHash> s_sister_cache_eb;
                                            const PagerPageKey cache_key{
                                                weight_pager, weight_page};
                                            auto sister_it =
                                                s_sister_cache_eb.find(cache_key);
                                            if (sister_it == s_sister_cache_eb.end()) {
                                                std::vector<int> sisters;
                                                const int my_block = meta.block_idx;
                                                for (int i = 0; i < weight_pager->n_pages(); ++i) {
                                                    if (i == weight_page) continue;
                                                    const auto & p = weight_pager->page_meta(i);
                                                    if (!p.is_consolidated) continue;
                                                    if (p.block_idx != my_block) continue;
                                                    sisters.push_back(i);
                                                }
                                                sister_it = s_sister_cache_eb.emplace(
                                                    cache_key, std::move(sisters)).first;
                                            }
                                            const size_t cap = (s_sister_cap > 0)
                                                ? (size_t) s_sister_cap
                                                : active.size() * 3;   // the layer's 3 sister tensors
                                            batch_pages.reserve(cap);
                                            for (int sister_parent : sister_it->second) {
                                                if (batch_pages.size() >= cap) break;
                                                for (int e : active) {
                                                    if (batch_pages.size() >= cap) break;
                                                    if (e < 0 || e >= n_subs) continue;
                                                    batch_pages.push_back(sister_parent + 1 + e);
                                                }
                                            }
                                        }
                                        std::vector<void *> batch_ptrs;
                                        std::vector<int>    active_pinned;
                                        weight_pager->ensure_batch(batch_pages, batch_ptrs, active_pinned);
                                        // First |active| ptrs are this weight's experts.
                                        std::size_t ap = 0;
                                        for (int e : active) {
                                            void * slot =
                                                (ap < batch_ptrs.size()) ? batch_ptrs[ap] : nullptr;
                                            ++ap;
                                            if (slot != nullptr) {
                                                slot = capture_ptr_for_page(
                                                    weight_pager, weight_page + 1 + e, slot);
                                                host_ptrs[(size_t) e] = slot;
                                                if (first_active_slot == nullptr) {
                                                    first_active_slot = slot;
                                                }
                                                ++n_ensures;
// Compile-time: async event handoff is declared only for CUDA-family builds.
#if defined(GGML_USE_HIP) || defined(GGML_USE_CUDA)
                                                enqueue_async_wait_for_page(
                                                    weight_pager, weight_page + 1 + e,
                                                    s_async_events_prev_op);
#endif
                                            }
                                        }
                                        // Record the pins ensure_batch took so the
                                        // per-op / per-range lifecycle releases them.
                                        for (int p : active_pinned) {
                                            (paged_batch ? s_range_pins : s_pinned_pages_prev_op).push_back(p);
                                            if (paged_batch) { s_range_pinned_bytes += weight_pager->page_meta(p).size; }
                                        }
                                        if (!active_pinned.empty()) { s_prev_op_pager = weight_pager; }
                                    } else {
                                    // Pass 1: fire async prefetch for every
                                    // active expert. With io_uring (depth 4),
                                    // multiple preads can be in flight at
                                    // once. ensure() in pass 2 will see slots
                                    // already reserved + in-flight, and
                                    // wait_for completion instead of doing
                                    // a fresh sync pread.
                                    //
                                    // MAD-235: prefer the atomic batch path
                                    // (one io_uring_submit syscall for the
                                    // whole expert set). WP_BATCH_PREFETCH=0
                                    // reverts to per-expert loop for A/B
                                    // measurement / regression rollback.
                                    static int s_batch_prefetch_env = -1;
                                    if (s_batch_prefetch_env < 0) {
                                        const char * env = std::getenv("WP_BATCH_PREFETCH");
                                        s_batch_prefetch_env = (env != nullptr && env[0] == '0') ? 0 : 1;
                                    }
                                    bool batch_ok = false;
                                    if (s_batch_prefetch_env != 0) {
                                        std::vector<int> active_pages;
                                        active_pages.reserve(active.size());
                                        for (int e : active) {
                                            active_pages.push_back(weight_page + 1 + e);
                                        }
                                        batch_ok = weight_pager->prefetch_pages_batch(active_pages);
                                    }
                                    if (!batch_ok) {
                                        // Either batch was disabled OR scheduler
                                        // refused (queue full / capacity tight).
                                        // Fall back to per-expert prefetch — best-
                                        // effort, ignores individual failures.
                                        for (int e : active) {
                                            const int sub_page_idx = weight_page + 1 + e;
                                            weight_pager->prefetch_page(sub_page_idx);
                                        }
                                    }
                                    // Drive the prefetch state machine forward
                                    // so submitted reads get out the door
                                    // before we start blocking on completions.
                                    weight_pager->tick();

                                    // Pass 2: ensure() each, harvesting slot
                                    // pointers. For pages whose prefetch is
                                    // already reaped, this is a fast cache
                                    // hit; for in-flight pages it waits on
                                    // the async completion; for unloaded
                                    // pages it falls back to sync.
                                    for (int e : active) {
                                        const int sub_page_idx = weight_page + 1 + e;
                                        void * slot = weight_pager->ensure(sub_page_idx);
                                        if (slot != nullptr) {
                                            slot = capture_ptr_for_page(
                                                weight_pager, sub_page_idx, slot);
                                            host_ptrs[(size_t) e] = slot;
                                            if (first_active_slot == nullptr) {
                                                first_active_slot = slot;
                                            }
                                            ++n_ensures;
// Compile-time: async event handoff is declared only for CUDA-family builds.
#if defined(GGML_USE_HIP) || defined(GGML_USE_CUDA)
                                            enqueue_async_wait_for_page(
                                                weight_pager, sub_page_idx,
                                                s_async_events_prev_op);
#endif
                                            // MAD-231: pin the slot so a later prefetch
                                            // alloc_slot in this same eval_cb can't evict
                                            // it. Unpinned in the NEXT eval_cb (above).
                                            weight_pager->pin_page(sub_page_idx);
                                            (paged_batch ? s_range_pins : s_pinned_pages_prev_op).push_back(sub_page_idx);
                                            if (paged_batch) { s_range_pinned_bytes += weight_pager->page_meta(sub_page_idx).size; }
                                            s_prev_op_pager = weight_pager;
                                        }
                                    }
                                    }  // end WP_ENSURE_BATCH else (existing prefetch+ensure path)

                                    // Safety: fill only INACTIVE expert slots with a non-null
                                    // sentinel. Active expert page-in failures must hard-error;
                                    // otherwise the routed kernel could run another expert's
                                    // weights and silently corrupt logits.
                                    for (size_t i = 0; i < host_ptrs.size(); ++i) {
                                        if (host_ptrs[i] != nullptr) {
                                            continue;
                                        }
                                        const int expert_id = (int) i;
                                        if (active.find(expert_id) != active.end()) {
                                            const int sub_page_idx = weight_page + 1 + expert_id;
                                            LLAMA_LOG_ERROR("[wp::eval_cb] active expert pointer missing: layer=%d "
                                                            "weight_page=%d expert=%d sub_page=%d tensor=\"%s\"\n",
                                                            meta.block_idx, weight_page, expert_id,
                                                            sub_page_idx, ggml_get_name(t->src[0]));
                                            GGML_ABORT("wp::eval_cb active expert page-in failed");
                                        }
                                        if (first_active_slot != nullptr) {
                                            host_ptrs[i] = first_active_slot;
                                        }
                                    }

// Compile-time: publishing expert offsets calls the Vulkan backend API.
#if defined(GGML_USE_VULKAN)
                                    // Vulkan consumption path. Unlike HIP/CUDA we
                                    // cannot hand the shader raw pointers: every slot
                                    // lives in one VkBuffer and the quantized matmul
                                    // indexes it as an array of quant blocks. So
                                    // publish each expert's offset in BLOCKS. The
                                    // pool's slot stride is padded to a multiple of
                                    // the block size for exactly this reason (see
                                    // PoolAllocator::init), so the division is exact
                                    // -- assert rather than trust it, because a
                                    // truncation here is silently wrong weights.
                                    // Runtime gate, not just the compile-time one
                                    // above: a multi-backend build (CUDA + Vulkan +
                                    // RPC) compiles both together, so GGML_USE_VULKAN is defined
                                    // even on a pure CUDA run. Without this the
                                    // block-alignment check below fires against a
                                    // CUDA pool (whose slots have no reason to be
                                    // block-multiples) and logs one ERROR per
                                    // expert per layer per token — measured at
                                    // ~100M lines / 200 MB in two minutes, which
                                    // buries the run rather than corrupting it.
                                    if (runtime_vulkan)
                                    {
                                        const size_t blk = ggml_type_size(t->src[0]->type);
                                        const uintptr_t pool_base =
                                            (uintptr_t) weight_pager->pool_base();
                                        std::vector<uint32_t> blk_off(host_ptrs.size(), 0);
                                        bool ok = blk != 0;
                                        for (size_t i = 0; ok && i < host_ptrs.size(); ++i) {
                                            if (host_ptrs[i] == nullptr) { continue; }
                                            const uintptr_t byte_off =
                                                (uintptr_t) host_ptrs[i] - pool_base;
                                            if (byte_off % blk != 0) {
                                                LLAMA_LOG_ERROR("[wp::eval_cb] vulkan: expert %zu slot offset %zu "
                                                                "is not a multiple of block size %zu\n",
                                                                i, (size_t) byte_off, blk);
                                                ok = false;
                                                break;
                                            }
                                            blk_off[i] = (uint32_t) (byte_off / blk);
                                        }
                                        if (ok) {
                                            ggml_backend_vk_wp_set_expert_offsets(
                                                weight_pager->pool_buf(), blk_off.data(),
                                                (int) blk_off.size());
                                            routing_tls_set = true;
                                            if (getenv("GGML_VK_WP_TRACE") != nullptr) {
                                                static int n = 0;
                                                if (n < 8) {
                                                    ++n;
                                                    fprintf(stderr, "[vk-wp-trace] publish  src0=%-28s off0=%u\n",
                                                            ggml_get_name(t->src[0]), blk_off[0]);
                                                }
                                            }
                                        }
                                    }
#endif

                                    // Write the per-expert pointer array via
                                    // stream-ordered async H2D. dev_expert_ptrs
                                    // is per HIP device and reused by MoE ops on
                                    // that same device. Stream ordering makes
                                    // that safe: the previous MMQ kernel's read
                                    // completes before this memcpy executes,
                                    // and the next MMQ kernel's read happens
                                    // after this memcpy completes. For pageable host memory,
                                    // hipMemcpyAsync H2D does an internal
                                    // staging copy before returning, so
                                    // host_ptrs going out of scope at end of
                                    // eval_cb is safe.
                                    if (!runtime_vulkan) {
                                        if (wp_stream != nullptr) {
                                            hipMemcpyAsync(dev_expert_ptrs,
                                                           host_ptrs.data(),
                                                           (size_t) n_subs * sizeof(const void *),
                                                           hipMemcpyHostToDevice,
                                                           wp_stream);
                                        } else {
                                            // Legacy fallback if the cuda backend
                                            // didn't publish a stream (shouldn't
                                            // happen with a properly initialised
                                            // GGML CUDA backend).
                                            hipDeviceSynchronize();
                                            hipMemcpy(dev_expert_ptrs,
                                                      host_ptrs.data(),
                                                      (size_t) n_subs * sizeof(const void *),
                                                      hipMemcpyHostToDevice);
                                        }
                                        ggml_cuda_set_routed_expert_ptrs(dev_expert_ptrs);
                                        routing_tls_set = true;
                                    }

                                    if (g_debug.mmid_consolidated <= 4) {
                                        LLAMA_LOG_INFO("[wp::eval_cb] routed: %d/%zu unique active experts ensured\n",
                                                       n_ensures, active.size());
                                    }

                                    // Patch the consolidated parent's buffer so ggml-cuda's
                                    // mul_mat_id assertions don't NULL-deref. The kernel
                                    // never reads parent->data when routed_expert_ptrs is
                                    // set, but ggml_cuda_mul_mat_id dereferences
                                    // src0->buffer->buft on entry to check for split
                                    // buffers (ggml-cuda.cu:2667). init_weight_pager left
                                    // src0->buffer = nullptr for paged tensors, so without
                                    // this patch we NULL-deref before reaching the
                                    // routing-aware dispatcher gate.
                                    ggml_backend_buffer_t pool_buf = weight_pager->pool_buf(weight_page);
                                    if (t->src[0]->buffer == nullptr && pool_buf != nullptr) {
                                        t->src[0]->buffer = pool_buf;
                                    }

                                    // MAD-88 Phase 9a: same-layer sister prefetch.
                                    // gate/up/down share the router active set. Fire
                                    // async prefetches for OTHER sister parents so
                                    // their NVMe reads overlap THIS op's compute
                                    // (ensure_batch waits only for this weight).
                                    // Sister discovery O(catalog) once per parent.
                                    static std::unordered_map<
                                        PagerPageKey, std::vector<int>,
                                        PagerPageKeyHash> s_sister_cache;
                                    const PagerPageKey sister_cache_key{
                                        weight_pager, weight_page};
                                    auto sister_it =
                                        s_sister_cache.find(sister_cache_key);
                                    if (sister_it == s_sister_cache.end()) {
                                        std::vector<int> sisters;
                                        const int my_block = meta.block_idx;
                                        for (int i = 0; i < weight_pager->n_pages(); ++i) {
                                            if (i == weight_page) continue;
                                            const auto & p = weight_pager->page_meta(i);
                                            if (!p.is_consolidated) continue;
                                            if (p.block_idx != my_block) continue;
                                            sisters.push_back(i);
                                        }
                                        sister_it = s_sister_cache.emplace(
                                            sister_cache_key, std::move(sisters)).first;
                                    }
                                    if (!sister_it->second.empty() && !active.empty()) {
                                        std::vector<int> sister_pages;
                                        sister_pages.reserve(sister_it->second.size() * active.size());
                                        for (int sister_parent : sister_it->second) {
                                            for (int e : active) {
                                                if (e < 0 || e >= n_subs) continue;
                                                sister_pages.push_back(sister_parent + 1 + e);
                                            }
                                        }
                                        if (!sister_pages.empty()) {
                                            if (!weight_pager->prefetch_pages_batch(sister_pages)) {
                                                for (int sp : sister_pages) {
                                                    weight_pager->prefetch_page(sp);
                                                }
                                            }
                                            // Push SQEs before we return so I/O is
                                            // in flight under the MoE kernel.
                                            weight_pager->tick();
                                        }
                                    }

                                    // MAD-233 — cross-layer N+K MoE expert prefetch.
                                    //
                                    // Project the CURRENT layer's active expert set forward to
                                    // layers [block+1, block+K]. We can't know the true active
                                    // set for future layers (the router decides per layer), but
                                    // empirical GGUF MoE models show 40-50% expert reuse across
                                    // consecutive tokens — locality enough that prefetching
                                    // the same indices means most ensure()s for the next layer
                                    // are cache hits, and the rest at least overlap NVMe I/O
                                    // with this layer's compute.
                                    //
                                    // Safety: MAD-231 slot pinning protects this layer's
                                    // in-flight slots from eviction by the prefetch alloc_slot.
                                    // Without that, the prefetch could evict a slot the current
                                    // op is still reading. With MAD-231 the worst case is
                                    // "prefetch couldn't find an unpinned slot, batch refused,
                                    // we don't get the win" — never corruption.
                                    //
                                    // WP_NEXT_LAYER_PREFETCH_K env tunes lookahead (default 1,
                                    // 0 disables). Cache the parent list per source-parent for
                                    // O(1) reuse across all 3 MUL_MAT_IDs of a layer.
                                    static int s_next_k = -1;
                                    if (s_next_k < 0) {
                                        const char * env = std::getenv("WP_NEXT_LAYER_PREFETCH_K");
                                        s_next_k = env ? std::atoi(env) : 1;
                                        if (s_next_k < 0) s_next_k = 0;
                                        LLAMA_LOG_INFO("[wp::eval_cb] WP_NEXT_LAYER_PREFETCH_K=%d "
                                                       "(0=disabled, requires MAD-231 pinning)\n",
                                                       s_next_k);
                                    }
                                    if (s_next_k > 0) {
                                        // Cache: weight_page -> vector of consolidated parent
                                        // indices for blocks [my_block+1, my_block+s_next_k].
                                        static std::unordered_map<
                                            PagerPageKey, std::vector<int>,
                                            PagerPageKeyHash>
                                            s_next_layer_parents_cache;
                                        const PagerPageKey next_cache_key{
                                            weight_pager, weight_page};
                                        auto next_it =
                                            s_next_layer_parents_cache.find(
                                                next_cache_key);
                                        if (next_it == s_next_layer_parents_cache.end()) {
                                            std::vector<int> next_parents;
                                            const int my_block = meta.block_idx;
                                            for (int i = 0; i < weight_pager->n_pages(); ++i) {
                                                const auto & p = weight_pager->page_meta(i);
                                                if (!p.is_consolidated) continue;
                                                if (p.block_idx <= my_block) continue;
                                                if (p.block_idx >  my_block + s_next_k) continue;
                                                next_parents.push_back(i);
                                            }
                                            next_it =
                                                s_next_layer_parents_cache.emplace(
                                                    next_cache_key,
                                                    std::move(next_parents)).first;
                                        }

                                        // Build a single batched prefetch covering every
                                        // (future_parent, active_expert) pair. The batch path
                                        // (MAD-235) collapses to one io_uring_submit syscall
                                        // and either queues the whole set atomically or refuses
                                        // — refusal falls back to per-page prefetch which is
                                        // best-effort.
                                        if (!next_it->second.empty()) {
                                            std::vector<int> future_pages;
                                            future_pages.reserve(next_it->second.size() * active.size());
                                            for (int future_parent : next_it->second) {
                                                for (int e : active) {
                                                    if (e < 0 || e >= n_subs) continue;
                                                    future_pages.push_back(future_parent + 1 + e);
                                                }
                                            }
                                            if (!future_pages.empty()) {
                                                weight_pager->mark_cross_layer_prefetch_candidates(future_pages);
                                                const bool batch_ok = weight_pager->prefetch_pages_batch(future_pages);
                                                if (!batch_ok) {
                                                    // Per-page fallback (best-effort, ignores
                                                    // individual failures — eviction will sort
                                                    // it out and ensure() on the next layer
                                                    // falls back to sync if nothing landed).
                                                    for (int fp : future_pages) {
                                                        weight_pager->prefetch_page(fp);
                                                    }
                                                }
                                                if (g_debug.mmid_consolidated <= 4) {
                                                    LLAMA_LOG_INFO("[wp::eval_cb] cross-layer prefetch: %zu pages "
                                                                   "(parents=%zu, K=%d, batch=%d)\n",
                                                                   future_pages.size(), next_it->second.size(),
                                                                   s_next_k, (int) batch_ok);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
#endif // GGML_USE_HIP
                }
            }
        }
    }

    // WP_PROFILE_EVAL: mark the entry -> Step-1 boundary (discard + async drain
    // + MUL_MAT_ID routing handling all live above this point).
    const std::uint64_t prof_tA = wp_profile ? wp_now_ns() : 0;
    if (wp_profile) s_prof_pre_ns += prof_tA - prof_t0;

    // Step 1: walk t->src[] and collect distinct paged-weight page indices.
    // A source counts as paged if either its own name or its view_src's
    // name is in the catalog. View tensors fall in the second category;
    // gallocr initialises their data to (char*)1 + view_offs (a sentinel
    // address), so we MUST overwrite their data before the op runs — bug
    // (bug B-P1 class: unpatched view sources).
    int  page_indices[GGML_MAX_SRC];
    WeightPager * page_pagers[GGML_MAX_SRC];
    int  n_page_indices = 0;
    int  highest_page   = -1;

    // DIAGNOSTIC (MAD-230 MoE near-null fault hunt): catch any src with
    // a sentinel-shaped data pointer (gallocr's (char*)1 + view_offs).
    // If a view of a paged consolidated parent reaches this op without
    // being patched, its data lives at 0x1 + view_offs → near-null fault
    // on kernel read. Log it BEFORE the standard skip path so we see it.
    // Gated behind WP_EVAL_DEBUG: this walked every src of every op on the
    // decode critical path unconditionally, adding host overhead per token
    // for a fault-hunt probe that only matters when actively debugging.
    if (eval_debug) for (int i = 0; i < GGML_MAX_SRC; ++i) {
        struct ggml_tensor * src = t->src[i];
        if (src == nullptr) break;
        const uintptr_t data_addr = (uintptr_t) src->data;
        if (data_addr != 0 && data_addr < 0x10000000ULL) {
            const char * vsrc_name = src->view_src ? ggml_get_name(src->view_src) : "(none)";
            const WeightPagerSet::Route psrc =
                pagers->find_page(ggml_get_name(src));
            const WeightPagerSet::Route psrc_v =
                src->view_src ? pagers->find_page(vsrc_name)
                              : WeightPagerSet::Route{};
            LLAMA_LOG_WARN("[wp::eval_cb][LOW_ADDR_DATA] op=%s op_name=\"%s\" src[%d]=\"%s\" "
                           "data=0x%lx view_offs=%zu view_src=\"%s\" "
                           "src_page=%d view_src_page=%d (consolidated? src=%d vsrc=%d)\n",
                           ggml_op_name(t->op), ggml_get_name(t), i, ggml_get_name(src),
                           (unsigned long) data_addr, src->view_offs, vsrc_name,
                           psrc.page_idx, psrc_v.page_idx,
                           (psrc ? (int) psrc.pager->page_meta(psrc.page_idx).is_consolidated : -1),
                           (psrc_v ? (int) psrc_v.pager->page_meta(psrc_v.page_idx).is_consolidated : -1));
            std::fflush(stderr);
        }
    }

    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        struct ggml_tensor * src = t->src[i];
        if (src == nullptr) break;

        WeightPagerSet::Route route =
            pagers->find_page(ggml_get_name(src));
        if (!route && src->view_src != nullptr) {
            route = pagers->find_page(ggml_get_name(src->view_src));
        }
        if (!route) continue;
        WeightPager * owner = route.pager;
        const int page_idx = route.page_idx;

        // MAD-88: skip consolidated MoE parents in the standard ensure()
        // path. The parent is metadata-only (no slot allocated, full
        // tensor size exceeds per-expert staging buffer). For MUL_MAT_ID
        // the routing-aware block above ensures the active sub-experts.
        // For any other op that references the consolidated tensor by
        // name (rare in practice — only views from the model loader
        // itself), the kernel reads from src->data which still points
        // at the placeholder. That's a known limitation; if it bites a
        // real model we'd need to ensure ALL sub-experts for that op.
        if (owner->page_meta(page_idx).is_consolidated) {
            continue;
        }

        // Dedupe: two views of the same weight in one op resolve to the
        // same page; we only need to ensure() once.
        bool already = false;
        for (int j = 0; j < n_page_indices; ++j) {
            if (page_pagers[j] == owner && page_indices[j] == page_idx) {
                already = true;
                break;
            }
        }
        if (!already) {
            page_pagers[n_page_indices] = owner;
            page_indices[n_page_indices++] = page_idx;
            if (pagers->size() == 1 && page_idx > highest_page) {
                highest_page = page_idx;
            }
        }
    }

    // WP_PROFILE_EVAL: Step-1 (find_page resolution over all srcs) ends here.
    if (wp_profile) s_prof_resolve_ns += wp_now_ns() - prof_tA;

    ++g_debug.ops_seen;
    if (n_page_indices == 0) {
        for (wp::WeightPagerSet::Entry & entry : pagers->entries()) {
            if (entry.pager->hip_graphs_enabled()) {
                entry.pager->update_graph_pins(
                    (const void *) t, wp_graph_pins_for(graph_pins_by_pager, entry.pager.get()));
            }
        }
        if (eval_debug) {
            // Diagnostic: did any src look like a weight tensor that we should have found?
            bool had_weight_looking_src = false;
            for (int i = 0; i < GGML_MAX_SRC; ++i) {
                struct ggml_tensor * s = t->src[i];
                if (s == nullptr) break;
                const char * nm = ggml_get_name(s);
                if (nm && std::strstr(nm, "weight") != nullptr) {
                    had_weight_looking_src = true;
                    break;
                }
            }
            if (had_weight_looking_src) {
                if (g_debug.ops_no_paged_with_weight_src < 16) {
                    std::string srcs;
                    for (int i = 0; i < GGML_MAX_SRC; ++i) {
                        if (t->src[i] == nullptr) break;
                        if (i > 0) srcs += ", ";
                        char buf[128];
                        std::snprintf(buf, sizeof(buf), "%s@%p(buf=%p)",
                                      ggml_get_name(t->src[i]), t->src[i]->data,
                                      (void*)t->src[i]->buffer);
                        srcs += buf;
                    }
                    LLAMA_LOG_WARN("[wp::eval_cb][MISS] op=%s name=\"%s\" srcs=[%s]\n",
                                   ggml_op_name(t->op), ggml_get_name(t), srcs.c_str());
                }
                ++g_debug.ops_no_paged_with_weight_src;
            }
            if ((g_debug.ops_seen % 500) == 0) {
                LLAMA_LOG_WARN("[wp::eval_cb][SUM] ops_seen=%d ops_with_pages=%d patches=%d miss_w=%d fails=%d\n",
                               g_debug.ops_seen, g_debug.ops_with_pages,
                               g_debug.patches_total, g_debug.ops_no_paged_with_weight_src,
                               g_debug.ensures_failed);
            }
        }
        return eval_cb_op_return();
    }
    ++g_debug.ops_with_pages;
    if (wp_profile) {
        ++s_prof_ops_pages;
        s_prof_ensures += (std::uint64_t) n_page_indices;
    }

    // MAD-232: posix_fadvise(WILLNEED) for the next K layers' paged tensors.
    // Warms NVMe→page-cache while THIS layer's compute runs, so by the time
    // the eval-cb reaches layer N+1's ensure() the bytes are already in
    // page cache (memcpy at ~10 GB/s vs cold pread at ~500 MB/s QD=1).
    //
    // Idempotent: the kernel deduplicates overlapping advise hints, and our
    // sentinel `s_last_advised_block` skips re-issuing for the same boundary.
    //
    // Wrap detection: when block_idx drops below `s_last_advised_block` we
    // assume a new forward pass began (the scheduler revisits block 0). Reset
    // the sentinel so we re-advise from the current block. This handles both
    // decode steps and any future op-reordering the scheduler does.
    //
    // RAM cost: each advised range is `size` bytes of page-cache pressure.
    // Tune via WP_FADVISE_LOOKAHEAD (default 2, 0 disables).
    {
        static int s_advise_k          = -2;  // -2 = unread env
        static int s_last_advised_block = -1;
        if (s_advise_k == -2) {
            const char * env = std::getenv("WP_FADVISE_LOOKAHEAD");
            s_advise_k = env ? std::atoi(env) : 2;
            if (s_advise_k < 0) s_advise_k = 0;
            LLAMA_LOG_INFO("[wp::eval_cb] WP_FADVISE_LOOKAHEAD=%d (0=disabled)\n", s_advise_k);
        }
        if (s_advise_k > 0) {
            int min_block = std::numeric_limits<int>::max();
            for (int j = 0; j < n_page_indices; ++j) {
                const int b =
                    page_pagers[j]->page_meta(page_indices[j]).block_idx;
                if (b >= 0 && b < min_block) min_block = b;
            }
            if (min_block != std::numeric_limits<int>::max()) {
                if (min_block < s_last_advised_block) {
                    // New forward pass — sentinel wraps. Re-advise from current.
                    s_last_advised_block = -1;
                }
                if (min_block > s_last_advised_block) {
                    pagers->pager_for_block(min_block)->advise_layer_lookahead(
                        min_block, s_advise_k);
                    s_last_advised_block = min_block;
                }
            }
        }
    }

    // Step 2: page each one in (waiting on prefetch if in flight, sync
    // fallback otherwise) and patch the matching src tensors.
    int  patches_this_op = 0;
    int  views_this_op   = 0;

    const std::uint64_t ens_t0 = wp_profile ? wp_now_ns() : 0;
    for (int j = 0; j < n_page_indices; ++j) {
        WeightPager * owner = page_pagers[j];
        const int    page_idx = page_indices[j];
        void       * vram     = owner->ensure(page_idx);
        if (vram == nullptr) {
            ++g_debug.ensures_failed;
            // ensure() logs the failure; we can't make progress on this op.
            // Returning false from the callback would abort scheduling; we
            // continue and let the kernel fail with whatever pointer is in
            // src->data. This matches the previous pager's behaviour and
            // keeps debugging signal local to the failing op.
            continue;
        }
        vram = capture_ptr_for_page(owner, page_idx, vram);
        // MAD-231: pin the slot so a subsequent prefetch alloc_slot in
        // tick() (or in a later op's pre-cb) cannot evict it while the
        // GPU is still reading from it. Unpinned at the top of the NEXT
        // eval_cb invocation.
        owner->pin_page(page_idx);
        (paged_batch ? s_range_pins : s_pinned_pages_prev_op).push_back(page_idx);
        if (paged_batch) { s_range_pinned_bytes += owner->page_meta(page_idx).size; }
        if (s_prev_op_pager != nullptr && s_prev_op_pager != owner) {
            GGML_ABORT("wp::eval_cb op spans multiple paging devices");
        }
        s_prev_op_pager = owner;

        const std::string & page_name = owner->page_meta(page_idx).tensor_name;
        ggml_backend_buffer_t pool_buf = owner->pool_buf(page_idx);

        // Patch every src whose direct name OR view_src's name matches
        // this page.
        for (int i = 0; i < GGML_MAX_SRC; ++i) {
            struct ggml_tensor * src = t->src[i];
            if (src == nullptr) break;

            if (std::strcmp(ggml_get_name(src), page_name.c_str()) == 0) {
                src->data   = vram;
                src->buffer = pool_buf;
                ++patches_this_op;
                continue;
            }
            if (src->view_src != nullptr &&
                std::strcmp(ggml_get_name(src->view_src), page_name.c_str()) == 0) {
                // Sentinel overwrite (B-P1): gallocr left
                // src->data = (char*)1 + src->view_offs.
                src->data   = (char *) vram + src->view_offs;
                src->buffer = pool_buf;
                ++patches_this_op;
                ++views_this_op;
            }
        }
// Compile-time: async event handoff is declared only for CUDA-family builds.
#if defined(GGML_USE_HIP) || defined(GGML_USE_CUDA)
        enqueue_async_wait_for_page(owner, page_idx, s_async_events_prev_op);
#endif
    }
    if (wp_profile) {
        s_prof_ensure_ns += wp_now_ns() - ens_t0;
    }

    g_debug.patches_total += patches_this_op;
    g_debug.views_patched += views_this_op;
    if (eval_debug && g_debug.ops_with_pages <= DebugState::kVerboseLimit) {
        LLAMA_LOG_WARN("[wp::eval_cb][%d]: op=%s op_name=\"%s\" n_pages=%d patches=%d views=%d (cum: patches=%d views=%d fails=%d miss_w=%d)\n",
                        g_debug.ops_with_pages, ggml_op_name(t->op),
                        ggml_get_name(t),
                        n_page_indices, patches_this_op, views_this_op,
                        g_debug.patches_total, g_debug.views_patched, g_debug.ensures_failed,
                        g_debug.ops_no_paged_with_weight_src);
    } else if (eval_debug && g_debug.ops_with_pages == DebugState::kVerboseLimit + 1) {
        LLAMA_LOG_WARN("[wp::eval_cb] suppressing further per-op logs after first %d paged ops\n",
                       DebugState::kVerboseLimit);
    }

    WeightPager * op_pager = page_pagers[0];
    // Every pager gets ITS OWN pin list (empty if it contributed none), so a
    // pager that pinned pages for this op is never skipped and none is handed
    // another pager's local indices.
    for (wp::WeightPagerSet::Entry & entry : pagers->entries()) {
        if (entry.pager->hip_graphs_enabled()) {
            entry.pager->update_graph_pins(
                (const void *) t, wp_graph_pins_for(graph_pins_by_pager, entry.pager.get()));
        }
    }

    // Step 3: drive the prefetch pipeline forward.
    {
        static int s_dense_prefetch_n = -1;
        if (s_dense_prefetch_n < 0) {
            const char * env = std::getenv("WP_DENSE_PREFETCH_N");
            s_dense_prefetch_n = env ? std::atoi(env) : 0;
            if (s_dense_prefetch_n < 0) s_dense_prefetch_n = 0;
        }
        if (pagers->size() == 1 && s_dense_prefetch_n > 0 &&
            op_pager->async_prefetch_enabled()) {
            std::vector<int> future_pages;
            future_pages.reserve((size_t) s_dense_prefetch_n);
            for (int page_idx = highest_page + 1;
                 page_idx < op_pager->n_pages() && (int) future_pages.size() < s_dense_prefetch_n;
                 ++page_idx) {
                const auto & meta = op_pager->page_meta(page_idx);
                if (meta.is_pinned || meta.is_consolidated || meta.is_expert || meta.is_sub_expert) {
                    continue;
                }
                future_pages.push_back(page_idx);
            }
            if (!future_pages.empty()) {
                const bool batch_ok = op_pager->prefetch_pages_batch(
                    future_pages, /*count_dense_prefetch=*/true);
                if (!batch_ok) {
                    for (int fp : future_pages) {
                        op_pager->prefetch_page(fp, /*count_dense_prefetch=*/true);
                    }
                }
            }
        }
    }
    // Tick ALL pagers: the idle device is the one with spare capacity to
    // prefetch, and it is never the owner of the current op.
    pagers->tick_all();

    return eval_cb_op_return();
}

}  // namespace wp
