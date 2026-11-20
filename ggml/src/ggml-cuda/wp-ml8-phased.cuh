// wp-ml8-phased.cuh -- WP_LOCAL_PHASED: GGML_OP_ML8_MOE_FFN with the page-in wait moved INTO the op.
// Included once, from ggml-cuda.cu, under GGML_USE_HIP && GGML_HIP_ML8_MOE (definitions, not a shared header).
//
// The spine's local expert provider (tools/wp-expert-worker/wp-local-provider.cpp) normally makes the compute stream
// wait for all of a prepare's page-in copies BEFORE the local GGML_OP_ML8_MOE_FFN node, so the experts that were
// already resident wait for the misses too. With WP_LOCAL_PHASED=1 the graph tags the node with op_params[14] =
// phase_key(layer, slot); the provider binds that key ONCE to host-coherent words (want, have, late list). Per prepare
// it writes the late experts and want = ++gen, and the pool's copy stream writes have = want (hipStreamWriteValue64)
// after the page-ins. This op:
//   route + rotate x (as the stock op) -> split the route's tile list into early / late tiles (late list read on device)
//   -> gate_up, rot h, down on the EARLY tiles -> device spin until have >= want
//   -> gate_up, rot h, down on the LATE tiles  -> one combine over all slots.
// Everything it reads per execution is read on the device: the op is graph-capturable (no host per-execution state),
// so tagging a node does not take its split out of HIP graphs.
// late[0]: n >= 0 late experts in late[1..n]; -1 = all late; -2 = no wait (the prepare kept its waits elsewhere).
// Numerics: each GEMM output row depends only on its own (expert, row-tile) entry (the MT=1 tile-list kernels read
// tile_e/tile_lt[blockIdx.x] and nothing else of the list), rot h is row-local, and the combine is the stock one over
// the same y/inv. The output is bit-identical to the stock op; only the launch order changes.
// Phased compute covers the decode band the stock op runs as bf16 + small fused route + decode diet. Anything else
// (fp8, prefill, fused-decode sink, ML8_MOE_DECODE_V3, GGML_ML8_MOE_FUSE_LAUNCH=0, ML8_MOE_DECODE_DIET=0) spins first
// and then runs the stock op unchanged.
#pragma once

#include "ml8-moe/ml8-moe-gemm.cuh"
#include "ml8-moe/ml8-moe-quant.cuh"
#include "ml8-moe/ml8-moe-route.cuh"
#include "../ml8-moe-rule.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace wp_phase {

constexpr int kMaxLate = 64;

struct binding {
    const uint64_t * want = nullptr;
    const uint64_t * have = nullptr;
    const int32_t *  late = nullptr;
    const int64_t *  tables = nullptr;       // WP_LOCAL_PHASED_ASYNC: host-coherent [3][n_expert] offset tables
    const int32_t *  tabs_valid = nullptr;   // 1: this execution's tables are in `tables`, 0: in the device tensors
    int32_t          n_expert = 0;
    // WP_LOCAL_PHASED_RESIDENT: pinned-in-place experts of the layer (device mask) and the ring's static tables
    const int32_t *  pinned = nullptr;
    const int64_t *  rt_g = nullptr;
    const int64_t *  rt_u = nullptr;
    const int64_t *  rt_d = nullptr;
    // in-op decode gate (op_params[15] == 1): same words and rule as GGML_OP_WP_FLAG_GATE
    const uint64_t * g_flag = nullptr;
    const uint64_t * g_gen_done = nullptr;
    uint64_t *       g_fail = nullptr;
    int32_t          g_timeout_ms = 0;
    // WP_LOCAL_PHASED_STAGES: copy-progress word (pool copy stream) and per-execution stage data (host-coherent):
    // s_expect[s] (s < n_stages - 1): progress value after which stage s's experts have landed (0 = nothing to wait);
    // s_stage_of[j]: stage of late[1 + j]. The last stage waits on have >= want as before.
    const uint64_t * prog       = nullptr;
    const uint64_t * s_expect   = nullptr;
    const int32_t *  s_stage_of = nullptr;
    int32_t          n_stages   = 0;
};

constexpr int kMaxStages = 4;

// WP_LOCAL_PHASED_STAGES: partition the tile list into early (A) and n_stages late lists (list s at out + s * stride).
// A tile is late when its expert is in the late list; its stage is s_stage_of[j] of that entry (clamped). late[0] == -1:
// every tile is late, last stage. late[0] == -2: no wait, every tile early.
__global__ void split_stages_kernel(const int32_t * __restrict__ tile_e, const int32_t * __restrict__ tile_lt,
                                    const int32_t * __restrict__ n_tiles, const int32_t * late, const int32_t * stage_of,
                                    int32_t * a_e, int32_t * a_lt, int32_t * a_n, int32_t * out, const int ub,
                                    const int n_stages) {
    __shared__ int32_t s_late[kMaxLate];
    __shared__ int32_t s_stage[kMaxLate];
    __shared__ int     s_n;
    if (threadIdx.x == 0) {
        s_n = __hip_atomic_load(late, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __syncthreads();
    const int nl = s_n;
    if ((int) threadIdx.x < nl && (int) threadIdx.x < kMaxLate) {
        s_late[threadIdx.x]  = __hip_atomic_load(late + 1 + threadIdx.x, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        s_stage[threadIdx.x] = __hip_atomic_load(stage_of + threadIdx.x, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __syncthreads();
    if (threadIdx.x != 0) {
        return;
    }
    const int stride = 2 * ub + 1;
    int nb[kMaxStages] = { 0, 0, 0, 0 };
    const int n = *n_tiles;
    int na = 0;
    for (int i = 0; i < n; ++i) {
        const int32_t e = tile_e[i];
        int st = nl == -1 ? n_stages - 1 : -1;
        for (int j = 0; j < nl && st < 0; ++j) {
            if (s_late[j] == e) {
                st = s_stage[j];
                st = st < 0 ? 0 : (st >= n_stages ? n_stages - 1 : st);
            }
        }
        if (st < 0) {
            a_e[na] = e; a_lt[na] = tile_lt[i]; ++na;
        } else {
            int32_t * o = out + st * stride;
            o[nb[st]] = e; o[ub + nb[st]] = tile_lt[i]; ++nb[st];
        }
    }
    *a_n = na;
    for (int s2 = 0; s2 < n_stages; ++s2) {
        out[s2 * stride + 2 * ub] = nb[s2];
    }
}

// WP_LOCAL_PHASED_STAGES: spin until *prog >= expect[s] (no wait when late[0] == -2 or expect[s] == 0).
__global__ void stage_wait_kernel(const uint64_t * prog, const uint64_t * expect, const int s, const int32_t * late,
                                  const long long timeout_ticks, unsigned long long * counters) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    if (__hip_atomic_load(late, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) == -2) {
        return;
    }
    const uint64_t want = __hip_atomic_load(expect + s, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    if (want == 0) {
        return;
    }
    const long long t0 = wall_clock64();
    uint32_t spins = 0;
    while (__hip_atomic_load(prog, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < want) {
        if (wall_clock64() - t0 > timeout_ticks) {
            if (counters != nullptr) {
                atomicAdd_system(&counters[1], 1ull);
            }
            break;
        }
#if defined(__HIP_DEVICE_COMPILE__)
        if (spins < 16) {
            __builtin_amdgcn_s_sleep(1);
        } else if (spins < 64) {
            __builtin_amdgcn_s_sleep(8);
        } else {
            __builtin_amdgcn_s_sleep(127);
        }
#endif
        ++spins;
    }
}

// Partition the tile list by a device expert mask (mask[e] != 0 -> A). Order-preserving, one thread.
__global__ void split_mask_kernel(const int32_t * __restrict__ tile_e, const int32_t * __restrict__ tile_lt,
                                  const int32_t * __restrict__ n_tiles, const int32_t * __restrict__ mask,
                                  int32_t * a_e, int32_t * a_lt, int32_t * a_n,
                                  int32_t * b_e, int32_t * b_lt, int32_t * b_n) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    const int n = *n_tiles;
    int na = 0;
    int nb = 0;
    for (int i = 0; i < n; ++i) {
        const int32_t e = tile_e[i];
        if (mask[e] != 0) {
            a_e[na] = e; a_lt[na] = tile_lt[i]; ++na;
        } else {
            b_e[nb] = e; b_lt[nb] = tile_lt[i]; ++nb;
        }
    }
    *a_n = na;
    *b_n = nb;
}

// In-op decode gate: expect = *gen_done + 1, spin until *flag >= expect (system scope, s_sleep backoff); on timeout latch
// fail with the GGML_OP_WP_FLAG_GATE encoding (expect << 32 | observed | bit 63) and proceed.
__global__ void gate_kernel(const uint64_t * flag, const uint64_t * gen_done, uint64_t * fail, const long long timeout_ticks) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    const uint64_t expect = __hip_atomic_load(gen_done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) + 1;
    const long long t0 = wall_clock64();
    uint32_t spins = 0;
    while (__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < expect) {
        if (wall_clock64() - t0 > timeout_ticks) {
            if (fail != nullptr) {
                const uint64_t seen = __hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                __hip_atomic_store(fail, (expect << 32) | (seen & 0xffffffffull) | (1ull << 63), __ATOMIC_RELEASE,
                                   __HIP_MEMORY_SCOPE_SYSTEM);
            }
            break;
        }
#if defined(__HIP_DEVICE_COMPILE__)
        if (spins < 16) {
            __builtin_amdgcn_s_sleep(1);
        } else if (spins < 64) {
            __builtin_amdgcn_s_sleep(8);
        } else {
            __builtin_amdgcn_s_sleep(127);
        }
#endif
        ++spins;
    }
}

// Offset tables of this execution into scratch: from the host-coherent tables (async publish prepare) or from the
// node's device tables (any other prepare). Read after the gate, so either source is complete.
__global__ void tables_kernel(const int64_t * host, const int32_t * tabs_valid, const int64_t * dg, const int64_t * du,
                              const int64_t * dd, int64_t * out, int n) {
    const bool from_host = __hip_atomic_load(tabs_valid, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < 3 * n; i += gridDim.x * blockDim.x) {
        int64_t v;
        if (from_host) {
            v = (int64_t) __hip_atomic_load((const uint64_t *) host + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        } else {
            const int r = i / n;
            const int e = i - r * n;
            v = r == 0 ? dg[e] : r == 1 ? du[e] : dd[e];
        }
        out[i] = v;
    }
}

struct registry {
    std::mutex                           mu;
    std::unordered_map<int32_t, binding> map;
};
static registry & reg() { static registry * r = new registry; return *r; }   // leaked: safe from any static dtor

// Host-mapped counters: [0] late-wait timeouts. Allocated on first use (outside capture: the bind call does it).
static unsigned long long * g_dev_counters = nullptr;

struct stats {
    std::atomic<uint64_t> phased{ 0 }, stock_after_wait{ 0 }, unbound{ 0 }, forked{ 0 }, resident{ 0 }, staged{ 0 };
    ~stats() {
        if (phased.load() + stock_after_wait.load() + unbound.load() == 0) {
            return;
        }
        std::fprintf(stderr, "WP_LOCAL_PHASED: launches phased=%llu resident=%llu forked=%llu staged=%llu "
                     "stock_after_wait=%llu unbound=%llu late_wait_timeouts=%llu stage_wait_timeouts=%llu\n",
                     (unsigned long long) phased.load(), (unsigned long long) resident.load(),
                     (unsigned long long) forked.load(), (unsigned long long) staged.load(),
                     (unsigned long long) stock_after_wait.load(), (unsigned long long) unbound.load(),
                     (unsigned long long) (g_dev_counters != nullptr ? g_dev_counters[0] : 0ull),
                     (unsigned long long) (g_dev_counters != nullptr ? g_dev_counters[1] : 0ull));
    }
};
static stats & st() { static stats s; return s; }

// Order-preserving partition of the route's tile list (n_tiles <= ceil(S/16) + min(n_as, S)). The late list lives in
// host-coherent memory: loaded once in parallel (system scope) into LDS, then thread 0 partitions.
__global__ void split_tiles_kernel(const int32_t * __restrict__ tile_e, const int32_t * __restrict__ tile_lt,
                                   const int32_t * __restrict__ n_tiles, const int32_t * late,
                                   int32_t * a_e, int32_t * a_lt, int32_t * a_n,
                                   int32_t * b_e, int32_t * b_lt, int32_t * b_n, const int force_all_late) {
    __shared__ int32_t s_late[kMaxLate];
    __shared__ int     s_n;
    if (threadIdx.x == 0) {
        s_n = __hip_atomic_load(late, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __syncthreads();
    const int nl = s_n;
    if ((int) threadIdx.x < nl && (int) threadIdx.x < kMaxLate) {
        s_late[threadIdx.x] = __hip_atomic_load(late + 1 + threadIdx.x, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __syncthreads();
    if (threadIdx.x != 0) {
        return;
    }
    const bool all_late = force_all_late != 0 || nl == -1;
    const int  n = *n_tiles;
    int na = 0;
    int nb = 0;
    for (int i = 0; i < n; ++i) {
        const int32_t e = tile_e[i];
        bool is_late = all_late;
        for (int j = 0; j < nl && !is_late; ++j) {
            is_late = s_late[j] == e;
        }
        if (is_late) {
            b_e[nb] = e; b_lt[nb] = tile_lt[i]; ++nb;
        } else {
            a_e[na] = e; a_lt[na] = tile_lt[i]; ++na;
        }
    }
    *a_n = na;
    *b_n = nb;
}

// Late wait: unless late[0] == -2, spin until *have >= *want (both host-coherent; `have` is written by the copy stream
// after this execution's page-ins). Timeout: count it and proceed (same convention as the decode gates).
__global__ void late_wait_kernel(const uint64_t * want, const uint64_t * have, const int32_t * late,
                                 const long long timeout_ticks, unsigned long long * counters) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    if (__hip_atomic_load(late, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) == -2) {
        return;
    }
    const uint64_t expect = __hip_atomic_load(want, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    const long long t0 = wall_clock64();
    uint32_t spins = 0;
    while (__hip_atomic_load(have, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < expect) {
        if (wall_clock64() - t0 > timeout_ticks) {
            if (counters != nullptr) {
                atomicAdd_system(&counters[0], 1ull);
            }
            break;
        }
#if defined(__HIP_DEVICE_COMPILE__)
        if (spins < 16) {
            __builtin_amdgcn_s_sleep(1);
        } else if (spins < 64) {
            __builtin_amdgcn_s_sleep(8);
        } else {
            __builtin_amdgcn_s_sleep(127);
        }
#endif
        ++spins;
    }
}

static long long ticks_per_ms(int device) {
    static long long cache[16] = {};
    if (device >= 0 && device < 16 && cache[device] != 0) {
        return cache[device];
    }
    int khz = 0;
    if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device) != hipSuccess || khz <= 0) {
        (void) hipGetLastError();
        khz = 100000;
    }
    if (device >= 0 && device < 16) {
        cache[device] = khz;
    }
    return khz;
}

// WP_LOCAL_PHASED_VERIFY (debug, default 0): 1 = after the phased op, recompute the node with the stock op (after the
// late wait) into scratch and count differing outputs; 2 = same, with the late wait BEFORE the early pass;
// 3 = like 2 and every tile treated as late.
static int verify_mode() {
    static const int v = [] {
        const char * e = std::getenv("WP_LOCAL_PHASED_VERIFY");
        return e != nullptr ? std::atoi(e) : 0;
    }();
    return v;
}
// WP_LOCAL_PHASED_STOCK=1 (debug): tagged nodes run the stock op after the late wait (no split). Isolates the effect
// of the phased compute from everything else the knob changes (provider deferral, tagging).
static bool stock_only() {
    static const bool v = [] {
        const char * e = std::getenv("WP_LOCAL_PHASED_STOCK");
        return e != nullptr && e[0] == '1';
    }();
    return v;
}
struct verify_counters {
    unsigned long long * host = nullptr;   // [0] differing elements total, [1] differing blocks (host-mapped)
    std::atomic<uint64_t> ops{ 0 };
    ~verify_counters() {
        if (host != nullptr) {
            std::fprintf(stderr, "WP_LOCAL_PHASED_VERIFY mode=%d: launches_checked=%llu blocks_differing=%llu "
                         "elems_differing=%llu\n", verify_mode(), (unsigned long long) ops.load(), host[1], host[0]);
        }
    }
};
static verify_counters & vc() { static verify_counters v; return v; }

__global__ void verify_cmp_kernel(const uint16_t * __restrict__ a, const uint16_t * __restrict__ b, int64_t n,
                                  unsigned long long * cnt) {
    __shared__ int any;
    if (threadIdx.x == 0) any = 0;
    __syncthreads();
    unsigned long long local = 0;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        local += a[i] != b[i] ? 1 : 0;
    }
    if (local) {
        atomicAdd_system(&cnt[0], local);
        any = 1;
    }
    __syncthreads();
    if (threadIdx.x == 0 && any) {
        atomicAdd_system(&cnt[1], 1ull);
    }
}

static bool env_is(const char * name, const char * v) {
    const char * e = std::getenv(name);
    return e != nullptr && std::strcmp(e, v) == 0;
}
static bool env_set_nonzero(const char * name) {
    const char * e = std::getenv(name);
    return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
}

} // namespace wp_phase

// Static binding of a phase key (provider constructor). The pointers stay valid for the provider's lifetime.
extern "C" GGML_BACKEND_API void ggml_backend_cuda_wp_phase_bind(int32_t key, const uint64_t * want, const uint64_t * have,
                                                                  const int32_t * late, const int64_t * tables,
                                                                  const int32_t * tabs_valid, int32_t n_expert) {
    std::lock_guard<std::mutex> lock(wp_phase::reg().mu);
    if (wp_phase::g_dev_counters == nullptr) {
        void * p = nullptr;
        if (hipHostMalloc(&p, 64, hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess) {
            std::memset(p, 0, 64);
            wp_phase::g_dev_counters = (unsigned long long *) p;
        } else {
            (void) hipGetLastError();
        }
    }
    if (wp_phase::verify_mode() != 0 && wp_phase::vc().host == nullptr) {
        void * p = nullptr;
        if (hipHostMalloc(&p, 2 * sizeof(unsigned long long), hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess) {
            std::memset(p, 0, 2 * sizeof(unsigned long long));
            wp_phase::vc().host = (unsigned long long *) p;
        }
    }
    wp_phase::binding & b = wp_phase::reg().map[key];
    b.want = want; b.have = have; b.late = late; b.tables = tables; b.tabs_valid = tabs_valid; b.n_expert = n_expert;
}

extern "C" GGML_BACKEND_API void ggml_backend_cuda_wp_phase_bind_resident(int32_t key, const int32_t * pinned_mask,
                                                                           const int64_t * off_gate, const int64_t * off_up,
                                                                           const int64_t * off_down) {
    std::lock_guard<std::mutex> lock(wp_phase::reg().mu);
    wp_phase::binding & b = wp_phase::reg().map[key];
    b.pinned = pinned_mask; b.rt_g = off_gate; b.rt_u = off_up; b.rt_d = off_down;
}

// WP_LOCAL_PHASED_STAGES: copy-progress word and per-key stage data (host-coherent, provider lifetime).
extern "C" GGML_BACKEND_API void ggml_backend_cuda_wp_phase_bind_stages(int32_t key, const uint64_t * prog,
                                                                         const uint64_t * expect,
                                                                         const int32_t * stage_of, int32_t n_stages) {
    std::lock_guard<std::mutex> lock(wp_phase::reg().mu);
    wp_phase::binding & b = wp_phase::reg().map[key];
    b.prog = prog; b.s_expect = expect; b.s_stage_of = stage_of; b.n_stages = n_stages;
}

extern "C" GGML_BACKEND_API void ggml_backend_cuda_wp_phase_bind_gate(int32_t key, const uint64_t * flag,
                                                                       const uint64_t * gen_done, uint64_t * fail,
                                                                       int32_t timeout_ms) {
    std::lock_guard<std::mutex> lock(wp_phase::reg().mu);
    wp_phase::binding & b = wp_phase::reg().map[key];
    b.g_flag = flag; b.g_gen_done = gen_done; b.g_fail = fail; b.g_timeout_ms = timeout_ms;
}

// ---- WP_LOCAL_PHASED_FORK: the late pass + combine of a phased node run on a per-lane side stream ----
// The node's output is then pending on that stream; the main stream joins (event wait) right before the first node that
// reads it, or at the end of the graph / capture chunk. Graph thread only.
namespace wp_phase {
static std::unordered_map<const ggml_tensor *, cudaEvent_t> & pending() {
    static std::unordered_map<const ggml_tensor *, cudaEvent_t> m;
    return m;
}
static cudaEvent_t fork_event(int device, int lane, int which) {
    static cudaEvent_t ev[GGML_CUDA_MAX_DEVICES][4][2] = {};
    cudaEvent_t & e = ev[device][lane][which];
    if (e == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
    return e;
}
static bool fork_knob() {
    static const bool v = [] {
        const char * e = std::getenv("WP_LOCAL_PHASED_FORK");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return v;
}
} // namespace wp_phase

// Join the side stream of every pending tensor read by nodes [i, i + 4] (a fused chain may start a little earlier).
static void ggml_cuda_wp_phase_join_for(ggml_backend_cuda_context * ctx, const ggml_cgraph * g, int i) {
    auto & m = wp_phase::pending();
    if (m.empty()) {
        return;
    }
    for (int k = i; k < g->n_nodes && k <= i + 4 && !m.empty(); ++k) {
        const ggml_tensor * n = g->nodes[k];
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * src = n->src[j];
            if (src == nullptr) {
                continue;
            }
            auto it = m.find(src);
            if (it == m.end() && src->view_src != nullptr) {
                it = m.find(src->view_src);
            }
            if (it != m.end()) {
                CUDA_CHECK(cudaStreamWaitEvent(ctx->stream(), it->second, 0));
                m.erase(it);
            }
        }
    }
}
static void ggml_cuda_wp_phase_join_all(ggml_backend_cuda_context * ctx) {
    auto & m = wp_phase::pending();
    for (auto & kv : m) {
        CUDA_CHECK(cudaStreamWaitEvent(ctx->stream(), kv.second, 0));
    }
    m.clear();
}

// WP_LOCAL_PHASED_VERIFY: recompute dst with the stock op (stream-ordered after everything above) and count differences.
static void wp_phase_verify(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();
    if (wp_phase::vc().host == nullptr) {
        void * p = nullptr;
        CUDA_CHECK(hipHostMalloc(&p, 2 * sizeof(unsigned long long), hipHostMallocMapped | hipHostMallocCoherent));
        std::memset(p, 0, 2 * sizeof(unsigned long long));
        wp_phase::vc().host = (unsigned long long *) p;
    }
    const int64_t n = ggml_nelements(dst);
    ggml_cuda_pool_alloc<uint16_t> ref(ctx.pool(), (size_t) n);
    ggml_tensor d2 = *dst;
    d2.data = ref.get();
    ggml_cuda_ml8_moe_ffn(ctx, &d2);
    wp_phase::verify_cmp_kernel<<<64, 256, 0, stream>>>((const uint16_t *) dst->data, ref.get(), n,
                                                        wp_phase::vc().host);
    CUDA_CHECK(cudaGetLastError());
    wp_phase::vc().ops.fetch_add(1, std::memory_order_relaxed);
}

// Registered (n_embd, n_ff) specializations of the phased ML8 MoE. Each entry is the template instantiation pair the
// phased path has always used. Any shape not listed takes the generic fallback (stock op, ok == false).
template <int E, int F> static void wp_ml8_gate_up_t(const ml8_moe::gemm_args & a, hipStream_t s) { ml8_moe::gate_up<E, F, true>(a, s); }
template <int E, int F> static void wp_ml8_down_t(const ml8_moe::gemm_args & a, hipStream_t s)    { ml8_moe::down<F, E, true>(a, s); }
struct wp_ml8_shape_spec {
    int n_embd;
    int n_ff;
    void (*gate_up)(const ml8_moe::gemm_args &, hipStream_t);
    void (*down)(const ml8_moe::gemm_args &, hipStream_t);
};
static const wp_ml8_shape_spec k_wp_ml8_specs[] = {
    { 2560, 640, wp_ml8_gate_up_t<2560, 640>, wp_ml8_down_t<2560, 640> },
};
static const wp_ml8_shape_spec * wp_ml8_find_spec(int n_embd, int n_ff) {
    for (const wp_ml8_shape_spec & s : k_wp_ml8_specs) {
        if (s.n_embd == n_embd && s.n_ff == n_ff) {
            return &s;
        }
    }
    return nullptr;
}

// Returns true when the node was fully computed here. false: the caller runs the stock op (nothing was enqueued).
static bool ggml_cuda_wp_ml8_phased(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int32_t key = dst->op_params[14];
    if (key == 0) {
        return false;
    }
    const bool internal_gate = dst->op_params[15] == 1;
    wp_phase::binding b;
    bool bound = false;
    {
        std::lock_guard<std::mutex> lock(wp_phase::reg().mu);
        auto it = wp_phase::reg().map.find(key);
        if (it != wp_phase::reg().map.end() && it->second.want != nullptr) {
            b = it->second;
            bound = true;
        }
    }
    if (internal_gate && (!bound || b.g_flag == nullptr)) {
        GGML_ABORT("WP_LOCAL_PHASED_RESIDENT: node %s has no gate binding (key %d)", dst->name, (int) key);
    }
    if (!bound) {
        wp_phase::st().unbound.fetch_add(1, std::memory_order_relaxed);
        return false;   // provider never bound this key: its prepares keep the stock compute-stream waits
    }
    cudaStream_t stream = ctx.stream();
    // WP_LOCAL_PHASED_FORK: provider slot = ctx_base * 8 + group * 2 + chunk; slots 0..3 fork to side stream 4 + slot.
    // Every buffer the late pass touches comes from that side stream's pool, so the main stream never reuses it early.
    const int  fork_lane = ((key - 1) % 64) % 8;
    const int  side_no   = 4 + (fork_lane & 3);
    const bool fork_wanted = wp_phase::fork_knob() && wp_phase::verify_mode() == 0 && ctx.curr_stream_no == 0 &&
                             fork_lane < 4 && !internal_gate;
    ggml_cuda_pool * wpool = &ctx.pool();
    if (fork_wanted) {
        const int saved = ctx.curr_stream_no;
        ctx.curr_stream_no = side_no;
        wpool = &ctx.pool();
        ctx.curr_stream_no = saved;
    }
    // wall-clock query takes the PHYSICAL ordinal (ctx.device may be a virtual GGML_CUDA_DEVICES id); device is current here
    int phys_dev = 0;
    (void) hipGetDevice(&phys_dev);
    const long long ticks_ms = wp_phase::ticks_per_ms(phys_dev);
    auto late_wait = [&]() {
        wp_phase::late_wait_kernel<<<1, 1, 0, stream>>>(b.want, b.have, b.late, 2000ll * ticks_ms, wp_phase::g_dev_counters);
        CUDA_CHECK(cudaGetLastError());
    };
    auto gate_wait = [&]() {
        if (internal_gate) {
            wp_phase::gate_kernel<<<1, 1, 0, stream>>>(b.g_flag, b.g_gen_done, b.g_fail,
                                                       (long long) b.g_timeout_ms * ticks_ms);
            CUDA_CHECK(cudaGetLastError());
        }
    };

    const ggml_tensor * x      = dst->src[0];
    const ggml_tensor * ids    = dst->src[1];
    const ggml_tensor * rw     = dst->src[2];
    const ggml_tensor * arena  = dst->src[3];
    const ggml_tensor * o_g    = dst->src[4];
    const ggml_tensor * o_u    = dst->src[5];
    const ggml_tensor * o_d    = dst->src[6];
    const ggml_tensor * h_a_gu = dst->src[7];
    const ggml_tensor * h_a_dn = dst->src[8];
    const ggml_tensor * mask   = dst->src[9];

    const int32_t * pp     = dst->op_params;
    const int       n_embd = pp[1];
    const int       n_ff   = pp[2];
    const int       n_as   = pp[3];
    const int       top_k  = pp[4];
    const auto      kind_gu = (ml8moe::ml8q_rot_kind) pp[10];
    const auto      kind_dn = (ml8moe::ml8q_rot_kind) pp[11];
    const float     clamp   = ggml_get_op_params_f32(dst, 9);
    const int       T       = (int) dst->ne[1];
    const int       S       = T * top_k;

    // WP_LOCAL_PHASED_ASYNC: this execution's tables come from scratch (host tables or a copy of the device tables).
    // Launched after the gate (prep_tables is called after gate_wait wherever the gate is internal).
    ggml_cuda_pool_alloc<int64_t> tabs_scratch(*wpool);
    ggml_tensor tg, tu, td;
    ggml_tensor dsub;
    ggml_tensor * dst_eff = dst;
    auto prep_tables = [&]() {
        if (b.tables == nullptr || b.n_expert != n_as) {
            return;
        }
        tabs_scratch.alloc((size_t) 3 * n_as);
        wp_phase::tables_kernel<<<(3 * n_as + 255) / 256, 256, 0, stream>>>(
            b.tables, b.tabs_valid, (const int64_t *) o_g->data, (const int64_t *) o_u->data,
            (const int64_t *) o_d->data, tabs_scratch.get(), n_as);
        CUDA_CHECK(cudaGetLastError());
        tg = *o_g; tg.data = tabs_scratch.get();
        tu = *o_u; tu.data = tabs_scratch.get() + n_as;
        td = *o_d; td.data = tabs_scratch.get() + 2 * n_as;
        o_g = &tg;
        o_u = &tu;
        o_d = &td;
        dsub = *dst;
        dsub.src[4] = &tg;
        dsub.src[5] = &tu;
        dsub.src[6] = &td;
        dst_eff = &dsub;
    };

    // Same switches the stock op reads (ml8-moe-op.cu); any mismatch with its decode path -> stock op after the waits.
    static const bool fuse_on = !wp_phase::env_is("GGML_ML8_MOE_FUSE_LAUNCH", "0");
    static const bool diet_on = !wp_phase::env_is("ML8_MOE_DECODE_DIET", "0");
    static const bool v2_on   = wp_phase::env_is("ML8_MOE_DECODE_V2", "1");
    static const bool v3_on   = wp_phase::env_set_nonzero("ML8_MOE_DECODE_V3");
    // Shape must be a registered specialization (k_wp_ml8_specs); otherwise the stock op runs.
    const wp_ml8_shape_spec * spec = wp_ml8_find_spec(n_embd, n_ff);
    const bool ok = !wp_phase::stock_only() && pp[13] == 0 && T >= 1 && spec != nullptr &&
                    S <= ml8_moe::kRouteSmallSlots && ml8_moe_pick_bf16_act(pp[12], S, n_as) && fuse_on && diet_on &&
                    !v3_on && (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_BF16);
    if (!ok) {
        wp_phase::st().stock_after_wait.fetch_add(1, std::memory_order_relaxed);
        gate_wait();
        prep_tables();
        late_wait();
        ggml_cuda_ml8_moe_ffn(ctx, dst_eff);
        if (wp_phase::verify_mode() != 0) {
            wp_phase_verify(ctx, dst_eff);
        }
        return true;
    }
    // Pinned pass before the gate: only with an internal gate and a bound pinned set.
    const bool resident = internal_gate && b.pinned != nullptr && wp_phase::verify_mode() == 0;
    if (!resident) {
        gate_wait();
        prep_tables();
    }

    const float * ha_gu = kind_gu == ml8moe::ML8Q_ROT_KRON ? (const float *) h_a_gu->data : nullptr;
    const float * ha_dn = kind_dn == ml8moe::ML8Q_ROT_KRON ? (const float *) h_a_dn->data : nullptr;
    ggml_cuda_pool & pool = *wpool;

    ggml_cuda_pool_alloc<int32_t>  sorted(pool, (size_t) S);
    ggml_cuda_pool_alloc<int32_t>  off(pool, (size_t) n_as + 1);
    ggml_cuda_pool_alloc<int32_t>  inv(pool, (size_t) S);
    ggml_cuda_pool_alloc<int32_t>  n_invalid(pool, 1);
    ggml_cuda_pool_alloc<uint16_t> y(pool, (size_t) S * n_embd);
    const int ub = (S + ml8_moe::kRouteTileRows - 1) / ml8_moe::kRouteTileRows + std::min(n_as, S);
    const size_t tl = (size_t) (2 * ub + 1);
    ggml_cuda_pool_alloc<int32_t>  tiles(pool, tl);
    ggml_cuda_pool_alloc<int32_t>  tiles_a(pool, tl);
    ggml_cuda_pool_alloc<int32_t>  tiles_b(pool, tl);
    ggml_cuda_pool_alloc<int32_t>  tiles_p(pool, resident ? tl : 1);   // pinned tiles
    ggml_cuda_pool_alloc<int32_t>  tiles_r(pool, resident ? tl : 1);   // the rest
    ggml_cuda_pool_alloc<uint16_t> h(pool, (size_t) S * n_ff);
    ggml_cuda_pool_alloc<uint16_t> xq(pool, (size_t) T * n_embd);
    ggml_cuda_pool_alloc<uint16_t> hq(pool, (size_t) S * n_ff);

    int32_t * tile_e  = tiles.get();
    int32_t * tile_lt = tiles.get() + ub;
    int32_t * n_tiles = tiles.get() + 2 * ub;
    const int32_t * mask_eff = mask ? (const int32_t *) mask->data : nullptr;

    const ml8_moe::route_small_args ra{ (const int32_t *) ids->data, sorted.get(), off.get(), inv.get(),
                                        n_invalid.get(), S, n_as, mask_eff, tile_e, tile_lt, n_tiles };
    if (x->type == GGML_TYPE_F32) {
        CUDA_CHECK(ml8moe::rot_bf16_x_route((const float *) x->data, ha_gu, xq.get(), T, kind_gu, ra, stream));
    } else {
        CUDA_CHECK(ml8moe::rot_bf16_x_route((const uint16_t *) x->data, ha_gu, xq.get(), T, kind_gu, ra, stream));
    }

    auto run_phase = [&](int32_t * pt, const int64_t * tg_, const int64_t * tu_, const int64_t * td_) {
        ml8_moe::gemm_args a{};
        a.sorted  = sorted.get();
        a.off     = off.get();
        a.arena   = (const uint8_t *) arena->data;
        a.off0    = tg_;
        a.off1    = tu_;
        a.n_as    = n_as;
        a.top_k   = top_k;
        a.S       = S;
        a.clamp   = clamp;
        a.tile_e  = pt;
        a.tile_lt = pt + ub;
        a.n_tiles = pt + 2 * ub;
        a.out     = h.get();
        a.deep    = v2_on;   // stock: small && decode_v2_enabled()
        a.aq      = reinterpret_cast<const uint8_t *>(xq.get());
        a.as      = nullptr;
        spec->gate_up(a, stream);
        CUDA_CHECK(cudaGetLastError());
        // Row-local: rows of the other passes are recomputed from the same h (or are not read).
        CUDA_CHECK(ml8moe::rot_bf16_h(h.get(), ha_dn, hq.get(), nullptr, S, kind_dn, stream));
        a.aq    = reinterpret_cast<const uint8_t *>(hq.get());
        a.as    = nullptr;
        a.off0  = td_;
        a.off1  = nullptr;
        a.out   = y.get();
        a.clamp = 0.0f;
        spec->down(a, stream);
        CUDA_CHECK(cudaGetLastError());
    };
    auto cur_tabs = [&](int32_t * pt) {
        run_phase(pt, (const int64_t *) o_g->data, (const int64_t *) o_u->data, (const int64_t *) o_d->data);
    };

    const int vmode = wp_phase::verify_mode();
    // The tile list the early/late split works on: the full list, or (resident) what the pinned pass left.
    int32_t * src_tiles = tiles.get();
    if (resident) {
        wp_phase::split_mask_kernel<<<1, 1, 0, stream>>>(tile_e, tile_lt, n_tiles, b.pinned,
                                                         tiles_p.get(), tiles_p.get() + ub, tiles_p.get() + 2 * ub,
                                                         tiles_r.get(), tiles_r.get() + ub, tiles_r.get() + 2 * ub);
        CUDA_CHECK(cudaGetLastError());
        run_phase(tiles_p.get(), b.rt_g, b.rt_u, b.rt_d);   // pinned experts: no gate, no host
        gate_wait();
        prep_tables();
        src_tiles = tiles_r.get();
        wp_phase::st().resident.fetch_add(1, std::memory_order_relaxed);
    }
    // WP_LOCAL_PHASED_STAGES: late experts in copy order, each stage starts when its experts have landed.
    const bool staged = b.n_stages >= 2 && b.n_stages <= wp_phase::kMaxStages && b.prog != nullptr &&
                        b.s_expect != nullptr && b.s_stage_of != nullptr && !fork_wanted && vmode == 0;
    ggml_cuda_pool_alloc<int32_t> tiles_s(pool, staged ? tl * (size_t) b.n_stages : 1);
    if (staged) {
        wp_phase::split_stages_kernel<<<1, wp_phase::kMaxLate, 0, stream>>>(
            src_tiles, src_tiles + ub, src_tiles + 2 * ub, b.late, b.s_stage_of,
            tiles_a.get(), tiles_a.get() + ub, tiles_a.get() + 2 * ub, tiles_s.get(), ub, b.n_stages);
    } else {
        wp_phase::split_tiles_kernel<<<1, wp_phase::kMaxLate, 0, stream>>>(
            src_tiles, src_tiles + ub, src_tiles + 2 * ub, b.late,
            tiles_a.get(), tiles_a.get() + ub, tiles_a.get() + 2 * ub,
            tiles_b.get(), tiles_b.get() + ub, tiles_b.get() + 2 * ub, vmode == 3 ? 1 : 0);
    }
    CUDA_CHECK(cudaGetLastError());

    if (vmode >= 2) {
        late_wait();            // verify: no early read can race a copy
    }
    cur_tabs(tiles_a.get());    // resident experts: no wait
    const float * rw_ptr = (const float *) rw->data;
    ggml_cuda_pool_alloc<float> rw_copy(pool);
    if (fork_wanted) {
        // The side stream may run after rw's graph buffer has been reused by later main-stream nodes: keep a copy.
        rw_copy.alloc((size_t) T * top_k);
        CUDA_CHECK(cudaMemcpyAsync(rw_copy.get(), rw->data, sizeof(float) * (size_t) T * top_k,
                                   cudaMemcpyDeviceToDevice, stream));
        rw_ptr = rw_copy.get();
        cudaEvent_t e1 = wp_phase::fork_event(ctx.device, fork_lane, 0);
        CUDA_CHECK(cudaEventRecord(e1, stream));
        cudaStream_t side = ctx.stream(ctx.device, side_no);
        CUDA_CHECK(cudaStreamWaitEvent(side, e1, 0));
        stream = side;          // late_wait / run_phase / combine below go to the side stream
    }
    if (staged) {
        for (int s = 0; s + 1 < b.n_stages; ++s) {
            wp_phase::stage_wait_kernel<<<1, 1, 0, stream>>>(b.prog, b.s_expect, s, b.late, 2000ll * ticks_ms,
                                                             wp_phase::g_dev_counters);
            CUDA_CHECK(cudaGetLastError());
            cur_tabs(tiles_s.get() + (size_t) s * tl);
        }
        late_wait();            // the rest of this prepare's copy-stream work (have >= want)
        cur_tabs(tiles_s.get() + (size_t) (b.n_stages - 1) * tl);
        wp_phase::st().staged.fetch_add(1, std::memory_order_relaxed);
    } else {
    if (vmode < 2) {
        late_wait();            // page-ins of this prepare land here
    }
    cur_tabs(tiles_b.get());    // late experts
    }
    CUDA_CHECK(ml8_moe::ml8_moe_combine(y.get(), inv.get(), rw_ptr, nullptr,
                                        (uint16_t *) dst->data, T, top_k, n_embd, stream));
    if (fork_wanted) {
        cudaEvent_t e2 = wp_phase::fork_event(ctx.device, fork_lane, 1);
        CUDA_CHECK(cudaEventRecord(e2, stream));
        wp_phase::pending()[dst] = e2;
        wp_phase::st().forked.fetch_add(1, std::memory_order_relaxed);
    }
    if (vmode != 0) {
        wp_phase_verify(ctx, dst_eff);
    }
    wp_phase::st().phased.fetch_add(1, std::memory_order_relaxed);
    return true;
}
