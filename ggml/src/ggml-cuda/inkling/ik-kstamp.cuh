// ik-kstamp.cuh -- IKF_KST=1 diagnostics: unprofiled per-kernel start / end times on one device, in launch order.
// One ring per device (allocated by the engine, pointer set per translation unit with the setter). A kernel declares
// `IKF_KST_GUARD(id);` at its top: block 0 thread 0 stamps the start into the current slot, and when the guard goes out of
// scope (any return path) thread 0 of every block counts its arrival; the last block stamps the end and advances the
// slot. Kernels of one stream never overlap, so slot = launch order. Null ring (the default): one load and a branch.
#pragma once

#include <hip/hip_runtime.h>

#define IKF_KST_N 16384

struct ikf_kst_ring {
    unsigned cnt;   // completed kernels (slot of the running one = cnt % IKF_KST_N)
    unsigned arr;   // blocks of the running kernel that have finished
    unsigned pad[2];
    unsigned long long t[IKF_KST_N][2];   // start, end (wall_clock64, 100 MHz)
    unsigned id[IKF_KST_N];
};

// kernel ids
enum {
    IKF_KST_POST_MIX_SA = 1, IKF_KST_POST_MIX_SB, IKF_KST_POST_MIX, IKF_KST_CTRL_BLEND_PF, IKF_KST_ROUTER2, IKF_KST_ATTN_PREP_FQ,
    IKF_KST_RW_PREP, IKF_KST_RW_MOE2, IKF_KST_GEMV_WMMA, IKF_KST_GEMV_MLP, IKF_KST_GEMV_MULTI, IKF_KST_ATTN_SEG_NKV,
    IKF_KST_ATTN_COMBINE, IKF_KST_XCHG0, IKF_KST_XCHG1, IKF_KST_RW_COMBINE, IKF_KST_N_IDS
};

// Compiled in only with -DIKF_KST_BUILD (diagnostics): without it the guard is empty and the setters fail (the engine then
// reports IKF_KST unavailable), so production kernels carry no stamp code.
#ifdef IKF_KST_BUILD
static __device__ ikf_kst_ring * g_ikf_kst = nullptr;

struct ikf_kst_guard {
    ikf_kst_ring * r;
    __device__ __forceinline__ explicit ikf_kst_guard(unsigned id) : r(g_ikf_kst) {
        if (r && threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0 && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0) {
            const unsigned c = __hip_atomic_load(&r->cnt, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) % IKF_KST_N;
            r->t[c][0] = wall_clock64();
            r->id[c] = id;
        }
    }
    __device__ __forceinline__ ~ikf_kst_guard() {
        if (!r || threadIdx.x != 0 || threadIdx.y != 0 || threadIdx.z != 0) return;
        const unsigned nb = gridDim.x * gridDim.y * gridDim.z;
        if (atomicAdd(&r->arr, 1u) == nb - 1u) {
            const unsigned c = __hip_atomic_load(&r->cnt, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) % IKF_KST_N;
            r->t[c][1] = wall_clock64();
            __hip_atomic_store(&r->arr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __threadfence();
            atomicAdd(&r->cnt, 1u);
        }
    }
};
#define IKF_KST_GUARD(id) const ikf_kst_guard ikf_kst_g_(id)

// per translation unit: extern "C" int <name>(void * ring) sets this unit's ring pointer on the current device
#define IKF_KST_SETTER(name)                                                                               \
    extern "C" int name(void * ring) {                                                                     \
        ikf_kst_ring * p = (ikf_kst_ring *) ring;                                                          \
        return hipMemcpyToSymbol(HIP_SYMBOL(g_ikf_kst), &p, sizeof(p)) == hipSuccess ? 0 : -1;             \
    }
#else
#define IKF_KST_GUARD(id) ((void) 0)
#define IKF_KST_SETTER(name) \
    extern "C" int name(void * ring) { (void) ring; return -1; }
#endif
