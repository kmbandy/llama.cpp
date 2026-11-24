// rfp-runner.cuh -- persistent decode runner of the RDNA4 fast-path library.
//
// One launch runs a PROGRAM: an array of phases. Phase p is a virtual grid (gx, gy, gz) of virtual blocks of one op
// (a body, see rfp-body.cuh). The co-resident runner blocks stride over the virtual blocks of the phase; between
// dependent phases they meet at a grid barrier (contention-free flag barrier: ~0.9-1.2 us at 64-128 blocks on gfx1201
// vs ~3.6 us per kernel boundary in a hipGraph; scratch/inkling/ikf-tests/barrier_bench.cpp).
//
// A model provides a DISPATCH functor: `__device__ void operator()(int op, const void * args, const rfp_vb & vb,
// char * lds) const` that switches over its op ids and calls the bodies (shared rfp ops + its own). The runner kernel
// is instantiated per model with that functor:
//
//     template __global__ void rfp_runner_k<MyDispatch>(const rfp_phase * prog, int n_phases, unsigned int nblocks);
//
// Requirements: all `nblocks` blocks must be co-resident (grid <= CUs x occupancy of the instantiated kernel; checked
// on the host by a cooperative launch, rfp_runner_launch_coop), dynamic LDS = the largest body lds struct used (<= RFP_LDS_MAX).
// Barrier generations continue across launches (read from device memory at kernel start), so one captured launch can
// be replayed.

#pragma once

#include "rfp-body.cuh"

#include <hip/hip_runtime.h>
#include <stdint.h>
#include <string.h>

// One phase of a program (device memory, built on the host).
struct rfp_phase {
    int op;              // model dispatch id
    int gx, gy, gz;      // virtual grid
    int barrier_after;   // 1: grid barrier after this phase (the next phase depends on it)
    int pad_;
    const void * args;   // op arguments (device memory)
};

// Generic ops every dispatch should handle (ids below RFP_OP_MODEL0 are reserved for the library)
enum rfp_op_generic {
    RFP_OP_NOP  = 0,
    RFP_OP_COPY = 1,     // rfp_copy_args: dst[i] = src[i], n floats; vb.x strides chunks of 1024 floats
    RFP_OP_MODEL0 = 64,
};

struct rfp_copy_args {
    float * dst;
    const float * src;
    int n;
};

__device__ __forceinline__ void rfp_copy_body(const rfp_copy_args & a, const rfp_vb & vb) {
    for (int i = vb.x * 1024 + threadIdx.x; i < a.n && i < (vb.x + 1) * 1024; i += RFP_NT) a.dst[i] = a.src[i];
}

// ---- flag barrier ---------------------------------------------------------------------------------------------------
// Block b publishes its arrival in its own cache line; block 0 wave 0 gathers all slots lane-parallel and releases
// everybody through one word. Generations are monotonic across launches.
namespace {   // per translation unit: the runner of a model lives in one TU
__device__ unsigned int rfp_g_arrive[1024 * 16];   // 64-byte stride per block
__device__ unsigned int rfp_g_release;
__device__ unsigned int rfp_g_abort;               // set by a timed-out barrier; every block bails out; host resets
}

// A barrier that waits longer than this aborts the whole launch instead of hanging the GPU (wall_clock64: 100 MHz on gfx12).
#ifndef RFP_BARRIER_TIMEOUT_TICKS
#define RFP_BARRIER_TIMEOUT_TICKS 200000000ull   // 2 s
#endif

__device__ __forceinline__ bool rfp_aborted() {
    return __hip_atomic_load(&rfp_g_abort, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0;
}

// returns false if the launch was aborted (timeout here or elsewhere): the caller must return immediately
__device__ __forceinline__ bool rfp_grid_barrier(unsigned int nblocks, unsigned int & gen) {
    __syncthreads();
    const unsigned int want = gen + 1;
    __shared__ int s_ok;
    if (threadIdx.x == 0) {
        s_ok = 1;
        __threadfence();
        __hip_atomic_store(&rfp_g_arrive[blockIdx.x * 16], want, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    const unsigned long long t0 = (unsigned long long) wall_clock64();
    if (blockIdx.x == 0 && threadIdx.x < 32) {
        bool ok = true;
        for (unsigned int b = threadIdx.x; ok && b < nblocks; b += 32) {
            while (__hip_atomic_load(&rfp_g_arrive[b * 16], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != want) {
                if (rfp_aborted() || wall_clock64() - t0 > RFP_BARRIER_TIMEOUT_TICKS) {
                    __hip_atomic_store(&rfp_g_abort, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    ok = false;
                    break;
                }
            }
        }
        if (threadIdx.x == 0 && !rfp_aborted()) {
            __hip_atomic_store(&rfp_g_release, want, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    if (threadIdx.x == 0) {
        while (__hip_atomic_load(&rfp_g_release, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != want) {
            if (rfp_aborted() || wall_clock64() - t0 > RFP_BARRIER_TIMEOUT_TICKS) {
                __hip_atomic_store(&rfp_g_abort, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                s_ok = 0;
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __threadfence();
    gen = want;
    __syncthreads();
    return s_ok != 0;
}

// Host: after an aborted launch the barrier words are inconsistent; zero them and the abort flag (enqueued on stream).
inline void rfp_runner_reset_barrier(hipStream_t stream) {
    void * p = nullptr;
    if (hipGetSymbolAddress(&p, HIP_SYMBOL(rfp_g_arrive)) == hipSuccess) (void) hipMemsetAsync(p, 0, sizeof(rfp_g_arrive), stream);
    if (hipGetSymbolAddress(&p, HIP_SYMBOL(rfp_g_release)) == hipSuccess) (void) hipMemsetAsync(p, 0, sizeof(unsigned int), stream);
    if (hipGetSymbolAddress(&p, HIP_SYMBOL(rfp_g_abort)) == hipSuccess) (void) hipMemsetAsync(p, 0, sizeof(unsigned int), stream);
}

// Synchronous check (debug, IKF_RUNNER_CHECK=1): returns true if the last launch on `stream` aborted; resets the
// barrier words in that case. Synchronizes the stream.
inline bool rfp_runner_check_abort(hipStream_t stream) {
    unsigned int ab = 0;
    if (hipMemcpyFromSymbolAsync(&ab, HIP_SYMBOL(rfp_g_abort), sizeof(ab), 0, hipMemcpyDeviceToHost, stream) != hipSuccess) return true;
    if (hipStreamSynchronize(stream) != hipSuccess) return true;
    if (!ab) return false;
    rfp_runner_reset_barrier(stream);
    (void) hipStreamSynchronize(stream);
    return true;
}

// Non-blocking abort detection for the production path. after_launch() enqueues a copy of rfp_g_abort into a pinned
// host word on the launch's stream. poll_and_reset() (called before the next launch) reads that word; the host has
// normally synchronized the stream already (it read the logits), otherwise it waits for the copy here. If the last
// launch aborted it resets the barrier words on the stream and returns true (the caller must fail the step).
struct rfp_abort_watch {
    unsigned int * host = nullptr;
    bool pending = false;

    bool init() {
        if (host) return true;
        if (hipHostMalloc((void **) &host, sizeof(unsigned int), hipHostMallocDefault) != hipSuccess) host = nullptr;
        return host != nullptr;
    }
    void after_launch(hipStream_t stream) {
        if (!host) return;
        *host = 0;
        pending = hipMemcpyFromSymbolAsync(host, HIP_SYMBOL(rfp_g_abort), sizeof(unsigned int), 0,
                                           hipMemcpyDeviceToHost, stream) == hipSuccess;
    }
    bool poll_and_reset(hipStream_t stream) {
        if (!pending) return false;
        pending = false;
        if (hipStreamQuery(stream) != hipSuccess) (void) hipStreamSynchronize(stream);   // rare: copy not yet done
        if (!*host) return false;
        rfp_runner_reset_barrier(stream);
        return true;
    }
};

// ---- runner kernel ----------------------------------------------------------------------------------------------------
// debug beacon (host-mapped, set by the model launcher when tracing): beacon[block] = phase*16 + stage
namespace { __device__ volatile int * rfp_g_beacon; }
#define RFP_BEACON(ph, stg) do { if (rfp_g_beacon && threadIdx.x == 0) rfp_g_beacon[blockIdx.x] = (ph) * 16 + (stg); } while (0)

// per-phase profiler (host-enabled by IKF_RUNNER_PROF; device buffer of 3 x u64 per phase, wall_clock64 ticks):
//   [3p+0] min over blocks of the phase start      (atomicMin, host initializes to ~0)
//   [3p+1] max over blocks of the work end, before the grid barrier   (atomicMax, host initializes to 0)
//   [3p+2] block 0 after the grid barrier (or at the phase end when the phase has no barrier)
namespace { __device__ unsigned long long * rfp_g_prof; }

template <typename Dispatch>
__global__ void __launch_bounds__(RFP_NT) rfp_runner_k(const rfp_phase * __restrict__ prog, int n_phases,
                                                       unsigned int nblocks) {
    extern __shared__ __align__(16) char rfp_lds[];
    // all blocks start from the release word left by the previous launch (stream order: it is stable here)
    unsigned int gen = __hip_atomic_load(&rfp_g_release, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    const Dispatch dispatch{};
    unsigned long long * const prof = rfp_g_prof;   // null unless the host profiles this launch
    for (int p = 0; p < n_phases; ++p) {
        RFP_BEACON(p, 1);
        if (rfp_aborted()) return;
        const rfp_phase ph = prog[p];
        const int n = ph.gx * ph.gy * ph.gz;
        if (prof && threadIdx.x == 0)
            __hip_atomic_fetch_min(&prof[3 * p], (unsigned long long) wall_clock64(), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        for (int i = blockIdx.x; i < n; i += nblocks) {
            const rfp_vb vb = rfp_vb_item(i, ph.gx, ph.gy, ph.gz);
            if (ph.op == RFP_OP_COPY) {
                rfp_copy_body(*static_cast<const rfp_copy_args *>(ph.args), vb);
            } else if (ph.op != RFP_OP_NOP) {
                RFP_BEACON(p, 4);
                dispatch(ph.op, ph.args, vb, rfp_lds);
                RFP_BEACON(p, 5);
            }
            __syncthreads();   // the next virtual block reuses the LDS
            RFP_BEACON(p, 6);
        }
        RFP_BEACON(p, 2);
        if (prof && threadIdx.x == 0)
            __hip_atomic_fetch_max(&prof[3 * p + 1], (unsigned long long) wall_clock64(), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (ph.barrier_after && !rfp_grid_barrier(nblocks, gen)) return;
        if (prof && blockIdx.x == 0 && threadIdx.x == 0) prof[3 * p + 2] = (unsigned long long) wall_clock64();
        RFP_BEACON(p, 3);
    }
}

// Host: CUs and the occupancy-API active blocks per CU of a runner instantiation at the given dynamic LDS.
template <typename Dispatch>
inline bool rfp_runner_occupancy(size_t lds_bytes, int & cus, int & per) {
    int dev = 0;
    cus = per = 0;
    if (hipGetDevice(&dev) != hipSuccess) return false;
    if (hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess) return false;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&per, rfp_runner_k<Dispatch>, RFP_NT, lds_bytes) != hipSuccess) return false;
    return cus > 0 && per > 0;
}

// Residency of the runner for one dynamic LDS size, computed from the compiled kernel (not from HIP's occupancy API,
// which ignores the wave32 VGPR allocation granule on gfx11/gfx12: a 256-VGPR kernel is allocated 264 registers, so a
// SIMD holds floor(1536 / 264) = 5 waves, while the API computes 1536 / 256 = 6).
// gfx11/gfx12 (wave32, 1536 VGPRs per SIMD lane file): waves/SIMD = min(16, floor(1536 / roundup(numRegs, 24))); the
// HIP device reports one multiProcessor per WGP, which has 4 SIMDs. Other archs: HIP's occupancy value per multiprocessor.
// blocks/mp = min(waves/SIMD x SIMDs / waves per block, LDS per mp / (dynamic + static LDS), HIP occupancy).
struct rfp_resident_info {
    int num_regs = 0;        // hipFuncAttributes::numRegs of rfp_runner_k<Dispatch>
    int waves_simd = 0;      // waves per SIMD (gfx11/gfx12 formula; 0 for other archs)
    int simds_mp = 0;        // SIMDs per multiprocessor assumed (4 on gfx11/gfx12; 0 otherwise)
    int hip_per_mp = 0;      // HIP occupancy-API blocks per multiprocessor
    int blocks_mp = 0;       // residency per multiprocessor
    int mps = 0;             // multiprocessors reported by HIP
    int total = 0;           // mps x blocks_mp: the largest grid that can be co-resident
    int hip_total = 0;       // mps x hip_per_mp: HIP's upper bound, for logging
    bool gfx1x = false;      // wave32 VGPR formula applied
};

template <typename Dispatch>
inline bool rfp_runner_resident(size_t lds_bytes, rfp_resident_info & o) {
    int dev = 0, cus = 0, per = 0;
    o = rfp_resident_info();
    if (hipGetDevice(&dev) != hipSuccess) return false;
    hipDeviceProp_t pr;
    if (hipGetDeviceProperties(&pr, dev) != hipSuccess) return false;
    hipFuncAttributes fa;
    if (hipFuncGetAttributes(&fa, (const void *) rfp_runner_k<Dispatch>) != hipSuccess) return false;
    if (!rfp_runner_occupancy<Dispatch>(lds_bytes, cus, per)) return false;
    o.num_regs = fa.numRegs;
    o.mps = pr.multiProcessorCount;
    o.hip_per_mp = per;
    o.hip_total = o.mps * per;
    o.gfx1x = strncmp(pr.gcnArchName, "gfx11", 5) == 0 || strncmp(pr.gcnArchName, "gfx12", 5) == 0;
    if (!o.gfx1x || pr.warpSize != 32 || fa.numRegs <= 0) {
        o.blocks_mp = per;
        o.total = o.hip_total;
        return o.total > 0;
    }
    const int alloc = (fa.numRegs + 23) / 24 * 24;                 // wave32 VGPR allocation granule
    o.waves_simd = 1536 / alloc < 16 ? 1536 / alloc : 16;
    o.simds_mp = 4;
    const int waves_per_block = RFP_NT / pr.warpSize;
    const int by_waves = o.waves_simd * o.simds_mp / waves_per_block;
    const size_t lds_per_block = lds_bytes + fa.sharedSizeBytes;
    const int by_lds = lds_per_block == 0 ? 1 << 20 : (int) (pr.sharedMemPerMultiprocessor / lds_per_block);
    o.blocks_mp = by_waves;
    if (by_lds < o.blocks_mp) o.blocks_mp = by_lds;
    if (per < o.blocks_mp) o.blocks_mp = per;
    o.total = o.mps * o.blocks_mp;
    return o.total > 0;
}

// Host: occupancy-API co-resident block limit (CUs x active blocks per CU). Only an upper bound: the cooperative
// launch (rfp_runner_launch_coop) is the authority on what is actually co-resident.
template <typename Dispatch>
inline int rfp_runner_max_blocks(size_t lds_bytes) {
    int cus = 0, per = 0;
    return rfp_runner_occupancy<Dispatch>(lds_bytes, cus, per) ? cus * per : 0;
}

// Cooperative launch of the runner: the runtime guarantees co-residency of all `nblocks` blocks or fails without
// running anything (hipErrorCooperativeLaunchTooLarge).
template <typename Dispatch>
inline hipError_t rfp_runner_launch_coop(const rfp_phase * prog, int n_phases, unsigned int nblocks, size_t lds_bytes,
                                         hipStream_t stream) {
    const rfp_phase * p = prog;
    int np = n_phases;
    unsigned int nb = nblocks;
    void * args[] = { (void *) &p, (void *) &np, (void *) &nb };
    return hipLaunchCooperativeKernel((const void *) rfp_runner_k<Dispatch>, dim3(nblocks), dim3(RFP_NT), args,
                                      (unsigned int) lds_bytes, stream);
}
