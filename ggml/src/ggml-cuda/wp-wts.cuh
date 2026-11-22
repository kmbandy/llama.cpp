#pragma once
// WP_WAIT_TS_FILE (debug, default off): GPU wall-clock stamp ring shared by k_wait_add (9070 spine wait) and the
// expert-side kernels (k_wp_publish_signal, wt_assign_kernel). Record dev field = device | kind << 8.
#include <cstdint>
#include <hip/hip_runtime.h>
#include "ggml-cuda.h"  // GGML_CUDA_MAX_DEVICES: ggml never exposes more devices than this, so no device is dropped
struct wp_wts_rec { uint32_t valid, dev; uint64_t t_enter, t_ok; };
static constexpr uint32_t k_wp_wts_cap  = 1u << 20;
static constexpr int      k_wp_wts_ndev = GGML_CUDA_MAX_DEVICES;  // was 4: silently dropped devices >= 4 (debug ring only)
enum { WP_WTS_WAIT = 0, WP_WTS_PUBLISH = 1, WP_WTS_ASSIGN = 2, WP_WTS_EXPERT_DONE = 3,
       WP_WTS_PF_SPIN_IN = 4, WP_WTS_PF_SPIN_OUT = 5, WP_WTS_PF_PUB = 6 };  // PF_*: staging prefetch (ml8-moe-pf.cu)
// host: ring + counter for this device (nullptr when disabled)
void wp_wts_dev(int dev, wp_wts_rec ** ring, uint32_t ** ctr);
#if defined(__HIPCC__) || defined(__CUDACC__)
static __device__ __forceinline__ void wp_wts_stamp(wp_wts_rec * ring, uint32_t * ctr, uint32_t devkind, uint64_t t0, uint64_t t1) {
    const uint32_t idx = atomicAdd(ctr, 1u);
    wp_wts_rec * r = &ring[idx % k_wp_wts_cap];
    r->dev = devkind; r->t_enter = t0; r->t_ok = t1;
    __threadfence_system();
    __hip_atomic_store(&r->valid, idx + 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
#endif
