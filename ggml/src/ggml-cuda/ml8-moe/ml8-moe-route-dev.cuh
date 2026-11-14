// ml8-moe-route-dev.cuh -- device body of the small-path route sort (S <= kRouteSmallSlots), shared by
// ml8_moe_route_sort (ml8-moe-route.cu) and the fused rotate+sort kernel (ml8-moe-quant.cu).
//
// route_small_device<NT>(a) is one workgroup of NT threads and must be called by every thread of the
// block. Its outputs are the same for any NT: counts are integer sums, and each slot ranks itself among
// its expert's run by slot index. Its LDS is declared here, so a kernel that calls it allocates it.

#pragma once

#include "ml8-moe-route.cuh"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace ml8_moe {

struct route_small_args {
    const int32_t* ids;        // int32 [S]
    int32_t*       sorted;     // int32 [S]
    int32_t*       off;        // int32 [n_as + 1]
    int32_t*       inv;        // int32 [S]
    int32_t*       n_invalid;  // int32 [1]
    int            S;          // 1 <= S <= kRouteSmallSlots
    int            n_as;       // 1 <= n_as <= kRouteMaxExperts
};

namespace dev {

__device__ __forceinline__ bool route_expert_ok(int32_t v, int n_as) { return v >= 0 && v < n_as; }

template <int NT>
__device__ __forceinline__ void route_small_device(const route_small_args a) {
    static_assert(NT >= 1 && NT <= 1024, "route_small_device: block size");
    const int32_t* __restrict__ ids = a.ids;
    int32_t* __restrict__ sorted    = a.sorted;
    int32_t* __restrict__ off       = a.off;
    int32_t* __restrict__ inv       = a.inv;
    int32_t* __restrict__ n_invalid = a.n_invalid;
    const int S     = a.S;
    const int n_as  = a.n_as;

    __shared__ int32_t e_s[kRouteSmallSlots];
    __shared__ int32_t tk[kRouteSmallSlots];
    __shared__ int32_t run[kRouteSmallSlots];
    __shared__ int32_t cnt[kRouteMaxExperts];
    __shared__ int32_t start[kRouteMaxExperts];
    __shared__ int32_t chunk[NT];
    __shared__ int32_t pre[NT];
    __shared__ int32_t total;

    const int tid = threadIdx.x;
    for (int e = tid; e < n_as; e += NT) cnt[e] = 0;
    __syncthreads();

    for (int i = tid; i < S; i += NT) {
        const int32_t v = ids[i];
        const int32_t e = route_expert_ok(v, n_as) ? v : -1;
        e_s[i] = e;
        tk[i]  = (e >= 0) ? atomicAdd(&cnt[e], 1) : 0;
    }
    __syncthreads();

    // Exclusive scan of cnt[0, n_as): thread t owns experts [t*CH, t*CH + CH).
    const int CH = (n_as + NT - 1) / NT;
    const int e0 = tid * CH;
    const int e1 = (e0 + CH < n_as) ? e0 + CH : n_as;
    int32_t sum = 0;
    for (int e = e0; e < e1; ++e) sum += cnt[e];
    chunk[tid] = sum;
    __syncthreads();
    if (tid == 0) {
        int32_t acc = 0;
        for (int t = 0; t < NT; ++t) {
            pre[t] = acc;
            acc += chunk[t];
        }
        total = acc;
    }
    __syncthreads();
    int32_t r = pre[tid];
    for (int e = e0; e < e1; ++e) {
        start[e] = r;
        off[e]   = r;
        r += cnt[e];
    }
    if (tid == 0) off[n_as] = total;
    __syncthreads();

    for (int i = tid; i < S; i += NT) {
        const int32_t e = e_s[i];
        if (e >= 0) run[start[e] + tk[i]] = i;
    }
    __syncthreads();

    for (int i = tid; i < S; i += NT) {
        const int32_t e = e_s[i];
        if (e < 0) {
            inv[i] = -1;
            continue;
        }
        const int32_t o = start[e], n = cnt[e];
        int32_t rank = 0;
        for (int32_t k = 0; k < n; ++k) rank += run[o + k] < i;
        const int32_t pos = o + rank;
        sorted[pos] = i;
        inv[i]      = pos;
    }
    const int32_t L = total;
    for (int p = L + tid; p < S; p += NT) sorted[p] = -1;
    if (tid == 0) *n_invalid = S - L;
}

}  // namespace dev
}  // namespace ml8_moe
