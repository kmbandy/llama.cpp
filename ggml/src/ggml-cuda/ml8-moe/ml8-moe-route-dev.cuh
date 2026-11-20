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
    // Optional expert mask, int32 [n_as]. When set, a slot counts as invalid (id -1) unless
    // ids[s] is valid and mask[ids[s]] != 0. Same rule as ml8_moe_mask_ids.
    const int32_t* mask = nullptr;
    // Optional tile list for the MT=1 GEMM tiling (kRouteTileRows rows per tile), expert-major:
    // tile_e[i], tile_lt[i] for i < *n_tiles. Entries are only written for i < the bound
    // ceil(S/kRouteTileRows) + min(n_as, S). Null pointers skip the list.
    int32_t* tile_e  = nullptr;
    int32_t* tile_lt = nullptr;
    int32_t* n_tiles = nullptr;   // int32 [1]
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
    __shared__ int32_t ntile_s;

    const int tid = threadIdx.x;
    const bool want_tiles = a.tile_e != nullptr && a.tile_lt != nullptr && a.n_tiles != nullptr;
    for (int e = tid; e < n_as; e += NT) cnt[e] = 0;
    __syncthreads();

    for (int i = tid; i < S; i += NT) {
        const int32_t v = ids[i];
        // Masked-out slots take id -1, exactly as ml8_moe_mask_ids would have written it.
        const bool ok = route_expert_ok(v, n_as) && (a.mask == nullptr || a.mask[v] != 0);
        const int32_t e = ok ? v : -1;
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

    // Tile list for the MT=1 GEMM: expert e owns tiles [tile_pre(e), tile_pre(e) + ceil(cnt[e]/R)),
    // numbered expert by expert, the same numbering find_tile computes. chunk/pre are free here (all
    // reads of pre[] above happened before the barrier).
    if (want_tiles) {
        int32_t tsum = 0;
        for (int e = e0; e < e1; ++e) tsum += (cnt[e] + kRouteTileRows - 1) / kRouteTileRows;
        chunk[tid] = tsum;
        __syncthreads();
        if (tid == 0) {
            int32_t acc = 0;
            for (int t = 0; t < NT; ++t) {
                pre[t] = acc;
                acc += chunk[t];
            }
            ntile_s = acc;
        }
        __syncthreads();
        int32_t tr = pre[tid];
        for (int e = e0; e < e1; ++e) {
            const int32_t nte = (cnt[e] + kRouteTileRows - 1) / kRouteTileRows;
            for (int32_t lt = 0; lt < nte; ++lt, ++tr) {
                a.tile_e[tr]  = e;
                a.tile_lt[tr] = lt;
            }
        }
        if (tid == 0) *a.n_tiles = ntile_s;
    }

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
