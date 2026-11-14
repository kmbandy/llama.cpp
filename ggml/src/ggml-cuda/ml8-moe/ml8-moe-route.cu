// ml8-moe-route.cu -- routing kernels for the fused ml8-4 MoE op. See ml8-moe-route.cuh.
//
// Determinism. Every output is a function of the inputs alone:
//   - Counts and tile totals are integer sums, which are order-independent.
//   - Within an expert, slots are placed in ascending slot index. The small path gets this by
//     ranking each slot among its expert's run (the run is filled in ticket order, which is
//     arbitrary, but the rank counts smaller slot indices, so it is not). The large path gets it
//     from per-tile counts in tile order plus an in-tile rank by index.
//   - The combine sums in ascending k with no contraction (see the pragma in the kernel).
//
// Nothing here uses wave-level primitives: all cross-thread communication is LDS plus
// __syncthreads, so the code does not depend on wave32 or wave64.

#include "ml8-moe-route.cuh"
#include "ml8-moe-route-dev.cuh"

namespace ml8_moe {
namespace {

constexpr int kSortThreads  = 256;   // small path, and the hist/place tile
constexpr int kTile         = 256;   // slots per tile in the large path (== kSortThreads)
constexpr int kScanThreads  = 1024;  // scan kernel: one thread per expert (n_as <= 1024)
constexpr int kScanBatch    = 8;     // tile counts loaded per batch in the scan

static_assert(kTile == kSortThreads, "place kernel's tile uses kSortThreads-sized LDS");

__device__ __forceinline__ bool expert_ok(int32_t v, int n_as) { return v >= 0 && v < n_as; }

__device__ __forceinline__ float bf16_bits_to_f32(uint32_t h) {
    return __builtin_bit_cast(float, h << 16);
}

// f32 -> bf16, round to nearest even. NaN stays NaN (quiet). Pure integer arithmetic, so the
// result is the same on any device and matches the host reference bit for bit.
__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    const uint32_t r = u + 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(r >> 16);
}

// ------------------------------------------------------------------ small path (S <= 1024)
//
// One workgroup; the body lives in ml8-moe-route-dev.cuh (shared with the fused rotate+sort kernel).
__global__ __launch_bounds__(kSortThreads) void route_small_kernel(
    const int32_t* __restrict__ ids, int32_t* __restrict__ sorted, int32_t* __restrict__ off,
    int32_t* __restrict__ inv, int32_t* __restrict__ n_invalid, int S, int n_as) {
    dev::route_small_device<kSortThreads>(route_small_args{ids, sorted, off, inv, n_invalid, S, n_as});
}

// ------------------------------------------------------------------ large path (S > 1024)
//
// hist: one block per tile of kTile slots. Per-tile count of each expert, and per-tile count of
// invalid slots. No atomics on global memory.
__global__ __launch_bounds__(kSortThreads) void route_hist_kernel(
    const int32_t* __restrict__ ids, int32_t* __restrict__ bcnt, int32_t* __restrict__ blk_inv,
    int S, int n_as) {
    __shared__ int32_t h[kRouteMaxExperts];
    __shared__ int32_t ninv;
    const int tid = threadIdx.x, b = blockIdx.x;
    for (int e = tid; e < n_as; e += kSortThreads) h[e] = 0;
    if (tid == 0) ninv = 0;
    __syncthreads();

    const int i = b * kTile + tid;
    if (i < S) {
        const int32_t v = ids[i];
        if (expert_ok(v, n_as)) atomicAdd(&h[v], 1);
        else atomicAdd(&ninv, 1);
    }
    __syncthreads();

    int32_t* row = bcnt + (size_t)b * n_as;
    for (int e = tid; e < n_as; e += kSortThreads) row[e] = h[e];
    if (tid == 0) blk_inv[b] = ninv;
}

// scan: one block of kScanThreads. Thread e turns bcnt[.][e] into the count of expert e in earlier
// tiles (in place), and the exclusive scan over the expert totals gives off[]. Also the total of
// invalid slots. Integer sums, so the order of the reduction does not matter.
__global__ __launch_bounds__(kScanThreads) void route_scan_kernel(
    int32_t* __restrict__ bcnt, const int32_t* __restrict__ blk_inv, int32_t* __restrict__ off,
    int32_t* __restrict__ n_invalid, int n_tile, int n_as) {
    __shared__ int32_t s[kScanThreads];
    __shared__ int32_t red[kScanThreads];
    const int tid = threadIdx.x;

    int32_t ni = 0;
    for (int b = tid; b < n_tile; b += kScanThreads) ni += blk_inv[b];
    red[tid] = ni;
    __syncthreads();
    for (int d = kScanThreads / 2; d > 0; d >>= 1) {
        if (tid < d) red[tid] += red[tid + d];
        __syncthreads();
    }
    if (tid == 0) *n_invalid = red[0];

    int32_t run = 0;
    if (tid < n_as) {
        for (int b0 = 0; b0 < n_tile; b0 += kScanBatch) {
            // Loads are issued in a batch before any store. Past the end, a load re-reads the last
            // row and its value is discarded.
            int32_t v[kScanBatch];
#pragma unroll
            for (int k = 0; k < kScanBatch; ++k) {
                const int b = (b0 + k < n_tile) ? b0 + k : n_tile - 1;
                v[k] = bcnt[(size_t)b * n_as + tid];
            }
#pragma unroll
            for (int k = 0; k < kScanBatch; ++k) {
                if (b0 + k < n_tile) {
                    bcnt[(size_t)(b0 + k) * n_as + tid] = run;
                    run += v[k];
                }
            }
        }
    }

    s[tid] = run;
    __syncthreads();
    for (int d = 1; d < kScanThreads; d <<= 1) {
        const int32_t x = (tid >= d) ? s[tid - d] : 0;
        __syncthreads();
        s[tid] += x;
        __syncthreads();
    }
    if (tid < n_as) off[tid] = s[tid] - run;      // inclusive -> exclusive
    if (tid == 0) off[n_as] = s[n_as - 1];
}

// place: one thread per slot of a tile. The slot goes to off[e] + (count of e in earlier tiles) +
// (rank of the slot among the tile's same-expert slots by index). Those are disjoint and cover
// [0, off[n_as]) exactly, so no write races. Rows past off[n_as] are -1.
__global__ __launch_bounds__(kTile) void route_place_kernel(
    const int32_t* __restrict__ ids, const int32_t* __restrict__ bcnt,
    const int32_t* __restrict__ off, int32_t* __restrict__ sorted, int32_t* __restrict__ inv,
    int S, int n_as) {
    __shared__ int32_t se[kTile];
    const int tid = threadIdx.x, b = blockIdx.x;
    const int i = b * kTile + tid;

    int32_t e = -1;
    if (i < S) {
        const int32_t v = ids[i];
        if (expert_ok(v, n_as)) e = v;
    }
    se[tid] = e;
    const int32_t L = off[n_as];
    if (i >= L && i < S) sorted[i] = -1;
    __syncthreads();
    if (i >= S) return;
    if (e < 0) {
        inv[i] = -1;
        return;
    }
    int32_t rank = 0;
    for (int j = 0; j < tid; ++j) rank += (se[j] == e);
    const int32_t pos = off[e] + bcnt[(size_t)b * n_as + e] + rank;
    sorted[pos] = i;
    inv[i]      = pos;
}

// ------------------------------------------------------------------ combine
//
// One block per token, one thread per 8 columns (blockDim = n_embd / 8). Each thread first issues the
// top_k index, weight and row loads, all independent, and only then runs the FMA chain. Per column
// the slots are summed in ascending k in f32, acc = fmaf(w_k, y_k, acc) starting from 0, skipping
// slots with inv < 0. Then add[t][c] is added with a plain add, and the result is rounded to bf16
// RNE. The reference is test-ml8-moe-route.cpp cpu_combine.
__global__ __launch_bounds__(1024) void route_combine_kernel(
    const uint16_t* __restrict__ y, const int32_t* __restrict__ inv,
    const float* __restrict__ route_w, const float* __restrict__ add,
    uint16_t* __restrict__ dst, int T, int top_k, int n_embd) {
#pragma clang fp contract(off)
    const int t = blockIdx.x;
    const int c = threadIdx.x * 8;
    if (t >= T || c >= n_embd) return;

    const int32_t* irow = inv + (size_t)t * top_k;
    const float*   wrow = route_w + (size_t)t * top_k;

    int32_t r[kRouteMaxTopK];
    float   w[kRouteMaxTopK];
    uint4   v[kRouteMaxTopK];
#pragma unroll
    for (int k = 0; k < kRouteMaxTopK; ++k) {
        r[k] = k < top_k ? irow[k] : -1;
    }
#pragma unroll
    for (int k = 0; k < kRouteMaxTopK; ++k) {
        w[k] = k < top_k ? wrow[k] : 0.0f;
    }
#pragma unroll
    for (int k = 0; k < kRouteMaxTopK; ++k) {
        v[k] = r[k] >= 0 ? *reinterpret_cast<const uint4*>(y + (size_t)r[k] * n_embd + c)
                         : make_uint4(0u, 0u, 0u, 0u);
    }

    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
#pragma unroll
    for (int k = 0; k < kRouteMaxTopK; ++k) {
        if (r[k] < 0) continue;
        const float x[8] = {
            bf16_bits_to_f32(v[k].x & 0xffffu), bf16_bits_to_f32(v[k].x >> 16),
            bf16_bits_to_f32(v[k].y & 0xffffu), bf16_bits_to_f32(v[k].y >> 16),
            bf16_bits_to_f32(v[k].z & 0xffffu), bf16_bits_to_f32(v[k].z >> 16),
            bf16_bits_to_f32(v[k].w & 0xffffu), bf16_bits_to_f32(v[k].w >> 16),
        };
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = __fmaf_rn(w[k], x[i], acc[i]);
    }
    if (add) {
        const float* ar = add + (size_t)t * n_embd + c;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = acc[i] + ar[i];
    }
    uint32_t q[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        q[i] = (uint32_t)f32_to_bf16_rne(acc[2 * i]) | ((uint32_t)f32_to_bf16_rne(acc[2 * i + 1]) << 16);
    *reinterpret_cast<uint4*>(dst + (size_t)t * n_embd + c) = make_uint4(q[0], q[1], q[2], q[3]);
}

}  // namespace

// ------------------------------------------------------------------ host entry points

size_t ml8_moe_route_scratch_bytes(int T, int top_k, int n_as) {
    if (T < 0 || top_k < 1 || top_k > kRouteMaxTopK || n_as < 1 || n_as > kRouteMaxExperts) return 0;
    const size_t S = (size_t)T * (size_t)top_k;
    if (S <= (size_t)kRouteSmallSlots) return 0;
    const size_t n_tile = (S + kTile - 1) / kTile;
    const size_t bytes  = (n_tile * (size_t)n_as + n_tile) * sizeof(int32_t);
    return (bytes + 255) & ~(size_t)255;
}

hipError_t ml8_moe_route_sort(const int32_t* ids, int32_t* sorted, int32_t* off, int32_t* inv,
                              int32_t* n_invalid, void* scratch, size_t scratch_bytes, int T,
                              int top_k, int n_as, hipStream_t stream) {
    if (T < 0 || top_k < 1 || top_k > kRouteMaxTopK || n_as < 1 || n_as > kRouteMaxExperts)
        return hipErrorInvalidValue;
    const long long S64 = (long long)T * top_k;
    if (S64 > 0x7fffffffLL) return hipErrorInvalidValue;
    const int S = (int)S64;

    if (S <= kRouteSmallSlots) {
        hipLaunchKernelGGL(route_small_kernel, dim3(1), dim3(kSortThreads), 0, stream,
                           ids, sorted, off, inv, n_invalid, S, n_as);
        return hipGetLastError();
    }

    const size_t need = ml8_moe_route_scratch_bytes(T, top_k, n_as);
    if (!scratch || scratch_bytes < need) return hipErrorInvalidValue;
    const int n_tile = (S + kTile - 1) / kTile;
    int32_t* bcnt    = static_cast<int32_t*>(scratch);
    int32_t* blk_inv = bcnt + (size_t)n_tile * n_as;

    hipLaunchKernelGGL(route_hist_kernel, dim3(n_tile), dim3(kSortThreads), 0, stream,
                       ids, bcnt, blk_inv, S, n_as);
    hipLaunchKernelGGL(route_scan_kernel, dim3(1), dim3(kScanThreads), 0, stream,
                       bcnt, blk_inv, off, n_invalid, n_tile, n_as);
    hipLaunchKernelGGL(route_place_kernel, dim3(n_tile), dim3(kTile), 0, stream,
                       ids, bcnt, off, sorted, inv, S, n_as);
    return hipGetLastError();
}

hipError_t ml8_moe_combine(const uint16_t* y, const int32_t* inv, const float* route_w,
                           const float* add, uint16_t* dst, int T, int top_k, int n_embd,
                           hipStream_t stream) {
    if (T < 0 || top_k < 1 || top_k > kRouteMaxTopK || n_embd <= 0 || (n_embd % 128) != 0)
        return hipErrorInvalidValue;
    if (T == 0) return hipSuccess;
    if (n_embd > 8 * 1024) return hipErrorInvalidValue;
    hipLaunchKernelGGL(route_combine_kernel, dim3((unsigned)T), dim3((unsigned)(n_embd / 8)), 0, stream,
                       y, inv, route_w, add, dst, T, top_k, n_embd);
    return hipGetLastError();
}

}  // namespace ml8_moe
