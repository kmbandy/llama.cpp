// ik-gemv-body.cuh -- body form (rdna4-fast/rfp-body.cuh) of the ik-gemv.cu device kernels:
//   ikf_gemv_multi<TT>   (scalar multi-segment GEMV, T = 1..16, ik-gemv.cu ikf_gemv_multi_kernel)
//   ikf_cvt_x_bf16       (f32 -> bf16, RNE, ik-gemv.cu ikf_cvt_x_bf16_kernel)
//   ikf_cvt_bf16_rows    (f32 -> bf16 per 4-element row chunk, ik-gemv.cu ikf_cvt_bf16_rows_kernel)
// The design notes are in ik-gemv.cu. The host side (rocBLAS, argument checks, launches) stays in ik-gemv.cu.

#pragma once

#include "inkling-fast.h"
#include "../rdna4-fast/rfp-body.cuh"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace {

constexpr int IK_GEMV_THREADS = 256;      // 8 waves of 32
constexpr int IK_GEMV_WAVES   = IK_GEMV_THREADS / 32;
constexpr int IK_ROW_UNR      = 12;       // weight steps preloaded per wave in ROW mode
constexpr int IK_SPLIT_ROWS   = 256;      // segments with fewer rows (and nch >= 32) use SPLIT mode

enum { IK_MODE_ROW = 0, IK_MODE_GROUP = 1, IK_MODE_SPLIT = 2 };

// Kernel argument: all segments by value (fits well under the kernarg limit: ~0.5 KB).
struct IkfGemvArgs {
    ikf_seg seg[IKF_MAX_SEG];
    int     tile_start[IKF_MAX_SEG + 1];   // first tile of each segment; tile_start[n_seg] = n_tiles
    int     n_seg;
    int     n_tiles;
};

// elements per 16 B lane load: bf16 8, f32 4, ml8 (e4m3) 16
__host__ __device__ inline int ik_el(int wtype) { return wtype == IKF_W_BF16 ? 8 : wtype == IKF_W_F32 ? 4 : 16; }

// nch = 16 B chunks per row. Pure function of the segment, evaluated identically on host (tile count) and device.
__host__ __device__ inline int ik_mode(int wtype, int rows, int K) {
    const int nch = K / ik_el(wtype);
    if (nch < 32 && (nch & (nch - 1)) == 0) return IK_MODE_GROUP;
    if (rows < IK_SPLIT_ROWS) return IK_MODE_SPLIT;
    return IK_MODE_ROW;
}

// ---- weight unpacking ------------------------------------------------------------------------------------------
// WT: IKF_W_BF16 / IKF_W_F32 / IKF_W_ML8. EL<WT> elements per 16 B chunk.
template <int WT> struct ik_wt { static constexpr int EL = WT == IKF_W_BF16 ? 8 : WT == IKF_W_F32 ? 4 : 16; };

template <int WT> __device__ __forceinline__ void unpack_w(const uint4 & v, float * w);

template <> __device__ __forceinline__ void unpack_w<IKF_W_BF16>(const uint4 & v, float * w) {
    // bf16 pairs: low half = even element (little endian)
    w[0] = __uint_as_float(v.x << 16); w[1] = __uint_as_float(v.x & 0xffff0000u);
    w[2] = __uint_as_float(v.y << 16); w[3] = __uint_as_float(v.y & 0xffff0000u);
    w[4] = __uint_as_float(v.z << 16); w[5] = __uint_as_float(v.z & 0xffff0000u);
    w[6] = __uint_as_float(v.w << 16); w[7] = __uint_as_float(v.w & 0xffff0000u);
}

template <> __device__ __forceinline__ void unpack_w<IKF_W_F32>(const uint4 & v, float * w) {
    w[0] = __uint_as_float(v.x); w[1] = __uint_as_float(v.y);
    w[2] = __uint_as_float(v.z); w[3] = __uint_as_float(v.w);
}

__device__ __forceinline__ void ik_e4m3x4(uint32_t u, float * o) {
    o[0] = __builtin_amdgcn_cvt_f32_fp8((int) u, 0);
    o[1] = __builtin_amdgcn_cvt_f32_fp8((int) u, 1);
    o[2] = __builtin_amdgcn_cvt_f32_fp8((int) u, 2);
    o[3] = __builtin_amdgcn_cvt_f32_fp8((int) u, 3);
}

template <> __device__ __forceinline__ void unpack_w<IKF_W_ML8>(const uint4 & v, float * w) {
    ik_e4m3x4(v.x, w); ik_e4m3x4(v.y, w + 4); ik_e4m3x4(v.z, w + 8); ik_e4m3x4(v.w, w + 12);
}

__device__ __forceinline__ float ik_h2f(uint16_t b) {
    __half h;
    __builtin_memcpy(&h, &b, sizeof(b));
    return __half2float(h);
}

// fp16 scale of element k of a repacked ML8 row (scales after all rows' e4m3 bytes)
__device__ __forceinline__ float ik_ml8_scale(const void * W, int rows, int K, int row, int k) {
    const uint16_t * sc = reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(W) + (size_t) rows * K);
    return ik_h2f(sc[(size_t) row * (K / 32) + k / 32]);
}

// acc[t] += sc * dot(w_chunk, x[t][chunk]) for one 16 B weight chunk of this lane (sc = 1 except ML8).
// x pointer points at element (t=0, k = chunk start); x must be 16 B aligned, x_ld % 4 == 0.
template <int TT, int WT>
__device__ __forceinline__ void fma_chunk(const uint4 & wv, const float * __restrict__ x, int x_ld, float (&acc)[TT],
                                          float sc = 1.0f) {
    constexpr int EL = ik_wt<WT>::EL;
    float w[EL];
    unpack_w<WT>(wv, w);
    #pragma unroll
    for (int t = 0; t < TT; ++t) {
        const float4 * xp = reinterpret_cast<const float4 *>(x + (size_t) t * x_ld);
        float s = 0.0f;
        #pragma unroll
        for (int q = 0; q < EL / 4; ++q) {
            const float4 a = __ldg(xp + q);
            s += w[4 * q] * a.x + w[4 * q + 1] * a.y + w[4 * q + 2] * a.z + w[4 * q + 3] * a.w;
        }
        if (WT == IKF_W_ML8) acc[t] = fmaf(sc, s, acc[t]);
        else                 acc[t] += s;
    }
}

template <int WT>
__device__ __forceinline__ const uint4 * wrow_ptr(const void * W, int row, int K) {
    const size_t bpe = WT == IKF_W_BF16 ? 2 : WT == IKF_W_F32 ? 4 : 1;
    return reinterpret_cast<const uint4 *>(static_cast<const uint8_t *>(W) + (size_t) row * K * bpe);
}

// One row (K elements), this lane's share, all loads issued before the FMAs in batches of IK_ROW_UNR steps.
// wrow: row base as uint4 (16 B units). x: token-0 base of the segment.
template <int TT, int WT>
__device__ __forceinline__ void row_dot(const ikf_seg & sg, int row, int lane, float (&acc)[TT]) {
    constexpr int EL   = ik_wt<WT>::EL;    // elements per 16 B lane load
    constexpr int STEP = 32 * EL;          // elements per wave step
    const uint4 * __restrict__ wrow = wrow_ptr<WT>(sg.W, row, sg.K);
    const float * __restrict__ x = sg.x;
    const int K = sg.K, x_ld = sg.x_ld;
    const int nfull = K / STEP;
    for (int s = 0; s < nfull; s += IK_ROW_UNR) {
        uint4 wv[IK_ROW_UNR];              // entries past nfull are never read
        float sc[IK_ROW_UNR];
        #pragma unroll
        for (int u = 0; u < IK_ROW_UNR; ++u) {
            if (s + u < nfull) {
                wv[u] = __ldg(wrow + (s + u) * 32 + lane);
                sc[u] = WT == IKF_W_ML8 ? ik_ml8_scale(sg.W, sg.rows, K, row, (s + u) * STEP + lane * EL) : 1.0f;
            }
        }
        #pragma unroll
        for (int u = 0; u < IK_ROW_UNR; ++u)
            if (s + u < nfull) fma_chunk<TT, WT>(wv[u], x + (s + u) * STEP + lane * EL, x_ld, acc, sc[u]);
    }
    // tail step (K not a multiple of STEP; host guarantees K % EL == 0)
    const int k = nfull * STEP + lane * EL;
    if (k < K) {
        const uint4 wv = __ldg(wrow + nfull * 32 + lane);
        const float sc = WT == IKF_W_ML8 ? ik_ml8_scale(sg.W, sg.rows, K, row, k) : 1.0f;
        fma_chunk<TT, WT>(wv, x + k, x_ld, acc, sc);
    }
}

// Sum of acc over the group of G lanes (G a power of two, groups aligned to G). All lanes of the group hold the sum.
template <int TT>
__device__ __forceinline__ void reduce_group(float (&acc)[TT], int G) {
    #pragma unroll
    for (int t = 0; t < TT; ++t)
        for (int off = G >> 1; off > 0; off >>= 1) acc[t] += __shfl_xor(acc[t], off, 32);
}

__device__ __forceinline__ void put_y(const ikf_seg & sg, int t, int row, float v) {
    float * yp = sg.y + (size_t) t * sg.y_ld + row;
    if (sg.accumulate) *yp += v; else *yp = v;
}

// Lane c of a group of G lanes stores token t where t % G == c (all lanes of the group hold the sums).
template <int TT>
__device__ __forceinline__ void store_group(const ikf_seg & sg, int row, bool valid, int c, int G, const float (&acc)[TT]) {
    if (!valid) return;
    #pragma unroll
    for (int t = 0; t < TT; ++t)
        if (c == t % G) put_y(sg, t, row, acc[t]);
}

// ROW mode: one wave, one row.
template <int TT, int WT>
__device__ __forceinline__ void ik_row_wave(const ikf_seg & sg, int local, int wave, int lane) {
    const int row = local * IK_GEMV_WAVES + wave;
    if (row >= sg.rows) return;                    // wave-uniform
    float acc[TT];
    #pragma unroll
    for (int t = 0; t < TT; ++t) acc[t] = 0.0f;
    row_dot<TT, WT>(sg, row, lane, acc);
    reduce_group<TT>(acc, 32);
    store_group<TT>(sg, row, true, lane, 32, acc);
}

// GROUP mode: nch lanes per row, 32/nch rows per wave. Lanes past sg.rows contribute zeros and do not store.
template <int TT, int WT>
__device__ __forceinline__ void ik_group_rows(const ikf_seg & sg, int local, int wave, int lane) {
    constexpr int EL = ik_wt<WT>::EL;
    const int nch = sg.K / EL;
    const int rpw = 32 / nch;                      // rows per wave == groups per wave
    const int row = local * (IK_GEMV_WAVES * rpw) + wave * rpw + lane / nch;
    const int c   = lane % nch;
    const bool valid = row < sg.rows;
    uint4 wv = make_uint4(0u, 0u, 0u, 0u);
    float sc = 1.0f;
    if (valid) {
        wv = __ldg(wrow_ptr<WT>(sg.W, row, sg.K) + c);
        if (WT == IKF_W_ML8) sc = ik_ml8_scale(sg.W, sg.rows, sg.K, row, c * EL);
    }
    float acc[TT];
    #pragma unroll
    for (int t = 0; t < TT; ++t) acc[t] = 0.0f;
    fma_chunk<TT, WT>(wv, sg.x + c * EL, sg.x_ld, acc, sc);
    reduce_group<TT>(acc, nch);
    store_group<TT>(sg, row, valid, c, nch, acc);
}

// SPLIT mode: block = one row, all waves split K. Must be called by every thread of the block (uses barriers).
template <int TT, int WT>
__device__ __forceinline__ void ik_split_row(const ikf_seg & sg, int row, int tid, int lane, int wave,
                                             float (&s_red)[IK_GEMV_WAVES][16]) {
    constexpr int EL = ik_wt<WT>::EL;
    const int nch = sg.K / EL;
    const uint4 * __restrict__ wrow = wrow_ptr<WT>(sg.W, row, sg.K);
    float acc[TT];
    #pragma unroll
    for (int t = 0; t < TT; ++t) acc[t] = 0.0f;
    for (int i0 = tid; i0 < nch; i0 += 4 * IK_GEMV_THREADS) {
        uint4 wv[4];
        float sc[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = i0 + u * IK_GEMV_THREADS;
            if (i < nch) {
                wv[u] = __ldg(wrow + i);
                sc[u] = WT == IKF_W_ML8 ? ik_ml8_scale(sg.W, sg.rows, sg.K, row, i * EL) : 1.0f;
            }
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = i0 + u * IK_GEMV_THREADS;
            if (i < nch) fma_chunk<TT, WT>(wv[u], sg.x + i * EL, sg.x_ld, acc, sc[u]);
        }
    }
    reduce_group<TT>(acc, 32);
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < TT; ++t) s_red[wave][t] = acc[t];
    }
    __syncthreads();
    if (tid < TT) {
        float v = 0.0f;
        #pragma unroll
        for (int w = 0; w < IK_GEMV_WAVES; ++w) v += s_red[w][tid];
        put_y(sg, tid, row, v);
    }
}

template <int TT, int WT>
__device__ __forceinline__ void ik_tile(const ikf_seg & sg, int mode, int local, int tid, int lane, int wave,
                                        float (&s_red)[IK_GEMV_WAVES][16]) {
    if (mode == IK_MODE_SPLIT)      ik_split_row<TT, WT>(sg, local, tid, lane, wave, s_red);
    else if (mode == IK_MODE_GROUP) ik_group_rows<TT, WT>(sg, local, wave, lane);
    else                            ik_row_wave<TT, WT>(sg, local, wave, lane);
}

// ---- ikf_gemv_multi<TT> (from ik-gemv.cu ikf_gemv_multi_kernel) ------------------------------------------------
struct ikf_gemv_multi_lds {
    float s_red[IK_GEMV_WAVES][16];
};

template <int TT>
// Args by VALUE (not const &) on purpose: by reference, the ~0.5 KB kernarg struct is copied to private scratch and the
// T=1..16 kernels spill 0.4-0.5 KB/lane (measured); by value the codegen matches the original kernel exactly.
__device__ __forceinline__ void ikf_gemv_multi_body(const IkfGemvArgs a, const rfp_vb & vb, ikf_gemv_multi_lds & s) {
    const int tile = vb.x;
    if (tile >= a.n_tiles) return;                 // also the RDNA4 pad block (block-uniform)

    // segment of this tile: constant-indexed (unrolled) selection, no dynamic kernarg indexing
    int si = 0;
    #pragma unroll
    for (int i = 1; i < IKF_MAX_SEG; ++i)
        if (i < a.n_seg && tile >= a.tile_start[i]) si = i;

    ikf_seg sg = a.seg[0];
    int seg_tile0 = a.tile_start[0];
    #pragma unroll
    for (int i = 1; i < IKF_MAX_SEG; ++i)
        if (i == si) { sg = a.seg[i]; seg_tile0 = a.tile_start[i]; }

    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int local = tile - seg_tile0;
    const int mode = ik_mode(sg.wtype, sg.rows, sg.K);            // block-uniform

    if (sg.wtype == IKF_W_BF16)     ik_tile<TT, IKF_W_BF16>(sg, mode, local, tid, lane, wave, s.s_red);
    else if (sg.wtype == IKF_W_ML8) ik_tile<TT, IKF_W_ML8>(sg, mode, local, tid, lane, wave, s.s_red);
    else                            ik_tile<TT, IKF_W_F32>(sg, mode, local, tid, lane, wave, s.s_red);
}

// ---- ikf_cvt_x_bf16 (from ik-gemv.cu ikf_cvt_x_bf16_kernel) ----------------------------------------------------
// f32 -> bf16 conversion (round to nearest even), x[T][K] (ld x_ld) -> xb[T][K]
struct ikf_cvt_x_bf16_args {
    const float * x;
    int x_ld;
    int T;
    int K;
    uint16_t * xb;
};
struct ikf_cvt_x_bf16_lds {};

__device__ __forceinline__ void ikf_cvt_x_bf16_body(const ikf_cvt_x_bf16_args & a, const rfp_vb & vb,
                                                    ikf_cvt_x_bf16_lds & s) {
    (void) s;
    const size_t i = (size_t) vb.x * blockDim.x + threadIdx.x;
    const size_t n = (size_t) a.T * a.K;
    if (i >= n) return;
    const int t = (int) (i / a.K), k = (int) (i % a.K);
    uint32_t u = __float_as_uint(a.x[(size_t) t * a.x_ld + k]);
    u += 0x7fffu + ((u >> 16) & 1u);
    a.xb[i] = (uint16_t) (u >> 16);
}

// ---- ikf_cvt_bf16_rows (from ik-gemv.cu ikf_cvt_bf16_rows_kernel) ----------------------------------------------
// grid (ceil(K4 / 256), T): thread q converts elements 4q..4q+3 of row t (round to nearest even, as
// ikf_cvt_x_bf16)
struct ikf_cvt_bf16_rows_args {
    const float * x;
    int x_ld;
    int K4;
    uint16_t * xb;
    int K;
};
struct ikf_cvt_bf16_rows_lds {};

__device__ __forceinline__ void ikf_cvt_bf16_rows_body(const ikf_cvt_bf16_rows_args & a, const rfp_vb & vb,
                                                       ikf_cvt_bf16_rows_lds & s) {
    (void) s;
    const int t = vb.y, q = vb.x * 256 + threadIdx.x;
    if (q >= a.K4) return;
    const float4 v = reinterpret_cast<const float4 *>(a.x + (size_t) t * a.x_ld)[q];
    const float f[4] = { v.x, v.y, v.z, v.w };
    uint16_t b[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        uint32_t u = __float_as_uint(f[e]);
        u += 0x7fffu + ((u >> 16) & 1u);
        b[e] = (uint16_t) (u >> 16);
    }
    uint2 o;
    o.x = (uint32_t) b[0] | ((uint32_t) b[1] << 16);
    o.y = (uint32_t) b[2] | ((uint32_t) b[3] << 16);
    reinterpret_cast<uint2 *>(a.xb + (size_t) t * a.K)[q] = o;
}

} // namespace
