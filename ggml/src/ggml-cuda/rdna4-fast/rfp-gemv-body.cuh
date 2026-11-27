// rfp-gemv-body.cuh -- bodies of the dense-weight ops (rfp.h section 1), see rfp-body.cuh for the convention.
// The __global__ wrappers are in rfp-gemv.cu; the host functions too.

#pragma once

#include "rfp-body.cuh"
#include "rfp.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace {

constexpr int RFP_GEMV_THREADS = 256;
constexpr int RFP_GEMV_WAVES   = RFP_GEMV_THREADS / 32;

__device__ __forceinline__ void rfpg_e4m3x4(uint32_t u, float * o) {
    o[0] = __builtin_amdgcn_cvt_f32_fp8((int) u, 0);
    o[1] = __builtin_amdgcn_cvt_f32_fp8((int) u, 1);
    o[2] = __builtin_amdgcn_cvt_f32_fp8((int) u, 2);
    o[3] = __builtin_amdgcn_cvt_f32_fp8((int) u, 3);
}
__device__ __forceinline__ float rfpg_h2f(uint16_t b) {
    __half h;
    __builtin_memcpy(&h, &b, sizeof(b));
    return __half2float(h);
}

// ---- ML8 repack (GGML_TYPE_ML8_FP8 blocks -> [rows][K] e4m3 | [rows][K/32] fp16) and dequant --------------------
// tmp holds a copy of the original blocks; thread = one 32-element block.
struct rfp_ml8_repack_args {
    const uint8_t * tmp;  uint8_t * W;  int rows;  int K;
};
struct rfp_ml8_repack_lds {};
static_assert(sizeof(rfp_ml8_repack_lds) <= RFP_LDS_MAX, "rfp_ml8_repack_lds does not fit");

// from rfp-gemv.cu rfp_ml8_repack_kernel
__device__ __forceinline__ void rfp_ml8_repack_body(const rfp_ml8_repack_args & a, const rfp_vb & vb,
                                                    rfp_ml8_repack_lds & s) {
    const uint8_t * tmp = a.tmp;  uint8_t * W = a.W;  const int rows = a.rows, K = a.K;
    const size_t nb = (size_t) rows * (K / 32);
    const size_t b = (size_t) vb.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    const uint8_t * src = tmp + b * 34;
    const size_t row = b / (K / 32), g = b % (K / 32);
    uint8_t * q = W + row * K + g * 32;
    #pragma unroll
    for (int i = 0; i < 32; ++i) q[i] = src[2 + i];
    uint8_t * sc = W + (size_t) rows * K + b * 2;
    sc[0] = src[0];
    sc[1] = src[1];
}

struct rfp_ml8_to_bf16_args {
    const uint8_t * W;  int rows;  int K;  uint16_t * w16;
};
struct rfp_ml8_to_bf16_lds {};
static_assert(sizeof(rfp_ml8_to_bf16_lds) <= RFP_LDS_MAX, "rfp_ml8_to_bf16_lds does not fit");

// from rfp-gemv.cu rfp_ml8_to_bf16_kernel
__device__ __forceinline__ void rfp_ml8_to_bf16_body(const rfp_ml8_to_bf16_args & a, const rfp_vb & vb,
                                                     rfp_ml8_to_bf16_lds & s) {
    const uint8_t * W = a.W;  const int rows = a.rows, K = a.K;  uint16_t * w16 = a.w16;
    const size_t n4 = (size_t) rows * K / 4;
    const size_t i = (size_t) vb.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const size_t e = i * 4, row = e / K, k = e % K;
    const uint32_t u = reinterpret_cast<const uint32_t *>(W)[i];
    const float sc = rfpg_h2f(reinterpret_cast<const uint16_t *>(W + (size_t) rows * K)[row * (K / 32) + k / 32]);
    float f[4];
    rfpg_e4m3x4(u, f);
    uint16_t b[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        uint32_t v = __float_as_uint(f[q] * sc);
        v += 0x7fffu + ((v >> 16) & 1u);
        b[q] = (uint16_t) (v >> 16);
    }
    uint2 o;
    o.x = (uint32_t) b[0] | ((uint32_t) b[1] << 16);
    o.y = (uint32_t) b[2] | ((uint32_t) b[3] << 16);
    reinterpret_cast<uint2 *>(w16)[i] = o;
}

// ---- WMMA multi-token GEMV (T = 2..32) ------------------------------------------------------------------------
// D[row][t] = sum_k W[row][k] x[t][k] as 16x16x16 WMMA tiles (gfx12 wave32 operand layout: A[l%16][8*(l/16)+j],
// B[8*(l/16)+j][l%16], D[8*(l/16)+i][l%16]). Block = one 16-row tile of one segment; its 8 waves take the K steps
// s = wave, wave + 8, ... (16 K per step) and the 8 partial 16x16 tiles are summed in LDS. Per lane and K step: one
// 8-element weight load (16 B bf16, 8 B e4m3) and two float4 activation loads, independent of T (tokens are the WMMA
// N dimension, zero-padded to 16). BF16 weights: bf16 WMMA, x rounded to bf16 (as the prefill GEMM). ML8 weights:
// e4m3 * group scale in f32, then f16 WMMA with x in f16.
typedef _Float16 ik_h8 __attribute__((ext_vector_type(8)));
typedef short    ik_s8 __attribute__((ext_vector_type(8)));
typedef float    ik_f8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint16_t ik_bf16_rne(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
__device__ __forceinline__ uint16_t ik_f16_bits(float f) {
    const _Float16 h = (_Float16) f;
    uint16_t b;
    __builtin_memcpy(&b, &h, 2);
    return b;
}

// v2: K step = 32 (one ML8 scale group, two 16-K WMMA sub-steps). A = weights exact in bf16 (bf16 as stored, e4m3
// widened), B = x split into bf16 hi + lo (x = hi + lo to ~16 bits), so each sub-step is two WMMAs. ML8: the 32-K
// partial of every row is scaled in f32 by its group scale (rows 8h+i of the D fragment get their scale by shuffle
// from lane 8h+i, which loaded row 8h+i's scale). Each wave covers IK_WM_RT row tiles per activation load; the 8 waves
// of a block split the K steps and are summed in LDS.
constexpr int IK_WM_RT = 2;    // 16-row tiles per wave
constexpr int IK_WM_C  = 3;    // old kernel (default; block = IK_WM_RT*16 rows, waves split K): 32-K steps per batch

template <int SH>
__device__ __forceinline__ uint32_t ik_e4m3x2_bf16(uint32_t u) {
    // two e4m3 bytes (byte SH, SH+1 of u) -> two bf16 (exact), packed lo|hi
    const float f0 = __builtin_amdgcn_cvt_f32_fp8((int) u, SH), f1 = __builtin_amdgcn_cvt_f32_fp8((int) u, SH + 1);
    return (__float_as_uint(f0) >> 16) | (__float_as_uint(f1) & 0xffff0000u);
}
template <int SH>
__device__ __forceinline__ uint32_t ik_e4m3x2_f16(uint32_t u) {
    // two e4m3 bytes (byte SH, SH+1 of u) -> two f16 (exact: e4m3 has 3 mantissa bits, f16 10), packed lo|hi
    const float f0 = __builtin_amdgcn_cvt_f32_fp8((int) u, SH), f1 = __builtin_amdgcn_cvt_f32_fp8((int) u, SH + 1);
    return (uint32_t) ik_f16_bits(f0) | ((uint32_t) ik_f16_bits(f1) << 16);
}

// split-K: kk-th of ks K ranges; ks > 1 writes a partial and the last block of the tile sums the ks partials
__device__ float        ik_wm_part[1 << 22];     // [partial slot][block rows][TOKW tokens] (block rows: IK_WM_RT*16 old, RT*16 v3)
__device__ unsigned int ik_wm_ctr[8192];         // arrivals per (launch tile), reset by the last block

// IKF_GEMV_F16 (mode 3): x of the ML8 segments as f16, [token][K] per segment at RfpWmmaArgs::x16_off, written by
// rfp_x16_body on every call (no state carried between calls, so HIP graph replay is safe). A value with |x| > 65504 or
// NaN is stored as f16 inf; a sub-step holding a non-finite f16 value is recomputed by the wave from fp32 x (hi/lo).
constexpr size_t IK_X16_CAP = (size_t) 1 << 22;  // halves (8 MB)
__device__ _Float16 ik_x16[IK_X16_CAP] __attribute__((aligned(16)));

// true if a uint4 of f16 values holds an inf or a NaN in any half
__device__ __forceinline__ bool ik_f16_nonfinite(uint4 v) {
    const uint32_t w[4] = { v.x, v.y, v.z, v.w };
    bool nf = false;
    #pragma unroll
    for (int q = 0; q < 4; ++q)
        nf = nf || ((w[q] & 0x7c00u) == 0x7c00u) || ((w[q] & 0x7c000000u) == 0x7c000000u);
    return nf;
}

// s_red / s_last: the op's LDS (rfp_gemv_wmma_lds), passed by reference from the body
// NT = 16-token N tiles of the block (1: T <= 16, 2: T <= 32). Each weight tile is loaded once and applied to all NT
// token tiles; per token, the WMMA order and the f32 sums are those of NT = 1.
// old kernel (default), unchanged
// F16 (mode 3 only): ML8 segments with use16 read x from x16 (f16, [token][K]) and issue one f16 WMMA per 16-K sub-step.
// returns true if this block wrote the final outputs of its tile (ks = 1, or the last arriving block of ks > 1)
template <bool ML8, int NT, bool F16 = false>
__device__ __forceinline__ bool ik_wm_tile_old(const rfp_seg & sg, int bt, int T_, int tid,
                                               float * s_red, int kk, int ks, int part0, int ctr_id, int & s_last,
                                               const _Float16 * x16, bool use16, float * wm_part, unsigned int * wm_ctr) {
    static_assert(!F16 || ML8, "the f16 path is for ML8 (e4m3) weights");
    constexpr int TOKW = 16 * NT;                      // tokens of the block
    constexpr int SR   = 16 + 1;                       // s_red row stride (one 16-token tile, padded)
    const int wave = tid >> 5, lane = tid & 31;
    const int r = lane & 15, h = lane >> 4;            // A: row r of a tile, K half h. B: token r, K half h.
    const int K = sg.K, nst_all = K / 32;
    const int per = (nst_all + ks - 1) / ks;
    const int st_lo = kk * per, nst = min(nst_all, st_lo + per);   // this block's K steps [st_lo, nst)
    ik_f8 acc[NT][IK_WM_RT];
    const uint8_t * wrow[IK_WM_RT];
    const uint16_t * scrow[IK_WM_RT];
    bool rv[IK_WM_RT];
    #pragma unroll
    for (int j = 0; j < IK_WM_RT; ++j) {
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[n][j][i] = 0.0f;
        }
        const int row = (bt * IK_WM_RT + j) * 16 + r;
        rv[j] = row < sg.rows;
        const int rr = rv[j] ? row : 0;
        wrow[j] = static_cast<const uint8_t *>(sg.W) + (size_t) rr * K * (ML8 ? 1 : 2);
        scrow[j] = ML8 ? reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(sg.W) + (size_t) sg.rows * K)
                         + (size_t) rr * (K / 32) : nullptr;
    }
    bool xv_ok[NT];
    const float * xr[NT];
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        xv_ok[n] = n * 16 + r < T_;
        xr[n] = sg.x + (size_t) (xv_ok[n] ? n * 16 + r : 0) * sg.x_ld;
    }

    // Lane (r, h) of step st owns the 16 K values 32*st + 16*h + [0, 16): sub-step ss uses offsets 8*ss + [0, 8) of
    // that range, for the weights and the activations alike (the dot product is order-free, so this K order is exact).
    // Batches of IK_WM_C steps, loads before compute. Inactive steps (st >= nst) load zero weights and zero
    // activations and contribute exactly 0 (no break: the unrolled loops stay static, no scratch).
    for (int s0 = st_lo + wave; s0 < nst; s0 += RFP_GEMV_WAVES * IK_WM_C) {
        uint4 wq[IK_WM_C][IK_WM_RT][ML8 ? 1 : 2];   // ML8: 16 e4m3 bytes in one uint4; bf16: two 16 B halves
        float sc[IK_WM_C][IK_WM_RT];
        #pragma unroll
        for (int c = 0; c < IK_WM_C; ++c) {
            const int st = s0 + c * RFP_GEMV_WAVES;
            #pragma unroll
            for (int j = 0; j < IK_WM_RT; ++j) {
                sc[c][j] = 1.0f;
                #pragma unroll
                for (int q = 0; q < (ML8 ? 1 : 2); ++q) wq[c][j][q] = make_uint4(0u, 0u, 0u, 0u);
                if (st < nst && rv[j]) {
                    const int k0 = st * 32 + 16 * h;
                    if (ML8) {
                        wq[c][j][0] = __ldg(reinterpret_cast<const uint4 *>(wrow[j] + k0));
                        sc[c][j] = rfpg_h2f(scrow[j][st]);
                    } else {
                        wq[c][j][0] = __ldg(reinterpret_cast<const uint4 *>(wrow[j] + (size_t) k0 * 2));
                        wq[c][j][1] = __ldg(reinterpret_cast<const uint4 *>(wrow[j] + (size_t) (k0 + 8) * 2));
                    }
                }
            }
        }
        #pragma unroll
        for (int c = 0; c < IK_WM_C; ++c) {
            const int st = s0 + c * RFP_GEMV_WAVES;
            const bool act = st < nst;
            const int k0 = st * 32 + 16 * h;
            if constexpr (F16) {
                if (use16) {
                    // f16 path: x from the once-per-launch f16 buffer (16 B per lane and sub-step), e4m3 widened to f16
                    // exactly, one f16 WMMA per sub-step; the ML8 group scale is applied in f32 as below
                    ik_h8 bx[NT][2];
                    bool nf = false;
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        #pragma unroll
                        for (int ss = 0; ss < 2; ++ss) {
                            uint4 xv16 = make_uint4(0u, 0u, 0u, 0u);
                            if (xv_ok[n] && act)
                                xv16 = *reinterpret_cast<const uint4 *>(x16 + (size_t) (n * 16 + r) * K + k0 + 8 * ss);
                            nf = nf || ik_f16_nonfinite(xv16);
                            bx[n][ss] = __builtin_bit_cast(ik_h8, xv16);
                        }
                    }
                    // a non-finite f16 x in any lane of the wave: the whole wave takes the fp32 hi/lo path for this
                    // sub-step (wave-uniform, so the WMMA operands stay full-wave); the code below is then skipped
                    if (!__any((int) nf)) {
                    #pragma unroll
                    for (int j = 0; j < IK_WM_RT; ++j) {
                        const uint4 v = wq[c][j][0];
                        const ik_h8 af0 = __builtin_bit_cast(ik_h8, make_uint4(ik_e4m3x2_f16<0>(v.x), ik_e4m3x2_f16<2>(v.x),
                                                                              ik_e4m3x2_f16<0>(v.y), ik_e4m3x2_f16<2>(v.y)));
                        const ik_h8 af1 = __builtin_bit_cast(ik_h8, make_uint4(ik_e4m3x2_f16<0>(v.z), ik_e4m3x2_f16<2>(v.z),
                                                                              ik_e4m3x2_f16<0>(v.w), ik_e4m3x2_f16<2>(v.w)));
                        ik_f8 t[NT];
                        #pragma unroll
                        for (int n = 0; n < NT; ++n) {
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) t[n][i] = 0.0f;
                            t[n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af0, bx[n][0], t[n]);
                            t[n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af1, bx[n][1], t[n]);
                        }
                        // D rows 8h + i: scale of that row (held by lane 8h + i)
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float scl = __shfl(sc[c][j], 8 * h + i, 32);
                            #pragma unroll
                            for (int n = 0; n < NT; ++n) acc[n][j][i] = fmaf(scl, t[n][i], acc[n][j][i]);
                        }
                    }
                    continue;
                    }
                }
            }
            ik_s8 bhi[NT][2], blo[NT][2];
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                #pragma unroll
                for (int ss = 0; ss < 2; ++ss) {
                    float xv[8];
                    if (xv_ok[n] && act) {
                        const float4 * xp = reinterpret_cast<const float4 *>(xr[n] + k0 + 8 * ss);
                        const float4 a0 = __ldg(xp), a1 = __ldg(xp + 1);
                        xv[0] = a0.x; xv[1] = a0.y; xv[2] = a0.z; xv[3] = a0.w;
                        xv[4] = a1.x; xv[5] = a1.y; xv[6] = a1.z; xv[7] = a1.w;
                    } else {
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) xv[e] = 0.0f;
                    }
                    uint32_t hi[4], lo[4];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint16_t h0 = ik_bf16_rne(xv[2 * q]), h1 = ik_bf16_rne(xv[2 * q + 1]);
                        const float r0 = xv[2 * q] - __uint_as_float((uint32_t) h0 << 16);
                        const float r1 = xv[2 * q + 1] - __uint_as_float((uint32_t) h1 << 16);
                        hi[q] = (uint32_t) h0 | ((uint32_t) h1 << 16);
                        lo[q] = (uint32_t) ik_bf16_rne(r0) | ((uint32_t) ik_bf16_rne(r1) << 16);
                    }
                    bhi[n][ss] = __builtin_bit_cast(ik_s8, make_uint4(hi[0], hi[1], hi[2], hi[3]));
                    blo[n][ss] = __builtin_bit_cast(ik_s8, make_uint4(lo[0], lo[1], lo[2], lo[3]));
                }
            }
            #pragma unroll
            for (int j = 0; j < IK_WM_RT; ++j) {
                ik_s8 af[2];
                if (ML8) {
                    const uint4 v = wq[c][j][0];
                    af[0] = __builtin_bit_cast(ik_s8, make_uint4(ik_e4m3x2_bf16<0>(v.x), ik_e4m3x2_bf16<2>(v.x),
                                                                 ik_e4m3x2_bf16<0>(v.y), ik_e4m3x2_bf16<2>(v.y)));
                    af[1] = __builtin_bit_cast(ik_s8, make_uint4(ik_e4m3x2_bf16<0>(v.z), ik_e4m3x2_bf16<2>(v.z),
                                                                 ik_e4m3x2_bf16<0>(v.w), ik_e4m3x2_bf16<2>(v.w)));
                    ik_f8 t[NT];
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) t[n][i] = 0.0f;
                        #pragma unroll
                        for (int ss = 0; ss < 2; ++ss) {
                            t[n] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af[ss], bhi[n][ss], t[n]);
                            t[n] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af[ss], blo[n][ss], t[n]);
                        }
                    }
                    // D rows 8h + i: scale of that row (held by lane 8h + i)
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float scl = __shfl(sc[c][j], 8 * h + i, 32);
                        #pragma unroll
                        for (int n = 0; n < NT; ++n) acc[n][j][i] = fmaf(scl, t[n][i], acc[n][j][i]);
                    }
                } else {
                    af[0] = __builtin_bit_cast(ik_s8, wq[c][j][0]);
                    af[1] = __builtin_bit_cast(ik_s8, wq[c][j][1]);
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        #pragma unroll
                        for (int ss = 0; ss < 2; ++ss) {
                            acc[n][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af[ss], bhi[n][ss], acc[n][j]);
                            acc[n][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af[ss], blo[n][ss], acc[n][j]);
                        }
                    }
                }
            }
        }
    }
    // D: lane holds token r of each N tile n (column r), rows 8h + i of each row tile j. The N tiles are reduced one at
    // a time through the same s_red (one 16-token buffer for any NT). Each output is summed over the 8 waves in wave
    // order, as before, so the values are unchanged.
    constexpr int NO = IK_WM_RT * 16 * TOKW;           // outputs of the block: row x token
    float * pp = ks > 1 ? wm_part + ((size_t) part0 + kk) * NO : nullptr;   // this K range's partial (ks > 1)
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        if (n > 0) __syncthreads();                    // tile n-1 fully read before s_red is overwritten
        #pragma unroll
        for (int j = 0; j < IK_WM_RT; ++j)
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                s_red[(wave * IK_WM_RT * 16 + j * 16 + 8 * h + i) * SR + r] = acc[n][j][i];
        __syncthreads();
        for (int o = tid; o < IK_WM_RT * 16 * 16; o += RFP_GEMV_THREADS) {
            const int orow = o / 16, tk = n * 16 + o % 16;   // output row, token
            float v = 0.0f;
            #pragma unroll
            for (int w = 0; w < RFP_GEMV_WAVES; ++w) v += s_red[(w * IK_WM_RT * 16 + orow) * SR + o % 16];
            if (ks > 1) {
                pp[orow * TOKW + tk] = v;
            } else {
                const int grow = bt * IK_WM_RT * 16 + orow;
                if (tk < T_ && grow < sg.rows) {
                    float * yp = sg.y + (size_t) tk * sg.y_ld + grow;
                    if (sg.accumulate) *yp += v; else *yp = v;
                }
            }
        }
    }
    if (ks > 1) {
        // the last arriving block of the tile sums the ks partials in order
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const unsigned int prev = atomicAdd(&wm_ctr[ctr_id], 1u);
            s_last = prev + 1u == (unsigned int) ks;
        }
        __syncthreads();
        if (!s_last) return false;
        __threadfence();
        for (int o = tid; o < NO; o += RFP_GEMV_THREADS) {
            const int orow = o / TOKW, tok = o % TOKW;
            const int grow = bt * IK_WM_RT * 16 + orow;
            if (tok < T_ && grow < sg.rows) {
                float v = 0.0f;
                for (int q = 0; q < ks; ++q) v += ((const volatile float *) wm_part)[((size_t) part0 + q) * NO + o];
                float * yp = sg.y + (size_t) tok * sg.y_ld + grow;
                if (sg.accumulate) *yp += v; else *yp = v;
            }
        }
        if (tid == 0) wm_ctr[ctr_id] = 0u;
    }
    return true;
}

// weight chunk loads of the v3 kernel: non-temporal (streamed once, evict-first, do not displace the activations in L2)
typedef unsigned int ik_u4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 ik_ld_w16_nt(const void * p) {
    const ik_u4 v = __builtin_nontemporal_load(reinterpret_cast<const ik_u4 *>(p));
    return make_uint4(v.x, v.y, v.z, v.w);
}

// v3 (IKF_GEMV_WM_NEW=1, RFP_GEMV_RT = tiles per block): the old kernel's structure (waves split the K steps, C steps of
// loads in flight per lane, one cross-wave reduction) with RT 16-row tiles per block. Each x fragment loaded for a K step
// feeds all RT tiles: activation bytes per weight byte = 4T/(16 RT) (old: RT = 2). Per row, wave w sums its steps w, w+8,
// ... ascending and the 8 wave partials are summed in wave order, as in the old kernel: at equal ks the output is
// bit-identical. The reduction goes through s_red one (n, j) tile at a time (8 waves x 16 rows x 17).
template <bool ML8, int NT, int RT, int C>
__device__ __forceinline__ void ik_wm_tile_v3(const rfp_seg & sg, int bt, int T_, int tid, float * s_red, int kk, int ks,
                                              int part0, int ctr_id, int & s_last, float * wm_part, unsigned int * wm_ctr) {
    constexpr int TOKW = 16 * NT;                      // tokens of the block
    constexpr int SR   = 16 + 1;                       // s_red row stride
    constexpr int BR   = RT * 16;                      // rows per block
    constexpr int NO   = BR * TOKW;                    // outputs of the block: row x token
    const int wave = tid >> 5, lane = tid & 31;
    const int r = lane & 15, h = lane >> 4;            // A: row r of a tile, K half h. B: token r, K half h.
    const int K = sg.K, nst_all = K / 32;
    const int per = (nst_all + ks - 1) / ks;
    const int st_lo = kk * per, nst = min(nst_all, st_lo + per);   // this block's K steps [st_lo, nst)

    const uint8_t * wrow[RT];
    const uint16_t * scrow[RT];
    bool rv[RT];
    #pragma unroll
    for (int j = 0; j < RT; ++j) {
        const int row = bt * BR + j * 16 + r;
        rv[j] = row < sg.rows;
        const int rr = rv[j] ? row : 0;
        wrow[j] = static_cast<const uint8_t *>(sg.W) + (size_t) rr * K * (ML8 ? 1 : 2);
        scrow[j] = ML8 ? reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(sg.W) + (size_t) sg.rows * K)
                         + (size_t) rr * (K / 32) : nullptr;
    }
    bool xv_ok[NT];
    const float * xr[NT];
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        xv_ok[n] = n * 16 + r < T_;
        xr[n] = sg.x + (size_t) (xv_ok[n] ? n * 16 + r : 0) * sg.x_ld;
    }
    ik_f8 acc[NT][RT];
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        #pragma unroll
        for (int j = 0; j < RT; ++j) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[n][j][i] = 0.0f;
        }
    }

    // Lane (r, h) of step st owns the 16 K values 32*st + 16*h + [0, 16); sub-step ss uses offsets 8*ss + [0, 8). Batches of
    // C steps, loads before compute. Inactive steps load zero weights and zero activations (exact zero contribution).
    for (int s0 = st_lo + wave; s0 < nst; s0 += RFP_GEMV_WAVES * C) {
        uint4 wq[C][RT][ML8 ? 1 : 2];   // ML8: 16 e4m3 bytes in one uint4; bf16: two uint4 halves
        float sc[C][RT];
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            const int st = s0 + c * RFP_GEMV_WAVES;
            #pragma unroll
            for (int j = 0; j < RT; ++j) {
                sc[c][j] = 1.0f;
                #pragma unroll
                for (int q = 0; q < (ML8 ? 1 : 2); ++q) wq[c][j][q] = make_uint4(0u, 0u, 0u, 0u);
                if (st < nst && rv[j]) {
                    const int k0 = st * 32 + 16 * h;
                    if (ML8) {
                        wq[c][j][0] = ik_ld_w16_nt(reinterpret_cast<const uint8_t *>(wrow[j] + k0));
                        sc[c][j] = rfpg_h2f(scrow[j][st]);
                    } else {
                        wq[c][j][0] = ik_ld_w16_nt(reinterpret_cast<const uint8_t *>(wrow[j] + (size_t) k0 * 2));
                        wq[c][j][1] = ik_ld_w16_nt(reinterpret_cast<const uint8_t *>(wrow[j] + (size_t) (k0 + 8) * 2));
                    }
                }
            }
        }
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            const int st = s0 + c * RFP_GEMV_WAVES;
            const bool act = st < nst;
            const int k0 = st * 32 + 16 * h;
            ik_s8 bhi[NT][2], blo[NT][2];
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                #pragma unroll
                for (int ss = 0; ss < 2; ++ss) {
                    float xv[8];
                    if (xv_ok[n] && act) {
                        const float4 * xp = reinterpret_cast<const float4 *>(xr[n] + k0 + 8 * ss);
                        const float4 a0 = __ldg(xp), a1 = __ldg(xp + 1);
                        xv[0] = a0.x; xv[1] = a0.y; xv[2] = a0.z; xv[3] = a0.w;
                        xv[4] = a1.x; xv[5] = a1.y; xv[6] = a1.z; xv[7] = a1.w;
                    } else {
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) xv[e] = 0.0f;
                    }
                    uint32_t hi[4], lo[4];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint16_t h0 = ik_bf16_rne(xv[2 * q]), h1 = ik_bf16_rne(xv[2 * q + 1]);
                        const float r0 = xv[2 * q] - __uint_as_float((uint32_t) h0 << 16);
                        const float r1 = xv[2 * q + 1] - __uint_as_float((uint32_t) h1 << 16);
                        hi[q] = (uint32_t) h0 | ((uint32_t) h1 << 16);
                        lo[q] = (uint32_t) ik_bf16_rne(r0) | ((uint32_t) ik_bf16_rne(r1) << 16);
                    }
                    bhi[n][ss] = __builtin_bit_cast(ik_s8, make_uint4(hi[0], hi[1], hi[2], hi[3]));
                    blo[n][ss] = __builtin_bit_cast(ik_s8, make_uint4(lo[0], lo[1], lo[2], lo[3]));
                }
            }
            #pragma unroll
            for (int j = 0; j < RT; ++j) {
                ik_s8 af[2];
                if (ML8) {
                    const uint4 v = wq[c][j][0];
                    af[0] = __builtin_bit_cast(ik_s8, make_uint4(ik_e4m3x2_bf16<0>(v.x), ik_e4m3x2_bf16<2>(v.x),
                                                                 ik_e4m3x2_bf16<0>(v.y), ik_e4m3x2_bf16<2>(v.y)));
                    af[1] = __builtin_bit_cast(ik_s8, make_uint4(ik_e4m3x2_bf16<0>(v.z), ik_e4m3x2_bf16<2>(v.z),
                                                                 ik_e4m3x2_bf16<0>(v.w), ik_e4m3x2_bf16<2>(v.w)));
                    ik_f8 t[NT];
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) t[n][i] = 0.0f;
                        #pragma unroll
                        for (int ss = 0; ss < 2; ++ss) {
                            t[n] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af[ss], bhi[n][ss], t[n]);
                            t[n] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af[ss], blo[n][ss], t[n]);
                        }
                    }
                    // D rows 8h + i: scale of that row (held by lane 8h + i)
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float scl = __shfl(sc[c][j], 8 * h + i, 32);
                        #pragma unroll
                        for (int n = 0; n < NT; ++n) acc[n][j][i] = fmaf(scl, t[n][i], acc[n][j][i]);
                    }
                } else {
                    af[0] = __builtin_bit_cast(ik_s8, wq[c][j][0]);
                    af[1] = __builtin_bit_cast(ik_s8, wq[c][j][1]);
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        #pragma unroll
                        for (int ss = 0; ss < 2; ++ss) {
                            acc[n][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af[ss], bhi[n][ss], acc[n][j]);
                            acc[n][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af[ss], blo[n][ss], acc[n][j]);
                        }
                    }
                }
            }
        }
    }

    // reduction: one (n, j) tile at a time through s_red (rows wave*16 + 8h + i, column r), summed over the 8 waves in
    // wave order as in the old kernel
    float * pp = ks > 1 ? wm_part + ((size_t) part0 + kk) * NO : nullptr;   // this K range's partial (ks > 1)
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        #pragma unroll
        for (int j = 0; j < RT; ++j) {
            __syncthreads();                           // previous tile fully read before s_red is overwritten
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_red[(wave * 16 + 8 * h + i) * SR + r] = acc[n][j][i];
            __syncthreads();
            for (int o = tid; o < 16 * 16; o += RFP_GEMV_THREADS) {
                const int orow = o / 16, tk = n * 16 + o % 16;   // tile row, token
                float v = 0.0f;
                #pragma unroll
                for (int w = 0; w < RFP_GEMV_WAVES; ++w) v += s_red[(w * 16 + orow) * SR + o % 16];
                const int brow = j * 16 + orow;                  // block row
                if (ks > 1) {
                    if (tk < T_) pp[brow * TOKW + tk] = v;       // the reader below takes tokens < T_ only
                } else {
                    const int grow = bt * BR + brow;
                    if (tk < T_ && grow < sg.rows) {
                        float * yp = sg.y + (size_t) tk * sg.y_ld + grow;
                        if (sg.accumulate) *yp += v; else *yp = v;
                    }
                }
            }
        }
    }
    if (ks > 1) {
        // the last arriving block of the tile sums the ks partials in order
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const unsigned int prev = atomicAdd(&wm_ctr[ctr_id], 1u);
            s_last = prev + 1u == (unsigned int) ks;
        }
        __syncthreads();
        if (!s_last) return;
        __threadfence();
        for (int o = tid; o < NO; o += RFP_GEMV_THREADS) {
            const int orow = o / TOKW, tok = o % TOKW;
            const int grow = bt * BR + orow;
            if (tok < T_ && grow < sg.rows) {
                float v = 0.0f;
                for (int q = 0; q < ks; ++q) v += ((const volatile float *) wm_part)[((size_t) part0 + q) * NO + o];
                float * yp = sg.y + (size_t) tok * sg.y_ld + grow;
                if (sg.accumulate) *yp += v; else *yp = v;
            }
        }
        if (tid == 0) wm_ctr[ctr_id] = 0u;
    }
}

struct RfpWmmaArgs {
    float *       wm_part;                        // split-K partials of this call (null: ik_wm_part); rfp_gemv_wm_scratch_use
    unsigned int * wm_ctr;                        // split-K arrival counters of this call (null: ik_wm_ctr)
    rfp_seg seg[RFP_MAX_SEG];
    int     tile_start[RFP_MAX_SEG + 1];   // first block of each segment (blocks = row tiles x ks)
    int     ks[RFP_MAX_SEG];               // K splits of each segment
    int     part0[RFP_MAX_SEG];            // first partial slot of each segment (ks > 1)
    int     ctr0[RFP_MAX_SEG];             // first counter of each segment (ks > 1)
    int     n_seg;
    int     n_tiles;                       // blocks
    int     mode;                          // 0: old kernel (ik_wm_tile_old, blocks of IK_WM_RT*16 rows); 1 / 2: v3 with RT = 4 / 8;
                                           // 3: old kernel with the f16 path for ML8 segments (IKF_GEMV_F16, needs the prologue)
    int     x16_off[RFP_MAX_SEG];          // mode 3: element offset of the segment's f16 x in ik_x16, -1: not converted
    int     x16_total;                     // mode 3: elements of ik_x16 in use (multiple of 4)
    int     ml8_rt4;                       // MLP path: ML8 segments in blocks of 4 row tiles (IKF_GEMV_ML8_RT4)
};

// mode 3 prologue: 4 x elements per lane, converted to f16 (RNE) into ik_x16. |x| > 65504 (and NaN) become f16 inf, which
// the GEMV detects and recomputes from fp32 x.
__device__ __forceinline__ void rfp_x16_body(const RfpWmmaArgs & a, int T, const rfp_vb & vb) {
    const size_t e = ((size_t) vb.x * blockDim.x + threadIdx.x) * 4;
    if (e >= (size_t) a.x16_total) return;
    int s = -1;
    #pragma unroll
    for (int i = 0; i < RFP_MAX_SEG; ++i)
        if (i < a.n_seg && a.x16_off[i] >= 0 && e >= (size_t) a.x16_off[i] &&
            e < (size_t) a.x16_off[i] + (size_t) T * a.seg[i].K) s = i;
    if (s < 0) return;
    const rfp_seg & sg = a.seg[s];
    const size_t loc = e - (size_t) a.x16_off[s];
    const int t = (int) (loc / sg.K), k = (int) (loc % sg.K);
    const float4 v = *reinterpret_cast<const float4 *>(sg.x + (size_t) t * sg.x_ld + k);   // aligned: x_ld, K % 4 == 0
    const float f[4] = { v.x, v.y, v.z, v.w };
    uint32_t b[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        // beyond the f16 range (and NaN): f16 inf with the sign. Below 65504 the RNE conversion is exact-range.
        const uint32_t inf16 = ((__float_as_uint(f[q]) >> 16) & 0x8000u) | 0x7c00u;
        b[q] = (fabsf(f[q]) <= 65504.0f) ? (uint32_t) ik_f16_bits(f[q]) : inf16;
    }
    uint2 o;
    o.x = b[0] | (b[1] << 16);
    o.y = b[2] | (b[3] << 16);
    *reinterpret_cast<uint2 *>(ik_x16 + e) = o;
}

// runner phase args of rfp_gemv_wmma_body (table + token count in one recorded struct)
struct rfp_gemv_wmma_args {
    RfpWmmaArgs a;
    int T;
};

// s_red: [wave][row][token column within a 16-token tile], row stride 17 (17 KB: the old kernel's 8 waves x 32 rows; v3 uses
// its first 8 wave x 16 rows). The NT = 2 struct also serves T <= 16 (the runner passes it).
template <int NT>
struct rfp_gemv_wmma_lds_nt {
    float s_red[RFP_GEMV_WAVES * IK_WM_RT * 16 * 17];
    int s_last;
};
using rfp_gemv_wmma_lds = rfp_gemv_wmma_lds_nt<2>;
static_assert(sizeof(rfp_gemv_wmma_lds) <= RFP_LDS_MAX, "rfp_gemv_wmma_lds does not fit");

// from rfp-gemv.cu rfp_gemv_wmma_kernel<NT> (256 threads). a and T stay separate: a by-reference table spills to scratch
// (584 B/lane on gfx1201), by value does not.
// returns true if this block wrote the final outputs of its tile (MODE 0 only; the other modes: always true)
template <int NT, int MODE, class L>
__device__ __forceinline__ bool rfp_gemv_wmma_body_nt(const RfpWmmaArgs a, int T, const rfp_vb & vb, L & s) {
    const int blk = vb.x;
    if (blk >= a.n_tiles) return false;
    int seg_i = 0;
    #pragma unroll
    for (int i = 1; i < RFP_MAX_SEG; ++i)
        if (i < a.n_seg && blk >= a.tile_start[i]) seg_i = i;
    rfp_seg sg = a.seg[0];
    int b0 = a.tile_start[0], ks = a.ks[0], part0 = a.part0[0], ctr0 = a.ctr0[0];
    #pragma unroll
    for (int i = 1; i < RFP_MAX_SEG; ++i)
        if (i == seg_i) { sg = a.seg[i]; b0 = a.tile_start[i]; ks = a.ks[i]; part0 = a.part0[i]; ctr0 = a.ctr0[i]; }
    const int local = blk - b0, bt = local / ks, kk = local % ks;
    const int pb = part0 + bt * ks, cb = ctr0 + bt;
    const bool ml8 = sg.wtype == RFP_W_ML8;
    float * const wp = a.wm_part ? a.wm_part : ik_wm_part;
    unsigned int * const wc = a.wm_ctr ? a.wm_ctr : ik_wm_ctr;
    // MODE is a compile-time kernel variant (rfp-gemv.cu): each variant only instantiates its own tile body
    if constexpr (MODE == 0) {
        if (ml8) return ik_wm_tile_old<true, NT>(sg, bt, T, threadIdx.x, s.s_red, kk, ks, pb, cb, s.s_last, nullptr, false, wp, wc);
        else     return ik_wm_tile_old<false, NT>(sg, bt, T, threadIdx.x, s.s_red, kk, ks, pb, cb, s.s_last, nullptr, false, wp, wc);
    } else if constexpr (MODE == 3) {
        // IKF_GEMV_F16: ML8 segments take the f16 path (per sub-step fallback to fp32 x on overflow), bf16 segments unchanged
        if (ml8) {
            return ik_wm_tile_old<true, NT, true>(sg, bt, T, threadIdx.x, s.s_red, kk, ks, pb, cb, s.s_last,
                                                  a.x16_off[seg_i] >= 0 ? ik_x16 + a.x16_off[seg_i] : nullptr,
                                                  a.x16_off[seg_i] >= 0, wp, wc);
        } else {
            return ik_wm_tile_old<false, NT>(sg, bt, T, threadIdx.x, s.s_red, kk, ks, pb, cb, s.s_last, nullptr, false, wp, wc);
        }
    } else if constexpr (MODE == 1) {
        if (ml8) ik_wm_tile_v3<true, NT, 4, 2>(sg, bt, T, threadIdx.x, s.s_red, kk, ks, pb, cb, s.s_last, wp, wc);
        else     ik_wm_tile_v3<false, NT, 4, 1>(sg, bt, T, threadIdx.x, s.s_red, kk, ks, pb, cb, s.s_last, wp, wc);
    } else {
        // RT = 8 accumulators (NT x 8 x 8 f32) fit the VGPR budget only at NT = 1
        static_assert(NT == 1, "v3 RT = 8 is instantiated for T <= 16 only");
        if (ml8) ik_wm_tile_v3<true, NT, 8, 1>(sg, bt, T, threadIdx.x, s.s_red, kk, ks, pb, cb, s.s_last, wp, wc);
        else     ik_wm_tile_v3<false, NT, 8, 1>(sg, bt, T, threadIdx.x, s.s_red, kk, ks, pb, cb, s.s_last, wp, wc);
    }
    return true;
}

// runner entry (ik-runner.cu): T <= 16 uses the one-tile body, 16 < T <= 32 the two-tile body. The runner's LDS is
// sizeof(rfp_gemv_wmma_lds) for both (rfp-gemv.cu). The runner kernel is one kernel, so all variants it dispatches
// count toward its VGPR.
__device__ __forceinline__ void rfp_gemv_wmma_body(const RfpWmmaArgs a, int T, const rfp_vb & vb,
                                                   rfp_gemv_wmma_lds & s) {
    if (T <= 16) {
        if (a.mode == 2)      rfp_gemv_wmma_body_nt<1, 2>(a, T, vb, s);
        else if (a.mode == 1) rfp_gemv_wmma_body_nt<1, 1>(a, T, vb, s);
        else                  rfp_gemv_wmma_body_nt<1, 0>(a, T, vb, s);
    } else {
        if (a.mode == 0) rfp_gemv_wmma_body_nt<2, 0>(a, T, vb, s);
        else             rfp_gemv_wmma_body_nt<2, 1>(a, T, vb, s);
    }
}

} // namespace
