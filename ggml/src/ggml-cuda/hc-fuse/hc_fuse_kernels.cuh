// hc_fuse_kernels.cuh -- self-contained HIP/CUDA kernels for the hyper-connection read split
// (GGML_OP_HC_READ_DOWN, GGML_OP_HC_READ_MIX). No ggml types: this header is reusable from any
// runtime that provides the HIP or CUDA runtime API. Semantics: ggml/src/ggml-cpu/ops.cpp
// (hc_read_down_f32 / hc_read_mix_f32), which is the reference.
//
// Weight layouts consumed (both produced by MT_ML8_FP8_RADIANCE, see ml8fp8_radiance.h):
//   fragment plane (frag_row64): W[N][K] e4m3 in radiance fragment order, Np x Kp bytes, with
//     bf16 block scales ws[(row/128) * (Kp/128) + k/128]. Byte of (row, k) lives at
//     ((rt*KS + ks)*32 + lane)*32 + t*8 + j, rt = row/16, KS = Kp/64, ks = k/64,
//     lane = (row%16) + 16*((k%16)/8), t = (k%64)/16, j = k%8   (r4d_fp8_frag.h).
//   raw ML8_FP8 (raw_row64): canonical ggml blocks, per row K/32 blocks of {fp16 d, 32 x e4m3}.
//     Used for the N < 16 inject weight, which the radiance path never packs.
// Scalar kernels (hc_read_*_kernel): f32 activations, f32 weights in registers. Reference.
// WMMA kernels (hc_read_*_wmma_kernel, gfx12): xn in bf16, weights decoded to bf16, f32 accumulate.
//
// Launch contract (see hc-fuse.cu): scalar blockDim = kThreads, grid = ceil(T / kTok);
// WMMA blockDim = kWmmaThreads, grid = ceil(T / kTokW).
#pragma once

#include <cstdint>
#include "hc_packed.cuh"

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

namespace hc_fuse {

constexpr int kThreads = 256;   // block size; the block reductions need a power of two
constexpr int kTok     = 8;     // tokens per block
constexpr int kMaxHc   = 16;    // streams supported (block rstd buffer)
constexpr int kMaxLr   = 512;   // down / mix rank supported (LDS staging of d)
constexpr int kSB      = 64;    // K superblock: 4 fragments of 16 k
constexpr int kTile    = 1024;  // bytes per (16 row x 64 k) fragment tile

__device__ __forceinline__ float e4m3_to_f32(uint32_t b) {
    const uint32_t sign = (b & 0x80u) << 24;
    const uint32_t ex   = (b >> 3) & 0x0Fu;
    const uint32_t mn   = b & 0x07u;
    if (ex == 0x0Fu && mn == 0x07u) return __uint_as_float(0x7fc00000u);   // NaN (OCP E4M3FN)
    const float nrm = __uint_as_float(((ex + 120u) << 23) | (mn << 20));
    const float sub = (float) mn * (1.0f / 512.0f);                       // subnormal: mn * 2^-9
    return __uint_as_float(__float_as_uint(ex ? nrm : sub) | sign);
}

__device__ __forceinline__ float bf16_to_f32(uint32_t h) {
    return __uint_as_float((h & 0xFFFFu) << 16);
}

__device__ __forceinline__ float f16_to_f32(uint32_t h) {
    const uint32_t sgn = (h & 0x8000u) << 16;
    const uint32_t e   = (h >> 10) & 0x1Fu;
    const uint32_t m   = h & 0x3FFu;
    float r;
    if (e == 0)       r = (float) m * 5.9604644775390625e-8f;   // m * 2^-24
    else if (e == 31) r = m ? __uint_as_float(0x7fc00000u) : __uint_as_float(0x7f800000u);
    else              r = __uint_as_float(((e + 112u) << 23) | (m << 13));
    return __uint_as_float(__float_as_uint(r) | sgn);
}

// fp8_quant_rot_f32_to_e4m3: verbatim device port of ml8.cu (quantize_row_f8_e4m3_ref rounding, RNE).
static __device__ __forceinline__ uint8_t fp8_quant_rot_f32_to_e4m3(float xv) {
    uint32_t bits;
    memcpy(&bits, &xv, 4);
    const uint32_t sign  = (bits >> 31) & 1u;
    const uint32_t exp_b = (bits >> 23) & 0xFFu;
    const uint32_t mant  = bits & 0x7FFFFFu;

    // NaN or Inf input → e4m3 NaN (S.1111.111).
    if (exp_b == 0xFFu) {
        return (uint8_t)((sign << 7) | 0x7Fu);
    }
    // Zero (and fp32 subnormals, which underflow to e4m3 zero).
    if (exp_b == 0) {
        return (uint8_t)(sign << 7);
    }

    const int32_t e_un = (int32_t) exp_b - 127;

    // Saturate to ±448 = e=15, m=6.
    if (e_un >= 9 || (e_un == 8 && mant >= 0x600000u)) {
        return (uint8_t)((sign << 7) | (0xFu << 3) | 0x6u);
    }

    if (e_un >= -6) {
        const uint32_t e_e4m3 = (uint32_t)(e_un + 7);
        const uint32_t guard  = (mant >> 19) & 1u;
        const uint32_t sticky = (mant & ((1u << 19) - 1)) != 0 ? 1u : 0u;
        const uint32_t lsb    = (mant >> 20) & 1u;
        uint32_t       m_e4m3 = (mant >> 20) & 0x7u;
        if (guard && (sticky || lsb)) m_e4m3 += 1;
        uint32_t e_out = e_e4m3;
        if (m_e4m3 == 8) {
            m_e4m3 = 0;
            e_out += 1;
            // Same rollover rule as the CPU reference (see comment
            // above) -- deliberately NOT the `> 15` fix ml8_fp32_to_e4m3 uses.
            if (e_out > 15) {
                return (uint8_t)((sign << 7) | (0xFu << 3) | 0x6u);
            }
        }
        if (e_out == 15 && m_e4m3 == 7) m_e4m3 = 6;
        return (uint8_t)((sign << 7) | (e_out << 3) | m_e4m3);
    }

    // Subnormal e4m3: |x| < 2^-6. m = round(|x| * 2^9) ∈ {0..7}.
    const int32_t shift = 23 - (e_un + 9);
    if (shift > 31) {
        return (uint8_t)(sign << 7);
    }
    const uint32_t implicit = (1u << 23) | mant;
    const uint32_t guard    = (implicit >> (shift - 1)) & 1u;
    const uint32_t sticky   = (implicit & ((1u << (shift - 1)) - 1)) != 0 ? 1u : 0u;
    uint32_t       m_e4m3   = implicit >> shift;
    const uint32_t lsb      = m_e4m3 & 1u;
    if (guard && (sticky || lsb)) m_e4m3 += 1;
    if (m_e4m3 >= 8) {
        return (uint8_t)((sign << 7) | (1u << 3));
    }
    return (uint8_t)((sign << 7) | m_e4m3);
}

// Activation quant of the default ML8_FP8 path (G=32, GGML_OP_FP8_QUANT_ROT kind NONE): per 32-wide group
// scale = max(amax / 448, 1e-12), q = e4m3_rne(v * (1/scale)). The dot uses the unscaled e4m3 value and the
// group scale is applied after the group sum (see the scalar kernels).
// s_xs layout [kTok][kSB] (k = ks*kSB + kk, groups b = kk/32). Contains __syncthreads().
__device__ void quant_xs_groups(float * s_xs, float * s_asc, float * s_inv) {
    if ((int) threadIdx.x < kTok * 2) {
        const int tb = (int) threadIdx.x >> 1, b = (int) threadIdx.x & 1;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(s_xs[tb * kSB + b * 32 + j]));
        const float scale = fmaxf(amax / 448.0f, 1e-12f);
        s_asc[threadIdx.x] = scale;
        s_inv[threadIdx.x] = 1.0f / scale;
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < kTok * kSB; idx += kThreads) {
        const int tb = idx / kSB, kk = idx % kSB, b = kk / 32;
        s_xs[idx] = e4m3_to_f32(fp8_quant_rot_f32_to_e4m3(s_xs[idx] * s_inv[tb * 2 + b]));
    }
    __syncthreads();
}

// Same for the mix input s_d [kTok][lr] (groups of 32 along lr, G = lr/32 per token). Contains __syncthreads().
__device__ void quant_d_groups(float * s_d, float * s_asc, float * s_inv, int nt, int lr) {
    const int G = lr / 32;
    for (int t = threadIdx.x; t < nt * G; t += kThreads) {
        const int tb = t / G, g = t - tb * G;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(s_d[tb * lr + g * 32 + j]));
        const float scale = fmaxf(amax / 448.0f, 1e-12f);
        s_asc[t] = scale;
        s_inv[t] = 1.0f / scale;
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < nt * lr; idx += kThreads) {
        const int tb = idx / lr, j = idx - tb * lr;
        s_d[idx] = e4m3_to_f32(fp8_quant_rot_f32_to_e4m3(s_d[idx] * s_inv[tb * G + j / 32]));
    }
    __syncthreads();
}

// w[kk] = W[row][ks*64 + kk] for kk < 64, from a radiance fragment plane (see header comment).
// Two 32-byte lane segments per row (lane r16 and lane r16+16), four 8-byte fragments each.
__device__ __forceinline__ void frag_row64(const uint8_t * __restrict__ wq, const uint16_t * __restrict__ ws,
                                           int row, int ks, int Kp, float (&w)[kSB]) {
    const int      ksuper = Kp / kSB;
    const uint8_t* tile   = wq + ((size_t) (row >> 4) * (size_t) ksuper + (size_t) ks) * kTile;
    const int      r16    = row & 15;
    const float    sb     = bf16_to_f32(ws[(size_t) (row >> 7) * (size_t) (Kp >> 7) + (size_t) (ks >> 1)]);
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint2 v = *reinterpret_cast<const uint2 *>(tile + (r16 + 16 * kh) * 32 + t * 8);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t byte = j < 4 ? ((v.x >> (8 * j)) & 0xFFu) : ((v.y >> (8 * (j - 4))) & 0xFFu);
                w[t * 16 + kh * 8 + j] = e4m3_to_f32(byte) * sb;
            }
        }
    }
}

// w[kk] = W[row][ks*64 + kk] from raw ML8_FP8 blocks; row_base points at this row's first block.
__device__ __forceinline__ void raw_row64(const uint8_t * __restrict__ row_base, int K, int ks, float (&w)[kSB]) {
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const int blk = ks * 2 + b;
#pragma unroll
        for (int j = 0; j < 32; ++j) w[b * 32 + j] = 0.0f;
        if (blk * 32 < K) {
            const uint8_t * p = row_base + (size_t) blk * 34;
            const float d = f16_to_f32((uint32_t) p[0] | ((uint32_t) p[1] << 8));
#pragma unroll
            for (int j = 0; j < 32; ++j) w[b * 32 + j] = e4m3_to_f32(p[2 + j]) * d;
        }
    }
}

// Weight view for one ggml ML8_FP8 weight [K = ne[0], N = ne[1]].
//   mode 0: canonical blocks, row r at p + r*row_stride (raw_row64)
//   mode 1: trfeed-packed in place (hc_packed.cuh), read directly: no readback, no sync
//   mode 2: radiance fp8a8 plane (frag_row64, uses the wq/ws arguments; WP_HC_FUSE_PLANE only)
struct wview {
    const uint8_t * p;
    int64_t         row_stride;
    int             mode;
    int             K;
    int             N;
};

// w[kk] = W[row][ks*64 + kk] from the trfeed-packed layout: logical (k, n=row) at packed_e4m3_off(k, n, N/16),
// block scale fp16 at p + K*N + ((k/32)*N + row)*2. Same value as canonical (e4m3 * fp16 scale), f32 multiply.
__device__ __forceinline__ void packed_row64(const uint8_t * __restrict__ p, int K, int N, int row, int ks,
                                             float (&w)[kSB]) {
    const int NT = N >> 4;
    const uint8_t * scl = p + (int64_t) K * N;
#pragma unroll
    for (int kk = 0; kk < kSB; ++kk) {
        const int k = ks * kSB + kk;
        float v = 0.0f;
        if (k < K) {
            const float e = e4m3_to_f32(p[packed_e4m3_off(k, row, NT)]);
            const int64_t so = ((int64_t) (k >> 5) * N + row) * 2;
            const float d = f16_to_f32((uint32_t) scl[so] | ((uint32_t) scl[so + 1] << 8));
            v = e * d;
        }
        w[kk] = v;
    }
}

// Dispatch on the view mode for modes 0 and 1 (mode 2 is handled by the callers with frag_row64).
__device__ __forceinline__ void wview_row64(const wview & v, int row, int ks, float (&w)[kSB]) {
    if (v.mode == 1) {
        packed_row64(v.p, v.K, v.N, row, ks, w);
    } else {
        raw_row64(v.p + (int64_t) row * v.row_stride, v.K, ks, w);
    }
}

// s_rstd[tb*hc + s] = 1 / sqrt(mean_i res[t0+tb][s][i]^2 + eps) for the nt tokens of this block.
// Block-wide reduction, one (token, stream) pair at a time. Contains __syncthreads().
__device__ void block_rstd(const char * __restrict__ res, int64_t nb1, int64_t nb2, int n, int hc,
                           int t0, int nt, float eps, float * s_rstd, float * s_red) {
    for (int p = 0; p < nt * hc; ++p) {
        const int tb = p / hc, s = p - tb * hc;
        const char * xs = res + (int64_t) (t0 + tb) * nb2 + (int64_t) s * nb1;
        float part = 0.0f;
        for (int i = threadIdx.x; i < n; i += kThreads) {
            const float v = *reinterpret_cast<const float *>(xs + (int64_t) i * 4);
            part += v * v;
        }
        s_red[threadIdx.x] = part;
        __syncthreads();
        for (int st = kThreads / 2; st > 0; st >>= 1) {
            if ((int) threadIdx.x < st) s_red[threadIdx.x] += s_red[threadIdx.x + st];
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            s_rstd[p] = rsqrtf(s_red[0] / (float) n + eps);  // same as ggml rms_norm (norm.cu: rsqrtf(mean + eps))
        }
        __syncthreads();
    }
}

// xs[tb*64 + kk] = xn[tb][k], k = ks*64 + kk, xn[k] = norm_w[i + s*nw_s] * res[t][s][i] * rstd[tb][s],
// where k = s*n + i. Zero for k >= K and tb >= nt. Caller must __syncthreads() before reading xs.
__device__ __forceinline__ void stage_xn(const char * __restrict__ res, int64_t nb1, int64_t nb2,
                                         const float * __restrict__ norm_w, int64_t nw_s, int n, int hc, int K,
                                         int t0, int nt, const float * s_rstd, int ks, float * xs) {
    for (int idx = threadIdx.x; idx < kTok * kSB; idx += kThreads) {
        const int tb = idx / kSB, kk = idx - (idx / kSB) * kSB;
        const int k  = ks * kSB + kk;
        float v = 0.0f;
        if (tb < nt && k < K) {
            const int s = k / n, i = k - (k / n) * n;
            const float x = *reinterpret_cast<const float *>(res + (int64_t) (t0 + tb) * nb2 +
                                                              (int64_t) s * nb1 + (int64_t) i * 4);
            v = (x * s_rstd[tb * hc + s]) * norm_w[(int64_t) i + (int64_t) s * nw_s];
        }
        xs[idx] = v;
    }
}

// dst[t][o] for o in [0, O), O = lr + hc:
//   o < lr : silu( (1/hc) * sum_k W_down[o][k] xn[k] )            (W_down: fragment plane, N = lr)
//   o >= lr: (1/hc) * sum_k W_inj[o-lr][k] xn[k]                    (W_inj: raw ML8_FP8, N = hc)
__global__ void __launch_bounds__(kThreads)
hc_read_down_kernel(const char * __restrict__ res, int64_t nb1, int64_t nb2,
                    const float * __restrict__ norm_w, int64_t nw_s, int n, int hc, int K, int T, float eps,
                    const uint8_t * __restrict__ wq_d, const uint16_t * __restrict__ ws_d, int lr, int Kp_d,
                    wview wi, int O, float inv_hc, int inj_act, wview wd,
                    float * __restrict__ dst) {
    __shared__ float s_xs[kTok * kSB];
    __shared__ float s_rstd[kTok * kMaxHc];
    __shared__ float s_red[kThreads];
    __shared__ float s_asc[kTok * 2];
    __shared__ float s_inv[kTok * 2];

    const int t0 = blockIdx.x * kTok;
    const int nt = T - t0 < kTok ? T - t0 : kTok;
    block_rstd(res, nb1, nb2, n, hc, t0, nt, eps, s_rstd, s_red);

    const int o0 = threadIdx.x, o1 = threadIdx.x + kThreads;
    float acc[2][kTok];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int tb = 0; tb < kTok; ++tb) acc[r][tb] = 0.0f;

    const int KSB = (K + kSB - 1) / kSB;
    for (int ks = 0; ks < KSB; ++ks) {
        stage_xn(res, nb1, nb2, norm_w, nw_s, n, hc, K, t0, nt, s_rstd, ks, s_xs);
        __syncthreads();
        quant_xs_groups(s_xs, s_asc, s_inv);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int o = r == 0 ? o0 : o1;
            if (o >= O) continue;
            float w[kSB];
            if (o < lr) {
                if (wd.mode == 2) {
                    frag_row64(wq_d, ws_d, o, ks, Kp_d, w);
                } else {
                    wview_row64(wd, o, ks, w);
                }
            } else {
                wview_row64(wi, o - lr, ks, w);
            }
#pragma unroll
            for (int tb = 0; tb < kTok; ++tb) {
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    float gs = 0.0f;
#pragma unroll
                    for (int kk = 0; kk < 32; ++kk) gs += w[b * 32 + kk] * s_xs[tb * kSB + b * 32 + kk];
                    acc[r][tb] += gs * s_asc[tb * 2 + b];
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int o = r == 0 ? o0 : o1;
        if (o >= O) continue;
        for (int tb = 0; tb < nt; ++tb) {
            float v = acc[r][tb] * inv_hc;
            if (o < lr) v = v / (1.0f + expf(-v));
            else if (inj_act) v = 2.0f / (1.0f + expf(-v));
            dst[(int64_t) (t0 + tb) * O + o] = v;
        }
    }
}

// dst[t][i] = (1/hc) * sum_s sigmoid( sum_j W_up[s*n+i][j] d[t][j] ) * xn[t][s*n+i],
// d = down[t][0:lr] (already silu'd). W_up: fragment plane, N = n*hc rows, K = lr.
__global__ void __launch_bounds__(kThreads)
hc_read_mix_kernel(const float * __restrict__ down, int O_d, const char * __restrict__ res, int64_t nb1,
                   int64_t nb2, const float * __restrict__ norm_w, int64_t nw_s, int n, int hc, int lr, int T,
                   float eps, float inv_hc, const uint8_t * __restrict__ wq_u, const uint16_t * __restrict__ ws_u,
                   int Kp_u, wview wu, float * __restrict__ dst) {
    __shared__ float s_d[kTok * kMaxLr];
    __shared__ float s_rstd[kTok * kMaxHc];
    __shared__ float s_red[kThreads];
    __shared__ float s_asc[kTok * (kMaxLr / 32)];
    __shared__ float s_inv[kTok * (kMaxLr / 32)];

    const int t0 = blockIdx.x * kTok;
    const int nt = T - t0 < kTok ? T - t0 : kTok;
    for (int idx = threadIdx.x; idx < nt * lr; idx += kThreads) {
        const int tb = idx / lr, j = idx - (idx / lr) * lr;
        s_d[tb * lr + j] = down[(int64_t) (t0 + tb) * O_d + j];
    }
    __syncthreads();
    quant_d_groups(s_d, s_asc, s_inv, nt, lr);
    block_rstd(res, nb1, nb2, n, hc, t0, nt, eps, s_rstd, s_red);

    const int KSB = (lr + kSB - 1) / kSB;
    const int G   = lr / 32;
    for (int i = threadIdx.x; i < n; i += kThreads) {
        float mix[kTok];
#pragma unroll
        for (int tb = 0; tb < kTok; ++tb) mix[tb] = 0.0f;

        for (int s = 0; s < hc; ++s) {
            const int k = s * n + i;
            float g[kTok];
#pragma unroll
            for (int tb = 0; tb < kTok; ++tb) g[tb] = 0.0f;

            for (int ks = 0; ks < KSB; ++ks) {
                float w[kSB];
                if (wu.mode == 2) {
                    frag_row64(wq_u, ws_u, k, ks, Kp_u, w);
                } else {
                    wview_row64(wu, k, ks, w);
                }
                for (int b = 0; b < 2; ++b) {
                    const int grp = ks * 2 + b;
                    if (grp >= G) break;
                    for (int tb = 0; tb < nt; ++tb) {
                        float gs = 0.0f;
#pragma unroll
                        for (int kk = 0; kk < 32; ++kk) gs += w[b * 32 + kk] * s_d[tb * lr + grp * 32 + kk];
                        g[tb] += gs * s_asc[tb * G + grp];
                    }
                }
            }

            const float nw = norm_w[(int64_t) i + (int64_t) s * nw_s];
            for (int tb = 0; tb < nt; ++tb) {
                const float sig = 1.0f / (1.0f + expf(-g[tb]));
                const float x   = *reinterpret_cast<const float *>(res + (int64_t) (t0 + tb) * nb2 +
                                                                    (int64_t) s * nb1 + (int64_t) i * 4);
                mix[tb] += sig * ((x * s_rstd[tb * hc + s]) * nw);
            }
        }

        for (int tb = 0; tb < nt; ++tb) {
            dst[(int64_t) (t0 + tb) * n + i] = inv_hc * mix[tb];
        }
    }
}

// ---- WMMA path (gfx12): bf16 activations x weights decoded from the fragment plane ---------------
//
// Same numerics as the scalar kernels: weights are exact e4m3 values, the bf16 block scale is
// applied to each 128-k chunk partial in f32, xn is rounded to bf16 once per token tile.
// Block = kWmmaThreads = 10 waves (wave32). A wave owns 16-row weight tiles (rt = wave + 10 * slot),
// so the 20 down tiles of lr = 320 split 2 per wave. Lane l: A row (l & 15), B token (l & 15),
// k half (l >> 4), slot j = k 8h + j. The fragment plane gives A in lane order; B is 16 bytes of LDS.
// Chunk c+1 (xn, inject weights, A fragments) is loaded while chunk c runs WMMA; xn and inject
// weights are double-buffered in LDS, one barrier per chunk.

typedef __bf16       bf16x8_t __attribute__((ext_vector_type(8)));
typedef float        f32x8_t  __attribute__((ext_vector_type(8)));
typedef float        f32x2_t  __attribute__((ext_vector_type(2)));
typedef unsigned int u32x4_t  __attribute__((ext_vector_type(4)));

constexpr int kWave        = 32;
constexpr int kWmmaThreads = 320;
constexpr int kNWave       = kWmmaThreads / kWave;   // 10 waves per block
constexpr int kTokW        = 64;                     // tokens per block (down and mix)
constexpr int kNTW         = kTokW / 16;             // token tiles (WMMA N)
constexpr int kSC          = 128;                    // k per chunk = radiance scale block
constexpr int kXP          = kSC + 8;                // LDS pitch of xn rows, bf16 elements
constexpr int kSlots       = 2;                      // 16-row tiles per wave in the down GEMM
constexpr int kWmmaLr      = 320;                    // rank limit of the WMMA path (kSlots * kNWave * 16)
constexpr int kDP          = 384 + 8;                // LDS pitch of d rows (mix), bf16 elements
constexpr int kInjPer      = (kTokW * kMaxHc + kWmmaThreads - 1) / kWmmaThreads;

__device__ __forceinline__ f32x8_t wmma_bf16(bf16x8_t a, bf16x8_t b, f32x8_t c) {
#if __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
    __builtin_trap();
    return c;
#endif
}

// Two e4m3 bytes of w (HI selects bytes 2, 3) as f32. Hardware cvt when present.
template <bool HI>
__device__ __forceinline__ f32x2_t e4m3_pair(uint32_t w) {
#if __has_builtin(__builtin_amdgcn_cvt_pk_f32_fp8)
    return __builtin_amdgcn_cvt_pk_f32_fp8(w, HI);
#else
    constexpr uint32_t s = HI ? 16u : 0u;
    f32x2_t r;
    r.x = e4m3_to_f32((w >> s) & 0xFFu);
    r.y = e4m3_to_f32((w >> (s + 8u)) & 0xFFu);
    return r;
#endif
}

// High halves of lo and hi. Exact for values that fit bf16 (e4m3 has 4 significant bits).
__device__ __forceinline__ uint32_t bf16_pair(float lo, float hi) {
    return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xFFFF0000u);
}

// One fragment (8 e4m3 bytes, lane order) -> 8 bf16 in k order.
__device__ __forceinline__ bf16x8_t fp8x8_to_bf16x8(uint2 v) {
    const f32x2_t a = e4m3_pair<false>(v.x), b = e4m3_pair<true>(v.x);
    const f32x2_t c = e4m3_pair<false>(v.y), d = e4m3_pair<true>(v.y);
    const u32x4_t o = { bf16_pair(a.x, a.y), bf16_pair(b.x, b.y), bf16_pair(c.x, c.y), bf16_pair(d.x, d.y) };
    return __builtin_bit_cast(bf16x8_t, o);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    return (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// Fragments of one 128-k chunk for a 16-row tile: f[sb][t] = fragment t of superblock 2c + sb.
struct wfrag { uint2 f[2][4]; };

__device__ __forceinline__ void load_chunk(const uint8_t * __restrict__ wq, int KS, int rt, int c, int lane,
                                           wfrag & w) {
#pragma unroll
    for (int sb = 0; sb < 2; ++sb) {
        const uint8_t * p = wq + ((size_t) rt * (size_t) KS + (size_t) (2 * c + sb)) * kTile + (size_t) lane * 32;
#pragma unroll
        for (int t = 0; t < 4; ++t) w.f[sb][t] = *reinterpret_cast<const uint2 *>(p + t * 8);
    }
}

// B operand: 8 bf16 at kof of token row tok (kof multiple of 8).
__device__ __forceinline__ bf16x8_t lds_b(const uint16_t * __restrict__ base, int pitch, int tok, int kof) {
    return __builtin_bit_cast(bf16x8_t, *reinterpret_cast<const u32x4_t *>(base + tok * pitch + kof));
}

// s_rstd[tb*hc + s] for the ntok tokens of this block, one wave per (token, stream) pair.
// Contains __syncthreads().
__device__ void rstd_waves(const char * __restrict__ res, int64_t nb1, int64_t nb2, int n, int hc, int t0,
                           int ntok, float eps, float * s_rstd) {
    const int wave = threadIdx.x / kWave, lane = threadIdx.x % kWave;
    for (int p = wave; p < ntok * hc; p += kNWave) {
        const int tb = p / hc, s = p - tb * hc;
        const char * xs = res + (int64_t) (t0 + tb) * nb2 + (int64_t) s * nb1;
        float part = 0.0f;
        for (int i = lane; i < n; i += kWave) {
            const float v = *reinterpret_cast<const float *>(xs + (int64_t) i * 4);
            part += v * v;
        }
#pragma unroll
        for (int m = kWave / 2; m > 0; m >>= 1) part += __shfl_xor(part, m, kWave);
        if (lane == 0) s_rstd[p] = 1.0f / sqrtf(part / (float) n + eps);
    }
    __syncthreads();
}

// s_xn[tb*kXP + kk] (bf16) = xn[t0+tb][c*kSC + kk]; zero for k >= K or tb >= ntok. No barrier.
__device__ __forceinline__ void stage_xn_bf16(const char * __restrict__ res, int64_t nb1, int64_t nb2,
                                              const float * __restrict__ norm_w, int64_t nw_s, int n, int hc,
                                              int K, int t0, int ntok, const float * s_rstd, int c,
                                              uint16_t * s_xn) {
    for (int idx = threadIdx.x; idx < kTokW * kSC; idx += kWmmaThreads) {
        const int tb = idx / kSC, kk = idx - tb * kSC;
        const int k  = c * kSC + kk;
        float v = 0.0f;
        if (tb < ntok && k < K) {
            const int s = k / n, i = k - s * n;
            const float x = *reinterpret_cast<const float *>(res + (int64_t) (t0 + tb) * nb2 +
                                                              (int64_t) s * nb1 + (int64_t) i * 4);
            v = (x * s_rstd[tb * hc + s]) * norm_w[(int64_t) i + (int64_t) s * nw_s];
        }
        s_xn[tb * kXP + kk] = f32_to_bf16(v);
    }
}

// s_wi[q*kSC + kk] = W_inj[q][c*kSC + kk] (raw ML8_FP8 blocks, zero for k >= K). No barrier.
__device__ __forceinline__ void stage_inj(const uint8_t * __restrict__ raw_i, int64_t stride, int K, int hc, int c,
                                          float * s_wi) {
    for (int idx = threadIdx.x; idx < hc * kSC; idx += kWmmaThreads) {
        const int q = idx / kSC, kk = idx - q * kSC;
        const int blk = c * (kSC / 32) + kk / 32;
        float w = 0.0f;
        if (blk * 32 < K) {
            const uint8_t * p = raw_i + (int64_t) q * stride + (int64_t) blk * 34;
            const float d = f16_to_f32((uint32_t) p[0] | ((uint32_t) p[1] << 8));
            w = e4m3_to_f32(p[2 + (kk & 31)]) * d;
        }
        s_wi[idx] = w;
    }
}

// Down GEMM + inject. Output layout as hc_read_down_kernel.
__global__ void __launch_bounds__(kWmmaThreads)
hc_read_down_wmma_kernel(const char * __restrict__ res, int64_t nb1, int64_t nb2,
                         const float * __restrict__ norm_w, int64_t nw_s, int n, int hc, int K, int T, float eps,
                         const uint8_t * __restrict__ wq, const uint16_t * __restrict__ ws, int lr, int Kp,
                         const uint8_t * __restrict__ raw_i, int64_t raw_i_row_stride, int O, float inv_hc, int inj_act,
                         float * __restrict__ dst) {
    __shared__ __attribute__((aligned(16))) uint16_t s_xn[2][kTokW * kXP];
    __shared__ float s_wi[2][kMaxHc * kSC];
    __shared__ float s_rstd[kTokW * kMaxHc];

    const int tid = threadIdx.x, wave = tid / kWave, lane = tid % kWave;
    const int cn = lane & 15, hh = lane >> 4;
    const int t0   = blockIdx.x * kTokW;
    const int ntok = T - t0 < kTokW ? T - t0 : kTokW;
    const int RT = lr / 16, KS = Kp / 64, NC = Kp / kSC;

    rstd_waves(res, nb1, nb2, n, hc, t0, ntok, eps, s_rstd);
    stage_xn_bf16(res, nb1, nb2, norm_w, nw_s, n, hc, K, t0, ntok, s_rstd, 0, s_xn[0]);
    stage_inj(raw_i, raw_i_row_stride, K, hc, 0, s_wi[0]);

    f32x8_t acc[kSlots][kNTW];
#pragma unroll
    for (int sl = 0; sl < kSlots; ++sl)
#pragma unroll
        for (int tn = 0; tn < kNTW; ++tn)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[sl][tn][j] = 0.0f;
    float inj[kInjPer];
#pragma unroll
    for (int r = 0; r < kInjPer; ++r) inj[r] = 0.0f;

    wfrag fc[kSlots], fn[kSlots];
#pragma unroll
    for (int sl = 0; sl < kSlots; ++sl) {
        const int rt = wave + kNWave * sl;
        if (rt < RT) load_chunk(wq, KS, rt, 0, lane, fc[sl]);
    }
    __syncthreads();

    for (int c = 0; c < NC; ++c) {
        const int cur = c & 1;
        if (c + 1 < NC) {
            stage_xn_bf16(res, nb1, nb2, norm_w, nw_s, n, hc, K, t0, ntok, s_rstd, c + 1, s_xn[cur ^ 1]);
            stage_inj(raw_i, raw_i_row_stride, K, hc, c + 1, s_wi[cur ^ 1]);
#pragma unroll
            for (int sl = 0; sl < kSlots; ++sl) {
                const int rt = wave + kNWave * sl;
                if (rt < RT) load_chunk(wq, KS, rt, c + 1, lane, fn[sl]);
            }
        }

        // Scalar inject, reads the chunk-c xn and weights.
#pragma unroll
        for (int r = 0; r < kInjPer; ++r) {
            const int idx = tid + r * kWmmaThreads;
            if (idx < ntok * hc) {
                const int tok = idx / hc, q = idx - tok * hc;
                const uint16_t * xr = s_xn[cur] + tok * kXP;
                const float * w = s_wi[cur] + q * kSC;
                float a = 0.0f;
                for (int kk = 0; kk < kSC; ++kk) a += w[kk] * bf16_to_f32(xr[kk]);
                inj[r] += a;
            }
        }

#pragma unroll
        for (int sl = 0; sl < kSlots; ++sl) {
            const int rt = wave + kNWave * sl;
            if (rt >= RT) continue;
            f32x8_t cacc[kNTW];
#pragma unroll
            for (int tn = 0; tn < kNTW; ++tn)
#pragma unroll
                for (int j = 0; j < 8; ++j) cacc[tn][j] = 0.0f;
#pragma unroll
            for (int sb = 0; sb < 2; ++sb)
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const bf16x8_t a = fp8x8_to_bf16x8(fc[sl].f[sb][t]);
#pragma unroll
                    for (int tn = 0; tn < kNTW; ++tn)
                        cacc[tn] = wmma_bf16(a, lds_b(s_xn[cur], kXP, tn * 16 + cn, sb * 64 + t * 16 + hh * 8),
                                             cacc[tn]);
                }
            const float sc = bf16_to_f32(ws[(size_t) (rt >> 3) * (size_t) (Kp >> 7) + (size_t) c]);
#pragma unroll
            for (int tn = 0; tn < kNTW; ++tn)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[sl][tn][j] += sc * cacc[tn][j];
        }

#pragma unroll
        for (int sl = 0; sl < kSlots; ++sl) fc[sl] = fn[sl];
        __syncthreads();
    }

#pragma unroll
    for (int sl = 0; sl < kSlots; ++sl) {
        const int rt = wave + kNWave * sl;
        if (rt >= RT) continue;
#pragma unroll
        for (int tn = 0; tn < kNTW; ++tn) {
            const int tok = tn * 16 + cn;
            if (tok >= ntok) continue;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int o = rt * 16 + hh * 8 + j;
                float v = acc[sl][tn][j] * inv_hc;
                v = v / (1.0f + expf(-v));
                dst[(int64_t) (t0 + tok) * O + o] = v;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kInjPer; ++r) {
        const int idx = tid + r * kWmmaThreads;
        if (idx < ntok * hc) {
            const int tok = idx / hc, q = idx - tok * hc;
            const float v = inj[r] * inv_hc;
            dst[(int64_t) (t0 + tok) * O + lr + q] = inj_act ? 2.0f / (1.0f + expf(-v)) : v;
        }
    }
}

// Up GEMM + sigmoid gate. One 16-wide i tile over all hc streams per wave item. Output layout as
// hc_read_mix_kernel. Requires n % 16 == 0 (checked by the adapter).
__global__ void __launch_bounds__(kWmmaThreads)
hc_read_mix_wmma_kernel(const float * __restrict__ down, int O_d, const char * __restrict__ res, int64_t nb1,
                        int64_t nb2, const float * __restrict__ norm_w, int64_t nw_s, int n, int hc, int lr, int T,
                        float eps, float inv_hc, const uint8_t * __restrict__ wq, const uint16_t * __restrict__ ws,
                        int Kp, float * __restrict__ dst) {
    __shared__ __attribute__((aligned(16))) uint16_t s_d[kTokW * kDP];
    __shared__ float s_rstd[kTokW * kMaxHc];

    const int tid = threadIdx.x, wave = tid / kWave, lane = tid % kWave;
    const int cn = lane & 15, hh = lane >> 4;
    const int t0   = blockIdx.x * kTokW;
    const int ntok = T - t0 < kTokW ? T - t0 : kTokW;
    const int KS = Kp / 64, NC = Kp / kSC, NI = n / 16, NQ = hc * NC;

    rstd_waves(res, nb1, nb2, n, hc, t0, ntok, eps, s_rstd);

    for (int idx = tid; idx < kTokW * Kp; idx += kWmmaThreads) {
        const int tb = idx / Kp, j = idx - tb * Kp;
        const float v = (tb < ntok && j < lr) ? down[(int64_t) (t0 + tb) * O_d + j] : 0.0f;
        s_d[tb * kDP + j] = f32_to_bf16(v);
    }
    __syncthreads();

    for (int it = wave; it < NI; it += kNWave) {
        f32x8_t mix[kNTW];
#pragma unroll
        for (int tn = 0; tn < kNTW; ++tn)
#pragma unroll
            for (int j = 0; j < 8; ++j) mix[tn][j] = 0.0f;

        // q = s * NC + c enumerates the (stream, chunk) pairs of this i tile.
        wfrag fc, fn;
        load_chunk(wq, KS, it, 0, lane, fc);   // rt = s*NI + it with s = 0
        f32x8_t tot[kNTW];
        for (int q = 0; q < NQ; ++q) {
            const int s = q / NC, c = q - s * NC;
            const int rt = s * NI + it;
            if (q + 1 < NQ) {
                const int qn = q + 1, sn = qn / NC, cnx = qn - sn * NC;
                load_chunk(wq, KS, sn * NI + it, cnx, lane, fn);
            }
            if (c == 0) {
#pragma unroll
                for (int tn = 0; tn < kNTW; ++tn)
#pragma unroll
                    for (int j = 0; j < 8; ++j) tot[tn][j] = 0.0f;
            }

            f32x8_t cacc[kNTW];
#pragma unroll
            for (int tn = 0; tn < kNTW; ++tn)
#pragma unroll
                for (int j = 0; j < 8; ++j) cacc[tn][j] = 0.0f;
#pragma unroll
            for (int sb = 0; sb < 2; ++sb)
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const bf16x8_t a = fp8x8_to_bf16x8(fc.f[sb][t]);
#pragma unroll
                    for (int tn = 0; tn < kNTW; ++tn)
                        cacc[tn] = wmma_bf16(a, lds_b(s_d, kDP, tn * 16 + cn, c * kSC + sb * 64 + t * 16 + hh * 8),
                                             cacc[tn]);
                }
            const float sc = bf16_to_f32(ws[(size_t) (rt >> 3) * (size_t) (Kp >> 7) + (size_t) c]);
#pragma unroll
            for (int tn = 0; tn < kNTW; ++tn)
#pragma unroll
                for (int j = 0; j < 8; ++j) tot[tn][j] += sc * cacc[tn][j];

            if (c == NC - 1) {
                const int i0 = it * 16 + hh * 8;
#pragma unroll
                for (int tn = 0; tn < kNTW; ++tn) {
                    const int tok = tn * 16 + cn;
                    if (tok >= ntok) continue;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int i = i0 + j;
                        const float x = *reinterpret_cast<const float *>(res + (int64_t) (t0 + tok) * nb2 +
                                                                          (int64_t) s * nb1 + (int64_t) i * 4);
                        const float xn = (x * s_rstd[tok * hc + s]) * norm_w[(int64_t) i + (int64_t) s * nw_s];
                        const float sig = 1.0f / (1.0f + expf(-tot[tn][j]));
                        mix[tn][j] += sig * xn;
                    }
                }
            }
            fc = fn;
        }

#pragma unroll
        for (int tn = 0; tn < kNTW; ++tn) {
            const int tok = tn * 16 + cn;
            if (tok >= ntok) continue;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                dst[(int64_t) (t0 + tok) * n + it * 16 + hh * 8 + j] = inv_hc * mix[tn][j];
        }
    }
}

}  // namespace hc_fuse
