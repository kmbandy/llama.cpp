// ml8fp8_radiance.hip -- adapter kernels and launch glue between ML8_FP8 weights /
// GGML_OP_FP8_QUANT_ROT(G=32, NONE) activations and radiance's fp8a8 tiled GEMM.
// See ml8fp8_radiance.h for the contract. Only the three entry points and the
// small repack/cast/widen kernels here are ours; r4d_gemm_fp8a8_tiled and
// r4d_quant_act_fp8 are vendored verbatim (r4d_gemm_fp8a8.hip, r4d_quant_act_fp8.hip).
//
// Repack contract (ML8_FP8 RDNA4 trfeed layout, see rdna4_preshuffle_b_ml8fp8 in
// gemm_blockscale.hip and bs_trperm there):
//   logical B[k][n] = W[n][k] lives at  (kt*NT + nt)*256 + bs_trperm(L, s)
//     kt = k/16, nt = n/16, NT = N/16, kl = k%16, nl = n%16,
//     L  = nl | (((kl>>3)&1)<<4), s = kl&7
//     bs_trperm(L,s) = base + (s&3)*8 + ((s>>2)&1)*64,
//     base = (L&7) + ((L>>3)&1)*32 + ((L>>4)&1)*128
//   scale of (n, k) = fp16 s16[(k/32)*N + n]
// Radiance fragment order (r4d_fp8_frag.h, layout writer r4d_fp8_layout.cpp):
//   byte at plane index  ((rt*KS + ks)*32 + lane)*32 + t*8 + j  holds W[row][k] with
//     rt = row/16, KS = Kp/64, ks = k/64, lane = (row%16) + 16*((k%16)/8),
//     t = (k%64)/16, j = k%8.
// The kernel below walks the plane index and gathers the matching source byte.
//
// Padding (K % 128 != 0 or N % 128 != 0): radiance's planes are Kp x Np with Kp = roundup(K,128),
// Np = roundup(N,128). Pad weight bytes (row >= N or k >= K) are e4m3 zero; pad block scales
// take the max over the real 32-groups only (a missing group contributes 0); the activation
// pad bytes (k >= K) are e4m3 zero, and a 128-block whose 32-groups are partly padded takes
// the max of its real groups; the GEMM's bf16 output is sliced back to N columns on the way
// to f32. For K % 128 == 0 and N % 128 == 0 every pad term is empty and the code paths
// reduce to the unpadded adapter exactly.
#include <hip/hip_runtime.h>
#include "../xgate.cuh"
#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <signal.h>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>
#include "ml8fp8_radiance.h"
#include "r4d.h"
#include "r4d_fp8_wmma.h"   // r4d_fp8::e4m3 (hardware E4M3 -> f32 decode)

namespace {

constexpr int kThreads = 256;
constexpr int kBlk = 128;  // radiance's R4D_FP8_BLOCK: weight block and activation group

__host__ __device__ __forceinline__ int round_up_blk(int n) { return (n + kBlk - 1) / kBlk * kBlk; }

__device__ __forceinline__ float f16_bits_to_f32(uint32_t h) {
    const uint32_t sgn = (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    float r;
    if (e == 0) {
        r = (float) m * 5.9604644775390625e-8f;   // m * 2^-24, exact (subnormal)
    } else if (e == 31) {
        r = m ? __uint_as_float(0x7fc00000u) : __uint_as_float(0x7f800000u);
    } else {
        r = __uint_as_float(((e + 112u) << 23) | (m << 13));
    }
    return __uint_as_float(__float_as_uint(r) | sgn);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40u);  // NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

__device__ __forceinline__ float bf16_bits_to_f32(uint32_t h) {
    return __uint_as_float(h << 16);
}

// f32 -> E4M3 with round-to-nearest-even. Clamp to +-448 first: the hardware
// conversion returns NaN out of range instead of saturating (same as radiance's
// quantiser, r4d_quant_act_fp8.hip).
__device__ __forceinline__ uint8_t f32_to_e4m3(float v) {
    v = fminf(fmaxf(v, -448.0f), 448.0f);
    return (uint8_t) (__builtin_amdgcn_cvt_pk_fp8_f32(v, 0.0f, 0, false) & 0xFF);
}

// One block per (128-K block kb, 128-row block rb). The block scale is the max of
// the 512 covered 32-wide scales (4 groups x 128 rows), stored as bf16 (RNE). Groups
// and rows beyond K/32 and N are padding and contribute nothing to the max.
// An all-zero block gets scale 1.0 (radiance's convention).
__global__ void __launch_bounds__(kThreads)
ml8fp8_rad_block_scale_kernel(const uint16_t * __restrict__ s16, int N, int K, int Kp,
                              uint16_t * __restrict__ ws) {
    __shared__ float red[kThreads];
    const int kb = blockIdx.x, rb = blockIdx.y;
    const int ng = K / 32;
    float m = 0.0f;
    for (int i = threadIdx.x; i < kBlk * 4; i += kThreads) {
        const int row = rb * kBlk + i / 4;
        const int g = kb * 4 + (i % 4);
        if (row < N && g < ng) {
            m = fmaxf(m, f16_bits_to_f32(s16[(size_t) g * N + row]));
        }
    }
    red[threadIdx.x] = m;
    __syncthreads();
    for (int st = kThreads / 2; st > 0; st >>= 1) {
        if ((int) threadIdx.x < st) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + st]);
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const float mx = red[0];
        ws[(size_t) rb * (Kp / kBlk) + kb] = mx > 0.0f ? f32_to_bf16_rne(mx) : (uint16_t) 0x3F80u;
    }
}

// One thread per plane byte of the Np x Kp radiance layout: gather the trfeed byte, dequantise
// with its 32-wide scale, requantise against the 128x128 block scale. Padding bytes are zero.
__global__ void __launch_bounds__(kThreads)
ml8fp8_rad_weight_kernel(const uint8_t * __restrict__ src, const uint16_t * __restrict__ s16,
                         const uint16_t * __restrict__ ws, int N, int K, int Kp, int Np,
                         uint8_t * __restrict__ wq) {
    const size_t idx = (size_t) blockIdx.x * kThreads + threadIdx.x;
    if (idx >= (size_t) Np * (size_t) Kp) return;
    const int ksuper = Kp / 64;
    const size_t tile = idx / 1024;
    const uint32_t within = (uint32_t) (idx % 1024);
    const int rt = (int) (tile / ksuper), ks = (int) (tile % ksuper);
    const int lane = (int) (within / 32), r32 = (int) (within % 32);
    const int t = r32 / 8, j = r32 % 8;
    const int row = rt * 16 + (lane & 15);
    const int k = ks * 64 + t * 16 + (lane >> 4) * 8 + j;
    if (row >= N || k >= K) {
        wq[idx] = 0;   // e4m3 +0
        return;
    }

    const int NT = N / 16;
    const int kt = k / 16, kl = k % 16, nt = row / 16, nl = row % 16;
    const int L = nl | (((kl >> 3) & 1) << 4);
    const int s = kl & 7;
    const int base = (L & 7) + ((L >> 3) & 1) * 32 + ((L >> 4) & 1) * 128;
    const int perm = base + (s & 3) * 8 + ((s >> 2) & 1) * 64;
    const uint8_t b = src[(size_t) (kt * NT + nt) * 256 + perm];

    const float s32 = f16_bits_to_f32(s16[(size_t) (k / 32) * N + row]);
    const float v = r4d_fp8::e4m3((uint32_t) b) * s32;
    const float sb = bf16_bits_to_f32(ws[(size_t) (row / kBlk) * (Kp / kBlk) + k / kBlk]);
    wq[idx] = f32_to_e4m3(v / sb);
}

// Activation requant: the qrot's per-32 output (e4m3 codes c, f32 scale s32 per 32 K;
// value = e4m3(c) * s32) -> radiance's per-(row,128 K) format over Kp columns. The 128-block
// scale is the max of its four 32-scales (both use amax/448 as the dequant multiplier, so this
// is the same convention); codes are e4m3_rne(value / block_scale). Groups at or beyond K/32
// read as scale 0 and columns at or beyond K as code 0. One block per row.
__global__ void __launch_bounds__(kThreads)
ml8fp8_rad_requant_act_kernel(const uint8_t * __restrict__ a, int a_stride, int K, int Kp,
                              uint8_t * __restrict__ q, float * __restrict__ s) { XGATE_SCOPE();  // GGML_HIP_XGATE
    const int row = blockIdx.x;
    const int nkb = Kp / kBlk;
    const int ng = K / 32;
    const uint8_t * ar = a + (size_t) row * (size_t) a_stride;
    const float * sc = (const float *) (ar + K);
    uint32_t * qrow = reinterpret_cast<uint32_t *>(q + (size_t) row * (size_t) Kp);   // Kp % 4 == 0
    float * srow = s + (size_t) row * (size_t) nkb;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    // Warp per 128-K block: lane l owns codes k = kb*128 + 4l .. +3, all in 32-group l/8.
    // Lanes 0..3 load the block's four 32-scales; each lane gets them by shuffle, so the block
    // max is four fmaxf's on every lane (same max, order-free). Each code is re-encoded with the
    // same expression as before (v = e4m3(c) * s32[g]; code = e4m3_rne(v * inv)), packed four to
    // a dword, one dword store per lane. k >= K (and groups >= K/32) read as zero.
    constexpr int NW = kThreads / 32;
    for (int kb = warp; kb < nkb; kb += NW) {
        const int gi = kb * 4 + (lane & 3);
        const float mine = (lane < 4 && gi < ng) ? sc[gi] : 0.0f;
        const float s0 = __shfl(mine, 0), s1 = __shfl(mine, 1);
        const float s2 = __shfl(mine, 2), s3 = __shfl(mine, 3);
        float mx = 0.0f;
        mx = fmaxf(mx, s0);
        mx = fmaxf(mx, s1);
        mx = fmaxf(mx, s2);
        mx = fmaxf(mx, s3);
        const float inv = mx > 0.0f ? 1.0f / mx : 0.0f;
        const float s32 = __shfl(mine, lane >> 3);
        const int k0 = kb * kBlk + lane * 4;
        uint32_t packed = 0;
        if (k0 < K) {
            // K % 32 == 0 and a_stride % 4 == 0, so this dword is 4-aligned and fully inside the row.
            const uint32_t w4 = *reinterpret_cast<const uint32_t *>(ar + k0);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v = r4d_fp8::e4m3((w4 >> (8 * j)) & 0xFFu) * s32;
                packed |= (uint32_t) f32_to_e4m3(v * inv) << (8 * j);
            }
        }
        qrow[kb * (kBlk / 4) + lane] = packed;
        if (lane == 0) {
            srow[kb] = mx > 0.0f ? mx : 1.0f;
        }
    }
}

// bf16 [M][Np] GEMM output -> f32 [M][N] (drops the N..Np pad columns). One thread per 8 columns:
// one 16 B load of 8 bf16, two 16 B stores of 8 f32. N % 8 == 0 and Np % 8 == 0 (N % 16 is the
// accept gate), so every chunk is 16 B aligned. bf16 -> f32 is an exact shift, so bits are unchanged.
__global__ void __launch_bounds__(kThreads)
ml8fp8_rad_bf16_slice_to_f32_kernel(const uint16_t * __restrict__ c, float * __restrict__ y,
                                    int M, int N, int Np) { XGATE_SCOPE();  // GGML_HIP_XGATE
    const size_t chunks_per_row = (size_t) (N / 8);
    const size_t total = (size_t) M * chunks_per_row;
    for (size_t i = (size_t) blockIdx.x * kThreads + threadIdx.x; i < total;
         i += (size_t) gridDim.x * kThreads) {
        const size_t m = i / chunks_per_row;
        const size_t j = i - m * chunks_per_row;
        const uint4 in = *reinterpret_cast<const uint4 *>(c + m * (size_t) Np + 8 * j);
        const float4 o0 = make_float4(__uint_as_float(in.x << 16), __uint_as_float(in.x & 0xFFFF0000u),
                                      __uint_as_float(in.y << 16), __uint_as_float(in.y & 0xFFFF0000u));
        const float4 o1 = make_float4(__uint_as_float(in.z << 16), __uint_as_float(in.z & 0xFFFF0000u),
                                      __uint_as_float(in.w << 16), __uint_as_float(in.w & 0xFFFF0000u));
        float4 * dst = reinterpret_cast<float4 *>(y + m * (size_t) N + 8 * j);
        dst[0] = o0;
        dst[1] = o1;
    }
}

// ---- small-M fused decode GEMM (MT_ML8_FP8_RADIANCE_SMALLM=1) ----------------------------------
// One launch replaces requant_act + r4d_gemm_fp8a8_nt_m16 (+ split-K finisher) + widen for M <= 16.
// A workgroup owns RT 16-row weight tiles (RT*16 output columns) and W waves; the waves split K over
// 128-wide scale blocks (wave w takes blocks w, w+W, ...), each keeping the same raw/out fold as
// gemm_fp8a8_body (8 WMMAs of K=16 per block, then out += raw * (wscale * ascale)), and the W partial
// sums are added in a fixed order (w = 0..W-1) through LDS. The activation is requantised in-register
// with the exact arithmetic of ml8fp8_rad_requant_act_kernel (the 128-block scale is the max of the four
// per-32 scales; code = e4m3_rne(e4m3(c) * s32 * (1/max))), straight from the qrot rows, so the GEMM
// operands are bit-identical to the existing path; only the K summation order differs. The result is
// rounded to bf16 (RNE) and widened to f32, like gemm -> widen.
using r4d_fp8::f8v;
using r4d_fp8::i2v;

template <int W, int RT>
__global__ void __launch_bounds__(W * 32)
ml8fp8_rad_smallm_kernel(const uint8_t * __restrict__ a, int a_stride, int M, int K, int Kp, int N,
                         const uint8_t * __restrict__ wq, const uint16_t * __restrict__ wsb,
                         float * __restrict__ y) {
    __shared__ float s_red[W * RT * 256];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int tok = lane & 15, h = lane >> 4;
    const int NT = N / 16;                 // live 16-row tiles
    const int KS = Kp / 64, nkb = Kp / kBlk;
    const int tile0 = blockIdx.x * RT;
    const bool tok_ok = tok < M;
    const uint8_t * arow = a + (size_t) (tok_ok ? tok : 0) * (size_t) a_stride;
    const int ng = K / 32;

    f8v out[RT], raw[RT];
#pragma unroll
    for (int r = 0; r < RT; ++r) { out[r] = r4d_fp8::acc_zero(); raw[r] = r4d_fp8::acc_zero(); }

    struct Cur {
        uint4 w[RT][4];     // [tile][v0,v1 of supertile 0 | v0,v1 of supertile 1]
        uint2 c[8];         // activation codes: [supertile*4 + frag]
        float s[4];         // per-32 scales of the block (0 for padding / dead token)
        uint32_t wsc[RT];   // bf16 weight block scales
    };
    auto load = [&](int kb, Cur & c) {
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            const int rt = tile0 + r;
            if (rt < NT) {
                const uint4 * p = reinterpret_cast<const uint4 *>(wq + ((size_t) rt * KS + 2 * kb) * 1024 + (size_t) lane * 32);
                c.w[r][0] = p[0]; c.w[r][1] = p[1]; c.w[r][2] = p[64]; c.w[r][3] = p[65];   // +1024 B = 64 uint4
                c.wsc[r] = wsb[(size_t) (rt >> 3) * nkb + kb];
            } else {
                c.w[r][0] = c.w[r][1] = c.w[r][2] = c.w[r][3] = make_uint4(0, 0, 0, 0);
                c.wsc[r] = 0;
            }
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int g = kb * 4 + q;
            c.s[q] = (tok_ok && g < ng) ? *reinterpret_cast<const float *>(arow + K + g * 4) : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int k0 = kb * kBlk + (i >> 2) * 64 + (i & 3) * 16 + h * 8;
            c.c[i] = (tok_ok && k0 < K) ? *reinterpret_cast<const uint2 *>(arow + k0) : make_uint2(0, 0);
        }
    };
    auto quant4 = [](uint32_t w4, float s32, float inv) -> uint32_t {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            v[j] = fminf(fmaxf(r4d_fp8::e4m3((w4 >> (8 * j)) & 0xFFu) * s32 * inv, -448.0f), 448.0f);
        uint32_t p = (uint32_t) __builtin_amdgcn_cvt_pk_fp8_f32(v[0], v[1], 0, false);
        p = (uint32_t) __builtin_amdgcn_cvt_pk_fp8_f32(v[2], v[3], (int) p, true);
        return p;
    };
    auto compute = [&](const Cur & c) {
        float mx = fmaxf(fmaxf(c.s[0], c.s[1]), fmaxf(c.s[2], c.s[3]));
        const float inv = mx > 0.0f ? 1.0f / mx : 0.0f;
        const float asc = mx > 0.0f ? mx : 1.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float s32 = c.s[(i >> 2) * 2 + ((i & 3) >> 1)];
            i2v bf;
            bf[0] = (int) quant4(c.c[i].x, s32, inv);
            bf[1] = (int) quant4(c.c[i].y, s32, inv);
#pragma unroll
            for (int r = 0; r < RT; ++r) {
                const uint4 v = c.w[r][(i >> 2) * 2 + ((i & 3) >> 1)];
                const bool lo = (i & 1) == 0;
                i2v af;
                af[0] = (int) (lo ? v.x : v.z);
                af[1] = (int) (lo ? v.y : v.w);
                raw[r] = r4d_fp8::mma(af, bf, raw[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            const float sc = bf16_bits_to_f32(c.wsc[r]) * asc;
#pragma unroll
            for (int t = 0; t < 8; ++t) { out[r][t] += raw[r][t] * sc; raw[r][t] = 0.0f; }
        }
    };

    if (wave < nkb) {
        Cur cur, nxt;
        load(wave, cur);
        for (int kb = wave; kb < nkb; kb += W) {
            if (kb + W < nkb) load(kb + W, nxt);
            compute(cur);
            cur = nxt;
        }
    }

    // Fixed-order reduction of the W waves' partial sums.
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
        for (int t = 0; t < 8; ++t) s_red[((wave * RT + r) * 8 + t) * 32 + lane] = out[r][t];
    __syncthreads();
    for (int i = threadIdx.x; i < RT * 32 * 8; i += W * 32) {
        const int r = i / 256, rem = i % 256, t = rem / 32, l = rem % 32;
        const int rt = tile0 + r;
        const int tk = l & 15, hh = l >> 4;
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < W; ++w) s += s_red[((w * RT + r) * 8 + t) * 32 + l];
        if (rt < NT && tk < M) {
            uint32_t u = __float_as_uint(s);
            u = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
            y[(size_t) tk * N + rt * 16 + hh * 8 + t] = __uint_as_float(u << 16);
        }
    }
}

inline size_t align256(size_t n) { return (n + 255) & ~(size_t) 255; }

}  // namespace

extern "C" bool ml8fp8_radiance_accepts(int M, int K, int N) {
    // K: the trfeed weight's K (ML8 blocks of 32); N: its output rows (trfeed tiles of 16).
    // Both are padded to radiance's 128 inside the adapter.
    return M > 0 && K > 0 && N > 0 && K % 32 == 0 && N % 16 == 0;
}

extern "C" size_t ml8fp8_radiance_wq_bytes(int N, int K) {
    return (size_t) round_up_blk(N) * (size_t) round_up_blk(K);
}

extern "C" size_t ml8fp8_radiance_ws_bytes(int N, int K) {
    return (size_t) (round_up_blk(N) / kBlk) * (size_t) (round_up_blk(K) / kBlk) * sizeof(uint16_t);
}

extern "C" bool ml8fp8_radiance_repack(const void * b_shuf, const void * b_scale_f16, int N, int K,
                                       void * wq, void * ws_bf16, hipStream_t stream) {
    if (!ml8fp8_radiance_accepts(1, K, N) || !b_shuf || !b_scale_f16 || !wq || !ws_bf16) return false;
    const int Kp = round_up_blk(K), Np = round_up_blk(N);
    const int nkb = Kp / kBlk, nrb = Np / kBlk;
    ml8fp8_rad_block_scale_kernel<<<dim3((unsigned) nkb, (unsigned) nrb), kThreads, 0, stream>>>(
        (const uint16_t *) b_scale_f16, N, K, Kp, (uint16_t *) ws_bf16);
    const size_t total = (size_t) Np * (size_t) Kp;
    const unsigned grid = (unsigned) ((total + kThreads - 1) / kThreads);
    ml8fp8_rad_weight_kernel<<<grid, kThreads, 0, stream>>>(
        (const uint8_t *) b_shuf, (const uint16_t *) b_scale_f16, (const uint16_t *) ws_bf16, N, K, Kp, Np,
        (uint8_t *) wq);
    return hipGetLastError() == hipSuccess;
}

extern "C" size_t ml8fp8_radiance_scratch_bytes(int M, int K, int N) {
    const size_t Kp = (size_t) round_up_blk(K), Np = (size_t) round_up_blk(N);
    const size_t nkb = Kp / kBlk;
    size_t bytes = align256((size_t) M * Kp)           // E4M3 activation
                 + align256((size_t) M * nkb * 4)      // f32 per-(row,128K) activation scale
                 + align256((size_t) M * Np * 2);      // bf16 GEMM output (Np columns, sliced to N)
    if (M <= 64) {                                     // fourth region: nt_m16 split-K partials
        const long split = r4d_gemm_fp8a8_nt_m16_scratch(M, (int) Kp, (int) Np);
        if (split > 0) bytes += align256((size_t) split);
    }
    return bytes;
}

// MT_ML8_FP8_RADIANCE_SPLITK: unset or "1" = the narrow tile splits K over the scratch's fourth
// region; "0" = unsplit with a null scratch (the old behavior). Read once.
static bool ml8fp8_radiance_splitk_on() {
    static const bool on = [] {
        const char * v = std::getenv("MT_ML8_FP8_RADIANCE_SPLITK");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

// Launch geometry for the fused small-M kernel: RT 16-row tiles per workgroup (amortises the in-register
// activation requant), W waves splitting K. MT_RADSMALL_W / MT_RADSMALL_RT pin them (bench only).
static int ml8fp8_env_int(const char * n) {
    const char * v = std::getenv(n);
    return v ? std::atoi(v) : 0;
}

static bool ml8fp8_radiance_smallm_on() {
    static const bool on = [] {
        const char * v = std::getenv("MT_ML8_FP8_RADIANCE_SMALLM");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

template <int W, int RT>
static void ml8fp8_smallm_launch(int M, int K, int Kp, int N, const uint8_t * a, int a_stride, const void * wq,
                                 const void * ws, float * y, hipStream_t stream) {
    const int tiles = N / 16;
    ml8fp8_rad_smallm_kernel<W, RT><<<dim3((unsigned) ((tiles + RT - 1) / RT)), W * 32, 0, stream>>>(
        a, a_stride, M, K, Kp, N, (const uint8_t *) wq, (const uint16_t *) ws, y);
}

extern "C" bool ml8fp8_radiance_gemm_smallm(int M, int K, int N, const uint8_t * a_packed, int a_stride,
                                            const void * wq, const void * ws_bf16, float * y_f32,
                                            void * scratch, size_t scratch_bytes, hipStream_t stream) {
    (void) scratch; (void) scratch_bytes;
    if (!ml8fp8_radiance_accepts(M, K, N) || M > 16 || !a_packed || !wq || !ws_bf16 || !y_f32) return false;
    if (a_stride < K + (K / 32) * 4 || (a_stride & 7) != 0) return false;
    const int Kp = round_up_blk(K), nkb = Kp / kBlk;
    const int tiles = N / 16;
    int RT = ml8fp8_env_int("MT_RADSMALL_RT"), W = ml8fp8_env_int("MT_RADSMALL_W");
    if (RT <= 0) RT = tiles >= 512 ? 4 : (tiles >= 256 ? 2 : 1);
    if (W <= 0) W = (tiles / RT >= 128) ? 4 : 8;
    if (W > nkb) W = nkb >= 8 ? 8 : (nkb >= 4 ? 4 : 2);
#define SM_CASE(w, rt) if (W == w && RT == rt) { ml8fp8_smallm_launch<w, rt>(M, K, Kp, N, a_packed, a_stride, wq, ws_bf16, y_f32, stream); } else
    SM_CASE(2, 1) SM_CASE(2, 2) SM_CASE(2, 4) SM_CASE(4, 1) SM_CASE(4, 2) SM_CASE(4, 4)
    SM_CASE(8, 1) SM_CASE(8, 2) SM_CASE(8, 4) SM_CASE(16, 1) SM_CASE(16, 2)
    { return false; }
#undef SM_CASE
    return hipGetLastError() == hipSuccess;
}

extern "C" int r4d_gemm_fp8a8_nt_m16_f32out(long a, long ascale, long wq, long ws, long y, int M, int K,
                                            int N, int n_out, int a_ld, int sa_ld, int w_ld, int sw_ld,
                                            long scratch, long scratch_bytes, long stream);

// WP_RAD_FUSED_LINEAR=1 (unset or any other value = off, the unfused chain): M <= 64 runs requant
// -> one f32-output GEMM (the bf16 slice and the split reduce are in its epilogue and finisher).
// Read once.
// WP_RAD_FUSED_LINEAR=2 implies 1 and also has the qrot launch write the radiance plane (see
// ml8fp8_radiance_act_plane_begin). Read once.
static int ml8fp8_radiance_fused_level() {
    static const int lv = [] {
        const char * v = std::getenv("WP_RAD_FUSED_LINEAR");
        if (v && v[0] != '\0' && v[1] == '\0') {
            if (v[0] == '1') return 1;
            if (v[0] == '2') return 2;
        }
        return 0;
    }();
    return lv;
}

static bool ml8fp8_radiance_fused_linear_on() {
    return ml8fp8_radiance_fused_level() >= 1;
}

// ---- the qrot's own radiance plane (WP_RAD_FUSED_LINEAR=2) ----------------------------------------
// The planes live in one arena per device. The arena is allocated outside capture (the first eager begin on
// the device); a key takes a fixed slot the first time begin sees it, and assigning a slot is host arithmetic,
// so a capture visit at a NEW qrot address still gets a plane. A slot is never freed or reused: a captured
// graph replays the pointers it baked. Slot layout: [M][Kp] e4m3 then [M][Kp/128] f32, Kp = round128(K).
// `ready` is set by begin (the producer's host launch) and read by lookup (the consumer, same stream order).
// Keyed by (qrot output address, K): one address is reused by qrots of different K (the dump has 29 addresses
// for 34 distinct (address, K) pairs), and each of them needs its own slot. The arena grows in chunks of
// kRadPlaneSlotsPerChunk slots. A chunk is allocated outside capture only (a capture visit that needs a new
// slot with no free one declines); chunks are never freed, so the baked pointers stay valid.
constexpr int kRadPlaneMaxK = 10240;   // largest K with a slot (the plane of any kind-NONE qrot is far below)
constexpr int kRadPlaneSlotsPerChunk = 16;
struct rad_plane_arena {
    std::vector<uint8_t *> chunks;   // device memory, one allocation per chunk
    int used = 0;                    // slots handed out (global index across chunks)
};
struct rad_plane_entry {
    uint8_t * slot = nullptr;
    int M = 0, K = 0;
    bool ready = false;
    unsigned long long seq = 0;   // begin sequence number of the last producer launch that wrote this slot
};
static std::atomic<unsigned long long> g_rad_begin_seq{ 0 };
static std::mutex g_rad_plane_mu;
static std::map<std::pair<const void *, int>, rad_plane_entry> g_rad_plane;   // (qrot output, K)
static std::unordered_map<int, rad_plane_arena> g_rad_arena;                   // by device

static size_t rad_plane_scl_off(int M, int K) {
    return align256((size_t) M * (size_t) round_up_blk(K));
}

// WP_RAD_PLANE_LOG=1: prints the first decline or miss of each kind (begin/lookup), so a real trace shows
// why the consumer requantises. Off by default.
static bool rad_plane_log_on() {
    static const bool on = [] {
        const char * v = std::getenv("WP_RAD_PLANE_LOG");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}
// Per-reason counters. An occurrence prints when its count is 1, 10, 100, ... (so a flood is summarised
// as it grows, and the first of each kind is always shown). The count is in the line.
enum rad_log_reason { RAD_LOG_BEGIN_CAPTURE, RAD_LOG_BEGIN_MALLOC, RAD_LOG_BEGIN_NOSLOT, RAD_LOG_LOOKUP_NOENTRY,
                      RAD_LOG_LOOKUP_NOTREADY, RAD_LOG_LOOKUP_SHAPE, RAD_LOG_CONSUMER_HIT,
                      RAD_LOG_CONSUMER_REQUANT, RAD_LOG_PATH, RAD_LOG_VERIFY_OK, RAD_LOG_VERIFY_MISMATCH, RAD_LOG_N };
static long rad_plane_log_count(int reason) {
    static std::atomic<long> n[RAD_LOG_N];
    const long c = n[reason].fetch_add(1) + 1;
    long p = 1;
    while (p * 10 <= c) p *= 10;
    return c == p ? c : 0;   // nonzero: print this occurrence, with this count
}
// The count is the first printf argument (the format is "(#%ld) " followed by the caller's format).
#define RAD_PLANE_LOG(reason, fmt, ...)                                                 \
    do {                                                                                \
        if (rad_plane_log_on()) {                                                       \
            const long c_ = rad_plane_log_count(reason);                                \
            if (c_ != 0) {                                                              \
                std::fprintf(stderr, "[rad-plane] (#%ld) " fmt, c_, ##__VA_ARGS__);     \
            }                                                                           \
        }                                                                               \
    } while (0)

// The plane buffer is sized for M = 64 (the largest M the plane serves), so a capture never needs more
// than the eager visit allocated: a capture-time decline can only mean a key the eager visit never saw.
static size_t rad_plane_need(int K) {
    return rad_plane_scl_off(64, K) + align256((size_t) 64 * (size_t) (round_up_blk(K) / kBlk) * 4);
}

extern "C" bool ml8fp8_radiance_act_plane_begin(const void * key, int M, int K, hipStream_t stream,
                                                uint8_t ** a_fp8, float ** a_scl) {
    if (ml8fp8_radiance_fused_level() < 2 || !key || M < 1 || M > 64 || K <= 0 || K % 32 != 0 || K > kRadPlaneMaxK) {
        return false;
    }
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    const bool capturing = hipStreamIsCapturing(stream, &cap) == hipSuccess && cap != hipStreamCaptureStatusNone;
    int dev = 0;
    (void) hipGetDevice(&dev);
    const size_t slot_bytes = align256(rad_plane_need(kRadPlaneMaxK));
    std::lock_guard<std::mutex> lk(g_rad_plane_mu);
    rad_plane_arena & ar = g_rad_arena[dev];
    const auto ins = g_rad_plane.emplace(std::make_pair(key, K), rad_plane_entry{});
    rad_plane_entry & e = ins.first->second;
    if (ins.second) {
        // A new (address, K) takes the next slot, growing the arena by one chunk when the chunks are full.
        // Growth allocates, so it happens only outside capture; a capture visit then declines this key.
        const int idx = ar.used;
        const int chunk = idx / kRadPlaneSlotsPerChunk;
        if (chunk >= (int) ar.chunks.size()) {
            if (capturing) {
                g_rad_plane.erase(ins.first);   // not registered: the next eager visit can still take the slot
                RAD_PLANE_LOG(RAD_LOG_BEGIN_CAPTURE, "begin declined while capturing: arena full, key=%p M=%d K=%d\n",
                              key, M, K);
                return false;
            }
            void * p = nullptr;
            if (hipMalloc(&p, slot_bytes * (size_t) kRadPlaneSlotsPerChunk) != hipSuccess) {
                (void) hipGetLastError();
                g_rad_plane.erase(ins.first);
                RAD_PLANE_LOG(RAD_LOG_BEGIN_MALLOC, "begin declined: arena chunk hipMalloc failed on device %d\n", dev);
                return false;
            }
            ar.chunks.push_back((uint8_t *) p);
        }
        e.slot = ar.chunks[chunk] + (size_t) (idx % kRadPlaneSlotsPerChunk) * slot_bytes;
        ar.used++;
        if (rad_plane_log_on()) {
            std::fprintf(stderr, "[rad-plane] new key: key=%p M=%d K=%d capturing=%d slot=%d\n", key, M, K,
                         capturing ? 1 : 0, idx);
        }
    }
    e.ready = false;
    if (e.slot == nullptr) {
        RAD_PLANE_LOG(RAD_LOG_BEGIN_NOSLOT, "begin declined: no slot for key=%p M=%d K=%d (arena full)\n", key, M, K);
        return false;
    }
    e.M = M;
    e.K = K;
    e.ready = true;
    e.seq = ++g_rad_begin_seq;
    *a_fp8 = e.slot;
    *a_scl = (float *) (e.slot + rad_plane_scl_off(M, K));
    return true;
}

extern "C" bool ml8fp8_radiance_act_plane_lookup(const void * key, int M, int K,
                                                 const uint8_t ** a_fp8, const float ** a_scl) {
    // Prefill (M > 64) never has a plane by design: not a miss, not logged.
    if (ml8fp8_radiance_fused_level() < 2 || !key || M > 64) return false;
    std::lock_guard<std::mutex> lk(g_rad_plane_mu);
    auto it = g_rad_plane.find(std::make_pair(key, K));
    if (it == g_rad_plane.end()) {
        RAD_PLANE_LOG(RAD_LOG_LOOKUP_NOENTRY, "lookup miss: no entry for key=%p M=%d K=%d\n", key, M, K);
        return false;
    }
    const rad_plane_entry & e = it->second;
    if (!e.ready) {
        RAD_PLANE_LOG(RAD_LOG_LOOKUP_NOTREADY, "lookup miss: entry not ready key=%p M=%d K=%d\n", key, M, K);
        return false;
    }
    if (e.M != M || e.K != K) {
        RAD_PLANE_LOG(RAD_LOG_LOOKUP_SHAPE, "lookup miss: entry shape M=%d K=%d != M=%d K=%d key=%p\n", e.M, e.K, M, K, key);
        return false;
    }
    *a_fp8 = e.slot;
    *a_scl = (const float *) (e.slot + rad_plane_scl_off(M, K));
    return true;
}

// The activation planes for one GEMM: the qrot launch's plane when it wrote one for this a_packed, else
// the requant into the scratch (the same bytes, so either way the GEMM sees the same operands).
// The reason a consumer does not get the plane, for the log only (same checks as the lookup).
static const char * rad_plane_why_not(const void * key, int M, int K) {
    if (ml8fp8_radiance_fused_level() < 2) return "gate level < 2";
    if (M > 64) return "M > 64 (prefill)";
    std::lock_guard<std::mutex> lk(g_rad_plane_mu);
    auto it = g_rad_plane.find(std::make_pair(key, K));
    if (it == g_rad_plane.end()) return "no entry for (qrot address, K) (begin never ran for it)";
    if (!it->second.ready) return "entry not ready (last begin declined)";
    if (it->second.M != M) return "entry M differs (the last begin was another M)";
    return "unknown";
}

// ---- end-of-run summary (WP_RAD_PLANE_LOG=1 or WP_RAD_PLANE_VERIFY=1) --------------------------------------
// Per K totals: consumer plane hits, consumer requants (the plane was not used), verify runs, verify mismatches.
// Printed at exit (atexit) and on SIGTERM / SIGINT, which print the summary and then chain to the previous
// disposition (so a server's own handler, or the default kill, still happens).
struct rad_stat { unsigned long long hits = 0, requant = 0, verified = 0, mismatches = 0; };
static std::mutex g_rad_stat_mu;
static std::map<int, rad_stat> g_rad_stat;
static struct sigaction g_rad_old_term, g_rad_old_int;
static bool rad_plane_verify_on();
static bool rad_stats_on() { return rad_plane_log_on() || rad_plane_verify_on(); }

static void rad_stat_print_locked() {
    unsigned long long th = 0, tr = 0, tv = 0, tm = 0;
    std::fprintf(stderr, "[rad-plane] SUMMARY per K (hits / requant / verified / mismatches):\n");
    for (const auto & kv : g_rad_stat) {
        const rad_stat & s = kv.second;
        std::fprintf(stderr, "[rad-plane] SUMMARY K=%d: %llu / %llu / %llu / %llu\n", kv.first, s.hits, s.requant,
                     s.verified, s.mismatches);
        th += s.hits; tr += s.requant; tv += s.verified; tm += s.mismatches;
    }
    std::fprintf(stderr, "[rad-plane] SUMMARY total: hits=%llu requant=%llu verified=%llu mismatches=%llu\n",
                 th, tr, tv, tm);
    std::fflush(stderr);
}
static void rad_stat_print_at_exit() {
    if (!rad_stats_on()) return;
    std::lock_guard<std::mutex> lk(g_rad_stat_mu);
    rad_stat_print_locked();
}
static void rad_stat_signal(int sig) {
    // Best effort from a signal handler: take the lock only if it is free (a stalled holder must not hang us).
    const bool locked = g_rad_stat_mu.try_lock();
    rad_stat_print_locked();
    if (locked) g_rad_stat_mu.unlock();
    const struct sigaction & old = (sig == SIGTERM) ? g_rad_old_term : g_rad_old_int;
    sigaction(sig, &old, nullptr);
    raise(sig);
}
static void rad_stat_init() {
    static const bool once = [] {
        std::atexit(rad_stat_print_at_exit);
        struct sigaction sa;
        std::memset(&sa, 0, sizeof(sa));
        sa.sa_handler = rad_stat_signal;
        sigemptyset(&sa.sa_mask);
        sigaction(SIGTERM, &sa, &g_rad_old_term);
        sigaction(SIGINT, &sa, &g_rad_old_int);
        return true;
    }();
    (void) once;
}
static void rad_stat_add(int K, int which) {   // which: 0 hit, 1 requant, 2 verified, 3 mismatch
    if (!rad_stats_on()) return;
    rad_stat_init();
    std::lock_guard<std::mutex> lk(g_rad_stat_mu);
    rad_stat & s = g_rad_stat[K];
    if (which == 0) s.hits++;
    else if (which == 1) s.requant++;
    else if (which == 2) s.verified++;
    else s.mismatches++;
}

// WP_RAD_PLANE_VERIFY=1 (debug, eager only): on each consumer hit, requantise the qrot output into the scratch
// and compare the bytes with the plane. Logs the first mismatch (row, k or block, both values) and the begin
// that last wrote the slot; "#N" is the begin sequence number of the producer launch that wrote it.
static bool rad_plane_verify_on() {
    static const bool on = [] {
        const char * v = std::getenv("WP_RAD_PLANE_VERIFY");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}
static void rad_plane_verify(const void * key, int M, int K, const uint8_t * a_packed, int a_stride,
                             uint8_t * scr_fp8, float * scr_scl, const uint8_t * pl_fp8, const float * pl_scl,
                             hipStream_t stream) {
    const size_t Kp = (size_t) round_up_blk(K), nkb = Kp / kBlk;
    const size_t nb = (size_t) M * Kp, ns = (size_t) M * nkb;
    if (!ml8fp8_radiance_requant_act(M, K, a_packed, a_stride, scr_fp8, scr_scl, stream)) {
        std::fprintf(stderr, "[rad-plane] VERIFY: requant declined key=%p M=%d K=%d\n", key, M, K);
        return;
    }
    std::vector<uint8_t> pa(nb), ra(nb);
    std::vector<float> ps(ns), rs(ns);
    if (hipStreamSynchronize(stream) != hipSuccess ||
        hipMemcpy(pa.data(), pl_fp8, nb, hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(ra.data(), scr_fp8, nb, hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(ps.data(), pl_scl, ns * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(rs.data(), scr_scl, ns * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
        (void) hipGetLastError();
        std::fprintf(stderr, "[rad-plane] VERIFY: copy failed key=%p M=%d K=%d\n", key, M, K);
        return;
    }
    long first_code = -1, first_scl = -1;
    for (size_t i = 0; i < nb && first_code < 0; ++i) if (pa[i] != ra[i]) first_code = (long) i;
    for (size_t j = 0; j < ns && first_scl < 0; ++j) if (memcmp(&ps[j], &rs[j], sizeof(float)) != 0) first_scl = (long) j;
    unsigned long long seq = 0;
    {
        std::lock_guard<std::mutex> lk(g_rad_plane_mu);
        auto it = g_rad_plane.find(std::make_pair(key, K));
        if (it != g_rad_plane.end()) seq = it->second.seq;
    }
    rad_stat_add(K, 2);
    if (first_code >= 0 || first_scl >= 0) rad_stat_add(K, 3);
    if (first_code < 0 && first_scl < 0) {
        RAD_PLANE_LOG(RAD_LOG_VERIFY_OK, "VERIFY OK: qrot=%p M=%d K=%d written by begin #%llu\n", key, M, K, seq);
        return;
    }
    if (first_code >= 0) {
        const size_t row = (size_t) first_code / Kp, k = (size_t) first_code % Kp;
        RAD_PLANE_LOG(RAD_LOG_VERIFY_MISMATCH,
                      "VERIFY MISMATCH codes: row=%zu k=%zu plane=%u requant=%u | qrot=%p M=%d K=%d | plane written by "
                      "begin #%llu (latest begin #%llu)\n",
                      row, k, (unsigned) pa[first_code], (unsigned) ra[first_code], key, M, K, seq,
                      (unsigned long long) g_rad_begin_seq.load());
    }
    if (first_scl >= 0) {
        const size_t row = (size_t) first_scl / nkb, blk = (size_t) first_scl % nkb;
        RAD_PLANE_LOG(RAD_LOG_VERIFY_MISMATCH,
                      "VERIFY MISMATCH scales: row=%zu blk=%zu plane=%.9g requant=%.9g | qrot=%p M=%d K=%d | plane written "
                      "by begin #%llu (latest begin #%llu)\n",
                      row, blk, (double) ps[first_scl], (double) rs[first_scl], key, M, K, seq,
                      (unsigned long long) g_rad_begin_seq.load());
    }
}

static bool rad_act_planes(int M, int K, const uint8_t * a_packed, int a_stride, uint8_t * a_fp8, float * a_scl,
                           hipStream_t stream, const uint8_t ** a_out, const float ** s_out) {
    if (ml8fp8_radiance_act_plane_lookup(a_packed, M, K, a_out, s_out)) {
        RAD_PLANE_LOG(RAD_LOG_CONSUMER_HIT, "consumer plane hit: M=%d K=%d a=%p\n", M, K, (const void *) a_packed);
        rad_stat_add(K, 0);
        if (rad_plane_verify_on()) {
            hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
            const bool capturing = hipStreamIsCapturing(stream, &cap) == hipSuccess && cap != hipStreamCaptureStatusNone;
            if (!capturing) {
                rad_plane_verify(a_packed, M, K, a_packed, a_stride, a_fp8, a_scl, *a_out, *s_out, stream);
            }
        }
        return true;
    }
    rad_stat_add(K, 1);
    RAD_PLANE_LOG(RAD_LOG_CONSUMER_REQUANT, "consumer requant taken because: %s (M=%d K=%d a=%p)\n",
                  rad_plane_why_not(a_packed, M, K), M, K, (const void *) a_packed);
    if (!ml8fp8_radiance_requant_act(M, K, a_packed, a_stride, a_fp8, a_scl, stream)) return false;
    *a_out = a_fp8;
    *s_out = a_scl;
    return true;
}

// The fused chain for M <= 64. Scratch offsets are the unfused chain's, so the split region is the
// same bytes; the bf16 C region is skipped over, not used. Returns false when the GEMM declines before
// its launch (no split counter while capturing): the caller then runs the unfused chain, which
// requantises the same bytes again, so nothing is lost but the requant launch.
static bool ml8fp8_radiance_gemm_fused(int M, int K, int N, const uint8_t * a_packed, int a_stride,
                                       const void * wq, const void * ws_bf16, float * y_f32,
                                       void * scratch, size_t scratch_bytes, hipStream_t stream) {
    const int Kp = round_up_blk(K), Np = round_up_blk(N);
    const size_t nkb = (size_t) (Kp / kBlk);
    uint8_t * base = (uint8_t *) scratch;
    size_t off = 0;
    uint8_t * a_fp8 = base + off;                   off += align256((size_t) M * Kp);
    float   * a_scl = (float *) (base + off);       off += align256((size_t) M * nkb * 4);
    off += align256((size_t) M * Np * 2);           // the unfused chain's bf16 C region (unused)
    uint8_t * split_scr = base + off;
    const long split_raw = r4d_gemm_fp8a8_nt_m16_scratch(M, Kp, Np);
    const long split_bytes = split_raw > 0 ? split_raw : 0;
    const bool use_split = ml8fp8_radiance_splitk_on();

    const uint8_t * a_src = nullptr;
    const float * s_src = nullptr;
    if (!rad_act_planes(M, K, a_packed, a_stride, a_fp8, a_scl, stream, &a_src, &s_src)) return false;
    a_fp8 = const_cast<uint8_t *>(a_src);
    a_scl = const_cast<float *>(s_src);
    const int rc = r4d_gemm_fp8a8_nt_m16_f32out((long) (uintptr_t) a_fp8, (long) (uintptr_t) a_scl,
                                                (long) (uintptr_t) wq, (long) (uintptr_t) ws_bf16,
                                                (long) (uintptr_t) y_f32, M, Kp, Np, N, 0, 0, 0, 0,
                                                use_split ? (long) (uintptr_t) split_scr : 0L,
                                                use_split ? split_bytes : 0L, (long) (uintptr_t) stream);
    return rc == 0;
}

extern "C" bool ml8fp8_radiance_gemm(int M, int K, int N, const uint8_t * a_packed, int a_stride,
                                     const void * wq, const void * ws_bf16, float * y_f32,
                                     void * scratch, size_t scratch_bytes, hipStream_t stream) {
    if (!ml8fp8_radiance_accepts(M, K, N) || !a_packed || !wq || !ws_bf16 || !y_f32 || !scratch) return false;
    if (a_stride < K + (K / 32) * 4 || (a_stride & 3) != 0) return false;
    if (scratch_bytes < ml8fp8_radiance_scratch_bytes(M, K, N)) return false;
    // MT_ML8_FP8_RADIANCE_SMALLM=1: M <= 16 goes to the fused one-launch kernel (declines fall through).
    if (M <= 16 && ml8fp8_radiance_smallm_on() &&
        ml8fp8_radiance_gemm_smallm(M, K, N, a_packed, a_stride, wq, ws_bf16, y_f32, scratch, scratch_bytes, stream)) {
        RAD_PLANE_LOG(RAD_LOG_PATH, "gemm path: smallm M=%d K=%d N=%d\n", M, K, N);
        return true;
    }
    const bool fused_try = M <= 64 && ml8fp8_radiance_fused_linear_on();
    if (fused_try && ml8fp8_radiance_gemm_fused(M, K, N, a_packed, a_stride, wq, ws_bf16, y_f32, scratch, scratch_bytes, stream)) {
        RAD_PLANE_LOG(RAD_LOG_PATH, "gemm path: fused M=%d K=%d N=%d\n", M, K, N);
        return true;
    }
    if (fused_try) {
        RAD_PLANE_LOG(RAD_LOG_PATH, "gemm path: fused DECLINED, unfused chain follows M=%d K=%d N=%d\n", M, K, N);
    }
    const int Kp = round_up_blk(K), Np = round_up_blk(N);
    const size_t nkb = (size_t) (Kp / kBlk);
    uint8_t * base = (uint8_t *) scratch;
    size_t off = 0;
    uint8_t * a_fp8 = base + off;                   off += align256((size_t) M * Kp);
    float   * a_scl = (float *) (base + off);       off += align256((size_t) M * nkb * 4);
    uint16_t * c_bf16 = (uint16_t *) (base + off);  off += align256((size_t) M * Np * 2);
    uint8_t  * split_scr = base + off;              // fourth region: nt_m16 split-K partials
    const long split_raw = (M <= 64) ? r4d_gemm_fp8a8_nt_m16_scratch(M, Kp, Np) : 0;
    const long split_bytes = split_raw > 0 ? split_raw : 0;

    const uint8_t * a_src = nullptr;
    const float * s_src = nullptr;
    if (!rad_act_planes(M, K, a_packed, a_stride, a_fp8, a_scl, stream, &a_src, &s_src)) return false;
    a_fp8 = const_cast<uint8_t *>(a_src);
    a_scl = const_cast<float *>(s_src);

    // Radiance's fp8a8 GEMMs, both with the same weight/scale layout. Small M takes the
    // narrow tile (nt_m16, split-K over the scratch's fourth region unless MT_ML8_FP8_RADIANCE_SPLITK=0),
    // larger M the 128x128 tile.
    int rc;
    if (M <= 64) {
        const bool use_split = ml8fp8_radiance_splitk_on();
        rc = r4d_gemm_fp8a8_nt_m16((long) (uintptr_t) a_fp8, (long) (uintptr_t) a_scl, (long) (uintptr_t) wq,
                                   (long) (uintptr_t) ws_bf16, (long) (uintptr_t) c_bf16, M, Kp, Np,
                                   0, 0, 0, 0,
                                   use_split ? (long) (uintptr_t) split_scr : 0L,
                                   use_split ? split_bytes : 0L, (long) (uintptr_t) stream);
    } else {
        rc = r4d_gemm_fp8a8_tiled((long) (uintptr_t) a_fp8, (long) (uintptr_t) a_scl, (long) (uintptr_t) wq,
                                  (long) (uintptr_t) ws_bf16, (long) (uintptr_t) c_bf16, M, Kp, Np,
                                  0, 0, 0, 0, (long) (uintptr_t) stream);
    }
    if (rc != 0) return false;

    return ml8fp8_radiance_widen(M, N, c_bf16, Np, y_f32, stream);
}

extern "C" bool ml8fp8_radiance_requant_act(int M, int K, const uint8_t * a_packed, int a_stride,
                                            uint8_t * a_fp8, float * a_scl, hipStream_t stream) {
    if (M <= 0 || K <= 0 || K % 32 != 0 || !a_packed || !a_fp8 || !a_scl) return false;
    if (a_stride < K + (K / 32) * 4 || (a_stride & 3) != 0) return false;
    const int Kp = round_up_blk(K);
    ml8fp8_rad_requant_act_kernel<<<(unsigned) M, kThreads, 0, stream>>>(a_packed, a_stride, K, Kp, a_fp8, a_scl);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ml8fp8_radiance_widen(int M, int N, const uint16_t * c_bf16, int Np, float * y_f32,
                                      hipStream_t stream) {
    if (M <= 0 || N <= 0 || N % 8 != 0 || Np < N || Np % 8 != 0 || !c_bf16 || !y_f32) return false;
    const size_t total = (size_t) M * (size_t) (N / 8);
    const size_t g = (total + kThreads - 1) / kThreads;
    const unsigned gy = (unsigned) (g < 65535u ? g : 65535u);
    ml8fp8_rad_bf16_slice_to_f32_kernel<<<gy, kThreads, 0, stream>>>(c_bf16, y_f32, M, N, Np);
    return hipGetLastError() == hipSuccess;
}
