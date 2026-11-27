// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Brian Vargyas

// Ported from bkvargyas/r9700-stack @23c3665 kernels/r9k_moe_mxfp4a8.hip (Apache-2.0). Modified: the LDS-tiled prefill
// path r9k_moe_4bit_prefill_kernel (K:649-1000 comments and body, K:1176-1260 entry) reduced to the NVFP4 / ML8_FP8
// weight formats of the radiance blobs (nvfp4_radiance_layout.h, ml8fp8_moe_layout.h, contract C1 / M1); BK = 64,
// double-buffered; HILO (A_hi + A_lo, two WMMAs per K step) as in gemm_nvfp4_radiance.hip; f32 output with a staged
// 16-column epilogue; routing from rdna4_nvfp4_radiance_prep / _align with blk = 64 (MT = 4 tables).
//
// Prefill (large M) grouped GEMM for the MoE expert matrices. Two entries, same argument lists as the decode entries:
//   rdna4_gemm_nvfp4_radiance_moe_prefill  (gemm_nvfp4_radiance.h)     NVFP4 blob, G multiplier in the epilogue
//   rdna4_gemm_ml8fp8_moe_prefill          (gemm_ml8fp8_moe.h)         ML8_FP8 blob, fp32 scale per 32-K group
// Both consume the blobs and the align/prep tables of the decode path unchanged (no repack).
//
// Tile: one workgroup = BM rows x BN columns, BM = 64 or 128. The tables stay at blk = 64 (align_args_ok accepts
// only 16/32/64). A BM = 128 workgroup starting at 64-row block b takes block b+1 as well when b+1 holds the same
// expert (the second half is masked otherwise); it is launched only for the even-offset block of each run of same-
// expert blocks (run offset counted from the first block of that expert), so every block is computed exactly once.
// The waves own a TM x TN grid of 16x16 accumulators. K is walked in slabs of BK = 64 staged through LDS (A rows as
// e4m3 bytes, weights unpacked once per workgroup into WMMA B-fragment order, scales as fp32 per (group, column));
// the next slab's global loads are issued after the barrier that publishes the current one.
//
// Numerics: unscaled fp8 x fp8 WMMA partial per scale group, scaled into the fp32 accumulator (NVFP4: one 16-K group
// = one WMMA K step, scale = e4m3 byte; ML8: one 32-K group = two K steps, scale = fp32). Epilogue:
// out = acc * (G[n] * As[row] * topk_w[flat]) in f32. HILO = false feeds only the hi activation (single e4m3
// activation, as the r9700 prefill kernel does); it is selected at run time by RDNA4_NVFP4_PREFILL_HILO=0.
//
// F16 path (NVFP4 only, RDNA4_NVFP4_PREFILL_F16=1, default off): exact f16 weights. Every NVFP4 weight value
// e2m1(code) * e4m3(scale) is exact in f16, so the blocks are unpacked once per workgroup per slab into f16 B fragments
// with the scale folded in; activations are f16 rows with a per-row power-of-two scale (exact). One
// v_wmma_f32_16x16x16_f16 per 16-K step into the f32 accumulator. v2 (nvfp4_f16_prefill_kernel<TN, WN>): 64-row
// blocks, A slabs of 64 K in LDS, B fragments straight from global per wave (see the comment at the kernel).
//
// Known limits: no split-K (K is walked whole by one workgroup); BK = 64 only on the fp8 path; tile configs in kPfCfg.

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "gemm_nvfp4_radiance.h"
#include "gemm_ml8fp8_moe.h"
#include "ml8fp8_moe_layout.h"
#include "nvfp4_radiance_layout.h"

// Defined in nvfp4_radiance_align.hip (fused routing tables + activation quant, one launch).
extern "C" bool rdna4_nvfp4_radiance_prep(const int* ids, int n_tok, int n_used, int n_as, int blk, int* sorted_ids,
                                          int* expert_ids, int* ntpp, const float* x, int64_t ld, int M, int K,
                                          uint8_t* A_hi, uint8_t* A_lo, float* a_scale, hipStream_t stream);

#define WAVE32 32

typedef int   v2i __attribute__((ext_vector_type(2)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef _Float16 h8_t __attribute__((ext_vector_type(8)));   // gfx12 f16 WMMA operand (8 halves per lane)

// Row pitch of the per-wave f32 epilogue stage: 16 floats + 4 pad (80 B, 16 B aligned rows).
#define PF_SPITCH 80

#if defined(__gfx1201__) || !defined(__HIP_DEVICE_COMPILE__)

namespace {

// e2m1 -> e4m3 for 8 codes in one u32 (K:70-80 / gemm_nvfp4_radiance.hip). Nibble j of wv = element j of the 8-K half.
__device__ __constant__ unsigned int kMag0[2] = {0x3c383000u, 0x4c484440u};
__device__ __forceinline__ v2i e2m1x8_to_e4m3(unsigned int wv) {
    const unsigned int t0 = kMag0[0], t1 = kMag0[1];
    const unsigned int ev = wv & 0x0F0F0F0Fu;
    const unsigned int od = (wv >> 4) & 0x0F0F0F0Fu;
    const unsigned int be = __builtin_amdgcn_perm(t1, t0, ev & 0x07070707u) | ((ev & 0x08080808u) << 4);
    const unsigned int bo = __builtin_amdgcn_perm(t1, t0, od & 0x07070707u) | ((od & 0x08080808u) << 4);
    v2i out;
    out[0] = (int)__builtin_amdgcn_perm(bo, be, 0x05010400u);
    out[1] = (int)__builtin_amdgcn_perm(bo, be, 0x07030602u);
    return out;
}

// LDS-only workgroup barrier (K:169-171): publishes LDS traffic without draining global loads in flight.
__device__ __forceinline__ void lds_barrier() {
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
}

__device__ __forceinline__ void wave_sync() {   // per-wave staging hand-off (K:727-731)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

// Tile configs: TM, TN (16x16 tiles per wave), WM, WN (waves). BM = WM*TM*16 rows (64 or 128),
// BN = WN*TN*16 columns. BM = 128 workgroups take two 64-row routing blocks of one expert (see the header note).
struct PfCfg { int TM, TN, WM, WN; };
constexpr PfCfg kPfCfg[] = {
    {2, 2, 2, 2},   // 0: 64 x 64,   4 waves
    {2, 2, 2, 4},   // 1: 64 x 128,  8 waves  (default for avg tokens/expert < 96)
    {4, 2, 1, 4},   // 2: 64 x 128,  4 waves, 64 x 32 wave tiles
    {2, 4, 4, 2},   // 3: 128 x 128, 8 waves, 32 x 64 wave tiles  (default for avg tokens/expert >= 96)
    {2, 4, 2, 4},   // 4: 64 x 256,  8 waves, 32 x 64 wave tiles
};
constexpr int kPfNumCfg = 6;   // G83: f16 path configs 0..5 (the hilo path keeps 0..4)

constexpr int pf_bm(const PfCfg& c) { return c.WM * c.TM * 16; }
constexpr int pf_bn(const PfCfg& c) { return c.WN * c.TN * 16; }
constexpr int pf_nt(const PfCfg& c) { return c.WM * c.WN * WAVE32; }

// LDS bytes for a configuration (slabs: 2 buffers; epilogue stage shares the slab region; row tables after it).
constexpr size_t pf_smem_bytes(const PfCfg& c, bool hilo, bool ml8) {
    const int BM = pf_bm(c), BN = pf_bn(c), G = ml8 ? 2 : 4, NA = hilo ? 2 : 1;
    const size_t sa = (size_t)NA * BM * (64 + 8), sw = (size_t)BN * 64, ss = (size_t)BN * G * 4;
    const size_t buf = sa + sw + ss;
    const size_t stage = (size_t)c.WM * c.WN * c.TM * 16 * PF_SPITCH;
    const size_t slabs = 2 * buf;
    return (slabs > stage ? slabs : stage) + (size_t)BM * 8;
}

// Shared kernel. TM/TN/WM/WN: tile config; HILO: two activation halves; ML8: ML8_FP8 weights (else NVFP4).
template <int TM, int TN, int WM, int WN, bool HILO, bool ML8>
__global__ void __launch_bounds__(WM * WN * WAVE32) nvfp4r_prefill_kernel(
    const uint8_t* __restrict__ A_hi, const uint8_t* __restrict__ A_lo, const float* __restrict__ As,
    const unsigned char* __restrict__ packed, int64_t estride, int off_s, int off_g,
    const float* __restrict__ topk_w, float* __restrict__ C, const int* __restrict__ sorted_ids,
    const int* __restrict__ expert_ids, const int* __restrict__ ntpp, int a_row_div, int K, int N, int numel, int w16,
    int gs, int s16) {
    constexpr int BK = 64;
    constexpr int BM = WM * TM * 16, BN = WN * TN * 16, NT = WM * WN * WAVE32;
    constexpr int ASTR = BK + 8;                       // padded A row stride: conflict-free 8 B fragment reads
    constexpr int KSPS = BK / 16;                      // WMMA K steps per slab
    constexpr int SPG = ML8 ? 2 : 1;                   // K steps per scale group (ML8: 32 K; NVFP4: 16 K)
    constexpr int G = KSPS / SPG;                      // scale groups per slab
    constexpr int NA = HILO ? 2 : 1;                   // activation halves in LDS
    constexpr int ACH = BM * (BK / 16) / NT;           // 16 B A chunks per thread per slab per half
    constexpr int WCH = (ML8 ? BN * 4 : BN * 2) / NT;  // 16 B weight chunks per thread per slab
    constexpr int SCH = BN * G / NT;                   // scale values per thread per slab
    constexpr int WSTEP = ML8 ? 256 : 128;             // blob bytes per (n-tile, K step)
    constexpr int WSLAB = KSPS * WSTEP;                // blob bytes per (n-tile, slab)
    constexpr int SA_BYTES = NA * BM * ASTR;
    constexpr int SW_BYTES = BN * BK;
    constexpr int SS_BYTES = BN * G * 4;               // fp32 scales [G][BN]
    constexpr int BUF_BYTES = SA_BYTES + SW_BYTES + SS_BYTES;
    constexpr int STAGE_BYTES = WM * WN * TM * 16 * PF_SPITCH;
    constexpr int TAB_OFF = (2 * BUF_BYTES > STAGE_BYTES) ? 2 * BUF_BYTES : STAGE_BYTES;
    static_assert(ACH >= 1 && ACH * NT == BM * (BK / 16), "A slab must split evenly over the threads");
    static_assert(WCH >= 1 && WCH * NT == (ML8 ? BN * 4 : BN * 2), "W slab must split evenly over the threads");
    static_assert(SCH >= 1 && SCH * NT == BN * G, "scale slab must split evenly over the threads");

    extern __shared__ __align__(16) unsigned char pf_smem[];
    int* const sRow = reinterpret_cast<int*>(pf_smem + TAB_OFF);
    float* const sSc = reinterpret_cast<float*>(sRow + BM);

    // Work item = 64-row routing block b (grid.y); BM = 128 items also cover block b+1 when it has the same expert.
    static_assert(BM == 64 || BM == 128, "prefill tile BM must be 64 or 128");
    const int bx = blockIdx.x, b = blockIdx.y;
    if (b * 64 >= ntpp[0]) return;
    const int e = expert_ids[b];
    if (e < 0) return;
    bool second = false;   // BM = 128: block b+1 is part of this item
    if constexpr (BM == 128) {
        // Blocks of one expert are consecutive (align tables). Count same-expert blocks before b; odd offset = the
        // leader (even offset) of this pair is b-1, so this workgroup exits. Uniform across the workgroup.
        int run = 0;
        while (b - run - 1 >= 0 && expert_ids[b - run - 1] == e) ++run;
        if (run & 1) return;
        second = (b + 1) * 64 < ntpp[0] && expert_ids[b + 1] == e;
    }
    const int first = sorted_ids[b * 64];
    if (first < 0 || first >= numel) return;

    const int tid = threadIdx.x, wave = tid / WAVE32, lane = tid % WAVE32;
    const int wm = wave / WN, wn = wave % WN;
    // Wave-level skip: rows >= 64 are dead when the second block is absent (their WMMAs are not issued).
    const bool wave_live = second || (wm * TM * 16 < 64);
    const int nlane = lane & 15, mhalf = (lane >> 4) * 8;
    const int ksteps = K / 16, ntmax = N / 16 - 1;
    const int nt0 = bx * (BN / 16);
    const unsigned char* const blob = packed + (size_t)e * (size_t)estride;
    const float* const Gv = ML8 ? nullptr : reinterpret_cast<const float*>(blob + off_g);

    // Row tables: sorted flat index per block row (-1 = padding, loaded as `first`), per-row output scale.
    for (int r = tid; r < BM; r += NT) {
        const int fl = (r < 64 || second) ? sorted_ids[b * 64 + r] : -1;
        const bool live = fl >= 0 && fl < numel;
        sRow[r] = live ? fl : -1;
        sSc[r] = live ? As[fl / a_row_div] * (topk_w ? topk_w[fl] : 1.f) : 0.f;
    }
    __syncthreads();

    // Staging geometry (hoisted). A chunk c = tid + q*NT -> (row c / 4, 16 B column c % 4) of the slab.
    unsigned a_src[ACH], a_dst[ACH];
#pragma unroll
    for (int q = 0; q < ACH; q++) {
        const int c = tid + q * NT, r = c / (BK / 16), c16 = c % (BK / 16);
        const int fl = sRow[r];
        a_src[q] = (unsigned)((fl < 0 ? first : fl) / a_row_div) * (unsigned)K + (unsigned)(c16 * 16);
        a_dst[q] = (unsigned)(r * ASTR + c16 * 16);
    }
    // Weight chunks: NVFP4 chunk = 4 u32 codes (one 16 B load, unpacked to 4 x 8 B fragment slots);
    // ML8 chunk = 16 B of e4m3 fragment bytes (stored as is). Both map to the LDS fragment order
    // ((ntl * KSPS + ks) * 32 + lane) * 8 B.
    unsigned w_src[WCH], w_dst[WCH];
#pragma unroll
    for (int q = 0; q < WCH; q++) {
        const int cc = tid + q * NT;
        if constexpr (ML8) {
            const int ntl = cc / 64, rem = cc % 64;
            const int ntg = nt0 + ntl < ntmax ? nt0 + ntl : ntmax;
            w_src[q] = (unsigned)(ntg * ksteps * 256 + rem * 16);
            w_dst[q] = (unsigned)(cc * 16);
        } else {
            const int sl = cc * 4, lane_ = sl % WAVE32, rest = sl / WAVE32;
            const int ks = rest % KSPS, ntl = rest / KSPS;
            const int ntg = nt0 + ntl < ntmax ? nt0 + ntl : ntmax;
            w_src[q] = (unsigned)((ntg * ksteps + ks) * WAVE32 * 4 + lane_ * 4);
            w_dst[q] = (unsigned)((ntl * KSPS + ks) * WAVE32 * 8 + lane_ * 8);
            // W16 (KSPS == 4 = one quad per slab): the same 16 source bytes are one lane's 4 K steps
            if (w16) w_dst[q] = (unsigned)((ntl * KSPS * WAVE32 + (cc % WAVE32)) * 8);
        }
    }
    // Scale values t = tid + it*NT -> (group t / BN, column t % BN): element index g*N + n within a slab's groups.
    unsigned s_src[SCH];
#pragma unroll
    for (int it = 0; it < SCH; it++) {
        const int t = tid + it * NT, g = t / BN, nl = t % BN;
        const int ntg = nt0 + nl / 16 < ntmax ? nt0 + nl / 16 : ntmax;
        s_src[it] = (unsigned)(g * N + ntg * 16 + (nl & 15));
        if (!ML8 && w16) s_src[it] = (unsigned)((ntg * (K / 64) * 16 + (nl & 15)) * 4 + g);   // W16: slab = quad
    }
    const unsigned s_slab = (!ML8 && w16) ? 64u : (unsigned)(G * N);
    const unsigned w_rstr = w16 ? (unsigned)(WAVE32 * 8) : 8u;

    v8f acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; i++)
#pragma unroll
        for (int j = 0; j < TN; j++) acc[i][j] = (v8f)(0.f);

    uint4 pa[NA][ACH];
    uint4 pw[WCH];
    float ps[SCH];
    const int nslabs = K / BK;

    // Global loads of slab s into registers.
    auto gload = [&](int s) {
#pragma unroll
        for (int q = 0; q < ACH; q++) pa[0][q] = *(const uint4*)(A_hi + a_src[q] + (unsigned)(s * BK));
        if constexpr (HILO) {
#pragma unroll
            for (int q = 0; q < ACH; q++) pa[1][q] = *(const uint4*)(A_lo + a_src[q] + (unsigned)(s * BK));
        }
#pragma unroll
        for (int q = 0; q < WCH; q++) pw[q] = *(const uint4*)(blob + w_src[q] + (unsigned)(s * WSLAB));
#pragma unroll
        for (int it = 0; it < SCH; it++) {
            if constexpr (ML8) {
                // ML8 scale: fp32, or fp16 bits widened exactly (s16; ml8fp8_moe_layout.h)
                ps[it] = ml8fp8m_scale_f32(blob + off_s, s_src[it] + (unsigned)(s * G * N), s16 != 0);
            } else {
                ps[it] = __builtin_amdgcn_cvt_f32_fp8((int)blob[off_s + s_src[it] + (unsigned)s * s_slab], 0);
            }
        }
    };
    // Registers -> LDS buffer bb (one barrier later the slab is visible to all waves).
    auto sstore = [&](unsigned char* bb) {
#pragma unroll
        for (int q = 0; q < ACH; q++) {
            const uint4 v = pa[0][q];
            *(uint2*)(bb + a_dst[q]) = make_uint2(v.x, v.y);
            *(uint2*)(bb + a_dst[q] + 8) = make_uint2(v.z, v.w);
        }
        if constexpr (HILO) {
#pragma unroll
            for (int q = 0; q < ACH; q++) {
                const uint4 v = pa[1][q];
                *(uint2*)(bb + BM * ASTR + a_dst[q]) = make_uint2(v.x, v.y);
                *(uint2*)(bb + BM * ASTR + a_dst[q] + 8) = make_uint2(v.z, v.w);
            }
        }
#pragma unroll
        for (int q = 0; q < WCH; q++) {
            const uint4 v = pw[q];
            if constexpr (ML8) {
                *(uint2*)(bb + SA_BYTES + w_dst[q]) = make_uint2(v.x, v.y);
                *(uint2*)(bb + SA_BYTES + w_dst[q] + 8) = make_uint2(v.z, v.w);
            } else {
                const unsigned int w32[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    const v2i o = e2m1x8_to_e4m3(w32[r]);
                    *(uint2*)(bb + SA_BYTES + w_dst[q] + r * w_rstr) = make_uint2((unsigned)o[0], (unsigned)o[1]);
                }
            }
        }
#pragma unroll
        for (int it = 0; it < SCH; it++) {
            const int t = tid + it * NT;
            *(float*)(bb + SA_BYTES + SW_BYTES + 4 * t) = ps[it];
        }
    };

    // Fragments of one scale group: A (hi, lo) x TM, B x TN, scale x TN. Read one group ahead of its WMMAs.
    struct Frag {
        v2i ah[SPG][TM];
        v2i al[HILO ? SPG : 1][HILO ? TM : 1];
        v2i wf[SPG][TN];
        float sb[TN];
    };
    auto fload = [&](const unsigned char* bb, int gg, Frag& f) {
#pragma unroll
        for (int sidx = 0; sidx < SPG; sidx++) {
            const int kk = gg * SPG + sidx;
#pragma unroll
            for (int i = 0; i < TM; i++)
                f.ah[sidx][i] = *(const v2i*)(bb + (wm * TM * 16 + i * 16 + nlane) * ASTR + mhalf + kk * 16);
            if constexpr (HILO) {
#pragma unroll
                for (int i = 0; i < TM; i++)
                    f.al[sidx][i] = *(const v2i*)(bb + BM * ASTR + (wm * TM * 16 + i * 16 + nlane) * ASTR + mhalf + kk * 16);
            }
#pragma unroll
            for (int j = 0; j < TN; j++)
                f.wf[sidx][j] = *(const v2i*)(bb + SA_BYTES + ((wn * TN + j) * KSPS + kk) * 256 + lane * 8);
        }
#pragma unroll
        for (int j = 0; j < TN; j++)
            f.sb[j] = *(const float*)(bb + SA_BYTES + SW_BYTES + 4 * (gg * BN + (wn * TN + j) * 16 + nlane));
    };
    // One scale group's WMMAs: unscaled fp8 partials per output tile, scaled into acc (fmaf, -ffp-contract=off).
    auto fcompute = [&](const Frag& f) {
#pragma unroll
        for (int j = 0; j < TN; j++) {
            v8f t[TM];
#pragma unroll
            for (int i = 0; i < TM; i++) t[i] = (v8f)(0.f);
#pragma unroll
            for (int sidx = 0; sidx < SPG; sidx++) {
#pragma unroll
                for (int i = 0; i < TM; i++) {
                    t[i] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(f.ah[sidx][i], f.wf[sidx][j], t[i]);
                    if constexpr (HILO)
                        t[i] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(f.al[sidx][i], f.wf[sidx][j], t[i]);
                }
            }
#pragma unroll
            for (int i = 0; i < TM; i++)
#pragma unroll
                for (int q = 0; q < 8; q++) acc[i][j][q] = fmaf(t[i][q], f.sb[j], acc[i][j][q]);
        }
    };

    // Double-buffered slab loop: store slab s into buffer s&1, ONE barrier publishes it (the buffer was last read in
    // slab s-2, and every wave passed this barrier only after finishing slab s-1); issue the global loads of s+1.
    gload(0);
    for (int s = 0; s < nslabs; s++) {
        unsigned char* const bb = pf_smem + (s & 1) * BUF_BYTES;
        sstore(bb);
        lds_barrier();
        if (s + 1 < nslabs) gload(s + 1);
        Frag cur, nxt;
        fload(bb, 0, cur);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int gg = 0; gg < G; gg++) {
            if (gg + 1 < G) {
                fload(bb, gg + 1, nxt);
                __builtin_amdgcn_sched_barrier(0);
            }
            if (wave_live) fcompute(cur);
            if (gg + 1 < G) cur = nxt;
        }
    }

    // Epilogue: each wave stages its TM*16 x 16 column strip in LDS (f32, 80 B rows), then stores 16 B row chunks
    // to the rows of the real slots (K:685-690 staged epilogue, f32 output).
    __syncthreads();
    unsigned char* const stg = pf_smem + wave * (TM * 16 * PF_SPITCH);
#pragma unroll
    for (int j = 0; j < TN; j++) {
        const int ntile = nt0 + wn * TN + j;
        const int n_col = ntile * 16 + nlane;
        const float wg = ML8 ? 1.f : (n_col < N ? Gv[nvfp4r_g_index(n_col, gs != 0)] : 0.f);
#pragma unroll
        for (int i = 0; i < TM; i++)
#pragma unroll
            for (int q = 0; q < 8; q++) {
                const int row = i * 16 + mhalf + q;
                const float v = acc[i][j][q] * (wg * sSc[wm * TM * 16 + row]);
                *(float*)(stg + row * PF_SPITCH + nlane * 4) = v;
            }
        wave_sync();
        const int nbase = ntile * 16;
        for (int c = lane; c < TM * 16 * 4; c += WAVE32) {
            const int row = c >> 2, part = c & 3;
            const int fr = sRow[wm * TM * 16 + row];
            const int n0 = nbase + part * 4;
            if (fr >= 0 && n0 < N)
                *reinterpret_cast<v4f*>(C + (size_t)fr * N + n0) =
                    *reinterpret_cast<const v4f*>(stg + row * PF_SPITCH + part * 16);
        }
        wave_sync();
    }
}

// ---- exact f16 weight path (RDNA4_NVFP4_PREFILL_F16=1), v2 ----
// Fragment layout, gfx12 wave32, 8 x _Float16 per lane (same convention as v1 and mt_pagedattn_wmma_fp8.cu):
//   A[m][k]: lane%16 = m, k = (lane/16)*8 + 0..7     activation rows, m = row within the 16-row tile
//   B[k][n]: lane%16 = n, k = (lane/16)*8 + 0..7     weight column n = tile*16 + lane%16
//   D[m][n]: lane%16 = n, m = (lane/16)*8 + 0..7     -> acc[i][j][q] is row i*16 + mhalf + q, column nlane
// The blob word for (tile, 16-K group g, lane) holds the 8 e2m1 codes of K = 16g + 8*(lane/16) + 0..7 for column
// tile*16 + lane%16 (nvfp4r_w_word / nvfp4r_w16_word), so one u32 global load is one lane's B fragment for group g.
//
// v2 structure: workgroup = one 64-row routing block x BN = WN*TN*16 columns. Wave w owns columns
// [w*TN*16, +TN*16) and ALL 64 rows (TM = 4 row tiles), so each wave runs TM*TN independent accumulator chains.
// A (64 rows x 64 K f16 per slab, row stride 144 B) is staged through LDS, double-buffered, one barrier per 64-K
// slab. B never goes through LDS: each wave loads its TN fragment words and scale bytes for the next whole slab (KSL groups) into a second
// register set; each fragment is unpacked right before its WMMAs. Per output element the WMMA sequence is the v1 sequence (16-K groups in
// ascending order into one f32 accumulator), so the result is bit-identical to v1 for the same K.
//
// Configs (RDNA4_NVFP4_PREFILL_CFG, F16 path only; the fp8 path's kPfCfg table is not used here):
//   0: TN = 2, WN = 4   BN 128, 128 threads, 8 chains/wave (default; also auto (-1) and out-of-range values)
//   1: TN = 4, WN = 2   BN 128,  64 threads, 16 chains/wave
//   2: TN = 2, WN = 8   BN 256, 256 threads,  8 chains/wave
constexpr int PF16_TM = 4;                            // 64 rows / 16
constexpr int PF16_BM = 64;                           // routing rows per workgroup (one 64-row block)
constexpr int PF16_BKA = 64;                          // K per LDS slab
constexpr int PF16_KSL = PF16_BKA / 16;               // 16-K groups per slab
constexpr int PF16_ASTR = PF16_BKA + 8;               // halves per padded A row: 144 B (16 B aligned)
constexpr int PF16_ABUF = PF16_BM * PF16_ASTR * 2;    // bytes per A slab buffer (9216)
constexpr int PF16_QNT = 256;                         // threads per activation row in the quant kernel

// LDS: two A slabs or the epilogue stage (WN waves x TM*16 rows x PF_SPITCH), whichever is larger, then the row tables.
constexpr size_t pf16_smem_bytes(int WN) {
    const size_t slabs = 2 * (size_t)PF16_ABUF;
    const size_t stage = (size_t)WN * PF16_TM * 16 * PF_SPITCH;
    return (slabs > stage ? slabs : stage) + (size_t)PF16_BM * 8;
}

// Activation rows -> f16 with a per-row power-of-two scale: A16 = f16(x * 2^-k), a2 = 2^k, with k chosen so the row
// amax lands in [2^13, 2^14) (k = frexp exponent - 14). Scaling by a power of two is exact; the row is x = A16 * a2 up
// to the f16 rounding of each element. One block per row, PF16_QNT threads.
__global__ void __launch_bounds__(PF16_QNT) nvfp4_f16_quant_kernel(const float* __restrict__ x, int64_t ld, int K,
                                                                   _Float16* __restrict__ A16,
                                                                   float* __restrict__ a2) {
    __shared__ float red[PF16_QNT / WAVE32];
    const int row = blockIdx.x, tid = threadIdx.x;
    const float* const xr = x + (int64_t)row * ld;
    float amax = 0.f;
    for (int k = tid; k < K; k += PF16_QNT) amax = fmaxf(amax, fabsf(xr[k]));
    for (int o = WAVE32 / 2; o; o >>= 1) amax = fmaxf(amax, __shfl_down(amax, o, WAVE32));
    if ((tid & (WAVE32 - 1)) == 0) red[tid / WAVE32] = amax;
    __syncthreads();
    if (tid == 0) {
        float v = 0.f;
        for (int w = 0; w < PF16_QNT / WAVE32; w++) v = fmaxf(v, red[w]);
        red[0] = v;
    }
    __syncthreads();
    const float am = red[0];
    int ee = 0;
    frexpf(am, &ee);                                 // am = m * 2^ee with m in [0.5, 1); am = 0 gives ee = 0
    const int k2 = am > 0.f ? ee - 14 : 0;           // am * 2^-k2 in [2^13, 2^14)
    if (tid == 0) a2[row] = ldexpf(1.f, k2);
    _Float16* const ar = A16 + (int64_t)row * K;
    for (int k = tid; k < K; k += PF16_QNT) ar[k] = (_Float16)ldexpf(xr[k], -k2);
}

// IKF prefill fold: the same quant with the activation computed from the gate/up GEMM output (ikf_situ, bit-identical
// arithmetic): row r of gu holds [gate F | up F]; x[r][f] = beta*tanh(g/beta)*sigmoid(g) * (lb > 0 ? lb*tanh(u/lb) : u) * w[r].
// K = F <= PF16_QNT * PF16_SITU_MAXE. The row values stay in registers between the amax and the write.
constexpr int PF16_SITU_MAXE = 8;
__global__ void __launch_bounds__(PF16_QNT) nvfp4_f16_quant_situ_kernel(const float* __restrict__ gu, const float* __restrict__ w,
                                                                        float beta, float lb, int K, _Float16* __restrict__ A16,
                                                                        float* __restrict__ a2) {
    __shared__ float red[PF16_QNT / WAVE32];
    const int row = blockIdx.x, tid = threadIdx.x;
    const float* const gr = gu + (int64_t)row * 2 * K;
    const float wr = w[row];
    float hv[PF16_SITU_MAXE];
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < PF16_SITU_MAXE; i++) {
        const int k = tid + i * PF16_QNT;
        hv[i] = 0.f;
        if (k < K) {
            const float g = gr[k];
            float u = gr[K + k];
            const float act = beta * tanhf(g / beta) * (1.0f / (1.0f + expf(-g)));
            if (lb > 0.0f) u = lb * tanhf(u / lb);
            hv[i] = act * u * wr;
            amax = fmaxf(amax, fabsf(hv[i]));
        }
    }
    for (int o = WAVE32 / 2; o; o >>= 1) amax = fmaxf(amax, __shfl_down(amax, o, WAVE32));
    if ((tid & (WAVE32 - 1)) == 0) red[tid / WAVE32] = amax;
    __syncthreads();
    if (tid == 0) {
        float v = 0.f;
        for (int q = 0; q < PF16_QNT / WAVE32; q++) v = fmaxf(v, red[q]);
        red[0] = v;
    }
    __syncthreads();
    const float am = red[0];
    int ee = 0;
    frexpf(am, &ee);
    const int k2 = am > 0.f ? ee - 14 : 0;
    if (tid == 0) a2[row] = ldexpf(1.f, k2);
    _Float16* const ar = A16 + (int64_t)row * K;
#pragma unroll
    for (int i = 0; i < PF16_SITU_MAXE; i++) {
        const int k = tid + i * PF16_QNT;
        if (k < K) ar[k] = (_Float16)ldexpf(hv[i], -k2);
    }
}

// Per-lane B fragments of one 16-K slab: for each of the PF16_KSL groups, TN u32 code words and TN raw e4m3 scale
// bytes (one u8 per entry: packing would need a shift on each loaded value, which forces a wait at load time).
template <int TN>
struct PfB16Set {
    unsigned w[PF16_KSL][TN];
    unsigned sb[PF16_KSL][TN];
};

typedef _Float16 h2_t __attribute__((ext_vector_type(2)));
typedef unsigned u4_t __attribute__((ext_vector_type(4)));

// ---- e2m1 -> f16 by table (exact) ----
// Code magnitude m (bits 0..2) -> |value| = {0, 0.5, 1, 1.5, 2, 3, 4, 6} -> f16 bits {0000, 3800, 3C00, 3E00, 4000,
// 4200, 4400, 4600}. Every one has a zero low byte, so only the high bytes are tabled:
//   H[m] = {00, 38, 3C, 3E, 40, 42, 44, 46}; the sign (code bit 3) goes to bit 7 of the high byte (f16 bit 15).
// __builtin_amdgcn_perm(S0, S1, sel) selects byte sel of {S1 bytes 0..3, S0 bytes 4..7}, so S1 = H[0..3] and
// S0 = H[4..7] (same convention as the e2m1 -> e4m3 table of e2m1x8_to_e4m3).
constexpr unsigned kE2M1Hi0 = 0x3E3C3800u;   // H[0..3]
constexpr unsigned kE2M1Hi1 = 0x46444240u;   // H[4..7]

// Four codes, one per byte of x (magnitude bits 0..2, sign bit 3) -> their four high bytes.
__device__ __forceinline__ unsigned e2m1x4_hi(unsigned x) {
    return __builtin_amdgcn_perm(kE2M1Hi1, kE2M1Hi0, x & 0x07070707u) | ((x & 0x08080808u) << 4);
}

// Eight codes of one u32 (nibble j = element j, same element order as e2m1x8_to_e4m3) -> 4 dwords of packed f16
// pairs, dword k = (element 2k in the low half, element 2k+1 in the high half). He_k is the high byte of element 2k
// and Ho_k that of element 2k+1, so dword k = [00, He_k, 00, Ho_k]. perm(Ho, He, sel) with sel byte 1 = k (He_k) and
// sel byte 3 = 4+k (Ho_k) fills bytes 1 and 3; the mask clears bytes 0 and 2, which hold the zero low bytes.
__device__ __forceinline__ u4_t e2m1x8_to_f16x8(unsigned wv) {
    const unsigned He = e2m1x4_hi(wv & 0x0F0F0F0Fu);          // elements 0, 2, 4, 6
    const unsigned Ho = e2m1x4_hi((wv >> 4) & 0x0F0F0F0Fu);   // elements 1, 3, 5, 7
    u4_t r;
    r[0] = __builtin_amdgcn_perm(Ho, He, 0x04000000u) & 0xFF00FF00u;
    r[1] = __builtin_amdgcn_perm(Ho, He, 0x05000100u) & 0xFF00FF00u;
    r[2] = __builtin_amdgcn_perm(Ho, He, 0x06000200u) & 0xFF00FF00u;
    r[3] = __builtin_amdgcn_perm(Ho, He, 0x07000300u) & 0xFF00FF00u;
    return r;
}

// One B fragment (8 f16 per lane): LUT e2m1 -> f16, times the f16 block scale, two packed multiplies.
// Exactness (matches v1's f16(f32 product) bit for bit):
//  - an e2m1 magnitude is 0 or 2^e * {1, 1.5} (<= 2 significant bits);
//  - the scale is an e4m3 value (<= 4 significant bits), and cvt_f32_fp8 -> f16 is exact for every e4m3 value
//    (e4m3 range is 2^-9 .. 448 with <= 4 significant bits, all inside f16 normals);
//  - so the product has <= 6 significant bits and magnitude in [0.5 * 2^-9, 6 * 448] = [2^-10, 2688], inside the f16
//    normal range [2^-14, 65504]. An exact product needs no rounding, so the f16 result equals v1's f16(f32 product).
//  - zero codes keep their sign: code 0x8 is -0, -0 * scale = -0 (or +0 for a negative scale), same as v1.
__device__ __forceinline__ h8_t pf16_b_frag(unsigned w, unsigned sb) {
    const u4_t d = e2m1x8_to_f16x8(w);
    const _Float16 sc = (_Float16)__builtin_amdgcn_cvt_f32_fp8((int)sb, 0);
    h8_t v = __builtin_bit_cast(h8_t, d);
    return v * sc;
}

// Exact f16 weight GEMM, v2 (see the header comment above). Same work-item, grid and epilogue structure as v1 with
// BM = 64 only: no BM = 128 pairing, every wave is live. Dead rows (padding) load the block's first row and are
// masked at the store (sRow < 0).
template <int TN, int WN>
__global__ void __launch_bounds__(WN * WAVE32) nvfp4_f16_prefill_kernel(
    const _Float16* __restrict__ A16, const float* __restrict__ a2, const unsigned char* __restrict__ packed,
    int64_t estride, int off_s, int off_g, const float* __restrict__ topk_w, float* __restrict__ C,
    const int* __restrict__ sorted_ids, const int* __restrict__ expert_ids, const int* __restrict__ ntpp,
    int a_row_div, int K, int N, int numel, int w16, int gs) {
    constexpr int TM = PF16_TM, BM = PF16_BM, KSL = PF16_KSL, ASTR = PF16_ASTR;
    constexpr int BN = WN * TN * 16, NT = WN * WAVE32;
    constexpr int BUF_BYTES = PF16_ABUF;
    constexpr int ACH = BM * (PF16_BKA / 8) / NT;          // 16 B A chunks (8 halves) per thread per slab
    constexpr int STAGE_BYTES = WN * TM * 16 * PF_SPITCH;
    constexpr int TAB_OFF = (2 * BUF_BYTES > STAGE_BYTES) ? 2 * BUF_BYTES : STAGE_BYTES;
    static_assert(ACH >= 1 && ACH * NT == BM * (PF16_BKA / 8), "A slab must split evenly over the threads");
    static_assert(KSL % 4 == 0, "a slab holds whole W16 quads (4 groups)");
    static_assert(KSL % 2 == 0, "slab loop is unrolled by 2 (register sets alternate by slab parity)");

    extern __shared__ __align__(16) unsigned char pf_smem[];
    int* const sRow = reinterpret_cast<int*>(pf_smem + TAB_OFF);
    float* const sSc = reinterpret_cast<float*>(sRow + BM);

    const int bx = blockIdx.x, b = blockIdx.y;
    if (b * 64 >= ntpp[0]) return;
    const int e = expert_ids[b];
    if (e < 0) return;
    const int first = sorted_ids[b * 64];
    if (first < 0 || first >= numel) return;

    const int tid = threadIdx.x, wave = tid / WAVE32, lane = tid % WAVE32;
    const int wn = wave;   // wave w owns column tiles [w*TN, w*TN + TN) of the workgroup, all 64 rows
    const int nlane = lane & 15, mhalf = (lane >> 4) * 8;
    const int ksteps = K / 16, KQ = K / 64, ntmax = N / 16 - 1;
    const int nslabs = K / PF16_BKA;
    const int nt0 = bx * (BN / 16);
    const unsigned char* const blob = packed + (size_t)e * (size_t)estride;
    const float* const Gv = reinterpret_cast<const float*>(blob + off_g);

    // Global weight tile index per column tile of this wave (clamped: out-of-range tiles are never stored).
    int ntj[TN];
#pragma unroll
    for (int j = 0; j < TN; j++) ntj[j] = nt0 + wn * TN + j < ntmax ? nt0 + wn * TN + j : ntmax;

    // Row tables: sorted flat index per block row (-1 = padding), per-row output scale a2[row] * topk_w[flat].
    for (int r = tid; r < BM; r += NT) {
        const int fl = sorted_ids[b * 64 + r];
        const bool live = fl >= 0 && fl < numel;
        sRow[r] = live ? fl : -1;
        sSc[r] = live ? a2[fl / a_row_div] * (topk_w ? topk_w[fl] : 1.f) : 0.f;
    }
    __syncthreads();

    // A staging geometry: chunk c = tid + q*NT -> (row c / (BKA/8), 8 halves at (c % (BKA/8)) * 8) of the slab.
    unsigned a_src[ACH], a_dst[ACH];
#pragma unroll
    for (int q = 0; q < ACH; q++) {
        const int c = tid + q * NT, r = c / (PF16_BKA / 8), c8 = c % (PF16_BKA / 8);
        const int fl = sRow[r];
        a_src[q] = (unsigned)((fl < 0 ? first : fl) / a_row_div) * (unsigned)K + (unsigned)(c8 * 8);
        a_dst[q] = (unsigned)(r * ASTR * 2 + c8 * 16);
    }

    // B addressing, strength-reduced: per column tile, a 32-bit byte offset of this lane's word and scale byte for
    // group 0 of slab 0 (wofs, sofs). Per slab the offset advances by wslab / sslab, and per group by a constant that
    // depends only on gg (bload_slab). No 64-bit multiplies in the loop.
    //   Standard: word = (nt*K/16)*128 + g*128 + lane*4,       scale = off_s + g*N + nt*16 + nlane.
    //   W16:      word = (nt*K/64)*512 + (g/4)*512 + lane*16 + (g%4)*4,
    //             scale = off_s + (nt*K/64)*64 + (g/4)*64 + nlane*4 + g%4.
    unsigned wofs[TN], sofs[TN];
#pragma unroll
    for (int j = 0; j < TN; j++) {
        const unsigned nt = (unsigned)ntj[j];
        if (w16) {
            wofs[j] = nt * (unsigned)KQ * 512u + (unsigned)lane * 16u;
            sofs[j] = (unsigned)off_s + nt * (unsigned)KQ * 64u + (unsigned)nlane * 4u;
        } else {
            wofs[j] = nt * (unsigned)ksteps * 128u + (unsigned)lane * 4u;
            sofs[j] = (unsigned)off_s + nt * 16u + (unsigned)nlane;
        }
    }
    const unsigned wslab = w16 ? (unsigned)(KSL / 4) * 512u : (unsigned)KSL * 128u;
    const unsigned sslab = w16 ? (unsigned)(KSL / 4) * 64u : (unsigned)KSL * (unsigned)N;

    v8f acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; i++)
#pragma unroll
        for (int j = 0; j < TN; j++) acc[i][j] = (v8f)(0.f);

    uint4 pa[ACH];
    // B fragments of slab s (bs0 or bs1, by slab parity). Named sets, so every register index is a compile-time constant.
    PfB16Set<TN> bs0, bs1;

    // A chunks of slab s into registers (global).
    auto gloadA = [&](int s) {
#pragma unroll
        for (int q = 0; q < ACH; q++) pa[q] = *(const uint4*)(A16 + a_src[q] + (unsigned)(s * PF16_BKA));
    };
    // Registers -> LDS buffer.
    auto sstoreA = [&](unsigned char* bb) {
#pragma unroll
        for (int q = 0; q < ACH; q++) *(uint4*)(bb + a_dst[q]) = pa[q];
    };
    // All KSL groups of slab s for this lane, into set. Loads only; nothing here waits for them.
    auto bload_slab = [&](int s, PfB16Set<TN>& set) {
        const unsigned sw = (unsigned)s * wslab, ss = (unsigned)s * sslab;
#pragma unroll
        for (int gg = 0; gg < KSL; gg++) {
            const unsigned wg = w16 ? (unsigned)((gg / 4) * 512 + (gg % 4) * 4) : (unsigned)gg * 128u;
            const unsigned sg = w16 ? (unsigned)((gg / 4) * 64 + (gg % 4)) : (unsigned)gg * (unsigned)N;
#pragma unroll
            for (int j = 0; j < TN; j++) {
                set.w[gg][j] = *(const unsigned*)(blob + (wofs[j] + sw + wg));
                set.sb[gg][j] = blob[sofs[j] + ss + sg];
            }
        }
    };
    // One slab s: publish it (sstore, barrier), issue the loads of slab s+1 (A to registers, all its B into nxt), then
    // run the KSL groups of slab s from cur (each B fragment is converted right before its WMMAs).
    auto step = [&](int s, PfB16Set<TN>& cur, PfB16Set<TN>& nxt) {
        unsigned char* const bb = pf_smem + (s & 1) * BUF_BYTES;
        // Publish slab s. Its buffer was last read in slab s-2, and every wave passed the barrier of slab s-1 only
        // after finishing slab s-2.
        sstoreA(bb);
        lds_barrier();
        if (s + 1 < nslabs) {
            gloadA(s + 1);
            bload_slab(s + 1, nxt);
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int gg = 0; gg < KSL; gg++) {
            h8_t af[TM];
#pragma unroll
            for (int i = 0; i < TM; i++)
                af[i] = *(const h8_t*)(bb + (i * 16 + nlane) * ASTR * 2 + (gg * 16 + mhalf) * 2);
            h8_t bf[TN];
#pragma unroll
            for (int j = 0; j < TN; j++) bf[j] = pf16_b_frag(cur.w[gg][j], cur.sb[gg][j]);
            // j outer, i inner: consecutive WMMAs hit different accumulators.
#pragma unroll
            for (int j = 0; j < TN; j++)
#pragma unroll
                for (int i = 0; i < TM; i++)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af[i], bf[j], acc[i][j]);
        }
    };

    // Prologue: A of slab 0 to registers, B of slab 0 into bs0. Then slab loop, unrolled by 2 so set and buffer
    // parities are compile-time per copy.
    gloadA(0);
    bload_slab(0, bs0);
    for (int s = 0; s < nslabs; s += 2) {
        step(s, bs0, bs1);
        if (s + 1 < nslabs) step(s + 1, bs1, bs0);
    }

    // Epilogue: as v1 (per-wave f32 staging in the slab region, 16 B row chunks to the rows of real slots).
    __syncthreads();
    unsigned char* const stg = pf_smem + wave * (TM * 16 * PF_SPITCH);
#pragma unroll
    for (int j = 0; j < TN; j++) {
        const int ntile = nt0 + wn * TN + j;
        const int n_col = ntile * 16 + nlane;
        const float wg = n_col < N ? Gv[nvfp4r_g_index(n_col, gs != 0)] : 0.f;
#pragma unroll
        for (int i = 0; i < TM; i++)
#pragma unroll
            for (int q = 0; q < 8; q++) {
                const int row = i * 16 + mhalf + q;
                *(float*)(stg + row * PF_SPITCH + nlane * 4) = acc[i][j][q] * (wg * sSc[row]);
            }
        wave_sync();
        const int nbase = ntile * 16;
        for (int c = lane; c < TM * 16 * 4; c += WAVE32) {
            const int row = c >> 2, part = c & 3;
            const int fr = sRow[row];
            const int n0 = nbase + part * 4;
            if (fr >= 0 && n0 < N)
                *reinterpret_cast<v4f*>(C + (size_t)fr * N + n0) =
                    *reinterpret_cast<const v4f*>(stg + row * PF_SPITCH + part * 16);
        }
        wave_sync();
    }
}

template <int TN, int WN>
bool pf16_launch(const _Float16* A16, const float* a2, const unsigned char* packed, int64_t estride, int off_s,
                 int off_g, const float* topk_w, float* dst, const int* sorted_ids, const int* expert_ids,
                 const int* ntpp, int a_row_div, int K, int N, int numel, int max_blocks, hipStream_t stream) {
    constexpr int BN = WN * TN * 16, NT = WN * WAVE32;
    const size_t smem = pf16_smem_bytes(WN);
    if (smem > 64 * 1024) return false;
    const dim3 grid((N / 16 + BN / 16 - 1) / (BN / 16), (unsigned)max_blocks), block(NT);
    hipLaunchKernelGGL((nvfp4_f16_prefill_kernel<TN, WN>), grid, block, smem, stream, A16, a2, packed, estride, off_s,
                       off_g, topk_w, dst, sorted_ids, expert_ids, ntpp, a_row_div, K, N, numel,
                       nvfp4r_w16_env() ? 1 : 0, nvfp4r_gs_env() ? 1 : 0);
    return hipGetLastError() == hipSuccess;
}

// cfg: RDNA4_NVFP4_PREFILL_CFG value (-1 = auto). 1 -> (TN 4, WN 2), 2 -> (TN 2, WN 8); 0, auto and any other value
// -> (TN 2, WN 4).
bool pf16_dispatch(int cfg, const _Float16* A16, const float* a2, const unsigned char* packed, int64_t estride,
                   int off_s, int off_g, const float* topk_w, float* dst, const int* sorted_ids, const int* expert_ids,
                   const int* ntpp, int a_row_div, int K, int N, int numel, int max_blocks, hipStream_t stream) {
#define PF16_L(TN, WN)                                                                                              \
    pf16_launch<TN, WN>(A16, a2, packed, estride, off_s, off_g, topk_w, dst, sorted_ids, expert_ids, ntpp,        \
                        a_row_div, K, N, numel, max_blocks, stream)
    switch (cfg) {
        case 1: return PF16_L(4, 2);
        case 2: return PF16_L(2, 8);
        case 3: return PF16_L(1, 8);    // G83: more waves / narrower per-wave tiles for the TP2 expert slices
        case 4: return PF16_L(2, 16);
        case 5: return PF16_L(1, 16);
        default: return PF16_L(2, 4);
    }
#undef PF16_L
}

// ---- host glue ----

// Activation row pitch in floats for prep's `ld` (same mapping as gemm_nvfp4_radiance_moe.hip act_ld).
bool act_ld(bool bcast, int n_tok, int n_used, int K, int64_t x_nb1, int64_t x_nb2, int64_t& ld) {
    const int M = bcast ? n_tok : n_tok * n_used;
    if (M == 1) {
        ld = K;
        return true;
    }
    if (bcast) {
        if (x_nb2 <= 0 || x_nb2 % 4 != 0) return false;
        ld = x_nb2 / 4;
    } else if (n_tok == 1) {
        if (x_nb1 <= 0 || x_nb1 % 4 != 0) return false;
        ld = x_nb1 / 4;
    } else if (n_used == 1) {
        if (x_nb2 <= 0 || x_nb2 % 4 != 0) return false;
        ld = x_nb2 / 4;
    } else {
        if (x_nb1 <= 0 || x_nb1 % 4 != 0 || x_nb2 != (int64_t)n_used * x_nb1) return false;
        ld = x_nb1 / 4;
    }
    return ld >= K;
}

constexpr size_t al256(size_t x) { return (x + 255) & ~(size_t)255; }

// Workspace carve-up of the decode path at MT = 4 (blk = 64), gemm_nvfp4_radiance_moe.hip make_layout.
struct PfLayout {
    size_t cap, off_eids, off_ntpp, off_ahi, off_alo, off_scale, total;
};
// rows: activation rows the quant writes (broadcast x, gate-up: n_tok; else n_tok * n_used).
bool pf_layout(int n_as, int n_used, int n_tok, int K, int rows, PfLayout& L) {
    const int blk = 64;
    const size_t cap = rdna4_nvfp4_radiance_align_cap(n_tok, n_used, n_as, blk);
    if (cap == 0 || cap % (size_t)blk != 0) return false;
    const size_t numel = (size_t)rows;
    L.cap = cap;
    size_t o = al256(cap * sizeof(int));  // sorted_ids at 0
    L.off_eids = o;
    o = al256(o + (cap / blk) * sizeof(int));
    L.off_ntpp = o;
    o = al256(o + sizeof(int));
    L.off_ahi = o;
    o = al256(o + numel * (size_t)K);
    L.off_alo = o;
    o = al256(o + numel * (size_t)K);
    L.off_scale = o;
    o = al256(o + numel * sizeof(float));
    L.total = o;
    return true;
}

// Config / HILO policy: read once from the environment (no per-call getenv, graph-capture safe).
struct PfPolicy {
    int cfg;       // env override (RDNA4_NVFP4_PREFILL_CFG / RDNA4_ML8FP8_PREFILL_CFG, 0..kPfNumCfg-1), else -1 = auto
    bool hilo;     // RDNA4_*_PREFILL_HILO (1: hi + lo activations; 0: hi only)
    bool f16;      // RDNA4_NVFP4_PREFILL_F16=1: exact f16 weight path (NVFP4 only; ignored for ML8)
};
// Auto choice from the average routed rows per expert (n_tok*n_used / n_as): BM = 128 pays off once an expert
// fills more than one 64-row block on average (T = 2048 at Inkling shapes: 128 rows/expert; T = 512: 32).
// Threshold 96 is a guess until measured (see FP-A7b report).
int pf_auto_cfg(double avg_rows_per_expert) { (void) avg_rows_per_expert; return 1; }   // measured 2026-11-23: cfg 3/4 are not faster than cfg 1 at T=2048 (65.7/67.6 vs 69.0 TFLOP/s)

PfPolicy policy(bool ml8) {
    static const PfPolicy nv = [] {
        PfPolicy p{-1, true, false};
        if (const char* s = std::getenv("RDNA4_NVFP4_PREFILL_CFG")) { const int c = std::atoi(s); if (c >= 0 && c < kPfNumCfg) p.cfg = c; }
        if (const char* s = std::getenv("RDNA4_NVFP4_PREFILL_HILO")) p.hilo = s[0] != '0';
        if (const char* s = std::getenv("RDNA4_NVFP4_PREFILL_F16")) p.f16 = s[0] == '1';
        return p;
    }();
    static const PfPolicy ml = [] {
        PfPolicy p{-1, true, false};
        if (const char* s = std::getenv("RDNA4_ML8FP8_PREFILL_CFG")) { const int c = std::atoi(s); if (c >= 0 && c < kPfNumCfg) p.cfg = c; }
        if (const char* s = std::getenv("RDNA4_ML8FP8_PREFILL_HILO")) p.hilo = s[0] != '0';
        return p;
    }();
    return ml8 ? ml : nv;
}

template <int TM, int TN, int WM, int WN, bool HILO, bool ML8>
bool pf_launch(const PfCfg& c, const uint8_t* A_hi, const uint8_t* A_lo, const float* As,
               const unsigned char* packed, int64_t estride, int off_s, int off_g, const float* topk_w, float* dst,
               const int* sorted_ids, const int* expert_ids, const int* ntpp, int a_row_div, int K, int N, int numel,
               int max_blocks, hipStream_t stream) {
    constexpr int BN = WN * TN * 16, NT = WM * WN * WAVE32;
    const size_t smem = pf_smem_bytes(c, HILO, ML8);
    if (smem > 64 * 1024) return false;
    const dim3 grid((N / 16 + BN / 16 - 1) / (BN / 16), (unsigned)max_blocks), block(NT);
    hipLaunchKernelGGL((nvfp4r_prefill_kernel<TM, TN, WM, WN, HILO, ML8>), grid, block, smem, stream, A_hi, A_lo, As,
                       packed, estride, off_s, off_g, topk_w, dst, sorted_ids, expert_ids, ntpp, a_row_div, K, N,
                       numel, (!ML8 && nvfp4r_w16_env()) ? 1 : 0, nvfp4r_gs_env() ? 1 : 0,
                       ml8fp8m_s16_env() ? 1 : 0);
    return hipGetLastError() == hipSuccess;
}

template <bool HILO, bool ML8>
bool pf_dispatch(int cfg, const uint8_t* A_hi, const uint8_t* A_lo, const float* As, const unsigned char* packed,
                 int64_t estride, int off_s, int off_g, const float* topk_w, float* dst, const int* sorted_ids,
                 const int* expert_ids, const int* ntpp, int a_row_div, int K, int N, int numel, int max_blocks,
                 hipStream_t stream) {
#define PF_L(TM, TN, WM, WN)                                                                                        \
    pf_launch<TM, TN, WM, WN, HILO, ML8>(kPfCfg[cfg], A_hi, A_lo, As, packed, estride, off_s, off_g, topk_w, dst,  \
                                         sorted_ids, expert_ids, ntpp, a_row_div, K, N, numel, max_blocks, stream)
    switch (cfg) {
        case 0: return PF_L(2, 2, 2, 2);
        case 1: return PF_L(2, 2, 2, 4);
        case 2: return PF_L(4, 2, 1, 4);
        case 3: return PF_L(2, 4, 4, 2);
        case 4: return PF_L(2, 4, 2, 4);
        default: return false;
    }
#undef PF_L
}

// Shared host path. off_s / off_g: blob offsets of the scale region and the fp32 G region (NVFP4 only).
template <bool ML8>
bool pf_moe_host(const float* x, int64_t x_nb1, int64_t x_nb2, bool bcast, const int* ids, int n_as, int n_used,
                 int n_tok, const void* packed, int64_t estride, const float* topk_w, float* dst, int N, int K,
                 void* ws, size_t ws_bytes, int off_s, int off_g, hipStream_t stream,
                 const float* situ_w = nullptr, float situ_beta = 0.f, float situ_lb = 0.f) {
    if (!x || !ids || !packed || !dst || !ws) return false;
    // situ_w: x is the gate/up output [rows][2K] and the activation is computed in the quant (f16 path only)
    if (situ_w && (ML8 || !policy(ML8).f16 || bcast || K > PF16_QNT * PF16_SITU_MAXE)) return false;
    if (!(ML8 ? ml8fp8m_shape_ok(N, K) : nvfp4r_shape_ok(N, K)) || K % 128 != 0) return false;
    if (estride < (int64_t)(ML8 ? ml8fp8m_packed_bytes(N, K, ml8fp8m_s16_env()) : nvfp4r_packed_bytes(N, K, nvfp4r_gs_env())))
        return false;
    PfLayout L{};
    const int M = bcast ? n_tok : n_tok * n_used;   // activation rows (quant writes M rows of K)
    if (!pf_layout(n_as, n_used, n_tok, K, M, L)) return false;
    if (ws_bytes < L.total) return false;
    if (reinterpret_cast<uintptr_t>(ws) % 256 != 0) return false;
    const PfPolicy pol = policy(ML8);
    const int cfg = pol.cfg >= 0 ? pol.cfg : pf_auto_cfg((double)n_tok * n_used / n_as);
    int64_t ld = 0;
    if (!act_ld(bcast, n_tok, n_used, K, x_nb1, x_nb2, ld)) return false;

    char* base = static_cast<char*>(ws);
    int* sorted_ids = reinterpret_cast<int*>(base);
    int* expert_ids = reinterpret_cast<int*>(base + L.off_eids);
    int* ntpp = reinterpret_cast<int*>(base + L.off_ntpp);
    uint8_t* A_hi = reinterpret_cast<uint8_t*>(base + L.off_ahi);
    uint8_t* A_lo = reinterpret_cast<uint8_t*>(base + L.off_alo);
    float* a_scale = reinterpret_cast<float*>(base + L.off_scale);

    if (!ML8 && pol.f16) {
        // Exact f16 weights: tables from align only; f16 activation rows in the A_hi + A_lo region (2*numel*K bytes,
        // the same space the hi/lo pair takes) with the per-row power-of-two scale in a_scale.
        const int numel = n_tok * n_used;
        if (!rdna4_nvfp4_radiance_align(ids, n_tok, n_used, n_as, 64, sorted_ids, expert_ids, ntpp, stream)) return false;
        _Float16* const A16 = reinterpret_cast<_Float16*>(base + L.off_ahi);
        if (situ_w)
            hipLaunchKernelGGL(nvfp4_f16_quant_situ_kernel, dim3((unsigned)M), dim3(PF16_QNT), 0, stream, x, situ_w, situ_beta,
                               situ_lb, K, A16, a_scale);
        else
            hipLaunchKernelGGL(nvfp4_f16_quant_kernel, dim3((unsigned)M), dim3(PF16_QNT), 0, stream, x, ld, K, A16, a_scale);
        if (hipGetLastError() != hipSuccess) return false;
        return pf16_dispatch(pol.cfg, A16, a_scale, static_cast<const unsigned char*>(packed), estride, off_s, off_g, topk_w,
                             dst, sorted_ids, expert_ids, ntpp, bcast ? n_used : 1, K, N, numel,
                             static_cast<int>(L.cap / 64), stream);
    }

    // Routing tables + activation hi/lo quant (one launch, blk = 64 = the prefill tile's BM).
    if (!rdna4_nvfp4_radiance_prep(ids, n_tok, n_used, n_as, 64, sorted_ids, expert_ids, ntpp, x, ld, M, K, A_hi,
                                   A_lo, a_scale, stream))
        return false;

    const int a_row_div = bcast ? n_used : 1;
    const int numel = n_tok * n_used;
    const int max_blocks = static_cast<int>(L.cap / 64);
    const unsigned char* pk = static_cast<const unsigned char*>(packed);
    if (pol.hilo) {
        return ML8 ? pf_dispatch<true, true>(cfg, A_hi, A_lo, a_scale, pk, estride, off_s, off_g, topk_w, dst,
                                             sorted_ids, expert_ids, ntpp, a_row_div, K, N, numel, max_blocks, stream)
                   : pf_dispatch<true, false>(cfg, A_hi, A_lo, a_scale, pk, estride, off_s, off_g, topk_w, dst,
                                              sorted_ids, expert_ids, ntpp, a_row_div, K, N, numel, max_blocks, stream);
    }
    return ML8 ? pf_dispatch<false, true>(cfg, A_hi, A_lo, a_scale, pk, estride, off_s, off_g, topk_w, dst,
                                          sorted_ids, expert_ids, ntpp, a_row_div, K, N, numel, max_blocks, stream)
               : pf_dispatch<false, false>(cfg, A_hi, A_lo, a_scale, pk, estride, off_s, off_g, topk_w, dst,
                                           sorted_ids, expert_ids, ntpp, a_row_div, K, N, numel, max_blocks, stream);
}

}  // namespace

extern "C" {

bool rdna4_gemm_nvfp4_radiance_moe_prefill(const float* x, int64_t x_nb1, int64_t x_nb2, bool bcast, const int* ids,
                                           int n_as, int n_used, int n_tok, const void* packed, int64_t estride,
                                           const float* topk_w, float* dst, int N, int K, void* ws, size_t ws_bytes,
                                           hipStream_t stream) {
    return pf_moe_host<false>(x, x_nb1, x_nb2, bcast, ids, n_as, n_used, n_tok, packed, estride, topk_w, dst, N, K,
                              ws, ws_bytes, (int)nvfp4r_off_s(N, K), (int)nvfp4r_off_g(N, K), stream);
}

// down projection with the activation folded into the quant: gu = gate/up output [n_tok * n_used][2K], situ_w = route
// weight per pair (ikf_situ's w), beta / lb as ikf_situ. Returns false when the f16 path is not active (caller: situ + plain).
bool rdna4_gemm_nvfp4_radiance_moe_prefill_situ(const float* gu, const float* situ_w, float beta, float lb, const int* ids,
                                                int n_as, int n_used, int n_tok, const void* packed, int64_t estride,
                                                float* dst, int N, int K, void* ws, size_t ws_bytes, hipStream_t stream) {
    if (!situ_w) return false;
    return pf_moe_host<false>(gu, (int64_t)K * 4, (int64_t)n_used * K * 4, false, ids, n_as, n_used, n_tok, packed, estride,
                              nullptr, dst, N, K, ws, ws_bytes, (int)nvfp4r_off_s(N, K), (int)nvfp4r_off_g(N, K), stream, situ_w,
                              beta, lb);
}

bool rdna4_gemm_ml8fp8_moe_prefill(const float* x, int64_t x_nb1, int64_t x_nb2, bool bcast, const int* ids,
                                   int n_as, int n_used, int n_tok, const void* packed, int64_t estride,
                                   const float* topk_w, float* dst, int N, int K, void* ws, size_t ws_bytes,
                                   hipStream_t stream) {
    return pf_moe_host<true>(x, x_nb1, x_nb2, bcast, ids, n_as, n_used, n_tok, packed, estride, topk_w, dst, N, K,
                             ws, ws_bytes, (int)ml8fp8m_off_s(N, K), 0, stream);
}

// Workspace bytes of the prefill MoE path (rdna4_gemm_{nvfp4_radiance,ml8fp8}_moe_prefill, same layout for both) for one call:
// bcast = true for the gate-up GEMM (activation rows = n_tok), false for the down GEMM (rows = n_tok * n_used). 0: no layout.
size_t rdna4_nvfp4_radiance_pf_ws_bytes(int n_as, int n_used, int n_tok, int K, int bcast) {
    if (n_as <= 0 || n_used <= 0 || n_tok <= 0 || K <= 0) return 0;
    const int M = bcast ? n_tok : n_tok * n_used;
    PfLayout L{};
    if (!pf_layout(n_as, n_used, n_tok, K, M, L)) return 0;
    return L.total;
}

}  // extern "C"

#else
extern "C" size_t rdna4_nvfp4_radiance_pf_ws_bytes(int, int, int, int, int) { return 0; }
// Other-arch device pass: the launchers are never reached off gfx1201 (the dispatcher gates on the device arch).
extern "C" bool rdna4_gemm_nvfp4_radiance_moe_prefill(const float*, int64_t, int64_t, bool, const int*, int, int, int,
                                                      const void*, int64_t, const float*, float*, int, int, void*,
                                                      size_t, hipStream_t) {
    return false;
}
extern "C" bool rdna4_gemm_ml8fp8_moe_prefill(const float*, int64_t, int64_t, bool, const int*, int, int, int,
                                              const void*, int64_t, const float*, float*, int, int, void*, size_t,
                                              hipStream_t) {
    return false;
}
extern "C" bool rdna4_gemm_nvfp4_radiance_moe_prefill_situ(const float*, const float*, float, float, const int*, int, int, int,
                                                           const void*, int64_t, float*, int, int, void*, size_t, hipStream_t) {
    return false;
}
#endif   // __gfx1201__ || host pass
