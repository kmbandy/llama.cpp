// ik-moe-body.cuh -- body form (rdna4-fast/rfp-body.cuh) of the ik-moe.cu per-pair decode MoE kernels:
//   ikf_moe_gu<ET,D,F>        (gate_up, ik-moe.cu ikf_moe_gu_kernel)
//   ikf_moe_dn<ET,D,F>        (down, ik-moe.cu ikf_moe_dn_kernel)
//   ikf_moe_combine_grp       (slot sum of ik_dn_out, ik-moe.cu ikf_moe_combine_grp_k)
// Also the shared constants, dequant helpers and the ik_dn_out scratch used by the bodies. The grouped (T >= 2)
// legacy path stays in ik-moe.cu. Math is unchanged from ik-moe.cu.

#pragma once

#include "inkling-fast.h"
#include "../rdna4-fast/rfp-body.cuh"
#include "../aiter-integration/rdna4_fp8_gemm/nvfp4_radiance_layout.h"
#include "../aiter-integration/rdna4_fp8_gemm/ml8fp8_moe_layout.h"

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstddef>

namespace {

constexpr int IK_WAVE = 32;
constexpr int IK_WAVES = 8;
constexpr int IK_THREADS = IK_WAVE * IK_WAVES;   // 256
constexpr int IK_D = 2304;                        // model embedding width (instantiated shape)
constexpr int IK_F = 1152;                        // expert FFN width (instantiated shape)
constexpr int IK_DN_CHUNK = 24;                   // K groups prefetched per chunk in the down kernel
constexpr int IK_MAXP = 256;   // T*k pairs (T <= 16, k <= 16)
constexpr int IK_MAXM = 16;    // pairs per expert: at most one per token (top-k routes distinct experts), T <= 16

// ---- dequant ---------------------------------------------------------------------------------------------

// One u32 of 8 e2m1 codes (nibble j = element j of the 8-element K half) -> two u32 of 8 e4m3 bytes
// (byte j = element j, lo = elements 0..3, hi = 4..7). Ported from mxfp4_unpack8 (gemm_nvfp4_radiance.hip).
// e2m1 magnitudes 0,0.5,1,1.5,2,3,4,6 are e4m3 0x00,0x30,0x38,0x3c,0x40,0x44,0x48,0x4c.
__device__ __forceinline__ void ik_fp4x8_to_e4m3(uint32_t wv, uint32_t& lo, uint32_t& hi) {
    const uint32_t t0 = 0x3c383000u, t1 = 0x4c484440u;
    const uint32_t ev = wv & 0x0F0F0F0Fu;          // even elements 0,2,4,6 in bytes 0..3
    const uint32_t od = (wv >> 4) & 0x0F0F0F0Fu;   // odd elements 1,3,5,7
    const uint32_t be = __builtin_amdgcn_perm(t1, t0, ev & 0x07070707u) | ((ev & 0x08080808u) << 4);
    const uint32_t bo = __builtin_amdgcn_perm(t1, t0, od & 0x07070707u) | ((od & 0x08080808u) << 4);
    lo = __builtin_amdgcn_perm(bo, be, 0x05010400u);
    hi = __builtin_amdgcn_perm(bo, be, 0x07030602u);
}

// 4 e4m3 bytes -> 4 floats (hardware e4m3 -> f32 convert).
__device__ __forceinline__ void ik_e4m3x4_to_f32(uint32_t w, float* o) {
    o[0] = __builtin_amdgcn_cvt_f32_fp8((int)w, 0);
    o[1] = __builtin_amdgcn_cvt_f32_fp8((int)w, 1);
    o[2] = __builtin_amdgcn_cvt_f32_fp8((int)w, 2);
    o[3] = __builtin_amdgcn_cvt_f32_fp8((int)w, 3);
}

// NVFP4 fragment word -> 8 weight values (e2m1 * e4m3 is applied by the caller's group scale).
__device__ __forceinline__ void ik_fp4x8_to_f32(uint32_t wv, float* f) {
    uint32_t lo, hi;
    ik_fp4x8_to_e4m3(wv, lo, hi);
    ik_e4m3x4_to_f32(lo, f);
    ik_e4m3x4_to_f32(hi, f + 4);
}

// ML8 lane slot (8 e4m3 bytes, k%8 = byte index) -> 8 weight values.
__device__ __forceinline__ void ik_e4m3x8_to_f32(uint2 q, float* f) {
    ik_e4m3x4_to_f32(q.x, f);
    ik_e4m3x4_to_f32(q.y, f + 4);
}

// 8 consecutive activations starting at p (16-byte aligned).
__device__ __forceinline__ void ik_load_x8(const float* p, float* v) {
    const float4 a = *reinterpret_cast<const float4*>(p);
    const float4 b = *reinterpret_cast<const float4*>(p + 4);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

__device__ __forceinline__ float ik_e4m3_scale(uint32_t byte) {
    return __builtin_amdgcn_cvt_f32_fp8((int)byte, 0);
}

// NVFP4 W word (u32 index) and scale byte index of (16-row tile, row n, group g, lane): C1 order, or W16 (W = true)
template <bool W>
__device__ __forceinline__ size_t ik_nv_wi(int NG, int tile, int g, int lane) {
    if constexpr (W) return (((size_t)tile * (NG / 4) + (g >> 2)) * 32 + lane) * 4 + (g & 3);
    else             return ((size_t)tile * NG + g) * 32 + lane;
}
template <bool W>
__device__ __forceinline__ size_t ik_nv_si(int N, int NG, int g, int n) {
    if constexpr (W) return (((size_t)(n >> 4) * (NG / 4) + (g >> 2)) * 16 + (n & 15)) * 4 + (g & 3);
    else             return (size_t)g * N + n;
}

// Scratch of the grouped path: per-pair down outputs [P][D]. Shared by ik_moe_dn_grp (legacy, ik-moe.cu) and the
// combine body below; declared here so both see the same object within this translation unit.
__device__ float ik_dn_out[(size_t)IK_MAXP * IK_D];         // per-pair down outputs [P][D]

// ---- ikf_moe_gu<ET,D,F> (from ik-moe.cu ikf_moe_gu_kernel) -----------------------------------------------------
// Block (rt, p): output rows rt*16 .. +16 of gate and of up for pair p = t*k + s. K = D.
struct ikf_moe_gu_args {
    const uint8_t* const* gu_ptr;
    const float* x;
    const float* w;
    int k;
    float beta;
    float lb;
    float* h;
    int s16;   // ML8 scales are fp16 (RDNA4_ML8FP8_MOE_S16), set by the host wrapper from the env
    int gs;    // NVFP4 G is one scalar per expert (RDNA4_NVFP4_G_SCALAR)
};
struct ikf_moe_gu_lds {
    float s_g[IK_WAVES][16];
    float s_u[IK_WAVES][16];
};

template <int ET, int D, int F>
__device__ __forceinline__ void ikf_moe_gu_body(const ikf_moe_gu_args& a, const rfp_vb& vb, ikf_moe_gu_lds& s) {
    constexpr int N = 2 * F;            // rows of the fused matrix
    constexpr int NG = D / 16;          // 16-wide K groups per row
    constexpr int GPW = NG / IK_WAVES;  // K groups per wave
    static_assert(NG % IK_WAVES == 0, "K groups must split across the waves");

    const uint8_t* const* __restrict__ gu_ptr = a.gu_ptr;
    const float* __restrict__ x = a.x;
    const float* __restrict__ w = a.w;
    const int k = a.k;
    const float beta = a.beta, lb = a.lb;
    float* __restrict__ h = a.h;
    const bool s16 = a.s16 != 0, gs = a.gs != 0;

    const int rt = vb.x;                // 16-row tile of the gate (and of the up) half
    const int p = vb.y;                 // (token, slot) pair
    const int t = p / k;
    const uint8_t* __restrict__ blob = gu_ptr[p];
    const int tid = threadIdx.x, wave = tid / IK_WAVE, lane = tid % IK_WAVE;
    const int r = lane & 15, hh = lane >> 4;
    const int g0 = wave * GPW;
    const float* __restrict__ xr = x + (size_t)t * D + 8 * hh;

    const int tile_g = rt, tile_u = F / 16 + rt;   // 16-row tile indices in the fused [2F] matrix
    const int ng = rt * 16 + r;                    // gate row
    const int nu = F + rt * 16 + r;                // up row

    float ag = 0.f, au = 0.f;   // partial sums over this wave's groups, K half hh, row r

    if constexpr (ET != IKF_E_ML8FP8) {
        const uint32_t* __restrict__ Wp = reinterpret_cast<const uint32_t*>(blob);
        const uint8_t* __restrict__ Ws = blob + nvfp4r_off_s(N, D);
        uint32_t wg[GPW], wu[GPW];
        uint32_t sg[GPW], su[GPW];
#pragma unroll
        for (int i = 0; i < GPW; i++) {
            const int g = g0 + i;
            wg[i] = Wp[ik_nv_wi<ET == IKF_E_NVFP4W>(NG, tile_g, g, lane)];
            wu[i] = Wp[ik_nv_wi<ET == IKF_E_NVFP4W>(NG, tile_u, g, lane)];
            sg[i] = Ws[ik_nv_si<ET == IKF_E_NVFP4W>(N, NG, g, ng)];
            su[i] = Ws[ik_nv_si<ET == IKF_E_NVFP4W>(N, NG, g, nu)];
        }
#pragma unroll
        for (int i = 0; i < GPW; i++) {
            const int g = g0 + i;
            float xv[8], fg[8], fu[8];
            ik_load_x8(xr + 16 * g, xv);
            ik_fp4x8_to_f32(wg[i], fg);
            ik_fp4x8_to_f32(wu[i], fu);
            float pg = 0.f, pu = 0.f;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                pg = fmaf(fg[j], xv[j], pg);
                pu = fmaf(fu[j], xv[j], pu);
            }
            ag = fmaf(ik_e4m3_scale(sg[i]), pg, ag);
            au = fmaf(ik_e4m3_scale(su[i]), pu, au);
        }
    } else {  // IKF_E_ML8FP8
        const uint8_t* __restrict__ Sf = blob + ml8fp8m_off_s(N, D);
        uint2 qg[GPW], qu[GPW];
        float sgf[GPW], suf[GPW];
#pragma unroll
        for (int i = 0; i < GPW; i++) {
            const int g = g0 + i;
            qg[i] = *reinterpret_cast<const uint2*>(blob + ((size_t)tile_g * NG + g) * 256 + lane * 8);
            qu[i] = *reinterpret_cast<const uint2*>(blob + ((size_t)tile_u * NG + g) * 256 + lane * 8);
            sgf[i] = ml8fp8m_scale_f32(Sf, (size_t)(g >> 1) * N + ng, s16);   // fp32 scale per 32-K group
            suf[i] = ml8fp8m_scale_f32(Sf, (size_t)(g >> 1) * N + nu, s16);
        }
#pragma unroll
        for (int i = 0; i < GPW; i++) {
            const int g = g0 + i;
            float xv[8], fg[8], fu[8];
            ik_load_x8(xr + 16 * g, xv);
            ik_e4m3x8_to_f32(qg[i], fg);
            ik_e4m3x8_to_f32(qu[i], fu);
            float pg = 0.f, pu = 0.f;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                pg = fmaf(fg[j], xv[j], pg);
                pu = fmaf(fu[j], xv[j], pu);
            }
            ag = fmaf(sgf[i], pg, ag);
            au = fmaf(suf[i], pu, au);
        }
    }

    // Combine the two K halves of each row (lanes r and r+16 share the row), then the waves.
    ag += __shfl_xor(ag, 16);
    au += __shfl_xor(au, 16);
    if (hh == 0) {
        s.s_g[wave][r] = ag;
        s.s_u[wave][r] = au;
    }
    __syncthreads();

    if (tid < 16) {
        float G = 0.f, U = 0.f;
#pragma unroll
        for (int i = 0; i < IK_WAVES; i++) {
            G += s.s_g[i][tid];
            U += s.s_u[i][tid];
        }
        if constexpr (ET != IKF_E_ML8FP8) {
            // per-row global multiplier G[n] = scale2 of this expert
            const float* __restrict__ Gs = reinterpret_cast<const float*>(blob + nvfp4r_off_g(N, D));
            G *= Gs[nvfp4r_g_index(ng, gs)];
            U *= Gs[nvfp4r_g_index(nu, gs)];
        }
        // SITU (LLM_FFN_SITU): gate has the sigmoid, up is the linear-bounded tanh (lb > 0)
        const float sig = 1.f / (1.f + expf(-G));
        const float act = beta * tanhf(G / beta) * sig;
        const float upv = lb > 0.f ? lb * tanhf(U / lb) : U;
        h[(size_t)p * F + rt * 16 + tid] = act * upv * w[p];
    }
}

// ---- ikf_moe_dn<ET,D,F> (from ik-moe.cu ikf_moe_dn_kernel) -----------------------------------------------------
// Block (rt, t): output rows rt*16 .. +16 of token t. Wave w sums slot s = w (and w+8, ...) over the full K = F
// in chunks of IK_DN_CHUNK groups. Per-slot NVFP4 G is applied per slot; the slots are summed across waves in LDS.
struct ikf_moe_dn_args {
    const uint8_t* const* dn_ptr;
    const float* h;
    int k;
    float* y;
    int accumulate;
    int s16;   // as ikf_moe_gu_args
    int gs;
};
template <int F>
struct ikf_moe_dn_lds {
    // h of the block's token is staged in LDS, one pass of IK_WAVES slots at a time (wave w reads slot base+w).
    alignas(16) float s_h[IK_WAVES][F];
    float s_acc[IK_WAVES][16];
};

template <int ET, int D, int F>
__device__ __forceinline__ void ikf_moe_dn_body(const ikf_moe_dn_args& a, const rfp_vb& vb, ikf_moe_dn_lds<F>& s) {
    constexpr int N = D;                 // rows of the down matrix
    constexpr int NG = F / 16;           // K groups (K = F)
    constexpr int NCH = NG / IK_DN_CHUNK;
    static_assert(NG % IK_DN_CHUNK == 0, "down chunking");

    const uint8_t* const* __restrict__ dn_ptr = a.dn_ptr;
    const float* __restrict__ h = a.h;
    const int k = a.k;
    float* __restrict__ y = a.y;
    const int accumulate = a.accumulate;
    const bool s16 = a.s16 != 0, gs = a.gs != 0;

    const int rt = vb.x;
    const int t = vb.y;
    const int tid = threadIdx.x, wave = tid / IK_WAVE, lane = tid % IK_WAVE;
    const int r = lane & 15, hh = lane >> 4;
    const int n = rt * 16 + r;

    // Reading h from global/L1 per 16-K group cost 2 vector-memory instructions per group (the same TA budget as the
    // weight stream); from LDS it is off the TA path. Measured bottleneck: the T=1 down kernel at 467 GB/s.
    float acc = 0.f;   // this wave's sum over its slots (identical in both K halves after the shuffle)
    for (int base = 0; base < k; base += IK_WAVES) {
        for (int i = tid; i < IK_WAVES * (F / 4); i += IK_THREADS) {
            const int sl = i / (F / 4), v4 = i % (F / 4);
            if (base + sl < k) {
                const float4 val = *reinterpret_cast<const float4*>(h + (size_t)(t * k + base + sl) * F + 4 * v4);
                *reinterpret_cast<float4*>(&s.s_h[sl][4 * v4]) = val;
            }
        }
        __syncthreads();
    for (int slot = base + wave; slot < (k < base + IK_WAVES ? k : base + IK_WAVES); slot += IK_WAVES) {
        const int p = t * k + slot;
        const uint8_t* __restrict__ blob = dn_ptr[p];
        const float* __restrict__ hr = &s.s_h[wave][8 * hh];
        float a_slot = 0.f;

        if constexpr (ET != IKF_E_ML8FP8) {
            const uint32_t* __restrict__ Wp = reinterpret_cast<const uint32_t*>(blob);
            const uint8_t* __restrict__ Ws = blob + nvfp4r_off_s(N, F);
#pragma unroll 1   // chunks stay rolled: unrolled, the compiler hoists all loads (256 VGPR, spills)
            for (int c = 0; c < NCH; c++) {
                uint32_t wq[IK_DN_CHUNK], sc[IK_DN_CHUNK];
#pragma unroll
                for (int i = 0; i < IK_DN_CHUNK; i++) {
                    const int g = c * IK_DN_CHUNK + i;
                    wq[i] = Wp[ik_nv_wi<ET == IKF_E_NVFP4W>(NG, rt, g, lane)];
                    sc[i] = Ws[ik_nv_si<ET == IKF_E_NVFP4W>(N, NG, g, n)];
                }
#pragma unroll
                for (int i = 0; i < IK_DN_CHUNK; i++) {
                    const int g = c * IK_DN_CHUNK + i;
                    float hv[8], fw[8];
                    ik_load_x8(hr + 16 * g, hv);
                    ik_fp4x8_to_f32(wq[i], fw);
                    float pd = 0.f;
#pragma unroll
                    for (int j = 0; j < 8; j++) pd = fmaf(fw[j], hv[j], pd);
                    a_slot = fmaf(ik_e4m3_scale(sc[i]), pd, a_slot);
                }
            }
            a_slot += __shfl_xor(a_slot, 16);
            // per-row global multiplier of the expert that owns this slot
            const float* __restrict__ Gs = reinterpret_cast<const float*>(blob + nvfp4r_off_g(N, F));
            a_slot *= Gs[nvfp4r_g_index(n, gs)];
        } else {  // IKF_E_ML8FP8
            const uint8_t* __restrict__ Sf = blob + ml8fp8m_off_s(N, F);
#pragma unroll 1   // chunks stay rolled: unrolled, the compiler hoists all loads (256 VGPR, spills)
            for (int c = 0; c < NCH; c++) {
                uint2 q[IK_DN_CHUNK];
                float sf[IK_DN_CHUNK];
#pragma unroll
                for (int i = 0; i < IK_DN_CHUNK; i++) {
                    const int g = c * IK_DN_CHUNK + i;
                    q[i] = *reinterpret_cast<const uint2*>(blob + ((size_t)rt * NG + g) * 256 + lane * 8);
                    sf[i] = ml8fp8m_scale_f32(Sf, (size_t)(g >> 1) * N + n, s16);
                }
#pragma unroll
                for (int i = 0; i < IK_DN_CHUNK; i++) {
                    const int g = c * IK_DN_CHUNK + i;
                    float hv[8], fw[8];
                    ik_load_x8(hr + 16 * g, hv);
                    ik_e4m3x8_to_f32(q[i], fw);
                    float pd = 0.f;
#pragma unroll
                    for (int j = 0; j < 8; j++) pd = fmaf(fw[j], hv[j], pd);
                    a_slot = fmaf(sf[i], pd, a_slot);
                }
            }
            a_slot += __shfl_xor(a_slot, 16);
        }
        acc += a_slot;
    }
        __syncthreads();   // before the next pass overwrites s_h
    }

    if (hh == 0) s.s_acc[wave][r] = acc;
    __syncthreads();

    if (tid < 16) {
        float v = 0.f;
#pragma unroll
        for (int i = 0; i < IK_WAVES; i++) v += s.s_acc[i][tid];
        float* out = y + (size_t)t * D + rt * 16 + tid;
        *out = accumulate ? (*out + v) : v;
    }
}

// ---- ikf_moe_combine_grp (from ik-moe.cu ikf_moe_combine_grp_k) ------------------------------------------------
// Fixed-order slot sum: y[t] (=|+=) sum_s ik_dn_out[t*k+s]. Deterministic (no atomics). Block (x, t).
struct ikf_moe_combine_args {
    float* y;
    int k;
    int D;
    int accumulate;
};
struct ikf_moe_combine_lds {};

__device__ __forceinline__ void ikf_moe_combine_grp_body(const ikf_moe_combine_args& a, const rfp_vb& vb,
                                                         ikf_moe_combine_lds& s) {
    (void) s;
    const int t = vb.y;
    const int nn = vb.x * IK_THREADS + threadIdx.x;
    if (nn >= a.D) return;
    float v = 0.f;
    for (int sl = 0; sl < a.k; sl++) v += ik_dn_out[(size_t)(t * a.k + sl) * a.D + nn];
    float* out = a.y + (size_t)t * a.D + nn;
    *out = a.accumulate ? (*out + v) : v;
}

}  // namespace
