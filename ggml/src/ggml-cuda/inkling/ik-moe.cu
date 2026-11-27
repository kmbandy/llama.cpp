// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Brian Vargyas
// Ported from bkvargyas/r9700-stack @23c3665 kernels/r9k_moe_mxfp4a8.hip (Apache-2.0), via
// gemm_nvfp4_radiance.hip (mxfp4_unpack8: e2m1 nibbles -> e4m3 bytes with two v_perm LUTs).
// Modified: fp32 activations and a GEMV (16 output rows per block, no WMMA), one launch over all
// (token, slot) pairs through the device pointer table, SITU epilogue, ML8_FP8 weight path, no LDS
// staging of weights (each weight byte is read once per block, all loads of a wave issued up front).
//
// MoE expert matvecs of the Inkling-2 fast path (contract section 4 of inkling-fast.h).
//   ikf_moe_gate_up: h[p][0..F) = situ(gate, up) * w[p],  [gate | up] = W_gu(gu_ptr[p]) . x[p / k]
//   ikf_moe_down:    y[t] (+)= sum_s W_d(dn_ptr[t*k+s]) . h[t*k+s]
//
// Graph semantics, checked against src/llama-graph.cpp (build_moe_ffn):
//   - fused gate_up rows: gate = rows [0, F), up = rows [F, 2F)      (view offsets 0 and n_ff*nb0, ~:4010-4020)
//   - activation: LLM_FFN_SITU, act = beta*tanh(g/beta)*sigmoid(g), out = act * lb*tanh(u/lb)  (~:4076-4090)
//   - routing weight: applied AFTER the down projection, experts = experts * weights, then the k slots are
//     summed (~:4166-4170 and :4196-4200). weight_before_ffn is false for inkling2 (only LLAMA4 sets it).
//     The contract header puts w in the gate_up epilogue instead. That is equivalent: the down projection is
//     linear and w is per (token, slot), so w * (W_d . situ) == W_d . (w * situ) up to fp32 rounding.
//   - the NVFP4 per-row global multiplier G[n] (scale2) belongs to the expert that owns the row, so it is
//     applied per slot, before the slot sum, in both kernels.
//
// Blob layouts: nvfp4_radiance_layout.h (contract C1) and ml8fp8_moe_layout.h (contract M1), both in
// ../aiter-integration/rdna4_fp8_gemm. Shapes instantiated: D = 2304, F = 1152 (gate_up N = 2F = 2304, K = D;
// down N = D, K = F). Other shapes return false.
//
// Launch geometry: 256 threads = 8 waves (wave32). Gate_up: grid (F/16, T*k), wave w owns K groups
// [18w, 18w+18), lane = hh*16 + r holds row r of the 16-row gate tile and up tile, K half hh. Down: grid
// (D/16, T), wave w owns slot w (loops s = w, w+8, .. for k > 8), K = F in 3 chunks of 24 groups.

#include "inkling-fast.h"
#include "../rdna4-fast/rfp.h"
#include "../aiter-integration/rdna4_fp8_gemm/nvfp4_radiance_layout.h"
#include "../aiter-integration/rdna4_fp8_gemm/ml8fp8_moe_layout.h"
#include "ik-moe-body.cuh"
#include "../rdna4-fast/rfp-prog.h"
#include "ik-ops.h"

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace {

// Layout flags (process env, fixed): ML8 fp16 scales and the scalar NVFP4 G. Passed to every kernel that reads those regions.
inline int ik_s16() { return ml8fp8m_s16_env() ? 1 : 0; }
inline int ik_gs() { return nvfp4r_gs_env() ? 1 : 0; }

// ---- per-pair decode kernels: thin wrappers (launch config unchanged); the bodies are in ik-moe-body.cuh ----
template <int ET, int D, int F>
__global__ void __launch_bounds__(IK_THREADS) ikf_moe_gu_kernel(const ikf_moe_gu_args a) {
    __shared__ ikf_moe_gu_lds s;
    ikf_moe_gu_body<ET, D, F>(a, rfp_vb_hw(), s);
}

template <int ET, int D, int F>
__global__ void __launch_bounds__(IK_THREADS) ikf_moe_dn_kernel(const ikf_moe_dn_args a) {
    __shared__ ikf_moe_dn_lds<F> s;
    ikf_moe_dn_body<ET, D, F>(a, rfp_vb_hw(), s);
}

// ---- grouped path (T >= 2) -------------------------------------------------------------------------------
// The batch's (token, slot) pairs are bucketed by expert pointer on device (ikf_moe_group_k, one block). Each distinct
// expert then gets ONE block per 16-row tile (gate_up) / per 16-row tile (down) that reads its weights once and applies
// them to every pair routed to it. Grids are sized for the worst case (P = T*k distinct experts); blocks past
// ik_grp_n exit at once, so the launch is graph-capturable with no host sync. Down writes per-pair outputs to
// ik_dn_out[P][D] (each pair written once, no atomics) and a fixed-order slot sum produces y (deterministic).
//
// Scratch lives in __device__ globals (no allocation during capture). It is shared by all calls in the process, so
// calls must be ordered on one stream (the engine's single decode/verify stream).

__device__ int ik_grp_n;                                    // distinct experts in the batch
__device__ int ik_grp_cnt[IK_MAXP];                         // pairs routed to group g (clamped to IK_MAXM)
__device__ int ik_grp_mem[IK_MAXP][IK_MAXM];                // pair ids of group g, ascending

// Buckets the P pairs of tbl by pointer value (= expert). One block; O(P^2) over LDS, P <= 256.
__global__ void __launch_bounds__(IK_THREADS) ikf_moe_group_k(const uint8_t* const* __restrict__ tbl, int P) {
    __shared__ const uint8_t* s_ptr[IK_MAXP];
    __shared__ int s_gid[IK_MAXP];
    __shared__ int s_wsum[IK_WAVES];
    const int tid = threadIdx.x, wave = tid / IK_WAVE, lane = tid % IK_WAVE;
    if (tid < P) s_ptr[tid] = tbl[tid];
    __syncthreads();

    // leader = first pair holding this pointer; group ids = exclusive prefix over leaders (wave ballots + LDS)
    bool lead = false;
    int first = 0;
    if (tid < P) {
        while (s_ptr[first] != s_ptr[tid]) first++;
        lead = first == tid;
    }
    const unsigned long long lm = __ballot(lead);
    const int pre = __popcll(lm & ((1ull << lane) - 1ull));
    if (lane == 0) s_wsum[wave] = __popcll(lm);
    __syncthreads();
    int base = 0, total = 0;
    for (int wv = 0; wv < IK_WAVES; wv++) {
        if (wv < wave) base += s_wsum[wv];
        total += s_wsum[wv];
    }
    if (lead) s_gid[tid] = base + pre;
    __syncthreads();
    if (tid == 0) ik_grp_n = total;
    if (tid < P) {
        const int gid = s_gid[first];
        int before = 0, cnt = 0;
        for (int j = 0; j < P; j++) {
            if (s_ptr[j] == s_ptr[tid]) {
                if (j < tid) before++;
                cnt++;
            }
        }
        if (before < IK_MAXM) ik_grp_mem[gid][before] = tid;
        if (lead) ik_grp_cnt[gid] = cnt < IK_MAXM ? cnt : IK_MAXM;
    }
}

// Member step of gate_up: applies one expert's (dequantized) gate and up rows to every member token.
template <int MAXM>
__device__ __forceinline__ void ik_grp_gu_members(const float* __restrict__ x, const int (&xo)[MAXM], int cnt, int g,
                                                  const float* fg, const float* fu, float cg, float cu,
                                                  float (&ag)[MAXM], float (&au)[MAXM]) {
#pragma unroll
    for (int m = 0; m < MAXM; m++) {
        if (m < cnt) {   // block-uniform
            float xv[8];
            ik_load_x8(x + xo[m] + 16 * g, xv);
            float pg = 0.f, pu = 0.f;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                pg = fmaf(fg[j], xv[j], pg);
                pu = fmaf(fu[j], xv[j], pu);
            }
            ag[m] = fmaf(cg, pg, ag[m]);
            au[m] = fmaf(cu, pu, au[m]);
        }
    }
}

// gate_up, grouped: block (rt, grp) = 16-row tile of gate and up for distinct expert grp, all its member pairs.
template <int ET, int D, int F>
__global__ void __launch_bounds__(IK_THREADS) ikf_moe_gu_grp_kernel(
        const uint8_t* const* __restrict__ gu_ptr, const float* __restrict__ x, const float* __restrict__ w,
        int k, float beta, float lb, float* __restrict__ h, int s16, int gs) {
    constexpr int N = 2 * F;
    constexpr int NG = D / 16;
    constexpr int GPW = NG / IK_WAVES;

    const int grp = blockIdx.y;
    if (grp >= ik_grp_n) return;
    const int rt = blockIdx.x;
    const int cnt = ik_grp_cnt[grp];
    const int tid = threadIdx.x, wave = tid / IK_WAVE, lane = tid % IK_WAVE;
    const int r = lane & 15, hh = lane >> 4;
    const int g0 = wave * GPW;
    const uint8_t* __restrict__ blob = gu_ptr[ik_grp_mem[grp][0]];   // every member holds this expert's blob
    const int tile_g = rt, tile_u = F / 16 + rt;
    const int ng = rt * 16 + r, nu = F + rt * 16 + r;

    int xo[IK_MAXM];   // member activation offsets: token row * D + K half
#pragma unroll
    for (int m = 0; m < IK_MAXM; m++) xo[m] = (m < cnt ? ik_grp_mem[grp][m] / k : 0) * D + 8 * hh;

    float ag[IK_MAXM], au[IK_MAXM];
#pragma unroll
    for (int m = 0; m < IK_MAXM; m++) { ag[m] = 0.f; au[m] = 0.f; }

    if constexpr (ET == IKF_E_NVFP4R) {
        const uint32_t* __restrict__ Wp = reinterpret_cast<const uint32_t*>(blob);
        const uint8_t* __restrict__ Ws = blob + nvfp4r_off_s(N, D);
        uint32_t wg[GPW], wu[GPW], sg[GPW], su[GPW];
#pragma unroll
        for (int i = 0; i < GPW; i++) {   // all weight loads of the wave up front: each weight read once per block
            const int g = g0 + i;
            wg[i] = Wp[((size_t)tile_g * NG + g) * 32 + lane];
            wu[i] = Wp[((size_t)tile_u * NG + g) * 32 + lane];
            sg[i] = Ws[(size_t)g * N + ng];
            su[i] = Ws[(size_t)g * N + nu];
        }
#pragma unroll
        for (int i = 0; i < GPW; i++) {
            float fg[8], fu[8];
            ik_fp4x8_to_f32(wg[i], fg);
            ik_fp4x8_to_f32(wu[i], fu);
            ik_grp_gu_members<IK_MAXM>(x, xo, cnt, g0 + i, fg, fu, ik_e4m3_scale(sg[i]), ik_e4m3_scale(su[i]), ag, au);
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
            sgf[i] = ml8fp8m_scale_f32(Sf, (size_t)(g >> 1) * N + ng, s16 != 0);
            suf[i] = ml8fp8m_scale_f32(Sf, (size_t)(g >> 1) * N + nu, s16 != 0);
        }
#pragma unroll
        for (int i = 0; i < GPW; i++) {
            float fg[8], fu[8];
            ik_e4m3x8_to_f32(qg[i], fg);
            ik_e4m3x8_to_f32(qu[i], fu);
            ik_grp_gu_members<IK_MAXM>(x, xo, cnt, g0 + i, fg, fu, sgf[i], suf[i], ag, au);
        }
    }

    // K halves (lanes r, r+16), then the waves, per member; SITU and routing weight as in ikf_moe_gate_up.
#pragma unroll
    for (int m = 0; m < IK_MAXM; m++) {
        ag[m] += __shfl_xor(ag[m], 16);
        au[m] += __shfl_xor(au[m], 16);
    }
    __shared__ float s_g[IK_WAVES][IK_MAXM][16], s_u[IK_WAVES][IK_MAXM][16];
    if (hh == 0) {
#pragma unroll
        for (int m = 0; m < IK_MAXM; m++) {
            s_g[wave][m][r] = ag[m];
            s_u[wave][m][r] = au[m];
        }
    }
    __syncthreads();

    const int m = tid / 16, rr = tid % 16;   // 256 threads = IK_MAXM members x 16 rows
    if (m < cnt) {
        float G = 0.f, U = 0.f;
#pragma unroll
        for (int i = 0; i < IK_WAVES; i++) {
            G += s_g[i][m][rr];
            U += s_u[i][m][rr];
        }
        if constexpr (ET == IKF_E_NVFP4R) {
            const float* __restrict__ Gs = reinterpret_cast<const float*>(blob + nvfp4r_off_g(N, D));
            G *= Gs[nvfp4r_g_index(rt * 16 + rr, gs != 0)];
            U *= Gs[nvfp4r_g_index(F + rt * 16 + rr, gs != 0)];
        }
        const int p = ik_grp_mem[grp][m];
        const float sig = 1.f / (1.f + expf(-G));
        const float act = beta * tanhf(G / beta) * sig;
        const float upv = lb > 0.f ? lb * tanhf(U / lb) : U;
        h[(size_t)p * F + rt * 16 + rr] = act * upv * w[p];
    }
}

// down, grouped: block (rt, grp) = 16 output rows of distinct expert grp. Wave w owns K groups [9w, 9w+9) (K = F),
// all weights of the block are read once; member pairs are processed in passes of 8 (h staged in LDS per pass).
template <int ET, int D, int F>
__global__ void __launch_bounds__(IK_THREADS) ikf_moe_dn_grp_kernel(const uint8_t* const* __restrict__ dn_ptr,
                                                                    const float* __restrict__ h, int s16, int gs) {
    constexpr int N = D;
    constexpr int NG = F / 16;
    constexpr int GPW = NG / IK_WAVES;
    static_assert(NG % IK_WAVES == 0, "down groups per wave");
    constexpr int PASS = 8;

    const int grp = blockIdx.y;
    if (grp >= ik_grp_n) return;
    const int rt = blockIdx.x;
    const int cnt = ik_grp_cnt[grp];
    const int tid = threadIdx.x, wave = tid / IK_WAVE, lane = tid % IK_WAVE;
    const int r = lane & 15, hh = lane >> 4;
    const int n = rt * 16 + r;
    const int g0 = wave * GPW;
    const uint8_t* __restrict__ blob = dn_ptr[ik_grp_mem[grp][0]];

    __shared__ __attribute__((aligned(16))) float s_h[PASS][F];
    __shared__ float s_acc[IK_WAVES][PASS][16];

    if constexpr (ET == IKF_E_NVFP4R) {
        const uint32_t* __restrict__ Wp = reinterpret_cast<const uint32_t*>(blob);
        const uint8_t* __restrict__ Ws = blob + nvfp4r_off_s(N, F);
        uint32_t wq[GPW], sc[GPW];
#pragma unroll
        for (int i = 0; i < GPW; i++) {
            const int g = g0 + i;
            wq[i] = Wp[((size_t)rt * NG + g) * 32 + lane];
            sc[i] = Ws[(size_t)g * N + n];
        }
        for (int pass = 0; pass < cnt; pass += PASS) {
            const int nm = cnt - pass < PASS ? cnt - pass : PASS;
            for (int i = tid; i < PASS * (F / 4); i += IK_THREADS) {
                const int sl = i / (F / 4), v4 = i % (F / 4);
                if (sl < nm) {
                    const int p = ik_grp_mem[grp][pass + sl];
                    *reinterpret_cast<float4*>(&s_h[sl][4 * v4]) =
                        *reinterpret_cast<const float4*>(h + (size_t)p * F + 4 * v4);
                }
            }
            __syncthreads();
            float acc[PASS];
#pragma unroll
            for (int m = 0; m < PASS; m++) acc[m] = 0.f;
#pragma unroll
            for (int i = 0; i < GPW; i++) {
                float fw[8];
                ik_fp4x8_to_f32(wq[i], fw);
                const float cs = ik_e4m3_scale(sc[i]);
                const int hoff = 16 * (g0 + i) + 8 * hh;
#pragma unroll
                for (int m = 0; m < PASS; m++) {
                    if (m < nm) {
                        float hv[8];
                        ik_load_x8(&s_h[m][hoff], hv);
                        float pd = 0.f;
#pragma unroll
                        for (int j = 0; j < 8; j++) pd = fmaf(fw[j], hv[j], pd);
                        acc[m] = fmaf(cs, pd, acc[m]);
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < PASS; m++) acc[m] += __shfl_xor(acc[m], 16);
            if (hh == 0) {
#pragma unroll
                for (int m = 0; m < PASS; m++) s_acc[wave][m][r] = acc[m];
            }
            __syncthreads();
            const int m = tid / 16, rr = tid % 16;
            if (tid < PASS * 16 && m < nm) {
                float v = 0.f;
#pragma unroll
                for (int i = 0; i < IK_WAVES; i++) v += s_acc[i][m][rr];
                const float* __restrict__ Gs = reinterpret_cast<const float*>(blob + nvfp4r_off_g(N, F));
                v *= Gs[nvfp4r_g_index(rt * 16 + rr, gs != 0)];
                const int p = ik_grp_mem[grp][pass + m];
                ik_dn_out[(size_t)p * D + rt * 16 + rr] = v;
            }
            __syncthreads();   // s_h / s_acc are reused by the next pass
        }
    } else {  // IKF_E_ML8FP8
        const uint8_t* __restrict__ Sf = blob + ml8fp8m_off_s(N, F);
        uint2 q[GPW];
        float sf[GPW];
#pragma unroll
        for (int i = 0; i < GPW; i++) {
            const int g = g0 + i;
            q[i] = *reinterpret_cast<const uint2*>(blob + ((size_t)rt * NG + g) * 256 + lane * 8);
            sf[i] = ml8fp8m_scale_f32(Sf, (size_t)(g >> 1) * N + n, s16 != 0);
        }
        for (int pass = 0; pass < cnt; pass += PASS) {
            const int nm = cnt - pass < PASS ? cnt - pass : PASS;
            for (int i = tid; i < PASS * (F / 4); i += IK_THREADS) {
                const int sl = i / (F / 4), v4 = i % (F / 4);
                if (sl < nm) {
                    const int p = ik_grp_mem[grp][pass + sl];
                    *reinterpret_cast<float4*>(&s_h[sl][4 * v4]) =
                        *reinterpret_cast<const float4*>(h + (size_t)p * F + 4 * v4);
                }
            }
            __syncthreads();
            float acc[PASS];
#pragma unroll
            for (int m = 0; m < PASS; m++) acc[m] = 0.f;
#pragma unroll
            for (int i = 0; i < GPW; i++) {
                float fw[8];
                ik_e4m3x8_to_f32(q[i], fw);
                const float cs = sf[i];
                const int hoff = 16 * (g0 + i) + 8 * hh;
#pragma unroll
                for (int m = 0; m < PASS; m++) {
                    if (m < nm) {
                        float hv[8];
                        ik_load_x8(&s_h[m][hoff], hv);
                        float pd = 0.f;
#pragma unroll
                        for (int j = 0; j < 8; j++) pd = fmaf(fw[j], hv[j], pd);
                        acc[m] = fmaf(cs, pd, acc[m]);
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < PASS; m++) acc[m] += __shfl_xor(acc[m], 16);
            if (hh == 0) {
#pragma unroll
                for (int m = 0; m < PASS; m++) s_acc[wave][m][r] = acc[m];
            }
            __syncthreads();
            const int m = tid / 16, rr = tid % 16;
            if (tid < PASS * 16 && m < nm) {
                float v = 0.f;
#pragma unroll
                for (int i = 0; i < IK_WAVES; i++) v += s_acc[i][m][rr];
                const int p = ik_grp_mem[grp][pass + m];
                ik_dn_out[(size_t)p * D + rt * 16 + rr] = v;
            }
            __syncthreads();
        }
    }
}

// ---- expert-dedup MoE (IKF_MOE_DEDUP, T >= 2) ------------------------------------------------------------
// Both kernels keep the per-token kernels' summation order, so the outputs match them bit for bit.
//
// gate_up (ikf_moe_gu_dd_kernel): grid (F/16, Gcap) with Gcap < P; block (rt, g0) walks distinct experts g0, g0+Gcap, ...
//   (< ik_grp_n). Per expert it loads the weight tile exactly as ikf_moe_gu_body (18 groups/wave, all loads up front,
//   raw words + scale bytes in registers), then runs the per-token inner loop once per member with a ROLLED member loop
//   (#pragma unroll 1): the 18 x loads of one member are straight-line and batch like the per-token kernel. Nothing
//   is held across members except the raw weights (72 VGPR) and the loop is never unrolled over members, so VGPR use
//   equals the per-token kernel's. The previous version unrolled 4 members x 18 groups of conditional x loads
//   (576 live floats) -> spills / serialized loads.
// down (ikf_moe_dn_dd_kernel): grid (D/16/IK_DD_DW, Gcap), IK_DD_DW waves per block; wave w = row tile rt of expert grp,
//   it streams the tile once in 24-group chunks (as ikf_moe_dn_body) and applies each chunk to up to IK_DD_MB members
//   (h rows staged once per block in LDS). Per-member a_slot chain order = per-token order.
constexpr int IK_DD_MB = 4;     // down: members per pass (LDS h rows)
constexpr int IK_DD_DW = 4;     // down: waves (row tiles) per block
constexpr int IK_DD_DT = IK_DD_DW * IK_WAVE;

template <int ET, int D, int F>
__global__ void __launch_bounds__(IK_THREADS) ikf_moe_gu_dd_kernel(
        const uint8_t* const* __restrict__ gu_ptr, const float* __restrict__ x, const float* __restrict__ w,
        int k, float beta, float lb, float* __restrict__ h, int s16, int gs) {
    constexpr int N = 2 * F;
    constexpr int NG = D / 16;
    constexpr int GPW = NG / IK_WAVES;

    const int rt = blockIdx.x;
    const int tid = threadIdx.x, wave = tid / IK_WAVE, lane = tid % IK_WAVE;
    const int r = lane & 15, hh = lane >> 4;
    const int g0 = wave * GPW;
    const int tile_g = rt, tile_u = F / 16 + rt;
    const int ng = rt * 16 + r, nu = F + rt * 16 + r;

    __shared__ float s_g[2][IK_WAVES][16], s_u[2][IK_WAVES][16];   // double-buffered: one barrier per member
    int it = 0;

    for (int grp = blockIdx.y; grp < ik_grp_n; grp += gridDim.y) {
        const int cnt = ik_grp_cnt[grp];
        const uint8_t* __restrict__ blob = gu_ptr[ik_grp_mem[grp][0]];

        uint32_t wg[GPW], wu[GPW], sg[GPW], su[GPW];   // NVFP4 raw words and scale bytes
        uint2 qg[GPW], qu[GPW];                        // ML8 raw slots
        float sgf[GPW], suf[GPW];                      // ML8 fp32 scales
        if constexpr (ET == IKF_E_NVFP4R) {
            const uint32_t* __restrict__ Wp = reinterpret_cast<const uint32_t*>(blob);
            const uint8_t* __restrict__ Ws = blob + nvfp4r_off_s(N, D);
#pragma unroll
            for (int i = 0; i < GPW; i++) {
                const int g = g0 + i;
                wg[i] = Wp[((size_t)tile_g * NG + g) * 32 + lane];
                wu[i] = Wp[((size_t)tile_u * NG + g) * 32 + lane];
                sg[i] = Ws[(size_t)g * N + ng];
                su[i] = Ws[(size_t)g * N + nu];
            }
        } else {
            const uint8_t* __restrict__ Sf = blob + ml8fp8m_off_s(N, D);
#pragma unroll
            for (int i = 0; i < GPW; i++) {
                const int g = g0 + i;
                qg[i] = *reinterpret_cast<const uint2*>(blob + ((size_t)tile_g * NG + g) * 256 + lane * 8);
                qu[i] = *reinterpret_cast<const uint2*>(blob + ((size_t)tile_u * NG + g) * 256 + lane * 8);
                sgf[i] = ml8fp8m_scale_f32(Sf, (size_t)(g >> 1) * N + ng, s16 != 0);
                suf[i] = ml8fp8m_scale_f32(Sf, (size_t)(g >> 1) * N + nu, s16 != 0);
            }
        }

#pragma unroll 1
        for (int m = 0; m < cnt; m++) {
            const int p = ik_grp_mem[grp][m];
            const float* __restrict__ xr = x + (size_t)(p / k) * D + 8 * hh;
            float ag = 0.f, au = 0.f;
#pragma unroll
            for (int i = 0; i < GPW; i++) {   // identical to ikf_moe_gu_body
                const int g = g0 + i;
                float xv[8], fg[8], fu[8], cg, cu;
                ik_load_x8(xr + 16 * g, xv);
                if constexpr (ET == IKF_E_NVFP4R) {
                    // opaque copies: the compiler must re-dequantize per member instead of hoisting the loop-invariant
                    // dequant of all 18 groups (288 live floats -> spills)
                    uint32_t a0 = wg[i], a1 = wu[i], a2 = sg[i], a3 = su[i];
                    asm volatile("" : "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3));
                    ik_fp4x8_to_f32(a0, fg);
                    ik_fp4x8_to_f32(a1, fu);
                    cg = ik_e4m3_scale(a2);
                    cu = ik_e4m3_scale(a3);
                } else {
                    uint2 b0 = qg[i], b1 = qu[i];
                    float c0 = sgf[i], c1 = suf[i];
                    asm volatile("" : "+v"(b0.x), "+v"(b0.y), "+v"(b1.x), "+v"(b1.y), "+v"(c0), "+v"(c1));
                    ik_e4m3x8_to_f32(b0, fg);
                    ik_e4m3x8_to_f32(b1, fu);
                    cg = c0;
                    cu = c1;
                }
                float pg = 0.f, pu = 0.f;
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    pg = fmaf(fg[j], xv[j], pg);
                    pu = fmaf(fu[j], xv[j], pu);
                }
                ag = fmaf(cg, pg, ag);
                au = fmaf(cu, pu, au);
            }
            ag += __shfl_xor(ag, 16);
            au += __shfl_xor(au, 16);
            const int b = it & 1;
            ++it;
            if (hh == 0) {
                s_g[b][wave][r] = ag;
                s_u[b][wave][r] = au;
            }
            __syncthreads();
            if (tid < 16) {
                float G = 0.f, U = 0.f;
#pragma unroll
                for (int i = 0; i < IK_WAVES; i++) {
                    G += s_g[b][i][tid];
                    U += s_u[b][i][tid];
                }
                if constexpr (ET == IKF_E_NVFP4R) {
                    const float* __restrict__ Gs = reinterpret_cast<const float*>(blob + nvfp4r_off_g(N, D));
                    G *= Gs[nvfp4r_g_index(ng, gs != 0)];
                    U *= Gs[nvfp4r_g_index(nu, gs != 0)];
                }
                const float sig = 1.f / (1.f + expf(-G));
                const float act = beta * tanhf(G / beta) * sig;
                const float upv = lb > 0.f ? lb * tanhf(U / lb) : U;
                h[(size_t)p * F + rt * 16 + tid] = act * upv * w[p];
            }
        }
    }
}

// down: see header comment. Needs k <= IK_WAVES (the per-slot values are summed by ikf_moe_combine_grp_k in slot order).
template <int ET, int D, int F>
__global__ void __launch_bounds__(IK_DD_DT) ikf_moe_dn_dd_kernel(const uint8_t* const* __restrict__ dn_ptr,
                                                                 const float* __restrict__ h, int s16, int gs) {
    constexpr int N = D;
    constexpr int NG = F / 16;
    constexpr int NCH = NG / IK_DN_CHUNK;
    constexpr int MB = IK_DD_MB;
    static_assert(NG % IK_DN_CHUNK == 0, "down chunking");
    static_assert((D / 16) % IK_DD_DW == 0, "row tiles per block");

    const int tid = threadIdx.x, wave = tid / IK_WAVE, lane = tid % IK_WAVE;
    const int r = lane & 15, hh = lane >> 4;
    const int rt = blockIdx.x * IK_DD_DW + wave;
    const int n = rt * 16 + r;

    __shared__ __attribute__((aligned(16))) float s_h[MB][F];

    for (int grp = blockIdx.y; grp < ik_grp_n; grp += gridDim.y) {
        const int cnt = ik_grp_cnt[grp];
        const uint8_t* __restrict__ blob = dn_ptr[ik_grp_mem[grp][0]];
        for (int pass = 0; pass < cnt; pass += MB) {
            const int nm = cnt - pass < MB ? cnt - pass : MB;
            __syncthreads();   // previous pass / expert finished reading s_h
            for (int i = tid; i < nm * (F / 4); i += IK_DD_DT) {
                const int sl = i / (F / 4), v4 = i % (F / 4);
                const int p = ik_grp_mem[grp][pass + sl];
                *reinterpret_cast<float4*>(&s_h[sl][4 * v4]) = *reinterpret_cast<const float4*>(h + (size_t)p * F + 4 * v4);
            }
            __syncthreads();

            float acc[MB];
#pragma unroll
            for (int m = 0; m < MB; m++) acc[m] = 0.f;

            if constexpr (ET == IKF_E_NVFP4R) {
                const uint32_t* __restrict__ Wp = reinterpret_cast<const uint32_t*>(blob);
                const uint8_t* __restrict__ Ws = blob + nvfp4r_off_s(N, F);
#pragma unroll 1
                for (int c = 0; c < NCH; c++) {
                    uint32_t wq[IK_DN_CHUNK], sc[IK_DN_CHUNK];
#pragma unroll
                    for (int i = 0; i < IK_DN_CHUNK; i++) {
                        const int g = c * IK_DN_CHUNK + i;
                        wq[i] = Wp[((size_t)rt * NG + g) * 32 + lane];
                        sc[i] = Ws[(size_t)g * N + n];
                    }
#pragma unroll
                    for (int i = 0; i < IK_DN_CHUNK; i++) {
                        const int g = c * IK_DN_CHUNK + i;
                        float fw[8];
                        ik_fp4x8_to_f32(wq[i], fw);
                        const float cs = ik_e4m3_scale(sc[i]);
#pragma unroll
                        for (int m = 0; m < MB; m++) {
                            if (m < nm) {   // block-uniform
                                float hv[8];
                                ik_load_x8(&s_h[m][16 * g + 8 * hh], hv);
                                float pd = 0.f;
#pragma unroll
                                for (int j = 0; j < 8; j++) pd = fmaf(fw[j], hv[j], pd);
                                acc[m] = fmaf(cs, pd, acc[m]);
                            }
                        }
                    }
                }
            } else {
                const uint8_t* __restrict__ Sf = blob + ml8fp8m_off_s(N, F);
#pragma unroll 1
                for (int c = 0; c < NCH; c++) {
                    uint2 q[IK_DN_CHUNK];
                    float sf[IK_DN_CHUNK];
#pragma unroll
                    for (int i = 0; i < IK_DN_CHUNK; i++) {
                        const int g = c * IK_DN_CHUNK + i;
                        q[i] = *reinterpret_cast<const uint2*>(blob + ((size_t)rt * NG + g) * 256 + lane * 8);
                        sf[i] = ml8fp8m_scale_f32(Sf, (size_t)(g >> 1) * N + n, s16 != 0);
                    }
#pragma unroll
                    for (int i = 0; i < IK_DN_CHUNK; i++) {
                        const int g = c * IK_DN_CHUNK + i;
                        float fw[8];
                        ik_e4m3x8_to_f32(q[i], fw);
#pragma unroll
                        for (int m = 0; m < MB; m++) {
                            if (m < nm) {
                                float hv[8];
                                ik_load_x8(&s_h[m][16 * g + 8 * hh], hv);
                                float pd = 0.f;
#pragma unroll
                                for (int j = 0; j < 8; j++) pd = fmaf(fw[j], hv[j], pd);
                                acc[m] = fmaf(sf[i], pd, acc[m]);
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MB; m++) {
                acc[m] += __shfl_xor(acc[m], 16);
                if (m < nm && hh == 0) {
                    float v = acc[m];
                    if constexpr (ET == IKF_E_NVFP4R) {
                        const float* __restrict__ Gs = reinterpret_cast<const float*>(blob + nvfp4r_off_g(N, F));
                        v *= Gs[nvfp4r_g_index(n, gs != 0)];
                    }
                    ik_dn_out[(size_t)ik_grp_mem[grp][pass + m] * D + n] = v;
                }
            }
        }
    }
}

// Fixed-order slot sum wrapper; the body is ikf_moe_combine_grp_body in ik-moe-body.cuh.
__global__ void __launch_bounds__(IK_THREADS) ikf_moe_combine_grp_k(const ikf_moe_combine_args a) {
    __shared__ ikf_moe_combine_lds s;
    ikf_moe_combine_grp_body(a, rfp_vb_hw(), s);
}


}  // namespace

extern "C" {

bool ikf_moe_gate_up(int etype, const uint8_t * const * gu_ptr, const float * x, const float * w, int k, int D,
                     int F, float beta, float lb, float * h, int T, hipStream_t st) {
    if (D != IK_D || F != IK_F || k < 1 || k > 16 || T < 1 || T > 16) return false;
    if (!gu_ptr || !x || !w || !h || !(beta > 0.f)) return false;
    const dim3 grid(F / 16, T * k), block(IK_THREADS);
    const ikf_moe_gu_args ga{gu_ptr, x, w, k, beta, lb, h, ik_s16(), ik_gs()};
    rfp_rec_seg_heavy(st);
    if (rfp_rec_active() && !rfp_rec_segmented()) {
        if (etype != IKF_E_NVFP4R && etype != IKF_E_ML8FP8) return false;
        // expert blob pointers (P = T*k pairs, read-only blobs), x [T][D], routing weights [P]; writes h [P][F]
        const size_t P = (size_t) T * k;
        rfp_rw rw;
        rw.rn(gu_ptr, P).rn(x, (size_t) T * D).rn(w, P).wn(h, P * F);
        rfp_rec_emit_rw(etype == IKF_E_NVFP4R ? IK_OP_MOE_GU_NV : IK_OP_MOE_GU_ML8, grid.x, grid.y, 1, &ga, sizeof(ga),
                        sizeof(ikf_moe_gu_lds), rw);
        return true;
    }
    switch (etype) {
        case IKF_E_NVFP4R:
            hipLaunchKernelGGL((ikf_moe_gu_kernel<IKF_E_NVFP4R, IK_D, IK_F>), grid, block, 0, st,
                               ga);
            break;
        case IKF_E_NVFP4W:
            hipLaunchKernelGGL((ikf_moe_gu_kernel<IKF_E_NVFP4W, IK_D, IK_F>), grid, block, 0, st,
                               ga);
            break;
        case IKF_E_ML8FP8:
            hipLaunchKernelGGL((ikf_moe_gu_kernel<IKF_E_ML8FP8, IK_D, IK_F>), grid, block, 0, st,
                               ga);
            break;
        default:
            return false;
    }
    return hipGetLastError() == hipSuccess;
}

bool ikf_moe_down(int etype, const uint8_t * const * dn_ptr, const float * h, int k, int F, int D, float * y,
                  int accumulate, int T, hipStream_t st) {
    if (D != IK_D || F != IK_F || k < 1 || k > 16 || T < 1 || T > 16) return false;
    if (!dn_ptr || !h || !y) return false;
    const dim3 grid(D / 16, T), block(IK_THREADS);
    const ikf_moe_dn_args da{dn_ptr, h, k, y, accumulate, ik_s16(), ik_gs()};
    rfp_rec_seg_heavy(st);
    if (rfp_rec_active() && !rfp_rec_segmented()) {
        if (etype != IKF_E_NVFP4R && etype != IKF_E_ML8FP8) return false;
        // expert blob pointers (P = T*k pairs), h [P][F]; writes y [T][D] (read too when accumulating)
        const size_t P = (size_t) T * k;
        rfp_rw rw;
        rw.rn(dn_ptr, P).rn(h, P * F);
        if (accumulate) rw.rn(y, (size_t) T * D);
        rw.wn(y, (size_t) T * D);
        rfp_rec_emit_rw(etype == IKF_E_NVFP4R ? IK_OP_MOE_DN_NV : IK_OP_MOE_DN_ML8, grid.x, grid.y, 1, &da, sizeof(da),
                        sizeof(ikf_moe_dn_lds<IK_F>), rw);
        return true;
    }
    switch (etype) {
        case IKF_E_NVFP4R:
            hipLaunchKernelGGL((ikf_moe_dn_kernel<IKF_E_NVFP4R, IK_D, IK_F>), grid, block, 0, st,
                               da);
            break;
        case IKF_E_NVFP4W:
            hipLaunchKernelGGL((ikf_moe_dn_kernel<IKF_E_NVFP4W, IK_D, IK_F>), grid, block, 0, st,
                               da);
            break;
        case IKF_E_ML8FP8:
            hipLaunchKernelGGL((ikf_moe_dn_kernel<IKF_E_ML8FP8, IK_D, IK_F>), grid, block, 0, st,
                               da);
            break;
        default:
            return false;
    }
    return hipGetLastError() == hipSuccess;
}

bool ikf_moe_grouped(int etype, const uint8_t * const * gu_ptr, const uint8_t * const * dn_ptr, const float * x,
                     const float * w, int k, int D, int F, float beta, float lb, float * h, float * y,
                     int accumulate, int T, hipStream_t st) {
    if (D != IK_D || F != IK_F || k < 1 || k > 16 || T < 1 || T > 16) return false;
    if (!gu_ptr || !dn_ptr || !x || !w || !h || !y || !(beta > 0.f)) return false;
    if (etype != IKF_E_NVFP4R && etype != IKF_E_ML8FP8) return false;
    const int P = T * k;
    const dim3 blk(IK_THREADS);
    // groups come from gu_ptr; dn_ptr has the same expert identity per pair (same ids), so the same groups apply
    hipLaunchKernelGGL(ikf_moe_group_k, dim3(1), blk, 0, st, gu_ptr, P);
    if (etype == IKF_E_NVFP4R) {
        hipLaunchKernelGGL((ikf_moe_gu_grp_kernel<IKF_E_NVFP4R, IK_D, IK_F>), dim3(IK_F / 16, P), blk, 0, st,
                           gu_ptr, x, w, k, beta, lb, h, ik_s16(), ik_gs());
        hipLaunchKernelGGL((ikf_moe_dn_grp_kernel<IKF_E_NVFP4R, IK_D, IK_F>), dim3(IK_D / 16, P), blk, 0, st,
                           dn_ptr, h, ik_s16(), ik_gs());
    } else {
        hipLaunchKernelGGL((ikf_moe_gu_grp_kernel<IKF_E_ML8FP8, IK_D, IK_F>), dim3(IK_F / 16, P), blk, 0, st,
                           gu_ptr, x, w, k, beta, lb, h, ik_s16(), ik_gs());
        hipLaunchKernelGGL((ikf_moe_dn_grp_kernel<IKF_E_ML8FP8, IK_D, IK_F>), dim3(IK_D / 16, P), blk, 0, st,
                           dn_ptr, h, ik_s16(), ik_gs());
    }
    const ikf_moe_combine_args ca{y, k, D, accumulate};
    hipLaunchKernelGGL(ikf_moe_combine_grp_k, dim3((IK_D + IK_THREADS - 1) / IK_THREADS, T), blk, 0, st, ca);
    return hipGetLastError() == hipSuccess;
}

// Expert-dedup MoE for 2 <= T <= 16, k <= 8 (IKF_MOE_DEDUP). Same contract and scratch as ikf_moe_grouped. Both
// expert matvecs keep the per-token summation order, so y matches the per-token path (ikf_moe_gate_up + ikf_moe_down).
bool ikf_moe_dedup(int etype, const uint8_t * const * gu_ptr, const uint8_t * const * dn_ptr, const float * x,
                   const float * w, int k, int D, int F, float beta, float lb, float * h, float * y, int accumulate,
                   int T, hipStream_t st) {
    if (D != IK_D || F != IK_F || k < 1 || k > IK_WAVES || T < 1 || T > 16) return false;
    if (!gu_ptr || !dn_ptr || !x || !w || !h || !y || !(beta > 0.f)) return false;
    if (etype != IKF_E_NVFP4R && etype != IKF_E_ML8FP8) return false;
    const int P = T * k;
    const dim3 blk(IK_THREADS);
    // grid.y is a cap below P (distinct experts are ~0.5-0.7 P at T=4..8); blocks loop over groups g, g+gcap, ... < ik_grp_n,
    // so any distinct count is covered and few blocks are dead.
    const int gcap = P < 2 ? 1 : (P * 3) / 4;
    hipLaunchKernelGGL(ikf_moe_group_k, dim3(1), blk, 0, st, gu_ptr, P);
    if (etype == IKF_E_NVFP4R) {
        hipLaunchKernelGGL((ikf_moe_gu_dd_kernel<IKF_E_NVFP4R, IK_D, IK_F>), dim3(IK_F / 16, gcap), blk, 0, st,
                           gu_ptr, x, w, k, beta, lb, h, ik_s16(), ik_gs());
        hipLaunchKernelGGL((ikf_moe_dn_dd_kernel<IKF_E_NVFP4R, IK_D, IK_F>), dim3(IK_D / 16 / IK_DD_DW, gcap), dim3(IK_DD_DT), 0, st, dn_ptr, h, ik_s16(), ik_gs());
    } else {
        hipLaunchKernelGGL((ikf_moe_gu_dd_kernel<IKF_E_ML8FP8, IK_D, IK_F>), dim3(IK_F / 16, gcap), blk, 0, st,
                           gu_ptr, x, w, k, beta, lb, h, ik_s16(), ik_gs());
        hipLaunchKernelGGL((ikf_moe_dn_dd_kernel<IKF_E_ML8FP8, IK_D, IK_F>), dim3(IK_D / 16 / IK_DD_DW, gcap), dim3(IK_DD_DT), 0, st, dn_ptr, h, ik_s16(), ik_gs());
    }
    const ikf_moe_combine_args ca{y, k, D, accumulate};
    hipLaunchKernelGGL(ikf_moe_combine_grp_k, dim3((IK_D + IK_THREADS - 1) / IK_THREADS, T), blk, 0, st, ca);
    return hipGetLastError() == hipSuccess;
}

// Inkling-2 binding of the shared expert-grouped WMMA MoE (rdna4-fast/rfp-moe.cu): fused gate|up blobs, SITU.
bool ikf_moe_wmma(int etype, const uint8_t * const * gu_ptr, const uint8_t * const * dn_ptr, const float * x,
                  const float * w, int k, int D, int F, float beta, float lb, float * y, int accumulate, int T,
                  hipStream_t st) {
    rfp_moe_desc d = {};
    d.etype = etype == IKF_E_NVFP4R ? RFP_E_NVFP4R : etype == IKF_E_NVFP4W ? RFP_E_NVFP4W : RFP_E_ML8FP8;
    d.act = RFP_ACT_SITU; d.act_a = beta; d.act_b = lb;
    d.D = D; d.F = F; d.k = k; d.T = T;
    d.gate_ptr = gu_ptr; d.up_ptr = nullptr; d.down_ptr = dn_ptr;
    d.x = x; d.x_ld = D; d.w = w; d.y = y; d.y_ld = D; d.accumulate = accumulate;
    return rfp_moe_wmma(&d, st);
}

// ikf_moe_wmma with skip_null (IKF_EXPERT_SPLIT): pairs whose gate pointer is null are not computed and add nothing to y.
// The engine calls it for the device-local pairs (null = remote) and for the device-1 pairs (null = local).
bool ikf_moe_wmma_x(int etype, const uint8_t * const * gu_ptr, const uint8_t * const * dn_ptr, const float * x,
                    const float * w, int k, int D, int F, float beta, float lb, float * y, int accumulate, int T,
                    hipStream_t st, int skip_null, const int32_t * drop_ids, int drop_ge, int defer) {
    rfp_moe_desc d = {};
    d.etype = etype == IKF_E_NVFP4R ? RFP_E_NVFP4R : etype == IKF_E_NVFP4W ? RFP_E_NVFP4W : RFP_E_ML8FP8;
    d.act = RFP_ACT_SITU; d.act_a = beta; d.act_b = lb;
    d.D = D; d.F = F; d.k = k; d.T = T;
    d.gate_ptr = gu_ptr; d.up_ptr = nullptr; d.down_ptr = dn_ptr;
    d.x = x; d.x_ld = D; d.w = w; d.y = y; d.y_ld = D; d.accumulate = accumulate;
    d.skip_null = skip_null ? 1 : 0;
    d.drop_ids = drop_ids;
    d.drop_ge = drop_ge;
    if (defer) rfp_moe_defer_next(1);   // the combine is left pending (rfp_moe_flush_combine); accumulate 1 is allowed here
    return rfp_moe_wmma(&d, st);
}

}  // extern "C"
