// rfp-moe-body.cuh -- bodies of the expert-grouped MoE (rfp.h section 2), see rfp-body.cuh for the convention.
// The __global__ wrappers are in rfp-moe.cu, the host function too.

#pragma once

#include "rfp-body.cuh"
#include "rfp.h"
#include "../aiter-integration/rdna4_fp8_gemm/nvfp4_radiance_layout.h"
#include "../aiter-integration/rdna4_fp8_gemm/ml8fp8_moe_layout.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "../inkling/ik-wire.cuh"
#include <cmath>
#include <cstdint>

namespace {

constexpr int RW_WAVE = 32, RW_WAVES = 8, RW_THREADS = RW_WAVE * RW_WAVES;
constexpr int RW_MAXP = 256;                 // T*k pairs (T <= 32, T*k <= 256)
constexpr int RW_MAXM = RFP_MOE_MAX_T;       // pairs per expert (one per token)
constexpr int RW_MAXT = RFP_MOE_MAX_T;
constexpr int RW_C = 8;                      // 16-K groups per chunk (D/16 and F/16 must be multiples: D, F % 128 == 0)
constexpr int RW_MAXXG = RFP_MOE_MAX_D / 16;

typedef short rw_s8 __attribute__((ext_vector_type(8)));
typedef float rw_f8 __attribute__((ext_vector_type(8)));
typedef float rw_f2 __attribute__((ext_vector_type(2)));
typedef unsigned int rw_u4 __attribute__((ext_vector_type(4)));

// Workspace of the expert-grouped MoE: the scratch of the phases and the fused-queue counter block (word 0: queue head,
// 1: abort, 2 + g: gate/up tiles done per group, RW_CTR_DIAG_*: group, count and tile total of the timed-out wait). The
// module's own block (rw_ws_glob) is the single-engine default; a launch with desc.ws or prep / combine args .ws uses that
// block instead (one per stream when several engines run, rfp-moe.cu rw_ws_for_stream), so concurrent launches do not share
// their scratch or their counters.
constexpr int RW_CTR_N = RW_MAXP + 6 + 48;
constexpr int RW_CTR_CH = RW_MAXP + 6;   // IKF_TP=2 streamed exchange: down tiles done per 192-column chunk (48 chunks max)
constexpr int RW_CTR_Q = 0, RW_CTR_ABORT = 1, RW_CTR_GU = 2;
constexpr int RW_CTR_DIAG_GRP = RW_MAXP + 2, RW_CTR_DIAG_SEEN = RW_MAXP + 3, RW_CTR_DIAG_NTP = RW_MAXP + 4;
constexpr int RW_CTR_TIMEOUTS = RW_MAXP + 5;   // timed-out waits since the host last cleared it (not reset by prep)
// a fused-queue wait that lasts longer than this (wall_clock64: 100 MHz on gfx12) aborts the launch instead of spinning
#ifndef RW_WAIT_TIMEOUT_TICKS
#define RW_WAIT_TIMEOUT_TICKS 200000000ull   // 2 s
#endif
struct rw_ws {
    unsigned int ctr[RW_CTR_N];
    int grp_n;
    int grp_cnt[RW_MAXP];
    int pair_on[RW_MAXP];                        // skip_null launches: 1 = pair in a group (its combine term counts)
    int grp_mem[RW_MAXP][RW_MAXM];
    uint4 xf[RW_MAXT][RW_MAXXG][2][2];           // [token][16-K group][K half][hi, lo]
    uint4 hf[RW_MAXP][RFP_MOE_MAX_F / 16][2][2]; // V2: gate/up output per pair as bf16 hi/lo B fragments
    float h[RW_MAXP][RFP_MOE_MAX_F];             // gate/up output per pair
    float dn[(size_t) RW_MAXP * RFP_MOE_MAX_D];  // down output per pair
};
__device__ rw_ws rw_ws_glob;
__device__ __forceinline__ rw_ws * rw_ws_of(const rfp_moe_desc & d) { return d.ws ? (rw_ws *) d.ws : &rw_ws_glob; }

// ---- numerics helpers ------------------------------------------------------------------------------------------
__device__ __forceinline__ void rw_fp4x8_to_e4m3(uint32_t wv, uint32_t & lo, uint32_t & hi) {
    const uint32_t t0 = 0x3c383000u, t1 = 0x4c484440u;
    const uint32_t ev = wv & 0x0F0F0F0Fu, od = (wv >> 4) & 0x0F0F0F0Fu;
    const uint32_t be = __builtin_amdgcn_perm(t1, t0, ev & 0x07070707u) | ((ev & 0x08080808u) << 4);
    const uint32_t bo = __builtin_amdgcn_perm(t1, t0, od & 0x07070707u) | ((od & 0x08080808u) << 4);
    lo = __builtin_amdgcn_perm(bo, be, 0x05010400u);
    hi = __builtin_amdgcn_perm(bo, be, 0x07030602u);
}
__device__ __forceinline__ void rw_e4m3x4(uint32_t w, float * o) {
    o[0] = __builtin_amdgcn_cvt_f32_fp8((int) w, 0); o[1] = __builtin_amdgcn_cvt_f32_fp8((int) w, 1);
    o[2] = __builtin_amdgcn_cvt_f32_fp8((int) w, 2); o[3] = __builtin_amdgcn_cvt_f32_fp8((int) w, 3);
}
__device__ __forceinline__ float rw_e4m3(uint32_t b) { return __builtin_amdgcn_cvt_f32_fp8((int) b, 0); }
__device__ __forceinline__ void rw_load8(const float * p, float * v) {
    const float4 a = *reinterpret_cast<const float4 *>(p), b = *reinterpret_cast<const float4 *>(p + 4);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}
__device__ __forceinline__ uint16_t rw_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
__device__ __forceinline__ void rw_split8(const float * v, uint4 & hi, uint4 & lo) {
    uint32_t a[4], b[4];
#pragma unroll
    for (int q = 0; q < 4; q++) {
        const uint16_t h0 = rw_bf16(v[2 * q]), h1 = rw_bf16(v[2 * q + 1]);
        a[q] = (uint32_t) h0 | ((uint32_t) h1 << 16);
        b[q] = (uint32_t) rw_bf16(v[2 * q] - __uint_as_float((uint32_t) h0 << 16)) |
               ((uint32_t) rw_bf16(v[2 * q + 1] - __uint_as_float((uint32_t) h1 << 16)) << 16);
    }
    hi = make_uint4(a[0], a[1], a[2], a[3]);
    lo = make_uint4(b[0], b[1], b[2], b[3]);
}
// exact values -> bf16 fragment (truncation is exact)
__device__ __forceinline__ uint4 rw_pack8(const float * v) {
    uint32_t a[4];
#pragma unroll
    for (int q = 0; q < 4; q++) a[q] = (__float_as_uint(v[2 * q]) >> 16) | (__float_as_uint(v[2 * q + 1]) & 0xffff0000u);
    return make_uint4(a[0], a[1], a[2], a[3]);
}
__device__ __forceinline__ rw_f8 rw_mma(uint4 a, uint4 b, rw_f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(rw_s8, a), __builtin_bit_cast(rw_s8, b), c);
}

__device__ __forceinline__ float rw_act(int act, float g, float u, float a, float b) {
    if (act == RFP_ACT_SITU) {
        const float sig = 1.f / (1.f + expf(-g));
        return a * tanhf(g / a) * sig * (b > 0.f ? b * tanhf(u / b) : u);
    }
    if (act == RFP_ACT_SWIGLU) return g / (1.f + expf(-g)) * u;
    // gelu (tanh approximation, as ggml_gelu)
    const float c = 0.7978845608f * (g + 0.044715f * g * g * g);
    return 0.5f * g * (1.f + tanhf(c)) * u;
}

// ---- A fragments -----------------------------------------------------------------------------------------------
// Expert blobs live in device global memory, but their pointers come out of a pointer table, so the compiler cannot
// infer the address space and emits FLAT loads (which also count against the LDS wait counter and serialize with the
// LDS traffic of the loop). The explicit global casts below give global_load_* with the same addresses and values.
typedef const __attribute__((address_space(1))) uint8_t  * rw_g8;
typedef const __attribute__((address_space(1))) uint32_t * rw_g32;
typedef const __attribute__((address_space(1))) float    * rw_gf;
template <int ET>
__device__ __forceinline__ void rw_load_a(const uint8_t * __restrict__ blob, int N, int K, int tile, int g, int lane,
                                          uint2 & q, uint32_t & sc) {
    const int NG = K / 16;
    if constexpr (ET == RFP_E_NVFP4R) {
        q.x = ((rw_g32) blob)[((size_t) tile * NG + g) * 32 + lane];
        q.y = 0;
        sc = ((rw_g8) blob)[nvfp4r_off_s(N, K) + (size_t) g * N + tile * 16 + (lane & 15)];
    } else {
        const rw_g32 p = (rw_g32) (blob + ((size_t) tile * NG + g) * 256 + lane * 8);
        q.x = p[0];
        q.y = p[1];
        sc = 0;
    }
}
template <int ET>
__device__ __forceinline__ uint4 rw_frag_a(uint2 q, uint32_t sc) {
    float f[8];
    if constexpr (ET == RFP_E_NVFP4R) {
        uint32_t lo, hi;
        rw_fp4x8_to_e4m3(q.x, lo, hi);
        rw_e4m3x4(lo, f);
        rw_e4m3x4(hi, f + 4);
        const float s = rw_e4m3(sc);
#pragma unroll
        for (int j = 0; j < 8; j++) f[j] *= s;
    } else {
        rw_e4m3x4(q.x, f);
        rw_e4m3x4(q.y, f + 4);
    }
    return rw_pack8(f);
}
// NVFP4 A fragment, IKF_MOE_FP4LUT path. Same f32 values as rw_frag_a<NVFP4R> (same ops, fewer of them):
// the sign goes to bit 7 with one and-or per nibble class, the scale multiply is packed f32, pack is one perm per pair.
__device__ __forceinline__ uint4 rw_frag_a_lut(uint2 q, uint32_t sc) {
    const uint32_t t0 = 0x3c383000u, t1 = 0x4c484440u;
    const uint32_t be = __builtin_amdgcn_perm(t1, t0, q.x & 0x07070707u) | ((q.x << 4) & 0x80808080u);
    const uint32_t bo = __builtin_amdgcn_perm(t1, t0, (q.x >> 4) & 0x07070707u) | (q.x & 0x80808080u);
    float f[8];
    rw_e4m3x4(__builtin_amdgcn_perm(bo, be, 0x05010400u), f);
    rw_e4m3x4(__builtin_amdgcn_perm(bo, be, 0x07030602u), f + 4);
    const float s = rw_e4m3(sc);
    const rw_f2 s2 = { s, s };
    uint32_t a[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        rw_f2 v = { f[2 * i], f[2 * i + 1] };
        v *= s2;
        a[i] = __builtin_amdgcn_perm(__float_as_uint(v.y), __float_as_uint(v.x), 0x07060302u);
    }
    return make_uint4(a[0], a[1], a[2], a[3]);
}
__device__ __forceinline__ float rw_ml8_scale(const uint8_t * __restrict__ blob, int N, int K, int g2, int n, bool s16) {
    return ml8fp8m_scale_f32(blob + ml8fp8m_off_s(N, K), (size_t) g2 * N + n, s16);   // fp32, or fp16 widened (exact)
}

// One tile set over all K. NT tiles, tile j in blob[j] (rows N[j]) at tile index tile[j]; B fragments shared.
template <int ET, int NT, typename BF>
__device__ __forceinline__ void rw_tiles(const uint8_t * const (&blob)[NT], const int (&N)[NT], int K,
                                         const int (&tile)[NT], int lane, BF bfrag, rw_f8 (&acc)[NT], bool s16) {
    const int NG = K / 16, h = lane >> 4;
    for (int g0 = 0; g0 < NG; g0 += RW_C) {
        uint2 q[NT][RW_C];
        uint32_t sc[NT][RW_C];
        float ms[NT][RW_C / 2];
        uint4 bh[RW_C], bl[RW_C];
#pragma unroll
        for (int j = 0; j < NT; j++) {
#pragma unroll
            for (int c = 0; c < RW_C; c++) rw_load_a<ET>(blob[j], N[j], K, tile[j], g0 + c, lane, q[j][c], sc[j][c]);
            if constexpr (ET == RFP_E_ML8FP8) {
#pragma unroll
                for (int c = 0; c < RW_C / 2; c++)
                    ms[j][c] = rw_ml8_scale(blob[j], N[j], K, (g0 + 2 * c) / 2, tile[j] * 16 + (lane & 15), s16);
            }
        }
#pragma unroll
        for (int c = 0; c < RW_C; c++) bfrag(g0 + c, h, bh[c], bl[c]);
#pragma unroll
        for (int j = 0; j < NT; j++) {
#pragma unroll
            for (int c = 0; c < RW_C; c += 2) {
                rw_f8 t;
#pragma unroll
                for (int i = 0; i < 8; i++) t[i] = 0.f;
                rw_f8 & dst = (ET == RFP_E_ML8FP8) ? t : acc[j];
#pragma unroll
                for (int cc = 0; cc < 2; cc++) {
                    const uint4 a = rw_frag_a<ET>(q[j][c + cc], sc[j][c + cc]);
                    dst = rw_mma(a, bh[c + cc], dst);
                    dst = rw_mma(a, bl[c + cc], dst);
                }
                if constexpr (ET == RFP_E_ML8FP8) {
#pragma unroll
                    for (int i = 0; i < 8; i++) acc[j][i] = fmaf(__shfl(ms[j][c / 2], 8 * h + i, 32), t[i], acc[j][i]);
                }
            }
        }
    }
}

// ---- K1: grouping + x fragments --------------------------------------------------------------------------------
struct rw_prep_args {
    const uint8_t * const * tbl;  int P;  const float * x;  int x_ld;  int T;  int D;
    int par;   // IKF_PREP_PAR: unrolled independent scans for the grouping (same member order)
    int skip;  // expert split: a pair whose pointer is null joins no group (rw_pair_on = 0)
    const int32_t * drop;  // expert split (device 0): a pair with drop[p] >= drop_ge joins no group (rw_pair_on = 0)
    int drop_ge;
    unsigned int * ctr;   // counter block (null: the module's)
    void * ws;            // workspace (null: the module's, rw_ws_glob)
};
struct rw_prep_lds {
    const uint8_t * s_ptr[RW_MAXP];
    int s_gid[RW_MAXP];
    int s_wsum[RW_WAVES];
};
static_assert(sizeof(rw_prep_lds) <= RFP_LDS_MAX, "rw_prep_lds does not fit");

// from rfp-moe.cu rw_prep_k (block 0 groups the pairs, the others convert x; 256 threads)
__device__ __forceinline__ void rw_prep_body(const rw_prep_args & a, const rfp_vb & vb, rw_prep_lds & s) {
    rw_ws * const W = a.ws ? (rw_ws *) a.ws : &rw_ws_glob;
    const uint8_t * const * tbl = a.tbl;  const int P = a.P;
    const float * x = a.x;  const int x_ld = a.x_ld, T = a.T, D = a.D;
    if (vb.x == 0) {
        const int tid = threadIdx.x, wave = tid / RW_WAVE, lane = tid % RW_WAVE;
        unsigned int * ctr = a.ctr ? a.ctr : rw_ws_glob.ctr;
        if (tid < RW_MAXP) ctr[RW_CTR_GU + tid] = 0u;    // counters of the fused gate/up -> down handshake
        if (tid == 0) { ctr[RW_CTR_Q] = 0u; ctr[RW_CTR_ABORT] = 0u; }
        if (tid < 48) ctr[RW_CTR_CH + tid] = 0u;
        if (tid < P) s.s_ptr[tid] = tbl[tid];
        __syncthreads();
        // a grouped pair: any pair without skip, else a pair with a non-null pointer (the default path never reads a null)
        const bool valid = tid < P && (!a.skip || s.s_ptr[tid] != nullptr) && (a.drop == nullptr || a.drop[tid] < a.drop_ge);
        if (a.skip && tid < P) W->pair_on[tid] = valid ? 1 : 0;
        bool lead = false;
        int first = 0;
        int before = 0, cnt = 0;
        if (valid && a.par) {
            // one pass, no early exit: the LDS reads are independent and unrolled. first = smallest j with the same
            // pointer, before = same-pointer pairs below tid, cnt = group size (the same values as the scans below)
            const uint8_t * mine = s.s_ptr[tid];
            first = P;
            #pragma unroll 32
            for (int j = 0; j < P; j++) {
                const bool eq = s.s_ptr[j] == mine;
                if (eq && first == P) first = j;
                before += (eq && j < tid) ? 1 : 0;
                cnt += eq ? 1 : 0;
            }
            lead = first == tid;
        } else if (valid) {
            while (s.s_ptr[first] != s.s_ptr[tid]) first++;
            lead = first == tid;
        }
        const unsigned long long lm = __ballot(lead);
        const int pre = __popcll(lm & ((1ull << lane) - 1ull));
        if (lane == 0) s.s_wsum[wave] = __popcll(lm);
        __syncthreads();
        int base = 0, total = 0;
        for (int wv = 0; wv < RW_WAVES; wv++) {
            if (wv < wave) base += s.s_wsum[wv];
            total += s.s_wsum[wv];
        }
        if (lead) s.s_gid[tid] = base + pre;
        __syncthreads();
        if (tid == 0) W->grp_n = total;
        if (valid) {
            const int gid = s.s_gid[first];
            if (!a.par) {
                for (int j = 0; j < P; j++) {
                    if (s.s_ptr[j] == s.s_ptr[tid]) {
                        if (j < tid) before++;
                        cnt++;
                    }
                }
            }
            if (before < RW_MAXM) W->grp_mem[gid][before] = tid;
            if (lead) W->grp_cnt[gid] = cnt < RW_MAXM ? cnt : RW_MAXM;
        }
        return;
    }
    const int XG = D / 16, n = T * XG * 2;
    for (int i = (vb.x - 1) * RW_THREADS + threadIdx.x; i < n; i += (vb.gx - 1) * RW_THREADS) {
        const int t = i / (XG * 2), g = (i / 2) % XG, hh = i % 2;
        float v[8];
        rw_load8(x + (size_t) t * x_ld + 16 * g + 8 * hh, v);
        uint4 hi, lo;
        rw_split8(v, hi, lo);
        W->xf[t][g][hh][0] = hi;
        W->xf[t][g][hh][1] = lo;
    }
}

// ---- K2: gate/up -------------------------------------------------------------------------------------------------
struct rw_gu_lds {};
static_assert(sizeof(rw_gu_lds) <= RFP_LDS_MAX, "rw_gu_lds does not fit");

// One gate/up wave tile: rows [16 rt, 16 rt + 16) of expert group grp, all members. Wave-local (no barriers).
template <int ET>
__device__ __forceinline__ void rw_gu_tile(const rfp_moe_desc & d, int grp, int rt, int lane) {
    rw_ws * const W = rw_ws_of(d);
    const int F = d.F, D = d.D, ntp = F / 16;
    const bool fused = d.up_ptr == nullptr;
    const int r = lane & 15, h = lane >> 4;
    const int cnt = W->grp_cnt[grp];
    const int p0 = W->grp_mem[grp][0];
    const uint8_t * gb = d.gate_ptr[p0];
    const uint8_t * ub = fused ? gb : d.up_ptr[p0];
    const uint8_t * const bl2[2] = { gb, ub };
    const int Nn[2] = { fused ? 2 * F : F, fused ? 2 * F : F };
    const int tl[2] = { rt, fused ? ntp + rt : rt };
    // members in N tiles of 16 (one tile unless the expert has more than 16 tokens)
    for (int m0 = 0; m0 < cnt; m0 += 16) {
        const int p_r = r + m0 < cnt ? W->grp_mem[grp][m0 + r] : -1;
        const int t_r = p_r >= 0 ? p_r / d.k : 0;
        auto bfrag = [&](int g, int hh, uint4 & bh, uint4 & bl) {
            if (p_r >= 0) { bh = W->xf[t_r][g][hh][0]; bl = W->xf[t_r][g][hh][1]; }
            else          { bh = make_uint4(0u, 0u, 0u, 0u); bl = bh; }
        };
        rw_f8 acc[2];
#pragma unroll
        for (int i = 0; i < 8; i++) { acc[0][i] = 0.f; acc[1][i] = 0.f; }
        rw_tiles<ET, 2>(bl2, Nn, D, tl, lane, bfrag, acc, d.s16 != 0);
        if (p_r >= 0) {
            const float wr = d.w[p_r];
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const int row = rt * 16 + 8 * h + i;
                float G = acc[0][i], U = acc[1][i];
                if constexpr (ET == RFP_E_NVFP4R) {
                    G *= reinterpret_cast<const float *>(gb + nvfp4r_off_g(Nn[0], D))[nvfp4r_g_index(row, d.gs != 0)];
                    U *= reinterpret_cast<const float *>(ub + nvfp4r_off_g(Nn[1], D))[nvfp4r_g_index(fused ? F + row : row, d.gs != 0)];
                }
                W->h[p_r][row] = rw_act(d.act, G, U, d.act_a, d.act_b) * wr;
            }
        }
    }
}

// from rfp-moe.cu rw_gu_k (persistent loop over items, virtual grid vb.gx)
template <int ET>
__device__ __forceinline__ void rw_gu_body(const rfp_moe_desc & d, const rfp_vb & vb, rw_gu_lds & s) {
    rw_ws * const W = rw_ws_of(d);
    const int ntp = d.F / 16, nrb = (ntp + RW_WAVES - 1) / RW_WAVES;
    const int wave = threadIdx.x / RW_WAVE, lane = threadIdx.x % RW_WAVE;
    const int n_items = W->grp_n * nrb;
    for (int item = vb.x; item < n_items; item += vb.gx) {
        const int grp = item / nrb, rt = (item % nrb) * RW_WAVES + wave;
        if (rt >= ntp) continue;                       // wave-uniform (no block barriers below)
        rw_gu_tile<ET>(d, grp, rt, lane);
    }
}

// ---- K3: down ----------------------------------------------------------------------------------------------------
struct rw_dn_lds {};
static_assert(sizeof(rw_dn_lds) <= RFP_LDS_MAX, "rw_dn_lds does not fit");

// One down wave tile: output rows [16 nt, 16 nt + 16) of expert group grp, all members. Reads rw_h of the group:
// the caller guarantees the gate/up tiles of the group are complete. Wave-local (no barriers).
template <int ET>
__device__ __forceinline__ void rw_dn_tile(const rfp_moe_desc & d, int grp, int nt, int lane) {
    rw_ws * const W = rw_ws_of(d);
    const int F = d.F, D = d.D;
    const int r = lane & 15, h = lane >> 4;
    const int cnt = W->grp_cnt[grp];
    const uint8_t * const db[1] = { d.down_ptr[W->grp_mem[grp][0]] };
    const int Nn[1] = { D };
    const int tl[1] = { nt };
    // members in N tiles of 16 (one tile unless the expert has more than 16 tokens)
    for (int m0 = 0; m0 < cnt; m0 += 16) {
        const int p_r = r + m0 < cnt ? W->grp_mem[grp][m0 + r] : -1;
        auto bfrag = [&](int g, int hh, uint4 & bh, uint4 & bl) {
            if (p_r >= 0) {
                float v[8];
                rw_load8(&W->h[p_r][16 * g + 8 * hh], v);
                rw_split8(v, bh, bl);
            } else {
                bh = make_uint4(0u, 0u, 0u, 0u); bl = bh;
            }
        };
        rw_f8 acc[1];
#pragma unroll
        for (int i = 0; i < 8; i++) acc[0][i] = 0.f;
        rw_tiles<ET, 1>(db, Nn, F, tl, lane, bfrag, acc, d.s16 != 0);
        if (p_r >= 0) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const int row = nt * 16 + 8 * h + i;
                float v = acc[0][i];
                if constexpr (ET == RFP_E_NVFP4R) v *= reinterpret_cast<const float *>(db[0] + nvfp4r_off_g(D, F))[nvfp4r_g_index(row, d.gs != 0)];
                W->dn[(size_t) p_r * D + row] = v;
            }
        }
    }
}

// from rfp-moe.cu rw_dn_k (persistent loop over items, virtual grid vb.gx)
template <int ET>
__device__ __forceinline__ void rw_dn_body(const rfp_moe_desc & d, const rfp_vb & vb, rw_dn_lds & s) {
    rw_ws * const W = rw_ws_of(d);
    const int D = d.D, ntl = D / 16, nrb = (ntl + RW_WAVES - 1) / RW_WAVES;
    const int wave = threadIdx.x / RW_WAVE, lane = threadIdx.x % RW_WAVE;
    const int n_items = W->grp_n * nrb;
    for (int item = vb.x; item < n_items; item += vb.gx) {
        const int grp = item / nrb, nt = (item % nrb) * RW_WAVES + wave;
        if (nt >= ntl) continue;
        rw_dn_tile<ET>(d, grp, nt, lane);
    }
}

// ---- K2+K3 fused (direct path, rfp_moe_wmma without IKF_MOE_RW_OLD) ---------------------------------------------
// One persistent grid. Waves take tiles from a global queue one at a time: all gate/up tiles first (expert-group
// major), then the down tiles of the same order. A down tile waits until the gate/up tiles of its group are complete
// (RW_CTR_GU counters). Tiles of the queue are always taken by running waves before any wave waits on them, so the wait
// cannot deadlock; every tile computes exactly what the split kernels compute (same numerics). The next tile index
// is requested by lane 0 before the current tile runs.
// fused queue: true once the launch aborted (a wait timed out in some wave). Reads one word, wave-uniform.
__device__ __forceinline__ bool rw_aborted(const unsigned int * ctr) {
    return __hip_atomic_load(&ctr[RW_CTR_ABORT], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u;
}

// fused queue: waits until the ntp gate/up tiles of group grp are done. Lane 0 polls (the wait is wave-uniform); a wait
// longer than RW_WAIT_TIMEOUT_TICKS, or an abort set elsewhere, ends the wait with false in every lane of the wave. The
// abort word is set by the timed-out wave (its group and count go to the diagnostic words). Returns a wave-uniform result.
__device__ __forceinline__ bool rw_wait_gu(unsigned int * ctr, int grp, int ntp, int lane) {
    int ok = 1;
    if (lane == 0) {
        const unsigned long long t0 = (unsigned long long) wall_clock64();
        for (;;) {
            const unsigned int seen = __hip_atomic_load(&ctr[RW_CTR_GU + grp], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            if (seen >= (unsigned int) ntp) break;
            if (rw_aborted(ctr)) { ok = 0; break; }
            if ((unsigned long long) wall_clock64() - t0 > RW_WAIT_TIMEOUT_TICKS) {
                // diagnostics for the host (no device printf: it is not used by the MoE kernels)
                __hip_atomic_store(&ctr[RW_CTR_DIAG_GRP], (unsigned int) grp, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&ctr[RW_CTR_DIAG_SEEN], seen, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&ctr[RW_CTR_DIAG_NTP], (unsigned int) ntp, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_fetch_add(&ctr[RW_CTR_TIMEOUTS], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&ctr[RW_CTR_ABORT], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                ok = 0;
                break;
            }
            __builtin_amdgcn_s_sleep(2);
        }
    }
    ok = __shfl(ok, 0, RW_WAVE);
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    return ok != 0;
}

template <int ET>
__device__ __forceinline__ void rw_moe_fused_body(const rfp_moe_desc & d) {
    rw_ws * const W = rw_ws_of(d);
    const int ntp = d.F / 16, ntl = d.D / 16;
    const int lane = threadIdx.x % RW_WAVE;
    const int n_gu = W->grp_n * ntp, n_all = W->grp_n * (ntp + ntl);
    unsigned int * ctr = d.ctr ? d.ctr : rw_ws_glob.ctr;
    unsigned int idx = 0u;
    if (lane == 0) idx = atomicAdd(&ctr[RW_CTR_Q], 1u);
    idx = __shfl(idx, 0, RW_WAVE);
    while ((int) idx < n_all) {
        if (rw_aborted(ctr)) break;
        unsigned int nxt = 0u;
        if (lane == 0) nxt = atomicAdd(&ctr[RW_CTR_Q], 1u);
        if ((int) idx < n_gu) {
            const int grp = (int) idx / ntp;
            rw_gu_tile<ET>(d, grp, (int) idx % ntp, lane);
            __threadfence();                                   // this wave's rw_h stores before the count
            if (lane == 0)
                __hip_atomic_fetch_add(&ctr[RW_CTR_GU + grp], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            const int j = (int) idx - n_gu, grp = j / ntl;
            if (!rw_wait_gu(ctr, grp, ntp, lane)) break;
            rw_dn_tile<ET>(d, grp, j % ntl, lane);
        }
        idx = __shfl(nxt, 0, RW_WAVE);
    }
}

// ---- V2 (IKF_MOE_V2=1, rfp_moe_wmma_v variant 1): same math and accumulation order as V1 ------------------------
// (a) chunks of RW_C2 groups are double buffered: chunk c+1 loads are in flight while chunk c runs its WMMAs.
// (b) gate/up stores its output already split to bf16 hi/lo B fragments (rw_hf), so down tiles do no split and read
//     the same 32 B per lane as the hi/lo values of V1 (bit-identical: the split is applied to the same f32 values).
constexpr int RW_C2 = 4;                     // 16-K groups per pipelined chunk; NG (= K/16) is a multiple of 2 * RW_C2
// Chunk size per format: NVFP4W needs C % 4 == 0. For the others C = 2 halves the A/B buffers of rw_tiles2 (fewer VGPRs);
// the accumulation order is the same for any C (see rw_tiles2).
constexpr int RW_C2_LO = 2;
template <int ET> constexpr int rw_chunk_c = ET == RFP_E_NVFP4W ? RW_C2 : RW_C2_LO;

template <int NT, int C = RW_C2>
struct rw2_buf {
    uint2 q[NT][C];
    uint32_t sc[NT][C];
    float ms[NT][C / 2];
    uint4 bh[C], bl[C];
};

template <int ET, int NT, typename BF, int C = RW_C2>
__device__ __forceinline__ void rw_load2(const uint8_t * const (&blob)[NT], const int (&N)[NT], int K,
                                         const int (&tile)[NT], int lane, int g0, BF bfrag, rw2_buf<NT, C> & b, bool s16) {
    const int h = lane >> 4;
#pragma unroll
    for (int j = 0; j < NT; j++) {
        if constexpr (ET == RFP_E_NVFP4W) {
            // 16-byte lane layout: one uint4 of W words and one u32 of scale bytes per (tile, quad of groups)
            static_assert(C % 4 == 0, "W16 needs whole quads of 16-K groups per chunk");
            const int NQ = K / 64;
#pragma unroll
            for (int c4 = 0; c4 < C; c4 += 4) {
                const size_t tq = (size_t) tile[j] * NQ + (size_t) ((g0 + c4) >> 2);
                const rw_u4 w = ((const __attribute__((address_space(1))) rw_u4 *) blob[j])[tq * 32 + lane];
                const uint32_t s4 = ((rw_g32) (blob[j] + nvfp4r_off_s(N[j], K)))[tq * 16 + (lane & 15)];
                b.q[j][c4 + 0] = make_uint2(w.x, 0u);  b.sc[j][c4 + 0] = s4;
                b.q[j][c4 + 1] = make_uint2(w.y, 0u);  b.sc[j][c4 + 1] = s4 >> 8;
                b.q[j][c4 + 2] = make_uint2(w.z, 0u);  b.sc[j][c4 + 2] = s4 >> 16;
                b.q[j][c4 + 3] = make_uint2(w.w, 0u);  b.sc[j][c4 + 3] = s4 >> 24;
            }
        } else {
#pragma unroll
            for (int c = 0; c < C; c++) rw_load_a<ET>(blob[j], N[j], K, tile[j], g0 + c, lane, b.q[j][c], b.sc[j][c]);
        }
        if constexpr (ET == RFP_E_ML8FP8) {
#pragma unroll
            for (int c = 0; c < C / 2; c++)
                b.ms[j][c] = rw_ml8_scale(blob[j], N[j], K, (g0 + 2 * c) / 2, tile[j] * 16 + (lane & 15), s16);
        }
    }
#pragma unroll
    for (int c = 0; c < C; c++) bfrag(g0 + c, h, b.bh[c], b.bl[c]);
}

template <int ET, bool L, int NT, int C = RW_C2>
__device__ __forceinline__ void rw_comp2(const rw2_buf<NT, C> & b, int lane, rw_f8 (&acc)[NT]) {
    const int h = lane >> 4;
#pragma unroll
    for (int j = 0; j < NT; j++) {
#pragma unroll
        for (int c = 0; c < C; c += 2) {
            rw_f8 t;
#pragma unroll
            for (int i = 0; i < 8; i++) t[i] = 0.f;
            rw_f8 & dst = (ET == RFP_E_ML8FP8) ? t : acc[j];
#pragma unroll
            for (int cc = 0; cc < 2; cc++) {
                uint4 a;
                if constexpr (L) a = rw_frag_a_lut(b.q[j][c + cc], b.sc[j][c + cc]);
                else             a = rw_frag_a<ET == RFP_E_NVFP4W ? RFP_E_NVFP4R : ET>(b.q[j][c + cc], b.sc[j][c + cc]);
                dst = rw_mma(a, b.bh[c + cc], dst);
                dst = rw_mma(a, b.bl[c + cc], dst);
            }
            if constexpr (ET == RFP_E_ML8FP8) {
#pragma unroll
                for (int i = 0; i < 8; i++) acc[j][i] = fmaf(__shfl(b.ms[j][c / 2], 8 * h + i, 32), t[i], acc[j][i]);
            }
        }
    }
}

// Same tile set as rw_tiles, software pipelined. NG must be a multiple of C (K multiple of 16 C: 64 for C = 4); when NG is
// an odd number of chunks the last iteration runs chunk A only (same accumulation order as the even case for the chunks
// before it, so K % 128 == 0 shapes are unchanged).
template <int ET, bool L, int NT, typename BF, int C = RW_C2>
__device__ __forceinline__ void rw_tiles2(const uint8_t * const (&blob)[NT], const int (&N)[NT], int K,
                                          const int (&tile)[NT], int lane, BF bfrag, rw_f8 (&acc)[NT], bool s16) {
    const int NG = K / 16;
    rw2_buf<NT, C> A, B;
    rw_load2<ET, NT, BF, C>(blob, N, K, tile, lane, 0, bfrag, A, s16);
    for (int g0 = 0; g0 < NG; g0 += 2 * C) {
        const bool hasB = g0 + C < NG;
        if (hasB) rw_load2<ET, NT, BF, C>(blob, N, K, tile, lane, g0 + C, bfrag, B, s16);
        rw_comp2<ET, L, NT, C>(A, lane, acc);
        if (g0 + 2 * C < NG) rw_load2<ET, NT, BF, C>(blob, N, K, tile, lane, g0 + 2 * C, bfrag, A, s16);
        if (hasB) rw_comp2<ET, L, NT, C>(B, lane, acc);
    }
}

// V2 gate/up wave tile: as rw_gu_tile, output stored as rw_hf[pair][F group rt][half h][hi, lo].
// Lane (r, h) holds F rows rt*16 + 8h + i (i < 8) of member r, which is the 16-K group rt, half h of the down B operand.
template <int ET, bool L>
__device__ __forceinline__ void rw_gu_tile2(const rfp_moe_desc & d, int grp, int rt, int lane) {
    rw_ws * const W = rw_ws_of(d);
    const int F = d.F, D = d.D, ntp = F / 16;
    const bool fused = d.up_ptr == nullptr;
    const int r = lane & 15, h = lane >> 4;
    const int cnt = W->grp_cnt[grp];
    const int p0 = W->grp_mem[grp][0];
    const uint8_t * gb = d.gate_ptr[p0];
    const uint8_t * ub = fused ? gb : d.up_ptr[p0];
    const uint8_t * const bl2[2] = { gb, ub };
    const int Nn[2] = { fused ? 2 * F : F, fused ? 2 * F : F };
    const int tl[2] = { rt, fused ? ntp + rt : rt };
    for (int m0 = 0; m0 < cnt; m0 += 16) {
        const int p_r = r + m0 < cnt ? W->grp_mem[grp][m0 + r] : -1;
        const int t_r = p_r >= 0 ? p_r / d.k : 0;
        auto bfrag = [&](int g, int hh, uint4 & bh, uint4 & bl) {
            if (p_r >= 0) { bh = W->xf[t_r][g][hh][0]; bl = W->xf[t_r][g][hh][1]; }
            else          { bh = make_uint4(0u, 0u, 0u, 0u); bl = bh; }
        };
        rw_f8 acc[2];
#pragma unroll
        for (int i = 0; i < 8; i++) { acc[0][i] = 0.f; acc[1][i] = 0.f; }
        rw_tiles2<ET, L, 2, decltype(bfrag), rw_chunk_c<ET>>(bl2, Nn, D, tl, lane, bfrag, acc, d.s16 != 0);
        if (p_r >= 0) {
            const float wr = d.w[p_r];
            float hv[8];
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const int row = rt * 16 + 8 * h + i;
                float G = acc[0][i], U = acc[1][i];
                if constexpr (ET != RFP_E_ML8FP8) {
                    G *= reinterpret_cast<const float *>(gb + nvfp4r_off_g(Nn[0], D))[nvfp4r_g_index(row, d.gs != 0)];
                    U *= reinterpret_cast<const float *>(ub + nvfp4r_off_g(Nn[1], D))[nvfp4r_g_index(fused ? F + row : row, d.gs != 0)];
                }
                hv[i] = rw_act(d.act, G, U, d.act_a, d.act_b) * wr;
                // V1 rounds this product to f32 through rw_h; here it stays in a register, so force the rounding
                asm volatile("" : "+v"(hv[i]));
            }
            rw_split8(hv, W->hf[p_r][rt][h][0], W->hf[p_r][rt][h][1]);
        }
    }
}

// IKF_MOE_GU2=1: one wave item covers TWO adjacent F row tiles (gate rt, rt+1 and up rt, rt+1: 4 tiles sharing one
// B fragment stream), halving the activation (rw_xf) traffic per weight byte. Each tile's WMMA sequence and epilogue
// are those of rw_gu_tile2, so the outputs are bit-identical. ntp (= F / 16) must be even.
template <int ET, bool L>
__device__ __forceinline__ void rw_gu_tile2x2(const rfp_moe_desc & d, int grp, int rt0, int lane) {
    rw_ws * const W = rw_ws_of(d);
    const int F = d.F, D = d.D, ntp = F / 16;
    const bool fused = d.up_ptr == nullptr;
    const int r = lane & 15, h = lane >> 4;
    const int cnt = W->grp_cnt[grp];
    const int p0 = W->grp_mem[grp][0];
    const uint8_t * gb = d.gate_ptr[p0];
    const uint8_t * ub = fused ? gb : d.up_ptr[p0];
    const uint8_t * const bl4[4] = { gb, gb, ub, ub };
    const int NN = fused ? 2 * F : F;
    const int Nn[4] = { NN, NN, NN, NN };
    const int uo = fused ? ntp : 0;
    const int tl[4] = { rt0, rt0 + 1, uo + rt0, uo + rt0 + 1 };
    for (int m0 = 0; m0 < cnt; m0 += 16) {
        const int p_r = r + m0 < cnt ? W->grp_mem[grp][m0 + r] : -1;
        const int t_r = p_r >= 0 ? p_r / d.k : 0;
        auto bfrag = [&](int g, int hh, uint4 & bh, uint4 & bl) {
            if (p_r >= 0) { bh = W->xf[t_r][g][hh][0]; bl = W->xf[t_r][g][hh][1]; }
            else          { bh = make_uint4(0u, 0u, 0u, 0u); bl = bh; }
        };
        rw_f8 acc[4];
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int i = 0; i < 8; i++) acc[j][i] = 0.f;
        rw_tiles2<ET, L, 4, decltype(bfrag), 2>(bl4, Nn, D, tl, lane, bfrag, acc, d.s16 != 0);   // C = 2: 4 tiles fit the VGPRs
        if (p_r >= 0) {
            const float wr = d.w[p_r];
#pragma unroll
            for (int q = 0; q < 2; q++) {
                const int rt = rt0 + q;
                float hv[8];
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    const int row = rt * 16 + 8 * h + i;
                    float G = acc[q][i], U = acc[2 + q][i];
                    if constexpr (ET != RFP_E_ML8FP8) {
                        G *= reinterpret_cast<const float *>(gb + nvfp4r_off_g(Nn[0], D))[nvfp4r_g_index(row, d.gs != 0)];
                        U *= reinterpret_cast<const float *>(ub + nvfp4r_off_g(Nn[2], D))[nvfp4r_g_index(fused ? F + row : row, d.gs != 0)];
                    }
                    hv[i] = rw_act(d.act, G, U, d.act_a, d.act_b) * wr;
                    asm volatile("" : "+v"(hv[i]));
                }
                rw_split8(hv, W->hf[p_r][rt][h][0], W->hf[p_r][rt][h][1]);
            }
        }
    }
}

// V2 down wave tile: as rw_dn_tile, B operand read as pre-split fragments (rw_hf) instead of splitting rw_h.
template <int ET, bool L>
__device__ __forceinline__ void rw_dn_tile2(const rfp_moe_desc & d, int grp, int nt, int lane) {
    rw_ws * const W = rw_ws_of(d);
    const int F = d.F, D = d.D;
    const int r = lane & 15, h = lane >> 4;
    const int cnt = W->grp_cnt[grp];
    const uint8_t * const db[1] = { d.down_ptr[W->grp_mem[grp][0]] };
    const int Nn[1] = { D };
    const int tl[1] = { nt };
    for (int m0 = 0; m0 < cnt; m0 += 16) {
        const int p_r = r + m0 < cnt ? W->grp_mem[grp][m0 + r] : -1;
        auto bfrag = [&](int g, int hh, uint4 & bh, uint4 & bl) {
            if (p_r >= 0) { bh = W->hf[p_r][g][hh][0]; bl = W->hf[p_r][g][hh][1]; }
            else          { bh = make_uint4(0u, 0u, 0u, 0u); bl = bh; }
        };
        rw_f8 acc[1];
#pragma unroll
        for (int i = 0; i < 8; i++) acc[0][i] = 0.f;
        rw_tiles2<ET, L, 1, decltype(bfrag), rw_chunk_c<ET>>(db, Nn, F, tl, lane, bfrag, acc, d.s16 != 0);
        if (p_r >= 0) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const int row = nt * 16 + 8 * h + i;
                float v = acc[0][i];
                if constexpr (ET != RFP_E_ML8FP8) v *= reinterpret_cast<const float *>(db[0] + nvfp4r_off_g(D, F))[nvfp4r_g_index(row, d.gs != 0)];
                W->dn[(size_t) p_r * D + row] = v;
            }
        }
    }
}

// IKF_TP=2 streamed exchange: chunk c (192 columns) of every token's combined partial -> ml16_12 units, by one wave.
// Combine order as rw_combine_body (fixed slot order from 0.f); quantization as ik_wire_quant32 (the block max is exact
// under any reduction order), so the units equal ik_wire_encode_group of the combined row.
__device__ __forceinline__ void rw_tp_emit_chunk(const rfp_moe_desc & d, const rw_ws * W, int c, int lane, int t_lo, int t_hi) {
    const int D = d.D, k = d.k, J = D / 192;
    const unsigned seq = d.tp_base[0] + d.tp_e + 1u;
    ik_wire_unit * U = (ik_wire_unit *) d.tp_units;
    ik_wire_unit * R = (ik_wire_unit *) d.tp_push;
    for (int t = t_lo; t < t_hi; ++t) {
        const int j = t * J + c;
        uint32_t sw[3] = { 0u, 0u, 0u };
        for (int b = 0; b < 6; ++b) {
            const int col = 192 * c + 32 * b + lane;
            float v = 0.f;
            for (int s_ = 0; s_ < k; s_++) v += W->dn[(size_t) (t * k + s_) * D + col];
            float am = fabsf(v);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor(am, o, RW_WAVE));
            const uint16_t sb = ik_wire_scale_bits(am);
            const float dd = ik_wire_scale_d(sb);
            const float id = dd ? 1.0f / dd : 0.0f;
            const int q = (int) fminf(fmaxf(roundf(v * id), -2047.0f), 2047.0f);
            int qq[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) qq[i] = __shfl(q, (lane & ~7) + i, RW_WAVE);
            if ((lane & 7) == 0) {
                uint32_t w[3];
                ik_wire_pack8(qq, w);
                const int u = 25 * j + 4 * b + (lane >> 3);
                ik_wire_store(U + u, w, seq);
                if (R) ik_wire_store(R + u, w, seq);
            }
            sw[b >> 1] |= (uint32_t) sb << (16 * (b & 1));
        }
        if (lane == 0) {
            ik_wire_store(U + 25 * j + 24, sw, seq);
            if (R) ik_wire_store(R + 25 * j + 24, sw, seq);
        }
    }
    if (d.tp_flags & 1u) __threadfence();          // read on this device (push agent)
    else                 __threadfence_system();   // the units are read by (or were pushed to) the other card
}

// V2 fused queue: rw_moe_fused_body with the V2 tiles (same queue order, handshake and wait).
template <int ET, bool L, bool P2 = false>
__device__ __forceinline__ void rw_moe2_fused_body(const rfp_moe_desc & d) {
    rw_ws * const W = rw_ws_of(d);
    const int ntp = d.F / 16, ntl = d.D / 16;
    const int lane = threadIdx.x % RW_WAVE;
    const int ngi = P2 ? ntp / 2 : ntp;                 // gate/up items per group (P2: tile pairs)
    // IKF_TP=2 streamed exchange: after the down tiles, one emit item per (192-column chunk, token)
    const int n_dn = W->grp_n * ntl, n_em = d.tp_units ? (d.D / 192) * d.T : 0;
    const int n_gu = W->grp_n * ngi, n_all = n_gu + n_dn + n_em;
    unsigned int * ctr = d.ctr ? d.ctr : rw_ws_glob.ctr;
    unsigned int idx = 0u;
    if (lane == 0) idx = atomicAdd(&ctr[RW_CTR_Q], 1u);
    idx = __shfl(idx, 0, RW_WAVE);
    while ((int) idx < n_all) {
        if (rw_aborted(ctr)) break;
        unsigned int nxt = 0u;
        if (lane == 0) nxt = atomicAdd(&ctr[RW_CTR_Q], 1u);
        if ((int) idx >= n_gu + n_dn) {
            // emit item: wait until every down tile of chunk c is done (chunk counter, same bounded wait as gate/up), then
            // encode (and push) token t's 192 columns of the combined partial
            const int q = (int) idx - n_gu - n_dn, c = q / d.T, t = q % d.T;
            if (!rw_wait_gu(ctr, (RW_CTR_CH - RW_CTR_GU) + c, 12 * W->grp_n, lane)) break;
            rw_tp_emit_chunk(d, W, c, lane, t, t + 1);
        } else if ((int) idx < n_gu) {
            const int grp = (int) idx / ngi;
            if constexpr (P2) rw_gu_tile2x2<ET, L>(d, grp, 2 * ((int) idx % ngi), lane);
            else              rw_gu_tile2<ET, L>(d, grp, (int) idx % ngi, lane);
            __threadfence();                                   // this wave's rw_hf stores before the count
            if (lane == 0)
                __hip_atomic_fetch_add(&ctr[RW_CTR_GU + grp], P2 ? 2u : 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else if (d.tp_units) {
            // IKF_TP=2 streamed exchange: down tiles chunk-major (all groups of a 16-row tile, tile by tile); the wave that
            // completes the last tile of a 192-column chunk emits the chunk
            const int j = (int) idx - n_gu, nt = j / W->grp_n, grp = j % W->grp_n;
            if (!rw_wait_gu(ctr, grp, ntp, lane)) break;
            rw_dn_tile2<ET, L>(d, grp, nt, lane);
            __threadfence();                                   // this wave's rw_dn stores before the chunk count
            if (lane == 0) __hip_atomic_fetch_add(&ctr[RW_CTR_CH + nt / 12], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            const int j = (int) idx - n_gu, grp = j / ntl;
            if (!rw_wait_gu(ctr, grp, ntp, lane)) break;
            rw_dn_tile2<ET, L>(d, grp, j % ntl, lane);
        }
        idx = __shfl(nxt, 0, RW_WAVE);
    }
}

// ---- K4: fixed-order slot sum --------------------------------------------------------------------------------------
struct rw_combine_args {
    float * y;  int y_ld;  int k;  int D;  int accumulate;
    int skip;   // expert split: slots with pair_on = 0 add nothing
    void * ws;  // workspace (null: the module's)
};
struct rw_combine_lds {};
static_assert(sizeof(rw_combine_lds) <= RFP_LDS_MAX, "rw_combine_lds does not fit");

// from rfp-moe.cu rw_combine_k (grid x: columns, grid y: tokens)
__device__ __forceinline__ void rw_combine_body(const rw_combine_args & a, const rfp_vb & vb, rw_combine_lds & s) {
    rw_ws * const W = a.ws ? (rw_ws *) a.ws : &rw_ws_glob;
    float * y = a.y;  const int y_ld = a.y_ld, k = a.k, D = a.D, accumulate = a.accumulate, skip = a.skip;
    const int t = vb.y, n = vb.x * RW_THREADS + threadIdx.x;
    if (n >= D) return;
    float v = 0.f;
    for (int s_ = 0; s_ < k; s_++) {
        if (skip && !W->pair_on[t * k + s_]) continue;
        v += W->dn[(size_t) (t * k + s_) * D + n];
    }
    float * o = y + (size_t) t * y_ld + n;
    *o = accumulate ? (*o + v) : v;
}

} // namespace
