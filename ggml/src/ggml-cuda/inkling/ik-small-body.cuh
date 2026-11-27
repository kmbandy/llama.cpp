// ik-small-body.cuh -- "body" convention (rdna4-fast/rfp-body.cuh) for the small fused Inkling-2 ops of ik-small.cu.
//
// Every op of ik-small.cu that used to be a __global__ kernel is written here as:
//     struct <op>_lds { ...the former __shared__ arrays... };          (LDS of one virtual block)
//     [struct <op>_args { ...loose kernel params... };]                 (when the kernel had loose params)
//     __device__ void <op>_body(const <args> & a, const rfp_vb & vb, <op>_lds & s);
// vb replaces blockIdx / gridDim (vb.x/y/z, vb.gx/gy/gz). The block is 256 threads (IKS_NT), as before.
// ik-small.cu keeps the __global__ wrappers (same names, same launch configuration, same host code), each one
//     __shared__ <op>_lds s;  <op>_body(args, rfp_vb_hw(), s);
// The math, the order of the floating point operations and the grids are those of the original kernels.
//
// Everything below sits in an anonymous namespace: every translation unit that includes this header gets its own
// __device__ scratch / counters and helper functions.

#pragma once

#include "inkling-fast.h"
#include "../rdna4-fast/rfp-body.cuh"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <math.h>
#include <stdint.h>
// ---- G97 pair16: a pair row pointer with bit 0 set means "write bf16": the row's 2D values are stored as RNE bf16 (the
// ikf_cvt_bf16 rounding) in the first half of the f32 row (bf16 element c at byte 2 c of the row start), so the controller
// down GEMM reads them directly (ld = 2 x the f32 row stride) with no conversion launch. Untagged: f32 as before.
__device__ __forceinline__ void ikf_pair_st(float * row, int c, float v) {
    const uintptr_t u = (uintptr_t) row;
    if (u & 1u) {
        uint32_t b = __float_as_uint(v);
        b += 0x7fffu + ((b >> 16) & 1u);
        reinterpret_cast<uint16_t *>(u & ~(uintptr_t) 1)[c] = (uint16_t) (b >> 16);
    } else {
        row[c] = v;
    }
}
__device__ __forceinline__ uint16_t ikf_pair_bf(float v) {
    uint32_t b = __float_as_uint(v);
    b += 0x7fffu + ((b >> 16) & 1u);
    return (uint16_t) (b >> 16);
}
// float4 slot c4 of the row
__device__ __forceinline__ void ikf_pair_st4(float * row, int c4, float4 v) {
    const uintptr_t u = (uintptr_t) row;
    if (u & 1u) {
        uint2 o;
        o.x = (uint32_t) ikf_pair_bf(v.x) | ((uint32_t) ikf_pair_bf(v.y) << 16);
        o.y = (uint32_t) ikf_pair_bf(v.z) | ((uint32_t) ikf_pair_bf(v.w) << 16);
        reinterpret_cast<uint2 *>(u & ~(uintptr_t) 1)[c4] = o;
    } else {
        reinterpret_cast<float4 *>(row)[c4] = v;
    }
}

namespace {

#define IKS_NT      256              // threads per block = 8 x wave32
#define IKS_NW      8                // warps per block
#define IKS_MAXS    IKF_MAX_STATES   // 8 mixed states
#define IKS_MAXQ    4                // queries per mix (ikf_mix_rms n_q <= 4, loop messages use 4)
#define IKS_MAXCORE 32               // core layers per loop-message launch
#define IKS_MAXK    16               // experts per token (router)
#define IKS_HDMAX   256              // head dim staging limit in ikf_attn_prep
#define IKS_MAXH    64               // kv heads (counter array size)
#define IKS_MAXL    16               // conv taps limit
#define IKS_CH      256              // channels per slice block (scalar ops: one channel per thread)
#define IKS_MAXSL   64               // channel slices (post_conv counters): D <= 16384
#define IKS_MIX_EPS 1e-6f            // eps hard-coded in graph::mix (ggml_rms_norm(states, 1e-6f))
#define IKS_CTRL_EPS 1e-6f           // eps of control() pair norms (ggml_rms_norm in control())
#define IKS_K4      3                // float4 slots per thread in the mix core (states kept in registers)
#define IKS_MIX_MAXD (IKS_K4 * IKS_NT * 4)   // D <= 3072 for the mix core
#define IKS_NV      64               // reduction width of the mix core (44 used: 8 x (sumsq + 4 dots) + 4 msg sumsq)
#define IKS_SL4     64               // float4 per output slice of the mix (256 channels)
// ---------------------------------------------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------------------------------------------

__device__ __forceinline__ float ikf_wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}

// block-wide sum of N values per thread; every thread gets the totals back in v. red: >= IKS_NW * N floats.
template <int N>
__device__ __forceinline__ void ikf_bsum(float (&v)[N], float * red) {
    const int lane = threadIdx.x & 31;
    const int w    = threadIdx.x >> 5;
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = ikf_wsum(v[i]);
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < N; ++i) red[w * N + i] = v[i];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < N; ++i) {
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < IKS_NW; ++k) s += red[k * N + i];
        v[i] = s;
    }
    __syncthreads();
}

// one reduce-scatter step over a wave: lanes with bit M set keep the upper half of v[0..2H), the others the lower.
template <int M, int H>
__device__ __forceinline__ void ikf_rs_step(float (&v)[IKS_NV], int lane) {
    const bool up = (lane & M) != 0;
#pragma unroll
    for (int i = 0; i < H; ++i) {
        const float keep = up ? v[H + i] : v[i];
        const float send = up ? v[i] : v[H + i];
        v[i] = keep + __shfl_xor(send, M, 32);
    }
}

// Block-wide sum of IKS_NV = 64 values per thread (zero-padded by the caller). Reduce-scatter inside each wave
// (62 shuffles instead of 5 per value), one LDS round across the 8 waves. rw: IKS_NW*IKS_NV floats, tot: IKS_NV floats.
// On return tot[0..64) holds the block totals, visible to all threads.
__device__ __forceinline__ void ikf_reduce64(float (&v)[IKS_NV], float * rw, float * tot) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    ikf_rs_step<16, 32>(v, lane);
    ikf_rs_step<8, 16>(v, lane);
    ikf_rs_step<4, 8>(v, lane);
    ikf_rs_step<2, 4>(v, lane);
    ikf_rs_step<1, 2>(v, lane);
    // lane holds the wave totals of values 2*lane and 2*lane+1
    rw[w * IKS_NV + 2 * lane]     = v[0];
    rw[w * IKS_NV + 2 * lane + 1] = v[1];
    __syncthreads();
    if (threadIdx.x < IKS_NV) {
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < IKS_NW; ++k) s += rw[k * IKS_NV + threadIdx.x];
        tot[threadIdx.x] = s;
    }
    __syncthreads();
}

__device__ __forceinline__ uint16_t ikf_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);   // round to nearest even
    return (uint16_t) (u >> 16);
}

__device__ __forceinline__ float ikf_sumsq4(const float4 & x) { return x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w; }
__device__ __forceinline__ float ikf_dot4(const float4 & a, const float4 & b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}
// ---------------------------------------------------------------------------------------------------------------
// 1. mix (graph::mix) -- attention residual over the depth
//    states s_i [T][D] (RMS-normed with eps 1e-6), score_ij = dot(rmsnorm(s_i), q_j) / sqrt(D), softmax over i,
//    mixed_j = sum_i p_ij * rmsnorm(s_i).
//
//    Mix body (one token, one block). Thread tid owns float4 slots d4 = tid + 256*kk (kk < IKS_K4). The states of the
//    token are loaded ONCE into registers (sx). Pass 1: per state sum of squares and dots with the queries, per message
//    row sum of squares (pair only) -- one block reduction. Softmax per query from the totals (all threads, registers).
//    Pass 2: mixed_j from the registers, sum of squares of mixed_j -- second block reduction. Output: the slice
//    [d4_lo, d4_hi) of the raw mixed rows, the normed rows (rmsnorm * nw) and the pair rows
//    [rmsnorm(mixed_j) | rmsnorm(msg_j)] (control() pair, eps 1e-6).
// ---------------------------------------------------------------------------------------------------------------

struct ikf_mix_in {
    const float * s[IKS_MAXS];     // state rows [D] (token base for the generic kernels)
    const float * q[IKS_MAXQ];     // query rows [D] (not offset per token)
    const float * msg[IKS_MAXQ];   // pair: message rows [D] per query (null: no pair)
    float *       mo[IKS_MAXQ];    // raw mixed out [D] (null: skip)
    float *       no[IKS_MAXQ];    // rmsnorm(mixed) * nw out [D] (null: skip)
    float *       pair[IKS_MAXQ];  // pair out [2D] = [rmsnorm(mixed_j) | rmsnorm(msg_j)] (null: skip)
    const float * nw[IKS_MAXQ];    // norm weight [D] for no (null: unweighted)
    int ns, nq, D, d4_lo, d4_hi;   // output slice of float4 indices [d4_lo, d4_hi)
    float eps;                     // eps of the normed output
};

// token t of a [T][...] layout: states, messages, outputs advance by D, pair rows by 2D
__device__ __forceinline__ ikf_mix_in ikf_mix_tok(const ikf_mix_in & b, int t) {
    ikf_mix_in m = b;
    const size_t td = (size_t) t * b.D;
#pragma unroll
    for (int i = 0; i < IKS_MAXS; ++i) {
        if (i < b.ns) m.s[i] = b.s[i] + td;
    }
#pragma unroll
    for (int j = 0; j < IKS_MAXQ; ++j) {
        if (b.msg[j])  m.msg[j]  = b.msg[j] + td;
        if (b.mo[j])   m.mo[j]   = b.mo[j] + td;
        if (b.no[j])   m.no[j]   = b.no[j] + td;
        if (b.pair[j]) m.pair[j] = b.pair[j] + 2 * td;
    }
    return m;
}

// The mix core (shared by the mix and loop-message bodies). rw/tot: block LDS (IKS_NW*IKS_NV and IKS_NV floats). All threads must call it.
__device__ __forceinline__ void ikf_mix_core(const ikf_mix_in & p, float * rw, float * tot) {
    const int tid = threadIdx.x, D = p.D, D4 = D >> 2, ns = p.ns, nq = p.nq;

    // states into registers (one global read per state row)
    float4 sx[IKS_K4][IKS_MAXS];
#pragma unroll
    for (int kk = 0; kk < IKS_K4; ++kk) {
        const int d4 = tid + IKS_NT * kk;
#pragma unroll
        for (int i = 0; i < IKS_MAXS; ++i) {
            sx[kk][i] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (i < ns && d4 < D4) sx[kk][i] = reinterpret_cast<const float4 *>(p.s[i])[d4];
        }
    }

    // pass 1: v[i*5] = sum s_i^2, v[i*5+1+j] = dot(s_i, q_j), v[40+j] = sum msg_j^2 (pair)
    float v[IKS_NV];
#pragma unroll
    for (int i = 0; i < IKS_NV; ++i) v[i] = 0.0f;
#pragma unroll
    for (int kk = 0; kk < IKS_K4; ++kk) {
        const int d4 = tid + IKS_NT * kk;
        if (d4 < D4) {
            float4 qv[IKS_MAXQ];
#pragma unroll
            for (int j = 0; j < IKS_MAXQ; ++j) {
                qv[j] = make_float4(0.f, 0.f, 0.f, 0.f);
                if (j < nq) qv[j] = reinterpret_cast<const float4 *>(p.q[j])[d4];
            }
#pragma unroll
            for (int i = 0; i < IKS_MAXS; ++i) {
                if (i < ns) {
                    v[i * 5] += ikf_sumsq4(sx[kk][i]);
#pragma unroll
                    for (int j = 0; j < IKS_MAXQ; ++j) v[i * 5 + 1 + j] += ikf_dot4(sx[kk][i], qv[j]);
                }
            }
#pragma unroll
            for (int j = 0; j < IKS_MAXQ; ++j) {
                if (j < nq && p.msg[j]) v[IKS_MAXS * 5 + j] += ikf_sumsq4(reinterpret_cast<const float4 *>(p.msg[j])[d4]);
            }
        }
    }
    ikf_reduce64(v, rw, tot);

    // softmax weights (all threads, from the block totals)
    float rms[IKS_MAXS], sw[IKS_MAXS][IKS_MAXQ], mss[IKS_MAXQ];
    const float inv_sqrt_d = rsqrtf((float) D);
#pragma unroll
    for (int i = 0; i < IKS_MAXS; ++i) rms[i] = i < ns ? rsqrtf(tot[i * 5] / (float) D + IKS_MIX_EPS) : 0.0f;
#pragma unroll
    for (int j = 0; j < IKS_MAXQ; ++j) {
        mss[j] = tot[IKS_MAXS * 5 + j];
        float mx = -INFINITY;
#pragma unroll
        for (int i = 0; i < IKS_MAXS; ++i) {
            sw[i][j] = i < ns ? tot[i * 5 + 1 + j] * rms[i] * inv_sqrt_d : 0.0f;
            if (i < ns) mx = fmaxf(mx, sw[i][j]);
        }
        float den = 0.0f;
#pragma unroll
        for (int i = 0; i < IKS_MAXS; ++i) {
            if (i < ns) { sw[i][j] = expf(sw[i][j] - mx); den += sw[i][j]; }
        }
#pragma unroll
        for (int i = 0; i < IKS_MAXS; ++i) {
            if (i < ns) sw[i][j] /= den;
        }
    }

    // pass 2a: sum of squares of mixed_j (mixed_j = sum_i sw_ij * rms_i * s_i, from registers)
#pragma unroll
    for (int i = 0; i < IKS_NV; ++i) v[i] = 0.0f;
#pragma unroll
    for (int kk = 0; kk < IKS_K4; ++kk) {
        const int d4 = tid + IKS_NT * kk;
        if (d4 < D4) {
#pragma unroll
            for (int j = 0; j < IKS_MAXQ; ++j) {
                if (j < nq) {
                    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                    for (int i = 0; i < IKS_MAXS; ++i) {
                        if (i < ns) {
                            const float w = sw[i][j] * rms[i];
                            a.x += w * sx[kk][i].x; a.y += w * sx[kk][i].y;
                            a.z += w * sx[kk][i].z; a.w += w * sx[kk][i].w;
                        }
                    }
                    v[j] += ikf_sumsq4(a);
                }
            }
        }
    }
    ikf_reduce64(v, rw, tot);
    float ssq[IKS_MAXQ];
#pragma unroll
    for (int j = 0; j < IKS_MAXQ; ++j) ssq[j] = tot[j];

    // pass 2b: outputs of the slice [d4_lo, d4_hi) (recomputed from the registers)
#pragma unroll
    for (int kk = 0; kk < IKS_K4; ++kk) {
        const int d4 = tid + IKS_NT * kk;
        if (d4 < D4 && d4 >= p.d4_lo && d4 < p.d4_hi) {
            for (int j = 0; j < IKS_MAXQ; ++j) {
                if (j >= nq) continue;
                float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                for (int i = 0; i < IKS_MAXS; ++i) {
                    if (i < ns) {
                        const float w = sw[i][j] * rms[i];
                        a.x += w * sx[kk][i].x; a.y += w * sx[kk][i].y;
                        a.z += w * sx[kk][i].z; a.w += w * sx[kk][i].w;
                    }
                }
                if (p.mo[j]) reinterpret_cast<float4 *>(p.mo[j])[d4] = a;
                if (p.no[j]) {
                    const float r = rsqrtf(ssq[j] / (float) D + p.eps);
                    float4 y = make_float4(a.x * r, a.y * r, a.z * r, a.w * r);
                    if (p.nw[j]) {
                        const float4 g = reinterpret_cast<const float4 *>(p.nw[j])[d4];
                        y.x *= g.x; y.y *= g.y; y.z *= g.z; y.w *= g.w;
                    }
                    ikf_pair_st4(p.no[j], d4, y);   // G101: tagged = bf16
                }
                if (p.pair[j]) {
                    const float r = rsqrtf(ssq[j] / (float) D + IKS_CTRL_EPS);
                    ikf_pair_st4(p.pair[j], d4, make_float4(a.x * r, a.y * r, a.z * r, a.w * r));
                    if (p.msg[j]) {
                        const float rm = rsqrtf(mss[j] / (float) D + IKS_CTRL_EPS);
                        const float4 m = reinterpret_cast<const float4 *>(p.msg[j])[d4];
                        ikf_pair_st4(p.pair[j], D / 4 + d4, make_float4(m.x * rm, m.y * rm, m.z * rm, m.w * rm));
                    }
                }
            }
        }
    }
}
// generic mix: grid (ceil(D/4/64), T). Block cb writes the float4 slice [64cb, 64cb+64) of token t's rows.
// body of ikf_mix_k (ik-small.cu wrapper): vb.x = float4 slice cb, vb.y = token t.
struct ikf_mix_lds {
    float rw[IKS_NW * IKS_NV];
    float tot[IKS_NV];
};
__device__ __forceinline__ void ikf_mix_body(const ikf_mix_in & base, const rfp_vb & vb, ikf_mix_lds & s) {
    ikf_mix_in m = ikf_mix_tok(base, vb.y);
    m.d4_lo = vb.x * IKS_SL4;
    m.d4_hi = m.d4_lo + IKS_SL4;
    ikf_mix_core(m, s.rw, s.tot);
}

// ---------------------------------------------------------------------------------------------------------------
// 2. loop messages (inkling2-loop.cpp: message(ctrl) = mix(bank, bank_out, msg_query[core]) row ctrl)
// ---------------------------------------------------------------------------------------------------------------

struct ikf_msg_p {
    const float * s[IKS_MAXS];       // bank states [T][D], mix order, bank_out last
    const float * q[IKS_MAXCORE];    // per core layer: [4][D]
    float *       out;               // [n_core][4][T][D]
    int ns, T, D;
};
// grid (n_core, T): block (c, t) writes all D of the 4 message rows of core layer c, token t.
// body of ikf_loop_msg_k (ik-small.cu wrapper): vb.x = core layer c, vb.y = token t.
struct ikf_loop_msg_lds {
    float rw[IKS_NW * IKS_NV];
    float tot[IKS_NV];
};
__device__ __forceinline__ void ikf_loop_msg_body(const ikf_msg_p & p, const rfp_vb & vb, ikf_loop_msg_lds & s) {
    float * rw = s.rw;
    float * tot = s.tot;
    const int c = vb.x, t = vb.y, D = p.D;

    ikf_mix_in m;
#pragma unroll
    for (int i = 0; i < IKS_MAXS; ++i) m.s[i] = i < p.ns ? p.s[i] + (size_t) t * D : nullptr;
#pragma unroll
    for (int j = 0; j < IKS_MAXQ; ++j) {
        m.q[j]    = p.q[c] + (size_t) j * D;
        m.mo[j]   = p.out + ((size_t) (c * IKS_MAXQ + j) * p.T + t) * D;
        m.no[j]   = nullptr;
        m.pair[j] = nullptr;
        m.msg[j]  = nullptr;
        m.nw[j]   = nullptr;
    }
    m.ns = p.ns; m.nq = IKS_MAXQ; m.D = D; m.d4_lo = 0; m.d4_hi = D >> 2; m.eps = 0.0f;
    ikf_mix_core(m, rw, tot);
}

// ---------------------------------------------------------------------------------------------------------------
// 3. control (inkling2.cpp control): pair, and the blend after the rank-64 down/gain/forget GEMVs
// ---------------------------------------------------------------------------------------------------------------

// pair[t] = concat(rmsnorm(cur[t]), rmsnorm(msg[t])), eps 1e-6 (both ggml_rms_norm in control()).
// grid (ceil(D/256), T): each block recomputes both norms, writes its 256 channels of both halves.
// body of ikf_ctrl_pair_k (ik-small.cu wrapper): vb.x = channel slice, vb.y = token t.
struct ikf_ctrl_pair_args { const float * cur; const float * msg; float * pair; int D; };
struct ikf_ctrl_pair_lds { float red[IKS_NW * 2]; };
__device__ __forceinline__ void ikf_ctrl_pair_body(const ikf_ctrl_pair_args & a, const rfp_vb & vb, ikf_ctrl_pair_lds & s) {
    const float * cur = a.cur;
    const float * msg = a.msg;
    float * pair = a.pair;
    const int D = a.D;
    float * red = s.red;
    const int t = vb.y, D4 = D >> 2;
    const float4 * c4 = reinterpret_cast<const float4 *>(cur + (size_t) t * D);
    const float4 * m4 = reinterpret_cast<const float4 *>(msg + (size_t) t * D);

    float v[2] = {0.0f, 0.0f};
    for (int d4 = threadIdx.x; d4 < D4; d4 += IKS_NT) {
        v[0] += ikf_sumsq4(c4[d4]);
        v[1] += ikf_sumsq4(m4[d4]);
    }
    ikf_bsum<2>(v, red);
    const float rc = rsqrtf(v[0] / (float) D + IKS_CTRL_EPS);
    const float rm = rsqrtf(v[1] / (float) D + IKS_CTRL_EPS);

    const int c = vb.x * IKS_CH + threadIdx.x;
    if (c < D) {
        ikf_pair_st(pair + (size_t) t * 2 * D, c, cur[(size_t) t * D + c] * rc);
        ikf_pair_st(pair + (size_t) t * 2 * D, D + c, msg[(size_t) t * D + c] * rm);
    }
}

// out = cur - tanh(forget)*cur + tanh(gain)*msg   (gain/forget are the PRE-activation GEMV outputs; tanh is here)
// normed = rmsnorm(out, eps) * norm_w   (only if normed != null; norm_w null -> unweighted)
// grid (ceil(D/256), T): the norm sum is recomputed per block; each thread writes one channel of out/normed.
// body of ikf_ctrl_blend_k (ik-small.cu wrapper): vb.x = channel slice, vb.y = token t.
struct ikf_ctrl_blend_args { const float * cur; const float * msg; const float * gain; const float * forget; float * out;
                             const float * norm_w; float * normed; float eps; int D; };
struct ikf_ctrl_blend_lds { float red[IKS_NW]; };
__device__ __forceinline__ void ikf_ctrl_blend_body(const ikf_ctrl_blend_args & a, const rfp_vb & vb, ikf_ctrl_blend_lds & s) {
    const float * cur = a.cur;
    const float * msg = a.msg;
    const float * gain = a.gain;
    const float * forget = a.forget;
    float * out = a.out;
    const float * norm_w = a.norm_w;
    float * normed = a.normed;
    const float eps = a.eps;
    const int D = a.D;
    float * red = s.red;
    const int t = vb.y, D4 = D >> 2;
    const size_t base = (size_t) t * D;

    float r = 1.0f;
    if (normed) {
        const float4 * c4 = reinterpret_cast<const float4 *>(cur + base);
        const float4 * m4 = reinterpret_cast<const float4 *>(msg + base);
        const float4 * g4 = reinterpret_cast<const float4 *>(gain + base);
        const float4 * f4 = reinterpret_cast<const float4 *>(forget + base);
        float v[1] = {0.0f};
        for (int d4 = threadIdx.x; d4 < D4; d4 += IKS_NT) {
            const float4 c = c4[d4], m = m4[d4], g = g4[d4], f = f4[d4];
            float4 o;
            o.x = c.x - tanhf(f.x) * c.x + tanhf(g.x) * m.x;
            o.y = c.y - tanhf(f.y) * c.y + tanhf(g.y) * m.y;
            o.z = c.z - tanhf(f.z) * c.z + tanhf(g.z) * m.z;
            o.w = c.w - tanhf(f.w) * c.w + tanhf(g.w) * m.w;
            v[0] += ikf_sumsq4(o);
        }
        ikf_bsum<1>(v, red);
        r = rsqrtf(v[0] / (float) D + eps);
    }

    const int c = vb.x * IKS_CH + threadIdx.x;
    if (c < D) {
        const float cu = cur[base + c], mg = msg[base + c], g = gain[base + c], f = forget[base + c];
        const float o = cu - tanhf(f) * cu + tanhf(g) * mg;
        if (out) out[base + c] = o;
        if (normed) {
            const float y = o * r;
            normed[base + c] = norm_w ? y * norm_w[c] : y;
        }
    }
}

// Stacked blend for the three full-layer controllers: rows r in [0, 3T) (controller j = r / T), each with its own
// input norm weight nw_j. Always writes normed; out optional. grid (ceil(D/256), 3T).
// body of ikf_ctrl_blend3_k (ik-small.cu wrapper): vb.x = channel slice, vb.y = stacked row r (controller r / T).
struct ikf_ctrl_blend3_args { const float * cur; const float * msg; const float * gain; const float * forget; float * out;
                              const float * nw0; const float * nw1; const float * nw2; float * normed; float eps; int T; int D; };
struct ikf_ctrl_blend3_lds { float red[IKS_NW]; };
__device__ __forceinline__ void ikf_ctrl_blend3_body(const ikf_ctrl_blend3_args & a, const rfp_vb & vb, ikf_ctrl_blend3_lds & s) {
    const float * cur = a.cur;
    const float * msg = a.msg;
    const float * gain = a.gain;
    const float * forget = a.forget;
    float * out = a.out;
    const float * nw0 = a.nw0;
    const float * nw1 = a.nw1;
    const float * nw2 = a.nw2;
    float * normed = a.normed;
    const float eps = a.eps;
    const int T = a.T;
    const int D = a.D;
    float * red = s.red;
    const int r = vb.y, D4 = D >> 2;
    const size_t base = (size_t) r * D;
    const int j = r / T;
    const float * norm_w = j == 0 ? nw0 : (j == 1 ? nw1 : nw2);

    const float4 * c4 = reinterpret_cast<const float4 *>(cur + base);
    const float4 * m4 = reinterpret_cast<const float4 *>(msg + base);
    const float4 * g4 = reinterpret_cast<const float4 *>(gain + base);
    const float4 * f4 = reinterpret_cast<const float4 *>(forget + base);
    float v[1] = {0.0f};
    for (int d4 = threadIdx.x; d4 < D4; d4 += IKS_NT) {
        const float4 c = c4[d4], m = m4[d4], g = g4[d4], f = f4[d4];
        float4 o;
        o.x = c.x - tanhf(f.x) * c.x + tanhf(g.x) * m.x;
        o.y = c.y - tanhf(f.y) * c.y + tanhf(g.y) * m.y;
        o.z = c.z - tanhf(f.z) * c.z + tanhf(g.z) * m.z;
        o.w = c.w - tanhf(f.w) * c.w + tanhf(g.w) * m.w;
        v[0] += ikf_sumsq4(o);
    }
    ikf_bsum<1>(v, red);
    const float rn = rsqrtf(v[0] / (float) D + eps);

    const int c = vb.x * IKS_CH + threadIdx.x;
    if (c < D) {
        const float cu = cur[base + c], mg = msg[base + c], g = gain[base + c], f = forget[base + c];
        const float o = cu - tanhf(f) * cu + tanhf(g) * mg;
        if (out) out[base + c] = o;
        normed[base + c] = o * rn * norm_w[c];
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 3b. blend for T > IKS_PF_MIN_T (prefill, W14). One block per row (token, or stacked row r of [3T] with
//     norm_w[r / rows_per_j]). The row is read once: each thread keeps its float4 slots of out in registers while the
//     sum of squares is reduced, then writes out and normed from them. (The per-slice kernels above recompute the row
//     sum in every slice block.) Same math as ikf_ctrl_blend_k / ikf_ctrl_blend3_k (float reordering only).
//     D % 4 == 0, D <= 4 * 4 * IKS_NT.
// ---------------------------------------------------------------------------------------------------------------
// body of ikf_ctrl_blend_pf_k<KQ> (ik-small.cu wrapper): vb.x = row r (one block per row).
struct ikf_ctrl_blend_pf_args { const float * cur; const float * msg; const float * gain; const float * forget; float * out;
                                const float * nw0; const float * nw1; const float * nw2; float * normed; float eps; int D;
                                int rows_per_j; };
struct ikf_ctrl_blend_pf_lds { float red[IKS_NW]; };
// PRE: cur already holds the blended row (ikf_ctrl_gfo_k); msg / gain / forget unused, the same norm.
template <int KQ, bool PRE = false>
__device__ __forceinline__ void ikf_ctrl_blend_pf_body(const ikf_ctrl_blend_pf_args & a, const rfp_vb & vb, ikf_ctrl_blend_pf_lds & s) {
    const float * cur = a.cur;
    const float * msg = a.msg;
    const float * gain = a.gain;
    const float * forget = a.forget;
    float * out = a.out;
    const float * nw0 = a.nw0;
    const float * nw1 = a.nw1;
    const float * nw2 = a.nw2;
    float * normed = a.normed;
    const float eps = a.eps;
    const int D = a.D;
    const int rows_per_j = a.rows_per_j;
    float * red = s.red;
    const int r = vb.x, tid = threadIdx.x, D4 = D >> 2;
    const size_t base = (size_t) r * D;
    const int j = rows_per_j > 0 ? r / rows_per_j : 0;
    const float * norm_w = j == 0 ? nw0 : (j == 1 ? nw1 : nw2);
    const float4 * c4 = reinterpret_cast<const float4 *>(cur + base);
    const float4 * m4 = reinterpret_cast<const float4 *>(msg + base);
    const float4 * g4 = reinterpret_cast<const float4 *>(gain + base);
    const float4 * f4 = reinterpret_cast<const float4 *>(forget + base);

    float4 o[KQ];
    float v[1] = {0.0f};
#pragma unroll
    for (int u = 0; u < KQ; ++u) {
        const int d4 = tid + IKS_NT * u;
        o[u] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (PRE && d4 < D4) {
            o[u] = c4[d4];
            v[0] += ikf_sumsq4(o[u]);
        } else if (d4 < D4) {
            const float4 c = c4[d4], m = m4[d4], g = g4[d4], f = f4[d4];
            o[u].x = c.x - tanhf(f.x) * c.x + tanhf(g.x) * m.x;
            o[u].y = c.y - tanhf(f.y) * c.y + tanhf(g.y) * m.y;
            o[u].z = c.z - tanhf(f.z) * c.z + tanhf(g.z) * m.z;
            o[u].w = c.w - tanhf(f.w) * c.w + tanhf(g.w) * m.w;
            v[0] += ikf_sumsq4(o[u]);
        }
    }
    float rn = 1.0f;
    if (normed) {
        ikf_bsum<1>(v, red);
        rn = rsqrtf(v[0] / (float) D + eps);
    }
#pragma unroll
    for (int u = 0; u < KQ; ++u) {
        const int d4 = tid + IKS_NT * u;
        if (d4 < D4) {
            if (out) reinterpret_cast<float4 *>(out + base)[d4] = o[u];
            if (normed) {
                float4 y = make_float4(o[u].x * rn, o[u].y * rn, o[u].z * rn, o[u].w * rn);
                if (norm_w) {
                    const int c = 4 * d4;
                    y.x *= norm_w[c];
                    y.y *= norm_w[c + 1];
                    y.z *= norm_w[c + 2];
                    y.w *= norm_w[c + 3];
                }
                if (PRE) ikf_pair_st4(normed + base, d4, y);   // G99: a tagged normed pointer stores bf16 (ikf_pair_st4)
                else reinterpret_cast<float4 *>(normed + base)[d4] = y;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 4. attention prep (inkling2.cpp build_layer, between the input norms and build_attn)
//    grid (n_head + n_head_kv, T). Roles 0..n_head-1: q/r head. Roles n_head..: kv head (K and V of that head).
//    Every head is independent: its conv, clip and norm live in one block, so no cross-block data flow except the
//    per-kv-head history counter.
// ---------------------------------------------------------------------------------------------------------------

// decode prep: one counter per (kv head, segment start) -- index h * IKF_MS_T + seg0; the prefill kernel uses [h]
__device__ unsigned int ikf_prep_ctr[IKS_MAXH * IKF_MS_T];

// multi-sequence table of token t (inkling-fast.h IKF_MS_T); ms == null: one segment of T tokens, sequence 0
struct ikf_seg_of {
    int seq, g0, gn;
};
static __device__ __forceinline__ ikf_seg_of ikf_seg_at(const int32_t * ms, int t, int T) {
    ikf_seg_of r;
    if (ms) {
        r.seq = ms[t];
        r.g0  = ms[IKF_MS_T + t];
        r.gn  = ms[2 * IKF_MS_T + t];
    } else {
        r.seq = 0;
        r.g0  = 0;
        r.gn  = T;
    }
    return r;
}

// In-place normalized fast Walsh-Hadamard transform of x[0..n) (n power of two <= IKS_HDMAX) in shared memory.
// Every thread of the block must call it (it syncs). H/sqrt(n) is orthonormal and symmetric, so applying it to both
// q and k of a head leaves q.k unchanged; it spreads K's per-channel outliers so the 4-bit ml8_4 codebook fits better
// (MAD-227: K-only rotation, V untouched).
static __device__ void ikf_fwht_shared(float * x, int n) {
    __syncthreads();
    for (int len = 1; len < n; len <<= 1) {
        for (int i = threadIdx.x; i < n / 2; i += blockDim.x) {
            const int j = (i / len) * 2 * len + (i % len);
            const float u = x[j], v = x[j + len];
            x[j] = u + v;
            x[j + len] = u - v;
        }
        __syncthreads();
    }
    const float s = rsqrtf((float) n);
    for (int i = threadIdx.x; i < n; i += blockDim.x) x[i] *= s;
    __syncthreads();
}
// body of ikf_attn_prep_k (ik-small.cu wrapper): vb.x = role (q/r head or kv head), vb.y = token t.
// sn is the staged new conv history (2*hd*(L-1) floats <= 2*IKS_HDMAX*(IKS_MAXL-1), the host bound of the dynamic
// shared size). The wrapper ignores the dynamic shared memory and uses this struct.
// conv history staging of one kv head: 2*hd*(L-1) floats. Bounded for the decode shapes (hd <= 128, L <= 4: 3 KB);
// ikf_attn_prep rejects larger heads (the old dynamic-size launch let a 32 KB worst case cost 10 waves of occupancy)
#define IKS_PREP_SN (2 * 128 * 3)
struct ikf_attn_prep_lds {
    __align__(16) float sn[IKS_PREP_SN];
    float sk[IKS_HDMAX];
    float sv[IKS_HDMAX];
    float red[IKS_NW * 2];
    int   s_last;
    // fused ml8_4 quantize (ikf_attn_prep_fq_body, kv_sc 2, hd 128): one 128-value group = one kv head
    float qred[128];
    float qlut[16];
    uint8_t qidx[128];
    uint8_t qsg[128];
};
static __device__ __forceinline__ float ikf_e4m3_f32(uint8_t b);
// Quantize one kv head's 128 values (v[0..128) in LDS) into its scale group of the ml8_4 block blk (SC = 2 layout:
// fp16 scale at [2*gr], 64 index bytes at IDX + 64*gr, 16 sign bytes at SGN + 16*gr). Same arithmetic as
// ikf_kv_quant_body for one group (max tree, fp16 scale, reciprocal, nearest LUT entry with strict <, sign = x < 0).
// Every thread of the block must call it.
__device__ __forceinline__ void ikf_fq_group128(const float * v, ikf_attn_prep_lds & s, const uint8_t * lut_bytes,
                                                uint8_t * blk, int gr) {
    using L = ikf_ml8_layout<2>;
    const int tid = threadIdx.x;
    if (tid < 16) s.qlut[tid] = ikf_e4m3_f32(lut_bytes[tid]);
    if (tid < 128) s.qred[tid] = fabsf(v[tid]);
    __syncthreads();
    for (int st = 64; st > 0; st >>= 1) {
        if (tid < st) s.qred[tid] = fmaxf(s.qred[tid], s.qred[tid + st]);
        __syncthreads();
    }
    const __half sh = __float2half(s.qred[0]);
    const float scale_eff = __half2float(sh);
    const float inv = scale_eff > 0.0f ? 1.0f / scale_eff : 0.0f;
    if (tid < 128) {
        const float mag = fabsf(v[tid]) * inv;
        int best = 0;
        float berr = fabsf(mag - s.qlut[0]);
        for (int k = 1; k < 16; ++k) {
            const float e = fabsf(mag - s.qlut[k]);
            if (e < berr) { best = k; berr = e; }
        }
        s.qidx[tid] = (uint8_t) best;
        s.qsg[tid]  = v[tid] < 0.0f ? 1 : 0;
    }
    __syncthreads();
    if (tid == 0) {
        uint16_t hb;
        __builtin_memcpy(&hb, &sh, sizeof(uint16_t));
        blk[2 * gr]     = (uint8_t) (hb & 0xFF);
        blk[2 * gr + 1] = (uint8_t) (hb >> 8);
    }
    if (tid < 64) blk[L::IDX + 64 * gr + tid] = (uint8_t) (s.qidx[2 * tid] | (s.qidx[2 * tid + 1] << 4));
    if (tid < 16) {
        uint8_t b = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) b |= (uint8_t) (s.qsg[8 * tid + i] << i);
        blk[L::SGN + 16 * gr + tid] = b;
    }
    __syncthreads();
}

template <bool FQ>
__device__ __forceinline__ void ikf_attn_prep_impl(const ikf_attn_prep_args & a, const rfp_vb & vb, ikf_attn_prep_lds & s) {
    float * sn = s.sn;
    float * sk = s.sk;
    float * sv = s.sv;
    float * red = s.red;
    int & s_last = s.s_last;
    const int role = vb.x, t = vb.y, tid = threadIdx.x;
    const int hd = a.hd, H = a.n_head_kv, C = H * hd, L = a.L, Lm1 = L - 1, NH = a.n_head, NR = a.n_rel;
    const bool full = !a.is_swa;
    const int p = a.pos[t];
    const ikf_seg_of sg = ikf_seg_at(a.ms, t, vb.gy);
    float * const cst = a.conv_state + (size_t) sg.seq * a.conv_seq;   // this sequence's conv history
    const float tau = full ? 1.0f + a.log_scale_alpha *
                                  logf(fmaxf(1.0f, (float) (p + 1) * (1.0f / (float) a.log_scale_floor))) : 1.0f;

    if (role < NH) {
        // (d) Q: scale by q_clip, per-head L2 clip (qk_clip), times tau. (e) R: same with rel_clip and n_rel lanes.
        const int h = role;
        const float * qw = a.q_clip_w + h * hd;
        const float * qin = a.q + (size_t) t * NH * hd + h * hd;
        float x = 0.0f;
        if (tid < hd) x = qin[tid] * qw[tid];
        float vq[1] = {x * x};
        ikf_bsum<1>(vq, red);
        const float fq = fminf(1.0f, fmaxf(0.0f, a.qk_clip / (sqrtf(vq[0]) + 1e-6f))) * tau;
        if (a.kv_rot) {
            if (tid < hd) sk[tid] = x * fq;
            ikf_fwht_shared(sk, hd);
            if (tid < hd) a.q_out[(size_t) t * NH * hd + h * hd + tid] = sk[tid];
        } else if (tid < hd) {
            a.q_out[(size_t) t * NH * hd + h * hd + tid] = x * fq;
        }

        const float * rw = a.rel_clip_w + h * NR;
        const float * rin = a.r + (size_t) t * NH * NR + h * NR;
        float y = 0.0f;
        if (tid < NR) y = rin[tid] * rw[tid];
        float vr[1] = {y * y};
        ikf_bsum<1>(vr, red);
        const float fr = fminf(1.0f, fmaxf(0.0f, a.rel_clip / (sqrtf(vr[0]) + 1e-6f))) * tau;
        if (tid < NR) a.r_out[(size_t) t * NH * NR + h * NR + tid] = y * fr;
        return;
    }

    const int h = role - NH;
    const float cscale = rsqrtf((float) ((full ? 2 : 1) * L + 1));
    const float * dyk = full ? a.kdyn + (size_t) t * H * L + h * L : nullptr;
    const float * dyv = full ? a.vdyn + (size_t) t * H * L + h * L : nullptr;

    // (a) K and V short convs for the hd channels of this head. Reads the OLD history only (written at the end).
    for (int c = tid; c < 2 * hd; c += IKS_NT) {
        const bool isv = c >= hd;
        const int  j   = isv ? c - hd : c;
        const int  cc  = h * hd + j;                     // channel in the K (or V) projection
        const float * xr = isv ? a.v : a.k;
        const float * wt = (isv ? a.v_conv_w : a.k_conv_w) + (size_t) cc * L;
        const float * dy = isv ? dyv : dyk;
        const float * hist = cst + (size_t) ((isv ? C : 0) + cc) * Lm1;

        float acc  = xr[(size_t) t * C + cc];   // the conv input itself (cur in convolve())
        float dacc = 0.0f;
        for (int l = 0; l < L; ++l) {
            const int   ti = t - l;                 // earlier rows of the same segment, else the history
            const float v  = ti >= sg.g0 ? xr[(size_t) ti * C + cc] : hist[ti - sg.g0 + Lm1];
            acc += wt[L - 1 - l] * v;
            if (dy) dacc += dy[l] * v;
        }
        (isv ? sv : sk)[j] = (acc + dacc) * cscale;
        if (a.cs) {   // IKF_CSFOLD: conv steps of token t (= ikf_cs_one, j = t - g0 + 1), old history as above
            float * dst = a.cs + (size_t) sg.seq * a.cs_seq + (size_t) (t - sg.g0) * a.cs_step + (size_t) ((isv ? C : 0) + cc) * Lm1;
            for (int k = 0; k < Lm1; ++k) {
                const int m = t - sg.g0 + 1 + k;
                dst[k] = m < Lm1 ? hist[m] : xr[(size_t) (sg.g0 + m - Lm1) * C + cc];
            }
        }
    }
    __syncthreads();

    // (b) K: per-head L2 clip with threshold qk_clip (no scale). V: per-head RMS norm, no gain (eps_rms).
    float vk[2] = {0.0f, 0.0f};
    if (tid < hd) {
        const float x = sk[tid], y = sv[tid];
        vk[0] = x * x;
        vk[1] = y * y;
    }
    ikf_bsum<2>(vk, red);
    const float fk = fminf(1.0f, fmaxf(0.0f, a.qk_clip / (sqrtf(vk[0]) + 1e-6f)));
    const float rv = rsqrtf(vk[1] / (float) hd + a.eps_rms);
    if (tid < hd) {
        sk[tid] *= fk;
        sv[tid] *= rv;
    }
    __syncthreads();
    if (a.kv_rot) ikf_fwht_shared(sk, hd);   // uniform branch (kernel arg)

    // (f) K, V into the cache at the device position (ring slot for SWA)
    const size_t slot = (size_t) sg.seq * a.cap + (a.is_swa ? (size_t) (p % a.cap) : (size_t) p);
    if (tid < hd) {
        if (a.kv_fmt == IKF_KV_ML8_4) {
            // f32 rows for the quantize kernel (ikf_kv_quant_k): K at [t][h*hd], V at [t][C + h*hd]
            if (!FQ) {
                a.kv_tmp[(size_t) t * 2 * C + h * hd + tid]     = sk[tid];
                a.kv_tmp[(size_t) t * 2 * C + C + h * hd + tid] = sv[tid];
            }
        } else {
            ((uint16_t *) a.k_cache)[slot * C + h * hd + tid] = ikf_f2bf(sk[tid]);
            ((uint16_t *) a.v_cache)[slot * C + h * hd + tid] = ikf_f2bf(sv[tid]);
        }
    }
    if (FQ && a.kv_fmt == IKF_KV_ML8_4) {
        // fused quantize (kv_sc 2, hd 128): this head is one 128-value group of block h / 2 of the K and V rows
        // (ikf_kv_quant_k layout: block bl = head / 2, group = head % 2; slot as in ikf_kv_quant_body)
        // KV spill: full-layer rows p >= c1 go to the hi buffers (stride cap_hi); c1 = 0: as before
        const bool hi = full && a.c1 > 0 && p >= a.c1;
        const size_t blkb = (size_t) ikf_ml8_layout<2>::BLK;
        const size_t nbl  = (size_t) C / 256;
        const size_t hslot = hi ? (size_t) sg.seq * a.cap_hi + (size_t) p : slot;
        const size_t off  = (hslot * nbl + (size_t) (h >> 1)) * blkb;
        ikf_fq_group128(sk, s, a.k_lut, (uint8_t *) (hi ? a.k_hi_cache : a.k_cache) + off, h & 1);
        ikf_fq_group128(sv, s, a.v_lut, (uint8_t *) (hi ? a.v_hi_cache : a.v_cache) + off, h & 1);
    }

    // (g) conv history for the next chunk, this head's channels only. All blocks of the head must have read the old
    //     history: the last block of the head (counter) does the write.
    __syncthreads();
    // the counter is per (head, segment): the segment's last block writes that sequence's history
    unsigned int * ctr = &ikf_prep_ctr[h * IKF_MS_T + sg.g0];
    if (tid == 0) {
        __threadfence();
        const unsigned int prev = atomicAdd(ctr, 1u);
        s_last = (prev + 1u == (unsigned int) sg.gn) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    const int T = sg.gn;   // tokens of this segment, rows g0 .. g0 + gn - 1
    const int nst = 2 * hd * Lm1;
    for (int idx = tid; idx < nst; idx += IKS_NT) {
        const int  ci  = idx / Lm1, k = idx % Lm1;   // ci < hd: K channel, else V channel
        const bool isv = ci >= hd;
        const int  cc  = h * hd + (isv ? ci - hd : ci);
        const int  sch = (isv ? C : 0) + cc;         // conv_state channel
        const int  jj  = T + k;
        sn[idx] = jj < Lm1 ? cst[(size_t) sch * Lm1 + jj]
                           : (isv ? a.v : a.k)[(size_t) (sg.g0 + jj - Lm1) * C + cc];
    }
    __syncthreads();
    for (int idx = tid; idx < nst; idx += IKS_NT) {
        const int  ci  = idx / Lm1, k = idx % Lm1;
        const bool isv = ci >= hd;
        const int  cc  = h * hd + (isv ? ci - hd : ci);
        cst[(size_t) ((isv ? C : 0) + cc) * Lm1 + k] = sn[idx];
    }
    if (tid == 0) *ctr = 0u;
}

// non-fused (kv_tmp rows for ikf_kv_quant_*) and fused (ml8_4 quantize in place, kv_sc 2, hd 128) bodies
__device__ __forceinline__ void ikf_attn_prep_body(const ikf_attn_prep_args & a, const rfp_vb & vb, ikf_attn_prep_lds & s) {
    ikf_attn_prep_impl<false>(a, vb, s);
}
__device__ __forceinline__ void ikf_attn_prep_fq_body(const ikf_attn_prep_args & a, const rfp_vb & vb, ikf_attn_prep_lds & s) {
    ikf_attn_prep_impl<true>(a, vb, s);
}

// ---------------------------------------------------------------------------------------------------------------
// 4b. attention prep for T > IKS_PF_MIN_T (prefill, W14; kv_rot == 0 only). One WARP per (token, role): roles
//     0..NH-1 are q/r heads, NH.. are kv heads. Lane owns channels lane + 32*i (i < hd/32). No block barriers and no
//     LDS: the per-head norms are wave reductions. The conv history of kv head h is written by the last of its T warps
//     (counter ikf_prep_ctr[h]) from the inputs only: T > 16 > L - 1, so the new history is the tail of the input rows.
//     Same math as ikf_attn_prep_k (float reordering only).
// ---------------------------------------------------------------------------------------------------------------
#define IKS_PF_PREP_HPL 8   // hd / 32 channels per lane (hd <= 256)
// body of ikf_attn_prep_pf_k (ik-small.cu wrapper): vb.x = block of IKS_NW items (one warp per (token, role)). No LDS.
struct ikf_attn_prep_pf_args { ikf_attn_prep_args a; int T; };
struct ikf_attn_prep_pf_lds { };
__device__ __forceinline__ void ikf_attn_prep_pf_body(const ikf_attn_prep_pf_args & pa, const rfp_vb & vb, ikf_attn_prep_pf_lds & s) {
    const ikf_attn_prep_args & a = pa.a;
    const int T = pa.T;
    const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5;
    const int NH = a.n_head, H = a.n_head_kv, NR = a.n_rel, hd = a.hd, L = a.L, Lm1 = L - 1, C = H * hd;
    const int NI = NH + H;
    const int item = vb.x * IKS_NW + wv;
    if (item >= T * NI) return;
    const int t = item / NI, role = item - t * NI;
    const bool full = !a.is_swa;
    const int HPL = hd >> 5;
    const int p = a.pos[t];

    if (role < NH) {
        const int h = role;
        const float tau = full ? 1.0f + a.log_scale_alpha *
                                      logf(fmaxf(1.0f, (float) (p + 1) * (1.0f / (float) a.log_scale_floor))) : 1.0f;
        const float * qw = a.q_clip_w + h * hd;
        const float * qin = a.q + (size_t) t * NH * hd + h * hd;
        float xv[IKS_PF_PREP_HPL];
        float ssq = 0.0f;
#pragma unroll
        for (int i = 0; i < IKS_PF_PREP_HPL; ++i) {
            xv[i] = 0.0f;
            if (i < HPL) {
                const int jj = lane + 32 * i;
                xv[i] = qin[jj] * qw[jj];
                ssq += xv[i] * xv[i];
            }
        }
        ssq = ikf_wsum(ssq);
        const float fq = fminf(1.0f, fmaxf(0.0f, a.qk_clip / (sqrtf(ssq) + 1e-6f))) * tau;
        float * qo = a.q_out + (size_t) t * NH * hd + h * hd;
#pragma unroll
        for (int i = 0; i < IKS_PF_PREP_HPL; ++i) {
            if (i < HPL) qo[lane + 32 * i] = xv[i] * fq;
        }
        // (e) R: same clip with rel_clip over n_rel lanes
        const float * rw = a.rel_clip_w + h * NR;
        const float * rin = a.r + (size_t) t * NH * NR + h * NR;
        const float y = lane < NR ? rin[lane] * rw[lane] : 0.0f;
        const float sr = ikf_wsum(y * y);
        const float fr = fminf(1.0f, fmaxf(0.0f, a.rel_clip / (sqrtf(sr) + 1e-6f))) * tau;
        if (lane < NR) a.r_out[(size_t) t * NH * NR + h * NR + lane] = y * fr;
        return;
    }

    const int h = role - NH;
    const float cscale = rsqrtf((float) ((full ? 2 : 1) * L + 1));
    const float * dyk = full ? a.kdyn + (size_t) t * H * L + h * L : nullptr;
    const float * dyv = full ? a.vdyn + (size_t) t * H * L + h * L : nullptr;

    // (a) K and V short convs of this lane's channels (reads the OLD history only)
    float sK[IKS_PF_PREP_HPL], sV[IKS_PF_PREP_HPL];
    float ssk = 0.0f, ssv = 0.0f;
#pragma unroll
    for (int i = 0; i < IKS_PF_PREP_HPL; ++i) {
        sK[i] = 0.0f;
        sV[i] = 0.0f;
        if (i < HPL) {
            const int cc = h * hd + lane + 32 * i;
            const float * wk = a.k_conv_w + (size_t) cc * L;
            const float * wv_ = a.v_conv_w + (size_t) cc * L;
            const float * hk = a.conv_state + (size_t) cc * Lm1;
            const float * hv = a.conv_state + (size_t) (C + cc) * Lm1;
            float ak = a.k[(size_t) t * C + cc], av = a.v[(size_t) t * C + cc];
            float dk = 0.0f, dv = 0.0f;
            for (int l = 0; l < L; ++l) {
                const int ti = t - l;
                const float vk = ti >= 0 ? a.k[(size_t) ti * C + cc] : hk[ti + Lm1];
                const float vv = ti >= 0 ? a.v[(size_t) ti * C + cc] : hv[ti + Lm1];
                ak += wk[L - 1 - l] * vk;
                av += wv_[L - 1 - l] * vv;
                if (dyk) dk += dyk[l] * vk;
                if (dyv) dv += dyv[l] * vv;
            }
            sK[i] = (ak + dk) * cscale;
            sV[i] = (av + dv) * cscale;
            ssk += sK[i] * sK[i];
            ssv += sV[i] * sV[i];
        }
    }
    // (b) K: per-head L2 clip (qk_clip, no scale). V: per-head RMS norm (eps_rms, no gain).
    ssk = ikf_wsum(ssk);
    ssv = ikf_wsum(ssv);
    const float fk = fminf(1.0f, fmaxf(0.0f, a.qk_clip / (sqrtf(ssk) + 1e-6f)));
    const float rv = rsqrtf(ssv / (float) hd + a.eps_rms);

    // (f) K, V into the cache (ring slot for SWA)
    const size_t slot = a.is_swa ? (size_t) (p % a.cap) : (size_t) p;
#pragma unroll
    for (int i = 0; i < IKS_PF_PREP_HPL; ++i) {
        if (i < HPL) {
            const int j = h * hd + lane + 32 * i;      // channel within the C-wide K/V row
            const float kx = sK[i] * fk, vx = sV[i] * rv;
            if (a.kv_fmt == IKF_KV_ML8_4) {
                a.kv_tmp[(size_t) t * 2 * C + j]     = kx;
                a.kv_tmp[(size_t) t * 2 * C + C + j] = vx;
            } else {
                ((uint16_t *) a.k_cache)[slot * C + j] = ikf_f2bf(kx);
                ((uint16_t *) a.v_cache)[slot * C + j] = ikf_f2bf(vx);
            }
        }
    }

    // (g) conv history: the last warp of head h (all T tokens have read the old history) writes it
    unsigned int prev = 0u;
    if (lane == 0) {
        __threadfence();
        prev = atomicAdd(&ikf_prep_ctr[h], 1u);
    }
    prev = __shfl(prev, 0, 32);
    if (prev + 1u != (unsigned int) T) return;
    __threadfence();
    const int nst = 2 * hd * Lm1;
    for (int idx = lane; idx < nst; idx += 32) {
        const int ci = idx / Lm1, k = idx - ci * Lm1;
        const bool isv = ci >= hd;
        const int cc = h * hd + (isv ? ci - hd : ci);
        const int sch = (isv ? C : 0) + cc;
        const float * src = isv ? a.v : a.k;
        a.conv_state[(size_t) sch * Lm1 + k] = src[(size_t) (T + k - Lm1) * C + cc];
    }
    if (lane == 0) ikf_prep_ctr[h] = 0u;
}

// ---------------------------------------------------------------------------------------------------------------
// 5. post convs (inkling2.cpp convolve without dynamic taps): y = (x + sum_k w[k]*x[t-(L-1-k)]) / sqrt(L+1)
//    out = y (+ res if res != null). Channel offset into the shared conv state.
//    grid (ceil(D/256), T). Block cb owns channels [cb*256, +256). Its history is rewritten by the last block of cb.
// ---------------------------------------------------------------------------------------------------------------

__device__ unsigned int ikf_pc_ctr[IKS_MAXSL * IKF_MS_T];   // per (slice, segment start)

struct ikf_pc_p {
    const float * x;      // [T][D] conv input (must not alias out)
    const float * w;      // [D][L]
    float *       st;     // conv state base (channel-major, L-1 per channel)
    const float * res;    // [T][D] or null
    float *       out;    // [T][D]
    int ch_off, L, D;
    const int32_t * ms;   // multi-sequence table or null (inkling-fast.h IKF_MS_T)
    size_t conv_seq;      // floats between sequences' conv histories
};
// body of ikf_post_conv_k (ik-small.cu wrapper): vb.x = channel slice cb, vb.y = token t.
struct ikf_post_conv_lds {
    float sn[IKS_CH * (IKS_MAXL - 1)];   // new history of this slice
    int   s_last;
};
__device__ __forceinline__ void ikf_post_conv_body(const ikf_pc_p & a, const rfp_vb & vb, ikf_post_conv_lds & s) {
    float * sn = s.sn;
    int & s_last = s.s_last;
    const int cb = vb.x, t = vb.y, tid = threadIdx.x;
    const int D = a.D, L = a.L, Lm1 = L - 1;
    const float cs = rsqrtf((float) (L + 1));
    const ikf_seg_of sg = ikf_seg_at(a.ms, t, vb.gy);
    const int T = sg.gn, g0 = sg.g0;
    float * hbase = a.st + (size_t) sg.seq * a.conv_seq + (size_t) a.ch_off * Lm1;

    const int c = cb * IKS_CH + tid;
    if (c < D) {
        const float * wt   = a.w + (size_t) c * L;
        const float * hist = hbase + (size_t) c * Lm1;
        float acc = a.x[(size_t) t * D + c];
        for (int l = 0; l < L; ++l) {
            const int   ti = t - l;
            const float v  = ti >= g0 ? a.x[(size_t) ti * D + c] : hist[ti - g0 + Lm1];
            acc += wt[L - 1 - l] * v;
        }
        const float y = acc * cs;
        const size_t o = (size_t) t * D + c;
        a.out[o] = a.res ? a.res[o] + y : y;
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const unsigned int prev = atomicAdd(&ikf_pc_ctr[cb * IKF_MS_T + g0], 1u);
        s_last = (prev + 1u == (unsigned int) T) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    const int nch = min(IKS_CH, D - cb * IKS_CH);
    const int nst = nch * Lm1;
    for (int idx = tid; idx < nst; idx += IKS_NT) {
        const int lc = idx / Lm1, k = idx % Lm1;
        const int ch = cb * IKS_CH + lc;
        const int jj = T + k;
        sn[idx] = jj < Lm1 ? hbase[(size_t) ch * Lm1 + jj] : a.x[(size_t) (g0 + jj - Lm1) * D + ch];
    }
    __syncthreads();
    for (int idx = tid; idx < nst; idx += IKS_NT) hbase[(size_t) cb * IKS_CH * Lm1 + idx] = sn[idx];
    if (tid == 0) ikf_pc_ctr[cb * IKF_MS_T + g0] = 0u;
}

// ---------------------------------------------------------------------------------------------------------------
// 5b. post conv + mix (T = 1). Stage 1: slice block cb computes the post conv of its 256 channels (one per thread),
//     writes z (and the optional copy), and its own history slice: only this block reads that slice's old history,
//     so there is no race. Stage 2: the last-arriving block runs the mix over the full D with the states (the last
//     state is z, written by all blocks; fence + counter make it visible).
// ---------------------------------------------------------------------------------------------------------------

struct ikf_pm_p {
    const float * x;       // conv input [D] (must not alias z)
    const float * w;       // conv weights [D][L]
    float *       st;      // conv state base
    const float * res;     // residual [D] or null
    float *       z;       // post conv output [D] (= m.s[ns-1])
    float *       copy;    // optional second destination of z (block push), null: none
    int ch_off, L;
    ikf_mix_in    m;       // mix of the token (T = 1)
    const int32_t * ms;    // multi-sequence table or null: history of sequence ms[0]
    size_t conv_seq;
    float *       cs;      // IKF_CONV_FOLD: conv steps of this site (ikf_conv_steps layout), null: none
    size_t        cs_seq, cs_step;
    const float * fold_dn; // IKF_FOLD_COMBINE: x is the MoE combine of these down rows ([T*k][D]), null: x as is
    float *       fold_y;  // IKF_FOLD_COMBINE: the combined x is also written here (= x), null: none
    int           fold_k;
    float *       part;    // IKF_WO_PMA: partials written by the WO epilogue ([t][npart][NV]), null: ikf_pm_part
    int           npart;   // IKF_WO_PMA: partials per token (D / 32), 0: the grid's slices (nsl)
    int           skip_hist; // IKF_WO_PMA: the epilogue wrote the conv history, body B does not
};

#define IKS_PM_NV    128                                // partial-sum width of the mix (ikf_pm_partial)
#define IKS_PM_DOT   (IKS_MAXS * IKS_MAXS)                 // dot(s_i, q_j) at IKS_PM_DOT + i*IKS_MAXQ + j
#define IKS_PM_MSS   (IKS_PM_DOT + IKS_MAXS * IKS_MAXQ)    // sum msg_j^2 at IKS_PM_MSS + j
#define IKS_MIX_MAXSL (IKS_MIX_MAXD / IKS_CH)              // channel slices of the mix (D <= 3072 -> 12)
#define IKS_MIX_SPLIT_MINT 2                               // T >= this: two-kernel mix (ikf_mixp_k + ikf_mixo_k)
#define IKS_RT_EU    8                                     // router: experts per lane (E <= 256)
#define IKS_RT_B     9                                     // router: float4 loads per lane in flight

// Reduce-scatter over a 128-wide per-thread vector (same scheme as ikf_reduce64). After the 5 steps lane L holds the
// wave totals of values 4L..4L+3. rw: IKS_NW*IKS_PM_NV floats, tot: IKS_PM_NV floats (block totals on return).
template <int M, int H>
__device__ __forceinline__ void ikf_rs_step128(float (&v)[IKS_PM_NV], int lane) {
    const bool up = (lane & M) != 0;
#pragma unroll
    for (int i = 0; i < H; ++i) {
        const float keep = up ? v[H + i] : v[i];
        const float send = up ? v[i] : v[H + i];
        v[i] = keep + __shfl_xor(send, M, 32);
    }
}

// Reduce-scatter over a 32-wide per-thread vector: after the 5 steps lane L holds the wave total of value L.
template <int M, int H>
__device__ __forceinline__ void ikf_rs_step32(float (&v)[32], int lane) {
    const bool up = (lane & M) != 0;
#pragma unroll
    for (int i = 0; i < H; ++i) {
        const float keep = up ? v[H + i] : v[i];
        const float send = up ? v[i] : v[H + i];
        v[i] = keep + __shfl_xor(send, M, 32);
    }
}

__device__ __forceinline__ void ikf_reduce128(float (&v)[IKS_PM_NV], float * rw, float * tot) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    ikf_rs_step128<16, 64>(v, lane);
    ikf_rs_step128<8, 32>(v, lane);
    ikf_rs_step128<4, 16>(v, lane);
    ikf_rs_step128<2, 8>(v, lane);
    ikf_rs_step128<1, 4>(v, lane);
#pragma unroll
    for (int k = 0; k < 4; ++k) rw[w * IKS_PM_NV + 4 * lane + k] = v[k];
    __syncthreads();
    if (threadIdx.x < IKS_PM_NV) {
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < IKS_NW; ++k) s += rw[k * IKS_PM_NV + threadIdx.x];
        tot[threadIdx.x] = s;
    }
    __syncthreads();
}

// Per-channel partial sums of one channel: sv[i] = state i (i < ns), q[j] query, mg[j] message (0 if absent).
// v[i*MAXS+k] = s_i s_k (k >= i), v[DOT+i*MAXQ+j] = s_i q_j, v[MSS+j] = mg_j^2. Unused slots are 0.
__device__ __forceinline__ void ikf_pm_partial(const float (&sv)[IKS_MAXS], const float (&q)[IKS_MAXQ],
                                               const float (&mg)[IKS_MAXQ], int ns, int nq, float (&v)[IKS_PM_NV]) {
#pragma unroll
    for (int i = 0; i < IKS_PM_NV; ++i) v[i] = 0.0f;
#pragma unroll
    for (int i = 0; i < IKS_MAXS; ++i) {
        if (i < ns) {
#pragma unroll
            for (int k = i; k < IKS_MAXS; ++k) {
                if (k < ns) v[i * IKS_MAXS + k] = sv[i] * sv[k];
            }
#pragma unroll
            for (int j = 0; j < IKS_MAXQ; ++j) {
                if (j < nq) v[IKS_PM_DOT + i * IKS_MAXQ + j] = sv[i] * q[j];
            }
        }
    }
#pragma unroll
    for (int j = 0; j < IKS_MAXQ; ++j) {
        if (j < nq) v[IKS_PM_MSS + j] = mg[j] * mg[j];
    }
}

struct ikf_pm_coef {
    float aw[IKS_MAXS][IKS_MAXQ];   // softmax weight * rms_i: mixed_j = sum_i aw[i][j] * s_i
    float ssq[IKS_MAXQ];            // sum of squares of mixed_j
    float mss[IKS_MAXQ];            // sum of squares of msg_j
};

// Softmax weights and norms from the block-summed partials tot[IKS_PM_NV]. Same math as the old ikf_mix_body
// (rms of states, score = dot(rmsnorm(s_i), q_j)/sqrt(D), softmax over i). ssq(mixed_j) = sum_ik aw_ij aw_kj G_ik
// with G_ik = sum_d s_i[d] s_k[d] (identity; the old code summed the mixed row directly). All threads compute the same.
__device__ __forceinline__ void ikf_pm_coef_from_tot(const float * tot, int ns, int nq, int D, ikf_pm_coef & cf) {
    const float inv_sqrt_d = rsqrtf((float) D);
    float rms[IKS_MAXS];
#pragma unroll
    for (int i = 0; i < IKS_MAXS; ++i) {
        rms[i] = i < ns ? rsqrtf(tot[i * IKS_MAXS + i] / (float) D + IKS_MIX_EPS) : 0.0f;
    }
#pragma unroll
    for (int j = 0; j < IKS_MAXQ; ++j) {
        cf.ssq[j] = 0.0f;
        cf.mss[j] = tot[IKS_PM_MSS + j];
        if (j < nq) {
            float sc[IKS_MAXS];
            float mx = -INFINITY;
#pragma unroll
            for (int i = 0; i < IKS_MAXS; ++i) {
                sc[i] = i < ns ? tot[IKS_PM_DOT + i * IKS_MAXQ + j] * rms[i] * inv_sqrt_d : 0.0f;
                if (i < ns) mx = fmaxf(mx, sc[i]);
            }
            float den = 0.0f;
#pragma unroll
            for (int i = 0; i < IKS_MAXS; ++i) {
                if (i < ns) { sc[i] = expf(sc[i] - mx); den += sc[i]; }
            }
#pragma unroll
            for (int i = 0; i < IKS_MAXS; ++i) {
                cf.aw[i][j] = i < ns ? (sc[i] / den) * rms[i] : 0.0f;
            }
            float sq = 0.0f;
#pragma unroll
            for (int i = 0; i < IKS_MAXS; ++i) {
#pragma unroll
                for (int k = 0; k < IKS_MAXS; ++k) {
                    if (i < ns && k < ns) {
                        const float g = i <= k ? tot[i * IKS_MAXS + k] : tot[k * IKS_MAXS + i];
                        sq += cf.aw[i][j] * cf.aw[k][j] * g;
                    }
                }
            }
            cf.ssq[j] = sq;
        }
    }
}

// Outputs of one channel c of one mix row (pointers already offset to the token): raw mixed, rmsnorm*nw, and the
// control pair rows [rmsnorm(mixed_j) | rmsnorm(msg_j)] (eps IKS_CTRL_EPS). sv[i] = state i at c, mg/nwv at c.
__device__ __forceinline__ void ikf_pm_out(const ikf_mix_in & m, int c, const float (&sv)[IKS_MAXS],
                                           const float (&mg)[IKS_MAXQ], const float (&nwv)[IKS_MAXQ],
                                           const ikf_pm_coef & cf, int ns, int nq) {
    const int D = m.D;
#pragma unroll
    for (int j = 0; j < IKS_MAXQ; ++j) {
        if (j < nq) {
            float a = 0.0f;
#pragma unroll
            for (int i = 0; i < IKS_MAXS; ++i) {
                if (i < ns) a += cf.aw[i][j] * sv[i];
            }
            if (m.mo[j]) m.mo[j][c] = a;
            if (m.no[j]) {
                const float r = rsqrtf(cf.ssq[j] / (float) D + m.eps);
                float y = a * r;
                if (m.nw[j]) y *= nwv[j];
                ikf_pair_st(m.no[j], c, y);
            }
            if (m.pair[j]) {
                const float r = rsqrtf(cf.ssq[j] / (float) D + IKS_CTRL_EPS);
                ikf_pair_st(m.pair[j], c, a * r);
                if (m.msg[j]) {
                    const float rm = rsqrtf(cf.mss[j] / (float) D + IKS_CTRL_EPS);
                    ikf_pair_st(m.pair[j], D + c, mg[j] * rm);
                }
            }
        }
    }
}

// T = 1 post conv + mix, one launch, grid = channel slices (nb <= IKS_MIX_MAXSL, co-residency checked on the host).
// Every block: post conv of its 256 channels (its own history slice; no other block reads it), per-channel partial
// sums of the mix, block reduction, publish the 128 block partials, grid barrier (arrival counter, spin), sum the nb
// partials (identical in every block), then softmax + outputs for its own channels. No serial tail on one block.
// Counters: ikf_pm_arr (arrivals), ikf_pm_dep (departures). The last block out resets both (next launch is ordered).
__device__ unsigned int ikf_pm_arr;
__device__ unsigned int ikf_pm_dep;
__device__ float ikf_pm_part[IKF_MS_T * IKS_MIX_MAXSL * IKS_PM_NV];   // [t][slice][NV]
__device__ float ikf_pm_wo_part[IKF_MS_T * (IKS_MIX_MAXD / 32) * IKS_PM_NV];   // IKF_WO_PMA: [t][32-channel tile][NV]
// body A of ikf_post_mix_k (ik-small.cu wrapper), stage 1 and 2: post conv of the channel (z, copy), per-channel
// partial sums of the mix, block reduction, publish to ikf_pm_part. Ends with a fence and a block barrier. No grid
// wait here: the wrapper spins on the arrival counter between body A and body B.
struct ikf_post_mix_a_lds {
    float rw[IKS_NW * IKS_PM_NV];
    float tot[IKS_PM_NV];
};
// IKF_FOLD_COMBINE: mix input row r, channel c. Without fold_dn: x. With it: the MoE combine (rfp-moe.cu rw_combine_k,
// same summation order, accumulate 0).
__device__ __forceinline__ float ikf_pm_xv(const ikf_pm_p & a, int r, int c, int D) {
    if (!a.fold_dn) return a.x[(size_t) r * D + c];
    float v = 0.0f;
    for (int s = 0; s < a.fold_k; ++s) v += a.fold_dn[(size_t) (r * a.fold_k + s) * D + c];
    return v;
}
__device__ __forceinline__ void ikf_post_mix_a_body(const ikf_pm_p & a, const rfp_vb & vb, ikf_post_mix_a_lds & s) {
    float * rw = s.rw;
    float * tot = s.tot;
    // grid (slices, T): token t = vb.y. All nsl*T blocks are co-resident (checked on the host); one global
    // barrier separates the conv + partials from the outputs, so every read of the old conv history precedes the
    // history update (done after the barrier by the last token of each sequence segment).
    const int t = vb.y;
    const ikf_mix_in m = ikf_mix_tok(a.m, t);
    const int cb = vb.x, tid = threadIdx.x, nsl = vb.gx;
    const int D = m.D, L = a.L, Lm1 = L - 1, ns = m.ns, nq = m.nq;
    int seq = 0, g0 = 0;
    if (a.ms) { seq = a.ms[t]; g0 = a.ms[IKF_MS_T + t]; }
    const int o = t - g0;   // index of t in its segment
    const int c = cb * IKS_CH + tid;
    const bool live = c < D;
    const float cs = rsqrtf((float) (L + 1));

    // prefetch everything this channel needs (the old history is only read here)
    float sv[IKS_MAXS], q[IKS_MAXQ], mg[IKS_MAXQ];
    float tap[IKS_MAXL], lag[IKS_MAXL];
    float xc = 0.0f, rc = 0.0f;
#pragma unroll
    for (int i = 0; i < IKS_MAXS; ++i) sv[i] = 0.0f;
#pragma unroll
    for (int j = 0; j < IKS_MAXQ; ++j) { q[j] = 0.0f; mg[j] = 0.0f; }
    float * hbase = a.st + (size_t) seq * a.conv_seq + (size_t) (a.ch_off + c) * Lm1;
    if (live) {
        xc = ikf_pm_xv(a, t, c, D);
        if (a.res) rc = a.res[(size_t) t * D + c];
#pragma unroll
        for (int l = 0; l < IKS_MAXL; ++l) {
            tap[l] = 0.0f;
            lag[l] = 0.0f;
            if (l < L) {
                tap[l] = a.w[(size_t) c * L + (L - 1 - l)];
                // earlier rows of this token's segment, else the history
                if (l > 0) lag[l] = l <= o ? ikf_pm_xv(a, t - l, c, D) : hbase[Lm1 - (l - o)];
            }
        }
        lag[0] = xc;
#pragma unroll
        for (int i = 0; i < IKS_MAXS - 1; ++i) {
            if (i < ns - 1) sv[i] = m.s[i][c];
        }
#pragma unroll
        for (int j = 0; j < IKS_MAXQ; ++j) {
            if (j < nq) {
                q[j] = m.q[j][c];
                if (m.msg[j]) mg[j] = m.msg[j][c];
            }
        }
    }

    // stage 1: post conv of this channel (same arithmetic as the old ikf_post_mix_k)
    float zc = 0.0f;
    if (live) {
        float acc = xc;
#pragma unroll
        for (int l = 0; l < IKS_MAXL; ++l) {
            if (l < L) acc += tap[l] * lag[l];
        }
        const float y = acc * cs;
        zc = a.res ? rc + y : y;
        a.z[(size_t) t * D + c] = zc;
        if (a.copy) a.copy[(size_t) t * D + c] = zc;
        if (a.fold_y) a.fold_y[(size_t) t * D + c] = xc;
    }
#pragma unroll
    for (int i = 0; i < IKS_MAXS; ++i) {
        if (i == ns - 1) sv[i] = zc;
    }

    // IKF_CONV_FOLD: conv steps of prefix o+1 (ikf_cs_one): out[k] = lag[Lm1-1-k], the same window as the post conv
    if (live && a.cs) {
        float * dst = a.cs + (size_t) seq * a.cs_seq + (size_t) o * a.cs_step + (size_t) (a.ch_off + c) * Lm1;
#pragma unroll
        for (int l = 0; l < IKS_MAXL - 1; ++l) {
            if (l < Lm1) dst[Lm1 - 1 - l] = lag[l];
        }
    }

    // stage 2: partial sums of the mix, block reduction, publish
    float v[IKS_PM_NV];
    ikf_pm_partial(sv, q, mg, ns, nq, v);
    ikf_reduce128(v, rw, tot);
    if (tid < IKS_PM_NV) ikf_pm_part[((size_t) t * nsl + cb) * IKS_PM_NV + tid] = tot[tid];
    __threadfence();
    __syncthreads();
}

// body B of ikf_post_mix_k (ik-small.cu wrapper), stage 3..5: runs after the wrapper's grid barrier. Sums the nsl
// partials of token t, writes the conv history (by the last token of the segment, after the barrier), then softmax
// and outputs of the channel. Stage-1 values are reloaded from global memory instead of kept in registers: the
// states, msg and norm weights are inputs (same values), z was written by body A of the same thread (same bits),
// and the conv history is still the old one when it is read (only this thread writes its channel's history, and
// the loop below reads index jj = gn + k > k, which is not yet overwritten). Query rows are only used by body A.
struct ikf_post_mix_b_lds {
    float tot[IKS_PM_NV];
};
// VOL: the partials are read through volatile loads (needed only when they were written by blocks of the SAME launch:
// the spin / last-arriving variants). Across a kernel boundary (ikf_post_mix_sb_k) plain loads are coherent and can be
// pipelined; the summation order is the same either way (same bits).
template <bool VOL = true>
__device__ __forceinline__ void ikf_post_mix_b_body(const ikf_pm_p & a, const rfp_vb & vb, ikf_post_mix_b_lds & s) {
    float * tot = s.tot;
    const int t = vb.y, T = vb.gy;
    const ikf_mix_in m = ikf_mix_tok(a.m, t);
    const int cb = vb.x, tid = threadIdx.x, nsl = vb.gx, nb = nsl * T;
    const int D = m.D, L = a.L, Lm1 = L - 1, ns = m.ns, nq = m.nq;
    int seq = 0, g0 = 0, gn = T;
    if (a.ms) { seq = a.ms[t]; g0 = a.ms[IKF_MS_T + t]; gn = a.ms[2 * IKF_MS_T + t]; }
    const int o = t - g0;   // index of t in its segment
    const int c = cb * IKS_CH + tid;
    const bool live = c < D;

    // reloads of stage 1 (see above)
    float sv[IKS_MAXS], mg[IKS_MAXQ], nwv[IKS_MAXQ];
    float * hbase = a.st + (size_t) seq * a.conv_seq + (size_t) (a.ch_off + c) * Lm1;
#pragma unroll
    for (int i = 0; i < IKS_MAXS; ++i) sv[i] = 0.0f;
#pragma unroll
    for (int j = 0; j < IKS_MAXQ; ++j) { mg[j] = 0.0f; nwv[j] = 0.0f; }
    float zc = 0.0f;
    if (live) {
        zc = a.z[(size_t) t * D + c];
#pragma unroll
        for (int i = 0; i < IKS_MAXS - 1; ++i) {
            if (i < ns - 1) sv[i] = m.s[i][c];
        }
#pragma unroll
        for (int j = 0; j < IKS_MAXQ; ++j) {
            if (j < nq) {
                if (m.msg[j]) mg[j] = m.msg[j][c];
                if (m.nw[j]) nwv[j] = m.nw[j][c];
            }
        }
    }
#pragma unroll
    for (int i = 0; i < IKS_MAXS; ++i) {
        if (i == ns - 1) sv[i] = zc;
    }

    // stage 3: sum of the partials of token t (ordered, identical in every block)
    const int npart = a.npart ? a.npart : nsl;
    const float * pp = a.part ? a.part : ikf_pm_part;
    if (tid < IKS_PM_NV) {
        float g = 0.0f;
        // loads issued 8 at a time before their adds (the adds stay in partial order: same bits); a load -> wait -> add
        // chain over npart (72 with IKF_WO_PMA) was ~72 dependent L2 round trips
        const volatile float * pv = (const volatile float *) pp + (size_t) t * npart * IKS_PM_NV + tid;
        const float * __restrict__ pr = pp + (size_t) t * npart * IKS_PM_NV + tid;
        int b = 0;
        for (; b + 8 <= npart; b += 8) {
            float v[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) v[u] = VOL ? pv[(size_t) (b + u) * IKS_PM_NV] : __builtin_nontemporal_load(pr + (size_t) (b + u) * IKS_PM_NV);
#pragma unroll
            for (int u = 0; u < 8; ++u) g += v[u];
        }
        for (; b < npart; ++b) g += VOL ? pv[(size_t) b * IKS_PM_NV] : __builtin_nontemporal_load(pr + (size_t) b * IKS_PM_NV);
        tot[tid] = g;
    }
    // conv history of the segment: written by its last token, after every block read the old history (barrier)
    if (live && o == gn - 1 && !a.skip_hist) {
#pragma unroll
        for (int k = 0; k < IKS_MAXL - 1; ++k) {
            if (k < Lm1) {
                const int jj = gn + k;   // position in [old history (Lm1) | segment inputs (gn)]
                hbase[k] = jj < Lm1 ? hbase[jj] : a.x[(size_t) (g0 + jj - Lm1) * D + c];
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        const unsigned int prev = __hip_atomic_fetch_add(&ikf_pm_dep, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev + 1u == (unsigned int) nb) {
            __hip_atomic_store(&ikf_pm_arr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&ikf_pm_dep, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    // stage 4: softmax + outputs of this channel
    ikf_pm_coef cf;
    ikf_pm_coef_from_tot(tot, ns, nq, D, cf);
    if (live) ikf_pm_out(m, c, sv, mg, nwv, cf, ns, nq);
}

// IKF_FUSE decode post conv + mix (T <= 4): ONE workgroup of IKF_PMF_NT threads handles all T tokens in order. Thread
// tid owns channels c = tid + IKF_PMF_NT * k (k < IKF_PMF_K, D <= IKS_MIX_MAXD). Per token: the post conv of its
// channels (same arithmetic as ikf_post_mix_a_body; the history update of the segment's last token runs after the
// same thread's reads, and no other thread touches a channel's history), the mix partials summed over the channels
// of each thread, one block reduction (32 chunks of 32 values, wave reduce-scatter, LDS over the 32 waves), softmax,
// and the outputs of the thread's channels. Reduction order differs from the 9-slice barrier kernel (not bit-exact).
// Same side outputs as ikf_post_mix_b_body: z, copy, mo, no, pair.
#define IKF_PMF_NT 1024
#define IKF_PMF_K  3
struct ikf_post_mix_fast_lds {
    float rw[(IKF_PMF_NT / 32) * IKS_PM_NV];
    float tot[IKS_PM_NV];
};
// partial value idx of one channel (same layout as ikf_pm_partial; idx >= IKS_PM_MSS + IKS_MAXQ is zero)
__device__ __forceinline__ float ikf_pm_val(int idx, const float (&sv)[IKS_MAXS], const float (&q)[IKS_MAXQ],
                                            const float (&mg)[IKS_MAXQ], int ns, int nq) {
    if (idx < IKS_PM_DOT) {
        const int i = idx / IKS_MAXS, k = idx % IKS_MAXS;
        return (i < ns && k >= i && k < ns) ? sv[i] * sv[k] : 0.0f;
    }
    if (idx < IKS_PM_MSS) {
        const int r = idx - IKS_PM_DOT, i = r / IKS_MAXQ, j = r % IKS_MAXQ;
        return (i < ns && j < nq) ? sv[i] * q[j] : 0.0f;
    }
    const int j = idx - IKS_PM_MSS;
    return (j < nq) ? mg[j] * mg[j] : 0.0f;
}
__device__ __forceinline__ void ikf_post_mix_fast_body(const ikf_pm_p & a, int T, ikf_post_mix_fast_lds & s) {
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int D = a.m.D, L = a.L, Lm1 = L - 1, ns = a.m.ns, nq = a.m.nq;
    const float cs = rsqrtf((float) (L + 1));
    for (int t = 0; t < T; ++t) {
        const ikf_mix_in m = ikf_mix_tok(a.m, t);
        int seq = 0, g0 = 0, gn = T;
        if (a.ms) { seq = a.ms[t]; g0 = a.ms[IKF_MS_T + t]; gn = a.ms[2 * IKF_MS_T + t]; }
        const int o = t - g0;   // index of t in its segment
        float sv[IKF_PMF_K][IKS_MAXS], q[IKF_PMF_K][IKS_MAXQ], mg[IKF_PMF_K][IKS_MAXQ];
        float zc[IKF_PMF_K];
        // stage 1: post conv of the own channels (reads of the old history precede the update below)
#pragma unroll
        for (int k = 0; k < IKF_PMF_K; ++k) {
            const int c = tid + k * IKF_PMF_NT;
            const bool live = c < D;
            float * hbase = a.st + (size_t) seq * a.conv_seq + (size_t) (a.ch_off + c) * Lm1;
#pragma unroll
            for (int i = 0; i < IKS_MAXS; ++i) sv[k][i] = 0.0f;
#pragma unroll
            for (int j = 0; j < IKS_MAXQ; ++j) { q[k][j] = 0.0f; mg[k][j] = 0.0f; }
            zc[k] = 0.0f;
            if (live) {
                const float xc = a.x[(size_t) t * D + c];
                const float rc = a.res ? a.res[(size_t) t * D + c] : 0.0f;
                float acc = xc;
                float lgv[IKS_MAXL];
                for (int l = 0; l < L; ++l) {
                    const float tp = a.w[(size_t) c * L + (L - 1 - l)];
                    // earlier rows of this token's segment, else the history
                    const float lg = l == 0 ? xc : (l <= o ? a.x[(size_t) (t - l) * D + c] : hbase[Lm1 - (l - o)]);
                    lgv[l] = lg;
                    acc += tp * lg;
                }
                if (a.cs) {   // IKF_CONV_FOLD: conv steps of prefix o+1 (same window as post_mix_a_body)
                    float * dst = a.cs + (size_t) seq * a.cs_seq + (size_t) o * a.cs_step + (size_t) (a.ch_off + c) * Lm1;
                    for (int l = 0; l < Lm1; ++l) dst[Lm1 - 1 - l] = lgv[l];
                }
                const float y = acc * cs;
                zc[k] = a.res ? rc + y : y;
                a.z[(size_t) t * D + c] = zc[k];
                if (a.copy) a.copy[(size_t) t * D + c] = zc[k];
                if (o == gn - 1) {   // history of the segment: its last token (after this thread's reads above)
#pragma unroll
                    for (int kk = 0; kk < IKS_MAXL - 1; ++kk) {
                        if (kk < Lm1) {
                            const int jj = gn + kk;
                            hbase[kk] = jj < Lm1 ? hbase[jj] : a.x[(size_t) (g0 + jj - Lm1) * D + c];
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < IKS_MAXS - 1; ++i) {
                    if (i < ns - 1) sv[k][i] = m.s[i][c];
                }
#pragma unroll
                for (int j = 0; j < IKS_MAXQ; ++j) {
                    if (j < nq) {
                        q[k][j] = m.q[j][c];
                        if (m.msg[j]) mg[k][j] = m.msg[j][c];
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < IKS_MAXS; ++i) {
                if (i == ns - 1) sv[k][i] = zc[k];
            }
        }

        // stage 2: partial sums of the mix over the block (32 chunks of 32 values)
#pragma unroll
        for (int ch = 0; ch < IKS_PM_NV / 32; ++ch) {
            float v[32];
#pragma unroll
            for (int u = 0; u < 32; ++u) {
                float acc = 0.0f;
#pragma unroll
                for (int k = 0; k < IKF_PMF_K; ++k) acc += ikf_pm_val(32 * ch + u, sv[k], q[k], mg[k], ns, nq);
                v[u] = acc;
            }
            ikf_rs_step32<16, 16>(v, lane);
            ikf_rs_step32<8, 8>(v, lane);
            ikf_rs_step32<4, 4>(v, lane);
            ikf_rs_step32<2, 2>(v, lane);
            ikf_rs_step32<1, 1>(v, lane);
            s.rw[w * IKS_PM_NV + 32 * ch + lane] = v[0];
        }
        __syncthreads();
        if (tid < IKS_PM_NV) {
            float g = 0.0f;
#pragma unroll
            for (int ww = 0; ww < IKF_PMF_NT / 32; ++ww) g += s.rw[ww * IKS_PM_NV + tid];
            s.tot[tid] = g;
        }
        __syncthreads();

        // stage 3: softmax + outputs of the own channels
        ikf_pm_coef cf;
        ikf_pm_coef_from_tot(s.tot, ns, nq, D, cf);
#pragma unroll
        for (int k = 0; k < IKF_PMF_K; ++k) {
            const int c = tid + k * IKF_PMF_NT;
            if (c < D) {
                float nwv[IKS_MAXQ];
#pragma unroll
                for (int j = 0; j < IKS_MAXQ; ++j) {
                    nwv[j] = 0.0f;
                    if (j < nq && m.nw[j]) nwv[j] = m.nw[j][c];
                }
                ikf_pm_out(m, c, sv[k], mg[k], nwv, cf, ns, nq);
            }
        }
        __syncthreads();   // s.tot / s.rw are reused by the next token
    }
}

__global__ void __launch_bounds__(IKF_PMF_NT) ikf_post_mix_fast_k(const ikf_pm_p a, int T) {
    __shared__ ikf_post_mix_fast_lds s;
    ikf_post_mix_fast_body(a, T, s);
}

// Large-T mix (T >= IKS_MIX_SPLIT_MINT). Kernel A: block (sl, t) computes the partial sums of its 256 channels of
// token t into ikf_mix_part[t][sl]. Kernel B: block (sl, t) sums the nsl partials of token t (ordered, identical in
// every block) and writes its channel slice. Two plain launches, no grid wait; kernel A is per-channel parallel.
__device__ float ikf_mix_part[IKF_MAX_CHUNK * IKS_MIX_MAXSL * IKS_PM_NV];
// body of ikf_mixp_k (ik-small.cu wrapper): vb.x = channel slice sl, vb.y = token t, vb.gx = nsl.
struct ikf_mixp_lds {
    float rw[IKS_NW * IKS_PM_NV];
    float tot[IKS_PM_NV];
};
__device__ __forceinline__ void ikf_mixp_body(const ikf_mix_in & base, const rfp_vb & vb, ikf_mixp_lds & s) {
    float * rw = s.rw;
    float * tot = s.tot;
    const int sl = vb.x, t = vb.y, tid = threadIdx.x, nsl = vb.gx;
    const ikf_mix_in m = ikf_mix_tok(base, t);
    const int D = m.D, ns = m.ns, nq = m.nq, c = sl * IKS_CH + tid;
    float sv[IKS_MAXS], q[IKS_MAXQ], mg[IKS_MAXQ];
#pragma unroll
    for (int i = 0; i < IKS_MAXS; ++i) sv[i] = 0.0f;
#pragma unroll
    for (int j = 0; j < IKS_MAXQ; ++j) { q[j] = 0.0f; mg[j] = 0.0f; }
    if (c < D) {
#pragma unroll
        for (int i = 0; i < IKS_MAXS; ++i) {
            if (i < ns) sv[i] = m.s[i][c];
        }
#pragma unroll
        for (int j = 0; j < IKS_MAXQ; ++j) {
            if (j < nq) {
                q[j] = m.q[j][c];
                if (m.msg[j]) mg[j] = m.msg[j][c];
            }
        }
    }
    float v[IKS_PM_NV];
    ikf_pm_partial(sv, q, mg, ns, nq, v);
    ikf_reduce128(v, rw, tot);
    if (tid < IKS_PM_NV) ikf_mix_part[((size_t) t * nsl + sl) * IKS_PM_NV + tid] = tot[tid];
}

// body of ikf_mixo_k (ik-small.cu wrapper): vb.x = channel slice sl, vb.y = token t, vb.gx = nsl.
struct ikf_mixo_lds { float tot[IKS_PM_NV]; };
__device__ __forceinline__ void ikf_mixo_body(const ikf_mix_in & base, const rfp_vb & vb, ikf_mixo_lds & s) {
    float * tot = s.tot;
    const int sl = vb.x, t = vb.y, tid = threadIdx.x, nsl = vb.gx;
    if (tid < IKS_PM_NV) {
        float g = 0.0f;
        for (int b = 0; b < nsl; ++b) g += ikf_mix_part[((size_t) t * nsl + b) * IKS_PM_NV + tid];
        tot[tid] = g;
    }
    __syncthreads();
    const ikf_mix_in m = ikf_mix_tok(base, t);
    const int D = m.D, ns = m.ns, nq = m.nq, c = sl * IKS_CH + tid;
    float sv[IKS_MAXS], mg[IKS_MAXQ], nwv[IKS_MAXQ];
#pragma unroll
    for (int i = 0; i < IKS_MAXS; ++i) sv[i] = 0.0f;
#pragma unroll
    for (int j = 0; j < IKS_MAXQ; ++j) { mg[j] = 0.0f; nwv[j] = 0.0f; }
    if (c < D) {
#pragma unroll
        for (int i = 0; i < IKS_MAXS; ++i) {
            if (i < ns) sv[i] = m.s[i][c];
        }
#pragma unroll
        for (int j = 0; j < IKS_MAXQ; ++j) {
            if (j < nq) {
                if (m.msg[j]) mg[j] = m.msg[j][c];
                if (m.nw[j]) nwv[j] = m.nw[j][c];
            }
        }
    }
    ikf_pm_coef cf;
    ikf_pm_coef_from_tot(tot, ns, nq, D, cf);
    if (c < D) ikf_pm_out(m, c, sv, mg, nwv, cf, ns, nq);
}

// ---------------------------------------------------------------------------------------------------------------
// 1c. mix for T > IKS_PF_MIN_T (prefill, W14). One block per token. Thread tid owns channels c = tid + IKS_NT*k
//     (k < KM). Its states stay in registers: one read per state, one write per output. Stage 1: 72 partial sums
//     (Gram triangle, dots with the queries, message norms) reduced over the block (wave shuffles, one LDS round).
//     Stage 2: softmax coefficients from the reduced sums, then the mixed rows from the registers.
//     Replaces ikf_mixp_k + ikf_mixo_k (which read the states twice) for T > 16. Same math (float reordering only).
// ---------------------------------------------------------------------------------------------------------------
#define IKS_PF_MIN_T 16        // T > this: prefill kernels (ikf_mix_pf_k, ikf_ctrl_blend_pf_k, ikf_attn_prep_pf_k, ...)
#define IKS_PF_NP    72        // partial slots: triangle 36 (i <= k < 8), dots 32 (i*4+j), message norms 4
#define IKS_PF_DOT   36
#define IKS_PF_MSG   68

__host__ __device__ constexpr int ikf_tri(int i, int k) { return i * IKS_MAXS - i * (i - 1) / 2 + (k - i); }
// body of ikf_mix_pf_k<KM> (ik-small.cu wrapper): vb.x = token t (one block per token).
struct ikf_mix_pf_lds {
    float rw[IKS_NW * IKS_PF_NP];
    float tot[IKS_PF_NP];
    float aw[IKS_MAXS][IKS_MAXQ], ssq[IKS_MAXQ], mss[IKS_MAXQ];   // coefficients, computed once per query (G70)
};
template <int KM, int NQ = IKS_MAXQ>   // NQ: queries looped at compile time (G80; nq <= NQ)
__device__ __forceinline__ void ikf_mix_pf_body(const ikf_mix_in & base, const rfp_vb & vb, ikf_mix_pf_lds & s) {
    float * rw = s.rw;
    float * tot = s.tot;
    const int t = vb.x, tid = threadIdx.x;
    const ikf_mix_in m = ikf_mix_tok(base, t);
    const int D = m.D, ns = m.ns, nq = m.nq;

    float sv[KM][IKS_MAXS];
    float part[IKS_PF_NP];
#pragma unroll
    for (int p = 0; p < IKS_PF_NP; ++p) part[p] = 0.0f;
#pragma unroll
    for (int k = 0; k < KM; ++k) {
        const int c = tid + IKS_NT * k;
        const bool live = c < D;
#pragma unroll
        for (int i = 0; i < IKS_MAXS; ++i) {
            sv[k][i] = (live && i < ns) ? m.s[i][c] : 0.0f;
        }
        float qv[IKS_MAXQ], mv[IKS_MAXQ];
#pragma unroll
        for (int j = 0; j < NQ; ++j) {
            qv[j] = (live && j < nq) ? m.q[j][c] : 0.0f;
            mv[j] = (live && j < nq && m.msg[j]) ? m.msg[j][c] : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < IKS_MAXS; ++i) {
#pragma unroll
            for (int kk = i; kk < IKS_MAXS; ++kk) part[ikf_tri(i, kk)] += sv[k][i] * sv[k][kk];
#pragma unroll
            for (int j = 0; j < NQ; ++j) part[IKS_PF_DOT + i * IKS_MAXQ + j] += sv[k][i] * qv[j];
        }
#pragma unroll
        for (int j = 0; j < NQ; ++j) part[IKS_PF_MSG + j] += mv[j] * mv[j];
    }

    // block reduction: wave butterfly per slot, one LDS round over the 8 waves
    const int lane = tid & 31, w = tid >> 5;
#pragma unroll
    for (int p = 0; p < IKS_PF_NP; ++p) {
        float v = part[p];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
        if (lane == 0) rw[w * IKS_PF_NP + p] = v;
    }
    __syncthreads();
    if (tid < IKS_PF_NP) {
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < IKS_NW; ++k) s += rw[k * IKS_PF_NP + tid];
        tot[tid] = s;
    }
    __syncthreads();

    // softmax weights aw[i][j] = p_ij * rms_i, ssq_j = |mixed_j|^2, mss_j = |msg_j|^2 (same as ikf_pm_coef_from_tot).
    // G70: computed ONCE per query by thread j (every thread recomputing all queries cost ~2x the kernel), shared via LDS.
    // The arithmetic of query j is that of the former per-thread loop's j-th iteration: same values.
    const float inv_sqrt_d = rsqrtf((float) D);
    if (tid < NQ) {
        const int j = tid;
        float rms[IKS_MAXS];
#pragma unroll
        for (int i = 0; i < IKS_MAXS; ++i) {
            rms[i] = i < ns ? rsqrtf(tot[ikf_tri(i, i)] / (float) D + IKS_MIX_EPS) : 0.0f;
        }
        s.mss[j] = tot[IKS_PF_MSG + j];
        float sc[IKS_MAXS];
        float mx = -INFINITY;
#pragma unroll
        for (int i = 0; i < IKS_MAXS; ++i) {
            sc[i] = i < ns ? tot[IKS_PF_DOT + i * IKS_MAXQ + j] * rms[i] * inv_sqrt_d : 0.0f;
            if (i < ns) mx = fmaxf(mx, sc[i]);
        }
        float den = 0.0f;
#pragma unroll
        for (int i = 0; i < IKS_MAXS; ++i) {
            if (i < ns) { sc[i] = expf(sc[i] - mx); den += sc[i]; }
        }
        float awj[IKS_MAXS];
#pragma unroll
        for (int i = 0; i < IKS_MAXS; ++i) { awj[i] = i < ns ? (sc[i] / den) * rms[i] : 0.0f; s.aw[i][j] = awj[i]; }
        float sq = 0.0f;
#pragma unroll
        for (int i = 0; i < IKS_MAXS; ++i) {
#pragma unroll
            for (int kk = 0; kk < IKS_MAXS; ++kk) {
                if (i < ns && kk < ns) sq += awj[i] * awj[kk] * tot[i <= kk ? ikf_tri(i, kk) : ikf_tri(kk, i)];
            }
        }
        s.ssq[j] = sq;
    }
    __syncthreads();
    float aw[IKS_MAXS][IKS_MAXQ];
    float ssq[IKS_MAXQ], mss[IKS_MAXQ];
#pragma unroll
    for (int jj = 0; jj < NQ; ++jj) {
        ssq[jj] = s.ssq[jj];
        mss[jj] = s.mss[jj];
#pragma unroll
        for (int i = 0; i < IKS_MAXS; ++i) aw[i][jj] = s.aw[i][jj];
    }

    // outputs from the registers
#pragma unroll
    for (int k = 0; k < KM; ++k) {
        const int c = tid + IKS_NT * k;
        if (c < D) {
            float a[IKS_MAXQ];
#pragma unroll
            for (int j = 0; j < NQ; ++j) {
                a[j] = 0.0f;
#pragma unroll
                for (int i = 0; i < IKS_MAXS; ++i) a[j] += aw[i][j] * sv[k][i];
            }
#pragma unroll
            for (int j = 0; j < NQ; ++j) {
                if (j < nq) {
                    if (m.mo[j]) m.mo[j][c] = a[j];
                    if (m.no[j]) {
                        const float r = rsqrtf(ssq[j] / (float) D + m.eps);
                        float y = a[j] * r;
                        if (m.nw[j]) y *= m.nw[j][c];
                        ikf_pair_st(m.no[j], c, y);
                    }
                    if (m.pair[j]) {
                        const float r = rsqrtf(ssq[j] / (float) D + IKS_CTRL_EPS);
                        ikf_pair_st(m.pair[j], c, a[j] * r);
                        if (m.msg[j]) {
                            const float rm = rsqrtf(mss[j] / (float) D + IKS_CTRL_EPS);
                            ikf_pair_st(m.pair[j], D + c, m.msg[j][c] * rm);
                        }
                    }
                }
            }
        }
    }
}

// 1d. ikf_mix_pf_body with 16-byte channel loads (IKF_MIX_PF4, default 1; D % 4 == 0, 16-byte aligned rows): thread tid owns
//     float4 channel groups c4 = tid + IKS_NT * k (k < KM4), so a state row is read with KM4 vector loads per thread instead of
//     4 * KM4 scalar ones. Same two stages and coefficients; the per-thread partials sum 4 channels before the block reduction
//     (float reordering only).
template <int KM4>
__device__ __forceinline__ void ikf_mix_pf4_body(const ikf_mix_in & base, const rfp_vb & vb, ikf_mix_pf_lds & s) {
    float * rw = s.rw;
    float * tot = s.tot;
    const int t = vb.x, tid = threadIdx.x;
    const ikf_mix_in m = ikf_mix_tok(base, t);
    const int D = m.D, D4 = D >> 2, ns = m.ns, nq = m.nq;

    float4 sv[KM4][IKS_MAXS];
    float part[IKS_PF_NP];
#pragma unroll
    for (int p = 0; p < IKS_PF_NP; ++p) part[p] = 0.0f;
    const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int k = 0; k < KM4; ++k) {
        const int c4 = tid + IKS_NT * k;
        const bool live = c4 < D4;
#pragma unroll
        for (int i = 0; i < IKS_MAXS; ++i) {
            sv[k][i] = (live && i < ns) ? reinterpret_cast<const float4 *>(m.s[i])[c4] : z4;
        }
        float4 qv[IKS_MAXQ], mv[IKS_MAXQ];
#pragma unroll
        for (int j = 0; j < IKS_MAXQ; ++j) {
            qv[j] = (live && j < nq) ? reinterpret_cast<const float4 *>(m.q[j])[c4] : z4;
            mv[j] = (live && j < nq && m.msg[j]) ? reinterpret_cast<const float4 *>(m.msg[j])[c4] : z4;
        }
#pragma unroll
        for (int i = 0; i < IKS_MAXS; ++i) {
#pragma unroll
            for (int kk = i; kk < IKS_MAXS; ++kk) part[ikf_tri(i, kk)] += ikf_dot4(sv[k][i], sv[k][kk]);
#pragma unroll
            for (int j = 0; j < IKS_MAXQ; ++j) part[IKS_PF_DOT + i * IKS_MAXQ + j] += ikf_dot4(sv[k][i], qv[j]);
        }
#pragma unroll
        for (int j = 0; j < IKS_MAXQ; ++j) part[IKS_PF_MSG + j] += ikf_dot4(mv[j], mv[j]);
    }

    const int lane = tid & 31, w = tid >> 5;
#pragma unroll
    for (int p = 0; p < IKS_PF_NP; ++p) {
        float v = part[p];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
        if (lane == 0) rw[w * IKS_PF_NP + p] = v;
    }
    __syncthreads();
    if (tid < IKS_PF_NP) {
        float a = 0.0f;
#pragma unroll
        for (int k = 0; k < IKS_NW; ++k) a += rw[k * IKS_PF_NP + tid];
        tot[tid] = a;
    }
    __syncthreads();

    const float inv_sqrt_d = rsqrtf((float) D);
    float rms[IKS_MAXS];
#pragma unroll
    for (int i = 0; i < IKS_MAXS; ++i) rms[i] = i < ns ? rsqrtf(tot[ikf_tri(i, i)] / (float) D + IKS_MIX_EPS) : 0.0f;
    float aw[IKS_MAXS][IKS_MAXQ];
    float ssq[IKS_MAXQ], mss[IKS_MAXQ];
#pragma unroll
    for (int j = 0; j < IKS_MAXQ; ++j) {
        mss[j] = tot[IKS_PF_MSG + j];
        float sc[IKS_MAXS];
        float mx = -INFINITY;
#pragma unroll
        for (int i = 0; i < IKS_MAXS; ++i) {
            sc[i] = i < ns ? tot[IKS_PF_DOT + i * IKS_MAXQ + j] * rms[i] * inv_sqrt_d : 0.0f;
            if (i < ns) mx = fmaxf(mx, sc[i]);
        }
        float den = 0.0f;
#pragma unroll
        for (int i = 0; i < IKS_MAXS; ++i) {
            if (i < ns) { sc[i] = expf(sc[i] - mx); den += sc[i]; }
        }
#pragma unroll
        for (int i = 0; i < IKS_MAXS; ++i) aw[i][j] = i < ns ? (sc[i] / den) * rms[i] : 0.0f;
        float sq = 0.0f;
#pragma unroll
        for (int i = 0; i < IKS_MAXS; ++i) {
#pragma unroll
            for (int kk = 0; kk < IKS_MAXS; ++kk) {
                if (i < ns && kk < ns) sq += aw[i][j] * aw[kk][j] * tot[i <= kk ? ikf_tri(i, kk) : ikf_tri(kk, i)];
            }
        }
        ssq[j] = sq;
    }

#pragma unroll
    for (int k = 0; k < KM4; ++k) {
        const int c4 = tid + IKS_NT * k;
        if (c4 < D4) {
            float4 a[IKS_MAXQ];
#pragma unroll
            for (int j = 0; j < IKS_MAXQ; ++j) {
                a[j] = z4;
#pragma unroll
                for (int i = 0; i < IKS_MAXS; ++i) {
                    a[j].x += aw[i][j] * sv[k][i].x; a[j].y += aw[i][j] * sv[k][i].y;
                    a[j].z += aw[i][j] * sv[k][i].z; a[j].w += aw[i][j] * sv[k][i].w;
                }
            }
#pragma unroll
            for (int j = 0; j < IKS_MAXQ; ++j) {
                if (j < nq) {
                    if (m.mo[j]) reinterpret_cast<float4 *>(m.mo[j])[c4] = a[j];
                    if (m.no[j]) {
                        const float r = rsqrtf(ssq[j] / (float) D + m.eps);
                        float4 y = make_float4(a[j].x * r, a[j].y * r, a[j].z * r, a[j].w * r);
                        if (m.nw[j]) {
                            const float4 nw = reinterpret_cast<const float4 *>(m.nw[j])[c4];
                            y.x *= nw.x; y.y *= nw.y; y.z *= nw.z; y.w *= nw.w;
                        }
                        ikf_pair_st4(m.no[j], c4, y);
                    }
                    if (m.pair[j]) {
                        const float r = rsqrtf(ssq[j] / (float) D + IKS_CTRL_EPS);
                        ikf_pair_st4(m.pair[j], c4, make_float4(a[j].x * r, a[j].y * r, a[j].z * r, a[j].w * r));
                        if (m.msg[j]) {
                            const float rm = rsqrtf(mss[j] / (float) D + IKS_CTRL_EPS);
                            const float4 mg = reinterpret_cast<const float4 *>(m.msg[j])[c4];
                            ikf_pair_st4(m.pair[j], D / 4 + c4, make_float4(mg.x * rm, mg.y * rm, mg.z * rm, mg.w * rm));
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 6. router (llama-graph.cpp build_moe_ffn, sigmoid gating). Route body: one block of 256 threads per token.
//    Expert e = thread e (E <= 256). K rounds of block argmax (value desc, index asc).
// ---------------------------------------------------------------------------------------------------------------
// Route of one token from its logits (global, complete). ids/w/gu_ptr/dn_ptr: this token's K-slot rows.
__device__ void ikf_route_core(const float * __restrict__ logits, const float * __restrict__ bias, int E, int K,
                               float wscale, int32_t * __restrict__ ids, float * __restrict__ w,
                               const uint8_t * gu, int64_t gue, const uint8_t * dn, int64_t dne,
                               const uint8_t ** __restrict__ gu_ptr, const uint8_t ** __restrict__ dn_ptr,
                               float * s_bv, int * s_bi, float * s_pe, int * s_id) {
    const int tid = threadIdx.x, lane = tid & 31, wv = tid >> 5;
    float pe = 0.0f, sel = -INFINITY;
    if (tid < E) {
        pe  = 1.0f / (1.0f + expf(-logits[tid]));                  // sigmoid gating; probs are the weights
        sel = pe + (bias ? bias[tid] : 0.0f);                       // bias only for the selection
    }

    for (int s = 0; s < K; ++s) {
        float bv = sel;
        int   bi = tid < E ? tid : 0x7fffffff;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv, o, 32);
            const int   oi = __shfl_xor(bi, o, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_bv[wv] = bv; s_bi[wv] = bi; }
        __syncthreads();
        float cv = s_bv[0];
        int   ci = s_bi[0];
        for (int i = 1; i < IKS_NW; ++i) {
            if (s_bv[i] > cv || (s_bv[i] == cv && s_bi[i] < ci)) { cv = s_bv[i]; ci = s_bi[i]; }
        }
        if (tid == ci) {
            s_pe[s] = pe;          // unbiased probability of the selected expert
            s_id[s] = ci;
            sel = -INFINITY;
        }
        __syncthreads();
    }

    if (tid < K) {
        float sum = 0.0f;
        for (int s = 0; s < K; ++s) sum += s_pe[s];
        const int32_t id = s_id[tid];
        ids[tid]   = id;
        w[tid]     = s_pe[tid] / (sum + 1e-20f) * wscale;   // expert_weights_norm_eps 1e-20
        gu_ptr[tid] = gu + (int64_t) id * gue;
        dn_ptr[tid] = dn + (int64_t) id * dne;
    }
}
// body of ikf_route_k (ik-small.cu wrapper): vb.x = token t (one block per token).
struct ikf_route_args { const float * logits; const float * bias; int E; int K; float wscale; int32_t * ids; float * w;
                        const uint8_t * gu; int64_t gue; const uint8_t * dn; int64_t dne;
                        const uint8_t ** gu_ptr; const uint8_t ** dn_ptr; };
struct ikf_route_lds { float s_bv[IKS_NW]; int s_bi[IKS_NW]; float s_pe[IKS_MAXK]; int s_id[IKS_MAXK]; };
__device__ __forceinline__ void ikf_route_body(const ikf_route_args & a, const rfp_vb & vb, ikf_route_lds & s) {
    const int t = vb.x;
    ikf_route_core(a.logits + (size_t) t * a.E, a.bias, a.E, a.K, a.wscale, a.ids + (size_t) t * a.K,
                   a.w + (size_t) t * a.K, a.gu, a.gue, a.dn, a.dne, a.gu_ptr + (size_t) t * a.K, a.dn_ptr + (size_t) t * a.K,
                   s.s_bv, s.s_bi, s.s_pe, s.s_id);
}

// Route of one token by one wave (E <= 32 * IKS_RT_EU, K <= IKS_MAXK). Same selection and weights as ikf_route_body:
// sigmoid probabilities, bias for selection only, K rounds of argmax (value desc, index asc), weights p / (sum + 1e-20)
// * wscale with the sum taken in selection order. No block barriers: the other waves of the block have returned.
__device__ __forceinline__ void ikf_route_wave(const float * __restrict__ logits, const float * __restrict__ bias, int E,
                                               int K, float wscale, int32_t * __restrict__ ids, float * __restrict__ w,
                                               const uint8_t * gu, int64_t gue, const uint8_t * dn, int64_t dne,
                                               const uint8_t ** __restrict__ gu_ptr, const uint8_t ** __restrict__ dn_ptr,
                                               int lane) {
    float pe[IKS_RT_EU], sel[IKS_RT_EU];
    int ix[IKS_RT_EU];
#pragma unroll
    for (int u = 0; u < IKS_RT_EU; ++u) {
        const int e = lane + 32 * u;
        ix[u] = e < E ? e : 0x7fffffff;
        pe[u] = 0.0f;
        sel[u] = -INFINITY;
        if (e < E) {
            pe[u]  = 1.0f / (1.0f + expf(-logits[e]));
            sel[u] = pe[u] + (bias ? bias[e] : 0.0f);
        }
    }
    float spe[IKS_MAXK];
    int   sid[IKS_MAXK];
#pragma unroll
    for (int s = 0; s < IKS_MAXK; ++s) {
        spe[s] = 0.0f;
        sid[s] = 0;
        if (s < K) {
            float bv = -INFINITY, bp = 0.0f;
            int bi = 0x7fffffff;
#pragma unroll
            for (int u = 0; u < IKS_RT_EU; ++u) {
                if (sel[u] > bv || (sel[u] == bv && ix[u] < bi)) { bv = sel[u]; bi = ix[u]; bp = pe[u]; }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor(bv, o, 32);
                const int   oi = __shfl_xor(bi, o, 32);
                const float op = __shfl_xor(bp, o, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
            }
            spe[s] = bp;
            sid[s] = bi;
#pragma unroll
            for (int u = 0; u < IKS_RT_EU; ++u) {
                if (ix[u] == bi) sel[u] = -INFINITY;
            }
        }
    }
    if (lane == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < IKS_MAXK; ++s) {
            if (s < K) sum += spe[s];
        }
#pragma unroll
        for (int s = 0; s < IKS_MAXK; ++s) {
            if (s < K) {
                ids[s]    = sid[s];
                w[s]      = spe[s] / (sum + 1e-20f) * wscale;   // expert_weights_norm_eps 1e-20
                gu_ptr[s] = gu + (int64_t) sid[s] * gue;
                dn_ptr[s] = dn + (int64_t) sid[s] * dne;
            }
        }
    }
}

// Packed route: the same selection as ikf_route_wave, with one 64-bit key per expert, key = ord(sel) << 32 | (~e). The max
// key is the largest selection value, ties to the smallest index (as ikf_route_wave). Each round is one 64-bit butterfly
// (10 shuffles) instead of 15, and the probability of the winner comes from its owner lane (e & 31). Bit-identical ids,
// probabilities and weights (the weight sum is taken over the K selected probabilities in selection order, as before).
__device__ __forceinline__ unsigned int ikf_ord_f32(float f) {
    const unsigned int u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ void ikf_route_wave_packed(const float * __restrict__ logits, const float * __restrict__ bias, int E,
                                                      int K, float wscale, int32_t * __restrict__ ids, float * __restrict__ w,
                                                      const uint8_t * gu, int64_t gue, const uint8_t * dn, int64_t dne,
                                                      const uint8_t ** __restrict__ gu_ptr, const uint8_t ** __restrict__ dn_ptr,
                                                      int lane) {
    float pe[IKS_RT_EU];
    unsigned long long key[IKS_RT_EU];
#pragma unroll
    for (int u = 0; u < IKS_RT_EU; ++u) {
        const int e = lane + 32 * u;
        pe[u] = 0.0f;
        key[u] = 0ull;
        if (e < E) {
            pe[u] = 1.0f / (1.0f + expf(-logits[e]));                 // same expression as ikf_route_wave
            const float sel = pe[u] + (bias ? bias[e] : 0.0f);
            key[u] = ((unsigned long long) ikf_ord_f32(sel) << 32) | (unsigned long long) (0xFFFFFFFFu - (unsigned int) e);
        }
    }
    float spe[IKS_MAXK];
    int   sid[IKS_MAXK];
#pragma unroll
    for (int s = 0; s < IKS_MAXK; ++s) {
        spe[s] = 0.0f;
        sid[s] = 0;
        if (s < K) {
            unsigned long long best = 0ull;
#pragma unroll
            for (int u = 0; u < IKS_RT_EU; ++u) best = best > key[u] ? best : key[u];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const unsigned int lo = __shfl_xor((unsigned int) (best & 0xFFFFFFFFu), o, 32);
                const unsigned int hi = __shfl_xor((unsigned int) (best >> 32), o, 32);
                const unsigned long long ov = ((unsigned long long) hi << 32) | (unsigned long long) lo;
                if (ov > best) best = ov;
            }
            const int e = (int) (0xFFFFFFFFu - (unsigned int) (best & 0xFFFFFFFFu));
            float pc = 0.0f;
#pragma unroll
            for (int u = 0; u < IKS_RT_EU; ++u) {
                if ((e >> 5) == u) pc = pe[u];
            }
            spe[s] = __shfl(pc, e & 31, 32);                           // owner lane of expert e holds its probability
            sid[s] = e;
#pragma unroll
            for (int u = 0; u < IKS_RT_EU; ++u) {
                if (lane + 32 * u == e) key[u] = 0ull;
            }
        }
    }
    if (lane == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < IKS_MAXK; ++s) {
            if (s < K) sum += spe[s];
        }
#pragma unroll
        for (int s = 0; s < IKS_MAXK; ++s) {
            if (s < K) {
                ids[s]    = sid[s];
                w[s]      = spe[s] / (sum + 1e-20f) * wscale;
                gu_ptr[s] = gu + (int64_t) sid[s] * gue;
                dn_ptr[s] = dn + (int64_t) sid[s] * dne;
            }
        }
    }
}

// Router gemv + route. logits[t][e] = gate[e] . x[t] (F32 gate [E][D]); grid (E / 8, T), block 256: warp w of block
// bx is expert 8*bx + w. Loads are batched (IKS_RT_B float4 per lane in flight; the old loop serialized one global
// round trip per iteration). The last-arriving block of token t routes it with wave 0 (ikf_route_wave).
__device__ unsigned int ikf_rt_ctr[IKF_MAX_CHUNK];
// body of ikf_router_k (ik-small.cu wrapper): vb.x = expert group (warp w of the block = expert 8*vb.x + w),
// vb.y = token t. The last-arriving block of token t routes it (ikf_route_wave).
struct ikf_router_args { const float * x; const float * gate; float * logits; const float * bias; int E; int K;
                         float wscale; int32_t * ids; float * w; const uint8_t * gu; int64_t gue; const uint8_t * dn;
                         int64_t dne; const uint8_t ** gu_ptr; const uint8_t ** dn_ptr; int D; };
struct ikf_router_lds { int s_last; };
__device__ __forceinline__ void ikf_router_body(const ikf_router_args & a, const rfp_vb & vb, ikf_router_lds & s) {
    const float * x = a.x;
    const float * gate = a.gate;
    float * logits = a.logits;
    const float * bias = a.bias;
    const int E = a.E, K = a.K;
    const float wscale = a.wscale;
    int32_t * ids = a.ids;
    float * w = a.w;
    const uint8_t * gu = a.gu;
    const int64_t gue = a.gue;
    const uint8_t * dn = a.dn;
    const int64_t dne = a.dne;
    const uint8_t ** gu_ptr = a.gu_ptr;
    const uint8_t ** dn_ptr = a.dn_ptr;
    const int D = a.D;
    int & s_last = s.s_last;
    const int t = vb.y, tid = threadIdx.x, lane = tid & 31, wv = tid >> 5;
    const int e = vb.x * IKS_NW + wv;
    const int D4 = D >> 2;
    const float4 * x4 = reinterpret_cast<const float4 *>(x + (size_t) t * D);
    const float4 * g4 = reinterpret_cast<const float4 *>(gate + (size_t) e * D);
    float acc = 0.0f;
    for (int d0 = 0; d0 < D4; d0 += 32 * IKS_RT_B) {
        float4 xv[IKS_RT_B], gv[IKS_RT_B];
#pragma unroll
        for (int u = 0; u < IKS_RT_B; ++u) {
            const int d4 = d0 + lane + 32 * u;
            xv[u] = make_float4(0.f, 0.f, 0.f, 0.f);
            gv[u] = xv[u];
            if (d4 < D4) { xv[u] = x4[d4]; gv[u] = g4[d4]; }
        }
#pragma unroll
        for (int u = 0; u < IKS_RT_B; ++u) acc += ikf_dot4(xv[u], gv[u]);
    }
    acc = ikf_wsum(acc);
    if (lane == 0) logits[(size_t) t * E + e] = acc;

    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const unsigned int prev = atomicAdd(&ikf_rt_ctr[t], 1u);
        s_last = (prev + 1u == vb.gx) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    if (wv != 0) return;

    ikf_route_wave(logits + (size_t) t * E, bias, E, K, wscale, ids + (size_t) t * K, w + (size_t) t * K, gu, gue, dn,
                   dne, gu_ptr + (size_t) t * K, dn_ptr + (size_t) t * K, lane);
    if (tid == 0) ikf_rt_ctr[t] = 0u;
}

// One wave per block (32 threads): expert e = vb.x, token t = vb.y, grid (E, T). Same lane mapping and reduction order as
// ikf_router_body (one expert row per wave), so logits and routes are bit-identical; the grid is E*T blocks instead of
// E/8*T, so the gate read spreads over all CUs. The last-arriving block of a token routes it (ikf_route_wave).
// Production (graph) path only: the runner keeps ikf_router_body (its recorded dispatch is unchanged).
struct ikf_router1_lds { int s_last; };
__device__ __forceinline__ void ikf_router1_body(const ikf_router_args & a, const rfp_vb & vb, ikf_router1_lds & s) {
    const float * x = a.x;
    const float * gate = a.gate;
    float * logits = a.logits;
    const float * bias = a.bias;
    const int E = a.E, K = a.K;
    const int D = a.D;
    int & s_last = s.s_last;
    const int t = vb.y, e = vb.x, lane = threadIdx.x;   // blockDim.x == 32
    const int D4 = D >> 2;
    const float4 * x4 = reinterpret_cast<const float4 *>(x + (size_t) t * D);
    const float4 * g4 = reinterpret_cast<const float4 *>(gate + (size_t) e * D);
    float acc = 0.0f;
    for (int d0 = 0; d0 < D4; d0 += 32 * IKS_RT_B) {
        float4 xv[IKS_RT_B], gv[IKS_RT_B];
#pragma unroll
        for (int u = 0; u < IKS_RT_B; ++u) {
            const int d4 = d0 + lane + 32 * u;
            xv[u] = make_float4(0.f, 0.f, 0.f, 0.f);
            gv[u] = xv[u];
            if (d4 < D4) { xv[u] = x4[d4]; gv[u] = g4[d4]; }
        }
#pragma unroll
        for (int u = 0; u < IKS_RT_B; ++u) acc += ikf_dot4(xv[u], gv[u]);
    }
    acc = ikf_wsum(acc);
    if (lane == 0) logits[(size_t) t * E + e] = acc;

    __syncthreads();
    if (lane == 0) {
        __threadfence();
        const unsigned int prev = atomicAdd(&ikf_rt_ctr[t], 1u);
        s_last = (prev + 1u == vb.gx) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    ikf_route_wave_packed(logits + (size_t) t * E, bias, E, K, a.wscale, a.ids + (size_t) t * K, a.w + (size_t) t * K, a.gu,
                          a.gue, a.dn, a.dne, a.gu_ptr + (size_t) t * K, a.dn_ptr + (size_t) t * K, lane);
    if (lane == 0) ikf_rt_ctr[t] = 0u;
}

// ---------------------------------------------------------------------------------------------------------------
// 7. final softcap (inkling2.cpp build_output: cap * tanh(x / cap), in place)
// ---------------------------------------------------------------------------------------------------------------
// body of ikf_softcap_k (ik-small.cu wrapper): vb.x * IKS_NT + tid = element i, vb.y = row.
struct ikf_softcap_args { float * x; int n; int ld; float cap; };
struct ikf_softcap_lds { };
__device__ __forceinline__ void ikf_softcap_body(const ikf_softcap_args & a, const rfp_vb & vb, ikf_softcap_lds & s) {
    float * x = a.x;
    const int n = a.n, ld = a.ld;
    const float cap = a.cap;
    const int i = vb.x * IKS_NT + threadIdx.x;
    if (i >= n) return;
    float * r = x + (size_t) vb.y * ld;
    r[i] = cap * tanhf(r[i] / cap);
}

// ---------------------------------------------------------------------------------------------------------------
// 4b. ml8_4 KV quantize (attn_prep, kv_fmt IKF_KV_ML8_4). Port of k_set_rows_turbo4_fp8_bs256
//     (ggml/src/ggml-cuda/set-rows.cu ~1195-1290), generalized to SC fp16 scales per 256-element block (kv_sc, inkling-fast.h):
//     one 256-element block per block of 256 threads. The block is split into SC groups of 256/SC elements (SC = 2: one
//     group per 128-value kv head); each group gets its own scale = fp16(max|x|) over the group.
//     idx = nearest LUT entry (strict <, first index wins) of |x|/scale_eff with LUT = e4m3 decode of the 16 bytes;
//     sign = x<0. Nibble packing: byte IDX+j/2 = idx[2p] | idx[2p+1]<<4. Sign bits: byte SGN+j/8, bit j%8.
//     Layout (ikf_ml8_layout<SC>): [SC fp16 scales | 128 B idx | 32 B signs], BLK = 2*SC + 160 bytes.
//     The warp shuffles/ballot of the reference are replaced by LDS, same bits. SC = 1 reproduces the 162-B block exactly.
//     grid (2*nb, T), nb = C/256 (C = n_head_kv*hd): blockIdx.x < nb -> K blocks, else V blocks.
//     Destination: row slot (pos % cap for SWA, pos otherwise), block bl at byte (slot*nb + bl)*BLK.
// ---------------------------------------------------------------------------------------------------------------
static __device__ __forceinline__ float ikf_e4m3_f32(uint8_t b) {
    const int   e = (b >> 3) & 0xF;
    const int   m = b & 0x7;
    const float v = e == 0 ? (1.0f / 64.0f) * (m / 8.0f) : ldexpf(1.0f + m / 8.0f, e - 7);
    return (b & 0x80) ? -v : v;
}
// body of ikf_kv_quant_k<SC> (ik-small.cu wrapper): vb.x = block of (K or V) row, vb.y = token t.
struct ikf_kv_quant_args { const float * kv_tmp; const int32_t * pos; const uint8_t * lut_k; const uint8_t * lut_v;
                           uint8_t * kc; uint8_t * vc; int C; int cap; int is_swa; const int32_t * ms;
                           int c1; uint8_t * kc_hi; uint8_t * vc_hi; int cap_hi; };   // KV spill: c1 > 0 (full layers)
template <int SC>
struct ikf_kv_quant_lds {
    float    lut[16];
    float    x[256];
    float    red[256];
    uint8_t  idx[256];
    uint8_t  sg[256];
    uint16_t hbits[SC];
};
template <int SC>
__device__ __forceinline__ void ikf_kv_quant_body(const ikf_kv_quant_args & a, const rfp_vb & vb, ikf_kv_quant_lds<SC> & s) {
    using L = ikf_ml8_layout<SC>;
    constexpr int G = 256 / SC;                 // elements per scale group (128 for SC = 2, 256 for SC = 1)
    const int C = a.C, cap = a.cap, is_swa = a.is_swa;
    const float * kv_tmp = a.kv_tmp;
    const int32_t * pos = a.pos;
    const uint8_t * lut_k = a.lut_k;
    const uint8_t * lut_v = a.lut_v;
    uint8_t * kc = a.kc;
    uint8_t * vc = a.vc;
    const int32_t * ms = a.ms;
    float * lut = s.lut;
    float * x = s.x;
    float * red = s.red;
    uint8_t * idx = s.idx;
    uint8_t * sg = s.sg;
    uint16_t * hbits = s.hbits;
    const int j  = threadIdx.x;
    const int jg = j % G;                       // position within the scale group
    const int gr = j / G;                       // scale group of this element
    const int nb = C / 256;
    const int which = vb.x / nb;          // 0 K, 1 V
    const int bl    = vb.x % nb;          // block within the row (2 heads each)
    const int t     = vb.y;

    if (j < 16) lut[j] = ikf_e4m3_f32((which ? lut_v : lut_k)[j]);
    x[j]   = kv_tmp[(size_t) t * 2 * C + (size_t) which * C + bl * 256 + j];
    red[j] = fabsf(x[j]);
    __syncthreads();
    for (int s = G / 2; s > 0; s >>= 1) {       // tree max within each group (jg + s stays inside the group)
        if (jg < s) red[j] = fmaxf(red[j], red[j + s]);
        __syncthreads();
    }
    if (jg == 0) {
        const __half h = __float2half(red[j]);  // group leader holds the group max
        __builtin_memcpy(&hbits[gr], &h, sizeof(uint16_t));
    }
    __syncthreads();
    __half sh;
    __builtin_memcpy(&sh, &hbits[gr], sizeof(uint16_t));
    const float scale_eff = __half2float(sh);
    const float inv = scale_eff > 0.0f ? 1.0f / scale_eff : 0.0f;

    const float v   = x[j];
    const float mag = fabsf(v) * inv;
    int   best = 0;
    float berr = fabsf(mag - lut[0]);
    for (int k = 1; k < 16; ++k) {
        const float e = fabsf(mag - lut[k]);
        if (e < berr) { best = k; berr = e; }
    }
    idx[j] = (uint8_t) best;
    sg[j]  = v < 0.0f ? 1 : 0;
    __syncthreads();

    // KV spill: full-layer rows p >= c1 go to the hi buffers (per-seq stride cap_hi, pre-biased pointers); c1 = 0: as before
    const int pp = pos[t];
    const bool hi = !is_swa && a.c1 > 0 && pp >= a.c1;
    const size_t slot = hi ? (ms ? (size_t) ms[t] * a.cap_hi : 0) + (size_t) pp
                           : (ms ? (size_t) ms[t] * cap : 0) + (is_swa ? (size_t) (pp % cap) : (size_t) pp);
    uint8_t * blk = (hi ? (which ? a.vc_hi : a.kc_hi) : (which ? vc : kc)) + (slot * nb + bl) * L::BLK;
    if (jg == 0) {
        blk[2 * gr]     = (uint8_t) (hbits[gr] & 0xFF);
        blk[2 * gr + 1] = (uint8_t) (hbits[gr] >> 8);
    }
    if (j < 128) blk[L::IDX + j] = (uint8_t) (idx[2 * j] | (idx[2 * j + 1] << 4));
    if (j < 32) {
        uint8_t b = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) b |= (uint8_t) (sg[8 * j + i] << i);
        blk[L::SGN + j] = b;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 8. situ for large batches (W14): same math as ikf_situ_k (ik-engine-misc.cu) on float4 lanes: grid (F/4 / 256, rows),
//    one row per blockIdx.y, no 64-bit division. h = (act * u) * w[row], act = beta*tanh(g/beta)*sigmoid(g).
// ---------------------------------------------------------------------------------------------------------------
// body of ikf_situ_pf_k (ik-small.cu wrapper): vb.x * IKS_NT + tid = float4 index q, vb.y = row r.
struct ikf_situ_pf_args { const float * gu; const float * w; float * h; int F4; int F; float beta; float lb; };
struct ikf_situ_pf_lds { };
__device__ __forceinline__ void ikf_situ_pf_body(const ikf_situ_pf_args & a, const rfp_vb & vb, ikf_situ_pf_lds & s) {
    const float * gu = a.gu;
    const float * w = a.w;
    float * h = a.h;
    const int F4 = a.F4, F = a.F;
    const float beta = a.beta, lb = a.lb;
    const int r = vb.y, q = vb.x * IKS_NT + threadIdx.x;
    if (q >= F4) return;
    const float4 g = reinterpret_cast<const float4 *>(gu + (size_t) r * 2 * F)[q];
    float4 u = reinterpret_cast<const float4 *>(gu + (size_t) r * 2 * F + F)[q];
    const float wr = w[r];
    float4 o;
    const float ga[4] = {g.x, g.y, g.z, g.w};
    float ua[4] = {u.x, u.y, u.z, u.w};
    float oa[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float act = beta * tanhf(ga[e] / beta) * (1.0f / (1.0f + expf(-ga[e])));
        if (lb > 0.0f) ua[e] = lb * tanhf(ua[e] / lb);
        oa[e] = act * ua[e] * wr;
    }
    o.x = oa[0]; o.y = oa[1]; o.z = oa[2]; o.w = oa[3];
    reinterpret_cast<float4 *>(h + (size_t) r * F)[q] = o;
}

}  // namespace
