// ik-small.cu -- small fused Inkling-2 ops for the dedicated fast path (gfx1201, RDNA4, HIP wave32).
// Agent A3 of FAST_PATH_PLAN. Contract: inkling-fast.h section 2.
// W5 (fast path, FP-W5): mix core rewritten (register-resident states, reduce-scatter reductions); fused entry points
// ikf_mix_pair, ikf_post_mix, ikf_router, ikf_ctrl_blend3 (see inkling-fast.h).
//
// Math is transcribed from (see reports/FP-A3.txt for file:line evidence):
//   src/models/inkling2.cpp        graph::mix, convolve, control, clip, build_layer, build_output
//   src/models/inkling2-loop.cpp   loop messages (mix over the bank with the msg queries)
//   src/llama-graph.cpp            build_moe_ffn (router: sigmoid, bias for selection only, norm, scale)
//   ggml/src/ggml-cpu/ops.cpp      ggml_compute_forward_ssm_conv_f32 (out[t] = sum_k x[t+k] * w[k])
//
// Conventions used here (all verified against the graph, see the report):
//   - conv_state: per channel, L-1 history values contiguous, index = ch*(L-1) + k, k=0 oldest. This is the ggml
//     layout ne = [L-1, n_sconv_channels] (NOT [L-1][n_sconv] row-major).
//   - conv weight: [channels][L] with tap k at w[ch*L + k]; the tap k multiplies x[t-(L-1-k)] (k=L-1 is the current token).
//   - dynamic taps: dyn[t][head][lag] at dyn[t*(n_head_kv*L) + head*L + lag], multiplies x[t-lag] for channel c of head
//     c / hd.
//   - bf16 for the KV cache, round to nearest even.
//
// Grids: every op runs many blocks at small T (decode T=1, verify T<=16).
//   - Element-wise parts: blockIdx.x = channel slice (256 channels), blockIdx.y = token.
//   - D-wide reductions (RMS, dots): each slice block recomputes the full reduction redundantly (L2-resident
//     reads) and writes only its own slice. No cross-block sync for these.
//   - Per-head ops (attn_prep): blockIdx.x = role (q/r head or k/v head), blockIdx.y = token.
//   - Conv-state history updates: a last-block-done counter per channel slice (post_conv) or per kv head
//     (attn_prep). The last block of a slice writes that slice's new history. Counters are __device__ globals reset
//     by the last block. Launches that write the same state buffer must be ordered on one stream (they are in a
//     hipGraph).
//   - ikf_post_mix (T=1): slice blocks do the post conv of their channels and the per-channel mix partial sums, then a
//     grid barrier (spin, co-residency checked on the host) and each block writes its own mixed channels. ikf_mix_k at
//     T>=2: two kernels (partials per slice, then outputs). ikf_router: one block row per 8 experts, the last block of a
//     token routes it with wave 0.

#include "inkling-fast.h"
#include "ik-kstamp.cuh"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ik-small-body.cuh"
#include "../rdna4-fast/rfp-prog.h"
#include "../rdna4-fast/rfp.h"
#include "ik-ops.h"

// runner program recording (rdna4-fast/rfp-prog.h): emit a phase instead of launching while a recording is active.
// Every phase passes the device ranges it reads and writes (rfp_rw): the recorder elides the barrier between phases
// that do not conflict. Read-only parameters (weights, norm / conv / clip weights, LUTs, rel_bias, pos and ms tables of
// the step) are not listed: no phase writes them.
template <class A> static inline void ik_rec(int op, dim3 g, const A & a, size_t lds, const rfp_rw & rw) {
    rfp_rec_emit_rw(op, g.x, g.y, g.z, &a, sizeof(A), lds, rw);
}
#define IK_REC rfp_rec_active()

// Multi-sequence tables (ms, IKF_MS_T): sequence q keeps its conv history at conv_state + q*conv_seq and its KV rows at
// cache rows [q*cap, (q+1)*cap). Every access of a visit lies inside one stride, so two accesses of one visit conflict
// iff their offsets inside the stride overlap, for whatever sequences they use. The ranges below are the sequence-0
// image (conv_state / k_cache themselves), which has the same in-stride offsets: conflicts are detected exactly, and
// no op needs the sequence values (they are device data at record time).
// mix (ikf_mix_in, T tokens of [T][D] rows): states, queries and messages are read, mixed / normed / pair rows written
static void ik_mix_reads(rfp_rw & rw, const ikf_mix_in & b, int T) {
    for (int i = 0; i < b.ns; ++i) rw.rn(b.s[i], (size_t) T * b.D);
    for (int j = 0; j < b.nq; ++j) {
        rw.rn(b.q[j], (size_t) b.D);
        if (b.msg[j]) rw.rn(b.msg[j], (size_t) T * b.D);
    }
}
static void ik_mix_writes(rfp_rw & rw, const ikf_mix_in & b, int T) {
    for (int j = 0; j < b.nq; ++j) {
        if (b.mo[j])   rw.wn(b.mo[j], (size_t) T * b.D);
        if (b.no[j])   rw.wn(b.no[j], (size_t) T * b.D);
        if (b.pair[j]) rw.wn(b.pair[j], (size_t) T * 2 * b.D);
    }
}
// controller blend over n = rows * D elements (cur, msg, gain, forget read; out / normed optional writes)
static void ik_blend_rw(rfp_rw & rw, const float * cur, const float * msg, const float * gain, const float * forget,
                        float * out, float * normed, size_t n) {
    rw.rn(cur, n).rn(msg, n).rn(gain, n).rn(forget, n);
    if (out) rw.wn(out, n);
    if (normed) rw.wn(normed, n);
}

__global__ void __launch_bounds__(IKS_NT) ikf_mix_k(const ikf_mix_in base) {
    __shared__ ikf_mix_lds s;
    ikf_mix_body(base, rfp_vb_hw(), s);
}

__global__ void __launch_bounds__(IKS_NT) ikf_loop_msg_k(const ikf_msg_p p) {
    __shared__ ikf_loop_msg_lds s;
    ikf_loop_msg_body(p, rfp_vb_hw(), s);
}

__global__ void __launch_bounds__(IKS_NT) ikf_ctrl_pair_k(const float * __restrict__ cur, const float * __restrict__ msg,
                                                          float * __restrict__ pair, int D) {
    __shared__ ikf_ctrl_pair_lds s;
    const ikf_ctrl_pair_args a = {cur, msg, pair, D};
    ikf_ctrl_pair_body(a, rfp_vb_hw(), s);
}

__global__ void __launch_bounds__(IKS_NT)
ikf_ctrl_blend_k(const float * __restrict__ cur, const float * __restrict__ msg, const float * __restrict__ gain,
                 const float * __restrict__ forget, float * __restrict__ out, const float * __restrict__ norm_w,
                 float * __restrict__ normed, float eps, int D) {
    __shared__ ikf_ctrl_blend_lds s;
    const ikf_ctrl_blend_args a = {cur, msg, gain, forget, out, norm_w, normed, eps, D};
    ikf_ctrl_blend_body(a, rfp_vb_hw(), s);
}

__global__ void __launch_bounds__(IKS_NT)
ikf_ctrl_blend3_k(const float * __restrict__ cur, const float * __restrict__ msg, const float * __restrict__ gain,
                  const float * __restrict__ forget, float * __restrict__ out, const float * __restrict__ nw0,
                  const float * __restrict__ nw1, const float * __restrict__ nw2, float * __restrict__ normed,
                  float eps, int T, int D) {
    __shared__ ikf_ctrl_blend3_lds s;
    const ikf_ctrl_blend3_args a = {cur, msg, gain, forget, out, nw0, nw1, nw2, normed, eps, T, D};
    ikf_ctrl_blend3_body(a, rfp_vb_hw(), s);
}

template <int KQ, bool PRE = false>
__global__ void __launch_bounds__(IKS_NT)
ikf_ctrl_blend_pf_k(const float * __restrict__ cur, const float * __restrict__ msg, const float * __restrict__ gain,
                    const float * __restrict__ forget, float * __restrict__ out, const float * __restrict__ nw0,
                    const float * __restrict__ nw1, const float * __restrict__ nw2, float * __restrict__ normed,
                    float eps, int D, int rows_per_j) {
    IKF_KST_GUARD(IKF_KST_CTRL_BLEND_PF);
    __shared__ ikf_ctrl_blend_pf_lds s;
    const ikf_ctrl_blend_pf_args a = {cur, msg, gain, forget, out, nw0, nw1, nw2, normed, eps, D, rows_per_j};
    ikf_ctrl_blend_pf_body<KQ, PRE>(a, rfp_vb_hw(), s);
}

__global__ void __launch_bounds__(IKS_NT) ikf_attn_prep_k(const ikf_attn_prep_args a) {
    if ((int) blockIdx.x >= a.n_head + a.n_head_kv) return;   // IKF_GRID_PAD padding block
    __shared__ ikf_attn_prep_lds s;
    ikf_attn_prep_body(a, rfp_vb_hw(), s);
}

__global__ void __launch_bounds__(IKS_NT) ikf_attn_prep_fq_k(const ikf_attn_prep_args a) {
    IKF_KST_GUARD(IKF_KST_ATTN_PREP_FQ);
    if ((int) blockIdx.x >= a.n_head + a.n_head_kv) return;   // IKF_GRID_PAD padding block
    __shared__ ikf_attn_prep_lds s;
    ikf_attn_prep_fq_body(a, rfp_vb_hw(), s);
}

// Host switches. IKF_KVQ_FUSE (default 1): ml8_4 kv_sc 2 quantize fused into the decode attention prep kernel.
// IKF_ROUTER_OLD=1: old 8-wave router kernel. The ikf_test_* setters override the env (benchmarks only; -1 = env).
static int g_kvq_fuse_ov = -1, g_router_old_ov = -1, g_pm1blk_ov = -1;
extern "C" void ikf_test_set_pm1blk(int v) { g_pm1blk_ov = v; }
// IKF_PM_1BLK=1: post_mix (one launch, one block per token, no spin barrier; same arithmetic as the 9-block kernel) and
// ctrl_blend (one block per row, ikf_ctrl_blend_pf_k: norm reduced in one block, row read once). Default 0.
static bool ikf_pm1blk_on() {
    if (g_pm1blk_ov >= 0) return g_pm1blk_ov != 0;
    static const bool v = [] { const char * e = getenv("IKF_PM_1BLK"); return e && atoi(e) != 0; }();
    return v;
}
// IKF_FUSE=1, T <= 4 (decode): ikf_post_mix_fast_k (one 1024-thread workgroup, no grid barrier). Unset = unchanged.
static bool ikf_fuse_small_on(int T) {
    static const bool v = [] { const char * e = getenv("IKF_FUSE"); return e && atoi(e) == 1; }();
    return v && T <= 4;
}
extern "C" void ikf_test_set_kvq_fuse(int v) { g_kvq_fuse_ov = v; }
extern "C" void ikf_test_set_router_old(int v) { g_router_old_ov = v; }
static bool ikf_kvq_fuse_on() {
    if (g_kvq_fuse_ov >= 0) return g_kvq_fuse_ov != 0;
    static const bool v = [] { const char * e = getenv("IKF_KVQ_FUSE"); return e ? atoi(e) != 0 : true; }();
    return v;
}

__global__ void __launch_bounds__(IKS_NT) ikf_attn_prep_pf_k(const ikf_attn_prep_args a, int T) {
    __shared__ ikf_attn_prep_pf_lds s;
    const ikf_attn_prep_pf_args pa = {a, T};
    ikf_attn_prep_pf_body(pa, rfp_vb_hw(), s);
}

__global__ void __launch_bounds__(IKS_NT) ikf_post_conv_k(const ikf_pc_p a) {
    __shared__ ikf_post_conv_lds s;
    ikf_post_conv_body(a, rfp_vb_hw(), s);
}

// Single block per token: the A bodies of every channel slice, then the B bodies (the same partial sums in the same
// order as the spin version, which reads all slices after its grid barrier).
__global__ void __launch_bounds__(IKS_NT) ikf_post_mix_1blk_k(const ikf_pm_p a, int nsl, int T) {
    __shared__ ikf_post_mix_a_lds sa;
    __shared__ ikf_post_mix_b_lds sb;
    for (int t = 0; t < T; ++t) {
        for (int cb = 0; cb < nsl; ++cb) {
            const rfp_vb vb = { cb, t, 0, nsl, T, 1 };
            ikf_post_mix_a_body(a, vb, sa);
        }
    }
    __syncthreads();
    for (int t = 0; t < T; ++t) {
        for (int cb = 0; cb < nsl; ++cb) {
            const rfp_vb vb = { cb, t, 0, nsl, T, 1 };
            ikf_post_mix_b_body(a, vb, sb);
        }
    }
}

// Off-by-default grid-barrier spins (IKF_PM_ONE, IKF_CTRL_FUSED=1) are bounded: a wait longer than IKF_SPIN_TICKS (2 s, wall_clock64
// at 100 MHz) ends and is counted in ikf_spin_timeouts; the block then runs on with whatever partials it has, so the kernel
// always returns. The count is not read by the host yet.
#define IKF_SPIN_TICKS 200000000ull
__device__ unsigned int ikf_spin_timeouts;

__global__ void __launch_bounds__(IKS_NT) ikf_post_mix_k(const ikf_pm_p a) {
    IKF_KST_GUARD(IKF_KST_POST_MIX);
    // Two bodies with the spin barrier between them (spin-waits are not allowed inside a body).
    __shared__ ikf_post_mix_a_lds sa;
    __shared__ ikf_post_mix_b_lds sb;
    const rfp_vb vb = rfp_vb_hw();
    ikf_post_mix_a_body(a, vb, sa);
    // grid barrier: all blocks of the grid have published their partials (ikf_pm_coresident checks co-residency)
    if (threadIdx.x == 0) {
        __hip_atomic_fetch_add(&ikf_pm_arr, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        const unsigned long long t0 = (unsigned long long) wall_clock64();
        while (__hip_atomic_load(&ikf_pm_arr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < (unsigned int) (vb.gx * vb.gy)) {
            if ((unsigned long long) wall_clock64() - t0 > IKF_SPIN_TICKS) {
                __hip_atomic_fetch_add(&ikf_spin_timeouts, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __threadfence();
    ikf_post_mix_b_body(a, vb, sb);
}

// T > IKS_PF_MIN_T post mix in two launches (the kernel boundary is the grid barrier): no spin, no co-residency
// requirement. Body A and body B of ikf_post_mix_k, one block per (slice, token) as in ikf_post_mix_k.
__global__ void __launch_bounds__(IKS_NT) ikf_post_mix_sa_k(const ikf_pm_p a) {
    IKF_KST_GUARD(IKF_KST_POST_MIX_SA);
    __shared__ ikf_post_mix_a_lds sa;
    ikf_post_mix_a_body(a, rfp_vb_hw(), sa);
}

// IKF_PM_SB_PLAIN=1: body B with plain (pipelined) partial loads; the kernel boundary makes them coherent. Same bits.
__global__ void __launch_bounds__(IKS_NT) ikf_post_mix_sb_k(const ikf_pm_p a) {
    IKF_KST_GUARD(IKF_KST_POST_MIX_SB);
    __shared__ ikf_post_mix_b_lds sb;
    ikf_post_mix_b_body<true>(a, rfp_vb_hw(), sb);
}
__global__ void __launch_bounds__(IKS_NT) ikf_post_mix_sbp_k(const ikf_pm_p a) {
    __shared__ ikf_post_mix_b_lds sb;
    ikf_post_mix_b_body<false>(a, rfp_vb_hw(), sb);
}
static bool ikf_pm_sb_plain() {
    static const bool v = [] { const char * e = getenv("IKF_PM_SB_PLAIN"); return e && atoi(e) == 1; }();
    return v;
}

// IKF_PM_LB=1: post conv + mix in ONE launch without a grid barrier. Every (slice, token) block runs body A; the last
// block to arrive for token t (per-token counter) then runs body B for all nsl slices of t, in slice order, with the
// same partial sums (body B is unchanged, so the outputs are bit-identical to sa + sb). The conv history, which body B
// writes for the last token of each segment and which every body A of the segment reads, is written by the last block
// of the whole grid (all bodies A done), with the loop of body B. Tail work: one row of body B per token (tokens in
// parallel) plus the history rows of each segment.
__device__ unsigned int ikf_pmlb_tok[IKF_MS_T];
__device__ unsigned int ikf_pmlb_all;
__global__ void __launch_bounds__(IKS_NT) ikf_post_mix_lb_k(const ikf_pm_p a) {
    __shared__ ikf_post_mix_a_lds sa;
    __shared__ ikf_post_mix_b_lds sb;
    __shared__ int s_last;
    const rfp_vb vb = rfp_vb_hw();
    ikf_post_mix_a_body(a, vb, sa);
    const int t = vb.y, nsl = vb.gx, T = vb.gy, tid = threadIdx.x;
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const unsigned int prev = __hip_atomic_fetch_add(&ikf_pmlb_tok[t], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = prev + 1u == (unsigned int) nsl;
    }
    __syncthreads();
    if (s_last) {
        __threadfence();
        ikf_pm_p b = a;
        b.skip_hist = 1;
        for (int cb = 0; cb < nsl; ++cb) {
            const rfp_vb v2 = { cb, t, 0, nsl, T, 1 };
            ikf_post_mix_b_body(b, v2, sb);
            __syncthreads();
        }
        if (tid == 0) __hip_atomic_store(&ikf_pmlb_tok[t], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const unsigned int prev = __hip_atomic_fetch_add(&ikf_pmlb_all, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = prev + 1u == (unsigned int) (nsl * T);
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    if (!a.skip_hist) {
        const int D = ikf_mix_tok(a.m, 0).D, Lm1 = a.L - 1;
        for (int t2 = 0; t2 < T; ++t2) {
            int seq = 0, g0 = 0, gn = T;
            if (a.ms) { seq = a.ms[t2]; g0 = a.ms[IKF_MS_T + t2]; gn = a.ms[2 * IKF_MS_T + t2]; }
            if (t2 - g0 != gn - 1) continue;   // the segment's last token writes its history (body B rule)
            for (int c = tid; c < D; c += IKS_NT) {
                float * hbase = a.st + (size_t) seq * a.conv_seq + (size_t) (a.ch_off + c) * Lm1;
#pragma unroll
                for (int k = 0; k < IKS_MAXL - 1; ++k) {
                    if (k < Lm1) {
                        const int jj = gn + k;   // position in [old history (Lm1) | segment inputs (gn)]
                        hbase[k] = jj < Lm1 ? hbase[jj] : a.x[(size_t) (g0 + jj - Lm1) * D + c];
                    }
                }
            }
        }
    }
    if (tid == 0) __hip_atomic_store(&ikf_pmlb_all, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

static bool ikf_pm_lb_on() {
    static const bool v = [] { const char * e = getenv("IKF_PM_LB"); return e && atoi(e) == 1; }();
    return v;
}

__global__ void __launch_bounds__(IKS_NT) ikf_mixp_k(const ikf_mix_in base) {
    __shared__ ikf_mixp_lds s;
    ikf_mixp_body(base, rfp_vb_hw(), s);
}

__global__ void __launch_bounds__(IKS_NT) ikf_mixo_k(const ikf_mix_in base) {
    __shared__ ikf_mixo_lds s;
    ikf_mixo_body(base, rfp_vb_hw(), s);
}

template <int KM, int NQ = IKS_MAXQ>
__global__ void __launch_bounds__(IKS_NT) ikf_mix_pf_k(const ikf_mix_in base) {
    __shared__ ikf_mix_pf_lds s;
    ikf_mix_pf_body<KM, NQ>(base, rfp_vb_hw(), s);
}
template <int KM4>
__global__ void __launch_bounds__(IKS_NT) ikf_mix_pf4_k(const ikf_mix_in base) {
    __shared__ ikf_mix_pf_lds s;
    ikf_mix_pf4_body<KM4>(base, rfp_vb_hw(), s);
}
// all row pointers of the mix 16-byte aligned with D % 4 == 0 (the float4 prefill mix)
static bool ikf_mix_al16(const ikf_mix_in & b) {
    if (b.D % 4 != 0) return false;
    auto ok = [](const void * p) { return ((uintptr_t) p & 15) == 0; };
    auto okp = [](const void * p) { return ((uintptr_t) p & 14) == 0; };   // pair: bit 0 = the bf16 tag (G97)
    for (int i = 0; i < b.ns; ++i) if (!ok(b.s[i])) return false;
    for (int j = 0; j < b.nq; ++j) {
        if (!ok(b.q[j]) || (b.msg[j] && !ok(b.msg[j])) || (b.mo[j] && !ok(b.mo[j])) || (b.no[j] && !okp(b.no[j])) ||
            (b.pair[j] && !okp(b.pair[j])) || (b.nw[j] && !ok(b.nw[j]))) return false;
    }
    return true;
}

__global__ void __launch_bounds__(IKS_NT)
ikf_route_k(const float * __restrict__ logits, const float * __restrict__ bias, int E, int K, float wscale,
            int32_t * __restrict__ ids, float * __restrict__ w, const uint8_t * gu, int64_t gue, const uint8_t * dn,
            int64_t dne, const uint8_t ** __restrict__ gu_ptr, const uint8_t ** __restrict__ dn_ptr) {
    __shared__ ikf_route_lds s;
    const ikf_route_args a = {logits, bias, E, K, wscale, ids, w, gu, gue, dn, dne, gu_ptr, dn_ptr};
    ikf_route_body(a, rfp_vb_hw(), s);
}

__global__ void __launch_bounds__(IKS_NT)
ikf_router_k(const float * __restrict__ x, const float * __restrict__ gate, float * __restrict__ logits,
             const float * __restrict__ bias, int E, int K, float wscale, int32_t * __restrict__ ids,
             float * __restrict__ w, const uint8_t * gu, int64_t gue, const uint8_t * dn, int64_t dne,
             const uint8_t ** __restrict__ gu_ptr, const uint8_t ** __restrict__ dn_ptr, int D) {
    __shared__ ikf_router_lds s;
    const ikf_router_args a = {x, gate, logits, bias, E, K, wscale, ids, w, gu, gue, dn, dne, gu_ptr, dn_ptr, D};
    ikf_router_body(a, rfp_vb_hw(), s);
}

__global__ void __launch_bounds__(32)
ikf_router1_k(const ikf_router_args a) {
    __shared__ ikf_router1_lds s;
    ikf_router1_body(a, rfp_vb_hw(), s);
}

// IKF_ROUTER_FAST=1: ikf_router1_k with IKS_RT_TB tokens per block. Grid (E / IKS_NW, ceil(T / IKS_RT_TB)), wave w =
// expert IKS_NW * vb.x + w. The x chunk of the block's tokens is staged once in LDS (all waves read it) and the gate row
// is read once per token tile. Per (expert, token) the chunks (32 * IKS_RT_B float4), the u order and ikf_wsum are those
// of ikf_router1_k, so logits and routes are bit-identical. The last block of a tile routes its tokens: wave tk -> t0 + tk.
#define IKS_RT_TB 4
__device__ unsigned int ikf_rt_tile_ctr[IKF_MAX_CHUNK];
__global__ void __launch_bounds__(IKS_NT) ikf_router2_k(const ikf_router_args a, int T) {
    IKF_KST_GUARD(IKF_KST_ROUTER2);
    __shared__ float4 xs[IKS_RT_TB][32 * IKS_RT_B];
    __shared__ int s_last;
    const int E = a.E, K = a.K, D4 = a.D >> 2;
    const int tid = threadIdx.x, lane = tid & 31, wv = tid >> 5;
    const int e = blockIdx.x * IKS_NW + wv;
    const int t0 = blockIdx.y * IKS_RT_TB;
    const float4 * g4 = reinterpret_cast<const float4 *>(a.gate + (size_t) e * a.D);
    float acc[IKS_RT_TB];
#pragma unroll
    for (int tk = 0; tk < IKS_RT_TB; ++tk) acc[tk] = 0.0f;
    for (int d0 = 0; d0 < D4; d0 += 32 * IKS_RT_B) {
        float4 gv[IKS_RT_B];
#pragma unroll
        for (int u = 0; u < IKS_RT_B; ++u) {
            const int d4 = d0 + lane + 32 * u;
            gv[u] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (d4 < D4) gv[u] = g4[d4];
        }
        for (int i = tid; i < IKS_RT_TB * 32 * IKS_RT_B; i += IKS_NT) {
            const int tk = i / (32 * IKS_RT_B), j = i % (32 * IKS_RT_B), d4 = d0 + j;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t0 + tk < T && d4 < D4) v = reinterpret_cast<const float4 *>(a.x + (size_t) (t0 + tk) * a.D)[d4];
            xs[tk][j] = v;
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < IKS_RT_B; ++u) {
#pragma unroll
            for (int tk = 0; tk < IKS_RT_TB; ++tk) acc[tk] += ikf_dot4(xs[tk][lane + 32 * u], gv[u]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int tk = 0; tk < IKS_RT_TB; ++tk) {
        const float r = ikf_wsum(acc[tk]);
        if (lane == 0 && t0 + tk < T) a.logits[(size_t) (t0 + tk) * E + e] = r;
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const unsigned int prev = atomicAdd(&ikf_rt_tile_ctr[blockIdx.y], 1u);
        s_last = (prev + 1u == gridDim.x) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    const int t = t0 + wv;
    if (wv >= IKS_RT_TB || t >= T) return;
    ikf_route_wave_packed(a.logits + (size_t) t * E, a.bias, E, K, a.wscale, a.ids + (size_t) t * K, a.w + (size_t) t * K,
                          a.gu, a.gue, a.dn, a.dne, a.gu_ptr + (size_t) t * K, a.dn_ptr + (size_t) t * K, lane);
    if (tid == 0) ikf_rt_tile_ctr[blockIdx.y] = 0u;
}

// ---- router split (benchmark only): part 0 = dot products alone (no counter, no route), part 1 = top-k route alone on
// given logits (one wave per token, grid T). Same arithmetic as ikf_router1_k.
__global__ void __launch_bounds__(32) ikf_test_router_dot_k(const float * __restrict__ x, const float * __restrict__ gate,
                                                            float * __restrict__ logits, int E, int D) {
    const int t = blockIdx.y, e = blockIdx.x, lane = threadIdx.x;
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
}
__global__ void __launch_bounds__(32) ikf_test_route_only_k(const float * __restrict__ logits, const float * __restrict__ bias,
                                                            int E, int K, float wscale, int32_t * __restrict__ ids,
                                                            float * __restrict__ w, const uint8_t * gu, int64_t gue,
                                                            const uint8_t * dn, int64_t dne, const uint8_t ** gu_ptr,
                                                            const uint8_t ** dn_ptr) {
    const int t = blockIdx.x, lane = threadIdx.x;
    ikf_route_wave_packed(logits + (size_t) t * E, bias, E, K, wscale, ids + (size_t) t * K, w + (size_t) t * K, gu, gue, dn,
                          dne, gu_ptr + (size_t) t * K, dn_ptr + (size_t) t * K, lane);
}
// bench entry: part 0 dot only (grid E x T), part 1 route only on logits (grid T). Returns false on bad args.
extern "C" bool ikf_test_router_part(int part, const float * x, const float * gate, float * logits, const float * bias,
                                     int E, int K, float wscale, int32_t * ids, float * w, const uint8_t * gu, int64_t gue,
                                     const uint8_t * dn, int64_t dne, const uint8_t ** gu_ptr, const uint8_t ** dn_ptr,
                                     int T, int D, hipStream_t st) {
    if (part == 0) {
        ikf_test_router_dot_k<<<dim3((unsigned int) E, T), 32, 0, st>>>(x, gate, logits, E, D);
    } else {
        ikf_test_route_only_k<<<T, 32, 0, st>>>(logits, bias, E, K, wscale, ids, w, gu, gue, dn, dne, gu_ptr, dn_ptr);
    }
    return hipGetLastError() == hipSuccess;
}

__global__ void __launch_bounds__(IKS_NT) ikf_softcap_k(float * x, int n, int ld, float cap) {
    __shared__ ikf_softcap_lds s;
    const ikf_softcap_args a = {x, n, ld, cap};
    ikf_softcap_body(a, rfp_vb_hw(), s);
}

// ---------------------------------------------------------------------------------------------------------------
// host wrappers (no host<->device sync; host arrays of device pointers are read on the host and passed by value)
// ---------------------------------------------------------------------------------------------------------------

static bool ikf_small_ok_TD(int T, int D) {
    return T >= 1 && T <= IKF_MAX_CHUNK && D >= 4 && (D % 4) == 0;
}
static bool ikf_mix_ok_TD(int T, int D) {
    return ikf_small_ok_TD(T, D) && D <= IKS_MIX_MAXD;
}

static unsigned int ikf_nslice(int D) { return (unsigned int) ((D + IKS_CH - 1) / IKS_CH); }

// IKF_VERIFY_ROUTE_OLD=1 restores the prefill mix for 16 < T <= IKF_MS_T (A/B switch)
static bool ikf_mix_pf_route(int T) {
    static const bool old_route = [] { const char * e = getenv("IKF_VERIFY_ROUTE_OLD"); return e && atoi(e) == 1; }();
    return T > IKS_PF_MIN_T && (old_route || T > IKF_MS_T);
}

// T == 1 keeps the single-launch mix (ikf_mix_k); T >= 2 uses the two-kernel split (ikf_mixp_k + ikf_mixo_k).
// 16 < T <= IKF_MS_T: two-kernel split too (ikf_mix_pf_route).
static bool ikf_mix_launch(const ikf_mix_in & b, int T, int D, hipStream_t st) {
    if (IK_REC) {
        if (T < IKS_MIX_SPLIT_MINT) {
            rfp_rw rw;
            ik_mix_reads(rw, b, T);
            ik_mix_writes(rw, b, T);
            ik_rec(IK_OP_MIX, dim3((unsigned int) ((D / 4 + IKS_SL4 - 1) / IKS_SL4), T), b, sizeof(ikf_mix_lds), rw);
        } else if (ikf_mix_pf_route(T)) {
            return false;   // prefill shapes are not recorded
        } else {
            rfp_rw rp, ro;   // mixp: partials to the tagged scratch; mixo: reads them, writes the outputs
            ik_mix_reads(rp, b, T);
            rp.wt(RFP_TAG_MIX_PART);
            ik_mix_reads(ro, b, T);
            ik_mix_writes(ro, b, T);
            ro.rt(RFP_TAG_MIX_PART);
            ik_rec(IK_OP_MIXP, dim3(ikf_nslice(D), T), b, sizeof(ikf_mixp_lds), rp);
            ik_rec(IK_OP_MIXO, dim3(ikf_nslice(D), T), b, sizeof(ikf_mixo_lds), ro);
        }
        return true;
    }
    if (T < IKS_MIX_SPLIT_MINT) {
        ikf_mix_k<<<dim3((unsigned int) ((D / 4 + IKS_SL4 - 1) / IKS_SL4), T), IKS_NT, 0, st>>>(b);
    } else if (ikf_mix_pf_route(T)) {
        const int KM = (D + IKS_NT - 1) / IKS_NT;   // channels per thread (D <= IKS_MIX_MAXD -> KM <= 12)
        static const bool pf4 = [] { const char * e = getenv("IKF_MIX_PF4"); return e && atoi(e) == 1; }();   // G61: no faster (337 vs 339 us), off
        const int KM4 = (D / 4 + IKS_NT - 1) / IKS_NT;   // float4 groups per thread
        if (pf4 && KM4 <= 3 && ikf_mix_al16(b)) {
            if (KM4 <= 1)      ikf_mix_pf4_k<1><<<T, IKS_NT, 0, st>>>(b);
            else if (KM4 <= 2) ikf_mix_pf4_k<2><<<T, IKS_NT, 0, st>>>(b);
            else               ikf_mix_pf4_k<3><<<T, IKS_NT, 0, st>>>(b);
            return hipGetLastError() == hipSuccess;
        }
        if (KM <= 3)      ikf_mix_pf_k<3><<<T, IKS_NT, 0, st>>>(b);
        else if (KM <= 6) ikf_mix_pf_k<6><<<T, IKS_NT, 0, st>>>(b);
        else if (KM <= 9) {   // G80: the query count at compile time for the common shapes (D 2304)
            if (b.nq <= 1)      ikf_mix_pf_k<9, 1><<<T, IKS_NT, 0, st>>>(b);
            else if (b.nq <= 3) ikf_mix_pf_k<9, 3><<<T, IKS_NT, 0, st>>>(b);
            else                ikf_mix_pf_k<9><<<T, IKS_NT, 0, st>>>(b);
        }
        else              ikf_mix_pf_k<12><<<T, IKS_NT, 0, st>>>(b);
    } else {
        ikf_mixp_k<<<dim3(ikf_nslice(D), T), IKS_NT, 0, st>>>(b);
        ikf_mixo_k<<<dim3(ikf_nslice(D), T), IKS_NT, 0, st>>>(b);
    }
    return hipGetLastError() == hipSuccess;
}

// Grid-barrier kernels (ikf_post_mix_k) are safe only if every block is resident at once: nb <= CU count (each CU
// holds at least one block of this kernel: 256 threads, ~5 KB LDS). Blocks spin until all nb have arrived.
static bool ikf_pm_coresident(unsigned int nb) {
    // per device: co-resident blocks of ikf_post_mix_k (CUs x active blocks per CU) of the current device
    static int cap_tab[RFP_DEV_SLOTS] = {};
    const int dv = rfp_dev_slot();
    if (dv < 0) return false;
    int & cap = cap_tab[dv];
    if (cap == 0) {
        int dev = dv, n = 0, per = 0;
        if (hipDeviceGetAttribute(&n, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess) return false;
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&per, ikf_post_mix_k, IKS_NT, 0) != hipSuccess || per < 1) per = 1;
        cap = n * per;
    }
    return cap > 0 && nb <= (unsigned int) cap;
}

// IKF_PM_ONE=1: ikf_post_mix_k (one launch, spin barrier) for T <= IKF_MS_T when every block is co-resident. The bound is
// rfp_runner_resident (rdna4-fast/rfp-runner.cuh), applied to this kernel: wave32 VGPR allocation granule 24, 1536 VGPRs
// per SIMD lane file, 16 waves per SIMD, 4 SIMDs per multiprocessor (HIP reports WGPs on gfx12), LDS per
// multiprocessor, HIP occupancy as upper bound. Unknown arch or query failure: 0 (two launches). IKF_PM_ONE_LOG=1 prints
// the computed numbers once to stderr.
// IKF_PIPE_SPLIT: two engines may share a card. The spin barrier of ikf_post_mix_k waits for every block of its grid, and a
// co-resident kernel of the other engine can keep blocks from running, so the split path always takes the two-launch form.
static bool ikf_pm_nospin_split() {
    static const bool v = [] { const char * e = getenv("IKF_PIPE_SPLIT"); return e != nullptr; }();
    return v;
}

static bool ikf_pm_one_on() {
    static const bool v = [] { const char * e = getenv("IKF_PM_ONE"); return e && atoi(e) == 1; }();
    return v;
}
static unsigned int ikf_pm_one_capacity() {
    // per device (CU count and occupancy are the device's own): computed on the first call on each device
    static unsigned int cap_tab[RFP_DEV_SLOTS] = {};
    static bool done_tab[RFP_DEV_SLOTS] = {};
    const int dv = rfp_dev_slot();
    if (dv < 0) return 0u;
    if (done_tab[dv]) return cap_tab[dv];
    done_tab[dv] = true;
    cap_tab[dv] = [] {
        int dev = 0, per = 0;
        hipDeviceProp_t pr;
        hipFuncAttributes fa;
        const bool log = [] { const char * e = getenv("IKF_PM_ONE_LOG"); return e && atoi(e) == 1; }();
        if (hipGetDevice(&dev) != hipSuccess) return 0u;
        if (hipGetDeviceProperties(&pr, dev) != hipSuccess) return 0u;
        if (hipFuncGetAttributes(&fa, (const void *) ikf_post_mix_k) != hipSuccess) return 0u;
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&per, ikf_post_mix_k, IKS_NT, 0) != hipSuccess || per < 1) return 0u;
        if (pr.warpSize != 32 || fa.numRegs <= 0) return 0u;
        if (strncmp(pr.gcnArchName, "gfx11", 5) != 0 && strncmp(pr.gcnArchName, "gfx12", 5) != 0) return 0u;
        const int alloc = (fa.numRegs + 23) / 24 * 24;
        const int waves_simd = 1536 / alloc < 16 ? 1536 / alloc : 16;
        const int simds_mp = 4;
        const int waves_block = IKS_NT / 32;
        const int by_waves = waves_simd * simds_mp / waves_block;
        const int by_lds = fa.sharedSizeBytes == 0 ? 1 << 20 : (int) (pr.sharedMemPerMultiprocessor / fa.sharedSizeBytes);
        int blocks_mp = by_waves < by_lds ? by_waves : by_lds;
        if (per < blocks_mp) blocks_mp = per;
        const unsigned int total = blocks_mp > 0 ? (unsigned int) (pr.multiProcessorCount * blocks_mp) : 0u;
        if (log) {
            fprintf(stderr, "ikf_pm_one: arch=%s mps=%d numRegs=%d alloc=%d waves_simd=%d by_waves=%d by_lds=%d hip_per_mp=%d "
                    "blocks_mp=%d capacity=%u\n", pr.gcnArchName, pr.multiProcessorCount, fa.numRegs, alloc, waves_simd,
                    by_waves, by_lds, per, blocks_mp, total);
        }
        return total;
    }();
    return cap_tab[dv];
}
static bool ikf_pm_one_resident(unsigned int nb) {
    return nb > 0 && nb <= ikf_pm_one_capacity();
}

bool ikf_mix_rms(const float * const * states, int n_states, const float * query, int n_q,
                 float * const * mix_out, float * const * normed_out, const float * const * norm_w, float eps,
                 int T, int D, hipStream_t st) {
    if (!states || !query || n_states < 1 || n_states > IKS_MAXS || n_q < 1 || n_q > IKS_MAXQ ||
        !ikf_mix_ok_TD(T, D)) {
        return false;
    }
    ikf_mix_in b = {};
    for (int i = 0; i < n_states; ++i) b.s[i] = states[i];
    for (int j = 0; j < IKS_MAXQ; ++j) {
        const bool used = j < n_q;
        b.q[j]  = query + (size_t) (used ? j : 0) * D;
        b.mo[j] = (used && mix_out) ? mix_out[j] : nullptr;
        b.no[j] = (used && normed_out) ? normed_out[j] : nullptr;
        b.nw[j] = (used && norm_w) ? norm_w[j] : nullptr;
    }
    b.ns = n_states;
    b.nq = n_q;
    b.D  = D;
    b.eps = eps;
    return ikf_mix_launch(b, T, D, st);
}

// Pair rows of the controllers in one launch: mix (raw, optional) and pair[j][t] = [rmsnorm(mix_j[t]) | rmsnorm(msg_j[t])].
// msg: [n_q][T][D] (query j at msg + j*T*D), pair: [n_q][T][2D] (row j*T+t). mix_out optional per query.
bool ikf_mix_pair(const float * const * states, int n_states, const float * query, int n_q, const float * msg,
                  float * const * mix_out, float * pair, int T, int D, hipStream_t st) {
    if (!states || !query || !msg || !pair || n_states < 1 || n_states > IKS_MAXS || n_q < 1 || n_q > IKS_MAXQ ||
        !ikf_mix_ok_TD(T, D)) {
        return false;
    }
    ikf_mix_in b = {};
    for (int i = 0; i < n_states; ++i) b.s[i] = states[i];
    for (int j = 0; j < IKS_MAXQ; ++j) {
        const bool used = j < n_q;
        b.q[j]    = query + (size_t) (used ? j : 0) * D;
        b.msg[j]  = used ? msg + (size_t) j * T * D : nullptr;
        b.mo[j]   = (used && mix_out) ? mix_out[j] : nullptr;
        b.pair[j] = used ? pair + (size_t) j * T * 2 * D : nullptr;
    }
    b.ns = n_states;
    b.nq = n_q;
    b.D  = D;
    return ikf_mix_launch(b, T, D, st);
}

// T = 1 only. z = post_conv(x) (+res) with the conv state update, then the mix over states[0..n_states) where
// states[n_states-1] MUST be z. Outputs as ikf_mix_rms (mix_out raw, normed_out with norm_w) and/or pair rows (msg
// [n_q][D], pair [n_q][2D]). copy: optional second destination of z.
bool ikf_post_mix(const float * x, const float * conv_w, float * conv_state, int ch_offset, int n_ch_state, int L,
                  const float * res, float * z, float * copy, const float * const * states, int n_states,
                  const float * query, int n_q, const float * msg, float * const * mix_out, float * const * normed_out,
                  const float * const * norm_w, float * pair, float eps, int T, int D, hipStream_t st) {
    return ikf_post_mix_ms(x, conv_w, conv_state, ch_offset, n_ch_state, L, res, z, copy, states, n_states, query, n_q,
                           msg, mix_out, normed_out, norm_w, pair, eps, nullptr, 0, T, D, st);
}

// cs (optional, IKF_CONV_FOLD): conv steps of this site written by the post conv (ikf_conv_steps layout, dst_seq and
// dst_step as there). Not recorded in runner programs.
static bool ikf_post_mix_impl(const float * x, const float * conv_w, float * conv_state, int ch_offset, int n_ch_state, int L,
                              const float * res, float * z, float * copy, const float * const * states, int n_states,
                              const float * query, int n_q, const float * msg, float * const * mix_out,
                              float * const * normed_out, const float * const * norm_w, float * pair, float eps,
                              const int32_t * ms, size_t conv_seq, int T, int D, float * cs, size_t cs_seq, size_t cs_step,
                              hipStream_t st) {
    if (T < 1 || T > IKF_MS_T || (T > 1 && !ms) || !x || !conv_w || !conv_state || !z || !states || !query || n_states < 1 ||
        n_states > IKS_MAXS || states[n_states - 1] != z || n_q < 1 || n_q > IKS_MAXQ || D < 4 || (D % 4) != 0 ||
        D > IKS_MIX_MAXD || L < 2 || L > IKS_MAXL || ch_offset < 0 || ch_offset + D > n_ch_state) {
        return false;
    }
    if (cs && IK_REC) return false;   // the fold is not recorded in runner programs (the engine keeps it off there)
    ikf_pm_p p = {};
    p.x = x; p.w = conv_w; p.st = conv_state; p.res = res; p.z = z; p.copy = copy;
    p.ch_off = ch_offset; p.L = L; p.ms = ms; p.conv_seq = conv_seq;
    p.cs = cs; p.cs_seq = cs_seq; p.cs_step = cs_step;
    ikf_mix_in & m = p.m;
    for (int i = 0; i < n_states; ++i) m.s[i] = states[i];
    for (int j = 0; j < IKS_MAXQ; ++j) {
        const bool used = j < n_q;
        m.q[j]    = query + (size_t) (used ? j : 0) * D;
        m.msg[j]  = (used && msg) ? msg + (size_t) j * T * D : nullptr;
        m.mo[j]   = (used && mix_out) ? mix_out[j] : nullptr;
        m.no[j]   = (used && normed_out) ? normed_out[j] : nullptr;
        m.nw[j]   = (used && norm_w) ? norm_w[j] : nullptr;
        m.pair[j] = (used && pair) ? pair + (size_t) j * T * 2 * D : nullptr;
    }
    m.ns = n_states;
    m.nq = n_q;
    m.D  = D;
    m.eps = eps;
    if (IK_REC) {   // the grid barrier of ikf_post_mix_k becomes a runner barrier between the two halves
        // Ranges: T rows of [T][D]; the conv history is given by its sequence-0 image (see the note above ik_mix_reads).
        rfp_rw ra, rb;
        const size_t hist = (size_t) D * (L - 1), TD = (size_t) T * D;
        float * hbase = conv_state + (size_t) ch_offset * (L - 1);
        ra.rn(x, TD).rn(hbase, hist);
        if (res) ra.rn(res, TD);
        ik_mix_reads(ra, p.m, T);
        ra.wn(z, TD);
        if (copy) ra.wn(copy, TD);
        ra.wt(RFP_TAG_PM);
        rb.rn(z, TD).rn(x, TD);
        rb.rn(hbase, hist).wn(hbase, hist);
        ik_mix_reads(rb, p.m, T);
        ik_mix_writes(rb, p.m, T);
        rb.wt(RFP_TAG_PM);
        ik_rec(IK_OP_POST_MIX_A, dim3(ikf_nslice(D), T), p, sizeof(ikf_post_mix_a_lds), ra);
        ik_rec(IK_OP_POST_MIX_B, dim3(ikf_nslice(D), T), p, sizeof(ikf_post_mix_b_lds), rb);
        return true;
    }
    // IKF_FOLD_COMBINE: x is the output of a deferred MoE (rfp-moe.cu). Its combine runs in body A (sa), which also writes
    // x back for the readers after it (sb history, the caller). Two launches, as the T > IKS_PF_MIN_T path.
    const float * fold_dn = nullptr;
    int fold_k = 0;
    if (rfp_moe_take_fold(x, D, &fold_dn, &fold_k)) {
        p.fold_dn = fold_dn;
        p.fold_y = const_cast<float *>(x);
        p.fold_k = fold_k;
        if (ikf_pm_lb_on() && T <= IKF_MS_T) {
            ikf_post_mix_lb_k<<<dim3(ikf_nslice(D), T), IKS_NT, 0, st>>>(p);
            return hipGetLastError() == hipSuccess;
        }
        ikf_post_mix_sa_k<<<dim3(ikf_nslice(D), T), IKS_NT, 0, st>>>(p);
        if (ikf_pm_sb_plain()) ikf_post_mix_sbp_k<<<dim3(ikf_nslice(D), T), IKS_NT, 0, st>>>(p); else ikf_post_mix_sb_k<<<dim3(ikf_nslice(D), T), IKS_NT, 0, st>>>(p);
        return hipGetLastError() == hipSuccess;
    }
    if (ikf_fuse_small_on(T)) {   // IKF_FUSE, T <= 4: one 1024-thread workgroup, no grid barrier (D <= IKS_MIX_MAXD)
        ikf_post_mix_fast_k<<<1, IKF_PMF_NT, 0, st>>>(p, T);
        return hipGetLastError() == hipSuccess;
    }
    if (ikf_pm1blk_on()) {
        ikf_post_mix_1blk_k<<<1, IKS_NT, 0, st>>>(p, (int) ikf_nslice(D), T);
        return hipGetLastError() == hipSuccess;
    }
    if (ikf_pm_one_on() && !ikf_pm_nospin_split() && ikf_pm_one_resident((unsigned int) (ikf_nslice(D) * T))) {
        // IKF_PM_ONE: one launch, grid barrier inside (every block of the grid is resident by ikf_pm_one_capacity).
        // Not with IKF_PIPE_SPLIT (two engines may share a card: the spin would wait on the other engine's blocks).
        ikf_post_mix_k<<<dim3(ikf_nslice(D), T), IKS_NT, 0, st>>>(p);
        return hipGetLastError() == hipSuccess;
    }
    if (ikf_pm_one_on() || T > IKS_PF_MIN_T || ikf_pm_nospin_split()) {
        // the spin barrier needs all nslice*T blocks resident: not guaranteed at T > 16 (nb up to 9*32 = 288 blocks,
        // more than the occupancy check was run for), a non-resident block hangs the first wave. Two launches instead.
        // IKF_PM_ONE: the same when the grid is not resident (the old per-CU estimate is not used there).
        if (ikf_pm_lb_on() && T <= IKF_MS_T) {
            ikf_post_mix_lb_k<<<dim3(ikf_nslice(D), T), IKS_NT, 0, st>>>(p);
            return hipGetLastError() == hipSuccess;
        }
        ikf_post_mix_sa_k<<<dim3(ikf_nslice(D), T), IKS_NT, 0, st>>>(p);
        if (ikf_pm_sb_plain()) ikf_post_mix_sbp_k<<<dim3(ikf_nslice(D), T), IKS_NT, 0, st>>>(p); else ikf_post_mix_sb_k<<<dim3(ikf_nslice(D), T), IKS_NT, 0, st>>>(p);
        return hipGetLastError() == hipSuccess;
    }
    if (!ikf_pm_coresident((unsigned int) (ikf_nslice(D) * T))) return false;
    ikf_post_mix_k<<<dim3(ikf_nslice(D), T), IKS_NT, 0, st>>>(p);
    return hipGetLastError() == hipSuccess;
}

bool ikf_post_mix_ms(const float * x, const float * conv_w, float * conv_state, int ch_offset, int n_ch_state, int L,
                     const float * res, float * z, float * copy, const float * const * states, int n_states,
                     const float * query, int n_q, const float * msg, float * const * mix_out, float * const * normed_out,
                     const float * const * norm_w, float * pair, float eps, const int32_t * ms, size_t conv_seq,
                     int T, int D, hipStream_t st) {
    return ikf_post_mix_impl(x, conv_w, conv_state, ch_offset, n_ch_state, L, res, z, copy, states, n_states, query, n_q,
                             msg, mix_out, normed_out, norm_w, pair, eps, ms, conv_seq, T, D, nullptr, 0, 0, st);
}

// IKF_WO_PMA: device address of ikf_pm_wo_part (this TU's copy), for the WO epilogue (rfp-gemv.cu)
// per device: the address of ikf_pm_wo_part on the current device (a cached address of another device faults)
extern "C" float * ikf_pm_wo_part_addr() {
    static float * addr_tab[RFP_DEV_SLOTS] = {};
    const int dv = rfp_dev_slot();
    if (dv < 0) return nullptr;
    if (!addr_tab[dv]) {
        void * p = nullptr;
        if (hipGetSymbolAddress(&p, HIP_SYMBOL(ikf_pm_wo_part)) == hipSuccess) addr_tab[dv] = (float *) p;
    }
    return addr_tab[dv];
}

// IKF_WO_PMA: the WO GEMV (y = x, one segment) and the post conv + mix in two launches: rfp_gemv_wmma_pm (GEMV, body A per
// 32-channel tile in the block that finishes the tile), then ikf_post_mix_sb_k (body B; the history is written by the
// epilogue). Same arguments as ikf_post_mix_cs, plus the WO segment. Returns -1 with nothing launched when the shape is not
// on the WMMA route of ikf_gemv_multi (the caller runs the plain GEMV + post mix), 1 done, 0 failed.
extern "C" int rfp_gemv_wmma_pm(const void * segs, int n_seg, int T, hipStream_t st, const void * pm);
extern "C" int rfp_gemv_wmma_qkvprep(const void * segs, int n_seg, int T, const void * pa, const int * base, const int * rpr,
                                     hipStream_t st);

// IKF_QKV_PREP: the qkv multi-segment GEMV (all segments in the WMMA launch) with the attention prep folded in. Same prep
// arithmetic as ikf_attn_prep_fq_k / ikf_attn_prep_k (bf16 KV). Returns -1 with nothing launched when not supported (the
// caller then runs ikf_gemv_multi + ikf_attn_prep).
extern "C" int ikf_qkv_prep(const ikf_seg * segs, int n_seg, const int * base, const int * rpr, int T,
                            const struct ikf_attn_prep_args * a, hipStream_t st) {
    // KV spill (c1 > 0): this variant writes the KV rows itself and does not route them; refuse (caller: ikf_attn_prep)
    if (IK_REC || !segs || !a || a->c1 > 0 || T < 17 || T > 32 || T > IKF_MS_T || !a->ms) return -1;
    if (!a->q || !a->k || !a->v || !a->r || !a->k_conv_w || !a->v_conv_w || !a->q_clip_w || !a->rel_clip_w ||
        !a->conv_state || !a->k_cache || !a->v_cache || !a->pos || !a->q_out || !a->r_out) return -1;
    if (!a->is_swa && (!a->kdyn || !a->vdyn)) return -1;
    if (a->hd != 128 || a->n_rel < 1 || a->n_rel > 32 || a->L < 2 || a->L > IKS_MAXL || a->kv_rot != 0 ||
        a->n_head_kv <= 0 || a->n_head <= 0 || a->cap <= 0 || a->log_scale_floor <= 0) return -1;
    const int C = a->n_head_kv * a->hd;
    if (a->kv_fmt == IKF_KV_ML8_4) {
        if (a->kv_sc != 2 || !a->k_lut || !a->v_lut || C % 256 != 0 || !ikf_kvq_fuse_on()) return -1;
    } else if (a->kv_fmt != IKF_KV_BF16) {
        return -1;
    }
    for (int i = 0; i < n_seg; ++i)
        if (segs[i].wtype != IKF_W_BF16 && segs[i].wtype != IKF_W_ML8) return -1;
    return rfp_gemv_wmma_qkvprep(segs, n_seg, T, a, base, rpr, st);
}
extern "C" int ikf_wo_post_mix(const ikf_seg * segs, int n_seg, const float * x, const float * conv_w, float * conv_state,
                               int ch_offset, int n_ch_state, int L, const float * res, float * z, float * copy,
                               const float * const * states, int n_states, const float * query, int n_q, const float * msg,
                               float * const * mix_out, float * const * normed_out, const float * const * norm_w, float * pair,
                               float eps, const int32_t * ms, size_t conv_seq, int T, int D, float * cs, size_t cs_seq,
                               size_t cs_step, hipStream_t st) {
    static const bool v3_or_v4 = [] {
        const char * e = getenv("IKF_GEMV_V3");
        const char * f = getenv("IKF_GEMV_V4");
        return (e && atoi(e) != 0) || (f && atoi(f) != 0);
    }();
    static const int wmma_t = [] { const char * e = getenv("IKF_GEMV_WMMA_T"); return e ? atoi(e) : 2; }();
    static const bool pma_log = getenv("IKF_WO_PMA_LOG") != nullptr;
    static int n_log = 0;
    if (IK_REC || v3_or_v4 || wmma_t <= 0 || n_seg != 1 || !segs || segs[0].y != x || segs[0].y_ld != D || segs[0].rows != D ||
        segs[0].accumulate || D % 32 != 0 || D > IKS_MIX_MAXD || D % 4 != 0) {
        if (pma_log && n_log++ < 3)
            fprintf(stderr, "IKF_WO_PMA reject A: T=%d rec=%d v3v4=%d n_seg=%d y==x=%d y_ld=%d rows=%d D=%d acc=%d\n", T, (int) IK_REC,
                    (int) v3_or_v4, n_seg, segs ? (int) (segs[0].y == x) : -1, segs ? segs[0].y_ld : -1, segs ? segs[0].rows : -1, D,
                    segs ? segs[0].accumulate : -1);
        return -1;
    }
    // the WMMA route of ikf_gemv_multi: T 4..16 with rows >= (T >= 8 ? 1024 : 2048), T 17..32 for every BF16 / ML8 segment
    const bool wtype_ok = segs[0].wtype == IKF_W_BF16 || segs[0].wtype == IKF_W_ML8;
    const bool wmma_route = T > 16 ? T <= 32 : (T >= 4 && D >= (T >= 8 ? 1024 : 2048));
    if (!wtype_ok || !wmma_route) return -1;
    if (T < 1 || T > IKF_MS_T || (T > 1 && !ms) || n_states < 1 || n_states > IKS_MAXS || states[n_states - 1] != z ||
        n_q < 1 || n_q > IKS_MAXQ || L < 2 || L > IKS_MAXL || ch_offset < 0 || ch_offset + D > n_ch_state)
        return -1;
    ikf_pm_p p = {};
    p.x = x; p.w = conv_w; p.st = conv_state; p.res = res; p.z = z; p.copy = copy;
    p.ch_off = ch_offset; p.L = L; p.ms = ms; p.conv_seq = conv_seq;
    p.cs = cs; p.cs_seq = cs_seq; p.cs_step = cs_step;
    ikf_mix_in & m = p.m;
    for (int i = 0; i < n_states; ++i) m.s[i] = states[i];
    for (int j = 0; j < IKS_MAXQ; ++j) {
        const bool used = j < n_q;
        m.q[j]    = query + (size_t) (used ? j : 0) * D;
        m.msg[j]  = (used && msg) ? msg + (size_t) j * T * D : nullptr;
        m.mo[j]   = (used && mix_out) ? mix_out[j] : nullptr;
        m.no[j]   = (used && normed_out) ? normed_out[j] : nullptr;
        m.nw[j]   = (used && norm_w) ? norm_w[j] : nullptr;
        m.pair[j] = (used && pair) ? pair + (size_t) j * T * 2 * D : nullptr;
    }
    m.ns = n_states;
    m.nq = n_q;
    m.D  = D;
    m.eps = eps;
    p.part = ikf_pm_wo_part_addr();
    p.npart = D / 32;
    p.skip_hist = 1;
    const int r = rfp_gemv_wmma_pm(segs, 1, T, st, &p);
    if (r <= 0) return r;
    if (ikf_pm_sb_plain()) ikf_post_mix_sbp_k<<<dim3(ikf_nslice(D), T), IKS_NT, 0, st>>>(p); else ikf_post_mix_sb_k<<<dim3(ikf_nslice(D), T), IKS_NT, 0, st>>>(p);
    return hipGetLastError() == hipSuccess ? 1 : 0;
}

// IKF_CONV_FOLD: ikf_post_mix_ms that also writes the conv steps of the site (dst_seq / dst_step as ikf_conv_steps).
extern "C" bool ikf_post_mix_cs(const float * x, const float * conv_w, float * conv_state, int ch_offset, int n_ch_state,
                                int L, const float * res, float * z, float * copy, const float * const * states, int n_states,
                                const float * query, int n_q, const float * msg, float * const * mix_out,
                                float * const * normed_out, const float * const * norm_w, float * pair, float eps,
                                const int32_t * ms, size_t conv_seq, int T, int D, float * cs, size_t cs_seq, size_t cs_step,
                                hipStream_t st) {
    return ikf_post_mix_impl(x, conv_w, conv_state, ch_offset, n_ch_state, L, res, z, copy, states, n_states, query, n_q,
                             msg, mix_out, normed_out, norm_w, pair, eps, ms, conv_seq, T, D, cs, cs_seq, cs_step, st);
}

bool ikf_loop_messages(const float * const * bank, int n_bank, const float * const * msg_query, int n_core,
                       float * msg, int T, int D, hipStream_t st) {
    if (!bank || !msg_query || !msg || n_bank < 1 || n_bank > IKS_MAXS || n_core < 1 || n_core > IKS_MAXCORE ||
        !ikf_mix_ok_TD(T, D)) {
        return false;
    }
    ikf_msg_p p = {};
    for (int i = 0; i < n_bank; ++i) p.s[i] = bank[i];
    for (int c = 0; c < n_core; ++c) {
        if (!msg_query[c]) return false;
        p.q[c] = msg_query[c];
    }
    p.out = msg;
    p.ns  = n_bank;
    p.T   = T;
    p.D   = D;
    if (IK_REC) {
        rfp_rw rw;
        for (int i = 0; i < n_bank; ++i) rw.rn(bank[i], (size_t) T * D);
        for (int c = 0; c < n_core; ++c) rw.rn(msg_query[c], (size_t) 4 * D);
        rw.wn(msg, (size_t) n_core * 4 * T * D);
        ik_rec(IK_OP_LOOP_MSG, dim3(n_core, T), p, sizeof(ikf_loop_msg_lds), rw);
        return true;
    }
    ikf_loop_msg_k<<<dim3(n_core, T), IKS_NT, 0, st>>>(p);
    return hipGetLastError() == hipSuccess;
}

bool ikf_ctrl_pair(const float * cur, const float * msg, float * pair, int T, int D, hipStream_t st) {
    if (!cur || !msg || !pair || !ikf_small_ok_TD(T, D)) return false;
    if (IK_REC) {
        const ikf_ctrl_pair_args a = { cur, msg, pair, D };
        rfp_rw rw;
        rw.rn(cur, (size_t) T * D).rn(msg, (size_t) T * D).wn(pair, (size_t) T * 2 * D);
        ik_rec(IK_OP_CTRL_PAIR, dim3(ikf_nslice(D), T), a, sizeof(ikf_ctrl_pair_lds), rw);
        return true;
    }
    ikf_ctrl_pair_k<<<dim3(ikf_nslice(D), T), IKS_NT, 0, st>>>(cur, msg, pair, D);
    return hipGetLastError() == hipSuccess;
}

// W14: one launch per blend, row-per-block kernel for prefill (T > 16, D <= 4096)
static bool ikf_blend_pf_launch(const float * cur, const float * msg, const float * gain, const float * forget,
                                float * out, const float * nw0, const float * nw1, const float * nw2, float * normed,
                                float eps, int rows, int D, int rows_per_j, hipStream_t st) {
    const int KQ = (D / 4 + IKS_NT - 1) / IKS_NT;
    if (IK_REC) {
        const ikf_ctrl_blend_pf_args a = { cur, msg, gain, forget, out, nw0, nw1, nw2, normed, eps, D, rows_per_j };
        const int op = KQ <= 1 ? IK_OP_CTRL_BLEND_PF1 : KQ == 2 ? IK_OP_CTRL_BLEND_PF2 : KQ == 3 ? IK_OP_CTRL_BLEND_PF3 : IK_OP_CTRL_BLEND_PF4;
        rfp_rw rw;
        ik_blend_rw(rw, cur, msg, gain, forget, out, normed, (size_t) rows * D);
        ik_rec(op, dim3(rows), a, sizeof(ikf_ctrl_blend_pf_lds), rw);
        return true;
    }
    if (KQ <= 1)      ikf_ctrl_blend_pf_k<1><<<rows, IKS_NT, 0, st>>>(cur, msg, gain, forget, out, nw0, nw1, nw2, normed, eps, D, rows_per_j);
    else if (KQ == 2) ikf_ctrl_blend_pf_k<2><<<rows, IKS_NT, 0, st>>>(cur, msg, gain, forget, out, nw0, nw1, nw2, normed, eps, D, rows_per_j);
    else if (KQ == 3) ikf_ctrl_blend_pf_k<3><<<rows, IKS_NT, 0, st>>>(cur, msg, gain, forget, out, nw0, nw1, nw2, normed, eps, D, rows_per_j);
    else              ikf_ctrl_blend_pf_k<4><<<rows, IKS_NT, 0, st>>>(cur, msg, gain, forget, out, nw0, nw1, nw2, normed, eps, D, rows_per_j);
    return hipGetLastError() == hipSuccess;
}

bool ikf_ctrl_blend(const float * cur, const float * msg, const float * gain, const float * forget, float * out,
                    const float * norm_w, float * normed, float eps, int T, int D, hipStream_t st) {
    if (!cur || !msg || !gain || !forget || (!out && !normed) || !ikf_small_ok_TD(T, D)) return false;
    if (T > IKS_PF_MIN_T && D <= 4096 && (D % 4) == 0) {
        return ikf_blend_pf_launch(cur, msg, gain, forget, out, norm_w, nullptr, nullptr, normed, eps, T, D, 0, st);
    }
    if (!IK_REC && ikf_pm1blk_on() && D <= 4096 && (D % 4) == 0) {
        return ikf_blend_pf_launch(cur, msg, gain, forget, out, norm_w, nullptr, nullptr, normed, eps, T, D, 0, st);
    }
    if (IK_REC) {
        const ikf_ctrl_blend_args a = { cur, msg, gain, forget, out, norm_w, normed, eps, D };
        rfp_rw rw;
        ik_blend_rw(rw, cur, msg, gain, forget, out, normed, (size_t) T * D);
        ik_rec(IK_OP_CTRL_BLEND, dim3(ikf_nslice(D), T), a, sizeof(ikf_ctrl_blend_lds), rw);
        return true;
    }
    ikf_ctrl_blend_k<<<dim3(ikf_nslice(D), T), IKS_NT, 0, st>>>(cur, msg, gain, forget, out, norm_w, normed, eps, D);
    return hipGetLastError() == hipSuccess;
}

// ---- IKF_CTRL_GFO (prefill): gain / forget GEMMs (K = 64, bf16 WMMA in k order 0..63 from zero, the rocBLAS
// MT16x16x32 one-wave order) fused with the blend: o = cur - tanh(forget) cur + tanh(gain) msg written once (no GA / GF
// round trip), then the unchanged row norm reads o (ikf_ctrl_blend_pf_k<KQ, true>). Rows r of [nc * rows_per_w]: weights
// of controller r / rows_per_w. Block: 16 * NG tokens x all D channels; wave w: channel tiles w, w + 8, ...
typedef short ikg_s8 __attribute__((ext_vector_type(8)));
typedef float ikg_f8 __attribute__((ext_vector_type(8)));
struct ikf_gfo_w { const uint16_t * g[3]; const uint16_t * f[3]; };
template <int NG>
__global__ void __launch_bounds__(256) ikf_ctrl_gfo_k(const uint16_t * __restrict__ gt, int gt_ld, ikf_gfo_w w,
                                                      const float * __restrict__ cur, const float * __restrict__ msg,
                                                      float * __restrict__ o, int rows, int rows_per_w, int D) {
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, r = lane & 15, h = lane >> 4;
    // blocks tile each controller's rows separately (a block never straddles two controllers): nbt blocks per controller
    const int per = rows_per_w > 0 ? rows_per_w : rows, nbt = (per + 16 * NG - 1) / (16 * NG);
    const int j = (int) blockIdx.x / nbt;
    const int r0 = j * per + ((int) blockIdx.x % nbt) * 16 * NG;
    rows = j * per + per < rows ? j * per + per : rows;   // row limit of this block's controller
    const uint16_t * __restrict__ Wg = w.g[j];
    const uint16_t * __restrict__ Wf = w.f[j];
    ikg_s8 xb[NG][4];
    bool ok[NG];
#pragma unroll
    for (int n = 0; n < NG; ++n) {
        const int tr = r0 + 16 * n + r;
        ok[n] = tr < rows;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint4 v = ok[n] ? *reinterpret_cast<const uint4 *>(gt + (size_t) tr * gt_ld + 16 * s + 8 * h) : make_uint4(0, 0, 0, 0);
            xb[n][s] = __builtin_bit_cast(ikg_s8, v);
        }
    }
    for (int ct = wave; ct < D / 16; ct += 8) {
        const int c = ct * 16 + r;   // A row: output channel c, k 16 s + 8 h + [0, 8)
        ikg_s8 ag[4], af[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            ag[s] = __builtin_bit_cast(ikg_s8, *reinterpret_cast<const uint4 *>(Wg + (size_t) c * 64 + 16 * s + 8 * h));
            af[s] = __builtin_bit_cast(ikg_s8, *reinterpret_cast<const uint4 *>(Wf + (size_t) c * 64 + 16 * s + 8 * h));
        }
#pragma unroll
        for (int n = 0; n < NG; ++n) {
            ikg_f8 dg, df;
#pragma unroll
            for (int i = 0; i < 8; ++i) { dg[i] = 0.0f; df[i] = 0.0f; }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                dg = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ag[s], xb[n][s], dg);
                df = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af[s], xb[n][s], df);
            }
            if (!ok[n]) continue;
            // D: lane (r, h) holds channels ct * 16 + 8 h + i of token r0 + 16 n + r
            const size_t base = (size_t) (r0 + 16 * n + r) * D + ct * 16 + 8 * h;
            const float4 * c4 = reinterpret_cast<const float4 *>(cur + base);
            const float4 * m4 = reinterpret_cast<const float4 *>(msg + base);
            float4 * o4 = reinterpret_cast<float4 *>(o + base);
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const float4 cc = c4[q], m = m4[q];
                const float4 g = make_float4(dg[4 * q], dg[4 * q + 1], dg[4 * q + 2], dg[4 * q + 3]);
                const float4 f = make_float4(df[4 * q], df[4 * q + 1], df[4 * q + 2], df[4 * q + 3]);
                float4 y;
                y.x = cc.x - tanhf(f.x) * cc.x + tanhf(g.x) * m.x;
                y.y = cc.y - tanhf(f.y) * cc.y + tanhf(g.y) * m.y;
                y.z = cc.z - tanhf(f.z) * cc.z + tanhf(g.z) * m.z;
                y.w = cc.w - tanhf(f.w) * cc.w + tanhf(g.w) * m.w;
                o4[q] = y;
            }
        }
    }
}

// gt16: bf16 [rows][gt_ld] (K = 64 used); wg / wf: bf16 [D][64] per controller (nc of them, controller of row r =
// r / rows_per_w, rows_per_w = 0: one). o: [rows][D] scratch for the blended rows. Then the norm into normed with
// nw0..nw2 / rows_per_j exactly as ikf_blend_pf_launch (out optional: o is copied there by the norm pass).
bool ikf_ctrl_gfo(const uint16_t * gt16, int gt_ld, const uint16_t * const * wg, const uint16_t * const * wf, int nc,
                  const float * cur, const float * msg, float * o, const float * nw0, const float * nw1, const float * nw2,
                  float * normed, float eps, int rows, int rows_per_w, int rows_per_j, int D, hipStream_t st) {
#define GFO_NO(c) do { (void) (c); return false; } while (0)   // declined: the caller runs the gain/forget GEMMs
    if (IK_REC || !gt16 || !wg || !wf || nc < 1 || nc > 3 || !cur || !msg || !o || !normed) GFO_NO("args");
    if (rows <= IKS_PF_MIN_T || (D % 16) != 0 || D > 4096 || gt_ld < 64 || (gt_ld % 8) != 0) GFO_NO("shape");
    static const int ng = [] { const char * e = getenv("IKF_CTRL_GFO_NG"); return e ? atoi(e) : 2; }();
    const int tb = 16 * (ng == 1 ? 1 : 2);
    if (rows_per_w < 0 || (rows_per_w > 0 && rows != nc * rows_per_w)) GFO_NO("rpw");
    ikf_gfo_w w{};
    for (int i = 0; i < 3; ++i) { w.g[i] = wg[i < nc ? i : 0]; w.f[i] = wf[i < nc ? i : 0]; if (!w.g[i] || !w.f[i]) GFO_NO("w"); }
    const int per = rows_per_w > 0 ? rows_per_w : rows;
    const unsigned int nb = (unsigned int) ((rows_per_w > 0 ? nc : 1) * ((per + tb - 1) / tb));
    if (ng == 1) ikf_ctrl_gfo_k<1><<<nb, 256, 0, st>>>(gt16, gt_ld, w, cur, msg, o, rows, rows_per_w, D);
    else         ikf_ctrl_gfo_k<2><<<nb, 256, 0, st>>>(gt16, gt_ld, w, cur, msg, o, rows, rows_per_w, D);
    if (hipError_t e = hipGetLastError(); e != hipSuccess) { fprintf(stderr, "ikf_ctrl_gfo: gfo launch %s\n", hipGetErrorString(e)); return false; }
    const int KQ = (D / 4 + IKS_NT - 1) / IKS_NT;
    if (KQ <= 1)      ikf_ctrl_blend_pf_k<1, true><<<rows, IKS_NT, 0, st>>>(o, nullptr, nullptr, nullptr, nullptr, nw0, nw1, nw2, normed, eps, D, rows_per_j);
    else if (KQ == 2) ikf_ctrl_blend_pf_k<2, true><<<rows, IKS_NT, 0, st>>>(o, nullptr, nullptr, nullptr, nullptr, nw0, nw1, nw2, normed, eps, D, rows_per_j);
    else if (KQ == 3) ikf_ctrl_blend_pf_k<3, true><<<rows, IKS_NT, 0, st>>>(o, nullptr, nullptr, nullptr, nullptr, nw0, nw1, nw2, normed, eps, D, rows_per_j);
    else              ikf_ctrl_blend_pf_k<4, true><<<rows, IKS_NT, 0, st>>>(o, nullptr, nullptr, nullptr, nullptr, nw0, nw1, nw2, normed, eps, D, rows_per_j);
    return hipGetLastError() == hipSuccess;
}

// rows = 3*T stacked [3][T][D]; row r uses norm_w[r / T]. normed required, out optional.
bool ikf_ctrl_blend3(const float * cur, const float * msg, const float * gain, const float * forget, float * out,
                     const float * const * norm_w, float * normed, float eps, int T, int D, hipStream_t st) {
    if (!cur || !msg || !gain || !forget || !normed || !norm_w || !norm_w[0] || !norm_w[1] || !norm_w[2] ||
        !ikf_small_ok_TD(T, D)) {
        return false;
    }
    if (T > IKS_PF_MIN_T && D <= 4096 && (D % 4) == 0) {
        return ikf_blend_pf_launch(cur, msg, gain, forget, out, norm_w[0], norm_w[1], norm_w[2], normed, eps, 3 * T, D, T, st);
    }
    if (IK_REC) {
        const ikf_ctrl_blend3_args a = { cur, msg, gain, forget, out, norm_w[0], norm_w[1], norm_w[2], normed, eps, T, D };
        rfp_rw rw;
        ik_blend_rw(rw, cur, msg, gain, forget, out, normed, (size_t) 3 * T * D);
        ik_rec(IK_OP_CTRL_BLEND3, dim3(ikf_nslice(D), 3 * T), a, sizeof(ikf_ctrl_blend3_lds), rw);
        return true;
    }
    ikf_ctrl_blend3_k<<<dim3(ikf_nslice(D), 3 * T), IKS_NT, 0, st>>>(cur, msg, gain, forget, out, norm_w[0], norm_w[1],
                                                                  norm_w[2], normed, eps, T, D);
    return hipGetLastError() == hipSuccess;
}
// ---- IKF_CTRL_FUSED=1: controller down GEMV, gain/forget GEMV, blend and row norm in one launch (nc = 1 or 3) ----
// Grid IKCF_G blocks x IKCF_NT threads, every block handles all T tokens. Phase 1: block b computes down rows
// b, b+G, ... of each controller. Barrier. Phase 2: block b computes channels [b*CH, (b+1)*CH) of gain / forget, the
// blend, and its sum of squares per token. Barrier. Each block norms its channels with the sum of the G partials.
// Weights: BF16 or ML8 (e4m3 bytes per row, then fp16 scale per 32 values), one type per call. Blocks must be
// co-resident (host check). Optional copy (cp_src -> cp_dst, block push) runs in phase 1.
#define IKCF_G  64
#define IKCF_NT 256
#define IKCF_NW (IKCF_NT / 32)
#define IKCF_MT IKF_MS_T

__device__ unsigned int ikf_cf_ctr[4];                 // [0] arrive, [1] exit (barrier 1); [2], [3] barrier 2
__device__ float ikf_cf_part[3][IKCF_G][IKCF_MT];       // sum of squares per block [controller][block][token]

struct ikf_cf_p {
    const float * raw; const float * msg; const float * pair; float * gt; float * out; float * normed;
    const float * cp_src; float * cp_dst; int64_t cp_n;
    const float * norm_w[3]; const void * wd[3]; const void * wg[3]; const void * wf[3];
    float eps; int nc, T, D, R;
    int ksl, rb, gfch;   // IKF_CTRL_FUSED=2 knobs (mode 1: unused)
};

__device__ __forceinline__ float ikcf_h2f(uint16_t b) {
    __half h;
    __builtin_memcpy(&h, &b, sizeof(b));
    return __half2float(h);
}

// one weight chunk of EL values (BF16: 8, ML8: 16) to floats, unscaled
template <int WT> __device__ __forceinline__ void ikcf_unpack(const uint4 & v, float * w);
template <> __device__ __forceinline__ void ikcf_unpack<IKF_W_BF16>(const uint4 & v, float * w) {
    w[0] = __uint_as_float(v.x << 16); w[1] = __uint_as_float(v.x & 0xffff0000u);
    w[2] = __uint_as_float(v.y << 16); w[3] = __uint_as_float(v.y & 0xffff0000u);
    w[4] = __uint_as_float(v.z << 16); w[5] = __uint_as_float(v.z & 0xffff0000u);
    w[6] = __uint_as_float(v.w << 16); w[7] = __uint_as_float(v.w & 0xffff0000u);
}
template <> __device__ __forceinline__ void ikcf_unpack<IKF_W_ML8>(const uint4 & v, float * w) {
    const uint32_t u[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        w[4 * i + 0] = __builtin_amdgcn_cvt_f32_fp8((int) u[i], 0);
        w[4 * i + 1] = __builtin_amdgcn_cvt_f32_fp8((int) u[i], 1);
        w[4 * i + 2] = __builtin_amdgcn_cvt_f32_fp8((int) u[i], 2);
        w[4 * i + 3] = __builtin_amdgcn_cvt_f32_fp8((int) u[i], 3);
    }
}

// grid barrier: all blocks arrive on ctr[0], wait; the last block out resets ctr[0] and ctr[1]
__device__ __forceinline__ void ikcf_barrier(unsigned int * ctr) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        __hip_atomic_fetch_add(&ctr[0], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        const unsigned long long t0 = (unsigned long long) wall_clock64();
        while (__hip_atomic_load(&ctr[0], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < (unsigned int) IKCF_G) {
            if ((unsigned long long) wall_clock64() - t0 > IKF_SPIN_TICKS) {
                __hip_atomic_fetch_add(&ikf_spin_timeouts, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
        if (__hip_atomic_fetch_add(&ctr[1], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == (unsigned int) IKCF_G - 1) {
            __hip_atomic_store(&ctr[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&ctr[1], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();
    __threadfence();
}

// dot of one weight row (rows x R, row c) with x[0..R): BF16 or ML8 (scale table after all rows' bytes)
template <int WT>
__device__ __forceinline__ float ikcf_row_dot(const void * W, int rows, int R, int c, const float * x) {
    constexpr int EL = WT == IKF_W_ML8 ? 16 : 8;
    constexpr int BPE = WT == IKF_W_ML8 ? 1 : 2;
    const uint8_t * base = static_cast<const uint8_t *>(W) + (size_t) c * R * BPE;
    const uint4 * w4 = reinterpret_cast<const uint4 *>(base);
    const uint16_t * sc_tab = reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(W) + (size_t) rows * R);
    float s_tot = 0.0f;
    for (int kc = 0; kc < R / EL; ++kc) {
        float w[EL];
        ikcf_unpack<WT>(w4[kc], w);
        float s = 0.0f;
#pragma unroll
        for (int q = 0; q < EL; ++q) s += w[q] * x[kc * EL + q];
        if (WT == IKF_W_ML8) s *= ikcf_h2f(sc_tab[(size_t) c * (R / 32) + (kc * EL) / 32]);
        s_tot += s;
    }
    return s_tot;
}

template <int WT>
__global__ void __launch_bounds__(IKCF_NT) ikf_ctrl_fused_k(const ikf_cf_p a) {
    extern __shared__ float sh[];
    constexpr int EL = WT == IKF_W_ML8 ? 16 : 8;
    constexpr int BPE = WT == IKF_W_ML8 ? 1 : 2;
    const int tid = threadIdx.x, b = blockIdx.x, lane = tid & 31, w = tid >> 5;
    const int nc = a.nc, T = a.T, D = a.D, R = a.R, K = 2 * D, K16 = K / EL, TD = T * D;
    const int CH = (D + IKCF_G - 1) / IKCF_G;
    float * s_red = sh;                        // [IKCF_NW][IKCF_MT]
    float * s_gt  = s_red + IKCF_NW * IKCF_MT; // [T][R]
    float * s_o   = s_gt + IKCF_MT * R;        // [nc][CH][T]
    float * s_r   = s_o + nc * CH * IKCF_MT;   // [nc][T]

    if (a.cp_dst) {
        for (int64_t i = (int64_t) b * IKCF_NT + tid; i < a.cp_n; i += (int64_t) IKCF_G * IKCF_NT) a.cp_dst[i] = a.cp_src[i];
    }

    // phase 1: down rows r = b, b+G, ... of every controller, all tokens (weights read once per block)
    for (int j = 0; j < nc; ++j) {
        const float * pr = a.pair + (size_t) j * 2 * TD;
        const uint8_t * W = static_cast<const uint8_t *>(a.wd[j]);
        const uint16_t * sc_tab = reinterpret_cast<const uint16_t *>(W + (size_t) R * K);
        for (int r = b; r < R; r += IKCF_G) {
            const uint4 * w4 = reinterpret_cast<const uint4 *>(W + (size_t) r * K * BPE);
            float acc[IKCF_MT];
#pragma unroll
            for (int t = 0; t < IKCF_MT; ++t) acc[t] = 0.0f;
            for (int kc = tid; kc < K16; kc += IKCF_NT) {
                float wk[EL];
                ikcf_unpack<WT>(w4[kc], wk);
                const int k0 = kc * EL;
                const float sc = WT == IKF_W_ML8 ? ikcf_h2f(sc_tab[(size_t) r * (K / 32) + k0 / 32]) : 1.0f;
#pragma unroll
                for (int t = 0; t < IKCF_MT; ++t) {
                    if (t < T) {
                        float s = 0.0f;
                        const float4 * xp = reinterpret_cast<const float4 *>(pr + (size_t) t * K + k0);
#pragma unroll
                        for (int q = 0; q < EL / 4; ++q) {
                            const float4 xv = xp[q];
                            s += wk[4 * q] * xv.x + wk[4 * q + 1] * xv.y + wk[4 * q + 2] * xv.z + wk[4 * q + 3] * xv.w;
                        }
                        acc[t] = WT == IKF_W_ML8 ? fmaf(sc, s, acc[t]) : acc[t] + s;
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < IKCF_MT; ++t) {
                const float v = ikf_wsum(acc[t]);
                if (lane == 0) s_red[w * IKCF_MT + t] = v;
            }
            __syncthreads();
            if (tid < T) {
                float s = 0.0f;
                for (int q = 0; q < IKCF_NW; ++q) s += s_red[q * IKCF_MT + tid];
                a.gt[(size_t) j * T * R + (size_t) tid * R + r] = s;
            }
            __syncthreads();
        }
    }
    ikcf_barrier(ikf_cf_ctr);

    // phase 2: channels [b*CH, (b+1)*CH) of gain / forget (rows of the [D][R] weights), blend, partial sums
    for (int j = 0; j < nc; ++j) {
        for (int i = tid; i < T * R; i += IKCF_NT) s_gt[i] = a.gt[(size_t) j * T * R + i];
        __syncthreads();
        const float * raw = a.raw + (size_t) j * TD;
        const float * msg = a.msg + (size_t) j * TD;
        for (int idx = tid; idx < CH * T; idx += IKCF_NT) {
            const int cl = idx / T, t = idx - cl * T, c = b * CH + cl;
            float o = 0.0f;
            if (c < D) {
                const float * x = s_gt + t * R;
                const float g = ikcf_row_dot<WT>(a.wg[j], D, R, c, x);
                const float f = ikcf_row_dot<WT>(a.wf[j], D, R, c, x);
                const float cu = raw[(size_t) t * D + c], mg = msg[(size_t) t * D + c];
                o = cu - tanhf(f) * cu + tanhf(g) * mg;
                if (a.out) a.out[(size_t) j * TD + (size_t) t * D + c] = o;
            }
            s_o[(j * CH + cl) * T + t] = o;
        }
        __syncthreads();
        if (tid < T) {
            float s = 0.0f;
            for (int cl = 0; cl < CH; ++cl) {
                const float o = s_o[(j * CH + cl) * T + tid];
                s += o * o;
            }
            ikf_cf_part[j][b][tid] = s;
        }
        __syncthreads();
    }
    ikcf_barrier(ikf_cf_ctr + 2);

    // norm: row scale r[j][t] from the G partials (fixed order), then the normed write for this block's channels
    if (tid < nc * T) {
        const int j = tid / T, t = tid - j * T;
        float v = 0.0f;
        for (int g = 0; g < IKCF_G; ++g) v += ikf_cf_part[j][g][t];
        s_r[tid] = rsqrtf(v / (float) D + a.eps);
    }
    __syncthreads();
    for (int j = 0; j < nc; ++j) {
        const float * nw = a.norm_w[j];
        float * nrm = a.normed + (size_t) j * TD;
        for (int idx = tid; idx < CH * T; idx += IKCF_NT) {
            const int cl = idx / T, t = idx - cl * T, c = b * CH + cl;
            if (c < D) {
                const float y = s_o[(j * CH + cl) * T + t] * s_r[j * T + t];
                nrm[(size_t) t * D + c] = nw ? y * nw[c] : y;
            }
        }
    }
}

static bool ikcf_coresident(size_t lds) {
    // per device: the cap and the lds it was computed for
    static int cap_tab[RFP_DEV_SLOTS] = {};
    static size_t cap_lds_tab[RFP_DEV_SLOTS] = {};
    const int dv = rfp_dev_slot();
    if (dv < 0) return false;
    int & cap = cap_tab[dv];
    size_t & cap_lds = cap_lds_tab[dv];
    if (cap == 0 || cap_lds != lds) {
        int dev = dv, n = 0, per = 0;
        if (hipDeviceGetAttribute(&n, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess) return false;
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&per, ikf_ctrl_fused_k<IKF_W_ML8>, IKCF_NT, lds) != hipSuccess || per < 1) per = 1;
        cap = n * per;
        cap_lds = lds;
    }
    return cap >= IKCF_G;
}

// nc controllers (1 or 3), T <= IKF_MS_T tokens. raw/msg/out/normed: stride T*D per controller; pair: stride 2*T*D;
// gt (scratch): stride T*R. wd [nc] down [R][2D], wg / wf [nc] gain / forget [D][R], all of weight type wtype
// (IKF_W_BF16 or IKF_W_ML8). out may be null. cp_src/cp_dst: optional copy of cp_n floats (null: none).
extern "C" bool ikf_ctrl_fused(int nc, const float * raw, const float * msg, const float * pair, float * gt, float * out,
                               float * normed, const float * const * norm_w, const void * const * wd, const void * const * wg,
                               const void * const * wf, int wtype, const float * cp_src, float * cp_dst, int64_t cp_n,
                               float eps, int T, int D, int R, hipStream_t st) {
    if (!raw || !msg || !pair || !gt || !normed || !norm_w || !wd || !wg || !wf) return false;
    if (cp_dst && (!cp_src || cp_n <= 0)) return false;
    if (nc < 1 || nc > 3 || T < 1 || T > IKCF_MT || D < 8 || (D % 32) != 0 || R < 32 || (R % 32) != 0 || R > 256) return false;
    if (wtype != IKF_W_BF16 && wtype != IKF_W_ML8) return false;
    if (IK_REC) return false;
    const int CH = (D + IKCF_G - 1) / IKCF_G;
    const size_t lds = (size_t) (IKCF_NW * IKCF_MT + IKCF_MT * R + nc * CH * IKCF_MT + nc * IKCF_MT) * sizeof(float);
    if (lds > 65536 || !ikcf_coresident(lds)) return false;
    ikf_cf_p p = {};
    p.raw = raw; p.msg = msg; p.pair = pair; p.gt = gt; p.out = out; p.normed = normed; p.eps = eps;
    p.cp_src = cp_src; p.cp_dst = cp_dst; p.cp_n = cp_dst ? cp_n : 0;
    p.nc = nc; p.T = T; p.D = D; p.R = R;
    for (int j = 0; j < nc; ++j) {
        if (!norm_w[j] || !wd[j] || !wg[j] || !wf[j]) return false;
        p.norm_w[j] = norm_w[j];
        p.wd[j] = wd[j];
        p.wg[j] = wg[j];
        p.wf[j] = wf[j];
    }
    if (wtype == IKF_W_ML8) ikf_ctrl_fused_k<IKF_W_ML8><<<IKCF_G, IKCF_NT, lds, st>>>(p);
    else                    ikf_ctrl_fused_k<IKF_W_BF16><<<IKCF_G, IKCF_NT, lds, st>>>(p);
    return hipGetLastError() == hipSuccess;
}

// ---- IKF_CTRL_FUSED=2: three launches per controller call, no grid barrier ----
// down: grid (K/KSL splits, R/RB row groups, nc); per-split partials; the last-arriving block of a row group reduces
//       its RB rows over the splits (fixed order) into GT.
// gf:   grid (ceil(D/GFCH), nc), block GFCH threads: gain / forget rows + blend (writes out) + sum of squares per block.
// norm: grid (ceil(D/256), nc), row scale from the block partials (fixed order), normed = out * r * norm_w.
// Runtime knobs (read once per process, defaults in brackets): IKF_CF2_KSL [256] in {32,64,128,256};
// IKF_CF2_RB [64] in {8,16,32,64} (rows per down block); IKF_CF2_GFCH [128] in {16,32,64,128,256}.
#define IKC2_KSMAX 160   // K/KSL splits (K/32 = 144 at KSL 32, D 2304)
#define IKC2_RGMAX 64    // row groups per controller
#define IKC2_BMAX  160   // gf blocks (ceil(D/16) = 144 at GFCH 16, D 2304)
#define IKC2_NB    256   // channels per norm block
__device__ float ikc2_pdown[3][IKC2_KSMAX][IKF_MS_T][64];        // [controller][K split][token][row]
__device__ unsigned int ikc2_cnt[3 * IKC2_RGMAX];                 // arrivals per (controller, row group)
__device__ float ikc2_pss[3][IKC2_BMAX][IKF_MS_T];                // [controller][gf block][token] sum of squares

template <int WT>
__global__ void __launch_bounds__(256) ikf_cf2_down_k(const ikf_cf_p a) {
    extern __shared__ float sh[];   // xs [T][ksl]
    __shared__ unsigned int s_last;
    constexpr int EL  = WT == IKF_W_ML8 ? 16 : 8;
    constexpr int BPE = WT == IKF_W_ML8 ? 1 : 2;
    const int tid = threadIdx.x, ks = blockIdx.x, rg = blockIdx.y, j = blockIdx.z;
    const int nks = gridDim.x;
    const int T = a.T, D = a.D, R = a.R, K = 2 * D;
    const int KSL = a.ksl, RB = a.rb, CPR = KSL / EL;
    const float * pr = a.pair + (size_t) j * 2 * T * D;
    if (a.cp_dst && j == 0 && rg == 0) {   // block push: copied once, by the blocks of controller 0, row group 0
        for (int64_t i = (int64_t) ks * 256 + tid; i < a.cp_n; i += (int64_t) nks * 256) a.cp_dst[i] = a.cp_src[i];
    }
    for (int i = tid; i < T * KSL; i += 256) {
        const int t = i / KSL, q = i - t * KSL;
        sh[i] = pr[(size_t) t * K + ks * KSL + q];
    }
    __syncthreads();
    const uint8_t * W = static_cast<const uint8_t *>(a.wd[j]);
    const uint16_t * sc_tab = reinterpret_cast<const uint16_t *>(W + (size_t) R * K);
    const int total = RB * CPR, iters = (total + 255) / 256;
    for (int it = 0; it < iters; ++it) {
        const int item = it * 256 + tid;
        const bool valid = item < total;   // whole CPR groups are valid or not (total is a multiple of CPR)
        const int rl = valid ? item / CPR : 0, kc = valid ? item - rl * CPR : 0;
        const int row = rg * RB + rl;
        const int k0 = ks * KSL + kc * EL;
        float wk[EL];
#pragma unroll
        for (int q = 0; q < EL; ++q) wk[q] = 0.0f;
        if (valid) {
            const uint4 wv = *reinterpret_cast<const uint4 *>(W + (size_t) row * K * BPE + (size_t) k0 * BPE);
            ikcf_unpack<WT>(wv, wk);
        }
        const float sc = (valid && WT == IKF_W_ML8) ? ikcf_h2f(sc_tab[(size_t) row * (K / 32) + k0 / 32]) : 1.0f;
        float v[IKCF_MT];
#pragma unroll
        for (int t = 0; t < IKCF_MT; ++t) {
            v[t] = 0.0f;
            if (valid && t < T) {
                const float4 * xp = reinterpret_cast<const float4 *>(sh + t * KSL + kc * EL);
                float s = 0.0f;
#pragma unroll
                for (int q = 0; q < EL / 4; ++q) {
                    const float4 xv = xp[q];
                    s += wk[4 * q] * xv.x + wk[4 * q + 1] * xv.y + wk[4 * q + 2] * xv.z + wk[4 * q + 3] * xv.w;
                }
                v[t] = WT == IKF_W_ML8 ? sc * s : s;
            }
        }
        for (int off = CPR / 2; off > 0; off >>= 1) {
#pragma unroll
            for (int t = 0; t < IKCF_MT; ++t) v[t] += __shfl_xor(v[t], off, 32);
        }
        if (valid && kc == 0) {
#pragma unroll
            for (int t = 0; t < IKCF_MT; ++t) {
                if (t < T) ikc2_pdown[j][ks][t][row] = v[t];
            }
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const unsigned int prev = __hip_atomic_fetch_add(&ikc2_cnt[j * IKC2_RGMAX + rg], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = prev + 1u == (unsigned int) nks ? 1u : 0u;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    for (int idx = tid; idx < T * RB; idx += 256) {
        const int t = idx / RB, row = rg * RB + idx - t * RB;
        float s = 0.0f;
        for (int k = 0; k < nks; ++k) s += ikc2_pdown[j][k][t][row];
        a.gt[(size_t) j * T * R + (size_t) t * R + row] = s;
    }
    if (tid == 0) __hip_atomic_store(&ikc2_cnt[j * IKC2_RGMAX + rg], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

template <int WT>
__global__ void __launch_bounds__(256) ikf_cf2_gf_k(const ikf_cf_p a) {
    extern __shared__ float sh[];   // s_gt [T][R], s_o [T][GFCH]
    const int GFCH = blockDim.x;
    const int tid = threadIdx.x, b = blockIdx.x, j = blockIdx.y;
    const int T = a.T, D = a.D, R = a.R, TD = T * D;
    float * s_gt = sh;
    float * s_o  = sh + T * R;
    for (int i = tid; i < T * R; i += GFCH) s_gt[i] = a.gt[(size_t) j * T * R + i];
    __syncthreads();
    const int c = b * GFCH + tid;
    const float * raw = a.raw + (size_t) j * TD;
    const float * msg = a.msg + (size_t) j * TD;
    for (int t = 0; t < T; ++t) {
        float o = 0.0f;
        if (c < D) {
            const float * x = s_gt + t * R;
            const float g = ikcf_row_dot<WT>(a.wg[j], D, R, c, x);
            const float f = ikcf_row_dot<WT>(a.wf[j], D, R, c, x);
            const float cu = raw[(size_t) t * D + c], mg = msg[(size_t) t * D + c];
            o = cu - tanhf(f) * cu + tanhf(g) * mg;
            a.out[(size_t) j * TD + (size_t) t * D + c] = o;
        }
        s_o[t * GFCH + tid] = o;
    }
    __syncthreads();
    for (int t = tid; t < T; t += GFCH) {
        float s = 0.0f;
        for (int cl = 0; cl < GFCH; ++cl) {
            const float o = s_o[t * GFCH + cl];
            s += o * o;
        }
        ikc2_pss[j][b][t] = s;
    }
}

__global__ void __launch_bounds__(IKC2_NB) ikf_cf2_norm_k(const ikf_cf_p a, int nblk) {
    extern __shared__ float sh[];   // s_r [T]
    const int tid = threadIdx.x, b = blockIdx.x, j = blockIdx.y;
    const int T = a.T, D = a.D, TD = T * D;
    if (tid < T) {
        float v = 0.0f;
        for (int g = 0; g < nblk; ++g) v += ikc2_pss[j][g][tid];
        sh[tid] = rsqrtf(v / (float) D + a.eps);
    }
    __syncthreads();
    const float * nw = a.norm_w[j];
    const float * o = a.out + (size_t) j * TD;
    float * nrm = a.normed + (size_t) j * TD;
    for (int idx = tid; idx < T * IKC2_NB; idx += IKC2_NB) {
        const int t = idx / IKC2_NB, c = b * IKC2_NB + idx - t * IKC2_NB;
        if (c < D) {
            const float y = o[(size_t) t * D + c] * sh[t];
            nrm[(size_t) t * D + c] = nw ? y * nw[c] : y;
        }
    }
}

// Mode 2 host wrapper (same arguments as ikf_ctrl_fused; out is required). No spin, no co-residency requirement.
static int ikc2_env(const char * name, int def) {
    const char * e = getenv(name);
    return e ? atoi(e) : def;
}

extern "C" bool ikf_ctrl_fused2(int nc, const float * raw, const float * msg, const float * pair, float * gt, float * out,
                                float * normed, const float * const * norm_w, const void * const * wd, const void * const * wg,
                                const void * const * wf, int wtype, const float * cp_src, float * cp_dst, int64_t cp_n,
                                float eps, int T, int D, int R, hipStream_t st) {
    if (!raw || !msg || !pair || !gt || !out || !normed || !norm_w || !wd || !wg || !wf) return false;
    if (cp_dst && (!cp_src || cp_n <= 0)) return false;
    static const int ksl_env  = ikc2_env("IKF_CF2_KSL", 256);
    static const int rb_env   = ikc2_env("IKF_CF2_RB", 64);
    static const int gfch_env = ikc2_env("IKF_CF2_GFCH", 128);
    const int K = 2 * D;
    const int ksl = ksl_env, rb = rb_env, gfch = gfch_env;
    const bool ok_ksl  = ksl == 32 || ksl == 64 || ksl == 128 || ksl == 256;
    const bool ok_rb   = rb == 8 || rb == 16 || rb == 32 || rb == 64;
    const bool ok_gfch = gfch == 16 || gfch == 32 || gfch == 64 || gfch == 128 || gfch == 256;
    if (!ok_ksl || !ok_rb || !ok_gfch) return false;
    if (nc < 1 || nc > 3 || T < 1 || T > IKCF_MT || D < 32 || (D % 32) != 0 || R > 64 || (R % rb) != 0) return false;
    if (K % ksl != 0 || K / ksl > IKC2_KSMAX || R / rb > IKC2_RGMAX) return false;
    if ((D + gfch - 1) / gfch > IKC2_BMAX) return false;
    if (wtype != IKF_W_BF16 && wtype != IKF_W_ML8) return false;
    if (IK_REC) return false;
    ikf_cf_p p = {};
    p.raw = raw; p.msg = msg; p.pair = pair; p.gt = gt; p.out = out; p.normed = normed; p.eps = eps;
    p.cp_src = cp_src; p.cp_dst = cp_dst; p.cp_n = cp_dst ? cp_n : 0;
    p.nc = nc; p.T = T; p.D = D; p.R = R; p.ksl = ksl; p.rb = rb; p.gfch = gfch;
    for (int j = 0; j < nc; ++j) {
        if (!norm_w[j] || !wd[j] || !wg[j] || !wf[j]) return false;
        p.norm_w[j] = norm_w[j];
        p.wd[j] = wd[j];
        p.wg[j] = wg[j];
        p.wf[j] = wf[j];
    }
    const dim3 g1(K / ksl, R / rb, nc);
    const size_t lds1 = (size_t) T * ksl * sizeof(float);
    if (wtype == IKF_W_ML8) ikf_cf2_down_k<IKF_W_ML8><<<g1, 256, lds1, st>>>(p);
    else                    ikf_cf2_down_k<IKF_W_BF16><<<g1, 256, lds1, st>>>(p);
    const int nblk = (D + gfch - 1) / gfch;
    const dim3 g2(nblk, nc);
    const size_t lds2 = (size_t) (T * R + T * gfch) * sizeof(float);
    if (wtype == IKF_W_ML8) ikf_cf2_gf_k<IKF_W_ML8><<<g2, gfch, lds2, st>>>(p);
    else                    ikf_cf2_gf_k<IKF_W_BF16><<<g2, gfch, lds2, st>>>(p);
    const dim3 g3((D + IKC2_NB - 1) / IKC2_NB, nc);
    ikf_cf2_norm_k<<<g3, IKC2_NB, (size_t) T * sizeof(float), st>>>(p, nblk);
    return hipGetLastError() == hipSuccess;
}

template <int SC>
__global__ void __launch_bounds__(256) ikf_kv_quant_k(const float * __restrict__ kv_tmp, const int32_t * __restrict__ pos,
                                                      const uint8_t * __restrict__ lut_k, const uint8_t * __restrict__ lut_v,
                                                      uint8_t * __restrict__ kc, uint8_t * __restrict__ vc,
                                                      int C, int cap, int is_swa, const int32_t * __restrict__ ms,
                                                      int c1, uint8_t * __restrict__ kc_hi, uint8_t * __restrict__ vc_hi,
                                                      int cap_hi) {
    __shared__ ikf_kv_quant_lds<SC> s;
    const ikf_kv_quant_args a = {kv_tmp, pos, lut_k, lut_v, kc, vc, C, cap, is_swa, ms, c1, kc_hi, vc_hi, cap_hi};
    ikf_kv_quant_body<SC>(a, rfp_vb_hw(), s);
}

bool ikf_attn_prep(const struct ikf_attn_prep_args * a, int T, hipStream_t st) {
    if (!a || T < 1 || T > IKF_MAX_CHUNK) return false;
    if (!a->q || !a->k || !a->v || !a->r || !a->k_conv_w || !a->v_conv_w || !a->q_clip_w || !a->rel_clip_w ||
        !a->conv_state || !a->k_cache || !a->v_cache || !a->pos || !a->q_out || !a->r_out) return false;
    if (!a->is_swa && (!a->kdyn || !a->vdyn)) return false;
    if (a->n_head_kv <= 0 || a->n_head_kv > IKS_MAXH || a->hd <= 0 || a->hd > IKS_HDMAX || a->n_head <= 0 ||
        a->n_rel <= 0 || a->n_rel > 32) return false;
    if (a->L < 2 || a->L > IKS_MAXL || a->cap <= 0 || a->log_scale_floor <= 0) return false;
    const int C = a->n_head_kv * a->hd;
    if (a->kv_fmt == IKF_KV_ML8_4) {
        if (!a->kv_tmp || !a->k_lut || !a->v_lut || C % 256 != 0) return false;
        if (a->kv_sc != 1 && a->kv_sc != 2) return false;
    } else if (a->kv_fmt != IKF_KV_BF16) {
        return false;
    }
    const size_t shm = (size_t) 2 * a->hd * (a->L - 1) * sizeof(float);
    if (shm > IKS_PREP_SN * sizeof(float)) return false;   // ikf_attn_prep_lds bound
    if (a->ms && T > IKF_MS_T) return false;   // multi-sequence tables are decode-size only
    // KV spill (c1 > 0, full layers): ml8_4 only (bf16 rows are not routed), hi buffers required, not recorded
    if (a->c1 > 0 && !a->is_swa && (a->kv_fmt != IKF_KV_ML8_4 || !a->k_hi_cache || !a->v_hi_cache || a->cap_hi <= 0 || IK_REC))
        return false;
    if (IK_REC) {
        if (T > IKS_PF_MIN_T || a->cs) return false;   // prefill shapes are not recorded; CSFOLD is not recorded
        const size_t NHs = (size_t) a->n_head, NRs = (size_t) a->n_rel, Cs = (size_t) C, Ts = (size_t) T;
        const size_t L1 = (size_t) a->L - 1, Hs = (size_t) a->n_head_kv, Ls = (size_t) a->L;
        rfp_rw rp;   // attention prep: the segment's conv history is read and rewritten; the counters are tagged
        rp.rn(a->q, Ts * NHs * a->hd).rn(a->k, Ts * Cs).rn(a->v, Ts * Cs).rn(a->r, Ts * NHs * NRs);
        if (a->kdyn) rp.rn(a->kdyn, Ts * Hs * Ls);
        if (a->vdyn) rp.rn(a->vdyn, Ts * Hs * Ls);
        rp.rn(a->pos, Ts);
        rp.rn(a->conv_state, 2 * Cs * L1).wn(a->conv_state, 2 * Cs * L1);
        rp.wn(a->q_out, Ts * NHs * a->hd).wn(a->r_out, Ts * NHs * NRs);
        if (a->kv_fmt == IKF_KV_ML8_4) {
            rp.wn(a->kv_tmp, Ts * 2 * Cs);
        } else {
            rp.w(a->k_cache, (size_t) a->cap * C * sizeof(uint16_t)).w(a->v_cache, (size_t) a->cap * C * sizeof(uint16_t));
        }
        rp.wt(RFP_TAG_PREP_CTR);
        ik_rec(IK_OP_ATTN_PREP, dim3(a->n_head + a->n_head_kv, T), *a, sizeof(ikf_attn_prep_lds), rp);
        if (a->kv_fmt == IKF_KV_ML8_4) {
            const ikf_kv_quant_args q = { a->kv_tmp, a->pos, a->k_lut, a->v_lut, (uint8_t *) a->k_cache,
                                          (uint8_t *) a->v_cache, C, a->cap, a->is_swa, a->ms };
            rfp_rw rq;   // quantize: reads the f32 rows, writes the whole K and V cache of this visit (cap rows)
            const size_t blk = a->kv_sc == 1 ? ikf_ml8_layout<1>::BLK : ikf_ml8_layout<2>::BLK;
            const size_t cache_bytes = (size_t) a->cap * (Cs / 256) * blk;
            rq.rn(a->kv_tmp, Ts * 2 * Cs).rn(a->pos, Ts);
            rq.w(a->k_cache, cache_bytes).w(a->v_cache, cache_bytes);
            if (a->kv_sc == 1) ik_rec(IK_OP_KV_QUANT1, dim3(2 * (C / 256), T), q, sizeof(ikf_kv_quant_lds<1>), rq);
            else               ik_rec(IK_OP_KV_QUANT2, dim3(2 * (C / 256), T), q, sizeof(ikf_kv_quant_lds<2>), rq);
        }
        return true;
    }
    if (!a->ms && T > IKS_PF_MIN_T && a->kv_rot == 0 && a->hd % 32 == 0 && a->hd / 32 <= IKS_PF_PREP_HPL && a->L <= IKS_MAXL && !a->cs) {
        const int items = T * (a->n_head + a->n_head_kv);
        ikf_attn_prep_pf_k<<<(items + IKS_NW - 1) / IKS_NW, IKS_NT, 0, st>>>(*a, T);
    } else {
        // IKF_GRID_PAD=1: a dispatch of ~64000..65536 work-items costs +13 us on the R9700 and +75 us on the RX 9070 XT
        // (tests/test-xdev-ovh-bench, 2026-11-25; e.g. TP 16 roles x T 16 x 256, single 32 x T 8 x 256): one extra block
        // (returns at once, the body never sees it) moves the grid past the window. Same math.
        static const bool grid_pad = [] { const char * e = getenv("IKF_GRID_PAD"); return e && atoi(e) == 1; }();
        unsigned int gx = (unsigned int) (a->n_head + a->n_head_kv);
        const size_t wi = (size_t) gx * T * IKS_NT;
        if (grid_pad && wi > 64000 && wi <= 65536) gx += 1;
        if (a->kv_fmt == IKF_KV_ML8_4 && a->kv_sc == 2 && a->hd == 128 && ikf_kvq_fuse_on()) {
            ikf_attn_prep_fq_k<<<dim3(gx, T), IKS_NT, 0, st>>>(*a);
            return hipGetLastError() == hipSuccess;   // quantized in place: no kv_tmp, no ikf_kv_quant_k launch
        }
        ikf_attn_prep_k<<<dim3(gx, T), IKS_NT, 0, st>>>(*a);
    }
    if (a->kv_fmt == IKF_KV_ML8_4) {
        const dim3 qgrid(2 * (C / 256), T);
        if (a->kv_sc == 1)
            ikf_kv_quant_k<1><<<qgrid, 256, 0, st>>>(a->kv_tmp, a->pos, a->k_lut, a->v_lut, (uint8_t *) a->k_cache,
                                                     (uint8_t *) a->v_cache, C, a->cap, a->is_swa, a->ms,
                                                     a->c1, (uint8_t *) a->k_hi_cache, (uint8_t *) a->v_hi_cache, a->cap_hi);
        else
            ikf_kv_quant_k<2><<<qgrid, 256, 0, st>>>(a->kv_tmp, a->pos, a->k_lut, a->v_lut, (uint8_t *) a->k_cache,
                                                     (uint8_t *) a->v_cache, C, a->cap, a->is_swa, a->ms,
                                                     a->c1, (uint8_t *) a->k_hi_cache, (uint8_t *) a->v_hi_cache, a->cap_hi);
    }
    return hipGetLastError() == hipSuccess;
}

bool ikf_post_conv(const float * x, const float * conv_w, float * conv_state, int ch_offset, int n_ch_state, int L,
                   const float * res, float * out, int T, int D, hipStream_t st) {
    return ikf_post_conv_ms(x, conv_w, conv_state, ch_offset, n_ch_state, L, res, out, nullptr, 0, T, D, st);
}

bool ikf_post_conv_ms(const float * x, const float * conv_w, float * conv_state, int ch_offset, int n_ch_state, int L,
                      const float * res, float * out, const int32_t * ms, size_t conv_seq, int T, int D, hipStream_t st) {
    if (!x || !conv_w || !conv_state || !out || L < 2 || L > IKS_MAXL || D < 1 || T < 1 || T > IKF_MAX_CHUNK) return false;
    if (ms && T > IKF_MS_T) return false;
    if (ch_offset < 0 || ch_offset + D > n_ch_state) return false;
    if (ikf_nslice(D) > IKS_MAXSL) return false;
    ikf_pc_p p = {};
    p.x = x; p.w = conv_w; p.st = conv_state; p.res = res; p.out = out;
    p.ch_off = ch_offset; p.L = L; p.D = D; p.ms = ms; p.conv_seq = conv_seq;
    if (IK_REC) {
        rfp_rw rw;   // sequence-0 image of the conv history (see the multi-sequence note above ik_mix_reads)
        float * hist = conv_state + (size_t) ch_offset * (L - 1);
        rw.rn(x, (size_t) T * D);
        if (res) rw.rn(res, (size_t) T * D);
        rw.rn(hist, (size_t) D * (L - 1)).wn(hist, (size_t) D * (L - 1));
        rw.wn(out, (size_t) T * D);
        rw.wt(RFP_TAG_PC_CTR);
        ik_rec(IK_OP_POST_CONV, dim3(ikf_nslice(D), T), p, sizeof(ikf_post_conv_lds), rw);
        return true;
    }
    ikf_post_conv_k<<<dim3(ikf_nslice(D), T), IKS_NT, 0, st>>>(p);
    return hipGetLastError() == hipSuccess;
}

// Conv history after each prefix of a batch (fast rewind, impl::rewind_fast). Token t of a segment starting at g0
// writes the history after j = t - g0 + 1 tokens: the last L-1 values of [old history ; x[g0..t]], the same gather
// as ikf_post_conv_body. Reads conv only; it must run before the op that updates that history.
struct ikf_cs_p {
    const float * x; int ld, C, ch_off, L;
    const float * conv; size_t conv_seq;
    float * dst; size_t dst_seq, dst_step;   // dst[q][j-1] = dst + q*dst_seq + (j-1)*dst_step (channel offset applied)
    const int32_t * ms; int T;
};

__device__ __forceinline__ void ikf_cs_one(const ikf_cs_p & a, int c, int t) {
    const int Lm1 = a.L - 1;
    int seq = 0, g0 = 0;
    if (a.ms) {
        seq = a.ms[t];
        g0  = a.ms[IKF_MS_T + t];
    }
    const int j = t - g0 + 1;
    const float * hist = a.conv + (size_t) seq * a.conv_seq + (size_t) (a.ch_off + c) * Lm1;
    float * out = a.dst + (size_t) seq * a.dst_seq + (size_t) (j - 1) * a.dst_step + (size_t) (a.ch_off + c) * Lm1;
    for (int k = 0; k < Lm1; ++k) {
        const int m = j + k;
        out[k] = m < Lm1 ? hist[m] : a.x[(size_t) (g0 + m - Lm1) * a.ld + c];
    }
}

__global__ void __launch_bounds__(256) ikf_conv_steps_k(const ikf_cs_p a) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= a.C) return;
    ikf_cs_one(a, c, blockIdx.y);
}

// IKF_CONV_STEPS1=1: two conv sites of one visit (K and V) in one launch; grid.z = site, site 1 at channels [C, 2C).
struct ikf_cs2_p { ikf_cs_p s[2]; };

__global__ void __launch_bounds__(256) ikf_conv_steps2_k(const ikf_cs2_p a) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= a.s[blockIdx.z].C) return;
    ikf_cs_one(a.s[blockIdx.z], c, blockIdx.y);
}

extern "C" bool ikf_conv_steps2(const float * x0, const float * x1, int ld, int C, int L, const float * conv, size_t conv_seq,
                                float * dst, size_t dst_seq, size_t dst_step, const int32_t * ms, int T, hipStream_t st) {
    if (!x0 || !x1 || !conv || !dst || C < 1 || ld < C || L < 2 || L > IKS_MAXL || T < 1 || T > IKF_MS_T) return false;
    if (IK_REC) return false;
    ikf_cs2_p p = {};
    for (int i = 0; i < 2; ++i) {
        ikf_cs_p & q = p.s[i];
        q.x = i ? x1 : x0; q.ld = ld; q.C = C; q.ch_off = i * C; q.L = L;
        q.conv = conv; q.conv_seq = conv_seq;
        q.dst = dst; q.dst_seq = dst_seq; q.dst_step = dst_step;
        q.ms = ms; q.T = T;
    }
    ikf_conv_steps2_k<<<dim3((C + 255) / 256, T, 2), 256, 0, st>>>(p);
    return hipGetLastError() == hipSuccess;
}

bool ikf_conv_steps(const float * x, int ld, int C, int ch_off, int L, const float * conv, size_t conv_seq, float * dst,
                    size_t dst_seq, size_t dst_step, const int32_t * ms, int T, hipStream_t st) {
    if (!x || !conv || !dst || C < 1 || ld < C || ch_off < 0 || L < 2 || L > IKS_MAXL || T < 1 || T > IKF_MS_T) return false;
    if (IK_REC) return false;   // not recorded in runner programs (the engine keeps the fast rewind off with IKF_RUNNER)
    ikf_cs_p p = {};
    p.x = x; p.ld = ld; p.C = C; p.ch_off = ch_off; p.L = L;
    p.conv = conv; p.conv_seq = conv_seq;
    p.dst = dst; p.dst_seq = dst_seq; p.dst_step = dst_step;
    p.ms = ms; p.T = T;
    ikf_conv_steps_k<<<dim3((C + 255) / 256, T), 256, 0, st>>>(p);
    return hipGetLastError() == hipSuccess;
}

bool ikf_route(const float * logits, const float * bias, int n_expert, int k, float w_scale, int32_t * ids,
               float * w, const uint8_t * gu_packed, int64_t gu_estride, const uint8_t * dn_packed,
               int64_t dn_estride, const uint8_t ** gu_ptr, const uint8_t ** dn_ptr, int T, hipStream_t st) {
    if (!logits || !ids || !w || !gu_ptr || !dn_ptr || !gu_packed || !dn_packed) return false;
    if (T < 1 || T > IKF_MAX_CHUNK || n_expert < 1 || n_expert > IKS_NT || k < 1 || k > IKS_MAXK || k > n_expert) return false;
    ikf_route_k<<<T, IKS_NT, 0, st>>>(logits, bias, n_expert, k, w_scale, ids, w, gu_packed, gu_estride,
                                      dn_packed, dn_estride, gu_ptr, dn_ptr);
    return hipGetLastError() == hipSuccess;
}

// Prefill route (IKF_ROUTE_WAVE, default 1 once measured): one WAVE per token, 8 tokens per block, ikf_route_wave_packed
// (bit-identical ids / probabilities / weights to ikf_route_body's block-per-token route, no block barriers).
__global__ void __launch_bounds__(IKS_NT) ikf_route_pf_k(const float * __restrict__ logits, const float * __restrict__ bias,
                                                         int E, int K, float wscale, int32_t * __restrict__ ids,
                                                         float * __restrict__ w, const uint8_t * gu, int64_t gue,
                                                         const uint8_t * dn, int64_t dne, const uint8_t ** __restrict__ gu_ptr,
                                                         const uint8_t ** __restrict__ dn_ptr, int T) {
    const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5;
    const int t = blockIdx.x * IKS_NW + wv;
    if (t >= T) return;
    ikf_route_wave_packed(logits + (size_t) t * E, bias, E, K, wscale, ids + (size_t) t * K, w + (size_t) t * K, gu, gue, dn, dne,
                          gu_ptr + (size_t) t * K, dn_ptr + (size_t) t * K, lane);
}

// Prefill router (T > 16, IKF_ROUTER_PF=1; default OFF: measured 1355 / 1020 us vs 109 / 194 us for SGEMM + route at T 1024): logits = gate . x and the route in ONE launch (replaces the F32 SGEMM, its
// split-K reduce and ikf_route_k). Block = IKF_RPF_TB tokens x all E experts (E <= 128). D is streamed in IKF_RPF_KC-column
// slabs through LDS: x [TB][KC] and the gate transposed [KC][E] (conflict-free reads: consecutive threads = consecutive
// experts). Thread: expert e = tid % E, token group tid / E (TB / (NT / E) tokens). The logits go to LDS and to the logits
// output; then wave w routes tokens w, w + 8, ... with ikf_route_wave_packed (same selection / weights as the other routers).
// Only the summation order of the logits differs from the SGEMM.
#define IKF_RPF_TB 16
#define IKF_RPF_KC 64
__global__ void __launch_bounds__(IKS_NT) ikf_router_pf_k(const ikf_router_args a, int T) {
    __shared__ float xs[IKF_RPF_TB][IKF_RPF_KC];
    __shared__ float gs[IKF_RPF_KC][128 + 1];   // +1: the transposed stores spread over banks
    __shared__ float lg[IKF_RPF_TB][128];
    const int E = a.E, D = a.D, tid = threadIdx.x;
    const int t0 = blockIdx.x * IKF_RPF_TB;
    const int ng = IKS_NT / E;                    // token groups (2 for E = 128)
    const int e = tid % E, g = tid / E;
    const int tpg = IKF_RPF_TB / ng;              // tokens per thread
    float acc[IKF_RPF_TB];
#pragma unroll
    for (int i = 0; i < IKF_RPF_TB; ++i) acc[i] = 0.0f;
    for (int d0 = 0; d0 < D; d0 += IKF_RPF_KC) {
        // gate slab: E rows x KC columns (float4 loads, row-major in global), stored transposed
        for (int i = tid; i < E * (IKF_RPF_KC / 4); i += IKS_NT) {
            const int r = i / (IKF_RPF_KC / 4), c4 = i % (IKF_RPF_KC / 4), d = d0 + 4 * c4;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (d + 3 < D) v = *reinterpret_cast<const float4 *>(a.gate + (size_t) r * D + d);
            gs[4 * c4 + 0][r] = v.x; gs[4 * c4 + 1][r] = v.y; gs[4 * c4 + 2][r] = v.z; gs[4 * c4 + 3][r] = v.w;
        }
        for (int i = tid; i < IKF_RPF_TB * (IKF_RPF_KC / 4); i += IKS_NT) {
            const int r = i / (IKF_RPF_KC / 4), c4 = i % (IKF_RPF_KC / 4), d = d0 + 4 * c4;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t0 + r < T && d + 3 < D) v = *reinterpret_cast<const float4 *>(a.x + (size_t) (t0 + r) * D + d);
            *reinterpret_cast<float4 *>(&xs[r][4 * c4]) = v;
        }
        __syncthreads();
        if (g < ng) {
#pragma unroll 8
            for (int kk = 0; kk < IKF_RPF_KC; ++kk) {
                const float gv = gs[kk][e];
#pragma unroll
                for (int i = 0; i < IKF_RPF_TB; ++i) {
                    if (i < tpg) acc[i] = fmaf(gv, xs[g * tpg + i][kk], acc[i]);
                }
            }
        }
        __syncthreads();
    }
    if (g < ng) {
#pragma unroll
        for (int i = 0; i < IKF_RPF_TB; ++i) {
            if (i < tpg) {
                const int tt = g * tpg + i;
                lg[tt][e] = acc[i];
                if (t0 + tt < T) a.logits[(size_t) (t0 + tt) * E + e] = acc[i];
            }
        }
    }
    __syncthreads();
    const int lane = tid & 31, w = tid >> 5;
    for (int tt = w; tt < IKF_RPF_TB; tt += IKS_NW) {
        const int t = t0 + tt;
        if (t >= T) break;
        ikf_route_wave_packed(&lg[tt][0], a.bias, E, a.K, a.wscale, a.ids + (size_t) t * a.K, a.w + (size_t) t * a.K, a.gu, a.gue,
                              a.dn, a.dne, a.gu_ptr + (size_t) t * a.K, a.dn_ptr + (size_t) t * a.K, lane);
    }
}

// IKF_ROUTER_T32=1: T <= 32 takes the router1 path (one launch, no prefill route). Default: T <= IKS_PF_MIN_T.
// Router logits for prefill (n_expert == 128): logits[t][e] = sum_k gate[e][k] * x[t][k], one FMA chain per output in
// k order from 0 (the rocBLAS SGEMM order: no split-K). rocBLAS picks a 256x128 tile = T/128 workgroups (16 at T 2048);
// here a block owns TB tokens x all 128 experts (x read once), T/TB blocks. Thread: TB/8 tokens x 4 experts (e + 32 j).
template <int TB>
__global__ void __launch_bounds__(256) ikf_router_gemm_k(const float * __restrict__ gate, const float * __restrict__ x,
                                                         float * __restrict__ logits, int T, int D) {
    constexpr int KC = 32, LS = KC + 4, TP = TB / 8;
    __shared__ float4 ws4[128 * LS / 4];
    __shared__ float4 xs4[TB * LS / 4];
    const int tid = threadIdx.x, t0 = blockIdx.x * TB;
    const int tg = tid >> 5, eg = tid & 31;
    float acc[TP][4];
#pragma unroll
    for (int i = 0; i < TP; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    // register prefetch: chunk k0 + KC is loaded from global while chunk k0 is computed out of LDS
    constexpr int XR = (TB * 8 + 255) / 256;   // x float4 per thread (TB 64: 2)
    float4 wr[4], xr[XR];
    auto gload = [&](int k0) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {   // 128 x 32 gate floats = 1024 float4
            const int q = tid + 256 * r, row = q >> 3, c4 = q & 7;
            wr[r] = reinterpret_cast<const float4 *>(gate + (size_t) row * D + k0)[c4];
        }
#pragma unroll
        for (int r = 0; r < XR; ++r) {
            const int q = tid + 256 * r, row = q >> 3, c4 = q & 7, t = t0 + row;
            xr[r] = (q < TB * 8 && t < T) ? reinterpret_cast<const float4 *>(x + (size_t) t * D + k0)[c4]
                                          : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    gload(0);
    for (int k0 = 0; k0 < D; k0 += KC) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int q = tid + 256 * r;
            ws4[(q >> 3) * (LS / 4) + (q & 7)] = wr[r];
        }
#pragma unroll
        for (int r = 0; r < XR; ++r) {
            const int q = tid + 256 * r;
            if (q < TB * 8) xs4[(q >> 3) * (LS / 4) + (q & 7)] = xr[r];
        }
        __syncthreads();
        if (k0 + KC < D) gload(k0 + KC);
#pragma unroll
        for (int c4 = 0; c4 < KC / 4; ++c4) {
            float4 wv[4], xv[TP];
#pragma unroll
            for (int j = 0; j < 4; ++j) wv[j] = ws4[(eg + 32 * j) * (LS / 4) + c4];
#pragma unroll
            for (int i = 0; i < TP; ++i) xv[i] = xs4[(tg * TP + i) * (LS / 4) + c4];
#pragma unroll
            for (int i = 0; i < TP; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = fmaf(wv[j].x, xv[i].x, acc[i][j]);
                    acc[i][j] = fmaf(wv[j].y, xv[i].y, acc[i][j]);
                    acc[i][j] = fmaf(wv[j].z, xv[i].z, acc[i][j]);
                    acc[i][j] = fmaf(wv[j].w, xv[i].w, acc[i][j]);
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TP; ++i) {
        const int t = t0 + tg * TP + i;
        if (t < T) {
#pragma unroll
            for (int j = 0; j < 4; ++j) logits[(size_t) t * 128 + eg + 32 * j] = acc[i][j];
        }
    }
}

static int ikf_router_tmax() {
    static const int v = [] { const char * e = getenv("IKF_ROUTER_T32"); return (e && atoi(e) == 1) ? 32 : IKS_PF_MIN_T; }();
    return v;
}

// Router gate (F32 [n_expert][D]) . x, then the route. n_expert % 8 == 0, n_expert <= 256.
bool ikf_router(const float * x, const float * gate, float * logits, const float * bias, int n_expert, int k,
                float w_scale, int32_t * ids, float * w, const uint8_t * gu_packed, int64_t gu_estride,
                const uint8_t * dn_packed, int64_t dn_estride, const uint8_t ** gu_ptr, const uint8_t ** dn_ptr,
                int T, int D, hipStream_t st) {
    if (!x || !gate || !logits || !ids || !w || !gu_ptr || !dn_ptr || !gu_packed || !dn_packed) return false;
    if (!ikf_small_ok_TD(T, D) || n_expert < IKS_NW || n_expert > IKS_NT || (n_expert % IKS_NW) != 0) return false;
    if (k < 1 || k > IKS_MAXK || k > n_expert) return false;
    if (IK_REC) {
        if (T > IKS_PF_MIN_T) return false;
        const ikf_router_args a = { x, gate, logits, bias, n_expert, k, w_scale, ids, w, gu_packed, gu_estride, dn_packed,
                                    dn_estride, gu_ptr, dn_ptr, D };
        rfp_rw rw;   // logits, the route (ids, weights, expert pointer tables) of each token; gate / bias are weights
        rw.rn(x, (size_t) T * D).wn(logits, (size_t) T * n_expert).wn(ids, (size_t) T * k).wn(w, (size_t) T * k);
        rw.wn(gu_ptr, (size_t) T * k).wn(dn_ptr, (size_t) T * k).wt(RFP_TAG_RT_CTR);
        ik_rec(IK_OP_ROUTER, dim3((unsigned int) (n_expert / IKS_NW), T), a, sizeof(ikf_router_lds), rw);
        return true;
    }
    static const bool rpf = [] { const char * e = getenv("IKF_ROUTER_PF"); return e && atoi(e) == 1; }();   // G55: 12x slower than SGEMM + route, off
    if (T > ikf_router_tmax() && rpf && n_expert <= 128 && (IKS_NT % n_expert) == 0 && (D % 4) == 0 &&
        ((uintptr_t) x & 15) == 0 && ((uintptr_t) gate & 15) == 0) {
        const ikf_router_args ra = { x, gate, logits, bias, n_expert, k, w_scale, ids, w, gu_packed, gu_estride, dn_packed,
                                     dn_estride, gu_ptr, dn_ptr, D };
        ikf_router_pf_k<<<(unsigned int) ((T + IKF_RPF_TB - 1) / IKF_RPF_TB), IKS_NT, 0, st>>>(ra, T);
        return hipGetLastError() == hipSuccess;
    }
    if (T > ikf_router_tmax()) {
        // prefill (W14): logits = gate . x as one F32 SGEMM (rocBLAS), then the per-token route (one block per token)
        // IKF_ROUTER_GEMM: 0 rocBLAS SGEMM, 16 / 32 / 64 ikf_router_gemm_k<TB> (n_expert 128), default (-1): 32 for
        // T <= 3072, else 64. G85: bit-identical logits to the SGEMM; T 2048 238/327 -> 157/234 us (router + route).
        static const int rgemm_env = [] { const char * e = getenv("IKF_ROUTER_GEMM"); return e ? atoi(e) : -1; }();
        const int rgemm = rgemm_env >= 0 ? rgemm_env : (T <= 3072 ? 32 : 64);
        if (rgemm != 0 && n_expert == 128 && (D % 32) == 0 && ((uintptr_t) x & 15) == 0 && ((uintptr_t) gate & 15) == 0) {
            if (rgemm == 64)      ikf_router_gemm_k<64><<<(unsigned int) ((T + 63) / 64), 256, 0, st>>>(gate, x, logits, T, D);
            else if (rgemm == 32) ikf_router_gemm_k<32><<<(unsigned int) ((T + 31) / 32), 256, 0, st>>>(gate, x, logits, T, D);
            else             ikf_router_gemm_k<16><<<(unsigned int) ((T + 15) / 16), 256, 0, st>>>(gate, x, logits, T, D);
            if (hipGetLastError() != hipSuccess) return false;
        } else if (!ikf_gemm_f32(gate, n_expert, D, x, D, logits, n_expert, T, 0, st)) {
            return false;
        }
        static const bool rwave = [] { const char * e = getenv("IKF_ROUTE_WAVE"); return !e || atoi(e) != 0; }();   // G57: 107/181 -> 77/96 us, bit-identical
        if (rwave && n_expert <= 32 * IKS_RT_EU) {
            ikf_route_pf_k<<<(unsigned int) ((T + IKS_NW - 1) / IKS_NW), IKS_NT, 0, st>>>(logits, bias, n_expert, k, w_scale, ids, w,
                                                                                         gu_packed, gu_estride, dn_packed, dn_estride,
                                                                                         gu_ptr, dn_ptr, T);
            return hipGetLastError() == hipSuccess;
        }
        ikf_route_k<<<T, IKS_NT, 0, st>>>(logits, bias, n_expert, k, w_scale, ids, w, gu_packed, gu_estride,
                                          dn_packed, dn_estride, gu_ptr, dn_ptr);
        return hipGetLastError() == hipSuccess;
    }
    // one wave per expert block (grid E x T): same arithmetic, all CUs read the gate. IKF_ROUTER_OLD=1: old 8-wave kernel.
    const bool router_old = g_router_old_ov >= 0 ? g_router_old_ov != 0
                                                 : [] { const char * e = getenv("IKF_ROUTER_OLD"); return e && atoi(e) != 0; }();
    static const bool rt_fast = [] { const char * e = getenv("IKF_ROUTER_FAST"); return e && atoi(e) == 1; }();
    if (rt_fast) {   // IKF_ROUTER_FAST=1: token tiles, x staged in LDS (ikf_router2_k)
        const ikf_router_args ra = { x, gate, logits, bias, n_expert, k, w_scale, ids, w, gu_packed, gu_estride, dn_packed,
                                     dn_estride, gu_ptr, dn_ptr, D };
        ikf_router2_k<<<dim3((unsigned int) (n_expert / IKS_NW), (unsigned int) ((T + IKS_RT_TB - 1) / IKS_RT_TB)), IKS_NT, 0,
                        st>>>(ra, T);
        return hipGetLastError() == hipSuccess;
    }
    if (!router_old) {
        const ikf_router_args ra = { x, gate, logits, bias, n_expert, k, w_scale, ids, w, gu_packed, gu_estride, dn_packed,
                                     dn_estride, gu_ptr, dn_ptr, D };
        ikf_router1_k<<<dim3((unsigned int) n_expert, T), 32, 0, st>>>(ra);
        return hipGetLastError() == hipSuccess;
    }
    ikf_router_k<<<dim3((unsigned int) (n_expert / IKS_NW), T), IKS_NT, 0, st>>>(
        x, gate, logits, bias, n_expert, k, w_scale, ids, w, gu_packed, gu_estride, dn_packed, dn_estride, gu_ptr,
        dn_ptr, D);
    return hipGetLastError() == hipSuccess;
}
__global__ void __launch_bounds__(IKS_NT)
ikf_situ_pf_k(const float * __restrict__ gu, const float * __restrict__ w, float * __restrict__ h, int F4, int F,
              float beta, float lb) {
    __shared__ ikf_situ_pf_lds s;
    const ikf_situ_pf_args a = {gu, w, h, F4, F, beta, lb};
    ikf_situ_pf_body(a, rfp_vb_hw(), s);
}

// W14: situ for prefill-sized row counts (F % 4 == 0, rows <= 65535, 16-byte aligned gu/h).
bool ikf_situ_pf(const float * gu, const float * w, float * h, int64_t n_flat, int F, float beta, float lb,
                 hipStream_t st) {
    if (!gu || !w || !h || n_flat <= 0 || n_flat > 65535 || F <= 0 || (F & 3) != 0) return false;
    if (((uintptr_t) gu & 15) != 0 || ((uintptr_t) h & 15) != 0) return false;
    const int F4 = F >> 2;
    ikf_situ_pf_k<<<dim3((unsigned int) ((F4 + IKS_NT - 1) / IKS_NT), (unsigned int) n_flat), IKS_NT, 0, st>>>(
        gu, w, h, F4, F, beta, lb);
    return hipGetLastError() == hipSuccess;
}

bool ikf_softcap(float * logits, int n, int ld, float cap, int T, hipStream_t st) {
    if (!logits || n < 1 || ld < n || cap <= 0.0f || T < 1 || T > IKF_MAX_CHUNK) return false;
    if (IK_REC) {
        const ikf_softcap_args a = { logits, n, ld, cap };
        rfp_rw rw;   // in place: T rows of n elements at stride ld
        rw.rn(logits, (size_t) T * ld).wn(logits, (size_t) T * ld);
        ik_rec(IK_OP_SOFTCAP, dim3((n + IKS_NT - 1) / IKS_NT, T), a, sizeof(ikf_softcap_lds), rw);
        return true;
    }
    ikf_softcap_k<<<dim3((n + IKS_NT - 1) / IKS_NT, T), IKS_NT, 0, st>>>(logits, n, ld, cap);
    return hipGetLastError() == hipSuccess;
}

IKF_KST_SETTER(ikf_kst_set_small)
