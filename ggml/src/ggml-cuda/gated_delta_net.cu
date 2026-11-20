#include "gated_delta_net.cuh"
#include "convert.cuh"
#include "gated-delta-net-mma.cuh"
#include "ggml-cuda/common.cuh"
#include "mma.cuh"
#include "mt_gdn_r4d.cuh"

#include <algorithm>
#include <cstdlib>

namespace mma = ggml_cuda_mma;

// Longest token block the chunked (UT-transform) kernel accepts. Sized for the MTP
// verify-block regime; longer blocks keep the autoregressive kernel.
#define GGML_CUDA_GDN_CHUNK_MAX 16

// exp() argument clamp. The gate is -exp(A_log)*softplus(...) <= 0 so every exponent the
// chunked kernel evaluates is <= 0 in exact arithmetic; the clamp only guards against a
// pathological/NaN-free model producing a positive gate and overflowing f32.
#define GGML_CUDA_GDN_EXP_CLAMP 30.0f

#include <cstdint>

constexpr int gdn_cols_per_warp = 4;

// LLAMA_GDN_REPLAY folded into the autoregressive kernel: before its tokens, each seq re-applies its
// n_replay[seq] logged tokens (rows of `log`, [row, K_log * n_seqs]) to the input state in registers
// (same arithmetic as gdn_replay_v2_kernel), and writes that replayed state to `base` (group 1).
struct gdn_replay_args {
    const float *   log   = nullptr;
    const int32_t * nrep  = nullptr;
    void *          base  = nullptr; // group-1 state rows, TSo (the recurrent cache type) per element
    int             Hk    = 0;
    int64_t         row   = 0;
    int             K_log = 0;
    // LLAMA_GDN_INPLACE: read seq i's input state from row s_rows[i] of s_cache (TSi, row stride s_row_elems)
    const void *    s_cache     = nullptr;
    const int32_t * s_rows      = nullptr;
    int64_t         s_row_elems = 0;
    // log puts folded in (see ggml_cuda_gated_delta_net_fused_cache::log_*)
    float *         log_k   = nullptr;
    float *         log_v   = nullptr;
    float *         log_g   = nullptr;
    float *         log_b   = nullptr;
    int64_t         log_nb2 = 0;
    int64_t         log_nb3 = 0;
    int             log_L   = 0;
};

// TSi/TSo: storage type of the input state and of the state written back (f32, or f16 for a 16-bit
// recurrent cache -- LLAMA_SSM_STATE_TYPE); the recurrence itself always runs in f32 registers.
template <int S_v, bool KDA, bool keep_rs_t, int cols_per_warp = gdn_cols_per_warp, typename TSi = float, typename TSo = float>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const TSi *   curr_state,
                                     float *       dst,
                                     TSo *         state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K,
                                     int64_t       tok_offset,
                                     int64_t       dst_seq_stride,
                                     const gdn_replay_args ra) {
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    // the warp is split into cols_per_warp segments of lanes_per_col lanes; each segment owns
    // one state column and reduces within itself
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;              // column slot within the warp
    const int lane_in_col = lane - col_in_warp * lanes_per_col;  // lane within the column's reduction segment
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    if (ra.s_rows != nullptr) {
        curr_state = (const TSi *) ra.s_cache + (int64_t) ra.s_rows[sequence] * ra.s_row_elems +
                     (int64_t) h_idx * S_v * S_v + (int64_t) col * S_v;
    } else {
        curr_state += state_in_offset + col * S_v;
    }
    // dst_seq_stride is the ORIGINAL (un-split) n_tokens for this op; tok_offset is this
    // launch's starting token within that full sequence (0 unless this is a composed
    // prefill+tail launch, see ggml_cuda_op_gated_delta_net_impl).
    attn_data += (sequence * dst_seq_stride * H + h_idx) * S_v + tok_offset * S_v * H;

    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = ggml_cuda_cast<float>(curr_state[i]);
    }

    if constexpr (!KDA) {
        if (ra.log != nullptr) {
            const int nr = ra.nrep[sequence];
            const int hk = (int) h_idx % ra.Hk;
            for (int t = 0; t < nr; ++t) {
                const float * rw = ra.log + ((int64_t) sequence * ra.K_log + t) * ra.row;
                const float * kt = rw + (int64_t) hk * S_v;
                const float   vv = rw[(int64_t) ra.Hk * S_v + (int64_t) h_idx * S_v + col];
                const float   gs = expf(rw[(int64_t) ra.Hk * S_v + H * S_v + h_idx]);
                const float   bt = rw[(int64_t) ra.Hk * S_v + H * S_v + H + h_idx];
                float k_rp[rows_per_lane];
                float kv_partial = 0.0f;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    k_rp[r] = kt[r * lanes_per_col + lane_in_col];
                    kv_partial += s_shard[r] * k_rp[r];
                }
                const float kv    = warp_reduce_sum<lanes_per_col>(kv_partial);
                const float delta = (vv - gs * kv) * bt;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    s_shard[r] = gs * s_shard[r] + k_rp[r] * delta;
                }
            }
            if (ra.base != nullptr) {
                TSo * bp = (TSo *) ra.base + state_out_offset + (int64_t) col * S_v;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    bp[r * lanes_per_col + lane_in_col] = ggml_cuda_cast<TSo>(s_shard[r]);
                }
            }
        }
    }

    // Software pipeline over the token loop.
    //
    // The recurrence is serial in t, and its critical path is
    //   s_shard -> kv partial -> CROSS-LANE REDUCTION -> delta_col -> s_shard'
    // The original kernel put *two* cross-lane reductions in the loop body (kv and attn).
    // Only the kv one is a true dependency for the next token, but both sit in the same
    // issue stream, so on architectures with expensive cross-lane ops (Pascal __shfl,
    // GCN ds_swizzle/DPP) the loop paid ~2x reduction latency per token.
    //
    // Here token t's inputs are loaded and its kv partial computed *before* the reduction,
    // and token t-1's attention partial rides along in the same shuffle tree as a float2.
    // Both component sums keep their original operand order, so results are bit-identical.
    //
    // The loop runs one extra iteration (t == n_tokens) purely to drain the last token's
    // attention reduction.
    float k_reg[rows_per_lane];
    float q_reg[rows_per_lane];
    float g_reg[rows_per_lane];             // KDA: per-row exp(g); GDA: unused
    float g_scalar    = 0.0f;               // GDA: exp(g), broadcast over rows
    float beta_val    = 0.0f;
    float v_val       = 0.0f;
    float attn_partial = 0.0f;

    for (int t = 0; t <= (int) n_tokens; t++) {
        // ---- load token t and form this lane's kv partial against the current state ----
        // kv[col] = sum_i (KDA ? g[i] : 1) * S[i][col] * k[i].
        // Multiply association matches the original: KDA -> (g*s)*k, GDA -> s*k with the
        // scalar g applied to the reduced kv_col afterwards.
        float kv_partial = 0.0f;
        if (t < (int) n_tokens) {
            const int64_t tg  = tok_offset + t; // global token index (this launch's window)
            const float * q_t = q + iq3 * sq3 + tg * sq2 + iq1 * sq1;
            const float * k_t = k + iq3 * sq3 + tg * sq2 + iq1 * sq1;
            const float * v_t = v + sequence * sv3 + tg * sv2 + h_idx * sv1;

            const int64_t gb_offset = sequence * sb3 + tg * sb2 + h_idx * sb1;
            const float * g_t       = g + gb_offset * (KDA ? S_v : 1);

            beta_val = beta[gb_offset];
            v_val    = v_t[col];

#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * lanes_per_col + lane_in_col;
                k_reg[r] = k_t[i];
                q_reg[r] = q_t[i];
            }

            if constexpr (!KDA) {
                g_scalar = expf(*g_t);
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    kv_partial += s_shard[r] * k_reg[r];
                }
            } else {
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes_per_col + lane_in_col;
                    g_reg[r] = expf(g_t[i]);
                }
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    kv_partial += g_reg[r] * s_shard[r] * k_reg[r];
                }
            }
        }

        // ---- one fused cross-lane reduction: kv[t] and attn[t-1] ----
        const float2 red = warp_reduce_sum<lanes_per_col>(make_float2(kv_partial, attn_partial));

        // token t-1's attention output (at t == 0 this reduces a zero, which is discarded)
        if (t > 0 && lane_in_col == 0) {
            attn_data[(int64_t) (t - 1) * S_v * H + col] = red.y * scale;
        }

        if (t == (int) n_tokens) {
            break;
        }

        // delta[col] = (v[col] - (GDA ? g * kv[col] : kv[col])) * beta
        float delta_col;
        if constexpr (!KDA) {
            delta_col = (v_val - g_scalar * red.x) * beta_val;
        } else {
            delta_col = (v_val - red.x) * beta_val;
        }

        // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
        //        attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
        float ap = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const float g_r = KDA ? g_reg[r] : g_scalar;
            s_shard[r] = g_r * s_shard[r] + k_reg[r] * delta_col;
            ap += s_shard[r] * q_reg[r];
        }
        attn_partial = ap;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                TSo * snap = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes_per_col + lane_in_col;
                    snap[col * S_v + i] = ggml_cuda_cast<TSo>(s_shard[r]);
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * lanes_per_col + lane_in_col;
            state[col * S_v + i] = ggml_cuda_cast<TSo>(s_shard[r]);
        }
    }

    // LLAMA_GDN_REPLAY log puts (k, v, g, beta of the last log_L tokens), off the recurrence's
    // critical path: each block copies its own v columns; the z == 0 block of head h also copies
    // g/beta and, for h < Hk, the k head.
    if constexpr (!KDA) {
        if (ra.log_v != nullptr) {
            const int     tid   = threadIdx.y * blockDim.x + threadIdx.x;
            const int     nthr  = blockDim.x * blockDim.y;
            const int     ncols = blockDim.y * cols_per_warp;
            const int     col0  = blockIdx.z * ncols;
            const int64_t tl0   = n_tokens - ra.log_L;
            char * lv = (char *) ra.log_v + (int64_t) sequence * ra.log_nb3;
            for (int e = tid; e < ra.log_L * ncols; e += nthr) {
                const int j = e / ncols;
                const int c = col0 + e % ncols;
                const float * v_t = v + sequence * sv3 + (tok_offset + tl0 + j) * sv2 + h_idx * sv1;
                *(float *) (lv + j * ra.log_nb2 + ((int64_t) h_idx * S_v + c) * sizeof(float)) = v_t[c];
            }
            if (blockIdx.z == 0) {
                for (int j = tid; j < ra.log_L; j += nthr) {
                    const int64_t gb_offset = sequence * sb3 + (tok_offset + tl0 + j) * sb2 + h_idx * sb1;
                    const int64_t lo        = j * ra.log_nb2 + (int64_t) sequence * ra.log_nb3 + (int64_t) h_idx * sizeof(float);
                    *(float *) ((char *) ra.log_g + lo) = g[gb_offset];
                    *(float *) ((char *) ra.log_b + lo) = beta[gb_offset];
                }
                if ((int) h_idx < ra.Hk) {
                    char * lk = (char *) ra.log_k + (int64_t) sequence * ra.log_nb3;
                    for (int e = tid; e < ra.log_L * S_v; e += nthr) {
                        const int j = e / S_v;
                        const int i = e % S_v;
                        const float * k_t = k + iq3 * sq3 + (tok_offset + tl0 + j) * sq2 + iq1 * sq1;
                        *(float *) (lk + j * ra.log_nb2 + ((int64_t) h_idx * S_v + i) * sizeof(float)) = k_t[i];
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// Chunked (UT-transform) gated delta net, for short token blocks (2 <= T <= 16), GDA only.
//
// The autoregressive kernel is serial in t with a cross-lane reduction on the critical
// path of every step, so a T-token block costs ~T reduction latencies. This kernel breaks
// that dependency chain algebraically.
//
// With a scalar gate, write gl_t for the raw log-decay of token t, G_t = sum_{u<=t} gl_u
// (inclusive prefix sum) and c_t = exp(G_t). Unrolling
//     S_t = g_t * S_{t-1} + k_t d_t^T,   d_t = beta_t (v_t - S_{t-1}^T (g_t k_t))
// over the block gives
//     S_t = c_t S_0 + sum_{j<=t} (c_t/c_j) k_j d_j^T
// and therefore
//     d_t = u_t - sum_{j<t} A[t][j] d_j,   u_t   = beta_t (v_t - c_t * (S_0^T k_t))
//                                          A[t][j] = beta_t * exp(G_t-G_j) * (k_t . k_j)
//     o_t = c_t * (S_0^T q_t) + sum_{j<=t} P[t][j] d_j,
//                                          P[t][j] = exp(G_t-G_j) * (k_j . q_t)
//
// Phases, in order:
//   (0) stage k, q, beta and the gate prefix sum in shared memory
//   (1) Gram blocks A and P    -- T(T+1)/2 mutually INDEPENDENT cross-lane reductions
//   (2) S_0^T k_t and S_0^T q_t for all t -- 2T mutually INDEPENDENT cross-lane reductions
//   (3) forward substitution for d -- T serial steps, but each is a scalar FMA chain with
//                                     NO cross-lane op, so the whole T-loop costs ~T*FMA
//   (4) outputs o_t, then the T state updates + snapshots -- per-lane FMAs, no reductions
//
// Net effect: the number of *serialized* cross-lane reductions drops from 2T to O(1).
// ---------------------------------------------------------------------------------------
// TM is the compile-time block length: the smallest supported chunk width that still
// covers n_tokens (see gdn_chunk_width()).  It is NOT always GGML_CUDA_GDN_CHUNK_MAX --
// phases (2), (3) and (4) below are unrolled over TM, not over n_tokens, so a T=8 verify
// block compiled at TM=16 paid for 16 cross-lane reductions, a 120-FMA substitution chain
// and 2x the shared memory it needed.  Everything is still exact for any TM >= n_tokens:
// the (t,j) arithmetic is identical, TM only changes the sh_A/sh_P row stride and how many
// provably-inert t >= n_tokens slots the unrolled loops carry.
template <int S_v, int TM, bool keep_rs_t>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_chunked_cuda(const float * q,
                             const float * k,
                             const float * v,
                             const float * g,
                             const float * beta,
                             const float * curr_state,
                             float *       dst,
                             float *       state,
                             int64_t       H,
                             int64_t       n_tokens,
                             int64_t       n_seqs,
                             int64_t       sq1,
                             int64_t       sq2,
                             int64_t       sq3,
                             int64_t       sv1,
                             int64_t       sv2,
                             int64_t       sv3,
                             int64_t       sb1,
                             int64_t       sb2,
                             int64_t       sb3,
                             const uint3   neqk1_magic,
                             const uint3   rq3_magic,
                             float         scale,
                             int64_t       state_slot_stride,
                             int           K) {
    constexpr int lanes         = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % lanes == 0, "S_v must be a multiple of the reduction width");
    constexpr int rows_per_lane = S_v / lanes;
    constexpr int nwarps        = 4;
    static_assert(TM >= 2 && TM <= GGML_CUDA_GDN_CHUNK_MAX, "chunk width out of range");

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      lane     = threadIdx.x;              // 0 .. lanes-1
    const int      wid      = threadIdx.y;              // logical warp == one output column
    const int      col      = blockIdx.z * nwarps + wid;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const int nthreads = lanes * nwarps;
    const int tid      = wid * lanes + lane;
    const int nt       = (int) n_tokens;

    __shared__ float sh_k [TM * S_v];
    __shared__ float sh_q [TM * S_v];
    __shared__ float sh_gl[TM];        // per-token raw log decay
    __shared__ float sh_G [TM];        // inclusive prefix sum of sh_gl
    __shared__ float sh_bt[TM];        // beta
    __shared__ float sh_A [TM * TM];   // beta_t * exp(G_t-G_j) * (k_t . k_j), j <  t
    __shared__ float sh_P [TM * TM];   // exp(G_t-G_j) * (k_j . q_t),          j <= t

    ggml_cuda_pdl_sync();

    // ---- phase 0: stage k / q / beta / gate ------------------------------------------
    for (int t = 0; t < nt; t++) {
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        for (int i = tid; i < S_v; i += nthreads) {
            sh_k[t * S_v + i] = k_t[i];
            sh_q[t * S_v + i] = q_t[i];
        }
    }
    // zero the Gram blocks so unused (t,j) entries can never feed a NaN into the
    // fully-unrolled substitution loops below
    for (int i = tid; i < TM * TM; i += nthreads) {
        sh_A[i] = 0.0f;
        sh_P[i] = 0.0f;
    }
    // strided, not "if (tid < nt)": keeps this correct if the block is ever narrower than nt
    for (int t = tid; t < nt; t += nthreads) {
        const int64_t gb = sequence * sb3 + (int64_t) t * sb2 + h_idx * sb1;
        sh_gl[t] = g[gb];
        sh_bt[t] = beta[gb];
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0f;
        for (int t = 0; t < nt; t++) {
            acc      += sh_gl[t];
            sh_G[t]   = acc;
        }
    }
    __syncthreads();

    // ---- phase 1: Gram blocks (independent reductions) --------------------------------
    // pair p enumerates (t,j) with j <= t; the iteration count is block-uniform so every
    // lane reaches every warp_reduce_sum (the shuffles use a full mask)
    const int npairs = (nt * (nt + 1)) / 2;
    const int niter  = (npairs + nwarps - 1) / nwarps;

    for (int it = 0; it < niter; it++) {
        const int  p     = it * nwarps + wid;
        const bool valid = p < npairs;

        int t = 0;
        int j = valid ? p : 0;
        while (j > t) {
            j -= t + 1;
            t++;
        }

        float pkk = 0.0f;
        float pkq = 0.0f;
        if (valid) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int   i  = r * lanes + lane;
                const float kt = sh_k[t * S_v + i];
                const float kj = sh_k[j * S_v + i];
                const float qt = sh_q[t * S_v + i];
                pkk += kt * kj;
                pkq += kj * qt;
            }
        }

        const float2 red = warp_reduce_sum<lanes>(make_float2(pkk, pkq));

        if (valid && lane == 0) {
            const float e = expf(fminf(sh_G[t] - sh_G[j], GGML_CUDA_GDN_EXP_CLAMP));
            if (j < t) {
                sh_A[t * TM + j] = sh_bt[t] * e * red.x;
            }
            sh_P[t * TM + j] = e * red.y;
        }
    }
    __syncthreads();

    // ---- state into registers ---------------------------------------------------------
    const int64_t state_in_offset  = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset = (sequence * H + h_idx) * S_v * S_v;

    const float * s_in   = curr_state + state_in_offset + (int64_t) col * S_v;
    float *       st_out = state + state_out_offset;

    float s_shard[rows_per_lane];
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        s_shard[r] = s_in[r * lanes + lane];
    }

    // ---- phase 2: u_t and the S_0 part of o_t (independent reductions) -----------------
    // The loop bound is the compile-time TM (not n_tokens) so nvcc fully unrolls it and
    // keeps u[]/ob[]/d[] in registers instead of spilling them to local memory.
    float u [TM];
    float ob[TM];
#pragma unroll
    for (int t = 0; t < TM; t++) {
        float pu = 0.0f;
        float pw = 0.0f;
        if (t < nt) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * lanes + lane;
                pu += s_shard[r] * sh_k[t * S_v + i];
                pw += s_shard[r] * sh_q[t * S_v + i];
            }
        }

        const float2 red = warp_reduce_sum<lanes>(make_float2(pu, pw));

        if (t < nt) {
            const float ct = expf(fminf(sh_G[t], GGML_CUDA_GDN_EXP_CLAMP));
            const float vt = v[sequence * sv3 + (int64_t) t * sv2 + h_idx * sv1 + col];
            u [t] = sh_bt[t] * (vt - ct * red.x);
            ob[t] = ct * red.y;
        } else {
            u [t] = 0.0f;
            ob[t] = 0.0f;
        }
    }

    // ---- phase 3: forward substitution -- serial in t, but no cross-lane op ------------
    float d[TM];
#pragma unroll
    for (int t = 0; t < TM; t++) {
        float acc = u[t];
#pragma unroll
        for (int j = 0; j < TM; j++) {
            if (j < t) {
                acc -= sh_A[t * TM + j] * d[j];
            }
        }
        d[t] = acc;
    }

    // ---- phase 4a: outputs ------------------------------------------------------------
    float * attn_data = dst + (sequence * n_tokens * H + h_idx) * S_v;
#pragma unroll
    for (int t = 0; t < TM; t++) {
        if (t < nt) {
            float o = ob[t];
#pragma unroll
            for (int j = 0; j < TM; j++) {
                if (j <= t) {
                    o += sh_P[t * TM + j] * d[j];
                }
            }
            if (lane == 0) {
                attn_data[(int64_t) t * S_v * H + col] = o * scale;
            }
        }
    }

    // ---- phase 4b: state updates and snapshots ----------------------------------------
#pragma unroll
    for (int t = 0; t < TM; t++) {
        if (t < nt) {
            const float gam = expf(fminf(sh_gl[t], GGML_CUDA_GDN_EXP_CLAMP));
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                const int i = r * lanes + lane;
                s_shard[r] = gam * s_shard[r] + sh_k[t * S_v + i] * d[t];
            }

            if constexpr (keep_rs_t) {
                const int target_slot = nt - 1 - t;
                if (target_slot >= 0 && target_slot < K) {
                    float * snap = st_out + target_slot * state_slot_stride;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        const int i = r * lanes + lane;
                        snap[(int64_t) col * S_v + i] = s_shard[r];
                    }
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes + lane;
            st_out[(int64_t) col * S_v + i] = s_shard[r];
        }
    }
}

// Smallest supported chunk width that covers n_tokens. The chunked kernel unrolls its
// substitution / output / state phases over this width, so a T=8 verify block must not be
// compiled at 16: the fixed part of the kernel (TM cross-lane reductions in phase 2, a
// TM(TM-1)/2 FMA chain in phase 3, TM*S_v*2 floats of staging LDS) is what made T=8 cost
// 105 us/layer against 8.6 us for the T=1 autoregressive kernel. Widths are powers of two
// to bound template instantiations to 4 per (S_v, keep_rs_t).
static int gdn_chunk_width(int64_t n_tokens) {
    if (n_tokens <= 2) { return 2; }
    if (n_tokens <= 4) { return 4; }
    if (n_tokens <= 8) { return 8; }
    return GGML_CUDA_GDN_CHUNK_MAX;
}

template <bool keep_rs_t>
static void launch_gated_delta_net_chunked(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, cudaStream_t stream) {
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int num_warps = 4;
    dim3      grid_dims(H, n_seqs, (S_v + num_warps - 1) / num_warps);
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const int tm = gdn_chunk_width(n_tokens);
    GGML_ASSERT(n_tokens <= tm);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

#define GGML_CUDA_GDN_LAUNCH_CHUNKED(SV, TMV)                                                \
    ggml_cuda_kernel_launch(gated_delta_net_chunked_cuda<(SV), (TMV), keep_rs_t>,            \
        launch_params, q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,                      \
        n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,                                      \
        sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K)

#define GGML_CUDA_GDN_LAUNCH_CHUNKED_SV(SV)                                                  \
    switch (tm) {                                                                            \
        case  2: GGML_CUDA_GDN_LAUNCH_CHUNKED((SV),  2); break;                              \
        case  4: GGML_CUDA_GDN_LAUNCH_CHUNKED((SV),  4); break;                              \
        case  8: GGML_CUDA_GDN_LAUNCH_CHUNKED((SV),  8); break;                              \
        case 16: GGML_CUDA_GDN_LAUNCH_CHUNKED((SV), 16); break;                              \
        default: GGML_ABORT("fatal error");                                                  \
    }

    switch (S_v) {
        case  16: GGML_CUDA_GDN_LAUNCH_CHUNKED_SV( 16); break;
        case  32: GGML_CUDA_GDN_LAUNCH_CHUNKED_SV( 32); break;
        case  64: GGML_CUDA_GDN_LAUNCH_CHUNKED_SV( 64); break;
        case 128: GGML_CUDA_GDN_LAUNCH_CHUNKED_SV(128); break;
        default:
            GGML_ABORT("fatal error");
            break;
    }

#undef GGML_CUDA_GDN_LAUNCH_CHUNKED_SV
#undef GGML_CUDA_GDN_LAUNCH_CHUNKED
}

// ---------------------------------------------------------------------------------------
// GGML_CUDA_GDN_VERIFY_FAST: S_v == 128, scalar-gate, 2 <= n_tokens <= 16 verify kernel. Same UT-transform
// algebra and the same exp clamp as gated_delta_net_chunked_cuda (read that comment), restructured:
//   * one CTA = NW warps of one (head, seq); the Gram blocks A/P and the staged k/q/g/beta are computed
//     ONCE per CTA and shared by CPW columns per warp (the original redoes them in each of the S_v/4 CTAs
//     of a (head, seq) and syncs 3x before the first state byte is requested);
//   * the CPW state columns are requested at kernel entry (before the staging/Gram phases), so the 512 B
//     column loads are in flight while the Gram blocks are computed;
//   * each lane owns 4 consecutive rows of a column: 16 B state loads/stores, a warp moves a full 512 B
//     column row per instruction; snapshot stores are non-temporal (write-only data);
//   * the (head, seq) gate prefix sum is recomputed per thread from LDS (no tid==0 serial phase / barrier).
// Results equal the original kernel up to fp32 summation order (rows are grouped 4-per-lane here).
// Needs 16 B aligned q/k rows and state pointers (checked by the launcher, which falls back otherwise).
// ---------------------------------------------------------------------------------------
template <int TM, int NW, int CPW, bool keep_rs_t>
__global__ void __launch_bounds__(32 * NW, 2)
gated_delta_net_verify_fast_cuda(const float * q,
                                 const float * k,
                                 const float * v,
                                 const float * g,
                                 const float * beta,
                                 const float * curr_state,
                                 float *       dst,
                                 float *       state,
                                 int64_t       H,
                                 int64_t       n_tokens,
                                 int64_t       sq1,
                                 int64_t       sq2,
                                 int64_t       sq3,
                                 int64_t       sv1,
                                 int64_t       sv2,
                                 int64_t       sv3,
                                 int64_t       sb1,
                                 int64_t       sb2,
                                 int64_t       sb3,
                                 const uint3   neqk1_magic,
                                 const uint3   rq3_magic,
                                 float         scale,
                                 int64_t       state_slot_stride,
                                 int           K) {
    constexpr int S_v = 128;
    static_assert(TM >= 2 && TM <= GGML_CUDA_GDN_CHUNK_MAX, "chunk width out of range");
    static_assert(S_v % (NW * CPW) == 0, "columns per CTA must divide S_v");
    constexpr int cols_per_cta = NW * CPW;

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      lane     = threadIdx.x;               // 0..31, owns rows 4*lane .. 4*lane+3
    const int      wid      = threadIdx.y;
    const int      tid      = wid * 32 + lane;
    constexpr int  nthreads = 32 * NW;
    const int      nt       = (int) n_tokens;
    const int      col0     = blockIdx.z * cols_per_cta + wid * CPW; // this warp's first column

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    __shared__ __align__(16) float sh_k[TM * S_v];
    __shared__ __align__(16) float sh_q[TM * S_v];
    __shared__ float sh_gl[TM];
    __shared__ float sh_bt[TM];
    __shared__ float sh_A[TM * TM];
    __shared__ float sh_P[TM * TM];

    ggml_cuda_pdl_sync();

    // ---- state columns requested first: they overlap with the staging and Gram phases ----
    const int64_t state_in_offset  = ((int64_t) sequence * H + h_idx) * S_v * S_v;
    const float * s_in             = curr_state + state_in_offset;
    float4 s4[CPW];
#pragma unroll
    for (int c = 0; c < CPW; c++) {
        s4[c] = *(const float4 *) (s_in + (int64_t) (col0 + c) * S_v + lane * 4);
    }

    // ---- stage k, q (16 B), beta, gate ----
    for (int e = tid; e < nt * (S_v / 4); e += nthreads) {
        const int t  = e / (S_v / 4);
        const int i4 = e - t * (S_v / 4);
        const float * k_t = k + iq3 * sq3 + (int64_t) t * sq2 + iq1 * sq1;
        const float * q_t = q + iq3 * sq3 + (int64_t) t * sq2 + iq1 * sq1;
        *(float4 *) (sh_k + t * S_v + i4 * 4) = *(const float4 *) (k_t + i4 * 4);
        *(float4 *) (sh_q + t * S_v + i4 * 4) = *(const float4 *) (q_t + i4 * 4);
    }
    for (int i = tid; i < TM * TM; i += nthreads) {
        sh_A[i] = 0.0f;
        sh_P[i] = 0.0f;
    }
    for (int t = tid; t < nt; t += nthreads) {
        const int64_t gb = (int64_t) sequence * sb3 + (int64_t) t * sb2 + h_idx * sb1;
        sh_gl[t] = g[gb];
        sh_bt[t] = beta[gb];
    }
    __syncthreads();

    // inclusive prefix sum of the raw log decay, per thread (nt <= TM adds, LDS broadcast reads)
    float G[TM];
    {
        float acc = 0.0f;
#pragma unroll
        for (int t = 0; t < TM; t++) {
            if (t < nt) {
                acc += sh_gl[t];
            }
            G[t] = acc;
        }
    }

    // ---- Gram blocks: pairs (t, j<=t), one warp-wide reduction per pair, NW pairs in flight ----
    const int npairs = (nt * (nt + 1)) / 2;
    for (int p = wid; p < npairs; p += NW) {
        int t = 0;
        int j = p;
        while (j > t) {
            j -= t + 1;
            t++;
        }
        const float4 kt = *(const float4 *) (sh_k + t * S_v + lane * 4);
        const float4 kj = *(const float4 *) (sh_k + j * S_v + lane * 4);
        const float4 qt = *(const float4 *) (sh_q + t * S_v + lane * 4);
        float pkk = kt.x * kj.x; pkk += kt.y * kj.y; pkk += kt.z * kj.z; pkk += kt.w * kj.w;
        float pkq = kj.x * qt.x; pkq += kj.y * qt.y; pkq += kj.z * qt.z; pkq += kj.w * qt.w;
        const float2 red = warp_reduce_sum<32>(make_float2(pkk, pkq));
        if (lane == 0) {
            // G[t]-G[j] from the LDS gate (t, j are not compile-time here)
            float Gt = 0.0f, Gj = 0.0f;
            for (int u = 0; u <= t; u++) {
                Gt += sh_gl[u];
                if (u == j) { Gj = Gt; }
            }
            const float e = expf(fminf(Gt - Gj, GGML_CUDA_GDN_EXP_CLAMP));
            if (j < t) {
                sh_A[t * TM + j] = sh_bt[t] * e * red.x;
            }
            sh_P[t * TM + j] = e * red.y;
        }
    }
    __syncthreads();

    // per-token constants, identical on every lane
    float ct_[TM];
    float gam_[TM];
#pragma unroll
    for (int t = 0; t < TM; t++) {
        ct_[t]  = expf(fminf(G[t], GGML_CUDA_GDN_EXP_CLAMP));
        gam_[t] = expf(fminf(t < nt ? sh_gl[t] : 0.0f, GGML_CUDA_GDN_EXP_CLAMP));
    }

    float * attn_data = dst + ((int64_t) sequence * n_tokens * H + h_idx) * S_v;
    float * st_out    = state + ((int64_t) sequence * H + h_idx) * S_v * S_v;

#pragma unroll
    for (int c = 0; c < CPW; c++) {
        const int col = col0 + c;
        const float4 s = s4[c];

        float u [TM];
        float ob[TM];
#pragma unroll
        for (int t = 0; t < TM; t++) {
            float pu = 0.0f;
            float pw = 0.0f;
            if (t < nt) {
                const float4 kt = *(const float4 *) (sh_k + t * S_v + lane * 4);
                const float4 qt = *(const float4 *) (sh_q + t * S_v + lane * 4);
                pu = s.x * kt.x; pu += s.y * kt.y; pu += s.z * kt.z; pu += s.w * kt.w;
                pw = s.x * qt.x; pw += s.y * qt.y; pw += s.z * qt.z; pw += s.w * qt.w;
            }
            const float2 red = warp_reduce_sum<32>(make_float2(pu, pw));
            if (t < nt) {
                const float vt = v[(int64_t) sequence * sv3 + (int64_t) t * sv2 + h_idx * sv1 + col];
                u [t] = sh_bt[t] * (vt - ct_[t] * red.x);
                ob[t] = ct_[t] * red.y;
            } else {
                u [t] = 0.0f;
                ob[t] = 0.0f;
            }
        }

        float d[TM];
#pragma unroll
        for (int t = 0; t < TM; t++) {
            float acc = u[t];
#pragma unroll
            for (int j = 0; j < TM; j++) {
                if (j < t) {
                    acc -= sh_A[t * TM + j] * d[j];
                }
            }
            d[t] = acc;
        }

        // outputs: lane t < nt writes token t (parallel lanes instead of lane 0 looping)
#pragma unroll
        for (int t = 0; t < TM; t++) {
            if (t < nt) {
                float o = ob[t];
#pragma unroll
                for (int j = 0; j < TM; j++) {
                    if (j <= t) {
                        o += sh_P[t * TM + j] * d[j];
                    }
                }
                if (lane == 0) {
                    attn_data[(int64_t) t * S_v * H + col] = o * scale;
                }
            }
        }

        // state updates (+ snapshots), registers only
        float4 sr = s;
#pragma unroll
        for (int t = 0; t < TM; t++) {
            if (t < nt) {
                const float4 kt = *(const float4 *) (sh_k + t * S_v + lane * 4);
                sr.x = gam_[t] * sr.x + kt.x * d[t];
                sr.y = gam_[t] * sr.y + kt.y * d[t];
                sr.z = gam_[t] * sr.z + kt.z * d[t];
                sr.w = gam_[t] * sr.w + kt.w * d[t];
                if constexpr (keep_rs_t) {
                    const int target_slot = nt - 1 - t;
                    if (target_slot >= 0 && target_slot < K) {
                        float4 * snap = (float4 *) (st_out + target_slot * state_slot_stride + (int64_t) col * S_v + lane * 4);
                        __builtin_nontemporal_store(sr.x, (float *) snap + 0);
                        __builtin_nontemporal_store(sr.y, (float *) snap + 1);
                        __builtin_nontemporal_store(sr.z, (float *) snap + 2);
                        __builtin_nontemporal_store(sr.w, (float *) snap + 3);
                    }
                }
            }
        }
        if constexpr (!keep_rs_t) {
            *(float4 *) (st_out + (int64_t) col * S_v + lane * 4) = sr;
        }
    }
}

static bool ggml_cuda_gdn_verify_fast_enabled() {
    static const bool enabled = []() {
        const char * s = std::getenv("GGML_CUDA_GDN_VERIFY_FAST");
        return s != nullptr && std::atoi(s) != 0;
    }();
    return enabled;
}

// returns false (nothing launched) when the shape / alignment is outside the fast kernel's contract
template <bool keep_rs_t>
static bool launch_gated_delta_net_verify_fast(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, cudaStream_t stream) {
    const auto & dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    if (S_v != 128 || dev.warp_size != 32 || n_tokens < 2 || n_tokens > GGML_CUDA_GDN_CHUNK_MAX) {
        return false;
    }
    auto al16 = [](const void * p) { return ((uintptr_t) p & 15) == 0; };
    if (!al16(q_d) || !al16(k_d) || !al16(s_d) || !al16(state_d) ||
        (sq1 | sq2 | sq3 | state_slot_stride) % 4 != 0) {
        return false;
    }

    constexpr int NW = 8;
    // split the 128 columns of a (head, seq) over ZS CTAs: enough CTAs to cover the SMs twice
    int zs = 2;
    while (zs < 8 && H * n_seqs * zs < 2 * dev.nsm) {
        zs *= 2;
    }
    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);
    const int   tm          = gdn_chunk_width(n_tokens);

#define GGML_CUDA_GDN_VF_LAUNCH(TMV, CPWV)                                                           \
    {                                                                                                \
        const ggml_cuda_kernel_launch_params lp(dim3(H, n_seqs, zs), dim3(32, NW, 1), 0, stream);    \
        ggml_cuda_kernel_launch(gated_delta_net_verify_fast_cuda<(TMV), NW, (CPWV), keep_rs_t>, lp,  \
            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens, sq1, sq2, sq3,                \
            sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K);      \
    }
#define GGML_CUDA_GDN_VF_CPW(TMV)                                                                    \
    switch (zs) {                                                                                    \
        case 2:  GGML_CUDA_GDN_VF_LAUNCH(TMV, 8); break;                                             \
        case 4:  GGML_CUDA_GDN_VF_LAUNCH(TMV, 4); break;                                             \
        default: GGML_CUDA_GDN_VF_LAUNCH(TMV, 2); break;                                             \
    }
    switch (tm) {
        case  2: GGML_CUDA_GDN_VF_CPW( 2); break;
        case  4: GGML_CUDA_GDN_VF_CPW( 4); break;
        case  8: GGML_CUDA_GDN_VF_CPW( 8); break;
        case 16: GGML_CUDA_GDN_VF_CPW(16); break;
        default: return false;
    }
#undef GGML_CUDA_GDN_VF_CPW
#undef GGML_CUDA_GDN_VF_LAUNCH
    return true;
}

// Chunk width for the long-sequence prefill kernel below. Independent of
// GGML_CUDA_GDN_CHUNK_MAX (that one bounds the MTP-verify chunked kernel's *compiled*
// unroll width and stays 16). 64 is the standard FLA chunk_gated_delta_rule width.
#define GGML_CUDA_GDN_PREFILL_CHUNK 64

// ---------------------------------------------------------------------------------------
// Chunked GDA kernel for LONG prefill token blocks (n_tokens > GGML_CUDA_GDN_CHUNK_MAX,
// scalar gate only). Same UT-transform algebra as gated_delta_net_chunked_cuda above (read
// that comment first for the derivation of A, P, u, d, o) but looped over sequential
// GGML_CUDA_GDN_PREFILL_CHUNK-token chunks instead of compiled for one fixed-width block:
// the running state S is carried across chunks in registers (s_shard), the same way the
// per-token autoregressive kernel carries s_shard across tokens.
//
// Precision: the K/Q staging tiles and the P (inclusive) Gram block are kept in shared
// memory as fp16 so the running-state registers plus two C x S_v chunk tiles fit inside a
// 64 KB workgroup LDS budget at S_v = 128 (see the LDS accounting at the launcher). The
// running state, the A (strict) Gram block that feeds the serial forward-substitution
// recursion, and all elementwise decay math (g, beta, prefix sums) stay fp32. Every dot
// product still accumulates in fp32 registers -- only the stored operands are rounded to
// fp16 -- which is the accuracy tradeoff flagged in test_gated_delta_net's max_nmse_err()
// override for n_seq_tokens > GGML_CUDA_GDN_CHUNK_MAX.
//
// This kernel NEVER emits K-snapshot slots. It always produces exactly the plain final
// state after its own n_tokens tokens, in the SAME layout gated_delta_net_cuda's
// !keep_rs_t branch writes (state + (sequence*H+h_idx)*S_v*S_v). When K > 1,
// ggml_cuda_op_gated_delta_net_impl composes this kernel over the token prefix [0, T0)
// with a short tail of the LAST K tokens re-run by the existing autoregressive kernel
// (which alone knows how to emit snapshot slots), feeding this kernel's output state to
// the tail launch as curr_state. Ragged final chunks (n_tokens % C != 0) are handled by
// the same "if (t < nt)" masking gated_delta_net_chunked_cuda already uses: rows t >= nt
// are zeroed (beta = 0 -> d = 0, so they cannot perturb the running state) and never
// written to dst or folded into the state update.
// ---------------------------------------------------------------------------------------
template <int S_v, int C>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 1)
gated_delta_net_prefill_cuda(const float * q,
                              const float * k,
                              const float * v,
                              const float * g,
                              const float * beta,
                              const float * curr_state,
                              float *       dst,
                              float *       state,
                              int64_t       H,
                              int64_t       n_tokens, // T0: this launch's own token count
                              int64_t       n_seqs,
                              int64_t       sq1,
                              int64_t       sq2,
                              int64_t       sq3,
                              int64_t       sv1,
                              int64_t       sv2,
                              int64_t       sv3,
                              int64_t       sb1,
                              int64_t       sb2,
                              int64_t       sb3,
                              const uint3   neqk1_magic,
                              const uint3   rq3_magic,
                              float         scale,
                              int64_t       dst_seq_stride) {
    constexpr int lanes         = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % lanes == 0, "S_v must be a multiple of the reduction width");
    constexpr int rows_per_lane = S_v / lanes;
    constexpr int nwarps        = 4;

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const int      lane     = threadIdx.x;
    const int      wid      = threadIdx.y;
    const int      col      = blockIdx.z * nwarps + wid;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    const int     nthreads = lanes * nwarps;
    const int     tid      = wid * lanes + lane;
    const int64_t T0       = n_tokens;

    __shared__ half  sh_k [C * S_v];
    __shared__ half  sh_q [C * S_v];
    __shared__ float sh_gl[C];        // per-token raw log decay
    __shared__ float sh_G [C];        // inclusive prefix sum of sh_gl
    __shared__ float sh_bt[C];        // beta
    __shared__ float sh_A [C * C];    // beta_t * exp(G_t-G_j) * (k_t . k_j), j <  t   (fp32)
    __shared__ half  sh_P [C * C];    // exp(G_t-G_j) * (k_j . q_t),          j <= t   (fp16)

    ggml_cuda_pdl_sync();

    const int64_t state_in_offset  = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset = (sequence * H + h_idx) * S_v * S_v;
    const float * s_in             = curr_state + state_in_offset + (int64_t) col * S_v;
    float *       st_out           = state + state_out_offset;

    float s_shard[rows_per_lane];
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        s_shard[r] = s_in[r * lanes + lane];
    }

    float * attn_data = dst + (sequence * dst_seq_stride * H + h_idx) * S_v;

    for (int64_t cbase = 0; cbase < T0; cbase += C) {
        // guard the previous iteration's phase-4 shared reads before phase 0 overwrites them
        __syncthreads();

        const int64_t remain = T0 - cbase;
        const int     nt     = (int) (remain < (int64_t) C ? remain : (int64_t) C);

        // ---- phase 0: stage k / q / beta / gate for this chunk -------------------------
        for (int t = 0; t < nt; t++) {
            const int64_t tg  = cbase + t;
            const float * k_t = k + iq3 * sq3 + tg * sq2 + iq1 * sq1;
            const float * q_t = q + iq3 * sq3 + tg * sq2 + iq1 * sq1;
            for (int i = tid; i < S_v; i += nthreads) {
                sh_k[t * S_v + i] = __float2half(k_t[i]);
                sh_q[t * S_v + i] = __float2half(q_t[i]);
            }
        }
        for (int i = tid; i < C * C; i += nthreads) {
            sh_A[i] = 0.0f;
            sh_P[i] = __float2half(0.0f);
        }
        for (int t = tid; t < nt; t += nthreads) {
            const int64_t tg = cbase + t;
            const int64_t gb = sequence * sb3 + tg * sb2 + h_idx * sb1;
            sh_gl[t] = g[gb];
            sh_bt[t] = beta[gb];
        }
        __syncthreads();

        if (tid == 0) {
            float acc = 0.0f;
            for (int t = 0; t < nt; t++) {
                acc     += sh_gl[t];
                sh_G[t]  = acc;
            }
        }
        __syncthreads();

        // ---- phase 1: Gram blocks (independent reductions) -----------------------------
        const int npairs = (nt * (nt + 1)) / 2;
        const int niter   = (npairs + nwarps - 1) / nwarps;

        for (int it = 0; it < niter; it++) {
            const int  p     = it * nwarps + wid;
            const bool valid = p < npairs;

            int t = 0;
            int j = valid ? p : 0;
            while (j > t) {
                j -= t + 1;
                t++;
            }

            float pkk = 0.0f;
            float pkq = 0.0f;
            if (valid) {
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int   i  = r * lanes + lane;
                    const float kt = __half2float(sh_k[t * S_v + i]);
                    const float kj = __half2float(sh_k[j * S_v + i]);
                    const float qt = __half2float(sh_q[t * S_v + i]);
                    pkk += kt * kj;
                    pkq += kj * qt;
                }
            }

            const float2 red = warp_reduce_sum<lanes>(make_float2(pkk, pkq));

            if (valid && lane == 0) {
                const float e = expf(fminf(sh_G[t] - sh_G[j], GGML_CUDA_GDN_EXP_CLAMP));
                if (j < t) {
                    sh_A[t * C + j] = sh_bt[t] * e * red.x;
                }
                sh_P[t * C + j] = __float2half(e * red.y);
            }
        }
        __syncthreads();

        // ---- phase 2: u_t and the S_0 part of o_t (independent reductions) -------------
        float u [C];
        float ob[C];
        for (int t = 0; t < C; t++) {
            float pu = 0.0f;
            float pw = 0.0f;
            if (t < nt) {
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes + lane;
                    pu += s_shard[r] * __half2float(sh_k[t * S_v + i]);
                    pw += s_shard[r] * __half2float(sh_q[t * S_v + i]);
                }
            }

            const float2 red = warp_reduce_sum<lanes>(make_float2(pu, pw));

            if (t < nt) {
                const int64_t tg = cbase + t;
                const float   ct = expf(fminf(sh_G[t], GGML_CUDA_GDN_EXP_CLAMP));
                const float   vt = v[sequence * sv3 + tg * sv2 + h_idx * sv1 + col];
                u [t] = sh_bt[t] * (vt - ct * red.x);
                ob[t] = ct * red.y;
            } else {
                u [t] = 0.0f;
                ob[t] = 0.0f;
            }
        }

        // ---- phase 3: forward substitution -- serial in t, no cross-lane op ------------
        float d[C];
        for (int t = 0; t < C; t++) {
            float acc = u[t];
            for (int j = 0; j < t && j < C; j++) {
                acc -= sh_A[t * C + j] * d[j];
            }
            d[t] = acc;
        }

        // ---- phase 4a: outputs -----------------------------------------------------------
        for (int t = 0; t < C; t++) {
            if (t < nt) {
                float o = ob[t];
                for (int j = 0; j <= t; j++) {
                    o += __half2float(sh_P[t * C + j]) * d[j];
                }
                if (lane == 0) {
                    attn_data[(cbase + t) * S_v * H + col] = o * scale;
                }
            }
        }

        // ---- phase 4b: state update (no snapshots -- see kernel comment) ---------------
        for (int t = 0; t < C; t++) {
            if (t < nt) {
                const float gam = expf(fminf(sh_gl[t], GGML_CUDA_GDN_EXP_CLAMP));
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes + lane;
                    s_shard[r]  = gam * s_shard[r] + __half2float(sh_k[t * S_v + i]) * d[t];
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i          = r * lanes + lane;
        st_out[col * S_v + i] = s_shard[r];
    }
}

static void launch_gated_delta_net_prefill(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t dst_seq_stride, cudaStream_t stream) {
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int num_warps = 4;
    dim3      grid_dims(H, n_seqs, (S_v + num_warps - 1) / num_warps);
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

#define GGML_CUDA_GDN_LAUNCH_PREFILL(SV)                                                    \
    ggml_cuda_kernel_launch(gated_delta_net_prefill_cuda<(SV), GGML_CUDA_GDN_PREFILL_CHUNK>, \
        launch_params, q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,                      \
        n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,                                      \
        sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, dst_seq_stride)

    switch (S_v) {
        case  16: GGML_CUDA_GDN_LAUNCH_PREFILL( 16); break;
        case  32: GGML_CUDA_GDN_LAUNCH_PREFILL( 32); break;
        case  64: GGML_CUDA_GDN_LAUNCH_PREFILL( 64); break;
        case 128: GGML_CUDA_GDN_LAUNCH_PREFILL(128); break;
        default:
            GGML_ABORT("fatal error");
            break;
    }

#undef GGML_CUDA_GDN_LAUNCH_PREFILL
}

// =========================================================================================
// WMMA long-prefill kernel (RDNA4 matrix cores). Same chunked GDA algebra as
// gated_delta_net_prefill_cuda above, but every per-chunk matmul (A = K K^T, P = Q K^T,
// v_new = u - w.S, o_inter = (c*q).S, S += (k*decay)^T v_new) runs on the WMMA units via
// ggml_cuda_mma's tile<> abstraction (ggml/src/ggml-cuda/mma.cuh), instead of the scalar
// warp-reduction dot products the fallback kernel above uses. Only the O(C^2) forward
// substitution for u/w stays scalar (it is inherently serial and small).
//
// This uses the FLA-standard decomposition (distinct from the fallback kernel's folded
// per-token recurrence): u = T.(beta*v), w = T.(beta*c*k) are computed WITHOUT the running
// state (T = (I+A)^-1 applied via forward substitution), then v_new = u - w.S and
// o_inter = (c*q).S are separate matmuls against the state carried from the previous chunk.
// u, w, v_new and the elementwise decay/beta/gate math all stay fp32; only WMMA operands
// (K, Q, w, c*q, k*decay, v_new-as-operand, S-as-operand) are rounded to fp16.
//
// This template (and its host-side launcher below) is defined UNCONDITIONALLY, not behind
// an `#if defined(AMD_WMMA_AVAILABLE)` guard: HIP compiles a .cu file's host and device code
// in separate passes, and RDNA4/RDNA3/AMD_WMMA_AVAILABLE are only guaranteed visible in the
// device-code pass -- wrapping the launcher (host code) in that guard silently compiled it
// out on the host pass in testing (caught as an "unused variable" warning on the dispatcher's
// `cc`, not a runtime symptom -- worth knowing about since it is an easy mistake to repeat
// elsewhere in this file). mma.cuh's own tile<>/mma() specializations already fall back to
// NO_DEVICE_CODE (or a different, CUDA/RDNA3-shaped lane mapping this kernel does not intend
// to use) on architectures this kernel isn't validated for, so the body below compiles
// everywhere; ggml_cuda_op_gated_delta_net_impl's `wmma_ok` runtime check (amd_wmma_available
// && GGML_CUDA_CC_IS_RDNA4) is what actually keeps this kernel from being LAUNCHED anywhere
// but RDNA4 (gfx12) hardware, where get_i/get_j (mma.cuh) are validated for this fragment
// layout.
template <int S_v, int C, bool DebugCheck>
__global__ void __launch_bounds__(128, 1)
gated_delta_net_prefill_wmma_cuda(const float * q,
                                   const float * k,
                                   const float * v,
                                   const float * g,
                                   const float * beta,
                                   const float * curr_state,
                                   float *       dst,
                                   float *       state,
                                   int64_t       H,
                                   int64_t       n_tokens, // T0: this launch's own token count
                                   int64_t       n_seqs,
                                   int64_t       sq1,
                                   int64_t       sq2,
                                   int64_t       sq3,
                                   int64_t       sv1,
                                   int64_t       sv2,
                                   int64_t       sv3,
                                   int64_t       sb1,
                                   int64_t       sb2,
                                   int64_t       sb3,
                                   const uint3   neqk1_magic,
                                   const uint3   rq3_magic,
                                   float         scale,
                                   int64_t       dst_seq_stride) {
    // ---- geometry ------------------------------------------------------------------------
    // Workgroup = (v-head h, sequence, 32-column v-STRIPE). The gated delta rule is
    // independent per value column: S[:,n] only depends on q/k/beta/g and S[:,n] itself, so
    // splitting the whole S_v range across separate workgroups (instead of across waves
    // within ONE workgroup, as the previous version did) means each workgroup only ever
    // holds a 32-column slice of the running state in registers -- no cross-wave "owner"
    // rotation, no giant persistent accumulator. The Gram matrices A, P and the
    // forward-substitution matrix T are recomputed redundantly per stripe (they are 64x64,
    // "tiny" per the design review that asked for this).
    constexpr int WT   = 16;   // WMMA tile width (M=N=K=16)
    constexpr int SW   = 32;   // stripe width (fixed, independent of S_v)
    constexpr int nwarps = 4;
    constexpr int CT   = C / WT;         // token tiles (4 for C=64)
    constexpr int ST   = S_v / WT;       // total S_v row-tiles (8 @128, 4 @64)
    constexpr int SNT  = SW / WT;        // stripe col-tiles (2, fixed)
    constexpr int RPW  = ST / nwarps;    // S row-tiles owned by each wave (2 @128, 1 @64)
    static_assert(C % WT == 0 && S_v % WT == 0 && SW % WT == 0, "S_v/C/SW must be multiples of 16");
    static_assert(ST % nwarps == 0, "S_v/16 must split evenly across 4 waves");
    static_assert(CT == nwarps, "Gram-phase wave->row-tile assignment assumes C/16 == 4");

    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;
    const uint32_t sidx     = blockIdx.z;             // stripe index: this WG's columns are [sidx*SW, sidx*SW+SW)
    const int      lane     = threadIdx.x;            // 0..31 (one full wave32 per warp, required by WMMA)
    const int      wid      = threadIdx.y;            // 0..3
    const int      tid      = wid * 32 + lane;
    constexpr int  nthreads = 32 * nwarps;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);
    const int64_t  T0  = n_tokens;
    const int      col0 = (int) sidx * SW;            // this WG's first output/state column

    // ---- LDS: distinct, non-aliased buffers (no phase-to-phase byte reuse this time --
    // budget allows it and it removes a whole class of aliasing bugs). ~59 KB at S_v=128.
    __shared__ half2 sh_k[C * S_v / 2];    // -> becomes w  in place after phase 2
    __shared__ half2 sh_q[C * S_v / 2];    // -> becomes cq in place after phase 3a, then k*decay after phase 3b
    __shared__ half2 sh_v[C * SW / 2];     // this stripe's V only
    __shared__ half  sh_A[C * C];          // -> becomes S-stage (transposed, full S_v x SW) after phase 2
    __shared__ half  sh_P[C * C];
    __shared__ half2 sh_u[C * SW / 2];
    __shared__ half2 sh_vnT[SW * C / 2];   // v_new, transposed: vnT[n][t]
    __shared__ float sh_G[C];              // inclusive prefix sum of the raw log-decay
    __shared__ float sh_Gc;                // sh_G[nt-1]: this chunk's total log-decay

    ggml_cuda_pdl_sync();

    // ---- running state: THIS stripe only, held as WMMA accumulator tiles in registers for
    // the whole kernel. Wave wid owns S row-tiles [wid*RPW, wid*RPW+RPW), all SNT col-tiles
    // (the full stripe): RPW*SNT tiles/wave = 4 tiles (32 VGPRs/lane) at S_v=128.
    const int64_t state_in_offset  = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset = (sequence * H + h_idx) * S_v * S_v;
    const float * s_in   = curr_state + state_in_offset;
    float *       st_out = state + state_out_offset;

    mma::tile<16, 16, float> S_tiles[RPW][SNT];
#pragma unroll
    for (int m = 0; m < RPW; m++) {
#pragma unroll
        for (int n = 0; n < SNT; n++) {
            mma::load_generic(S_tiles[m][n], s_in + (int64_t) (wid * RPW + m) * WT * S_v + col0 + n * WT, S_v);
        }
    }

    float * attn_data = dst + (sequence * dst_seq_stride * H + h_idx) * S_v;

    for (int64_t cbase = 0; cbase < T0; cbase += C) {
        __syncthreads(); // guard previous chunk's LDS reads before this chunk overwrites them

        const int64_t remain = T0 - cbase;
        const int     nt     = (int) (remain < (int64_t) C ? remain : (int64_t) C);
        const bool    dbg    = DebugCheck && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 && cbase == 0;

        // ---- phase 0: stage K, Q (full S_v) and V (this stripe only) as fp16; prefix-sum
        // the raw log-decay. beta is re-read from global memory wherever needed (a cheap
        // per-token scalar) instead of staged, same as before.
        for (int t = 0; t < nt; t++) {
            const int64_t tg  = cbase + t;
            const float * k_t = k + iq3 * sq3 + tg * sq2 + iq1 * sq1;
            const float * q_t = q + iq3 * sq3 + tg * sq2 + iq1 * sq1;
            const float * v_t = v + sequence * sv3 + tg * sv2 + h_idx * sv1 + col0;
            for (int i = tid; i < S_v; i += nthreads) {
                ((half *) sh_k)[t * S_v + i] = __float2half(k_t[i]);
                ((half *) sh_q)[t * S_v + i] = __float2half(q_t[i]);
            }
            for (int i = tid; i < SW; i += nthreads) {
                ((half *) sh_v)[t * SW + i] = __float2half(v_t[i]);
            }
        }
        if (tid == 0) {
            float acc = 0.0f;
            for (int t = 0; t < nt; t++) {
                acc     += g[sequence * sb3 + (cbase + t) * sb2 + h_idx * sb1];
                sh_G[t]  = acc;
            }
            for (int t = nt; t < C; t++) {
                sh_G[t] = acc; // padding rows: never actually read, kept finite defensively
            }
            sh_Gc = sh_G[nt - 1];
        }
        __syncthreads();

        // ---- phase 1 (WMMA): Gram blocks A = K K^T (masked j<t), P = Q K^T (masked j<=t).
        // Wave wid owns output row-tile wid (CT == nwarps == 4), looping all n-tiles and all
        // S_v/16 contraction tiles.
        {
            mma::tile<16, 16, float> A_acc[CT];
            mma::tile<16, 16, float> P_acc[CT];
            for (int nti = 0; nti < CT; nti++) {
#pragma unroll
                for (int kk = 0; kk < ST; kk++) {
                    mma::tile<16, 8, half2> K_m, K_n, Q_m;
                    mma::load_ldmatrix(K_m, sh_k + (int64_t) wid * WT * (S_v / 2) + kk * 8, S_v / 2);
                    mma::load_ldmatrix(K_n, sh_k + (int64_t) nti * WT * (S_v / 2) + kk * 8, S_v / 2);
                    mma::load_ldmatrix(Q_m, sh_q + (int64_t) wid * WT * (S_v / 2) + kk * 8, S_v / 2);
                    mma::mma(A_acc[nti], K_m, K_n);
                    mma::mma(P_acc[nti], Q_m, K_n);
                }
            }
            for (int nti = 0; nti < CT; nti++) {
#pragma unroll
                for (int l = 0; l < A_acc[nti].ne; l++) {
                    const int t = wid * WT + A_acc[nti].get_i(l);
                    const int j = nti * WT + A_acc[nti].get_j(l);
                    const float e = expf(fminf(sh_G[t] - sh_G[j], GGML_CUDA_GDN_EXP_CLAMP));
                    float a_val = 0.0f;
                    if (j < t && t < nt && j < nt) {
                        const float beta_t = beta[sequence * sb3 + (cbase + t) * sb2 + h_idx * sb1];
                        a_val = beta_t * e * A_acc[nti].x[l];
                    }
                    float p_val = (j <= t) ? e * P_acc[nti].x[l] : 0.0f;
                    sh_A[t * C + j] = __float2half(a_val);
                    sh_P[t * C + j] = __float2half(p_val);
                }
            }
        }
        __syncthreads();

        if (dbg && tid == 0) {
            float max_diff = 0.0f;
            for (int t = 0; t < nt; t++) {
                for (int j = 0; j <= t; j++) {
                    float kk_dot = 0.0f, qk_dot = 0.0f;
                    for (int i = 0; i < S_v; i++) {
                        const float kt = __half2float(((half *) sh_k)[t * S_v + i]);
                        const float kj = __half2float(((half *) sh_k)[j * S_v + i]);
                        const float qt = __half2float(((half *) sh_q)[t * S_v + i]);
                        kk_dot += kt * kj;
                        qk_dot += kj * qt;
                    }
                    const float e = expf(fminf(sh_G[t] - sh_G[j], GGML_CUDA_GDN_EXP_CLAMP));
                    const float beta_t = beta[sequence * sb3 + (cbase + t) * sb2 + h_idx * sb1];
                    const float a_ref = (j < t) ? beta_t * e * kk_dot : 0.0f;
                    const float p_ref = e * qk_dot;
                    max_diff = fmaxf(max_diff, fabsf(a_ref - __half2float(sh_A[t * C + j])));
                    max_diff = fmaxf(max_diff, fabsf(p_ref - __half2float(sh_P[t * C + j])));
                }
            }
            printf("[GGML_GDN_WMMA_CHECK] chunk0 A/P max_abs_diff=%g\n", (double) max_diff);
        }

        // ---- phase 2 (scalar): forward substitution for u = T.(beta*v_stripe) [C,SW] and
        // w = T.(beta*c*k) [C,S_v]. Per-column, serial in t, writing straight into LDS (no
        // per-thread float[64] array -- that spilled in an earlier version of this kernel and
        // was the dominant cost of the SCALAR fallback path this WMMA kernel replaces). w is
        // written in place over sh_k (already fully consumed by phase 1 above).
        for (int col = tid; col < S_v; col += nthreads) {
            for (int t = 0; t < C; t++) {
                float bck = 0.0f;
                if (t < nt) {
                    const int64_t gb     = sequence * sb3 + (cbase + t) * sb2 + h_idx * sb1;
                    const float   beta_t = beta[gb];
                    const float   kt     = __half2float(((half *) sh_k)[t * S_v + col]);
                    const float   ct     = expf(fminf(sh_G[t], GGML_CUDA_GDN_EXP_CLAMP));
                    bck = beta_t * ct * kt;
                }
                float acc = bck;
                for (int j = 0; j < t; j++) {
                    const float a  = __half2float(sh_A[t * C + j]);
                    const float wj = __half2float(((half *) sh_k)[j * S_v + col]); // already-written w[j]
                    acc -= a * wj;
                }
                ((half *) sh_k)[t * S_v + col] = __float2half(acc); // now w[t][col]
            }
        }
        for (int col = tid; col < SW; col += nthreads) {
            for (int t = 0; t < C; t++) {
                float bv = 0.0f;
                if (t < nt) {
                    const int64_t gb     = sequence * sb3 + (cbase + t) * sb2 + h_idx * sb1;
                    const float   beta_t = beta[gb];
                    const float   vt     = __half2float(((half *) sh_v)[t * SW + col]);
                    bv = beta_t * vt;
                }
                float acc = bv;
                for (int j = 0; j < t; j++) {
                    const float a  = __half2float(sh_A[t * C + j]);
                    const float uj = __half2float(((half *) sh_u)[j * SW + col]); // already-written u[j]
                    acc -= a * uj;
                }
                ((half *) sh_u)[t * SW + col] = __float2half(acc); // now u[t][col]
            }
        }
        // turn sh_q (fully consumed by phase 1) into c*q, in place.
        for (int t = 0; t < C; t++) {
            const float ct = expf(fminf(sh_G[t], GGML_CUDA_GDN_EXP_CLAMP));
            for (int i = tid; i < S_v; i += nthreads) {
                const float qv = __half2float(((half *) sh_q)[t * S_v + i]);
                ((half *) sh_q)[t * S_v + i] = __float2half(ct * qv);
            }
        }
        __syncthreads();

        // ---- stage S into LDS (transposed: Sstage[n][r] = S[r][n]), ALL WAVES IN PARALLEL --
        // each wave writes only its own row-tile range, so there is no cross-wave contention
        // and exactly one barrier is needed. Reuses sh_A's now-dead bytes (same C*C footprint
        // as SW*S_v: 64*64 == 32*128).
        half * sh_Sstage = (half *) sh_A; // [SW][S_v]
#pragma unroll
        for (int m = 0; m < RPW; m++) {
#pragma unroll
            for (int n = 0; n < SNT; n++) {
#pragma unroll
                for (int l = 0; l < S_tiles[m][n].ne; l++) {
                    const int r       = (wid * RPW + m) * WT + S_tiles[m][n].get_i(l);
                    const int n_local = n * WT + S_tiles[m][n].get_j(l);
                    sh_Sstage[n_local * S_v + r] = __float2half(S_tiles[m][n].x[l]);
                }
            }
        }
        __syncthreads();

        if (dbg && tid == 0) {
            float max_diff = 0.0f;
            for (int r = 0; r < S_v; r++) {
                for (int n = 0; n < SW; n++) {
                    const float sref = s_in[r * S_v + col0 + n];
                    max_diff = fmaxf(max_diff, fabsf(sref - __half2float(sh_Sstage[n * S_v + r])));
                }
            }
            printf("[GGML_GDN_WMMA_CHECK] chunk0 S-stage max_abs_diff=%g (vs curr_state, fp16 rounding only)\n",
                   (double) max_diff);
        }

        // ---- v_new = u - w.S (WMMA): wave wid owns token M-tile wid (CT == nwarps), both
        // N-tiles (the full stripe) -- 8 total output tiles / 4 waves = 2 tiles/wave.
        // Contraction is over the FULL S_v range via the just-staged Sstage, so every wave
        // sees the complete state regardless of which row-tiles it itself owns.
        {
            mma::tile<16, 16, float> D[SNT];
#pragma unroll
            for (int nlt = 0; nlt < SNT; nlt++) {
#pragma unroll
                for (int kk = 0; kk < ST; kk++) {
                    mma::tile<16, 8, half2> W_m, S_n;
                    mma::load_ldmatrix(W_m, sh_k + (int64_t) wid * WT * (S_v / 2) + kk * 8, S_v / 2);
                    mma::load_ldmatrix(S_n, (half2 *) sh_Sstage + (int64_t) nlt * WT * (S_v / 2) + kk * 8, S_v / 2);
                    mma::mma(D[nlt], W_m, S_n);
                }
            }
#pragma unroll
            for (int nlt = 0; nlt < SNT; nlt++) {
#pragma unroll
                for (int l = 0; l < D[nlt].ne; l++) {
                    const int t       = wid * WT + D[nlt].get_i(l);
                    const int n_local = nlt * WT + D[nlt].get_j(l);
                    const float u_val = __half2float(((half *) sh_u)[t * SW + n_local]);
                    const float vnew  = (t < nt) ? (u_val - D[nlt].x[l]) : 0.0f;
                    ((half *) sh_vnT)[n_local * C + t] = __float2half(vnew);
                }
            }
        }
        __syncthreads();

        if (dbg && tid == 0) {
            float max_diff = 0.0f;
            for (int t = 0; t < nt; t++) {
                for (int n = 0; n < SW; n++) {
                    float wS = 0.0f;
                    for (int r = 0; r < S_v; r++) {
                        wS += __half2float(((half *) sh_k)[t * S_v + r]) * __half2float(sh_Sstage[n * S_v + r]);
                    }
                    const float uv  = __half2float(((half *) sh_u)[t * SW + n]);
                    const float ref = uv - wS;
                    max_diff = fmaxf(max_diff, fabsf(ref - __half2float(((half *) sh_vnT)[n * C + t])));
                }
            }
            printf("[GGML_GDN_WMMA_CHECK] chunk0 v_new max_abs_diff=%g\n", (double) max_diff);
        }

        // ---- o_inter = (c*q).S (WMMA), same tile assignment as v_new; combine with the
        // scalar intra-chunk term o_intra = P . v_new (P is already zero above the diagonal
        // from phase 1's masking) and write the final output for this stripe.
        {
            mma::tile<16, 16, float> D[SNT];
#pragma unroll
            for (int nlt = 0; nlt < SNT; nlt++) {
#pragma unroll
                for (int kk = 0; kk < ST; kk++) {
                    mma::tile<16, 8, half2> CQ_m, S_n;
                    mma::load_ldmatrix(CQ_m, sh_q + (int64_t) wid * WT * (S_v / 2) + kk * 8, S_v / 2);
                    mma::load_ldmatrix(S_n, (half2 *) sh_Sstage + (int64_t) nlt * WT * (S_v / 2) + kk * 8, S_v / 2);
                    mma::mma(D[nlt], CQ_m, S_n);
                }
            }
#pragma unroll
            for (int nlt = 0; nlt < SNT; nlt++) {
#pragma unroll
                for (int l = 0; l < D[nlt].ne; l++) {
                    const int t = wid * WT + D[nlt].get_i(l);
                    if (t >= nt) {
                        continue;
                    }
                    const int n_local = nlt * WT + D[nlt].get_j(l);
                    const int n_col   = col0 + n_local;

                    float o_intra = 0.0f;
                    for (int j = 0; j <= t; j++) {
                        const float p_val = __half2float(sh_P[t * C + j]);
                        const float vn_j  = __half2float(((half *) sh_vnT)[n_local * C + j]);
                        o_intra += p_val * vn_j;
                    }
                    const float o = scale * (o_intra + D[nlt].x[l]);
                    attn_data[(cbase + t) * S_v * H + n_col] = o;

                    if (dbg && lane == 0 && wid == 0 && t < 2) {
                        float cqS = 0.0f;
                        for (int r = 0; r < S_v; r++) {
                            cqS += __half2float(((half *) sh_q)[t * S_v + r]) * __half2float(sh_Sstage[n_local * S_v + r]);
                        }
                        printf("[GGML_GDN_WMMA_CHECK] chunk0 o_inter[t=%d,n=%d] wmma=%g scalar=%g diff=%g\n",
                               t, n_local, (double) D[nlt].x[l], (double) cqS, (double) fabsf(D[nlt].x[l] - cqS));
                    }
                }
            }
        }
        __syncthreads();

        // ---- build k*decay (transposed [S_v][C]) for the S update, reloading k from global
        // (sh_k's fp16 copy became w above) -- reuses sh_q's (now dead) bytes.
        half * sh_kdecay = (half *) sh_q; // [S_v][C]
        for (int r = tid; r < S_v; r += nthreads) {
            for (int t = 0; t < C; t++) {
                float val = 0.0f;
                if (t < nt) {
                    const float kt  = k[iq3 * sq3 + (int64_t) (cbase + t) * sq2 + iq1 * sq1 + r];
                    const float dec = expf(fminf(sh_Gc - sh_G[t], GGML_CUDA_GDN_EXP_CLAMP));
                    val = kt * dec;
                }
                sh_kdecay[r * C + t] = __float2half(val);
            }
        }
        __syncthreads();

        // ---- S <- exp(Gc)*S + (k*decay)^T . v_new (WMMA): each wave updates only its own
        // RPW*SNT tiles (no cross-wave traffic at all for this step -- S is the OUTPUT here,
        // and wave ownership of S's row-tiles already matches the output tiling exactly).
        {
            const float c_C = expf(fminf(sh_Gc, GGML_CUDA_GDN_EXP_CLAMP));
#pragma unroll
            for (int m = 0; m < RPW; m++) {
#pragma unroll
                for (int n = 0; n < SNT; n++) {
#pragma unroll
                    for (int l = 0; l < S_tiles[m][n].ne; l++) {
                        S_tiles[m][n].x[l] *= c_C;
                    }
                }
            }
            // Sized 1x1 (not RPW x SNT) when DebugCheck is off so this costs ~0 registers on
            // the default fast path -- DebugCheck is a template param specifically so this
            // and the printf blocks below fold away entirely at compile time when unused.
            constexpr int DBG_RPW = DebugCheck ? RPW : 1;
            constexpr int DBG_SNT = DebugCheck ? SNT : 1;
            mma::tile<16, 16, float> S_before[DBG_RPW][DBG_SNT];
            if constexpr (DebugCheck) {
                if (dbg) {
#pragma unroll
                    for (int m = 0; m < RPW; m++) {
#pragma unroll
                        for (int n = 0; n < SNT; n++) {
                            S_before[m][n] = S_tiles[m][n];
                        }
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < RPW; m++) {
#pragma unroll
                for (int n = 0; n < SNT; n++) {
#pragma unroll
                    for (int kk = 0; kk < CT; kk++) {
                        mma::tile<16, 8, half2> Kd_m, Vn_n;
                        mma::load_ldmatrix(Kd_m, (half2 *) sh_kdecay + (int64_t) (wid * RPW + m) * WT * (C / 2) + kk * 8, C / 2);
                        mma::load_ldmatrix(Vn_n, sh_vnT + (int64_t) n * WT * (C / 2) + kk * 8, C / 2);
                        mma::mma(S_tiles[m][n], Kd_m, Vn_n);
                    }
                }
            }
            if constexpr (DebugCheck) {
            if (dbg && lane == 0 && wid == 0) {
                float max_diff = 0.0f;
                for (int m = 0; m < RPW; m++) {
                    for (int n = 0; n < SNT; n++) {
                        for (int l = 0; l < S_tiles[m][n].ne; l++) {
                            const int r       = (wid * RPW + m) * WT + S_tiles[m][n].get_i(l);
                            const int n_local = n * WT + S_tiles[m][n].get_j(l);
                            float outer = 0.0f;
                            for (int t = 0; t < C; t++) {
                                outer += __half2float(sh_kdecay[r * C + t]) * __half2float(((half *) sh_vnT)[n_local * C + t]);
                            }
                            const float ref = S_before[m][n].x[l] + outer;
                            max_diff = fmaxf(max_diff, fabsf(ref - S_tiles[m][n].x[l]));
                        }
                    }
                }
                printf("[GGML_GDN_WMMA_CHECK] chunk0 S-update max_abs_diff=%g\n", (double) max_diff);
            }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < RPW; m++) {
#pragma unroll
        for (int n = 0; n < SNT; n++) {
#pragma unroll
            for (int l = 0; l < S_tiles[m][n].ne; l++) {
                const int r = (wid * RPW + m) * WT + S_tiles[m][n].get_i(l);
                const int c = col0 + n * WT + S_tiles[m][n].get_j(l);
                st_out[(int64_t) r * S_v + c] = S_tiles[m][n].x[l];
            }
        }
    }
}


// ---------------------------------------------------------------------------------------
// Chunked GDN prefill v2 (2026-09-18, gfx12 WMMA f16 -> f32).
//
// One workgroup per (v-head, sequence); NW = S/16 waves; wave w owns the state stripe
// S[:, 16w..16w+16) as S/16 accumulator tiles (16x16 f32, 8 VGPRs each) for the whole token
// loop. Chunks of C = 32 tokens, processed sequentially. gfx12 WMMA fragment layouts
// (verified with a standalone probe on the R9700):
//   A[m][k]: lane holds m = lane%16, k = (lane/16)*8 + 0..7   (8 consecutive k)
//   B[k][n]: lane holds n = lane%16, k = (lane/16)*8 + 0..7
//   D[m][n]: lane holds n = lane%16, m = (lane/16)*8 + 0..7
// so a D tile IS a B fragment for the next product (rows -> k): the state stripe and the
// chunk's delta d feed the following WMMAs straight from registers, never through LDS.
//
// Per chunk (recurrence and notation as in the doc comment above gated_delta_net_chunked_cuda;
// G_t = inclusive prefix of the raw log-gate, c_t = exp(G_t), everything below per head):
//   A[t][j] = beta_t exp(G_t - G_j) k_t.k_j (j<t),  P[t][j] = exp(G_t - G_j) q_t.k_j (j<=t)
//   T = (I + A)^-1                     (forward substitution, one wave, T columns in VGPRs)
//   u = T (beta (.) V)                 [C x S]   (wave stripe)
//   w = T W0,  W0[t] = beta_t c_t k_t  [C x S]   (all waves -> LDS, negated)
//   d = u - w S                        [C x S]   (wave stripe; S from registers)
//   o = scale ( (c (.) Q) S + P d )    [C x S]
//   S = exp(G_C) S + K'^T d,  K'[t] = exp(G_C - G_t) k_t
// All decay factors are exp() of DIFFERENCES of prefix sums (never ratios of exps): a
// 32-token chunk with gates near -20 underflows exp(G_t) to 0 in fp32, which is the correct
// limit (the pre-chunk state is forgotten), while exp(G_C - G_t) <= 1 stays exact.
// Ragged final chunk: tokens t >= n_valid get k = q = v = 0, gate 0, beta 0 -> they leave S
// and every valid output untouched; their outputs are not written.
// ---------------------------------------------------------------------------------------
#if defined(GGML_USE_HIP)
namespace gdn_wmma2 {
typedef _Float16 h8_t __attribute__((ext_vector_type(8)));
typedef float    f8_t __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ f8_t wmma16(const h8_t & a, const h8_t & b, const f8_t & c) {
#if defined(__gfx1201__) || defined(__gfx1200__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void) a; (void) b; return c;
#endif
}
static __device__ __forceinline__ h8_t to_h8(const f8_t & v) {
    h8_t r;
#pragma unroll
    for (int i = 0; i < 8; i++) { r[i] = (_Float16) v[i]; }
    return r;
}
// 8 consecutive halves at a 16-byte aligned LDS address
static __device__ __forceinline__ h8_t ld_h8(const _Float16 * p) {
    return *reinterpret_cast<const h8_t *>(p);
}
} // namespace gdn_wmma2

template <int S>
__launch_bounds__(32 * (S / 16))
static __global__ void gated_delta_net_prefill_wmma2_cuda(
        const float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
        const float * __restrict__ g, const float * __restrict__ beta,
        const float * __restrict__ curr_state,
        float * __restrict__ dst, float * __restrict__ state_out,
        int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1, int64_t sq2, int64_t sq3,
        int64_t sv1, int64_t sv2, int64_t sv3,
        int64_t sb1, int64_t sb2, int64_t sb3,
        const uint3 neqk1_magic, const uint3 rq3_magic,
        float scale, int64_t dst_seq_stride) {
    using namespace gdn_wmma2;
    constexpr int C   = 32;          // chunk (tokens)
    constexpr int NW  = S / 16;      // waves = state column stripes
    constexpr int KS  = S / 16;      // k-steps over the head dim
    constexpr int CT  = C / 16;      // token tiles per chunk (2)
    constexpr int LDS_S = S + 8;     // padded row length (halves) for [.][S] arrays
    constexpr int LDS_C = C + 8;     // padded row length for [.][C] arrays
    static_assert(S % 16 == 0 && S >= 16 && S <= 128, "S");

    __shared__ __align__(16) _Float16 sK [C * LDS_S];   // K[t][i]
    __shared__ __align__(16) _Float16 sQ [C * LDS_S];   // Q[t][i]
    __shared__ __align__(16) _Float16 sKt[S * LDS_C];   // K[t][i] transposed: [i][t]
    __shared__ __align__(16) _Float16 sVt[S * LDS_C];   // V[t][col] transposed: [col][t]
    __shared__ __align__(16) _Float16 sW [C * LDS_S];   // -w[t][i]
    __shared__ __align__(16) _Float16 sT [C * LDS_C];   // T[t][j] (fp16)
    __shared__ __align__(16) _Float16 sP [C * LDS_C];   // P[t][j] (fp16)
    __shared__ float sA[C * C];                          // A[t][j] (fp32)
    __shared__ float sG[C], sBeta[C], sC[C], sBC[C], sDC[C];
    __shared__ float sCC;                                // exp(G_C)

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int h    = blockIdx.x;
    const int seq  = blockIdx.y;
    const uint32_t iq1 = fastmodulo((uint32_t) h, neqk1_magic);
    const uint32_t iq3 = fastdiv((uint32_t) seq, rq3_magic);

    const float * qh = q + iq3 * sq3 + iq1 * sq1;   // + t*sq2
    const float * kh = k + iq3 * sq3 + iq1 * sq1;
    const float * vh = v + seq * sv3 + h * sv1;      // + t*sv2
    const int64_t gb0 = seq * sb3 + h * sb1;         // + t*sb2
    float * oh = dst + ((int64_t) seq * dst_seq_stride * H + h) * S;   // + t*S*H + col
    const float * s_in  = curr_state + ((int64_t) seq * H + h) * (int64_t) S * S;
    float *       s_out = state_out  + ((int64_t) seq * H + h) * (int64_t) S * S;

    const int l16 = lane & 15;
    const int lhi = lane >> 4;          // 0/1: which 8-element half of the k range

    // ---- state stripe: acc_S[r] = S[i = r*16 + lhi*8 + e][col = 16*wave + l16] ----
    f8_t acc_S[KS];
    {
        const int col = 16 * wave + l16;
#pragma unroll
        for (int r = 0; r < KS; r++) {
            const float4 * p = reinterpret_cast<const float4 *>(s_in + (int64_t) col * S + r * 16 + lhi * 8);
            const float4 a = p[0], b = p[1];
            acc_S[r][0] = a.x; acc_S[r][1] = a.y; acc_S[r][2] = a.z; acc_S[r][3] = a.w;
            acc_S[r][4] = b.x; acc_S[r][5] = b.y; acc_S[r][6] = b.z; acc_S[r][7] = b.w;
        }
    }

    for (int64_t t0 = 0; t0 < n_tokens; t0 += C) {
        const int n_valid = (int) min((int64_t) C, n_tokens - t0);

        // ---- 0. gates / beta / prefix sums (wave 0) ----
        if (wave == 0) {
            const int t = lane;                          // C == 32 == wave size
            float gl = 0.0f, bt = 0.0f;
            if (t < n_valid) {
                const int64_t gb = gb0 + (t0 + t) * sb2;
                gl = g[gb];
                bt = beta[gb];
            }
            float G = gl;                                // inclusive scan over 32 lanes
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float o = __shfl_up_sync(0xffffffff, G, off, 32);
                if (lane >= off) { G += o; }
            }
            const float GC = __shfl_sync(0xffffffff, G, 31, 32);
            sG[t]    = G;
            sBeta[t] = bt;
            sC[t]    = expf(G);
            sBC[t]   = bt * expf(G);
            sDC[t]   = expf(GC - G);
            if (lane == 0) { sCC = expf(GC); }
        }
        // ---- 1. stage K, Q (row-major), Kt, Vt (transposed) as fp16 ----
        // K/Q: C*S elements, 8 per thread-iteration as float4 x2
        for (int idx = tid; idx < C * S / 8; idx += 32 * NW) {
            const int t = idx / (S / 8);
            const int i = (idx % (S / 8)) * 8;
            h8_t hk, hq;
            if (t < n_valid) {
                const float * kp = kh + (t0 + t) * sq2 + i;
                const float * qp = qh + (t0 + t) * sq2 + i;
#pragma unroll
                for (int e = 0; e < 8; e++) { hk[e] = (_Float16) kp[e]; hq[e] = (_Float16) qp[e]; }
            } else {
#pragma unroll
                for (int e = 0; e < 8; e++) { hk[e] = (_Float16) 0.0f; hq[e] = (_Float16) 0.0f; }
            }
            *reinterpret_cast<h8_t *>(sK + t * LDS_S + i) = hk;
            *reinterpret_cast<h8_t *>(sQ + t * LDS_S + i) = hq;
            // transposed copy of K: sKt[i+e][t]
#pragma unroll
            for (int e = 0; e < 8; e++) { sKt[(i + e) * LDS_C + t] = hk[e]; }
        }
        // V transposed: sVt[col][t]
        for (int idx = tid; idx < C * S / 8; idx += 32 * NW) {
            const int t   = idx / (S / 8);
            const int col = (idx % (S / 8)) * 8;
            if (t < n_valid) {
                const float * vp = vh + (t0 + t) * sv2 + col;
#pragma unroll
                for (int e = 0; e < 8; e++) { sVt[(col + e) * LDS_C + t] = (_Float16) vp[e]; }
            } else {
#pragma unroll
                for (int e = 0; e < 8; e++) { sVt[(col + e) * LDS_C + t] = (_Float16) 0.0f; }
            }
        }
        __syncthreads();

        // ---- 2. A = K K^T (tiles 0..3) and P = Q K^T (tiles 4..7), 16x16 tiles over K=S ----
        for (int tile = wave; tile < 2 * CT * CT; tile += NW) {
            const bool isP = tile >= CT * CT;
            const int  tt  = tile & (CT * CT - 1);
            const int  tm  = tt / CT, tn = tt % CT;      // rows t (tm), cols j (tn)
            f8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};
            const _Float16 * arow = (isP ? sQ : sK) + (tm * 16 + l16) * LDS_S + lhi * 8;
            const _Float16 * brow = sK + (tn * 16 + l16) * LDS_S + lhi * 8;
#pragma unroll
            for (int ks = 0; ks < KS; ks++) {
                acc = wmma16(ld_h8(arow + ks * 16), ld_h8(brow + ks * 16), acc);
            }
            // epilogue: D[t = tm*16 + lhi*8 + e][j = tn*16 + l16]
            const int j = tn * 16 + l16;
#pragma unroll
            for (int e = 0; e < 8; e++) {
                const int t = tm * 16 + lhi * 8 + e;
                float val = 0.0f;
                if (isP ? (j <= t) : (j < t)) {
                    val = acc[e] * expf(sG[t] - sG[j]);
                    if (!isP) { val *= sBeta[t]; }
                }
                if (isP) { sP[t * LDS_C + j] = (_Float16) val; }
                else     { sA[t * C + j]     = val; }
            }
        }
        __syncthreads();

        // ---- 3. T = (I + A)^-1 by forward substitution; lane c owns column c of T ----
        if (wave == 0) {
            float Tc[C];
#pragma unroll
            for (int t = 0; t < C; t++) {
                float val = (t == lane) ? 1.0f : 0.0f;
#pragma unroll
                for (int j = 0; j < t; j++) {
                    val -= sA[t * C + j] * Tc[j];       // sA[t][j] broadcast, Tc[j] register
                }
                Tc[t] = val;
            }
#pragma unroll
            for (int t = 0; t < C; t++) { sT[t * LDS_C + lane] = (_Float16) Tc[t]; }
        }
        __syncthreads();

        // ---- 4. u = T (beta V) [stripe] and w = T W0 [stripe of i] -> -w to LDS ----
        f8_t acc_d[CT];   // becomes d after step 5
        {
            const int col = 16 * wave + l16;             // this lane's output column (u) / i (w)
            f8_t acc_w[CT];
#pragma unroll
            for (int tm = 0; tm < CT; tm++) {
#pragma unroll
                for (int e = 0; e < 8; e++) { acc_d[tm][e] = 0.0f; acc_w[tm][e] = 0.0f; }
            }
#pragma unroll
            for (int kk = 0; kk < CT; kk++) {
                // B fragments: k = token j = kk*16 + lhi*8 + e, n = col
                h8_t bv, bw;
                const _Float16 * vrow = sVt + col * LDS_C + kk * 16 + lhi * 8;
                const _Float16 * krow = sKt + col * LDS_C + kk * 16 + lhi * 8;
#pragma unroll
                for (int e = 0; e < 8; e++) {
                    const int j = kk * 16 + lhi * 8 + e;
                    bv[e] = (_Float16) ((float) vrow[e] * sBeta[j]);
                    bw[e] = (_Float16) ((float) krow[e] * sBC[j]);
                }
#pragma unroll
                for (int tm = 0; tm < CT; tm++) {
                    const h8_t a = ld_h8(sT + (tm * 16 + l16) * LDS_C + kk * 16 + lhi * 8);
                    acc_d[tm] = wmma16(a, bv, acc_d[tm]);
                    acc_w[tm] = wmma16(a, bw, acc_w[tm]);
                }
            }
            // -w -> sW[t][i], D layout: t = tm*16 + lhi*8 + e, i = col
#pragma unroll
            for (int tm = 0; tm < CT; tm++) {
#pragma unroll
                for (int e = 0; e < 8; e++) {
                    sW[(tm * 16 + lhi * 8 + e) * LDS_S + col] = (_Float16) (-acc_w[tm][e]);
                }
            }
        }
        __syncthreads();

        // ---- 5. d = u - w S : A = -w (LDS), B = S stripe (registers) ----
        {
            h8_t bS[KS];
#pragma unroll
            for (int r = 0; r < KS; r++) { bS[r] = to_h8(acc_S[r]); }
#pragma unroll
            for (int tm = 0; tm < CT; tm++) {
                const _Float16 * wrow = sW + (tm * 16 + l16) * LDS_S + lhi * 8;
#pragma unroll
                for (int r = 0; r < KS; r++) {
                    acc_d[tm] = wmma16(ld_h8(wrow + r * 16), bS[r], acc_d[tm]);
                }
            }

            // ---- 6. o = scale ( (c Q) S + P d ) ----
            f8_t acc_o[CT];
#pragma unroll
            for (int tm = 0; tm < CT; tm++) {
#pragma unroll
                for (int e = 0; e < 8; e++) { acc_o[tm][e] = 0.0f; }
                const int t_a = tm * 16 + l16;           // A-fragment row (token) of this lane
                const float ct = sC[t_a];
                const _Float16 * qrow = sQ + t_a * LDS_S + lhi * 8;
#pragma unroll
                for (int r = 0; r < KS; r++) {
                    h8_t a = ld_h8(qrow + r * 16);
#pragma unroll
                    for (int e = 0; e < 8; e++) { a[e] = (_Float16) ((float) a[e] * ct); }
                    acc_o[tm] = wmma16(a, bS[r], acc_o[tm]);
                }
                const _Float16 * prow = sP + t_a * LDS_C + lhi * 8;
#pragma unroll
                for (int kk = 0; kk < CT; kk++) {
                    acc_o[tm] = wmma16(ld_h8(prow + kk * 16), to_h8(acc_d[kk]), acc_o[tm]);
                }
            }
            // write o: D layout t = tm*16 + lhi*8 + e, col = 16*wave + l16
            const int col = 16 * wave + l16;
#pragma unroll
            for (int tm = 0; tm < CT; tm++) {
#pragma unroll
                for (int e = 0; e < 8; e++) {
                    const int t = tm * 16 + lhi * 8 + e;
                    if (t < n_valid) {
                        oh[(t0 + t) * (int64_t) S * H + col] = acc_o[tm][e] * scale;
                    }
                }
            }

            // ---- 7. S = exp(G_C) S + K'^T d ----
            const float cC = sCC;
            h8_t bd[CT];
#pragma unroll
            for (int kk = 0; kk < CT; kk++) { bd[kk] = to_h8(acc_d[kk]); }
#pragma unroll
            for (int r = 0; r < KS; r++) {
#pragma unroll
                for (int e = 0; e < 8; e++) { acc_S[r][e] *= cC; }
                const int i_a = r * 16 + l16;            // A row = state row i
                const _Float16 * ktrow = sKt + i_a * LDS_C + lhi * 8;
#pragma unroll
                for (int kk = 0; kk < CT; kk++) {
                    h8_t a = ld_h8(ktrow + kk * 16);
#pragma unroll
                    for (int e = 0; e < 8; e++) {
                        a[e] = (_Float16) ((float) a[e] * sDC[kk * 16 + lhi * 8 + e]);
                    }
                    acc_S[r] = wmma16(a, bd[kk], acc_S[r]);
                }
            }
        }
        __syncthreads();   // next chunk restages LDS
    }

    // ---- final state: same [col][i] layout as the input ----
    {
        const int col = 16 * wave + l16;
#pragma unroll
        for (int r = 0; r < KS; r++) {
            float4 * p = reinterpret_cast<float4 *>(s_out + (int64_t) col * S + r * 16 + lhi * 8);
            p[0] = make_float4(acc_S[r][0], acc_S[r][1], acc_S[r][2], acc_S[r][3]);
            p[1] = make_float4(acc_S[r][4], acc_S[r][5], acc_S[r][6], acc_S[r][7]);
        }
    }
}

static void launch_gated_delta_net_prefill_wmma2(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t dst_seq_stride, cudaStream_t stream) {
    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);
    const dim3 grid((unsigned) H, (unsigned) n_seqs, 1);
#define GDN_WMMA2_LAUNCH(SV) \
    gated_delta_net_prefill_wmma2_cuda<SV><<<grid, dim3(32 * (SV / 16)), 0, stream>>>( \
        q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens, n_seqs, \
        sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, dst_seq_stride)
    switch (S_v) {
        case  16: GDN_WMMA2_LAUNCH(16);  break;
        case  32: GDN_WMMA2_LAUNCH(32);  break;
        case  64: GDN_WMMA2_LAUNCH(64);  break;
        case 128: GDN_WMMA2_LAUNCH(128); break;
        default: GGML_ABORT("gdn wmma2: unsupported S_v");
    }
#undef GDN_WMMA2_LAUNCH
}
#else
// gdn_wmma2 uses gfx12 WMMA builtins and clang ext_vector_type: HIP-only. The caller gates it on
// GGML_CUDA_CC_IS_RDNA4 (wmma_ok), so this stub is unreachable on CUDA; it exists only to link.
static void launch_gated_delta_net_prefill_wmma2(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t dst_seq_stride, cudaStream_t stream) {
    GGML_UNUSED_VARS(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, S_v, H, n_tokens, n_seqs, sq1, sq2, sq3,
                     sv1, sv2, sv3, sb1, sb2, sb3, neqk1, rq3, scale, dst_seq_stride, stream);
    GGML_ABORT("gdn wmma2: HIP (gfx12) only");
}
#endif // defined(GGML_USE_HIP)

static void launch_gated_delta_net_prefill_wmma(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t dst_seq_stride, cudaStream_t stream) {
    // GGML_GDN_WMMA_CHECK=1: for block (0,0,0) and the first chunk only, recompute A, P,
    // v_new, o_inter and the S update via scalar loops from the SAME staged LDS operands and
    // printf the max abs diff per product -- run with `HIP_VISIBLE_DEVICES` narrowed and
    // small shapes (e.g. head_count=4,head_size=64,n_seq_tokens=64) to keep the log short.
    static const bool debug_check = []() {
        const char * s = std::getenv("GGML_GDN_WMMA_CHECK");
        return s != nullptr && std::atoi(s) != 0;
    }();

    constexpr int stripe_w = 32;
    GGML_ASSERT(S_v % stripe_w == 0);
    dim3 grid_dims(H, n_seqs, S_v / stripe_w);
    dim3 block_dims(32, 4, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

    // DebugCheck is a TEMPLATE parameter, not a runtime flag passed into an otherwise-identical
    // kernel body: the debug blocks compare against register-sized scratch (S_before) that
    // must not exist on the default fast path. An earlier version threaded this through as a
    // plain bool and it inflated VGPR usage (and spilling) even with GGML_GDN_WMMA_CHECK
    // unset, because the "dead" branch still had to be compiled and register-allocated.
#define GGML_CUDA_GDN_LAUNCH_WMMA(SV, DBG)                                                   \
    ggml_cuda_kernel_launch(gated_delta_net_prefill_wmma_cuda<(SV), GGML_CUDA_GDN_PREFILL_CHUNK, (DBG)>, \
        launch_params, q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,                      \
        n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,                                      \
        sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, dst_seq_stride)

    if (debug_check) {
        switch (S_v) {
            case  64: GGML_CUDA_GDN_LAUNCH_WMMA( 64, true); break;
            case 128: GGML_CUDA_GDN_LAUNCH_WMMA(128, true); break;
            default:
                GGML_ABORT("fatal error"); // S_v in {16,32}: caller must use the scalar kernel
                break;
        }
    } else {
        switch (S_v) {
            case  64: GGML_CUDA_GDN_LAUNCH_WMMA( 64, false); break;
            case 128: GGML_CUDA_GDN_LAUNCH_WMMA(128, false); break;
            default:
                GGML_ABORT("fatal error"); // S_v in {16,32}: caller must use the scalar kernel
                break;
        }
    }

#undef GGML_CUDA_GDN_LAUNCH_WMMA
}


// GGML_GDN_PREFILL_WMMA=0 disables the WMMA chunked-prefill kernel (gated_delta_net_prefill_wmma2_cuda).
// Default ON (2026-09-18): 53/53 GATED_DELTA_NET cases and 0.84 ms at (16 q-heads, S_v=128,
// 2048 tokens, v_repeat 3) vs 4.20 ms for the autoregressive kernel on the R9700.
static bool ggml_cuda_gdn_prefill_wmma_enabled() {
    static const bool enabled = []() {
        const char * s = std::getenv("GGML_GDN_PREFILL_WMMA");
        return s == nullptr || std::atoi(s) != 0;
    }();
    return enabled;
}

// GGML_GDN_PREFILL_CHUNKED=1 opts into the SCALAR chunked-prefill kernel
// (gated_delta_net_prefill_cuda) as a fallback for long sequences when WMMA is unavailable
// or disabled. Default OFF: measured on an R9700 (test-backend-ops perf,
// head_count=16,head_size=128,n_seq_tokens=2048,v_repeat=3) at 671,607 us/call vs 4,197
// us/call for the plain autoregressive kernel it was meant to replace -- 160x SLOWER, not a
// safe default. It exists for A/B comparison and as a WMMA-unavailable fallback that a user
// explicitly opts into; it is not used unless asked for. The WMMA kernel
// (gated_delta_net_prefill_wmma_cuda, GGML_GDN_PREFILL_WMMA, default ON) is what actually
// ships enabled by default -- see use_prefill_chunked in ggml_cuda_op_gated_delta_net_impl.
static bool ggml_cuda_gdn_prefill_scalar_chunked_enabled() {
    static const bool enabled = []() {
        const char * s = std::getenv("GGML_GDN_PREFILL_CHUNKED");
        return s != nullptr && std::atoi(s) != 0;
    }();
    return enabled;
}

// GGML_GDN_CHUNKED=0 forces the autoregressive kernel for every block length (A/B switch).
static bool ggml_cuda_gdn_chunked_enabled() {
    static const bool enabled = []() {
        const char * s = std::getenv("GGML_GDN_CHUNKED");
        return s == nullptr || std::atoi(s) != 0;
    }();
    return enabled;
}

template <bool KDA, bool keep_rs_t, typename TSi = float, typename TSo = float>
static void launch_gated_delta_net(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const TSi * s_d,
        float * dst_d, TSo * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, cudaStream_t stream,
        int64_t tok_offset = 0, int64_t dst_seq_stride = -1, const gdn_replay_args ra = gdn_replay_args{}) {
    if (dst_seq_stride < 0) {
        dst_seq_stride = n_tokens;
    }
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    // four columns per warp (see the kernel); shrink the CTA when the wider CTA would leave
    // SMs without a CTA, so small head counts keep the device filled
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int cols_per_warp = gdn_cols_per_warp;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    dim3      grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<16, KDA, keep_rs_t, gdn_cols_per_warp, TSi, TSo>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K,
                tok_offset, dst_seq_stride, ra);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<32, KDA, keep_rs_t, gdn_cols_per_warp, TSi, TSo>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K,
                tok_offset, dst_seq_stride, ra);
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<64, KDA, keep_rs_t, gdn_cols_per_warp, TSi, TSo>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K,
                tok_offset, dst_seq_stride, ra);
            break;
        }
        case 128: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<128, KDA, keep_rs_t, gdn_cols_per_warp, TSi, TSo>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K,
                tok_offset, dst_seq_stride, ra);
            break;
        }
        default:
            GGML_ABORT("fatal error");
    }
}

static ggml_cuda_gdn_mma_args ggml_cuda_gdn_mma_args_from_tensor(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    return {
        (const float *) q->data,
        (const float *) k->data,
        (const float *) v->data,
        (const float *) g->data,
        (const float *) beta->data,
        (const float *) state->data,
        (float *) dst->data,
        nullptr,
        H,
        q->ne[1],
        v->ne[2],
        v->ne[3],
        v->ne[3] / q->ne[3],
        (int64_t) (q->nb[1] / sizeof(float)),
        (int64_t) (q->nb[2] / sizeof(float)),
        (int64_t) (q->nb[3] / sizeof(float)),
        (int64_t) (v->nb[1] / sizeof(float)),
        (int64_t) (v->nb[2] / sizeof(float)),
        (int64_t) (v->nb[3] / sizeof(float)),
        (int64_t) (beta->nb[1] / sizeof(float)),
        (int64_t) (beta->nb[2] / sizeof(float)),
        (int64_t) (beta->nb[3] / sizeof(float)),
        1.0f / sqrtf((float) S_v),
        g->ne[0] == 1 && ggml_get_op_params_i32(dst, 0) < v->ne[2] && S_v == 128 && q->ne[0] == 128,
    };
}

// LLAMA_GDN_REPLAY (llama_memory_recurrent::gdn_replay): before the op runs, re-apply each seq's first
// n_replay[seq] logged tokens of its previous ubatch to its input state, in place. The input state of a
// rolled-back seq is the base (state before those tokens); n_replay = 0 leaves a seq untouched. Log row
// (seq, t) = [k (S * Hk) | v (S * H) | g (H) | beta (H)], k/v/g/beta exactly as the op received them, and
// the update is the scalar-gate (GDA) step of gated_delta_net_cuda: S = exp(g) S + k ((v - exp(g) S^T k) beta).
// One block per (head, seq); thread `col` holds column col of the transposed state M[col][i] = S[i][col].
template <int S>
static __global__ void gdn_replay_kernel(float * __restrict__ state, const float * __restrict__ log,
                                         const int32_t * __restrict__ n_replay, const int H, const int Hk,
                                         const int64_t row, const int K_log) {
    const int h   = blockIdx.x;
    const int seq = blockIdx.y;
    const int col = threadIdx.x;
    const int nr  = n_replay[seq];
    if (nr <= 0) {
        return; // block-uniform
    }

    float * st = state + ((int64_t) seq * H + h) * S * S + (int64_t) col * S;
    float   m[S];
#pragma unroll
    for (int i = 0; i < S; ++i) {
        m[i] = st[i];
    }

    __shared__ float ks[S];
    const int hk = h % Hk;
    for (int t = 0; t < nr; ++t) {
        const float * r = log + ((int64_t) seq * K_log + t) * row;
        __syncthreads();
        ks[col] = r[(int64_t) hk * S + col];
        __syncthreads();

        const float v  = r[(int64_t) Hk * S + (int64_t) h * S + col];
        const float gs = expf(r[(int64_t) Hk * S + (int64_t) H * S + h]);
        const float bt = r[(int64_t) Hk * S + (int64_t) H * S + H + h];

        float kv = 0.0f;
#pragma unroll
        for (int i = 0; i < S; ++i) {
            kv += m[i] * ks[i];
        }
        const float delta = (v - gs * kv) * bt;
#pragma unroll
        for (int i = 0; i < S; ++i) {
            m[i] = gs * m[i] + ks[i] * delta;
        }
    }

#pragma unroll
    for (int i = 0; i < S; ++i) {
        st[i] = m[i];
    }
}

// Same replay, laid out like gated_delta_net_cuda: a column is spread over lanes_per_col lanes, each
// holding rows_per_lane coalesced rows, and the grid covers (head, seq, column group). The v1 kernel
// above keeps a whole column per thread (128 registers, strided loads) in only H * n_seqs blocks.
// The kv reduction runs in the AR kernel's order, so a replayed state is bit-identical to running
// those tokens through gated_delta_net_cuda.
template <int S, int cols_per_warp>
static __global__ void gdn_replay_v2_kernel(float * __restrict__ state, const float * __restrict__ log,
                                            const int32_t * __restrict__ n_replay, const int H, const int Hk,
                                            const int64_t row, const int K_log) {
    constexpr int warp_size     = ggml_cuda_get_physical_warp_size() < S ? ggml_cuda_get_physical_warp_size() : S;
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S / lanes_per_col;

    const int h   = blockIdx.x;
    const int seq = blockIdx.y;
    const int nr  = n_replay[seq];
    if (nr <= 0) {
        return; // block-uniform
    }

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;
    const int lane_in_col = lane - col_in_warp * lanes_per_col;
    const int col         = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;
    const int hk          = h % Hk;

    float * st = state + ((int64_t) seq * H + h) * S * S + (int64_t) col * S;
    float   s_shard[rows_per_lane];
#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        s_shard[r] = st[r * lanes_per_col + lane_in_col];
    }

    for (int t = 0; t < nr; ++t) {
        const float * rw = log + ((int64_t) seq * K_log + t) * row;
        const float * kt = rw + (int64_t) hk * S;
        const float   v  = rw[(int64_t) Hk * S + (int64_t) h * S + col];
        const float   gs = expf(rw[(int64_t) Hk * S + (int64_t) H * S + h]);
        const float   bt = rw[(int64_t) Hk * S + (int64_t) H * S + H + h];

        float k_reg[rows_per_lane];
        float kv_partial = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            k_reg[r] = kt[r * lanes_per_col + lane_in_col];
            kv_partial += s_shard[r] * k_reg[r];
        }
        const float kv    = warp_reduce_sum<lanes_per_col>(kv_partial);
        const float delta = (v - gs * kv) * bt;
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            s_shard[r] = gs * s_shard[r] + k_reg[r] * delta;
        }
    }

#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        st[r * lanes_per_col + lane_in_col] = s_shard[r];
    }
}

// GGML_GDN_REPLAY_V1=1 restores the one-column-per-thread replay kernel (A/B).
static bool ggml_cuda_gdn_replay_v1() {
    static const bool v1 = [] {
        const char * s = std::getenv("GGML_GDN_REPLAY_V1");
        return s != nullptr && std::atoi(s) != 0;
    }();
    return v1;
}

static void ggml_cuda_gdn_replay(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    const ggml_tensor * state = dst->src[5];
    const ggml_tensor * log   = dst->src[6];
    const ggml_tensor * nrep  = dst->src[7];
    const int64_t S      = state->ne[0];
    const int64_t H      = state->ne[2];
    const int64_t n_seqs = state->ne[3];
    const int64_t row    = log->ne[0];
    const int64_t Hk     = (row - S * H - 2 * H) / S;
    GGML_ASSERT(S == 128 && dst->src[1]->ne[0] == S && dst->src[3]->ne[0] == 1 && "gdn replay: S=128, scalar gate");
    GGML_ASSERT(Hk > 0 && H % Hk == 0 && row == Hk * S + S * H + 2 * H);
    GGML_ASSERT(log->type == GGML_TYPE_F32 && nrep->type == GGML_TYPE_I32 && nrep->ne[0] == n_seqs);
    GGML_ASSERT(ggml_is_contiguous(state) && log->nb[0] == sizeof(float) && log->nb[1] == (size_t) row * sizeof(float));
    GGML_ASSERT(log->ne[1] % n_seqs == 0);
    const int K_log = (int) (log->ne[1] / n_seqs);

    if (ggml_cuda_gdn_replay_v1()) {
        gdn_replay_kernel<128><<<dim3((unsigned) H, (unsigned) n_seqs), 128, 0, ctx.stream()>>>(
            (float *) state->data, (const float *) log->data, (const int32_t *) nrep->data, (int) H, (int) Hk, row, K_log);
    } else {
        const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
        constexpr int num_warps = 4;
        const dim3 grid((unsigned) H, (unsigned) n_seqs, (unsigned) (S / (gdn_cols_per_warp * num_warps)));
        const dim3 block((unsigned) (warp_size <= S ? warp_size : S), num_warps, 1);
        gdn_replay_v2_kernel<128, gdn_cols_per_warp><<<grid, block, 0, ctx.stream()>>>(
            (float *) state->data, (const float *) log->data, (const int32_t *) nrep->data, (int) H, (int) Hk, row, K_log);
    }
    CUDA_CHECK(cudaGetLastError());
}

// the LLAMA_GDN_REPLAY op runs the autoregressive kernel with the replay folded in (see the impl below);
// mirrors the impl's path choice (chunked / prefill-chunked / r4d decode take other kernels)
bool ggml_cuda_gdn_replay_foldable(const ggml_tensor * dst) {
    static const bool fold_env = [] { const char * e = std::getenv("GGML_GDN_REPLAY_FOLD"); return e == nullptr || std::atoi(e) != 0; }();
    if (dst->src[6] == nullptr || !fold_env || ggml_cuda_gdn_replay_v1()) {
        return false;
    }
    const int64_t S_v      = dst->src[2]->ne[0];
    const int64_t n_tokens = dst->src[2]->ne[2];
    const bool    kda      = dst->src[3]->ne[0] == S_v;
    const int     K        = ggml_get_op_params_i32(dst, 0);
    if (kda || K > 1 || S_v != 128 || n_tokens > GGML_CUDA_GDN_CHUNK_MAX) {
        return false;
    }
    if (n_tokens >= 2 && ggml_cuda_gdn_chunked_enabled()) {
        return false;
    }
    if (n_tokens <= 8 && ggml_cuda_gdn_r4d_decode_mode() != 0) {
        return false;
    }
    return dst->src[1]->type == GGML_TYPE_F32 && (dst->src[5]->type == GGML_TYPE_F32 || dst->src[5]->type == GGML_TYPE_F16);
}

// 16-bit -> f32 recurrent state for the paths that run on f32 state (LLAMA_SSM_STATE_TYPE=f16)
static __global__ void gdn_state_f16_to_f32(const half * __restrict__ in, float * __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = ggml_cuda_cast<float>(in[i]);
    }
}

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    GGML_ASSERT(neq3 > 0 && nev3 >= neq3 && nev3 % neq3 == 0);
    GGML_ASSERT(nek3 == neq3);
    const int64_t rq3 = nev3 / neq3;

    const float * q_d = (const float *) src_q->data;
    const float * k_d = (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = nbq1 / sizeof(float);
    const int64_t sq2 = nbq2 / sizeof(float);
    const int64_t sq3 = nbq3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = nbb1 / sizeof(float);
    const int64_t sb2 = nbb2 / sizeof(float);
    const int64_t sb3 = nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    // LLAMA_GDN_REPLAY: fold the replay (and the fused base write) into the autoregressive kernel when
    // that is the path below; otherwise run the standalone replay first (and the base copy, if fused).
    const bool fold_replay = ggml_cuda_gdn_replay_foldable(dst) &&
                             cache != nullptr && cache->base != nullptr; // the base cpy reads the replayed s otherwise
    GGML_ASSERT((fold_replay || cache == nullptr || cache->log_k == nullptr) && "gdn: log puts fused without the replay fold");
    gdn_replay_args ra;
    if (fold_replay) {
        const ggml_tensor * log  = dst->src[6];
        const ggml_tensor * nrep = dst->src[7];
        const int64_t row = log->ne[0];
        const int64_t Hk  = (row - S_v * H - 2 * H) / S_v;
        GGML_ASSERT(Hk > 0 && H % Hk == 0 && row == Hk * S_v + S_v * H + 2 * H);
        GGML_ASSERT(log->type == GGML_TYPE_F32 && nrep->type == GGML_TYPE_I32 && nrep->ne[0] == n_seqs);
        GGML_ASSERT(log->nb[0] == sizeof(float) && log->nb[1] == (size_t) row * sizeof(float) && log->ne[1] % n_seqs == 0);
        ra.log   = (const float *) log->data;
        ra.nrep  = (const int32_t *) nrep->data;
        ra.base  = cache != nullptr ? cache->base : nullptr;
        ra.Hk    = (int) Hk;
        ra.row   = row;
        ra.K_log = (int) (log->ne[1] / n_seqs);
        if (cache->log_k != nullptr) {
            ra.log_k   = cache->log_k;
            ra.log_v   = cache->log_v;
            ra.log_g   = cache->log_g;
            ra.log_b   = cache->log_b;
            ra.log_nb2 = cache->log_nb2;
            ra.log_nb3 = cache->log_nb3;
            ra.log_L   = cache->log_L;
        }
        if (dst->src[8] != nullptr) {
            const ggml_tensor * rows  = dst->src[8];
            const ggml_tensor * cache_all = dst->src[9];
            GGML_ASSERT(rows->type == GGML_TYPE_I32 && rows->ne[0] == n_seqs && cache_all != nullptr &&
                        (cache_all->type == GGML_TYPE_F32 || cache_all->type == GGML_TYPE_F16) &&
                        cache_all->nb[1] == (size_t) (S_v * S_v * H) * ggml_type_size(cache_all->type));
            ra.s_cache     = cache_all->data;
            ra.s_rows      = (const int32_t *) rows->data;
            ra.s_row_elems = S_v * S_v * H;
        }
    }

    // 16-bit recurrent state (LLAMA_SSM_STATE_TYPE=f16, fp32 math, converted at load/store): the folded
    // replay reads and writes it directly (the in-place cache rows and/or the fused cache write, see
    // ggml_cuda_try_gdn_cache_fusion). Otherwise the single-token decode step reads it directly, and every
    // other path converts the input state to f32 and leaves the output to ggml's CPY into the cache.
    const bool s_f16  = src_state->type == GGML_TYPE_F16;
    const bool c_f16  = cache != nullptr && cache->type == GGML_TYPE_F16;
    GGML_ASSERT((!c_f16 || fold_replay) && "16-bit cache writes come from the folded replay only");
    const bool in_f16 = (ra.s_rows != nullptr ? dst->src[9]->type : src_state->type) == GGML_TYPE_F16;
    if (fold_replay && (in_f16 || c_f16)) {
        GGML_ASSERT(!kda && !keep_rs && "16-bit recurrent state: the folded replay runs the single-stream AR kernel only");
        const void * sin = ra.s_rows != nullptr ? dst->src[9]->data : src_state->data;
        auto go = [&](auto tsi, auto tso) {
            using TSi = decltype(tsi);
            using TSo = decltype(tso);
            launch_gated_delta_net<false, false, TSi, TSo>(q_d, k_d, v_d, g_d, b_d, (const TSi *) sin, dst_d, (TSo *) cache->data,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, cache->slot_stride, K, stream, 0, -1, ra);
        };
        if (in_f16) {
            if (c_f16) { go(half{}, half{}); } else { go(half{}, float{}); }
        } else {
            go(float{}, half{});
        }
        return;
    }
    ggml_cuda_pool_alloc<float> s_conv(ctx.pool());
    if (s_f16) {
        GGML_ASSERT(dst->src[6] == nullptr && "16-bit recurrent state: the standalone replay reads f32 state");
        if (n_tokens == 1 && !kda && !keep_rs && cache == nullptr) {
            launch_gated_delta_net<false, false, half, float>(q_d, k_d, v_d, g_d, b_d, (const half *) src_state->data, dst_d,
                (float *) state_d, S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream);
            return;
        }
        s_conv.alloc(S_v * S_v * H * n_seqs);
        const int64_t n_conv = S_v * S_v * H * n_seqs;
        gdn_state_f16_to_f32<<<(unsigned) ((n_conv + 255) / 256), 256, 0, stream>>>((const half *) src_state->data, s_conv.get(), n_conv);
        s_d = s_conv.get();
    }

    // Chunked (UT-transform) path: short multi-token blocks with a scalar gate. This is the
    // MTP verify-block regime, where the autoregressive kernel costs ~n serialized cross-lane
    // reductions per layer. KDA, n_tokens == 1 and long blocks keep the autoregressive kernel.
    const bool use_chunked = !kda &&
                             n_tokens >= 2 && n_tokens <= GGML_CUDA_GDN_CHUNK_MAX &&
                             ggml_cuda_gdn_chunked_enabled();

    // Long-prefill chunked path: n_tokens beyond the MTP-verify regime, scalar gate only.
    // K <= 1 excluded is handled below via `tail`; a sequence that's entirely inside the
    // K-tail window (n_tokens <= K) falls through to the plain autoregressive path instead.
    //
    // Default-enabled implementation is the WMMA kernel (RDNA4 matrix cores, S_v in
    // {64,128}); the scalar chunked kernel is opt-in only (GGML_GDN_PREFILL_CHUNKED=1) --
    // measured 160x SLOWER than the plain autoregressive kernel it was meant to replace
    // (671,607 us vs 4,197 us/call, R9700, head_count=16,head_size=128,n_seq_tokens=2048,
    // v_repeat=3; see ggml_cuda_gdn_prefill_scalar_chunked_enabled's comment), so it must
    // never be reached unless a user explicitly opts in for A/B testing or as a
    // WMMA-unavailable fallback.
    const int  cc      = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const bool wmma_ok = amd_wmma_available(cc) && GGML_CUDA_CC_IS_RDNA4(cc) &&
                          (S_v == 64 || S_v == 128) && ggml_cuda_gdn_prefill_wmma_enabled();
    const bool use_prefill_chunked = !kda &&
                             n_tokens > GGML_CUDA_GDN_CHUNK_MAX &&
                             (n_tokens - (keep_rs ? (int64_t) K : 0)) > 0 &&
                             (wmma_ok || ggml_cuda_gdn_prefill_scalar_chunked_enabled());

    // R4D decode / speculative-verify route (mt_gdn_r4d.cu; MAD_USE_R4D_GDN_DECODE=1, or
    // MAD_USE_R4D_GDN_DECODE_VERIFY=1 to run it beside this kernel and compare). Covers T=1 too,
    // which the chunked branch below does not. Declines (false) on any ineligibility, and then the
    // chain below runs unchanged.
    const int  r4d_dec_mode = (!kda && n_tokens <= 8) ? ggml_cuda_gdn_r4d_decode_mode() : 0;
    if (!fold_replay && dst->src[6] != nullptr) {
        GGML_ASSERT(dst->src[8] == nullptr && "LLAMA_GDN_INPLACE needs the folded replay (GDN cache fusion, AR kernel)");
        ggml_cuda_gdn_replay(ctx, dst);
        if (cache != nullptr && cache->base != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(cache->base, s_d, ggml_nbytes(src_state), cudaMemcpyDeviceToDevice, stream));
        }
    }

    const bool r4d_dec_done = r4d_dec_mode == 1 &&
                              ggml_cuda_gdn_r4d_decode(dst, dst_d, state_d, state_slot_stride, K, stream);
    if (r4d_dec_done) {
        // handled
    } else if (use_chunked && ggml_cuda_gdn_verify_fast_enabled() &&
               (keep_rs ? launch_gated_delta_net_verify_fast<true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                              S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                              sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream)
                        : launch_gated_delta_net_verify_fast<false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                              S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                              sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream))) {
        // handled by the GGML_CUDA_GDN_VERIFY_FAST kernel
    } else if (use_chunked) {
        if (keep_rs) {
            launch_gated_delta_net_chunked<true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream);
        } else {
            launch_gated_delta_net_chunked<false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream);
        }
    } else if (use_prefill_chunked) {
        // Split the block: tokens [0, T0) are handled by the chunked prefill kernel; when
        // K > 1 a tail of exactly the LAST K tokens is re-run by the existing autoregressive
        // kernel, which alone knows how to emit K-snapshot slots. tail must be >= K (not
        // K-1): the autoregressive kernel's `target_slot = tail_n_tokens - 1 - t` needs t to
        // range over tail-1..0 to touch every slot 0..K-1, which requires tail == K exactly
        // (a smaller tail only reaches slots 0..tail-1 and leaves older slots un-derivable
        // from curr_state + the tail's own tokens). K <= 1 needs no tail at all: slot 0 IS
        // the plain final state, which the prefill kernel already writes in that same layout.
        const int64_t tail = keep_rs ? (int64_t) K : 0;
        const int64_t T0   = n_tokens - tail;

        ggml_cuda_pool_alloc<float> inter_state(ctx.pool());
        float * prefill_state_out = state_d; // K<=1: write straight to the real output slot
        if (tail > 0) {
            // K>1: use scratch rather than aliasing state_d. The tail launch below needs to
            // read the T0-token state as curr_state while writing snapshot slots into state_d
            // itself; slot 0 of state_d isn't the T0-token state (it's the caller's output
            // buffer, uninitialized at this point), so there is no correct in-place aliasing
            // here -- a scratch buffer avoids having to prove otherwise.
            inter_state.alloc(S_v * S_v * H * n_seqs);
            prefill_state_out = inter_state.get();
        }

        // MAD-406 follow-up (chain 251): if conv_prep already primed buffers covering this WHOLE
        // call (n_tokens = T0 + tail rows) for this exact GATED_DELTA_NET node, run the r4d
        // chunk_scan portion over the FULL [0, T0) in ONE call (P = T0 itself, no 64-token-
        // alignment floor, no remainder loop) and the K-token tail via the recurrent kernel
        // straight from the same primed buffers (ggml_cuda_gdn_r4d_tail, below) -- because
        // conv_prep's identity-skip (ggml_cuda_try_gdn_conv_prep_fusion) left q_d/k_d/v_d/g_d/b_d
        // themselves UNWRITTEN for every row of this call when it ran, so ANY code path that
        // would otherwise read those tensors directly (the old floor(T0/64)*64-prefix-plus-
        // remainder composition below, or the plain launch_gated_delta_net<false,true> tail) is
        // unsafe once conv_prep has fired. r4d_gdn_conv_prep_query_primed only ever returns true
        // for n_seqs==1 (see that function's callers in mt_gdn_r4d.cu for why: the primed buffers
        // are laid out [T_total=T*n_seqs] with sequences concatenated, and a straight row window
        // is only correct for exactly one sequence).
        //
        // When NOT primed, this is byte-for-byte the pre-chain-251 composition: try libr4d over
        // the largest 64-token-aligned PREFIX [0, P) of [0, T0), falling back to the existing
        // wmma/scalar chunked-prefill kernel for the whole [0, T0) on decline. Either way,
        // ggml_cuda_gdn_r4d_prefix does all further eligibility checking (geometry, GQA shape,
        // stride canonicality) and is a clean no-op on decline -- nothing below has touched
        // dst_d/prefill_state_out yet in that case.
        const bool primed = r4d_gdn_enabled() && n_seqs == 1 &&
                             r4d_gdn_conv_prep_query_primed(ctx.device, stream, dst, n_tokens, n_seqs, H, neqk1);
        // MAD_USE_R4D_GDN_VERIFY=1 (2026-09-20 follow-up, chain 270): production gave a wrong
        // first token with conv_prep+prefix on despite the synthetic primed-tail test passing --
        // meaning the divergence is in something the synthetic test doesn't reproduce (real
        // strides/contents, not the tail math itself). Verify mode never lets the r4d/primed path
        // touch the REAL dst_d/state_d -- `use_primed_path` (not `primed`) gates every decision
        // below that would otherwise write there, so P stays 0 and the untouched wmma/scalar +
        // autoregressive-tail path runs exactly as it would with conv_prep off, into the real
        // buffers, unconditionally. `primed` itself stays as computed (conv_prep still primes in
        // verify mode -- see ggml_cuda_try_gdn_conv_prep_fusion's own verify branch) so the
        // separate verify block below (r4d_gdn_verify_compare) can still run the r4d path into
        // scratch and diff it against the real ground truth this block just computed.
        const bool verify_mode     = r4d_gdn_verify_enabled();
        const bool use_primed_path = primed && !verify_mode;
        // chain 313 tg regression follow-up: the NON-primed composition below (P = a 64-aligned
        // PREFIX of T0, remainder [P,T0) up to 63 tokens re-run via launch_gated_delta_net_chunked
        // pieces) was validated at chain 218/222's shape -- a LARGE prefill (T0 in the thousands)
        // where P dominates and the remainder is a small tail correction. It was never validated
        // for T0 itself being small (the decode-ish / short-verify-batch regime this call can also
        // reach whenever n_tokens > GGML_CUDA_GDN_CHUNK_MAX but the call is otherwise short): there
        // P=64 (the only aligned prefix available) is a SMALL fraction of T0, the remainder is a
        // LARGE fraction of it, and rocprofv3 (chain 313) measured launch_gated_delta_net_chunked's
        // per-piece cost (~234us in this regime, vs the ~52us the large-prefill case saw) far
        // exceeding what running the WHOLE T0 through the plain wmma2/scalar prefill kernel in ONE
        // call costs -- exactly what happens below when r4d_took_prefix is false. Require T0 to be
        // at least 2 chunks (128) before bothering with the non-primed r4d prefix at all: below
        // that, P=0 makes this call take the IDENTICAL path (wmma2 over the whole T0, autoregressive
        // tail) the ggml-only build already takes for it, byte-identical numerics either way since
        // it is the same code, just reached without ever having tried an undersized r4d prefix.
        // The PRIMED path (P=T0 exactly, no remainder split at all) is untouched -- it has no
        // remainder-composition cost to begin with, so this regression does not apply to it.
        const int64_t P = use_primed_path ? T0
                         : ((r4d_gdn_enabled() && !verify_mode && T0 >= 2 * 64) ? (T0 / 64) * 64 : 0);
        bool r4d_took_prefix = false;
        if (P >= 64 || use_primed_path) {
            ggml_cuda_pool_alloc<float> r4d_prefix_state(ctx.pool());
            r4d_prefix_state.alloc(S_v * S_v * H * n_seqs);
            r4d_took_prefix = ggml_cuda_gdn_r4d_prefix(
                ctx, dst, q_d, k_d, v_d, g_d, b_d, s_d, dst_d, r4d_prefix_state.get(),
                S_v, H, P, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                neqk1, rq3, scale, /*dst_seq_stride=*/n_tokens, /*K_tail=*/tail, stream);
            if (r4d_took_prefix) {
                if (P < T0) {
                    // [P, T0) is at most 63 tokens (P is the largest 64-aligned prefix of T0).
                    // Historically this ran through the per-token autoregressive kernel -- an
                    // O(remainder) SERIAL chain of cross-lane reductions that, at the production
                    // ub=4096 shape (remainder up to 56 tokens), measured in the ~ms range per
                    // GDN layer and ate essentially the whole win the r4d prefix produced
                    // (rocprof, chain 222: 9.0 ms/layer native vs 2.8 ms/layer r4d kkt+scan for
                    // the SAME 16k prefill; chain 218 with MAD_USE_R4D_GDN=1 measured -4% overall
                    // despite r4d handling P=4032 of 4088 tokens -- see chain 218's log line
                    // "use_prefill_chunked P=4032 n_tokens=4096 K=8 r4d_prefix=yes").
                    //
                    // gated_delta_net_chunked_cuda (the existing short-block UT-transform kernel,
                    // ~52 us/launch in the same trace -- the MTP-verify kernel, already compiled
                    // for TM up to GGML_CUDA_GDN_CHUNK_MAX) takes RAW per-token g exactly like the
                    // autoregressive kernel (both read sh_gl[t]/g_t = g[gb] with no cumsum applied
                    // by the caller -- gated_delta_net_chunked_cuda computes its own inclusive
                    // prefix sum internally, phase 0-1 above), so no gate-preprocessing differs
                    // between the two kernels; only the kernel choice below changes.
                    //
                    // Unlike the autoregressive kernel, gated_delta_net_chunked_cuda / its
                    // launcher (launch_gated_delta_net_chunked, gated_delta_net.cu above) take NO
                    // tok_offset or dst_seq_stride -- its own `n_tokens` argument doubles as BOTH
                    // the loop bound and the per-sequence dst stride (`dst + (sequence * n_tokens
                    // * H + h_idx) * S_v`). For n_seqs==1, `sequence` is always 0, so that
                    // per-sequence term vanishes and a PLAIN POINTER OFFSET on q/k/v/g/beta/dst by
                    // P tokens (P*sq2 / P*sv2 / P*sb2 / P*S_v*H respectively -- sq3/sv3/sb3, the
                    // per-sequence terms the kernel itself adds, are untouched by this) reproduces
                    // exactly the same addressing the autoregressive kernel's explicit tok_offset
                    // parameter gives. For n_seqs>1 this does NOT generalize: the kernel would
                    // multiply `sequence` by ITS OWN n_tokens argument (the remainder length) for
                    // both q/k/v/g/beta reads (fine, since sq3/sv3/sb3 are added separately and
                    // unaffected by a base-pointer shift) but ALSO for the dst write's per-sequence
                    // stride, and a single base-pointer offset cannot simultaneously make that
                    // stride equal the remainder length (what the kernel assumes) AND the real,
                    // full op n_tokens (what the correct output layout needs) for every sequence
                    // at once -- there is no per-call constant that reconciles the two when they
                    // differ, which they do whenever n_tokens != remainder length (always, in
                    // production). Fixing that would need a dst_seq_stride parameter added to
                    // gated_delta_net_chunked_cuda/launch_gated_delta_net_chunked themselves, which
                    // are shared with the MTP-verify use_chunked branch above and so outside this
                    // change's scope (use_prefill_chunked only). So: n_seqs>1 declines this
                    // optimization and keeps the autoregressive kernel exactly as before; n_seqs==1
                    // takes the chunked kernel over the WHOLE remainder (up to 63 tokens -- P is
                    // the largest 64-aligned prefix of T0), split into <=GGML_CUDA_GDN_CHUNK_MAX
                    // (16) -sized PIECES chained through the same recurrent-state carry the
                    // autoregressive path itself relies on: piece 0 reads curr_state=r4d's own
                    // P-token state and writes its own [P+piece_len)-token state to a scratch
                    // buffer; piece 1 reads that scratch as ITS curr_state and writes to the
                    // other scratch buffer; ...; the LAST piece writes prefill_state_out directly
                    // (no extra copy needed -- same trick P==T0 above already uses for r4d's own
                    // output). gated_delta_net_chunked_cuda's curr_state/state indexing (this
                    // file, ~line 372: `state_in_offset = sequence*H*S_v*S_v + h_idx*S_v*S_v`,
                    // `state_out_offset = (sequence*H+h_idx)*S_v*S_v`) is IDENTICAL to the
                    // autoregressive kernel's own (~line 61-64) for n_seqs==1 (sequence is always
                    // 0, so both reduce to h_idx*S_v*S_v) -- same [S_v,S_v,H,n_seqs] layout
                    // r4d_prefix_state/prefill_state_out already use, confirmed by reading both
                    // kernel bodies rather than assumed. At chain 218's shape (remainder=56) this
                    // is 4 pieces of 16/16/16/8 tokens, ~52 us/launch each (measured trace) --
                    // ~0.2 ms total against the single serial 56-token autoregressive kernel this
                    // replaces (which measured in the ~ms range per GDN layer, per the header
                    // comment above).
                    const int64_t remainder = T0 - P;
                    const bool    use_chunked_remainder = n_seqs == 1 && remainder >= 1;
                    int64_t       n_pieces = 0;
                    if (use_chunked_remainder) {
                        n_pieces = (remainder + GGML_CUDA_GDN_CHUNK_MAX - 1) / GGML_CUDA_GDN_CHUNK_MAX;
                        if (n_pieces <= 1) {
                            launch_gated_delta_net_chunked<false>(
                                q_d + P * sq2, k_d + P * sq2, v_d + P * sv2, g_d + P * sb2, b_d + P * sb2,
                                r4d_prefix_state.get(), dst_d + P * S_v * H, prefill_state_out,
                                S_v, H, remainder, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                                sb1, sb2, sb3, neqk1, rq3, scale, /*state_slot_stride=*/0, /*K=*/1, stream);
                        } else {
                            // Two ping-pong scratch states -- a piece never reads and writes the
                            // same buffer (its curr_state is the PREVIOUS piece's output), so two
                            // buffers alternating by parity suffice regardless of n_pieces.
                            ggml_cuda_pool_alloc<float> piece_state_a(ctx.pool());
                            ggml_cuda_pool_alloc<float> piece_state_b(ctx.pool());
                            piece_state_a.alloc(S_v * S_v * H * n_seqs);
                            piece_state_b.alloc(S_v * S_v * H * n_seqs);
                            float *       scratch[2] = { piece_state_a.get(), piece_state_b.get() };
                            const float * cur_state   = r4d_prefix_state.get();
                            int64_t       off         = 0;
                            for (int64_t p = 0; p < n_pieces; ++p) {
                                const int64_t piece_len = std::min<int64_t>(GGML_CUDA_GDN_CHUNK_MAX, remainder - off);
                                float * out_state = (p == n_pieces - 1) ? prefill_state_out : scratch[p & 1];
                                launch_gated_delta_net_chunked<false>(
                                    q_d + (P + off) * sq2, k_d + (P + off) * sq2, v_d + (P + off) * sv2,
                                    g_d + (P + off) * sb2, b_d + (P + off) * sb2,
                                    cur_state, dst_d + (P + off) * S_v * H, out_state,
                                    S_v, H, piece_len, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                                    sb1, sb2, sb3, neqk1, rq3, scale, /*state_slot_stride=*/0, /*K=*/1, stream);
                                cur_state = out_state;
                                off += piece_len;
                            }
                        }
                    } else {
                        // state_slot_stride/K are unused by the kernel body when keep_rs_t is
                        // false (compile-time branch), so any values are harmless; passed as 0/1
                        // for clarity.
                        launch_gated_delta_net<false, false>(q_d, k_d, v_d, g_d, b_d, r4d_prefix_state.get(),
                            dst_d, prefill_state_out, S_v, H, remainder, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                            sb1, sb2, sb3, neqk1, rq3, scale, /*state_slot_stride=*/0, /*K=*/1, stream,
                            /*tok_offset=*/P, /*dst_seq_stride=*/n_tokens);
                    }
                    r4d_gdn_remainder_log(remainder, n_seqs, use_chunked_remainder, n_pieces);
                } else {
                    // P == T0 exactly: r4d's own P-token state IS the T0-token state the tail
                    // step below needs as curr_state.
                    CUDA_CHECK(cudaMemcpyAsync(prefill_state_out, r4d_prefix_state.get(),
                        S_v * S_v * H * n_seqs * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                }
            }
        }
        r4d_gdn_prefix_log(P, n_tokens, K, r4d_took_prefix);

        if (!r4d_took_prefix) {
            if (wmma_ok) {
                launch_gated_delta_net_prefill_wmma2(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, prefill_state_out,
                    S_v, H, T0, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1, rq3, scale, n_tokens, stream);
            } else {
                launch_gated_delta_net_prefill(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, prefill_state_out,
                    S_v, H, T0, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1, rq3, scale, n_tokens, stream);
            }
        }

        if (tail > 0) {
            // MAD-406 follow-up (chain 251): when the [0,T0) portion above was served from
            // conv_prep's primed buffers, q_d/k_d/v_d/g_d/b_d are unwritten for the tail rows
            // too (same reason as the [0,T0) portion) -- ggml_cuda_gdn_r4d_tail reads the tail
            // straight from those same primed buffers instead. It declines (false, no side
            // effects) whenever n_seqs != 1 or the primed entry doesn't cover this call, in which
            // case q_d/k_d/v_d/g_d/b_d are guaranteed to be the REAL, correctly-computed ggml
            // tensors (conv_prep's fusion only ever fires at n_seqs==1 -- see
            // ggml_cuda_try_gdn_conv_prep_fusion's own Nseq==1 gate -- so `primed` here is false
            // in exactly the cases where reading them directly is safe) and the existing
            // autoregressive kernel below is exactly as correct as it always was.
            bool tail_done = false;
            if (r4d_took_prefix && use_primed_path) {
                tail_done = ggml_cuda_gdn_r4d_tail(ctx, dst, prefill_state_out, state_d, state_slot_stride,
                    dst_d, S_v, H, neqk1, T0, tail, n_seqs, scale, /*dst_seq_stride=*/n_tokens, stream);
            }
            if (!tail_done) {
                // prefill_state_out is laid out exactly like this op's own `state` input
                // ([S_v, S_v, H, n_seqs]): it's written through the same state_out_offset formula
                // as the plain (!keep_rs_t) autoregressive path, which is what curr_state expects.
                launch_gated_delta_net<false, true>(q_d, k_d, v_d, g_d, b_d, prefill_state_out, dst_d, state_d,
                    S_v, H, tail, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                    sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream,
                    /*tok_offset=*/T0, /*dst_seq_stride=*/n_tokens);
            }
        }
        // MAD_USE_R4D_GDN_VERIFY=1 (chain 270 follow-up): the block above just computed the REAL
        // ggml result into dst_d/state_d (verify_mode forced use_primed_path=false, so none of it
        // touched conv_prep's primed buffers). Now separately run the r4d/primed path into
        // scratch and diff -- everything this needs (the primed q/k/v/g/beta scratch, and how to
        // read/permute it) lives in mt_gdn_r4d.cu, so the actual comparison is one call out to
        // r4d_gdn_verify_compare there; this file only owns allocating the scratch and passing
        // through the real ggml tensors/strides it already has in scope.
        if (verify_mode && primed) {
            ggml_cuda_pool_alloc<float> verify_dst(ctx.pool());
            ggml_cuda_pool_alloc<float> verify_prefix_state(ctx.pool());
            ggml_cuda_pool_alloc<float> verify_state_snap(ctx.pool());
            verify_dst.alloc((size_t) S_v * H * n_tokens * n_seqs);
            verify_prefix_state.alloc((size_t) S_v * S_v * H * n_seqs);
            const int64_t verify_slot_stride = S_v * S_v * H * n_seqs;
            const int64_t n_slots            = std::max<int64_t>(tail, 1);
            verify_state_snap.alloc((size_t) n_slots * verify_slot_stride);

            const bool v_took_prefix = ggml_cuda_gdn_r4d_prefix(
                ctx, dst, q_d, k_d, v_d, g_d, b_d, s_d, verify_dst.get(), verify_prefix_state.get(),
                S_v, H, T0, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3,
                neqk1, rq3, scale, /*dst_seq_stride=*/n_tokens, /*K_tail=*/tail, stream);
            bool v_tail_ok = true;
            if (v_took_prefix && tail > 0) {
                v_tail_ok = ggml_cuda_gdn_r4d_tail(ctx, dst, verify_prefix_state.get(), verify_state_snap.get(),
                    verify_slot_stride, verify_dst.get(), S_v, H, neqk1, T0, tail, n_seqs, scale,
                    /*dst_seq_stride=*/n_tokens, stream);
            }
            if (v_took_prefix && v_tail_ok) {
                r4d_gdn_verify_compare(
                    ctx, dst, q_d, k_d, v_d, g_d, b_d,
                    sq1, sq2, sq3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1,
                    dst_d, state_d, state_slot_stride,
                    verify_dst.get(), verify_state_snap.get(), verify_slot_stride,
                    verify_prefix_state.get(),
                    S_v, H, T0, tail, n_seqs, n_tokens, P,
                    cache != nullptr, cache != nullptr ? cache->slot_stride : 0, stream);
            } else {
                std::fprintf(stderr, "[mt_gdn_r4d] MAD_USE_R4D_GDN_VERIFY: r4d path declined in verify mode "
                             "(v_took_prefix=%d v_tail_ok=%d) -- nothing to compare\n",
                             (int) v_took_prefix, (int) v_tail_ok);
            }
        }
        if (primed) {
            // Both consumers of this call's primed entry (the [0,T0) chunk_scan portion above
            // and, when tail>0, the K-token tail just above) are done -- release it so a later,
            // unrelated GATED_DELTA_NET dispatch on this same stream can never mistake a stale
            // entry for its own (see r4d_gdn_conv_prep_primed's header comment, mt_gdn_r4d.cu).
            r4d_gdn_conv_prep_release_primed(ctx.device, stream);
        }
    } else if (!keep_rs && !fold_replay && [&] {
                   // upstream MMA chunked GDN (Ampere+/RDNA3.5 only; writes the final state, no K snapshots)
                   ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
                   args.state_out = state_d;
                   return ggml_cuda_gdn_mma_launch(ctx.device, args, stream);
               }()) {
        // handled
    } else if (kda) {
        if (keep_rs) {
            launch_gated_delta_net<true, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream);
        } else {
            launch_gated_delta_net<true, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream);
        }
    } else {
        if (keep_rs) {
            launch_gated_delta_net<false, true>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream);
        } else {
            launch_gated_delta_net<false, false>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d,
                S_v, H, n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream, 0, -1, ra);
        }
    }

    if (r4d_dec_mode == 2) {
        // verify: dst_d / state_d now hold this kernel's result; compare the libr4d route against it.
        ggml_cuda_gdn_r4d_decode_verify(ctx, dst, dst_d, state_d, state_slot_stride, K, stream);
    }
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    // No R4D gate here: this entry is not on the production dispatch path -- the GDN cache-fusion
    // pass (ggml_cuda_try_gdn_cache_fusion, ggml-cuda.cu) rewrites every GGML_OP_GATED_DELTA_NET
    // node reachable in a real forward pass to call ggml_cuda_op_gated_delta_net_fused_cache below
    // instead, so a gate here never saw a call (measured: MAD_USE_R4D_GDN=1 produced zero
    // mt_gdn_r4d log lines on a real chain run). See mt_gdn_r4d.cuh's header comment on
    // ggml_cuda_op_gated_delta_net_r4d for detail, and ggml_cuda_op_gated_delta_net_impl's
    // use_prefill_chunked branch below for the entry point that IS on the production path.
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}
