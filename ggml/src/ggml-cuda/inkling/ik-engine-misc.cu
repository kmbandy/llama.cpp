// ik-engine-misc.cu -- host-engine support for the Inkling-2 fast path (agent A5, owned by the engine).
//
// Contents:
//   1. Kernels the engine needs that are not in the contract's kernel files: token embedding + token_embd_norm,
//      plain / weighted RMSNorm, row gather (output-row selection before the LM head), SITU+route-weight for the
//      prefill MoE (T > 16, radiance GEMMs), and the top-k combine of the prefill MoE.
//   2. Thin device-runtime wrappers (alloc, streams, graph capture) so that libllama -- which does not link HIP --
//      can drive the engine through the same ggml_backend_reg_get_proc_address mechanism as the radiance entry points.
//   3. ikf_proc_address(): name -> function table consumed by ggml-cuda.cu's proc-address hook (GGML_HIP_INKLING).
//
// All wrappers are host-sync free except where noted (ikf_rt_memcpy with kind 1 and the graph exec helpers).

#include <hip/hip_runtime.h>
#include <stdint.h>
#include <string.h>

#include "inkling-fast.h"
#include "../aiter-integration/rdna4_fp8_gemm/gemm_nvfp4_radiance.h"
#include "../aiter-integration/rdna4_fp8_gemm/gemm_ml8fp8_moe.h"
#include "../mt_turbo_fp8_lut_registry.h"
#include "ik-misc-body.cuh"
#include "../rdna4-fast/rfp-runner.cuh"
#include "../rdna4-fast/rfp-prog.h"
#include "ik-ops.h"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {
// ---- kernel wrappers: thin, launch config unchanged; the bodies are in ik-misc-body.cuh ----
__global__ void __launch_bounds__(IKF_MISC_BLOCK) ikf_embed_norm_k(const ikf_embed_norm_args a) {
    __shared__ ikf_embed_norm_lds s;
    ikf_embed_norm_body(a, rfp_vb_hw(), s);
}

__global__ void __launch_bounds__(IKF_MISC_BLOCK) ikf_rmsnorm_k(const ikf_rmsnorm_args a) {
    __shared__ ikf_rmsnorm_lds s;
    ikf_rmsnorm_body(a, rfp_vb_hw(), s);
}

__global__ void __launch_bounds__(IKF_MISC_BLOCK) ikf_gather_rows_k(const ikf_gather_rows_args a) {
    __shared__ ikf_gather_rows_lds s;
    ikf_gather_rows_body(a, rfp_vb_hw(), s);
}

__global__ void __launch_bounds__(IKF_MISC_BLOCK) ikf_situ_k(const ikf_situ_args a) {
    __shared__ ikf_situ_lds s;
    ikf_situ_body(a, rfp_vb_hw(), s);
}

__global__ void __launch_bounds__(IKF_MISC_BLOCK) ikf_moe_combine_k(const ikf_pf_combine_args a) {
    __shared__ ikf_pf_combine_lds s;
    ikf_pf_combine_body(a, rfp_vb_hw(), s);
}


// Row argmax (IKF_GPU_ARGMAX): one block per row, 256 threads. Same rule as common_argmax_row: the first index of the
// maximum; NaN never wins. Row 0 is also written to tok (the device token feed of the next step, IKF_PIPE) when given.
struct ikf_argmax_args {
    const float * x;
    int32_t *     out;
    int32_t *     tok;   // nullable
    int           V;
};

__global__ void __launch_bounds__(256) ikf_argmax_k(const ikf_argmax_args a) {
    __shared__ float sv[256];
    __shared__ int   si[256];
    const int row = blockIdx.x;
    const int t   = threadIdx.x;
    const float * x = a.x + (size_t) row * (size_t) a.V;
    float best = -__builtin_inff();
    int   bi   = 0x7fffffff;
    for (int i = t; i < a.V; i += 256) {
        const float v = x[i];
        if (v > best) {
            best = v;
            bi   = i;
        }
    }
    sv[t] = best;
    si[t] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s) {
            const float ov = sv[t + s];
            const int   oi = si[t + s];
            if (ov > sv[t] || (ov == sv[t] && oi < si[t])) {
                sv[t] = ov;
                si[t] = oi;
            }
        }
        __syncthreads();
    }
    if (t == 0) {
        const int r = si[0] == 0x7fffffff ? 0 : si[0];
        a.out[row] = r;
        if (a.tok && row == 0) {
            a.tok[0] = r;
        }
    }
}

// IKF_ARGMAX_SPLIT (default on; =0 disables): each row split over IKF_AMX_S blocks, partial (max, first index) per block,
// the last block of a row combines the IKF_AMX_S partials. Handles unaligned rows and any V: the float4 body starts at the
// first 16-byte boundary of the row; the 0-3 leading floats are scanned by block 0 and the 0-3 trailing floats by the last
// block. Same rule as ikf_argmax_k (larger value wins, ties to the lower index, NaN and -inf never win, an all -inf/NaN
// row returns 0), so the same index. One block per row kept only 20 of 64 CUs busy on 20 x 201024 logits.
#define IKF_AMX_S 32
__device__ float        ikf_amx_v[IKF_MAX_CHUNK * IKF_AMX_S];
__device__ int          ikf_amx_i[IKF_MAX_CHUNK * IKF_AMX_S];
__device__ unsigned int ikf_amx_ctr[IKF_MAX_CHUNK];
__device__ __forceinline__ void ikf_amx_take(float & bv, int & bi, float v, int i) {
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
}
// Element update for the per-thread scan: as ikf_amx_take, but -inf never wins (ikf_argmax_k starts from best = -inf with
// index 0x7fffffff and only takes v > best). With that guard the per-thread result is the unique (max value, min index)
// over the elements visited, independent of visit order, so head / body / tail may be scanned in any order.
__device__ __forceinline__ void ikf_amx_elem(float & bv, int & bi, float v, int i) {
    if (v > bv || (v == bv && v > -__builtin_inff() && i < bi)) { bv = v; bi = i; }
}
__global__ void __launch_bounds__(256) ikf_argmax_split_k(const ikf_argmax_args a) {
    __shared__ float sv[256];
    __shared__ int   si[256];
    __shared__ int   s_last;
    const int c = blockIdx.x, row = blockIdx.y, t = threadIdx.x;
    const float * x = a.x + (size_t) row * (size_t) a.V;
    // leading floats before the first 16-byte boundary of this row (x is 4-byte aligned, checked by the caller)
    const int head = min(a.V, (int) ((4u - (((uintptr_t) x >> 2) & 3u)) & 3u));
    const int V4 = (a.V - head) / 4;   // float4 body covers [head, head + 4*V4)
    const int per = (V4 + IKF_AMX_S - 1) / IKF_AMX_S;
    const int q0 = c * per, q1 = min(V4, q0 + per);
    float best = -__builtin_inff();
    int   bi   = 0x7fffffff;
    const float4 * x4 = reinterpret_cast<const float4 *>(x + head);
    for (int q = q0 + t; q < q1; q += 256) {
        const float4 v = x4[q];
        const int i0 = head + 4 * q;
        ikf_amx_elem(best, bi, v.x, i0);
        ikf_amx_elem(best, bi, v.y, i0 + 1);
        ikf_amx_elem(best, bi, v.z, i0 + 2);
        ikf_amx_elem(best, bi, v.w, i0 + 3);
    }
    if (c == 0) {   // leading elements before the first 16-byte boundary
        for (int i = t; i < head; i += 256) ikf_amx_elem(best, bi, x[i], i);
    }
    if (c == IKF_AMX_S - 1) {   // trailing elements past the last float4
        for (int i = head + 4 * V4 + t; i < a.V; i += 256) ikf_amx_elem(best, bi, x[i], i);
    }
    sv[t] = best;
    si[t] = bi;
    __syncthreads();
    for (int s2 = 128; s2 > 0; s2 >>= 1) {
        if (t < s2) ikf_amx_take(sv[t], si[t], sv[t + s2], si[t + s2]);
        __syncthreads();
    }
    if (t == 0) {
        ikf_amx_v[row * IKF_AMX_S + c] = sv[0];
        ikf_amx_i[row * IKF_AMX_S + c] = si[0];
        __threadfence();
        const unsigned int prev = __hip_atomic_fetch_add(&ikf_amx_ctr[row], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = prev + 1u == (unsigned int) IKF_AMX_S;
    }
    __syncthreads();
    if (!s_last || t != 0) return;
    __threadfence();
    float bv = -__builtin_inff();
    int   bj = 0x7fffffff;
    for (int k = 0; k < IKF_AMX_S; ++k)
        ikf_amx_take(bv, bj, ((const volatile float *) ikf_amx_v)[row * IKF_AMX_S + k], ((const volatile int *) ikf_amx_i)[row * IKF_AMX_S + k]);
    const int r = bj == 0x7fffffff ? 0 : bj;
    a.out[row] = r;
    if (a.tok && row == 0) a.tok[0] = r;
    __hip_atomic_store(&ikf_amx_ctr[row], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

// Gumbel-max temperature sampling (WP_SAMPLE_GPU_GUMBEL): sample i ~ softmax(l/T) as argmax_i (l_i/T + G_i), G = -log(E),
// E ~ Exp(1) from a counter-based 32-bit fmix hash per (key, i). Kernel 1: IKF_GUM_S blocks per row reduce a slice each.
// Kernel 2: one thread per row combines the partials. Banned ids score -inf; NaN and -inf logits never win; ties to lower index.
#define IKF_GUM_MAX_ROWS 32
#define IKF_GUM_MAX_BAN  32
#define IKF_GUM_S        32
struct ikf_gumbel_args {
    const float * x;                          // device base of the held logit rows
    int32_t *     out;                        // device int32[n]; -1 if no finite candidate
    int           V;
    int           n_ban;
    int32_t       rows[IKF_GUM_MAX_ROWS];     // local row index into x
    float         inv_t[IKF_GUM_MAX_ROWS];
    uint64_t      keys[IKF_GUM_MAX_ROWS];
    int32_t       ban[IKF_GUM_MAX_BAN];
};
__device__ float ikf_gum_ps[IKF_GUM_MAX_ROWS * IKF_GUM_S];
__device__ int   ikf_gum_pi[IKF_GUM_MAX_ROWS * IKF_GUM_S];

__device__ __forceinline__ uint32_t ikf_fmix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return h;
}

__device__ __forceinline__ float ikf_gum_G(const uint64_t key, const int i) {
    const uint32_t k0 = (uint32_t) key, k1 = (uint32_t) (key >> 32);
    uint32_t h = (uint32_t) i * 0x9E3779B9u ^ k0;   // 32-bit counter hash of (key, i)
    h = ikf_fmix32(h);
    h ^= k1;
    h = ikf_fmix32(h);
    float v = ((float) h + 0.5f) * 2.3283064365386963e-10f;
    v = v < 1.0f ? v : 0.99999994f;                              // keep v in (0,1): E stays finite
    const float E = -log1pf(-v);
    return -logf(E);
}

__device__ __forceinline__ float ikf_gum_score(const float l, const float inv_t, const uint64_t key, const int i) {
    return l > -__builtin_inff() ? l * inv_t + ikf_gum_G(key, i) : -__builtin_inff();   // NaN and -inf fail the test
}

__global__ void __launch_bounds__(256) ikf_gumbel_k1(const ikf_gumbel_args a) {
    __shared__ float sv[256];
    __shared__ int   si[256];
    const int c = blockIdx.x, k = blockIdx.y, t = threadIdx.x;
    const float * x = a.x + (size_t) a.rows[k] * (size_t) a.V;
    const int per = (a.V + IKF_GUM_S - 1) / IKF_GUM_S;
    const int i0 = c * per, i1 = min(a.V, i0 + per);
    const float inv_t = a.inv_t[k];
    const uint64_t key = a.keys[k];
    float best = -__builtin_inff();
    int   bi   = 0x7fffffff;
    for (int i = i0 + t; i < i1; i += 256) {
        const float s = ikf_gum_score(x[i], inv_t, key, i);
        if (s > best) {
            bool banned = false;
            for (int b = 0; b < a.n_ban; ++b) banned = banned || a.ban[b] == i;
            if (!banned) {
                best = s;
                bi   = i;
            }
        }
    }
    sv[t] = best;
    si[t] = bi;
    __syncthreads();
    for (int s2 = 128; s2 > 0; s2 >>= 1) {
        if (t < s2) ikf_amx_take(sv[t], si[t], sv[t + s2], si[t + s2]);
        __syncthreads();
    }
    if (t == 0) {
        ikf_gum_ps[k * IKF_GUM_S + c] = sv[0];
        ikf_gum_pi[k * IKF_GUM_S + c] = si[0];
    }
}

__global__ void ikf_gumbel_k2(const ikf_gumbel_args a) {
    const int k = blockIdx.x;
    if (threadIdx.x != 0) {
        return;
    }
    float bv = -__builtin_inff();
    int   bj = 0x7fffffff;
    for (int c = 0; c < IKF_GUM_S; ++c) {
        ikf_amx_take(bv, bj, ikf_gum_ps[k * IKF_GUM_S + c], ikf_gum_pi[k * IKF_GUM_S + c]);
    }
    a.out[k] = bv == -__builtin_inff() ? -1 : bj;
}

// Speculative rejection verify (WP_SAMPLE_FAST_TEMP=3 with WP_SAMPLE_GPU_GUMBEL): per row k, over x[rows[k]][0..V),
// scores v = l*inv_t for l finite and not banned. out[k*IKF_REJ_STRIDE + ...]:
//   [0]  lse = log sum exp(v)
//   [1]  best score = max over ids not in excl[k][] of v + G (Gumbel-max), -inf if none
//   [2]  best id as int32 bits, -1 if none
//   [3 + 2e] raw l_e of excl[k][e] (-inf if banned, non-finite or -1), [4 + 2e] G_e
// Kernel 1: IKF_REJ_S blocks per row, per-block (max, sumexp) and best. Kernel 2: one block per row combines them.
#define IKF_REJ_MAX_ROWS 32
#define IKF_REJ_MAX_BAN  32
#define IKF_REJ_EXCL     16
#define IKF_REJ_S        32
#define IKF_REJ_STRIDE   (3 + 2 * IKF_REJ_EXCL)
struct ikf_reject_args {
    float *       out;                                  // device float[n * IKF_REJ_STRIDE]
    const float * x;
    int           V;
    int           n_ban;
    int32_t       rows[IKF_REJ_MAX_ROWS];
    float         inv_t[IKF_REJ_MAX_ROWS];
    uint64_t      keys[IKF_REJ_MAX_ROWS];
    int32_t       excl[IKF_REJ_MAX_ROWS * IKF_REJ_EXCL];   // -1 padded
    int32_t       ban[IKF_REJ_MAX_BAN];
};
__device__ float ikf_rej_pm[IKF_REJ_MAX_ROWS * IKF_REJ_S];
__device__ float ikf_rej_ps[IKF_REJ_MAX_ROWS * IKF_REJ_S];
__device__ float ikf_rej_bs[IKF_REJ_MAX_ROWS * IKF_REJ_S];
__device__ int   ikf_rej_bi[IKF_REJ_MAX_ROWS * IKF_REJ_S];

// merge (m1, s1) into (m0, s0): s is the sum of exp(v - m); m = -inf means empty
__device__ __forceinline__ void ikf_rej_merge(float & m0, float & s0, const float m1, const float s1) {
    if (m1 == -__builtin_inff()) {
        return;
    }
    if (m0 == -__builtin_inff()) {
        m0 = m1;
        s0 = s1;
    } else if (m1 > m0) {
        s0 = s0 * expf(m0 - m1) + s1;
        m0 = m1;
    } else {
        s0 += s1 * expf(m1 - m0);
    }
}

__global__ void __launch_bounds__(256) ikf_reject_k1(const ikf_reject_args a) {
    __shared__ float sm[256];
    __shared__ float ss[256];
    __shared__ float sv[256];
    __shared__ int   si[256];
    const int c = blockIdx.x, k = blockIdx.y, t = threadIdx.x;
    const float * x = a.x + (size_t) a.rows[k] * (size_t) a.V;
    const int per = (a.V + IKF_REJ_S - 1) / IKF_REJ_S;
    const int i0 = c * per, i1 = min(a.V, i0 + per);
    const float inv_t = a.inv_t[k];
    const uint64_t key = a.keys[k];
    float m = -__builtin_inff(), s = 0.0f;
    float best = -__builtin_inff();
    int   bi   = 0x7fffffff;
    for (int i = i0 + t; i < i1; i += 256) {
        const float l = x[i];
        if (!(l > -__builtin_inff())) {   // NaN and -inf: outside the sum and the draw
            continue;
        }
        bool banned = false;
        for (int b = 0; b < a.n_ban; ++b) banned = banned || a.ban[b] == i;
        if (banned) {
            continue;
        }
        const float v = l * inv_t;
        if (v > m) {
            s = s * expf(m - v) + 1.0f;
            m = v;
        } else {
            s += expf(v - m);
        }
        const float sc = ikf_gum_score(l, inv_t, key, i);
        if (sc > best) {
            bool excluded = false;
            for (int e = 0; e < IKF_REJ_EXCL; ++e) excluded = excluded || a.excl[k * IKF_REJ_EXCL + e] == i;
            if (!excluded) {
                best = sc;
                bi   = i;
            }
        }
    }
    sm[t] = m;
    ss[t] = s;
    sv[t] = best;
    si[t] = bi;
    __syncthreads();
    for (int s2 = 128; s2 > 0; s2 >>= 1) {
        if (t < s2) {
            ikf_rej_merge(sm[t], ss[t], sm[t + s2], ss[t + s2]);
            ikf_amx_take(sv[t], si[t], sv[t + s2], si[t + s2]);
        }
        __syncthreads();
    }
    if (t == 0) {
        ikf_rej_pm[k * IKF_REJ_S + c] = sm[0];
        ikf_rej_ps[k * IKF_REJ_S + c] = ss[0];
        ikf_rej_bs[k * IKF_REJ_S + c] = sv[0];
        ikf_rej_bi[k * IKF_REJ_S + c] = si[0];
    }
}

__global__ void ikf_reject_k2(const ikf_reject_args a) {
    const int k = blockIdx.x, t = threadIdx.x;
    const float * x = a.x + (size_t) a.rows[k] * (size_t) a.V;
    if (t == 0) {
        float m = -__builtin_inff(), s = 0.0f;
        float bv = -__builtin_inff();
        int   bj = 0x7fffffff;
        for (int c = 0; c < IKF_REJ_S; ++c) {
            ikf_rej_merge(m, s, ikf_rej_pm[k * IKF_REJ_S + c], ikf_rej_ps[k * IKF_REJ_S + c]);
            ikf_amx_take(bv, bj, ikf_rej_bs[k * IKF_REJ_S + c], ikf_rej_bi[k * IKF_REJ_S + c]);
        }
        a.out[k * IKF_REJ_STRIDE + 0] = m > -__builtin_inff() ? m + logf(s) : -__builtin_inff();
        a.out[k * IKF_REJ_STRIDE + 1] = bv;
        a.out[k * IKF_REJ_STRIDE + 2] = __int_as_float(bv == -__builtin_inff() ? -1 : bj);
    }
    if (t < IKF_REJ_EXCL) {
        const int32_t id = a.excl[k * IKF_REJ_EXCL + t];
        float le = -__builtin_inff(), ge = 0.0f;
        if (id >= 0 && id < a.V) {
            const float l = x[id];
            bool banned = false;
            for (int b = 0; b < a.n_ban; ++b) banned = banned || a.ban[b] == id;
            if (!banned && l > -__builtin_inff()) {
                le = l;
                ge = ikf_gum_G(a.keys[k], id);
            }
        }
        a.out[k * IKF_REJ_STRIDE + 3 + 2 * t] = le;
        a.out[k * IKF_REJ_STRIDE + 4 + 2 * t] = ge;
    }
}

} // namespace

extern "C" {

// ---- kernel wrappers (all stream-ordered, graph-capturable) ----

// argmax of the n rows x[row][0..V) into out[row]; tok (nullable) also receives row 0. Not recordable by the runner.
bool ikf_argmax_rows(const float * x, int n, int V, int32_t * out, int32_t * tok, hipStream_t st) {
    if (n <= 0 || V <= 0 || rfp_rec_active()) {
        return false;
    }
    const ikf_argmax_args a{x, out, tok, V};
    static const bool split = [] { const char * e = getenv("IKF_ARGMAX_SPLIT"); return !e || atoi(e) != 0; }();
    if (split && n <= IKF_MAX_CHUNK && V >= 4 * IKF_AMX_S * 256 && ((uintptr_t) x & 3) == 0) {
        hipLaunchKernelGGL(ikf_argmax_split_k, dim3(IKF_AMX_S, n), dim3(256), 0, st, a);
        return hipGetLastError() == hipSuccess;
    }
    hipLaunchKernelGGL(ikf_argmax_k, dim3(n), dim3(256), 0, st, a);
    return hipGetLastError() == hipSuccess;
}

// Gumbel-max sample of the n rows x[rows[k]][0..V) at temperature 1/inv_t[k], stream key keys[k]; ban[] ids never win.
// out[k] (device) = sampled id, or -1 if no finite candidate. Not recordable by the runner.
bool ikf_gumbel_rows(const float * x, int V, int n, const int32_t * rows, const float * inv_t, const uint64_t * keys,
                     const int32_t * ban, int n_ban, int32_t * out, hipStream_t st) {
    if (n <= 0 || n > IKF_GUM_MAX_ROWS || V <= 0 || n_ban < 0 || n_ban > IKF_GUM_MAX_BAN || rfp_rec_active()) {
        return false;
    }
    ikf_gumbel_args a{};
    a.x     = x;
    a.out   = out;
    a.V     = V;
    a.n_ban = n_ban;
    for (int k = 0; k < n; ++k) {
        a.rows[k]  = rows[k];
        a.inv_t[k] = inv_t[k];
        a.keys[k]  = keys[k];
    }
    for (int b = 0; b < n_ban; ++b) {
        a.ban[b] = ban[b];
    }
    hipLaunchKernelGGL(ikf_gumbel_k1, dim3(IKF_GUM_S, n), dim3(256), 0, st, a);
    hipLaunchKernelGGL(ikf_gumbel_k2, dim3(n), dim3(1), 0, st, a);
    return hipGetLastError() == hipSuccess;
}

// Rejection verify rows (see ikf_reject_k1). excl[k*16 + e] are the q-support ids of row k (-1 padded), out receives
// n * IKF_REJ_STRIDE floats (layout at ikf_reject_k1). Not recordable by the runner.
bool ikf_reject_rows(const float * x, int V, int n, const int32_t * rows, const float * inv_t, const uint64_t * keys,
                     const int32_t * excl, const int32_t * ban, int n_ban, float * out, hipStream_t st) {
    if (n <= 0 || n > IKF_REJ_MAX_ROWS || V <= 0 || n_ban < 0 || n_ban > IKF_REJ_MAX_BAN || rfp_rec_active()) {
        return false;
    }
    ikf_reject_args a{};
    a.out   = out;
    a.x     = x;
    a.V     = V;
    a.n_ban = n_ban;
    for (int k = 0; k < n; ++k) {
        a.rows[k]  = rows[k];
        a.inv_t[k] = inv_t[k];
        a.keys[k]  = keys[k];
    }
    for (int j = 0; j < n * IKF_REJ_EXCL; ++j) {
        a.excl[j] = excl[j];
    }
    for (int b = 0; b < n_ban; ++b) {
        a.ban[b] = ban[b];
    }
    hipLaunchKernelGGL(ikf_reject_k1, dim3(IKF_REJ_S, n), dim3(256), 0, st, a);
    hipLaunchKernelGGL(ikf_reject_k2, dim3(n), dim3(IKF_REJ_EXCL), 0, st, a);
    return hipGetLastError() == hipSuccess;
}

bool ikf_embed_norm(const void * emb, const int32_t * ids, const float * norm_w, float * out, int T, int D, float eps,
                    hipStream_t st) {
    if (T <= 0 || D <= 0 || D > 65536) {
        return false;
    }
    const ikf_embed_norm_args a{(const uint16_t *) emb, ids, norm_w, out, D, eps};
    if (rfp_rec_active()) {   // embedding rows are weights (read-only); ids read, out [T][D] written
        rfp_rw rw;
        rw.rn(ids, (size_t) T).wn(out, (size_t) T * D);
        return rfp_rec_emit_rw(IK_OP_EMBED_NORM, T, 1, 1, &a, sizeof(a), sizeof(ikf_embed_norm_lds), rw);
    }
    hipLaunchKernelGGL(ikf_embed_norm_k, dim3(T), dim3(IKF_MISC_BLOCK), 0, st, a);
    return hipGetLastError() == hipSuccess;
}

bool ikf_rmsnorm(const float * x, const float * w, float * out, int T, int D, float eps, hipStream_t st) {
    if (T <= 0 || D <= 0) {
        return false;
    }
    const ikf_rmsnorm_args a{x, w, out, D, eps, nullptr};
    if (rfp_rec_active()) {   // x [T][D] read, out [T][D] written (w is a read-only norm weight)
        rfp_rw rw;
        rw.rn(x, (size_t) T * D).wn(out, (size_t) T * D);
        return rfp_rec_emit_rw(IK_OP_RMSNORM, T, 1, 1, &a, sizeof(a), sizeof(ikf_rmsnorm_lds), rw);
    }
    hipLaunchKernelGGL(ikf_rmsnorm_k, dim3(T), dim3(IKF_MISC_BLOCK), 0, st, a);
    return hipGetLastError() == hipSuccess;
}

// ikf_rmsnorm plus copy: copy [T][D] = x (exact), written by the same launch (IKF_FUSE block push)
bool ikf_rmsnorm_cp(const float * x, const float * w, float * out, int T, int D, float eps, float * copy, hipStream_t st) {
    if (T <= 0 || D <= 0 || copy == nullptr) {
        return false;
    }
    const ikf_rmsnorm_args a{x, w, out, D, eps, copy};
    if (rfp_rec_active()) {
        rfp_rw rw;
        rw.rn(x, (size_t) T * D).wn(out, (size_t) T * D).wn(copy, (size_t) T * D);
        return rfp_rec_emit_rw(IK_OP_RMSNORM, T, 1, 1, &a, sizeof(a), sizeof(ikf_rmsnorm_lds), rw);
    }
    hipLaunchKernelGGL(ikf_rmsnorm_k, dim3(T), dim3(IKF_MISC_BLOCK), 0, st, a);
    return hipGetLastError() == hipSuccess;
}

bool ikf_gather_rows(const float * src, const int32_t * idx, float * dst, int n, int D, hipStream_t st) {
    if (n <= 0 || D <= 0) {
        return false;
    }
    const ikf_gather_rows_args a{src, idx, dst, D};
    if (rfp_rec_active()) {
        // rows of src are selected by idx: the source row count is not known here, so the phase is conservative
        rfp_rw rw;
        rw.cons();
        return rfp_rec_emit_rw(IK_OP_GATHER, n, 1, 1, &a, sizeof(a), sizeof(ikf_gather_rows_lds), rw);
    }
    hipLaunchKernelGGL(ikf_gather_rows_k, dim3(n), dim3(IKF_MISC_BLOCK), 0, st, a);
    return hipGetLastError() == hipSuccess;
}

bool ikf_situ(const float * gu, const float * w, float * h, int64_t n_flat, int F, float beta, float lb,
              hipStream_t st) {
    if (n_flat <= 0 || F <= 0) {
        return false;
    }
    const int64_t n = n_flat * F;
    const dim3    grid((unsigned) ((n + IKF_MISC_BLOCK - 1) / IKF_MISC_BLOCK));
    const ikf_situ_args a{gu, w, h, n_flat, F, beta, lb};
    hipLaunchKernelGGL(ikf_situ_k, grid, dim3(IKF_MISC_BLOCK), 0, st, a);
    return hipGetLastError() == hipSuccess;
}

bool ikf_moe_combine(const float * dn, float * y, int T, int k, int D, int accumulate, hipStream_t st) {
    if (T <= 0 || k <= 0 || D <= 0) {
        return false;
    }
    const ikf_pf_combine_args a{dn, y, k, D, accumulate};
    hipLaunchKernelGGL(ikf_moe_combine_k, dim3(T), dim3(IKF_MISC_BLOCK), 0, st, a);
    return hipGetLastError() == hipSuccess;
}

// ---- device runtime wrappers (libllama has no HIP headers; it calls these through the proc table) ----

void * ikf_rt_malloc(size_t n) {
    static const bool mem_log = [] { const char * e = getenv("IKF_MEM_LOG"); return e && atoi(e) != 0; }();
    static size_t mem_total = 0;
    void * p = nullptr;
    if (hipMalloc(&p, n) != hipSuccess) {
        return nullptr;
    }
    if (mem_log) {
        mem_total += n;
        if (n >= ((size_t) 8 << 20)) {
            fprintf(stderr, "IKF_MEM rt_malloc %zu bytes (%.1f MiB), running total %.1f MiB\n", n,
                    (double) n / (1024.0 * 1024.0), (double) mem_total / (1024.0 * 1024.0));
        }
    }
    return p;
}

extern "C" void ikf_rt_mem_info(size_t * free_b, size_t * total_b) {
    size_t f = 0, t = 0;
    if (hipMemGetInfo(&f, &t) != hipSuccess) {
        f = 0;
        t = 0;
    }
    *free_b  = f;
    *total_b = t;
}

void ikf_rt_free(void * p) {
    if (p) {
        (void) hipFree(p);
    }
}

void * ikf_rt_host_malloc(size_t n) {
    void * p = nullptr;
    return hipHostMalloc(&p, n, hipHostMallocDefault) == hipSuccess ? p : nullptr;
}

void ikf_rt_host_free(void * p) {
    if (p) {
        (void) hipHostFree(p);
    }
}

void * ikf_rt_stream_create(void) {
    hipStream_t s = nullptr;
    return hipStreamCreateWithFlags(&s, hipStreamNonBlocking) == hipSuccess ? (void *) s : nullptr;
}

// stream at the device's greatest priority (hip high-priority streams take a hardware queue of their own, so the stream
// cannot share a queue with the normal-priority compute streams); prio_out: the priority used
void * ikf_rt_stream_create_hi(int * prio_out) {
    int lo = 0, hi = 0;
    if (hipDeviceGetStreamPriorityRange(&lo, &hi) != hipSuccess) return nullptr;
    hipStream_t s = nullptr;
    if (hipStreamCreateWithPriority(&s, hipStreamNonBlocking, hi) != hipSuccess) return nullptr;
    if (prio_out) *prio_out = hi;
    return (void *) s;
}

void ikf_rt_stream_destroy(void * s) {
    if (s) {
        (void) hipStreamDestroy((hipStream_t) s);
    }
}

int ikf_rt_stream_sync(void * s) {
    return hipStreamSynchronize((hipStream_t) s) == hipSuccess ? 0 : -1;
}

// host waits until the work recorded in ev (ikf_event_record) has completed
int ikf_rt_event_sync(void * ev) {
    return ev && hipEventSynchronize((hipEvent_t) ev) == hipSuccess ? 0 : -1;
}

// device->device 2D copy, async on the stream (height rows of width bytes, independent pitches). Not recordable by
// the persistent runner: returns -1 while recording so the caller falls back to per-row ikf_rt_memcpy.
extern "C" int ikf_rt_memcpy2d(void * dst, size_t dpitch, const void * src, size_t spitch, size_t width, size_t height, void * s) {
    if (rfp_rec_active()) return -1;
    return hipMemcpy2DAsync(dst, dpitch, src, spitch, width, height, hipMemcpyDeviceToDevice, (hipStream_t) s) == hipSuccess ? 0 : -1;
}

// kind: 0 = host->device async on stream, 1 = device->host (synchronous on the stream), 2 = device->device async,
// 3 = device->host async (no sync; dst must be pinned; the host reads it after an event recorded behind the copy)
int ikf_rt_memcpy(void * dst, const void * src, size_t n, int kind, void * s) {
    // segmented (IKF_RUNNER=2): float device-to-device copies stay light phases, other copies end the open segment
    if (rfp_rec_active() && (!rfp_rec_segmented() || (kind == 2 && (n % 4) == 0))) {
        // runner program: device-to-device copies of float rows become copy phases; anything else is not recordable
        if (kind != 2 || (n % 4) != 0) return -1;
        const rfp_copy_args c = { (float *) dst, (const float *) src, (int) (n / 4) };
        const unsigned int g = (unsigned int) ((n / 4 + 1023) / 1024);
        rfp_rw rw;
        rw.r(src, n).w(dst, n);
        return rfp_rec_emit_rw(RFP_OP_COPY, g, 1, 1, &c, sizeof(c), 0, rw) ? 0 : -1;
    }
    rfp_rec_seg_heavy(s);
    hipError_t e = hipSuccess;
    switch (kind) {
        case 0: e = hipMemcpyAsync(dst, src, n, hipMemcpyHostToDevice, (hipStream_t) s); break;
        case 1: e = hipMemcpyAsync(dst, src, n, hipMemcpyDeviceToHost, (hipStream_t) s);
                if (e == hipSuccess) { e = hipStreamSynchronize((hipStream_t) s); }
                break;
        case 2: e = hipMemcpyAsync(dst, src, n, hipMemcpyDeviceToDevice, (hipStream_t) s); break;
        case 3: e = hipMemcpyAsync(dst, src, n, hipMemcpyDeviceToHost, (hipStream_t) s); break;
        default: return -1;
    }
    return e == hipSuccess ? 0 : -1;
}

int ikf_rt_memset(void * dst, int v, size_t n, void * s) {
    rfp_rec_seg_heavy(s);
    return hipMemsetAsync(dst, v, n, (hipStream_t) s) == hipSuccess ? 0 : -1;
}

int ikf_rt_get_device(void) {
    int d = 0;
    return hipGetDevice(&d) == hipSuccess ? d : -1;
}

// Device ordinal that owns the device pointer p, or -1 (host, unknown, or not device memory). Clears a failed query.
int ikf_rt_ptr_device(const void * p) {
    hipPointerAttribute_t a {};
    if (hipPointerGetAttributes(&a, p) != hipSuccess) {
        (void) hipGetLastError();
        return -1;
    }
    return a.type == hipMemoryTypeDevice ? a.device : -1;
}

// Capture / error diagnostics for the two-card graphs: the sticky error (read clears it), the capture status of a stream
// (hipStreamCaptureStatus), and the name of an error code.
int ikf_rt_take_last_error(void) {
    return (int) hipGetLastError();
}
int ikf_rt_stream_capture_status(void * s) {
    hipStreamCaptureStatus c = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing((hipStream_t) s, &c) != hipSuccess) {
        (void) hipGetLastError();
        return -1;
    }
    return (int) c;
}
const char * ikf_rt_error_name(int e) {
    return hipGetErrorString((hipError_t) e);
}

// Make dev the current device of the calling thread (two-card pipeline). Returns 0 on success.
int ikf_rt_set_device(int dev) {
    return hipSetDevice(dev) == hipSuccess ? 0 : -1;
}

// Enable peer access from the current device to peer (two-card pipeline). 0: enabled, 1: already enabled, -1: refused.
int ikf_rt_enable_peer(int peer) {
    const hipError_t e = hipDeviceEnablePeerAccess(peer, 0);
    if (e != hipSuccess) {
        (void) hipGetLastError();   // a refused enable is not a sticky error: the next launch check must not see it
    }
    if (e == hipSuccess) {
        return 0;
    }
    if (e == hipErrorPeerAccessAlreadyEnabled) {
        return 1;
    }
    return -1;
}

// Begin stream capture (global mode). Returns 0 on success.
int ikf_rt_graph_begin(void * s) {
    return hipStreamBeginCapture((hipStream_t) s, hipStreamCaptureModeGlobal) == hipSuccess ? 0 : -1;
}

// End capture and instantiate. Returns the exec handle or nullptr.
void * ikf_rt_graph_end(void * s) {
    hipGraph_t graph = nullptr;
    if (hipStreamEndCapture((hipStream_t) s, &graph) != hipSuccess || graph == nullptr) {
        return nullptr;
    }
    hipGraphExec_t exec = nullptr;
    const hipError_t e = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    (void) hipGraphDestroy(graph);
    return e == hipSuccess ? (void *) exec : nullptr;
}

int ikf_rt_graph_launch(void * exec, void * s) {
    return hipGraphLaunch((hipGraphExec_t) exec, (hipStream_t) s) == hipSuccess ? 0 : -1;
}

void ikf_rt_graph_free(void * exec) {
    if (exec) {
        (void) hipGraphExecDestroy((hipGraphExec_t) exec);
    }
}

// ---- ML8_4 KV LUTs (mt_turbo_fp8 registry; see inkling-fast.h) ----

bool ikf_kv_init(int n_layer, int n_embd, int head_dim, int n_kv_heads) {
    mt_turbo_fp8::model_fingerprint fp;
    fp.arch       = "inkling2_loop";
    fp.n_layer    = n_layer;
    fp.n_embd     = n_embd;
    fp.head_dim   = head_dim;
    fp.n_kv_heads = n_kv_heads;
    if (!mt_turbo_fp8::init(fp, false)) {
        return false;
    }
    // Production runs without MT_TURBO_FP8_HADAMARD. The Hadamard K rotation (turbo_fp8_hadamard.cuh) is not ported
    // into the fast path, so refuse rather than pair rotated LUTs with unrotated K.
    if (mt_turbo_fp8::hadamard_required()) {
        std::fprintf(stderr, "ikf: MT_TURBO_FP8_HADAMARD is set; the inkling fast path does not implement the Hadamard "
                             "K rotation for ml8_4 KV. Unset it, or select IKF_KV=bf16.\n");
        return false;
    }
    return true;
}

const uint8_t * ikf_kv_lut(int layer, int which) {
    // device -1: the current device, the one the KV buffers were allocated on
    return mt_turbo_fp8::get_lut_device_ptr_on(layer, which ? mt_turbo_fp8::KV_V : mt_turbo_fp8::KV_K, -1);
}

// ---- proc table (ggml-cuda.cu reg get_proc_address hook, GGML_HIP_INKLING) ----

#define IKF_PROC(sym) if (strcmp(name, #sym) == 0) { return (void *) &sym; }

extern "C" bool ikf_prog_launch(void * prog, void * stream);   // ik-runner.cu
extern "C" bool ikf_light_launch(const rfp_prog * prog, void * stream);   // ik-runner.cu (IKF_RUNNER=2 segments)
extern "C" bool ikf_seg_pre(void * stream);                               // ik-runner.cu
extern "C" void ikf_seg_post(void * stream);                              // ik-runner.cu
extern "C" bool ikf_expert_prefetch(const int32_t * ids, int T, int stride, int N, int n_expert, int max_e,
                                    const uint8_t * gu, int64_t gu_stride, int64_t gu_bytes, const uint8_t * dn,
                                    int64_t dn_stride, int64_t dn_bytes, unsigned * sink, int n_blocks, void * stream);   // ik-prefetch.cu
extern "C" void * ikf_event_new(void);                                 // ik-prefetch.cu
extern "C" void ikf_event_free(void * ev);                             // ik-prefetch.cu
extern "C" bool ikf_event_record(void * ev, void * stream);            // ik-prefetch.cu
extern "C" bool ikf_event_wait(void * ev, void * stream);              // ik-prefetch.cu
// IKF_HEAD_SCREEN: exact screened greedy head (ik-screen.cu)
extern "C" int ikfs_rp(void);
extern "C" int ikfs_tc(void);
extern "C" bool ikfs_build(const void * W, int V, int K, void * P4, void * S4, void * DM, unsigned * bad, hipStream_t st);
extern "C" bool ikfs_xprep(const float * x, int Tc, int K, float * XS, unsigned * lenc, int * pool_n, int * ovf_pool, hipStream_t st);
extern "C" bool ikfs_proxy(const void * P4, const void * S4, const void * DM, const float * x, const float * XS, int V, int K, int Tc,
                           float cap, float eps, void * HI, unsigned * lenc, hipStream_t st);
extern "C" bool ikfs_cand(const void * HI, int V, int Tc, float cap, const unsigned * lenc, int * pool_v, int * pool_t, int * pool_n,
                          int * ovf_pool, hipStream_t st);
extern "C" bool ikfs_gather(const void * W, int V, int K, const int * pool_v, const int * pool_n, void * WG, hipStream_t st);
extern "C" bool ikfs_argmax(const float * YP, int Tc, float cap, const int * pool_v, const int * pool_t, const int * pool_n,
                            const int * ovf_pool, const float * XS, int K, int * out, int * ovf, hipStream_t st);

extern "C" bool ikf_ctrl_fused(int, const float *, const float *, const float *, float *, float *, float *,
                               const float * const *, const void * const *, const void * const *, const void * const *,
                               int, const float *, float *, int64_t, float, int, int, int, void *);   // ik-small.cu (IKF_CTRL_FUSED)
extern "C" bool ikf_ctrl_fused2(int, const float *, const float *, const float *, float *, float *, float *,
                                const float * const *, const void * const *, const void * const *, const void * const *,
                                int, const float *, float *, int64_t, float, int, int, int, void *);   // ik-small.cu (IKF_CTRL_FUSED=2)
extern "C" bool ikf_conv_steps2(const float *, const float *, int, int, int, const float *, size_t, float *, size_t, size_t,
                                const int32_t *, int, void *);   // ik-small.cu (IKF_CONV_STEPS1)
extern "C" int ikf_wo_post_mix(const ikf_seg * segs, int n_seg, const float * x, const float * conv_w, float * conv_state,
                               int ch_offset, int n_ch_state, int L, const float * res, float * z, float * copy,
                               const float * const * states, int n_states, const float * query, int n_q, const float * msg,
                               float * const * mix_out, float * const * normed_out, const float * const * norm_w, float * pair,
                               float eps, const int32_t * ms, size_t conv_seq, int T, int D, float * cs, size_t cs_seq,
                               size_t cs_step, hipStream_t st);   // ik-small.cu (IKF_WO_PMA)
extern "C" int ikf_qkv_prep(const ikf_seg * segs, int n_seg, const int * base, const int * rpr, int T,
                            const struct ikf_attn_prep_args * a, hipStream_t st);   // ik-small.cu (IKF_QKV_PREP)
extern "C" bool ikf_post_mix_cs(const float *, const float *, float *, int, int, int, const float *, float *, float *,
                                const float * const *, int, const float *, int, const float *, float * const *,
                                float * const *, const float * const *, float *, float, const int32_t *, size_t, int, int,
                                float *, size_t, size_t, void *);   // ik-small.cu (IKF_CONV_FOLD)

extern "C" bool ikf_wire_roundtrip(float * x, int rows, int64_t stride, int len, int codec, void * stream);   // ik-wire-emu.cu

extern "C" size_t ikf_xdev_slot_bytes(int n_blocks, int rows, int D);   // ik-xdev.cu
extern "C" int ikf_kst_set_small(void * ring);   // IKF_KST ring setters (ik-small, ik-attn, ik-gemv, ik-xdev)
extern "C" int ikf_kst_set_attn(void * ring);
extern "C" int ikf_kst_set_gemv(void * ring);
extern "C" int ikf_kst_set_xdev(void * ring);
extern "C" int ikf_tp_clk_src(void * w, unsigned long long gen, hipStream_t st);                       // ik-xdev.cu
extern "C" int ikf_tp_clk_probe(void * w, unsigned long long gen, int n, long long * out, hipStream_t st);
extern "C" void * ikf_xdev_alloc_slot(size_t bytes);                    // ik-xdev.cu (fine-grained, dev0)
extern "C" int ikf_xdev_send(const float * const * blocks, int n_blocks, int rows, int D, void * slot_dev0, unsigned seq,
                             hipStream_t s0);   // ik-xdev.cu (dev0)
extern "C" int ikf_xdev_recv(float * const * out_blocks, int n_blocks, int rows, int D, const void * slot_dev0, unsigned seq,
                             unsigned * err_dev0, hipStream_t s1);   // ik-xdev.cu (dev1, bounded poll)
extern "C" int ikf_xdev_pull(float * const * out_blocks, int n_blocks, int rows, int D, const void * slot_dev0, hipStream_t s1);   // ik-xdev.cu (dev1, no poll)
extern "C" int ikf_xdev_copy_peer(void * dst_dev0, const void * src_dev1, size_t bytes, hipStream_t s1);   // ik-xdev.cu (dev1 -> dev0)
extern "C" int ikf_spill_signal(unsigned * flag, const unsigned * base, unsigned ofs, hipStream_t st);   // ik-xdev.cu (KV spill)
extern "C" int ikf_spill_wait(const unsigned * flag, const unsigned * base, unsigned ofs, unsigned * err, hipStream_t st);
// IKF_EXPERT_SPLIT (ik-xdev.cu): the device-1 prologue of a split visit (peer reads of dev0 ids, weights, activations)
extern "C" int ikf_xsplit_dev1(const int32_t * rids0, const float * w0, const float * x0, float * x1, float * w1, int P,
                               size_t TD, const uint8_t * gb1, const uint8_t * db1, size_t gstride, size_t dstride, int lo1,
                               const uint8_t ** gp1, const uint8_t ** dp1, hipStream_t s1);
// IKF_TP (P8a, ik-xdev.cu): MoE F-split pair tables, partial encode (dev1 -> dev0 slot), decode + add (dev0)
extern "C" int ikf_tp_tables(const int32_t * rids, const float * w0, float * w1, const uint8_t * gb, const uint8_t * db,
                             size_t gstride, size_t dstride, int ne, int P, const uint8_t ** gp, const uint8_t ** dp,
                             hipStream_t s);
extern "C" int ikf_tp_encode(const float * src_dev1, int rows, int D, void * slot_dev0, unsigned seq, hipStream_t s1);
extern "C" int ikf_tp_decode_add(const void * slot_dev0, float * mo, int rows, int D, hipStream_t s0);
extern "C" size_t ikf_tp_xchg_units(int rows, int D);
extern "C" int ikf_tp_seq_bump(unsigned * base, unsigned inc, hipStream_t st);
extern "C" int ikf_tp_push_agent(const void * src, void * dst, unsigned nu, const unsigned * base, unsigned e, unsigned * err, int nblk,
                                 hipStream_t st);
extern "C" int ikf_tp_recv(int role, const void * own, const void * peer, void * r0, float * out, int T, int D, const unsigned * base,
                           unsigned e, unsigned * err, int nblk, unsigned long long * xph, hipStream_t st);
extern "C" int ikf_tp_xchg(int role, const float * P, void * s_own, void * m_buf, const void * peer_s0, void * r0, float * dA,
                           float * dB, float * out, int T, int D, const unsigned * base, unsigned e, unsigned * err, int nblk,
                           unsigned long long * xph, hipStream_t st);
extern "C" int ikf_tp_xchg_moe(int role, const float * P, void * s_own, void * m_buf, const void * peer_s0, void * r0, float * dA,
                               float * dB, float * out, int T, int D, const unsigned * base, unsigned e, unsigned * err, int nblk,
                               unsigned long long * xph, hipStream_t st);   // ik-xdev.cu
extern "C" int ikf_tp_pp_enc_rel(const float * P, void * S, int T, int D, const unsigned * base, const float * fdn, int fk, int moe,
                                 int sys, unsigned long long * xs, int rel_sig, unsigned salt, hipStream_t st);
extern "C" int ikf_tp_pp_enc(const float * P, void * S, int T, int D, const unsigned * base, const float * fdn, int fk, int moe,
                             int sys, unsigned long long * xs, unsigned salt, hipStream_t st);
extern "C" int ikf_tp_pp_xfer(const void * S1, void * M0, const void * S0, void * R0, int T, int D, const unsigned * base,
                              unsigned * err, int nblk, unsigned long long * xs, hipStream_t st);
extern "C" int ikf_tp_pp_dec(const void * A, const void * B, float * out, int T, int D, const unsigned * base, unsigned * err, int poll,
                             unsigned long long * xs, unsigned salt, hipStream_t st);   // ik-xdev.cu (IKF_TP2_PP)
extern "C" int ikf_dma_init(void);   // ik-xdma.cu (IKF_TP2_PP copy engines)
extern "C" int ikf_dma_pool(int n);
extern "C" void ikf_dma_reset(void);
extern "C" int ikf_dma_release(int i, hipStream_t st);
extern "C" int ikf_dma_copy(void * dst, const void * src, size_t bytes, int dep, int done, int e);
extern "C" void * ikf_dma_alloc_fine(int dv, size_t bytes);
extern "C" int ikf_dma_prof(int on, unsigned long long * freq);
extern "C" int ikf_dma_copy_time(int i, unsigned long long * start, unsigned long long * end);
// IKF_CHAIN (ik-chain.cu): device-chained speculative round kernels and the IKF_CHAIN_BENCH runtime helpers
extern "C" bool ikf_chain_accept(const int32_t * ids, const int32_t * dft, int32_t * ctl, const int32_t * eog, int n_eog, int S,
                                 int W, int sn_dec, int32_t * rec, hipStream_t st);
extern "C" bool ikf_chain_build(const int32_t * ctl, int32_t * ms, int32_t * idx, const void * emb_src, size_t emb_stride,
                                uint16_t * emb_dst, int32_t * dft, int S, int W, int D, hipStream_t st);
extern "C" bool ikf_chain_rewind(float * conv, const float * steps, float * snap, const int32_t * ctl, size_t conv_seq, int n_tok,
                                 int sn_tot, int W, int S, hipStream_t st);
extern "C" bool ikf_hs_push(const float * L, int ld, int n, int off, int T, void * rec, void * stream);
extern "C" bool ikf_hs_merge(const float * L, int ld, int n, int T, const void * rec, int32_t * out, unsigned int * err, void * stream);
extern "C" bool ikf_hs_reset(void * stream);
extern "C" bool ikf_chain_oracle(int32_t * ctl, const int32_t * truth, int truth_len, int r, int S, int W, int V, hipStream_t st);
extern "C" void * ikf_chain_tev_new(void);
extern "C" int ikf_chain_tev_ms(void * a, void * b, float * ms);
extern "C" void * ikf_chain_host_map(void * p, size_t n, int * mode);
extern "C" void * ikf_chain_host_devptr(void * h);
extern "C" void ikf_chain_host_unmap(void * h, int mode);
extern "C" bool ikf_chain_dft_prep(const int32_t * ctl, int S, int W, int first, const uint16_t * emb_bf16, size_t emb_stride_elems,
                                   int E, const int32_t * Pd, const int32_t * n_snap, int cap0, int n_swa, int Rsz, int cap1,
                                   int32_t * anchor, float * tok_rows, int32_t * pos, int32_t * ring_idx, int32_t * cnt0,
                                   int32_t * swa_cell, int32_t * swa_cpos, int32_t * cnt1, const int32_t * resv, int R,
                                   int32_t * inj_pos, int32_t * inj_cell0, int32_t * inj_cell1, int64_t * inj_ring,
                                   int32_t * err, void * stream);
extern "C" bool ikf_chain_rows_gather(void * dst, const void * src, const int32_t * src_rows, const int32_t * dst_rows, int n,
                                      size_t row_bytes, void * stream);
extern "C" bool ikf_chain_dft_out(int32_t * ctl, const int32_t * out_ids, int S, int W, void * stream);
struct ikf_samp_params;
extern "C" bool ikf_chain_sample(const float * logits, int64_t ld, int n_rows, int V, const ikf_samp_params * prm,
                                 const uint64_t * keys, int32_t * out, void * stream);   // ik-chain.cu (device sampler)
extern "C" bool ikf_chain_keys(const int32_t * ctl, const uint64_t * seeds, int S, int W, uint64_t * keys, void * stream);
extern "C" bool ikf_chain_hist(int32_t * ctl, const int32_t * dft, int32_t * th, int32_t * len, size_t cap, int S, int W,
                               void * stream);   // ik-chain.cu (IKF_CHAIN_LOOKUP)
extern "C" bool ikf_chain_lookup(int32_t * ctl, const int32_t * th, const int32_t * len, size_t cap, int S, int W, int n,
                                 int min_match, int32_t * cnt, const float * prob, int prob_ld,
                                 void * stream);   // ik-chain.cu (IKF_CHAIN_LOOKUP, priced when prob != null)

void * ikf_proc_address(const char * name) {
    // contract kernels (ik-gemv.cu, ik-attn.cu, ik-small.cu, ik-moe.cu)
    IKF_PROC(ikf_gemv_multi)
    IKF_PROC(ikf_gemm_bf16)
    IKF_PROC(ikf_gemm_ws_bytes)
    IKF_PROC(ikf_cvt_bf16)
    IKF_PROC(ikf_gemm_bf16_x16)
    IKF_PROC(ikf_gemm_bf16_x16_o16)
    IKF_PROC(ikf_gemm_ml8_x16)
    IKF_PROC(ikf_ctrl_gfo)
    IKF_PROC(ikf_gemm_f32)
    IKF_PROC(ikf_ml8_repack)
    IKF_PROC(ikf_ml8_to_bf16)
    IKF_PROC(ikf_ml8_quantize_bf16)
    IKF_PROC(ikf_situ_pf)
    IKF_PROC(ikf_mix_rms)
    IKF_PROC(ikf_loop_messages)
    IKF_PROC(ikf_ctrl_pair)
    IKF_PROC(ikf_ctrl_blend)
    IKF_PROC(ikf_ctrl_blend3)
    IKF_PROC(ikf_mix_pair)
    IKF_PROC(ikf_post_mix)
    IKF_PROC(ikf_post_mix_ms)
    IKF_PROC(ikf_post_mix_cs)
    IKF_PROC(ikf_wo_post_mix)   // IKF_WO_PMA (was never registered: the engine bound nullptr and never took the path)
    IKF_PROC(ikf_router)
    IKF_PROC(ikf_attn_prep)
    IKF_PROC(ikf_qkv_prep)
    IKF_PROC(ikf_post_conv)
    IKF_PROC(ikf_post_conv_ms)
    IKF_PROC(ikf_conv_steps)
    IKF_PROC(ikf_conv_steps2)
    IKF_PROC(ikf_ctrl_fused)
    IKF_PROC(ikf_ctrl_fused2)
    IKF_PROC(ikf_route)
    IKF_PROC(ikf_softcap)
    IKF_PROC(ikf_attn)
    IKF_PROC(ikf_attn_ws_bytes)
    IKF_PROC(ikf_attn_part1)
    IKF_PROC(ikf_attn_part2)
    IKF_PROC(ikf_attn_partial)
    IKF_PROC(ikf_spill_signal)
    IKF_PROC(ikf_spill_wait)
    IKF_PROC(ikf_kv_init)
    IKF_PROC(ikf_kv_lut)
    IKF_PROC(ikf_moe_gate_up)
    IKF_PROC(ikf_moe_down)
    IKF_PROC(ikf_moe_grouped)
    IKF_PROC(ikf_moe_dedup)
    IKF_PROC(ikf_moe_wmma)
    IKF_PROC(ikf_moe_wmma_x)
    IKF_PROC(ikf_prog_launch)
    IKF_PROC(ikf_light_launch)
    IKF_PROC(ikf_seg_pre)
    IKF_PROC(ikf_seg_post)
    IKF_PROC(ikf_expert_prefetch)
    IKF_PROC(ikf_event_new)
    IKF_PROC(ikf_event_free)
    IKF_PROC(ikf_event_record)
    IKF_PROC(ikf_event_wait)
    // engine-owned kernels (this file)
    IKF_PROC(ikf_embed_norm)
    IKF_PROC(ikf_rmsnorm)
    IKF_PROC(ikf_rmsnorm_cp)
    IKF_PROC(ikf_gather_rows)
    IKF_PROC(ikf_situ)
    IKF_PROC(ikf_moe_combine)
    // device runtime
    IKF_PROC(ikf_rt_malloc)
    IKF_PROC(ikf_rt_mem_info)
    IKF_PROC(ikf_rt_free)
    IKF_PROC(ikf_rt_host_malloc)
    IKF_PROC(ikf_rt_host_free)
    IKF_PROC(ikf_rt_stream_create)
    IKF_PROC(ikf_rt_stream_create_hi)
    IKF_PROC(ikf_rt_stream_destroy)
    IKF_PROC(ikf_rt_stream_sync)
    IKF_PROC(ikf_rt_event_sync)
    IKF_PROC(ikf_argmax_rows)
    IKF_PROC(ikf_gumbel_rows)
    IKF_PROC(ikf_reject_rows)
    IKF_PROC(ikf_chain_accept)
    IKF_PROC(ikf_hs_push)
    IKF_PROC(ikf_hs_merge)
    IKF_PROC(ikf_hs_reset)
    IKF_PROC(ikf_chain_build)
    IKF_PROC(ikf_chain_rewind)
    IKF_PROC(ikf_chain_oracle)
    IKF_PROC(ikf_chain_tev_new)
    IKF_PROC(ikf_chain_tev_ms)
    IKF_PROC(ikf_chain_host_map)
    IKF_PROC(ikf_chain_host_devptr)
    IKF_PROC(ikf_chain_host_unmap)
    IKF_PROC(ikf_chain_dft_prep)
    IKF_PROC(ikf_chain_rows_gather)
    IKF_PROC(ikf_chain_dft_out)
    IKF_PROC(ikf_chain_sample)
    IKF_PROC(ikf_chain_keys)
    IKF_PROC(ikf_chain_hist)
    IKF_PROC(ikf_chain_lookup)
    IKF_PROC(ikfs_rp)
    IKF_PROC(ikfs_tc)
    IKF_PROC(ikfs_build)
    IKF_PROC(ikfs_xprep)
    IKF_PROC(ikfs_proxy)
    IKF_PROC(ikfs_cand)
    IKF_PROC(ikfs_gather)
    IKF_PROC(ikfs_argmax)
    IKF_PROC(ikf_rt_memcpy)
    IKF_PROC(ikf_rt_memcpy2d)
    IKF_PROC(ikf_rt_memset)
    IKF_PROC(ikf_rt_get_device)
    IKF_PROC(ikf_rt_set_device)
    IKF_PROC(ikf_rt_enable_peer)
    IKF_PROC(ikf_rt_ptr_device)
    IKF_PROC(ikf_rt_take_last_error)
    IKF_PROC(ikf_rt_stream_capture_status)
    IKF_PROC(ikf_rt_error_name)
    // two-card handoff (ik-xdev.cu)
    IKF_PROC(ikf_xdev_slot_bytes)
    IKF_PROC(ikf_xdev_alloc_slot)
    IKF_PROC(ikf_tp_clk_src)
    IKF_PROC(ikf_kst_set_small)
    IKF_PROC(ikf_kst_set_attn)
    IKF_PROC(ikf_kst_set_gemv)
    IKF_PROC(ikf_kst_set_xdev)
    IKF_PROC(ikf_tp_clk_probe)
    IKF_PROC(ikf_xdev_send)
    IKF_PROC(ikf_xdev_recv)
    IKF_PROC(ikf_xdev_pull)
    IKF_PROC(ikf_xdev_copy_peer)
    IKF_PROC(ikf_xsplit_dev1)
    IKF_PROC(ikf_tp_tables)
    IKF_PROC(ikf_tp_encode)
    IKF_PROC(ikf_tp_decode_add)
    IKF_PROC(ikf_tp_xchg_units)
    IKF_PROC(ikf_tp_xchg)
    IKF_PROC(ikf_tp_xchg_moe)
    IKF_PROC(ikf_tp_pp_enc)
    IKF_PROC(ikf_tp_pp_enc_rel)
    IKF_PROC(ikf_tp_pp_xfer)
    IKF_PROC(ikf_tp_pp_dec)
    IKF_PROC(ikf_dma_init)
    IKF_PROC(ikf_dma_pool)
    IKF_PROC(ikf_dma_reset)
    IKF_PROC(ikf_dma_release)
    IKF_PROC(ikf_dma_copy)
    IKF_PROC(ikf_dma_alloc_fine)
    IKF_PROC(ikf_dma_prof)
    IKF_PROC(ikf_dma_copy_time)
    IKF_PROC(ikf_tp_seq_bump)
    IKF_PROC(ikf_tp_recv)
    IKF_PROC(ikf_tp_push_agent)
    IKF_PROC(ikf_rt_graph_begin)
    IKF_PROC(ikf_rt_graph_end)
    IKF_PROC(ikf_rt_graph_launch)
    IKF_PROC(ikf_rt_graph_free)
    // radiance grouped MoE GEMMs (prefill, T > 16)
    IKF_PROC(rdna4_gemm_nvfp4_radiance_moe)
    IKF_PROC(rdna4_nvfp4_radiance_moe_ws_bytes)
    IKF_PROC(rdna4_gemm_ml8fp8_moe)
    IKF_PROC(rdna4_ml8fp8_moe_ws_bytes)
    IKF_PROC(rdna4_gemm_nvfp4_radiance_moe_prefill)
    IKF_PROC(rdna4_gemm_nvfp4_radiance_moe_prefill_situ)
    IKF_PROC(rdna4_gemm_ml8fp8_moe_prefill)
    // IKF_WIRE_EMU (ik-wire-emu.cu): wire-codec round trip, prefill only
    IKF_PROC(ikf_wire_roundtrip)
    return nullptr;
}

} // extern "C"
