// ik-misc-body.cuh -- body form (rdna4-fast/rfp-body.cuh) of the small engine kernels in ik-engine-misc.cu:
//   ikf_embed_norm   (token embedding + token_embd_norm, ik-engine-misc.cu ikf_embed_norm_k)
//   ikf_rmsnorm      (plain / weighted RMSNorm, ik-engine-misc.cu ikf_rmsnorm_k)
//   ikf_gather_rows  (row gather before the LM head, ik-engine-misc.cu ikf_gather_rows_k)
//   ikf_situ         (SITU + route weight, prefill MoE, ik-engine-misc.cu ikf_situ_k)
//   ikf_pf_combine   (top-k combine of the prefill MoE, ik-engine-misc.cu ikf_moe_combine_k)
// All run with 256 threads (IKF_MISC_BLOCK). The host wrappers stay in ik-engine-misc.cu.

#pragma once

#include "inkling-fast.h"
#include "../rdna4-fast/rfp-body.cuh"

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

constexpr int IKF_MISC_BLOCK = 256;

__device__ __forceinline__ float ikf_bf16_to_f32(uint16_t h) {
    union { uint32_t u; float f; } c;
    c.u = ((uint32_t) h) << 16;
    return c.f;
}

// Block-wide sum of v over blockDim.x threads (blockDim.x must be a power of two <= 1024).
__device__ __forceinline__ float ikf_block_sum(float v, float (&red)[IKF_MISC_BLOCK]) {
    red[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            red[threadIdx.x] += red[threadIdx.x + s];
        }
        __syncthreads();
    }
    const float r = red[0];
    __syncthreads();
    return r;
}

// ---- ikf_embed_norm (from ik-engine-misc.cu ikf_embed_norm_k) --------------------------------------------------
// out[t][d] = bf16(emb[ids[t]][d]) * rsqrt(mean_d(e^2) + eps) * norm_w[d]   (token_embd_norm = build_norm(tok_norm))
struct ikf_embed_norm_args {
    const uint16_t * emb;
    const int32_t * ids;
    const float * norm_w;
    float * out;
    int D;
    float eps;
};
struct ikf_embed_norm_lds {
    float red[IKF_MISC_BLOCK];
};

__device__ __forceinline__ void ikf_embed_norm_body(const ikf_embed_norm_args & a, const rfp_vb & vb,
                                                    ikf_embed_norm_lds & s) {
    const int t = vb.x;
    const uint16_t * row = a.emb + (size_t) a.ids[t] * a.D;
    float * o = a.out + (size_t) t * a.D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < a.D; d += blockDim.x) {
        const float v = ikf_bf16_to_f32(row[d]);
        o[d] = v;
        ss += v * v;
    }
    const float total = ikf_block_sum(ss, s.red);
    const float inv   = rsqrtf(total / (float) a.D + a.eps);
    for (int d = threadIdx.x; d < a.D; d += blockDim.x) {
        o[d] = o[d] * inv * a.norm_w[d];
    }
}

// ---- ikf_rmsnorm (from ik-engine-misc.cu ikf_rmsnorm_k) --------------------------------------------------------
// out[t][d] = x[t][d] * rsqrt(mean(x^2) + eps) * (w ? w[d] : 1)
struct ikf_rmsnorm_args {
    const float * x;
    const float * w;
    float * out;
    int D;
    float eps;
    float * copy;   // optional [T][D] copy of x (IKF_FUSE block push of a prelude layer), null = none
};
struct ikf_rmsnorm_lds {
    float red[IKF_MISC_BLOCK];
};

__device__ __forceinline__ void ikf_rmsnorm_body(const ikf_rmsnorm_args & a, const rfp_vb & vb, ikf_rmsnorm_lds & s) {
    const int t = vb.x;
    const float * xi = a.x + (size_t) t * a.D;
    float * o = a.out + (size_t) t * a.D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < a.D; d += blockDim.x) {
        const float v = xi[d];
        ss += v * v;
    }
    const float inv = rsqrtf(ikf_block_sum(ss, s.red) / (float) a.D + a.eps);
    float * c = a.copy ? a.copy + (size_t) t * a.D : nullptr;
    for (int d = threadIdx.x; d < a.D; d += blockDim.x) {
        o[d] = xi[d] * inv * (a.w ? a.w[d] : 1.0f);
        if (c) {
            c[d] = xi[d];
        }
    }
}

// ---- ikf_gather_rows (from ik-engine-misc.cu ikf_gather_rows_k) ------------------------------------------------
// dst[r][d] = src[idx[r]][d]
struct ikf_gather_rows_args {
    const float * src;
    const int32_t * idx;
    float * dst;
    int D;
};
struct ikf_gather_rows_lds {};

__device__ __forceinline__ void ikf_gather_rows_body(const ikf_gather_rows_args & a, const rfp_vb & vb,
                                                     ikf_gather_rows_lds & s) {
    (void) s;
    const float * src = a.src + (size_t) a.idx[vb.x] * a.D;
    float * o = a.dst + (size_t) vb.x * a.D;
    for (int d = threadIdx.x; d < a.D; d += blockDim.x) {
        o[d] = src[d];
    }
}

// ---- ikf_situ (from ik-engine-misc.cu ikf_situ_k) --------------------------------------------------------------
// h[r][f] = situ(gu[r][f], gu[r][F + f]) * w[r]   with gate = first F columns, up = next F (build_moe_ffn order)
// situ(g,u) = beta*tanh(g/beta)*sigmoid(g) * (lb > 0 ? lb*tanh(u/lb) : u)      (llama-graph.cpp LLM_FFN_SITU)
struct ikf_situ_args {
    const float * gu;
    const float * w;
    float * h;
    int64_t n_flat;
    int F;
    float beta;
    float lb;
};
struct ikf_situ_lds {};

__device__ __forceinline__ void ikf_situ_body(const ikf_situ_args & a, const rfp_vb & vb, ikf_situ_lds & s) {
    (void) s;
    const int64_t i = (int64_t) vb.x * blockDim.x + threadIdx.x;
    if (i >= a.n_flat * a.F) {
        return;
    }
    const int64_t r = i / a.F;
    const int     f = (int) (i - r * a.F);
    const float g = a.gu[r * 2 * a.F + f];
    float       u = a.gu[r * 2 * a.F + a.F + f];
    const float act = a.beta * tanhf(g / a.beta) * (1.0f / (1.0f + expf(-g)));
    if (a.lb > 0.0f) {
        u = a.lb * tanhf(u / a.lb);
    }
    a.h[i] = act * u * a.w[r];
}

// ---- ikf_moe_combine (from ik-engine-misc.cu ikf_moe_combine_k) ------------------------------------------------
// y[t][d] = (accumulate ? y[t][d] : 0) + sum_s dn[(t*k + s)][d]     (one block per token)
struct ikf_pf_combine_args {
    const float * dn;
    float * y;
    int k;
    int D;
    int accumulate;
};
struct ikf_pf_combine_lds {};

__device__ __forceinline__ void ikf_pf_combine_body(const ikf_pf_combine_args & a, const rfp_vb & vb,
                                                     ikf_pf_combine_lds & s) {
    (void) s;
    const int t = vb.x;
    for (int d = threadIdx.x; d < a.D; d += blockDim.x) {
        float acc = a.accumulate ? a.y[(size_t) t * a.D + d] : 0.0f;
        for (int sl = 0; sl < a.k; ++sl) {
            acc += a.dn[((size_t) t * a.k + sl) * a.D + d];
        }
        a.y[(size_t) t * a.D + d] = acc;
    }
}

} // namespace
