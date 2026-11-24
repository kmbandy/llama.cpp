// dspark-fast.cu -- DSpark (Inkling-2 rnn_hidden) drafter draft step on engine kernels. See dspark-fast.h.
//
// Math mirrors src/models/dflash.cpp graph_inkling_dspark, draft (token) branch, with the shortlist head, greedy ids,
// f_rnn from the device ring, and the DSPARK_GPU_ARGMAX layout (row r = b*W + i). Parity is judged on draft ids.
//
// Launch sequence (T = n_blk*W rows), 41 kernels:
//   embed 1 | per layer 8 (rms_attn, qkv gemv, qkv_prep, attn, wo gemv+res, rms_ffn, gate/up gemv, silu*mul, down gemv+res)
//   minus the last rms_attn | head: norm 1, gemv (base, PH, PF) 1 | markov per position i=1..W-1: joint gemv, gate,
//   fold gemv, argmax (4 each).
// The engine's ikf_gemv_multi (inkling/ik-gemv.cu) is used for every dense product, so the GEMV dispatch (WMMA or
// scalar) is the engine's.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <math.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "dspark-fast.h"
#include "../inkling/inkling-fast.h"

namespace {

constexpr int DF_BLK  = 256;
constexpr int DF_HD   = 128;
constexpr int DF_T    = DSPARK_FAST_MAX_T;
constexpr int DF_JOUT = 768;   // 3R, R = 256

__device__ __forceinline__ float df_bf16(uint16_t v) {
    union { uint32_t u; float f; } c;
    c.u = (uint32_t) v << 16;
    return c.f;
}

// block reductions over NT threads (NT = blockDim.x, a power of two). Every thread gets the result.
template <int NT>
__device__ float df_block_sum(float v, float * red) {
    const int t = threadIdx.x;
    red[t] = v;
    __syncthreads();
    for (int s = NT / 2; s > 0; s >>= 1) {
        if (t < s) {
            red[t] += red[t + s];
        }
        __syncthreads();
    }
    const float r = red[0];
    __syncthreads();
    return r;
}

template <int NT>
__device__ float df_block_max(float v, float * red) {
    const int t = threadIdx.x;
    red[t] = v;
    __syncthreads();
    for (int s = NT / 2; s > 0; s >>= 1) {
        if (t < s) {
            red[t] = fmaxf(red[t], red[t + s]);
        }
        __syncthreads();
    }
    const float r = red[0];
    __syncthreads();
    return r;
}

// rows of x: out = rms(x) * w (eps), one block per row
__global__ void __launch_bounds__(DF_BLK) df_rms_k(const float * in, const float * w, float * out, int E, float eps) {
    __shared__ float red[DF_BLK];
    const int r = blockIdx.x, t = threadIdx.x;
    const float * xi = in + (size_t) r * E;
    float ss = 0.f;
    for (int e = t; e < E; e += DF_BLK) {
        ss += xi[e] * xi[e];
    }
    ss = df_block_sum<DF_BLK>(ss, red);
    const float sc = rsqrtf(ss / (float) E + eps);
    float * yo = out + (size_t) r * E;
    for (int e = t; e < E; e += DF_BLK) {
        yo[e] = xi[e] * sc * w[e];
    }
}

// row 0 of every block: rms(embed(anchor)) * tok_norm; other rows: mask_embd (raw). Also writes the first attention
// norm (norm0) of layer 0 into xn, and the Markov state/prev part of z2 for anchor rows (state 0, w1[anchor]).
__global__ void __launch_bounds__(DF_BLK) df_embed_k(const int32_t * anchors, const void * tok_embd, int tok_f32, const float * tok_rows,
        const float * tok_norm, const float * mask_embd, const float * norm0, const void * w1,
        float * x, float * xn, float * z2, int W, int E, int R, float eps) {
    __shared__ float red[DF_BLK];
    const int r = blockIdx.x, t = threadIdx.x;
    const int b = r / W, i = r % W;
    float * xr = x + (size_t) r * E;
    int tok = 0;
    if (i == 0) {
        tok = anchors[b];
        float ss = 0.f;
        for (int e = t; e < E; e += DF_BLK) {
            const size_t off = (size_t) tok * E + e;
            const float v = tok_rows ? tok_rows[(size_t) b * E + e]
                          : tok_f32 ? ((const float *) tok_embd)[off] : df_bf16(((const uint16_t *) tok_embd)[off]);
            xr[e] = v;
            ss += v * v;
        }
        ss = df_block_sum<DF_BLK>(ss, red);
        const float sc = rsqrtf(ss / (float) E + eps);
        for (int e = t; e < E; e += DF_BLK) {
            xr[e] = xr[e] * sc * tok_norm[e];
        }
    } else {
        for (int e = t; e < E; e += DF_BLK) {
            xr[e] = mask_embd[e];
        }
    }
    __syncthreads();
    float ss2 = 0.f;
    for (int e = t; e < E; e += DF_BLK) {
        ss2 += xr[e] * xr[e];
    }
    ss2 = df_block_sum<DF_BLK>(ss2, red);
    const float sc2 = rsqrtf(ss2 / (float) E + eps);
    float * xnr = xn + (size_t) r * E;
    for (int e = t; e < E; e += DF_BLK) {
        xnr[e] = xr[e] * sc2 * norm0[e];
    }
    if (i == 0) {
        float * zb = z2 + (size_t) b * 2 * R;
        const uint16_t * w1r = (const uint16_t *) w1 + (size_t) tok * R;
        for (int k = t; k < R; k += DF_BLK) {
            zb[k]     = 0.f;
            zb[R + k] = df_bf16(w1r[k]);
        }
    }
}

// per (row, head): RMS norm over hd, NEOX rope on the pair (d, d + hd/2). Writes q (roped), k (roped, f16 block cache),
// v (f16 block cache, no norm). One block of hd threads per row.
// one workgroup per (row, head): the per-head body of df_qkv_prep_k (heads 0..nq-1 = q, nq.. = kv), same math, no
// serial loop over the 32 heads of a row
__global__ void __launch_bounds__(DF_HD) df_qkv_prep2_k(const float * q, const float * k, const float * v,
        const float * qn, const float * kn, const int32_t * pos, int nq, int nkv, float eps, float base,
        float * qr, __half * kblk, __half * vblk) {
    __shared__ float sh[DF_HD];
    __shared__ float red[DF_HD];
    const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
    const float p = (float) pos[r];
    const float th_scale = powf(base, -2.0f * (float) (d & 63) / (float) DF_HD);
    if (hh < nq) {
        const int h = hh;
        const size_t off = (size_t) r * nq * DF_HD + h * DF_HD;
        const float val = q[off + d];
        const float ss  = df_block_sum<DF_HD>(val * val, red);
        sh[d] = val * rsqrtf(ss / (float) DF_HD + eps) * qn[d];
        __syncthreads();
        if (d < 64) {
            const float th = p * th_scale;
            const float c = cosf(th), s = sinf(th);
            const float x0 = sh[d], x1 = sh[d + 64];
            qr[off + d]      = x0 * c - x1 * s;
            qr[off + d + 64] = x0 * s + x1 * c;
        }
    } else {
        const int h = hh - nq;
        const size_t off = (size_t) r * nkv * DF_HD + h * DF_HD;
        const float val = k[off + d];
        const float ss  = df_block_sum<DF_HD>(val * val, red);
        sh[d] = val * rsqrtf(ss / (float) DF_HD + eps) * kn[d];
        __syncthreads();
        if (d < 64) {
            const float th = p * th_scale;
            const float c = cosf(th), s = sinf(th);
            const float x0 = sh[d], x1 = sh[d + 64];
            kblk[off + d]      = __float2half(x0 * c - x1 * s);
            kblk[off + d + 64] = __float2half(x0 * s + x1 * c);
        }
        vblk[off + d] = __float2half(v[off + d]);
    }
}

__global__ void __launch_bounds__(DF_HD) df_qkv_prep_k(const float * q, const float * k, const float * v,
        const float * qn, const float * kn, const int32_t * pos, int nq, int nkv, float eps, float base,
        float * qr, __half * kblk, __half * vblk) {
    __shared__ float sh[DF_HD];
    __shared__ float red[DF_HD];
    const int r = blockIdx.x, d = threadIdx.x;
    const float p = (float) pos[r];
    const float th_scale = powf(base, -2.0f * (float) (d & 63) / (float) DF_HD);

    for (int h = 0; h < nq; ++h) {
        const size_t off = (size_t) r * nq * DF_HD + h * DF_HD;
        const float val = q[off + d];
        const float ss  = df_block_sum<DF_HD>(val * val, red);
        sh[d] = val * rsqrtf(ss / (float) DF_HD + eps) * qn[d];
        __syncthreads();
        if (d < 64) {
            const float th = p * th_scale;
            const float c = cosf(th), s = sinf(th);
            const float x0 = sh[d], x1 = sh[d + 64];
            qr[off + d]      = x0 * c - x1 * s;
            qr[off + d + 64] = x0 * s + x1 * c;
        }
        __syncthreads();
    }

    for (int h = 0; h < nkv; ++h) {
        const size_t off = (size_t) r * nkv * DF_HD + h * DF_HD;
        const float val = k[off + d];
        const float ss  = df_block_sum<DF_HD>(val * val, red);
        sh[d] = val * rsqrtf(ss / (float) DF_HD + eps) * kn[d];
        __syncthreads();
        if (d < 64) {
            const float th = p * th_scale;
            const float c = cosf(th), s = sinf(th);
            const float x0 = sh[d], x1 = sh[d + 64];
            kblk[off + d]      = __float2half(x0 * c - x1 * s);
            kblk[off + d + 64] = __float2half(x0 * s + x1 * c);
        }
        vblk[off + d] = __float2half(v[off + d]);
        __syncthreads();
    }
}

// Non-causal GQA attention over [committed cells of the sequence ; the block's own rows], one block per (row, query
// head). Keys are chunked by 256 with an online softmax. SWA layers keep keys with pos_q - pos_k < n_swa.
__global__ void __launch_bounds__(DF_BLK) df_attn_k(const float * qr, const __half * kblk, const __half * vblk,
        const int32_t * pos, const __half * kc, const __half * vc, int64_t row_halves,
        const int32_t * cells, const int32_t * cpos, const int32_t * cnt, int cap, int is_swa, int n_swa,
        int W, int nh, int nkv, float scale, float * out) {
    __shared__ float sq[DF_HD];
    __shared__ float s_lds[DF_BLK];
    __shared__ float red[DF_BLK];
    const int r = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    const int b   = r / W;
    const int g   = nh / nkv;
    const int kvh = h / g;
    const int n_ctx = cnt[b];
    const int n_tot = n_ctx + W;
    const int pq    = pos[r];

    if (t < DF_HD) {
        sq[t] = qr[(size_t) r * nh * DF_HD + h * DF_HD + t];
    }
    __syncthreads();

    float m_run = -INFINITY;
    float l_run = 0.f;
    float acc   = 0.f;

    for (int c0 = 0; c0 < n_tot; c0 += DF_BLK) {
        const int idx = c0 + t;
        float sc = -INFINITY;
        if (idx < n_tot) {
            const __half * kp;
            int kpos;
            if (idx < n_ctx) {
                const int cell = cells[b * cap + idx];
                kpos = cpos[b * cap + idx];
                kp = kc + (size_t) cell * row_halves + kvh * DF_HD;
            } else {
                const int j = b * W + (idx - n_ctx);
                kpos = pos[j];
                kp = kblk + (size_t) j * nkv * DF_HD + kvh * DF_HD;
            }
            const bool ok = !is_swa || (pq - kpos) < n_swa;
            if (ok) {
                float dot = 0.f;
                for (int d = 0; d < DF_HD; ++d) {
                    dot += sq[d] * __half2float(kp[d]);
                }
                sc = dot * scale;
            }
        }
        const float cm = df_block_max<DF_BLK>(sc, red);
        if (cm == -INFINITY) {
            continue;   // uniform across the block
        }
        const float m_new = fmaxf(m_run, cm);
        const float corr  = (m_run == -INFINITY) ? 0.f : expf(m_run - m_new);
        const float p     = (sc == -INFINITY) ? 0.f : expf(sc - m_new);
        s_lds[t] = p;
        const float cl = df_block_sum<DF_BLK>(p, red);   // also a barrier: s_lds is visible below
        l_run = l_run * corr + cl;
        m_run = m_new;
        if (t < DF_HD) {
            acc *= corr;
            const int jmax = min(DF_BLK, n_tot - c0);
            for (int jj = 0; jj < jmax; ++jj) {
                const float pj = s_lds[jj];
                if (pj == 0.f) {
                    continue;
                }
                const int ix = c0 + jj;
                const __half * vp;
                if (ix < n_ctx) {
                    const int cell = cells[b * cap + ix];
                    vp = vc + (size_t) cell * row_halves + kvh * DF_HD;
                } else {
                    const int j = b * W + (ix - n_ctx);
                    vp = vblk + (size_t) j * nkv * DF_HD + kvh * DF_HD;
                }
                acc += pj * __half2float(vp[t]);
            }
        }
        __syncthreads();   // s_lds is rewritten by the next chunk
    }

    if (t < DF_HD) {
        out[(size_t) r * nh * DF_HD + h * DF_HD + t] = (l_run > 0.f) ? acc / l_run : 0.f;
    }
}

// head: H = rms(x, output_norm) for every row; fpad[r] = rms(ring[ring_idx[block of r]], dflare_norm) (f_rnn per row)
// GQA-tiled block attention: one workgroup per (block b, kv head, key split). The W*g query rows that share the kv
// head stage K/V tiles of DF_AKT keys in LDS once (row pitch DF_HD + 2 halves: 65 words, conflict-free per key) and run
// an online softmax. Keys and masking are those of df_attn_k: committed cells (cells/cpos, per block) then the block's
// own W rows (non-causal), SWA test pq - kpos < n_swa. nsplit > 1: each split writes (m, l, acc) partials and
// df_attn2_comb_k merges them; nsplit == 1 writes out directly.
constexpr int DF_AKT  = 64;
constexpr int DF_AMAXR = 32;           // W * g rows per workgroup
constexpr int DF_AKP  = DF_HD + 2;
constexpr int DF_AMAXS = 8;            // key splits
constexpr int DF_AOWN = DF_AMAXR * DF_HD / DF_BLK;   // outputs per thread (16)

__global__ void __launch_bounds__(DF_BLK) df_attn2_k(const float * qr, const __half * kblk, const __half * vblk,
        const int32_t * pos, const __half * kc, const __half * vc, int64_t row_halves,
        const int32_t * cells, const int32_t * cpos, const int32_t * cnt, int cap, int is_swa, int n_swa,
        int W, int nh, int nkv, float scale, int nsplit, float * out, float * pm, float * pl, float * pacc) {
    __shared__ float  sq[DF_AMAXR][DF_HD];
    __shared__ __half sk[DF_AKT][DF_AKP];
    __shared__ __half sv[DF_AKT][DF_AKP];
    __shared__ float  sp[DF_AMAXR][DF_AKT];
    __shared__ int    skpos[DF_AKT];
    __shared__ float  sm[DF_AMAXR], sl[DF_AMAXR], scorr[DF_AMAXR];
    __shared__ int    spq[DF_AMAXR];

    const int b = blockIdx.x, kvh = blockIdx.y, sp_i = blockIdx.z, t = threadIdx.x;
    const int g = nh / nkv;
    const int R = W * g;                       // local row q = i * g + hh  ->  batch row b*W+i, head kvh*g+hh
    const int n_ctx = cnt[b];
    const int n_tot = n_ctx + W;
    const int per   = (n_tot + nsplit - 1) / nsplit;
    const int k_beg = sp_i * per;
    const int k_end = min(n_tot, k_beg + per);

    for (int e = t; e < R * DF_HD; e += DF_BLK) {
        const int q = e / DF_HD, d = e % DF_HD;
        const int i = q / g, hh = q % g;
        sq[q][d] = qr[(size_t) (b * W + i) * nh * DF_HD + (kvh * g + hh) * DF_HD + d];
    }
    if (t < R) {
        sm[t] = -INFINITY; sl[t] = 0.f;
        spq[t] = pos[b * W + t / g];
    }
    float acc[DF_AOWN];
#pragma unroll
    for (int j = 0; j < DF_AOWN; ++j) acc[j] = 0.f;
    __syncthreads();

    for (int c0 = k_beg; c0 < k_end; c0 += DF_AKT) {
        // stage K/V (coalesced along d, 2 halves per load)
        for (int e = t; e < DF_AKT * (DF_HD / 2); e += DF_BLK) {
            const int j = e / (DF_HD / 2), d2 = e % (DF_HD / 2);
            const int idx = c0 + j;
            __half2 kv2 = __float2half2_rn(0.f), vv2 = __float2half2_rn(0.f);
            if (idx < k_end) {
                const __half * kp; const __half * vp;
                if (idx < n_ctx) {
                    const size_t off = (size_t) cells[b * cap + idx] * row_halves + kvh * DF_HD;
                    kp = kc + off; vp = vc + off;
                } else {
                    const size_t off = (size_t) (b * W + (idx - n_ctx)) * nkv * DF_HD + kvh * DF_HD;
                    kp = kblk + off; vp = vblk + off;
                }
                kv2 = reinterpret_cast<const __half2 *>(kp)[d2];
                vv2 = reinterpret_cast<const __half2 *>(vp)[d2];
            }
            reinterpret_cast<__half2 *>(&sk[j][0])[d2] = kv2;
            reinterpret_cast<__half2 *>(&sv[j][0])[d2] = vv2;
        }
        if (t < DF_AKT) {
            const int idx = c0 + t;
            skpos[t] = idx >= k_end ? INT_MIN : idx < n_ctx ? cpos[b * cap + idx] : pos[b * W + (idx - n_ctx)];
        }
        __syncthreads();
        // scores
        for (int e = t; e < R * DF_AKT; e += DF_BLK) {
            const int q = e / DF_AKT, j = e % DF_AKT;
            const int kpos = skpos[j];
            float sc = -INFINITY;
            if (kpos != INT_MIN && (!is_swa || spq[q] - kpos < n_swa)) {
                float dot = 0.f;
                const __half2 * k2 = reinterpret_cast<const __half2 *>(&sk[j][0]);
#pragma unroll 8
                for (int d2 = 0; d2 < DF_HD / 2; ++d2) {
                    const float2 kf = __half22float2(k2[d2]);
                    dot += sq[q][2 * d2] * kf.x + sq[q][2 * d2 + 1] * kf.y;
                }
                sc = dot * scale;
            }
            sp[q][j] = sc;
        }
        __syncthreads();
        // online softmax per row
        if (t < R) {
            float mx = sm[t];
            for (int j = 0; j < DF_AKT; ++j) mx = fmaxf(mx, sp[t][j]);
            float corr = 1.f, sum = 0.f;
            if (mx != -INFINITY) {
                corr = sm[t] == -INFINITY ? 0.f : expf(sm[t] - mx);
                for (int j = 0; j < DF_AKT; ++j) {
                    const float p = sp[t][j] == -INFINITY ? 0.f : expf(sp[t][j] - mx);
                    sp[t][j] = p; sum += p;
                }
                sm[t] = mx;
            } else {
                for (int j = 0; j < DF_AKT; ++j) sp[t][j] = 0.f;
            }
            sl[t] = sl[t] * corr + sum;
            scorr[t] = corr;
        }
        __syncthreads();
        // P.V
#pragma unroll
        for (int jj = 0; jj < DF_AOWN; ++jj) {
            const int o = t + jj * DF_BLK;
            if (o < R * DF_HD) {
                const int q = o / DF_HD, d = o % DF_HD;
                float a2 = acc[jj] * scorr[q];
                for (int j = 0; j < DF_AKT; ++j) a2 += sp[q][j] * __half2float(sv[j][d]);
                acc[jj] = a2;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int jj = 0; jj < DF_AOWN; ++jj) {
        const int o = t + jj * DF_BLK;
        if (o < R * DF_HD) {
            const int q = o / DF_HD, d = o % DF_HD;
            const int i = q / g, hh = q % g;
            const size_t orow = (size_t) (b * W + i) * nh + kvh * g + hh;   // global (row, head)
            if (nsplit == 1) {
                out[orow * DF_HD + d] = sl[q] > 0.f ? acc[jj] / sl[q] : 0.f;
            } else {
                pacc[(orow * nsplit + sp_i) * DF_HD + d] = acc[jj];
                if (d == 0) { pm[orow * nsplit + sp_i] = sm[q]; pl[orow * nsplit + sp_i] = sl[q]; }
            }
        }
    }
}

// merge of the key-split partials: one workgroup per (batch row, head), DF_HD threads
__global__ void __launch_bounds__(DF_HD) df_attn2_comb_k(int nsplit, const float * pm, const float * pl,
        const float * pacc, float * out) {
    const size_t orow = blockIdx.x;
    const int d = threadIdx.x;
    float mx = -INFINITY;
    for (int s2 = 0; s2 < nsplit; ++s2) mx = fmaxf(mx, pm[orow * nsplit + s2]);
    float l = 0.f, a = 0.f;
    if (mx != -INFINITY) {
        for (int s2 = 0; s2 < nsplit; ++s2) {
            const float m = pm[orow * nsplit + s2];
            if (m == -INFINITY) continue;
            const float w = expf(m - mx);
            l += w * pl[orow * nsplit + s2];
            a += w * pacc[(orow * nsplit + s2) * DF_HD + d];
        }
    }
    out[orow * DF_HD + d] = l > 0.f ? a / l : 0.f;
}

__global__ void __launch_bounds__(DF_BLK) df_head_k(const float * xres, const float * onorm, const float * ring,
        const int32_t * ring_idx, const float * dflare, int W, int E, float eps, float * H, float * fpad) {
    __shared__ float red[DF_BLK];
    const int r = blockIdx.x, t = threadIdx.x;
    const int b = r / W;
    const float * xr = xres + (size_t) r * E;
    float ss = 0.f;
    for (int e = t; e < E; e += DF_BLK) {
        ss += xr[e] * xr[e];
    }
    ss = df_block_sum<DF_BLK>(ss, red);
    const float sc = rsqrtf(ss / (float) E + eps);
    for (int e = t; e < E; e += DF_BLK) {
        H[(size_t) r * E + e] = xr[e] * sc * onorm[e];
    }
    const float * fr = ring + (size_t) ring_idx[b] * E;
    float s2 = 0.f;
    for (int e = t; e < E; e += DF_BLK) {
        s2 += fr[e] * fr[e];
    }
    s2 = df_block_sum<DF_BLK>(s2, red);
    const float sc2 = rsqrtf(s2 / (float) E + eps);
    for (int e = t; e < E; e += DF_BLK) {
        fpad[(size_t) r * E + e] = fr[e] * sc2 * dflare[e];
    }
}

__global__ void df_silu_mul_k(const float * g, const float * u, float * h, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float x = g[i];
        h[i] = x / (1.0f + expf(-x)) * u[i];
    }
}

// gate/state/latent for block b at position i (thread k = 0..R-1):
//   pre = joint(b) + bias + PH[row] + PF[row];  gate = sigmoid(pre[0:R]), cand = tanh(pre[R:2R]), latent = tanh(pre[2R:3R])
//   state' = cand + gate * (state - cand)
__global__ void __launch_bounds__(DF_BLK) df_gate_k(const float * J, const float * jb, const float * PH, const float * PF,
        float * z2, float * lat, int W, int i, int R) {
    const int b = blockIdx.x, t = threadIdx.x;
    const int r = b * W + i;
    const float * Jb = J + (size_t) b * DF_JOUT;
    const float * Hr = PH + (size_t) r * DF_JOUT;
    const float * Fr = PF + (size_t) r * DF_JOUT;
    const float pg = Jb[t]         + jb[t]         + Hr[t]         + Fr[t];
    const float pc = Jb[R + t]     + jb[R + t]     + Hr[R + t]     + Fr[R + t];
    const float po = Jb[2 * R + t] + jb[2 * R + t] + Hr[2 * R + t] + Fr[2 * R + t];
    const float gate = 1.0f / (1.0f + expf(-pg));
    const float cand = tanhf(pc);
    float * zb = z2 + (size_t) b * 2 * R;
    const float s_old = zb[t];
    zb[t] = cand + gate * (s_old - cand);
    lat[(size_t) b * R + t] = tanhf(po);
}

// argmax over the shortlist of softcap(base[r] + bias[b] + fold_b) for block b at position i (r = b*W + i). Lowest
// index on ties (ggml_argmax). Writes the real token id to out_ids[r], the top1-top2 gap to out_margin[r], and for the
// next position the markov prev part of z2 (w1[real id]).
__global__ void __launch_bounds__(1024) df_argmax_k(const float * base, const float * bias, const float * fb,
        const int32_t * sl_ids, const void * w1, int W, int i, int R, int N, float cap, float * z2,
        int32_t * out_ids, float * out_margin) {
    __shared__ float sv1[1024];
    __shared__ float sv2[1024];
    __shared__ int   si1[1024];
    __shared__ int   s_real;
    const int b = blockIdx.x, t = threadIdx.x;
    const int r = b * W + i;

    float v1 = -INFINITY, v2 = -INFINITY;
    int   i1 = INT_MAX;
    for (int v = t; v < N; v += 1024) {
        float z = base[(size_t) r * N + v] + bias[(size_t) b * N + v] + fb[v];
        if (cap > 0.0f) {
            z = tanhf(z * (1.0f / cap)) * cap;
        }
        if (z > v1) {
            v2 = v1; v1 = z; i1 = v;
        } else if (z > v2) {
            v2 = z;
        }
    }
    sv1[t] = v1; sv2[t] = v2; si1[t] = i1;
    __syncthreads();
    for (int s = 512; s > 0; s >>= 1) {
        if (t < s) {
            const float a1 = sv1[t], a2 = sv2[t];
            const int   ai = si1[t];
            const float b1 = sv1[t + s], b2 = sv2[t + s];
            const int   bi = si1[t + s];
            if (b1 > a1 || (b1 == a1 && bi < ai)) {
                sv2[t] = fmaxf(a1, b2);
                sv1[t] = b1;
                si1[t] = bi;
            } else {
                sv2[t] = fmaxf(a2, b1);
            }
        }
        __syncthreads();
    }
    if (t == 0) {
        s_real = sl_ids[si1[0]];
        out_ids[r]     = s_real;
        out_margin[r]  = sv1[0] - sv2[0];
    }
    __syncthreads();
    if (i + 1 < W) {
        const uint16_t * w1r = (const uint16_t *) w1 + (size_t) s_real * R;
        float * zb = z2 + (size_t) b * 2 * R;
        for (int k = t; k < R; k += 1024) {
            zb[R + k] = df_bf16(w1r[k]);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// host side
// ---------------------------------------------------------------------------------------------------------------------

struct DfState {
    bool       ready = false;
    hipStream_t st   = nullptr;
    int E = 0, ff = 0, N = 0, R = 0, QD = 0, KD = 0;
    int cap = 0;
    // scratch
    float * xres = nullptr, * xn = nullptr, * qb = nullptr, * kb = nullptr, * vb = nullptr, * qr = nullptr;
    float * att_pm = nullptr, * att_pl = nullptr, * att_pacc = nullptr;
    float * ao = nullptr, * yo = nullptr, * g = nullptr, * u = nullptr, * hh = nullptr;
    float * H = nullptr, * fpad = nullptr, * base = nullptr, * PH = nullptr, * PF = nullptr;
    float * z2 = nullptr, * J = nullptr, * lat = nullptr, * bias = nullptr, * margin = nullptr;
    __half * kblk = nullptr, * vblk = nullptr;
    float * d_tok_rows = nullptr;
    float * d_tok_norm = nullptr;
    bool    tok_norm_up = false;
    int32_t * d_anchor = nullptr, * d_pos = nullptr, * d_ring = nullptr, * d_out = nullptr;
    int32_t * d_cell[2] = { nullptr, nullptr }, * d_cpos[2] = { nullptr, nullptr }, * d_cnt[2] = { nullptr, nullptr };
    // joint repack: W_sw [768][2R], W_h [768][E], W_f [768][E] (bf16), from joint_w [768][2R+2E]
    void * W_sw = nullptr, * W_h = nullptr, * W_f = nullptr;
    const void * joint_src = nullptr;
};

static DfState g_df;

static bool df_check(hipError_t e, const char * what) {
    if (e != hipSuccess) {
        fprintf(stderr, "dspark-fast: %s failed: %s\n", what, hipGetErrorString(e));
        return false;
    }
    return true;
}

template <class T>
static bool df_malloc(T ** p, size_t n, const char * what) {
    return df_check(hipMalloc((void **) p, n * sizeof(T)), what);
}

static bool df_alloc(const dspark_fast_args * a) {
    DfState & s = g_df;
    const int T = DSPARK_FAST_MAX_T;
    const int E = a->E, ff = a->ff, N = a->N, R = a->R;
    const int QD = a->nh * a->hd, KD = a->nkv * a->hd;
    if (!s.ready) {
        if (!df_check(hipStreamCreateWithFlags(&s.st, hipStreamNonBlocking), "stream create")) {
            return false;
        }
        s.E = E; s.ff = ff; s.N = N; s.R = R; s.QD = QD; s.KD = KD;
        bool ok = true;
        ok = ok && df_malloc(&s.xres, (size_t) T * E, "xres");
        ok = ok && df_malloc(&s.xn, (size_t) T * E, "xn");
        ok = ok && df_malloc(&s.qb, (size_t) T * QD, "qb");
        ok = ok && df_malloc(&s.kb, (size_t) T * KD, "kb");
        ok = ok && df_malloc(&s.vb, (size_t) T * KD, "vb");
        ok = ok && df_malloc(&s.qr, (size_t) T * QD, "qr");
        ok = ok && df_malloc(&s.ao, (size_t) T * QD, "ao");
        ok = ok && df_malloc(&s.att_pm, (size_t) T * a->nh * DF_AMAXS, "att pm");
        ok = ok && df_malloc(&s.att_pl, (size_t) T * a->nh * DF_AMAXS, "att pl");
        ok = ok && df_malloc(&s.att_pacc, (size_t) T * a->nh * DF_AMAXS * DF_HD, "att pacc");
        ok = ok && df_malloc(&s.yo, (size_t) T * E, "yo");
        ok = ok && df_malloc(&s.g, (size_t) T * ff, "g");
        ok = ok && df_malloc(&s.u, (size_t) T * ff, "u");
        ok = ok && df_malloc(&s.hh, (size_t) T * ff, "hh");
        ok = ok && df_malloc(&s.H, (size_t) T * E, "H");
        ok = ok && df_malloc(&s.fpad, (size_t) T * E, "fpad");
        ok = ok && df_malloc(&s.base, (size_t) T * N, "base");
        ok = ok && df_malloc(&s.PH, (size_t) T * DF_JOUT, "PH");
        ok = ok && df_malloc(&s.PF, (size_t) T * DF_JOUT, "PF");
        ok = ok && df_malloc(&s.z2, (size_t) T * 2 * R, "z2");
        ok = ok && df_malloc(&s.J, (size_t) T * DF_JOUT, "J");
        ok = ok && df_malloc(&s.lat, (size_t) T * R, "lat");
        ok = ok && df_malloc(&s.bias, (size_t) T * N, "bias");
        ok = ok && df_malloc(&s.margin, (size_t) T, "margin");
        ok = ok && df_malloc(&s.kblk, (size_t) T * KD, "kblk");
        ok = ok && df_malloc(&s.vblk, (size_t) T * KD, "vblk");
        ok = ok && df_malloc(&s.d_anchor, (size_t) T, "anchor");
        ok = ok && df_malloc(&s.d_tok_rows, (size_t) T * E, "tok rows");
        ok = ok && df_malloc(&s.d_tok_norm, (size_t) E, "tok norm");
        ok = ok && df_malloc(&s.d_pos, (size_t) T, "pos");
        ok = ok && df_malloc(&s.d_ring, (size_t) T, "ring idx");
        ok = ok && df_malloc(&s.d_out, (size_t) T, "out ids");
        ok = ok && df_check(hipMalloc(&s.W_sw, (size_t) DF_JOUT * 2 * R * 2), "W_sw");
        ok = ok && df_check(hipMalloc(&s.W_h, (size_t) DF_JOUT * E * 2), "W_h");
        ok = ok && df_check(hipMalloc(&s.W_f, (size_t) DF_JOUT * E * 2), "W_f");
        if (!ok) {
            return false;
        }
        s.ready = true;
    }
    if (s.E != E || s.ff != ff || s.N != N || s.R != R || s.QD != QD || s.KD != KD) {
        fprintf(stderr, "dspark-fast: shape changed after init (E %d->%d, ff %d->%d, N %d->%d)\n",
                s.E, E, s.ff, ff, s.N, N);
        return false;
    }
    // per-kind cell lists, grown on demand
    if (a->cap > s.cap) {
        // geometric growth: the packed stride grows with the context, a realloc (hipFree syncs) per step would cost
        const int ncap = std::max(a->cap, std::max(2 * s.cap, 1024));
        for (int k = 0; k < 2; ++k) {
            if (s.d_cell[k])  { hipFree(s.d_cell[k]); }
            if (s.d_cpos[k])  { hipFree(s.d_cpos[k]); }
            if (s.d_cnt[k])   { hipFree(s.d_cnt[k]); }
            s.d_cell[k] = nullptr; s.d_cpos[k] = nullptr; s.d_cnt[k] = nullptr;
            if (!df_malloc(&s.d_cell[k], (size_t) T * ncap, "cells") ||
                !df_malloc(&s.d_cpos[k], (size_t) T * ncap, "cell pos") ||
                !df_malloc(&s.d_cnt[k], (size_t) T, "cell n")) {
                return false;
            }
        }
        s.cap = ncap;
    }
    return true;
}

static bool df_repack_joint(const dspark_fast_args * a) {
    DfState & s = g_df;
    if (s.joint_src == a->joint_w) {
        return true;
    }
    const int R2 = 2 * a->R;             // [state ; w1p]
    const size_t src_pitch = (size_t) (R2 + 2 * a->E) * 2;   // bytes per joint row
    const uint8_t * src = (const uint8_t *) a->joint_w;
    bool ok = true;
    ok = ok && df_check(hipMemcpy2DAsync(s.W_sw, (size_t) R2 * 2, src, src_pitch, (size_t) R2 * 2,
                                         DF_JOUT, hipMemcpyDeviceToDevice, s.st), "repack W_sw");
    ok = ok && df_check(hipMemcpy2DAsync(s.W_h, (size_t) a->E * 2, src + (size_t) R2 * 2, src_pitch,
                                         (size_t) a->E * 2, DF_JOUT, hipMemcpyDeviceToDevice, s.st), "repack W_h");
    ok = ok && df_check(hipMemcpy2DAsync(s.W_f, (size_t) a->E * 2, src + (size_t) (R2 + a->E) * 2, src_pitch,
                                         (size_t) a->E * 2, DF_JOUT, hipMemcpyDeviceToDevice, s.st), "repack W_f");
    if (ok) {
        s.joint_src = a->joint_w;
    }
    return ok;
}

static bool df_gemv(const ikf_seg * segs, int n, int T) {
    return ikf_gemv_multi(segs, n, T, g_df.st);
}

// DSPARK_FAST_ML8=1: drafter GEMV weights (layers, joint, fold) as engine ML8 (IKF_W_ML8: e4m3 + fp16 per-32 scale,
// numerics of quantize_row_ml8_fp8_ref) device copies, made once from the BF16 weight on first use (memoized by
// pointer). DSPARK_FAST_HEAD_ML8=1: the same for the shortlist head (target lm_head rows). Halves the drafter's
// weight bytes; changes draft logits only (the target verifies every token).
static bool df_env(const char * n) { const char * e = getenv(n); return e && atoi(e) != 0; }
static bool df_ml8_on()      { static const bool v = df_env("DSPARK_FAST_ML8");      return v; }
static bool df_head_ml8_on() { static const bool v = df_env("DSPARK_FAST_HEAD_ML8"); return v; }

struct DfMl8Copy { const void * src; void * dst; };
static DfMl8Copy g_ml8[64];
static int       g_n_ml8 = 0;

static const void * df_ml8_of(const void * W, int rows, int K, hipStream_t st) {
    for (int i = 0; i < g_n_ml8; ++i) if (g_ml8[i].src == W) return g_ml8[i].dst;
    if (g_n_ml8 >= 64 || K % 32 != 0) return nullptr;
    void * dst = nullptr;
    if (hipMalloc(&dst, (size_t) rows * K + (size_t) rows * (K / 32) * 2) != hipSuccess) return nullptr;
    if (!ikf_ml8_quantize_bf16(W, rows, K, dst, st)) { hipFree(dst); return nullptr; }
    g_ml8[g_n_ml8++] = { W, dst };
    return dst;
}

static ikf_seg df_seg(const void * W, int rows, int K, const float * x, int x_ld, float * y, int y_ld, int acc,
                      bool ml8 = false, hipStream_t st = nullptr) {
    ikf_seg s;
    s.W = W; s.wtype = IKF_W_BF16; s.rows = rows; s.K = K;
    if (ml8) {
        if (const void * q = df_ml8_of(W, rows, K, st)) { s.W = q; s.wtype = IKF_W_ML8; }
    }
    s.x = x; s.x_ld = x_ld; s.y = y; s.y_ld = y_ld; s.accumulate = acc;
    return s;
}

} // namespace

extern "C" int dspark_fast_run(const dspark_fast_args * a) {
    DfState & s = g_df;
    if (a == nullptr || a->n_blk <= 0 || a->W < 1 || a->n_blk * a->W > DF_T || a->n_layer <= 0 ||
            a->n_layer > DSPARK_FAST_MAX_LAYERS || a->hd != DF_HD || a->R != 256 || a->E <= 0 || a->N <= 0) {
        return -1;
    }
    if (!df_alloc(a) || !df_repack_joint(a)) {
        return -2;
    }
    const int T  = a->n_blk * a->W;
    const int W  = a->W;
    const int E  = a->E, R = a->R, ff = a->ff, N = a->N, nh = a->nh, nkv = a->nkv;
    const int n_blk = a->n_blk;
    hipStream_t st = s.st;
    bool ok = true;

    // per-step uploads (pageable host memory: staged, complete before the first launch)
    ok = ok && df_check(hipMemcpyAsync(s.d_anchor, a->h_anchor, sizeof(int32_t) * n_blk, hipMemcpyHostToDevice, st), "up anchor");
    if (a->h_tok_norm && !s.tok_norm_up) {
        ok = ok && df_check(hipMemcpyAsync(s.d_tok_norm, a->h_tok_norm, sizeof(float) * (size_t) a->E, hipMemcpyHostToDevice, st), "up tok norm");
        s.tok_norm_up = ok;
    }
    if (a->h_tok_rows) {
        ok = ok && df_check(hipMemcpyAsync(s.d_tok_rows, a->h_tok_rows, sizeof(float) * (size_t) n_blk * a->E, hipMemcpyHostToDevice, st), "up tok rows");
    }
    ok = ok && df_check(hipMemcpyAsync(s.d_pos, a->h_pos, sizeof(int32_t) * T, hipMemcpyHostToDevice, st), "up pos");
    ok = ok && df_check(hipMemcpyAsync(s.d_ring, a->h_ring_idx, sizeof(int32_t) * n_blk, hipMemcpyHostToDevice, st), "up ring");
    for (int k = 0; k < 2; ++k) {
        ok = ok && df_check(hipMemcpyAsync(s.d_cell[k], a->h_cell[k], sizeof(int32_t) * n_blk * a->cap, hipMemcpyHostToDevice, st), "up cells");
        ok = ok && df_check(hipMemcpyAsync(s.d_cpos[k], a->h_cellpos[k], sizeof(int32_t) * n_blk * a->cap, hipMemcpyHostToDevice, st), "up cell pos");
        ok = ok && df_check(hipMemcpyAsync(s.d_cnt[k], a->h_cell_n[k], sizeof(int32_t) * n_blk, hipMemcpyHostToDevice, st), "up cell n");
    }
    if (!ok) {
        return -3;
    }

    // embed (+ norm of layer 0)
    df_embed_k<<<T, DF_BLK, 0, st>>>(s.d_anchor, a->tok_embd, a->tok_embd_f32, a->h_tok_rows ? s.d_tok_rows : nullptr, a->h_tok_norm ? s.d_tok_norm : a->tok_norm, a->mask_embd,
            (const float *) a->layer[0].attn_norm, a->markov_w1, s.xres, s.xn, s.z2, W, E, R, a->eps);
    if (!df_check(hipGetLastError(), "embed")) {
        return -4;
    }

    const float base = a->rope_base;
    const float scale = a->kq_scale;
    for (int l = 0; l < a->n_layer; ++l) {
        const dspark_fast_layer & L = a->layer[l];
        const int kind = L.is_swa ? 1 : 0;
        // qkv (xn is the attention-normed input of this layer)
        ikf_seg qkv[3] = {
            df_seg(L.wq, nh * a->hd, E, s.xn, E, s.qb, nh * a->hd, 0, df_ml8_on(), st),
            df_seg(L.wk, nkv * a->hd, E, s.xn, E, s.kb, nkv * a->hd, 0, df_ml8_on(), st),
            df_seg(L.wv, nkv * a->hd, E, s.xn, E, s.vb, nkv * a->hd, 0, df_ml8_on(), st),
        };
        if (!df_gemv(qkv, 3, T)) { return -5; }
        df_qkv_prep2_k<<<dim3(T, nh + nkv), DF_HD, 0, st>>>(s.qb, s.kb, s.vb, (const float *) L.q_norm, (const float *) L.k_norm,
                s.d_pos, nh, nkv, a->eps, base, s.qr, s.kblk, s.vblk);
        static const bool attn_old = [] { const char * e = getenv("DSPARK_FAST_ATTN_OLD"); return e && atoi(e) != 0; }();
        if (!attn_old && W * (nh / nkv) <= DF_AMAXR && nh % nkv == 0) {
            int nt_max = 0;
            for (int b = 0; b < n_blk; ++b) nt_max = nt_max > a->h_cell_n[kind][b] ? nt_max : a->h_cell_n[kind][b];
            nt_max += W;
            int nsplit = (nt_max + 511) / 512;           // >= 512 keys per split; 1 split at short context
            nsplit = nsplit < 1 ? 1 : nsplit > DF_AMAXS ? DF_AMAXS : nsplit;
            df_attn2_k<<<dim3(n_blk, nkv, nsplit), DF_BLK, 0, st>>>(s.qr, s.kblk, s.vblk, s.d_pos,
                    (const __half *) L.k_cache, (const __half *) L.v_cache, L.cache_row_halves, s.d_cell[kind],
                    s.d_cpos[kind], s.d_cnt[kind], a->cap, L.is_swa, a->n_swa, W, nh, nkv, scale, nsplit, s.ao,
                    s.att_pm, s.att_pl, s.att_pacc);
            if (nsplit > 1) {
                df_attn2_comb_k<<<T * nh, DF_HD, 0, st>>>(nsplit, s.att_pm, s.att_pl, s.att_pacc, s.ao);
            }
        } else {
            df_attn_k<<<dim3(T, nh), DF_BLK, 0, st>>>(s.qr, s.kblk, s.vblk, s.d_pos, (const __half *) L.k_cache,
                    (const __half *) L.v_cache, L.cache_row_halves, s.d_cell[kind], s.d_cpos[kind], s.d_cnt[kind],
                    a->cap, L.is_swa, a->n_swa, W, nh, nkv, scale, s.ao);
        }
        // wo, residual into xres
        ikf_seg wo = df_seg(L.wo, E, nh * a->hd, s.ao, nh * a->hd, s.xres, E, 1, df_ml8_on(), st);
        if (!df_gemv(&wo, 1, T)) { return -6; }
        // ffn
        df_rms_k<<<T, DF_BLK, 0, st>>>(s.xres, (const float *) L.ffn_norm, s.xn, E, a->eps);
        ikf_seg gu[2] = {
            df_seg(L.ffn_gate, ff, E, s.xn, E, s.g, ff, 0, df_ml8_on(), st),
            df_seg(L.ffn_up,   ff, E, s.xn, E, s.u, ff, 0, df_ml8_on(), st),
        };
        if (!df_gemv(gu, 2, T)) { return -7; }
        df_silu_mul_k<<<(unsigned) (((int64_t) T * ff + DF_BLK - 1) / DF_BLK), DF_BLK, 0, st>>>(s.g, s.u, s.hh, (int64_t) T * ff);
        ikf_seg dn = df_seg(L.ffn_down, E, ff, s.hh, ff, s.xres, E, 1, df_ml8_on(), st);
        if (!df_gemv(&dn, 1, T)) { return -8; }
        if (l + 1 < a->n_layer) {
            df_rms_k<<<T, DF_BLK, 0, st>>>(s.xres, (const float *) a->layer[l + 1].attn_norm, s.xn, E, a->eps);
        }
    }

    // head: H (final norm), f_rnn per row, and the three projections in one launch
    df_head_k<<<T, DF_BLK, 0, st>>>(s.xres, a->output_norm, a->ring, s.d_ring, a->dflare_norm, W, E, a->eps, s.H, s.fpad);
    ikf_seg head[3] = {
        df_seg(a->sl_out_w, N, E, s.H, E, s.base, N, 0, df_head_ml8_on(), st),
        df_seg(s.W_h, DF_JOUT, E, s.H, E, s.PH, DF_JOUT, 0, df_ml8_on(), st),
        df_seg(s.W_f, DF_JOUT, E, s.fpad, E, s.PF, DF_JOUT, 0, df_ml8_on(), st),
    };
    if (!df_gemv(head, 3, T)) { return -9; }

    // markov chain, positions 1..W-1 (sequential)
    const float cap = a->softcap;
    for (int i = 1; i < W; ++i) {
        ikf_seg jo = df_seg(s.W_sw, DF_JOUT, 2 * R, s.z2, 2 * R, s.J, DF_JOUT, 0, df_ml8_on(), st);
        if (!df_gemv(&jo, 1, n_blk)) { return -10; }
        df_gate_k<<<n_blk, DF_BLK, 0, st>>>(s.J, a->joint_b, s.PH, s.PF, s.z2, s.lat, W, i, R);
        ikf_seg fo = df_seg(a->sl_fold_w, N, R, s.lat, R, s.bias, N, 0, df_ml8_on(), st);
        if (!df_gemv(&fo, 1, n_blk)) { return -11; }
        df_argmax_k<<<n_blk, 1024, 0, st>>>(s.base, s.bias, a->sl_fold_b, a->sl_ids, a->markov_w1, W, i, R, N, cap,
                s.z2, s.d_out, s.margin);
    }

    // results back
    ok = ok && df_check(hipMemcpyAsync(a->h_out_ids, s.d_out, sizeof(int32_t) * T, hipMemcpyDeviceToHost, st), "down ids");
    ok = ok && df_check(hipMemcpyAsync(a->h_out_margin, s.margin, sizeof(float) * T, hipMemcpyDeviceToHost, st), "down margin");
    ok = ok && df_check(hipStreamSynchronize(st), "sync");
    return ok ? 0 : -12;
}

// ---- DSPARK_FAST_INJ ------------------------------------------------------------------------------------------
namespace {

struct InjLayerPtrs { const float * dflare[DSPARK_FAST_MAX_LAYERS]; };

__device__ __forceinline__ void inj_err_max(unsigned int * slot, float v) {
    if (v > 0.f) atomicMax(slot, __float_as_uint(v));   // non-negative floats order as their bit patterns
}

// one workgroup per (token, mix row): alpha = softmax(fuse_w[row]) (warp-butterfly sum order of ggml soft_max_f32 at
// 32 threads), m = sequential sum of alpha * tap (separate rounded mul and add, as the ggml mul/add chain).
// rows < L: c = rms(m) * dflare_norm (rms, then the weight, as build_norm). row == L: m -> f_rnn ring row.
__global__ void __launch_bounds__(DF_BLK) inj_mix_k(const float * taps, int64_t taps_ld, const int32_t * rows,
        const float * fuse_w, int n_taps, int L, int E, float eps, InjLayerPtrs lp, float * c, float * ring,
        const int64_t * ring_idx, int check, unsigned int * err) {
    __shared__ float red[DF_BLK];
    const int t = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
    float al[8];
    {
        float v[8], mx = -INFINITY;
        for (int k = 0; k < n_taps; ++k) { v[k] = fuse_w[row * n_taps + k]; mx = fmaxf(mx, v[k]); }
        float w[32];
        #pragma unroll
        for (int l = 0; l < 32; ++l) w[l] = l < n_taps ? expf(v[l < 8 ? l : 0] - mx) : 0.f;
        float e[8];
        for (int k = 0; k < n_taps; ++k) e[k] = w[k];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float nw[32];
            #pragma unroll
            for (int l = 0; l < 32; ++l) nw[l] = __fadd_rn(w[l], w[l ^ off]);
            #pragma unroll
            for (int l = 0; l < 32; ++l) w[l] = nw[l];
        }
        const float inv = 1.0f / w[0];
        for (int k = 0; k < n_taps; ++k) al[k] = __fmul_rn(e[k], inv);
    }
    const float * tr = taps + (size_t) rows[t] * taps_ld;
    float * cr = c + ((size_t) row * DSPARK_INJ_MAX_T + t) * E;
    float ss = 0.f;
    for (int i = tid; i < E; i += DF_BLK) {
        float m = __fmul_rn(tr[i], al[0]);
        for (int k = 1; k < n_taps; ++k) m = __fadd_rn(m, __fmul_rn(tr[(size_t) k * E + i], al[k]));
        if (row == L) {
            float * rp = ring + (size_t) ring_idx[t] * E + i;
            if (check) {
                const float d = fabsf(*rp - m);
                inj_err_max(&err[4], d);
                inj_err_max(&err[5], d / fmaxf(fabsf(m), 1e-3f));
            } else {
                *rp = m;
            }
        } else {
            cr[i] = m;
            ss += m * m;
        }
    }
    if (row == L) return;
    ss = df_block_sum<DF_BLK>(ss, red);
    const float sc = rsqrtf(ss / (float) E + eps);
    const float * w = lp.dflare[row];
    for (int i = tid; i < E; i += DF_BLK) cr[i] = cr[i] * sc * w[i];
}

// one workgroup (DF_HD threads) per (token, layer): per kv head K = rms(Kc) * k_norm, RoPE NEOX at pos (as
// df_qkv_prep_k), V = Vc; both to f16 cache rows of the token's cell (or compared with them, check).
struct InjKvLayer { const float * k_norm[DSPARK_FAST_MAX_LAYERS]; __half * kc[DSPARK_FAST_MAX_LAYERS]; __half * vc[DSPARK_FAST_MAX_LAYERS];
                    int64_t rh[DSPARK_FAST_MAX_LAYERS]; int swa[DSPARK_FAST_MAX_LAYERS]; };
__global__ void __launch_bounds__(DF_HD) inj_kv_k(const float * kcur, const float * vcur, const int32_t * pos,
        const int32_t * cell0, const int32_t * cell1, int nkv, float eps, float base, InjKvLayer lk, int check,
        unsigned int * err) {
    __shared__ float sh[DF_HD];
    __shared__ float red[DF_HD];
    const int t = blockIdx.x, il = blockIdx.y, d = threadIdx.x;
    const int KD = nkv * DF_HD;
    const float p = (float) pos[t];
    const float th_scale = powf(base, -2.0f * (float) (d & 63) / (float) DF_HD);
    const int cell = lk.swa[il] ? cell1[t] : cell0[t];
    __half * kdst = lk.kc[il] + (size_t) cell * lk.rh[il];
    __half * vdst = lk.vc[il] + (size_t) cell * lk.rh[il];
    const float * kn = lk.k_norm[il];
    for (int h = 0; h < nkv; ++h) {
        const size_t off = ((size_t) il * DSPARK_INJ_MAX_T + t) * KD + h * DF_HD;
        const float val = kcur[off + d];
        const float ssq = df_block_sum<DF_HD>(val * val, red);
        sh[d] = val * rsqrtf(ssq / (float) DF_HD + eps) * kn[d];
        __syncthreads();
        if (d < 64) {
            const float th = p * th_scale;
            const float cs = cosf(th), sn = sinf(th);
            const float x0 = sh[d], x1 = sh[d + 64];
            const __half k0 = __float2half(x0 * cs - x1 * sn), k1 = __float2half(x0 * sn + x1 * cs);
            if (check) {
                const float a0 = __half2float(kdst[h * DF_HD + d]), a1 = __half2float(kdst[h * DF_HD + d + 64]);
                const float b0 = __half2float(k0), b1 = __half2float(k1);
                inj_err_max(&err[0], fmaxf(fabsf(a0 - b0), fabsf(a1 - b1)));
                inj_err_max(&err[1], fmaxf(fabsf(a0 - b0) / fmaxf(fabsf(b0), 1e-2f), fabsf(a1 - b1) / fmaxf(fabsf(b1), 1e-2f)));
            } else {
                kdst[h * DF_HD + d] = k0; kdst[h * DF_HD + d + 64] = k1;
            }
        }
        const __half v0 = __float2half(vcur[off + d]);
        if (check) {
            const float a = __half2float(vdst[h * DF_HD + d]), b = __half2float(v0);
            inj_err_max(&err[2], fabsf(a - b));
            inj_err_max(&err[3], fabsf(a - b) / fmaxf(fabsf(b), 1e-2f));
        } else {
            vdst[h * DF_HD + d] = v0;
        }
        __syncthreads();
    }
}

struct InjState {
    bool ready = false;
    hipStream_t st = nullptr;
    int E = 0, L = 0, KD = 0;
    float * c = nullptr, * kcur = nullptr, * vcur = nullptr;
    int32_t * d_rows = nullptr, * d_pos = nullptr, * d_cell[2] = { nullptr, nullptr };
    int64_t * d_ring = nullptr;
    unsigned int * d_err = nullptr;
};
InjState g_inj;

} // namespace

extern "C" int dspark_fast_inject_run(const dspark_fast_inj_args * a) {
    InjState & s = g_inj;
    if (a == nullptr || a->n <= 0 || a->n > DSPARK_INJ_MAX_T || a->hd != DF_HD || a->n_layer <= 0 ||
            a->n_layer > DSPARK_FAST_MAX_LAYERS || a->n_taps < 1 || a->n_taps > 8 || a->E <= 0) {
        return -1;
    }
    const int T = DSPARK_INJ_MAX_T, E = a->E, L = a->n_layer, KD = a->nkv * a->hd, n = a->n;
    if (!s.ready) {
        bool ok = df_check(hipStreamCreateWithFlags(&s.st, hipStreamNonBlocking), "inj stream");
        ok = ok && df_malloc(&s.c, (size_t) L * T * E, "inj c");
        ok = ok && df_malloc(&s.kcur, (size_t) L * T * KD, "inj k");
        ok = ok && df_malloc(&s.vcur, (size_t) L * T * KD, "inj v");
        ok = ok && df_malloc(&s.d_rows, (size_t) T, "inj rows");
        ok = ok && df_malloc(&s.d_pos, (size_t) T, "inj pos");
        ok = ok && df_malloc(&s.d_cell[0], (size_t) T, "inj cell0");
        ok = ok && df_malloc(&s.d_cell[1], (size_t) T, "inj cell1");
        ok = ok && df_malloc(&s.d_ring, (size_t) T, "inj ring");
        ok = ok && df_malloc(&s.d_err, (size_t) 8, "inj err");
        if (!ok) return -2;
        s.E = E; s.L = L; s.KD = KD; s.ready = true;
    }
    if (s.E != E || s.L != L || s.KD != KD) return -3;
    hipStream_t st = s.st;
    bool ok = true;
    ok = ok && df_check(hipMemcpyAsync(s.d_rows, a->h_rows, sizeof(int32_t) * n, hipMemcpyHostToDevice, st), "inj up rows");
    ok = ok && df_check(hipMemcpyAsync(s.d_pos, a->h_pos, sizeof(int32_t) * n, hipMemcpyHostToDevice, st), "inj up pos");
    ok = ok && df_check(hipMemcpyAsync(s.d_cell[0], a->h_cell[0], sizeof(int32_t) * n, hipMemcpyHostToDevice, st), "inj up cell0");
    ok = ok && df_check(hipMemcpyAsync(s.d_cell[1], a->h_cell[1], sizeof(int32_t) * n, hipMemcpyHostToDevice, st), "inj up cell1");
    ok = ok && df_check(hipMemcpyAsync(s.d_ring, a->h_ring_idx, sizeof(int64_t) * n, hipMemcpyHostToDevice, st), "inj up ring");
    if (a->check) ok = ok && df_check(hipMemsetAsync(s.d_err, 0, sizeof(unsigned int) * 8, st), "inj err clr");
    if (!ok) return -4;

    InjLayerPtrs lp{};
    InjKvLayer lk{};
    ikf_seg segs[2 * DSPARK_FAST_MAX_LAYERS];
    for (int il = 0; il < L; ++il) {
        const dspark_fast_inj_layer & ly = a->layer[il];
        lp.dflare[il] = ly.dflare_norm;
        lk.k_norm[il] = ly.k_norm;
        lk.kc[il] = (__half *) ly.k_cache;
        lk.vc[il] = (__half *) ly.v_cache;
        lk.rh[il] = ly.cache_row_halves;
        lk.swa[il] = ly.is_swa;
        const float * cx = s.c + (size_t) il * T * E;
        segs[2 * il]     = df_seg(ly.wk, KD, E, cx, E, s.kcur + (size_t) il * T * KD, KD, 0, df_ml8_on(), st);
        segs[2 * il + 1] = df_seg(ly.wv, KD, E, cx, E, s.vcur + (size_t) il * T * KD, KD, 0, df_ml8_on(), st);
    }
    inj_mix_k<<<dim3(n, L + 1), DF_BLK, 0, st>>>(a->taps, a->taps_ld, s.d_rows, a->fuse_w, a->n_taps, L, E, a->eps, lp,
            s.c, a->ring, s.d_ring, a->check, s.d_err);
    // ikf_gemv_multi takes at most IKF_MAX_SEG segments per launch
    for (int s0 = 0; s0 < 2 * L; s0 += IKF_MAX_SEG) {
        const int ns = 2 * L - s0 < IKF_MAX_SEG ? 2 * L - s0 : IKF_MAX_SEG;
        if (!ikf_gemv_multi(segs + s0, ns, n, st)) return -5;
    }
    inj_kv_k<<<dim3(n, L), DF_HD, 0, st>>>(s.kcur, s.vcur, s.d_pos, s.d_cell[0], s.d_cell[1], a->nkv, a->eps,
            a->rope_base, lk, a->check, s.d_err);
    unsigned int herr[8] = {};
    if (a->check) ok = ok && df_check(hipMemcpyAsync(herr, s.d_err, sizeof(herr), hipMemcpyDeviceToHost, st), "inj err down");
    ok = ok && df_check(hipGetLastError(), "inj launch");
    ok = ok && df_check(hipStreamSynchronize(st), "inj sync");
    if (!ok) return -6;
    if (a->check && a->h_err) {
        for (int i = 0; i < 6; ++i) { float f; memcpy(&f, &herr[i], 4); a->h_err[i] = f; }
    }
    return 0;
}

extern "C" void * dspark_fast_proc_address(const char * name) {
    if (name != nullptr && strcmp(name, "dspark_fast_run") == 0) {
        return (void *) &dspark_fast_run;
    }
    if (name != nullptr && strcmp(name, "dspark_fast_inject_run") == 0) {
        return (void *) &dspark_fast_inject_run;
    }
    return nullptr;
}
