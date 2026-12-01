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
#include <mutex>
#include <unordered_map>
#include <vector>

#include "dspark-fast.h"
#include "../aiter-integration/turbo_fp8_data/qwen35_4b_bs256_centroids.h"
#include "../inkling/inkling-fast.h"

// Device slot of the current device (rfp-prog.cu). The drafter keeps one state per device: its streams and
// buffers are device-bound, so a state made on one device must not be used on another.
extern "C" int rfp_dev_slot(void);
// split-K GEMV scratch API (rdna4-fast/rfp-gemv.cu)
extern "C" bool rfp_gemv_wm_scratch_new(void ** part, unsigned int ** ctr);
extern "C" void rfp_gemv_wm_scratch_use(void * part, unsigned int * ctr);
#define DF_DEV_SLOTS 16

// Drafter calls are serialized process-wide: the drafter state (DfState / InjState per device, the repack and ring buffers)
// is shared by every context of the process, and each call syncs its stream before it returns, so one call at a time is
// both safe and complete. The call's device gets its own split-K scratch (the engine's GEMVs use the module globals).
static std::mutex g_df_mtx;
static void * g_df_wm_part[DF_DEV_SLOTS];
static unsigned int * g_df_wm_ctr[DF_DEV_SLOTS];
// the token table (rdna4-fast/rfp-moe.cu): the drafter takes its mutex for the whole call and orders its stream after the
// device's last token event (arm, once its stream exists) and publishes its own end (destructor, after the call's sync)
extern "C" void rfp_tok_lock(void);
extern "C" void rfp_tok_unlock(void);
extern "C" void rfp_tok_wait_nolock(int dev, hipStream_t st);
extern "C" void rfp_tok_record_nolock(int dev, hipStream_t st);
struct DfCallGuard {
    std::unique_lock<std::mutex> lk;   // process-wide drafter serialization
    int dv_;
    hipStream_t st_ = nullptr;         // set by arm(): the token applies to this stream
    explicit DfCallGuard(int dv) : lk(g_df_mtx), dv_(dv) {
        if (!g_df_wm_part[dv] && !rfp_gemv_wm_scratch_new(&g_df_wm_part[dv], &g_df_wm_ctr[dv])) {
            fprintf(stderr, "dspark-fast: split-K scratch allocation failed on device %d: the engine's scratch is used\n", dv);
            g_df_wm_part[dv] = nullptr;
            g_df_wm_ctr[dv] = nullptr;
        }
        rfp_gemv_wm_scratch_use(g_df_wm_part[dv], g_df_wm_ctr[dv]);
        rfp_tok_lock();
    }
    void arm(hipStream_t st) {
        st_ = st;
        rfp_tok_wait_nolock(dv_, st);
    }
    ~DfCallGuard() {
        rfp_gemv_wm_scratch_use(nullptr, nullptr);
        if (st_) rfp_tok_record_nolock(dv_, st_);
        rfp_tok_unlock();
    }
};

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
// ---- DSPARK_FAST_KV_ML8: ml8_4 shadow of the f16 drafter cache (kv_sc 2 layout of the target engine: per 256 values =
// 2 heads, fp16 scale per head at [2 gr], 4-bit indices at 4 + 64 gr (element 2m low nibble, 2m+1 high), sign bits at
// 132 + 16 gr (bit i of byte b = element 8 b + i); canonical e4m3 LUT). Same quantizer arithmetic as ikf_fq_group128.
constexpr int DF_Q_BLK = 164;
__device__ __forceinline__ float df_e4m3(uint8_t b) { return __builtin_amdgcn_cvt_f32_fp8((int) b, 0); }

// ---- ml8_4_kv cache (GGML_TYPE_TURBO4_FP8_BS256, set-rows.cu): 162 B per 256 values = 2 heads. Bytes [0,1] fp16 scale
// (whole block), [2,130) 4-bit indices (element 2p low nibble, 2p+1 high, byte 2 + p), [130,162) sign bits (element j
// negative = bit j % 8 of byte 130 + j / 8). Head kvh is block kvh >> 1, half gr = kvh & 1 (elements gr * 128 + d).
constexpr int DF_ML8_BLK = 162;
// E4M3 byte decode, same formula as fp8_e4m3_byte_to_fp32_dev in set-rows.cu
__device__ __forceinline__ float df_fp8_e4m3_dec(uint8_t b) {
    const int sgn = (b >> 7) & 1, e = (b >> 3) & 0xF, m = b & 0x7;
    const float v = (e == 0) ? (1.0f / 64.0f) * (m / 8.0f) : __builtin_amdgcn_ldexp(1.0f + m / 8.0f, e - 7);
    return sgn ? -v : v;
}
// elements 2 d2, 2 d2 + 1 of head kvh of an ml8_4_kv cache row (row = cell base, row bytes already added)
__device__ __forceinline__ __half2 df_ml8_pair(const uint8_t * row, int kvh, int d2, const float * lut) {
    const uint8_t * blk = row + (size_t) (kvh >> 1) * DF_ML8_BLK;
    const int gr = kvh & 1;
    const uint16_t hb = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
    __half sh;
    __builtin_memcpy(&sh, &hb, sizeof(uint16_t));
    const float sc = __half2float(sh);
    const uint8_t ib = blk[2 + 64 * gr + d2];
    const uint8_t sb = blk[130 + 16 * gr + (d2 >> 2)];
    const int b0 = (2 * d2) & 7;
    float x0 = lut[ib & 15] * sc, x1 = lut[ib >> 4] * sc;
    if ((sb >> b0) & 1) x0 = -x0;
    if ((sb >> (b0 + 1)) & 1) x1 = -x1;
    return __floats2half2_rn(x0, x1);
}

// grid (n_dirty, 2 = K/V), 256 threads: wave w quantizes head h = w, w + 8, ... of the cell's row
__global__ void __launch_bounds__(256) df_kvq_k(const __half * kc, const __half * vc, int64_t row_halves, int nkv,
        const int32_t * dirty, uint8_t * kq, uint8_t * vq, const uint8_t * lut_bytes) {
    const int cell = dirty[blockIdx.x];
    const bool isv = blockIdx.y == 1;
    const __half * src = (isv ? vc : kc) + (size_t) cell * row_halves;
    uint8_t * dst = (isv ? vq : kq) + (size_t) cell * (size_t) (nkv / 2) * DF_Q_BLK;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float lut[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) lut[k] = df_e4m3(lut_bytes[k]);
    for (int h = wave; h < nkv; h += 8) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __half2float(src[h * DF_HD + lane + 32 * i]);
        float mx = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) mx = fmaxf(mx, fabsf(v[i]));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
        const __half sh = __float2half(mx);
        const float se = __half2float(sh);
        const float inv = se > 0.0f ? 1.0f / se : 0.0f;
        uint8_t * blk = dst + (size_t) (h >> 1) * DF_Q_BLK;
        const int gr = h & 1;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float mag = fabsf(v[i]) * inv;
            int best = 0;
            float berr = fabsf(mag - lut[0]);
            for (int k = 1; k < 16; ++k) { const float e = fabsf(mag - lut[k]); if (e < berr) { best = k; berr = e; } }
            const int nb = __shfl_down(best, 1, 32);
            if ((lane & 1) == 0) blk[4 + 64 * gr + 16 * i + (lane >> 1)] = (uint8_t) (best | (nb << 4));
            const unsigned long long m = __ballot(v[i] < 0.0f);
            if (lane < 4) blk[132 + 16 * gr + 4 * i + lane] = (uint8_t) ((m >> (8 * lane)) & 0xFFu);
        }
        if (lane == 0) {
            uint16_t hb;
            __builtin_memcpy(&hb, &sh, sizeof(uint16_t));
            blk[2 * gr] = (uint8_t) (hb & 0xFF);
            blk[2 * gr + 1] = (uint8_t) (hb >> 8);
        }
    }
}

// elements 2 d2, 2 d2 + 1 of head kvh of a shadow row
__device__ __forceinline__ __half2 df_kvq_pair(const uint8_t * row, int kvh, int d2, const float * lut) {
    const uint8_t * blk = row + (size_t) (kvh >> 1) * DF_Q_BLK;
    const int gr = kvh & 1;
    const uint16_t hb = (uint16_t) blk[2 * gr] | ((uint16_t) blk[2 * gr + 1] << 8);
    __half sh;
    __builtin_memcpy(&sh, &hb, sizeof(uint16_t));
    const float sc = __half2float(sh);
    const uint8_t ib = blk[4 + 64 * gr + d2];
    const uint8_t sb = blk[132 + 16 * gr + (d2 >> 2)];
    const int b0 = (2 * d2) & 7;
    float x0 = lut[ib & 15] * sc, x1 = lut[ib >> 4] * sc;
    if ((sb >> b0) & 1) x0 = -x0;
    if ((sb >> (b0 + 1)) & 1) x1 = -x1;
    return __floats2half2_rn(x0, x1);
}

constexpr int DF_AKT  = 64;
constexpr int DF_AMAXR = 32;           // W * g rows per workgroup
constexpr int DF_AKP  = DF_HD + 2;
constexpr int DF_AMAXS = 64;           // key splits (DSPARK_FAST_ATT_SPLITS caps it, default 8)
constexpr int DF_AOWN = DF_AMAXR * DF_HD / DF_BLK;   // outputs per thread (16)

__global__ void __launch_bounds__(DF_BLK) df_attn2_k(const float * qr, const __half * kblk, const __half * vblk,
        const int32_t * pos, const __half * kc, const __half * vc, int64_t row_halves,
        const int32_t * cells, const int32_t * cpos, const int32_t * cnt, int cap, int is_swa, int n_swa,
        int W, int nh, int nkv, float scale, int nsplit, float * out, float * pm, float * pl, float * pacc,
        const uint8_t * kq = nullptr, const uint8_t * vq = nullptr, const uint8_t * lut_bytes = nullptr,
        int ml8 = 0, const uint8_t * kc8 = nullptr, const uint8_t * vc8 = nullptr, int64_t row_bytes = 0,
        const uint8_t * lut_k = nullptr, const uint8_t * lut_v = nullptr) {
    __shared__ float  sq[DF_AMAXR][DF_HD];
    __shared__ float  slut[16];
    __shared__ float  slutk8[16], slutv8[16];   // ml8 cache: K and V centroid LUTs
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
    if (kq && t < 16) slut[t] = df_e4m3(lut_bytes[t]);
    if (ml8 && t < 16) { slutk8[t] = df_fp8_e4m3_dec(lut_k[t]); slutv8[t] = df_fp8_e4m3_dec(lut_v[t]); }
    const size_t qrow = (size_t) (nkv / 2) * DF_Q_BLK;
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
                if (idx < n_ctx && ml8) {
                    const size_t c = (size_t) cells[b * cap + idx];
                    kv2 = df_ml8_pair(kc8 + c * row_bytes, kvh, d2, slutk8);
                    vv2 = df_ml8_pair(vc8 + c * row_bytes, kvh, d2, slutv8);
                    reinterpret_cast<__half2 *>(&sk[j][0])[d2] = kv2;
                    reinterpret_cast<__half2 *>(&sv[j][0])[d2] = vv2;
                    continue;
                }
                if (idx < n_ctx && kq) {
                    const size_t c = (size_t) cells[b * cap + idx];
                    kv2 = df_kvq_pair(kq + c * qrow, kvh, d2, slut);
                    vv2 = df_kvq_pair(vq + c * qrow, kvh, d2, slut);
                    reinterpret_cast<__half2 *>(&sk[j][0])[d2] = kv2;
                    reinterpret_cast<__half2 *>(&sv[j][0])[d2] = vv2;
                    continue;
                }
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

// ---- df_attn3_k: WMMA (16x16x16 f16, wave32) form of df_attn2_k for R = W * g <= 16 query rows per workgroup. Same
// key ranges, masks, split layout and outputs as df_attn2_k. Wave w owns the 16-key blocks w, w + 8, ... of the split.
// S^T = K . Q^T (8 k-steps over the 128 dims) gives the logits; a query's 16 keys sit in lanes q and q + 16 (online
// softmax with a shuffle); O^T = V^T . P^T accumulates in 8 C tiles (dims db * 16 ..). Waves merge in fixed order via
// sO (no atomics). With the ML8 shadows (kq != nullptr) committed keys are dequantized from the shadow rows instead of
// the f16 cache (df3_deq8). LDS: sVT 32768 B + sO 8192 B + sM/sL/sF 1536 B + sMT/sLT 128 B + slut 64 B + ml8 LUTs 128 B = 42816 B.
typedef _Float16 df3_h8 __attribute__((ext_vector_type(8)));
typedef float    df3_f8 __attribute__((ext_vector_type(8)));
typedef unsigned int df3_u4 __attribute__((ext_vector_type(4)));

// row of key idx (committed cell or block row) for kv head kvh, as df_attn2_k addresses it
__device__ __forceinline__ const __half * df3_row(const __half * cache, const __half * blk, int idx, int b, int W,
        int n_ctx, int cap, int nkv, int kvh, int64_t row_halves, const int32_t * cells) {
    if (idx < n_ctx) {
        return cache + (size_t) cells[b * cap + idx] * row_halves + kvh * DF_HD;
    }
    return blk + (size_t) (b * W + (idx - n_ctx)) * nkv * DF_HD + kvh * DF_HD;
}

__device__ __forceinline__ int df3_kpos(int idx, int b, int W, int n_ctx, int cap, const int32_t * cpos, const int32_t * pos) {
    return idx < n_ctx ? cpos[b * cap + idx] : pos[b * W + (idx - n_ctx)];
}

// elements d0 .. d0 + 7 (d0 % 8 == 0) of head kvh of an ml8_4 shadow row (layout as df_kvq_k / df_kvq_pair)
__device__ __forceinline__ df3_h8 df3_deq8(const uint8_t * row, int kvh, int d0, const float * lut) {
    const uint8_t * blk = row + (size_t) (kvh >> 1) * DF_Q_BLK;
    const int gr = kvh & 1;
    const uint16_t hb = (uint16_t) blk[2 * gr] | ((uint16_t) blk[2 * gr + 1] << 8);
    __half sh;
    __builtin_memcpy(&sh, &hb, sizeof(uint16_t));
    const float sc = __half2float(sh);
    const uint8_t * ib = blk + 4 + 64 * gr + (d0 >> 1);   // 4 index bytes: element d0 + j is nibble (j & 1) of byte j >> 1
    const uint8_t sb = blk[132 + 16 * gr + (d0 >> 3)];     // sign bit j = element d0 + j negative
    df3_h8 r;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t byte = ib[j >> 1];
        const int idx = (j & 1) ? (byte >> 4) : (byte & 15);
        float x = lut[idx] * sc;
        if ((sb >> j) & 1) x = -x;
        r[j] = (_Float16) x;
    }
    return r;
}

// elements d0 .. d0 + 7 (d0 % 8 == 0) of head kvh of an ml8_4_kv cache row (layout: df_ml8_pair)
__device__ __forceinline__ df3_h8 df3_deq8_ml8(const uint8_t * row, int kvh, int d0, const float * lut) {
    const uint8_t * blk = row + (size_t) (kvh >> 1) * DF_ML8_BLK;
    const int gr = kvh & 1;
    const uint16_t hb = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
    __half sh;
    __builtin_memcpy(&sh, &hb, sizeof(uint16_t));
    const float sc = __half2float(sh);
    const uint8_t * ib = blk + 2 + 64 * gr + (d0 >> 1);   // element d0 + j is nibble (j & 1) of byte j >> 1
    const uint8_t sb = blk[130 + 16 * gr + (d0 >> 3)];     // sign bit j = element d0 + j negative
    df3_h8 r;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t byte = ib[j >> 1];
        const int idx = (j & 1) ? (byte >> 4) : (byte & 15);
        float x = lut[idx] * sc;
        if ((sb >> j) & 1) x = -x;
        r[j] = (_Float16) x;
    }
    return r;
}

__global__ void __launch_bounds__(DF_BLK) df_attn3_k(const float * qr, const __half * kblk, const __half * vblk,
        const int32_t * pos, const __half * kc, const __half * vc, int64_t row_halves,
        const int32_t * cells, const int32_t * cpos, const int32_t * cnt, int cap, int is_swa, int n_swa,
        int W, int nh, int nkv, float scale, int nsplit, float * out, float * pm, float * pl, float * pacc,
        const uint8_t * kq = nullptr, const uint8_t * vq = nullptr, const uint8_t * lut_bytes = nullptr,
        int ml8 = 0, const uint8_t * kc8 = nullptr, const uint8_t * vc8 = nullptr, int64_t row_bytes = 0,
        const uint8_t * lut_k = nullptr, const uint8_t * lut_v = nullptr) {
    static_assert(DF_HD == 128, "df_attn3_k assumes head dim 128");
    __shared__ _Float16 sVT[8][DF_HD * 16] __attribute__((aligned(16)));   // per-wave V^T slice [dim][key]
    __shared__ float sO[16][DF_HD];
    __shared__ float sM[8][16], sL[8][16], sF[8][16];
    __shared__ float sMT[16], sLT[16];
    __shared__ float slut[16];
    __shared__ float slutk8[16], slutv8[16];   // ml8 cache: K and V centroid LUTs

    const int b = blockIdx.x, kvh = blockIdx.y, sp_i = blockIdx.z;
    const int t = threadIdx.x, w = t >> 5, lane = t & 31;
    const int qc = lane & 15, half = lane >> 4;
    const int g = nh / nkv;
    const int R = W * g;                       // local row q = i * g + hh  ->  batch row b*W+i, head kvh*g+hh
    if (R > 16) {
        return;                                // uniform across the workgroup; host dispatches only R <= 16
    }
    if (kq && t < 16) slut[t] = df_e4m3(lut_bytes[t]);
    if (ml8 && t < 16) { slutk8[t] = df_fp8_e4m3_dec(lut_k[t]); slutv8[t] = df_fp8_e4m3_dec(lut_v[t]); }
    const size_t qrow = (size_t) (nkv / 2) * DF_Q_BLK;   // shadow row stride (bytes)
    __syncthreads();                           // slut visible before the key loop (uniform branch on R)
    const int n_ctx = cnt[b];
    const int n_tot = n_ctx + W;
    const int per   = (n_tot + nsplit - 1) / nsplit;
    const int k_beg = sp_i * per;
    const int k_end = min(n_tot, k_beg + per);

    // Q^T as B operand: lane column = query qc, dims kk * 16 + 8 * half + j
    const bool qv = qc < R;
    const int qi  = qc / g, qhh = qc % g;
    const int qpos = qv ? pos[b * W + qi] : 0;
    df3_h8 qf[8];
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = 0.f;
            if (qv) {
                v = qr[(size_t) (b * W + qi) * nh * DF_HD + (kvh * g + qhh) * DF_HD + kk * 16 + 8 * half + j];
            }
            qf[kk][j] = (_Float16) v;
        }
    }

    float m_run = -INFINITY, l_run = 0.f;
    df3_f8 oacc[8];
#pragma unroll
    for (int db = 0; db < 8; ++db) {
#pragma unroll
        for (int i = 0; i < 8; ++i) oacc[db][i] = 0.f;
    }

    for (int c0 = k_beg + 16 * w; c0 < k_end; c0 += 8 * 16) {
        // K as A operand: lane row = key c0 + qc, dims kk * 16 + 8 * half .. +7 (one 16-byte load per k-step)
        const int ka = c0 + qc;
        const bool va = ka < k_end;
        // committed keys (idx < n_ctx) come from the ML8 shadows when kq / vq are given, block rows from kblk / vblk
        const bool shk = kq != nullptr && va && ka < n_ctx;
        const bool shv = vq != nullptr && va && ka < n_ctx;
        // ml8_4_kv cache (ml8): committed keys and values are dequantized from the cache rows kc8 / vc8
        const bool m8 = ml8 && va && ka < n_ctx;
        const __half * krow = va ? df3_row(kc, kblk, ka, b, W, n_ctx, cap, nkv, kvh, row_halves, cells) : kc;
        const uint8_t * kqrow = shk ? kq + (size_t) cells[b * cap + ka] * qrow : nullptr;
        const uint8_t * kc8row = m8 ? kc8 + (size_t) cells[b * cap + ka] * row_bytes : nullptr;
        df3_f8 sacc;
#pragma unroll
        for (int i = 0; i < 8; ++i) sacc[i] = 0.f;
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            df3_h8 kop;
            if (m8) {
                kop = df3_deq8_ml8(kc8row, kvh, kk * 16 + 8 * half, slutk8);
            } else if (shk) {
                kop = df3_deq8(kqrow, kvh, kk * 16 + 8 * half, slut);
            } else {
                df3_u4 raw = {0u, 0u, 0u, 0u};
                if (va) {
                    raw = *(const df3_u4 *) (krow + kk * 16 + 8 * half);
                }
                kop = __builtin_bit_cast(df3_h8, raw);
            }
            sacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kop, qf[kk], sacc);
        }

        // V^T staging in this wave's private slice: lane (key qc, dims half * 64 .. +63) writes sVT[dim][key]
        {
            const __half * vrow = va ? df3_row(vc, vblk, ka, b, W, n_ctx, cap, nkv, kvh, row_halves, cells) : vc;
            const uint8_t * vqrow = shv ? vq + (size_t) cells[b * cap + ka] * qrow : nullptr;
            const uint8_t * vc8row = m8 ? vc8 + (size_t) cells[b * cap + ka] * row_bytes : nullptr;
            _Float16 * vt = &sVT[w][0];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                df3_h8 hv;
                if (m8) {
                    hv = df3_deq8_ml8(vc8row, kvh, half * 64 + u * 8, slutv8);
                } else if (shv) {
                    hv = df3_deq8(vqrow, kvh, half * 64 + u * 8, slut);
                } else {
                    df3_u4 raw = {0u, 0u, 0u, 0u};
                    if (va) {
                        raw = *(const df3_u4 *) (vrow + half * 64 + u * 8);
                    }
                    hv = __builtin_bit_cast(df3_h8, raw);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    vt[(half * 64 + u * 8 + j) * 16 + qc] = hv[j];
                }
            }
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");

        // logits of lane (query qc, keys c0 + 8 * half + i): scale * S, masked to -inf
        float x[8];
        float mloc = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = c0 + 8 * half + i;
            float xv = -INFINITY;
            if (qv && idx < k_end) {
                const int kpos = df3_kpos(idx, b, W, n_ctx, cap, cpos, pos);
                if (!is_swa || qpos - kpos < n_swa) {
                    xv = scale * sacc[i];
                }
            }
            x[i] = xv;
            mloc = fmaxf(mloc, xv);
        }

        // online softmax per query; the 16 keys of query qc live in lanes qc and qc + 16
        mloc = fmaxf(mloc, __shfl_xor(mloc, 16));
        const float mnew = fmaxf(m_run, mloc);
        const float corr = (m_run == -INFINITY) ? 0.f : expf(m_run - mnew);
        float p[8];
        float psum = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            p[i] = (x[i] == -INFINITY || mnew == -INFINITY) ? 0.f : expf(x[i] - mnew);
            psum += p[i];
        }
        psum += __shfl_xor(psum, 16);
        l_run = l_run * corr + psum;
        m_run = mnew;
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int i = 0; i < 8; ++i) oacc[db][i] *= corr;
        }

        // O^T[dim][query] += V^T[dim][key] . P^T[key][query]; P^T as B operand (keys 8 * half + i)
        df3_h8 pb;
#pragma unroll
        for (int i = 0; i < 8; ++i) pb[i] = (_Float16) p[i];
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            const df3_u4 av = *(const df3_u4 *) &sVT[w][(db * 16 + qc) * 16 + 8 * half];
            oacc[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(df3_h8, av), pb, oacc[db]);
        }
        __builtin_amdgcn_wave_barrier();   // next block overwrites sVT[w]: all reads of this block are done
    }

    // merge the 8 waves in fixed order: per-query max M and l (half-lanes hold identical values), factors f_w
    if (lane < 16) {
        sM[w][lane] = m_run;
        sL[w][lane] = l_run;
    }
    __syncthreads();
    if (t < 16) {
        float M = -INFINITY;
        for (int ww = 0; ww < 8; ++ww) M = fmaxf(M, sM[ww][t]);
        float Lt = 0.f;
        for (int ww = 0; ww < 8; ++ww) {
            const float mw = sM[ww][t];
            const float f  = (mw == -INFINITY) ? 0.f : expf(mw - M);
            sF[ww][t] = f;
            Lt += f * sL[ww][t];
        }
        sMT[t] = M;
        sLT[t] = Lt;
    }
    __syncthreads();
    for (int r = 0; r < 8; ++r) {
        if (w == r) {
            const float f = sF[r][qc];
#pragma unroll
            for (int db = 0; db < 8; ++db) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int d = db * 16 + 8 * half + i;
                    if (r == 0) {
                        sO[qc][d] = f * oacc[db][i];
                    } else {
                        sO[qc][d] += f * oacc[db][i];
                    }
                }
            }
        }
        __syncthreads();
    }

    for (int o = t; o < R * DF_HD; o += DF_BLK) {
        const int q = o / DF_HD, d = o % DF_HD;
        const int i = q / g, hh = q % g;
        const size_t orow = (size_t) (b * W + i) * nh + kvh * g + hh;   // global (row, head)
        const float Lq = sLT[q];
        if (nsplit == 1) {
            out[orow * DF_HD + d] = Lq > 0.f ? sO[q][d] / Lq : 0.f;
        } else {
            pacc[(orow * nsplit + sp_i) * DF_HD + d] = sO[q][d];
            if (d == 0) {
                pm[orow * nsplit + sp_i] = sMT[q];
                pl[orow * nsplit + sp_i] = Lq;
            }
        }
    }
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
    int cap[2] = { 0, 0 };   // cell-list stride per kind (allocated)
    int crows  = 0;          // cell-list rows allocated (n_blk)
    int rows   = 0;          // scratch rows allocated (n_blk * W)
    int nsplit = 0;          // scratch key-split stride of att_pm / att_pl / att_pacc
    // scratch
    float * xres = nullptr, * xn = nullptr, * qb = nullptr, * kb = nullptr, * vb = nullptr, * qr = nullptr;
    float * att_pm = nullptr, * att_pl = nullptr, * att_pacc = nullptr;
    float * ao = nullptr, * yo = nullptr, * g = nullptr, * u = nullptr, * hh = nullptr;
    float * ao3 = nullptr;   // DSPARK_FAST_ATT3_CHECK: scratch copy of the df_attn3_k output (T * QD)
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
    // DSPARK_FAST_KV_ML8 shadows (per drafter layer) and the dirty-cell upload buffers (per kind)
    uint8_t * kq[DSPARK_FAST_MAX_LAYERS] = {}, * vq[DSPARK_FAST_MAX_LAYERS] = {};
    int64_t   kq_cells[DSPARK_FAST_MAX_LAYERS] = {};
    int32_t * d_dirty[2] = { nullptr, nullptr };
    size_t    dirty_cap[2] = { 0, 0 };
    uint8_t * d_lut = nullptr;
};

static DfState g_df_dev[DF_DEV_SLOTS];
// the state of the current device; the entry points validate the slot before any use
static DfState & df_cur() {
    const int d = rfp_dev_slot();
    return g_df_dev[d < 0 ? 0 : d];
}

static bool df_check(hipError_t e, const char * what) {
    if (e != hipSuccess) {
        fprintf(stderr, "dspark-fast: %s failed: %s\n", what, hipGetErrorString(e));
        return false;
    }
    return true;
}

// IKF_MEM_LOG accounting: bytes hipMalloc'd by this file (allocation behavior unchanged)
static size_t df_mem_total = 0;
static std::unordered_map<void *, size_t> g_df_sizes;   // live tracked allocations: df_mem_total = sum of these
static void df_mem_add(size_t n) { df_mem_total += n; }
static bool df_mem_log() { static const bool on = [] { const char * e = getenv("IKF_MEM_LOG"); return e && atoi(e) != 0; }(); return on; }
static hipError_t df_hip_malloc(void ** p, size_t n) {
    const hipError_t e = hipMalloc(p, n);
    if (e == hipSuccess) { df_mem_add(n); g_df_sizes[*p] = n; }
    return e;
}
// free a tracked allocation (subtracts it from df_mem_total); untracked pointers are freed as-is
static void df_hip_free(void * p) {
    if (p == nullptr) return;
    auto it = g_df_sizes.find(p);
    if (it != g_df_sizes.end()) { df_mem_total -= it->second; g_df_sizes.erase(it); }
    hipFree(p);
}

template <class T>
static bool df_malloc(T ** p, size_t n, const char * what) {
    return df_check(df_hip_malloc((void **) p, n * sizeof(T)), what);
}

// DSPARK_VR_CELLS / DSPARK_VR_SCR (default 1): cell lists sized by n_blk rows and the per-kind packed stride; scratch
// sized by the rows the step uses (n_blk * W, grown on demand) and the key-split cap. 0: the legacy DSPARK_FAST_MAX_T sizes.
static bool df_vr_env(const char * n) { const char * e = getenv(n); return e == nullptr || atoi(e) != 0; }
static bool df_vr_cells() { static const bool v = df_vr_env("DSPARK_VR_CELLS"); return v; }
static bool df_vr_scr()   { static const bool v = df_vr_env("DSPARK_VR_SCR");   return v; }
// DSPARK_FAST_ATT_SPLITS: cap of the key splits (default 8, max DF_AMAXS); one value for the process (shared with the launch)
static int df_split_cap() {
    static const int v = [] { const char * e = getenv("DSPARK_FAST_ATT_SPLITS"); const int x = e ? atoi(e) : 8;
                              return x < 1 ? 1 : x > DF_AMAXS ? DF_AMAXS : x; }();
    return v;
}
// packed cell-list stride of one kind (0 from an older caller: the shared stride)
static int32_t df_cap_of(const dspark_fast_args * a, int k) { return a->cap_k[k] > 0 ? a->cap_k[k] : a->cap; }

// every T-sized scratch buffer of a step (rows = n_blk * W); freed together when the row count grows
static void df_free_scratch(DfState & s) {
    void ** slots[] = {
        (void **) &s.xres, (void **) &s.xn, (void **) &s.qb, (void **) &s.kb, (void **) &s.vb, (void **) &s.qr,
        (void **) &s.ao, (void **) &s.att_pm, (void **) &s.att_pl, (void **) &s.att_pacc, (void **) &s.yo,
        (void **) &s.g, (void **) &s.u, (void **) &s.hh, (void **) &s.H, (void **) &s.fpad, (void **) &s.base,
        (void **) &s.PH, (void **) &s.PF, (void **) &s.z2, (void **) &s.J, (void **) &s.lat, (void **) &s.bias,
        (void **) &s.margin, (void **) &s.kblk, (void **) &s.vblk, (void **) &s.d_anchor, (void **) &s.d_tok_rows,
        (void **) &s.d_pos, (void **) &s.d_ring, (void **) &s.d_out,
    };
    for (void ** p : slots) {
        df_hip_free(*p);
        *p = nullptr;
    }
}

static bool df_alloc_scratch(DfState & s, const dspark_fast_args * a, int rows, int nsplit) {
    const int T = rows;
    const int E = a->E, ff = a->ff, N = a->N, R = a->R;
    const int QD = a->nh * a->hd, KD = a->nkv * a->hd;
    bool ok = true;
    ok = ok && df_malloc(&s.xres, (size_t) T * E, "xres");
    ok = ok && df_malloc(&s.xn, (size_t) T * E, "xn");
    ok = ok && df_malloc(&s.qb, (size_t) T * QD, "qb");
    ok = ok && df_malloc(&s.kb, (size_t) T * KD, "kb");
    ok = ok && df_malloc(&s.vb, (size_t) T * KD, "vb");
    ok = ok && df_malloc(&s.qr, (size_t) T * QD, "qr");
    ok = ok && df_malloc(&s.ao, (size_t) T * QD, "ao");
    // pm / pl / pacc are indexed [row * nsplit + split]: the split stride is the runtime split count (<= nsplit)
    ok = ok && df_malloc(&s.att_pm, (size_t) T * a->nh * nsplit, "att pm");
    ok = ok && df_malloc(&s.att_pl, (size_t) T * a->nh * nsplit, "att pl");
    ok = ok && df_malloc(&s.att_pacc, (size_t) T * a->nh * nsplit * DF_HD, "att pacc");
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
    ok = ok && df_malloc(&s.d_pos, (size_t) T, "pos");
    ok = ok && df_malloc(&s.d_ring, (size_t) T, "ring idx");
    ok = ok && df_malloc(&s.d_out, (size_t) T, "out ids");
    if (ok) {
        s.rows = T;
        s.nsplit = nsplit;
    }
    return ok;
}

static bool df_alloc(const dspark_fast_args * a) {
    DfState & s = df_cur();
    const int E = a->E, ff = a->ff, N = a->N, R = a->R;
    const int QD = a->nh * a->hd, KD = a->nkv * a->hd;
    const int nsplit = df_vr_scr() ? df_split_cap() : DF_AMAXS;   // legacy: DF_AMAXS splits
    const int srows  = df_vr_scr() ? a->n_blk * a->W : DSPARK_FAST_MAX_T;   // rows this step uses
    if (!s.ready) {
        // s.st may already exist (dspark_fast_stream_current creates it before the state is ready)
        if (s.st == nullptr && !df_check(hipStreamCreateWithFlags(&s.st, hipStreamNonBlocking), "stream create")) {
            return false;
        }
        s.E = E; s.ff = ff; s.N = N; s.R = R; s.QD = QD; s.KD = KD;
        bool ok = df_alloc_scratch(s, a, srows, nsplit);
        ok = ok && df_malloc(&s.d_tok_norm, (size_t) E, "tok norm");
        ok = ok && df_check(df_hip_malloc((void **) &s.W_sw, (size_t) DF_JOUT * 2 * R * 2), "W_sw");
        ok = ok && df_check(df_hip_malloc((void **) &s.W_h, (size_t) DF_JOUT * E * 2), "W_h");
        ok = ok && df_check(df_hip_malloc((void **) &s.W_f, (size_t) DF_JOUT * E * 2), "W_f");
        if (!ok) {
            return false;
        }
        s.ready = true;
    } else if (srows > s.rows) {
        // a larger step than any before: re-size the scratch (hipFree syncs, the same cost as a cell-list growth)
        df_free_scratch(s);
        if (!df_alloc_scratch(s, a, srows, nsplit)) {
            return false;
        }
    }
    if (s.E != E || s.ff != ff || s.N != N || s.R != R || s.QD != QD || s.KD != KD) {
        fprintf(stderr, "dspark-fast: shape changed after init (E %d->%d, ff %d->%d, N %d->%d)\n",
                s.E, E, s.ff, ff, s.N, N);
        return false;
    }
    // per-kind cell lists, grown on demand: n_blk rows (legacy: DSPARK_FAST_MAX_T), stride per kind
    const int crows = df_vr_cells() ? a->n_blk : DSPARK_FAST_MAX_T;
    const bool rows_grow = crows > s.crows;
    for (int k = 0; k < 2; ++k) {
        const int need = df_cap_of(a, k);
        if (!rows_grow && need <= s.cap[k]) {
            continue;
        }
        // geometric growth: the packed stride grows with the context, a realloc (hipFree syncs) per step would cost
        const int ncap = need > s.cap[k] ? std::max(need, std::max(2 * s.cap[k], 1024)) : s.cap[k];
        const int nrows = std::max(crows, s.crows);
        df_hip_free(s.d_cell[k]);  s.d_cell[k] = nullptr;
        df_hip_free(s.d_cpos[k]);  s.d_cpos[k] = nullptr;
        df_hip_free(s.d_cnt[k]);   s.d_cnt[k] = nullptr;
        if (!df_malloc(&s.d_cell[k], (size_t) nrows * ncap, "cells") ||
            !df_malloc(&s.d_cpos[k], (size_t) nrows * ncap, "cell pos") ||
            !df_malloc(&s.d_cnt[k], (size_t) nrows, "cell n")) {
            return false;
        }
        s.cap[k] = ncap;
    }
    if (rows_grow) {
        s.crows = crows;
    }
    if (df_mem_log()) {
        static size_t last_total = 0;
        if (df_mem_total != last_total) {
            last_total = df_mem_total;
            fprintf(stderr, "IKF_MEM dspark-fast total %.1f MiB (cap %d/%d rows %d scratch rows %d splits %d)\n",
                    (double) df_mem_total / (1024.0 * 1024.0), s.cap[0], s.cap[1], s.crows, s.rows, s.nsplit);
        }
    }
    return true;
}

// host (pageable / unregistered) memory is not device-accessible. Memoized by pointer (128 entries, then uncached).
static bool df_is_host_ptr(const void * p) {
    struct HostPtr { const void * p; bool host; };
    static HostPtr memo[128];
    static int n_memo = 0;
    for (int i = 0; i < n_memo; ++i) {
        if (memo[i].p == p) return memo[i].host;
    }
    hipPointerAttribute_t attr = {};
    bool host = true;
    if (hipPointerGetAttributes(&attr, p) != hipSuccess) {
        (void) hipGetLastError();
    } else {
        host = attr.type == hipMemoryTypeHost || attr.type == hipMemoryTypeUnregistered;
    }
    if (n_memo < 128) memo[n_memo++] = { p, host };
    return host;
}

static bool df_repack_joint(const dspark_fast_args * a) {
    DfState & s = df_cur();
    if (df_is_host_ptr(a->joint_w)) {
        return false;
    }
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

// a segment with W == nullptr is a host-resident weight without an ML8 copy: never launched
static bool df_segs_ok(const ikf_seg * segs, int n) {
    for (int i = 0; i < n; ++i) {
        if (segs[i].W == nullptr) {
            static bool logged = false;
            if (!logged) {
                logged = true;
                fprintf(stderr, "DSPARK_FAST: host-resident weight without an ML8 copy\n");
            }
            return false;
        }
    }
    return true;
}

static bool df_gemv(const ikf_seg * segs, int n, int T) {
    return df_segs_ok(segs, n) && ikf_gemv_multi(segs, n, T, df_cur().st);
}

// DSPARK_FAST_ML8=1: drafter GEMV weights (layers, joint, fold) as engine ML8 (IKF_W_ML8: e4m3 + fp16 per-32 scale,
// numerics of quantize_row_ml8_fp8_ref) device copies, made once from the BF16 weight on first use (memoized by
// pointer). DSPARK_FAST_HEAD_ML8=1: the same for the shortlist head (target lm_head rows). Halves the drafter's
// weight bytes; changes draft logits only (the target verifies every token).
static bool df_env(const char * n) { const char * e = getenv(n); return e && atoi(e) != 0; }
static bool df_ml8_on()      { static const bool v = df_env("DSPARK_FAST_ML8");      return v; }
static bool df_head_ml8_on() { static const bool v = df_env("DSPARK_FAST_HEAD_ML8"); return v; }

// IKF_RB_FUSE=1: pass uploads and the result readback use pinned staging. Pageable copies wait for the stream.
// Same bytes, same buffers, same stream order. Slots are reused: a pass ends with a sync, and pend forces one early.
static bool rb_fuse_on() { static const bool v = df_env("IKF_RB_FUSE"); return v; }
struct RbCtx { bool pend = false; };
static RbCtx g_rb_draft_dev[DF_DEV_SLOTS], g_rb_inj_dev[DF_DEV_SLOTS];
enum : int { RB_UP = 0, RB_OUT_IDS = 24, RB_OUT_MARGIN = 25, RB_INJ = 32, RB_SLOTS = 48 };
static void * g_rb_p_dev[DF_DEV_SLOTS][RB_SLOTS];   // per device: pinned staging slots
static size_t g_rb_cap_dev[DF_DEV_SLOTS][RB_SLOTS];

static void * rb_slot(int i, size_t n) {
    const int d = rfp_dev_slot();
    if (d < 0) return nullptr;
    void ** g_rb_p = g_rb_p_dev[d];
    size_t * g_rb_cap = g_rb_cap_dev[d];
    if (g_rb_cap[i] < n) {
        const size_t c = n > 4096 ? n : 4096;
        if (g_rb_p[i]) hipHostFree(g_rb_p[i]);
        g_rb_p[i] = nullptr;
        g_rb_cap[i] = 0;
        if (hipHostMalloc(&g_rb_p[i], c, hipHostMallocDefault) != hipSuccess) {
            g_rb_p[i] = nullptr;
            return nullptr;
        }
        g_rb_cap[i] = c;
    }
    return g_rb_p[i];
}

// wait for the staged copies of an earlier pass on this stream before its slots are written again
static void rb_begin(RbCtx & c, hipStream_t st) {
    if (rb_fuse_on() && c.pend) {
        (void) hipStreamSynchronize(st);
        c.pend = false;
    }
}

// host -> device upload of n bytes from src (pageable) to dst on st; slot i is the staging of this upload
static bool rb_up(RbCtx & c, int i, void * dst, const void * src, size_t n, hipStream_t st, const char * what) {
    if (!rb_fuse_on()) {
        return df_check(hipMemcpyAsync(dst, src, n, hipMemcpyHostToDevice, st), what);
    }
    void * p = rb_slot(i, n);
    if (p == nullptr) {
        return df_check(hipMemcpyAsync(dst, src, n, hipMemcpyHostToDevice, st), what);
    }
    if (n > 0) memcpy(p, src, n);
    c.pend = true;
    return df_check(hipMemcpyAsync(dst, p, n, hipMemcpyHostToDevice, st), what);
}

struct DfMl8Copy { const void * src; void * dst; };
static DfMl8Copy g_ml8_dev[DF_DEV_SLOTS][64];   // per device: the ml8 copies are device memory
static int       g_n_ml8_dev[DF_DEV_SLOTS];

static const void * df_ml8_of(const void * W, int rows, int K, hipStream_t st) {
    const int d = rfp_dev_slot();
    if (d < 0) return nullptr;
    DfMl8Copy * g_ml8 = g_ml8_dev[d];
    int & g_n_ml8 = g_n_ml8_dev[d];
    for (int i = 0; i < g_n_ml8; ++i) if (g_ml8[i].src == W) return g_ml8[i].dst;
    if (g_n_ml8 >= 64 || K % 32 != 0) return nullptr;
    // host-resident source: staged through a temp device copy (raw hipMalloc, not in the df_mem total)
    const bool host = df_is_host_ptr(W);
    const size_t src_bytes = (size_t) rows * K * 2;
    void * tmp = nullptr;
    const void * src = W;
    if (host) {
        if (hipMalloc(&tmp, src_bytes) != hipSuccess) { (void) hipGetLastError(); return nullptr; }
        if (hipMemcpy(tmp, W, src_bytes, hipMemcpyHostToDevice) != hipSuccess) {
            (void) hipGetLastError();
            hipFree(tmp);
            return nullptr;
        }
        src = tmp;
    }
    void * dst = nullptr;
    if (df_hip_malloc((void **) &dst, (size_t) rows * K + (size_t) rows * (K / 32) * 2) != hipSuccess) {
        if (tmp) hipFree(tmp);
        return nullptr;
    }
    const bool ok = ikf_ml8_quantize_bf16(src, rows, K, dst, st);
    if (tmp) {
        hipStreamSynchronize(st);   // the quantize reads tmp on st
        hipFree(tmp);
    }
    if (!ok) { df_hip_free(dst); return nullptr; }
    if (host && df_mem_log()) fprintf(stderr, "DSPARK_FAST ml8 from host %d x %d\n", rows, K);
    g_ml8[g_n_ml8++] = { W, dst };
    return dst;
}

static ikf_seg df_seg(const void * W, int rows, int K, const float * x, int x_ld, float * y, int y_ld, int acc,
                      bool ml8 = false, hipStream_t st = nullptr) {
    ikf_seg s;
    s.W = W; s.wtype = IKF_W_BF16; s.rows = rows; s.K = K;
    const void * q = ml8 ? df_ml8_of(W, rows, K, st) : nullptr;
    if (q) {
        s.W = q; s.wtype = IKF_W_ML8;
    } else if (df_is_host_ptr(W)) {
        s.W = nullptr;   // a host pointer never reaches a kernel; the caller's gemv fails cleanly
    }
    s.x = x; s.x_ld = x_ld; s.y = y; s.y_ld = y_ld; s.accumulate = acc;
    return s;
}

} // namespace

// MAD-LAB DSPARK_SIM_DUMP (debug): shortlist ids (<prefix>.slids) and per-row drafter logits (<prefix>.dft)
static const char * df_sim_prefix() {
    static const char * p = getenv("DSPARK_SIM_DUMP");
    return p && *p ? p : nullptr;
}

struct DfSimState {
    bool init = false;
    int  call = 0;                 // draft calls so far
    FILE * f  = nullptr;           // <prefix>.dft
    std::vector<int32_t> ids;      // shortlist index -> token id (host copy of sl_ids)
    std::vector<float>   fb;       // sl_fold_b (host copy)
};
static DfSimState g_df_sim;

// markov position i: logits z = softcap(base[r] + bias[b] + fb) per block b (r = b*W + i), after df_argmax_k(i)
static void df_sim_dump_markov(const DfState & s, const dspark_fast_args * a, int i, float cap, int call) {
    const char * pre = df_sim_prefix();
    DfSimState & g = g_df_sim;
    const int W = a->W, N = a->N, n_blk = a->n_blk;
    char path[1024];
    if (!g.init) {
        g.init = true;
        g.ids.resize(N);
        g.fb.resize(N);
        (void) hipMemcpy(g.ids.data(), a->sl_ids, sizeof(int32_t) * N, hipMemcpyDeviceToHost);
        (void) hipMemcpy(g.fb.data(), a->sl_fold_b, sizeof(float) * N, hipMemcpyDeviceToHost);
        snprintf(path, sizeof(path), "%s.slids", pre);
        if (FILE * fs = fopen(path, "wb")) {
            fwrite(g.ids.data(), sizeof(int32_t), N, fs);
            fclose(fs);
        }
        snprintf(path, sizeof(path), "%s.dft", pre);
        g.f = fopen(path, "ab");
    }
    if (g.f == nullptr) {
        return;
    }
    (void) hipStreamSynchronize(s.st);
    std::vector<float> base(N), bias(N), z(N);
    for (int b = 0; b < n_blk; ++b) {
        const int r = b * W + i;
        int32_t out_id = -1;
        (void) hipMemcpy(base.data(), s.base + (size_t) r * N, sizeof(float) * N, hipMemcpyDeviceToHost);
        (void) hipMemcpy(bias.data(), s.bias + (size_t) b * N, sizeof(float) * N, hipMemcpyDeviceToHost);
        (void) hipMemcpy(&out_id, s.d_out + r, sizeof(int32_t), hipMemcpyDeviceToHost);
        for (int v = 0; v < N; ++v) {
            float zv = base[v] + bias[v] + g.fb[v];
            if (cap > 0.0f) {
                zv = tanhf(zv * (1.0f / cap)) * cap;
            }
            z[v] = zv;
        }
        const int32_t hdr[8] = { 0x44465431, call, b, i, a->h_pos != nullptr ? a->h_pos[r] : -1, N, out_id, W };
        fwrite(hdr, sizeof(int32_t), 8, g.f);
        fwrite(z.data(), sizeof(float), N, g.f);
    }
    fflush(g.f);
}

extern "C" int dspark_fast_run(const dspark_fast_args * a) {
    const int dv = rfp_dev_slot();
    if (dv < 0) return -1;
    DfCallGuard guard(dv);
    DfState & s = g_df_dev[dv];
    RbCtx & g_rb_draft = g_rb_draft_dev[dv];
    if (a == nullptr || a->n_blk <= 0 || a->W < 1 || a->n_blk * a->W > DF_T || a->n_layer <= 0 ||
            a->n_layer > DSPARK_FAST_MAX_LAYERS || a->hd != DF_HD || a->R != 256 || a->E <= 0 || a->N <= 0) {
        return -1;
    }
    if (!df_alloc(a) || !df_repack_joint(a)) {
        return -2;
    }
    guard.arm(s.st);   // device order: after the device's last token event, before any drafter launch
    const int T  = a->n_blk * a->W;
    const int W  = a->W;
    const int E  = a->E, R = a->R, ff = a->ff, N = a->N, nh = a->nh, nkv = a->nkv;
    const int n_blk = a->n_blk;
    hipStream_t st = s.st;
    bool ok = true;
    rb_begin(g_rb_draft, st);

    // per-step uploads (pageable host memory: staged, complete before the first launch)
    ok = ok && rb_up(g_rb_draft, RB_UP + 0, s.d_anchor, a->h_anchor, sizeof(int32_t) * n_blk, st, "up anchor");
    if (a->h_tok_norm && !s.tok_norm_up) {
        ok = ok && rb_up(g_rb_draft, RB_UP + 1, s.d_tok_norm, a->h_tok_norm, sizeof(float) * (size_t) a->E, st, "up tok norm");
        s.tok_norm_up = ok;
    }
    if (a->h_tok_rows) {
        ok = ok && rb_up(g_rb_draft, RB_UP + 2, s.d_tok_rows, a->h_tok_rows, sizeof(float) * (size_t) n_blk * a->E, st, "up tok rows");
    }
    ok = ok && rb_up(g_rb_draft, RB_UP + 3, s.d_pos, a->h_pos, sizeof(int32_t) * T, st, "up pos");
    ok = ok && rb_up(g_rb_draft, RB_UP + 4, s.d_ring, a->h_ring_idx, sizeof(int32_t) * n_blk, st, "up ring");
    for (int k = 0; k < 2; ++k) {
        ok = ok && rb_up(g_rb_draft, RB_UP + 5 + 3 * k + 0, s.d_cell[k], a->h_cell[k], sizeof(int32_t) * n_blk * df_cap_of(a, k), st, "up cells");
        ok = ok && rb_up(g_rb_draft, RB_UP + 5 + 3 * k + 1, s.d_cpos[k], a->h_cellpos[k], sizeof(int32_t) * n_blk * df_cap_of(a, k), st, "up cell pos");
        ok = ok && rb_up(g_rb_draft, RB_UP + 5 + 3 * k + 2, s.d_cnt[k], a->h_cell_n[k], sizeof(int32_t) * n_blk, st, "up cell n");
    }
    if (!ok) {
        return -3;
    }

    // an ml8_4_kv cache (per layer) is read directly: the f16 shadows are not used then (no allocation, no sync)
    bool any_ml8 = false;
    for (int l = 0; l < a->n_layer; ++l) {
        any_ml8 = any_ml8 || a->layer[l].kv_ml8 != 0;
    }
    const bool shadow_on = a->kv_ml8 && !any_ml8;
    // DSPARK_FAST_KV_ML8: shadows sized to the sub-cache, then the cells written since the last run re-quantized
    if (shadow_on) {
        if (!s.d_lut) {
            if (!df_check(df_hip_malloc((void **) &s.d_lut, 16), "kvq lut") ||
                !df_check(hipMemcpyAsync(s.d_lut, mt_turbo4_fp8_centroids_qwen35_4b_bs256_k_L15, 16, hipMemcpyHostToDevice, st), "kvq lut up")) {
                return -20;
            }
        }
        const size_t qrow = (size_t) (nkv / 2) * DF_Q_BLK;
        for (int l = 0; l < a->n_layer; ++l) {
            const int64_t nc = a->layer[l].n_cells;
            if (s.kq_cells[l] != nc) {
                if (s.kq[l]) { df_hip_free(s.kq[l]); df_hip_free(s.vq[l]); s.kq[l] = s.vq[l] = nullptr; }
                if (!df_check(df_hip_malloc((void **) &s.kq[l], (size_t) nc * qrow), "kvq k") || !df_check(df_hip_malloc((void **) &s.vq[l], (size_t) nc * qrow), "kvq v")) {
                    return -21;
                }
                s.kq_cells[l] = nc;   // a fresh shadow is filled by the enable-time all-cells dirty list
            }
        }
        for (int k = 0; k < 2; ++k) {
            const int n = a->n_dirty[k];
            if (n <= 0) continue;
            if ((size_t) n > s.dirty_cap[k]) {
                if (s.d_dirty[k]) df_hip_free(s.d_dirty[k]);
                s.dirty_cap[k] = std::max((size_t) n, 2 * s.dirty_cap[k]);
                if (!df_malloc(&s.d_dirty[k], s.dirty_cap[k], "kvq dirty")) { return -22; }
            }
            if (!df_check(hipMemcpyAsync(s.d_dirty[k], a->h_dirty[k], (size_t) n * sizeof(int32_t), hipMemcpyHostToDevice, st), "kvq dirty up")) {
                return -23;
            }
            for (int l = 0; l < a->n_layer; ++l) {
                const dspark_fast_layer & L = a->layer[l];
                if ((L.is_swa ? 1 : 0) != k) continue;
                df_kvq_k<<<dim3((unsigned) n, 2), 256, 0, st>>>((const __half *) L.k_cache, (const __half *) L.v_cache,
                        L.cache_row_halves, nkv, s.d_dirty[k], s.kq[l], s.vq[l], s.d_lut);
            }
        }
        if (!df_check(hipGetLastError(), "kvq sync")) { return -24; }
    }

    // embed (+ norm of layer 0)
    df_embed_k<<<T, DF_BLK, 0, st>>>(s.d_anchor, a->tok_embd, a->tok_embd_f32, a->h_tok_rows ? s.d_tok_rows : nullptr, a->h_tok_norm ? s.d_tok_norm : a->tok_norm, a->mask_embd,
            (const float *) a->layer[0].attn_norm, a->markov_w1, s.xres, s.xn, s.z2, W, E, R, a->eps);
    if (!df_check(hipGetLastError(), "embed")) {
        return -4;
    }

    const float base = a->rope_base;
    const float scale = a->kq_scale;
    // DSPARK_FAST_ATT3=1: df_attn3_k (matrix cores) for W * g <= 16; DSPARK_FAST_ATT3_CHECK=1: also run df_attn2_k
    // per layer and compare (first 64 checks), the step continues with the df_attn2_k output
    static const bool att3_on = [] { const char * e = getenv("DSPARK_FAST_ATT3"); return e && atoi(e) != 0; }();
    static const bool att3_check = [] { const char * e = getenv("DSPARK_FAST_ATT3_CHECK"); return e && atoi(e) != 0; }();
    static int att3_nchk = 0;
    if (att3_on && att3_check && !s.ao3 && !df_malloc(&s.ao3, (size_t) DF_T * s.QD, "att3 check ao")) {
        return -25;
    }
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
            const int n_ctx_max = nt_max;
            nt_max += W;
            // DSPARK_FAST_ATT_SPLITS: cap of the key splits (default 8, max DF_AMAXS)
            const int split_cap = df_split_cap();
            int nsplit = (nt_max + 511) / 512;           // >= 512 keys per split; 1 split at short context
            nsplit = nsplit < 1 ? 1 : nsplit > split_cap ? split_cap : nsplit;
            // attn3 (same grid, args and combine as attn2): matrix-core path, R = W * g <= 16; reads the ML8 shadows when kv_ml8
            const bool use3 = att3_on && W * (nh / nkv) <= 16;
            // ml8 layer: the cache is read through kc8 / vc8 (no f16 base); otherwise the f16 cache as before
            const __half * kf16 = L.kv_ml8 ? nullptr : (const __half *) L.k_cache;
            const __half * vf16 = L.kv_ml8 ? nullptr : (const __half *) L.v_cache;
            const uint8_t * kc8 = L.kv_ml8 ? (const uint8_t *) L.k_cache : nullptr;
            const uint8_t * vc8 = L.kv_ml8 ? (const uint8_t *) L.v_cache : nullptr;
            auto launch_att = [&](bool three) {
                if (three) {
                    df_attn3_k<<<dim3(n_blk, nkv, nsplit), DF_BLK, 0, st>>>(s.qr, s.kblk, s.vblk, s.d_pos,
                            kf16, vf16, L.cache_row_halves, s.d_cell[kind],
                            s.d_cpos[kind], s.d_cnt[kind], df_cap_of(a, kind), L.is_swa, a->n_swa, W, nh, nkv, scale, nsplit, s.ao,
                            s.att_pm, s.att_pl, s.att_pacc, shadow_on ? s.kq[l] : nullptr, shadow_on ? s.vq[l] : nullptr, s.d_lut,
                            L.kv_ml8, kc8, vc8, L.cache_row_bytes, L.lut_k, L.lut_v);
                } else {
                    df_attn2_k<<<dim3(n_blk, nkv, nsplit), DF_BLK, 0, st>>>(s.qr, s.kblk, s.vblk, s.d_pos,
                            kf16, vf16, L.cache_row_halves, s.d_cell[kind],
                            s.d_cpos[kind], s.d_cnt[kind], df_cap_of(a, kind), L.is_swa, a->n_swa, W, nh, nkv, scale, nsplit, s.ao,
                            s.att_pm, s.att_pl, s.att_pacc, shadow_on ? s.kq[l] : nullptr, shadow_on ? s.vq[l] : nullptr, s.d_lut,
                            L.kv_ml8, kc8, vc8, L.cache_row_bytes, L.lut_k, L.lut_v);
                }
                if (nsplit > 1) {
                    df_attn2_comb_k<<<T * nh, DF_HD, 0, st>>>(nsplit, s.att_pm, s.att_pl, s.att_pacc, s.ao);
                }
            };
            launch_att(use3);
            if (use3 && att3_check && att3_nchk < 64) {
                ++att3_nchk;
                const size_t n_out = (size_t) T * s.QD;
                if (!df_check(hipMemcpyAsync(s.ao3, s.ao, sizeof(float) * n_out, hipMemcpyDeviceToDevice, st), "att3 check copy")) {
                    return -26;
                }
                launch_att(false);   // df_attn2_k path overwrites s.ao (the validated output of this layer)
                if (!df_check(hipStreamSynchronize(st), "att3 check sync")) {
                    return -27;
                }
                float * h3 = (float *) malloc(sizeof(float) * n_out);
                float * h2 = (float *) malloc(sizeof(float) * n_out);
                if (!h3 || !h2) {
                    free(h3); free(h2);
                    return -28;
                }
                if (!df_check(hipMemcpy(h3, s.ao3, sizeof(float) * n_out, hipMemcpyDeviceToHost), "att3 check down 3") ||
                    !df_check(hipMemcpy(h2, s.ao, sizeof(float) * n_out, hipMemcpyDeviceToHost), "att3 check down 2")) {
                    free(h3); free(h2);
                    return -29;
                }
                double md = 0.0, mr = 0.0;
                for (size_t k = 0; k < n_out; ++k) {
                    md = fmax(md, fabs((double) h3[k] - (double) h2[k]));
                    mr = fmax(mr, fabs((double) h2[k]));
                }
                fprintf(stderr, "DSPARK_FAST_ATT3_CHECK layer %d nsplit %d n_ctx_max %d maxdiff %g maxref %g\n",
                        l, nsplit, n_ctx_max, md, mr);
                free(h3); free(h2);
            }
        } else {
            if (L.kv_ml8) { return -30; }   // df_attn_k reads the f16 cache only (no ml8 path)
            df_attn_k<<<dim3(T, nh), DF_BLK, 0, st>>>(s.qr, s.kblk, s.vblk, s.d_pos, (const __half *) L.k_cache,
                    (const __half *) L.v_cache, L.cache_row_halves, s.d_cell[kind], s.d_cpos[kind], s.d_cnt[kind],
                    df_cap_of(a, kind), L.is_swa, a->n_swa, W, nh, nkv, scale, s.ao);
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
    const bool sim = df_sim_prefix() != nullptr;
    const int sim_call = sim ? g_df_sim.call++ : -1;
    for (int i = 1; i < W; ++i) {
        ikf_seg jo = df_seg(s.W_sw, DF_JOUT, 2 * R, s.z2, 2 * R, s.J, DF_JOUT, 0, df_ml8_on(), st);
        if (!df_gemv(&jo, 1, n_blk)) { return -10; }
        df_gate_k<<<n_blk, DF_BLK, 0, st>>>(s.J, a->joint_b, s.PH, s.PF, s.z2, s.lat, W, i, R);
        ikf_seg fo = df_seg(a->sl_fold_w, N, R, s.lat, R, s.bias, N, 0, df_ml8_on(), st);
        if (!df_gemv(&fo, 1, n_blk)) { return -11; }
        df_argmax_k<<<n_blk, 1024, 0, st>>>(s.base, s.bias, a->sl_fold_b, a->sl_ids, a->markov_w1, W, i, R, N, cap,
                s.z2, s.d_out, s.margin);
        if (sim) {
            df_sim_dump_markov(s, a, i, cap, sim_call);
        }
    }

    // results back
    int32_t * rb_ids = rb_fuse_on() && ok ? (int32_t *) rb_slot(RB_OUT_IDS, sizeof(int32_t) * T) : nullptr;
    float   * rb_mar = rb_ids != nullptr ? (float *) rb_slot(RB_OUT_MARGIN, sizeof(float) * T) : nullptr;
    if (rb_mar != nullptr) {
        // pinned: both copies are async, one sync, then host copies (the pageable copies below each waited)
        ok = ok && df_check(hipMemcpyAsync(rb_ids, s.d_out, sizeof(int32_t) * T, hipMemcpyDeviceToHost, st), "down ids");
        ok = ok && df_check(hipMemcpyAsync(rb_mar, s.margin, sizeof(float) * T, hipMemcpyDeviceToHost, st), "down margin");
        ok = ok && df_check(hipStreamSynchronize(st), "sync");
        if (ok) {
            g_rb_draft.pend = false;
            memcpy(a->h_out_ids, rb_ids, sizeof(int32_t) * T);
            memcpy(a->h_out_margin, rb_mar, sizeof(float) * T);
        }
        return ok ? 0 : -12;
    }
    ok = ok && df_check(hipMemcpyAsync(a->h_out_ids, s.d_out, sizeof(int32_t) * T, hipMemcpyDeviceToHost, st), "down ids");
    ok = ok && df_check(hipMemcpyAsync(a->h_out_margin, s.margin, sizeof(float) * T, hipMemcpyDeviceToHost, st), "down margin");
    ok = ok && df_check(hipStreamSynchronize(st), "sync");
    return ok ? 0 : -12;
}

// ---- async draft step (dspark_fast_run_async) ------------------------------------------------------------------------
// The launch sequence of dspark_fast_run with every per-round input read from d (device). Enqueue only: no upload,
// no readback, no sync. Same kernels, same order, same stream. Unsupported here: the ml8 shadows (a->kv_ml8), the
// ATT3 check, the sim dump. The argmax kernels write the result straight into d->out_ids (rows i >= 1; row 0 is
// never written, as in the sync path).
static int df_draft_async_enqueue(const dspark_fast_args * a, const dspark_fast_dev_in * d, DfState & s) {
    const int T  = a->n_blk * a->W;
    const int W  = a->W;
    const int E  = a->E, R = a->R, ff = a->ff, N = a->N, nh = a->nh, nkv = a->nkv;
    const int n_blk = a->n_blk;
    hipStream_t st = s.st;
    const float base = a->rope_base;
    const float scale = a->kq_scale;
    static const bool att3_on = [] { const char * e = getenv("DSPARK_FAST_ATT3"); return e && atoi(e) != 0; }();
    static const bool attn_old = [] { const char * e = getenv("DSPARK_FAST_ATTN_OLD"); return e && atoi(e) != 0; }();

    // embed (+ norm of layer 0): anchor rows and the anchor embedding rows come from the device inputs
    df_embed_k<<<T, DF_BLK, 0, st>>>(d->anchor, a->tok_embd, a->tok_embd_f32, d->tok_rows, a->h_tok_norm ? s.d_tok_norm : a->tok_norm, a->mask_embd,
            (const float *) a->layer[0].attn_norm, a->markov_w1, s.xres, s.xn, s.z2, W, E, R, a->eps);
    if (!df_check(hipGetLastError(), "async embed")) {
        return -4;
    }

    for (int l = 0; l < a->n_layer; ++l) {
        const dspark_fast_layer & L = a->layer[l];
        const int kind = L.is_swa ? 1 : 0;
        ikf_seg qkv[3] = {
            df_seg(L.wq, nh * a->hd, E, s.xn, E, s.qb, nh * a->hd, 0, df_ml8_on(), st),
            df_seg(L.wk, nkv * a->hd, E, s.xn, E, s.kb, nkv * a->hd, 0, df_ml8_on(), st),
            df_seg(L.wv, nkv * a->hd, E, s.xn, E, s.vb, nkv * a->hd, 0, df_ml8_on(), st),
        };
        if (!df_gemv(qkv, 3, T)) { return -5; }
        df_qkv_prep2_k<<<dim3(T, nh + nkv), DF_HD, 0, st>>>(s.qb, s.kb, s.vb, (const float *) L.q_norm, (const float *) L.k_norm,
                d->pos, nh, nkv, a->eps, base, s.qr, s.kblk, s.vblk);
        if (!attn_old && W * (nh / nkv) <= DF_AMAXR && nh % nkv == 0) {
            // nsplit from the host bound of the max committed count (same clamp as the sync path)
            const int nt_max = d->nt_max_bound[kind] + W;
            const int split_cap = df_split_cap();
            int nsplit = (nt_max + 511) / 512;
            nsplit = nsplit < 1 ? 1 : nsplit > split_cap ? split_cap : nsplit;
            const bool use3 = att3_on && W * (nh / nkv) <= 16;
            const __half * kf16 = L.kv_ml8 ? nullptr : (const __half *) L.k_cache;
            const __half * vf16 = L.kv_ml8 ? nullptr : (const __half *) L.v_cache;
            const uint8_t * kc8 = L.kv_ml8 ? (const uint8_t *) L.k_cache : nullptr;
            const uint8_t * vc8 = L.kv_ml8 ? (const uint8_t *) L.v_cache : nullptr;
            auto launch_att = [&](bool three) {
                if (three) {
                    df_attn3_k<<<dim3(n_blk, nkv, nsplit), DF_BLK, 0, st>>>(s.qr, s.kblk, s.vblk, d->pos,
                            kf16, vf16, L.cache_row_halves, d->cell[kind],
                            d->cpos[kind], d->cnt[kind], df_cap_of(a, kind), L.is_swa, a->n_swa, W, nh, nkv, scale, nsplit, s.ao,
                            s.att_pm, s.att_pl, s.att_pacc, nullptr, nullptr, s.d_lut,
                            L.kv_ml8, kc8, vc8, L.cache_row_bytes, L.lut_k, L.lut_v);
                } else {
                    df_attn2_k<<<dim3(n_blk, nkv, nsplit), DF_BLK, 0, st>>>(s.qr, s.kblk, s.vblk, d->pos,
                            kf16, vf16, L.cache_row_halves, d->cell[kind],
                            d->cpos[kind], d->cnt[kind], df_cap_of(a, kind), L.is_swa, a->n_swa, W, nh, nkv, scale, nsplit, s.ao,
                            s.att_pm, s.att_pl, s.att_pacc, nullptr, nullptr, s.d_lut,
                            L.kv_ml8, kc8, vc8, L.cache_row_bytes, L.lut_k, L.lut_v);
                }
                if (nsplit > 1) {
                    df_attn2_comb_k<<<T * nh, DF_HD, 0, st>>>(nsplit, s.att_pm, s.att_pl, s.att_pacc, s.ao);
                }
            };
            launch_att(use3);
        } else {
            if (L.kv_ml8) { return -30; }   // df_attn_k reads the f16 cache only (no ml8 path)
            df_attn_k<<<dim3(T, nh), DF_BLK, 0, st>>>(s.qr, s.kblk, s.vblk, d->pos, (const __half *) L.k_cache,
                    (const __half *) L.v_cache, L.cache_row_halves, d->cell[kind], d->cpos[kind], d->cnt[kind],
                    df_cap_of(a, kind), L.is_swa, a->n_swa, W, nh, nkv, scale, s.ao);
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

    // head: f_rnn rows from the device ring slots
    df_head_k<<<T, DF_BLK, 0, st>>>(s.xres, a->output_norm, a->ring, d->ring_idx, a->dflare_norm, W, E, a->eps, s.H, s.fpad);
    ikf_seg head[3] = {
        df_seg(a->sl_out_w, N, E, s.H, E, s.base, N, 0, df_head_ml8_on(), st),
        df_seg(s.W_h, DF_JOUT, E, s.H, E, s.PH, DF_JOUT, 0, df_ml8_on(), st),
        df_seg(s.W_f, DF_JOUT, E, s.fpad, E, s.PF, DF_JOUT, 0, df_ml8_on(), st),
    };
    if (!df_gemv(head, 3, T)) { return -9; }

    // markov chain, positions 1..W-1 (sequential), result into the caller's buffer
    const float cap = a->softcap;
    for (int i = 1; i < W; ++i) {
        ikf_seg jo = df_seg(s.W_sw, DF_JOUT, 2 * R, s.z2, 2 * R, s.J, DF_JOUT, 0, df_ml8_on(), st);
        if (!df_gemv(&jo, 1, n_blk)) { return -10; }
        df_gate_k<<<n_blk, DF_BLK, 0, st>>>(s.J, a->joint_b, s.PH, s.PF, s.z2, s.lat, W, i, R);
        ikf_seg fo = df_seg(a->sl_fold_w, N, R, s.lat, R, s.bias, N, 0, df_ml8_on(), st);
        if (!df_gemv(&fo, 1, n_blk)) { return -11; }
        df_argmax_k<<<n_blk, 1024, 0, st>>>(s.base, s.bias, a->sl_fold_b, a->sl_ids, a->markov_w1, W, i, R, N, cap,
                s.z2, d->out_ids, s.margin);
    }
    return df_check(hipGetLastError(), "async draft") ? 0 : -12;
}

extern "C" int dspark_fast_run_async(const dspark_fast_args * a, const dspark_fast_dev_in * d) {
    // checked before the lock: nothing is enqueued and no event is recorded for these
    if (a == nullptr || d == nullptr || d->ev_done == nullptr || a->kv_ml8 != 0 ||
            d->anchor == nullptr || d->tok_rows == nullptr || d->pos == nullptr || d->ring_idx == nullptr ||
            d->out_ids == nullptr || d->cell[0] == nullptr || d->cell[1] == nullptr || d->cpos[0] == nullptr ||
            d->cpos[1] == nullptr || d->cnt[0] == nullptr || d->cnt[1] == nullptr) {
        return -1;
    }
    const int dv = rfp_dev_slot();
    if (dv < 0) return -1;
    DfCallGuard guard(dv);
    DfState & s = g_df_dev[dv];
    if (a->n_blk <= 0 || a->W < 1 || a->n_blk * a->W > DF_T || a->n_layer <= 0 ||
            a->n_layer > DSPARK_FAST_MAX_LAYERS || a->hd != DF_HD || a->R != 256 || a->E <= 0 || a->N <= 0) {
        return -1;
    }
    // one-time setup (scratch / weights / state; may sync, see dspark-fast.h)
    if (!df_alloc(a) || !df_repack_joint(a)) {
        return -2;
    }
    if (a->h_tok_norm && !s.tok_norm_up) {
        // constant weight, uploaded once from pageable host memory (synchronous, first call only)
        if (!df_check(hipMemcpy(s.d_tok_norm, a->h_tok_norm, sizeof(float) * (size_t) a->E, hipMemcpyHostToDevice), "async tok norm (setup)")) {
            return -3;
        }
        s.tok_norm_up = true;
    }
    guard.arm(s.st);   // device order: after the device's last token event, before any drafter launch
    int rc = (d->ev_wait != nullptr && !df_check(hipStreamWaitEvent(s.st, (hipEvent_t) d->ev_wait, 0), "async wait")) ? -4
           : df_draft_async_enqueue(a, d, s);
    if (!df_check(hipEventRecord((hipEvent_t) d->ev_done, s.st), "async done event") && rc == 0) {
        rc = -5;
    }
    return rc;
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

// inj err words: [0..5] float maxima, [6..7] ml8 differing blocks, [8..21] ml8 first mismatch record
constexpr int INJ_ERR_WORDS = 24;

// ml8_4_kv write of one token: grid (token, layer, block = heads 2 bi, 2 bi + 1), thread j = element gr * 128 + d.
// K = rms(Kc) * k_norm with RoPE NEOX at pos (as inj_kv_k), V = Vc, both fp32 (as the ggml set_rows source).
// check: the packed block is compared with the cache bytes instead of written (err[6] / err[7] count the differing
// K / V blocks, err[0] / err[2] hold the max |dequant diff| of K / V).
struct InjKvMl8 {
    const float * k_norm[DSPARK_FAST_MAX_LAYERS];
    uint8_t * kc[DSPARK_FAST_MAX_LAYERS];
    uint8_t * vc[DSPARK_FAST_MAX_LAYERS];
    int64_t rb[DSPARK_FAST_MAX_LAYERS];
    int swa[DSPARK_FAST_MAX_LAYERS];
    const uint8_t * lut_k[DSPARK_FAST_MAX_LAYERS];
    const uint8_t * lut_v[DSPARK_FAST_MAX_LAYERS];
};

// quantize the 256 values x of one block (k_set_rows_turbo4_fp8_bs256 arithmetic) into the 162 bytes pk (LDS).
// All 256 threads call it; qi / sg / red are LDS scratch.
__device__ __forceinline__ void inj_ml8_pack(const float * x, const float * lutf, uint8_t * qi, uint8_t * sg, float * red, uint8_t * pk) {
    const int j = threadIdx.x;
    red[j] = fabsf(x[j]);
    __syncthreads();
    for (int s = DF_BLK / 2; s > 0; s >>= 1) {
        if (j < s) red[j] = fmaxf(red[j], red[j + s]);
        __syncthreads();
    }
    const __half sh = __float2half(red[0]);
    const float se = __half2float(sh);
    const float inv = se > 0.0f ? 1.0f / se : 0.0f;
    const float v = x[j];
    const float mag = fabsf(v) * inv;
    int best = 0;
    float berr = fabsf(mag - lutf[0]);
    for (int k = 1; k < 16; ++k) {
        const float e = fabsf(mag - lutf[k]);
        if (e < berr) { best = k; berr = e; }
    }
    qi[j] = (uint8_t) best;
    sg[j] = v < 0.0f ? 1 : 0;
    __syncthreads();
    if (j == 0) {
        uint16_t hb;
        __builtin_memcpy(&hb, &sh, sizeof(uint16_t));
        pk[0] = (uint8_t) (hb & 0xFF);
        pk[1] = (uint8_t) (hb >> 8);
    }
    if (j < 128) pk[2 + j] = (uint8_t) (qi[2 * j] | (qi[2 * j + 1] << 4));
    if (j < 32) {
        uint8_t b = 0;
        for (int i = 0; i < 8; ++i) b |= (uint8_t) (sg[8 * j + i] << i);
        pk[130 + j] = b;
    }
    __syncthreads();
}

__global__ void __launch_bounds__(DF_BLK) inj_kv_ml8_k(const float * kcur, const float * vcur, const int32_t * pos,
        const int32_t * cell0, const int32_t * cell1, int nkv, float eps, float base, InjKvMl8 lm, int check,
        unsigned int * err) {
    __shared__ float red[DF_BLK];
    __shared__ float xn[DF_BLK];        // K after rms and k_norm
    __shared__ float xf[2][DF_BLK];     // [0] K after RoPE, [1] V: the fp32 values to quantize
    __shared__ float lutf[2][16];       // decoded K and V centroid LUTs
    __shared__ uint8_t qi[DF_BLK], sg[DF_BLK];
    __shared__ uint8_t pk[DF_ML8_BLK];
    __shared__ int bad[2];
    const int t = blockIdx.x, il = blockIdx.y, bi = blockIdx.z, j = threadIdx.x;
    const int gr = j / DF_HD, d = j % DF_HD, h = 2 * bi + gr;
    const int KD = nkv * DF_HD;
    const size_t off = ((size_t) il * DSPARK_INJ_MAX_T + t) * KD + h * DF_HD + d;
    const float val = kcur[off];
    if (j < 16) {
        lutf[0][j] = df_fp8_e4m3_dec(lm.lut_k[il][j]);
        lutf[1][j] = df_fp8_e4m3_dec(lm.lut_v[il][j]);
    }
    red[j] = val * val;
    __syncthreads();
    for (int s = DF_HD / 2; s > 0; s >>= 1) {
        if (d < s) red[j] += red[j + s];
        __syncthreads();
    }
    const float ssq = red[gr * DF_HD];
    xn[j] = val * rsqrtf(ssq / (float) DF_HD + eps) * lm.k_norm[il][d];
    xf[1][j] = vcur[off];
    __syncthreads();
    const int dd = d & 63;
    const float th = (float) pos[t] * powf(base, -2.0f * (float) dd / (float) DF_HD);
    const float cs = cosf(th), sn = sinf(th);
    const float x0 = xn[gr * DF_HD + dd], x1 = xn[gr * DF_HD + dd + 64];
    xf[0][j] = d < 64 ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
    __syncthreads();

    const int cell = lm.swa[il] ? cell1[t] : cell0[t];
    const size_t cell_off = (size_t) cell * lm.rb[il] + (size_t) bi * DF_ML8_BLK;
    for (int k = 0; k < 2; ++k) {
        if (j == 0) bad[k] = 0;
        inj_ml8_pack(xf[k], lutf[k], qi, sg, red, pk);
        uint8_t * dst = (k == 0 ? lm.kc[il] : lm.vc[il]) + cell_off;
        if (!check) {
            if (j < DF_ML8_BLK) dst[j] = pk[j];
        } else {
            // pk: fast block (LDS), dst: block the ggml graph wrote; nothing is written here
            if (j < DF_ML8_BLK && pk[j] != dst[j]) bad[k] = 1;
            const uint16_t ehb = (uint16_t) dst[0] | ((uint16_t) dst[1] << 8);
            __half esh;
            __builtin_memcpy(&esh, &ehb, sizeof(uint16_t));
            const uint8_t eb = dst[2 + (j >> 1)];
            const int eq = (j & 1) ? (eb >> 4) : (eb & 15);
            const int es = (dst[130 + (j >> 3)] >> (j & 7)) & 1;
            const float ex = (es ? -1.0f : 1.0f) * lutf[k][eq] * __half2float(esh);
            const uint16_t ohb = (uint16_t) pk[0] | ((uint16_t) pk[1] << 8);
            __half osh;
            __builtin_memcpy(&osh, &ohb, sizeof(uint16_t));
            const float ou = (sg[j] ? -1.0f : 1.0f) * lutf[k][qi[j]] * __half2float(osh);
            inj_err_max(&err[2 * k], fabsf(ou - ex));
            __syncthreads();
            // first mismatch of the call (err[8] flag, zeroed per call): token, kind, layer, block, cell, 16 bytes of each row
            if (j == 0 && bad[k]) {
                atomicAdd(&err[6 + k], 1u);
                if (atomicCAS(&err[8], 0u, 1u) == 0u) {
                    err[9] = (unsigned int) t;
                    err[10] = (unsigned int) il;
                    err[11] = (unsigned int) bi;
                    err[12] = (unsigned int) k;
                    err[13] = (unsigned int) cell;
                    uint8_t * rec = (uint8_t *) (err + 14);
                    for (int i = 0; i < 16; ++i) {
                        rec[i] = dst[i];
                        rec[16 + i] = pk[i];
                    }
                }
            }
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
InjState g_inj_dev[DF_DEV_SLOTS];

} // namespace

extern "C" int dspark_fast_inject_run(const dspark_fast_inj_args * a) {
    const int dv = rfp_dev_slot();
    if (dv < 0) return -1;
    DfCallGuard guard(dv);
    InjState & s = g_inj_dev[dv];
    RbCtx & g_rb_inj = g_rb_inj_dev[dv];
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
        ok = ok && df_malloc(&s.d_err, (size_t) INJ_ERR_WORDS, "inj err");
        if (!ok) return -2;
        s.E = E; s.L = L; s.KD = KD; s.ready = true;
    }
    if (s.E != E || s.L != L || s.KD != KD) return -3;
    // ml8_4_kv rows (all layers alike) are written by inj_kv_ml8_k; the f16 rows by inj_kv_k
    const bool ml8 = a->layer[0].kv_ml8 != 0;
    for (int il = 0; il < L; ++il) {
        if ((a->layer[il].kv_ml8 != 0) != ml8) return -7;
    }
    if (ml8 && (a->nkv % 2) != 0) return -8;
    hipStream_t st = s.st;
    guard.arm(st);   // device order: after the device's last token event, before any drafter launch
    bool ok = true;
    rb_begin(g_rb_inj, st);
    ok = ok && rb_up(g_rb_inj, RB_INJ + 0, s.d_rows, a->h_rows, sizeof(int32_t) * n, st, "inj up rows");
    ok = ok && rb_up(g_rb_inj, RB_INJ + 1, s.d_pos, a->h_pos, sizeof(int32_t) * n, st, "inj up pos");
    ok = ok && rb_up(g_rb_inj, RB_INJ + 2, s.d_cell[0], a->h_cell[0], sizeof(int32_t) * n, st, "inj up cell0");
    ok = ok && rb_up(g_rb_inj, RB_INJ + 3, s.d_cell[1], a->h_cell[1], sizeof(int32_t) * n, st, "inj up cell1");
    ok = ok && rb_up(g_rb_inj, RB_INJ + 4, s.d_ring, a->h_ring_idx, sizeof(int64_t) * n, st, "inj up ring");
    if (a->check) ok = ok && df_check(hipMemsetAsync(s.d_err, 0, sizeof(unsigned int) * INJ_ERR_WORDS, st), "inj err clr");
    if (!ok) return -4;

    InjLayerPtrs lp{};
    InjKvLayer lk{};
    InjKvMl8 lm{};
    ikf_seg segs[2 * DSPARK_FAST_MAX_LAYERS];
    // check compares against the bf16-weight ggml graph, so its K/V GEMMs stay bf16 (DSPARK_FAST_ML8 only in active mode)
    const bool gemm_ml8 = df_ml8_on() && !a->check;
    for (int il = 0; il < L; ++il) {
        const dspark_fast_inj_layer & ly = a->layer[il];
        lp.dflare[il] = ly.dflare_norm;
        lk.k_norm[il] = ly.k_norm;
        lk.kc[il] = (__half *) ly.k_cache;
        lk.vc[il] = (__half *) ly.v_cache;
        lk.rh[il] = ly.cache_row_halves;
        lk.swa[il] = ly.is_swa;
        lm.k_norm[il] = ly.k_norm;
        lm.kc[il] = (uint8_t *) ly.k_cache;
        lm.vc[il] = (uint8_t *) ly.v_cache;
        lm.rb[il] = ly.cache_row_bytes;
        lm.swa[il] = ly.is_swa;
        lm.lut_k[il] = ly.lut_k;
        lm.lut_v[il] = ly.lut_v;
        const float * cx = s.c + (size_t) il * T * E;
        segs[2 * il]     = df_seg(ly.wk, KD, E, cx, E, s.kcur + (size_t) il * T * KD, KD, 0, gemm_ml8, st);
        segs[2 * il + 1] = df_seg(ly.wv, KD, E, cx, E, s.vcur + (size_t) il * T * KD, KD, 0, gemm_ml8, st);
    }
    inj_mix_k<<<dim3(n, L + 1), DF_BLK, 0, st>>>(a->taps, a->taps_ld, s.d_rows, a->fuse_w, a->n_taps, L, E, a->eps, lp,
            s.c, a->ring, s.d_ring, a->check, s.d_err);
    // ikf_gemv_multi takes at most IKF_MAX_SEG segments per launch
    for (int s0 = 0; s0 < 2 * L; s0 += IKF_MAX_SEG) {
        const int ns = 2 * L - s0 < IKF_MAX_SEG ? 2 * L - s0 : IKF_MAX_SEG;
        if (!df_segs_ok(segs + s0, ns) || !ikf_gemv_multi(segs + s0, ns, n, st)) return -5;
    }
    if (ml8) {
        inj_kv_ml8_k<<<dim3(n, L, a->nkv / 2), DF_BLK, 0, st>>>(s.kcur, s.vcur, s.d_pos, s.d_cell[0], s.d_cell[1], a->nkv,
                a->eps, a->rope_base, lm, a->check, s.d_err);
    } else {
        inj_kv_k<<<dim3(n, L), DF_HD, 0, st>>>(s.kcur, s.vcur, s.d_pos, s.d_cell[0], s.d_cell[1], a->nkv, a->eps,
                a->rope_base, lk, a->check, s.d_err);
    }
    unsigned int herr[INJ_ERR_WORDS] = {};
    if (a->check) ok = ok && df_check(hipMemcpyAsync(herr, s.d_err, sizeof(herr), hipMemcpyDeviceToHost, st), "inj err down");
    ok = ok && df_check(hipGetLastError(), "inj launch");
    ok = ok && df_check(hipStreamSynchronize(st), "inj sync");
    if (!ok) return -6;
    g_rb_inj.pend = false;
    if (a->check && a->h_err) {
        for (int i = 0; i < 6; ++i) { float f; memcpy(&f, &herr[i], 4); a->h_err[i] = f; }
        a->h_err[6] = (float) herr[6];   // ml8: differing K blocks (counts, not float bits)
        a->h_err[7] = (float) herr[7];   // ml8: differing V blocks
        // ml8 first mismatch record, raw words: [8] flag, [9..13] token kind layer block cell, [14..21] ggml / fast bytes
        for (int i = 8; i < INJ_ERR_WORDS; ++i) memcpy(&a->h_err[i], &herr[i], 4);
    }
    return 0;
}

// ---- async injection (dspark_fast_inject_async): dspark_fast_inject_run with device inputs, enqueue only ----------------
static int inj_async_enqueue(const dspark_fast_inj_args * a, const dspark_fast_inj_dev_in * d, InjState & s) {
    const int T = DSPARK_INJ_MAX_T, E = a->E, L = a->n_layer, KD = a->nkv * a->hd, n = a->n;
    hipStream_t st = s.st;
    const bool ml8 = a->layer[0].kv_ml8 != 0;
    InjLayerPtrs lp{};
    InjKvLayer lk{};
    InjKvMl8 lm{};
    ikf_seg segs[2 * DSPARK_FAST_MAX_LAYERS];
    const bool gemm_ml8 = df_ml8_on();   // no check mode here
    for (int il = 0; il < L; ++il) {
        const dspark_fast_inj_layer & ly = a->layer[il];
        lp.dflare[il] = ly.dflare_norm;
        lk.k_norm[il] = ly.k_norm;
        lk.kc[il] = (__half *) ly.k_cache;
        lk.vc[il] = (__half *) ly.v_cache;
        lk.rh[il] = ly.cache_row_halves;
        lk.swa[il] = ly.is_swa;
        lm.k_norm[il] = ly.k_norm;
        lm.kc[il] = (uint8_t *) ly.k_cache;
        lm.vc[il] = (uint8_t *) ly.v_cache;
        lm.rb[il] = ly.cache_row_bytes;
        lm.swa[il] = ly.is_swa;
        lm.lut_k[il] = ly.lut_k;
        lm.lut_v[il] = ly.lut_v;
        const float * cx = s.c + (size_t) il * T * E;
        segs[2 * il]     = df_seg(ly.wk, KD, E, cx, E, s.kcur + (size_t) il * T * KD, KD, 0, gemm_ml8, st);
        segs[2 * il + 1] = df_seg(ly.wv, KD, E, cx, E, s.vcur + (size_t) il * T * KD, KD, 0, gemm_ml8, st);
    }
    // per-token rows / ring slots / cells come from the device inputs; check = 0 (no err writes)
    inj_mix_k<<<dim3(n, L + 1), DF_BLK, 0, st>>>(a->taps, a->taps_ld, d->rows, a->fuse_w, a->n_taps, L, E, a->eps, lp,
            s.c, a->ring, d->ring_idx, 0, s.d_err);
    for (int s0 = 0; s0 < 2 * L; s0 += IKF_MAX_SEG) {
        const int ns = 2 * L - s0 < IKF_MAX_SEG ? 2 * L - s0 : IKF_MAX_SEG;
        if (!df_segs_ok(segs + s0, ns) || !ikf_gemv_multi(segs + s0, ns, n, st)) return -5;
    }
    if (ml8) {
        inj_kv_ml8_k<<<dim3(n, L, a->nkv / 2), DF_BLK, 0, st>>>(s.kcur, s.vcur, d->pos, d->cell[0], d->cell[1], a->nkv,
                a->eps, a->rope_base, lm, 0, s.d_err);
    } else {
        inj_kv_k<<<dim3(n, L), DF_HD, 0, st>>>(s.kcur, s.vcur, d->pos, d->cell[0], d->cell[1], a->nkv, a->eps,
                a->rope_base, lk, 0, s.d_err);
    }
    return df_check(hipGetLastError(), "inj async launch") ? 0 : -6;
}

extern "C" int dspark_fast_inject_async(const dspark_fast_inj_args * a, const dspark_fast_inj_dev_in * d) {
    // checked before the lock: nothing is enqueued and no event is recorded for these
    if (a == nullptr || d == nullptr || d->ev_done == nullptr || a->check != 0 || d->rows == nullptr ||
            d->pos == nullptr || d->cell[0] == nullptr || d->cell[1] == nullptr || d->ring_idx == nullptr) {
        return -1;
    }
    const int dv = rfp_dev_slot();
    if (dv < 0) return -1;
    DfCallGuard guard(dv);
    InjState & s = g_inj_dev[dv];
    if (a->n <= 0 || a->n > DSPARK_INJ_MAX_T || a->hd != DF_HD || a->n_layer <= 0 ||
            a->n_layer > DSPARK_FAST_MAX_LAYERS || a->n_taps < 1 || a->n_taps > 8 || a->E <= 0) {
        return -1;
    }
    const int T = DSPARK_INJ_MAX_T, E = a->E, L = a->n_layer, KD = a->nkv * a->hd;
    if (!s.ready) {   // one-time buffers, exactly as dspark_fast_inject_run (its per-call inputs too: it may run later)
        bool ok = df_check(hipStreamCreateWithFlags(&s.st, hipStreamNonBlocking), "inj stream");
        ok = ok && df_malloc(&s.c, (size_t) L * T * E, "inj c");
        ok = ok && df_malloc(&s.kcur, (size_t) L * T * KD, "inj k");
        ok = ok && df_malloc(&s.vcur, (size_t) L * T * KD, "inj v");
        ok = ok && df_malloc(&s.d_rows, (size_t) T, "inj rows");
        ok = ok && df_malloc(&s.d_pos, (size_t) T, "inj pos");
        ok = ok && df_malloc(&s.d_cell[0], (size_t) T, "inj cell0");
        ok = ok && df_malloc(&s.d_cell[1], (size_t) T, "inj cell1");
        ok = ok && df_malloc(&s.d_ring, (size_t) T, "inj ring");
        ok = ok && df_malloc(&s.d_err, (size_t) INJ_ERR_WORDS, "inj err");
        if (!ok) return -2;
        s.E = E; s.L = L; s.KD = KD; s.ready = true;
    }
    if (s.E != E || s.L != L || s.KD != KD) return -3;
    const bool ml8 = a->layer[0].kv_ml8 != 0;
    for (int il = 0; il < L; ++il) {
        if ((a->layer[il].kv_ml8 != 0) != ml8) return -7;
    }
    if (ml8 && (a->nkv % 2) != 0) return -8;
    guard.arm(s.st);   // device order: after the device's last token event, before any drafter launch
    int rc = (d->ev_wait != nullptr && !df_check(hipStreamWaitEvent(s.st, (hipEvent_t) d->ev_wait, 0), "inj async wait")) ? -4
           : inj_async_enqueue(a, d, s);
    if (!df_check(hipEventRecord((hipEvent_t) d->ev_done, s.st), "inj async done event") && rc == 0) {
        rc = -9;
    }
    return rc;
}

// the drafter stream of the current device (state created on demand; the stream is nonblocking)
extern "C" void * dspark_fast_stream_current(void) {
    const int dv = rfp_dev_slot();
    if (dv < 0) return nullptr;
    std::lock_guard<std::mutex> lk(g_df_mtx);
    DfState & s = g_df_dev[dv];
    if (s.st == nullptr && !df_check(hipStreamCreateWithFlags(&s.st, hipStreamNonBlocking), "stream create")) {
        return nullptr;
    }
    return (void *) s.st;
}

extern "C" void * dspark_fast_proc_address(const char * name) {
    if (name != nullptr && strcmp(name, "dspark_fast_run") == 0) {
        return (void *) &dspark_fast_run;
    }
    if (name != nullptr && strcmp(name, "dspark_fast_inject_run") == 0) {
        return (void *) &dspark_fast_inject_run;
    }
    if (name != nullptr && strcmp(name, "dspark_fast_run_async") == 0) {
        return (void *) &dspark_fast_run_async;
    }
    if (name != nullptr && strcmp(name, "dspark_fast_inject_async") == 0) {
        return (void *) &dspark_fast_inject_async;
    }
    if (name != nullptr && strcmp(name, "dspark_fast_stream_current") == 0) {
        return (void *) &dspark_fast_stream_current;
    }
    return nullptr;
}
