// dflash2-fast.cu -- DFlash 2 drafter block kernels on HIP (RDNA4, gfx1201, wave32). See dflash2-fast.h.
//
// Ported from FlashRT csrc/kernels/inkling2/inkling2_dflash2.cu (Apache-2.0).
// Changes: batched over sequences (row r = seq * 8 + j); per-sequence KV ring (slot p % ring); no PDL; shuffle
// reductions with width 32 in place of the CUDA sync intrinsics; the attention is a plain LDS-tiled FP32 kernel
// (no mma.sync / ldmatrix / clusters). The BF16 rounding points (rb) are those of the reference kernels.
// The build targets wave32 (gfx12): every block is a multiple of 32 threads and all shuffles use width 32.

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "dflash2-fast.h"
#include "../inkling/inkling-fast.h"
#include "../aiter-integration/rdna4_fp8_gemm/gemm_capi.h"
#include "../aiter-integration/rdna4_fp8_gemm/gemm_ml84_decode_v2.h"

// ml8.cu: fp8 e4m3 activations and per-row fp32 scale; rows in [M_valid, M) get zero fp8 and an eps scale
void ggml_cuda_ml8_quantize_activations(hipStream_t stream, const float * src_fp32, void * dst_a_fp8, float * dst_a_scale,
                                        int32_t M, int32_t K, int32_t M_valid);

#if defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ != 32)
#error "dflash2-fast: wave32 only (RDNA4 / gfx12); the wavefront size must be 32"
#endif

namespace {

constexpr int kThreads = 256;
constexpr int kBlock = DFLASH2_FAST_BLOCK;     // 8 rows per sequence
constexpr int kQ = DFLASH2_FAST_QHEADS;        // 32 query heads
constexpr int kKv = DFLASH2_FAST_KVHEADS;      // 8 KV heads
constexpr int kHd = DFLASH2_FAST_HD;           // 128
constexpr int kHidden = DFLASH2_FAST_HIDDEN;   // 2304
constexpr int kGs = 16;                        // conv group size
constexpr int kGroups = kHidden / kGs;         // 144
constexpr int kTaps = 2;
constexpr int kPerT = kHidden / kThreads;      // 9 channels per thread
constexpr int kQkvHeads = kQ + 2 * kKv;        // 48
constexpr int kRank = DFLASH2_FAST_RANK;
constexpr int kTopK = DFLASH2_FAST_TOPK;
constexpr int kMask = DFLASH2_FAST_MASK;
constexpr int kTopBlocks = 64;
constexpr int kTopStride = 2 * kTopK + 2;      // floats per phase-1 partial: (value, index) x 16, max, sum
static_assert(kHidden % kThreads == 0, "channels per thread");
static_assert(kRank == 256, "select: one thread row per rank element");

// ------------------------------------------------------------------------------------------------ BF16 / warp
// round to nearest even (as __float2bfloat16_rn), returned as bits
__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x40u);   // NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float(uint32_t(b) << 16); }
__device__ __forceinline__ float rb(float v) { return bf2f(f2bf(v)); }
__device__ __forceinline__ float lo_bf(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float hi_bf(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
__device__ __forceinline__ uint32_t pack_bf(float lo, float hi) {
    return uint32_t(f2bf(lo)) | (uint32_t(f2bf(hi)) << 16);
}
// acc + a . b over 8 BF16 pairs packed in two uint4
__device__ __forceinline__ float dot8(float acc, uint4 a, uint4 b) {
    acc = fmaf(lo_bf(a.x), lo_bf(b.x), acc); acc = fmaf(hi_bf(a.x), hi_bf(b.x), acc);
    acc = fmaf(lo_bf(a.y), lo_bf(b.y), acc); acc = fmaf(hi_bf(a.y), hi_bf(b.y), acc);
    acc = fmaf(lo_bf(a.z), lo_bf(b.z), acc); acc = fmaf(hi_bf(a.z), hi_bf(b.z), acc);
    acc = fmaf(lo_bf(a.w), lo_bf(b.w), acc); acc = fmaf(hi_bf(a.w), hi_bf(b.w), acc);
    return acc;
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
    return v;
}
__device__ __forceinline__ uint32_t warp_max_u32(uint32_t v) {
    for (int o = 16; o > 0; o >>= 1) {
        const uint32_t w = uint32_t(__shfl_xor(int(v), o, 32));
        v = v > w ? v : w;
    }
    return v;
}
__device__ __forceinline__ uint32_t warp_min_u32(uint32_t v) {
    for (int o = 16; o > 0; o >>= 1) {
        const uint32_t w = uint32_t(__shfl_xor(int(v), o, 32));
        v = v < w ? v : w;
    }
    return v;
}
// 32-bit ballot of the wave (HIP returns 64 bits; wave32 uses the low word)
__device__ __forceinline__ unsigned ballot32(bool pred) { return static_cast<unsigned>(__ballot(pred ? 1 : 0)); }

// sum over the 256 threads of the block (8 warps); every thread gets the total. red: 8 floats of shared memory.
__device__ __forceinline__ float block_sum256(float v, float* red) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < 8; ++i) t += red[i];
    __syncthreads();
    return t;
}

// ring slot of position pos (pos >= 0 for all written and read positions)
__device__ __forceinline__ int slot_of(int pos, int ring) {
    const int s = pos % ring;
    return s < 0 ? s + ring : s;
}

// sequences per layer in the kv ring (the stride of the ring's sequence index)
__device__ __forceinline__ int kv_stride(const dflash2_fast_params& p) { return p.kv_seqs > 0 ? p.kv_seqs : p.n_seq; }

// ------------------------------------------------------------------------------------------------ RoPE / norm
// Lane l holds dims 4 l .. 4 l + 3 of a 128-value head; cos / sin of those dims (NeoX: lanes l and l ^ 16 pair up).
__device__ __forceinline__ void rope_pre(int pos, float theta, float (&cs)[4], float (&sn)[4]) {
    const int lane = threadIdx.x & 31;
    for (int t = 0; t < 4; ++t) {
        const int d = (4 * lane + t) & 63;
        const float freq = powf(theta, -2.0f * float(d) / float(kHd));
        sincosf(float(pos) * freq, &sn[t], &cs[t]);
    }
}

// RMSNorm of one head (weights w per lane) and the RoPE rotation given by cs / sn; v is updated in place.
__device__ __forceinline__ void head_norm_rope_pre(float (&v)[4], const float (&w)[4], const float (&cs)[4],
                                                   const float (&sn)[4], float eps) {
    const int lane = threadIdx.x & 31;
    float ss = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
    ss = warp_sum(ss);
    const float inv = rsqrtf(ss / float(kHd) + eps);
    for (int t = 0; t < 4; ++t) v[t] = rb(v[t] * inv * w[t]);
    float other[4];
    for (int t = 0; t < 4; ++t) other[t] = __shfl_xor(v[t], 16, 32);
    for (int t = 0; t < 4; ++t)
        v[t] = lane < 16 ? v[t] * cs[t] - other[t] * sn[t] : v[t] * cs[t] + other[t] * sn[t];
}

// ------------------------------------------------------------------------------------------------ conv
// Source row value at channel c (BF16 rows, or bf16 of the FP32 rows).
__device__ __forceinline__ float src_val(const dflash2_fast_params& p, int row, int c) {
    const size_t i = size_t(row) * kHidden + c;
    return p.src ? bf2f(p.src[i]) : rb(p.src_f32[i]);
}

// Grouped two-tap convolution of row r (block row j) at channel c: (base0 + d0) x[r] + (base1 + d1) x[r - 1]
// (the second tap only for j > 0), BF16 result.
__device__ __forceinline__ float conv_at(const dflash2_fast_params& p, int r, int j, int c) {
    const size_t cb = size_t(r) * (2 * kTaps * kGroups) + p.coef_part * kTaps * kGroups;
    const int g = c / kGs;
    const float c0 = p.coef_f32 ? rb(p.coef_f32[cb + g]) : bf2f(p.coef[cb + g]);
    float v = (bf2f(p.base[c]) + c0) * src_val(p, r, c);
    if (j > 0) {
        const float c1 = p.coef_f32 ? rb(p.coef_f32[cb + kGroups + g]) : bf2f(p.coef[cb + kGroups + g]);
        v = fmaf(bf2f(p.base[kHidden + c]) + c1, src_val(p, r - 1, c), v);
    }
    return rb(v);
}

// ------------------------------------------------------------------------------------------------ embed
// Row 0 of a sequence: rms(embed[anchor]) * embed_norm; rows 1..7: the mask row. dh = the row; x = rms(dh) * norm_w.
__global__ void __launch_bounds__(kThreads) dfl2_embed_kernel(const dflash2_fast_params p) {
    __shared__ float red[8];
    const int j = blockIdx.x, seq = blockIdx.y, t = threadIdx.x;
    const int row = seq * kBlock + j;
    float v[kPerT], en[kPerT], nw[kPerT];
    const uint16_t* e = j == 0 ? p.embed + size_t(p.anchor[seq]) * kHidden : p.mask_row;
    for (int m = 0; m < kPerT; ++m) {
        const int c = t + m * kThreads;
        v[m] = bf2f(e[c]);
        en[m] = j == 0 ? bf2f(p.embed_norm[c]) : 0.0f;
        nw[m] = bf2f(p.norm_w[c]);
    }
    if (j == 0) {
        float ss = 0.0f;
        for (int m = 0; m < kPerT; ++m) ss = fmaf(v[m], v[m], ss);
        const float inv = rsqrtf(block_sum256(ss, red) / float(kHidden) + p.eps2);
        for (int m = 0; m < kPerT; ++m) v[m] = rb(v[m] * inv * en[m]);
    }
    float* dh = p.dh + size_t(row) * kHidden;
    float ss = 0.0f;
    for (int m = 0; m < kPerT; ++m) {
        dh[t + m * kThreads] = v[m];
        ss = fmaf(v[m], v[m], ss);
    }
    const float inv = rsqrtf(block_sum256(ss, red) / float(kHidden) + p.eps);
    uint16_t* x = p.x + size_t(row) * kHidden;
    float* xf = p.x_f32 ? p.x_f32 + size_t(row) * kHidden : nullptr;
    for (int m = 0; m < kPerT; ++m) {
        const float xv = v[m] * inv * nw[m];
        x[t + m * kThreads] = f2bf(xv);
        if (xf) xf[t + m * kThreads] = rb(xv);
    }
}

// ------------------------------------------------------------------------------------------------ conv kernels
// dst = conv(src) with coefficient part coef_part.
__global__ void __launch_bounds__(kThreads) dfl2_conv_kernel(const dflash2_fast_params p) {
    const int j = blockIdx.x, seq = blockIdx.y, t = threadIdx.x;
    const int r = seq * kBlock + j;
    uint16_t* dst = p.dst + size_t(r) * kHidden;
    float* dstf = p.dst_f32 ? p.dst_f32 + size_t(r) * kHidden : nullptr;
    for (int c = t; c < kHidden; c += kThreads) {
        const float cv = conv_at(p, r, j, c);
        dst[c] = f2bf(cv);
        if (dstf) dstf[c] = cv;
    }
}

// dh = bf16(conv(src) + dh); x = rms(dh) * norm_w (norm_w null: the residual only).
__global__ void __launch_bounds__(kThreads) dfl2_conv_add_norm_kernel(const dflash2_fast_params p) {
    __shared__ float red[8];
    const int j = blockIdx.x, seq = blockIdx.y, t = threadIdx.x;
    const int r = seq * kBlock + j;
    float* dh = p.dh + size_t(r) * kHidden;
    float row[kPerT], ss = 0.0f;
    for (int m = 0; m < kPerT; ++m) {
        const int c = t + m * kThreads;
        const float o = rb(conv_at(p, r, j, c) + dh[c]);
        dh[c] = o;
        row[m] = o;
        ss = fmaf(o, o, ss);
    }
    if (!p.norm_w) return;
    const float inv = rsqrtf(block_sum256(ss, red) / float(kHidden) + p.eps);
    uint16_t* x = p.x + size_t(r) * kHidden;
    float* xf = p.x_f32 ? p.x_f32 + size_t(r) * kHidden : nullptr;
    for (int m = 0; m < kPerT; ++m) {
        const int c = t + m * kThreads;
        const float xv = row[m] * inv * bf2f(p.norm_w[c]);
        x[c] = f2bf(xv);
        if (xf) xf[c] = rb(xv);
    }
}

// ------------------------------------------------------------------------------------------------ qk
// grid (8 rows, n_seq), 8 warps over the 48 heads: q / k head RMSNorm + RoPE at pos + j; the k and v heads into the
// ring of `layer` at their slots. v is stored as is.
__global__ void __launch_bounds__(kThreads) dfl2_qk_kernel(const dflash2_fast_params p) {
    const int j = blockIdx.x, seq = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = seq * kBlock + j;
    const int pos = p.pos[seq] + j;
    float cs[4], sn[4], qn[4], kn[4];
    rope_pre(pos, p.theta, cs, sn);
    for (int t = 0; t < 4; ++t) {
        qn[t] = bf2f(p.q_norm[4 * lane + t]);
        kn[t] = bf2f(p.k_norm[4 * lane + t]);
    }
    const uint16_t* row = p.qkv + size_t(r) * kQkvHeads * kHd;
    const size_t kvb = (size_t(p.layer) * kv_stride(p) + (p.seq_map ? p.seq_map[seq] : seq)) * 2 * kKv * size_t(p.ring) * kHd;
    const int slot = slot_of(pos, p.ring);
    for (int h = warp; h < kQkvHeads; h += 8) {
        float v[4];
        if (p.qkv_f32) {
            const float4 fv = *reinterpret_cast<const float4*>(p.qkv_f32 + (size_t(r) * kQkvHeads + h) * kHd + 4 * lane);
            v[0] = rb(fv.x); v[1] = rb(fv.y); v[2] = rb(fv.z); v[3] = rb(fv.w);
        } else {
            const uint2 raw = *reinterpret_cast<const uint2*>(row + h * kHd + 4 * lane);
            v[0] = lo_bf(raw.x); v[1] = hi_bf(raw.x); v[2] = lo_bf(raw.y); v[3] = hi_bf(raw.y);
        }
        uint16_t* out;
        if (h < kQ) {
            head_norm_rope_pre(v, qn, cs, sn, p.eps);
            out = p.q_out + size_t(r) * kQ * kHd + h * kHd;
        } else {
            // k heads 0..7 (K half of the ring) and v heads 8..15 (V half): ring head index h - 32
            if (h < kQ + kKv) head_norm_rope_pre(v, kn, cs, sn, p.eps);
            out = p.kv + kvb + (size_t(h - kQ) * p.ring + slot) * kHd;
        }
        uint2 o;
        o.x = pack_bf(v[0], v[1]);
        o.y = pack_bf(v[2], v[3]);
        *reinterpret_cast<uint2*>(out + 4 * lane) = o;
    }
}

// ------------------------------------------------------------------------------------------------ attention
// grid (8 kv heads, n_seq), 256 threads = 8 groups of 8 lanes; thread (r = t / 8, g = t % 8): query row r of the
// head (block row j = r / 4, query head 4 h + r % 4), the 8 keys g + 8 i of each 64-key tile and the 16 dims
// g * 16 .. +15 of the output. Keys of row j: [max(0, start + j - window), start + 8), i.e. the window left of the
// query and all 8 block rows (bidirectional inside the block). FP32 scores and accumulation; P in FP32 in LDS.
constexpr int kAttRows = kBlock * (kQ / kKv);  // 32 query rows per KV head
constexpr int kAttKeys = 64;
constexpr int kAttLd = kHd + 8;                // LDS row stride (BF16 elements): padded against bank conflicts
constexpr int kAttPLd = kAttKeys + 4;          // LDS row stride of P (FP32)

__global__ void __launch_bounds__(kThreads) dfl2_attention_kernel(const dflash2_fast_params p) {
    __shared__ __align__(16) uint16_t qs[kAttRows * kAttLd];
    __shared__ __align__(16) uint16_t ks[kAttKeys * kAttLd];
    __shared__ __align__(16) uint16_t vs[kAttKeys * kAttLd];
    __shared__ float ps[kAttRows * kAttPLd];
    const int h = blockIdx.x, seq = blockIdx.y, t = threadIdx.x;
    const int r = t >> 3, g = t & 7, j = r >> 2, a = r & 3;
    const int start = p.pos[seq], hi = start + kBlock;
    const int lo = max(0, start - p.window);
    const int rlo = max(0, start + j - p.window);
    const size_t kvb = (size_t(p.layer) * kv_stride(p) + (p.seq_map ? p.seq_map[seq] : seq)) * 2 * kKv * size_t(p.ring) * kHd;
    const uint16_t* Kh = p.kv + kvb + size_t(h) * p.ring * kHd;
    const uint16_t* Vh = p.kv + kvb + size_t(kKv + h) * p.ring * kHd;

    for (int i = t; i < kAttRows * 16; i += kThreads) {
        const int rr = i >> 4, part = i & 15;
        const int jj = rr >> 2, aa = rr & 3;
        *reinterpret_cast<uint4*>(qs + rr * kAttLd + part * 8) =
            *reinterpret_cast<const uint4*>(p.q_out + size_t(seq * kBlock + jj) * kQ * kHd + (kQ / kKv * h + aa) * kHd +
                                            part * 8);
    }

    const float sl2 = 0.08838834764831845f * 1.4426950408889634f;   // 1 / sqrt(128) * log2(e)
    float acc[16];
    for (int d = 0; d < 16; ++d) acc[d] = 0.0f;
    float m = -INFINITY, l = 0.0f;

    for (int k0 = lo; k0 < hi; k0 += kAttKeys) {
        __syncthreads();                                  // previous tile's P @ V done; Q staged (first tile)
        for (int i = t; i < kAttKeys * 16; i += kThreads) {
            const int kr = i >> 4, part = i & 15, key = k0 + kr;
            uint4 kv4 = make_uint4(0u, 0u, 0u, 0u), vv4 = make_uint4(0u, 0u, 0u, 0u);
            if (key < hi) {
                const int sl = slot_of(key, p.ring);
                kv4 = *reinterpret_cast<const uint4*>(Kh + size_t(sl) * kHd + part * 8);
                vv4 = *reinterpret_cast<const uint4*>(Vh + size_t(sl) * kHd + part * 8);
            }
            *reinterpret_cast<uint4*>(ks + kr * kAttLd + part * 8) = kv4;
            *reinterpret_cast<uint4*>(vs + kr * kAttLd + part * 8) = vv4;
        }
        __syncthreads();

        float sc[8];
        float mt = -INFINITY;
        for (int i = 0; i < 8; ++i) {
            const int kk = g + 8 * i, key = k0 + kk;
            float x = -INFINITY;
            if (key >= rlo && key < hi) {
                float dot = 0.0f;
                for (int d8 = 0; d8 < 16; ++d8)
                    dot = dot8(dot, *reinterpret_cast<const uint4*>(qs + r * kAttLd + 8 * d8),
                               *reinterpret_cast<const uint4*>(ks + kk * kAttLd + 8 * d8));
                x = dot * sl2;
            }
            sc[i] = x;
            mt = fmaxf(mt, x);
        }
        for (int o = 1; o <= 4; o <<= 1) mt = fmaxf(mt, __shfl_xor(mt, o, 32));   // the row's 8 lanes
        const float mn = fmaxf(m, mt);
        const float mu = mn == -INFINITY ? 0.0f : mn;
        const float alpha = exp2f(m - mu);
        l *= alpha;
        for (int d = 0; d < 16; ++d) acc[d] *= alpha;
        float ls = 0.0f;
        for (int i = 0; i < 8; ++i) {
            const float pv = sc[i] == -INFINITY ? 0.0f : exp2f(sc[i] - mu);
            ps[r * kAttPLd + g + 8 * i] = pv;
            ls += pv;
        }
        for (int o = 1; o <= 4; o <<= 1) ls += __shfl_xor(ls, o, 32);
        l += ls;
        m = mn;
        __syncthreads();
        for (int kk = 0; kk < kAttKeys; ++kk) {
            const float pk = ps[r * kAttPLd + kk];
            const uint16_t* vrow = vs + kk * kAttLd + g * 16;
            const uint4 v0 = *reinterpret_cast<const uint4*>(vrow);
            const uint4 v1 = *reinterpret_cast<const uint4*>(vrow + 8);
            acc[0] = fmaf(pk, lo_bf(v0.x), acc[0]);   acc[1] = fmaf(pk, hi_bf(v0.x), acc[1]);
            acc[2] = fmaf(pk, lo_bf(v0.y), acc[2]);   acc[3] = fmaf(pk, hi_bf(v0.y), acc[3]);
            acc[4] = fmaf(pk, lo_bf(v0.z), acc[4]);   acc[5] = fmaf(pk, hi_bf(v0.z), acc[5]);
            acc[6] = fmaf(pk, lo_bf(v0.w), acc[6]);   acc[7] = fmaf(pk, hi_bf(v0.w), acc[7]);
            acc[8] = fmaf(pk, lo_bf(v1.x), acc[8]);   acc[9] = fmaf(pk, hi_bf(v1.x), acc[9]);
            acc[10] = fmaf(pk, lo_bf(v1.y), acc[10]); acc[11] = fmaf(pk, hi_bf(v1.y), acc[11]);
            acc[12] = fmaf(pk, lo_bf(v1.z), acc[12]); acc[13] = fmaf(pk, hi_bf(v1.z), acc[13]);
            acc[14] = fmaf(pk, lo_bf(v1.w), acc[14]); acc[15] = fmaf(pk, hi_bf(v1.w), acc[15]);
        }
    }

    // every row has at least its own key (start + j), so l > 0
    const float inv = 1.0f / l;
    uint4 o0, o1;
    o0.x = pack_bf(acc[0] * inv, acc[1] * inv);   o0.y = pack_bf(acc[2] * inv, acc[3] * inv);
    o0.z = pack_bf(acc[4] * inv, acc[5] * inv);   o0.w = pack_bf(acc[6] * inv, acc[7] * inv);
    o1.x = pack_bf(acc[8] * inv, acc[9] * inv);   o1.y = pack_bf(acc[10] * inv, acc[11] * inv);
    o1.z = pack_bf(acc[12] * inv, acc[13] * inv); o1.w = pack_bf(acc[14] * inv, acc[15] * inv);
    uint16_t* dst = p.attn_out + (size_t(seq * kBlock + j) * kQ + kQ / kKv * h + a) * kHd + g * 16;
    *reinterpret_cast<uint4*>(dst) = o0;
    *reinterpret_cast<uint4*>(dst + 8) = o1;
    if (p.att_f32) {
        float* df = p.att_f32 + (size_t(seq * kBlock + j) * kQ + kQ / kKv * h + a) * kHd + g * 16;
        for (int d = 0; d < 16; ++d) df[d] = rb(acc[d] * inv);
    }
}

// ------------------------------------------------------------------------------------------------ attention, split-K
// Flash decoding over the keys. Grid (S splits, 8 kv heads, n_seq), the thread map and the tile math of
// dfl2_attention_kernel. Split sp of a sequence covers keys [lo + sp * kAttSplit, min(. + kAttSplit, hi)) and writes
// the unnormalized partial of its 32 rows: pml = (m, l), with m the running max of the log2-domain scores, and
// pacc = sum exp2(s - m) v. An empty split writes (-inf, 0, 0). dfl2_attn_combine_kernel merges the S partials by
// log-sum-exp, which gives the same softmax as the single-pass kernel up to fp32 summation order.
constexpr int kAttSplit = 256;   // keys per split (4 tiles of kAttKeys)

// the 1024 (key, 16-byte part) items of a tile: 4 per thread, loaded to registers before they are stored to LDS
__device__ __forceinline__ void attn_fetch(const uint16_t* Kh, const uint16_t* Vh, int ring, int k0, int k_end, int t,
                                           uint4 (&kr)[4], uint4 (&vr)[4]) {
    for (int q = 0; q < 4; ++q) {
        const int i = t + q * kThreads, kk = i >> 4, part = i & 15, key = k0 + kk;
        kr[q] = make_uint4(0u, 0u, 0u, 0u);
        vr[q] = kr[q];
        if (key < k_end) {
            const size_t off = size_t(slot_of(key, ring)) * kHd + part * 8;
            kr[q] = *reinterpret_cast<const uint4*>(Kh + off);
            vr[q] = *reinterpret_cast<const uint4*>(Vh + off);
        }
    }
}
__device__ __forceinline__ void attn_store(uint16_t* ks, uint16_t* vs, int t, const uint4 (&kr)[4], const uint4 (&vr)[4]) {
    for (int q = 0; q < 4; ++q) {
        const int i = t + q * kThreads, kk = i >> 4, part = i & 15;
        *reinterpret_cast<uint4*>(ks + kk * kAttLd + part * 8) = kr[q];
        *reinterpret_cast<uint4*>(vs + kk * kAttLd + part * 8) = vr[q];
    }
}

__global__ void __launch_bounds__(kThreads) dfl2_attn_split_kernel(const dflash2_fast_params p, float* pacc, float* pml,
                                                                   int S) {
    __shared__ __align__(16) uint16_t qs[kAttRows * kAttLd];
    __shared__ __align__(16) uint16_t ks[kAttKeys * kAttLd];
    __shared__ __align__(16) uint16_t vs[kAttKeys * kAttLd];
    __shared__ float ps[kAttRows * kAttPLd];
    const int sp = blockIdx.x, h = blockIdx.y, seq = blockIdx.z, t = threadIdx.x;
    const int r = t >> 3, g = t & 7, j = r >> 2, a = r & 3;
    const int start = p.pos[seq], hi = start + kBlock;
    const int lo = max(0, start - p.window);
    const int rlo = max(0, start + j - p.window);
    const int k_begin = lo + sp * kAttSplit;
    const int k_end = min(k_begin + kAttSplit, hi);
    const size_t kvb = (size_t(p.layer) * kv_stride(p) + (p.seq_map ? p.seq_map[seq] : seq)) * 2 * kKv * size_t(p.ring) * kHd;
    const uint16_t* Kh = p.kv + kvb + size_t(h) * p.ring * kHd;
    const uint16_t* Vh = p.kv + kvb + size_t(kKv + h) * p.ring * kHd;
    const size_t unit = (size_t(seq) * kKv + h) * S + sp;   // (sequence, kv head, split)

    float acc[16];
    for (int d = 0; d < 16; ++d) acc[d] = 0.0f;
    float m = -INFINITY, l = 0.0f;

    if (k_begin < k_end) {   // block-uniform
        for (int i = t; i < kAttRows * 16; i += kThreads) {
            const int rr = i >> 4, part = i & 15;
            const int jj = rr >> 2, aa = rr & 3;
            *reinterpret_cast<uint4*>(qs + rr * kAttLd + part * 8) =
                *reinterpret_cast<const uint4*>(p.q_out + size_t(seq * kBlock + jj) * kQ * kHd + (kQ / kKv * h + aa) * kHd +
                                                part * 8);
        }
        const float sl2 = 0.08838834764831845f * 1.4426950408889634f;   // 1 / sqrt(128) * log2(e)
        uint4 kr[4], vr[4];
        attn_fetch(Kh, Vh, p.ring, k_begin, k_end, t, kr, vr);

        for (int k0 = k_begin; k0 < k_end; k0 += kAttKeys) {
            __syncthreads();                              // previous tile's P @ V done; Q staged (first tile)
            attn_store(ks, vs, t, kr, vr);
            __syncthreads();
            if (k0 + kAttKeys < k_end) attn_fetch(Kh, Vh, p.ring, k0 + kAttKeys, k_end, t, kr, vr);   // in flight

            float sc[8];
            float mt = -INFINITY;
            for (int i = 0; i < 8; ++i) {
                const int kk = g + 8 * i, key = k0 + kk;
                float x = -INFINITY;
                if (key >= rlo && key < k_end) {
                    float dot = 0.0f;
                    for (int d8 = 0; d8 < 16; ++d8)
                        dot = dot8(dot, *reinterpret_cast<const uint4*>(qs + r * kAttLd + 8 * d8),
                                   *reinterpret_cast<const uint4*>(ks + kk * kAttLd + 8 * d8));
                    x = dot * sl2;
                }
                sc[i] = x;
                mt = fmaxf(mt, x);
            }
            for (int o = 1; o <= 4; o <<= 1) mt = fmaxf(mt, __shfl_xor(mt, o, 32));
            const float mn = fmaxf(m, mt);
            const float mu = mn == -INFINITY ? 0.0f : mn;
            const float alpha = exp2f(m - mu);
            l *= alpha;
            for (int d = 0; d < 16; ++d) acc[d] *= alpha;
            float ls = 0.0f;
            for (int i = 0; i < 8; ++i) {
                const float pv = sc[i] == -INFINITY ? 0.0f : exp2f(sc[i] - mu);
                ps[r * kAttPLd + g + 8 * i] = pv;
                ls += pv;
            }
            for (int o = 1; o <= 4; o <<= 1) ls += __shfl_xor(ls, o, 32);
            l += ls;
            m = mn;
            __syncthreads();
            for (int kk = 0; kk < kAttKeys; ++kk) {
                const float pk = ps[r * kAttPLd + kk];
                const uint16_t* vrow = vs + kk * kAttLd + g * 16;
                const uint4 v0 = *reinterpret_cast<const uint4*>(vrow);
                const uint4 v1 = *reinterpret_cast<const uint4*>(vrow + 8);
                acc[0] = fmaf(pk, lo_bf(v0.x), acc[0]);   acc[1] = fmaf(pk, hi_bf(v0.x), acc[1]);
                acc[2] = fmaf(pk, lo_bf(v0.y), acc[2]);   acc[3] = fmaf(pk, hi_bf(v0.y), acc[3]);
                acc[4] = fmaf(pk, lo_bf(v0.z), acc[4]);   acc[5] = fmaf(pk, hi_bf(v0.z), acc[5]);
                acc[6] = fmaf(pk, lo_bf(v0.w), acc[6]);   acc[7] = fmaf(pk, hi_bf(v0.w), acc[7]);
                acc[8] = fmaf(pk, lo_bf(v1.x), acc[8]);   acc[9] = fmaf(pk, hi_bf(v1.x), acc[9]);
                acc[10] = fmaf(pk, lo_bf(v1.y), acc[10]); acc[11] = fmaf(pk, hi_bf(v1.y), acc[11]);
                acc[12] = fmaf(pk, lo_bf(v1.z), acc[12]); acc[13] = fmaf(pk, hi_bf(v1.z), acc[13]);
                acc[14] = fmaf(pk, lo_bf(v1.w), acc[14]); acc[15] = fmaf(pk, hi_bf(v1.w), acc[15]);
            }
        }
    }

    float* dst = pacc + (unit * kAttRows + r) * kHd + g * 16;
    for (int d = 0; d < 16; d += 4)
        *reinterpret_cast<float4*>(dst + d) = make_float4(acc[d], acc[d + 1], acc[d + 2], acc[d + 3]);
    if (g == 0) {
        pml[(unit * kAttRows + r) * 2] = m;
        pml[(unit * kAttRows + r) * 2 + 1] = l;
    }
}

// grid (8 kv heads, n_seq), 256 threads (the thread map of dfl2_attention_kernel): merges the S partials of each row
__global__ void __launch_bounds__(kThreads) dfl2_attn_combine_kernel(const dflash2_fast_params p, const float* pacc,
                                                                     const float* pml, int S) {
    const int h = blockIdx.x, seq = blockIdx.y, t = threadIdx.x;
    const int r = t >> 3, g = t & 7, j = r >> 2, a = r & 3;
    const size_t base = (size_t(seq) * kKv + h) * S;
    float M = -INFINITY;
    for (int sp = 0; sp < S; ++sp) M = fmaxf(M, pml[((base + sp) * kAttRows + r) * 2]);
    const float mu = M == -INFINITY ? 0.0f : M;
    float L = 0.0f;
    float acc[16];
    for (int d = 0; d < 16; ++d) acc[d] = 0.0f;
    for (int sp = 0; sp < S; ++sp) {
        const size_t u = (base + sp) * kAttRows + r;
        const float w = exp2f(pml[u * 2] - mu);   // 0 for an empty split (m = -inf)
        L += w * pml[u * 2 + 1];
        const float4* src = reinterpret_cast<const float4*>(pacc + u * kHd + g * 16);
        for (int d4 = 0; d4 < 4; ++d4) {
            const float4 v = src[d4];
            acc[4 * d4 + 0] += w * v.x;
            acc[4 * d4 + 1] += w * v.y;
            acc[4 * d4 + 2] += w * v.z;
            acc[4 * d4 + 3] += w * v.w;
        }
    }
    // every row has at least its own key (start + j), so L > 0
    const float inv = 1.0f / L;
    uint4 o0, o1;
    o0.x = pack_bf(acc[0] * inv, acc[1] * inv);   o0.y = pack_bf(acc[2] * inv, acc[3] * inv);
    o0.z = pack_bf(acc[4] * inv, acc[5] * inv);   o0.w = pack_bf(acc[6] * inv, acc[7] * inv);
    o1.x = pack_bf(acc[8] * inv, acc[9] * inv);   o1.y = pack_bf(acc[10] * inv, acc[11] * inv);
    o1.z = pack_bf(acc[12] * inv, acc[13] * inv); o1.w = pack_bf(acc[14] * inv, acc[15] * inv);
    uint16_t* dst = p.attn_out + (size_t(seq * kBlock + j) * kQ + kQ / kKv * h + a) * kHd + g * 16;
    *reinterpret_cast<uint4*>(dst) = o0;
    *reinterpret_cast<uint4*>(dst + 8) = o1;
    if (p.att_f32) {
        float* df = p.att_f32 + (size_t(seq * kBlock + j) * kQ + kQ / kKv * h + a) * kHd + g * 16;
        for (int d = 0; d < 16; ++d) df[d] = rb(acc[d] * inv);
    }
}

// ------------------------------------------------------------------------------------------------ silu
// act[i] = bf16(silu(gu[gate]) * gu[up]) for the rows of all sequences; i = row-local (j * inter + c).
__global__ void __launch_bounds__(kThreads) dfl2_silu_kernel(const dflash2_fast_params p) {
    const int seq = blockIdx.y;
    const int i = blockIdx.x * kThreads + threadIdx.x;
    if (i >= kBlock * p.inter) return;
    const int j = i / p.inter, c = i % p.inter;
    const size_t row = size_t(seq * kBlock + j) * 2 * p.inter;
    float g, u;
    if (p.gu_f32) {
        g = rb(p.gu_f32[row + c]);
        u = rb(p.gu_f32[row + p.inter + c]);
    } else {
        g = bf2f(p.gu[row + c]);
        u = bf2f(p.gu[row + p.inter + c]);
    }
    const float a = rb(g / (1.0f + __expf(-g))) * u;
    const size_t o = size_t(seq) * kBlock * p.inter + i;
    p.act[o] = f2bf(a);
    if (p.act_f32) p.act_f32[o] = rb(a);
}

// ------------------------------------------------------------------------------------------------ context
// grid (rows, layers, n_seq), 8 warps = 8 KV heads: row j of the context projections kvc (FP32): k head RMSNorm +
// RoPE and v into the ring of `layer` at pos - count - count_add + j.
__global__ void __launch_bounds__(kThreads) dfl2_ctx_write_kernel(const dflash2_fast_params p) {
    const int j = blockIdx.x, l = blockIdx.y, seq = blockIdx.z;
    const int h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pos = p.pos[seq] - (p.count ? p.count[seq] : 0) - p.count_add + j;
    const float* kvc = p.kvc + (size_t(l) * p.n_seq + seq) * p.rows * (2 * kKv * kHd) + size_t(j) * (2 * kKv * kHd);
    float k[4], v[4], cs[4], sn[4], wk[4];
    for (int t = 0; t < 4; ++t) {
        k[t] = rb(kvc[h * kHd + 4 * lane + t]);
        v[t] = rb(kvc[(kKv + h) * kHd + 4 * lane + t]);
        wk[t] = bf2f(p.k_norm_l[l][4 * lane + t]);
    }
    rope_pre(pos, p.theta, cs, sn);
    head_norm_rope_pre(k, wk, cs, sn, p.eps);
    const size_t kvb = (size_t(l) * kv_stride(p) + seq) * 2 * kKv * size_t(p.ring) * kHd;
    const int slot = slot_of(pos, p.ring);
    uint2 ko, vo;
    ko.x = pack_bf(k[0], k[1]);
    ko.y = pack_bf(k[2], k[3]);
    vo.x = pack_bf(v[0], v[1]);
    vo.y = pack_bf(v[2], v[3]);
    *reinterpret_cast<uint2*>(p.kv + kvb + (size_t(h) * p.ring + slot) * kHd + 4 * lane) = ko;
    *reinterpret_cast<uint2*>(p.kv + kvb + (size_t(kKv + h) * p.ring + slot) * kHd + 4 * lane) = vo;
}

// ------------------------------------------------------------------------------------------------ select
// grid (n_seq), 16 warps (one per candidate). Step e: predecessor = the anchor (e = 0) or the previous step's
// choice; score_c = softcap(logit_c + bf16(sum_r bf16(pred[r] hp[e][r]) succ_c[r])); the best score is chosen.
__global__ void __launch_bounds__(512) dfl2_select_kernel(const dflash2_fast_params p) {
    __shared__ float hp_s[kRank];
    __shared__ float sc[kTopK];
    __shared__ int chosen;
    const int seq = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int pred = p.anchor[seq];
    for (int e = 0; e < kMask; ++e) {
        const int mrow = seq * kMask + e;
        const uint16_t* hrow = p.hp + size_t(mrow) * kRank;
        const uint16_t* prow = p.pred_cb + size_t(pred) * kRank;
        for (int r = threadIdx.x; r < kRank; r += 512) {
            const float hv = p.hp_f32 ? rb(p.hp_f32[size_t(mrow) * kRank + r]) : bf2f(hrow[r]);
            hp_s[r] = rb(hv * bf2f(prow[r]));
        }
        __syncthreads();
        const int c = int(p.cand[mrow * kTopK + warp]);
        const uint16_t* srow = p.succ_cb + size_t(c) * kRank;
        float s = 0.0f;
        for (int r = lane; r < kRank; r += 32) s = fmaf(hp_s[r], bf2f(srow[r]), s);
        s = warp_sum(s);
        if (lane == 0) sc[warp] = p.softcap * tanhf((p.vals[mrow * kTopK + warp] + rb(s)) / p.softcap);
        __syncthreads();
        if (threadIdx.x == 0) {
            int best = 0;
            for (int i = 1; i < kTopK; ++i)
                if (sc[i] > sc[best]) best = i;
            chosen = int(p.cand[mrow * kTopK + best]);
            p.drafts[mrow] = chosen;
        }
        __syncthreads();
        pred = chosen;
    }
}

// ------------------------------------------------------------------------------------------------ top 16
// Order of candidates: larger value first, lower id first on equal values.
__device__ __forceinline__ bool dfl2_better(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }

// order-preserving key of dfl2_better (larger key = better; -0 as +0)
__device__ __forceinline__ uint32_t dfl2_top_key(float v) {
    uint32_t u = __float_as_uint(v);
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// insert (v, i) into the wave's sorted list (lanes 0..15 hold entries 0..15, best first)
__device__ __forceinline__ void dfl2_warp_insert(float& lv, int& li, float v, int i) {
    const int lane = threadIdx.x & 31;
    const bool after = lane < 16 && dfl2_better(lv, li, v, i);     // entries that stay above
    const int at = __popc(ballot32(after) & 0xffffu);             // insert position
    const float pv = __shfl_up(lv, 1, 32);
    const int pi = __shfl_up(li, 1, 32);
    if (lane < 16 && lane > at) { lv = pv; li = pi; }
    if (lane == at && at < 16) { lv = v; li = i; }
}

// one round of a wave merge: all lanes get the best (v, i) over the wave; returns whether this lane holds it
__device__ __forceinline__ bool dfl2_warp_best(float v, int i, float& gv, int& gi) {
    const uint32_t key = dfl2_top_key(v);
    const uint32_t mk = warp_max_u32(key);
    gi = int(warp_min_u32(key == mk ? uint32_t(i) : 0xffffffffu));
    const bool mine = key == mk && i == gi;
    gv = __shfl(v, __ffs(ballot32(mine)) - 1, 32);
    return mine;
}

// phase 1: grid (rows = 7 * n_seq, kTopBlocks), 8 warps: each warp keeps its chunk's top 16 on lanes 0..15 and the
// chunk's (max, sum of exp); warp 0 merges the 8 warps and writes the block's partial into top_part.
__global__ void __launch_bounds__(kThreads) dfl2_top1_kernel(const dflash2_fast_params p) {
    __shared__ float wv[8][16], wm[8], ws[8];
    __shared__ int wi[8][16];
    const int row = blockIdx.x, b = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int V = p.vocab;
    const int per = (V + kTopBlocks - 1) / kTopBlocks;
    const int lo = b * per, hi = min(V, lo + per);
    const float* x = p.logits + size_t(row) * (p.logits_ld > 0 ? p.logits_ld : V);
    float lv = -INFINITY, m = -INFINITY, sum = 0.0f;
    int li = 1 << 30;
    for (int base = lo + warp * 32; base < hi; base += 8 * 32) {
        const int i = base + lane;
        const float v = i < hi ? x[i] : -INFINITY;
        if (v > m) { sum = sum * __expf(m - v) + 1.0f; m = v; }
        else if (v != -INFINITY) { sum += __expf(v - m); }
        const float th = __shfl(lv, 15, 32);
        const int ti = __shfl(li, 15, 32);
        unsigned c = ballot32(i < hi && dfl2_better(v, i, th, ti));
        while (c) {
            const int src = __ffs(c) - 1;
            c &= c - 1;
            const float cv = __shfl(v, src, 32);
            const int ci = __shfl(i, src, 32);
            dfl2_warp_insert(lv, li, cv, ci);
        }
    }
    const float wmx = warp_max(m);
    const float wsum = warp_sum(m == -INFINITY ? 0.0f : sum * __expf(m - wmx));
    if (lane < 16) { wv[warp][lane] = lv; wi[warp][lane] = li; }
    if (lane == 0) { wm[warp] = wmx; ws[warp] = wsum; }
    __syncthreads();
    if (warp != 0) return;
    // warp 0 merges the 8 lists: lane l holds candidates 4 l .. 4 l + 3 of the 128
    float cv[4];
    int ci[4];
    for (int k = 0; k < 4; ++k) {
        const int e = lane * 4 + k;
        cv[k] = wv[e / 16][e % 16];
        ci[k] = wi[e / 16][e % 16];
    }
    float* outv = p.top_part + (size_t(row) * kTopBlocks + b) * kTopStride;
    int* outi = reinterpret_cast<int*>(outv);
    for (int r = 0; r < kTopK; ++r) {
        float bv = -INFINITY;
        int bi = 1 << 30, bk = -1;
        for (int k = 0; k < 4; ++k)
            if (dfl2_better(cv[k], ci[k], bv, bi)) { bv = cv[k]; bi = ci[k]; bk = k; }
        float gv = bv;
        int gi = bi;
        for (int o = 16; o >= 1; o >>= 1) {
            const float ov = __shfl_xor(gv, o, 32);
            const int oi = __shfl_xor(gi, o, 32);
            if (dfl2_better(ov, oi, gv, gi)) { gv = ov; gi = oi; }
        }
        if (bk >= 0 && bi == gi && bv == gv) { cv[bk] = -INFINITY; ci[bk] = 1 << 30; }
        if (lane == 0) { outv[2 * r] = gv; outi[2 * r + 1] = gi; }
    }
    if (lane == 0) {
        float M = wm[0];
        for (int w = 1; w < 8; ++w) M = fmaxf(M, wm[w]);
        float S = 0.0f;
        for (int w = 0; w < 8; ++w) S += wm[w] == -INFINITY ? 0.0f : ws[w] * __expf(wm[w] - M);
        outv[2 * kTopK] = M;
        outv[2 * kTopK + 1] = S;
    }
}

// phase 2: grid (rows), one wave per row: the kTopBlocks sorted lists merged to the top 16; the largest probability.
__global__ void __launch_bounds__(32) dfl2_top2_kernel(const dflash2_fast_params p) {
    __shared__ float sv[32 * 32];
    __shared__ int si[32 * 32];
    const int row = blockIdx.x, lane = threadIdx.x;
    const float* part = p.top_part + size_t(row) * kTopBlocks * kTopStride;
    const int* parti = reinterpret_cast<const int*>(part);
    constexpr int kPer = kTopBlocks * kTopK / 32;   // 32 candidates per lane (2 lists)
    float cv[kPer];
    int ci[kPer];
    for (int k = 0; k < kPer; ++k) {
        const int e = lane * kPer + k, blk = e / kTopK, jj = e % kTopK;
        cv[k] = part[blk * kTopStride + 2 * jj];
        ci[k] = parti[blk * kTopStride + 2 * jj + 1];
    }
    float M = -INFINITY;
    for (int blk = lane; blk < kTopBlocks; blk += 32) M = fmaxf(M, part[blk * kTopStride + 2 * kTopK]);
    M = warp_max(M);
    float S = 0.0f;
    for (int blk = lane; blk < kTopBlocks; blk += 32) {
        const float bm = part[blk * kTopStride + 2 * kTopK];
        if (bm != -INFINITY) S += part[blk * kTopStride + 2 * kTopK + 1] * __expf(bm - M);
    }
    S = warp_sum(S);
    for (int k = 0; k < kPer; ++k) {
        sv[lane * kPer + k] = cv[k];
        si[lane * kPer + k] = ci[k];
    }
    __syncthreads();
    float* vals = p.top_vals + size_t(row) * kTopK;
    int64_t* ids = p.top_ids + size_t(row) * kTopK;
    float top = -INFINITY;
    int h0 = 0, h1 = 0;
#pragma unroll 1
    for (int r = 0; r < kTopK; ++r) {
        const float v0 = h0 < kTopK ? sv[lane * kPer + h0] : -INFINITY;
        const float v1 = h1 < kTopK ? sv[lane * kPer + kTopK + h1] : -INFINITY;
        const int i0 = h0 < kTopK ? si[lane * kPer + h0] : (1 << 30);
        const int i1 = h1 < kTopK ? si[lane * kPer + kTopK + h1] : (1 << 30);
        const bool first = dfl2_better(v0, i0, v1, i1);
        float gv;
        int gi;
        if (dfl2_warp_best(first ? v0 : v1, first ? i0 : i1, gv, gi)) {
            if (first) ++h0;
            else ++h1;
        }
        if (lane == 0) { vals[r] = gv; ids[r] = int64_t(p.id_map ? p.id_map[gi] : gi); }
        if (r == 0) top = gv;
    }
    if (lane == 0) p.top_prob[row] = __expf(top - (M + logf(S)));
}

}  // namespace

// ------------------------------------------------------------------------------------------------ host launchers
namespace {
inline bool seq_ok(const dflash2_fast_params* p) { return p != nullptr && p->n_seq >= 1; }
inline int launch_status() { return hipGetLastError() == hipSuccess ? DFLASH2_FAST_OK : DFLASH2_FAST_EHIP; }
inline bool block_ok(const dflash2_fast_params* p) {
    return seq_ok(p) && p->ring >= 1 && p->layer >= 0 && p->layer < DFLASH2_FAST_MAX_LAYERS && p->pos && p->kv;
}
}  // namespace

extern "C" int dflash2_fast_embed(const dflash2_fast_params* p, void* st) {
    if (!seq_ok(p) || !p->anchor || !p->embed || !p->embed_norm || !p->mask_row || !p->dh || !p->x || !p->norm_w ||
        !(p->eps > 0.0f) || !(p->eps2 > 0.0f))
        return DFLASH2_FAST_EINVAL;
    dfl2_embed_kernel<<<dim3(kBlock, p->n_seq), dim3(kThreads), 0, static_cast<hipStream_t>(st)>>>(*p);
    return launch_status();
}

extern "C" int dflash2_fast_conv(const dflash2_fast_params* p, void* st) {
    if (!seq_ok(p) || !p->dst || !(p->coef || p->coef_f32) || !p->base || !(p->coef_part == 0 || p->coef_part == 1) ||
        !(p->src || p->src_f32))
        return DFLASH2_FAST_EINVAL;
    dfl2_conv_kernel<<<dim3(kBlock, p->n_seq), dim3(kThreads), 0, static_cast<hipStream_t>(st)>>>(*p);
    return launch_status();
}

extern "C" int dflash2_fast_conv_add_norm(const dflash2_fast_params* p, void* st) {
    if (!seq_ok(p) || !(p->coef || p->coef_f32) || !p->base || !p->dh || !(p->coef_part == 0 || p->coef_part == 1) ||
        !(p->src || p->src_f32) || (p->norm_w && (!p->x || !(p->eps > 0.0f))))
        return DFLASH2_FAST_EINVAL;
    dfl2_conv_add_norm_kernel<<<dim3(kBlock, p->n_seq), dim3(kThreads), 0, static_cast<hipStream_t>(st)>>>(*p);
    return launch_status();
}

extern "C" int dflash2_fast_qk(const dflash2_fast_params* p, void* st) {
    if (!block_ok(p) || !(p->qkv || p->qkv_f32) || !p->q_norm || !p->k_norm || !p->q_out || !(p->theta > 0.0f) || !(p->eps > 0.0f))
        return DFLASH2_FAST_EINVAL;
    dfl2_qk_kernel<<<dim3(kBlock, p->n_seq), dim3(kThreads), 0, static_cast<hipStream_t>(st)>>>(*p);
    return launch_status();
}

namespace {
// per-device scratch for the split-K partials and the check output (grow only)
void * g_att_part[16];
size_t g_att_part_bytes[16];
void * g_att_chk[16];
size_t g_att_chk_bytes[16];
int g_att_check_done = 0;

bool dfl_att_scratch(void ** buf, size_t * have, size_t bytes) {
    if (*have >= bytes) return true;
    void * nb = nullptr;
    if (hipMalloc(&nb, bytes) != hipSuccess) return false;
    if (*buf) {
        (void) hipDeviceSynchronize();
        (void) hipFree(*buf);
    }
    *buf = nb;
    *have = bytes;
    return true;
}

float att_h_bf(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

void dfl_att_split_run(const dflash2_fast_params & p, float * pacc, float * pml, int S, hipStream_t s) {
    dfl2_attn_split_kernel<<<dim3(S, kKv, p.n_seq), dim3(kThreads), 0, s>>>(p, pacc, pml, S);
    dfl2_attn_combine_kernel<<<dim3(kKv, p.n_seq), dim3(kThreads), 0, s>>>(p, pacc, pml, S);
}
}  // namespace

// DFLASH2_FAST_ATT_OLD=1: the single pass kernel (one workgroup per kv head and sequence).
// DFLASH2_FAST_ATT_CHECK=N: the first N calls also run the old kernel and log the max abs diff of attn_out.
extern "C" int dflash2_fast_attention(const dflash2_fast_params* p, void* st) {
    // the row span [start + j - window, start + 8) must not alias in the ring
    if (!block_ok(p) || !p->q_out || !p->attn_out || p->window <= 0 || p->ring < p->window + kBlock)
        return DFLASH2_FAST_EINVAL;
    hipStream_t s = static_cast<hipStream_t>(st);
    static const bool use_old = [] {
        const char * e = getenv("DFLASH2_FAST_ATT_OLD");
        return e != nullptr && e[0] == '1';
    }();
    static const int check_n = [] {
        const char * e = getenv("DFLASH2_FAST_ATT_CHECK");
        return e != nullptr ? atoi(e) : 0;
    }();
    if (use_old) {
        dfl2_attention_kernel<<<dim3(kKv, p->n_seq), dim3(kThreads), 0, s>>>(*p);
        return launch_status();
    }

    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return DFLASH2_FAST_EHIP;
    const int S = (p->window + kBlock + kAttSplit - 1) / kAttSplit;   // splits cover [lo, hi): hi - lo <= window + 8
    const size_t units = size_t(p->n_seq) * kKv * S;
    const size_t acc_n = units * kAttRows * kHd, ml_n = units * kAttRows * 2;
    if (!dfl_att_scratch(&g_att_part[dev], &g_att_part_bytes[dev], (acc_n + ml_n) * sizeof(float)))
        return DFLASH2_FAST_EHIP;
    float * pacc = static_cast<float *>(g_att_part[dev]);
    float * pml = pacc + acc_n;

    if (g_att_check_done >= check_n) {
        dfl_att_split_run(*p, pacc, pml, S, s);
        return launch_status();
    }

    // check: new kernel into attn_out, old kernel into a scratch copy, then compare the bf16 outputs
    const size_t n_out = size_t(p->n_seq) * kBlock * kQ * kHd;
    if (!dfl_att_scratch(&g_att_chk[dev], &g_att_chk_bytes[dev], n_out * sizeof(uint16_t)))
        return DFLASH2_FAST_EHIP;
    dfl_att_split_run(*p, pacc, pml, S, s);
    int rc = launch_status();
    if (rc != DFLASH2_FAST_OK) return rc;
    dflash2_fast_params q = *p;
    q.attn_out = static_cast<uint16_t *>(g_att_chk[dev]);
    q.att_f32 = nullptr;
    dfl2_attention_kernel<<<dim3(kKv, p->n_seq), dim3(kThreads), 0, s>>>(q);
    if ((rc = launch_status()) != DFLASH2_FAST_OK) return rc;
    if (hipStreamSynchronize(s) != hipSuccess) return DFLASH2_FAST_EHIP;
    std::vector<uint16_t> a(n_out), b(n_out);
    if (hipMemcpy(a.data(), p->attn_out, n_out * sizeof(uint16_t), hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(b.data(), g_att_chk[dev], n_out * sizeof(uint16_t), hipMemcpyDeviceToHost) != hipSuccess)
        return DFLASH2_FAST_EHIP;
    double max_diff = 0.0, max_ref = 0.0;
    size_t worst = 0;
    for (size_t i = 0; i < n_out; ++i) {
        const double d = fabs(double(att_h_bf(a[i])) - double(att_h_bf(b[i])));
        if (d > max_diff) {
            max_diff = d;
            worst = i;
        }
        const double v = fabs(double(att_h_bf(b[i])));
        max_ref = v > max_ref ? v : max_ref;
    }
    // index = ((seq * kBlock + j) * kQ + qhead) * kHd + d
    const size_t w_d = worst % kHd, w_q = (worst / kHd) % kQ, w_row = worst / (kHd * kQ);
    fprintf(stderr,
            "dflash2-fast: attention check %d: max abs diff %.3e (max abs ref %.3e, %zu values); worst row %zu "
            "qhead %zu dim %zu: split %.6g old %.6g\n",
            g_att_check_done + 1, max_diff, max_ref, n_out, w_row, w_q, w_d, double(att_h_bf(a[worst])),
            double(att_h_bf(b[worst])));
    ++g_att_check_done;
    return DFLASH2_FAST_OK;
}

extern "C" int dflash2_fast_silu(const dflash2_fast_params* p, void* st) {
    if (!seq_ok(p) || !(p->gu || p->gu_f32) || !p->act || p->inter <= 0) return DFLASH2_FAST_EINVAL;
    const int blocks = (kBlock * p->inter + kThreads - 1) / kThreads;
    dfl2_silu_kernel<<<dim3(blocks, p->n_seq), dim3(kThreads), 0, static_cast<hipStream_t>(st)>>>(*p);
    return launch_status();
}

extern "C" int dflash2_fast_ctx_write(const dflash2_fast_params* p, void* st) {
    if (!seq_ok(p) || p->rows < 1 || p->rows > p->ring || p->layers < 1 ||
        p->layers > DFLASH2_FAST_MAX_LAYERS || !p->kvc || !p->kv || !p->pos || p->ring < 1 ||
        !(p->theta > 0.0f) || !(p->eps > 0.0f))
        return DFLASH2_FAST_EINVAL;
    for (int l = 0; l < p->layers; ++l)
        if (!p->k_norm_l[l]) return DFLASH2_FAST_EINVAL;
    dfl2_ctx_write_kernel<<<dim3(p->rows, p->layers, p->n_seq), dim3(kThreads), 0, static_cast<hipStream_t>(st)>>>(*p);
    return launch_status();
}

extern "C" int dflash2_fast_topk(const dflash2_fast_params* p, void* st) {
    if (!seq_ok(p) || p->vocab < kTopK || !p->logits || !p->top_vals || !p->top_ids || !p->top_prob ||
        !p->top_part)
        return DFLASH2_FAST_EINVAL;
    const int rows = kMask * p->n_seq;
    hipStream_t s = static_cast<hipStream_t>(st);
    dfl2_top1_kernel<<<dim3(rows, kTopBlocks), dim3(kThreads), 0, s>>>(*p);
    dfl2_top2_kernel<<<dim3(rows), dim3(32), 0, s>>>(*p);
    return launch_status();
}

extern "C" int dflash2_fast_select(const dflash2_fast_params* p, void* st) {
    if (!seq_ok(p) || !p->anchor || !p->cand || !p->vals || !(p->hp || p->hp_f32) || !p->pred_cb || !p->succ_cb || !p->drafts ||
        !(p->softcap > 0.0f))
        return DFLASH2_FAST_EINVAL;
    dfl2_select_kernel<<<dim3(p->n_seq), dim3(512), 0, static_cast<hipStream_t>(st)>>>(*p);
    return launch_status();
}

// ------------------------------------------------------------------------------------------------ whole steps
// dflash2_fast_draft_run / dflash2_fast_ctx_run run the FlashRT programs (_inkling2_rtx_dflash2.py: _draft_program,
// _context_calls). Every product is ikf_gemv_multi on an ML8 copy of the BF16 weight (sel_proj stays BF16). The
// engine GEMV reads FP32 x and writes FP32 y, so BF16 activations are converted around each product.
// Locking mirrors dspark-fast.cu (DfCallGuard): the drafter lock, the device's split-K scratch, the token lock.

extern "C" int rfp_dev_slot(void);
extern "C" bool rfp_gemv_wm_scratch_new(void ** part, unsigned int ** ctr);
extern "C" void rfp_gemv_wm_scratch_use(void * part, unsigned int * ctr);
extern "C" void rfp_tok_lock(void);
extern "C" void rfp_tok_unlock(void);
extern "C" void rfp_tok_wait_nolock(int dev, hipStream_t st);
extern "C" void rfp_tok_record_nolock(int dev, hipStream_t st);

namespace {

constexpr int kLayers = DFLASH2_FAST_LAYERS;
constexpr int kMaxSeq = DFLASH2_FAST_MAX_SEQ;
constexpr int kRing = DFLASH2_FAST_RING;
constexpr int kInter = DFLASH2_FAST_INTER;
constexpr int kFeat = DFLASH2_FAST_FEAT;
constexpr int kRows = kMaxSeq * kBlock;     // GEMV rows of a step (T <= 32)
constexpr int kMaskRows = kMaxSeq * kMask;  // mask rows of a step
constexpr int kChunk = 32;                  // context rows per GEMV chunk
constexpr int kKvDim = kKv * kHd;           // 1024: K (or V) width
constexpr int kDevSlots = 16;

// ---- call guard (as DfCallGuard in dspark-fast.cu; own process lock and split-K scratch)
std::mutex g_dfl_mtx;
void * g_dfl_wm_part[kDevSlots];
unsigned int * g_dfl_wm_ctr[kDevSlots];

struct DflCallGuard {
    std::unique_lock<std::mutex> lk;
    int dv_;
    hipStream_t st_ = nullptr;
    explicit DflCallGuard(int dv) : lk(g_dfl_mtx), dv_(dv) {
        if (!g_dfl_wm_part[dv] && !rfp_gemv_wm_scratch_new(&g_dfl_wm_part[dv], &g_dfl_wm_ctr[dv])) {
            fprintf(stderr, "dflash2-fast: split-K scratch allocation failed on device %d\n", dv);
            g_dfl_wm_part[dv] = nullptr;
            g_dfl_wm_ctr[dv] = nullptr;
        }
        rfp_gemv_wm_scratch_use(g_dfl_wm_part[dv], g_dfl_wm_ctr[dv]);
        rfp_tok_lock();
    }
    void arm(hipStream_t st) {
        st_ = st;
        rfp_tok_wait_nolock(dv_, st);
    }
    ~DflCallGuard() {
        rfp_gemv_wm_scratch_use(nullptr, nullptr);
        if (st_) rfp_tok_record_nolock(dv_, st_);
        rfp_tok_unlock();
    }
};

// ---- NVFP4 head copy (DFLASH2_FAST_HEAD_FP4). Per row: E2M1 codes [kFp4Bytes] (element 2 i in the low nibble of byte
// i), E4M3 group scales [kFp4Groups] (one per 16 values), FP32 row scale. Dequantized weight = e2m1 * e4m3 * row scale.
constexpr int kFp4Group = 16;
constexpr int kFp4Bytes = kHidden / 2;           // 1152 code bytes per row
constexpr int kFp4Groups = kHidden / kFp4Group;  // 144 group scales per row
constexpr int kFp4Tiles = kHidden / 256;         // 9 K tiles of 256 values (8 lanes x 32 values each)
constexpr int kFp4Tile = 256;                    // K values per lane-tile (8 lanes x 32)
constexpr int kFp4Rows = 32;                     // rows per row group: 8 waves x 4 rows (8 lanes per row)
constexpr int kFp4MaxT = 32;                     // GEMV rows of x

struct DflFp4Head {
    const uint8_t * codes = nullptr;   // [rows][1152]
    const uint8_t * gs = nullptr;      // [rows][144] E4M3 bits
    const float * rs = nullptr;        // [rows]
    int rows = 0;
};

// ---- ML8_4 products (DFLASH2_FAST_ML84): one per drafter weight, keyed by its ML8 copy (the GEMV's W pointer)
struct DflMl84Entry {
    const void * key = nullptr;
    const uint8_t * B_nib = nullptr;       // ML84_TRFEED packed nibbles (device)
    const uint8_t * lut = nullptr;         // F8_E4M3 [K/64][16] (device)
    const float * b_scale_g = nullptr;     // fp32 [K/64][N] (device)
    int N = 0, K = 0;
};

// ---- per-device state
struct DflLayer {
    const void * wq = nullptr, * wk = nullptr, * wv = nullptr, * wo = nullptr;          // ML8 copies
    const void * gate = nullptr, * up = nullptr, * down = nullptr, * ac = nullptr, * mc = nullptr;
    const uint16_t * in_norm = nullptr, * post_norm = nullptr, * q_norm = nullptr, * k_norm = nullptr;  // BF16 copies
    const uint16_t * ac_base = nullptr, * mc_base = nullptr;                             // BF16 copies
};

struct DflState {
    bool ready = false;
    hipStream_t st = nullptr;
    const dflash2_fast_weights * key = nullptr;   // weights the copies below were made from
    std::vector<void *> wallocs;                  // weight copies and logits (freed on a new weights pointer)
    const void * fc = nullptr, * head = nullptr;  // ML8 copies
    const uint16_t * hidden_norm = nullptr, * final_norm = nullptr, * embed_norm = nullptr;  // BF16 copies
    DflLayer lay[kLayers];
    int vocab = 0;                                // logits scanned by topk (the real vocab, or the shortlist size)
    int head_rows = 0;                            // rows of head (the shortlist rows, padded to 16)
    int logits_ld = 0;                            // logits row stride (head_rows)
    bool head_fp4 = false;                        // the head runs on h4 (DFLASH2_FAST_HEAD_FP4)
    bool head_check = false;                      // DFLASH2_FAST_HEAD_FP4_CHECK: compare with the ML8 head once
    DflFp4Head h4;                                // NVFP4 head copy (in wallocs)
    float * logits_chk = nullptr;                 // check: ML8 head logits (in wallocs)
    int32_t * id_map = nullptr;                   // shortlist: real token id of each head row (in wallocs)
    std::vector<DflMl84Entry> ml84;               // ML8_4 products of this weights set (empty: all ML8)
    uint8_t * ml84_a = nullptr;                   // ML8_4 activations fp8 [64][kFeat] (in wallocs)
    float * ml84_as = nullptr;                    // ML8_4 activation scales [64] (in wallocs)
    float * ml84_c = nullptr;                     // ML8_4 scatter staging [64][kInter] (in wallocs)
    // persistent step buffers
    float * x32 = nullptr, * u32 = nullptr, * att32 = nullptr, * act32 = nullptr, * hn32 = nullptr;  // F32IO copies
    float * dh = nullptr, * xf = nullptr, * coef_f = nullptr, * uf = nullptr, * qkv_f = nullptr;
    float * attf = nullptr, * o_f = nullptr, * mcoef_f = nullptr, * gu_f = nullptr, * actf = nullptr;
    float * mlp = nullptr, * hnm = nullptr, * vals = nullptr, * prob = nullptr, * top_part = nullptr;
    float * hp_f = nullptr, * feats = nullptr, * ctxh = nullptr, * ctxn_f = nullptr, * kvc_f = nullptr;
    float * logits = nullptr;                     // per vocab: in wallocs
    uint16_t * x = nullptr, * coef = nullptr, * u = nullptr, * qkv = nullptr, * q_out = nullptr;
    uint16_t * att = nullptr, * o = nullptr, * mcoef = nullptr, * gu = nullptr, * act = nullptr;
    uint16_t * hn = nullptr, * hp = nullptr, * arows = nullptr, * kv = nullptr;
    int64_t * cand = nullptr;
    int32_t * iota = nullptr, * anchor_ids = nullptr, * pos = nullptr, * drafts = nullptr;
    int32_t * rows_d = nullptr, * pos_d = nullptr, * seq_d = nullptr, * seqmap = nullptr;
};

DflState g_dfl_dev[kDevSlots];

DflState & dfl_cur(int dv) { return g_dfl_dev[dv]; }

template <class T>
bool dfl_alloc(T ** p, size_t n, std::vector<void *> * keep) {
    void * q = nullptr;
    if (hipMalloc(&q, n * sizeof(T)) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    *p = static_cast<T *>(q);
    if (keep) keep->push_back(q);
    return true;
}

int dfl_fail() {
    (void) hipGetLastError();
    return DFLASH2_FAST_EHIP;
}

// ---- kernels
__global__ void __launch_bounds__(kThreads) dfl_bf2f_kernel(const uint16_t * in, float * out, size_t n) {
    for (size_t i = size_t(blockIdx.x) * kThreads + threadIdx.x; i < n; i += size_t(gridDim.x) * kThreads)
        out[i] = bf2f(in[i]);
}

__global__ void __launch_bounds__(kThreads) dfl_f2bf_kernel(const float * in, uint16_t * out, size_t n) {
    for (size_t i = size_t(blockIdx.x) * kThreads + threadIdx.x; i < n; i += size_t(gridDim.x) * kThreads)
        out[i] = f2bf(in[i]);
}

// out[r] = bf16(rms(in[r]) * w), kept as FP32 (BF16 values): the context hidden norm
__global__ void __launch_bounds__(kThreads) dfl_rms_f32_kernel(const float * in, const uint16_t * w, float * out, float eps) {
    __shared__ float red[8];
    const int r = blockIdx.x, t = threadIdx.x;
    const float * x = in + size_t(r) * kHidden;
    float ss = 0.0f;
    for (int c = t; c < kHidden; c += kThreads) ss = fmaf(x[c], x[c], ss);
    const float inv = rsqrtf(block_sum256(ss, red) / float(kHidden) + eps);
    for (int c = t; c < kHidden; c += kThreads) out[size_t(r) * kHidden + c] = rb(x[c] * inv * bf2f(w[c]));
}

// hnm[seq * 7 + j - 1] = hn[seq * 8 + j] (FP32): the mask rows, contiguous for the head and the selector GEMVs
__global__ void __launch_bounds__(kThreads) dfl_mask_gather_kernel(const uint16_t * hn, float * hnm) {
    const int m = blockIdx.x, seq = m / kMask, j = m % kMask + 1;
    const uint16_t * src = hn + size_t(seq * kBlock + j) * kHidden;
    for (int c = threadIdx.x; c < kHidden; c += kThreads) hnm[size_t(m) * kHidden + c] = bf2f(src[c]);
}

// F32IO: the same mask rows from the FP32 copy of hn (BF16 values)
__global__ void __launch_bounds__(kThreads) dfl_mask_gather_f32_kernel(const float * hn, float * hnm) {
    const int m = blockIdx.x, seq = m / kMask, j = m % kMask + 1;
    const float * src = hn + size_t(seq * kBlock + j) * kHidden;
    for (int c = threadIdx.x; c < kHidden; c += kThreads) hnm[size_t(m) * kHidden + c] = src[c];
}

// shortlist head: row m = head row ids[m] (BF16 [rows][2304] gathered from the full head)
__global__ void __launch_bounds__(kThreads) dfl_head_gather_kernel(const uint16_t * head, const int32_t * ids, uint16_t * out) {
    const uint16_t * src = head + size_t(ids[blockIdx.x]) * kHidden;
    for (int c = threadIdx.x; c < kHidden; c += kThreads) out[size_t(blockIdx.x) * kHidden + c] = src[c];
}

// ---- NVFP4 helpers. E4M3 (bias 7, saturating to 448, RNE); E2M1 magnitudes {0, .5, 1, 1.5, 2, 3, 4, 6}.
// E4M3 bits of f (f >= 0 after clamping to 448); the sign is taken from f.
__device__ __forceinline__ uint8_t f2e4m3(float f) {
    const uint8_t sign = uint8_t((__float_as_uint(f) >> 31) << 7);
    const float a = fminf(fabsf(f), 448.0f);
    if (!(a > 0.0f)) return sign;
    int E;
    (void) frexpf(a, &E);                 // a = m * 2^E, m in [0.5, 1)
    int e = E - 1;                        // a = 1.x * 2^e
    if (e < -6) return uint8_t(sign | uint8_t(rintf(ldexpf(a, 9))));   // subnormal: multiples of 2^-9 (8 = 2^-6)
    int m = int(rintf(ldexpf(a, -e) * 8.0f)) - 8;   // mantissa 0 .. 8
    if (m == 8) { m = 0; ++e; }
    if (e > 8 || (e == 8 && m > 6)) return uint8_t(sign | 0x7Eu);   // saturate to 448
    return uint8_t(sign | uint8_t(((e + 7) << 3) | m));
}
__device__ __forceinline__ float e4m3_f(uint32_t b) {
    const int e = int((b >> 3) & 15u), m = int(b & 7u);
    const float v = e == 0 ? ldexpf(float(m), -9) : ldexpf(1.0f + 0.125f * float(m), e - 7);
    return (b & 0x80u) ? -v : v;
}
__device__ __forceinline__ float e2m1_f(uint32_t n) {
    const uint32_t m = n & 7u, e = m >> 1, mant = m & 1u;
    const float v = e == 0 ? 0.5f * float(mant) : float(1 << (e ? e - 1 : 0)) * (1.0f + 0.5f * float(mant));
    return (n & 8u) ? -v : v;
}
// nearest E2M1 code of y (ties to the lower magnitude, as the reference bucketize); sign in bit 3
__device__ __forceinline__ uint32_t f2e2m1(float y) {
    const float a = fabsf(y);
    const uint32_t c = uint32_t(a > 0.25f) + uint32_t(a > 0.75f) + uint32_t(a > 1.25f) + uint32_t(a > 1.75f) +
                       uint32_t(a > 2.5f) + uint32_t(a > 3.5f) + uint32_t(a > 5.0f);
    return c | (y < 0.0f ? 8u : 0u);
}

// quantizer: one block (256 threads) per head row of w [rows][2304] BF16 (grid = rows). rs = amax / (6 * 448);
// gs = e4m3(amax_g / (6 rs)); codes = e2m1(w / (gs_dec * rs)). Zero rows give rs = 0 and all-zero codes.
__global__ void __launch_bounds__(kThreads) dfl_head_fp4_quant_kernel(const uint16_t * w, uint8_t * codes, uint8_t * gsc,
                                                                      float * rsc) {
    __shared__ float red[8];
    __shared__ float gdec[kFp4Groups];
    const int r = blockIdx.x, t = threadIdx.x;
    const uint16_t * wr = w + size_t(r) * kHidden;
    float amax = 0.0f;
    for (int c = t; c < kHidden; c += kThreads) amax = fmaxf(amax, fabsf(bf2f(wr[c])));
    amax = warp_max(amax);
    if ((t & 31) == 0) red[t >> 5] = amax;
    __syncthreads();
    float rowmax = 0.0f;
    for (int i = 0; i < 8; ++i) rowmax = fmaxf(rowmax, red[i]);
    const float rs = rowmax / (6.0f * 448.0f);
    if (t == 0) rsc[r] = rs;
    for (int g = t; g < kFp4Groups; g += kThreads) {
        float gm = 0.0f;
        for (int i = 0; i < kFp4Group; ++i) gm = fmaxf(gm, fabsf(bf2f(wr[g * kFp4Group + i])));
        const uint8_t gb = f2e4m3(rs > 0.0f ? gm / (6.0f * rs) : 0.0f);
        gsc[size_t(r) * kFp4Groups + g] = gb;
        gdec[g] = e4m3_f(gb);
    }
    __syncthreads();
    for (int b = t; b < kFp4Bytes; b += kThreads) {
        const int k = 2 * b, g = k / kFp4Group;
        const float den = gdec[g] * rs;
        const float y0 = den > 0.0f ? bf2f(wr[k]) / den : 0.0f;
        const float y1 = den > 0.0f ? bf2f(wr[k + 1]) / den : 0.0f;
        codes[size_t(r) * kFp4Bytes + b] = uint8_t(f2e2m1(y0) | (f2e2m1(y1) << 4));
    }
}

// ---- NVFP4 head GEMV. y[tt * y_ld + r] = rs[r] * sum_k x[tt * x_ld + k] * w[r][k] for tt < Tr (Tr <= T <= 32).
// T is the instance (1..8, 16, 32); Tr is the runtime row count. Rows tt >= Tr of x are never read and never stored.
// One block per row group of 32 rows (grid = ceil(rows / 32), no grid-stride loop): 8 waves, a wave owns 4 rows,
// lane c = lane & 7 of row q = lane >> 3 owns the 32 values c * 32 .. +31 of each 256-wide K tile (one uint4 of codes
// and two E4M3 group scales per tile). All 9 code loads and 9 scale loads of a lane are issued before any compute.
// x is not staged: each lane reads its 32 floats per tile and row directly from global (float4, L1/L2 hits; the 4 rows
// of a wave read the same addresses). The e2m1 byte -> 2 floats LUT (2 KB) is the only LDS use. Weights are exact in
// f32 (e2m1 * e4m3 needs at most 4 significant bits), products and sums are f32 FMAs (no x rounding).
// Lanes of a row are reduced with shuffles; rs[r] is applied at the end.
template <int T>
__global__ void __launch_bounds__(kThreads) dfl_head_fp4_kernel(const uint8_t * codes, const uint8_t * gsc, const float * rsc,
                                                                int rows, const float * x, int x_ld, float * y, int y_ld,
                                                                int Tr) {
    __shared__ float2 lut[256];            // code byte -> {e2m1 low nibble, e2m1 high nibble} as f32 (exact)
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5;
    const int q = lane >> 3, c = lane & 7;
    for (int b = t; b < 256; b += kThreads) lut[b] = make_float2(e2m1_f(uint32_t(b) & 15u), e2m1_f(uint32_t(b) >> 4));

    const int r = blockIdx.x * kFp4Rows + wave * 4 + q;
    const bool valid = r < rows;
    const int rr = valid ? r : 0;          // invalid lanes load row 0 (never stored)
    uint4 cw[kFp4Tiles];
    uint16_t gw[kFp4Tiles];
#pragma unroll
    for (int i = 0; i < kFp4Tiles; ++i) {
        const int ch = i * 8 + c;          // 16-byte chunk of the row (72 per row)
        cw[i] = *reinterpret_cast<const uint4 *>(codes + size_t(rr) * kFp4Bytes + ch * 16);
        gw[i] = *reinterpret_cast<const uint16_t *>(gsc + size_t(rr) * kFp4Groups + ch * 2);
    }
    __syncthreads();                       // LUT ready

    float acc[T];
#pragma unroll
    for (int tt = 0; tt < T; ++tt) acc[tt] = 0.0f;
#pragma unroll
    for (int i = 0; i < kFp4Tiles; ++i) {
        const uint32_t wd[4] = {cw[i].x, cw[i].y, cw[i].z, cw[i].w};
        const uint32_t gsv = gw[i];
        // E4M3 group scales (16 values each): words j < 2 use group 0 of the chunk, j >= 2 group 1
        const float s0 = __builtin_amdgcn_cvt_f32_fp8(int(gsv), 0), s1 = __builtin_amdgcn_cvt_f32_fp8(int(gsv), 1);
        float wv[32];                      // wv[8j + 2u], wv[8j + 2u + 1]: values of byte u of word j
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float s = j < 2 ? s0 : s1;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float2 p = lut[(wd[j] >> (8 * u)) & 0xffu];
                wv[8 * j + 2 * u] = p.x * s;
                wv[8 * j + 2 * u + 1] = p.y * s;
            }
        }
        const float * xb = x + i * kFp4Tile + c * 32;
#pragma unroll
        for (int tt = 0; tt < T; ++tt) {
            if (tt < Tr) {                 // uniform
                const float * xt = xb + size_t(tt) * x_ld;
                float a = acc[tt];
#pragma unroll
                for (int k4 = 0; k4 < 8; ++k4) {
                    const float4 v = *reinterpret_cast<const float4 *>(xt + 4 * k4);
                    a = fmaf(wv[4 * k4], v.x, a);
                    a = fmaf(wv[4 * k4 + 1], v.y, a);
                    a = fmaf(wv[4 * k4 + 2], v.z, a);
                    a = fmaf(wv[4 * k4 + 3], v.w, a);
                }
                acc[tt] = a;
            }
        }
    }
    // reduce the 8 lanes of each row, apply the row scale, store rows tt < Tr
#pragma unroll
    for (int tt = 0; tt < T; ++tt) {
        if (tt < Tr) {
            float a = acc[tt];
            a += __shfl_xor(a, 1, 32);
            a += __shfl_xor(a, 2, 32);
            a += __shfl_xor(a, 4, 32);
            if (c == 0 && valid) y[size_t(tt) * y_ld + r] = a * rsc[r];
        }
    }
}

// ---- NVFP4 head GEMV, staged (the default; DFLASH2_FAST_HEAD_FP4_OLD=1 keeps dfl_head_fp4_kernel). T <= 8.
// One block per 128 rows (grid = ceil(rows / 128)), 8 waves. Wave w owns rows w * 16 .. +15 in 4 passes of 4 rows.
// Lane (q = lane >> 3, c = lane & 7) handles row pass * 4 + q with 16-byte code chunk i * 8 + c of each 256-value
// K tile (32 values). The block stages x[tt][k] once as bf16 in LDS (T * 2304 * 2 B, at most 36 KB). The 4 row
// groups of a wave read the same x addresses (LDS broadcast). The e2m1 byte LUT is in LDS (2 KB).
// Per 16-value group: f32 FMA sum of e2m1 * x, then one multiply by the E4M3 group scale. The row scale is applied
// last, as in dfl_head_fp4_kernel. x is bf16-exact for the head (hnm holds rb / bf16 values), so staging is lossless.
constexpr int kFp4SRows = 128;   // rows per block
constexpr int kFp4SMaxT = 8;     // x staging size limit: 8 * 2304 bf16 = 36 KB of LDS

template <int T>
__global__ void __launch_bounds__(kThreads) dfl_head_fp4_staged_kernel(const uint8_t * codes, const uint8_t * gsc,
                                                                       const float * rsc, int rows, const float * x,
                                                                       int x_ld, float * y, int y_ld, int Tr) {
    __shared__ __align__(16) uint16_t xs[T * kHidden];   // [tt][k], bf16
    __shared__ float2 lut[256];                          // code byte -> {e2m1 low nibble, e2m1 high nibble}
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5;
    const int q = lane >> 3, c = lane & 7;
    for (int b = t; b < 256; b += kThreads) lut[b] = make_float2(e2m1_f(uint32_t(b) & 15u), e2m1_f(uint32_t(b) >> 4));
    for (int i = t; i < T * kHidden / 4; i += kThreads) {   // 4 floats in, 4 bf16 out (8 B of LDS)
        const int tt = i / (kHidden / 4), k = (i % (kHidden / 4)) * 4;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tt < Tr) v = *reinterpret_cast<const float4 *>(x + size_t(tt) * x_ld + k);
        uint2 p;
        p.x = uint32_t(f2bf(v.x)) | (uint32_t(f2bf(v.y)) << 16);
        p.y = uint32_t(f2bf(v.z)) | (uint32_t(f2bf(v.w)) << 16);
        *reinterpret_cast<uint2 *>(xs + size_t(i) * 4) = p;
    }
    __syncthreads();   // x and LUT ready

#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int r = blockIdx.x * kFp4SRows + wave * 16 + pass * 4 + q;
        const bool valid = r < rows;
        const int rr = valid ? r : 0;      // invalid lanes load row 0 (never stored)
        uint4 cw[kFp4Tiles];
        uint16_t gw[kFp4Tiles];
#pragma unroll
        for (int i = 0; i < kFp4Tiles; ++i) {
            const int ch = i * 8 + c;
            cw[i] = *reinterpret_cast<const uint4 *>(codes + size_t(rr) * kFp4Bytes + ch * 16);
            gw[i] = *reinterpret_cast<const uint16_t *>(gsc + size_t(rr) * kFp4Groups + ch * 2);
        }

        float acc[T];
#pragma unroll
        for (int tt = 0; tt < T; ++tt) acc[tt] = 0.0f;
#pragma unroll
        for (int i = 0; i < kFp4Tiles; ++i) {
            const int ch = i * 8 + c;      // chunk: values ch * 32 .. +31
            const uint32_t wd[4] = {cw[i].x, cw[i].y, cw[i].z, cw[i].w};
            const uint32_t gsv = gw[i];
            const float s0 = __builtin_amdgcn_cvt_f32_fp8(int(gsv), 0), s1 = __builtin_amdgcn_cvt_f32_fp8(int(gsv), 1);
            float wv[32];                  // unscaled e2m1 values, wv[v] = chunk value v
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float2 p = lut[(wd[j] >> (8 * u)) & 0xffu];
                    wv[8 * j + 2 * u] = p.x;
                    wv[8 * j + 2 * u + 1] = p.y;
                }
            }
#pragma unroll
            for (int tt = 0; tt < T; ++tt) {
                if (tt < Tr) {             // uniform
                    const uint4 * xv = reinterpret_cast<const uint4 *>(xs + tt * kHidden + ch * 32);
                    float xf[32];          // xf[v] = chunk value v of x row tt
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        const uint4 w4 = xv[h];
                        xf[8 * h + 0] = lo_bf(w4.x);
                        xf[8 * h + 1] = hi_bf(w4.x);
                        xf[8 * h + 2] = lo_bf(w4.y);
                        xf[8 * h + 3] = hi_bf(w4.y);
                        xf[8 * h + 4] = lo_bf(w4.z);
                        xf[8 * h + 5] = hi_bf(w4.z);
                        xf[8 * h + 6] = lo_bf(w4.w);
                        xf[8 * h + 7] = hi_bf(w4.w);
                    }
                    float p0 = 0.0f, p1 = 0.0f;   // group 0: values 0..15, group 1: 16..31
#pragma unroll
                    for (int v = 0; v < 16; ++v) p0 = fmaf(wv[v], xf[v], p0);
#pragma unroll
                    for (int v = 16; v < 32; ++v) p1 = fmaf(wv[v], xf[v], p1);
                    acc[tt] = fmaf(p1, s1, fmaf(p0, s0, acc[tt]));
                }
            }
        }
        // reduce the 8 lanes of each row, apply the row scale, store rows tt < Tr
#pragma unroll
        for (int tt = 0; tt < T; ++tt) {
            if (tt < Tr) {
                float a = acc[tt];
                a += __shfl_xor(a, 1, 32);
                a += __shfl_xor(a, 2, 32);
                a += __shfl_xor(a, 4, 32);
                if (c == 0 && valid) y[size_t(tt) * y_ld + r] = a * rsc[r];
            }
        }
    }
}

// feats[i][c] = bf16(taps[rows[i] * ld + c]), c < 9216 (fc K order)
__global__ void __launch_bounds__(kThreads) dfl_ctx_gather_kernel(const float * taps, size_t ld, const int32_t * rows,
                                                                    float * feats) {
    const int i = blockIdx.y, c = blockIdx.x * kThreads + threadIdx.x;
    if (c < kFeat) feats[size_t(i) * kFeat + c] = rb(taps[size_t(rows[i]) * ld + c]);
}

struct DflKnorm { const uint16_t * k[kLayers]; };

// Context row i (kvc: [layers][kChunk][2][1024] FP32, K then V) at position pos[i] of sequence seq[i], layer blockIdx.y.
// Same arithmetic as dfl2_ctx_write_kernel, with per-row positions and sequences.
__global__ void __launch_bounds__(kThreads) dfl_ctx_rows_kernel(const float * kvc, const int32_t * pos, const int32_t * seq,
                                                                  uint16_t * kv, DflKnorm kn, float theta, float eps) {
    const int i = blockIdx.x, l = blockIdx.y, h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int p = pos[i], sq = seq[i];
    const float * row = kvc + (size_t(l) * kChunk + i) * (2 * kKvDim);
    float k[4], v[4], cs[4], sn[4], wk[4];
    for (int t = 0; t < 4; ++t) {
        k[t] = rb(row[h * kHd + 4 * lane + t]);
        v[t] = rb(row[(kKv + h) * kHd + 4 * lane + t]);
        wk[t] = bf2f(kn.k[l][4 * lane + t]);
    }
    rope_pre(p, theta, cs, sn);
    head_norm_rope_pre(k, wk, cs, sn, eps);
    const size_t kvb = (size_t(l) * kMaxSeq + sq) * 2 * kKv * size_t(kRing) * kHd;
    const int slot = slot_of(p, kRing);
    uint2 ko, vo;
    ko.x = pack_bf(k[0], k[1]);
    ko.y = pack_bf(k[2], k[3]);
    vo.x = pack_bf(v[0], v[1]);
    vo.y = pack_bf(v[2], v[3]);
    *reinterpret_cast<uint2 *>(kv + kvb + (size_t(h) * kRing + slot) * kHd + 4 * lane) = ko;
    *reinterpret_cast<uint2 *>(kv + kvb + (size_t(kKv + h) * kRing + slot) * kHd + 4 * lane) = vo;
}

inline dim3 dfl_grid(size_t n) {
    size_t b = (n + kThreads - 1) / kThreads;
    if (b > 4096) b = 4096;
    return dim3(unsigned(b ? b : 1));
}

// ---- launch helpers (return false on a launch error)
bool dfl_launched() { return hipGetLastError() == hipSuccess; }

// env flag: set to "1" (anything else, or unset, is off)
bool dfl_env_on(const char * name) {
    const char * v = getenv(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

bool dfl_bf2f(const uint16_t * in, float * out, size_t n, hipStream_t st) {
    dfl_bf2f_kernel<<<dfl_grid(n), dim3(kThreads), 0, st>>>(in, out, n);
    return dfl_launched();
}

bool dfl_f2bf(const float * in, uint16_t * out, size_t n, hipStream_t st) {
    dfl_f2bf_kernel<<<dfl_grid(n), dim3(kThreads), 0, st>>>(in, out, n);
    return dfl_launched();
}

// ---- ML8_4 sidecar (DFLASH2_FAST_ML84=<path>, written by scripts/calibration/dflash2_ml84_sidecar.py)
// Layout: "DF2ML84\0", u32 version (1), u32 n; per tensor: u32 name_len, name, u32 N, u32 K, u32 n_groups (K/64),
// centroids n_groups*16 (F8_E4M3), blocks N*n_groups*36 (block_ml8_4, row-major by row then group).
struct DflMl84Src {
    int N = 0, K = 0, ng = 0;
    const uint8_t * cent = nullptr;
    const uint8_t * blocks = nullptr;
};

struct DflMl84File {
    std::vector<uint8_t> bytes;                          // owns the data the pointers above point into
    std::vector<std::pair<std::string, DflMl84Src>> t;
};

bool dfl_ml84_parse(DflMl84File & f) {
    const uint8_t * p = f.bytes.data();
    const size_t n = f.bytes.size();
    size_t o = 0;
    auto rd32 = [&](uint32_t & v) {
        if (n - o < 4) return false;
        memcpy(&v, p + o, 4);
        o += 4;
        return true;
    };
    if (n < 8 || memcmp(p, "DF2ML84\0", 8) != 0) return false;
    o = 8;
    uint32_t ver = 0, cnt = 0;
    if (!rd32(ver) || ver != 1 || !rd32(cnt)) return false;
    for (uint32_t i = 0; i < cnt; ++i) {
        uint32_t nl = 0, N = 0, K = 0, ng = 0;
        if (!rd32(nl) || n - o < nl) return false;
        std::string name(reinterpret_cast<const char *>(p + o), nl);
        o += nl;
        if (!rd32(N) || !rd32(K) || !rd32(ng)) return false;
        if (N == 0 || K == 0 || K % 64 != 0 || ng != K / 64) return false;
        const size_t cb = size_t(ng) * 16, bb = size_t(N) * ng * 36;
        if (n - o < cb) return false;
        DflMl84Src t;
        t.N = int(N);
        t.K = int(K);
        t.ng = int(ng);
        t.cent = p + o;
        o += cb;
        if (n - o < bb) return false;
        t.blocks = p + o;
        o += bb;
        f.t.emplace_back(name, t);
    }
    return true;
}

// The parsed sidecar of DFLASH2_FAST_ML84, read once per process. nullptr: unset or unusable (all ML8).
const DflMl84File * dfl_ml84_file() {
    static DflMl84File f;
    static const bool ok = [] {
        const char * path = getenv("DFLASH2_FAST_ML84");
        if (path == nullptr || path[0] == '\0') return false;
        FILE * fp = fopen(path, "rb");
        if (fp == nullptr) {
            fprintf(stderr, "dflash2-fast: DFLASH2_FAST_ML84 %s unreadable, all products stay ML8\n", path);
            return false;
        }
        bool read = fseek(fp, 0, SEEK_END) == 0;
        const long len = read ? ftell(fp) : -1;
        read = read && len > 0 && fseek(fp, 0, SEEK_SET) == 0;
        if (read) {
            f.bytes.resize(size_t(len));
            read = fread(f.bytes.data(), 1, size_t(len), fp) == size_t(len);
        }
        fclose(fp);
        if (!read || !dfl_ml84_parse(f)) {
            fprintf(stderr, "dflash2-fast: DFLASH2_FAST_ML84 %s is not a DF2ML84 v1 sidecar, all products stay ML8\n", path);
            return false;
        }
        fprintf(stderr, "dflash2-fast: DFLASH2_FAST_ML84 %s: %zu tensors\n", path, f.t.size());
        return true;
    }();
    return ok ? &f : nullptr;
}

// DFLASH2_FAST_ML84_SKIP=<comma list of name substrings>: those tensors stay on ML8.
bool dfl_ml84_skipped(const char * name) {
    const char * list = getenv("DFLASH2_FAST_ML84_SKIP");
    if (list == nullptr) return false;
    std::string s(list);
    size_t a = 0;
    while (a <= s.size()) {
        size_t b = s.find_first_of(",:", a);
        if (b == std::string::npos) b = s.size();
        const std::string tok = s.substr(a, b - a);
        if (!tok.empty() && strstr(name, tok.c_str()) != nullptr) return true;
        a = b + 1;
    }
    return false;
}

__global__ void __launch_bounds__(kThreads) dfl_scatter_kernel(const float * in, float * out, int M, int N, int ld) {
    const size_t n = size_t(M) * size_t(N);
    for (size_t i = size_t(blockIdx.x) * kThreads + threadIdx.x; i < n; i += size_t(gridDim.x) * kThreads) {
        const size_t m = i / size_t(N), c = i % size_t(N);
        out[m * size_t(ld) + c] = in[i];
    }
}

// Uploads one sidecar tensor (N x K) as ML84_TRFEED B_nib, lut and b_scale_g (same steps as ml8.cu's
// ml8_4_pack_for_layout). The staging copy of the blocks is freed here; the rest lives in wallocs.
bool dfl_ml84_upload(DflState & s, const DflMl84Src & t, int N, int K, DflMl84Entry & e) {
    const size_t ng = size_t(K) / 64;
    const int Nr = N;                      // rows in the sidecar
    N = (N + 15) / 16 * 16;                // the v2 kernel needs N % 16 == 0: zero-scale pad rows (output 0)
    uint8_t * d_blk = nullptr;
    if (!dfl_alloc(&d_blk, size_t(N) * ng * 36, nullptr)) return false;
    if (N != Nr && hipMemsetAsync(d_blk + size_t(Nr) * ng * 36, 0, size_t(N - Nr) * ng * 36, s.st) != hipSuccess) {
        (void) hipFree(d_blk);
        return false;
    }
    uint8_t * B = nullptr;
    uint8_t * lut = nullptr;
    float * bs = nullptr;
    const bool alloc = dfl_alloc(&B, size_t(N) * size_t(K) / 2, &s.wallocs) && dfl_alloc(&bs, ng * size_t(N), &s.wallocs) &&
                       dfl_alloc(&lut, ng * 16, &s.wallocs);
    const bool ok = alloc &&
                    hipMemcpyAsync(d_blk, t.blocks, size_t(Nr) * ng * 36, hipMemcpyHostToDevice, s.st) == hipSuccess &&
                    rdna4_pack_ml84_trfeed(d_blk, N, K, B, bs, s.st) == hipSuccess &&
                    hipMemcpyAsync(lut, t.cent, ng * 16, hipMemcpyHostToDevice, s.st) == hipSuccess;
    const bool synced = hipStreamSynchronize(s.st) == hipSuccess;
    (void) hipFree(d_blk);
    if (!ok || !synced) {
        (void) hipGetLastError();
        return false;
    }
    e.B_nib = B;
    e.lut = lut;
    e.b_scale_g = bs;
    e.N = N;
    e.K = K;
    return true;
}

// Registers the ML8_4 product of the ML8 copy `key` (rows N, K) under the sidecar tensor `name`, if present.
void dfl_ml84_add(DflState & s, const DflMl84File & f, const char * name, const void * key, int N, int K) {
    if (key == nullptr) return;
    if (dfl_ml84_skipped(name)) {
        fprintf(stderr, "dflash2-fast: ML8_4 skip %s (DFLASH2_FAST_ML84_SKIP)\n", name);
        return;
    }
    for (const auto & kv : f.t) {
        if (kv.first != name) continue;
        const DflMl84Src & t = kv.second;
        if (t.N != N || t.K != K) {
            fprintf(stderr, "dflash2-fast: ML8_4 %s shape %dx%d != drafter %dx%d, stays ML8\n", name, t.N, t.K, N, K);
            return;
        }
        DflMl84Entry e;
        if (!dfl_ml84_upload(s, t, N, K, e)) {
            fprintf(stderr, "dflash2-fast: ML8_4 %s upload failed, stays ML8\n", name);
            return;
        }
        e.key = key;
        s.ml84.push_back(e);
        fprintf(stderr, "dflash2-fast: ML8_4 %s %dx%d\n", name, N, K);
        return;
    }
}

// Per prep (weights set): the ML8_4 products and the activation scratch. Needs s.fc, s.head (no shortlist) and s.lay.
void dfl_ml84_setup(DflState & s) {
    s.ml84.clear();
    const DflMl84File * f = dfl_ml84_file();
    if (f == nullptr) return;
    if (!dfl_alloc(&s.ml84_a, size_t(64) * kFeat, &s.wallocs) || !dfl_alloc(&s.ml84_as, 64, &s.wallocs) ||
        !dfl_alloc(&s.ml84_c, size_t(64) * kInter, &s.wallocs)) {
        (void) hipGetLastError();
        fprintf(stderr, "dflash2-fast: ML8_4 scratch allocation failed, all products stay ML8\n");
        return;
    }
    int dev = 0;
    (void) hipGetDevice(&dev);
    (void) rdna4_gemm_ml84_decode_v2_prewarm(dev, s.st);
    dfl_ml84_add(s, *f, "fc.weight", s.fc, kHidden, kFeat);
    if (s.id_map == nullptr) dfl_ml84_add(s, *f, "output.weight", s.head, s.vocab, kHidden);
    char name[64];
    for (int l = 0; l < kLayers; ++l) {
        const DflLayer & d = s.lay[l];
        const struct {
            const char * suffix;
            const void * key;
            int N, K;
        } prods[] = {
            {"attn_q", d.wq, kQ * kHd, kHidden},      {"attn_k", d.wk, kKvDim, kHidden},
            {"attn_v", d.wv, kKvDim, kHidden},        {"attn_output", d.wo, kHidden, kQ * kHd},
            {"ffn_gate", d.gate, kInter, kHidden},    {"ffn_up", d.up, kInter, kHidden},
            {"ffn_down", d.down, kHidden, kInter},    {"attn_conv_proj", d.ac, 576, kHidden},
            {"ffn_conv_proj", d.mc, 576, kHidden},
        };
        for (const auto & p : prods) {
            snprintf(name, sizeof(name), "blk.%d.%s.weight", l, p.suffix);
            dfl_ml84_add(s, *f, name, p.key, p.N, p.K);
        }
    }
}

// The ML8_4 product of the ML8 copy `key`, or nullptr.
const DflMl84Entry * dfl_ml84_find(const DflState & s, const void * key) {
    for (const DflMl84Entry & e : s.ml84)
        if (e.key == key) return &e;
    return nullptr;
}

// One segment on the ML8_4 decode kernel (rdna4_gemm_ml84_decode_v2 for T <= 16, the _m64 band for T <= 64).
// *qx caches the fp8 activation of the last x of this call (segments of one call often share x). False: not
// run (no launch, or a shape the kernel declines); the caller runs the segment on ML8.
bool dfl_ml84_run(DflState & s, const ikf_seg & g, int T, const float ** qx, hipStream_t st) {
    const DflMl84Entry * e = dfl_ml84_find(s, g.W);
    // a padded product (rows rounded up to 16) runs only when it can write its pad rows straight into y (y_ld >= N)
    if (e == nullptr) return false;
    const bool rows_ok = g.rows == e->N || (g.rows < e->N && e->N - g.rows < 16 && g.y_ld >= e->N);
    if (g.accumulate != 0 || !rows_ok || g.K != e->K || g.x_ld != e->K || T < 1 || T > 64)
        return false;
    const int K = e->K, N = e->N;
    const int Mp = (T + 15) / 16 * 16;
    if (*qx != g.x) {
        ggml_cuda_ml8_quantize_activations(st, g.x, s.ml84_a, s.ml84_as, Mp, K, T);
        if (!dfl_launched()) return false;
        *qx = g.x;
    }
    const bool direct = g.y_ld == N || (g.rows != N && g.y_ld >= N);
    float * C = direct ? g.y : s.ml84_c;
    bool ok = false;
    if (T <= 16) {
        // split-K as ml8.cu's ml84_v2_splits_for_m (MT_ML8_4_V2_MSPLIT_DIV default 2 for M > 1)
        int sp = rdna4_ml84_trfeed_splitk_default_splits(N, K);
        if (T > 1) sp = std::max(1, sp / 2);
        ok = rdna4_gemm_ml84_decode_v2(T, s.ml84_a, e->B_nib, e->lut, C, s.ml84_as, e->b_scale_g, Mp, N, K, sp, st);
    } else {
        ok = rdna4_gemm_ml84_decode_v2_m64(T, s.ml84_a, e->B_nib, e->lut, C, s.ml84_as, e->b_scale_g, Mp, N, K, 0, st);
    }
    if (!ok || !dfl_launched()) return false;
    if (!direct) {
        dfl_scatter_kernel<<<dfl_grid(size_t(T) * size_t(N)), dim3(kThreads), 0, st>>>(C, g.y, T, N, g.y_ld);
        if (!dfl_launched()) return false;
    }
    return true;
}

ikf_seg dfl_seg(const void * W, int wtype, int rows, int K, const float * x, int x_ld, float * y, int y_ld) {
    ikf_seg g{};
    g.W = W;
    g.wtype = wtype;
    g.rows = rows;
    g.K = K;
    g.x = x;
    g.x_ld = x_ld;
    g.y = y;
    g.y_ld = y_ld;
    g.accumulate = 0;
    return g;
}

// Segments with an ML8_4 product run on it; the rest go to ikf_gemv_multi on their ML8 copies (n <= 8).
bool dfl_gemv(DflState & s, const ikf_seg * segs, int n, int T, hipStream_t st) {
    for (int i = 0; i < n; ++i)
        if (segs[i].W == nullptr) return false;
    ikf_seg rest[8];
    int nr = 0;
    const float * qx = nullptr;
    for (int i = 0; i < n; ++i) {
        if (!s.ml84.empty() && dfl_ml84_run(s, segs[i], T, &qx, st)) continue;
        rest[nr++] = segs[i];
    }
    return nr == 0 || ikf_gemv_multi(rest, nr, T, st);
}

// NVFP4 head GEMV: logits [T][rows] = h . hnm (T rows of x, FP32, x_ld). Dispatches to the smallest instance >= T
// (exact instances for T <= 8, then 16 and 32) and passes T as the runtime row count.
template <int T>
static bool dfl_head_fp4_run(const DflFp4Head & h, const float * x, int x_ld, float * y, int y_ld, int Tr, hipStream_t st) {
    dfl_head_fp4_kernel<T><<<dim3((h.rows + kFp4Rows - 1) / kFp4Rows), dim3(kThreads), 0, st>>>(
        h.codes, h.gs, h.rs, h.rows, x, x_ld, y, y_ld, Tr);
    return dfl_launched();
}
template <int T>
static bool dfl_head_fp4_run_staged(const DflFp4Head & h, const float * x, int x_ld, float * y, int y_ld, int Tr,
                                    hipStream_t st) {
    dfl_head_fp4_staged_kernel<T><<<dim3((h.rows + kFp4SRows - 1) / kFp4SRows), dim3(kThreads), 0, st>>>(
        h.codes, h.gs, h.rs, h.rows, x, x_ld, y, y_ld, Tr);
    return dfl_launched();
}
bool dfl_head_fp4_gemv(const DflFp4Head & h, const float * x, int x_ld, float * y, int y_ld, int T, hipStream_t st) {
    if (T < 1 || T > kFp4MaxT || h.rows < 1 || !h.codes || !h.gs || !h.rs) return false;
    static const bool old_kernel = dfl_env_on("DFLASH2_FAST_HEAD_FP4_OLD");   // read once per process
    if (!old_kernel && T <= kFp4SMaxT) {
        if (T <= 1) return dfl_head_fp4_run_staged<1>(h, x, x_ld, y, y_ld, T, st);
        if (T <= 2) return dfl_head_fp4_run_staged<2>(h, x, x_ld, y, y_ld, T, st);
        if (T <= 3) return dfl_head_fp4_run_staged<3>(h, x, x_ld, y, y_ld, T, st);
        if (T <= 4) return dfl_head_fp4_run_staged<4>(h, x, x_ld, y, y_ld, T, st);
        if (T <= 5) return dfl_head_fp4_run_staged<5>(h, x, x_ld, y, y_ld, T, st);
        if (T <= 6) return dfl_head_fp4_run_staged<6>(h, x, x_ld, y, y_ld, T, st);
        if (T <= 7) return dfl_head_fp4_run_staged<7>(h, x, x_ld, y, y_ld, T, st);
        return dfl_head_fp4_run_staged<8>(h, x, x_ld, y, y_ld, T, st);
    }
    if (T <= 1) return dfl_head_fp4_run<1>(h, x, x_ld, y, y_ld, T, st);
    if (T <= 2) return dfl_head_fp4_run<2>(h, x, x_ld, y, y_ld, T, st);
    if (T <= 3) return dfl_head_fp4_run<3>(h, x, x_ld, y, y_ld, T, st);
    if (T <= 4) return dfl_head_fp4_run<4>(h, x, x_ld, y, y_ld, T, st);
    if (T <= 5) return dfl_head_fp4_run<5>(h, x, x_ld, y, y_ld, T, st);
    if (T <= 6) return dfl_head_fp4_run<6>(h, x, x_ld, y, y_ld, T, st);
    if (T <= 7) return dfl_head_fp4_run<7>(h, x, x_ld, y, y_ld, T, st);
    if (T <= 8) return dfl_head_fp4_run<8>(h, x, x_ld, y, y_ld, T, st);
    if (T <= 16) return dfl_head_fp4_run<16>(h, x, x_ld, y, y_ld, T, st);
    return dfl_head_fp4_run<32>(h, x, x_ld, y, y_ld, T, st);
}

// NVFP4 copy of the head rows w [rows][2304] (BF16), quantized on s.st (stream order after the producer of w)
bool dfl_fp4_make(DflState & s, const uint16_t * w, int rows) {
    uint8_t * codes = nullptr;
    uint8_t * gs = nullptr;
    float * rs = nullptr;
    if (!dfl_alloc(&codes, size_t(rows) * kFp4Bytes, &s.wallocs) || !dfl_alloc(&gs, size_t(rows) * kFp4Groups, &s.wallocs) ||
        !dfl_alloc(&rs, size_t(rows), &s.wallocs))
        return false;
    dfl_head_fp4_quant_kernel<<<dim3(rows), dim3(kThreads), 0, s.st>>>(w, codes, gs, rs);
    if (!dfl_launched()) return false;
    s.h4 = DflFp4Head{codes, gs, rs, rows};
    return true;
}

// DFLASH2_FAST_HEAD_FP4_CHECK: the ML8 head into logits_chk on the same mask rows, then max |diff|, max |logit| and the
// top-1 agreement of each mask row over the real vocab (s.vocab columns). Synchronizes the stream.
bool dfl_head_check(DflState & s, int M, hipStream_t st) {
    ikf_seg g = dfl_seg(s.head, IKF_W_ML8, s.head_rows, kHidden, s.hnm, kHidden, s.logits_chk, s.logits_ld);
    // the ML8 reference: always ikf, never the ML8_4 head
    if (!ikf_gemv_multi(&g, 1, M, st) || hipStreamSynchronize(st) != hipSuccess) return false;
    const size_t ld = size_t(s.logits_ld), n = size_t(M) * ld;
    std::vector<float> fp4(n), ml8(n);
    if (hipMemcpy(fp4.data(), s.logits, n * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(ml8.data(), s.logits_chk, n * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess)
        return false;
    double max_diff = 0.0, max_abs = 0.0;
    int matches = 0;
    std::vector<int> miss;
    for (int tt = 0; tt < M; ++tt) {
        const float * a = fp4.data() + size_t(tt) * ld;
        const float * b = ml8.data() + size_t(tt) * ld;
        int ai = 0, bi = 0;
        for (int r = 0; r < s.vocab; ++r) {
            max_diff = fmax(max_diff, fabs(double(a[r]) - double(b[r])));
            max_abs = fmax(max_abs, fabs(double(b[r])));
            if (a[r] > a[ai]) ai = r;
            if (b[r] > b[bi]) bi = r;
        }
        if (ai == bi) ++matches;
        else miss.push_back(tt);
    }
    fprintf(stderr, "dflash2-fast: HEAD_FP4_CHECK rows=%d vocab=%d max|diff|=%.6g max|logit|=%.6g rel=%.4g top1 match %d/%d",
            M, s.vocab, max_diff, max_abs, max_abs > 0.0 ? max_diff / max_abs : 0.0, matches, M);
    for (size_t i = 0; i < miss.size(); ++i) fprintf(stderr, "%s%d", i ? "," : " mismatched mask rows:", miss[i]);
    fprintf(stderr, "\n");
    return true;
}

// ---- weights: ML8 copies of the products, BF16 copies of the F32 norms and convolution bases
const void * dfl_ml8(DflState & s, const void * W, int rows, int K) {
    uint8_t * dst = nullptr;
    const size_t bytes = size_t(rows) * K + size_t(rows) * (K / 32) * 2;
    if (K % 32 != 0 || !dfl_alloc(&dst, bytes, &s.wallocs) || !ikf_ml8_quantize_bf16(W, rows, K, dst, s.st)) return nullptr;
    return dst;
}

const uint16_t * dfl_bf16_of(DflState & s, const float * src, size_t n) {
    uint16_t * dst = nullptr;
    if (!src || !dfl_alloc(&dst, n, &s.wallocs)) return nullptr;
    dfl_f2bf_kernel<<<dfl_grid(n), dim3(kThreads), 0, s.st>>>(src, dst, n);
    return dfl_launched() ? dst : nullptr;
}

bool dfl_prep_layer(DflState & s, const dflash2_fast_layer_weights & L, DflLayer & d) {
    d.wq = dfl_ml8(s, L.wq, 4096, kHidden);
    d.wk = dfl_ml8(s, L.wk, kKvDim, kHidden);
    d.wv = dfl_ml8(s, L.wv, kKvDim, kHidden);
    d.wo = dfl_ml8(s, L.wo, kHidden, 4096);
    d.gate = dfl_ml8(s, L.gate, kInter, kHidden);
    d.up = dfl_ml8(s, L.up, kInter, kHidden);
    d.down = dfl_ml8(s, L.down, kHidden, kInter);
    d.ac = dfl_ml8(s, L.ac_proj, 576, kHidden);
    d.mc = dfl_ml8(s, L.mc_proj, 576, kHidden);
    d.in_norm = dfl_bf16_of(s, L.in_norm, kHidden);
    d.post_norm = dfl_bf16_of(s, L.post_norm, kHidden);
    d.q_norm = dfl_bf16_of(s, L.q_norm, kHd);
    d.k_norm = dfl_bf16_of(s, L.k_norm, kHd);
    d.ac_base = dfl_bf16_of(s, L.ac_base, 2 * 2 * kHidden);
    d.mc_base = dfl_bf16_of(s, L.mc_base, 2 * 2 * kHidden);
    return d.wq && d.wk && d.wv && d.wo && d.gate && d.up && d.down && d.ac && d.mc && d.in_norm && d.post_norm &&
           d.q_norm && d.k_norm && d.ac_base && d.mc_base;
}

// DFLASH2_FAST_SHORTLIST=<ranked id file>, DFLASH2_FAST_SHORTLIST_N (default 32768): the first N ids of the file that
// are < vocab, sorted ascending and unique (as DSPARK_SHORTLIST, read here). False: unset or unusable (full head).
bool dfl_read_shortlist(int vocab, std::vector<int32_t> & ids) {
    const char * path = getenv("DFLASH2_FAST_SHORTLIST");
    if (path == nullptr || path[0] == '\0') return false;
    long take = 32768;
    const char * n_env = getenv("DFLASH2_FAST_SHORTLIST_N");
    if (n_env != nullptr && n_env[0] != '\0') take = atol(n_env);
    FILE * f = take > 0 ? fopen(path, "r") : nullptr;
    if (f == nullptr) {
        fprintf(stderr, "dflash2-fast: DFLASH2_FAST_SHORTLIST %s unusable, using the full head\n", path);
        return false;
    }
    long long v = 0;
    while (long(ids.size()) < take && fscanf(f, "%lld", &v) == 1)
        if (v >= 0 && v < vocab) ids.push_back(int32_t(v));
    fclose(f);
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    if (ids.size() < size_t(kTopK)) {
        fprintf(stderr, "dflash2-fast: DFLASH2_FAST_SHORTLIST has %zu usable ids, using the full head\n", ids.size());
        return false;
    }
    fprintf(stderr, "dflash2-fast: DFLASH2_FAST_SHORTLIST N=%zu from %s\n", ids.size(), path);
    return true;
}

// Makes the copies of w on s (once per weights pointer). Runs on s.st, after the token arm.
bool dfl_prep(DflState & s, const dflash2_fast_weights * w) {
    if (s.key == w) return true;
    if (s.st && !s.wallocs.empty()) hipStreamSynchronize(s.st);
    for (void * p : s.wallocs) hipFree(p);
    s.wallocs.clear();
    s.key = nullptr;
    s.id_map = nullptr;
    s.h4 = DflFp4Head{};
    s.ml84.clear();
    s.ml84_a = nullptr;
    s.ml84_as = nullptr;
    s.ml84_c = nullptr;
    s.head_fp4 = false;
    s.head_check = false;
    s.logits_chk = nullptr;
    const int V = w->vocab;
    if (V < kTopK || w->n_head_rows < V) return false;
    // DFLASH2_FAST_HEAD_FP4: the head on the NVFP4 copy. The ML8 head copy is kept only for the check.
    const bool fp4 = dfl_env_on("DFLASH2_FAST_HEAD_FP4");
    const bool fp4_check = fp4 && dfl_env_on("DFLASH2_FAST_HEAD_FP4_CHECK");
    const bool keep_ml8 = !fp4 || fp4_check;
    // head rows: the shortlist (BF16 gather, padded to 16 with the last id; pad rows are never scanned) or the full head
    std::vector<int32_t> ids;
    const bool sl = dfl_read_shortlist(V, ids);
    const int n_real = sl ? int(ids.size()) : V;
    const int rows = sl ? (n_real + 15) / 16 * 16 : V;
    if (sl) {
        const int32_t last = ids.back();
        ids.resize(size_t(rows), last);
    }
    const int lld = (rows + 15) / 16 * 16;   // logits row stride: multiple of 16 (the ML8_4 head writes its padded rows)
    if (!dfl_alloc(&s.logits, size_t(kMaskRows) * lld, &s.wallocs)) return false;
    if (fp4_check && !dfl_alloc(&s.logits_chk, size_t(kMaskRows) * lld, &s.wallocs)) return false;
    s.vocab = n_real;
    s.head_rows = rows;
    s.logits_ld = lld;
    s.fc = dfl_ml8(s, w->fc, kHidden, kFeat);
    if (sl) {
        if (!dfl_alloc(&s.id_map, size_t(rows), &s.wallocs)) return false;
        if (hipMemcpyAsync(s.id_map, ids.data(), sizeof(int32_t) * size_t(rows), hipMemcpyHostToDevice, s.st) != hipSuccess)
            return false;
        uint16_t * gath = nullptr;
        if (!dfl_alloc(&gath, size_t(rows) * kHidden, nullptr)) return false;
        dfl_head_gather_kernel<<<dim3(rows), dim3(kThreads), 0, s.st>>>(w->head, s.id_map, gath);
        bool ok = dfl_launched();
        if (ok && keep_ml8) s.head = dfl_ml8(s, gath, rows, kHidden);
        if (ok && fp4) ok = dfl_fp4_make(s, gath, rows);   // FP4 of the shortlist rows
        const bool synced = hipStreamSynchronize(s.st) == hipSuccess;
        (void) hipFree(gath);   // the copies are stream ordered before this sync
        if (!synced || !ok) return false;
    } else {
        s.id_map = nullptr;
        if (keep_ml8) s.head = dfl_ml8(s, w->head, V, kHidden);
        if (fp4 && !dfl_fp4_make(s, w->head, V)) return false;
    }
    s.hidden_norm = dfl_bf16_of(s, w->hidden_norm, kHidden);
    s.final_norm = dfl_bf16_of(s, w->final_norm, kHidden);
    s.embed_norm = dfl_bf16_of(s, w->embed_norm, kHidden);
    for (int l = 0; l < kLayers; ++l)
        if (!dfl_prep_layer(s, w->layer[l], s.lay[l])) return false;
    if (!s.fc || (keep_ml8 && !s.head) || (fp4 && !s.h4.codes) || !s.hidden_norm || !s.final_norm || !s.embed_norm)
        return false;
    dfl_ml84_setup(s);
    s.head_fp4 = fp4;
    s.head_check = fp4_check;
    s.key = w;
    return true;
}

// Allocates the state of a device (its stream and step buffers), once.
bool dfl_init(DflState & s) {
    if (s.ready) return true;
    if (hipStreamCreateWithFlags(&s.st, hipStreamNonBlocking) != hipSuccess) { dfl_fail(); return false; }
    bool ok = dfl_alloc(&s.dh, kRows * kHidden, nullptr) && dfl_alloc(&s.xf, kRows * kHidden, nullptr) &&
              dfl_alloc(&s.coef_f, kRows * 576, nullptr) && dfl_alloc(&s.uf, kRows * kHidden, nullptr) &&
              dfl_alloc(&s.qkv_f, kRows * 6144, nullptr) && dfl_alloc(&s.attf, kRows * kQ * kHd, nullptr) &&
              dfl_alloc(&s.o_f, kRows * kHidden, nullptr) && dfl_alloc(&s.mcoef_f, kRows * 576, nullptr) &&
              dfl_alloc(&s.gu_f, kRows * 2 * kInter, nullptr) && dfl_alloc(&s.actf, kRows * kInter, nullptr) &&
              dfl_alloc(&s.mlp, kRows * kHidden, nullptr) && dfl_alloc(&s.hnm, kMaskRows * kHidden, nullptr) &&
              dfl_alloc(&s.vals, kMaskRows * kTopK, nullptr) && dfl_alloc(&s.prob, kMaskRows, nullptr) &&
              dfl_alloc(&s.top_part, size_t(kMaskRows) * kTopBlocks * kTopStride, nullptr) &&
              dfl_alloc(&s.hp_f, kMaskRows * kRank, nullptr) && dfl_alloc(&s.feats, kChunk * kFeat, nullptr) &&
              dfl_alloc(&s.ctxh, kChunk * kHidden, nullptr) && dfl_alloc(&s.ctxn_f, kChunk * kHidden, nullptr) &&
              dfl_alloc(&s.kvc_f, size_t(kLayers) * kChunk * 2 * kKvDim, nullptr);
    ok = ok && dfl_alloc(&s.x, kRows * kHidden, nullptr) && dfl_alloc(&s.coef, kRows * 576, nullptr) &&
         dfl_alloc(&s.u, kRows * kHidden, nullptr) && dfl_alloc(&s.qkv, kRows * 6144, nullptr) &&
         dfl_alloc(&s.q_out, kRows * kQ * kHd, nullptr) && dfl_alloc(&s.att, kRows * kQ * kHd, nullptr) &&
         dfl_alloc(&s.o, kRows * kHidden, nullptr) && dfl_alloc(&s.mcoef, kRows * 576, nullptr) &&
         dfl_alloc(&s.gu, kRows * 2 * kInter, nullptr) && dfl_alloc(&s.act, kRows * kInter, nullptr) &&
         dfl_alloc(&s.hn, kRows * kHidden, nullptr) && dfl_alloc(&s.hp, kMaskRows * kRank, nullptr) &&
         dfl_alloc(&s.arows, kMaxSeq * kHidden, nullptr) &&
         dfl_alloc(&s.kv, size_t(kLayers) * kMaxSeq * 2 * kKv * kRing * kHd, nullptr) &&
         dfl_alloc(&s.cand, kMaskRows * kTopK, nullptr);
    ok = ok && dfl_alloc(&s.x32, kRows * kHidden, nullptr) && dfl_alloc(&s.u32, kRows * kHidden, nullptr) &&
         dfl_alloc(&s.att32, kRows * kQ * kHd, nullptr) && dfl_alloc(&s.act32, kRows * kInter, nullptr) &&
         dfl_alloc(&s.hn32, kRows * kHidden, nullptr);
    ok = ok && dfl_alloc(&s.iota, kMaxSeq, nullptr) && dfl_alloc(&s.anchor_ids, kMaxSeq, nullptr) &&
         dfl_alloc(&s.pos, kMaxSeq, nullptr) && dfl_alloc(&s.drafts, kMaskRows, nullptr) &&
         dfl_alloc(&s.rows_d, kChunk, nullptr) && dfl_alloc(&s.pos_d, kChunk, nullptr) &&
         dfl_alloc(&s.seq_d, kChunk, nullptr) && dfl_alloc(&s.seqmap, kMaxSeq, nullptr);
    if (!ok) { dfl_fail(); return false; }
    const int32_t iota[kMaxSeq] = {0, 1, 2, 3};
    ok = hipMemcpy(s.iota, iota, sizeof(iota), hipMemcpyHostToDevice) == hipSuccess;
    ok = ok && hipMemsetAsync(s.kv, 0, sizeof(uint16_t) * size_t(kLayers) * kMaxSeq * 2 * kKv * kRing * kHd, s.st) == hipSuccess;
    ok = ok && hipStreamSynchronize(s.st) == hipSuccess;
    if (!ok) { dfl_fail(); return false; }
    s.ready = true;
    return true;
}

// Launch parameters shared by the kernels of a step (per-kernel fields are set by the caller).
dflash2_fast_params dfl_params(const DflState & s, const dflash2_fast_weights * w, int n) {
    dflash2_fast_params p{};
    p.n_seq = n;
    p.ring = kRing;
    p.kv_seqs = kMaxSeq;
    p.inter = kInter;
    p.vocab = w->vocab;
    p.theta = w->theta;
    p.eps = w->eps;
    p.eps2 = w->target_eps;
    p.softcap = w->softcap;
    p.pos = s.pos;
    p.kv = s.kv;
    return p;
}

}  // namespace

// One draft step: FlashRT _draft_program for n_seq sequences (T = 8 * n_seq rows).
// Draft step body (embed .. select) of n sequences on s.st: inputs s.arows / s.anchor_ids / s.pos on the device, drafts in
// s.drafts and probabilities in s.prob. Shared by dflash2_fast_draft_run (host inputs) and dflash2_fast_chain_run.
static int dfl_draft_body(DflState & s, const dflash2_fast_weights * w, int n, int window, bool f32, const int32_t * seq_map) {
    const int T = n * kBlock, M = n * kMask;
    hipStream_t st = s.st;
    void * sv = static_cast<void *>(st);
    (void) T;
    // embed: the anchor row is arows[seq] (iota as the row index); the selector below takes the token ids
    dflash2_fast_params p = dfl_params(s, w, n);
    p.seq_map = seq_map;
    p.anchor = s.iota;
    p.embed = s.arows;
    p.embed_norm = s.embed_norm;
    p.mask_row = w->mask_row;
    p.dh = s.dh;
    p.x = s.x;
    p.x_f32 = f32 ? s.x32 : nullptr;
    p.norm_w = s.lay[0].in_norm;
    int rc = dflash2_fast_embed(&p, sv);
    if (rc != DFLASH2_FAST_OK) return rc;

    for (int l = 0; l < kLayers; ++l) {
        const DflLayer & L = s.lay[l];
        dflash2_fast_params q = p;
        // attention-conv coefficients of x, input convolution (part 0)
        if (!f32 && !dfl_bf2f(s.x, s.xf, size_t(T) * kHidden, st)) return dfl_fail();
        ikf_seg g_ac = dfl_seg(L.ac, IKF_W_ML8, 576, kHidden, f32 ? s.x32 : s.xf, kHidden, s.coef_f, 576);
        if (!dfl_gemv(s, &g_ac, 1, T, st) || (!f32 && !dfl_f2bf(s.coef_f, s.coef, size_t(T) * 576, st))) return dfl_fail();
        q.src = f32 ? nullptr : s.x;
        q.src_f32 = f32 ? s.x32 : nullptr;
        q.dst = s.u;
        q.dst_f32 = f32 ? s.u32 : nullptr;
        q.coef = s.coef;
        q.coef_f32 = f32 ? s.coef_f : nullptr;
        q.coef_part = 0;
        q.base = L.ac_base;
        if ((rc = dflash2_fast_conv(&q, sv)) != DFLASH2_FAST_OK) return rc;
        // qkv = [wq; wk; wv] . u, then qk and attention
        if (!f32 && !dfl_bf2f(s.u, s.uf, size_t(T) * kHidden, st)) return dfl_fail();
        const float * uin = f32 ? s.u32 : s.uf;
        ikf_seg g_qkv[3] = {
            dfl_seg(L.wq, IKF_W_ML8, kQ * kHd, kHidden, uin, kHidden, s.qkv_f, 6144),
            dfl_seg(L.wk, IKF_W_ML8, kKvDim, kHidden, uin, kHidden, s.qkv_f + kQ * kHd, 6144),
            dfl_seg(L.wv, IKF_W_ML8, kKvDim, kHidden, uin, kHidden, s.qkv_f + kQ * kHd + kKvDim, 6144),
        };
        if (!dfl_gemv(s, g_qkv, 3, T, st) || (!f32 && !dfl_f2bf(s.qkv_f, s.qkv, size_t(T) * 6144, st))) return dfl_fail();
        q.layer = l;
        q.qkv = s.qkv;
        q.qkv_f32 = f32 ? s.qkv_f : nullptr;
        q.q_norm = L.q_norm;
        q.k_norm = L.k_norm;
        q.q_out = s.q_out;
        if ((rc = dflash2_fast_qk(&q, sv)) != DFLASH2_FAST_OK) return rc;
        q.window = window;
        q.attn_out = s.att;
        q.att_f32 = f32 ? s.att32 : nullptr;
        if ((rc = dflash2_fast_attention(&q, sv)) != DFLASH2_FAST_OK) return rc;
        // o = wo . att, then the output convolution (part 1) with the post-attention norm
        if (!f32 && !dfl_bf2f(s.att, s.attf, size_t(T) * kQ * kHd, st)) return dfl_fail();
        ikf_seg g_o = dfl_seg(L.wo, IKF_W_ML8, kHidden, kQ * kHd, f32 ? s.att32 : s.attf, kQ * kHd, s.o_f, kHidden);
        if (!dfl_gemv(s, &g_o, 1, T, st) || (!f32 && !dfl_f2bf(s.o_f, s.o, size_t(T) * kHidden, st))) return dfl_fail();
        q.src = f32 ? nullptr : s.o;
        q.src_f32 = f32 ? s.o_f : nullptr;
        q.coef = s.coef;
        q.coef_f32 = f32 ? s.coef_f : nullptr;
        q.coef_part = 1;
        q.base = L.ac_base + 2 * kHidden;
        q.dh = s.dh;
        q.x = s.x;
        q.x_f32 = f32 ? s.x32 : nullptr;
        q.norm_w = L.post_norm;
        if ((rc = dflash2_fast_conv_add_norm(&q, sv)) != DFLASH2_FAST_OK) return rc;
        // MLP-conv coefficients of x, input convolution (part 0)
        if (!f32 && !dfl_bf2f(s.x, s.xf, size_t(T) * kHidden, st)) return dfl_fail();
        ikf_seg g_mc = dfl_seg(L.mc, IKF_W_ML8, 576, kHidden, f32 ? s.x32 : s.xf, kHidden, s.mcoef_f, 576);
        if (!dfl_gemv(s, &g_mc, 1, T, st) || (!f32 && !dfl_f2bf(s.mcoef_f, s.mcoef, size_t(T) * 576, st))) return dfl_fail();
        q.src = f32 ? nullptr : s.x;
        q.src_f32 = f32 ? s.x32 : nullptr;
        q.dst = s.u;
        q.dst_f32 = f32 ? s.u32 : nullptr;
        q.coef = s.mcoef;
        q.coef_f32 = f32 ? s.mcoef_f : nullptr;
        q.coef_part = 0;
        q.base = L.mc_base;
        if ((rc = dflash2_fast_conv(&q, sv)) != DFLASH2_FAST_OK) return rc;
        // silu(gate . u) * (up . u)
        if (!f32 && !dfl_bf2f(s.u, s.uf, size_t(T) * kHidden, st)) return dfl_fail();
        const float * uin2 = f32 ? s.u32 : s.uf;
        ikf_seg g_gu[2] = {
            dfl_seg(L.gate, IKF_W_ML8, kInter, kHidden, uin2, kHidden, s.gu_f, 2 * kInter),
            dfl_seg(L.up, IKF_W_ML8, kInter, kHidden, uin2, kHidden, s.gu_f + kInter, 2 * kInter),
        };
        if (!dfl_gemv(s, g_gu, 2, T, st) || (!f32 && !dfl_f2bf(s.gu_f, s.gu, size_t(T) * 2 * kInter, st))) return dfl_fail();
        q.gu = s.gu;
        q.gu_f32 = f32 ? s.gu_f : nullptr;
        q.act = s.act;
        q.act_f32 = f32 ? s.act32 : nullptr;
        q.inter = kInter;
        if ((rc = dflash2_fast_silu(&q, sv)) != DFLASH2_FAST_OK) return rc;
        // down . act (FP32 output), then the MLP-conv output convolution (part 1) with the next norm
        if (!f32 && !dfl_bf2f(s.act, s.actf, size_t(T) * kInter, st)) return dfl_fail();
        ikf_seg g_dn = dfl_seg(L.down, IKF_W_ML8, kHidden, kInter, f32 ? s.act32 : s.actf, kInter, s.mlp, kHidden);
        if (!dfl_gemv(s, &g_dn, 1, T, st)) return dfl_fail();
        const bool last = l + 1 == kLayers;
        q.src = nullptr;
        q.src_f32 = s.mlp;
        q.coef = s.mcoef;
        q.coef_f32 = f32 ? s.mcoef_f : nullptr;
        q.coef_part = 1;
        q.base = L.mc_base + 2 * kHidden;
        q.dh = s.dh;
        q.norm_w = last ? s.final_norm : s.lay[l + 1].in_norm;
        q.x = last ? s.hn : s.x;
        q.x_f32 = f32 ? (last ? s.hn32 : s.x32) : nullptr;
        if ((rc = dflash2_fast_conv_add_norm(&q, sv)) != DFLASH2_FAST_OK) return rc;
    }

    // mask rows 1..7: logits on the head copy, top 16 and the largest probability, selector projection, select
    if (f32) dfl_mask_gather_f32_kernel<<<dim3(M), dim3(kThreads), 0, st>>>(s.hn32, s.hnm);
    else dfl_mask_gather_kernel<<<dim3(M), dim3(kThreads), 0, st>>>(s.hn, s.hnm);
    if (!dfl_launched()) return dfl_fail();
    if (s.head_fp4) {
        if (!dfl_head_fp4_gemv(s.h4, s.hnm, kHidden, s.logits, s.logits_ld, M, st)) return dfl_fail();
        static bool fp4_checked = false;   // DFLASH2_FAST_HEAD_FP4_CHECK: the first draft of the process only
        if (s.head_check && !fp4_checked) {
            fp4_checked = true;
            if (!dfl_head_check(s, M, st)) return dfl_fail();
        }
    } else {
        ikf_seg g_head = dfl_seg(s.head, IKF_W_ML8, s.head_rows, kHidden, s.hnm, kHidden, s.logits, s.logits_ld);
        if (!dfl_gemv(s, &g_head, 1, M, st)) return dfl_fail();
    }
    dflash2_fast_params tk = p;
    tk.vocab = s.vocab;
    tk.logits = s.logits;
    tk.logits_ld = s.logits_ld;
    tk.id_map = s.id_map;
    tk.top_vals = s.vals;
    tk.top_ids = s.cand;
    tk.top_prob = s.prob;
    tk.top_part = s.top_part;
    if ((rc = dflash2_fast_topk(&tk, sv)) != DFLASH2_FAST_OK) return rc;
    ikf_seg g_sel = dfl_seg(w->sel_proj, IKF_W_BF16, kRank, kHidden, s.hnm, kHidden, s.hp_f, kRank);
    if (!dfl_gemv(s, &g_sel, 1, M, st) || (!f32 && !dfl_f2bf(s.hp_f, s.hp, size_t(M) * kRank, st))) return dfl_fail();
    dflash2_fast_params se = p;
    se.anchor = s.anchor_ids;
    se.cand = s.cand;
    se.vals = s.vals;
    se.hp = s.hp;
    se.hp_f32 = f32 ? s.hp_f : nullptr;
    se.pred_cb = w->pred_cb;
    se.succ_cb = w->succ_cb;
    se.drafts = s.drafts;
    if ((rc = dflash2_fast_select(&se, sv)) != DFLASH2_FAST_OK) return rc;

    return DFLASH2_FAST_OK;
}

extern "C" int dflash2_fast_draft_run(const dflash2_fast_draft_args * a) {
    if (a == nullptr || a->weights == nullptr || a->n_seq < 1 || a->n_seq > kMaxSeq || a->anchor_rows == nullptr ||
        a->anchor_ids == nullptr || a->pos == nullptr || a->out_drafts == nullptr || a->out_prob == nullptr ||
        a->ring != kRing || a->window < 1 || a->window + kBlock > a->ring)
        return DFLASH2_FAST_EINVAL;
    const int dv = rfp_dev_slot();
    if (dv < 0 || dv >= kDevSlots) return DFLASH2_FAST_EINVAL;
    DflCallGuard guard(dv);
    DflState & s = dfl_cur(dv);
    if (!dfl_init(s)) return DFLASH2_FAST_EHIP;
    guard.arm(s.st);
    const dflash2_fast_weights * w = a->weights;
    if (!dfl_prep(s, w)) return dfl_fail();

    const int n = a->n_seq, M = n * kMask;
    hipStream_t st = s.st;
    // DFLASH2_FAST_F32IO=1: the GEMV operands come from FP32 copies the kernels write (no converter launches)
    const bool f32 = dfl_env_on("DFLASH2_FAST_F32IO");
    if (hipMemcpyAsync(s.arows, a->anchor_rows, sizeof(uint16_t) * size_t(n) * kHidden, hipMemcpyHostToDevice, st) !=
            hipSuccess ||
        hipMemcpyAsync(s.anchor_ids, a->anchor_ids, sizeof(int32_t) * n, hipMemcpyHostToDevice, st) != hipSuccess ||
        hipMemcpyAsync(s.pos, a->pos, sizeof(int32_t) * n, hipMemcpyHostToDevice, st) != hipSuccess)
        return dfl_fail();
    // ring_seq (compacted steps): block s reads and writes the KV ring of slot ring_seq[s]; null: slot s
    const int32_t * seq_map = nullptr;
    if (a->ring_seq != nullptr) {
        if (hipMemcpyAsync(s.seqmap, a->ring_seq, sizeof(int32_t) * n, hipMemcpyHostToDevice, st) != hipSuccess)
            return dfl_fail();
        seq_map = s.seqmap;
    }

    {
        const int rcb = dfl_draft_body(s, w, n, a->window, f32, seq_map);
        if (rcb != DFLASH2_FAST_OK) return rcb;
    }
    if (hipMemcpyAsync(a->out_drafts, s.drafts, sizeof(int32_t) * M, hipMemcpyDeviceToHost, st) != hipSuccess ||
        hipMemcpyAsync(a->out_prob, s.prob, sizeof(float) * M, hipMemcpyDeviceToHost, st) != hipSuccess ||
        hipStreamSynchronize(st) != hipSuccess)
        return dfl_fail();
    return DFLASH2_FAST_OK;
}

// One context chunk of m rows on s.st (rows / positions / sequences already in s.rows_d / s.pos_d / s.seq_d): features ->
// fc -> hidden norm -> K / V of every layer -> the ring. Shared by dflash2_fast_ctx_run and dflash2_fast_chain_run.
static int dfl_ctx_chunk(DflState & s, const dflash2_fast_weights * w, const float * taps, size_t taps_ld, int m) {
    hipStream_t st = s.st;
    DflKnorm kn{};
    for (int l = 0; l < kLayers; ++l) kn.k[l] = s.lay[l].k_norm;
    // features (BF16 values) -> fc -> hidden norm
    dfl_ctx_gather_kernel<<<dim3((kFeat + kThreads - 1) / kThreads, m), dim3(kThreads), 0, st>>>(
        taps, taps_ld, s.rows_d, s.feats);
    if (!dfl_launched()) return dfl_fail();
    ikf_seg g_fc = dfl_seg(s.fc, IKF_W_ML8, kHidden, kFeat, s.feats, kFeat, s.ctxh, kHidden);
    if (!dfl_gemv(s, &g_fc, 1, m, st)) return dfl_fail();
    dfl_rms_f32_kernel<<<dim3(m), dim3(kThreads), 0, st>>>(s.ctxh, s.hidden_norm, s.ctxn_f, w->eps);
    if (!dfl_launched()) return dfl_fail();
    // K / V projections of every layer (kvc [layer][kChunk][2 x 1024])
    for (int l = 0; l < kLayers; ++l) {
        float * kvc_l = s.kvc_f + size_t(l) * kChunk * 2 * kKvDim;
        ikf_seg g_kv[2] = {
            dfl_seg(s.lay[l].wk, IKF_W_ML8, kKvDim, kHidden, s.ctxn_f, kHidden, kvc_l, 2 * kKvDim),
            dfl_seg(s.lay[l].wv, IKF_W_ML8, kKvDim, kHidden, s.ctxn_f, kHidden, kvc_l + kKvDim, 2 * kKvDim),
        };
        if (!dfl_gemv(s, g_kv, 2, m, st)) return dfl_fail();
    }
    dfl_ctx_rows_kernel<<<dim3(m, kLayers), dim3(kThreads), 0, st>>>(s.kvc_f, s.pos_d, s.seq_d, s.kv, kn, w->theta,
                                                                      w->eps);
    if (!dfl_launched()) return dfl_fail();
    return DFLASH2_FAST_OK;
}

// One context step: FlashRT _context_calls, in chunks of kChunk rows. Writes the drafter K / V ring.
extern "C" int dflash2_fast_ctx_run(const dflash2_fast_ctx_args * a) {
    if (a == nullptr || a->weights == nullptr || a->n_rows < 1 || a->taps == nullptr || a->taps_ld < kFeat ||
        a->rows == nullptr || a->pos == nullptr || a->seq == nullptr || a->ring != kRing)
        return DFLASH2_FAST_EINVAL;
    for (int i = 0; i < a->n_rows; ++i)
        if (a->rows[i] < 0 || a->pos[i] < 0 || a->seq[i] < 0 || a->seq[i] >= kMaxSeq) return DFLASH2_FAST_EINVAL;
    const int dv = rfp_dev_slot();
    if (dv < 0 || dv >= kDevSlots) return DFLASH2_FAST_EINVAL;
    DflCallGuard guard(dv);
    DflState & s = dfl_cur(dv);
    if (!dfl_init(s)) return DFLASH2_FAST_EHIP;
    guard.arm(s.st);
    const dflash2_fast_weights * w = a->weights;
    if (!dfl_prep(s, w)) return dfl_fail();

    hipStream_t st = s.st;
    DflKnorm kn{};
    for (int l = 0; l < kLayers; ++l) kn.k[l] = s.lay[l].k_norm;
    for (int c0 = 0; c0 < a->n_rows; c0 += kChunk) {
        const int m = a->n_rows - c0 < kChunk ? a->n_rows - c0 : kChunk;
        if (hipMemcpyAsync(s.rows_d, a->rows + c0, sizeof(int32_t) * m, hipMemcpyHostToDevice, st) != hipSuccess ||
            hipMemcpyAsync(s.pos_d, a->pos + c0, sizeof(int32_t) * m, hipMemcpyHostToDevice, st) != hipSuccess ||
            hipMemcpyAsync(s.seq_d, a->seq + c0, sizeof(int32_t) * m, hipMemcpyHostToDevice, st) != hipSuccess)
            return dfl_fail();
        {
            const int rcc = dfl_ctx_chunk(s, w, a->taps, size_t(a->taps_ld), m);
            if (rcc != DFLASH2_FAST_OK) return rcc;
        }
    }
    if (hipStreamSynchronize(st) != hipSuccess) return dfl_fail();
    return DFLASH2_FAST_OK;
}


// ---- IKF_CHAIN (dflash2_fast_chain_run) ----
__global__ void dfl_chain_ctx_prep_kernel(const int32_t * ctl, int stride, int wseq, int W, int Tc, const int32_t * batch_pos,
                                          int32_t * rows, int32_t * pos, int32_t * seq) {
    for (int t = threadIdx.x; t < Tc; t += blockDim.x) {
        rows[t] = t;
        pos[t] = batch_pos[t];
        seq[t] = ctl[(size_t) (t / W) * stride + wseq];
    }
}
__global__ void dfl_chain_anchor_kernel(const int32_t * ctl, int stride, int wp, int wa, int wseq, const uint16_t * emb,
                                        int64_t emb_stride, uint16_t * arows, int32_t * anchor_ids, int32_t * pos,
                                        int32_t * seqmap) {
    const int b = blockIdx.x;
    const int A = ctl[(size_t) b * stride + wa];
    const int Ac = A < 0 ? 0 : A;
    if (threadIdx.x == 0) {
        anchor_ids[b] = Ac;
        pos[b] = ctl[(size_t) b * stride + wp];
        seqmap[b] = ctl[(size_t) b * stride + wseq];
    }
    const uint16_t * src = emb + (size_t) Ac * (size_t) emb_stride;
    for (int e = threadIdx.x; e < kHidden; e += blockDim.x) arows[(size_t) b * kHidden + e] = src[e];
}
__global__ void dfl_chain_out_kernel(int32_t * ctl, int stride, int wd, const int32_t * drafts, int W) {
    const int b = blockIdx.x;
    for (int i = 1 + threadIdx.x; i < W; i += blockDim.x) ctl[(size_t) b * stride + wd + i - 1] = drafts[b * kMask + i - 1];
}

extern "C" int dflash2_fast_chain_run(const dflash2_fast_chain_args * a) {
    if (a == nullptr || a->weights == nullptr || a->S < 1 || a->S > kMaxSeq || a->W < 2 || a->W - 1 > kMask ||
        a->S * a->W > kChunk || a->ctl == nullptr || a->taps == nullptr || a->taps_ld < kFeat || a->batch_pos == nullptr ||
        (a->draft && a->emb == nullptr) || a->ring != kRing || a->window < 1 || a->window + kBlock > a->ring ||
        a->ctl_draft + a->W - 1 > a->ctl_stride)
        return DFLASH2_FAST_EINVAL;
    const int dv = rfp_dev_slot();
    if (dv < 0 || dv >= kDevSlots) return DFLASH2_FAST_EINVAL;
    DflCallGuard guard(dv);
    DflState & s = dfl_cur(dv);
    if (!dfl_init(s)) return DFLASH2_FAST_EHIP;
    hipStream_t st = s.st;
    if (a->ev_wait && hipStreamWaitEvent(st, (hipEvent_t) a->ev_wait, 0) != hipSuccess) return dfl_fail();
    guard.arm(st);
    const dflash2_fast_weights * w = a->weights;
    if (!dfl_prep(s, w)) return dfl_fail();
    const int S = a->S, W = a->W, Tc = S * W;
    dfl_chain_ctx_prep_kernel<<<dim3(1), dim3(64), 0, st>>>(a->ctl, a->ctl_stride, a->ctl_seq, W, Tc, a->batch_pos, s.rows_d,
                                                            s.pos_d, s.seq_d);
    if (!dfl_launched()) return dfl_fail();
    int rc = dfl_ctx_chunk(s, w, a->taps, size_t(a->taps_ld), Tc);
    if (rc != DFLASH2_FAST_OK) return rc;
    if (a->draft) {
        dfl_chain_anchor_kernel<<<dim3(S), dim3(kThreads), 0, st>>>(a->ctl, a->ctl_stride, a->ctl_p, a->ctl_anch, a->ctl_seq,
                                                                     a->emb, a->emb_stride, s.arows, s.anchor_ids, s.pos,
                                                                     s.seqmap);
        if (!dfl_launched()) return dfl_fail();
        rc = dfl_draft_body(s, w, S, a->window, dfl_env_on("DFLASH2_FAST_F32IO"), s.seqmap);
        if (rc != DFLASH2_FAST_OK) return rc;
        dfl_chain_out_kernel<<<dim3(S), dim3(64), 0, st>>>(a->ctl, a->ctl_stride, a->ctl_draft, s.drafts, W);
        if (!dfl_launched()) return dfl_fail();
    }
    if (a->ev_done && hipEventRecord((hipEvent_t) a->ev_done, st) != hipSuccess) return dfl_fail();
    return DFLASH2_FAST_OK;
}

extern "C" void dflash2_fast_reset(int seq) {
    // ring slots are overwritten by position: nothing to clear
    (void) seq;
}

// Device probabilities of the last draft step of device slot dv: row s * kMask + i = the largest softmax probability of
// draft i + 1 of slot s (dfl_draft_body). Null for a bad slot. Valid until the next draft step of that device.
extern "C" const float * dflash2_fast_last_prob(int dv) {
    if (dv < 0 || dv >= kDevSlots) return nullptr;
    return dfl_cur(dv).prob;
}

extern "C" void * dflash2_fast_proc_address(const char * name) {
    if (name == nullptr) return nullptr;
    if (strcmp(name, "dflash2_fast_draft_run") == 0) return (void *) &dflash2_fast_draft_run;
    if (strcmp(name, "dflash2_fast_ctx_run") == 0) return (void *) &dflash2_fast_ctx_run;
    if (strcmp(name, "dflash2_fast_reset") == 0) return (void *) &dflash2_fast_reset;
    if (strcmp(name, "dflash2_fast_chain_run") == 0) return (void *) &dflash2_fast_chain_run;
    if (strcmp(name, "dflash2_fast_last_prob") == 0) return (void *) &dflash2_fast_last_prob;
    return nullptr;
}
