// ik-attn.cu -- Inkling-2 attention for the dedicated fast path (inkling2_loop), gfx1201 (RDNA4, wave32, HIP).
// Contract: inkling-fast.h section 3 (ikf_attn, ikf_attn_ws_bytes). Owned by agent A2.
//
// ---------------------------------------------------------------------------------------------------------------
// SEMANTICS (derived from the ggml graph; evidence in reports/FP-A2.txt)
//
// Per query token t, query head h (kv head g = h / 3), key position p_j (cache entry), d_j = pos_t - p_j:
//   valid_j  = p_j <= pos_t  and  p_j >= lo_t,  lo_t = 0 (full) or max(0, pos_t - window + 1) (SWA)
//              [src/llama-hparams.h:616-630 STANDARD: masked iff p1 - p0 >= n_swa; caller p0=key, p1=query,
//               cf. src/llama-kv-cache.cpp:1469]
//   bidx_j   = d_j if 0 <= d_j < extent else "pad" (bias row = 0)
//              [src/llama-kv-cache.cpp:2556-2566 set_input_relative_pos: distance in [0,extent) else extent]
//   B_j      = sum_r r[t][h][r] * rel_bias[bidx_j][r]           (0 for the pad row)
//              [src/models/inkling2.cpp:358 table = mul_mat(pad(rel_bias, row+1 zeros), Rcur)]
//   The graph subtracts the per-query sink from the WHOLE table, pad row included
//              [src/models/inkling2.cpp:361 table = table - sinks, sinks = attn_sink_proj . x, :355]
//   kq_b     = table - sink_h, added to the raw q.k logits (llama-graph.cpp:5022-5023), and the sum is then
//              scaled by kq_scale = 1/sqrt(hd) inside ggml_soft_max_ext (llama-graph.cpp:5027;
//              ggml-cpu/ops.cpp:6160-6170: wp = scale*sp + mask). The sink used in the graph is a ZERO tensor
//              (inkling2.cpp:369) and ggml-cpu/ops.cpp:6188 adds it to the denominator as a RAW logit.
//   So, with x_j the softmax input:
// WRONG (fixed 2026-11-22, bias and sink are NOT scaled; see line 175): //       x_j = scale * (q.k_j + B_j - sink_h)  for valid keys,  extra logit = 0 (zero value vector)
// WRONG (fixed 2026-11-22, bias and sink are NOT scaled; see line 175): //       out_h = sum_j exp(x_j) v_j / (1 + sum_k exp(x_k))
// WRONG (fixed 2026-11-22, bias and sink are NOT scaled; see line 175): //             = sum_j exp(L_j) v_j / (exp(c) + sum_k exp(L_k)),  L_j = scale*(q.k_j + B_j),  c = scale*sink_h
// WRONG (fixed 2026-11-22, bias and sink are NOT scaled; see line 175): //   i.e. the sink is an extra key with logit c = scale*sink_h and a zero value (the uniform -sink shift of the
//   pad row is absorbed by this identity, so pad-row keys have B = 0).
//   Output gate: out = out_h * sigmoid(gate[t][h*hd+d])   (inkling2.cpp:375, gate is the raw wqkv_gate . x)
//   Relative extent: SWA layers extent = n_swa, full layers extent = n_relative_extent (inkling2.cpp:111).
//
// KV layout: slot of position p is p % cap (full layers: cap = n_ctx, so p % cap = p; SWA layers: cap = window +
// IKF_MAX_CHUNK ring). Two formats (inkling-fast.h, IKF_KV_*):
//   BF16:   [cap][n_head_kv][hd] uint16.
//   ML8_4:  [cap][4] blocks of BLK = 2*SC+160 B (SC = kv_sc: 2 = 164 B default, 1 = 162 B legacy; inkling-fast.h),
//           4*BLK B per position, dequantized in-kernel through the
//           per-layer K/V LUTs staged to LDS (ikf_ml8_chunk8). K is f32 in decode LDS, bf16 in prefill WMMA tiles;
//           V is bf16 in both (the existing bf16 V tile). Dequant error is the ml8 error, not added bf16 error.
//
// ---------------------------------------------------------------------------------------------------------------
// DESIGN
//  - One kernel for decode/verify (T <= 16) and for prefill (T <= IKF_MAX_CHUNK): a block owns
//    (kv head g, key split s, query tile qt of TT tokens). Its 3*TT query rows (3 q heads of the GQA group x TT
//    tokens) share every K/V load (GQA reuse). Keys are walked in tiles of 32 staged in LDS (K as f32 with a padded
//    row stride, V as bf16 16-byte copies). Scores, bias and online softmax per query row; the PV product is
//    thread-per-dim (thread d owns output dim d of every row) so V is read with coalesced 2-byte LDS loads.
//  - Split-KV: nsplit = ceil(n_kv / keys_per_split) on the host (decode: <= 128 splits, keys_per_split >= 32 and
//    growing with n_kv, see ikf_attn_plan; prefill: 1024);
//    keys of split s are [lo_all + s*kps, lo_all + (s+1)*kps) clipped to the device-derived range
//    [lo_all, hi_all] where hi_all = max pos[t], lo_all = min lo_t over the tile. Splits past the real range
//    early-exit with (m=-inf, l=0, acc=0). Device pos is read in-kernel, so one captured graph serves every pos.
//  - Partials ws: acc [nsplit][T][n_head][hd] f32, then ml [nsplit][T][n_head][2] f32 (m, l). The offset of ml is
//    computed from the ws-sizing split count, so the host may use fewer splits than ws was sized for.
//  - Combine kernel: per (t, h): M = max(c, m_s); den = exp(c-M) + sum_s l_s exp(m_s-M);
//    num = sum_s acc_s exp(m_s-M); out = num/den * sigmoid(gate).
//
// PORT IDEAS (no code copied): vllm-redshift _rel_attention_kernel / _rel_prefill_kernel
//   (/tmp/rs/r/models/inkling2-mini/patches/model/0201-inkling2-amd-gfx1201.patch, ops/attention.py): the
//   relative-bias index, sink handling and GQA row layout. maya attn_decode_mma_kernel / combine
//   (/tmp/maya/maya-inkling-mini/src/ik2/ik2_kernels.cu): split-KV partial layout and combine with gate.
// PREFILL (T > 16): WMMA flash kernel ikf_attn_prefill_kernel (bf16 Q/K/P, f32 softmax and accumulators),
//   64 tokens x 3 heads per block, split-KV partials reduced by the shared combine kernel.
// ---------------------------------------------------------------------------------------------------------------

#include "inkling-fast.h"
#include "ik-kstamp.cuh"
#include "ik-attn-body.cuh"
#include "../rdna4-fast/rfp-prog.h"
#include "ik-ops.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <math.h>
#include <stdint.h>


// split plan: nsplit and keys per split from an upper bound on the key range. Host and device agree by construction.
// decode (dec: T <= 16, or a multi-sequence batch with T <= IKF_MS_T): at most IKF_MAX_NS splits (IKF_DEC1_MAX_NS for
// T == 1); keys per split >= 32, multiple of 32.
// T = 2..16 decode split cap: IKF_ATT_NS_CAP_T (default IKF_MAX_NS, at most IKF_DEC1_MAX_NS; the ws stride follows it)
static int ikf_decT_ns_cap() {
    static const int v = [] {
        const char * e = getenv("IKF_ATT_NS_CAP_T");
        const int c = e ? atoi(e) : IKF_MAX_NS;
        return c >= 1 && c <= IKF_DEC1_MAX_NS ? c : IKF_MAX_NS;
    }();
    return v;
}

static void ikf_attn_plan(int T, int n_kv, bool dec, int * nsplit, int * kps) {
    if (dec) {
        // T == 1 split cap: IKF_ATT_NS_CAP (default IKF_DEC1_MAX_NS, unchanged). Lower = fewer blocks and a shorter combine
        // at short contexts, but more keys per split at long contexts.
        static const int dec1_ns_cap = [] {
            const char * e = getenv("IKF_ATT_NS_CAP");
            const int v = e ? atoi(e) : IKF_DEC1_MAX_NS;
            return v >= 1 && v <= IKF_DEC1_MAX_NS ? v : IKF_DEC1_MAX_NS;
        }();
        const int cap_ns = T == 1 ? dec1_ns_cap : ikf_decT_ns_cap();
        int per = (n_kv + cap_ns - 1) / cap_ns;
        if (per < IKF_KTILE) per = IKF_KTILE;
        per = (per + IKF_KTILE - 1) / IKF_KTILE * IKF_KTILE;
        int ns = (n_kv + per - 1) / per;
        if (ns < 1) ns = 1;
        *nsplit = ns;
        *kps    = per;
        return;
    }
    int ns = (n_kv + IKF_PF_SPLIT - 1) / IKF_PF_SPLIT;
    if (ns < 1)  ns = 1;
    if (ns > 16) ns = 16;
    int per = (n_kv + ns - 1) / ns;
    per = (per + IKF_PF_KT - 1) / IKF_PF_KT * IKF_PF_KT;
    *nsplit = ns;
    *kps    = per;
}

// split count stride of the ws layout. Decode uses a fixed stride so that any launch split count <= IKF_MAX_NS fits.
static int ikf_attn_ns_ws(int T, int n_kv_max, bool dec) {
    if (T == 1) return IKF_DEC1_MAX_NS;
    if (dec) return ikf_decT_ns_cap() > IKF_MAX_NS ? ikf_decT_ns_cap() : IKF_MAX_NS;
    int ns = 1, kps = 1;
    ikf_attn_plan(T, n_kv_max, false, &ns, &kps);
    return ns;
}

// ---------------------------------------------------------------------------------------------------------------
// ---------------------------------------------------------------------------------------------------------------
template <int TT, int SC>
__global__ void __launch_bounds__(IKF_THREADS)
ikf_attn_split_kernel(const float * __restrict__ q, const float * __restrict__ r, const float * __restrict__ rel_bias,
                      const void * __restrict__ kc, const void * __restrict__ vc,
                      const uint8_t * __restrict__ lut_k, const uint8_t * __restrict__ lut_v, int ml8,
                      const int32_t * __restrict__ pos, float * __restrict__ ws_acc, float * __restrict__ ws_ml,
                      int T, int cap, int is_swa, int window, int extent, int n_head, int kps, float scale,
                      const int32_t * __restrict__ ms) {
    __shared__ ikf_attn_split_lds<TT> s;
    ikf_attn_split_body<TT, SC>(ikf_attn_split_args{q, r, rel_bias, kc, vc, lut_k, lut_v, ml8, pos, ws_acc, ws_ml, T, cap, is_swa, window, extent, n_head, kps, scale, ms}, rfp_vb_hw(), s);
}

template <int TT, int SC, bool SKIPFIT = false>
__global__ void __launch_bounds__(IKF_DEC_THREADS)
ikf_attn_dec_ml8_kernel(const float * __restrict__ q, const float * __restrict__ r, const float * __restrict__ rel_bias,
                        const uint8_t * __restrict__ kc, const uint8_t * __restrict__ vc,
                        const uint8_t * __restrict__ lut_k, const uint8_t * __restrict__ lut_v,
                        const int32_t * __restrict__ pos, float * __restrict__ ws_acc, float * __restrict__ ws_ml,
                        int T, int cap, int is_swa, int window, int extent, int n_head, int kps, float scale,
                        const int32_t * __restrict__ ms,
                        int k_lo, int k_hi) {
    __shared__ ikf_attn_dec_ml8_lds<TT, SC> s;
    ikf_attn_dec_ml8_body<TT, SC, SKIPFIT>(ikf_attn_dec_ml8_args{q, r, rel_bias, kc, vc, lut_k, lut_v, pos, ws_acc, ws_ml, T, cap, is_swa, window, extent, n_head, kps, scale, ms, k_lo, k_hi}, rfp_vb_hw(), s);
}

__global__ void __launch_bounds__(IKF_V2_THREADS)
ikf_attn_dec1_v2(const float * __restrict__ q, const float * __restrict__ r, const float * __restrict__ rel_bias,
                 const uint8_t * __restrict__ kc, const uint8_t * __restrict__ vc,
                 const uint8_t * __restrict__ lut_k, const uint8_t * __restrict__ lut_v,
                 const int32_t * __restrict__ pos, float * __restrict__ ws_acc, float * __restrict__ ws_ml,
                 int cap, int is_swa, int window, int extent, int n_head, int kps, float scale,
                 const int32_t * __restrict__ ms) {
    __shared__ ikf_attn_dec1_v2_lds s;
    ikf_attn_dec1_v2_body(ikf_attn_dec1_v2_args{q, r, rel_bias, kc, vc, lut_k, lut_v, pos, ws_acc, ws_ml, cap, is_swa, window, extent, n_head, kps, scale, ms}, rfp_vb_hw(), s);
}

__global__ void __launch_bounds__(IKF_CMB_THREADS)
ikf_attn_combine_kernel(const float * __restrict__ ws_acc, const float * __restrict__ ws_ml,
                        const float * __restrict__ sink, const float * __restrict__ gate,
                        float * __restrict__ out, int T, int n_head, int ns, int skipz,
                        const float * __restrict__ x_acc, const float * __restrict__ x_ml) {
    IKF_KST_GUARD(IKF_KST_ATTN_COMBINE);
    __shared__ ikf_attn_combine_lds s;
    ikf_attn_combine_body(ikf_attn_combine_args{ws_acc, ws_ml, sink, gate, out, T, n_head, ns, skipz, x_acc, x_ml}, rfp_vb_hw(), s);
}

__global__ void __launch_bounds__(IKF_CMBP_WAVES * 32)
ikf_attn_combine_pf_kernel(const float * __restrict__ ws_acc, const float * __restrict__ ws_ml,
                           const float * __restrict__ sink, const float * __restrict__ gate,
                           float * __restrict__ out, int T, int n_head, int ns,
                           const float * __restrict__ x_acc, const float * __restrict__ x_ml) {
    __shared__ ikf_attn_combine_pf_lds s;
    ikf_attn_combine_pf_body(ikf_attn_combine_pf_args{ws_acc, ws_ml, sink, gate, out, T, n_head, ns, x_acc, x_ml}, rfp_vb_hw(), s);
}


template <int SC>
__global__ void __launch_bounds__(IKF_PF_THREADS)
ikf_attn_prefill_kernel(const float * __restrict__ q, const float * __restrict__ r, const float * __restrict__ rel_bias,
                        const void * __restrict__ kc, const void * __restrict__ vc,
                        const uint8_t * __restrict__ lut_k, const uint8_t * __restrict__ lut_v, int ml8,
                        const int32_t * __restrict__ pos, float * __restrict__ ws_acc, float * __restrict__ ws_ml,
                        int T, int cap, int is_swa, int window, int extent, int n_head, int kps, float scale,
                        int k_lo, int k_hi) {
    __shared__ ikf_attn_prefill_lds s;
    ikf_attn_prefill_body<SC>(ikf_attn_prefill_args{q, r, rel_bias, kc, vc, lut_k, lut_v, ml8, pos, ws_acc, ws_ml, T, cap, is_swa, window, extent, n_head, kps, scale, k_lo, k_hi}, rfp_vb_hw(), s);
}


template <int NT, int SC>
__global__ void __launch_bounds__(256 * NT)
ikf_attn_dec_wmma_kernel(const float * __restrict__ q, const float * __restrict__ r, const float * __restrict__ rel_bias,
                         const uint8_t * __restrict__ kc, const uint8_t * __restrict__ vc,
                         const uint8_t * __restrict__ lut_k, const uint8_t * __restrict__ lut_v,
                         const int32_t * __restrict__ pos, float * __restrict__ ws_acc, float * __restrict__ ws_ml,
                         int T, int cap, int is_swa, int window, int extent, int n_head, int kps, float scale,
                         const int32_t * __restrict__ ms,
                        int k_lo, int k_hi) {
    __shared__ ikf_attn_dec_wmma_lds<SC> s;
    ikf_attn_dec_wmma_body<NT, SC>(ikf_attn_dec_wmma_args{q, r, rel_bias, kc, vc, lut_k, lut_v, pos, ws_acc, ws_ml, T, cap, is_swa, window, extent, n_head, kps, scale, ms, k_lo, k_hi}, rfp_vb_hw(), s);
}

// FUSE key range of a segment (tokens g0 .. g0+gn-1): keys per split from the device positions, ns = splits (gridDim.x).
// Sets ar.kps. Shared by ikf_attn_seg_wmma_kernel<SC, true> and ikf_attn_seg_wmma_lc_kernel.
__device__ __forceinline__ void ikf_attn_seg_fuse_kps(ikf_attn_dec_wmma_args & ar, const int32_t * __restrict__ pos, int g0,
                                                     int gn, int is_swa, int window, int ns) {
    int lo_min = 0x7fffffff, pmax = -1;
    for (int tt = 0; tt < gn; ++tt) {
        const int p = pos[g0 + tt];
        lo_min = min(lo_min, is_swa ? max(0, p - window + 1) : 0);
        pmax   = max(pmax, p);
    }
    const int span = pmax + 1 - lo_min;
    const int nsp = min(ns, 16);                             // target splits per segment
    int kf = (span + nsp - 1) / nsp;
    kf = max(kf, IKF_DEC_KT);
    ar.kps = (kf + IKF_DEC_KT - 1) / IKF_DEC_KT * IKF_DEC_KT;   // ns * kps >= span (ns >= nsp)
}

// IKF_ATT_SLOTW=1, multi-sequence verify: grid (key split, batch token). Only the first token of a segment (ms: batch
// index of the segment start == t) with GQA * len <= 16 runs; it covers the whole segment in one WMMA tile against the
// segment's own sequence KV. The other blocks exit (see ikf_attn_dec_ml8_kernel SKIPFIT for the rest).
// FUSE (IKF_ATT_FUSE=1): keys per split from the segment's device positions, so a short segment spreads over
// ~16 splits (blocks) instead of one. Splits past the segment range write (m=-inf, l=0, acc=0) as before.
template <int SC, bool FUSE = false>
__global__ void __launch_bounds__(256)
ikf_attn_seg_wmma_kernel(const float * __restrict__ q, const float * __restrict__ r, const float * __restrict__ rel_bias,
                         const uint8_t * __restrict__ kc, const uint8_t * __restrict__ vc,
                         const uint8_t * __restrict__ lut_k, const uint8_t * __restrict__ lut_v,
                         const int32_t * __restrict__ pos, float * __restrict__ ws_acc, float * __restrict__ ws_ml,
                         int T, int cap, int is_swa, int window, int extent, int n_head, int kps, float scale,
                         const int32_t * __restrict__ ms,
                        int k_lo, int k_hi) {
    __shared__ ikf_attn_dec_wmma_lds<SC> s;
    const int t  = blockIdx.y;
    const int g0 = ms[IKF_MS_T + t], gn = ms[2 * IKF_MS_T + t];
    if (g0 != t || gn * IKF_GQA > 16) return;   // block-uniform: no barrier before this point
    const size_t off = (size_t) ms[t] * cap * ikf_ml8_layout<SC>::ROW;
    ikf_attn_dec_wmma_args ar{q, r, rel_bias, kc, vc, lut_k, lut_v, pos, ws_acc, ws_ml, T, cap, is_swa, window, extent, n_head, kps, scale, ms, k_lo, k_hi};
    if (FUSE) ikf_attn_seg_fuse_kps(ar, pos, g0, gn, is_swa, window, (int) gridDim.x);
    ikf_attn_wmma_seg_body<1, SC>(ar, kc + off, vc + off, g0, gn, rfp_vb_hw(), s);
}

static bool ikf_slotw();
static bool ikf_fuse();
static bool ikf_t1_wmma();
// IKF_TP=2 (P8 G3): decode kernels of a kv-head SHARD (NKV < 8 kv heads per card, HPB 2: ml8_4 rows of NKV / 2 blocks).
// Same bodies as the 8-head kernels above, instantiated for NKV, block = 32 * NKV threads (one wave per kv head), and the
// sequence offset from the shard's row size. ikf_attn_launch picks them by n_head_kv.
template <int TT, int SC, bool SKIPFIT, int NKV, int SKIPNT = 1>
__global__ void __launch_bounds__(32 * NKV)
ikf_attn_dec_ml8_nkv_kernel(const float * __restrict__ q, const float * __restrict__ r, const float * __restrict__ rel_bias,
                            const uint8_t * __restrict__ kc, const uint8_t * __restrict__ vc,
                            const uint8_t * __restrict__ lut_k, const uint8_t * __restrict__ lut_v,
                            const int32_t * __restrict__ pos, float * __restrict__ ws_acc, float * __restrict__ ws_ml,
                            int T, int cap, int is_swa, int window, int extent, int n_head, int kps, float scale,
                            const int32_t * __restrict__ ms,
                        int k_lo, int k_hi) {
    __shared__ ikf_attn_dec_ml8_lds<TT, SC, NKV, 2> s;
    ikf_attn_dec_ml8_body<TT, SC, SKIPFIT, NKV, 2, SKIPNT>(ikf_attn_dec_ml8_args{q, r, rel_bias, kc, vc, lut_k, lut_v, pos, ws_acc, ws_ml, T, cap, is_swa, window, extent, n_head, kps, scale, ms, k_lo, k_hi}, rfp_vb_hw(), s);
}

// NT 16-row query tiles per kv head: 32 * NKV * NT threads (wave = (nt, kv head), g = wv % NKV, nt = wv / NKV)
template <int NT, int SC, int NKV>
__global__ void __launch_bounds__(32 * NKV * NT)
ikf_attn_dec_wmma_nkv_kernel(const float * __restrict__ q, const float * __restrict__ r, const float * __restrict__ rel_bias,
                             const uint8_t * __restrict__ kc, const uint8_t * __restrict__ vc,
                             const uint8_t * __restrict__ lut_k, const uint8_t * __restrict__ lut_v,
                             const int32_t * __restrict__ pos, float * __restrict__ ws_acc, float * __restrict__ ws_ml,
                             int T, int cap, int is_swa, int window, int extent, int n_head, int kps, float scale,
                             const int32_t * __restrict__ ms,
                        int k_lo, int k_hi) {
    __shared__ ikf_attn_dec_wmma_lds<SC, NKV, 2> s;
    ikf_attn_dec_wmma_body<NT, SC, NKV, 2>(ikf_attn_dec_wmma_args{q, r, rel_bias, kc, vc, lut_k, lut_v, pos, ws_acc, ws_ml, T, cap, is_swa, window, extent, n_head, kps, scale, ms, k_lo, k_hi}, rfp_vb_hw(), s);
}

// NT (1..3) 16-row query tiles per kv head: a segment with GQA * len <= 16 * NT runs (32 * NKV * NT threads, one wave per
// (tile, kv head), the body of ikf_attn_dec_wmma_nkv_kernel). Longer segments are left to the per-token kernel.
template <int SC, bool FUSE, int NKV, int ABL = 0, int NT = 1>
__global__ void __launch_bounds__(32 * NKV * NT)
ikf_attn_seg_wmma_nkv_kernel(const float * __restrict__ q, const float * __restrict__ r, const float * __restrict__ rel_bias,
                             const uint8_t * __restrict__ kc, const uint8_t * __restrict__ vc,
                             const uint8_t * __restrict__ lut_k, const uint8_t * __restrict__ lut_v,
                             const int32_t * __restrict__ pos, float * __restrict__ ws_acc, float * __restrict__ ws_ml,
                             int T, int cap, int is_swa, int window, int extent, int n_head, int kps, float scale,
                             const int32_t * __restrict__ ms,
                        int k_lo, int k_hi) {
    IKF_KST_GUARD(IKF_KST_ATTN_SEG_NKV);
    __shared__ ikf_attn_dec_wmma_lds<SC, NKV, 2> s;
    const int t  = blockIdx.y;
    const int g0 = ms[IKF_MS_T + t], gn = ms[2 * IKF_MS_T + t];
    if (g0 != t || gn * IKF_GQA > 16 * NT) return;   // block-uniform: no barrier before this point (fits: GQA * len <= 16 * NT)
    const size_t off = (size_t) ms[t] * cap * ikf_ml8_row<NKV, SC, 2>::ROW;
    ikf_attn_dec_wmma_args ar{q, r, rel_bias, kc, vc, lut_k, lut_v, pos, ws_acc, ws_ml, T, cap, is_swa, window, extent, n_head, kps, scale, ms, k_lo, k_hi};
    if (FUSE) ikf_attn_seg_fuse_kps(ar, pos, g0, gn, is_swa, window, (int) gridDim.x);
    ikf_attn_wmma_seg_body<NT, SC, NKV, 2, ABL>(ar, kc + off, vc + off, g0, gn, rfp_vb_hw(), s);
}

// shard launch (ml8_4 KV, decode shapes): the 8-head launch's branches with the NKV kernels (no PREPFOLD / LASTCOMB / T1_V2)
#include "ik-attn-direct.cuh"   // after ikf_attn_seg_fuse_kps (used by the direct kernel)
template <int SC, int NKV>
__global__ void __launch_bounds__(32 * NKV)
ikf_attn_dec_wmma_nkv_lc_kernel(const float * __restrict__ q, const float * __restrict__ r, const float * __restrict__ rel_bias,
                                const uint8_t * __restrict__ kc, const uint8_t * __restrict__ vc,
                                const uint8_t * __restrict__ lut_k, const uint8_t * __restrict__ lut_v,
                                const int32_t * __restrict__ pos, float * __restrict__ ws_acc, float * __restrict__ ws_ml,
                                int T, int cap, int is_swa, int window, int extent, int n_head, int kps, float scale,
                                const int32_t * __restrict__ ms,
                                int k_lo, int k_hi,
                                const float * __restrict__ sink, const float * __restrict__ gate, float * __restrict__ out, int skipz);

// IKF_ATT_LASTCOMB_DEC=1 (host env, read once; default off): the single-sequence WMMA decode split of ikf_attn_launch_nkv
// (shard, n_head_kv 4, !multi, GQA * T <= 16, not the T = 1 ml8 path) combines in its last split block, and the separate
// ikf_attn_combine_kernel launch is skipped (ikf_attn). Not while recording (rfp_rec_active) and not with KV spill args.
static bool ikf_lastcomb_dec_on() {
    static const bool v = [] { const char * e = getenv("IKF_ATT_LASTCOMB_DEC"); return e && atoi(e) != 0; }();
    return v;
}
// IKF_ATT_NKV_MT=0 (host env, read once; default on): single-sequence shard decode with 16 < GQA * T <= 48 runs the WMMA
// split with NT = ceil(GQA * T / 16) query tiles per kv head. Off: those T use the per-token ml8 kernel (A/B).
static bool ikf_nkv_mt_on() {
    static const bool v = [] { const char * e = getenv("IKF_ATT_NKV_MT"); return !(e && atoi(e) == 0); }();
    return v;
}
// multiProcessorCount of the current device, cached per device (0 = unknown: the path is not taken)
static int ikf_cu_count() {
    static int cus[16] = {};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return 0;
    if (cus[dev] == 0) {
        int v = 0;
        if (hipDeviceGetAttribute(&v, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess) v = 0;
        cus[dev] = v;
    }
    return cus[dev];
}
// T is the batch T of ikf_attn (multi = 0), a->n_head_kv == 4 (ikf_attn_launch_nkv is only called for the shard's 4 kv heads).
// ns <= multiProcessorCount: the spin in ikf_attn_dec_wmma_nkv_lc_kernel needs all ns blocks resident (else the separate combine).
static bool ikf_lc_dec_applies(const struct ikf_attn_args * a, int T, int ns) {
    return ikf_lastcomb_dec_on() && a->n_head_kv == 4 && !a->multi && IKF_GQA * T <= 16 && (T > 1 || ikf_t1_wmma()) &&
           !rfp_rec_active() && !(a->k_lo > 0 || a->k_hi > 0 || a->x_acc != nullptr) && ns >= 1 && ns <= ikf_cu_count();   // NOT more: the decode kernel LDS allows ~1 block per WGP (32 on gfx1201); ns=33 deadlocked the grid barrier (2026-11-30)
}

// multi-sequence shard segment kernels with NT query tiles (NT = a->seg_nt on the host, see llama-inkling-fast.cpp cur_segnt):
// the segment WMMA kernel of the segments with GQA * len <= 16 * NT, and the per-token fallback that skips exactly those
template <int SC, int NKV, int NT>
static void ikf_attn_seg_nt_launch(const struct ikf_attn_args * a, int T, dim3 grid, const uint8_t * kc, const uint8_t * vc,
                                   int is_swa, int kps, float * ws_acc, float * ws_ml, bool fuse, hipStream_t st) {
    if (fuse) ikf_attn_seg_wmma_nkv_kernel<SC, true, NKV, 0, NT><<<grid, 32 * NKV * NT, 0, st>>>(a->q, a->r, a->rel_bias, kc, vc,
                  a->k_lut, a->v_lut, a->pos, ws_acc, ws_ml, T, a->cap, is_swa, a->window, a->extent, a->n_head, kps, a->scale, a->ms, a->k_lo, a->k_hi);
    else      ikf_attn_seg_wmma_nkv_kernel<SC, false, NKV, 0, NT><<<grid, 32 * NKV * NT, 0, st>>>(a->q, a->r, a->rel_bias, kc, vc,
                  a->k_lut, a->v_lut, a->pos, ws_acc, ws_ml, T, a->cap, is_swa, a->window, a->extent, a->n_head, kps, a->scale, a->ms, a->k_lo, a->k_hi);
}
template <int SC, int NKV, int NT>
static void ikf_attn_seg_nt_fallback(const struct ikf_attn_args * a, int T, dim3 grid, const uint8_t * kc, const uint8_t * vc,
                                     int is_swa, int kps, float * ws_acc, float * ws_ml, hipStream_t st) {
    ikf_attn_dec_ml8_nkv_kernel<1, SC, true, NKV, NT><<<grid, 32 * NKV, 0, st>>>(a->q, a->r, a->rel_bias, kc, vc, a->k_lut,
        a->v_lut, a->pos, ws_acc, ws_ml, T, a->cap, is_swa, a->window, a->extent, a->n_head, kps, a->scale, a->ms, a->k_lo, a->k_hi);
}
template <int SC, int NKV>
static void ikf_attn_seg_nt_dispatch(const struct ikf_attn_args * a, int T, int snt, dim3 grid, const uint8_t * kc, const uint8_t * vc,
                                     int is_swa, int kps, float * ws_acc, float * ws_ml, bool fuse, bool fallback, hipStream_t st) {
    if (!fallback) {
        if (snt == 3)      ikf_attn_seg_nt_launch<SC, NKV, 3>(a, T, grid, kc, vc, is_swa, kps, ws_acc, ws_ml, fuse, st);
        else if (snt == 2) ikf_attn_seg_nt_launch<SC, NKV, 2>(a, T, grid, kc, vc, is_swa, kps, ws_acc, ws_ml, fuse, st);
        else               ikf_attn_seg_nt_launch<SC, NKV, 1>(a, T, grid, kc, vc, is_swa, kps, ws_acc, ws_ml, fuse, st);
    } else {
        if (snt == 3)      ikf_attn_seg_nt_fallback<SC, NKV, 3>(a, T, grid, kc, vc, is_swa, kps, ws_acc, ws_ml, st);
        else if (snt == 2) ikf_attn_seg_nt_fallback<SC, NKV, 2>(a, T, grid, kc, vc, is_swa, kps, ws_acc, ws_ml, st);
        else               ikf_attn_seg_nt_fallback<SC, NKV, 1>(a, T, grid, kc, vc, is_swa, kps, ws_acc, ws_ml, st);
    }
}

template <int SC, int NKV>
static void ikf_attn_launch_nkv(const struct ikf_attn_args * a, int T, int ns, int kps, float * ws_acc, float * ws_ml,
                                hipStream_t st, bool nf) {
    const uint8_t * kc = (const uint8_t *) a->k_cache, * vc = (const uint8_t *) a->v_cache;
    const int is_swa = a->is_swa ? 1 : 0;
    const dim3 grid(ns, T);
    if (a->multi && a->ms && ikf_slotw()) {
        const bool fuse = !nf && ikf_fuse();
        static const int abl = [] { const char * e = getenv("IKF_ATT_ABL"); return e ? atoi(e) : 0; }();
        // IKF_ATT_DIRECT=1 (needs IKF_ATT_ABL=0): LDS-free segment kernel (ik-attn-direct.cuh) in place of the WMMA segment kernel. Default off.
        static const int direct = [] { const char * e = getenv("IKF_ATT_DIRECT"); return e ? atoi(e) : 0; }();
        // IKF_ATT_DIRECT_PADLDS=<bytes>: reserve unused dynamic LDS per block to cap occupancy (measurement only)
        static const int dir_pad = [] { const char * e = getenv("IKF_ATT_DIRECT_PADLDS"); return e ? atoi(e) : 0; }();
        // IKF_ATT_DIRECT_ABL=<bit>: timing ablations of the direct kernel, wrong output by design, full layers only
        static const int dir_abl = [] { const char * e = getenv("IKF_ATT_DIRECT_ABL"); return e ? atoi(e) : 0; }();
        // segment tiles NT = a->seg_nt (host: ceil(3 * longest segment / 16), 1..3; the host also sets 1 under IKF_RUNNER,
        // IKF_ATT_NKV_MT=0, IKF_ATT_ABL / IKF_ATT_DIRECT, and seg_all is computed for the same NT). The ablation / direct
        // kernels keep NT = 1 here as well.
        const int snt = (abl == 0 && direct == 0 && ikf_nkv_mt_on()) ? min(max(a->seg_nt, 1), 3) : 1;
#define IKF_ABL_LAUNCH(A) ikf_attn_seg_wmma_nkv_kernel<SC, true, NKV, A><<<grid, 32 * NKV, 0, st>>>(a->q, a->r, a->rel_bias, kc, vc, \
                      a->k_lut, a->v_lut, a->pos, ws_acc, ws_ml, T, a->cap, is_swa, a->window, a->extent, a->n_head, kps, a->scale, a->ms, a->k_lo, a->k_hi)
        if (fuse && abl != 0 && !is_swa) {   // IKF_ATT_ABL (timing ablations, full layers only): wrong output by design
            switch (abl) {
                case 1: IKF_ABL_LAUNCH(1); break;   case 2: IKF_ABL_LAUNCH(2); break;   case 3: IKF_ABL_LAUNCH(3); break;
                case 4: IKF_ABL_LAUNCH(4); break;   case 8: IKF_ABL_LAUNCH(8); break;   case 7: IKF_ABL_LAUNCH(7); break;
                case 13: IKF_ABL_LAUNCH(13); break; case 16: IKF_ABL_LAUNCH(16); break;
                case 32: IKF_ABL_LAUNCH(32); break;
                default: IKF_ABL_LAUNCH(0); break;
            }
        } else {
#undef IKF_ABL_LAUNCH
            bool launched = false;
            if constexpr (SC == 2) {   // direct kernel static_asserts SC == 2: never instantiate it otherwise
                if (direct != 0 && abl == 0) {
#define IKF_DIR_ABL_LAUNCH(A) ikf_attn_seg_direct_nkv_kernel<SC, true, NKV, A><<<grid, 32 * NKV, (size_t) dir_pad, st>>>(a->q, a->r, a->rel_bias, kc, vc, \
                                  a->k_lut, a->v_lut, a->pos, ws_acc, ws_ml, T, a->cap, is_swa, a->window, a->extent, a->n_head, kps, a->scale, a->ms, a->k_lo, a->k_hi)
                    // IKF_ATT_DIRECT_ABL (timing ablations, full layers only): the ablated kernel is an extra launch BEFORE the
                    // normal one; the normal launch below always runs and overwrites ws_acc / ws_ml in the same stream.
                    if (fuse && dir_abl != 0 && !is_swa) {
                        switch (dir_abl) {
                            case 1: IKF_DIR_ABL_LAUNCH(1); break;   case 2: IKF_DIR_ABL_LAUNCH(2); break;
                            case 4: IKF_DIR_ABL_LAUNCH(4); break;   case 8: IKF_DIR_ABL_LAUNCH(8); break;
                            case 16: IKF_DIR_ABL_LAUNCH(16); break; case 32: IKF_DIR_ABL_LAUNCH(32); break;
                            default: break;
                        }
                    }
                    if (fuse) ikf_attn_seg_direct_nkv_kernel<SC, true, NKV><<<grid, 32 * NKV, (size_t) dir_pad, st>>>(a->q, a->r, a->rel_bias, kc, vc,
                                  a->k_lut, a->v_lut, a->pos, ws_acc, ws_ml, T, a->cap, is_swa, a->window, a->extent, a->n_head, kps, a->scale, a->ms, a->k_lo, a->k_hi);
                    else      ikf_attn_seg_direct_nkv_kernel<SC, false, NKV><<<grid, 32 * NKV, (size_t) dir_pad, st>>>(a->q, a->r, a->rel_bias, kc, vc,
                                  a->k_lut, a->v_lut, a->pos, ws_acc, ws_ml, T, a->cap, is_swa, a->window, a->extent, a->n_head, kps, a->scale, a->ms, a->k_lo, a->k_hi);
#undef IKF_DIR_ABL_LAUNCH
                    launched = true;
                }
            }
            if (!launched) ikf_attn_seg_nt_dispatch<SC, NKV>(a, T, snt, grid, kc, vc, is_swa, kps, ws_acc, ws_ml, fuse, false, st);
        }
        if (!(fuse && a->seg_all)) {   // the per-token fallback skips the segments the segment kernel took (GQA * len <= 16 * snt)
            ikf_attn_seg_nt_dispatch<SC, NKV>(a, T, snt, grid, kc, vc, is_swa, kps, ws_acc, ws_ml, fuse, true, st);
        }
        return;
    }
    // single sequence: NT = ceil(GQA * T / 16) query tiles per kv head (NT 1 for GQA * T <= 16; NT <= 3 for T <= 16)
    const int NT = (IKF_GQA * T + 15) / 16;
    if (a->multi || (T == 1 && !ikf_t1_wmma()) || NT > (ikf_nkv_mt_on() ? 3 : 1)) {
        // one block row per token (per-token sequence through ms)
        ikf_attn_dec_ml8_nkv_kernel<1, SC, false, NKV><<<grid, 32 * NKV, 0, st>>>(a->q, a->r, a->rel_bias, kc, vc, a->k_lut,
            a->v_lut, a->pos, ws_acc, ws_ml, T, a->cap, is_swa, a->window, a->extent, a->n_head, kps, a->scale, a->ms, a->k_lo, a->k_hi);
        return;
    }
    // WMMA: NT tiles per kv head, one 32-lane wave per (tile, kv head), 32 * NKV * NT threads
    if (NT == 1 && !nf && ikf_lc_dec_applies(a, T, ns)) {   // IKF_ATT_LASTCOMB_DEC: the split blocks combine (ikf_attn skips the separate combine)
        ikf_attn_dec_wmma_nkv_lc_kernel<SC, NKV><<<ns, 32 * NKV, 0, st>>>(a->q, a->r, a->rel_bias, kc, vc, a->k_lut, a->v_lut,
            a->pos, ws_acc, ws_ml, T, a->cap, is_swa, a->window, a->extent, a->n_head, kps, a->scale, a->ms, a->k_lo, a->k_hi,
            a->sink, a->gate, a->out, ikf_fuse() ? 1 : 0);
        return;
    }
    if (NT == 1)
        ikf_attn_dec_wmma_nkv_kernel<1, SC, NKV><<<ns, 32 * NKV, 0, st>>>(a->q, a->r, a->rel_bias, kc, vc, a->k_lut, a->v_lut,
            a->pos, ws_acc, ws_ml, T, a->cap, is_swa, a->window, a->extent, a->n_head, kps, a->scale, a->ms, a->k_lo, a->k_hi);
    else if (NT == 2)
        ikf_attn_dec_wmma_nkv_kernel<2, SC, NKV><<<ns, 32 * NKV * 2, 0, st>>>(a->q, a->r, a->rel_bias, kc, vc, a->k_lut, a->v_lut,
            a->pos, ws_acc, ws_ml, T, a->cap, is_swa, a->window, a->extent, a->n_head, kps, a->scale, a->ms, a->k_lo, a->k_hi);
    else
        ikf_attn_dec_wmma_nkv_kernel<3, SC, NKV><<<ns, 32 * NKV * 3, 0, st>>>(a->q, a->r, a->rel_bias, kc, vc, a->k_lut, a->v_lut,
            a->pos, ws_acc, ws_ml, T, a->cap, is_swa, a->window, a->extent, a->n_head, kps, a->scale, a->ms, a->k_lo, a->k_hi);
}

// LASTCOMB (IKF_ATT_LASTCOMB=1, needs IKF_ATT_FUSE): arrivals per segment leader (token index t, IKF_MS_T entries).
// Every split block of a segment increments its leader's counter after writing its partials; the last one combines and
// resets the counter, so the counters are zero again after each launch (graph replay safe).
__device__ unsigned int ikf_attn_lc_ctr[IKF_MS_T];

// Combine of the tokens g0 .. g0+gn-1 (all heads) from the ns split partials of the segment, run by one 256-thread block.
// One wave per (token, head) unit, the 8 waves take the units round-robin, no barriers. The arithmetic is that of
// ikf_attn_combine_body (512 threads), term for term: M = max(c, m_s) (exact); den = expf(c - M) plus one wave butterfly
// per group of 32 splits, the groups added in order (the 512-thread version's warps: warps past ns add exact zeros);
// num per dim = 16 partial sums (splits s = g, g + 16, ...) added in group order g = 0..15, then out = nn / den * sigmoid(gate).
// skipz as in the combine (splits with zero weight add nothing). Needs ns <= IKF_DEC1_MAX_NS.
// One (t, h) unit of the wave combine, run by the wave whose lane index is `lane` (all 32 lanes call it, converged).
__device__ __forceinline__ void ikf_attn_wave_combine_unit(const float * __restrict__ ws_acc, const float * __restrict__ ws_ml,
                                                           const float * __restrict__ sink, const float * __restrict__ gate,
                                                           float * __restrict__ out, int T, int n_head, int ns, int skipz,
                                                           int t, int h, int lane) {
    const int nk = (ns + 31) >> 5;                       // groups of 32 splits
    {
        const float c = sink[(size_t) t * n_head + h];
        // pass 1: M = max(c, m_s)
        float mx = c;
        for (int k = 0; k < nk; ++k) {
            const int s = 32 * k + lane;
            if (s < ns) mx = fmaxf(mx, ws_ml[((size_t) s * T + t) * n_head * 2 + h * 2]);
        }
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
        const float M = mx;
        // pass 2: den = (expf(c - M) + dl_0) + dl_1 + ..., dl_k = butterfly of l_s * w_s over group k
        float den = expf(c - M);
        for (int k = 0; k < nk; ++k) {
            const int s = 32 * k + lane;
            float dl = 0.0f;
            if (s < ns) {
                const size_t idx = ((size_t) s * T + t) * n_head + h;
                const float m = ws_ml[idx * 2], l = ws_ml[idx * 2 + 1];
                const float wt = (m == -INFINITY) ? 0.0f : expf(m - M);
                dl = l * wt;
            }
            for (int off = 16; off > 0; off >>= 1) dl += __shfl_xor(dl, off, 32);
            den += dl;
        }
        // pass 3: num per dim (lane d4 owns dims 4*d4 .. 4*d4+3), group partials added in order g = 0..15
        const int d4 = lane;
        float4 nn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int g = 0; g < 16; ++g) {
            float4 num = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int s = g; s < ns; s += 16) {
                const size_t idx = ((size_t) s * T + t) * n_head + h;
                const float m = ws_ml[idx * 2];
                const float w = (m == -INFINITY) ? 0.0f : expf(m - M);
                if (skipz && w == 0.0f) continue;   // empty split: acc is 0, the term is 0
                const float4 a = *(const float4 *)(ws_acc + idx * IKF_HD + d4 * 4);
                num.x += w * a.x; num.y += w * a.y; num.z += w * a.z; num.w += w * a.w;
            }
            nn.x += num.x; nn.y += num.y; nn.z += num.z; nn.w += num.w;
        }
        const size_t ob = ((size_t) t * n_head + h) * IKF_HD + d4 * 4;
        const float sg0 = 1.0f / (1.0f + expf(-gate[ob + 0]));
        const float sg1 = 1.0f / (1.0f + expf(-gate[ob + 1]));
        const float sg2 = 1.0f / (1.0f + expf(-gate[ob + 2]));
        const float sg3 = 1.0f / (1.0f + expf(-gate[ob + 3]));
        out[ob + 0] = nn.x / den * sg0;
        out[ob + 1] = nn.y / den * sg1;
        out[ob + 2] = nn.z / den * sg2;
        out[ob + 3] = nn.w / den * sg3;
    }
}

// Units (t, h) = (g0 + u / n_head, u % n_head) for u = wv, wv + 8, ... (one wave each, 256-thread block).
__device__ __forceinline__ void ikf_attn_seg_wave_combine(const float * __restrict__ ws_acc, const float * __restrict__ ws_ml,
                                                          const float * __restrict__ sink, const float * __restrict__ gate,
                                                          float * __restrict__ out, int T, int n_head, int ns, int skipz,
                                                          int g0, int gn) {
    const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5;
    const int nu = gn * n_head;
    for (int u = wv; u < nu; u += 8) {
        ikf_attn_wave_combine_unit(ws_acc, ws_ml, sink, gate, out, T, n_head, ns, skipz, g0 + u / n_head, u % n_head, lane);
    }
}

// IKF_ATT_LASTCOMB=1 segment kernel: ikf_attn_seg_wmma_kernel<SC, true> plus the combine of its segment by the last split
// block to arrive (see ikf_attn_lc_ctr). Covers the tokens of the segment only: the host runs it only when every token is
// in a segment (seg_all) and then skips the separate combine launch.
template <int SC>
__global__ void __launch_bounds__(256)
ikf_attn_seg_wmma_lc_kernel(const float * __restrict__ q, const float * __restrict__ r, const float * __restrict__ rel_bias,
                            const uint8_t * __restrict__ kc, const uint8_t * __restrict__ vc,
                            const uint8_t * __restrict__ lut_k, const uint8_t * __restrict__ lut_v,
                            const int32_t * __restrict__ pos, float * __restrict__ ws_acc, float * __restrict__ ws_ml,
                            int T, int cap, int is_swa, int window, int extent, int n_head, int kps, float scale,
                            const int32_t * __restrict__ ms, const float * __restrict__ sink, const float * __restrict__ gate,
                            float * __restrict__ out, int skipz) {
    __shared__ ikf_attn_dec_wmma_lds<SC> s;
    __shared__ unsigned int s_last;
    const int t  = blockIdx.y;
    const int g0 = ms[IKF_MS_T + t], gn = ms[2 * IKF_MS_T + t];
    if (g0 != t || gn * IKF_GQA > 16) return;   // block-uniform: no barrier before this point
    const size_t off = (size_t) ms[t] * cap * ikf_ml8_layout<SC>::ROW;
    ikf_attn_dec_wmma_args ar{q, r, rel_bias, kc, vc, lut_k, lut_v, pos, ws_acc, ws_ml, T, cap, is_swa, window, extent, n_head, kps, scale, ms};
    const int ns = (int) gridDim.x;
    ikf_attn_seg_fuse_kps(ar, pos, g0, gn, is_swa, window, ns);
    ikf_attn_wmma_seg_body<1, SC>(ar, kc + off, vc + off, g0, gn, rfp_vb_hw(), s);
    // this block's partials are written: count the arrival (block-uniform path, all threads reach the barrier)
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned int prev = atomicAdd(&ikf_attn_lc_ctr[g0], 1u);
        s_last = (prev + 1u == (unsigned int) ns) ? 1u : 0u;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();                            // the other splits' partials are visible to this block
    ikf_attn_seg_wave_combine(ws_acc, ws_ml, sink, gate, out, T, n_head, ns, skipz, g0, gn);
    if (threadIdx.x == 0) ikf_attn_lc_ctr[g0] = 0u;
}

// IKF_ATT_LASTCOMB_DEC=1: the combine of the single-sequence WMMA decode split (ikf_attn_dec_wmma_nkv_kernel, shard, NKV kv
// heads, T <= 5) is spread over ALL ns split blocks of the launch (one launch, no separate combine).
//
// Mapping: block s (blockIdx.x) runs ikf_attn_wmma_seg_body over all T tokens and all 3 * NKV query heads and writes the partials
// ws_acc / ws_ml at ((s * T + t) * n_head + h) for every (t, h). So every unit (t, h) needs the partials of all ns blocks.
// Units u = t * n_head + h (nu = T * n_head). Block b combines the units u = b + ns * i; its wave wv takes i = wv, wv + NKV, ...
// Each unit is done by exactly one wave, with ikf_attn_wave_combine_unit (the same math as the LASTCOMB segment path).
//
// Protocol (per launch; the spin needs all ns blocks resident: the host only uses this path when ns <= multiProcessorCount):
//   1. every block: partials written; __threadfence(); __syncthreads(); thread 0: arrival counter ikf_attn_dec_lc_arr += 1
//      (acq_rel, agent scope).
//   2. thread 0 spins (acquire load, agent scope, s_sleep) until arr == ns, bounded by kLcSpinTicks (2 s, wall_clock64 at 100 MHz);
//      a timeout is counted in ikf_attn_dec_lc_timeouts and the block runs on (the same convention as ikf_post_mix_k: a timeout
//      means the output is not trustworthy; it is counted so the host can see it). __syncthreads(); __threadfence().
//   3. the block combines its units (above).
//   4. __threadfence(); __syncthreads(); thread 0: departure counter ikf_attn_dec_lc_fin += 1 (acq_rel). The block that brings fin
//      to ns resets arr = 0 and fin = 0 (relaxed stores).
//
// Race-free reset: a block reads arr only inside its step-2 spin, and it increments fin only after that spin (program order in
// thread 0, the acq_rel RMW is a release for the spin's reads). The last finisher sees fin == ns, which means every block has
// passed its last read of arr; the reset stores are ordered after its acq_rel RMW. Next launch: the kernel boundary orders the
// resets before any new arrival. A block that timed out still increments fin, so the count always reaches ns (no hang).
__device__ unsigned int ikf_attn_dec_lc_arr;
__device__ unsigned int ikf_attn_dec_lc_fin;
__device__ unsigned int ikf_attn_dec_lc_timeouts;
constexpr unsigned long long kLcSpinTicks = 200000000ull;   // IKF_SPIN_TICKS (ik-small.cu): 2 s at the 100 MHz wall clock

template <int SC, int NKV>
__global__ void __launch_bounds__(32 * NKV)
ikf_attn_dec_wmma_nkv_lc_kernel(const float * __restrict__ q, const float * __restrict__ r, const float * __restrict__ rel_bias,
                                const uint8_t * __restrict__ kc, const uint8_t * __restrict__ vc,
                                const uint8_t * __restrict__ lut_k, const uint8_t * __restrict__ lut_v,
                                const int32_t * __restrict__ pos, float * __restrict__ ws_acc, float * __restrict__ ws_ml,
                                int T, int cap, int is_swa, int window, int extent, int n_head, int kps, float scale,
                                const int32_t * __restrict__ ms,
                                int k_lo, int k_hi,
                                const float * __restrict__ sink, const float * __restrict__ gate, float * __restrict__ out, int skipz) {
    __shared__ ikf_attn_dec_wmma_lds<SC, NKV, 2> s;
    const int ns = (int) gridDim.x, b = (int) blockIdx.x;
    ikf_attn_dec_wmma_args ar{q, r, rel_bias, kc, vc, lut_k, lut_v, pos, ws_acc, ws_ml, T, cap, is_swa, window, extent, n_head, kps, scale, ms, k_lo, k_hi};
    ikf_attn_dec_wmma_body<1, SC, NKV, 2>(ar, rfp_vb_hw(), s);   // no early exit in the body: every block writes its partials
    // step 1: arrival
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        __hip_atomic_fetch_add(&ikf_attn_dec_lc_arr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        // step 2: wait for all ns blocks (bounded)
        const unsigned long long t0 = (unsigned long long) wall_clock64();
        while (__hip_atomic_load(&ikf_attn_dec_lc_arr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < (unsigned int) ns) {
            if ((unsigned long long) wall_clock64() - t0 > kLcSpinTicks) {
                __hip_atomic_fetch_add(&ikf_attn_dec_lc_timeouts, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __threadfence();
    // step 3: units u = b + ns * i, wave wv takes i = wv, wv + NKV, ... (wave-uniform loop; one unit per wave at a time)
    const int nu = T * n_head;
    const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5;
    for (int i = wv; ; i += NKV) {
        const int u = b + ns * i;
        if (u >= nu) break;
        ikf_attn_wave_combine_unit(ws_acc, ws_ml, sink, gate, out, T, n_head, ns, skipz, u / n_head, u % n_head, lane);
    }
    // step 4: departure; the last one resets both counters
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned int prev = __hip_atomic_fetch_add(&ikf_attn_dec_lc_fin, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev + 1u == (unsigned int) ns) {
            __hip_atomic_store(&ikf_attn_dec_lc_arr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&ikf_attn_dec_lc_fin, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// IKF_ATT_PREPFOLD=1: the attention prep (ikf_attn_prep_fq_body math, kv_sc 2, hd 128, kv_rot 0) folded into the
// segment kernel of a multi-sequence verify batch. Every leader block (t == g0) of a segment computes q and r of the
// segment's gn tokens (identical bits in every split: each block reads only the rows it wrote). The last split
// (designated) also quantizes the new K / V rows, writes the CSFOLD steps and the segment's conv history. The
// designated split owns the new keys fold_pn .. ptmax alone (ikf_attn_wmma_seg_body, fold_pn), so no block reads a
// new row before its writer. Reductions are wave-wide: float reordering against the block reductions of the prep.
// ---------------------------------------------------------------------------------------------------------------
struct ikf_attn_seg_pf_args {
    ikf_attn_prep_args    p;
    ikf_attn_dec_wmma_args ar;
};

__device__ __forceinline__ float ikp_wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}

// q and r of the segment's items (token j, query head h) = it: one wave per item, lane owns channels 4 lane .. 4 lane + 3
__device__ __forceinline__ void ikp_qr_items(const ikf_attn_prep_args & a, int g0, int gn, int wv, int lane) {
    const int NH = a.n_head, NR = a.n_rel, hd = a.hd;
    for (int it = wv; it < gn * NH; it += 8) {
        const int j = it / NH, h = it - j * NH, t = g0 + j, p = a.pos[t];
        const bool full = !a.is_swa;
        const float tau = full ? 1.0f + a.log_scale_alpha *
                                      logf(fmaxf(1.0f, (float) (p + 1) * (1.0f / (float) a.log_scale_floor))) : 1.0f;
        const float * qw = a.q_clip_w + h * hd;
        const float * qin = a.q + (size_t) t * NH * hd + h * hd;
        float x[4];
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = 4 * lane + i;
            x[i] = qin[d] * qw[d];
            ss += x[i] * x[i];
        }
        const float fq = fminf(1.0f, fmaxf(0.0f, a.qk_clip / (sqrtf(ikp_wsum(ss)) + 1e-6f))) * tau;
#pragma unroll
        for (int i = 0; i < 4; ++i) a.q_out[(size_t) t * NH * hd + h * hd + 4 * lane + i] = x[i] * fq;

        const float * rw = a.rel_clip_w + h * NR;
        const float * rin = a.r + (size_t) t * NH * NR + h * NR;
        const float y = lane < NR ? rin[lane] * rw[lane] : 0.0f;
        const float fr = fminf(1.0f, fmaxf(0.0f, a.rel_clip / (sqrtf(ikp_wsum(y * y)) + 1e-6f))) * tau;
        if (lane < NR) a.r_out[(size_t) t * NH * NR + h * NR + lane] = y * fr;
    }
}

// ml8_4 quantize of one head (128 values in the lanes of one wave, ikf_fq_group128 layout and arithmetic; the max is
// exact, so the wave reduction gives the same scale)
__device__ __forceinline__ void ikp_fq_group(const float (&x)[4], const float * lut, uint8_t * blk, int gr, int lane) {
    using L = ikf_ml8_layout<2>;
    float m = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
    const __half sh = __float2half(m);
    const float scale_eff = __half2float(sh);
    const float inv = scale_eff > 0.0f ? 1.0f / scale_eff : 0.0f;
    int idx[4];
    int bits = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float mag = fabsf(x[i]) * inv;
        int best = 0;
        float berr = fabsf(mag - lut[0]);
        for (int k = 1; k < 16; ++k) {
            const float e = fabsf(mag - lut[k]);
            if (e < berr) { best = k; berr = e; }
        }
        idx[i] = best;
        bits |= (x[i] < 0.0f ? 1 : 0) << i;
    }
    if (lane == 0) {
        uint16_t hb;
        __builtin_memcpy(&hb, &sh, sizeof(uint16_t));
        blk[2 * gr]     = (uint8_t) (hb & 0xFF);
        blk[2 * gr + 1] = (uint8_t) (hb >> 8);
    }
    blk[L::IDX + 64 * gr + 2 * lane]     = (uint8_t) (idx[0] | (idx[1] << 4));
    blk[L::IDX + 64 * gr + 2 * lane + 1] = (uint8_t) (idx[2] | (idx[3] << 4));
    const int other = __shfl_down(bits, 1, 32);   // sign byte b = values 8b .. 8b + 7: lanes 2b (low), 2b + 1 (high)
    if ((lane & 1) == 0) blk[L::SGN + 16 * gr + (lane >> 1)] = (uint8_t) (bits | (other << 4));
}

// K and V rows of the segment's items (token j, kv head h) = it, the new rows of the designated split. Math of
// ikf_attn_prep_impl<true> (kv_rot 0): conv over the new inputs and the OLD history, clip (K), RMS (V), quantize.
// Also the CSFOLD steps of the token (old history, as ikf_cs_one). The history is written by the caller after a barrier.
__device__ __forceinline__ void ikp_kv_items(const ikf_attn_prep_args & a, int g0, int gn, int seq, float (*plut)[16],
                                             int wv, int lane) {
    const int H = a.n_head_kv, hd = a.hd, C = H * hd, L = a.L, Lm1 = L - 1;
    const bool full = !a.is_swa;
    const float cscale = rsqrtf((float) ((full ? 2 : 1) * L + 1));
    const float * cst = a.conv_state + (size_t) seq * a.conv_seq;
    for (int it = wv; it < gn * H; it += 8) {
        const int j = it / H, h = it - j * H, t = g0 + j, p = a.pos[t];
        const float * dyk = full ? a.kdyn + (size_t) t * H * L + h * L : nullptr;
        const float * dyv = full ? a.vdyn + (size_t) t * H * L + h * L : nullptr;
        float sk[4], sv[4];
        float ssk = 0.0f, ssv = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int cc = h * hd + 4 * lane + i;
            const float * wk = a.k_conv_w + (size_t) cc * L;
            const float * wvv = a.v_conv_w + (size_t) cc * L;
            const float * hk = cst + (size_t) cc * Lm1;
            const float * hv = cst + (size_t) (C + cc) * Lm1;
            float ak = a.k[(size_t) t * C + cc], av = a.v[(size_t) t * C + cc];
            float dk = 0.0f, dv = 0.0f;
            for (int l = 0; l < L; ++l) {
                const int ti = t - l;
                const float vk = ti >= g0 ? a.k[(size_t) ti * C + cc] : hk[ti - g0 + Lm1];
                const float vv = ti >= g0 ? a.v[(size_t) ti * C + cc] : hv[ti - g0 + Lm1];
                ak += wk[L - 1 - l] * vk;
                av += wvv[L - 1 - l] * vv;
                if (dyk) dk += dyk[l] * vk;
                if (dyv) dv += dyv[l] * vv;
            }
            sk[i] = (ak + dk) * cscale;
            sv[i] = (av + dv) * cscale;
            ssk += sk[i] * sk[i];
            ssv += sv[i] * sv[i];
            if (a.cs) {
                const int jt = t - g0;
                float * ok = a.cs + (size_t) seq * a.cs_seq + (size_t) jt * a.cs_step + (size_t) cc * Lm1;
                float * ov = a.cs + (size_t) seq * a.cs_seq + (size_t) jt * a.cs_step + (size_t) (C + cc) * Lm1;
                for (int k = 0; k < Lm1; ++k) {
                    const int m = jt + 1 + k;
                    ok[k] = m < Lm1 ? hk[m] : a.k[(size_t) (g0 + m - Lm1) * C + cc];
                    ov[k] = m < Lm1 ? hv[m] : a.v[(size_t) (g0 + m - Lm1) * C + cc];
                }
            }
        }
        const float fk = fminf(1.0f, fmaxf(0.0f, a.qk_clip / (sqrtf(ikp_wsum(ssk)) + 1e-6f)));
        const float rv = rsqrtf(ikp_wsum(ssv) / (float) hd + a.eps_rms);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sk[i] *= fk;
            sv[i] *= rv;
        }
        const size_t slot = (size_t) seq * a.cap + (a.is_swa ? (size_t) (p % a.cap) : (size_t) p);
        const size_t off = (slot * ((size_t) C / 256) + (size_t) (h >> 1)) * ikf_ml8_layout<2>::BLK;
        ikp_fq_group(sk, plut[0], (uint8_t *) a.k_cache + off, h & 1, lane);
        ikp_fq_group(sv, plut[1], (uint8_t *) a.v_cache + off, h & 1, lane);
    }
}

// history of the segment (all channels, one thread per channel): the last L-1 rows of [old history ; new rows]
__device__ __forceinline__ void ikp_hist(const ikf_attn_prep_args & a, int g0, int gn, int seq, int tid) {
    const int C = a.n_head_kv * a.hd, Lm1 = a.L - 1;
    float * cst = a.conv_state + (size_t) seq * a.conv_seq;
    for (int ch = tid; ch < 2 * C; ch += 256) {
        const bool isv = ch >= C;
        const int cc = isv ? ch - C : ch;
        const float * x = isv ? a.v : a.k;
        float * hch = cst + (size_t) ch * Lm1;
        float old[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) old[k] = k < Lm1 ? hch[k] : 0.0f;
        float nw[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < Lm1) {
                const int m = gn + k;
                nw[k] = m < Lm1 ? old[m] : x[(size_t) (g0 + m - Lm1) * C + cc];
            }
        }
        for (int k = 0; k < Lm1; ++k) hch[k] = nw[k];
    }
}

// seg kernel with the prep folded in (grid (ns, T), leader blocks as ikf_attn_seg_wmma_kernel<SC, true>)
template <int SC>
__global__ void __launch_bounds__(256)
ikf_attn_seg_pf_wmma_kernel(const ikf_attn_seg_pf_args A) {
    __shared__ ikf_attn_dec_wmma_lds<SC> s;
    __shared__ float plut[2][16];
    const int t  = blockIdx.y;
    const int g0 = A.ar.ms[IKF_MS_T + t], gn = A.ar.ms[2 * IKF_MS_T + t];
    if (g0 != t || gn * IKF_GQA > 16) return;   // block-uniform: no barrier before this point
    const int tid = threadIdx.x, lane = tid & 31, wv = tid >> 5;
    const int ns = (int) gridDim.x;
    const bool des = (int) blockIdx.x == ns - 1;
    const ikf_attn_prep_args & a = A.p;
    ikf_attn_dec_wmma_args ar = A.ar;
    const int seq = A.ar.ms[t];
    ikf_attn_seg_fuse_kps(ar, ar.pos, g0, gn, ar.is_swa, ar.window, ns);
    int pn = 0x7fffffff;
    for (int tt = 0; tt < gn; ++tt) pn = min(pn, ar.pos[g0 + tt]);

    if (tid < 32) plut[tid >> 4][tid & 15] = ika_e4m3_f32((tid < 16 ? a.k_lut : a.v_lut)[tid & 15]);
    __syncthreads();
    ikp_qr_items(a, g0, gn, wv, lane);
    if (des) ikp_kv_items(a, g0, gn, seq, plut, wv, lane);
    __syncthreads();                       // q / r rows and the new K / V rows are in global memory (this block's writes)
    if (des) ikp_hist(a, g0, gn, seq, tid);

    const size_t off = (size_t) seq * ar.cap * ikf_ml8_layout<SC>::ROW;
    ikf_attn_wmma_seg_body<1, SC>(ar, ar.kc + off, ar.vc + off, g0, gn, rfp_vb_hw(), s, pn);
}

// ---------------------------------------------------------------------------------------------------------------
// host entry points
// ---------------------------------------------------------------------------------------------------------------
extern "C" size_t ikf_attn_ws_bytes(int T, int n_head, int hd, int n_kv_max) {
    if (T < 1 || T > IKF_MAX_CHUNK || n_head < 1 || hd < 1 || n_kv_max < 1) return 0;
    // T <= IKF_MS_T may run the decode kernels (multi-sequence): size the ws for the decode stride
    const int ns = ikf_attn_ns_ws(T, n_kv_max, T <= IKF_MS_T);
    return (size_t)ns * T * n_head * (hd + 2) * sizeof(float);
}

// ws bytes of the kv_hpb = 1 split entry points (xs stride IKF_DEC1_MAX_NS for every T)
extern "C" size_t ikf_attn_ws_bytes_xs(int T, int n_head, int hd, int n_kv_max) {
    if (T < 1 || T > IKF_MAX_CHUNK || n_head < 1 || hd < 1 || n_kv_max < 1) return 0;
    return (size_t)IKF_DEC1_MAX_NS * T * n_head * (hd + 2) * sizeof(float);
}

// IKF_ATT_T1_WMMA=1: decode T=1 through the W12 WMMA verify kernel (NT=1) instead of the W10 kernel
static bool ikf_t1_wmma() {
    static const bool v = [] { const char * e = getenv("IKF_ATT_T1_WMMA"); return e && atoi(e) != 0; }();
    return v;
}
// IKF_ATT_SLOTW=1: multi-sequence ml8_4 verify through the per-segment WMMA kernel (see ikf_attn_seg_wmma_kernel). Default off.
static bool ikf_slotw() {
    static const bool v = [] { const char * e = getenv("IKF_ATT_SLOTW"); return e && atoi(e) != 0; }();
    return v;
}
// IKF_ATT_FUSE=1 (needs IKF_ATT_SLOTW=1): device-side keys per split in the segment kernel, combine skips empty
// splits, and no per-token SKIPFIT launch when the host sets seg_all (every segment has GQA * len <= 16 * seg_nt).
static bool ikf_fuse() {
    static const bool v = [] { const char * e = getenv("IKF_ATT_FUSE"); return e && atoi(e) != 0; }();
    return v;
}
// KV spill args (k_lo / k_hi / x_acc) set: the call takes the non-fused launches (no LASTCOMB / PREPFOLD / LIVEPLAN)
static bool ikf_spill_args(const struct ikf_attn_args * a) {
    return a->k_lo > 0 || a->k_hi > 0 || a->x_acc != nullptr;
}

// IKF_ATT_LASTCOMB=1 (needs IKF_ATT_FUSE=1): the segment kernel combines its segments itself (last split block to arrive),
// no separate ikf_attn_combine launch. Applies to decode multi-sequence ml8_4 batches with seg_all (every token is in a
// segment, so no per-token fallback launch). Unset = unchanged.
static bool ikf_lastcomb_on() {
    static const bool v = [] { const char * e = getenv("IKF_ATT_LASTCOMB"); return e && atoi(e) != 0; }();
    return v;
}
static bool ikf_lc_applies(const struct ikf_attn_args * a, int ml8, bool dec) {
    return ikf_lastcomb_on() && ikf_fuse() && ikf_slotw() && ml8 && dec && a->multi && a->ms && a->seg_all && a->seg_nt <= 1 &&
           !rfp_rec_active() && !ikf_spill_args(a);
}

// IKF_ATT_PREPFOLD=1 switch, and the conditions of the fold (ikf_attn_launch / ikf_attn)
static bool ikf_prepfold_on() {
    static const bool v = [] { const char * e = getenv("IKF_ATT_PREPFOLD"); return e && atoi(e) != 0; }();
    return v;
}
static bool ikf_pf_applies(const struct ikf_attn_args * a, int ml8, bool dec) {
    const ikf_attn_prep_args * p = a->prep;
    return p && ikf_prepfold_on() && ikf_fuse() && ikf_slotw() && ml8 && dec && a->multi && a->ms && a->seg_all && a->seg_nt <= 1 &&
           !ikf_lastcomb_on() && !rfp_rec_active() && !ikf_spill_args(a) && p->c1 == 0 &&
           p->kv_fmt == IKF_KV_ML8_4 && p->kv_sc == 2 && p->kv_rot == 0 &&
           p->hd == IKF_HD && p->n_rel == IKF_NREL && p->n_head == a->n_head && p->n_head_kv == a->n_head_kv &&
           p->L >= 2 && p->L <= 9 && (!a->is_swa || a->cap >= a->window + 5);   // SWA ring: no alias of new rows in range
}

// IKF_ATT_T1_V2=1: decode T=1 ml8_4 (SC = 2, 8 kv heads) through the W18 kernel ikf_attn_dec1_v2. Default off.
static bool ikf_t1_v2() {
    static const bool v = [] { const char * e = getenv("IKF_ATT_T1_V2"); return e && atoi(e) != 0; }();
    return v;
}

// Kernel launches for one scale count SC (ml8_4 layout ikf_ml8_layout<SC>; SC is a template parameter so the hot loops
// have compile-time row/block offsets). The bf16 path launches with SC = 2 and does not read the ml8 layout.
// Device ranges of a decode / verify split kernel (ml8_4 KV, one launch for T tokens): q, r and pos are read, the K and
// V cache of this visit (cap rows, whole) is read, the split-KV workspace (the whole ws allocation) is written.
template <int SC>
static rfp_rw ikf_attn_dec_rw(const struct ikf_attn_args * a, int T) {
    rfp_rw rw;   // ms (multi-sequence) tables: sequence-0 image, see the multi-sequence note above ik_mix_reads in ik-small.cu
    const size_t C = (size_t) a->n_head_kv * IKF_HD;
    const size_t cache_bytes = (size_t) a->cap * (C / 256) * ikf_ml8_layout<SC>::BLK;
    rw.rn(a->q, (size_t) T * a->n_head * IKF_HD).rn(a->r, (size_t) T * a->n_head * IKF_NREL).rn(a->pos, (size_t) T);
    rw.r(a->k_cache, cache_bytes).r(a->v_cache, cache_bytes);
    rw.w(a->ws, a->ws_bytes);
    return rw;
}

// IKF_ATT_LIVEPLAN=1 (default off): full-layer decode / verify (ml8_4) passes kps = -kps and the kernel plans its split
// length from the live key count (ikf_live_kps). The grid (ns) is unchanged. Single sequence: T <= 16. Multi-sequence
// (ms table, T <= IKF_MS_T): each token block plans from its own position, a segment kernel from its segment's positions.
// FUSE segment kernels set kps from the device positions themselves, so the negative value is not read there.
static bool ikf_liveplan_on() {
    static const bool v = [] { const char * e = getenv("IKF_ATT_LIVEPLAN"); return e && atoi(e) != 0; }();
    return v;
}
static bool ikf_liveplan_applies(const struct ikf_attn_args * a, int ml8, bool dec, int T) {
    // a->ms (device MS table) is set on every decode-size batch (llama-inkling-fast.cpp:1236, 1435); the body offsets
    // kc / vc by ms[0] and the plan does not depend on it, so the table form is allowed (single sequence: multi = 0)
    const bool t_ok = a->multi ? (a->ms != nullptr && T <= IKF_MS_T) : T <= 16;
    return ikf_liveplan_on() && ml8 && dec && t_ok && !a->is_swa && !rfp_rec_active() && !ikf_t1_v2() &&
           !ikf_spill_args(a);
}

// nf = 1: non-fused launches only (ikf_attn_part1 / spill args): no FUSE, LASTCOMB or PREPFOLD
template <int SC>
static void ikf_attn_launch(const struct ikf_attn_args * a, int T, int ns, int kps, float * ws_acc, float * ws_ml,
                            int ml8, hipStream_t st, bool nf) {
    // decode kernels: T <= 16, or a multi-sequence batch (per-token blocks, any T <= IKF_MS_T); else prefill
    const bool dec = T <= 16 || a->multi;
    rfp_rec_seg_heavy(st);
    if (rfp_rec_active() && !rfp_rec_segmented()) {
        // runner program: 256-thread bodies only. ml8_4 KV: WMMA NT = 1 for a single sequence with 3T <= 16 rows,
        // else the per-token W10 body (grid (ns, T), per-token sequence through ms).
        if (T > 16 || !ml8) return;   // not recordable: ikf_attn reports failure
        const ikf_attn_dec_ml8_args w = { a->q, a->r, a->rel_bias, (const uint8_t *) a->k_cache, (const uint8_t *) a->v_cache,
                                          a->k_lut, a->v_lut, a->pos, ws_acc, ws_ml, T, a->cap, a->is_swa ? 1 : 0, a->window,
                                          a->extent, a->n_head, kps, a->scale, a->ms, a->k_lo, a->k_hi };
        const rfp_rw rw = ikf_attn_dec_rw<SC>(a, T);
        if (T > 1 && !a->multi && IKF_GQA * T <= 16) {
            ikf_attn_dec_wmma_args wa;
            static_assert(sizeof(wa) == sizeof(w), "wmma / ml8 decode args layout");
            __builtin_memcpy(&wa, &w, sizeof(w));
            rfp_rec_emit_rw(SC == 1 ? IK_OP_ATTN_WMMA1_SC1 : IK_OP_ATTN_WMMA1_SC2, ns, 1, 1, &wa, sizeof(wa),
                            sizeof(ikf_attn_dec_wmma_lds<SC>), rw);
        } else {
            rfp_rec_emit_rw(SC == 1 ? IK_OP_ATTN_ML8_SC1 : IK_OP_ATTN_ML8_SC2, ns, T, 1, &w, sizeof(w),
                            sizeof(ikf_attn_dec_ml8_lds<1, SC>), rw);
        }
        return;
    }
    if (dec && ml8 && a->n_head_kv != 8) {   // IKF_TP=2 kv-head shard
        if (a->n_head_kv == 4) ikf_attn_launch_nkv<SC, 4>(a, T, ns, kps, ws_acc, ws_ml, st, nf);
        return;   // other shard sizes: no kernel (ikf_attn reports the launch error through the combine below)
    }
    if (!dec) {
        const dim3 pgrid(a->n_head_kv, ns, (T + IKF_PF_TQ - 1) / IKF_PF_TQ);
        ikf_attn_prefill_kernel<SC><<<pgrid, IKF_PF_THREADS, 0, st>>>(a->q, a->r, a->rel_bias, a->k_cache, a->v_cache,
            a->k_lut, a->v_lut, ml8, a->pos, ws_acc, ws_ml, T, a->cap, a->is_swa ? 1 : 0, a->window, a->extent, a->n_head,
            kps, a->scale, a->k_lo, a->k_hi);
    } else if (ml8 && a->multi && a->ms && ikf_slotw()) {
        // IKF_ATT_SLOTW=1: segments with GQA * len <= 16 on the segment WMMA kernel (grid (ns, T), non-leader blocks exit);
        // the per-token kernel runs the other tokens (SKIPFIT skips the segments the WMMA kernel took).
        const dim3 grid(ns, T);
        const uint8_t * kc = (const uint8_t *)a->k_cache, * vc = (const uint8_t *)a->v_cache;
        const bool fuse = !nf && ikf_fuse();
        if (!nf && ikf_pf_applies(a, ml8, dec)) {
            // IKF_ATT_PREPFOLD: the prep of this visit runs in the seg kernel (ikf_attn does not launch it)
            ikf_attn_seg_pf_args pf;
            pf.p  = *a->prep;
            pf.ar = ikf_attn_dec_wmma_args{ a->q, a->r, a->rel_bias, kc, vc, a->k_lut, a->v_lut, a->pos, ws_acc, ws_ml, T,
                                            a->cap, a->is_swa ? 1 : 0, a->window, a->extent, a->n_head, kps, a->scale, a->ms, a->k_lo, a->k_hi };
            ikf_attn_seg_pf_wmma_kernel<SC><<<grid, 256, 0, st>>>(pf);
        } else if (!nf && ikf_lc_applies(a, ml8, dec)) {
            // IKF_ATT_LASTCOMB: the segment kernel also writes ATT (combine by the last split block); skips is the
            // combine's zero-weight skip (IKF_ATT_FUSE, as the separate combine launch)
            ikf_attn_seg_wmma_lc_kernel<SC><<<grid, 256, 0, st>>>(a->q, a->r, a->rel_bias, kc, vc, a->k_lut, a->v_lut,
                a->pos, ws_acc, ws_ml, T, a->cap, a->is_swa ? 1 : 0, a->window, a->extent, a->n_head, kps, a->scale, a->ms,
                a->sink, a->gate, a->out, 1);
        } else if (fuse) {
            ikf_attn_seg_wmma_kernel<SC, true><<<grid, 256, 0, st>>>(a->q, a->r, a->rel_bias, kc, vc, a->k_lut, a->v_lut,
                a->pos, ws_acc, ws_ml, T, a->cap, a->is_swa ? 1 : 0, a->window, a->extent, a->n_head, kps, a->scale, a->ms, a->k_lo, a->k_hi);
        } else {
            ikf_attn_seg_wmma_kernel<SC><<<grid, 256, 0, st>>>(a->q, a->r, a->rel_bias, kc, vc, a->k_lut, a->v_lut,
                a->pos, ws_acc, ws_ml, T, a->cap, a->is_swa ? 1 : 0, a->window, a->extent, a->n_head, kps, a->scale, a->ms, a->k_lo, a->k_hi);
        }
        if (!(fuse && a->seg_all)) {   // seg_all: every token is covered by a segment leader, the fallback has no work
            ikf_attn_dec_ml8_kernel<1, SC, true><<<grid, IKF_DEC_THREADS, 0, st>>>(a->q, a->r, a->rel_bias, kc, vc, a->k_lut, a->v_lut,
                a->pos, ws_acc, ws_ml, T, a->cap, a->is_swa ? 1 : 0, a->window, a->extent, a->n_head, kps, a->scale, a->ms, a->k_lo, a->k_hi);
        }
    } else if (ml8 && T == 1 && SC == 2 && a->n_head_kv == 8 && ikf_t1_v2()) {
        // W18: ml8_4 decode T=1, redesigned kernel (env IKF_ATT_T1_V2=1)
        const uint8_t * kc = (const uint8_t *)a->k_cache, * vc = (const uint8_t *)a->v_cache;
        ikf_attn_dec1_v2<<<ns, IKF_V2_THREADS, 0, st>>>(a->q, a->r, a->rel_bias, kc, vc, a->k_lut, a->v_lut,
            a->pos, ws_acc, ws_ml, a->cap, a->is_swa ? 1 : 0, a->window, a->extent, a->n_head, kps, a->scale, a->ms);
    } else if (ml8 && (a->multi || (T == 1 && !ikf_t1_wmma()))) {
        // ml8_4 decode T=1: all 8 kv heads per block (W10 kernel). Multi-sequence batches: one block row per token
        // (grid.y = T), each reading its own sequence's cache.
        const dim3 grid(ns, T);
        const uint8_t * kc = (const uint8_t *)a->k_cache, * vc = (const uint8_t *)a->v_cache;
        ikf_attn_dec_ml8_kernel<1, SC><<<grid, IKF_DEC_THREADS, 0, st>>>(a->q, a->r, a->rel_bias, kc, vc, a->k_lut, a->v_lut,
            a->pos, ws_acc, ws_ml, T, a->cap, a->is_swa ? 1 : 0, a->window, a->extent, a->n_head, kps, a->scale, a->ms, a->k_lo, a->k_hi);
    } else if (ml8) {
        // ml8_4 verify T = 2..16 (W12 WMMA kernel): one block per key split covers all tokens and kv heads
        const int NT = (IKF_GQA * T + 15) / 16;   // 16-row N tiles per kv head: 1..3
        const uint8_t * kc = (const uint8_t *)a->k_cache, * vc = (const uint8_t *)a->v_cache;
        if (NT == 1)
            ikf_attn_dec_wmma_kernel<1, SC><<<ns, 256, 0, st>>>(a->q, a->r, a->rel_bias, kc, vc, a->k_lut, a->v_lut,
                a->pos, ws_acc, ws_ml, T, a->cap, a->is_swa ? 1 : 0, a->window, a->extent, a->n_head, kps, a->scale, a->ms, a->k_lo, a->k_hi);
        else if (NT == 2)
            ikf_attn_dec_wmma_kernel<2, SC><<<ns, 512, 0, st>>>(a->q, a->r, a->rel_bias, kc, vc, a->k_lut, a->v_lut,
                a->pos, ws_acc, ws_ml, T, a->cap, a->is_swa ? 1 : 0, a->window, a->extent, a->n_head, kps, a->scale, a->ms, a->k_lo, a->k_hi);
        else
            ikf_attn_dec_wmma_kernel<3, SC><<<ns, 768, 0, st>>>(a->q, a->r, a->rel_bias, kc, vc, a->k_lut, a->v_lut,
                a->pos, ws_acc, ws_ml, T, a->cap, a->is_swa ? 1 : 0, a->window, a->extent, a->n_head, kps, a->scale, a->ms, a->k_lo, a->k_hi);
    } else {
        // bf16 decode (unchanged kernel); multi-sequence batches use one token per tile
        const int TT = (T == 1 || a->multi) ? 1 : (T <= 4 ? 4 : 16);
        const int nqt = (T + TT - 1) / TT;
        const dim3 grid(a->n_head_kv, ns, nqt);

#define IKF_LAUNCH_SPLIT(TTV) \
        ikf_attn_split_kernel<TTV, SC><<<grid, IKF_THREADS, 0, st>>>(a->q, a->r, a->rel_bias, a->k_cache, a->v_cache, \
            a->k_lut, a->v_lut, ml8, a->pos, ws_acc, ws_ml, T, a->cap, a->is_swa ? 1 : 0, a->window, a->extent, a->n_head, \
            kps, a->scale, a->ms)
        if (TT == 1)      IKF_LAUNCH_SPLIT(1);
        else if (TT == 4) IKF_LAUNCH_SPLIT(4);
        else              IKF_LAUNCH_SPLIT(16);
#undef IKF_LAUNCH_SPLIT
    }
}

extern "C" bool ikf_attn(const struct ikf_attn_args * a_in, int T, int n_kv_max, hipStream_t st) {
    if (!a_in || T < 1 || T > IKF_MAX_CHUNK || n_kv_max < 1) return false;
    // a table batch (ms) with T > 16 has no WMMA verify kernel (NT <= 3 tiles = T <= 16) and the prefill kernel ignores
    // ms: it always takes the per-token decode kernels (multi = 1), also for a single sequence
    ikf_attn_args a_loc = *a_in;
    if (a_loc.ms && T > 16) a_loc.multi = 1;
    const struct ikf_attn_args * a = &a_loc;
    if (a->hd != IKF_HD || a->n_rel != IKF_NREL || a->n_head_kv < 1 || a->n_head != IKF_GQA * a->n_head_kv) return false;
    if (a->extent < 1 || a->cap < 1 || (a->is_swa && a->window < 1)) return false;
    if (!a->q || !a->r || !a->sink || !a->gate || !a->rel_bias || !a->k_cache || !a->v_cache || !a->pos || !a->out) return false;
    if (a->kv_fmt == IKF_KV_ML8_4) {
        if (!a->k_lut || !a->v_lut) return false;
        if (a->kv_sc != 1 && a->kv_sc != 2) return false;
    } else if (a->kv_fmt != IKF_KV_BF16) {
        return false;
    }
    const int ml8 = a->kv_fmt == IKF_KV_ML8_4 ? 1 : 0;
    if (a->ms && T > IKF_MS_T) return false;     // multi-sequence tables are decode-size only
    if (a->multi && !a->ms) return false;
    // KV spill args: ml8_4 non-fused launches only (no W18 T=1 kernel, no recording)
    const bool spill = ikf_spill_args(a);
    if (spill && (!ml8 || (T == 1 && ikf_t1_v2()) || rfp_rec_active())) return false;

    const size_t need = ikf_attn_ws_bytes(T, a->n_head, a->hd, n_kv_max);
    if (!a->ws || a->ws_bytes < need) return false;

    // layout is fixed by the ws sizing split count; the launch may use fewer splits
    // decode plan for T <= 16 and multi-sequence batches (a->multi), prefill plan otherwise (single sequence, T > 16)
    const bool dec = T <= 16 || a->multi;
    const int ns_ws = ikf_attn_ns_ws(T, n_kv_max, dec);
    int n_eff = n_kv_max;
    if (a->is_swa) n_eff = min(n_kv_max, a->window + T - 1);   // SWA key range is at most window + T - 1
    int ns = 1, kps = 1;
    ikf_attn_plan(T, n_eff, dec, &ns, &kps);
    if (a->multi) {
        // multi-sequence batches: the T tokens already give T-fold parallelism, so use fewer, longer key splits
        // (IKF_ATT_MS_BLOCKS: target blocks per call, default 512; splits = max(1, target / T), keys per split x32)
        static const int ms_blocks = [] { const char * e = getenv("IKF_ATT_MS_BLOCKS"); return e ? atoi(e) : 512; }();
        if (ms_blocks > 0) {
            const int cap = max(1, ms_blocks / T);
            if (ns > cap) {
                kps = (n_eff + cap - 1) / cap;
                kps = (kps + IKF_KTILE - 1) / IKF_KTILE * IKF_KTILE;
                ns  = (n_eff + kps - 1) / kps;
            }
        }
    }
    if (ns > ns_ws || ns > IKF_DEC1_MAX_NS) return false;

    float * ws_acc = (float *)a->ws;
    float * ws_ml  = ws_acc + (size_t)ns_ws * T * a->n_head * IKF_HD;

    if (rfp_rec_active() && !rfp_rec_segmented() && (T > 16 || !ml8)) return false;   // runner programs: decode shapes with ml8_4 KV only
    // IKF_ATT_PREPFOLD: the prep runs here when the fold does not apply (same launches as the host call)
    if (a->prep && !ikf_pf_applies(a, ml8, dec) && !ikf_attn_prep(a->prep, T, st)) return false;
    // IKF_ATT_LIVEPLAN: kps passed as -kps (device decodes it: ikf_kps_resolve in ik-attn-body.cuh)
    const int kps_l = ikf_liveplan_applies(a, ml8, dec, T) ? -kps : kps;
    if (ml8 && a->kv_sc == 1) ikf_attn_launch<1>(a, T, ns, kps_l, ws_acc, ws_ml, ml8, st, spill);
    else                      ikf_attn_launch<2>(a, T, ns, kps_l, ws_acc, ws_ml, ml8, st, spill);

    rfp_rec_seg_heavy(st);
    if (rfp_rec_active() && !rfp_rec_segmented()) {
        const ikf_attn_combine_args c = { ws_acc, ws_ml, a->sink, a->gate, a->out, T, a->n_head, ns };
        rfp_rw rw;   // reads the split-KV workspace, sink [T][n_head], gate and writes out [T][n_head][hd]
        rw.r(a->ws, a->ws_bytes).rn(a->sink, (size_t) T * a->n_head).rn(a->gate, (size_t) T * a->n_head * IKF_HD);
        rw.wn(a->out, (size_t) T * a->n_head * IKF_HD);
        rfp_rec_emit_rw(IK_OP_ATTN_COMBINE, T * a->n_head, 1, 1, &c, sizeof(c), sizeof(ikf_attn_combine_lds), rw);
        return true;
    }
    // IKF_ATT_LASTCOMB: the segment kernel wrote ATT (every token is in a segment, see ikf_lc_applies)
    if (ikf_lc_applies(a, ml8, dec)) return hipGetLastError() == hipSuccess;
    // IKF_ATT_LASTCOMB_DEC: the shard decode split kernel wrote ATT (same condition as ikf_attn_launch_nkv's launch)
    if (ml8 && dec && ikf_lc_dec_applies(a, T, ns)) return hipGetLastError() == hipSuccess;
    if (!dec) {
        ikf_attn_combine_pf_kernel<<<(T * a->n_head + IKF_CMBP_WAVES - 1) / IKF_CMBP_WAVES, IKF_CMBP_WAVES * 32, 0, st>>>(
            ws_acc, ws_ml, a->sink, a->gate, a->out, T, a->n_head, ns, a->x_acc, a->x_ml);
    } else {
        ikf_attn_combine_kernel<<<T * a->n_head, IKF_CMB_THREADS, 0, st>>>(ws_acc, ws_ml, a->sink, a->gate, a->out,
                                                                            T, a->n_head, ns, ikf_fuse() ? 1 : 0, a->x_acc, a->x_ml);
    }
    return hipGetLastError() == hipSuccess;
}

// ---------------------------------------------------------------------------------------------------------------
// Cross-device split entry points (phase 1). Single sequence, ml8_4, T 1..4. The decode bodies take their key split
// from rfp_vb.x: the wrappers below add s_lo to it, so split s of a range launch writes the partials that split s
// of ikf_attn writes (same body, same ws offsets). Non-fused decode path only (no arrival counters).
// ---------------------------------------------------------------------------------------------------------------
// NKV = kv heads of the slab, HPB = kv heads per ml8 block (see ikf_xs_hpb_ok): block = 32 * NKV threads (one wave per kv head)
template <int SC, int NKV, int HPB>
__global__ void __launch_bounds__(32 * NKV)
ikf_attn_xs_ml8_kernel(const ikf_attn_dec_ml8_args ar, int s_lo, int ns_grid) {
    __shared__ ikf_attn_dec_ml8_lds<1, SC, NKV, HPB> s;
    rfp_vb vb = rfp_vb_hw();
    vb.x += s_lo;
    vb.gx = ns_grid;
    ikf_attn_dec_ml8_body<1, SC, false, NKV, HPB>(ar, vb, s);
}

template <int SC, int NKV, int HPB>
__global__ void __launch_bounds__(32 * NKV)
ikf_attn_xs_wmma_kernel(const ikf_attn_dec_wmma_args ar, int s_lo, int ns_grid) {
    __shared__ ikf_attn_dec_wmma_lds<SC, NKV, HPB> s;
    rfp_vb vb = rfp_vb_hw();
    vb.x += s_lo;
    vb.gx = ns_grid;
    ikf_attn_dec_wmma_body<1, SC, NKV, HPB>(ar, vb, s);
}

// (n_head_kv, kv_hpb) of the split entry points: HPB = 2 for n_head_kv 2, 4, 6, 8 (kv_hpb 0 or 2); HPB = 1 for n_head_kv 3, 5
// (kv_hpb 1, SC = 2 only: one 88 B block per head, inkling-fast.h)
static bool ikf_xs_hpb_ok(const struct ikf_attn_args * a) {
    if (a->kv_hpb == 1) return a->kv_sc == 2 && (a->n_head_kv == 3 || a->n_head_kv == 5);
    if (a->kv_hpb != 0 && a->kv_hpb != 2) return false;
    return a->n_head_kv == 2 || a->n_head_kv == 4 || a->n_head_kv == 6 || a->n_head_kv == 8;
}

// the single-sequence decode path of ikf_attn, restricted to the cases the split entry points cover
static bool ikf_xs_args_ok(const struct ikf_attn_args * a, int T, int n_kv_max) {
    if (!a || T < 1 || T > 4 || n_kv_max < 1) return false;
    if (a->multi || a->ms || a->prep || rfp_rec_active() || ikf_t1_v2()) return false;
    if (a->hd != IKF_HD || a->n_rel != IKF_NREL || a->n_head != IKF_GQA * a->n_head_kv) return false;
    if (!ikf_xs_hpb_ok(a)) return false;
    if (a->extent < 1 || a->cap < 1 || (a->is_swa && a->window < 1)) return false;
    if (a->kv_fmt != IKF_KV_ML8_4 || !a->k_lut || !a->v_lut || (a->kv_sc != 1 && a->kv_sc != 2)) return false;
    if (!a->q || !a->r || !a->rel_bias || !a->k_cache || !a->v_cache || !a->pos) return false;
    return true;
}

// split geometry of ikf_attn (decode plan, ws stride); false when ikf_attn would reject the split count
// kv_hpb = 1 (per-head slabs of NKV < 8 heads): kv_split_mult (>= 1, clamped to 1..8) multiplies the split count, capped at
// IKF_DEC1_MAX_NS (the combine kernel reads at most that many partials). Auto = 1: the WMMA groups (ikf_grp) already give
// about the 8-head wave count per block. The xs ws stride is IKF_DEC1_MAX_NS.
// kv_hpb 0 / 2: mult = 1, the plan and the ws stride are the former ones.
static int ikf_xs_mult(const struct ikf_attn_args * a) {
    if (a->kv_hpb != 1) return 1;
    if (a->kv_split_mult >= 1) return a->kv_split_mult > 8 ? 8 : a->kv_split_mult;
    return 1;
}

static void ikf_xs_plan(const struct ikf_attn_args * a, int T, int n_kv_max, int * ns, int * kps) {
    const int n_eff = a->is_swa ? min(n_kv_max, a->window + T - 1) : n_kv_max;
    ikf_attn_plan(T, n_eff, true, ns, kps);
    const int m = ikf_xs_mult(a);
    if (m > 1) {
        const int target = min(*ns * m, IKF_DEC1_MAX_NS);
        int per = (n_eff + target - 1) / target;
        if (per < IKF_KTILE) per = IKF_KTILE;
        per = (per + IKF_KTILE - 1) / IKF_KTILE * IKF_KTILE;
        *kps = per;
        *ns  = (n_eff + per - 1) / per;
        if (*ns < 1) *ns = 1;
    }
}

static int ikf_xs_ns_ws(const struct ikf_attn_args * a, int T, int n_kv_max) {
    return a->kv_hpb == 1 ? IKF_DEC1_MAX_NS : ikf_attn_ns_ws(T, n_kv_max, true);
}

// ws bytes the xs entry points need (kv_hpb 1: the xs stride; else ikf_attn_ws_bytes)
static size_t ikf_xs_ws_bytes(const struct ikf_attn_args * a, int T, int n_kv_max) {
    return a->kv_hpb == 1 ? ikf_attn_ws_bytes_xs(T, a->n_head, a->hd, n_kv_max) : ikf_attn_ws_bytes(T, a->n_head, a->hd, n_kv_max);
}

static bool ikf_xs_geom(const struct ikf_attn_args * a, int T, int n_kv_max, int * ns, int * kps, int * ns_ws) {
    ikf_xs_plan(a, T, n_kv_max, ns, kps);
    *ns_ws = ikf_xs_ns_ws(a, T, n_kv_max);
    return *ns <= *ns_ws && *ns <= IKF_DEC1_MAX_NS;
}

// the decode split kernel of ikf_attn for one call: T == 1 W10 kernel (unless IKF_ATT_T1_WMMA), else the WMMA NT = 1 kernel
template <int SC, int NKV, int HPB>
static void ikf_xs_launch_n(const struct ikf_attn_args * a, int T, int ns, int kps, float * ws_acc, float * ws_ml, int s_lo,
                            int n_range, hipStream_t st) {
    const uint8_t * kc = (const uint8_t *) a->k_cache, * vc = (const uint8_t *) a->v_cache;
    const int is_swa = a->is_swa ? 1 : 0;
    if (T == 1 && !ikf_t1_wmma()) {
        const ikf_attn_dec_ml8_args w = { a->q, a->r, a->rel_bias, kc, vc, a->k_lut, a->v_lut, a->pos, ws_acc, ws_ml, T,
                                          a->cap, is_swa, a->window, a->extent, a->n_head, kps, a->scale, nullptr, a->k_lo, a->k_hi };
        ikf_attn_xs_ml8_kernel<SC, NKV, HPB><<<dim3(n_range, T), 32 * NKV, 0, st>>>(w, s_lo, ns);
    } else {
        const ikf_attn_dec_wmma_args w = { a->q, a->r, a->rel_bias, kc, vc, a->k_lut, a->v_lut, a->pos, ws_acc, ws_ml, T,
                                           a->cap, is_swa, a->window, a->extent, a->n_head, kps, a->scale, nullptr, a->k_lo, a->k_hi };
        if constexpr (HPB == 1) {
            // G groups of NKV waves per block (ikf_grp), one partial per split (groups merged in the block)
            ikf_attn_xs_grp_kernel<SC, NKV><<<n_range, 32 * NKV * ikf_grp<NKV, 1>::G, 0, st>>>(w, s_lo, ns);
        } else {
            ikf_attn_xs_wmma_kernel<SC, NKV, HPB><<<n_range, 32 * NKV, 0, st>>>(w, s_lo, ns);
        }
    }
}

// (n_head_kv, kv_hpb) picks the instantiation (ikf_xs_hpb_ok admits the pairs above only). HPB = 1 exists for SC = 2 only.
template <int SC>
static void ikf_xs_launch(const struct ikf_attn_args * a, int T, int ns, int kps, float * ws_acc, float * ws_ml, int s_lo,
                          int n_range, hipStream_t st) {
    if constexpr (SC == 2) {
        if (a->kv_hpb == 1) {
            if (a->n_head_kv == 3) ikf_xs_launch_n<SC, 3, 1>(a, T, ns, kps, ws_acc, ws_ml, s_lo, n_range, st);
            else                   ikf_xs_launch_n<SC, 5, 1>(a, T, ns, kps, ws_acc, ws_ml, s_lo, n_range, st);
            return;
        }
    }
    switch (a->n_head_kv) {
        case 2:  ikf_xs_launch_n<SC, 2, 2>(a, T, ns, kps, ws_acc, ws_ml, s_lo, n_range, st); break;
        case 4:  ikf_xs_launch_n<SC, 4, 2>(a, T, ns, kps, ws_acc, ws_ml, s_lo, n_range, st); break;
        case 6:  ikf_xs_launch_n<SC, 6, 2>(a, T, ns, kps, ws_acc, ws_ml, s_lo, n_range, st); break;
        default: ikf_xs_launch_n<SC, 8, 2>(a, T, ns, kps, ws_acc, ws_ml, s_lo, n_range, st); break;
    }
}

extern "C" bool ikf_attn_split_plan(int T, int n_kv_max, int * ns, int * kps) {
    if (!ns || !kps || T < 1 || T > 4 || n_kv_max < 1) return false;
    ikf_attn_plan(T, n_kv_max, true, ns, kps);   // full attention: the n_eff of an SWA layer is not applied here
    return true;
}

// split plan of the split entry points for these args (kv_hpb, kv_split_mult, n_head_kv, window): what ikf_attn_splits uses
extern "C" bool ikf_attn_split_plan_xs(const struct ikf_attn_args * a, int T, int n_kv_max, int * ns, int * kps) {
    if (!a || !ns || !kps || T < 1 || T > 4 || n_kv_max < 1) return false;
    ikf_xs_plan(a, T, n_kv_max, ns, kps);
    return true;
}

extern "C" bool ikf_attn_splits(const struct ikf_attn_args * a, int T, int n_kv_max, int s_lo, int s_hi, hipStream_t st) {
    if (!ikf_xs_args_ok(a, T, n_kv_max)) return false;
    int ns = 1, kps = 1, ns_ws = 1;
    if (!ikf_xs_geom(a, T, n_kv_max, &ns, &kps, &ns_ws)) return false;
    if (s_lo < 0 || s_hi > ns || s_lo > s_hi) return false;
    if (s_lo == s_hi) return true;
    if (!a->ws || a->ws_bytes < ikf_xs_ws_bytes(a, T, n_kv_max)) return false;
    float * ws_acc = (float *) a->ws;
    float * ws_ml  = ws_acc + (size_t) ns_ws * T * a->n_head * IKF_HD;
    if (a->kv_sc == 1) ikf_xs_launch<1>(a, T, ns, kps, ws_acc, ws_ml, s_lo, s_hi - s_lo, st);
    else               ikf_xs_launch<2>(a, T, ns, kps, ws_acc, ws_ml, s_lo, s_hi - s_lo, st);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ikf_attn_combine_only(const struct ikf_attn_args * a, int T, int n_kv_max, hipStream_t st) {
    if (!ikf_xs_args_ok(a, T, n_kv_max) || !a->sink || !a->gate || !a->out) return false;
    int ns = 1, kps = 1, ns_ws = 1;
    if (!ikf_xs_geom(a, T, n_kv_max, &ns, &kps, &ns_ws)) return false;
    if (!a->ws || a->ws_bytes < ikf_xs_ws_bytes(a, T, n_kv_max)) return false;
    float * ws_acc = (float *) a->ws;
    float * ws_ml  = ws_acc + (size_t) ns_ws * T * a->n_head * IKF_HD;
    ikf_attn_combine_kernel<<<T * a->n_head, IKF_CMB_THREADS, 0, st>>>(ws_acc, ws_ml, a->sink, a->gate, a->out,
                                                                        T, a->n_head, ns, ikf_fuse() ? 1 : 0, a->x_acc, a->x_ml);
    return hipGetLastError() == hipSuccess;
}

// ---------------------------------------------------------------------------------------------------------------
// KV spill (ikf_attn_part1 / part2 / partial): full layers, ml8_4, prep = null, non-fused launches (nf = 1). Same
// plan, launches and ws layout as ikf_attn for the same args, so part1 + part2 == ikf_attn (non-fused), bit for bit.
// ---------------------------------------------------------------------------------------------------------------
struct ikf_part_ctx {
    ikf_attn_args a;      // args copy: ms table with T > 16 sets multi, as ikf_attn does
    bool dec;
    int ns, kps, ns_ws;
    float * ws_acc, * ws_ml;
};

static bool ikf_part_prepare(const struct ikf_attn_args * a_in, int T, int n_kv_max, ikf_part_ctx & c) {
    if (!a_in || T < 1 || T > IKF_MAX_CHUNK || n_kv_max < 1) return false;
    if (a_in->is_swa || a_in->prep || rfp_rec_active() || ikf_t1_v2()) return false;
    if (a_in->kv_fmt != IKF_KV_ML8_4 || !a_in->k_lut || !a_in->v_lut || (a_in->kv_sc != 1 && a_in->kv_sc != 2)) return false;
    if (a_in->hd != IKF_HD || a_in->n_rel != IKF_NREL || a_in->n_head_kv < 1 || a_in->n_head != IKF_GQA * a_in->n_head_kv) return false;
    if (a_in->extent < 1 || a_in->cap < 1) return false;
    if (!a_in->q || !a_in->r || !a_in->rel_bias || !a_in->k_cache || !a_in->v_cache || !a_in->pos) return false;
    if (a_in->multi && !a_in->ms) return false;
    if (a_in->ms && T > IKF_MS_T) return false;
    c.a = *a_in;
    if (c.a.ms && T > 16) c.a.multi = 1;
    const ikf_attn_args * a = &c.a;
    c.dec = T <= 16 || a->multi;
    if (c.dec && a->n_head_kv != 8 && a->n_head_kv != 4) return false;   // decode shapes: 8-head or TP2 4-head kernels
    if (!a->ws || a->ws_bytes < ikf_attn_ws_bytes(T, a->n_head, a->hd, n_kv_max)) return false;
    c.ns_ws = ikf_attn_ns_ws(T, n_kv_max, c.dec);
    c.ns = 1;
    c.kps = 1;
    ikf_attn_plan(T, n_kv_max, c.dec, &c.ns, &c.kps);
    if (a->multi) {   // the multi-sequence plan of ikf_attn (IKF_ATT_MS_BLOCKS, default 512)
        static const int ms_blocks = [] { const char * e = getenv("IKF_ATT_MS_BLOCKS"); return e ? atoi(e) : 512; }();
        if (ms_blocks > 0) {
            const int cap = max(1, ms_blocks / T);
            if (c.ns > cap) {
                c.kps = (n_kv_max + cap - 1) / cap;
                c.kps = (c.kps + IKF_KTILE - 1) / IKF_KTILE * IKF_KTILE;
                c.ns  = (n_kv_max + c.kps - 1) / c.kps;
            }
        }
    }
    if (c.ns > c.ns_ws || c.ns > IKF_DEC1_MAX_NS) return false;
    c.ws_acc = (float *) a->ws;
    c.ws_ml  = c.ws_acc + (size_t) c.ns_ws * T * a->n_head * IKF_HD;
    return true;
}

// part1 launches: the non-fused split kernels of ikf_attn (nf = 1), positive kps (no LIVEPLAN). live = true
// (ikf_attn_partial over a spill range, IKF_ATT_SPILL_LIVE, default on): the host plan is sized by the spill capacity
// (n_ctx - C1 rows) while only the rows above C1 written so far are live, so most splits were empty and a few did all
// the keys serially; -kps lets the segment / per-token bodies spread the live keys over every split (multi-sequence
// shard launches only: the single-sequence WMMA body reads kps as given)
static void ikf_part_launch(const ikf_part_ctx & c, int T, hipStream_t st, bool live = false) {
    const int kps = live ? -c.kps : c.kps;
    if (c.a.kv_sc == 1) ikf_attn_launch<1>(&c.a, T, c.ns, kps, c.ws_acc, c.ws_ml, 1, st, true);
    else                ikf_attn_launch<2>(&c.a, T, c.ns, kps, c.ws_acc, c.ws_ml, 1, st, true);
}
static bool ikf_spill_live_on() {
    static const bool v = [] { const char * e = getenv("IKF_ATT_SPILL_LIVE"); return !(e && atoi(e) == 0); }();
    return v;
}

// merge of all ns splits of (t, h) into one partial: acc relative to the merged max M, (M, l). Thread d owns dim d.
// M = -inf (every split empty) writes acc 0, l 0.
__global__ void __launch_bounds__(IKF_HD)
ikf_attn_merge_part_kernel(const float * __restrict__ ws_acc, const float * __restrict__ ws_ml, int T, int n_head, int ns,
                           float * __restrict__ acc_out, float * __restrict__ ml_out) {
    const int b = blockIdx.x, d = threadIdx.x;
    const int t = b / n_head, h = b - (b / n_head) * n_head;
    const size_t th = (size_t) t * n_head + h;
    float M = -INFINITY;
    for (int s = 0; s < ns; ++s) M = fmaxf(M, ws_ml[((size_t) s * T * n_head + th) * 2]);
    float acc = 0.0f, l = 0.0f;
    if (M != -INFINITY) {
        for (int s = 0; s < ns; ++s) {
            const size_t idx = (size_t) s * T * n_head + th;
            const float m = ws_ml[idx * 2];
            if (m == -INFINITY) continue;
            const float w = expf(m - M);
            acc += w * ws_acc[idx * IKF_HD + d];
            l   += w * ws_ml[idx * 2 + 1];
        }
    }
    acc_out[th * IKF_HD + d] = acc;
    if (d == 0) {
        ml_out[th * 2]     = M;
        ml_out[th * 2 + 1] = l;
    }
}

extern "C" bool ikf_attn_part1(const struct ikf_attn_args * a, int T, int n_kv_max, hipStream_t st) {
    ikf_part_ctx c;
    if (!ikf_part_prepare(a, T, n_kv_max, c)) return false;
    ikf_part_launch(c, T, st);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ikf_attn_part2(const struct ikf_attn_args * a, int T, int n_kv_max, hipStream_t st) {
    ikf_part_ctx c;
    if (!ikf_part_prepare(a, T, n_kv_max, c)) return false;
    const ikf_attn_args * p = &c.a;
    if (!p->sink || !p->gate || !p->out) return false;
    if ((p->x_acc == nullptr) != (p->x_ml == nullptr)) return false;
    if (c.ns + (p->x_acc ? 1 : 0) > IKF_DEC1_MAX_NS) return false;   // the combine reads one split more
    if (!c.dec) {
        ikf_attn_combine_pf_kernel<<<(T * p->n_head + IKF_CMBP_WAVES - 1) / IKF_CMBP_WAVES, IKF_CMBP_WAVES * 32, 0, st>>>(
            c.ws_acc, c.ws_ml, p->sink, p->gate, p->out, T, p->n_head, c.ns, p->x_acc, p->x_ml);
    } else {
        ikf_attn_combine_kernel<<<T * p->n_head, IKF_CMB_THREADS, 0, st>>>(c.ws_acc, c.ws_ml, p->sink, p->gate, p->out,
                                                                           T, p->n_head, c.ns, 0, p->x_acc, p->x_ml);
    }
    return hipGetLastError() == hipSuccess;
}

extern "C" bool ikf_attn_partial(const struct ikf_attn_args * a, int T, int n_kv_max, float * acc_out, float * ml_out,
                                 hipStream_t st) {
    if (!acc_out || !ml_out || (a && a->x_acc)) return false;
    ikf_part_ctx c;
    if (!ikf_part_prepare(a, T, n_kv_max, c)) return false;
    const bool live = ikf_spill_live_on() && c.a.k_lo > 0 && c.a.multi && c.a.ms && c.a.n_head_kv == 4 && ikf_slotw();
    ikf_part_launch(c, T, st, live);
    ikf_attn_merge_part_kernel<<<T * c.a.n_head, IKF_HD, 0, st>>>(c.ws_acc, c.ws_ml, T, c.a.n_head, c.ns, acc_out, ml_out);
    return hipGetLastError() == hipSuccess;
}

IKF_KST_SETTER(ikf_kst_set_attn)
