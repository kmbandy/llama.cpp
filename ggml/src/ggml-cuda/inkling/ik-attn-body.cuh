// ik-attn-body.cuh -- body functions for the Inkling attention kernels of ik-attn.cu (rfp body convention,
// see rdna4-fast/rfp-body.cuh). Each __global__ kernel in ik-attn.cu is a thin wrapper that declares its LDS struct and
// calls its body with rfp_vb_hw(). Math and operation order are those of the former kernels.
//
// Block sizes: each body's comment says which block size it assumes. The combine body also has a 256-thread variant.

#pragma once

#include "inkling-fast.h"
#include "../rdna4-fast/rfp-body.cuh"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>

#define IKF_HD      128
#define IKF_NREL    16
#define IKF_GQA     3
#define IKF_KTILE   32
#define IKF_THREADS 128

// ml8_4 decode kernel (T <= 16), see ikf_attn_dec_ml8_kernel
#define IKF_MAX_NS      128   // decode split cap (T = 2..16): ws stride is sized for it
// T == 1 split cap (W16). 256 = 4 blocks per CU on 64 CUs (vs 2 at 128). Overridable for a GPU sweep (96/128/192/256).
#ifndef IKF_DEC1_MAX_NS
#define IKF_DEC1_MAX_NS 256
#endif
#define IKF_DEC_THREADS 256   // 8 waves; wave g owns kv head g in the PV phase
#define IKF_DEC_KT      16    // keys per LDS tile
#define IKF_DEC_QLD     132   // sQ row stride (floats): 528 B, 16-byte aligned rows, spreads LDS banks
#define IKF_DEC_RELW    32    // bias window staged in LDS when it fits, else read from the rel table
#define IKF_DEC_NU      11    // units per thread per tile: ceil(2 * ikf_ml8_layout<SC>::UNITS / 256) (1296 / 1312 units)
#define IKF_CMB_THREADS 512   // combine kernel block

// prefill (T > 16) WMMA flash kernel: 64 query tokens x 3 GQA heads = 192 rows = 12 waves (wave32)
#define IKF_PF_TQ      64      // query tokens per block
#define IKF_PF_KT      64      // keys per LDS tile
#define IKF_PF_THREADS 384
#define IKF_PF_KLD     136     // sK row stride (bf16 elements): 272 B, 16-byte aligned, spreads LDS banks
#define IKF_PF_VLD     72      // sVT row stride (bf16): 144 B
#define IKF_PF_RBMAX   160     // max rel_bias window staged in LDS per tile (else read from global)
#define IKF_PF_SPLIT   4096    // keys per split for prefill (1024 -> 4096 2026-11-23: T=2048 chunks give enough blocks; fewer partials)
#define IKF_CMBP_WAVES 4
// Head addressing of an ml8 row. HPB = kv heads per block. HPB = 2: the block layout of inkling-fast.h (block = 2 heads).
// HPB = 1: one block per kv head, 88 B = [0..63] index nibbles | [64..79] sign bytes | [80..81] fp16 scale | [82..87] pad.
// 88 is a multiple of 8: every row (NKV * 88) and every head block starts on an 8-byte boundary, so the raw-row loads
// use 8-byte words (WB = 8) and NU = 11 for NKV 3 / 5, as NKV 8 (84 B blocks forced 4-byte words, NU = 21).
// Only SC = 2 has HPB = 1. base / idx / sgn / scl give byte offsets from the start of the row (base) or of the block.
template <int SC, int HPB>
struct ikf_ml8_hd {
    static_assert(HPB == 1 || HPB == 2, "ml8: HPB must be 1 or 2");
    static_assert(HPB == 2 || SC == 2, "ml8: HPB = 1 needs SC = 2");
    static constexpr int BLK = (HPB == 2) ? ikf_ml8_layout<SC>::BLK : 88;
    static __device__ __forceinline__ int base(int g) { return (HPB == 2) ? (g >> 1) * BLK : g * BLK; }
    static __device__ __forceinline__ int idx(int g) { return (HPB == 2) ? ikf_ml8_layout<SC>::IDX + (g & 1) * 64 : 0; }
    static __device__ __forceinline__ int sgn(int g) { return (HPB == 2) ? ikf_ml8_layout<SC>::SGN + (g & 1) * 16 : 64; }
    static __device__ __forceinline__ int scl(int g) { return (HPB == 2) ? 2 * ((g & 1) & (SC - 1)) : 80; }
};
// NKV-dependent geometry of the ml8 decode bodies (ikf_attn_dec_ml8_body, ikf_attn_wmma_seg_body). NKV = kv heads of the
// call (default 8 = the full layout, every value below is then the former constant). A row is NKV / HPB blocks of
// ikf_ml8_hd<SC, HPB>::BLK bytes. WB = word size of the raw-row loads: 8 bytes when the row size allows it, else 4 or 2
// (NKV = 2 / 6 rows of 164 B are 4-byte aligned only). Loads and LDS stores move whole words of WB bytes.
template <int NKV, int SC, int HPB = 2>
struct ikf_ml8_row {
    static_assert(NKV >= 2 && NKV <= 8 && NKV % HPB == 0, "ml8 decode: NKV must be a multiple of HPB, 2..8");
    static constexpr int ROW   = (NKV / HPB) * ikf_ml8_hd<SC, HPB>::BLK;   // bytes per position per K (or V)
    static constexpr int WB    = (ROW % 8 == 0) ? 8 : ((ROW % 4 == 0) ? 4 : 2);
    static constexpr int UNITS = 16 * (ROW / WB);                       // word units of one 16-slot tile of K (or V) rows
};
template <int WB> struct ikf_wordT;
template <> struct ikf_wordT<8> { typedef uint2 t; };
template <> struct ikf_wordT<4> { typedef uint32_t t; };
template <> struct ikf_wordT<2> { typedef uint16_t t; };
// block geometry of a body: NT waves-of-kv-heads groups (W10: NT = 1). NTHR = 32 lanes x NKV heads x NT.
// validity mask of the prefetched units: one bit per unit (uint32 up to 32 units, uint64 up to 64)
template <int NU>
struct ikf_pfmT { typedef typename std::conditional<(NU <= 32), uint32_t, uint64_t>::type t; };
template <int NKV, int SC, int NT, int HPB = 2>
struct ikf_ml8_geo {
    using Row = ikf_ml8_row<NKV, SC, HPB>;
    using W   = typename ikf_wordT<Row::WB>::t;
    static constexpr int NTHR = 32 * NKV * NT;
    static constexpr int NU   = (2 * Row::UNITS + NTHR - 1) / NTHR;   // word units per thread per tile (K and V)
    static constexpr int RPN  = (IKF_DEC_RELW * IKF_NREL + NTHR - 1) / NTHR;
    using PFM = typename ikf_pfmT<NU>::t;
};

static __device__ __forceinline__ float ikf_bf16_lo(uint32_t w) { return __uint_as_float(w << 16); }
static __device__ __forceinline__ float ikf_bf16_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

// ml8_4 KV (IKF_KV_ML8_4): see inkling-fast.h. e4m3 decode as fattn-common.cuh fattn_fp8_e4m3_to_f32 / set-rows.cu.
static __device__ __forceinline__ float ika_e4m3_f32(uint8_t b) {
    const int   e = (b >> 3) & 0xF;
    const int   m = b & 0x7;
    const float v = e == 0 ? (1.0f / 64.0f) * (m / 8.0f) : ldexpf(1.0f + m / 8.0f, e - 7);
    return (b & 0x80) ? -v : v;
}
// f32 -> bf16 bits, round to nearest even
static __device__ __forceinline__ uint16_t ikf_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
// fp16 scale number si of an ml8 block (si = 0 for SC = 1; for SC = 2 si = hh gives the scale of kv head 2b + hh).
// Caller passes si = hh & (SC - 1), which is 0 for SC = 1 and hh for SC = 2 (constant-folded per instantiation).
static __device__ __forceinline__ float ikf_ml8_scale_b(const uint8_t * p) {
    const uint16_t sb = (uint16_t) (p[0] | (p[1] << 8));
    __half hs;
    __builtin_memcpy(&hs, &sb, sizeof(uint16_t));
    return __half2float(hs);
}
static __device__ __forceinline__ float ikf_ml8_scale_at(const uint8_t * blk, int si) {
    return ikf_ml8_scale_b(blk + 2 * si);
}
// Dequant elements c*8 .. c*8+7 of kv head g from one position's ml8 row (row = its start; ROW = 4*BLK bytes).
// Head g lives in block g/2 at element offset hh*128 (hh = g&1). Element e of the chunk: j = hh*128 + 8c + e,
// index byte blk[IDX + hh*64 + 4c + e/2] (low nibble for even e), sign byte blk[SGN + hh*16 + c] bit e,
// value = sign * lut[idx] * scale(hh), scale(hh) = fp16 scales[hh & (SC-1)] (SC = 2: one scale per 128-value head).
// lut: 16 f32 in LDS (decoded e4m3). Byte loads only: blocks are 164 B or 162 B, so no wider alignment is assumed.
template <int SC>
static __device__ __forceinline__ void ikf_ml8_chunk8(const uint8_t * row, int g, int c, const float * lut, float * o) {
    using L = ikf_ml8_layout<SC>;
    const uint8_t * blk = row + (g >> 1) * L::BLK;
    const int hh = g & 1;
    const float d = ikf_ml8_scale_at(blk, hh & (SC - 1));
    const uint8_t * qs = blk + L::IDX + hh * 64 + c * 4;
    const uint8_t   sg = blk[L::SGN + hh * 16 + c];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const uint8_t b = qs[e >> 1];
        const float   v = lut[(e & 1) ? (b >> 4) : (b & 0xF)] * d;
        o[e] = ((sg >> e) & 1) ? -v : v;
    }
}

// split kernel: grid (n_head_kv, nsplit, ceil(T/TT)), block 128
// ---------------------------------------------------------------------------------------------------------------

// arguments of ikf_attn_split_kernel: the former kernel parameters, in order
struct ikf_attn_split_args {
    const float * __restrict__ q;
    const float * __restrict__ r;
    const float * __restrict__ rel_bias;
    const void * __restrict__ kc;
    const void * __restrict__ vc;
    const uint8_t * __restrict__ lut_k;
    const uint8_t * __restrict__ lut_v;
    int ml8;
    const int32_t * __restrict__ pos;
    float * __restrict__ ws_acc;
    float * __restrict__ ws_ml;
    int T;
    int cap;
    int is_swa;
    int window;
    int extent;
    int n_head;
    int kps;
    float scale;
    const int32_t * __restrict__ ms;
};

// LDS of one virtual block of ikf_attn_split_kernel (the former __shared__ arrays)
template <int TT>
struct ikf_attn_split_lds {
    float sQ[(IKF_GQA * TT)][IKF_HD];
    float sR[(IKF_GQA * TT)][IKF_NREL];
    float sK[IKF_KTILE][IKF_HD + 1];          // padded: conflict-free for lane-per-key reads
    __align__(16) uint16_t sV[IKF_KTILE][IKF_HD];
    float sS[(IKF_GQA * TT)][IKF_KTILE + 1];
    float sC[(IKF_GQA * TT)];
    float sLut[2][16];                        // ml8 LUTs (K, V), decoded e4m3
};

// body of ikf_attn_split_kernel<TT, SC> (native block: 128 threads, IKF_THREADS)
template <int TT, int SC>
__device__ __forceinline__ void ikf_attn_split_body(const ikf_attn_split_args & ar, const rfp_vb & vb, ikf_attn_split_lds<TT> & lds) {
    const float * __restrict__ q = ar.q;
    const float * __restrict__ r = ar.r;
    const float * __restrict__ rel_bias = ar.rel_bias;
    const void * __restrict__ kc = ar.kc;
    const void * __restrict__ vc = ar.vc;
    const uint8_t * __restrict__ lut_k = ar.lut_k;
    const uint8_t * __restrict__ lut_v = ar.lut_v;
    int ml8 = ar.ml8;
    const int32_t * __restrict__ pos = ar.pos;
    float * __restrict__ ws_acc = ar.ws_acc;
    float * __restrict__ ws_ml = ar.ws_ml;
    int T = ar.T;
    int cap = ar.cap;
    int is_swa = ar.is_swa;
    int window = ar.window;
    int extent = ar.extent;
    int n_head = ar.n_head;
    int kps = ar.kps;
    float scale = ar.scale;
    const int32_t * __restrict__ ms = ar.ms;
    constexpr int NQMAX = IKF_GQA * TT;
    using L = ikf_ml8_layout<SC>;

    const int g     = vb.x;                 // kv head
    const int s     = vb.y;                 // key split
    const int t0    = vb.z * TT;            // first token of this query tile
    const int tid   = threadIdx.x;
    const int n_kv_head = vb.gx;
    const int nt    = min(TT, T - t0);
    const int nq    = IKF_GQA * nt;
    if (ms) {   // sequence of the tile (multi-sequence batches launch TT = 1)
        // ml8 row of n_kv_head heads (2 heads per BLK): L::ROW for 8 heads, half for an IKF_TP=2 4-head shard
        const size_t row = ml8 ? (size_t) ((n_kv_head >> 1) * L::BLK) : (size_t) n_kv_head * IKF_HD * sizeof(uint16_t);
        const size_t off = (size_t) ms[t0] * cap * row;
        kc = (const uint8_t *) kc + off;
        vc = (const uint8_t *) vc + off;
    }

    // device-derived key range of this tile
    int lo_all = 0x7fffffff, hi_all = -1;
    for (int tt = 0; tt < nt; ++tt) {
        const int p  = pos[t0 + tt];
        const int lo = is_swa ? max(0, p - window + 1) : 0;
        lo_all = min(lo_all, lo);
        hi_all = max(hi_all, p);
    }
    const int kstart = lo_all + s * kps;
    const int kend   = min(hi_all + 1, kstart + kps);

    for (int i = tid; i < nq * IKF_HD; i += IKF_THREADS) {
        const int qi = i / IKF_HD, d = i % IKF_HD;
        const int t  = t0 + qi / IKF_GQA, h = g * IKF_GQA + qi % IKF_GQA;
        lds.sQ[qi][d] = q[((size_t)t * n_head + h) * IKF_HD + d];
    }
    for (int i = tid; i < nq * IKF_NREL; i += IKF_THREADS) {
        const int qi = i / IKF_NREL, rr = i % IKF_NREL;
        const int t  = t0 + qi / IKF_GQA, h = g * IKF_GQA + qi % IKF_GQA;
        lds.sR[qi][rr] = r[((size_t)t * n_head + h) * IKF_NREL + rr];
    }
    if (ml8 && tid < 32) lds.sLut[tid >> 4][tid & 15] = ika_e4m3_f32((tid < 16 ? lut_k : lut_v)[tid & 15]);

    float m_reg = -INFINITY, l_reg = 0.0f;       // row tid (valid for tid < nq)
    float acc[NQMAX];
#pragma unroll
    for (int qi = 0; qi < NQMAX; ++qi) acc[qi] = 0.0f;
    __syncthreads();

    for (int p0 = kstart; p0 < kend; p0 += IKF_KTILE) {
        // stage K (f32) and V (bf16) for 32 key slots
        for (int i = tid; i < IKF_KTILE * 16; i += IKF_THREADS) {
            const int row = i >> 4, c = i & 15, p = p0 + row;
            if (ml8) {
                float kf[8], vf[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) { kf[e] = 0.0f; vf[e] = 0.0f; }
                if (p < kend) {
                    const size_t roff = (size_t)(p % cap) * (size_t) ((n_kv_head >> 1) * L::BLK);   // n_kv_head-head row
                    ikf_ml8_chunk8<SC>((const uint8_t *)kc + roff, g, c, lds.sLut[0], kf);
                    ikf_ml8_chunk8<SC>((const uint8_t *)vc + roff, g, c, lds.sLut[1], vf);
                }
                float * kd = &lds.sK[row][c * 8];
#pragma unroll
                for (int e = 0; e < 8; ++e) kd[e] = kf[e];
                uint4 vv; uint16_t * vs = (uint16_t *)&vv;
#pragma unroll
                for (int e = 0; e < 8; ++e) vs[e] = ikf_to_bf16(vf[e]);
                *(uint4 *)&lds.sV[row][c * 8] = vv;
            } else {
                uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
                if (p < kend) {
                    const size_t off = ((size_t)(p % cap) * n_kv_head + g) * IKF_HD + c * 8;
                    kv = *(const uint4 *)((const uint16_t *)kc + off);
                    vv = *(const uint4 *)((const uint16_t *)vc + off);
                }
                float * kd = &lds.sK[row][c * 8];
                kd[0] = ikf_bf16_lo(kv.x); kd[1] = ikf_bf16_hi(kv.x);
                kd[2] = ikf_bf16_lo(kv.y); kd[3] = ikf_bf16_hi(kv.y);
                kd[4] = ikf_bf16_lo(kv.z); kd[5] = ikf_bf16_hi(kv.z);
                kd[6] = ikf_bf16_lo(kv.w); kd[7] = ikf_bf16_hi(kv.w);
                *(uint4 *)&lds.sV[row][c * 8] = vv;
            }
        }
        __syncthreads();

        // phase A: scores L = scale*(q.k + B) with validity mask; one (query row, key) pair per work item
        for (int i = tid; i < nq * IKF_KTILE; i += IKF_THREADS) {
            const int qi = i / IKF_KTILE, kk = i % IKF_KTILE;
            const int t  = t0 + qi / IKF_GQA;
            const int p  = p0 + kk;
            const int pt = pos[t];
            const int lo = is_swa ? max(0, pt - window + 1) : 0;
            float x = -INFINITY;
            if (p < kend && p >= lo && p <= pt) {
                float dot = 0.0f;
#pragma unroll 8
                for (int d = 0; d < IKF_HD; ++d) dot += lds.sK[kk][d] * lds.sQ[qi][d];
                const int dd = pt - p;                       // >= 0 here
                float b = 0.0f;
                if (dd < extent) {
                    const float * rb = rel_bias + (size_t)dd * IKF_NREL;
#pragma unroll
                    for (int rr = 0; rr < IKF_NREL; ++rr) b += lds.sR[qi][rr] * rb[rr];
                }
                x = scale * dot + b;   // ggml adds the mask (bias - sink) AFTER the kq scale: wp = scale*sp + mask
            }
            lds.sS[qi][kk] = x;
        }
        __syncthreads();

        // phase B: online softmax update for row tid
        if (tid < nq) {
            float mt = -INFINITY;
            for (int kk = 0; kk < IKF_KTILE; ++kk) mt = fmaxf(mt, lds.sS[tid][kk]);
            const float mn = fmaxf(m_reg, mt);
            if (mn == -INFINITY) {
                for (int kk = 0; kk < IKF_KTILE; ++kk) lds.sS[tid][kk] = 0.0f;
                lds.sC[tid] = 1.0f;
            } else {
                const float corr = expf(m_reg - mn);          // 0 when m_reg == -inf
                float sum = 0.0f;
                for (int kk = 0; kk < IKF_KTILE; ++kk) {
                    const float pv = expf(lds.sS[tid][kk] - mn);  // 0 for masked keys
                    lds.sS[tid][kk] = pv;
                    sum += pv;
                }
                l_reg = l_reg * corr + sum;
                m_reg = mn;
                lds.sC[tid] = corr;
            }
        }
        __syncthreads();

        // phase C: rescale and accumulate P.V; thread d owns output dim d of every row
#pragma unroll
        for (int qi = 0; qi < NQMAX; ++qi) {
            if (qi < nq) acc[qi] *= lds.sC[qi];
        }
        for (int kk = 0; kk < IKF_KTILE; ++kk) {
            const float v = __uint_as_float((uint32_t)lds.sV[kk][tid] << 16);   // bf16 -> f32
#pragma unroll
            for (int qi = 0; qi < NQMAX; ++qi) {
                if (qi < nq) acc[qi] += lds.sS[qi][kk] * v;
            }
        }
        __syncthreads();
    }

    // write partials
    if (tid < nq) {
        const int qi = tid;
        const int t  = t0 + qi / IKF_GQA, h = g * IKF_GQA + qi % IKF_GQA;
        const size_t idx = ((size_t)s * T + t) * n_head + h;
        ws_ml[idx * 2 + 0] = m_reg;
        ws_ml[idx * 2 + 1] = l_reg;
    }
#pragma unroll
    for (int qi = 0; qi < NQMAX; ++qi) {
        if (qi < nq) {
            const int t = t0 + qi / IKF_GQA, h = g * IKF_GQA + qi % IKF_GQA;
            const size_t idx = ((size_t)s * T + t) * n_head + h;
            ws_acc[idx * IKF_HD + tid] = acc[qi];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// ml8_4 decode kernel (T <= 16): grid (nsplit, ceil(T/TT)), block IKF_DEC_THREADS (8 waves). TT in {1, 2} tokens.
// W10 rewrite. Block = key split x token tile, all 8 kv heads: each 648-byte K / V row is read once by one block.
// Rows are contiguous in the cache, so a tile of 16 slots is one run of 1296 uint2 (8-byte) loads per tensor,
// coalesced for any alignment (row base is 8-byte aligned). Tile: raw rows staged in LDS (sKr, sVr); the next tile's
// rows and its bias window are prefetched into registers while the current tile is computed.
// Rows R = 24*TT: row = (g*3TT + tt*3 + gq), g = kv head, gq = q head within the group.
//  QK:      thread = (key k, kv head g, dim half). 8 chunks of 8 dims: sign byte + 4 index bytes, nibble -> LUT[16]
//           (LDS f32), sign by xor into the float bits. Partial dots with the 3TT q rows (LDS, float4), one xor-shuffle
//           to join the halves, then the fp16 block scale of K is folded in after the dot. Score = scale*dot + bias.
//  Bias:    B = r . rel_bias[dd] (unscaled), dd = pt - p < extent; from the staged window sRel when it fits.
//  Softmax: thread = row. Online max / sum in registers; p written back to sS, correction factor to sC.
//  PV:      wave = kv head g; lane owns dims 4*lane..4*lane+3 for all of its rows (acc in registers). The fp16 V scale
//           is folded into p. Output partials use the ws layout of the other kernels (acc [s][t][h][128], ml [s][t][h][2]).
// ---------------------------------------------------------------------------------------------------------------
// v with its sign flipped when neg = 1 (exact for negative LUT entries too)
static __device__ __forceinline__ float ikf_xsign(float v, uint32_t neg) {
    return __uint_as_float(__float_as_uint(v) ^ (neg << 31));
}
// load raw ml8 rows of the tile starting at slot-position p0 (zero beyond kend), unit u -> (row, word of G::W)
template <class G>
static __device__ __forceinline__ void ikf_dec_issue(const uint8_t * kc, const uint8_t * vc, int cap, int p0, int kend,
                                                     int tid, typename G::W (&pf)[G::NU]) {
    using R = typename G::Row;
    using W = typename G::W;
    static_assert(2 * R::UNITS <= G::NU * G::NTHR, "ml8 tile units per thread");
#pragma unroll
    for (int i = 0; i < G::NU; ++i) {
        const int u = tid + i * G::NTHR;
        pf[i] = W{};
        if (u < 2 * R::UNITS) {
            const int which = u >= R::UNITS;
            const int uu    = which ? u - R::UNITS : u;
            const int row   = uu / (R::ROW / R::WB);
            const int w     = uu - row * (R::ROW / R::WB);
            const int p     = p0 + row;
            if (p < kend) {
                const uint8_t * base = which ? vc : kc;
                pf[i] = *(const W *)(base + (size_t)(cap > 0 ? p % cap : p) * R::ROW + (size_t)w * R::WB);
            }
        }
    }
}
template <class G>
static __device__ __forceinline__ void ikf_dec_store(uint8_t * sKr, uint8_t * sVr, const typename G::W (&pf)[G::NU], int tid) {
    using R = typename G::Row;
#pragma unroll
    for (int i = 0; i < G::NU; ++i) {
        const int u = tid + i * G::NTHR;
        if (u < 2 * R::UNITS) {
            const int which = u >= R::UNITS;
            const int uu    = which ? u - R::UNITS : u;
            *(typename G::W *)((which ? sVr : sKr) + (size_t)uu * R::WB) = pf[i];
        }
    }
}
// bias window of the tile at p0: dd in [wlo, wlo + wn) covers every valid (row, key) of the tile
// IKF_ATT_LIVEPLAN (ik-attn.cu ikf_attn): kps < 0 = plan the split length from the live key count of the segment
// (n keys, 0 .. n-1) with the grid as the split count (ns = gridDim.x). Same rule as the host plan (ikf_attn_plan,
// dec): per = ceil(n / ns), at least IKF_KTILE, multiple of IKF_KTILE. Empty splits (s * kps >= n) take the existing
// kstart >= kend path and write their zero partial as before.
static __device__ __forceinline__ int ikf_live_kps(int n) {
    int per = (n + (int) gridDim.x - 1) / (int) gridDim.x;
    if (per < IKF_KTILE) per = IKF_KTILE;
    return (per + IKF_KTILE - 1) / IKF_KTILE * IKF_KTILE;
}
// kps argument decode: kps >= 0 is the host split length (unchanged path). kps < 0 encodes -host_kps: the live split
// length is used only when it at least halves the host length (2 * live <= host), else host_kps. n = keys of the segment.
static __device__ __forceinline__ int ikf_kps_resolve(int kps_arg, int n) {
    if (kps_arg >= 0) return kps_arg;
    const int hk = -kps_arg;
    const int lk = ikf_live_kps(n);
    return 2 * lk <= hk ? lk : hk;
}
static __device__ __forceinline__ void ikf_dec_win(int p0, int ptmin, int ptmax, int extent, int & wlo, int & wn) {
    wlo = max(0, ptmin - (p0 + IKF_DEC_KT - 1));
    wn  = min(extent - 1, ptmax - p0) - wlo + 1;
}
static __device__ __forceinline__ bool ikf_dec_staged(int wn) { return wn > 0 && wn <= IKF_DEC_RELW; }
template <class G>
static __device__ __forceinline__ void ikf_dec_relload(const float * rel, int wlo, int wn, int tid, float (&rp)[G::RPN]) {
#pragma unroll
    for (int k = 0; k < G::RPN; ++k) rp[k] = 0.0f;
    if (ikf_dec_staged(wn)) {
#pragma unroll
        for (int k = 0; k < G::RPN; ++k) {
            const int i = tid + k * G::NTHR;
            if (i < wn * IKF_NREL) rp[k] = rel[(size_t)(wlo + i / IKF_NREL) * IKF_NREL + i % IKF_NREL];
        }
    }
}


// arguments of ikf_attn_dec_ml8_kernel: the former kernel parameters, in order
struct ikf_attn_dec_ml8_args {
    const float * __restrict__ q;
    const float * __restrict__ r;
    const float * __restrict__ rel_bias;
    const uint8_t * __restrict__ kc;
    const uint8_t * __restrict__ vc;
    const uint8_t * __restrict__ lut_k;
    const uint8_t * __restrict__ lut_v;
    const int32_t * __restrict__ pos;
    float * __restrict__ ws_acc;
    float * __restrict__ ws_ml;
    int T;
    int cap;
    int is_swa;
    int window;
    int extent;
    int n_head;
    int kps;
    float scale;
    const int32_t * __restrict__ ms;
    int k_lo;     // KV spill (full layers): first key considered; 0 = today
    int k_hi;     // KV spill (full layers): one past last key; <= 0 = unbounded
};

// LDS of one virtual block of ikf_attn_dec_ml8_kernel (the former __shared__ arrays)
template <int TT, int SC, int NKV = 8, int HPB = 2>
struct ikf_attn_dec_ml8_lds {
    __align__(16) float sQ[(NKV * 3 * TT)][IKF_DEC_QLD];
    float sR[(NKV * 3 * TT)][IKF_NREL];
    __align__(16) uint8_t sKr[IKF_DEC_KT * ikf_ml8_row<NKV, SC, HPB>::ROW];
    __align__(16) uint8_t sVr[IKF_DEC_KT * ikf_ml8_row<NKV, SC, HPB>::ROW];
    float sS[(NKV * 3 * TT)][IKF_DEC_KT];
    float sC[(NKV * 3 * TT)];
    float sRel[IKF_DEC_RELW][IKF_NREL];
    float sLut[2][16];
};

// body of ikf_attn_dec_ml8_kernel<TT, SC> (native block: 32 * NKV threads = NKV waves; 256 for NKV = 8)
// SKIPFIT (TT = 1, multi-sequence table): tokens of a segment with GQA * len <= 16 * SKIPNT are left to the segment WMMA
// kernel (ikf_attn_seg_wmma_nkv_kernel, NT = SKIPNT tiles per kv head; SKIPNT = 1 is the 16-row kernel)
template <int TT, int SC, bool SKIPFIT = false, int NKV = 8, int HPB = 2, int SKIPNT = 1>
__device__ __forceinline__ void ikf_attn_dec_ml8_body(const ikf_attn_dec_ml8_args & ar, const rfp_vb & vb, ikf_attn_dec_ml8_lds<TT, SC, NKV, HPB> & lds) {
    const float * __restrict__ q = ar.q;
    const float * __restrict__ r = ar.r;
    const float * __restrict__ rel_bias = ar.rel_bias;
    const uint8_t * __restrict__ kc = ar.kc;
    const uint8_t * __restrict__ vc = ar.vc;
    const uint8_t * __restrict__ lut_k = ar.lut_k;
    const uint8_t * __restrict__ lut_v = ar.lut_v;
    const int32_t * __restrict__ pos = ar.pos;
    float * __restrict__ ws_acc = ar.ws_acc;
    float * __restrict__ ws_ml = ar.ws_ml;
    int T = ar.T;
    int cap = ar.cap;
    int is_swa = ar.is_swa;
    int window = ar.window;
    int extent = ar.extent;
    int n_head = ar.n_head;
    int kps = ar.kps;
    float scale = ar.scale;
    const int32_t * __restrict__ ms = ar.ms;
    using G  = ikf_ml8_geo<NKV, SC, 1, HPB>;
    using W  = typename G::W;
    constexpr int NTHR = G::NTHR;              // 32 * NKV: one wave per kv head
    constexpr int ROWN = ikf_ml8_row<NKV, SC, HPB>::ROW;
    constexpr int NR = 3 * TT;                 // query rows per kv head
    constexpr int R  = NKV * NR;               // query rows per block (NKV kv heads x NR)
    constexpr int KT = IKF_DEC_KT;
    static_assert(KT * 2 * NKV == NTHR, "QK phase: one (key, kv head, dim half) item per thread");
    using L  = ikf_ml8_hd<SC, HPB>;

    const int s    = vb.x;               // key split
    const int t0   = vb.y * TT;          // first token of this tile
    const int tid  = threadIdx.x;
    const int lane = tid & 31, wv = tid >> 5;  // wv = kv head g in the PV phase
    if (SKIPFIT && ms && ms[2 * IKF_MS_T + t0] * IKF_GQA <= 16 * SKIPNT) return;   // whole block-uniform: no barrier yet
    if (ms) {   // sequence of the tile (multi-sequence batches launch TT = 1)
        const size_t off = (size_t) ms[t0] * cap * ROWN;
        kc += off;
        vc += off;
    }

    // per-token positions and the device-derived key range of the tile
    int ptv[TT], lov[TT];
    int lo_all = 0x7fffffff, hi_all = -1, ptmin = 0x7fffffff, ptmax = -1;
#pragma unroll
    for (int tt = 0; tt < TT; ++tt) {
        const int t = t0 + tt;
        const int p = t < T ? pos[t] : -1;
        ptv[tt] = p;
        lov[tt] = (t < T && is_swa) ? max(0, p - window + 1) : 0;
        if (t < T) {
            lo_all = min(lo_all, lov[tt]);
            hi_all = max(hi_all, p);
            ptmin  = min(ptmin, p);
            ptmax  = max(ptmax, p);
        }
    }
    // KV spill: full layers keep keys k_lo .. k_hi - 1 (k_lo = 0, k_hi <= 0: unchanged)
    const int kbeg   = !is_swa && ar.k_lo > 0 ? max(lo_all, ar.k_lo) : lo_all;
    // IKF_ATT_LIVEPLAN: host kps, or the live plan when it halves it. A spill range (k_lo > 0) plans over its live keys
    // kbeg .. hi_all (the splits start at kbeg); every other call keeps n = hi_all + 1 (unchanged)
    kps = ikf_kps_resolve(kps, !is_swa && ar.k_lo > 0 ? max(1, hi_all + 1 - kbeg) : hi_all + 1);
    const int kstart = kbeg + s * kps;
    const int kend   = min(min(hi_all + 1, !is_swa && ar.k_hi > 0 ? ar.k_hi : 0x7fffffff), kstart + kps);

    for (int i = tid; i < R * IKF_HD; i += NTHR) {
        const int row = i / IKF_HD, d = i % IKF_HD;
        const int gg = row / NR, j = row % NR, t = t0 + j / 3, h = gg * IKF_GQA + j % 3;
        lds.sQ[row][d] = t < T ? q[((size_t)t * n_head + h) * IKF_HD + d] : 0.0f;
    }
    for (int i = tid; i < R * IKF_NREL; i += NTHR) {
        const int row = i / IKF_NREL, rr = i % IKF_NREL;
        const int gg = row / NR, j = row % NR, t = t0 + j / 3, h = gg * IKF_GQA + j % 3;
        lds.sR[row][rr] = t < T ? r[((size_t)t * n_head + h) * IKF_NREL + rr] : 0.0f;
    }
    if (tid < 32) lds.sLut[tid >> 4][tid & 15] = ika_e4m3_f32((tid < 16 ? lut_k : lut_v)[tid & 15]);

    float m_reg = -INFINITY, l_reg = 0.0f;     // softmax state of row tid (tid < R)
    float acc[NR][4];
#pragma unroll
    for (int j = 0; j < NR; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.0f;

    W pf[G::NU];
    float relpf[G::RPN];
    int wlo_pf = 0, wn_pf = 0;
    if (kstart < kend) {
        ikf_dec_issue<G>(kc, vc, is_swa ? cap : 0, kstart, kend, tid, pf);
        ikf_dec_win(kstart, ptmin, ptmax, extent, wlo_pf, wn_pf);
        ikf_dec_relload<G>(rel_bias, wlo_pf, wn_pf, tid, relpf);
    }
    __syncthreads();   // sQ, sR, sLut

    for (int p0 = kstart; p0 < kend; p0 += KT) {
        // (a) current tile -> LDS (raw rows, bias window)
        ikf_dec_store<G>(lds.sKr, lds.sVr, pf, tid);
        const int wlo_s = wlo_pf, wn_s = wn_pf;
        const bool staged = ikf_dec_staged(wn_s);
        if (staged) {
#pragma unroll
            for (int k = 0; k < G::RPN; ++k) {
                const int i = tid + k * NTHR;
                if (i < wn_s * IKF_NREL) lds.sRel[i / IKF_NREL][i % IKF_NREL] = relpf[k];
            }
        }
        __syncthreads();

        // (b) prefetch the next tile into registers (in flight during (c)-(e))
        const int p1 = p0 + KT;
        if (p1 < kend) {
            ikf_dec_issue<G>(kc, vc, is_swa ? cap : 0, p1, kend, tid, pf);
            ikf_dec_win(p1, ptmin, ptmax, extent, wlo_pf, wn_pf);
            ikf_dec_relload<G>(rel_bias, wlo_pf, wn_pf, tid, relpf);
        }

        // (c) QK: thread = (key k, kv head gg, dim half); 2 * NKV threads per key
        {
            const int k = tid / (2 * NKV), gg = (tid >> 1) % NKV, half = tid & 1;
            const uint8_t * blk = lds.sKr + k * ROWN + L::base(gg);
            const float fK = ikf_ml8_scale_b(blk + L::scl(gg));
            const uint8_t * qs = blk + L::idx(gg);
            const uint8_t * sg = blk + L::sgn(gg);
            float part[NR];
#pragma unroll
            for (int j = 0; j < NR; ++j) part[j] = 0.0f;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int cc = half * 8 + c;               // chunk of 8 dims within the head
                const uint32_t sgb = sg[cc];
                const uint8_t * qb = qs + cc * 4;
                float v[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const uint32_t b = qb[e >> 1];
                    const int nib = (e & 1) ? (int)(b >> 4) : (int)(b & 0xF);
                    v[e] = ikf_xsign(lds.sLut[0][nib], (sgb >> e) & 1u);
                }
#pragma unroll
                for (int j = 0; j < NR; ++j) {
                    const float4 a  = *(const float4 *)&lds.sQ[gg * NR + j][cc * 8];
                    const float4 b4 = *(const float4 *)&lds.sQ[gg * NR + j][cc * 8 + 4];
                    part[j] += v[0] * a.x + v[1] * a.y + v[2] * a.z + v[3] * a.w
                             + v[4] * b4.x + v[5] * b4.y + v[6] * b4.z + v[7] * b4.w;
                }
            }
#pragma unroll
            for (int j = 0; j < NR; ++j) {
                part[j] *= fK;
                part[j] += __shfl_xor(part[j], 1);         // both halves now hold the full dot
            }
            if (half == 0) {
#pragma unroll
                for (int j = 0; j < NR; ++j) {
                    const int row = gg * NR + j, tt = j / 3;
                    const int p   = p0 + k;
                    const int pt  = ptv[tt];
                    float x = -INFINITY;
                    if (p < kend && p >= lov[tt] && p <= pt) {
                        const int dd = pt - p;                 // >= 0
                        float b = 0.0f;
                        if (dd < extent) {
                            if (staged) {
                                const float * rb = &lds.sRel[dd - wlo_s][0];
#pragma unroll
                                for (int rr = 0; rr < IKF_NREL; ++rr) b += lds.sR[row][rr] * rb[rr];
                            } else {
                                const float * rb = rel_bias + (size_t)dd * IKF_NREL;
#pragma unroll
                                for (int rr = 0; rr < IKF_NREL; ++rr) b += lds.sR[row][rr] * rb[rr];
                            }
                        }
                        x = scale * part[j] + b;               // bias is NOT scaled (see header semantics)
                    }
                    lds.sS[row][k] = x;
                }
            }
        }
        __syncthreads();

        // (d) online softmax, thread = row
        if (tid < R) {
            float mt = -INFINITY;
#pragma unroll
            for (int k = 0; k < KT; ++k) mt = fmaxf(mt, lds.sS[tid][k]);
            const float mn = fmaxf(m_reg, mt);
            if (mn == -INFINITY) {
#pragma unroll
                for (int k = 0; k < KT; ++k) lds.sS[tid][k] = 0.0f;
                lds.sC[tid] = 1.0f;
            } else {
                const float corr = expf(m_reg - mn);           // 0 when m_reg == -inf
                float sum = 0.0f;
#pragma unroll
                for (int k = 0; k < KT; ++k) {
                    const float pv = expf(lds.sS[tid][k] - mn);    // 0 for masked keys
                    lds.sS[tid][k] = pv;
                    sum += pv;
                }
                l_reg = l_reg * corr + sum;
                m_reg = mn;
                lds.sC[tid] = corr;
            }
        }
        __syncthreads();

        // (e) PV: wave = kv head g, lane = dims 4*lane .. 4*lane+3
        {
            const int gg = wv;
#pragma unroll
            for (int j = 0; j < NR; ++j) {
                const float c = lds.sC[gg * NR + j];
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[j][i] *= c;
            }
#pragma unroll 4
            for (int k = 0; k < KT; ++k) {
                const uint8_t * blk = lds.sVr + k * ROWN + L::base(gg);
                const float fV = ikf_ml8_scale_b(blk + L::scl(gg));
                const uint8_t * qb = blk + L::idx(gg) + 2 * lane;   // dims 4*lane .. +3: bytes 2*lane, 2*lane+1
                const uint32_t b0 = qb[0], b1 = qb[1];
                const uint32_t sb = (uint32_t)blk[L::sgn(gg) + (lane >> 1)] >> ((lane & 1) * 4);
                const float v0 = ikf_xsign(lds.sLut[1][b0 & 0xF], (sb >> 0) & 1u);
                const float v1 = ikf_xsign(lds.sLut[1][b0 >> 4],  (sb >> 1) & 1u);
                const float v2 = ikf_xsign(lds.sLut[1][b1 & 0xF], (sb >> 2) & 1u);
                const float v3 = ikf_xsign(lds.sLut[1][b1 >> 4],  (sb >> 3) & 1u);
#pragma unroll
                for (int j = 0; j < NR; ++j) {
                    const float pk = lds.sS[gg * NR + j][k] * fV;
                    acc[j][0] += pk * v0;
                    acc[j][1] += pk * v1;
                    acc[j][2] += pk * v2;
                    acc[j][3] += pk * v3;
                }
            }
        }
        __syncthreads();
    }

    // partials: ml per row (thread = row), acc per row (lane = 4 dims)
    if (tid < R) {
        const int gg = tid / NR, j = tid % NR, t = t0 + j / 3, h = gg * IKF_GQA + j % 3;
        if (t < T) {
            const size_t idx = ((size_t)s * T + t) * n_head + h;
            ws_ml[idx * 2 + 0] = m_reg;
            ws_ml[idx * 2 + 1] = l_reg;
        }
    }
#pragma unroll
    for (int j = 0; j < NR; ++j) {
        const int gg = wv, t = t0 + j / 3, h = gg * IKF_GQA + j % 3;
        if (t < T) {
            const size_t idx = ((size_t)s * T + t) * n_head + h;
            *(float4 *)&ws_acc[idx * IKF_HD + lane * 4] = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
        }
    }
}

// W18: T = 1 ml8_4 decode, bandwidth redesign (ikf_attn_dec1_v2). Layout SC = 2 only (164-B blocks, 656-B rows).
// Selected by IKF_ATT_T1_V2=1 (default off); the W10 kernel ikf_attn_dec_ml8_kernel<1, SC> is unchanged.
//
// Grid (nsplit), block 256 = 8 waves. Wave g = kv head g and owns its 3 GQA q heads. Keys in tiles of 32.
//  - Load: a tile is K rows and V rows, 656 B each, read as 16-byte vectors (every row is 41 vectors, all 8 heads
//    together, so each byte is read once and every warp access is contiguous). Vectors are prefetched into registers
//    one tile ahead and stored to LDS with dword stores into a padded row of 165 dwords (odd stride: conflict-free
//    lane-per-key reads).
//  - QK: lane = key. Lane reads its key's head-g data from LDS: fp16 scale (dword 41b, half hh), 16 index dwords
//    (41b+1+16hh+c, nibble i of dword c = element 8c+i), 4 sign dwords (41b+33+4hh+s, bit i of dword s = element 32s+i).
//    Dequant through a 16-entry f32 LUT in LDS (conflict-free: 16 consecutive dwords). q is read from LDS (broadcast).
//  - Softmax: the tile max is a wave reduction per q head (5 xor shuffles); running m is wave-uniform, the running l
//    stays per lane and is wave-summed once at the end. p is written to a wave-private LDS slot.
//  - PV: lane = output dims 4*lane .. 4*lane+3 of head g, loop over the tile keys (p * fV from LDS broadcast; V
//    dequant as in QK). acc in registers (3 heads x 4 dims).
//  - Barriers: 3 per tile (raw-tile reuse, raw-tile visible, sP visible). Prefetch depth 1 tile = 32 keys x 1312 B
//    = 42 KB in flight per block.
// Bias: B = r . rel_bias[dd] for dd = pos - key < extent, per lane (only the last extent keys take the branch).
// Partials ws layout, split plan and combine are the shared ones (T = 1: ws index = s * n_head + h).
// LDS 60.3 KB (static limit 64 KB). Registers ~100 (11 uint4 prefetch).
// Semantics identical to ikf_attn_dec_ml8_kernel<1, 2>: x = scale * q.k + B (B unscaled), sink/gate in combine.
// ---------------------------------------------------------------------------------------------------------------
#define IKF_V2_THREADS 256
#define IKF_V2_KT      32                 // keys per tile = lanes per wave
#define IKF_V2_LDS     165                // LDS row stride in dwords (660 B; 165 mod 32 = 5, odd)
#define IKF_V2_TILE_DW (IKF_V2_KT * IKF_V2_LDS)          // dword offset of the V tile in sRaw
#define IKF_V2_VPR     41                 // 16-byte vectors per K (or V) row: 656 / 16
#define IKF_V2_ROW     656                // bytes per position per K (or V), SC = 2
#define IKF_V2_NV      11                 // uint4 prefetch slots per thread: ceil(2 * 32 * 41 / 256)
static __device__ __forceinline__ float ikf_h16_f32(uint32_t bits) {
    const uint16_t sb = (uint16_t) bits;
    __half hs;
    __builtin_memcpy(&hs, &sb, sizeof(uint16_t));
    return __half2float(hs);
}

// global -> registers: tile of keys [p0, p0 + 32) clipped to kend. Slot 'i' of thread 'tid' is vector u = tid + 256 i of
// the tile (u < 2624): which = u / 1312 (0 K, 1 V), row = (u % 1312) / 41, w = u % 41 (bytes 16w .. 16w+15 of the row).
static __device__ __forceinline__ void ikf_v2_load(const uint8_t * __restrict__ kc, const uint8_t * __restrict__ vc,
                                                   int cap, int p0, int kend, int tid, uint4 (&pf)[IKF_V2_NV]) {
    const int ps = p0 % cap;                       // ring slot of the tile's first key (rows: slot + row, wrapped)
#pragma unroll
    for (int i = 0; i < IKF_V2_NV; ++i) {
        const int u = tid + i * IKF_V2_THREADS;
        pf[i] = make_uint4(0u, 0u, 0u, 0u);
        if (u < 2 * IKF_V2_KT * IKF_V2_VPR) {
            const int which = u / (IKF_V2_KT * IKF_V2_VPR);
            const int rem   = u - which * (IKF_V2_KT * IKF_V2_VPR);
            const int row   = rem / IKF_V2_VPR;
            const int w     = rem - row * IKF_V2_VPR;
            if (p0 + row < kend) {
                int slot = ps + row;
                if (slot >= cap) slot -= cap;
                const uint8_t * base = which ? vc : kc;
                pf[i] = *(const uint4 *)(base + (size_t)slot * IKF_V2_ROW + (size_t)w * 16);
            }
        }
    }
}
// registers -> LDS (same u -> (which, row, w) mapping; 4 dword stores per vector)
static __device__ __forceinline__ void ikf_v2_store(uint32_t * sraw, const uint4 (&pf)[IKF_V2_NV], int tid) {
#pragma unroll
    for (int i = 0; i < IKF_V2_NV; ++i) {
        const int u = tid + i * IKF_V2_THREADS;
        if (u < 2 * IKF_V2_KT * IKF_V2_VPR) {
            const int which = u / (IKF_V2_KT * IKF_V2_VPR);
            const int rem   = u - which * (IKF_V2_KT * IKF_V2_VPR);
            const int row   = rem / IKF_V2_VPR;
            const int w     = rem - row * IKF_V2_VPR;
            uint32_t * d = sraw + which * IKF_V2_TILE_DW + row * IKF_V2_LDS + 4 * w;
            d[0] = pf[i].x; d[1] = pf[i].y; d[2] = pf[i].z; d[3] = pf[i].w;
        }
    }
}
// grid (nsplit), block IKF_V2_THREADS. T = 1 only; n_head must be 24 (8 kv heads x 3), checked by the host.

// arguments of ikf_attn_dec1_v2: the former kernel parameters, in order
struct ikf_attn_dec1_v2_args {
    const float * __restrict__ q;
    const float * __restrict__ r;
    const float * __restrict__ rel_bias;
    const uint8_t * __restrict__ kc;
    const uint8_t * __restrict__ vc;
    const uint8_t * __restrict__ lut_k;
    const uint8_t * __restrict__ lut_v;
    const int32_t * __restrict__ pos;
    float * __restrict__ ws_acc;
    float * __restrict__ ws_ml;
    int cap;
    int is_swa;
    int window;
    int extent;
    int n_head;
    int kps;
    float scale;
    const int32_t * __restrict__ ms;
};

// LDS of one virtual block of ikf_attn_dec1_v2 (the former __shared__ arrays)
struct ikf_attn_dec1_v2_lds {
    __align__(16) uint32_t sRaw[2 * IKF_V2_TILE_DW];   // K tile dwords [0, 5280), V tile [5280, 10560)
    __align__(16) float sQ[8 * 3 * IKF_HD];            // q, row = query head h = 3g + j
    float sR[8 * 3 * IKF_NREL];                        // r, row = h
    __align__(16) float sP[8 * IKF_V2_KT * 4];         // p per (head g, key k, j) (4th slot unused)
    float sLutK[16], sLutV[16];
};

// body of ikf_attn_dec1_v2 (native block: 256 threads, IKF_V2_THREADS = RFP_NT)
__device__ __forceinline__ void ikf_attn_dec1_v2_body(const ikf_attn_dec1_v2_args & ar, const rfp_vb & vb, ikf_attn_dec1_v2_lds & lds) {
    const float * __restrict__ q = ar.q;
    const float * __restrict__ r = ar.r;
    const float * __restrict__ rel_bias = ar.rel_bias;
    const uint8_t * __restrict__ kc = ar.kc;
    const uint8_t * __restrict__ vc = ar.vc;
    const uint8_t * __restrict__ lut_k = ar.lut_k;
    const uint8_t * __restrict__ lut_v = ar.lut_v;
    const int32_t * __restrict__ pos = ar.pos;
    float * __restrict__ ws_acc = ar.ws_acc;
    float * __restrict__ ws_ml = ar.ws_ml;
    int cap = ar.cap;
    int is_swa = ar.is_swa;
    int window = ar.window;
    int extent = ar.extent;
    int n_head = ar.n_head;
    int kps = ar.kps;
    float scale = ar.scale;
    const int32_t * __restrict__ ms = ar.ms;

    const int s    = vb.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31, g = tid >> 5;        // g = kv head of this wave
    if (ms) {
        const size_t off = (size_t) ms[0] * cap * IKF_V2_ROW;
        kc += off;
        vc += off;
    }
    const int b = g >> 1, hh = g & 1;               // ml8 block and head half of kv head g
    const int pt   = pos[0];
    const int lo   = is_swa ? max(0, pt - window + 1) : 0;
    const int kstart = lo + s * kps;
    const int kend   = min(pt + 1, kstart + kps);
    const int ntiles = kend > kstart ? (kend - kstart + IKF_V2_KT - 1) / IKF_V2_KT : 0;

    // LDS constants (q, r, LUTs) and the first tile in flight
    for (int i = tid; i < 8 * 3 * IKF_HD; i += IKF_V2_THREADS) lds.sQ[i] = q[i];
    for (int i = tid; i < 8 * 3 * IKF_NREL; i += IKF_V2_THREADS) lds.sR[i] = r[i];
    if (tid < 16) {
        lds.sLutK[tid] = ika_e4m3_f32(lut_k[tid]);
        lds.sLutV[tid] = ika_e4m3_f32(lut_v[tid]);
    }
    uint4 pf[IKF_V2_NV];
    if (ntiles > 0) ikf_v2_load(kc, vc, cap, kstart, kend, tid, pf);

    float m[3] = {-INFINITY, -INFINITY, -INFINITY};
    float l[3] = {0.0f, 0.0f, 0.0f};
    float acc[3][4];
#pragma unroll
    for (int j = 0; j < 3; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.0f;

    for (int ti = 0; ti < ntiles; ++ti) {
        const int p0 = kstart + ti * IKF_V2_KT;
        const int nk = min(IKF_V2_KT, kend - p0);

        __syncthreads();                               // (1) previous tile's PV done; sQ/sR/LUT visible (ti = 0)
        ikf_v2_store(lds.sRaw, pf, tid);                   // tile ti -> LDS
        if (ti + 1 < ntiles) ikf_v2_load(kc, vc, cap, p0 + IKF_V2_KT, kend, tid, pf);   // tile ti+1 in flight
        __syncthreads();                               // (2) raw tile visible

        // (3) QK: lane = key k = lane of this tile
        float sc[3] = {-INFINITY, -INFINITY, -INFINITY};
        if (lane < nk) {
            const uint32_t * kr = lds.sRaw + lane * IKF_V2_LDS;
            const uint32_t sdw  = kr[41 * b];
            const float    fK   = ikf_h16_f32(hh ? (sdw >> 16) : (sdw & 0xffffu));
            const uint32_t * ir = kr + 41 * b + 1 + 16 * hh;
            const uint32_t * sr = kr + 41 * b + 33 + 4 * hh;
            float dot[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                const uint32_t w  = ir[c];                 // elements 8c .. 8c+7 (nibble i = element 8c+i)
                const uint32_t sw = sr[c >> 2];            // sign bit i = element 32*(c>>2) + 8*(c&3) + i
                float v[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    v[i] = lds.sLutK[(w >> (4 * i)) & 0xFu];
                    if ((sw >> (8 * (c & 3) + i)) & 1u) v[i] = -v[i];
                }
#pragma unroll
                for (int j = 0; j < 3; ++j) {
                    const float4 qa = *(const float4 *)&lds.sQ[(3 * g + j) * IKF_HD + 8 * c];
                    const float4 qb = *(const float4 *)&lds.sQ[(3 * g + j) * IKF_HD + 8 * c + 4];
                    dot[j] += v[0] * qa.x + v[1] * qa.y + v[2] * qa.z + v[3] * qa.w
                            + v[4] * qb.x + v[5] * qb.y + v[6] * qb.z + v[7] * qb.w;
                }
            }
#pragma unroll
            for (int j = 0; j < 3; ++j) sc[j] = scale * (dot[j] * fK);     // bias added below, unscaled
            const int p  = p0 + lane;
            const int dd = pt - p;                                        // >= 0 (p < kend <= pt + 1)
            if (dd < extent) {
                const float4 * rb = (const float4 *)(rel_bias + (size_t)dd * IKF_NREL);
                float rv[IKF_NREL];
#pragma unroll
                for (int k4 = 0; k4 < 4; ++k4) {
                    const float4 t4 = rb[k4];
                    rv[4 * k4] = t4.x; rv[4 * k4 + 1] = t4.y; rv[4 * k4 + 2] = t4.z; rv[4 * k4 + 3] = t4.w;
                }
#pragma unroll
                for (int j = 0; j < 3; ++j) {
                    float bb = 0.0f;
#pragma unroll
                    for (int rr = 0; rr < IKF_NREL; ++rr) bb += lds.sR[(3 * g + j) * IKF_NREL + rr] * rv[rr];
                    sc[j] += bb;
                }
            }
        }

        // (4) online softmax per q head; the tile max is wave-uniform after the xor reduction
        float corr[3], pj[3];
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            float mt = sc[j];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor(mt, off));
            const float mn = fmaxf(m[j], mt);
            if (mn == -INFINITY) {
                corr[j] = 1.0f; pj[j] = 0.0f;
            } else {
                corr[j] = expf(m[j] - mn);              // 0 while m[j] == -inf
                pj[j]   = expf(sc[j] - mn);             // 0 for masked lanes (sc = -inf)
            }
            l[j] = l[j] * corr[j] + pj[j];
            m[j] = mn;
        }
        if (lane < nk) {
            float4 * pw = (float4 *)&lds.sP[(g * IKF_V2_KT + lane) * 4];
            *pw = make_float4(pj[0], pj[1], pj[2], 0.0f);
        }
        __syncthreads();                               // (5) sP visible to the wave

        // (6) PV: lane = dims 4*lane .. 4*lane+3 of kv head g; keys of the tile
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[j][i] *= corr[j];
        for (int k = 0; k < nk; ++k) {
            const uint32_t * vr = lds.sRaw + IKF_V2_TILE_DW + k * IKF_V2_LDS;
            const float4 pp = *(const float4 *)&lds.sP[(g * IKF_V2_KT + k) * 4];
            const uint32_t sdv = vr[41 * b];
            const float    fV  = ikf_h16_f32(hh ? (sdv >> 16) : (sdv & 0xffffu));
            // dims 4*lane + i: index nibble i of the 16 bits (lane&1) of dword (lane>>1) of the head's index run
            const uint32_t nb = vr[41 * b + 1 + 16 * hh + (lane >> 1)] >> (16 * (lane & 1));
            // sign bit i = element 4*lane + i = bit 4*(lane&7) + i of dword (lane>>3) of the head's sign run
            const uint32_t sb = vr[41 * b + 33 + 4 * hh + (lane >> 3)] >> (4 * (lane & 7));
            float v0 = lds.sLutV[nb & 0xFu];
            float v1 = lds.sLutV[(nb >> 4) & 0xFu];
            float v2 = lds.sLutV[(nb >> 8) & 0xFu];
            float v3 = lds.sLutV[(nb >> 12) & 0xFu];
            if (sb & 1u) v0 = -v0;
            if (sb & 2u) v1 = -v1;
            if (sb & 4u) v2 = -v2;
            if (sb & 8u) v3 = -v3;
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const float pk = (j == 0 ? pp.x : (j == 1 ? pp.y : pp.z)) * fV;
                acc[j][0] += pk * v0;
                acc[j][1] += pk * v1;
                acc[j][2] += pk * v2;
                acc[j][3] += pk * v3;
            }
        }
        // no barrier here: the next iteration's barrier (1) orders this PV's raw-tile reads before the overwrite
    }

    // partials (T = 1): ws index = s * n_head + h. Empty splits (ntiles = 0) write m = -inf, l = 0, acc = 0.
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        float lt = l[j];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) lt += __shfl_xor(lt, off);
        const int h   = 3 * g + j;
        const int idx = s * n_head + h;
        if (lane == 0) {
            ws_ml[(size_t)idx * 2 + 0] = m[j];
            ws_ml[(size_t)idx * 2 + 1] = lt;
        }
        *(float4 *)&ws_acc[(size_t)idx * IKF_HD + 4 * lane] = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
    }
}

// combine kernel: grid (T*n_head), block IKF_CMB_THREADS (512).
//   M = max(c, max_s m_s); den = exp(c-M) + sum_s w_s l_s; num[d] = sum_s w_s acc_s[d]; w_s = exp(m_s-M) (0 if m_s=-inf)
//   out = num/den * sigmoid(gate). c = sink (raw logit, zero value vector). Thread s<ns holds split s for M and den;
//   the num sum runs over (4 dims per lane = tid&31, 16 split groups = tid>>5) and is reduced through LDS (W16).
// ---------------------------------------------------------------------------------------------------------------

// arguments of ikf_attn_combine_kernel: the former kernel parameters, in order
struct ikf_attn_combine_args {
    const float * __restrict__ ws_acc;
    const float * __restrict__ ws_ml;
    const float * __restrict__ sink;
    const float * __restrict__ gate;
    float * __restrict__ out;
    int T;
    int n_head;
    int ns;
    int skipz = 0;   // 1: splits with zero weight (m = -inf) skip their acc load (IKF_ATT_FUSE)
    const float * __restrict__ x_acc = nullptr;   // KV spill: extra partial, one more split after the ns local ones
    const float * __restrict__ x_ml = nullptr;
};

// LDS of one virtual block of ikf_attn_combine_kernel (the former __shared__ arrays)
struct ikf_attn_combine_lds {
    float sW[IKF_DEC1_MAX_NS];
    float sRed[IKF_CMB_THREADS / 32];
    __align__(16) float sNum[16][IKF_HD];
};

// body of ikf_attn_combine_kernel (native block: 512 threads, IKF_CMB_THREADS); see ikf_attn_combine_body256
__device__ __forceinline__ void ikf_attn_combine_body(const ikf_attn_combine_args & ar, const rfp_vb & vb, ikf_attn_combine_lds & lds) {
    const float * __restrict__ ws_acc = ar.ws_acc;
    const float * __restrict__ ws_ml = ar.ws_ml;
    const float * __restrict__ sink = ar.sink;
    const float * __restrict__ gate = ar.gate;
    float * __restrict__ out = ar.out;
    int T = ar.T;
    int n_head = ar.n_head;
    int ns = ar.ns;
    const int skipz = ar.skipz;
    const float * __restrict__ x_acc = ar.x_acc;
    const float * __restrict__ x_ml = ar.x_ml;
    const int hx  = x_acc != nullptr ? 1 : 0;   // KV spill: the extra partial is split index ns
    const int nse = ns + hx;
    const int b    = vb.x;
    const int t    = b / n_head, h = b % n_head;
    const int tid  = threadIdx.x, lane = tid & 31, wv = tid >> 5;
    const float c  = sink[(size_t)t * n_head + h];

    float m = -INFINITY, l = 0.0f;
    if (tid < ns) {
        const size_t idx = ((size_t)tid * T + t) * n_head + h;
        m = ws_ml[idx * 2];
        l = ws_ml[idx * 2 + 1];
    } else if (hx && tid == ns) {
        m = x_ml[((size_t)t * n_head + h) * 2];
        l = x_ml[((size_t)t * n_head + h) * 2 + 1];
    }
    float mx = fmaxf(m, c);
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off));
    if (lane == 0) lds.sRed[wv] = mx;
    __syncthreads();
    float M = c;
    for (int w = 0; w < IKF_CMB_THREADS / 32; ++w) M = fmaxf(M, lds.sRed[w]);

    float wt = 0.0f;
    if (tid < nse) {
        wt = (m == -INFINITY) ? 0.0f : expf(m - M);
        lds.sW[tid] = wt;
    }
    float dl = l * wt;
    for (int off = 16; off > 0; off >>= 1) dl += __shfl_xor(dl, off);
    __syncthreads();                       // all reads of sRed (max) are done
    if (lane == 0) lds.sRed[wv] = dl;
    __syncthreads();
    float den = expf(c - M);
    for (int w = 0; w < IKF_CMB_THREADS / 32; ++w) den += lds.sRed[w];

    // W16: lane d4 owns dims 4*d4..4*d4+3 (float4 loads), 16 split groups of 32 lanes. ns = 256 -> 16 loads per thread.
    const int d4 = tid & 31, grp = tid >> 5;
    float4 num = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 8
    for (int s = grp; s < nse; s += 16) {
        const float w = lds.sW[s];
        if (skipz && w == 0.0f) continue;   // empty split: acc is 0, the term is 0
        const float4 a = s < ns
            ? *(const float4 *)(ws_acc + (((size_t)s * T + t) * n_head + h) * IKF_HD + d4 * 4)
            : *(const float4 *)(x_acc + ((size_t)t * n_head + h) * IKF_HD + d4 * 4);
        num.x += w * a.x; num.y += w * a.y; num.z += w * a.z; num.w += w * a.w;
    }
    *(float4 *)&lds.sNum[grp][d4 * 4] = num;
    __syncthreads();
    if (tid < IKF_HD) {
        const size_t o = ((size_t)t * n_head + h) * IKF_HD + tid;
        float nn = 0.0f;
#pragma unroll
        for (int g = 0; g < 16; ++g) nn += lds.sNum[g][tid];
        const float sg = 1.0f / (1.0f + expf(-gate[o]));
        out[o] = nn / den * sg;
    }
}

// body of ikf_attn_combine_kernel for a 256-thread block (RFP_NT). Physical thread tid does the work of virtual threads
// tid (warp tid >> 5) and tid + 256 (warp 8 + (tid >> 5)), same lane. Every reduction keeps the 512-thread tree and order
// (same warp butterflies, same sRed[16] sums, same per-group num loops), so the result is bit-identical to
// ikf_attn_combine_body. Requires blockDim.x == 256 and wave32.
__device__ __forceinline__ void ikf_attn_combine_body256(const ikf_attn_combine_args & ar, const rfp_vb & vb, ikf_attn_combine_lds & lds) {
    const float * __restrict__ ws_acc = ar.ws_acc;
    const float * __restrict__ ws_ml  = ar.ws_ml;
    const float * __restrict__ sink   = ar.sink;
    const float * __restrict__ gate   = ar.gate;
    float * __restrict__ out          = ar.out;
    const int T = ar.T, n_head = ar.n_head, ns = ar.ns;

    const int b    = vb.x;
    const int t    = b / n_head, h = b % n_head;
    const int tid  = threadIdx.x, lane = tid & 31, wv = tid >> 5;   // virtual thread tid
    const int v1  = tid + 256, wv1 = wv + 8;                        // virtual thread tid + 256 and its warp
    const float c  = sink[(size_t)t * n_head + h];

    float m0 = -INFINITY, l0 = 0.0f, m1 = -INFINITY, l1 = 0.0f;
    if (tid < ns) {
        const size_t idx = ((size_t)tid * T + t) * n_head + h;
        m0 = ws_ml[idx * 2];
        l0 = ws_ml[idx * 2 + 1];
    }
    if (v1 < ns) {
        const size_t idx = ((size_t)v1 * T + t) * n_head + h;
        m1 = ws_ml[idx * 2];
        l1 = ws_ml[idx * 2 + 1];
    }
    float mx0 = fmaxf(m0, c);
    float mx1 = fmaxf(m1, c);
    for (int off = 16; off > 0; off >>= 1) mx0 = fmaxf(mx0, __shfl_xor(mx0, off));
    for (int off = 16; off > 0; off >>= 1) mx1 = fmaxf(mx1, __shfl_xor(mx1, off));
    if (lane == 0) { lds.sRed[wv] = mx0; lds.sRed[wv1] = mx1; }
    __syncthreads();
    float M = c;
    for (int w = 0; w < IKF_CMB_THREADS / 32; ++w) M = fmaxf(M, lds.sRed[w]);

    float wt0 = 0.0f, wt1 = 0.0f;
    if (tid < ns) {
        wt0 = (m0 == -INFINITY) ? 0.0f : expf(m0 - M);
        lds.sW[tid] = wt0;
    }
    if (v1 < ns) {
        wt1 = (m1 == -INFINITY) ? 0.0f : expf(m1 - M);
        lds.sW[v1] = wt1;
    }
    float dl0 = l0 * wt0;
    float dl1 = l1 * wt1;
    for (int off = 16; off > 0; off >>= 1) dl0 += __shfl_xor(dl0, off);
    for (int off = 16; off > 0; off >>= 1) dl1 += __shfl_xor(dl1, off);
    __syncthreads();                       // all reads of sRed (max) are done
    if (lane == 0) { lds.sRed[wv] = dl0; lds.sRed[wv1] = dl1; }
    __syncthreads();
    float den = expf(c - M);
    for (int w = 0; w < IKF_CMB_THREADS / 32; ++w) den += lds.sRed[w];

    // lane d4 owns dims 4*d4..4*d4+3; virtual group grp = wv (thread tid) and wv1 (thread tid + 256)
    const int d4 = lane;
    float4 num0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 num1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 8
    for (int s = wv; s < ns; s += 16) {
        const size_t idx = ((size_t)s * T + t) * n_head + h;
        const float w = lds.sW[s];
        const float4 a = *(const float4 *)(ws_acc + idx * IKF_HD + d4 * 4);
        num0.x += w * a.x; num0.y += w * a.y; num0.z += w * a.z; num0.w += w * a.w;
    }
#pragma unroll 8
    for (int s = wv1; s < ns; s += 16) {
        const size_t idx = ((size_t)s * T + t) * n_head + h;
        const float w = lds.sW[s];
        const float4 a = *(const float4 *)(ws_acc + idx * IKF_HD + d4 * 4);
        num1.x += w * a.x; num1.y += w * a.y; num1.z += w * a.z; num1.w += w * a.w;
    }
    *(float4 *)&lds.sNum[wv][d4 * 4] = num0;
    *(float4 *)&lds.sNum[wv1][d4 * 4] = num1;
    __syncthreads();
    if (tid < IKF_HD) {
        const size_t o = ((size_t)t * n_head + h) * IKF_HD + tid;
        float nn = 0.0f;
#pragma unroll
        for (int g = 0; g < 16; ++g) nn += lds.sNum[g][tid];
        const float sg = 1.0f / (1.0f + expf(-gate[o]));
        out[o] = nn / den * sg;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// combine for T > 16 (prefill, W14). One wave per (token, head), IKF_CMBP_WAVES waves per block, lane = 4 consecutive
// dims (IKF_HD = 128). Same math as ikf_attn_combine_kernel (float reordering only): M = max(c, m_s), den = exp(c-M) +
// sum_s l_s exp(m_s-M), num = sum_s exp(m_s-M) acc_s, out = num / den * sigmoid(gate). The old kernel ran a serial
// split loop per block (latency-bound at T*n_head blocks); here the split loop is 4-wide with independent float4 loads
// in flight and the m/l reads are wave-uniform broadcasts. No LDS, no barriers.
// ---------------------------------------------------------------------------------------------------------------

// arguments of ikf_attn_combine_pf_kernel: the former kernel parameters, in order
struct ikf_attn_combine_pf_args {
    const float * __restrict__ ws_acc;
    const float * __restrict__ ws_ml;
    const float * __restrict__ sink;
    const float * __restrict__ gate;
    float * __restrict__ out;
    int T;
    int n_head;
    int ns;
    const float * __restrict__ x_acc = nullptr;   // KV spill: extra partial (see ikf_attn_combine_args)
    const float * __restrict__ x_ml = nullptr;
};

struct ikf_attn_combine_pf_lds {};   // no LDS: wave-per-item kernel, no barriers

// body of ikf_attn_combine_pf_kernel (native block: IKF_CMBP_WAVES * 32 = 128 threads, one wave per (token, head))
__device__ __forceinline__ void ikf_attn_combine_pf_body(const ikf_attn_combine_pf_args & ar, const rfp_vb & vb, ikf_attn_combine_pf_lds & lds) {
    const float * __restrict__ ws_acc = ar.ws_acc;
    const float * __restrict__ ws_ml = ar.ws_ml;
    const float * __restrict__ sink = ar.sink;
    const float * __restrict__ gate = ar.gate;
    float * __restrict__ out = ar.out;
    int T = ar.T;
    int n_head = ar.n_head;
    int ns = ar.ns;
    const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5;
    const int b = vb.x * IKF_CMBP_WAVES + wv;
    if (b >= T * n_head) return;
    const int t = b / n_head, h = b - (b / n_head) * n_head;
    const int d0 = 4 * lane;
    const float c = sink[(size_t) t * n_head + h];
    const size_t stride_s = (size_t) T * n_head;                 // split stride in (t,h) units
    const size_t base_th = (size_t) t * n_head + h;
    // KV spill: the extra partial (x_acc, x_ml) is a wave-uniform term added after the local splits
    const bool hx = ar.x_acc != nullptr;
    const float xm = hx ? ar.x_ml[base_th * 2] : -INFINITY;
    const float xl = hx ? ar.x_ml[base_th * 2 + 1] : 0.0f;

    // pass 1: M = max(c, m_s)
    float mx = c;
    for (int s = lane; s < ns; s += 32) {
        mx = fmaxf(mx, ws_ml[(stride_s * s + base_th) * 2]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
    if (hx) mx = fmaxf(mx, xm);
    const float M = mx;

    // pass 2: den = exp(c - M) + sum_s l_s w_s, w_s = exp(m_s - M) (0 if m_s = -inf)
    float dl = 0.0f;
    for (int s = lane; s < ns; s += 32) {
        const size_t idx = (stride_s * s + base_th) * 2;
        const float m = ws_ml[idx], l = ws_ml[idx + 1];
        const float wt = (m == -INFINITY) ? 0.0f : expf(m - M);
        dl += l * wt;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) dl += __shfl_xor(dl, o, 32);
    if (hx) dl += xl * ((xm == -INFINITY) ? 0.0f : expf(xm - M));
    const float den = expf(c - M) + dl;

    // pass 3: num[d] = sum_s w_s acc_s[d], 4 splits in flight
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    int s = 0;
    for (; s + 4 <= ns; s += 4) {
        float4 v[4];
        float wt[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const size_t idx = (stride_s * (s + u) + base_th);
            v[u] = *reinterpret_cast<const float4 *>(ws_acc + idx * IKF_HD + d0);
            const float m = ws_ml[idx * 2];
            wt[u] = (m == -INFINITY) ? 0.0f : expf(m - M);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            acc.x += wt[u] * v[u].x;
            acc.y += wt[u] * v[u].y;
            acc.z += wt[u] * v[u].z;
            acc.w += wt[u] * v[u].w;
        }
    }
    for (; s < ns; ++s) {
        const size_t idx = (stride_s * s + base_th);
        const float m = ws_ml[idx * 2];
        const float wt = (m == -INFINITY) ? 0.0f : expf(m - M);
        const float4 v = *reinterpret_cast<const float4 *>(ws_acc + idx * IKF_HD + d0);
        acc.x += wt * v.x;
        acc.y += wt * v.y;
        acc.z += wt * v.z;
        acc.w += wt * v.w;
    }
    if (hx) {
        const float wx = (xm == -INFINITY) ? 0.0f : expf(xm - M);
        const float4 v = *reinterpret_cast<const float4 *>(ar.x_acc + base_th * IKF_HD + d0);
        acc.x += wx * v.x;
        acc.y += wx * v.y;
        acc.z += wx * v.z;
        acc.w += wx * v.w;
    }

    const size_t o4 = base_th * IKF_HD + d0;
    const float4 g = *reinterpret_cast<const float4 *>(gate + o4);
    float4 r;
    r.x = acc.x / den * (1.0f / (1.0f + expf(-g.x)));
    r.y = acc.y / den * (1.0f / (1.0f + expf(-g.y)));
    r.z = acc.z / den * (1.0f / (1.0f + expf(-g.z)));
    r.w = acc.w / den * (1.0f / (1.0f + expf(-g.w)));
    *reinterpret_cast<float4 *>(out + o4) = r;
}

// ---------------------------------------------------------------------------------------------------------------
// prefill kernel (T > 16): WMMA flash attention. grid (n_head_kv, nsplit, ceil(T/64)), block 384 (12 wave32 waves).
// Block = 64 query tokens x 3 GQA heads = 192 rows; wave w owns rows [16w, 16w+16); lane column qc = lane%16 = row.
// S^T = K . Q^T: D[key][query] has lane = query, so the softmax state stays in the owning lane and the score
// fragment is directly the B operand of O^T = V^T . P^T (no shuffle). Lane layout (gfx12, wave32):
// A[l%16][8*(l/16)+j], B[8*(l/16)+j][l%16], D[8*(l/16)+i][l%16].
// K tile is staged row-major (16-byte A-fragment reads); V tile is staged transposed (sVT[d][key]).
// Q is converted to bf16 once into registers. Bias window for the tile is staged in LDS (sRB) when it fits.
// Partials use the decode ws layout, so the shared combine kernel applies sink and gate.
#define IKF_PF_NQ 8   // k-steps over hd (128 / 16)
typedef short ikf_s8 __attribute__((ext_vector_type(8)));
typedef uint32_t ikf_u32x4 __attribute__((ext_vector_type(4)));
typedef float ikf_f8 __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ uint32_t ika_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);      // round to nearest even
    return u >> 16;
}

static __device__ __forceinline__ ikf_s8 ikf_pack_bf16x8(const float * v) {
    ikf_u32x4 w;
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = ika_f2bf(v[2 * i]) | (ika_f2bf(v[2 * i + 1]) << 16);
    return __builtin_bit_cast(ikf_s8, w);
}

// arguments of ikf_attn_prefill_kernel: the former kernel parameters, in order
struct ikf_attn_prefill_args {
    const float * __restrict__ q;
    const float * __restrict__ r;
    const float * __restrict__ rel_bias;
    const void * __restrict__ kc;
    const void * __restrict__ vc;
    const uint8_t * __restrict__ lut_k;
    const uint8_t * __restrict__ lut_v;
    int ml8;
    const int32_t * __restrict__ pos;
    float * __restrict__ ws_acc;
    float * __restrict__ ws_ml;
    int T;
    int cap;
    int is_swa;
    int window;
    int extent;
    int n_head;
    int kps;
    float scale;
    int k_lo;     // KV spill (full layers): first key considered; 0 = today
    int k_hi;     // KV spill (full layers): one past last key; <= 0 = unbounded
};

// LDS of one virtual block of ikf_attn_prefill_kernel (the former __shared__ arrays)
struct ikf_attn_prefill_lds {
    __align__(16) uint16_t sK[IKF_PF_KT][IKF_PF_KLD];
    __align__(16) uint16_t sVT[IKF_HD][IKF_PF_VLD];
    __align__(16) float sRB[IKF_PF_RBMAX][IKF_NREL];
    float sLut[2][16];
};

// body of ikf_attn_prefill_kernel<SC> (native block: 384 threads, IKF_PF_THREADS = 12 waves)
template <int SC>
__device__ __forceinline__ void ikf_attn_prefill_body(const ikf_attn_prefill_args & ar, const rfp_vb & vb, ikf_attn_prefill_lds & lds) {
    const float * __restrict__ q = ar.q;
    const float * __restrict__ r = ar.r;
    const float * __restrict__ rel_bias = ar.rel_bias;
    const void * __restrict__ kc = ar.kc;
    const void * __restrict__ vc = ar.vc;
    const uint8_t * __restrict__ lut_k = ar.lut_k;
    const uint8_t * __restrict__ lut_v = ar.lut_v;
    int ml8 = ar.ml8;
    const int32_t * __restrict__ pos = ar.pos;
    float * __restrict__ ws_acc = ar.ws_acc;
    float * __restrict__ ws_ml = ar.ws_ml;
    int T = ar.T;
    int cap = ar.cap;
    int is_swa = ar.is_swa;
    int window = ar.window;
    int extent = ar.extent;
    int n_head = ar.n_head;
    int kps = ar.kps;
    float scale = ar.scale;
    using L = ikf_ml8_layout<SC>;

    const int g   = vb.x;
    const int s   = vb.y;
    const int t0  = vb.z * IKF_PF_TQ;
    const int tid = threadIdx.x;
    const int n_kv_head = vb.gx;
    const int nt  = min(IKF_PF_TQ, T - t0);

    int ptmin = 0x7fffffff, ptmax = -1, lo_all = 0x7fffffff;
    for (int tt = 0; tt < nt; ++tt) {
        const int p  = pos[t0 + tt];
        const int lo = is_swa ? max(0, p - window + 1) : 0;
        ptmin = min(ptmin, p);
        ptmax = max(ptmax, p);
        lo_all = min(lo_all, lo);
    }
    // KV spill: full layers keep keys k_lo .. k_hi - 1 (k_lo = 0, k_hi <= 0: unchanged)
    const int kbeg   = !is_swa && ar.k_lo > 0 ? max(lo_all, ar.k_lo) : lo_all;
    const int kstart = kbeg + s * kps;
    const int kend   = min(min(ptmax + 1, !is_swa && ar.k_hi > 0 ? ar.k_hi : 0x7fffffff), kstart + kps);

    const int lane = tid & 31, wv = tid >> 5;
    const int qc   = lane & 15, half = lane >> 4;
    const int R   = wv * 16 + qc;                 // query row of this lane's column
    const int tl  = R / IKF_GQA, hh = R % IKF_GQA;
    const int t   = t0 + tl;
    const bool vt = t < T;
    const int h   = g * IKF_GQA + hh;
    const int pt  = vt ? pos[t] : -1;             // -1: no key is valid for padding rows
    const int lo  = (vt && is_swa) ? max(0, pt - window + 1) : 0;

    float rv[IKF_NREL];
#pragma unroll
    for (int i = 0; i < IKF_NREL; ++i) rv[i] = vt ? r[((size_t)t * n_head + h) * IKF_NREL + i] : 0.0f;

    ikf_s8 qf[IKF_PF_NQ];
#pragma unroll
    for (int kk = 0; kk < IKF_PF_NQ; ++kk) {
        float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (vt) {
            const float * qp = q + ((size_t)t * n_head + h) * IKF_HD + kk * 16 + 8 * half;
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = qp[j];
        }
        qf[kk] = ikf_pack_bf16x8(v);
    }

    float m_run = -INFINITY, l_run = 0.0f;
    ikf_f8 oacc[8];
#pragma unroll
    for (int db = 0; db < 8; ++db)
#pragma unroll
        for (int i = 0; i < 8; ++i) oacc[db][i] = 0.0f;

    if (ml8 && tid < 32) lds.sLut[tid >> 4][tid & 15] = ika_e4m3_f32((tid < 16 ? lut_k : lut_v)[tid & 15]);
    __syncthreads();

    for (int p0 = kstart; p0 < kend; p0 += IKF_PF_KT) {
        // stage K (row-major) and V (transposed) for 64 key slots, bf16 (WMMA operands)
        for (int i = tid; i < IKF_PF_KT * 16; i += IKF_PF_THREADS) {
            const int row = i >> 4, c = i & 15, p = p0 + row;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (ml8) {
                float kf[8], vf[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) { kf[e] = 0.0f; vf[e] = 0.0f; }
                if (p < kend) {
                    const size_t roff = (size_t)(is_swa ? p % cap : p) * (size_t) ((n_kv_head >> 1) * L::BLK);   // n_kv_head-head row
                    ikf_ml8_chunk8<SC>((const uint8_t *)kc + roff, g, c, lds.sLut[0], kf);
                    ikf_ml8_chunk8<SC>((const uint8_t *)vc + roff, g, c, lds.sLut[1], vf);
                }
                uint16_t * ks = (uint16_t *)&kv, * vs = (uint16_t *)&vv;
#pragma unroll
                for (int e = 0; e < 8; ++e) { ks[e] = ikf_to_bf16(kf[e]); vs[e] = ikf_to_bf16(vf[e]); }
            } else if (p < kend) {
                const size_t off = ((size_t)(is_swa ? p % cap : p) * n_kv_head + g) * IKF_HD + c * 8;
                kv = *(const uint4 *)((const uint16_t *)kc + off);
                vv = *(const uint4 *)((const uint16_t *)vc + off);
            }
            *(uint4 *)&lds.sK[row][c * 8] = kv;
            const uint16_t * vs = (const uint16_t *)&vv;
#pragma unroll
            for (int e = 0; e < 8; ++e) lds.sVT[c * 8 + e][row] = vs[e];
        }
        // bias window for this tile: d = pt - p in [dlo, dhi]
        const int dlo   = max(0, ptmin - (p0 + IKF_PF_KT - 1));
        const int dhi   = min(extent - 1, ptmax - p0);
        const int width = dhi - dlo + 1;
        // Block-uniform (W15): width <= 0 iff every valid (row, key) of this tile has d >= extent, i.e. B = 0 for the
        // whole tile. Then the bias FMAs and the sRB staging are skipped (full layers at depth: most tiles).
        const bool need_bias = width > 0;
        const bool stage = need_bias && width <= IKF_PF_RBMAX;
        if (stage) {
            for (int i = tid; i < width * IKF_NREL; i += IKF_PF_THREADS)
                lds.sRB[i / IKF_NREL][i % IKF_NREL] = rel_bias[(size_t)(dlo + i / IKF_NREL) * IKF_NREL + i % IKF_NREL];
        }
        __syncthreads();

        // S^T[key][query] = K . Q^T, 4 key blocks x 8 k-steps
        ikf_f8 sacc[4];
#pragma unroll
        for (int kb = 0; kb < 4; ++kb)
#pragma unroll
            for (int i = 0; i < 8; ++i) sacc[kb][i] = 0.0f;
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
            for (int kk = 0; kk < IKF_PF_NQ; ++kk) {
                const ikf_s8 af = __builtin_bit_cast(ikf_s8, *(const ikf_u32x4 *)&lds.sK[kb * 16 + qc][kk * 16 + 8 * half]);
                sacc[kb] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, qf[kk], sacc[kb]);
            }
        }

        // logits x = scale*q.k + bias; masked -> -inf
        float x[4][8];
        float mloc = -INFINITY;
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int p = p0 + kb * 16 + 8 * half + i;
                float xv = -INFINITY;
                if (p < kend && p >= lo && p <= pt) {
                    xv = scale * sacc[kb][i];
                    const int dd = pt - p;
                    if (need_bias && dd < extent) {
                        const float * rb = stage ? &lds.sRB[dd - dlo][0] : rel_bias + (size_t)dd * IKF_NREL;
                        float b = 0.0f;
#pragma unroll
                        for (int rr = 0; rr < IKF_NREL; ++rr) b += rv[rr] * rb[rr];
                        xv += b;
                    }
                }
                x[kb][i] = xv;
                mloc = fmaxf(mloc, xv);
            }
        }

        // online softmax; the row (query) lives in lanes qc and qc+16
        mloc = fmaxf(mloc, __shfl_xor(mloc, 16));
        const float mnew = fmaxf(m_run, mloc);
        const float corr = (mnew == -INFINITY) ? 1.0f : expf(m_run - mnew);
        float psum = 0.0f;
        float pf[4][8];
#pragma unroll
        for (int kb = 0; kb < 4; ++kb)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                pf[kb][i] = (mnew == -INFINITY) ? 0.0f : expf(x[kb][i] - mnew);
                psum += pf[kb][i];
            }
        l_run = l_run * corr + psum;
        m_run = mnew;
#pragma unroll
        for (int db = 0; db < 8; ++db)
#pragma unroll
            for (int i = 0; i < 8; ++i) oacc[db][i] *= corr;

        // O^T[d][query] += V^T[d][key] . P^T[key][query]
        ikf_s8 pb[4];
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) pb[kb] = ikf_pack_bf16x8(pf[kb]);
#pragma unroll
        for (int db = 0; db < 8; ++db) {
#pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const ikf_s8 af = __builtin_bit_cast(ikf_s8, *(const ikf_u32x4 *)&lds.sVT[db * 16 + qc][kb * 16 + 8 * half]);
                oacc[db] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, pb[kb], oacc[db]);
            }
        }
        __syncthreads();
    }

    const float l_tot = l_run + __shfl_xor(l_run, 16);
    if (vt) {
        const size_t idx = ((size_t)s * T + t) * n_head + h;
        if (half == 0) {
            ws_ml[idx * 2 + 0] = m_run;
            ws_ml[idx * 2 + 1] = l_tot;
        }
#pragma unroll
        for (int db = 0; db < 8; ++db)
#pragma unroll
            for (int i = 0; i < 8; ++i) ws_acc[idx * IKF_HD + db * 16 + 8 * half + i] = oacc[db][i];
    }
}

// ---------------------------------------------------------------------------------------------------------------
// ---------------------------------------------------------------------------------------------------------------
// W12: ml8_4 decode / verify with WMMA (T = 2..16). Grid (nsplit), block 256 * NT threads, NT = ceil(3T/16).
// One block covers one key split for ALL kv heads and ALL T tokens, so every 648-byte K and V row is read once per
// call (the TT=2 kernel above re-read the split once per 2 tokens). Wave w = (nt, g): kv head g, query rows
// j = 16*nt + qc (row = 3*token + q head in the GQA group), one 16x16 WMMA N-tile of rows.
//   S^T[key][row] = K . Q^T   A = K fragment (dequantized in registers from raw LDS rows), B = Q fragment (registers)
//   O^T[dim][row] += V^T . P^T   A = V fragment (dequantized in registers), B = P^T (the S^T accumulator layout)
// Operand layout is the prefill WMMA layout (gfx12 wave32): A[l%16][8*(l/16)+j], B[8*(l/16)+j][l%16], D[8*(l/16)+i][l%16].
// The ml8 values enter the WMMA as exact f16 (sign * LUT[nibble], LUT entries are e4m3 so exact in f16). The per-key
// fp16 block scales are applied in f32: K scale to the score, V scale to P. Q and P are rounded to f16.
// Semantics as ikf_attn_dec_ml8_kernel: score = scale*q.k + B (bias and sink unscaled), causal, SWA lo, slot p % cap.
// Partials use the shared ws layout; the combine kernel applies sink and gate.
// ---------------------------------------------------------------------------------------------------------------
typedef _Float16 ikf_h8 __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ uint16_t ikf_f16_bits(float f) {
    const _Float16 h = (_Float16) f;
    uint16_t b;
    __builtin_memcpy(&b, &h, 2);
    return b;
}
static __device__ __forceinline__ ikf_h8 ikf_w_pack(const float * v) {
    ikf_u32x4 w;
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = (uint32_t)ikf_f16_bits(v[2 * i]) | ((uint32_t)ikf_f16_bits(v[2 * i + 1]) << 16);
    return __builtin_bit_cast(ikf_h8, w);
}
// Register LUT (per thread, built once per block): the 16 f16 bit patterns of one e4m3 LUT, split into bytes.
// Byte e of lo[j] / hi[j] = low / high byte of f16 bits of entry 4j + e. Lookup of 4 nibbles (one per byte) by
// __builtin_amdgcn_perm (selector byte 0..3 picks bytes of the second operand, 4..7 bytes of the first).
struct ikf_rtab {
    uint32_t lo[4];
    uint32_t hi[4];
};
static __device__ __forceinline__ ikf_rtab ikf_rtab_make(const uint8_t * lut) {
    uint32_t f[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) f[i] = ikf_f16_bits(ika_e4m3_f32(lut[i]));
    ikf_rtab t;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        t.lo[j] = (f[4 * j] & 0xFFu) | ((f[4 * j + 1] & 0xFFu) << 8) | ((f[4 * j + 2] & 0xFFu) << 16) | ((f[4 * j + 3] & 0xFFu) << 24);
        t.hi[j] = ((f[4 * j] >> 8) & 0xFFu) | (((f[4 * j + 1] >> 8) & 0xFFu) << 8)
                | (((f[4 * j + 2] >> 8) & 0xFFu) << 16) | (((f[4 * j + 3] >> 8) & 0xFFu) << 24);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {   // wave-uniform (same lut for every lane): keep the tables in SGPRs, not VGPRs
        t.lo[j] = __builtin_amdgcn_readfirstlane(t.lo[j]);
        t.hi[j] = __builtin_amdgcn_readfirstlane(t.hi[j]);
    }
    return t;
}
// nib: 4 nibbles, one per byte (0..15). lo / hi: byte k = low / high byte of the f16 bits of lut[nib byte k].
static __device__ __forceinline__ void ikf_rlut4(uint32_t nib, const ikf_rtab & t, uint32_t & lo, uint32_t & hi) {
    const uint32_t sel = nib & 0x07070707u;                       // entry index within the 8-entry half
    // per byte: 0xFF when bit 3 of nibble byte k is set. v_perm selectors 8/9 replicate bit 15/31 of the 2nd operand, 10/11
    // bit 15/31 of the 1st: nib << 12 puts bit 3 of bytes 0 / 2 on bits 15 / 31, nib << 4 puts bit 3 of bytes 1 / 3 there.
    // No multiply (the old ((nib >> 3) & 0x01010101) * 0xFF compiled to v_mul_lo_u32, quarter rate). Requires nib bytes <= 15.
    const uint32_t m   = __builtin_amdgcn_perm(nib << 4, nib << 12, 0x0B090A08u);
    const uint32_t la  = __builtin_amdgcn_perm(t.lo[1], t.lo[0], sel);
    const uint32_t lb  = __builtin_amdgcn_perm(t.lo[3], t.lo[2], sel);
    const uint32_t ha  = __builtin_amdgcn_perm(t.hi[1], t.hi[0], sel);
    const uint32_t hb  = __builtin_amdgcn_perm(t.hi[3], t.hi[2], sel);
    lo = (lb & m) | (la & ~m);
    hi = (hb & m) | (ha & ~m);
}
// 4 V codes per word, byte k = nibble | sign << 4: f16 bits as lo / hi bytes, sign OR-ed into bit 15 (hi bit 7)
static __device__ __forceinline__ void ikf_vlut4(uint32_t codes, const ikf_rtab & t, uint32_t & lo, uint32_t & hi) {
    ikf_rlut4(codes & 0x0F0F0F0Fu, t, lo, hi);
    hi |= ((codes >> 4) & 0x01010101u) << 7;
}
// 4x4 byte transpose: in[kk] byte b -> out[b] byte kk. Eight __builtin_amdgcn_perm, selectors as in ikf_rlut4 (second operand
// = bytes 0..3, first operand = bytes 4..7; the selector nibble at result byte i is the source byte index):
//   stage 1 (row pairs, bytes {0,1} and {2,3} of each row):
//     p01l = perm(in1, in0, 0x05010400) = [in0.b0 in1.b0 in0.b1 in1.b1]
//     p01h = perm(in1, in0, 0x07030602) = [in0.b2 in1.b2 in0.b3 in1.b3]
//     p23l = perm(in3, in2, 0x05010400) = [in2.b0 in3.b0 in2.b1 in3.b1]
//     p23h = perm(in3, in2, 0x07030602) = [in2.b2 in3.b2 in2.b3 in3.b3]
//   stage 2 (column bytes, pairs from stage 1; 0x05040100 takes the low halves, 0x07060302 the high halves):
//     out0 = perm(p23l, p01l, 0x05040100) = [in0.b0 in1.b0 in2.b0 in3.b0]
//     out1 = perm(p23l, p01l, 0x07060302) = [in0.b1 in1.b1 in2.b1 in3.b1]
//     out2 = perm(p23h, p01h, 0x05040100) = [in0.b2 in1.b2 in2.b2 in3.b2]
//     out3 = perm(p23h, p01h, 0x07060302) = [in0.b3 in1.b3 in2.b3 in3.b3]
static __device__ __forceinline__ void ikf_tr4_bytes(uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3,
                                                     uint32_t & o0, uint32_t & o1, uint32_t & o2, uint32_t & o3) {
    const uint32_t p01l = __builtin_amdgcn_perm(i1, i0, 0x05010400u);
    const uint32_t p01h = __builtin_amdgcn_perm(i1, i0, 0x07030602u);
    const uint32_t p23l = __builtin_amdgcn_perm(i3, i2, 0x05010400u);
    const uint32_t p23h = __builtin_amdgcn_perm(i3, i2, 0x07030602u);
    o0 = __builtin_amdgcn_perm(p23l, p01l, 0x05040100u);
    o1 = __builtin_amdgcn_perm(p23l, p01l, 0x07060302u);
    o2 = __builtin_amdgcn_perm(p23h, p01h, 0x05040100u);
    o3 = __builtin_amdgcn_perm(p23h, p01h, 0x07060302u);
}
// Bit 4 of byte k = bit e of byte k of Sw (sign bytes of keys 0..3). Shift + mask: 2 VALU (1 for e = 4).
static __device__ __forceinline__ uint32_t ikf_sgn4(uint32_t Sw, int e) {
    if (e < 4)  return (Sw << (4 - e)) & 0x10101010u;
    if (e == 4) return Sw & 0x10101010u;
    return (Sw >> (e - 4)) & 0x10101010u;
}
// 4-byte read of an ml8 index run (SC = 2: 4-byte aligned; SC = 1: block base is only 2-byte aligned; HPB = 1: 88 B blocks
// are 8-byte aligned)
template <int SC, int HPB = 2>
static __device__ __forceinline__ uint32_t ikf_ld_idx4(const uint8_t * p) {
    if (SC == 2 || HPB == 1) return *(const uint32_t *)p;
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
// K A-fragment for lane row = one key (row points at its raw ml8 row), chunk c = dims 8c .. 8c+7 of kv head g.
// Word q = [f16 of element 2q (low nibble of index byte q), f16 of element 2q+1 (high nibble)], sign bits OR-ed at 15 / 31.
template <int SC, int HPB = 2>
static __device__ __forceinline__ ikf_h8 ikf_w_kfrag(const uint8_t * row, int g, int c, const ikf_rtab & t) {
    using L = ikf_ml8_hd<SC, HPB>;
    const uint8_t * blk = row + L::base(g);
    const uint8_t * qs = blk + L::idx(g) + c * 4;
    const uint32_t sg = blk[L::sgn(g) + c];
    const uint32_t B  = ikf_ld_idx4<SC, HPB>(qs);                 // byte q = index byte q
    uint32_t le, he, lo_, ho;
    ikf_rlut4(B & 0x0F0F0F0Fu, t, le, he);                        // even elements (low nibbles), bytes q
    ikf_rlut4((B >> 4) & 0x0F0F0F0Fu, t, lo_, ho);                // odd elements (high nibbles), bytes q
    const uint32_t A  = __builtin_amdgcn_perm(he, le, 0x05010400u);   // [LE0 HE0 LE1 HE1]
    const uint32_t Bw = __builtin_amdgcn_perm(he, le, 0x07030602u);   // [LE2 HE2 LE3 HE3]
    const uint32_t C  = __builtin_amdgcn_perm(ho, lo_, 0x05010400u);  // [LO0 HO0 LO1 HO1]
    const uint32_t D  = __builtin_amdgcn_perm(ho, lo_, 0x07030602u);  // [LO2 HO2 LO3 HO3]
    ikf_u32x4 w;
    w[0] = __builtin_amdgcn_perm(C, A, 0x05040100u);                  // [LE0 HE0 LO0 HO0]
    w[1] = __builtin_amdgcn_perm(C, A, 0x07060302u);                  // [LE1 HE1 LO1 HO1]
    w[2] = __builtin_amdgcn_perm(D, Bw, 0x05040100u);                 // [LE2 HE2 LO2 HO2]
    w[3] = __builtin_amdgcn_perm(D, Bw, 0x07060302u);                 // [LE3 HE3 LO3 HO3]
    // Sign bits: z bit 2q = sign of element 2q, z bit 2q+16 = sign of element 2q+1. The only bits of z that can land on
    // bits 15 / 31 after the shift are those two, so (z << (15 - 2q)) & 0x80008000 is exactly the sign pair of word q.
    uint32_t z = sg | (sg << 15);
    asm("" : "+v"(z));   // opaque: stops (sg | sg << 15) << k from being folded into a v_mul_lo_u32 (quarter rate)
#pragma unroll
    for (int q = 0; q < 4; ++q)
        w[q] |= (z << (15 - 2 * q)) & 0x80008000u;
    return __builtin_bit_cast(ikf_h8, w);
}
// V A-fragment for O^T from the 8 codes of one dim: cw.x bytes = codes of keys 0..3, cw.y bytes = keys 4..7 (of the 8-key
// half of the lane). Element j = key krow0 + j, exactly as the former byte-gather path.
static __device__ __forceinline__ ikf_h8 ikf_w_vfrag_codes(uint2 cw, const ikf_rtab & t) {
    uint32_t l0, h0, l1, h1;
    ikf_vlut4(cw.x, t, l0, h0);
    ikf_vlut4(cw.y, t, l1, h1);
    ikf_u32x4 w;
    w[0] = __builtin_amdgcn_perm(h0, l0, 0x05010400u);                // [L0 H0 L1 H1]
    w[1] = __builtin_amdgcn_perm(h0, l0, 0x07030602u);                // [L2 H2 L3 H3]
    w[2] = __builtin_amdgcn_perm(h1, l1, 0x05010400u);                // [L4 H4 L5 H5]
    w[3] = __builtin_amdgcn_perm(h1, l1, 0x07030602u);                // [L6 H6 L7 H7]
    return __builtin_bit_cast(ikf_h8, w);
}
// V A-fragment without the transposed buffer (NT > 1): gathers the 8 codes of dim d from the raw ml8 rows in LDS
template <int NKV, int SC, int HPB = 2>
static __device__ __forceinline__ ikf_h8 ikf_w_vfrag_direct(const uint8_t * sVr, int krow0, int g, int d, const ikf_rtab & t) {
    using L = ikf_ml8_hd<SC, HPB>;
    constexpr int ROWN = ikf_ml8_row<NKV, SC, HPB>::ROW;
    const int gb = L::base(g);
    uint32_t cb[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t * blk = sVr + (krow0 + j) * ROWN + gb;
        const uint32_t b   = blk[L::idx(g) + (d >> 1)];
        const uint32_t nib = (d & 1) ? (b >> 4) : (b & 0xF);
        const uint32_t sg  = ((uint32_t)blk[L::sgn(g) + (d >> 3)] >> (d & 7)) & 1u;
        cb[j] = nib | (sg << 4);
    }
    uint2 cw;
    cw.x = cb[0] | (cb[1] << 8) | (cb[2] << 16) | (cb[3] << 24);
    cw.y = cb[4] | (cb[5] << 8) | (cb[6] << 16) | (cb[7] << 24);
    return ikf_w_vfrag_codes(cw, t);
}
// raw tile load (2 * UNITS uint2 units: K then V), NTHR threads, NU units per thread. Ring row = (p0 + row) % cap with one
// modulo per tile (r0 < cap, row < KT <= cap: one conditional subtraction wraps). Unit addressing is recomputed from tid
// (constant divisors) instead of a per-thread table, which spilled.
// Branch-free global loads: every thread issues every load. Units past 2 * UNITS and rows past kend are redirected to a
// real unit / real key (always in bounds), and pfm (bit i) records which pf[i] are valid; ikf_w_store zeroes the rest.
// Requires p0 < kend (both call sites guarantee it), so rowc = kend - 1 - p0 is a real key of this tile range.
template <class G>
static __device__ __forceinline__ void ikf_w_issue(const uint8_t * kc, const uint8_t * vc, int cap, int p0, int kend,
                                                   int tid, typename G::W (&pf)[G::NU], typename G::PFM & pfm) {
    using R = typename G::Row;
    constexpr int NU = G::NU, NTHR = G::NTHR;
    static_assert(NU <= 64, "pfm holds one bit per unit");
    const int r0 = cap > 0 ? p0 % cap : 0;   // cap == 0: full attention, row = p (no ring)
    pfm = 0u;
#pragma unroll
    for (int i = 0; i < NU; ++i) {
        const int u       = tid + i * NTHR;
        const bool valid_u = u < 2 * R::UNITS;
        const int uc      = valid_u ? u : (2 * R::UNITS - 1);   // clamp to a real unit
        const int which   = uc >= R::UNITS;
        const int uu      = which ? uc - R::UNITS : uc;
        const int row     = uu / (R::ROW / R::WB);
        const int w       = uu - row * (R::ROW / R::WB);
        const bool inrange = (p0 + row < kend);
        const int rowc    = inrange ? row : (kend - 1 - p0);     // out of range: last key of this tile range
        int rr;
        if (cap == 0)               rr = p0 + rowc;
        else if (cap >= IKF_DEC_KT) { rr = r0 + rowc; rr -= (rr >= cap) ? cap : 0; }
        else                        rr = (p0 + rowc) % cap;
        const uint8_t * base = which ? vc : kc;
        pf[i] = *(const typename G::W *)(base + (size_t)rr * R::ROW + (size_t)w * R::WB);
        if (valid_u && inrange) pfm |= (typename G::PFM) 1 << i;
    }
}
template <class G>
static __device__ __forceinline__ void ikf_w_store(uint8_t * sKr, uint8_t * sVr, const typename G::W (&pf)[G::NU], typename G::PFM pfm, int tid) {
    using R = typename G::Row;
    using W = typename G::W;
#pragma unroll
    for (int i = 0; i < G::NU; ++i) {
        const int u = tid + i * G::NTHR;
        if (u < 2 * R::UNITS) {
            const int which = u >= R::UNITS;
            const int uu    = which ? u - R::UNITS : u;
            const W v = ((pfm >> i) & 1u) ? pf[i] : W{};
            *(W *)((which ? sVr : sKr) + (size_t)uu * R::WB) = v;
        }
    }
}
template <class G>
static __device__ __forceinline__ void ikf_w_relload(const float * rel, int wlo, int wn, int tid, float (&rp)[G::RPN]) {
#pragma unroll
    for (int k = 0; k < G::RPN; ++k) {
        rp[k] = 0.0f;
        const int i = tid + k * G::NTHR;
        if (ikf_dec_staged(wn) && i < wn * IKF_NREL) rp[k] = rel[(size_t)(wlo + i / IKF_NREL) * IKF_NREL + i % IKF_NREL];
    }
}

// arguments of ikf_attn_dec_wmma_kernel: the former kernel parameters, in order
struct ikf_attn_dec_wmma_args {
    const float * __restrict__ q;
    const float * __restrict__ r;
    const float * __restrict__ rel_bias;
    const uint8_t * __restrict__ kc;
    const uint8_t * __restrict__ vc;
    const uint8_t * __restrict__ lut_k;
    const uint8_t * __restrict__ lut_v;
    const int32_t * __restrict__ pos;
    float * __restrict__ ws_acc;
    float * __restrict__ ws_ml;
    int T;
    int cap;
    int is_swa;
    int window;
    int extent;
    int n_head;
    int kps;
    float scale;
    const int32_t * __restrict__ ms;
    int k_lo;     // KV spill (full layers): first key considered; 0 = today
    int k_hi;     // KV spill (full layers): one past last key; <= 0 = unbounded
};

// LDS of one virtual block of ikf_attn_dec_wmma_kernel (the former __shared__ arrays)
// NB = 2 tile buffers for HPB = 1 (ping-pong by tile parity, one barrier per tile); 1 otherwise (store, barrier, compute).
template <int SC, int NKV = 8, int HPB = 2>
struct ikf_attn_dec_wmma_lds {
    static constexpr int NB = (HPB == 1) ? 2 : 1;
    __align__(16) uint8_t sKr[NB][IKF_DEC_KT * ikf_ml8_row<NKV, SC, HPB>::ROW];
    __align__(16) uint8_t sVr[NB][IKF_DEC_KT * ikf_ml8_row<NKV, SC, HPB>::ROW];
    float sRel[NB][IKF_DEC_RELW][IKF_NREL];
    // NT = 1 only: wave-private transposed V codes, [wave = kv head][dim][key] = nibble | sign << 4 (16 keys per tile).
    // NT > 1 (several waves per kv head) would need NKV * NT copies: does not fit LDS, those bodies read the raw rows.
    __align__(16) uint8_t sVc[NKV][IKF_HD][16];
    // Q fragments of NT == 1 bodies with NKV <= 4 (wave-private, one wave per kv head): [kv head][fragment][lane]. For other
    // NKV the body keeps qf[] in registers and this member is one unused element (+4 KB).
    static constexpr bool QLDS = (NKV <= 4);
    __align__(16) ikf_h8 sQf[QLDS ? NKV : 1][8][32];
};
static_assert(sizeof(ikf_attn_dec_wmma_lds<2, 8, 2>) <= RFP_LDS_MAX, "wmma LDS (NKV 8 HPB 2) over the body LDS budget");
static_assert(sizeof(ikf_attn_dec_wmma_lds<2, 5, 1>) <= RFP_LDS_MAX, "wmma LDS (NKV 5 HPB 1) over the body LDS budget");
static_assert(sizeof(ikf_attn_dec_wmma_lds<2, 3, 1>) <= RFP_LDS_MAX, "wmma LDS (NKV 3 HPB 1) over the body LDS budget");

// LDS reads of one V-build item (4 keys x 8 dims of this kv head): index dwords I[kk] and sign bytes S[kk]. Reads only.
template <int NKV, int SC, int HPB = 2>
static __device__ __forceinline__ void ikf_vb_ld(const uint8_t * sVr, int g, int item, uint32_t (&I)[4], uint32_t (&S)[4]) {
    using L = ikf_ml8_hd<SC, HPB>;
    constexpr int ROWN = ikf_ml8_row<NKV, SC, HPB>::ROW;
    const int c = item >> 2, kg = item & 3;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        const uint8_t * blk = sVr + (4 * kg + kk) * ROWN + L::base(g);
        I[kk] = ikf_ld_idx4<SC, HPB>(blk + L::idx(g) + 4 * c);     // index bytes of dims 8c .. 8c+7
        S[kk] = blk[L::sgn(g) + c];                                // sign byte of dims 8c .. 8c+7
    }
}

// segment form of the WMMA verify body: query tokens tb .. tb+tn-1 of the batch (tn * GQA rows <= 16 * NT) against
// the KV of one sequence, kc / vc already offset to that sequence. ws partials keep the batch token stride ar.T.
// ABL (timing ablations only, IKF_ATT_ABL on the TP2 shard launch; 0 = production, compiles to the unchanged body):
//   1 = K decode replaced by the raw LDS word masked to fp16 subnormals (loads kept), 2 = same for V,
//   4 = logits without masks / rel bias, 8 = no V build and no PV. The output is wrong; kernel time only.
//   32 = Q fragments in registers instead of LDS (A/B of the Q-in-LDS spill fix; output is correct)
template <int NT, int SC, int NKV = 8, int HPB = 2, int ABL = 0>
__device__ __forceinline__ void ikf_attn_wmma_seg_body(const ikf_attn_dec_wmma_args & ar, const uint8_t * __restrict__ kc,
                                                       const uint8_t * __restrict__ vc, int tb, int tn, const rfp_vb & vb,
                                                       ikf_attn_dec_wmma_lds<SC, NKV, HPB> & lds, int fold_pn = -1) {
    const float * __restrict__ q = ar.q;
    const float * __restrict__ r = ar.r;
    const float * __restrict__ rel_bias = ar.rel_bias;
    const uint8_t * __restrict__ lut_k = ar.lut_k;
    const uint8_t * __restrict__ lut_v = ar.lut_v;
    const int32_t * __restrict__ pos = ar.pos;
    float * __restrict__ ws_acc = ar.ws_acc;
    float * __restrict__ ws_ml = ar.ws_ml;
    const int T = ar.T;
    int cap = ar.cap;
    int is_swa = ar.is_swa;
    int window = ar.window;
    int extent = ar.extent;
    int n_head = ar.n_head;
    int kps = ar.kps;
    float scale = ar.scale;
    using G    = ikf_ml8_geo<NKV, SC, NT, HPB>;
    constexpr int NTHR = G::NTHR;             // 32 * NKV * NT
    using L = ikf_ml8_hd<SC, HPB>;
    constexpr int ROWN = ikf_ml8_row<NKV, SC, HPB>::ROW;
    constexpr int NU   = G::NU;
    constexpr int RPN  = G::RPN;
    constexpr int KT   = IKF_DEC_KT;          // 16 keys per tile = one WMMA key block
    constexpr bool kVT = (NT == 1);           // V codes through the per-wave transposed buffer (fits LDS only for NT = 1)
    constexpr bool DB  = (HPB == 1);          // two LDS tile buffers: compute(b), store(b ^ 1), one barrier per tile
    constexpr bool kQL = (NT == 1) && (NKV <= 4) && !(ABL & 32);   // Q fragments in lds.sQf[g] (wave-private) instead of qf[] registers

    const int s    = vb.x;              // key split
    const int tid  = threadIdx.x;
    const int lane = tid & 31, wv = tid >> 5;
    const int g    = wv % NKV, nt = wv / NKV;  // kv head, N tile of query rows
    const int qc   = lane & 15, half = lane >> 4;
    const int NQ   = IKF_GQA * tn;            // query rows per kv head
    const int j    = 16 * nt + qc;            // query row of this lane
    const bool vt  = j < NQ;
    const bool active = 16 * nt < NQ;        // wave-uniform
    const int tk   = vt ? j / IKF_GQA : 0;    // token of this row (segment-relative)
    const int ta   = tb + tk;                 // token of this row (batch index)
    const int hq   = g * IKF_GQA + (vt ? j % IKF_GQA : 0);   // query head

    int ptmin = 0x7fffffff, ptmax = -1, lo_all = 0x7fffffff;
    for (int tt = 0; tt < tn; ++tt) {
        const int p  = pos[tb + tt];
        const int lo = is_swa ? max(0, p - window + 1) : 0;
        ptmin = min(ptmin, p);
        ptmax = max(ptmax, p);
        lo_all = min(lo_all, lo);
    }
    // KV spill: full layers keep keys k_lo .. k_hi - 1 (k_lo = 0, k_hi <= 0: unchanged)
    const int kbeg = !is_swa && ar.k_lo > 0 ? max(lo_all, ar.k_lo) : lo_all;
    // IKF_ATT_LIVEPLAN: host kps, or the live plan when it halves it. A spill range (k_lo > 0) plans over its live keys
    // kbeg .. ptmax (the splits start at kbeg); every other call keeps n = ptmax + 1 (unchanged)
    kps = ikf_kps_resolve(kps, !is_swa && ar.k_lo > 0 ? max(1, ptmax + 1 - kbeg) : ptmax + 1);
    int kstart = kbeg + s * kps;
    int kend   = min(min(ptmax + 1, !is_swa && ar.k_hi > 0 ? ar.k_hi : 0x7fffffff), kstart + kps);
    if (fold_pn >= 0) {   // IKF_ATT_PREPFOLD: keys fold_pn .. ptmax (the segment's new rows) belong to the last split only
        const int dstart = min(fold_pn, lo_all + (vb.gx - 1) * kps);
        if (s == vb.gx - 1) {
            kstart = dstart;
            kend   = ptmax + 1;
        } else {
            kend = min(min(kstart + kps, dstart), ptmax + 1);
        }
    }
    // rows of lanes with !vt are read unconditionally from row 0 (always valid) and masked by vt
    const int ta_c = vt ? ta : 0;
    const int pt_r = pos[ta_c];
    const int pt  = vt ? pt_r : -1;
    const int lo  = (vt && is_swa) ? max(0, pt - window + 1) : 0;

    const float * rrow = r + ((size_t)ta_c * n_head + hq) * IKF_NREL;   // this row's rel-bias mix (re-read per tile)
    const float * qrow = q + ((size_t)ta_c * n_head + hq) * IKF_HD;
    ikf_h8 qf[kQL ? 1 : 8];                         // !kQL: Q fragments in registers (unused when kQL)
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const float4 qa = *(const float4 *)(qrow + 16 * kk + 8 * half);
        const float4 qb = *(const float4 *)(qrow + 16 * kk + 8 * half + 4);
        const float v[8] = { qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w };
        float vm[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) vm[e] = vt ? v[e] : 0.0f;
        if constexpr (kQL) lds.sQf[g][kk][lane] = ikf_w_pack(vm);
        else               qf[kk] = ikf_w_pack(vm);
    }
    if constexpr (kQL) {   // wave-private: this wave reads back only the slots it wrote (lane-own), no __syncthreads
        asm volatile("s_wait_dscnt 0x0" ::: "memory");   // this wave's LDS ops done (not the in-flight global prefetch)
        __builtin_amdgcn_wave_barrier();
    }

    const ikf_rtab tK = ikf_rtab_make(lut_k);       // register LUTs: K and V (no LDS table, no barrier for it)
    const ikf_rtab tV = ikf_rtab_make(lut_v);

    float m_run = -INFINITY, l_run = 0.0f;
    ikf_f8 oacc[8];
#pragma unroll
    for (int db = 0; db < 8; ++db)
#pragma unroll
        for (int i = 0; i < 8; ++i) oacc[db][i] = 0.0f;

    typename G::W pf[NU];
    typename G::PFM pfm = 0u;
    float relpf[RPN];
    int wlo_pf = 0, wn_pf = 0;
    if (kstart < kend) {
        ikf_w_issue<G>(kc, vc, is_swa ? cap : 0, kstart, kend, tid, pf, pfm);
        ikf_dec_win(kstart, ptmin, ptmax, extent, wlo_pf, wn_pf);
        ikf_w_relload<G>(rel_bias, wlo_pf, wn_pf, tid, relpf);
        if constexpr (DB) {   // tile kstart -> buffer 0, the first tile the loop computes
            ikf_w_store<G>(lds.sKr[0], lds.sVr[0], pf, pfm, tid);
            if (ikf_dec_staged(wn_pf)) {
#pragma unroll
                for (int k = 0; k < RPN; ++k) {
                    const int i = tid + k * NTHR;
                    if (i < wn_pf * IKF_NREL) lds.sRel[0][i / IKF_NREL][i % IKF_NREL] = relpf[k];
                }
            }
            __syncthreads();
        }
    }

    for (int p0 = kstart, cur = 0; p0 < kend; p0 += KT, cur ^= 1) {
        const int p1 = p0 + KT;
        const bool have1 = p1 < kend;
        const int wlo_s = wlo_pf, wn_s = wn_pf;   // window of tile p0 (set when its loads were issued)
        const bool staged = ikf_dec_staged(wn_s);
        const int b = DB ? cur : 0;               // LDS buffer of tile p0
        if constexpr (DB) {
            // (b) prefetch tile p1 into registers (in flight during (c)); stored to buffer b ^ 1 after (c)
            if (have1) {
                ikf_w_issue<G>(kc, vc, is_swa ? cap : 0, p1, kend, tid, pf, pfm);
                ikf_dec_win(p1, ptmin, ptmax, extent, wlo_pf, wn_pf);
                ikf_w_relload<G>(rel_bias, wlo_pf, wn_pf, tid, relpf);
            }
        } else {
            // (a) current tile -> LDS
            ikf_w_store<G>(lds.sKr[0], lds.sVr[0], pf, pfm, tid);
            if (staged) {
#pragma unroll
                for (int k = 0; k < RPN; ++k) {
                    const int i = tid + k * NTHR;
                    if (i < wn_s * IKF_NREL) lds.sRel[0][i / IKF_NREL][i % IKF_NREL] = relpf[k];
                }
            }
            __syncthreads();
            // (b) prefetch the next tile (in flight during (c))
            if (have1) {
                ikf_w_issue<G>(kc, vc, is_swa ? cap : 0, p1, kend, tid, pf, pfm);
                ikf_dec_win(p1, ptmin, ptmax, extent, wlo_pf, wn_pf);
                ikf_w_relload<G>(rel_bias, wlo_pf, wn_pf, tid, relpf);
            }
        }

        // (c) WMMA attention for this wave's (kv head g, row tile nt)
        if (active) {
            // V build, item 0 (kVT): LDS reads only, used after the QK phase
            uint32_t VI[2][4], VS[2][4];
            if (kVT) ikf_vb_ld<NKV, SC, HPB>(lds.sVr[b], g, lane, VI[0], VS[0]);
            // fp16 scales of this wave's head: lane l holds the scales of key (l & 15); the logit loop and the V fold take
            // key 8*half + i from the lane that holds it (same float values as reading them from LDS per element)
            const float ks_l = ikf_ml8_scale_b(lds.sKr[b] + (lane & 15) * ROWN + L::base(g) + L::scl(g));
            const float vs_l = ikf_ml8_scale_b(lds.sVr[b] + (lane & 15) * ROWN + L::base(g) + L::scl(g));
            float ksc[8], vsc[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                ksc[i] = __shfl(ks_l, 8 * half + i);
                vsc[i] = __shfl(vs_l, 8 * half + i);
            }
            ikf_f8 sacc;
#pragma unroll
            for (int i = 0; i < 8; ++i) sacc[i] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                ikf_h8 af;
                if constexpr (ABL & 1) {
                    using Lk = ikf_ml8_hd<SC, HPB>;
                    const uint32_t raw = *(const uint32_t *) (lds.sKr[b] + qc * ROWN + Lk::base(g) + Lk::idx(g) + (2 * kk + half) * 4);
                    ikf_u32x4 w;
#pragma unroll
                    for (int e = 0; e < 4; ++e) w[e] = (raw >> e) & 0x03FF03FFu;
                    af = __builtin_bit_cast(ikf_h8, w);
                } else {
                    af = ikf_w_kfrag<SC, HPB>(lds.sKr[b] + qc * ROWN, g, 2 * kk + half, tK);
                }
                ikf_h8 qk;
                if constexpr (kQL) qk = lds.sQf[g][kk][lane];
                else               qk = qf[kk];
                sacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, qk, sacc);
            }
            // logits of keys p0 + 8*half + i for row j; bias unscaled
            // Far-interior fast path (exact): when far_tile holds, every valid row has keys p0 .. p0 + KT - 1 live
            // (< kend, >= lo = 0 for full layers, <= pt) and distance pt - p >= extent (pt >= ptmin >= p0 + KT - 1 + extent),
            // so the rel-bias term is skipped by the general loop anyway and x = scale * ksc * sacc for vt lanes. The
            // fast path computes that same expression and sets !vt lanes to -INFINITY. ABL & 4 (which scores !vt lanes)
            // and ABL & 16 (A/B switch, disables the fast path) keep the general loop.
            const bool far_tile = !(ABL & 16) && !(ABL & 4) && !is_swa && (p0 + KT <= kend) && (p0 + KT - 1 + extent <= ptmin);
            float x[8];
            float mloc = -INFINITY;
            if (far_tile) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    x[i] = vt ? scale * ksc[i] * sacc[i] : -INFINITY;
                    mloc = fmaxf(mloc, x[i]);
                }
            } else {
                float rv[IKF_NREL];   // unconditional load; used only when vt
#pragma unroll
                for (int rr = 0; rr < IKF_NREL; ++rr) rv[rr] = rrow[rr];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int p = p0 + 8 * half + i;
                    float xv = -INFINITY;
                    if constexpr (ABL & 4) {
                        xv = scale * ksc[i] * sacc[i];
                    } else if (vt && p < kend && p >= lo && p <= pt) {
                        xv = scale * ksc[i] * sacc[i];
                        const int dd = pt - p;                           // >= 0
                        if (dd < extent) {
                            float bsum = 0.0f;
                            if (staged) {
                                const float * rb = &lds.sRel[b][dd - wlo_s][0];
#pragma unroll
                                for (int rr = 0; rr < IKF_NREL; ++rr) bsum += rv[rr] * rb[rr];
                            } else {
                                const float * rb = rel_bias + (size_t)dd * IKF_NREL;
#pragma unroll
                                for (int rr = 0; rr < IKF_NREL; ++rr) bsum += rv[rr] * rb[rr];
                            }
                            xv += bsum;
                        }
                    }
                    x[i] = xv;
                    mloc = fmaxf(mloc, xv);
                }
            }
            // online softmax; row j lives in lanes qc and qc + 16
            mloc = fmaxf(mloc, __shfl_xor(mloc, 16));
            const float mnew = fmaxf(m_run, mloc);
            const float corr = (mnew == -INFINITY) ? 1.0f : expf(m_run - mnew);
            float pv[8];
            float psum = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                pv[i] = (mnew == -INFINITY) ? 0.0f : expf(x[i] - mnew);
                psum += pv[i];
            }
            l_run = l_run * corr + psum;
            m_run = mnew;
#pragma unroll
            for (int db = 0; db < 8; ++db)
#pragma unroll
                for (int i = 0; i < 8; ++i) oacc[db][i] *= corr;

            // O^T[dim][row] += V^T[dim][key] . P^T[key][row], P folded with the V block scale
#pragma unroll
            for (int i = 0; i < 8; ++i) pv[i] *= vsc[i];       // V block scale folded into P
            const ikf_h8 pb = ikf_w_pack(pv);
            if constexpr (!(ABL & 8)) {
            if (kVT && !(ABL & 2)) {
                // V build (wave-private sVc[g]): transposed codes and signs, stored to LDS. The first fence orders this
                // wave's PV reads of the previous tile's sVc before the stores; the second orders the stores before this
                // tile's PV reads.
                ikf_vb_ld<NKV, SC, HPB>(lds.sVr[b], g, lane + 32, VI[1], VS[1]);
                asm volatile("s_wait_dscnt 0x0" ::: "memory");   // this wave's LDS ops done (not the in-flight global prefetch)
                __builtin_amdgcn_wave_barrier();
#pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const int item = lane + 32 * it;          // 64 items: chunk c (8 dims) x key group kg (4 keys)
                    const int c = item >> 2, kg = item & 3;
                    // even dims (low nibbles) and odd dims (high nibbles) of the 4 keys, byte-transposed: TE[b] / TO[b] byte kk
                    // = dim 2b / 2b+1 code of key kk
                    uint32_t E[4], O[4], TE[4], TO[4];
#pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        E[kk] = VI[it][kk] & 0x0F0F0F0Fu;
                        O[kk] = (VI[it][kk] >> 4) & 0x0F0F0F0Fu;
                    }
                    ikf_tr4_bytes(E[0], E[1], E[2], E[3], TE[0], TE[1], TE[2], TE[3]);
                    ikf_tr4_bytes(O[0], O[1], O[2], O[3], TO[0], TO[1], TO[2], TO[3]);
                    // Sw byte kk = sign byte of key kk; ikf_sgn4(Sw, e) puts sign bit e of each key at bit 4 of its byte
                    const uint32_t Sw = VS[it][0] | (VS[it][1] << 8) | (VS[it][2] << 16) | (VS[it][3] << 24);
#pragma unroll
                    for (int b = 0; b < 4; ++b) {   // dim 2b (low nibble) and dim 2b+1 (high nibble) of 4 keys in one dword
                        *(uint32_t *)&lds.sVc[g][8 * c + 2 * b][4 * kg]     = TE[b] | ikf_sgn4(Sw, 2 * b);
                        *(uint32_t *)&lds.sVc[g][8 * c + 2 * b + 1][4 * kg] = TO[b] | ikf_sgn4(Sw, 2 * b + 1);
                    }
                }
                asm volatile("s_wait_dscnt 0x0" ::: "memory");   // this wave's LDS ops done (not the in-flight global prefetch)
                __builtin_amdgcn_wave_barrier();
            }
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                ikf_h8 vf;
                if constexpr (ABL & 2) {
                    const uint2 raw = *(const uint2 *) (lds.sVr[b] + (16 * db + qc) * 8);
                    ikf_u32x4 w;
                    w[0] = raw.x & 0x03FF03FFu; w[1] = raw.y & 0x03FF03FFu;
                    w[2] = (raw.x >> 3) & 0x03FF03FFu; w[3] = (raw.y >> 3) & 0x03FF03FFu;
                    vf = __builtin_bit_cast(ikf_h8, w);
                } else {
                    vf = kVT
                        ? ikf_w_vfrag_codes(*(const uint2 *)&lds.sVc[kVT ? g : 0][16 * db + qc][8 * half], tV)
                        : ikf_w_vfrag_direct<NKV, SC, HPB>(lds.sVr[b], 8 * half, g, 16 * db + qc, tV);
                }
                oacc[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vf, pb, oacc[db]);
            }
            }   // ABL & 8
        }
        if constexpr (DB) {
            // (d) prefetched tile p1 -> buffer b ^ 1 (its last readers passed the barrier of the previous tile)
            if (have1) {
                ikf_w_store<G>(lds.sKr[b ^ 1], lds.sVr[b ^ 1], pf, pfm, tid);
                if (ikf_dec_staged(wn_pf)) {
#pragma unroll
                    for (int k = 0; k < RPN; ++k) {
                        const int i = tid + k * NTHR;
                        if (i < wn_pf * IKF_NREL) lds.sRel[b ^ 1][i / IKF_NREL][i % IKF_NREL] = relpf[k];
                    }
                }
            }
        }
        __syncthreads();
    }

    // partials: lane = (row qc, dims 16db + 8*half + i)
    const float l_tot = l_run + __shfl_xor(l_run, 16);
    if (vt) {
        const size_t idx = ((size_t)s * T + ta) * n_head + hq;
        if (half == 0) {
            ws_ml[idx * 2 + 0] = m_run;
            ws_ml[idx * 2 + 1] = l_tot;
        }
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            float * dst = ws_acc + idx * IKF_HD + 16 * db + 8 * half;
            *(float4 *)dst       = make_float4(oacc[db][0], oacc[db][1], oacc[db][2], oacc[db][3]);
            *(float4 *)(dst + 4) = make_float4(oacc[db][4], oacc[db][5], oacc[db][6], oacc[db][7]);
        }
    }
}

// body of ikf_attn_dec_wmma_kernel<NT, SC> (native block: 256 * NT threads; NT = 1 only fits the 256-thread runner)
// single-sequence batch: the whole batch is one segment. ms (if any) selects the sequence of token 0.
template <int NT, int SC, int NKV = 8, int HPB = 2>
__device__ __forceinline__ void ikf_attn_dec_wmma_body(const ikf_attn_dec_wmma_args & ar, const rfp_vb & vb, ikf_attn_dec_wmma_lds<SC, NKV, HPB> & lds) {
    const uint8_t * kc = ar.kc;
    const uint8_t * vc = ar.vc;
    if (ar.ms) {
        const size_t off = (size_t) ar.ms[0] * ar.cap * ikf_ml8_row<NKV, SC, HPB>::ROW;
        kc += off;
        vc += off;
    }
    ikf_attn_wmma_seg_body<NT, SC, NKV, HPB>(ar, kc, vc, 0, ar.T, vb, lds);
}

// ---------------------------------------------------------------------------------------------------------------
// kv_hpb = 1 WMMA decode (NKV 3 / 5): G groups of NKV waves per block (one wave per kv head and group). Each iteration
// stages 16 * G keys with ONE barrier; group gr computes the 16-key tile gr of the iteration with its own online-softmax
// state. At the end the G group states of each (kv head, row) merge by exact log-sum-exp into the one partial of the split
// (same ws layout as before, so ikf_attn_combine_only is unchanged). The split is padded to whole iterations: tiles past
// kend are skipped (no keys: the partial is unaffected).
// ---------------------------------------------------------------------------------------------------------------------
template <int NKV, int HPB>
struct ikf_grp {
    static constexpr int G = (HPB == 1) ? ((NKV == 5) ? 2 : 3) : 1;
};
template <int NKV, int SC, int HPB>
struct ikf_grp_geo {
    static_assert(HPB == 1 && (NKV == 3 || NKV == 5), "ikf_grp_geo: HPB 1, NKV 3 or 5");
    static constexpr int G     = ikf_grp<NKV, HPB>::G;
    using Row = ikf_ml8_row<NKV, SC, HPB>;
    using W   = typename ikf_wordT<Row::WB>::t;
    static constexpr int NTHR  = 32 * NKV * G;
    static constexpr int ROWS  = 16 * G;                       // keys staged per barrier
    static constexpr int RELW  = ROWS + 16;                    // rel-bias window capacity (keys)
    static constexpr int UNITS = ROWS * (Row::ROW / Row::WB);  // word units of one K (or V) stage
    static constexpr int NU    = (2 * UNITS + NTHR - 1) / NTHR;
    static constexpr int RPN   = (RELW * IKF_NREL + NTHR - 1) / NTHR;
    using PFM = typename ikf_pfmT<NU>::t;
};

// LDS of ikf_attn_grp_body: the tile stage (union with the merge accumulator, which reuses it after the last barrier),
// and the small per-(group, head, row) merge state.
template <int SC, int NKV, int HPB>
struct ikf_attn_grp_lds {
    using GG = ikf_grp_geo<NKV, SC, HPB>;
    static constexpr int G = GG::G;
    static constexpr int ROWN = ikf_ml8_row<NKV, SC, HPB>::ROW;
    union {
        struct {
            __align__(16) uint8_t sKr[GG::ROWS][ROWN];
            __align__(16) uint8_t sVr[GG::ROWS][ROWN];
            float sRel[GG::RELW][IKF_NREL];
            __align__(16) uint8_t sVc[NKV * G][IKF_HD][16];   // per-wave V codes (kVT)
        } t;
        __align__(16) float sAcc[NKV][16][IKF_HD];            // merge accumulator (after the loop)
    } u;
    float sMs[G][NKV][16];   // m per (group, kv head, row); sMs[0] holds the merged m afterwards
    float sLs[G][NKV][16];   // l per (group, kv head, row); sLs[0] holds the merged l afterwards
    float sWg[G][NKV][16];   // merge weights exp(m_g - M)
};
static_assert(sizeof(ikf_attn_grp_lds<2, 5, 1>) <= RFP_LDS_MAX, "grp LDS (NKV 5) over the body LDS budget");
static_assert(sizeof(ikf_attn_grp_lds<2, 3, 1>) <= RFP_LDS_MAX, "grp LDS (NKV 3) over the body LDS budget");

// window of the keys p0 .. p0 + span - 1 (ikf_dec_win for span = 16 * G)
static __device__ __forceinline__ void ikf_grp_win(int p0, int span, int ptmin, int ptmax, int extent, int & wlo, int & wn) {
    wlo = max(0, ptmin - (p0 + span - 1));
    wn  = min(extent - 1, ptmax - p0) - wlo + 1;
}
template <class GG>
static __device__ __forceinline__ void ikf_gw_issue(const uint8_t * kc, const uint8_t * vc, int cap, int p0, int kend, int tid,
                                                    typename GG::W (&pf)[GG::NU], typename GG::PFM & pfm) {
    using R = typename GG::Row;
    constexpr int NU = GG::NU, NTHR = GG::NTHR, ROWS = GG::ROWS;
    constexpr int UPR = R::ROW / R::WB, UN = ROWS * UPR;
    static_assert(NU <= 64, "pfm holds one bit per unit");
    const int r0 = cap > 0 ? p0 % cap : 0;   // cap == 0: full attention, row = p (no ring)
    pfm = 0u;
#pragma unroll
    for (int i = 0; i < NU; ++i) {
        const int u        = tid + i * NTHR;
        const bool valid_u = u < 2 * UN;
        const int uc       = valid_u ? u : (2 * UN - 1);
        const int which    = uc >= UN;
        const int uu       = which ? uc - UN : uc;
        const int row      = uu / UPR;
        const int w        = uu - row * UPR;
        const bool inrange = (p0 + row < kend);
        const int rowc     = inrange ? row : (kend - 1 - p0);
        int rr;
        if (cap == 0)               rr = p0 + rowc;
        else if (cap >= ROWS)     { rr = r0 + rowc; rr -= (rr >= cap) ? cap : 0; }
        else                        rr = (p0 + rowc) % cap;
        const uint8_t * base = which ? vc : kc;
        pf[i] = *(const typename GG::W *)(base + (size_t)rr * R::ROW + (size_t)w * R::WB);
        if (valid_u && inrange) pfm |= (typename GG::PFM) 1 << i;
    }
}
template <class GG>
static __device__ __forceinline__ void ikf_gw_store(uint8_t * sKr, uint8_t * sVr, const typename GG::W (&pf)[GG::NU],
                                                    typename GG::PFM pfm, int tid) {
    using R = typename GG::Row;
    using W = typename GG::W;
    constexpr int UPR = R::ROW / R::WB, UN = GG::ROWS * UPR;
#pragma unroll
    for (int i = 0; i < GG::NU; ++i) {
        const int u = tid + i * GG::NTHR;
        if (u < 2 * UN) {
            const int which = u >= UN;
            const int uu    = which ? u - UN : u;
            const W v = ((pfm >> i) & 1u) ? pf[i] : W{};
            *(W *)((which ? sVr : sKr) + (size_t)uu * R::WB) = v;
        }
    }
}
template <class GG>
static __device__ __forceinline__ void ikf_gw_relload(const float * rel, int wlo, int wn, int tid, float (&rp)[GG::RPN]) {
#pragma unroll
    for (int k = 0; k < GG::RPN; ++k) {
        rp[k] = 0.0f;
        const int i = tid + k * GG::NTHR;
        if (wn > 0 && wn <= GG::RELW && i < wn * IKF_NREL) rp[k] = rel[(size_t)(wlo + i / IKF_NREL) * IKF_NREL + i % IKF_NREL];
    }
}

// body of the kv_hpb = 1 WMMA decode split (single sequence, T <= 4: one 16-row N tile, NQ = 3 T rows per kv head)
template <int SC, int NKV>
__device__ __forceinline__ void ikf_attn_grp_body(const ikf_attn_dec_wmma_args & ar, const rfp_vb & vb, ikf_attn_grp_lds<SC, NKV, 1> & lds) {
    constexpr int HPB = 1;
    using GG = ikf_grp_geo<NKV, SC, HPB>;
    constexpr int G = GG::G, NTHR = GG::NTHR, ROWS = GG::ROWS, RELW = GG::RELW, RPN = GG::RPN, NU = GG::NU;
    constexpr int ROWN = ikf_ml8_row<NKV, SC, HPB>::ROW;
    constexpr bool kVT = true;
    using L = ikf_ml8_hd<SC, HPB>;
    const float * __restrict__ q = ar.q;
    const float * __restrict__ r = ar.r;
    const float * __restrict__ rel_bias = ar.rel_bias;
    const uint8_t * __restrict__ kc = ar.kc;
    const uint8_t * __restrict__ vc = ar.vc;
    const uint8_t * __restrict__ lut_k = ar.lut_k;
    const uint8_t * __restrict__ lut_v = ar.lut_v;
    const int32_t * __restrict__ pos = ar.pos;
    float * __restrict__ ws_acc = ar.ws_acc;
    float * __restrict__ ws_ml = ar.ws_ml;
    const int T = ar.T;
    const int cap = ar.cap;
    const int is_swa = ar.is_swa;
    const int window = ar.window;
    const int extent = ar.extent;
    const int n_head = ar.n_head;
    const int kps = ar.kps;
    const float scale = ar.scale;

    const int s    = vb.x;                      // key split
    const int tid  = threadIdx.x;
    const int lane = tid & 31, wv = tid >> 5;
    const int grp  = wv / NKV, g = wv % NKV;    // group, kv head
    const int qc   = lane & 15, half = lane >> 4;
    const int NQ   = IKF_GQA * T;               // query rows per kv head
    const bool vt  = qc < NQ;
    const int tk   = vt ? qc / IKF_GQA : 0;    // token of this row
    const int hq   = g * IKF_GQA + (vt ? qc % IKF_GQA : 0);

    int ptmin = 0x7fffffff, ptmax = -1, lo_all = 0x7fffffff;
    for (int tt = 0; tt < T; ++tt) {
        const int p  = pos[tt];
        const int lo = is_swa ? max(0, p - window + 1) : 0;
        ptmin = min(ptmin, p);
        ptmax = max(ptmax, p);
        lo_all = min(lo_all, lo);
    }
    // KV spill: full layers keep keys k_lo .. k_hi - 1 (k_lo = 0, k_hi <= 0: unchanged)
    const int kbeg   = !is_swa && ar.k_lo > 0 ? max(lo_all, ar.k_lo) : lo_all;
    const int kstart = kbeg + s * kps;
    const int kend   = min(min(ptmax + 1, !is_swa && ar.k_hi > 0 ? ar.k_hi : 0x7fffffff), kstart + kps);

    const int ta_c = vt ? tk : 0;
    const int pt_r = pos[ta_c];
    const int pt  = vt ? pt_r : -1;
    const int lo  = (vt && is_swa) ? max(0, pt - window + 1) : 0;

    const float * rrow = r + ((size_t)ta_c * n_head + hq) * IKF_NREL;
    const float * qrow = q + ((size_t)ta_c * n_head + hq) * IKF_HD;
    ikf_h8 qf[8];
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const float4 qa = *(const float4 *)(qrow + 16 * kk + 8 * half);
        const float4 qb = *(const float4 *)(qrow + 16 * kk + 8 * half + 4);
        const float v[8] = { qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w };
        float vm[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) vm[e] = vt ? v[e] : 0.0f;
        qf[kk] = ikf_w_pack(vm);
    }

    const ikf_rtab tK = ikf_rtab_make(lut_k);
    const ikf_rtab tV = ikf_rtab_make(lut_v);

    float m_run = -INFINITY, l_run = 0.0f;
    ikf_f8 oacc[8];
#pragma unroll
    for (int db = 0; db < 8; ++db)
#pragma unroll
        for (int i = 0; i < 8; ++i) oacc[db][i] = 0.0f;

    // iterations: ROWS keys each; the last one may be partial (tiles past kend are masked / skipped)
    const int niter = (kend > kstart) ? (kend - kstart + ROWS - 1) / ROWS : 0;   // block-uniform
    typename GG::W pf[NU];
    typename GG::PFM pfm = 0u;
    float relpf[RPN];
    int wlo_pf = 0, wn_pf = 0;
    if (niter > 0) {
        ikf_gw_issue<GG>(kc, vc, is_swa ? cap : 0, kstart, kend, tid, pf, pfm);
        ikf_grp_win(kstart, ROWS, ptmin, ptmax, extent, wlo_pf, wn_pf);
        ikf_gw_relload<GG>(rel_bias, wlo_pf, wn_pf, tid, relpf);
    }

    for (int it = 0; it < niter; ++it) {
        const int p0 = kstart + it * ROWS;
        // (a) this iteration's ROWS keys -> LDS
        ikf_gw_store<GG>(&lds.u.t.sKr[0][0], &lds.u.t.sVr[0][0], pf, pfm, tid);
        const int wlo_s = wlo_pf, wn_s = wn_pf;
        const bool staged = wn_s > 0 && wn_s <= RELW;
        if (staged) {
#pragma unroll
            for (int k = 0; k < RPN; ++k) {
                const int i = tid + k * NTHR;
                if (i < wn_s * IKF_NREL) lds.u.t.sRel[i / IKF_NREL][i % IKF_NREL] = relpf[k];
            }
        }
        __syncthreads();

        // (b) prefetch the next iteration (in flight during (c))
        if (it + 1 < niter) {
            ikf_gw_issue<GG>(kc, vc, is_swa ? cap : 0, p0 + ROWS, kend, tid, pf, pfm);
            ikf_grp_win(p0 + ROWS, ROWS, ptmin, ptmax, extent, wlo_pf, wn_pf);
            ikf_gw_relload<GG>(rel_bias, wlo_pf, wn_pf, tid, relpf);
        }

        // (c) this wave's 16-key tile of the iteration: group grp, kv head g
        const int kt0 = p0 + 16 * grp;
        const uint8_t * sKrG = &lds.u.t.sKr[16 * grp][0];
        const uint8_t * sVrG = &lds.u.t.sVr[16 * grp][0];
        if (kt0 < kend) {   // this wave's tile (empty tiles past kend are skipped)
            // V build, item 0 (kVT): LDS reads only, used after the QK phase
            uint32_t VI[2][4], VS[2][4];
            if (kVT) ikf_vb_ld<NKV, SC, HPB>(sVrG, g, lane, VI[0], VS[0]);
            // fp16 scales of this wave's head: lane l holds the scales of key (l & 15); the logit loop and the V fold take
            // key 8*half + i from the lane that holds it (same float values as reading them from LDS per element)
            const float ks_l = ikf_ml8_scale_b(sKrG + (lane & 15) * ROWN + L::base(g) + L::scl(g));
            const float vs_l = ikf_ml8_scale_b(sVrG + (lane & 15) * ROWN + L::base(g) + L::scl(g));
            float ksc[8], vsc[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                ksc[i] = __shfl(ks_l, 8 * half + i);
                vsc[i] = __shfl(vs_l, 8 * half + i);
            }
            ikf_f8 sacc;
#pragma unroll
            for (int i = 0; i < 8; ++i) sacc[i] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const ikf_h8 af = ikf_w_kfrag<SC, HPB>(sKrG + qc * ROWN, g, 2 * kk + half, tK);
                sacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, qf[kk], sacc);
            }
            // logits of keys kt0 + 8*half + i for row j; bias unscaled
            float rv[IKF_NREL];   // unconditional load; used only when vt
#pragma unroll
            for (int rr = 0; rr < IKF_NREL; ++rr) rv[rr] = rrow[rr];
            float x[8];
            float mloc = -INFINITY;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int p = kt0 + 8 * half + i;
                float xv = -INFINITY;
                if (vt && p < kend && p >= lo && p <= pt) {
                    xv = scale * ksc[i] * sacc[i];
                    const int dd = pt - p;                           // >= 0
                    if (dd < extent) {
                        float bsum = 0.0f;
                        if (staged) {
                            const float * rb = &lds.u.t.sRel[dd - wlo_s][0];
#pragma unroll
                            for (int rr = 0; rr < IKF_NREL; ++rr) bsum += rv[rr] * rb[rr];
                        } else {
                            const float * rb = rel_bias + (size_t)dd * IKF_NREL;
#pragma unroll
                            for (int rr = 0; rr < IKF_NREL; ++rr) bsum += rv[rr] * rb[rr];
                        }
                        xv += bsum;
                    }
                }
                x[i] = xv;
                mloc = fmaxf(mloc, xv);
            }
            // online softmax; row j lives in lanes qc and qc + 16
            mloc = fmaxf(mloc, __shfl_xor(mloc, 16));
            const float mnew = fmaxf(m_run, mloc);
            const float corr = (mnew == -INFINITY) ? 1.0f : expf(m_run - mnew);
            float pv[8];
            float psum = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                pv[i] = (mnew == -INFINITY) ? 0.0f : expf(x[i] - mnew);
                psum += pv[i];
            }
            l_run = l_run * corr + psum;
            m_run = mnew;
#pragma unroll
            for (int db = 0; db < 8; ++db)
#pragma unroll
                for (int i = 0; i < 8; ++i) oacc[db][i] *= corr;

            // O^T[dim][row] += V^T[dim][key] . P^T[key][row], P folded with the V block scale
#pragma unroll
            for (int i = 0; i < 8; ++i) pv[i] *= vsc[i];       // V block scale folded into P
            const ikf_h8 pb = ikf_w_pack(pv);
            if (kVT) {
                // V build (wave-private sVc[g]): transposed codes and signs, stored to LDS. The first fence orders this
                // wave's PV reads of the previous tile's sVc before the stores; the second orders the stores before this
                // tile's PV reads.
                ikf_vb_ld<NKV, SC, HPB>(sVrG, g, lane + 32, VI[1], VS[1]);
                asm volatile("s_wait_dscnt 0x0" ::: "memory");   // this wave's LDS ops done (not the in-flight global prefetch)
                __builtin_amdgcn_wave_barrier();
#pragma unroll
                for (int it = 0; it < 2; ++it) {
                    const int item = lane + 32 * it;          // 64 items: chunk c (8 dims) x key group kg (4 keys)
                    const int c = item >> 2, kg = item & 3;
                    // even dims (low nibbles) and odd dims (high nibbles) of the 4 keys, byte-transposed: TE[b] / TO[b] byte kk
                    // = dim 2b / 2b+1 code of key kk
                    uint32_t E[4], O[4], TE[4], TO[4];
#pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        E[kk] = VI[it][kk] & 0x0F0F0F0Fu;
                        O[kk] = (VI[it][kk] >> 4) & 0x0F0F0F0Fu;
                    }
                    ikf_tr4_bytes(E[0], E[1], E[2], E[3], TE[0], TE[1], TE[2], TE[3]);
                    ikf_tr4_bytes(O[0], O[1], O[2], O[3], TO[0], TO[1], TO[2], TO[3]);
                    // Sw byte kk = sign byte of key kk; ikf_sgn4(Sw, e) puts sign bit e of each key at bit 4 of its byte
                    const uint32_t Sw = VS[it][0] | (VS[it][1] << 8) | (VS[it][2] << 16) | (VS[it][3] << 24);
#pragma unroll
                    for (int b = 0; b < 4; ++b) {   // dim 2b (low nibble) and dim 2b+1 (high nibble) of 4 keys in one dword
                        *(uint32_t *)&lds.u.t.sVc[wv][8 * c + 2 * b][4 * kg]     = TE[b] | ikf_sgn4(Sw, 2 * b);
                        *(uint32_t *)&lds.u.t.sVc[wv][8 * c + 2 * b + 1][4 * kg] = TO[b] | ikf_sgn4(Sw, 2 * b + 1);
                    }
                }
                asm volatile("s_wait_dscnt 0x0" ::: "memory");   // this wave's LDS ops done (not the in-flight global prefetch)
                __builtin_amdgcn_wave_barrier();
            }
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                const ikf_h8 vf = kVT
                    ? ikf_w_vfrag_codes(*(const uint2 *)&lds.u.t.sVc[wv][16 * db + qc][8 * half], tV)
                    : ikf_w_vfrag_direct<NKV, SC, HPB>(sVrG, 8 * half, g, 16 * db + qc, tV);
                oacc[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vf, pb, oacc[db]);
            }
        }
        __syncthreads();
    }

    // merge: group states of each (kv head, row) by exact log-sum-exp (groups in fixed order)
    const float l_tot = l_run + __shfl_xor(l_run, 16);   // both halves of row qc
    __syncthreads();                                     // tile reads done: the union is reused below
    if (half == 0) {
        lds.sMs[grp][g][qc] = m_run;
        lds.sLs[grp][g][qc] = l_tot;
    }
    __syncthreads();
    if (tid < NKV * 16) {
        const int gg = tid >> 4, qq = tid & 15;
        float M = -INFINITY;
#pragma unroll
        for (int gr = 0; gr < G; ++gr) M = fmaxf(M, lds.sMs[gr][gg][qq]);
        float Lm = 0.0f;
#pragma unroll
        for (int gr = 0; gr < G; ++gr) {
            const float mg = lds.sMs[gr][gg][qq];
            const float w  = (mg == -INFINITY) ? 0.0f : expf(mg - M);
            lds.sWg[gr][gg][qq] = w;
            Lm += w * lds.sLs[gr][gg][qq];
        }
        lds.sMs[0][gg][qq] = M;
        lds.sLs[0][gg][qq] = Lm;
    }
    __syncthreads();
#pragma unroll
    for (int gr = 0; gr < G; ++gr) {
        if (grp == gr) {
            const float w = lds.sWg[gr][g][qc];
#pragma unroll
            for (int db = 0; db < 8; ++db)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float * dst = &lds.u.sAcc[g][qc][16 * db + 8 * half + i];
                    if (gr == 0) *dst = w * oacc[db][i];
                    else         *dst += w * oacc[db][i];
                }
        }
        __syncthreads();
    }
    if (tid < NKV * 16) {
        const int gg = tid >> 4, qq = tid & 15;
        if (qq < NQ) {
            const int ta = qq / IKF_GQA;
            const int hh = gg * IKF_GQA + qq % IKF_GQA;
            const size_t idx = ((size_t)s * T + ta) * n_head + hh;
            ws_ml[idx * 2 + 0] = lds.sMs[0][gg][qq];
            ws_ml[idx * 2 + 1] = lds.sLs[0][gg][qq];
            for (int d = 0; d < IKF_HD; ++d) ws_acc[idx * IKF_HD + d] = lds.u.sAcc[gg][qq][d];
        }
    }
}

// kv_hpb = 1 WMMA split kernel: G * NKV waves per block (ikf_grp<NKV, 1>::G)
template <int SC, int NKV>
__global__ void __launch_bounds__((32 * NKV * ikf_grp<NKV, 1>::G))
ikf_attn_xs_grp_kernel(const ikf_attn_dec_wmma_args ar, int s_lo, int ns_grid) {
    __shared__ ikf_attn_grp_lds<SC, NKV, 1> s;
    rfp_vb vb = rfp_vb_hw();
    vb.x += s_lo;
    vb.gx = ns_grid;
    ikf_attn_grp_body<SC, NKV>(ar, vb, s);
}
