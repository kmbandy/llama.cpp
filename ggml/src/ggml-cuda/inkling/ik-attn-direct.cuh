// ik-attn-direct.cuh -- LDS-free segment decode attention for the Inkling TP2 kv-head shard (NKV = 4), gfx1201 (wave32).
//
// Bit-identical to ikf_attn_wmma_seg_body<1, SC, NKV, 2, 0> (ik-attn-body.cuh) without its LDS staging: each wave (= one
// kv head g) loads its own K and V rows, scales and sign bytes straight from global memory into registers. No __shared__
// storage and no __syncthreads in the key loop. Included by ik-attn.cu after ik-attn-body.cuh (uses its helpers and types).
//
// Lane roles (block = 32 * NKV threads, wave wv = tid >> 5 = kv head g, lane = tid & 31, qc = lane & 15, half = lane >> 4):
//   query row j = qc (NQ = 3 * tn rows), token j / 3, query head 3 * g + j % 3.
//   K A-fragment: lane qc holds key qc of the tile (ring / clamped row exactly as ikf_w_issue).
//   V A-fragment: 4 spans of 32 dims, from one transpose load per span (ikf_tr_load8 + ikf_tr_keys8), see the V path below.

#pragma once

#include <hip/hip_runtime.h>
#include <stdint.h>

typedef int v2i32 __attribute__((ext_vector_type(2)));   // same type as aiter-integration trfeed_kernels.h (identical redeclaration)

// gfx12 global transpose-load, 8-bit element / b64 form (one wave32 lane gets 8 bytes). Same wrapper as tr_load8 in
// aiter-integration/rdna4_fp8_gemm/bench/trfeed_kernels.h. The builtin exists only for gfx1201: other offload archs in the
// same fat binary get a zero stub (their results are wrong; this path is for gfx1201 only).
#if defined(__gfx1201__) || !defined(__HIP_DEVICE_COMPILE__)
__device__ __forceinline__ v2i32 ikf_tr_load8(const uint8_t * p) {
    auto g = reinterpret_cast<__attribute__((address_space(1))) v2i32 *>(
                 reinterpret_cast<uintptr_t>(const_cast<uint8_t *>(p)));
    return __builtin_amdgcn_global_load_tr_b64_v2i32(g);
}
#else
__device__ __forceinline__ v2i32 ikf_tr_load8(const uint8_t * p) {
    (void) p;
    v2i32 z = { 0, 0 };
    return z;
}
#endif

// Swap fix-up of one transpose load (gfx1201 transpose layout; spec: /home/kmbandy/scratch/inkling-cache/direct/SPEC.txt):
// lane L receives 8 slots t = 0..7 (r.x = slots 0..3, r.y = slots 4..7, one byte each). Lane L has bit3 = 0 or 1 and holds
// byte column n0 = L & 7 (+ 8 * bit3 for the odd slots); the partner L ^ 8 holds the other 4 keys of the same column.
// After the exchange lane L holds byte column n = L & 15 for the 8 keys 8 * half + j, j = 0..7:
//   result.x byte j = byte of key 8 * half + j, j = 0..3;   result.y byte j = key 8 * half + 4 + j.
// Keys of the 16-key tile: lane L (bit3 = 0) has slots of keys 0,1,4,5 (+8 if bit4) and receives keys 2,3,6,7 from L ^ 8.
//
// Lane-only selectors (b3 = (lane & 8) != 0), computed once per wave outside the key loop.
struct ikf_xk8_sel { uint32_t keep, send, cx, cy; };
static __device__ __forceinline__ ikf_xk8_sel ikf_xk8_make(int lane) {
    const bool b3 = ((lane >> 3) & 1) != 0;
    ikf_xk8_sel s;
    s.keep = b3 ? 0x07050301u : 0x06040200u;   // keep = b3 ? O : E
    s.send = b3 ? 0x06040200u : 0x07050301u;   // send = b3 ? E : O
    s.cx   = b3 ? 0x01000504u : 0x05040100u;
    s.cy   = b3 ? 0x03020706u : 0x07060302u;
    return s;
}
//
// Derivation (perm(a, b, sel): result byte i = byte sel_i of {a:b}, bytes 0-3 = b, bytes 4-7 = a. r.x holds slots 0-3 and
// r.y slots 4-7, so perm(ry, rx, sel) selects slots directly.) E = perm(ry, rx, 0x06040200) = [s0 s2 s4 s6], O = [s1 s3 s5 s7].
// The old recv = __shfl_xor(send, 8) is the partner's send (partner has the opposite b3). The DPP row_xmask:8 move reads
// lane L ^ 8 of the same 16-lane row, so it gives the same recv.
// b3 = 0: old cb.x = perm(recv, keep, 0x05040100) = [keep0 keep1 recv0 recv1]; new cx = 0x05040100, same select, same operands.
//         old cb.y = perm(recv, keep, 0x07060302) = [keep2 keep3 recv2 recv3]; new cy = 0x07060302, same.
// b3 = 1: old cb.x = perm(keep, recv, 0x05040100) = [recv0 recv1 keep0 keep1]. New cx = 0x01000504 with (recv, keep):
//         bytes [04 05 00 01] = [recv0 recv1 keep0 keep1]. Same.
//         old cb.y = perm(keep, recv, 0x07060302) = [recv2 recv3 keep2 keep3]. New cy = 0x03020706 with (recv, keep):
//         bytes [06 07 02 03] = [recv2 recv3 keep2 keep3]. Same.
static __device__ __forceinline__ uint2 ikf_tr_keys8(v2i32 r, const ikf_xk8_sel & s) {
    const uint32_t rx = (uint32_t) r.x, ry = (uint32_t) r.y;
    const uint32_t keep = __builtin_amdgcn_perm(ry, rx, s.keep);
    const uint32_t send = __builtin_amdgcn_perm(ry, rx, s.send);
    // row_xmask:8 (dpp_ctrl 0x168): lane L reads send of lane L ^ 8 (same 16-lane row). All lanes active: old = 0 unused.
    const uint32_t recv = (uint32_t) __builtin_amdgcn_update_dpp(0, (int) send, 0x168, 0xF, 0xF, false);
    uint2 cb;
    cb.x = __builtin_amdgcn_perm(recv, keep, s.cx);
    cb.y = __builtin_amdgcn_perm(recv, keep, s.cy);
    return cb;
}

// ikf_w_kfrag with its two memory reads replaced by arguments: idx_word = the 4 index bytes of chunk c (byte q = index byte q),
// sign_byte = the sign byte of chunk c. SC has no effect on the register form (kept for the call-site signature).
template <int SC>
static __device__ __forceinline__ ikf_h8 ikf_w_kfrag_reg(uint32_t idx_word, uint32_t sign_byte, const ikf_rtab & t) {
    const uint32_t sg = sign_byte;
    const uint32_t B  = idx_word;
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

// Ring / clamped row of key k (0..15) of the tile at p0, exactly as ikf_w_issue computes it for its row k. cap = 0: full
// layer (row = position). Requires p0 < kend.
static __device__ __forceinline__ int ikf_direct_row(int p0, int kend, int cap, int k) {
    const int rowc = (p0 + k < kend) ? k : (kend - 1 - p0);   // out of range: last key of this tile range
    if (cap == 0) return p0 + rowc;
    if (cap >= IKF_DEC_KT) {
        int rr = (p0 % cap) + rowc;
        rr -= (rr >= cap) ? cap : 0;
        return rr;
    }
    return (p0 + rowc) % cap;
}

// Per-tile global loads of the direct body: everything that depends only on p0 and the lane (the rel_bias reads stay in
// the compute part). The struct holds raw loaded values only: ikf_dir_load does no ALU on loaded data, so its loads stay
// in flight until the compute part consumes them. The swap fix-up (ikf_tr_keys8, __shfl_xor) and all decoding happen there.
// K part of one tile (18 VGPRs): consumed by the QK^T WMMAs.
struct ikf_dir_kt {
    uint32_t kidx[8];   // index word of K chunk c = 2 * kk + half (ikf_ld_idx4)
    uint32_t ksg[4];    // dwords 0..3 = the 16 sign bytes of the key's sign field (sign byte c = 2 * kk + half is in ksg[c >> 2])
    uint32_t ksl[2];    // K scale bytes 0, 1
};
// V part of one tile (16 VGPRs): consumed by the V scale extraction and the PV transpose windows.
struct ikf_dir_vt {
    v2i32    cbw[5];    // V index transpose windows (raw, before ikf_tr_keys8)
    v2i32    sbw[2];    // V sign transpose windows (raw, before ikf_tr_keys8)
    uint32_t vsl[2];    // V scale bytes 0, 1
};

// fp16 scale from its two raw bytes: the same expression as ikf_ml8_scale_b (p[0] | p[1] << 8).
static __device__ __forceinline__ float ikf_dir_scale(uint32_t b0, uint32_t b1) {
    const uint16_t sb = (uint16_t) (b0 | (b1 << 8));
    __half hs;
    __builtin_memcpy(&hs, &sb, sizeof(uint16_t));
    return __half2float(hs);
}

// Loads of the tile at p0 for this lane (K: lane qc = key qc; V: transpose lane). Same row / clamp / ring logic as the
// tile's compute used before the double buffer. Called only when the wave is active (wave-uniform).
// Sign field: always 4 dwords. This relies on the SC == 2 layout (the only one the direct kernel is instantiated with):
// ROW = 328 and the sign field of head g at base(g) + sgn(g) in {132, 148, 296, 312} are all 4-byte aligned, so with a
// 4-aligned kc (already required by the ikf_ld_idx4 dword reads) every sign-field dword load is aligned.
static_assert(ikf_ml8_row<4, 2, 2>::ROW % 4 == 0, "ik-attn-direct: sign dword loads need a 4-byte aligned row");

// K part of the tile at p0: lane qc = key qc, chunks c = 2 * kk + half (index words, sign bytes, K scale bytes).
// Same row / clamp / ring logic as before. Called only when the wave is active (wave-uniform); no ALU on loaded data.
template <int SC, int NKV>
static __device__ __forceinline__ void ikf_dir_load_k(ikf_dir_kt & t, const uint8_t * __restrict__ kc, int p0, int kend, int kcap,
                                                      int g, int lane) {
    using L = ikf_ml8_hd<SC, 2>;
    constexpr int ROWN = ikf_ml8_row<NKV, SC, 2>::ROW;
    const int qc = lane & 15, half = lane >> 4;
    const int rq = ikf_direct_row(p0, kend, kcap, qc);
    const uint8_t * krow = kc + (size_t) rq * ROWN + L::base(g);
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        t.kidx[kk] = ikf_ld_idx4<SC, 2>(krow + L::idx(g) + 4 * (2 * kk + half));
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) t.ksg[q] = *(const uint32_t *)(krow + L::sgn(g) + 4 * q);
    t.ksl[0] = *(const uint8_t *)(krow + L::scl(g));
    t.ksl[1] = *(const uint8_t *)(krow + L::scl(g) + 1);
}

// V part of the tile at p0: transpose windows (lane reads tile key (lane >> 1)) and the V scale of key qc (row of key qc,
// as before). Same addressing as before. Called only when the wave is active (wave-uniform).
template <int SC, int NKV>
static __device__ __forceinline__ void ikf_dir_load_v(ikf_dir_vt & t, const uint8_t * __restrict__ vc, int p0, int kend, int kcap,
                                                      int g, int lane, int nvw, int nsw, int ioff, int soff) {
    using L = ikf_ml8_hd<SC, 2>;
    constexpr int ROWN = ikf_ml8_row<NKV, SC, 2>::ROW;
    const int qc = lane & 15;
    const int rq = ikf_direct_row(p0, kend, kcap, qc);
    const int rk = ikf_direct_row(p0, kend, kcap, lane >> 1);
    const uint8_t * vlane = vc + (size_t) rk * ROWN + L::base(g) + 8 * (lane & 1);
    const uint8_t * vsp = vc + (size_t) rq * ROWN + L::base(g) + L::scl(g);
    t.vsl[0] = *(const uint8_t *) vsp;
    t.vsl[1] = *(const uint8_t *) (vsp + 1);
    const v2i32 z = { 0, 0 };
#pragma unroll
    for (int w = 0; w < 5; ++w) {
        if (w < nvw) t.cbw[w] = ikf_tr_load8(vlane + ioff + 16 * w);
        else         t.cbw[w] = z;
    }
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        if (w < nsw) t.sbw[w] = ikf_tr_load8(vlane + soff + 16 * w);
        else         t.sbw[w] = z;
    }
}

// ---- IKF_ATT_DIRECT_ABL helpers (timing ablations only; referenced only under if constexpr (ABL & bit)) ----
// ABL 1: K fragment from the raw index word / sign byte (no decode).
static __device__ __forceinline__ ikf_h8 ikf_dir_raw_kfrag(uint32_t idx_word, uint32_t sign_byte) {
    ikf_u32x4 w;
    w[0] = idx_word; w[1] = sign_byte; w[2] = idx_word ^ sign_byte; w[3] = idx_word + sign_byte;
    return __builtin_bit_cast(ikf_h8, w);
}
// ABL 2: V fragment from the raw code pair (no decode).
static __device__ __forceinline__ ikf_h8 ikf_dir_raw_vfrag(uint2 c) {
    ikf_u32x4 w;
    w[0] = c.x; w[1] = c.y; w[2] = c.x; w[3] = c.y;
    return __builtin_bit_cast(ikf_h8, w);
}
// ABL 16: fold every loaded word of a tile part into one value (keeps the loads alive).
static __device__ __forceinline__ uint32_t ikf_dir_fold_k(const ikf_dir_kt & t) {
    uint32_t a = t.ksl[0] ^ t.ksl[1];
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) a ^= t.kidx[kk];
#pragma unroll
    for (int q = 0; q < 4; ++q) a ^= t.ksg[q];
    return a;
}
static __device__ __forceinline__ uint32_t ikf_dir_fold_v(const ikf_dir_vt & t) {
    uint32_t a = t.vsl[0] ^ t.vsl[1];
#pragma unroll
    for (int w = 0; w < 5; ++w) a ^= (uint32_t) t.cbw[w].x ^ (uint32_t) t.cbw[w].y;
#pragma unroll
    for (int w = 0; w < 2; ++w) a ^= (uint32_t) t.sbw[w].x ^ (uint32_t) t.sbw[w].y;
    return a;
}
// ABL 8: tile part filled from the loop index instead of global memory (no loads).
static __device__ __forceinline__ void ikf_dir_fake_k(ikf_dir_kt & t, int p0, int lane) {
    const uint32_t b = (uint32_t) p0 * 0x9E3779B1u + (uint32_t) lane;
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) t.kidx[kk] = b ^ (0x01010101u * (uint32_t) (kk + 1));
#pragma unroll
    for (int q = 0; q < 4; ++q) t.ksg[q] = b * (uint32_t) (q + 3);
    t.ksl[0] = b & 0xFFu;
    t.ksl[1] = (b >> 8) & 0xFFu;
}
static __device__ __forceinline__ void ikf_dir_fake_v(ikf_dir_vt & t, int p0, int lane) {
    const uint32_t b = (uint32_t) p0 * 0x85EBCA77u + (uint32_t) lane * 0x9E3779B1u;
#pragma unroll
    for (int w = 0; w < 5; ++w) {
        const v2i32 v = { (int) (b ^ (0x01010101u * (uint32_t) (w + 1))), (int) (b + (uint32_t) w) };
        t.cbw[w] = v;
    }
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        const v2i32 v = { (int) (b ^ (uint32_t) (w + 7)), (int) (b * (uint32_t) (w + 5)) };
        t.sbw[w] = v;
    }
    t.vsl[0] = b & 0xFFu;
    t.vsl[1] = (b >> 8) & 0xFFu;
}
// Dispatch: ABL & 8 fills from the loop index, otherwise the real global loads (ABL = 0 compiles to the plain loads).
template <int SC, int NKV, int ABL>
static __device__ __forceinline__ void ikf_dir_fill_k(ikf_dir_kt & t, const uint8_t * __restrict__ kc, int p0, int kend, int kcap,
                                                      int g, int lane) {
    if constexpr (ABL & 8) ikf_dir_fake_k(t, p0, lane);
    else                   ikf_dir_load_k<SC, NKV>(t, kc, p0, kend, kcap, g, lane);
}
template <int SC, int NKV, int ABL>
static __device__ __forceinline__ void ikf_dir_fill_v(ikf_dir_vt & t, const uint8_t * __restrict__ vc, int p0, int kend, int kcap,
                                                      int g, int lane, int nvw, int nsw, int ioff, int soff) {
    if constexpr (ABL & 8) ikf_dir_fake_v(t, p0, lane);
    else                   ikf_dir_load_v<SC, NKV>(t, vc, p0, kend, kcap, g, lane, nvw, nsw, ioff, soff);
}

// Segment body without LDS: NKV = 4 (TP2 shard), HPB = 2, NT = 1. Query tokens tb .. tb+tn-1 against the KV of one sequence,
// kc / vc already offset to that sequence. Same semantics and operation order as ikf_attn_wmma_seg_body<1, SC, NKV, 2, 0>.
// MIS = (head field misaligned, sh != 0); see the dispatcher above.
template <int SC, int NKV, int ABL, bool MIS = false>
__device__ __forceinline__ void ikf_attn_seg_direct_inner(const ikf_attn_dec_wmma_args & ar, const uint8_t * __restrict__ kc,
                                                          const uint8_t * __restrict__ vc, int tb, int tn, const rfp_vb & vb) {
    static_assert(NKV == 4, "ik-attn-direct: TP2 kv-head shard only (NKV = 4)");
    static_assert(SC == 2, "ik-attn-direct: production ml8_4 layout only (SC = 2)");
    constexpr int HPB = 2;
    constexpr int KT  = IKF_DEC_KT;                  // 16 keys per tile = one WMMA key block
    constexpr int ROWN = ikf_ml8_row<NKV, SC, HPB>::ROW;
    using L = ikf_ml8_hd<SC, HPB>;

    const float * __restrict__ q = ar.q;
    const float * __restrict__ r = ar.r;
    const float * __restrict__ rel_bias = ar.rel_bias;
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
    int kps = ar.kps;
    const float scale = ar.scale;
    const int kcap = is_swa ? cap : 0;               // ring capacity of this layer (0 = full layer, row = position)

    const int s    = vb.x;              // key split
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int g    = (tid >> 5) % NKV;  // kv head = wave (NT = 1)
    const int qc   = lane & 15, half = lane >> 4;
    const int NQ   = IKF_GQA * tn;      // query rows per kv head (<= 16)
    const int j    = qc;                // query row of this lane (NT = 1)
    const bool vt  = j < NQ;
    const bool active = NQ > 0;         // wave-uniform
    const int tk   = vt ? j / IKF_GQA : 0;
    const int ta   = tb + tk;
    const int hq   = g * IKF_GQA + (vt ? j % IKF_GQA : 0);

    // Head field alignment (wave-uniform). sh = 4 when the head's index field starts at 4 mod 8 (then the transpose
    // windows are shifted by -4 so every address is 8-byte aligned). Offsets are relative to vlane (includes base(g)).
    const int sh   = (L::base(g) + L::idx(g)) & 7;   // MIS == (sh != 0), resolved by the dispatcher below the body
    const int ioff = L::idx(g) - (MIS ? 4 : 0);   // index windows: ioff + 16 * w
    const int soff = L::sgn(g) - sh;              // sign windows: soff + 16 * w
    constexpr int nvw = MIS ? 5 : 4;              // compile-time window counts (the loaders' w < nvw folds)
    constexpr int nsw = MIS ? 2 : 1;

    // Loop-invariant lane math (R3 / R7): xor-8 key-exchange selectors, shuffle base of the key-scale gathers, and the
    // V sign-gather source lane / window selects per sp (all lane-only, so computed once here).
    const ikf_xk8_sel xks = ikf_xk8_make(lane);
    const int kb  = 8 * half;
    const int bn  = MIS ? ((qc - 4) & 15) : qc;   // V code column of this lane
    const int e0  = 2 * (bn & 3);                 // sign bit of parity p = 0 (bit e0 + p)
    int  sg_src[4];
    bool sg_w1[4], cb_w1[4];
#pragma unroll
    for (int sp = 0; sp < 4; ++sp) {
        const int tcol = 4 * sp + (bn >> 2) + sh;
        sg_src[sp] = (lane & 16) | (tcol & 15);   // lane holding sign window column tcol & 15
        sg_w1[sp]  = MIS && tcol >= 16;           // sign window 1 (misaligned only; false when !MIS)
        cb_w1[sp]  = MIS && qc < 4;              // misaligned: code window sp + 1 (false when !MIS)
    }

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
    kps = ikf_kps_resolve(kps, !is_swa && ar.k_lo > 0 ? max(1, ptmax + 1 - kbeg) : ptmax + 1);
    const int kstart = kbeg + s * kps;
    const int kend   = min(min(ptmax + 1, !is_swa && ar.k_hi > 0 ? ar.k_hi : 0x7fffffff), kstart + kps);

    // rows of lanes with !vt are read unconditionally from row 0 (always valid) and masked by vt
    const int ta_c = vt ? ta : 0;
    const int pt_r = pos[ta_c];
    const int pt  = vt ? pt_r : -1;
    const int lo  = (vt && is_swa) ? max(0, pt - window + 1) : 0;

    const float * rrow = r + ((size_t)ta_c * n_head + hq) * IKF_NREL;   // this row's rel-bias mix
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
    ikf_f8 oacc[8];                                  // oacc[2 * s + p]: dims 32 * s + 2 * rho + p, rho = 8 * half + i
#pragma unroll
    for (int a = 0; a < 8; ++a)
#pragma unroll
        for (int i = 0; i < 8; ++i) oacc[a][i] = 0.0f;

    // Single-buffer phase pipeline. kbuf / vbuf each hold one tile part: kbuf is refilled with tile p0 + KT right after the QK
    // WMMAs of tile p0, vbuf right after the PV WMMAs of tile p0. The last tile issues no load (have1 false).
    ikf_dir_kt kbuf;
    ikf_dir_vt vbuf;
    if (active && kstart < kend) {
        ikf_dir_fill_k<SC, NKV, ABL>(kbuf, kc, kstart, kend, kcap, g, lane);
        ikf_dir_fill_v<SC, NKV, ABL>(vbuf, vc, kstart, kend, kcap, g, lane, nvw, nsw, ioff, soff);
    }
    if constexpr (ABL & 16) {   // loads only (timing): all loaded words folded into oacc[0][0]; no decode / WMMA / softmax
        uint32_t lacc = 0;
        for (int p0 = kstart; p0 < kend; p0 += KT) {
            const bool have1 = p0 + KT < kend;
            if (active) {
                lacc ^= ikf_dir_fold_k(kbuf);
                if (have1) ikf_dir_fill_k<SC, NKV, ABL>(kbuf, kc, p0 + KT, kend, kcap, g, lane);
                lacc ^= ikf_dir_fold_v(vbuf);
                if (have1) ikf_dir_fill_v<SC, NKV, ABL>(vbuf, vc, p0 + KT, kend, kcap, g, lane, nvw, nsw, ioff, soff);
            }
        }
        oacc[0][0] = __uint_as_float(lacc);
    }
    for (int p0 = (ABL & 16) ? kend : kstart; p0 < kend; p0 += KT) {
        const bool have1 = p0 + KT < kend;                 // wave-uniform
        if (active) {
            // ---- K of tile p0 (kbuf): sign byte of chunk c = 2 * kk + half, K scale of key qc ----
            // sign byte of chunk c = 2 * kk + half: word c >> 2 = kk >> 1 and byte c & 3 = 2 * (kk & 1) + half. kk is a
            // compile-time index (unrolled), so every kbuf.ksg access is a fixed register; only the shift amount depends on half.
            uint32_t ksg[8];
#pragma unroll
            for (int kk = 0; kk < 8; ++kk)
                ksg[kk] = (kbuf.ksg[kk >> 1] >> (8 * (2 * (kk & 1) + half))) & 0xFFu;
            const float ks_l = ikf_dir_scale(kbuf.ksl[0], kbuf.ksl[1]);
            float ksc[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) ksc[i] = __shfl(ks_l, kb + i);

            // ---- QK^T: S^T[key][row] = K . Q^T, 8 WMMAs over the 8 chunks of 16 dims ----
            ikf_f8 sacc;
#pragma unroll
            for (int i = 0; i < 8; ++i) sacc[i] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                ikf_h8 af;
                if constexpr (ABL & 1) af = ikf_dir_raw_kfrag(kbuf.kidx[kk], ksg[kk]);   // ABL 1: no K decode
                else                   af = ikf_w_kfrag_reg<SC>(kbuf.kidx[kk], ksg[kk], tK);
                sacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, qf[kk], sacc);
            }
            // kbuf is consumed: the K part of tile p0 + KT is in flight during logits, softmax and PV
            if (have1) ikf_dir_fill_k<SC, NKV, ABL>(kbuf, kc, p0 + KT, kend, kcap, g, lane);

            // logits of keys p0 + 8*half + i for row j; bias unscaled
            // Far-interior fast path (exact): same expression as the reference (ABL = 0 branch).
            const bool far_tile = !is_swa && (p0 + KT <= kend) && (p0 + KT - 1 + extent <= ptmin);
            float x[8];
            float mloc = -INFINITY;
            if (far_tile) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    // R5: no vt select. !vt lanes only feed their own column (row j = qc): the max / l sums pair lanes qc and
                    // qc + 16 (same row), WMMA output column n depends only on column n, and ws_* stores are vt-guarded.
                    x[i] = scale * ksc[i] * sacc[i];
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
                    if (vt && p < kend && p >= lo && p <= pt) {
                        xv = scale * ksc[i] * sacc[i];
                        const int dd = pt - p;                           // >= 0
                        if (dd < extent) {
                            // non-staged rel-bias read (no sRel in this variant; same values as the staged window)
                            float bsum = 0.0f;
                            const float * rb = rel_bias + (size_t)dd * IKF_NREL;
#pragma unroll
                            for (int rr = 0; rr < IKF_NREL; ++rr) bsum += rv[rr] * rb[rr];
                            xv += bsum;
                        }
                    }
                    x[i] = xv;
                    mloc = fmaxf(mloc, xv);
                }
            }
            // online softmax; row j lives in lanes qc and qc + 16. R4: permlanex16 with identity selectors (lo 0x76543210,
            // hi 0xfedcba98) gives lane i of each 16-lane row the value of lane i of the other row, i.e. lane ^ 16 (wave32).
            const float mloc_o = __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(
                __builtin_bit_cast(int, mloc), __builtin_bit_cast(int, mloc), 0x76543210, 0xfedcba98, false, false));
            mloc = fmaxf(mloc, mloc_o);
            const float mnew = fmaxf(m_run, mloc);
            // R6: compute-then-select (same values; expf of the discarded branch is harmless)
            const float corr_e = expf(m_run - mnew);
            const float corr = (mnew == -INFINITY) ? 1.0f : corr_e;
            float pv[8];
            if constexpr (ABL & 4) {
                // ABL 4: no softmax; p = raw score, l keeps summing (no expf, no max, no corr)
                float psum = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    pv[i] = x[i];
                    psum += pv[i];
                }
                l_run += psum;
            } else {
            float psum = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float e = expf(x[i] - mnew);
                pv[i] = (mnew == -INFINITY) ? 0.0f : e;
                psum += pv[i];
            }
            l_run = l_run * corr + psum;
            m_run = mnew;
            if constexpr (!(ABL & 32)) {   // ABL 32: skip the oacc rescale
#pragma unroll
                for (int a = 0; a < 8; ++a)
#pragma unroll
                    for (int i = 0; i < 8; ++i) oacc[a][i] *= corr;
            }
            }   // ABL & 4

            // ---- V of tile p0 (vbuf): V scale of key qc and the swap fix-up of the transpose windows (collective shuffles;
            // the count is wave-uniform). Aligned head: 4 index windows and 1 sign window. Misaligned head: 5 and 2, shifted
            // by -4. vbuf is consumed here; its next load is issued after the PV WMMAs below. ----
            const float vs_l = ikf_dir_scale(vbuf.vsl[0], vbuf.vsl[1]);
            uint2 cbw[5];
#pragma unroll
            for (int w = 0; w < 5; ++w) {
                cbw[w] = make_uint2(0u, 0u);
                if (w < nvw) cbw[w] = ikf_tr_keys8(vbuf.cbw[w], xks);
            }
            uint2 sbw[2] = { make_uint2(0u, 0u), make_uint2(0u, 0u) };   // sbw[w] column (lane & 15) of sign window w
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                if (w < nsw) sbw[w] = ikf_tr_keys8(vbuf.sbw[w], xks);
            }

            // O^T[dim][row] += V^T[dim][key] . P^T[key][row], P folded with the V block scale
            float vsc[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) vsc[i] = __shfl(vs_l, kb + i);
#pragma unroll
            for (int i = 0; i < 8; ++i) pv[i] *= vsc[i];       // V block scale folded into P
            const ikf_h8 pb = ikf_w_pack(pv);

            // V A-fragments: 4 spans of 32 dims. Row qc of span sp, parity p holds dim 32 * sp + 2 * bn + p, where
            // bn = qc (aligned) or (qc - 4) & 15 (misaligned). Dim d sign = bit (d & 7) of sign byte d >> 3.
#pragma unroll
            for (int sp = 0; sp < 4; ++sp) {
                // misaligned: row qc >= 4 takes window sp, qc < 4 takes window sp + 1 (column qc holds byte bn of that window)
                const uint2 cb = (MIS && cb_w1[sp]) ? cbw[sp + 1] : cbw[sp];
                // sign byte j = 4 * sp + (bn >> 2) sits in sign window (j + sh) >> 4 at column (j + sh) & 15, held by
                // lane (lane & 16) | column (sg_src, hoisted)
                const int src = sg_src[sp];
                uint32_t s0 = __shfl(sbw[0].x, src);       // sign bytes of keys 8*half + 0..3 of that column
                uint32_t s1 = __shfl(sbw[0].y, src);       // keys 8*half + 4..7
                if constexpr (MIS) {   // misaligned only: second sign window (no shuffles in the aligned instantiation)
                    const uint32_t t0 = __shfl(sbw[1].x, src);
                    const uint32_t t1 = __shfl(sbw[1].y, src);
                    if (sg_w1[sp]) { s0 = t0; s1 = t1; }
                }
                uint2 c0, c1;   // codes: byte = nibble | sign << 4 for keys 0..3 (.x) and 4..7 (.y)
                c0.x = (cb.x & 0x0F0F0F0Fu) | (((s0 >> e0) & 0x01010101u) << 4);
                c0.y = (cb.y & 0x0F0F0F0Fu) | (((s1 >> e0) & 0x01010101u) << 4);
                c1.x = ((cb.x >> 4) & 0x0F0F0F0Fu) | (((s0 >> (e0 + 1)) & 0x01010101u) << 4);
                c1.y = ((cb.y >> 4) & 0x0F0F0F0Fu) | (((s1 >> (e0 + 1)) & 0x01010101u) << 4);
                ikf_h8 vf0, vf1;
                if constexpr (ABL & 2) {   // ABL 2: no V decode
                    vf0 = ikf_dir_raw_vfrag(c0);
                    vf1 = ikf_dir_raw_vfrag(c1);
                } else {
                    vf0 = ikf_w_vfrag_codes(c0, tV);   // dims 32 * sp + 2 * qc
                    vf1 = ikf_w_vfrag_codes(c1, tV);   // dims 32 * sp + 2 * qc + 1
                }
                oacc[2 * sp]     = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vf0, pb, oacc[2 * sp]);
                oacc[2 * sp + 1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vf1, pb, oacc[2 * sp + 1]);
            }
            // vbuf is consumed: the V part of tile p0 + KT is in flight during the next tile's QK and softmax
            if (have1) ikf_dir_fill_v<SC, NKV, ABL>(vbuf, vc, p0 + KT, kend, kcap, g, lane, nvw, nsw, ioff, soff);
        }
    }

    // partials: D row rho = 8 * half + i of block 2 * sp + p holds dim 32 * sp + 2 * b(rho) + p, b = rho or (rho - 4) & 15
    const float l_tot = l_run + __shfl_xor(l_run, 16);
    if (vt) {
        const size_t idx = ((size_t)s * T + ta) * n_head + hq;
        if (half == 0) {
            ws_ml[idx * 2 + 0] = m_run;
            ws_ml[idx * 2 + 1] = l_tot;
        }
#pragma unroll
        for (int sp = 0; sp < 4; ++sp) {
            const ikf_f8 o0 = oacc[2 * sp], o1 = oacc[2 * sp + 1];
            float * dst = ws_acc + idx * IKF_HD + 32 * sp;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rho = 8 * half + i;
                const int bb  = MIS ? ((rho - 4) & 15) : rho;
                *(float2 *)(dst + 2 * bb) = make_float2(o0[i], o1[i]);   // dims (2 * bb, 2 * bb + 1) of span sp
            }
        }
    }
}

// Dispatcher: mis = (sh != 0) depends only on the kv head g = wave index, so it is wave-uniform. It is resolved here, once per
// kernel call, and each instantiation of the inner body gets MIS as a compile-time constant: no runtime selects on mis remain
// in the key loop, and the aligned instantiation has no misaligned-only shuffles.
template <int SC, int NKV, int ABL = 0>
__device__ __forceinline__ void ikf_attn_seg_direct_body(const ikf_attn_dec_wmma_args & ar, const uint8_t * __restrict__ kc,
                                                         const uint8_t * __restrict__ vc, int tb, int tn, const rfp_vb & vb) {
    using L = ikf_ml8_hd<SC, 2>;
    const int g  = (threadIdx.x >> 5) % NKV;      // same kv head as in the inner body
    const int sh = (L::base(g) + L::idx(g)) & 7;  // same sh as in the inner body
    if (sh != 0) ikf_attn_seg_direct_inner<SC, NKV, ABL, true>(ar, kc, vc, tb, tn, vb);
    else         ikf_attn_seg_direct_inner<SC, NKV, ABL, false>(ar, kc, vc, tb, tn, vb);
}

// body of the LDS-free segment kernel: same prologue as ikf_attn_seg_wmma_nkv_kernel (ik-attn.cu), no __shared__ and no
// IKF_KST_GUARD. Block = 32 * NKV threads, one wave per kv head.
template <int SC, bool FUSE, int NKV, int ABL = 0>
__global__ void __launch_bounds__(32 * NKV)
ikf_attn_seg_direct_nkv_kernel(const float * __restrict__ q, const float * __restrict__ r, const float * __restrict__ rel_bias,
                               const uint8_t * __restrict__ kc, const uint8_t * __restrict__ vc,
                               const uint8_t * __restrict__ lut_k, const uint8_t * __restrict__ lut_v,
                               const int32_t * __restrict__ pos, float * __restrict__ ws_acc, float * __restrict__ ws_ml,
                               int T, int cap, int is_swa, int window, int extent, int n_head, int kps, float scale,
                               const int32_t * __restrict__ ms,
                               int k_lo, int k_hi) {
    static_assert(NKV == 4, "ik-attn-direct: TP2 kv-head shard only (NKV = 4)");
    static_assert(SC == 2, "ik-attn-direct: production ml8_4 layout only (SC = 2)");
    const int t  = blockIdx.y;
    const int g0 = ms[IKF_MS_T + t], gn = ms[2 * IKF_MS_T + t];
    if (g0 != t || gn * IKF_GQA > 16) return;   // block-uniform
    const size_t off = (size_t) ms[t] * cap * ikf_ml8_row<NKV, SC, 2>::ROW;
    ikf_attn_dec_wmma_args ar{q, r, rel_bias, kc, vc, lut_k, lut_v, pos, ws_acc, ws_ml, T, cap, is_swa, window, extent, n_head, kps, scale, ms, k_lo, k_hi};
    if (FUSE) ikf_attn_seg_fuse_kps(ar, pos, g0, gn, is_swa, window, (int) gridDim.x);
    ikf_attn_seg_direct_body<SC, NKV, ABL>(ar, kc + off, vc + off, g0, gn, rfp_vb_hw());
}
