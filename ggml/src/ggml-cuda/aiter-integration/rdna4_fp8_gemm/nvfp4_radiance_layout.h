// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Brian Vargyas
// Ported from bkvargyas/r9700-stack @23c3665 r9700_vllm/kernels/moe.py (permute_fragments) and quant/nvfp4.py
// (prep_native_moe) (Apache-2.0). Modified: NVFP4 blob layout as host constexpr helpers for ggml block_nvfp4 input.
// nvfp4_radiance_layout.h -- host-side blob layout for radiance's native NVFP4 x FP8-WMMA path (gfx1201).
//
// Header-only, C++ only, NO HIP includes: usable from tests, the loader (src/llama-nvfp4-radiance.cpp) and
// the device .hip files alike. Contract C1 of NVFP4_PORT_PLAN.txt section 7; section 2.2 gives the arithmetic.
//
// Derivation of the W-fragment byte order (one expert matrix W[N][K], N % 16 == 0, K % 64 == 0):
//
//  Hardware constraint. v_wmma_f32_16x16x16_fp8_fp8_w32_gfx12 wants lane l of a wave to hold row (l & 15) and
//  k-bytes 8*(l >> 4) .. +7 of the B fragment (r9700-stack r9700_vllm/kernels/moe.py:118-124, permute_fragments
//  docstring). So the weight is permuted on the host into exactly that order and a wave reads its fragment as
//  32 contiguous dwords.
//
//  Reference permutation. moe.py:107-124 permute_fragments: packed [E][N][K/2] bytes (byte i of a row = elements
//  2i (low nibble) and 2i+1 (high nibble)) -> reshape [nt][16][ks][2][4] -> permute to [nt][ks][h][r][4] ->
//  lane = h*16 + r. Each lane's 4 bytes are one little-endian u32, so the 8 nibbles of one word are the 8
//  e2m1 codes of one 8-element K half. The kernel consumes one word per (nt, ks, lane) through
//  mxfp4_unpack8 (r9k_moe_mxfp4a8.hip:70-80), which places nibble j at output byte j (its out[0] selector
//  0x05010400 yields elements 0..3 in order), so nibble j of the word = element j of the half.
//
//  Our source is ggml block_nvfp4 (ggml-common.h:221-226): 64 elements per block, d[4] UE4M3 scales (one per
//  16-element sub-block s), qs[32]. Inside sub-block s, qs[s*8 + j] low nibble = element j and HIGH nibble =
//  element j+8 (ggml-quants.c:592-611, dequantize_row_nvfp4). This is NOT the adjacency order of moe.py, so
//  the repack re-indexes; the e2m1 code value per nibble is the same in both formats (kvalues_fp4,
//  ggml-common.h:1444-1447; magnitude index = low 3 bits, sign = bit 3).
//
//  Final order for group g = k/16 (g = 4*b + s for block b, sub-block s), row n, element kk = k%16:
//     word index  W32[((n/16)*(K/16) + g)*32 + lane]        lane = (kk/8)*16 + (n%16)
//     nibble      bits [4*(kk%8), 4*(kk%8)+3] of that word  = e2m1 code of element kk of row n, group g
//  Kernel addressing it matches: woff = ((nt*ksteps)*WAVE32 + lane)*4 bytes (r9k K:284) and the per-K-group
//  stride (WAVE32*4) bytes (K:357, K:391), i.e. word ((nt*KS + ks)*32 + lane). Upstream spelling for the
//  same thing: moe.py Nvfp4Experts docstring (:87-94) and prep_native_moe (quant/nvfp4.py:185-200).
//
//  Scales. moe.py:102 ws = scale16 transposed to [K/16][N]: byte index g*N + n. Kernel: Ws[g*N + soff] (K:313,
//  soff = wt*16 + nlane, K:285). Read as e4m3 by the NV path (K:334 __builtin_amdgcn_cvt_f32_fp8).
//  The byte 0x7F is NaN in e4m3fn and is never produced by quantizers; ggml decodes UE4M3 0x7F as 0
//  (ggml-impl.h:521-531). The repack therefore writes 0 for 0x7F; scale bytes with bit 7 set are rejected.
//
//  Global multiplier. kernel reads one fp32 per row (Wg, K:463/478 epilogue). moe.py:200 wg = 1/divisor is
//  the r9700 convention; ours is G[n] = scale2 (the stock '.scale' value, multiplied in as out = mmid*scale;
//  llama-graph.cpp:3228-3236), so no reciprocal. scale2 is broadcast to every row.
//
// Blob for one expert (all offsets bytes):
//   off_W = 0                              N*K/2                  fragment-order codes (above)
//   off_S = N*K/2                          (K/16)*N               e4m3 scales, index g*N + n
//   off_G = al256(off_S + (K/16)*N)        4*N (4 if G_SCALAR)    fp32 G[n] = scale2 (G_SCALAR: one fp32 = scale2)
//   P     = al256(off_G + 4*N)             per-expert stride (nb[2] of the tensor; 4 instead of 4*N if G_SCALAR)
//
// Checks (section 2.2): (N=2304,K=2304): off_S=2,654,208 off_G=2,985,984 P=2,995,200.
//                       (N=2304,K=1152): off_S=1,327,104 off_G=1,492,992 P=1,502,208.

#ifndef NVFP4_RADIANCE_LAYOUT_H
#define NVFP4_RADIANCE_LAYOUT_H

#include <cstddef>
#include <cstdint>

// Round up to a 256-byte multiple.
constexpr size_t nvfp4r_al256(size_t x) { return (x + 255) & ~(size_t)255; }

// Shape gate: N rows must fill whole 16-row WMMA tiles, K must hold whole 64-element ggml blocks.
constexpr bool nvfp4r_shape_ok(int N, int K) { return N > 0 && K > 0 && N % 16 == 0 && K % 64 == 0; }

// Byte offset of the scale region (see layout comment above).
constexpr size_t nvfp4r_off_s(int N, int K) { return (size_t)N * K / 2; }

// Byte offset of the fp32 global-multiplier region. Returns 0 if !shape_ok.
constexpr size_t nvfp4r_off_g(int N, int K) {
    return nvfp4r_shape_ok(N, K) ? nvfp4r_al256(nvfp4r_off_s(N, K) + (size_t)(K / 16) * N) : 0;
}

// G region element count: gs = false -> one fp32 per row (N); gs = true (RDNA4_NVFP4_G_SCALAR=1) -> one fp32 per
// expert matrix. The repack writes the same scale2 to every row, so the scalar holds exactly the same value.
constexpr size_t nvfp4r_g_count(int N, bool gs) { return gs ? 1 : (size_t)N; }

// Per-expert blob size = per-expert stride P (bytes). Returns 0 if !shape_ok.
constexpr size_t nvfp4r_packed_bytes(int N, int K, bool gs = false) {
    return nvfp4r_shape_ok(N, K) ? nvfp4r_al256(nvfp4r_off_g(N, K) + 4 * nvfp4r_g_count(N, gs)) : 0;
}

// ---- host-side index helpers (used by the reference repack/unpack and by the device kernels' comments) ----

// Number of 16-element K groups per row.
constexpr int nvfp4r_ngroups(int K) { return K / 16; }

// Index (in u32 words) into the W region for row n, group g, element kk in [0,16).
constexpr size_t nvfp4r_w_word(int K, int n, int g, int kk) {
    return ((size_t)(n / 16) * (size_t)nvfp4r_ngroups(K) + (size_t)g) * 32 +
           (size_t)((kk / 8) * 16 + (n % 16));
}

// Bit position of the e2m1 code of element kk in its W word (4 bits per element, element kk%8).
constexpr int nvfp4r_w_shift(int kk) { return 4 * (kk % 8); }

// Byte index into the S region for row n, group g.
constexpr size_t nvfp4r_s_index(int N, int g, int n) { return (size_t)g * N + n; }

// Index (in fp32 elements) into the G region for row n. With the scalar G (gs) every row reads element 0.
constexpr size_t nvfp4r_g_index(int n, bool gs) { return gs ? 0 : (size_t)n; }

// ---- 16-byte lane layout (W16) ----
// Same blob regions, sizes and fp32 G region as above; only the W and S byte orders inside their regions change.
// Group g = 4*q + c (q = quad of 16-K groups, c in [0,4); K % 64 == 0 so K/16 is a multiple of 4), tile t = n/16,
// row r = n%16, lane = (kk/8)*16 + r:
//   W word   ((t*(K/64) + q)*32 + lane)*4 + c       (the 4 words of one lane and quad are one 16-byte load)
//   S byte   ((t*(K/64) + q)*16 + r)*4 + c          (the 4 scales of one row and quad are one u32 load)
// The nibble order inside a word is unchanged (nvfp4r_w_shift).
constexpr size_t nvfp4r_w16_word(int K, int n, int g, int kk) {
    return (((size_t)(n / 16) * (size_t)(K / 64) + (size_t)(g / 4)) * 32 + (size_t)((kk / 8) * 16 + (n % 16))) * 4 +
           (size_t)(g % 4);
}
constexpr size_t nvfp4r_w16_s_index(int K, int g, int n) {
    return (((size_t)(n / 16) * (size_t)(K / 64) + (size_t)(g / 4)) * 16 + (size_t)(n % 16)) * 4 + (size_t)(g % 4);
}

// Host: RDNA4_NVFP4_W16=1 selects the W16 order for every repack of this process (and every consumer must then read
// it: rfp V2 MoE as RFP_E_NVFP4W, ik-moe as IKF_E_NVFP4W, the radiance decode/prefill kernels via this function).
#include <cstdlib>
inline bool nvfp4r_w16_env() {
    static const bool on = [] { const char* e = std::getenv("RDNA4_NVFP4_W16"); return e && e[0] == '1'; }();
    return on;
}

// Host: RDNA4_NVFP4_G_SCALAR unset = one fp32 G per expert matrix (default on); RDNA4_NVFP4_G_SCALAR=0 = one per row.
// Every consumer reads element nvfp4r_g_index(n, gs). Fixed per process, same as RDNA4_NVFP4_W16.
inline bool nvfp4r_gs_env() {
    static const bool on = [] { const char* e = std::getenv("RDNA4_NVFP4_G_SCALAR"); return !e || e[0] != '0'; }();
    return on;
}

#endif  // NVFP4_RADIANCE_LAYOUT_H
