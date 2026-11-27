// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Brian Vargyas
// ml8fp8_moe_layout.h -- host-side blob layout for the ML8_FP8 MoE path on gfx1201 (contract M1 of
// ML8FP8_MOE_PLAN.txt). Modelled 1:1 on nvfp4_radiance_layout.h (C1).
//
// Header-only, C++ only, NO HIP includes: usable from tests, the loader and the device .hip files alike.
//
// Input: ggml block_ml8_fp8 (ggml-common.h:541-544): fp16 scale d, then qs[32] OCP e4m3fn codes, one block per
// 32 K-elements. Dequant (ggml-turbo-quant.c:1497-1507): out[k] = e4m3(qs[k%32]) * fp16_to_fp32(d).
//
// Per-expert blob for W[N][K] (N % 16 == 0, K % 64 == 0; all offsets bytes):
//   off_W = 0                       N*K bytes     e4m3 codes in WMMA B-fragment order (below)
//   off_S = N*K                     (K/32)*N*S    scales, index g*N + n, g = k/32; S = 4 (fp32, default)
//                                                 or 2 (RDNA4_ML8FP8_MOE_S16=1: the fp16 bits of the stock d)
//   P     = al256(off_S + (K/32)*N*S)            per-expert stride (nb[2] of the tensor)
// No per-row G region (ML8_FP8 has no scale2). Both regions start on 256-byte boundaries (N*K is a multiple
// of 1024 under the shape gate).
//
// W fragment order. The NVFP4 decode kernel (gemm_nvfp4_radiance.hip) feeds the WMMA B operand as follows:
//  - Lane l of the wave holds row n = 16*wt + (l & 15) (nlane, :89 / :116) and K half h = l >> 4, i.e. the
//    B bytes for k = 16*g + 8*h .. +7 (mhalf = (l>>4)*8, :89; the A side uses the same mhalf, :100).
//  - Each K step (16 wide, group g) reads one u32 word per lane: woff + g*(WAVE32*4) (:115, :161), where
//    woff = (wt*ksteps*WAVE32 + lane)*4 bytes, ksteps = K/16. So the words of one 16x16 tile are contiguous
//    (32 words, 128 B in NVFP4).
//  - mxfp4_unpack8 (:31-41) turns that word's 8 e2m1 nibbles into 8 e4m3 bytes in ONE v2i:
//    output byte j = e4m3 of nibble j (the perm selectors 0x05010400 / 0x07030602 restore sequential order,
//    :38-39; see the comment at :29-30). That v2i is the B operand wf (:134, used at :137-138).
//  So the B fragment the NVFP4 kernel builds for (tile wt, step g, lane l) is the 8 bytes
//      B[l][j] = e4m3 code of element k = 16*g + 8*(l>>4) + j of row n = 16*wt + (l&15),  j in [0,8).
//  The fp8 kernel stores exactly these 8 bytes per lane: 16x16 tile = 32 lanes * 8 B = 256 B, and it loads the
//  lane's operand as one 8-byte value at tile_base + lane*8 with no unpack.
//
// Byte index of element (n, k) in the W region (n < N, k < K):
//    tile = (n/16)*(K/16) + k/16                 (tile order: n-tile major, K-step minor; same as :115)
//    lane = ((k%16)/8)*16 + n%16                 (same lane as nvfp4r_w_word, nvfp4_radiance_layout.h:86-89)
//    byte = tile*256 + lane*8 + k%8
// Cross-check: nvfp4r_w_word(K,n,k/16,k%16) % 32 == lane, and the NVFP4 nibble index k%8 is the same byte
// position k%8 here. The e4m3 code of an element is a plain byte (no nibble packing).
//
// Scale region. Index g*N + n (fp32 elements), g = k/32: one 32-wide K group = two 16-wide WMMA K steps
// (2g and 2g+1), so one scale per (group, row) multiplies both steps. The kernel reads S[g*N + n] and applies it
// per group (the NVFP4 path reads its e4m3 scale the same way, gemm_nvfp4_radiance.hip:128, :141).
//
// Checks: (N=2304,K=2304): off_S=5,308,416  packed=5,971,968 (23328*256)
//         (N=2304,K=1152): off_S=2,654,208  packed=2,985,984 (11664*256)

#ifndef ML8FP8_MOE_LAYOUT_H
#define ML8FP8_MOE_LAYOUT_H

#include <cstddef>
#include <cstdint>

// Round up to a 256-byte multiple.
constexpr size_t ml8fp8m_al256(size_t x) { return (x + 255) & ~(size_t)255; }

// Shape gate: N rows must fill whole 16-row WMMA tiles, K must hold whole 64-element chunks (2 ML8 blocks).
constexpr bool ml8fp8m_shape_ok(int N, int K) { return N > 0 && K > 0 && N % 16 == 0 && K % 64 == 0; }

// Byte offset of the scale region = size of the W region. Returns 0 if !shape_ok.
constexpr size_t ml8fp8m_off_s(int N, int K) { return ml8fp8m_shape_ok(N, K) ? (size_t)N * K : 0; }

// Scale element size: s16 = false -> fp32 (RDNA4_ML8FP8_MOE_S16 unset, the default layout); s16 = true -> the fp16
// bits of the stock block scale (RDNA4_ML8FP8_MOE_S16=1). The flag is fixed per process (ml8fp8m_s16_env) and must be
// passed to every reader, writer and size computation.
constexpr size_t ml8fp8m_scale_bytes(bool s16) { return s16 ? 2 : 4; }

// Per-expert blob size = per-expert stride P (bytes). Returns 0 if !shape_ok.
constexpr size_t ml8fp8m_packed_bytes(int N, int K, bool s16 = false) {
    return ml8fp8m_shape_ok(N, K) ? ml8fp8m_al256(ml8fp8m_off_s(N, K) + (size_t)(K / 32) * N * ml8fp8m_scale_bytes(s16)) : 0;
}

// Host-only: RDNA4_ML8FP8_MOE_S16 unset = fp16 scales (default on); RDNA4_ML8FP8_MOE_S16=0 = fp32 scales. Read once per process.
#include <cstdlib>
inline bool ml8fp8m_s16_env() {
    static const bool on = [] { const char* e = std::getenv("RDNA4_ML8FP8_MOE_S16"); return !e || e[0] != '0'; }();
    return on;
}

// Device-callable (CUDA/HIP) helpers for the scale region.
#if defined(__HIPCC__) || defined(__CUDACC__)
#define ML8FP8M_HD __host__ __device__
#else
#define ML8FP8M_HD
#endif

// Exact fp16 -> fp32 widening for finite inputs (exp != 31; the repack rejects non-finite scales). Same value as
// __half2float for every finite fp16, including subnormals and signed zero.
ML8FP8M_HD inline float ml8fp8m_h2f(uint32_t h) {
    const uint32_t s = (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    union { uint32_t u; float f; } cv;
    if (e == 0) {
        // Subnormal or zero: m * 2^-24 is exact in fp32; the sign bit is ORed in afterwards.
        cv.f = (float)m * (1.0f / 16777216.0f);
        cv.u |= s;
    } else {
        cv.u = s | ((e + 112u) << 23) | (m << 13);
    }
    return cv.f;
}

// fp32 value of scale element idx of the S region (base = blob + off_s). Element idx = g * N + n.
ML8FP8M_HD inline float ml8fp8m_scale_f32(const unsigned char* s_base, size_t idx, bool s16) {
    if (s16) return ml8fp8m_h2f(*(const uint16_t*)(s_base + 2 * idx));
    return *(const float*)(s_base + 4 * idx);
}

// ---- host-side index helpers (used by the reference repack/dequant and by the device kernels' comments) ----

// Number of 32-element scale groups per row.
constexpr int ml8fp8m_ngroups(int K) { return K / 32; }

// Number of 16-wide WMMA K steps per row.
constexpr int ml8fp8m_ksteps(int K) { return K / 16; }

// Bytes per 16x16 fp8 fragment tile (32 lanes * 8 bytes).
constexpr size_t ml8fp8m_tile_bytes() { return 256; }

// Lane (0..31) that holds element (n, k) of the B fragment: ((k%16)/8)*16 + n%16.
constexpr int ml8fp8m_lane(int n, int k) { return ((k % 16) / 8) * 16 + (n % 16); }

// Byte index into the W region of e4m3 code for element (n, k). Requires shape_ok(N,K) (only K is used here).
constexpr size_t ml8fp8m_w_byte(int K, int n, int k) {
    return ((size_t)(n / 16) * (size_t)ml8fp8m_ksteps(K) + (size_t)(k / 16)) * ml8fp8m_tile_bytes() +
           (size_t)ml8fp8m_lane(n, k) * 8 + (size_t)(k % 8);
}

// Index (in scale elements, from the start of the S region) of the scale for row n, group g = k/32.
constexpr size_t ml8fp8m_s_index(int N, int g, int n) { return (size_t)g * N + n; }

#endif  // ML8FP8_MOE_LAYOUT_H
