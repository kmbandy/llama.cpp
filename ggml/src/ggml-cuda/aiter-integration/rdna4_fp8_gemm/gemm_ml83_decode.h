// gemm_ml83_decode.h - ml8-3 (3 bits/weight) decode-band GEMM for gfx1201 (RDNA4).
//
// Standalone port of the gemm_ml84_decode_v2 structure (16-row M-tiles, 8 waves
// per block each owning one 16-wide N-strip, split-K over 64-wide K-groups with
// fp32 partials and a fused last-arriver reduction, persistent scratch) with the
// ml8-4 nibble/16-entry LUT replaced by ml8-3's 3-bit index / 8-entry LUT.
// Weights stay 3 bits per element in memory; there is no nibble expansion.
//
// ---- Math ------------------------------------------------------------------
//   w[n][k] = e4m3(lut[g][idx[n][k]]) * b_scale_g[g][n],   g = k / 64
//   idx[n][k] = lo[n][k] | (hi[n][k] << 2)                  (0..7)
//   C[m][n]  = a_scale[m] * sum_k e4m3(A[m][k]) * w[n][k]
//
// ---- Operand layouts (all little-endian, device-resident) -----------------
// Weight matrix is N rows x K columns, K % 64 == 0.
//
// B_lo, B_hi are the PACKED arrays produced by rdna4_ml83_decode_pack() from the
// planar layout (see below). The kernel never sees the planar layout.
//   B_lo: uint8 [K/64][N/16][32 lanes][8 bytes]  == N*K/4 bytes
//   B_hi: uint8 [K/64][N/16][32 lanes][4 bytes]  == N*K/8 bytes
// Per (group g, 16-column tile nt, lane L): the lane owns column n = nt*16 + (L&15)
// and k-half c = L>>4, and for each of the four 16-wide K-steps s=0..3 the 8 K
// elements k_local = 16s + 8c + i (i = 0..7). Per step it stores 3 bytes:
//   a 16-bit lo field (element i at bits 2i..2i+1) and an 8-bit hi field (bit i).
// B_lo bytes 0..3 = (step0 lo16) | (step1 lo16)<<16; bytes 4..7 = step2 | step3<<16.
// B_hi bytes 0..3 = step0 hi8 | step1 hi8<<8 | step2 hi8<<16 | step3 hi8<<24.
// This is exactly 3 bits per weight; there is no padding.
//
// A: fp8 e4m3 [M_pad][K] row-major, row stride K bytes. Rows m >= M are never
//    read (they are zero-filled in LDS), so M_pad only needs to be >= M.
// lut: F8_E4M3 bytes [K/64][8], shared across rows (8 centroids per K-group).
// b_scale_g: fp32 [K/64][N] (per-group, per-column).
// a_scale: fp32 [M_pad] (per-row). C_f32: fp32 [M][N] row-major, written fully.
//
// ---- Planar -> packed (host) ----------------------------------------------
// rdna4_ml83_decode_pack() converts the planar layout the launcher receives:
//   lo_planar: uint8 [N][K/4]; byte j of row n holds lo bits for k=4j..4j+3,
//              element k at bit offset 2*(k&3).
//   hi_planar: uint8 [N][K/8]; byte j of row n holds hi bit for k=8j..8j+7,
//              element k at bit offset (k&7).
// Output: lo_packed [N*K/4] bytes, hi_packed [N*K/8] bytes, in the layout above.
// The pack runs on the host (or once at load time); it is not a per-call cost.
//
// ---- Launch contract ------------------------------------------------------
// Returns false (no kernel launched, no side effects) for unsupported arguments;
// the caller must then fall back:
//   - M < 1 or M > 64
//   - M_pad < M
//   - N <= 0 or N % 16 != 0
//   - K <= 0 or K % 64 != 0
//   - any of A, B_lo, B_hi, lut, C_f32, a_scale, b_scale_g is null
// After a `true` return, launch errors are asynchronous; check hipGetLastError().
//
// n_splits: split-K width, realized as K-split wave groups inside one block (no
//   global partials, no scratch, safe under stream capture). 0 lets the launcher
//   pick it with the fill law of gemm_ml84_decode_v2 (block target 110 at M<=24,
//   else 78; narrowest of {1,2} that clears it, else 4; capped at the number of
//   K-slabs). >0 forces that width, clamped to {1,2,4}. Splits are summed in a
//   fixed order, so results are deterministic.
//   The 0 default first consults a measured per-(N, M band) table (gemm_ml83_decode.hip) and only
//   falls back to the fill law for widths not in it. MT_ML8_3_DECODE_FILL set -> fill law.
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Decode GEMM for ml8-3 weights. See the header comment for layouts and contract.
bool rdna4_gemm_ml83_decode(int M, const void* A, const uint8_t* B_lo, const uint8_t* B_hi,
                            const uint8_t* lut, float* C_f32, const float* a_scale,
                            const float* b_scale_g, int M_pad, int N, int K, int n_splits,
                            hipStream_t stream);

// Pair launch: two GEMMs with the same N and K that share A and a_scale, in one
// kernel launch (grid.y = 2). Same M/M_pad/N/K/n_splits decline rules as the
// single entry (M in 1..64). Each set keeps its own B_lo/B_hi/lut/b_scale and
// output (row stride N). Each output equals rdna4_gemm_ml83_decode for that set
// with the SAME n_splits, bit for bit (the pair uses the same split width).
bool rdna4_gemm_ml83_decode_pair_m64(int M, const void* A,
                                     const uint8_t* B_lo0, const uint8_t* B_hi0, const uint8_t* lut0,
                                     float* C0, const float* b_scale0,
                                     const uint8_t* B_lo1, const uint8_t* B_hi1, const uint8_t* lut1,
                                     float* C1, const float* b_scale1,
                                     const float* a_scale, int M_pad, int N, int K, int n_splits,
                                     hipStream_t stream);

// Planar -> packed conversion for B_lo / B_hi (host-side). N % 16 == 0, K % 64 == 0.
void rdna4_ml83_decode_pack(const uint8_t* lo_planar, const uint8_t* hi_planar,
                            uint8_t* lo_packed, uint8_t* hi_packed, int N, int K);

#ifdef __cplusplus
}
#endif
