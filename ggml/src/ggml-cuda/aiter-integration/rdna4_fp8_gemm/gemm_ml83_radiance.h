// gemm_ml83_radiance.h - ml8-3 (3 bpw) prefill GEMM, gfx1201 only.
//
// Port of radiance's atiled prefill kernel (WPERM=1 instantiation, see
// gemm_ml84_radiance.hip) to 3-bit weight indices. Only the weight staging
// changes: idx (3 bit) -> 8-entry table T[g][n][c] -> fp8 byte. WMMA main
// loop, A tiling and epilogue are the ml8-4 port's.
//
// WEIGHT FORMAT (planar input, prep only):
//   B_lo: uint8 [N][K/4]  byte j of row n: idx bits 0-1 of k = 4j..4j+3,
//                         bit offset 2*(k&3).
//   B_hi: uint8 [N][K/8]  byte j of row n: idx bit 2 of k = 8j..8j+7,
//                         bit offset (k&7).
//   idx = lo | (hi << 2)  in 0..7.
//   lut:       F8_E4M3 [K/64][8]
//   b_scale_g: fp32 [K/64][N]
//   w[n][k] = e4m3(lut[g][idx]) * b_scale_g[g][n],  g = k/64.
//
// KERNEL-NATIVE PACKING (built by prep, 3 bits/weight):
//   B_packed: uint32 [N][K/32][3] = 12 bytes per (row, 32-k block).
//     word 0: lo bits of k = 0..15  (2 bits each, see gemm_ml83_radiance.hip)
//     word 1: lo bits of k = 16..31
//     word 2: hi bits of k = 0..31
//
// SIZES (caller allocates):
//   colscale_out:  float [2N]        ([0,N) colscale, [N,2N) 1/colscale)
//   T_out:         uint8 [K/64][N][8]
//   B_packed_out:  uint32 [N][K/32][3]
//   AT_out:        uint8, ceil(M/16)*16*K bytes (retile_bytes)
//
// CONSTRAINTS:
//   prep:          N>0, N%16==0, K>0, K%64==0
//   retile_a:      M>0, K>0, K%128==0
//   gemm:          M>0, N>0, N%16==0, K%128==0 (else false, nothing launched)
//   gemm uses the TN=4 tile (BNF=128, K-slab 64) for M>=2048, and the
//   TN=2 tile (BNF=64, K-slab 128) below that. Both run for any M>=1.
//   N tails are handled by clamping loads and guarding stores.
#pragma once
#include <hip/hip_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Sizes in bytes (or floats for colscale, see above).
size_t rdna4_gemm_ml83_radiance_colscale_floats(int N);
size_t rdna4_gemm_ml83_radiance_table_bytes(int N, int K);
size_t rdna4_gemm_ml83_radiance_packed_bytes(int N, int K);
size_t rdna4_gemm_ml83_radiance_retile_bytes(int M, int K);

// Load-time prep: colscale, T table and kernel-native packing from the planar
// weight. Call once per weight. Returns false (nothing launched) on bad shape.
bool rdna4_gemm_ml83_radiance_prep(const uint8_t* B_lo, const uint8_t* B_hi,
                                    const uint8_t* lut, const float* b_scale_g,
                                    int N, int K, float* colscale_out,
                                    uint8_t* T_out, uint32_t* B_packed_out,
                                    hipStream_t stream);

// Retile row-major fp8 A[M,K] into the fragment-tiled AT layout the GEMM reads.
// AT_out must hold rdna4_gemm_ml83_radiance_retile_bytes(M,K) bytes.
bool rdna4_gemm_ml83_radiance_retile_a(int M, int K, const uint8_t* A_rowmajor_fp8,
                                        uint8_t* AT_out, hipStream_t stream);

// C[M,N] fp32 = (AT . dequant(W)^T) * a_scale[m] * colscale[n].
//   A_tiled:  output of rdna4_gemm_ml83_radiance_retile_a.
//   a_scale:  fp32 [M].
//   B_packed, T, colscale: outputs of rdna4_gemm_ml83_radiance_prep.
bool rdna4_gemm_ml83_radiance(int M, const void* A_tiled_fp8, const float* a_scale,
                               const uint32_t* B_packed, const uint8_t* T,
                               const float* colscale, float* C_f32,
                               int N, int K, hipStream_t stream);

// Test hook: stages one weight tile exactly as the GEMM does and copies the
// LDS tile out. tn = 4 (tile [128][64]) or tn = 2 (tile [64][128]).
// out: uint8 [rows][LBK], row r = weight row n0+r, column c = k0+c.
bool rdna4_gemm_ml83_radiance_stage_dump(int tn, const uint32_t* B_packed, const uint8_t* T,
                                          int N, int K, int n0, int k0,
                                          uint8_t* out, hipStream_t stream);

#ifdef __cplusplus
}
#endif
