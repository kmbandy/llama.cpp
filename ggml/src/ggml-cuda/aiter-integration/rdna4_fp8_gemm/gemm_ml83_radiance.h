// gemm_ml83_radiance.h - ml8-3 (3 bpw) prefill GEMM, gfx1201 only.
//
// Port of radiance's atiled prefill kernel (WPERM=1 instantiation, see
// gemm_ml84_radiance.hip) to 3-bit weight indices. The WMMA main loop, A tiling
// and epilogue are the ml8-4 port's; the weight staging reads the CANONICAL
// decode-pack layout directly (gemm_ml83_decode.h), so the weights exist once in
// VRAM and are shared with the decode kernel.
//
// WEIGHT FORMAT (canonical, produced by rdna4_ml83_decode_pack()):
//   B_lo: uint8 [K/64][N/16][32 lanes][8 bytes]  == N*K/4 bytes
//   B_hi: uint8 [K/64][N/16][32 lanes][4 bytes]  == N*K/8 bytes
//   Per (group g, tile nt, lane L): column n = nt*16 + (L&15), k-half c = L>>4.
//   Step s=0..3 holds k_local = 16s + 8c + i (i=0..7). B_lo bytes 2s, 2s+1 hold
//   the 2-bit lo fields of steps s (element i at bits 2*(i&3) of byte 2s+(i>>2));
//   B_hi byte s holds the hi bit of step s (element i at bit i).
//   idx = lo | (hi << 2)  in 0..7.
//   lut:       F8_E4M3 [K/64][8]
//   b_scale_g: fp32 [K/64][N]
//   w[n][k] = e4m3(lut[g][idx]) * b_scale_g[g][n],  g = k/64.
//
// DERIVED TABLE (built by prep, small):
//   T_out: uint8 [K/64][N][8]   T[g][n][c] = e4m3_round(lut[g][c] * b_scale_g[g][n] / colscale[n])
//   colscale_out: float [2N]    ([0,N) colscale, [N,2N) 1/colscale)
//
// SIZES (caller allocates):
//   colscale_out:  float [2N]                      rdna4_gemm_ml83_radiance_colscale_floats
//   T_out:         uint8 [K/64][N][8]              rdna4_gemm_ml83_radiance_table_bytes
//   AT_out:        uint8, ceil(M/16)*16*K bytes    rdna4_gemm_ml83_radiance_retile_bytes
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
size_t rdna4_gemm_ml83_radiance_retile_bytes(int M, int K);

// The two halves of rdna4_gemm_ml83_radiance_prep, for callers that cache colscale (2N floats,
// cheap to keep) but rebuild T (N*K/8 bytes) per call. prep_table reads the colscale it is given.
bool rdna4_gemm_ml83_radiance_prep_colscale(const uint8_t* lut, const float* b_scale_g,
                                             int N, int K, float* colscale_out, hipStream_t stream);
bool rdna4_gemm_ml83_radiance_prep_table(const uint8_t* lut, const float* b_scale_g,
                                          int N, int K, const float* colscale,
                                          uint8_t* T_out, hipStream_t stream);

// Load-time prep: colscale and the T table from lut + b_scale_g. No weight copy.
// Call once per weight. Returns false (nothing launched) on bad shape.
bool rdna4_gemm_ml83_radiance_prep(const uint8_t* lut, const float* b_scale_g,
                                    int N, int K, float* colscale_out,
                                    uint8_t* T_out, hipStream_t stream);

// Retile row-major fp8 A[M,K] into the fragment-tiled AT layout the GEMM reads.
// AT_out must hold rdna4_gemm_ml83_radiance_retile_bytes(M,K) bytes.
bool rdna4_gemm_ml83_radiance_retile_a(int M, int K, const uint8_t* A_rowmajor_fp8,
                                        uint8_t* AT_out, hipStream_t stream);

// C[M,N] fp32 = (AT . dequant(W)^T) * a_scale[m] * colscale[n].
//   A_tiled:  output of rdna4_gemm_ml83_radiance_retile_a.
//   a_scale:  fp32 [M].
//   B_lo, B_hi: canonical decode-pack weights (rdna4_ml83_decode_pack output).
//   T, colscale: outputs of rdna4_gemm_ml83_radiance_prep.
bool rdna4_gemm_ml83_radiance(int M, const void* A_tiled_fp8, const float* a_scale,
                               const uint8_t* B_lo, const uint8_t* B_hi, const uint8_t* T,
                               const float* colscale, float* C_f32,
                               int N, int K, hipStream_t stream);

// bf16-output variant of rdna4_gemm_ml83_radiance (same kernel, same
// accumulation). C_bf16 = round-to-nearest-even bf16 of the exact fp32 value
// rdna4_gemm_ml83_radiance would store (bitwise). Same rules and return
// convention as rdna4_gemm_ml83_radiance.
bool rdna4_gemm_ml83_radiance_bf16(int M, const void* A_tiled_fp8, const float* a_scale,
                                    const uint8_t* B_lo, const uint8_t* B_hi, const uint8_t* T,
                                    const float* colscale, uint16_t* C_bf16,
                                    int N, int K, hipStream_t stream);

// SwiGLU pair GEMM (ML8_3 FFN gate+up fusion): C[M,N_half] fp32 =
//   silu(gate) * up, where gate = (AT . dequant(W_g)^T) * a_scale[m] * colscale_g[n] and
//   up is the same with W_u / colscale_u. Both weights share the A operand and the output
//   column mapping. Each weight: its own canonical B_lo/B_hi, T and colscale from
//   rdna4_gemm_ml83_radiance_prep (N = N_half for both). Requires N_half%64==0, K%128==0.
bool rdna4_gemm_ml83_radiance_swiglu_f32(int M, const void* A_tiled_fp8, const float* a_scale,
                                          const uint8_t* B_lo_g, const uint8_t* B_hi_g, const uint8_t* T_g,
                                          const float* colscale_g,
                                          const uint8_t* B_lo_u, const uint8_t* B_hi_u, const uint8_t* T_u,
                                          const float* colscale_u,
                                          float* C_f32, int N_half, int K, hipStream_t stream);

// Test hook: stages one weight tile exactly as the GEMM does and copies the
// LDS tile out. tn = 4 (tile [128][64]) or tn = 2 (tile [64][128]).
// out: uint8 [rows][LBK], row r = weight row n0+r, column c = k0+c.
bool rdna4_gemm_ml83_radiance_stage_dump(int tn, const uint8_t* B_lo, const uint8_t* B_hi,
                                          const uint8_t* T, int N, int K, int n0, int k0,
                                          uint8_t* out, hipStream_t stream);

#ifdef __cplusplus
}
#endif
