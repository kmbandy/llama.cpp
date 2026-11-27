// gemm_nvfp4_radiance.h -- C API for radiance's native NVFP4 x FP8-WMMA MoE GEMM (gfx1201).
// Blob layout: nvfp4_radiance_layout.h (contract C1). Declarations only; implementations are in
// gemm_nvfp4_radiance_repack.hip (N1), gemm_nvfp4_radiance_align.hip (N2), gemm_nvfp4_radiance.hip (N3),
// gemm_nvfp4_radiance_moe.hip (N4). Contract C2 in NVFP4_PORT_PLAN.txt section 7.

#ifndef GEMM_NVFP4_RADIANCE_H
#define GEMM_NVFP4_RADIANCE_H

#include <hip/hip_runtime.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- C2: host and device entry points ----

// src_blocks: block_nvfp4[N][K/64] (device). dst_packed: nvfp4r_packed_bytes(N,K) bytes (device).
// G[n] = scale2 for every row. Returns false on bad shape or a scale byte with bit 7 set.
bool rdna4_nvfp4_radiance_repack(const void* src_blocks, int N, int K, float scale2, void* dst_packed, hipStream_t stream);

// Exact inverse of repack except G is dropped (tests only). dst_blocks: block_nvfp4[N][K/64].
bool rdna4_nvfp4_radiance_unpack(const void* packed, int N, int K, void* dst_blocks, hipStream_t stream);

// Workspace bytes for rdna4_gemm_nvfp4_radiance_moe (tables + A hi/lo + row scales). 0 = unsupported.
size_t rdna4_nvfp4_radiance_moe_ws_bytes(int n_as, int n_used, int n_tok, int N, int K, int MT);

// y[flat*N + n] (f32, contiguous) = (A_hi + A_lo)[row(flat)] . dequant(W[expert(flat)])^T
//                                   (* topk_w[flat] if topk_w non-null).
// flat = tok*n_used + slot. row(flat) = flat / n_used if bcast, else flat (see caller notes in N4).
// ids: int32 [n_tok][n_used] contiguous, values in [0, n_as). packed: blob base; expert e at packed + e*estride.
// x: f32 activations, x_nb1/x_nb2 byte strides. dst: f32 [flat][N].
bool rdna4_gemm_nvfp4_radiance_moe(const float* x, int64_t x_nb1, int64_t x_nb2, bool bcast, const int* ids,
                                   int n_as, int n_used, int n_tok, const void* packed, int64_t estride,
                                   const float* topk_w, float* dst, int N, int K, void* ws, size_t ws_bytes,
                                   hipStream_t stream);

// ---- prefill (large-M) variant: gemm_nvfp4_radiance_prefill.hip (A7) ----
// Same arguments and semantics as rdna4_gemm_nvfp4_radiance_moe. LDS-tiled fp8 WMMA, 64-row routing blocks
// (tables from rdna4_nvfp4_radiance_prep / _align with blk = 64). Workspace: rdna4_nvfp4_radiance_moe_ws_bytes(
// n_as, n_used, n_tok, N, K, 4). Env: RDNA4_NVFP4_PREFILL_CFG (0..2), RDNA4_NVFP4_PREFILL_HILO (default 1).
// down projection with the activation (ikf_situ) folded into the f16 activation quant (gate/up output as input)
bool rdna4_gemm_nvfp4_radiance_moe_prefill_situ(const float* gu, const float* situ_w, float beta, float lb, const int* ids,
                                                int n_as, int n_used, int n_tok, const void* packed, int64_t estride,
                                                float* dst, int N, int K, void* ws, size_t ws_bytes, hipStream_t stream);
bool rdna4_gemm_nvfp4_radiance_moe_prefill(const float* x, int64_t x_nb1, int64_t x_nb2, bool bcast, const int* ids,
                                           int n_as, int n_used, int n_tok, const void* packed, int64_t estride,
                                           const float* topk_w, float* dst, int N, int K, void* ws, size_t ws_bytes,
                                           hipStream_t stream);

// ---- cross-file declarations (N2 align, N3 decode); N4 calls these ----

// Routing align (N2). Builds r9k-style block tables from ids (see plan 3).
// sorted_ids: align_cap(...) ints (pad value = n_tok*n_used). expert_ids: cap/blk ints (-1 = unused block).
// ntpp: 1 int (padded entry count). blk = 16*MT. Returns false if blk unsupported.
bool rdna4_nvfp4_radiance_align(const int* ids, int n_tok, int n_used, int n_as, int blk, int* sorted_ids,
                                int* expert_ids, int* ntpp, hipStream_t stream);

// Capacity of sorted_ids in int elements for the align call above. 0 = unsupported.
size_t rdna4_nvfp4_radiance_align_cap(int n_tok, int n_used, int n_as, int blk);

// Decode-style grouped GEMM (N3, K1). One launch covers all tables. BLK = 16*MT.
//   sorted_ids / expert_ids / ntpp: tables from rdna4_nvfp4_radiance_align.
//   A_hi, A_lo: e4m3 bytes [M][K] row-major (row stride K); a_scale: f32 [M], x ~ (A_hi + A_lo) * a_scale[row].
//   row(flat) = flat / a_row_div (a_row_div = n_used for gate_up, 1 for down).
//   packed, estride: blob base and per-expert stride in bytes (expert e at packed + e*estride).
//   topk_w: f32 [numel] or nullptr. dst: f32 [flat][N], written only for real (non-pad) slots.
//   WV, SK, NPW, MT: kernel config (MT in {1,2,4}, NPW in {1,2,4}). K % (SK*16) == 0 required.
// Returns false on unsupported config.
bool rdna4_nvfp4_radiance_gemm_decode(const int* sorted_ids, const int* expert_ids, const int* ntpp,
                                      const uint8_t* A_hi, const uint8_t* A_lo, const float* a_scale,
                                      int a_row_div, const uint8_t* packed, int64_t estride,
                                      const float* topk_w, float* dst, int N, int K, int WV, int SK, int NPW,
                                      int MT,
                                      // numel = n_tok*n_used: flat indices >= numel in sorted_ids are padding (the
                                      // align sentinel), and it bounds topk_w/dst. max_blocks = grid.y = number of
                                      // (16*MT)-row blocks in the align tables (host-known capacity; *ntpp is device-side).
                                      int numel, int max_blocks,
                                      hipStream_t stream);

#ifdef __cplusplus
}
#endif

#endif  // GEMM_NVFP4_RADIANCE_H
