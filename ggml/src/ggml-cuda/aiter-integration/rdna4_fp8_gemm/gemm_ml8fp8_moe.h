// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Brian Vargyas
// gemm_ml8fp8_moe.h -- C API for the ML8_FP8 MoE GEMM on gfx1201 (radiance-style, modelled on the NVFP4 path).
// Blob layout: ml8fp8_moe_layout.h (contract M1). Declarations only; implementations come with WP F1/F2.
// Contract M2 of ML8FP8_MOE_PLAN.txt.
// Routing align (rdna4_nvfp4_radiance_align, rdna4_nvfp4_radiance_align_cap) and activation quant
// (rdna4_mxfp4_radiance_quant_a) are reused unchanged and declared in the headers included below.

#ifndef GEMM_ML8FP8_MOE_H
#define GEMM_ML8FP8_MOE_H

#include "gemm_nvfp4_radiance.h"
#include "gemm_mxfp4_radiance.h"

#include <hip/hip_runtime.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- M2: host and device entry points ----

// src_blocks: block_ml8_fp8[N][K/32] (device). dst_packed: ml8fp8m_packed_bytes(N,K) bytes (device).
// No scale2 (ML8_FP8 has no global multiplier). Returns false on bad shape or a non-finite fp16 scale.
bool rdna4_ml8fp8_moe_repack(const void* src_blocks, int N, int K, void* dst_packed, hipStream_t stream);

// Workspace bytes for rdna4_gemm_ml8fp8_moe (tables + A hi/lo + row scales). 0 = unsupported.
size_t rdna4_ml8fp8_moe_ws_bytes(int n_as, int n_used, int n_tok, int N, int K, int MT);

// Decode-style grouped GEMM. Same parameter list and semantics as rdna4_nvfp4_radiance_gemm_decode
// (gemm_nvfp4_radiance.h). Per 32-wide K group: two 16x16x16 fp8 WMMAs (hi + lo) into a temp, then
// acc += temp * S[g*N + n]. Output: dst[flat*N + n] = acc * a_scale[row] * topk_w[flat] (topk_w optional).
// Launch policy: same MT/NPW templates as the NVFP4 decode kernel. K % (SK*32) == 0 required (32-wide scale groups).
bool rdna4_ml8fp8_moe_gemm_decode(const int* sorted_ids, const int* expert_ids, const int* ntpp,
                                  const uint8_t* A_hi, const uint8_t* A_lo, const float* a_scale,
                                  int a_row_div, const uint8_t* packed, int64_t estride,
                                  const float* topk_w, float* dst, int N, int K, int WV, int SK, int NPW,
                                  int MT,
                                  // numel and max_blocks: see rdna4_nvfp4_radiance_gemm_decode.
                                  int numel, int max_blocks,
                                  hipStream_t stream);

// y[flat*N + n] (f32, contiguous) = (A_hi + A_lo)[row(flat)] . dequant(W[expert(flat)])^T
//                                   (* topk_w[flat] if topk_w non-null).
// Same parameter list and semantics as rdna4_gemm_nvfp4_radiance_moe (gemm_nvfp4_radiance_moe.hip).
bool rdna4_gemm_ml8fp8_moe(const float* x, int64_t x_nb1, int64_t x_nb2, bool bcast, const int* ids,
                           int n_as, int n_used, int n_tok, const void* packed, int64_t estride,
                           const float* topk_w, float* dst, int N, int K, void* ws, size_t ws_bytes,
                           hipStream_t stream);

// Prefill (large-M) variant, gemm_nvfp4_radiance_prefill.hip (A7). Same arguments as rdna4_gemm_ml8fp8_moe.
// Workspace: rdna4_ml8fp8_moe_ws_bytes(n_as, n_used, n_tok, N, K, 4). Env: RDNA4_ML8FP8_PREFILL_CFG / _HILO.
bool rdna4_gemm_ml8fp8_moe_prefill(const float* x, int64_t x_nb1, int64_t x_nb2, bool bcast, const int* ids,
                                   int n_as, int n_used, int n_tok, const void* packed, int64_t estride,
                                   const float* topk_w, float* dst, int N, int K, void* ws, size_t ws_bytes,
                                   hipStream_t stream);

#ifdef __cplusplus
}
#endif

#endif  // GEMM_ML8FP8_MOE_H
