#pragma once

// ML8_FP8 MUL_MAT_ID on rdna4 radiance packed weights (gfx1201 only).
// Weights are flagged with GGML_TENSOR_FLAG_ML8_FP8_MOE (ggml.h); the packed blob layout is
// ml8fp8_moe_layout.h (contract M1) and the kernel contract is gemm_ml8fp8_moe.h (M2).
// ML8_FP8 has no per-expert scale2 (no '<name>.scale' reader); the blob holds only W and S.

#include "common.cuh"
#include "mxfp4-radiance.cuh"   // GGML_CUDA_CC_GFX1201, ggml_cuda_mxfp4_radiance_available

// true only when the radiance ML8_FP8 MoE kernels are compiled in and cc is gfx1201.
bool ggml_cuda_ml8fp8_moe_available(int cc);

// supports_op for a MUL_MAT_ID whose src0 carries GGML_TENSOR_FLAG_ML8_FP8_MOE. MUL_MAT is not supported.
bool ggml_cuda_ml8fp8_moe_supports_op(const ggml_tensor * op, int cc);

// Dispatch target. Aborts (never falls back) if radiance is unavailable on ctx.device.
void ggml_cuda_mul_mat_id_ml8fp8_moe(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Proc-address exports (looked up by name via ggml_backend_reg_get_proc_address).
bool   ggml_backend_cuda_ml8fp8_moe_available(ggml_backend_t backend);
// src_blocks_dev: stock block_ml8_fp8[N][K/32] (device). dst_packed_dev: ml8fp8m_packed_bytes(N,K) bytes (device).
// Returns false on bad shape/backend or a non-finite fp16 scale. Completes before returning (host-synchronized).
bool   ggml_backend_cuda_ml8fp8_moe_repack(ggml_backend_t backend, const void * src_blocks_dev, void * dst_packed_dev,
                                           int64_t N, int64_t K);
size_t ggml_backend_cuda_ml8fp8_moe_packed_bytes(int64_t N, int64_t K);
