#pragma once

// NVFP4 MUL_MAT_ID on rdna4 radiance packed weights (gfx1201 only).
// Weights are flagged with GGML_TENSOR_FLAG_NVFP4_RADIANCE (ggml.h); the packed blob layout is
// nvfp4_radiance_layout.h (contract C1) and the kernel contract is gemm_nvfp4_radiance.h (C2).
// Each expert blob holds its own global multiplier (scale2 folded into G), so the graph must not
// apply the per-expert '<name>.scale' multiply to a flagged tensor (WP-N8).

#include "common.cuh"
#include "mxfp4-radiance.cuh"   // GGML_CUDA_CC_GFX1201, ggml_cuda_mxfp4_radiance_available

// true only when the radiance NVFP4 kernels are compiled in and cc is gfx1201.
bool ggml_cuda_nvfp4_radiance_available(int cc);

// supports_op for a MUL_MAT_ID whose src0 carries GGML_TENSOR_FLAG_NVFP4_RADIANCE. MUL_MAT is not supported.
bool ggml_cuda_nvfp4_radiance_supports_op(const ggml_tensor * op, int cc);

// Dispatch target. Aborts (never falls back) if radiance is unavailable on ctx.device.
void ggml_cuda_mul_mat_id_nvfp4_radiance(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Proc-address exports (contract C4, looked up by name via ggml_backend_reg_get_proc_address).
bool   ggml_backend_cuda_nvfp4_radiance_available(ggml_backend_t backend);
// src_blocks_dev: stock block_nvfp4[N][K/64] (device). dst_packed_dev: nvfp4r_packed_bytes(N,K) bytes (device).
// Returns false on bad shape/backend or a scale byte with bit 7 set. Completes before returning (host-synchronized).
bool   ggml_backend_cuda_nvfp4_radiance_repack(ggml_backend_t backend, const void * src_blocks_dev, void * dst_packed_dev,
                                               int64_t N, int64_t K, float scale2);
size_t ggml_backend_cuda_nvfp4_radiance_packed_bytes(int64_t N, int64_t K);
