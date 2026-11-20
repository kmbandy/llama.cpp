#pragma once

#include "common.cuh"

// Small-batch GEMV for router-like matrices: dst[ne01, ne11] = src0[ne00, ne01]^T * src1[ne00, ne11],
// 2D only, ne11 in [1, GGML_CUDA_SMALLM_MAX_COLS]. Every block reads each weight row once and applies it to all
// ne11 activation columns (activations staged in LDS), accumulating in fp32.
// Gate: env GGML_CUDA_F32_SMALLM_GEMV  (0 = off, 1 = F32 weights [default], 2 = also F16/BF16 weights).
#define GGML_CUDA_SMALLM_MAX_COLS 32

bool ggml_cuda_should_use_smallm_gemv(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int warp_size);

void ggml_cuda_mul_mat_smallm_gemv(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
