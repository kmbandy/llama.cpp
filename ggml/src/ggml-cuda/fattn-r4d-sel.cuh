#pragma once

#include "common.cuh"

// FLASH_ATTN_EXT in per-query selection mode (ggml_flash_attn_ext_is_sel), see fattn-r4d-sel.cu
bool ggml_cuda_flash_attn_ext_sel_supported(int device, const ggml_tensor * dst);
void ggml_cuda_flash_attn_ext_sel(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
