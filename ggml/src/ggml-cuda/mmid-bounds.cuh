#pragma once

#include "common.cuh"

// fork-private: expert_bounds[n_experts+1] variant of the MUL_MAT_ID routing helper (see mmid-bounds.cu)
void ggml_cuda_launch_mm_ids_bounds_helper(
        const int32_t * ids, int32_t * ids_src1, int32_t * ids_dst, int32_t * expert_bounds,
        int n_experts, int n_tokens, int n_expert_used, int nchannels_y, int si1, int sis1, bool write_inverse, cudaStream_t stream);
