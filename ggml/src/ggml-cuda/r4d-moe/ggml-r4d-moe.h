// GGML_OP_ML8_MUL_MAT_ID on the radiance ml8_4 ("form 5") routed MoE GEMM (HIP, gfx1201).
// Opt-in: the caller gates on MT_ML8_MOE_R4D=1. Defined in ggml-r4d-moe.cu.
#pragma once

struct ggml_backend_cuda_context;
struct ggml_tensor;

// Returns false with no side effects when dst is not handled. The caller then runs the default path.
bool ggml_cuda_r4d_moe_ml8_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
