#include "common.cuh"

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);

// CONCAT(conv_state, TRANSPOSE(qkv)) feeding only an SSM_CONV: skip the CONCAT and let SSM_CONV read both sources
bool ggml_cuda_ssm_conv_try_elide_concat(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
void ggml_cuda_ssm_conv_clear_elided();

// the conv-state CPYs of an elided CONCAT that the conv kernel performs instead (nullptr if none)
const std::vector<const ggml_tensor *> * ggml_cuda_ssm_conv_wb_cpys(const ggml_tensor * cat);

// concat-elided SSM_CONV + SiLU with the q/k L2-normalize fused in: q/k heads (channels [0, 2*qk_ch))
// are written normalized into qn/kn, the rest into silu. Returns false (nothing launched) if unsupported.
bool ggml_cuda_op_ssm_conv_silu_l2(ggml_backend_cuda_context & ctx, const ggml_tensor * conv, ggml_tensor * silu,
                                   ggml_tensor * qn, ggml_tensor * kn, int64_t qk_ch, float eps, float post_scale);
