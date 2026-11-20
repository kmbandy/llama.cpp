#include "common.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused SCALE -> SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);

// WP_HC_GLUE_FUSE: [SCALE ->] SIGMOID -> SCALE -> DSV4_HC_POST -> RMS_NORM -> MUL [-> FP8_QUANT_ROT G=32]
void ggml_cuda_op_hc_glue_post_rms(ggml_backend_cuda_context & ctx, const ggml_tensor * scale_in,
        const ggml_tensor * sigmoid, const ggml_tensor * scale_out, ggml_tensor * hc_post,
        const ggml_tensor * rms, ggml_tensor * mul, ggml_tensor * q_out, int dep_shift);
// WP_HC_GLUE_FUSE: [SCALE ->] UNARY(silu|sigmoid|tanh) [-> SCALE] -> FP8_QUANT_ROT G=32
void ggml_cuda_op_hcg_scale_unary_qrot(ggml_backend_cuda_context & ctx, const ggml_tensor * scale_pre,
        const ggml_tensor * unary, const ggml_tensor * scale_post, ggml_tensor * qrot);
