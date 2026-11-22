// ml8-moe-op.cuh -- HIP backend for GGML_OP_ML8_MOE_FFN (ml8-4 fused MoE FFN).
// Host-side glue over ml8-moe-route / ml8-moe-quant / ml8-moe-gemm. HIP-only: include from
// ggml-cuda.cu under #ifdef GGML_USE_HIP.
#pragma once

#include "../common.cuh"

// True only for the instantiated shapes (n_embd 2560, n_ff 640), rot (5,512)/(5,128) with
// KRON or NONE, and the tensor types and strides the kernels assume.
bool ggml_cuda_ml8_moe_ffn_supported(const ggml_tensor * op);

// Runs the op on ctx.stream(). Aborts on any launch failure. Capture safe: no host reads of
// device data, no syncs.
void ggml_cuda_ml8_moe_ffn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// WP_WORKER_FUSED_DECODE: true when T tokens x top_k experts take the small fused-route path.
bool ggml_cuda_ml8_moe_fused_decode_ok(int T, int top_k, int n_as);

// GGML_OP_ML8_WIRE_PACK, fp8 mode: f32 src [2560, T] -> dst carrier (T*2560 aq bytes, then T*20 f32 scales), rotated with
// kind (0 none, 1 KRON; h_a F32 5x5 for KRON) exactly as the MoE op rotates its own x. Runs on `stream`.
void ggml_cuda_ml8_wire_pack_fp8_async(const ggml_tensor * src, const float * h_a, void * dst, int kind, hipStream_t stream);
