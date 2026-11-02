// ml8_3_decode.cu — ML8_3 decode route (M in 1..64) over rdna4_gemm_ml83_decode (gfx1201).
//
// Activation handling mirrors the ML8_4 decode-v2 route:
//   * F32 x  : quantized here to e4m3 + per-row fp32 scale with the same kernel ML8_4 uses
//              (ggml_cuda_ml8_quantize_activations), M_pad == M (rows >= M are never read).
//   * I8 x   : pre-quantized ggml_fp8_quant_rot(G=0) output consumed in place: A = x bytes
//              [0, M*K) row-major, a_scale = fp32 at byte M*K.
// Tiled (radiance) activations are not handled here (prefill only).

#include "ml8_3.cuh"

#include "ml8.cuh"

#define GGML_COMMON_DECL_CUDA
#include "ggml-common.h"
#include "ggml.h"

#ifdef GGML_USE_HIP
#include "aiter-integration/rdna4_fp8_gemm/gemm_ml83_decode.h"
#endif

bool ggml_cuda_ml8_3_decode(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * x) {
#ifdef GGML_USE_HIP
    if (!ggml_cuda_ml8_3_device_supported(ctx.device)) {
        return false;
    }
    if (x->type == GGML_TYPE_I8 && (ggml_get_op_params_i32(x, ML8_QROT_OP_PARAM_FLAGS) & ML8_QROT_FLAG_TILED)) {
        return false;
    }
    ml8_3_weight_view v;
    int64_t M = 0;
    if (!ml8_3_route_check(dst, x, &v, &M)) {
        return false;
    }
    if (M > 64) {
        return false;
    }

    const int64_t K = v.K;
    cudaStream_t stream = ctx.stream();

    const uint8_t * A       = nullptr;
    const float   * a_scale = nullptr;
    ggml_cuda_pool_alloc<uint8_t> a_fp8(ctx.pool());
    ggml_cuda_pool_alloc<float>   a_sc(ctx.pool());
    if (x->type == GGML_TYPE_I8) {
        A       = (const uint8_t *) x->data;
        a_scale = (const float *) ((const uint8_t *) x->data + (size_t) M * (size_t) K);
    } else {
        a_fp8.alloc((size_t) M * (size_t) K);
        a_sc.alloc((size_t) M);
        ggml_cuda_ml8_quantize_activations(stream, (const float *) x->data, a_fp8.get(), a_sc.get(),
                                           (int32_t) M, (int32_t) K, (int32_t) M);
        A       = a_fp8.get();
        a_scale = a_sc.get();
    }

    if (!rdna4_gemm_ml83_decode((int) M, A, v.b_lo, v.b_hi, v.lut, (float *) dst->data, a_scale, v.b_scale,
                                (int) M, v.N, v.K, /*n_splits=*/0, stream)) {
        return false;   // shape/scratch decline (scratch-in-capture is covered by the prewarm)
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED(ctx); GGML_UNUSED(dst); GGML_UNUSED(x);
    return false;
#endif
}

// Prewarm the decode GEMM's split-K scratch for the widest packed ML8_3 weight on `device`.
// The scratch is grow-only per (device, stream); sizing it here (on a non-capturing stream)
// lets later calls on the capture stream reuse it. The warm-up runs on throwaway buffers.
void ggml_cuda_ml8_3_prewarm_for_capture(int device, cudaStream_t stream) {
#ifdef GGML_USE_HIP
    if (!ggml_cuda_ml8_3_device_supported(device)) {
        return;
    }
    ml8_3_packed_info p;
    if (!ml8_3_packed_widest(device, &p)) {
        return;
    }
    const size_t K = (size_t) p.K;
    const size_t N = (size_t) p.N;
    uint8_t * dA = nullptr;
    uint8_t * dL = nullptr;
    float   * dS = nullptr;
    float   * dC = nullptr;
    CUDA_CHECK(cudaMalloc((void **) &dA, K + 4));
    CUDA_CHECK(cudaMalloc((void **) &dL, K / 64 * 8));
    CUDA_CHECK(cudaMalloc((void **) &dS, sizeof(float)));
    CUDA_CHECK(cudaMalloc((void **) &dC, N * sizeof(float)));
    CUDA_CHECK(cudaMemset(dA, 0, K + 4));
    CUDA_CHECK(cudaMemset(dL, 0, K / 64 * 8));
    CUDA_CHECK(cudaMemset(dS, 0, sizeof(float)));
    // n_splits=4: the scratch need depends only on N, and ks>1 is what allocates it.
    (void) rdna4_gemm_ml83_decode(1, dA, p.b_lo, p.b_hi, dL, dC, dS, p.b_scale, 1, p.N, p.K, 4, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dL));
    CUDA_CHECK(cudaFree(dS));
    CUDA_CHECK(cudaFree(dC));
#else
    GGML_UNUSED(device); GGML_UNUSED(stream);
#endif
}
