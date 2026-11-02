// ml8_3_prefill.cu — ML8_3 prefill route. INTERIM: correct but simple.
//
// Runs the decode GEMM (rdna4_gemm_ml83_decode, M <= 64 per call) over the activation in
// chunks of 64 rows. A later agent replaces this with the radiance prefill GEMM. Tiled
// (ML8_QROT_FLAG_TILED) activations are declined for now.

#include "ml8_3.cuh"

#include <algorithm>

#include "ml8.cuh"

#define GGML_COMMON_DECL_CUDA
#include "ggml-common.h"
#include "ggml.h"

#ifdef GGML_USE_HIP
#include "aiter-integration/rdna4_fp8_gemm/gemm_ml83_decode.h"
#endif

static constexpr int64_t ML83_PREFILL_CHUNK = 64;

bool ggml_cuda_ml8_3_prefill(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * x) {
#ifdef GGML_USE_HIP
    if (!ggml_cuda_ml8_3_device_supported(ctx.device)) {
        return false;
    }
    if (x->type == GGML_TYPE_I8 && (ggml_get_op_params_i32(x, ML8_QROT_OP_PARAM_FLAGS) & ML8_QROT_FLAG_TILED)) {
        return false;   // interim route has no tiled-A consumer
    }
    ml8_3_weight_view v;
    int64_t M = 0;
    if (!ml8_3_route_check(dst, x, &v, &M)) {
        return false;
    }

    const int64_t K = v.K;
    const int64_t N = v.N;
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<uint8_t> a_fp8(ctx.pool());
    ggml_cuda_pool_alloc<float>   a_sc(ctx.pool());
    if (x->type == GGML_TYPE_F32) {
        a_fp8.alloc((size_t) ML83_PREFILL_CHUNK * (size_t) K);
        a_sc.alloc((size_t) ML83_PREFILL_CHUNK);
    }
    const uint8_t * x_bytes     = (const uint8_t *) x->data;
    const float   * scale_base  = (const float *) ((const uint8_t *) x->data + (size_t) M * (size_t) K);

    for (int64_t m0 = 0; m0 < M; m0 += ML83_PREFILL_CHUNK) {
        const int64_t Mc = std::min<int64_t>(ML83_PREFILL_CHUNK, M - m0);
        const uint8_t * A;
        const float   * as;
        if (x->type == GGML_TYPE_I8) {
            A  = x_bytes + (size_t) m0 * (size_t) K;
            as = scale_base + m0;
        } else {
            ggml_cuda_ml8_quantize_activations(stream, (const float *) x->data + (size_t) m0 * (size_t) K,
                                               a_fp8.get(), a_sc.get(), (int32_t) Mc, (int32_t) K, (int32_t) Mc);
            A  = a_fp8.get();
            as = a_sc.get();
        }
        float * C = (float *) dst->data + (size_t) m0 * (size_t) N;
        if (!rdna4_gemm_ml83_decode((int) Mc, A, v.b_lo, v.b_hi, v.lut, C, as, v.b_scale,
                                    (int) Mc, v.N, v.K, /*n_splits=*/0, stream)) {
            return false;
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED(ctx); GGML_UNUSED(dst); GGML_UNUSED(x);
    return false;
#endif
}
