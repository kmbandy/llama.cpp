// ml8_3_decode.cu — ML8_3 decode route (M in 1..64) over rdna4_gemm_ml83_decode (gfx1201),
// plus the gate/up pair entry over rdna4_gemm_ml83_decode_pair_m64.
//
// Activation handling mirrors the ML8_4 decode-v2 route:
//   * F32 x  : quantized here to e4m3 + per-row fp32 scale with the same kernel ML8_4 uses
//              (ggml_cuda_ml8_quantize_activations), M_pad == M (rows >= M are never read).
//   * I8 x   : pre-quantized ggml_fp8_quant_rot(G=0) output consumed in place: A = x bytes
//              [0, M*K) row-major, a_scale = fp32 at byte M*K.
// Tiled (radiance) activations are not handled here (prefill only).
//
// Split-K width: ml8_3_production_n_splits() maps the production ML8_4 decode knobs onto the
// ML8_3 kernel (see the comment there). Single and pair calls use the same width, so a fused
// pair is bit-identical to its two singles.

#include "ml8_3.cuh"

#include "ml8.cuh"

#define GGML_COMMON_DECL_CUDA
#include "ggml-common.h"
#include "ggml.h"
#include "ggml-cuda.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>

#ifdef GGML_USE_HIP
#include "aiter-integration/rdna4_fp8_gemm/gemm_ml83_decode.h"
#endif

#ifdef GGML_USE_HIP
// Split-K width for the ML8_3 decode GEMMs, from the same production switches ML8_4 reads:
//   MT_ML8_4_DECODE_V2_KS  forced split-K {1,2,4,8} -> ML8_3 {1,2,4} (clamped; ML8_3 caps at 4).
//   MT_ML8_4_V2_DWN        N strip per block = 16*dwn columns (dwn in {8,4,2}). ML8_3's wave split
//                          has the same N strip at DWN = 8/KW, so KW = 8/dwn.
// Neither set -> 0 (the kernel's own fill law). MT_ML8_3_DECODE_KW (kernel env) still wins.
// Read once per process.
static int ml8_3_production_n_splits() {
    static const int v = [] {
        const char * ks_env = std::getenv("MT_ML8_4_DECODE_V2_KS");
        const int ks = ks_env != nullptr ? std::atoi(ks_env) : 0;
        if (ks > 0) {
            return ks >= 4 ? 4 : (ks >= 2 ? 2 : 1);
        }
        const char * dwn_env = std::getenv("MT_ML8_4_V2_DWN");
        const int dwn = dwn_env != nullptr ? std::atoi(dwn_env) : 0;
        if (dwn == 2 || dwn == 4 || dwn == 8) {
            return 8 / dwn;
        }
        return 0;
    }();
    return v;
}

static std::atomic<int64_t> g_ml83_pair_fused{0};
#endif

int64_t ggml_backend_cuda_ml8_3_pair_fused_count(void) {
#ifdef GGML_USE_HIP
    return g_ml83_pair_fused.load(std::memory_order_relaxed);
#else
    return 0;
#endif
}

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
    if (dst->type != GGML_TYPE_F32) {   // bf16 dst is radiance-prefill only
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
                                (int) M, v.N, v.K, ml8_3_production_n_splits(), stream)) {
        return false;   // shape decline; the kernel has no scratch, so nothing can fail under capture
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED(ctx); GGML_UNUSED(dst); GGML_UNUSED(x);
    return false;
#endif
}

// LLAMA_ML8_PAIR_GEMM for ML8_3 (gate/up): dst0 and dst1 are adjacent ML8_MUL_MAT nodes on
// ML8_3 weights reading the same pre-quantized I8 activation. Gated exactly like the ML8_4 pair
// (ggml_cuda_ml8_mul_mat_pair_m64): MT_ML8_4_DECODE_V2_M64=1 and 16 < M <= 64. Returns true only if
// both outputs were written; on false nothing was launched and the caller runs both nodes.
// LLAMA_ML8_3_PAIR_LOG=1 logs each fused launch to stderr.
bool ggml_cuda_ml8_3_mul_mat_pair_m64(ggml_backend_cuda_context & ctx, ggml_tensor * dst0, ggml_tensor * dst1) {
#ifdef GGML_USE_HIP
    static const bool m64_on = [] {
        const char * e = std::getenv("MT_ML8_4_DECODE_V2_M64");
        return e != nullptr && std::atoi(e) != 0;
    }();
    static const bool log_on = [] {
        const char * e = std::getenv("LLAMA_ML8_3_PAIR_LOG");
        return e != nullptr && e[0] == '1';
    }();
    if (!m64_on || dst0 == nullptr || dst1 == nullptr) {
        return false;
    }
    if (!ggml_cuda_ml8_3_device_supported(ctx.device)) {
        return false;
    }
    const ggml_tensor * x = dst0->src[2];
    if (x == nullptr || dst1->src[2] != x || x->type != GGML_TYPE_I8 || !ggml_is_contiguous(x)) {
        return false;
    }
    if (ggml_get_op_params_i32(x, ML8_QROT_OP_PARAM_FLAGS) & ML8_QROT_FLAG_TILED) {
        return false;
    }
    if (!ggml_is_contiguous(dst0) || !ggml_is_contiguous(dst1)) {
        return false;
    }
    if (dst0->data == dst1->data || dst0->data == x->data || dst1->data == x->data) {
        return false;
    }
    ml8_3_weight_view v0, v1;
    int64_t M0 = 0, M1 = 0;
    if (!ml8_3_route_check(dst0, x, &v0, &M0) || !ml8_3_route_check(dst1, x, &v1, &M1)) {
        return false;
    }
    if (M0 != M1 || M0 <= 16 || M0 > 64) {
        return false;
    }
    if (v0.N != v1.N || v0.K != v1.K) {
        return false;
    }
    const int64_t K = v0.K;
    const uint8_t * A       = (const uint8_t *) x->data;
    const float   * a_scale = (const float *) ((const uint8_t *) x->data + (size_t) M0 * (size_t) K);
    cudaStream_t stream = ctx.stream();

    const int splits = ml8_3_production_n_splits();
    if (!rdna4_gemm_ml83_decode_pair_m64((int) M0, A,
                                         v0.b_lo, v0.b_hi, v0.lut, (float *) dst0->data, v0.b_scale,
                                         v1.b_lo, v1.b_hi, v1.lut, (float *) dst1->data, v1.b_scale,
                                         a_scale, (int) M0, v0.N, v0.K, splits, stream)) {
        return false;
    }
    CUDA_CHECK(cudaGetLastError());
    g_ml83_pair_fused.fetch_add(1, std::memory_order_relaxed);
    if (log_on) {
        std::fprintf(stderr, "[ml8-3] gate/up pair fused: M=%lld N=%d K=%d n_splits=%d (dst '%s' + '%s')\n",
                     (long long) M0, (int) v0.N, (int) v0.K, splits, dst0->name, dst1->name);
    }
    return true;
#else
    GGML_UNUSED(ctx); GGML_UNUSED(dst0); GGML_UNUSED(dst1);
    return false;
#endif
}
