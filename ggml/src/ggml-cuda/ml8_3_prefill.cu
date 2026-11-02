// ml8_3_prefill.cu — ML8_3 prefill route.
//
// RADIANCE route (MT_ML8_4_PREFILL_RADIANCE != 0, K % 128 == 0; or a tiled activation):
//   rdna4_gemm_ml83_radiance reads the in-place B_lo/B_hi directly. Row-major fp8 A is
//   retiled (rdna4_gemm_ml83_radiance_retile_a) unless the producer already wrote radiance's
//   fragment-TILED A (ML8_QROT_FLAG_TILED, consumed in place). colscale+T come from
//   rdna4_gemm_ml83_radiance_prep:
//     mode 2: cached per (weight data, lut) and freed by ggml_cuda_ml8_3_clear_radiance_cache();
//     mode 1: built per call into pool scratch.
//   A cache miss while the stream is capturing never cudaMallocs: it takes the per-call path.
//   F32 or BF16 dst (BF16 = the same kernel with a bf16 epilogue, bitwise RNE).
//
// INTERIM route (radiance off or K % 128 != 0, untiled, F32 dst): the decode GEMM
//   (rdna4_gemm_ml83_decode, M <= 64 per call) over the activation in 64-row chunks.

#include "ml8_3.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <unordered_set>
#include <utility>

#include "ml8.cuh"

#define GGML_COMMON_DECL_CUDA
#include "ggml-common.h"
#include "ggml.h"

#ifdef GGML_USE_HIP
#include "aiter-integration/rdna4_fp8_gemm/gemm_ml83_decode.h"
#include "aiter-integration/rdna4_fp8_gemm/gemm_ml83_radiance.h"
#endif

static constexpr int64_t ML83_PREFILL_CHUNK = 64;

namespace {

struct ml83_radiance_table {
    float   * colscale = nullptr;   // fp32 [2N]
    uint8_t * T        = nullptr;   // uint8 [K/64][N][8]
    int32_t   N = 0, K = 0;
};

// Keyed by (weight device pointer, centroid LUT device pointer): the table depends on both.
using ml83_table_key = std::pair<const void *, const void *>;

std::mutex                                  g_ml83_rad_mu;
std::map<ml83_table_key, ml83_radiance_table> g_ml83_rad_cache;

#ifdef GGML_USE_HIP
bool ml83_stream_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone;
}

// Logs once per distinct route/shape when MT_ML8_4_GEMM_LOG=1 (same switch as the ML8_4 path).
void ml83_log_once(const char * path, int64_t M, int32_t N, int32_t K) {
    static const bool on = [] {
        const char * e = std::getenv("MT_ML8_4_GEMM_LOG");
        return e != nullptr && std::atoi(e) != 0;
    }();
    if (!on) {
        return;
    }
    static std::mutex mu;
    static std::unordered_set<std::string> seen;
    char key[192];
    std::snprintf(key, sizeof(key), "%s|%lld|%d|%d", path, (long long) M, N, K);
    std::lock_guard<std::mutex> lock(mu);
    if (seen.insert(key).second) {
        fprintf(stderr, "[ml8-3 gemm] %s M=%lld N=%d K=%d\n", path, (long long) M, N, K);
    }
}
#endif

}  // namespace

// Look up (or build on first use) the cached colscale + T for one weight. Returns false if the
// prep declines or a device allocation fails, or if the build would have to run inside graph
// capture (cudaMalloc is not capture-safe; the caller then uses the per-call scratch path).
static bool ml83_radiance_cache_get_or_build(
    const ml8_3_weight_view & v, const void * w_key, cudaStream_t stream,
    const float ** out_colscale, const uint8_t ** out_T) {
#ifdef GGML_USE_HIP
    const ml83_table_key key{w_key, (const void *) v.lut};
    {
        std::lock_guard<std::mutex> lock(g_ml83_rad_mu);
        auto it = g_ml83_rad_cache.find(key);
        if (it != g_ml83_rad_cache.end() && it->second.N == v.N && it->second.K == v.K) {
            *out_colscale = it->second.colscale;
            *out_T        = it->second.T;
            return true;
        }
    }
    if (ml83_stream_capturing(stream)) {
        return false;
    }
    const int32_t N = v.N, K = v.K;
    if (N <= 0 || K <= 0 || K % 128 != 0 || N % 16 != 0) {
        return false;
    }
    const size_t cs_bytes = rdna4_gemm_ml83_radiance_colscale_floats(N) * sizeof(float);
    const size_t t_bytes  = rdna4_gemm_ml83_radiance_table_bytes(N, K);
    float   * d_cs = nullptr;
    uint8_t * d_t  = nullptr;
    if (cudaMalloc((void **) &d_cs, cs_bytes) != cudaSuccess) {
        return false;
    }
    if (cudaMalloc((void **) &d_t, t_bytes) != cudaSuccess) {
        cudaFree(d_cs);
        return false;
    }
    if (!rdna4_gemm_ml83_radiance_prep(v.lut, v.b_scale, N, K, d_cs, d_t, stream)) {
        cudaFree(d_cs);
        cudaFree(d_t);
        return false;
    }
    CUDA_CHECK(cudaGetLastError());

    std::lock_guard<std::mutex> lock(g_ml83_rad_mu);
    auto it = g_ml83_rad_cache.find(key);
    if (it != g_ml83_rad_cache.end()) {
        // Raced with another builder for the same weight: keep theirs.
        cudaFree(d_cs);
        cudaFree(d_t);
        *out_colscale = it->second.colscale;
        *out_T        = it->second.T;
        return it->second.N == N && it->second.K == K;
    }
    ml83_radiance_table entry;
    entry.colscale = d_cs;
    entry.T        = d_t;
    entry.N        = N;
    entry.K        = K;
    g_ml83_rad_cache.emplace(key, entry);
    *out_colscale = d_cs;
    *out_T        = d_t;
    return true;
#else
    GGML_UNUSED(v); GGML_UNUSED(w_key); GGML_UNUSED(stream); GGML_UNUSED(out_colscale); GGML_UNUSED(out_T);
    return false;
#endif
}

void ggml_cuda_ml8_3_clear_radiance_cache(void) {
    std::lock_guard<std::mutex> lock(g_ml83_rad_mu);
    for (auto & kv : g_ml83_rad_cache) {
        cudaFree(kv.second.colscale);
        cudaFree(kv.second.T);
    }
    g_ml83_rad_cache.clear();
}

#ifdef GGML_USE_HIP
// Radiance route. Returns false (no launch) if the table cannot be built or the GEMM declines.
static bool ml83_prefill_radiance(
    ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * x,
    const ml8_3_weight_view & v, int64_t M, bool tiled, int mode) {
    const ggml_tensor * w = dst->src[0];
    const int64_t K = v.K;
    const int64_t N = v.N;
    cudaStream_t stream = ctx.stream();

    // ── colscale + T table
    const float   * colscale = nullptr;
    const uint8_t * T        = nullptr;
    ggml_cuda_pool_alloc<float>   cs_scratch(ctx.pool());
    ggml_cuda_pool_alloc<uint8_t> t_scratch(ctx.pool());
    bool ready = false;
    if (mode == 2 && !(w->flags & GGML_TENSOR_FLAG_ML8_PACKED)) {   // not for re-filled page slots
        ready = ml83_radiance_cache_get_or_build(v, w->data, stream, &colscale, &T);
    }
    if (!ready) {
        cs_scratch.alloc((size_t) rdna4_gemm_ml83_radiance_colscale_floats((int) N));
        t_scratch.alloc(rdna4_gemm_ml83_radiance_table_bytes((int) N, (int) K));
        ready = rdna4_gemm_ml83_radiance_prep(v.lut, v.b_scale, (int) N, (int) K,
                                              cs_scratch.get(), t_scratch.get(), stream);
        if (ready) {
            CUDA_CHECK(cudaGetLastError());
            colscale = cs_scratch.get();
            T        = t_scratch.get();
        }
    }
    if (!ready) {
        return false;
    }

    // ── A operand: tiled (producer-retiled) or row-major fp8 retiled here
    const uint8_t * a_tiled = nullptr;
    const float   * a_sc    = nullptr;
    ggml_cuda_pool_alloc<uint8_t> a_fp8(ctx.pool());
    ggml_cuda_pool_alloc<float>   a_sc_scratch(ctx.pool());
    ggml_cuda_pool_alloc<uint8_t> at(ctx.pool());
    if (tiled) {
        a_tiled = (const uint8_t *) x->data;
        a_sc    = (const float *) ((const uint8_t *) x->data + ml8_qrot_tiled_scale_offset(M, K));
    } else {
        const uint8_t * a_row = nullptr;
        if (x->type == GGML_TYPE_I8) {
            a_row = (const uint8_t *) x->data;
            a_sc  = (const float *) ((const uint8_t *) x->data + (size_t) M * (size_t) K);
        } else {
            a_fp8.alloc((size_t) M * (size_t) K);
            a_sc_scratch.alloc((size_t) M);
            ggml_cuda_ml8_quantize_activations(stream, (const float *) x->data, a_fp8.get(), a_sc_scratch.get(),
                                               (int32_t) M, (int32_t) K, (int32_t) M);
            a_row = a_fp8.get();
            a_sc  = a_sc_scratch.get();
        }
        at.alloc(rdna4_gemm_ml83_radiance_retile_bytes((int) M, (int) K));
        if (!rdna4_gemm_ml83_radiance_retile_a((int) M, (int) K, a_row, at.get(), stream)) {
            return false;
        }
        CUDA_CHECK(cudaGetLastError());
        a_tiled = at.get();
    }

    // ── GEMM (F32 or BF16 epilogue)
    const bool bf16 = dst->type == GGML_TYPE_BF16;
    const bool ok = bf16
        ? rdna4_gemm_ml83_radiance_bf16((int) M, a_tiled, a_sc, v.b_lo, v.b_hi, T, colscale,
                                        (uint16_t *) dst->data, (int) N, (int) K, stream)
        : rdna4_gemm_ml83_radiance((int) M, a_tiled, a_sc, v.b_lo, v.b_hi, T, colscale,
                                   (float *) dst->data, (int) N, (int) K, stream);
    if (!ok) {
        return false;
    }
    CUDA_CHECK(cudaGetLastError());
    ml83_log_once(tiled ? "prefill-radiance-tiled" : "prefill-radiance", M, (int32_t) N, (int32_t) K);
    return true;
}
#endif

// Interim route: decode GEMM in 64-row chunks, F32 dst, row-major A only.
static bool ml83_prefill_interim(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * x,
                                 const ml8_3_weight_view & v, int64_t M) {
#ifdef GGML_USE_HIP
    const int64_t K = v.K;
    const int64_t N = v.N;
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<uint8_t> a_fp8(ctx.pool());
    ggml_cuda_pool_alloc<float>   a_sc(ctx.pool());
    if (x->type == GGML_TYPE_F32) {
        a_fp8.alloc((size_t) ML83_PREFILL_CHUNK * (size_t) K);
        a_sc.alloc((size_t) ML83_PREFILL_CHUNK);
    }
    const uint8_t * x_bytes    = (const uint8_t *) x->data;
    const float   * scale_base = (const float *) ((const uint8_t *) x->data + (size_t) M * (size_t) K);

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
    ml83_log_once("prefill-interim", M, (int32_t) N, (int32_t) K);
    return true;
#else
    GGML_UNUSED(ctx); GGML_UNUSED(dst); GGML_UNUSED(x); GGML_UNUSED(v); GGML_UNUSED(M);
    return false;
#endif
}

bool ggml_cuda_ml8_3_prefill(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * x) {
#ifdef GGML_USE_HIP
    if (!ggml_cuda_ml8_3_device_supported(ctx.device)) {
        return false;
    }
    ml8_3_weight_view v;
    int64_t M = 0;
    if (!ml8_3_route_check(dst, x, &v, &M)) {
        return false;
    }
    const bool tiled = x->type == GGML_TYPE_I8 &&
        (ggml_get_op_params_i32(x, ML8_QROT_OP_PARAM_FLAGS) & ML8_QROT_FLAG_TILED);
    const int  mode  = ggml_cuda_ml8_4_prefill_radiance_mode();

    // Radiance needs K % 128 (retile + GEMM). A tiled activation has no other consumer.
    if (mode != 0 && v.K % 128 == 0) {
        if (ml83_prefill_radiance(ctx, dst, x, v, M, tiled, mode)) {
            return true;
        }
    }
    if (tiled) {
        return false;   // dispatcher aborts: tiled A has no row-major fallback
    }
    if (dst->type != GGML_TYPE_F32) {
        return false;   // bf16 dst is radiance-only
    }
    return ml83_prefill_interim(ctx, dst, x, v, M);
#else
    GGML_UNUSED(ctx); GGML_UNUSED(dst); GGML_UNUSED(x);
    return false;
#endif
}
