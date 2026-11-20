#include "mmv-smallm.cuh"

#include <cstdlib>
#include <cstring>

#define SMALLM_WARPS        4                       // rows per block (one warp per weight row)
#define SMALLM_THREADS      (SMALLM_WARPS * 32)
#define SMALLM_LDS_FLOATS   8192                    // 32 KiB of staged activations per block
#define SMALLM_MAX_ITERS    8                       // float4 weight loads in flight per lane per K chunk

template <int NC>
struct smallm_cfg {
    static constexpr int kc_raw = SMALLM_LDS_FLOATS / NC;
    static constexpr int kc_cap = kc_raw < 1024 ? kc_raw : 1024;
    static constexpr int KC     = (kc_cap / 128) * 128; // K elements per chunk, multiple of 128 (one warp float4 sweep)
    static constexpr int KC4    = KC / 4;
    static constexpr int ITERS  = KC / 128;
    static_assert(KC >= 128 && ITERS <= SMALLM_MAX_ITERS, "bad smallm config");
};

static __device__ __forceinline__ float4 smallm_load4(const float * p) {
    return *reinterpret_cast<const float4 *>(p);
}

static __device__ __forceinline__ float4 smallm_load4(const half * p) {
    const uint2 u = *reinterpret_cast<const uint2 *>(p);
    const float2 a = __half22float2(*reinterpret_cast<const half2 *>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const half2 *>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

static __device__ __forceinline__ float4 smallm_load4(const nv_bfloat16 * p) {
    const uint2 u = *reinterpret_cast<const uint2 *>(p);
    return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u),
                       __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
}

// NC = compile-time column capacity (>= ncols); ncols = actual columns.
template <typename T, int NC>
__launch_bounds__(SMALLM_THREADS, 4)
static __global__ void mul_mat_smallm_gemv(
        const T * __restrict__ w, const float * __restrict__ x, float * __restrict__ dst,
        const int K, const int nrows, const int ncols,
        const int64_t w_stride /* elements */, const int64_t x_stride /* floats */, const int64_t dst_stride /* floats */) {
    using cfg = smallm_cfg<NC>;
    __shared__ float4 xs[SMALLM_LDS_FLOATS / 4];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row  = blockIdx.x * SMALLM_WARPS + warp;
    const bool row_ok = row < nrows;

    const T * wr = w + (int64_t) (row_ok ? row : 0) * w_stride;

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        acc[c] = 0.0f;
    }

    const int K4 = K >> 2;
    for (int k4_0 = 0; k4_0 < K4; k4_0 += cfg::KC4) {
        const int kc4 = min(cfg::KC4, K4 - k4_0);

        // issue the weight loads first so their latency overlaps the activation staging
        float4 wv[cfg::ITERS];
#pragma unroll
        for (int j = 0; j < cfg::ITERS; ++j) {
            const int k4 = lane + 32 * j;
            wv[j] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (row_ok && k4 < kc4) {
                wv[j] = smallm_load4(wr + 4 * (int64_t) (k4_0 + k4));
            }
        }

        __syncthreads(); // previous chunk's LDS readers are done
        for (int c = 0; c < ncols; ++c) {
            const float4 * xc = reinterpret_cast<const float4 *>(x + (int64_t) c * x_stride) + k4_0;
            for (int k4 = tid; k4 < kc4; k4 += SMALLM_THREADS) {
                xs[c * cfg::KC4 + k4] = xc[k4];
            }
        }
        __syncthreads();

#pragma unroll
        for (int j = 0; j < cfg::ITERS; ++j) {
            const int k4 = lane + 32 * j;
            if (k4 < kc4) {
                const float4 wj = wv[j];
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const float4 xv = xs[c * cfg::KC4 + k4]; // padded columns (c >= ncols) read stale LDS; discarded
                    acc[c] = fmaf(wj.x, xv.x, acc[c]);
                    acc[c] = fmaf(wj.y, xv.y, acc[c]);
                    acc[c] = fmaf(wj.z, xv.z, acc[c]);
                    acc[c] = fmaf(wj.w, xv.w, acc[c]);
                }
            }
        }
    }

#pragma unroll
    for (int c = 0; c < NC; ++c) {
        acc[c] = warp_reduce_sum<32>(acc[c]);
    }
    if (lane == 0 && row_ok) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c < ncols) {
                dst[(int64_t) c * dst_stride + row] = acc[c];
            }
        }
    }
}

template <typename T, int NC>
static void smallm_launch(const T * w, const float * x, float * dst, int K, int nrows, int ncols,
        int64_t w_stride, int64_t x_stride, int64_t dst_stride, cudaStream_t stream) {
    const dim3 grid((nrows + SMALLM_WARPS - 1) / SMALLM_WARPS);
    mul_mat_smallm_gemv<T, NC><<<grid, SMALLM_THREADS, 0, stream>>>(w, x, dst, K, nrows, ncols, w_stride, x_stride, dst_stride);
}

template <typename T>
static void smallm_dispatch(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, cudaStream_t stream) {
    const int     K          = (int) src0->ne[0];
    const int     nrows      = (int) src0->ne[1];
    const int     ncols      = (int) src1->ne[1];
    const int64_t w_stride   = (int64_t) (src0->nb[1] / sizeof(T));
    const int64_t x_stride   = (int64_t) (src1->nb[1] / sizeof(float));
    const int64_t dst_stride = (int64_t) (dst->nb[1] / sizeof(float));
    const T *     w   = (const T *) src0->data;
    const float * x   = (const float *) src1->data;
    float *       out = (float *) dst->data;

#define SMALLM_CASE(NCV) \
    smallm_launch<T, NCV>(w, x, out, K, nrows, ncols, w_stride, x_stride, dst_stride, stream); return;

    if (ncols <= 1)  { SMALLM_CASE(1)  }
    if (ncols <= 2)  { SMALLM_CASE(2)  }
    if (ncols <= 3)  { SMALLM_CASE(3)  }
    if (ncols <= 4)  { SMALLM_CASE(4)  }
    if (ncols <= 8)  { SMALLM_CASE(8)  }
    if (ncols <= 12) { SMALLM_CASE(12) }
    if (ncols <= 16) { SMALLM_CASE(16) }
    if (ncols <= 20) { SMALLM_CASE(20) }
    if (ncols <= 24) { SMALLM_CASE(24) }
    if (ncols <= 28) { SMALLM_CASE(28) }
    SMALLM_CASE(32)
#undef SMALLM_CASE
}

static int smallm_mode() {
    static const int mode = []() {
        const char * e = getenv("GGML_CUDA_F32_SMALLM_GEMV");
        return e ? atoi(e) : 0;
    }();
    return mode;
}

bool ggml_cuda_should_use_smallm_gemv(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int warp_size) {
    const int mode = smallm_mode();
    if (mode <= 0 || warp_size != 32) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 && !(mode >= 2 && (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16))) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (src1->ne[1] < 1 || src1->ne[1] > GGML_CUDA_SMALLM_MAX_COLS) {
        return false;
    }
    if (src0->ne[0] % 4 != 0 || src0->ne[0] != src1->ne[0] || src0->ne[1] > 8192) {
        return false;
    }
    const size_t ts = ggml_type_size(src0->type);
    if (src0->nb[0] != ts || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    // vector-load alignment: 4 elements per load (16 B for F32, 8 B for 16-bit); float4 for activations
    const size_t w_align = 4 * ts;
    if (src0->nb[1] % w_align != 0 || (uintptr_t) src0->data % w_align != 0) {
        return false;
    }
    if (src1->nb[1] % 16 != 0 || (uintptr_t) src1->data % 16 != 0) {
        return false;
    }
    if (dst->nb[1] % sizeof(float) != 0) {
        return false;
    }
    return true;
}

void ggml_cuda_mul_mat_smallm_gemv(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();
    switch (src0->type) {
        case GGML_TYPE_F32:  smallm_dispatch<float>(src0, src1, dst, stream);       break;
        case GGML_TYPE_F16:  smallm_dispatch<half>(src0, src1, dst, stream);        break;
        case GGML_TYPE_BF16: smallm_dispatch<nv_bfloat16>(src0, src1, dst, stream); break;
        default: GGML_ABORT("smallm gemv: unsupported type");
    }
    CUDA_CHECK(cudaGetLastError());
}
