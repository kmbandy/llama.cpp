#include "scale.cuh"
#include "xgate.cuh"
#include "convert.cuh"

#define MAX_GRIDDIM_X 0x7FFFFFFF

// src and dst may be views: rows are contiguous, dims 1..3 follow the strides (in elements).
// BF16 activation coverage (2026-09-18); F16 for the f16 recurrent state.
template <typename T>
static __global__ void scale_f32(const T * x, T * dst, const float scale, const float bias, const uint32_t k,
                                 const uint3 ne0, const uint3 ne1, const uint3 ne2,
                                 const uint32_t s01, const uint32_t s02, const uint32_t s03,
                                 const uint32_t s1,  const uint32_t s2,  const uint32_t s3) {
    ggml_cuda_pdl_lc();
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    if (i >= k) {
        return;
    }

    const uint2 d0 = fast_div_modulo(i,    ne0); // <i / ne0, i0>
    const uint2 d1 = fast_div_modulo(d0.x, ne1); // <i / (ne0*ne1), i1>
    const uint2 d2 = fast_div_modulo(d1.x, ne2); // <i3, i2>

    const size_t i_src = d0.y + size_t(d1.y)*s01 + size_t(d2.y)*s02 + size_t(d2.x)*s03;
    const size_t i_dst = d0.y + size_t(d1.y)*s1  + size_t(d2.y)*s2  + size_t(d2.x)*s3;

    dst[i_dst] = ggml_cuda_cast<T>(scale * ggml_cuda_cast<float>(x[i_src]) + bias);
}

// MT_WIDE_KERNELS: scale_f32's grid-stride loop already covers most shapes
// in a single iteration once nelements/CUDA_SCALE_BLOCK_SIZE exceeds a few
// thousand blocks, but small/medium tensors on the TP critical path (e.g. a
// per-tensor scale applied to something narrower than the 5120-wide hidden
// dim) can land with only a few hundred blocks -- not enough resident waves
// to hide latency on gfx1201's 64 CUs. This path forces a wide grid
// (>=4096 blocks where the element count allows) and reads/writes 128-bit
// (VEC-element) chunks per iteration instead of 1 scalar per thread, so a
// grid-stride loop that used to need several iterations for a modest
// nelements now needs <=2. Arithmetic (scale*x+bias, same cast order) is
// bit-for-bit identical to the scalar kernel. Only used for fully contiguous
// src/dst (the strided kernel above handles views).
template <typename T>
static __global__ void scale_f32_vec16(const T * __restrict__ x, T * __restrict__ dst,
                                       const float scale, const float bias, const int64_t nelements) { XGATE_SCOPE_NOINV();  // GGML_HIP_XGATE
    constexpr int VEC = 16 / (int) sizeof(T);
    const int64_t ne_vec = nelements / VEC;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t iv = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; iv < ne_vec; iv += stride) {
        const uint4 xv = *reinterpret_cast<const uint4 *>(x + (size_t) iv * VEC);
        const T * xs = reinterpret_cast<const T *>(&xv);
        T out[VEC];
        #pragma unroll
        for (int j = 0; j < VEC; ++j) {
            out[j] = (T) (scale * (float) xs[j] + bias);
        }
        *reinterpret_cast<uint4 *>(dst + (size_t) iv * VEC) = *reinterpret_cast<const uint4 *>(out);
    }
    for (int64_t i = ne_vec * VEC + (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < nelements; i += stride) {
        dst[i] = (T) (scale * (float) x[i] + bias);
    }
}

template <typename T>
static void scale_f32_cuda(const T * x, T * dst, const float scale, const float bias, const ggml_tensor * src0, const ggml_tensor * t, cudaStream_t stream) {
    const int64_t k  = ggml_nelements(src0);
    const size_t  ts = sizeof(T);
    GGML_ASSERT(k <= std::numeric_limits<uint32_t>::max());

    constexpr int VEC = 16 / (int) sizeof(T);
    if (ggml_cuda_mt_wide_kernels_enabled() && VEC > 1 && k >= VEC && (k % VEC) == 0 &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(t) &&
        (((uintptr_t) x) % 16) == 0 && (((uintptr_t) dst) % 16) == 0) {
        const int64_t ne_vec = k / VEC;
        constexpr int block = 256;
        const int64_t needed = (ne_vec + block - 1) / block;
        // Wide grid target (>=4096 blocks) capped so we never launch more
        // blocks than there is vectorized work for, and never past the
        // gridDim.x limit.
        const int64_t grid = std::max<int64_t>(1, std::min<int64_t>(std::max<int64_t>(needed, 4096), std::min<int64_t>(ne_vec, MAX_GRIDDIM_X)));
        scale_f32_vec16<T><<<(unsigned) grid, block, 0, stream>>>(x, dst, scale, bias, k);
        return;
    }

    const uint3 ne0 = init_fastdiv_values(src0->ne[0]);
    const uint3 ne1 = init_fastdiv_values(src0->ne[1]);
    const uint3 ne2 = init_fastdiv_values(src0->ne[2]);

    const int64_t num_blocks = (k + CUDA_SCALE_BLOCK_SIZE - 1) / CUDA_SCALE_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(MIN(MAX_GRIDDIM_X, num_blocks), CUDA_SCALE_BLOCK_SIZE, 0, stream);
    ggml_cuda_kernel_launch(scale_f32<T>, launch_params, x, dst, scale, bias, (uint32_t) k, ne0, ne1, ne2,
        src0->nb[1]/ts, src0->nb[2]/ts, src0->nb[3]/ts,
        t->nb[1]/ts,    t->nb[2]/ts,    t->nb[3]/ts);
}

void ggml_cuda_op_scale(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    cudaStream_t stream = ctx.stream();

    // BF16 activation coverage (2026-09-18)
    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT(dst->type == src0->type);
    GGML_ASSERT(ggml_is_contiguous_rows(src0) && ggml_is_contiguous_rows(dst));

    float scale;
    float bias;
    memcpy(&scale, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&bias,  (float *) dst->op_params + 1, sizeof(float));

    if (src0->type == GGML_TYPE_BF16) {
        scale_f32_cuda((const nv_bfloat16 *) src0->data, (nv_bfloat16 *) dst->data, scale, bias, src0, dst, stream);
    } else if (src0->type == GGML_TYPE_F16) {
        // f16 recurrent state (LLAMA_SSM_STATE_TYPE=f16): build_rs zeroes a new sequence's row with scale 0
        scale_f32_cuda((const half *) src0->data, (half *) dst->data, scale, bias, src0, dst, stream);
    } else {
        scale_f32_cuda((const float *) src0->data, (float *) dst->data, scale, bias, src0, dst, stream);
    }
}
