#include "dflash_conv.cuh"

// GGML_OP_DFLASH_CONV (see ggml_dflash_conv): one thread per (channel, token); the taps
// walk back inside the token's block only (block-causal, zero left padding).
static __global__ void k_dflash_conv(const float * __restrict__ x, const float * __restrict__ dyn,
                                     const float * __restrict__ base, float * __restrict__ y,
                                     const int H, const int T, const int ks, const int ng,
                                     const int group_size, const int block_size, const int side, const int n_taps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (c >= H || t >= T) {
        return;
    }
    const int pos = t % block_size;
    const float * d = dyn + (int64_t) t * ng * ks * 2 + (int64_t) side * ks * ng + c / group_size;
    const float * b = base + (int64_t) side * ks * H + c;
    float acc = 0.0f;
    for (int tap = 0; tap < n_taps && tap <= pos; ++tap) {
        const float w = d[tap * ng] + b[(int64_t) tap * H];
        acc += w * x[(int64_t) (t - tap) * H + c];
    }
    y[(int64_t) t * H + c] = acc;
}

void ggml_cuda_op_dflash_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * hid = dst->src[0];
    const ggml_tensor * dyn = dst->src[1];
    const ggml_tensor * bas = dst->src[2];
    const int side       = ggml_get_op_params_i32(dst, 0);
    const int group_size = ggml_get_op_params_i32(dst, 1);
    const int block_size = ggml_get_op_params_i32(dst, 2);
    const int H  = (int) hid->ne[0];
    const int T  = (int) (ggml_nelements(hid) / H);
    const int ks = (int) bas->ne[1];
    const int ng = H / group_size;
    const int n_taps = ks < block_size ? ks : block_size;
    GGML_ASSERT(ggml_is_contiguous(hid) && ggml_is_contiguous(dyn) && ggml_is_contiguous(bas) && ggml_is_contiguous(dst));

    const int bs = 256;
    const dim3 grid((H + bs - 1) / bs, T, 1);
    k_dflash_conv<<<grid, bs, 0, ctx.stream()>>>((const float *) hid->data, (const float *) dyn->data,
        (const float *) bas->data, (float *) dst->data, H, T, ks, ng, group_size, block_size, side, n_taps);
    CUDA_CHECK(cudaGetLastError());
}
