// GGML_OP_MOE_ROUTE_POST and GGML_OP_MOE_TAIL on CUDA/HIP (see ggml.h): the qwen4exp MoE routing after the router
// logits and the MoE tail (cast, shared-expert gate, add), one launch each.
// Arithmetic mirrors the ggml op chain these replace (soft_max, argsort DESC bitonic network, get_rows, sum_rows,
// clamp, div, sigmoid; cast, mul, add), in the same operation order, so the results match the chain bit for bit
// (checked by MOE_ROUTE_POST / MOE_TAIL cases in tests/test-backend-ops.cpp). Only E = 512 and K = 10 are supported.
#include "common.cuh"

#define MR_E      512
#define MR_K      10
#define MR_CLAMP  6.103515625e-5f
#define MR_TAIL_BS 256

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

// warp butterfly over 32 lanes, same offsets as ggml's warp_reduce_sum
static __device__ __forceinline__ float mr_bfly32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, off, 32);
    }
    return v;
}

// one block per token, MR_E threads (one per expert)
static __global__ __launch_bounds__(MR_E) void moe_route_post_k(
        const float * __restrict__ logits, const float * __restrict__ shlog, const int64_t shlog_stride,
        int32_t * __restrict__ ids, float * __restrict__ w_out, float * __restrict__ sg_out) {
    __shared__ float P[MR_E];
    __shared__ int   D[MR_E];
    __shared__ float wmax[MR_E / 32];
    __shared__ float wsum[MR_E / 32];

    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float xv = logits[(size_t) t * MR_E + tid];

    // soft_max: block max (order free), then exp and the block sum in ggml's order
    float m = xv;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, off, 32));
    }
    if (lane == 0) {
        wmax[warp] = m;
    }
    __syncthreads();
    float mx = wmax[0];
    for (int i = 1; i < MR_E / 32; ++i) {
        mx = fmaxf(mx, wmax[i]);
    }
    const float e = expf(xv - mx);

    const float ws = mr_bfly32(e);
    if (lane == 0) {
        wsum[warp] = ws;
    }
    __syncthreads();
    const float S   = mr_bfly32(lane < MR_E / 32 ? wsum[lane] : 0.0f);
    const float inv = 1.0f / S;
    P[tid] = e * inv;
    D[tid] = tid;
    __syncthreads();

    // argsort DESC, the ggml k_argsort_f32_i32 network
    for (int k = 2; k <= MR_E; k *= 2) {
        for (int j = k / 2; j > 0; j /= 2) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                if ((tid & k) == 0) {
                    if (P[D[tid]] < P[D[ixj]]) { const int tmp = D[tid]; D[tid] = D[ixj]; D[ixj] = tmp; }
                } else {
                    if (P[D[tid]] > P[D[ixj]]) { const int tmp = D[tid]; D[tid] = D[ixj]; D[ixj] = tmp; }
                }
            }
            __syncthreads();
        }
    }

    // get_rows, sum_rows over the K selected values, clamp, div
    float wv = 0.0f;
    if (tid < MR_K) {
        const int id = D[tid];
        wv = P[id];
        ids[t * MR_K + tid] = id;
    }
    const float sum = mr_bfly32(tid < MR_K ? wv : 0.0f);
    const float s   = sum < MR_CLAMP ? MR_CLAMP : sum;
    if (tid < MR_K) {
        w_out[t * MR_K + tid] = wv / s;
    }

    if (tid == 0) {
        sg_out[t] = 1.0f / (1.0f + expf(-shlog[(size_t) t * shlog_stride]));
    }
}

// out = (sh * sg[t]) + float(moe), elementwise over [N, T]
static __global__ __launch_bounds__(MR_TAIL_BS) void moe_tail_k(
        const uint16_t * __restrict__ moe, const float * __restrict__ sh, const float * __restrict__ sg,
        float * __restrict__ out, const int64_t N, const int64_t total) {
    const int64_t idx = (int64_t) blockIdx.x * MR_TAIL_BS + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int64_t t = idx / N;
    const float m = __uint_as_float(((uint32_t) moe[idx]) << 16);   // bf16 -> f32, exact
    const float g = sh[idx] * sg[t];
    out[idx] = g + m;
}

bool ggml_cuda_moe_route_post_supported(const ggml_tensor * dst) {
    const ggml_tensor * logits = dst->src[0];
    const ggml_tensor * shlog  = dst->src[1];
    if (logits->type != GGML_TYPE_F32 || shlog->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (ggml_get_op_params_i32(dst, 0) != MR_K) {
        return false;
    }
    if (logits->ne[0] != MR_E || logits->ne[2] != 1 || logits->ne[3] != 1 || logits->ne[1] < 1) {
        return false;
    }
    if (logits->nb[0] != sizeof(float) || logits->nb[1] != MR_E * sizeof(float)) {
        return false;
    }
    if (shlog->ne[0] != 1 || shlog->ne[1] != logits->ne[1] || shlog->nb[0] != sizeof(float)) {
        return false;
    }
    return true;
}

void ggml_cuda_op_moe_route_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_moe_route_post_supported(dst));

    const ggml_tensor * logits = dst->src[0];
    const ggml_tensor * shlog  = dst->src[1];
    const int64_t T = logits->ne[1];
    const int64_t K = ggml_get_op_params_i32(dst, 0);

    int32_t * ids = (int32_t *) dst->data;
    float   * w   = (float *) dst->data + T * K;
    float   * sg  = w + T * K;

    moe_route_post_k<<<dim3((unsigned) T), dim3(MR_E), 0, ctx.stream()>>>(
        (const float *) logits->data, (const float *) shlog->data, shlog->nb[1] / sizeof(float), ids, w, sg);
}

bool ggml_cuda_moe_tail_supported(const ggml_tensor * dst) {
    const ggml_tensor * moe   = dst->src[0];
    const ggml_tensor * shexp = dst->src[1];
    const ggml_tensor * sg    = dst->src[2];
    if (moe->type != GGML_TYPE_BF16 || shexp->type != GGML_TYPE_F32 || sg->type != GGML_TYPE_F32 ||
        dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(moe) || !ggml_is_contiguous(shexp) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (sg->ne[0] != 1 || sg->ne[1] != dst->ne[1] || sg->nb[0] != sizeof(float) || sg->nb[1] != sizeof(float)) {
        return false;
    }
    return moe->ne[2] == 1 && moe->ne[3] == 1 && dst->ne[2] == 1 && dst->ne[3] == 1;
}

void ggml_cuda_op_moe_tail(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_moe_tail_supported(dst));

    const ggml_tensor * moe   = dst->src[0];
    const ggml_tensor * shexp = dst->src[1];
    const ggml_tensor * sg    = dst->src[2];
    const int64_t N     = dst->ne[0];
    const int64_t total = N * dst->ne[1];

    const int64_t blocks = (total + MR_TAIL_BS - 1) / MR_TAIL_BS;
    moe_tail_k<<<dim3((unsigned) blocks), dim3(MR_TAIL_BS), 0, ctx.stream()>>>(
        (const uint16_t *) moe->data, (const float *) shexp->data, (const float *) sg->data,
        (float *) dst->data, N, total);
}
