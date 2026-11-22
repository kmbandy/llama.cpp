#include "common.cuh"
#include "ssm-conv.cuh"
#include "unary.cuh"
#include "convert.cuh"
#include "graph.cuh"
#include "mt_gdn_r4d.cuh"  // GGML_HIP_R4D-gated R4D conv-side hook (no-op stub otherwise; MAD-406)

#include <unordered_map>
#include <unordered_set>

// BF16 activation coverage (2026-09-18): src0 (conv_x), the conv weight (src1) and dst
// are each independently templated (f32 or bf16); bias stays f32. Internal math is fp32.
template <bool apply_silu, size_t split_d_inner, size_t d_conv, typename T = float, typename Tout = T, typename W = float>
static __global__ void ssm_conv_f32(const T * src0_ptr, const W * src1_ptr,
                                    const float * bias_ptr,
                                    const int src0_nb0, const int src0_nb1, const int src0_nb2, const int src1_nb1,
                                    Tout * dst_ptr, const int dst_nb0, const int dst_nb1, const int dst_nb2,
                                    const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const T     * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const W     * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    Tout        * GGML_CUDA_RESTRICT dst  = dst_ptr;
    GGML_UNUSED(src0_nb0);
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const T     * x_block = (const T *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const W     * w_block = (const W *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    Tout        * y_block = (Tout *) ((char *) dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(T);
    const int stride_w = src1_nb1 / sizeof(W);
    const int stride_y = dst_nb1 / sizeof(Tout);

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = (float) w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = (float) x_block[tid * stride_x + j];
            }
        } else {
            x[(i - 1) % d_conv] = (float) x_block[tid * stride_x + i + d_conv - 1];
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = (Tout) (apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf);
    }
}

template <bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t, typename T = float, typename Tout = T, typename W = float>
static __global__ void ssm_conv_long_token_f32(const T * __restrict__ src0, const W * __restrict__ src1,
                                               const float * __restrict__ bias,
                                               const int src0_nb0, const int src0_nb1, const int src0_nb2,
                                               const int src1_nb1, Tout * __restrict__ dst, const int dst_nb0,
                                               const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int bidz = blockIdx.z;

    const T     * x_block = (const T *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1 +
                                             bidz * split_n_t * src0_nb0);
    const W     * w_block = (const W *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    Tout        * y_block =
        (Tout *) ((char *) dst + bidx * dst_nb2 + bidz * split_n_t * dst_nb1 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(T);
    const int stride_w = src1_nb1 / sizeof(W);
    const int stride_y = dst_nb1 / sizeof(Tout);

    const int64_t local_n_t = min(split_n_t, n_t - bidz * split_n_t);
    const int     n_cols    = d_conv - 1 + split_n_t;

    extern __shared__ float smem[];

    constexpr int load_cols   = d_conv - 1 + split_n_t;
    constexpr int total_elems = split_d_inner * load_cols;
    int row = tid / load_cols;
    int col = tid % load_cols;
#pragma unroll
    for (int idx = 0; idx < total_elems; idx += split_d_inner) {
        if (row < (int)split_d_inner) {
            smem[row * n_cols + col] = (float) x_block[row * stride_x + col];
        }

        col += split_d_inner;
        row += col / load_cols;
        col  = col % load_cols;
        if (idx >= total_elems - tid - split_d_inner) {
            break;
        }
    }
    __syncthreads();

    // Load weights into registers (done once, small)
    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = (float) w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    // Compute from shared memory
    for (int64_t i = 0; i < local_n_t; i++) {
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += smem[tid * n_cols + i + j] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = (Tout) (apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf);
    }
}

template <bool apply_silu, typename T = float, typename Tout = T, typename W = float>
static void ssm_conv_f32_cuda(const T * src0, const W * src1, const float * bias, const int src0_nb0, const int src0_nb1,
                              const int src0_nb2, const int src1_nb1, Tout * dst, const int dst_nb0, const int dst_nb1,
                              const int dst_nb2, const int64_t nc, const int64_t nr, const int64_t n_t,
                              const int64_t n_s, cudaStream_t stream) {
    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        if (n_t <= 32) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, stream);
            ggml_cuda_kernel_launch(ssm_conv_f32<apply_silu, threads, kNC, T, Tout, W>, launch_params, src0, src1, bias, src0_nb0, src0_nb1,
                                                                        src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        } else {
            const int64_t split_n_t = 32;
            dim3          blocks(n_s, (nr + threads - 1) / threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t  smem_size = threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token_f32<apply_silu, threads, kNC, split_n_t, T, Tout, W><<<blocks, threads, smem_size, stream>>>(
                src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        }
    };

    switch (nc) {
        case 2:  launch_kernel(std::integral_constant<int, 2 >{}); break;
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        case 7:  launch_kernel(std::integral_constant<int, 7 >{}); break;
        case 9:  launch_kernel(std::integral_constant<int, 9 >{}); break;
        case 15: launch_kernel(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 2, 3, 4, 5, 7, 9, 15 right now.");
    }
}

// Decode conv-state writeback folded into the concat-elided conv kernels: the new state of seq s is the
// d_conv-1 combined columns [wb_col, wb_col + d_conv-1) of [state | qkv], written as row
// wb + s*wb_nb2 + c*(d_conv-1) + j of the f32 conv cache (the layout of build_conv_state's deferred CPY).
// Speculative rollback (n_rs_seq > 0) writes up to SSM_CONV_WB_MAX snapshot windows the same way:
// window i is the d_conv-1 columns from xcol[i], written to xdata[i] (same per-seq/channel layout).
#define SSM_CONV_WB_MAX 8
struct ssm_conv_wb {
    float * data   = nullptr; // nullptr: no writeback
    int64_t nb2    = 0;       // bytes between sequences
    int64_t col    = 0;       // first combined column of the new state
    int     n_x    = 0;       // extra snapshot windows
    float * xdata[SSM_CONV_WB_MAX - 1] = {};
    int64_t xcol[SSM_CONV_WB_MAX - 1]  = {};
};

template <size_t d_conv, typename Tin>
static __device__ __forceinline__ void ssm_conv_write_window(float * data, const int64_t col0, const int64_t nb2, const Tin * st,
                                                             const char * qk, const int64_t qkv_nb0, const int64_t s, const int64_t c) {
#pragma unroll
    for (size_t j = 0; j < d_conv - 1; j++) {
        const int64_t col = col0 + j;
        const float   x   = ggml_cuda_cast<float>(col < (int64_t) (d_conv - 1) ? st[col] : *(const Tin *) (qk + (col - (d_conv - 1)) * qkv_nb0));
        *(float *) ((char *) data + s * nb2 + (c * (int64_t) (d_conv - 1) + (int64_t) j) * sizeof(float)) = x;
    }
}

template <size_t d_conv, typename Tin>
static __device__ __forceinline__ void ssm_conv_write_state(const ssm_conv_wb & wb, const Tin * st, const char * qk,
                                                            const int64_t qkv_nb0, const int64_t s, const int64_t c) {
    ssm_conv_write_window<d_conv>(wb.data, wb.col, wb.nb2, st, qk, qkv_nb0, s, c);
    for (int i = 0; i < wb.n_x; ++i) {
        ssm_conv_write_window<d_conv>(wb.xdata[i], wb.xcol[i], wb.nb2, st, qk, qkv_nb0, s, c);
    }
}

// Concat-elided form: SSM_CONV reads the conv state (src[0]) and the transposed qkv (src[1]) of the
// CONCAT that feeds it, instead of the materialized [K-1+T] tensor. Taps are summed in the same order
// as ssm_conv_f32, so the output is bit-identical to the CONCAT path.
static constexpr int64_t ssm_conv_state_tokens = 32; // output tokens per block

template <bool apply_silu, size_t d_conv, typename Tin>
static __global__ void ssm_conv_state_f32(const Tin * __restrict__ state, const Tin * __restrict__ qkv,
                                          const float * __restrict__ weight, const float * __restrict__ bias,
                                          float * __restrict__ dst, const int64_t n_t,
                                          const int64_t state_nb1, const int64_t state_nb2,
                                          const int64_t qkv_nb0, const int64_t qkv_nb1, const int64_t qkv_nb2,
                                          const int64_t w_nb1, const int64_t dst_nb0, const int64_t dst_nb1,
                                          const int64_t dst_nb2, const ssm_conv_wb wb) {
    const int64_t c  = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    const int64_t s  = blockIdx.x;
    const int64_t t0 = (int64_t) blockIdx.z * ssm_conv_state_tokens;

    const Tin   * st = (const Tin *) ((const char *) state + s * state_nb2 + c * state_nb1);
    const char  * qk = (const char *) qkv + s * qkv_nb2 + c * qkv_nb1;
    const float * wc = (const float *) ((const char *) weight + c * w_nb1);
    const float   b  = bias != nullptr ? bias[c] : 0.0f;

    float w[d_conv];
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = wc[j];
    }

    const int64_t t_end = min(t0 + ssm_conv_state_tokens, n_t);
    for (int64_t t = t0; t < t_end; t++) {
        float x[d_conv];
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            // combined column t + j: the first d_conv-1 come from the state, the rest from qkv
            const int64_t col = t + j;
            x[j] = ggml_cuda_cast<float>(col < (int64_t) (d_conv - 1) ? st[col] : *(const Tin *) (qk + (col - (d_conv - 1)) * qkv_nb0));
        }

        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[j] * w[j];
        }
        sumf += b;
        *(float *) ((char *) dst + s * dst_nb2 + t * dst_nb1 + c * dst_nb0) =
            apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
    // after every read of this channel's state: the state may be read in place (wb.data == state rows)
    if (wb.data != nullptr && blockIdx.z == 0) {
        ssm_conv_write_state<d_conv>(wb, st, qk, qkv_nb0, s, c);
    }
}

template <bool apply_silu, typename Tin>
static void ssm_conv_state_f32_cuda(const ggml_tensor * st, const ggml_tensor * qk, const ggml_tensor * w,
                                    const float * bias, const ggml_tensor * out, const ssm_conv_wb & wb, cudaStream_t stream) {
    const dim3 blocks(out->ne[2], out->ne[0] / 128, (out->ne[1] + ssm_conv_state_tokens - 1) / ssm_conv_state_tokens);

    auto launch = [&](auto d_conv) {
        constexpr size_t kNC = decltype(d_conv)::value;
        ssm_conv_state_f32<apply_silu, kNC, Tin><<<blocks, 128, 0, stream>>>(
            (const Tin *) st->data, (const Tin *) qk->data, (const float *) w->data, bias, (float *) out->data,
            out->ne[1], st->nb[1], st->nb[2], qk->nb[0], qk->nb[1], qk->nb[2], w->nb[1],
            out->nb[0], out->nb[1], out->nb[2], wb);
    };

    switch (w->ne[0]) {
        case 3:  launch(std::integral_constant<size_t, 3 >{}); break;
        case 4:  launch(std::integral_constant<size_t, 4 >{}); break;
        case 5:  launch(std::integral_constant<size_t, 5 >{}); break;
        case 9:  launch(std::integral_constant<size_t, 9 >{}); break;
        case 15: launch(std::integral_constant<size_t, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 3, 4, 5, 9, 15 right now.");
    }
}

// Concat-elided conv + SiLU with the delta-net q/k L2-normalize (models.h build_gdn_l2_norm:
// scale(rms_norm(x, eps), post_scale)) folded into the epilogue. One block = 128 channels = one
// head; blocks in the q/k channel range [0, 2*qk_ch) reduce each token's sum of squares across the
// block and write the normalized head straight into qn/kn (the SCALE nodes' dsts), the v range is
// written to dst as before. The q/k range of dst is left unwritten (its only readers are skipped).
template <size_t d_conv, typename Tin>
static __global__ void ssm_conv_state_l2_f32(const Tin * __restrict__ state, const Tin * __restrict__ qkv,
                                             const float * __restrict__ weight, float * __restrict__ dst,
                                             float * __restrict__ qn, float * __restrict__ kn, const int64_t n_t,
                                             const int64_t state_nb1, const int64_t state_nb2,
                                             const int64_t qkv_nb0, const int64_t qkv_nb1, const int64_t qkv_nb2,
                                             const int64_t w_nb1, const int64_t dst_nb1, const int64_t dst_nb2,
                                             const int64_t qk_ch, const int64_t n_nb1, const int64_t n_nb2,
                                             const int64_t n_nb3, const float eps, const float post_scale,
                                             const ssm_conv_wb wb) {
    constexpr int NT     = ssm_conv_state_tokens;
    constexpr int NWARPS = 128 / WARP_SIZE;

    const int64_t c0 = (int64_t) blockIdx.y * 128;
    const int64_t c  = c0 + threadIdx.x;
    const int64_t s  = blockIdx.x;
    const int64_t t0 = (int64_t) blockIdx.z * NT;

    const Tin   * st = (const Tin *) ((const char *) state + s * state_nb2 + c * state_nb1);
    const char  * qk = (const char *) qkv + s * qkv_nb2 + c * qkv_nb1;
    const float * wc = (const float *) ((const char *) weight + c * w_nb1);

    float w[d_conv];
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = wc[j];
    }

    auto conv_at = [&](const int64_t t) {
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            const int64_t col = t + j;
            const float   x   = ggml_cuda_cast<float>(col < (int64_t) (d_conv - 1) ? st[col] : *(const Tin *) (qk + (col - (d_conv - 1)) * qkv_nb0));
            sumf += x * w[j];
        }
        return ggml_cuda_op_silu_single(sumf);
    };

    const int64_t t_end = min(t0 + NT, n_t);
    if (c0 >= 2 * qk_ch) {
        for (int64_t t = t0; t < t_end; t++) {
            *(float *) ((char *) dst + s * dst_nb2 + t * dst_nb1 + c * sizeof(float)) = conv_at(t);
        }
        if (wb.data != nullptr && blockIdx.z == 0) {
            ssm_conv_write_state<d_conv>(wb, st, qk, qkv_nb0, s, c);
        }
        return;
    }

    __shared__ float part[NWARPS][NT];
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;

    float y[NT];
#pragma unroll
    for (int i = 0; i < NT; i++) {
        y[i] = t0 + i < t_end ? conv_at(t0 + i) : 0.0f;
        const float ss = warp_reduce_sum(y[i] * y[i]);
        if (lane == 0) {
            part[warp][i] = ss;
        }
    }
    if (wb.data != nullptr && blockIdx.z == 0) {
        ssm_conv_write_state<d_conv>(wb, st, qk, qkv_nb0, s, c);
    }
    __syncthreads();

    const bool    is_k = c0 >= qk_ch;
    const int64_t h    = (c0 - (is_k ? qk_ch : 0)) / 128;
    char        * out  = (char *) (is_k ? kn : qn) + s * n_nb3 + h * n_nb1 + threadIdx.x * sizeof(float);
#pragma unroll
    for (int i = 0; i < NT; i++) {
        if (t0 + i < t_end) {
            float ss = 0.0f;
#pragma unroll
            for (int k = 0; k < NWARPS; k++) {
                ss += part[k][i];
            }
            const float scale = rsqrtf(ss / 128.0f + eps);
            *(float *) (out + (t0 + i) * n_nb2) = (scale * y[i]) * post_scale;
        }
    }
}

// CONCAT nodes whose SSM_CONV consumer reads them directly (see ggml_cuda_ssm_conv_try_elide_concat)
static thread_local std::unordered_set<const ggml_tensor *> g_ssm_conv_elided_concat;
// elided CONCATs whose deferred conv-state CPY the conv kernel performs instead, and those CPYs
static thread_local std::unordered_map<const ggml_tensor *, ssm_conv_wb> g_ssm_conv_wb;
static thread_local std::unordered_map<const ggml_tensor *, std::vector<const ggml_tensor *>> g_ssm_conv_wb_cpy;

static ssm_conv_wb ssm_conv_wb_for(const ggml_tensor * cat) {
    const auto it = g_ssm_conv_wb.find(cat);
    return it != g_ssm_conv_wb.end() ? it->second : ssm_conv_wb{};
}

const std::vector<const ggml_tensor *> * ggml_cuda_ssm_conv_wb_cpys(const ggml_tensor * cat) {
    const auto it = g_ssm_conv_wb_cpy.find(cat);
    return it != g_ssm_conv_wb_cpy.end() ? &it->second : nullptr;
}

// byte extents of a and b intersect. With the CONCAT elided, the allocator treats the conv state and
// qkv as dead once the CONCAT has run, so a dst written by the conv kernel may sit on top of them.
static bool ssm_conv_ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

static bool ssm_conv_dst_overlaps_inputs(const ggml_tensor * cat, const ggml_tensor * w, const ggml_tensor * dst, const char * who) {
    for (const ggml_tensor * in : { (const ggml_tensor *) cat->src[0], (const ggml_tensor *) cat->src[1], w }) {
        if (ssm_conv_ranges_overlap(dst, in)) {
            static thread_local int n_logged = 0;
            if (n_logged++ < 16) {
                fprintf(stderr, "ssm_conv %s: declined, %s overlaps input %s (T=%lld)\n", who, dst->name, in->name,
                        (long long) cat->src[1]->ne[0]);
            }
            return true;
        }
    }
    return false;
}

bool ggml_cuda_op_ssm_conv_silu_l2(ggml_backend_cuda_context & ctx, const ggml_tensor * conv, ggml_tensor * silu,
                                   ggml_tensor * qn, ggml_tensor * kn, int64_t qk_ch, float eps, float post_scale) {
    const ggml_tensor * cat = conv->src[0];
    const ggml_tensor * w   = conv->src[1];
    if (g_ssm_conv_elided_concat.count(cat) == 0 || silu->type != GGML_TYPE_F32 || silu->nb[0] != sizeof(float) ||
        qk_ch % 128 != 0 || silu->ne[0] < 2 * qk_ch || silu->ne[0] % 128 != 0) {
        return false;
    }
    for (const ggml_tensor * n : { (const ggml_tensor *) qn, (const ggml_tensor *) kn }) {
        if (n->type != GGML_TYPE_F32 || !ggml_is_contiguous(n) || n->ne[0] != 128 || n->ne[1] != qk_ch / 128 ||
            n->ne[2] != silu->ne[1] || n->ne[3] != silu->ne[2] || n->nb[1] != qn->nb[1] || n->nb[2] != qn->nb[2] ||
            n->nb[3] != qn->nb[3]) {
            return false;
        }
    }
    for (const ggml_tensor * out : { (const ggml_tensor *) silu, (const ggml_tensor *) qn, (const ggml_tensor *) kn }) {
        if (ssm_conv_dst_overlaps_inputs(cat, w, out, "l2")) {
            return false;
        }
    }
    const ggml_tensor * st = cat->src[0];
    const ggml_tensor * qk = cat->src[1];
    const dim3 blocks(silu->ne[2], silu->ne[0] / 128, (silu->ne[1] + ssm_conv_state_tokens - 1) / ssm_conv_state_tokens);

    auto launch_t = [&](auto d_conv, auto tin) {
        constexpr size_t kNC = decltype(d_conv)::value;
        using Tin            = decltype(tin);
        ssm_conv_state_l2_f32<kNC, Tin><<<blocks, 128, 0, ctx.stream()>>>(
            (const Tin *) st->data, (const Tin *) qk->data, (const float *) w->data, (float *) silu->data,
            (float *) qn->data, (float *) kn->data, silu->ne[1], st->nb[1], st->nb[2], qk->nb[0], qk->nb[1], qk->nb[2],
            w->nb[1], silu->nb[1], silu->nb[2], qk_ch, qn->nb[1], qn->nb[2], qn->nb[3], eps, post_scale,
            ssm_conv_wb_for(cat));
    };
    auto launch = [&](auto d_conv) {
        if (cat->type == GGML_TYPE_BF16) {
            launch_t(d_conv, nv_bfloat16{});
        } else {
            launch_t(d_conv, float{});
        }
    };

    switch (w->ne[0]) {
        case 3:  launch(std::integral_constant<size_t, 3>{}); break;
        case 4:  launch(std::integral_constant<size_t, 4>{}); break;
        case 5:  launch(std::integral_constant<size_t, 5>{}); break;
        default: return false;
    }
    return true;
}

void ggml_cuda_ssm_conv_clear_elided() {
    g_ssm_conv_elided_concat.clear();
    g_ssm_conv_wb.clear();
    g_ssm_conv_wb_cpy.clear();
}

bool ggml_cuda_ssm_conv_try_elide_concat(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    // r4d owns the GDN conv-prep fusion for this shape (it reads the CONCAT node itself)
    if (r4d_gdn_conv_enabled() || !ctx.stream_context().concurrent_events.empty()) {
        return false;
    }

    const ggml_tensor * cat = cgraph->nodes[i];
    if (cat->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cat, 0) != 0 || (cat->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    const ggml_tensor * st = cat->src[0]; // conv state [K-1, C, S]
    const ggml_tensor * qk = cat->src[1]; // qkv_mixed transposed [T, C, S]
    if ((cat->type != GGML_TYPE_F32 && cat->type != GGML_TYPE_BF16) || st->type != cat->type || qk->type != cat->type ||
        !ggml_is_contiguous(st) || cat->ne[0] != st->ne[0] + qk->ne[0] ||
        st->ne[1] != cat->ne[1] || qk->ne[1] != cat->ne[1] || cat->ne[1] % 128 != 0 ||
        st->ne[2] != cat->ne[2] || qk->ne[2] != cat->ne[2] || cat->ne[2] > 65535) {
        return false;
    }

    // the CONCAT's consumers: the SSM_CONV that reads it as src[0], and up to SSM_CONV_WB_MAX VIEWs of it
    // (conv-state windows -- the decode state, or the rollback snapshots -- each read only by one of
    // build_conv_state's deferred CPYs into the conv cache). GGML_SSM_CONV_SNAP_ELIDE=0: one view at most.
    static const int max_views = [] {
        const char * e = getenv("GGML_SSM_CONV_SNAP_ELIDE");
        return (e != nullptr && atoi(e) == 0) ? 1 : SSM_CONV_WB_MAX;
    }();
    const ggml_tensor * user  = nullptr;
    std::vector<const ggml_tensor *> wviews;
    for (int j = i + 1; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n    = cgraph->nodes[j];
        bool                uses = n->view_src == cat;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            uses = uses || n->src[s] == cat;
        }
        if (!uses) {
            continue;
        }
        if (n->op == GGML_OP_SSM_CONV && n->src[0] == cat && user == nullptr) {
            user = n;
        } else if (n->op == GGML_OP_VIEW && n->view_src == cat && n->src[0] == cat && (int) wviews.size() < max_views) {
            wviews.push_back(n);
        } else {
            return false;
        }
    }
    if (user == nullptr) {
        return false;
    }

    std::vector<const ggml_tensor *> wcpys;
    for (const ggml_tensor * wview : wviews) {
    // each window VIEW must feed exactly one CPY into an f32 [(K-1)*C, S] conv-cache row block
    const ggml_tensor * wcpy = nullptr;
    {
        for (int j = i + 1; j < cgraph->n_nodes; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (n->src[s] == wview) {
                    if (wcpy != nullptr || n->op != GGML_OP_CPY || s != 0) {
                        return false;
                    }
                    wcpy = n;
                }
            }
        }
        const ggml_tensor * wdst = wcpy != nullptr ? wcpy->src[1] : nullptr;
        const size_t        es   = ggml_element_size(cat);
        if (wdst == nullptr || (wcpy->flags & GGML_TENSOR_FLAG_OUTPUT) || wdst->type != GGML_TYPE_F32 ||
            wdst->data == nullptr || wdst->nb[0] != sizeof(float) ||
            wview->ne[0] != st->ne[0] || wview->ne[1] != cat->ne[1] || wview->ne[2] != cat->ne[2] || wview->ne[3] != 1 ||
            wview->nb[1] != cat->nb[1] || wview->nb[2] != cat->nb[2] || wview->view_offs % es != 0 ||
            (int64_t) (wview->view_offs / es) + wview->ne[0] > cat->ne[0] ||
            wdst->ne[0] != st->ne[0] * cat->ne[1] || wdst->ne[1] != cat->ne[2] || ggml_nelements(wdst) != ggml_nelements(wview)) {
            return false;
        }
        // the state itself may be the written rows (read in place: each thread reads its channel's window
        // before writing that channel's new state); anything else overlapping is refused
        const bool in_place = st->data == wdst->data && st->type == GGML_TYPE_F32 &&
                              (int64_t) st->nb[2] == (int64_t) wdst->nb[1] && st->nb[1] == st->ne[0] * sizeof(float);
        for (const ggml_tensor * in : { st, qk, (const ggml_tensor *) user->src[1], (const ggml_tensor *) user }) {
            if (in == st && in_place) {
                continue;
            }
            if (ssm_conv_ranges_overlap(wdst, in)) {
                return false;
            }
        }
    }
    wcpys.push_back(wcpy);
    }
    // all windows share the per-seq stride the kernel uses
    for (const ggml_tensor * wcpy : wcpys) {
        if (wcpy->src[1]->nb[1] != wcpys[0]->src[1]->nb[1]) {
            return false;
        }
    }

    const ggml_tensor * w = user->src[1];
    const int64_t       nc = w->ne[0];
    if (w->type != GGML_TYPE_F32 || user->type != GGML_TYPE_F32 || st->ne[0] != nc - 1 ||
        (nc != 3 && nc != 4 && nc != 5 && nc != 9 && nc != 15) || user->ne[2] > 65535 ||
        (user->ne[1] + ssm_conv_state_tokens - 1) / ssm_conv_state_tokens > 65535 || user->ne[0] != cat->ne[1]) {
        return false;
    }

    // qkv is freed once the CONCAT has run: nothing but views may run before the SSM_CONV reads it, and
    // neither the conv dst nor a fused ADD/SiLU dst (the next two compute nodes) may overlap an input
    auto is_view = [](const ggml_tensor * n) {
        return n->op == GGML_OP_NONE || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_VIEW ||
               n->op == GGML_OP_PERMUTE || n->op == GGML_OP_TRANSPOSE;
    };
    int j = i + 1;
    for (; cgraph->nodes[j] != user; ++j) {
        if (!is_view(cgraph->nodes[j])) {
            return false;
        }
    }
    for (int n_checked = 0; j < cgraph->n_nodes && n_checked < 3; ++j) {
        if (!is_view(cgraph->nodes[j])) {
            if (ssm_conv_dst_overlaps_inputs(cat, w, cgraph->nodes[j], "elide")) {
                return false;
            }
            n_checked++;
        }
    }

    g_ssm_conv_elided_concat.insert(cat);
    if (!wcpys.empty()) {
        ssm_conv_wb wb;
        wb.nb2 = (int64_t) wcpys[0]->src[1]->nb[1];
        for (size_t k = 0; k < wcpys.size(); ++k) {
            float * data = (float *) wcpys[k]->src[1]->data;
            const int64_t col = (int64_t) (wcpys[k]->src[0]->view_offs / ggml_element_size(cat));
            if (k == 0) {
                wb.data = data;
                wb.col  = col;
            } else {
                wb.xdata[wb.n_x] = data;
                wb.xcol[wb.n_x]  = col;
                wb.n_x++;
            }
        }
        g_ssm_conv_wb[cat] = wb;
        g_ssm_conv_wb_cpy[cat] = wcpys;
    }
    return true;
}

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {
    // MAD-406: R4D conv-prep hook (mt_gdn_r4d.cu), gated by MAD_USE_R4D_GDN_CONV=1 -- mirrors the
    // mt_pagedattn.cu r4d gate pattern. Always declines today (op-boundary miss: a/b/A_log/dt_bias
    // are not reachable from this op's srcs; see mt_gdn_r4d.cu's header comment), so this falls
    // straight through to the existing body below unless something re-wires the gate inputs.
    if (r4d_gdn_conv_enabled() && ggml_cuda_op_ssm_conv_r4d(ctx, dst, bias_add_node, silu_dst)) {
        return;
    }
    const struct ggml_tensor * src0 = dst->src[0];  // conv_x
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const bool fuse_bias = bias_add_node != nullptr;
    const bool fuse_silu = silu_dst != nullptr;

    // bias always comes with silu.
    GGML_ASSERT(!fuse_bias || fuse_silu);

    // The bias (when fused) is the non-conv operand of the ADD node.
    const struct ggml_tensor * bias = fuse_bias ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;

    // When fusing, write to silu_dst (the node downstream references).
    const struct ggml_tensor * out = fuse_silu ? silu_dst : dst;

    const int64_t nc  = src1->ne[0];                // d_conv
    const int64_t nr  = src0->ne[1];                // d_inner
    const int64_t n_t = out->ne[1];                 // tokens per sequence
    const int64_t n_s = out->ne[2];                 // number of sequences in the batch

    // BF16 activation coverage (2026-09-18): src0 (conv_x), src1 (conv1d.weight) and
    // out are each independently f32 or bf16; bias stays f32. `out`'s type should
    // match src0's (bf16 in -> bf16 out) once ggml_ssm_conv() (ggml.c) is updated to
    // stop hard-coding a GGML_TYPE_F32 result; until then also accept out==F32 with a
    // bf16 src0 so the existing graph-builder can still exercise the bf16 input path.
    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(out->type == src0->type || (src0->type == GGML_TYPE_BF16 && out->type == GGML_TYPE_F32));

    const size_t ts0 = ggml_type_size(src0->type);
    const size_t ts1 = ggml_type_size(src1->type);
    GGML_ASSERT(out->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == ts0);
    GGML_ASSERT(src1->nb[0] == ts1);
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * ts0);

    const void  * src0_d = src0->data;
    const void  * src1_d = src1->data;
    const float * bias_d = fuse_bias ? (const float *) bias->data : nullptr;
    void        * dst_d  = out->data;
    cudaStream_t  stream = ctx.stream();

    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == nr);
    }

    if (g_ssm_conv_elided_concat.count(src0) != 0) {
        GGML_ASSERT(out->type == GGML_TYPE_F32);
        if (src0->type == GGML_TYPE_BF16) {
            if (fuse_silu) {
                ssm_conv_state_f32_cuda<true, nv_bfloat16>(src0->src[0], src0->src[1], src1, bias_d, out, ssm_conv_wb_for(src0), stream);
            } else {
                ssm_conv_state_f32_cuda<false, nv_bfloat16>(src0->src[0], src0->src[1], src1, bias_d, out, ssm_conv_wb_for(src0), stream);
            }
        } else if (fuse_silu) {
            ssm_conv_state_f32_cuda<true, float>(src0->src[0], src0->src[1], src1, bias_d, out, ssm_conv_wb_for(src0), stream);
        } else {
            ssm_conv_state_f32_cuda<false, float>(src0->src[0], src0->src[1], src1, bias_d, out, ssm_conv_wb_for(src0), stream);
        }
        return;
    }

#define SSM_CONV_DISPATCH(T_IN, T_W, T_OUT)                                                                          \
    do {                                                                                                             \
        if (fuse_silu) {                                                                                             \
            ssm_conv_f32_cuda<true, T_IN, T_OUT, T_W>((const T_IN *) src0_d, (const T_W *) src1_d, bias_d,           \
                src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], (T_OUT *) dst_d, out->nb[0], out->nb[1],         \
                out->nb[2], nc, nr, n_t, n_s, stream);                                                               \
        } else {                                                                                                     \
            ssm_conv_f32_cuda<false, T_IN, T_OUT, T_W>((const T_IN *) src0_d, (const T_W *) src1_d, bias_d,          \
                src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], (T_OUT *) dst_d, out->nb[0], out->nb[1],         \
                out->nb[2], nc, nr, n_t, n_s, stream);                                                               \
        }                                                                                                            \
        return;                                                                                                      \
    } while (0)

    if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_BF16 && out->type == GGML_TYPE_BF16) {
        SSM_CONV_DISPATCH(nv_bfloat16, nv_bfloat16, nv_bfloat16);
    }
    if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_BF16 && out->type == GGML_TYPE_F32) {
        SSM_CONV_DISPATCH(nv_bfloat16, nv_bfloat16, float);
    }
    if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32 && out->type == GGML_TYPE_BF16) {
        SSM_CONV_DISPATCH(nv_bfloat16, float, nv_bfloat16);
    }
    if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32 && out->type == GGML_TYPE_F32) {
        SSM_CONV_DISPATCH(nv_bfloat16, float, float);
    }
    GGML_ASSERT(src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && out->type == GGML_TYPE_F32);
    SSM_CONV_DISPATCH(float, float, float);
#undef SSM_CONV_DISPATCH
}
