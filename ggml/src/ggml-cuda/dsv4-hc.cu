#include "common.cuh"
#include "xgate.cuh"
#include "unary.cuh"
#include "dsv4-hc.cuh"


static constexpr int DSV4_HC = 4;



static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

template <bool gated>
static __global__ void dsv4_hc_pre_f32(
        const float * x,
        const float * weights,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale) { XGATE_SCOPE();  // GGML_HIP_XGATE
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = x[i0*sx0 + ih*sx1 + it*sx2];
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-weights[i0*sw0 + ih*sw1 + it*sw2]));
        } else {
            wv = weights[ih*sw0 + it*sw1];
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = scale * sum;
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated>
static __global__ void dsv4_hc_post_f32(
        const float * x,
        const float * residual,
        const float * post,
        const float * comb,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) { XGATE_SCOPE();  // GGML_HIP_XGATE
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = post[idst*sp0 + it*sp1];
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = x[i0*sx0 + it*sx1] * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += residual[i0*sr0 + isrc*sr1 + it*sr2] * comb[idst*sc0 + isrc*sc1 + it*sc2];
        }
    } else {
        sum += residual[i0*sr0 + idst*sr1 + it*sr2];
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = sum;
}

// same formula as op_sigmoid in unary.cu (not exported there, so mirrored here)
static __device__ __forceinline__ float dsv4_hc_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// SIGMOID -> SCALE -> hc_post weights (qwen4exp hc_combine, comb == nullptr):
// w[h,t] = scale * sigmoid(logits[h,t]), computed per thread so neither intermediate is materialized.
// logits is the SIGMOID input and may be a non-contiguous view (read with its own strides).
static __global__ void dsv4_hc_post_sigmoid_f32(
        const float * x,
        const float * residual,
        const float * logits,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sl0,
        int64_t sl1,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float scale) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    const float w = scale * dsv4_hc_sigmoid(logits[idst*sl0 + it*sl1]);

    float sum = x[i0*sx0 + it*sx1] * w;
    sum += residual[i0*sr0 + idst*sr1 + it*sr2];

    dst[i0*sd0 + idst*sd1 + it*sd2] = sum;
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = gated ? dsv4_hc_pre_f32<true> : dsv4_hc_pre_f32<false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) weights->data, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float), nbx2 / sizeof(float),
            nbw0 / sizeof(float), nbw1 / sizeof(float), nbw2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float),
            scale);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the SCALE -> SIGMOID -> SCALE chain
    const bool          gated = gate_scale_in != nullptr;
    const ggml_tensor * post  = gated ? gate_scale_in->src[0] : dst->src[2];

    const float gate_in  = gated ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(post->type == GGML_TYPE_F32);
    GGML_ASSERT(comb == nullptr || comb->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = comb ? (gated ? dsv4_hc_post_f32<true,  true> : dsv4_hc_post_f32<true,  false>)
                       : (gated ? dsv4_hc_post_f32<false, true> : dsv4_hc_post_f32<false, false>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) residual->data,
            (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float),
            nbr0 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
            nbp0 / sizeof(float), nbp1 / sizeof(float),
            nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            gate_in, gate_out);
}

// fused SIGMOID(logits) -> SCALE(scale_op) -> DSV4_HC_POST(dst) with comb == nullptr; the matcher in ggml-cuda.cu
// checks the chain, bias == 0, F32 types and that the intermediates have no other consumers
void ggml_cuda_op_dsv4_hc_post_sigmoid(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * sigmoid, const ggml_tensor * scale_op) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * logits   = sigmoid->src[0];

    GGML_ASSERT(dst->src[3] == nullptr);
    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(logits->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbl, logits,   nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const float scale = ggml_get_op_params_f32(scale_op, 0);

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_post_sigmoid_f32, launch_params,
            (const float *) x->data, (const float *) residual->data, (const float *) logits->data, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float),
            nbr0 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
            nbl0 / sizeof(float), nbl1 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            scale);
}

// GGML_CUDA_HC_DECODE_FUSE: SIGMOID -> SCALE -> DSV4_HC_POST -> RMS_NORM -> MUL(norm_w) in one launch.
// This is the hc_combine that closes a sublayer followed by the rms_norm + mul that opens the next
// build_hc_mix. Block (idst, it) owns one n_embd row:
//   res[:,idst,it] = x[:,it]*w + residual[:,idst,it], w = scale*sigmoid(logits[idst,it])
//   xn[:,idst,it]  = res * rsqrt(mean(res^2) + eps) * norm_w[:,idst]
// The sum of squares uses rms_norm_f32's vector-path thread layout (norm.cu): with n4 = n_embd/4 float4 slots,
// thread t owns slot t + k*BS for k < VPT, accumulates the same expression in the same order, then
// block_reduce<SUM, BS>. BS/VPT come from the same table as rms_norm_f32_dispatch's vec branch, so xn and res match
// the unfused hc_post + RMS_NORM + MUL chain bit for bit. Element loads stay scalar (no alignment requirement).
template <int BS, int VPT>
static __global__ void __launch_bounds__(BS)
dsv4_hc_post_sigmoid_rms_f32(
        const float * x,
        const float * residual,
        const float * logits,
        const float * norm_w,
        float * res_dst,
        float * xn_dst,
        int64_t n_embd,
        int64_t hc,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sl0,
        int64_t sl1,
        int64_t sw0,
        int64_t sw1,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        int64_t sn0,
        int64_t sn1,
        int64_t sn2,
        float scale,
        float eps) {
    __shared__ float s_red[32];

    ggml_cuda_pdl_lc();
    const int64_t idst = (int64_t) blockIdx.x % hc;
    const int64_t it   = (int64_t) blockIdx.x / hc;
    const int64_t n4   = n_embd / 4;

    ggml_cuda_pdl_sync();

    const float w = scale * dsv4_hc_sigmoid(logits[idst*sl0 + it*sl1]);

    // this thread's float4 slots (k < VPT): element 4*slot + j, res kept in registers for the xn pass
    float4 vs[VPT];
    float  tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < VPT; ++k) {
        const int64_t slot = (int64_t) threadIdx.x + (int64_t) k * BS;
        if (slot < n4) {
            float r[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int64_t i0 = 4*slot + j;
                float v = x[i0*sx0 + it*sx1] * w;
                v += residual[i0*sr0 + idst*sr1 + it*sr2];
                res_dst[i0*sd0 + idst*sd1 + it*sd2] = v;
                r[j] = v;
            }
            vs[k] = make_float4(r[0], r[1], r[2], r[3]);
            tmp += vs[k].x*vs[k].x + vs[k].y*vs[k].y + vs[k].z*vs[k].z + vs[k].w*vs[k].w;
        }
    }

    tmp = block_reduce<block_reduce_method::SUM, BS>(tmp, s_red);
    const float scale_rms = rsqrtf(tmp / (float) n_embd + eps);

#pragma unroll
    for (int k = 0; k < VPT; ++k) {
        const int64_t slot = (int64_t) threadIdx.x + (int64_t) k * BS;
        if (slot < n4) {
            const float r[4] = { scale_rms*vs[k].x, scale_rms*vs[k].y, scale_rms*vs[k].z, scale_rms*vs[k].w };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int64_t i0 = 4*slot + j;
                xn_dst[i0*sn0 + idst*sn1 + it*sn2] = r[j] * norm_w[i0*sw0 + idst*sw1];
            }
        }
    }
}

// ═════════════════════════════════════════════════════════════════════════
// WP_HC_GLUE_FUSE (default off; matchers in the HC-GLUE-FUSE block of ggml-cuda.cu)
// ═════════════════════════════════════════════════════════════════════════

// Verbatim copy of ml8.cu's fp8_quant_rot_f32_to_e4m3 (static there). Keep in sync: the fused quant must produce the
// same bytes as the fp8_quant_pack32_kernel chain it replaces.
static __device__ __forceinline__ uint8_t hcg_fp8_quant_rot_f32_to_e4m3(float xv) {
    uint32_t bits;
    memcpy(&bits, &xv, 4);
    const uint32_t sign  = (bits >> 31) & 1u;
    const uint32_t exp_b = (bits >> 23) & 0xFFu;
    const uint32_t mant  = bits & 0x7FFFFFu;

    // NaN or Inf input -> e4m3 NaN (S.1111.111).
    if (exp_b == 0xFFu) {
        return (uint8_t)((sign << 7) | 0x7Fu);
    }
    // Zero (and fp32 subnormals, which underflow to e4m3 zero).
    if (exp_b == 0) {
        return (uint8_t)(sign << 7);
    }

    const int32_t e_un = (int32_t) exp_b - 127;

    // Saturate to +-448 = e=15, m=6.
    if (e_un >= 9 || (e_un == 8 && mant >= 0x600000u)) {
        return (uint8_t)((sign << 7) | (0xFu << 3) | 0x6u);
    }

    if (e_un >= -6) {
        const uint32_t e_e4m3 = (uint32_t)(e_un + 7);
        const uint32_t guard  = (mant >> 19) & 1u;
        const uint32_t sticky = (mant & ((1u << 19) - 1)) != 0 ? 1u : 0u;
        const uint32_t lsb    = (mant >> 20) & 1u;
        uint32_t       m_e4m3 = (mant >> 20) & 0x7u;
        if (guard && (sticky || lsb)) m_e4m3 += 1;
        uint32_t e_out = e_e4m3;
        if (m_e4m3 == 8) {
            m_e4m3 = 0;
            e_out += 1;
            // Same rollover rule as the CPU reference (see comment above) -- deliberately NOT the `> 15` fix.
            if (e_out > 15) {
                return (uint8_t)((sign << 7) | (0xFu << 3) | 0x6u);
            }
        }
        if (e_out == 15 && m_e4m3 == 7) m_e4m3 = 6;
        return (uint8_t)((sign << 7) | (e_out << 3) | m_e4m3);
    }

    // Subnormal e4m3: |x| < 2^-6. m = round(|x| * 2^9) in {0..7}.
    const int32_t shift = 23 - (e_un + 9);
    if (shift > 31) {
        return (uint8_t)(sign << 7);
    }
    const uint32_t implicit = (1u << 23) | mant;
    const uint32_t guard    = (implicit >> (shift - 1)) & 1u;
    const uint32_t sticky   = (implicit & ((1u << (shift - 1)) - 1)) != 0 ? 1u : 0u;
    uint32_t       m_e4m3   = implicit >> shift;
    const uint32_t lsb      = m_e4m3 & 1u;
    if (guard && (sticky || lsb)) m_e4m3 += 1;
    if (m_e4m3 >= 8) {
        return (uint8_t)((sign << 7) | (1u << 3));
    }
    return (uint8_t)((sign << 7) | m_e4m3);
}

// G=32 quantize of the 4 floats each lane holds: lanes 8g..8g+7 of a warp form group g. Same expressions as
// fp8_quant_pack32_kernel (amax via xor 4/2/1 shuffles, real division by 448, eps clamp, reciprocal multiply).
// Every lane of the warp must call it.
static __device__ __forceinline__ uint32_t hcg_g32_quant4(const float r0, const float r1, const float r2, const float r3,
        float * scale_out) {
    float a = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
    a = fmaxf(a, __shfl_xor(a, 4));
    a = fmaxf(a, __shfl_xor(a, 2));
    a = fmaxf(a, __shfl_xor(a, 1));
    const float scale     = fmaxf(a / 448.0f, 1e-12f);
    const float inv_scale = 1.0f / scale;
    *scale_out = scale;
    return  (uint32_t) hcg_fp8_quant_rot_f32_to_e4m3(r0 * inv_scale)
         | ((uint32_t) hcg_fp8_quant_rot_f32_to_e4m3(r1 * inv_scale) << 8)
         | ((uint32_t) hcg_fp8_quant_rot_f32_to_e4m3(r2 * inv_scale) << 16)
         | ((uint32_t) hcg_fp8_quant_rot_f32_to_e4m3(r3 * inv_scale) << 24);
}

// residual-alias flags of dsv4_hc_glue_f32 (single-use per launch: a consumer resets its producer's flag); <= 4096 blocks
static __device__ unsigned int hcg_done[4096];

// [SCALE(gate_in) ->] SIGMOID -> SCALE(gate_out) -> DSV4_HC_POST(comb = null) -> RMS_NORM -> MUL(norm_w) [-> FP8_QUANT_ROT G=32]
// One block of BS threads per (stream idst, token it). BS / thread layout = rms_norm_f32's vector path with VPT = 1
// (n4 = n_embd/4 <= BS, and n4 % 8 == 0 so every quant group sits inside one warp-aligned set of 8 lanes).
//   res = x[:,it] * w + residual[:,idst,it]          (dsv4_hc_post_f32's expression, w = gate_out * sigmoid(gate_in*logit))
//   xn  = (scale * res) * norm_w[:,idst]              scale = rsqrtf(sum(res^2)/n_embd + eps), rms_norm's sum order
//   q   = e4m3 G=32 quant of xn, row it, K offset idst*n_embd (only when HAS_Q)
template <int BS, bool HAS_PRE, bool HAS_Q>
static __global__ void __launch_bounds__(BS)
dsv4_hc_glue_f32(
        const float * x, const float * residual, const float * logits, const float * __restrict__ norm_w,
        float * res_dst, float * xn_dst, int8_t * q_dst,
        const int64_t n_embd, const int64_t hc, const int64_t K, const int64_t q_row_bytes,
        const int64_t sx0, const int64_t sx1, const int64_t sr0, const int64_t sr1, const int64_t sr2,
        const int64_t sl0, const int64_t sl1, const int64_t sw0, const int64_t sw1,
        const int64_t sd0, const int64_t sd1, const int64_t sd2, const int64_t sn0, const int64_t sn1, const int64_t sn2,
        const float gate_in, const float gate_in_b, const float gate_out, const float gate_out_b, const float eps,
        const int dep_shift) { XGATE_SCOPE();  // GGML_HIP_XGATE
    __shared__ float s_red[32];

    ggml_cuda_pdl_lc();
    const int64_t idst  = (int64_t) blockIdx.x % hc;
    const int64_t it    = (int64_t) blockIdx.x / hc;
    const int64_t slot  = (int64_t) threadIdx.x;
    const int64_t n4    = n_embd / 4;
    const bool    valid = slot < n4;

    ggml_cuda_pdl_sync();

    float p = logits[idst*sl0 + it*sl1];
    // the SCALE nodes' own expression, scale_f32's `scale * x + bias` (bias 0 gives the same bits as before)
    if constexpr (HAS_PRE) {
        p = gate_in * p + gate_in_b;
    }
    const float w = gate_out * dsv4_hc_sigmoid(p) + gate_out_b;

    float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float tmp  = 0.0f;
    if (valid) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t i0 = 4*slot + j;
            float s = x[i0*sx0 + it*sx1] * w;
            s += residual[i0*sr0 + idst*sr1 + it*sr2];
            res_dst[i0*sd0 + idst*sd1 + it*sd2] = s;
            v[j] = s;
        }
        tmp += v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
    }
    tmp = block_reduce<block_reduce_method::SUM, BS>(tmp, s_red);
    // Residual-alias ordering. The MUL output of block b can share bytes with the residual row of block b - dep_shift
    // (real layout: mul(it) == residual(it - k), dep_shift = k*hc), and that row must be fully read before we write it.
    // done[] is single-use per launch: the producer sets its flag when a consumer exists, the consumer waits and resets it.
    if (dep_shift > 0) {
        __syncthreads();   // every thread of this block has finished reading the residual
        if (threadIdx.x == 0) {
            __threadfence();
            if (blockIdx.x + dep_shift < gridDim.x) {
                hcg_done[blockIdx.x] = 1u;
            }
            if (blockIdx.x >= dep_shift) {
                while (atomicAdd(&hcg_done[blockIdx.x - dep_shift], 0u) != 1u) {
                }
                hcg_done[blockIdx.x - dep_shift] = 0u;
            }
            __threadfence();
        }
        __syncthreads();
    }
    const float scale = rsqrtf(tmp / (float) n_embd + eps);

    float r[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (valid) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t i0 = 4*slot + j;
            r[j] = scale * v[j];
            r[j] *= norm_w[i0*sw0 + idst*sw1];
            xn_dst[i0*sn0 + idst*sn1 + it*sn2] = r[j];
        }
    }

    if constexpr (HAS_Q) {
        float qscale;
        const uint32_t packed = hcg_g32_quant4(r[0], r[1], r[2], r[3], &qscale);
        if (valid) {
            int8_t *      row = q_dst + it * q_row_bytes;
            const int64_t e0  = idst * n_embd + 4 * slot;   // element index within the K-wide quant row
            *reinterpret_cast<uint32_t *>(row + e0) = packed;
            if ((slot & 7) == 0) {
                *reinterpret_cast<float *>(row + K + (e0 / 32) * (int64_t) sizeof(float)) = qscale;
            }
        }
    }
}

template <bool HAS_PRE, bool HAS_Q>
static void hcg_launch_glue(ggml_backend_cuda_context & ctx, int64_t n4, int64_t n_blocks, const float * x,
        const float * residual, const float * logits, const float * norm_w, float * res_dst, float * xn_dst,
        int8_t * q_dst, int64_t n_embd, int64_t hc, int64_t K, int64_t q_row_bytes,
        int64_t sx0, int64_t sx1, int64_t sr0, int64_t sr1, int64_t sr2, int64_t sl0, int64_t sl1,
        int64_t sw0, int64_t sw1, int64_t sd0, int64_t sd1, int64_t sd2, int64_t sn0, int64_t sn1, int64_t sn2,
        float gate_in, float gate_in_b, float gate_out, float gate_out_b, float eps, int dep_shift) {
    const dim3 grid((unsigned int) n_blocks, 1, 1);
    auto go = [&](auto kernel, int bs) {
        const ggml_cuda_kernel_launch_params lp =
                ggml_cuda_kernel_launch_params(grid, dim3(bs, 1, 1), 0, ctx.stream());
        ggml_cuda_kernel_launch(kernel, lp, x, residual, logits, norm_w, res_dst, xn_dst, q_dst,
                n_embd, hc, K, q_row_bytes, sx0, sx1, sr0, sr1, sr2, sl0, sl1, sw0, sw1,
                sd0, sd1, sd2, sn0, sn1, sn2, gate_in, gate_in_b, gate_out, gate_out_b, eps, dep_shift);
    };
    // same block-size table as rms_norm_f32_dispatch's vector branch (VPT = 1; n4 <= 1024 enforced by the caller)
    if (n4 <= 32) {
        go(dsv4_hc_glue_f32<32, HAS_PRE, HAS_Q>, 32);
    } else if (n4 <= 128) {
        go(dsv4_hc_glue_f32<128, HAS_PRE, HAS_Q>, 128);
    } else if (n4 <= 256) {
        go(dsv4_hc_glue_f32<256, HAS_PRE, HAS_Q>, 256);
    } else if (n4 <= 512) {
        go(dsv4_hc_glue_f32<512, HAS_PRE, HAS_Q>, 512);
    } else {
        go(dsv4_hc_glue_f32<1024, HAS_PRE, HAS_Q>, 1024);
    }
}

// Host entry for the glue fusion. scale_in may be null (chain starts at SIGMOID). q_out may be null (no quant).
// The caller (ggml-cuda.cu HC-GLUE-FUSE block) has validated shapes, types, edges and memory ranges.
void ggml_cuda_op_hc_glue_post_rms(ggml_backend_cuda_context & ctx, const ggml_tensor * scale_in,
        const ggml_tensor * sigmoid, const ggml_tensor * scale_out, ggml_tensor * hc_post,
        const ggml_tensor * rms, ggml_tensor * mul, ggml_tensor * q_out, int dep_shift) {
    // dep_shift (residual-alias ordering, see the kernel) and every shape/type/range condition are decided by the matcher
    const ggml_tensor * x        = hc_post->src[0];
    const ggml_tensor * residual = hc_post->src[1];
    const ggml_tensor * logits   = scale_in ? scale_in->src[0] : sigmoid->src[0];
    const ggml_tensor * norm_w   = mul->src[0] == rms ? mul->src[1] : mul->src[0];

    const int64_t n_embd = x->ne[0];
    const int64_t nt     = x->ne[1];
    const int64_t hc     = residual->ne[1];
    const int64_t K      = n_embd * hc;
    const int64_t n4     = n_embd / 4;
    const float eps        = ggml_get_op_params_f32(rms, 0);
    const float gate_in    = scale_in ? ggml_get_op_params_f32(scale_in, 0) : 1.0f;
    const float gate_in_b  = scale_in ? ggml_get_op_params_f32(scale_in, 1) : 0.0f;
    const float gate_out   = ggml_get_op_params_f32(scale_out, 0);
    const float gate_out_b = ggml_get_op_params_f32(scale_out, 1);

    int8_t * q_dst      = q_out ? (int8_t *) q_out->data : nullptr;
    const int64_t q_row = q_out ? (int64_t) q_out->nb[1] : 0;   // flags are read-only here (matcher requires 0)

    const int64_t n_blocks = hc * nt;
    // hcg_launch_glue's argument list is: x, residual, logits, norm_w, res, xn, q, n_embd, hc, K, q_row_bytes,
    // sx0, sx1, sr0, sr1, sr2, sl0, sl1, sw0, sw1, sd0, sd1, sd2, sn0, sn1, sn2, gate_in, gate_out, eps
    if (scale_in) {
        if (q_out) {
            hcg_launch_glue<true, true>(ctx, n4, n_blocks, (const float *) x->data, (const float *) residual->data,
                (const float *) logits->data, (const float *) norm_w->data, (float *) hc_post->data,
                (float *) mul->data, q_dst, n_embd, hc, K, q_row,
                x->nb[0] / (int64_t) sizeof(float), x->nb[1] / (int64_t) sizeof(float),
                residual->nb[0] / (int64_t) sizeof(float), residual->nb[1] / (int64_t) sizeof(float),
                residual->nb[2] / (int64_t) sizeof(float),
                logits->nb[0] / (int64_t) sizeof(float), logits->nb[1] / (int64_t) sizeof(float),
                norm_w->nb[0] / (int64_t) sizeof(float), norm_w->nb[1] / (int64_t) sizeof(float),
                hc_post->nb[0] / (int64_t) sizeof(float), hc_post->nb[1] / (int64_t) sizeof(float),
                hc_post->nb[2] / (int64_t) sizeof(float),
                mul->nb[0] / (int64_t) sizeof(float), mul->nb[1] / (int64_t) sizeof(float),
                mul->nb[2] / (int64_t) sizeof(float), gate_in, gate_in_b, gate_out, gate_out_b, eps, dep_shift);
        } else {
            hcg_launch_glue<true, false>(ctx, n4, n_blocks, (const float *) x->data, (const float *) residual->data,
                (const float *) logits->data, (const float *) norm_w->data, (float *) hc_post->data,
                (float *) mul->data, nullptr, n_embd, hc, K, q_row,
                x->nb[0] / (int64_t) sizeof(float), x->nb[1] / (int64_t) sizeof(float),
                residual->nb[0] / (int64_t) sizeof(float), residual->nb[1] / (int64_t) sizeof(float),
                residual->nb[2] / (int64_t) sizeof(float),
                logits->nb[0] / (int64_t) sizeof(float), logits->nb[1] / (int64_t) sizeof(float),
                norm_w->nb[0] / (int64_t) sizeof(float), norm_w->nb[1] / (int64_t) sizeof(float),
                hc_post->nb[0] / (int64_t) sizeof(float), hc_post->nb[1] / (int64_t) sizeof(float),
                hc_post->nb[2] / (int64_t) sizeof(float),
                mul->nb[0] / (int64_t) sizeof(float), mul->nb[1] / (int64_t) sizeof(float),
                mul->nb[2] / (int64_t) sizeof(float), gate_in, gate_in_b, gate_out, gate_out_b, eps, dep_shift);
        }
    } else {
        if (q_out) {
            hcg_launch_glue<false, true>(ctx, n4, n_blocks, (const float *) x->data, (const float *) residual->data,
                (const float *) logits->data, (const float *) norm_w->data, (float *) hc_post->data,
                (float *) mul->data, q_dst, n_embd, hc, K, q_row,
                x->nb[0] / (int64_t) sizeof(float), x->nb[1] / (int64_t) sizeof(float),
                residual->nb[0] / (int64_t) sizeof(float), residual->nb[1] / (int64_t) sizeof(float),
                residual->nb[2] / (int64_t) sizeof(float),
                logits->nb[0] / (int64_t) sizeof(float), logits->nb[1] / (int64_t) sizeof(float),
                norm_w->nb[0] / (int64_t) sizeof(float), norm_w->nb[1] / (int64_t) sizeof(float),
                hc_post->nb[0] / (int64_t) sizeof(float), hc_post->nb[1] / (int64_t) sizeof(float),
                hc_post->nb[2] / (int64_t) sizeof(float),
                mul->nb[0] / (int64_t) sizeof(float), mul->nb[1] / (int64_t) sizeof(float),
                mul->nb[2] / (int64_t) sizeof(float), gate_in, gate_in_b, gate_out, gate_out_b, eps, dep_shift);
        } else {
            hcg_launch_glue<false, false>(ctx, n4, n_blocks, (const float *) x->data, (const float *) residual->data,
                (const float *) logits->data, (const float *) norm_w->data, (float *) hc_post->data,
                (float *) mul->data, nullptr, n_embd, hc, K, q_row,
                x->nb[0] / (int64_t) sizeof(float), x->nb[1] / (int64_t) sizeof(float),
                residual->nb[0] / (int64_t) sizeof(float), residual->nb[1] / (int64_t) sizeof(float),
                residual->nb[2] / (int64_t) sizeof(float),
                logits->nb[0] / (int64_t) sizeof(float), logits->nb[1] / (int64_t) sizeof(float),
                norm_w->nb[0] / (int64_t) sizeof(float), norm_w->nb[1] / (int64_t) sizeof(float),
                hc_post->nb[0] / (int64_t) sizeof(float), hc_post->nb[1] / (int64_t) sizeof(float),
                hc_post->nb[2] / (int64_t) sizeof(float),
                mul->nb[0] / (int64_t) sizeof(float), mul->nb[1] / (int64_t) sizeof(float),
                mul->nb[2] / (int64_t) sizeof(float), gate_in, gate_in_b, gate_out, gate_out_b, eps, dep_shift);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

// [SCALE(s0,b0)] -> UNARY(OP) -> SCALE(s1,b1) -> FP8_QUANT_ROT G=32 kind NONE, one launch. OP: 0 silu, 1 sigmoid, 2 tanh.
// The producer is evaluated per element with scale_f32's / unary's / scale_f32's expressions (same as the separate
// kernels), so the quant input bytes equal the chain's. Grid (rows, ceil(n_groups/32)), 8 warps x 4 groups per block.
template <int OP>
static __device__ __forceinline__ float hcg_unary(float t) {
    if constexpr (OP == 0) {
        return ggml_cuda_op_silu_single(t);
    } else if constexpr (OP == 1) {
        return 1.0f / (1.0f + expf(-t));
    } else {
        return tanhf(t);
    }
}

template <int OP, bool HAS_S1>
static __global__ void __launch_bounds__(256)
dsv4_hcg_scale_unary_scale_qrot_f32(
        const float * __restrict__ x, const int64_t x_rs, int8_t * __restrict__ y, const int64_t q_row_bytes,
        const int K, const int n_groups, const float s0, const float b0, const float s1, const float b1) {
    ggml_cuda_pdl_lc();
    const int     row   = blockIdx.x;
    const int     warp  = threadIdx.x >> 5;
    const int     lane  = threadIdx.x & 31;
    const int     sub   = lane >> 3;
    const int     q     = lane & 7;
    const int     g     = blockIdx.y * 32 + warp * 4 + sub;
    const bool    valid = g < n_groups;

    ggml_cuda_pdl_sync();

    float r[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (valid) {
        const float * src = x + (int64_t) row * x_rs + (int64_t) g * 32 + 4 * q;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float t = s0 * src[k] + b0;
            const float u = hcg_unary<OP>(t);
            if constexpr (HAS_S1) {
                r[k] = s1 * u + b1;
            } else {
                r[k] = u;
            }
        }
    }
    float qscale;
    const uint32_t packed = hcg_g32_quant4(r[0], r[1], r[2], r[3], &qscale);
    if (valid) {
        int8_t * row_base = y + (int64_t) row * q_row_bytes;
        reinterpret_cast<uint32_t *>(row_base)[g * 8 + q] = packed;
        if (q == 0) {
            reinterpret_cast<float *>(row_base + K)[g] = qscale;
        }
    }
}

template <int OP, bool HAS_S1>
static void hcg_launch_su_qrot(ggml_backend_cuda_context & ctx, const float * x, int64_t x_rs, int8_t * y,
        int64_t q_row_bytes, int K, int n_groups, int64_t nrows, float s0, float b0, float s1, float b1) {
    const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(
            dim3((unsigned int) nrows, (unsigned int) ((n_groups + 31) / 32), 1), dim3(256, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(dsv4_hcg_scale_unary_scale_qrot_f32<OP, HAS_S1>, lp, x, x_rs, y, q_row_bytes, K, n_groups,
            s0, b0, s1, b1);
}

// src is the scale1 (or unary, if no scale1) producer's input; scale_pre / scale_post may be null for the
// reduced chains. Output goes to qrot (I8, kind NONE G=32). Validated by the caller.
void ggml_cuda_op_hcg_scale_unary_qrot(ggml_backend_cuda_context & ctx, const ggml_tensor * scale_pre,
        const ggml_tensor * unary, const ggml_tensor * scale_post, ggml_tensor * qrot) {
    const ggml_tensor * x = scale_pre ? scale_pre->src[0] : unary->src[0];
    const int64_t K       = qrot->src[0]->ne[0];
    const int64_t nrows   = ggml_nrows(qrot->src[0]);
    const int     n_groups = (int) (K / 32);
    GGML_ASSERT(K % 32 == 0 && x->nb[0] == sizeof(float));

    const float s0 = scale_pre ? ggml_get_op_params_f32(scale_pre, 0) : 1.0f;
    const float b0 = scale_pre ? ggml_get_op_params_f32(scale_pre, 1) : 0.0f;
    const float s1 = scale_post ? ggml_get_op_params_f32(scale_post, 0) : 1.0f;
    const float b1 = scale_post ? ggml_get_op_params_f32(scale_post, 1) : 0.0f;
    const bool  has_s1 = scale_post != nullptr;

    const ggml_unary_op uop = ggml_get_unary_op(unary);
    int op = uop == GGML_UNARY_OP_SILU ? 0 : uop == GGML_UNARY_OP_SIGMOID ? 1 : 2;

    const int64_t x_rs = x->nb[1] / (int64_t) sizeof(float);
    int8_t * y = (int8_t *) qrot->data;
    const int64_t q_row = qrot->nb[1];

#define HCG_SU(OP_, S1_) \
    hcg_launch_su_qrot<OP_, S1_>(ctx, (const float *) x->data, x_rs, y, q_row, (int) K, n_groups, nrows, s0, b0, s1, b1)
    if (has_s1) {
        if (op == 0) HCG_SU(0, true); else if (op == 1) HCG_SU(1, true); else HCG_SU(2, true);
    } else {
        if (op == 0) HCG_SU(0, false); else if (op == 1) HCG_SU(1, false); else HCG_SU(2, false);
    }
#undef HCG_SU
    CUDA_CHECK(cudaGetLastError());
}

// ═════════════════════════════════════════════════════════════════════════
// WP_HC_GLUE_FUSE MoE shared-expert issue gate (matcher in the MOE-GLUE-FUSE block of ggml-cuda.cu):
//   gated = SCALE(cur, s1, b1); zero = SCALE(VIEW_1d(issued), s0, b0); acc = ACC_inplace(gated, zero, offset 0)
// is three launches (scale_f32_vec16 / scale_f32 / acc_f32_inplace_one). One launch here:
//   out[i] = s1 * x[i] + b1                     (scale_f32's expression, for every element)
//   out[0] = out[0] + (s0 * gate[0] + b0)       (scale_f32 on the 1-element view, then acc_f32_inplace_one)
// Thread 0 of block 0 writes out[0] in the first loop iteration and adds the gate term right after, so there is no
// race and the result bits equal the three-kernel chain (same expressions, same operand order).
static __global__ void moe_shexp_scale_acc_f32(
        const float * __restrict__ x, float * __restrict__ dst, const float * __restrict__ gate,
        const int64_t n, const float s1, const float b1, const float s0, const float b0) {
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        dst[i] = s1 * x[i] + b1;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const float zero = s0 * gate[0] + b0;
        dst[0] = dst[0] + zero;
    }
}

void ggml_cuda_op_moe_shexp_scale_acc(ggml_backend_cuda_context & ctx, const ggml_tensor * gated,
        const ggml_tensor * gate_scale, ggml_tensor * acc) {
    const int64_t n  = ggml_nelements(gated);
    const float   s1 = ggml_get_op_params_f32(gated, 0);
    const float   b1 = ggml_get_op_params_f32(gated, 1);
    const float   s0 = ggml_get_op_params_f32(gate_scale, 0);
    const float   b0 = ggml_get_op_params_f32(gate_scale, 1);
    const int64_t nb = (n + 255) / 256;
    const unsigned int grid = (unsigned int) (nb > 4096 ? 4096 : nb);
    moe_shexp_scale_acc_f32<<<grid, 256, 0, ctx.stream()>>>(
            (const float *) gated->src[0]->data, (float *) acc->data, (const float *) gate_scale->src[0]->data,
            n, s1, b1, s0, b0);
    CUDA_CHECK(cudaGetLastError());
}

// fused SIGMOID -> SCALE -> DSV4_HC_POST -> RMS_NORM -> MUL; hc_post receives the residual stream (kept,
// it is the next combine's residual) and mul receives the normalized, weighted stream (the next HC pre input).
// The matcher in ggml-cuda.cu checks shapes, F32 types, edges and that the rms output has no other consumer.
void ggml_cuda_op_dsv4_hc_post_sigmoid_rms(ggml_backend_cuda_context & ctx, ggml_tensor * hc_post,
        const ggml_tensor * sigmoid, const ggml_tensor * scale_op, const ggml_tensor * rms, ggml_tensor * mul) {
    const ggml_tensor * x        = hc_post->src[0];
    const ggml_tensor * residual = hc_post->src[1];
    const ggml_tensor * logits   = sigmoid->src[0];
    const ggml_tensor * norm_w   = mul->src[0] == rms ? mul->src[1] : mul->src[0];

    GGML_ASSERT(hc_post->src[3] == nullptr);
    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(logits->type == GGML_TYPE_F32);
    GGML_ASSERT(norm_w->type == GGML_TYPE_F32);
    GGML_ASSERT(hc_post->type == GGML_TYPE_F32);
    GGML_ASSERT(mul->type == GGML_TYPE_F32);
    GGML_ASSERT(x->nb[0] == sizeof(float) && residual->nb[0] == sizeof(float));
    GGML_ASSERT(norm_w->nb[0] == sizeof(float) && mul->nb[0] == sizeof(float));

    const float eps   = ggml_get_op_params_f32(rms, 0);
    const float scale = ggml_get_op_params_f32(scale_op, 0);

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    // n_embd % 4 == 0 and n4 <= 4096: the rms_norm_f32 vector-path band (wider rows take its scalar path, not mirrored)
    GGML_ASSERT(n_embd % 4 == 0 && n_embd / 4 <= 4096);
    const int64_t n4 = n_embd / 4;

    const dim3 grid_dims((unsigned int) (hc * n_tokens), 1, 1);
    auto launch = [&](auto kernel, int block) {
        const dim3 block_dims(block, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());
        ggml_cuda_kernel_launch(kernel, launch_params,
                (const float *) x->data, (const float *) residual->data, (const float *) logits->data,
                (const float *) norm_w->data, (float *) hc_post->data, (float *) mul->data,
                n_embd, hc,
                x->nb[0] / sizeof(float), x->nb[1] / sizeof(float),
                residual->nb[0] / sizeof(float), residual->nb[1] / sizeof(float), residual->nb[2] / sizeof(float),
                logits->nb[0] / sizeof(float), logits->nb[1] / sizeof(float),
                norm_w->nb[0] / sizeof(float), norm_w->nb[1] / sizeof(float),
                hc_post->nb[0] / sizeof(float), hc_post->nb[1] / sizeof(float), hc_post->nb[2] / sizeof(float),
                mul->nb[0] / sizeof(float), mul->nb[1] / sizeof(float), mul->nb[2] / sizeof(float),
                scale, eps);
    };
    // same block-size / VPT table as rms_norm_f32_dispatch's vector branch (n4 = ncols/4)
    if (n4 <= 32) {
        launch(dsv4_hc_post_sigmoid_rms_f32<32, 1>, 32);
    } else if (n4 <= 128) {
        launch(dsv4_hc_post_sigmoid_rms_f32<128, 1>, 128);
    } else if (n4 <= 256) {
        launch(dsv4_hc_post_sigmoid_rms_f32<256, 1>, 256);
    } else if (n4 <= 512) {
        launch(dsv4_hc_post_sigmoid_rms_f32<512, 1>, 512);
    } else if (n4 <= 1024) {
        launch(dsv4_hc_post_sigmoid_rms_f32<1024, 1>, 1024);
    } else {
        launch(dsv4_hc_post_sigmoid_rms_f32<1024, 4>, 1024);
    }
}
