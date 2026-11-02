// ml8_3_generic.cu — ML8_3 generic (non-gfx1201) route and GET_ROWS.
//
// Generic route (mirrors the ML8_4 generic path in ml8.cu, ggml_cuda_ml8_mul_mat_generic):
//   * M <= ML83_GEN_MAX_M : fused fp32 GEMV straight from the in-place packed layout
//                           (ML8_4 uses MXFP4's int8 mmvq here; this is a plain fp32 dot).
//   * M  > ML83_GEN_MAX_M : dequantize the packed weight to f16 [N][K] in pool scratch, convert
//                           the activations to f16, cuBLAS GEMM with f32 output.
// Activations: F32 [K, M] used as-is (no fp8 round trip); I8 ggml_fp8_quant_rot(G=0) output is
// dequantized (e4m3 * row scale) into an f32 scratch first, so the same math as the gfx1201 path.
// Tiled (radiance) activations are declined (the dispatcher never sends them here).
//
// GET_ROWS: one block per gathered row, decodes the row from the packed layout into f32.
//
// Only compiled for HIP (the e4m3 helper and the packed layout are HIP-side); other builds get
// declining stubs. No fp8 WMMA builtins are used, so this compiles for gfx1030 as well.

#include "ml8_3.cuh"
#include "ml8.cuh"

#ifdef GGML_USE_HIP

#define ML83_GEN_THREADS 128
#define ML83_GEN_MAX_M   8

// OCP e4m3fn -> f32, bit-exact with the CPU table (ggml_cuda_e4m3fn_to_fp32 in dequantize.cuh has
// an off-by-one subnormal exponent and is not used here). Subnormal: m * 2^-9; normal:
// (1 + m/8) * 2^(e-7); S.1111.111 is NaN.
static __device__ __forceinline__ float ml83_e4m3_to_f32(uint8_t b) {
    const float sgn = (b & 0x80) ? -1.0f : 1.0f;
    const int   e   = (b >> 3) & 0xF;
    const int   m   = b & 0x7;
    if (e == 0) {
        return sgn * (float) m * 0.001953125f;   // 2^-9
    }
    if (e == 15 && m == 7) {
        return __builtin_nanf("");
    }
    return sgn * ldexpf(1.0f + (float) m * 0.125f, e - 7);
}

// Read-only view of an in-place packed ML8_3 weight (same fields as ml8_3_weight_view).
struct ml83_gen_w {
    const uint8_t * lo;
    const uint8_t * hi;
    const float   * sc;    // [K/64][N]
    const uint8_t * lut;   // F8_E4M3 [K/64][8]
    int32_t N, K;
};

static inline ml83_gen_w ml83_gen_make(const ml8_3_weight_view & v) {
    ml83_gen_w w;
    w.lo  = v.b_lo;
    w.hi  = v.b_hi;
    w.sc  = v.b_scale;
    w.lut = v.lut;
    w.N   = v.N;
    w.K   = v.K;
    return w;
}

// Dequantized value of weight element (n, k = 64*g + kk). Inverse of ml8_3_common.cu's pack:
// lane = (n&15) | c<<4 with c = (kk>>3)&1, step s = kk>>4, i = kk&7; lo field bits 2i..2i+1 of
// byte (s>>1)*4 + 2*(s&1) + (i>>2); hi bit i of byte s; index = lo | hi<<2.
static __device__ __forceinline__ float ml83_gen_elem(const ml83_gen_w & w, int n, int g, int kk) {
    const int64_t NT   = w.N / 16;
    const int64_t tile = (int64_t) g * NT + (n >> 4);
    const int     lane = (n & 15) | (((kk >> 3) & 1) << 4);
    const int     s    = kk >> 4;
    const int     i    = kk & 7;
    const uint8_t * lp = w.lo + (tile * 32 + lane) * 8;
    const uint8_t * hp = w.hi + (tile * 32 + lane) * 4;
    const int     byte = (s >> 1) * 4 + 2 * (s & 1) + (i >> 2);
    const uint32_t lo2 = ((uint32_t) lp[byte] >> ((2 * i) & 7)) & 3u;
    const uint32_t hb  = ((uint32_t) hp[s] >> i) & 1u;
    const uint8_t  c8  = w.lut[g * 8 + (int) (lo2 | (hb << 2))];
    return ml83_e4m3_to_f32(c8) * w.sc[(int64_t) g * w.N + n];
}

// W f16 [N][K] (row-major, K contiguous). One thread per (n, g).
static __global__ void ml83_gen_dequant_f16_kernel(ml83_gen_w w, half * __restrict__ y) {
    const int64_t t  = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t NG = w.K / 64;
    if (t >= (int64_t) w.N * NG) {
        return;
    }
    const int     n = (int) (t / NG);
    const int     g = (int) (t % NG);
    half * out = y + (int64_t) n * w.K + (int64_t) g * 64;
    #pragma unroll 8
    for (int kk = 0; kk < 64; ++kk) {
        out[kk] = __float2half(ml83_gen_elem(w, n, g, kk));
    }
}

// Flat f32 [M*K] -> f16 [M*K] (activations for the cuBLAS GEMM, contiguous).
static __global__ void ml83_gen_f32_to_f16_kernel(const float * __restrict__ x, half * __restrict__ y, int64_t total) {
    const int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t < total) {
        y[t] = __float2half(x[t]);
    }
}

// I8 activations: A = bytes [0, M*K) e4m3, a_scale[m] fp32 after them -> f32 [M*K].
static __global__ void ml83_gen_act_e4m3_to_f32_kernel(const uint8_t * __restrict__ A, const float * __restrict__ a_scale,
                                                       float * __restrict__ y, int64_t K, int64_t total) {
    const int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t < total) {
        const int64_t m = t / K;
        y[t] = ml83_e4m3_to_f32(A[t]) * a_scale[m];
    }
}

// y [M][N] = x [M][K] (contiguous) * W^T. One block per output column n, threads stride over the
// K-groups; each thread accumulates its groups for all M rows, then a block reduction.
static __global__ void ml83_gen_gemv_kernel(ml83_gen_w w, const float * __restrict__ x, float * __restrict__ y, int M) {
    __shared__ float red[ML83_GEN_THREADS / WARP_SIZE][ML83_GEN_MAX_M];
    const int n  = blockIdx.x;
    const int NG = w.K / 64;

    float acc[ML83_GEN_MAX_M];
    #pragma unroll
    for (int m = 0; m < ML83_GEN_MAX_M; ++m) {
        acc[m] = 0.0f;
    }
    for (int g = threadIdx.x; g < NG; g += ML83_GEN_THREADS) {
        for (int kk = 0; kk < 64; ++kk) {
            const float    wv = ml83_gen_elem(w, n, g, kk);
            const int64_t  k  = (int64_t) g * 64 + kk;
            #pragma unroll
            for (int m = 0; m < ML83_GEN_MAX_M; ++m) {
                if (m < M) {
                    acc[m] += wv * x[(int64_t) m * w.K + k];
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < ML83_GEN_MAX_M; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xFFFFFFFF, v, off, WARP_SIZE);
        }
        if (threadIdx.x % WARP_SIZE == 0) {
            red[threadIdx.x / WARP_SIZE][m] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x < M) {
        float s = 0.0f;
        #pragma unroll
        for (int wi = 0; wi < ML83_GEN_THREADS / WARP_SIZE; ++wi) {
            s += red[wi][threadIdx.x];
        }
        y[(int64_t) threadIdx.x * gridDim.x + n] = s;
    }
}

// One block per gathered row; threads stride over the row's K-groups.
static __global__ void ml83_gen_get_rows_kernel(ml83_gen_w w, const int32_t * __restrict__ ids,
                                                float * __restrict__ y, int64_t nr) {
    const int64_t i = blockIdx.x;
    if (i >= nr) {
        return;
    }
    // out-of-range ids would read garbage rows; clamp defensively to 0 (as ml8_get_rows_kernel).
    const int32_t row  = ids[i];
    const int     n    = (row >= 0 && row < w.N) ? row : 0;
    const int     NG   = w.K / 64;
    float * y_row = y + i * (int64_t) w.K;
    for (int g = threadIdx.x; g < NG; g += blockDim.x) {
        for (int kk = 0; kk < 64; ++kk) {
            y_row[g * 64 + kk] = ml83_gen_elem(w, n, g, kk);
        }
    }
}

bool ggml_cuda_ml8_3_generic(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * x) {
    ml8_3_weight_view v;
    int64_t M = 0;
    if (!ml8_3_route_check(dst, x, &v, &M)) {
        return false;
    }
    if (x->type == GGML_TYPE_I8 && (ggml_get_op_params_i32(x, ML8_QROT_OP_PARAM_FLAGS) & ML8_QROT_FLAG_TILED)) {
        return false;
    }
    // flat [M][K] indexing for x and dst (contiguous, as ml8_3_route_check's ne checks assume)
    if (!ggml_is_contiguous(x) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t K = v.K;
    const int64_t N = v.N;
    cudaStream_t  stream = ctx.stream();
    ml83_gen_w    w      = ml83_gen_make(v);
    float *       y      = (float *) dst->data;

    ggml_cuda_pool_alloc<float> xf(ctx.pool());
    const float * xin = nullptr;
    if (x->type == GGML_TYPE_I8) {
        const uint8_t * A       = (const uint8_t *) x->data;
        const float   * a_scale = (const float *) (A + (size_t) M * (size_t) K);
        xf.alloc((size_t) M * (size_t) K);
        const int64_t total = M * K;
        ml83_gen_act_e4m3_to_f32_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, stream>>>(
            A, a_scale, xf.get(), K, total);
        xin = xf.get();
    } else {
        xin = (const float *) x->data;
    }

    if (M <= ML83_GEN_MAX_M) {
        ml83_gen_gemv_kernel<<<(unsigned) N, ML83_GEN_THREADS, 0, stream>>>(w, xin, y, (int) M);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    // wide batches: dequant once, f16 GEMM with f32 output (ML8_4 generic's prefill shape)
    ggml_cuda_pool_alloc<half> wf(ctx.pool(), (size_t) N * (size_t) K);
    ggml_cuda_pool_alloc<half> xh(ctx.pool(), (size_t) M * (size_t) K);
    const int64_t NG = K / 64;
    const int64_t wt = (int64_t) N * NG;
    ml83_gen_dequant_f16_kernel<<<(unsigned) ((wt + 127) / 128), 128, 0, stream>>>(w, wf.get());
    CUDA_CHECK(cudaGetLastError());
    const int64_t xt = M * K;
    ml83_gen_f32_to_f16_kernel<<<(unsigned) ((xt + 255) / 256), 256, 0, stream>>>(xin, xh.get(), xt);
    CUDA_CHECK(cudaGetLastError());

    const float alpha = 1.0f;
    const float beta  = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
            (int) N, (int) M, (int) K,
            &alpha, wf.get(), CUDA_R_16F, (int) K,
                    xh.get(), CUDA_R_16F, (int) K,
            &beta,  y,        CUDA_R_32F, (int) N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    return true;
}

bool ggml_cuda_ml8_3_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w    = dst->src[0];
    const ggml_tensor * cent = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    if (w == nullptr || cent == nullptr || ids == nullptr) {
        return false;
    }
    ml8_3_weight_view v;
    if (!ggml_cuda_ml8_3_weight_view(w, cent, &v)) {
        return false;
    }
    // GET_ROWS takes no lut_group_off: the centroid table must cover exactly this weight.
    if (cent->ne[1] != v.K / 64) {
        return false;
    }
    if (ids->type != GGML_TYPE_I32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(ids) || !ggml_is_contiguous(dst) || dst->ne[0] != v.K) {
        return false;
    }
    const int64_t nr = ggml_nelements(ids);
    if (ggml_nrows(dst) != nr) {
        return false;
    }
    if (nr == 0) {
        return true;
    }
    ml83_gen_get_rows_kernel<<<(unsigned) nr, 128, 0, ctx.stream()>>>(
        ml83_gen_make(v), (const int32_t *) ids->data, (float *) dst->data, nr);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#else  // !GGML_USE_HIP

bool ggml_cuda_ml8_3_generic(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * x) {
    GGML_UNUSED(ctx); GGML_UNUSED(dst); GGML_UNUSED(x);
    return false;
}

bool ggml_cuda_ml8_3_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED(ctx); GGML_UNUSED(dst);
    return false;
}

#endif // GGML_USE_HIP
