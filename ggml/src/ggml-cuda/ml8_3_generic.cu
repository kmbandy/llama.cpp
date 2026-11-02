// ml8_3_generic.cu — ML8_3 generic (non-gfx1201) route and GET_ROWS.
//
// Generic route. The int8 path ports ML8_4's generic int8 route (ggml_cuda_ml8_mul_mat_generic
// -> ggml_cuda_ml8_4_gemv_generic in ml8.cu, which runs MXFP4's mmvq/mmq on ML8_4 blocks) onto the
// ML8_3 in-place layout:
//   * activations: f32 rows quantized per 32 values to int8 (scale = absmax/127, the q8_1 rule of
//     ml8_4_quant_x_q8_1_kernel). I8 ggml_fp8_quant_rot inputs are dequantized to f32 first.
//   * codebook: each K-group's 8-entry e4m3 centroid table becomes an int8 table + one fp32 scale
//     (ML8_4 does the same with 16 entries).
//   * M <= ML83_GEN_MAX_M : int8 GEMV, dp4a over 4 consecutive weights per quad, read straight from
//                           the in-place packed layout (ML8_4: mmvq with the ML8_4 dot).
//   * M  > ML83_GEN_MAX_M : the same int8 mmq template ML8_4 uses (ggml_cuda_ml8_3_mul_mat_q in mmq.cu,
//                           tile loader ggml_cuda_mmq_load_tiles_ml8_3 reads the in-place layout
//                           directly; no unpack). MT_ML8_3_GENERIC_CUBLAS=1 selects the fp32 route
//                           below (dequant + f16 cuBLAS) for M > 8 instead, as the fallback / A-B.
// MT_ML8_3_GENERIC_FP32=1 selects the fp32 route for every M (fp32 GEMV for M <= 8, dequant + f16
// cuBLAS above): kept as the fallback and for A/B benchmarking.
//
// Tiled (radiance) activations are declined (the dispatcher never sends them here).
//
// GET_ROWS: one block per gathered row, decodes the row from the packed layout into f32.
//
// Only compiled for HIP (the e4m3 helper and the packed layout are HIP-side); other builds get
// declining stubs. No fp8 WMMA builtins are used, so this compiles for gfx1030 as well.

#include "ml8_3.cuh"
#include "ml8.cuh"
#include "mmq.cuh"   // ggml_cuda_ml8_3_mul_mat_q

#include <algorithm>
#include <cstdlib>

#ifdef GGML_USE_HIP

#define ML83_GEN_THREADS 128
#define ML83_GEN_MAX_M   8
#define ML83_Q8_THREADS  256   // int8 route: 8 warps per block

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

// y [M][N] = x [M][K] (contiguous) * W^T, fp32 (MT_ML8_3_GENERIC_FP32 route). One block per output
// column n, threads stride over the K-groups; each thread accumulates its groups for all M rows,
// then a block reduction.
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

// ---------------------------------------------------------------------------
// int8 route.
// ---------------------------------------------------------------------------

// 4 consecutive weights of one quad: element j has the 2-bit lo field j of byte lb and hi bit j of
// hb. Looked up through the int8 table (t0 = table bytes 0..3, t1 = bytes 4..7): result byte j is
// table[idx_j]. Selector nibbles are 0..7, so __byte_perm never takes its sign-replicate mode.
static __device__ __forceinline__ int ml83_q8_quad(uint32_t lb, uint32_t hb, uint32_t t0, uint32_t t1) {
    uint32_t sel = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t idx = ((lb >> (2 * j)) & 3u) | (((hb >> j) & 1u) << 2);
        sel |= idx << (4 * j);
    }
    return (int) __byte_perm(t0, t1, sel);
}

// Activation quantization (x [M][K] f32 with row stride x_stride -> xq int8 [M][K] and
// xd f32 [M][K/32]) plus the codebook conversion, which rides on the extra grid.y == M row:
// lut_q int8 [NG][8], lut_d f32 [NG]. Same arithmetic as ml8_4_quant_x_q8_1_kernel (ml8.cu):
// scale = absmax/127, q = rint(x * 127/absmax). 8 lanes per 32-value block (K % 32 == 0).
static __global__ void ml83_q8_quant_kernel(const float * __restrict__ x, int64_t x_stride,
        int8_t * __restrict__ xq, float * __restrict__ xd, int64_t K, int64_t M,
        const uint8_t * __restrict__ lut, int8_t * __restrict__ lut_q, float * __restrict__ lut_d, int64_t NG) {
    if ((int64_t) blockIdx.y == M) {
        // codebook: 8 lanes per K-group, one centroid each
        const int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
        const int64_t g = t >> 3;
        const int     j = (int) (t & 7);
        const float   v = g < NG ? ml83_e4m3_to_f32(lut[g * 8 + j]) : 0.0f;
        float amx = fabsf(v);
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            amx = fmaxf(amx, __shfl_xor_sync(0xFFFFFFFF, amx, off, WARP_SIZE));
        }
        if (g < NG) {
            lut_q[g * 8 + j] = (int8_t) (amx == 0.0f ? 0 : __float2int_rn(v * (127.0f / amx)));
            if (j == 0) {
                lut_d[g] = amx / 127.0f;
            }
        }
        return;
    }
    const int64_t i0  = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const bool    act = i0 < K;
    const int64_t c   = blockIdx.y;
    float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (act) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = x[c * x_stride + i0 + j];
        }
    }
    float amx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        amx = fmaxf(amx, __shfl_xor_sync(0xFFFFFFFF, amx, off, WARP_SIZE));
    }
    const float id = amx == 0.0f ? 0.0f : 127.0f / amx;
    const int q0 = __float2int_rn(v[0] * id), q1 = __float2int_rn(v[1] * id);
    const int q2 = __float2int_rn(v[2] * id), q3 = __float2int_rn(v[3] * id);
    if (act) {
        const int word = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
        ((int *) (xq + c * K))[i0 / 4] = word;
        if ((i0 & 31) == 0) {
            xd[c * (K / 32) + i0 / 32] = amx / 127.0f;
        }
    }
}

// M <= ML83_GEN_MAX_M: y[m][n] = sum_g sc[g][n] * lut_d[g] * (xd[m][2g] * isum0 + xd[m][2g+1] * isum1).
// One block per 16-column tile (nt). Thread (nl = tid&15, c = (tid>>4)&1, warp wid) owns column
// n = 16*nt + nl, k-half c, and K-groups g = wid, wid+8, ... Within a group the half-lane holds
// quads qd = 4s + 2c + h (s = 0..3, h = 0..1); quad qd covers k = 64g + 4qd .. +3 and belongs to
// 32-block 2g + (s>>1). The two halves of a warp are summed by a shuffle at the end.
static __global__ void ml83_q8_gemv_kernel(ml83_gen_w w, const int8_t * __restrict__ xq, const float * __restrict__ xd,
        const int8_t * __restrict__ lut_q, const float * __restrict__ lut_d, float * __restrict__ y, int M) {
    __shared__ float red[ML83_Q8_THREADS / WARP_SIZE][16][ML83_GEN_MAX_M];
    const int     tid  = threadIdx.x;
    const int     nl   = tid & 15;
    const int     c    = (tid >> 4) & 1;
    const int     wid  = tid >> 5;
    const int     nt   = blockIdx.x;
    const int64_t NT   = w.N / 16;
    const int64_t NG   = w.K / 64;
    const int64_t KB   = w.K / 32;
    const int     n    = nt * 16 + nl;
    const int     lane = nl | (c << 4);

    float acc[ML83_GEN_MAX_M];
    #pragma unroll
    for (int m = 0; m < ML83_GEN_MAX_M; ++m) {
        acc[m] = 0.0f;
    }
    for (int64_t g = wid; g < NG; g += ML83_Q8_THREADS / WARP_SIZE) {
        const int64_t  rec = (g * NT + nt) * 32 + lane;
        const uint2    lo8 = *(const uint2 *) (w.lo + rec * 8);       // 8 lo bytes of this lane
        const uint32_t hi4 = *(const uint32_t *) (w.hi + rec * 4);    // 4 hi bytes (one per step)
        const uint32_t t0  = *(const uint32_t *) (lut_q + g * 8);
        const uint32_t t1  = *(const uint32_t *) (lut_q + g * 8 + 4);
        const float    sc  = w.sc[g * w.N + n] * lut_d[g];

        int wq[8];   // wq[2*s + h] = packed int8 weights of quad 4s + 2c + h
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int      b  = (s >> 1) * 4 + 2 * (s & 1) + h;   // lo byte of this quad
                const uint32_t lw = b < 4 ? lo8.x : lo8.y;
                const uint32_t lb = (lw >> ((b & 3) * 8)) & 0xFFu;
                const uint32_t hb = (hi4 >> (8 * s + 4 * h)) & 0xFu;
                wq[2 * s + h] = ml83_q8_quad(lb, hb, t0, t1);
            }
        }
        #pragma unroll
        for (int m = 0; m < ML83_GEN_MAX_M; ++m) {
            if (m < M) {
                int i0 = 0, i1 = 0;
                const int8_t * xr = xq + (int64_t) m * w.K + g * 64;
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int qd = 4 * s + 2 * c + h;
                        const int xw = *(const int *) (xr + 4 * qd);
                        if (s < 2) {
                            i0 = ggml_cuda_dp4a(wq[2 * s + h], xw, i0);
                        } else {
                            i1 = ggml_cuda_dp4a(wq[2 * s + h], xw, i1);
                        }
                    }
                }
                acc[m] += sc * ((float) i0 * xd[(int64_t) m * KB + 2 * g] +
                                (float) i1 * xd[(int64_t) m * KB + 2 * g + 1]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < ML83_GEN_MAX_M; ++m) {
        acc[m] += __shfl_xor_sync(0xFFFFFFFF, acc[m], 16, WARP_SIZE);   // the two k-halves of this lane pair
    }
    if (c == 0) {
        #pragma unroll
        for (int m = 0; m < ML83_GEN_MAX_M; ++m) {
            red[wid][nl][m] = acc[m];
        }
    }
    __syncthreads();
    if (tid < 16 * M) {
        const int m  = tid >> 4;
        const int nq = tid & 15;
        float s = 0.0f;
        #pragma unroll
        for (int wi = 0; wi < ML83_Q8_THREADS / WARP_SIZE; ++wi) {
            s += red[wi][nq][m];
        }
        y[(int64_t) m * w.N + nt * 16 + nq] = s;
    }
}

// MT_ML8_3_GENERIC_FP32=1 selects the fp32 generic route (read once).
static bool ml83_gen_fp32_forced(void) {
    static const bool force = [] {
        const char * e = std::getenv("MT_ML8_3_GENERIC_FP32");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return force;
}

// Previous generic route: fp32 GEMV for M <= ML83_GEN_MAX_M, dequant + f16 cuBLAS above.
static bool ml83_gen_fp32_route(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * x,
                                const ml8_3_weight_view & v, int64_t M) {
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

// int8 generic route (default): see the file header.
static bool ml83_gen_int8_route(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * x,
                                const ml8_3_weight_view & v, int64_t M) {
    const int64_t K  = v.K;
    const int64_t N  = v.N;
    const int64_t NG = K / 64;
    cudaStream_t  stream = ctx.stream();
    ml83_gen_w    w      = ml83_gen_make(v);
    float *       y      = (float *) dst->data;

    ggml_cuda_pool_alloc<float> xf(ctx.pool());
    const float * xin = (const float *) x->data;
    if (x->type == GGML_TYPE_I8) {
        const uint8_t * A       = (const uint8_t *) x->data;
        const float   * a_scale = (const float *) (A + (size_t) M * (size_t) K);
        xf.alloc((size_t) M * (size_t) K);
        const int64_t total = M * K;
        ml83_gen_act_e4m3_to_f32_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, stream>>>(
            A, a_scale, xf.get(), K, total);
        CUDA_CHECK(cudaGetLastError());
        xin = xf.get();
    }

    ggml_cuda_pool_alloc<int8_t> xq (ctx.pool(), (size_t) M * (size_t) K);
    ggml_cuda_pool_alloc<float>  xd (ctx.pool(), (size_t) M * (size_t) (K / 32));
    ggml_cuda_pool_alloc<int8_t> lq (ctx.pool(), (size_t) NG * 8);
    ggml_cuda_pool_alloc<float>  ld (ctx.pool(), (size_t) NG);
    const int64_t nthr = std::max<int64_t>(K / 4, NG * 8);
    const dim3    qgrid((unsigned) ((nthr + ML83_Q8_THREADS - 1) / ML83_Q8_THREADS), (unsigned) (M + 1), 1);
    ml83_q8_quant_kernel<<<qgrid, ML83_Q8_THREADS, 0, stream>>>(
        xin, K, xq.get(), xd.get(), K, M, v.lut, lq.get(), ld.get(), NG);
    CUDA_CHECK(cudaGetLastError());

    ml83_q8_gemv_kernel<<<(unsigned) (N / 16), ML83_Q8_THREADS, 0, stream>>>(
        w, xq.get(), xd.get(), lq.get(), ld.get(), y, (int) M);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// MT_ML8_3_GENERIC_CUBLAS=1: M > ML83_GEN_MAX_M uses the dequant + f16 cuBLAS route (fp32 route)
// instead of the int8 mmq route. Read once.
static bool ml83_gen_cublas_forced(void) {
    static const bool force = [] {
        const char * e = std::getenv("MT_ML8_3_GENERIC_CUBLAS");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return force;
}

// int8 mmq route for M > ML83_GEN_MAX_M: the ML8_4 mmq template with the ML8_3 tile loader, reading
// the in-place packed weight (v.b_lo is the packed base). I8 activations are dequantized to f32
// first, since the mmq q8 quantizer takes f32 rows.
static bool ml83_gen_mmq_route(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * x,
                               const ml8_3_weight_view & v, int64_t M) {
    const int64_t K = v.K;
    const int64_t N = v.N;
    cudaStream_t  stream = ctx.stream();
    float *       y      = (float *) dst->data;

    ggml_cuda_pool_alloc<float> xf(ctx.pool());
    const float * xin = (const float *) x->data;
    if (x->type == GGML_TYPE_I8) {
        const uint8_t * A       = (const uint8_t *) x->data;
        const float   * a_scale = (const float *) (A + (size_t) M * (size_t) K);
        xf.alloc((size_t) M * (size_t) K);
        const int64_t total = M * K;
        ml83_gen_act_e4m3_to_f32_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, stream>>>(
            A, a_scale, xf.get(), K, total);
        CUDA_CHECK(cudaGetLastError());
        xin = xf.get();
    }
    // dst is [M][N] (N contiguous), x is [M][K] (K contiguous): dst stride N, x stride K
    ggml_cuda_ml8_3_mul_mat_q(ctx, v.b_lo, v.lut, xin, K, y, N, K, N, M);
    CUDA_CHECK(cudaGetLastError());
    return true;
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
    if (ml83_gen_fp32_forced()) {
        return ml83_gen_fp32_route(ctx, dst, x, v, M);
    }
    // int8 GEMV for decode widths (M <= ML83_GEN_MAX_M, the ML8_4 MMVQ threshold); wider batches
    // use the int8 mmq (ML8_4's prefill route) unless MT_ML8_3_GENERIC_CUBLAS=1 keeps the f16 cuBLAS route.
    if (M > ML83_GEN_MAX_M) {
        if (ml83_gen_cublas_forced()) {
            return ml83_gen_fp32_route(ctx, dst, x, v, M);
        }
        return ml83_gen_mmq_route(ctx, dst, x, v, M);
    }
    return ml83_gen_int8_route(ctx, dst, x, v, M);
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
