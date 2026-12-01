#include "norm.cuh"
#include "xgate.cuh"
#include "convert.cuh"
#include <cstdint>

template <int block_size, bool do_multiply = false, bool do_add = false>
static __global__ void norm_f32(const float * x,
                                float *       dst,
                                const int     ncols,
                                const int     nchannels,
                                const int     nsamples,
                                const int64_t stride_row,
                                const int64_t stride_channel,
                                const int64_t stride_sample,
                                const float   eps,
                                const float * mul,
                                const float * add) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float2 s_sum2[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float2 mean_var = make_float2(0.0f, 0.0f);

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                mean_var.x += xi;
                mean_var.y += xi * xi;
            }

            // sum up partial sums
            mean_var = block_reduce<block_reduce_method::SUM, block_size>(mean_var, s_sum2);

            const float mean = mean_var.x / ncols;
            const float var = mean_var.y / ncols - mean * mean;
            const float inv_std = rsqrtf(var + eps);

            for (int col = tid; col < ncols; col += block_size) {
                float v = (xc[col] - mean) * inv_std;
                if constexpr (do_multiply) {
                    v *= mul[col];
                }
                if constexpr (do_add) {
                    v += add[col];
                }
                dstc[col] = v;
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum2 across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

template <int block_size>
static __global__ void group_norm_f32(const float * x, float * dst, const int group_size, const int ne_elements, const float eps) {
    // blockIdx.x: num_groups idx
    // threadIdx.x: block_size idx
    const int start =     blockIdx.x*group_size + threadIdx.x;
    const int end   = min(blockIdx.x*group_size + group_size,  ne_elements);

    float tmp = 0.0f; // partial sum for thread in warp

    ggml_cuda_pdl_sync();
    for (int j = start; j < end; j += block_size) {
        tmp += x[j];
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean = tmp / group_size;
    tmp = 0.0f;

    for (int j = start; j < end; j += block_size) {
        const float xi = x[j] - mean;
        dst[j] = xi;
        tmp += xi * xi;
    }

    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum + 32);

    const float variance = tmp / group_size;
    const float scale = rsqrtf(variance + eps);
    for (int j = start; j < end; j += block_size) {
        dst[j] *= scale;
    }
}

// 4 consecutive values of x as float4, x + 4*i is aligned to 4 values
template <typename T>
static __device__ __forceinline__ float4 rms_norm_load4(const T * x, const int i) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        __align__(8) nv_bfloat162 v[2];
        ggml_cuda_memcpy_1<sizeof(v)>(v, x + 4*i);
        const float2 lo = ggml_cuda_cast<float2>(v[0]);
        const float2 hi = ggml_cuda_cast<float2>(v[1]);
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    } else {
        return ((const float4 *) x)[i];
    }
}

template <typename T>
static __device__ __forceinline__ void rms_norm_store4(T * dst, const int i, const float4 r) {
    if constexpr (std::is_same_v<T, nv_bfloat16>) {
        const __align__(8) nv_bfloat16 v[4] = {
            ggml_cuda_cast<nv_bfloat16>(r.x), ggml_cuda_cast<nv_bfloat16>(r.y), ggml_cuda_cast<nv_bfloat16>(r.z), ggml_cuda_cast<nv_bfloat16>(r.w) };
        ggml_cuda_memcpy_1<sizeof(v)>(dst + 4*i, v);
    } else {
        ((float4 *) dst)[i] = r;
    }
}

// x and dst are float or nv_bfloat16, mul is float, add is float or the type of x
template <typename T, int block_size, int vpt, bool do_vec, bool do_multiply = false, bool do_add = false, bool do_scale = false, typename T_add = float>
static __global__ void rms_norm_f32(const T *     x,
                                    T *           dst,
                                    const int     ncols,
                                    const int     nchannels,
                                    const int     nsamples,
                                    const int64_t stride_row,
                                    const int64_t stride_channel,
                                    const int64_t stride_sample,
                                    const float   eps,
                                    const float * mul                  = nullptr,
                                    const int64_t mul_stride_row       = 0,
                                    const int64_t mul_stride_channel   = 0,
                                    const int64_t mul_stride_sample    = 0,
                                    const uint3   mul_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   mul_nsamples_packed  = make_uint3(0, 0, 0),
                                    const T_add * add                  = nullptr,
                                    const int64_t add_stride_row       = 0,
                                    const int64_t add_stride_channel   = 0,
                                    const int64_t add_stride_sample    = 0,
                                    const uint3   add_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   add_nsamples_packed  = make_uint3(0, 0, 0),
                                    const float   scale_out            = 1.0f) { XGATE_SCOPE_NOINV();  // GGML_HIP_XGATE
    ggml_cuda_pdl_lc();
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_scale || !do_multiply, "fusing scale is not supported with multiplying");

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const T * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            T       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            [[maybe_unused]] const float * mulc = nullptr;
            if constexpr (do_multiply) {
                const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
                const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
                const uint32_t mul_sample  = fastmodulo(sample, mul_nsamples_packed);
                mulc = mul + mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;
            }

            [[maybe_unused]] const T_add * addc = nullptr;
            if constexpr (do_add) {
                const int add_row     = fastmodulo(row, add_nrows_packed);
                const int add_channel = fastmodulo(channel, add_nchannels_packed);
                const int add_sample  = fastmodulo(sample, add_nsamples_packed);
                addc = add + add_sample * add_stride_sample + add_channel * add_stride_channel + add_row * add_stride_row;
            }

            if constexpr (do_vec) {
                const int      ncols4 = ncols / 4;
                const float4 * mul4   = (const float4 *) mulc;

                float4 xs[vpt];
                float  tmp = 0.0f;

#pragma unroll
                for (int k = 0; k < vpt; k++) {
                    const int i = tid + k*block_size;
                    if (i < ncols4) {
                        xs[k] = rms_norm_load4(xc, i);
                        tmp += xs[k].x*xs[k].x + xs[k].y*xs[k].y + xs[k].z*xs[k].z + xs[k].w*xs[k].w;
                    }
                }
                tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
                const float scale = rsqrtf(tmp / ncols + eps);

#pragma unroll
                for (int k = 0; k < vpt; k++) {
                    const int i = tid + k*block_size;
                    if (i < ncols4) {
                        float4 r = make_float4(scale*xs[k].x, scale*xs[k].y, scale*xs[k].z, scale*xs[k].w);
                        if constexpr (do_multiply) {
                            const float4 m = mul4[i];
                            r.x *= m.x;
                            r.y *= m.y;
                            r.z *= m.z;
                            r.w *= m.w;
                        }
                        if constexpr (do_add) {
                            const float4 a = rms_norm_load4(addc, i);
                            r.x += a.x;
                            r.y += a.y;
                            r.z += a.z;
                            r.w += a.w;
                        }
                        if constexpr (do_scale) {
                            r.x *= scale_out;
                            r.y *= scale_out;
                            r.z *= scale_out;
                            r.w *= scale_out;
                        }
                        rms_norm_store4(dstc, i, r);
                    }
                }
            } else {
                float tmp = 0.0f; // partial sum for thread in warp

                for (int col = tid; col < ncols; col += block_size) {
                    const float xi = ggml_cuda_cast<float>(xc[col]);
                    tmp += xi * xi;
                }

                // sum up partial sums
                tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

                const float mean = tmp / ncols;
                const float scale = rsqrtf(mean + eps);

                for (int col = tid; col < ncols; col += block_size) {
                    const float xi = ggml_cuda_cast<float>(xc[col]);
                    if constexpr (do_multiply && do_add) {
                        const int mul_col = fastmodulo(col, mul_ncols_packed);
                        const int add_col = fastmodulo(col, add_ncols_packed);
                        dstc[col]         = ggml_cuda_cast<T>(scale * xi * mulc[mul_col] + ggml_cuda_cast<float>(addc[add_col]));
                    } else if constexpr (do_multiply) {
                        const int mul_col = fastmodulo(col, mul_ncols_packed);
                        dstc[col]         = ggml_cuda_cast<T>(scale * xi * mulc[mul_col]);
                    } else if constexpr (do_scale) {
                        dstc[col] = ggml_cuda_cast<T>(scale_out * (scale * xi));
                    } else {
                        dstc[col] = ggml_cuda_cast<T>(scale * xi);
                    }
                }
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

template <int block_size>
static __global__ void rms_norm_back_f32(
        const float * grad, const float * xf, float * dst, const int ncols, const float eps) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    grad += int64_t(row)*ncols;
    xf   += int64_t(row)*ncols;
    dst  += int64_t(row)*ncols;

    float sum_xx = 0.0f; // sum for squares of x, equivalent to forward pass
    float sum_xg = 0.0f; // sum for x * gradient, needed because RMS norm mixes inputs

    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xfi = xf[col];
        sum_xx += xfi * xfi;
        sum_xg += xfi * grad[col];
    }

    // sum up partial sums
    sum_xx = warp_reduce_sum<WARP_SIZE, (block_size > WARP_SIZE)>(sum_xx);
    sum_xg = warp_reduce_sum<WARP_SIZE, (block_size > WARP_SIZE)>(sum_xg);
    if constexpr (block_size > WARP_SIZE) {
        static_assert(block_size == 1024, "unexpected block_size");
        __shared__ float s_sum_xx[32];
        __shared__ float s_sum_xg[32];
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum_xx[warp_id] = sum_xx;
            s_sum_xg[warp_id] = sum_xg;
        }
        __syncthreads();

        sum_xx = s_sum_xx[lane_id];
        sum_xx = warp_reduce_sum(sum_xx);

        sum_xg = s_sum_xg[lane_id];
        sum_xg = warp_reduce_sum(sum_xg);
    }

    const float mean_eps = sum_xx / ncols + eps;
    const float sum_eps  = sum_xx + ncols*eps;

    const float scale_grad = rsqrtf(mean_eps);
    const float scale_x    = -scale_grad * sum_xg/sum_eps;

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale_grad*grad[col] + scale_x*xf[col];
    }
}

// template <int block_size>
// static __global__ void l2_norm_f32(const float * x, float * dst, const int ncols, const float eps) {
//     const int row = blockIdx.x*blockDim.y + threadIdx.y;
//     const int tid = threadIdx.x;

//     float tmp = 0.0f; // partial sum for thread in warp

//     for (int col = tid; col < ncols; col += block_size) {
//         const float xi = x[row*ncols + col];
//         tmp += xi * xi;
//     }

//     // sum up partial sums
//     tmp = warp_reduce_sum(tmp);
//     if (block_size > WARP_SIZE) {
//         __shared__ float s_sum[32];
//         int warp_id = threadIdx.x / WARP_SIZE;
//         int lane_id = threadIdx.x % WARP_SIZE;
//         if (lane_id == 0) {
//             s_sum[warp_id] = tmp;
//         }
//         __syncthreads();
//         tmp = s_sum[lane_id];
//         tmp = warp_reduce_sum(tmp);
//     }

//     // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
//     const float scale = rsqrtf(fmaxf(tmp, eps * eps));

//     for (int col = tid; col < ncols; col += block_size) {
//         dst[row*ncols + col] = scale * x[row*ncols + col];
//     }
// }

template <int block_size>
static __global__ void l2_norm_f32(
        const float * x, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float tmp = 0.0f; // partial sum for thread in warp

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                tmp += xi * xi;
            }

            // sum up partial sums
            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
            const float scale = rsqrtf(fmaxf(tmp, eps * eps));

            for (int col = tid; col < ncols; col += block_size) {
                dstc[col] = scale * xc[col];
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

// l2_norm with an optional per-column weight before it and SCALE (+ an optional MUL by a per-channel/sample factor) after it,
// with the reduction of l2_norm_f32
template <int block_size, bool has_w, bool has_f>
static __global__ void l2_clip_f32(
        const float * x, const float * w, const float * f, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const int64_t w_stride_row, const int64_t w_stride_channel, const int64_t w_stride_sample,
        const int64_t f_stride_channel, const int64_t f_stride_sample, const float eps, const float scale, const float bias) {
    ggml_cuda_pdl_lc();
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            const float * wc   = has_w ? w + sample*w_stride_sample + channel*w_stride_channel + row*w_stride_row : nullptr;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float tmp = 0.0f;

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = has_w ? xc[col]*wc[col] : xc[col];
                tmp += xi * xi;
            }

            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            const float l2 = rsqrtf(fmaxf(tmp, eps * eps));
            const float fc = has_f ? f[sample*f_stride_sample + channel*f_stride_channel] : 1.0f;

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = has_w ? xc[col]*wc[col] : xc[col];
                const float yi = scale*(l2*xi) + bias;
                dstc[col] = has_f ? yi*fc : yi;
            }

            if constexpr (block_size > WARP_SIZE) {
                __syncthreads();
            }
        }
    }
}

template <bool do_multiply = false, bool do_add = false>
static void norm_f32_cuda(const float * x,
                          float *       dst,
                          const int     ncols,
                          const int     nrows,
                          const int     nchannels,
                          const int     nsamples,
                          const int64_t stride_row,
                          const int64_t stride_channel,
                          const int64_t stride_sample,
                          const float   eps,
                          cudaStream_t  stream,
                          const float * mul = nullptr,
                          const float * add = nullptr) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (do_multiply && ncols <= 2048) {
        const dim3 block_dims(256, 1, 1);
        norm_f32<256, do_multiply, do_add><<<blocks_num, block_dims, 32 * sizeof(float2), stream>>>(
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add);
    } else if (!do_multiply && ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        norm_f32<WARP_SIZE, do_multiply, do_add><<<blocks_num, block_dims, 0, stream>>>(
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add);
    } else {
        const dim3 block_dims(1024, 1, 1);
        norm_f32<1024, do_multiply, do_add><<<blocks_num, block_dims, 32 * sizeof(float2), stream>>>(
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, add);
    }
}

static void group_norm_f32_cuda(
        const float * x, float * dst, const int num_groups, const float eps, const int group_size, const int ne_elements, cudaStream_t stream) {
    if (group_size < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        group_norm_f32<WARP_SIZE><<<num_groups, block_dims, 0, stream>>>(x, dst, group_size, ne_elements, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        group_norm_f32<1024><<<num_groups, block_dims, block_dims.x > WARP_SIZE ? 2 * 32 * sizeof(float): 0, stream>>>(x, dst, group_size, ne_elements, eps);
    }
}

// ── MT_WIDE_KERNELS two-pass wide rms_norm (2026-09-18) ─────────────────────
//
// The wide_sumsq vectorized-load path above measured NO effect (105 -> 103 ms
// over 1161 launches at the production 1024x5120 shape): it cuts iterations
// per thread (~5 -> ~2, via 128-bit loads) but does NOT change the grid --
// still exactly one block per row (1024 blocks at this shape). The gfx1201
// microbench behind this task is unambiguous that block COUNT, not just
// per-thread iteration count, is what gates throughput here: a kernel
// reading 20 MB with ~8 sequential iterations/thread at 1024 blocks x 256
// threads runs 2.3-2.8x slower on the RX 9070 XT than the R9700, while the
// same bytes at 8192 blocks x 256 threads x ~1 iteration/thread run at
// parity; read-only reproduces the slowdown, write-only does not. So only
// the sum-of-squares READ needs more blocks; the scale+write pass (which the
// microbench says is not the culprit) can stay a plain flat vectorized copy.
//
// Two passes:
//   pass 1 (rms_norm_f32_wide_pass1_sumsq): grid (nrows, RMS_NORM_WIDE_CHUNKS)
//     -- RMS_NORM_WIDE_CHUNKS=8 blocks per row, 256 threads/block, each doing
//     <=2 128-bit loads (chosen so nrows=1024 lands exactly on the
//     microbench's 8192-block/~1-iteration-per-thread sweet spot). Writes one
//     partial sum-of-squares per (row, chunk) into a small ctx-pool scratch
//     buffer (nrows*RMS_NORM_WIDE_CHUNKS floats).
//   pass 2 (rms_norm_f32_wide_pass2_scale): a single flat 1-D grid over every
//     output float4 (grid = total_float4s / 256) -- each thread locates its
//     row, sums that row's RMS_NORM_WIDE_CHUNKS partials (a handful of floats,
//     cheap relative to the 128-bit x load it's about to do anyway),
//     computes rsqrt(mean+eps), and does one 128-bit load + optional
//     column-broadcast mul + one 128-bit store.
//
// Only wired for do_add==false (mul is optional, add is not) -- the report's
// regression is specifically in the fused-mul instantiation
// (rms_norm_f32<1024, ..., /*do_multiply=*/true, /*do_add=*/false>); the
// fused mul+add path is untouched and keeps the original single-pass kernel.
// Dispatch gating (rms_norm_wide_two_pass_eligible, below) requires
// MT_WIDE_KERNELS=1, nchannels==nsamples==1 (keeps pass 2's row/dst indexing
// exact -- see its "dst is always contiguous" note), ncols*nrows >= 1<<20
// (so decode's 1-row shape keeps the old kernel: nothing to widen when a
// single row already gets its own dedicated block), and the same 128-bit
// alignment/divisibility preconditions the existing wide_sumsq flag already
// required (ncols % vec_elems == 0, stride_row % vec_elems == 0, x 16B-aligned).
constexpr int RMS_NORM_WIDE_CHUNKS = 8;

template <typename src_dst_t>
static __global__ void rms_norm_f32_wide_pass1_sumsq(
        const src_dst_t * __restrict__ x, float * __restrict__ partial,
        const int ncols, const int64_t stride_row, const int chunks_per_row) {
    constexpr int block_size = 256;
    constexpr int vec_elems  = 16 / (int) sizeof(src_dst_t);
    const int row   = blockIdx.x;
    const int chunk = blockIdx.y;
    const int tid    = threadIdx.x;

    const src_dst_t * xr = x + (size_t) row * stride_row;
    const int ncols_vec      = ncols / vec_elems;
    const int chunk_vec_size = (ncols_vec + chunks_per_row - 1) / chunks_per_row;
    const int vec_begin      = chunk * chunk_vec_size;
    const int vec_end        = min(vec_begin + chunk_vec_size, ncols_vec);

    float tmp = 0.0f;
    for (int cv = vec_begin + tid; cv < vec_end; cv += block_size) {
        const uint4 raw = *reinterpret_cast<const uint4 *>(xr + (size_t) cv * vec_elems);
        const src_dst_t * xs = reinterpret_cast<const src_dst_t *>(&raw);
        #pragma unroll
        for (int j = 0; j < vec_elems; ++j) {
            const float xi = (float) xs[j];
            tmp += xi * xi;
        }
    }

    extern __shared__ float s_sum_wide[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum_wide);
    if (tid == 0) {
        partial[(size_t) row * chunks_per_row + chunk] = tmp;
    }
}

template <typename src_dst_t, typename mul_t, typename add_t, bool do_multiply, bool do_add = false>
static __global__ void rms_norm_f32_wide_pass2_scale(
        const src_dst_t * __restrict__ x, src_dst_t * __restrict__ dst,
        const mul_t * __restrict__ mul, const add_t * __restrict__ add,
        const float * __restrict__ partial,
        const int ncols, const int nrows, const int64_t stride_row, const int chunks_per_row,
        const float eps, const int64_t mul_stride_row,
        const uint3 mul_ncols_packed, const uint3 mul_nrows_packed,
        const int64_t add_stride_row, const uint3 add_ncols_packed, const uint3 add_nrows_packed) {
    constexpr int vec_elems = 16 / (int) sizeof(src_dst_t);
    const int    ncols_vec  = ncols / vec_elems;
    const size_t total_vec  = (size_t) nrows * (size_t) ncols_vec;

    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total_vec;
         i += (size_t) gridDim.x * blockDim.x) {
        const int row = (int) (i / ncols_vec);
        const int cv  = (int) (i % ncols_vec);

        // A handful of floats (RMS_NORM_WIDE_CHUNKS, typically 8) -- cheap
        // next to the 128-bit x load below, and L2-resident after pass 1.
        float sumsq = 0.0f;
        const float * prow = partial + (size_t) row * chunks_per_row;
        #pragma unroll 8
        for (int c = 0; c < chunks_per_row; ++c) {
            sumsq += prow[c];
        }
        const float mean  = sumsq / ncols;
        const float scale = rsqrtf(mean + eps);

        const src_dst_t * xr  = x + (size_t) row * stride_row;
        const uint4       raw = *reinterpret_cast<const uint4 *>(xr + (size_t) cv * vec_elems);
        const src_dst_t * xs  = reinterpret_cast<const src_dst_t *>(&raw);

        uint4       out;
        src_dst_t * outs = reinterpret_cast<src_dst_t *>(&out);

        const mul_t * mul_row_ptr = nullptr;
        if constexpr (do_multiply) {
            const uint32_t mul_row = fastmodulo((uint32_t) row, mul_nrows_packed);
            mul_row_ptr = mul + (size_t) mul_row * mul_stride_row;
        }
        const add_t * add_row_ptr = nullptr;
        if constexpr (do_add) {
            const uint32_t add_row = fastmodulo((uint32_t) row, add_nrows_packed);
            add_row_ptr = add + (size_t) add_row * add_stride_row;
        }

        #pragma unroll
        for (int j = 0; j < vec_elems; ++j) {
            float v = scale * (float) xs[j];
            const int col = cv * vec_elems + j;
            if constexpr (do_multiply) {
                const uint32_t mul_col = fastmodulo((uint32_t) col, mul_ncols_packed);
                v *= (float) mul_row_ptr[mul_col];
            }
            if constexpr (do_add) {
                const uint32_t add_col = fastmodulo((uint32_t) col, add_ncols_packed);
                v += (float) add_row_ptr[add_col];
            }
            outs[j] = (src_dst_t) v;
        }

        // dst is always laid out contiguous-per-row here (see the callers'
        // "((sample*nchannels + channel)*nrows + row)*ncols" offset in the
        // single-pass kernel above, which -- with the nchannels==nsamples==1
        // gate this path requires -- reduces to exactly row*ncols).
        src_dst_t * dstr = dst + (size_t) row * ncols;
        *reinterpret_cast<uint4 *>(dstr + (size_t) cv * vec_elems) = out;
    }
}

// Gate for the two-pass path: everything that must hold for pass 1/2's
// addressing and alignment assumptions above to be valid.
template <typename src_dst_t>
static bool rms_norm_wide_two_pass_eligible(
        const int ncols, const int64_t nrows, const int64_t nchannels, const int64_t nsamples,
        const int64_t stride_row, const void * x_ptr) {
    if (!ggml_cuda_mt_wide_kernels_enabled()) {
        return false;
    }
    if (nchannels != 1 || nsamples != 1) {
        return false;
    }
    // Decode (nrows 1-8) keeps the single-pass kernel. Prefill at SPLIT=2 is
    // 1024 rows; the 1M-element gate used to exclude 1024x256 head RMS
    // (262k elements) which is exactly the 9070 1024-block occupancy floor.
    if (nrows < 256 || ncols < 128) {
        return false;
    }
    constexpr int vec_elems = 16 / (int) sizeof(src_dst_t);
    if (vec_elems <= 1) {
        return false;
    }
    if ((ncols % vec_elems) != 0 || (stride_row % vec_elems) != 0) {
        return false;
    }
    if ((((uintptr_t) x_ptr) % 16) != 0) {
        return false;
    }
    return true;
}

template <typename src_dst_t, typename mul_t, typename add_t, bool do_multiply, bool do_add = false>
static void rms_norm_f32_wide_dispatch(
        ggml_backend_cuda_context & ctx,
        const src_dst_t * x, src_dst_t * dst, const mul_t * mul, const add_t * add,
        const int ncols, const int nrows, const int64_t stride_row,
        const int64_t mul_stride_row, const uint3 mul_ncols_packed, const uint3 mul_nrows_packed,
        const int64_t add_stride_row, const uint3 add_ncols_packed, const uint3 add_nrows_packed,
        const float eps, cudaStream_t stream) {
    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    constexpr int chunks_per_row = RMS_NORM_WIDE_CHUNKS;
    constexpr int pass1_block    = 256;
    constexpr int pass2_block    = 256;
    constexpr int vec_elems      = 16 / (int) sizeof(src_dst_t);

    ggml_cuda_pool_alloc<float> partial(ctx.pool(), (size_t) nrows * (size_t) chunks_per_row);

    const dim3 grid1(nrows, chunks_per_row, 1);
    rms_norm_f32_wide_pass1_sumsq<src_dst_t><<<grid1, pass1_block, 32 * sizeof(float), stream>>>(
        x, partial.get(), ncols, stride_row, chunks_per_row);

    const size_t total_vec = (size_t) nrows * (size_t) (ncols / vec_elems);
    const size_t grid2_sz  = (total_vec + pass2_block - 1) / pass2_block;
    // 9070 quiet-link: <~1024 blocks sit on an ~80 us floor; 4096 reaches
    // R9700 parity on the same bytes (mall.hip). Idle extra blocks are cheap
    // here (no fat LDS).
    int grid2 = (int) (grid2_sz > (size_t) INT32_MAX ? (size_t) INT32_MAX : grid2_sz);
    if (nrows >= 256 && grid2 < 4096) {
        grid2 = 4096;
    }

    rms_norm_f32_wide_pass2_scale<src_dst_t, mul_t, add_t, do_multiply, do_add><<<grid2, pass2_block, 0, stream>>>(
        x, dst, mul, add, partial.get(), ncols, nrows, stride_row, chunks_per_row, eps,
        mul_stride_row, mul_ncols_packed, mul_nrows_packed,
        add_stride_row, add_ncols_packed, add_nrows_packed);
}


#define RMS_NORM_LAUNCH(BLOCK_SIZE, VPT, VEC) \
    do { \
        const dim3 block_dims(BLOCK_SIZE, 1, 1); \
        const ggml_cuda_kernel_launch_params launch_params{ blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float) : 0, stream }; \
        ggml_cuda_kernel_launch(rms_norm_f32<T, BLOCK_SIZE, VPT, VEC, do_multiply, do_add, do_scale, T_add>, launch_params, \
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, \
            mul, mul_stride_row, mul_stride_channel, mul_stride_sample, \
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, \
            add, add_stride_row, add_stride_channel, add_stride_sample, \
            add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, scale_out); \
    } while (0)

template <bool do_multiply, bool do_add, bool do_scale, typename T_add = float, typename T>
static void rms_norm_f32_dispatch(
        ggml_backend_cuda_context & ctx,
        const dim3     blocks_num,
        const ggml_tensor * x_t,   T * dst,       const int ncols, const int nchannels, const int nsamples,
        const int64_t  stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps,
        const ggml_tensor * mul_t, const int64_t mul_stride_row, const int64_t mul_stride_channel, const int64_t mul_stride_sample,
        const uint3    mul_ncols_packed, const uint3 mul_nrows_packed, const uint3 mul_nchannels_packed, const uint3 mul_nsamples_packed,
        const ggml_tensor * add_t, const int64_t add_stride_row, const int64_t add_stride_channel, const int64_t add_stride_sample,
        const uint3    add_ncols_packed, const uint3 add_nrows_packed, const uint3 add_nchannels_packed, const uint3 add_nsamples_packed,
        cudaStream_t   stream, const float scale_out = 1.0f) {
    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_scale || !do_multiply, "fusing scale is not supported with multiplying");

    const T     * x   = (const T *) x_t->data;
    const float * mul = mul_t ? (const float *) mul_t->data : nullptr;
    const T_add * add = add_t ? (const T_add *) add_t->data : nullptr;

    // fork (MT_WIDE_KERNELS, gfx1201): at prefill row counts one block per row leaves the GPU under-occupied.
    // Two-pass wide path: RMS_NORM_WIDE_CHUNKS blocks per row for the sum of squares, then a flat scale pass.
    if constexpr (!do_scale) {
        if (rms_norm_wide_two_pass_eligible<T>(ncols, blocks_num.x, nchannels, nsamples, stride_row, x)) {
            rms_norm_f32_wide_dispatch<T, float, T_add, do_multiply, do_add>(
                ctx, x, dst, mul, add, ncols, (int) blocks_num.x, stride_row,
                mul_stride_row, mul_ncols_packed, mul_nrows_packed,
                add_stride_row, add_ncols_packed, add_nrows_packed,
                eps, stream);
            return;
        }
    }

    // dst is written at row * ncols, i.e. always at a multiple of ncols, so only its base needs checking here
    bool vec = ncols % 4 == 0 && ncols > 0 && ((uintptr_t) dst % (4*sizeof(T))) == 0;
    vec = vec && ggml_cuda_is_aligned(x_t, 4*sizeof(T));
    if constexpr (do_multiply) {
        vec = vec && mul_ncols_packed.z == (uint32_t) ncols
            && ggml_cuda_is_aligned(mul_t, 16);
    }
    if constexpr (do_add) {
        vec = vec && add_ncols_packed.z == (uint32_t) ncols
            && ggml_cuda_is_aligned(add_t, 4*sizeof(T_add));
    }

    const int n4 = ncols / 4;
    if (vec) {
        if (n4 <= 32) {
            RMS_NORM_LAUNCH(32,   1, true);
        } else if (n4 <= 128) {
            RMS_NORM_LAUNCH(128,  1, true);
        } else if (n4 <= 256) {
            RMS_NORM_LAUNCH(256,  1, true);
        } else if (n4 <= 512) {
            RMS_NORM_LAUNCH(512,  1, true);
        } else if (n4 <= 1024) {
            RMS_NORM_LAUNCH(1024, 1, true);
        } else if (n4 <= 4096) {
            RMS_NORM_LAUNCH(1024, 4, true);
        } else {
            RMS_NORM_LAUNCH(1024, 1, false);
        }
    } else if (ncols < 1024) {
        RMS_NORM_LAUNCH(256,  1, false);
    } else {
        RMS_NORM_LAUNCH(1024, 1, false);
    }
}
#undef RMS_NORM_LAUNCH

template <bool do_scale = false, typename T>
static void rms_norm_f32_cuda(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * x_t, T * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream,
        const float scale_out = 1.0f) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    rms_norm_f32_dispatch</*do_multiply*/false, /*do_add*/false, do_scale>(
        ctx, blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        stream, scale_out);
}

template <typename T>
static void rms_norm_mul_f32_cuda(ggml_backend_cuda_context & ctx,
                                  const ggml_tensor * x_t,
                                  const ggml_tensor * mul_t,
                                  const ggml_tensor * add_t,
                                  T                 * dst,
                                  const int      ncols,
                                  const int      nrows,
                                  const int      nchannels,
                                  const int      nsamples,
                                  const int64_t  stride_row,
                                  const int64_t  stride_channel,
                                  const int64_t  stride_sample,
                                  const int64_t  mul_stride_row,
                                  const int64_t  mul_stride_channel,
                                  const int64_t  mul_stride_sample,
                                  const uint32_t mul_ncols,
                                  const uint32_t mul_nrows,
                                  const uint32_t mul_nchannels,
                                  const uint32_t mul_nsamples,
                                  const int64_t  add_stride_row,
                                  const int64_t  add_stride_channel,
                                  const int64_t  add_stride_sample,
                                  const uint32_t add_ncols,
                                  const uint32_t add_nrows,
                                  const uint32_t add_nchannels,
                                  const uint32_t add_nsamples,
                                  const float    eps,
                                  cudaStream_t   stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (mul_t == nullptr) {
        rms_norm_f32_cuda(ctx, x_t, dst, ncols, nrows, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, stream);
        return;
    }
    const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
    const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
    const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
    const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);
    const uint3 zero_packed          = make_uint3(0, 0, 0);

    if (add_t == nullptr) {
        rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/false, /*do_scale*/false>(
            ctx, blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
            mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
            mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
            nullptr, 0, 0, 0, zero_packed, zero_packed, zero_packed, zero_packed, stream);
    } else {
        const uint3 add_ncols_packed     = init_fastdiv_values(add_ncols);
        const uint3 add_nrows_packed     = init_fastdiv_values(add_nrows);
        const uint3 add_nchannels_packed = init_fastdiv_values(add_nchannels);
        const uint3 add_nsamples_packed  = init_fastdiv_values(add_nsamples);
        // the add operand is F32 or has the type of x (e.g. a BF16 residual)
        if (add_t->type == GGML_TYPE_F32) {
            rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/true, /*do_scale*/false, float>(
                ctx, blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
                mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                add_t, add_stride_row, add_stride_channel, add_stride_sample,
                add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, stream);
        } else {
            rms_norm_f32_dispatch</*do_multiply*/true, /*do_add*/true, /*do_scale*/false, T>(
                ctx, blocks_num, x_t, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
                mul_t, mul_stride_row, mul_stride_channel, mul_stride_sample,
                mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                add_t, add_stride_row, add_stride_channel, add_stride_sample,
                add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed, stream);
        }
    }
}

// calls launch with the data of dst as float * or nv_bfloat16 *, the output types of the RMS_NORM kernels
template <typename F>
static void rms_norm_launch_typed(ggml_tensor * dst, const F & launch) {
    if (dst->type == GGML_TYPE_BF16) {
        launch((nv_bfloat16 *) dst->data);
    } else {
        launch((float *) dst->data);
    }
}

static void rms_norm_back_f32_cuda(const float * grad, const float * xf, float * dst, const int ncols, const int nrows, const float eps, cudaStream_t stream) {
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        rms_norm_back_f32<WARP_SIZE><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        rms_norm_back_f32<1024><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    }
}

static void l2_norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<WARP_SIZE>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<1024>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    }
}

template <bool has_w, bool has_f>
static void l2_clip_f32_cuda(
        const float * x, const float * w, const float * f, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const int64_t w_stride_row, const int64_t w_stride_channel, const int64_t w_stride_sample,
        const int64_t f_stride_channel, const int64_t f_stride_sample, const float eps, const float scale, const float bias, cudaStream_t stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const ggml_cuda_kernel_launch_params params(blocks_num, dim3(WARP_SIZE, 1, 1), 0, stream);
        ggml_cuda_kernel_launch(l2_clip_f32<WARP_SIZE, has_w, has_f>, params, x, w, f, dst, ncols, nchannels, nsamples,
                stride_row, stride_channel, stride_sample, w_stride_row, w_stride_channel, w_stride_sample,
                f_stride_channel, f_stride_sample, eps, scale, bias);
    } else {
        const ggml_cuda_kernel_launch_params params(blocks_num, dim3(1024, 1, 1), 32 * sizeof(float), stream);
        ggml_cuda_kernel_launch(l2_clip_f32<1024, has_w, has_f>, params, x, w, f, dst, ncols, nchannels, nsamples,
                stride_row, stride_channel, stride_sample, w_stride_row, w_stride_channel, w_stride_sample,
                f_stride_channel, f_stride_sample, eps, scale, bias);
    }
}

void ggml_cuda_op_l2_clip(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w, const ggml_tensor * l2_norm,
        const ggml_tensor * scale, const ggml_tensor * f, ggml_tensor * dst) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_are_same_shape(x, dst));

    GGML_TENSOR_LOCALS(int64_t, ne0, x, ne);
    GGML_TENSOR_LOCALS(size_t,  nb0, x, nb);

    // broadcast dimensions of w and f have a stride of 0
    auto bcast_stride = [](const ggml_tensor * t, int dim) -> int64_t {
        return t->ne[dim] == 1 ? 0 : (int64_t) (t->nb[dim]/sizeof(float));
    };

    const int64_t ws1 = w ? bcast_stride(w, 1) : 0;
    const int64_t ws2 = w ? bcast_stride(w, 2) : 0;
    const int64_t ws3 = w ? bcast_stride(w, 3) : 0;
    const int64_t fs2 = f ? bcast_stride(f, 2) : 0;
    const int64_t fs3 = f ? bcast_stride(f, 3) : 0;

    const float * x_d = (const float *) x->data;
    const float * w_d = w ? (const float *) w->data : nullptr;
    const float * f_d = f ? (const float *) f->data : nullptr;
    float       * d_d = (float *) dst->data;

    const float eps = ggml_get_op_params_f32(l2_norm, 0);
    const float s   = ggml_get_op_params_f32(scale, 0);
    const float b   = ggml_get_op_params_f32(scale, 1);

    const int64_t s01 = nb01/sizeof(float);
    const int64_t s02 = nb02/sizeof(float);
    const int64_t s03 = nb03/sizeof(float);

    cudaStream_t stream = ctx.stream();

    if (w && f) {
        l2_clip_f32_cuda<true,  true >(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else if (w) {
        l2_clip_f32_cuda<true,  false>(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else if (f) {
        l2_clip_f32_cuda<false, true >(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    } else {
        l2_clip_f32_cuda<false, false>(x_d, w_d, f_d, d_d, ne00, ne01, ne02, ne03, s01, s02, s03, ws1, ws2, ws3, fs2, fs3, eps, s, b, stream);
    }
}

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul, ggml_tensor * add) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float *             dst_d  = (float *) (add ? add : mul ? mul : dst)->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    if (mul) {
        const ggml_tensor * weight   = mul->src[0] == dst ? mul->src[1] : mul->src[0];
        const float *       weight_d = (const float *) weight->data;
        if (add) {
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            norm_f32_cuda<true, true>(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, weight_d,
                                      (const float *) bias->data);
        } else {
            norm_f32_cuda<true, false>(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, weight_d);
        }
    } else {
        norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
    }
}

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    int num_groups = dst->op_params[0];

    float eps;
    memcpy(&eps, dst->op_params + 1, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    int group_size = src0->ne[0] * src0->ne[1] * ((src0->ne[2] + num_groups - 1) / num_groups);
    group_norm_f32_cuda(src0_d, dst_d, num_groups * src0->ne[3], eps, group_size, ggml_nelements(src0), stream);
}

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16);
    GGML_ASSERT( dst->type == src0->type);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_launch_typed(dst, [&](auto * dst_d) {
        rms_norm_f32_cuda(ctx, src0, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
    });
}

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor) {
    const ggml_tensor * src0   = dst->src[0];
    float *             dst_d  = (float *) scale_tensor->data;
    cudaStream_t        stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(scale_tensor->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    float scale;
    memcpy(&scale, (const float *) scale_tensor->op_params + 0, sizeof(float));

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_f32_cuda<true>(ctx, src0, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, scale);
}

// ── warp-per-row rms_norm for small rows (2026-09-20) ────────────────────────
//
// The generic rms_norm_f32<256> kernel gives every row its own 256-thread block
// regardless of row length. For the per-head norms this model runs at
// [128 x 16 heads x n_tokens] (GDN q/k L2-normalize) and [256 x 24 x n_tokens]
// (attention q norm) that is 32k-49k blocks with half or more of every block
// idle, measured 135 us / 230 us per launch at ubatch 2048 for ~17-50 MB of
// traffic (~125 GB/s). One warp per row, 8 rows per block, one float4 per lane
// per 128 columns: same math ((rsqrt*x) * w * post_scale, same expression
// order as rms_norm_f32), only the sum-of-squares reduction order differs
// (warp shuffle over 4-element partials instead of a 256-thread block reduce),
// so results are within rms_norm's own tolerance, not bit-identical to the
// wide-block kernel. Requires nb0 == 4 and 16-byte aligned rows.
template <int NCOLS, bool HAS_W>
static __global__ void rms_norm_rows_f32(
        const float * __restrict__ x, float * __restrict__ dst, const float * __restrict__ w,
        const int64_t ne01, const int64_t ne02, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t nrows_total, const float eps, const float post_scale) { XGATE_SCOPE_NOINV();  // GGML_HIP_XGATE
    constexpr int PER = NCOLS / WARP_SIZE;   // floats per lane
    static_assert(PER % 4 == 0, "NCOLS must be a multiple of 4*WARP_SIZE");
    const int     lane = threadIdx.x;
    const int64_t row  = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= nrows_total) {
        return;
    }
    const int64_t i1 = row % ne01;
    const int64_t t  = row / ne01;
    const int64_t i2 = t % ne02;
    const int64_t i3 = t / ne02;
    const float * xr = x + i3 * s03 + i2 * s02 + i1 * s01;
    float *       dr = dst + row * NCOLS;

    float v[PER];
    float ss = 0.0f;
#pragma unroll
    for (int q = 0; q < PER; q += 4) {
        const float4 t4 = *reinterpret_cast<const float4 *>(xr + (size_t) (q * WARP_SIZE + lane * 4));
        v[q] = t4.x; v[q + 1] = t4.y; v[q + 2] = t4.z; v[q + 3] = t4.w;
        ss += t4.x * t4.x + t4.y * t4.y + t4.z * t4.z + t4.w * t4.w;
    }
    ss = warp_reduce_sum(ss);
    const float scale = rsqrtf(ss / NCOLS + eps);
#pragma unroll
    for (int q = 0; q < PER; q += 4) {
        const int c0 = q * WARP_SIZE + lane * 4;
        float o[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (HAS_W) {
                o[j] = (scale * v[q + j] * w[c0 + j]) * post_scale;
            } else {
                o[j] = (scale * v[q + j]) * post_scale;
            }
        }
        *reinterpret_cast<float4 *>(dr + c0) = make_float4(o[0], o[1], o[2], o[3]);
    }
}

// Returns true if the small-row kernel handled it. `w` (nullable) is a per-column
// weight of exactly ne00 floats (contiguous); anything else declines.
static bool rms_norm_rows_f32_try(
        const ggml_tensor * src0, float * dst, const float * w, float eps, float post_scale, cudaStream_t stream) {
    const int64_t ne00 = src0->ne[0];
    if ((ne00 != 128 && ne00 != 256) || src0->nb[0] != sizeof(float)) {
        return false;
    }
    if ((src0->nb[1] % 16) || (src0->nb[2] % 16) || (src0->nb[3] % 16) || (((uintptr_t) src0->data) % 16)) {
        return false;
    }
    static const bool off = [] { const char * e = std::getenv("MT_RMS_NORM_ROWS"); return e && std::strcmp(e, "0") == 0; }();
    if (off) {
        return false;
    }
    const int64_t nrows_total = src0->ne[1] * src0->ne[2] * src0->ne[3];
    const int64_t s01 = src0->nb[1] / sizeof(float), s02 = src0->nb[2] / sizeof(float), s03 = src0->nb[3] / sizeof(float);
    constexpr int ROWS = 8;
    const dim3 block(WARP_SIZE, ROWS, 1);
    const dim3 grid((unsigned) ((nrows_total + ROWS - 1) / ROWS), 1, 1);
    const float * x = (const float *) src0->data;
    if (ne00 == 128) {
        if (w) rms_norm_rows_f32<128, true ><<<grid, block, 0, stream>>>(x, dst, w, src0->ne[1], src0->ne[2], s01, s02, s03, nrows_total, eps, post_scale);
        else   rms_norm_rows_f32<128, false><<<grid, block, 0, stream>>>(x, dst, w, src0->ne[1], src0->ne[2], s01, s02, s03, nrows_total, eps, post_scale);
    } else {
        if (w) rms_norm_rows_f32<256, true ><<<grid, block, 0, stream>>>(x, dst, w, src0->ne[1], src0->ne[2], s01, s02, s03, nrows_total, eps, post_scale);
        else   rms_norm_rows_f32<256, false><<<grid, block, 0, stream>>>(x, dst, w, src0->ne[1], src0->ne[2], s01, s02, s03, nrows_total, eps, post_scale);
    }
    return true;
}

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float eps = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_src = mul_tensor->src[1];
    } else if(mul_tensor->src[1] == dst) {
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32 || rms_norm_src->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == rms_norm_src->type);
    GGML_ASSERT(mul_tensor->type == rms_norm_src->type);
    GGML_ASSERT(mul_src->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    // small per-head rows with a per-column weight: warp-per-row kernel above
    if (rms_norm_src->type == GGML_TYPE_F32 &&
            mul_src->ne[0] == ne00 && mul_src->ne[1] == 1 && mul_src->ne[2] == 1 && mul_src->ne[3] == 1 &&
            rms_norm_rows_f32_try(rms_norm_src, (float *) mul_tensor->data, (const float *) mul_src->data, eps, 1.0f, stream)) {
        return;
    }

    rms_norm_launch_typed(mul_tensor, [&](auto * dst_d) {
        rms_norm_mul_f32_cuda(ctx, rms_norm_src, mul_src, nullptr, dst_d,
                              ne00, ne01, ne02, ne03,
                              /*s00*/ s01, s02, s03,
                              /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                              mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                              /*add_s00*/ 0, 0, 0,
                              0, 0, 0, 0,
                              eps, stream);
    });
}

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float               eps          = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_src = mul_tensor->src[1];
    } else if (mul_tensor->src[1] == dst) {
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    const ggml_tensor * add_src = nullptr;

    if (add_tensor->src[0] == mul_tensor) {
        add_src = add_tensor->src[1];
    } else if (add_tensor->src[1] == mul_tensor) {
        add_src = add_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32 || rms_norm_src->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == rms_norm_src->type);
    GGML_ASSERT(mul_tensor->type == rms_norm_src->type);
    GGML_ASSERT(add_tensor->type == rms_norm_src->type);
    GGML_ASSERT(mul_src->type == GGML_TYPE_F32);
    GGML_ASSERT(add_src->type == GGML_TYPE_F32 || add_src->type == rms_norm_src->type);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    const size_t ts_add = ggml_type_size(add_src->type);
    GGML_ASSERT(add_src->nb[0] == ts_add);
    const int64_t add_s01 = add_src->nb[1] / ts_add;
    const int64_t add_s02 = add_src->nb[2] / ts_add;
    const int64_t add_s03 = add_src->nb[3] / ts_add;

    const int add_ncols     = add_src->ne[0];
    const int add_nrows     = add_src->ne[1];
    const int add_nchannels = add_src->ne[2];
    const int add_nsamples  = add_src->ne[3];

    rms_norm_launch_typed(add_tensor, [&](auto * dst_d) {
        rms_norm_mul_f32_cuda(ctx, rms_norm_src, mul_src, add_src, dst_d,
                              ne00, ne01, ne02, ne03,
                              /*s00*/ s01, s02, s03,
                              /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                              mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                              /*add_s00*/ add_s01, add_s02, add_s03,
                              add_ncols, add_nrows, add_nchannels, add_nsamples,
                              eps, stream);
    });
}

// RMS_NORM -> SCALE fusion (2026-09-20): the GDN q/k L2-normalize in this
// repo's delta-net models is built as ggml_scale(ggml_rms_norm(x, eps/n), 1/sqrt(n))
// (models.h build_gdn_l2_norm) -- two launches over the same [head_dim x
// n_heads*n_tokens] rows. One launch, bit-identical to the unfused pair: forms
// (rsqrt*x) exactly as the standalone op and then multiplies by the scalar exactly as scale_f32 does.
// F32 only (the caller falls back to two ops when this returns false); small rows go through the
// warp-per-row kernel, everything else through the upstream do_scale kernels.
bool ggml_cuda_op_rms_norm_fused_scale(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor) {
    const ggml_tensor * src0 = dst->src[0];
    float eps = 0.0f;
    memcpy(&eps, dst->op_params, sizeof(float));
    float s = 1.0f, bias = 0.0f;
    memcpy(&s,    (const float *) scale_tensor->op_params + 0, sizeof(float));
    memcpy(&bias, (const float *) scale_tensor->op_params + 1, sizeof(float));
    if (bias != 0.0f || src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || scale_tensor->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->nb[0] != sizeof(float)) {
        return false;
    }
    if (rms_norm_rows_f32_try(src0, (float *) scale_tensor->data, nullptr, eps, s, ctx.stream())) {
        return true;
    }
    ggml_cuda_op_rms_norm_scale_fused(ctx, dst, scale_tensor);
    return true;
}

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * grad  = dst->src[0]; // gradients
    const ggml_tensor * src0f = dst->src[1]; // src0 from forward pass

    const float * grad_d  = (const float *) grad->data;
    const float * src0f_d = (const float *) src0f->data;
    float       * dst_d   = (float       *) dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(grad));

    GGML_ASSERT( grad->type == GGML_TYPE_F32);
    GGML_ASSERT(src0f->type == GGML_TYPE_F32);
    GGML_ASSERT(  dst->type == GGML_TYPE_F32);

    const int64_t ne00 = src0f->ne[0];
    const int64_t nrows = ggml_nrows(src0f);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    rms_norm_back_f32_cuda(grad_d, src0f_d, dst_d, ne00, nrows, eps, stream);
}

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    l2_norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}
