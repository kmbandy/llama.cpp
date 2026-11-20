// ml8-moe-quant.cu -- rotate + per-128 E4M3 quantize (hardware cvt) and rotate + bf16 out.
// Operation order is documented in ml8-moe-quant.cuh.

#include "ml8-moe-quant.cuh"
#include "ml8-moe-route-dev.cuh"
#include <hip/hip_fp16.h>
#include "../allreduce-ml8.cuh"   // ml8_4 wire block + centroids (WP_WORKER_FUSED_DECODE packed x)

namespace ml8moe {

// One block per token row. blockDim.x = B (lane l owns d = k*B + l for k in [0, A)).
// OUT == 0: e4m3 bytes into aq + scales. OUT == 1: bf16 bits (RNE) into out_bf16, no scales.
// The rotation body for block blockIdx.x (one token row). Block-uniform control flow only, so it can
// be called from a kernel whose other blocks run something else (the fused kernel below).
template <typename Tin, int A, int B, int KIND, int OUT>
__device__ __forceinline__ void
ml8q_rot_body(const Tin * __restrict__ x, const float * __restrict__ h_a,
              uint8_t * __restrict__ aq, float * __restrict__ scales,
              uint16_t * __restrict__ out_bf16, float * __restrict__ dbg_rot, float inv_nrm) {
    constexpr int K  = A * B;
    constexpr int G  = K / ML8Q_GROUP;
    constexpr int HN = KIND == ML8Q_ROT_KRON ? A * A : 1;

    __shared__ float s_y[K];
    __shared__ float s_abs[OUT == 0 ? K : 1];
    __shared__ float s_ha[HN];
    __shared__ float s_scale[OUT == 0 ? G : 1];

    const int t = blockIdx.x;
    const int l = threadIdx.x;
    if constexpr (std::is_same<Tin, wire4_x>::value) {
        // Packed ml8_4 wire input: the same dequant as ml8_4_dequantize (centroid * scale, one multiply).
        const uint8_t * base = reinterpret_cast<const uint8_t *>(x);
#pragma unroll
        for (int k = 0; k < A; k++) {
            const size_t   e   = (size_t) t * K + k * B + l;
            const uint8_t * blk = base + (e >> 5) * 18;
            const int      j   = (int) (e & 31);
            const uint16_t hb  = (uint16_t) (blk[0] | (blk[1] << 8));
            const float    d   = ml8_4_scale_to_f32(hb);
            const uint8_t  p   = blk[2 + (j >> 1)];
            s_y[k * B + l] = ML8_4_CENTROIDS[(j & 1) ? (p >> 4) : (p & 0xF)] * d;
        }
    } else {
        const Tin * xr = x + (size_t) t * K;
#pragma unroll
        for (int k = 0; k < A; k++) {
            s_y[k * B + l] = to_f32(xr[k * B + l]);
        }
    }
    if constexpr (KIND == ML8Q_ROT_KRON) {
        for (int idx = l; idx < A * A; idx += B) {
            s_ha[idx] = h_a[idx];
        }
    }
    __syncthreads();

    // NONE is the identity: no FWHT, no normalize.
    if constexpr (KIND != ML8Q_ROT_NONE) {
        // Unnormalized FWHT per slice: lower gets a+b, upper gets partner-self.
        for (int stride = 1; stride < B; stride <<= 1) {
            const int  partner = l ^ stride;
            const bool lower   = (l & stride) == 0;
            float r[A];
#pragma unroll
            for (int k = 0; k < A; k++) {
                const float v = s_y[k * B + l];
                const float p = s_y[k * B + partner];
                r[k] = lower ? __fadd_rn(v, p) : __fadd_rn(p, -v);
            }
            __syncthreads();
#pragma unroll
            for (int k = 0; k < A; k++) {
                s_y[k * B + l] = r[k];
            }
            __syncthreads();
        }
    }

    // Normalize (rotations only), then optional H_a mix (sequential over i, fused).
    float w[A];
#pragma unroll
    for (int k = 0; k < A; k++) {
        w[k] = KIND == ML8Q_ROT_NONE ? s_y[k * B + l] : __fmul_rn(s_y[k * B + l], inv_nrm);
    }
    float y[A];
    if constexpr (KIND == ML8Q_ROT_KRON) {
#pragma unroll
        for (int k = 0; k < A; k++) {
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < A; i++) {
                s = __fmaf_rn(s_ha[i * A + k], w[i], s);
            }
            y[k] = s;
        }
    } else {
#pragma unroll
        for (int k = 0; k < A; k++) {
            y[k] = w[k];
        }
    }

    if (dbg_rot) {
#pragma unroll
        for (int k = 0; k < A; k++) {
            dbg_rot[(size_t) t * K + k * B + l] = y[k];
        }
    }

    if constexpr (OUT == 1) {
        // bf16 RNE via (__bf16) cast: lowered to integer RNE on gfx1201 (no hw bf16 cvt).
#pragma unroll
        for (int k = 0; k < A; k++) {
            out_bf16[(size_t) t * K + k * B + l] = __builtin_bit_cast(uint16_t, (__bf16) y[k]);
        }
        return;
    } else {
#pragma unroll
        for (int k = 0; k < A; k++) {
            s_y[k * B + l]   = y[k];
            s_abs[k * B + l] = fabsf(y[k]);
        }
        __syncthreads();

        // Per-group absmax: tree over offsets 64..1 inside each 128-wide group.
        for (int off = ML8Q_GROUP / 2; off > 0; off >>= 1) {
#pragma unroll
            for (int k = 0; k < A; k++) {
                const int d = k * B + l;
                if ((d & (ML8Q_GROUP - 1)) < off) {
                    s_abs[d] = fmaxf(s_abs[d], s_abs[d + off]);
                }
            }
            __syncthreads();
        }

        if (l < G) {
            const float amax = s_abs[l * ML8Q_GROUP];
            const float s    = amax == 0.0f ? 1.0f : amax / 448.0f;
            s_scale[l]                 = s;
            scales[(size_t) t * G + l] = s;
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < A; k++) {
            const int d = k * B + l;
            aq[(size_t) t * K + d] = fp8_e4m3_hw(s_y[d] / s_scale[d / ML8Q_GROUP]);
        }
    }
}

// ROUTE == false: grid T, one rotation per block. ROUTE == true: grid T + 1; block T runs the small-path
// route sort (route_small_device<B>) and blocks [0, T) rotate. The two halves share no data, and the
// consumers run after this launch, so the fused launch equals the two launches in sequence.
template <typename Tin, int A, int B, int KIND, int OUT, bool ROUTE>
__global__ void __launch_bounds__(B)
ml8q_rot_kernel(const Tin * __restrict__ x, const float * __restrict__ h_a,
                uint8_t * __restrict__ aq, float * __restrict__ scales,
                uint16_t * __restrict__ out_bf16, float * __restrict__ dbg_rot, float inv_nrm,
                ml8_moe::route_small_args ra, int T) {
    if constexpr (ROUTE) {
        if (blockIdx.x == (unsigned) T) {
            ml8_moe::dev::route_small_device<B>(ra);
            return;
        }
    }
    ml8q_rot_body<Tin, A, B, KIND, OUT>(x, h_a, aq, scales, out_bf16, dbg_rot, inv_nrm);
}

template <typename Tin, int B, int KIND, int OUT, bool ROUTE>
static hipError_t launch_shape(const Tin * x, const float * h_a, uint8_t * aq, float * scales,
                               uint16_t * out_bf16, float * dbg_rot, int T, float inv_nrm,
                               const ml8_moe::route_small_args * ra, hipStream_t stream) {
    const ml8_moe::route_small_args rr = ra ? *ra : ml8_moe::route_small_args{};
    const unsigned grid = (unsigned) T + (ROUTE ? 1u : 0u);
    ml8q_rot_kernel<Tin, ML8Q_A, B, KIND, OUT, ROUTE><<<dim3(grid), dim3(B), 0, stream>>>(
        x, h_a, aq, scales, out_bf16, dbg_rot, inv_nrm, rr, T);
    return hipGetLastError();
}

template <typename Tin, int OUT>
static hipError_t dispatch(const Tin * x, const float * h_a, uint8_t * aq, float * scales,
                           uint16_t * out_bf16, float * dbg_rot, int T, int a, int b,
                           ml8q_rot_kind kind, const ml8_moe::route_small_args * ra,
                           hipStream_t stream) {
    if (T <= 0) {
        return hipSuccess;
    }
    if (!x || a != ML8Q_A) {
        return hipErrorInvalidValue;
    }
    if (OUT == 0 ? (!aq || !scales) : !out_bf16) {
        return hipErrorInvalidValue;
    }
    if (kind == ML8Q_ROT_KRON && !h_a) {
        return hipErrorInvalidValue;
    }
    if (ra) {
        // Fused route sort: only the x shape, and only the small path.
        if (b != ML8Q_B_X || ra->S < 1 || ra->S > ml8_moe::kRouteSmallSlots || ra->n_as < 1 ||
            ra->n_as > ml8_moe::kRouteMaxExperts) {
            return hipErrorInvalidValue;
        }
    }
    const float nrm = inv_norm(b);
#define ML8Q_CASE(BB, KK)                                                                       \
    if (b == BB && kind == KK) {                                                                \
        if (ra) {                                                                               \
            return launch_shape<Tin, BB, KK, OUT, true>(x, h_a, aq, scales, out_bf16, dbg_rot, T, \
                                                        nrm, ra, stream);                       \
        }                                                                                       \
        return launch_shape<Tin, BB, KK, OUT, false>(x, h_a, aq, scales, out_bf16, dbg_rot, T,   \
                                                     nrm, nullptr, stream);                     \
    }
    ML8Q_CASE(ML8Q_B_X, ML8Q_ROT_NONE)
    ML8Q_CASE(ML8Q_B_X, ML8Q_ROT_KRON)
    ML8Q_CASE(ML8Q_B_X, ML8Q_ROT_BLOCK_HADAMARD)
    ML8Q_CASE(ML8Q_B_H, ML8Q_ROT_NONE)
    ML8Q_CASE(ML8Q_B_H, ML8Q_ROT_KRON)
    ML8Q_CASE(ML8Q_B_H, ML8Q_ROT_BLOCK_HADAMARD)
#undef ML8Q_CASE
    return hipErrorInvalidValue;
}

hipError_t rot_quant_launch(const float * x, const float * h_a, uint8_t * aq, float * scales,
                            float * dbg_rot, int T, int a, int b, ml8q_rot_kind kind,
                            hipStream_t stream) {
    return dispatch<float, 0>(x, h_a, aq, scales, nullptr, dbg_rot, T, a, b, kind, nullptr, stream);
}

hipError_t rot_quant_launch(const uint16_t * x, const float * h_a, uint8_t * aq, float * scales,
                            float * dbg_rot, int T, int a, int b, ml8q_rot_kind kind,
                            hipStream_t stream) {
    return dispatch<uint16_t, 0>(x, h_a, aq, scales, nullptr, dbg_rot, T, a, b, kind, nullptr, stream);
}

hipError_t rot_bf16_launch(const float * x, const float * h_a, uint16_t * out_bf16, float * dbg_rot,
                           int T, int a, int b, ml8q_rot_kind kind, hipStream_t stream) {
    return dispatch<float, 1>(x, h_a, nullptr, nullptr, out_bf16, dbg_rot, T, a, b, kind, nullptr, stream);
}

hipError_t rot_bf16_launch(const uint16_t * x, const float * h_a, uint16_t * out_bf16,
                           float * dbg_rot, int T, int a, int b, ml8q_rot_kind kind,
                           hipStream_t stream) {
    return dispatch<uint16_t, 1>(x, h_a, nullptr, nullptr, out_bf16, dbg_rot, T, a, b, kind, nullptr, stream);
}

hipError_t rot_quant_x(const float * x, const float * h_a, uint8_t * aq, float * scales,
                       float * dbg_rot, int T, ml8q_rot_kind kind, hipStream_t stream) {
    return dispatch<float, 0>(x, h_a, aq, scales, nullptr, dbg_rot, T, ML8Q_A, ML8Q_B_X, kind, nullptr, stream);
}

hipError_t rot_quant_x(const uint16_t * x, const float * h_a, uint8_t * aq, float * scales,
                       float * dbg_rot, int T, ml8q_rot_kind kind, hipStream_t stream) {
    return dispatch<uint16_t, 0>(x, h_a, aq, scales, nullptr, dbg_rot, T, ML8Q_A, ML8Q_B_X, kind, nullptr, stream);
}

hipError_t rot_quant_h(const uint16_t * x, const float * h_a, uint8_t * aq, float * scales,
                       float * dbg_rot, int S, ml8q_rot_kind kind, hipStream_t stream) {
    return dispatch<uint16_t, 0>(x, h_a, aq, scales, nullptr, dbg_rot, S, ML8Q_A, ML8Q_B_H, kind, nullptr, stream);
}

hipError_t rot_bf16_x(const float * x, const float * h_a, uint16_t * out_bf16, float * dbg_rot, int T,
                      ml8q_rot_kind kind, hipStream_t stream) {
    return dispatch<float, 1>(x, h_a, nullptr, nullptr, out_bf16, dbg_rot, T, ML8Q_A, ML8Q_B_X, kind, nullptr,
                              stream);
}

hipError_t rot_bf16_x(const uint16_t * x, const float * h_a, uint16_t * out_bf16, float * dbg_rot, int T,
                      ml8q_rot_kind kind, hipStream_t stream) {
    return dispatch<uint16_t, 1>(x, h_a, nullptr, nullptr, out_bf16, dbg_rot, T, ML8Q_A, ML8Q_B_X, kind, nullptr,
                                 stream);
}

hipError_t rot_bf16_h(const uint16_t * x, const float * h_a, uint16_t * out_bf16, float * dbg_rot, int S,
                      ml8q_rot_kind kind, hipStream_t stream) {
    return dispatch<uint16_t, 1>(x, h_a, nullptr, nullptr, out_bf16, dbg_rot, S, ML8Q_A, ML8Q_B_H, kind, nullptr,
                                 stream);
}

// Fused launches: the small-path route sort (S <= 1024, see ml8-moe-route-dev.cuh) in the same kernel
// as the x rotation. One launch instead of two. T >= 1 is required (the sort runs in block T).
hipError_t rot_bf16_x_route(const float * x, const float * h_a, uint16_t * out_bf16, int T,
                            ml8q_rot_kind kind, const ml8_moe::route_small_args & r, hipStream_t stream) {
    if (T < 1) return hipErrorInvalidValue;
    return dispatch<float, 1>(x, h_a, nullptr, nullptr, out_bf16, nullptr, T, ML8Q_A, ML8Q_B_X, kind, &r,
                              stream);
}

hipError_t rot_bf16_x_route(const uint16_t * x, const float * h_a, uint16_t * out_bf16, int T,
                            ml8q_rot_kind kind, const ml8_moe::route_small_args & r, hipStream_t stream) {
    if (T < 1) return hipErrorInvalidValue;
    return dispatch<uint16_t, 1>(x, h_a, nullptr, nullptr, out_bf16, nullptr, T, ML8Q_A, ML8Q_B_X, kind,
                                 &r, stream);
}

hipError_t rot_quant_x_route(const float * x, const float * h_a, uint8_t * aq, float * scales, int T,
                             ml8q_rot_kind kind, const ml8_moe::route_small_args & r, hipStream_t stream) {
    if (T < 1) return hipErrorInvalidValue;
    return dispatch<float, 0>(x, h_a, aq, scales, nullptr, nullptr, T, ML8Q_A, ML8Q_B_X, kind, &r, stream);
}

hipError_t rot_quant_x_route(const uint16_t * x, const float * h_a, uint8_t * aq, float * scales, int T,
                             ml8q_rot_kind kind, const ml8_moe::route_small_args & r, hipStream_t stream) {
    if (T < 1) return hipErrorInvalidValue;
    return dispatch<uint16_t, 0>(x, h_a, aq, scales, nullptr, nullptr, T, ML8Q_A, ML8Q_B_X, kind, &r,
                                 stream);
}

hipError_t rot_bf16_x_route_w4(const wire4_x * x, const float * h_a, uint16_t * out_bf16, int T,
                               ml8q_rot_kind kind, const ml8_moe::route_small_args & r, hipStream_t stream) {
    if (T < 1) return hipErrorInvalidValue;
    return dispatch<wire4_x, 1>(x, h_a, nullptr, nullptr, out_bf16, nullptr, T, ML8Q_A, ML8Q_B_X, kind, &r,
                                stream);
}

hipError_t rot_quant_x_route_w4(const wire4_x * x, const float * h_a, uint8_t * aq, float * scales, int T,
                                ml8q_rot_kind kind, const ml8_moe::route_small_args & r, hipStream_t stream) {
    if (T < 1) return hipErrorInvalidValue;
    return dispatch<wire4_x, 0>(x, h_a, aq, scales, nullptr, nullptr, T, ML8Q_A, ML8Q_B_X, kind, &r, stream);
}

}  // namespace ml8moe
