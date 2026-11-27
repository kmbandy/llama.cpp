// ik-wire-emu.cu -- in-place wire-codec round trip for the prefill quality emulator (IKF_WIRE_EMU).
//
// Each 32-element block of a [rows][len] float view is quantized and dequantized with the wire codec, as the
// tensor would be if it crossed a link. Codecs: ml8_4 / ml8_6 / ml8_8 (allreduce-ml8.cuh), q8_0 (allreduce.cu math).

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

#include "../allreduce-ml8.cuh"

enum ikf_wire_codec_id { IKF_WIRE_ID_NONE = 0, IKF_WIRE_ID_ML8_4, IKF_WIRE_ID_ML8_6, IKF_WIRE_ID_ML8_8, IKF_WIRE_ID_Q8_0,
                         IKF_WIRE_ID_BF16, IKF_WIRE_ID_FP16, IKF_WIRE_ID_ML16_12 };

// q8_0 round trip, same arithmetic as ggml_cuda_ar_codec_pack_q8_0 / unpack: scale d = amax / 127 (stored fp16)
static __device__ __forceinline__ void ik_wire_q8_0_rt(float * v) {
    float amax = 0.0f;
    for (int j = 0; j < QK_ML8_WIRE; ++j) {
        amax = fmaxf(amax, fabsf(v[j]));
    }
    const float d  = amax / ((1 << 7) - 1);
    const float id = d ? 1.0f / d : 0.0f;
    const float dh = __half2float(__float2half(d));
    for (int j = 0; j < QK_ML8_WIRE; ++j) {
        v[j] = roundf(v[j] * id) * dh;
    }
}

// ml16_12 round trip (matches ik-wire.cuh): scale s = fp16(amax) rounded toward +inf, d = float(s) / 2047,
// q = clamp(round(v * (1 / d)), -2047, 2047), dequant q * d
static __device__ __forceinline__ void ik_wire_ml16_12_rt(float * v) {
    float amax = 0.0f;
    for (int j = 0; j < QK_ML8_WIRE; ++j) {
        amax = fmaxf(amax, fabsf(v[j]));
    }
    __half hs = __float2half(amax);
    if (__half2float(hs) < amax) {
        hs = __ushort_as_half((unsigned short) (__half_as_ushort(hs) + 1));
    }
    const float d  = __half2float(hs) / 2047.0f;
    const float id = d ? 1.0f / d : 0.0f;
    for (int j = 0; j < QK_ML8_WIRE; ++j) {
        v[j] = fminf(fmaxf(roundf(v[j] * id), -2047.0f), 2047.0f) * d;
    }
}

// one thread per 32-element block: g = row * nb + kb
static __global__ void __launch_bounds__(256)
ikf_wire_rt_k(float * __restrict__ x, int64_t stride, int nb, int total, int codec) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    const int r = g / nb, kb = g - r * nb;
    float * p = x + (int64_t) r * stride + (int64_t) kb * QK_ML8_WIRE;
    float v[QK_ML8_WIRE];
    for (int j = 0; j < QK_ML8_WIRE; ++j) {
        v[j] = p[j];
    }
    switch (codec) {
        case IKF_WIRE_ID_ML8_4: {
            block_ml8_4_wire b;
            ml8_4_quantize(v, &b);
            ml8_4_dequantize(&b, v);
            break;
        }
        case IKF_WIRE_ID_ML8_6: {
            block_ml8_6_wire b;
            ml8_6_quantize(v, &b);
            ml8_6_dequantize(&b, v);
            break;
        }
        case IKF_WIRE_ID_ML8_8: {
            block_ml8_8_wire b;
            ml8_8_quantize(v, &b);
            ml8_8_dequantize(&b, v);
            break;
        }
        case IKF_WIRE_ID_Q8_0:
            ik_wire_q8_0_rt(v);
            break;
        case IKF_WIRE_ID_ML16_12:
            ik_wire_ml16_12_rt(v);
            break;
        default:
            break;
    }
    for (int j = 0; j < QK_ML8_WIRE; ++j) {
        p[j] = v[j];
    }
}

// bf16 round to nearest even (NaN kept)
static __device__ __forceinline__ float ik_wire_bf16_rt(float x) {
    if (isnan(x)) return x;
    uint32_t u = __float_as_uint(x);
    u += 0x7fffu + ((u >> 16) & 1u);
    return __uint_as_float(u & 0xffff0000u);
}

// one thread per element: g = row * len + c
static __global__ void __launch_bounds__(256)
ikf_wire_rt16_k(float * __restrict__ x, int64_t stride, int len, int total, int codec) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= total) return;
    const int64_t r = g / len;
    const int c = g - (int) r * len;
    float * p = x + r * stride + c;
    const float v = *p;
    *p = codec == IKF_WIRE_ID_BF16 ? ik_wire_bf16_rt(v) : __half2float(__float2half(v));   // fp16: RNE, overflow to inf
}

// in-place round trip of rows [rows][len] (row stride `stride` floats) through codec `codec`.
// ml8 / q8_0 / ml16_12 need len % 32 == 0; bf16 / fp16 take any len.
extern "C" bool ikf_wire_roundtrip(float * x, int rows, int64_t stride, int len, int codec, void * stream) {
    if (!x || rows <= 0 || len <= 0 || stride < len) return false;
    if (codec < IKF_WIRE_ID_ML8_4 || codec > IKF_WIRE_ID_ML16_12) return false;
    const int block = 256;
    if (codec == IKF_WIRE_ID_BF16 || codec == IKF_WIRE_ID_FP16) {
        const int total = rows * len;
        hipLaunchKernelGGL(ikf_wire_rt16_k, dim3((total + block - 1) / block), dim3(block), 0, (hipStream_t) stream,
                           x, stride, len, total, codec);
        return hipGetLastError() == hipSuccess;
    }
    if (len % QK_ML8_WIRE != 0) return false;
    const int nb    = len / QK_ML8_WIRE;
    const int total = rows * nb;
    hipLaunchKernelGGL(ikf_wire_rt_k, dim3((total + block - 1) / block), dim3(block), 0, (hipStream_t) stream,
                       x, stride, nb, total, codec);
    return hipGetLastError() == hipSuccess;
}
