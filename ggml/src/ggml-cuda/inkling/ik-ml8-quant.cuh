// ik-ml8-quant.cuh -- bf16 [rows][K] -> IKF_W_ML8 layout ([rows][K] e4m3 bytes, then [rows][K/32] fp16 scales).
// Used for the LM head (IKF_HEAD_ML8). Same numerics as quantize_row_ml8_fp8_ref (ggml-turbo-quant.c):
// scale = amax / 448 (fp16 stored, fp32 used for the division), e4m3 by ggml_fp32_to_f8_e4m3 (RNE, saturate to 448).

#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace {

// ggml_round_to_nearest_even (ggml-impl.h)
__device__ __forceinline__ int ik_rne(float x) {
    const int value = (int) floorf(x);
    const float fraction = x - value;
    return (fraction > 0.5f || (fraction == 0.5f && (value & 1))) ? value + 1 : value;
}

// ggml_fp32_to_f8_e4m3 (ggml-impl.h): OCP e4m3fn, saturating, round to nearest even
__device__ __forceinline__ uint8_t ik_f32_to_e4m3(float x) {
    const uint8_t sign = signbit(x) ? 0x80 : 0;
    x = fabsf(x);
    if (isnan(x)) return 0x7F;
    if (x == 0.0f) return sign;
    if (isinf(x) || x >= 448.0f) return sign | 0x7E;
    if (x < 0.015625f) return sign | (uint8_t) ik_rne(x * 512.0f);
    int exp;
    const float mantissa = frexpf(x, &exp) * 2.0f;
    int encoded_exp = exp + 6;
    int encoded_man = ik_rne((mantissa - 1.0f) * 8.0f);
    if (encoded_man == 8) {
        encoded_man = 0;
        encoded_exp++;
    }
    if (encoded_exp > 15 || (encoded_exp == 15 && encoded_man > 6)) return sign | 0x7E;
    return sign | (uint8_t) (encoded_exp << 3) | (uint8_t) encoded_man;
}

// one thread per 32-element group (g = row * (K / 32) + kb)
__global__ void __launch_bounds__(256)
ikf_ml8_quant_bf16_kernel(const uint16_t * __restrict__ w, int rows, int K, uint8_t * __restrict__ q,
                          uint16_t * __restrict__ sc) {
    const int KB = K / 32;
    const size_t g = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= (size_t) rows * KB) return;
    const int r = (int) (g / KB), kb = (int) (g - (size_t) r * KB);
    const uint16_t * src = w + (size_t) r * K + (size_t) kb * 32;
    float v[32];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        v[i] = __uint_as_float((uint32_t) src[i] << 16);      // bf16 -> f32 exact
        const float av = v[i] < 0.0f ? -v[i] : v[i];
        if (av > amax) amax = av;
    }
    const float scale = amax > 0.0f ? amax / 448.0f : 1.0f;
    sc[g] = __half_as_ushort(__float2half(scale));
    const float inv = 1.0f / scale;
    uint8_t * dst = q + (size_t) r * K + (size_t) kb * 32;
    #pragma unroll
    for (int i = 0; i < 32; ++i) dst[i] = ik_f32_to_e4m3(v[i] * inv);
}

} // namespace
