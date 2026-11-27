// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Brian Vargyas

// Modelled on nvfp4_radiance_repack.hip, which is ported from bkvargyas/r9700-stack @23c3665
// r9700_vllm/kernels/moe.py (permute_fragments, :107-125) and r9700_vllm/quant/nvfp4.py (prep_native_moe,
// :185-200), Apache-2.0. Modified: input is ggml block_ml8_fp8 (fp16 scale + 32 e4m3 codes per 32-element block,
// no nibble unpack: the e4m3 codes are placed as plain bytes); the fp16 block scale is widened to fp32 and stored
// in S[g*N + n]; no per-row G multiplier; non-finite scales and NaN e4m3 codes fail the call (as repack_ref).
//
// Blob layout and index helpers: ml8fp8_moe_layout.h (contract M1). Byte-for-byte equal to the host reference
// repack_ref in tests/test-ml8fp8-moe-layout.cpp.

#include "gemm_ml8fp8_moe.h"
#include "ml8fp8_moe_layout.h"

#include <hip/hip_runtime.h>
#include <cstdint>

// block_ml8_fp8 (ggml-common.h:541-544) is 34 bytes: fp16 scale d (2 bytes, little-endian), then qs[32].
static constexpr int kMl8BlockBytes = 34;

#if defined(__gfx1201__) || !defined(__HIP_DEVICE_COMPILE__)

// Set to 1 by any non-finite fp16 scale or NaN e4m3 code. The host wrapper reads it back and fails the call.
__device__ unsigned int g_ml8fp8m_bad;

// Exact fp16 -> fp32 widening for finite inputs (normals and subnormals; sign of zero kept, as ggml's table does).
// Caller has already rejected exp == 31.
__device__ __forceinline__ float ml8fp8m_f16_to_f32(uint32_t h) {
    const uint32_t s = (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    if (e == 0) {
        // Subnormal (or zero): value = m * 2^-24, exact in fp32.
        const float v = (float)m * (1.0f / 16777216.0f);
        return __uint_as_float(s | __float_as_uint(v));
    }
    return __uint_as_float(s | ((e + 112u) << 23) | (m << 13));
}

// repack: block_ml8_fp8[N][K/32] -> M1 blob. One 128-thread block per row n (same launch shape as the NVFP4 repack).
// Work item q in [0, K/8): the 8 consecutive elements k = 8q .. 8q+7 of row n, which lie in K-block g = q>>2 at
// byte offset 8*(q&3) of qs. Their 8 bytes go to one 8-byte lane slot: ml8fp8m_w_byte(K, n, 8q) is 8-aligned and
// the lane slot holds k%8 = 0..7 contiguously, so the word is assembled in registers and stored once.
// The thread with q&3 == 0 also writes the widened scale S[g*N + n].
__global__ __launch_bounds__(128) void ml8fp8m_repack_kernel(const uint8_t* __restrict__ src, int N, int K,
                                                             uint8_t* __restrict__ dst, int s16) {
    const int n = blockIdx.x, tid = threadIdx.x;
    const int nb = K / 32, nq = K / 8;
    const uint8_t* row = src + (size_t)n * nb * kMl8BlockBytes;
    uint8_t* W = dst;
    uint8_t* S = dst + ml8fp8m_off_s(N, K);
    const size_t sb = ml8fp8m_scale_bytes(s16 != 0);

    for (int q = tid; q < nq; q += 128) {
        const int g = q >> 2, sub = q & 3;
        const uint8_t* blk = row + (size_t)g * kMl8BlockBytes;
        const uint8_t* qs = blk + 2 + sub * 8;

        if (sub == 0) {
            // fp16 scale, byte-wise (blocks are 34 bytes, so the scale is not 2-byte aligned in general).
            const uint32_t h = (uint32_t)blk[0] | ((uint32_t)blk[1] << 8);
            if (((h >> 10) & 0x1Fu) == 0x1Fu) atomicOr(&g_ml8fp8m_bad, 1u);
            const size_t si = ml8fp8m_s_index(N, g, n) * sb;
            if (s16) {
                // fp16 bits as stored (exact); the kernels widen with ml8fp8m_h2f (same value as ml8fp8m_f16_to_f32).
                S[si] = blk[0];
                S[si + 1] = blk[1];
            } else {
                const float f = ml8fp8m_f16_to_f32(h);
                uint32_t fb;
                __builtin_memcpy(&fb, &f, 4);
                for (int b = 0; b < 4; ++b) S[si + b] = (uint8_t)(fb >> (8 * b));   // little-endian fp32
            }
        }

        uint64_t word = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t code = qs[j];
            // NaN codes (0x7F / 0xFF) are rejected, as repack_ref does.
            if ((code & 0x7F) == 0x7F) atomicOr(&g_ml8fp8m_bad, 1u);
            word |= (uint64_t)code << (8 * j);
        }
        *reinterpret_cast<uint64_t*>(W + ml8fp8m_w_byte(K, n, 8 * q)) = word;
    }

    // Alignment gaps (after S, up to the per-expert stride) are zero, as in repack_ref.
    if (n == 0) {
        const size_t s_end = ml8fp8m_off_s(N, K) + (size_t)ml8fp8m_ngroups(K) * N * sb;
        const size_t P = ml8fp8m_packed_bytes(N, K, s16 != 0);
        for (size_t i = s_end + tid; i < P; i += 128) dst[i] = 0;
    }
}

bool rdna4_ml8fp8_moe_repack(const void* src_blocks, int N, int K, void* dst_packed, hipStream_t stream) {
    if (!ml8fp8m_shape_ok(N, K) || !src_blocks || !dst_packed) return false;
    const int s16 = ml8fp8m_s16_env() ? 1 : 0;

    void* flag = nullptr;
    if (hipGetSymbolAddress(&flag, HIP_SYMBOL(g_ml8fp8m_bad)) != hipSuccess) return false;
    if (hipMemsetAsync(flag, 0, sizeof(unsigned int), stream) != hipSuccess) return false;

    hipLaunchKernelGGL(ml8fp8m_repack_kernel, dim3(N), dim3(128), 0, stream,
                       static_cast<const uint8_t*>(src_blocks), N, K, static_cast<uint8_t*>(dst_packed), s16);

    unsigned int bad = 0;
    if (hipMemcpyAsync(&bad, flag, sizeof bad, hipMemcpyDeviceToHost, stream) != hipSuccess) return false;
    if (hipStreamSynchronize(stream) != hipSuccess) return false;
    return hipGetLastError() == hipSuccess && bad == 0;
}

#else
// Other-arch device pass: never launched (the dispatcher gates on gfx1201), same convention as
// nvfp4_radiance_repack.hip.
bool rdna4_ml8fp8_moe_repack(const void*, int, int, void*, hipStream_t) { return false; }
#endif  // __gfx1201__ || host pass
