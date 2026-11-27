// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Brian Vargyas

// Ported from bkvargyas/r9700-stack @23c3665 r9700_vllm/kernels/moe.py (permute_fragments, :107-125) and
// r9700_vllm/quant/nvfp4.py (prep_native_moe, :185-200), Apache-2.0. Modified: input is ggml block_nvfp4
// (nibble pairing qs[s*8+j] = elem j | elem j+8 << 4, not checkpoint adjacency); per-row G[n] = scale2;
// UE4M3 0x7F maps to 0 and any scale byte with bit 7 set fails the call; one block per row (as
// rmx_repack_kernel in gemm_mxfp4_radiance.hip); unpack is the exact inverse minus G.
//
// Blob layout and index helpers: nvfp4_radiance_layout.h (contract C1). Byte-for-byte equal to the host
// reference repack_ref in tests/test-nvfp4-radiance-layout.cpp.

#include "gemm_nvfp4_radiance.h"
#include "nvfp4_radiance_layout.h"

#include <hip/hip_runtime.h>
#include <cstdint>

// block_nvfp4 (ggml-common.h:221-226) is 36 bytes: d[4] (UE4M3 scale per 16 elems), then qs[32].
static constexpr int kNvfp4BlockBytes = 36;

#if defined(__gfx1201__) || !defined(__HIP_DEVICE_COMPILE__)

// Set to 1 by any scale byte with bit 7 set. The host wrapper reads it back and fails the call.
__device__ unsigned int g_nvfp4r_bad_scale;

// repack: block_nvfp4[N][K/64] -> C1 blob. One 128-thread block per row n (cf. rmx_repack_kernel).
// Work item i in [0, 2*K/16): group g = i>>1 (g = 4*b + s, s = sub-block of block b), half h = i&1.
// Each W word has exactly one writer: lane = h*16 + (n&15) holds elements kk = 8h..8h+7 of group g, nibble j
// = e2m1 code of element kk = 8h+j (nvfp4r_w_word / nvfp4r_w_shift). In ggml, kk<8 is the LOW nibble of
// qs[s*8+kk] and kk>=8 the HIGH nibble of qs[s*8+kk-8] (ggml-quants.c:605-611), so h=0 takes the low nibbles
// and h=1 the high nibbles of the same 8 bytes. The word is assembled in registers and stored once.
__global__ __launch_bounds__(128) void nvfp4r_repack_kernel(const uint8_t* __restrict__ src, int N, int K,
                                                            float scale2, uint8_t* __restrict__ dst, int w16, int gs) {
    const int n = blockIdx.x, tid = threadIdx.x;
    const int nb = K / 64, ng = K / 16;
    const uint8_t* row = src + (size_t)n * nb * kNvfp4BlockBytes;
    uint8_t* S = dst + nvfp4r_off_s(N, K);
    uint8_t* G = dst + nvfp4r_off_g(N, K);

    for (int i = tid; i < 2 * ng; i += 128) {
        const int g = i >> 1, h = i & 1;
        const int b = g >> 2, s = g & 3;
        const uint8_t* blk = row + (size_t)b * kNvfp4BlockBytes;
        const uint8_t* qs = blk + 4 + s * 8;

        if (h == 0) {
            // Scale byte (0x7F -> 0, as ggml decodes it); bit 7 set is rejected (layout header, Scales).
            const uint8_t sc = blk[s];
            if (sc & 0x80) atomicOr(&g_nvfp4r_bad_scale, 1u);
            S[w16 ? nvfp4r_w16_s_index(K, g, n) : nvfp4r_s_index(N, g, n)] = (sc == 0x7F) ? 0 : sc;
        }

        uint32_t word = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t code = h ? (uint8_t)(qs[j] >> 4) : (uint8_t)(qs[j] & 0xF);
            word |= (uint32_t)code << nvfp4r_w_shift(8 * h + j);
        }
        *reinterpret_cast<uint32_t*>(dst + 4 * (w16 ? nvfp4r_w16_word(K, n, g, 8 * h) : nvfp4r_w_word(K, n, g, 8 * h))) = word;
    }

    // Global multiplier: G[n] = scale2 for every row (plan 2.2). gs: one scalar per matrix, written by row 0 only.
    if (tid == 0 && (!gs || n == 0)) reinterpret_cast<float*>(G)[nvfp4r_g_index(n, gs)] = scale2;

    // Alignment gaps (after S, and after G up to the per-expert stride) are zero, as in repack_ref.
    if (n == 0) {
        const size_t s_end = nvfp4r_off_s(N, K) + (size_t)ng * N;
        const size_t g_begin = nvfp4r_off_g(N, K);
        const size_t g_end = g_begin + 4 * nvfp4r_g_count(N, gs);
        const size_t P = nvfp4r_packed_bytes(N, K, gs);
        for (size_t i = s_end + tid; i < g_begin; i += 128) dst[i] = 0;
        for (size_t i = g_end + tid; i < P; i += 128) dst[i] = 0;
    }
}

// unpack: C1 blob -> block_nvfp4[N][K/64]. Inverse of the repack (G dropped; 0x7F reads back as 0).
// One 128-thread block per row n; each thread rebuilds whole 64-element blocks from the W words and S bytes.
__global__ __launch_bounds__(128) void nvfp4r_unpack_kernel(const uint8_t* __restrict__ packed, int N, int K,
                                                            uint8_t* __restrict__ dst, int w16) {
    const int n = blockIdx.x, tid = threadIdx.x;
    const int nb = K / 64;
    const uint8_t* W = packed;
    const uint8_t* S = packed + nvfp4r_off_s(N, K);
    uint8_t* row = dst + (size_t)n * nb * kNvfp4BlockBytes;

    for (int b = tid; b < nb; b += 128) {
        uint8_t* blk = row + (size_t)b * kNvfp4BlockBytes;
        for (int s = 0; s < 4; ++s) {
            const int g = 4 * b + s;
            blk[s] = S[w16 ? nvfp4r_w16_s_index(K, g, n) : nvfp4r_s_index(N, g, n)];
            for (int j = 0; j < 8; ++j) {
                // low nibble = element j (word h=0), high nibble = element j+8 (word h=1)
                const uint32_t w0 = *reinterpret_cast<const uint32_t*>(W + 4 * (w16 ? nvfp4r_w16_word(K, n, g, j) : nvfp4r_w_word(K, n, g, j)));
                const uint32_t w1 = *reinterpret_cast<const uint32_t*>(W + 4 * (w16 ? nvfp4r_w16_word(K, n, g, 8 + j) : nvfp4r_w_word(K, n, g, 8 + j)));
                const uint8_t c0 = (uint8_t)((w0 >> nvfp4r_w_shift(j)) & 0xF);
                const uint8_t c1 = (uint8_t)((w1 >> nvfp4r_w_shift(8 + j)) & 0xF);
                blk[4 + s * 8 + j] = (uint8_t)(c0 | (c1 << 4));
            }
        }
    }
}

bool rdna4_nvfp4_radiance_repack(const void* src_blocks, int N, int K, float scale2, void* dst_packed,
                                 hipStream_t stream) {
    if (!nvfp4r_shape_ok(N, K) || !src_blocks || !dst_packed) return false;

    void* flag = nullptr;
    if (hipGetSymbolAddress(&flag, HIP_SYMBOL(g_nvfp4r_bad_scale)) != hipSuccess) return false;
    if (hipMemsetAsync(flag, 0, sizeof(unsigned int), stream) != hipSuccess) return false;

    hipLaunchKernelGGL(nvfp4r_repack_kernel, dim3(N), dim3(128), 0, stream,
                       static_cast<const uint8_t*>(src_blocks), N, K, scale2,
                       static_cast<uint8_t*>(dst_packed), nvfp4r_w16_env() ? 1 : 0, nvfp4r_gs_env() ? 1 : 0);

    unsigned int bad = 0;
    if (hipMemcpyAsync(&bad, flag, sizeof bad, hipMemcpyDeviceToHost, stream) != hipSuccess) return false;
    if (hipStreamSynchronize(stream) != hipSuccess) return false;
    return hipGetLastError() == hipSuccess && bad == 0;
}

bool rdna4_nvfp4_radiance_unpack(const void* packed, int N, int K, void* dst_blocks, hipStream_t stream) {
    if (!nvfp4r_shape_ok(N, K) || !packed || !dst_blocks) return false;
    hipLaunchKernelGGL(nvfp4r_unpack_kernel, dim3(N), dim3(128), 0, stream,
                       static_cast<const uint8_t*>(packed), N, K, static_cast<uint8_t*>(dst_blocks),
                       nvfp4r_w16_env() ? 1 : 0);
    return hipGetLastError() == hipSuccess;
}

#else
// Other-arch device pass: never launched (the dispatcher gates on gfx1201), same convention as
// gemm_mxfp4_radiance.hip.
bool rdna4_nvfp4_radiance_repack(const void*, int, int, float, void*, hipStream_t) { return false; }
bool rdna4_nvfp4_radiance_unpack(const void*, int, int, void*, hipStream_t) { return false; }
#endif  // __gfx1201__ || host pass
