// ml8-moe-layout.h - host-side packer and accessors for the ml8-4 MoE
// per-expert role blob, layout "moe_v1" (GGML_OP_ML8_MOE_FFN).
//
// One blob holds ONE expert's ONE role (gate, up or down) for a weight W of
// logical shape [K in, N out]:
//
//   (a) codes  : N/16 x K/16 tiles of 16x16, 128 bytes each, in TRFEED lane
//                order (see bench/ml84_trfeed_layout.h). Tile (nt,kt) starts at
//                byte (nt*(K/16)+kt)*128. Within a tile, lane L = nl | (kl>>3&1)<<4
//                (kl = k%16, nl = n%16) owns 4 bytes at L*4; element slot s = kl&7
//                lives in byte L*4 + (s&3), nibble (s>>2) (0 = low, 1 = high).
//   (b) scales : f32, element index [(n/16)*(K/64) + g]*16 + (n%16).
//   (c) lut    : E4M3 bytes, [K/64][16]; lut[g][c] is the centroid for code c in
//                K-group g. Shared by all N output rows of that group.
//
// Total bytes = N*K/2 + N*(K/64)*4 + (K/64)*16. For K % 64 == 0 and N % 16 == 0.
//
// The GGUF per-expert block order consumed by pack is row-major over the N
// output rows, K/64 blocks per row: src_rows[n*(K/64) + g]. This matches the
// CPU ML8_MUL_MAT_ID indexing (w_blocks_e + n*n_groups_k).
//
// The element nibble for K-element k inside block g is qs[(k%64)/2] >> (4*(k&1)) & 0xF
// (lo-nibble first, ggml-common.h block_ml8_4).
#pragma once

#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if !defined(GGML_COMMON_DECL_C) && !defined(GGML_COMMON_DECL_CPP) && !defined(GGML_COMMON_DECL_HIP)
#    if defined(__cplusplus)
#        define GGML_COMMON_DECL_CPP
#    else
#        define GGML_COMMON_DECL_C
#    endif
#endif
#include "ggml-common.h"  // block_ml8_4, QK_ML8

#define ML8_MOE_V1_LAYOUT_VERSION 1
#define ML8_MOE_V1_TILE_BYTES     128

static inline size_t ml8_moe_v1_codes_bytes(int K, int N) {
    return (size_t) N * (size_t) K / 2;
}

static inline size_t ml8_moe_v1_scales_bytes(int K, int N) {
    return (size_t) N * (size_t) (K / QK_ML8) * sizeof(float);
}

static inline size_t ml8_moe_v1_lut_bytes(int K) {
    return (size_t) (K / QK_ML8) * 16;
}

static inline size_t ml8_moe_v1_scale_off(int K, int N) {
    return ml8_moe_v1_codes_bytes(K, N);
}

static inline size_t ml8_moe_v1_lut_off(int K, int N) {
    return ml8_moe_v1_codes_bytes(K, N) + ml8_moe_v1_scales_bytes(K, N);
}

static inline size_t ml8_moe_v1_role_bytes(int K, int N) {
    assert(K > 0 && N > 0 && K % QK_ML8 == 0 && N % 16 == 0);
    return ml8_moe_v1_codes_bytes(K, N) + ml8_moe_v1_scales_bytes(K, N) + ml8_moe_v1_lut_bytes(K);
}

// Byte offset of tile (nt,kt) inside the codes section.
// NOTE: nt-major (nt*(K/16)+kt). The existing GEMM helper b_tile_offset() in
// bench/trfeed_common.h is kt-major (kt*NT+nt); see the design-question list.
static inline size_t ml8_moe_v1_tile_off(int K, int nt, int kt) {
    return ((size_t) nt * (size_t) (K / 16) + (size_t) kt) * ML8_MOE_V1_TILE_BYTES;
}

// Byte offset (within the codes section) and nibble (0 low, 1 high) of element (n,k).
static inline void ml8_moe_v1_code_pos(int K, int n, int k, size_t * byte_off, int * hi) {
    const int kl = k & 15;
    const int nl = n & 15;
    const int L  = nl | (((kl >> 3) & 1) << 4);
    const int s  = kl & 7;
    *byte_off = ml8_moe_v1_tile_off(K, n >> 4, k >> 4) + (size_t) L * 4 + (size_t) (s & 3);
    *hi       = (s >> 2) & 1;
}

// Pack one role. src_rows: N rows x (K/64) blocks, row-major (GGUF per-expert order).
// lut: [K/64][16] E4M3 bytes. dst: ml8_moe_v1_role_bytes(K,N) bytes, any alignment.
static inline void ml8_moe_v1_pack(const block_ml8_4 * src_rows, const uint8_t * lut,
                                   int K, int N, void * dst) {
    assert(src_rows && lut && dst);
    assert(K > 0 && N > 0 && K % QK_ML8 == 0 && N % 16 == 0);
    const int KB = K / QK_ML8;
    uint8_t * out = (uint8_t *) dst;
    memset(out, 0, ml8_moe_v1_role_bytes(K, N));

    for (int n = 0; n < N; n++) {
        const block_ml8_4 * row = src_rows + (size_t) n * (size_t) KB;
        for (int k = 0; k < K; k++) {
            const int idx  = k & (QK_ML8 - 1);
            const uint8_t code = (uint8_t) ((row[k / QK_ML8].qs[idx >> 1] >> ((idx & 1) * 4)) & 0x0F);
            size_t byte_off;
            int    hi;
            ml8_moe_v1_code_pos(K, n, k, &byte_off, &hi);
            out[byte_off] |= (uint8_t) (hi ? (code << 4) : code);
        }
        for (int g = 0; g < KB; g++) {
            const float s = row[g].scale;
            const size_t e = ((size_t) (n >> 4) * (size_t) KB + (size_t) g) * 16 + (size_t) (n & 15);
            memcpy(out + ml8_moe_v1_scale_off(K, N) + e * sizeof(float), &s, sizeof(float));
        }
    }
    memcpy(out + ml8_moe_v1_lut_off(K, N), lut, ml8_moe_v1_lut_bytes(K));
}

// 4-bit centroid code of element (n,k).
static inline uint8_t ml8_moe_v1_unpack_code(const void * blob, int K, int N, int n, int k) {
    assert(n >= 0 && n < N && k >= 0 && k < K);
    (void) N;
    size_t byte_off;
    int    hi;
    ml8_moe_v1_code_pos(K, n, k, &byte_off, &hi);
    const uint8_t b = ((const uint8_t *) blob)[byte_off];
    return (uint8_t) (hi ? (b >> 4) : (b & 0x0F));
}

// fp32 block scale of output row n, K-group g.
static inline float ml8_moe_v1_scale(const void * blob, int K, int N, int n, int g) {
    assert(n >= 0 && n < N && g >= 0 && g < K / QK_ML8);
    const size_t e = ((size_t) (n >> 4) * (size_t) (K / QK_ML8) + (size_t) g) * 16 + (size_t) (n & 15);
    float s;
    memcpy(&s, (const uint8_t *) blob + ml8_moe_v1_scale_off(K, N) + e * sizeof(float), sizeof(float));
    return s;
}

// E4M3 LUT byte for K-group g, code c.
static inline uint8_t ml8_moe_v1_lut(const void * blob, int K, int N, int g, int c) {
    assert(g >= 0 && g < K / QK_ML8 && c >= 0 && c < 16);
    return ((const uint8_t *) blob)[ml8_moe_v1_lut_off(K, N) + (size_t) g * 16 + (size_t) c];
}
