// Host-only repack of one ml8-4 expert weight matrix into the "form 5" plane
// consumed by the radiance-style 4-bit MoE GEMM (r4d_moe.hip, w4_e4m3).
//
// Input : block_ml8_4 [N][K/64]  (float scale + 32 bytes of nibbles, lo-nibble = even K)
// Output: codes   [N][K/2] bytes. Each dword covers K elements k0..k0+7 (k0 % 8 == 0);
//                 byte b holds element k0+b in its low nibble, k0+b+4 in its high nibble.
//         scales  [N][K/64] uint16 bf16 (round-to-nearest-even of the block scale).
// The per-K-group E4M3 tables (16 bytes per group, [K/64][16] per expert) need no
// repack: the kernel reads the expert's LUT bytes unchanged.

#ifndef ML8_4_W4_REPACK_H
#define ML8_4_W4_REPACK_H

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Mirror of ggml's block_ml8_4 (ggml/src/ggml-common.h); layout checked by static_assert.
struct ml8_4_w4_host_block {
    float   scale;
    uint8_t qs[32];
};
static_assert(sizeof(ml8_4_w4_host_block) == 36, "block_ml8_4 layout mismatch");

static inline uint16_t ml8_4_w4_f32_to_bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) {          // NaN: keep it a NaN
        return (uint16_t) ((u >> 16) | 0x0040u);
    }
    u += 0x7fffu + ((u >> 16) & 1u);                 // round to nearest even
    return (uint16_t) (u >> 16);
}

// Refuses (aborts) unless K % 64 == 0 and K, N > 0.
static inline void ml8_4_repack_expert_w4(const void * blocks, int64_t K, int64_t N,
                                          uint8_t * codes, uint16_t * scales) {
    if (K <= 0 || K % 64 != 0 || N <= 0 || !blocks || !codes || !scales) {
        std::fprintf(stderr, "ml8_4_repack_expert_w4: refused K=%lld N=%lld (need K%%64==0)\n",
                     (long long) K, (long long) N);
        std::abort();
    }
    const auto * blk = static_cast<const ml8_4_w4_host_block *>(blocks);
    const int64_t n_groups = K / 64;
    const int64_t row_bytes = K / 2;

    for (int64_t n = 0; n < N; n++) {
        const ml8_4_w4_host_block * row = blk + n * n_groups;
        // element k of this row: 4-bit index. Element e within its 64-block: byte e/2,
        // low nibble for even e.
        auto idx = [row](int64_t k) -> uint8_t {
            const ml8_4_w4_host_block & b = row[k / 64];
            const int64_t e = k % 64;
            const uint8_t byte = b.qs[e >> 1];
            return (e & 1) ? (uint8_t) (byte >> 4) : (uint8_t) (byte & 0x0F);
        };
        uint8_t * out_row = codes + n * row_bytes;
        for (int64_t k0 = 0; k0 < K; k0 += 8) {
            for (int b = 0; b < 4; b++) {
                out_row[k0 / 2 + b] = (uint8_t) (idx(k0 + b) | (idx(k0 + b + 4) << 4));
            }
        }
        for (int64_t g = 0; g < n_groups; g++) {
            scales[n * n_groups + g] = ml8_4_w4_f32_to_bf16_rne(row[g].scale);
        }
    }
}

#endif  // ML8_4_W4_REPACK_H
