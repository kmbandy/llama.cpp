// test-ml8fp8-moe-layout.cpp -- CPU check of the ML8_FP8 MoE blob layout (contract M1).
//
// repack_ref() packs ggml block_ml8_fp8 rows [N][K/32] into the fragment-order blob; dequant_ref() reads the blob
// back. PASS iff dequant_ref(repack_ref(x)) == ggml to_float(x) on every element, bit-exact (sign of zero included).
// Also checks that every W byte sits in the lane the NVFP4 decode kernel reads (nvfp4_radiance_layout.h).
// No GPU; the device repack is checked separately.

#include "ggml.h"
#include "../ggml/src/ggml-quants.h"
#include "../ggml/src/ggml-cuda/aiter-integration/rdna4_fp8_gemm/ml8fp8_moe_layout.h"
#include "../ggml/src/ggml-cuda/aiter-integration/rdna4_fp8_gemm/nvfp4_radiance_layout.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int g_fail = 0;

#define CHECK(cond, ...)                                              \
    do {                                                              \
        if (!(cond)) {                                                \
            g_fail++;                                                 \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);      \
            fprintf(stderr, __VA_ARGS__);                             \
            fprintf(stderr, "\n");                                    \
        }                                                             \
    } while (0)

// OCP e4m3fn decode for bytes that are not NaN (0x7F / 0xFF). Sign of zero kept, as ggml's LUT does.
static float e4m3_decode(uint8_t b) {
    const int   exp = (b >> 3) & 0xF;
    const int   man = b & 7;
    const float v   = exp == 0 ? ldexpf((float) man, -9) : ldexpf(1.0f + (float) man / 8.0f, exp - 7);
    return (b & 0x80) ? -v : v;
}

static bool e4m3_is_nan(uint8_t b) {
    return (b & 0x7F) == 0x7F;
}

static bool same_bits(float a, float b) {
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}

// Reference repack, M1 layout. x is block_ml8_fp8[N][K/32], row-major. Returns false on a NaN code or non-finite scale.
static bool repack_ref(const block_ml8_fp8 * x, int N, int K, std::vector<uint8_t> & out) {
    const bool s16 = ml8fp8m_s16_env();   // RDNA4_ML8FP8_MOE_S16: fp16 bits of the block scale, else fp32
    out.assign(ml8fp8m_packed_bytes(N, K, s16), 0);
    uint8_t * W = out.data();
    uint8_t * S = W + ml8fp8m_off_s(N, K);
    const int nb = K / 32;

    for (int n = 0; n < N; n++) {
        for (int b = 0; b < nb; b++) {
            const block_ml8_fp8 & blk = x[(size_t) n * nb + b];
            const float s = ggml_fp16_to_fp32(blk.scale);
            if (!std::isfinite(s)) {
                return false;
            }
            if (s16) {
                std::memcpy(S + 2 * ml8fp8m_s_index(N, b, n), &blk.scale, 2);
            } else {
                std::memcpy(S + 4 * ml8fp8m_s_index(N, b, n), &s, 4);
            }
            for (int kk = 0; kk < 32; kk++) {
                if (e4m3_is_nan(blk.qs[kk])) {
                    return false;
                }
                W[ml8fp8m_w_byte(K, n, 32 * b + kk)] = blk.qs[kk];
            }
        }
    }
    return true;
}

// Reference dequant of an M1 blob: value = e4m3(code) * S[g][n], g = k/32.
static void dequant_ref(const std::vector<uint8_t> & blob, int N, int K, std::vector<float> & out) {
    const uint8_t * W = blob.data();
    const uint8_t * S = W + ml8fp8m_off_s(N, K);
    out.assign((size_t) N * K, 0.0f);
    for (int n = 0; n < N; n++) {
        for (int k = 0; k < K; k++) {
            float sg;
            if (ml8fp8m_s16_env()) {
                uint16_t h;
                std::memcpy(&h, S + 2 * ml8fp8m_s_index(N, k / 32, n), 2);
                sg = ml8fp8m_h2f(h);
            } else {
                std::memcpy(&sg, S + 4 * ml8fp8m_s_index(N, k / 32, n), 4);
            }
            out[(size_t) n * K + k] = e4m3_decode(W[ml8fp8m_w_byte(K, n, k)]) * sg;
        }
    }
}

// Every W byte of element (n, k) must sit in the lane that nvfp4r_w_word() gives the same element.
static int check_lanes(int N, int K) {
    int bad = 0;
    for (int n = 0; n < N; n++) {
        for (int k = 0; k < K; k++) {
            const size_t w   = nvfp4r_w_word(K, n, k / 16, k % 16);
            const size_t b   = ml8fp8m_w_byte(K, n, k);
            const size_t lane = (b % ml8fp8m_tile_bytes()) / 8;
            if (w % 32 != lane || (w / 32) != b / ml8fp8m_tile_bytes()) {
                bad++;
            }
        }
    }
    return bad;
}

static std::vector<uint8_t> make_codes() {
    std::vector<uint8_t> c;
    for (int i = 0; i < 256; i++) {
        if (!e4m3_is_nan((uint8_t) i)) {
            c.push_back((uint8_t) i);
        }
    }
    return c;  // 254 codes: all bytes except 0x7F / 0xFF
}

// fp16 scale bit patterns: edge values first, then random finite (exp != 31) with random sign.
static uint16_t pick_scale(size_t idx, std::mt19937 & rng) {
    static const uint16_t kEdge[] = { 0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x0400, 0x3C00, 0xBC00,
                                      0x2E66, 0x5640, 0x7BFF, 0xFBFF };
    if (idx < sizeof(kEdge) / sizeof(kEdge[0])) {
        return kEdge[idx];
    }
    const uint16_t mag = (uint16_t) (rng() % 0x7C00u);
    return (uint16_t) (mag | ((rng() & 1u) << 15));
}

// Blocks [N][K/32]. The first 16 blocks of every row sweep all valid e4m3 codes; the rest are random codes.
static std::vector<block_ml8_fp8> make_blocks(int N, int K, std::mt19937 & rng) {
    const std::vector<uint8_t> codes = make_codes();
    const size_t nb = (size_t) N * (K / 32);
    std::vector<block_ml8_fp8> x(nb);
    for (size_t i = 0; i < nb; i++) {
        block_ml8_fp8 & b = x[i];
        const uint16_t sb = pick_scale(i, rng);
        std::memcpy(&b.scale, &sb, 2);
        const size_t col = i % (K / 32);
        for (int j = 0; j < 32; j++) {
            if (col < 16) {
                b.qs[j] = codes[(size_t) (col * 32 + j) % codes.size()];
            } else {
                b.qs[j] = codes[rng() % codes.size()];
            }
        }
    }
    return x;
}

static int run_case(int N, int K, std::mt19937 & rng) {
    const std::vector<block_ml8_fp8> x = make_blocks(N, K, rng);

    std::vector<uint8_t> blob;
    const bool ok = repack_ref(x.data(), N, K, blob);
    CHECK(ok, "repack_ref rejected valid blocks N=%d K=%d", N, K);
    CHECK(blob.size() == ml8fp8m_packed_bytes(N, K), "blob size %zu != %zu", blob.size(), ml8fp8m_packed_bytes(N, K));

    std::vector<float> ref((size_t) N * K);
    const struct ggml_type_traits * tr = ggml_get_type_traits(GGML_TYPE_ML8_FP8);
    tr->to_float(x.data(), ref.data(), (int64_t) N * K);

    std::vector<float> got;
    dequant_ref(blob, N, K, got);

    int mism = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        if (!same_bits(got[i], ref[i])) {
            if (mism < 4) {
                fprintf(stderr, "  mismatch N=%d K=%d i=%zu got=%g ggml=%g\n", N, K, i, got[i], ref[i]);
            }
            mism++;
        }
    }
    const int lane_bad = check_lanes(N, K);
    CHECK(mism == 0, "N=%d K=%d: %d mismatching elements", N, K, mism);
    CHECK(lane_bad == 0, "N=%d K=%d: %d elements in the wrong NVFP4 lane", N, K, lane_bad);
    printf("  N=%-5d K=%-5d elements=%-9zu packed_bytes=%-9zu %s\n", N, K, ref.size(), blob.size(),
           (mism == 0 && lane_bad == 0) ? "PASS" : "FAIL");
    return mism + lane_bad;
}

// Compile-time shape and size checks.
static_assert(!ml8fp8m_shape_ok(16, 32), "K must be a multiple of 64");
static_assert(!ml8fp8m_shape_ok(24, 64), "N must be a multiple of 16");
static_assert(ml8fp8m_shape_ok(16, 64), "16x64 is valid");
static_assert(ml8fp8m_packed_bytes(2304, 2304) == 5971968, "packed bytes (2304,2304)");
static_assert(ml8fp8m_packed_bytes(2304, 1152) == 2985984, "packed bytes (2304,1152)");
static_assert(ml8fp8m_packed_bytes(16, 32) == 0, "bad shape gives 0");

int main() {
    std::mt19937 rng(20261122u);
    const int Ns[] = { 16, 32, 2304 };
    const int Ks[] = { 64, 128, 1152, 2304 };
    printf("ML8_FP8 MoE layout: repack_ref + dequant_ref vs ggml to_float\n");
    for (int N : Ns) {
        for (int K : Ks) {
            run_case(N, K, rng);
        }
    }
    printf("packed_bytes(N=2304,K=2304) = %zu\n", ml8fp8m_packed_bytes(2304, 2304));
    printf("packed_bytes(N=2304,K=1152) = %zu\n", ml8fp8m_packed_bytes(2304, 1152));
    printf("%s\n", g_fail == 0 ? "PASS test-ml8fp8-moe-layout" : "FAIL test-ml8fp8-moe-layout");
    return g_fail == 0 ? 0 : 1;
}
