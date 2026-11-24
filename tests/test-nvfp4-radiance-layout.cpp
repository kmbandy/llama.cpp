// test-nvfp4-radiance-layout.cpp -- CPU check of the radiance NVFP4 blob layout (contract C1).
//
// repack_ref() packs ggml block_nvfp4 rows into the fragment-order blob; dequant_ref() reads the blob back.
// PASS iff dequant_ref(repack_ref(x)) == dequantize_row_nvfp4(x) * scale2 on every element, bit-exact
// (+0 and -0 are treated as equal: ggml keeps code 8 as +0, the decoder here gives -0 for it).
// No GPU; the device repack is checked separately (WP-N1 / --device).

#include "ggml.h"
#include "../ggml/src/ggml-quants.h"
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

// OCP e2m1 magnitudes, code bits 0..2 (true values, not doubled).
static const float kE2M1Mag[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };

static float e2m1_value(uint8_t code) {
    const float m = kE2M1Mag[code & 7];
    return (code & 8) ? -m : m;
}

// e4m3fn decode for bytes with bit 7 clear and not 0x7F.
static float e4m3_decode(uint8_t b) {
    const int exp = (b >> 3) & 0xF;
    const int man = b & 7;
    if (exp == 0) {
        return ldexpf((float) man, -9);
    }
    return ldexpf(1.0f + (float) man / 8.0f, exp - 7);
}

static bool same_float(float a, float b) {
    if (a == 0.0f && b == 0.0f) {
        return true;
    }
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}

// Reference repack, C1 layout. x is block_nvfp4[N][K/64], row-major. Returns false on a scale byte with bit 7 set.
static bool repack_ref(const block_nvfp4 * x, int N, int K, float scale2, std::vector<uint8_t> & out) {
    const int nb = K / 64;
    out.assign(nvfp4r_packed_bytes(N, K), 0);
    uint8_t * W = out.data();
    uint8_t * S = W + nvfp4r_off_s(N, K);
    uint8_t * G = W + nvfp4r_off_g(N, K);

    for (int n = 0; n < N; n++) {
        for (int b = 0; b < nb; b++) {
            const block_nvfp4 & blk = x[(size_t) n * nb + b];
            for (int s = 0; s < 4; s++) {
                const uint8_t sc = blk.d[s];
                if (sc & 0x80) {
                    return false;
                }
                const int g = 4 * b + s;
                S[nvfp4r_s_index(N, g, n)] = (sc == 0x7F) ? 0 : sc;
                for (int kk = 0; kk < 16; kk++) {
                    // ggml: low nibble = element j, high nibble = element j+8 of sub-block s
                    const uint8_t byte = blk.qs[s * 8 + (kk % 8)];
                    const uint8_t code = (kk < 8) ? (byte & 0xF) : (byte >> 4);
                    const size_t w = nvfp4r_w_word(K, n, g, kk);
                    uint32_t word;
                    std::memcpy(&word, W + 4 * w, 4);
                    word |= (uint32_t) code << nvfp4r_w_shift(kk);
                    std::memcpy(W + 4 * w, &word, 4);
                }
            }
        }
        const float s2 = scale2;
        std::memcpy(G + 4 * nvfp4r_g_index(n), &s2, 4);
    }
    return true;
}

// Reference dequant of a blob: value = e2m1(code) * e4m3(scale) * G[n]. Independent of ggml tables.
static void dequant_ref(const std::vector<uint8_t> & blob, int N, int K, std::vector<float> & out) {
    const uint8_t * W = blob.data();
    const uint8_t * S = W + nvfp4r_off_s(N, K);
    const uint8_t * G = W + nvfp4r_off_g(N, K);
    out.assign((size_t) N * K, 0.0f);
    for (int n = 0; n < N; n++) {
        float gn;
        std::memcpy(&gn, G + 4 * nvfp4r_g_index(n), 4);
        for (int k = 0; k < K; k++) {
            const int g = k / 16;
            const int kk = k % 16;
            uint32_t word;
            std::memcpy(&word, W + 4 * nvfp4r_w_word(K, n, g, kk), 4);
            const uint8_t code = (uint8_t) ((word >> nvfp4r_w_shift(kk)) & 0xF);
            const uint8_t sb = S[nvfp4r_s_index(N, g, n)];
            out[(size_t) n * K + k] = (e2m1_value(code) * e4m3_decode(sb)) * gn;
        }
    }
}

static int run_case(int N, int K, float scale2, const std::vector<block_nvfp4> & x) {
    std::vector<uint8_t> blob;
    const bool ok = repack_ref(x.data(), N, K, scale2, blob);
    CHECK(ok, "repack_ref rejected valid scales N=%d K=%d", N, K);
    CHECK(blob.size() == nvfp4r_packed_bytes(N, K), "blob size %zu != %zu", blob.size(), nvfp4r_packed_bytes(N, K));

    std::vector<float> ref((size_t) N * K);
    dequantize_row_nvfp4(x.data(), ref.data(), (int64_t) N * K);

    std::vector<float> got;
    dequant_ref(blob, N, K, got);

    int mism = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        const float expect = ref[i] * scale2;
        if (!same_float(got[i], expect)) {
            if (mism < 4) {
                fprintf(stderr, "  mismatch N=%d K=%d i=%zu got=%g expect=%g\n", N, K, i, got[i], expect);
            }
            mism++;
        }
    }
    CHECK(mism == 0, "N=%d K=%d scale2=%g: %d mismatching elements", N, K, scale2, mism);
    printf("  N=%-5d K=%-5d scale2=%-10g elements=%-9zu %s\n", N, K, scale2, ref.size(), mism == 0 ? "PASS" : "FAIL");
    return mism;
}

// Random blocks, then the first 16 blocks sweep all 16 e2m1 codes (block i: codes i) with scale patterns
// {0x00, 0x01, 0x7E, 0x7F, 0x38, 0x30, 0x08, 0x77} in each sub-block position.
static std::vector<block_nvfp4> make_blocks(int N, int K, std::mt19937 & rng) {
    static const uint8_t kSweep[8] = { 0x00, 0x01, 0x7E, 0x7F, 0x38, 0x30, 0x08, 0x77 };
    const size_t nb = (size_t) N * (K / 64);
    std::vector<block_nvfp4> x(nb);
    for (size_t i = 0; i < nb; i++) {
        block_nvfp4 & b = x[i];
        for (int s = 0; s < 4; s++) {
            b.d[s] = (uint8_t) (rng() % 128);  // valid UE4M3: bit 7 clear; 0x7F included
        }
        for (int j = 0; j < 32; j++) {
            b.qs[j] = (uint8_t) (rng() & 0xFF);
        }
        if (i < 16) {
            const uint8_t c = (uint8_t) (i & 0xF);
            for (int j = 0; j < 32; j++) {
                b.qs[j] = (uint8_t) (c | (c << 4));
            }
            for (int s = 0; s < 4; s++) {
                b.d[s] = kSweep[(i + s) % 8];
            }
        }
    }
    return x;
}

static void check_layout_constants() {
    CHECK(nvfp4r_packed_bytes(2304, 2304) == 2995200, "P(2304,2304)=%zu", nvfp4r_packed_bytes(2304, 2304));
    CHECK(nvfp4r_packed_bytes(2304, 1152) == 1502208, "P(2304,1152)=%zu", nvfp4r_packed_bytes(2304, 1152));
    CHECK(nvfp4r_off_s(2304, 2304) == 2654208 && nvfp4r_off_g(2304, 2304) == 2985984, "gate_up offsets");
    CHECK(nvfp4r_off_s(2304, 1152) == 1327104 && nvfp4r_off_g(2304, 1152) == 1492992, "down offsets");
    // stock per-expert bytes are N*(K/64)*36; P = stock + 4N tail, rounded up
    CHECK(nvfp4r_packed_bytes(2304, 2304) - 2304 * (2304 / 64) * 36 == 9216, "gate_up P - stock");
    CHECK(nvfp4r_packed_bytes(2304, 1152) - 2304 * (1152 / 64) * 36 == 9216, "down P - stock");
    CHECK(nvfp4r_shape_ok(16, 64) && nvfp4r_shape_ok(2304, 1152), "shape_ok true cases");
    CHECK(!nvfp4r_shape_ok(16, 32) && !nvfp4r_shape_ok(15, 64) && !nvfp4r_shape_ok(0, 64), "shape_ok false cases");
    CHECK(nvfp4r_packed_bytes(16, 32) == 0 && nvfp4r_packed_bytes(15, 64) == 0, "packed_bytes 0 when !shape_ok");
    CHECK(nvfp4r_al256(1) == 256 && nvfp4r_al256(256) == 256 && nvfp4r_al256(257) == 512, "al256");
    printf("layout constants: P(2304,2304)=%zu P(2304,1152)=%zu\n", nvfp4r_packed_bytes(2304, 2304),
           nvfp4r_packed_bytes(2304, 1152));
}

// Every (n, g, kk) must map to a distinct nibble inside the W region.
static void check_w_bijection(int N, int K) {
    const size_t nwords = (size_t) N * K / 8;
    std::vector<uint8_t> seen(nwords * 8, 0);
    for (int n = 0; n < N; n++) {
        for (int k = 0; k < K; k++) {
            const size_t w = nvfp4r_w_word(K, n, k / 16, k % 16);
            const int j = nvfp4r_w_shift(k % 16) / 4;
            CHECK(w < nwords, "word index out of range");
            const size_t nib = w * 8 + (size_t) j;
            CHECK(nib < nwords * 8 && !seen[nib], "nibble collision n=%d k=%d", n, k);
            if (nib < nwords * 8) {
                seen[nib] = 1;
            }
        }
    }
}

// kMag row 0 (r9700 kernels/r9k_moe_mxfp4a8.hip:59-60): e2m1 code 0..7 -> e4m3 bytes 00,30,38,3c,40,44,48,4c.
static void check_kmag_row0() {
    const uint32_t kMag0[2] = { 0x3c383000u, 0x4c484440u };
    const uint8_t expect[8] = { 0x00, 0x30, 0x38, 0x3c, 0x40, 0x44, 0x48, 0x4c };
    for (int i = 0; i < 8; i++) {
        const uint8_t b = (uint8_t) (kMag0[i / 4] >> (8 * (i % 4)));
        CHECK(b == expect[i], "kMag row0 byte %d = %02x, expected %02x", i, b, expect[i]);
        CHECK(e4m3_decode(b) == kE2M1Mag[i], "e4m3(%02x)=%g != e2m1 %g", b, e4m3_decode(b), kE2M1Mag[i]);
    }
    printf("kMag row 0: e2m1 0..7 -> e4m3 00 30 38 3c 40 44 48 4c\n");
}

int main() {
    check_layout_constants();
    check_kmag_row0();
    check_w_bijection(32, 128);
    check_w_bijection(16, 64);

    // scale byte with bit 7 set must be rejected
    {
        std::vector<block_nvfp4> x(16);
        std::memset(x.data(), 0, x.size() * sizeof(block_nvfp4));
        x[3].d[2] = 0x80;
        std::vector<uint8_t> blob;
        CHECK(!repack_ref(x.data(), 16, 64, 1.0f, blob), "bit-7 scale accepted");
    }

    const int Ns[] = { 16, 32, 2304 };
    const int Ks[] = { 64, 128, 1152, 2304 };
    const float scale2s[] = { 1.0f, 0.0371f, 1234.5f };
    std::mt19937 rng(20261122u);

    printf("cases:\n");
    for (int N : Ns) {
        for (int K : Ks) {
            const std::vector<block_nvfp4> x = make_blocks(N, K, rng);
            for (float s2 : scale2s) {
                run_case(N, K, s2, x);
            }
        }
    }

    if (g_fail == 0) {
        printf("ALL PASS\n");
        return 0;
    }
    printf("FAILURES: %d\n", g_fail);
    return 1;
}
