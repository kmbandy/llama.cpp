// test-e4m3-decoders — exhaustive check of the CPU OCP e4m3fn (fp8 E4M3) codecs.
//
// Reference (OCP e4m3fn, no infinities, S.1111.111 = NaN):
//   e == 0 : (-1)^s * m * 2^-9                  (subnormal)
//   e == 15, m == 7 : NaN
//   otherwise : (-1)^s * (1 + m/8) * 2^(e-7)
//
// Decoders checked over all 256 bytes:
//   - dequantize_row_f8_e4m3     (ggml-turbo-quant.c g_fp8_e4m3_lut)
//   - dequantize_row_ml8_fp8     (block scale * e4m3 byte, scale 1 and 1/8)
//   - dequantize_row_fp8_b128    (block scale * e4m3 byte, scale 1 and 1/8)
// Encoder checked:
//   - quantize_row_f8_e4m3_ref   (round-to-nearest-even, saturate at +-448 incl. +-inf, NaN -> S.1111.111)
//     exact round trip of every finite code, every rounding midpoint (ties to even code),
//     the one-ulp neighbours of every midpoint, saturation, and a seeded random sweep.
//
// Pure C++, no GPU. Prints "CPU E4M3 DECODERS OK" and exits 0 on success.

#include "ggml.h"
#include "ggml-quants.h"
#include "ggml-common.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

// upstream's F8_E4M3 helpers take ggml_fp8_e4m3_t (a one-byte struct); these tests work on raw bytes
static inline void dequantize_row_f8_e4m3(const uint8_t * x, float * y, int64_t k) {
    dequantize_row_f8_e4m3(reinterpret_cast<const ggml_fp8_e4m3_t *>(x), y, k);
}
static inline void quantize_row_f8_e4m3_ref(const float * x, uint8_t * y, int64_t k) {
    quantize_row_f8_e4m3_ref(x, reinterpret_cast<ggml_fp8_e4m3_t *>(y), k);
}

static int n_fail = 0;

// Exact reference decode (double precision, every value is exact).
static double ref_decode(uint8_t c) {
    const int    s = (c >> 7) & 1;
    const int    e = (c >> 3) & 0xF;
    const int    m = c & 0x7;
    if (e == 15 && m == 7) {
        return std::nan("");
    }
    const double v = (e == 0) ? (double) m * std::ldexp(1.0, -9)
                              : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
    return s ? -v : v;
}

// Exact reference encode: nearest finite e4m3 magnitude, ties to even code, saturate at 448
// (+-inf saturates to +-448 like any other out-of-range value; only NaN maps to S.1111.111).
static uint8_t ref_encode(float x) {
    if (std::isnan(x)) {
        return (uint8_t) ((std::signbit(x) ? 0x80u : 0x00u) | 0x7Fu);
    }
    const uint8_t sign = std::signbit(x) ? 0x80u : 0x00u;
    const double  a    = std::fabs((double) x);
    if (a >= 448.0) {
        return (uint8_t) (sign | 0x7Eu);
    }
    int    best   = 0;
    double best_d = a;  // distance to code 0 (value 0)
    for (int c = 1; c <= 0x7E; ++c) {
        const double d = std::fabs(a - ref_decode((uint8_t) c));
        if (d < best_d || (d == best_d && (c & 1) == 0)) {
            best_d = d;
            best   = c;
        }
    }
    return (uint8_t) (sign | best);
}

static void report(const char * what, bool ok, const char * detail) {
    if (!ok) {
        std::printf("  [FAIL] %s: %s\n", what, detail);
        n_fail++;
    }
}

static void test_decode_lut_all_bytes(void) {
    std::printf("\n# dequantize_row_f8_e4m3: all 256 bytes\n");
    std::vector<uint8_t> bytes(256);
    for (int i = 0; i < 256; ++i) bytes[i] = (uint8_t) i;
    std::vector<float> got(256);
    dequantize_row_f8_e4m3(bytes.data(), got.data(), 256);
    int bad = 0;
    for (int i = 0; i < 256; ++i) {
        const double want = ref_decode((uint8_t) i);
        const bool   ok   = std::isnan(want) ? std::isnan(got[i]) : (double) got[i] == want && (std::signbit(got[i]) == std::signbit(want));
        if (!ok) {
            std::printf("  byte 0x%02x: got=%.9g want=%.9g\n", i, got[i], want);
            bad++;
        }
    }
    std::printf("  checked 256 bytes, %d mismatches\n", bad);
    report("dequantize_row_f8_e4m3 all bytes", bad == 0, "see mismatches above");
}

static void test_decode_subnormal_spot(void) {
    std::printf("\n# subnormal spot values (m * 2^-9)\n");
    // code 0x01..0x07 are 1..7 * 2^-9; 0x08 is the smallest normal, 2^-6.
    uint8_t c[9] = {0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x88};
    float   want[9] = {1.0f/512, 2.0f/512, 3.0f/512, 4.0f/512, 5.0f/512, 6.0f/512, 7.0f/512, 1.0f/64, -1.0f/64};
    float   got[9];
    dequantize_row_f8_e4m3(c, got, 9);
    for (int i = 0; i < 9; ++i) {
        if (got[i] != want[i]) {
            std::printf("  code 0x%02x: got=%.9g want=%.9g\n", c[i], got[i], want[i]);
            n_fail++;
        }
    }
    std::printf("  9 spot values checked\n");
}

// Block decoders: scale * e4m3(byte). Scale is exact in fp16 so the expected value is exact in fp32.
static void test_decode_blocks_all_bytes(void) {
    std::printf("\n# dequantize_row_ml8_fp8 / dequantize_row_fp8_b128: all 256 bytes x 2 scales\n");
    const float scales[2] = {1.0f, 0.125f};
    for (float sc : scales) {
        // ml8_fp8: 8 blocks of 32 covering bytes 0..255 (block b holds bytes 32b..32b+31)
        std::vector<block_ml8_fp8> ml8(8);
        for (int b = 0; b < 8; ++b) {
            ml8[b].scale = ggml_fp32_to_fp16(sc);
            for (int i = 0; i < 32; ++i) ml8[b].qs[i] = (uint8_t) (32 * b + i);
        }
        std::vector<float> y_ml8(256);
        dequantize_row_ml8_fp8(ml8.data(), y_ml8.data(), 256);
        // fp8_b128: 2 blocks of 128 covering bytes 0..255
        std::vector<block_fp8_b128> b128(2);
        for (int b = 0; b < 2; ++b) {
            b128[b].d = ggml_fp32_to_fp16(sc);
            for (int i = 0; i < 128; ++i) b128[b].qs[i] = (uint8_t) (128 * b + i);
        }
        std::vector<float> y_b128(256);
        dequantize_row_fp8_b128(b128.data(), y_b128.data(), 256);

        int bad_ml8 = 0, bad_b128 = 0;
        for (int i = 0; i < 256; ++i) {
            const double want = ref_decode((uint8_t) i) * (double) sc;
            const bool ok_ml8  = std::isnan(want) ? std::isnan(y_ml8[i])  : (double) y_ml8[i]  == want;
            const bool ok_b128 = std::isnan(want) ? std::isnan(y_b128[i]) : (double) y_b128[i] == want;
            if (!ok_ml8)  { bad_ml8++;  std::printf("  ml8_fp8 byte 0x%02x scale %g: got=%.9g want=%.9g\n", i, sc, y_ml8[i], want); }
            if (!ok_b128) { bad_b128++; std::printf("  fp8_b128 byte 0x%02x scale %g: got=%.9g want=%.9g\n", i, sc, y_b128[i], want); }
        }
        std::printf("  scale %g: ml8_fp8 %d mismatches, fp8_b128 %d mismatches\n", sc, bad_ml8, bad_b128);
        report("dequantize_row_ml8_fp8", bad_ml8 == 0, "block decode mismatch");
        report("dequantize_row_fp8_b128", bad_b128 == 0, "block decode mismatch");
    }
}

static void test_encode_roundtrip(void) {
    std::printf("\n# quantize_row_f8_e4m3_ref: decode -> encode round trip, all finite codes\n");
    std::vector<float>   x(256);
    std::vector<uint8_t> codes(256);
    for (int i = 0; i < 256; ++i) x[i] = (float) ref_decode((uint8_t) i);
    // NaN codes are not round-trip targets; replace with 0 and skip them below.
    for (int i = 0; i < 256; ++i) if (std::isnan(x[i])) x[i] = 0.0f;
    quantize_row_f8_e4m3_ref(x.data(), codes.data(), 256);
    int bad = 0;
    for (int i = 0; i < 256; ++i) {
        if (i == 0x7F || i == 0xFF) continue;
        if (codes[i] != (uint8_t) i) {
            // +0 / -0 map to themselves via the sign bit; 0x7F/0xFF were skipped above.
            std::printf("  code 0x%02x: encode(decode)=0x%02x\n", i, codes[i]);
            bad++;
        }
    }
    std::printf("  254 finite codes, %d mismatches\n", bad);
    report("quantize_row_f8_e4m3_ref round trip", bad == 0, "see mismatches above");
}

static void test_encode_midpoints(void) {
    std::printf("\n# quantize_row_f8_e4m3_ref: rounding midpoints, ties to even code\n");
    int bad = 0, n_pts = 0;
    for (int c = 0; c <= 0x7D; ++c) {
        const float lo  = (float) ref_decode((uint8_t) c);
        const float hi  = (float) ref_decode((uint8_t) (c + 1));
        const float mid = 0.5f * (lo + hi);  // exact: <= 6 significant bits
        const uint8_t tie = ((c & 1) == 0) ? (uint8_t) c : (uint8_t) (c + 1);
        const float pts[4] = { mid, -mid, std::nextafter(mid, 0.0f), std::nextafter(mid, 1e30f) };
        const uint8_t want[4] = {
            tie,
            (uint8_t) (tie | 0x80u),
            (uint8_t) c,
            (uint8_t) (c + 1),
        };
        // nextafter(mid, 0) is below the midpoint -> lower code; nextafter(mid, +inf) -> upper code.
        // For the sign-flipped midpoint the expected code carries the sign bit.
        float    xin[4];
        uint8_t  out[4];
        for (int k = 0; k < 4; ++k) xin[k] = pts[k];
        quantize_row_f8_e4m3_ref(xin, out, 4);
        for (int k = 0; k < 4; ++k) {
            n_pts++;
            if (out[k] != want[k]) {
                std::printf("  c=0x%02x x=%.9g: got=0x%02x want=0x%02x\n", c, xin[k], out[k], want[k]);
                bad++;
            }
        }
    }
    std::printf("  %d midpoint probes, %d mismatches\n", n_pts, bad);
    report("quantize_row_f8_e4m3_ref midpoints", bad == 0, "see mismatches above");
}

static void test_encode_special(void) {
    std::printf("\n# quantize_row_f8_e4m3_ref: zero, saturation, non-finite\n");
    const float    xin[] = {0.0f, -0.0f, 448.0f, -448.0f, 460.0f, 1e9f, -1e9f, INFINITY, -INFINITY, NAN,
                            1.0f/1024, -1.0f/1024, 1.0f/512 * 0.9f, 1.0f/64, 1.0f};
    const uint8_t want[] = {0x00,  0x80,  0x7E,  0xFE,  0x7E,  0x7E,  0xFE,  0x7E,  0xFE,  0x7F,
                            0x00,  0x80,  0x01,  0x08,  0x38};
    uint8_t out[sizeof(xin)/sizeof(xin[0])];
    quantize_row_f8_e4m3_ref(xin, out, (int64_t) (sizeof(xin)/sizeof(xin[0])));
    int bad = 0;
    for (size_t i = 0; i < sizeof(xin)/sizeof(xin[0]); ++i) {
        if (out[i] != want[i]) {
            std::printf("  x=%.9g: got=0x%02x want=0x%02x\n", xin[i], out[i], want[i]);
            bad++;
        }
    }
    std::printf("  %zu special probes, %d mismatches\n", sizeof(xin)/sizeof(xin[0]), bad);
    report("quantize_row_f8_e4m3_ref special values", bad == 0, "see mismatches above");
}

static void test_encode_random(void) {
    std::printf("\n# quantize_row_f8_e4m3_ref: random sweep vs exact reference\n");
    std::mt19937 rng(0x0e43u);
    std::uniform_real_distribution<double> ulog(-14.0, 10.0);  // covers subnormals and saturation
    const int N = 1 << 19;
    std::vector<float>   x(N);
    std::vector<uint8_t> out(N);
    for (int i = 0; i < N; ++i) {
        const double mag = std::pow(2.0, ulog(rng));
        x[i] = (float) ((rng() & 1) ? -mag : mag);
    }
    quantize_row_f8_e4m3_ref(x.data(), out.data(), N);
    int bad = 0;
    for (int i = 0; i < N; ++i) {
        const uint8_t want = ref_encode(x[i]);
        if (out[i] != want) {
            if (bad < 10) std::printf("  x=%.9g: got=0x%02x want=0x%02x\n", x[i], out[i], want);
            bad++;
        }
    }
    std::printf("  %d random inputs, %d mismatches\n", N, bad);
    report("quantize_row_f8_e4m3_ref random sweep", bad == 0, "see mismatches above");
}

int main(void) {
    std::printf("# CPU OCP e4m3fn decoders and encoder, exhaustive vs exact reference\n");
    test_decode_lut_all_bytes();
    test_decode_subnormal_spot();
    test_decode_blocks_all_bytes();
    test_encode_roundtrip();
    test_encode_midpoints();
    test_encode_special();
    test_encode_random();
    if (n_fail) {
        std::printf("\nCPU E4M3 DECODERS FAILED: %d check group(s)\n", n_fail);
        return 1;
    }
    std::printf("\nCPU E4M3 DECODERS OK\n");
    return 0;
}
