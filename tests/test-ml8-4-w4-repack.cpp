// CPU check of the ml8-4 -> form-5 w4 repack (ggml/src/ggml-cuda/r4d-moe/ml8_4_w4_repack.h).
// Emulates the GPU kernel's w4_e4m3 byte-permute dequant (r4d_moe.hip) on the repacked
// buffers only, and compares against dequantize_row_ml8_4_with_lut on the original data.

#include "../ggml/src/ggml-cuda/r4d-moe/ml8_4_w4_repack.h"
#include "ggml-common.h"
#include "ggml-quants.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int g_failures = 0;

static void check(bool ok, const char * name) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) g_failures++;
}

// ---- v_perm_b32 emulator: {src0:src1} as 64-bit, src1 bytes 0-3, src0 bytes 4-7 ----
static uint32_t emu_perm(uint32_t src0, uint32_t src1, uint32_t sel) {
    const uint64_t v = ((uint64_t) src0 << 32) | src1;
    uint32_t out = 0;
    for (int i = 0; i < 4; i++) {
        const uint32_t s = (sel >> (8 * i)) & 0xFFu;
        if (s > 7) {
            std::fprintf(stderr, "emu_perm: selector %u outside 0..7 not used by w4_e4m3\n", s);
            std::abort();
        }
        const uint32_t byte = (uint32_t) ((v >> (8 * s)) & 0xFFu);
        out |= byte << (8 * i);
    }
    return out;
}

// w4_e4m3 from r4d_moe.hip, literal: nib has one 4-bit index per byte, tab = 16 E4M3 bytes as 4 dwords.
static uint32_t emu_w4_e4m3(uint32_t nib, const uint32_t tab[4]) {
    const uint32_t m   = nib & 0x07070707u;
    const uint32_t lo  = emu_perm(tab[1], tab[0], m);
    const uint32_t hi  = emu_perm(tab[3], tab[2], m);
    const uint32_t sel = 0x03020100u + ((nib & 0x08080808u) >> 1);
    return emu_perm(hi, lo, sel);
}

// Independent OCP E4M3fn decode (bias 7, no inf, S.1111.111 = NaN).
static float e4m3_decode_ref(uint8_t x) {
    const int s = (x >> 7) & 1;
    const int e = (x >> 3) & 0xF;
    const int m = x & 0x7;
    if (e == 0xF && m == 7) return std::nanf("");
    double v = (e == 0) ? std::ldexp(m / 8.0, -6) : std::ldexp(1.0 + m / 8.0, e - 7);
    return (float) (s ? -v : v);
}

static float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static float round_to_bf16(float f) {
    return bf16_to_f32(ml8_4_w4_f32_to_bf16_rne(f));
}

static bool bits_equal(float a, float b) {
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}

// Random valid E4M3 byte (avoid NaN 0x7F / 0xFF).
static uint8_t rand_e4m3(std::mt19937 & rng) {
    std::uniform_int_distribution<int> d(0, 255);
    for (;;) {
        const uint8_t v = (uint8_t) d(rng);
        if (v != 0x7F && v != 0xFF) return v;
    }
}

struct Expert {
    int64_t K, N;
    std::vector<block_ml8_4> blocks;   // [N * K/64]
    std::vector<uint8_t>     lut;      // [K/64 * 16] (the "tables" buffer, unchanged)
    std::vector<uint8_t>     codes;    // repacked [N * K/2]
    std::vector<uint16_t>    scales;   // repacked [N * K/64] bf16
};

// mode 0: random float scales; mode 1: scales exactly representable in bf16; mode 2: scale = 1.
static Expert make_expert(std::mt19937 & rng, int64_t K, int64_t N, int mode) {
    Expert ex;
    ex.K = K;
    ex.N = N;
    const int64_t ng = K / 64;
    ex.blocks.resize((size_t) (N * ng));
    ex.lut.resize((size_t) (ng * 16));
    ex.codes.assign((size_t) (N * K / 2), 0xAA);
    ex.scales.assign((size_t) (N * ng), 0xDEAD);
    for (auto & b : ex.lut) b = rand_e4m3(rng);
    std::uniform_real_distribution<float> sd(-2.0f, 2.0f);
    std::uniform_int_distribution<int> qd(0, 255);
    for (auto & b : ex.blocks) {
        float s = mode == 2 ? 1.0f : sd(rng);
        if (mode == 1) s = round_to_bf16(s);
        b.scale = s;
        for (auto & q : b.qs) q = (uint8_t) qd(rng);
    }
    ml8_4_repack_expert_w4(ex.blocks.data(), K, N, ex.codes.data(), ex.scales.data());
    return ex;
}

// Emulated kernel: reads codes / scales / tables ONLY from the repacked buffers.
static std::vector<float> emu_dequant(const Expert & ex) {
    const int64_t K = ex.K, N = ex.N, ng = K / 64;
    std::vector<float> w((size_t) (N * K));
    for (int64_t n = 0; n < N; n++) {
        for (int64_t g = 0; g < ng; g++) {
            // table for K-group g: 16 bytes -> 4 little-endian dwords (entry j = byte j)
            uint32_t tab[4];
            for (int q = 0; q < 4; q++) {
                const uint8_t * t = &ex.lut[(size_t) (16 * g + 4 * q)];
                tab[q] = (uint32_t) t[0] | ((uint32_t) t[1] << 8) | ((uint32_t) t[2] << 16) | ((uint32_t) t[3] << 24);
            }
            const float scale = bf16_to_f32(ex.scales[(size_t) (n * ng + g)]);
            for (int64_t k0 = 64 * g; k0 < 64 * g + 64; k0 += 8) {
                const uint8_t * c = &ex.codes[(size_t) (n * K / 2 + k0 / 2)];
                const uint32_t d = (uint32_t) c[0] | ((uint32_t) c[1] << 8) |
                                   ((uint32_t) c[2] << 16) | ((uint32_t) c[3] << 24);
                const uint32_t o_lo = emu_w4_e4m3(d & 0x0F0F0F0Fu, tab);          // elements k0+0..3
                const uint32_t o_hi = emu_w4_e4m3((d >> 4) & 0x0F0F0F0Fu, tab);   // elements k0+4..7
                for (int b = 0; b < 4; b++) {
                    const uint8_t e_lo = (uint8_t) (o_lo >> (8 * b));
                    const uint8_t e_hi = (uint8_t) (o_hi >> (8 * b));
                    w[(size_t) (n * K + k0 + b)]     = e4m3_decode_ref(e_lo) * scale;
                    w[(size_t) (n * K + k0 + b + 4)] = e4m3_decode_ref(e_hi) * scale;
                }
            }
        }
    }
    return w;
}

// Reference: dequantize_row_ml8_4_with_lut on the original blocks.
static std::vector<float> ref_dequant(const Expert & ex) {
    const int64_t K = ex.K, N = ex.N, ng = K / 64;
    std::vector<float> w((size_t) (N * K));
    for (int64_t n = 0; n < N; n++) {
        dequantize_row_ml8_4_with_lut(&ex.blocks[(size_t) (n * ng)], ex.lut.data(), &w[(size_t) (n * K)], K);
    }
    return w;
}

// Relative error bound on each element: bf16 scale is within 2^-8 relative;
// slack 2^-22 for the fp32 product rounding.
static const double kElemRelTol = 1.0 / 256.0 + 1.0 / (1 << 22);

static bool compare_elements(const Expert & ex, const std::vector<float> & emu,
                             const std::vector<float> & ref, bool exact, const char * tag) {
    const int64_t ng = ex.K / 64;
    int64_t bad = 0;
    double worst = 0.0;
    for (int64_t n = 0; n < ex.N; n++) {
        for (int64_t k = 0; k < ex.K; k++) {
            const float e = emu[(size_t) (n * ex.K + k)];
            const float r = ref[(size_t) (n * ex.K + k)];
            if (exact) {
                if (!bits_equal(e, r)) bad++;
            } else {
                const double err = std::fabs((double) e - (double) r);
                const double mag = std::fabs((double) r);
                if (mag == 0.0) { if (err != 0.0) bad++; continue; }
                const double rel = err / mag;
                if (rel > worst) worst = rel;
                if (rel > kElemRelTol) bad++;
            }
        }
    }
    // scale check: repacked bf16 vs block scale, rel <= 2^-8
    if (!exact) {
        for (int64_t n = 0; n < ex.N; n++) {
            for (int64_t g = 0; g < ng; g++) {
                const float s = ex.blocks[(size_t) (n * ng + g)].scale;
                const float sb = bf16_to_f32(ex.scales[(size_t) (n * ng + g)]);
                if (s != 0.0f && std::fabs((double) sb - s) / std::fabs((double) s) > 1.0 / 256.0) bad++;
            }
        }
    }
    std::printf("    %s: elements=%lld bad=%lld worst_rel=%.3e\n", tag,
                (long long) (ex.N * ex.K), (long long) bad, worst);
    return bad == 0;
}

static bool gemv_check(const Expert & ex, std::mt19937 & rng, const char * tag) {
    std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
    std::vector<float> x((size_t) ex.K);
    for (auto & v : x) v = xd(rng);
    const std::vector<float> emu = emu_dequant(ex);
    const std::vector<float> ref = ref_dequant(ex);
    std::vector<double> ye((size_t) ex.N), yr((size_t) ex.N);
    for (int64_t n = 0; n < ex.N; n++) {
        double se = 0.0, sr = 0.0;
        for (int64_t k = 0; k < ex.K; k++) {
            se += (double) emu[(size_t) (n * ex.K + k)] * x[(size_t) k];
            sr += (double) ref[(size_t) (n * ex.K + k)] * x[(size_t) k];
        }
        ye[(size_t) n] = se;
        yr[(size_t) n] = sr;
    }
    double num = 0.0, den = 0.0;
    for (int64_t n = 0; n < ex.N; n++) {
        const double d = ye[(size_t) n] - yr[(size_t) n];
        num += d * d;
        den += yr[(size_t) n] * yr[(size_t) n];
    }
    const double rel = std::sqrt(num / den);
    std::printf("    %s GEMV: ||dy||/||y|| = %.3e\n", tag, rel);
    return rel <= 1e-2;
}

static bool exhaustive_e4m3_check(std::mt19937 & rng) {
    // K = 1024 (16 K-groups). LUT bytes cover all 254 non-NaN E4M3 values; every nibble index
    // 0..15 is used in every group.
    const int64_t K = 1024, N = 1;
    Expert ex;
    ex.K = K;
    ex.N = N;
    ex.blocks.resize(16);
    ex.lut.resize(256);
    std::vector<uint8_t> all;
    for (int v = 0; v < 256; v++) if (v != 0x7F && v != 0xFF) all.push_back((uint8_t) v);
    std::shuffle(all.begin(), all.end(), rng);
    for (size_t i = 0; i < 256; i++) ex.lut[i] = all[i % all.size()];  // 254 values, 2 repeated
    for (int g = 0; g < 16; g++) {
        ex.blocks[(size_t) g].scale = 1.0f;
        for (int i = 0; i < 32; i++) {
            ex.blocks[(size_t) g].qs[i] = (uint8_t) (((2 * i) & 15) | (((2 * i + 1) & 15) << 4));
        }
    }
    ex.codes.assign((size_t) (K / 2), 0);
    ex.scales.assign(16, 0);
    ml8_4_repack_expert_w4(ex.blocks.data(), K, N, ex.codes.data(), ex.scales.data());
    const std::vector<float> emu = emu_dequant(ex);
    int64_t bad = 0;
    for (int64_t k = 0; k < K; k++) {
        const int64_t g = k / 64, e = k % 64;
        const uint8_t byte = ex.blocks[(size_t) g].qs[e >> 1];
        const uint8_t idx = (e & 1) ? (uint8_t) (byte >> 4) : (uint8_t) (byte & 15);
        const uint8_t code = ex.lut[(size_t) (16 * g + idx)];
        const float want = e4m3_decode_ref(code);  // scale = 1
        if (!bits_equal(emu[(size_t) k], want)) bad++;
    }
    // Cross-check the decode against the library's LUT for the same bytes.
    const std::vector<float> ref = ref_dequant(ex);
    for (int64_t k = 0; k < K; k++) if (!bits_equal(ref[(size_t) k], emu[(size_t) k])) bad++;
    std::printf("    exhaustive E4M3 lookup: elements=%lld bad=%lld\n", (long long) K, (long long) bad);
    return bad == 0;
}

int main() {
    std::mt19937 rng(0x6d6c3834u);  // "ml84"
    static const struct { int64_t K, N; } shapes[] = { {2560, 1280}, {640, 2560} };

    // Layout unit check: codes byte packing for one known block.
    {
        Expert ex = make_expert(rng, 64, 1, 2);
        bool ok = true;
        for (int b = 0; b < 4; b++) {
            const int lo_k = b, hi_k = b + 4;
            auto idx = [&](int k) {
                const uint8_t byte = ex.blocks[0].qs[k >> 1];
                return (k & 1) ? (byte >> 4) : (byte & 15);
            };
            const uint8_t want = (uint8_t) (idx(lo_k) | (idx(hi_k) << 4));
            ok = ok && ex.codes[(size_t) b] == want;
        }
        check(ok, "codes byte packing (k0=0, byte b = elements b | b+4 << 4)");
    }

    check(exhaustive_e4m3_check(rng), "all 254 non-NaN E4M3 values through permute path");

    for (const auto & sh : shapes) {
        std::printf("shape K=%lld N=%lld\n", (long long) sh.K, (long long) sh.N);
        Expert ex_exact_scale = make_expert(rng, sh.K, sh.N, 1);
        check(compare_elements(ex_exact_scale, emu_dequant(ex_exact_scale), ref_dequant(ex_exact_scale),
                               true, "bf16-exact scales, bit-exact"),
              "bit-exact match (bf16-representable scales)");

        Expert ex_unit = make_expert(rng, sh.K, sh.N, 2);
        check(compare_elements(ex_unit, emu_dequant(ex_unit), ref_dequant(ex_unit),
                               true, "scale=1, bit-exact"),
              "E4M3 lookup bit-exact (scale=1)");

        Expert ex_rand = make_expert(rng, sh.K, sh.N, 0);
        check(compare_elements(ex_rand, emu_dequant(ex_rand), ref_dequant(ex_rand),
                               false, "random fp32 scales, rel <= 2^-8"),
              "random scales, bf16 relative error <= 2^-8");
        check(gemv_check(ex_rand, rng, "random scales"), "GEMV rel norm error <= 1e-2");
    }

    std::printf("%s (%d failure(s))\n", g_failures ? "FAIL" : "PASS", g_failures);
    return g_failures ? 1 : 0;
}
