// test-ml8-3 — ml8-3 weight type (3-bit centroid idx, 8-entry e4m3 LUT per K-group).
//
// Validates:
//   a) golden bytes for a fixed index pattern packed with ml8_3_set_idx
//   b) ml8_3_set_idx / ml8_3_get_idx round trip for every element and index,
//      with the other elements of the block left unchanged
//   c) dequantize_row_ml8_3_with_lut over 3 blocks (distinct LUT per group)
//      equals a naive per-element reference exactly
//   d) CPU graph: ggml_ml8_mul_mat with ML8_3 w [K=256, N=48] matches a naive
//      float reference for M = 1 and 7
//   e) ggml_ml8_get_rows on ML8_3 [K=128, N=10] for rows {0, 3, 9}
//
// The reference e4m3 decoder below is written independently of the LUT used by
// the implementation. Pure CPU, no GPU required.

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-ml8.h"
#include "ggml-quants.h"
#include "ggml-common.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static int n_failures = 0;

// Independent OCP e4m3fn decode (bias 7, S.1111.111 = NaN, no inf).
static float ref_e4m3(uint8_t b) {
    const int   s = (b >> 7) & 1;
    const int   e = (b >> 3) & 0xF;
    const int   m = b & 0x7;
    if (e == 0xF && m == 0x7) {
        return NAN;
    }
    float v;
    if (e == 0) {
        v = std::ldexp((float) m / 8.0f, -6);
    } else {
        v = std::ldexp(1.0f + (float) m / 8.0f, e - 7);
    }
    return s ? -v : v;
}

// Deterministic LCG so the test is reproducible.
struct rng_t {
    uint64_t state;
    explicit rng_t(uint64_t seed) : state(seed) {}
    uint32_t next() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return (uint32_t) (state >> 33);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * ((float) (next() & 0xFFFFFF) / (float) 0x1000000);
    }
};

// A finite, NORMAL-range e4m3 byte derived from (g, j). The exponent field is
// kept in 1..14 so the value is never subnormal or NaN. Known pre-existing
// issue: the shared e4m3 LUT builder (ggml-turbo-quant.c, subnormal branch) is
// off by 2x for subnormal bytes (0x00..0x07 and 0x80..0x87); it is also used by
// ML8_4, so it is deliberately not changed here. See the report for ml8-3.
static uint8_t lut_byte(int g, int j) {
    const int e = 1 + ((g * 5 + j * 3) % 14);
    const int m = (g * 3 + j * 5) % 8;
    const int s = (g + j) & 1;
    return (uint8_t) ((s << 7) | (e << 3) | m);
}

static void check_eq_int(const char * label, int got, int expected) {
    if (got != expected) {
        std::printf("  [FAIL] %s: got=%d expected=%d\n", label, got, expected);
        n_failures++;
    }
}

static void check_bytes(const char * label, const uint8_t * got, const uint8_t * expected, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (got[i] != expected[i]) {
            std::printf("  [FAIL] %s[%zu]: got=0x%02X expected=0x%02X\n", label, i, got[i], expected[i]);
            n_failures++;
            return;
        }
    }
    std::printf("  [ ok ] %s matches (%zu bytes)\n", label, n);
}

// Pack the idx(e) = (e*5 + (e>>3)*3 + 1) % 8 pattern into a block.
static void pattern_block(block_ml8_3 * b, float scale) {
    std::memset(b, 0, sizeof(*b));
    b->scale = scale;
    for (int e = 0; e < QK_ML8; e++) {
        ml8_3_set_idx(b, e, (e * 5 + (e >> 3) * 3 + 1) % 8);
    }
}

static void test_layout_and_golden(void) {
    std::printf("\n# test_layout_and_golden\n");
    static_assert(sizeof(block_ml8_3) == 28, "block_ml8_3 must be 28 bytes");

    block_ml8_3 b;
    pattern_block(&b, 2.0f);

    static const uint8_t exp_lo[16] = {
        0x39, 0x39, 0xe4, 0xe4, 0x93, 0x93, 0x4e, 0x4e,
        0x39, 0x39, 0xe4, 0xe4, 0x93, 0x93, 0x4e, 0x4e,
    };
    static const uint8_t exp_hi[8] = {
        0xd2, 0xa5, 0x4b, 0x96, 0x2d, 0x5a, 0xb4, 0x69,
    };
    check_bytes("lo plane", b.lo, exp_lo, sizeof(exp_lo));
    check_bytes("hi plane", b.hi, exp_hi, sizeof(exp_hi));

    const uint8_t * raw = (const uint8_t *) &b;
    static const uint8_t exp_scale[4] = { 0x00, 0x00, 0x00, 0x40 };  // 2.0f, little-endian
    check_bytes("raw scale bytes", raw, exp_scale, sizeof(exp_scale));
}

static void test_set_get_roundtrip(void) {
    std::printf("\n# test_set_get_roundtrip\n");
    block_ml8_3 base;
    pattern_block(&base, 1.0f);

    int n_bad = 0;
    for (int e = 0; e < QK_ML8; e++) {
        for (int idx = 0; idx < 8; idx++) {
            block_ml8_3 b = base;
            ml8_3_set_idx(&b, e, idx);
            if (ml8_3_get_idx(&b, e) != idx) {
                n_bad++;
                continue;
            }
            for (int o = 0; o < QK_ML8; o++) {
                if (o != e && ml8_3_get_idx(&b, o) != ml8_3_get_idx(&base, o)) {
                    n_bad++;
                    break;
                }
            }
            if (b.scale != base.scale) {
                n_bad++;
            }
        }
    }
    check_eq_int("set/get round trip failures over 64 elements x 8 indices", n_bad, 0);
    std::printf("  [ ok ] round trip checked for 512 (element, index) pairs\n");
}

static void test_dequant_with_lut(void) {
    std::printf("\n# test_dequant_with_lut\n");
    constexpr int64_t n_groups = 3;
    constexpr int64_t K        = n_groups * QK_ML8;

    rng_t rng(0x5EEDull);
    std::vector<block_ml8_3> blocks(n_groups);
    const float scales[n_groups] = { 0.5f, -1.25f, 3.0f };
    for (int64_t g = 0; g < n_groups; g++) {
        std::memset(&blocks[g], 0, sizeof(block_ml8_3));
        blocks[g].scale = scales[g];
        for (int e = 0; e < QK_ML8; e++) {
            ml8_3_set_idx(&blocks[g], e, (int) (rng.next() % 8));
        }
    }

    std::vector<uint8_t> lut(n_groups * 8);
    for (int64_t g = 0; g < n_groups; g++) {
        for (int j = 0; j < 8; j++) {
            lut[g * 8 + j] = lut_byte((int) g, j);
        }
    }

    std::vector<float> y(K, 0.0f);
    dequantize_row_ml8_3_with_lut(blocks.data(), lut.data(), y.data(), K);

    int n_bad = 0;
    for (int64_t k = 0; k < K; k++) {
        const int64_t g   = k / QK_ML8;
        const int     e   = (int) (k % QK_ML8);
        const int     idx = ml8_3_get_idx(&blocks[g], e);
        const float   ref = ref_e4m3(lut[g * 8 + idx]) * blocks[g].scale;
        if (y[k] != ref) {
            if (n_bad < 5) {
                std::printf("  [FAIL] k=%lld: got=%.9g ref=%.9g\n", (long long) k, y[k], ref);
            }
            n_bad++;
        }
    }
    check_eq_int("dequant_with_lut mismatches vs naive reference (K=192)", n_bad, 0);
}

// Build a random ML8_3 weight [K, N], centroid sidecar [8, K/64] and an f32 input
// [K, M]; run ggml_ml8_mul_mat on CPU and compare against a naive reference.
static void test_graph_mul_mat(int64_t M) {
    std::printf("\n# test_graph_mul_mat (K=256, N=48, M=%lld)\n", (long long) M);
    constexpr int64_t K = 256;
    constexpr int64_t N = 48;
    const int64_t n_groups = K / QK_ML8;

    struct ggml_init_params ip {};
    ip.mem_size   = 32 * 1024 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = false;
    struct ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        std::printf("  [FAIL] ggml_init returned NULL\n");
        n_failures++;
        return;
    }

    struct ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_ML8_3,   K, N);
    struct ggml_tensor * cen = ggml_new_tensor_2d(ctx, GGML_TYPE_F8_E4M3, 8, n_groups);
    struct ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,     K, M);
    if (!w || !cen || !x) {
        std::printf("  [FAIL] tensor allocation returned NULL\n");
        n_failures++;
        ggml_free(ctx);
        return;
    }

    rng_t rng(0xABCDEFull + (uint64_t) M);
    block_ml8_3 * wb = (block_ml8_3 *) w->data;
    for (int64_t n = 0; n < N; n++) {
        for (int64_t g = 0; g < n_groups; g++) {
            block_ml8_3 * b = &wb[n * n_groups + g];
            std::memset(b, 0, sizeof(*b));
            b->scale = rng.uniform(-2.0f, 2.0f);
            for (int e = 0; e < QK_ML8; e++) {
                ml8_3_set_idx(b, e, (int) (rng.next() % 8));
            }
        }
    }

    uint8_t * lut = (uint8_t *) cen->data;
    for (int64_t g = 0; g < n_groups; g++) {
        for (int j = 0; j < 8; j++) {
            lut[g * 8 + j] = lut_byte((int) g + 3, j);
        }
    }

    float * xd = (float *) x->data;
    for (int64_t i = 0; i < K * M; i++) {
        xd[i] = rng.uniform(-1.0f, 1.0f);
    }

    struct ggml_tensor * y = ggml_ml8_mul_mat(ctx, w, cen, x);
    if (!y || y->ne[0] != N || y->ne[1] != M) {
        std::printf("  [FAIL] ggml_ml8_mul_mat output shape wrong\n");
        n_failures++;
        ggml_free(ctx);
        return;
    }

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_status st = ggml_graph_compute_with_ctx(ctx, gf, 4);
    if (st != GGML_STATUS_SUCCESS) {
        std::printf("  [FAIL] graph compute status=%d\n", (int) st);
        n_failures++;
        ggml_free(ctx);
        return;
    }

    // Naive reference: dequantize each weight element, accumulate in double.
    const float * yd = (const float *) y->data;
    int n_bad = 0;
    double max_rel = 0.0;
    for (int64_t m = 0; m < M; m++) {
        for (int64_t n = 0; n < N; n++) {
            double acc = 0.0;
            for (int64_t k = 0; k < K; k++) {
                const int64_t g   = k / QK_ML8;
                const int     e   = (int) (k % QK_ML8);
                const block_ml8_3 * b = &wb[n * n_groups + g];
                const int idx = ml8_3_get_idx(b, e);
                const float wv = ref_e4m3(lut[g * 8 + idx]) * b->scale;
                acc += (double) wv * (double) xd[m * K + k];
            }
            const double got = (double) yd[m * N + n];
            const double tol = 1e-4 * std::fmax(1.0, std::fabs(acc));
            const double rel = std::fabs(got - acc) / std::fmax(1.0, std::fabs(acc));
            if (rel > max_rel) max_rel = rel;
            if (std::fabs(got - acc) > tol) {
                if (n_bad < 5) {
                    std::printf("  [FAIL] y[m=%lld,n=%lld]: got=%.7g ref=%.7g\n",
                                (long long) m, (long long) n, got, acc);
                }
                n_bad++;
            }
        }
    }
    std::printf("  max relative error = %.3g\n", max_rel);
    check_eq_int("ml8_3 mul_mat mismatches (rel tol 1e-4)", n_bad, 0);

    ggml_free(ctx);
}

static void test_graph_get_rows(void) {
    std::printf("\n# test_graph_get_rows (K=128, N=10, rows {0,3,9})\n");
    constexpr int64_t K = 128;
    constexpr int64_t N = 10;
    const int64_t n_groups = K / QK_ML8;

    struct ggml_init_params ip {};
    ip.mem_size   = 16 * 1024 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = false;
    struct ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        std::printf("  [FAIL] ggml_init returned NULL\n");
        n_failures++;
        return;
    }

    struct ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_ML8_3,   K, N);
    struct ggml_tensor * cen = ggml_new_tensor_2d(ctx, GGML_TYPE_F8_E4M3, 8, n_groups);
    struct ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 3);

    rng_t rng(0x9E77ull);
    block_ml8_3 * wb = (block_ml8_3 *) w->data;
    for (int64_t n = 0; n < N; n++) {
        for (int64_t g = 0; g < n_groups; g++) {
            block_ml8_3 * b = &wb[n * n_groups + g];
            std::memset(b, 0, sizeof(*b));
            b->scale = rng.uniform(-1.5f, 1.5f);
            for (int e = 0; e < QK_ML8; e++) {
                ml8_3_set_idx(b, e, (int) (rng.next() % 8));
            }
        }
    }
    uint8_t * lut = (uint8_t *) cen->data;
    for (int64_t g = 0; g < n_groups; g++) {
        for (int j = 0; j < 8; j++) {
            lut[g * 8 + j] = lut_byte((int) g + 1, j);
        }
    }
    const int32_t rows[3] = { 0, 3, 9 };
    std::memcpy(ids->data, rows, sizeof(rows));

    struct ggml_tensor * y = ggml_ml8_get_rows(ctx, w, cen, ids);
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_status st = ggml_graph_compute_with_ctx(ctx, gf, 2);
    if (st != GGML_STATUS_SUCCESS) {
        std::printf("  [FAIL] graph compute status=%d\n", (int) st);
        n_failures++;
        ggml_free(ctx);
        return;
    }

    const float * yd = (const float *) y->data;
    int n_bad = 0;
    for (int r = 0; r < 3; r++) {
        for (int64_t k = 0; k < K; k++) {
            const int64_t g   = k / QK_ML8;
            const int     e   = (int) (k % QK_ML8);
            const block_ml8_3 * b = &wb[rows[r] * n_groups + g];
            const int idx = ml8_3_get_idx(b, e);
            const float ref = ref_e4m3(lut[g * 8 + idx]) * b->scale;
            if (yd[r * K + k] != ref) {
                if (n_bad < 5) {
                    std::printf("  [FAIL] row %d k=%lld: got=%.9g ref=%.9g\n",
                                rows[r], (long long) k, yd[r * K + k], ref);
                }
                n_bad++;
            }
        }
    }
    check_eq_int("ml8_3 get_rows mismatches vs naive dequant", n_bad, 0);

    ggml_free(ctx);
}

int main(void) {
    std::printf("# test-ml8-3: ml8-3 weight type (MAD-223 ml8 family)\n");
    test_layout_and_golden();
    test_set_get_roundtrip();
    test_dequant_with_lut();
    test_graph_mul_mat(1);
    test_graph_mul_mat(7);
    test_graph_get_rows();

    if (n_failures) {
        std::printf("\n%d FAILURE(S)\n", n_failures);
        return 1;
    }
    std::printf("\nALL PASSED\n");
    return 0;
}
