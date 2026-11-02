// test-ml8-3-registry — ML8_3 dense weights through the ml8 registry dispatch.
//
// A CPU graph built by build_ml8_or_mul_mat on an ML8_3 weight with an 8-wide
// F8_E4M3 centroid sidecar must emit GGML_OP_ML8_MUL_MAT and match a naive
// dequant reference within 1e-4 relative.
//
// The default dispatch quantizes the activation to e4m3 first (GGML_OP_FP8_QUANT_ROT),
// which cannot meet a 1e-4 tolerance against an f32 reference, so this test selects
// MT_ML8_4_ACT=legacy (raw F32 activation straight into GGML_OP_ML8_MUL_MAT). That
// switch is read once per process, so it is set before the first dispatch call.
// The default-path structure for ML8_3 is covered by test-ml8-registry (Case F).
//
// Pure CPU, no GPU required.

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-ml8.h"
#include "ggml-quants.h"
#include "ggml-common.h"
#include "llama-ml8-registry.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static int n_failures = 0;

// Independent OCP e4m3fn decode (bias 7, S.1111.111 = NaN, no inf).
static float ref_e4m3(uint8_t b) {
    const int s = (b >> 7) & 1;
    const int e = (b >> 3) & 0xF;
    const int m = b & 0x7;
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

// Normal-range e4m3 bytes only (see test-ml8-3.cpp for the subnormal LUT caveat).
static uint8_t lut_byte(int g, int j) {
    const int e = 1 + ((g * 5 + j * 3) % 14);
    const int m = (g * 3 + j * 5) % 8;
    const int s = (g + j) & 1;
    return (uint8_t) ((s << 7) | (e << 3) | m);
}

static void test_registry_graph_mul_mat(int64_t M) {
    std::printf("\n# registry graph mul_mat (ML8_3, K=256, N=48, M=%lld)\n", (long long) M);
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

    rng_t rng(0x5EED30ull + (uint64_t) M);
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
            lut[g * 8 + j] = lut_byte((int) g + 7, j);
        }
    }

    float * xd = (float *) x->data;
    for (int64_t i = 0; i < K * M; i++) {
        xd[i] = rng.uniform(-1.0f, 1.0f);
    }

    ml8_registry reg;
    ml8_sidecars sc {};
    sc.centroids = cen;
    reg.register_weight(w, sc);

    struct ggml_tensor * y = build_ml8_or_mul_mat(ctx, reg, w, x);
    if (!y || y->op != GGML_OP_ML8_MUL_MAT || y->ne[0] != N || y->ne[1] != M) {
        std::printf("  [FAIL] build_ml8_or_mul_mat did not emit GGML_OP_ML8_MUL_MAT [N, M]\n");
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
                const int64_t g = k / QK_ML8;
                const int     e = (int) (k % QK_ML8);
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
    if (n_bad != 0) {
        std::printf("  [FAIL] %d mismatches (rel tol 1e-4)\n", n_bad);
        n_failures++;
    } else {
        std::printf("  [PASS] ML8_3 registry mul_mat matches naive dequant reference\n");
    }

    ggml_free(ctx);
}

int main(void) {
    std::printf("# test-ml8-3-registry: ML8_3 through build_ml8_or_mul_mat\n");

    // Must run before the first build_ml8_or_mul_mat call: the legacy switch is
    // cached in a function-local static on first read.
#ifdef _WIN32
    _putenv_s("MT_ML8_4_ACT", "legacy");
#else
    setenv("MT_ML8_4_ACT", "legacy", 1);
#endif

    test_registry_graph_mul_mat(1);
    test_registry_graph_mul_mat(7);

    if (n_failures) {
        std::printf("\n%d FAILURE(S)\n", n_failures);
        return 1;
    }
    std::printf("\nALL PASSED\n");
    return 0;
}
