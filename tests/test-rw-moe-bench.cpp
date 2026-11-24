// test-rw-moe-bench.cpp -- standalone HIP microbenchmark of the expert-grouped MoE (rfp_moe_wmma_v, rw_moe_k).
// Not a ctest test. Needs the GPU; no sync-free guard, so run it by hand.
//
// Shapes of the DSpark verify step: D = 2304, F = 1152, top-8 of 128 experts. Expert blobs are random but well formed:
// NVFP4 radiance (nvfp4_radiance_layout.h, scale bytes without bit 7, finite G) or ML8 FP8 (ml8fp8_moe_layout.h, no NaN
// e4m3 codes, positive fp32 group scales). Gate/up is one fused blob [2F][D] (up_ptr = null); down is [D][F].
// Each case routes T tokens and times one rfp_moe_wmma_v call (prep + MoE + combine). Routing is either uniform over a
// pool of `pool` experts, or skewed (expert popularity ~ 1 / rank^skew, like a trained router).
//
// Variants: 0 = fused (default), 1 = fused V2 (pipelined tiles, pre-split gate/up output), 2 = split gate/up + down,
// 3 = fused V2 with the NVFP4 LUT decode (IKF_MOE_FP4LUT path; ML8 runs plain V2).
// Variants 1, 2 and 3 must be bitwise equal to variant 0; the match column checks this.
//
// Build and run (cmake target under if (GGML_HIP) in tests/CMakeLists.txt):
//   cmake --build <build-dir> --target test-rw-moe-bench
//   <build-dir>/bin/test-rw-moe-bench [--iters 50] [--roof-gbs 640]
//
// Output: one line per (case, variant): us per call (min over 3 windows), GB/s over the union bytes
// (union * blob bytes per expert), percent of --roof-gbs, max members of one expert (> 16 exercises the N-tile
// member loop), and the bitwise match of y against variant 0.

#include "../ggml/src/ggml-cuda/rdna4-fast/rfp.h"
#include "../ggml/src/ggml-cuda/aiter-integration/rdna4_fp8_gemm/nvfp4_radiance_layout.h"
#include "../ggml/src/ggml-cuda/aiter-integration/rdna4_fp8_gemm/ml8fp8_moe_layout.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <set>
#include <vector>

namespace {

constexpr int kE = 128, kD = 2304, kF = 1152, kK = 8;
constexpr size_t kPgu = nvfp4r_packed_bytes(2 * kF, kD);   // NVFP4 gate|up blob [2F][D]
constexpr size_t kPdn = nvfp4r_packed_bytes(kD, kF);       // NVFP4 down blob [D][F]
static_assert(kPgu == 2995200 && kPdn == 1502208, "NVFP4 blob stride does not match the layout checks");
constexpr size_t kPgu8 = ml8fp8m_packed_bytes(2 * kF, kD); // ML8 gate|up blob [2F][D]
constexpr size_t kPdn8 = ml8fp8m_packed_bytes(kD, kF);     // ML8 down blob [D][F]
static_assert(kPgu8 == 5971968 && kPdn8 == 2985984, "ML8 blob stride does not match the layout checks");

#define CHECK(x)                                                                                    \
    do {                                                                                            \
        hipError_t e_ = (x);                                                                        \
        if (e_ != hipSuccess) {                                                                     \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e_));              \
            exit(1);                                                                                \
        }                                                                                           \
    } while (0)

// One random expert matrix in the NVFP4 radiance layout: W codes, e4m3 scales (index g*N + n), fp32 G per row.
void fill_expert(uint8_t * base, int N, int K, size_t P, std::mt19937 & rng) {
    std::memset(base, 0, P);
    for (size_t i = 0; i < (size_t) N * K / 2; i++) base[i] = (uint8_t) rng();
    const size_t soff = nvfp4r_off_s(N, K), ns = (size_t) (K / 16) * N;
    for (size_t i = 0; i < ns; i++) base[soff + i] = (uint8_t) (rng() & 0x3Fu);
    float * g = reinterpret_cast<float *>(base + nvfp4r_off_g(N, K));
    for (int n = 0; n < N; n++) g[n] = 0.5f + (float) (rng() % 1000u) / 1000.f;
}

// The same expert matrix in the 16-byte lane layout (RFP_E_NVFP4W): W words and scale bytes permuted, G copied.
void to_w16(const uint8_t * src, uint8_t * dst, int N, int K, size_t P) {
    std::memcpy(dst, src, P);
    const uint32_t * w = reinterpret_cast<const uint32_t *>(src);
    uint32_t * o = reinterpret_cast<uint32_t *>(dst);
    const uint8_t * S = src + nvfp4r_off_s(N, K);
    uint8_t * So = dst + nvfp4r_off_s(N, K);
    for (int n = 0; n < N; n++)
        for (int g = 0; g < K / 16; g++) {
            for (int h = 0; h < 2; h++) o[nvfp4r_w16_word(K, n, g, 8 * h)] = w[nvfp4r_w_word(K, n, g, 8 * h)];
            So[nvfp4r_w16_s_index(K, g, n)] = S[nvfp4r_s_index(N, g, n)];
        }
}

// One random expert matrix in the ML8 layout: e4m3 codes (no NaN codes), fp32 scales (index g*N + n, g = k/32).
void fill_ml8(uint8_t * base, int N, int K, size_t P, std::mt19937 & rng) {
    std::memset(base, 0, P);
    for (size_t i = 0; i < (size_t) N * K; i++) {
        uint8_t b = (uint8_t) rng();
        if ((b & 0x7Fu) == 0x7Fu) b = 0x38u;   // e4m3fn NaN -> 1.0
        base[i] = b;
    }
    float * s = reinterpret_cast<float *>(base + ml8fp8m_off_s(N, K));
    for (size_t i = 0; i < (size_t) (K / 32) * N; i++) s[i] = 0.25f + (float) (rng() % 1000u) / 1000.f;
}

// Uniform routing: T tokens, each picks kK distinct experts from a pool of `pool` experts (random subset of kE).
std::vector<int> route(int T, int pool, std::mt19937 & rng) {
    std::vector<int> all(kE);
    std::iota(all.begin(), all.end(), 0);
    std::shuffle(all.begin(), all.end(), rng);
    std::vector<int> P(all.begin(), all.begin() + pool), out((size_t) T * kK);
    for (int t = 0; t < T; t++) {
        std::vector<int> c = P;
        std::shuffle(c.begin(), c.end(), rng);
        for (int s = 0; s < kK; s++) out[(size_t) t * kK + s] = c[s];
    }
    return out;
}

// Skewed routing (like a trained router): expert popularity ~ 1 / rank^skew over a random expert order. Each token
// draws kK distinct experts by popularity (sequential sampling without replacement).
std::vector<int> route_skew(int T, double skew, std::mt19937 & rng) {
    std::vector<int> order(kE);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    std::vector<double> base(kE);
    for (int r = 0; r < kE; r++) base[r] = std::pow(r + 1.0, -skew);
    std::vector<int> out((size_t) T * kK);
    for (int t = 0; t < T; t++) {
        std::vector<double> w = base;
        for (int s = 0; s < kK; s++) {
            double tot = 0.0;
            for (double x : w) tot += x;
            double u = std::uniform_real_distribution<double>(0.0, tot)(rng);
            int pick = -1;
            for (int q = 0; q < kE; q++) {
                if (w[q] <= 0.0) continue;
                pick = q;
                u -= w[q];
                if (u < 0.0) break;
            }
            out[(size_t) t * kK + s] = order[pick];
            w[pick] = 0.0;
        }
    }
    return out;
}

struct Case {
    const char * name;
    int T, pool;     // uniform routing over `pool` experts (pool > 0), else skewed routing with exponent `skew`
    double skew;
    bool ml8;        // ML8 FP8 expert blobs (rw_moe_k<ML8>, rw_moe2_k<ML8>) instead of NVFP4
};

} // namespace

int main(int argc, char ** argv) {
    int iters = 50;
    double roof = 640.0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--roof-gbs") && i + 1 < argc) roof = atof(argv[++i]);
    }

    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, 0));
    fprintf(stderr, "device: %s (%d CUs)\n", prop.gcnArchName, prop.multiProcessorCount);

    // Expert arenas, device resident: NVFP4 gate|up [kE][kPgu], down [kE][kPdn]; ML8 gate|up [kE][kPgu8], down [kE][kPdn8].
    std::mt19937 rng(12345);
    std::vector<uint8_t> h_gate((size_t) kE * kPgu), h_down((size_t) kE * kPdn);
    for (int e = 0; e < kE; e++) {
        fill_expert(h_gate.data() + (size_t) e * kPgu, 2 * kF, kD, kPgu, rng);
        fill_expert(h_down.data() + (size_t) e * kPdn, kD, kF, kPdn, rng);
    }
    uint8_t *d_gate = nullptr, *d_down = nullptr;
    CHECK(hipMalloc(&d_gate, h_gate.size()));
    CHECK(hipMalloc(&d_down, h_down.size()));
    CHECK(hipMemcpy(d_gate, h_gate.data(), h_gate.size(), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_down, h_down.data(), h_down.size(), hipMemcpyHostToDevice));
    uint8_t *d_gatew = nullptr, *d_downw = nullptr;   // W16 copies of the same NVFP4 experts
    {
        std::vector<uint8_t> wg(h_gate.size()), wd(h_down.size());
        for (int e = 0; e < kE; e++) {
            to_w16(h_gate.data() + (size_t) e * kPgu, wg.data() + (size_t) e * kPgu, 2 * kF, kD, kPgu);
            to_w16(h_down.data() + (size_t) e * kPdn, wd.data() + (size_t) e * kPdn, kD, kF, kPdn);
        }
        CHECK(hipMalloc(&d_gatew, wg.size()));
        CHECK(hipMalloc(&d_downw, wd.size()));
        CHECK(hipMemcpy(d_gatew, wg.data(), wg.size(), hipMemcpyHostToDevice));
        CHECK(hipMemcpy(d_downw, wd.data(), wd.size(), hipMemcpyHostToDevice));
    }
    h_gate.clear();
    h_gate.shrink_to_fit();
    h_down.clear();
    h_down.shrink_to_fit();

    // ML8 arenas, filled per expert through a staging buffer (own RNG, so the NVFP4 data above is unchanged).
    std::mt19937 rng8(777);
    uint8_t *d_gate8 = nullptr, *d_down8 = nullptr;
    CHECK(hipMalloc(&d_gate8, (size_t) kE * kPgu8));
    CHECK(hipMalloc(&d_down8, (size_t) kE * kPdn8));
    {
        std::vector<uint8_t> stage(std::max(kPgu8, kPdn8));
        for (int e = 0; e < kE; e++) {
            fill_ml8(stage.data(), 2 * kF, kD, kPgu8, rng8);
            CHECK(hipMemcpy(d_gate8 + (size_t) e * kPgu8, stage.data(), kPgu8, hipMemcpyHostToDevice));
            fill_ml8(stage.data(), kD, kF, kPdn8, rng8);
            CHECK(hipMemcpy(d_down8 + (size_t) e * kPdn8, stage.data(), kPdn8, hipMemcpyHostToDevice));
        }
    }

    const int T_max = 20, P_max = T_max * kK;
    float * d_x = nullptr, * d_w = nullptr, * d_y = nullptr;
    const uint8_t ** d_gp = nullptr, ** d_dp = nullptr;
    CHECK(hipMalloc(&d_x, (size_t) T_max * kD * sizeof(float)));
    CHECK(hipMalloc(&d_w, (size_t) P_max * sizeof(float)));
    CHECK(hipMalloc(&d_y, (size_t) T_max * kD * sizeof(float)));
    CHECK(hipMalloc(&d_gp, (size_t) P_max * sizeof(void *)));
    CHECK(hipMalloc(&d_dp, (size_t) P_max * sizeof(void *)));

    const Case cases[] = {
        { "T=20 pool=47 (DSpark verify)",   20, 47, 0.0, false },
        { "T=20 pool=8",                    20, 8,  0.0, false },   // every expert gets 20 members (> 16)
        { "T=20 pool=16",                   20, 16, 0.0, false },
        { "T=20 pool=32",                   20, 32, 0.0, false },
        { "T=20 pool=64",                   20, 64, 0.0, false },
        { "T=5  pool=32",                   5,  32, 0.0, false },
        { "T=1  pool=8",                    1,  8,  0.0, false },
        { "T=20 skew=1.0 (real-like)",      20, 0,  1.0, false },
        { "T=20 skew=1.5 (peaked)",         20, 0,  1.5, false },
        { "T=16 skew=0.8 (flat)",           16, 0,  0.8, false },
        { "T=20 pool=8 ML8 (>16 members)",  20, 8,  0.0, true  },
        { "T=20 pool=47 ML8 (DSpark)",      20, 47, 0.0, true  },
        { "T=20 skew=1.0 ML8 (real-like)",  20, 0,  1.0, true  },
        { "T=20 skew=1.5 ML8 (peaked)",     20, 0,  1.5, true  },
        { "T=5  skew=1.0 ML8",              5,  0,  1.0, true  },
        { "T=1  pool=8 ML8",                1,  8,  0.0, true  },
    };
    const int n_var = 6;
    const char * var_name[n_var] = { "fused", "fused-v2", "split", "fused-v2-lut", "v2-w16", "v2-lut-w16" };
    std::vector<float> h_x((size_t) T_max * kD), h_y0, h_yv;

    printf("case,T,union,max_members,variant,us_per_call,gbs_union,pct_roof,match_v0\n");
    for (const Case & c : cases) {
        std::vector<int> ex = c.pool > 0 ? route(c.T, c.pool, rng) : route_skew(c.T, c.skew, rng);
        const int P = c.T * kK;
        const int uni = (int) std::set<int>(ex.begin(), ex.end()).size();
        std::vector<int> per(kE, 0);
        for (int p = 0; p < P; p++) per[ex[p]]++;
        const int max_mem = *std::max_element(per.begin(), per.end());

        const uint8_t * gbase = c.ml8 ? d_gate8 : d_gate;
        const uint8_t * dbase = c.ml8 ? d_down8 : d_down;
        const size_t gst = c.ml8 ? kPgu8 : kPgu, dst = c.ml8 ? kPdn8 : kPdn;
        std::vector<const uint8_t *> hg(P), hd(P);
        for (int p = 0; p < P; p++) {
            hg[p] = gbase + (size_t) ex[p] * gst;
            hd[p] = dbase + (size_t) ex[p] * dst;
        }
        CHECK(hipMemcpy(d_gp, hg.data(), P * sizeof(void *), hipMemcpyHostToDevice));
        CHECK(hipMemcpy(d_dp, hd.data(), P * sizeof(void *), hipMemcpyHostToDevice));
        const uint8_t ** d_gpw = nullptr, ** d_dpw = nullptr;   // W16 pointer tables (same experts)
        CHECK(hipMalloc(&d_gpw, (size_t) P * sizeof(void *)));
        CHECK(hipMalloc(&d_dpw, (size_t) P * sizeof(void *)));
        if (!c.ml8) {
            std::vector<const uint8_t *> wg(P), wd(P);
            for (int p = 0; p < P; p++) {
                wg[p] = d_gatew + (size_t) ex[p] * kPgu;
                wd[p] = d_downw + (size_t) ex[p] * kPdn;
            }
            CHECK(hipMemcpy(d_gpw, wg.data(), P * sizeof(void *), hipMemcpyHostToDevice));
            CHECK(hipMemcpy(d_dpw, wd.data(), P * sizeof(void *), hipMemcpyHostToDevice));
        }

        for (auto & v : h_x) v = (float) (rng() % 2001u) / 1000.f - 1.f;
        CHECK(hipMemcpy(d_x, h_x.data(), (size_t) c.T * kD * sizeof(float), hipMemcpyHostToDevice));
        std::vector<float> w(P, 1.0f / kK);
        CHECK(hipMemcpy(d_w, w.data(), P * sizeof(float), hipMemcpyHostToDevice));

        rfp_moe_desc d{};
        d.etype = c.ml8 ? RFP_E_ML8FP8 : RFP_E_NVFP4R;
        d.act = RFP_ACT_SITU;
        d.act_a = 2.0f;
        d.act_b = 0.0f;
        d.D = kD;
        d.F = kF;
        d.k = kK;
        d.T = c.T;
        d.gate_ptr = d_gp;
        d.up_ptr = nullptr;
        d.down_ptr = d_dp;
        d.x = d_x;
        d.x_ld = kD;
        d.w = d_w;
        d.y = d_y;
        d.y_ld = kD;
        d.accumulate = 0;

        hipStream_t st;
        CHECK(hipStreamCreate(&st));
        hipEvent_t e0, e1;
        CHECK(hipEventCreate(&e0));
        CHECK(hipEventCreate(&e1));

        for (int v = 0; v < n_var; v++) {
            const bool w16 = v >= 4;
            if (w16 && c.ml8) continue;
            rfp_moe_desc dv = d;
            if (w16) { dv.etype = RFP_E_NVFP4W; dv.gate_ptr = d_gpw; dv.down_ptr = d_dpw; }
            const int vv = w16 ? (v == 4 ? 1 : 3) : v;
            bool ok = true;
            for (int i = 0; i < 5 && ok; i++) ok = rfp_moe_wmma_v(&dv, st, vv);   // warmup
            CHECK(hipStreamSynchronize(st));
            if (!ok) {
                printf("%s,%d,%d,%d,%s,unsupported,,,\n", c.name, c.T, uni, max_mem, var_name[v]);
                continue;
            }
            // y of this variant, for the bitwise check against variant 0
            CHECK(hipMemcpy(h_x.data(), d_y, (size_t) c.T * kD * sizeof(float), hipMemcpyDeviceToHost));
            std::vector<float> & yv = (v == 0) ? h_y0 : h_yv;
            yv.assign(h_x.begin(), h_x.begin() + (size_t) c.T * kD);

            double best_us = 1e30;
            for (int win = 0; win < 3; win++) {
                CHECK(hipEventRecord(e0, st));
                for (int i = 0; i < iters; i++) rfp_moe_wmma_v(&dv, st, vv);
                CHECK(hipEventRecord(e1, st));
                CHECK(hipEventSynchronize(e1));
                float ms = 0.f;
                CHECK(hipEventElapsedTime(&ms, e0, e1));
                best_us = std::min(best_us, (double) ms * 1000.0 / iters);
            }
            const double bytes = (double) uni * (double) (c.ml8 ? kPgu8 + kPdn8 : kPgu + kPdn);
            const double gbs = bytes / (best_us * 1e3);   // bytes / (us * 1e-6) / 1e9
            int match = 1;
            if (v > 0) match = yv.size() == h_y0.size() && memcmp(yv.data(), h_y0.data(), yv.size() * sizeof(float)) == 0;
            printf("%s,%d,%d,%d,%s,%.1f,%.1f,%.1f,%d\n", c.name, c.T, uni, max_mem, var_name[v], best_us, gbs,
                   100.0 * gbs / roof, match);
            fflush(stdout);
        }

        CHECK(hipFree(d_gpw));
        CHECK(hipFree(d_dpw));
        CHECK(hipEventDestroy(e0));
        CHECK(hipEventDestroy(e1));
        CHECK(hipStreamDestroy(st));
    }

    CHECK(hipFree(d_gate));
    CHECK(hipFree(d_down));
    CHECK(hipFree(d_gate8));
    CHECK(hipFree(d_down8));
    CHECK(hipFree(d_x));
    CHECK(hipFree(d_w));
    CHECK(hipFree(d_y));
    CHECK(hipFree(d_gp));
    CHECK(hipFree(d_dp));
    return 0;
}
