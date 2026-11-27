// test-tp-fslice-bench.cpp -- P8 gate G1: does the fused decode MoE (rfp_moe_wmma_v) scale with the expert F width?
// Not a ctest test. ONE device (the first visible one); run it on each card separately (HIP_VISIBLE_DEVICES).
//
// Question: in a tensor-parallel F-split, each card runs EVERY routed pair on a slice [F0 or F1] of every expert.
// Pass criterion (design p8_tp_design.txt, G1): t(F=640) <= 0.62 x t(F=1152) at T=16.
// Shapes: Inkling decode D = 2304, 128 experts, top-8; F in --F (default 1152,640,512); T in --T; routing: uniform over
// a pool of --pool experts (the distinct-expert union per visit; engine measured ~26-65 at np1, ~82 at np4 T=16).
// Cache: the R9700 has 64 MB of Infinity Cache and a half-F union is ~100-200 MB, so the calls cycle over --layers
// separate expert arenas (default 4) to keep every call reading cold weights, as the engine's 48 visits do.
// Weight contents do not matter for timing: one expert blob is filled with random words (valid scale bytes and global
// scales) and copied to every expert slot of every layer.
// Output: CSV  dev,F,T,pool,union,us,GBps,ratio_vs_full   (us = min over 3 windows of --iters calls; GBps = union x expert
// bytes / us; ratio_vs_full = us / us(F=1152) for the same T and pool, when 1152 is in the list and ran first).

#include "../ggml/src/ggml-cuda/rdna4-fast/rfp.h"
#include "../ggml/src/ggml-cuda/aiter-integration/rdna4_fp8_gemm/nvfp4_radiance_layout.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace {

constexpr int kE = 128, kD = 2304, kK = 8;

#define CHECK(x)                                                                                    \
    do {                                                                                            \
        hipError_t e_ = (x);                                                                        \
        if (e_ != hipSuccess) {                                                                     \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e_));              \
            exit(1);                                                                                \
        }                                                                                           \
    } while (0)

// one expert matrix [N][K]: random weight words, scale bytes in range, positive global scales
std::vector<uint8_t> make_blob(int N, int K, std::mt19937 & rng) {
    const size_t P = nvfp4r_packed_bytes(N, K);
    std::vector<uint8_t> b(P);
    for (auto & x : b) x = (uint8_t) rng();
    const size_t soff = nvfp4r_off_s(N, K), goff = nvfp4r_off_g(N, K);
    for (size_t i = soff; i < goff; i++) b[i] &= 0x3Fu;
    float * gm = reinterpret_cast<float *>(b.data() + goff);
    for (int n = 0; n < N; n++) gm[n] = 0.5f + (float) (rng() % 1000u) / 1000.f;
    return b;
}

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

std::vector<int> parse_list(const char * s) {
    std::vector<int> v;
    while (*s) {
        char * end = nullptr;
        const long x = strtol(s, &end, 10);
        if (end == s || x < 1) { fprintf(stderr, "bad list near '%s'\n", s); exit(1); }
        v.push_back((int) x);
        s = end;
        if (*s == ',') s++;
        else if (*s) { fprintf(stderr, "bad list near '%s'\n", s); exit(1); }
    }
    return v;
}

} // namespace

int main(int argc, char ** argv) {
    int iters = 40, layers = 4, variant = 3;
    std::vector<int> Fs = { 1152, 640, 512 }, Ts = { 1, 4, 8, 16, 20 }, pools = { 32, 48, 64, 82 };
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--layers") && i + 1 < argc) layers = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--variant") && i + 1 < argc) variant = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--F") && i + 1 < argc) Fs = parse_list(argv[++i]);
        else if (!strcmp(argv[i], "--T") && i + 1 < argc) Ts = parse_list(argv[++i]);
        else if (!strcmp(argv[i], "--pool") && i + 1 < argc) pools = parse_list(argv[++i]);
        else {
            fprintf(stderr, "usage: %s [--iters N] [--layers L] [--variant 1|3] [--F list] [--T list] [--pool list]\n", argv[0]);
            return 1;
        }
    }
    if (iters < 1 || layers < 1 || (variant != 1 && variant != 3)) { fprintf(stderr, "bad args\n"); return 1; }
    for (int F : Fs) if (F % 128 != 0) { fprintf(stderr, "F must be a multiple of 128\n"); return 1; }
    for (int T : Ts) if (T > 32 || T * kK > 256) { fprintf(stderr, "T must be <= 32\n"); return 1; }
    for (int p : pools) if (p < kK || p > kE) { fprintf(stderr, "pool must be in [8, 128]\n"); return 1; }

    CHECK(hipSetDevice(0));
    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, 0));
    fprintf(stderr, "device: %s %s (%d CUs)\n", prop.name, prop.gcnArchName, prop.multiProcessorCount);
    const char * dev = prop.name;

    hipStream_t st;
    hipEvent_t ea, eb;
    CHECK(hipStreamCreate(&st));
    CHECK(hipEventCreate(&ea));
    CHECK(hipEventCreate(&eb));

    const int Tmax = *std::max_element(Ts.begin(), Ts.end());
    float * x = nullptr, * y = nullptr, * w = nullptr;
    CHECK(hipMalloc(&x, (size_t) Tmax * kD * sizeof(float)));
    CHECK(hipMalloc(&y, (size_t) Tmax * kD * sizeof(float)));
    CHECK(hipMalloc(&w, (size_t) Tmax * kK * sizeof(float)));
    {
        std::mt19937 r(7);
        std::vector<float> hx((size_t) Tmax * kD), hw((size_t) Tmax * kK, 1.0f / kK);
        for (auto & v : hx) v = (float) ((int) (r() % 2001u) - 1000) / 1000.f;
        CHECK(hipMemcpy(x, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK(hipMemcpy(w, hw.data(), hw.size() * sizeof(float), hipMemcpyHostToDevice));
    }
    const uint8_t ** gp = nullptr, ** dp = nullptr;   // one pointer table per layer, [layers][256]
    CHECK(hipMalloc(&gp, (size_t) layers * 256 * sizeof(void *)));
    CHECK(hipMalloc(&dp, (size_t) layers * 256 * sizeof(void *)));

    printf("dev,F,T,pool,union,us,GBps,ratio_vs_full\n");
    std::map<std::pair<int, int>, double> full_us;   // (T, pool) -> us at F = 1152
    for (int F : Fs) {
        const size_t pgu = nvfp4r_packed_bytes(2 * F, kD), pdn = nvfp4r_packed_bytes(kD, F);
        std::mt19937 rng(1234 + F);
        const std::vector<uint8_t> bgu = make_blob(2 * F, kD, rng), bdn = make_blob(kD, F, rng);
        std::vector<uint8_t *> gl(layers), dl(layers);
        for (int L = 0; L < layers; L++) {
            CHECK(hipMalloc(&gl[L], (size_t) kE * pgu));
            CHECK(hipMalloc(&dl[L], (size_t) kE * pdn));
            for (int e = 0; e < kE; e++) {
                CHECK(hipMemcpy(gl[L] + (size_t) e * pgu, bgu.data(), pgu, hipMemcpyHostToDevice));
                CHECK(hipMemcpy(dl[L] + (size_t) e * pdn, bdn.data(), pdn, hipMemcpyHostToDevice));
            }
        }
        for (int T : Ts) {
            for (int pool : pools) {
                if (pool > T * kK && pool != pools.front()) continue;   // union cannot exceed T*k: skip duplicates
                std::mt19937 rr(99 + T * 131 + pool);
                const std::vector<int> ids = route(T, std::min(pool, kE), rr);
                std::vector<char> seen(kE, 0);
                int uni = 0;
                for (int e : ids) if (!seen[e]) { seen[e] = 1; uni++; }
                std::vector<const uint8_t *> hg((size_t) layers * 256), hd((size_t) layers * 256);
                for (int L = 0; L < layers; L++) {
                    for (size_t p = 0; p < ids.size(); p++) {
                        hg[(size_t) L * 256 + p] = gl[L] + (size_t) ids[p] * pgu;
                        hd[(size_t) L * 256 + p] = dl[L] + (size_t) ids[p] * pdn;
                    }
                }
                CHECK(hipMemcpy(gp, hg.data(), hg.size() * sizeof(void *), hipMemcpyHostToDevice));
                CHECK(hipMemcpy(dp, hd.data(), hd.size() * sizeof(void *), hipMemcpyHostToDevice));
                rfp_moe_desc d{};
                d.etype = RFP_E_NVFP4W; d.act = RFP_ACT_SITU; d.act_a = 2.0f; d.act_b = 0.0f;
                d.D = kD; d.F = F; d.k = kK; d.T = T; d.up_ptr = nullptr;
                d.x = x; d.x_ld = kD; d.w = w; d.y = y; d.y_ld = kD; d.accumulate = 0;
                bool ok = true;
                auto call = [&](int i) {
                    const int L = i % layers;
                    d.gate_ptr = gp + (size_t) L * 256;
                    d.down_ptr = dp + (size_t) L * 256;
                    ok = rfp_moe_wmma_v(&d, st, variant) && ok;
                };
                for (int i = 0; i < 2 * layers; i++) call(i);   // warm-up (code, not weights: every layer cycles)
                CHECK(hipStreamSynchronize(st));
                double best = 1e30;
                for (int win = 0; win < 3; win++) {
                    CHECK(hipEventRecord(ea, st));
                    for (int i = 0; i < iters; i++) call(i);
                    CHECK(hipEventRecord(eb, st));
                    CHECK(hipEventSynchronize(eb));
                    float ms = 0.f;
                    CHECK(hipEventElapsedTime(&ms, ea, eb));
                    best = std::min(best, (double) ms * 1000.0 / iters);
                }
                if (!ok) { fprintf(stderr, "rfp_moe_wmma_v failed (F %d T %d)\n", F, T); return 1; }
                const double gbps = (double) uni * (double) (pgu + pdn) / (best * 1e3);
                if (F == 1152) full_us[{ T, pool }] = best;
                const auto it = full_us.find({ T, pool });
                if (it != full_us.end()) printf("%s,%d,%d,%d,%d,%.1f,%.0f,%.3f\n", dev, F, T, pool, uni, best, gbps, best / it->second);
                else printf("%s,%d,%d,%d,%d,%.1f,%.0f,na\n", dev, F, T, pool, uni, best, gbps);
                fflush(stdout);
            }
        }
        for (int L = 0; L < layers; L++) { CHECK(hipFree(gl[L])); CHECK(hipFree(dl[L])); }
    }
    return 0;
}
