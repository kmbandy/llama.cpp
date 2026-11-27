// test-ml8-gemm: G109 ML8-direct prefill GEMM (ikf_gemm_ml8_x16) vs the current path (ikf_ml8_to_bf16 + rocBLAS
// ikf_gemm_bf16_x16 / _o16): output bytes and time, per prefill weight shape. Device: HIP device 0 (MLG_DEV to choose).
// MLG_SHAPES="rows,K;rows,K;..." overrides the shape list, MLG_T="4096,2048,1858" the token counts, MLG_REPS the timing reps.
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>

extern "C" {
bool ikf_ml8_to_bf16(const void * W, int rows, int K, uint16_t * w16, hipStream_t st);
bool ikf_gemm_bf16_x16(const void * W, int rows, int K, const uint16_t * x16, int x16_ld, float * y, int y_ld, int T,
                       int accumulate, hipStream_t st);
bool ikf_gemm_bf16_x16_o16(const void * W, int rows, int K, const uint16_t * x16, int x16_ld, uint16_t * y16, int y_ld,
                           int T, hipStream_t st);
bool ikf_gemm_ml8_x16(const void * W, int rows, int K, const uint16_t * x16, int x_ld, void * y, int y_ld, int T, int accumulate,
                      int out16, hipStream_t st);
}

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s -> %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); exit(2); } } while (0)

static double e4m3(uint8_t b) {   // e4m3fn: bias 7, no inf, 0x7f/0xff NaN (excluded by the generator)
    const int sgn = b >> 7, ex = (b >> 3) & 15, m = b & 7;
    const double v = ex == 0 ? (m / 8.0) * std::ldexp(1.0, -6) : (1.0 + m / 8.0) * std::ldexp(1.0, ex - 7);
    return sgn ? -v : v;
}
static double h2d(uint16_t h) {
    const int sgn = h >> 15, ex = (h >> 10) & 31, m = h & 1023;
    const double v = ex == 0 ? (m / 1024.0) * std::ldexp(1.0, -14) : (1.0 + m / 1024.0) * std::ldexp(1.0, ex - 15);
    return sgn ? -v : v;
}
static double bf2d(uint16_t b) { uint32_t u = (uint32_t) b << 16; float f; memcpy(&f, &u, 4); return f; }
static uint32_t rng = 12345u;
static uint32_t rnd() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int dev = getenv("MLG_DEV") ? atoi(getenv("MLG_DEV")) : 0;
    const int reps = getenv("MLG_REPS") ? atoi(getenv("MLG_REPS")) : 20;
    CHECK(hipSetDevice(dev));
    hipDeviceProp_t p; CHECK(hipGetDeviceProperties(&p, dev));
    printf("MLG device %d %s\n", dev, p.name);
    std::vector<std::pair<int, int>> shapes = { {3072, 2304}, {1536, 2304}, {1024, 2304}, {512, 2304}, {384, 2304}, {192, 2304},
                                                {2304, 3072}, {2304, 1536}, {64, 4608}, {32, 2304} };
    if (const char * e = getenv("MLG_SHAPES")) {
        shapes.clear();
        std::string s(e);
        size_t a = 0;
        while (a < s.size()) {
            size_t b = s.find(';', a); if (b == std::string::npos) b = s.size();
            int r = 0, k = 0;
            if (sscanf(s.substr(a, b - a).c_str(), "%d,%d", &r, &k) == 2) shapes.push_back({r, k});
            a = b + 1;
        }
    }
    std::vector<int> Ts = { 4096, 2048, 1858 };
    if (const char * e = getenv("MLG_T")) { Ts.clear(); std::string s(e); size_t a = 0;
        while (a < s.size()) { size_t b = s.find(',', a); if (b == std::string::npos) b = s.size(); Ts.push_back(atoi(s.substr(a, b - a).c_str())); a = b + 1; } }
    hipStream_t st; CHECK(hipStreamCreate(&st));
    hipEvent_t e0, e1; CHECK(hipEventCreate(&e0)); CHECK(hipEventCreate(&e1));
    int fails = 0;
    for (auto [rows, K] : shapes) {
        // ML8 dense layout: [rows][K] e4m3 (no NaN encodings 0x7f / 0xff), then [rows][K/32] fp16 scales (positive normals)
        const size_t wb = (size_t) rows * K + (size_t) rows * (K / 32) * 2;
        std::vector<uint8_t> hw(wb);
        for (size_t i = 0; i < (size_t) rows * K; ++i) { uint8_t b = (uint8_t) rnd(); if ((b & 0x7f) == 0x7f) b ^= 1; hw[i] = b; }
        uint16_t * hs = reinterpret_cast<uint16_t *>(hw.data() + (size_t) rows * K);
        for (size_t i = 0; i < (size_t) rows * (K / 32); ++i) hs[i] = (uint16_t) (0x2000 + (rnd() % 0x1800));   // ~2^-7 .. 2^-1
        void * dW; CHECK(hipMalloc(&dW, wb)); CHECK(hipMemcpy(dW, hw.data(), wb, hipMemcpyHostToDevice));
        uint16_t * dw16; CHECK(hipMalloc(&dw16, (size_t) rows * K * 2));
        for (int T : Ts) {
            std::vector<uint16_t> hx((size_t) T * K);
            for (auto & v : hx) { uint32_t f = 0x3c000000u ^ ((rnd() & 0x00ff0000u) | (rnd() & 0x80000000u)); v = (uint16_t) (f >> 16); }
            uint16_t * dx; CHECK(hipMalloc(&dx, hx.size() * 2)); CHECK(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
            float * yr, * yn, * y0; uint16_t * yr16, * yn16;
            const size_t yn_el = (size_t) T * rows;
            CHECK(hipMalloc(&yr, yn_el * 4)); CHECK(hipMalloc(&yn, yn_el * 4)); CHECK(hipMalloc(&y0, yn_el * 4));
            CHECK(hipMalloc(&yr16, yn_el * 2)); CHECK(hipMalloc(&yn16, yn_el * 2));
            std::vector<float> h0(yn_el);
            for (auto & v : h0) v = (float) ((int) (rnd() % 2001) - 1000) * 1e-3f;
            CHECK(hipMemcpy(y0, h0.data(), yn_el * 4, hipMemcpyHostToDevice));
            auto cmp = [&](const char * what, const void * a, const void * b, size_t bytes) {
                std::vector<uint8_t> ha(bytes), hb(bytes);
                CHECK(hipMemcpy(ha.data(), a, bytes, hipMemcpyDeviceToHost)); CHECK(hipMemcpy(hb.data(), b, bytes, hipMemcpyDeviceToHost));
                const bool same = memcmp(ha.data(), hb.data(), bytes) == 0;
                size_t nd = 0; for (size_t i = 0; i < bytes; ++i) nd += ha[i] != hb[i];
                if (!same) ++fails;
                printf("MLG %5d x %5d T %4d %-8s bytes identical %s%s\n", rows, K, T, what, same ? "YES" : "NO", same ? "" : (" (" + std::to_string(nd) + " bytes differ)").c_str());
            };
            // reference: dequant to bf16 + rocBLAS
            bool ok = ikf_ml8_to_bf16(dW, rows, K, dw16, st) && ikf_gemm_bf16_x16(dw16, rows, K, dx, K, yr, rows, T, 0, st);
            ok = ok && ikf_gemm_ml8_x16(dW, rows, K, dx, K, yn, rows, T, 0, 0, st);
            CHECK(hipStreamSynchronize(st));
            if (!ok) { printf("MLG %d x %d T %d launch failed\n", rows, K, T); ++fails; continue; }
            static const bool time_only = getenv("MLG_TIMEONLY") != nullptr;
            if (!time_only) {   // accuracy vs the exact sum (double): sum_g scale * sum_k e4m3 * x, on 4096 sampled outputs
                std::vector<float> hr(yn_el), hn(yn_el);
                CHECK(hipMemcpy(hr.data(), yr, yn_el * 4, hipMemcpyDeviceToHost)); CHECK(hipMemcpy(hn.data(), yn, yn_el * 4, hipMemcpyDeviceToHost));
                double er = 0, en = 0, mr = 0, mn = 0, mag = 0;
                const int ns = 4096;
                for (int q = 0; q < ns; ++q) {
                    const int t = (int) (rnd() % (uint32_t) T), rr = (int) (rnd() % (uint32_t) rows);
                    double ref = 0;
                    for (int g = 0; g < K / 32; ++g) {
                        double part = 0;
                        for (int k = 32 * g; k < 32 * g + 32; ++k) part += e4m3(hw[(size_t) rr * K + k]) * bf2d(hx[(size_t) t * K + k]);
                        ref += h2d(hs[(size_t) rr * (K / 32) + g]) * part;
                    }
                    const double a1 = std::fabs(hr[(size_t) t * rows + rr] - ref), a2 = std::fabs(hn[(size_t) t * rows + rr] - ref);
                    er += a1; en += a2; mr = std::max(mr, a1); mn = std::max(mn, a2); mag += std::fabs(ref);
                }
                const bool better = en <= er;
                if (!better) ++fails;
                printf("MLG %5d x %5d T %4d error vs exact: bf16-weights+rocBLAS mean %.3e max %.3e | ML8-direct mean %.3e max %.3e (|ref| mean %.3e) %s\n",
                       rows, K, T, er / ns, mr, en / ns, mn, mag / ns, better ? "OK" : "WORSE");
            }
            // accumulate
            CHECK(hipMemcpy(yr, y0, yn_el * 4, hipMemcpyDeviceToDevice)); CHECK(hipMemcpy(yn, y0, yn_el * 4, hipMemcpyDeviceToDevice));
            if (!time_only) {   // accumulate = y0 + plain (one add), out16 = RNE(plain): the new kernel's modes against its own plain output
                ok = ikf_gemm_ml8_x16(dW, rows, K, dx, K, yr, rows, T, 0, 0, st) && ikf_gemm_ml8_x16(dW, rows, K, dx, K, yn, rows, T, 1, 0, st) &&
                     ikf_gemm_ml8_x16(dW, rows, K, dx, K, yn16, rows, T, 0, 1, st);
                CHECK(hipStreamSynchronize(st));
                std::vector<float> hp(yn_el), ha(yn_el); std::vector<uint16_t> h16(yn_el);
                CHECK(hipMemcpy(hp.data(), yr, yn_el * 4, hipMemcpyDeviceToHost)); CHECK(hipMemcpy(ha.data(), yn, yn_el * 4, hipMemcpyDeviceToHost));
                CHECK(hipMemcpy(h16.data(), yn16, yn_el * 2, hipMemcpyDeviceToHost));
                size_t bad_a = 0, bad_16 = 0;
                for (size_t i = 0; i < yn_el; ++i) {
                    const float want = hp[i] + h0[i];
                    if (memcmp(&want, &ha[i], 4) != 0) ++bad_a;
                    uint32_t u; memcpy(&u, &hp[i], 4); u += 0x7fffu + ((u >> 16) & 1u);
                    if ((uint16_t) (u >> 16) != h16[i]) ++bad_16;
                }
                if (!ok || bad_a || bad_16) ++fails;
                printf("MLG %5d x %5d T %4d modes: accumulate %s, out16 %s\n", rows, K, T, bad_a ? "BAD" : "exact", bad_16 ? "BAD" : "exact");
            }
            // timing: reference = dequant + rocBLAS (the uncached path) and rocBLAS alone (the bf16-cache path), new = one launch
            auto timeit = [&](auto f) { for (int i = 0; i < 3; ++i) f(); CHECK(hipEventRecord(e0, st)); for (int i = 0; i < reps; ++i) f();
                                        CHECK(hipEventRecord(e1, st)); CHECK(hipEventSynchronize(e1)); float ms = 0; CHECK(hipEventElapsedTime(&ms, e0, e1)); return ms * 1000.f / reps; };
            const float t_cache = timeit([&] { ikf_gemm_bf16_x16(dw16, rows, K, dx, K, yr, rows, T, 0, st); });
            const float t_deq = timeit([&] { ikf_ml8_to_bf16(dW, rows, K, dw16, st); ikf_gemm_bf16_x16(dw16, rows, K, dx, K, yr, rows, T, 0, st); });
            const float t_new = timeit([&] { ikf_gemm_ml8_x16(dW, rows, K, dx, K, yn, rows, T, 0, 0, st); });
            printf("MLG %5d x %5d T %4d time us: rocBLAS bf16-cache %.1f | dequant+rocBLAS %.1f | ML8-direct %.1f (%.2fx of cache)\n",
                   rows, K, T, t_cache, t_deq, t_new, t_cache / t_new);
            CHECK(hipFree(dx)); CHECK(hipFree(yr)); CHECK(hipFree(yn)); CHECK(hipFree(y0)); CHECK(hipFree(yr16)); CHECK(hipFree(yn16));
        }
        CHECK(hipFree(dW)); CHECK(hipFree(dw16));
    }
    printf("MLG_DONE fails %d\n", fails);
    return fails ? 1 : 0;
}
