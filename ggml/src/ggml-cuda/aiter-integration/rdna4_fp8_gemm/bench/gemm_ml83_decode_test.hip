// gemm_ml83_decode_test.hip - correctness and bench for rdna4_gemm_ml83_decode.
//
// Flow per shape: random planar 3-bit weights -> rdna4_ml83_decode_pack -> kernel.
// Reference: CPU, same numerics (fp8 values, fp32 group sums, per-group scale).
// Runs only on the RX 9070 XT (device 0 under HIP_VISIBLE_DEVICES=1).
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>
#include "gemm_ml83_decode.h"

#define CHECK(x)                                                                          \
    do {                                                                                  \
        hipError_t e_ = (x);                                                              \
        if (e_ != hipSuccess) {                                                           \
            fprintf(stderr, "HIP error '%s' at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); \
            exit(3);                                                                      \
        }                                                                                 \
    } while (0)

// e4m3 (FN) byte to float. Test bytes never use the NaN pattern (0x7f/0xff).
static float e4m3_to_f(uint8_t b) {
    const int s = b >> 7, e = (b >> 3) & 0xf, m = b & 7;
    float v = (e == 0) ? std::ldexp((float) m, -9) : std::ldexp(1.0f + m / 8.0f, e - 7);
    return s ? -v : v;
}

// Random finite e4m3 byte, exponent 1..14 (no NaN, no subnormal, no 448 range).
static uint8_t rand_e4m3(std::mt19937& rng) {
    const uint8_t s = rng() & 1, e = 1 + rng() % 14, m = rng() % 8;
    return (uint8_t) ((s << 7) | (e << 3) | m);
}

// C[m][n] = as[m] * sum_g bs[g][n] * (sum_{k in g} Af[m][k] * Wf[n][k]).
// Parallel over N with std::thread.
static void ref_gemm(int M, int N, int K, const std::vector<float>& Af, const std::vector<float>& Wf,
                     const std::vector<float>& bs, const std::vector<float>& as, std::vector<float>& C,
                     int nthreads) {
    std::vector<std::thread> pool;
    for (int t = 0; t < nthreads; ++t) {
        const int n0 = (int) ((int64_t) N * t / nthreads), n1 = (int) ((int64_t) N * (t + 1) / nthreads);
        pool.emplace_back([&, n0, n1]() {
            for (int n = n0; n < n1; ++n) {
                const float* w = &Wf[(size_t) n * K];
                for (int m = 0; m < M; ++m) {
                    const float* a = &Af[(size_t) m * K];
                    double acc = 0.0;
                    for (int g = 0; g < K / 64; ++g) {
                        float gs = 0.f;
                        for (int k = g * 64; k < g * 64 + 64; ++k) gs += a[k] * w[k];
                        acc += (double) bs[(size_t) g * N + n] * (double) gs;
                    }
                    C[(size_t) m * N + n] = (float) (as[m] * acc);
                }
            }
        });
    }
    for (auto& th : pool) th.join();
}

struct Shape {
    int N, K;
    bool bench;
};

int main() {
    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, 0));
    printf("device 0: %s (gcnArchName %s)\n", prop.name, prop.gcnArchName);
    if (strstr(prop.name, "9070") == nullptr) {
        fprintf(stderr, "ABORT: device 0 is '%s', expected RX 9070 XT (set HIP_VISIBLE_DEVICES=1)\n", prop.name);
        return 2;
    }

    const Shape shapes[] = {
        {1024, 256, false},
        {5120, 5120, true},
        {17408, 5120, true},
        {5120, 17408, true},
        {512, 192, false},   // extra: K % 128 != 0 exercises the one-group slab path
    };
    const int Ms[] = {1, 4, 8, 16, 33, 64};
    const int nthreads = std::max(1u, std::thread::hardware_concurrency());

    int fails = 0, cases = 0;
    for (int si = 0; si < (int) (sizeof(shapes) / sizeof(shapes[0])); ++si) {
        const int N = shapes[si].N, K = shapes[si].K;
        const int NG = K / 64;
        std::mt19937 rng(1000 + si);

        // Planar weights: every bit pattern is a valid 2-bit / 1-bit field.
        std::vector<uint8_t> lo_p((size_t) N * K / 4), hi_p((size_t) N * K / 8);
        for (auto& b : lo_p) b = (uint8_t) rng();
        for (auto& b : hi_p) b = (uint8_t) rng();
        std::vector<uint8_t> lut((size_t) NG * 8);
        for (auto& b : lut) b = rand_e4m3(rng);
        std::vector<float> bs((size_t) NG * N);
        std::uniform_real_distribution<float> ubs(0.02f, 0.2f);
        for (auto& v : bs) v = ubs(rng);

        // Reference weight values (e4m3 of the centroid, before the group scale).
        std::vector<float> Wf((size_t) N * K);
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) {
                const uint32_t lo2 = (lo_p[(size_t) n * (K / 4) + k / 4] >> (2 * (k & 3))) & 3u;
                const uint32_t hb = (hi_p[(size_t) n * (K / 8) + k / 8] >> (k & 7)) & 1u;
                const uint8_t byte = lut[(size_t) (k / 64) * 8 + (lo2 | (hb << 2))];
                Wf[(size_t) n * K + k] = e4m3_to_f(byte);
            }
        }

        // Planar -> packed (kernel layout).
        std::vector<uint8_t> lo_k((size_t) N * K / 4), hi_k((size_t) N * K / 8);
        rdna4_ml83_decode_pack(lo_p.data(), hi_p.data(), lo_k.data(), hi_k.data(), N, K);

        uint8_t *dLo = nullptr, *dHi = nullptr, *dLut = nullptr;
        float* dBs = nullptr;
        CHECK(hipMalloc(&dLo, lo_k.size()));
        CHECK(hipMalloc(&dHi, hi_k.size()));
        CHECK(hipMalloc(&dLut, lut.size()));
        CHECK(hipMalloc(&dBs, bs.size() * sizeof(float)));
        CHECK(hipMemcpy(dLo, lo_k.data(), lo_k.size(), hipMemcpyHostToDevice));
        CHECK(hipMemcpy(dHi, hi_k.data(), hi_k.size(), hipMemcpyHostToDevice));
        CHECK(hipMemcpy(dLut, lut.data(), lut.size(), hipMemcpyHostToDevice));
        CHECK(hipMemcpy(dBs, bs.data(), bs.size() * sizeof(float), hipMemcpyHostToDevice));

        for (int M : Ms) {
            const int M_pad = ((M + 15) / 16) * 16;   // exercises rows >= M in A
            std::mt19937 rngA(77 + 131 * si + M);
            std::vector<uint8_t> Ab((size_t) M_pad * K);
            for (auto& b : Ab) b = rand_e4m3(rngA);
            std::vector<float> Af((size_t) M_pad * K);
            for (size_t i = 0; i < Af.size(); ++i) Af[i] = e4m3_to_f(Ab[i]);
            std::vector<float> as(M_pad);
            std::uniform_real_distribution<float> uas(0.5f, 2.0f);
            for (auto& v : as) v = uas(rngA);

            std::vector<float> ref((size_t) M * N), C((size_t) M * N, -1234.f);
            ref_gemm(M, N, K, Af, Wf, bs, as, ref, nthreads);
            float max_ref = 0.f;
            for (float v : ref) max_ref = std::max(max_ref, std::fabs(v));

            uint8_t* dA = nullptr;
            float *dAs = nullptr, *dC = nullptr;
            CHECK(hipMalloc(&dA, Ab.size()));
            CHECK(hipMalloc(&dAs, as.size() * sizeof(float)));
            CHECK(hipMalloc(&dC, C.size() * sizeof(float)));
            CHECK(hipMemcpy(dA, Ab.data(), Ab.size(), hipMemcpyHostToDevice));
            CHECK(hipMemcpy(dAs, as.data(), as.size() * sizeof(float), hipMemcpyHostToDevice));

            const bool launched = rdna4_gemm_ml83_decode(M, dA, dLo, dHi, dLut, dC, dAs, dBs, M_pad, N, K, 0, 0);
            CHECK(hipDeviceSynchronize());
            CHECK(hipGetLastError());
            CHECK(hipMemcpy(C.data(), dC, C.size() * sizeof(float), hipMemcpyDeviceToHost));

            float max_err = 0.f;
            for (size_t i = 0; i < C.size(); ++i) {
                const float e = std::fabs(C[i] - ref[i]);
                max_err = std::isnan(e) ? e : std::max(max_err, e);
            }
            const float tol = 2e-3f * max_ref + 1e-5f;
            const bool pass = launched && (max_err <= tol);
            ++cases;
            if (!pass) ++fails;
            printf("[%s] N=%d K=%d M=%d max_err=%.3e max_ref=%.3e tol=%.3e%s\n", pass ? "PASS" : "FAIL", N, K, M,
                   max_err, max_ref, tol, launched ? "" : " (launcher returned false)");
            fflush(stdout);

            CHECK(hipFree(dA));
            CHECK(hipFree(dAs));
            CHECK(hipFree(dC));
        }

        CHECK(hipFree(dLo));
        CHECK(hipFree(dHi));
        CHECK(hipFree(dLut));
        CHECK(hipFree(dBs));
    }

    printf("correctness: %d/%d cases passed\n", cases - fails, cases);

    // Bench: M=1 and M=8 on the large shapes. Median over 50 timed launches.
    if (fails == 0) {
        const int bench_Ms[] = {1, 8};
        for (const Shape& sh : shapes) {
            if (!sh.bench) continue;
            const int N = sh.N, K = sh.K, NG = K / 64;
            std::mt19937 rng(4242 + N + K);
            std::vector<uint8_t> lo_k((size_t) N * K / 4), hi_k((size_t) N * K / 8);
            for (auto& b : lo_k) b = (uint8_t) rng();   // packed layout: random bytes are valid
            for (auto& b : hi_k) b = (uint8_t) rng();
            std::vector<uint8_t> lut((size_t) NG * 8);
            for (auto& b : lut) b = rand_e4m3(rng);
            std::vector<float> bs((size_t) NG * N, 0.05f);

            uint8_t *dLo = nullptr, *dHi = nullptr, *dLut = nullptr;
            float* dBs = nullptr;
            CHECK(hipMalloc(&dLo, lo_k.size()));
            CHECK(hipMalloc(&dHi, hi_k.size()));
            CHECK(hipMalloc(&dLut, lut.size()));
            CHECK(hipMalloc(&dBs, bs.size() * sizeof(float)));
            CHECK(hipMemcpy(dLo, lo_k.data(), lo_k.size(), hipMemcpyHostToDevice));
            CHECK(hipMemcpy(dHi, hi_k.data(), hi_k.size(), hipMemcpyHostToDevice));
            CHECK(hipMemcpy(dLut, lut.data(), lut.size(), hipMemcpyHostToDevice));
            CHECK(hipMemcpy(dBs, bs.data(), bs.size() * sizeof(float), hipMemcpyHostToDevice));

            const double wbytes = (double) N * K * 3.0 / 8.0 + (double) NG * N * 4.0;
            for (int M : bench_Ms) {
                const int M_pad = ((M + 15) / 16) * 16;
                std::vector<uint8_t> Ab((size_t) M_pad * K, 0x38);   // e4m3 1.0
                std::vector<float> as(M_pad, 1.0f);
                uint8_t* dA = nullptr;
                float *dAs = nullptr, *dC = nullptr;
                CHECK(hipMalloc(&dA, Ab.size()));
                CHECK(hipMalloc(&dAs, as.size() * sizeof(float)));
                CHECK(hipMalloc(&dC, (size_t) M * N * sizeof(float)));
                CHECK(hipMemcpy(dA, Ab.data(), Ab.size(), hipMemcpyHostToDevice));
                CHECK(hipMemcpy(dAs, as.data(), as.size() * sizeof(float), hipMemcpyHostToDevice));

                hipEvent_t t0, t1;
                CHECK(hipEventCreate(&t0));
                CHECK(hipEventCreate(&t1));
                for (int w = 0; w < 5; ++w)
                    rdna4_gemm_ml83_decode(M, dA, dLo, dHi, dLut, dC, dAs, dBs, M_pad, N, K, 0, 0);
                CHECK(hipDeviceSynchronize());

                std::vector<float> times;
                for (int it = 0; it < 50; ++it) {
                    CHECK(hipEventRecord(t0, 0));
                    rdna4_gemm_ml83_decode(M, dA, dLo, dHi, dLut, dC, dAs, dBs, M_pad, N, K, 0, 0);
                    CHECK(hipEventRecord(t1, 0));
                    CHECK(hipEventSynchronize(t1));
                    float ms = 0.f;
                    CHECK(hipEventElapsedTime(&ms, t0, t1));
                    times.push_back(ms * 1000.f);
                }
                CHECK(hipGetLastError());
                std::nth_element(times.begin(), times.begin() + 25, times.end());
                const double med_us = times[25];
                const double gbps = wbytes / (med_us * 1e-6) / 1e9;
                printf("BENCH N=%d K=%d M=%d: median %.1f us, %.1f GB/s (weights+scales %.2f MB)\n", N, K, M,
                       med_us, gbps, wbytes / 1e6);
                fflush(stdout);

                CHECK(hipEventDestroy(t0));
                CHECK(hipEventDestroy(t1));
                CHECK(hipFree(dA));
                CHECK(hipFree(dAs));
                CHECK(hipFree(dC));
            }

            CHECK(hipFree(dLo));
            CHECK(hipFree(dHi));
            CHECK(hipFree(dLut));
            CHECK(hipFree(dBs));
        }
    }

    if (fails == 0) {
        printf("ML83 DECODE OK\n");
        return 0;
    }
    printf("ML83 DECODE FAILED: %d of %d cases\n", fails, cases);
    return 1;
}
