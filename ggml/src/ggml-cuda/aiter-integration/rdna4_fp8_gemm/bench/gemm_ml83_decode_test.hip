// gemm_ml83_decode_test.hip - correctness and bench for rdna4_gemm_ml83_decode
// and rdna4_gemm_ml83_decode_pair_m64.
//
// Flow per shape: random planar 3-bit weights -> rdna4_ml83_decode_pack -> kernel.
// Reference: CPU, same numerics (fp8 values, fp32 group sums, per-group scale).
// Pair cases: two weight sets sharing A; each pair output must equal the
// corresponding single launch bit-for-bit and match the reference.
// Bench: weight copies rotate over >= 256 MB per timed launch so the weight
// stream is not served from the last-level cache (same as the ml8-4 bench).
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

// One weight set in host form: packed kernel layout plus the reference weights.
struct HostSet {
    std::vector<uint8_t> lo_k, hi_k, lut;
    std::vector<float> bs, Wf;
};

static void build_set(int N, int K, uint32_t seed, HostSet& hs) {
    const int NG = K / 64;
    std::mt19937 rng(seed);
    // Planar weights: every bit pattern is a valid 2-bit / 1-bit field.
    std::vector<uint8_t> lo_p((size_t) N * K / 4), hi_p((size_t) N * K / 8);
    for (auto& b : lo_p) b = (uint8_t) rng();
    for (auto& b : hi_p) b = (uint8_t) rng();
    hs.lut.assign((size_t) NG * 8, 0);
    for (auto& b : hs.lut) b = rand_e4m3(rng);
    hs.bs.assign((size_t) NG * N, 0.f);
    std::uniform_real_distribution<float> ubs(0.02f, 0.2f);
    for (auto& v : hs.bs) v = ubs(rng);

    // Reference weight values (e4m3 of the centroid, before the group scale).
    hs.Wf.assign((size_t) N * K, 0.f);
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            const uint32_t lo2 = (lo_p[(size_t) n * (K / 4) + k / 4] >> (2 * (k & 3))) & 3u;
            const uint32_t hb = (hi_p[(size_t) n * (K / 8) + k / 8] >> (k & 7)) & 1u;
            const uint8_t byte = hs.lut[(size_t) (k / 64) * 8 + (lo2 | (hb << 2))];
            hs.Wf[(size_t) n * K + k] = e4m3_to_f(byte);
        }
    }
    // Planar -> packed (kernel layout).
    hs.lo_k.assign((size_t) N * K / 4, 0);
    hs.hi_k.assign((size_t) N * K / 8, 0);
    rdna4_ml83_decode_pack(lo_p.data(), hi_p.data(), hs.lo_k.data(), hs.hi_k.data(), N, K);
}

struct DevSet {
    uint8_t *lo = nullptr, *hi = nullptr, *lut = nullptr;
    float* bs = nullptr;
};

static DevSet upload_set(const HostSet& hs) {
    DevSet d;
    CHECK(hipMalloc(&d.lo, hs.lo_k.size()));
    CHECK(hipMalloc(&d.hi, hs.hi_k.size()));
    CHECK(hipMalloc(&d.lut, hs.lut.size()));
    CHECK(hipMalloc(&d.bs, hs.bs.size() * sizeof(float)));
    CHECK(hipMemcpy(d.lo, hs.lo_k.data(), hs.lo_k.size(), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d.hi, hs.hi_k.data(), hs.hi_k.size(), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d.lut, hs.lut.data(), hs.lut.size(), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d.bs, hs.bs.data(), hs.bs.size() * sizeof(float), hipMemcpyHostToDevice));
    return d;
}

static void free_set(DevSet& d) {
    CHECK(hipFree(d.lo));
    CHECK(hipFree(d.hi));
    CHECK(hipFree(d.lut));
    CHECK(hipFree(d.bs));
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
        HostSet hs0, hs1;
        build_set(N, K, 1000 + si, hs0);
        build_set(N, K, 9000 + si, hs1);
        DevSet d0 = upload_set(hs0), d1 = upload_set(hs1);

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

            std::vector<float> ref0((size_t) M * N), ref1((size_t) M * N);
            ref_gemm(M, N, K, Af, hs0.Wf, hs0.bs, as, ref0, nthreads);
            ref_gemm(M, N, K, Af, hs1.Wf, hs1.bs, as, ref1, nthreads);
            float max_ref = 0.f;
            for (float v : ref0) max_ref = std::max(max_ref, std::fabs(v));
            for (float v : ref1) max_ref = std::max(max_ref, std::fabs(v));

            uint8_t* dA = nullptr;
            float *dAs = nullptr, *dC0 = nullptr, *dC1 = nullptr;
            CHECK(hipMalloc(&dA, Ab.size()));
            CHECK(hipMalloc(&dAs, as.size() * sizeof(float)));
            CHECK(hipMalloc(&dC0, (size_t) M * N * sizeof(float)));
            CHECK(hipMalloc(&dC1, (size_t) M * N * sizeof(float)));
            CHECK(hipMemcpy(dA, Ab.data(), Ab.size(), hipMemcpyHostToDevice));
            CHECK(hipMemcpy(dAs, as.data(), as.size() * sizeof(float), hipMemcpyHostToDevice));

            std::vector<float> C0((size_t) M * N, -1234.f), C1((size_t) M * N, -1234.f);
            const bool l0 = rdna4_gemm_ml83_decode(M, dA, d0.lo, d0.hi, d0.lut, dC0, dAs, d0.bs, M_pad, N, K, 0, 0);
            const bool l1 = rdna4_gemm_ml83_decode(M, dA, d1.lo, d1.hi, d1.lut, dC1, dAs, d1.bs, M_pad, N, K, 0, 0);
            CHECK(hipDeviceSynchronize());
            CHECK(hipGetLastError());
            CHECK(hipMemcpy(C0.data(), dC0, C0.size() * sizeof(float), hipMemcpyDeviceToHost));
            CHECK(hipMemcpy(C1.data(), dC1, C1.size() * sizeof(float), hipMemcpyDeviceToHost));

            auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
                float e_max = 0.f;
                for (size_t i = 0; i < a.size(); ++i) {
                    const float e = std::fabs(a[i] - b[i]);
                    e_max = std::isnan(e) ? e : std::max(e_max, e);
                }
                return e_max;
            };
            const float tol = 2e-3f * max_ref + 1e-5f;
            {
                const float err = max_diff(C0, ref0);
                const bool pass = l0 && (err <= tol);
                ++cases;
                if (!pass) ++fails;
                printf("[%s] single N=%d K=%d M=%d max_err=%.3e max_ref=%.3e tol=%.3e%s\n", pass ? "PASS" : "FAIL",
                       N, K, M, err, max_ref, tol, l0 ? "" : " (launcher returned false)");
                fflush(stdout);
            }
            {
                const float err = max_diff(C1, ref1);
                const bool pass = l1 && (err <= tol);
                ++cases;
                if (!pass) ++fails;
                printf("[%s] single(set1) N=%d K=%d M=%d max_err=%.3e max_ref=%.3e tol=%.3e%s\n", pass ? "PASS" : "FAIL",
                       N, K, M, err, max_ref, tol, l1 ? "" : " (launcher returned false)");
                fflush(stdout);
            }

#ifndef ML83_NO_PAIR
            {
                std::vector<float> P0((size_t) M * N, -1234.f), P1((size_t) M * N, -1234.f);
                float *dP0 = nullptr, *dP1 = nullptr;
                CHECK(hipMalloc(&dP0, (size_t) M * N * sizeof(float)));
                CHECK(hipMalloc(&dP1, (size_t) M * N * sizeof(float)));
                const bool lp = rdna4_gemm_ml83_decode_pair_m64(M, dA, d0.lo, d0.hi, d0.lut, dP0, d0.bs,
                                                                d1.lo, d1.hi, d1.lut, dP1, d1.bs, dAs, M_pad, N, K,
                                                                /*n_splits=*/0, 0);
                CHECK(hipDeviceSynchronize());
                CHECK(hipGetLastError());
                CHECK(hipMemcpy(P0.data(), dP0, P0.size() * sizeof(float), hipMemcpyDeviceToHost));
                CHECK(hipMemcpy(P1.data(), dP1, P1.size() * sizeof(float), hipMemcpyDeviceToHost));
                const bool bit0 = std::memcmp(P0.data(), C0.data(), P0.size() * sizeof(float)) == 0;
                const bool bit1 = std::memcmp(P1.data(), C1.data(), P1.size() * sizeof(float)) == 0;
                const float err = std::max(max_diff(P0, ref0), max_diff(P1, ref1));
                const bool pass = lp && bit0 && bit1 && (err <= tol);
                ++cases;
                if (!pass) ++fails;
                printf("[%s] pair N=%d K=%d M=%d max_err=%.3e tol=%.3e bitexact=%d%d%s\n", pass ? "PASS" : "FAIL", N,
                       K, M, err, tol, (int) bit0, (int) bit1, lp ? "" : " (launcher returned false)");
                fflush(stdout);
                CHECK(hipFree(dP0));
                CHECK(hipFree(dP1));
            }
#endif

            CHECK(hipFree(dA));
            CHECK(hipFree(dAs));
            CHECK(hipFree(dC0));
            CHECK(hipFree(dC1));
        }

        free_set(d0);
        free_set(d1);
    }

    printf("correctness: %d/%d cases passed\n", cases - fails, cases);

    // Bench: M=1 and M=8 on the large shapes. Median over 50 timed launches,
    // weight copies rotated over >= 256 MB.
    if (fails == 0) {
        const int bench_Ms[] = {1, 8};
        for (const Shape& sh : shapes) {
            if (!sh.bench) continue;
            const int N = sh.N, K = sh.K, NG = K / 64;
            const double wbytes = (double) N * K * 3.0 / 8.0 + (double) NG * N * 4.0;
            const int nrot = std::max(2, (int) std::ceil(256e6 / wbytes));
            std::vector<DevSet> rot;
            std::vector<HostSet> host(1);
            for (int r = 0; r < nrot; ++r) {
                // Packed layout: random bytes are valid; the reference is not needed here.
                std::mt19937 rng(4242 + N + K + 17 * r);
                HostSet hs;
                hs.lo_k.resize((size_t) N * K / 4);
                hs.hi_k.resize((size_t) N * K / 8);
                for (auto& b : hs.lo_k) b = (uint8_t) rng();
                for (auto& b : hs.hi_k) b = (uint8_t) rng();
                hs.lut.resize((size_t) NG * 8);
                for (auto& b : hs.lut) b = rand_e4m3(rng);
                hs.bs.assign((size_t) NG * N, 0.05f);
                rot.push_back(upload_set(hs));
            }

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
                // Batched timing (same method as gemm_ml84_decode_v2_bench): 20 back-to-back
                // launches between two events, per-launch mean; median over 11 batches
                // (first batch dropped). Host launch overhead is amortized out.
                auto median_us = [&](auto&& launch) {
                    for (int w = 0; w < 300; ++w) launch(w);   // long warm-up: clocks ramp before timing
                    CHECK(hipDeviceSynchronize());
                    std::vector<float> times;
                    int it = 0;
                    for (int b = 0; b < 11; ++b) {
                        CHECK(hipEventRecord(t0, 0));
                        for (int i = 0; i < 20; ++i) launch(it++);
                        CHECK(hipEventRecord(t1, 0));
                        CHECK(hipEventSynchronize(t1));
                        float ms = 0.f;
                        CHECK(hipEventElapsedTime(&ms, t0, t1));
                        if (b > 0) times.push_back(ms * 1000.f / 20.f);
                    }
                    CHECK(hipGetLastError());
                    std::nth_element(times.begin(), times.begin() + 5, times.end());
                    return (double) times[5];
                };

                const double med_us = median_us([&](int it) {
                    const DevSet& d = rot[it % nrot];
                    rdna4_gemm_ml83_decode(M, dA, d.lo, d.hi, d.lut, dC, dAs, d.bs, M_pad, N, K, 0, 0);
                });
                const double gbps = wbytes / (med_us * 1e-6) / 1e9;
                printf("BENCH N=%d K=%d M=%d: median %.1f us, %.1f GB/s (weights+scales %.2f MB, rot=%d)\n", N, K, M,
                       med_us, gbps, wbytes / 1e6, nrot);
                fflush(stdout);

#ifndef ML83_NO_PAIR
                const double pair_us = median_us([&](int it) {
                    const DevSet& d0 = rot[it % nrot];
                    const DevSet& d1 = rot[(it + 1) % nrot];
                    rdna4_gemm_ml83_decode_pair_m64(M, dA, d0.lo, d0.hi, d0.lut, dC, d0.bs, d1.lo, d1.hi, d1.lut, dC,
                                                    d1.bs, dAs, M_pad, N, K, /*n_splits=*/0, 0);
                });
                printf("BENCH-PAIR N=%d K=%d M=%d: median %.1f us for 2 GEMMs (%.2f x single, %.1f GB/s on 2 sets)\n",
                       N, K, M, pair_us, pair_us / med_us, 2.0 * wbytes / (pair_us * 1e-6) / 1e9);
                fflush(stdout);
#endif

                CHECK(hipEventDestroy(t0));
                CHECK(hipEventDestroy(t1));
                CHECK(hipFree(dA));
                CHECK(hipFree(dAs));
                CHECK(hipFree(dC));
            }

            for (DevSet& d : rot) free_set(d);
        }
    }

    if (fails == 0) {
        printf("ML83 DECODE OK\n");
        return 0;
    }
    printf("ML83 DECODE FAILED: %d of %d cases\n", fails, cases);
    return 1;
}
