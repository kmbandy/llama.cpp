// test-xdev-ovh-bench.cpp -- why are small kernels slower on the RX 9070 XT (TB3) than on the R9700 (same gfx1201)?
// Not a ctest test. ONE device (the first visible); run it on each card (HIP_VISIBLE_DEVICES=0 / =1).
// Trace finding (2026-11-25): ikf_router1_k 78.8 vs 15.3 us (2048 one-wave blocks, each __threadfence + atomicAdd on a
// __device__ counter), ikf_attn_combine 91 vs 27, a rocclr memset 4.4 vs 1.2 us; MoE and big GEMVs equal.
// Variants (grid G blocks of 32 threads, each iteration one launch; us = mean over --iters launches, event timed):
//   empty      : nothing
//   work       : 64 float loads + FMA (a little device work)
//   fence      : work + __threadfence()
//   atom_glob  : work + atomicAdd on a __device__ global counter
//   atom_heap  : work + atomicAdd on a hipMalloc'd counter
//   fence_atom : work + __threadfence() + atomicAdd on the __device__ counter (router1 pattern)
//   fa_heap    : same on the hipMalloc'd counter
// Grids: --grid list (default 1,64,512,2048).

#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(x)                                                                                    \
    do {                                                                                            \
        hipError_t e_ = (x);                                                                        \
        if (e_ != hipSuccess) {                                                                     \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e_));              \
            exit(1);                                                                                \
        }                                                                                           \
    } while (0)

__device__ unsigned int g_ctr[64];

template <int V>
__global__ void __launch_bounds__(256) ovh_k(const float * __restrict__ x, float * __restrict__ y, unsigned int * hctr) {
    if (V == 0) return;
    if (V == 7) { if ((uintptr_t) x == 1u) y[0] = 1.f; return; }   // kernarg read only
    float acc = 0.f;
    const float * p = x + (V == 8 ? 0 : (size_t) blockIdx.x * 64);  // 8: every block loads the same 256 B
    for (int i = threadIdx.x; i < 64; i += 32) acc += p[i] * 1.0001f;
    if (V == 2 || V == 5 || V == 6) __threadfence();
    if (threadIdx.x == 0) {
        if (V == 3 || V == 5) atomicAdd(&g_ctr[blockIdx.x & 63], 1u);
        if (V == 4 || V == 6) atomicAdd(&hctr[blockIdx.x & 63], 1u);
    }
    if (acc == 12345.f) y[blockIdx.x] = acc;   // keep the loads
}

int main(int argc, char ** argv) {
    int iters = 200, bs = 32; double tl_sec = 0.0;
    std::vector<int> grids = { 256, 512, 640, 768, 1024, 1536, 2048, 4096 };
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bs") && i + 1 < argc) bs = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--timeline") && i + 1 < argc) tl_sec = atof(argv[++i]);
        else if (!strcmp(argv[i], "--grid") && i + 1 < argc) {
            grids.clear();
            for (char * s = argv[++i]; *s;) { grids.push_back((int) strtol(s, &s, 10)); if (*s == ',') s++; }
        } else { fprintf(stderr, "usage: %s [--iters N] [--grid list]\n", argv[0]); return 1; }
    }
    CHECK(hipSetDevice(0));
    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, 0));
    const int gmax = 4096;
    float * x = nullptr, * y = nullptr;
    unsigned int * hctr = nullptr;
    CHECK(hipMalloc(&x, (size_t) gmax * 64 * sizeof(float)));
    CHECK(hipMalloc(&y, (size_t) gmax * sizeof(float)));
    CHECK(hipMalloc(&hctr, 64 * sizeof(unsigned int)));
    CHECK(hipMemset(x, 0, (size_t) gmax * 64 * sizeof(float)));
    CHECK(hipMemset(hctr, 0, 64 * sizeof(unsigned int)));
    hipStream_t st;
    hipEvent_t a, b;
    CHECK(hipStreamCreate(&st));
    CHECK(hipEventCreate(&a));
    CHECK(hipEventCreate(&b));
    if (tl_sec > 0.0) {
        // timeline: work kernel, grid 1000 x bs, launched continuously; per 50 ms window: launches and mean us/launch
        printf("t_ms,launches,us_per_launch\n");
        const auto t0 = std::chrono::steady_clock::now();
        double elapsed = 0.0;
        while (elapsed < tl_sec) {
            CHECK(hipEventRecord(a, st));
            int n = 0;
            const auto w0 = std::chrono::steady_clock::now();
            while (std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count() < 0.05 && n < 20000) {
                for (int i = 0; i < 50; i++) ovh_k<1><<<1000, bs, 0, st>>>(x, y, hctr);
                n += 50;
                CHECK(hipStreamSynchronize(st));
            }
            CHECK(hipEventRecord(b, st));
            CHECK(hipEventSynchronize(b));
            float ms = 0.f;
            CHECK(hipEventElapsedTime(&ms, a, b));
            elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("%.0f,%d,%.2f\n", elapsed * 1000.0, n, ms * 1000.0 / n);
            fflush(stdout);
        }
        return 0;
    }
    const char * names[9] = { "empty", "work", "fence", "atom_glob", "atom_heap", "fence_atom", "fa_heap", "karg_only", "same_addr" };
    printf("dev,variant,grid,us_per_launch\n");
    for (int g : grids) {
        if (g < 1 || g > gmax) continue;
        for (int v = 0; v < 9; v++) {
            if (v >= 2 && v <= 6) continue;   // fences/atomics: no effect (run 1)
            auto launch = [&]() {
                switch (v) {
                    case 0: ovh_k<0><<<g, bs, 0, st>>>(x, y, hctr); break;
                    case 1: ovh_k<1><<<g, bs, 0, st>>>(x, y, hctr); break;
                    case 2: ovh_k<2><<<g, bs, 0, st>>>(x, y, hctr); break;
                    case 3: ovh_k<3><<<g, bs, 0, st>>>(x, y, hctr); break;
                    case 4: ovh_k<4><<<g, bs, 0, st>>>(x, y, hctr); break;
                    case 5: ovh_k<5><<<g, bs, 0, st>>>(x, y, hctr); break;
                    case 6: ovh_k<6><<<g, bs, 0, st>>>(x, y, hctr); break;
                    case 7: ovh_k<7><<<g, bs, 0, st>>>(x, y, hctr); break;
                    default: ovh_k<8><<<g, bs, 0, st>>>(x, y, hctr); break;
                }
            };
            for (int i = 0; i < 20; i++) launch();
            CHECK(hipStreamSynchronize(st));
            double best = 1e30;
            for (int w = 0; w < 3; w++) {
                CHECK(hipEventRecord(a, st));
                for (int i = 0; i < iters; i++) launch();
                CHECK(hipEventRecord(b, st));
                CHECK(hipEventSynchronize(b));
                float ms = 0.f;
                CHECK(hipEventElapsedTime(&ms, a, b));
                best = best < ms * 1000.0 / iters ? best : ms * 1000.0 / iters;
            }
            CHECK(hipGetLastError());
            printf("%s,%s,%dx%d,%.2f\n", prop.name, names[v], g, bs, best);
            fflush(stdout);
        }
    }
    return 0;
}
