// test-xdev-dma-bench.cpp -- copy-engine transfers between device 0 (R9700) and device 1 (RX 9070 XT, TB3) at IKF_TP=2
// exchange sizes, through ROCr directly (hsa_amd_memory_async_copy): hipMemcpyAsync across these two devices segfaults in
// libamdhip64 (ROCm 10.2.0, one-way peer access). Not a ctest test; needs both GPUs.
// Per size: pull (dev0 memory -> dev1 memory), push (dev1 -> dev0), both at once.
// us = mean per transfer over --iters transfers (each waits for the previous: latency + transfer), GB/s = bytes / us.
#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <algorithm>
#include <chrono>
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
#define HCHECK(x)                                                                                   \
    do {                                                                                            \
        hsa_status_t s_ = (x);                                                                      \
        if (s_ != HSA_STATUS_SUCCESS) {                                                             \
            const char * m_ = nullptr; hsa_status_string(s_, &m_);                                  \
            fprintf(stderr, "%s:%d: hsa %d %s\n", __FILE__, __LINE__, (int) s_, m_ ? m_ : "");       \
            exit(1);                                                                                \
        }                                                                                           \
    } while (0)

static std::vector<hsa_agent_t> g_gpus;
static hsa_status_t agent_cb(hsa_agent_t a, void *) {
    hsa_device_type_t t;
    hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t);
    if (t == HSA_DEVICE_TYPE_GPU) g_gpus.push_back(a);
    return HSA_STATUS_SUCCESS;
}

// --overlap: device-1 kernels that stand in for prefill compute, alone and with a concurrent transfer of the ml8_4 exchange
// size (3.1 MB per 1024-token chunk direction-sum), to see whether the transfer and the compute overlap.
//   fma_k   : compute-bound (register FMAs), grid fills the GPU
//   strm_k  : memory-streaming (read + write a 256 MB buffer)
//   xfer_k  : shader pull of n bytes from device-0 memory (volatile 16-byte loads) into device-1 memory, nb blocks
__global__ void __launch_bounds__(256) fma_k(float * out, int reps) {
    float a = threadIdx.x * 1e-3f, b = 1.0001f, c = 0.9999f, d = blockIdx.x * 1e-4f;
    for (int r = 0; r < reps; ++r) {
#pragma unroll 16
        for (int i = 0; i < 64; ++i) { a = fmaf(a, b, c); d = fmaf(d, c, b); }
    }
    if (a + d == 12345.f) out[0] = a;
}
__global__ void __launch_bounds__(256) strm_k(const float4 * __restrict__ a, float4 * __restrict__ b, size_t n, int reps) {
    for (int r = 0; r < reps; ++r)
        for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
            float4 v = a[i]; v.x += 1.0f; b[i] = v;
        }
}
typedef unsigned int u4v __attribute__((ext_vector_type(4)));
__global__ void __launch_bounds__(256) xfer_k(const u4v * src, u4v * dst, size_t n16) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (size_t) gridDim.x * blockDim.x)
        dst[i] = *(const volatile u4v *) (src + i);
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int iters = 200;
    if (argc > 2 && !strcmp(argv[1], "--iters")) iters = atoi(argv[2]);
    int n = 0;
    CHECK(hipGetDeviceCount(&n));
    if (n < 2) { fprintf(stderr, "need two devices\n"); return 1; }
    CHECK(hipSetDevice(1));
    const hipError_t pe = hipDeviceEnablePeerAccess(0, 0);
    if (pe != hipSuccess && pe != hipErrorPeerAccessAlreadyEnabled) { fprintf(stderr, "peer 1->0: %s\n", hipGetErrorString(pe)); return 1; }
    HCHECK(hsa_iterate_agents(agent_cb, nullptr));
    if (g_gpus.size() < 2) { fprintf(stderr, "hsa: %zu gpu agents\n", g_gpus.size()); return 1; }
    char n0[64] = {}, n1[64] = {};
    hsa_agent_get_info(g_gpus[0], (hsa_agent_info_t) HSA_AMD_AGENT_INFO_PRODUCT_NAME, n0);
    hsa_agent_get_info(g_gpus[1], (hsa_agent_info_t) HSA_AMD_AGENT_INFO_PRODUCT_NAME, n1);
    fprintf(stderr, "hsa agent 0: %s, agent 1: %s\n", n0, n1);
    hsa_agent_t a0 = g_gpus[0], a1 = g_gpus[1];   // HIP device 0 = R9700, 1 = 9070
    if (strstr(n0, "9070")) { a0 = g_gpus[1]; a1 = g_gpus[0]; }
    const size_t maxb = (size_t) 8 << 20;
    void * d0 = nullptr, * d0b = nullptr, * d1 = nullptr, * d1b = nullptr;
    CHECK(hipSetDevice(0));
    CHECK(hipMalloc(&d0, maxb));
    CHECK(hipMalloc(&d0b, maxb));
    CHECK(hipSetDevice(1));
    CHECK(hipMalloc(&d1, maxb));
    CHECK(hipMalloc(&d1b, maxb));
    CHECK(hipDeviceSynchronize());
    {   // both agents may access all four buffers (the copy engines read / write across the link)
        // only device 1 may reach device 0 memory (one-way peer): grant device 1 on the device-0 buffers
        for (void * p : { d0, d0b }) HCHECK(hsa_amd_agents_allow_access(1, &a1, nullptr, p));
        fprintf(stderr, "allow_access ok\n");
    }
    hsa_signal_t sg, sg2;
    HCHECK(hsa_signal_create(1, 0, nullptr, &sg));
    HCHECK(hsa_signal_create(1, 0, nullptr, &sg2));
    auto wait = [](hsa_signal_t s) {
        const auto t0 = std::chrono::steady_clock::now();
        while (hsa_signal_wait_scacquire(s, HSA_SIGNAL_CONDITION_LT, 1, 1000000, HSA_WAIT_STATE_ACTIVE) >= 1) {
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > 1.0) {
                fprintf(stderr, "copy did not complete in 1 s\n");
                exit(2);
            }
        }
    };
    fprintf(stderr, "setup ok\n");
    if (argc > 1 && !strcmp(argv[argc - 1], "--overlap")) {
        CHECK(hipSetDevice(1));
        const size_t xb = (size_t) 3200 * 1024;   // ~3.1 MB
        const size_t nb = (size_t) 256 << 20, n4 = nb / 16;
        float4 * ba = nullptr, * bb = nullptr; float * fo = nullptr;
        CHECK(hipMalloc(&ba, nb)); CHECK(hipMalloc(&bb, nb)); CHECK(hipMalloc(&fo, 64)); CHECK(hipMemset(ba, 0, nb));
        hipStream_t sc, sx;
        CHECK(hipStreamCreate(&sc)); CHECK(hipStreamCreate(&sx));
        hipEvent_t c0, c1, x0, x1;
        CHECK(hipEventCreate(&c0)); CHECK(hipEventCreate(&c1)); CHECK(hipEventCreate(&x0)); CHECK(hipEventCreate(&x1));
        auto launch_compute = [&](int kind) {
            CHECK(hipEventRecord(c0, sc));
            if (kind == 0) hipLaunchKernelGGL(fma_k, dim3(64 * 16), dim3(256), 0, sc, fo, 1200);
            else hipLaunchKernelGGL(strm_k, dim3(1024), dim3(256), 0, sc, (const float4 *) ba, bb, n4, 4);
            CHECK(hipEventRecord(c1, sc));
        };
        auto ms = [&](hipEvent_t a_, hipEvent_t b_) { float m = 0.f; CHECK(hipEventElapsedTime(&m, a_, b_)); return (double) m; };
        auto sdma = [&]() -> double {   // pull d0 -> d1 by device 1's copy engine, host-timed
            hsa_signal_store_relaxed(sg, 1);
            const auto t0 = std::chrono::steady_clock::now();
            HCHECK(hsa_amd_memory_async_copy(d1, a1, d0, a1, xb, 0, nullptr, sg));
            wait(sg);
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };
        printf("overlap,compute,mode,compute_ms_alone,compute_ms_with,xfer_ms_alone,xfer_ms_with\n");
        for (int kind = 0; kind < 2; ++kind) {
            const char * kn = kind == 0 ? "fma" : "stream";
            for (int w = 0; w < 3; ++w) { launch_compute(kind); CHECK(hipStreamSynchronize(sc)); }
            std::vector<double> ca;
            for (int i = 0; i < 10; ++i) { launch_compute(kind); CHECK(hipStreamSynchronize(sc)); ca.push_back(ms(c0, c1)); }
            std::sort(ca.begin(), ca.end());
            const double c_alone = ca[ca.size() / 2];
            // SDMA
            std::vector<double> xa, cw, xw;
            for (int i = 0; i < 10; ++i) xa.push_back(sdma());
            for (int i = 0; i < 10; ++i) {
                launch_compute(kind);
                xw.push_back(sdma());
                CHECK(hipStreamSynchronize(sc));
                cw.push_back(ms(c0, c1));
            }
            std::sort(xa.begin(), xa.end()); std::sort(cw.begin(), cw.end()); std::sort(xw.begin(), xw.end());
            printf("overlap,%s,sdma,%.3f,%.3f,%.3f,%.3f\n", kn, c_alone, cw[5], xa[5], xw[5]);
            // shader transfer kernel on a second stream, nb blocks
            for (int blocks : { 4, 8, 16, 64 }) {
                std::vector<double> sxa, scw, sxw;
                for (int i = 0; i < 10; ++i) {
                    CHECK(hipEventRecord(x0, sx));
                    hipLaunchKernelGGL(xfer_k, dim3(blocks), dim3(256), 0, sx, (const u4v *) d0, (u4v *) d1, xb / 16);
                    CHECK(hipEventRecord(x1, sx));
                    CHECK(hipStreamSynchronize(sx));
                    sxa.push_back(ms(x0, x1));
                }
                for (int i = 0; i < 10; ++i) {
                    launch_compute(kind);
                    CHECK(hipEventRecord(x0, sx));
                    hipLaunchKernelGGL(xfer_k, dim3(blocks), dim3(256), 0, sx, (const u4v *) d0, (u4v *) d1, xb / 16);
                    CHECK(hipEventRecord(x1, sx));
                    CHECK(hipStreamSynchronize(sx));
                    CHECK(hipStreamSynchronize(sc));
                    sxw.push_back(ms(x0, x1));
                    scw.push_back(ms(c0, c1));
                }
                std::sort(sxa.begin(), sxa.end()); std::sort(scw.begin(), scw.end()); std::sort(sxw.begin(), sxw.end());
                printf("overlap,%s,shader%d,%.3f,%.3f,%.3f,%.3f\n", kn, blocks, c_alone, scw[5], sxa[5], sxw[5]);
            }
        }
        return 0;
    }
    printf("bytes,pull_us,pull_GBps,push_us,push_GBps,both_us,both_GBps_each\n");
    for (size_t bytes : { (size_t) 262144, (size_t) 1 << 20, (size_t) 4 << 20, (size_t) 8 << 20 }) {
        auto run = [&](int mode) -> double {   // 0 pull, 1 push, 2 both
            auto one = [&]() {
                hsa_signal_store_relaxed(sg, 1);
                if (mode == 2) hsa_signal_store_relaxed(sg2, 1);
                if (mode != 1) HCHECK(hsa_amd_memory_async_copy(d1, a1, d0, a1, bytes, 0, nullptr, sg));
                else           HCHECK(hsa_amd_memory_async_copy(d0b, a1, d1b, a1, bytes, 0, nullptr, sg));
                if (mode == 2) HCHECK(hsa_amd_memory_async_copy(d0b, a1, d1b, a1, bytes, 0, nullptr, sg2));
                wait(sg);
                if (mode == 2) wait(sg2);
            };
            for (int i = 0; i < 10; i++) one();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; i++) one();
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
        };
        const double pl = run(0), ps = run(1), bo = run(2);
        printf("%zu,%.1f,%.2f,%.1f,%.2f,%.1f,%.2f\n", bytes, pl, bytes / pl / 1e3, ps, bytes / ps / 1e3, bo, bytes / bo / 1e3);
    }
    return 0;
}
