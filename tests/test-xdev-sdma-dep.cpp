// test-xdev-sdma-dep.cpp -- IKF_TP2_PP copy-engine path (ik-xdma.cu) on the two-card pair. Not a ctest test; needs both GPUs.
//  A: copy dev1 -> dev0 memory enqueued BEFORE its producer: busy kernel, fill, ikf_dma_release on device 1's stream.
//     Pass: data exact, and the copy completed after the fill (not before).
//  B: copy dev0 -> dev1 memory (executed by device 1's engine), producer on device 0's stream (device 0 initiates no peer
//     traffic: it writes its own memory and a host-memory signal). A device-1 kernel polls the destination's seq bytes.
//  C: device-1 compute kernels (memory-streaming, short dependent kernels) alone vs while both directions copy
//     (the exchange size of one 1024-row sub-chunk: 12288 jobs x 8 units x 16 B = 1.5 MiB each way), and vs the shader pull.
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
int ikf_dma_init(void);
unsigned ikf_dma_engines(void);
int ikf_dma_pool(int n);
void ikf_dma_reset(void);
int ikf_dma_release(int i, hipStream_t st);
int ikf_dma_copy(void * dst, const void * src, size_t bytes, int dep, int done, int e);
int ikf_dma_wait(int i, int ms);
void * ikf_dma_alloc_fine(int dv, size_t bytes);
}

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s -> %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); exit(2); } } while (0)
#define REQ(x) do { int r_ = (x); if (r_ != 0) { fprintf(stderr, "%s:%d %s -> %d\n", __FILE__, __LINE__, #x, r_); exit(2); } } while (0)

typedef unsigned int u4v __attribute__((ext_vector_type(4)));
__global__ void busy_k(float * o, int reps) {
    float a = threadIdx.x * 1e-3f;
    for (int r = 0; r < reps; ++r) a = fmaf(a, 1.0001f, 0.9999f);
    if (a == 12345.f) o[0] = a;
}
__global__ void fill_k(u4v * p, size_t n, unsigned seq) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        p[i] = (u4v) { (unsigned) i, (unsigned) i * 3u, (unsigned) i ^ 0x5a5a5a5au, (seq << 24) | ((unsigned) i & 0xffffffu) };
    __threadfence_system();
}
// all units of p carry seq in the top byte of word 3 (bounded wait), then verify payload; ok[0] = 1 pass, 2 timeout, 3 bad data
__global__ void poll_k(const u4v * p, size_t n, unsigned seq, int * ok) {
    const long long t0 = wall_clock64();
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        u4v v;
        for (;;) {
            v = *(const volatile u4v *) (p + i);
            if ((v[3] >> 24) == seq) break;
            if (wall_clock64() - t0 > 200000000ll) { atomicExch(ok, 2); return; }
            __builtin_amdgcn_s_sleep(8);
        }
        if (v[0] != (unsigned) i || v[1] != (unsigned) i * 3u || v[2] != ((unsigned) i ^ 0x5a5a5a5au)) atomicExch(ok, 3);
    }
}
__global__ void strm_k(const float4 * __restrict__ a, float4 * __restrict__ b, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        float4 v = a[i]; v.x += 1.0f; b[i] = v;
    }
}
__global__ void small_k(const float * a, float * b, int n) {   // short dependent kernel (post_conv-sized)
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = a[i] * 0.5f + 1.0f;
}
__global__ void pull_k(const u4v * src, u4v * dst, size_t n) {   // shader pull over the link (the G49 transfer's pull half)
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        dst[i] = *(const volatile u4v *) (src + i);
}

static bool check_host(const void * dptr, int dev, size_t n, unsigned seq) {
    std::vector<u4v> h(n);
    CHECK(hipSetDevice(dev));
    CHECK(hipMemcpy(h.data(), dptr, n * 16, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < n; ++i) {
        const u4v v = h[i];
        if (v[0] != (unsigned) i || v[1] != (unsigned) i * 3u || v[2] != ((unsigned) i ^ 0x5a5a5a5au) || (v[3] >> 24) != seq) {
            fprintf(stderr, "  mismatch at unit %zu: %08x %08x %08x %08x\n", i, v[0], v[1], v[2], v[3]);
            return false;
        }
    }
    return true;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int nd = 0;
    CHECK(hipGetDeviceCount(&nd));
    if (nd < 2) { fprintf(stderr, "need two devices\n"); return 1; }
    hipDeviceProp_t p0, p1;
    CHECK(hipGetDeviceProperties(&p0, 0)); CHECK(hipGetDeviceProperties(&p1, 1));
    printf("dev0 %s, dev1 %s\n", p0.name, p1.name);
    CHECK(hipSetDevice(1));
    const hipError_t pe = hipDeviceEnablePeerAccess(0, 0);   // device 1 -> device 0 only (the pair's working direction)
    if (pe != hipSuccess && pe != hipErrorPeerAccessAlreadyEnabled) { fprintf(stderr, "peer 1->0: %s\n", hipGetErrorString(pe)); return 1; }
    REQ(ikf_dma_init());
    printf("dev1 SDMA engine mask 0x%x\n", ikf_dma_engines());
    if (ikf_dma_pool(16) < 16) { fprintf(stderr, "signal pool\n"); return 1; }
    const size_t n = (size_t) 12288 * 8, bytes = n * 16;   // 1.5 MiB
    u4v * src0 = (u4v *) ikf_dma_alloc_fine(0, bytes), * dst0 = (u4v *) ikf_dma_alloc_fine(0, bytes);
    u4v * src1 = (u4v *) ikf_dma_alloc_fine(1, bytes), * dst1 = (u4v *) ikf_dma_alloc_fine(1, bytes);
    if (!src0 || !dst0 || !src1 || !dst1) { fprintf(stderr, "alloc\n"); return 1; }
    hipStream_t s0, s1, s1b;
    float * junk0 = nullptr, * junk1 = nullptr;
    CHECK(hipSetDevice(0)); CHECK(hipStreamCreateWithFlags(&s0, hipStreamNonBlocking)); CHECK(hipMalloc(&junk0, 64));
    CHECK(hipSetDevice(1)); CHECK(hipStreamCreateWithFlags(&s1, hipStreamNonBlocking)); CHECK(hipStreamCreateWithFlags(&s1b, hipStreamNonBlocking));
    CHECK(hipMalloc(&junk1, 64));
    int * ok1 = nullptr;
    CHECK(hipMalloc(&ok1, sizeof(int)));
    bool pass = true;

    // A: dev1 -> dev0, copy enqueued before its producer
    {
        ikf_dma_reset();
        const auto t0 = std::chrono::steady_clock::now();
        REQ(ikf_dma_copy(dst0, src1, bytes, 0, 1, 0));
        CHECK(hipSetDevice(1));
        hipLaunchKernelGGL(busy_k, dim3(64), dim3(256), 0, s1, junk1, 4000000);
        hipLaunchKernelGGL(fill_k, dim3(256), dim3(256), 0, s1, src1, n, 0x41u);
        REQ(ikf_dma_release(0, s1));
        CHECK(hipStreamSynchronize(s1));
        const double t_fill = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const int w = ikf_dma_wait(1, 2000);
        const double t_copy = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const bool okA = w == 0 && check_host(dst0, 0, n, 0x41u);
        printf("A dev1->dev0 copy before producer: producer done %.2f ms, copy done %.2f ms, data %s\n", t_fill, t_copy, okA ? "exact" : "WRONG/timeout");
        pass = pass && okA && t_copy >= t_fill - 0.05;
    }
    // B: dev0 -> dev1 (device 1's engine), producer on device 0, consumer a device-1 poll kernel
    {
        ikf_dma_reset();
        CHECK(hipSetDevice(1)); CHECK(hipMemset(ok1, 0, sizeof(int))); CHECK(hipMemset(dst1, 0, bytes));
        CHECK(hipDeviceSynchronize());
        REQ(ikf_dma_copy(dst1, src0, bytes, 2, 3, 1));
        int one = 1;
        CHECK(hipMemcpy(ok1, &one, sizeof(int), hipMemcpyHostToDevice));   // poll_k leaves 1 on pass
        hipLaunchKernelGGL(poll_k, dim3(64), dim3(256), 0, s1, dst1, n, 0x42u, ok1);
        CHECK(hipSetDevice(0));
        hipLaunchKernelGGL(busy_k, dim3(64), dim3(256), 0, s0, junk0, 4000000);
        hipLaunchKernelGGL(fill_k, dim3(256), dim3(256), 0, s0, src0, n, 0x42u);
        REQ(ikf_dma_release(2, s0));
        CHECK(hipStreamSynchronize(s0));
        CHECK(hipSetDevice(1)); CHECK(hipStreamSynchronize(s1));
        int okv = 0;
        CHECK(hipMemcpy(&okv, ok1, sizeof(int), hipMemcpyDeviceToHost));
        const bool okB = okv == 1 && ikf_dma_wait(3, 2000) == 0 && check_host(dst1, 1, n, 0x42u);
        printf("B dev0->dev1 by dev1's engine, producer on dev0, dev1 poll kernel: poll %s, data %s\n",
               okv == 1 ? "seq seen" : okv == 2 ? "TIMEOUT" : "BAD DATA", okB ? "exact" : "WRONG");
        pass = pass && okB;
    }
    // C: device-1 compute alone vs during SDMA both directions vs during a shader pull
    {
        CHECK(hipSetDevice(1));
        const size_t nb = (size_t) 64 << 20, n4 = nb / 16;
        float4 * ba = nullptr, * bb = nullptr; float * sa = nullptr, * sb = nullptr;
        CHECK(hipMalloc(&ba, nb)); CHECK(hipMalloc(&bb, nb)); CHECK(hipMemset(ba, 0, nb));
        const int sn = 1 << 20;
        CHECK(hipMalloc(&sa, sn * 4)); CHECK(hipMalloc(&sb, sn * 4)); CHECK(hipMemset(sa, 0, sn * 4));
        hipEvent_t e0, e1;
        CHECK(hipEventCreate(&e0)); CHECK(hipEventCreate(&e1));
        auto run = [&](int kind) -> double {   // kind 0: streaming (128 MiB moved), 1: 200 short dependent kernels
            CHECK(hipEventRecord(e0, s1));
            if (kind == 0) hipLaunchKernelGGL(strm_k, dim3(1024), dim3(256), 0, s1, (const float4 *) ba, bb, n4);
            else for (int r = 0; r < 200; ++r) hipLaunchKernelGGL(small_k, dim3(sn / 256), dim3(256), 0, s1, (r & 1) ? sb : sa, (r & 1) ? sa : sb, sn);
            CHECK(hipEventRecord(e1, s1));
            CHECK(hipEventSynchronize(e1));
            float m = 0.f; CHECK(hipEventElapsedTime(&m, e0, e1)); return m;
        };
        for (int kind = 0; kind < 2; ++kind) {
            const char * kn = kind == 0 ? "stream 128MiB" : "200 small kernels";
            for (int w = 0; w < 3; ++w) run(kind);
            double alone = 1e9, sd = 1e9, sh = 1e9, sdma_ms = 0;
            for (int r = 0; r < 5; ++r) alone = std::min(alone, run(kind));
            for (int r = 0; r < 5; ++r) {
                // SDMA both directions, repeated so the copies cover the whole compute window
                ikf_dma_reset();
                const auto t0 = std::chrono::steady_clock::now();
                REQ(ikf_dma_release(4, s1b));           // deps released immediately (no producer)
                CHECK(hipStreamSynchronize(s1b));
                for (int k = 0; k < 4; ++k) {
                    REQ(ikf_dma_copy(dst0, src1, bytes, 4, 5 + 2 * k, 0));
                    REQ(ikf_dma_copy(dst1, src0, bytes, 4, 6 + 2 * k, 1));
                }
                const double c = run(kind);
                for (int k = 0; k < 8; ++k) (void) ikf_dma_wait(5 + k, 2000);
                sdma_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                sd = std::min(sd, c);
            }
            for (int r = 0; r < 5; ++r) {
                for (int k = 0; k < 4; ++k) hipLaunchKernelGGL(pull_k, dim3(8), dim3(256), 0, s1b, (const u4v *) src0, dst1, n);
                sh = std::min(sh, run(kind));
                CHECK(hipStreamSynchronize(s1b));
            }
            printf("C %-18s alone %.3f ms | during SDMA (4 x 1.5 MiB each way, %.2f ms incl. host) %.3f ms (x%.2f) | during shader pull %.3f ms (x%.2f)\n",
                   kn, alone, sdma_ms, sd, sd / alone, sh, sh / alone);
        }
    }
    printf("%s\n", pass ? "SDMA_DEP PASS" : "SDMA_DEP FAIL");
    return pass ? 0 : 1;
}
