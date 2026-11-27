// test-xdev-link-bench.cpp -- floor of the IKF_TP=2 exchange transfers over the device-0 <-> device-1 link (TB3), at the engine's
// unit counts, with the engine's access pattern (16-byte units, device 1 does all cross-device accesses: device 0 cannot
// reach device 1). Not a ctest test; needs both GPUs (HIP device 0 = R9700, device 1 = RX 9070 XT, peer 1 -> 0).
// All times on device 1's clock (wall_clock64, 100 MHz): first block start -> last block end, median of --iters launches.
//   pull : device 1 reads n units from fine-grained device-0 memory (batched volatile loads, up to 32 in flight per thread,
//          as ikf_tp_poll) and stores them locally
//   push : device 1 stores n local units into fine-grained device-0 memory, then __threadfence_system
//   both : half of each block pushes n units, the other half pulls n units (the ikf_tp_xchg1_v2 split)
//   pullr: pull with all threads of the block reading (no push half)
//   hpull: device 1 pulls n units from pinned host memory (coherent, mapped) instead of device 0
//   hwr0 : device 0 writes n units into pinned host memory + __threadfence_system (device 0's clock)
//   hboth: device 1 pushes n units into device 0 while pulling n units from host memory (host-staged exchange)
// Sweeps n (units) and blocks. GB/s = 16 n / us.
#include <hip/hip_runtime.h>

#include <algorithm>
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

typedef unsigned int v4u __attribute__((ext_vector_type(4)));
constexpr unsigned kMaxU = 32;

__device__ __forceinline__ void stamp(unsigned long long * t, int which) {
    // t[0] = min start, t[1] = max end
    const unsigned long long now = wall_clock64();
    if (which == 0) atomicMin(&t[0], now);
    else atomicMax(&t[1], now);
}

__device__ __forceinline__ void pull_range(const v4u * src, v4u * dst, unsigned n, unsigned first, unsigned stride, unsigned seq) {
    const unsigned nk = first < n ? (n - first + stride - 1) / stride : 0u;
    v4u v[kMaxU];
    bool done[kMaxU];
#pragma unroll
    for (unsigned k = 0; k < kMaxU; ++k) done[k] = k >= nk;
    for (int round = 0; round < 1000000; ++round) {
        bool all = true;
#pragma unroll
        for (unsigned k = 0; k < kMaxU; ++k)
            if (!done[k]) v[k] = *(const volatile v4u *) (src + first + k * stride);
#pragma unroll
        for (unsigned k = 0; k < kMaxU; ++k) {
            if (!done[k]) {
                if (v[k][3] == seq) { done[k] = true; dst[first + k * stride] = v[k]; }
                else all = false;
            }
        }
        if (all) return;
    }
}

// mode 0 pull (half the threads, as the engine's poll half), 1 push, 2 both, 3 pull with all threads
__global__ void __launch_bounds__(256) link_k(int mode, const v4u * remote_src, v4u * remote_dst, const v4u * local_src,
                                              v4u * local_dst, unsigned n, unsigned seq, unsigned long long * t) {
    __syncthreads();
    if (threadIdx.x == 0) stamp(t, 0);
    const unsigned per = (n + gridDim.x - 1) / gridDim.x;
    const unsigned u0 = blockIdx.x * per, u1 = min(n, u0 + per), nu = u1 > u0 ? u1 - u0 : 0;
    const unsigned half = blockDim.x / 2, tid = threadIdx.x;
    if (mode == 3) {
        pull_range(remote_src + u0, local_dst + u0, nu, tid, blockDim.x, seq);
    } else if (mode == 0) {
        if (tid >= half) pull_range(remote_src + u0, local_dst + u0, nu, tid - half, half, seq);
    } else if (mode == 1) {
        for (unsigned u = tid; u < nu; u += blockDim.x) remote_dst[u0 + u] = local_src[u0 + u];
        __threadfence_system();
    } else {
        if (tid < half) {
            for (unsigned u = tid; u < nu; u += half) remote_dst[u0 + u] = local_src[u0 + u];
            __threadfence_system();
        } else {
            pull_range(remote_src + u0, local_dst + u0, nu, tid - half, half, seq);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) stamp(t, 1);
}

// --large: a device-1 memory-streaming kernel (reads and writes a big buffer; fills the GPU as prefill GEMMs do)
__global__ void __launch_bounds__(256) busy_k(const float4 * __restrict__ a, float4 * __restrict__ b, size_t n, int reps) {
    for (int r = 0; r < reps; ++r)
        for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
            float4 v = a[i];
            v.x += 1.0f;
            b[i] = v;
        }
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int iters = 200, mode0 = 0;
    bool large = false;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--from-mode") && i + 1 < argc) mode0 = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--large")) large = true;
        else { fprintf(stderr, "usage: %s [--iters N]\n", argv[0]); return 1; }
    }
    int nd = 0;
    CHECK(hipGetDeviceCount(&nd));
    if (nd < 2) { fprintf(stderr, "need two devices\n"); return 1; }
    const unsigned NMAX = 524288;   // 8 MB of 16-byte units (prefill-size exchanges; --large)
    const size_t bytes = (size_t) NMAX * 16;
    CHECK(hipSetDevice(1));
    const hipError_t pe = hipDeviceEnablePeerAccess(0, 0);
    if (pe != hipSuccess && pe != hipErrorPeerAccessAlreadyEnabled) { fprintf(stderr, "peer 1->0: %s\n", hipGetErrorString(pe)); return 1; }
    (void) hipGetLastError();
    // device 0: fine-grained source (pull) and destination (push) regions, as ikf_xdev_alloc_slot
    CHECK(hipSetDevice(0));
    v4u * f_src = nullptr, * f_dst = nullptr;
    CHECK(hipExtMallocWithFlags((void **) &f_src, bytes, hipDeviceMallocFinegrained));
    CHECK(hipExtMallocWithFlags((void **) &f_dst, bytes, hipDeviceMallocFinegrained));
    // device 1: local source / destination, timing words
    CHECK(hipSetDevice(1));
    v4u * l_src = nullptr, * l_dst = nullptr;
    unsigned long long * t = nullptr;
    CHECK(hipMalloc(&l_src, bytes));
    CHECK(hipMalloc(&l_dst, bytes));
    CHECK(hipMalloc(&t, 2 * sizeof(unsigned long long)));
    hipStream_t st;
    CHECK(hipStreamCreate(&st));
    const unsigned seq = 0x5eed1u;
    {   // fill both sources with units carrying seq (the pull poll finds them on the first round: pure transfer time)
        std::vector<v4u> h(NMAX);
        for (unsigned i = 0; i < NMAX; ++i) h[i] = (v4u) { i, i * 3u, i * 7u, seq };
        CHECK(hipMemcpy(l_src, h.data(), bytes, hipMemcpyHostToDevice));
        CHECK(hipSetDevice(0));
        CHECK(hipMemcpy(f_src, h.data(), bytes, hipMemcpyHostToDevice));
        CHECK(hipDeviceSynchronize());
        CHECK(hipSetDevice(1));
    }
    // pinned host buffer (both devices map it): staging for the device-0 -> device-1 direction
    v4u * hbuf = nullptr;
    CHECK(hipHostMalloc((void **) &hbuf, bytes, hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable));
    for (unsigned i = 0; i < NMAX; ++i) hbuf[i] = (v4u) { i, i * 5u, i * 11u, seq };
    v4u * hbuf_d = nullptr;
    CHECK(hipHostGetDevicePointer((void **) &hbuf_d, hbuf, 0));
    CHECK(hipSetDevice(0));
    v4u * l0_src = nullptr;
    unsigned long long * t0d = nullptr;
    hipStream_t st0;
    CHECK(hipMalloc(&l0_src, bytes));
    CHECK(hipMalloc(&t0d, 2 * sizeof(unsigned long long)));
    CHECK(hipStreamCreate(&st0));
    CHECK(hipMemcpy(l0_src, hbuf, bytes, hipMemcpyHostToDevice));
    v4u * hwr = nullptr;   // device-0 write target in host memory (second half of hbuf would alias the pull data: separate)
    CHECK(hipHostMalloc((void **) &hwr, bytes, hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable));
    CHECK(hipSetDevice(1));
    if (large) {
        // prefill sizes: shader pull (all threads) / push, alone and while busy_k streams 256 MB on another device-1 stream;
        // busy_k time alone and with the transfer (events). Transfers time on device 1's clock as above.
        const size_t nb = (size_t) 256 << 20, n4 = nb / 16;
        float4 * ba = nullptr, * bb = nullptr;
        CHECK(hipMalloc(&ba, nb));
        CHECK(hipMalloc(&bb, nb));
        CHECK(hipMemset(ba, 0, nb));
        hipStream_t st2;
        CHECK(hipStreamCreate(&st2));
        hipEvent_t e0, e1;
        CHECK(hipEventCreate(&e0));
        CHECK(hipEventCreate(&e1));
        auto busy_ms = [&](bool with_xfer, int mode, unsigned n, int nbk, double & xfer_us) {
            const unsigned long long init[2] = { ~0ull, 0ull };
            CHECK(hipMemcpyAsync(t, init, sizeof(init), hipMemcpyHostToDevice, st));
            CHECK(hipStreamSynchronize(st));
            CHECK(hipEventRecord(e0, st2));
            hipLaunchKernelGGL(busy_k, dim3(1024), dim3(256), 0, st2, (const float4 *) ba, bb, n4, 2);
            CHECK(hipEventRecord(e1, st2));
            if (with_xfer) hipLaunchKernelGGL(link_k, dim3(nbk), dim3(256), 0, st, mode, f_src, f_dst, l_src, l_dst, n, seq, t);
            CHECK(hipStreamSynchronize(st2));
            CHECK(hipStreamSynchronize(st));
            float ms = 0.f;
            CHECK(hipEventElapsedTime(&ms, e0, e1));
            unsigned long long h[2];
            CHECK(hipMemcpy(h, t, sizeof(h), hipMemcpyDeviceToHost));
            xfer_us = with_xfer ? (double) (h[1] - h[0]) / 100.0 : 0.0;
            return (double) ms;
        };
        double dummy;
        for (int w = 0; w < 3; ++w) busy_ms(false, 0, 0, 1, dummy);
        double b0 = 1e30;
        for (int w = 0; w < 5; ++w) b0 = std::min(b0, busy_ms(false, 0, 0, 1, dummy));
        printf("large,busy_alone_ms,%.3f\n", b0);
        printf("mode,units,MB,blocks,alone_us,alone_GBps,with_busy_us,with_busy_GBps,busy_ms_with_xfer\n");
        for (int mode : { 3, 1 }) {
            for (unsigned n : { 65536u, 262144u, 524288u }) {
                for (int nbk : { 64, 128, 256 }) {
                    std::vector<double> al, wb, bm;
                    for (int it = 0; it < 12; ++it) {
                        const unsigned long long init[2] = { ~0ull, 0ull };
                        CHECK(hipMemcpyAsync(t, init, sizeof(init), hipMemcpyHostToDevice, st));
                        hipLaunchKernelGGL(link_k, dim3(nbk), dim3(256), 0, st, mode, f_src, f_dst, l_src, l_dst, n, seq, t);
                        unsigned long long h[2];
                        CHECK(hipMemcpyAsync(h, t, sizeof(h), hipMemcpyDeviceToHost, st));
                        CHECK(hipStreamSynchronize(st));
                        if (it >= 2) al.push_back((double) (h[1] - h[0]) / 100.0);
                        double xu = 0.0;
                        const double bms = busy_ms(true, mode, n, nbk, xu);
                        if (it >= 2) { wb.push_back(xu); bm.push_back(bms); }
                    }
                    std::sort(al.begin(), al.end()); std::sort(wb.begin(), wb.end()); std::sort(bm.begin(), bm.end());
                    const double a_ = al[al.size() / 2], w_ = wb[wb.size() / 2], b_ = bm[bm.size() / 2];
                    printf("%s,%u,%.1f,%d,%.1f,%.2f,%.1f,%.2f,%.3f\n", mode == 3 ? "pullr" : "push", n, 16.0 * n / 1048576.0, nbk, a_,
                           16.0 * n / a_ / 1e3, w_, 16.0 * n / w_ / 1e3, b_);
                }
            }
        }
        return 0;
    }
    const char * mname[7] = { "pull", "push", "both", "pullr", "hpull", "hwr0", "hboth" };
    printf("mode,units,KB,blocks,us_median,us_p10,GBps\n");
    const unsigned ns[] = { 1, 300, 1500, 6000, 9600 };
    const int bs[] = { 8, 16, 32, 64 };
    for (int mode = mode0; mode < 7; ++mode) {
        for (unsigned n : ns) {
            for (int nb : bs) {
                if (n < (unsigned) nb && n != 1) continue;
                const int nbe = n == 1 ? 1 : nb;
                if (n == 1 && nb != 8) continue;
                std::vector<double> us;
                const unsigned long long init[2] = { ~0ull, 0ull };
                for (int it = 0; it < iters + 10; ++it) {
                    unsigned long long h[2];
                    if (mode == 5) {   // device 0 writes into host memory (push kernel, mode 1, targeting the host buffer)
                        CHECK(hipSetDevice(0));
                        CHECK(hipMemcpyAsync(t0d, init, sizeof(init), hipMemcpyHostToDevice, st0));
                        hipLaunchKernelGGL(link_k, dim3(nbe), dim3(256), 0, st0, 1, hbuf_d, hwr, l0_src, nullptr, n, seq, t0d);
                        CHECK(hipMemcpyAsync(h, t0d, sizeof(h), hipMemcpyDeviceToHost, st0));
                        CHECK(hipStreamSynchronize(st0));
                        CHECK(hipSetDevice(1));
                    } else {
                        const int km = mode == 4 ? 3 : mode == 6 ? 2 : mode;   // hpull: all-thread pull; hboth: push + pull
                        const v4u * rsrc = (mode == 4 || mode == 6) ? hbuf_d : f_src;
                        CHECK(hipMemcpyAsync(t, init, sizeof(init), hipMemcpyHostToDevice, st));
                        hipLaunchKernelGGL(link_k, dim3(nbe), dim3(256), 0, st, km, rsrc, f_dst, l_src, l_dst, n, seq, t);
                        CHECK(hipMemcpyAsync(h, t, sizeof(h), hipMemcpyDeviceToHost, st));
                        CHECK(hipStreamSynchronize(st));
                    }
                    if (it >= 10) us.push_back((double) (h[1] - h[0]) / 100.0);
                }
                std::sort(us.begin(), us.end());
                const double med = us[us.size() / 2], p10 = us[us.size() / 10];
                const double moved = (mode == 2 || mode == 6 ? 2.0 : 1.0) * 16.0 * n;
                printf("%s,%u,%.1f,%d,%.2f,%.2f,%.2f\n", mname[mode], n, 16.0 * n / 1024.0, nbe, med, p10, moved / med / 1e3);
            }
        }
    }
    return 0;
}
