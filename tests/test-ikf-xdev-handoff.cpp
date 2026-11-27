// test-ikf-xdev-handoff.cpp -- two-card handoff (inkling/ik-xdev.cu) check. dev0 sends random f32 blocks through the
// fine-grained mailbox slot; dev1 polls and receives them. Checks bit-exactness of every handoff and times 100
// handoffs of 5 blocks x 8 rows x 2304 (after one warmup). Needs two GPUs; dev1 must reach dev0 by peer access.
// NOT a ctest test.

#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

extern "C" {
size_t ikf_xdev_slot_bytes(int n_blocks, int rows, int D);
void * ikf_xdev_alloc_slot(size_t bytes);
int ikf_xdev_send(const float * const * blocks, int n_blocks, int rows, int D, void * slot_dev0, unsigned seq,
                  hipStream_t s0);
int ikf_xdev_recv(float * const * out_blocks, int n_blocks, int rows, int D, const void * slot_dev0, unsigned seq,
                  unsigned * err_dev0, hipStream_t s1);
}

#define CHECK(x)                                                                                    \
    do {                                                                                            \
        hipError_t e_ = (x);                                                                        \
        if (e_ != hipSuccess) {                                                                     \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e_));              \
            return 1;                                                                               \
        }                                                                                           \
    } while (0)

int main() {
    constexpr int kBlocks = 5, kRows = 8, kD = 2304, kIters = 100;
    constexpr size_t kElems = (size_t) kRows * kD;

    int ndev = 0;
    CHECK(hipGetDeviceCount(&ndev));
    if (ndev < 2) {
        fprintf(stderr, "need two devices, found %d\n", ndev);
        return 1;
    }
    int can = 0;
    CHECK(hipDeviceCanAccessPeer(&can, 1, 0));
    if (!can) {
        fprintf(stderr, "device 1 cannot access device 0\n");
        return 1;
    }
    CHECK(hipSetDevice(1));
    const hipError_t pe = hipDeviceEnablePeerAccess(0, 0);
    if (pe != hipSuccess && pe != hipErrorPeerAccessAlreadyEnabled) {
        fprintf(stderr, "hipDeviceEnablePeerAccess(0) on device 1: %s\n", hipGetErrorString(pe));
        return 1;
    }

    const size_t slot_bytes = ikf_xdev_slot_bytes(kBlocks, kRows, kD);
    void * slot = ikf_xdev_alloc_slot(slot_bytes);
    unsigned * err = (unsigned *) ikf_xdev_alloc_slot(8);
    if (!slot || !err || slot_bytes == 0) {
        fprintf(stderr, "slot / err allocation failed\n");
        return 1;
    }

    // dev0: input blocks and stream; dev1: output blocks and stream
    CHECK(hipSetDevice(0));
    std::vector<float *> d_in(kBlocks);
    for (auto & p : d_in) {
        CHECK(hipMalloc((void **) &p, kElems * sizeof(float)));
    }
    hipStream_t s0 = nullptr;
    CHECK(hipStreamCreate(&s0));

    CHECK(hipSetDevice(1));
    std::vector<float *> d_out(kBlocks);
    for (auto & p : d_out) {
        CHECK(hipMalloc((void **) &p, kElems * sizeof(float)));
    }
    hipStream_t s1 = nullptr;
    CHECK(hipStreamCreate(&s1));

    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<std::vector<float>> host_in(kBlocks, std::vector<float>(kElems));
    std::vector<float> host_out(kElems);

    double total_us = 0.0;
    int failures = 0;
    for (int it = 0; it <= kIters; ++it) {   // it == 0: warmup, not timed
        const unsigned seq = (unsigned) it + 1u;

        // fresh random data per handoff, staged outside the timed region
        for (int b = 0; b < kBlocks; ++b) {
            for (auto & v : host_in[b]) {
                v = nd(rng);
            }
        }
        CHECK(hipSetDevice(0));
        for (int b = 0; b < kBlocks; ++b) {
            CHECK(hipMemcpy(d_in[b], host_in[b].data(), kElems * sizeof(float), hipMemcpyHostToDevice));
        }
        CHECK(hipMemset(err, 0, 8));
        CHECK(hipSetDevice(1));
        for (int b = 0; b < kBlocks; ++b) {
            CHECK(hipMemset(d_out[b], 0, kElems * sizeof(float)));
        }
        CHECK(hipDeviceSynchronize());

        // timed: dev0 encodes, dev1 polls and decodes, both streams drained
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(hipSetDevice(0));
        if (ikf_xdev_send((const float * const *) d_in.data(), kBlocks, kRows, kD, slot, seq, s0) != 0) {
            fprintf(stderr, "ikf_xdev_send failed at handoff %d\n", it);
            return 1;
        }
        CHECK(hipSetDevice(1));
        if (ikf_xdev_recv(d_out.data(), kBlocks, kRows, kD, slot, seq, err, s1) != 0) {
            fprintf(stderr, "ikf_xdev_recv failed at handoff %d\n", it);
            return 1;
        }
        CHECK(hipStreamSynchronize(s1));
        CHECK(hipSetDevice(0));
        CHECK(hipStreamSynchronize(s0));
        const auto t1 = std::chrono::steady_clock::now();
        if (it > 0) {
            total_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
        }

        // checks (outside the timed region)
        unsigned herr[2] = { 0, 0 };
        CHECK(hipMemcpy(herr, err, sizeof(herr), hipMemcpyDeviceToHost));
        if (herr[0] != 0u) {
            fprintf(stderr, "handoff %d: TIMEOUT code %u seq %u\n", it, herr[0], herr[1]);
            ++failures;
            continue;
        }
        CHECK(hipSetDevice(1));
        for (int b = 0; b < kBlocks; ++b) {
            CHECK(hipMemcpy(host_out.data(), d_out[b], kElems * sizeof(float), hipMemcpyDeviceToHost));
            if (std::memcmp(host_out.data(), host_in[b].data(), kElems * sizeof(float)) != 0) {
                size_t i = 0;   // first differing element, compared bitwise (NaN-safe)
                while (std::memcmp(&host_out[i], &host_in[b][i], sizeof(float)) == 0) {
                    ++i;
                }
                fprintf(stderr, "handoff %d block %d: mismatch at %zu (%a vs %a)\n", it, b, i, host_out[i], host_in[b][i]);
                ++failures;
                break;
            }
        }
    }

    printf("# handoffs=%d blocks=%d rows=%d D=%d slot_bytes=%zu payload_bytes=%zu\n", kIters, kBlocks, kRows, kD,
           slot_bytes, (size_t) kBlocks * kElems * sizeof(float));
    printf("avg_us_per_handoff=%.2f failures=%d\n", total_us / kIters, failures);

    CHECK(hipSetDevice(0));
    for (auto p : d_in) {
        CHECK(hipFree(p));
    }
    CHECK(hipStreamDestroy(s0));
    CHECK(hipSetDevice(1));
    for (auto p : d_out) {
        CHECK(hipFree(p));
    }
    CHECK(hipStreamDestroy(s1));
    return failures == 0 ? 0 : 1;
}
