// test-ikf-xdev-attn-bench.cpp -- two-GPU microbenchmark of cross-device split decode attention (phase 1):
// keys [0, P) are computed on device 1 (9070 XT), keys [P, n_kv) on device 0 (R9700), device 0 combines.
// Built on the split entry points of ik-attn.cu (ikf_attn_split_plan, ikf_attn_splits, ikf_attn_combine_only).
// Not a ctest test. Needs both GPUs; run it by hand.
//
// Shapes and data as tests/test-ikf-attn-bench.cpp (ML8_4 kv_sc 2, full attention, n_head 24, n_head_kv 8, hd 128,
// n_rel 16). Identical inputs on both devices: the cache is generated on the host with the same seeds for each device.
// q, r and pos live on device 0 and are pulled to device 1 by a device-1 copy kernel (peer read) each step.
// Device 1 never calls hipMemcpyPeer and never needs device 0 to reach it: device 1 enables peer access to device 0.
//
// Usage: test-ikf-xdev-attn-bench [--iters N] [--T list] [--nkv list] [--split F] [--flag] [--ws-fine]
//   --split F   fraction of the splits run on device 1 (default 0.5); S1 = round(F * ns), P = S1 * kps
//   --flag      device-0 spin on a fine-grained flag written by device 1 (default: hipStreamWaitEvent on an event
//               recorded on device 1). --flag forces the workspace to fine-grained memory (visibility of the peer writes).
//   --ws-fine   workspace in fine-grained device-0 memory (default: normal device memory)
// Defaults: --T 1,4 --nkv 32768,65536,145408.
//
// Output: CSV, one line per (T, n_kv): us_single (ikf_attn on device 0 over all keys), us_xdev (the cross-device
// step: device-1 pull + splits, device-0 splits, wait, combine), speedup, FNV-1a hashes of the out bits, and the
// device-1 part and device-0 part alone. Lines starting with '#' give the plan and the return values.
// Timing: min over 3 windows of --iters steps (after warmup), events on device 0 bracket the xdev step. The device-1
// work is enqueued first, so the start skew between the two devices is the host launch gap.

#include "../ggml/src/ggml-cuda/inkling/inkling-fast.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int kHead = 24, kKvHead = 8, kHd = 128, kNRel = 16, kWindow = 1024, kExtent = 1024;
constexpr int kSc = 2;
constexpr int kDev0 = 0;   // R9700: owns q, r, pos, ws, combine
constexpr int kDev1 = 1;   // RX 9070 XT: key splits [0, P)
using L = ikf_ml8_layout<kSc>;
static_assert(L::BLK == 164 && L::ROW == 656 && L::IDX == 4 && L::SGN == 132, "ML8_4 SC=2 layout");

#define CHECK(x)                                                                                    \
    do {                                                                                            \
        hipError_t e_ = (x);                                                                        \
        if (e_ != hipSuccess) {                                                                     \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e_));              \
            exit(1);                                                                                \
        }                                                                                           \
    } while (0)

// 16 ascending finite positive e4m3 codes (as test-ikf-attn-bench.cpp)
const uint8_t kLutSmall[16] = { 0x00, 0x01, 0x02, 0x04, 0x06, 0x08, 0x0C, 0x10, 0x14, 0x18, 0x20, 0x28, 0x30, 0x34, 0x38, 0x3C };
const uint8_t kLut[16] = { 0x00, 0x18, 0x20, 0x24, 0x28, 0x2C, 0x30, 0x32, 0x34, 0x36, 0x38, 0x39, 0x3A, 0x3B, 0x3C, 0x3D };

// Fills n_rows cache rows at d_dst (on the current device) with random ML8_4 SC=2 rows. Staged through the host.
void fill_cache(uint8_t * d_dst, size_t n_rows, uint32_t seed) {
    std::mt19937 rng(seed);
    const size_t chunk_rows = 65536;
    std::vector<uint8_t> stage(chunk_rows * L::ROW);
    for (size_t r0 = 0; r0 < n_rows; r0 += chunk_rows) {
        const size_t n = std::min(chunk_rows, n_rows - r0);
        uint32_t * w = reinterpret_cast<uint32_t *>(stage.data());
        for (size_t i = 0; i < n * L::ROW / 4; i++) w[i] = (uint32_t) rng();
        for (size_t row = 0; row < n; row++) {
            for (int b = 0; b < 4; b++) {
                uint8_t * blk = stage.data() + row * L::ROW + (size_t) b * L::BLK;
                for (int s = 0; s < kSc; s++) {
                    // fp16 positive finite scale: exponent 14 or 15, random mantissa
                    const uint16_t bits = (uint16_t) (((14u + (rng() & 1u)) << 10) | (rng() & 0x3FFu));
                    memcpy(blk + 2 * s, &bits, sizeof(bits));
                }
            }
        }
        CHECK(hipMemcpy(d_dst + r0 * L::ROW, stage.data(), n * L::ROW, hipMemcpyHostToDevice));
    }
}

void fill_uniform(std::vector<float> & v, float lo, float hi, std::mt19937 & rng) {
    std::uniform_real_distribution<float> d(lo, hi);
    for (auto & x : v) x = d(rng);
}

// Parses a comma-separated list of positive integers. Exits on malformed input.
std::vector<int> parse_list(const char * s, const char * what) {
    std::vector<int> v;
    while (*s) {
        char * end = nullptr;
        const long x = strtol(s, &end, 10);
        if (end == s || x < 1) {
            fprintf(stderr, "bad %s list near '%s'\n", what, s);
            exit(1);
        }
        v.push_back((int) x);
        s = end;
        if (*s == ',') s++;
        else if (*s != '\0') {
            fprintf(stderr, "bad %s list near '%s'\n", what, s);
            exit(1);
        }
    }
    if (v.empty()) {
        fprintf(stderr, "empty %s list\n", what);
        exit(1);
    }
    return v;
}

uint64_t fnv1a_bits(const std::vector<float> & v) {
    uint64_t h = 1469598103934665603ull;
    for (float x : v) {
        uint32_t u;
        memcpy(&u, &x, 4);
        h = (h ^ u) * 1099511628211ull;
    }
    return h;
}

// device-1 pull: copies n 32-bit words from device-0 memory (read through the peer mapping) to device-1 memory
__global__ void xdev_pull_u32_kernel(uint32_t * __restrict__ dst, const uint32_t * __restrict__ src, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        dst[i] = src[i];
    }
}

// --flag: device 1 publishes the epoch after its splits (kernel order) and a system-scope release
__global__ void xdev_signal_kernel(unsigned int * flag, unsigned int epoch) {
    __threadfence_system();
    __hip_atomic_store(flag, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// --flag: device 0 waits for the epoch (bounded: sets err instead of hanging forever)
__global__ void xdev_wait_kernel(unsigned int * flag, unsigned int epoch, unsigned int * err) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    unsigned long long spins = 0;
    while (__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != epoch) {
        if (++spins > (1ull << 32)) {
            *err = 1u;
            return;
        }
    }
    __threadfence_system();
}

} // namespace

int main(int argc, char ** argv) {
    int iters = 20;
    float split_f = 0.5f;
    bool use_flag = false, ws_fine = false;
    std::vector<int> Ts = { 1, 4 };
    std::vector<int> nkvs = { 32768, 65536, 145408 };
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--split") && i + 1 < argc) split_f = (float) atof(argv[++i]);
        else if (!strcmp(argv[i], "--T") && i + 1 < argc) Ts = parse_list(argv[++i], "--T");
        else if (!strcmp(argv[i], "--nkv") && i + 1 < argc) nkvs = parse_list(argv[++i], "--nkv");
        else if (!strcmp(argv[i], "--flag")) use_flag = true;
        else if (!strcmp(argv[i], "--ws-fine")) ws_fine = true;
        else {
            fprintf(stderr, "usage: %s [--iters N] [--T list] [--nkv list] [--split F] [--flag] [--ws-fine]\n", argv[0]);
            return 1;
        }
    }
    if (iters < 1 || split_f < 0.0f || split_f > 1.0f) {
        fprintf(stderr, "--iters must be >= 1 and --split in [0, 1]\n");
        return 1;
    }
    for (int T : Ts) {
        if (T < 1 || T > 4) {
            fprintf(stderr, "--T must be in 1..4 (single-sequence split path)\n");
            return 1;
        }
    }
    if (use_flag) ws_fine = true;   // peer writes into device-0 memory need a coherent (fine-grained) ws for the flag path

    int ndev = 0;
    CHECK(hipGetDeviceCount(&ndev));
    if (ndev < 2) {
        fprintf(stderr, "need two devices, found %d\n", ndev);
        return 1;
    }
    for (int d = 0; d < 2; d++) {
        hipDeviceProp_t prop;
        CHECK(hipGetDeviceProperties(&prop, d));
        fprintf(stderr, "device %d: %s (%d CUs)\n", d, prop.gcnArchName, prop.multiProcessorCount);
    }
    int can = 0;
    CHECK(hipDeviceCanAccessPeer(&can, kDev1, kDev0));
    if (!can) {
        fprintf(stderr, "device 1 cannot access device 0\n");
        return 1;
    }
    CHECK(hipSetDevice(kDev1));
    const hipError_t pe = hipDeviceEnablePeerAccess(kDev0, 0);
    if (pe != hipSuccess && pe != hipErrorPeerAccessAlreadyEnabled) {
        fprintf(stderr, "hipDeviceEnablePeerAccess(0) on device 1: %s\n", hipGetErrorString(pe));
        return 1;
    }

    const int T_max = *std::max_element(Ts.begin(), Ts.end());
    const int nkv_max = *std::max_element(nkvs.begin(), nkvs.end());
    const size_t q_n = (size_t) T_max * kHead * kHd, r_n = (size_t) T_max * kHead * kNRel;
    const size_t sink_n = (size_t) T_max * kHead, out_n = (size_t) T_max * kHead * kHd;

    // host data (same seeds as test-ikf-attn-bench.cpp for q, r, sink, gate, rel_bias)
    std::mt19937 rng(12345);
    std::vector<float> h_q(q_n), h_r(r_n), h_sink(sink_n), h_gate(out_n), h_rel((size_t) kExtent * kNRel);
    fill_uniform(h_q, -1.f, 1.f, rng);
    if (const char * qs = getenv("BENCH_QSCALE")) { const float f = (float) atof(qs); for (float & x : h_q) x *= f; }
    fill_uniform(h_r, -1.f, 1.f, rng);
    fill_uniform(h_sink, -1.f, 1.f, rng);
    fill_uniform(h_gate, -1.f, 1.f, rng);
    fill_uniform(h_rel, -0.1f, 0.1f, rng);
    const bool lut_small = getenv("BENCH_LUT_SMALL") && atoi(getenv("BENCH_LUT_SMALL")) != 0;
    uint8_t lutk[16], lutv[16];
    memcpy(lutk, lut_small ? kLutSmall : kLut, 16);
    memcpy(lutv, lut_small ? kLutSmall : kLut, 16);
    for (int w = 0; w < 2; w++) {
        const char * f = getenv(w == 0 ? "BENCH_LUT_K" : "BENCH_LUT_V");
        if (!f) continue;
        FILE * fp = fopen(f, "rb");
        if (!fp || fread(w == 0 ? lutk : lutv, 1, 16, fp) != 16) { fprintf(stderr, "cannot read LUT %s\n", f); return 1; }
        fclose(fp);
    }

    // device 0 buffers
    size_t ws_max = 0;
    for (int T : Ts)
        for (int nkv : nkvs) ws_max = std::max(ws_max, ikf_attn_ws_bytes(T, kHead, kHd, nkv));
    CHECK(hipSetDevice(kDev0));
    float *q0 = nullptr, *r0 = nullptr, *sink0 = nullptr, *gate0 = nullptr, *rel0 = nullptr, *out_single = nullptr, *out_xdev = nullptr;
    float * ws = nullptr;
    uint8_t *k0 = nullptr, *v0 = nullptr, *lutk0 = nullptr, *lutv0 = nullptr;
    int32_t * pos0 = nullptr;
    unsigned int * flag0 = nullptr, * err0 = nullptr;
    CHECK(hipMalloc(&q0, q_n * sizeof(float)));
    CHECK(hipMalloc(&r0, r_n * sizeof(float)));
    CHECK(hipMalloc(&sink0, sink_n * sizeof(float)));
    CHECK(hipMalloc(&gate0, out_n * sizeof(float)));
    CHECK(hipMalloc(&rel0, h_rel.size() * sizeof(float)));
    CHECK(hipMalloc(&out_single, out_n * sizeof(float)));
    CHECK(hipMalloc(&out_xdev, out_n * sizeof(float)));
    CHECK(hipMalloc(&k0, (size_t) nkv_max * L::ROW));
    CHECK(hipMalloc(&v0, (size_t) nkv_max * L::ROW));
    CHECK(hipMalloc(&lutk0, 16));
    CHECK(hipMalloc(&lutv0, 16));
    CHECK(hipMalloc(&pos0, (size_t) T_max * sizeof(int32_t)));
    if (ws_fine) CHECK(hipExtMallocWithFlags((void **) &ws, ws_max, hipDeviceMallocFinegrained));
    else         CHECK(hipMalloc(&ws, ws_max));
    CHECK(hipExtMallocWithFlags((void **) &flag0, sizeof(unsigned int), hipDeviceMallocFinegrained));
    CHECK(hipMalloc(&err0, sizeof(unsigned int)));
    CHECK(hipMemset(flag0, 0, sizeof(unsigned int)));
    CHECK(hipMemset(err0, 0, sizeof(unsigned int)));
    CHECK(hipMemcpy(q0, h_q.data(), q_n * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(r0, h_r.data(), r_n * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(sink0, h_sink.data(), sink_n * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(gate0, h_gate.data(), out_n * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(rel0, h_rel.data(), h_rel.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(lutk0, lutk, 16, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(lutv0, lutv, 16, hipMemcpyHostToDevice));
    fill_cache(k0, (size_t) nkv_max, 777u);
    fill_cache(v0, (size_t) nkv_max, 778u);

    // device 1 buffers: the same cache and LUTs (same seeds), q / r / pos pulled from device 0 each step
    CHECK(hipSetDevice(kDev1));
    float *q1 = nullptr, *r1 = nullptr, *rel1 = nullptr;
    uint8_t *k1 = nullptr, *v1 = nullptr, *lutk1 = nullptr, *lutv1 = nullptr;
    int32_t * pos1 = nullptr;
    CHECK(hipMalloc(&q1, q_n * sizeof(float)));
    CHECK(hipMalloc(&r1, r_n * sizeof(float)));
    CHECK(hipMalloc(&rel1, h_rel.size() * sizeof(float)));
    CHECK(hipMalloc(&k1, (size_t) nkv_max * L::ROW));
    CHECK(hipMalloc(&v1, (size_t) nkv_max * L::ROW));
    CHECK(hipMalloc(&lutk1, 16));
    CHECK(hipMalloc(&lutv1, 16));
    CHECK(hipMalloc(&pos1, (size_t) T_max * sizeof(int32_t)));
    CHECK(hipMemcpy(rel1, h_rel.data(), h_rel.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(lutk1, lutk, 16, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(lutv1, lutv, 16, hipMemcpyHostToDevice));
    fill_cache(k1, (size_t) nkv_max, 777u);
    fill_cache(v1, (size_t) nkv_max, 778u);
    CHECK(hipDeviceSynchronize());

    // streams and events: device 0 owns the step timing, device 1 has its own stream and the ready event
    CHECK(hipSetDevice(kDev0));
    hipStream_t s0;
    CHECK(hipStreamCreate(&s0));
    hipEvent_t e0s, e0e, e0ds, e0de;
    CHECK(hipEventCreate(&e0s));
    CHECK(hipEventCreate(&e0e));
    CHECK(hipEventCreate(&e0ds));
    CHECK(hipEventCreate(&e0de));
    CHECK(hipSetDevice(kDev1));
    hipStream_t s1;
    CHECK(hipStreamCreate(&s1));
    hipEvent_t e1ready, e1s, e1e;
    CHECK(hipEventCreate(&e1ready));
    CHECK(hipEventCreate(&e1s));
    CHECK(hipEventCreate(&e1e));

    printf("T,n_kv,split,us_single,us_xdev,speedup,hash_single,hash_xdev,us_dev1_only,us_dev0_only\n");
    fflush(stdout);

    unsigned int epoch = 0;   // --flag: epoch of the current step (monotonic, flag starts at 0)

    for (int T : Ts) {
        for (int nkv : nkvs) {
            if (T > nkv) continue;   // positions n_kv - T .. n_kv - 1 must be >= 0

            int ns = 0, kps = 0;
            if (!ikf_attn_split_plan(T, nkv, &ns, &kps)) {
                printf("# T=%d n_kv=%d ikf_attn_split_plan returned false, skipped\n", T, nkv);
                continue;
            }
            const int S1 = std::min(ns, std::max(0, (int) std::lround((double) split_f * ns)));
            const long P = (long) S1 * kps;
            printf("# T=%d n_kv=%d ns=%d kps=%d S1=%d (dev1 splits 0..%d) P=%ld flag=%d ws_fine=%d\n", T, nkv, ns, kps, S1,
                   S1 - 1, P, use_flag ? 1 : 0, ws_fine ? 1 : 0);

            std::vector<int32_t> h_pos(T);
            for (int t = 0; t < T; t++) h_pos[t] = nkv - T + t;

            const size_t ws_bytes = ikf_attn_ws_bytes(T, kHead, kHd, nkv);
            const size_t q_words = (size_t) T * kHead * kHd, r_words = (size_t) T * kHead * kNRel;

            auto make_args = [&](bool dev1, float * out) {
                ikf_attn_args a{};
                a.q = dev1 ? q1 : q0;
                a.r = dev1 ? r1 : r0;
                a.sink = dev1 ? nullptr : sink0;
                a.gate = dev1 ? nullptr : gate0;
                a.rel_bias = dev1 ? rel1 : rel0;
                a.k_cache = dev1 ? (const void *) k1 : (const void *) k0;
                a.v_cache = dev1 ? (const void *) v1 : (const void *) v0;
                a.cap = nkv;
                a.is_swa = 0;
                a.window = kWindow;
                a.extent = kExtent;
                a.kv_fmt = IKF_KV_ML8_4;
                a.k_lut = dev1 ? lutk1 : lutk0;
                a.v_lut = dev1 ? lutv1 : lutv0;
                a.pos = dev1 ? pos1 : pos0;
                a.out = out;
                a.n_head = kHead;
                a.n_head_kv = kKvHead;
                a.hd = kHd;
                a.n_rel = kNRel;
                a.scale = 1.0f / sqrtf((float) kHd);
                a.ws = ws;   // device 1 writes through the peer mapping when ws is device-0 memory
                a.ws_bytes = ws_bytes;
                a.kv_sc = kSc;
                a.ms = nullptr;
                a.multi = 0;
                a.seg_all = 0;
                a.prep = nullptr;
                return a;
            };

            // single card: device 0, all keys
            CHECK(hipSetDevice(kDev0));
            ikf_attn_args a_single = make_args(false, out_single);
            CHECK(hipMemcpy(pos0, h_pos.data(), T * sizeof(int32_t), hipMemcpyHostToDevice));
            CHECK(hipMemcpy(pos1, h_pos.data(), T * sizeof(int32_t), hipMemcpyHostToDevice));
            const bool single_first = ikf_attn(&a_single, T, nkv, s0);
            CHECK(hipStreamSynchronize(s0));
            if (!single_first) {
                printf("# T=%d n_kv=%d ikf_attn returned false, skipped\n", T, nkv);
                continue;
            }
            bool ok = true;
            for (int i = 0; i < 2; i++) ok = ikf_attn(&a_single, T, nkv, s0) && ok;
            CHECK(hipStreamSynchronize(s0));

            ikf_attn_args a0 = make_args(false, out_xdev);
            ikf_attn_args a1 = make_args(true, nullptr);

            // one cross-device step. Device 1 is enqueued first: pull q, r, pos, then its splits, then the ready signal.
            auto step = [&]() -> bool {
                bool good = true;
                if (S1 > 0) {
                    CHECK(hipSetDevice(kDev1));
                    xdev_pull_u32_kernel<<<(unsigned) std::max<size_t>(1, (q_words + 255) / 256), 256, 0, s1>>>(
                        reinterpret_cast<uint32_t *>(q1), reinterpret_cast<const uint32_t *>(q0), q_words);
                    xdev_pull_u32_kernel<<<(unsigned) std::max<size_t>(1, (r_words + 255) / 256), 256, 0, s1>>>(
                        reinterpret_cast<uint32_t *>(r1), reinterpret_cast<const uint32_t *>(r0), r_words);
                    xdev_pull_u32_kernel<<<1, 256, 0, s1>>>(reinterpret_cast<uint32_t *>(pos1),
                        reinterpret_cast<const uint32_t *>(pos0), (size_t) T);
                    good = ikf_attn_splits(&a1, T, nkv, 0, S1, s1) && good;
                    if (use_flag) {
                        xdev_signal_kernel<<<1, 1, 0, s1>>>(flag0, epoch);
                    } else {
                        CHECK(hipEventRecord(e1ready, s1));
                    }
                }
                CHECK(hipSetDevice(kDev0));
                good = ikf_attn_splits(&a0, T, nkv, S1, ns, s0) && good;
                if (S1 > 0) {
                    if (use_flag) {
                        xdev_wait_kernel<<<1, 1, 0, s0>>>(flag0, epoch, err0);
                    } else {
                        const hipError_t we = hipStreamWaitEvent(s0, e1ready, 0);
                        if (we != hipSuccess) {
                            fprintf(stderr, "hipStreamWaitEvent across devices failed: %s (try --flag)\n", hipGetErrorString(we));
                            exit(1);
                        }
                    }
                }
                good = ikf_attn_combine_only(&a0, T, nkv, s0) && good;
                return good;
            };

            // device-1 part alone (pull + splits, no wait): device-1 events, its own stream
            auto step_dev1 = [&]() -> bool {
                bool good = true;
                if (S1 > 0) {
                    CHECK(hipSetDevice(kDev1));
                    xdev_pull_u32_kernel<<<(unsigned) std::max<size_t>(1, (q_words + 255) / 256), 256, 0, s1>>>(
                        reinterpret_cast<uint32_t *>(q1), reinterpret_cast<const uint32_t *>(q0), q_words);
                    xdev_pull_u32_kernel<<<(unsigned) std::max<size_t>(1, (r_words + 255) / 256), 256, 0, s1>>>(
                        reinterpret_cast<uint32_t *>(r1), reinterpret_cast<const uint32_t *>(r0), r_words);
                    xdev_pull_u32_kernel<<<1, 256, 0, s1>>>(reinterpret_cast<uint32_t *>(pos1),
                        reinterpret_cast<const uint32_t *>(pos0), (size_t) T);
                    good = ikf_attn_splits(&a1, T, nkv, 0, S1, s1) && good;
                }
                return good;
            };

            // device-0 part alone (splits S1..ns + combine, no wait)
            auto step_dev0 = [&]() -> bool {
                CHECK(hipSetDevice(kDev0));
                bool good = ikf_attn_splits(&a0, T, nkv, S1, ns, s0);
                return ikf_attn_combine_only(&a0, T, nkv, s0) && good;
            };

            // warmup and the hash check: one xdev step on a poisoned output
            for (int i = 0; i < 2; i++) {
                epoch++;
                ok = step() && ok;
            }
            CHECK(hipSetDevice(kDev0));
            CHECK(hipMemset(out_xdev, 0xFF, out_n * sizeof(float)));
            epoch++;
            ok = step() && ok;
            CHECK(hipSetDevice(kDev1));
            CHECK(hipStreamSynchronize(s1));
            CHECK(hipSetDevice(kDev0));
            CHECK(hipStreamSynchronize(s0));
            unsigned int h_err = 0;
            CHECK(hipMemcpy(&h_err, err0, sizeof(h_err), hipMemcpyDeviceToHost));
            if (h_err) printf("# T=%d n_kv=%d flag wait timed out\n", T, nkv);

            std::vector<float> h_out_xdev((size_t) T * kHead * kHd), h_out_single((size_t) T * kHead * kHd);
            CHECK(hipMemcpy(h_out_xdev.data(), out_xdev, h_out_xdev.size() * sizeof(float), hipMemcpyDeviceToHost));
            CHECK(hipMemcpy(h_out_single.data(), out_single, h_out_single.size() * sizeof(float), hipMemcpyDeviceToHost));
            const uint64_t hash_single = fnv1a_bits(h_out_single), hash_xdev = fnv1a_bits(h_out_xdev);
            if (!ok) printf("# T=%d n_kv=%d a call returned false\n", T, nkv);
            if (hash_single != hash_xdev) printf("# T=%d n_kv=%d HASH MISMATCH\n", T, nkv);

            // timing: min over 3 windows of iters calls (each window: xdev step, single card, dev1 part, dev0 part)
            double best_single = 1e30, best_xdev = 1e30, best_dev1 = 1e30, best_dev0 = 1e30;
            for (int win = 0; win < 3; win++) {
                CHECK(hipSetDevice(kDev0));
                CHECK(hipEventRecord(e0s, s0));
                for (int i = 0; i < iters; i++) {
                    epoch++;
                    ok = step() && ok;
                }
                CHECK(hipEventRecord(e0e, s0));
                CHECK(hipEventSynchronize(e0e));
                CHECK(hipSetDevice(kDev1));
                CHECK(hipStreamSynchronize(s1));
                float ms = 0.f;
                CHECK(hipSetDevice(kDev0));
                CHECK(hipEventElapsedTime(&ms, e0s, e0e));
                best_xdev = std::min(best_xdev, (double) ms * 1000.0 / iters);

                CHECK(hipSetDevice(kDev0));
                CHECK(hipEventRecord(e0ds, s0));
                for (int i = 0; i < iters; i++) ok = ikf_attn(&a_single, T, nkv, s0) && ok;
                CHECK(hipEventRecord(e0de, s0));
                CHECK(hipEventSynchronize(e0de));
                CHECK(hipEventElapsedTime(&ms, e0ds, e0de));
                best_single = std::min(best_single, (double) ms * 1000.0 / iters);

                CHECK(hipSetDevice(kDev1));
                CHECK(hipEventRecord(e1s, s1));
                for (int i = 0; i < iters; i++) ok = step_dev1() && ok;
                CHECK(hipEventRecord(e1e, s1));
                CHECK(hipEventSynchronize(e1e));
                CHECK(hipEventElapsedTime(&ms, e1s, e1e));
                best_dev1 = std::min(best_dev1, (double) ms * 1000.0 / iters);

                CHECK(hipSetDevice(kDev0));
                CHECK(hipEventRecord(e0ds, s0));
                for (int i = 0; i < iters; i++) ok = step_dev0() && ok;
                CHECK(hipEventRecord(e0de, s0));
                CHECK(hipEventSynchronize(e0de));
                CHECK(hipEventElapsedTime(&ms, e0ds, e0de));
                best_dev0 = std::min(best_dev0, (double) ms * 1000.0 / iters);
            }
            if (!ok) {
                printf("# T=%d n_kv=%d timed call returned false\n", T, nkv);
                continue;
            }
            printf("%d,%d,%.3f,%.1f,%.1f,%.3f,%016llx,%016llx,%.1f,%.1f\n", T, nkv, split_f, best_single, best_xdev,
                   best_single / best_xdev, (unsigned long long) hash_single, (unsigned long long) hash_xdev, best_dev1,
                   best_dev0);
            fflush(stdout);
        }
    }

    CHECK(hipSetDevice(kDev0));
    CHECK(hipEventDestroy(e0s));
    CHECK(hipEventDestroy(e0e));
    CHECK(hipEventDestroy(e0ds));
    CHECK(hipEventDestroy(e0de));
    CHECK(hipStreamDestroy(s0));
    CHECK(hipSetDevice(kDev1));
    CHECK(hipEventDestroy(e1ready));
    CHECK(hipEventDestroy(e1s));
    CHECK(hipEventDestroy(e1e));
    CHECK(hipStreamDestroy(s1));
    return 0;
}
