// test-xdev-moe-bench.cpp -- two-GPU expert-split decode MoE microbench (rfp_moe_wmma_v).
// Not a ctest test. Needs both GPUs; run it by hand.
//
// Question: is one MoE layer faster when the experts are split between device 0 (R9700) and device 1 (RX 9070 XT),
// each device reading only its own expert blobs, despite one cross-device round trip per layer?
// Shapes: Inkling decode D = 2304, F = 1152, 128 experts, top-8, T = 1..20.
// Engine variant (default): RDNA4_NVFP4_W16=1 IKF_MOE_V2=1 IKF_MOE_FP4LUT=1 = variant 3 (fused V2 with the NVFP4 LUT
// decode) on W16-layout blobs (RFP_E_NVFP4W, nvfp4r_w16_* word and scale indexing). --variant / --w16 select the others.
//
// Topology: peer access is one way. Device 1 reads and writes device 0 memory; device 0 cannot reach device 1.
// No hipMemcpyPeer. Sync: device-1 event + hipStreamWaitEvent on device 0.
//
// Split: --split F = fraction of experts on device 1. Device 1 owns [lo1, 128), lo1 = 128 - round(F * 128).
// Slot filter: a slot whose expert the device does not own gets routing weight 0 (rfp_moe applies the routing weight to
// the activation before down, so h = 0 and the slot adds exact zeros). Its expert pointer is redirected to an owned
// expert of this device's union, chosen so that no token has two slots on the same expert (filter_slots).
// The kernel groups pairs by expert pointer and holds at most RFP_MOE_MAX_T = 32 pairs per expert, assuming one pair
// per token (rfp-moe-body.cuh: RW_MAXM, rw_grp_mem, rw_grp_cnt; the guard `before < RW_MAXM` drops members past 32 and
// the count is clamped to 32). Root cause of the earlier T >= 8 error: every non-owned slot was redirected to the first
// owned expert, so that expert got up to T*k members. T*k <= 32 holds exactly for T <= 4, which is why T <= 4 was exact.
// A device with an empty union skips its launch and its partial y stays zero.
//
// Step (timed):
//   dev1 stream: pull x, expert ids and weights from device 0 -> build expert pointer table -> MoE (own experts)
//                -> push y1 into a device 0 buffer -> record event.
//   dev0 stream: MoE (own experts) -> wait for event -> y = y0 + y1.
// Baseline: single card (device 0, all 128 experts, unfiltered routing), same variant.
// Timed windows are not back-pressured: device 1 may run ahead across iterations, so us_split is a pipelined per-call
// time, not the latency of a dependent layer. The correctness step runs with full syncs.
//
// Usage: test-xdev-moe-bench [--iters N] [--T list] [--split list] [--skew s] [--variant V] [--w16 0|1]
//   --T list      token counts (default 1,4,5,8,16,20); each T runs uniform (pool 47) and skewed routing
//   --split list  fractions of experts on device 1 (default 0.25,0.32,0.40,0.50)
//   --skew s      popularity exponent of the skewed routing (default 1.0)
//   --variant V   rfp_moe_wmma_v path: 0 fused, 1 fused V2, 2 split, 3 fused V2 with NVFP4 LUT (default 3)
//   --w16 0|1     blob layout: 1 = W16 (RFP_E_NVFP4W, default), 0 = NVFP4R. W16 runs only with variant 1 or 3.
//
// Output: CSV, one line per (T, routing, split). us_* are min over 3 windows of --iters calls; "na" = the device has no
// experts in the batch. us_single depends on (T, routing) only and repeats on every split row.
// us_dev0_only: device 0 MoE alone. us_dev1_chain: device 1 pull + table + MoE + push.
// us_transfer_only: pull + push + event + wait + add, no MoE. rel_rms and max_abs compare y_split with y_single.
// max_members_dev0/dev1: largest number of pairs on one expert pointer in the launch (kernel limit RFP_MOE_MAX_T).

#include "../ggml/src/ggml-cuda/rdna4-fast/rfp.h"
#include "../ggml/src/ggml-cuda/aiter-integration/rdna4_fp8_gemm/nvfp4_radiance_layout.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

constexpr int kE = 128, kD = 2304, kF = 1152, kK = 8;
constexpr int kPool = 47;        // uniform routing pool (DSpark verify)
constexpr int kTMax = 20;        // largest T of the bench
constexpr int kDev0 = 0;         // R9700: all experts, y combine, out
constexpr int kDev1 = 1;         // RX 9070 XT: experts [lo1, kE)
constexpr size_t kPgu = nvfp4r_packed_bytes(2 * kF, kD);   // NVFP4 gate|up blob [2F][D]
constexpr size_t kPdn = nvfp4r_packed_bytes(kD, kF);       // NVFP4 down blob [D][F]
static_assert(kPgu == 2995200 && kPdn == 1502208, "NVFP4 blob stride does not match the layout checks");

#define CHECK(x)                                                                                    \
    do {                                                                                            \
        hipError_t e_ = (x);                                                                        \
        if (e_ != hipSuccess) {                                                                     \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e_));              \
            exit(1);                                                                                \
        }                                                                                           \
    } while (0)

// One random expert matrix [N][K] in the NVFP4 radiance layout (as test-rw-moe-bench.cpp), or in the W16 lane layout.
void fill_expert(uint8_t * base, int N, int K, size_t P, bool w16, std::mt19937 & rng) {
    std::memset(base, 0, P);
    const size_t soff = nvfp4r_off_s(N, K);
    if (w16) {
        // every nibble is written once: element kk of row n, group g -> word nvfp4r_w16_word(K, n, g, kk) (u32, LE),
        // nibble shift nvfp4r_w_shift(kk) (0 or 4 inside a byte, byte (shift >> 3) of the word)
        for (int n = 0; n < N; n++) {
            for (int g = 0; g < K / 16; g++) {
                for (int kk = 0; kk < 16; kk++) {
                    const size_t wi = nvfp4r_w16_word(K, n, g, kk);
                    const int sh = nvfp4r_w_shift(kk);
                    base[wi * 4 + (size_t) (sh >> 3)] |= (uint8_t) ((rng() & 0xFu) << (sh & 7));
                }
            }
        }
        for (int g = 0; g < K / 16; g++) {
            for (int n = 0; n < N; n++) {
                base[soff + nvfp4r_w16_s_index(K, g, n)] = (uint8_t) (rng() & 0x3Fu);
            }
        }
    } else {
        for (size_t i = 0; i < (size_t) N * K / 2; i++) base[i] = (uint8_t) rng();
        const size_t ns = (size_t) (K / 16) * N;
        for (size_t i = 0; i < ns; i++) base[soff + i] = (uint8_t) (rng() & 0x3Fu);
    }
    float * gm = reinterpret_cast<float *>(base + nvfp4r_off_g(N, K));
    for (int n = 0; n < N; n++) gm[n] = 0.5f + (float) (rng() % 1000u) / 1000.f;
}

// Uniform routing: T tokens, each picks kK distinct experts from a pool of `pool` experts.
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

// Skewed routing: expert popularity ~ 1 / rank^skew over a random expert order (sampling without replacement).
std::vector<int> route_skew(int T, double skew, std::mt19937 & rng) {
    std::vector<int> order(kE);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    std::vector<double> base(kE);
    for (int r = 0; r < kE; r++) base[r] = std::pow(r + 1.0, -skew);
    std::vector<int> out((size_t) T * kK);
    for (int t = 0; t < T; t++) {
        std::vector<double> w = base;
        for (int s = 0; s < kK; s++) {
            double tot = 0.0;
            for (double x : w) tot += x;
            double u = std::uniform_real_distribution<double>(0.0, tot)(rng);
            int pick = -1;
            for (int q = 0; q < kE; q++) {
                if (w[q] <= 0.0) continue;
                pick = q;
                u -= w[q];
                if (u < 0.0) break;
            }
            out[(size_t) t * kK + s] = order[pick];
            w[pick] = 0.0;
        }
    }
    return out;
}

// Slot table of one device over the T*k pairs p = t*k + s. ids[p] = expert read by pair p, wo[p] = its routing weight.
// An owned slot (expert in [lo, hi)) keeps its expert and weight. A non-owned slot gets weight 0 and an owned expert
// of the device's union, never one that token t already uses on this device, so each expert gets at most one pair per
// token (when the union has >= k experts). Redirected pairs then add no more than one member per token to any expert,
// which keeps every expert group within the kernel's RFP_MOE_MAX_T members.
// Returns the device union size; 0 means the device has no work (its launch is skipped).
int filter_slots(const std::vector<int> & ex, const std::vector<float> & w, int k, int lo, int hi, std::vector<int32_t> & ids,
                 std::vector<float> & wo) {
    const int P = (int) ex.size();
    std::vector<int> owned;
    std::vector<char> seen(kE, 0);
    for (int p = 0; p < P; p++) {
        const int e = ex[p];
        if (e >= lo && e < hi && !seen[e]) {
            seen[e] = 1;
            owned.push_back(e);
        }
    }
    ids.assign(P, lo);
    wo.assign(P, 0.0f);
    const int u = (int) owned.size();
    if (u == 0) return 0;
    int rr = 0;
    for (int t = 0; t * k < P; t++) {
        std::vector<int> used;
        for (int s = 0; s < k; s++) {
            const int p = t * k + s, e = ex[p];
            if (e >= lo && e < hi) {
                ids[p] = e;
                wo[p]  = w[p];
                used.push_back(e);
            }
        }
        for (int s = 0; s < k; s++) {
            const int p = t * k + s;
            if (ex[p] >= lo && ex[p] < hi) continue;
            int pick = -1;
            for (int j = 0; j < u && pick < 0; j++) {
                const int c = owned[(rr + j) % u];
                if (std::find(used.begin(), used.end(), c) == used.end()) pick = c;
            }
            // union smaller than k: a repeat is unavoidable; max_members reports it
            if (pick < 0) pick = owned[rr % u];
            ids[p] = pick;
            wo[p]  = 0.0f;
            used.push_back(pick);
            rr++;
        }
    }
    return u;
}

// Largest number of pairs on one expert pointer (the kernel groups pairs by pointer).
int max_members(const std::vector<int32_t> & ids) {
    std::vector<int> cnt(kE, 0);
    int m = 0;
    for (int32_t e : ids) m = std::max(m, ++cnt[e]);
    return m;
}

// Host pointer table for ids (base of the arena that starts at expert lo).
void host_ptrs(const std::vector<int32_t> & ids, const uint8_t * base, size_t stride, int lo, std::vector<const uint8_t *> & out) {
    out.resize(ids.size());
    for (size_t p = 0; p < ids.size(); p++) out[p] = base + (size_t) (ids[p] - lo) * stride;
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

// Parses a comma-separated list of fractions in [0, 1]. Exits on malformed input.
std::vector<double> parse_flist(const char * s, const char * what) {
    std::vector<double> v;
    while (*s) {
        char * end = nullptr;
        const double x = strtod(s, &end);
        if (end == s || x < 0.0 || x > 1.0) {
            fprintf(stderr, "bad %s list near '%s'\n", what, s);
            exit(1);
        }
        v.push_back(x);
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

template <class T>
T * dalloc(size_t n) {
    T * p = nullptr;
    CHECK(hipMalloc(&p, n * sizeof(T)));
    return p;
}

template <class T>
void upload(T * dst, const std::vector<T> & v) {
    CHECK(hipMemcpy(dst, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
}

// Expert pointer tables of a device-0 launch: gate and down pointers for the pairs of ids (arenas start at expert lo).
void set_ptr_tables(const std::vector<int32_t> & ids, const uint8_t * gbase, const uint8_t * dbase, int lo,
                    const uint8_t ** gp, const uint8_t ** dp) {
    std::vector<const uint8_t *> hp;
    CHECK(hipSetDevice(kDev0));
    host_ptrs(ids, gbase, kPgu, lo, hp);
    upload(gp, hp);
    host_ptrs(ids, dbase, kPdn, lo, hp);
    upload(dp, hp);
}

unsigned blocks(size_t n) { return (unsigned) std::max<size_t>(1, (n + 255) / 256); }

rfp_moe_desc make_desc(const float * x, float * y, const float * w, const uint8_t ** gp, const uint8_t ** dp, int T,
                       int etype) {
    rfp_moe_desc d{};
    d.etype = etype;
    d.act = RFP_ACT_SITU;
    d.act_a = 2.0f;
    d.act_b = 0.0f;
    d.D = kD;
    d.F = kF;
    d.k = kK;
    d.T = T;
    d.gate_ptr = gp;
    d.up_ptr = nullptr;
    d.down_ptr = dp;
    d.x = x;
    d.x_ld = kD;
    d.w = w;
    d.y = y;
    d.y_ld = kD;
    d.accumulate = 0;
    return d;
}

// min over 3 windows of `iters` calls of body (events ea/eb on stream s of device dev)
template <class F>
double best_us(int iters, int dev, hipStream_t s, hipEvent_t ea, hipEvent_t eb, bool & ok, F && body) {
    double best = 1e30;
    for (int win = 0; win < 3; win++) {
        CHECK(hipSetDevice(dev));
        CHECK(hipEventRecord(ea, s));
        for (int i = 0; i < iters; i++) ok = body() && ok;
        CHECK(hipEventRecord(eb, s));
        CHECK(hipEventSynchronize(eb));
        float ms = 0.f;
        CHECK(hipEventElapsedTime(&ms, ea, eb));
        best = std::min(best, (double) ms * 1000.0 / iters);
    }
    return best;
}

// device-1 pull: copies n 32-bit words from device-0 memory (peer read) to device-1 memory
__global__ void xdev_pull_u32_kernel(uint32_t * __restrict__ dst, const uint32_t * __restrict__ src, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        dst[i] = src[i];
    }
}

// device-1 push: copies n floats from device-1 memory to device-0 memory (peer write)
__global__ void xdev_push_f32_kernel(float * __restrict__ dst0, const float * __restrict__ src1, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        dst0[i] = src1[i];
    }
}

// device-0 combine: out = a + b
__global__ void xdev_add_f32_kernel(float * out, const float * a, const float * b, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        out[i] = a[i] + b[i];
    }
}

// expert pointer table on the device: out[p] = base + (ids[p] - lo) * stride
__global__ void xdev_ptr_table_kernel(const uint8_t ** out, const int32_t * ids, int n, const uint8_t * base, size_t stride,
                                      int lo) {
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < n; p += gridDim.x * blockDim.x) {
        out[p] = base + (size_t) (ids[p] - lo) * stride;
    }
}

} // namespace

int main(int argc, char ** argv) {
    int iters = 50;
    double skew = 1.0;
    int variant = 3;
    int w16 = 1;
    std::vector<int> Ts = { 1, 4, 5, 8, 16, 20 };
    std::vector<double> splits = { 0.25, 0.32, 0.40, 0.50 };
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--split") && i + 1 < argc) splits = parse_flist(argv[++i], "--split");
        else if (!strcmp(argv[i], "--skew") && i + 1 < argc) skew = atof(argv[++i]);
        else if (!strcmp(argv[i], "--T") && i + 1 < argc) Ts = parse_list(argv[++i], "--T");
        else if (!strcmp(argv[i], "--variant") && i + 1 < argc) variant = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--w16") && i + 1 < argc) w16 = atoi(argv[++i]);
        else {
            fprintf(stderr, "usage: %s [--iters N] [--T list] [--split list] [--skew s] [--variant V] [--w16 0|1]\n",
                    argv[0]);
            return 1;
        }
    }
    if (iters < 1 || skew < 0.0 || variant < 0 || variant > 3 || (w16 != 0 && w16 != 1)) {
        fprintf(stderr, "--iters must be >= 1, --skew >= 0, --variant in 0..3, --w16 0|1\n");
        return 1;
    }
    if (w16 && variant != 1 && variant != 3) {
        fprintf(stderr, "W16 blobs run only with --variant 1 or 3\n");
        return 1;
    }
    for (int T : Ts) {
        if (T < 1 || T > kTMax) {
            fprintf(stderr, "--T must be in 1..%d\n", kTMax);
            return 1;
        }
    }

    const bool w16_on = w16 != 0;
    const int etype = w16_on ? RFP_E_NVFP4W : RFP_E_NVFP4R;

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
    printf("# variant=%d w16=%d (etype %d) iters=%d skew=%g\n", variant, w16, etype, iters, skew);

    // expert blobs: generated once on the host (same seed for every run; W16 or NVFP4R layout)
    std::mt19937 rng(12345);
    std::vector<uint8_t> h_gate((size_t) kE * kPgu), h_down((size_t) kE * kPdn);
    for (int e = 0; e < kE; e++) {
        fill_expert(h_gate.data() + (size_t) e * kPgu, 2 * kF, kD, kPgu, w16_on, rng);
        fill_expert(h_down.data() + (size_t) e * kPdn, kD, kF, kPdn, w16_on, rng);
    }
    // device 0: all experts
    CHECK(hipSetDevice(kDev0));
    uint8_t * d_gate0 = dalloc<uint8_t>(h_gate.size()), * d_down0 = dalloc<uint8_t>(h_down.size());
    upload(d_gate0, h_gate);
    upload(d_down0, h_down);
    CHECK(hipDeviceSynchronize());

    const int P_max = kTMax * kK;
    const size_t x_bytes = (size_t) kTMax * kD * sizeof(float);

    // device 0 buffers
    float * x0 = dalloc<float>((size_t) kTMax * kD);
    float * y0_single = dalloc<float>((size_t) kTMax * kD);
    float * y0 = dalloc<float>((size_t) kTMax * kD);          // device 0 partial (own experts)
    float * out_split = dalloc<float>((size_t) kTMax * kD);  // y = y0 + y1
    float * w0_single = dalloc<float>(P_max);
    float * w0_split = dalloc<float>(P_max);
    float * w0_d1 = dalloc<float>(P_max);                    // weights of device 1's pairs (pulled by device 1)
    int32_t * ids0_d1 = dalloc<int32_t>(P_max);              // expert ids of device 1's pairs (pulled by device 1)
    const uint8_t ** gp0s = dalloc<const uint8_t *>(P_max), ** dp0s = dalloc<const uint8_t *>(P_max);
    const uint8_t ** gp0p = dalloc<const uint8_t *>(P_max), ** dp0p = dalloc<const uint8_t *>(P_max);
    float * y1_0 = dalloc<float>((size_t) kTMax * kD);        // device 1 partial, written by device 1 (peer)
    CHECK(hipMemset(y1_0, 0, x_bytes));

    // device 1 buffers
    CHECK(hipSetDevice(kDev1));
    float * x1 = dalloc<float>((size_t) kTMax * kD);
    float * y1 = dalloc<float>((size_t) kTMax * kD);
    float * w1 = dalloc<float>(P_max);
    int32_t * ids1 = dalloc<int32_t>(P_max);
    const uint8_t ** gp1 = dalloc<const uint8_t *>(P_max), ** dp1 = dalloc<const uint8_t *>(P_max);
    CHECK(hipMemset(y1, 0, x_bytes));
    CHECK(hipDeviceSynchronize());

    // streams and events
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

    // routing and activations, fixed for all splits
    struct Case {
        int T, rk;
        std::vector<int> ex;
        std::vector<float> x, ys;   // ys: single-card reference output
        double us_single;
        bool ok;
    };
    std::vector<Case> cases;
    for (int T : Ts) {
        for (int rk = 0; rk < 2; rk++) {
            Case c;
            c.T = T;
            c.rk = rk;
            c.ex = rk == 0 ? route(T, kPool, rng) : route_skew(T, skew, rng);
            c.x.resize((size_t) T * kD);
            for (auto & v : c.x) v = (float) (rng() % 2001u) / 1000.f - 1.f;
            c.us_single = 0.0;
            c.ok = true;
            cases.push_back(std::move(c));
        }
    }

    // single-card reference and timing
    std::vector<int32_t> ids_d0, ids_d1;
    std::vector<float> w_single, w_d0, w_d1;
    std::vector<const uint8_t *> hp;
    for (Case & c : cases) {
        const int T = c.T, P = T * kK;
        const size_t bytes = (size_t) T * kD * sizeof(float);
        const std::vector<float> w_unit(P, 1.0f / kK);
        bool ok = true;
        CHECK(hipSetDevice(kDev0));
        CHECK(hipMemcpy(x0, c.x.data(), bytes, hipMemcpyHostToDevice));
        filter_slots(c.ex, w_unit, kK, 0, kE, ids_d0, w_single);
        set_ptr_tables(ids_d0, d_gate0, d_down0, 0, gp0s, dp0s);
        upload(w0_single, w_single);
        const rfp_moe_desc ds = make_desc(x0, y0_single, w0_single, gp0s, dp0s, T, etype);
        auto single_call = [&]() -> bool {
            CHECK(hipSetDevice(kDev0));
            return rfp_moe_wmma_v(&ds, s0, variant);
        };
        for (int i = 0; i < 3; i++) ok = single_call() && ok;
        CHECK(hipSetDevice(kDev0));
        CHECK(hipStreamSynchronize(s0));
        c.ys.resize((size_t) T * kD);
        CHECK(hipMemcpy(c.ys.data(), y0_single, bytes, hipMemcpyDeviceToHost));
        c.us_single = best_us(iters, kDev0, s0, e0s, e0e, ok, single_call);
        c.ok = ok;
    }

    printf("T,routing,split,union_dev0,union_dev1,us_single,us_split,speedup,us_dev0_only,us_dev1_chain,us_transfer_only,"
           "rel_rms,max_abs,max_members_dev0,max_members_dev1\n");
    fflush(stdout);

    for (double split_f : splits) {
        const int n1 = std::min(kE, std::max(0, (int) std::lround(split_f * kE)));
        const int lo1 = kE - n1;
        fprintf(stderr, "split %.4f: device 1 owns experts [%d, %d) (%d of %d)\n", split_f, lo1, kE, n1, kE);

        // device 1: experts [lo1, kE) only
        CHECK(hipSetDevice(kDev1));
        uint8_t * d_gate1 = dalloc<uint8_t>(std::max<size_t>(1, (size_t) n1 * kPgu));
        uint8_t * d_down1 = dalloc<uint8_t>(std::max<size_t>(1, (size_t) n1 * kPdn));
        if (n1 > 0) {
            CHECK(hipMemcpy(d_gate1, h_gate.data() + (size_t) lo1 * kPgu, (size_t) n1 * kPgu, hipMemcpyHostToDevice));
            CHECK(hipMemcpy(d_down1, h_down.data() + (size_t) lo1 * kPdn, (size_t) n1 * kPdn, hipMemcpyHostToDevice));
        }
        CHECK(hipDeviceSynchronize());

        for (Case & c : cases) {
            const int T = c.T, P = T * kK;
            const size_t bytes = (size_t) T * kD * sizeof(float);
            const char * rname = c.rk == 0 ? "uniform" : "skew";
            const std::vector<float> w_unit(P, 1.0f / kK);

            // slot tables: device 0 owns [0, lo1), device 1 owns [lo1, kE)
            const int u0 = filter_slots(c.ex, w_unit, kK, 0, lo1, ids_d0, w_d0);
            const int u1 = filter_slots(c.ex, w_unit, kK, lo1, kE, ids_d1, w_d1);
            const int mem0 = max_members(ids_d0), mem1 = max_members(ids_d1);

            CHECK(hipSetDevice(kDev0));
            CHECK(hipMemcpy(x0, c.x.data(), bytes, hipMemcpyHostToDevice));
            set_ptr_tables(ids_d0, d_gate0, d_down0, 0, gp0p, dp0p);
            upload(w0_split, w_d0);
            upload(ids0_d1, ids_d1);   // device 1 pulls these
            upload(w0_d1, w_d1);

            const rfp_moe_desc d0 = make_desc(x0, y0, w0_split, gp0p, dp0p, T, etype);
            const rfp_moe_desc d1 = make_desc(x1, y1, w1, gp1, dp1, T, etype);

            auto sync1 = [&]() {
                CHECK(hipSetDevice(kDev1));
                CHECK(hipStreamSynchronize(s1));
            };
            auto dev0_moe = [&]() -> bool {
                CHECK(hipSetDevice(kDev0));
                return u0 > 0 ? rfp_moe_wmma_v(&d0, s0, variant) : true;
            };
            auto dev1_pull = [&]() {
                CHECK(hipSetDevice(kDev1));
                xdev_pull_u32_kernel<<<blocks((size_t) T * kD), 256, 0, s1>>>(
                    reinterpret_cast<uint32_t *>(x1), reinterpret_cast<const uint32_t *>(x0), (size_t) T * kD);
                xdev_pull_u32_kernel<<<blocks(P), 256, 0, s1>>>(
                    reinterpret_cast<uint32_t *>(ids1), reinterpret_cast<const uint32_t *>(ids0_d1), (size_t) P);
                xdev_pull_u32_kernel<<<blocks(P), 256, 0, s1>>>(
                    reinterpret_cast<uint32_t *>(w1), reinterpret_cast<const uint32_t *>(w0_d1), (size_t) P);
            };
            // device 1: pull, pointer table, MoE on its experts, push y1 to device 0; optionally record the event
            auto dev1_part = [&](bool signal) -> bool {
                dev1_pull();
                bool good = true;
                if (u1 > 0) {
                    CHECK(hipSetDevice(kDev1));
                    xdev_ptr_table_kernel<<<blocks(P), 256, 0, s1>>>(gp1, ids1, P, d_gate1, kPgu, lo1);
                    xdev_ptr_table_kernel<<<blocks(P), 256, 0, s1>>>(dp1, ids1, P, d_down1, kPdn, lo1);
                    good = rfp_moe_wmma_v(&d1, s1, variant);
                    xdev_push_f32_kernel<<<blocks((size_t) T * kD), 256, 0, s1>>>(y1_0, y1, (size_t) T * kD);
                    if (signal) CHECK(hipEventRecord(e1ready, s1));
                }
                return good;
            };
            // device 0: wait for device 1 (only when device 1 has work)
            auto dev0_wait = [&]() {
                CHECK(hipSetDevice(kDev0));
                const hipError_t we = hipStreamWaitEvent(s0, e1ready, 0);
                if (we != hipSuccess) {
                    fprintf(stderr, "hipStreamWaitEvent across devices failed: %s\n", hipGetErrorString(we));
                    exit(1);
                }
            };
            auto add_step = [&]() {
                CHECK(hipSetDevice(kDev0));
                xdev_add_f32_kernel<<<blocks((size_t) T * kD), 256, 0, s0>>>(out_split, y0, y1_0, (size_t) T * kD);
            };
            auto split_step = [&]() -> bool {
                bool good = true;
                if (u1 > 0) good = dev1_part(true) && good;
                good = dev0_moe() && good;
                if (u1 > 0) dev0_wait();
                add_step();
                return good;
            };
            // transfer only: pull, push, event, wait, add (no MoE)
            auto transfer_step = [&]() -> bool {
                dev1_pull();
                CHECK(hipSetDevice(kDev1));
                xdev_push_f32_kernel<<<blocks((size_t) T * kD), 256, 0, s1>>>(y1_0, y1, (size_t) T * kD);
                CHECK(hipEventRecord(e1ready, s1));
                dev0_wait();
                add_step();
                return true;
            };

            // correctness: warmup, then one checked step on a poisoned output
            bool ok = c.ok;
            CHECK(hipSetDevice(kDev0));
            CHECK(hipMemset(y0, 0, bytes));
            CHECK(hipMemset(y1_0, 0, bytes));
            for (int i = 0; i < 2; i++) ok = split_step() && ok;
            sync1();
            CHECK(hipSetDevice(kDev0));
            CHECK(hipStreamSynchronize(s0));
            CHECK(hipMemset(out_split, 0xFF, bytes));
            ok = split_step() && ok;
            sync1();
            CHECK(hipSetDevice(kDev0));
            CHECK(hipStreamSynchronize(s0));
            std::vector<float> h_ysplit((size_t) T * kD);
            CHECK(hipMemcpy(h_ysplit.data(), out_split, bytes, hipMemcpyDeviceToHost));

            if (!ok) {
                printf("# T=%d routing=%s split=%.4f: a call returned false, skipped\n", T, rname, split_f);
                continue;
            }
            double num = 0.0, den = 0.0, max_abs = 0.0;
            for (size_t i = 0; i < c.ys.size(); i++) {
                const double a = h_ysplit[i], b = c.ys[i];
                num += (a - b) * (a - b);
                den += b * b;
                max_abs = std::max(max_abs, std::fabs(a - b));
            }
            const double rel_rms = std::sqrt(num / std::max(den, 1e-30));

            // timing (each window starts with device 1 idle)
            sync1();
            const double us_split = best_us(iters, kDev0, s0, e0s, e0e, ok, split_step);
            sync1();
            double us_dev0 = 0.0, us_dev1 = 0.0;
            if (u0 > 0) us_dev0 = best_us(iters, kDev0, s0, e0ds, e0de, ok, dev0_moe);
            if (u1 > 0) us_dev1 = best_us(iters, kDev1, s1, e1s, e1e, ok, [&]() { return dev1_part(false); });
            sync1();
            const double us_xfer = best_us(iters, kDev0, s0, e0ds, e0de, ok, transfer_step);
            sync1();
            if (!ok) {
                printf("# T=%d routing=%s split=%.4f: a timed call returned false\n", T, rname, split_f);
                continue;
            }
            if (mem0 > RFP_MOE_MAX_T || mem1 > RFP_MOE_MAX_T) {
                printf("# T=%d routing=%s split=%.4f: members %d/%d exceed the kernel limit %d (union below k)\n", T,
                       rname, split_f, mem0, mem1, RFP_MOE_MAX_T);
            }

            printf("%d,%s,%.4f,%d,%d,%.1f,%.1f,%.3f,", T, rname, split_f, u0, u1, c.us_single, us_split,
                   c.us_single / us_split);
            if (u0 > 0) printf("%.1f,", us_dev0);
            else        printf("na,");
            if (u1 > 0) printf("%.1f,", us_dev1);
            else        printf("na,");
            printf("%.1f,%.3e,%.3e,%d,%d\n", us_xfer, rel_rms, max_abs, mem0, mem1);
            fflush(stdout);
        }

        CHECK(hipSetDevice(kDev1));
        CHECK(hipDeviceSynchronize());
        CHECK(hipFree(d_gate1));
        CHECK(hipFree(d_down1));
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
