// test-ikf-xdev-head-bench.cpp -- two-GPU HEAD-SPLIT decode attention microbench (R9700 = device 0, RX 9070 XT = device 1).
// Device 0 holds the KV of kv heads [0, h1) and their q heads [0, 3 h1). Device 1 holds kv heads [h1, 8) and q heads
// [3 h1, 24). Each device runs the unchanged split attention and combine for its own heads (all key splits, sink, gate)
// and writes the final output rows of its heads. No cross-device merge. With the f32 wire the result is bit-identical to
// single-card ikf_attn.
// Per step: device 0 packs the q slice of device 1 (wire codec) and copies the r, sink, gate slices and pos raw into a
// staging buffer. Device 1 pulls the staging buffer and the T new K/V rows of its kv heads (raw bytes of the device-0 full
// cache), decodes, runs splits + combine, packs its output rows and pushes them into a device-0 buffer. Device 0 scatters
// them into the output. Only device-1 kernels touch device-0 memory (peer access); events, not flags, order the steps.
// Not a ctest test. Needs both GPUs; run it by hand.
//
// Usage: test-ikf-xdev-head-bench [--iters N] [--T list] [--nkv list] [--h1 list] [--wire list]
//   --h1 list    kv heads on device 0, 2..6 (device 1 gets 8 - h1). Even h1: HPB = 2 slabs. h1 = 5 (5/3 split): HPB = 1
//                slabs, one 88 B block per kv head, kv_hpb = 1 (inkling-fast.h). Default 4,5,6.
//   --split-mult list  h1 = 5 only (kv_hpb 1): key-split multiplier, 0 = auto (1), 1..8. Default 0.
//                The split count is raised by the multiplier (capped at IKF_DEC1_MAX_NS), so the h1 = 5 hashes need not
//                match the single card; rel_rms and max_abs are the check there.
//   --wire list  f32, ml8_8, ml8_6, ml8_4: codec of the q slice pull and the output push (allreduce-ml8.cuh).
//                r, sink, gate, pos and the K/V rows always move as raw bytes. Default all four.
// Defaults: --iters 50 --T 1,4 --nkv 32768,65536,145408.
//
// Output: CSV, one line per (T, n_kv, h1, wire). Lines starting with '#' give the plan and warnings.
// Timing: min over 3 windows of --iters steps (after warmup). Events on the owning device bracket each window.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "../ggml/src/ggml-cuda/inkling/inkling-fast.h"
#include "../ggml/src/ggml-cuda/allreduce-ml8.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kHead = 24, kKvHead = 8, kHd = 128, kNRel = 16, kWindow = 1024, kExtent = 1024;
constexpr int kBlk = kHd / 32;   // wire codec blocks (32 values) per head row
constexpr int kSc = 2;
constexpr int kDev0 = 0;   // R9700: kv heads [0, h1), q heads [0, 3 h1), final output
constexpr int kDev1 = 1;   // RX 9070 XT: kv heads [h1, 8), q heads [3 h1, 24)
using L = ikf_ml8_layout<kSc>;
static_assert(L::BLK == 164 && L::ROW == 656, "ML8_4 SC=2 layout");
constexpr int kHpb1Blk = 88;   // HPB = 1 block of one kv head: [0..63] indices | [64..79] signs | [80..81] scale | [82..87] pad

#define CHECK(x)                                                                                    \
    do {                                                                                            \
        hipError_t e_ = (x);                                                                        \
        if (e_ != hipSuccess) {                                                                     \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e_));              \
            exit(1);                                                                                \
        }                                                                                           \
    } while (0)

// 16 entries of the e4m3 LUT (as tests/test-ikf-attn-bench.cpp)
const uint8_t kLut[16] = { 0x00, 0x18, 0x20, 0x24, 0x28, 0x2C, 0x30, 0x32, 0x34, 0x36, 0x38, 0x39, 0x3A, 0x3B, 0x3C, 0x3D };

// wire ids: 0 = f32 (plain copy), 8 / 6 / 4 = ml8 codecs
__host__ __device__ inline int wire_block_bytes(int w) { return w == 0 ? 128 : (w == 8 ? 34 : (w == 6 ? 26 : 18)); }
const char * wire_name(int w) { return w == 0 ? "f32" : (w == 8 ? "ml8_8" : (w == 6 ? "ml8_6" : "ml8_4")); }

__device__ void wire_enc32(int w, const float * v, uint8_t * out) {
    if (w == 0) {
        __builtin_memcpy(out, v, 128);
    } else if (w == 8) {
        block_ml8_8_wire b;
        ml8_8_quantize(v, &b);
        __builtin_memcpy(out, &b, sizeof(b));
    } else if (w == 6) {
        block_ml8_6_wire b;
        ml8_6_quantize(v, &b);
        __builtin_memcpy(out, &b, sizeof(b));
    } else {
        block_ml8_4_wire b;
        ml8_4_quantize(v, &b);
        __builtin_memcpy(out, &b, sizeof(b));
    }
}
__device__ void wire_dec32(int w, const uint8_t * in, float * v) {
    if (w == 0) {
        __builtin_memcpy(v, in, 128);
    } else if (w == 8) {
        block_ml8_8_wire b;
        __builtin_memcpy(&b, in, sizeof(b));
        ml8_8_dequantize(&b, v);
    } else if (w == 6) {
        block_ml8_6_wire b;
        __builtin_memcpy(&b, in, sizeof(b));
        ml8_6_dequantize(&b, v);
    } else {
        block_ml8_4_wire b;
        __builtin_memcpy(&b, in, sizeof(b));
        ml8_4_dequantize(&b, v);
    }
}

size_t round16(size_t x) { return (x + 15) & ~(size_t) 15; }

// staging layout (byte offsets, device 0 -> device 1): raw r, sink, gate, pos first (4-byte aligned), wire q last
struct StageLayout { size_t r, sink, gate, pos, q, bytes; };
StageLayout stage_layout(int T, int nh, int w) {
    StageLayout s{};
    s.r     = 0;
    s.sink  = s.r + (size_t) T * nh * kNRel * 4;
    s.gate  = s.sink + (size_t) T * nh * 4;
    s.pos   = s.gate + (size_t) T * nh * kHd * 4;
    s.q     = s.pos + (size_t) T * 4;
    s.bytes = round16(s.q + (size_t) T * nh * kBlk * wire_block_bytes(w));
    return s;
}
size_t out_bytes(int T, int nh, int w) { return round16((size_t) T * nh * kBlk * wire_block_bytes(w)); }

// device kernels --------------------------------------------------------------------------------------------------
// one thread per 32-value block: src [T][src_nh][kHd] floats, heads src_h0 .. src_h0 + nh - 1 -> wire blocks in dst
__global__ void xh_pack_kernel(const float * __restrict__ src, int src_nh, int src_h0, uint8_t * __restrict__ dst, int T,
                               int nh, int w) {
    const int nb = T * nh * kBlk;
    for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < nb; b += gridDim.x * blockDim.x) {
        const int t = b / (nh * kBlk), r = b % (nh * kBlk), hh = r / kBlk, c = r % kBlk;
        const float * s = src + ((size_t) t * src_nh + src_h0 + hh) * kHd + c * 32;
        wire_enc32(w, s, dst + (size_t) b * wire_block_bytes(w));
    }
}

// inverse: wire blocks of [T][nh] heads -> dst [T][dst_nh][kHd] floats, heads dst_h0 .. dst_h0 + nh - 1
__global__ void xh_unpack_kernel(const uint8_t * __restrict__ src, float * __restrict__ dst, int dst_nh, int dst_h0, int T,
                                 int nh, int w) {
    const int nb = T * nh * kBlk;
    for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < nb; b += gridDim.x * blockDim.x) {
        const int t = b / (nh * kBlk), r = b % (nh * kBlk), hh = r / kBlk, c = r % kBlk;
        float * d = dst + ((size_t) t * dst_nh + dst_h0 + hh) * kHd + c * 32;
        wire_dec32(w, src + (size_t) b * wire_block_bytes(w), d);
    }
}

// word copy: device-1 kernels read device-0 memory (pull) or write it (push) through the peer mapping
__global__ void xh_copy_u32_kernel(uint32_t * __restrict__ dst, const uint32_t * __restrict__ src, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        dst[i] = src[i];
    }
}

// new K/V rows [p0, p0 + T) of the device-0 full cache (row L::ROW bytes; this device's heads start at src_off, rb bytes)
// -> device-1 slab rows (rb bytes each; slab cap = n_kv, so slot = position)
__global__ void xh_pull_rows_kernel(uint8_t * __restrict__ dk, uint8_t * __restrict__ dv, const uint8_t * __restrict__ sk,
                                    const uint8_t * __restrict__ sv, int T, int p0, size_t src_off, size_t rb) {
    const size_t wpr = rb / 4;
    const size_t per = (size_t) T * wpr;
    const size_t n = 2 * per;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const size_t which = i / per, rem = i - which * per;
        const size_t t = rem / wpr, w = rem - t * wpr;
        const size_t p = (size_t) (p0 + (int) t);
        const uint8_t * s = (which ? sv : sk) + p * L::ROW + src_off + w * 4;
        uint8_t * d = (which ? dv : dk) + p * rb + w * 4;
        *(uint32_t *) d = *(const uint32_t *) s;
    }
}

// HPB = 1 variant: device-1 kv heads [g0, g0 + n) of the new rows, repacked from the 2-head blocks of the full row into
// one kHpb1Blk block per head (byte moves: index, sign and scale bytes of each head). Slab row = n * kHpb1Blk bytes.
__global__ void xh_pull_rows_hpb1_kernel(uint8_t * __restrict__ dk, uint8_t * __restrict__ dv, const uint8_t * __restrict__ sk,
                                         const uint8_t * __restrict__ sv, int T, int p0, int g0, int n) {
    const size_t rb  = (size_t) n * kHpb1Blk;
    const size_t per = (size_t) T * rb;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < 2 * per; i += (size_t) gridDim.x * blockDim.x) {
        const size_t which = i / per, rem = i - which * per;
        const size_t t = rem / rb, o = rem - t * rb;
        const int hd = (int) (o / kHpb1Blk), j = (int) (o - (size_t) hd * kHpb1Blk);
        const int g = g0 + hd, b = g >> 1, hh = g & 1;
        const size_t p = (size_t) (p0 + (int) t);
        const uint8_t * s = (which ? sv : sk) + p * L::ROW + (size_t) b * L::BLK;
        uint8_t v = 0;
        if (j < 64)      v = s[L::IDX + hh * 64 + j];
        else if (j < 80) v = s[L::SGN + hh * 16 + (j - 64)];
        else if (j < 82) v = s[2 * hh + (j - 80)];
        (which ? dv : dk)[p * rb + o] = v;
    }
}

// host helpers ----------------------------------------------------------------------------------------------------
// n_rows ML8_4 SC=2 rows (656 B): random index / sign bytes, positive finite fp16 scales (exponent 14 or 15)
std::vector<uint8_t> gen_cache(size_t n_rows, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint8_t> h(n_rows * L::ROW);
    for (size_t i = 0; i < h.size() / 4; i++) {
        const uint32_t w = rng();
        memcpy(&h[i * 4], &w, 4);
    }
    for (size_t row = 0; row < n_rows; row++) {
        for (int b = 0; b < 4; b++) {
            uint8_t * blk = h.data() + row * L::ROW + (size_t) b * L::BLK;
            for (int s = 0; s < kSc; s++) {
                const uint32_t e = 14u + (rng() & 1u);
                const uint32_t m = rng() & 0x3FFu;
                const uint16_t bits = (uint16_t) ((e << 10) | m);
                memcpy(blk + 2 * s, &bits, sizeof(bits));
            }
        }
    }
    return h;
}

void fill_uniform(std::vector<float> & v, float lo, float hi, std::mt19937 & rng) {
    std::uniform_real_distribution<float> d(lo, hi);
    for (auto & x : v) x = d(rng);
}

// comma-separated list of positive integers; exits on malformed input
// HPB = 1 slab row of kv heads [g0, g0 + n) from one full (HPB = 2) cache row: n blocks of kHpb1Blk bytes, byte moves only
void repack_hpb1(const uint8_t * full, int g0, int n, uint8_t * dst) {
    for (int i = 0; i < n; i++) {
        const int g = g0 + i, b = g / 2, hh = g % 2;
        const uint8_t * blk = full + (size_t) b * L::BLK;
        uint8_t * d = dst + (size_t) i * kHpb1Blk;
        memcpy(d, blk + L::IDX + hh * 64, 64);        // index nibbles of head g
        memcpy(d + 64, blk + L::SGN + hh * 16, 16);   // sign bytes of head g
        memcpy(d + 80, blk + 2 * hh, 2);              // fp16 scale of head g (SC = 2: scales[hh])
        memset(d + 82, 0, kHpb1Blk - 82);
    }
}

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

// comma-separated wire names -> wire ids; exits on an unknown name
std::vector<int> parse_wires(const char * s) {
    std::vector<int> v;
    const std::string str(s);
    size_t pos = 0;
    while (true) {
        const size_t c = str.find(',', pos);
        const std::string tok = str.substr(pos, c == std::string::npos ? std::string::npos : c - pos);
        if (tok == "f32") v.push_back(0);
        else if (tok == "ml8_8") v.push_back(8);
        else if (tok == "ml8_6") v.push_back(6);
        else if (tok == "ml8_4") v.push_back(4);
        else {
            fprintf(stderr, "bad --wire name '%s'\n", tok.c_str());
            exit(1);
        }
        if (c == std::string::npos) break;
        pos = c + 1;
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

unsigned grid_for(size_t n) { return (unsigned) std::max<size_t>(1, (n + 255) / 256); }

ikf_attn_args mk_args(const float * q, const float * r, const float * sink, const float * gate, const void * kc, const void * vc,
                      const uint8_t * lk, const uint8_t * lv, const int32_t * pos, float * out, int nh, int nkvh, int nkv,
                      void * ws, size_t ws_bytes, const float * rel) {
    ikf_attn_args a{};
    a.q = q;
    a.r = r;
    a.sink = sink;
    a.gate = gate;
    a.rel_bias = rel;
    a.k_cache = kc;
    a.v_cache = vc;
    a.cap = nkv;
    a.is_swa = 0;
    a.window = kWindow;
    a.extent = kExtent;
    a.kv_fmt = IKF_KV_ML8_4;
    a.k_lut = lk;
    a.v_lut = lv;
    a.pos = pos;
    a.out = out;
    a.n_head = nh;
    a.n_head_kv = nkvh;
    a.hd = kHd;
    a.n_rel = kNRel;
    a.scale = 1.0f / sqrtf((float) kHd);
    a.ws = ws;
    a.ws_bytes = ws_bytes;
    a.kv_sc = kSc;
    a.ms = nullptr;
    a.multi = 0;
    a.seg_all = 0;
    a.prep = nullptr;
    return a;
}

struct Single {
    int T, nkv;
    double us;
    uint64_t hash;
    std::vector<float> out;
};

} // namespace

int main(int argc, char ** argv) {
    int iters = 50;
    std::vector<int> Ts = { 1, 4 };
    std::vector<int> nkvs = { 32768, 65536, 145408 };
    std::vector<int> h1s = { 4, 5, 6 };
    std::vector<int> wires = { 0, 8, 6, 4 };
    std::vector<int> split_mults = { 0 };
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--T") && i + 1 < argc) Ts = parse_list(argv[++i], "--T");
        else if (!strcmp(argv[i], "--nkv") && i + 1 < argc) nkvs = parse_list(argv[++i], "--nkv");
        else if (!strcmp(argv[i], "--h1") && i + 1 < argc) h1s = parse_list(argv[++i], "--h1");
        else if (!strcmp(argv[i], "--wire") && i + 1 < argc) wires = parse_wires(argv[++i]);
        else if (!strcmp(argv[i], "--split-mult") && i + 1 < argc) split_mults = parse_list(argv[++i], "--split-mult");
        else {
            fprintf(stderr, "usage: %s [--iters N] [--T list] [--nkv list] [--h1 list] [--wire list]\n", argv[0]);
            return 1;
        }
    }
    if (iters < 1) {
        fprintf(stderr, "--iters must be >= 1\n");
        return 1;
    }
    for (int T : Ts) {
        if (T < 1 || T > 4) {
            fprintf(stderr, "--T must be in 1..4 (single-sequence split path)\n");
            return 1;
        }
    }
    for (int m : split_mults) {
        if (m < 0 || m > 8) {
            fprintf(stderr, "--split-mult must be 0..8\n");
            return 1;
        }
    }
    for (int h1 : h1s) {
        if (h1 < 2 || h1 > 6 || (h1 % 2 != 0 && h1 != 5)) {
            fprintf(stderr, "--h1 must be even, or 5, in 2..6 (device 1 gets 8 - h1 kv heads)\n");
            return 1;
        }
    }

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

    // host inputs (same seeds as test-ikf-xdev-attn-bench.cpp for q, r, sink, gate, rel_bias)
    std::mt19937 rng(12345);
    std::vector<float> h_q(q_n), h_r(r_n), h_sink(sink_n), h_gate(out_n), h_rel((size_t) kExtent * kNRel);
    fill_uniform(h_q, -1.f, 1.f, rng);
    if (const char * qs = getenv("BENCH_QSCALE")) { const float f = (float) atof(qs); for (float & x : h_q) x *= f; }
    fill_uniform(h_r, -1.f, 1.f, rng);
    fill_uniform(h_sink, -1.f, 1.f, rng);
    fill_uniform(h_gate, -1.f, 1.f, rng);
    fill_uniform(h_rel, -0.1f, 0.1f, rng);
    uint8_t lutk[16], lutv[16];
    memcpy(lutk, kLut, 16);
    memcpy(lutv, kLut, 16);

    // full caches on the host (K seed 777, V seed 778): device 0 full cache, and the per-split slabs built from it
    const std::vector<uint8_t> hk = gen_cache((size_t) nkv_max, 777u);
    const std::vector<uint8_t> hv = gen_cache((size_t) nkv_max, 778u);

    size_t ws_max = 0, ws_xs_max = 0;
    for (int T : Ts)
        for (int nkv : nkvs) {
            ws_max = std::max(ws_max, ikf_attn_ws_bytes(T, kHead, kHd, nkv));
            ws_xs_max = std::max(ws_xs_max, ikf_attn_ws_bytes_xs(T, kHead, kHd, nkv));
        }

    // device 0: full inputs, full caches, single-card and combine buffers
    CHECK(hipSetDevice(kDev0));
    float *q0f = nullptr, *r0f = nullptr, *sink0f = nullptr, *gate0f = nullptr, *rel0 = nullptr, *out_single = nullptr,
          *out_xdev = nullptr, *ws0 = nullptr;
    uint8_t *k0f = nullptr, *v0f = nullptr, *lutk0 = nullptr, *lutv0 = nullptr;
    int32_t * pos0 = nullptr;
    CHECK(hipMalloc(&q0f, q_n * sizeof(float)));
    CHECK(hipMalloc(&r0f, r_n * sizeof(float)));
    CHECK(hipMalloc(&sink0f, sink_n * sizeof(float)));
    CHECK(hipMalloc(&gate0f, out_n * sizeof(float)));
    CHECK(hipMalloc(&rel0, h_rel.size() * sizeof(float)));
    CHECK(hipMalloc(&out_single, out_n * sizeof(float)));
    CHECK(hipMalloc(&out_xdev, out_n * sizeof(float)));
    CHECK(hipMalloc(&k0f, (size_t) nkv_max * L::ROW));
    CHECK(hipMalloc(&v0f, (size_t) nkv_max * L::ROW));
    CHECK(hipMalloc(&lutk0, 16));
    CHECK(hipMalloc(&lutv0, 16));
    CHECK(hipMalloc(&pos0, (size_t) T_max * sizeof(int32_t)));
    CHECK(hipMalloc(&ws0, ws_max));
    CHECK(hipMemcpy(q0f, h_q.data(), q_n * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(r0f, h_r.data(), r_n * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(sink0f, h_sink.data(), sink_n * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(gate0f, h_gate.data(), out_n * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(rel0, h_rel.data(), h_rel.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(lutk0, lutk, 16, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(lutv0, lutv, 16, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(k0f, hk.data(), (size_t) nkv_max * L::ROW, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(v0f, hv.data(), (size_t) nkv_max * L::ROW, hipMemcpyHostToDevice));

    // device 1: LUTs, rel_bias (per-split buffers are allocated per h1 below)
    CHECK(hipSetDevice(kDev1));
    float *rel1 = nullptr, *ws1 = nullptr;
    uint8_t *lutk1 = nullptr, *lutv1 = nullptr;
    CHECK(hipMalloc(&rel1, h_rel.size() * sizeof(float)));
    CHECK(hipMalloc(&lutk1, 16));
    CHECK(hipMalloc(&lutv1, 16));
    CHECK(hipMalloc(&ws1, ws_max));
    CHECK(hipMemcpy(rel1, h_rel.data(), h_rel.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(lutk1, lutk, 16, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(lutv1, lutv, 16, hipMemcpyHostToDevice));
    CHECK(hipDeviceSynchronize());

    // streams and events: device 0 owns the step timing; eq (device 0) and e1 (device 1) order the two halves
    CHECK(hipSetDevice(kDev0));
    hipStream_t s0;
    CHECK(hipStreamCreate(&s0));
    hipEvent_t e0s, e0e, eq;
    CHECK(hipEventCreate(&e0s));
    CHECK(hipEventCreate(&e0e));
    CHECK(hipEventCreate(&eq));
    CHECK(hipSetDevice(kDev1));
    hipStream_t s1;
    CHECK(hipStreamCreate(&s1));
    hipEvent_t e1, e1s, e1e;
    CHECK(hipEventCreate(&e1));
    CHECK(hipEventCreate(&e1s));
    CHECK(hipEventCreate(&e1e));

    auto sync_all = [&]() {
        CHECK(hipSetDevice(kDev0));
        CHECK(hipStreamSynchronize(s0));
        CHECK(hipSetDevice(kDev1));
        CHECK(hipStreamSynchronize(s1));
        CHECK(hipSetDevice(kDev0));
    };
    // best of 3 windows of iters calls, us per call; events on dev bracket each window, both streams drained at its end
    auto window_us = [&](int dev, hipStream_t st, hipEvent_t es, hipEvent_t ee, auto && f, bool & good) -> double {
        double best = 1e30;
        for (int win = 0; win < 3; win++) {
            CHECK(hipSetDevice(dev));
            CHECK(hipEventRecord(es, st));
            for (int i = 0; i < iters; i++) good = f() && good;
            CHECK(hipEventRecord(ee, st));
            CHECK(hipEventSynchronize(ee));
            sync_all();
            CHECK(hipSetDevice(dev));
            float ms = 0.f;
            CHECK(hipEventElapsedTime(&ms, es, ee));
            best = std::min(best, (double) ms * 1000.0 / iters);
        }
        return best;
    };

    printf("T,n_kv,h1,wire,us_single,us_split,speedup,us_dev0_only,us_dev1_chain,us_wire_only,bytes_pull,bytes_push,rel_rms,max_abs,hash_single,hash_split,split_mult,ns0,ns1\n");
    fflush(stdout);

    // single card: device 0, all 24 heads, all keys (once per (T, n_kv); the same for every split)
    std::vector<Single> singles;
    for (int T : Ts) {
        for (int nkv : nkvs) {
            if (T > nkv) continue;   // positions n_kv - T .. n_kv - 1 must be >= 0
            int ns = 0, kps = 0;
            if (!ikf_attn_split_plan(T, nkv, &ns, &kps)) {
                printf("# T=%d n_kv=%d ikf_attn_split_plan returned false, skipped\n", T, nkv);
                continue;
            }
            std::vector<int32_t> h_pos(T);
            for (int t = 0; t < T; t++) h_pos[t] = nkv - T + t;
            CHECK(hipSetDevice(kDev0));
            CHECK(hipMemcpy(pos0, h_pos.data(), T * sizeof(int32_t), hipMemcpyHostToDevice));
            ikf_attn_args a_single = mk_args(q0f, r0f, sink0f, gate0f, k0f, v0f, lutk0, lutv0, pos0, out_single, kHead,
                                             kKvHead, nkv, ws0, ws_max, rel0);
            bool good = ikf_attn(&a_single, T, nkv, s0);
            if (!good) {
                printf("# T=%d n_kv=%d ikf_attn returned false, skipped\n", T, nkv);
                continue;
            }
            CHECK(hipStreamSynchronize(s0));
            const double us = window_us(kDev0, s0, e0s, e0e, [&]() { return ikf_attn(&a_single, T, nkv, s0); }, good);
            std::vector<float> h_out((size_t) T * kHead * kHd);
            CHECK(hipMemcpy(h_out.data(), out_single, h_out.size() * sizeof(float), hipMemcpyDeviceToHost));
            singles.push_back(Single{ T, nkv, us, fnv1a_bits(h_out), h_out });
            if (!good) printf("# T=%d n_kv=%d single-card call returned false\n", T, nkv);
        }
    }

    // per h1: device 0 keeps kv heads [0, h1) (slab rows of rb0 bytes), device 1 keeps [h1, 8) (rows of rb1 bytes)
    for (int h1 : h1s) {
        const int nh0 = 3 * h1, kv1 = kKvHead - h1, nh1 = kHead - nh0;
        // h1 = 5: HPB = 1 slabs (kv_hpb = 1, one 88 B block per head); even h1: 2-head blocks as before
        const bool hpb1 = (h1 % 2) != 0;
        const size_t rb0 = hpb1 ? (size_t) h1 * kHpb1Blk : (size_t) (h1 / 2) * L::BLK;
        const size_t rb1 = hpb1 ? (size_t) kv1 * kHpb1Blk : (size_t) (kv1 / 2) * L::BLK;
        const size_t stage_max = stage_layout(T_max, nh1, 0).bytes, outb_max = out_bytes(T_max, nh1, 0);
        printf("# h1=%d: device 0 kv heads [0,%d) n_head %d (slab row %zu B), device 1 kv heads [%d,8) n_head %d (row %zu B)\n",
               h1, h1, nh0, rb0, h1, nh1, rb1);
        // kv_hpb 1 splits use the xs ws layout (stride IKF_DEC1_MAX_NS): own buffers, sized ws_xs_max
        void * ws0x = ws0, * ws1x = ws1;
        const std::vector<int> sm_list = hpb1 ? split_mults : std::vector<int>{ 0 };
        if (hpb1) {
            CHECK(hipSetDevice(kDev0));
            CHECK(hipMalloc(&ws0x, ws_xs_max));
            CHECK(hipSetDevice(kDev1));
            CHECK(hipMalloc(&ws1x, ws_xs_max));
        }

        // device 0 buffers of this split
        CHECK(hipSetDevice(kDev0));
        uint8_t *k0s = nullptr, *v0s = nullptr, *stage0 = nullptr, *outstage0 = nullptr;
        float *q0s = nullptr, *r0s = nullptr, *sink0s = nullptr, *gate0s = nullptr, *out0tmp = nullptr;
        CHECK(hipMalloc(&k0s, (size_t) nkv_max * rb0));
        CHECK(hipMalloc(&v0s, (size_t) nkv_max * rb0));
        CHECK(hipMalloc(&q0s, (size_t) T_max * nh0 * kHd * sizeof(float)));
        CHECK(hipMalloc(&r0s, (size_t) T_max * nh0 * kNRel * sizeof(float)));
        CHECK(hipMalloc(&sink0s, (size_t) T_max * nh0 * sizeof(float)));
        CHECK(hipMalloc(&gate0s, (size_t) T_max * nh0 * kHd * sizeof(float)));
        CHECK(hipMalloc(&out0tmp, (size_t) T_max * nh0 * kHd * sizeof(float)));
        CHECK(hipMalloc(&stage0, stage_max));
        CHECK(hipMalloc(&outstage0, outb_max));
        // device 1 buffers of this split
        CHECK(hipSetDevice(kDev1));
        uint8_t *k1s = nullptr, *v1s = nullptr, *stage1 = nullptr, *outpack1 = nullptr;
        float *q1 = nullptr, *out1 = nullptr;
        CHECK(hipMalloc(&k1s, (size_t) nkv_max * rb1));
        CHECK(hipMalloc(&v1s, (size_t) nkv_max * rb1));
        CHECK(hipMalloc(&q1, (size_t) T_max * nh1 * kHd * sizeof(float)));
        CHECK(hipMalloc(&out1, (size_t) T_max * nh1 * kHd * sizeof(float)));
        CHECK(hipMalloc(&stage1, stage_max));
        CHECK(hipMalloc(&outpack1, outb_max));

        // uploads: device 0 slab = heads [0, h1), device 1 slab = heads [h1, 8) (host repack, one H2D each)
        {
            // slab rows of kv heads [g0, g0 + n) of the full cache k (or v) into hs (rb bytes per row)
            auto slab = [&](const std::vector<uint8_t> & full, int g0, int n, size_t rb, std::vector<uint8_t> & hs) {
                for (size_t r = 0; r < (size_t) nkv_max; r++) {
                    if (hpb1) repack_hpb1(&full[r * L::ROW], g0, n, &hs[r * rb]);
                    else      memcpy(&hs[r * rb], &full[r * L::ROW + (size_t) (g0 / 2) * L::BLK], rb);
                }
            };
            std::vector<uint8_t> hs((size_t) nkv_max * rb0), hs1((size_t) nkv_max * rb1);
            slab(hk, 0, h1, rb0, hs);
            CHECK(hipSetDevice(kDev0));
            CHECK(hipMemcpy(k0s, hs.data(), hs.size(), hipMemcpyHostToDevice));
            slab(hv, 0, h1, rb0, hs);
            CHECK(hipMemcpy(v0s, hs.data(), hs.size(), hipMemcpyHostToDevice));
            slab(hk, h1, kv1, rb1, hs1);
            CHECK(hipSetDevice(kDev1));
            CHECK(hipMemcpy(k1s, hs1.data(), hs1.size(), hipMemcpyHostToDevice));
            slab(hv, h1, kv1, rb1, hs1);
            CHECK(hipMemcpy(v1s, hs1.data(), hs1.size(), hipMemcpyHostToDevice));
        }
        // device-0 head slices of the inputs, in the [T][n_head][...] layout of a 3 h1 head call (static: once)
        CHECK(hipSetDevice(kDev0));
        CHECK(hipMemcpy2D(q0s, nh0 * kHd * 4, q0f, kHead * kHd * 4, nh0 * kHd * 4, T_max, hipMemcpyDeviceToDevice));
        CHECK(hipMemcpy2D(r0s, nh0 * kNRel * 4, r0f, kHead * kNRel * 4, nh0 * kNRel * 4, T_max, hipMemcpyDeviceToDevice));
        CHECK(hipMemcpy2D(sink0s, nh0 * 4, sink0f, kHead * 4, nh0 * 4, T_max, hipMemcpyDeviceToDevice));
        CHECK(hipMemcpy2D(gate0s, nh0 * kHd * 4, gate0f, kHead * kHd * 4, nh0 * kHd * 4, T_max, hipMemcpyDeviceToDevice));
        CHECK(hipDeviceSynchronize());

        for (int T : Ts) {
            for (int nkv : nkvs) {
                if (T > nkv) continue;
                const Single * sg = nullptr;
                for (const Single & s : singles)
                    if (s.T == T && s.nkv == nkv) sg = &s;
                if (!sg) continue;   // single card skipped this (T, n_kv)

                std::vector<int32_t> h_pos(T);
                for (int t = 0; t < T; t++) h_pos[t] = nkv - T + t;
                CHECK(hipSetDevice(kDev0));
                CHECK(hipMemcpy(pos0, h_pos.data(), T * sizeof(int32_t), hipMemcpyHostToDevice));
              for (int sm : sm_list) {
                // device-0 split: n_head = 3 h1, n_head_kv = h1, cap = n_kv; its partials in ws0, its heads in out0tmp
                ikf_attn_args a0 = mk_args(q0s, r0s, sink0s, gate0s, k0s, v0s, lutk0, lutv0, pos0, out0tmp, nh0, h1, nkv,
                                           hpb1 ? ws0x : ws0, hpb1 ? ws_xs_max : ws_max, rel0);
                a0.kv_hpb = hpb1 ? 1 : 0;
                a0.kv_split_mult = hpb1 ? sm : 0;
                int ns0 = 0, kps0 = 0;
                ikf_attn_split_plan_xs(&a0, T, nkv, &ns0, &kps0);

                for (int w : wires) {
                    const StageLayout lay = stage_layout(T, nh1, w);
                    const size_t outb = out_bytes(T, nh1, w);
                    ikf_attn_args a1 = mk_args(q1, reinterpret_cast<const float *>(stage1 + lay.r),
                                               reinterpret_cast<const float *>(stage1 + lay.sink),
                                               reinterpret_cast<const float *>(stage1 + lay.gate), k1s, v1s, lutk1, lutv1,
                                               reinterpret_cast<const int32_t *>(stage1 + lay.pos), out1, nh1, kv1, nkv,
                                               hpb1 ? ws1x : ws1, hpb1 ? ws_xs_max : ws_max, rel1);
                    a1.kv_hpb = hpb1 ? 1 : 0;
                    a1.kv_split_mult = hpb1 ? sm : 0;
                    int ns1 = 0, kps1 = 0;
                    ikf_attn_split_plan_xs(&a1, T, nkv, &ns1, &kps1);
                    printf("# h1=%d T=%d n_kv=%d wire=%s split_mult=%d: device 0 ns=%d kps=%d, device 1 ns=%d kps=%d\n", h1, T,
                           nkv, wire_name(w), a1.kv_split_mult, ns0, kps0, ns1, kps1);
                    bool good = true;

                    // device 0: pack the device-1 slices into stage0, record eq
                    auto dev0_pack = [&]() {
                        CHECK(hipSetDevice(kDev0));
                        xh_pack_kernel<<<grid_for((size_t) T * nh1 * kBlk), 256, 0, s0>>>(q0f, kHead, nh0, stage0 + lay.q,
                                                                                            T, nh1, w);
                        CHECK(hipMemcpy2DAsync(stage0 + lay.r, nh1 * kNRel * 4, r0f + (size_t) nh0 * kNRel, kHead * kNRel * 4,
                                               nh1 * kNRel * 4, T, hipMemcpyDeviceToDevice, s0));
                        CHECK(hipMemcpy2DAsync(stage0 + lay.sink, nh1 * 4, sink0f + nh0, kHead * 4, nh1 * 4, T,
                                               hipMemcpyDeviceToDevice, s0));
                        CHECK(hipMemcpy2DAsync(stage0 + lay.gate, nh1 * kHd * 4, gate0f + (size_t) nh0 * kHd, kHead * kHd * 4,
                                               nh1 * kHd * 4, T, hipMemcpyDeviceToDevice, s0));
                        CHECK(hipMemcpyAsync(stage0 + lay.pos, pos0, (size_t) T * 4, hipMemcpyDeviceToDevice, s0));
                        CHECK(hipEventRecord(eq, s0));
                    };
                    // device 1: pull stage + new K/V rows, decode q, splits + combine, pack and push the output rows.
                    // waitq: order after eq (the full step); without it the staged inputs must already be valid.
                    auto dev1_chain = [&](bool waitq) -> bool {
                        bool g = true;
                        CHECK(hipSetDevice(kDev1));
                        if (waitq) CHECK(hipStreamWaitEvent(s1, eq, 0));
                        xh_copy_u32_kernel<<<grid_for(lay.bytes / 4), 256, 0, s1>>>(
                            reinterpret_cast<uint32_t *>(stage1), reinterpret_cast<const uint32_t *>(stage0), lay.bytes / 4);
                        if (hpb1)
                            xh_pull_rows_hpb1_kernel<<<grid_for((size_t) 2 * T * rb1), 256, 0, s1>>>(k1s, v1s, k0f, v0f, T,
                                                                                                     nkv - T, h1, kv1);
                        else
                            xh_pull_rows_kernel<<<grid_for((size_t) 2 * T * (rb1 / 4)), 256, 0, s1>>>(k1s, v1s, k0f, v0f, T,
                                                                                                      nkv - T, rb0, rb1);
                        xh_unpack_kernel<<<grid_for((size_t) T * nh1 * kBlk), 256, 0, s1>>>(stage1 + lay.q, q1, nh1, 0, T,
                                                                                             nh1, w);
                        g = ikf_attn_splits(&a1, T, nkv, 0, ns1, s1) && g;
                        g = ikf_attn_combine_only(&a1, T, nkv, s1) && g;
                        xh_pack_kernel<<<grid_for((size_t) T * nh1 * kBlk), 256, 0, s1>>>(out1, nh1, 0, outpack1, T, nh1, w);
                        xh_copy_u32_kernel<<<grid_for(outb / 4), 256, 0, s1>>>(reinterpret_cast<uint32_t *>(outstage0),
                                                                               reinterpret_cast<const uint32_t *>(outpack1),
                                                                               outb / 4);
                        CHECK(hipEventRecord(e1, s1));
                        return g;
                    };
                    // device 0: its own splits + combine into out0tmp, scatter into the output heads [0, 3 h1)
                    auto dev0_chain = [&]() -> bool {
                        bool g = true;
                        CHECK(hipSetDevice(kDev0));
                        g = ikf_attn_splits(&a0, T, nkv, 0, ns0, s0) && g;
                        g = ikf_attn_combine_only(&a0, T, nkv, s0) && g;
                        CHECK(hipMemcpy2DAsync(out_xdev, kHead * kHd * 4, out0tmp, nh0 * kHd * 4, nh0 * kHd * 4, T,
                                               hipMemcpyDeviceToDevice, s0));
                        return g;
                    };
                    // device 0: wait for device 1's output and scatter it into heads [3 h1, 24)
                    auto dev0_gather = [&]() {
                        CHECK(hipSetDevice(kDev0));
                        CHECK(hipStreamWaitEvent(s0, e1, 0));
                        xh_unpack_kernel<<<grid_for((size_t) T * nh1 * kBlk), 256, 0, s0>>>(outstage0, out_xdev, kHead, nh0, T,
                                                                                            nh1, w);
                    };
                    auto step_xdev = [&]() -> bool {
                        dev0_pack();
                        bool g = dev1_chain(true);
                        g = dev0_chain() && g;
                        dev0_gather();
                        return g;
                    };
                    auto step_dev1 = [&]() -> bool { return dev1_chain(false); };
                    auto step_dev0 = [&]() -> bool { return dev0_chain(); };
                    // wire only: pack, pull, unpack, pack the q-sized rows back as the output, push, unpack (no attention)
                    auto step_wire = [&]() -> bool {
                        dev0_pack();
                        CHECK(hipSetDevice(kDev1));
                        CHECK(hipStreamWaitEvent(s1, eq, 0));
                        xh_copy_u32_kernel<<<grid_for(lay.bytes / 4), 256, 0, s1>>>(
                            reinterpret_cast<uint32_t *>(stage1), reinterpret_cast<const uint32_t *>(stage0), lay.bytes / 4);
                        xh_unpack_kernel<<<grid_for((size_t) T * nh1 * kBlk), 256, 0, s1>>>(stage1 + lay.q, q1, nh1, 0, T,
                                                                                             nh1, w);
                        xh_pack_kernel<<<grid_for((size_t) T * nh1 * kBlk), 256, 0, s1>>>(q1, nh1, 0, outpack1, T, nh1, w);
                        xh_copy_u32_kernel<<<grid_for(outb / 4), 256, 0, s1>>>(reinterpret_cast<uint32_t *>(outstage0),
                                                                               reinterpret_cast<const uint32_t *>(outpack1),
                                                                               outb / 4);
                        CHECK(hipEventRecord(e1, s1));
                        dev0_gather();
                        return true;
                    };

                    // warmup (stage0 valid after the first full step), then one hashed step on a poisoned output
                    for (int i = 0; i < 2; i++) good = step_xdev() && good;
                    sync_all();
                    CHECK(hipSetDevice(kDev0));
                    CHECK(hipMemset(out_xdev, 0xFF, out_n * sizeof(float)));
                    good = step_xdev() && good;
                    sync_all();
                    std::vector<float> h_out((size_t) T * kHead * kHd);
                    CHECK(hipMemcpy(h_out.data(), out_xdev, h_out.size() * sizeof(float), hipMemcpyDeviceToHost));
                    const uint64_t hash_split = fnv1a_bits(h_out);

                    double num = 0.0, den = 0.0, max_abs = 0.0;
                    for (size_t i = 0; i < h_out.size(); i++) {
                        const double d = (double) h_out[i] - (double) sg->out[i];
                        num += d * d;
                        den += (double) sg->out[i] * (double) sg->out[i];
                        max_abs = std::max(max_abs, std::fabs(d));
                    }
                    const double rel_rms = den > 0.0 ? std::sqrt(num / den) : 0.0;
                    if (!good) printf("# h1=%d T=%d n_kv=%d wire=%s a call returned false\n", h1, T, nkv, wire_name(w));
                    if (hash_split != sg->hash && w == 0) {
                        if (hpb1) printf("# h1=%d T=%d n_kv=%d split_mult=%d: f32 hash differs (kv_hpb 1 is not bit-identical; see rel_rms)\n", h1, T, nkv, sm);
                        else      printf("# h1=%d T=%d n_kv=%d wire=f32 HASH MISMATCH\n", h1, T, nkv);
                    }

                    // timing: device 0 window for the full step, the single card, device 0 part; device 1 window for its chain
                    const double us_split = window_us(kDev0, s0, e0s, e0e, step_xdev, good);
                    const double us_dev1 = window_us(kDev1, s1, e1s, e1e, step_dev1, good);
                    const double us_dev0 = window_us(kDev0, s0, e0s, e0e, step_dev0, good);
                    const double us_wire = window_us(kDev0, s0, e0s, e0e, step_wire, good);
                    const size_t bytes_pull = lay.bytes + (size_t) 2 * T * rb1;
                    const size_t bytes_push = outb;
                    printf("%d,%d,%d,%s,%.1f,%.1f,%.3f,%.1f,%.1f,%.1f,%zu,%zu,%.3e,%.3e,%016llx,%016llx,%d,%d,%d\n", T, nkv, h1,
                           wire_name(w), sg->us, us_split, sg->us / us_split, us_dev0, us_dev1, us_wire, bytes_pull,
                           bytes_push, rel_rms, max_abs, (unsigned long long) sg->hash, (unsigned long long) hash_split,
                           hpb1 ? sm : 0, ns0, ns1);
                    fflush(stdout);
                    if (!good) printf("# h1=%d T=%d n_kv=%d wire=%s timed call returned false\n", h1, T, nkv, wire_name(w));
                }
              }
            }
        }

        // free this split's buffers
        if (hpb1) {
            CHECK(hipSetDevice(kDev0));
            CHECK(hipFree(ws0x));
            CHECK(hipSetDevice(kDev1));
            CHECK(hipFree(ws1x));
        }
        CHECK(hipSetDevice(kDev0));
        CHECK(hipFree(k0s));
        CHECK(hipFree(v0s));
        CHECK(hipFree(q0s));
        CHECK(hipFree(r0s));
        CHECK(hipFree(sink0s));
        CHECK(hipFree(gate0s));
        CHECK(hipFree(out0tmp));
        CHECK(hipFree(stage0));
        CHECK(hipFree(outstage0));
        CHECK(hipSetDevice(kDev1));
        CHECK(hipFree(k1s));
        CHECK(hipFree(v1s));
        CHECK(hipFree(q1));
        CHECK(hipFree(out1));
        CHECK(hipFree(stage1));
        CHECK(hipFree(outpack1));
    }

    CHECK(hipSetDevice(kDev0));
    CHECK(hipEventDestroy(e0s));
    CHECK(hipEventDestroy(e0e));
    CHECK(hipEventDestroy(eq));
    CHECK(hipStreamDestroy(s0));
    CHECK(hipSetDevice(kDev1));
    CHECK(hipEventDestroy(e1));
    CHECK(hipEventDestroy(e1s));
    CHECK(hipEventDestroy(e1e));
    CHECK(hipStreamDestroy(s1));
    return 0;
}
