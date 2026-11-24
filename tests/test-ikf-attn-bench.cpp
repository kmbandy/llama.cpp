// test-ikf-attn-bench.cpp -- standalone HIP microbenchmark of the Inkling fast-engine decode / verify attention
// (ikf_attn: split-KV kernel + combine) at long context. Not a ctest test. Needs the GPU; no sync-free guard, so run
// it by hand.
//
// Shapes of single-session decode / verify at depth: n_head 24, n_head_kv 8, hd 128, n_rel 16, KV format ML8_4 with
// kv_sc 2 (ikf_ml8_layout<2>: 164 B blocks, 656 B per cache row of 8 kv heads), full attention (is_swa 0, extent 1024,
// scale 1/sqrt(128), ms null, multi 0, seg_all 0, prep null). The T query tokens sit at the end of the context:
// positions n_kv - T .. n_kv - 1.
//
// Data is random but well formed (fixed seed): every fp16 block scale is positive and finite (in [0.5, 2)), index and
// sign bytes are arbitrary, the two 16-entry e4m3 LUTs are ascending finite positive codes. q, r, sink, gate are uniform
// in [-1, 1), rel_bias in [-0.1, 0.1). The cache is allocated once for the largest n_kv and smaller cases use a prefix.
//
// Build and run (cmake target under if (GGML_HIP) in tests/CMakeLists.txt):
//   cmake --build <build-dir> --target test-ikf-attn-bench
//   <build-dir>/bin/test-ikf-attn-bench [--iters 20] [--roof-gbs 640] [--T 1,4,5] [--nkv 8192,32768]
//
// Output: CSV, one line per (T, n_kv): us per call (min over 3 windows of --iters calls, after 3 warmup calls), GB/s
// over the K and V bytes read (2 * n_kv * 656), percent of --roof-gbs, and a checksum of out (sum and sum of |x| as
// double, taken after the warmup calls). Lines starting with '#' report the ikf_attn return value once per case; a
// case whose call returns false is reported and skipped.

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
using L = ikf_ml8_layout<kSc>;
static_assert(L::BLK == 164 && L::ROW == 656 && L::IDX == 4 && L::SGN == 132, "ML8_4 SC=2 layout");
static_assert(L::ROW == 4 * 164 && kKvHead * kHd == 4 * 256, "one cache row = 8 kv heads = 4 blocks of 256 values");

#define CHECK(x)                                                                                    \
    do {                                                                                            \
        hipError_t e_ = (x);                                                                        \
        if (e_ != hipSuccess) {                                                                     \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e_));              \
            exit(1);                                                                                \
        }                                                                                           \
    } while (0)

// 16 ascending finite positive e4m3 codes (0, 1/16, 1/8, 3/16, ..., 1.625). No NaN codes (0x7F / 0xFF never used).
// BENCH_LUT_SMALL=1: kLutSmall (e4m3 subnormals / small exponents, like fitted centroids)
const uint8_t kLutSmall[16] = { 0x00, 0x01, 0x02, 0x04, 0x06, 0x08, 0x0C, 0x10, 0x14, 0x18, 0x20, 0x28, 0x30, 0x34, 0x38, 0x3C };
const uint8_t kLut[16] = { 0x00, 0x18, 0x20, 0x24, 0x28, 0x2C, 0x30, 0x32, 0x34, 0x36, 0x38, 0x39, 0x3A, 0x3B, 0x3C, 0x3D };

// Fills n_rows cache rows at d_dst with random ML8_4 SC=2 rows. Staged through the host in chunks.
void fill_cache(uint8_t * d_dst, size_t n_rows, std::mt19937 & rng) {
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
                    // fp16 positive finite scale: exponent field 14 ([0.5, 1)) or 15 ([1, 2)), random 10-bit mantissa
                    const uint16_t bits = (uint16_t) (((14u + (rng() & 1u)) << 10) | (rng() & 0x3FFu));
                    memcpy(blk + 2 * s, &bits, sizeof(bits));   // little-endian host, as the device reads it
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

} // namespace

int main(int argc, char ** argv) {
    int iters = 20;
    double roof = 640.0;
    std::vector<int> Ts = { 1, 4, 5 };
    std::vector<int> nkvs = { 8192, 32768, 145408, 596000, 1000000 };
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--roof-gbs") && i + 1 < argc) roof = atof(argv[++i]);
        else if (!strcmp(argv[i], "--T") && i + 1 < argc) Ts = parse_list(argv[++i], "--T");
        else if (!strcmp(argv[i], "--nkv") && i + 1 < argc) nkvs = parse_list(argv[++i], "--nkv");
        else {
            fprintf(stderr, "usage: %s [--iters N] [--roof-gbs X] [--T list] [--nkv list]\n", argv[0]);
            return 1;
        }
    }
    if (iters < 1) {
        fprintf(stderr, "--iters must be >= 1\n");
        return 1;
    }

    int dev = 0;
    CHECK(hipGetDevice(&dev));
    hipDeviceProp_t prop;
    CHECK(hipGetDeviceProperties(&prop, dev));
    fprintf(stderr, "device: %s (%d CUs)\n", prop.gcnArchName, prop.multiProcessorCount);

    const int T_max = *std::max_element(Ts.begin(), Ts.end());
    const int nkv_max = *std::max_element(nkvs.begin(), nkvs.end());
    const size_t q_n = (size_t) T_max * kHead * kHd, r_n = (size_t) T_max * kHead * kNRel;
    const size_t sink_n = (size_t) T_max * kHead, out_n = (size_t) T_max * kHead * kHd;

    // Host data, fixed seed.
    std::mt19937 rng(12345);
    std::vector<float> h_q(q_n), h_r(r_n), h_sink(sink_n), h_gate(out_n), h_rel((size_t) kExtent * kNRel);
    fill_uniform(h_q, -1.f, 1.f, rng);
    if (const char * qs = getenv("BENCH_QSCALE")) { const float f = (float) atof(qs); for (float & x : h_q) x *= f; }   // peaked softmax
    fill_uniform(h_r, -1.f, 1.f, rng);
    fill_uniform(h_sink, -1.f, 1.f, rng);
    fill_uniform(h_gate, -1.f, 1.f, rng);
    fill_uniform(h_rel, -0.1f, 0.1f, rng);

    // Device buffers. The workspace is sized for the largest (T, n_kv) pair.
    size_t ws_max = 0;
    for (int T : Ts)
        for (int nkv : nkvs) ws_max = std::max(ws_max, ikf_attn_ws_bytes(T, kHead, kHd, nkv));

    float *d_q = nullptr, *d_r = nullptr, *d_sink = nullptr, *d_gate = nullptr, *d_rel = nullptr, *d_out = nullptr;
    float * d_ws = nullptr;
    uint8_t *d_k = nullptr, *d_v = nullptr, *d_lut_k = nullptr, *d_lut_v = nullptr;
    int32_t * d_pos = nullptr;
    CHECK(hipMalloc(&d_q, q_n * sizeof(float)));
    CHECK(hipMalloc(&d_r, r_n * sizeof(float)));
    CHECK(hipMalloc(&d_sink, sink_n * sizeof(float)));
    CHECK(hipMalloc(&d_gate, out_n * sizeof(float)));
    CHECK(hipMalloc(&d_rel, h_rel.size() * sizeof(float)));
    CHECK(hipMalloc(&d_out, out_n * sizeof(float)));
    CHECK(hipMalloc(&d_ws, ws_max));
    CHECK(hipMalloc(&d_k, (size_t) nkv_max * L::ROW));
    CHECK(hipMalloc(&d_v, (size_t) nkv_max * L::ROW));
    CHECK(hipMalloc(&d_lut_k, 16));
    CHECK(hipMalloc(&d_lut_v, 16));
    CHECK(hipMalloc(&d_pos, (size_t) T_max * sizeof(int32_t)));

    CHECK(hipMemcpy(d_q, h_q.data(), q_n * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_r, h_r.data(), r_n * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_sink, h_sink.data(), sink_n * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_gate, h_gate.data(), out_n * sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_rel, h_rel.data(), h_rel.size() * sizeof(float), hipMemcpyHostToDevice));
    const bool lut_small = getenv("BENCH_LUT_SMALL") && atoi(getenv("BENCH_LUT_SMALL")) != 0;
    uint8_t lutk[16], lutv[16];
    memcpy(lutk, lut_small ? kLutSmall : kLut, 16);
    memcpy(lutv, lut_small ? kLutSmall : kLut, 16);
    // BENCH_LUT_K / BENCH_LUT_V: 16-byte LUT files (e.g. the turbo-fp8 registry l5_k.bin / l5_v.bin)
    for (int w = 0; w < 2; w++) {
        const char * f = getenv(w == 0 ? "BENCH_LUT_K" : "BENCH_LUT_V");
        if (!f) continue;
        FILE * fp = fopen(f, "rb");
        if (!fp || fread(w == 0 ? lutk : lutv, 1, 16, fp) != 16) { fprintf(stderr, "cannot read LUT %s\n", f); return 1; }
        fclose(fp);
    }
    CHECK(hipMemcpy(d_lut_k, lutk, 16, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_lut_v, lutv, 16, hipMemcpyHostToDevice));
    fill_cache(d_k, (size_t) nkv_max, rng);
    fill_cache(d_v, (size_t) nkv_max, rng);

    hipStream_t st;
    CHECK(hipStreamCreate(&st));
    hipEvent_t e0, e1;
    CHECK(hipEventCreate(&e0));
    CHECK(hipEventCreate(&e1));

    std::vector<float> h_out(out_n);
    printf("T,n_kv,us_per_call,gbs,pct_roof,checksum_sum,checksum_abs\n");
    fflush(stdout);

    for (int T : Ts) {
        for (int nkv : nkvs) {
            if (T > nkv) continue;   // positions n_kv - T .. n_kv - 1 must be >= 0

            std::vector<int32_t> h_pos(T);
            for (int t = 0; t < T; t++) h_pos[t] = nkv - T + t;
            CHECK(hipMemcpy(d_pos, h_pos.data(), T * sizeof(int32_t), hipMemcpyHostToDevice));

            ikf_attn_args a{};
            a.q = d_q;
            a.r = d_r;
            a.sink = d_sink;
            a.gate = d_gate;
            a.rel_bias = d_rel;
            a.k_cache = d_k;
            a.v_cache = d_v;
            static const bool bench_swa = getenv("BENCH_SWA") && atoi(getenv("BENCH_SWA")) != 0;   // SWA ring: cap 2048
            a.cap = bench_swa ? (nkv < 2048 ? nkv : 2048) : nkv;
            a.is_swa = bench_swa ? 1 : 0;
            a.window = kWindow;
            a.extent = kExtent;
            a.kv_fmt = IKF_KV_ML8_4;
            a.k_lut = d_lut_k;
            a.v_lut = d_lut_v;
            a.pos = d_pos;
            a.out = d_out;
            a.n_head = kHead;
            a.n_head_kv = kKvHead;
            a.hd = kHd;
            a.n_rel = kNRel;
            a.scale = 1.0f / sqrtf((float) kHd);
            a.ws = d_ws;
            a.ws_bytes = ikf_attn_ws_bytes(T, kHead, kHd, nkv);
            a.kv_sc = kSc;
            a.ms = nullptr;
            a.multi = 0;
            a.seg_all = 0;
            a.prep = nullptr;

            // warmup: 3 calls; the first one reports the return value
            const bool first = ikf_attn(&a, T, nkv, st);
            printf("# T=%d n_kv=%d ikf_attn returned %s\n", T, nkv, first ? "true" : "false");
            fflush(stdout);
            if (!first) continue;
            bool ok = true;
            for (int i = 0; i < 2; i++) ok = ikf_attn(&a, T, nkv, st) && ok;
            CHECK(hipStreamSynchronize(st));
            if (!ok) {
                printf("# T=%d n_kv=%d warmup call returned false, skipped\n", T, nkv);
                continue;
            }

            CHECK(hipMemcpy(h_out.data(), d_out, (size_t) T * kHead * kHd * sizeof(float), hipMemcpyDeviceToHost));
            double sum = 0.0, abs_sum = 0.0;
            uint64_t hbits = 1469598103934665603ull;   // FNV-1a over the raw output bits
            for (size_t i = 0; i < h_out.size(); i++) { uint32_t u; memcpy(&u, &h_out[i], 4); hbits = (hbits ^ u) * 1099511628211ull; }
            for (size_t i = 0; i < (size_t) T * kHead * kHd; i++) {
                sum += (double) h_out[i];
                abs_sum += std::fabs((double) h_out[i]);
            }

            double best_us = 1e30;
            for (int win = 0; win < 3 && ok; win++) {
                CHECK(hipEventRecord(e0, st));
                for (int i = 0; i < iters; i++) ok = ikf_attn(&a, T, nkv, st) && ok;
                CHECK(hipEventRecord(e1, st));
                CHECK(hipEventSynchronize(e1));
                float ms = 0.f;
                CHECK(hipEventElapsedTime(&ms, e0, e1));
                best_us = std::min(best_us, (double) ms * 1000.0 / iters);
            }
            if (!ok) {
                printf("# T=%d n_kv=%d timed call returned false, skipped\n", T, nkv);
                continue;
            }

            const double bytes = 2.0 * (double) nkv * (double) L::ROW;
            const double gbs = bytes / (best_us * 1e3);   // bytes / (us * 1e-6) / 1e9
            printf("%d,%d,%.1f,%.1f,%.1f,%.9e,%016llx\n", T, nkv, best_us, gbs, 100.0 * gbs / roof, sum, (unsigned long long) hbits);
            fflush(stdout);
        }
    }

    CHECK(hipEventDestroy(e0));
    CHECK(hipEventDestroy(e1));
    CHECK(hipStreamDestroy(st));
    CHECK(hipFree(d_q));
    CHECK(hipFree(d_r));
    CHECK(hipFree(d_sink));
    CHECK(hipFree(d_gate));
    CHECK(hipFree(d_rel));
    CHECK(hipFree(d_out));
    CHECK(hipFree(d_ws));
    CHECK(hipFree(d_k));
    CHECK(hipFree(d_v));
    CHECK(hipFree(d_lut_k));
    CHECK(hipFree(d_lut_v));
    CHECK(hipFree(d_pos));
    return 0;
}
