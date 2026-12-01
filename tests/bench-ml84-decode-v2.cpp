// bench-ml84-decode-v2: HIP micro-benchmark for the RDNA4 ML8_4 decode kernel rdna4_gemm_ml84_decode_v2
// (ggml/src/ggml-cuda/aiter-integration/rdna4_fp8_gemm/gemm_ml84_decode_v2.{h,hip}) against the engine's ML8 GEMV
// (ikf_gemv_multi, ggml/src/ggml-cuda/inkling/ik-gemv.cu, IKF_W_ML8 layout).
//
// Shapes (N, K): head 200064x2304, gate_up 13824x2304, down 2304x6912, qkv 6144x2304. M in {1, 4, 7, 8}.
// For the v2 kernel: n_splits is the production caller's choice (ml8.cu ~4290-4320: n_splits =
// ml84_v2_splits_for_m(rdna4_ml84_trfeed_splitk_default_splits(N, K), M)), replicated below, PLUS a sweep over
// {1, 2, 4, 8} (the heuristic value is added to the sweep when it is not already in it).
//
// Timing: before each timed launch a memset of a 256 MB scratch buffer (BENCH_FLUSH_MB) flushes the 64 MB Infinity
// Cache; each launch is bracketed by hipEvents; median over BENCH_ITERS (default 20) timed launches after 3 warm-ups.
//
// Output (stdout): CSV lines
//   shape,M,n_splits,us_median,GBps            (v2 kernel; bytes = N*K/2 + K/64*16 + K/64*N*4 + M*K)
//   shape,M,ml8,us_median,GBps                 (ikf_gemv_multi ML8 GEMV; bytes = rows*K + rows*K/32*2 + T*K*4)
// Comment lines start with '#': heuristic n_splits, declined launches, best n_splits per (shape, M).
// A declined v2 launch (returns false) prints a '#' line and no CSV row. n_splits=8 needs the scratch split capacity
// of 8 (MT_ML8_4_V2_KS_MAX=8); this bench sets it to 8 unless the caller already set it.
//
// Data is random but valid: B_nib bytes arbitrary; lut = finite e4m3 bytes (0x7F/0xFF avoided); b_scale_g and
// a_scale positive finite fp32; A = finite e4m3 bytes; ML8 weights: finite e4m3 + positive fp16 scales.
// Layout correctness of the numerics is irrelevant for timing; buffer sizes match what the kernels read.
//
// Build and run by hand (needs the GPU, not a ctest):
//   cmake --build <build> --target bench-ml84-decode-v2 -j
//   HIP_VISIBLE_DEVICES=<R9700 index> <build>/bin/bench-ml84-decode-v2 | tee ml84_decode_v2.csv
// Env: BENCH_ITERS (default 20), BENCH_FLUSH_MB (default 256). Note MT_ML8_4_DECODE_V2_KS overrides n_splits for
// the v2 kernel (the bench warns if it is set).

#include "../ggml/src/ggml-cuda/aiter-integration/rdna4_fp8_gemm/gemm_ml84_decode_v2.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#define HCHECK(e) do { hipError_t _e = (e); if (_e != hipSuccess) { \
    std::fprintf(stderr, "HIP error '%s' at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); std::exit(1); } } while (0)

// Mirror of ikf_seg / ikf_gemv_multi (inkling/inkling-fast.h). Same layout (static_assert'd in ik-gemv.cu against
// rfp_seg); declared here so the bench does not pull in the whole inkling header set. C++ linkage, as in the header.
struct ikf_seg {
    const void * W;      int wtype;  int rows;  int K;
    const float * x;     int x_ld;
    float * y;           int y_ld;
    int accumulate;
};
static constexpr int IKF_W_ML8_ = 2;
extern "C" bool ikf_gemv_multi(const struct ikf_seg * segs, int n_seg, int T, hipStream_t st);

// gemm_capi.h: the prod split-K heuristic; used only as a cross-check of the replica below.
extern "C" int rdna4_ml84_trfeed_splitk_default_splits(int N, int K);

namespace {

struct shape_desc { const char * name; int N; int K; };

const shape_desc SHAPES[] = {
    { "head",    200064, 2304 },
    { "gate_up", 13824,  2304 },
    { "down",    2304,   6912 },
    { "qkv",     6144,   2304 },
};
const int MS[] = { 1, 4, 7, 8 };
const int M_PAD = 32;            // production decode M_pad (ml8.cu nopad path asserts M_pad == 32)

// Caller heuristic, replicated from ml8.cu:
//   n_splits = ml84_v2_splits_for_m(rdna4_ml84_trfeed_splitk_default_splits(N, K), M)
// rdna4_ml84_trfeed_splitk_default_splits (gemm_ml84_prod.hip): BN = 128, QK_ML8 = 64.
//   nwg = N / 128; if nwg >= 128 -> 1; else want = round(160 / nwg), capped at max(1, (K/64)/2) and at 8.
// ml84_v2_splits_for_m: M <= 1 -> splits; else max(1, splits / MT_ML8_4_V2_MSPLIT_DIV) (default div 2).
int heuristic_default_splits(int N, int K) {
    const int BN = 128, QK = 64;
    if (N <= 0 || K <= 0) return 1;
    const int nwg = N / BN, ng = K / QK;
    if (nwg <= 0 || ng <= 0) return 1;
    if (nwg >= 128) return 1;
    const int want = (160 + nwg / 2) / nwg;
    int max_splits = std::max(1, ng / 2);
    if (max_splits > 8) max_splits = 8;
    return std::min(std::max(want, 1), max_splits);
}

int heuristic_splits_for_m(int N, int K, int M) {
    const char * e = std::getenv("MT_ML8_4_V2_MSPLIT_DIV");
    const int div = e ? std::max(1, std::atoi(e)) : 2;
    const int splits = heuristic_default_splits(N, K);
    if (M <= 1 || div <= 1) return splits;
    return std::max(1, splits / div);
}

uint64_t xs_state = 0x9E3779B97F4A7C15ull;
uint8_t rnd_byte() {
    xs_state ^= xs_state << 13; xs_state ^= xs_state >> 7; xs_state ^= xs_state << 17;
    return (uint8_t) (xs_state >> 24);
}
// finite e4m3 byte: avoid the NaN encodings 0x7F / 0xFF
uint8_t rnd_e4m3() {
    uint8_t b = rnd_byte();
    if ((b & 0x7f) == 0x7f) b &= 0xfe;
    return b;
}
float rnd_unit(float lo, float hi) {
    return lo + (hi - lo) * (float) (rnd_byte() / 255.0);
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? -1.0 : v[v.size() / 2];
}

// Runs `launch` `warm + iters` times, each preceded by a flush memset; returns median us, or -1 if the launch declined.
template <class F>
double time_us(F launch, void * flush, size_t flush_bytes, int iters, int warm, bool & ok) {
    std::vector<double> t;
    for (int it = 0; it < warm + iters; ++it) {
        if (flush) HCHECK(hipMemset(flush, it & 0xff, flush_bytes));
        hipEvent_t e0, e1;
        HCHECK(hipEventCreate(&e0));
        HCHECK(hipEventCreate(&e1));
        HCHECK(hipEventRecord(e0, 0));
        const bool launched = launch();
        HCHECK(hipEventRecord(e1, 0));
        HCHECK(hipEventSynchronize(e1));
        if (!launched) { ok = false; HCHECK(hipEventDestroy(e0)); HCHECK(hipEventDestroy(e1)); return -1.0; }
        float ms = 0.0f;
        HCHECK(hipEventElapsedTime(&ms, e0, e1));
        HCHECK(hipEventDestroy(e0));
        HCHECK(hipEventDestroy(e1));
        if (it >= warm) t.push_back((double) ms * 1000.0);
    }
    ok = true;
    return median(t);
}

} // namespace

int main() {
    // n_splits=8 needs the persistent split-K scratch sized for 8 partials. Read once at first scratch allocation,
    // so set it before any launch. Respect an explicit user setting.
    setenv("MT_ML8_4_V2_KS_MAX", "8", /*overwrite=*/0);
    if (std::getenv("MT_ML8_4_DECODE_V2_KS")) {
        std::fprintf(stderr, "warning: MT_ML8_4_DECODE_V2_KS is set; it overrides n_splits for the v2 kernel\n");
    }

    const int iters = [] { const char * e = std::getenv("BENCH_ITERS");   return e ? std::atoi(e) : 20; }();
    const int flush_mb = [] { const char * e = std::getenv("BENCH_FLUSH_MB"); return e ? std::atoi(e) : 256; }();
    const int warm = 3;
    const size_t flush_bytes = (size_t) flush_mb << 20;
    void * flush = nullptr;
    if (flush_bytes) HCHECK(hipMalloc(&flush, flush_bytes));

    std::printf("shape,M,n_splits,us_median,GBps\n");
    std::fflush(stdout);

    for (const shape_desc & sh : SHAPES) {
        const int N = sh.N, K = sh.K;
        const int KG = K / 64;   // K-groups (QK_ML8 = 64)
        if (N % 16 != 0 || K % 64 != 0 || N > ml84_decode_v2_max_n()) {
            std::fprintf(stderr, "# skip %s: shape outside the kernel's contract\n", sh.name);
            continue;
        }

        // ---- v2 operands: B_nib [N*K/2], lut [KG][16], b_scale_g [KG][N] fp32, A [M_PAD][K] fp8, a_scale [M_PAD], C [M_PAD][N]
        const size_t b_nib_bytes = (size_t) N * K / 2;
        const size_t lut_bytes   = (size_t) KG * 16;
        const size_t bsc_bytes   = (size_t) KG * N * sizeof(float);
        const size_t a_bytes     = (size_t) M_PAD * K;
        const size_t as_bytes    = (size_t) M_PAD * sizeof(float);
        const size_t c_bytes     = (size_t) M_PAD * N * sizeof(float);

        {
            std::vector<uint8_t> h_b(b_nib_bytes);
            for (auto & v : h_b) v = rnd_byte();
            std::vector<uint8_t> h_lut(lut_bytes);
            for (auto & v : h_lut) v = rnd_e4m3();
            std::vector<float> h_bs(KG * (size_t) N);
            for (auto & v : h_bs) v = rnd_unit(0.01f, 0.1f);
            std::vector<uint8_t> h_a(a_bytes);
            for (auto & v : h_a) v = rnd_e4m3();
            std::vector<float> h_as(M_PAD);
            for (auto & v : h_as) v = rnd_unit(0.5f, 2.0f);

            uint8_t * b_nib = nullptr, * lut = nullptr, * a = nullptr;
            float * bsc = nullptr, * as = nullptr, * c = nullptr;
            HCHECK(hipMalloc(&b_nib, b_nib_bytes));
            HCHECK(hipMalloc(&lut, lut_bytes));
            HCHECK(hipMalloc(&bsc, bsc_bytes));
            HCHECK(hipMalloc(&a, a_bytes));
            HCHECK(hipMalloc(&as, as_bytes));
            HCHECK(hipMalloc(&c, c_bytes));
            HCHECK(hipMemcpy(b_nib, h_b.data(), b_nib_bytes, hipMemcpyHostToDevice));
            HCHECK(hipMemcpy(lut, h_lut.data(), lut_bytes, hipMemcpyHostToDevice));
            HCHECK(hipMemcpy(bsc, h_bs.data(), bsc_bytes, hipMemcpyHostToDevice));
            HCHECK(hipMemcpy(a, h_a.data(), a_bytes, hipMemcpyHostToDevice));
            HCHECK(hipMemcpy(as, h_as.data(), as_bytes, hipMemcpyHostToDevice));
            HCHECK(hipMemset(c, 0, c_bytes));

            // ---- ML8 comparison operands: W [N][K] e4m3 then [N][K/32] fp16 scales; x [16][K] f32; y [16][N] f32
            const size_t w_bytes = (size_t) N * K + (size_t) N * (K / 32) * 2;
            std::vector<uint8_t> h_w(w_bytes);
            for (size_t i = 0; i < (size_t) N * K; ++i) h_w[i] = rnd_e4m3();
            uint16_t * sc = reinterpret_cast<uint16_t *>(h_w.data() + (size_t) N * K);
            for (size_t i = 0; i < (size_t) N * (K / 32); ++i) {
                const int e = -8 + (int) (rnd_byte() % 6);   // positive fp16 scale 2^e, e in [-8, -3]
                sc[i] = (uint16_t) ((e + 15) << 10);
            }
            std::vector<float> h_x((size_t) 16 * K);
            for (auto & v : h_x) v = rnd_unit(-1.0f, 1.0f);

            void * w = nullptr;
            float * x = nullptr, * y = nullptr;
            HCHECK(hipMalloc(&w, w_bytes));
            HCHECK(hipMemcpy(w, h_w.data(), w_bytes, hipMemcpyHostToDevice));
            HCHECK(hipMalloc(&x, h_x.size() * sizeof(float)));
            HCHECK(hipMemcpy(x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice));
            HCHECK(hipMalloc(&y, (size_t) 16 * N * sizeof(float)));

            // ---- v2 splits: production heuristic + sweep {1,2,4,8}
            const int heur_full = heuristic_default_splits(N, K);
            const int cross = rdna4_ml84_trfeed_splitk_default_splits(N, K);
            if (cross != heur_full) {
                std::fprintf(stderr, "# WARNING %s: replica heuristic %d != rdna4_ml84_trfeed_splitk_default_splits %d\n",
                             sh.name, heur_full, cross);
            }
            for (int M : MS) {
                const int heur = heuristic_splits_for_m(N, K, M);
                std::set<int> sweep = { 1, 2, 4, 8, heur };
                std::printf("# %s M=%d heuristic n_splits=%d (fill-law floor: effective ks=%s)\n", sh.name, M, heur,
                            heur >= 8 ? "8" : heur >= 4 ? "4" : heur >= 2 ? "2" : "1");
                std::fflush(stdout);

                const size_t bytes = (size_t) N * K / 2 + (size_t) KG * 16 + (size_t) KG * N * 4 + (size_t) M * K;

                double best_us = -1.0;
                int best_ns = 0;
                for (int ns : sweep) {
                    bool ok = false;
                    const double us = time_us([&] {
                        return rdna4_gemm_ml84_decode_v2(M, a, b_nib, lut, c, as, bsc, M_PAD, N, K, ns, /*stream=*/0);
                    }, flush, flush_bytes, iters, warm, ok);
                    if (!ok) {
                        std::printf("# %s M=%d n_splits=%d DECLINED by rdna4_gemm_ml84_decode_v2 (check MT_ML8_4_V2_KS_MAX)\n",
                                    sh.name, M, ns);
                        std::fflush(stdout);
                        continue;
                    }
                    HCHECK(hipDeviceSynchronize());
                    const double gbps = (double) bytes / (us * 1e-6) / 1e9;
                    std::printf("%s,%d,%d,%.2f,%.1f%s\n", sh.name, M, ns, us, gbps, ns == heur ? ",heuristic" : "");
                    std::fflush(stdout);
                    if (best_us < 0.0 || us < best_us) { best_us = us; best_ns = ns; }
                }
                if (best_us >= 0.0) {
                    std::printf("# best %s M=%d: n_splits=%d %.2f us (heuristic n_splits=%d)\n",
                                sh.name, M, best_ns, best_us, heur);
                }
            }

            // ---- ML8 GEMV (engine), same shapes, T = M
            for (int M : MS) {
                ikf_seg seg{};
                seg.W = w;
                seg.wtype = IKF_W_ML8_;
                seg.rows = N;
                seg.K = K;
                seg.x = x;
                seg.x_ld = K;
                seg.y = y;
                seg.y_ld = N;
                seg.accumulate = 0;
                const size_t bytes = (size_t) N * K + (size_t) N * (K / 32) * 2 + (size_t) M * K * 4;
                bool ok = false;
                const double us = time_us([&] {
                    return ikf_gemv_multi(&seg, 1, M, /*stream=*/0);
                }, flush, flush_bytes, iters, warm, ok);
                if (!ok) {
                    std::printf("# %s M=%d ml8 DECLINED by ikf_gemv_multi\n", sh.name, M);
                    std::fflush(stdout);
                    continue;
                }
                HCHECK(hipDeviceSynchronize());
                const double gbps = (double) bytes / (us * 1e-6) / 1e9;
                std::printf("%s,%d,ml8,%.2f,%.1f\n", sh.name, M, us, gbps);
                std::fflush(stdout);
            }

            HCHECK(hipFree(b_nib));
            HCHECK(hipFree(lut));
            HCHECK(hipFree(bsc));
            HCHECK(hipFree(a));
            HCHECK(hipFree(as));
            HCHECK(hipFree(c));
            HCHECK(hipFree(w));
            HCHECK(hipFree(x));
            HCHECK(hipFree(y));
        }
    }

    if (flush) HCHECK(hipFree(flush));
    return 0;
}
