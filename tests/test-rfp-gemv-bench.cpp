// rfp_gemv_wmma micro-benchmark on the Inkling-2 dense segment shapes (ML8 weights): qkv fused (q, gate, rel, sink, k, v,
// K = 2304) and wo (2304 x K = 3072), at T in {2, 4, 16, 20, 32}. T = 1 is not covered: rfp_gemv_wmma takes T >= 2 (the
// scalar path serves T = 1). Not a ctest (needs the GPU). Build and run by hand:
//   cmake --build <build> --target test-rfp-gemv-bench -j
//   HIP_VISIBLE_DEVICES=<R9700 index> <build>/bin/test-rfp-gemv-bench                 # old kernel (default)
//   HIP_VISIBLE_DEVICES=<idx> IKF_GEMV_V5=1 <build>/bin/test-rfp-gemv-bench            # V5, PF=1 NT=1
//   HIP_VISIBLE_DEVICES=<idx> IKF_GEMV_V5=1 IKF_GEMV_V5_PF=0 <build>/bin/...           # V5 without the prefetch
//   HIP_VISIBLE_DEVICES=<idx> IKF_GEMV_V5=1 IKF_GEMV_V5_NT=0 <build>/bin/...           # V5 without NT weight loads
// One configuration per process (the GEMV reads its env once). Each timed launch is preceded by a memset of a 256 MB
// scratch buffer (BENCH_FLUSH_MB) so the weights come from DRAM, not the 64 MB Infinity Cache, as in the model.
// Output: one CSV line per (shape, T): config,shape,T,rows,us_median,GBps,hash. Equal hash across configs = bit-identical.

#include "../ggml/src/ggml-cuda/rdna4-fast/rfp.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define HCHECK(e) do { hipError_t _e = (e); if (_e != hipSuccess) { \
    std::fprintf(stderr, "HIP error '%s' at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); std::exit(1); } } while (0)
#define CHECK(c) do { if (!(c)) { \
    std::fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #c, __FILE__, __LINE__); std::exit(1); } } while (0)

struct seg_desc { const char * name; int rows; int K; };
struct shape_desc { const char * name; std::vector<seg_desc> segs; };

struct dev_seg {
    void * W = nullptr;     // ML8: [rows][K] e4m3, then [rows][K/32] fp16 scales (rfp_ml8_repack layout)
    float * y = nullptr;    // [32][rows]
    size_t w_bytes = 0;
};

static uint8_t rand_e4m3(std::mt19937 & g) {
    uint8_t b = (uint8_t) g();
    if ((b & 0x7f) == 0x7f) b &= 0xfe;               // e4m3 NaN encodings (0x7f, 0xff) -> finite neighbours
    return b;
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}

int main() {
    const int    flush_mb = [] { const char * e = getenv("BENCH_FLUSH_MB"); return e ? atoi(e) : 256; }();
    const int    iters    = [] { const char * e = getenv("BENCH_ITERS");    return e ? atoi(e) : 30; }();
    const char * v5e      = getenv("IKF_GEMV_V5");
    const bool   v5       = v5e && atoi(v5e) == 1;
    const char * pfe      = getenv("IKF_GEMV_V5_PF");
    const char * nte      = getenv("IKF_GEMV_V5_NT");
    const std::string config = v5 ? std::string("v5_pf") + (!pfe || atoi(pfe) ? "1" : "0") +
                                    "_nt" + (!nte || atoi(nte) ? "1" : "0")
                                  : std::string("old");

    const std::vector<shape_desc> shapes = {
        { "qkv_fused", { { "q", 3072, 2304 }, { "gate", 3072, 2304 }, { "rel", 384, 2304 }, { "sink", 24, 2304 },
                         { "k", 1024, 2304 }, { "v", 1024, 2304 } } },
        { "wo",        { { "wo", 2304, 3072 } } },
    };
    const int Ts[] = { 2, 4, 16, 20, 32 };
    const int TMAX = 32;

    void * flush = nullptr;
    const size_t flush_bytes = (size_t) flush_mb << 20;
    if (flush_bytes) HCHECK(hipMalloc(&flush, flush_bytes));

    std::mt19937 gen(12345);
    std::uniform_real_distribution<float> unif(-1.0f, 1.0f);
    std::uniform_int_distribution<int> escale(-8, -3);

    for (const shape_desc & sh : shapes) {
        // activations shared by the segments of the launch: [TMAX][K] (K equal across the segments of a shape)
        const int K = sh.segs[0].K;
        std::vector<float> xh((size_t) TMAX * K);
        for (float & v : xh) v = unif(gen);
        float * x = nullptr;
        HCHECK(hipMalloc(&x, xh.size() * sizeof(float)));
        HCHECK(hipMemcpy(x, xh.data(), xh.size() * sizeof(float), hipMemcpyHostToDevice));

        std::vector<dev_seg> dsegs(sh.segs.size());
        std::vector<rfp_seg> segs(sh.segs.size());
        for (size_t i = 0; i < sh.segs.size(); ++i) {
            const seg_desc & sd = sh.segs[i];
            dev_seg & d = dsegs[i];
            d.w_bytes = (size_t) sd.rows * sd.K + (size_t) sd.rows * (sd.K / 32) * 2;
            std::vector<uint8_t> wh(d.w_bytes);
            for (size_t k = 0; k < (size_t) sd.rows * sd.K; ++k) wh[k] = rand_e4m3(gen);
            uint16_t * sc = reinterpret_cast<uint16_t *>(wh.data() + (size_t) sd.rows * sd.K);
            for (size_t k = 0; k < (size_t) sd.rows * (sd.K / 32); ++k) {
                const int e = escale(gen);                       // fp16 2^e: exponent field e + 15, zero mantissa
                sc[k] = (uint16_t) ((e + 15) << 10);
            }
            HCHECK(hipMalloc(&d.W, d.w_bytes));
            HCHECK(hipMemcpy(d.W, wh.data(), d.w_bytes, hipMemcpyHostToDevice));
            HCHECK(hipMalloc(reinterpret_cast<void **>(&d.y), (size_t) TMAX * sd.rows * sizeof(float)));

            rfp_seg & s = segs[i];
            std::memset(&s, 0, sizeof(s));
            s.W = d.W;  s.wtype = RFP_W_ML8;  s.rows = sd.rows;  s.K = sd.K;
            s.x = x;    s.x_ld = K;
            s.y = d.y;  s.y_ld = sd.rows;  s.accumulate = 0;
        }
        size_t w_total = 0;
        for (const dev_seg & d : dsegs) w_total += d.w_bytes;

        for (int T : Ts) {
            const int n = (int) segs.size();
            std::vector<double> times;
            for (int it = 0; it < iters + 3; ++it) {
                if (flush) HCHECK(hipMemset(flush, it & 0xff, flush_bytes));
                hipEvent_t e0, e1;
                HCHECK(hipEventCreate(&e0));
                HCHECK(hipEventCreate(&e1));
                HCHECK(hipEventRecord(e0, 0));
                CHECK(rfp_gemv_wmma(segs.data(), n, T, 0));
                HCHECK(hipEventRecord(e1, 0));
                HCHECK(hipEventSynchronize(e1));
                float ms = 0.0f;
                HCHECK(hipEventElapsedTime(&ms, e0, e1));
                HCHECK(hipEventDestroy(e0));
                HCHECK(hipEventDestroy(e1));
                if (it >= 3) times.push_back((double) ms * 1000.0);   // 3 warm-up launches dropped
            }
            HCHECK(hipDeviceSynchronize());

            // output hash (FNV-1a over the f32 bit patterns of y[0..T) of every segment)
            uint64_t hash = 1469598103934665603ull;
            for (size_t i = 0; i < dsegs.size(); ++i) {
                std::vector<float> yh((size_t) T * sh.segs[i].rows);
                HCHECK(hipMemcpy(yh.data(), dsegs[i].y, yh.size() * sizeof(float), hipMemcpyDeviceToHost));
                for (float v : yh) {
                    uint32_t u;
                    std::memcpy(&u, &v, 4);
                    hash = (hash ^ u) * 1099511628211ull;
                }
            }

            const double us = median(times);
            const double gbps = us > 0.0 ? (double) w_total / (us * 1e-6) / 1e9 : 0.0;
            int rows_total = 0;
            for (const seg_desc & sd : sh.segs) rows_total += sd.rows;
            std::printf("%s,%s,%d,%d,%.2f,%.1f,%016llx\n", config.c_str(), sh.name, T, rows_total, us, gbps,
                        (unsigned long long) hash);
            std::fflush(stdout);
        }

        for (dev_seg & d : dsegs) { HCHECK(hipFree(d.W)); HCHECK(hipFree(d.y)); }
        HCHECK(hipFree(x));
    }

    if (flush) HCHECK(hipFree(flush));
    return 0;
}
