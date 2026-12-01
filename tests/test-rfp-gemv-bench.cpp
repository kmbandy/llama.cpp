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
// BENCH_MODE=read:       the same weight bytes streamed by a plain 16-byte-load read kernel (BENCH_READ_BLOCKS blocks,
//                        default 4 x CUs), config "read". Same flush and timing as the GEMV; hash = XOR of the block partials.
// BENCH_MODE=read_sweep: the read kernel at {1,2,4,8,16} x CUs blocks, config "read_b<k>" (k = multiple of CUs).
// A "# device" line (device name, CU count) is printed first in every mode.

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

#define READ_THREADS 256
#define READ_MAX_SEGS 8

// Read-kernel benchmark (BENCH_MODE=read|read_sweep): streams the same per-segment weight buffers as the GEMV with 16-byte
// grid-stride loads; the loads are XOR-accumulated per block and written out, so they cannot be eliminated.
struct read_seg { const uint4 * p; size_t n16; };
struct read_segs { read_seg s[READ_MAX_SEGS]; int n; };
struct read_cfg { std::string name; int blocks; };

// the kernel lives in ggml-hip (ik-chain.cu, ikf_bench_read): this file is compiled as host C++
extern "C" bool ikf_bench_read(const void * const * segs, const size_t * n16, int nseg, int blocks, uint32_t * out, void * stream);

static void launch_read(const read_segs & rs, int blocks, uint32_t * out) {
    const void * p[READ_MAX_SEGS];
    size_t n[READ_MAX_SEGS];
    for (int i = 0; i < rs.n; ++i) { p[i] = rs.s[i].p; n[i] = rs.s[i].n16; }
    if (!ikf_bench_read(p, n, rs.n, blocks, out, nullptr)) { fprintf(stderr, "ikf_bench_read failed\n"); exit(1); }
}

// One launch per iteration, each preceded by a flush of the scratch buffer; 3 warm-up launches dropped.
// Returns the per-launch times in us.
template <typename F>
static std::vector<double> time_launches(void * flush, size_t flush_bytes, int iters, F && launch) {
    std::vector<double> times;
    for (int it = 0; it < iters + 3; ++it) {
        if (flush) {
            // BENCH_FLUSH_READ=1: evict by READING the scratch buffer (clean lines) instead of a memset, which leaves the
            // Infinity Cache full of dirty lines whose write-back then competes with the measured reads
            static const bool flush_read = [] { const char * e = getenv("BENCH_FLUSH_READ"); return e && atoi(e) != 0; }();
            if (flush_read) {
                static uint32_t * fo = nullptr;
                if (!fo) HCHECK(hipMalloc(&fo, 1024 * sizeof(uint32_t)));
                const void * fp = flush;
                const size_t fn = flush_bytes / 16;
                if (!ikf_bench_read(&fp, &fn, 1, 1024, fo, nullptr)) { fprintf(stderr, "flush read failed\n"); exit(1); }
                HCHECK(hipDeviceSynchronize());
            } else {
                HCHECK(hipMemset(flush, it & 0xff, flush_bytes));
            }
        }
        hipEvent_t e0, e1;
        HCHECK(hipEventCreate(&e0));
        HCHECK(hipEventCreate(&e1));
        HCHECK(hipEventRecord(e0, 0));
        launch();
        HCHECK(hipEventRecord(e1, 0));
        HCHECK(hipEventSynchronize(e1));
        float ms = 0.0f;
        HCHECK(hipEventElapsedTime(&ms, e0, e1));
        HCHECK(hipEventDestroy(e0));
        HCHECK(hipEventDestroy(e1));
        if (it >= 3) times.push_back((double) ms * 1000.0);   // 3 warm-up launches dropped
    }
    HCHECK(hipDeviceSynchronize());
    return times;
}

static void print_row(const std::string & config, const shape_desc & sh, int T, size_t w_bytes,
                      const std::vector<double> & times, uint64_t hash) {
    const double us = median(times);
    const double gbps = us > 0.0 ? (double) w_bytes / (us * 1e-6) / 1e9 : 0.0;
    int rows_total = 0;
    for (const seg_desc & sd : sh.segs) rows_total += sd.rows;
    std::printf("%s,%s,%d,%d,%.2f,%.1f,%016llx\n", config.c_str(), sh.name, T, rows_total, us, gbps,
                (unsigned long long) hash);
    std::fflush(stdout);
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

    const char * bme = getenv("BENCH_MODE");
    const std::string bmode = bme ? bme : "";
    const bool read_mode  = bmode == "read";
    const bool sweep_mode = bmode == "read_sweep";
    if (!bmode.empty() && !read_mode && !sweep_mode) {
        std::fprintf(stderr, "unknown BENCH_MODE '%s' (expected read or read_sweep)\n", bmode.c_str());
        return 1;
    }
    const bool gemv_mode = !read_mode && !sweep_mode;

    int dev = 0;
    HCHECK(hipGetDevice(&dev));
    hipDeviceProp_t prop;
    HCHECK(hipGetDeviceProperties(&prop, dev));
    const int cus = prop.multiProcessorCount;
    std::printf("# device %s, %d CUs\n", prop.name, cus);

    // read: one config with BENCH_READ_BLOCKS blocks (default 4 x CUs); read_sweep: {1,2,4,8,16} x CUs blocks
    std::vector<read_cfg> read_cfgs;
    if (read_mode) {
        const char * rbe = getenv("BENCH_READ_BLOCKS");
        read_cfgs.push_back({ "read", rbe ? atoi(rbe) : 4 * cus });
        CHECK(read_cfgs[0].blocks > 0);
    } else if (sweep_mode) {
        for (int k : { 1, 2, 4, 8, 16 }) read_cfgs.push_back({ "read_b" + std::to_string(k), k * cus });
    }

    std::vector<shape_desc> shapes = {
        { "qkv_fused", { { "q", 3072, 2304 }, { "gate", 3072, 2304 }, { "rel", 384, 2304 }, { "sink", 24, 2304 },
                         { "k", 1024, 2304 }, { "v", 1024, 2304 } } },
        { "wo",        { { "wo", 2304, 3072 } } },
    };
    // BENCH_HEAD_ROWS=r1,r2,...: LM head slices (r rows x K 2304) instead of the segment shapes (head split sizing)
    static std::vector<std::string> head_names;
    if (const char * hr = getenv("BENCH_HEAD_ROWS")) {
        shapes.clear();
        std::string str(hr);
        size_t p0 = 0;
        while (p0 < str.size()) {
            size_t p1 = str.find(',', p0); if (p1 == std::string::npos) p1 = str.size();
            const int r = atoi(str.substr(p0, p1 - p0).c_str());
            if (r > 0) { head_names.push_back("head_" + std::to_string(r)); }
            p0 = p1 + 1;
        }
        size_t i = 0; p0 = 0;
        while (p0 < str.size()) {
            size_t p1 = str.find(',', p0); if (p1 == std::string::npos) p1 = str.size();
            const int r = atoi(str.substr(p0, p1 - p0).c_str());
            if (r > 0) { shapes.push_back({ head_names[i].c_str(), { { "head", r, 2304 } } }); ++i; }
            p0 = p1 + 1;
        }
    }
    const int Ts[] = { 2, 4, 16, 20, 32 };
    const int TMAX = 32;

    void * flush = nullptr;
    const size_t flush_bytes = (size_t) flush_mb << 20;
    if (flush_bytes) HCHECK(hipMalloc(&flush, flush_bytes));

    uint32_t * rout = nullptr;   // one XOR partial per read block
    if (!read_cfgs.empty()) {
        int max_blocks = 0;
        for (const read_cfg & rc : read_cfgs) max_blocks = std::max(max_blocks, rc.blocks);
        HCHECK(hipMalloc(&rout, (size_t) max_blocks * sizeof(uint32_t)));
    }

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

        // read modes: the same device pointers and byte counts as the GEMV segments
        read_segs rs{};
        if (!read_cfgs.empty()) {
            CHECK((int) dsegs.size() <= READ_MAX_SEGS);
            rs.n = (int) dsegs.size();
            for (size_t i = 0; i < dsegs.size(); ++i) {
                CHECK(dsegs[i].w_bytes % 16 == 0);
                rs.s[i].p   = reinterpret_cast<const uint4 *>(dsegs[i].W);
                rs.s[i].n16 = dsegs[i].w_bytes / 16;
            }
        }

        for (int T : Ts) {
            const int n = (int) segs.size();
            if (gemv_mode) {
                const std::vector<double> times = time_launches(flush, flush_bytes, iters, [&] {
                    CHECK(rfp_gemv_wmma(segs.data(), n, T, 0));
                });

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
                print_row(config, sh, T, w_total, times, hash);
            } else {
                for (const read_cfg & rc : read_cfgs) {
                    const std::vector<double> times = time_launches(flush, flush_bytes, iters, [&] {
                        launch_read(rs, rc.blocks, rout);
                    });
                    std::vector<uint32_t> outh((size_t) rc.blocks);
                    HCHECK(hipMemcpy(outh.data(), rout, outh.size() * sizeof(uint32_t), hipMemcpyDeviceToHost));
                    uint64_t hash = 0;   // XOR of the per-block partials
                    for (uint32_t v : outh) hash ^= v;
                    print_row(rc.name, sh, T, w_total, times, hash);
                }
            }
        }

        for (dev_seg & d : dsegs) { HCHECK(hipFree(d.W)); HCHECK(hipFree(d.y)); }
        HCHECK(hipFree(x));
    }

    if (flush) HCHECK(hipFree(flush));
    if (rout) HCHECK(hipFree(rout));
    return 0;
}
