// bench-ml8-moe.cpp -- standalone HIP benchmark for the ml8-4 fused MoE FFN pipeline
// (GGML_OP_ML8_MOE_FFN, ggml/src/ggml-cuda/ml8-moe/ml8-moe-op.cu). Not a ctest test.
//
// Pipeline, same order and kernels as ggml_cuda_ml8_moe_ffn:
//   route sort -> rot x (+quant) -> gate/up GEMM (+swiglu) -> rot h (+quant) -> down GEMM -> combine.
// Activation path from ml8_moe_pick_bf16_act (ggml/src/ml8-moe-rule.h):
//   decode   act_mode 0 (auto) at each decode T. The row's act column is the EFFECTIVE path the rule picks
//            (bf16 when T*top_k <= 10*kE, else fp8), so the label stays correct if the rule changes.
//   prefill  act_mode 0 (auto) row per T, labelled with its effective path, as above.
//            act_mode 1 (fp8): MT forced to 1, 2, 4 in turn, plus the select_mt pick (gate_up_fp8_auto /
//            down_fp8_auto). act_mode 2 (forced bf16, MT=1 kernels) at the prefill T values.
//
// Weights: 512 DISTINCT expert blobs per role (gate, up, down), about 1.42 GB in one device arena, so the
// streamed bytes come from VRAM rather than L2. Blob bytes are random but well formed (finite scales, no
// NaN LUT codes). Every stage and the whole pipeline are captured into a HIP graph and each replay is
// timed with hipEvents: 5 warmup, --iters timed (default 20). Median and min are reported in microseconds.
//
// Gating: refuses to run unless PM4_ALLOW_GPU_TEST=1 is set AND device 0's PCI bus equals --device-bus.
// A hard runtime cap (default 300 s, --cap-s) is enforced with SIGALRM.
//
// Build and run (cmake target under if (GGML_HIP) in tests/CMakeLists.txt; not registered with ctest):
//   cmake --build <build-dir> --target bench-ml8-moe
//   PM4_ALLOW_GPU_TEST=1 <build-dir>/bin/bench-ml8-moe --device-bus 0b [--iters 20] [--roof-gbs 640]
//       [--skew] [--only-decode | --only-prefill] [--cap-s 300]
//
// Fused launch: --fuse 1 times the decode rows with the route sort folded into the x-rotation launch
// (rot_bf16_x_route / rot_quant_x_route, one launch, grid T+1). In fused rows the route stage is the fused
// launch (route + rot x), and rot_x is reported as 0 (it is not a separate launch). --fuse-ab runs every
// decode T in {1,2,4,8,24} twice, unfused then fused. Prefill rows are never fused (S > 1024).
//
// Output: stdout is one CSV header line, then one line per (T, mode, MT). Device info goes to stderr.
// Columns: fuse is 0 or 1. Stage times are "<stage>_med_us,<stage>_min_us"; gbs_* is effective weight GB/s
// (uniq_experts * (2*gate_blob + down_blob) / total time); roof_pct_med is gbs_med / --roof-gbs;
// tflops_med is prefill only (2*S*(2560*1280 + 640*2560) / total); tok_s_* is T / total.

#include "../ggml/src/ggml-cuda/ml8-moe/ml8-moe-gemm.cuh"
#include "../ggml/src/ggml-cuda/ml8-moe/ml8-moe-quant.cuh"
#include "../ggml/src/ggml-cuda/ml8-moe/ml8-moe-route.cuh"
#include "../ggml/src/ml8-moe-rule.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string_view>
#include <vector>

#include <signal.h>
#include <unistd.h>

#define CHECK_HIP(x)                                                                           \
    do {                                                                                       \
        const hipError_t e_ = (x);                                                             \
        if (e_ != hipSuccess) {                                                                \
            fprintf(stderr, "%s:%d %s failed: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); \
            exit(1);                                                                           \
        }                                                                                      \
    } while (0)

namespace {

constexpr int kEmbd   = 2560;   // n_embd: gate/up K, down N
constexpr int kFF     = 640;    // n_ff:   gate/up N, down K
constexpr int kE      = 512;    // n_as
constexpr int kTopK   = 10;
constexpr int kTMax   = 8192;
constexpr int kSMax   = kTMax * kTopK;
constexpr float kClamp = 4.0f;
constexpr int kWarmup = 5;
constexpr int kDecodeT[]  = {1, 2, 3, 4, 8, 16, 24, 32, 64};
constexpr int kFuseT[]    = {1, 2, 4, 8, 24};   // --fuse-ab decode T values
constexpr int kPrefillT[] = {128, 256, 512, 1024, 2048, 4096, 8192};

constexpr size_t align256(size_t x) { return (x + 255) & ~(size_t) 255; }
constexpr size_t kBlobGU   = ml8_moe::blob_bytes(kEmbd, kFF);   // gate and up: K=2560, N=640 (922240 B)
constexpr size_t kBlobDN   = ml8_moe::blob_bytes(kFF, kEmbd);   // down: K=640, N=2560 (921760 B)
constexpr size_t kStrideGU = align256(kBlobGU);
constexpr size_t kStrideDN = align256(kBlobDN);
constexpr size_t kUpBase   = (size_t) kE * kStrideGU;
constexpr size_t kDnBase   = 2 * (size_t) kE * kStrideGU;
constexpr size_t kArenaBytes = kDnBase + (size_t) kE * kStrideDN;

enum Stage { kRoute = 0, kRotX, kGateUp, kRotH, kDown, kCombine, kNumStages };
constexpr unsigned kAllMask = (1u << kNumStages) - 1;

// Device buffers, sized for T = kTMax. Stage launchers read these.
struct Pipe {
    uint8_t * arena = nullptr;
    int64_t * off_g = nullptr, * off_u = nullptr, * off_d = nullptr;   // [kE] byte offsets into arena
    float   * x = nullptr;     // [T][2560] f32 input
    float   * ha = nullptr;    // [5][5] f32 Kronecker factor (used for both x and h rotations)
    int32_t * ids = nullptr;   // [T][10]
    float   * rw = nullptr;    // [T][10]
    int32_t * sorted = nullptr, * off = nullptr, * inv = nullptr, * ninv = nullptr;
    uint8_t * route_scr = nullptr;
    uint16_t * y = nullptr;    // [S][2560] bf16 expert outputs, sorted order
    uint16_t * h = nullptr;    // [S][640] bf16 gate/up output, sorted order
    uint16_t * xq16 = nullptr; // [T][2560] bf16 (bf16 path)
    uint16_t * hq16 = nullptr; // [S][640] bf16 (bf16 path)
    uint8_t  * xq8 = nullptr;  // [T][2560] e4m3 (fp8 path)
    float    * xs = nullptr;   // [T][20] scales (fp8 path)
    uint8_t  * hq8 = nullptr;  // [S][640] e4m3 (fp8 path)
    float    * hs = nullptr;   // [S][5] scales (fp8 path)
    uint16_t * dst = nullptr;  // [T][2560] bf16 output
};
Pipe P;

// One pipeline configuration. mt: fp8 only; 0 = select_mt pick (gate_up_fp8_auto / down_fp8_auto).
struct Cfg {
    int  T;
    int  S;      // T * kTopK
    bool bf16;   // activation path, from ml8_moe_pick_bf16_act
    int  mt;     // 1, 2, 4 forced, or 0 = select_mt
    bool fuse = false;   // route sort fused into the x-rotation launch (requires S <= 1024)
};

// ------------------------------------------------------------------ stage launchers (capture-safe)

hipError_t run_stage(int st, const Cfg & c, hipStream_t s) {
    const int T = c.T, S = c.S;
    switch (st) {
        case kRoute:
            if (c.fuse) {
                // Route sort + x rotation in one launch. The kRotX stage is then a no-op.
                const ml8_moe::route_small_args ra{ P.ids, P.sorted, P.off, P.inv, P.ninv, S, kE };
                if (c.bf16) {
                    return ml8moe::rot_bf16_x_route(P.x, P.ha, P.xq16, T, ml8moe::ML8Q_ROT_KRON, ra, s);
                }
                return ml8moe::rot_quant_x_route(P.x, P.ha, P.xq8, P.xs, T, ml8moe::ML8Q_ROT_KRON, ra, s);
            }
            return ml8_moe::ml8_moe_route_sort(P.ids, P.sorted, P.off, P.inv, P.ninv, P.route_scr,
                                               ml8_moe::ml8_moe_route_scratch_bytes(T, kTopK, kE), T, kTopK,
                                               kE, s);
        case kRotX:
            if (c.fuse) {
                return hipSuccess;   // done by kRoute
            }
            if (c.bf16) {
                return ml8moe::rot_bf16_x(P.x, P.ha, P.xq16, nullptr, T, ml8moe::ML8Q_ROT_KRON, s);
            }
            return ml8moe::rot_quant_x(P.x, P.ha, P.xq8, P.xs, nullptr, T, ml8moe::ML8Q_ROT_KRON, s);
        case kGateUp: {
            ml8_moe::gemm_args a{};
            a.sorted = P.sorted;
            a.off    = P.off;
            a.arena  = P.arena;
            a.off0   = P.off_g;
            a.off1   = P.off_u;
            a.out    = P.h;
            a.n_as   = kE;
            a.top_k  = kTopK;
            a.S      = S;
            a.clamp  = kClamp;
            if (c.bf16) {
                a.aq = reinterpret_cast<const uint8_t *>(P.xq16);
                a.as = nullptr;
                ml8_moe::gate_up<kEmbd, kFF, true, 1>(a, s);
            } else {
                a.aq = P.xq8;
                a.as = P.xs;
                switch (c.mt) {
                    case 1: ml8_moe::gate_up<kEmbd, kFF, false, 1>(a, s); break;
                    case 2: ml8_moe::gate_up<kEmbd, kFF, false, 2>(a, s); break;
                    case 4: ml8_moe::gate_up<kEmbd, kFF, false, 4>(a, s); break;
                    default: ml8_moe::gate_up_fp8_auto<kEmbd, kFF>(a, s); break;
                }
            }
            return hipGetLastError();
        }
        case kRotH:
            if (c.bf16) {
                return ml8moe::rot_bf16_h(P.h, P.ha, P.hq16, nullptr, S, ml8moe::ML8Q_ROT_KRON, s);
            }
            return ml8moe::rot_quant_h(P.h, P.ha, P.hq8, P.hs, nullptr, S, ml8moe::ML8Q_ROT_KRON, s);
        case kDown: {
            ml8_moe::gemm_args a{};
            a.off    = P.off;
            a.arena  = P.arena;
            a.off0   = P.off_d;
            a.off1   = nullptr;
            a.out    = P.y;
            a.n_as   = kE;
            a.top_k  = kTopK;
            a.S      = S;
            a.clamp  = 0.0f;
            if (c.bf16) {
                a.aq = reinterpret_cast<const uint8_t *>(P.hq16);
                a.as = nullptr;
                ml8_moe::down<kFF, kEmbd, true, 1>(a, s);
            } else {
                a.aq = P.hq8;
                a.as = P.hs;
                switch (c.mt) {
                    case 1: ml8_moe::down<kFF, kEmbd, false, 1>(a, s); break;
                    case 2: ml8_moe::down<kFF, kEmbd, false, 2>(a, s); break;
                    case 4: ml8_moe::down<kFF, kEmbd, false, 4>(a, s); break;
                    default: ml8_moe::down_fp8_auto<kFF, kEmbd>(a, s); break;
                }
            }
            return hipGetLastError();
        }
        case kCombine:
            return ml8_moe::ml8_moe_combine(P.y, P.inv, P.rw, nullptr, P.dst, T, kTopK, kEmbd, s);
        default:
            return hipErrorInvalidValue;
    }
}

hipError_t run_pipeline(const Cfg & c, unsigned mask, hipStream_t s) {
    for (int st = 0; st < kNumStages; ++st) {
        if (!(mask & (1u << st))) {
            continue;
        }
        const hipError_t e = run_stage(st, c, s);
        if (e != hipSuccess) {
            return e;
        }
    }
    return hipSuccess;
}

// Captures the selected stages into a graph and instantiates it. Launch errors are reported after
// the capture is closed, so the stream is never left capturing.
hipGraphExec_t capture(const Cfg & c, unsigned mask, hipStream_t s) {
    CHECK_HIP(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
    const hipError_t e = run_pipeline(c, mask, s);
    hipGraph_t g = nullptr;
    CHECK_HIP(hipStreamEndCapture(s, &g));
    if (e != hipSuccess) {
        fprintf(stderr, "capture: stage launch failed: %s\n", hipGetErrorString(e));
        exit(1);
    }
    hipGraphExec_t ex = nullptr;
    CHECK_HIP(hipGraphInstantiate(&ex, g, nullptr, nullptr, 0));
    CHECK_HIP(hipGraphDestroy(g));
    return ex;
}

// ------------------------------------------------------------------ timing

struct Times {
    double med_us = 0, min_us = 0;
};

double median_of_sorted(const std::vector<double> & v) {
    const size_t n = v.size();
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

Times time_graph(hipGraphExec_t ex, hipStream_t s, hipEvent_t e0, hipEvent_t e1, int iters) {
    for (int i = 0; i < kWarmup; ++i) {
        CHECK_HIP(hipGraphLaunch(ex, s));
    }
    CHECK_HIP(hipStreamSynchronize(s));
    std::vector<double> v;
    v.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        CHECK_HIP(hipEventRecord(e0, s));
        CHECK_HIP(hipGraphLaunch(ex, s));
        CHECK_HIP(hipEventRecord(e1, s));
        CHECK_HIP(hipEventSynchronize(e1));
        float ms = 0.0f;
        CHECK_HIP(hipEventElapsedTime(&ms, e0, e1));
        v.push_back(1000.0 * (double) ms);
    }
    std::sort(v.begin(), v.end());
    Times t;
    t.med_us = median_of_sorted(v);
    t.min_us = v.front();
    return t;
}

// ------------------------------------------------------------------ data generation

// Writes one packed moe_v1 blob of shape (N, K) with random codes and LUT bytes. Scales are set to
// finite values in [0.01, 0.03) and LUT NaN codes are mapped to finite ones, so the GEMM output is finite.
void fill_blob(uint8_t * b, int N, int K, std::mt19937_64 & rng) {
    const size_t bytes = ml8_moe::blob_bytes(K, N);
    for (size_t i = 0; i + 8 <= bytes; i += 8) {   // bytes is a multiple of 8 for both shapes
        const uint64_t w = rng();
        memcpy(b + i, &w, 8);
    }
    const size_t G      = (size_t) (K / 64);
    const size_t sc_off = (size_t) N * K / 2;
    std::uniform_real_distribution<float> sd(0.01f, 0.03f);
    for (size_t i = 0; i < (size_t) N * G; ++i) {
        const float v = sd(rng);
        memcpy(b + sc_off + 4 * i, &v, 4);
    }
    const size_t lut_off = sc_off + (size_t) N * G * 4;
    for (size_t i = 0; i < G * 16; ++i) {
        uint8_t c = b[lut_off + i];
        if ((c & 0x7F) == 0x7F) {
            c &= 0xFE;
        }
        b[lut_off + i] = c;
    }
}

// 512 distinct blobs per role: gate [512], up [512], down [512], each with its own random bytes.
void fill_arena(std::mt19937_64 & rng) {
    std::vector<uint8_t> host(std::max(kBlobGU, kBlobDN));
    for (int role = 0; role < 3; ++role) {
        const bool dn   = role == 2;
        const int  N    = dn ? kEmbd : kFF;
        const int  K    = dn ? kFF : kEmbd;
        const size_t nb = dn ? kBlobDN : kBlobGU;
        for (int e = 0; e < kE; ++e) {
            fill_blob(host.data(), N, K, rng);
            size_t base;
            if (role == 0) {
                base = (size_t) e * kStrideGU;
            } else if (role == 1) {
                base = kUpBase + (size_t) e * kStrideGU;
            } else {
                base = kDnBase + (size_t) e * kStrideDN;
            }
            CHECK_HIP(hipMemcpy(P.arena + base, host.data(), nb, hipMemcpyHostToDevice));
        }
    }
}

struct Routing {
    std::vector<int32_t> ids;   // [T][kTopK]
    std::vector<float>   rw;    // [T][kTopK], normalised per token
    int uniq = 0;               // distinct experts in ids
};

// Uniform: each token picks kTopK distinct experts uniformly from kE.
// Zipf (--skew): P(e) proportional to 1/(e+1), distinct per token by rejection.
void make_routing(int T, bool zipf, std::mt19937_64 & rng, Routing & R) {
    R.ids.assign((size_t) T * kTopK, 0);
    R.rw.assign((size_t) T * kTopK, 0.0f);
    std::vector<double> cdf;
    if (zipf) {
        cdf.resize(kE);
        double acc = 0.0;
        for (int e = 0; e < kE; ++e) {
            acc += 1.0 / (double) (e + 1);
            cdf[e] = acc;
        }
        for (double & c : cdf) {
            c /= acc;
        }
    }
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::uniform_int_distribution<int> uni(0, kE - 1);
    std::uniform_real_distribution<float> wd(0.1f, 1.0f);
    std::vector<char> seen(kE, 0);
    for (int t = 0; t < T; ++t) {
        int chosen[kTopK];
        int n = 0;
        while (n < kTopK) {
            int e;
            if (zipf) {
                e = (int) (std::lower_bound(cdf.begin(), cdf.end(), u01(rng)) - cdf.begin());
                e = std::min(e, kE - 1);
            } else {
                e = uni(rng);
            }
            bool dup = false;
            for (int j = 0; j < n; ++j) {
                dup = dup || chosen[j] == e;
            }
            if (!dup) {
                chosen[n++] = e;
            }
        }
        float sum = 0.0f;
        for (int k = 0; k < kTopK; ++k) {
            R.ids[(size_t) t * kTopK + k] = chosen[k];
            const float w = wd(rng);
            R.rw[(size_t) t * kTopK + k] = w;
            sum += w;
            seen[chosen[k]] = 1;
        }
        for (int k = 0; k < kTopK; ++k) {
            R.rw[(size_t) t * kTopK + k] /= sum;
        }
    }
    R.uniq = 0;
    for (char s : seen) {
        R.uniq += s ? 1 : 0;
    }
}

// ------------------------------------------------------------------ one benchmark row

struct Opts {
    bool have_bus = false;
    int  bus = -1;
    int  iters = 20;
    double roof_gbs = 640.0;
    bool skew = false;
    bool only_decode = false;
    bool only_prefill = false;
    bool fuse = false;      // --fuse 1: decode rows use the fused route+rot launch
    bool fuse_ab = false;   // --fuse-ab: decode T in kFuseT, unfused then fused
    int  cap_s = 300;
};

void run_row(const Cfg & c, const char * mode, const char * act, int mt_col, const Routing & R,
             bool prefill, const Opts & o, bool zipf, hipStream_t s, hipEvent_t e0, hipEvent_t e1) {
    // Populate every buffer once (uncaptured) so the stage graphs replay on real data.
    CHECK_HIP(run_pipeline(c, kAllMask, s));
    CHECK_HIP(hipStreamSynchronize(s));

    Times st[kNumStages];
    for (int i = 0; i < kNumStages; ++i) {
        if (c.fuse && i == kRotX) {
            st[i] = Times{};   // folded into the route launch; no separate graph
            continue;
        }
        hipGraphExec_t ex = capture(c, 1u << i, s);
        st[i] = time_graph(ex, s, e0, e1, o.iters);
        CHECK_HIP(hipGraphExecDestroy(ex));
    }
    hipGraphExec_t ex = capture(c, kAllMask, s);
    const Times tot = time_graph(ex, s, e0, e1, o.iters);
    CHECK_HIP(hipGraphExecDestroy(ex));

    const double bytes = (double) R.uniq * (2.0 * (double) kBlobGU + (double) kBlobDN);
    const double gbs_med = bytes / (tot.med_us * 1e3);   // bytes / (us * 1e3) = GB/s
    const double gbs_min = bytes / (tot.min_us * 1e3);
    const double roof_pct = 100.0 * gbs_med / o.roof_gbs;

    char tflops[32] = "-";
    if (prefill) {
        const double flops = 2.0 * (double) c.S * (double) (kEmbd * (2 * kFF) + kFF * kEmbd);
        snprintf(tflops, sizeof(tflops), "%.3f", flops / (tot.med_us * 1e6));   // flops / (us*1e6) = TFLOP/s
    }
    const double tok_med = (double) c.T / (tot.med_us * 1e-6);
    const double tok_min = (double) c.T / (tot.min_us * 1e-6);

    printf("%d,%s,%s,%d,%d,%d,%d,%.0f", c.T, mode, act, mt_col, c.fuse ? 1 : 0, c.S, R.uniq, bytes);
    for (int i = 0; i < kNumStages; ++i) {
        printf(",%.3f,%.3f", st[i].med_us, st[i].min_us);
    }
    printf(",%.3f,%.3f,%.2f,%.2f,%.2f,%s,%.1f,%.1f,%s\n", tot.med_us, tot.min_us, gbs_med, gbs_min, roof_pct,
           tflops, tok_med, tok_min, zipf ? "zipf" : "uniform");
    fflush(stdout);
}

// ------------------------------------------------------------------ device gating and cap

void on_alarm(int) {
    static const char msg[] = "bench-ml8-moe: runtime cap reached (SIGALRM), aborting\n";
    (void) !write(2, msg, sizeof(msg) - 1);
    _exit(3);
}

int parse_bus(const char * arg) {
    unsigned dom = 0, bus = 0, dev = 0, fn = 0;
    if (sscanf(arg, "%x:%x:%x.%x", &dom, &bus, &dev, &fn) == 4) {
        return (int) bus;
    }
    return (int) strtol(arg, nullptr, 16);
}

bool gate_device(int want_bus) {
    const char * env = getenv("PM4_ALLOW_GPU_TEST");
    if (!env || strcmp(env, "1") != 0) {
        fprintf(stderr, "refusing: GPU benchmark needs PM4_ALLOW_GPU_TEST=1\n");
        return false;
    }
    char pci[64] = {0};
    CHECK_HIP(hipDeviceGetPCIBusId(pci, sizeof(pci), 0));
    unsigned dom = 0, bus = 0xFFFFFFFFu, dev = 0, fn = 0;
    if (sscanf(pci, "%x:%x:%x.%x", &dom, &bus, &dev, &fn) != 4 || (int) bus != want_bus) {
        fprintf(stderr, "refusing: device 0 PCI bus %s does not match --device-bus\n", pci);
        return false;
    }
    hipDeviceProp_t p;
    CHECK_HIP(hipGetDeviceProperties(&p, 0));
    fprintf(stderr, "device 0: %s arch=%s pci=%s\n", p.name, p.gcnArchName, pci);
    return true;
}

void usage() {
    fprintf(stderr,
            "usage: PM4_ALLOW_GPU_TEST=1 bench-ml8-moe --device-bus <hex> [--iters N] [--roof-gbs G]\n"
            "       [--skew] [--only-decode | --only-prefill] [--fuse 0|1 | --fuse-ab] [--cap-s S]\n");
}

}  // namespace

int main(int argc, char ** argv) {
    Opts o;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) {
                usage();
                exit(2);
            }
            return argv[++i];
        };
        if (a == "--device-bus") {
            o.bus = parse_bus(next());
            o.have_bus = true;
        } else if (a == "--iters") {
            o.iters = atoi(next());
        } else if (a == "--roof-gbs") {
            o.roof_gbs = atof(next());
        } else if (a == "--cap-s") {
            o.cap_s = atoi(next());
        } else if (a == "--skew") {
            o.skew = true;
        } else if (a == "--only-decode") {
            o.only_decode = true;
        } else if (a == "--only-prefill") {
            o.only_prefill = true;
        } else if (a == "--fuse") {
            o.fuse = atoi(next()) != 0;
        } else if (a == "--fuse-ab") {
            o.fuse_ab = true;
        } else {
            usage();
            return 2;
        }
    }
    if (!o.have_bus) {
        usage();
        return 2;
    }
    if (o.iters < 1 || o.roof_gbs <= 0.0 || o.cap_s < 1 || (o.only_decode && o.only_prefill) ||
        (o.fuse && o.fuse_ab)) {
        usage();
        return 2;
    }

    signal(SIGALRM, on_alarm);
    alarm((unsigned) o.cap_s);

    CHECK_HIP(hipSetDevice(0));
    if (!gate_device(o.bus)) {
        return 2;
    }

    hipStream_t s = nullptr;
    CHECK_HIP(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    hipEvent_t e0 = nullptr, e1 = nullptr;
    CHECK_HIP(hipEventCreate(&e0));
    CHECK_HIP(hipEventCreate(&e1));

    // Device allocations, sized for the largest T.
    CHECK_HIP(hipMalloc((void **) &P.arena, kArenaBytes));
    CHECK_HIP(hipMalloc((void **) &P.off_g, kE * sizeof(int64_t)));
    CHECK_HIP(hipMalloc((void **) &P.off_u, kE * sizeof(int64_t)));
    CHECK_HIP(hipMalloc((void **) &P.off_d, kE * sizeof(int64_t)));
    CHECK_HIP(hipMalloc((void **) &P.x, (size_t) kTMax * kEmbd * sizeof(float)));
    CHECK_HIP(hipMalloc((void **) &P.ha, 25 * sizeof(float)));
    CHECK_HIP(hipMalloc((void **) &P.ids, (size_t) kSMax * sizeof(int32_t)));
    CHECK_HIP(hipMalloc((void **) &P.rw, (size_t) kSMax * sizeof(float)));
    CHECK_HIP(hipMalloc((void **) &P.sorted, (size_t) kSMax * sizeof(int32_t)));
    CHECK_HIP(hipMalloc((void **) &P.off, (size_t) (kE + 1) * sizeof(int32_t)));
    CHECK_HIP(hipMalloc((void **) &P.inv, (size_t) kSMax * sizeof(int32_t)));
    CHECK_HIP(hipMalloc((void **) &P.ninv, sizeof(int32_t)));
    const size_t route_max = std::max<size_t>(ml8_moe::ml8_moe_route_scratch_bytes(kTMax, kTopK, kE), 4);
    CHECK_HIP(hipMalloc((void **) &P.route_scr, route_max));
    CHECK_HIP(hipMalloc((void **) &P.y, (size_t) kSMax * kEmbd * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc((void **) &P.h, (size_t) kSMax * kFF * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc((void **) &P.xq16, (size_t) kTMax * kEmbd * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc((void **) &P.hq16, (size_t) kSMax * kFF * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc((void **) &P.xq8, (size_t) kTMax * kEmbd));
    CHECK_HIP(hipMalloc((void **) &P.xs, (size_t) kTMax * (kEmbd / ml8moe::ML8Q_GROUP) * sizeof(float)));
    CHECK_HIP(hipMalloc((void **) &P.hq8, (size_t) kSMax * kFF));
    CHECK_HIP(hipMalloc((void **) &P.hs, (size_t) kSMax * (kFF / ml8moe::ML8Q_GROUP) * sizeof(float)));
    CHECK_HIP(hipMalloc((void **) &P.dst, (size_t) kTMax * kEmbd * sizeof(uint16_t)));

    std::mt19937_64 rng(0x6d6c38ULL);

    // Random inputs and the 5x5 Kronecker factor. Values only matter for finiteness.
    {
        std::vector<float> hx((size_t) kTMax * kEmbd);
        std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
        for (float & v : hx) {
            v = xd(rng);
        }
        CHECK_HIP(hipMemcpy(P.x, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice));
        float ha[25];
        std::uniform_real_distribution<float> hd(-0.5f, 0.5f);
        for (float & v : ha) {
            v = hd(rng);
        }
        CHECK_HIP(hipMemcpy(P.ha, ha, sizeof(ha), hipMemcpyHostToDevice));
    }

    fill_arena(rng);

    {
        std::vector<int64_t> og(kE), ou(kE), od(kE);
        for (int e = 0; e < kE; ++e) {
            og[e] = (int64_t) ((size_t) e * kStrideGU);
            ou[e] = (int64_t) (kUpBase + (size_t) e * kStrideGU);
            od[e] = (int64_t) (kDnBase + (size_t) e * kStrideDN);
        }
        CHECK_HIP(hipMemcpy(P.off_g, og.data(), kE * sizeof(int64_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(P.off_u, ou.data(), kE * sizeof(int64_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(P.off_d, od.data(), kE * sizeof(int64_t), hipMemcpyHostToDevice));
    }

    fprintf(stderr, "arena %.3f GB, 512 distinct blobs per role, routing=%s, iters=%d, roof=%.1f GB/s\n",
            (double) kArenaBytes / 1e9, o.skew ? "zipf(s=1)" : "uniform", o.iters, o.roof_gbs);
    printf("T,mode,act,mt,fuse,S,uniq_experts,weight_bytes,"
           "route_med_us,route_min_us,rot_x_med_us,rot_x_min_us,gate_up_med_us,gate_up_min_us,"
           "rot_h_med_us,rot_h_min_us,down_med_us,down_min_us,combine_med_us,combine_min_us,"
           "total_med_us,total_min_us,gbs_med,gbs_min,roof_pct_med,tflops_med,tok_s_med,tok_s_min,routing\n");

    Routing R;

    if (!o.only_prefill) {
        // --fuse-ab: each T unfused then fused, on the same routing. Otherwise one row per T at --fuse.
        const int * dec_T = o.fuse_ab ? kFuseT : kDecodeT;
        const size_t n_dec = o.fuse_ab ? sizeof(kFuseT) / sizeof(kFuseT[0]) : sizeof(kDecodeT) / sizeof(kDecodeT[0]);
        for (size_t di = 0; di < n_dec; ++di) {
            const int T = dec_T[di];
            const int S = T * kTopK;
            // Auto row: the act column reports the path the rule actually takes for this S.
            const bool auto_bf16 = ml8_moe_pick_bf16_act(0, S, kE);
            make_routing(T, o.skew, rng, R);
            CHECK_HIP(hipMemcpy(P.ids, R.ids.data(), R.ids.size() * sizeof(int32_t), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(P.rw, R.rw.data(), R.rw.size() * sizeof(float), hipMemcpyHostToDevice));
            const int mt_col = auto_bf16 ? 1 : ml8_moe::select_mt(S, kE);
            for (int fz = 0; fz < (o.fuse_ab ? 2 : 1); ++fz) {
                const bool fuse = o.fuse_ab ? (fz == 1) : o.fuse;
                if (fuse && S > ml8_moe::kRouteSmallSlots) {
                    continue;
                }
                Cfg c{T, S, auto_bf16, auto_bf16 ? 1 : 0};
                c.fuse = fuse;
                run_row(c, "decode", auto_bf16 ? "bf16" : "fp8", mt_col, R, false, o, o.skew, s, e0, e1);
            }
        }
    }

    if (!o.only_decode) {
        for (int T : kPrefillT) {
            const int S = T * kTopK;
            make_routing(T, o.skew, rng, R);
            CHECK_HIP(hipMemcpy(P.ids, R.ids.data(), R.ids.size() * sizeof(int32_t), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(P.rw, R.rw.data(), R.rw.size() * sizeof(float), hipMemcpyHostToDevice));

            // Auto row: effective path from the rule (bf16 through T=512 at kE 512, fp8 above).
            {
                const bool auto_bf16 = ml8_moe_pick_bf16_act(0, S, kE);
                const int mt_col = auto_bf16 ? 1 : ml8_moe::select_mt(S, kE);
                run_row(Cfg{T, S, auto_bf16, auto_bf16 ? 1 : 0}, "prefill_auto", auto_bf16 ? "bf16" : "fp8",
                        mt_col, R, true, o, o.skew, s, e0, e1);
            }

            // fp8, MT forced 1, 2, 4 (act_mode 1 leaves the rule on fp8).
            if (ml8_moe_pick_bf16_act(1, S, kE)) {
                fprintf(stderr, "skip prefill T=%d fp8: rule picked bf16\n", T);
                continue;
            }
            for (int mt : {1, 2, 4}) {
                run_row(Cfg{T, S, false, mt}, "prefill_fp8", "fp8", mt, R, true, o, o.skew, s, e0, e1);
            }
            // fp8, select_mt's pick (gate_up_fp8_auto / down_fp8_auto).
            run_row(Cfg{T, S, false, 0}, "prefill_fp8_sel", "fp8", ml8_moe::select_mt(S, kE), R, true, o,
                    o.skew, s, e0, e1);
            // bf16 forced (act_mode 2), MT=1 kernels.
            if (!ml8_moe_pick_bf16_act(2, S, kE)) {
                fprintf(stderr, "skip prefill T=%d bf16: rule did not pick bf16\n", T);
                continue;
            }
            run_row(Cfg{T, S, true, 1}, "prefill_bf16", "bf16", 1, R, true, o, o.skew, s, e0, e1);
        }
    }

    fprintf(stderr, "done\n");
    return 0;
}
