// test-ml8-moe-capture.cpp -- HIP graph capture and replay for the fused ml8-4 MoE pipeline.
//
// NOT RUN BY CI. Refuses to start unless PM4_ALLOW_GPU_TEST=1 is set, PM4_TEST_PCI_BUS must match
// device 0's pci bus (hex), and a SIGALRM guard hard-stops it after kWallClockSec seconds.
//
// The sequence is ggml-cuda/ml8-moe/ml8-moe-op.cu, issued from the kernel-level APIs (no ggml):
//   route sort -> rot (bf16 or fp8) -> gate_up -> rot -> down -> combine.
// Buffers, pool sizes and the path choice mirror ggml_cuda_ml8_moe_ffn (act_mode 0 = auto).
//
// Per case (T, path), arena of 32 packed blobs per role, KRON rotation with a random orthogonal h_a:
//   1. eager run on routing R1, offsets O1, input X1 -> E1
//   2. capture the same sequence on the same device buffers (global mode), instantiate
//   3. launch -> G1, must equal E1 bitwise
//   4. three rounds: upload new ids/route_w, offsets and x OUTSIDE the graph, replay -> G,
//      eager run on the same inputs -> E. G must equal E bitwise and differ from the previous output.
//      Round routing: uniform, skewed, one-hot.

#include "ml8-moe-gemm.cuh"
#include "ml8-moe-quant.cuh"
#include "ml8-moe-route.cuh"
#include "../ggml/src/ml8-moe-layout.h"
#include "../ggml/src/ml8-moe-rule.h"

#include <hip/hip_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <type_traits>
#include <vector>

#define CHK(call)                                                                              \
    do {                                                                                       \
        hipError_t e_ = (call);                                                                \
        if (e_ != hipSuccess) {                                                                \
            std::fprintf(stderr, "%s:%d: HIP error %d (%s) from %s\n", __FILE__, __LINE__,     \
                         (int) e_, hipGetErrorString(e_), #call);                              \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

// Returns the first HIP error of a pipeline step (used inside the captured sequence).
#define TRY(call)                                    \
    do {                                             \
        hipError_t e_ = (call);                      \
        if (e_ != hipSuccess) {                      \
            return e_;                               \
        }                                            \
    } while (0)

// SIGALRM: the wall-clock guard. Async-signal-safe write, then _exit.
void on_wall_clock(int) {
    const char msg[] = "test-ml8-moe-capture: wall-clock guard fired, aborting\n";
    if (write(2, msg, sizeof msg - 1) < 0) {
    }
    _exit(124);
}

namespace {

constexpr unsigned kWallClockSec = 600;
constexpr int      kEmbd   = 2560;   // gate/up K, down N
constexpr int      kFF     = 640;    // gate/up N, down K
constexpr int      kE      = 512;    // n_as
constexpr int      kTopK   = 10;
constexpr int      kBlobs  = 32;     // distinct blobs per role; 512 expert offsets map onto them
constexpr int      kHot    = 37;     // one-hot expert
constexpr int      kRounds = 3;      // step 4 repeats
constexpr float    kClamp  = 7.0f;
constexpr size_t   kAlign  = 256;

struct Case {
    int  T;
    bool fp8;   // false: bf16 path, true: fp8 path
};

// Auto rule (ml8_moe_use_bf16_act): bf16 when S = T*top_k <= 10*kE = 5120, i.e. T <= 512 at kE 512.
// fp8 cases therefore use T=1024 and T=2048; T=512 is kept as the bf16 boundary case.
const Case kCases[] = {
    {1, false}, {8, false}, {64, false}, {512, false}, {1024, true}, {2048, true},
};

enum class Route { Uniform, Skewed, OneHot };

const char * route_name(Route r) {
    switch (r) {
        case Route::Uniform: return "uniform";
        case Route::Skewed:  return "skewed";
        default:             return "one-hot";
    }
}

// Random E4M3 byte with exponent 1..10 (no subnormals, no NaN encodings).
uint8_t rnd_e4m3(std::mt19937_64 & r) {
    const uint8_t s  = (uint8_t) (r() & 1);
    const int     ex = 1 + (int) (r() % 10);
    const int     m  = (int) (r() % 8);
    return (uint8_t) ((s << 7) | (ex << 3) | m);
}

float urand(std::mt19937_64 & r, float lo, float hi) {
    return std::uniform_real_distribution<float>(lo, hi)(r);
}

// Random orthogonal 5x5 (Gram-Schmidt on Gaussian columns, double), row-major f32.
std::vector<float> make_orthogonal5(std::mt19937_64 & r) {
    std::normal_distribution<double> nd(0.0, 1.0);
    const int a = ml8moe::ML8Q_A;
    std::vector<std::vector<double>> q(a, std::vector<double>(a));   // q[col][row]
    for (int c = 0; c < a; c++) {
        for (int i = 0; i < a; i++) {
            q[c][i] = nd(r);
        }
        for (int p = 0; p < c; p++) {
            double dot = 0.0;
            for (int i = 0; i < a; i++) {
                dot += q[c][i] * q[p][i];
            }
            for (int i = 0; i < a; i++) {
                q[c][i] -= dot * q[p][i];
            }
        }
        double nrm = 0.0;
        for (int i = 0; i < a; i++) {
            nrm += q[c][i] * q[c][i];
        }
        nrm = std::sqrt(nrm);
        for (int i = 0; i < a; i++) {
            q[c][i] /= nrm;
        }
    }
    std::vector<float> h((size_t) a * a);
    for (int i = 0; i < a; i++) {
        for (int c = 0; c < a; c++) {
            h[(size_t) i * a + c] = (float) q[c][i];
        }
    }
    return h;
}

// Device buffers, freed with the pool when the case ends.
struct DevPool {
    std::vector<void *> ptrs;

    template <typename T> T * alloc(size_t n) {
        void * p = nullptr;
        CHK(hipMalloc(&p, std::max<size_t>(n * sizeof(T), 4)));
        ptrs.push_back(p);
        return (T *) p;
    }

    ~DevPool() {
        for (void * p : ptrs) {
            hipFree(p);
        }
    }
};

// All device pointers of one pipeline instance. Same buffers for eager and captured runs.
struct Dev {
    float *    x = nullptr;       // [T][2560]
    int32_t *  ids = nullptr;     // [T][10]
    float *    rw = nullptr;      // [T][10]
    int64_t *  og = nullptr;      // [512] gate blob byte offsets (role 0)
    int64_t *  ou = nullptr;      // [512] up blob byte offsets (role 1)
    int64_t *  od = nullptr;      // [512] down blob byte offsets (role 2)
    uint8_t *  arena = nullptr;
    float *    ha_gu = nullptr;   // [5][5]
    float *    ha_dn = nullptr;   // [5][5]
    int32_t *  sorted = nullptr;  // [S]
    int32_t *  off = nullptr;     // [513]
    int32_t *  inv = nullptr;     // [S]
    int32_t *  ninv = nullptr;    // [1]
    uint8_t *  rscratch = nullptr;
    size_t     rbytes = 0;
    uint16_t * y = nullptr;       // [S][2560] bf16
    uint16_t * h = nullptr;       // [S][640] bf16
    uint16_t * xq16 = nullptr;    // bf16 path: [T][2560]
    uint16_t * hq16 = nullptr;    // bf16 path: [S][640]
    uint8_t *  xq8 = nullptr;     // fp8 path: [T][2560] E4M3
    float *    xs = nullptr;      // fp8 path: [T][20]
    uint8_t *  hq8 = nullptr;     // fp8 path: [S][640] E4M3
    float *    hs = nullptr;      // fp8 path: [S][5]
    uint16_t * dst = nullptr;     // [T][2560] bf16
};

// The op's sequence (ml8-moe-op.cu, ggml_cuda_ml8_moe_ffn). Returns the first HIP error.
hipError_t run_pipeline(const Dev & d, const Case & c, hipStream_t s) {
    const int T = c.T;
    const int S = T * kTopK;
    const auto kind = ml8moe::ML8Q_ROT_KRON;

    TRY(ml8_moe::ml8_moe_route_sort(d.ids, d.sorted, d.off, d.inv, d.ninv, d.rscratch, d.rbytes, T, kTopK,
                                    kE, s));

    ml8_moe::gemm_args a{};
    a.sorted = d.sorted;
    a.off    = d.off;
    a.arena  = d.arena;
    a.off0   = d.og;
    a.off1   = d.ou;
    a.n_as   = kE;
    a.top_k  = kTopK;
    a.S      = S;
    a.clamp  = kClamp;
    a.out    = d.h;

    if (!c.fp8) {
        TRY(ml8moe::rot_bf16_x(d.x, d.ha_gu, d.xq16, nullptr, T, kind, s));
        a.aq = reinterpret_cast<const uint8_t *>(d.xq16);
        a.as = nullptr;
        ml8_moe::gate_up<kEmbd, kFF, true>(a, s);
        TRY(hipGetLastError());

        TRY(ml8moe::rot_bf16_h(d.h, d.ha_dn, d.hq16, nullptr, S, kind, s));
        a.aq    = reinterpret_cast<const uint8_t *>(d.hq16);
        a.as    = nullptr;
        a.off0  = d.od;
        a.off1  = nullptr;
        a.out   = d.y;
        a.clamp = 0.0f;
        ml8_moe::down<kFF, kEmbd, true>(a, s);
        TRY(hipGetLastError());
    } else {
        TRY(ml8moe::rot_quant_x(d.x, d.ha_gu, d.xq8, d.xs, nullptr, T, kind, s));
        a.aq = d.xq8;
        a.as = d.xs;
        ml8_moe::gate_up_fp8_auto<kEmbd, kFF>(a, s);
        TRY(hipGetLastError());

        TRY(ml8moe::rot_quant_h(d.h, d.ha_dn, d.hq8, d.hs, nullptr, S, kind, s));
        a.aq    = d.hq8;
        a.as    = d.hs;
        a.off0  = d.od;
        a.off1  = nullptr;
        a.out   = d.y;
        a.clamp = 0.0f;
        ml8_moe::down_fp8_auto<kFF, kEmbd>(a, s);
        TRY(hipGetLastError());
    }

    TRY(ml8_moe::ml8_moe_combine(d.y, d.inv, d.rw, nullptr, d.dst, T, kTopK, kEmbd, s));
    return hipSuccess;
}

// Routing for T tokens: kTopK distinct experts per token, normalized positive weights.
void make_routing(Route mode, int T, std::mt19937_64 & r, std::vector<int32_t> & ids,
                  std::vector<float> & rw) {
    ids.assign((size_t) T * kTopK, 0);
    rw.assign((size_t) T * kTopK, 0.0f);
    for (int t = 0; t < T; t++) {
        std::vector<int32_t> chosen;
        if (mode == Route::OneHot) {
            chosen.push_back(kHot);
        }
        while ((int) chosen.size() < kTopK) {
            const int e = (mode == Route::Skewed && (r() % 100) < 80) ? (int) (r() % 16) : (int) (r() % kE);
            if (mode == Route::OneHot && e == kHot) {
                continue;
            }
            if (std::find(chosen.begin(), chosen.end(), e) == chosen.end()) {
                chosen.push_back(e);
            }
        }
        float sum = 0.0f;
        for (int k = 0; k < kTopK; k++) {
            const float w = urand(r, 0.05f, 1.0f);
            rw[(size_t) t * kTopK + k] = w;
            sum += w;
            ids[(size_t) t * kTopK + k] = chosen[k];
        }
        for (int k = 0; k < kTopK; k++) {
            rw[(size_t) t * kTopK + k] /= sum;
        }
    }
}

// Expert -> blob index map for one role. Permuted map: same blob multiset, experts reshuffled.
std::vector<int> make_map(std::mt19937_64 & r) {
    std::vector<int> m(kE);
    for (int e = 0; e < kE; e++) {
        m[e] = (int) (r() % kBlobs);
    }
    return m;
}

std::vector<int> permute_map(const std::vector<int> & m, std::mt19937_64 & r) {
    std::vector<int> sigma(kE);
    std::iota(sigma.begin(), sigma.end(), 0);
    std::shuffle(sigma.begin(), sigma.end(), r);
    std::vector<int> out(kE);
    for (int e = 0; e < kE; e++) {
        out[e] = m[sigma[e]];
    }
    return out;
}

struct Arena {
    std::vector<uint8_t> host;
    size_t               role_off[3][kBlobs];   // role 0 gate, 1 up, 2 down
};

// 32 packed blobs per role (gate, up: K=2560 N=640; down: K=640 N=2560), moe_v1 layout.
Arena build_arena(std::mt19937_64 & r) {
    const int K[3] = { kEmbd, kEmbd, kFF };
    const int N[3] = { kFF, kFF, kEmbd };
    Arena A;
    size_t total = 0;
    for (int role = 0; role < 3; role++) {
        for (int b = 0; b < kBlobs; b++) {
            A.role_off[role][b] = total;
            const size_t bytes = ml8_moe_v1_role_bytes(K[role], N[role]);
            total += (bytes + kAlign - 1) / kAlign * kAlign;
        }
    }
    A.host.assign(total, 0);
    for (int role = 0; role < 3; role++) {
        const int KB = K[role] / QK_ML8;
        for (int b = 0; b < kBlobs; b++) {
            std::vector<block_ml8_4> rows((size_t) N[role] * KB);
            for (auto & blk : rows) {
                blk.scale = urand(r, 0.5f * 0.02f, 1.5f * 0.02f);
                for (auto & q : blk.qs) {
                    q = (uint8_t) (r() & 0xFF);
                }
            }
            std::vector<uint8_t> lut((size_t) KB * 16);
            for (auto & v : lut) {
                v = rnd_e4m3(r);
            }
            ml8_moe_v1_pack(rows.data(), lut.data(), K[role], N[role], A.host.data() + A.role_off[role][b]);
        }
    }
    return A;
}

// Host copy of the inputs that change between rounds.
struct Inputs {
    std::vector<float>   x;
    std::vector<int32_t> ids;
    std::vector<float>   rw;
    std::vector<int64_t> og, ou, od;
};

Inputs make_inputs(int T, Route mode, const Arena & A, const std::vector<int> * maps,
                   std::mt19937_64 & r) {
    Inputs in;
    in.x.resize((size_t) T * kEmbd);
    for (auto & v : in.x) {
        v = urand(r, -1.0f, 1.0f);
    }
    make_routing(mode, T, r, in.ids, in.rw);
    std::vector<int64_t> * outs[3] = { &in.og, &in.ou, &in.od };
    for (int role = 0; role < 3; role++) {
        outs[role]->resize(kE);
        for (int e = 0; e < kE; e++) {
            (*outs[role])[e] = (int64_t) A.role_off[role][maps[role][e]];
        }
    }
    return in;
}

template <typename T> void h2d(T * d, const std::vector<T> & h, hipStream_t s) {
    CHK(hipMemcpyAsync(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice, s));
}

template <typename T> std::vector<T> d2h(const T * d, size_t n, hipStream_t s) {
    std::vector<T> h(n);
    CHK(hipStreamSynchronize(s));
    CHK(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
    return h;
}

bool any_nonzero(const std::vector<uint16_t> & v) {
    for (uint16_t x : v) {
        if (x != 0) {
            return true;
        }
    }
    return false;
}

// Runs one case. Returns true on PASS.
bool run_case(const Case & c, std::mt19937_64 & rng) {
    const int T  = c.T;
    const int S  = T * kTopK;
    const char * path = c.fp8 ? "fp8" : "bf16";

    // The path choice must match the shared rule (act_mode 0 = auto).
    const bool rule_bf16 = ml8_moe_pick_bf16_act(0, S, kE);
    const bool rule_ok   = rule_bf16 == !c.fp8;
    const int  mt        = c.fp8 ? ml8_moe::select_mt(S, kE) : 1;

    std::printf("case T=%-5d path=%-4s S=%-6d MT=%d rule=%s\n", T, path, S, mt,
                rule_ok ? "ok" : "MISMATCH");

    hipStream_t s;
    CHK(hipStreamCreate(&s));
    DevPool P;
    Dev d;

    // Buffers: sizes mirror the pool requests in ml8-moe-op.cu.
    d.x    = P.alloc<float>((size_t) T * kEmbd);
    d.ids  = P.alloc<int32_t>(S);
    d.rw   = P.alloc<float>(S);
    d.og   = P.alloc<int64_t>(kE);
    d.ou   = P.alloc<int64_t>(kE);
    d.od   = P.alloc<int64_t>(kE);
    d.ha_gu = P.alloc<float>(ml8moe::ML8Q_A * ml8moe::ML8Q_A);
    d.ha_dn = P.alloc<float>(ml8moe::ML8Q_A * ml8moe::ML8Q_A);
    d.sorted = P.alloc<int32_t>(S);
    d.off    = P.alloc<int32_t>(kE + 1);
    d.inv    = P.alloc<int32_t>(S);
    d.ninv   = P.alloc<int32_t>(1);
    d.rbytes = ml8_moe::ml8_moe_route_scratch_bytes(T, kTopK, kE);
    d.rscratch = P.alloc<uint8_t>(std::max<size_t>(d.rbytes, 4));
    d.y   = P.alloc<uint16_t>((size_t) S * kEmbd);
    d.h   = P.alloc<uint16_t>((size_t) S * kFF);
    d.dst = P.alloc<uint16_t>((size_t) T * kEmbd);
    if (!c.fp8) {
        d.xq16 = P.alloc<uint16_t>((size_t) T * kEmbd);
        d.hq16 = P.alloc<uint16_t>((size_t) S * kFF);
    } else {
        d.xq8 = P.alloc<uint8_t>((size_t) T * kEmbd);
        d.xs  = P.alloc<float>((size_t) T * (kEmbd / ml8moe::ML8Q_GROUP));
        d.hq8 = P.alloc<uint8_t>((size_t) S * kFF);
        d.hs  = P.alloc<float>((size_t) S * (kFF / ml8moe::ML8Q_GROUP));
    }

    // Arena, H_a and the first inputs (R1, O1, X1). All uploads happen before capture.
    const Arena A = build_arena(rng);
    d.arena = P.alloc<uint8_t>(A.host.size());
    CHK(hipMemcpy(d.arena, A.host.data(), A.host.size(), hipMemcpyHostToDevice));
    const std::vector<float> ha_gu = make_orthogonal5(rng);
    const std::vector<float> ha_dn = make_orthogonal5(rng);
    CHK(hipMemcpy(d.ha_gu, ha_gu.data(), ha_gu.size() * sizeof(float), hipMemcpyHostToDevice));
    CHK(hipMemcpy(d.ha_dn, ha_dn.data(), ha_dn.size() * sizeof(float), hipMemcpyHostToDevice));

    std::vector<int> maps[3] = { make_map(rng), make_map(rng), make_map(rng) };
    Inputs in = make_inputs(T, Route::Uniform, A, maps, rng);
    h2d(d.x, in.x, s);
    h2d(d.ids, in.ids, s);
    h2d(d.rw, in.rw, s);
    h2d(d.og, in.og, s);
    h2d(d.ou, in.ou, s);
    h2d(d.od, in.od, s);
    CHK(hipStreamSynchronize(s));

    bool pass = rule_ok;

    // 1. Eager reference E1.
    hipError_t err = run_pipeline(d, c, s);
    if (err != hipSuccess) {
        std::printf("  eager run failed: %s\n", hipGetErrorString(err));
        pass = false;
    }
    std::vector<uint16_t> prev = d2h(d.dst, (size_t) T * kEmbd, s);
    const bool e1_nonzero = any_nonzero(prev);
    pass = pass && e1_nonzero;

    // 2. Capture the same sequence on the same buffers.
    hipGraph_t     graph = nullptr;
    hipGraphExec_t exec  = nullptr;
    hipError_t     cerr  = hipStreamBeginCapture(s, hipStreamCaptureModeGlobal);
    hipError_t     rerr  = hipSuccess;
    hipError_t     eerr  = hipSuccess;
    if (cerr == hipSuccess) {
        rerr = run_pipeline(d, c, s);
        eerr = hipStreamEndCapture(s, &graph);
    }
    hipError_t ierr = hipSuccess;
    if (cerr == hipSuccess && rerr == hipSuccess && eerr == hipSuccess) {
        ierr = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    }
    const bool capture_ok = cerr == hipSuccess && rerr == hipSuccess && eerr == hipSuccess &&
                            ierr == hipSuccess;
    std::printf("  capture: begin=%s pipeline=%s end=%s instantiate=%s -> %s\n",
                hipGetErrorString(cerr), hipGetErrorString(rerr), hipGetErrorString(eerr),
                hipGetErrorString(ierr), capture_ok ? "OK" : "FAIL");
    if (!capture_ok) {
        pass = false;
        (void) hipGetLastError();
        if (graph) {
            hipGraphDestroy(graph);
        }
        hipStreamDestroy(s);
        std::printf("-> %s\n", pass ? "PASS" : "FAIL");
        return pass;
    }

    // 3. Replay with R1/O1/X1; must equal E1.
    CHK(hipGraphLaunch(exec, s));
    std::vector<uint16_t> g = d2h(d.dst, (size_t) T * kEmbd, s);
    const bool g1_eq = g == prev;
    std::printf("  replay 0 (R1/O1/X1, uniform): graph==eager %s\n", g1_eq ? "bitwise" : "DIFFERS");
    pass = pass && g1_eq;

    // 4. Rounds: new inputs uploaded outside the graph, then replay.
    const Route modes[kRounds] = { Route::Uniform, Route::Skewed, Route::OneHot };
    for (int r = 0; r < kRounds; r++) {
        for (int m = 0; m < 3; m++) {
            maps[m] = permute_map(maps[m], rng);
        }
        in = make_inputs(T, modes[r], A, maps, rng);
        h2d(d.x, in.x, s);
        h2d(d.ids, in.ids, s);
        h2d(d.rw, in.rw, s);
        h2d(d.og, in.og, s);
        h2d(d.ou, in.ou, s);
        h2d(d.od, in.od, s);
        CHK(hipStreamSynchronize(s));

        CHK(hipGraphLaunch(exec, s));
        const std::vector<uint16_t> G = d2h(d.dst, (size_t) T * kEmbd, s);

        err = run_pipeline(d, c, s);
        const std::vector<uint16_t> E = d2h(d.dst, (size_t) T * kEmbd, s);
        if (err != hipSuccess) {
            std::printf("  eager run failed: %s\n", hipGetErrorString(err));
        }

        const bool eq      = err == hipSuccess && G == E;
        const bool changed = G != prev;
        const bool nz      = any_nonzero(E);
        const bool ok      = eq && changed && nz;
        std::printf("  replay %d (%s routing, new offsets, new x): graph==eager %s, "
                    "graph!=previous %s -> %s\n",
                    r + 1, route_name(modes[r]), eq ? "bitwise" : "DIFFERS",
                    changed ? "yes" : "NO", ok ? "PASS" : "FAIL");
        pass = pass && ok;
        prev = E;
    }

    CHK(hipGraphExecDestroy(exec));
    CHK(hipGraphDestroy(graph));
    CHK(hipStreamDestroy(s));
    std::printf("-> %s\n", pass ? "PASS" : "FAIL");
    return pass;
}

// Fused route sort + x rotation (one launch, rot_*_x_route) must equal the separate route sort and
// rotation bit for bit: sorted, off, inv, n_invalid and the rotated activations (bf16 or e4m3 + scales).
// Decode band T in {1,2,4,8,24} (S <= 1024), both activation paths, uniform and one-hot routing.
bool run_fuse_check(std::mt19937_64 & rng) {
    constexpr int kTopKF  = 10;
    constexpr int kEF     = 512;
    constexpr int kEmbdF  = 2560;
    constexpr int kScF    = kEmbdF / ml8moe::ML8Q_GROUP;
    const int kTs[] = {1, 2, 4, 8, 24};
    hipStream_t s = nullptr;
    CHK(hipStreamCreate(&s));
    bool pass = true;

    auto same = [](const auto & a, const auto & b) {
        using E = typename std::decay_t<decltype(a)>::value_type;
        return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(E)) == 0);
    };

    for (int T : kTs) {
        for (int bf16 = 1; bf16 >= 0; --bf16) {
            for (int onehot = 0; onehot < 2; ++onehot) {
                const int S = T * kTopKF;
                std::vector<int32_t> ids((size_t) S);
                for (int i = 0; i < S; ++i) {
                    ids[i] = onehot ? 7 : (int32_t) (rng() % kEF);
                }
                std::vector<float> xf((size_t) T * kEmbdF);
                for (float & v : xf) {
                    v = urand(rng, -1.0f, 1.0f);
                }
                const std::vector<float> ha = make_orthogonal5(rng);

                DevPool p;
                int32_t * d_ids = p.alloc<int32_t>(S);
                float *   d_x   = p.alloc<float>((size_t) T * kEmbdF);
                float *   d_ha  = p.alloc<float>(25);
                h2d(d_ids, ids, s);
                h2d(d_x, xf, s);
                h2d(d_ha, ha, s);

                int32_t * sU = p.alloc<int32_t>(S), * oU = p.alloc<int32_t>(kEF + 1);
                int32_t * iU = p.alloc<int32_t>(S), * nU = p.alloc<int32_t>(1);
                int32_t * sF = p.alloc<int32_t>(S), * oF = p.alloc<int32_t>(kEF + 1);
                int32_t * iF = p.alloc<int32_t>(S), * nF = p.alloc<int32_t>(1);
                uint16_t * xqU = p.alloc<uint16_t>((size_t) T * kEmbdF), * xqF = p.alloc<uint16_t>((size_t) T * kEmbdF);
                uint8_t *  aqU = p.alloc<uint8_t>((size_t) T * kEmbdF),  * aqF = p.alloc<uint8_t>((size_t) T * kEmbdF);
                float *    scU = p.alloc<float>((size_t) T * kScF),      * scF = p.alloc<float>((size_t) T * kScF);

                // Unfused: route sort, then rotation.
                CHK(ml8_moe::ml8_moe_route_sort(d_ids, sU, oU, iU, nU, nullptr, 0, T, kTopKF, kEF, s));
                if (bf16) {
                    CHK(ml8moe::rot_bf16_x(d_x, d_ha, xqU, nullptr, T, ml8moe::ML8Q_ROT_KRON, s));
                } else {
                    CHK(ml8moe::rot_quant_x(d_x, d_ha, aqU, scU, nullptr, T, ml8moe::ML8Q_ROT_KRON, s));
                }
                // Fused: one launch.
                const ml8_moe::route_small_args ra{ d_ids, sF, oF, iF, nF, S, kEF };
                if (bf16) {
                    CHK(ml8moe::rot_bf16_x_route(d_x, d_ha, xqF, T, ml8moe::ML8Q_ROT_KRON, ra, s));
                } else {
                    CHK(ml8moe::rot_quant_x_route(d_x, d_ha, aqF, scF, T, ml8moe::ML8Q_ROT_KRON, ra, s));
                }
                CHK(hipStreamSynchronize(s));

                const bool r_sorted = same(d2h(sU, S, s), d2h(sF, S, s));
                const bool r_off    = same(d2h(oU, kEF + 1, s), d2h(oF, kEF + 1, s));
                const bool r_inv    = same(d2h(iU, S, s), d2h(iF, S, s));
                const bool r_ninv   = same(d2h(nU, 1, s), d2h(nF, 1, s));
                bool r_act = true;
                if (bf16) {
                    r_act = same(d2h(xqU, (size_t) T * kEmbdF, s), d2h(xqF, (size_t) T * kEmbdF, s));
                } else {
                    r_act = same(d2h(aqU, (size_t) T * kEmbdF, s), d2h(aqF, (size_t) T * kEmbdF, s)) &&
                            same(d2h(scU, (size_t) T * kScF, s), d2h(scF, (size_t) T * kScF, s));
                }
                const bool ok = r_sorted && r_off && r_inv && r_ninv && r_act;
                std::printf("fuse-check T=%d path=%s routing=%s: %s%s%s%s%s %s\n", T, bf16 ? "bf16" : "fp8",
                            onehot ? "one-hot" : "uniform", r_sorted ? "" : "[sorted] ",
                            r_off ? "" : "[off] ", r_inv ? "" : "[inv] ",
                            r_ninv ? "" : "[ninv] ", r_act ? "" : "[act] ", ok ? "PASS" : "FAIL");
                if (!ok) {
                    pass = false;
                }
            }
        }
    }
    CHK(hipStreamDestroy(s));
    return pass;
}

}  // namespace

int main(int argc, char ** argv) {
    (void) argc;
    (void) argv;
    const char * gate = std::getenv("PM4_ALLOW_GPU_TEST");
    if (!gate || std::strcmp(gate, "1") != 0) {
        std::fprintf(stderr,
                     "test-ml8-moe-capture: refusing to run. Set PM4_ALLOW_GPU_TEST=1 to run this GPU test.\n");
        return 2;
    }
    std::signal(SIGALRM, on_wall_clock);
    alarm(kWallClockSec);

    int ndev = 0;
    CHK(hipGetDeviceCount(&ndev));
    if (ndev < 1) {
        std::fprintf(stderr, "test-ml8-moe-capture: no HIP device\n");
        return 1;
    }
    CHK(hipSetDevice(0));
    {
        // Refuse any card but the one named by PM4_TEST_PCI_BUS (hex bus number).
        hipDeviceProp_t prop{};
        CHK(hipGetDeviceProperties(&prop, 0));
        const char * want = std::getenv("PM4_TEST_PCI_BUS");
        std::fprintf(stderr, "test-ml8-moe-capture: device 0 = %s, %s, pci bus 0x%02x\n", prop.name,
                     prop.gcnArchName, prop.pciBusID);
        if (!want || (int) std::strtol(want, nullptr, 16) != prop.pciBusID) {
            std::fprintf(stderr, "test-ml8-moe-capture: refusing: PM4_TEST_PCI_BUS=%s does not match\n",
                         want ? want : "(unset)");
            return 2;
        }
    }

    std::mt19937_64 rng(20260714ULL);
    int failed = 0, total = 0;
    for (const Case & c : kCases) {
        ++total;
        if (!run_case(c, rng)) {
            ++failed;
        }
    }
    ++total;
    if (!run_fuse_check(rng)) {
        ++failed;
    }
    std::printf("%d/%d cases passed\n", total - failed, total);
    return failed ? 1 : 0;
}
