// test-r4d-moe-ml8.hip -- standalone GPU correctness test for the ml8_4 ("form 5") routed MoE GEMM.
//
// NOT RUN BY CI. The binary refuses to start unless PM4_ALLOW_GPU_TEST=1 is set, and a SIGALRM
// guard hard-stops it after kWallClockSec seconds.
//
// What it checks: r4d_rad_moe_gemm_w4a8 with dtype "ml8_4" (two-class layout) at a list of
// runtime cases, each run at T in {1, 11, 64} tokens. The GPU bf16 output is compared with an
// fp32/double CPU reference that uses the SAME quantised activations the GPU reads, so only
// weight-side and accumulation differences remain.
//
// Cases (selected by the first command-line argument: a, b, c, or all; default all):
//   a  gate_up  K=2560 N=1280 E=8   top_k=2   (the original Flash-Next gate_up shape; data and
//                                              seeds are unchanged from the original test)
//   b  gate_up  K=2560 N=1280 E=512 top_k=10  (Qwen3.8-Flash-Next gate_up)
//   c  down     K=640  N=2560 E=512 top_k=10  (Qwen3.8-Flash-Next down)
//
// Memory: with E=512 the dequantised fp32 weights (~6.7 GB for case b) are never materialised.
// Each expert keeps only its packed host data (block_ml8_4 rows, E4M3 LUT, repacked 4-bit codes,
// bf16 scales), and the CPU reference dequantises one weight row at a time with
// dequantize_row_ml8_4_with_lut into a K-float scratch buffer. Host RAM for case b is about
// 1.8 GB (blocks 0.94 GB + codes 0.84 GB + scales 0.05 GB); device RAM for case b is about 0.9 GB
// of weight planes.
//
// ---- Activation format (host quantiser below, matches radiance's r4d_quant_act_fp8) ----
//   Aq  : E4M3 (OCP E4M3fn: 1 sign, 4 exponent, 3 mantissa, bias 7, max finite 448, no inf,
//         0x7F/0xFF NaN), row-major [T][K], one byte per element.
//   As  : f32 [T][K/128], one scale per (token, 128 of K). scale = amax / 448 over the block
//         (1.0 for an all-zero block). Codes are round-to-nearest-even of x / scale, clamped to
//         +-448. Dequantised value = decode(code) * scale.
//
// ---- Weight format (ml8_4 -> form 5, built with ml8_4_w4_repack.h) ----
//   codes  [E][N][K/2] nibbles, radiance packing (see ml8_4_w4_repack.h).
//   scales [E][N][K/64] bf16, one per (row, 64 of K).
//   tables [E][K/64][16] E4M3 bytes, the expert's ml8 LUT, unchanged.
//   Dequantised weight element = decode(table[g][code]) * scale[n][g], g = k / 64.
//
// ---- Operand list passed to r4d_rad_moe_gemm_w4a8 (RadArgs::t, positional) ----
//   0  Aq          F8E4M3 [T][K]
//   1  As          F32    [T][K/128]
//   2  W even      R4D_DT_MOEW4 [E/2][N][K]   (even experts; 4-bit, stride[2]=1)
//   3  Ws even     BF16   [E/2][N][K/64]
//   4  sorted      I32    [S]               (S = T * top_k)
//   5  off         I32    [E + 1]
//   6  W odd       R4D_DT_MOEW4 [E/2][N][K]  (odd experts)
//   7  Ws odd      BF16   [E/2][N][K/64]
//   8  Y           BF16   [S][N]            (rows in sorted order)
//   9  T even      F8E4M3 [E/2][K/64][16]
//   10 T odd       F8E4M3 [E/2][K/64][16]
//   Params: N, K, n_expert=E, top_k, M=T, parts=1, group=128, a_order="token", dtype="ml8_4".
//
// ---- Routing (host, no scatter kernel) ----
//   Each token picks top_k distinct experts. Flat slot f = tok * top_k + slot, expert_of[f].
//   sorted = stable counting sort of the slots by expert, so sorted[i] is a flat slot and its
//   token is sorted[i] / top_k (a_order "token"). off[e] is the first row of expert e.
//   Expert e (even: class 0, entry e/2; odd: class 1, entry e/2) owns rows [off[e], off[e+1]).
//
// Limits (r4d_moe_sort.h kMaxExpert = 512): the scatter, blockmap and run-search paths size their
// per-expert arrays by kMaxExpert, and the router uses MAXOWN=16 (16 * 32 lanes = 512) above 256
// experts. E=512 is at the limit and accepted.
//
// Build (see the report for the exact command):
//   hipcc -std=c++20 --offload-arch=gfx1201 -O3 -DNDEBUG -ffp-contract=off \
//     -I ggml/src/ggml-cuda/r4d-moe -I ggml/include -I ggml/src \
//     tests/test-r4d-moe-ml8.hip ggml/src/ggml-cuda/r4d-moe/r4d_moe.hip \
//     -o build-r4dmoe/test-r4d-moe-ml8 -Wl,-rpath,<libggml-base dir> <libggml-base.so>

#include <hip/hip_runtime.h>

#include "r4d_moe_ml8.h"
#include "ml8_4_w4_repack.h"
#include "ggml-common.h"
#include "ggml-quants.h"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <csignal>
#include <initializer_list>
#include <numeric>
#include <random>
#include <vector>

// ---- link-time stubs for radiance symbols defined in libr4d/r4d_rows.cpp (not vendored) ----
// r4d_emit.h reads the dispatch log and r4d_gemm_args.h's cfg_for calls r4d_cfg_gemm. Neither is
// on the ml8_4 MoE launch path (the launch never calls cfg_for; only a dense GEMM in r4d_moe.hip
// does), so they are defined here, not vendored. The log globals use radiance's own initialisers:
// logging stays off. r4d_cfg_gemm returns "no tuned point" (all zero), which cfg_for maps to its
// built-in defaults; radiance's real tables (TUNE in r4d_rows.cpp) are not reproduced.
const void** r4d_dispatch_log = nullptr;
int          r4d_dispatch_cap = 0;
int          r4d_dispatch_n   = 0;

extern "C" void r4d_cfg_gemm(const RadArgs*, R4dGemmCfg* out) {
    out->wv = out->sk = out->mb = out->npw = out->nt = 0;
}

namespace {

// One runtime case. case_idx picks the weight seed (0x6d6c3834 + case_idx) and the activation
// seed base (0x6d6c0000 + case_idx * 0x10000); case a (case_idx 0) reproduces the original seeds.
struct CaseSpec {
    char        letter;
    const char* kind;      // "gate_up" or "down", for the report only
    int         K, N, E, top_k;
    uint32_t    case_idx;
};

constexpr CaseSpec kCases[] = {
    { 'a', "gate_up", 2560, 1280,   8,  2, 0 },
    { 'b', "gate_up", 2560, 1280, 512, 10, 1 },
    { 'c', "down",     640, 2560, 512, 10, 2 },
};
constexpr int kTokenCounts[] = { 1, 11, 64 };
constexpr double kRelFroTol  = 1e-2;
constexpr unsigned kWallClockSec = 300;

#define CHECK_HIP(call)                                                                   \
    do {                                                                                  \
        hipError_t e_ = (call);                                                           \
        if (e_ != hipSuccess) {                                                           \
            std::fprintf(stderr, "%s:%d: HIP error %d (%s) from %s\n", __FILE__, __LINE__, \
                         (int) e_, hipGetErrorString(e_), #call);                         \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

#define CHECK_RAD(call)                                                                   \
    do {                                                                                  \
        int rc_ = (call);                                                                 \
        if (rc_ != RAD_OK) {                                                              \
            std::fprintf(stderr, "%s:%d: r4d returned %d from %s\n", __FILE__, __LINE__,  \
                         rc_, #call);                                                     \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

// SIGALRM: the wall-clock guard. Async-signal-safe write, then _exit.
void on_wall_clock(int) {
    const char msg[] = "test-r4d-moe-ml8: wall-clock guard fired, aborting\n";
    if (write(2, msg, sizeof msg - 1) < 0) {
    }
    _exit(124);
}

// ---- E4M3 host codec -----------------------------------------------------------------------

// Independent OCP E4M3fn decode (bias 7, no inf, S.1111.111 = NaN).
float e4m3_decode(uint8_t x) {
    const int s = (x >> 7) & 1;
    const int e = (x >> 3) & 0xF;
    const int m = x & 0x7;
    if (e == 0xF && m == 7) return std::nanf("");
    const double v = (e == 0) ? std::ldexp(m / 8.0, -6) : std::ldexp(1.0 + m / 8.0, e - 7);
    return (float) (s ? -v : v);
}

// Round-to-nearest-even encode of a finite float, saturating at +-448. Positive codes 0x00..0x7E
// are strictly increasing in value, so binary search for the bracket, then break ties to the
// even code (mantissa LSB 0).
uint8_t e4m3_encode_rne(float x) {
    const uint8_t sign = std::signbit(x) ? 0x80 : 0x00;
    float a = std::fabs(x);
    if (a > 448.0f) a = 448.0f;
    int lo = 0, hi = 126;
    while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (e4m3_decode((uint8_t) mid) <= a) lo = mid; else hi = mid - 1;
    }
    int best = lo;
    if (lo < 126) {
        const float d0 = a - e4m3_decode((uint8_t) lo);
        const float d1 = e4m3_decode((uint8_t) (lo + 1)) - a;
        if (d1 < d0 || (d1 == d0 && ((lo + 1) % 2 == 0))) best = lo + 1;
    }
    return (uint8_t) (sign | best);
}

uint8_t rand_e4m3_finite(std::mt19937& rng) {
    std::uniform_int_distribution<int> d(0, 255);
    for (;;) {
        const uint8_t v = (uint8_t) d(rng);
        if (v != 0x7F && v != 0xFF) return v;
    }
}

float bf16_bits_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float round_to_bf16(float f) { return bf16_bits_to_f32(ml8_4_w4_f32_to_bf16_rne(f)); }

// ---- weights -------------------------------------------------------------------------------

// Packed host data for one expert. No fp32 copy: the reference dequantises rows on demand.
struct ExpertW {
    std::vector<block_ml8_4> blocks;   // [N * K/64]
    std::vector<uint8_t>     lut;      // [K/64 * 16]
    std::vector<uint8_t>     codes;    // repacked [N * K/2]
    std::vector<uint16_t>    scales;   // repacked [N * K/64] bf16
};

// Random ml8 expert. Scales are bf16-exact so the CPU reference and the GPU's bf16 scale plane
// see identical weights. Experts are drawn in index order from one stream per case, so expert e
// depends only on (case seed, e).
void make_expert(std::mt19937& rng, const CaseSpec& cs, ExpertW& ex) {
    const int G = cs.K / 64;
    ex.blocks.resize((size_t) cs.N * G);
    ex.lut.resize((size_t) G * 16);
    std::uniform_real_distribution<float> sd(-2.0f, 2.0f);
    std::uniform_int_distribution<int> qd(0, 255);
    for (auto& b : ex.lut) b = rand_e4m3_finite(rng);
    for (auto& b : ex.blocks) {
        b.scale = round_to_bf16(sd(rng));
        for (auto& q : b.qs) q = (uint8_t) qd(rng);
    }
    ex.codes.assign((size_t) cs.N * cs.K / 2, 0);
    ex.scales.assign((size_t) cs.N * G, 0);
    ml8_4_repack_expert_w4(ex.blocks.data(), cs.K, cs.N, ex.codes.data(), ex.scales.data());
}

// Dequantise one weight row (row n of an expert) into out[K], the CPU reference's weight.
void dequant_row(const ExpertW& ex, const CaseSpec& cs, int n, float* out) {
    dequantize_row_ml8_4_with_lut(&ex.blocks[(size_t) n * (cs.K / 64)], ex.lut.data(), out, cs.K);
}

// ---- activations -----------------------------------------------------------------------------

struct ActQ {
    std::vector<uint8_t> q;       // [T][K] E4M3 codes (what the GPU reads)
    std::vector<float>   scale;   // [T][K/128]
    std::vector<float>   deq;     // [T][K] decode(q) * scale, the CPU reference's activation
};

ActQ quantize_acts(const std::vector<float>& x, int T, int K) {
    const int KB = K / 128;
    ActQ a;
    a.q.resize((size_t) T * K);
    a.scale.resize((size_t) T * KB);
    a.deq.resize((size_t) T * K);
    for (int t = 0; t < T; ++t) {
        for (int b = 0; b < KB; ++b) {
            const float* xb = &x[(size_t) t * K + (size_t) b * 128];
            float amax = 0.0f;
            for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(xb[i]));
            const float s = amax > 0.0f ? amax / 448.0f : 1.0f;
            const float inv = 1.0f / s;
            a.scale[(size_t) t * KB + b] = s;
            for (int i = 0; i < 128; ++i) {
                const uint8_t c = e4m3_encode_rne(xb[i] * inv);
                const size_t idx = (size_t) t * K + (size_t) b * 128 + i;
                a.q[idx] = c;
                a.deq[idx] = e4m3_decode(c) * s;
            }
        }
    }
    return a;
}

// ---- device helpers --------------------------------------------------------------------------

std::vector<void*> g_allocs;

void free_allocs() {
    for (void* p : g_allocs) CHECK_HIP(hipFree(p));
    g_allocs.clear();
}

template <class T>
T* dev_upload(const std::vector<T>& v) {
    T* d = nullptr;
    const size_t bytes = v.size() * sizeof(T);
    CHECK_HIP(hipMalloc((void**) &d, bytes));
    g_allocs.push_back(d);
    CHECK_HIP(hipMemcpy(d, v.data(), bytes, hipMemcpyHostToDevice));
    return d;
}

template <class T>
T* dev_alloc(size_t n) {
    T* d = nullptr;
    CHECK_HIP(hipMalloc((void**) &d, n * sizeof(T)));
    g_allocs.push_back(d);
    return d;
}

// Contiguous row-major tensor with element strides (the 4-bit plane's strides are elements).
RadTensor make_tensor(void* data, uint32_t dtype, std::initializer_list<int64_t> shape) {
    RadTensor t;
    std::memset(&t, 0, sizeof t);
    t.data = data;
    t.dtype = dtype;
    t.rank = (uint32_t) shape.size();
    int i = 0;
    for (int64_t s : shape) t.shape[i++] = s;
    int64_t acc = 1;
    for (int j = (int) t.rank - 1; j >= 0; --j) {
        t.stride[j] = acc;
        acc *= t.shape[j];
    }
    return t;
}

RadParam pint(const char* k, long long v) {
    RadParam p;
    std::memset(&p, 0, sizeof p);
    p.key = k;
    p.kind = RAD_P_INT;
    p.ival = v;
    return p;
}

RadParam pstr(const char* k, const char* v) {
    RadParam p;
    std::memset(&p, 0, sizeof p);
    p.key = k;
    p.kind = RAD_P_STR;
    p.sval = v;
    return p;
}

// ---- device-resident weight set (built once per case, shared by every token count) ------------

struct WeightSet {
    void* wq[2];      // R4D_DT_MOEW4 stacked planes, class 0 (even) and 1 (odd)
    void* ws[2];      // bf16 scales
    void* tab[2];     // E4M3 tables
};

WeightSet upload_weights(const std::vector<ExpertW>& experts, const CaseSpec& cs) {
    const size_t C   = (size_t) cs.E / 2;
    const size_t G   = (size_t) cs.K / 64;
    const size_t wq_row  = (size_t) cs.N * cs.K / 2;   // bytes per expert
    const size_t ws_row  = (size_t) cs.N * G;          // bf16 elements per expert
    const size_t tab_row = G * 16;                     // bytes per expert
    WeightSet w{};
    for (int q = 0; q < 2; ++q) {
        uint8_t*  wq = dev_alloc<uint8_t>(C * wq_row);
        uint16_t* ws = dev_alloc<uint16_t>(C * ws_row);
        uint8_t*  tb = dev_alloc<uint8_t>(C * tab_row);
        for (int e = q; e < cs.E; e += 2) {
            const size_t ent = (size_t) (e / 2);
            const ExpertW& ex = experts[(size_t) e];
            CHECK_HIP(hipMemcpy(wq + ent * wq_row, ex.codes.data(), wq_row, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(ws + ent * ws_row, ex.scales.data(), ws_row * sizeof(uint16_t),
                                hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(tb + ent * tab_row, ex.lut.data(), tab_row, hipMemcpyHostToDevice));
        }
        w.wq[q]  = wq;
        w.ws[q]  = ws;
        w.tab[q] = tb;
    }
    return w;
}

// ---- one token count -------------------------------------------------------------------------

bool run_case(hipStream_t stream, const std::vector<ExpertW>& experts, const WeightSet& W,
              const CaseSpec& cs, int T, uint64_t seed) {
    const int K = cs.K, N = cs.N, E = cs.E, top_k = cs.top_k;
    const int G = K / 64, KB = K / 128, C = E / 2;
    const int64_t S = (int64_t) T * top_k;
    std::mt19937 rng(seed);

    // Activations and their E4M3 quantisation.
    std::vector<float> x((size_t) T * K);
    std::uniform_real_distribution<float> ud(-2.0f, 2.0f);
    for (auto& v : x) v = ud(rng);
    const ActQ aq = quantize_acts(x, T, K);

    // Routing: distinct experts per token, then a stable counting sort of the slots by expert.
    std::vector<int> expert_of((size_t) S);
    std::vector<int> ids(E);
    std::iota(ids.begin(), ids.end(), 0);
    for (int t = 0; t < T; ++t) {
        std::shuffle(ids.begin(), ids.end(), rng);
        for (int j = 0; j < top_k; ++j) expert_of[(size_t) t * top_k + j] = ids[(size_t) j];
    }
    std::vector<int32_t> sorted, off((size_t) E + 1, 0);
    for (int e = 0; e < E; ++e) {
        for (int64_t f = 0; f < S; ++f)
            if (expert_of[(size_t) f] == e) sorted.push_back((int32_t) f);
        off[(size_t) e + 1] = (int32_t) sorted.size();
    }

    // Device operands.
    void* Aq_d = dev_upload(aq.q);
    void* As_d = dev_upload(aq.scale);
    void* sorted_d = dev_upload(sorted);
    void* off_d = dev_upload(off);
    uint16_t* Y_d = dev_alloc<uint16_t>((size_t) S * N);
    CHECK_HIP(hipMemset(Y_d, 0, (size_t) S * N * sizeof(uint16_t)));

    RadTensor ops[11];
    ops[0]  = make_tensor(Aq_d, RAD_F8E4M3, { T, K });
    ops[1]  = make_tensor(As_d, RAD_F32, { T, KB });
    ops[2]  = make_tensor(W.wq[0], (uint32_t) R4D_DT_MOEW4, { C, N, K });
    ops[3]  = make_tensor(W.ws[0], RAD_BF16, { C, N, G });
    ops[4]  = make_tensor(sorted_d, RAD_I32, { S });
    ops[5]  = make_tensor(off_d, RAD_I32, { E + 1 });
    ops[6]  = make_tensor(W.wq[1], (uint32_t) R4D_DT_MOEW4, { C, N, K });
    ops[7]  = make_tensor(W.ws[1], RAD_BF16, { C, N, G });
    ops[8]  = make_tensor(Y_d, RAD_BF16, { S, N });
    ops[9]  = make_tensor(W.tab[0], RAD_F8E4M3, { C, G, 16 });
    ops[10] = make_tensor(W.tab[1], RAD_F8E4M3, { C, G, 16 });

    RadParam params[9];
    params[0] = pint("N", N);
    params[1] = pint("K", K);
    params[2] = pint("n_expert", E);
    params[3] = pint("top_k", top_k);
    params[4] = pint("M", T);
    params[5] = pint("parts", 1);
    params[6] = pint("group", 128);
    params[7] = pstr("a_order", "token");
    params[8] = pstr("dtype", "ml8_4");

    RadArgs args;
    std::memset(&args, 0, sizeof args);
    args.t = ops;
    args.n_t = 11;
    args.p = params;
    args.n_p = 9;
    args.scratch = nullptr;        // uniform grid; the run map is optional
    args.scratch_bytes = 0;
    args.world_size = 1;
    args.kv_used_max_h = -1;

    CHECK_RAD(r4d_rad_moe_gemm_w4a8(&args, (RadStream) stream));
    CHECK_HIP(hipStreamSynchronize(stream));
    CHECK_HIP(hipGetLastError());

    std::vector<uint16_t> yh((size_t) S * N);
    CHECK_HIP(hipMemcpy(yh.data(), Y_d, yh.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));

    // CPU reference: row i of expert e (off[e] <= i < off[e+1]) is W_e @ x_q[token of sorted[i]].
    // Each weight row is dequantised on demand into wrow, so only one row of fp32 is live.
    double num = 0.0, den = 0.0, max_abs_err = 0.0, max_abs_ref = 0.0;
    bool finite = true;
    std::vector<float> wrow((size_t) K);
    for (int e = 0; e < E; ++e) {
        const ExpertW& ex = experts[(size_t) e];
        for (int32_t i = off[(size_t) e]; i < off[(size_t) e + 1]; ++i) {
            const int tok = sorted[(size_t) i] / top_k;
            const float* xr = &aq.deq[(size_t) tok * K];
            for (int n = 0; n < N; ++n) {
                dequant_row(ex, cs, n, wrow.data());
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += (double) wrow[(size_t) k] * (double) xr[k];
                const float gpu = bf16_bits_to_f32(yh[(size_t) i * N + n]);
                if (!std::isfinite(gpu)) finite = false;
                const double d = (double) gpu - acc;
                num += d * d;
                den += acc * acc;
                max_abs_err = std::max(max_abs_err, std::fabs(d));
                max_abs_ref = std::max(max_abs_ref, std::fabs(acc));
            }
        }
    }
    const double rel_fro = den > 0.0 ? std::sqrt(num / den) : 1.0e30;
    const bool pass = finite && den > 0.0 && rel_fro <= kRelFroTol;
    std::printf("[%c] T=%-3d slots=%-4lld max_abs_err=%.5g max_abs_ref=%.5g rel_fro=%.5g (tol %.0e) %s\n",
                cs.letter, T, (long long) S, max_abs_err, max_abs_ref, rel_fro, kRelFroTol,
                pass ? "PASS" : "FAIL");
    return pass;
}

}  // namespace

int main(int argc, char** argv) {
    const char* gate = std::getenv("PM4_ALLOW_GPU_TEST");
    if (!gate || std::strcmp(gate, "1") != 0) {
        std::fprintf(stderr,
                     "test-r4d-moe-ml8: refusing to run. Set PM4_ALLOW_GPU_TEST=1 to run this GPU test.\n");
        return 2;
    }
    // Case selector: a, b, c, or all (default all).
    const char* sel = argc > 1 ? argv[1] : "all";
    const bool sel_all = std::strcmp(sel, "all") == 0;
    if (!sel_all && !(std::strlen(sel) == 1 && sel[0] >= 'a' && sel[0] <= 'c')) {
        std::fprintf(stderr, "usage: %s [a|b|c|all]\n", argv[0]);
        return 2;
    }
    std::signal(SIGALRM, on_wall_clock);
    alarm(kWallClockSec);

    int ndev = 0;
    CHECK_HIP(hipGetDeviceCount(&ndev));
    if (ndev < 1) {
        std::fprintf(stderr, "test-r4d-moe-ml8: no HIP device\n");
        return 1;
    }
    CHECK_HIP(hipSetDevice(0));
    {
        // Refuse any card but the one named by PM4_TEST_PCI_BUS (hex bus number), so a wrong
        // HIP_VISIBLE_DEVICES cannot land the test on a card that is serving or driving a display.
        hipDeviceProp_t prop{};
        CHECK_HIP(hipGetDeviceProperties(&prop, 0));
        const char* want = std::getenv("PM4_TEST_PCI_BUS");
        std::fprintf(stderr, "test-r4d-moe-ml8: device 0 = %s, %s, pci bus 0x%02x\n", prop.name,
                     prop.gcnArchName, prop.pciBusID);
        if (!want || (int) std::strtol(want, nullptr, 16) != prop.pciBusID) {
            std::fprintf(stderr, "test-r4d-moe-ml8: refusing: PM4_TEST_PCI_BUS=%s does not match\n",
                         want ? want : "(unset)");
            return 2;
        }
    }
    hipStream_t stream = nullptr;
    CHECK_HIP(hipStreamCreate(&stream));

    bool all_pass = true;
    for (const CaseSpec& cs : kCases) {
        if (!sel_all && sel[0] != cs.letter) continue;
        // Packed per-expert host data only; the wrng stream is consumed in expert-index order.
        std::mt19937 wrng(0x6d6c3834u + cs.case_idx);
        std::vector<ExpertW> experts((size_t) cs.E);
        for (auto& ex : experts) make_expert(wrng, cs, ex);
        const WeightSet W = upload_weights(experts, cs);
        for (int T : kTokenCounts) {
            all_pass &= run_case(stream, experts, W, cs, T,
                                 0x6d6c0000u + cs.case_idx * 0x10000u + (uint64_t) T);
        }
        free_allocs();
    }

    CHECK_HIP(hipStreamDestroy(stream));
    std::printf("%s\n", all_pass ? "ALL PASS" : "FAILURES");
    return all_pass ? 0 : 1;
}
