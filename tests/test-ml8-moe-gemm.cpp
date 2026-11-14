// test-ml8-moe-gemm.cpp -- self-contained test for ml8-moe-gemm.cu.
//
// Builds random ml8-4 expert blobs with its OWN packer (moe_v1 layout, see ml8-moe-gemm.cuh), random
// activations and routing, then runs gate_up<2560,640> and down<640,2560> with n_as=512, top_k=10.
//
// Part 1 (40 cases): decode shapes, T in {1,3,8,24,64}, fp8 and bf16 activations, uniform and skewed
//   routing. Full CPU reference on every row. Each case runs twice and must be bitwise identical.
// Part 2 (24 cases): fp8 prefill tiles, T in {128,256,512,2048}, uniform, skewed and one-hot-expert
//   routing (one-hot: every token's slot 0 is the same expert, one run of T rows). For each case MT=1
//   is the reference tile: MT=2 and MT=4 must be bitwise equal to it, MT=1 must be run-to-run
//   identical, and the MT=4 output is checked against the CPU reference on every stride-th sorted row.
//
// CPU reference: per 64-K group P_g in double cast to f32, pair fold in f32 (ml8-moe-ref.h).
// Tolerance: relative Frobenius error <= 2e-3 and max |err| <= 4 bf16 ulps of the reference's max |ref|.

#include "../ggml/src/ggml-cuda/ml8-moe/ml8-moe-gemm.cuh"
#include "../ggml/src/ml8-moe-ref.h"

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

#define CHECK(x)                                                                         \
    do {                                                                                 \
        hipError_t e_ = (x);                                                             \
        if (e_ != hipSuccess) {                                                          \
            fprintf(stderr, "%s:%d HIP error: %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); \
            exit(1);                                                                     \
        }                                                                                \
    } while (0)

namespace {

constexpr int kE     = 512;   // n_as
constexpr int kTopK  = 10;
constexpr int kBlobs = 32;    // distinct blobs per role; the 512-entry pointer tables map experts onto them
constexpr int kEmbd  = 2560;  // n_embd
constexpr int kFF    = 640;   // n_ff
constexpr float kClamp = 4.0f;
constexpr int kHotExpert = 37;

enum class Route { Uniform, Skewed, OneHot };

// Random E4M3 byte with exponent 1..10 (no subnormals, no NaN encodings).
uint8_t rnd_e4m3(std::mt19937_64& r) {
    const uint8_t s = (uint8_t)(r() & 1);
    const int ex = 1 + (int)(r() % 10);
    const int m  = (int)(r() % 8);
    return (uint8_t)((s << 7) | (ex << 3) | m);
}

// Size of one bf16 ulp at magnitude |x| (bf16 has 7 stored mantissa bits).
float bf16_ulp(float x) {
    x = std::fabs(x);
    if (x == 0.0f) return 0.0f;
    int e;
    std::frexp(x, &e);  // x = m * 2^e, m in [0.5, 1)
    return std::ldexp(1.0f, e - 8);
}

// One expert blob in logical form plus its packed bytes.
struct Blob {
    int N = 0, K = 0, G = 0;
    std::vector<uint8_t> code;   // [N][K], nibble 0..15
    std::vector<float>   scale;  // [N][G]
    std::vector<uint8_t> lut;    // [G][16], E4M3
    std::vector<uint8_t> bytes;  // packed moe_v1 blob
};

Blob make_blob(int N, int K, std::mt19937_64& r) {
    Blob b;
    b.N = N;
    b.K = K;
    b.G = K / 64;
    b.code.resize((size_t)N * K);
    for (auto& c : b.code) c = (uint8_t)(r() & 15);
    b.scale.resize((size_t)N * b.G);
    std::uniform_real_distribution<float> sd(0.5f * 0.02f, 1.5f * 0.02f);
    for (auto& s : b.scale) s = sd(r);
    b.lut.resize((size_t)b.G * 16);
    for (auto& v : b.lut) v = rnd_e4m3(r);

    // ---- packer (moe_v1, TRFEED lane order) ----
    const size_t codes_bytes = (size_t)N * K / 2;
    const size_t sc_off      = codes_bytes;
    const size_t lut_off     = sc_off + (size_t)N * b.G * 4;
    b.bytes.assign(ml8_moe::blob_bytes(K, N), 0);
    for (int n = 0; n < N; ++n) {
        const int nt = n / 16, nl = n % 16;
        for (int k = 0; k < K; ++k) {
            const int kt = k / 16, kl = k % 16;
            const int L = nl | (((kl >> 3) & 1) << 4);
            const int s = kl & 7;
            const size_t tile = (size_t)nt * (K / 16) + kt;
            const size_t byte = tile * 128 + (size_t)L * 4 + (size_t)(s & 3);
            const uint8_t idx = b.code[(size_t)n * K + k];
            b.bytes[byte] |= (uint8_t)(s >= 4 ? (idx << 4) : idx);
        }
        for (int g = 0; g < b.G; ++g) {
            const size_t fi = ((size_t)nt * b.G + g) * 16 + nl;
            const float sv = b.scale[(size_t)n * b.G + g];
            std::memcpy(&b.bytes[sc_off + fi * 4], &sv, 4);
        }
    }
    for (size_t i = 0; i < b.lut.size(); ++i) b.bytes[lut_off + i] = b.lut[i];
    return b;
}

// Dense logical weights W[n][k] = E4M3 value of lut[g][code[n][k]] (reference only).
void dense_weights(const Blob& b, std::vector<float>& W) {
    W.resize((size_t)b.N * b.K);
    for (int n = 0; n < b.N; ++n)
        for (int k = 0; k < b.K; ++k) {
            const int g = k / 64;
            W[(size_t)n * b.K + k] = ml8ref::e4m3_decode(b.lut[g * 16 + b.code[(size_t)n * b.K + k]]);
        }
}

// Row fold in the GPU order (ml8-moe-ref.h): per 128-K pair ascending, P_g = 64-K group dot in double
// cast to f32, v = P_even*s_even + P_odd*s_odd, acc += v*as. bf16 activations pass as = 1.0f.
float ref_fold_row(const float* W, const float* af, const float* scale_row, const float* as, int K) {
    float acc = 0.0f;
    for (int p = 0; p < K / 128; ++p) {
        const float P0 = ml8ref::gemm_group_sum(W + (2 * p) * 64, af + (2 * p) * 64);
        const float P1 = ml8ref::gemm_group_sum(W + (2 * p + 1) * 64, af + (2 * p + 1) * 64);
        acc = ml8ref::gemm_fold_pair(acc, P0, scale_row[2 * p], P1, scale_row[2 * p + 1], as[p]);
    }
    return acc;
}

struct Routing {
    std::vector<int32_t> sorted;  // [S] pair ids, grouped by expert, stable
    std::vector<int32_t> off;     // [kE+1]
};

Routing make_routing(int T, Route mode, std::mt19937_64& r) {
    const int S = T * kTopK;
    std::vector<int> asg(S);
    for (int t = 0; t < T; ++t) {
        std::vector<int> chosen;
        if (mode == Route::OneHot) chosen.push_back(kHotExpert);
        while ((int)chosen.size() < kTopK) {
            const int e = (mode == Route::Skewed && (r() % 100) < 80) ? (int)(r() % 16) : (int)(r() % kE);
            if (mode == Route::OneHot && e == kHotExpert) continue;   // keep the run exactly T rows
            if (std::find(chosen.begin(), chosen.end(), e) == chosen.end()) chosen.push_back(e);
        }
        for (int j = 0; j < kTopK; ++j) asg[t * kTopK + j] = chosen[j];
    }
    Routing R;
    R.sorted.resize(S);
    std::iota(R.sorted.begin(), R.sorted.end(), 0);
    std::stable_sort(R.sorted.begin(), R.sorted.end(), [&](int x, int y) { return asg[x] < asg[y]; });
    R.off.assign(kE + 1, 0);
    for (int i = 0; i < S; ++i) R.off[asg[i] + 1]++;
    for (int e = 0; e < kE; ++e) R.off[e + 1] += R.off[e];
    return R;
}

struct Metrics {
    double rel_frob = 0, max_abs = 0, max_rel = 0, ref_max = 0, ulp_max = 0;
    long elem_fail = 0;
};

Metrics compare(const std::vector<float>& ref_b, const std::vector<uint16_t>& out) {
    Metrics m;
    double num = 0, den = 0;
    for (float r : ref_b) m.ref_max = std::max(m.ref_max, (double)std::fabs(r));
    const float floor_mag = (float)(1e-3 * m.ref_max);
    for (size_t i = 0; i < ref_b.size(); ++i) {
        const float o = ml8ref::bf16_to_f32(out[i]);
        const float r = ref_b[i];
        const double err = (double)o - (double)r;
        num += err * err;
        den += (double)r * r;
        m.max_abs = std::max(m.max_abs, std::fabs(err));
        const float mag = std::max(std::fabs(r), floor_mag);
        m.max_rel = std::max(m.max_rel, std::fabs(err) / mag);
        if (std::fabs(err) > 4.0 * bf16_ulp(mag)) m.elem_fail++;
    }
    m.rel_frob = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    m.ulp_max = bf16_ulp((float)m.ref_max);
    return m;
}

struct Result {
    Metrics m;
    bool pass = false;
};

// Uploads kBlobs packed blobs of shape (N, K); fills the per-expert pointer table (random blob per
// expert) and keeps the logical blobs and the index map for the reference.
// All three roles live in ONE device arena (the kernel gets arena + off[e]). Blobs are 256-B aligned.
struct RoleBlobs {
    std::vector<Blob> logical;
    std::vector<int> idx;           // [kE] expert -> blob
    std::vector<int64_t> off;       // [kE] byte offset of the expert's blob inside the arena (host)
    int64_t* d_off = nullptr;       // [kE] device copy of off (the offset table the kernel reads)
};

uint8_t* g_arena = nullptr;         // device arena shared by gate, up and down

// Appends kBlobs packed blobs of shape (N, K) to the host arena and fills the per-expert offset
// table (random blob per expert) and the logical blobs / index map for the reference.
RoleBlobs build_role(int N, int K, std::mt19937_64& r, std::vector<uint8_t>& arena) {
    RoleBlobs rb;
    const size_t bb = ml8_moe::blob_bytes(K, N);
    std::vector<int64_t> base(kBlobs);
    for (int i = 0; i < kBlobs; ++i) {
        rb.logical.push_back(make_blob(N, K, r));
        arena.resize((arena.size() + 255) & ~(size_t)255, 0);
        base[i] = (int64_t)arena.size();
        arena.insert(arena.end(), rb.logical.back().bytes.data(), rb.logical.back().bytes.data() + bb);
    }
    rb.idx.resize(kE);
    rb.off.resize(kE);
    for (int e = 0; e < kE; ++e) {
        rb.idx[e] = (int)(r() % kBlobs);
        rb.off[e] = base[rb.idx[e]];
    }
    return rb;
}

// Uploads the arena once and each role's offset table.
void upload_arena(const std::vector<uint8_t>& arena) {
    CHECK(hipMalloc(&g_arena, arena.size()));
    CHECK(hipMemcpy(g_arena, arena.data(), arena.size(), hipMemcpyHostToDevice));
}

void upload_offsets(RoleBlobs& rb) {
    CHECK(hipMalloc(&rb.d_off, kE * sizeof(int64_t)));
    CHECK(hipMemcpy(rb.d_off, rb.off.data(), kE * sizeof(int64_t), hipMemcpyHostToDevice));
}

void free_role(RoleBlobs& rb) {
    CHECK(hipFree(rb.d_off));
}

// One set of inputs: routing, activations and their device copies.
struct Inputs {
    bool gu = false, bf16 = false;
    int T = 0, S = 0, K = 0, N = 0, KS = 0, rows = 0;
    Routing R;
    std::vector<uint8_t> aq;     // fp8 E4M3 bytes or bf16 bytes, [rows][K]
    std::vector<float> as;       // fp8 only, [rows][K/128]
    std::vector<float> rowval;   // activation values as float (reference only), [rows][K]
    uint8_t* d_aq = nullptr;
    float* d_as = nullptr;
    int32_t* d_sorted = nullptr;
    int32_t* d_off = nullptr;
};

Inputs make_inputs(bool gu, bool bf16, int T, Route mode, std::mt19937_64& r) {
    Inputs in;
    in.gu = gu;
    in.bf16 = bf16;
    in.T = T;
    in.S = T * kTopK;
    in.K = gu ? kEmbd : kFF;
    in.N = gu ? kFF : kEmbd;
    in.KS = in.K / 128;
    // gate_up reads aq_x[token]; down reads aq_h[sorted row].
    in.rows = gu ? T : in.S;
    in.R = make_routing(T, mode, r);

    if (bf16) {
        std::uniform_real_distribution<float> ad(-4.0f, 4.0f);
        std::vector<uint16_t> ab((size_t)in.rows * in.K);
        for (auto& v : ab) v = ml8ref::bf16_rne(ad(r));
        in.aq.resize(ab.size() * 2);
        std::memcpy(in.aq.data(), ab.data(), in.aq.size());
        in.rowval.resize(ab.size());
        for (size_t i = 0; i < ab.size(); ++i) in.rowval[i] = ml8ref::bf16_to_f32(ab[i]);
    } else {
        in.aq.resize((size_t)in.rows * in.K);
        for (auto& v : in.aq) v = rnd_e4m3(r);
        in.as.resize((size_t)in.rows * in.KS);
        std::uniform_real_distribution<float> asd(0.5f * 0.05f, 1.5f * 0.05f);
        for (auto& v : in.as) v = asd(r);
        in.rowval.resize(in.aq.size());
        for (size_t i = 0; i < in.aq.size(); ++i) in.rowval[i] = ml8ref::e4m3_decode(in.aq[i]);
    }

    CHECK(hipMalloc(&in.d_aq, in.aq.size()));
    CHECK(hipMemcpy(in.d_aq, in.aq.data(), in.aq.size(), hipMemcpyHostToDevice));
    if (!bf16) {
        CHECK(hipMalloc(&in.d_as, in.as.size() * sizeof(float)));
        CHECK(hipMemcpy(in.d_as, in.as.data(), in.as.size() * sizeof(float), hipMemcpyHostToDevice));
    }
    CHECK(hipMalloc(&in.d_sorted, in.R.sorted.size() * sizeof(int32_t)));
    CHECK(hipMemcpy(in.d_sorted, in.R.sorted.data(), in.R.sorted.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    CHECK(hipMalloc(&in.d_off, in.R.off.size() * sizeof(int32_t)));
    CHECK(hipMemcpy(in.d_off, in.R.off.data(), in.R.off.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    return in;
}

void free_inputs(Inputs& in) {
    CHECK(hipFree(in.d_aq));
    if (in.d_as) CHECK(hipFree(in.d_as));
    CHECK(hipFree(in.d_sorted));
    CHECK(hipFree(in.d_off));
}

// Runs the GEMM at tile MT on the uploaded inputs and returns the host output [S][N] (bf16 bits).
std::vector<uint16_t> run_gemm(const Inputs& in, const RoleBlobs& pa, const RoleBlobs* pb, int mt) {
    const size_t out_elems = (size_t)in.S * in.N;
    uint16_t* d_out = nullptr;
    CHECK(hipMalloc(&d_out, out_elems * sizeof(uint16_t)));

    ml8_moe::gemm_args args{};
    args.aq = in.d_aq;
    args.as = in.d_as;   // nullptr for bf16
    args.sorted = in.d_sorted;
    args.off = in.d_off;
    args.arena = g_arena;
    args.off0 = pa.d_off;
    args.off1 = pb ? pb->d_off : nullptr;
    args.out = d_out;
    args.n_as = kE;
    args.top_k = kTopK;
    args.S = in.S;
    args.clamp = in.gu ? kClamp : 0.0f;

    if (in.gu) {
        if (in.bf16) {
            ml8_moe::gate_up<kEmbd, kFF, true, 1>(args, 0);
        } else if (mt == 1) {
            ml8_moe::gate_up<kEmbd, kFF, false, 1>(args, 0);
        } else if (mt == 2) {
            ml8_moe::gate_up<kEmbd, kFF, false, 2>(args, 0);
        } else {
            ml8_moe::gate_up<kEmbd, kFF, false, 4>(args, 0);
        }
    } else {
        if (in.bf16) {
            ml8_moe::down<kFF, kEmbd, true, 1>(args, 0);
        } else if (mt == 1) {
            ml8_moe::down<kFF, kEmbd, false, 1>(args, 0);
        } else if (mt == 2) {
            ml8_moe::down<kFF, kEmbd, false, 2>(args, 0);
        } else {
            ml8_moe::down<kFF, kEmbd, false, 4>(args, 0);
        }
    }
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());

    std::vector<uint16_t> out(out_elems);
    CHECK(hipMemcpy(out.data(), d_out, out_elems * sizeof(uint16_t), hipMemcpyDeviceToHost));
    CHECK(hipFree(d_out));
    return out;
}

// CPU reference on the sorted rows with (i % stride == 0). stride = 1 checks everything.
Result check_ref(const Inputs& in, const RoleBlobs& pa, const RoleBlobs* pb, const std::vector<uint16_t>& out,
                 int stride) {
    const int K = in.K, N = in.N, G = K / 64, KS = in.KS, S = in.S;
    const size_t out_elems = (size_t)S * N;
    std::vector<float> ref(out_elems, 0.0f);
    std::vector<char> chk(S, 0);
    for (int i = 0; i < S; ++i) chk[i] = (i % stride) == 0;

    std::vector<float> W0, W1, rowf(K), ones(KS, 1.0f);
    for (int e = 0; e < kE; ++e) {
        const int r0 = in.R.off[e], r1 = in.R.off[e + 1];
        bool any = false;
        for (int i = r0; i < r1 && !any; ++i) any = chk[i];
        if (!any) continue;
        const Blob& ba = pa.logical[pa.idx[e]];
        dense_weights(ba, W0);
        const Blob* bbp = nullptr;
        if (in.gu) {
            bbp = &pb->logical[pb->idx[e]];
            dense_weights(*bbp, W1);
        }
        for (int i = r0; i < r1; ++i) {
            if (!chk[i]) continue;
            const int src = in.gu ? in.R.sorted[i] / kTopK : i;
            const float* arow = &in.rowval[(size_t)src * K];
            const float* asr = in.bf16 ? ones.data() : &in.as[(size_t)src * KS];
            for (int k = 0; k < K; ++k) rowf[k] = arow[k];
            for (int n = 0; n < N; ++n) {
                const float* sg = &ba.scale[(size_t)n * G];
                if (!in.gu) {
                    ref[(size_t)i * N + n] = ref_fold_row(&W0[(size_t)n * K], rowf.data(), sg, asr, K);
                } else {
                    const float* sb = &bbp->scale[(size_t)n * G];
                    const float ag = ref_fold_row(&W0[(size_t)n * K], rowf.data(), sg, asr, K);
                    const float au = ref_fold_row(&W1[(size_t)n * K], rowf.data(), sb, asr, K);
                    ref[(size_t)i * N + n] = ml8ref::bf16_to_f32(ml8ref::swiglu_bf16(ag, au, kClamp));
                }
            }
        }
    }

    std::vector<float> rb;
    std::vector<uint16_t> og;
    for (int i = 0; i < S; ++i) {
        if (!chk[i]) continue;
        for (int n = 0; n < N; ++n) {
            const size_t idx = (size_t)i * N + n;
            rb.push_back(ml8ref::bf16_round(ref[idx]));
            og.push_back(out[idx]);
        }
    }
    Result res;
    res.m = compare(rb, og);
    const bool frob_ok = res.m.rel_frob <= 2e-3;
    const bool ulp_ok  = res.m.max_abs <= 4.0 * res.m.ulp_max;
    res.pass = frob_ok && ulp_ok;
    return res;
}

void print_metrics(const Metrics& m) {
    printf("rel_frob=%.3e max_abs=%.3e max_rel=%.3e max_abs/ulp(max_ref)=%.2f (ref_max=%.4g) "
           "elem>4ulp(|ref|)=%ld",
           m.rel_frob, m.max_abs, m.max_rel, m.ulp_max > 0 ? m.max_abs / m.ulp_max : 0.0, m.ref_max,
           m.elem_fail);
}

}  // namespace

int main() {
    CHECK(hipSetDevice(0));
    std::mt19937_64 rng(20260714ULL);

    // gate_up: gate and up blobs, K = n_embd, N = n_ff. down: K = n_ff, N = n_embd.
    std::vector<uint8_t> arena;
    RoleBlobs gate = build_role(kFF, kEmbd, rng, arena);
    RoleBlobs up   = build_role(kFF, kEmbd, rng, arena);
    RoleBlobs down = build_role(kEmbd, kFF, rng, arena);
    upload_arena(arena);
    upload_offsets(gate);
    upload_offsets(up);
    upload_offsets(down);

    int failed = 0, total = 0;

    // ---- Part 1: decode shapes, fp8 and bf16, full reference ----
    const int Ts[] = {1, 3, 8, 24, 64};
    for (int gu = 1; gu >= 0; --gu) {
        for (int bf = 0; bf < 2; ++bf) {
            for (int T : Ts) {
                for (int skew = 0; skew < 2; ++skew) {
                    Inputs in = make_inputs(gu, bf, T, skew ? Route::Skewed : Route::Uniform, rng);
                    const RoleBlobs& pa = gu ? gate : down;
                    const RoleBlobs* pb = gu ? &up : nullptr;
                    const std::vector<uint16_t> o1 = run_gemm(in, pa, pb, 1);
                    const std::vector<uint16_t> o2 = run_gemm(in, pa, pb, 1);
                    const bool repeat_ok = o1 == o2;
                    const Result r = check_ref(in, pa, pb, o1, 1);
                    const bool pass = r.pass && repeat_ok;
                    printf("%-9s A=%-4s T=%-3d %-8s S=%-4d ", gu ? "gate_up" : "down", bf ? "bf16" : "fp8", T,
                           skew ? "skewed" : "uniform", in.S);
                    print_metrics(r.m);
                    printf(" repeat=%s -> %s\n", repeat_ok ? "bitwise" : "DIFFERS", pass ? "PASS" : "FAIL");
                    ++total;
                    if (!pass) ++failed;
                    free_inputs(in);
                }
            }
        }
    }

    // ---- Part 2: fp8 prefill tiles. MT=2,4 bitwise against MT=1; MT=4 against the CPU reference ----
    const int TP[] = {128, 256, 512, 2048};
    const Route modes[] = {Route::Uniform, Route::Skewed, Route::OneHot};
    const char* mode_name[] = {"uniform", "skewed", "onehot"};
    for (int gu = 1; gu >= 0; --gu) {
        for (int T : TP) {
            for (int mi = 0; mi < 3; ++mi) {
                Inputs in = make_inputs(gu, false, T, modes[mi], rng);
                const RoleBlobs& pa = gu ? gate : down;
                const RoleBlobs* pb = gu ? &up : nullptr;
                const std::vector<uint16_t> m1 = run_gemm(in, pa, pb, 1);
                const std::vector<uint16_t> m1b = run_gemm(in, pa, pb, 1);
                const std::vector<uint16_t> m2 = run_gemm(in, pa, pb, 2);
                const std::vector<uint16_t> m4 = run_gemm(in, pa, pb, 4);
                const bool repeat_ok = m1 == m1b;
                const bool bit2 = m1 == m2;
                const bool bit4 = m1 == m4;
                const int stride = std::max(1, in.S / 64);   // ~64 checked rows
                const Result r = check_ref(in, pa, pb, m4, stride);
                const bool pass = repeat_ok && bit2 && bit4 && r.pass;
                printf("prefill %-9s A=fp8  T=%-4d %-8s S=%-5d MT1==MT2:%s MT1==MT4:%s repeat=%s "
                       "ref(MT4, every %d-th row) ",
                       gu ? "gate_up" : "down", T, mode_name[mi], in.S, bit2 ? "bitwise" : "DIFFERS",
                       bit4 ? "bitwise" : "DIFFERS", repeat_ok ? "bitwise" : "DIFFERS", stride);
                print_metrics(r.m);
                printf(" -> %s\n", pass ? "PASS" : "FAIL");
                ++total;
                if (!pass) ++failed;
                free_inputs(in);
            }
        }
    }

    printf("%d/%d cases passed\n", total - failed, total);

    free_role(gate);
    free_role(up);
    free_role(down);
    CHECK(hipFree(g_arena));
    return failed ? 1 : 0;
}
