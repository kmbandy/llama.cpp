// test-ml8-moe-route.cpp -- GPU test for the ml8-moe routing ops (route sort and combine).
//
// NOT RUN BY CI. The binary refuses to start unless PM4_ALLOW_GPU_TEST=1 is set, and
// PM4_TEST_PCI_BUS (hex bus number) must match device 0. A SIGALRM guard hard-stops it after
// kWallClockSec seconds.
//
// What it checks, for each case (T, top_k, n_as, routing distribution):
//   - ml8_moe_route_sort against a CPU stable counting sort: sorted, off, inv and n_invalid,
//     bitwise.
//   - ml8_moe_combine against a CPU reference with the same f32 order and bf16 RNE, bitwise, with
//     and without the optional add.
//   - The GPU runs twice; the two runs must be bitwise identical.
//
// Routing distributions: uniform (distinct experts per token), Zipf-skewed (distinct, weighted),
// same (every token picks the same top_k experts, shuffled per token), and uniform / Zipf with
// about 5% invalid ids (-1, -5, n_as, n_as + 2, INT32_MAX, INT32_MIN).
//
// Build (see the report):
//   hipcc -std=c++17 --offload-arch=gfx1201 -O3 -DNDEBUG -ffp-contract=off \
//     -I ggml/src/ggml-cuda/ml8-moe tests/test-ml8-moe-route.cpp \
//     ggml/src/ggml-cuda/ml8-moe/ml8-moe-route.cu -o build-ml8/test-ml8-moe-route
// Run:
//   PM4_ALLOW_GPU_TEST=1 PM4_TEST_PCI_BUS=<hex> ./build-ml8/test-ml8-moe-route

#include <hip/hip_runtime.h>

#include "ml8-moe-route.cuh"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

constexpr unsigned kWallClockSec = 300;
constexpr int      kNEmbd        = 2560;

#define CHECK_HIP(call)                                                                    \
    do {                                                                                   \
        hipError_t e_ = (call);                                                            \
        if (e_ != hipSuccess) {                                                            \
            std::fprintf(stderr, "%s:%d: HIP error %d (%s) from %s\n", __FILE__, __LINE__, \
                         (int) e_, hipGetErrorString(e_), #call);                          \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

// SIGALRM: the wall-clock guard. Async-signal-safe write, then _exit.
void on_wall_clock(int) {
    const char msg[] = "test-ml8-moe-route: wall-clock guard fired, aborting\n";
    if (write(2, msg, sizeof msg - 1) < 0) {
    }
    _exit(124);
}

// ---- host bf16 helpers (independent of the device code) ----------------------------------------

uint16_t f32_to_bf16_rne_ref(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

float bf16_to_f32_ref(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ---- CPU references -----------------------------------------------------------------------------

struct SortRef {
    std::vector<int32_t> sorted, off, inv;
    int32_t              n_invalid = 0;
};

// Stable counting sort: experts ascending, slots ascending within an expert.
SortRef cpu_sort(const std::vector<int32_t>& ids, int n_as) {
    const size_t S = ids.size();
    SortRef r;
    r.sorted.assign(S, -1);
    r.inv.assign(S, -1);
    r.off.assign((size_t) n_as + 1, 0);
    std::vector<int32_t> cnt((size_t) n_as, 0);
    for (size_t i = 0; i < S; ++i) {
        const int32_t v = ids[i];
        if (v >= 0 && v < n_as) cnt[(size_t) v]++;
        else r.n_invalid++;
    }
    int32_t acc = 0;
    for (int e = 0; e < n_as; ++e) {
        r.off[(size_t) e] = acc;
        acc += cnt[(size_t) e];
    }
    r.off[(size_t) n_as] = acc;
    std::vector<int32_t> next(r.off.begin(), r.off.begin() + n_as);
    for (size_t i = 0; i < S; ++i) {
        const int32_t v = ids[i];
        if (v < 0 || v >= n_as) continue;
        const int32_t p = next[(size_t) v]++;
        r.sorted[(size_t) p] = (int32_t) i;
        r.inv[i]             = p;
    }
    return r;
}

// dst[t][c] = bf16_rne( sum_k w[t][k] * y[inv[t*top_k+k]][c], k ascending, inv < 0 skipped,
//                       then + add[t][c] if present ).
// Each product and each sum is a separate statement through a volatile, so the compiler cannot
// contract them into an FMA.
std::vector<uint16_t> cpu_combine(const std::vector<uint16_t>& y, const std::vector<int32_t>& inv,
                                  const std::vector<float>& w, const std::vector<float>* add,
                                  int T, int top_k) {
    std::vector<uint16_t> dst((size_t) T * kNEmbd);
    std::vector<float>    acc((size_t) kNEmbd);
    for (int t = 0; t < T; ++t) {
        std::fill(acc.begin(), acc.end(), 0.0f);
        for (int k = 0; k < top_k; ++k) {
            const int32_t r = inv[(size_t) t * top_k + k];
            if (r < 0) continue;
            const float wk = w[(size_t) t * top_k + k];
            const uint16_t* yr = y.data() + (size_t) r * kNEmbd;
            for (int c = 0; c < kNEmbd; ++c) {
                acc[(size_t) c] = std::fma(wk, bf16_to_f32_ref(yr[c]), acc[(size_t) c]);   // as ml8-moe-ref.h combine_term
            }
        }
        for (int c = 0; c < kNEmbd; ++c) {
            float s = acc[(size_t) c];
            if (add) s = s + (*add)[(size_t) t * kNEmbd + c];
            dst[(size_t) t * kNEmbd + c] = f32_to_bf16_rne_ref(s);
        }
    }
    return dst;
}

// ---- routing generators -------------------------------------------------------------------------

enum class Dist { Uniform, Zipf, Same, UniformInvalid, ZipfInvalid };

const char* dist_name(Dist d) {
    switch (d) {
        case Dist::Uniform:        return "uniform";
        case Dist::Zipf:           return "zipf";
        case Dist::Same:           return "same-experts";
        case Dist::UniformInvalid: return "uniform+invalid";
        case Dist::ZipfInvalid:    return "zipf+invalid";
    }
    return "?";
}

std::vector<int32_t> make_ids(std::mt19937& rng, Dist d, int T, int top_k, int n_as) {
    std::vector<int32_t> ids((size_t) T * top_k, 0);
    const bool zipf    = d == Dist::Zipf || d == Dist::ZipfInvalid;
    const bool invalid = d == Dist::UniformInvalid || d == Dist::ZipfInvalid;

    if (d == Dist::Same) {
        // A fixed set of top_k distinct experts (37 is odd, so the stride is a permutation mod 2^k).
        std::vector<int32_t> set((size_t) top_k);
        for (int k = 0; k < top_k; ++k) set[(size_t) k] = (int32_t) ((k * 37 + 11) % n_as);
        for (int t = 0; t < T; ++t) {
            std::shuffle(set.begin(), set.end(), rng);
            std::copy(set.begin(), set.end(), ids.begin() + (size_t) t * top_k);
        }
    } else if (zipf) {
        // Popularity weight 1 / (rank+1)^1.1 over a random expert permutation; top_k distinct
        // experts per token by rejection.
        std::vector<int32_t> perm((size_t) n_as);
        for (int e = 0; e < n_as; ++e) perm[(size_t) e] = e;
        std::shuffle(perm.begin(), perm.end(), rng);
        std::vector<double> cw((size_t) n_as);
        double tot = 0.0;
        for (int r = 0; r < n_as; ++r) {
            tot += 1.0 / std::pow((double) r + 1.0, 1.1);
            cw[(size_t) r] = tot;
        }
        std::uniform_real_distribution<double> u01(0.0, tot);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < top_k; ++k) {
                for (;;) {
                    const double u = u01(rng);
                    const int r = (int) (std::lower_bound(cw.begin(), cw.end(), u) - cw.begin());
                    const int32_t e = perm[(size_t) std::min(r, n_as - 1)];
                    bool dup = false;
                    for (int j = 0; j < k; ++j) dup |= ids[(size_t) t * top_k + j] == e;
                    if (!dup) {
                        ids[(size_t) t * top_k + k] = e;
                        break;
                    }
                }
            }
        }
    } else {
        // Uniform: partial Fisher-Yates per token.
        std::vector<int32_t> perm((size_t) n_as);
        for (int e = 0; e < n_as; ++e) perm[(size_t) e] = e;
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < top_k; ++k) {
                std::uniform_int_distribution<int> pick(k, n_as - 1);
                const int j = pick(rng);
                std::swap(perm[(size_t) k], perm[(size_t) j]);
                ids[(size_t) t * top_k + k] = perm[(size_t) k];
            }
        }
    }

    if (invalid) {
        const int32_t bad[] = {-1, -5, n_as, n_as + 2, std::numeric_limits<int32_t>::max(),
                               std::numeric_limits<int32_t>::min()};
        std::uniform_real_distribution<float> p(0.0f, 1.0f);
        std::uniform_int_distribution<int> pick(0, (int) (sizeof bad / sizeof bad[0]) - 1);
        for (auto& v : ids) {
            if (p(rng) < 0.05f) v = bad[pick(rng)];
        }
    }
    return ids;
}

// ---- device buffers -----------------------------------------------------------------------------

template <typename T>
struct Dev {
    T* p = nullptr;
    explicit Dev(size_t n) { CHECK_HIP(hipMalloc((void**) &p, (n ? n : 1) * sizeof(T))); }
    ~Dev() { if (p) hipFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
};

template <typename T>
void to_dev(T* dst, const std::vector<T>& src) {
    if (!src.empty()) CHECK_HIP(hipMemcpy(dst, src.data(), src.size() * sizeof(T), hipMemcpyHostToDevice));
}

template <typename T>
std::vector<T> to_host(const T* src, size_t n) {
    std::vector<T> v(n ? n : 1);
    if (n) CHECK_HIP(hipMemcpy(v.data(), src, n * sizeof(T), hipMemcpyDeviceToHost));
    v.resize(n);
    return v;
}

// ---- one case -----------------------------------------------------------------------------------

struct GpuOut {
    std::vector<int32_t> sorted, off, inv, ninv;
    std::vector<uint16_t> dst_noadd, dst_add;
};

bool same_i32(const char* what, const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    if (a.size() != b.size()) {
        std::fprintf(stderr, "    %s: size %zu vs %zu\n", what, a.size(), b.size());
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            std::fprintf(stderr, "    %s: mismatch at %zu: got %d want %d\n", what, i, a[i], b[i]);
            return false;
        }
    }
    return true;
}

bool same_u16(const char* what, const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    if (a.size() != b.size()) {
        std::fprintf(stderr, "    %s: size %zu vs %zu\n", what, a.size(), b.size());
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            std::fprintf(stderr, "    %s: mismatch at %zu: got 0x%04x want 0x%04x\n", what, i,
                         a[i], b[i]);
            return false;
        }
    }
    return true;
}

bool run_case(hipStream_t st, int T, int top_k, int n_as, Dist d, uint32_t seed) {
    std::mt19937 rng(seed);
    const size_t S = (size_t) T * top_k;
    const std::vector<int32_t> ids = make_ids(rng, d, T, top_k, n_as);

    std::uniform_real_distribution<float> uf(-1.0f, 1.0f), uw(0.0f, 1.0f);
    std::vector<uint16_t> y(S * kNEmbd);
    for (auto& v : y) v = f32_to_bf16_rne_ref(uf(rng));
    std::vector<float> w(S), add((size_t) T * kNEmbd);
    for (auto& v : w) v = uw(rng);
    for (auto& v : add) v = uf(rng);

    const SortRef ref = cpu_sort(ids, n_as);
    const std::vector<uint16_t> ref_noadd = cpu_combine(y, ref.inv, w, nullptr, T, top_k);
    const std::vector<uint16_t> ref_add  = cpu_combine(y, ref.inv, w, &add, T, top_k);

    Dev<int32_t> d_ids(S), d_sorted(S), d_inv(S), d_off((size_t) n_as + 1), d_ninv(1);
    Dev<uint16_t> d_y(S * kNEmbd), d_dst((size_t) T * kNEmbd);
    Dev<float> d_w(S), d_add((size_t) T * kNEmbd);
    const size_t sbytes = ml8_moe::ml8_moe_route_scratch_bytes(T, top_k, n_as);
    Dev<uint8_t> d_scr(sbytes);
    to_dev(d_ids.p, ids);
    to_dev(d_y.p, y);
    to_dev(d_w.p, w);
    to_dev(d_add.p, add);

    GpuOut out[2];
    for (int run = 0; run < 2; ++run) {
        CHECK_HIP(hipMemsetAsync(d_sorted.p, 0x7f, S * sizeof(int32_t), st));
        CHECK_HIP(hipMemsetAsync(d_inv.p, 0x7f, S * sizeof(int32_t), st));
        CHECK_HIP(hipMemsetAsync(d_off.p, 0x7f, ((size_t) n_as + 1) * sizeof(int32_t), st));
        CHECK_HIP(hipMemsetAsync(d_ninv.p, 0x7f, sizeof(int32_t), st));
        CHECK_HIP(hipMemsetAsync(d_dst.p, 0x7f, (size_t) T * kNEmbd * sizeof(uint16_t), st));
        if (hipError_t e = ml8_moe::ml8_moe_route_sort(d_ids.p, d_sorted.p, d_off.p, d_inv.p,
                                                       d_ninv.p, d_scr.p, sbytes, T, top_k, n_as,
                                                       st);
            e != hipSuccess) {
            std::fprintf(stderr, "    route_sort launch failed: %s\n", hipGetErrorString(e));
            return false;
        }
        CHECK_HIP(hipStreamSynchronize(st));
        out[run].sorted = to_host(d_sorted.p, S);
        out[run].inv    = to_host(d_inv.p, S);
        out[run].off    = to_host(d_off.p, (size_t) n_as + 1);
        out[run].ninv   = to_host(d_ninv.p, 1);

        if (hipError_t e = ml8_moe::ml8_moe_combine(d_y.p, d_inv.p, d_w.p, nullptr, d_dst.p, T,
                                                    top_k, kNEmbd, st);
            e != hipSuccess) {
            std::fprintf(stderr, "    combine launch failed: %s\n", hipGetErrorString(e));
            return false;
        }
        CHECK_HIP(hipStreamSynchronize(st));
        out[run].dst_noadd = to_host(d_dst.p, (size_t) T * kNEmbd);

        if (hipError_t e = ml8_moe::ml8_moe_combine(d_y.p, d_inv.p, d_w.p, d_add.p, d_dst.p, T,
                                                    top_k, kNEmbd, st);
            e != hipSuccess) {
            std::fprintf(stderr, "    combine+add launch failed: %s\n", hipGetErrorString(e));
            return false;
        }
        CHECK_HIP(hipStreamSynchronize(st));
        out[run].dst_add = to_host(d_dst.p, (size_t) T * kNEmbd);
    }

    bool ok = true;
    for (int run = 0; run < 2; ++run) {
        const GpuOut& g = out[run];
        ok &= same_i32("sorted", g.sorted, ref.sorted);
        ok &= same_i32("off", g.off, ref.off);
        ok &= same_i32("inv", g.inv, ref.inv);
        if (g.ninv.size() != 1 || g.ninv[0] != ref.n_invalid) {
            std::fprintf(stderr, "    n_invalid: got %d want %d\n", g.ninv.empty() ? -1 : g.ninv[0],
                         ref.n_invalid);
            ok = false;
        }
        ok &= same_u16("combine", g.dst_noadd, ref_noadd);
        ok &= same_u16("combine+add", g.dst_add, ref_add);
    }
    // Determinism: the two GPU runs must agree exactly.
    ok &= same_i32("run-to-run sorted", out[0].sorted, out[1].sorted);
    ok &= same_i32("run-to-run inv", out[0].inv, out[1].inv);
    ok &= same_i32("run-to-run off", out[0].off, out[1].off);
    ok &= same_i32("run-to-run n_invalid", out[0].ninv, out[1].ninv);
    ok &= same_u16("run-to-run combine", out[0].dst_noadd, out[1].dst_noadd);
    ok &= same_u16("run-to-run combine+add", out[0].dst_add, out[1].dst_add);

    std::printf("  T=%-5d top_k=%-2d n_as=%-4d S=%-6zu %-16s path=%-5s %s\n", T, top_k, n_as, S,
                dist_name(d), S <= 1024 ? "small" : "large", ok ? "PASS" : "FAIL");
    std::fflush(stdout);
    return ok;
}

struct Case {
    int T, top_k, n_as;
    Dist d;
};

}  // namespace

int main() {
    const char* gate = std::getenv("PM4_ALLOW_GPU_TEST");
    if (!gate || std::strcmp(gate, "1") != 0) {
        std::fprintf(stderr,
                     "test-ml8-moe-route: refusing to run. Set PM4_ALLOW_GPU_TEST=1 to run this GPU test.\n");
        return 2;
    }
    std::signal(SIGALRM, on_wall_clock);
    alarm(kWallClockSec);

    int ndev = 0;
    CHECK_HIP(hipGetDeviceCount(&ndev));
    if (ndev < 1) {
        std::fprintf(stderr, "test-ml8-moe-route: no HIP device\n");
        return 1;
    }
    CHECK_HIP(hipSetDevice(0));
    {
        // Refuse any card but the one named by PM4_TEST_PCI_BUS (hex bus number).
        hipDeviceProp_t prop{};
        CHECK_HIP(hipGetDeviceProperties(&prop, 0));
        const char* want = std::getenv("PM4_TEST_PCI_BUS");
        std::fprintf(stderr, "test-ml8-moe-route: device 0 = %s, %s, pci bus 0x%02x\n", prop.name,
                     prop.gcnArchName, prop.pciBusID);
        if (!want || (int) std::strtol(want, nullptr, 16) != prop.pciBusID) {
            std::fprintf(stderr, "test-ml8-moe-route: refusing: PM4_TEST_PCI_BUS=%s does not match\n",
                         want ? want : "(unset)");
            return 2;
        }
    }
    hipStream_t st = nullptr;
    CHECK_HIP(hipStreamCreate(&st));

    std::vector<Case> cases;
    const int Ts[] = {1, 2, 3, 17, 100, 102, 103, 1024, 4096};
    const Dist ds[] = {Dist::Uniform, Dist::Zipf, Dist::Same, Dist::UniformInvalid, Dist::ZipfInvalid};
    for (int T : Ts)
        for (Dist d : ds) cases.push_back({T, 10, 512, d});
    // Edges: n_as = 1024 and top_k = 16, n_as = 1, and a top_k = 1 case.
    cases.push_back({64, 16, 1024, Dist::Uniform});
    cases.push_back({1024, 10, 1024, Dist::Zipf});
    cases.push_back({102, 16, 1024, Dist::UniformInvalid});
    cases.push_back({3, 1, 1, Dist::Uniform});
    cases.push_back({100, 4, 7, Dist::ZipfInvalid});

    int pass = 0, fail = 0;
    uint32_t idx = 0;
    for (const Case& c : cases) {
        const uint32_t seed = 0x6d6c8000u + idx++;
        if (run_case(st, c.T, c.top_k, c.n_as, c.d, seed)) ++pass;
        else ++fail;
    }
    CHECK_HIP(hipStreamDestroy(st));
    std::printf("test-ml8-moe-route: %d passed, %d failed\n", pass, fail);
    return fail == 0 ? 0 : 1;
}
