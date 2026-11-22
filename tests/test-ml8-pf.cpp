// Synthetic test of the lookahead expert prefetch (ggml-cuda/ml8-moe/ml8-moe-pf.cu) against
// /home/kmbandy/scratch/decode/pf/stage/SPEC.txt. HIP host code, single GPU, no model files.
//
// Arena (one hipMalloc). [0, arena_bytes) is the "VRAM" part: 2N staging slots (parity M%2 owns N slots, slot c of
// parity p at (p*N + c) * SLOTB) followed by 3 pinned cache slots per layer. [arena_bytes, ...) holds the host blobs:
// home(M, r, e) = arena_bytes + ((M*3 + r)*n_as + e) * BLOB_STRIDE.
//
// Router: every x row is [1, 0, ..., 0]; w_next(M-1)[e][0] = 0.5 * rank_M(e), other columns 0, with
// rank_M(e) = (e*(2M+5) + 7M + 1) mod n_as (a bijection: 2M+5 is odd, n_as is a power of two). Logits are exact in
// bf16 and softmax is monotone, so the predicted top-N of layer M is the N eligible (fill == -1) experts of highest
// rank_M. The three highest-ranked experts of every layer are pinned (fill -2, tables into the VRAM part).
//
// Each step mirrors the provider: armed = gen, pf launch, then on a compute stream for M = 0..n-1:
// node_begin(M), snapshot kernel (tables + byte compare against home), optional write-through emulation, node_end(M),
// snapshot kernel. Host polls the stats block before node_begin(M) so the publish of M has happened (normal path).
//
// Build/run by hand: HIP_VISIBLE_DEVICES=<gpu> test-ml8-pf [device]. Exit 0 = all checks PASS.

#define GGML_CUDA_ML8_PF_INTERNAL

#include <hip/hip_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "ggml-cuda-ml8-pf.h"

#define CK(call) do { \
        hipError_t e_ = (call); \
        if (e_ != hipSuccess) { \
            fprintf(stderr, "%s:%d: %s failed: %s\n", __FILE__, __LINE__, #call, hipGetErrorString(e_)); \
            exit(2); \
        } \
    } while (0)

static int g_fail = 0;
static std::vector<void *> g_dev;
static std::vector<void *> g_host;

static void chk(const std::string & s, const std::string & name, bool ok, const std::string & note = "") {
    printf("%s  %-12s %-80s %s\n", ok ? "PASS" : "FAIL", s.c_str(), name.c_str(), note.c_str());
    if (!ok) {
        ++g_fail;
    }
}

template <class T> static T * dev_alloc(size_t n) {
    T * d = nullptr;
    CK(hipMalloc((void **) &d, n * sizeof(T)));
    CK(hipMemset(d, 0, n * sizeof(T)));
    g_dev.push_back((void *) d);
    return d;
}

template <class T> static void dev_put(T * d, const std::vector<T> & h) {
    CK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
}

template <class T> static std::vector<T> dev_get(const T * d, size_t n) {
    std::vector<T> h(n);
    CK(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
    return h;
}

static void free_all() {
    for (void * p : g_dev) {
        CK(hipFree(p));
    }
    for (void * p : g_host) {
        CK(hipHostFree(p));
    }
    g_dev.clear();
    g_host.clear();
}

// Distinct deterministic byte per (layer, role, expert, offset).
static uint8_t blob_byte(int M, int r, int e, int64_t i) {
    uint32_t h = (uint32_t)(M * 131 + 7) * 2654435761u ^ (uint32_t)(r * 977 + 3) * 2246822519u ^
                 (uint32_t)(e + 1) * 3266489917u ^ (uint32_t)i * 668265263u;
    h ^= h >> 15;
    h *= 2246822519u;
    h ^= h >> 13;
    return (uint8_t)(h >> 8);
}

// f32 -> bf16 bits, round-to-nearest-even.
static uint16_t f2bf(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return 0x7fc0;
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

// ---- test kernels (compute stream) ---------------------------------------------------------------------------------

struct SnapArgs {
    int64_t rb[3];
};

// Block b = r*n_as + e. Writes the table entry of (r, e) into tab_out[b] and counts bytes that differ from the home
// blob of (r, e) when read through that entry.
__global__ void ml8_test_snap(const int64_t * tg, const int64_t * tu, const int64_t * td, const int64_t * home,
                              const uint8_t * arena, int n_as, SnapArgs a, int64_t * tab_out,
                              unsigned long long * mism) {
    const int bid = blockIdx.x;
    const int r = bid / n_as;
    const int e = bid - r * n_as;
    const int64_t * tab = r == 0 ? tg : (r == 1 ? tu : td);
    const int64_t t = tab[e];
    const int64_t h = home[bid];
    if (threadIdx.x == 0) {
        tab_out[bid] = t;
    }
    const int64_t nb = a.rb[r];
    unsigned long long local = 0;
    for (int64_t i = threadIdx.x; i < nb; i += blockDim.x) {
        local += arena[t + i] != arena[h + i] ? 1ull : 0ull;
    }
    if (local) {
        atomicAdd(mism, local);
    }
}

__global__ void ml8_test_set_i64(int64_t * p, int64_t v) {
    *p = v;
}

// ---- configuration and environment ----------------------------------------------------------------------------------

struct Cfg {
    int n = 4;
    int n_as = 64;
    int n_embd = 256;
    int N = 4;
    int T = 4;
    int MIN_P = 0;
    int SPIN_MS = 3000;
    int COPY_WG = 4;
    int NO_PUBLISH = 0;
    int64_t rb[3] = { 4096, 4096, 8192 };
};

static Cfg cfg_big(int N, int wg) {
    Cfg c;
    c.N = N;
    c.COPY_WG = wg;
    for (int r = 0; r < 3; ++r) {
        c.rb[r] = 200704;  // 3 * 65536 + 4096: four chunks per role, last one partial
    }
    return c;
}

struct LayerDev {
    int64_t * tg = nullptr, * tu = nullptr, * td = nullptr;
    int64_t * fill = nullptr, * home = nullptr;
    uint64_t * state = nullptr, * sig_b = nullptr, * sig_e = nullptr;
    int32_t * pub = nullptr, * pub_n = nullptr, * cand = nullptr, * off = nullptr;
    uint16_t * wnext = nullptr;  // router weights of layer M+1 (absent for the last layer)
};

struct Env {
    Cfg c;
    bool bound = false;
    int64_t roff[3] = { 0, 0, 0 };
    int64_t slotb = 0, stage_bytes = 0, arena_bytes = 0, blob_stride = 0;
    uint8_t * arena = nullptr;
    volatile uint64_t * armed = nullptr;
    uint64_t * stats_d = nullptr;
    int64_t * snap_d = nullptr;              // [M][pre|post][r][e]
    unsigned long long * mism_d = nullptr;   // [M][pre|post]
    float * x_d = nullptr;                   // [T][n_embd] f32
    hipStream_t cs = nullptr;
    std::vector<LayerDev> L;
    std::vector<std::vector<int>> rank, pinned;          // pinned[M][k], k = 0..2
    std::vector<std::vector<int64_t>> fill_h, tab_init;  // host model of fill; initial tables [M][r*n_as+e]
    std::vector<std::vector<int32_t>> off_h;             // route offsets [M][n_as+1]
};

static int64_t sb_of(const Env & E, int M, int c) {
    return ((int64_t) (M % 2) * E.c.N + c) * E.slotb;
}

static int64_t pin_off(const Env & E, int M, int k) {
    return E.stage_bytes + ((int64_t) M * 3 + k) * E.slotb;
}

static int64_t home_off(const Env & E, int M, int r, int e) {
    return E.arena_bytes + (((int64_t) M * 3 + r) * E.c.n_as + e) * E.blob_stride;
}

static bool staged_at(const Env & E, int64_t t) {
    return t >= 0 && t < E.stage_bytes;
}

// Host reference: eligible (fill == -1) experts of layer M in rank order, at most N.
static std::vector<int> predicted(const Env & E, int M) {
    std::vector<int> ids;
    for (int e = 0; e < E.c.n_as; ++e) {
        if (E.fill_h[M][e] == -1) {
            ids.push_back(e);
        }
    }
    std::sort(ids.begin(), ids.end(), [&](int a, int b) { return E.rank[M][a] > E.rank[M][b]; });
    if ((int) ids.size() > E.c.N) {
        ids.resize(E.c.N);
    }
    return ids;
}

static void set_fill(Env & E, int M, int e, int64_t v) {
    E.fill_h[M][e] = v;
    CK(hipMemcpy(E.L[M].fill + e, &v, sizeof(v), hipMemcpyHostToDevice));
}

// Route: predicted top-N of M, pinned[M][0], the lowest-rank expert, and predicted[2] (or [N-1]). One row each.
static void setup_routes(Env & E) {
    const int n = E.c.n, na = E.c.n_as;
    for (int M = 0; M < n; ++M) {
        const std::vector<int> pick = predicted(E, M);
        std::vector<int> routed = { pick[0], pick[std::min<int>(2, (int) pick.size() - 1)], E.pinned[M][0] };
        for (int e = 0; e < na; ++e) {
            if (E.rank[M][e] == 0) {
                routed.push_back(e);
            }
        }
        std::vector<char> is(na, 0);
        for (int e : routed) {
            is[e] = 1;
        }
        std::vector<int32_t> off(na + 1, 0);
        for (int e = 0; e < na; ++e) {
            off[e + 1] = off[e] + (is[e] ? 1 : 0);
        }
        E.off_h[M] = off;
        CK(hipMemcpy(E.L[M].off, off.data(), off.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    }
}

static Env make_env(const Cfg & c, const std::string & label) {
    Env E;
    E.c = c;
    const int n = c.n, na = c.n_as, N = c.N;

    E.roff[0] = 0;
    E.roff[1] = c.rb[0];
    E.roff[2] = c.rb[0] + c.rb[1];
    E.slotb = E.roff[2] + c.rb[2];
    E.stage_bytes = 2 * N * E.slotb;
    E.arena_bytes = E.stage_bytes + (int64_t) n * 3 * E.slotb;
    E.blob_stride = std::max(c.rb[0], std::max(c.rb[1], c.rb[2]));
    const size_t total = (size_t) (E.arena_bytes + (int64_t) n * 3 * na * E.blob_stride);
    E.arena = dev_alloc<uint8_t>(total);

    E.rank.assign(n, std::vector<int>(na, 0));
    E.pinned.assign(n, std::vector<int>(3, -1));
    E.fill_h.assign(n, std::vector<int64_t>(na, -1));
    E.tab_init.assign(n, std::vector<int64_t>(3 * na, 0));
    E.off_h.assign(n, std::vector<int32_t>(na + 1, 0));
    for (int M = 0; M < n; ++M) {
        for (int e = 0; e < na; ++e) {
            E.rank[M][e] = (e * (2 * M + 5) + 7 * M + 1) % na;
        }
        for (int e = 0; e < na; ++e) {
            const int rk = E.rank[M][e];
            if (rk >= na - 3) {
                E.pinned[M][na - 1 - rk] = e;
                E.fill_h[M][e] = -2;
            }
        }
        for (int r = 0; r < 3; ++r) {
            for (int e = 0; e < na; ++e) {
                const int rk = E.rank[M][e];
                E.tab_init[M][r * na + e] = rk >= na - 3 ? pin_off(E, M, na - 1 - rk) + E.roff[r]
                                                         : home_off(E, M, r, e);
            }
        }
    }

    // Home blobs, then pinned cache slots (copies of the home bytes of their experts).
    std::vector<uint8_t> buf((size_t) E.blob_stride);
    for (int M = 0; M < n; ++M) {
        for (int r = 0; r < 3; ++r) {
            for (int e = 0; e < na; ++e) {
                for (int64_t i = 0; i < c.rb[r]; ++i) {
                    buf[(size_t) i] = blob_byte(M, r, e, i);
                }
                CK(hipMemcpy(E.arena + home_off(E, M, r, e), buf.data(), (size_t) c.rb[r], hipMemcpyHostToDevice));
            }
        }
    }
    for (int M = 0; M < n; ++M) {
        for (int k = 0; k < 3; ++k) {
            const int e = E.pinned[M][k];
            for (int r = 0; r < 3; ++r) {
                CK(hipMemcpy(E.arena + pin_off(E, M, k) + E.roff[r], E.arena + home_off(E, M, r, e), (size_t) c.rb[r],
                             hipMemcpyDeviceToDevice));
            }
        }
    }

    E.L.resize(n);
    for (int M = 0; M < n; ++M) {
        LayerDev & D = E.L[M];
        D.tg = dev_alloc<int64_t>(na);
        D.tu = dev_alloc<int64_t>(na);
        D.td = dev_alloc<int64_t>(na);
        const auto & ti = E.tab_init[M];
        dev_put(D.tg, std::vector<int64_t>(ti.begin(), ti.begin() + na));
        dev_put(D.tu, std::vector<int64_t>(ti.begin() + na, ti.begin() + 2 * na));
        dev_put(D.td, std::vector<int64_t>(ti.begin() + 2 * na, ti.begin() + 3 * na));
        D.fill = dev_alloc<int64_t>(na);
        dev_put(D.fill, E.fill_h[M]);
        std::vector<int64_t> home((size_t) 3 * na, 0);
        for (int r = 0; r < 3; ++r) {
            for (int e = 0; e < na; ++e) {
                home[r * na + e] = home_off(E, M, r, e);
            }
        }
        D.home = dev_alloc<int64_t>(3 * na);
        dev_put(D.home, home);
        D.state = dev_alloc<uint64_t>(1);
        D.sig_b = dev_alloc<uint64_t>(1);
        D.sig_e = dev_alloc<uint64_t>(1);
        D.pub = dev_alloc<int32_t>(ML8_PF_MAX_N);
        D.pub_n = dev_alloc<int32_t>(1);
        D.cand = dev_alloc<int32_t>(ML8_PF_MAX_N);
        dev_put(D.cand, std::vector<int32_t>(ML8_PF_MAX_N, -1));
        D.off = dev_alloc<int32_t>(na + 1);
        if (M + 1 < n) {
            std::vector<uint16_t> w((size_t) na * c.n_embd, 0);
            for (int e = 0; e < na; ++e) {
                w[(size_t) e * c.n_embd] = f2bf(0.5f * (float) E.rank[M + 1][e]);
            }
            D.wnext = dev_alloc<uint16_t>((size_t) na * c.n_embd);
            dev_put(D.wnext, w);
        }
    }

    E.x_d = dev_alloc<float>((size_t) c.T * c.n_embd);
    {
        std::vector<float> x((size_t) c.T * c.n_embd, 0.0f);
        for (int r = 0; r < c.T; ++r) {
            x[(size_t) r * c.n_embd] = 1.0f;
        }
        dev_put(E.x_d, x);
    }
    E.snap_d = dev_alloc<int64_t>((size_t) n * 2 * 3 * na);
    E.mism_d = dev_alloc<unsigned long long>((size_t) n * 2);
    E.stats_d = dev_alloc<uint64_t>(ML8_PF_STATS_N);

    uint64_t * ah = nullptr;
    CK(hipHostMalloc((void **) &ah, sizeof(uint64_t), hipHostMallocMapped));
    g_host.push_back((void *) ah);
    *ah = 0;
    E.armed = ah;
    CK(hipStreamCreateWithFlags(&E.cs, hipStreamNonBlocking));

    std::vector<ml8_pf_layer_desc> d((size_t) n);
    for (int M = 0; M < n; ++M) {
        const LayerDev & D = E.L[M];
        ml8_pf_layer_desc & q = d[M];
        q.key = D.tg;
        q.fill = D.fill;
        q.home = D.home;
        q.tg = D.tg;
        q.tu = D.tu;
        q.td = D.td;
        for (int r = 0; r < 3; ++r) {
            q.role_off[r] = E.roff[r];
            q.role_bytes[r] = c.rb[r];
        }
        for (int j = 0; j < ML8_PF_MAX_N; ++j) {
            q.stage_base[j] = j < c.N ? sb_of(E, M, j) : -1;
        }
        q.state = D.state;
        q.pub = D.pub;
        q.pub_n = D.pub_n;
        q.sig_begin = D.sig_b;
        q.sig_end = D.sig_e;
        q.x_slot = nullptr;
        q.w_next = D.wnext;
        q.scratch = nullptr;
        q.cand = D.cand;
        q.arena = E.arena;
        q.arena_bytes = (uint64_t) E.arena_bytes;
        q.n_as = na;
        q.n_embd = c.n_embd;
    }

    ml8_pf_params p;
    p.N = N;
    p.MIN_P = (float) c.MIN_P;
    p.SPIN_MS = c.SPIN_MS;
    p.COPY_WG = c.COPY_WG;
    p.NO_PUBLISH = c.NO_PUBLISH;
    const int rc = ggml_backend_cuda_ml8_pf_bind(d.data(), n, E.armed, E.stats_d, &p);
    E.bound = rc == 0;
    chk(label, "bind returns 0", rc == 0,
        "N=" + std::to_string(N) + " role_bytes=" + std::to_string(c.rb[0]) + "/" + std::to_string(c.rb[1]) + "/" +
        std::to_string(c.rb[2]) + " NO_PUBLISH=" + std::to_string(c.NO_PUBLISH));
    return E;
}

static void finish(Env & E) {
    if (E.cs) {
        CK(hipStreamDestroy(E.cs));
        E.cs = nullptr;
    }
}

// ---- step driver ----------------------------------------------------------------------------------------------------

struct StepOpts {
    uint64_t gen = 1;
    bool armed_on = true;
    std::vector<int> elig;   // per layer: node_begin elig flag (source-side eligibility)
    std::vector<int> poll;   // per layer M >= 1: wait for the publishes of source M-1 before node_begin(M)
    int admit_layer = -1;    // write-through emulation: fill[admit_layer][admit_e] = 1 just before node_end
    int admit_e = -1;
};

struct StepRes {
    uint64_t st0[ML8_PF_STATS_N] = {};
    uint64_t st1[ML8_PF_STATS_N] = {};
    std::vector<int64_t> snap;             // [M][pre|post][r][e]
    std::vector<unsigned long long> mism;  // [M][pre|post]
    std::vector<std::vector<int32_t>> cand;
    int boundary_ret = -1;
};

static uint64_t delta(const StepRes & R, int k) {
    return R.st1[k] - R.st0[k];
}

static int64_t snapv(const Env & E, const StepRes & R, int M, int k, int r, int e) {
    return R.snap[(((size_t) M * 2 + k) * 3 + r) * E.c.n_as + e];
}

// Waits (host, polling the stats block) until the pf program has produced `want` candidates in this step and, unless
// NO_PUBLISH, that many outcomes (published, rejected or aborted). With NO_PUBLISH a short sleep lets the copies land.
static bool wait_for(const Env & E, const uint64_t * base, uint64_t want) {
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t st[ML8_PF_STATS_N];
    for (;;) {
        ggml_backend_cuda_ml8_pf_stats(nullptr, st);
        const uint64_t cand = st[ML8_PF_STAT_CANDIDATES] - base[ML8_PF_STAT_CANDIDATES];
        if (cand >= want) {
            if (E.c.NO_PUBLISH) {
                usleep(50000);
                return true;
            }
            const uint64_t outc = (st[ML8_PF_STAT_PUBLISHED] - base[ML8_PF_STAT_PUBLISHED]) +
                                  (st[ML8_PF_STAT_REJECTED] - base[ML8_PF_STAT_REJECTED]) +
                                  (st[ML8_PF_STAT_ABORTED] - base[ML8_PF_STAT_ABORTED]);
            if (outc >= want) {
                return true;
            }
        }
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el > 5.0) {
            return false;
        }
        usleep(100);
    }
}

static StepRes run_step(Env & E, const StepOpts & o) {
    const int n = E.c.n, na = E.c.n_as, N = E.c.N;
    StepRes R;
    ggml_backend_cuda_ml8_pf_stats(nullptr, R.st0);
    CK(hipMemset(E.mism_d, 0, sizeof(unsigned long long) * (size_t) n * 2));

    std::vector<uint64_t> cum((size_t) n, 0);  // expected candidates through source L
    uint64_t acc = 0;
    for (int L = 0; L < n; ++L) {
        if (o.armed_on && L < n - 1 && o.elig[L]) {
            acc += (uint64_t) N;
        }
        cum[L] = acc;
    }

    const SnapArgs sa = { { E.c.rb[0], E.c.rb[1], E.c.rb[2] } };
    *E.armed = o.armed_on ? o.gen : 0;
    ggml_backend_cuda_ml8_pf_launch(nullptr, nullptr);

    for (int M = 0; M < n; ++M) {
        if (M >= 1 && o.poll[M] && !wait_for(E, R.st0, cum[M - 1])) {
            printf("      (warn: wait before layer %d timed out)\n", M);
        }
        ml8_pf_node_begin(E.L[M].tg, o.elig[M] ? E.x_d : nullptr, E.c.T, o.elig[M], (void *) E.cs);
        ml8_test_snap<<<3 * na, 256, 0, E.cs>>>(E.L[M].tg, E.L[M].tu, E.L[M].td, E.L[M].home, E.arena, na, sa,
                                                E.snap_d + (size_t) (2 * M) * 3 * na, E.mism_d + 2 * M);
        if (o.admit_layer == M) {
            ml8_test_set_i64<<<1, 1, 0, E.cs>>>(E.L[M].fill + o.admit_e, 1);
        }
        ml8_pf_node_end(E.L[M].tg, E.L[M].off, (void *) E.cs);
        ml8_test_snap<<<3 * na, 256, 0, E.cs>>>(E.L[M].tg, E.L[M].tu, E.L[M].td, E.L[M].home, E.arena, na, sa,
                                                E.snap_d + (size_t) (2 * M + 1) * 3 * na, E.mism_d + 2 * M + 1);
    }

    CK(hipStreamSynchronize(E.cs));
    *E.armed = 0;
    R.boundary_ret = ggml_backend_cuda_ml8_pf_boundary(nullptr);
    ggml_backend_cuda_ml8_pf_stats(nullptr, R.st1);

    R.snap = dev_get(E.snap_d, (size_t) n * 2 * 3 * na);
    const auto mm = dev_get(E.mism_d, (size_t) n * 2);
    R.mism.assign(mm.begin(), mm.end());
    for (int M = 0; M < n; ++M) {
        R.cand.push_back(dev_get(E.L[M].cand, ML8_PF_MAX_N));
    }
    return R;
}

// ---- checks ---------------------------------------------------------------------------------------------------------

static void verify_common(const std::string & s, const Env & E, const StepOpts & o, const StepRes & R) {
    const int n = E.c.n, N = E.c.N, na = E.c.n_as;
    auto D = [&R](int k) -> uint64_t { return R.st1[k] - R.st0[k]; };

    printf("      stats: cand=%llu pub=%llu used=%llu unused=%llu adm=%llu abort=%llu rej=%llu skip=%llu "
           "tmo=%llu/%llu host=%llu routed=%llu safety=%llu nodes=%llu\n",
           (unsigned long long) D(ML8_PF_STAT_CANDIDATES), (unsigned long long) D(ML8_PF_STAT_PUBLISHED),
           (unsigned long long) D(ML8_PF_STAT_USED), (unsigned long long) D(ML8_PF_STAT_UNUSED),
           (unsigned long long) D(ML8_PF_STAT_ADMITTED), (unsigned long long) D(ML8_PF_STAT_ABORTED),
           (unsigned long long) D(ML8_PF_STAT_REJECTED), (unsigned long long) D(ML8_PF_STAT_SKIP_LAYERS),
           (unsigned long long) D(ML8_PF_STAT_TMO_BEGIN), (unsigned long long) D(ML8_PF_STAT_TMO_END),
           (unsigned long long) D(ML8_PF_STAT_HOST_READS), (unsigned long long) D(ML8_PF_STAT_ROUTED),
           (unsigned long long) D(ML8_PF_STAT_SAFETY), (unsigned long long) D(ML8_PF_STAT_NODES));

    uint64_t exp_cand = 0, exp_skip = 0;
    if (o.armed_on) {
        for (int L = 0; L < n - 1; ++L) {
            if (o.elig[L]) {
                exp_cand += (uint64_t) N;
            } else {
                ++exp_skip;
            }
        }
    }
    chk(s, "CANDIDATES == N per eligible source", D(ML8_PF_STAT_CANDIDATES) == exp_cand,
        "got " + std::to_string(D(ML8_PF_STAT_CANDIDATES)) + " want " + std::to_string(exp_cand));
    chk(s, "SKIP_LAYERS == ineligible sources", D(ML8_PF_STAT_SKIP_LAYERS) == exp_skip,
        "got " + std::to_string(D(ML8_PF_STAT_SKIP_LAYERS)) + " want " + std::to_string(exp_skip));
    chk(s, "no spin timeouts (TMO_BEGIN == TMO_END == 0)",
        D(ML8_PF_STAT_TMO_BEGIN) == 0 && D(ML8_PF_STAT_TMO_END) == 0,
        "begin=" + std::to_string(D(ML8_PF_STAT_TMO_BEGIN)) + " end=" + std::to_string(D(ML8_PF_STAT_TMO_END)));
    if (!E.c.NO_PUBLISH) {
        chk(s, "ABORTED + PUBLISHED + REJECTED == CANDIDATES",
            D(ML8_PF_STAT_ABORTED) + D(ML8_PF_STAT_PUBLISHED) + D(ML8_PF_STAT_REJECTED) == D(ML8_PF_STAT_CANDIDATES),
            "A=" + std::to_string(D(ML8_PF_STAT_ABORTED)) + " P=" + std::to_string(D(ML8_PF_STAT_PUBLISHED)) +
            " R=" + std::to_string(D(ML8_PF_STAT_REJECTED)) + " C=" + std::to_string(D(ML8_PF_STAT_CANDIDATES)));
    }
    chk(s, "boundary returned 0 and SAFETY == 0", R.boundary_ret == 0 && D(ML8_PF_STAT_SAFETY) == 0,
        "returned " + std::to_string(R.boundary_ret));

    {
        bool ok = true;
        std::string note;
        for (int L = 0; L < n - 1; ++L) {
            std::vector<int> want((size_t) N, -1);
            if (o.armed_on && o.elig[L]) {
                const std::vector<int> p = predicted(E, L + 1);
                for (size_t c = 0; c < p.size(); ++c) {
                    want[c] = p[c];
                }
            }
            for (int c = 0; c < N; ++c) {
                if (R.cand[L][c] != want[c]) {
                    ok = false;
                    note += " L" + std::to_string(L) + "[" + std::to_string(c) + "]=" +
                            std::to_string(R.cand[L][c]) + " want " + std::to_string(want[c]);
                }
            }
        }
        chk(s, "predictor cand == host reference (top-N of fill == -1 by score)", ok, note);
    }

    {
        bool ok = true;
        std::string note;
        for (int M = 0; M < n; ++M) {
            for (int k = 0; k < 2; ++k) {
                if (R.mism[(size_t) M * 2 + k] != 0) {
                    ok = false;
                    note += " M" + std::to_string(M) + (k ? " post" : " pre") + "=" +
                            std::to_string(R.mism[(size_t) M * 2 + k]);
                }
            }
        }
        chk(s, "every table entry, read at pre and post node, gives home bytes (all roles)", ok, note);
    }

    {
        bool ok = true;
        for (int M = 0; M < n; ++M) {
            for (size_t i = 0; i < (size_t) 3 * na; ++i) {
                const int64_t v = R.snap[((size_t) M * 2 + 1) * 3 * na + i];
                ok = ok && v == E.tab_init[M][i];
            }
        }
        chk(s, "node_end restored every table entry to its initial value", ok);
    }

    {
        bool ok = true;
        for (int M = 0; M < n; ++M) {
            const int64_t * dp[3] = { E.L[M].tg, E.L[M].tu, E.L[M].td };
            for (int r = 0; r < 3; ++r) {
                const auto t = dev_get(dp[r], (size_t) na);
                for (int e = 0; e < na; ++e) {
                    ok = ok && t[e] == E.tab_init[M][r * na + e];
                }
            }
        }
        chk(s, "after boundary, tg/tu/td == initial (home, or pinned VRAM slot for fill -2)", ok);
    }

    {
        uint64_t er = 0, eh = 0, eu = 0, eun = 0, ea = 0, ep = 0;
        for (int M = 0; M < n; ++M) {
            for (int e = 0; e < na; ++e) {
                const bool routed = E.off_h[M][e + 1] - E.off_h[M][e] > 0;
                const int64_t tg = snapv(E, R, M, 0, 0, e);
                const bool staged = staged_at(E, tg);
                if (routed) {
                    ++er;
                    if (tg >= E.arena_bytes) {
                        ++eh;
                    }
                }
                if (staged) {
                    ++ep;
                    if (routed) {
                        ++eu;
                        if (E.fill_h[M][e] >= 0 || (o.admit_layer == M && o.admit_e == e)) {
                            ++ea;
                        }
                    } else {
                        ++eun;
                    }
                }
            }
        }
        chk(s, "node_end: PUBLISHED == staged entries seen at node_begin", D(ML8_PF_STAT_PUBLISHED) == ep,
            "got " + std::to_string(D(ML8_PF_STAT_PUBLISHED)) + " want " + std::to_string(ep));
        chk(s, "node_end: ROUTED == routed experts", D(ML8_PF_STAT_ROUTED) == er,
            "got " + std::to_string(D(ML8_PF_STAT_ROUTED)) + " want " + std::to_string(er));
        chk(s, "node_end: HOST_READS == routed experts with tg in host part", D(ML8_PF_STAT_HOST_READS) == eh,
            "got " + std::to_string(D(ML8_PF_STAT_HOST_READS)) + " want " + std::to_string(eh));
        chk(s, "node_end: USED / UNUSED / ADMITTED over pub lists",
            D(ML8_PF_STAT_USED) == eu && D(ML8_PF_STAT_UNUSED) == eun && D(ML8_PF_STAT_ADMITTED) == ea,
            "used " + std::to_string(D(ML8_PF_STAT_USED)) + "/" + std::to_string(eu) + " unused " +
            std::to_string(D(ML8_PF_STAT_UNUSED)) + "/" + std::to_string(eun) + " adm " +
            std::to_string(D(ML8_PF_STAT_ADMITTED)) + "/" + std::to_string(ea));
        chk(s, "NODES == bound layers", D(ML8_PF_STAT_NODES) == (uint64_t) n,
            "got " + std::to_string(D(ML8_PF_STAT_NODES)));
    }
}

// Staged entries seen at node_begin must be exactly the predicted top-N of layer M, pointing at stage_base[c] + role_off.
static void verify_publish_exact(const std::string & s, const Env & E, const StepRes & R, const std::vector<int> & expect) {
    const int n = E.c.n, na = E.c.n_as;
    for (int M = 1; M < n; ++M) {
        std::vector<int> st;
        for (int e = 0; e < na; ++e) {
            if (staged_at(E, snapv(E, R, M, 0, 0, e))) {
                st.push_back(e);
            }
        }
        if (!expect[M]) {
            chk(s, "layer " + std::to_string(M) + ": no staged entries", st.empty(),
                "staged " + std::to_string(st.size()));
            continue;
        }
        const std::vector<int> want = predicted(E, M);
        bool ok = st.size() == want.size();
        for (int c = 0; c < (int) want.size(); ++c) {
            const int e = want[c];
            const int64_t sb = sb_of(E, M, c);
            ok = ok && snapv(E, R, M, 0, 0, e) == sb + E.roff[0] && snapv(E, R, M, 0, 1, e) == sb + E.roff[1] &&
                 snapv(E, R, M, 0, 2, e) == sb + E.roff[2];
        }
        for (int e : st) {
            ok = ok && std::find(want.begin(), want.end(), e) != want.end();
        }
        chk(s, "layer " + std::to_string(M) + ": staged set == predicted top-N, tg/tu/td at stage_base[c] + role_off",
            ok, "staged " + std::to_string(st.size()) + " want " + std::to_string(want.size()));
    }
}

static StepOpts normal_opts(const Env & E, uint64_t gen = 1) {
    StepOpts o;
    o.gen = gen;
    o.armed_on = true;
    o.elig.assign((size_t) E.c.n, 1);
    o.poll.assign((size_t) E.c.n, 1);
    o.poll[0] = 0;
    return o;
}

// ---- scenarios ------------------------------------------------------------------------------------------------------

static void scen1() {
    const std::string S = "s1";
    printf("== scenario 1: publish then restore (1-chunk roles {4096, 4096, 8192})\n");
    Env E = make_env(Cfg(), S);
    if (E.bound) {
        setup_routes(E);
        const StepOpts o = normal_opts(E);
        const StepRes R = run_step(E, o);
        verify_common(S, E, o, R);
        verify_publish_exact(S, E, R, { 0, 1, 1, 1 });
        chk(S, "PUBLISHED == 3N", delta(R, ML8_PF_STAT_PUBLISHED) == 3u * (uint64_t) E.c.N,
            "got " + std::to_string(delta(R, ML8_PF_STAT_PUBLISHED)));
    }
    finish(E);
    free_all();
}

static void scen2() {
    const std::string S = "s2";
    printf("== scenario 2: multi-chunk experts (role_bytes 200704 = 4 chunks, last partial)\n");
    Env E = make_env(cfg_big(4, 4), S);
    if (E.bound) {
        setup_routes(E);
        const StepOpts o = normal_opts(E);
        const StepRes R = run_step(E, o);
        verify_common(S, E, o, R);
        verify_publish_exact(S, E, R, { 0, 1, 1, 1 });
        chk(S, "PUBLISHED == 3N", delta(R, ML8_PF_STAT_PUBLISHED) == 3u * (uint64_t) E.c.N,
            "got " + std::to_string(delta(R, ML8_PF_STAT_PUBLISHED)));
    }
    finish(E);
    free_all();
}

static void scen3() {
    const std::string S = "s3";
    printf("== scenario 3: gate closes while a big copy is in flight (N=16, COPY_WG=1)\n");
    Env E = make_env(cfg_big(16, 1), S);
    if (E.bound) {
        setup_routes(E);
        StepOpts o = normal_opts(E);
        o.poll.assign((size_t) E.c.n, 0);  // node_begin(1) right after node_end(0): copies still in flight
        const StepRes R = run_step(E, o);
        verify_common(S, E, o, R);
        chk(S, "copy was in flight when node 1 began (ABORTED >= 1)", delta(R, ML8_PF_STAT_ABORTED) >= 1,
            "ABORTED=" + std::to_string(delta(R, ML8_PF_STAT_ABORTED)));
    }
    finish(E);
    free_all();
}

static void scen4() {
    const std::string S = "s4";
    printf("== scenario 4: stale generation word on layer 1 (publish refused)\n");
    Env E = make_env(Cfg(), S);
    if (E.bound) {
        setup_routes(E);
        const uint64_t gen = 1;
        const uint64_t stale = ((gen + 1) << 2) | ML8_PF_GATE_CLOSED;
        CK(hipMemcpy(E.L[1].state, &stale, sizeof(stale), hipMemcpyHostToDevice));
        const StepOpts o = normal_opts(E, gen);
        const StepRes R = run_step(E, o);
        verify_common(S, E, o, R);
        verify_publish_exact(S, E, R, { 0, 0, 1, 1 });
        chk(S, "layer 1 refused: REJECTED == N", delta(R, ML8_PF_STAT_REJECTED) == (uint64_t) E.c.N,
            "got " + std::to_string(delta(R, ML8_PF_STAT_REJECTED)));
        chk(S, "PUBLISHED == 2N (layers 2, 3)", delta(R, ML8_PF_STAT_PUBLISHED) == 2u * (uint64_t) E.c.N,
            "got " + std::to_string(delta(R, ML8_PF_STAT_PUBLISHED)));
    }
    finish(E);
    free_all();
}

static void scen5() {
    const std::string S = "s5";
    printf("== scenario 5: disarmed step is a no-op for the predictor\n");
    Env E = make_env(Cfg(), S);
    if (E.bound) {
        setup_routes(E);
        StepOpts o = normal_opts(E);
        o.armed_on = false;
        o.poll.assign((size_t) E.c.n, 0);
        const StepRes R = run_step(E, o);
        verify_common(S, E, o, R);
        const int zeroed[] = { ML8_PF_STAT_CANDIDATES, ML8_PF_STAT_PUBLISHED, ML8_PF_STAT_USED, ML8_PF_STAT_UNUSED,
                               ML8_PF_STAT_ADMITTED, ML8_PF_STAT_ABORTED, ML8_PF_STAT_REJECTED, ML8_PF_STAT_SKIP_LAYERS,
                               ML8_PF_STAT_TMO_BEGIN, ML8_PF_STAT_TMO_END, ML8_PF_STAT_GATE_SPINS,
                               ML8_PF_STAT_SAFETY, ML8_PF_STAT_WINDOW_MISS };
        bool ok = true;
        for (int k : zeroed) {
            ok = ok && delta(R, k) == 0;
        }
        chk(S, "all stats except ROUTED / HOST_READS / NODES are 0", ok);
        bool pre_ok = true;
        for (int M = 0; M < E.c.n; ++M) {
            for (size_t i = 0; i < (size_t) 3 * E.c.n_as; ++i) {
                pre_ok = pre_ok && R.snap[(size_t) M * 2 * 3 * E.c.n_as + i] == E.tab_init[M][i];
            }
        }
        chk(S, "tables never change (pre node_end == initial)", pre_ok);
    }
    finish(E);
    free_all();
}

static void scen6() {
    const std::string S = "s6";
    printf("== scenario 6: fill != -1 is never a candidate\n");
    Env E = make_env(Cfg(), S);
    if (E.bound) {
        // Pinned (-2, VRAM tables) are the three highest ranks; additionally the fourth-highest is fill -2 with home
        // tables. Candidates must be the next N eligible experts.
        std::vector<int> e4((size_t) E.c.n, -1);
        for (int M = 0; M < E.c.n; ++M) {
            for (int e = 0; e < E.c.n_as; ++e) {
                if (E.rank[M][e] == E.c.n_as - 4) {
                    e4[M] = e;
                }
            }
            set_fill(E, M, e4[M], -2);
        }
        setup_routes(E);
        const StepOpts o = normal_opts(E);
        const StepRes R = run_step(E, o);
        verify_common(S, E, o, R);
        verify_publish_exact(S, E, R, { 0, 1, 1, 1 });
        bool ok = true;
        for (int L = 0; L < E.c.n - 1; ++L) {
            for (int c = 0; c < E.c.N; ++c) {
                const int e = R.cand[L][c];
                ok = ok && e >= 0 && E.fill_h[L + 1][e] == -1;
                for (int k = 0; k < 3; ++k) {
                    ok = ok && e != E.pinned[L + 1][k];
                }
                ok = ok && e != e4[L + 1];
            }
        }
        chk(S, "no candidate has fill != -1 (pinned or fill -2 experts excluded)", ok);
    }
    finish(E);
    free_all();
}

static void scen7() {
    const std::string S = "s7";
    printf("== scenario 7: ineligible source layer 1 (skip bit, no candidates for layer 2)\n");
    Env E = make_env(Cfg(), S);
    if (E.bound) {
        setup_routes(E);
        StepOpts o = normal_opts(E);
        o.elig[1] = 0;
        const StepRes R = run_step(E, o);
        verify_common(S, E, o, R);
        verify_publish_exact(S, E, R, { 0, 1, 0, 1 });
        chk(S, "PUBLISHED == 2N (layers 1, 3)", delta(R, ML8_PF_STAT_PUBLISHED) == 2u * (uint64_t) E.c.N,
            "got " + std::to_string(delta(R, ML8_PF_STAT_PUBLISHED)));
        chk(S, "SKIP_LAYERS == 1 and no spin timeout", delta(R, ML8_PF_STAT_SKIP_LAYERS) == 1 &&
                                                       delta(R, ML8_PF_STAT_TMO_BEGIN) == 0 &&
                                                       delta(R, ML8_PF_STAT_TMO_END) == 0);
    }
    finish(E);
    free_all();
}

static void scen8() {
    const std::string S = "s8";
    printf("== scenario 8: NO_PUBLISH (copies happen, tables never change)\n");
    Cfg c;
    c.NO_PUBLISH = 1;
    Env E = make_env(c, S);
    if (E.bound) {
        setup_routes(E);
        const StepOpts o = normal_opts(E);
        const StepRes R = run_step(E, o);
        verify_common(S, E, o, R);
        verify_publish_exact(S, E, R, { 0, 0, 0, 0 });
        chk(S, "PUBLISHED == 0", delta(R, ML8_PF_STAT_PUBLISHED) == 0,
            "got " + std::to_string(delta(R, ML8_PF_STAT_PUBLISHED)));

        // Last writers of each parity: layer 2 (parity 0, from source 1) and layer 3 (parity 1, from source 2).
        const std::vector<uint8_t> stg = dev_get(E.arena, (size_t) E.stage_bytes);
        bool ok = true;
        for (int L = 1; L <= 2; ++L) {
            const int M = L + 1;
            for (int j = 0; j < E.c.N; ++j) {
                const int e = R.cand[L][j];
                const int64_t sb = sb_of(E, M, j);
                ok = ok && e >= 0;
                for (int r = 0; r < 3 && e >= 0; ++r) {
                    for (int64_t i = 0; i < E.c.rb[r]; ++i) {
                        ok = ok && stg[(size_t) (sb + E.roff[r] + i)] == blob_byte(M, r, e, i);
                    }
                }
            }
        }
        chk(S, "copies ran: last-written staging slots hold the candidates' home bytes", ok);
    }
    finish(E);
    free_all();
}

static void scen9() {
    const std::string S = "s9";
    printf("== scenario 9: node_end counters with a write-through admit of a staged routed expert\n");
    Env E = make_env(Cfg(), S);
    if (E.bound) {
        StepOpts o = normal_opts(E);
        o.admit_layer = 1;
        o.admit_e = predicted(E, 1)[0];
        setup_routes(E);  // routes include predicted[0] of layer 1
        const StepRes R = run_step(E, o);
        verify_common(S, E, o, R);
        verify_publish_exact(S, E, R, { 0, 1, 1, 1 });
        chk(S, "ADMITTED == 1 (the emulated write-through admit)", delta(R, ML8_PF_STAT_ADMITTED) == 1,
            "got " + std::to_string(delta(R, ML8_PF_STAT_ADMITTED)));
    }
    finish(E);
    free_all();
}

static void scen10() {
    const std::string S = "s10";
    printf("== scenario 10: rebind (N=2 then N=3), then a normal step\n");
    Cfg c2;
    c2.N = 2;
    Env E0 = make_env(c2, S + " bind#1 N=2");
    Cfg c3;
    c3.N = 3;
    Env E = make_env(c3, S + " bind#2 N=3");
    if (E.bound) {
        setup_routes(E);
        const StepOpts o = normal_opts(E);
        const StepRes R = run_step(E, o);
        verify_common(S, E, o, R);
        verify_publish_exact(S, E, R, { 0, 1, 1, 1 });
        chk(S, "PUBLISHED == 3N with N=3", delta(R, ML8_PF_STAT_PUBLISHED) == 9,
            "got " + std::to_string(delta(R, ML8_PF_STAT_PUBLISHED)));
    }
    finish(E0);
    finish(E);
    free_all();
}

int main(int argc, char ** argv) {
    const int dev = argc > 1 ? atoi(argv[1]) : 0;
    CK(hipSetDevice(dev));

    scen1();
    scen2();
    scen3();
    scen4();
    scen5();
    scen6();
    scen7();
    scen8();
    scen9();
    scen10();

    printf("%s: %d failure(s)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
