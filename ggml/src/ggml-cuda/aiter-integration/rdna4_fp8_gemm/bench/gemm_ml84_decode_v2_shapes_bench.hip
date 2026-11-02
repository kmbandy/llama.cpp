// bench/gemm_ml84_decode_v2_shapes_bench.hip (copy of gemm_ml84_decode_v2_bench with the N list {5120,5120},{17408,5120},{5120,17408}) -- ML8_4 decode-v2 M-tile band sweep.
//
// Sweeps the tuning variants below (ml84_v2_tune, gemm_ml84_decode_v2.h) over
// M in {16,24,32,48,64} x (N,K) in {(5120,5120),(34816,5120),(5120,17408),
// (248320,5120)}. One row per (shape, M, variant):
//   us       mean hipEvent time per launch (iters launches after 5 warm-ups).
//            Timed launches rotate over >= 256 MB of weight copies, so the
//            weight stream is not served from the last-level cache.
//   GBps     bytes_per_launch() accounting (B_nib + LUT + scales + A + C)
//   wGBps    weight stream only: N*K*0.5625 bytes (4.5-bit B_nib + scales)
//   oracle   max rel err vs host dequant of sampled (m,n) entries
//   vs_base  max |C - C_base| / max|C_base|, C_base = variant "base"
//   corr     PASS if oracle < 0.05 and vs_base < 1e-4, else FAIL (exit 1)
// Variants are explicit ml84_v2_tune structs, so the sweep does not depend on
// the process env. The only env this sets is MT_ML8_4_V2_KS_MAX=8 (if unset),
// so the persistent partial scratch can hold 8-way splits. Set it to 4 yourself
// and the ks_max=8 variants print "unsupported".
//
// Build (from the rdna4_fp8_gemm dir):
//   hipcc --offload-arch=gfx1201 -O3 -I/opt/rocm/include -I$PWD -I$PWD/bench
//     gemm_blockscale.hip gemm_trfeed_prod.hip gemm_ml84_prod.hip
//     gemm_ml84_decode_v2.hip bench/gemm_ml84_decode_v2_bench.hip
//     -o out/gemm_ml84_decode_v2_bench
// Run:   ./out/gemm_ml84_decode_v2_bench [iters=50] [variant-name]
// ML84_V2_SELFCHECK=1 also dry-runs the kernel's addressing on the host.
#include <hip/hip_runtime.h>
#include <hip/hip_fp8.h>
#include "ml84_trfeed_layout.h"
#include "trfeed_ml84_kernels.h"
#include "../gemm_capi.h"
#include "../gemm_ml84_decode_v2.h"
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <random>
#include <algorithm>
#include <functional>

#define CHK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    fprintf(stderr, "HIP %s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(3); } } while (0)

// bytes = N*K/2 (B_nib) + n_groups_k*16 (lut) + n_groups_k*N*4 (b_scale_g)
// + M_pad*K (A fp8) + M_pad*4 (a_scale) + M*N*4 (C f32).
static double bytes_per_launch(int M, int M_pad, int N, int K) {
    const int n_groups_k = K / QK_ML8;
    double b = 0.0;
    b += (double) N * K / 2.0;
    b += (double) n_groups_k * 16.0;
    b += (double) n_groups_k * N * 4.0;
    b += (double) M_pad * K;
    b += (double) M_pad * 4.0;
    b += (double) M * N * 4.0;
    return b;
}

// Variant table. "base" must stay first: it is the reference output for vs_base.
// Field order: dwn, ks, ks_max, fill, pipe (see ml84_v2_tune).
struct Variant { const char* name; ml84_v2_tune t; };
static const Variant kVariants[] = {
    {"base",          {0, 0, 0, 0, 0}},
    {"pipe",          {0, 0, 0, 0, 1}},
    {"dwn4",          {4, 0, 0, 0, 0}},
    {"dwn2",          {2, 0, 0, 0, 0}},
    {"dwn4_pipe",     {4, 0, 0, 0, 1}},
    {"dwn2_pipe",     {2, 0, 0, 0, 1}},
    {"ks2",           {0, 2, 0, 0, 0}},
    {"ks4",           {0, 4, 0, 0, 0}},
    {"ks8",           {0, 8, 8, 0, 0}},
    {"pipe_ks8",      {0, 8, 8, 0, 1}},
    {"dwn4_ks8",      {4, 8, 8, 0, 0}},
    {"dwn4_ks8_pipe", {4, 8, 8, 0, 1}},
    {"dwn2_ks8_pipe", {2, 8, 8, 0, 1}},
};

// ─────────────────────────────────────────────────────────────────────────
// ML84_V2_SELFCHECK=1: host-side dry run of the device kernel's addressing
// (same ml84_tile_nib_base as the kernel) for lanes {0,1,last} of waves
// {0,DWN-1} at the first and last block, asserting every offset is in range
// BEFORE any launch. Added after a sign-extension address bug (see
// gemm_ml84_decode_v2.hip's ml84_v2_group comment).
// ─────────────────────────────────────────────────────────────────────────
static bool ml84_v2_selfcheck(int M, int N, int K, const ml84_v2_tune& t,
                              size_t B_nib_bytes, size_t lut_bytes, size_t A_bytes, size_t P_bytes) {
    if (!std::getenv("ML84_V2_SELFCHECK")) return true;
    const int dwn = t.dwn ? t.dwn : 8;
    const int bn = 16 * dwn;
    const int dtm = (M + 15) / 16;
    const int dbk = (K % 128 == 0) ? 128 : 64;
    const int nblk = (N + bn - 1) / bn;
    const int ks = ml84_decode_v2_split_k(N, M, &t);
    const int groups_per_slab = dbk / QK_ML8;
    printf("--- ML84_V2_SELFCHECK M=%d N=%d K=%d dwn=%d pipe=%d dtm=%d dbk=%d ks=%d nblk=%d ---\n",
           M, N, K, dwn, t.pipe, dtm, dbk, ks, nblk);
    printf("    B_nib_bytes=%zu lut_bytes=%zu A_bytes=%zu P_bytes=%zu\n", B_nib_bytes, lut_bytes, A_bytes, P_bytes);

    bool ok = true;
    const int block_x[2] = {0, std::max(0, nblk - 1)};
    const int block_z[2] = {0, std::max(0, ks - 1)};
    const int waves[2]   = {0, dwn - 1};
    const int lanes[3]   = {0, 1, 31};

    for (int bx : block_x) {
        for (int bz : block_z) {
            const int n0 = bx * bn;
            const int slabs = K / dbk;
            const int spb = (slabs + ks - 1) / ks;
            const int s_lo = bz * spb, s_hi = std::min(slabs, s_lo + spb);
            const int slab_probe[2] = {s_lo, std::max(s_lo, s_hi - 1)};
            for (int s : slab_probe) {
                if (s < s_lo || s >= s_hi) continue;
                const int k0 = s * dbk;
                for (int r : {0, dtm * 16 - 1}) {
                    const size_t a_off = (size_t) r * K + k0 + (dbk - 16);
                    if (a_off + 16 > A_bytes) { printf("    *** A OOB bx=%d bz=%d s=%d r=%d ***\n", bx, bz, s, r); ok = false; }
                }
                for (int g_local = 0; g_local < groups_per_slab; ++g_local) {
                    const int k_abs0 = k0 + g_local * QK_ML8;
                    const int g = k_abs0 / QK_ML8;
                    if ((size_t) g * 16 + 16 > lut_bytes) { printf("    *** LUT OOB g=%d ***\n", g); ok = false; }
                    for (int step : {0, 3}) {
                        const int kt = (k_abs0 + step * 16) / 16;
                        for (int w : waves) {
                            const int nt = n0 / 16 + w;
                            const size_t nib_base = ml84_tile_nib_base(kt, nt, N / 16);
                            for (int ln : lanes) {
                                if (nib_base + (size_t) ln * 4 + 4 > B_nib_bytes) {
                                    printf("    *** B_nib OOB bx=%d bz=%d kt=%d nt=%d lane=%d ***\n", bx, bz, kt, nt, ln);
                                    ok = false;
                                }
                            }
                        }
                    }
                }
            }
            if (ks > 1) {
                const int nhi = std::min(n0 + bn, N);
                for (int m : {0, std::max(0, M - 1)}) {
                    for (int nn : {n0, std::max(n0, nhi - 1)}) {
                        const size_t p_need = (((size_t) bz * 64 + m) * N + nn + 1) * sizeof(float);
                        if (p_need > P_bytes) { printf("    *** P OOB bz=%d m=%d n=%d ***\n", bz, m, nn); ok = false; }
                    }
                }
            }
        }
    }
    printf("--- ML84_V2_SELFCHECK %s ---\n", ok ? "PASS" : "*** FAIL ***");
    return ok;
}

// ─────────────────────────────────────────────────────────────────────────
// Weights: built once per (N,K) shape and reused across the M band.
// ─────────────────────────────────────────────────────────────────────────
struct WeightSet {
    int N = 0, K = 0, n_groups_k = 0;
    std::vector<block_ml8_4> w;          // ground-truth ml8-4 blocks, [N][n_groups_k]
    std::vector<uint8_t> lut;            // [n_groups_k][16] e4m3 codes
    std::vector<uint8_t> B_nib;          // packed nibbles (ML84_TRFEED)
    std::vector<float> b_scale_g;        // [n_groups_k][N]
    uint8_t* d_lut = nullptr;
    // Device copies of B_nib/b_scale_g, rotated per timed launch so the weight
    // stream comes from DRAM, not the last-level cache (MALL), as in production.
    std::vector<uint8_t*> d_B;
    std::vector<float*> d_bs;
};
static constexpr size_t kRotBytes = (size_t) 256 << 20;

static void build_weights(WeightSet& ws, int N, int K) {
    ws.N = N;
    ws.K = K;
    ws.n_groups_k = K / QK_ML8;
    std::mt19937 rng(0x4D4C5632u ^ (uint32_t) (N * 7919 + K));
    std::uniform_real_distribution<float> scale_dist(0.5f, 1.5f);
    std::uniform_int_distribution<int> nib_dist(0, 15);
    std::uniform_real_distribution<float> a_dist(-1.0f, 1.0f);

    ws.w.resize((size_t) N * ws.n_groups_k);
    for (auto& blk : ws.w) {
        blk.scale = scale_dist(rng);
        for (int i = 0; i < QK_ML8 / 2; ++i) blk.qs[i] = (uint8_t) (nib_dist(rng) | (nib_dist(rng) << 4));
    }
    ws.lut.resize((size_t) ws.n_groups_k * 16);
    for (int g = 0; g < ws.n_groups_k; ++g) {
        std::vector<float> centroids(16);
        for (int i = 0; i < 16; ++i) centroids[i] = -1.0f + 2.0f * (float) i / 15.0f;
        for (int i = 0; i < 16; ++i) centroids[i] += 0.02f * a_dist(rng);
        std::sort(centroids.begin(), centroids.end());
        for (int i = 0; i < 16; ++i)
            ws.lut[(size_t) g * 16 + i] = ml84_encode_e4m3(std::max(-1.0f, std::min(1.0f, centroids[i])));
    }
    ws.B_nib.resize((size_t) N * K / 2);
    ws.b_scale_g.resize((size_t) ws.n_groups_k * N);
    ml84_trfeed_pack_host(ws.w.data(), N, K, ws.B_nib.data(), ws.b_scale_g.data());

    const size_t per_copy = ws.B_nib.size() + ws.b_scale_g.size() * sizeof(float);
    const size_t ncopy = std::max<size_t>(1, std::min<size_t>(16, (kRotBytes + per_copy - 1) / per_copy));
    CHK(hipMalloc(&ws.d_lut, ws.lut.size()));
    CHK(hipMemcpy(ws.d_lut, ws.lut.data(), ws.lut.size(), hipMemcpyHostToDevice));
    for (size_t c = 0; c < ncopy; ++c) {
        uint8_t* dB = nullptr;
        float* dbs = nullptr;
        CHK(hipMalloc(&dB, ws.B_nib.size()));
        CHK(hipMalloc(&dbs, ws.b_scale_g.size() * sizeof(float)));
        CHK(hipMemcpy(dB, ws.B_nib.data(), ws.B_nib.size(), hipMemcpyHostToDevice));
        CHK(hipMemcpy(dbs, ws.b_scale_g.data(), ws.b_scale_g.size() * sizeof(float), hipMemcpyHostToDevice));
        ws.d_B.push_back(dB);
        ws.d_bs.push_back(dbs);
    }
}

static void free_weights(WeightSet& ws) {
    hipFree(ws.d_lut);
    for (uint8_t* p : ws.d_B) hipFree(p);
    for (float* p : ws.d_bs) hipFree(p);
}

static float dequant_w(const WeightSet& ws, int n, int k) {
    const int g = k / QK_ML8;
    const block_ml8_4& blk = ws.w[(size_t) n * ws.n_groups_k + g];
    const int kk = k % QK_ML8;
    const uint8_t packed = blk.qs[kk / 2];
    const uint8_t idx = (kk & 1) ? ((packed >> 4) & 0x0Fu) : (packed & 0x0Fu);
    return ml84_decode_e4m3(ws.lut[(size_t) g * 16 + idx]) * blk.scale;
}

static double time_us(const std::function<void()>& fn, int iters) {
    for (int i = 0; i < 300; ++i) fn();   // long warm-up: M=1 was otherwise measured at ramping DPM clocks
    CHK(hipDeviceSynchronize());
    hipEvent_t a, b;
    CHK(hipEventCreate(&a));
    CHK(hipEventCreate(&b));
    CHK(hipEventRecord(a, 0));
    for (int i = 0; i < iters; ++i) fn();
    CHK(hipEventRecord(b, 0));
    CHK(hipEventSynchronize(b));
    float ms = 0.f;
    CHK(hipEventElapsedTime(&ms, a, b));
    CHK(hipEventDestroy(a));
    CHK(hipEventDestroy(b));
    return (double) ms * 1000.0 / iters;
}

// One M band over every variant. Per-variant rows print as they finish.
static void run_band(const WeightSet& ws, int M, int iters, const char* only, int* fails) {
    const int N = ws.N, K = ws.K;
    const int M_pad = ((M + 15) / 16) * 16;

    // ---- A rows (fp8) and per-row a_scale ----
    std::mt19937 rng(0x5A5A0000u ^ (uint32_t) (M * 1000003 + N * 31 + K));
    std::uniform_real_distribution<float> a_dist(-1.0f, 1.0f);
    std::vector<float> a_scale(M_pad, 0.0f);
    std::vector<uint8_t> Ah((size_t) M_pad * K, 0);
    for (int m = 0; m < M; ++m) {
        std::vector<float> row(K);
        float amax = 1e-6f;
        for (int k = 0; k < K; ++k) { row[k] = a_dist(rng); amax = std::max(amax, std::fabs(row[k])); }
        a_scale[m] = amax / 448.0f;
        for (int k = 0; k < K; ++k) Ah[(size_t) m * K + k] = ml84_encode_e4m3(row[k] / a_scale[m]);
    }

    // ---- oracle samples: dequant (independent of B_nib) ----
    struct Sample { int i, j; float ref; };
    std::vector<Sample> samples;
    const int SI = std::min(M, 8), SJ = std::min(N, 32);
    for (int si = 0; si < SI; ++si) {
        const int i = (int) ((size_t) si * M / SI);
        for (int sj = 0; sj < SJ; ++sj) {
            const int j = (int) ((size_t) sj * N / SJ);
            float acc = 0.f;
            for (int k = 0; k < K; ++k) acc += ml84_decode_e4m3(Ah[(size_t) i * K + k]) * dequant_w(ws, j, k);
            samples.push_back({i, j, acc * a_scale[i]});
        }
    }

    uint8_t* d_A = nullptr;
    float* d_as = nullptr;
    float* d_C = nullptr;
    const size_t c_bytes = (size_t) M * N * sizeof(float);
    CHK(hipMalloc(&d_A, Ah.size()));
    CHK(hipMalloc(&d_as, a_scale.size() * sizeof(float)));
    CHK(hipMalloc(&d_C, c_bytes));
    CHK(hipMemcpy(d_A, Ah.data(), Ah.size(), hipMemcpyHostToDevice));
    CHK(hipMemcpy(d_as, a_scale.data(), a_scale.size() * sizeof(float), hipMemcpyHostToDevice));

    const double bpl = bytes_per_launch(M, M_pad, N, K);
    const double wbytes = (double) N * K * 0.5625;
    // P scratch bound for the selfcheck: 8 splits (bench sets MT_ML8_4_V2_KS_MAX=8).
    const size_t p_bytes = (size_t) 8 * 64 * (size_t) ml84_decode_v2_max_n() * sizeof(float);

    std::vector<float> Cref, Cv((size_t) M * N);
    bool have_ref = false;
    for (const Variant& v : kVariants) {
        if (only && std::strcmp(only, v.name) != 0) continue;
        ml84_v2_tune t = v.t;
        if (!ml84_v2_selfcheck(M, N, K, t, ws.B_nib.size(), ws.lut.size(), Ah.size(), p_bytes)) {
            ++*fails;
            continue;
        }
        CHK(hipMemset(d_C, 0, c_bytes));
        const bool ok = rdna4_gemm_ml84_decode_v2_m64_tuned(M, d_A, ws.d_B[0], ws.d_lut, d_C, d_as, ws.d_bs[0],
                                                            M_pad, N, K, &t, 0);
        if (!ok) {
            printf("%-7d %-6d %-3d %-14s unsupported (launcher declined)\n", N, K, M, v.name);
            continue;
        }
        CHK(hipGetLastError());
        CHK(hipDeviceSynchronize());
        CHK(hipMemcpy(Cv.data(), d_C, c_bytes, hipMemcpyDeviceToHost));

        double oracle = 0.0;
        for (const Sample& s : samples) {
            const double r = std::fabs((double) Cv[(size_t) s.i * N + s.j] - s.ref) / (std::fabs((double) s.ref) + 1e-3);
            oracle = std::max(oracle, r);
        }
        double vs_base = -1.0;   // -1 = no reference yet
        if (std::strcmp(v.name, "base") == 0) { Cref = Cv; have_ref = true; }
        if (have_ref) {
            double max_abs = 0.0, max_ref = 0.0;
            for (size_t i = 0; i < Cv.size(); ++i) {
                max_abs = std::max(max_abs, (double) std::fabs((double) Cv[i] - (double) Cref[i]));
                max_ref = std::max(max_ref, (double) std::fabs((double) Cref[i]));
            }
            vs_base = max_abs / (max_ref + 1e-30);
        }

        size_t launch_no = 0;
        const size_t ncopy = ws.d_B.size();
        const double us = time_us([&]() {
            const size_t c = launch_no++ % ncopy;
            rdna4_gemm_ml84_decode_v2_m64_tuned(M, d_A, ws.d_B[c], ws.d_lut, d_C, d_as, ws.d_bs[c], M_pad, N, K, &t, 0);
        }, iters);
        const double gbps = bpl / (us * 1e-6) / 1e9;
        const double wgbps = wbytes / (us * 1e-6) / 1e9;

        const bool pass = oracle < 0.05 && (vs_base < 0.0 || vs_base < 1e-4);
        if (!pass) ++*fails;
        char vs_str[32];
        if (vs_base < 0.0) std::snprintf(vs_str, sizeof(vs_str), "na");
        else std::snprintf(vs_str, sizeof(vs_str), "%.3g", vs_base);
        printf("%-7d %-6d %-3d %-14s %9.1f %8.1f %8.1f %10.3g %10s %s\n",
               N, K, M, v.name, us, gbps, wgbps, oracle, vs_str, pass ? "PASS" : "FAIL");
        fflush(stdout);
    }

    hipFree(d_A);
    hipFree(d_as);
    hipFree(d_C);
}

int main(int argc, char** argv) {
    const int iters = (argc > 1) ? std::atoi(argv[1]) : 50;
    const char* only = (argc > 2) ? argv[2] : nullptr;
    // Split-K 8 needs the partial scratch sized for 8 (allocated at first use).
    setenv("MT_ML8_4_V2_KS_MAX", "8", 0);

    struct NK { int N, K; };
    const NK nks[] = {
        {5120, 5120},     // attn/ssm out, q/k/v: 40 N-blocks at BN=128
        {17408, 5120},    // FFN gate/up (task shape)
        {5120, 17408},    // ffn_down: K-long, the workgroup-starved shape
        
    };
    const int Ms[] = {1, 8, 16, 24, 32, 48, 64};

    printf("%-7s %-6s %-3s %-14s %9s %8s %8s %10s %10s %s\n",
           "N", "K", "M", "variant", "us", "GBps", "wGBps", "oracle", "vs_base", "corr");
    int fails = 0;
    for (const NK& nk : nks) {
        WeightSet ws;
        build_weights(ws, nk.N, nk.K);
        for (int M : Ms) run_band(ws, M, iters, only, &fails);
        free_weights(ws);
    }
    printf("%s\n", fails ? "SOME CHECKS FAILED" : "ALL CHECKS PASSED");
    return fails ? 1 : 0;
}
