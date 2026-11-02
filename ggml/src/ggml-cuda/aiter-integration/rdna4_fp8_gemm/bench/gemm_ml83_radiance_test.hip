// bench/gemm_ml83_radiance_test.hip - correctness, stage check and benchmark
// for gemm_ml83_radiance (f32 and bf16 outputs). RX 9070 XT (gfx1201) only:
// run with HIP_VISIBLE_DEVICES=1. Aborts unless device 0 is a 9070.
//
// Flow per shape: planar 3-bit weights -> rdna4_ml83_decode_pack (canonical
// layout, the only weight copy) -> rdna4_gemm_ml83_radiance_prep (colscale + T)
// -> GEMM. The naive reference reads the planar weights and the same T table.
//
// Build (from the worktree root):
//   hipcc --offload-arch=gfx1201 -O3 -I/opt/rocm/include -I$PWD -I$PWD/bench \
//     gemm_ml83_radiance.hip gemm_ml83_decode.hip bench/gemm_ml83_radiance_test.hip -o ml83_radiance_test
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>
#include "gemm_ml83_decode.h"
#include "gemm_ml83_radiance.h"

#define CK(x)                                                                              \
    do {                                                                                   \
        hipError_t e_ = (x);                                                               \
        if (e_ != hipSuccess) {                                                            \
            fprintf(stderr, "HIP error '%s' at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(3);                                                                  \
        }                                                                                  \
    } while (0)

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------
static float e4m3_cpu(uint8_t b) {
    const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
    const float v = (e == 0) ? (float)m * (1.0f / 512.0f)
                             : (1.0f + m / 8.0f) * std::ldexp(1.0f, e - 7);
    return s ? -v : v;
}

static uint8_t rand_e4m3(std::mt19937& rng, int emin, int emax) {
    std::uniform_int_distribution<int> ed(emin, emax), md(0, 7), sd(0, 1);
    const int s = sd(rng), e = ed(rng), m = md(rng);
    return (uint8_t)((s << 7) | (e << 3) | m);
}

// Round-to-nearest-even fp32 -> bf16 bits (same rule as the kernel epilogue).
static uint16_t rne_bf16(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static float bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

template <typename T>
static T* dev_alloc(size_t n) {
    T* d = nullptr;
    CK(hipMalloc(&d, std::max<size_t>(n, 1) * sizeof(T)));
    return d;
}

template <typename T>
static T* to_device(const std::vector<T>& h) {
    T* d = dev_alloc<T>(h.size());
    CK(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    return d;
}

template <typename T>
static void to_host(std::vector<T>& h, const T* d) {
    CK(hipMemcpy(h.data(), d, h.size() * sizeof(T), hipMemcpyDeviceToHost));
}

static int planar_idx(const std::vector<uint8_t>& B_lo, const std::vector<uint8_t>& B_hi, int K, int n, int k) {
    const uint32_t lo = ((uint32_t)B_lo[(size_t)n * (K / 4) + k / 4] >> (2 * (k & 3))) & 3u;
    const uint32_t hi = ((uint32_t)B_hi[(size_t)n * (K / 8) + k / 8] >> (k & 7)) & 1u;
    return (int)(lo | (hi << 2));
}

// ---------------------------------------------------------------------------
// Naive reference kernels (plain f32, no WMMA, no packing).
// ---------------------------------------------------------------------------
// Wd[n][k] = e4m3(T[g][n][idx]) from the planar weight.
__global__ void ref_dequant_kernel(const uint8_t* __restrict__ B_lo, const uint8_t* __restrict__ B_hi,
                                   const uint8_t* __restrict__ T, float* __restrict__ Wd, int N, int K) {
    const size_t total = (size_t)N * K;
    for (size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x; t < total;
         t += (size_t)gridDim.x * blockDim.x) {
        const int n = (int)(t / K), k = (int)(t % K);
        const uint32_t lo = ((uint32_t)B_lo[(size_t)n * (K / 4) + k / 4] >> (2 * (k & 3))) & 3u;
        const uint32_t hi = ((uint32_t)B_hi[(size_t)n * (K / 8) + k / 8] >> (k & 7)) & 1u;
        const int g = k / 64;
        const uint8_t tb = T[((size_t)g * N + n) * 8 + (lo | (hi << 2))];
        Wd[t] = __builtin_amdgcn_cvt_f32_fp8((uint32_t)tb, 0);
    }
}

// C[m][n] = (sum_k e4m3(A[m][k]) * Wd[n][k]) * colscale[n] * a_scale[m]
__global__ void ref_gemm_kernel(const uint8_t* __restrict__ A, const float* __restrict__ Wd,
                                const float* __restrict__ colscale, const float* __restrict__ a_scale,
                                float* __restrict__ C, int M, int N, int K) {
    __shared__ float sA[16][16], sB[16][16];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int m = blockIdx.y * 16 + ty, n = blockIdx.x * 16 + tx;
    float acc = 0.f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        sA[ty][tx] = (m < M) ? __builtin_amdgcn_cvt_f32_fp8((uint32_t)A[(size_t)m * K + k0 + tx], 0) : 0.f;
        const int nb = blockIdx.x * 16 + tx;
        sB[ty][tx] = (nb < N) ? Wd[(size_t)nb * K + k0 + ty] : 0.f;
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) acc += sA[ty][kk] * sB[kk][tx];
        __syncthreads();
    }
    if (m < M && n < N) C[(size_t)m * N + n] = acc * colscale[n] * a_scale[m];
}

// ---------------------------------------------------------------------------
// Checks
// ---------------------------------------------------------------------------
// max|got-ref| <= 2e-3 * max|ref| + 1e-5
static bool close_ok(const std::vector<float>& got, const std::vector<float>& ref, const char* tag) {
    double maxref = 0.0, maxdiff = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        maxref = std::max(maxref, (double)std::fabs(ref[i]));
        maxdiff = std::max(maxdiff, (double)std::fabs((double)got[i] - (double)ref[i]));
    }
    const double tol = 2e-3 * maxref + 1e-5;
    const bool ok = maxdiff <= tol;
    printf("  %-34s max|diff|=%.4g  max|ref|=%.4g  tol=%.4g  %s\n", tag, maxdiff, maxref, tol, ok ? "PASS" : "FAIL");
    return ok;
}

static double pearson(const std::vector<double>& a, const std::vector<double>& b) {
    const double n = (double)a.size();
    double sa = 0, sb = 0;
    for (size_t i = 0; i < a.size(); ++i) { sa += a[i]; sb += b[i]; }
    const double ma = sa / n, mb = sb / n;
    double num = 0, da = 0, db = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = a[i] - ma, y = b[i] - mb;
        num += x * y; da += x * x; db += y * y;
    }
    return num / std::sqrt(da * db);
}

// Stage check: the device LDS tile (both TN variants) built from the CANONICAL
// packed weights must equal a CPU replica computed from the planar weight and
// the device T table.
static bool stage_check(int N, int K, const std::vector<uint8_t>& B_lo, const std::vector<uint8_t>& B_hi,
                        const std::vector<uint8_t>& T_h, const uint8_t* d_blo, const uint8_t* d_bhi,
                        const uint8_t* d_T) {
    bool all_ok = true;
    const int n0 = 128;
    for (int tn : {4, 2}) {
        const int LBK = (tn == 4) ? 64 : 128;
        const int BNF = 32 * tn;
        const int k0 = LBK;
        uint8_t* d_out = dev_alloc<uint8_t>((size_t)BNF * LBK);
        if (!rdna4_gemm_ml83_radiance_stage_dump(tn, d_blo, d_bhi, d_T, N, K, n0, k0, d_out, 0)) {
            fprintf(stderr, "stage dump launch rejected (tn=%d)\n", tn);
            return false;
        }
        CK(hipDeviceSynchronize());
        std::vector<uint8_t> got((size_t)BNF * LBK);
        to_host(got, d_out);
        CK(hipFree(d_out));

        int bad = 0, fr = -1, fc = -1;
        uint8_t fgot = 0, fwant = 0;
        for (int r = 0; r < BNF; ++r) {
            for (int c = 0; c < LBK; ++c) {
                const int n = n0 + r, k = k0 + c, g = k / 64;
                const int idx = planar_idx(B_lo, B_hi, K, n, k);
                const uint8_t want = T_h[((size_t)g * N + n) * 8 + idx];
                const uint8_t g_b = got[(size_t)r * LBK + c];
                if (g_b != want) {
                    if (bad == 0) { fr = r; fc = c; fgot = g_b; fwant = want; }
                    ++bad;
                }
            }
        }
        printf("--- ML83 STAGE CHECK tn=%d tile [%d x %d] n0=%d k0=%d: %s (mismatch %d/%d) ---\n",
               tn, BNF, LBK, n0, k0, bad ? "FAIL" : "PASS", bad, BNF * LBK);
        if (bad) {
            printf("    first mismatch: row=%d col=%d got=0x%02x want=0x%02x\n", fr, fc, fgot, fwant);
            all_ok = false;
        }
    }
    return all_ok;
}

// ---------------------------------------------------------------------------
// One shape: pack, prep, stage check, GEMMs (f32 + bf16), naive reference,
// checks, optional bench.
// ---------------------------------------------------------------------------
static float median_ms(std::function<void()> launch, std::vector<float>& ms_out) {
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
    for (int i = 0; i < 3; ++i) launch();
    CK(hipDeviceSynchronize());
    ms_out.clear();
    for (int i = 0; i < 20; ++i) {
        CK(hipEventRecord(e0, 0));
        launch();
        CK(hipEventRecord(e1, 0));
        CK(hipEventSynchronize(e1));
        float ms = 0.f;
        CK(hipEventElapsedTime(&ms, e0, e1));
        ms_out.push_back(ms);
    }
    CK(hipEventDestroy(e0));
    CK(hipEventDestroy(e1));
    std::sort(ms_out.begin(), ms_out.end());
    return 0.5f * (ms_out[9] + ms_out[10]);
}

static bool run_case(int M, int N, int K, bool small, bool bench) {
    printf("\n== case M=%d N=%d K=%d%s ==\n", M, N, K, small ? " (exact CPU checks)" : "");
    const int G = K / 64;
    std::mt19937 rng(0x4D4C3833u ^ (uint32_t)(M * 1000003u + N * 7919u + K));
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_real_distribution<float> bs_d(0.05f, 0.5f), as_d(0.5f, 2.0f);

    // Planar weights (reference + pack input).
    std::vector<uint8_t> B_lo((size_t)N * (K / 4)), B_hi((size_t)N * (K / 8));
    std::vector<uint8_t> lut((size_t)G * 8), A((size_t)M * K);
    std::vector<float> bs((size_t)G * N), a_scale(M);
    for (auto& v : B_lo) v = (uint8_t)byte_d(rng);
    for (auto& v : B_hi) v = (uint8_t)byte_d(rng);
    for (auto& v : lut) v = rand_e4m3(rng, 5, 9);
    for (auto& v : bs) v = bs_d(rng);
    for (auto& v : A) v = rand_e4m3(rng, 4, 10);
    for (auto& v : a_scale) v = as_d(rng);

    // Canonical decode-pack layout (the only weight copy the GEMM reads).
    std::vector<uint8_t> P_lo((size_t)N * K / 4), P_hi((size_t)N * K / 8);
    rdna4_ml83_decode_pack(B_lo.data(), B_hi.data(), P_lo.data(), P_hi.data(), N, K);

    uint8_t* d_lo = to_device(B_lo);     // planar, reference only
    uint8_t* d_hi = to_device(B_hi);
    uint8_t* d_blo = to_device(P_lo);    // canonical, kernel input
    uint8_t* d_bhi = to_device(P_hi);
    uint8_t* d_lut = to_device(lut);
    float* d_bs = to_device(bs);
    uint8_t* d_A = to_device(A);
    float* d_as = to_device(a_scale);

    const size_t tbytes = rdna4_gemm_ml83_radiance_table_bytes(N, K);
    const size_t atbytes = rdna4_gemm_ml83_radiance_retile_bytes(M, K);
    float* d_cs = dev_alloc<float>(rdna4_gemm_ml83_radiance_colscale_floats(N));
    uint8_t* d_T = dev_alloc<uint8_t>(tbytes);
    uint8_t* d_AT = dev_alloc<uint8_t>(atbytes);
    float* d_C = dev_alloc<float>((size_t)M * N);
    uint16_t* d_Cb = dev_alloc<uint16_t>((size_t)M * N);
    float* d_Cref = dev_alloc<float>((size_t)M * N);
    float* d_Wd = dev_alloc<float>((size_t)N * K);

    bool ok = true;
    if (!rdna4_gemm_ml83_radiance_prep(d_lut, d_bs, N, K, d_cs, d_T, 0) ||
        !rdna4_gemm_ml83_radiance_retile_a(M, K, d_A, d_AT, 0)) {
        printf("  prep/retile rejected\n");
        return false;
    }
    CK(hipDeviceSynchronize());

    std::vector<float> cs(rdna4_gemm_ml83_radiance_colscale_floats(N));
    std::vector<uint8_t> T_h(tbytes);
    to_host(cs, d_cs);
    to_host(T_h, d_T);

    if (small) {
        // Stage check first: both tile shapes must pass before anything else.
        ok &= stage_check(N, K, B_lo, B_hi, T_h, d_blo, d_bhi, d_T);
    }

    // Kernels under test: f32 and bf16 outputs.
    if (!rdna4_gemm_ml83_radiance(M, d_AT, d_as, d_blo, d_bhi, d_T, d_cs, d_C, N, K, 0) ||
        !rdna4_gemm_ml83_radiance_bf16(M, d_AT, d_as, d_blo, d_bhi, d_T, d_cs, d_Cb, N, K, 0)) {
        printf("  gemm rejected\n");
        return false;
    }
    CK(hipDeviceSynchronize());
    CK(hipGetLastError());

    // Naive f32 reference from the same T-table weights.
    ref_dequant_kernel<<<(unsigned)(((size_t)N * K + 255) / 256), 256>>>(d_lo, d_hi, d_T, d_Wd, N, K);
    ref_gemm_kernel<<<dim3(N / 16, (M + 15) / 16), dim3(16, 16)>>>(d_A, d_Wd, d_cs, d_as, d_Cref, M, N, K);
    CK(hipDeviceSynchronize());
    CK(hipGetLastError());

    std::vector<float> C((size_t)M * N), Cref((size_t)M * N);
    std::vector<uint16_t> Cb((size_t)M * N);
    to_host(C, d_C);
    to_host(Cref, d_Cref);
    to_host(Cb, d_Cb);

    printf("  kernel vs naive GPU reference:\n");
    ok &= close_ok(C, Cref, "gemm_ml83 f32 vs naive");

    // bf16 output must equal rne_bf16 of the f32 output bitwise (same accumulation).
    size_t bf_bad = 0;
    double bf_maxrel = 0.0;
    for (size_t i = 0; i < C.size(); ++i) {
        if (rne_bf16(C[i]) != Cb[i]) ++bf_bad;
        const double d = std::fabs((double)bf16_to_f32(Cb[i]) - (double)C[i]);
        const double rel = C[i] != 0.f ? d / std::fabs((double)C[i]) : 0.0;
        bf_maxrel = std::max(bf_maxrel, rel);
    }
    const bool bf_ok = (bf_bad == 0) && (bf_maxrel <= 4e-3);
    printf("  bf16 vs f32 (rne bitwise): mismatches=%zu/%zu  max rel=%.3g (<=2^-8 bf16 rounding)  %s\n",
           bf_bad, C.size(), bf_maxrel, bf_ok ? "PASS" : "FAIL");
    ok &= bf_ok;

    if (small) {
        // CPU reference from T (double). colscale re-derived on CPU.
        std::vector<double> Ad((size_t)M * K), Wc((size_t)N * K), We((size_t)N * K);
        for (size_t i = 0; i < Ad.size(); ++i) Ad[i] = e4m3_cpu(A[i]);
        std::vector<double> cs_cpu(N);
        for (int n = 0; n < N; ++n) {
            double mx = 0.0;
            for (int g = 0; g < G; ++g) {
                double lam = 0.0;
                for (int c = 0; c < 8; ++c) lam = std::max(lam, (double)std::fabs(e4m3_cpu(lut[(size_t)g * 8 + c])));
                mx = std::max(mx, (double)bs[(size_t)g * N + n] * lam);
            }
            cs_cpu[n] = std::max(mx / 448.0, 1e-12);
        }
        double cs_maxrel = 0.0;
        for (int n = 0; n < N; ++n) cs_maxrel = std::max(cs_maxrel, std::fabs(cs_cpu[n] - cs[n]) / cs_cpu[n]);
        printf("  colscale CPU vs device: max rel diff %.3g %s\n", cs_maxrel, cs_maxrel < 1e-6 ? "PASS" : "FAIL");
        ok &= cs_maxrel < 1e-6;

        for (int n = 0; n < N; ++n)
            for (int k = 0; k < K; ++k) {
                const int g = k / 64, idx = planar_idx(B_lo, B_hi, K, n, k);
                Wc[(size_t)n * K + k] = e4m3_cpu(T_h[((size_t)g * N + n) * 8 + idx]);
                We[(size_t)n * K + k] = (double)e4m3_cpu(lut[(size_t)g * 8 + idx]) * bs[(size_t)g * N + n];
            }
        std::vector<float> Ccpu((size_t)M * N);
        std::vector<double> Cex((size_t)M * N), Cgpu((size_t)M * N);
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                double s = 0.0, sx = 0.0;
                for (int k = 0; k < K; ++k) {
                    s += Ad[(size_t)m * K + k] * Wc[(size_t)n * K + k];
                    sx += Ad[(size_t)m * K + k] * We[(size_t)n * K + k];
                }
                Ccpu[(size_t)m * N + n] = (float)(s * cs_cpu[n] * a_scale[m]);
                Cex[(size_t)m * N + n] = sx * a_scale[m];
                Cgpu[(size_t)m * N + n] = C[(size_t)m * N + n];
            }
        printf("  naive GPU reference vs CPU reference:\n");
        ok &= close_ok(Cref, Ccpu, "naive vs CPU (T-table weights)");

        // Exact f32 dequant (no T rounding) vs the kernel.
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < Cex.size(); ++i) {
            const double d = Cgpu[i] - Cex[i];
            num += d * d;
            den += Cex[i] * Cex[i];
        }
        const double rel_fro = std::sqrt(num / den);
        const double r = pearson(Cgpu, Cex);
        const bool sane = rel_fro < 0.05 && r > 0.999;
        printf("  kernel vs exact f32 dequant: rel Frobenius=%.4g (<0.05)  pearson=%.6f (>0.999)  %s\n",
               rel_fro, r, sane ? "PASS" : "FAIL");
        ok &= sane;
    }

    if (bench) {
        const int tn = (M >= 2048) ? 4 : 2;
        std::vector<float> ms_v;
        const float med_f = median_ms([&] {
            rdna4_gemm_ml83_radiance(M, d_AT, d_as, d_blo, d_bhi, d_T, d_cs, d_C, N, K, 0);
        }, ms_v);
        const double tf_f = 2.0 * (double)M * (double)N * (double)K / (med_f * 1e-3) / 1e12;
        printf("  BENCH f32  M=%d N=%d K=%d (TN=%d): median %.3f ms, %.2f TFLOPS over 20 iters (min %.3f ms)\n",
               M, N, K, tn, med_f, tf_f, ms_v.front());
        const float med_b = median_ms([&] {
            rdna4_gemm_ml83_radiance_bf16(M, d_AT, d_as, d_blo, d_bhi, d_T, d_cs, d_Cb, N, K, 0);
        }, ms_v);
        const double tf_b = 2.0 * (double)M * (double)N * (double)K / (med_b * 1e-3) / 1e12;
        printf("  BENCH bf16 M=%d N=%d K=%d (TN=%d): median %.3f ms, %.2f TFLOPS over 20 iters (min %.3f ms)\n",
               M, N, K, tn, med_b, tf_b, ms_v.front());
        CK(hipGetLastError());
    }

    printf("  case result: %s\n", ok ? "PASS" : "FAIL");
    CK(hipFree(d_lo)); CK(hipFree(d_hi)); CK(hipFree(d_blo)); CK(hipFree(d_bhi));
    CK(hipFree(d_lut)); CK(hipFree(d_bs)); CK(hipFree(d_A)); CK(hipFree(d_as));
    CK(hipFree(d_cs)); CK(hipFree(d_T)); CK(hipFree(d_AT)); CK(hipFree(d_C)); CK(hipFree(d_Cb));
    CK(hipFree(d_Cref)); CK(hipFree(d_Wd));
    return ok;
}

int main() {
    hipDeviceProp_t prop;
    CK(hipGetDeviceProperties(&prop, 0));
    printf("device 0: %s (%s)\n", prop.name, prop.gcnArchName);
    if (!strstr(prop.name, "9070")) {
        fprintf(stderr, "ABORT: device 0 is '%s', expected an RX 9070 XT. Run with HIP_VISIBLE_DEVICES=1.\n", prop.name);
        return 2;
    }

    bool ok = true;
    ok &= run_case(520, 256, 512, true, false);
    ok &= run_case(1024, 5120, 5120, false, false);
    ok &= run_case(4096, 17408, 5120, false, true);
    ok &= run_case(4096, 5120, 17408, false, true);

    if (ok) {
        printf("\nML83 RADIANCE OK\n");
        return 0;
    }
    printf("\nML83 RADIANCE FAILED\n");
    return 1;
}
