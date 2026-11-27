// test-nvfp4-pf-bench.cpp -- timing and output hash for rdna4_gemm_nvfp4_radiance_moe_prefill (gfx1201).
//
// The entry is looked up by name through the HIP backend registry, as llama-inkling-fast.cpp does. It is not reached
// by test-nvfp4-radiance --perf (that goes through MUL_MAT_ID). Synthetic data, fixed seed. Shapes are the Inkling
// MoE prefill GEMMs: gu (gate_up, bcast activations) and dn (down, per-slot activations), n_as=128, n_used=8.
// Output per shape: "shape <gu|dn> T <T> us <us> tflops <tf> hash <fnv1a64 of dst>". Equal hash = bit-identical.
// Needs the GPU: built, not registered with ctest. Run by hand with HIP_VISIBLE_DEVICES selecting the R9700:
//   <build>/bin/test-nvfp4-pf-bench [--ntok T] [--iters I] [--shape gu|dn|both]
// RDNA4_NVFP4_PREFILL_CFG, RDNA4_NVFP4_PREFILL_HILO and RDNA4_NVFP4_PREFILL_F16 are read by the kernel itself.
// Accuracy: relrms / maxrel against a CPU fp64 reference on a fixed sample of 2000 output entries (flat, n), with
// ref = sum_k x[row(flat)][k] * e2m1(code) * e4m3(scale[k/16][n]) * G[n] * topk_w[flat] (x unquantized).
// relrms = sqrt(sum (y-ref)^2 / sum ref^2); maxrel = max |y-ref| / max |ref| over the sample.

#include "ggml.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-cuda/aiter-integration/rdna4_fp8_gemm/nvfp4_radiance_layout.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#define HCHECK(e) do { hipError_t _e = (e); if (_e != hipSuccess) { \
    std::fprintf(stderr, "HIP error '%s' at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); std::exit(1); } } while (0)

namespace {

constexpr int kNAs   = 128;
constexpr int kNUsed = 8;
constexpr int kMT    = 4;     // prefill workspace is sized for MT = 4
constexpr uint32_t kSeed = 1234;

using moe_fn = bool (*)(const float *, int64_t, int64_t, bool, const int *, int, int, int, const void *, int64_t,
                        const float *, float *, int, int, void *, size_t, hipStream_t);
using ws_fn  = size_t (*)(int, int, int, int, int, int);

struct shape_t {
    const char * name;
    int  N, K;
    bool bcast;
};

const shape_t kGU = { "gu", 2304, 2304, true  };
const shape_t kDN = { "dn", 2304, 1152, false };

// Blob: kNAs experts x nvfp4r_packed_bytes(N, K). W nibbles random; S bytes e4m3 in 0x20..0x4F (finite, nonzero
// exponent); G fp32 in [0.5, 1.5]. Padding stays zero.
std::vector<uint8_t> make_blob(const shape_t & s, size_t P, std::mt19937 & g) {
    const size_t off_s = nvfp4r_off_s(s.N, s.K);
    const size_t n_s   = (size_t) (s.K / 16) * s.N;
    const size_t off_g = nvfp4r_off_g(s.N, s.K);
    std::vector<uint8_t> blob(P * kNAs, 0);
    std::uniform_int_distribution<int>        sb(0x20, 0x4F);
    std::uniform_real_distribution<float>     gv(0.5f, 1.5f);
    for (int e = 0; e < kNAs; ++e) {
        uint8_t * b = blob.data() + (size_t) e * P;
        for (size_t i = 0; i < off_s; ++i) {
            b[i] = (uint8_t) g();
        }
        for (size_t i = 0; i < n_s; ++i) {
            b[off_s + i] = (uint8_t) sb(g);
        }
        for (int n = 0; n < s.N; ++n) {
            const float v = gv(g);
            std::memcpy(b + off_g + 4 * (size_t) n, &v, 4);
        }
    }
    return blob;
}

uint64_t fnv1a64(const void * p, size_t n) {
    const uint8_t * b = (const uint8_t *) p;
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ULL;
    }
    return h;
}

// CPU reference helpers (fp64). Codes and scales are decoded with the layout helpers, in the W order of the process
// (RDNA4_NVFP4_W16 read by nvfp4r_w16_env, as the kernels do).
double e2m1_val(unsigned code) {
    static const double mag[8] = { 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };
    const double v = mag[code & 7];
    return (code & 8) ? -v : v;
}

double e4m3_val(uint8_t b) {
    if ((b & 0x7F) == 0x7F) {
        return 0.0;   // NaN code: never produced by the repack (ggml decodes it as 0)
    }
    const int e = (b >> 3) & 0xF, m = b & 7;
    const double v = e == 0 ? (m / 8.0) * std::ldexp(1.0, -6) : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
    return (b & 0x80) ? -v : v;
}

// Reference for output entry (flat, n): b = expert blob base, xr = activation row of flat, tw = topk_w[flat].
double ref_entry(const shape_t & s, const uint8_t * b, const float * xr, int n, double tw) {
    const bool   w16   = nvfp4r_w16_env();
    const size_t off_s = nvfp4r_off_s(s.N, s.K), off_g = nvfp4r_off_g(s.N, s.K);
    float G = 0.0f;
    std::memcpy(&G, b + off_g + 4 * (size_t) n, 4);
    double acc = 0.0;
    for (int k = 0; k < s.K; ++k) {
        const int g = k / 16, kk = k % 16;
        uint32_t word = 0;
        const size_t wi = w16 ? nvfp4r_w16_word(s.K, n, g, kk) : nvfp4r_w_word(s.K, n, g, kk);
        std::memcpy(&word, b + 4 * wi, 4);
        const unsigned code = (word >> nvfp4r_w_shift(kk)) & 0xF;
        const size_t si = w16 ? nvfp4r_w16_s_index(s.K, g, n) : nvfp4r_s_index(s.N, g, n);
        acc += (double) xr[k] * e2m1_val(code) * e4m3_val(b[off_s + si]);
    }
    return acc * (double) G * tw;
}

bool resolve(moe_fn & moe, ws_fn & wsf) {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU &&
            std::strstr(ggml_backend_dev_description(d), "R9700") != nullptr) {
            dev = d;
            break;
        }
    }
    if (!dev) {
        std::fprintf(stderr, "no R9700 GPU device found\n");
        return false;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    moe = (moe_fn) ggml_backend_reg_get_proc_address(reg, "rdna4_gemm_nvfp4_radiance_moe_prefill");
    wsf = (ws_fn)  ggml_backend_reg_get_proc_address(reg, "rdna4_nvfp4_radiance_moe_ws_bytes");
    if (!moe || !wsf) {
        std::fprintf(stderr, "radiance prefill entry points not exported by the HIP backend\n");
        return false;
    }
    return true;
}

// Returns 0 on success.
int run_shape(const shape_t & s, int T, int iters, moe_fn moe, ws_fn wsf, std::mt19937 & g) {
    const size_t P = nvfp4r_packed_bytes(s.N, s.K);
    if (P == 0) {
        std::fprintf(stderr, "bad shape N=%d K=%d\n", s.N, s.K);
        return 1;
    }

    // host data
    std::vector<uint8_t> blob = make_blob(s, P, g);
    const size_t n_x = (size_t) (s.bcast ? T : T * kNUsed) * s.K;
    std::vector<float> x(n_x);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float & v : x) {
        v = nd(g);
    }
    std::vector<int> ids((size_t) T * kNUsed);
    std::vector<int> perm(kNAs);
    for (int t = 0; t < T; ++t) {
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), g);
        std::copy(perm.begin(), perm.begin() + kNUsed, ids.begin() + (size_t) t * kNUsed);
    }
    std::vector<float> topk((size_t) T * kNUsed);
    std::uniform_real_distribution<float> tw(0.05f, 0.3f);
    for (float & v : topk) {
        v = tw(g);
    }

    const size_t ws_bytes = wsf(kNAs, kNUsed, T, s.N, s.K, kMT);
    if (ws_bytes == 0) {
        std::fprintf(stderr, "workspace unsupported for T=%d N=%d K=%d\n", T, s.N, s.K);
        return 1;
    }
    const size_t n_dst = (size_t) T * kNUsed * s.N;

    // device buffers
    void *  d_blob = nullptr, * d_ws = nullptr;
    float * d_x = nullptr, * d_topk = nullptr, * d_dst = nullptr;
    int *   d_ids = nullptr;
    HCHECK(hipMalloc(&d_blob, blob.size()));
    HCHECK(hipMalloc(&d_ws, ws_bytes));
    HCHECK(hipMalloc(&d_x, n_x * sizeof(float)));
    HCHECK(hipMalloc(&d_ids, ids.size() * sizeof(int)));
    HCHECK(hipMalloc(&d_topk, topk.size() * sizeof(float)));
    HCHECK(hipMalloc(&d_dst, n_dst * sizeof(float)));
    HCHECK(hipMemcpy(d_blob, blob.data(), blob.size(), hipMemcpyHostToDevice));
    HCHECK(hipMemcpy(d_x, x.data(), n_x * sizeof(float), hipMemcpyHostToDevice));
    HCHECK(hipMemcpy(d_ids, ids.data(), ids.size() * sizeof(int), hipMemcpyHostToDevice));
    HCHECK(hipMemcpy(d_topk, topk.data(), topk.size() * sizeof(float), hipMemcpyHostToDevice));
    HCHECK(hipMemset(d_dst, 0, n_dst * sizeof(float)));

    // strides as in llama-inkling-fast.cpp: gate_up x rows are K floats (bcast per token); down x rows are per slot
    const int64_t nb1 = (int64_t) s.K * 4;
    const int64_t nb2 = s.bcast ? (int64_t) s.K * 4 : (int64_t) kNUsed * s.K * 4;

    auto call = [&]() -> bool {
        return moe(d_x, nb1, nb2, s.bcast, d_ids, kNAs, kNUsed, T, d_blob, (int64_t) P, d_topk, d_dst,
                   s.N, s.K, d_ws, ws_bytes, nullptr);
    };

    for (int w = 0; w < 2; ++w) {
        if (!call()) {
            std::fprintf(stderr, "kernel returned false (warm-up)\n");
            return 1;
        }
    }
    HCHECK(hipDeviceSynchronize());

    hipEvent_t e0, e1;
    HCHECK(hipEventCreate(&e0));
    HCHECK(hipEventCreate(&e1));
    HCHECK(hipEventRecord(e0, nullptr));
    for (int i = 0; i < iters; ++i) {
        if (!call()) {
            std::fprintf(stderr, "kernel returned false (iter %d)\n", i);
            return 1;
        }
    }
    HCHECK(hipEventRecord(e1, nullptr));
    HCHECK(hipEventSynchronize(e1));
    float ms = 0.0f;
    HCHECK(hipEventElapsedTime(&ms, e0, e1));
    HCHECK(hipEventDestroy(e0));
    HCHECK(hipEventDestroy(e1));

    std::vector<float> dst(n_dst);
    HCHECK(hipMemcpy(dst.data(), d_dst, n_dst * sizeof(float), hipMemcpyDeviceToHost));
    const uint64_t hash = fnv1a64(dst.data(), n_dst * sizeof(float));

    // Accuracy vs the fp64 reference on a fixed sample (separate RNG: the data above is unchanged).
    std::mt19937 rs(777);
    std::uniform_int_distribution<int> d_flat(0, T * kNUsed - 1), d_n(0, s.N - 1);
    double se = 0.0, sr = 0.0, max_err = 0.0, max_ref = 0.0;
    for (int i = 0; i < 2000; ++i) {
        const int flat = d_flat(rs), n = d_n(rs);
        const int e    = ids[(size_t) flat];
        const int row  = s.bcast ? flat / kNUsed : flat;
        const double ref = ref_entry(s, blob.data() + (size_t) e * P, x.data() + (size_t) row * s.K, n,
                                     (double) topk[(size_t) flat]);
        const double y   = dst[(size_t) flat * s.N + n];
        se += (y - ref) * (y - ref);
        sr += ref * ref;
        max_err = std::max(max_err, std::fabs(y - ref));
        max_ref = std::max(max_ref, std::fabs(ref));
    }
    const double relrms = sr > 0.0 ? std::sqrt(se / sr) : 0.0;
    const double maxrel = max_ref > 0.0 ? max_err / max_ref : 0.0;

    const double us     = (double) ms * 1000.0 / iters;
    const double flops  = 2.0 * T * kNUsed * (double) s.N * (double) s.K;
    const double tflops = flops / (us * 1e6);
    std::printf("shape %s T %d us %.1f tflops %.1f hash %016llx relrms %.3e maxrel %.3e\n", s.name, T, us, tflops,
                (unsigned long long) hash, relrms, maxrel);

    HCHECK(hipFree(d_blob));
    HCHECK(hipFree(d_ws));
    HCHECK(hipFree(d_x));
    HCHECK(hipFree(d_ids));
    HCHECK(hipFree(d_topk));
    HCHECK(hipFree(d_dst));
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    int         ntok  = 2048;
    int         iters = 20;
    std::string which = "both";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--ntok" && i + 1 < argc) {
            ntok = std::atoi(argv[++i]);
        } else if (a == "--iters" && i + 1 < argc) {
            iters = std::atoi(argv[++i]);
        } else if (a == "--shape" && i + 1 < argc) {
            which = argv[++i];
        } else {
            std::fprintf(stderr, "usage: %s [--ntok T] [--iters I] [--shape gu|dn|both]\n", argv[0]);
            return 1;
        }
    }
    if (ntok < 1 || iters < 1 || (which != "gu" && which != "dn" && which != "both")) {
        std::fprintf(stderr, "bad arguments\n");
        return 1;
    }

    moe_fn moe = nullptr;
    ws_fn  wsf = nullptr;
    if (!resolve(moe, wsf)) {
        return 1;
    }

    std::vector<shape_t> shapes;
    if (which == "gu" || which == "both") {
        shapes.push_back(kGU);
    }
    if (which == "dn" || which == "both") {
        shapes.push_back(kDN);
    }
    for (const shape_t & s : shapes) {
        std::mt19937 g(kSeed);   // fresh per shape: data does not depend on --shape
        if (run_shape(s, ntok, iters, moe, wsf, g) != 0) {
            return 1;
        }
    }
    return 0;
}
