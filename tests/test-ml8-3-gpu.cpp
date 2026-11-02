// test-ml8-3-gpu — ML8_3 HIP route: in-place repack, exact readback, GEMM vs CPU reference, VRAM.
//
// GPU RULE: runs ONLY on the RX 9070 XT. Device 0 must be the 9070 (run with
// HIP_VISIBLE_DEVICES=1); the test aborts otherwise. Never run on the R9700.
//
// Checks, per shape (N, K):
//   a) VRAM: free memory before/after allocating the ML8_3 weight buffer and uploading it.
//      The growth must be the weight bytes (+ centroid sidecar) only, i.e. no duplicate copy.
//   b) readback: ggml_backend_tensor_get returns the original AOS block bytes exactly.
//   c) GEMM, for M in {1,4,8,33,64,65,300,1024} and two activation paths:
//        f32 x   -> the decode/prefill route quantizes to e4m3 + per-row scale on device;
//        I8 x    -> ggml_fp8_quant_rot(G=0) output consumed directly.
//      Reference: host dequant of the weights (independent LUT decode) times the activations
//      after the SAME fp8 round trip (host port of the device quantizer), in a CPU f32 matmul.
//      Pass: max|gpu - ref| <= 2e-3 * max|ref| + 1e-5.
//   d) small shape only: the CPU backend's native ML8_3 GGML_OP_ML8_MUL_MAT agrees with the
//      same reference (checks the CPU path too).
//
// Prints "ML83 GPU OK" and exits 0 on success.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include "ggml-ml8.h"
#include "ggml-quants.h"
#include "ggml-common.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int n_fail = 0;

// ---------------------------------------------------------------------------
// Host e4m3 helpers. host_f32_to_e4m3 is a line-for-line port of the device quantizer
// (ml8.cu ml8_fp32_to_e4m3: round-to-nearest-even, saturate at +-448).
// ---------------------------------------------------------------------------
static uint8_t host_f32_to_e4m3(float xv) {
    uint32_t bits;
    std::memcpy(&bits, &xv, 4);
    const uint32_t sign  = (bits >> 31) & 1u;
    const uint32_t exp_b = (bits >> 23) & 0xFFu;
    const uint32_t mant  = bits & 0x7FFFFFu;
    if (exp_b == 0xFFu) return (uint8_t) ((sign << 7) | 0x7Fu);
    if (exp_b == 0)     return (uint8_t) (sign << 7);
    const int32_t e_un = (int32_t) exp_b - 127;
    if (e_un >= 9 || (e_un == 8 && mant >= 0x600000u)) {
        return (uint8_t) ((sign << 7) | (0xFu << 3) | 0x6u);
    }
    if (e_un >= -6) {
        const uint32_t e_e4m3 = (uint32_t) (e_un + 7);
        const uint32_t guard  = (mant >> 19) & 1u;
        const uint32_t sticky = (mant & ((1u << 19) - 1)) != 0 ? 1u : 0u;
        const uint32_t lsb    = (mant >> 20) & 1u;
        uint32_t       m      = (mant >> 20) & 0x7u;
        if (guard && (sticky || lsb)) m += 1;
        uint32_t e_out = e_e4m3;
        if (m == 8) {
            m = 0;
            e_out += 1;
            if (e_out > 15) return (uint8_t) ((sign << 7) | (0xFu << 3) | 0x6u);
        }
        if (e_out == 15 && m == 7) m = 6;
        return (uint8_t) ((sign << 7) | (e_out << 3) | m);
    }
    const int32_t shift = 23 - (e_un + 9);
    if (shift > 31) return (uint8_t) (sign << 7);
    const uint32_t implicit = (1u << 23) | mant;
    const uint32_t guard    = (implicit >> (shift - 1)) & 1u;
    const uint32_t sticky   = (implicit & ((1u << (shift - 1)) - 1)) != 0 ? 1u : 0u;
    uint32_t       m        = implicit >> shift;
    const uint32_t lsb      = m & 1u;
    if (guard && (sticky || lsb)) m += 1;
    if (m >= 8) return (uint8_t) ((sign << 7) | (1u << 3));
    return (uint8_t) ((sign << 7) | m);
}

// Independent OCP e4m3fn decode (bias 7, S.1111.111 = NaN).
static float host_e4m3_to_f32(uint8_t b) {
    const int s = (b >> 7) & 1;
    const int e = (b >> 3) & 0xF;
    const int m = b & 0x7;
    if (e == 0xF && m == 0x7) return NAN;
    const float v = e == 0 ? std::ldexp((float) m / 8.0f, -6) : std::ldexp(1.0f + (float) m / 8.0f, e - 7);
    return s ? -v : v;
}

// ---------------------------------------------------------------------------
// Deterministic data.
// ---------------------------------------------------------------------------
struct rng_t {
    uint64_t s;
    explicit rng_t(uint64_t seed) : s(seed) {}
    uint64_t next() {   // splitmix64
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * (float) ((next() >> 40) & 0xFFFFFF) / (float) 0x1000000;
    }
};

// ML8_3 AOS weights [N][K/64] (28-byte blocks) + F8_E4M3 centroid sidecar [K/64][8].
struct weights_t {
    int64_t N = 0, K = 0;
    std::vector<uint8_t> aos;   // N * (K/64) * sizeof(block_ml8_3)
    std::vector<uint8_t> lut;   // (K/64) * 8
};

static weights_t make_weights(int64_t N, int64_t K, uint64_t seed) {
    weights_t W;
    W.N = N;
    W.K = K;
    const int64_t NG = K / QK_ML8;
    rng_t rng(seed);
    W.aos.assign((size_t) N * NG * sizeof(block_ml8_3), 0);
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t g = 0; g < NG; ++g) {
            uint8_t * b = W.aos.data() + (size_t) (n * NG + g) * sizeof(block_ml8_3);
            const float scale = rng.uniform(0.05f, 0.5f);
            std::memcpy(b, &scale, 4);
            for (int j = 0; j < 24; ++j) {
                b[4 + j] = (uint8_t) (rng.next() & 0xFF);   // lo[16] then hi[8]
            }
        }
    }
    W.lut.resize((size_t) NG * 8);
    for (auto & v : W.lut) {
        const float mag = rng.uniform(0.05f, 1.0f);
        const float sgn = (rng.next() & 1) ? -1.0f : 1.0f;
        v = host_f32_to_e4m3(sgn * mag);   // normal-range e4m3, no NaN
    }
    return W;
}

// Host dequant of the ML8_3 weights: out[n*K + k] (ggml [K,N] layout, k fastest).
static std::vector<float> dequant_host(const weights_t & W) {
    const int64_t NG = W.K / QK_ML8;
    std::vector<float> out((size_t) W.N * W.K);
    for (int64_t n = 0; n < W.N; ++n) {
        for (int64_t g = 0; g < NG; ++g) {
            const uint8_t * p = W.aos.data() + (size_t) (n * NG + g) * sizeof(block_ml8_3);
            float scale;
            std::memcpy(&scale, p, 4);
            const uint8_t * lo = p + 4;
            const uint8_t * hi = p + 20;
            for (int e = 0; e < QK_ML8; ++e) {
                const int idx = ((lo[e >> 2] >> (2 * (e & 3))) & 3) | (((hi[e >> 3] >> (e & 7)) & 1) << 2);
                out[(size_t) n * W.K + g * QK_ML8 + e] = host_e4m3_to_f32(W.lut[(size_t) g * 8 + idx]) * scale;
            }
        }
    }
    return out;
}

// Host activation quantization, same rule as the device (per row: scale = max(absmax/448, 1e-12),
// q = e4m3(x / scale)). Returns the dequantized activations so the CPU matmul sees exactly what
// the device multiplies (e4m3 value * row scale).
static std::vector<float> act_fp8_roundtrip_host(const std::vector<float> & x, int64_t M, int64_t K) {
    std::vector<float> out((size_t) M * K);
    const float inv448 = 1.0f / 448.0f;
    for (int64_t m = 0; m < M; ++m) {
        const float * row = x.data() + (size_t) m * K;
        float absmax = 0.0f;
        for (int64_t k = 0; k < K; ++k) absmax = std::fmax(absmax, std::fabs(row[k]));
        const float scale = std::fmax(absmax * inv448, 1e-12f);
        const float inv   = 1.0f / scale;
        for (int64_t k = 0; k < K; ++k) {
            out[(size_t) m * K + k] = host_e4m3_to_f32(host_f32_to_e4m3(row[k] * inv)) * scale;
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Comparison.
// ---------------------------------------------------------------------------
// tol_rel: max-abs bound relative to max|ref|. The interim/decode routes read the LUT exactly
// (2e-3). The radiance route re-rounds each dequantized weight to e4m3 in its T table (up to
// 2^-4 relative per element), so it gets 4e-2; NMSE is printed so that bound can be checked.
static void compare(const char * label, const std::vector<float> & got, const std::vector<float> & ref,
                    float tol_rel = 2e-3f) {
    float maxd = 0.0f, maxr = 0.0f;
    double se = 0.0, sr = 0.0;
    size_t n_nan = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) { n_nan++; continue; }
        const double d = (double) got[i] - (double) ref[i];
        maxd = std::fmax(maxd, std::fabs((float) d));
        maxr = std::fmax(maxr, std::fabs(ref[i]));
        se += d * d;
        sr += (double) ref[i] * (double) ref[i];
    }
    const float tol = tol_rel * maxr + 1e-5f;
    const bool ok = n_nan == 0 && maxd <= tol;
    const double nmse = sr > 0.0 ? se / sr : 0.0;
    std::printf("  %-34s max|diff|=%.4e max|ref|=%.4e tol=%.4e nmse=%.2e %s\n", label, maxd, maxr, tol, nmse,
                ok ? "ok" : "FAIL");
    if (!ok) n_fail++;
}

// Int8 generic route reference (ml8_3_generic.cu, the ML8_4-style int8 path). Each K-group's 8-entry
// e4m3 table becomes an int8 table (round-half-even of v * 127/absmax) with scale absmax/127, the
// weight is that table value * the block scale. Same float rules as the device.
static std::vector<float> dequant_host_int8lut(const weights_t & W) {
    const int64_t NG = W.K / QK_ML8;
    std::vector<float> lut_val((size_t) NG * 8);   // int8 table value * its group scale
    for (int64_t g = 0; g < NG; ++g) {
        float v[8];
        float amx = 0.0f;
        for (int j = 0; j < 8; ++j) {
            v[j] = host_e4m3_to_f32(W.lut[(size_t) g * 8 + j]);
            amx = std::fmax(amx, std::fabs(v[j]));
        }
        const float d = amx / 127.0f;
        for (int j = 0; j < 8; ++j) {
            const float lq = amx == 0.0f ? 0.0f : std::nearbyint(v[j] * (127.0f / amx));
            lut_val[(size_t) g * 8 + j] = lq * d;
        }
    }
    std::vector<float> out((size_t) W.N * W.K);
    for (int64_t n = 0; n < W.N; ++n) {
        for (int64_t g = 0; g < NG; ++g) {
            const uint8_t * p = W.aos.data() + (size_t) (n * NG + g) * sizeof(block_ml8_3);
            float scale;
            std::memcpy(&scale, p, 4);
            const uint8_t * lo = p + 4;
            const uint8_t * hi = p + 20;
            for (int e = 0; e < QK_ML8; ++e) {
                const int idx = ((lo[e >> 2] >> (2 * (e & 3))) & 3) | (((hi[e >> 3] >> (e & 7)) & 1) << 2);
                out[(size_t) n * W.K + g * QK_ML8 + e] = lut_val[(size_t) g * 8 + idx] * scale;
            }
        }
    }
    return out;
}

// Int8 generic route activations: q8 per 32 values (scale absmax/127, q = rint(x * 127/absmax)).
// Returns the dequantized values q * scale, i.e. what the device multiplies.
static std::vector<float> act_q8_roundtrip_host(const std::vector<float> & x, int64_t M, int64_t K) {
    std::vector<float> out((size_t) M * K);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t b = 0; b < K; b += 32) {
            const float * v = x.data() + (size_t) m * K + b;
            float amx = 0.0f;
            for (int j = 0; j < 32; ++j) amx = std::fmax(amx, std::fabs(v[j]));
            const float d  = amx / 127.0f;
            const float id = amx == 0.0f ? 0.0f : 127.0f / amx;
            for (int j = 0; j < 32; ++j) {
                out[(size_t) m * K + b + j] = std::nearbyint(v[j] * id) * d;
            }
        }
    }
    return out;
}

// CPU f32 reference: y[m*N + n] = sum_k Wf[n][k] * xq[m][k]  (ggml_mul_mat on the CPU backend).
static std::vector<float> cpu_ref_matmul(const std::vector<float> & Wf, const std::vector<float> & xq,
                                         int64_t N, int64_t K, int64_t M) {
    const size_t bytes = (size_t) N * K * 4 + (size_t) M * K * 4 + (size_t) N * M * 4 + (size_t) (1 << 20);
    ggml_init_params ip = { bytes, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    std::memcpy(w->data, Wf.data(), Wf.size() * 4);
    std::memcpy(x->data, xq.data(), xq.size() * 4);
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_graph_compute_with_ctx(ctx, gf, 8);
    std::vector<float> out((size_t) N * M);
    std::memcpy(out.data(), y->data, out.size() * 4);
    ggml_free(ctx);
    return out;
}

// ---------------------------------------------------------------------------
// One shape: VRAM + readback + GPU GEMM for every M and both activation paths.
// ---------------------------------------------------------------------------
static void run_shape(ggml_backend_t gpu, ggml_backend_dev_t dev, int64_t N, int64_t K,
                      const std::vector<int64_t> & Ms, uint64_t seed) {
    std::printf("\n# shape N=%lld K=%lld\n", (long long) N, (long long) K);
    const weights_t W = make_weights(N, K, seed);
    const int64_t NG = K / QK_ML8;

    // (a) + (b): weight buffer, VRAM accounting, exact readback.
    size_t f0 = 0, f1 = 0, f2 = 0, tot = 0;
    ggml_backend_dev_memory(dev, &f0, &tot);
    ggml_backend_buffer_t bw = nullptr;
    ggml_tensor * w_g = nullptr;
    ggml_tensor * cen_g = nullptr;
    // ctx_w lives until the end of run_shape: w_g / cen_g are used by the GEMM section below.
    ggml_init_params ip_w = { 16 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_w = ggml_init(ip_w);
    w_g   = ggml_new_tensor_2d(ctx_w, GGML_TYPE_ML8_3,   K, N);
    cen_g = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F8_E4M3, 8, NG);
    bw = ggml_backend_alloc_ctx_tensors(ctx_w, gpu);
    if (!bw) { std::printf("  [FAIL] weight alloc\n"); n_fail++; ggml_free(ctx_w); return; }
    ggml_backend_dev_memory(dev, &f1, &tot);
    ggml_backend_tensor_set(w_g, W.aos.data(), 0, W.aos.size());
    ggml_backend_tensor_set(cen_g, W.lut.data(), 0, W.lut.size());
    ggml_backend_dev_memory(dev, &f2, &tot);
    {
        const int64_t wbytes  = (int64_t) ggml_nbytes(w_g) + (int64_t) ggml_nbytes(cen_g);
        const int64_t grew    = (int64_t) f0 - (int64_t) f2;   // free before - free after
        const int64_t buf_sz  = (int64_t) ggml_backend_buffer_get_size(bw);
        std::printf("  VRAM free before=%zu after_alloc=%zu after_upload=%zu (MiB %.2f -> %.2f -> %.2f)\n",
                    f0, f1, f2, f0 / 1048576.0, f1 / 1048576.0, f2 / 1048576.0);
        std::printf("  weight bytes (w+cent)=%lld buffer=%lld VRAM grew=%lld (%.3f x weight bytes)\n",
                    (long long) wbytes, (long long) buf_sz, (long long) grew, (double) grew / (double) wbytes);
        // The buffer must be exactly the on-disk footprint (+ allocator alignment), and VRAM may grow by
        // about that much: 5% + 8 MiB slack for driver allocation granularity and concurrent allocations
        // by other processes on the shared GPU. A duplicate weight copy would roughly double the growth.
        const bool vram_ok = buf_sz <= wbytes + 4096 && grew <= wbytes + wbytes / 20 + (8 << 20);
        std::printf("  VRAM check (no duplicate weight copy): %s\n", vram_ok ? "ok" : "FAIL");
        if (!vram_ok) n_fail++;

        std::vector<uint8_t> back(W.aos.size());
        ggml_backend_tensor_get(w_g, back.data(), 0, back.size());
        const bool rb_ok = std::memcmp(back.data(), W.aos.data(), back.size()) == 0;
        std::printf("  readback of ML8_3 weight == original AOS bytes: %s\n", rb_ok ? "ok" : "FAIL");
        if (!rb_ok) n_fail++;
    }

    // Host references.
    const std::vector<float> Wf = dequant_host(W);
    // The generic route (MT_ML8_3_FORCE_GENERIC=1, or a non-gfx1201 device) runs the int8 path:
    // its reference applies the int8 codebook and the q8 activation quantization.
    const bool force_generic = std::getenv("MT_ML8_3_FORCE_GENERIC") != nullptr &&
                               std::atoi(std::getenv("MT_ML8_3_FORCE_GENERIC")) != 0;
    const std::vector<float> Wg = force_generic ? dequant_host_int8lut(W) : Wf;
    // MT_ML8_3_GENERIC_CUBLAS=1: the generic route keeps the fp32 (dequant + f16 cuBLAS) path for M > 8.
    const bool generic_cublas = std::getenv("MT_ML8_3_GENERIC_CUBLAS") != nullptr &&
                                std::atoi(std::getenv("MT_ML8_3_GENERIC_CUBLAS")) != 0;

    // Native CPU ML8_3 path (small shape only; the f32 reference below is the one used for GPU).
    if ((int64_t) N * K <= (1 << 20)) {
        ggml_init_params ip = { 64 << 20, nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * wc   = ggml_new_tensor_2d(ctx, GGML_TYPE_ML8_3,   K, N);
        ggml_tensor * cc   = ggml_new_tensor_2d(ctx, GGML_TYPE_F8_E4M3, 8, NG);
        ggml_tensor * xc   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,     K, Ms[1]);
        std::memcpy(wc->data, W.aos.data(), W.aos.size());
        std::memcpy(cc->data, W.lut.data(), W.lut.size());
        rng_t rng(seed ^ 0x5151);
        for (int64_t i = 0; i < K * Ms[1]; ++i) ((float *) xc->data)[i] = rng.uniform(-1.0f, 1.0f);
        ggml_tensor * yc = ggml_ml8_mul_mat(ctx, wc, cc, xc);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, yc);
        ggml_graph_compute_with_ctx(ctx, gf, 4);
        // The CPU native path uses un-quantized fp32 activations (no fp8 round trip), so it is
        // compared against the plain f32 reference.
        std::vector<float> xv((const float *) xc->data, (const float *) xc->data + K * Ms[1]);
        const std::vector<float> ref_nq = cpu_ref_matmul(Wf, xv, N, K, Ms[1]);
        std::vector<float> cpu_out((const float *) yc->data, (const float *) yc->data + N * Ms[1]);
        char label[64];
        std::snprintf(label, sizeof(label), "CPU ml8-3 graph M=%lld", (long long) Ms[1]);
        compare(label, cpu_out, ref_nq);
        ggml_free(ctx);
    }

    // (c): GPU GEMM.
    for (int64_t M : Ms) {
        rng_t rng(seed * 131 + (uint64_t) M);
        std::vector<float> x((size_t) M * K);
        for (auto & v : x) v = rng.uniform(-1.0f, 1.0f);
        // Reference per activation path (mode 0 = f32 x, mode 1 = I8 x = fp8 round trip of x).
        // gfx1201 route: e4m3 activations against the exact LUT dequant. Generic (int8) route:
        // q8 of the f32 activations (mode 0) or of the fp8 round trip (mode 1), against the int8-LUT dequant.
        const std::vector<float> xq = act_fp8_roundtrip_host(x, M, K);
        // Generic route, every M (int8 GEMV for M <= 8, int8 mmq for M > 8): q8 activations, int8 LUT;
        // its mode-1 reference is rebuilt from the I8 bytes the device consumed (see below). Generic
        // with MT_ML8_3_GENERIC_CUBLAS=1 (M > 8) and the gfx1201 route use the exact-LUT dequant
        // (fp32 / f16 cuBLAS), as before.
        const bool q8_route = force_generic && (M <= 8 || !generic_cublas);
        const std::vector<float> ref_fp8 = cpu_ref_matmul(Wf, xq, N, K, M);
        std::vector<float> ref_f32x = ref_fp8;
        if (q8_route) {
            ref_f32x = cpu_ref_matmul(Wg, act_q8_roundtrip_host(x, M, K), N, K, M);
        } else if (force_generic) {
            ref_f32x = cpu_ref_matmul(Wf, x, N, K, M);
        }

        for (int mode = 0; mode < 2; ++mode) {
            char label[96];
            std::snprintf(label, sizeof(label), "M=%lld %s", (long long) M, mode == 0 ? "f32 x" : "I8 pre-quant x");
            ggml_init_params ip = { 4 << 20, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * x_g = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
            ggml_tensor * x_in = x_g;
            if (mode == 1) {
                x_in = ggml_fp8_quant_rot(ctx, x_g, nullptr, 0, 0, GGML_FP8_QUANT_ROT_KIND_NONE, 0);
            }
            ggml_tensor * y_g = ggml_ml8_mul_mat(ctx, w_g, cen_g, x_in);
            ggml_backend_buffer_t bg = ggml_backend_alloc_ctx_tensors(ctx, gpu);
            if (!bg) { std::printf("  [FAIL] %s: activation alloc\n", label); n_fail++; ggml_free(ctx); continue; }
            ggml_backend_tensor_set(x_g, x.data(), 0, x.size() * sizeof(float));
            if (!ggml_backend_supports_op(gpu, y_g)) {
                std::printf("  [FAIL] %s: backend does not support ML8_MUL_MAT\n", label);
                n_fail++;
            } else {
                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, y_g);
                const ggml_status st = ggml_backend_graph_compute(gpu, gf);
                if (st != GGML_STATUS_SUCCESS) {
                    std::printf("  [FAIL] %s: graph status=%d\n", label, (int) st);
                    n_fail++;
                } else {
                    std::vector<float> out((size_t) N * M);
                    ggml_backend_tensor_get(y_g, out.data(), 0, out.size() * sizeof(float));
                    // Radiance route (MT_ML8_4_PREFILL_RADIANCE != 0, M above the decode band, K%128==0).
                    static const bool radiance_on = [] {
                        const char * e = std::getenv("MT_ML8_4_PREFILL_RADIANCE");
                        return e != nullptr && std::atoi(e) != 0;
                    }();
                    const bool radiance_shape = radiance_on && M > 32 && K % 128 == 0;
                    std::vector<float> ref_now = mode == 0 ? ref_f32x : ref_fp8;
                    if (q8_route && mode == 1) {
                        // The generic route q8-quantizes the fp8 values it reads. The host fp8 quantizer
                        // can differ from the device on e4m3 rounding ties (a flipped byte moves one q8
                        // step), so the reference uses the I8 bytes the device actually consumed.
                        std::vector<uint8_t> xb((size_t) (K + 4) * M);
                        ggml_backend_tensor_get(x_in, xb.data(), 0, xb.size());
                        const float * scv = (const float *) (xb.data() + (size_t) M * K);
                        std::vector<float> xdev((size_t) M * K);
                        for (int64_t m = 0; m < M; ++m) {
                            for (int64_t k = 0; k < K; ++k) {
                                xdev[(size_t) m * K + k] = host_e4m3_to_f32(xb[(size_t) m * K + k]) * scv[m];
                            }
                        }
                        ref_now = cpu_ref_matmul(Wg, act_q8_roundtrip_host(xdev, M, K), N, K, M);
                    }
                    compare(label, out, ref_now, radiance_shape ? 4e-2f : 2e-3f);
                    if (mode == 1) {
                        // Diagnostic (reported, not gated): the fp8_quant_rot G=0 bytes and per-row scales
                        // the GEMM consumed vs the host quantizer. Rows with a scale mismatch point at the
                        // activation producer; byte mismatches alone are e4m3 rounding ties.
                        std::vector<uint8_t> xi((size_t) (K + 4) * M);
                        ggml_backend_tensor_get(x_in, xi.data(), 0, xi.size());
                        const float * sc = (const float *) (xi.data() + (size_t) M * K);
                        size_t bad_scale_rows = 0, bad_bytes = 0;
                        int64_t first_bad_row = -1;
                        for (int64_t m = 0; m < M; ++m) {
                            const float * row = x.data() + (size_t) m * K;
                            float absmax = 0.0f;
                            for (int64_t k = 0; k < K; ++k) absmax = std::fmax(absmax, std::fabs(row[k]));
                            const float scale = std::fmax(absmax * (1.0f / 448.0f), 1e-12f);
                            const float inv   = 1.0f / scale;
                            bool row_bad = std::fabs(sc[m] - scale) > 1e-6f * scale;
                            for (int64_t k = 0; k < K; ++k) {
                                if (xi[(size_t) m * K + k] != host_f32_to_e4m3(row[k] * inv)) {
                                    bad_bytes++;
                                    row_bad = true;
                                }
                            }
                            if (row_bad && first_bad_row < 0) first_bad_row = m;
                            if (row_bad) bad_scale_rows++;
                        }
                        std::printf("    [diag] I8 x vs host quant: rows with mismatch=%zu/%lld bytes mismatched=%zu first_bad_row=%lld\n",
                                    bad_scale_rows, (long long) M, bad_bytes, (long long) first_bad_row);
                    }
                }
            }
            ggml_backend_buffer_free(bg);
            ggml_free(ctx);
        }
    }

    ggml_backend_buffer_free(bw);
    ggml_free(ctx_w);
}

int main() {
    std::printf("# test-ml8-3-gpu: ml8-3 HIP route (in-place repack, decode/prefill GEMM)\n");

    ggml_backend_t gpu = ggml_backend_cuda_init(0);
    if (gpu == nullptr) {
        std::printf("ABORT: no HIP device 0 (run with HIP_VISIBLE_DEVICES=1)\n");
        return 2;
    }
    char desc[256] = {0};
    ggml_backend_cuda_get_device_description(0, desc, sizeof(desc));
    std::printf("device 0: %s\n", desc);
    if (std::string(desc).find("9070") == std::string::npos) {
        std::printf("ABORT: device 0 is '%s', not the RX 9070 XT. Run with HIP_VISIBLE_DEVICES=1.\n", desc);
        ggml_backend_free(gpu);
        return 2;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(gpu);

    const std::vector<int64_t> Ms = {1, 4, 8, 33, 64, 65, 300, 1024};
    const std::vector<std::pair<int64_t, int64_t>> shapes = {
        {1024, 256}, {5120, 5120}, {17408, 5120}, {5120, 17408},
    };
    uint64_t seed = 1;
    for (const auto & s : shapes) {
        run_shape(gpu, dev, s.first, s.second, Ms, seed++);
    }

    ggml_backend_free(gpu);
    if (n_fail != 0) {
        std::printf("\nML83 GPU FAILED: %d check(s) failed\n", n_fail);
        return 1;
    }
    std::printf("\nML83 GPU OK\n");
    return 0;
}
