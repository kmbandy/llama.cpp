// test-ml8-3-gpu-decode — ML8_3 decode graph on the HIP backend with HIP graphs enabled.
//
// GPU RULE: runs ONLY on the RX 9070 XT. Device 0 must be the 9070 (run with
// HIP_VISIBLE_DEVICES=1); the test aborts otherwise. Never run on the R9700.
//
// Graph (per M): x -> FP8_QUANT_ROT -> gate = ML8_MUL_MAT(Wg), up = ML8_MUL_MAT(Wu)
//                -> SWIGLU(gate, up) -> FP8_QUANT_ROT -> down = ML8_MUL_MAT(Wd).
// M in {1, 8, 16, 33, 64}; each graph is computed several times so capture + replay happens
// (WP_HIP_GRAPHS=1 is forced on unless the caller set it).
//
// Checks:
//   a) gate and up match the host reference (fp8 round-trip of x, CPU f32 matmul) and the
//      down output matches the chained host reference (fp8 round-trip of the SwiGLU output).
//   b) pair fusion fired exactly when expected (LLAMA_ML8_PAIR_GEMM graph fusion, ML8_4 gating:
//      MT_ML8_4_DECODE_V2_M64=1 and 16 < M <= 64): counted by ggml_backend_cuda_ml8_3_pair_fused_count().
//   c) pair outputs are BIT-IDENTICAL to the unfused single-node graphs (gate-only and up-only).
//   d) graph capture/replay counters advance for M <= 32 (the prefill-shaped M > 32 graphs run eager).
//   e) rot -> ML8_3 mul_mat (ML8_APPLY_ROTATION fused into the ML8_3 mul_mat) runs on GPU and matches
//      the CPU backend's graph of the same ops (8% of max|ref| tolerance: fp8 activation quantization).
//   f) rot+mm fusion fires for M > 1 (ggml_backend_cuda_ml8_3_rot_fused_count) and the fused output
//      equals the unfused rotate-then-mm output within 2e-3 * max|ref| + 1e-5 (M in {1,8,64,300}).
//
// Prints "ML83 GPU DECODE OK" and exits 0 on success.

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
// Host e4m3 helpers (same as test-ml8-3-gpu.cpp: line-for-line port of the device quantizer).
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

static float host_e4m3_to_f32(uint8_t b) {
    const int s = (b >> 7) & 1;
    const int e = (b >> 3) & 0xF;
    const int m = b & 0x7;
    if (e == 0xF && m == 0x7) return NAN;
    const float v = e == 0 ? std::ldexp((float) m / 8.0f, -6) : std::ldexp(1.0f + (float) m / 8.0f, e - 7);
    return s ? -v : v;
}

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
    std::vector<uint8_t> aos;
    std::vector<uint8_t> lut;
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
                b[4 + j] = (uint8_t) (rng.next() & 0xFF);
            }
        }
    }
    W.lut.resize((size_t) NG * 8);
    for (auto & v : W.lut) {
        const float mag = rng.uniform(0.05f, 1.0f);
        const float sgn = (rng.next() & 1) ? -1.0f : 1.0f;
        v = host_f32_to_e4m3(sgn * mag);
    }
    return W;
}

// Host dequant: out[n*K + k].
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

// Host activation quantization (per row, same rule as the device); returns the dequantized values.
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

// CPU backend f32 matmul: out[m*N + n] = sum_k Wf[n][k] * xq[m][k].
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

static void compare(const char * label, const std::vector<float> & got, const std::vector<float> & ref, float rel) {
    float maxd = 0.0f, maxr = 0.0f;
    size_t n_nan = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) { n_nan++; continue; }
        maxd = std::fmax(maxd, std::fabs(got[i] - ref[i]));
        maxr = std::fmax(maxr, std::fabs(ref[i]));
    }
    const float tol = rel * maxr + 1e-5f;
    const bool ok = n_nan == 0 && maxd <= tol;
    std::printf("  %-44s max|diff|=%.4e max|ref|=%.4e tol=%.4e %s\n", label, maxd, maxr, tol, ok ? "ok" : "FAIL");
    if (!ok) n_fail++;
}

static bool bit_equal(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// ---------------------------------------------------------------------------
// Model shape and weights.
// ---------------------------------------------------------------------------
static const int64_t HID = 256;   // K of gate/up, N of down
static const int64_t FF  = 512;   // N of gate/up, K of down

static weights_t Wg_h, Wu_h, Wd_h;
static std::vector<float> Wgf, Wuf, Wdf;

struct gpu_weights {
    ggml_context *    ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor * wg = nullptr, * cg = nullptr, * wu = nullptr, * cu = nullptr, * wd = nullptr, * cd = nullptr;
};

static bool make_gpu_weights(ggml_backend_t gpu, gpu_weights & g) {
    ggml_init_params ip = { 32 * ggml_tensor_overhead(), nullptr, true };
    g.ctx = ggml_init(ip);
    g.wg = ggml_new_tensor_2d(g.ctx, GGML_TYPE_ML8_3,   HID, FF);
    g.cg = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F8_E4M3, 8, HID / QK_ML8);
    g.wu = ggml_new_tensor_2d(g.ctx, GGML_TYPE_ML8_3,   HID, FF);
    g.cu = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F8_E4M3, 8, HID / QK_ML8);
    g.wd = ggml_new_tensor_2d(g.ctx, GGML_TYPE_ML8_3,   FF, HID);
    g.cd = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F8_E4M3, 8, FF / QK_ML8);
    g.buf = ggml_backend_alloc_ctx_tensors(g.ctx, gpu);
    if (!g.buf) return false;
    ggml_backend_tensor_set(g.wg, Wg_h.aos.data(), 0, Wg_h.aos.size());
    ggml_backend_tensor_set(g.cg, Wg_h.lut.data(), 0, Wg_h.lut.size());
    ggml_backend_tensor_set(g.wu, Wu_h.aos.data(), 0, Wu_h.aos.size());
    ggml_backend_tensor_set(g.cu, Wu_h.lut.data(), 0, Wu_h.lut.size());
    ggml_backend_tensor_set(g.wd, Wd_h.aos.data(), 0, Wd_h.aos.size());
    ggml_backend_tensor_set(g.cd, Wd_h.lut.data(), 0, Wd_h.lut.size());
    return true;
}

// ---------------------------------------------------------------------------
// Graphs.
// ---------------------------------------------------------------------------
struct gctx {
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor *         x   = nullptr;
    ggml_tensor *         out[3] = { nullptr, nullptr, nullptr };   // gate, up, y (chain) or [0] only
    ggml_cgraph *         gf  = nullptr;
};

static void free_gctx(gctx & c) {
    if (c.buf) ggml_backend_buffer_free(c.buf);
    if (c.ctx) ggml_free(c.ctx);
    c = gctx();
}

// Full chain: gate/up adjacent in graph order (LLAMA_ML8_PAIR_GEMM candidate), outputs marked.
static bool build_chain(ggml_backend_t gpu, const gpu_weights & g, int64_t M, gctx & c) {
    ggml_init_params ip = { 16 << 20, nullptr, true };
    c.ctx = ggml_init(ip);
    c.x = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, HID, M);
    ggml_tensor * xq   = ggml_fp8_quant_rot(c.ctx, c.x, nullptr, 0, 0, GGML_FP8_QUANT_ROT_KIND_NONE, 0);
    ggml_tensor * gate = ggml_ml8_mul_mat(c.ctx, g.wg, g.cg, xq);
    ggml_tensor * up   = ggml_ml8_mul_mat(c.ctx, g.wu, g.cu, xq);
    ggml_tensor * h    = ggml_swiglu_split(c.ctx, gate, up);
    ggml_tensor * hq   = ggml_fp8_quant_rot(c.ctx, h, nullptr, 0, 0, GGML_FP8_QUANT_ROT_KIND_NONE, 0);
    ggml_tensor * y    = ggml_ml8_mul_mat(c.ctx, g.wd, g.cd, hq);
    ggml_set_output(gate);
    ggml_set_output(up);
    ggml_set_output(y);
    c.out[0] = gate;
    c.out[1] = up;
    c.out[2] = y;
    c.gf = ggml_new_graph(c.ctx);
    ggml_build_forward_expand(c.gf, y);
    c.buf = ggml_backend_alloc_ctx_tensors(c.ctx, gpu);
    return c.buf != nullptr;
}

// Single node (gate or up) with its own graph: the unfused reference for the pair.
static bool build_single(ggml_backend_t gpu, const gpu_weights & g, int64_t M, bool up_side, gctx & c) {
    ggml_init_params ip = { 8 << 20, nullptr, true };
    c.ctx = ggml_init(ip);
    c.x = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, HID, M);
    ggml_tensor * xq = ggml_fp8_quant_rot(c.ctx, c.x, nullptr, 0, 0, GGML_FP8_QUANT_ROT_KIND_NONE, 0);
    ggml_tensor * o  = up_side ? ggml_ml8_mul_mat(c.ctx, g.wu, g.cu, xq) : ggml_ml8_mul_mat(c.ctx, g.wg, g.cg, xq);
    ggml_set_output(o);
    c.out[0] = o;
    c.gf = ggml_new_graph(c.ctx);
    ggml_build_forward_expand(c.gf, o);
    c.buf = ggml_backend_alloc_ctx_tensors(c.ctx, gpu);
    return c.buf != nullptr;
}

static std::vector<float> read_f32(const ggml_tensor * t) {
    std::vector<float> v((size_t) ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(float));
    return v;
}

// ---------------------------------------------------------------------------
// Chain check for one M: pair fusion, host reference, capture/replay, bitwise pair == single.
// ---------------------------------------------------------------------------
static void run_chain(ggml_backend_t gpu, const gpu_weights & g, int64_t M, int iters) {
    std::printf("\n# chain M=%lld (gate/up pair + swiglu + down, %d iterations)\n", (long long) M, iters);

    gctx A, B, C;
    if (!build_chain(gpu, g, M, A) || !build_single(gpu, g, M, false, B) || !build_single(gpu, g, M, true, C)) {
        std::printf("  [FAIL] graph allocation\n");
        n_fail++;
        free_gctx(A); free_gctx(B); free_gctx(C);
        return;
    }

    uint64_t cap0 = 0, rep0 = 0, fb0 = 0, cn0 = 0, lru0 = 0;
    ggml_backend_cuda_wp_graph_counts(gpu, &cap0, &rep0, &fb0, &cn0, &lru0);
    const int64_t pair0 = ggml_backend_cuda_ml8_3_pair_fused_count();

    const bool expect_pair = M > 16 && M <= 64;
    for (int it = 0; it < iters; ++it) {
        rng_t rng(1000 * (uint64_t) M + (uint64_t) it);
        std::vector<float> x((size_t) M * HID);
        for (auto & v : x) v = rng.uniform(-1.0f, 1.0f);
        ggml_backend_tensor_set(A.x, x.data(), 0, x.size() * sizeof(float));
        ggml_backend_tensor_set(B.x, x.data(), 0, x.size() * sizeof(float));
        ggml_backend_tensor_set(C.x, x.data(), 0, x.size() * sizeof(float));

        const ggml_status sa = ggml_backend_graph_compute(gpu, A.gf);
        const ggml_status sb = ggml_backend_graph_compute(gpu, B.gf);
        const ggml_status sc = ggml_backend_graph_compute(gpu, C.gf);
        if (sa != GGML_STATUS_SUCCESS || sb != GGML_STATUS_SUCCESS || sc != GGML_STATUS_SUCCESS) {
            std::printf("  [FAIL] graph status a=%d b=%d c=%d\n", (int) sa, (int) sb, (int) sc);
            n_fail++;
            break;
        }

        const std::vector<float> gate_g = read_f32(A.out[0]);
        const std::vector<float> up_g   = read_f32(A.out[1]);
        const std::vector<float> y_g    = read_f32(A.out[2]);

        if (it == 0) {
            // (a) host reference, computed once per M (values are deterministic across iterations).
            const std::vector<float> xq = act_fp8_roundtrip_host(x, M, HID);
            const std::vector<float> gate_r = cpu_ref_matmul(Wgf, xq, FF, HID, M);
            const std::vector<float> up_r   = cpu_ref_matmul(Wuf, xq, FF, HID, M);
            std::vector<float> h_r((size_t) M * FF);
            for (size_t i = 0; i < h_r.size(); ++i) {
                const float gv = gate_r[i];
                h_r[i] = (gv / (1.0f + std::exp(-gv))) * up_r[i];
            }
            const std::vector<float> hq = act_fp8_roundtrip_host(h_r, M, FF);
            const std::vector<float> y_r = cpu_ref_matmul(Wdf, hq, HID, FF, M);
            compare("gate vs host ref", gate_g, gate_r, 2e-3f);
            compare("up vs host ref", up_g, up_r, 2e-3f);
            compare("down(swiglu) vs host ref (fp8 h)", y_g, y_r, 2e-2f);
        }

        // (c) bit-exact: fused pair outputs == unfused single-node graphs, every iteration.
        const bool gate_eq = bit_equal(gate_g, read_f32(B.out[0]));
        const bool up_eq   = bit_equal(up_g, read_f32(C.out[0]));
        std::printf("  it=%d pair gate == single gate (bit-exact): %s, pair up == single up: %s\n",
                    it, gate_eq ? "yes" : "NO", up_eq ? "yes" : "NO");
        if (!gate_eq || !up_eq) n_fail++;
    }

    // (b) pair fusion fired: the launch is host code that runs once per EAGER compute and once per
    // CAPTURE. A captured graph replays the pair kernel without re-running the host fusion, so when
    // the graph is captured the count can be below `iters`. Expected: >= 1 when the pair applies,
    // and never more than one launch per iteration; exactly 0 when it does not apply.
    const int64_t fired = ggml_backend_cuda_ml8_3_pair_fused_count() - pair0;
    const bool pair_ok  = expect_pair ? (fired >= 1 && fired <= iters) : fired == 0;
    std::printf("  pair fused launches=%lld (M=%lld: pair %s, ML8_4 gating; replays reuse the captured launch) %s\n",
                (long long) fired, (long long) M, expect_pair ? "expected" : "not expected", pair_ok ? "ok" : "FAIL");
    if (!pair_ok) n_fail++;

    // (d) capture/replay counters.
    uint64_t cap1 = 0, rep1 = 0, fb1 = 0, cn1 = 0, lru1 = 0;
    ggml_backend_cuda_wp_graph_counts(gpu, &cap1, &rep1, &fb1, &cn1, &lru1);
    const uint64_t dcap = cap1 - cap0, drep = rep1 - rep0;
    std::printf("  graph captures=%llu replays=%llu fallbacks=%llu (deltas for this M)\n",
                (unsigned long long) dcap, (unsigned long long) drep, (unsigned long long) (fb1 - fb0));
    if (M <= 32) {
        const bool cap_ok = dcap >= 1 && drep >= 1;
        std::printf("  capture+replay for M<=32: %s\n", cap_ok ? "ok" : "FAIL");
        if (!cap_ok) n_fail++;
    }

    free_gctx(A); free_gctx(B); free_gctx(C);
}

// ---------------------------------------------------------------------------
// (e) rot -> ML8_3 mul_mat: GPU vs the CPU backend's graph of the same ops.
// ---------------------------------------------------------------------------
static void run_rot(ggml_backend_t gpu, const gpu_weights & g, int64_t M) {
    std::printf("\n# rot -> ML8_3 mul_mat, M=%lld (gate weights, Hadamard-16 Kronecker rotation)\n", (long long) M);
    const int64_t a = 16, b = HID / 16;
    std::vector<float> hA((size_t) a * a);
    for (int64_t i = 0; i < a; ++i) {
        for (int64_t j = 0; j < a; ++j) {
            hA[(size_t) i * a + j] = (__builtin_popcountll((uint64_t) (i & j)) & 1 ? -1.0f : 1.0f) / 4.0f;
        }
    }
    rng_t rng(777 + (uint64_t) M);
    std::vector<float> x((size_t) M * HID);
    for (auto & v : x) v = rng.uniform(-1.0f, 1.0f);

    // GPU graph.
    std::vector<float> y_gpu;
    {
        ggml_init_params ip = { 8 << 20, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * xi = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HID, M);
        ggml_tensor * ha = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, a, a);
        ggml_tensor * rot = ggml_ml8_apply_rotation(ctx, xi, ha, a, b);
        ggml_tensor * y   = ggml_ml8_mul_mat(ctx, g.wg, g.cg, rot);
        ggml_set_output(y);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        if (!buf) {
            std::printf("  [FAIL] rot graph allocation\n");
            n_fail++;
            ggml_free(ctx);
            return;
        }
        ggml_backend_tensor_set(xi, x.data(), 0, x.size() * sizeof(float));
        ggml_backend_tensor_set(ha, hA.data(), 0, hA.size() * sizeof(float));
        const ggml_status st = ggml_backend_graph_compute(gpu, gf);
        if (st != GGML_STATUS_SUCCESS) {
            std::printf("  [FAIL] rot graph status=%d\n", (int) st);
            n_fail++;
        } else {
            y_gpu = read_f32(y);
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // CPU graph of the same ops (ML8_3 native CPU path, f32 activations).
    std::vector<float> y_cpu((size_t) FF * M);
    {
        ggml_init_params ip = { 64 << 20, nullptr, false };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * xi = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HID, M);
        ggml_tensor * ha = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, a, a);
        ggml_tensor * wc = ggml_new_tensor_2d(ctx, GGML_TYPE_ML8_3,   HID, FF);
        ggml_tensor * cc = ggml_new_tensor_2d(ctx, GGML_TYPE_F8_E4M3, 8, HID / QK_ML8);
        std::memcpy(xi->data, x.data(), x.size() * sizeof(float));
        std::memcpy(ha->data, hA.data(), hA.size() * sizeof(float));
        std::memcpy(wc->data, Wg_h.aos.data(), Wg_h.aos.size());
        std::memcpy(cc->data, Wg_h.lut.data(), Wg_h.lut.size());
        ggml_tensor * rot = ggml_ml8_apply_rotation(ctx, xi, ha, a, b);
        ggml_tensor * y   = ggml_ml8_mul_mat(ctx, wc, cc, rot);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        ggml_graph_compute_with_ctx(ctx, gf, 4);
        std::memcpy(y_cpu.data(), y->data, y_cpu.size() * sizeof(float));
        ggml_free(ctx);
    }
    char label[80];
    std::snprintf(label, sizeof(label), "GPU rot+ML8_3 vs CPU graph M=%lld", (long long) M);
    compare(label, y_gpu, y_cpu, 8e-2f);
}

// ---------------------------------------------------------------------------
// (f) rot -> ML8_3 mul_mat fusion. The fused graph (ML8_APPLY_ROTATION folded into ML8_MUL_MAT by
// ggml_cuda_ml8_can_fuse_rot_mm) must match the unfused chain: standalone rotation read back to the
// host, then ML8_MUL_MAT on that plain F32 x (no rotation node, so it cannot fuse). Tolerance
// 2e-3 * max|ref| + 1e-5. The fusion counter must advance once per fused graph for M > 1; M == 1
// stays unfused by design (can_fuse keeps the M == 1 path unfused).
// ---------------------------------------------------------------------------
static void run_rot_fused(ggml_backend_t gpu, const gpu_weights & g, int64_t M) {
    std::printf("\n# rot+mm fusion, M=%lld (gate weights, Hadamard-16 Kronecker rotation)\n", (long long) M);
    const int64_t a = 16, b = HID / 16;
    std::vector<float> hA((size_t) a * a);
    for (int64_t i = 0; i < a; ++i) {
        for (int64_t j = 0; j < a; ++j) {
            hA[(size_t) i * a + j] = (__builtin_popcountll((uint64_t) (i & j)) & 1 ? -1.0f : 1.0f) / 4.0f;
        }
    }
    rng_t rng(4242 + (uint64_t) M);
    std::vector<float> x((size_t) M * HID);
    for (auto & v : x) v = rng.uniform(-1.0f, 1.0f);

    // Unfused step 1: standalone rotation (no ML8_MUL_MAT consumer), read back.
    std::vector<float> xr;
    {
        ggml_init_params ip = { 8 << 20, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * xi  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HID, M);
        ggml_tensor * ha  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, a, a);
        ggml_tensor * rot = ggml_ml8_apply_rotation(ctx, xi, ha, a, b);
        ggml_cgraph * gf  = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, rot);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        if (!buf) {
            std::printf("  [FAIL] rot-only graph allocation\n");
            n_fail++;
            ggml_free(ctx);
            return;
        }
        ggml_backend_tensor_set(xi, x.data(), 0, x.size() * sizeof(float));
        ggml_backend_tensor_set(ha, hA.data(), 0, hA.size() * sizeof(float));
        if (ggml_backend_graph_compute(gpu, gf) != GGML_STATUS_SUCCESS) {
            std::printf("  [FAIL] rot-only graph compute\n");
            n_fail++;
        } else {
            xr = read_f32(rot);
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    if (xr.empty()) return;

    // Unfused step 2: ML8_MUL_MAT on the rotated plain F32 x.
    std::vector<float> y_ref;
    {
        ggml_init_params ip = { 8 << 20, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * xi = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HID, M);
        ggml_tensor * y  = ggml_ml8_mul_mat(ctx, g.wg, g.cg, xi);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        if (!buf) {
            std::printf("  [FAIL] unfused mm graph allocation\n");
            n_fail++;
            ggml_free(ctx);
            return;
        }
        ggml_backend_tensor_set(xi, xr.data(), 0, xr.size() * sizeof(float));
        if (ggml_backend_graph_compute(gpu, gf) != GGML_STATUS_SUCCESS) {
            std::printf("  [FAIL] unfused mm graph compute\n");
            n_fail++;
        } else {
            y_ref = read_f32(y);
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    if (y_ref.empty()) return;

    // Fused graph: rot -> ML8_MUL_MAT. Count the fusion launches it makes.
    std::vector<float> y_fused;
    int64_t fired = -1;
    {
        ggml_init_params ip = { 8 << 20, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * xi  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HID, M);
        ggml_tensor * ha  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, a, a);
        ggml_tensor * rot = ggml_ml8_apply_rotation(ctx, xi, ha, a, b);
        ggml_tensor * y   = ggml_ml8_mul_mat(ctx, g.wg, g.cg, rot);
        ggml_cgraph * gf  = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        if (!buf) {
            std::printf("  [FAIL] fused graph allocation\n");
            n_fail++;
            ggml_free(ctx);
            return;
        }
        ggml_backend_tensor_set(xi, x.data(), 0, x.size() * sizeof(float));
        ggml_backend_tensor_set(ha, hA.data(), 0, hA.size() * sizeof(float));
        const int64_t before = ggml_backend_cuda_ml8_3_rot_fused_count();
        if (ggml_backend_graph_compute(gpu, gf) != GGML_STATUS_SUCCESS) {
            std::printf("  [FAIL] fused graph compute\n");
            n_fail++;
        } else {
            fired = ggml_backend_cuda_ml8_3_rot_fused_count() - before;
            y_fused = read_f32(y);
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    if (y_fused.empty()) return;

    // (a) fusion fires for M > 1 (exactly once per graph compute), never for M == 1.
    const int64_t expect = M > 1 ? 1 : 0;
    const bool fire_ok = fired == expect;
    std::printf("  %-44s fused launches=%lld expected=%lld %s\n", "ML8_3 rot->mm fusion fired",
                (long long) fired, (long long) expect, fire_ok ? "ok" : "FAIL");
    if (!fire_ok) n_fail++;

    // (b) fused output == unfused rotate-then-mm output.
    char label[96];
    std::snprintf(label, sizeof(label), "fused rot+ML8_3 vs unfused M=%lld", (long long) M);
    compare(label, y_fused, y_ref, 2e-3f);
}

int main() {
    // Forced on for this test unless the caller already chose: HIP graphs, and the ML8_4 m64 band
    // switch that gates the ML8_3 pair (production sets both). Must precede any ggml_cuda call.
    setenv("WP_HIP_GRAPHS", "1", 0);
    setenv("MT_ML8_4_DECODE_V2_M64", "1", 0);

    std::printf("# test-ml8-3-gpu-decode: ML8_3 decode graph, pair fusion, capture, rot guard (HIP)\n");
    std::printf("# WP_HIP_GRAPHS=%s MT_ML8_4_DECODE_V2_M64=%s LLAMA_ML8_PAIR_GEMM=%s\n",
                std::getenv("WP_HIP_GRAPHS") ? std::getenv("WP_HIP_GRAPHS") : "(unset)",
                std::getenv("MT_ML8_4_DECODE_V2_M64") ? std::getenv("MT_ML8_4_DECODE_V2_M64") : "(unset)",
                std::getenv("LLAMA_ML8_PAIR_GEMM") ? std::getenv("LLAMA_ML8_PAIR_GEMM") : "(unset)");

    ggml_backend_t gpu = ggml_backend_cuda_init(0);
    if (gpu == nullptr) {
        std::printf("ABORT: no HIP device 0 (run with HIP_VISIBLE_DEVICES=1)\n");
        return 2;
    }
    char desc[256] = {0};
    ggml_backend_cuda_get_device_description(0, desc, sizeof(desc));
    std::printf("# device 0: %s\n", desc);
    if (std::strstr(desc, "9070") == nullptr) {
        std::printf("ABORT: device 0 is '%s', not the RX 9070 XT. Run with HIP_VISIBLE_DEVICES=1.\n", desc);
        ggml_backend_free(gpu);
        return 2;
    }

    Wg_h = make_weights(FF, HID, 11);
    Wu_h = make_weights(FF, HID, 22);
    Wd_h = make_weights(HID, FF, 33);
    Wgf = dequant_host(Wg_h);
    Wuf = dequant_host(Wu_h);
    Wdf = dequant_host(Wd_h);

    gpu_weights g;
    if (!make_gpu_weights(gpu, g)) {
        std::printf("[FAIL] weight allocation\n");
        return 1;
    }

    const int iters = 4;
    for (int64_t M : {1, 8, 16, 33, 64}) {
        run_chain(gpu, g, M, iters);
    }
    run_rot(gpu, g, 8);
    run_rot(gpu, g, 33);
    for (int64_t M : {1, 8, 64, 300}) {
        run_rot_fused(gpu, g, M);
    }

    std::printf("\n# pair fused total (process): %lld\n", (long long) ggml_backend_cuda_ml8_3_pair_fused_count());
    std::printf("# rot fused total (process): %lld\n", (long long) ggml_backend_cuda_ml8_3_rot_fused_count());
    ggml_backend_buffer_free(g.buf);
    ggml_free(g.ctx);
    ggml_backend_free(gpu);

    if (n_fail == 0) {
        std::printf("ML83 GPU DECODE OK\n");
        return 0;
    }
    std::printf("ML83 GPU DECODE FAILED: %d check(s)\n", n_fail);
    return 1;
}
