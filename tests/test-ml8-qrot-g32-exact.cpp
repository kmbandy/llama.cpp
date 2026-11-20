// Bit-exactness of the fused G=32 GGML_OP_FP8_QUANT_ROT decode kernel
// (fp8_quant_rot_g32_rows_kernel, ggml-cuda/ml8.cu) against the multi-launch chain
// (memcpy + mt_turbo_fp8_fwht + [ml8_h_a_left_multiply_kernel] + fp8_quant_pack32_kernel).
// Both paths are selected in-process via ggml_cuda_ml8_qrot_g32_fused_set(0 | 1) and the
// output bytes are compared with memcmp. HIP/CUDA backend only, no model needed.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-ml8.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

// Defined in ggml/src/ggml-cuda/ml8.cu. 0 = chain, 1 = fused, -1 = follow MT_ML8_QROT_G32_FUSED.
void ggml_cuda_ml8_qrot_g32_fused_set(int enable);
// MT_ML8_QROT_PROLOGUE_EXT producers folded into the G=32 quant prologue (0 = off, 1 = on, -1 = env).
void ggml_cuda_ml8_qrot_prologue_ext_set(int enable);
int64_t ggml_cuda_ml8_qrot_prologue_ext_count();

// Producer chains for the EXT prologues. Each case is producer -> FP8_QUANT_ROT (G=32), run once with the
// producer as its own launches (chain: prologue_ext and fused both off) and once folded (fused: both on, and the
// fold counter must move by exactly one). Bytes must match.
enum prologue_case_mode {
    PRO_CASE_SILU_VIEW = 0,   // silu(view of a row-strided f32 tensor)  -- the hc gate: silu(w_down rows)
    PRO_CASE_MUL       = 1,   // x * g                                     -- attention output gate product
    PRO_CASE_MUL_SIGMOID = 2, // x * sigmoid(g)                            -- SIGMOID -> MUL
};

static std::vector<uint8_t> run_qrot(
        ggml_backend_t backend, int M, int K, int a_dim, int b_dim, int kind,
        const std::vector<float> & x_host, const std::vector<float> & ha_host, bool * ok) {
    *ok = false;
    std::vector<uint8_t> out;

    ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 8 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        fprintf(stderr, "ggml_init failed\n");
        return out;
    }

    ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_tensor * ha = kind == GGML_FP8_QUANT_ROT_KIND_KRONECKER ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, a_dim, a_dim) : nullptr;
    ggml_tensor * y  = ggml_fp8_quant_rot(ctx, x, ha, a_dim, b_dim, kind, 32);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        fprintf(stderr, "ggml_backend_alloc_ctx_tensors failed\n");
        ggml_free(ctx);
        return out;
    }

    ggml_backend_tensor_set(x, x_host.data(), 0, ggml_nbytes(x));
    if (ha) {
        ggml_backend_tensor_set(ha, ha_host.data(), 0, ggml_nbytes(ha));
    }

    const ggml_status st = ggml_backend_graph_compute(backend, gf);
    if (st != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "graph compute failed: status %d\n", (int) st);
    } else {
        out.resize(ggml_nbytes(y));
        ggml_backend_tensor_get(y, out.data(), 0, out.size());
        *ok = true;
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

// Builds producer -> FP8_QUANT_ROT (G=32) and returns the quant bytes. x_host is [M, x_stride] row-major (x_stride > K only
// for PRO_CASE_SILU_VIEW, where the producer reads a K-wide view of each row). *fold_moved reports whether the EXT
// fold counter advanced during this run.
static std::vector<uint8_t> run_prologue(
        ggml_backend_t backend, int mode, int M, int K, int x_stride, int a_dim, int b_dim, int kind,
        const std::vector<float> & x_host, const std::vector<float> & g_host, const std::vector<float> & ha_host,
        bool * ok, bool * fold_moved) {
    *ok = false;
    *fold_moved = false;
    std::vector<uint8_t> out;

    ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 16 + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        fprintf(stderr, "ggml_init failed\n");
        return out;
    }

    ggml_tensor * xb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, x_stride, M);
    ggml_tensor * a  = mode == PRO_CASE_SILU_VIEW ? ggml_view_2d(ctx, xb, K, M, xb->nb[1], 0) : xb;
    ggml_tensor * g  = mode == PRO_CASE_SILU_VIEW ? nullptr : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_tensor * ha = kind == GGML_FP8_QUANT_ROT_KIND_KRONECKER ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, a_dim, a_dim) : nullptr;

    ggml_tensor * p = nullptr;
    if (mode == PRO_CASE_SILU_VIEW) {
        p = ggml_silu(ctx, a);
    } else if (mode == PRO_CASE_MUL) {
        p = ggml_mul(ctx, a, g);
    } else {
        p = ggml_mul(ctx, a, ggml_sigmoid(ctx, g));
    }
    ggml_tensor * y = ggml_fp8_quant_rot(ctx, p, ha, a_dim, b_dim, kind, 32);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        fprintf(stderr, "ggml_backend_alloc_ctx_tensors failed\n");
        ggml_free(ctx);
        return out;
    }

    ggml_backend_tensor_set(xb, x_host.data(), 0, ggml_nbytes(xb));
    if (g) {
        ggml_backend_tensor_set(g, g_host.data(), 0, ggml_nbytes(g));
    }
    if (ha) {
        ggml_backend_tensor_set(ha, ha_host.data(), 0, ggml_nbytes(ha));
    }

    const int64_t before = ggml_cuda_ml8_qrot_prologue_ext_count();
    const ggml_status st = ggml_backend_graph_compute(backend, gf);
    *fold_moved = ggml_cuda_ml8_qrot_prologue_ext_count() != before;
    if (st != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "graph compute failed: status %d\n", (int) st);
    } else {
        out.resize(ggml_nbytes(y));
        ggml_backend_tensor_get(y, out.data(), 0, out.size());
        *ok = true;
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

// Prologue cases over the same M/K/b_dim/kind grid as the plain G=32 cases. Returns the number of failing cases.
static int run_prologue_cases(ggml_backend_t backend, int * cases_out, int * errors_out) {
    const int Ms[] = { 1, 6, 18, 32 };
    const int Ks[] = { 320, 640, 2560, 6144, 10240 };
    std::mt19937 rng(20260702u);
    std::uniform_real_distribution<float> uni(-4.0f, 4.0f);

    int cases = 0, mismatches = 0, errors = 0;
    for (int mode : { (int) PRO_CASE_SILU_VIEW, (int) PRO_CASE_MUL, (int) PRO_CASE_MUL_SIGMOID }) {
        for (int M : Ms) {
            for (int K : Ks) {
                if (K % 32 != 0) {
                    continue;
                }
                for (int b_dim = 16; b_dim <= 1024; b_dim <<= 1) {
                    if (K % b_dim != 0) {
                        continue;
                    }
                    const int a_dim = K / b_dim;
                    for (int kind : { (int) GGML_FP8_QUANT_ROT_KIND_KRONECKER, (int) GGML_FP8_QUANT_ROT_KIND_BLOCK_HADAMARD }) {
                        if (kind == GGML_FP8_QUANT_ROT_KIND_KRONECKER && (a_dim < 2 || a_dim > 16)) {
                            continue;
                        }
                        const int x_stride = mode == PRO_CASE_SILU_VIEW ? K + 8 : K;  // view: 8 pad floats per row
                        std::vector<float> x((size_t) M * x_stride);
                        for (auto & v : x) {
                            v = uni(rng);
                        }
                        for (int i = 0; i < K; i++) {   // row 0 of the operand all zero: amax == 0 clamp path
                            x[i] = 0.0f;
                        }
                        if (M > 1) {                    // e4m3 saturation
                            x[(size_t) x_stride + K / 2] = 1000.0f;
                        }
                        std::vector<float> g((size_t) M * K);
                        for (auto & v : g) {
                            v = uni(rng);
                        }
                        std::vector<float> ha((size_t) a_dim * a_dim);
                        for (auto & v : ha) {
                            v = uni(rng) / (float) a_dim;
                        }

                        bool ok_chain = false, ok_fused = false, moved_chain = false, moved_fused = false;
                        ggml_cuda_ml8_qrot_g32_fused_set(0);
                        ggml_cuda_ml8_qrot_prologue_ext_set(0);
                        std::vector<uint8_t> ref = run_prologue(backend, mode, M, K, x_stride, a_dim, b_dim, kind, x, g, ha,
                                                                &ok_chain, &moved_chain);
                        ggml_cuda_ml8_qrot_g32_fused_set(1);
                        ggml_cuda_ml8_qrot_prologue_ext_set(1);
                        std::vector<uint8_t> got = run_prologue(backend, mode, M, K, x_stride, a_dim, b_dim, kind, x, g, ha,
                                                                &ok_fused, &moved_fused);
                        ggml_cuda_ml8_qrot_g32_fused_set(-1);
                        ggml_cuda_ml8_qrot_prologue_ext_set(-1);

                        cases++;
                        if (!ok_chain || !ok_fused) {
                            errors++;
                            fprintf(stderr, "FAIL (run error) prologue mode=%d M=%d K=%d a=%d b=%d kind=%d\n",
                                    mode, M, K, a_dim, b_dim, kind);
                            continue;
                        }
                        if (moved_chain || !moved_fused) {
                            errors++;
                            fprintf(stderr, "FAIL (fold %s) prologue mode=%d M=%d K=%d a=%d b=%d kind=%d\n",
                                    moved_chain ? "fired in chain run" : "did not fire in fused run",
                                    mode, M, K, a_dim, b_dim, kind);
                            continue;
                        }
                        if (ref.size() != got.size() || std::memcmp(ref.data(), got.data(), ref.size()) != 0) {
                            fprintf(stderr, "FAIL prologue mode=%d M=%d K=%d a=%d b=%d kind=%d: bytes differ (sizes %zu/%zu)\n",
                                    mode, M, K, a_dim, b_dim, kind, ref.size(), got.size());
                            mismatches++;
                        }
                    }
                }
            }
        }
    }
    *cases_out = cases;
    *errors_out = errors;
    return mismatches;
}

int main() {
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        fprintf(stderr, "ggml_backend_cuda_init(0) failed\n");
        return 1;
    }

    const int Ms[] = { 1, 6, 18, 32 };
    const int Ks[] = { 320, 640, 2560, 6144, 10240 };

    std::mt19937 rng(20260617u);
    std::uniform_real_distribution<float> uni(-4.0f, 4.0f);

    int cases = 0, mismatches_total = 0, errors = 0;

    for (int M : Ms) {
        for (int K : Ks) {
            if (K % 32 != 0) {
                continue;
            }
            // Every power-of-2 b_dim in [16, 1024] that divides K. KRONECKER needs a_dim <= 16 (and >= 2);
            // BLOCK_HADAMARD has no a_dim bound.
            for (int b_dim = 16; b_dim <= 1024; b_dim <<= 1) {
                if (K % b_dim != 0) {
                    continue;
                }
                const int a_dim = K / b_dim;
                for (int kind : { (int) GGML_FP8_QUANT_ROT_KIND_KRONECKER, (int) GGML_FP8_QUANT_ROT_KIND_BLOCK_HADAMARD }) {
                    if (kind == GGML_FP8_QUANT_ROT_KIND_KRONECKER && (a_dim < 2 || a_dim > 16)) {
                        continue;
                    }

                    std::vector<float> x((size_t) M * K);
                    for (auto & v : x) {
                        v = uni(rng);
                    }
                    // Row 0 all zero: exercises the amax == 0 -> scale clamp path.
                    for (int i = 0; i < K; i++) {
                        x[i] = 0.0f;
                    }
                    // Sprinkle a few huge values to exercise e4m3 saturation.
                    if (M > 1) {
                        x[(size_t) K + (K / 2)] = 1000.0f;
                    }

                    std::vector<float> ha((size_t) a_dim * a_dim);
                    for (auto & v : ha) {
                        v = uni(rng) / (float) a_dim;
                    }

                    bool ok_chain = false, ok_fused = false;
                    ggml_cuda_ml8_qrot_g32_fused_set(0);
                    std::vector<uint8_t> ref = run_qrot(backend, M, K, a_dim, b_dim, kind, x, ha, &ok_chain);
                    ggml_cuda_ml8_qrot_g32_fused_set(1);
                    std::vector<uint8_t> got = run_qrot(backend, M, K, a_dim, b_dim, kind, x, ha, &ok_fused);
                    ggml_cuda_ml8_qrot_g32_fused_set(-1);

                    cases++;
                    if (!ok_chain || !ok_fused) {
                        errors++;
                        fprintf(stderr, "FAIL (run error) M=%d K=%d a=%d b=%d kind=%d\n", M, K, a_dim, b_dim, kind);
                        continue;
                    }

                    if (ref.size() != got.size() || std::memcmp(ref.data(), got.data(), ref.size()) != 0) {
                        size_t n_bad = 0;
                        const size_t n = ref.size() < got.size() ? ref.size() : got.size();
                        const size_t row_out = (size_t) K + (size_t) (K / 32) * sizeof(float);
                        for (size_t i = 0; i < n; i++) {
                            if (ref[i] != got[i]) {
                                if (n_bad < 8) {
                                    fprintf(stderr, "  mismatch M=%d K=%d a=%d b=%d kind=%d row=%zu byte=%zu chain=0x%02x fused=0x%02x\n",
                                            M, K, a_dim, b_dim, kind, i / row_out, i % row_out,
                                            (unsigned) ref[i], (unsigned) got[i]);
                                }
                                n_bad++;
                            }
                        }
                        fprintf(stderr, "FAIL M=%d K=%d a=%d b=%d kind=%d: %zu differing bytes (sizes %zu/%zu)\n",
                                M, K, a_dim, b_dim, kind, n_bad, ref.size(), got.size());
                        mismatches_total++;
                    }
                }
            }
        }
    }

    int pro_cases = 0, pro_errors = 0;
    const int pro_mismatches = run_prologue_cases(backend, &pro_cases, &pro_errors);

    ggml_backend_free(backend);

    printf("test-ml8-qrot-g32-exact: %d cases, %d mismatching, %d run errors\n", cases, mismatches_total, errors);
    printf("test-ml8-qrot-g32-exact (MT_ML8_QROT_PROLOGUE_EXT): %d cases, %d mismatching, %d run/fold errors\n",
           pro_cases, pro_mismatches, pro_errors);
    return (mismatches_total == 0 && errors == 0 && cases > 0 &&
            pro_mismatches == 0 && pro_errors == 0 && pro_cases > 0) ? 0 : 1;
}
