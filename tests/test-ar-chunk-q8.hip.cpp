// Bit-exactness and error report for the chunked-kernel q8_0 AllReduce wire
// (GGML_CUDA_AR_CHUNK_WIRE=q8_0, ggml_cuda_ar_kernel_q8 in
// ggml/src/ggml-cuda/allreduce.cu).
//
// Drives the real pipeline through its public entry points
// (ggml_cuda_ar_pipeline_init / ggml_cuda_ar_allreduce) on two CUDA/HIP devices
// in one process, with one F32 tensor per device, so both ranks run the
// chunked kernel exactly as the meta backend does at decode sizes.
//
// Per shape (5120x8, 5120x16, 5120x1 use the q8 wire since 5120 % 32 == 0;
// 5121x1 has count % 32 != 0 and must fall back to the bf16 wire):
//   (a) both ranks' results are bit-identical,
//   (b) the result equals the host reference exactly:
//         q8:   dq(q(a)) + dq(q(b))      (same quantization as the kernel)
//         bf16: bf16(a)  + bf16(b)       (the unchanged fallback wire)
//   (c) max |result - exact f64 sum| is reported (not asserted).
// The bf16 pipeline (GGML_CUDA_AR_CHUNK_WIRE unset) is checked against the bf16
// reference on the same shapes, so the default path is covered too.
//
// The pipeline is not file-static, so no test-only export is needed: the
// prototypes below match the definitions in allreduce.cu / allreduce.cuh.
//
// Build and run (test target wired in tests/CMakeLists.txt):
//   cmake --build build-hip --target test-ar-chunk-q8 -j 24
//   build-hip/bin/test-ar-chunk-q8 [dev_rank0] [dev_rank1]     (defaults 0 1)

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

struct ggml_cuda_ar_pipeline;
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(const int * devices, size_t n_devices);
void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * pipeline);
bool ggml_cuda_ar_allreduce(ggml_cuda_ar_pipeline * pipeline, ggml_backend_t * backends, ggml_tensor ** tensors);

struct rank_state {
    ggml_backend_t       backend = nullptr;
    ggml_context *       ctx     = nullptr;
    ggml_tensor *        tensor  = nullptr;
    ggml_backend_buffer_t buf    = nullptr;
};

static bool setup_rank(rank_state & r, int device, int64_t d0, int64_t d1) {
    r.backend = ggml_backend_cuda_init(device);
    if (r.backend == nullptr) {
        fprintf(stderr, "ggml_backend_cuda_init(%d) failed\n", device);
        return false;
    }
    ggml_init_params ip = {};
    ip.mem_size   = ggml_tensor_overhead() * 4;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    r.ctx = ggml_init(ip);
    r.tensor = ggml_new_tensor_2d(r.ctx, GGML_TYPE_F32, d0, d1);
    r.tensor->flags |= GGML_TENSOR_FLAG_COMPUTE;
    r.buf = ggml_backend_alloc_ctx_tensors(r.ctx, r.backend);
    return r.buf != nullptr;
}

static void free_rank(rank_state & r) {
    if (r.buf)     ggml_backend_buffer_free(r.buf);
    if (r.ctx)     ggml_free(r.ctx);
    if (r.backend) ggml_backend_free(r.backend);
    r = rank_state{};
}

// Activations ~N(0,1) with sparse 50x outliers (1 in 512 elements).
static void gen_input(std::vector<float> & v, std::mt19937 & rng) {
    std::normal_distribution<float> g(0.0f, 1.0f);
    for (auto & x : v) {
        x = g(rng);
        if (rng() % 512 == 0) {
            x *= 50.0f;
        }
    }
}

// Host mirror of the q8_0 wire for one 32-element block: q = roundf(x / d) with
// d = amax / 127 (same arithmetic as ggml_cuda_ar_q8_quant_lane), and the fp16
// scale that goes on the wire.
static void q8_quant_block(const float * x, float * q, float & dh) {
    float amax = 0.0f;
    for (int k = 0; k < 32; ++k) {
        amax = fmaxf(amax, fabsf(x[k]));
    }
    const float d  = amax / 127.0f;
    const float id = d ? 1.0f / d : 0.0f;
    dh = ggml_fp16_to_fp32(ggml_fp32_to_fp16(d));
    for (int k = 0; k < 32; ++k) {
        q[k] = roundf(x[k] * id);
    }
}

// Reference for the q8_0 chunk: each rank adds its own requantized partial
// (q * d, kept as float like the kernel's local term) to the peer's decoded
// wire block ((float) int8 q * d). Float add is commutative, so this matches
// both ranks bit-for-bit. The two terms differ from the all-float-q form only
// in the sign of zero, which the int8 wire does not carry.
static void ref_q8(const std::vector<float> & a, const std::vector<float> & b, std::vector<float> & out) {
    float qa[32], qb[32];
    for (size_t ib = 0; ib < a.size() / 32; ++ib) {
        float dha = 0.0f, dhb = 0.0f;
        q8_quant_block(&a[ib * 32], qa, dha);
        q8_quant_block(&b[ib * 32], qb, dhb);
        for (int k = 0; k < 32; ++k) {
            out[ib * 32 + k] = qa[k] * dha + (float) (int8_t) qb[k] * dhb;
        }
    }
}

static void ref_bf16(const std::vector<float> & a, const std::vector<float> & b, std::vector<float> & out) {
    for (size_t i = 0; i < a.size(); ++i) {
        const float ra = ggml_bf16_to_fp32(ggml_fp32_to_bf16(a[i]));
        const float rb = ggml_bf16_to_fp32(ggml_fp32_to_bf16(b[i]));
        out[i] = ra + rb;
    }
}

struct case_result {
    bool   ranks_identical = false;
    size_t ref_mismatch    = 0;
    double max_err_vs_exact = 0.0;
};

// Runs one AllReduce over the pipeline and checks it against the reference.
static case_result run_case(ggml_cuda_ar_pipeline * p, rank_state rs[2], int64_t d0, int64_t d1,
                            const std::vector<float> & a, const std::vector<float> & b, bool q8_expected) {
    const size_t n = (size_t) (d0 * d1);
    for (int i = 0; i < 2; ++i) {
        const std::vector<float> & src = i == 0 ? a : b;
        ggml_backend_tensor_set(rs[i].tensor, src.data(), 0, n * sizeof(float));
    }
    ggml_backend_t be[2] = { rs[0].backend, rs[1].backend };
    ggml_tensor * t[2]   = { rs[0].tensor,  rs[1].tensor };
    if (!ggml_cuda_ar_allreduce(p, be, t)) {
        fprintf(stderr, "ggml_cuda_ar_allreduce returned false\n");
        exit(1);
    }
    for (int i = 0; i < 2; ++i) {
        ggml_backend_synchronize(rs[i].backend);
    }

    std::vector<float> r0(n), r1(n), ref(n);
    ggml_backend_tensor_get(rs[0].tensor, r0.data(), 0, n * sizeof(float));
    ggml_backend_tensor_get(rs[1].tensor, r1.data(), 0, n * sizeof(float));
    if (q8_expected) {
        ref_q8(a, b, ref);
    } else {
        ref_bf16(a, b, ref);
    }

    case_result res;
    res.ranks_identical = memcmp(r0.data(), r1.data(), n * sizeof(float)) == 0;
    for (size_t i = 0; i < n; ++i) {
        if (memcmp(&r0[i], &ref[i], sizeof(float)) != 0) {
            res.ref_mismatch++;
        }
        const double exact = (double) a[i] + (double) b[i];
        res.max_err_vs_exact = std::fmax(res.max_err_vs_exact, std::fabs((double) r0[i] - exact));
    }
    return res;
}

// Average host-timed AllReduce (launch + both-device sync), inputs re-staged
// outside the timed region. Indicative only.
static double time_case_us(ggml_cuda_ar_pipeline * p, rank_state rs[2], int64_t d0, int64_t d1,
                           const std::vector<float> & a, const std::vector<float> & b) {
    const int iters = 200, warm = 20;
    const size_t nbytes = (size_t) d0 * d1 * sizeof(float);
    ggml_backend_t be[2] = { rs[0].backend, rs[1].backend };
    ggml_tensor * t[2]   = { rs[0].tensor,  rs[1].tensor };
    double total_us = 0.0;
    for (int it = 0; it < iters + warm; ++it) {
        ggml_backend_tensor_set(rs[0].tensor, a.data(), 0, nbytes);
        ggml_backend_tensor_set(rs[1].tensor, b.data(), 0, nbytes);
        ggml_backend_synchronize(rs[0].backend);
        ggml_backend_synchronize(rs[1].backend);
        const auto t0 = std::chrono::steady_clock::now();
        ggml_cuda_ar_allreduce(p, be, t);
        ggml_backend_synchronize(rs[0].backend);
        ggml_backend_synchronize(rs[1].backend);
        const auto t1 = std::chrono::steady_clock::now();
        if (it >= warm) {
            total_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
        }
    }
    return total_us / iters;
}

int main(int argc, char ** argv) {
    const int dev0 = argc > 1 ? atoi(argv[1]) : 0;
    const int dev1 = argc > 2 ? atoi(argv[2]) : 1;
    const int devices[2] = { dev0, dev1 };

    struct shape { int64_t d0, d1; };
    const shape shapes[] = { {5120, 8}, {5120, 16}, {5120, 1}, {5121, 1} };
    const char * modes[] = { "q8_0", "bf16" };

    bool all_ok = true;
    for (const char * mode : modes) {
        setenv("GGML_CUDA_AR_CHUNK_WIRE", mode, 1);
        ggml_cuda_ar_pipeline * p = ggml_cuda_ar_pipeline_init(devices, 2);
        if (p == nullptr) {
            fprintf(stderr, "ggml_cuda_ar_pipeline_init failed (mode %s)\n", mode);
            return 1;
        }
        printf("== GGML_CUDA_AR_CHUNK_WIRE=%s, devices %d,%d\n", mode, dev0, dev1);

        for (const shape & s : shapes) {
            rank_state rs[2];
            if (!setup_rank(rs[0], dev0, s.d0, s.d1) || !setup_rank(rs[1], dev1, s.d0, s.d1)) {
                fprintf(stderr, "tensor setup failed\n");
                return 1;
            }
            const size_t n = (size_t) (s.d0 * s.d1);
            std::mt19937 rng(0x5eed + (unsigned) n);
            std::vector<float> a(n), b(n);
            gen_input(a, rng);
            gen_input(b, rng);

            const bool q8_expected = std::strcmp(mode, "q8_0") == 0 && n % 32 == 0;
            const case_result r = run_case(p, rs, s.d0, s.d1, a, b, q8_expected);
            const bool ok = r.ranks_identical && r.ref_mismatch == 0;
            all_ok = all_ok && ok;

            printf("  %5lldx%-3lld count=%-6zu wire=%-6s (a) ranks identical: %s  (b) vs host ref: %zu mismatches %s"
                   "  (c) max|err| vs exact f32 sum: %.6g\n",
                   (long long) s.d0, (long long) s.d1, n, q8_expected ? "q8_0" : "bf16",
                   r.ranks_identical ? "yes" : "NO", r.ref_mismatch, ok ? "[OK]" : "[FAIL]",
                   r.max_err_vs_exact);

            if (s.d0 == 5120 && s.d1 == 16) {
                const double us = time_case_us(p, rs, s.d0, s.d1, a, b);
                printf("  timing 5120x16 wire=%s (host-timed launch+sync, avg of 200): %.1f us\n",
                       q8_expected ? "q8_0" : "bf16", us);
            }
            free_rank(rs[0]);
            free_rank(rs[1]);
        }
        ggml_cuda_ar_pipeline_free(p);
    }

    printf("%s\n", all_ok ? "ALL CHECKS PASSED" : "FAILURES");
    return all_ok ? 0 : 1;
}
