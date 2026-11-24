// test-situ.cpp -- CPU check of the SITU FFN activation chain (LLM_FFN_SITU in src/llama-graph.cpp).
//
// situ(gate, up) = beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb)   (the up factor is skipped when lb <= 0)
//
// build_situ() below is a copy of the ggml op sequence in llama-graph.cpp (LLM_FFN_SITU), which is an inline
// member of the graph builder and cannot be called from here. Keep the two in sync.
//
// The graph runs on the ggml CPU backend and is compared elementwise against a scalar fp64 reference.
// Error metric: |got - ref| / max(|ref|, 1e-3). The floor keeps elements whose true value is numerically
// zero (e.g. sigmoid(-100) underflows in f32) from dominating the relative error. PASS iff max <= 1e-5.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

constexpr double kTol   = 1e-5;
constexpr double kFloor = 1e-3;

ggml_tensor * build_situ(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * up, float beta, float lb) {
    ggml_tensor * act = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, cur, 1.0f / beta)), beta);
    act = ggml_mul(ctx, act, ggml_sigmoid(ctx, cur));
    if (lb > 0.0f) {
        up = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, up, 1.0f / lb)), lb);
    }
    return ggml_mul(ctx, act, up);
}

double ref_situ(double g, double u, double beta, double lb) {
    const double act = beta * std::tanh(g / beta) * (1.0 / (1.0 + std::exp(-g)));
    const double upr = lb > 0.0 ? lb * std::tanh(u / lb) : u;
    return act * upr;
}

bool run_case(float beta, float lb, const std::vector<float> & g, const std::vector<float> & u) {
    const int64_t n = (int64_t) g.size();

    ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * G = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_tensor * U = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_tensor * Y = build_situ(ctx, G, U, beta, lb);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, Y);

    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) {
        fprintf(stderr, "buffer allocation failed\n");
        ggml_backend_free(be);
        ggml_free(ctx);
        return false;
    }
    ggml_backend_tensor_set(G, g.data(), 0, n * sizeof(float));
    ggml_backend_tensor_set(U, u.data(), 0, n * sizeof(float));
    const ggml_status st = ggml_backend_graph_compute(be, gf);

    std::vector<float> y((size_t) n);
    ggml_backend_tensor_get(Y, y.data(), 0, n * sizeof(float));

    double max_rel = 0, max_abs = 0, max_ref = 0;
    int64_t worst = -1, n_floor = 0, n_nonfinite = 0;
    for (int64_t i = 0; i < n; ++i) {
        const double ref = ref_situ(g[(size_t) i], u[(size_t) i], beta, lb);
        const double got = y[(size_t) i];
        if (!std::isfinite(got)) { n_nonfinite++; continue; }
        const double err = std::fabs(got - ref);
        const double den = std::max(std::fabs(ref), kFloor);
        if (std::fabs(ref) < kFloor) n_floor++;
        if (err / den > max_rel) { max_rel = err / den; worst = i; }
        max_abs = std::max(max_abs, err);
        max_ref = std::max(max_ref, std::fabs(ref));
    }
    const bool pass = st == GGML_STATUS_SUCCESS && n_nonfinite == 0 && max_rel <= kTol;

    printf("SITU beta=%.1f lb=%.1f n=%lld: max_rel=%.3e (worst g=%.4f u=%.4f got=%.7g ref=%.7g) max_abs=%.3e "
           "max|ref|=%.3e floor-elems=%lld nonfinite=%lld  %s\n",
           beta, lb, (long long) n, max_rel,
           worst >= 0 ? g[(size_t) worst] : 0.0, worst >= 0 ? u[(size_t) worst] : 0.0,
           worst >= 0 ? y[(size_t) worst] : 0.0,
           worst >= 0 ? ref_situ(g[(size_t) worst], u[(size_t) worst], beta, lb) : 0.0,
           max_abs, max_ref, (long long) n_floor, (long long) n_nonfinite, pass ? "PASS" : "FAIL");

    ggml_backend_buffer_free(buf);
    ggml_backend_free(be);
    ggml_free(ctx);
    return pass;
}

}  // namespace

int main() {
    // inputs: every pair from a grid spanning the softcaps (|x| up to 100, including saturated and near-zero values),
    // plus uniform random pairs in [-100, 100]
    const float grid[] = { -100.f, -88.f, -50.f, -25.f, -10.f, -4.f, -1.f, -1e-3f, 0.f, 1e-3f, 1.f, 4.f, 10.f, 25.f, 50.f, 88.f, 100.f };
    std::vector<float> g, u;
    for (float a : grid) {
        for (float b : grid) {
            g.push_back(a);
            u.push_back(b);
        }
    }
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> ud(-100.f, 100.f);
    for (int i = 0; i < 4096; ++i) {
        g.push_back(ud(rng));
        u.push_back(ud(rng));
    }

    bool ok = true;
    ok = run_case(4.0f, 25.0f, g, u) && ok;   // production softcaps
    ok = run_case(4.0f, 0.0f,  g, u) && ok;   // lb = 0: up factor skipped
    printf("%s\n", ok ? "SITU: ALL PASS" : "SITU: FAIL");
    return ok ? 0 : 1;
}
