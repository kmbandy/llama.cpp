// test-xdev-kspeed.cpp -- unprofiled per-kernel speed of the engine's small prefill kernels on each card (HIP events, no
// profiler): route, MoE combine, post_conv, bf16 convert, mix (8 states), situ. Real prefill shapes of one sub-chunk
// (T = 1024 rows, D = 2304, 128 experts, top-8). Run with and without HSA_TOOLS_LIB (kamirror) to see its share.
// Not a ctest test; needs both GPUs.
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <functional>
#include <vector>

extern "C" {
bool ikf_route(const float * logits, const float * bias, int n_expert, int k, float w_scale, int32_t * ids, float * w,
               const uint8_t * gu_packed, int64_t gu_estride, const uint8_t * dn_packed, int64_t dn_estride,
               const uint8_t ** gu_ptr, const uint8_t ** dn_ptr, int T, hipStream_t st);
bool ikf_moe_combine(const float * dn, float * y, int T, int k, int D, int accumulate, hipStream_t st);
bool ikf_post_conv(const float * x, const float * conv_w, float * conv_state, int ch_offset, int n_ch_state, int L,
                   const float * res, float * out, int T, int D, hipStream_t st);
bool ikf_cvt_bf16(const float * x, int x_ld, int T, int K, uint16_t * x16, hipStream_t st);
bool ikf_mix_rms(const float * const * states, int n_states, const float * query, int n_q, float * const * mix_out,
                 float * const * normed_out, const float * const * norm_w, float eps, int T, int D, hipStream_t st);
bool ikf_situ(const float * gu, const float * w, float * h, int64_t n_flat, int F, float beta, float lb, hipStream_t st);
bool ikf_router(const float * x, const float * gate, float * logits, const float * bias, int n_expert, int k, float w_scale,
                int32_t * ids, float * w, const uint8_t * gu_packed, int64_t gu_estride, const uint8_t * dn_packed,
                int64_t dn_estride, const uint8_t ** gu_ptr, const uint8_t ** dn_ptr, int T, int D, hipStream_t st);
}

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s -> %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); exit(2); } } while (0)


// ---- mix ablation (replica of ikf_mix_pf_body, 8 states, one block per token, 256 threads, KM = 9 channels / thread) ----
// MODE 0 full | 1 no output stage (one value per block) | 2 loads + partials only (no reduction / coefficients) | 3 loads only
template <int MODE, int MQ>
__global__ void __launch_bounds__(256) mixab_k(const float * const * st, const float * q, const float * nw, float * out, int D, int ns) {
    constexpr int KM = 9, MS = 8, NT = 256;
    constexpr int NP = MS * (MS + 1) / 2 + MS * MQ;
    __shared__ float rw[8 * NP];
    __shared__ float tot[NP];
    const int t = blockIdx.x, tid = threadIdx.x;
    float sv[KM][MS];
    float part[NP];
#pragma unroll
    for (int p = 0; p < NP; ++p) part[p] = 0.0f;
#pragma unroll
    for (int k = 0; k < KM; ++k) {
        const int c = tid + NT * k;
#pragma unroll
        for (int i = 0; i < MS; ++i) sv[k][i] = (c < D && i < ns) ? st[i][(size_t) t * D + c] : 0.0f;
        if (MODE == 3) continue;
        float qv[MQ];
#pragma unroll
        for (int j = 0; j < MQ; ++j) qv[j] = c < D ? q[c] : 0.0f;
        int p = 0;
#pragma unroll
        for (int i = 0; i < MS; ++i) {
#pragma unroll
            for (int kk = i; kk < MS; ++kk) part[p++] += sv[k][i] * sv[k][kk];
        }
#pragma unroll
        for (int i = 0; i < MS; ++i)
#pragma unroll
            for (int j = 0; j < MQ; ++j) part[p++] += sv[k][i] * qv[j];
    }
    if (MODE == 3) {
        float a = 0.f;
#pragma unroll
        for (int k = 0; k < KM; ++k)
#pragma unroll
            for (int i = 0; i < MS; ++i) a += sv[k][i];
        if (a == 1234.5f) out[t] = a;
        return;
    }
    if (MODE == 2) {
        float a = 0.f;
#pragma unroll
        for (int p = 0; p < NP; ++p) a += part[p];
        if (a == 1234.5f) out[t] = a;
        return;
    }
    const int lane = tid & 31, w = tid >> 5;
#pragma unroll
    for (int p = 0; p < NP; ++p) {
        float v = part[p];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
        if (lane == 0) rw[w * NP + p] = v;
    }
    __syncthreads();
    if (tid < NP) { float a = 0.f; for (int k = 0; k < 8; ++k) a += rw[k * NP + tid]; tot[tid] = a; }
    __syncthreads();
    float aw[MS];
    float mx = -INFINITY, den = 0.f;
#pragma unroll
    for (int i = 0; i < MS; ++i) { aw[i] = tot[MS * (MS + 1) / 2 + i * MQ] * rsqrtf(tot[i] / D + 1e-6f); mx = fmaxf(mx, aw[i]); }
#pragma unroll
    for (int i = 0; i < MS; ++i) { aw[i] = expf(aw[i] - mx); den += aw[i]; }
#pragma unroll
    for (int i = 0; i < MS; ++i) aw[i] /= den;
    if (MODE == 1) { if (tid == 0) out[t] = aw[0]; return; }
#pragma unroll
    for (int k = 0; k < KM; ++k) {
        const int c = tid + NT * k;
        if (c < D) {
            float a = 0.f;
#pragma unroll
            for (int i = 0; i < MS; ++i) a += aw[i] * sv[k][i];
            out[(size_t) t * D + c] = a * nw[c];
        }
    }
}

static float * fbuf(size_t n) {
    float * p = nullptr;
    CHECK(hipMalloc(&p, n * sizeof(float)));
    std::vector<float> h(n);
    for (size_t i = 0; i < n; ++i) h[i] = (float) ((i * 2654435761u) % 1000) * 1e-3f - 0.5f;
    CHECK(hipMemcpy(p, h.data(), n * sizeof(float), hipMemcpyHostToDevice));
    return p;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int T = getenv("KSPEED_T") ? atoi(getenv("KSPEED_T")) : 1024; const int D = 2304, E = 128, K = 8, F = 576, L = 4, NS = 8;
    const int REPS = getenv("KSPEED_REPS") ? atoi(getenv("KSPEED_REPS")) : 30;   // large: clock sampling under load
    const char * only = getenv("KSPEED_ONLY");   // run only this kernel name
    int nd = 0;
    CHECK(hipGetDeviceCount(&nd));
    const char * tool = getenv("HSA_TOOLS_LIB");
    printf("kamirror/HSA tool: %s\n", tool ? tool : "(none)");
    for (int dev = 0; dev < nd && dev < 2; ++dev) {
        CHECK(hipSetDevice(dev));
        hipDeviceProp_t p;
        CHECK(hipGetDeviceProperties(&p, dev));
        hipStream_t st;
        CHECK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
        float * logits = fbuf((size_t) T * E), * bias = fbuf(E), * w = fbuf((size_t) T * K);
        int32_t * ids = nullptr;
        CHECK(hipMalloc(&ids, (size_t) T * K * sizeof(int32_t)));
        const uint8_t ** gp = nullptr, ** dp = nullptr;
        CHECK(hipMalloc(&gp, (size_t) T * K * sizeof(void *))); CHECK(hipMalloc(&dp, (size_t) T * K * sizeof(void *)));
        uint8_t * dummy = nullptr;
        CHECK(hipMalloc(&dummy, 4096));
        float * dn = fbuf((size_t) T * K * D), * y = fbuf((size_t) T * D), * x = fbuf((size_t) T * D), * res = fbuf((size_t) T * D);
        float * convw = fbuf((size_t) D * L), * convst = fbuf((size_t) D * L);
        uint16_t * x16 = nullptr;
        CHECK(hipMalloc(&x16, (size_t) T * D * sizeof(uint16_t)));
        std::vector<float *> sts;
        for (int i = 0; i < NS; ++i) sts.push_back(fbuf((size_t) T * D));
        float * q = fbuf(D), * nw = fbuf(D), * no = fbuf((size_t) T * D);
        float * gu = fbuf((size_t) T * K * 2 * F), * h = fbuf((size_t) T * K * F);
        hipEvent_t e0, e1;
        CHECK(hipEventCreate(&e0)); CHECK(hipEventCreate(&e1));
        auto timeit = [&](const char * name, const std::function<bool()> & f) {
        if (only && strcmp(only, name) != 0) return;
            for (int i = 0; i < 3; ++i) if (!f()) { printf("  %-12s launch failed\n", name); return; }
            CHECK(hipStreamSynchronize(st));
            CHECK(hipEventRecord(e0, st));
            for (int i = 0; i < REPS; ++i) f();
            CHECK(hipEventRecord(e1, st));
            CHECK(hipEventSynchronize(e1));
            float ms = 0.f;
            CHECK(hipEventElapsedTime(&ms, e0, e1));
            printf("  %-12s %8.1f us/call\n", name, ms * 1000.f / REPS);
        };
        printf("dev%d %s:\n", dev, p.name);
        if (getenv("KSPEED_DEV") && atoi(getenv("KSPEED_DEV")) != dev) continue;
        timeit("route", [&] { return ikf_route(logits, bias, E, K, 1.0f, ids, w, dummy, 0, dummy, 0, gp, dp, T, st); });
        timeit("combine", [&] { return ikf_moe_combine(dn, y, T, K, D, 0, st); });
        timeit("post_conv", [&] { return ikf_post_conv(x, convw, convst, 0, D, L, res, y, T, D, st); });
        timeit("cvt_bf16", [&] { return ikf_cvt_bf16(x, D, T, D, x16, st); });
        const float * sp[NS];
        for (int i = 0; i < NS; ++i) sp[i] = sts[i];
        float * nop[1] = { no };
        const float * nwp[1] = { nw };
        timeit("mix(8)", [&] { return ikf_mix_rms(sp, NS, q, 1, nullptr, nop, nwp, 1e-6f, T, D, st); });
        if (getenv("KSPEED_DUMP")) {
            CHECK(hipStreamSynchronize(st));
            std::vector<float> hn((size_t) T * D);
            CHECK(hipMemcpy(hn.data(), no, hn.size() * 4, hipMemcpyDeviceToHost));
            char fn[256]; snprintf(fn, sizeof(fn), "%s_mix_dev%d.bin", getenv("KSPEED_DUMP"), dev);
            if (FILE * f = fopen(fn, "wb")) { fwrite(hn.data(), 4, hn.size(), f); fclose(f); }
        }
        timeit("situ", [&] { return ikf_situ(gu, w, h, (int64_t) T * K, F, 1.0f, 0.0f, st); });
        {   // mix ablation (G70)
            const float ** dsp = nullptr;
            CHECK(hipMalloc(&dsp, NS * sizeof(float *)));
            CHECK(hipMemcpy(dsp, sp, NS * sizeof(float *), hipMemcpyHostToDevice));
            timeit("mixab_full", [&] { hipLaunchKernelGGL((mixab_k<0, 4>), dim3(T), dim3(256), 0, st, dsp, q, nw, no, D, NS); return true; });
            timeit("mixab_q1", [&] { hipLaunchKernelGGL((mixab_k<0, 1>), dim3(T), dim3(256), 0, st, dsp, q, nw, no, D, NS); return true; });
            timeit("mixab_noout", [&] { hipLaunchKernelGGL((mixab_k<1, 4>), dim3(T), dim3(256), 0, st, dsp, q, nw, no, D, NS); return true; });
            timeit("mixab_part", [&] { hipLaunchKernelGGL((mixab_k<2, 4>), dim3(T), dim3(256), 0, st, dsp, q, nw, no, D, NS); return true; });
            timeit("mixab_loads", [&] { hipLaunchKernelGGL((mixab_k<3, 4>), dim3(T), dim3(256), 0, st, dsp, q, nw, no, D, NS); return true; });
        }
        float * gate = fbuf((size_t) E * D);
        timeit("router", [&] { return ikf_router(x, gate, logits, bias, E, K, 1.0f, ids, w, dummy, 1, dummy, 1, gp, dp, T, D, st); });
        if (getenv("KSPEED_DUMP")) {   // route result of the router (ids, weights) for an A/B of the router paths
            CHECK(hipStreamSynchronize(st));
            std::vector<int32_t> hi((size_t) T * K); std::vector<float> hw((size_t) T * K), hl((size_t) T * E);
            CHECK(hipMemcpy(hi.data(), ids, hi.size() * 4, hipMemcpyDeviceToHost));
            CHECK(hipMemcpy(hw.data(), w, hw.size() * 4, hipMemcpyDeviceToHost));
            CHECK(hipMemcpy(hl.data(), logits, hl.size() * 4, hipMemcpyDeviceToHost));
            char fn[256]; snprintf(fn, sizeof(fn), "%s_dev%d.bin", getenv("KSPEED_DUMP"), dev);
            if (FILE * f = fopen(fn, "wb")) { fwrite(hi.data(), 4, hi.size(), f); fwrite(hw.data(), 4, hw.size(), f); fwrite(hl.data(), 4, hl.size(), f); fclose(f); }
        }
        CHECK(hipStreamSynchronize(st));
    }
    printf("KSPEED_DONE\n");
    return 0;
}
