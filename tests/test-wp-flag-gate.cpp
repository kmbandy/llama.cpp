// GGML_OP_WP_FLAG_GATE (HIP) behaviour test: pass, timeout and fail-word encoding, with the host flag
// published from a separate thread after a delay. Needs the GPU (HIP build), so it is built but not registered
// with ctest. Run by hand on the target device, e.g.:
//   HIP_VISIBLE_DEVICES=<idx> build/bin/test-wp-flag-gate
// Set GGML_CUDA_FLAG_GATE_MODE=sleep|spin to exercise the same cases under each poll mode (cp falls back to sleep).
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); std::exit(1); } } while (0)

static const int N = 4096;

// Host-pinned, mapped, coherent words shared with the device: [0] flag, [1] gen_done, [2] fail.
struct gate_words {
    uint64_t * flag;
    uint64_t * gen_done;
    uint64_t * fail;
    void *     raw;
};

static gate_words words_alloc() {
    gate_words w{};
    w.raw = ggml_backend_cuda_host_alloc_coherent(4 * sizeof(uint64_t));
    CHECK(w.raw != nullptr);
    uint64_t * p = (uint64_t *) w.raw;
    w.flag     = p + 0;
    w.gen_done = p + 1;
    w.fail     = p + 2;
    return w;
}

// Runs dst = gate(src) once on the backend. Returns elapsed wall time in ms.
static long long run_gate(ggml_backend_t backend, const float * src_host, float * dst_host,
                          const gate_words & w, int32_t timeout_ms) {
    ggml_init_params ip = { 1u << 20, nullptr, true };   // no_alloc: the backend allocates the tensors
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * src = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
    ggml_tensor * dst = ggml_wp_flag_gate(ctx, src, w.flag, w.gen_done, timeout_ms, w.fail);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    CHECK(buf != nullptr);
    ggml_backend_tensor_set(src, src_host, 0, N * sizeof(float));

    const auto t0 = std::chrono::steady_clock::now();
    CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();

    ggml_backend_tensor_get(dst, dst_host, 0, N * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return (long long) ms;
}

static bool bitwise_eq(const float * a, const float * b) {
    return std::memcmp(a, b, N * sizeof(float)) == 0;
}

static bool sleep_mode() {
    const char * e = std::getenv("GGML_CUDA_FLAG_GATE_MODE");
    return e == nullptr || e[0] == '\0' || std::strcmp(e, "sleep") == 0 || std::strcmp(e, "cp") == 0;
}

int main() {
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (backend == nullptr) {
        std::fprintf(stderr, "ggml_backend_cuda_init(0) failed\n");
        return 1;
    }

    gate_words w = words_alloc();
    float src[N], dst[N];
    for (int i = 0; i < N; ++i) {
        src[i] = (float) i * 0.5f - 1000.0f;
    }

    // ---- 1. pass: flag published 50 ms after the gate starts; fail stays clear, copy is exact ----
    {
        *w.flag = 0; *w.gen_done = 0; *w.fail = 0;   // expect = 1
        std::thread pub([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            __atomic_store_n(w.flag, (uint64_t) 1, __ATOMIC_RELEASE);
        });
        const long long ms = run_gate(backend, src, dst, w, 5000);
        pub.join();
        CHECK(__atomic_load_n(w.fail, __ATOMIC_ACQUIRE) == 0);
        CHECK(bitwise_eq(dst, src));
        CHECK(ms >= 30 && ms < 5000);
        std::printf("pass: released after %lld ms, fail=0, dst bit-exact\n", ms);
    }

    // ---- 2. timeout: flag never published; gate returns, latches fail, copy still proceeds ----
    {
        *w.flag = 0; *w.gen_done = 0; *w.fail = 0;   // expect = 1, observed = 0
        for (int i = 0; i < N; ++i) { dst[i] = 0.0f; }
        const long long ms = run_gate(backend, src, dst, w, 100);
        const uint64_t f = __atomic_load_n(w.fail, __ATOMIC_ACQUIRE);
        CHECK(ms >= 100 && ms < 5000);
        CHECK((f & (1ull << 63)) != 0);
        CHECK(((f >> 32) & 0x7fffffffull) == 1);     // expect
        CHECK((f & 0xffffffffull) == 0);             // last observed flag
        CHECK(bitwise_eq(dst, src));
        std::printf("timeout: latched after %lld ms, fail=0x%016llx, dst copied\n", ms, (unsigned long long) f);
    }

    // ---- 3. fail-word encoding with a stale flag: gen_done=1 -> expect 2, observed 1 ----
    {
        *w.flag = 1; *w.gen_done = 1; *w.fail = 0;
        run_gate(backend, src, dst, w, 100);
        const uint64_t f = __atomic_load_n(w.fail, __ATOMIC_ACQUIRE);
        const uint64_t want = (2ull << 32) | 1ull | (1ull << 63);
        CHECK(f == want);
        std::printf("stale flag: fail=0x%016llx (expect 2, observed 1)\n", (unsigned long long) f);
    }

    // ---- 4. flag advances to expect before the timeout -> pass ----
    {
        *w.flag = 2; *w.gen_done = 1; *w.fail = 0;   // expect 2, already satisfied
        run_gate(backend, src, dst, w, 100);
        CHECK(__atomic_load_n(w.fail, __ATOMIC_ACQUIRE) == 0);
        CHECK(bitwise_eq(dst, src));
        std::printf("expect satisfied: fail=0\n");
    }

    // ---- 5. default timeout (op_params 0): sleep/cp cap at 300 ms; spin uses 0 -> immediate latch ----
    {
        *w.flag = 0; *w.gen_done = 0; *w.fail = 0;
        const long long ms = run_gate(backend, src, dst, w, 0);
        CHECK(__atomic_load_n(w.fail, __ATOMIC_ACQUIRE) != 0);
        CHECK(ms < 2000);
        if (sleep_mode()) {
            CHECK(ms >= 250);
        }
        std::printf("default timeout: latched after %lld ms\n", ms);
    }

    // ---- 6. sleep mode caps a long op_params timeout: flag arrives at 600 ms but the gate gives up near 300 ms ----
    if (sleep_mode()) {
        *w.flag = 0; *w.gen_done = 0; *w.fail = 0;
        std::thread pub([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(600));
            __atomic_store_n(w.flag, (uint64_t) 1, __ATOMIC_RELEASE);
        });
        const long long ms = run_gate(backend, src, dst, w, 5000);
        pub.join();
        CHECK(__atomic_load_n(w.fail, __ATOMIC_ACQUIRE) != 0);
        CHECK(ms < 600);
        std::printf("cap: 5000 ms request capped, latched after %lld ms\n", ms);
    }

    ggml_backend_cuda_host_free_coherent(w.raw);
    ggml_backend_free(backend);
    std::printf("OK\n");
    return 0;
}
