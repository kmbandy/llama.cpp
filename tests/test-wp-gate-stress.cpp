// GGML_OP_WP_FLAG_GATE stress harness (HIP only). Built but not registered with ctest: run by hand on the target
// device. Example (9070 XT, HIP index 1):
//
//   HIP_VISIBLE_DEVICES=1 build/bin/test-wp-gate-stress --mode sleep     --seconds 10 --stall-ms 0,500,1000,5000 --park 0
//   HIP_VISIBLE_DEVICES=1 build/bin/test-wp-gate-stress --mode spin      --seconds 10 --stall-ms 0,500,1000,5000 --park 0
//   HIP_VISIBLE_DEVICES=1 build/bin/test-wp-gate-stress --mode host      --seconds 10 --stall-ms 0,500,1000,5000 --park 0
//   HIP_VISIBLE_DEVICES=1 build/bin/test-wp-gate-stress --mode semaphore --seconds 10 --stall-ms 0,500,1000,5000 --park 0
//   HIP_VISIBLE_DEVICES=1 build/bin/test-wp-gate-stress --mode sleep --seconds 3 --stall-ms 0 --park 0 --verbose
//
// Options: --mode sleep|spin|host|semaphore (sets GGML_CUDA_FLAG_GATE_MODE before the first gate op; read once).
//          --seconds N (per config, default 5), --stall-ms a,b,c (default 0), --park 0|1 (default 0),
//          --page-bytes N (producer H2D page-in payload size in bytes, default 16384 = BYTES; the gate tensor
//            stays N f32 regardless; e.g. --page-bytes 2768896 for a 2.77 MB page-in per gate),
//          --extra-streams K (create K extra idle CUDA backends on device 0 before the run, default 0),
//          --verbose (one line per gate and per producer release, see below).
//
// Protocol, per iteration i (generation g = i+1):
//   compute:  expect = load(gen_done) + 1 is read on the host BEFORE enqueue, and published to the producer. The
//             graph runs WP_FLAG_GATE(expect) -> scale -> add -> WP_FLAG_SIGNAL (gen_done += 1), then
//             ggml_backend_synchronize. A fail word that is set is counted as a timeout and cleared.
//   producer: waits until compute has enqueued i. Releases exactly the value the gate waits for: copy stream
//             (park: wait on an event recorded after the gate), H2D page-in, injected host stall, then
//             sleep/spin/semaphore: hipStreamWriteValue64(flag, expect) on the copy stream; host: copy-stream
//             event sync and ggml_wp_gate_host_release(flag, expect).
//   canary:   second backend (own stream), 4-byte H2D + event every 5 ms, measures issue-to-complete latency.
//
// --park 1 is the "copy queue parked behind a compute-stream event" case: the copy for generation g cannot start
// until the gate for g has run, so the gate only passes by timing out.
//
// Exit status: 1 on any HIP/ggml error or a canary max above 500 ms; 2 on setup failure.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-wp-gate.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#if !defined(GGML_USE_HIP)
int main() {
    std::fprintf(stderr, "test-wp-gate-stress: HIP only\n");
    return 0;
}
#else

static const int      N                = 4096;   // f32 words per gate tensor
static const int32_t  TIMEOUT_MS       = 2000;   // op timeout (sleep/spin/semaphore); host uses its own env timeout
static const double   CANARY_LIMIT_MS  = 500.0;
static const int      CANARY_PERIOD_MS = 5;
static const size_t   BYTES            = N * sizeof(float);

using clk = std::chrono::steady_clock;

static bool g_verbose = false;

// Host-pinned, mapped, coherent words shared with the device: [0] flag, [1] gen_done, [2] fail, [3] consumed.
struct words {
    uint64_t * flag;
    uint64_t * gen_done;
    uint64_t * fail;
    uint64_t * consumed;
    void *     raw;
};

static std::atomic<uint64_t> g_host_waits{0};
static std::atomic<int64_t>  g_wait_start_ns{0}; // host mode: when the last host gate began waiting (0 = none)

static int64_t ns_since_epoch(clk::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
}

static void on_wait_start(void *, const void *, uint64_t) {
    g_host_waits.fetch_add(1, std::memory_order_relaxed);
    g_wait_start_ns.store(ns_since_epoch(clk::now()), std::memory_order_release);
}

static void sleep_ms(int ms) {
    if (ms > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(ms));
    }
}

static double ms_between(clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// Producer/compute shared state for one config.
struct run_state {
    ggml_backend_t           backend   = nullptr;
    ggml_tensor *            src       = nullptr;
    const void *             page_in   = nullptr; // host-pinned page_bytes, the H2D payload source
    ggml_tensor *            page_dst  = nullptr; // device I8 tensor of page_bytes, the H2D payload destination
    size_t                   page_bytes = BYTES;
    uint64_t *               flag      = nullptr;
    std::string              mode;
    bool                     park      = false;
    int                      stall_ms  = 0;
    clk::time_point          t_cfg;              // config start, for verbose timestamps

    std::atomic<uint64_t>            enq{0};       // iterations enqueued by compute
    std::atomic<uint64_t>            prod_done{0}; // iterations fully produced
    std::atomic<uint64_t>            expect{0};    // wait value of the current iteration (set before enq)
    std::atomic<bool>                stop{false};
    std::atomic<ggml_backend_event_t> park_ev{nullptr};

    std::atomic<uint64_t> gates{0};
    std::atomic<uint64_t> timeouts{0};
    std::atomic<uint64_t> hip_errors{0};
};

// Producer: runs on its own thread, one iteration per enqueued gate.
static void producer_main(run_state & r) {
    for (uint64_t i = 0;; ++i) {
        while (r.enq.load(std::memory_order_acquire) <= i && !r.stop.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        if (r.enq.load(std::memory_order_acquire) <= i) {
            break; // stopped, nothing pending
        }
        // The value the gate waits for. Published by compute before enq, and not overwritten until prod_done > i.
        const uint64_t gen = r.expect.load(std::memory_order_acquire);

        ggml_backend_event_t ev = r.park ? r.park_ev.load(std::memory_order_acquire) : nullptr;
        if (ev != nullptr && !ggml_backend_cuda_wp_copy_stream_wait_event(r.backend, ev)) {
            r.hip_errors.fetch_add(1);
        }
        const bool copy_ok = ggml_backend_cuda_wp_copy_tensor_async(r.backend, r.page_dst, r.page_in, 0, r.page_bytes);
        if (!copy_ok) {
            r.hip_errors.fetch_add(1);
        }

        bool release_ok = true;
        if (r.mode == "host") {
            ggml_backend_event_t cev = ggml_backend_event_new(ggml_backend_get_device(r.backend));
            if (!ggml_backend_cuda_wp_copy_stream_record_event(r.backend, cev)) {
                r.hip_errors.fetch_add(1);
            }
            ggml_backend_event_synchronize(cev); // copy retired before the host release
            ggml_backend_event_free(cev);
            sleep_ms(r.stall_ms);
            ggml_wp_gate_host_release(r.flag, gen); // creates the latch entry if the gate has not run yet
        } else {
            sleep_ms(r.stall_ms);
            release_ok = ggml_backend_cuda_wp_copy_stream_write_value(r.backend, r.flag, gen);
            if (!release_ok) {
                r.hip_errors.fetch_add(1);
            }
        }

        if (g_verbose) {
            std::printf("release i=%llu gen=%llu copy_ok=%d write_ok=%d stall_ms=%d t=%.2f ms\n",
                        (unsigned long long) i, (unsigned long long) gen, copy_ok ? 1 : 0, release_ok ? 1 : 0,
                        r.stall_ms, ms_between(r.t_cfg, clk::now()));
            std::fflush(stdout);
        }

        if (ev != nullptr) {
            ggml_backend_event_free(ev); // created by compute for this iteration; the wait above has been issued
        }
        r.prod_done.store(i + 1, std::memory_order_release);
    }
}

struct gate_graph {
    ggml_context *          ctx = nullptr;
    ggml_cgraph *           gf  = nullptr;
    ggml_backend_buffer_t   buf = nullptr;
    ggml_tensor *           src = nullptr;
};

static gate_graph build_graph(ggml_backend_t backend, const words & w) {
    gate_graph g;
    ggml_init_params ip = { 1u << 20, nullptr, true }; // no_alloc: the backend allocates the tensors
    g.ctx = ggml_init(ip);
    g.src = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, N);
    ggml_tensor * gate   = ggml_wp_flag_gate(g.ctx, g.src, w.flag, w.gen_done, TIMEOUT_MS, w.fail);
    ggml_tensor * scaled = ggml_scale(g.ctx, gate, 2.0f);
    ggml_tensor * out    = ggml_add(g.ctx, scaled, gate);
    ggml_tensor * sig    = ggml_wp_flag_signal(g.ctx, out, w.consumed, w.gen_done);
    g.gf = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(g.gf, out);
    ggml_build_forward_expand(g.gf, sig);
    g.buf = ggml_backend_alloc_ctx_tensors(g.ctx, backend);
    if (g.buf == nullptr) {
        std::fprintf(stderr, "ggml_backend_alloc_ctx_tensors failed\n");
        std::exit(2);
    }
    return g;
}

static void free_graph(gate_graph & g) {
    ggml_backend_buffer_free(g.buf);
    ggml_free(g.ctx);
    g = gate_graph{};
}

struct canary_result {
    double   max_ms  = 0.0;
    uint64_t samples = 0;
};

// Canary: tiny H2D + event on its own backend (own stream), every CANARY_PERIOD_MS.
static void canary_main(ggml_backend_t cb, ggml_tensor * t, std::atomic<bool> & stop, canary_result & out) {
    ggml_backend_event_t ev = ggml_backend_event_new(ggml_backend_get_device(cb));
    int32_t v = 0;
    while (!stop.load(std::memory_order_acquire)) {
        const auto t0 = clk::now();
        ++v;
        ggml_backend_tensor_set_async(cb, t, &v, 0, sizeof(v));
        ggml_backend_event_record(ev, cb);
        ggml_backend_event_synchronize(ev);
        const double ms = ms_between(t0, clk::now());
        if (ms > out.max_ms) {
            out.max_ms = ms;
        }
        out.samples++;
        std::this_thread::sleep_until(t0 + std::chrono::milliseconds(CANARY_PERIOD_MS));
    }
    ggml_backend_event_free(ev);
}

// Compute loop on the calling thread. Iteration i waits for the producer to finish i-1 before it enqueues.
static void compute_loop(run_state & r, gate_graph & g, const words & w, clk::time_point deadline) {
    ggml_backend_dev_t dev = ggml_backend_get_device(r.backend);
    for (uint64_t i = 0; clk::now() < deadline; ++i) {
        while (r.prod_done.load(std::memory_order_acquire) < i) {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        // Host read of the device generation. Valid because the previous graph was synchronized, so its SIGNAL
        // has retired. The producer releases this exact value.
        const uint64_t gen_before = __atomic_load_n(w.gen_done, __ATOMIC_ACQUIRE);
        const uint64_t expect     = gen_before + 1;
        r.expect.store(expect, std::memory_order_release);

        ggml_backend_event_t ev = nullptr;
        if (r.park) {
            ev = ggml_backend_event_new(dev);
        }
        r.park_ev.store(ev, std::memory_order_release);
        g_wait_start_ns.store(0, std::memory_order_release);

        const auto t_enq = clk::now();
        // Async submit: ggml_backend_graph_compute() is graph_compute_async() + ggml_backend_synchronize(), so it would
        // hold enq (and therefore the producer) until the gate finishes. Publish enq after submit, sync below.
        const ggml_status st = ggml_backend_graph_compute_async(r.backend, g.gf);
        if (st != GGML_STATUS_SUCCESS) {
            r.hip_errors.fetch_add(1);
            std::fprintf(stderr, "ggml_backend_graph_compute failed at iteration %llu\n", (unsigned long long) i);
            break;
        }
        if (ev != nullptr) {
            ggml_backend_event_record(ev, r.backend); // after the gate and signal
        }
        r.enq.store(i + 1, std::memory_order_release);

        ggml_backend_synchronize(r.backend);
        const auto t_done = clk::now();

        const uint64_t f = __atomic_load_n(w.fail, __ATOMIC_ACQUIRE);
        const uint64_t gen_after  = __atomic_load_n(w.gen_done, __ATOMIC_ACQUIRE);
        const uint64_t flag_after = __atomic_load_n(w.flag, __ATOMIC_ACQUIRE);
        if (f != 0) {
            r.timeouts.fetch_add(1);
            __atomic_store_n(w.fail, (uint64_t) 0, __ATOMIC_RELEASE);
        }
        r.gates.fetch_add(1);

        if (g_verbose) {
            const int64_t start_ns = g_wait_start_ns.load(std::memory_order_acquire);
            char start_buf[32] = "-";
            if (start_ns != 0) {
                std::snprintf(start_buf, sizeof(start_buf), "%.2f",
                              (double) (start_ns - ns_since_epoch(t_enq)) / 1e6);
            }
            std::printf("gate i=%llu expect=%llu gen_done_before=%llu gen_done_after=%llu flag_after=%llu "
                        "wait_ms=%.2f host_start_lag_ms=%s ",
                        (unsigned long long) i, (unsigned long long) expect,
                        (unsigned long long) gen_before, (unsigned long long) gen_after,
                        (unsigned long long) flag_after, ms_between(t_enq, t_done), start_buf);
            if (f != 0) {
                std::printf("FAIL(expect=%llu observed=%llu)\n",
                            (unsigned long long) ((f >> 32) & 0x7fffffffull),
                            (unsigned long long) (f & 0xffffffffull));
            } else {
                std::printf("ok\n");
            }
            if (gen_after != expect) {
                std::printf("  note: gen_done advanced to %llu, expected %llu after this step (SIGNAL not running?)\n",
                            (unsigned long long) gen_after, (unsigned long long) expect);
            }
            std::fflush(stdout);
        }
    }
}

static bool parse_stalls(const char * s, std::vector<int> & out) {
    out.clear();
    std::string cur;
    for (const char * p = s;; ++p) {
        if (*p == ',' || *p == '\0') {
            if (cur.empty()) {
                return false;
            }
            char * end = nullptr;
            const long v = std::strtol(cur.c_str(), &end, 10);
            if (end == nullptr || *end != '\0' || v < 0) {
                return false;
            }
            out.push_back((int) v);
            cur.clear();
            if (*p == '\0') {
                break;
            }
        } else {
            cur.push_back(*p);
        }
    }
    return !out.empty();
}

static void usage(const char * argv0) {
    std::fprintf(stderr,
        "usage: %s --mode sleep|spin|host|semaphore [--seconds N] [--stall-ms a,b,c] [--park 0|1] "
        "[--page-bytes N] [--extra-streams K] [--verbose]\n", argv0);
}

int main(int argc, char ** argv) {
    std::string mode = "sleep";
    int seconds = 5;
    int park = 0;
    std::vector<int> stalls{0};
    size_t page_bytes = BYTES;
    int extra_streams = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) {
            mode = argv[++i];
        } else if (a == "--seconds" && i + 1 < argc) {
            seconds = std::atoi(argv[++i]);
        } else if (a == "--park" && i + 1 < argc) {
            park = std::atoi(argv[++i]);
        } else if (a == "--stall-ms" && i + 1 < argc) {
            if (!parse_stalls(argv[++i], stalls)) {
                usage(argv[0]);
                return 2;
            }
        } else if (a == "--page-bytes" && i + 1 < argc) {
            const long long v = std::atoll(argv[++i]);
            if (v <= 0) {
                usage(argv[0]);
                return 2;
            }
            page_bytes = (size_t) v;
        } else if (a == "--extra-streams" && i + 1 < argc) {
            extra_streams = std::atoi(argv[++i]);
            if (extra_streams < 0) {
                usage(argv[0]);
                return 2;
            }
        } else if (a == "--verbose") {
            g_verbose = true;
        } else {
            usage(argv[0]);
            return 2;
        }
    }
    const bool mode_ok = mode == "sleep" || mode == "spin" || mode == "host" || mode == "semaphore";
    if (!mode_ok || seconds <= 0 || (park != 0 && park != 1)) {
        usage(argv[0]);
        return 2;
    }

    // The gate reads its mode once, on the first gate op. Set it before any backend work.
    setenv("GGML_CUDA_FLAG_GATE_MODE", mode.c_str(), 1);

    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (backend == nullptr) {
        std::fprintf(stderr, "ggml_backend_cuda_init(0) failed (check HIP_VISIBLE_DEVICES)\n");
        return 2;
    }
    if (!ggml_backend_cuda_wp_copy_stream_enabled(backend)) {
        std::fprintf(stderr, "wp copy stream not enabled (WP_EXPERT_COPY_STREAM=0?)\n");
        return 2;
    }
    ggml_backend_t canary_be = ggml_backend_cuda_init(0); // separate backend: its own stream
    if (canary_be == nullptr) {
        std::fprintf(stderr, "canary backend init failed\n");
        return 2;
    }
    // Idle extra backends (own streams) to mimic a process with many streams competing for queues.
    std::vector<ggml_backend_t> extra_be;
    for (int k = 0; k < extra_streams; ++k) {
        ggml_backend_t eb = ggml_backend_cuda_init(0);
        if (eb == nullptr) {
            std::fprintf(stderr, "extra stream backend %d init failed\n", k);
            return 2;
        }
        extra_be.push_back(eb);
    }
    ggml_wp_gate_host_set_wait_start(on_wait_start, nullptr);

    // Canary tensor.
    ggml_init_params cip = { 1u << 16, nullptr, true };
    ggml_context * cctx = ggml_init(cip);
    ggml_tensor * ct = ggml_new_tensor_1d(cctx, GGML_TYPE_I32, 1);
    ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(cctx, canary_be);
    if (cbuf == nullptr) {
        std::fprintf(stderr, "canary tensor alloc failed\n");
        return 2;
    }

    // Shared coherent words, the gate's host-side initializer (N floats), and the host-pinned page-in payload.
    words w{};
    w.raw = ggml_backend_cuda_host_alloc_coherent(8 * sizeof(uint64_t));
    float * page = (float *) ggml_backend_cuda_host_alloc_coherent(BYTES);
    void *  page_in = ggml_backend_cuda_host_alloc_coherent(page_bytes);
    if (w.raw == nullptr || page == nullptr || page_in == nullptr) {
        std::fprintf(stderr, "host-pinned allocation failed (GGML_CUDA_NO_PINNED set?)\n");
        return 2;
    }
    w.flag     = (uint64_t *) w.raw + 0;
    w.gen_done = (uint64_t *) w.raw + 1;
    w.fail     = (uint64_t *) w.raw + 2;
    w.consumed = (uint64_t *) w.raw + 3;
    for (int i = 0; i < N; ++i) {
        page[i] = (float) i * 0.25f - 512.0f;
    }
    for (size_t b = 0; b < page_bytes; ++b) {
        ((uint8_t *) page_in)[b] = (uint8_t) (b * 31u);
    }

    // Device destination for the page-in copy: separate from the gate tensor, page_bytes long.
    ggml_init_params pip = { 1u << 16, nullptr, true };
    ggml_context * pctx = ggml_init(pip);
    ggml_tensor * page_dst = ggml_new_tensor_1d(pctx, GGML_TYPE_I8, (int64_t) page_bytes);
    ggml_backend_buffer_t pbuf = ggml_backend_alloc_ctx_tensors(pctx, backend);
    if (pbuf == nullptr) {
        std::fprintf(stderr, "page-in tensor alloc failed (page-bytes=%zu)\n", page_bytes);
        return 2;
    }

    std::printf("test-wp-gate-stress mode=%s park=%d seconds=%d configs=%zu verbose=%d page_bytes=%zu extra_streams=%d\n",
                mode.c_str(), park, seconds, stalls.size(), g_verbose ? 1 : 0, page_bytes, extra_streams);

    int rc = 0;
    for (const int stall_ms : stalls) {
        // Quiescent between configs: nothing is in flight, so plain host writes to the coherent words are safe.
        std::memset(w.raw, 0, 8 * sizeof(uint64_t));
        g_host_waits.store(0);

        gate_graph g = build_graph(backend, w);
        ggml_backend_tensor_set(g.src, page, 0, BYTES);

        run_state r;
        r.backend  = backend;
        r.src      = g.src;
        r.page_in  = page_in;
        r.page_dst = page_dst;
        r.page_bytes = page_bytes;
        r.flag     = w.flag;
        r.mode     = mode;
        r.park     = park == 1;
        r.stall_ms = stall_ms;
        r.t_cfg    = clk::now();

        canary_result cres;
        std::atomic<bool> cstop{false};

        std::thread producer(producer_main, std::ref(r));
        std::thread canary(canary_main, canary_be, ct, std::ref(cstop), std::ref(cres));

        const auto deadline = clk::now() + std::chrono::seconds(seconds);
        compute_loop(r, g, w, deadline);

        r.stop.store(true, std::memory_order_release);
        producer.join();
        cstop.store(true, std::memory_order_release);
        canary.join();
        ggml_backend_synchronize(backend);

        // Drop the latch entry so the next config starts from generation 0.
        ggml_wp_gate_host_forget(w.flag);

        const uint64_t hip_errors = r.hip_errors.load();
        const bool canary_bad = cres.max_ms > CANARY_LIMIT_MS;
        std::printf("config mode=%s park=%d stall_ms=%d seconds=%d page_bytes=%llu extra_streams=%d gates=%llu "
                    "timeouts=%llu host_wait_starts=%llu canary_samples=%llu canary_max_ms=%.2f hip_errors=%llu%s\n",
                    mode.c_str(), park, stall_ms, seconds, (unsigned long long) page_bytes, extra_streams,
                    (unsigned long long) r.gates.load(), (unsigned long long) r.timeouts.load(),
                    (unsigned long long) g_host_waits.load(),
                    (unsigned long long) cres.samples, cres.max_ms, (unsigned long long) hip_errors,
                    (hip_errors > 0 || canary_bad) ? "  FAIL" : "");
        if (hip_errors > 0) {
            std::fprintf(stderr, "  HIP/ggml errors: %llu\n", (unsigned long long) hip_errors);
            rc = 1;
        }
        if (canary_bad) {
            std::fprintf(stderr, "  canary max %.2f ms exceeds %.0f ms\n", cres.max_ms, CANARY_LIMIT_MS);
            rc = 1;
        }

        free_graph(g);
    }

    ggml_backend_buffer_free(pbuf);
    ggml_free(pctx);
    ggml_backend_buffer_free(cbuf);
    ggml_free(cctx);
    ggml_backend_cuda_host_free_coherent(w.raw);
    ggml_backend_cuda_host_free_coherent(page);
    ggml_backend_cuda_host_free_coherent(page_in);
    for (ggml_backend_t eb : extra_be) {
        ggml_backend_free(eb);
    }
    ggml_backend_free(canary_be);
    ggml_backend_free(backend);
    return rc;
}

#endif // GGML_USE_HIP
