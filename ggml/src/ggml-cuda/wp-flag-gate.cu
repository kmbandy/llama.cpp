#include "wp-flag-gate.cuh"
#include "ggml-wp-gate.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>

// Host latch registry (ggml-wp-gate.h). Host-only C++, compiled for every backend, used only by GATE host mode.
struct wp_gate_latch {
    std::mutex              mu;
    std::condition_variable cv;
    uint64_t                gen = 0; // monotonic: max generation released so far
};

static std::mutex g_wp_gate_latch_mu;
static std::unordered_map<const void *, std::shared_ptr<wp_gate_latch>> g_wp_gate_latches;
static ggml_wp_gate_wait_start_fn g_wp_gate_wait_start      = nullptr;
static void *                     g_wp_gate_wait_start_user = nullptr;

static std::shared_ptr<wp_gate_latch> wp_gate_latch_get(const void * flag) {
    std::lock_guard<std::mutex> lock(g_wp_gate_latch_mu);
    std::shared_ptr<wp_gate_latch> & p = g_wp_gate_latches[flag];
    if (!p) {
        p = std::make_shared<wp_gate_latch>();
    }
    return p;
}

void ggml_wp_gate_host_release(const void * flag, uint64_t generation) {
    std::shared_ptr<wp_gate_latch> l = wp_gate_latch_get(flag);
    {
        std::lock_guard<std::mutex> lock(l->mu);
        if (generation > l->gen) {
            l->gen = generation;
        }
    }
    l->cv.notify_all();
}

void ggml_wp_gate_host_set_wait_start(ggml_wp_gate_wait_start_fn fn, void * user) {
    std::lock_guard<std::mutex> lock(g_wp_gate_latch_mu);
    g_wp_gate_wait_start      = fn;
    g_wp_gate_wait_start_user = user;
}

void ggml_wp_gate_host_forget(const void * flag) {
    std::lock_guard<std::mutex> lock(g_wp_gate_latch_mu);
    g_wp_gate_latches.erase(flag);
}

#if defined(GGML_USE_HIP)

// Spin-gate for the ring pager. The flag is written by the copy stream (hipStreamWriteValue64) after the layer's
// page copies, so the acquire load here orders the ring reads that follow this node. The expected generation is
// read at run time: expect = (system-scope acquire load of *gen_done) + 1, where *gen_done is incremented by the
// last consumer's SIGNAL node after each execution. Timeout latches *fail = 1 and the copy proceeds (the host
// checks the latch and aborts the step). Same timeout convention as wait-add.cu.
//
// Launched as a single block (see the dispatch): only thread 0 polls the flag; the other threads copy after the
// barrier. A resident waiter occupies one CU slot instead of up to 64.
//
// backoff (sleep mode, default): s_sleep between polls. !backoff is the pre-fix spin loop (GGML_CUDA_FLAG_GATE_MODE=spin).
static __global__ void k_wp_flag_gate(
        const uint32_t * __restrict__ src, uint32_t * __restrict__ dst, const int64_t nwords,
        const uint64_t * flag, const uint64_t * gen_done, uint64_t * fail, const long long timeout_ticks,
        const bool backoff) {
    __shared__ int ok;
    if (threadIdx.x == 0) {
        ok = 1;
        if (flag != nullptr) {
            const uint64_t expect = __hip_atomic_load(gen_done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) + 1;
            const long long t0 = wall_clock64();
            uint32_t spins = 0;
            // SYSTEM scope: the decode gate's flag is written by a DMA copy (hipMemcpyAsync), which does not
            // invalidate the GPU L2; an agent-scope load can keep hitting a stale line (seen live as gates that
            // time out forever after N steps). System scope bypasses L2 for this one word.
            while (__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < expect) {
                if (wall_clock64() - t0 > timeout_ticks) {
                    if (fail != nullptr) {
                        // Diagnostic encoding (nonzero): expect in the high 32 bits, last observed flag in the low 32.
                        const uint64_t seen = __hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                        __hip_atomic_store(fail, (expect << 32) | (seen & 0xffffffffull) | (1ull << 63),
                                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    }
                    ok = 0;
                    break;
                }
                if (backoff) {
                    ggml_cuda_flag_gate_backoff(spins);
                }
            }
        }
    }
    __syncthreads();
    (void) ok; // copy proceeds on timeout too; the latch is the failure signal
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < nwords; i += (int64_t) gridDim.x * blockDim.x) {
        dst[i] = src[i];
    }
}

// Plain word copy: the ids copy that follows a host-mode gate. No wait, no flag.
static __global__ void k_wp_flag_copy(const uint32_t * __restrict__ src, uint32_t * __restrict__ dst, const int64_t nwords) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < nwords; i += (int64_t) gridDim.x * blockDim.x) {
        dst[i] = src[i];
    }
}

// Consumer signal: one increment per consuming node, system-scope release so the host poller sees it after the
// node's reads of the ring slot have completed. If gen_done is non-NULL (last consumer of a layer in an execution),
// it is then incremented as well, after the consumed increment, so gen_done counts completed executions.
static __global__ void k_wp_flag_signal(uint64_t * consumed, uint64_t * gen_done) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        __hip_atomic_fetch_add(consumed, (uint64_t) 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        if (gen_done != nullptr) {
            __hip_atomic_fetch_add(gen_done, (uint64_t) 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

static long long wp_flag_gate_ticks_per_ms(int device) {
    static long long cache[16] = {};
    if (device >= 0 && device < 16 && cache[device] != 0) {
        return cache[device];
    }
    int khz = 0;
    if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device) != hipSuccess || khz <= 0) {
        (void) hipGetLastError();
        khz = 100000; // 100 MHz constant wall clock
    }
    if (device >= 0 && device < 16) {
        cache[device] = khz;
    }
    return khz;
}

// Timeout of a device gate: op_params timeout_ms is used as given. Unset (0 or less) takes the default. A flag that is
// still missing after the timeout latches *fail and the copy proceeds (the host aborts the step). Async decode gates
// clamp their own timeout in the provider.
static constexpr int32_t WP_FLAG_GATE_DEFAULT_TIMEOUT_MS = 2000;

static int32_t wp_flag_gate_timeout_ms(int32_t requested, bool spin) {
    if (spin || requested > 0) {
        return requested;
    }
    return WP_FLAG_GATE_DEFAULT_TIMEOUT_MS;
}

// Host-mode timeout: GGML_CUDA_FLAG_GATE_HOST_TIMEOUT_MS (read once), default 250 ms. The op's timeout_ms is not
// used in host mode. The host callback blocks the HIP callback thread for up to this long.
static std::chrono::milliseconds wp_gate_host_timeout() {
    static const std::chrono::milliseconds t = [] {
        const char * e = std::getenv("GGML_CUDA_FLAG_GATE_HOST_TIMEOUT_MS");
        const long v = e != nullptr ? std::strtol(e, nullptr, 10) : 0;
        return std::chrono::milliseconds(v > 0 ? v : 250);
    }();
    return t;
}

// State owned by one host-mode gate enqueue. Freed by wp_gate_host_fn.
struct wp_gate_host_state {
    std::shared_ptr<wp_gate_latch> latch;
    const uint64_t * gen_done;
    uint64_t *       fail;
    const void *     flag;
    std::chrono::milliseconds timeout;
};

// hipLaunchHostFunc callback. Must not call HIP. Waits on the latch until latch >= expect, where expect is read
// here (the stream has already retired every earlier node, so the SIGNAL increments are visible). On timeout it
// stores the fail word with a plain host store. The copy node that follows runs either way.
static void wp_gate_host_fn(void * ud) {
    std::unique_ptr<wp_gate_host_state> st(static_cast<wp_gate_host_state *>(ud));
    const uint64_t expect = __atomic_load_n(st->gen_done, __ATOMIC_ACQUIRE) + 1;

    ggml_wp_gate_wait_start_fn cb = nullptr;
    void * cb_user = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_wp_gate_latch_mu);
        cb      = g_wp_gate_wait_start;
        cb_user = g_wp_gate_wait_start_user;
    }
    if (cb != nullptr) {
        cb(cb_user, st->flag, expect);
    }

    bool     ok       = true;
    uint64_t observed = 0;
    {
        std::unique_lock<std::mutex> lock(st->latch->mu);
        ok       = st->latch->cv.wait_for(lock, st->timeout, [&] { return st->latch->gen >= expect; });
        observed = st->latch->gen;
    }
    if (!ok && st->fail != nullptr) {
        // Same encoding as the device modes: bit63 | expect << 32 | observed.
        __atomic_store_n(st->fail, (expect << 32) | (observed & 0xffffffffull) | (1ull << 63), __ATOMIC_RELEASE);
    }
}

// ---- semaphore mode (GGML_CUDA_FLAG_GATE_MODE=semaphore) ----
// The gate is hipStreamWaitValue64(flag >= expect) on the stream: no resident kernel and no blocked host thread.
// The timeout has to start when the stream reaches the gate, not when it is enqueued, so a non-blocking callback
// placed before the wait arms a host watchdog. The watchdog is one thread with a deadline queue. At the deadline,
// if the flag is still short of expect, it latches the fail word (same encoding) and raises the flag to expect
// with a CAS, which releases the stream wait. The copy then runs as in the other modes.
//
// Caveat: the wait value is baked at enqueue. expect = *gen_done + 1 is read when the gate is enqueued, so this
// mode is correct only when the enqueue follows the previous execution's SIGNAL (a synchronized step). A pipeline
// that enqueues ahead of execution needs a different wait value source.
//
// Race: a gate that passes at the same instant as its deadline can still latch fail. Rare; treated as a timeout.
struct wp_sem_watch {
    uint64_t *   flag;
    uint64_t     expect;
    uint64_t *   fail;
};

using wp_sem_clock = std::chrono::steady_clock;
static std::mutex                                  g_sem_mu;
static std::condition_variable                     g_sem_cv;
static std::multimap<wp_sem_clock::time_point, wp_sem_watch> g_sem_q;
static std::once_flag                              g_sem_once;

static void wp_sem_fire(const wp_sem_watch & w) {
    const uint64_t cur = __atomic_load_n(w.flag, __ATOMIC_ACQUIRE);
    if (cur >= w.expect) {
        return; // the gate passed normally before the deadline
    }
    if (w.fail != nullptr) {
        __atomic_store_n(w.fail, (w.expect << 32) | (cur & 0xffffffffull) | (1ull << 63), __ATOMIC_RELEASE);
    }
    // Raise the flag to expect without ever lowering a newer value written by the producer.
    uint64_t c = cur;
    while (c < w.expect &&
           !__atomic_compare_exchange_n(w.flag, &c, w.expect, false, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {
    }
}

static void wp_sem_watchdog_main() {
    std::unique_lock<std::mutex> lock(g_sem_mu);
    for (;;) {
        g_sem_cv.wait(lock, [] { return !g_sem_q.empty(); });
        const wp_sem_clock::time_point next = g_sem_q.begin()->first;
        // Wake at `next`, or earlier if the queue head changed (a new arm with an earlier deadline).
        g_sem_cv.wait_until(lock, next, [next] {
            return g_sem_q.empty() || g_sem_q.begin()->first != next || g_sem_q.begin()->first <= wp_sem_clock::now();
        });
        const wp_sem_clock::time_point now = wp_sem_clock::now();
        while (!g_sem_q.empty() && g_sem_q.begin()->first <= now) {
            const wp_sem_watch w = g_sem_q.begin()->second;
            g_sem_q.erase(g_sem_q.begin());
            lock.unlock();
            wp_sem_fire(w);
            lock.lock();
        }
    }
}

struct wp_sem_arm_state {
    wp_sem_watch                 watch;
    std::chrono::milliseconds    timeout;
};

// hipLaunchHostFunc callback: does not block. Arms the watchdog for this gate at the moment the stream reaches it.
static void wp_sem_arm_fn(void * ud) {
    std::unique_ptr<wp_sem_arm_state> a(static_cast<wp_sem_arm_state *>(ud));
    std::call_once(g_sem_once, [] {
        std::thread(wp_sem_watchdog_main).detach();
    });
    {
        std::lock_guard<std::mutex> lock(g_sem_mu);
        g_sem_q.emplace(wp_sem_clock::now() + a->timeout, a->watch);
    }
    g_sem_cv.notify_one();
}

void ggml_cuda_op_wp_flag_gate(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    int32_t mode = 0;
    int32_t timeout_ms = 0;
    memcpy(&mode,       (const char *) dst->op_params + 0, sizeof(int32_t));
    memcpy(&timeout_ms, (const char *) dst->op_params + 4, sizeof(int32_t));

    if (mode == 1) { // SIGNAL
        uint64_t * consumed = nullptr;
        uint64_t * gen_done = nullptr;
        memcpy(&consumed, (const char *) dst->op_params + 8,  sizeof(void *));
        memcpy(&gen_done, (const char *) dst->op_params + 16, sizeof(void *));
        GGML_ASSERT(consumed != nullptr);
        k_wp_flag_signal<<<1, 1, 0, ctx.stream()>>>(consumed, gen_done);
        return;
    }

    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(src0 != nullptr && ggml_is_contiguous(src0) && ggml_is_contiguous(dst));
    GGML_ASSERT(src0->type == dst->type && ggml_nbytes(dst) % 4 == 0);

    const uint64_t * flag = nullptr;
    uint64_t *       gen_done = nullptr;
    uint64_t *       fail = nullptr;
    memcpy(&flag,     (const char *) dst->op_params + 8,  sizeof(void *));
    memcpy(&gen_done, (const char *) dst->op_params + 16, sizeof(void *));
    memcpy(&fail,     (const char *) dst->op_params + 24, sizeof(void *));
    GGML_ASSERT(gen_done != nullptr);

    const int64_t nwords = ggml_nbytes(dst) / 4;
    // cp mode is not implemented for GATE (see report: the expected generation is not known when this node is
    // enqueued on the decode path, and hipStreamWaitValue64 has no timeout/fail latch). Fall back to sleep.
    ggml_cuda_flag_gate_mode gmode = ggml_cuda_flag_gate_mode_get();
    if (gmode == GGML_CUDA_FLAG_GATE_CP) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr, "GGML_CUDA_FLAG_GATE_MODE=cp is not implemented for GGML_OP_WP_FLAG_GATE; using sleep\n");
        }
        gmode = GGML_CUDA_FLAG_GATE_SLEEP;
    }

    if (gmode == GGML_CUDA_FLAG_GATE_SEMAPHORE) {
        if (flag != nullptr) {
            // Wait value baked here (see the caveat above). Timeout uses the sleep-mode cap.
            const uint64_t expect = __atomic_load_n(gen_done, __ATOMIC_ACQUIRE) + 1;
            wp_sem_arm_state * a = new wp_sem_arm_state{
                wp_sem_watch{ const_cast<uint64_t *>(flag), expect, fail },
                std::chrono::milliseconds(wp_flag_gate_timeout_ms(timeout_ms, false)) };
            CUDA_CHECK(cudaLaunchHostFunc(ctx.stream(), wp_sem_arm_fn, a));
            if (hipStreamWaitValue64(ctx.stream(), (void *) flag, expect, hipStreamWaitValueGte, ~0ull) != hipSuccess) {
                GGML_ABORT("hipStreamWaitValue64 failed for WP_FLAG_GATE semaphore mode");
            }
        }
        const int block = 256;
        const int grid  = (int) std::min<int64_t>((nwords + block - 1) / block, 64);
        k_wp_flag_copy<<<grid, block, 0, ctx.stream()>>>((const uint32_t *) src0->data, (uint32_t *) dst->data, nwords);
        return;
    }

    if (gmode == GGML_CUDA_FLAG_GATE_HOST) {
        // No resident wait kernel: the stream parks in a host callback until the latch releases, then a plain
        // copy runs. A gate with no flag has nothing to wait for and only copies.
        if (flag != nullptr) {
            wp_gate_host_state * st = new wp_gate_host_state{
                wp_gate_latch_get(flag), gen_done, fail, flag, wp_gate_host_timeout() };
            // WP_ASYNC_GATE_DIAG: which stream (context, index, priority) the decode gate parks. Once per stream.
            ggml_cuda_wp_stream_register("gate_host", &ctx, ctx.device, ctx.curr_stream_no, ctx.stream());
            CUDA_CHECK(cudaLaunchHostFunc(ctx.stream(), wp_gate_host_fn, st));
        }
        const int block = 256;
        const int grid  = (int) std::min<int64_t>((nwords + block - 1) / block, 64);
        k_wp_flag_copy<<<grid, block, 0, ctx.stream()>>>((const uint32_t *) src0->data, (uint32_t *) dst->data, nwords);
        return;
    }

    // Device poll modes: one block, one polling thread (see k_wp_flag_gate).
    const bool spin = gmode == GGML_CUDA_FLAG_GATE_SPIN;
    // wall-clock query takes the PHYSICAL ordinal (ctx.device may be a virtual GGML_CUDA_DEVICES id); device is current here
    int phys_dev = 0;
    (void) hipGetDevice(&phys_dev);
    const long long ticks = wp_flag_gate_ticks_per_ms(phys_dev) *
                            (long long) wp_flag_gate_timeout_ms(timeout_ms, spin);
    const int block = 256;
    const int grid  = 1;
    k_wp_flag_gate<<<grid, block, 0, ctx.stream()>>>(
        (const uint32_t *) src0->data, (uint32_t *) dst->data, nwords, flag, gen_done, fail, ticks, !spin);
}

#else  // !GGML_USE_HIP

void ggml_cuda_op_wp_flag_gate(ggml_backend_cuda_context &, ggml_tensor *) {
    GGML_ABORT("GGML_OP_WP_FLAG_GATE is HIP-only");
}

#endif

bool ggml_wp_gate_host_mode(void) {
#if defined(GGML_USE_HIP)
    return ggml_cuda_flag_gate_mode_get() == GGML_CUDA_FLAG_GATE_HOST;
#else
    return false;
#endif
}

// ggml_wp_gate_compute_blocker is defined in ggml-cuda.cu (needs the complete ggml_backend type).
