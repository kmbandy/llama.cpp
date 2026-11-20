#include "wait-add.cuh"
#include "wp-wts.cuh"
#include "wp-flag-gate.cuh"   // ggml_cuda_flag_gate_mode / backoff (GGML_CUDA_FLAG_GATE_MODE)

#if defined(GGML_USE_HIP)

#include <thread>
#include <chrono>
#include <cstdio>
#include <unistd.h>

// ---- WP_WAIT_TS_FILE=<path> (debug, default off): per-call GPU wall-clock stamps of k_wait_add's spin -- t_enter (the
// spine reached the wait) and t_ok (the expert result's flag was seen). Thread 0 writes one record to a host-mapped ring;
// a host thread dumps "WTS dev seq t_enter t_ok" lines to <path>.<pid>. No host sync, no extra launches.
struct wp_wts_state { wp_wts_rec * ring = nullptr; uint32_t * dctr[k_wp_wts_ndev] = {}; std::string path; };
static wp_wts_state * wp_wts() {
    static wp_wts_state * st = [] () -> wp_wts_state * {
        const char * f = std::getenv("WP_WAIT_TS_FILE");
        if (f == nullptr || f[0] == '\0') return nullptr;
        auto * s = new wp_wts_state();
        s->path = std::string(f) + "." + std::to_string((long long) getpid());
        const size_t bytes = sizeof(wp_wts_rec) * (size_t) k_wp_wts_cap * k_wp_wts_ndev;
        if (hipHostMalloc((void **) &s->ring, bytes, hipHostMallocMapped | hipHostMallocPortable) != hipSuccess) {
            fprintf(stderr, "WP_WAIT_TS: host alloc failed\n"); return nullptr;
        }
        memset(s->ring, 0, bytes);
        int ndev = 0; (void) hipGetDeviceCount(&ndev);
        int prev = 0; (void) hipGetDevice(&prev);
        for (int d = 0; d < ndev && d < k_wp_wts_ndev; ++d) {
            (void) hipSetDevice(d);
            if (hipMalloc((void **) &s->dctr[d], sizeof(uint32_t)) == hipSuccess) (void) hipMemset(s->dctr[d], 0, sizeof(uint32_t));
        }
        (void) hipSetDevice(prev);
        std::thread([s] {
            FILE * out = fopen(s->path.c_str(), "w");
            uint64_t cur[k_wp_wts_ndev] = {};
            for (;;) {
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                for (int d = 0; d < k_wp_wts_ndev; ++d) {
                    for (;;) {
                        wp_wts_rec * r = &s->ring[(size_t) d * k_wp_wts_cap + (cur[d] % k_wp_wts_cap)];
                        if (__atomic_load_n(&r->valid, __ATOMIC_ACQUIRE) != (uint32_t) (cur[d] + 1)) break;
                        if (out) fprintf(out, "WTS %d %llu %llu %llu\n", d, (unsigned long long) cur[d],
                                         (unsigned long long) r->t_enter, (unsigned long long) r->t_ok);
                        ++cur[d];
                    }
                }
                if (out) fflush(out);
            }
        }).detach();
        fprintf(stderr, "WP_WAIT_TS: -> %s\n", s->path.c_str());
        return s;
    }();
    return st;
}
void wp_wait_ts_init() { (void) wp_wts(); }
void wp_wts_dev(int dev, wp_wts_rec ** ring, uint32_t ** ctr) {
    wp_wts_state * s = wp_wts();
    if (s == nullptr || dev < 0 || dev >= k_wp_wts_ndev) { *ring = nullptr; *ctr = nullptr; return; }
    *ring = s->ring + (size_t) dev * k_wp_wts_cap; *ctr = s->dctr[dev];
}

// Device-side consume of a remote expert-dispatch partial.
//
// Handshake (validated by /tmp/flagprobe on the 9070XT: 40k iterations, 0
// mismatches): the host writes the slot data, issues a release fence and then
// release-stores ctrl->flag = ctrl->expect. This kernel is enqueued BEFORE the
// data exist, spins with a system-scope acquire load on ctrl->flag, and then
// reads the slot with non-temporal loads (never a stale cache line).
//
// `expect` is read from host-pinned memory at RUN time, not passed as a kernel
// argument, so a captured HIP graph replays correctly: the only things baked
// into the graph are the (persistent) pointers.
//
// Arithmetic: one fp32 add per element, dst = a + slot -- identical to
// ggml_add(a, slot), no contraction possible.
static __global__ void k_wait_add(
        const float * __restrict__ a, const float * slot, float * __restrict__ dst,
        const int64_t n, ggml_wait_ctrl * ctrl, const long long timeout_ticks, const bool backoff,
        wp_wts_rec * wts_ring, uint32_t * wts_ctr, const uint32_t wts_dev) {
    __shared__ int ok;
    if (ctrl != nullptr) {
        if (threadIdx.x == 0) {
            const uint64_t expect = __hip_atomic_load(&ctrl->expect, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            const long long t0 = wall_clock64();
            uint32_t spins = 0;
            ok = 1;
            while (__hip_atomic_load(&ctrl->flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != expect) {
                if (wall_clock64() - t0 > timeout_ticks) {
                    __hip_atomic_store(&ctrl->fail, (uint64_t) 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    ok = 0;
                    break;
                }
                if (backoff) {   // sleep/cp mode: s_sleep backoff between system-scope polls; spin mode: none
                    ggml_cuda_flag_gate_backoff(spins);
                }
            }
            if (wts_ring != nullptr && blockIdx.x == 0) {   // one record per call
                wp_wts_stamp(wts_ring, wts_ctr, wts_dev | (WP_WTS_WAIT << 8), (uint64_t) t0, (uint64_t) wall_clock64());
            }
        }
        __syncthreads();
    } else {
        ok = 1;
    }
    const bool good = ok != 0;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float v = good ? __builtin_nontemporal_load(slot + i) : 0.0f;
        dst[i] = a[i] + v;
    }
}

// Consumed ack (WP_WAIT_RING_SLOTS): after k_wait_add has read the slot, publish the epoch it consumed in
// ctrl->pad[2] (host-mapped, system-scope release). The host reuses a ring slot only after this word reaches the
// epoch of its previous use. Single thread, launched after k_wait_add on the same stream, so every slot read has
// completed. expect is read at run time (HIP-graph safe, no baked epoch).
static __global__ void k_wait_ack(ggml_wait_ctrl * ctrl) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const uint64_t expect = __hip_atomic_load(&ctrl->expect, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&ctrl->pad[2], expect, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

static long long wait_add_ticks_per_ms(int device) {
    static long long cache[16] = {};
    if (device >= 0 && device < 16 && cache[device] != 0) {
        return cache[device];
    }
    int khz = 0;
    if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device) != hipSuccess || khz <= 0) {
        (void) hipGetLastError();
        khz = 100000; // 100 MHz constant wall clock (gfx9/gfx12)
    }
    if (device >= 0 && device < 16) {
        cache[device] = khz;
    }
    return khz; // kHz == ticks per millisecond
}

void ggml_cuda_op_wait_add(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(dst));

    const float *    slot = nullptr;
    ggml_wait_ctrl * ctrl = nullptr;
    int32_t timeout_ms = 0;
    memcpy(&slot, (const char *) dst->op_params, sizeof(void *));
    memcpy(&ctrl, (const char *) dst->op_params + sizeof(void *), sizeof(void *));
    memcpy(&timeout_ms, (const char *) dst->op_params + 2*sizeof(void *), sizeof(int32_t));

    const int64_t n = ggml_nelements(dst);
    const int block = 256;
    const int grid  = (int) std::min<int64_t>((n + block - 1) / block, 64);
    // HIP calls take the PHYSICAL ordinal; ctx.device is a ggml (possibly virtual, GGML_CUDA_DEVICES) id. The device is
    // current here (graph compute calls ggml_cuda_set_device(ctx.device) first).
    int phys = 0;
    (void) hipGetDevice(&phys);
    const long long ticks = wait_add_ticks_per_ms(phys) * (long long) timeout_ms;
    // wait-add has no cp implementation; cp is treated as sleep. Only spin disables the backoff.
    const bool backoff = ggml_cuda_flag_gate_mode_get() != GGML_CUDA_FLAG_GATE_SPIN;
    wp_wts_state * s_wts = wp_wts();
    k_wait_add<<<grid, block, 0, ctx.stream()>>>(
        (const float *) src0->data, slot, (float *) dst->data, n, ctrl, ticks, backoff,
        (s_wts && phys < k_wp_wts_ndev) ? s_wts->ring + (size_t) phys * k_wp_wts_cap : nullptr,
        (s_wts && phys < k_wp_wts_ndev) ? s_wts->dctr[phys] : nullptr, (uint32_t) phys);
    if (ctrl != nullptr) {
        k_wait_ack<<<1, 1, 0, ctx.stream()>>>(ctrl);
    }
}

#else  // !GGML_USE_HIP

void ggml_cuda_op_wait_add(ggml_backend_cuda_context &, ggml_tensor *) {
    GGML_ABORT("GGML_OP_WAIT_ADD is HIP-only");
}
void wp_wait_ts_init() {}
void wp_wts_dev(int, wp_wts_rec ** ring, uint32_t ** ctr) { *ring = nullptr; *ctr = nullptr; }

#endif
