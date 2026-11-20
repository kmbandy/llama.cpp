#pragma once

#include "common.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>

// GGML_OP_WP_FLAG_GATE (HIP only). mode GATE: read expect = *gen_done + 1 at run time, wait on a uint64 epoch
// flag (written by the copy stream or host DMA) until it reaches expect, then copy src -> dst. mode SIGNAL:
// atomically add 1 to a host-pinned consumed counter (and to gen_done, if non-NULL) after the preceding work on
// this stream. See ggml_wp_flag_gate() / ggml_wp_flag_signal().
void ggml_cuda_op_wp_flag_gate(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

#if defined(GGML_USE_HIP)

// GGML_CUDA_FLAG_GATE_MODE (read once) selects how the HIP flag waits in wp-flag-gate.cu and wait-add.cu poll:
//   sleep (default): poll with s_sleep backoff between system-scope loads. GATE timeout is capped (see .cu).
//   spin:            pre-fix behaviour: tight system-scope load loop with no sleep. A/B comparison only.
//   cp:              requested hipStreamWaitValue64 wait. Not implemented: falls back to sleep (see .cu).
//   host:            GATE only. hipLaunchHostFunc waits on a host latch (ggml-wp-gate.h); no resident gate
//                    kernel, so the copy queue never sits behind a spinning kernel. Other users (wait-add) treat
//                    it as sleep.
//   semaphore:       GATE only. hipStreamWaitValue64(GTE) on the flag (no resident kernel, no blocked host thread).
//                    A non-blocking callback arms a host watchdog when the stream reaches the gate; the watchdog
//                    latches the fail word and releases the wait at the timeout. Other users treat it as sleep.
enum ggml_cuda_flag_gate_mode {
    GGML_CUDA_FLAG_GATE_SLEEP     = 0,
    GGML_CUDA_FLAG_GATE_CP        = 1,
    GGML_CUDA_FLAG_GATE_SPIN      = 2,
    GGML_CUDA_FLAG_GATE_HOST      = 3,
    GGML_CUDA_FLAG_GATE_SEMAPHORE = 4,
};

static inline ggml_cuda_flag_gate_mode ggml_cuda_flag_gate_mode_get() {
    static const ggml_cuda_flag_gate_mode mode = [] {
        const char * e = std::getenv("GGML_CUDA_FLAG_GATE_MODE");
        if (e == nullptr || e[0] == '\0' || std::strcmp(e, "sleep") == 0) {
            return GGML_CUDA_FLAG_GATE_SLEEP;
        }
        if (std::strcmp(e, "cp") == 0) {
            return GGML_CUDA_FLAG_GATE_CP;
        }
        if (std::strcmp(e, "spin") == 0) {
            return GGML_CUDA_FLAG_GATE_SPIN;
        }
        if (std::strcmp(e, "host") == 0) {
            return GGML_CUDA_FLAG_GATE_HOST;
        }
        if (std::strcmp(e, "semaphore") == 0) {
            return GGML_CUDA_FLAG_GATE_SEMAPHORE;
        }
        std::fprintf(stderr, "GGML_CUDA_FLAG_GATE_MODE=%s unknown (sleep|cp|spin|host|semaphore), using sleep\n", e);
        return GGML_CUDA_FLAG_GATE_SLEEP;
    }();
    return mode;
}

// One backoff step inside a flag poll loop. s_sleep escalates 1 -> 8 -> 127 (x64 clocks) as n grows, so a waiting
// wave stops issuing back-to-back system-scope loads. The caller owns n (starts at 0, saturates).
static __device__ __forceinline__ void ggml_cuda_flag_gate_backoff(uint32_t & n) {
#if defined(__HIP_DEVICE_COMPILE__)
    if (n < 16) {
        __builtin_amdgcn_s_sleep(1);
    } else if (n < 64) {
        __builtin_amdgcn_s_sleep(8);
    } else {
        __builtin_amdgcn_s_sleep(127);
    }
#endif
    if (n < 0xffffffffu) {
        ++n;
    }
}

#endif // GGML_USE_HIP
