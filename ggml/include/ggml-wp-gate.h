#pragma once

// Host-side latch for GGML_CUDA_FLAG_GATE_MODE=host (GGML_OP_WP_FLAG_GATE, HIP).
//
// In host mode the gate is a hipLaunchHostFunc callback on the compute stream, not a resident kernel. The
// callback waits on a host latch keyed by the gate's flag word, and the copy kernel that follows it is a plain
// copy. The callback returns when latch >= expect, where expect = (*gen_done) + 1 is read when the callback runs.
// On timeout (GGML_CUDA_FLAG_GATE_HOST_TIMEOUT_MS, default 250) it stores the usual fail word into the gate's
// fail pointer and returns, so the copy still runs. The fail word encoding is the same as the device modes:
//   bit63 | (expect << 32) | (observed latch & 0xffffffff).
//
// Producer contract: publish a generation only after the page copies for it have completed on the copy stream
// (e.g. ggml_backend_cuda_wp_copy_stream_record_event + host event wait), then call release(flag, generation).
// Calls are safe from any host thread, before or after the gate is enqueued. The latch is monotonic:
// release() keeps max(latch, generation), so a late or duplicate release is harmless.
//
// Keying: the key is the uint64 flag pointer that was passed to ggml_wp_flag_gate(). It must be the same
// address. Entries are created on demand and never freed unless ggml_wp_gate_host_forget() is called.

#include "ggml-backend.h"  // GGML_BACKEND_API

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Raise the latch for `flag` to at least `generation` and wake any gate waiting on it.
GGML_BACKEND_API void ggml_wp_gate_host_release(const void * flag, uint64_t generation);

// Called on the HIP host-callback thread when a host gate begins waiting on `flag` (before it blocks), with the
// generation it waits for. Must not block and must not call HIP. Process-wide, set once. Pass NULL to clear.
typedef void (*ggml_wp_gate_wait_start_fn)(void * user, const void * flag, uint64_t expect);
GGML_BACKEND_API void ggml_wp_gate_host_set_wait_start(ggml_wp_gate_wait_start_fn fn, void * user);

// Drop the latch entry for `flag`. Only call when no host gate on that flag is queued or running. A gate that
// already holds the entry keeps it alive safely.
GGML_BACKEND_API void ggml_wp_gate_host_forget(const void * flag);

// True when GGML_CUDA_FLAG_GATE_MODE=host (same parse as ggml_cuda_flag_gate_mode_get, read once). False on non-HIP.
GGML_BACKEND_API bool ggml_wp_gate_host_mode(void);

// Startup self-test helper (HIP): enqueues a host sleep of `ms` on the backend's compute stream and returns at once.
// False if the backend is not CUDA/HIP or the enqueue failed.
GGML_BACKEND_API bool ggml_wp_gate_compute_blocker(ggml_backend_t backend, int ms);

#ifdef __cplusplus
}
#endif
