#pragma once
// GGML_HIP_XGATE (build option, default OFF). Without it XGATE_SCOPE() is empty.
#if defined(GGML_USE_HIP) && defined(GGML_HIP_XGATE)
#include <hip/hip_runtime.h>
// xgate.cuh: on-GPU ordering for kernels whose AQL barrier bit is cleared by libxgate.so (HSA_TOOLS_LIB).
// Put XGATE_SCOPE(); as the FIRST statement of a kernel listed in libxgate's XGATE_KERNELS. The tool copies the kernarg segment behind a 16-byte gate block {self, ctl | 20-bit seq}. Entry: wait
// until the previous gated kernel on this queue has published seq-1, then agent-scope acquire. Exit (RAII, so it
// also runs on early returns, once per divergent exit path): agent-scope release, add the exiting lanes to the
// per-queue thread count; the lane that completes the grid resets the count and publishes seq.
// No valid gate block (tool absent/disabled): no-op.

#define XGATE_SEQ_BITS 20u
#define XGATE_SEQ_MASK ((1u << XGATE_SEQ_BITS) - 1u)

// XGATE_DEBUG: gate block is 32 bytes {self, ctl|seq, dbg, kernel_object}; protocol violations are appended to the
// host-visible dbg buffer (written only on a violation): {kind, seq, seen, old, n, total, kernel_object}.
//   kind 1: at the gate the published value is not exactly seq-1 (someone published ahead / out of order)
//   kind 2: the finished-thread count overshoots the grid total (double count / foreign counts)
//   kind 3: at publish the value being replaced is not seq-1
struct xgate_dbg_rec { unsigned kind, seq, seen, old, n, total; unsigned long long ko; };
struct xgate_dbg_buf { unsigned cnt, pad[31]; xgate_dbg_rec rec[4096]; };
#ifdef XGATE_DEBUG
#define XGATE_GB 4
#else
#define XGATE_GB 2
#endif

// F1: monotonic publish. Advance ctl[0] to seq only if seq is ahead of the current value (modular compare), so a
// stale or duplicated seq can never move the published counter backwards.
__device__ __forceinline__ void xgate_pub_max(unsigned *c, unsigned seq) {
  unsigned cur = __hip_atomic_load(c, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  while (cur != seq && ((seq - cur) & XGATE_SEQ_MASK) < (1u << (XGATE_SEQ_BITS - 1))) {
    if (__hip_atomic_compare_exchange_strong(c, &cur, seq, __ATOMIC_RELEASE, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) break;
  }
}

template <bool SINV> struct xgate_scope_t {
  unsigned *ctl;   // ctl[0] = published seq, ctl[32] = finished-thread count (separate 128 B lines)
  unsigned seq;
#ifdef XGATE_DEBUG
  xgate_dbg_buf *dbg; unsigned long long ko;
  __device__ __forceinline__ void rec(unsigned kind, unsigned seen, unsigned old, unsigned n, unsigned total) {
    const unsigned i = __hip_atomic_fetch_add(&dbg->cnt, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    if (i < 4096) { xgate_dbg_rec r{kind, seq, seen, old, n, total, ko}; dbg->rec[i] = r; }
    __threadfence_system();
  }
#endif
  __device__ __forceinline__ xgate_scope_t() {
    // gate block = 16 bytes right before the kernarg segment: {self kernarg address, ctl | seq}; only trusted
    // when self matches this dispatch's kernarg pointer (libxgate placed a private kernarg copy).
    const uint64_t *ka = (const uint64_t *) __builtin_amdgcn_kernarg_segment_ptr();
    // never read across a page start: a runtime kernarg buffer may begin exactly there (libxgate copies never do)
    if (((uintptr_t) ka & 0xFFF) < 8 * XGATE_GB) { ctl = nullptr; return; }
    const uint64_t self = ka[-XGATE_GB], r = ka[-XGATE_GB + 1];
#ifdef XGATE_DEBUG
    dbg = (xgate_dbg_buf *) (uintptr_t) ka[-2]; ko = ka[-1];
#endif
    if (self != (uint64_t) (uintptr_t) ka) { ctl = nullptr; return; }
    ctl = (unsigned *) (uintptr_t) (r & ~(uint64_t) XGATE_SEQ_MASK);
    seq = (unsigned) (r & XGATE_SEQ_MASK);
    if (ctl == nullptr) return;
    const unsigned prev = (seq - 1u) & XGATE_SEQ_MASK;
    if (__lane_id() == 0) {
      // done when published seq is at or past prev (modular, run-ahead is far below 2^19)
      while (((__hip_atomic_load(&ctl[0], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - prev) & XGATE_SEQ_MASK) >= (1u << (XGATE_SEQ_BITS - 1))) {
        __builtin_amdgcn_s_sleep(1);
      }
#ifdef XGATE_DEBUG
      const unsigned seen = __hip_atomic_load(&ctl[0], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      if (seen != prev) rec(1, seen, 0, 0, 0);
#endif
    }
    __builtin_amdgcn_wave_barrier();
    // the packet's own acquire ran at LAUNCH (before the predecessor finished). Kernels that read a predecessor's
    // output through SCALAR loads (uniform indices/ids) need the scalar cache invalidated too (XGATE_SCOPE_SINV);
    // it is not free on the TB3 card: the kernarg lines (host memory) are refetched afterwards.
    if (SINV) __builtin_amdgcn_s_dcache_inv();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
  }
  __device__ __forceinline__ ~xgate_scope_t() {
    if (ctl == nullptr) return;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    const uint64_t act = __builtin_amdgcn_read_exec();
    const unsigned n = (unsigned) __popcll(act);
    if (__lane_id() == (unsigned) (__ffsll((long long) act) - 1)) {
      const unsigned total = gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
      const unsigned old = __hip_atomic_fetch_add(&ctl[32], n, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#ifdef XGATE_DEBUG
      if (old + n > total) rec(2, 0, old, n, total);
#endif
      if (old + n == total) {
#ifdef XGATE_DEBUG
        const unsigned cur = __hip_atomic_load(&ctl[0], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (cur != ((seq - 1u) & XGATE_SEQ_MASK)) rec(3, cur, old, n, total);
#endif
        __hip_atomic_store(&ctl[32], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        xgate_pub_max(&ctl[0], seq);
      }
    }
  }
};
#define XGATE_SCOPE() xgate_scope_t<true> _xgate_scope_guard   // = the build measured in swLB2 (39.3)
#define XGATE_SCOPE_SINV() xgate_scope_t<true> _xgate_scope_guard
#define XGATE_SCOPE_NOINV() xgate_scope_t<false> _xgate_scope_guard   // no scalar-cache invalidate: only for per-lane vector loads

#else
#define XGATE_SCOPE() do {} while (0)
#define XGATE_SCOPE_SINV() do {} while (0)
#define XGATE_SCOPE_NOINV() do {} while (0)
#endif
