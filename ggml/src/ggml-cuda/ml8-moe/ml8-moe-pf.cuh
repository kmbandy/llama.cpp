// ml8-moe-pf.cuh -- staging-region lookahead prefetch, internal shared state (HIP only).
// The public API and hook signatures are in ggml/include/ggml-cuda-ml8-pf.h. This header is shared by
// ml8-moe-pf.cu (bind, pf-stream kernels, graph, API, boundary) and ml8-moe-pf-hooks.cu (node_begin / node_end).
#pragma once

#ifndef GGML_CUDA_ML8_PF_INTERNAL
#define GGML_CUDA_ML8_PF_INTERNAL
#endif

#include "ggml-cuda-ml8-pf.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace ml8_pf {

constexpr int kTpb    = 256;    // threads per block for pf kernels
constexpr int kMaxAs  = 1024;   // expert count cap

// Per-candidate copy progress of the source layer currently being copied (reset by the select kernel).
struct cand_prog {
    uint32_t chunks_total;   // chunks over the three roles of this candidate
    uint32_t chunks_done;    // incremented (after a fence) by each block that finished a chunk
    uint32_t aborted;        // set once by the first block that saw the gate closed
    uint32_t pad;
};

// Device-side view of the module, passed by value to every kernel (pf stream and hooks).
struct dev_ctx {
    const uint64_t * armed;       // host-mapped generation word (device view); 0 = disarmed
    uint64_t *       stats;       // u64 [ML8_PF_STATS_N]
    int32_t *        rows;        // I32 [2n]: rows[M] = rows captured in x_slot[M] (0 = skipped); rows[n+M] = node_begin grid counter
    cand_prog *      prog;        // [ML8_PF_MAX_N] progress of the current source layer's candidates
    uint64_t *       gen_cur;     // u64: generation the pf program latched at its first kernel this step
    ml8_pf_timeout * tmo_ring;    // [ML8_PF_TIMEOUT_RING]
    uint64_t *       tmo_count;   // total timeouts
    long long        spin_ticks;  // SPIN_MS in wall_clock64 ticks
    float            min_p;
    int32_t          N;
    int32_t          copy_wg;
    int32_t          no_publish;
    int32_t          n;           // bound descriptors
    uint32_t         wts_dev;     // physical device ordinal for WTS stamps
    void *           wts_ring;    // wp_wts_rec * (nullptr when WP_WAIT_TS_FILE is off)
    uint32_t *       wts_ctr;
};

// Host-side module state. One instance (g_state), guarded by mu() for bind/launch/boundary/stats.
// The hooks read it without the lock: bind must not run concurrently with a compute capture or replay.
struct state {
    bool                 bound      = false;
    int                  device     = -1;     // physical ordinal
    hipStream_t          stream     = nullptr; // dedicated pf stream (created with hipStreamCreateWithPriority)
    hipGraphExec_t       exec       = nullptr;
    hipGraphExec_t       restore_exec = nullptr;   // boundary: memset(restored) + pf_restore_kernel, captured at bind
    uint64_t             bind_gen   = 0;
    uint64_t             built_gen  = 0;
    int                  n          = 0;
    int                  n_as       = 0;
    int                  n_embd     = 0;
    ml8_pf_params        params     = {};
    ml8_pf_layer_desc *  dd         = nullptr;   // device copy of the descriptors [n]
    std::vector<ml8_pf_layer_desc> hd;           // host copy (same pointers)
    dev_ctx              ctx        = {};
    std::vector<void *>  owned;                  // device allocations owned by bind
    std::unordered_map<const void *, int> layer_of_key;
};

state &      g();      // leaked singleton
std::mutex & mu();
int          layer_of(const void * key);   // -1 if unbound or unknown key (lock-free read; see state)

// Device helpers shared by both translation units.
__device__ __forceinline__ uint64_t gate_gen(uint64_t w)   { return w >> 2; }
__device__ __forceinline__ uint64_t armed_load(const dev_ctx & c) {
    return __hip_atomic_load(c.armed, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ void stat_add(const dev_ctx & c, int slot, uint64_t v) {
    atomicAdd((unsigned long long *) (c.stats + slot), (unsigned long long) v);
}

}  // namespace ml8_pf
