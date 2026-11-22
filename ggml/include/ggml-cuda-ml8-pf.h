// Lookahead expert prefetch into a dedicated staging region (ml8 MoE path, R9700 local provider, DEVTABLE +
// WRITETHROUGH). POD declarations only. All device pointers are fixed for the provider lifetime (HIP graph capture safe).
//
// Protocol (source layer L predicts target layer M = L+1):
//   compute stream, node M begin : gate(M) closes state[M] for the armed generation, then (eligible nodes only) copies
//                                  x_M into x_slot[M]; then sig_begin[M] = (gen << 1) | skip.
//   pf stream, per L = 0..n-2    : spin(sig_begin[L]) -> logits(router of L+1 on x_slot[L]) -> select(top-N of L+1
//                                  with fill[L+1][e] == -1) -> spin(sig_end[L]) -> copy-all + per-expert publish.
//   publish (pf)                 : once every chunk of expert e is copied into stage_base[L+1][c], take the busy bit of
//                                  state[L+1] (only if not closed for gen), point tg/tu/td[L+1][e] at the staged copy,
//                                  append e to pub[L+1], release busy. Never touches fill, pool, vict or ctl.
//   compute stream, node M end   : (after the down GEMM) count used/unused/admitted/host reads over pub[M], point every
//                                  pub[M] entry back at home, pub_n[M] = 0; then sig_end[M] = gen << 1.
//   step boundary (host)         : ggml_backend_cuda_ml8_pf_boundary() drains the pf stream and restores anything left in
//                                  any pub list (safety net, counted), before the provider's table upload.
// Every bound layer runs both hooks every step, eligible or not (an ineligible node signals skip and still restores).
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ML8_PF_MAX_N       16     // candidates (staging slots) per target layer, cap
#define ML8_PF_MAX_ROWS    16     // decode/verify rows a node may carry and still be eligible
#define ML8_PF_CHUNK_BYTES 65536  // copy granularity; the gate is re-checked before every chunk

// Gate word state[M] (device u64): (gen << 2) | flags. "Open for gen g" = gen field < g, or gen field == g with no flags.
#define ML8_PF_GATE_CLOSED 1ull   // node M began for this generation: no publish may start
#define ML8_PF_GATE_BUSY   2ull   // a publisher of this generation is rewriting table entries (a few stores)

// Signal words sig_begin / sig_end (device u64): (gen << 1) | skip. skip (sig_begin only) = node M was not eligible
// (x not captured): the pf program skips the prediction for M+1. A spin for gen g waits for (value >> 1) == g.
#define ML8_PF_SIG_SKIP    1ull

// Stats block (device u64 [ML8_PF_STATS_N]), cumulative since bind.
#define ML8_PF_STATS_N            16
#define ML8_PF_STAT_CANDIDATES     0  // candidates selected (fill == -1, score >= MIN_P)
#define ML8_PF_STAT_PUBLISHED      1  // experts staged and published
#define ML8_PF_STAT_USED           2  // published and routed by the target node (node_end)
#define ML8_PF_STAT_UNUSED         3  // published, not routed
#define ML8_PF_STAT_ADMITTED       4  // published, routed, and admitted by write-through (fill >= 0 at node_end)
#define ML8_PF_STAT_ABORTED        5  // candidates not fully copied when the layer's copy ended (gate cut / not reached)
#define ML8_PF_STAT_REJECTED       6  // fully copied but publish refused (gate closed / stale generation)
#define ML8_PF_STAT_SKIP_LAYERS    7  // source layers skipped (sig_begin skip bit)
#define ML8_PF_STAT_TMO_BEGIN      8  // spin on sig_begin timed out
#define ML8_PF_STAT_TMO_END        9  // spin on sig_end timed out
#define ML8_PF_STAT_GATE_SPINS    10  // low 32 bits: gate backoff iterations on BUSY; high 32: forced closes (timeout)
#define ML8_PF_STAT_HOST_READS    11  // routed experts read from host at node_end time (tg[e] >= arena_bytes), all layers
#define ML8_PF_STAT_ROUTED        12  // routed experts at node_end, all bound layers
#define ML8_PF_STAT_SAFETY        13  // entries restored by ggml_backend_cuda_ml8_pf_boundary (must stay 0)
#define ML8_PF_STAT_WINDOW_MISS   14  // source layers where at least one candidate was aborted
#define ML8_PF_STAT_NODES         15  // node_end executions (bound layers x steps)

// Spin-timeout ring: last ML8_PF_TIMEOUT_RING timeouts.
#define ML8_PF_TIMEOUT_RING 32
struct ml8_pf_timeout {
    uint64_t gen;
    int32_t  layer;   // source layer L of the spin
    int32_t  which;   // 0 = sig_begin, 1 = sig_end
};

// One descriptor per bound layer M (index = position in the bound order, 0..n-1; layer M+1 is descriptor M+1).
// Own-table fields describe layer M as a prefetch target; predictor fields describe M as the source for M+1.
struct ml8_pf_layer_desc {
    // identity
    const void *    key;            // M's gate offset table device address (o_g->data, node src[4])

    // M as target: write-through state and offset tables (shared with wt_binding, never written by pf except tg/tu/td)
    const int64_t * fill;           // I64 [n_as]: -1 host and may fill (only these are staged), -2/-3/>=0 otherwise
    const int64_t * home;           // I64 [3][n_as]: in-place host-blob offsets per role (gate, up, down)
    int64_t *       tg;             // I64 [n_as] gate offset table (== key)
    int64_t *       tu;             // I64 [n_as] up offset table
    int64_t *       td;             // I64 [n_as] down offset table
    int64_t         role_off[3];    // byte offset of each role inside a slot (same as the write-through cache slots)
    int64_t         role_bytes[3];  // byte size of each role blob (positive multiples of 16)
    int64_t         stage_base[ML8_PF_MAX_N];  // arena-relative slot bases of M's staging buffer (parity M % 2), -1 unused
    uint64_t *      state;          // u64 gate word of M (ML8_PF_GATE_*); zero-initialized
    int32_t *       pub;            // I32 [ML8_PF_MAX_N] experts of M currently published (pointing at staging)
    int32_t *       pub_n;          // I32 count of pub entries
    uint64_t *      sig_begin;      // u64 written by node_begin(M)
    uint64_t *      sig_end;        // u64 written by node_end(M)

    // M as source for M+1 (unused for the last descriptor)
    void *          x_slot;         // bf16 [ML8_PF_MAX_ROWS][n_embd] private copy of x_M; may be NULL (bind allocates)
    const void *    w_next;         // bf16 [n_as][n_embd] router weights of layer M+1 (ffn_gate_inp); NULL for n-1
    float *         scratch;        // f32 [ML8_PF_MAX_ROWS][n_as] logits/probabilities; may be NULL (bind allocates)
    int32_t *       cand;           // I32 [ML8_PF_MAX_N] candidates for M+1, -1 padded; may be NULL (bind allocates)

    // shared
    const uint8_t * arena;          // arena base; blob(e, r) = arena + table entry (home entries >= arena_bytes = host)
    uint64_t        arena_bytes;    // device part of the arena: entries < arena_bytes are VRAM-resident
    int32_t         n_as;           // experts per layer (512)
    int32_t         n_embd;         // embedding width (2560), multiple of 8
};

struct ml8_pf_params {
    int32_t N;            // candidates per target layer, 1..ML8_PF_MAX_N; stage_base[0..N-1] must be valid (WP_LOCAL_PF_STAGE_N)
    float   MIN_P;        // minimum max-over-rows softmax probability, 0 disables
    int32_t SPIN_MS;      // pf spin timeout per wait (WP_LOCAL_PF_STAGE_SPIN_MS, default 20)
    int32_t COPY_WG;      // workgroups of the copy kernel (WP_LOCAL_PF_STAGE_COPY_WG)
    int32_t NO_PUBLISH;   // 1: copy fully but never publish (interference arm A2)
};

// Binds n descriptors (n >= 2) and the params. Allocates the NULL scratch fields and zeroes state/pub_n/sig words it
// owns or is given. armed_host: host-mapped u64 generation word (0 = disarmed). stats_dev: device u64 [ML8_PF_STATS_N].
// Device ordinals are physical (hipSetDevice). Returns 0 on success, nonzero (and logs) on error.
GGML_BACKEND_API int ggml_backend_cuda_ml8_pf_bind(const struct ml8_pf_layer_desc * descs, int n,
                                                   volatile uint64_t * armed_host, uint64_t * stats_dev,
                                                   const struct ml8_pf_params * params);

// Launches the captured per-step pf program on the dedicated pf stream after after_event (a ggml_backend_event_t
// cast to void *, may be NULL). If the event wait fails nothing is launched for that step.
GGML_BACKEND_API void ggml_backend_cuda_ml8_pf_launch(ggml_backend_t backend, void * after_event);

// Step boundary, called by the provider after the compute stream is synchronized and armed_host was set to 0:
// drains the pf stream, then scans every tg/tu/td entry of every layer M and restores to home any entry that points
// into M's staging slots [stage_base[c], stage_base[c] + slot_bytes) (counted in ML8_PF_STAT_SAFETY; pub lists are not
// trusted), clears the pub lists, zeroes the node_begin grid counters, and synchronizes. Returns the entries restored.
GGML_BACKEND_API int ggml_backend_cuda_ml8_pf_boundary(ggml_backend_t backend);

// Drains the pf stream and unbinds (frees every allocation bind made; hooks become no-ops). Call before freeing any
// memory a descriptor or bind argument points at, and only when no compute graph that captured the hooks will replay.
GGML_BACKEND_API void ggml_backend_cuda_ml8_pf_unbind(ggml_backend_t backend);

// Blocks until the pf stream is idle.
GGML_BACKEND_API void ggml_backend_cuda_ml8_pf_drain(ggml_backend_t backend);

// Copies the valid timeout entries (oldest first) to out[]. Returns the count.
GGML_BACKEND_API int ggml_backend_cuda_ml8_pf_timeouts(ggml_backend_t backend,
                                                       struct ml8_pf_timeout out[ML8_PF_TIMEOUT_RING]);

// Copies the stats block to out[ML8_PF_STATS_N] (zeros when unbound).
GGML_BACKEND_API void ggml_backend_cuda_ml8_pf_stats(ggml_backend_t backend, uint64_t out[ML8_PF_STATS_N]);

#ifdef __cplusplus
}
#endif

// ---- internal to ggml-cuda ------------------------------------------------------------------------------------
#ifdef GGML_CUDA_ML8_PF_INTERNAL
#ifdef __cplusplus
extern "C" {
#endif

// Node start (before the route, host_first and wt_arm). For every bound key, eligible or not: one fused launch that
// gates M, copies x (F32 [T][n_embd] contiguous) into x_slot[M] when elig, and writes sig_begin[M].
// No-op when key is unbound. elig = 0 forces the skip bit (x may be NULL then).
GGML_BACKEND_API void ml8_pf_node_begin(const void * key, const void * x, int T, int elig, void * stream);

// After the node's down GEMM, for every bound key: one fused launch that counts over pub[M] using the route offsets
// off (I32 [n_as + 1], rows of expert e = off[e+1] - off[e]), restores pub[M] to home, clears pub_n[M], and writes
// sig_end[M]. No-op when key is unbound.
GGML_BACKEND_API void ml8_pf_node_end(const void * key, const int32_t * off, void * stream);

#ifdef __cplusplus
}
#endif
#endif  // GGML_CUDA_ML8_PF_INTERNAL
