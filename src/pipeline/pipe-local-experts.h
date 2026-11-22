#pragma once

// Local expert provider: the spine-side owner of the routed experts this process computes itself
// (WP_LOCAL_EXPERT_OWNER). The graph builder reads the device tensors below as leaf inputs of a
// GGML_OP_ML8_MOE_FFN_MASKED node per MoE layer; the provider allocates them, never the graph.

#include "ggml.h"
#include "ggml-backend.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace pipe_local_experts {

// WP_ASYNC_ISSUE_DECODE: set by the dispatcher's poller around its decode-publish prepare + prepare_signal. The
// provider then orders that prepare's page-in waits, offset tables and gate flag on its copy stream (the compute
// stream already holds the spinning gate). A runtime flag, not a build-time one: reused graphs never rebind gates.
inline thread_local bool tl_async_decode_prepare = false;

// WP_ASYNC_ISSUE_DECODE startup self-test (wp_local_provider): set when the WP copy stream is serialized behind compute
// work. The dispatcher then stops building decode publishes for the session (async_issue_decode_on() reads it).
inline std::atomic<bool> g_async_decode_blocked{ false };

// Origin of the prepare being made on this thread. Diagnostics only (WP_ASYNC_GATE_DIAG): the provider stores it with
// each live prepare and dumps live counts by origin and layer when a prepare fails.
enum prep_origin : int {
    PREP_SYNC_CPU      = 0,   // compute_issue_impl / CPU issue path (released by a CPU wait or the end_decode backstop)
    PREP_DECODE_EARLY  = 1,   // poller decode publish, released by the early-release sweep
    PREP_DECODE_PINKEY = 2,   // poller decode publish, released by the next prepare of (layer, slot) or end_decode
    PREP_ORIGIN_COUNT  = 3,
};
inline thread_local int tl_prep_origin = PREP_SYNC_CPU;

// Offset-table sets per layer and context: one per issue op that can be pending at once. Capacity limits, not
// model shapes: row groups are capped at 4 (WP_SPINE_ROW_GROUPS) and dispatch chunks at 2 (WP_DISPATCH_CHUNKS).
constexpr int k_offset_groups = 4;
constexpr int k_offset_chunks = 2;
constexpr int k_offset_slots  = k_offset_groups * k_offset_chunks;
// Concurrent contexts (server --pipeline-streams N) sharing the one provider. Each dispatcher owns a block of
// k_offset_slots slots: provider slot = ctx_base * k_offset_slots + offset_slot(group, chunk).
constexpr int k_max_contexts       = 4;
constexpr int k_total_offset_slots = k_max_contexts * k_offset_slots;

// Process-wide context-base registry. acquire returns the lowest free base (0 for a single context); release
// frees it. When all bases are taken the base wraps (shared tables: only safe if those contexts do not overlap).
inline std::mutex & ctx_base_mutex() { static std::mutex m; return m; }
inline unsigned & ctx_base_mask() { static unsigned v = 0; return v; }
// True once a second dispatcher has ever acquired a base (more than one context shares the provider).
inline std::atomic<bool> & multi_context_flag() { static std::atomic<bool> f{ false }; return f; }
inline bool multi_context_seen() { return multi_context_flag().load(std::memory_order_relaxed); }
inline int acquire_ctx_base() {
    std::lock_guard<std::mutex> lock(ctx_base_mutex());
    if (ctx_base_mask() != 0) {
        multi_context_flag().store(true, std::memory_order_relaxed);
    }
    static unsigned wrap = 0;
    for (int i = 0; i < k_max_contexts; ++i) {
        if ((ctx_base_mask() & (1u << i)) == 0) {
            ctx_base_mask() |= 1u << i;
            return i;
        }
    }
    return (int) (wrap++ % k_max_contexts);
}
inline void release_ctx_base(int base) {
    std::lock_guard<std::mutex> lock(ctx_base_mutex());
    // A wrapped (shared) base is released too; harmless since the owner of the bit releases once more.
    if (base >= 0 && base < k_max_contexts) {
        ctx_base_mask() &= ~(1u << base);
    }
}

// Offset-table slot of an issue op, and of the local node built next to it. Both sides call this with the
// same (group, chunk_index) that build_issue() received. group -1 (no row group) counts as group 0.
inline int offset_slot(int32_t group, int32_t chunk_index) {
    const int32_t g = group >= 0 ? group : 0;
    GGML_ASSERT(g < k_offset_groups && chunk_index >= 0 && chunk_index < k_offset_chunks);
    return g * k_offset_chunks + chunk_index;
}

// WP_LOCAL_PHASED=1 (default off): split the local node's work into the experts already resident (run at once) and
// the experts paged in by this prepare (run after a mid-op GPU wait on the page-in events). Same kernels, same rows,
// one combine: bit-identical output. The graph tags every local node with phase_key(il, slot) (op_params[14]); the
// provider's compute-stream prepare then arms that key with its events instead of enqueuing the wait on compute.
inline bool phased_knob() {
    static const bool on = [] {
        const char * e = std::getenv("WP_LOCAL_PHASED");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return on;
}
// Nonzero key of (layer, provider slot). The stride is a fixed key-encoding width, checked against the slot count.
constexpr int k_phase_slot_stride = 64;
static_assert(k_total_offset_slots <= k_phase_slot_stride, "phase_key stride must cover every provider slot");
inline int32_t phase_key(int il, int slot) {
    return 1 + il * k_phase_slot_stride + slot;
}

// WP_LOCAL_DEVTABLE=1 (default off): decode-sized local nodes read a per-layer device expert table built once by the
// provider: a pinned VRAM expert's entry is its slot offset, every other owned expert's entry points at its pinned
// host-arena blob (read in place over PCIe). Such a node needs no host ids, no prepare, no gate and no phase tag; the
// kernel math is unchanged (only the weight address differs), so the output is bit-identical.
// A node uses the table when n_tokens <= WP_LOCAL_DEVTABLE_MAX_TOKENS (default 16) or when it is a decode publish
// (WP_ASYNC_ISSUE_DECODE); the provider then builds no decode gates at all.
// WP_LOCAL_DEVTABLE_CACHE=1 (with WP_LOCAL_DEVTABLE=1): the non-pinned VRAM slots become a cache the provider's mover
// fills from a decayed-LFU heat of the host routing histogram (radiance placement: decay 0.95, hysteresis 1.25, min gain
// 1.5, credit cap 512, <= 64 swaps a step). Promotions copy on the pool copy stream into free slots and are published at
// a later step boundary; a demoted slot is quarantined until a compute-stream fence recorded after the table write
// passes. Placement only changes where a weight is read from, never what is computed: output stays bit-identical.
inline bool devtable_knob() {
    static const bool on = [] {
        const char * e = std::getenv("WP_LOCAL_DEVTABLE");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return on;
}
inline int64_t devtable_max_tokens() {
    static const int64_t v = [] {
        const char * e = std::getenv("WP_LOCAL_DEVTABLE_MAX_TOKENS");
        const long long n = (e != nullptr && e[0] != '\0') ? std::atoll(e) : 16;
        return (int64_t) (n > 0 ? n : 16);
    }();
    return v;
}
// WP_LOCAL_MOVER=1 (requires WP_LOCAL_DEVTABLE=1, default off): the device-table mover is the placement policy.
// WP_LOCAL_DEVTABLE_WRITETHROUGH is ignored (no in-kernel fills, no per-layer victims). Routing counts stay on the
// host (the issue op already reads the ids), so no device readback. Knobs: WP_LOCAL_MOVER_{DECAY,HYSTERESIS,MIN_GAIN,MAX_SWAPS}.
inline bool local_mover_knob() {
    static const bool on = [] {
        const char * e = std::getenv("WP_LOCAL_MOVER");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return on;
}

// Per-layer model constants the fused op needs that the spine GGUF does not carry (routed expert
// sidecars are TENSOR_SKIP on the spine, so rotation_meta / rotation_h_a are not loaded there).
struct layer_consts {
    int32_t n_ff      = 0;   // expert FFN width (multiple of 128)
    int32_t rot_a_gu  = 0;   // gate/up Kronecker factors: rot_a_gu * rot_b_gu == n_embd
    int32_t rot_b_gu  = 0;
    int32_t rot_a_dn  = 0;   // down Kronecker factors: rot_a_dn * rot_b_dn == n_ff
    int32_t rot_b_dn  = 0;
    // GGML_ML8_ROTATION_KIND_* per role (0 none, 1 Kronecker, 2 block-hadamard). The masked node must
    // get op_params[10/11] = 2 for block-hadamard, exactly as the worker's moe_v1 node does.
    int32_t rot_kind_gu = 0;
    int32_t rot_kind_dn = 0;
};

// Ring-mode binding of one local node (prefill, WP_LOCAL_EXPERT_RING). The graph puts a GATE before the
// masked node (waits until *flag >= gen on the device) and a SIGNAL after it (adds 1 to *consumed).
// flag == nullptr means no ring: the classic prepare/release path applies.
struct ring_bind {
    // Host-pinned coherent, one per layer, counts committed executions of the layer. The GATE reads
    // expect = *gen_done + 1 at run time; the SIGNAL of the layer's last consumer increments it. The pager writes
    // flag[layer] = k for the k-th committed execution, so the k-th run waits for flag >= k.
    uint64_t *   gen_done   = nullptr;
    uint64_t *   flag       = nullptr;   // device memory, written by the pager's copy stream
    uint64_t *   consumed   = nullptr;   // host-pinned, incremented by the consumer's SIGNAL node
    int32_t      timeout_ms = 0;
    uint64_t *   fail       = nullptr;   // host-pinned latch, set by a timed-out GATE
    ggml_tensor * arena     = nullptr;   // ring arena (I8) the masked node reads in ring mode
    ggml_tensor * off_gate  = nullptr;   // static I64 [n_expert] offset tables of the ring arena
    ggml_tensor * off_up    = nullptr;
    ggml_tensor * off_down  = nullptr;
};

// Decode-mode binding of one local node (WP_ASYNC_ISSUE_DECODE, n_tokens <= wait slot). The graph puts a GATE on the
// ids before the masked node (spins until *flag >= *gen_done + 1) and a SIGNAL after it (adds 1 to *consumed and to
// *gen_done). flag is device memory written only by prepare_signal() on the pool copy stream; gen_done, consumed and
// fail are host-pinned coherent words owned by the provider.
struct decode_gate {
    uint64_t *  flag       = nullptr;
    uint64_t *  gen_done   = nullptr;
    uint64_t *  consumed   = nullptr;
    uint64_t *  fail       = nullptr;
    int32_t     timeout_ms = 0;
    // WP_LOCAL_PHASED_RESIDENT: the node does the gate wait itself (after its pinned experts); build no GATE op.
    bool        internal_gate = false;
};

class provider {
  public:
    virtual ~provider() = default;

    // True when this provider owns the routed experts of layer `il` (the graph adds a local node for it).
    virtual bool has_layer(int il) const = 0;

    // True when the node built for n_tokens rows needs the host ids (prepare()/release() path). Ring mode:
    // false for prefill-sized nodes only. needs_ids() is the any-size answer (true in ring mode).
    virtual bool needs_ids() const { return true; }
    virtual bool needs_ids_for(int64_t n_tokens) const { (void) n_tokens; return needs_ids(); }
    // ring_granted: the asking context holds the process-wide ring token for its current batch. A context without
    // it (another context owns the ring) takes the non-ring local prepare path for prefill-sized nodes too.
    virtual bool needs_ids_for(int64_t n_tokens, bool ring_granted) const {
        (void) ring_granted;
        return needs_ids_for(n_tokens);
    }

    // Ring mode (WP_LOCAL_EXPERT_RING=1) is active. Graphs are reusable in ring mode: the generation is counted at
    // run time (gen_done), and ring_rearm_last() restores the consumer plan of a reused graph.
    virtual bool ring_active() const { return false; }
    // Keys are the graph result (llm_graph_result *) the graph lives in; plans are remembered per key.
    // ring_build_begin(key): discards arms left by graphs built but never computed, and forgets the plan of key.
    // ring_commit(key): enqueues the copies of the arms of the graph about to be computed; assigns the generation
    //   of each armed layer (one per committed execution) and remembers the plan of key.
    // ring_rearm_last(key): for a reused graph, restores the arms of key's last committed plan so the following
    //   ring_commit(key) queues this execution's copies. Returns false when key has no committed plan (rebuild).
    // The ring is a single process-wide resource (one pager, one gen_done/consumed counter per layer/slot): with
    // several contexts (--pipeline-streams N) only one context at a time may use it. ring_try_acquire(owner, n_tokens)
    // is called once per batch before the graph is built or reused; it never blocks and returns true only for a
    // ring-sized batch when `owner` holds the token. ring_release(owner) is called when the batch's graph pass has
    // been issued; the token passes to another owner only once the device has consumed every committed generation.
    // `granted` (the result of ring_try_acquire for this batch) is passed to every ring_* call; a context that was
    // not granted must not touch the ring (build_begin/commit/arm are then no-ops for the ring state).
    virtual bool ring_try_acquire(const void * owner, int64_t n_tokens) { (void) owner; (void) n_tokens; return false; }
    virtual void ring_release(const void * owner) { (void) owner; }
    virtual void ring_build_begin(const void * key, bool granted) { (void) key; (void) granted; }
    virtual void ring_commit(const void * key, bool granted) { (void) key; (void) granted; }
    virtual bool ring_rearm_last(const void * key, bool granted) { (void) key; (void) granted; return false; }

    // Ring mode only: arm one consumer of layer `il` (a local node built for n_tokens rows) and return its
    // gate/signal binding and ring tensors. Build time only: queues nothing; ring_commit() does. last: this node
    // is the last consumer of layer `il` in the graph (its SIGNAL increments gen_done). A layer whose arms do not
    // include a last one fails ring_commit(). Default: not a ring (flag == nullptr).
    virtual ring_bind ring_arm(int il, int64_t n_tokens, bool last, bool granted) {
        (void) il; (void) n_tokens; (void) last; (void) granted;
        return ring_bind{};
    }

    // Device-resident tensors (allocated by the provider in a backend buffer; the graph only reads them).
    // slot: 0 .. k_total_offset_slots-1, ctx_base * k_offset_slots + offset_slot(group, chunk_index) of the node's issue op. Each slot has
    // its own offset tables, so a pending node never sees an offset write made for another lane or chunk.
    virtual ggml_tensor * arena(int il) = 0;                   // I8 [bytes]: moe_v1 expert blobs, one contiguous buffer
    virtual ggml_tensor * off_gate(int il, int slot) = 0;      // I64 [n_expert]: byte offset of each expert's gate blob
    virtual ggml_tensor * off_up(int il, int slot) = 0;        // I64 [n_expert]
    virtual ggml_tensor * off_down(int il, int slot) = 0;      // I64 [n_expert]
    virtual ggml_tensor * mask(int il) = 0;       // I32 [n_expert], contiguous; nonzero = computed locally
    virtual ggml_tensor * h_a_gu(int il) = 0;     // F32 [a,a] Kronecker factor for gate/up (nullptr = no rotation)
    virtual ggml_tensor * h_a_dn(int il) = 0;     // F32 [a,a] Kronecker factor for down (nullptr = no rotation)
    // Link codec fp8 (WP_LINK_CODEC_A): h_a_gu mirrored on backend `spine` (same 25 floats). nullptr = no rotation.
    virtual ggml_tensor * h_a_gu_spine(int il, ggml_backend_t spine) {
        (void) il; (void) spine;
        return nullptr;
    }
    // WP_LOCAL_DEVTABLE: the layer's static device tables (I64 [n_expert] each, arena-relative like the slot tables).
    // false = no device tables (the node keeps the per-slot tables written by prepare()).
    virtual bool devtable(int il, ggml_tensor ** gate, ggml_tensor ** up, ggml_tensor ** down) {
        (void) il; (void) gate; (void) up; (void) down;
        return false;
    }
    // WP_LOCAL_SKIP_WAIT_ADD (async): true when prepare() of a node for (il, n_tokens) is a no-op because the node reads the
    // static device tables. Mirrors prepare()'s early return: devtable tables active for il, and decode_publish or
    // n_tokens <= devtable_max_tokens(). decode_publish = the node is a decode publish (its prepare runs on the poller).
    virtual bool devtable_prepare_noop(int il, int64_t n_tokens, bool decode_publish) const {
        (void) il; (void) n_tokens; (void) decode_publish;
        return false;
    }
    // WP_LOCAL_DEVTABLE_CACHE: routing histogram feed and step boundary of the device-table mover.
    // wants_routing(): the dispatcher passes every issue's host ids of a local layer to note_routing() (any thread; the
    //   provider only counts them). ids: n values, row-major [n_tokens][k]; out-of-range / non-owned ids are ignored.
    // devtable_step(compute): graph thread, end of every llama_decode, after the step's work was enqueued on `compute`.
    //   Credits the step's histogram, publishes landed promotions and demotions into the device tables (a stream-ordered
    //   write on `compute`, so it lands between this step's graph and the next one), frees quarantined slots whose fence
    //   passed and queues the next promotions on the copy stream. Never throws.
    virtual bool wants_routing() const { return false; }
    virtual void note_routing(int il, const int32_t * ids, int64_t n) { (void) il; (void) ids; (void) n; }
    virtual void devtable_step(ggml_backend_t compute) { (void) compute; }

    // Host-side constants for the layer (see layer_consts).
    virtual layer_consts consts(int il) const = 0;

    // Device that holds arena() and the other tensors above. The dispatcher runs the local node on the
    // GPU backend of this device (matched with ggml_backend_get_device).
    virtual ggml_backend_dev_t device() const = 0;

    // Called once per dispatch ISSUE op that has a local layer, from the WP_DISPATCH_NULL probe too.
    // The call happens on every issue path (failed, already-open dispatch, probe), so offsets are valid.
    //   key:  unique per call. The dispatcher takes it from a dispatcher-wide atomic serial at issue time,
    //         so it differs for every (layer, lane/group, chunk, graph execution). Pass the same key to
    //         the paired release(). Layer is il; lane and chunk are not passed, the key covers them.
    //   slot: offset-table slot of the issue op (offset_slot(group, chunk_index)). The offset tables of this
    //         slot are the ones the local node for that issue reads. Pins are per key, so arena slots are
    //         not evicted while a node is pending; only the offset tables are per slot.
    //   ids:  row-major [n_expert_used, n_tokens] I32, ALL rows of the chunk including phantom rows. The
    //         local node computes every row, so every expert it touches must be resident. n_tokens may be
    //         0 (ids may then be nullptr). Valid for the call only: copy what you keep.
    //   compute_backend: GPU backend that runs the local masked node. Never nullptr.
    // Makes the experts those ids touch resident, and enqueues on compute_backend's stream any waits and
    // offset-table updates the local node needs. May block the calling thread only for host reads.
    // Threading: may run on the WP_ISSUE_OFFLOAD issue thread, not the graph thread. Implementations must
    // be thread-safe against release() and against prepares of other layers.
    // Ordering: prepare/release are called in graph order per layer. Several prepares (one per row group and
    // chunk in flight) may be outstanding before their releases. Each prepare has exactly one release. Two prepares with
    // the same (layer, slot) never overlap: the next one comes after the wait of the previous one.
    // If prepare() throws, the provider must hold no pins for that key (no release() follows).
    virtual void prepare(int il, uint64_t key, int slot, const int32_t * ids, int64_t n_expert_used,
                         int64_t n_tokens, ggml_backend_t compute_backend) = 0;

    // Called from the paired dispatch WAIT op (same key), after the local node for `il` has been enqueued.
    // The wait op always calls it when prepare() ran, including the WP_DISPATCH_NULL probe and failed paths.
    // The provider may release page pins it took in prepare(); anything it frees must be ordered after
    // the local node on compute_backend's stream.
    virtual void release(int il, uint64_t key, ggml_backend_t compute_backend) = 0;

    // WP_ASYNC_ISSUE_DECODE. decode_gate_bind(il, slot, out): true and the gate words when this provider has a decode
    // gate for (layer, slot); false (default) = no gate, the graph builds the local node without one.
    virtual bool decode_gate_bind(int il, int slot, decode_gate & out) { (void) il; (void) slot; (void) out; return false; }
    // prepare_signal(il, slot, gen, compute_backend): call after prepare() of the same (il, slot) returned (or threw).
    // Enqueues on compute_backend's stream, after the offset-table writes of prepare(), a device write of gen into the
    // gate flag of (il, slot). gen is 1 for the first decode execution of the (il, slot) gate, then 2, ...
    // No-op when decode_gate_bind() is false. Thread-safe against prepare()/release().
    virtual void prepare_signal(int il, int slot, uint64_t gen, ggml_backend_t compute_backend) {
        (void) il; (void) slot; (void) gen; (void) compute_backend;
    }

    // Speculative page-in of predicted experts of layer `il` (any ids; non-owned, out-of-range and already-resident ones are ignored).
    // Graph thread only, never concurrently with prepare()/release(). Returns the number of page-ins submitted. Never throws.
    virtual size_t prefetch_experts(int il, const std::vector<int32_t> & experts) { (void) il; (void) experts; return 0; }
    // WP_PREDICT_ALL_LAYERS stats: prepared experts requested / covered by a consumed prediction, prepares that had no
    // prediction pin, and the pool's prefetch hits (prefetched pages a demand later used). Zeros by default.
    virtual void predict_stats(uint64_t & cover_req, uint64_t & cover_hit, uint64_t & none_at_prepare,
                               uint64_t & pf_hit) const {
        cover_req = 0; cover_hit = 0; none_at_prepare = 0; pf_hit = 0;
    }
    // WP_ASYNC_ISSUE_DECODE: called by the dispatcher at the end of each decode step AFTER the step's GPU work has been
    // synchronized and its decode pins released. Pool-structure maintenance (dynamic re-pinning, ring-slot lending)
    // runs here instead of inside the poller's prepare, so it never races a step whose gates are live.
    virtual void step_boundary() {}
    // WP_ASYNC_DECODE_EARLY_RELEASE: host-visible gen_done word of the decode gate (il, slot) (device SIGNAL adds 1 per
    // completed execution of the gated local node). The pointer is fixed after construction, so it is read without a
    // lock; the caller loads it with an acquire load. nullptr = no gate for (il, slot): the caller keeps the old release.
    virtual const uint64_t * decode_gen_done_word(int il, int slot) const { (void) il; (void) slot; return nullptr; }
    // WP_ASYNC_ISSUE_DECODE: a decode gate whose fail word was latched (a timed-out GATE: its local node ran on
    // unprepared tables). gen_done is the device generation counter at the time of the take.
    struct decode_gate_failure {
        int32_t  layer    = -1;
        int32_t  slot     = 0;
        uint64_t gen_done = 0;
        uint64_t fail     = 0;
    };
    // Called by the dispatcher at end_decode, after the step's GPU work has been synchronized. Appends every gate with a
    // latched fail word to out and clears those words (each failure is reported once). Graph thread only.
    virtual void decode_gates_take_failures(std::vector<decode_gate_failure> & out) { (void) out; }
    // WP_LOCAL_PF_STAGE: the dispatcher calls this for a build whose local node cannot use prefetch (T > 16, row group, or chunked).
    virtual void pf_disarm() {}
};

// Process-global, non-owning. Install once before graph build; nullptr clears it. The caller owns the object.
void set_provider(provider * p);
provider * get_provider();

// WP_ASYNC_ISSUE_DECODE effective state (async decode gates may be armed). Set once by the dispatcher at construction;
// read by the expert pool, which then never records a compute-stream fence (ExpertPool::release defers instead) and
// never enqueues a copy-stream wait on an incomplete event.
void set_async_decode_active(bool on);
bool async_decode_active();

} // namespace pipe_local_experts
