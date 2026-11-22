#pragma once

#include "pipe-expert-dispatcher.h"
#include "pipe-hash-oracle.h"
#include "pipe-prefetch-hints.h"
#include "pipe-async-issue.h"

namespace pipe_local_experts {
class provider;
}

#include "ggml-backend.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <thread>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

struct ggml_context;
struct ggml_cgraph;
struct ggml_tensor;
struct ggml_wait_ctrl;

namespace pipe_expert_dispatcher {

class ngram_hint_table;

class graph_dispatcher {
  private:
    struct op_context;   // declared first: public build_packed_issue() takes it
  public:
    // last_no_defer_layer: last main-graph MoE layer that must not leave
    // deferred work pending. Pass hparams.n_layer()-1 so NextN/MTP worker
    // layers are not treated as the fold successor. -1 = worker HELLO max.
    graph_dispatcher(const std::string & endpoints,
                     int32_t             n_embd,
                     int32_t             n_ff_exp,
                     int32_t             n_expert,
                     int32_t             n_expert_used,
                     int32_t             last_no_defer_layer = -1,
                     int32_t             phantom_token = -1,
                     const std::map<int32_t, int32_t> & layer_n_expert = {});
    ~graph_dispatcher();

    graph_dispatcher(const graph_dispatcher &)             = delete;
    graph_dispatcher & operator=(const graph_dispatcher &) = delete;

    // WP_DISPATCH_CHUNKS as the dispatcher resolved it (1 = single dispatch);
    // the graph builder decides per-layer chunking from this.
    int dispatch_chunks() const { return remote.dispatch_chunks(); }

    // WP_LOCAL_EXPERT_OWNER: per-layer host table (n_expert entries, 1 = local) for the graph builder; empty = none local.
    const std::vector<uint8_t> & local_expert_mask(int32_t layer) const { return remote.local_expert_mask(layer); }

    ggml_tensor * build(ggml_context * ctx,
                        ggml_tensor *  activations,
                        ggml_tensor *  selected_experts,
                        ggml_tensor *  weights,
                        int32_t        layer,
                        float          swiglu_clamp,
                        bool            chunked = false);

    // Split of build() so a sibling GPU op (shared expert) can sit between
    // the worker send and the worker recv. build_issue sends; after_issue
    // pins the shexp *input* (scale+acc_inplace of 0*issued[0]) so the FFN
    // cannot start before send; build_wait recvs. build() remains combined.
    //
    // build_wait depends ONLY on the issue node. Joining wait to shexp as a
    // graph src forced the scheduler to finish shexp (and copy it to host)
    // before recv — GPU idle for the whole RPC. The ggml_add of wait+shexp
    // is the join; wait's compute does not read shexp (GGML_UNUSED).
    // after_issue the shexp INPUT, not the output: pinning the output left
    // the FFN in an earlier GPU split that finished before wait.
    // WP_SCORE_SUMMARY=1 only: read once per layer by llama-graph before the
    // non-chunked decode issue is built (n_tokens <= 16). Consumed by build_issue.
    bool score_summary_enabled() const;
    void set_score_probs(int32_t layer, ggml_tensor * probs);
    // True iff `t` is an issue op built with the score-probs source.
    bool is_score_issue_tensor(const ggml_tensor * t) const;

    // WP_LOCAL_GPU_PREDICT=1 only: qwen4exp hands the GPU's prediction of layer+1's routed experts (I32 [M, n_tokens])
    // to the dispatcher before build_moe_ffn. build_pred_next_op attaches the host op that calls the local provider's
    // prefetch_experts(layer+1, ...); it consumes the pending tensor and returns nullptr when none is set for `layer`.
    // clear_pred_next drops a pending tensor on a build path that does not attach it (chunked / non-split).
    void set_pred_next(int32_t layer, ggml_tensor * ids);
    ggml_tensor * build_pred_next_op(ggml_context * ctx, int32_t layer, ggml_tensor * after);
    void clear_pred_next();

    ggml_tensor * build_issue(ggml_context * ctx,
                              ggml_tensor *  activations,
                              ggml_tensor *  selected_experts,
                              ggml_tensor *  weights,
                              int32_t        layer,
                              float          swiglu_clamp,
                              int32_t        chunk_index = 0,
                              int32_t        chunk_count = 1,
                              ggml_tensor *  issue_dependency = nullptr,
                              ggml_tensor *  full_activations = nullptr,
                              ggml_tensor *  full_selected_experts = nullptr,
                              ggml_tensor *  full_weights = nullptr,
                              int64_t        token_offset = 0,
                              int32_t        group = -1);
    // WP_ISSUE_GPU_PACK (default OFF): the issue op takes the ml8_4 wire bytes packed on the GPU in-graph instead of
    // the f32 activations. issue_packable() is the single gate for build() and build_issue(); build_packed_issue()
    // makes the pack node and the issue op over it.
    // decode_sized: WP_ASYNC_ISSUE_DECODE candidate (n_tokens <= wait slot tokens) admitted below the ne[1] > 64 rule.
    // wire_blocked (optional): set true when every other rule passes and only the expert wire dtype refuses the pack
    // (remote.prepacked_wire_dtype_ok() false). Reported as AR_WIRE_DTYPE by the async-issue stats.
    bool issue_packable(const ggml_tensor * activations, int32_t chunk_count, bool devplane_engaged,
                        const ggml_tensor * full_activations, const ggml_tensor * full_selected,
                        const ggml_tensor * full_weights, const ggml_tensor * selected_experts,
                        const ggml_tensor * weights, bool decode_sized = false, bool * wire_blocked = nullptr) const;
    ggml_tensor * build_packed_issue(ggml_context * ctx, ggml_tensor * activations, ggml_tensor * selected_experts,
                                     ggml_tensor * weights, op_context * context);
    ggml_tensor * after_issue(ggml_context * ctx, ggml_tensor * tensor, int32_t layer, int32_t group = -1);
    ggml_tensor * build_wait(ggml_context * ctx, int32_t layer, int32_t group = -1);

    // WP_WAIT_ZEROCOPY / WP_WAIT_GPU_FLAG (both default OFF): build the join of
    // the shared-expert output with the remote partial as one GGML_OP_WAIT_ADD
    // that reads the folded partial from a persistent pinned slot.
    //   mode 1 (ZEROCOPY): the CPU wait node still blocks the host and folds into
    //          the slot; WAIT_ADD only has an ordering edge to it (no H2D copy).
    //   mode 2 (GPU_FLAG): no CPU wait node at all. A background thread folds and
    //          release-stores the slot's epoch flag; the GPU op spins on it.
    // Returns nullptr when the layer is not eligible (knob off, chunked
    // dispatch, shexp not F32/contiguous/same shape, token count above the slot
    // capacity, no pinned allocator); the caller then builds the legacy
    // build_wait + ggml_add. Decision depends only on (layer, n_tokens, env), so
    // it is reproduced identically by the compute callbacks at run time.
    // 0 = not eligible (use build_wait + ggml_add), 1 = zerocopy, 2 = gpu flag.
    // group >= 0 (row groups) resolves the per-(layer, group) slot, see wait_slot_key().
    int           wait_add_mode(const ggml_tensor * shexp, int32_t layer, int32_t group = -1);
    // WP_LOCAL_SKIP_WAIT_ADD in local-only mode (no remote endpoint, see dispatcher::local_skip_wait_add): no wait node,
    // no wait slot, no zero publish. The local release is driven by the next layer's issue (local_prepare_issue) and by
    // the end_decode backstop. Also requires WP_ISSUE_OFFLOAD off. n_tokens = issue rows; under WP_ASYNC_ISSUE_DECODE
    // true only when the batch exceeds every wait slot (no publish / wait mode possible).
    bool          local_skip_wait_active(int64_t n_tokens) const;
    // WP_LOCAL_SKIP_WAIT_ADD under WP_ASYNC_ISSUE_DECODE (local-only): true when (layer, group) is a single-chunk decode
    // publish whose local node was built gated (note_local_gated), with a non-doorbell publish slot. Pure predicate.
    bool          local_async_skip_ok(int32_t layer, int32_t group);
    // Records the local node's decode_gated bit for (layer, group). Called by build_local_experts_partial on every build.
    void          note_local_gated(int32_t layer, int32_t group, bool gated);
    // Records whether the local node of (layer, group) reads the static device tables with no decode prepare work
    // (provider devtable_prepare_noop). Same use as note_local_gated: the async skip accepts either bit.
    void          note_local_devtable(int32_t layer, int32_t group, bool devtable_noop);
    // Sets decode_post_snap.skip_wait for (layer, group) under decode_mu_: the only writer that sets it to true.
    void          note_skip_wait_built(int32_t layer, int32_t group);
    // WP_LOCAL_SKIP_DIAG: formats every term of local_async_skip_ok (and the inputs of its checks) into buf.
    void          local_async_skip_diag(int32_t layer, int32_t group, char * buf, size_t n);
    // `wait` is the CPU wait node (mode 1) or nullptr (mode 2).
    ggml_tensor * build_wait_add(ggml_context * ctx, ggml_tensor * shexp, ggml_tensor * wait, int32_t layer,
                                 int32_t group = -1);

    // group = -1: legacy per-layer order check. group 0/1: independent check
    // per row group (WP_SPINE_ROW_GROUPS), so A(l) and B(l) may interleave.
    void begin_graph_build(ggml_context * ctx);
    bool begin_issue_build(ggml_context * ctx, int32_t layer, int32_t group = -1);
    void note_wait_expanded(ggml_context * ctx, int32_t layer, int32_t group = -1);

    // ---- hash-layer prefetch ------------------------------------------------
    //
    // Register the host copy of blk.<layer>.ffn_gate_tid2eid. LOAD TIME ONLY --
    // call before the first decode and never again. See hash_oracle.
    void register_hash_layer(int32_t         layer,
                             int32_t         n_expert_used,
                             int32_t         n_vocab,
                             const int32_t * data);

    bool   has_hash_oracle()    const { return !oracle_.empty(); }
    size_t hash_oracle_layers() const { return oracle_.layers().size(); }

    // Drop every registered table, disabling hints. For the loader to call when
    // it cannot register the WHOLE hash block -- see hash_oracle::clear().
    void clear_hash_oracle() { oracle_.clear(); }

    // For every registered hash layer, resolve `tokens` to expert ids and offer
    // them to the workers that will be asked for them. Advisory: sends no
    // request, awaits nothing, and never throws -- a failed hint costs a page-in
    // the run was going to pay anyway.
    //
    // MUST NOT be called with a dispatch in flight: it writes to the same
    // sockets. Call it between decodes, not from inside the graph.
    //
    // Returns the number of hint frames sent.
    // n_certain of the leading tokens are ones the target WILL process; the rest
    // are predicted. They are sent as separate frames so the worker can price
    // them differently -- see pipe_hint_provenance.
    //
    // `conf` (optional, n_tokens long) is the probability each token is real.
    // The leading n_certain entries are ignored -- a committed token is 1.0 by
    // definition -- so this only prices the PREDICTED tail. Without it every
    // predicted token counts as certain, which is what made the predicted frame
    // an undifferentiated union that any downstream cap had to truncate by
    // expert id. See WP_PREFETCH_CONF_MIN / WP_PREFETCH_TOPM.
    size_t prefetch_for_tokens(const int32_t * tokens, size_t n_tokens,
                               size_t n_certain = SIZE_MAX,
                               const float * conf = nullptr);

    // Minimum per-expert confidence for a PREDICTED hint (WP_PREFETCH_CONF_MIN,
    // default 0.4 -- the draft head's own conf_min). CERTAIN is never gated.
    static float predicted_conf_min();

    // Cap on PREDICTED experts per layer frame, highest confidence first
    // (WP_PREFETCH_TOPM; unset = the model's n_expert_used). 0 = uncapped. Read in the constructor.
    size_t predicted_top_m() const { return predicted_top_m_; }

    // Append the raw token batch to the WP_PREDICT_CAPTURE stream.
    void note_batch_tokens(const int32_t * tokens, size_t n_tokens) noexcept;

    // Score static token-conditioned counts before graph compute and offer one
    // PREDICTED top-M set per table layer. Wide prefill batches are skipped.
    size_t prefetch_ngram_for_tokens(const int32_t * tokens, size_t n_tokens) noexcept;

    const prefetch_hint_stats & hint_stats() const { return remote.get_prefetch_hint_stats(); }

    // WP_PREFETCH_HINT=1. DEFAULT OFF: this changes what goes on the wire, and a
    // bare run must stay byte-identical to the config of record.
    static bool hint_enabled();

    // Lag-1 expert reuse. The experts this layer just dispatched are a ~40%
    // predictor of the NEXT token on the SAME layer (measured 2026-07-19,
    // lag-1 overlap 0.399 vs 0.023 chance). Recorded at compute(); flushed
    // at the next decode's pre-graph hint site.
    // WP_HINT_REUSE_LAST=1 to arm (default off). WP_HINT_REUSE_PAGES (default
    // 32) caps the flush in expert-pages, soonest layer first, skipping hash
    // layers 0..H (tid2eid is already exact). A layer is all-or-nothing.
    static bool reuse_last_enabled();
    void note_dispatched_experts(int32_t layer,
                                 const std::vector<pipe_expert_assignment> & assignments,
                                 uint32_t n_tokens) noexcept;
    size_t flush_reuse_hints() noexcept;
    void clear_reuse_hints() noexcept;

    // ---- cross-layer predicted prefetch -------------------------------------
    //
    // Register a host f32 copy of blk.<layer>.ffn_gate_inp (w, [n_expert rows x
    // n_embd], the layer's router) and blk.<layer>.ffn_exp_probs_b (b,
    // [n_expert]). LOAD TIME ONLY, same contract as register_hash_layer. The
    // dims must match the dispatcher's n_embd/n_expert or the call throws.
    void register_router_layer(int32_t layer, int32_t n_expert, int32_t n_embd,
                               const float * w, const float * b);

    bool   has_router_oracle()    const { return !routers_.empty(); }
    size_t router_oracle_layers() const { return routers_.size(); }

    // Drop every registered router, disabling predicted hints. All or nothing,
    // for the same reason as clear_hash_oracle().
    void clear_router_oracle() { routers_.clear(); }

    // WP_HINT_ROUTER2=M (default 0 = off, clamp 1..16): at layer L-2,
    // apply layer L's router to the step activations, max-pool scores over
    // token positions, and offer the top-M experts for L as PREDICTED.
    static int router2_topm();
    // WP_PREDICT_MAX_TOKENS=n (default 16): skip capture for wider batches.
    static int predict_max_tokens();

    // WP_HINT_ROUTER2_ROW_QUOTA (default 1; 0 = the old vote-ranked union
    // capped at 16): per-verify-row quotas, see router2_row_tiers().
    // WP_HINT_ROUTER2_ROW_CAP (default 0 = top-M) caps one row's picks;
    // WP_HINT_ROUTER2_TOTAL_CAP (default 20; 0 = none) caps the deduped hints
    // per target layer across all rows.
    static bool   router2_row_quota();
    static int    router2_row_cap();
    static size_t router2_total_cap();

    // Softmax probability floor for router-predicted hints (WP_HINT_ROUTER2_CONF,
    // default 0.10 -- the value the whole-expert pager settled on). 0 = no gate.
    static float router2_conf_min();
    // How many layers ahead to predict (WP_HINT_ROUTER2_K, default 4: a COUNT of
    // consecutive targets L+2 .. L+K+1, not a single distance; 1 = just the
    // L+2 target this path used to have). Depth d gets a HALVED top-M and a
    // RAISED floor, because prediction quality decays with distance and the
    // whole-expert measurements showed the tail is where the wasted bytes are.
    // Clamped to [1, pscore_layer_cap_] (the dispatcher's MoE layer count).
    int          router2_lookahead() const;
    // First target distance scored (WP_HINT_ROUTER2_DMIN, default 2, clamp >= 1):
    // targets are L+DMIN .. L+DMIN+K-1. Default 2 skips d=1 because the scorer's
    // result ships at the NEXT layer's entry (see compute()), so a d=1 hint reaches
    // the worker no earlier than the request for its own layer. Row-tier scorer only
    // (the PSCORE path always starts at d=2).
    static int   router2_dmin();
    // Added to the floor per extra layer of depth (WP_HINT_ROUTER2_CONF_STEP,
    // default 0.05).
    static float router2_conf_step();
    // WP_HINT_ROUTER2_PSCORE=<weights file>: PSCORE admission mode. nullptr =
    // off (or the file failed to parse). WP_HINT_ROUTER2_PMIN (default 0.6) is
    // the admission threshold. Parsed once; logs to stderr.
    static const pscore_model * router2_pscore();
    static float                router2_pmin();

    // WP_HINT_QUEUE_DEPTH=N (default 0/unset): 0 keeps the legacy one-slot
    // mailbox byte-identical (a snapshot the predictor thread has not yet
    // drained is silently overwritten -- see enqueue_prediction). N>0 gives
    // the spine-to-predictor handoff a bounded FIFO of depth N instead, so a
    // snapshot is dropped only when N are already queued, and that loss is
    // counted (pred_queue_overflow()) instead of silent. Depth does not
    // change which snapshot is scored first within a decode (see
    // pred_snapshot_taken_) -- only whether a scored-but-not-yet-drained
    // snapshot from an earlier decode can survive to be drained instead of
    // being clobbered.
    static size_t pred_queue_depth();
    // WP_PREDICT_THREADS=N (default 1): number of predictor worker threads consuming the same queue.
    // 1 = the original single-thread behaviour (no stale skipping, no ordering change).
    static size_t pred_thread_count();

    size_t n_workers() const;
    // WP_LOCAL_EXPERT_OWNER: GPU backend that runs the local masked node (llama_context sets it once, after
    // it enumerates its backends). Never nullptr while a local provider is installed.
    void           set_local_compute_backend(ggml_backend_t backend) noexcept { local_compute_backend_ = backend; }
    ggml_backend_t local_compute_backend() const noexcept { return local_compute_backend_; }
    // Provider offset-table slot of an issue op / its local node: this dispatcher's block + offset_slot().
    int            local_offset_slot(int32_t group, int32_t chunk_index);
    // Ring token of this context for the current batch (provider::ring_try_acquire). Defaults to false.
    void           set_ring_granted(bool v) { ring_granted_.store(v, std::memory_order_release); }
    bool           ring_granted() const { return ring_granted_.load(std::memory_order_acquire); }
    // WP_ASYNC_ISSUE_DECODE: the last build of issue (layer, slot) chose the decode publish, so its local node carries
    // the device gate (llama-graph build_local_experts_partial). Graph thread, build time.
    bool decode_gate_active(int32_t layer, int slot) const;
    bool failed() const noexcept;
    std::string failure_message() const;
    void begin_decode() noexcept;
    static bool hint_trace_enabled() noexcept { return hint_trace_path() != nullptr; }
    // WP_HINT_TRACE type 4 DRAFT / type 5 BATCH (same queue and file as ROUTING,
    // so record order is preserved). No-ops when WP_HINT_TRACE is unset. Never throw.
    //   trace_batch: input tokens of one decode call (n_rows <= 32), tagged with
    //                the current step; called from llama_context::decode.
    //   trace_draft: one DSpark draft call (slot tokens/conf/hidden); hidden may
    //                be nullptr (n_embd_h written as 0). tokens/conf are n_slots long.
    void trace_batch(const int32_t * tokens, uint32_t n_rows, int32_t pos0) noexcept;
    void trace_draft(uint32_t n_slots, const int32_t * tokens, const float * conf, int32_t anchor,
                     const float * hidden, uint32_t n_embd_h, uint32_t flags) noexcept;
    // WP_HINT_TRACE type 6 LENS / type 7 ACCEPT (same queue and file). No-ops when
    // WP_HINT_TRACE is unset. Never block or throw; overflow is counted as dropped_all.
    //   trace_lens:   data[n_rows][n_embd] f32 rows of one layer's hidden state, tagged with
    //                 the current step. Converted to WP_LENS_DTYPE (f32|f16|bf16) on the caller.
    //   trace_accept: draft[n_draft] (the verify's draft tokens) and emitted[n_emitted]
    //                 (target-sampled tokens, accepted[] of the server), tagged with the step.
    void trace_lens(uint32_t layer, uint32_t n_rows, uint32_t n_embd, const float * data) noexcept;
    void trace_accept(int32_t seq, uint32_t n_draft, const int32_t * draft, uint32_t n_accepted,
                      const int32_t * emitted, uint32_t n_emitted, uint32_t flags) noexcept;
    void end_decode() noexcept;
    uint64_t decode_dispatch_ns() const noexcept { return decode_ns_total_; }

    struct spine_profile_stats {
        uint64_t ns_dispatch_issue_total = 0;
        uint64_t ns_dispatch_wait_total = 0;
        uint64_t ns_between_issue_and_wait_total = 0;
        uint64_t ns_before_first_issue = 0;
        uint64_t ns_after_last_wait = 0;
        uint64_t ns_gaps = 0;
        size_t n_layers = 0;
    };

    void spine_profile_begin(std::chrono::steady_clock::time_point begin) noexcept;
    spine_profile_stats spine_profile_end(std::chrono::steady_clock::time_point end) noexcept;

    void mark_issue_tensor(ggml_tensor * tensor, int32_t layer, int32_t chunk_index, int32_t group = -1) noexcept;
    void mark_wait_tensor(ggml_tensor * tensor, int32_t layer, int32_t group = -1) noexcept;

    void spine_layer_profile_begin(uint64_t ubatch_index,
                                   uint32_t n_tokens,
                                   std::chrono::steady_clock::time_point begin) noexcept;
    void spine_layer_profile_split(const char * backend_name,
                                   const ggml_cgraph * graph,
                                   int split_id,
                                   int n_splits,
                                   bool before,
                                   std::chrono::steady_clock::time_point time) noexcept;
    void spine_layer_profile_issue(int32_t layer, uint64_t ns_issue) noexcept;
    void spine_layer_profile_wait(int32_t layer, uint64_t ns_wait) noexcept;
    void spine_layer_profile_issue_begin(int32_t layer,
                                         std::chrono::steady_clock::time_point time) noexcept;
    // Marks the instant remote.finish_dispatch() returns in compute_wait(),
    // for spine_layer_profile_post_begin() to diff against -- see
    // spine_layer_profile_record::ns_gap.
    void spine_layer_profile_finish_return(int32_t layer,
                                           std::chrono::steady_clock::time_point time) noexcept;
    void spine_layer_profile_post_begin(int32_t layer,
                                        std::chrono::steady_clock::time_point time) noexcept;
    void spine_layer_profile_end(std::chrono::steady_clock::time_point end) noexcept;

  private:
    struct issue_job;
    int32_t              score_probs_layer_ = -1;
    ggml_tensor *        score_probs_       = nullptr;
    const ggml_tensor *  score_issue_tensor_ = nullptr;

    // WP_LOCAL_GPU_PREDICT: pending GPU prediction for the next layer, and the host-op userdata (one per layer, owned
    // here so the pointer outlives the graph that references it).
    struct pred_next_owner;
    static void compute_pred_next(ggml_tensor * dst, const ggml_tensor * ids, const ggml_tensor * after,
                                  int ith, int nth, void * userdata);
    int32_t              pred_next_layer_ = -1;
    ggml_tensor *        pred_next_       = nullptr;
    std::map<int32_t, std::unique_ptr<pred_next_owner>> pred_next_owners_;
    std::atomic<uint64_t> pred_next_calls_{ 0 };
    std::atomic<uint64_t> pred_next_ids_{ 0 };

    struct router_layer {
        std::vector<float> w;   // [n_expert][n_embd], expert-major
        std::vector<float> b;   // [n_expert]
    };

    void latch_failure(const char * message) noexcept;

    // ---- WP_WAIT_ZEROCOPY / WP_WAIT_GPU_FLAG -------------------------------
    struct wait_slot {
        float *            data = nullptr;   // n_embd * cap_tokens floats, mapped coherent pinned
        ggml_wait_ctrl *   ctrl = nullptr;   // 64 B handshake block, same allocation
        size_t             cap_floats = 0;
        int32_t            layer = -1;       // for diagnostics
        int32_t            group = -1;       // -1 = whole layer, 0/1 = row group
        uint64_t           seq = 0;          // epoch counter (dispatch thread only)
        bool               ring = false;     // WP_WAIT_RING_SLOTS: shared ring entry (prefill-sized waits)
        int32_t            ring_index = -1;
        // WP_ASYNC_ISSUE_GPU, ring entries only: one poller lane and one set of request buffers per entry, shared
        // by every (layer, group) context that publishes through it (build_publish_issue). async_lane < 0 = none.
        int32_t            async_lane = -1;
        uint8_t *          async_packed = nullptr;   // cap_tokens * row_bytes
        int32_t *          async_ids = nullptr;      // cap_tokens * k
        float *            async_wts = nullptr;      // cap_tokens * k
        int64_t            async_cap_tokens = 0;
        int64_t            async_row_bytes = 0;
        int64_t            async_k = 0;
        // WP_DOORBELL: ring entry whose blocks live in the dispatcher's shm segment (host pointers, same as device).
        bool               doorbell = false;
        uint8_t *          async_valid = nullptr;    // cap_tokens bytes: 1 = real row, 0 = phantom (doorbell only)
    };
    struct wait_job {
        op_context * context = nullptr;
        wait_slot *  slot = nullptr;
        uint64_t     epoch = 0;
        int64_t      n_tokens = 0;
    };
    // 0 = legacy, 1 = zerocopy, 2 = gpu flag; also resolves the slot.
    // Row groups resolve their own slot keyed by (layer, group) (wait_slot_key).
    // skip_publish_rule: async_publish_ok() calls this before the context has recorded its build decision.
    // decode_publish: the caller is a WP_ASYNC_ISSUE_DECODE publish build (its context is not yet marked built).
    int  wait_mode(int32_t layer, int64_t n_tokens, int chunk_count, wait_slot ** slot_out, int32_t group = -1,
                   bool skip_publish_rule = false, bool decode_publish = false);
    wait_slot * wait_slot_for(int32_t layer, int32_t group, int64_t n_floats, bool create);
    // Body shared by compute_wait (host blocking; dst is the CPU wait node) and the
    // background job (dst == nullptr, bg == true). zc_out != nullptr redirects the
    // folded result into the pinned slot instead of dst->data.
    void wait_core(op_context * context, ggml_tensor * dst, float * zc_out, int64_t n_tokens, bool bg);
    void wait_publish(wait_slot * slot, uint64_t epoch) noexcept;
    void wait_publish_zero(wait_slot * slot, uint64_t epoch, int64_t n_floats) noexcept;
    void wait_enqueue(const wait_job & job);
    void wait_bg_loop();
    void wait_drain();                 // dispatch thread: block until every queued job is published+done
    void wait_drain_below(size_t limit);   // poller thread: block until fewer than `limit` queued+running jobs
    void wait_stop_thread() noexcept;
    void check_wait_gpu_failures();    // dispatch thread: GPU spin timeouts -> latch_failure
    std::map<int32_t, wait_slot>      wait_slots_;   // key = wait_slot_key(layer, group), or ring key
    std::map<int32_t, int32_t>        wait_ring_assign_;   // wait_slot_key -> ring index (build order)
    // Ring depth for this dispatcher: WP_WAIT_RING_SLOTS for the first dispatcher built in the process, and
    // WP_WAIT_RING_SLOTS_SECONDARY for every later one (0 = per-key path). Set in the constructor.
    int64_t                           wait_ring_depth_ = 0;
    // PREDICTED-hint cap per layer frame (WP_PREFETCH_TOPM, default n_expert_used). Set in the constructor.
    size_t                            predicted_top_m_ = 0;
    // WP_SPINE_ROW_GROUPS hint bookkeeping: lanes 0..last-1 stash their routing for `layer` (lane 0 starts it),
    // the last lane's issue emits the hints over the union (see compute_issue_impl). layer -1 = empty.
    struct rg_hint_stash {
        int32_t              layer = -1;
        int64_t              n_tokens = 0;
        std::vector<float>   wire;
        std::vector<int32_t> selected;
        std::vector<float>   weights;
    };
    rg_hint_stash rg_hint_stash_;
    std::thread                       wait_thread_;
    std::mutex                        wait_mu_;
    std::condition_variable           wait_cv_;
    std::condition_variable           wait_idle_cv_;
    std::deque<wait_job>              wait_q_;
    size_t                            wait_inflight_ = 0;   // queued + running; guarded by wait_mu_
    bool                              wait_stop_ = false;
    bool                              wait_thread_started_ = false;

    // ---- WP_ISSUE_OFFLOAD ---------------------------------------------------
    // The issue op's body (plan, pack, send, hints) runs on ONE FIFO issue thread,
    // so the graph thread returns as soon as the activations, selected experts and
    // weights are copied into the op's job and the job is posted. The wait op joins
    // its own job first. Posting order == graph execution order == the serial wire
    // order (seq_id is taken on the issue thread, in job order). Sync path: default.
    // Only prefill issue ops (ne[1] > k_issue_sync_max_tokens) on a decode scope whose dispatcher passes
    // remote_offload_ok(); anything else runs synchronously after issue_drain().
    static bool issue_offload_enabled();
    bool        issue_offload_ok(const op_context * context, const ggml_tensor * activations,
                                 const ggml_tensor * score_probs) const;
    // remote.offload_safe() for the remote workers; true with no worker (see the definition).
    bool        remote_offload_ok() const;
    void        issue_post(op_context * context, ggml_tensor * dst, const ggml_tensor * activations,
                           const ggml_tensor * selected_experts, const ggml_tensor * weights);
    void        issue_enqueue(op_context * context);
    void        issue_loop();
    void        issue_drain();                        // graph thread: every posted job has run
    void        issue_join(op_context * context);     // graph thread: this context's job has run; rethrows its error
    void        issue_stop_thread() noexcept;
    // WP_ASYNC_ISSUE_GPU (pipe-async-issue.h): publish-op build, poller handlers, local-ids gate.
    bool        async_publish_ok(op_context * context, int64_t n_tokens, int32_t chunk_count, int32_t layer,
                                 int32_t group, bool decode = false);
    // WP_ASYNC_ISSUE_DECODE: the context of (layer, group, chunk 0) was built as a decode publish.
    bool        decode_published(int32_t layer, int32_t group) const;
    ggml_tensor * build_publish_issue(ggml_context * ctx, ggml_tensor * activations,
                                      ggml_tensor * selected_experts, ggml_tensor * weights, op_context * context);
    void        async_start_lane(op_context * context);     // graph thread, build time: registers + restarts poller
    void        async_consume(size_t lane, uint64_t epoch); // poller thread: one published epoch -> issue body
    void        async_zero(size_t lane, uint64_t epoch) noexcept;   // poller thread: release a wait with zeros
    // Ring publish tags: tag t (1-based, params word 6) names async_publish_tags_[t - 1]. Build thread appends.
    std::vector<op_context *>                      async_publish_tags_;
    bool        local_needs_host_ids(int64_t n_tokens) const;   // false = provider absent or needs_ids_for(n_tokens) false
    std::thread                       issue_thread_;
    std::mutex                        issue_mu_;
    std::condition_variable           issue_cv_;      // work queued or stop requested
    std::condition_variable           issue_done_cv_; // a job finished
    std::deque<op_context *>          issue_q_;       // FIFO; guarded by issue_mu_
    size_t                            issue_inflight_ = 0;   // queued + running; guarded by issue_mu_
    bool                              issue_stop_ = false;
    bool                              issue_thread_started_ = false;
    // True between begin_decode() and end_decode(): the graph thread holds io_mutex_
    // for the whole decode, so an issue job may use the remote without taking it.
    bool                              decode_scope_open_ = false;
    void layer_trace_issue_return(int32_t layer, std::chrono::steady_clock::time_point time) noexcept;
    void layer_trace_wait_entry(int32_t layer, std::chrono::steady_clock::time_point time) noexcept;
    void spine_profile_issue_begin(std::chrono::steady_clock::time_point time) noexcept;
    void spine_profile_issue_end(int32_t layer, std::chrono::steady_clock::time_point time) noexcept;
    void spine_profile_wait_begin(int32_t layer, std::chrono::steady_clock::time_point time) noexcept;
    void spine_profile_wait_end(std::chrono::steady_clock::time_point time) noexcept;
    void write_layer_trace(int32_t layer) noexcept;
    void write_spine_layer_profile() noexcept;
    // WP_LOCAL_EXPERT_OWNER (see pipe-local-experts.h): prepare() for an issue op, release() for its paired wait.
    // local_prepare_issue() runs on every issue path, including the probe; local_release_wait() is a no-op
    // unless the paired issue prepared.
    // decode: poller-side prepare of a decode publish (no graph-thread state, no wait pairing; see decode_pin_key_).
    // decode_gen: the decode gate generation of this publish (decode_gen_ after its increment); used by the early release.
    // defer (WP_DECODE_HOST_OPT): when non-null and this is a sync-origin prepare, the provider call is NOT run here; the
    // pre-work (stale release, key) is done and the remainder (prepare, local_key/local_prepared, prefetch) is returned as
    // a closure for the caller to run on a helper thread and join before the local node can be launched.
    void local_prepare_issue(op_context * context, const ggml_tensor * selected_experts, bool decode = false,
                             uint64_t decode_gen = 0, std::function<void()> * defer = nullptr);
    void local_release_wait(op_context * context);
    // WP_ASYNC_DECODE_FALLBACK_RELEASE: on a sync prepare failure, release lower-layer sync prepares (safety: see .cpp).
    void release_lower_sync_prepares(op_context * context);
    // WP_LOCAL_PREDICT_PREFETCH=1: hand the router predictions in pred_ready_ for layers (layer, layer+2] to the
    // local provider's prefetch_experts(). Graph thread only; never throws. No-op when the knob is off.
    void local_predict_prefetch(int32_t layer);
    // Backstop at end_decode(): releases every context whose prepare still has no paired wait (the graph
    // execution that issued it did not run the wait). Counted and logged; never throws.
    void local_release_leaked() noexcept;
    ggml_backend_t                                 local_compute_backend_ = nullptr;
    // Process-wide so two dispatchers sharing one provider never produce the same prepare key.
    static std::atomic<uint64_t> & next_local_key() { static std::atomic<uint64_t> k{ 1 }; return k; }
    // Ring token of this context for the batch being built/run (see provider::ring_try_acquire). Set by
    // llama_context::process_ubatch; read by the graph build and the issue/poller threads.
    std::atomic<bool>                              ring_granted_{ false };
    std::atomic<int>                               local_ctx_base_{ -1 };   // lazily acquired offset-slot block
    // WP_ASYNC_ISSUE_DECODE. decode_gate_built_: (layer, offset slot) -> the last build chose the decode publish
    // (graph thread). decode_gen_: generations committed by the poller per (layer, slot). decode_pin_key_: the open
    // prepare of each (layer, slot), released by the next decode prepare of the same (layer, slot) or by the end_decode
    // backstop. decode_mu_ guards decode_gen_ and decode_pin_key_ (poller and graph thread).
    std::map<std::pair<int32_t, int>, bool>        decode_gate_built_;
    std::mutex                                     decode_mu_;
    std::map<std::pair<int32_t, int>, uint64_t>    decode_gen_;
    std::map<std::pair<int32_t, int>, uint64_t>    decode_pin_key_;   // only with WP_ASYNC_DECODE_EARLY_RELEASE off
    // WP_ASYNC_ISSUE_DECODE: stale sync prepares (re-issued before their wait) whose release is deferred to end_decode, after
    // its synchronize, so no fence is recorded on the compute stream. (layer, key). Guarded by decode_mu_.
    std::vector<std::pair<int32_t, uint64_t>>      stale_pins_;
    // WP_ASYNC_DECODE_EARLY_RELEASE: open decode prepares whose pins are released as soon as the device has finished their
    // gate execution (gen_done >= gen), by a sweep before each decode prepare. Replaces decode_pin_key_ when on. Guarded by
    // decode_mu_; an entry is removed under decode_mu_ before its release, so each prepare is released exactly once.
    struct early_pin {
        int32_t         layer;
        int             slot;
        uint64_t        gen;    // decode gate execution this prepare feeds
        uint64_t        key;    // provider prepare key
        const uint64_t * done;  // provider gen_done word of (layer, slot), read with an acquire load
    };
    std::vector<early_pin>                         decode_early_;
    // Sweep: release every decode_early_ entry whose gate has completed. Takes decode_mu_ only to collect; provider release
    // runs with no dispatcher lock held. Returns the number released.
    size_t decode_early_sweep(pipe_local_experts::provider * local) noexcept;
    // Bounded (50 ms) wait for a sweep to free something after a failed decode prepare. No lock held while waiting.
    void decode_early_wait(pipe_local_experts::provider * local) noexcept;
    std::atomic<uint64_t>                          local_stale_releases_{ 0 };   // re-issue before the wait
    std::atomic<uint64_t>                          local_leaked_releases_{ 0 };  // end_decode backstop
    bool is_phantom_row(int64_t token) const noexcept;
    void zero_phantom_rows(std::vector<float> & result, int64_t n_tokens, int64_t n_embd,
                           int64_t token_offset = 0) const noexcept;

    // Predicted-hint pipeline, two halves so the router GEMM never touches the
    // dispatch critical path (measured 2026-08-07: synchronous scoring cost
    // +9.4s/run against -3.0s of worker wait bought -- the hints pay only if
    // the math is free):
    //
    // FIRST SNAPSHOT WINS. enqueue_prediction is called once per MoE layer;
    // only the first call this decode is scored. Later layers are dropped on
    // purpose so K lookahead is from the START of the decode (soonest
    // consume), not from whichever layer the scorer happened to be free for.
    // Latest-wins was a race: 40-55% of snapshots dropped, and the survivors
    // were middle/late layers with no lead (measured 2026-08-19).
    // The scorer applies routers layer+2 .. layer+1+K and parks top-M unions.
    // flush_predicted_hints() sends soonest-first up to WP_HINT_ROUTER2_PAGES
    // per decode. Neither half ever throws.
    void enqueue_prediction(int32_t layer, const std::vector<float> & activations,
                            int64_t n_tokens) noexcept;
    void flush_predicted_hints() noexcept;
    void predictor_loop();

    // WP_HINT_TRACE=<path> (unset = off): offline-evaluation trace of ACTUAL
    // routing (every layer, every row of a decode/verify ubatch) and the
    // ROUTER2 predictor's raw top-16 scores at every target distance
    // d = 1..WP_HINT_TRACE_K (default 6) from every source layer, independent
    // of WP_HINT_ROUTER2_K / _EVERY_LAYER / margin / cap / quota. The dispatch
    // thread only copies the ids, gate weights and activations into a bounded
    // queue; a dedicated thread does the GEMVs and the buffered file writes.
    // Format: tools/wp-expert-worker/hint_trace_read.py. Never throws.
    static const char * hint_trace_path();
    void trace_layer(int32_t layer, const std::vector<float> & activations, int64_t n_tokens,
                     const ggml_tensor * selected_experts, const ggml_tensor * weights,
                     int64_t n_expert_used) noexcept;
    void trace_loop();
    // Prefill whole-slice L+1 CERTAIN hints. Advisory; never throws.
    // WP_PREFILL_LAYER_AHEAD=1 and n_tokens > width. Worker catalog path is
    // the fetch engine; these frames keep the spine/worker hint counters in
    // the same A/B and stay off the decode spec queue (worker skips enqueue
    // when the frame is larger than the decode generation cap of 16).
    void prefetch_layer_ahead(int32_t layer, uint32_t n_tokens) noexcept;

    // WP_PREDICT_CAPTURE=<prefix>: append (layer, h, selected experts) records
    // to <prefix>.<pid>.bin -- the dispatch-path routing capture that replaces
    // the pager-only WP_CAPTURE_ROUTING (whose file a GLM run overwrote; the
    // pid suffix is the fopen("w") lesson). Never throws.
    void capture_routing(const char * prefix, int32_t layer,
                         const std::vector<float> & activations,
                         const ggml_tensor * selected_experts,
                         int64_t n_tokens, int64_t n_expert_used) noexcept;

    static void compute(ggml_tensor *       dst,
                        const ggml_tensor * activations,
                        const ggml_tensor * selected_experts,
                        const ggml_tensor * weights,
                        int                 ith,
                        int                 nth,
                        void *              userdata);
    static void compute_issue(ggml_tensor *       dst,
                              const ggml_tensor * activations,
                              const ggml_tensor * selected_experts,
                              const ggml_tensor * weights,
                              int                 ith,
                              int                 nth,
                              void *              userdata);
    // WP_SCORE_SUMMARY only: compute_issue with the router probs as a fourth
    // input (score_probs may be null). compute_issue() forwards with null, so
    // the default issue path is unchanged.
    // job == nullptr: the synchronous issue op (graph thread). job != nullptr: the body of an
    // offloaded issue, run on the issue thread against the job's copies (see issue_post).
    static void compute_issue_impl(ggml_tensor *       dst,
                                   const ggml_tensor * activations,
                                   const ggml_tensor * selected_experts,
                                   const ggml_tensor * weights,
                                   int                 ith,
                                   int                 nth,
                                   void *              userdata,
                                   const ggml_tensor * score_probs,
                                   issue_job *         job = nullptr);
    // ggml_custom_4d entry point: inputs are dst->src[0..3] = activations,
    // selected experts, weights, unbiased router probs.
    static void compute_issue_scored(ggml_tensor * dst, int ith, int nth, void * userdata);
    // WP_DISPATCH_DEVICE_PLANE: compute_issue with dst->src[3] (the slot-copy dependency) present and never read.
    static void compute_issue_devplane(ggml_tensor * dst, int ith, int nth, void * userdata);
    // WP_ISSUE_GPU_PACK: compute_issue with the packed wire carrier as src[0] (see build_packed_issue).
    static void compute_issue_packed(ggml_tensor * dst, int ith, int nth, void * userdata);
    static void compute_wait(ggml_tensor *       dst,
                             const ggml_tensor * issued,
                             const ggml_tensor * shexp,
                             int                 ith,
                             int                 nth,
                             void *              userdata);

    dispatcher                                     remote;
    // Hash-layer tid2eid tables. Written only by register_hash_layer() at load
    // time; read-only and reentrant afterwards, which is why it needs no lock.
    hash_oracle                                    oracle_;
    // Scratch for prefetch_for_tokens, reused so a per-decode hint costs no
    // allocation. Not thread safe -- see the "no dispatch in flight" contract.
    std::vector<int32_t>                           hint_experts_;
    // Scratch for the ranked lookup behind the confidence gate. Same
    // no-allocation, dispatch-thread-only contract as hint_experts_.
    std::vector<hash_oracle::ranked_expert>        hint_ranked_;
    // Last expert set hinted per layer. The same token set is now offered from
    // several points in one step (draft start, post-draft, and the ubatch), and
    // without this each would re-send an identical frame that the worker can
    // only discard. Suppressing the repeat costs one compare and keeps
    // hint_stats honest about how much was really offered.
    // Trade-off, on purpose: if a set recurs after its pages were evicted, the
    // repeat is skipped and one prefetch opportunity is lost. Strictly fewer
    // frames, never more reads.
    std::map<int32_t, std::vector<int32_t>>        last_hint_;
    // Router weights for predicted hints. Written only by register_router_layer()
    // at load time; read-only afterwards (same no-lock rationale as oracle_).
    std::map<int32_t, router_layer>                routers_;
    // Last PREDICTED set sent per target layer -- same repeat-suppression
    // trade-off as last_hint_, kept separate because the sets never coincide
    // with the hash-layer CERTAIN ones. Dispatch thread only.
    std::map<int32_t, std::vector<int32_t>>        last_pred_hint_;
    // N-gram hints have their own repeat history so router2 results do not
    // make an unchanged token-table result look new on the next step.
    std::map<int32_t, std::vector<int32_t>>        last_ngram_hint_;
    // Last dispatched expert set per layer, waiting to be offered as PREDICTED
    // for the next decode. Separate from last_pred_hint_ so a reuse frame is
    // not mistaken for a router2 frame (they can coincide, and the worker
    // would discard the second anyway).
    struct reuse_set {
        uint32_t             n_tokens = 1;
        std::vector<int32_t> experts;
    };
    std::map<int32_t, reuse_set>                   last_dispatched_;
    std::map<int32_t, std::vector<int32_t>>        last_reuse_hint_;
    // Scorer thread <-> dispatch thread handoff. pred_mutex_ guards the four
    // fields below; the scorer owns its own scratch.
    std::mutex                                     pred_mutex_;
    std::condition_variable                        pred_cv_;
    // First-snapshot inbox: only the earliest layer this decode is scored.
    // Later enqueues increment pred_dropped_ and leave the inbox alone.
    struct pred_job {
        int32_t            layer    = -1;
        int64_t            n_tokens = 0;
        std::vector<float> activations;
        bool               valid    = false;
        uint64_t           gen      = 0;   // pscore_gen_ at enqueue (decode step)
        uint32_t           tstep    = 0;   // pscore_tstep_ at enqueue (target decode step, for the age factor)
        std::chrono::steady_clock::time_point enq_t{};   // enqueue time, for queue-latency timing
    };
    // Legacy one-slot mailbox. Used verbatim (unconditional overwrite, no
    // count) when pred_queue_depth() == 0, for byte-identical default
    // behaviour. When the depth knob is set, pred_queue_ below is used
    // instead and this stays empty.
    pred_job                                       pred_inbox_;
    // Bounded FIFO used when WP_HINT_QUEUE_DEPTH > 0. push_back on
    // enqueue_prediction's dispatch thread, pop_front on the predictor
    // thread; both hold pred_mutex_ while touching it.
    std::deque<pred_job>                           pred_queue_;
    // High-water mark of pred_queue_.size(), i.e. the deepest backlog the
    // predictor ever fell behind by. Read this to size WP_HINT_QUEUE_DEPTH:
    // if the hwm keeps hitting the configured depth, the predictor is
    // structurally too slow for the offer rate at this K, and a deeper queue
    // only trades loss for staleness -- see pred_queue_overflow_.
    size_t                                         pred_queue_hwm_ = 0;
    struct pred_result {
        uint32_t             n_tokens = 0;
        std::vector<int32_t> experts;   // ascending union (repeat-suppression key)
        // Row-quota mode (WP_HINT_ROUTER2_ROW_QUOTA): priority-ordered tiers,
        // each ascending, whose union is `experts`. Sent as one frame per tier
        // so the worker's per-step cap truncates the LAST rows first. Empty =
        // legacy single vote-ranked set.
        std::vector<std::vector<int32_t>> tiers;
        // Provenance of the set: (decode gen, source layer) of the snapshot that produced it. With several
        // predictor threads a set for the same target can finish out of order; only a newer key overwrites.
        uint64_t             gen   = 0;
        int32_t              src   = -1;
    };
    // Ready sets awaiting flush, keyed by target layer (a newer set for the
    // same target overwrites -- same staleness argument).
    std::map<int32_t, pred_result>                 pred_ready_;
    // Expert-pages router2 has already offered this decode. WP_HINT_ROUTER2_PAGES
    // is a PER-DECODE cap (default 16), not per flush -- flush runs once per
    // MoE layer and a per-call cap never bound (measured 2026-08-19: +23k
    // spec_pageins when the 16-page cap reset 43x per token).
    size_t                                         router2_pages_this_decode_ = 0;
    // PSCORE admission state (WP_HINT_ROUTER2_PSCORE). pscore_gen_ is bumped by
    // begin_decode (dispatch thread) and stamped on each pred_job; the pages_
    // array (n_layer x n_expert, sized once on the first job) is guarded by
    // pscore_mutex_ (several predictor threads may run jobs) and validated lazily by comparing a page's
    // stamp to the job's gen, so a new step never clears anything. Lock order: pscore_mutex_ -> pred_mutex_.
    struct pscore_page {
        uint64_t stamp        = 0;   // gen the aggregates below belong to
        uint64_t eval_stamp   = 0;   // pscore_job_seq_ of the last job that listed it
        uint64_t hinted_stamp = 0;   // gen at which the page was admitted
        uint64_t d_mask       = 0;   // distinct distances naming the page (bit d, d < 64)
        float    margin = 0, prob = 0, gap = 0;
        int16_t  min_d = 0, rank = 0, row = 0;
    };
    uint64_t                                       pscore_gen_ = 0;
    uint64_t                                       pscore_job_seq_ = 0;
    std::vector<pscore_page>                       pscore_pages_;   // guarded by pscore_mutex_
    int32_t                                        pscore_n_layer_ = 0;   // guarded by pscore_mutex_
    std::mutex                                     pscore_mutex_;
    // Snapshots skipped because a newer snapshot with the same source layer was already queued (multi-thread only).
    std::atomic<uint64_t>                          pred_stale_{0};
    // Counters (predictor thread writes, end_decode reads).
    std::atomic<uint64_t>                          pscore_evaluated_{0};
    std::atomic<uint64_t>                          pscore_admitted_d_[64] = {};
    std::atomic<uint64_t>                          pscore_admitted_dec_[10] = {};
    void pscore_process_job(const pred_job & job, router2_scratch & scratch);
    // PSCORE "age" factor: target decode steps since expert e was last routed at
    // layer L. pscore_tstep_ counts TARGET decode/verify steps only (<= 32 rows,
    // layers 0..n_target-1); unlike pscore_gen_ (bumped by every begin_decode,
    // including prefill ubatches and the draft model's own decodes) it is advanced
    // by pscore_note_step() when the first target layer of a pass reaches dispatch.
    // pscore_routed_[L * n_expert + e] packs (step last routed << 32 | step routed
    // before that); 0 = never. Written on the dispatch thread by pscore_note_routing
    // AFTER the layer's predictions were enqueued, read on the predictor thread.
    // PSCORE layer rows of pscore_routed_ (set in the constructor from the MoE layer count; see pscore_n_target()).
    int32_t pscore_layer_cap_ = 0;
    int32_t pscore_n_target() const noexcept;
    void pscore_note_step(int32_t layer, int64_t n_tokens) noexcept;
    void pscore_note_routing(int32_t layer, const ggml_tensor * selected_experts, int64_t n_tokens,
                             int64_t n_expert_used) noexcept;
    uint32_t pscore_age(int32_t layer, int32_t expert, uint32_t tstep) const noexcept;
    std::unique_ptr<std::atomic<uint64_t>[]>       pscore_routed_;
    std::atomic<uint32_t>                          pscore_tstep_{ 0 };
    int32_t                                        pscore_prev_layer_    = -1;   // dispatch thread only
    int32_t                                        pscore_prefill_layer_ = -1;   // dispatch thread only
    bool                                           pred_snapshot_taken_ = false;
    // Prediction-cadence census (2026-08-19). offered = enqueue_prediction calls
    // (once per layer per forward pass); dropped = snapshots the latest-wins
    // mailbox overwrote before the scorer could take them; scored = snapshots
    // the scorer actually processed. offered - dropped should equal scored.
    // A high drop rate means the predictor is running far below once-per-layer
    // and the layers it does predict are chosen by thread timing.
    std::atomic<uint64_t>                          pred_offered_{0};
    std::atomic<uint64_t>                          pred_dropped_{0};
    std::atomic<uint64_t>                          pred_scored_{0};
    // Queue-path counters (WP_HINT_QUEUE_DEPTH > 0 only; stay 0 otherwise).
    // pred_queue_overflow_ is the loss pred_dropped_ could never see: a
    // snapshot that passed the same-decode first-wins gate but arrived while
    // pred_queue_depth() entries were already queued and undrained. That is
    // the count that should track down to ~0 as the knob is raised to cover
    // the real consumer lag; it does not track K, only depth vs. drain rate.
    std::atomic<uint64_t>                          pred_queue_overflow_{0};

  public:
    // Exposed so the decode path can log the cadence at end_decode.
    uint64_t pred_offered() const { return pred_offered_.load(std::memory_order_relaxed); }
    uint64_t pred_dropped() const { return pred_dropped_.load(std::memory_order_relaxed); }
    uint64_t pred_scored()  const { return pred_scored_.load(std::memory_order_relaxed); }
    uint64_t pred_stale()   const { return pred_stale_.load(std::memory_order_relaxed); }
    uint64_t pred_queue_overflow() const { return pred_queue_overflow_.load(std::memory_order_relaxed); }
    // Snapshot of the high-water mark. Not atomic -- only ever read from the
    // dispatch thread at end_decode(), same thread that (via pred_mutex_)
    // updates it, so a lock here would be for a race that cannot happen on
    // this read; kept simple rather than adding a fifth atomic.
    size_t pred_queue_high_water() const { return pred_queue_hwm_; }

  private:
    // MAD-LAB DS4-Flash pipeline-streams: per-dispatcher socket exclusivity.
    // A single-stream server never needed this -- exactly one thread ever
    // drove a `graph_dispatcher`'s decode, so compute()/compute_issue()/
    // compute_wait() (the ggml custom-op callbacks that do the actual
    // socket I/O -- see below) and the hint-send entry points
    // (prefetch_for_tokens/prefetch_ngram_for_tokens/flush_reuse_hints/
    // flush_predicted_hints, called from llama_context::decode() and from
    // inside compute()/compute_issue() respectively) were implicitly
    // serialized by there being only one caller thread.
    //
    // Pipeline-streams breaks that implicit invariant WITHOUT anyone
    // calling this dispatcher's sockets from two DIFFERENT stream threads:
    // a speculative draft context (ctx_dft) BORROWS its target's dispatcher
    // (src/llama-context.cpp:622-660, params.ctx_other), so ctx_dft2's
    // expert_dispatch IS THE SAME graph_dispatcher OBJECT as ctx_tgt2's.
    // common_speculative_draft() (called from
    // tools/server/server-context.cpp's pre_decode(), which this server
    // runs for BOTH streams sequentially on the MAIN thread) can invoke
    // llama_decode(ctx_dft2, ...) -- see the multiple llama_decode(ctx_dft,
    // ...) call sites in common/speculative.cpp -- which runs THIS SAME
    // dispatcher's compute()/compute_issue()/compute_wait() callbacks on
    // the MAIN thread, while stream_b_thread_ can simultaneously be
    // running llama_decode(ctx_tgt2, ...) against the identical dispatcher
    // object. Two threads, one dispatcher, its own sockets -- exactly the
    // "MUST NOT be called with a dispatch in flight: it writes to the same
    // sockets" hazard prefetch_for_tokens()'s doc comment already named,
    // now reachable via the draft-context path instead of a hint call
    // racing a dispatch on one thread.
    //
    // Fix: one mutex per dispatcher instance, held for the full duration of
    // every entry point that touches `remote` (the socket-owning
    // connection): compute()/compute_issue()/compute_wait() (the real
    // dispatch + publish path) and prefetch_for_tokens()/
    // prefetch_ngram_for_tokens()/flush_reuse_hints()/flush_predicted_hints()
    // (the hint-send path). Recursive because flush_predicted_hints() is
    // called from INSIDE compute()/compute_issue() (same thread, nested) --
    // a plain mutex would self-deadlock there. This does not serialize
    // stream A against stream B (separate graph_dispatcher instances,
    // separate mutexes) -- it only serializes a dispatcher against itself,
    // which is what "per-dispatcher socket exclusivity" means. Correctness
    // over hint throughput: a hint call that loses the race just declines
    // (mirrors the existing in_flight-declines-a-hint pattern) or, for the
    // rarer case of a dispatch itself blocking briefly on a same-dispatcher
    // hint flush already in progress, pays a short wait -- never a torn
    // frame on the wire.
    mutable std::recursive_mutex                  io_mutex_;

    bool                                           pred_stop_ = false;
    std::vector<std::thread>                       pred_threads_;   // WP_PREDICT_THREADS workers (see pred_thread_count)
    std::atomic<bool>                              pred_thread_started_{ false };
    std::unique_ptr<ngram_hint_table>              ngram_table_;
    int32_t                                        ngram_top_m_ = 0;
    int32_t                                        phantom_token_ = -1;
    std::vector<uint8_t>                           phantom_rows_;
    // WP_PREDICT_CAPTURE stream; opened on first record, closed in the dtor.
    FILE *                                         capture_file_ = nullptr;
    // WP_HINT_TRACE state. trace_step_ is bumped by begin_decode() (dispatch
    // thread, under io_mutex_) and read by trace_layer() on the same thread.
    struct trace_job {
        uint32_t              kind     = 1;   // 1 ROUTING (+PRED), 4 DRAFT, 5 BATCH, 6 LENS, 7 ACCEPT
        uint32_t              step     = 0;
        int32_t               layer    = -1;
        uint32_t              n_rows   = 0;
        uint32_t              k        = 0;
        uint32_t              phantom  = 0;   // bit r set = row r is a phantom (padding) row
        std::vector<int32_t>  ids;            // [n_rows][k]
        std::vector<float>    gate;           // [n_rows][k]
        std::vector<float>    activations;    // [n_rows][n_embd]; empty = routing only
        // kind 4/5 only. DRAFT: n_rows = n_slots, tokens[n_slots], conf[n_slots], hidden[n_slots][n_embd_h].
        // BATCH: n_rows, tokens[n_rows], pos0.
        std::vector<int32_t>  tokens;
        std::vector<float>    conf;
        std::vector<float>    hidden;
        uint32_t              n_embd_h = 0;
        uint32_t              flags    = 0;
        int32_t               anchor   = -1;
        int32_t               pos0     = -1;
        // kind 6 LENS: layer, n_rows, n_embd_h = n_embd, dtype, flags, blob = raw rows in dtype.
        // kind 7 ACCEPT: seq, n_rows = n_draft (draft ids in tokens), n_accepted,
        //                n_emitted, emitted[n_emitted], flags.
        uint32_t              dtype      = 0;   // 0 f32, 1 f16, 2 bf16
        int32_t               seq        = 0;
        uint32_t              n_accepted = 0;
        uint32_t              n_emitted  = 0;
        std::vector<int32_t>  emitted;
        std::vector<uint8_t>  blob;
    };
    void trace_push_aux(trace_job && job);
    std::mutex                                     trace_mutex_;
    std::condition_variable                        trace_cv_;
    std::deque<trace_job>                          trace_queue_;
    bool                                           trace_stop_ = false;
    std::thread                                    trace_thread_;
    std::atomic<bool>                              trace_thread_started_{ false };
    std::atomic<uint32_t>                          trace_step_{ 0 };
    std::atomic<uint64_t>                          trace_dropped_pred_{ 0 };
    std::atomic<uint64_t>                          trace_dropped_all_{ 0 };
    std::atomic<uint64_t>                          next_seq_id{ 1 };
    std::map<int32_t, std::unique_ptr<op_context>> op_contexts;
    std::map<int32_t, ggml_tensor *>                wait_tensors_;
    ggml_context *                                 graph_build_ctx_ = nullptr;
    int32_t                                         last_issue_layer_ = -1;
    int32_t                                         last_expanded_wait_layer_ = -1;
    // Per row group (0..3 = A..D) copies of the two order-check fields above.
    int32_t                                         last_group_issue_layer_[4] = { -1, -1, -1, -1 };
    int32_t                                         last_group_wait_layer_[4] = { -1, -1, -1, -1 };
    std::atomic<bool>                              failed_{ false };
    mutable std::mutex                             failure_mutex_;
    std::string                                    failure_message_;
    bool                                           collect_stats_ = false;
    FILE *                                         forward_log_ = nullptr;
    FILE *                                         layer_trace_ = nullptr;
    struct layer_trace_record {
        uint64_t dense_ns = 0;
        std::chrono::steady_clock::time_point dense_started{};
        bool dense_active = false;
    };
    std::map<int32_t, layer_trace_record>          layer_traces_;
    struct spine_profile_record {
        std::chrono::steady_clock::time_point begin{};
        std::chrono::steady_clock::time_point issue_started{};
        std::chrono::steady_clock::time_point first_issue{};
        std::chrono::steady_clock::time_point last_wait_end{};
        std::map<int32_t, std::chrono::steady_clock::time_point> issue_ended;
        spine_profile_stats stats{};
        bool active = false;
        bool issue_active = false;
        bool have_first_issue = false;
        bool have_last_wait = false;
    };
    spine_profile_record                            spine_profile_;
    struct spine_layer_profile_record {
        uint64_t ns_pre = 0;
        uint64_t ns_issue = 0;
        uint64_t ns_wait = 0;
        uint64_t ns_post = 0;
        // ns_gap: wall time between finish_dispatch() returning (ns_wait's
        // stopping point is INSIDE that call, at the reader-recorded
        // last_response -- see layer_trace_stats::fold_block_ns/
        // tail_after_last_byte_ns for what fills that inner part) and
        // spine_layer_profile_post_begin() being called for this layer's
        // last chunk -- i.e. graph-thread time (zero_phantom_rows() plus the
        // chunk_count>1 stats-merge bookkeeping in compute_wait(), see
        // pipe-expert-dispatch-graph.cpp) counted in neither ms_wait nor
        // ms_post. Zero unless WP_SPINE_LAYER_PROFILE is set.
        uint64_t ns_gap = 0;
        std::chrono::steady_clock::time_point start{};
        std::chrono::steady_clock::time_point issue_begin{};
        std::chrono::steady_clock::time_point post_begin{};
        std::chrono::steady_clock::time_point end{};
        // finish_return: dispatch_clock::now() taken right after
        // remote.finish_dispatch() returns in compute_wait(), i.e. right
        // after ns_wait's window closes on the graph thread. Used only to
        // compute ns_gap once post_begin is known.
        std::chrono::steady_clock::time_point finish_return{};
        std::vector<std::string> split_backends;
        int last_split_id = -1;
        bool have_start = false;
        bool have_issue = false;
        bool have_post = false;
        bool have_end = false;
        bool have_finish_return = false;
    };
    struct spine_layer_profile_state {
        uint64_t ubatch_index = 0;
        uint32_t n_tokens = 0;
        std::chrono::steady_clock::time_point begin{};
        std::map<int32_t, spine_layer_profile_record> layers;
        std::map<int32_t, std::chrono::steady_clock::time_point> layer_boundaries;
        bool active = false;
    };
    spine_layer_profile_state                       spine_layer_profile_;
    std::chrono::steady_clock::time_point          decode_t0_{};
    bool                                           decode_active_ = false;
    size_t                                         decode_layers_ = 0;
    uint64_t                                       decode_ns_pack_ = 0;
    uint64_t                                       decode_ns_issue_ = 0;
    uint64_t                                       decode_ns_wait_ = 0;
    uint64_t                                       decode_ns_unpack_ = 0;
    uint64_t                                       decode_ns_total_ = 0;
    uint64_t                                       decode_ns_fold_overlapped_ = 0;
    uint64_t                                       decode_n_partials_folded_early_ = 0;
    uint64_t                                       decode_first_await_in_flight_ = 0;
    // Max over the decode's layers of dispatch_stats::max_in_flight -- see the
    // comment on that field. Distinct from decode_first_await_in_flight_'s
    // average: this is a peak-of-peaks, so it catches a single layer's
    // cross-layer overlap even if most layers show none.
    size_t                                         decode_max_in_flight_ = 0;
    // n_tokens of the ubatch this decode call is serving: >1 = prefill, 1 = decode.
    // Recorded in compute() (where n_tokens is already in hand) rather than passed
    // through begin_decode(), so the RAII scope in llama-context.cpp is untouched.
    uint32_t                                       decode_n_tokens_ = 0;
    std::vector<worker_dispatch_stats>             decode_workers_;
    // WP_ASYNC_ISSUE_GPU: declared last so it is destroyed first (its thread calls back into this object).
    pipe_async_issue::poller                       async_poller_;
    // WP_LOCAL_SKIP_WAIT_ADD async: number of op_contexts whose decode_snap.skip_wait is true. Incremented by
    // note_skip_wait_built (false -> true), decremented by build_issue (true -> false). Persistent across reused graphs;
    // end_decode joins the poller on every decode step while it is > 0.
    std::atomic<int32_t>                           skip_ctx_count_{ 0 };
    std::map<size_t, wait_slot *>                  async_ring_lane_slot_;   // ring poller lane -> its ring wait slot (set at lane registration)
};

}  // namespace pipe_expert_dispatcher
