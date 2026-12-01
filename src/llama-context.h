#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-inkling-fast.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-moe-cache.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <array>
#include <map>
#include <vector>

struct llama_model;
class llama_batch_allocr;
struct pipe_tp_comm; // cross-host tensor-parallel exchange, src/pipeline/pipe-tp-comm.h
class llama_moe_cache;

class llama_io_read_i;
class llama_io_write_i;

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;

namespace pipe_expert_dispatcher {
class graph_dispatcher;
}

// stores copy of the memory in device buffer. used for fast state save/load
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

struct llama_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params);

    ~llama_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();

    void synchronize();

    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const;

    // Offer the hash-layer experts of `tokens` to the expert workers ahead of the
    // forward pass that will consume them. See llama_expert_prefetch_hint.
    // Returns hint frames sent; 0 whenever the feature or the dispatcher is off.
    int expert_prefetch_hint(const llama_token * tokens, int n_tokens, int n_certain = -1,
                             const float * conf = nullptr);

    // WP_HINT_TRACE type 4 DRAFT (see llama_hint_trace_draft in llama-ext.h).
    bool hint_trace_enabled() const;
    void hint_trace_draft(uint32_t n_slots, const llama_token * tokens, const float * conf,
                          llama_token anchor, const float * hidden, uint32_t n_embd_h, uint32_t flags);
    // WP_HINT_TRACE type 7 ACCEPT (see llama_hint_trace_accept in llama-ext.h).
    void hint_trace_accept(llama_seq_id seq, uint32_t n_draft, const llama_token * draft,
                           uint32_t n_accepted, const llama_token * emitted, uint32_t n_emitted, uint32_t flags);

    ggml_backend_sched_t get_sched() const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);

    // MAD-LAB logits-on-head: project already-output_norm'd hidden states
    // ([n_tokens][n_embd], F32, row-major) through the LM head straight into this
    // context's logits buffer. For a dense-segment HEAD whose band graph stops
    // before the LM head but which still holds output.weight. See the definition.
    // `out` (optional) redirects the result into a caller buffer instead of this
    // context's logits, leaving this context's output state untouched.
    bool output_project(const float * hidden, int32_t n_tokens, float * out = nullptr);

    // MAD-LAB speculative services. A sidecar draft (DFlash/DSpark) ships neither a
    // token_embd nor an output.weight and used to borrow the target's through
    // ctx_other. That is impossible when the target is Meta-split, so the two borrowed
    // ops are performed HERE, on the context that owns the tensors, and the results are
    // handed to the draft as plain buffers. See the definitions.

    // gather token_embd rows on THIS context: out is [n_tokens][n_embd] F32 row-major.
    bool token_embed_gather(const llama_token * tokens, int32_t n_tokens, float * out);

    // replay the DSpark Markov/confidence head on THIS (draft) context, over base
    // logits projected elsewhere. base is [n_tokens][n_vocab] row-major, hidden is
    // [n_tokens][n_embd]; the biased logits land in this context's own logits buffer
    // and out_conf ([n_tokens], may be null) receives the acceptance confidences.
    bool dspark_markov_head(const float * base,
                            const llama_token * tokens,
                            const float * hidden,
                            int32_t n_tokens,
                            int32_t n_blocks,
                            float * out_conf);

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);

    // MAD-LAB: opt-in second nextn-embedding staging path -- see the
    // extraction block in llama_context::decode() (search "nextn_stage") and
    // draft-sync-cost-0912.txt for why this exists. nextn_stage_enable() is
    // idempotent; safe to call every process() invocation. Every other
    // context (staging never enabled) pays exactly one `if` per ubatch and
    // is otherwise unaffected -- embd_nextn/get_embeddings_nextn() and their
    // existing callers are untouched.
    void nextn_stage_enable();

    // Which stage slot (0 or 1) the CURRENT/most-recent decode() call wrote
    // (or will write) its nextn rows into. A caller that wants to read a
    // SPECIFIC decode() call's staged rows later must record this value
    // right after that call, then pass it back to
    // get_embeddings_nextn_staged_at() -- do NOT assume "the other slot
    // from whatever is current now": that only holds if exactly one more
    // decode() call has happened in between, which is not true across a
    // flush with nothing left to overlap (see draft-sync-cost-0912.txt,
    // the have=0/need=N fix). No sync needed, just an int read.
    int nextn_stage_index() const { return nextn_stage_write; }

    // Wall time (ns) spent on the nextn staging copy during the most
    // recent decode() call -- see nextn_stage_copy_ns's declaration below.
    uint64_t wp_nextn_stage_copy_ns() const { return nextn_stage_copy_ns; }

    // Returns the nextn rows staged by the decode() call that wrote slot
    // `slot` (0 or 1, from nextn_stage_index() taken right after that
    // call), after synchronizing so it is safe to read, plus how many rows
    // are valid in it. Returns nullptr / *n_tokens_out = 0 if staging was
    // never enabled or that slot has not been written yet.
    const float * get_embeddings_nextn_staged_at(int slot, uint32_t * n_tokens_out);

    // Device copy of the same staged rows (single device, prompt-sized calls): the F32
    // [n_embd, n_batch] VRAM slot written by that decode() call, or nullptr if that call staged
    // through the host only. Only the last row of each ubatch reaches the host slot then.
    ggml_tensor * get_nextn_stage_device(int slot) const;

    // Draft side: the next decode() reads embd_state batch rows >= shift from `src` rows
    // (row - shift) on the device instead of the batch's host buffer. One-shot; nullptr clears.
    void set_embd_state_device(ggml_tensor * src, int32_t shift) { embd_state_dev_src = src; embd_state_dev_shift = shift; }

    // dense-segment head: the nextn buffer is filled from the tail segment's
    // wire sideband instead of the local graph, which never sets the width.
    // The wire owner declares it here so *_ith accessors stride correctly.
    void set_embeddings_nextn_width(uint32_t w) { n_embd_nextn = w; }

    float * get_embeddings_layer_inp(uint32_t lid);

    // Wait for lid's embd_layer_inp copy to land, then return it (same
    // return value/contract as get_embeddings_layer_inp() above -- this is
    // what llama_get_embeddings_layer_inp() actually calls). Behind
    // WP_LAYER_INP_NARROW_SYNC=1 (default: unset), narrows that wait to
    // embd_layer_inp_event[lid]/embd_layer_inp_backend[lid] instead of a
    // full synchronize() -- but only when output_reorder() has nothing
    // pending: a pending reorder touches EVERY output buffer (logits, embd,
    // embd_nextn, sampling, as well as embd_layer_inp for every OTHER lid),
    // most of which this narrow wait says nothing about, and output_reorder()
    // consumes output_swaps on its first call -- so falls back to a full
    // synchronize() whenever output_swaps is non-empty, or when this lid has
    // never been extracted (no event/backend recorded yet). See
    // embd_layer_inp_event/embd_layer_inp_backend below.
    float * sync_embeddings_layer_inp(uint32_t lid);

    ggml_tensor * get_layer_inp_dev() const { return layer_inp_dev; }
    ggml_tensor * get_h_nextn_dev()   const { return h_nextn_dev; }

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    bool get_causal_attn() const;

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_embeddings (bool value);
    void set_embeddings_nextn(bool value, bool masked);

    // DSpark speculative sampling (see llama_cparams::dspark_sample)
    void set_dspark_sampling(bool value);
    void set_dspark_noise(const float * noise, const float * inv_t, const llama_seq_id * seq_ids,
                          int64_t n_vocab, int64_t n_blocks, int64_t block_len);
    bool get_dspark_noise_applied() const { return dspark_state.applied; }
    // DSpark fast path (src/llama-dspark-fast.cpp): f_rnn ring tensor and the rope parameters the graphs use
    ggml_tensor * get_dspark_frnn_ring() const { return dspark_state.frnn_ring; }
    float get_rope_freq_base()  const { return cparams.rope_freq_base; }
    float get_rope_freq_scale() const { return cparams.rope_freq_scale; }
    void set_dspark_frnn(const float * rows, const llama_seq_id * seq_ids, int64_t n_embd, int64_t n_blocks);
    // DSPARK_DEV_PATH: device f_rnn ring (see llama_dspark_sample_state), allocated once per context
    bool set_dspark_frnn_ring_init(int64_t n_embd, int64_t cap);
    void set_dspark_frnn_ring_idx(const int32_t * idx, int64_t n);
    void set_dspark_frnn_inj_idx(const int64_t * idx, int64_t n);
    void set_no_output_head(bool value);
    void set_embeddings_layer_inp(uint32_t lid, bool enable);

    // MAD-LAB interior taps: reserve the host buffer for a layer whose rows this
    // context cannot compute (it lies outside this process's pipeline band) and will be
    // handed over the wire instead. Unlike set_embeddings_layer_inp() this does NOT arm
    // the graph-output path, which would assert on the missing tensor.
    void set_embeddings_layer_inp_external(uint32_t lid, bool enable);
    bool is_embeddings_layer_inp_external(uint32_t lid) const;
    // Install [n_tokens][n_embd] F32 row-major rows, in batch order, for an armed layer.
    // see llama_set_layer_inp_tail (llama-ext.h)
    void set_layer_inp_tail(int32_t n_tail);
    bool set_layer_inp_data(uint32_t lid, const float * data, int32_t n_tokens);

    void set_embeddings_layer_inp_dev(bool value);

    // whether decode accepts entries whose embd is a row of ctx_other's layer input device buffer
    bool supports_embd_row() const;

    // h_nextn device buffer, see llama_set_embeddings_nextn_dev()
    bool set_embeddings_nextn_dev(bool value);
    bool get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out);
    bool set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data);

    // state rows read from the h_nextn device buffer of ctx_src, see llama_set_ctx_state_src()
    bool set_ctx_state_src(llama_context * ctx_src);
    bool supports_state_row() const;
    void set_nextn_layer_offset(int32_t offset);
    void set_causal_attn(bool value);

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret,
                ggml_backend_sched_t sched_override = nullptr,
                    llm_graph_result * res_override = nullptr,
                              bool defer_compute = false,
                              bool disable_reuse = false);

    // WP_QWEN4EXP_LAYER_CUT (Stage 3): true only for LLM_ARCH_QWEN4EXP,
    // LLM_GRAPH_TYPE_DEFAULT, a normal (non-draft) context, pooling_type NONE,
    // and ubatch.n_tokens >= 64 -- see the .cpp for the full gate, including the
    // exclusions this file adds beyond the architect's list (output_layer_inp).
    bool layer_cut_eligible(const llama_ubatch & ubatch, llm_graph_type gtype) const;

    // sparse_outputs: honour the per-token output flags (fork, legacy llama_batch with logits)
    int encode(const llama_batch_ext & batch_inp, bool sparse_outputs = false);
    int decode(const llama_batch_ext & batch_inp);

    // compat version
    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    // MAD-LAB (WP_CKPT_ASYNC): implementation of llama_ckpt_async_capture() (llama-ext.h).
    // A member function (not a free function) only because it needs state_seq_write_data(),
    // which is private below -- everything else about it lives at namespace scope in
    // llama-context.cpp, right next to state_seq_get_data(). `is_dft` selects which
    // persistent pinned ring (ckpt_pinned_tgt/ckpt_pinned_dft below) this capture uses.
    llama_ckpt_async_handle_t ckpt_async_capture(llama_seq_id seq_id, llama_state_seq_flags flags, uint8_t * dst, size_t size, bool is_dft);

    // MAD-LAB (WP_CKPT_ASYNC): persistent pinned host staging for context-checkpoint
    // capture. MEASURED (wp-ckpt-async-pinned-alloc-0918): allocating (and freeing) a
    // fresh ~150 MiB pinned buffer per capture cost 90 ms in the best case and
    // 1.3-2.6 s when a prior pinned allocation/DMA was still outstanding -- pinned
    // host memory registration is a driver-wide, effectively-serializing operation on
    // CUDA/HIP, not something to do on a per-checkpoint hot path. So: allocate each
    // ring slot's buffer ONCE (grow-only -- see ckpt_async_capture()), never free it
    // back per capture; only llama_context's own destruction frees it (via
    // ggml_backend_buffer_ptr). Two rotating slots per direction, not one, because the
    // common shape that motivated this feature is TWO checkpoints created back-to-back
    // in the same prompt (near-end + tail) -- with 2 slots they land in DIFFERENT
    // buffers and never have to wait on each other's still-in-flight DMA just to start;
    // only the 3rd capture in a row (rare -- n_ctx_checkpoints defaults to far fewer
    // per prompt) would need to wait for slot 0's 2-captures-ago occupant, which by
    // then has had a full checkpoint's worth of time to land.
    struct pinned_slot {
        ggml_backend_buffer_ptr  buf;
        size_t                   cap   = 0;
        llama_ckpt_async_state * owner = nullptr; // non-owning; see llama-context.cpp
    };
    pinned_slot ckpt_pinned_tgt[2];
    pinned_slot ckpt_pinned_dft[2];
    uint32_t    ckpt_pinned_next_tgt = 0;
    uint32_t    ckpt_pinned_next_dft = 0;

    // MAD-LAB (WP_CKPT_ASYNC): registry of every llama_ckpt_async_state currently
    // outstanding (captured, not yet landed-and-detached by a wait or a pool slot
    // reclaim) through THIS context. Non-owning -- each state is heap-owned by
    // whichever common_prompt_checkpoint holds its handle.
    //
    // Why this exists (crash fixed 2026-09-18): tools/server's
    // server_context_impl frees its llama_context BEFORE destroying its
    // server_slot objects, whose std::list<common_prompt_checkpoint> can still
    // hold outstanding handles -- ~common_prompt_checkpoint() unconditionally
    // waits (wait_tgt()/wait_dft(), the "slot release" deadline), and that wait
    // used to dereference ckpt_pinned_tgt/dft above, which is already-freed
    // memory by then. ckpt_async_teardown() (called first thing in
    // ~llama_context(), while the pool/backends are still alive) finishes every
    // entry here for real (lands the bytes -- still safe: the checkpoints that
    // own them have NOT been destroyed yet in this ordering) and then detaches
    // it (state->owner_ctx = state->slot = nullptr) so a LATER wait -- from a
    // checkpoint destructor running after this llama_context is gone -- finds
    // llama_ckpt_async_state::done already true and touches neither the pool
    // nor this (by-then-dangling) llama_context* again. Safe regardless of
    // which order the caller destroys things in: if a checkpoint is destroyed
    // (and waits) BEFORE this context is, that wait already removed itself
    // from this registry (see llama_ckpt_async_wait()), so teardown here simply
    // finds fewer entries.
    std::vector<llama_ckpt_async_state *> ckpt_async_live;
    void ckpt_async_teardown();

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch_ext                & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs);

    void output_reorder();

    // LLAMA_GPU_ARGMAX: per-output argmax read back from the graph (rows match the logits rows), and the
    // logits readback of a single-ubatch decode deferred until something reads the logits
    std::vector<int32_t> wp_argmax;
    bool                 wp_argmax_valid = false;
    // DSPARK_PROXY_CONF: per-row softmax probability of wp_argmax (same row layout), valid with wp_argmax_valid
    std::vector<float>   wp_dspark_conf;
    bool                 wp_dspark_conf_valid = false;
    // LLAMA_GPU_TOPK: per-row top-Kc ids and their exact logits (row stride wp_topk_kc)
    std::vector<int32_t> wp_topk_ids;
    std::vector<float>   wp_topk_vals;
    int64_t              wp_topk_kc    = 0;
    bool                 wp_topk_valid = false;
    struct {
        bool           pending = false;
        ggml_tensor *  t       = nullptr;
        ggml_backend_t backend = nullptr;
        int64_t        dst_row = 0;
        int64_t        n_copy  = 0;
    } wp_lazy_logits;
    void wp_materialize_logits();
    void wp_flush_lazy_logits();

    // LLAMA_GPU_ARGMAX under tensor split: one tiny argmax graph per local vocab shard (see wp_tp_argmax_read)
    struct wp_tp_shard {
        ggml_backend_t          backend = nullptr;
        ggml_context_ptr        ctx;
        ggml_backend_buffer_ptr buf;
        ggml_cgraph *           gf    = nullptr;
        ggml_tensor *           in    = nullptr; // the shard tensor this graph reads (not owned)
        void *                  in_data = nullptr; // in->data when the graph was built (cache key)
        int64_t                 in_ne1  = -1;      // in->ne[1] when the graph was built (cache key)
        ggml_tensor *           out   = nullptr;
        int64_t                 n_tok = -1;
    };
    std::vector<wp_tp_shard> wp_tp_shards;
    bool wp_tp_argmax_read(ggml_tensor * t_logits, ggml_backend_t backend_res, int64_t n_copy, int64_t dst_row);

public:
    llama_token get_argmax_ith(int32_t i);
    bool        get_gumbel_rows(const int32_t * idx, int32_t n, const float * inv_temp, const uint64_t * keys,
                                const llama_token * ban, int32_t n_ban, llama_token * out);
    bool        get_reject_rows(const int32_t * idx, int32_t n, const float * inv_temp, const uint64_t * keys,
                                const llama_token * excl, const llama_token * ban, int32_t n_ban, float * out);
    float       get_dspark_conf_ith(int32_t i); // DSPARK_PROXY_CONF: -1 when not produced
    int32_t     get_topk_ith(int32_t i, llama_token * ids, float * vals, int32_t n);

    // IKF_CHAIN session (RDNA4_INKLING_FAST): the engine's chain API, false / 0 when there is no engine (see llama.h)
    bool        chain_begin(const llama_seq_id * seqs, const llama_token * anchors, int32_t n_slots, int32_t width);
    bool        chain_set_sampling(int32_t slot, float temp, int32_t top_k, float top_p, float min_p, uint64_t seed);
    bool        chain_step();
    bool        chain_read(int32_t round, const int32_t ** rec, const int32_t ** btok);
    int32_t     chain_rounds_left();
    bool        chain_end(llama_pos * out_n_past, llama_token * out_anchor);
    int32_t     chain_last_error() const;
    bool        chain_finish();

private:

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    bool extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens,
                              ggml_backend_sched_t sched_override = nullptr, size_t n_batch_tokens = 0);

    // llama_set_layer_inp_tail: only the last layer_inp_tail rows of each decode batch are
    // read by the tap's consumer, so extract_layer_inputs skips ubatches entirely before them
    int32_t layer_inp_tail = 0;

    // (re)allocate the device buffer for cparams.embeddings_layer_inp_dev
    void layer_inp_dev_alloc();

    // (re)allocate the device buffer for cparams.embeddings_nextn_dev, false if it does not fit
    bool h_nextn_dev_alloc();

    ggml_backend_t backend_from_dev(ggml_backend_dev_t dev) const;

    //
    // graph
    //

public:
    uint32_t graph_max_nodes() const;

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched,
                              ggml_backend_sched_t sched_override = nullptr,
                              ggml_cgraph * gf_pair = nullptr,
                              ggml_backend_sched_t sched_pair = nullptr);

    // reserve a graph with a dummy ubatch of the specified size
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);

    // WP_STEP_STATS=1: SUM of graph_compute() wall-ns across every ubatch
    // of the most recently completed decode() call on this context (reset
    // to 0 at decode() entry, accumulated in process_ubatch() -- see
    // llama-context.cpp). Lets a caller with only this class's public
    // surface (e.g. tools/server/server-context.cpp, which already
    // includes this header directly) split "trunk llama_decode total" into
    // "graph_compute" vs "everything else in llama_decode" without
    // re-timing graph_compute itself, and without undercounting a decode()
    // call that splits into multiple ubatches (e.g. a wide prefill batch).
    // 0 when WP_STEP_STATS is unset or before the first decode() call.
    uint64_t wp_last_graph_compute_ns() const { return wp_last_gc_ns; }

private:

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype,
                  ggml_backend_sched_t sched_override = nullptr) const;

    // WP_QWEN4EXP_LAYER_CUT (Stage 3) serial stage-list executor: replaces only
    // the whole-graph execution decision at the graph_compute(res->get_gf(), ...)
    // seam. Each of the 49 stages goes through the existing scheduler/
    // graph_compute path, one at a time, before the next stage is built --
    // no second outstanding dispatch (stage-2's k_max_open_dispatches=1 is
    // unaffected: every stage waits before the next issues).
    llm_graph_result * process_ubatch_staged(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret);

    llm_graph_cb graph_get_cb(ggml_backend_sched_t sched_override = nullptr) const;

    // parameters defining the backend scheduler instance
    struct sched_params {
        size_t max_nodes  = 0;
        bool   parallel   = false;
        bool   op_offload = false;

        // a scheduler can serve any graph of up to max_nodes nodes
        bool can_reuse(const sched_params & other) const {
            return parallel   == other.parallel
                && op_offload == other.op_offload
                && max_nodes  <= other.max_nodes;
        }
    };

    // create a new backend scheduler with the given parameters, unless the current one can be reused
    void sched_new(const sched_params & params);

    // ggml_backend_sched copy callback, copies only the experts used by MUL_MAT_ID and updates the MoE cache
    static bool sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data);

    // ggml_backend_sched realloc callback, counts and traces the graph reallocations of this context
    static void sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // disable auto fused ops (Flash Attention, Gated Delta Net) whose op lands on a device
    // that differs from the layer it belongs to (usually due to missing backend support)
    void resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

public:
    //
    // cross-host tensor parallelism, lockstep control channel (M3)
    // implementation: src/llama-tp-lockstep.cpp
    //

    bool tp_enabled()   const { return tp_comm != nullptr; }
    bool tp_is_leader() const { return tp_comm != nullptr &&  tp_is_rank0; }
    bool tp_is_follower() const { return tp_comm != nullptr && !tp_is_rank0; }

    // Startup equality gate. Both ranks send their own HELLO and compare the peer's; a mismatch
    // is a startup failure, never a silent divergence (spec D.2). Returns false with the reason
    // already logged.
    bool tp_hello_exchange(uint32_t n_world, uint32_t rank_first, uint32_t n_local,
                           uint32_t type_k, uint32_t type_v);

    // Leader side. Mirror one batch / one memory mutation to the follower before performing it
    // locally. Returns false when the peer connection is gone, which the caller turns into a
    // failed decode rather than a hang.
    bool tp_mirror_batch(const llama_batch & batch, bool is_encode);
    bool tp_mirror_batch(const llama_batch_ext & batch, bool is_encode);
    bool tp_mirror_ctrl (uint8_t op, int32_t a, int32_t b, int32_t c, int32_t d, uint8_t b0);

    // Follower side. Receive and apply exactly one message. Returns a llama_tp_step_status.
    int tp_follower_step();

    llama_memory_i * tp_memory() const { return memory.get(); }

    // Per-decode lockstep trace, WP_TP_TRACE=1 only. Called from the tail of decode()/encode() on
    // BOTH ranks with the numbers that have to agree; see llama_tp_trace_enabled().
    void tp_trace_decode(bool is_encode, uint32_t n_tokens_all, uint32_t n_outputs_all,
                         uint32_t n_ubatches, llama_pos pos_first, llama_pos pos_last) const;

private:

    //
    // members
    //

    const llama_model & model;

    llama_cparams cparams;
    llama_dspark_sample_state dspark_state;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    llama_memory_ptr memory;
    llama_moe_cache_ptr moe_cache;

    // RDNA4_INKLING_FAST: dedicated inkling2 path (src/llama-inkling-fast.h); null when off
    std::unique_ptr<llama_inkling_fast> inkling_fast;

    // MAD-LAB: the target context owns the dispatcher; speculative contexts borrow it.
    std::unique_ptr<pipe_expert_dispatcher::graph_dispatcher> expert_dispatch_owned;
    pipe_expert_dispatcher::graph_dispatcher * expert_dispatch = nullptr;

    // WP_STEP_STATS (see wp_last_graph_compute_ns() above); reset to 0 at
    // llama_context::decode() entry, summed across ubatches in process_ubatch().
    uint64_t wp_last_gc_ns = 0;

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // hidden state required by the nextn layers (2-dimensional array: [n_outputs][n_embd])
    // populated only when cparams.embeddings_nextn is enabled and the model graph
    // sets llm_graph_result::t_h_nextn
    buffer_view<float> embd_nextn = {nullptr, 0};
    // MAD-LAB: nextn rows follow the graph tensor width, which can vary by graph.
    uint32_t n_embd_nextn = 0;

    // MAD-LAB: opt-in second nextn-embedding staging buffer (see
    // nextn_stage_enable() / get_embeddings_nextn_staged_at() above). Two
    // plain host vectors, ping-ponged one decode() call at a time, entirely
    // separate from embd_nextn/buf_output so this never touches (or is
    // touched by) the existing single-buffer path every other caller uses.
    bool                     nextn_stage_enabled = false;
    int                      nextn_stage_write   = 0; // slot index written by the CURRENT decode() call
    std::vector<float>       nextn_stage[2];
    uint32_t                 nextn_stage_n_tokens[2] = {0, 0};
    // MAD-LAB: incremented once per top-level decode() call while staging is
    // enabled, so WP_SPEC_PREFILL_STATS log lines can pair a "wrote chunk N"
    // line with the "resolved chunk N" line in common/speculative.cpp.
    uint64_t                 nextn_stage_chunk_id = 0;

    // MAD-LAB: wall time (ns) spent issuing the nextn staging copy
    // (ggml_backend_tensor_get_async into nextn_stage[]) during the MOST
    // RECENT top-level decode() call -- reset to 0 at the top of every
    // decode() call, summed across that call's ubatches, same
    // reset-then-sum shape as wp_last_gc_ns (WP_STEP_STATS) above. Only
    // accumulated when WP_SPEC_PREFILL_STATS is set (see
    // wp_spec_prefill_stats_enabled() in llama-context.cpp); 0 otherwise.
    // Read back via llama_get_nextn_stage_copy_ns() so a caller
    // (server-context.cpp's decode()) can fold it into its own per-prompt
    // accumulator right after each llama_decode(ctx_tgt, ...) call -- this
    // is NOT part of common_speculative's a/b/c buckets (which live
    // entirely inside common_speculative_process()); it measures something
    // those buckets cannot see: time spent INSIDE llama_context::decode()
    // itself, extracting/copying nextn rows for the whole batch, per
    // target decode call, independent of whether/when draft-mtp later
    // reads them.
    uint64_t                 nextn_stage_copy_ns = 0;

    // MAD-LAB (pinned-host nextn staging, WP_MTP_HANDOFF, default "pinned";
    // "host" reverts to the plain pageable nextn_stage[] vectors above,
    // read with a full ctx->synchronize(), i.e. byte-for-byte the original
    // pre-this-diff behavior, kept as the A/B control). See
    // draft-handoff-device-0912.txt for the full design and the two prior,
    // reverted attempts (device-resident write+read machinery, removed).
    //
    // Root cause this targets directly: ggml_backend_tensor_get_async()'s
    // D2H copy is executed SYNCHRONOUSLY by the CUDA/HIP runtime whenever
    // its host destination is PAGEABLE memory, regardless of the "async"
    // name -- a plain std::vector<float> (nextn_stage[] above) is pageable.
    // A page-locked (pinned, cudaMallocHost-backed) destination does not
    // have this problem; the exact same get_async() call becomes genuinely
    // asynchronous with no other change needed.
    //
    // Decided once in nextn_stage_enable() from getenv("WP_MTP_HANDOFF").
    bool nextn_stage_pinned_enabled = false;

    // Row capacity of EACH pinned slot -- sized to n_batch (cparams.n_batch)
    // x n_embd at first allocation (nextn_stage_pinned_ensure(), called from
    // the decode() extraction block once n_embd -- the nextn width -- is
    // known), matching a prompt chunk's worst-case width; grow-only if a
    // wider need is ever seen (should not happen in normal operation, but
    // costs nothing to allow). Same for both slots (allocated together).
    uint32_t nextn_stage_pinned_cap = 0;

    // Per slot: the pinned host buffer (ggml_backend_buft_alloc_buffer() on
    // ggml_backend_dev_host_buffer_type(nextn device) -- that device's own host-
    // pinned allocator, cudaMallocHost/hipHostMalloc-backed) and a cached
    // float* into it (ggml_backend_buffer_get_base()), F32
    // [n_embd, nextn_stage_pinned_cap].
    ggml_backend_buffer_ptr nextn_stage_pinned_buf[2];
    float *                 nextn_stage_pinned_data[2] = {nullptr, nullptr};

    // Per slot: a CUDA/HIP event (ggml_backend_event_new() on the nextn
    // device's OWN device, NOT the meta backend -- ggml-backend-meta.cpp's
    // event_new/event_record/event_synchronize are all nullptr, "Not
    // implemented"; the underlying simple CUDA/HIP backend genuinely
    // supports events, which is the whole point of reaching it directly via
    // the meta accessors below) allocated once per slot and re-recorded
    // (ggml_backend_event_record(), not reallocated) after every extraction
    // write into that slot. nullptr if ggml_backend_event_new() returned
    // null for this device (no event support -- resolve_pending()'s
    // ggml_backend_event_synchronize() call degrades to a no-op in that
    // case, which is only safe if the device path was never actually armed;
    // guarded in the extraction block, see nextn_stage_pinned_ensure()).
    ggml_backend_event_t    nextn_stage_event[2] = {nullptr, nullptr};

    // Lazily allocate nextn_stage_pinned_buf[0]/[1] (to cparams.n_batch x
    // n_embd rows each) and nextn_stage_event[0]/[1], once, the first time
    // the extraction block needs them. Returns false (and leaves
    // nextn_stage_pinned_enabled = false for the rest of this context's
    // lifetime, falling back to the plain pageable nextn_stage[] path
    // transparently) if allocation fails for any reason -- a pinned host
    // allocation can fail (fragmentation, cgroup/ulimit on locked memory)
    // in ways a plain std::vector never does, so this is a real fallback
    // path, not just defensive code.
    bool nextn_stage_pinned_ensure(ggml_backend_t backend0, uint32_t n_embd);

    // see get_nextn_stage_device()
    ggml_context *        nextn_stage_dev_ctx      = nullptr;
    ggml_backend_buffer_t nextn_stage_dev_buf      = nullptr;
    ggml_tensor *         nextn_stage_dev[2]       = {nullptr, nullptr};
    bool                  nextn_stage_dev_valid[2] = {false, false};
    bool                  nextn_stage_dev_call     = false;   // this decode() call stages on the device
    bool                  nextn_stage_dev_failed   = false;
    bool nextn_stage_device_ensure(ggml_backend_t backend0, uint32_t n_embd);

    // Async graph-input uploads (wp_input_async_scope) only where the whole graph is local to
    // this context's device: an expert-dispatch or weight-paged context moves large per-layer
    // tensors through the same upload path, and staging those cost it host memory and time.
    bool input_async_eligible() const;

    ggml_tensor * embd_state_dev_src   = nullptr;
    int32_t       embd_state_dev_shift = 0;

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.output_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;
    std::vector<int32_t> embd_batch_idxs; // extracted index -> original batch index

    // MAD-LAB (WP_LAYER_INP_NARROW_SYNC): per-layer backend event, recorded
    // immediately after extract_layer_inputs()'s ggml_backend_tensor_get_async()
    // D2H copy for that layer, on the SAME backend the copy itself ran on
    // (which may be a meta backend spanning both GPUs under TP -- the meta
    // backend/device now implements event_new/event_record/event_synchronize
    // by fanning out to each simple device's own event, see
    // ggml-backend-meta.cpp's ggml_backend_meta_device_event_new(), so this
    // does not need the nextn-staging device-0-mirror workaround above).
    // Lets sync_embeddings_layer_inp() wait for exactly this layer's copy
    // (ggml_backend_event_synchronize()) instead of synchronize() draining
    // sched, sched_overlap AND every WP_GRAPH_RESULT_SLOTS slot scheduler on
    // every device. Sized in step with embd_layer_inp; nullptr until the
    // first extraction for that lid, and left nullptr (falling back to
    // ggml_backend_synchronize() on embd_layer_inp_backend[lid] instead) if
    // ggml_backend_event_new() ever returns null for that layer's device.
    std::vector<ggml_backend_event_t> embd_layer_inp_event;

    // The backend extract_layer_inputs() last issued the D2H copy on, per
    // layer -- the WP_LAYER_INP_NARROW_SYNC fallback (see
    // embd_layer_inp_event above) when no event could be created: a plain
    // ggml_backend_synchronize() of just this one backend, still far
    // narrower than draining every scheduler on every device.
    std::vector<ggml_backend_t> embd_layer_inp_backend;

    struct sampling_info {
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    // MAD-LAB 2026-10-19: decode(const llama_batch &) reuses this llama_batch_ext instead of building a
    // fresh one per call, so a large embd batch (DFlash prompt catch-up: 26 MB per chunk) lands in
    // warm memory rather than a newly faulted-in vector. Not reused under re-entry (compat_ext_busy).
    std::unique_ptr<llama_batch_ext> compat_ext;
    bool compat_ext_busy = false;

    uint32_t n_input_tensors = 0; // number of tensors marked as input during the last graph reserve
    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_sched_ptr sched;

    // Second graph slot for the gated two-ubatch meta overlap path.
    // Created only when a decode batch actually uses that path.
    ggml_backend_sched_ptr sched_overlap;
    // Shard TP rolling with LLAMA_TP_ROLLING_SLOTS > 2: schedulers (and graph results) for slots 2..N-1.
    std::vector<ggml_backend_sched_ptr> sched_tp_extra;
    std::vector<llm_graph_result_ptr>   gf_res_tp_extra;
    bool sched_rolling_parallel = false; // scheds created with rotating input copies (meta overlap)
    // NOTE: the worst-case reservation is deliberately NOT parameterized by
    // whether the overlap is active. The overlap only ever makes ubatches
    // SMALLER (n_ubatch / split), so a reservation sized for the full
    // cparams.n_ubatch always covers it. Sizing the reserve by the overlap
    // state instead made the reservation invalid every time the overlap
    // toggled, and it toggles constantly in the serving path: a prompt chunk
    // >= n_ubatch turns it on, the trailing short batch of the same request
    // turns it off. Each toggle tore down and rebuilt the whole
    // ggml_backend_sched -- measured at 239 ms + 510 ms per request on
    // Qwen3.8-27B TP, charged straight to prompt eval time.
    // Sub-batch count; independent of the two-slot reduce pipeline.
    uint32_t sched_overlap_split = 1;

    // MAD-LAB logits-on-head: dedicated scheduler for output_project(). Kept
    // separate from `sched` so the decode path's graph reuse is never reset.
    // Created lazily -- nothing allocates it on a non-segment head.
    ggml_backend_sched_ptr sched_proj;

    sched_params sched_params_cur;

    bool sched_need_reserve = true;

    // whether the reserve graph has a logits tensor, set in sched_reserve()
    // true until then, because the first output_reserve() runs before any graph is reserved
    bool graph_has_logits = true;

    // state of sched_copy_experts, reset before each graph compute
    struct copy_experts_info {
        const ggml_tensor *  ids = nullptr;
        std::vector<int32_t> ids_data;
        std::vector<bool>    used;

        void reset() {
            ids = nullptr;
            ids_data.clear();
            used.clear();
        }
    };

    copy_experts_info copy_experts;

    // graph reallocations during inference where the backend assignments did not change, split by whether the
    // graph size is the same as the previously scheduled one (unexpected) or different
    int32_t n_reallocs_same = 0;
    int32_t n_reallocs_diff = 0;

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;

    // Cross-host tensor parallelism: the persistent connection to the peer rank, and the trampoline
    // the meta backend calls at every reduce point. Null unless --tp-world and --tp-peer are set.
    std::unique_ptr<pipe_tp_comm> tp_comm;
    bool                          tp_is_rank0 = false;
    static bool tp_cross_host_reduce(void * ud, float * data, size_t n_values);

    // The shared lockstep counter: one increment per MIRRORED OPERATION (decode or control),
    // stamped by the leader and checked by the follower. A dropped, duplicated or reordered
    // mirror is caught at the very next frame instead of a hundred layers later inside a reduce.
    uint32_t tp_op_seq = 0;
    // Set once the peer connection has failed. Every subsequent decode fails immediately rather
    // than blocking on a socket nobody is on the other end of.
    bool tp_dead = false;
    std::vector<uint8_t> tp_msg_buf; // reused frame staging, leader and follower alike

    // training
    ggml_opt_context_t opt_ctx = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes

    llm_graph_result_ptr gf_res_prev;
    llm_graph_result_ptr gf_res_overlap;
    llm_graph_result_ptr gf_res_reserve;

    // WP_GRAPH_RESULT_SLOTS=N (default 1 == today's behaviour exactly).
    //
    // WHY. There is exactly ONE cached graph result (gf_res_prev), but the spine
    // runs several DIFFERENT graph shapes through the same llama_context: the
    // n_tokens=4 speculative-verify trunk pass and the n_tokens=1 MTP draft-head
    // passes alternate 4 -> 1 -> 1 -> 1 -> 4 within a single decode step. Because
    // llm_graph_params::allow_reuse() compares ubatch.n_tokens, every
    // verify<->draft transition misses and rebuilds a ~7-9k-node graph. Measured
    // on the g128 spine: "graphs reused = 198" against ~700 decode() calls (28%),
    // even though 63% of verify calls already share the n_tokens=4 shape -- i.e.
    // the binding constraint is the single slot, not the batch shape.
    //
    // A slot holds a graph RESULT (the built topology), keyed by (gtype, n_tokens).
    //
    // EACH SLOT OWNS ITS SCHEDULER. This is not an optimisation, it is the only
    // sound design, and the first attempt (c7b8001ff) crashed the device with
    // HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION for want of it.
    //
    // A ggml_backend_sched owns a ggml_gallocr, and BOTH of the guards that decide
    // whether a graph must be re-allocated are POSITIONAL AND SIZE-BASED, never
    // identity-based:
    //   * ggml_backend_sched_alloc_splits() (ggml-backend.cpp) compares
    //     node_backend_ids[i] against prev_node_backend_ids[i] and only flags a
    //     change when the BUFT differs;
    //   * ggml_gallocr_needs_realloc() (ggml-alloc.c) compares n_nodes / n_leafs
    //     and then, per node index i, only asks `talloc->size_max >= node_size`.
    // Neither can tell "the same graph re-run" from "a DIFFERENT graph that happens
    // to have the same node/leaf counts and whose tensors fit the previous
    // offsets". When both guards pass, ggml_gallocr_alloc_graph() runs
    // ggml_gallocr_init_tensor() over the new graph using the OLD graph's
    // node_allocs[i], assigning tensor i the offset AND buffer_id computed for a
    // different tensor i. Going from the 4-token verify graph to the 1-token draft
    // graph every tensor "fits", so nothing trips: tensors silently alias, and one
    // whose true extent exceeds the recorded chunk runs off the end of its buffer.
    // With ~96 CPU splits per layer-set, index i can even be CPU in one graph and
    // a GPU buffer in the other, handing a kernel a host pointer.
    //
    // The whole reuse machinery rests on the invariant that ONE sched sees ONE
    // graph topology at a time. Keeping two graph results against one sched breaks
    // that invariant; a per-slot sched restores it, and lets a cross-slot hit skip
    // allocation entirely rather than re-running it.
    //
    // See also the comment above output_project() in llama-context.cpp: it gives
    // the projection head a DEDICATED sched for exactly this reason.
    //
    // COST. One compute buffer per extra slot. It is NOT the +429 MiB worst case:
    // an extra sched is never graph_reserve()d, so ggml_gallocr_reserve_n() sizes
    // it on first use for the shapes that slot actually sees, and a slot keyed to
    // n_tokens=1 (the MTP draft head) is far smaller than the n_ubatch=512
    // worst-case reserve. Slot 0 keeps the context's reserved sched unchanged.
    struct wp_graph_slot {
        // NON-OWNING. Slot 0 points at gf_res_prev (owned by that unique_ptr);
        // slots 1..N-1 point into gf_slots_owned below. Keeping this raw avoids
        // a second unique_ptr claiming ownership of the gf_res_prev object.
        llm_graph_result *   res      = nullptr;
        // NON-OWNING. Slot 0 points at this context's `sched`; slots 1..N-1 point
        // into gf_slots_sched below. Every slot MUST have its own allocator.
        ggml_backend_sched_t sch      = nullptr;
        llm_graph_type       gtype    = LLM_GRAPH_TYPE_DEFAULT;
        uint32_t             n_tokens = 0;
        bool                 embd     = false; // embeddings batch (e.g. a DFlash inject) vs token batch
        bool                 keyed    = false;
        uint64_t             last_use = 0;
    };

    // empty when WP_GRAPH_RESULT_SLOTS <= 1; otherwise slot 0 aliases gf_res_prev
    // so that every pre-existing gf_res_prev code path keeps working untouched.
    std::vector<wp_graph_slot> gf_slots;
    // owns only the EXTRA results (slots 1..N-1); slot 0's object is gf_res_prev's
    std::vector<llm_graph_result_ptr> gf_slots_owned;
    // owns only the EXTRA schedulers (slots 1..N-1); slot 0 uses `sched`
    std::vector<ggml_backend_sched_ptr> gf_slots_sched;
    // the scheduler the CURRENT process_ubatch/graph_compute call must drive.
    // Always sched.get() in single-slot mode.
    ggml_backend_sched_t sched_active = nullptr;

    // The scheduler that owns whatever graph result is currently live. EVERY
    // lookup of a tensor produced by a graph result -- ggml_backend_sched_get_
    // tensor_backend() for t_logits / t_embd / t_h_nextn, and every build-time
    // ggml_backend_sched_set_tensor_backend() pin -- must go through this, not
    // through `sched`. Asking the context's scheduler about a tensor that an
    // extra slot's scheduler allocated returns nullptr, which is what tripped
    // GGML_ASSERT(backend_h != nullptr) at the first decode under
    // WP_GRAPH_RESULT_SLOTS=2. Falls back to `sched` before any slot is chosen.
    ggml_backend_sched_t sched_cur() const {
        return sched_active != nullptr ? sched_active : sched.get();
    }
    uint64_t                   gf_slot_clock     = 0;
    int32_t                    gf_slot_hits      = 0;
    int32_t                    gf_slot_misses    = 0;

    // number of graph-result slots (>=1). 1 == the single-slot legacy path.
    size_t wp_graph_result_slots() const;
    // select the slot for (gtype, n_tokens); returns null when single-slot.
    wp_graph_slot * wp_pick_graph_slot(llm_graph_type gtype, uint32_t n_tokens, bool embd);
    // invalidate every cached graph result (all slots + gf_res_prev).
    void wp_reset_graph_results();

    // WP_QWEN4EXP_LAYER_CUT (Stage 3): the one live logical execution slot
    // (plan item 4) -- see llama_context::process_ubatch_staged().
    llm_graph_stage_slot layer_cut_slot;

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // device buffer with enabled layer inputs, [n_layer_inp*n_embd, n_batch], row = batch index
    ggml_context_ptr        ctx_layer_inp_dev;
    ggml_backend_buffer_ptr buf_layer_inp_dev;
    ggml_tensor *           layer_inp_dev = nullptr;
    ggml_backend_dev_t      layer_inp_dev_dev = nullptr;
    ggml_backend_t          layer_inp_backend = nullptr;

    // DSPARK_DEV_PATH f_rnn ring: device buffer [n_embd, cap] F32, owned here, referenced by dspark_state.frnn_ring
    ggml_context_ptr        ctx_frnn_ring;
    ggml_backend_buffer_ptr buf_frnn_ring;

    // ordering with the reader context (no host sync):
    //   written - recorded by this context after the batch, waited on by the reader
    //   read    - recorded by the reader after it consumed the rows, waited on by this context
    ggml_backend_event_ptr ev_layer_inp_written;
    ggml_backend_event_ptr ev_layer_inp_read;
    bool ev_layer_inp_read_recorded = false;

    // device buffer with the h_nextn rows, F32 [n_embd_out, n_batch + n_seq_max]:
    // row r < n_batch is the token at batch index r of the last decode, row n_batch + s is set by the host for seq s
    // ordered with the reader context like the layer input buffer
    ggml_context_ptr        ctx_h_nextn_dev;
    ggml_backend_buffer_ptr buf_h_nextn_dev;
    ggml_tensor *           h_nextn_dev = nullptr;
    ggml_backend_dev_t      h_nextn_dev_dev = nullptr;
    ggml_backend_t          h_nextn_backend = nullptr;
    ggml_backend_event_ptr  ev_h_nextn_written;
    ggml_backend_event_ptr  ev_h_nextn_read;
    bool ev_h_nextn_written_recorded = false;
    bool ev_h_nextn_read_recorded    = false;

    // keep copies of the per-sequence memory on the device
    std::map<llama_seq_id, llama_memory_buffers> mem_storage;

    bool has_evaluated_once = false;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    // true after the prism.hadamard coverage check passes on a reserved graph
    bool hadamard_verified = false;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused
};

// The one context in this process that is the LEADER of a cross-host tensor-parallel world, or
// null - which is every run without --tp-world, and the only state the non-TP path pays for: a
// single null check inside each llama_memory_* entry point. Defined in src/llama-tp-lockstep.cpp.
extern llama_context * g_llama_tp_leader;

// Mirror one memory mutation to the follower rank. A no-op unless `mem` is the leader context's
// own memory (a draft context's memory is deliberately NOT mirrored: the follower has no draft
// context, spec E.3 Option B). Declared here so the llama_memory_* C entry points, which only
// ever see a llama_memory_t, can reach it.
void llama_tp_mirror_memory(llama_memory_t mem, uint8_t op,
                            int32_t a, int32_t b, int32_t c, int32_t d, uint8_t b0);

// WP_TP_TRACE=1: cross-host TP lockstep tracing. Reads the environment ONCE, on the first call,
// and is only ever reached from code that has already established that a TP world exists - so a
// run without --tp-world does not evaluate it at all.
bool llama_tp_trace_enabled();

// One line per memory mutation, on both ranks, with the arguments AND the return value.
// `res` is 1/0 for the ops that return bool and -1 for the ones that return void; a seq_rm that
// returns true on one rank and false on the other is the divergence this is here to catch,
// because the caller's fallback (clear the whole sequence) then only runs on one of them.
void llama_tp_trace_mem(const char * role, uint8_t op,
                        int32_t a, int32_t b, int32_t c, int32_t d, uint8_t b0, int res);
