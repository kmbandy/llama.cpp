#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"
#include "llama-arch.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

//
// llama architecture queries
//

// all the LLM architectures known to the library
LLAMA_API std::vector<llm_arch> llama_arch_all();

// the canonical name of an architecture (e.g. "llama"), or "unknown"
LLAMA_API const char * llama_arch_name(llm_arch arch);

// the architecture with the given canonical name, or LLM_ARCH_UNKNOWN
LLAMA_API llm_arch llama_arch_from_string(const std::string & name);

// the arch-resolved GGUF key of a KV id, e.g. LLM_KV_CONTEXT_LENGTH -> "llama.context_length"
LLAMA_API std::string llama_arch_kv_name(llm_arch arch, llm_kv key);

LLAMA_API bool llama_arch_supports_sm_tensor(llm_arch arch);

LLAMA_API bool llama_arch_supports_mixed_batch(llm_arch arch);

// FIXME temporary function for better error messages
LLAMA_API bool llama_arch_supports_save(llm_arch arch);

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(const quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

LLAMA_API std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem);

// the backend buffers that a state write of this memory would touch - empty caches report none
LLAMA_API std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem);

// Turn the KV cache attention rotation on or off for the contexts created from this model.
// Useful for testing purposes.
LLAMA_API void llama_model_set_attn_rot(struct llama_model * model, bool value);

// MAD-LAB: register the full text prompt of seq_id (tokens[i] at position i) ahead of its prefill.
// DeepSeek-4.1 uses it to prefetch the next ubatch's engram table pages while the current one
// computes (WP_DSV41_ENGRAM_PREFETCH=1; WP_DSV41_ENGRAM_LOOKAHEAD=0 disables). Qwen3.8 (qwen4exp)
// uses it the same way for its PLE table (WP_ENGRAM_PREFETCH=1; WP_ENGRAM_LOOKAHEAD=0 disables).
// No-op for other architectures. n_tokens == 0 clears the hint.
LLAMA_API void llama_set_prompt_hint(struct llama_context * ctx, llama_seq_id seq_id,
                                     const llama_token * tokens, size_t n_tokens);

// DSpark speculative SAMPLING. Enables Gumbel-max sampling of the draft's in-graph Markov
// chain (draft context of an in-model DSpark head only). With it on, the graph takes an
// extra noise input and exports the chosen token of every block position as float in
// column 1 of the nextn rows (column 0 stays the confidence). Off = graph unchanged.
LLAMA_API void llama_set_dspark_sampling(struct llama_context * ctx, bool value);

// Provide the noise for the NEXT draft decode: noise is [n_blocks][block_len][n_vocab] F32
// Gumbel samples (host memory that must outlive that decode), inv_t is [n_blocks] with the
// per-block 1/T (1.0 and all-zero noise for blocks that must stay greedy). seq_ids[b] names
// the sequence block b belongs to, so the graph input can follow whatever order the ubatch
// ends up in. noise == nullptr reverts to the plain greedy chain.
// Inkling-2 rnn_hidden DSpark: the raw row-3 tap mix (f_rnn input) of each drafting sequence's last committed token,
// rows [n_blocks][n_embd] F32 host memory (copied), block b belongs to seq_ids[b]; read by the next block decode.
LLAMA_API void llama_dspark_set_frnn(struct llama_context * ctx, const float * rows, const llama_seq_id * seq_ids,
                                     int64_t n_embd, int64_t n_blocks);
// DSPARK_DEV_PATH f_rnn ring (Inkling rnn_hidden DSpark): a device buffer [n_embd, cap] owned by the context, allocated
// once (false if it cannot be; a repeat call with the same shape is true). Slot cap-2 is never written (zero row),
// slot cap-1 is the dump slot for injection rows that are not kept.
LLAMA_API bool llama_dspark_frnn_ring_init(struct llama_context * ctx, int64_t n_embd, int64_t cap);
// draft decode: ring slot of each block (I32, n entries; the graph gathers ring[idx[b]])
LLAMA_API void llama_dspark_set_frnn_ring_idx(struct llama_context * ctx, const int32_t * idx, int64_t n);
// injection decode: ring slot of each batch row (I64, n entries = the batch size; the graph scatters row i to idx[i])
LLAMA_API void llama_dspark_set_frnn_inj_idx(struct llama_context * ctx, const int64_t * idx, int64_t n);
LLAMA_API void llama_dspark_set_noise(struct llama_context * ctx, const float * noise, const float * inv_t,
                                      const llama_seq_id * seq_ids,
                                      int64_t n_vocab, int64_t n_blocks, int64_t block_len);

// True when the last decode really consumed the noise provided above (shape matched).
LLAMA_API bool llama_dspark_noise_applied(const struct llama_context * ctx);

// MAD-LAB logits-on-head. Stop the decode graph after output_norm and never build
// the LM head, so llama_get_logits() is not produced but llama_get_embeddings()
// returns the post-output_norm hidden state. Set on a dense-segment TAIL worker,
// which then ships n_embd floats per token instead of n_vocab and lets the head do
// the projection with llama_output_project(). Changes the graph shape, so it forces
// a graph reserve -- call it once, before the first decode.
LLAMA_API void llama_set_no_output_head(struct llama_context * ctx, bool value);

// MAD-LAB logits-on-head. Project `hidden` ([n_tokens][n_embd] F32, row-major,
// ALREADY passed through output_norm) through this context's LM head and write the
// result into the context's logits buffer, exactly where a local decode would have
// put it -- llama_get_logits()/llama_get_logits_ith() then behave as usual.
//
// For a dense-segment HEAD: its band graph stops mid-model and never builds the LM
// head, but the head stage GGUF still carries output.weight. Returns false (and
// logs) if the model has no LM head, if a LoRA adapter is attached, or if the
// logits buffer is too small for n_tokens.
LLAMA_API bool llama_output_project(struct llama_context * ctx,
                                    const float * hidden,
                                    int32_t n_tokens);

// As llama_output_project(), but writes the result into `out` ([n_tokens][n_vocab] F32
// row-major) and leaves this context's logits buffer and pending output state untouched.
// Used to project a DRAFT hidden state through the TARGET's head without disturbing the
// verification logits the speculative loop is about to read.
LLAMA_API bool llama_output_project_to(struct llama_context * ctx,
                                       const float * hidden,
                                       int32_t n_tokens,
                                       float * out);

// True if this model carries its own LM head (output.weight). False for a sidecar
// speculative draft, which is the signal that the services path below is required.
LLAMA_API bool llama_model_has_output_head(const struct llama_model * model);

// The INCLUSIVE layer band this process actually builds. For a cross-machine dense
// pipeline segment that is the band it owns; otherwise the whole model. Callers that
// need a specific layer's activations must check it lies inside this range -- a layer
// outside it is computed on a different segment and is simply not available here.
LLAMA_API void llama_model_pipeline_band(const struct llama_model * model,
                                         int32_t * first,
                                         int32_t * last);

// MAD-LAB speculative services for a SIDECAR draft (a separate DFlash/DSpark GGUF
// passed with -md). Such a sidecar ships neither token_embd nor output.weight: it is
// trained against the target's embedding space and used to reach into the target's
// tensors through ctx_other. That is impossible once the target is Meta-split
// (-sm tensor), because those tensors are pre-allocated in a buffer type the draft's
// scheduler does not own. So the two borrowed ops are performed on the context that
// owns the tensors and the results are handed across as plain host buffers.

// Gather token_embd rows on THIS context. `out` is [n_tokens][n_embd] F32 row-major.
// Call on the TARGET; feed the result to the draft as the embd half of a batch that
// also carries the token ids (the DSpark Markov head conditions on the ids).
LLAMA_API bool llama_token_embed_gather(struct llama_context * ctx,
                                        const llama_token * tokens,
                                        int32_t n_tokens,
                                        float * out);

// Replay the DSpark Markov/confidence head on THIS context, over base logits that were
// projected elsewhere. Call on the DRAFT, whose model owns markov_w1/w2 and conf_proj.
// `base` is [n_tokens][n_vocab] row-major, `hidden` is [n_tokens][n_embd] (the
// post-output_norm state the draft graph exported), `out_conf` is [n_tokens] and may be
// NULL. n_blocks is the number of speculative blocks in the batch (ubatch n_seqs_unq);
// n_tokens must be a multiple of it.
//
// The biased logits are written into this context's own logits buffer, exactly where a
// local decode would have put them, so llama_get_logits_ith() and the samplers behave
// as usual and no sampling code needs to know the head ran out-of-graph.
LLAMA_API bool llama_dspark_markov_head(struct llama_context * ctx,
                                        const float * base,
                                        const llama_token * tokens,
                                        const float * hidden,
                                        int32_t n_tokens,
                                        int32_t n_blocks,
                                        float * out_conf);
// Marks the entries that a decision head (clef, vllm-decision2) reads, the default is 0
// See https://github.com/ggml-org/llama.cpp/pull/29831 for details
// A run of entries with the same value is one span, spans must be separated by entries with value 0
// An option belongs to the last question before it
enum llama_decision_order {
    LLAMA_DECISION_ORDER_NONE            = 0, // not read by the head
    LLAMA_DECISION_ORDER_QUESTION_NOUL   = 1, // text of a question
    LLAMA_DECISION_ORDER_QUESTION_CHOICE = 2,
    LLAMA_DECISION_ORDER_QUESTION_SCORE  = 3,
    LLAMA_DECISION_ORDER_OPTION          = 4, // text of an option
};
// The embeddings output has one value per entry: row i is the score of option i
LLAMA_API bool llama_batch_ext_set_decision_order(struct llama_batch_ext * batch, int32_t idx, enum llama_decision_order order);

// MAD-LAB: draft-mtp prefill-sync pipelining (see draft-sync-cost-0912.txt).
// Enable the second nextn staging buffer on `ctx` (idempotent). MUST be
// called before the FIRST llama_decode(ctx, ...) the caller cares about
// staging rows for -- enabling it after that call has already happened is
// one call too late (that call's own extraction already ran with staging
// off and wrote nothing to the stage buffer). Once enabled, every
// llama_decode(ctx, ...) also copies that call's nextn rows into a staging
// slot; llama_get_embd_nextn_stage_index() / llama_get_embeddings_nextn_staged_at()
// below read them back explicitly by slot. Does not change
// llama_get_embeddings_nextn()/_ith() or any other reader of `ctx`.
LLAMA_API void llama_enable_embd_nextn_staging(struct llama_context * ctx);

// Which stage slot (0 or 1) the CURRENT/most-recent llama_decode(ctx, ...)
// call wrote (or will write) its nextn rows into. Call this right after the
// decode() call whose rows you'll want later, and hang onto the result --
// do NOT assume "the other slot from whatever's current" at read time,
// that only holds if exactly one more decode() call has happened in
// between (see draft-sync-cost-0912.txt). No sync, just an int read.
LLAMA_API int llama_get_embd_nextn_stage_index(struct llama_context * ctx);

// Returns the nextn rows staged by the decode() call that wrote slot
// `slot` (0 or 1, from llama_get_embd_nextn_stage_index() taken right
// after that call), or nullptr / *n_tokens = 0 if staging isn't enabled or
// that slot hasn't been written. Synchronizes just enough to make the data
// safe to read; unlike llama_get_embeddings_nextn(), this is intended to be
// called AFTER the caller has already issued a LATER llama_decode(ctx,
// ...) (if any), so the wait is paid concurrently with that later call's
// GPU work rather than serialized in front of it.
LLAMA_API const float * llama_get_embeddings_nextn_staged_at(struct llama_context * ctx, int slot, uint32_t * n_tokens);

// Device-resident copy of a staged slot (single-device draft-mtp prefill handoff): F32
// [n_embd, n_batch] tensor in the target's VRAM, or NULL when that slot was staged via the host.
// Call after llama_get_embeddings_nextn_staged_at() for the same slot (which waits for it).
LLAMA_API struct ggml_tensor * llama_get_nextn_stage_device(struct llama_context * ctx, int slot);

// Draft side: for the NEXT llama_decode() only, embd_state batch rows >= shift are read from
// `src` row (row - shift) on the device; rows below shift come from the batch. NULL clears.
LLAMA_API void llama_set_embd_state_device(struct llama_context * ctx, struct ggml_tensor * src, int32_t shift);

// Wall time (ns) spent issuing the nextn staging copy during the MOST
// RECENT llama_decode(ctx, ...) call (0 if staging isn't enabled or
// WP_SPEC_PREFILL_STATS isn't set -- the timer isn't taken at all then).
// This measures something common_speculative's a/b/c buckets cannot see:
// time spent INSIDE llama_context::decode() itself doing the staging copy,
// per target decode call, independent of when/whether draft-mtp later
// reads the result. See draft-sync-cost-0912.txt.
LLAMA_API uint64_t llama_get_nextn_stage_copy_ns(struct llama_context * ctx);

// MAD-LAB INTERIOR TAPS. Arm a layer whose input hidden state this process cannot
// compute -- it lies outside this process's pipeline band -- and will instead be handed
// over the dense-segment wire by the segment that owns it. This reserves the same host
// buffer llama_get_embeddings_layer_inp() reads, so every existing reader (notably the
// DFlash/DSpark draft's target-feature gather) works unchanged and cannot tell the
// difference. It does NOT arm the graph-output path: that asserts the layer's tensor
// exists, which is exactly what a banded graph cannot provide.
LLAMA_API void llama_set_embeddings_layer_inp_external(struct llama_context * ctx, uint32_t lid, bool value);

// True if `lid` was armed by llama_set_embeddings_layer_inp_external(). Lets a caller
// that is about to require a tap distinguish "outside my band and therefore impossible"
// from "outside my band but supplied by a peer".
LLAMA_API bool llama_get_embeddings_layer_inp_external(const struct llama_context * ctx, uint32_t lid);

// Install [n_tokens][n_embd] F32 row-major rows, in BATCH order, for an armed layer.
// Call once per forward, after the remote segments have returned and before anything
// reads the tap. Fails if the layer was not armed or the buffer is too small.
LLAMA_API bool llama_set_layer_inp_data(struct llama_context * ctx, uint32_t lid,
                                        const float * data, int32_t n_tokens);

// Only the last n_tail rows of each decode batch's layer-input taps will be read (a
// sliding-window draft); ubatches that end before them skip the device->host copy and
// leave their rows unwritten. 0 (default) copies every row.
LLAMA_API void llama_set_layer_inp_tail(struct llama_context * ctx, int32_t n_tail);
// Questions packed after a shared state in one sequence, contexts without memory only
// 0 (default) is the state, k > 0 the k-th question; full attention layers hide other questions from a question
LLAMA_API bool llama_batch_ext_set_decision_group(struct llama_batch_ext * batch, int32_t idx, int32_t group);

// Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
LLAMA_API const char * llama_model_decision_label(const struct llama_model * model, uint32_t i);

//
// model/context data extraction
//

// returns the DFlash hyper-connection stream multiplier
LLAMA_API uint32_t        llama_model_dflash_hc_mult    (const struct llama_model * model);
LLAMA_API uint32_t        llama_model_dflash_block_size (const struct llama_model * model);
// MAD-LAB / #27310: the width of the DFlash ENCODER INPUT row, i.e. hparams.n_embd_inp_enc()
// = n_extract * dflash_hc_mult * n_embd. With the fused encoder (upstream ggml-org #27310)
// the KV-injection batch carries RAW target features at this width, so the drafter side
// (common/speculative.cpp) must be able to check its own gather width against it at init.
LLAMA_API uint32_t        llama_model_n_embd_inp_enc    (const struct llama_model * model);
// MAD-LAB: hyper-connection stream count of an in-model DeepSeek-V4 DSpark head (0 for
// every sidecar DFlash/DFlash2 head). Nonzero selects llama_model_dflash::graph_dsv4,
// which keeps this fork's SEPARATE-encoder injection contract; zero selects graph<false>,
// which is upstream's FUSED-encoder contract. See the contract note in speculative.cpp.
LLAMA_API uint32_t        llama_model_dsv4_hc_mult      (const struct llama_model * model);
// MAD-LAB: WP_DSPARK_FUSED_ENC=1 on a DeepSeek-V4.1 in-model DSpark head: the KV-injection batch carries the RAW
// concatenated target taps (n_embd_inp_enc wide) and fc + output_norm_enc run inside the injection graph, instead
// of a separate llama_encode + host round trip. false (default) = the split contract. One predicate shared by the
// graph (deepseek41.cpp), the embd-row width (llama-context.cpp) and the drafter (common/speculative.cpp).
LLAMA_API bool            llama_model_dspark_fused_enc  (const struct llama_model * model);
// true if this model carries its own DSpark Markov/confidence head weights (in-graph
// path, model.dspark_markov_w1 != nullptr) -- used by the draft context constructor
// (common/speculative.cpp) to decide whether the multi-sequence-safe n_ubatch >=
// n_seq*block_width invariant needs to be enforced at load.
LLAMA_API bool            llama_model_has_dspark_markov  (const struct llama_model * model);

// MAD-LAB / multi-sequence-safe: fetch-and-reset the count of ubatches that reached the
// DSpark Markov head with a ragged (non-block-aligned) shape and had their confidence
// forced to 0 instead of being served biased-logits-next-to-stale-confidence. Defined in
// src/models/dflash.cpp. Should be permanently 0 for a correctly configured draft
// context (see the hard n_ubatch check in common_speculative_impl_draft_dflash's
// constructor); common_speculative_print_stats() folds this into the dflash/dspark
// implementation's own counters so a nonzero value is visible in the normal stats line.
LLAMA_API int64_t         llama_dspark_markov_ragged_skipped_fetch_reset(void);

// Weight-pager draft-as-paging-oracle: after a draft model produces tokens,
// map them through DS4 hash-layer tid2eid and pin/prefetch those expert
// pages across the draft->target gap. n_tokens <= 0 clears the window.
// Returns pages submitted for cold prefetch. No-op if paging disabled.
// NOTE: under WP strip (accept=0), draft token != next input token; prefer
// llama_wp_on_sampled_token for ground-truth hash-layer paging.
LLAMA_API int llama_wp_on_draft_tokens(struct llama_context * ctx,
                                       const llama_token * tokens,
                                       int n_tokens);

// Ground-truth hash-layer oracle: after the target samples token `id`, the
// next forward will *consume* that id as input. tid2eid(id) is exact for
// hash layers 0..H — no draft model required. Call once per sample.
LLAMA_API int llama_wp_on_sampled_token(struct llama_context * ctx,
                                        llama_token id);

// Hash-layer expert prefetch hint. Resolves `tokens` through the DS4 tid2eid
// tables (layers 0..H, a pure token-id lookup with no prediction) and offers the
// resulting expert ids to the cross-machine expert workers, which warm their own
// pools in their idle windows.
//
// DISTINCT FROM llama_wp_on_draft_tokens ABOVE, which drives the IN-PROCESS
// WeightPager. That path is a no-op on the cross-machine layout: the spine runs
// without --weight-paging so model.wp_pager is null, and even with a pager the
// routed experts are TENSOR_SKIP so its catalog holds no expert pages. This one
// needs no pager at all.
//
// CALL IT AS EARLY AS THE TOKENS ARE KNOWN -- the value is entirely in how much
// compute separates the hint from the forward pass that consumes it. Advisory:
// never throws, never blocks, and a dropped hint costs at most a page-in the run
// was going to pay anyway. Returns hint frames sent; 0 unless WP_PREFETCH_HINT=1
// and the context owns (or borrows) an expert dispatcher.
//
// n_certain: how many LEADING tokens the target is already committed to
// processing. The rest are predictions and are sent as a separate frame so the
// worker can hold them on a shorter lease -- a guess that outranks a certainty
// converts a free fetch into a displaced fact. -1 means all of them, which is
// what a caller with no prediction wants.
//
// conf: optional, n_tokens long -- the probability each token is real. Entries
// before n_certain are ignored (a committed token is 1.0 by definition), so this
// only prices the predicted tail. Pass nullptr and every prediction counts as a
// certainty, which is what turned the predicted frame into an undifferentiated
// union of everything the draft block touched. See WP_PREFETCH_CONF_MIN.
LLAMA_API int llama_expert_prefetch_hint(struct llama_context * ctx,
                                         const llama_token * tokens,
                                         int n_tokens,
                                         int n_certain,
                                         const float * conf);

// WP_HINT_TRACE (type 4 DRAFT record): true iff tracing is on and ctx has an expert dispatcher.
// llama_hint_trace_draft queues one DRAFT record on the trace thread (step = current decode
// counter). tokens/conf are n_slots long (token -1 = slot not drafted); hidden is
// [n_slots][n_embd_h] or nullptr. No-op when tracing is off. Call with the TARGET ctx.
LLAMA_API bool llama_hint_trace_enabled(struct llama_context * ctx);
LLAMA_API void llama_hint_trace_draft(struct llama_context * ctx, uint32_t n_slots,
                                      const llama_token * tokens, const float * conf,
                                      llama_token anchor, const float * hidden,
                                      uint32_t n_embd_h, uint32_t flags);

// WP_HINT_TRACE type 7 ACCEPT: one speculative verify outcome. draft[n_draft] are the verify's
// draft tokens; emitted[n_emitted] are the target-sampled tokens (accepted[] in the server),
// n_accepted is the number of accepted drafts. flags bit2 (4) = replay round. No-op when
// tracing is off. Call with the TARGET ctx, after the verify decode.
LLAMA_API void llama_hint_trace_accept(struct llama_context * ctx, llama_seq_id seq, uint32_t n_draft,
                                       const llama_token * draft, uint32_t n_accepted,
                                       const llama_token * emitted, uint32_t n_emitted, uint32_t flags);

// Adaptive gate: when false, skip running the draft model this step (pool
// already warm for hash-layer experts). Default adaptive ON; WP_DRAFT_ADAPTIVE=0
// always returns true. No-op / true if paging disabled.
LLAMA_API bool llama_wp_draft_oracle_should_run(struct llama_context * ctx);
// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);

// MAD-LAB / WP_DSPARK_DEBUG: read-only census of one sequence's resident KV cells.
//
// Diagnostic only. The public memory API exposes seq_pos_min/seq_pos_max, which cannot
// tell "one clean cell per position" apart from "several cells stacked on one position".
// out_n_dup is the load-bearing number: resident cells minus distinct positions, i.e.
// how many duplicate cells this sequence is carrying. out_n_at_or_above counts cells at
// pos >= pos_thresh (pass the committed prefix to isolate leftover draft-block cells).
// Returns false if mem is not a unified KV cache; all out params are optional.
LLAMA_API bool llama_dspark_kv_census(llama_memory_t mem,
                                      llama_seq_id   seq_id,
                                      llama_pos      pos_thresh,
                                      int32_t      * out_n_cells,
                                      int32_t      * out_n_at_or_above,
                                      int32_t      * out_n_dup,
                                      llama_pos    * out_pos_min,
                                      llama_pos    * out_pos_max);

// MAD-LAB (WP_CKPT_ASYNC): async context-checkpoint capture.
//
// common_prompt_checkpoint::update_tgt()/update_dft() (common/common.cpp) call
// llama_state_seq_get_data_ext() synchronously today: for a recurrent/hybrid
// model that is a per-tensor blocking cudaMemcpy (D2H) for every layer's
// conv/delta-net state, issued serially on the caller's thread -- see
// llama_io_write_host in llama-context.cpp. Measured on a 2-GPU TP alias
// (Qwen3.8-27B gated-delta-net, 48 layers x 2 tensors = 96 copies, ~150 MiB):
// ~300-360 ms per checkpoint, paid twice per 8k-token prompt, entirely inside
// the decode loop before the next (tiny, tail) llama_decode() can be issued.
//
// llama_ckpt_async_capture() issues the same set of D2H copies asynchronously
// into pinned host staging (ggml_backend_tensor_get_async(), one completion
// event per backend/device actually touched, recorded after that device's
// LAST copy -- CUDA/HIP stream FIFO order means that event only fires once
// every copy issued to that device has landed) and returns immediately: the
// caller's decode loop can issue its next llama_decode() right away, and the
// checkpoint capture finishes in the background. `dst` is NOT valid until
// llama_ckpt_async_wait() is called on the returned handle -- call it only
// when the checkpoint is actually about to be read (a restore) or when the
// checkpoint owning `dst` is being destroyed/evicted, never eagerly.
//
// The pinned staging buffer is NOT allocated per call: llama_context keeps a
// small persistent, grow-only pool (2 rotating slots for `is_dft=false`
// captures, 2 more for `is_dft=true`) and this call never allocates on the
// steady-state path -- (re)allocating pinned host memory per capture was
// measured at 90 ms-2.6 s per call (pinned-memory registration serializes
// against other outstanding pinned ops in the CUDA/HIP driver), which
// defeated the whole point of going async. `is_dft` just selects which of
// the two pools/rings this capture rotates through -- pass false from
// common_prompt_checkpoint::update_tgt(), true from update_dft().
//
// Returns nullptr if async capture is not available (no pinned host buffer
// type on this context's device(s), event creation failed, or a write
// error) -- the caller must fall back to llama_state_seq_get_data_ext() in
// that case, which remains byte-identical to before this feature.
typedef struct llama_ckpt_async_state * llama_ckpt_async_handle_t;

LLAMA_API llama_ckpt_async_handle_t llama_ckpt_async_capture(
        struct llama_context   * ctx,
        llama_seq_id              seq_id,
        llama_state_seq_flags     flags,
        uint8_t                 * dst,
        size_t                    size,
        bool                      is_dft);

// Blocks until the capture behind `h` has landed on its device(s) and copies
// it into the `dst` passed to llama_ckpt_async_capture(), then frees `h`
// itself (idempotent-safe: a slot rotation may already have forced this same
// completion in the background -- see the pinned pool note above -- in which
// case this just frees the small bookkeeping object). The pinned staging
// buffer itself is never freed here; it belongs to llama_context's pool and
// is reused by a later capture. Safe no-op if `h` is nullptr.
LLAMA_API void llama_ckpt_async_wait(llama_ckpt_async_handle_t h);

// Non-blocking counterpart of llama_ckpt_async_wait(): use this when the
// `dst` passed to llama_ckpt_async_capture() is being discarded -- the
// checkpoint that owns it is destroyed/evicted, or a fresh capture is about
// to overwrite it -- so nobody will ever read the landed bytes. Detaches `h`
// from `dst` (so a later finish is a no-op memcpy-wise) and returns
// immediately WITHOUT synchronizing its event(s): the D2H copy keeps running
// in the background, and whatever wait it still owes is paid later, off this
// caller's critical path, by whichever of {a later capture reclaiming this
// capture's pinned pool slot, or the owning llama_context's teardown} comes
// first -- both already know how to free `h` once that happens, so the
// caller must not touch `h` again after this call. Safe no-op if `h` is
// nullptr.
LLAMA_API void llama_ckpt_async_abandon(llama_ckpt_async_handle_t h);

// same as above, but only the rows of the given tokens, in order (n_tokens * n_embd elements)
// returns the number of elements written or 0 on error
LLAMA_API uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out);

// realtime models: number of tokens the output lags behind the audio input, used by mtmd; 0 if not applicable
LLAMA_API uint32_t llama_model_n_tokens_delay(const struct llama_model * model);

// recurrent-state rollback view: serialize the state `rollback` tokens back from the
// last token of seq_id (uses the GDN snapshot slots, needs n_rs_seq >= rollback).
// Metadata only; the view must be cleared before the seq is used again.
LLAMA_API bool llama_memory_rs_view_supported(llama_memory_t mem);
LLAMA_API bool llama_memory_rs_view_set(llama_memory_t mem, llama_seq_id seq_id, uint32_t rollback);
LLAMA_API void llama_memory_rs_view_clear(llama_memory_t mem, llama_seq_id seq_id);

// LLAMA_GDN_REPLAY: true while seq_id has a rollback that only its next ubatch applies; its state cannot
// be serialized until then (state_write asserts)
LLAMA_API bool llama_memory_rs_pending(llama_memory_t mem, llama_seq_id seq_id);

// each sequence is paired with an unconditional one at n_seq_max / 2 + seq_id, in a unified KV cache
LLAMA_API bool llama_model_classifier_free_guidance(const struct llama_model * model);

// IKF_ROUTE_DUMP: id of the latest verify batch written to the route dump (llama-inkling-fast.cpp); 0 if none
LLAMA_API int llama_ikf_route_dump_step(void);
