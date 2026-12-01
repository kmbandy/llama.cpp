#pragma once

#include "llama-arch.h"
#include "llama-batch.h"
#include "llama-hparams.h"
#include "llama-adapter.h"
#include "llama-ml8-registry.h"

#include <cstdint>
#include <cstdlib>
#include <vector>
#include <memory>
#include <set>
#include <functional>
#include <map>

// LLAMA_GPU_ARGMAX=1 (see llm_graph_context::build_argmax)
bool llama_gpu_argmax_enabled();

struct ggml_cgraph;
struct ggml_context;
struct ggml_tensor;

struct llama_cparams;
struct llama_layer;
struct llama_model;
struct llama_prec_policy;
struct llama_hadamard;

struct ml8_registry;
class llama_moe_cache;
struct llama_weight_scales;

struct llama_memory_context_i;

class llama_kv_cache_context;
class llama_kv_cache_dsa_context;
class llama_kv_cache_dsa_iswa_context;
class llama_kv_cache_msa_context;
class llama_kv_cache_dsv4_raw_context;
class llama_kv_cache_dsv4_context;
class llama_kv_cache_iswa_context;
class llama_memory_recurrent_context;
class llama_memory_hybrid_context;
class llama_memory_hybrid_iswa_context;

// certain models (typically multi-modal) can produce different types of graphs
enum llm_graph_type {
    LLM_GRAPH_TYPE_DEFAULT,
    LLM_GRAPH_TYPE_ENCODER,
    LLM_GRAPH_TYPE_DECODER,
    LLM_GRAPH_TYPE_DECODER_MTP,
    // MAD-LAB: graph for DSpark stages embedded in the target model.
    LLM_GRAPH_TYPE_DECODER_DSPARK,
};

enum llm_fused_op {
    LLM_FUSED_OP_FLASH_ATTN,
    LLM_FUSED_OP_FLASH_ATTN_KV_ROWS,
    LLM_FUSED_OP_LIGHTNING_INDEXER, // MAD-LAB (D2): restored, fork keeps the non-fused fallback
    LLM_FUSED_OP_DSV4_HC_PRE,
    LLM_FUSED_OP_DSV4_HC_COMB,
    LLM_FUSED_OP_DSV4_HC_POST,
    LLM_FUSED_OP_TOP_K_MASK,
};

enum llm_ffn_op_type : int {
    LLM_FFN_NONE = 0,           // sentinel: unset; archs must assign before use
    LLM_FFN_SILU,
    LLM_FFN_GELU,
    LLM_FFN_GELU_ERF,
    LLM_FFN_RELU,
    LLM_FFN_RELU_SQR,
    LLM_FFN_SWIGLU,
    LLM_FFN_GEGLU,
    LLM_FFN_GEGLU_ERF,
    LLM_FFN_REGLU,
    LLM_FFN_SWIGLU_OAI_MOE,
    LLM_FFN_SITU,           // kimi-k3
};

enum llm_ffn_gate_type {
    LLM_FFN_SEQ,
    LLM_FFN_PAR, // ffn_gate is parallel to ffn_up
};

enum llm_norm_type {
    LLM_NORM,
    LLM_NORM_RMS,
    LLM_NORM_GROUP,
};

// TODO: tmp - need something better to pass the data from the encoder to the decoder
struct llama_cross {
    // the output embeddings from the encoder as a ggml tensor
    // TODO: this needs more work to be correct, for now copy the embeddings data to host memory
    //       ref: https://github.com/ggml-org/llama.cpp/pull/11213#discussion_r1969892524
    //ggml_tensor * t_embd = nullptr;

    int64_t n_embd = 0;
    int64_t n_enc  = 0;

    // embeddings data copied to host memory (tmp)
    std::vector<float> v_embd;

    // needed to construct the cross-attention mask in the decoder
    std::vector<std::set<llama_seq_id>> seq_ids_enc;
};

struct llm_graph_params;

namespace pipe_expert_dispatcher {
class graph_dispatcher;
}

//
// llm_graph_input
//

class llm_graph_input_i {
public:
    llm_graph_input_i() {
        const char * LLAMA_GRAPH_INPUT_DEBUG = getenv("LLAMA_GRAPH_INPUT_DEBUG");
        debug = LLAMA_GRAPH_INPUT_DEBUG ? atoi(LLAMA_GRAPH_INPUT_DEBUG) : 0;
    }

    virtual ~llm_graph_input_i() = default;

    virtual void set_input(const llama_ubatch * ubatch) = 0;

    // return true if the resulting input tensors using the provided graph parameters would be
    //   the same as the previous input tensors that we have currently stored in the object
    virtual bool can_reuse(const llm_graph_params & params) {
        // returning false here by default will prevent from reusing the graph if the check
        //   for the input type has not been implemented yet
        GGML_UNUSED(params);
        return false;
    }
protected:
    // env: LLAMA_GRAPH_INPUT_DEBUG
    int debug = 0;
};

using llm_graph_input_ptr = std::unique_ptr<llm_graph_input_i>;

class llm_graph_input_embd : public llm_graph_input_i {
public:
    llm_graph_input_embd(int64_t n_embd) : n_embd(n_embd) {}
    virtual ~llm_graph_input_embd() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * tokens       = nullptr; // I32 [n_batch]
    ggml_tensor * embd         = nullptr; // F32 [n_embd, n_batch]
    ggml_tensor * mixed_tokens = nullptr; // I32 [n_tok_rows], mixed path: ids of the token rows
    ggml_tensor * mixed_slots  = nullptr; // I64 [n_tok_rows], mixed path: batch index of the token rows
    ggml_tensor * mixed_embd   = nullptr; // F32 [n_embd, n_batch], mixed path: embd rows, token rows are overwritten
    ggml_tensor * scale_rows   = nullptr; // F32 [1, n_batch], per-row scale: scale_tok for token rows, 1 for embd rows
    ggml_tensor * embd_rows    = nullptr; // I32 [n_batch], embd row path: rows of ctx_other's layer input device buffer

    float scale_tok = 1.0f;

    const int64_t n_embd = 0;
};

// pipeline stage input: only the hidden state from the previous stage,
// carried by ubatch->embd. Unlike llm_graph_input_embd there is no token
// path -- a token batch is a driver bug and fails loudly in set_input.
class llm_graph_input_hidden : public llm_graph_input_i {
public:
    llm_graph_input_hidden(int64_t n_embd) : n_embd(n_embd) {}
    virtual ~llm_graph_input_hidden() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * hidden = nullptr; // F32 [n_embd, n_batch]

    const int64_t n_embd = 0;
};

// similar to llm_graph_input_embd but with an additional hidden state input, fed from ubatch.embd_state
// Device-resident source for the next decode's embd_state rows (draft-mtp prefill handoff):
// batch row b >= shift reads row (b - shift) of `src` (a [n_embd_state, n] F32 tensor on the
// draft's device); rows below `shift` still come from the ubatch's host embd_state. Thread-local,
// set by llama_context::decode() around one decode call; nullptr disables.
void llm_graph_set_embd_state_device(struct ggml_tensor * src, int32_t shift);

class llm_graph_input_embd_h : public llm_graph_input_i {
public:
    llm_graph_input_embd_h(int64_t n_embd, int64_t n_embd_state) : n_embd(n_embd), n_embd_state(n_embd_state) {}
    virtual ~llm_graph_input_embd_h() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * tokens = nullptr; // I32 [n_batch]
    ggml_tensor * embd   = nullptr; // F32 [n_embd, n_batch]
    ggml_tensor * h      = nullptr; // F32 [n_embd_state, n_batch], the host input or the rows gathered with h_rows
    ggml_tensor * h_rows = nullptr; // I32 [n_batch], rows of the h_nextn device buffer of ctx_state_src, nullptr on the host path

    const int64_t n_embd       = 0;
    const int64_t n_embd_state = 0;
};

// original batch index of each ubatch token, used as set_rows destination rows
class llm_graph_input_batch_idxs : public llm_graph_input_i {
public:
    llm_graph_input_batch_idxs() = default;
    virtual ~llm_graph_input_batch_idxs() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * idxs = nullptr; // I64 [n_batch]
};

class llm_graph_input_pos : public llm_graph_input_i {
public:
    llm_graph_input_pos(uint32_t n_pos_per_embd, llama_rope_section_order rope_section_order = LLAMA_ROPE_SECTION_ORDER_TYXZ)
        : n_pos_per_embd(n_pos_per_embd), rope_section_order(rope_section_order) {}
    virtual ~llm_graph_input_pos() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * pos = nullptr; // I32 [n_batch]

    const uint32_t n_pos_per_embd = 1;
    const llama_rope_section_order rope_section_order = LLAMA_ROPE_SECTION_ORDER_TYXZ;
};

// temperature tuning, used by llama4
class llm_graph_input_attn_temp : public llm_graph_input_i {
public:
    llm_graph_input_attn_temp(uint32_t n_attn_temp_floor_scale, float f_attn_temp_scale, float f_attn_temp_offset, bool attn_temp_pow = false)
        : n_attn_temp_floor_scale(n_attn_temp_floor_scale), f_attn_temp_scale(f_attn_temp_scale), f_attn_temp_offset(f_attn_temp_offset), attn_temp_pow(attn_temp_pow) {}
    virtual ~llm_graph_input_attn_temp() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * attn_scale = nullptr; // F32 [n_batch]

    const uint32_t n_attn_temp_floor_scale;
    const float    f_attn_temp_scale;
    const float    f_attn_temp_offset;
    const bool     attn_temp_pow;
};

class llm_graph_input_pos_bucket : public llm_graph_input_i {
public:
    llm_graph_input_pos_bucket(const llama_hparams & hparams) : hparams(hparams) {}
    virtual ~llm_graph_input_pos_bucket() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * pos_bucket = nullptr; // I32 [n_batch, n_batch]

    const llama_hparams hparams;
};

class llm_graph_input_pos_bucket_kv : public llm_graph_input_i {
public:
    llm_graph_input_pos_bucket_kv(
            const llama_hparams & hparams,
            const llama_kv_cache_context * mctx) : hparams(hparams), mctx(mctx) {}
    virtual ~llm_graph_input_pos_bucket_kv() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * pos_bucket = nullptr; // I32 [n_kv, n_batch]

    const llama_hparams hparams;

    const llama_kv_cache_context * mctx;
};

class llm_graph_input_out_ids : public llm_graph_input_i {
public:
    llm_graph_input_out_ids(
            const llama_hparams & hparams,
            const llama_cparams & cparams,
            uint32_t n_outputs,
            int64_t  row_offset = 0) :
        hparams(hparams), cparams(cparams), n_outputs(n_outputs), row_offset(row_offset) {}
    virtual ~llm_graph_input_out_ids() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * out_ids; // I32 [n_outputs]

    const llama_hparams hparams;
    const llama_cparams cparams;

    const uint32_t n_outputs;

    // Subtracted from each absolute token index before it is written into out_ids.
    // 0 (default) for every caller except a graph whose builder computed fewer
    // token rows than n_tokens for the tensor out_ids will ggml_get_rows() from
    // (e.g. deepseek41's CED prefill trim, which only ever computes the trailing
    // W = n_swa rows of its decoder layers -- see build_inp_out_ids(row_offset)
    // and llama_model_deepseek41::graph::graph()). Harmless for row_offset == 0:
    // set_input() then writes exactly the absolute indices it always has.
    const int64_t row_offset;
};

// random expert ids for the MoE GEMMs, for benchmarks only (env: LLAMA_MOE_RANDOM_ROUTING)
class llm_graph_input_moe_ids : public llm_graph_input_i {
public:
    llm_graph_input_moe_ids(int64_t n_expert) : n_expert(n_expert) {}
    virtual ~llm_graph_input_moe_ids() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * ids = nullptr; // I32 [n_expert_used_max, n_tokens]

    const int64_t n_expert;
};

class llm_graph_input_mean : public llm_graph_input_i {
public:
    llm_graph_input_mean(const llama_cparams & cparams) : cparams(cparams) {}
    virtual ~llm_graph_input_mean() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * mean; // F32 [n_batch, n_batch]

    const llama_cparams cparams;
};

class llm_graph_input_cls : public llm_graph_input_i {
public:
    llm_graph_input_cls(const llama_cparams & cparams, const llm_arch arch) : cparams(cparams), arch(arch) {}
    virtual ~llm_graph_input_cls() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * cls; // I32 [n_batch]

    const llama_cparams cparams;
    const llm_arch arch;
};

class llm_graph_input_rs : public llm_graph_input_i {
public:
    llm_graph_input_rs(const llama_memory_recurrent_context * mctx) : mctx(mctx) {}
    virtual ~llm_graph_input_rs() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * s_copy;  // I32 [n_rs]

    // views of s_copy, computed once per graph
    // and shared across layers which use build_rs
    ggml_tensor * s_copy_main; // I32 [n_seqs]
    ggml_tensor * s_copy_tail; // I32 [n_rs - 1]

    // LLAMA_GDN_REPLAY: delta-net state rows (group 0, or the base group for a pending rollback)
    // and the tokens each ubatch seq replays from its log (nullptr otherwise)
    ggml_tensor * s_copy_s      = nullptr; // I32 [n_rs]
    ggml_tensor * s_copy_s_main = nullptr; // I32 [n_seqs]
    ggml_tensor * n_replay      = nullptr; // I32 [n_seqs]
    ggml_tensor * gdn_log_idx   = nullptr; // I32 [n_seqs * (1 + n_rs_seq)]: log rows of each seq's source cell
    // rs_replay: the ubatch first replays the kept pending tokens of the last ubatch (none is a no-op)
    bool          has_rep  = false;
    int64_t       n_conv   = 0;       // conv window columns, the widest conv of the model
    int64_t       n_pend   = 0;       // pending slots per seq
    ggml_tensor * rep_n    = nullptr; // I32 [n_seqs], kept pending tokens
    ggml_tensor * rep_cols = nullptr; // I32 [n_conv, n_seqs], conv history columns of the window after the kept tokens

    // views of rep_cols for the delta-net conv and the PLE conv windows, computed once per graph and shared across layers
    ggml_tensor * rep_cols_r = nullptr;
    ggml_tensor * rep_cols_p = nullptr;

    void set_input_rep(const llama_memory_recurrent_context * mctx, const llama_ubatch * ubatch);

    const llama_memory_recurrent_context * mctx;

    // used in view offsets, need to match for valid graph reuse
    uint32_t head;
    int32_t rs_z;

    // delta-net state read in place from the cache (no gather), see states_in_place()
    bool s_in_place = false;
    // LLAMA_GDN_REPLAY delta-net state read in place through s_copy_s_main, see gdn_states_in_place()
    bool s_gdn_in_place = false;

    // decode sequence lane window: set only by decode sequence lanes, 0 = whole ubatch
    // the lane's index tensors (s_copy, s_copy_main, s_copy_s, s_copy_s_main, n_replay, gdn_log_idx) are already
    // views offset by seq0, so only head-relative addressing and counts change here
    uint32_t seq0 = 0;
    uint32_t nseq = 0;

    // head row of the lane's first sequence
    uint32_t lane_head() const;

    bool lane_active() const { return nseq != 0; }
};

class llm_graph_input_cross_embd : public llm_graph_input_i {
public:
    llm_graph_input_cross_embd(
            const llama_cross * cross) : cross(cross) {}
    virtual ~llm_graph_input_cross_embd() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * cross_embd; // F32 [n_embd, n_outputs_enc]

    const llama_cross * cross;
};

// KQ mask and the optional per-sequence cell rows of a unified cache (see ggml_flash_attn_ext_rows)
// the mask has two shapes depending on whether `rows` is used:
//   rows != nullptr: [n_kv_rows, n_batch/n_slices, 1, n_slices]
//   rows == nullptr: [n_kv,      n_batch/n_stream, 1, n_stream]
struct llm_attn_mask {
    ggml_tensor * raw  = nullptr;
    ggml_tensor * rows = nullptr; // I32 [n_kv_rows, n_slices]
    uint32_t      n_kv = 0;

    // fill every token of a sequence with the mask row of its first token (dspark draft blocks)
    bool block_uniform = false;
};

class llm_graph_input_attn_no_cache : public llm_graph_input_i {
public:
    llm_graph_input_attn_no_cache(const llama_hparams & hparams, const llama_cparams & cparams) :
        hparams(hparams),
        cparams(cparams) {
    }
    ~llm_graph_input_attn_no_cache() = default;

    void set_input(const llama_ubatch * ubatch) override;

    // n_tokens == n_batch, n_kv == n_tokens padded to 256
    llm_attn_mask self_attn_mask;
    llm_attn_mask self_attn_mask_swa;

    const llama_hparams hparams;
    const llama_cparams cparams;
};

class llm_graph_input_attn_kv : public llm_graph_input_i {
public:
    llm_graph_input_attn_kv(
            const llama_hparams & hparams,
            const llama_cparams & cparams,
            const llama_kv_cache_context * mctx) :
        hparams(hparams),
        cparams(cparams),
        mctx(mctx) {
    }
    ~llm_graph_input_attn_kv() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    int32_t paged_max_ctx_len() const;
    void update_paged_attn_max_ctx_len();

    // MAD-LAB (draft-KV-paged num_seqs fix, 2026-09-12): propagate the
    // REAL number of active/live sequences in this ubatch (ubatch->n_seqs_unq,
    // already known to the graph builder / set_input) as op_params[6], mirroring
    // the op_params[5] max_ctx_len pattern above exactly — same per-device-clone
    // propagation via ggml_backend_meta_buffer_set_op_param_i32, same "0 means
    // unset, fall back to the conservative/static value" convention. This exists
    // because ggml/src/ggml-cuda/mt_pagedattn_aiter.cu has no other host-visible
    // way to learn how many of the cache's n_seq_max block_table/context_lens/
    // q_lens slots are actually live THIS call — block_tables->ne[1] is always
    // the cache's static n_seq_max, not the live count, which deflates avg_q_len
    // for any call using fewer than n_seq_max sequences (e.g. a single-sequence
    // draft catch-up ubatch under a paged cache with n_seq_max > 1) and can miss
    // the large-prefill / fp8-predequant cutover it should take. See
    // draft-kv-paged-0912.txt "MEASURED + REVISION (part 2)" for the full trace.
    void update_paged_attn_n_seqs_active(uint32_t n_seqs_active);

    // MAD-LAB (r4d per-seq q_len propagation, 2026-09-19): op_params[4]/[6] alone are not enough
    // for ggml-cuda/mt_pagedattn_r4d.cu to know, from the host, whether every active seq in this
    // ubatch shares one q_len -- R4D's attention kernels take a single q_len for the whole batch
    // (r4d.h: "All seqs share ONE q_len"), but this op's own contract lets q_lens vary per seq,
    // and under tensor-split-attn a plain `op_params[4] = ...` field write at graph-build time
    // (llama-graph.cpp's build_attn, ~3565) never reaches a per-device meta clone materialized
    // after that write (ggml-backend-meta.cpp's op_params memcpy happens once, at clone-creation
    // time). This helper, called every set_input like update_paged_attn_max_ctx_len() /
    // update_paged_attn_n_seqs_active() above, fixes both gaps at once: it computes uniformity
    // straight from the host-side q_lens mirror the paged cache already maintains
    // (h_q_lens_data(), same source paged_max_ctx_len() reads) -- no device readback -- and
    // pushes the result through ggml_backend_meta_buffer_set_op_param_i32() so every already-
    // materialized per-device clone gets it too, same mechanism as op_params[5]/[6].
    //
    // Pushes:
    //   op_params[4] = the shared q_len, if every active seq (q_lens[s] > 0) has the same q_len;
    //                  n_tokens_total (the ubatch's total token count) otherwise -- deliberately
    //                  NOT 0 in the non-uniform case: this keeps op_params[4]'s value semantics
    //                  identical to what build_attn's graph-build-time assignment already used
    //                  (equal_seqs() ? n_seq_tokens : n_tokens, llama-graph.cpp ~3565) so
    //                  ggml-cuda/mt_pagedattn.cu's tile/decode gates (which read op_params[4] as
    //                  an always-safe, always-oversized upper bound, never as a uniformity
    //                  signal) see no behavior change from this helper -- only op_params[7]'s
    //                  bit0 below is the uniformity signal a consumer should branch on.
    //   op_params[7] = flag bitfield: bit0 = q_lens uniform (op_params[4] holds the exact shared
    //                  value; when clear, op_params[4] is only a safe upper bound, not the true
    //                  per-seq q_len), bit1 = pure decode (every active seq has q_len==1), bit2 =
    //                  too many live slots (n_seq_max > 8) to pack op_params[8..15] below. 0 (all
    //                  bits clear) only happens for a cold graph/clone that hasn't gone through
    //                  this helper yet (same "0 means unset" convention as op_params[4]/[5]/[6]).
    //   op_params[8..15] = per-seq q_len for cache slots 0..7 (0 for an inactive slot), populated
    //                  only when n_seq_max <= 8 (left 0, with bit2 set above, otherwise).
    //
    // Consumed by ggml-cuda/mt_pagedattn_r4d.cu, which runs libr4d once per active sequence when
    // op_params[7] bit0 is clear (see that file's header comment for the full contract) -- it
    // must decide uniform-vs-per-seq from that flag alone, never by inspecting op_params[4]'s
    // value, since op_params[4] is non-zero in both the uniform and non-uniform cases now.
    void update_paged_attn_q_lens(uint32_t n_tokens_total);

    ggml_tensor * get_k_idxs() const { return self_k_idxs; }
    ggml_tensor * get_v_idxs() const { return self_v_idxs; }

    ggml_tensor * self_k_idxs = nullptr; // I64 [n_batch]
    ggml_tensor * self_v_idxs = nullptr; // I64 [n_batch] or [n_batch*n_embd_v_gqa]

    llm_attn_mask self_attn_mask;

    // note: assumes v_rot^2 == I
    std::vector<ggml_tensor *> self_k_rot;
    std::vector<ggml_tensor *> self_v_rot;

    // ─── Phase 3.4b: paged-cache path ──────────────────────────────────────
    // When the bound memory context is a `llama_kv_cache_paged_context`
    // (mt:: paged backend, opt-in via --kv-tier-paged-blocks), the input
    // carries paged tensors instead of the regular k_idxs / v_idxs / kq_mask
    // fields above. The dispatch happens in build_attn_inp_kv (which
    // populates either the regular OR the paged fields, never both) and
    // in build_attn (which routes to the paged kernel via
    // ggml_paged_attn_mt instead of the regular cpy_k/get_k path).
    //
    // The 3 paged tensors are owned by the parent llama_kv_cache_paged;
    // these are graph-input handles refreshed each batch by set_input.
    //
    // Mutual exclusion: when `is_paged == true`, the regular self_k_idxs
    // / self_v_idxs / self_kq_mask* / self_k_rot / self_v_rot fields are
    // all nullptr.
    bool is_paged = false;
    ggml_tensor * paged_block_table  = nullptr;  // i32 [max_blocks_per_seq, n_seq_max]
    ggml_tensor * paged_context_lens = nullptr;  // i32 [n_seq_max]
    ggml_tensor * paged_q_lens       = nullptr;  // i32 [n_seq_max]
    // [n_tokens] i32 — per-token physical slot in the cache. Allocated
    // fresh by build_attn_inp_kv (one per graph build, reused across all
    // layers in that build). Filled by set_input each batch from the
    // paged context's parent state + ubatch positions. A negative entry
    // marks "skip this token" (padding); the scatter kernel honors the
    // sentinel and the attention kernel never reads from those slots.
    ggml_tensor * paged_slot_mapping = nullptr;
    std::vector<ggml_tensor *> paged_attn_ops;
    const class llama_kv_cache_paged_context * mctx_paged = nullptr;

    // note: these have to be copies because in order to be able to reuse a graph, its inputs
    //       need to carry these parameters with them. otherwise, they can point to freed
    //       llm_graph_params from a previous batch, causing stack-use-after-return
    const llama_hparams hparams;
    const llama_cparams cparams;

    const llama_kv_cache_context * mctx;
};

// V-less input for the KV cache
// ref: https://github.com/ggml-org/llama.cpp/pull/19067
class llm_graph_input_attn_k : public llm_graph_input_i {
public:
    llm_graph_input_attn_k(
            const llama_hparams & hparams,
            const llama_cparams & cparams,
            const llama_kv_cache_context * mctx) :
        hparams(hparams),
        cparams(cparams),
        mctx(mctx) {
    }
    ~llm_graph_input_attn_k() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    // like can_reuse, but does not re-bind mctx
    bool can_reuse_impl(const llm_graph_params & params);

    ggml_tensor * get_k_idxs() const { return self_k_idxs; }

    ggml_tensor * self_k_idxs = nullptr; // I64 [n_batch]

    llm_attn_mask self_attn_mask;

    const llama_hparams hparams;
    const llama_cparams cparams;

    const llama_kv_cache_context * mctx;
};

class llm_graph_input_attn_k_dsa : public llm_graph_input_i {
public:
    llm_graph_input_attn_k_dsa(
            const llama_hparams & hparams,
            const llama_cparams & cparams,
            const llama_kv_cache_dsa_context * mctx) :
        hparams(hparams),
        cparams(cparams),
        mctx(mctx) {
    }
    ~llm_graph_input_attn_k_dsa() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    // like can_reuse, but does not re-bind mctx
    bool can_reuse_impl(const llm_graph_params & params);

    ggml_tensor * get_k_idxs_mla() const { return self_k_idxs_mla; }
    ggml_tensor * get_k_idxs_lid() const { return self_k_idxs_lid; }

    ggml_tensor * self_k_idxs_mla = nullptr; // I64 [n_batch]
    ggml_tensor * self_k_idxs_lid = nullptr; // I64 [n_batch]

    llm_attn_mask self_attn_mask_mla;
    llm_attn_mask self_attn_mask_lid;

    std::vector<ggml_tensor *> self_k_rot_lid;

    const llama_hparams hparams;
    const llama_cparams cparams;

    const llama_kv_cache_dsa_context * mctx;
};

// DSA input (full-attention layers + indexer) with K-only input for the SWA layers
class llm_graph_input_attn_k_dsa_iswa : public llm_graph_input_i {
public:
    llm_graph_input_attn_k_dsa_iswa(
            std::unique_ptr<llm_graph_input_attn_k_dsa> inp_dsa,
            std::unique_ptr<llm_graph_input_attn_k>     inp_swa,
            const llama_kv_cache_dsa_iswa_context *     mctx) :
        inp_dsa(std::move(inp_dsa)),
        inp_swa(std::move(inp_swa)),
        mctx(mctx) {
    }
    ~llm_graph_input_attn_k_dsa_iswa() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    llm_graph_input_attn_k_dsa * get_dsa() const { return inp_dsa.get(); }
    llm_graph_input_attn_k     * get_swa() const { return inp_swa.get(); }

    std::unique_ptr<llm_graph_input_attn_k_dsa> inp_dsa;
    std::unique_ptr<llm_graph_input_attn_k>     inp_swa;

    const llama_kv_cache_dsa_iswa_context * mctx;
};

// standard K/V attention input against the base cache, plus destination indices for the indexer key cache
class llm_graph_input_attn_kv_msa : public llm_graph_input_attn_kv {
public:
    llm_graph_input_attn_kv_msa(
            const llama_hparams & hparams,
            const llama_cparams & cparams,
            const llama_kv_cache_msa_context * mctx);
    ~llm_graph_input_attn_kv_msa() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * get_k_idxs_idx() const { return self_k_idxs_idx; }

    ggml_tensor * self_k_idxs_idx = nullptr; // I64 [n_batch]

    const llama_kv_cache_msa_context * mctx_msa;
};

class llm_graph_input_attn_kv_iswa : public llm_graph_input_i {
public:
    llm_graph_input_attn_kv_iswa(
            const llama_hparams & hparams,
            const llama_cparams & cparams,
            const llama_kv_cache_iswa_context * mctx) :
        hparams(hparams),
        cparams(cparams),
        mctx(mctx) {
    }
    ~llm_graph_input_attn_kv_iswa() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * get_k_idxs()     const { return self_k_idxs; }
    ggml_tensor * get_v_idxs()     const { return self_v_idxs; }
    ggml_tensor * get_k_idxs_swa() const { return self_k_idxs_swa; }
    ggml_tensor * get_v_idxs_swa() const { return self_v_idxs_swa; }

    ggml_tensor * self_k_idxs     = nullptr; // I64 [n_batch]
    ggml_tensor * self_v_idxs     = nullptr; // I64 [n_batch] or [n_batch*n_embd_v_gqa]
    ggml_tensor * self_k_idxs_swa = nullptr; // I64 [n_batch]
    ggml_tensor * self_v_idxs_swa = nullptr; // I64 [n_batch] or [n_batch*n_embd_v_gqa]

    llm_attn_mask self_attn_mask;
    llm_attn_mask self_attn_mask_swa;

    std::vector<ggml_tensor *> self_k_rot;
    std::vector<ggml_tensor *> self_v_rot;

    std::vector<ggml_tensor *> self_k_rot_swa;
    std::vector<ggml_tensor *> self_v_rot_swa;

    const llama_hparams hparams;
    const llama_cparams cparams;

    const llama_kv_cache_iswa_context * mctx;
};

class llm_graph_input_attn_k_iswa : public llm_graph_input_i {
public:
    llm_graph_input_attn_k_iswa(
            const llama_hparams & hparams,
            const llama_cparams & cparams,
            const llama_kv_cache_iswa_context * mctx) :
        hparams(hparams),
        cparams(cparams),
        mctx(mctx) {
    }
    ~llm_graph_input_attn_k_iswa() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * get_k_idxs()     const { return self_k_idxs; }
    ggml_tensor * get_k_idxs_swa() const { return self_k_idxs_swa; }

    ggml_tensor * self_k_idxs     = nullptr; // I64 [n_batch]
    ggml_tensor * self_k_idxs_swa = nullptr; // I64 [n_batch]

    llm_attn_mask self_attn_mask;
    llm_attn_mask self_attn_mask_swa;

    std::vector<ggml_tensor *> self_k_rot;
    std::vector<ggml_tensor *> self_k_rot_swa;

    const llama_hparams hparams;
    const llama_cparams cparams;

    const llama_kv_cache_iswa_context * mctx;
};

// DSV4 raw graph inputs are SWA-only, but their mask may be stream-shaped
// so raw K can be concatenated with DSV4 compressed K in one attention op.
class llm_graph_input_dsv4_raw {
public:
    llm_graph_input_dsv4_raw(
            const llama_cparams & cparams,
            const llama_kv_cache_dsv4_raw_context * mctx) :
        cparams(cparams),
        mctx(mctx) {
    }

    void set_input(const llama_ubatch * ubatch);

    ggml_tensor * get_k_idxs() const { return self_k_idxs; }

    ggml_tensor * self_k_idxs = nullptr; // I64 [n_batch]

    llm_attn_mask self_attn_mask;

    std::vector<ggml_tensor *> self_k_rot;

    // CED prefill trim (WP_DSV41_CED_PREFILL, src/models/deepseek41.cpp): set
    // by graph::graph() right after build_inp_dsv4() returns, before
    // set_input() runs, whenever the trim is active for this ubatch -- the
    // absolute position of the first replayed token. Forwarded to
    // llama_kv_cache::set_input_kq_mask's ced_replay_floor param. -1
    // (default, and the value for every ubatch the trim doesn't apply to)
    // means no restriction -- set_input() then behaves exactly as before
    // this field existed.
    llama_pos ced_replay_floor = -1;

    // CED prefill trim (WP_DSV41_CED_PREFILL, src/models/deepseek41.cpp):
    // when non-null, a SEPARATE, directly-filled I64 input tensor holding
    // the trailing (this tensor's own ne[0]-many) raw-window write indices,
    // built and set by graph::graph() right after build_inp_dsv4() returns,
    // alongside ced_replay_floor. Deliberately NOT a ggml_view_1d of
    // self_k_idxs: that view -- of an INPUT LEAF specifically, as opposed to
    // a view of a computed tensor -- is what turned out to corrupt the raw-
    // window cpy_k write at the seam layer (see the report). Null (default)
    // when the trim is inactive for this ubatch; set_input() then never
    // touches it.
    ggml_tensor * ced_k_idxs_trailing        = nullptr;
    uint32_t      ced_k_idxs_trailing_offset = 0;

    // CED prefill trim NaN fix (2026-09-22): like ced_k_idxs_trailing just
    // above, but for the mask. Was previously produced by
    // dsv41_ced_mask_for_nt's ggml_view_4d + ggml_cont of self_kq_mask_cnv
    // (a host-resident graph-wide input LEAF) -- the exact same
    // "fresh-per-layer-view-of-a-host-leaf-feeding-a-GPU-op" shape already
    // diagnosed and fixed for k_idxs above (see that field's doc comment
    // and the crash-fix report), just never applied to the mask until this
    // fix: that view+cont was found to produce wrong data (way more
    // "finite" entries than the n_kv_max bound allows, including some
    // actual NaN bit patterns) for specific rows of the narrowed copy,
    // which poisoned the seam layer's attention softmax for those rows.
    // ced_kq_mask_trailing sidesteps it exactly like ced_k_idxs_trailing
    // does: set_input() fills it with a plain host-to-host memcpy of the
    // trailing rows of the already-correctly-filled self_kq_mask, not a
    // GPU op reading a view of it. Null (default) when the trim is
    // inactive; set_input() then never touches it, and
    // dsv41_ced_mask_for_nt() falls back to its old (safe when nt ==
    // ne[1], i.e. a no-op) behavior.
    ggml_tensor * ced_kq_mask_trailing = nullptr;

    // CED prefill trim fix (round 2, code-review sweep): like
    // ced_k_idxs_trailing/ced_kq_mask_trailing above, but for RoPE
    // positions. graph::graph() previously built the decoder-range layers'
    // narrowed `inp_pos` as a plain `ggml_view_1d` of the graph-wide
    // `inp_pos` input LEAF (built by build_inp_pos(), a host-filled
    // ggml_set_input tensor) and fed that view straight into
    // ggml_rope_ext/ggml_rope_ext_back at every decoder-range layer -- the
    // exact same "GPU op reads a view of a host-resident input leaf" shape
    // already diagnosed and fixed above for k_idxs and the mask, just never
    // applied here. ced_pos_trailing sidesteps it exactly like its two
    // siblings: it is its own ordinary graph input (I32, `ced_w` elements),
    // filled directly from `ubatch->pos` in set_input() below (not derived
    // from the already-built `inp_pos` tensor at all, since that one is not
    // guaranteed to be host-resident the way self_kq_mask/self_k_idxs are --
    // sourcing straight from `ubatch->pos`, the same host array
    // llm_graph_input_pos::set_input() itself copies from, sidesteps the
    // question entirely). Null (default) when the trim is inactive for this
    // ubatch; set_input() then never touches it.
    ggml_tensor * ced_pos_trailing        = nullptr;
    uint32_t      ced_pos_trailing_offset = 0;

    const llama_cparams cparams;

    const llama_kv_cache_dsv4_raw_context * mctx;
};

class llm_graph_input_dsv4 : public llm_graph_input_i {
public:
    struct comp_input {
        ggml_tensor * state_pos        = nullptr; // I32 [n_state]
        ggml_tensor * state_persist_src_idxs = nullptr; // I32 [n_state_persist]
        ggml_tensor * state_persist_dst_idxs = nullptr; // I32 [n_state_persist]
        ggml_tensor * state_restore_src_idxs = nullptr; // I32 [n_state_restore]
        ggml_tensor * state_restore_dst_idxs = nullptr; // I32 [n_state_restore]
        ggml_tensor * state_snapshot_src_idxs = nullptr; // I32 [n_state_snapshot]
        ggml_tensor * state_snapshot_dst_idxs = nullptr; // I32 [n_state_snapshot]
        ggml_tensor * state_read_idxs  = nullptr; // I32 [ratio*n_state_write]
        ggml_tensor * state_write_idxs = nullptr; // I64 [n_state_write]
        ggml_tensor * state_write_pos  = nullptr; // I32 [n_state_write]

        ggml_tensor * kq_mask    = nullptr; // F32 [n_kv, n_batch/n_stream, 1, n_stream]

        // CED prefill trim NaN fix: see
        // llm_graph_input_dsv4_raw::ced_kq_mask_trailing's doc comment --
        // same fix, applied to the compressed (csa/hca) mask. Offset shared
        // across csa/hca: llm_graph_input_dsv4::ced_mask_trailing_offset.
        ggml_tensor * ced_kq_mask_trailing = nullptr;

        // the same causal mask as one number per token -- the count of compressed rows it sees
        // (kq_mask holds 0 below it, -inf from it on) -- so prefill need not materialize an
        // [n_kv, n_tokens] mask: I32 [1, n_batch/n_stream, 1, n_stream], and its CED trailing copy
        ggml_tensor * kq_lim     = nullptr;
        ggml_tensor * ced_kq_lim_trailing = nullptr;

        std::vector<ggml_tensor *> k_rot;
    };

    llm_graph_input_dsv4(
            const llama_cparams & cparams,
            std::unique_ptr<llm_graph_input_dsv4_raw> inp_raw,
            const llama_kv_cache_dsv4_context * mctx) :
        inp_raw(std::move(inp_raw)),
        cparams(cparams),
        mctx(mctx) {
    }
    ~llm_graph_input_dsv4() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    llm_graph_input_dsv4_raw * get_raw() const { return inp_raw.get(); }
    const comp_input & get_csa() const { return inp_csa; }
    const comp_input & get_hca() const { return inp_hca; }
    const comp_input & get_lid() const { return inp_lid; }

    std::unique_ptr<llm_graph_input_dsv4_raw> inp_raw;

    comp_input inp_csa;
    comp_input inp_hca;
    comp_input inp_lid;

    // CED prefill trim NaN fix: row offset for inp_csa/inp_hca's (and, if
    // ever built, inp_lid's) ced_kq_mask_trailing -- same value as
    // llm_graph_input_dsv4_raw::ced_k_idxs_trailing_offset (both are
    // ced_offset from graph::graph()), kept as a separate field since this
    // one lives on the other input object. 0 (default) is inert: set_input()
    // only reads it when a ced_kq_mask_trailing tensor was actually built.
    uint32_t ced_mask_trailing_offset = 0;

    const llama_cparams cparams;

    const llama_kv_cache_dsv4_context * mctx;
};

// WP_SPINE_ROW_GROUPS (S3): one row group of a single-sequence verify ubatch.
// group 0 = rows [0,k) (plan.a), group 1 = rows [k,R) (plan.b). The group owns
// a facade llm_graph_input_dsv4 (raw k_idxs / kq_mask and csa/hca/lid comp
// inputs) whose tensors are dedicated host-filled leaves sized to the group.
// They are never views of the whole-ubatch leaves. The raw kq_mask rows are
// copied from the parent's kq_mask leaf, so the parent's set_input() must run
// before this one's.
class llm_graph_input_dsv4_rowgroup : public llm_graph_input_i {
public:
    llm_graph_input_dsv4_rowgroup(
            const llama_cparams & cparams,
            const llama_kv_cache_dsv4_context * mctx,
            int      group,
            uint32_t k,
            uint32_t R);
    ~llm_graph_input_dsv4_rowgroup() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    int      get_group() const { return group; }
    uint32_t get_r0()    const { return r0; }
    uint32_t get_width() const { return width; }

    const llm_graph_input_dsv4 & get_facade() const { return *facade; }
    ggml_tensor * get_inp_pos() const { return inp_pos; }

    std::unique_ptr<llm_graph_input_dsv4> facade;

    // dedicated I32 [width] RoPE positions for this group's rows (replaces the
    // graph-wide inp_pos leaf inside the group's attention/indexer rope ops)
    ggml_tensor * inp_pos = nullptr;

    // whole-ubatch raw kq_mask leaf (parent->inp_raw->self_kq_mask) that
    // set_input() copies this group's rows from
    ggml_tensor * parent_kq_mask = nullptr;

    const llama_cparams cparams;
    const llama_kv_cache_dsv4_context * mctx;

    const int      group;
    const uint32_t k;     // split point: group 0 = [0,k), group 1 = [k,R)
    const uint32_t r0;    // first ubatch row of this group
    const uint32_t width; // number of rows in this group
};


class llm_graph_input_attn_cross : public llm_graph_input_i {
public:
    llm_graph_input_attn_cross(const llama_cross * cross) : cross(cross) {}
    ~llm_graph_input_attn_cross() = default;

    void set_input(const llama_ubatch * ubatch) override;


    llm_attn_mask cross_attn_mask;

    const llama_cross * cross = nullptr;
};

class llm_graph_input_mem_hybrid : public llm_graph_input_i {
public:
    llm_graph_input_mem_hybrid(
            const llama_cparams & cparams,
            std::unique_ptr<llm_graph_input_attn_kv> inp_attn,
            std::unique_ptr<llm_graph_input_rs>      inp_rs,
            const llama_memory_hybrid_context *      mctx) :
        inp_attn(std::move(inp_attn)),
        inp_rs(std::move(inp_rs)),
        cparams(cparams),
        mctx(mctx) { }
    virtual ~llm_graph_input_mem_hybrid() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    std::unique_ptr<llm_graph_input_attn_kv> inp_attn;
    std::unique_ptr<llm_graph_input_rs>      inp_rs;

    llm_graph_input_attn_kv * get_attn() const { return inp_attn.get(); }
    llm_graph_input_rs      * get_recr() const { return inp_rs.get(); }

    const llama_cparams cparams;

    const llama_memory_hybrid_context * mctx;
};

class llm_graph_input_mem_hybrid_k : public llm_graph_input_i {
public:
    llm_graph_input_mem_hybrid_k(
            const llama_cparams & cparams,
            std::unique_ptr<llm_graph_input_attn_k> inp_attn,
            std::unique_ptr<llm_graph_input_rs>      inp_rs,
            const llama_memory_hybrid_context *      mctx) :
        inp_attn(std::move(inp_attn)),
        inp_rs(std::move(inp_rs)),
        cparams(cparams),
        mctx(mctx) { }
    virtual ~llm_graph_input_mem_hybrid_k() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    std::unique_ptr<llm_graph_input_attn_k> inp_attn;
    std::unique_ptr<llm_graph_input_rs>      inp_rs;

    llm_graph_input_attn_k * get_attn() const { return inp_attn.get(); }
    llm_graph_input_rs      * get_recr() const { return inp_rs.get(); }

    const llama_cparams cparams;

    const llama_memory_hybrid_context * mctx;
};

class llm_graph_input_mem_hybrid_iswa : public llm_graph_input_i {
public:
    llm_graph_input_mem_hybrid_iswa(
            const llama_cparams & cparams,
            std::unique_ptr<llm_graph_input_attn_kv_iswa> inp_attn,
            std::unique_ptr<llm_graph_input_rs>          inp_rs,
            const llama_memory_hybrid_iswa_context *     mctx) :
        inp_attn(std::move(inp_attn)),
        inp_rs(std::move(inp_rs)),
        cparams(cparams),
        mctx(mctx) { }
    virtual ~llm_graph_input_mem_hybrid_iswa() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    std::unique_ptr<llm_graph_input_attn_kv_iswa> inp_attn;
    std::unique_ptr<llm_graph_input_rs>          inp_rs;

    llm_graph_input_attn_kv_iswa * get_attn() const { return inp_attn.get(); }
    llm_graph_input_rs           * get_recr() const { return inp_rs.get(); }

    const llama_cparams cparams;

    const llama_memory_hybrid_iswa_context * mctx;
};

// hybrid iswa memory with a per-head attention bias that depends on the distance from the query to the cell (Inkling)
// the KQ masks are always dense (rows == nullptr) and are filled from the same cells as the distances, so that the bias
// gathered by distance lines up with the mask
class llm_graph_input_mem_hybrid_iswa_rel : public llm_graph_input_i {
public:
    llm_graph_input_mem_hybrid_iswa_rel(
            const llama_cparams & cparams,
            std::unique_ptr<llm_graph_input_attn_kv_iswa> inp_attn,
            std::unique_ptr<llm_graph_input_rs>          inp_rs,
            const llama_memory_hybrid_iswa_context *     mctx,
            uint32_t extent,
            uint32_t extent_swa) :
        inp_attn(std::move(inp_attn)),
        inp_rs(std::move(inp_rs)),
        extent(extent),
        extent_swa(extent_swa),
        cparams(cparams),
        mctx(mctx) { }
    virtual ~llm_graph_input_mem_hybrid_iswa_rel() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override;

    std::unique_ptr<llm_graph_input_attn_kv_iswa> inp_attn;
    std::unique_ptr<llm_graph_input_rs>          inp_rs;

    llm_graph_input_attn_kv_iswa * get_attn() const { return inp_attn.get(); }
    llm_graph_input_rs           * get_recr() const { return inp_rs.get(); }

    // distance from the token to the cell, extent for the empty, future and more distant cells
    ggml_tensor * self_rel_pos     = nullptr; // I32 [n_kv,     n_batch]
    ggml_tensor * self_rel_pos_swa = nullptr; // I32 [n_kv_swa, n_batch]

    const uint32_t extent;
    const uint32_t extent_swa;

    const llama_cparams cparams;

    const llama_memory_hybrid_iswa_context * mctx;
};

class llm_graph_input_sampling : public llm_graph_input_i {
public:
    llm_graph_input_sampling(std::map<llama_seq_id, llama_sampler *> samplers) :
        samplers(std::move(samplers)) { }
    virtual ~llm_graph_input_sampling() = default;

    void set_input(const llama_ubatch * ubatch) override;
    bool can_reuse(const llm_graph_params & params) override;

    std::map<llama_seq_id, llama_sampler *> samplers;
};

//
// llm_graph_result
//

// these objects deliver the result from the graph build process back to the llama_context
// note that the input tensors created for the graph are referenced here - the goal is to be able to populate their
//   specific data, by calling the set_inputs() method
// along with the input tensors, the object also provides commonly used outputs tensors, such as logits, embeddings, etc.
//   these are used by the llama_context to extact the relevant data, based on the compute parameters

// callback that allows us to apply custom logic to each tensor (e.g. ggml-alloc, offloading, etc.)
using llm_graph_cb = std::function<void(const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il)>;

class llm_graph_result;

struct llm_graph_params {
    const llama_model * model = nullptr;

    llama_cparams cparams;

    llama_ubatch ubatch; // note: intentionally make a copy

    llm_graph_type gtype;

    ggml_backend_sched_t sched;
    ggml_backend_t backend_cpu;

    const llama_adapter_cvec     * cvec;
    const llama_adapter_loras    * loras;
    const ml8_registry           * ml8_reg = nullptr;
    const llama_memory_context_i * mctx;
    const llama_cross            * cross;
    pipe_expert_dispatcher::graph_dispatcher * expert_dispatch = nullptr;
    const llama_moe_cache        * moe_cache;

    ggml_tensor * layer_inp_dev = nullptr; // own layer input device buffer (write)
    ggml_tensor * layer_inp_src = nullptr; // ctx_other's layer input device buffer (read)
    ggml_tensor * h_nextn_dev   = nullptr; // own h_nextn device buffer (write)
    ggml_tensor * h_nextn_src   = nullptr; // ctx_state_src's h_nextn device buffer (read)
    const llama_weight_scales * w_scales = nullptr;

    std::map<llama_seq_id, llama_sampler *> samplers;

    static bool samplers_equal(
          const std::map<llama_seq_id, llama_sampler *> & lhs,
          const std::map<llama_seq_id, llama_sampler *> & rhs) {
        if (lhs.size() != rhs.size()) {
            return false;
        }
        for (const auto & [seq_id, sampler] : lhs) {
            auto it = rhs.find(seq_id);
            if (it == rhs.end() || it->second != sampler) {
                return false;
            }
        }
        return true;
    }

    uint32_t n_outputs;

    llm_graph_cb cb;

    llm_graph_result * res;

    // WP_QWEN4EXP_LAYER_CUT (Stage 3, pipelined-prefill): when true, the arch's
    // build_arch_graph() builds a single explicit stage instead of the whole
    // decode graph -- see llama_context::layer_cut_eligible() for the gate
    // (arch/gtype/pooling/ubatch-width conditions) and
    // llama_context::process_ubatch_staged() for the serial stage-list driver.
    // Default false: the whole-graph path below is structurally untouched.
    bool layer_cut = false;

    // valid only when layer_cut is true: [0, n_layer) selects one trunk layer,
    // n_layer selects the terminal head (plan item 3 -- MTP/NextN keeps its own
    // separate whole graph and is never staged).
    int32_t stage_il = -1;

    // return true if the "other" params would result in a graph with the same topology as with the current params
    //   having the same topology allows us to reuse the graph in some cases
    bool allow_reuse(const llm_graph_params & other) const {
        // first check the ubatch
        bool can_reuse_ubatch =
            ubatch.equal_seqs() == other.ubatch.equal_seqs() &&
            ubatch.n_tokens     == other.ubatch.n_tokens &&
            ubatch.n_seq_tokens == other.ubatch.n_seq_tokens &&
            ubatch.n_seqs       == other.ubatch.n_seqs &&
            ubatch.n_seqs_unq   == other.ubatch.n_seqs_unq &&
            ubatch.is_mixed()   == other.ubatch.is_mixed() &&
            (
                (!ubatch.token && !other.ubatch.token) ||
                (!ubatch.embd  && !other.ubatch.embd)  ||
                (ubatch.token && other.ubatch.token && ubatch.embd && other.ubatch.embd)
            ) &&
            (!ubatch.embd_state == !other.ubatch.embd_state) &&
            (!ubatch.embd_row   == !other.ubatch.embd_row);

        // when we split the batch using "equal_seqs" we have to verify that the participating sequences are the same
        //   the reason is because the set of attention streams would be different for different sequences
        if (can_reuse_ubatch && ubatch.equal_seqs()) {
            if (!ubatch.data) {
                // if the old ubatch does not own it's data, then we cannot guarantee that it is still alive, and
                //   therefore we cannot perform the sequence id check. normally should never happen
                can_reuse_ubatch = false;
            } else {
                for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                    can_reuse_ubatch &= ubatch.seq_id_unq[s] == other.ubatch.seq_id_unq[s];
                }
            }
        }

        if (!can_reuse_ubatch) {
            return false;
        }

        if (n_outputs != other.n_outputs) {
            return false;
        }

        // Same COUNT of output rows does not mean same output rows: two ubatches
        // can both want, say, one row out of n_tokens, but not the same row (one
        // wants only the final prompt token, another -- same count -- an interior
        // one for a different purpose). Reusing a graph built for one row set to
        // serve a request for a different one returns someone else's logits, with
        // no error to catch it. This used to be checked only when samplers were
        // attached (below); it must hold unconditionally, because a graph builder
        // is now free to make topology itself depend on which rows are requested
        // (see the deepseek41 CED prefill trim: it only computes a trailing window
        // of decoder layers, so a request for a row outside that window can only
        // be served by a *different* graph, not a relabeled reuse of this one).
        // When every token is an output (n_outputs == n_tokens, "logits_all")
        // there is only one possible row set for a given n_tokens -- already
        // covered by the count check above -- and ubatch.output is not populated
        // in that case, so skip the per-row scan rather than dereference null.
        if ((int64_t) n_outputs != (int64_t) ubatch.n_tokens || (int64_t) n_outputs != (int64_t) other.ubatch.n_tokens) {
            if (!ubatch.output || !other.ubatch.output || !ubatch.data || !other.ubatch.data) {
                return false;
            }
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                if (ubatch.output[i] != other.ubatch.output[i]) {
                    return false;
                }
            }
        }

        if (!samplers_equal(samplers, other.samplers)) {
            return false;
        }

        if (samplers.size() > 0) {
            if (!ubatch.data || !other.ubatch.data) {
                return false;
            }

            // check that the outputs are the same for all samplers
            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                if (ubatch.output[i]    != other.ubatch.output[i] ||
                    ubatch.seq_id[i][0] != other.ubatch.seq_id[i][0]) {
                    return false;
                }
            }
        }

        // TODO: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448035248
        if (cparams.nextn_layer_offset != other.cparams.nextn_layer_offset) {
            return false;
        }

        return
            cparams.embeddings              == other.cparams.embeddings              &&
            cparams.embeddings_nextn        == other.cparams.embeddings_nextn        &&
            cparams.embeddings_nextn_masked == other.cparams.embeddings_nextn_masked &&
            cparams.dspark_sample           == other.cparams.dspark_sample           &&
            cparams.causal_attn             == other.cparams.causal_attn             &&
            layer_inp_dev == other.layer_inp_dev &&
            layer_inp_src == other.layer_inp_src &&
            h_nextn_dev   == other.h_nextn_dev   &&
            h_nextn_src   == other.h_nextn_src   &&
            model == other.model &&
            gtype == other.gtype &&
            cvec    == other.cvec    &&
            loras   == other.loras   &&
            ml8_reg == other.ml8_reg &&
            expert_dispatch == other.expert_dispatch &&
            cross   == other.cross   &&
            // toggling WP_QWEN4EXP_LAYER_CUT or moving to a different stage changes the
            // graph topology entirely (plan item 1), so either difference forces a rebuild
            layer_cut == other.layer_cut &&
            stage_il  == other.stage_il;
    }
};

struct llm_graph_fused_node {
    llm_fused_op op;
    ggml_tensor * tensor;
    int il;
};

class llm_graph_result {
public:
    llm_graph_result(int64_t max_nodes);

    virtual ~llm_graph_result() = default;

    ggml_tensor * get_inp_tokens()  const { return t_inp_tokens; }
    ggml_tensor * get_logits()      const { return t_logits; }
    ggml_tensor * get_argmax()      const { return t_argmax; }
    ggml_tensor * get_dspark_conf() const { return t_dspark_conf; } // DSPARK_PROXY_CONF: F32 [n_outputs], prob of t_argmax
    ggml_tensor * get_topk_ids()    const { return t_topk_ids; }  // LLAMA_GPU_TOPK: I32 [Kc, n_outputs]
    ggml_tensor * get_topk_vals()   const { return t_topk_vals; } // LLAMA_GPU_TOPK: F32 [Kc, n_outputs], logits at get_topk_ids
    ggml_tensor * get_embd()        const { return t_embd; }
    ggml_tensor * get_embd_pooled() const { return t_embd_pooled; }
    ggml_tensor * get_h_nextn()     const { return t_h_nextn; }

    ggml_tensor * get_layer_inp(int il) const { return t_layer_inp[il]; }

    ggml_cgraph  * get_gf()  const { return gf; }
    ggml_context * get_ctx() const { return ctx_compute.get(); }

    int64_t get_max_nodes() const;

    void set_max_nodes(int64_t max_nodes);

    void reset();

    void set_inputs(const llama_ubatch * ubatch);
    void set_outputs(const llm_graph_params & params);

    // try to update the existing graph result using the new graph parameters in order to reuse it
    // this can only be done if we determine that the resulting graph using the new graph parameters
    //   would be identical to the existing graph. in that case, we simply have to update the memory
    //   contexts of the input tensors of the graph and we can reuse it for another computation
    // return true if the graph was updated and can be reused
    bool can_reuse(const llm_graph_params & params);

    llm_graph_input_i * add_input(llm_graph_input_ptr input);

    void add_fused_node(llm_graph_fused_node result);

    // Hadamard-transformed activations, keyed by (input, rotation): folded weights that read the same activation share one transform
    ggml_tensor * get_hdmd_input(const ggml_tensor * cur, const ggml_tensor * rot) const;
    void          set_hdmd_input(const ggml_tensor * cur, const ggml_tensor * rot, ggml_tensor * res);

    const std::vector<llm_graph_fused_node> & get_fused_nodes() const { return fused_nodes; }

    void set_params(const llm_graph_params & params);

    // important graph nodes
    ggml_tensor * t_inp_tokens  = nullptr;
    ggml_tensor * t_inp_embd    = nullptr; // [n_embd_inp, n_tokens]
    ggml_tensor * t_logits      = nullptr;
    ggml_tensor * t_embd        = nullptr;
    ggml_tensor * t_h_pre_norm  = nullptr;  // MTP draft-loop pre-norm hidden state (our custom slot)
    ggml_tensor * t_embd_pooled = nullptr;
    ggml_tensor * t_h_nextn     = nullptr; // [n_embd, n_outputs] hidden state before final output norm

    // WP_QWEN4EXP_LAYER_CUT: the post-FFN res_hc boundary tensor for a single staged
    // trunk-layer or trunk-layer-input stage (llama_context::process_ubatch_staged
    // marks it as a graph output/input via ggml_set_output/ggml_set_input and copies
    // it across stages). Unused (stays null) on the whole-graph path.
    ggml_tensor * t_stage_out = nullptr;
    ggml_tensor * t_stage_in  = nullptr;

    // WP_QWEN4EXP_LAYER_CUT_TRACE diagnostic only (default empty, zero cost
    // when the env var is unset): the whole-graph path's per-layer res_hc
    // outputs, indexed by il, for a direct apples-to-apples diff against the
    // staged path's per-stage boundary sums. Populated (and each entry marked
    // ggml_set_output) only when llama_context::process_ubatch detects the
    // trace env var; read back and printed after compute, then discarded.
    std::vector<ggml_tensor *> t_trace_layer_out;

    std::vector<ggml_tensor *> t_layer_inp;
    // Set when the graph deliberately did not compute the requested layer-input taps for
    // this ubatch (DS4.1 CED skip-nonfinal: no decoder, nothing downstream reads its rows).
    // The taps stay null and extract_layer_inputs zero-fills their rows.
    bool layer_inp_skipped = false;

    ggml_tensor * t_argmax = nullptr; // LLAMA_GPU_ARGMAX: I32 [n_outputs]
    ggml_tensor * t_dspark_conf = nullptr; // DSPARK_PROXY_CONF: F32 [n_outputs], softmax prob of each t_argmax id
    ggml_tensor * t_topk_ids  = nullptr; // LLAMA_GPU_TOPK: I32 [Kc, n_outputs] top-Kc ids of the logits
    ggml_tensor * t_topk_vals = nullptr; // LLAMA_GPU_TOPK: F32 [Kc, n_outputs] logits at t_topk_ids (bit-exact)

    std::vector<ggml_tensor *> t_sampled;
    std::vector<ggml_tensor *> t_sampled_probs;
    std::vector<ggml_tensor *> t_sampled_logits;
    std::vector<ggml_tensor *> t_candidates;

    std::vector<ggml_tensor *> t_sampling_all;

    // [0] is the LLAMA_MOE_RANDOM_ROUTING input, the rest are views of it
    std::vector<ggml_tensor *> t_moe_ids;

    std::vector<llm_graph_input_ptr> inputs;
    std::vector<llm_graph_fused_node> fused_nodes;

    std::map<std::pair<const ggml_tensor *, const ggml_tensor *>, ggml_tensor *> hdmd_inputs;

    ggml_context_ptr ctx_compute;

    // memory buffers used to evaluate the model
    std::unique_ptr<uint8_t[]> buf_compute_meta;
    size_t buf_compute_meta_size = 0;

    ggml_cgraph * gf;

private:
    int64_t max_nodes;

    // keep a copy of the previous graph parameters
    // we will use this to determine whether the graph can be reused by comparing them with the new parameters
    // note: these are updated after constructing the new graph
    llm_graph_params params;

    // env: LLAMA_GRAPH_RESULT_DEBUG
    int debug = 0;
};

using llm_graph_result_ptr = std::unique_ptr<llm_graph_result>;

// WP_QWEN4EXP_LAYER_CUT (Stage 3) logical execution slot (plan item 4): one
// ubatch's walk through the 49 stage descriptors (48 trunk layers + terminal
// head), owned by llama_context, not a second ggml scheduler/arena. Boundary
// activations are a single reused host buffer (see boundary_host below),
// never all 48 intermediates.
//
// Stage 4 seam (plan item 8): a second slot would carry its own ubatch/mctx,
// cursor, boundary state and dispatch handle key without changing this shape --
// the executor becomes one-stage/ready-queue scheduling across slots instead of
// the single-slot serial loop Stage 3 implements in
// llama_context::process_ubatch_staged().
struct llm_graph_stage_slot {
    const llama_ubatch           * ubatch = nullptr; // borrowed, valid for the slot's lifetime
    const llama_memory_context_i * mctx   = nullptr; // already applied by the caller before staging starts

    uint32_t n_stages = 0; // n_layer trunk stages + 1 terminal head stage
    uint32_t cur      = 0; // next stage index to build/execute, in [0, n_stages)

    // the post-FFN res_hc boundary handed from stage il to stage il+1, held as a
    // single reused HOST buffer between the two independently-allocated/scheduled
    // stage graphs: stage il's t_stage_out is read back here
    // (ggml_backend_tensor_get) right after that stage computes, then written
    // into stage il+1's t_stage_in (ggml_backend_tensor_set) once it is
    // allocated. One live copy at a time -- never all 48 intermediates (plan
    // item 4). This is a deliberately simpler, easier-to-verify-by-inspection
    // stand-in for "allocator-managed ping-pong": see the Stage 3 summary.
    std::vector<float> boundary_host;

    // the terminal stage's own llm_graph_result carries the real output tensors
    // (t_logits/t_embd/t_h_nextn/...); llama_context::process_ubatch_staged returns it
    llm_graph_result * res_terminal = nullptr;

    // FIX 5 (adversarial review 2026-09-01): true from the moment any stage in
    // the current walk fails (build/alloc/compute/dispatch error) until the
    // NEXT reset(). This is the documented stage-4 seam (plan item 8) -- a
    // future ready-queue reader must be able to tell "this slot's last walk
    // did not complete" from the slot alone, not by noticing res_terminal is
    // stale/dangling. process_ubatch_staged sets this (and clears
    // res_terminal) on every early-failure return, not just the final one.
    bool failed = false;

    // Containment for the torn-recurrent-state gap (2026-09-01 review):
    // per-layer rollback of recurrent conv/SSM state is out of scope (see
    // llama-memory-recurrent.cpp:182-183 -- these models "can't have a state
    // partially erased" mid-sequence), so a staged failure that occurred at or
    // after the FIRST stage's graph_compute (i.e. any persistent per-layer
    // cache write may already have landed) cannot be trusted to leave a
    // recoverable partial state. true means: decode()'s failure cleanup must
    // remove this ubatch's sequences OUTRIGHT (seq_rm with p0=0) instead of
    // the normal pos_min partial removal, because layers that already
    // computed for this token and layers that never got to run are now
    // mutually inconsistent and nothing here can tell them apart per layer.
    // false (a failure strictly before stage 0's graph_compute, e.g.
    // mctx->apply() or stage 0's own build/alloc) means nothing was written
    // yet, so no special handling is needed. Cleared on every reset(), so a
    // later successful walk (or one that fails before compute) never leaves a
    // stale true behind.
    bool state_torn = false;

    void reset() {
        cur = 0;
        res_terminal = nullptr;
        failed      = false;
        state_torn  = false;
    }
};

// Vocab lm_head rows materialized in a reserved or live graph. Prefill
// embeddings / nextn stay full-width; the lm_head does not. Shared with
// llama_context::output_reserve so the host logits arena matches the graph.
static constexpr uint32_t llm_graph_logit_row_cap = 32;

//
// llm_graph_context
//

// used in build_rs to properly order writes and avoid unnecessary copies
using llm_graph_get_rows_fn = std::function<ggml_tensor * (ggml_context *, ggml_tensor * states, ggml_tensor * ids)>;

struct llm_graph_qkv {
    ggml_tensor * q; // [n_embd_head, n_head,    n_tokens]
    ggml_tensor * k; // [n_embd_head, n_head_kv, n_tokens]
    ggml_tensor * v; // [n_embd_head, n_head_kv, n_tokens]
};

struct llm_graph_amax_src1 {
    ggml_tensor * res;     // cur rescaled
    ggml_tensor * scale_s; // scale to undo on the matmul result, or nullptr
};

// LLAMA_MOE_ROUTE_FUSED (default off): fused ML8 MoE routing and tail, see ggml_moe_route_post / ggml_moe_tail.
// Enabled by the env var LLAMA_MOE_ROUTE_FUSED=1 (read once).
bool llm_moe_route_fused_enabled();

// Shared-expert input for the fused MoE tail. The caller sets shexp (ffn_shexp, [N, T] f32, before the gate) and
// shexp_logits (shared gate logits, [1, T] f32). If the fused path is taken, build_moe_ffn_ml8 sets out to the final
// FFN output (moe + sigmoid-gated shexp, [N, T] f32), and the caller must use it instead of its own shexp gate and add.
// Dispatch mode (generic build_moe_ffn with expert_dispatch, shexp == nullptr): only the routing is fused. build_moe_ffn
// sets sg to the sigmoid of shexp_logits ([1, T] f32, from ggml_moe_route_post); the caller multiplies its own shexp by it.
struct llm_moe_shexp_fuse {
    ggml_tensor * shexp        = nullptr;
    ggml_tensor * shexp_logits = nullptr;
    ggml_tensor * out          = nullptr;
    ggml_tensor * sg           = nullptr;
};

struct llm_graph_context {
    const llama_model & model;

    const llama_hparams & hparams;
    const llama_cparams & cparams;
    const llama_ubatch  & ubatch;

    const llama_prec_policy & prec_policy;

    const int64_t n_embd;
    const int64_t n_layer;
    const int64_t n_layer_nextn;
    const int64_t n_rot;
    const int64_t n_ctx;       // user-specified context size (can be different from n_ctx_train)
    const int64_t n_head;
    const int64_t n_head_kv;
    const int64_t n_embd_head_k;
    const int64_t n_embd_k_gqa;
    const int64_t n_embd_head_v;
    const int64_t n_embd_v_gqa;
    const int64_t n_expert;
    const int64_t n_expert_used;

    const float freq_base;
    const float freq_scale;
    const float ext_factor;
    const float attn_factor;
    const float beta_fast;
    const float beta_slow;
    const float norm_eps;
    const float norm_rms_eps;

    const int64_t n_tokens;
    const int64_t n_outputs;
    const int32_t n_ctx_orig; // yarn

    const enum llama_pooling_type pooling_type;
    const enum llama_rope_type    rope_type;

    ggml_backend_sched_t sched;

    ggml_backend_t backend_cpu; // TODO: needed by build_attn_mha, figure out a way to remove?

    const llama_adapter_cvec     * cvec;
    const llama_adapter_loras    * loras;
    const ml8_registry           * ml8_reg = nullptr;
    const llama_memory_context_i * mctx;
    const llama_cross            * cross;
    pipe_expert_dispatcher::graph_dispatcher * expert_dispatch;
    const llama_moe_cache        * moe_cache;

    // FP8_B128 phase 2: per-graph-build memo for the shared GGML_OP_FP8_QUANT_ROT
    // node (see fp8_qrot_memo / build_ml8_or_mul_mat in llama-ml8-registry.h).
    // `ml8_reg` above is owned by the model and lives across every graph build;
    // this map must NOT — it resets implicitly because llama_model::build_graph
    // constructs a brand-new unique_ptr<llm_graph_context> (this object) for
    // every call, so a plain default-constructed member here starts empty each
    // time. `mutable` because build_lora_mm is const.
    mutable fp8_qrot_memo ml8_fp8b128_qrot_memo;

    // WP_QWEN4EXP_LAYER_CUT (Stage 3): see llm_graph_params::layer_cut/stage_il.
    // Always false/-1 unless the gate in llama_context::layer_cut_eligible() enabled it.
    const bool    layer_cut;
    const int32_t stage_il;

    // When true, build_moe_ffn's dispatch branch returns the ISSUE node and
    // the caller must shexp_after_issue() the shared-expert *input* (so the
    // GPU FFN cannot start before send) then complete_moe_dispatch() after
    // building shexp (wait + add). DS4 and qwen4exp set this.
    bool moe_dispatch_split_shexp = false;

    // WP_SPINE_ROW_GROUPS (S5/S6): row group (0 = A .. 3 = D) being emitted by the trunk
    // builder, or -1. Selects the group dispatch op keys and tags cb() names _gA/_gB/_gC/_gD.
    mutable int32_t row_group_idx = -1;
    // WP_SPINE_ROW_GROUPS: number of row groups G of the graph this builder emits (0 when not row-grouped).
    mutable int32_t row_group_count = 0;
    // WP_SPINE_ROW_GROUPS lane B (qwen4exp prefill): the recurrent states of this ubatch's single sequence were
    // already advanced by lane A, whose writes precede lane B in graph order. build_rs then reads the sequence's
    // own cell (the head row) as it stands: no zero-row clear (that would wipe lane A's state on a new sequence)
    // and no gather from the copy-source cell.
    mutable bool rs_read_head = false;

    // w_hint: a shared-expert weight; with WP_SHEXP_SPINE_PIN=1 its GPU becomes the shexp input's backend (see .cpp)
    ggml_tensor * shexp_after_issue(ggml_tensor * cur, int il, const ggml_tensor * w_hint = nullptr);

    ggml_tensor * complete_moe_dispatch(ggml_tensor * moe_or_issued,
                                        ggml_tensor * shexp,
                                        int           il);

    // WP_LOCAL_EXPERT_OWNER: masked ML8 node over the locally owned experts of one issue (x, selected and
    // weights are that issue's chunk). Ordered after the issue via after_issue. Built by build_moe_ffn's
    // split path; its F32 output is parked in local_expert_partials and added to shexp by complete_moe_dispatch.
    // group / chunk_index: the build_issue() args of the issue op this node pairs with (selects the offset slot).
    // last_chunk: this chunk is the last one the graph builds for the layer (the chunk path's chunk 1, or the
    // unchunked node). With row groups, the last consumer is also lane row_group_count - 1.
    ggml_tensor * build_local_experts_partial(ggml_tensor * x,
                                              ggml_tensor * selected,
                                              ggml_tensor * weights,
                                              int           il,
                                              float         swiglu_clamp,
                                              int32_t       group,
                                              int32_t       chunk_index,
                                              bool          last_chunk) const;

    // key = il * k_local_partial_stride + (row_group_idx + 1) (llama-graph.cpp), one block per layer for row_group_idx -1..3; mutable because build_moe_ffn is const.
    mutable std::vector<std::pair<int64_t, ggml_tensor *>> local_expert_partials;
    // WP_LOCAL_PHASED_FORK: dead-end SIGNAL nodes of the local node, expanded where its partial is consumed (POST)
    mutable std::vector<std::pair<int64_t, ggml_tensor *>> local_expert_deferred;

    const llama_hadamard * hdmd;

    ggml_tensor * layer_inp_dev;
    ggml_tensor * layer_inp_src;
    ggml_tensor * h_nextn_dev;
    ggml_tensor * h_nextn_src;
    const llama_weight_scales * w_scales;

    std::map<llama_seq_id, llama_sampler *> samplers;

    const llm_graph_cb & cb_func;

    llm_graph_result * res;

    ggml_context * ctx0 = nullptr;
    ggml_cgraph  * gf   = nullptr;

    llm_graph_context(const llm_graph_params & params);
    virtual ~llm_graph_context() = default;

    void cb(ggml_tensor * cur, const char * name, int il) const;

    // true when the last layer must be narrowed to the output rows before the nextn hidden state is captured
    bool crop_before_nextn(const ggml_tensor * inp_out_ids) const {
        return inp_out_ids != nullptr && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked);
    }

    // true when the nextn hidden state must be narrowed to the output rows after it is captured
    bool crop_after_nextn(const ggml_tensor * inp_out_ids) const {
        return inp_out_ids != nullptr && cparams.embeddings_nextn && !cparams.embeddings_nextn_masked;
    }

    //
    // common
    //

    ggml_tensor * build_cvec(
             ggml_tensor * cur,
                     int   il) const;

    // apply the activation-side transform of a Hadamard-folded weight, if any
    ggml_tensor * build_hadamard_input(
              ggml_tensor * w,
              ggml_tensor * cur) const;

    // scale tensor of a weight, nullptr if it has none
    ggml_tensor * get_weight_scale(const ggml_tensor * w) const;
    ggml_tensor * get_input_scale(const ggml_tensor * w) const;

    // do mat_mul, while optionally apply lora and the weight scale (see get_weight_scale).
    // out_type (LLAMA_ACT_BF16, 2026-09-18 phase 2): default GGML_TYPE_F32 is
    // byte-identical to every existing caller; GGML_TYPE_BF16 requests a bf16
    // dst from the underlying ml8 GEMM (build_ml8_or_mul_mat) when `w` is an
    // ML8_4/FP8_B128/ML8_FP8 weight -- asserts otherwise (see
    // build_ml8_or_mul_mat's doc comment in llama-ml8-registry.h). The weight
    // scale and LoRA are applied AFTER the matmul in whatever type it produced.
    // gate (optional): strided [head_dim, n_heads, n_tokens] f32 view; cur is
    // multiplied by sigmoid(gate) before the matmul -- in-kernel on the ML8_4
    // path (see build_ml8_or_mul_mat), explicit ops otherwise.
    // w_s (fork): explicit per-tensor output scale; when given it is applied exactly as before and the automatic
    // scale of w is NOT applied (no double scaling). When nullptr the automatic weight/input scale of w is used.
    ggml_tensor * build_lora_mm(
              ggml_tensor * w,
              ggml_tensor * cur,
              ggml_tensor * w_s = nullptr,
              enum ggml_type out_type = GGML_TYPE_F32,
              ggml_tensor * gate = nullptr) const;

    // do mat_mul_id, while optionally apply lora and the weight scale
    // if slots is set, the experts are selected by slots instead of ids, from the MoE cache if cached (see llama_moe_cache::build_lookup)
    ggml_tensor * build_lora_mm_id(
              ggml_tensor * w,   // ggml_tensor * as
              ggml_tensor * cur, // ggml_tensor * b
              ggml_tensor * ids,
              ggml_tensor * slots  = nullptr,
                     bool   cached = true) const;

    // rescale `cur` (the src1 of a matmul) by a power of two, computed from its maximum absolute
    // keep both individual values and Q8 activation block sums within F16 range
    llm_graph_amax_src1 build_amax_src1_f16(
              ggml_tensor * cur) const;

    ggml_tensor * build_norm(
             ggml_tensor * cur,
             ggml_tensor * mw,
             ggml_tensor * mb,
           llm_norm_type   type,
                     int   il) const;


    // compute Q, K, V projections with optional bias and reshape
    // supports both fused wqkv and separate wq/wk/wv paths
    llm_graph_qkv build_qkv(
        const llama_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_embd_head,
                  int64_t   n_head,
                  int64_t   n_head_kv,
                      int   il) const;

    // Set reshape to false to return contiguous projections before clamp/reshape.
    llm_graph_qkv build_qkv(
        const llama_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_embd_head_q,
                  int64_t   n_head_q,
                  int64_t   n_embd_head_k,
                  int64_t   n_head_k,
                  int64_t   n_embd_head_v,
                  int64_t   n_head_v,
                      int   il,
                     bool   reshape = true) const;

    ggml_tensor * build_ffn(
             ggml_tensor * cur,
             ggml_tensor * up,
             ggml_tensor * up_b,
             ggml_tensor * gate,
             ggml_tensor * gate_b,
             ggml_tensor * down,
             ggml_tensor * down_b,
             ggml_tensor * act_scales,
         llm_ffn_op_type   type_op,
       llm_ffn_gate_type   type_gate,
                     int   il) const;

    // build MoE FFN without bias tensors
    ggml_tensor * build_moe_ffn(
             ggml_tensor * cur,
             ggml_tensor * gate_inp,
             ggml_tensor * up_exps,
             ggml_tensor * gate_exps,
             ggml_tensor * down_exps,
             ggml_tensor * exp_probs_b,
                 int64_t   n_expert,
                 int64_t   n_expert_used,
         llm_ffn_op_type   type_op,
                    bool   norm_w,
                   float   w_scale,
            llama_expert_gating_func_type gating_op,
                     int   il,
             ggml_tensor * probs_in = nullptr,
             ggml_tensor * gate_up_exps = nullptr,
             ggml_tensor * selected_experts_in = nullptr,
             ggml_tensor * post_exp_norm = nullptr,
                   float   post_exp_norm_eps = 1e-5f,
             llm_moe_shexp_fuse * shf = nullptr) const;

    ggml_tensor * build_moe_ffn(
             ggml_tensor * cur,
             ggml_tensor * gate_inp,
             ggml_tensor * gate_inp_b,
             ggml_tensor * up_exps,
             ggml_tensor * up_exps_b,
             ggml_tensor * gate_exps,
             ggml_tensor * gate_exps_b,
             ggml_tensor * down_exps,
             ggml_tensor * down_exps_b,
             ggml_tensor * exp_probs_b,
                 int64_t   n_expert,
                 int64_t   n_expert_used,
         llm_ffn_op_type   type_op,
                    bool   norm_w,
                   float   w_scale,
            llama_expert_gating_func_type gating_op,
                     int   il,
             ggml_tensor * probs_in = nullptr,
             ggml_tensor * gate_up_exps = nullptr,
             ggml_tensor * gate_up_exps_b = nullptr,
             ggml_tensor * selected_experts_in = nullptr,
             ggml_tensor * post_exp_norm = nullptr,
                   float   post_exp_norm_eps = 1e-5f,
             llm_moe_shexp_fuse * shf = nullptr) const;

    // ml8-4 MoE FFN (MAD-223 G.7). Same routing/aggregation as build_moe_ffn,
    // but each expert mul_mat_id is replaced with apply_input_xform + ml8_mul_mat_id
    // so the routed-expert weights are the ml8 packed format with centroid LUT
    // and (optional) Kronecker rotation / AWQ scale applied to the input. Only
    // the SILU/SWIGLU path is implemented (what Qwen3.5/3.6 MoE uses); other
    // type_op values trip an assert. No biases, no per-expert scale, no merged
    // gate_up — all features irrelevant to the current ml8 calibrator output.
    ggml_tensor * build_moe_ffn_ml8(
             ggml_tensor * cur,
             ggml_tensor * gate_inp,
             ggml_tensor * up_exps,
             ggml_tensor * up_exps_centroids,
             ggml_tensor * up_exps_rotation_h_a,
             ggml_tensor * up_exps_awq_scale,
             ggml_tensor * gate_exps,
             ggml_tensor * gate_exps_centroids,
             ggml_tensor * gate_exps_rotation_h_a,
             ggml_tensor * gate_exps_awq_scale,
             ggml_tensor * down_exps,
             ggml_tensor * down_exps_centroids,
             ggml_tensor * down_exps_rotation_h_a,
             ggml_tensor * down_exps_awq_scale,
                 int64_t   n_expert,
                 int64_t   n_expert_used,
                    bool   norm_w,
                   float   w_scale,
            llama_expert_gating_func_type gating_op,
                     int   il,
             ggml_tensor * logits_pre = nullptr,
             llm_moe_shexp_fuse * shf = nullptr) const;

    //
    // inputs
    //

    // tok_scale: applied to token rows only
    ggml_tensor * build_inp_embd(ggml_tensor * tok_embd, float tok_scale = 1.0f) const;
    // pipeline stages without the embedding (first != 0): the previous
    // stage's hidden state arrives as the batch's embd input
    ggml_tensor * build_inp_hidden() const;

    // the state input of an MTP graph: rows of the h_nextn device buffer of ctx_state_src (see llama_set_ctx_state_src()),
    // or uploaded from ubatch.embd_state
    ggml_tensor * build_inp_embd_state(llm_graph_input_embd_h * inp, int64_t n_embd_state) const;

    ggml_tensor * build_inp_pos() const;

    // applies the RoPE of layer il, cur is returned as is if the layer has none
    ggml_tensor * build_rope(ggml_tensor * cur, ggml_tensor * pos, int il) const;

    // same, for the lightning indexer
    ggml_tensor * build_rope_indexer(ggml_tensor * cur, ggml_tensor * pos, int il) const;
    ggml_tensor * build_inp_attn_scale() const;
    // row_offset: see llm_graph_input_out_ids::row_offset. 0 (default) is
    // byte-identical to every existing caller.
    ggml_tensor * build_inp_out_ids(int64_t row_offset = 0) const;
    // Slice `cur` [n_embd, n_rows] to the last llm_graph_logit_row_cap rows
    // before the vocab mul_mat. Embeddings/nextn stay on the unsliced tensor.
    ggml_tensor * cap_lm_head_rows(ggml_tensor * cur) const;
    ggml_tensor * build_inp_mean() const;
    ggml_tensor * build_inp_cls() const;
    ggml_tensor * build_inp_moe_ids(int64_t n_used, int64_t n_rows) const;

    ggml_tensor * build_inp_cross_embd() const;
    ggml_tensor * build_inp_pos_bucket_enc() const;
    ggml_tensor * build_inp_pos_bucket_dec() const;
    ggml_tensor * build_pos_bias(ggml_tensor * pos_bucket, ggml_tensor * attn_rel_b) const;

    //
    // attention
    //

    ggml_tensor * build_attn_mha(
            ggml_tensor * q,       // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k,       // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v,       // [n_embd_head_v, n_head_v, n_tokens] (v_trans = false)
            ggml_tensor * kq_mask,
            ggml_tensor * kv_rows, // [n_kv, n_stream], k and v are shared by the streams
            ggml_tensor * bias,    // [n_bins, n_head_q, n_tokens] or [n_kv, n_tokens, n_head_kv, n_stream]
            ggml_tensor * bias_idxs,
            ggml_tensor * sinks,   // [n_head_q]
            ggml_tensor * v_mla,   // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                int64_t   n_kv_max,
                  float   kq_scale,
                    int   il,
            ggml_tensor * k_scale = nullptr,
            ggml_tensor * v_scale = nullptr) const;

    llm_graph_input_attn_no_cache * build_attn_inp_no_cache() const;

    ggml_tensor * build_attn(
            llm_graph_input_attn_no_cache * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_kv * build_attn_inp_kv() const;

    ggml_tensor * build_attn(
            llm_graph_input_attn_kv * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v] // TODO: remove
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_k  * build_attn_inp_k() const;

    ggml_tensor * build_attn(
            llm_graph_input_attn_k * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_k_dsa * build_attn_inp_k_dsa() const;

    llm_graph_input_attn_k_dsa_iswa * build_attn_inp_k_dsa_iswa() const;

    llm_graph_input_attn_kv_msa * build_attn_inp_kv_msa(bool msa_enabled) const;

    ggml_tensor * build_attn(
            llm_graph_input_attn_k_dsa * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
            ggml_tensor * top_k, // [n_indexer_top_k, n_tokens]
                  float   kq_scale,
                    int   il) const;

    // ggml_top_k_mask with top_k viewed in the row layout of kq_mask, see ggml.h
    ggml_tensor * build_fused_top_k_mask(
            ggml_tensor * kq_mask, // [n_kv, n_tokens/n_stream, 1, n_stream]
            ggml_tensor * top_k,   // [n_top, n_tokens]
                    int   il) const;

    // kq_mask with only the cells named by top_k left visible, for sparse attention
    ggml_tensor * build_top_k_mask(
            ggml_tensor * kq_mask, // [n_kv, n_tokens/n_stream, 1, n_stream]
            ggml_tensor * top_k,   // [n_top, n_tokens]
                    int   il) const;

    llm_graph_input_attn_kv_iswa * build_attn_inp_kv_iswa() const;

    llm_graph_input_dsv4 * build_inp_dsv4() const;
    // WP_SPINE_ROW_GROUPS (S3): group input for rows [0,k) (group 0) or [k,R) (group 1).
    // parent must be the whole-ubatch input built by build_inp_dsv4() for this graph.
    llm_graph_input_dsv4_rowgroup * build_inp_dsv4_rowgroup(const llm_graph_input_dsv4 * parent, int group, uint32_t k) const;

    // note: if k_cur or v_cur are not provided, they will not be stored in the memory
    ggml_tensor * build_attn(
            llm_graph_input_attn_kv_iswa * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens] optional
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens] optional
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_k_iswa * build_attn_inp_k_iswa() const;

    // note: if k_cur is not provided, it will not be stored in the memory
    // note: the K cache is used as V (MLA-style attention)
    ggml_tensor * build_attn(
            llm_graph_input_attn_k_iswa * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens] optional
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens] optional
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_cross * build_attn_inp_cross() const;

    ggml_tensor * build_attn(
            llm_graph_input_attn_cross * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            ggml_tensor * kq_b,
            ggml_tensor * sinks, // [n_head_q]
            ggml_tensor * v_mla, // [n_embd_head_v_mla, n_embd_head_v, n_head_v]
                  float   kq_scale,
                    int   il) const;

    //
    // recurrent
    //

    // TODO: move this implementation to llama_memory_recurrent.
    //       this is analogous to llama_kv_cache::cpy_k / cpy_v
    //       when moving, avoid passing `ggml_cgraph` - only pass `ggml_context`. would likely need to split the
    //         implementation in 2 separate methods. the goal is to avoid calling `ggml_build_forward_expand` in
    //         `llama_memory_recurrent`
    // note: same rules as the build_rs overload below (readers before the store, one call per state tensor per graph)
    ggml_tensor * build_rs(
            ggml_tensor * s,
            ggml_tensor * state_copy,
            ggml_tensor * state_copy_main,
                int32_t   state_size,
                int32_t   n_seqs,
               uint32_t   n_rs,
               uint32_t   rs_head,
               uint32_t   rs_size,
                int32_t   rs_zero,
            const llm_graph_get_rows_fn & get_state_rows = nullptr) const;

    llm_graph_input_rs * build_rs_inp() const;

    // the returned states can be a view of the cache, so callers must follow 2 rules:
    // - expand every reader of the returned tensor before the store into s (the rwkv token shift gets this only from the expand order)
    // - call it once per state tensor per graph: a second call would gather rows that the first already moved into [head, head + n_seqs)
    ggml_tensor * build_rs(
            llm_graph_input_rs * inp,
            ggml_tensor * s,
                int32_t   state_size,
                int32_t   n_seqs,
            const llm_graph_get_rows_fn & get_state_rows = nullptr) const;

    // LLAMA_GDN_REPLAY: gather the delta-net state rows through inp->s_copy_s (see llm_graph_input_rs)
    ggml_tensor * build_rs_gdn_state(
            llm_graph_input_rs * inp,
            ggml_tensor * s,
                int32_t   state_size,
                int32_t   n_seqs) const;

    // store the conv history of the ubatch cells, the last n_cols columns of conv_x {n_cols + n_seq_tokens, channels, n_seqs},
    // at byte offset offs of each row of s, and with n_rs_seq > 0 once per rollback slot of this ubatch
    void build_conv_state_store(
            llm_graph_input_rs * inp,
            ggml_tensor * s,
            ggml_tensor * conv_x,
                int64_t   n_cols,
                 size_t   offs) const;

    ggml_tensor * build_rwkv_token_shift_load(
        llm_graph_input_rs * inp,
        const llama_ubatch & ubatch,
                       int   il) const;

    ggml_tensor * build_rwkv_token_shift_store(
             ggml_tensor * token_shift,
      const llama_ubatch & ubatch,
                     int   il) const;
    //
    // hybrid
    //

    llm_graph_input_mem_hybrid * build_inp_mem_hybrid() const;
    llm_graph_input_mem_hybrid_k * build_inp_mem_hybrid_k() const;

    llm_graph_input_mem_hybrid_iswa * build_inp_mem_hybrid_iswa() const;

    // extent, extent_swa: the distance that the bias tables of the full and the SWA layers stop at
    llm_graph_input_mem_hybrid_iswa_rel * build_inp_mem_hybrid_iswa_rel(
            uint32_t extent,
            uint32_t extent_swa) const;

    ggml_tensor * build_attn(
            llm_graph_input_mem_hybrid_iswa_rel * inp,
            ggml_tensor * wo,
            ggml_tensor * wo_b,
            ggml_tensor * q_cur, // [n_embd_head_q, n_head_q, n_tokens]
            ggml_tensor * k_cur, // [n_embd_head_k, n_head_k, n_tokens]
            ggml_tensor * v_cur, // [n_embd_head_v, n_head_v, n_tokens]
            ggml_tensor * bias, // [n_bins, n_head_q, n_tokens] or [n_kv, n_tokens, n_head_kv, n_stream]
            ggml_tensor * sinks, // [n_head_q]
                  float   kq_scale,
                    int   il) const;

    //
    // pooling
    //

    void build_pooling(
            ggml_tensor * cls,
            ggml_tensor * cls_b,
            ggml_tensor * cls_out,
            ggml_tensor * cls_out_b,
            ggml_tensor * cls_norm) const;

    //
    // logits
    //

    void build_logits() const;

    //
    // sampling (backend sampling)
    //

    void build_sampling() const;

    // LLAMA_GPU_ARGMAX=1: per-output argmax of the logits, computed in the graph (see llama_get_argmax_ith)
    void build_argmax() const;

    // LLAMA_GPU_TOPK (default 21 = K+1 candidates, +8 mask slots; 0 disables): per-output top-Kc ids and their
    // exact logits, read back by llama-context so the sampler does not need the full row. Called from build_argmax.
    void build_topk() const;

    // write enabled layer inputs into layer_inp_dev at their batch rows
    void build_layer_inp_dev() const;

    // write the unmasked h_nextn rows into h_nextn_dev at their batch rows
    void build_h_nextn_dev() const;

    //
    // dense (out)
    //

    void build_dense_out(
            ggml_tensor * dense_2,
            ggml_tensor * dense_2_b,
            ggml_tensor * dense_3) const;
};

// TODO: better name
int32_t llama_relative_position_bucket(llama_pos x, llama_pos y, uint64_t n_buckets, bool bidirectional);
