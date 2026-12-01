#pragma once

#include "llama.h"

#include <cstdint>
#include <vector>

struct ggml_tensor;

#define LLAMA_MAX_SEQ 256

// Host-side state for stochastic DSpark draft chains (speculative sampling). Owned by the
// llama_context; the graph input reads it in set_input(). Filled by the speculative driver
// through llama_dspark_set_noise() right before each draft decode.
struct llama_dspark_sample_state {
    const float * noise = nullptr; // [n_blocks][block_len][n_vocab] Gumbel noise, nullptr = greedy chain
    int64_t       n_vocab   = 0;
    int64_t       n_blocks  = 0;
    int64_t       block_len = 0;
    std::vector<float> inv_t;      // [n_blocks] 1/T per block (1.0 for greedy blocks)
    std::vector<llama_seq_id> seq_ids; // [n_blocks] sequence each host block belongs to
    std::vector<float> zeros;      // scratch for the greedy / mismatch path
    std::vector<float> ones;
    bool          applied = false; // set by set_input(): the noise really was fed to the graph
    // Inkling rnn_hidden DSpark: per-sequence f_rnn tap mixes for the next block decode (llama_dspark_set_frnn)
    std::vector<float>        frnn;          // [n][frnn_n_embd]
    std::vector<llama_seq_id> frnn_seq_ids;  // [n]
    int64_t                   frnn_n_embd = 0;
    // DSPARK_DEV_PATH=1: the f_rnn rows live in a device ring [frnn_n_embd, cap] owned by the llama_context
    // (llama_dspark_frnn_ring_init). Injection graph: writes the raw mix of every batch row to ring slot
    // frnn_inj_idx[row] (one I64 per batch row). Draft graph: gathers ring slot frnn_ring_idx[block] (one I32 per block).
    // Slot cap-2 is never written (zeros), slot cap-1 is the dump slot for rows that are not kept.
    struct ggml_tensor *      frnn_ring = nullptr;
    std::vector<int64_t>      frnn_inj_idx;
    std::vector<int32_t>      frnn_ring_idx;
};

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;        // number of recurrent-state snapshots per seq for rollback
    bool     rs_replay;       // roll back by replaying kept tokens instead of keeping n_rs_seq snapshots
    uint32_t n_outputs_max;   // max outputs supported by the context
    uint32_t n_outputs_max_per_seq;
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    int32_t  nextn_layer_offset = 0;

    // Serialization encoding for recurrent state; see llama_context_params.
    ggml_type type_state = GGML_TYPE_F32;

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;

    bool embeddings;
    bool embeddings_nextn;        // also extract the hidden state before the final output norm
    bool embeddings_nextn_masked; // extract for only rows where batch.logits != 0
    // MAD-LAB logits-on-head: stop the graph after output_norm and never build
    // the LM head. Used by the dense-segment TAIL worker, which ships the normed
    // hidden state (n_embd) instead of logits (n_vocab) and lets the head do the
    // projection. Saves the tail an n_embd x n_vocab matmul AND the matching
    // device->host copy every ubatch. The graph builder must gate on this
    // *after* setting res->t_embd so llama_get_embeddings() still returns the
    // post-output_norm hidden state.
    bool no_output_head = false;
    // DSpark speculative sampling: build the draft Markov chain with Gumbel-max sampling
    // (graph input noise + 1/T) instead of argmax, and export the chosen tokens on the
    // nextn rows (column 1). Off by default: the graph is then byte-identical to before.
    bool dspark_sample = false;
    llama_dspark_sample_state * dspark_state = nullptr;
    // MAD-LAB system1-rows: opt-in sparse embedding outputs. See llama_context_params
    // ::embd_sparse_outputs in llama.h for the exact activation condition.
    bool embd_sparse_outputs = false;
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool auto_fa;
    bool fused_lid;          // MAD-LAB (D2): fused lightning indexer op; false -> non-fused fallback
    bool auto_flid;          // MAD-LAB (D2): probe the fused LID op in resolve_fused_ops()
    bool fused_dsv4_hc_pre;
    bool fused_dsv4_hc_comb;
    bool fused_dsv4_hc_post;
    bool auto_fhc;
    bool fused_top_k_mask;   // use fused top-k sparse attention mask
    bool auto_ftkm;
    bool fused_kv_rows;      // unified cache: attend to the cells of each sequence only (ggml_flash_attn_ext_rows)
    bool auto_fkvr;
    bool no_perf;
    bool op_offload;
    bool kv_unified;
    bool kv_quantized;       // quantized K or V cache: the cache may rotate Q/K/V and the attention output
    bool pipeline_parallel;
    bool training;           // set by llama_opt_init()
    bool moe_random_routing; // benchmark only: random expert ids in the MoE GEMMs

    size_t moe_cache_size;
    float  moe_cache_cpu_share;

    std::vector<bool> embeddings_layer_inp; // [n_layer()] extract input embeddings for layer
    // [n_layer()] EXTERNALLY SUPPLIED layer inputs. Same host buffer as above, but the
    // rows are written in by the caller instead of being extracted from this context's
    // graph. Deliberately a separate vector: embeddings_layer_inp also makes
    // llm_graph_result::set_outputs mark t_layer_inp[il] a graph output and assert it is
    // non-null, which a process whose band does not contain `il` can never satisfy.
    // These layers are skipped by extract_layer_inputs() and by the output reorder --
    // wire data already arrives in batch order.
    std::vector<bool> embeddings_layer_inp_external;
    bool embeddings_layer_inp_dev; // write enabled layer inputs to a device buffer instead of host
    bool embeddings_nextn_dev;     // write the unmasked h_nextn rows to a device buffer instead of host, see llama_set_embeddings_nextn_dev()

    enum llama_context_type ctx_type;
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;

    llama_context * ctx_other;

    // model loaded with split-mode tensor (tensor parallelism): outputs such as the logits are split per device
    bool tensor_split = false;
    // context whose h_nextn device buffer holds the state rows of a batch, see llama_set_ctx_state_src()
    llama_context * ctx_state_src;
};
