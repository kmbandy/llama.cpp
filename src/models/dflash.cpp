#include "models.h"

#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-ext.h"
#include "ggml-ml8.h"

#include <atomic>
#include <cinttypes>
#include <cstdlib>
#include <unordered_set>

// MAD-LAB (WP_DFLASH_BORROW_META, dflash-borrow-meta-0912.txt): when the target
// is Meta-split (-sm tensor) and the draft borrows one of its tensors through
// ctx_other, the borrowed tensor is pre-allocated in the target's Meta buffer,
// which the draft's own ggml_backend_sched does not own -- it aborts at
// ggml_backend_sched_backend_id_from_cur()'s "pre-allocated tensor ... that
// cannot run the operation" GGML_ABORT (ggml-backend.cpp:~1243, see the comment
// on model_other->tok_embd usage a few lines below for the full story).
//
// For a MIRRORED tensor this has a zero-copy fix: every device in the split
// already holds the complete tensor, so if the draft's own device is one of
// them, the draft can reference that device's per-device "simple" clone
// directly instead of the meta wrapper -- no cross-device traffic, no extra
// VRAM, and ggml_backend_sched schedules it exactly like any other
// pre-allocated weight on the draft's own backend.
//
// This is NOT valid for a tensor split along a real axis (AXIS_0..3): each
// device's simple clone there is only that device's SHARD of the tensor, and
// using a shard where the graph expects the full tensor would silently
// compute over a subset of rows (e.g. `output.weight` under split-mode tensor
// is split AXIS_1 -- the vocab dimension -- for every non-DSV4 arch; see the
// `pattern_output_weight` branch of llama_meta_device_get_split_state() in
// llama-model.cpp). This helper is therefore only ever called on
// token_embd.weight, which the same split-state function never gives an
// explicit pattern to and which therefore always falls to the MIRRORED
// catch-all -- regardless of arch, including DSV4.
//
// Gated behind WP_DFLASH_BORROW_META=1 (default: off, i.e. current behavior --
// go through the meta wrapper / abort as before) until this has been validated
// against a live -sm tensor run; see the launch args in
// dflash-borrow-meta-0912.txt.
static ggml_tensor * wp_dflash_borrow_meta_mirrored(
        const ggml_tensor * mirrored_tensor, const ggml_tensor * draft_owned_tensor) {
    if (mirrored_tensor == nullptr || draft_owned_tensor == nullptr) {
        return nullptr;
    }
    if (mirrored_tensor->buffer == nullptr || !ggml_backend_buffer_is_meta(mirrored_tensor->buffer)) {
        return nullptr; // target isn't Meta-split; nothing to borrow around
    }
    if (draft_owned_tensor->buffer == nullptr) {
        return nullptr; // draft model not loaded yet (shouldn't happen at graph-build time)
    }
    const char * gate = std::getenv("WP_DFLASH_BORROW_META");
    if (gate == nullptr || std::strcmp(gate, "1") != 0) {
        return nullptr;
    }
    ggml_backend_dev_t draft_dev = ggml_backend_buft_get_device(
            ggml_backend_buffer_get_type(draft_owned_tensor->buffer));
    if (draft_dev == nullptr) {
        return nullptr;
    }
    const int idx = ggml_backend_meta_find_device_index_for_tensor(mirrored_tensor, draft_dev);
    if (idx < 0) {
        // Draft's device isn't one of the target's split devices at all (e.g.
        // --device-draft names a GPU the target doesn't span) -- fall back to
        // the meta wrapper / existing behavior rather than silently no-op'ing.
        return nullptr;
    }
    ggml_tensor * simple = ggml_backend_meta_get_simple_tensor(mirrored_tensor, (size_t) idx);
    if (simple == nullptr) {
        // Not materialized yet (e.g. first-ever graph build before the target's
        // own reserve/alloc pass has run) -- fall back rather than crash.
        return nullptr;
    }
    return simple;
}

void llama_model_dflash::load_arch_hparams(llama_model_loader & ml) {

    ml.get_key(LLM_KV_EMBEDDING_SCALE, hparams.f_embedding_scale, false);
    ml.get_key(LLM_KV_ATTENTION_SCALE, hparams.f_attention_scale, false);
    ml.get_key(LLM_KV_ATTENTION_VALUE_SCALE, hparams.f_attn_value_scale, false);

    hparams.llm_ffn_op = LLM_FFN_SILU;
    std::string hidden_act;
    if (ml.get_key(LLM_KV_HIDDEN_ACT, hidden_act, false)) {
        if (hidden_act == "gelu" || hidden_act == "gelu_pytorch_tanh") {
            hparams.llm_ffn_op = LLM_FFN_GELU;
        } else if (hidden_act != "silu") {
            throw std::runtime_error("unsupported DFlash hidden activation: " + hidden_act);
        }
    }

    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_LOGIT_SCALE,                 hparams.f_logit_scale, false);
    hparams.f_final_logit_softcapping = 0.0f;
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     hparams.f_final_logit_softcapping, false);

    // drafts for M-RoPE targets carry degenerate sections [n_rot/2, 0, 0, 0]
    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 4, false);

    ml.get_key(LLM_KV_DFLASH_BLOCK_SIZE,       hparams.dflash_block_size,       false);
    ml.get_key(LLM_KV_DFLASH_CONV_KERNEL_SIZE, hparams.dflash_conv_kernel_size, false);
    ml.get_key(LLM_KV_DFLASH_CONV_GROUP_SIZE,  hparams.dflash_conv_group_size,  false);
    ml.get_key(LLM_KV_DFLASH_SELECTOR_RANK,    hparams.dflash_selector_rank,    false);
    ml.get_key(LLM_KV_DFLASH_SELECTOR_TOP_K,   hparams.dflash_selector_top_k,   false);
    const bool has_lilicorr = ml.get_key(LLM_KV_LILICORR_HIDDEN_SIZE, hparams.lilicorr_hidden_size, false);
    ml.get_key(LLM_KV_LILICORR_CANDIDATE_TOPK, hparams.lilicorr_candidate_topk, has_lilicorr);
    ml.get_key(LLM_KV_LILICORR_NUM_HEADS,      hparams.lilicorr_num_heads,      has_lilicorr);
    ml.get_key(LLM_KV_LILICORR_NUM_LAYERS,     hparams.lilicorr_layers,         has_lilicorr);
    ml.get_key(LLM_KV_LILICORR_VECTOR_EPS,     hparams.lilicorr_vector_eps,     has_lilicorr);
    ml.get_key(LLM_KV_LILICORR_LOGIT_SCALE,    hparams.lilicorr_logit_scale,    has_lilicorr);
    if (has_lilicorr && (hparams.dflash_block_size < 2 || hparams.lilicorr_hidden_size == 0 ||
            hparams.lilicorr_num_heads == 0 || hparams.lilicorr_hidden_size % hparams.lilicorr_num_heads ||
            hparams.lilicorr_candidate_topk == 0 || hparams.lilicorr_layers == 0 ||
            hparams.dflash_selector_top_k > 0 ||
            (uint64_t) hparams.lilicorr_candidate_topk * (hparams.lilicorr_candidate_topk + 1) > hparams.n_embd)) {
        throw std::runtime_error("invalid LiLiCorr DFlash metadata");
    }

    if (!ml.get_arr(LLM_KV_TARGET_LAYERS, target_layer_ids, false)) {
        throw std::runtime_error("DFlash model requires 'target_layers' in GGUF metadata");
    }

    ml.get_key(LLM_KV_DFLASH_HC_MULT, dflash_hc_mult, false);
    if (dflash_hc_mult == 0) {
        throw std::runtime_error("DFlash model has invalid 'dflash.hc_mult' metadata");
    }
    ml.get_key(LLM_KV_BLOCK_SIZE, dflash_block_size, false);

    hparams.n_embd_inp_enc_impl = (uint32_t) target_layer_ids.size() * dflash_hc_mult * hparams.n_embd;

    std::string layers;
    const char * sep = "";
    for (const auto id : target_layer_ids) {
        layers += sep;
        layers += std::to_string(id);
        sep = ", ";
    }
    LLAMA_LOG_INFO("%s: DFlash extract_layers = [%s]\n", __func__, layers.c_str());
    LLAMA_LOG_INFO("%s: DFlash hc_mult = %u\n", __func__, dflash_hc_mult);

    // DeepSeek-V4 DSpark backbone: stages are full DSV4 blocks, uniform sliding window (the draft KV ring)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT, hparams.dsv4_hc_mult, false);
    if (hparams.dsv4_hc_mult > 0) {
        ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,                hparams.n_lora_q);
        ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,             hparams.n_swa);
        ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,    hparams.n_ff_exp_arr, hparams.n_layer_all);
        ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,                  hparams.n_expert_shared);
        ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,                 hparams.expert_weights_scale);
        ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,                  hparams.expert_weights_norm);
        ml.get_key(LLM_KV_EXPERT_GATING_FUNC,                   hparams.expert_gating_func);
        ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_EXP,              hparams.swiglu_clamp_exp, hparams.n_layer_all);
        if (!ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_SHEXP,       hparams.swiglu_clamp_shexp, hparams.n_layer_all, 0)) {
            hparams.swiglu_clamp_shexp = hparams.swiglu_clamp_exp;
        }
        ml.get_key(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,         hparams.dsv4_o_group_count);
        ml.get_key(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,           hparams.dsv4_o_lora_rank);
        ml.get_key(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, hparams.dsv4_hc_sinkhorn_iters);
        ml.get_key(LLM_KV_HYPER_CONNECTION_EPSILON,             hparams.dsv4_hc_eps);
        ml.get_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS,            hparams.dsv4_compress_ratios, false);
        ml.get_key(LLM_KV_HYPER_CONNECTION_SINGLE_PASS,         hparams.dsv4_hc_single_pass, false);

        GGML_ASSERT(hparams.dsv4_o_group_count > 0); // avoid div by zero

        if (hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS) {
            throw std::runtime_error("DSpark DSV4 draft expects sqrtsoftplus MoE scoring");
        }
        for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
            if (hparams.dsv4_compress_ratios[il] != 0) {
                throw std::runtime_error("DSpark DSV4 draft expects uncompressed attention on all stages");
            }
        }

        GGML_ASSERT(hparams.n_swa > 0);
        if (hparams.dsv4_hc_single_pass) {
            // DeepSeek-V4.1 DSpark: block queries see the main-KV ring plus the block via the mask row of the
            // first query, so that row's SWA window must reach window_size positions before the anchor
            hparams.n_swa += 1;
        }
        hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
        hparams.set_swa_pattern(0);
        for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
            hparams.is_swa_impl[il] = true;
        }
        hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
        hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;

        type = LLM_TYPE_UNKNOWN;
        return;
    }

    // Mistral Large 4 DSpark: dense MLA stages, one sliding window, plain YaRN
    if (ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK, hparams.n_lora_kv, false)) {
        ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   hparams.n_embd_head_k_mla_impl);
        ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, hparams.n_embd_head_v_mla_impl);
        ml.get_key(LLM_KV_ROPE_SCALING_YARN_LOG_MUL,  hparams.rope_yarn_log_mul, false);
        ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,   hparams.n_swa);

        if (hparams.n_swa == 0) {
            throw std::runtime_error("DSpark Mistral Large 4 draft expects a sliding window");
        }
        if (hparams.n_embd_head_k_full != hparams.n_lora_kv + hparams.n_rot()) {
            throw std::runtime_error("DSpark Mistral Large 4 draft expects key_length == kv_lora_rank + rope dim");
        }

        // same as DSV4.1 DSpark: block uses the window of the anchor
        hparams.n_swa += 1;
        hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
        hparams.set_swa_pattern(0);
        for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
            hparams.is_swa_impl[il] = true;
        }
        hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
        hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;

        type = LLM_TYPE_UNKNOWN;
        return;
    }

    // optional interleaved sliding-window attention with per-layer pattern array.
    // DFlash has a single rope, so the SWA rope == main rope.
    if (ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa, false) && hparams.n_swa > 0) {
        hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
        ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);
        hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
        hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;
    } else {
        // Some DFlash exports omit the sliding-window key even though the drafter was
        // trained with SWA. That loads cleanly and silently drafts with full attention,
        // which only shows up as a lower acceptance rate -- so say so out loud.
        LLAMA_LOG_WARN("%s: DFlash export declares no sliding window; the drafter will use "
                       "FULL attention. If this speculator was trained with SWA, acceptance "
                       "will be degraded.\n", __func__);
    }

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_dflash::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_embd_inp = hparams.n_embd_inp_enc();

    // reduced draft vocab (optional): d2t maps draft rows to target token ids
    int64_t n_vocab_draft = n_vocab;
    const struct ggml_tensor * d2t_meta = ml->get_tensor_meta("d2t");
    if (d2t_meta) {
        n_vocab_draft = d2t_meta->ne[0];
        d2t = create_tensor(tn(LLM_TENSOR_D2T), { n_vocab_draft }, 0);
        LLAMA_LOG_INFO("%s: DFlash using d2t mapping (draft_vocab_size = %lld)\n", __func__, (long long) n_vocab_draft);
    } else {
        d2t = nullptr;
        LLAMA_LOG_INFO("%s: DFlash without d2t (draft_vocab_size = %lld)\n", __func__, (long long) n_vocab_draft);
    }

    // DSpark = DFlash + a semi-autoregressive Markov head and Confidence head
    const struct ggml_tensor * markov_meta = ml->get_tensor_meta("markov_w1.weight");
    if (markov_meta) {
        const int64_t dspark_markov_rank = markov_meta->ne[0];

        dspark_markov_w1   = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W1, "weight"), { dspark_markov_rank, n_vocab }, 0);
        dspark_markov_w2   = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W2, "weight"), { dspark_markov_rank, n_vocab_draft }, 0);
        dspark_markov_w2_s = create_tensor(tn(LLM_TENSOR_DSPARK_MARKOV_W2, "scale"),  { 1 }, TENSOR_NOT_REQUIRED);

        dspark_conf_proj   = create_tensor(tn(LLM_TENSOR_DSPARK_CONF_PROJ, "weight"), { n_embd + dspark_markov_rank, 1 }, TENSOR_NOT_REQUIRED);
        dspark_conf_proj_b = create_tensor(tn(LLM_TENSOR_DSPARK_CONF_PROJ, "bias"),   { 1 },             TENSOR_NOT_REQUIRED);

        dspark_joint_proj   = create_tensor(tn(LLM_TENSOR_DSPARK_JOINT_PROJ, "weight"), { n_embd + 2*dspark_markov_rank, 3*dspark_markov_rank }, TENSOR_NOT_REQUIRED);
        dspark_joint_proj_b = create_tensor(tn(LLM_TENSOR_DSPARK_JOINT_PROJ, "bias"),   { 3*dspark_markov_rank }, dspark_joint_proj ? 0 : TENSOR_NOT_REQUIRED);

        LLAMA_LOG_INFO("%s: DFlash with DSpark markov head (rank = %lld)\n", __func__, (long long) dspark_markov_rank);
    }

    const struct ggml_tensor * selector_meta = ml->get_tensor_meta("selector_hidden.weight");
    const bool conv_meta = hparams.dflash_conv_kernel_size > 0 && hparams.dflash_conv_group_size > 0;
    if (conv_meta && n_embd % hparams.dflash_conv_group_size != 0) {
        throw std::runtime_error("DFlash hidden size must be divisible by conv_group_size");
    }
    if (selector_meta) {
        const int64_t rank = hparams.dflash_selector_rank;
        if (rank <= 0 || hparams.dflash_block_size <= 0 || hparams.dflash_selector_top_k <= 0 ||
                hparams.dflash_conv_kernel_size <= 0 || hparams.dflash_conv_group_size <= 0) {
            throw std::runtime_error("DFlash2 model is missing conv/selector metadata");
        }
        if (n_embd % hparams.dflash_conv_group_size != 0) {
            throw std::runtime_error("DFlash2 hidden size must be divisible by conv_group_size");
        }
        if (n_embd < hparams.dflash_selector_top_k * (hparams.dflash_selector_top_k + 1)) {
            throw std::runtime_error("DFlash2 hidden size is too small for the selector lattice");
        }

        dflash_selector_prev   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_PREV,   "weight"), { rank, n_vocab }, 0);
        dflash_selector_next   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_NEXT,   "weight"), { rank, n_vocab }, 0);
        dflash_selector_hidden = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_HIDDEN, "weight"), { n_embd, rank }, 0);

        LLAMA_LOG_INFO("%s: DFlash2 conv kernel = %u, group = %u, selector rank = %u, top-k = %u\n", __func__,
                hparams.dflash_conv_kernel_size, hparams.dflash_conv_group_size,
                hparams.dflash_selector_rank, hparams.dflash_selector_top_k);
    }

    if (hparams.lilicorr_layers > 0) {
        const int64_t hidden = hparams.lilicorr_hidden_size;
        const int64_t top_k  = hparams.lilicorr_candidate_topk;
        const int64_t heads  = hparams.lilicorr_num_heads;
        uint32_t factor = 0, mlp = 0;
        ml->get_key(LLM_KV_LILICORR_FACTOR_DIM, factor);
        ml->get_key(LLM_KV_LILICORR_MLP_HIDDEN_SIZE, mlp);
        const int64_t slots = hparams.dflash_block_size - 1;
        const int feature_bid = n_layer_all + hparams.lilicorr_layers;
        if (factor == 0 || mlp == 0 || hparams.lilicorr_layers > layers.size()) {
            throw std::runtime_error("invalid LiLiCorr head dimensions");
        }
        if (hidden != n_embd) {
            lilicorr_token_proj         = create_tensor(tn(LLM_TENSOR_LILICORR_TOKEN_PROJ, "weight"), { n_embd, hidden }, 0);
            lilicorr_token_proj_b       = create_tensor(tn(LLM_TENSOR_LILICORR_TOKEN_PROJ, "bias"),   { hidden },         0);
            lilicorr_token_proj_s       = create_tensor(tn(LLM_TENSOR_LILICORR_TOKEN_PROJ, "scale"),  { 1 }, TENSOR_NOT_REQUIRED);
        }
        lilicorr_pass_hidden_proj       = create_tensor(tn(LLM_TENSOR_LILICORR_PASS_HIDDEN_PROJ, "weight"), { hparams.n_embd, hidden }, 0);
        lilicorr_pass_hidden_proj_b     = create_tensor(tn(LLM_TENSOR_LILICORR_PASS_HIDDEN_PROJ, "bias"),   { hidden },                 0);
        lilicorr_pass_hidden_proj_s     = create_tensor(tn(LLM_TENSOR_LILICORR_PASS_HIDDEN_PROJ, "scale"),  { 1 }, TENSOR_NOT_REQUIRED);
        lilicorr_feature_norm           = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", feature_bid), { 5 }, 0);
        lilicorr_feature_norm_b         = create_tensor(tn(LLM_TENSOR_FFN_NORM, "bias", feature_bid),   { 5 }, 0);
        lilicorr_feature_mlp_1          = create_tensor(tn(LLM_TENSOR_FFN_UP, "weight", feature_bid), { 5, hidden }, 0);
        lilicorr_feature_mlp_1_b        = create_tensor(tn(LLM_TENSOR_FFN_UP, "bias", feature_bid),   { hidden },    0);
        lilicorr_feature_mlp_3          = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", feature_bid), { hidden, hidden }, 0);
        lilicorr_feature_mlp_3_b        = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "bias", feature_bid),   { hidden },         0);
        lilicorr_slot_embedding         = create_tensor(tn(LLM_TENSOR_LILICORR_SLOT_EMBD, "weight"), { hidden, slots }, 0);
        lilicorr_rank_embedding         = create_tensor(tn(LLM_TENSOR_LILICORR_RANK_EMBD, "weight"), { hidden, top_k }, 0);
        lilicorr_attention_bias         = create_tensor(tn(LLM_TENSOR_LILICORR_ATTN_BIAS, "bias"), { slots * top_k, slots * top_k, heads }, 0);
        lilicorr_context_proj           = create_tensor(tn(LLM_TENSOR_LILICORR_CONTEXT_PROJ, "weight"), { n_embd, hidden }, 0);
        lilicorr_context_proj_b         = create_tensor(tn(LLM_TENSOR_LILICORR_CONTEXT_PROJ, "bias"),   { hidden },         0);
        lilicorr_context_proj_s         = create_tensor(tn(LLM_TENSOR_LILICORR_CONTEXT_PROJ, "scale"),  { 1 }, TENSOR_NOT_REQUIRED);
        for (uint32_t i = 0; i < hparams.lilicorr_layers; ++i) {
            const int bid = n_layer_all + i;
            layers[i].lilicorr_attn_norm       = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", bid), { hidden }, 0);
            layers[i].lilicorr_mlp_norm        = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", bid), { hidden },  0);
            layers[i].lilicorr_attn_in_proj    = create_tensor(tn(LLM_TENSOR_LILICORR_ATTN_IN_PROJ, "weight", i), { hidden, 3 * hidden }, 0);
            layers[i].lilicorr_attn_in_proj_b  = create_tensor(tn(LLM_TENSOR_LILICORR_ATTN_IN_PROJ, "bias", i), { 3 * hidden },           0);
            layers[i].lilicorr_attn_out_proj   = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", bid), { hidden, hidden }, 0);
            layers[i].lilicorr_attn_out_proj_b = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "bias", bid), { hidden },           0);
            layers[i].lilicorr_attn_out_proj_s = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "scale", bid), { 1 }, TENSOR_NOT_REQUIRED);
            layers[i].lilicorr_mlp_0           = create_tensor(tn(LLM_TENSOR_FFN_UP, "weight", bid), { hidden, mlp }, 0);
            layers[i].lilicorr_mlp_0_b         = create_tensor(tn(LLM_TENSOR_FFN_UP, "bias", bid), { mlp },           0);
            layers[i].lilicorr_mlp_0_s         = create_tensor(tn(LLM_TENSOR_FFN_UP, "scale", bid), { 1 }, TENSOR_NOT_REQUIRED);
            layers[i].lilicorr_mlp_2           = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", bid), { mlp, hidden }, 0);
            layers[i].lilicorr_mlp_2_b         = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "bias", bid), { hidden },        0);
            layers[i].lilicorr_mlp_2_s         = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "scale", bid), { 1 }, TENSOR_NOT_REQUIRED);
        }
        lilicorr_output_norm            = create_tensor(tn(LLM_TENSOR_LILICORR_OUTPUT_NORM, "weight"), { hidden }, 0);
        lilicorr_anchor_norm            = create_tensor(tn(LLM_TENSOR_LILICORR_ANCHOR_NORM, "weight"), { hidden }, 0);
        lilicorr_factor_input_proj      = create_tensor(tn(LLM_TENSOR_LILICORR_FACTOR_INPUT_PROJ, "weight"), { 3 * hidden, hidden }, 0);
        lilicorr_factor_input_proj_b    = create_tensor(tn(LLM_TENSOR_LILICORR_FACTOR_INPUT_PROJ, "bias"), { hidden },               0);
        lilicorr_out_head               = create_tensor(tn(LLM_TENSOR_LILICORR_OUT_HEAD, "weight"), { hidden, factor }, 0);
        lilicorr_out_head_b             = create_tensor(tn(LLM_TENSOR_LILICORR_OUT_HEAD, "bias"), { factor },           0);
        lilicorr_in_head                = create_tensor(tn(LLM_TENSOR_LILICORR_IN_HEAD, "weight"), { hidden, factor }, 0);
        lilicorr_in_head_b              = create_tensor(tn(LLM_TENSOR_LILICORR_IN_HEAD, "bias"), { factor },           0);
        lilicorr_anchor_out_head        = create_tensor(tn(LLM_TENSOR_LILICORR_ANCHOR_OUT_HEAD, "weight"), { hidden, factor }, 0);
        lilicorr_anchor_out_head_b      = create_tensor(tn(LLM_TENSOR_LILICORR_ANCHOR_OUT_HEAD, "bias"), { factor },           0);
    }

    fc              = create_tensor(tn(LLM_TENSOR_FC,              "weight"), { n_embd_inp, n_embd }, 0);
    fc_s            = create_tensor(tn(LLM_TENSOR_FC,              "scale"),  { 1 }, TENSOR_NOT_REQUIRED);
    fc_in_s         = create_tensor(tn(LLM_TENSOR_FC,              "input_scale"), { 1 }, TENSOR_NOT_REQUIRED);
    output_norm_enc = create_tensor(tn(LLM_TENSOR_ENC_OUTPUT_NORM, "weight"), { n_embd }, 0); // encoder hidden_norm (after fc)
    output_norm     = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,    "weight"), { n_embd }, 0); // decoder final norm

    // optional: reduced-vocab drafts ship their own lm head, full-vocab drafts can share the target's via ctx_other
    // a draft with its own embeddings + head references no target tensors and can run on devices the target does not use (e.g. -devd with a tensor-split target)
    output   = create_tensor(tn(LLM_TENSOR_OUTPUT,     "weight"), { n_embd, n_vocab_draft }, TENSOR_NOT_REQUIRED);

    if (hparams.n_lora_kv > 0) {
        const int64_t kv_lora_rank      = hparams.n_lora_kv;
        const int64_t n_embd_head_k_mla = hparams.n_embd_head_k_mla();
        const int64_t n_embd_head_v_mla = hparams.n_embd_head_v_mla();
        const int64_t n_embd_head_nope  = n_embd_head_k_mla - n_rot;

        dspark_mask_embd = create_tensor(tn(LLM_TENSOR_DSPARK_MASK_EMBD, "weight"), { n_embd, hparams.dflash_block_size - 1 }, 0);

        for (int i = 0; i < n_layer; ++i) {
            auto & layer = layers[i];

            layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), { n_embd }, 0);
            layer.wq             = create_tensor(tn(LLM_TENSOR_ATTN_Q,         "weight", i), { n_embd, n_head * n_embd_head_k_mla }, 0);
            layer.wkv_a_mqa      = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_MQA,  "weight", i), { n_embd, kv_lora_rank + n_rot }, 0);
            layer.attn_kv_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_NORM, "weight", i), { kv_lora_rank }, 0);
            layer.wk_b           = create_tensor(tn(LLM_TENSOR_ATTN_K_B,       "weight", i), { n_embd_head_nope, kv_lora_rank, n_head }, 0);
            layer.wv_b           = create_tensor(tn(LLM_TENSOR_ATTN_V_B,       "weight", i), { kv_lora_rank, n_embd_head_v_mla, n_head }, 0);
            layer.wo             = create_tensor(tn(LLM_TENSOR_ATTN_OUT,       "weight", i), { n_head * n_embd_head_v_mla, n_embd }, 0);

            layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), { n_embd }, 0);
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), { n_embd, n_ff }, 0);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), { n_ff, n_embd }, 0);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), { n_embd, n_ff }, 0);
        }
        return;
    }

    if (hparams.dsv4_hc_mult > 0) {
        const int64_t q_lora_rank     = hparams.n_lora_q;
        const int64_t n_ff_exp        = hparams.n_ff_exp();
        const int64_t n_expert_shared = hparams.n_expert_shared;
        const int64_t n_embd_head     = hparams.n_embd_head_k();
        const int64_t o_groups        = hparams.dsv4_o_group_count;
        const int64_t o_lora_rank     = hparams.dsv4_o_lora_rank;
        const int64_t hc_mult         = hparams.dsv4_hc_mult;
        const int64_t hc_dim          = hc_mult * n_embd;
        const int64_t hc_mix_dim      = (2 + hc_mult) * hc_mult;

        // single-pass mHC: collapse with the last FFN pre-mix, no hc_head
        if (!hparams.dsv4_hc_single_pass) {
            hc_head_fn    = create_tensor(tn(LLM_TENSOR_HC_HEAD_FN,    "weight"), {hc_dim, hc_mult}, 0);
            hc_head_base  = create_tensor(tn(LLM_TENSOR_HC_HEAD_BASE,  "weight"), {hc_mult}, 0);
            hc_head_scale = create_tensor(tn(LLM_TENSOR_HC_HEAD_SCALE, "weight"), {1}, 0);
        }

        for (int i = 0; i < n_layer; ++i) {
            auto & layer = layers[i];

            layer.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, 0);
            layer.attn_sinks    = create_tensor(tn(LLM_TENSOR_ATTN_SINKS,    "weight", i), {n_head}, 0);
            layer.wq_a          = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,      "weight", i), {n_embd, q_lora_rank}, 0);
            layer.attn_q_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM, "weight", i), {q_lora_rank}, 0);
            layer.wq_b          = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,      "weight", i), {q_lora_rank, n_head * n_embd_head}, 0);
            layer.wkv           = create_tensor(tn(LLM_TENSOR_ATTN_KV,       "weight", i), {n_embd, n_embd_head}, 0);
            layer.attn_kv_norm  = create_tensor(tn(LLM_TENSOR_ATTN_KV_NORM,  "weight", i), {n_embd_head}, 0);
            layer.wo_a          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_A,    "weight", i), {n_head * n_embd_head / o_groups, o_lora_rank, o_groups}, TENSOR_ALLOW_RESHAPE);
            layer.wo_b          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_B,    "weight", i), {o_groups * o_lora_rank, n_embd}, 0);

            layer.hc_attn_fn    = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN,    "weight", i), {hc_dim, hc_mix_dim}, 0);
            layer.hc_attn_base  = create_tensor(tn(LLM_TENSOR_HC_ATTN_BASE,  "weight", i), {hc_mix_dim}, 0);
            layer.hc_attn_scale = create_tensor(tn(LLM_TENSOR_HC_ATTN_SCALE, "weight", i), {3}, 0);
            layer.hc_ffn_fn     = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,     "weight", i), {hc_dim, hc_mix_dim}, 0);
            layer.hc_ffn_base   = create_tensor(tn(LLM_TENSOR_HC_FFN_BASE,   "weight", i), {hc_mix_dim}, 0);
            layer.hc_ffn_scale  = create_tensor(tn(LLM_TENSOR_HC_FFN_SCALE,  "weight", i), {3}, 0);

            layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, n_expert}, 0);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_expert}, 0);
            layer.ffn_norm        = create_tensor(tn(LLM_TENSOR_FFN_NORM,        "weight", i), {n_embd}, 0);

            layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd,   n_ff_exp, n_expert}, 0);
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp, n_embd,   n_expert}, 0);
            layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd,   n_ff_exp, n_expert}, 0);

            layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd,                     n_ff_exp * n_expert_shared}, 0);
            layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_exp * n_expert_shared, n_embd                    }, 0);
            layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd,                     n_ff_exp * n_expert_shared}, 0);
        }
        return;
    }

    // Optional per-aux-layer norm applied to each target-layer hidden slice BEFORE
    // the fc fusion. Present on the Laguna-generation DFlash export, absent on the
    // original (DS4) one, which normalises only after fc via output_norm_enc.
    // NOTE: deliberately AFTER upstream's dsv4 branch, which returns early -- the
    // DSV4 DSpark draft borrows tok_embd/output from the target via ctx_other and
    // must leave them null, and aux_norm_enc is Laguna-only.
    const int64_t n_aux = (int64_t) target_layer_ids.size();
    aux_norm_enc = create_tensor(tn(LLM_TENSOR_ENC_AUX_NORM, "weight"), { n_embd, n_aux }, TENSOR_NOT_REQUIRED);

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), { n_embd }, 0);

        layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), { n_embd, n_embd_head_k * n_head }, 0);
        layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), { n_embd, n_embd_k_gqa }, 0);
        layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), { n_embd, n_embd_v_gqa }, TENSOR_NOT_REQUIRED);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), { n_embd_head_k * n_head, n_embd }, 0);

        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), { n_embd_head_k }, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), { n_embd_head_k }, 0);

        // Optional softplus attention-output gate. Present when the drafter is built
        // from a gated decoder block (dflash.decoder_arch = "laguna"); absent on the
        // plain qwen3-style block. Width selects the layout exactly as in laguna.cpp
        // -- never guess between the two.
        const ggml_tensor * gate_meta = ml->get_tensor_meta(tn(LLM_TENSOR_ATTN_GATE, "weight", i).str().c_str());
        if (gate_meta != nullptr) {
            const int64_t n_gate_per_head = n_head;
            const int64_t n_gate_per_elem = n_embd_head_k * n_head;
            const int64_t n_gate_out      = gate_meta->ne[1];
            if (n_gate_out != n_gate_per_head && n_gate_out != n_gate_per_elem) {
                GGML_ABORT("DFlash: unexpected attention gate width %lld at layer %d "
                           "(expected %lld per-head or %lld per-element)",
                           (long long) n_gate_out, i, (long long) n_gate_per_head, (long long) n_gate_per_elem);
            }
            layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), { n_embd, n_gate_out }, 0);
        }

        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), { n_embd }, TENSOR_NOT_REQUIRED);
        layer.ffn_post_norm  = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM,  "weight", i), { n_embd }, TENSOR_NOT_REQUIRED);
        layer.out_scale      = create_tensor(tn(LLM_TENSOR_LAYER_OUT_SCALE, "weight", i), { 1 }, TENSOR_NOT_REQUIRED);
        layer.rope_freqs     = create_tensor(tn(LLM_TENSOR_ROPE_FREQS, "weight", i), { n_embd_head_k/2 }, TENSOR_NOT_REQUIRED | (i > 0 ? TENSOR_DUPLICATED : 0));

        // optional per-head attention sinks (e.g. Nemotron DSpark)
        layer.attn_sinks = create_tensor(tn(LLM_TENSOR_ATTN_SINKS, "weight", i), { n_head }, TENSOR_NOT_REQUIRED);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), { n_embd }, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), { n_embd, n_ff }, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), { n_ff, n_embd }, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), { n_embd, n_ff }, 0);

        if (conv_meta) {
            const int64_t kernel = hparams.dflash_conv_kernel_size;
            const int64_t groups = n_embd / hparams.dflash_conv_group_size;
            const int64_t projected = 2 * kernel * groups;
            layer.dflash_attn_conv_base = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
            layer.dflash_attn_conv_proj = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_PROJ, "weight", i), { n_embd, projected }, 0);
            layer.dflash_ffn_conv_base  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
            layer.dflash_ffn_conv_proj  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_PROJ,  "weight", i), { n_embd, projected }, 0);
        }
    }

    // ML8_4 / ML8_3 decoder weights (convert_fp8_rotated.py --format ml8_4 / ml8_3): register
    // their centroids / rotation sidecars so build_lora_mm routes them through the ml8 path.
    // Same sidecar layout and registration as qwen35's load_arch_tensors.
    auto register_ml8_weight = [&](ggml_tensor * weight, llm_tensor tensor_id, int il, int64_t k_dim) {
        if (weight == nullptr || !llama_ml8_is_idx_type(weight->type)) {
            return;
        }
        ml8_sidecars sc{};
        sc.centroids = create_tensor(tn(tensor_id, "centroids", il), { llama_ml8_centroid_ne0(weight->type), k_dim / 64 }, 0);
        sc.awq_scale = create_tensor(tn(tensor_id, "awq_scale", il), { k_dim }, TENSOR_NOT_REQUIRED);
        if (const auto * h_a = ml->get_tensor_meta(tn(tensor_id, "rotation_h_a", il).str().c_str())) {
            sc.rotation_h_a = create_tensor(tn(tensor_id, "rotation_h_a", il), { h_a->ne[0], h_a->ne[0] }, 0);
        }
        const std::string meta_name = tn(tensor_id, "rotation_meta", il).str();
        if (const auto * w = ml->get_weight(meta_name.c_str())) {
            create_tensor(tn(tensor_id, "rotation_meta", il), { 4 }, 0);
            // [a_dim, b_dim, in_features, kind_id], read raw: tensor data is not loaded yet
            int32_t meta[4];
            ml->files.at(w->idx)->seek(w->offs, SEEK_SET);
            ml->files.at(w->idx)->read_raw(meta, sizeof(meta));
            GGML_ASSERT((meta[3] == GGML_ML8_ROTATION_KIND_KRONECKER_ORTH_SYLVESTER) == (sc.rotation_h_a != nullptr) &&
                        "DFlash ml8: rotation_meta kind_id / rotation_h_a presence mismatch");
            sc.rotation_b_dim          = meta[1];
            sc.rotation_block_hadamard = meta[3] == GGML_ML8_ROTATION_KIND_BLOCK_HADAMARD;
        }
        ml8_reg.register_weight(weight, sc);
    };
    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];
        register_ml8_weight(layer.wq,       LLM_TENSOR_ATTN_Q,   i, n_embd);
        register_ml8_weight(layer.wk,       LLM_TENSOR_ATTN_K,   i, n_embd);
        register_ml8_weight(layer.wv,       LLM_TENSOR_ATTN_V,   i, n_embd);
        register_ml8_weight(layer.wo,       LLM_TENSOR_ATTN_OUT, i, n_embd_head_k * n_head);
        register_ml8_weight(layer.ffn_gate, LLM_TENSOR_FFN_GATE, i, n_embd);
        register_ml8_weight(layer.ffn_up,   LLM_TENSOR_FFN_UP,   i, n_embd);
        register_ml8_weight(layer.ffn_down, LLM_TENSOR_FFN_DOWN, i, n_ff);
    }
}

// MAD-LAB / upstream ggml-org#27310: the DFlash ENCODER BODY, factored out.
//
// `cur` is [n_embd_inp_enc, n_tokens] -- the raw target features, n_extract slices of
// n_embd concatenated along ne[0]. Returns the fused hidden [n_embd, n_tokens].
//
// Shared by the standalone encoder graph (graph<true>, still used by the DSpark impl's
// llama_encode() and by graph_dsv4's separate-encoder contract) and by the FUSED
// KV-injection branch of graph<false> (#27310). Sharing it is the point: the fused and
// the separate formulation are then the same op sequence by construction and cannot
// drift. Note the aux_norm_enc block is fork-only (Laguna heads); upstream's fused path
// is exactly the tail two ops, which is what this reduces to when aux_norm_enc is null.
static ggml_tensor * build_dflash_encode(llm_graph_context & g, const llama_model & model, ggml_tensor * cur) {
    const auto  & hparams  = g.hparams;
    ggml_context * ctx0    = g.ctx0;
    const int64_t  n_tokens = g.n_tokens;

    // Per-aux-layer norm, applied to each target-layer slice before fusion.
    // cur is [n_embd*n_aux, n_tokens] with each slice contiguous along ne[0], so
    // viewing it as [n_embd, n_aux, n_tokens] makes ggml_rms_norm (which reduces
    // over ne[0]) normalise every slice independently -- one op for all of them.
    // The weight is [n_embd, n_aux] and broadcasts over the token axis.
    if (model.aux_norm_enc) {
        const int64_t n_aux = model.aux_norm_enc->ne[1];

        GGML_ASSERT(cur->ne[0] == model.aux_norm_enc->ne[0] * n_aux);

        cur = ggml_reshape_3d(ctx0, cur, model.aux_norm_enc->ne[0], n_aux, n_tokens);
        cur = ggml_rms_norm(ctx0, cur, hparams.f_norm_rms_eps);
        cur = ggml_mul(ctx0, cur, model.aux_norm_enc);
        cur = ggml_reshape_2d(ctx0, cur, hparams.n_embd_inp_enc(), n_tokens);
        g.cb(cur, "aux_norm_out", -1);
    }

    cur = g.build_lora_mm(model.fc, cur, model.fc_s);
    g.cb(cur, "fc_out", -1);

    cur = g.build_norm(cur, model.output_norm_enc, NULL, LLM_NORM_RMS, -1);
    g.cb(cur, "enc_norm_out", -1);

    return cur;
}

template <>
ggml_tensor * llama_model_dflash::graph<true>::build_inp_embd_enc() const {
    const int64_t n_embd_inp = hparams.n_embd_inp_enc();
    auto inp_target = std::make_unique<llm_graph_input_embd>(n_embd_inp);

    inp_target->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_inp, n_tokens);
    ggml_set_input(inp_target->embd);

    ggml_tensor * cur = inp_target->embd;
    cb(cur, "inp_embd", -1);

    res->add_input(std::move(inp_target));

    return cur;
}

// DFlash Encoder: processes target model features through feature fusion layer
template <>
llama_model_dflash::graph<true>::graph(const llm_graph_params & params) : llm_graph_context(params) {
    ggml_tensor * cur = build_inp_embd_enc();

    cur = build_dflash_encode(*this, model, cur);

    ggml_set_output(cur);
    res->t_h_nextn = cur;
    if (cparams.embeddings_layer_inp[0]) {
        res->t_layer_inp[0] = cur;
    }

    ggml_build_forward_expand(gf, cur);
}

// target features of an injection batch: host embd rows, or rows of the target's layer input device buffer
static ggml_tensor * build_inp_target_features(llm_graph_context & g, llm_graph_input_embd & inp, int64_t n_embd_inp) {
    if (g.ubatch.embd_row) {
        GGML_ASSERT(g.layer_inp_src != nullptr && g.layer_inp_src->ne[0] == n_embd_inp);

        inp.embd_rows = ggml_new_tensor_1d(g.ctx0, GGML_TYPE_I32, g.n_tokens);
        ggml_set_input(inp.embd_rows);

        return ggml_get_rows(g.ctx0, g.layer_inp_src, inp.embd_rows);
    }

    inp.embd = ggml_new_tensor_2d(g.ctx0, GGML_TYPE_F32, n_embd_inp, g.n_tokens);
    ggml_set_input(inp.embd);

    return inp.embd;
}

// DSpark (DFlash + Markov & Confidence head): Markov bias on the draft logits, chained per block position
// MAD-LAB: pure-ggml core of the DSpark Markov/confidence head.
//
// Split out of build_dspark_markov_head() so it can also be built into a STANDALONE
// graph by llama_context::dspark_markov_head(). A sidecar draft whose target is
// Meta-split cannot compute the LM head in its own graph, so the driver projects the
// hidden state through the target context and then replays just this head here, with
// `base` supplied as a plain input instead of being produced upstream in the graph.
//
// Takes no llm_graph_context on purpose: `base` and `conf_inp` are parameters rather
// than res->t_logits / res->t_embd, and nothing is expanded into a graph -- the caller
// owns gf and decides what to build. Returns false if the ubatch carries more drafts
// per block than the head was trained for, OR if the ubatch's blocks are not all the
// same width (a torn block from ubatch splitting -- see the multi-sequence-safe note
// below), in which case the caller keeps `base` unbiased (the same early-out the
// in-graph path has always had).
// MAD-LAB / multi-sequence-safe: how many times a ragged (non-block-aligned) ubatch
// reached the DSpark Markov head and was skipped, across both the in-graph and the
// standalone (services-mode) call paths. Prevention (the draft context's hard
// n_ubatch >= n_seq*block_width check at construction, see common/speculative.cpp)
// should make this permanently zero for every real drafting decode; a nonzero value
// means that invariant was violated somewhere and the affected block's confidence was
// forced to 0 rather than served stale -- see llama_dspark_markov_ragged_skipped_inc()
// below and its counterpart read in common_speculative_print_stats().
static std::atomic<int64_t> g_dspark_markov_ragged_skipped{0};

// MAD-LAB / multi-sequence-safe: rate-limited diagnostic for the ragged path, added
// 2026-08-24 because the recount fix (dspark_count_seqs_with_tokens(), below) and its
// reserve-ubatch fallback did NOT bring a live --parallel 2 rig's counter to 0 (it read 4
// at the first stats print, same as before both fixes), so the exact call shape needs to
// be captured from the log on the next live cycle instead of guessed at from stats alone.
// Capped at 8 total lines across both increment sites so a pathological run can't flood
// the log; the counter itself (unrate-limited) is still exact.
//
// Grep for "DSPARK_RAGGED" to find these.
static std::atomic<int32_t> g_dspark_ragged_log_budget{8};

// site: "in-graph" (build_dspark_markov_head(), the path this rig's services_mode=0
//   config actually exercises) or "standalone" (llama_dspark_build_markov_graph()'s own
//   check, reached directly by the services-mode replay in src/llama-context.cpp /
//   common/speculative.cpp, which has no llama_ubatch to inspect -- ubatch_n_seqs_unq and
//   used_fallback are reported as -1 there, meaning "not applicable").
// n_tok / n_blocks: the exact values the divisibility check failed on.
// ubatch_n_tokens: g.ubatch.n_tokens, logged alongside n_tok (g.res->t_logits->ne[1]) so a
//   divergence between the two -- which would mean the LM head output rows don't match
//   the ubatch's own token count -- shows up directly instead of being assumed away.
// ubatch_n_seqs_unq: the raw (possibly wrong) ubatch.n_seqs_unq field, for comparison
//   against the corrected n_blocks.
// used_fallback: 1 if the per-token seq_id scan came back empty and this call fell back
//   to trusting ubatch.n_seqs_unq (the synthetic graph_reserve()-ubatch case); 0 if the
//   scan found real per-token sequence data; -1 = not applicable (standalone site).
static void llama_dspark_markov_ragged_skipped_inc(
        const char * site,
        int64_t      n_tok,
        int64_t      n_blocks,
        int64_t      ubatch_n_tokens,
        int64_t      ubatch_n_seqs_unq,
        int          used_fallback) {
    g_dspark_markov_ragged_skipped.fetch_add(1, std::memory_order_relaxed);

    int32_t budget = g_dspark_ragged_log_budget.load(std::memory_order_relaxed);
    while (budget > 0 &&
           !g_dspark_ragged_log_budget.compare_exchange_weak(budget, budget - 1, std::memory_order_relaxed)) {
        // retry with the freshly observed `budget`
    }
    if (budget > 0) {
        LLAMA_LOG_WARN("%s: DSPARK_RAGGED site=%s n_tok=%" PRId64 " n_blocks=%" PRId64
                       " ubatch.n_tokens=%" PRId64 " ubatch.n_seqs_unq=%" PRId64 " used_fallback=%d\n",
                       __func__, site, n_tok, n_blocks, ubatch_n_tokens, ubatch_n_seqs_unq, used_fallback);
    }
}

int64_t llama_dspark_markov_ragged_skipped_fetch_reset(void) {
    return g_dspark_markov_ragged_skipped.exchange(0, std::memory_order_relaxed);
}


// ---------------------------------------------------------------------------------------
// DSpark speculative sampling: Gumbel-max chain
//
// With cparams.dspark_sample the Markov chain conditions position i+1 on
//   x_i = argmax(col_i * (1/T) + g_i),  g ~ Gumbel(0,1)   (== a sample from softmax(col_i/T))
// instead of argmax(col_i). g comes from the host (llama_dspark_set_noise) so the request RNG
// owns the randomness; 1/T is per block. Blocks that must stay greedy get 1/T = 1 and g = 0,
// for which the expression is bit-identical to argmax(col_i). The chosen x_i of every
// position are exported on the nextn rows (column 1) so the host sees exactly the tokens
// that conditioned the chain, with no re-derivation.
// ---------------------------------------------------------------------------------------
class llm_graph_input_dspark_gumbel : public llm_graph_input_i {
public:
    llm_graph_input_dspark_gumbel(ggml_tensor * noise, ggml_tensor * inv_t, llama_dspark_sample_state * st)
        : noise(noise), inv_t(inv_t), st(st) {}

    void set_input(const llama_ubatch * ubatch) override {
        if (noise->buffer == nullptr) {
            return; // inert (e.g. gallocr left it unallocated)
        }
        const int64_t nv = noise->ne[0], bl = noise->ne[1], nb = noise->ne[2];
        const size_t  n  = (size_t) (nv * bl * nb);
        const size_t  blk = (size_t) (nv * bl);

        // host block (by sequence id) feeding each ubatch block; -1 = mismatch
        std::vector<int64_t> src(nb, -1);
        bool ok = st && st->noise && st->n_vocab == nv && st->n_blocks == nb && st->block_len == bl &&
                  (int64_t) st->inv_t.size() == nb && (int64_t) st->seq_ids.size() == nb &&
                  ubatch && ubatch->seq_id && ubatch->n_seq_id && (int64_t) ubatch->n_tokens == bl*nb;
        for (int64_t b = 0; ok && b < nb; ++b) {
            const llama_seq_id sid = ubatch->seq_id[b*bl][0];
            for (int64_t h = 0; h < nb; ++h) {
                if (st->seq_ids[h] == sid) {
                    src[b] = h;
                    break;
                }
            }
            ok = src[b] >= 0;
        }

        if (ok) {
            for (int64_t b = 0; b < nb; ++b) {
                ggml_backend_tensor_set(noise, st->noise + (size_t) src[b]*blk, (size_t) b*blk*sizeof(float), blk*sizeof(float));
                ggml_backend_tensor_set(inv_t, &st->inv_t[src[b]], (size_t) b*sizeof(float), sizeof(float));
            }
        } else {
            std::vector<float> local_zeros;
            std::vector<float> local_ones;
            std::vector<float> & zeros = st ? st->zeros : local_zeros;
            std::vector<float> & ones  = st ? st->ones  : local_ones;
            if (zeros.size() != n)           { zeros.assign(n, 0.0f); }
            if ((int64_t) ones.size() != nb) { ones.assign((size_t) nb, 1.0f); }
            ggml_backend_tensor_set(noise, zeros.data(), 0, n*sizeof(float));
            ggml_backend_tensor_set(inv_t, ones.data(),  0, (size_t) nb*sizeof(float));
        }
        if (st) {
            st->applied = ok;
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        GGML_UNUSED(params); // shapes follow the ubatch dims that allow_reuse() already compares
        return true;
    }

    ggml_tensor * noise;
    ggml_tensor * inv_t;
    llama_dspark_sample_state * st;
};

bool llama_dspark_gumbel_init(llm_graph_context & g, llama_dspark_gumbel & gm,
                              int64_t n_vocab, int64_t n_blocks, int64_t block_len) {
    if (!g.cparams.dspark_sample) {
        return false;
    }
    gm.n_vocab   = n_vocab;
    gm.n_blocks  = n_blocks;
    gm.block_len = block_len;
    gm.noise = ggml_new_tensor_3d(g.ctx0, GGML_TYPE_F32, n_vocab, block_len, n_blocks);
    gm.inv_t = ggml_new_tensor_2d(g.ctx0, GGML_TYPE_F32, 1, n_blocks);
    ggml_set_input(gm.noise);
    ggml_set_input(gm.inv_t);
    ggml_set_name(gm.noise, "dspark_gumbel_noise");
    ggml_set_name(gm.inv_t, "dspark_gumbel_inv_t");
    g.res->add_input(std::make_unique<llm_graph_input_dspark_gumbel>(gm.noise, gm.inv_t, g.cparams.dspark_state));
    return true;
}

ggml_tensor * llama_dspark_gumbel_pick(ggml_context * ctx0, llama_dspark_gumbel & gm, ggml_tensor * col, int64_t i) {
    ggml_tensor * noise_i = ggml_view_2d(ctx0, gm.noise, gm.n_vocab, gm.n_blocks, gm.noise->nb[2], i*gm.noise->nb[1]);
    ggml_tensor * scaled  = ggml_add(ctx0, ggml_mul(ctx0, col, gm.inv_t), noise_i);
    ggml_tensor * tok     = ggml_argmax(ctx0, scaled); // I32 [n_blocks]
    ggml_tensor * tokf    = ggml_reshape_2d(ctx0, ggml_cast(ctx0, tok, GGML_TYPE_F32), 1, gm.n_blocks);
    gm.cat_tok = gm.cat_tok ? ggml_concat(ctx0, gm.cat_tok, tokf, 1) : tokf;
    return tok;
}

void llama_dspark_gumbel_skip(ggml_context * ctx0, llama_dspark_gumbel & gm) {
    ggml_tensor * z = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, gm.n_blocks), 0.0f);
    gm.cat_tok = gm.cat_tok ? ggml_concat(ctx0, gm.cat_tok, z, 1) : z;
}

ggml_tensor * llama_dspark_gumbel_pack(ggml_context * ctx0, llama_dspark_gumbel & gm,
                                       ggml_tensor * conf_tok, ggml_tensor * t_embd) {
    GGML_ASSERT(gm.cat_tok && gm.cat_tok->ne[1] == gm.block_len);
    GGML_ASSERT(t_embd->ne[0] >= 2);
    // position-major -> ubatch block-major, same as the confidence column
    ggml_tensor * tok = ggml_reshape_3d(ctx0, gm.cat_tok, 1, gm.n_blocks, gm.block_len);
    tok = ggml_cont(ctx0, ggml_permute(ctx0, tok, 0, 2, 1, 3));
    tok = ggml_reshape_2d(ctx0, tok, 1, gm.n_blocks*gm.block_len);

    ggml_tensor * row = ggml_concat(ctx0, conf_tok, tok, 0); // [2, n_tok]
    return ggml_pad(ctx0, row, (int) (t_embd->ne[0] - 2), 0, 0, 0);
}

// `hidden` ([n_embd, n_tok], null for the standalone path) feeds the rnn markov head (dspark_joint_proj,
// upstream #31376-era Mistral Large 4 DSpark); non-rnn heads ignore it.
static bool dspark_markov_core(
        ggml_context      * ctx0,
        const llama_model & model,
        ggml_tensor       * tokens,    // I32 [n_tok]
        ggml_tensor       * base,      // F32 [n_vocab, n_tok]
        ggml_tensor       * conf_inp,  // F32 [n_embd, n_tok]
        int64_t             n_blocks,
        ggml_tensor      ** out_logits,
        ggml_tensor      ** out_conf,
        llama_dspark_gumbel * gm,
        ggml_tensor       * hidden) {
    ggml_tensor * w1 = model.dspark_markov_w1;
    ggml_tensor * w2 = model.dspark_markov_w2;
    GGML_ASSERT(w1 && w2 && "DSpark markov weights not loaded");

    // confidence head is optional
    const bool has_conf = model.dspark_conf_proj != nullptr;

    // rnn head: gated state carried across block positions; needs the hidden states, which the standalone
    // (services-mode) replay does not have
    const bool is_rnn = model.dspark_joint_proj != nullptr;
    if (is_rnn && hidden == nullptr) {
        return false;
    }

    const int64_t n_vocab = base->ne[0];
    const int64_t n_tok   = base->ne[1];

    // MAD-LAB: use the parsed arch-prefixed value, with a sidecar fallback.
    int64_t block_size = model.dflash_block_size;
    if (block_size == 0) {
        const auto it = model.gguf_kv.find("dflash.block_size");
        if (it != model.gguf_kv.end()) {
            block_size = std::stoi(it->second);
        }
    }
    GGML_ASSERT(block_size > 0 && "DSpark draft requires a valid block_size in GGUF metadata");
    // MAD-LAB: end

    // bonus anchor (SpecForge exports): slot 0 is a bonus token, not a prediction slot
    const auto it_anchor          = model.gguf_kv.find("dflash.sample_from_anchor");
    const bool sample_from_anchor = it_anchor == model.gguf_kv.end() || it_anchor->second == "true";
    const int64_t i_draft_beg    = sample_from_anchor ? 0 : 1;

    // MAD-LAB / multi-sequence-safe: this head assumes the ubatch holds exactly one
    // equal-width DSpark block per drafting sequence -- true when draft() (common/
    // speculative.cpp) builds every active sequence's block with the same width AND the
    // whole batch survives as one ubatch. That second half is not guaranteed once
    // --parallel > 1: llama_kv_cache::init_batch() picks split_simple() whenever this
    // context runs a single unified KV stream (n_stream == 1, the common multi-slot
    // config), and split_simple() slices strictly by raw token position with no
    // awareness of sequence boundaries. If n_ubatch is small enough to fall inside a
    // block, one ubatch can end up holding a partial block from one sequence plus a few
    // leading tokens of the next, and n_blocks (the caller's g.ubatch.n_seqs_unq) no
    // longer divides n_tok evenly. There is no way to recover the chained-Markov bias
    // for a torn block from inside a single graph build (the missing block positions
    // simply are not present here), so bail out the same way dsv4_build_dspark_head()
    // (src/models/deepseek4.cpp) already does for the identical shape mismatch: skip
    // biasing and let the caller keep `base` unbiased, instead of aborting the process
    // (previously a GGML_ASSERT here -- see the DS4-Flash --parallel 2 crash at this
    // line, common/speculative.cpp's draft() batches every drafting sequence's block
    // into one shared decode).
    //
    // n_blocks == 1 (the --parallel 1 / single-sequence case) always divides evenly, so
    // this bailout is unreachable there and the computation below is unchanged.
    //
    // This should be unreachable for a real drafting decode: the draft context's
    // constructor (common/speculative.cpp) hard-requires n_ubatch >= n_seq*block_width so
    // split_simple() can never tear a block across ubatches. If it fires anyway, count it
    // -- build_dspark_markov_head() (below) forces the confidence channel to an explicit,
    // honest 0 for this call rather than leaving it unset/stale, and the standalone
    // (services-mode) caller drops the whole draft round; neither path serves a biased
    // logit next to a garbage confidence.
    if (n_blocks <= 0 || n_tok % n_blocks != 0) {
        llama_dspark_markov_ragged_skipped_inc("standalone", n_tok, n_blocks, /*ubatch_n_tokens=*/-1,
                                               /*ubatch_n_seqs_unq=*/-1, /*used_fallback=*/-1);
        return false;
    }
    // runtime tokens per block in this ubatch (anchor + drafted positions), bounded by training block_size
    const int64_t block_drafts = n_tok / n_blocks;
    if (block_drafts > block_size) {
        return false;
    }

    // anchor (committed last) token of every block: token 0 of each block, i.e. a strided view
    const size_t token_stride = (size_t) block_drafts * tokens->nb[0];
    const size_t base_stride = (size_t) block_drafts * base->nb[1];

    ggml_tensor * prev = ggml_view_2d(ctx0, tokens, 1, n_blocks, token_stride, 0);
    prev = ggml_cont_1d(ctx0, prev, n_blocks);

    ggml_tensor * cat      = nullptr;
    ggml_tensor * cat_conf = nullptr;
    ggml_tensor * state    = nullptr; // rnn head: [R, n_blocks]

    if (!sample_from_anchor) {
        // bonus anchor slot: pass the logits through unbiased, pad the (unread) confidence column
        cat = ggml_cont(ctx0, ggml_view_2d(ctx0, base, n_vocab, n_blocks, base_stride, 0));
        if (has_conf) {
            cat_conf = ggml_sigmoid(ctx0, ggml_view_2d(ctx0, base, 1, n_blocks, base_stride, 0));
        }
    }

    // The chain is greedy (argmax) unless `gm` is given: then it is Gumbel-max sampling, see
    // llama_dspark_gumbel_pick(). The bonus anchor slot (when present) has no sampled token.
    if (gm && i_draft_beg > 0) {
        llama_dspark_gumbel_skip(ctx0, *gm);
    }
    for (int64_t i = i_draft_beg; i < block_drafts; ++i) {
        ggml_tensor * w1_prev = ggml_get_rows(ctx0, w1, prev); // [R, n_blocks]
        ggml_tensor * markov  = w1_prev;

        if (is_rnn) {
            const int64_t rank = w1_prev->ne[0];
            if (state == nullptr) {
                state = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, rank, n_blocks), 0.0f);
            }

            ggml_tensor * hidden_i = ggml_view_2d(ctx0, hidden, hidden->ne[0], n_blocks,
                                                  (size_t) block_drafts * hidden->nb[1], i*hidden->nb[1]);
            ggml_tensor * joint = ggml_concat(ctx0, ggml_concat(ctx0, state, w1_prev, 0), ggml_cont(ctx0, hidden_i), 0);
            joint = ggml_add(ctx0, ggml_mul_mat(ctx0, model.dspark_joint_proj, joint), model.dspark_joint_proj_b); // [3R, n_blocks]

            const auto chunk = [&](int64_t k) {
                return ggml_cont(ctx0, ggml_view_2d(ctx0, joint, rank, n_blocks, joint->nb[1], k*rank*ggml_element_size(joint)));
            };
            ggml_tensor * gate = ggml_sigmoid(ctx0, chunk(0));
            ggml_tensor * cand = ggml_tanh(ctx0, chunk(1));

            // state = gate * state + (1 - gate) * cand
            state  = ggml_add(ctx0, cand, ggml_mul(ctx0, gate, ggml_sub(ctx0, state, cand)));
            markov = ggml_tanh(ctx0, chunk(2));
        }

        ggml_tensor * bias = ggml_mul_mat(ctx0, w2, markov); // [n_vocab_draft, n_blocks]
        if (model.dspark_markov_w2_s) {
            bias = ggml_mul(ctx0, bias, model.dspark_markov_w2_s);
        }
        if (model.d2t) {
            // reduced draft vocab: scatter the bias to the target rows (base is -inf on the others)
            const int64_t n_draft_vocab = bias->ne[0];
            ggml_tensor * full = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_vocab, n_blocks), 0.0f);
            bias = ggml_set_rows(ctx0, full,
                    ggml_reshape_3d(ctx0, bias,      1,             n_draft_vocab, n_blocks),
                    ggml_reshape_3d(ctx0, model.d2t, n_draft_vocab, 1,             1));
            bias = ggml_reshape_2d(ctx0, bias, n_vocab, n_blocks);
        }

        // position i of every block: strided view [n_vocab, n_blocks]
        ggml_tensor * base_i = ggml_view_2d(ctx0, base, n_vocab, n_blocks, base_stride, i*base->nb[1]);
        ggml_tensor * col    = ggml_add(ctx0, base_i, bias);

        cat = cat ? ggml_concat(ctx0, cat, col, 1) : col;

        if (has_conf) {
            // confidence head input: predicts per-position acceptance
            // conf(i) = sigmoid(conf_proj . [conf_inp(i); markov_w1[prev(i)]] + b)  -- [1, n_blocks]
            ggml_tensor * conf_inp_i = ggml_view_2d(ctx0, conf_inp, conf_inp->ne[0], n_blocks,
                                                    (size_t) block_drafts * conf_inp->nb[1], i*conf_inp->nb[1]);
            ggml_tensor * feat = ggml_concat(ctx0, ggml_cont(ctx0, conf_inp_i), markov, 0);
            ggml_tensor * conf = ggml_mul_mat(ctx0, model.dspark_conf_proj, feat);
            if (model.dspark_conf_proj_b) {
                conf = ggml_add(ctx0, conf, model.dspark_conf_proj_b);
            }
            conf = ggml_sigmoid(ctx0, conf);

            cat_conf = cat_conf ? ggml_concat(ctx0, cat_conf, conf, 1) : conf;
        }

        if (gm) {
            // the last position's token is not needed for the chain but is exported for the verifier
            ggml_tensor * tok = llama_dspark_gumbel_pick(ctx0, *gm, col, i);
            if (i + 1 < block_drafts) {
                prev = tok;
            }
        } else if (i + 1 < block_drafts) {
            prev = ggml_argmax(ctx0, col);
        }
    }

    // cat is position-major; restore ubatch block-major order
    ggml_tensor * out = ggml_reshape_3d(ctx0, cat, n_vocab, n_blocks, block_drafts);
    out = ggml_cont(ctx0, ggml_permute(ctx0, out, 0, 2, 1, 3)); // [n_vocab, block_drafts, n_blocks]
    out = ggml_reshape_2d(ctx0, out, n_vocab, n_tok);

    if (has_conf) {
        ggml_tensor * conf = ggml_reshape_3d(ctx0, cat_conf, 1, n_blocks, block_drafts);
        conf = ggml_cont(ctx0, ggml_permute(ctx0, conf, 0, 2, 1, 3));
        conf = ggml_reshape_2d(ctx0, conf, 1, n_tok);

        // note: returned as [1, n_tok]. The in-graph wrapper broadcasts to n_embd-wide
        // rows so it can reuse `llama_get_embeddings_nextn`; the standalone path wants
        // the compact form and would otherwise read back n_embd copies of every value.
        *out_conf = conf;
    }

    *out_logits = out;

    return true;
}

bool llama_dspark_build_markov_graph(
        ggml_context      * ctx0,
        const llama_model & model,
        ggml_tensor       * tokens,
        ggml_tensor       * base,
        ggml_tensor       * conf_inp,
        int64_t             n_blocks,
        ggml_tensor      ** out_logits,
        ggml_tensor      ** out_conf,
        llama_dspark_gumbel * gm) {
    return dspark_markov_core(ctx0, model, tokens, base, conf_inp, n_blocks, out_logits, out_conf, gm, nullptr);
}

// MAD-LAB / multi-sequence-safe: the number of sequences that actually own a token in
// this ubatch, i.e. the number of DSpark blocks really present here -- computed directly
// from the per-token seq_id assignment rather than trusted from ubatch.n_seqs_unq.
//
// ubatch.n_seqs_unq is *supposed* to be exactly this (llama_batch_allocr::ubatch_add(),
// src/llama-batch.cpp, derives it from a bitset of the seq_id values actually seen on the
// tokens it copied in). But live-rig evidence at --parallel 2 (2026-08-2x, DS4-Flash
// spine, n_ubatch=2048 so tearing is provably not the cause) shows the two disagreeing:
// with exactly ONE sequence drafting, n_tok never divided evenly by ubatch.n_seqs_unq,
// on every single draft() call -- consistent with n_seqs_unq reporting the 2-slot
// context/cache width rather than the 1 sequence whose tokens are actually in this
// specific decode. The exact upstream mechanism producing that stale/wrong count is not
// yet isolated, but this head does not need to trust it: recomputing straight from
// ubatch.seq_id is self-correcting regardless of the cause, and it is the more honest
// question anyway -- not "how many sequences does the allocr/cache believe are live" but
// "how many sequences' block tokens are in THIS ubatch".
//
// This is not just a crash-avoidance fix: had n_blocks (wrongly) still divided n_tok
// evenly by coincidence (e.g. an 8-token single-sequence block miscounted as 2 blocks of
// 4), llama_dspark_build_markov_graph() would have computed WRONG strided views --
// treating the single sequence's own later positions as a second block's anchor -- and
// silently corrupted the Markov chain/confidence without ever tripping the ragged check
// at all. Recomputing here fixes that class of error too, not only the assert/skip case.
static int64_t dspark_count_seqs_with_tokens(const llama_ubatch & ubatch, bool * out_used_fallback = nullptr) {
    std::unordered_set<llama_seq_id> seen;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        for (int32_t s = 0; s < ubatch.n_seq_id[i]; ++s) {
            seen.insert(ubatch.seq_id[i][s]);
        }
    }
    if (!seen.empty()) {
        if (out_used_fallback) {
            *out_used_fallback = false;
        }
        return (int64_t) seen.size();
    }

    if (out_used_fallback) {
        *out_used_fallback = true;
    }

    // MAD-LAB / multi-sequence-safe: the scan above found nothing, which is NOT the same
    // thing as "zero sequences drafted". llama_batch_allocr::ubatch_reserve()
    // (src/llama-batch.cpp:400) builds synthetic memory-sizing probe ubatches for
    // graph_reserve()/sched_reserve() -- run once per distinct shape this context hasn't
    // built a graph for yet, which includes the first few real draft() calls before the
    // shape settles (matches the live evidence: ragged fires a handful of times at
    // startup, then goes flat for hundreds of real calls). ubatch_reserve() leaves
    // n_seq_id/seq_id value-initialized (all 0 / all null) -- it only sets
    // seq_id_unq/n_seqs_unq, deliberately, because a reserve build's outputs are never
    // read. A real drafting ubatch always has n_seq_id[i] >= 1 for every token
    // (common_batch_add() never emits an empty seq_id list), so an empty `seen` here can
    // only mean this is one of those synthetic probes, not an empty real one.
    //
    // Reserve ubatches ARE always well-formed by construction: ubatch_reserve() builds
    // exactly n_seq_tokens*n_seqs tokens, so n_tokens is trivially divisible by n_seqs.
    // ubatch.n_seqs_unq is authoritative for them (it IS n_seqs, set directly, not
    // derived from per-token data) -- fall back to it only in this specific,
    // unambiguous case, not for real drafting ubatches (see the long comment above,
    // where n_seqs_unq was shown to be the unreliable one).
    return (int64_t) ubatch.n_seqs_unq;
}

// In-graph wrapper: used by the DFlash/DSV4 decoders when the LM head IS reachable
// from the draft context, so `base` is res->t_logits produced upstream in the same
// graph and `conf_inp` is res->t_embd. Keeps one implementation of the head shared
// with the standalone (services-mode) path.
static void build_dspark_markov_head(llm_graph_context & g, const llama_model & model, ggml_tensor * tokens, ggml_tensor * hidden = nullptr) {
    // MAD-LAB / multi-sequence-safe: root-caused 2026-08-24 via the DSPARK_RAGGED
    // instrumentation below -- the 4 residual ragged events (site=in-graph,
    // used_fallback=0, n_tok=31, ubatch.n_tokens=32, ubatch.n_seqs_unq=2) were NOT real
    // drafting calls and NOT a tearing/miscounting problem at all. They were the "pp"
    // worst-case buffer-sizing reserve pass (sched_reserve(), src/llama-context.cpp,
    // called twice at startup -- hence 4 = 2 call sites x 2 sched_reserve() runs,
    // matching the two observed timestamp pairs). draft_graph_n_tokens() clamps that
    // pass's ubatch to k_draft_graph_tokens=32 tokens over n_seq_max=2 sequences, but
    // reserve_graph_n_outputs() (src/llama-context.cpp) DELIBERATELY requests only 31
    // output rows -- "Keep n_outputs strictly below n_tokens so get_rows stays on", i.e.
    // it intentionally exercises the non-identity build_inp_out_ids() path while sizing
    // compute buffers, by forcing n_outputs = n_tokens-1 whenever the natural cap would
    // otherwise equal n_tokens. That is where res->t_logits ends up with 31 rows against
    // a 32-token, 2-sequence ubatch: 31 is not a divisibility bug, it is n_tokens-1 by
    // deliberate design, and 31 was never going to divide evenly by any n_blocks > 1.
    //
    // A real drafting decode never does this: draft() (common/speculative.cpp) requests
    // logits=true for every token in the block, so n_outputs == n_tokens always there,
    // and build_inp_out_ids() takes the identity path. So "res->t_logits->ne[1] !=
    // ubatch.n_tokens" is a clean, precise signal for "this is the reserve/buffer-sizing
    // probe, not a real block" -- more precise than inferring it from a shape mismatch
    // that (as this exact case proved) can also occur for reasons that have nothing to
    // do with sequence tearing or miscounting.
    //
    // The reserve pass's output is provably never consumed (ggml_backend_sched_reserve
    // only needs the graph's node topology/shapes, not real values), and the OTHER
    // reserve pass in the same sched_reserve() call (tg: graph_reserve(n_seqs, n_seqs,
    // n_seqs, ...) at src/llama-context.cpp -- n_outputs == n_tokens there, not run
    // through reserve_graph_n_outputs at all) already exercises this head with a valid,
    // divisible shape (n_tokens=2, n_seqs_unq=2) for worst-case memory sizing purposes.
    // So there is nothing to size here that isn't already sized elsewhere: skip cleanly,
    // don't touch t_h_nextn (nothing will ever read it for this pass), and don't count
    // it -- this is expected, not a violated invariant.
    if (g.res->t_logits->ne[1] != (int64_t) g.ubatch.n_tokens) {
        return;
    }

    // MAD-LAB / multi-sequence-safe: detect the ragged-block case (a ubatch whose
    // (corrected) block count does not evenly divide its token count -- see the long
    // comment in llama_dspark_build_markov_graph() above) BEFORE calling into the shared
    // head, so we can respond to it differently from that function's *other*
    // false-return reason (block_drafts > block_size, an unrelated, pre-existing,
    // opt-in-only case reached via WP_DS4_CONST_SHAPE that must keep its old "leave
    // everything alone" behavior unchanged for parallel=1 bit-identity).
    //
    // t_h_nextn feeds llama_get_embeddings_nextn(), which conf_min gating and the
    // dispatch/prefetch hint both read as this block's acceptance confidence. Silently
    // `return`-ing here (the old behavior) leaves it whatever it was before this graph was
    // built -- unset, or a stale tensor from a prior ubatch under graph reuse -- so a
    // confidence-gate consumer could accept a torn, unverified block because its garbage
    // confidence happened to read high. That is strictly worse than the crash this used to
    // be. Force an explicit, honest 0 instead: the gate then rejects every draft position
    // this call produced, which is the safe direction to fail in.
    bool used_fallback = false;
    const int64_t n_blocks_chk = dspark_count_seqs_with_tokens(g.ubatch, &used_fallback);
    const int64_t n_tok_chk    = g.res->t_logits->ne[1];
    if (n_blocks_chk <= 0 || n_tok_chk % n_blocks_chk != 0) {
        llama_dspark_markov_ragged_skipped_inc("in-graph", n_tok_chk, n_blocks_chk,
                                               (int64_t) g.ubatch.n_tokens, (int64_t) g.ubatch.n_seqs_unq,
                                               used_fallback ? 1 : 0);

        ggml_tensor * zero_conf = ggml_fill(g.ctx0,
                ggml_new_tensor_2d(g.ctx0, GGML_TYPE_F32, g.res->t_embd->ne[0], g.res->t_embd->ne[1]),
                0.0f);
        g.res->t_h_nextn = zero_conf;
        ggml_build_forward_expand(g.gf, zero_conf);
        // `base` (g.res->t_logits) is left exactly as the LM head produced it -- unbiased,
        // never stale -- same as every other early-out in this head.
        return;
    }

    ggml_tensor * out  = nullptr;
    ggml_tensor * conf = nullptr;

    // speculative sampling (off by default -> gm stays null and the graph is unchanged)
    llama_dspark_gumbel gm;
    const bool sample = model.dspark_conf_proj != nullptr &&
        llama_dspark_gumbel_init(g, gm, g.res->t_logits->ne[0], n_blocks_chk, n_tok_chk / n_blocks_chk);

    if (!dspark_markov_core(g.ctx0, model, tokens,
                g.res->t_logits, g.res->t_embd, n_blocks_chk, &out, &conf, sample ? &gm : nullptr, hidden)) {
        // Only the block_drafts > block_size case can reach here now (the ragged shape was
        // already handled above) -- unchanged behavior: base stays unbiased, conf is left
        // alone. This is the same pre-existing, opt-in-only (WP_DS4_CONST_SHAPE) early-out
        // this function has always had.
        return;
    }

    // broadcast the [1, n_tok] confidences to n_embd-wide rows to reuse `llama_get_embeddings_nextn`
    // (sampling: col 0 = confidence, col 1 = sampled token, rest zero)
    conf = sample ? llama_dspark_gumbel_pack(g.ctx0, gm, conf, g.res->t_embd)
                  : ggml_repeat(g.ctx0, conf, g.res->t_embd);

    g.res->t_h_nextn = conf;
    ggml_build_forward_expand(g.gf, conf);

    g.res->t_logits = out;
    ggml_build_forward_expand(g.gf, out);
}

static ggml_tensor * build_dflash2_conv(
        llm_graph_context & g,
        ggml_tensor * hidden,
        ggml_tensor * dynamic,
        ggml_tensor * base,
        int side) {
    const auto & hparams = g.hparams;
    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    const int64_t n_blocks    = g.ubatch.n_seqs_unq;
    const int64_t kernel_size = hparams.dflash_conv_kernel_size;
    const int64_t group_size  = hparams.dflash_conv_group_size;
    const int64_t n_groups    = hidden_size / group_size;

    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    GGML_ASSERT(dynamic && base && side >= 0 && side < 2);

    const int64_t block_size = n_tokens / n_blocks;
    ggml_context * ctx0 = g.ctx0;

    // LLAMA_DFLASH_CONV_FUSED=0: the original mul/add/pad chain below instead of the one-op kernel
    static const bool fused = [] {
        const char * e = getenv("LLAMA_DFLASH_CONV_FUSED");
        return e == nullptr || atoi(e) != 0;
    }();
    if (fused && base->ne[0] == hidden_size && base->ne[1] == kernel_size && base->ne[2] == 2) {
        ggml_tensor * h = ggml_is_contiguous(hidden) ? hidden : ggml_cont(ctx0, hidden);
        ggml_tensor * d = ggml_is_contiguous(dynamic) ? dynamic : ggml_cont(ctx0, dynamic);
        return ggml_dflash_conv(ctx0, h, d, base, side, (int) group_size, (int) block_size);
    }

    // ggml_cont copies even when the tensor is already contiguous
    if (!ggml_is_contiguous(hidden) || hidden->ne[1] != n_tokens) {
        hidden = ggml_cont_2d(ctx0, hidden, hidden_size, n_tokens);
    }
    if (!ggml_is_contiguous(dynamic) || dynamic->ne[1] != n_tokens) {
        dynamic = ggml_cont_2d(ctx0, dynamic, dynamic->ne[0], n_tokens);
    }
    ggml_tensor * blocks = ggml_reshape_3d(ctx0, hidden, hidden_size, block_size, n_blocks);
    ggml_tensor * coeffs = ggml_reshape_4d(ctx0, dynamic, n_groups, kernel_size, 2, n_tokens);
    ggml_tensor * coeffs_side = ggml_view_3d(ctx0, coeffs, n_groups, kernel_size, n_tokens,
            coeffs->nb[1], coeffs->nb[3], side * coeffs->nb[2]);

    ggml_tensor * coeff_all = ggml_cont(ctx0, coeffs_side);
    coeff_all = ggml_reshape_4d(ctx0, coeff_all, 1, n_groups, kernel_size, n_tokens);
    coeff_all = ggml_repeat_4d(ctx0, coeff_all, group_size, n_groups, kernel_size, n_tokens);

    ggml_tensor * base_side = ggml_reshape_4d(ctx0,
            ggml_view_1d(ctx0, base, hidden_size * kernel_size, side * base->nb[2]),
            group_size, n_groups, kernel_size, 1);

    ggml_tensor * weight_all = ggml_add(ctx0, coeff_all, base_side);

    // taps at or past block_size only read the left padding and add nothing
    const int64_t n_taps = std::min(kernel_size, block_size);

    ggml_tensor * result = nullptr;
    for (int64_t tap = 0; tap < n_taps; ++tap) {
        ggml_tensor * values = blocks;
        if (tap > 0) {
            ggml_tensor * previous = ggml_view_3d(ctx0, blocks, hidden_size, block_size - tap, n_blocks,
                    blocks->nb[1], blocks->nb[2], 0);
            values = ggml_pad_ext(ctx0, previous, 0, 0, tap, 0, 0, 0, 0, 0);
        }
        values = ggml_reshape_2d(ctx0, values, hidden_size, n_tokens);

        ggml_tensor * weight = ggml_reshape_2d(ctx0,
                ggml_cont(ctx0, ggml_view_4d(ctx0, weight_all, group_size, n_groups, 1, n_tokens,
                        weight_all->nb[1], weight_all->nb[2], weight_all->nb[3], tap * weight_all->nb[2])),
                hidden_size, n_tokens);

        ggml_tensor * term = ggml_mul(ctx0, weight, values);
        result = result ? ggml_add(ctx0, result, term) : term;
    }
    return result;
}

// DFlash2 selector: top-k candidates per block position plus the pairwise
// transition scores, packed into the nextn output slot for the CPU-side walk.
static void build_dflash2_selector(llm_graph_context & g, const llama_model & model, ggml_tensor * tokens) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    const auto & hparams = g.hparams;
    const int64_t n_tokens = g.n_tokens;
    const int64_t n_embd   = g.n_embd;

    const int64_t top_k    = hparams.dflash_selector_top_k;
    const int64_t rank     = hparams.dflash_selector_rank;
    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    GGML_ASSERT(res->t_logits->ne[1] == n_tokens);
    if (!tokens) {
        return;
    }

    const int64_t tokens_per_block = n_tokens / n_blocks;
    const int64_t block_size = std::min<int64_t>(tokens_per_block, hparams.dflash_block_size);
    const int64_t row_used   = top_k + top_k * top_k;

    ggml_tensor * candidates  = ggml_top_k(ctx0, res->t_logits, top_k);
    ggml_tensor * logits_rows = ggml_reshape_3d(ctx0, res->t_logits, 1, res->t_logits->ne[0], n_tokens);
    ggml_tensor * unary       = ggml_reshape_2d(ctx0,
            ggml_get_rows(ctx0, logits_rows, candidates), top_k, n_tokens);
    ggml_tensor * gate        = g.build_lora_mm(model.dflash_selector_hidden, res->t_embd);

    // Everything below indexes [.., tokens_per_block, n_blocks]: the block
    // position varies fastest, sequences are the outer dimension.
    ggml_tensor * cand_blk  = ggml_reshape_3d(ctx0, candidates, top_k, tokens_per_block, n_blocks);
    ggml_tensor * unary_blk = ggml_reshape_3d(ctx0, unary,      top_k, tokens_per_block, n_blocks);
    ggml_tensor * gate_blk  = ggml_reshape_3d(ctx0, gate,       rank,  tokens_per_block, n_blocks);

    // a position's score reads only the candidate sets at pos-1 and pos, so a run
    // of positions has no internal dependency and scores in one batched matmul
    auto score_run = [&](int64_t beg_pos, int64_t n_pos, ggml_tensor * pred_ids) {
        ggml_tensor * cand_run = ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, n_pos, n_blocks,
                    cand_blk->nb[1], cand_blk->nb[2], beg_pos * cand_blk->nb[1]));
        ggml_tensor * unary_run = ggml_cont(ctx0, ggml_view_3d(ctx0, unary_blk, top_k, n_pos, n_blocks,
                    unary_blk->nb[1], unary_blk->nb[2], beg_pos * unary_blk->nb[1]));
        ggml_tensor * gate_run = ggml_cont(ctx0, ggml_view_3d(ctx0, gate_blk, rank, n_pos, n_blocks,
                    gate_blk->nb[1], gate_blk->nb[2], beg_pos * gate_blk->nb[1]));

        const int64_t n_pred = pred_ids->ne[0] / (n_pos * n_blocks);

        ggml_tensor * successor = ggml_reshape_4d(ctx0,
                ggml_get_rows(ctx0, model.dflash_selector_next, ggml_reshape_1d(ctx0, cand_run, top_k * n_pos * n_blocks)),
                rank, top_k, n_pos, n_blocks);
        ggml_tensor * predecessor = ggml_reshape_4d(ctx0,
                ggml_get_rows(ctx0, model.dflash_selector_prev, pred_ids),
                rank, n_pred, n_pos, n_blocks);

        ggml_tensor * gate_bcast = ggml_reshape_4d(ctx0, gate_run, rank, 1, n_pos, n_blocks);
        ggml_tensor * cond  = ggml_mul(ctx0, predecessor, ggml_repeat(ctx0, gate_bcast, predecessor));
        ggml_tensor * score = ggml_mul_mat(ctx0, successor, cond);
        if (n_pred == 1) {
            score = ggml_repeat_4d(ctx0, score, top_k, top_k, n_pos, n_blocks);
        }
        ggml_tensor * unary_bcast = ggml_reshape_4d(ctx0, unary_run, top_k, 1, n_pos, n_blocks);
        score = ggml_add(ctx0, score, ggml_repeat(ctx0, unary_bcast, score));

        ggml_tensor * row = ggml_concat(ctx0,
                ggml_cast(ctx0, cand_run, GGML_TYPE_F32),
                ggml_reshape_3d(ctx0, score, top_k * top_k, n_pos, n_blocks), 0);
        return ggml_pad(ctx0, row, n_embd - row_used, 0, 0, 0);
    };

    ggml_tensor * packed = ggml_fill(ctx0,
            ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, 1, n_blocks), 0.0f);

    if (block_size > 1) {
        // Position 1 alone: its predecessor is the anchor token, one id per
        // sequence rather than a candidate set.
        ggml_tensor * anchor_ids = ggml_cont_1d(ctx0,
                ggml_view_2d(ctx0, tokens, 1, n_blocks, tokens_per_block * tokens->nb[0], 0), n_blocks);
        packed = ggml_concat(ctx0, packed, score_run(1, 1, anchor_ids), 1);
    }
    if (block_size > 2) {
        ggml_tensor * prev_ids = ggml_reshape_1d(ctx0,
                ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, block_size - 2, n_blocks,
                        cand_blk->nb[1], cand_blk->nb[2], cand_blk->nb[1])),
                top_k * (block_size - 2) * n_blocks);
        packed = ggml_concat(ctx0, packed, score_run(2, block_size - 2, prev_ids), 1);
    }

    packed = ggml_reshape_2d(ctx0, packed, n_embd, block_size * n_blocks);
    g.cb(packed, "dflash2_lattice", -1);
    res->t_h_nextn = packed;
    ggml_build_forward_expand(g.gf, packed);
}

static void build_lilicorr_scores(llm_graph_context & g, const llama_model & model,
        ggml_tensor * tok_embd, ggml_tensor * anchors) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    const auto & hparams = g.hparams;
    const int64_t n_tokens = g.n_tokens;
    const int64_t n_embd   = g.n_embd;

    const int64_t hidden   = hparams.lilicorr_hidden_size;
    const int64_t top_k    = hparams.lilicorr_candidate_topk;
    const int64_t heads    = hparams.lilicorr_num_heads;
    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    GGML_ASSERT(res->t_logits->ne[1] == n_tokens);
    GGML_ASSERT(anchors && tok_embd);

    const int64_t tokens_per_block = n_tokens / n_blocks;
    const int64_t block_size = hparams.dflash_block_size;
    const int64_t row_used   = top_k + top_k * top_k;
    const int64_t slots  = block_size - 1;
    const int64_t nodes  = slots * top_k;
    const int64_t factor_dim = model.lilicorr_out_head->ne[1];
    GGML_ASSERT(tokens_per_block == block_size);

    ggml_tensor * candidates = ggml_top_k(ctx0, res->t_logits, top_k);
    ggml_tensor * logits_rows = ggml_reshape_3d(ctx0, res->t_logits, 1, res->t_logits->ne[0], n_tokens);
    ggml_tensor * candidate_logits = ggml_reshape_2d(ctx0,
            ggml_get_rows(ctx0, logits_rows, candidates), top_k, n_tokens);
    // Rank features and embeddings require candidates in descending logit order.
    ggml_tensor * order = ggml_argsort(ctx0, candidate_logits, GGML_SORT_ORDER_DESC);
    ggml_tensor * candidate_rows = ggml_reshape_3d(ctx0, candidates, 1, top_k, n_tokens);
    candidates = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, candidate_rows, order), top_k, n_tokens);
    ggml_tensor * prob_rows   = ggml_reshape_3d(ctx0, ggml_soft_max(ctx0, res->t_logits), 1, res->t_logits->ne[0], n_tokens);
    ggml_tensor * probs       = ggml_reshape_2d(ctx0,
            ggml_get_rows(ctx0, prob_rows, candidates), top_k, n_tokens);

    ggml_tensor * cand_run  = ggml_reshape_3d(ctx0, candidates, top_k, n_tokens / n_blocks, n_blocks);
    ggml_tensor * probs_run = ggml_reshape_3d(ctx0, probs,      top_k, n_tokens / n_blocks, n_blocks);
    cand_run = ggml_cont(ctx0, ggml_view_3d(ctx0, cand_run, top_k, slots, n_blocks,
            cand_run->nb[1], cand_run->nb[2], cand_run->nb[1]));
    probs_run = ggml_cont(ctx0, ggml_view_3d(ctx0, probs_run, top_k, slots, n_blocks,
            probs_run->nb[1], probs_run->nb[2], probs_run->nb[1]));

    ggml_tensor * lp = ggml_log(ctx0, probs_run);
    ggml_tensor * lp_blk = ggml_reshape_3d(ctx0, lp, top_k, slots, n_blocks);
    ggml_tensor * top_lp = ggml_view_3d(ctx0, lp_blk, 1, slots, n_blocks,
            lp_blk->nb[1], lp_blk->nb[2], 0);
    ggml_tensor * relative = ggml_sub(ctx0, lp_blk, top_lp);
    ggml_tensor * feature = ggml_reshape_4d(ctx0, lp_blk, 1, top_k, slots, n_blocks);

    ggml_tensor * rank = ggml_arange(ctx0, 0, top_k, 1);
    rank = ggml_repeat(ctx0, ggml_reshape_3d(ctx0, rank, top_k, 1, 1), lp_blk);
    ggml_tensor * first = ggml_scale_bias(ctx0, ggml_step(ctx0, rank), -1.0f, 1.0f);

    for (ggml_tensor * item : { probs_run, relative,
            ggml_scale(ctx0, rank, top_k == 1 ? 0.0f : 1.0f / (top_k - 1)), first }) {
        feature = ggml_concat(ctx0, feature, ggml_reshape_4d(ctx0, item, 1, top_k, slots, n_blocks), 0);
    }
    feature = ggml_reshape_2d(ctx0, feature, 5, nodes * n_blocks);

    ggml_tensor * embeds = ggml_get_rows(ctx0, tok_embd, ggml_reshape_1d(ctx0, cand_run, nodes * n_blocks));
    ggml_tensor * token_states = n_embd == hidden ? embeds : ggml_add(ctx0, g.build_lora_mm(model.lilicorr_token_proj, embeds, model.lilicorr_token_proj_s), model.lilicorr_token_proj_b);

    ggml_tensor * pass_blk = ggml_reshape_3d(ctx0, res->t_embd, n_embd, block_size, n_blocks);
    ggml_tensor * passes = ggml_reshape_2d(ctx0, ggml_cont(ctx0, ggml_view_3d(ctx0, pass_blk, n_embd, slots, n_blocks,
                pass_blk->nb[1], pass_blk->nb[2], pass_blk->nb[1])),
            n_embd, slots * n_blocks);

    ggml_tensor * pass_states = ggml_add(ctx0, g.build_lora_mm(model.lilicorr_pass_hidden_proj, passes, model.lilicorr_pass_hidden_proj_s), model.lilicorr_pass_hidden_proj_b);

    pass_states = ggml_reshape_4d(ctx0, pass_states, hidden, 1, slots, n_blocks);
    pass_states = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, pass_states, hidden, top_k, slots, n_blocks), hidden, nodes * n_blocks);

    ggml_tensor * feature_states = ggml_norm(ctx0, feature, 1.0e-5f);
    feature_states = ggml_add(ctx0, ggml_mul(ctx0, feature_states, model.lilicorr_feature_norm), model.lilicorr_feature_norm_b);
    feature_states = ggml_silu(ctx0, ggml_add(ctx0, g.build_lora_mm(model.lilicorr_feature_mlp_1, feature_states), model.lilicorr_feature_mlp_1_b));
    feature_states = ggml_add(ctx0, g.build_lora_mm(model.lilicorr_feature_mlp_3, feature_states), model.lilicorr_feature_mlp_3_b);

    ggml_tensor * slot = ggml_reshape_4d(ctx0, model.lilicorr_slot_embedding, hidden, 1, slots, 1);
    ggml_tensor * rank_embd = ggml_reshape_4d(ctx0, model.lilicorr_rank_embedding, hidden, top_k, 1, 1);
    ggml_tensor * pos = ggml_add(ctx0, ggml_repeat_4d(ctx0, slot, hidden, top_k, slots, n_blocks), ggml_repeat_4d(ctx0, rank_embd, hidden, top_k, slots, n_blocks));
    pos = ggml_reshape_2d(ctx0, pos, hidden, nodes * n_blocks);

    ggml_tensor * x = ggml_add(ctx0, ggml_add(ctx0, token_states, pass_states), feature_states);
    x = ggml_add(ctx0, x, pos);
    ggml_tensor * anchor_blk = ggml_reshape_3d(ctx0, anchors, n_embd, block_size, n_blocks);
    ggml_tensor * anchor = ggml_reshape_2d(ctx0,
            ggml_cont(ctx0, ggml_view_3d(ctx0, anchor_blk, n_embd, 1, n_blocks,
                    anchor_blk->nb[1], anchor_blk->nb[2], 0)), n_embd, n_blocks);
    ggml_tensor * anchor_state = ggml_add(ctx0, g.build_lora_mm(model.lilicorr_context_proj, anchor, model.lilicorr_context_proj_s), model.lilicorr_context_proj_b);

    const int64_t head_dim = hidden / heads;
    for (uint32_t layer = 0; layer < hparams.lilicorr_layers; ++layer) {
        const auto & weights = model.layers[layer];
        ggml_tensor * attn_input = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), weights.lilicorr_attn_norm);
        ggml_tensor * qkv = ggml_add(ctx0, g.build_lora_mm(weights.lilicorr_attn_in_proj, attn_input), weights.lilicorr_attn_in_proj_b);
        qkv = ggml_reshape_3d(ctx0, qkv, 3 * hidden, nodes, n_blocks);
        ggml_tensor * q = ggml_cont(ctx0, ggml_view_4d(ctx0, qkv, head_dim, nodes, heads, n_blocks,
                qkv->nb[1], head_dim * qkv->nb[0], qkv->nb[2], 0));
        ggml_tensor * k = ggml_cont(ctx0, ggml_view_4d(ctx0, qkv, head_dim, nodes, heads, n_blocks,
                qkv->nb[1], head_dim * qkv->nb[0], qkv->nb[2], hidden * qkv->nb[0]));
        ggml_tensor * v = ggml_view_4d(ctx0, qkv, head_dim, nodes, heads, n_blocks,
                qkv->nb[1], head_dim * qkv->nb[0], qkv->nb[2], 2 * hidden * qkv->nb[0]);
        ggml_tensor * attn = ggml_soft_max_ext(ctx0, ggml_mul_mat(ctx0, k, q), model.lilicorr_attention_bias,
                1.0f / std::sqrt(static_cast<float>(head_dim)), 0.0f);
        ggml_tensor * joined = ggml_out_prod(ctx0, v, ggml_transpose(ctx0, attn));
        joined = ggml_permute(ctx0, joined, 0, 2, 1, 3);
        ggml_tensor * attn_output = ggml_cont_2d(ctx0, joined, hidden, nodes * n_blocks);
        attn_output = ggml_add(ctx0, g.build_lora_mm(weights.lilicorr_attn_out_proj, attn_output, weights.lilicorr_attn_out_proj_s), weights.lilicorr_attn_out_proj_b);
        x = ggml_add(ctx0, x, attn_output);
        ggml_tensor * mlp = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), weights.lilicorr_mlp_norm);
        mlp = ggml_silu(ctx0, ggml_add(ctx0, g.build_lora_mm(weights.lilicorr_mlp_0, mlp, weights.lilicorr_mlp_0_s), weights.lilicorr_mlp_0_b));
        mlp = ggml_add(ctx0, g.build_lora_mm(weights.lilicorr_mlp_2, mlp, weights.lilicorr_mlp_2_s), weights.lilicorr_mlp_2_b);
        x = ggml_add(ctx0, x, mlp);
    }

    x = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), model.lilicorr_output_norm);
    anchor_state = ggml_mul(ctx0, ggml_rms_norm(ctx0, anchor_state, hparams.f_norm_rms_eps), model.lilicorr_anchor_norm);
    ggml_tensor * anchor_nodes = ggml_reshape_3d(ctx0, anchor_state, hidden, 1, n_blocks);
    anchor_nodes = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, anchor_nodes, hidden, nodes, n_blocks, 1), hidden, nodes * n_blocks);
    ggml_tensor * factor_in = ggml_concat(ctx0, x, anchor_nodes, 0);
    factor_in = ggml_concat(ctx0, factor_in, ggml_mul(ctx0, x, anchor_nodes), 0);
    ggml_tensor * factors = ggml_add(ctx0, g.build_lora_mm(model.lilicorr_factor_input_proj, factor_in), model.lilicorr_factor_input_proj_b);
    factors = ggml_silu(ctx0, factors);

    ggml_tensor * out = ggml_add(ctx0, g.build_lora_mm(model.lilicorr_out_head, factors), model.lilicorr_out_head_b);
    out = ggml_reshape_4d(ctx0, ggml_l2_norm(ctx0, out, hparams.lilicorr_vector_eps), factor_dim, top_k, slots, n_blocks);

    ggml_tensor * in = ggml_add(ctx0, g.build_lora_mm(model.lilicorr_in_head, factors), model.lilicorr_in_head_b);
    in = ggml_reshape_4d(ctx0, ggml_l2_norm(ctx0, in, hparams.lilicorr_vector_eps), factor_dim, top_k, slots, n_blocks);

    ggml_tensor * anchor_out = ggml_add(ctx0, g.build_lora_mm(model.lilicorr_anchor_out_head, anchor_state), model.lilicorr_anchor_out_head_b);
    anchor_out = ggml_l2_norm(ctx0, anchor_out, hparams.lilicorr_vector_eps);
    anchor_out = ggml_reshape_3d(ctx0, anchor_out, factor_dim, 1, n_blocks);

    ggml_tensor * first_in = ggml_cont(ctx0, ggml_view_4d(ctx0, in, factor_dim, top_k, 1, n_blocks,
            in->nb[1], in->nb[2], in->nb[3], 0));
    ggml_tensor * first_score = ggml_scale(ctx0,
            ggml_mul_mat(ctx0, first_in, ggml_reshape_4d(ctx0, anchor_out, factor_dim, 1, 1, n_blocks)),
            hparams.lilicorr_logit_scale);
    ggml_tensor * scores = ggml_pad(ctx0,
            ggml_reshape_3d(ctx0, first_score, top_k, 1, n_blocks), top_k * top_k - top_k, 0, 0, 0);
    if (slots > 1) {
        ggml_tensor * next = ggml_cont(ctx0, ggml_view_4d(ctx0, in, factor_dim, top_k, slots - 1, n_blocks,
                in->nb[1], in->nb[2], in->nb[3], in->nb[2]));
        ggml_tensor * previous = ggml_cont(ctx0, ggml_view_4d(ctx0, out, factor_dim, top_k, slots - 1, n_blocks,
                out->nb[1], out->nb[2], out->nb[3], 0));
        ggml_tensor * score = ggml_scale(ctx0, ggml_mul_mat(ctx0, next, previous), hparams.lilicorr_logit_scale);
        scores = ggml_concat(ctx0, scores,
                ggml_reshape_3d(ctx0, score, top_k * top_k, slots - 1, n_blocks), 1);
    }

    ggml_tensor * row = ggml_concat(ctx0, ggml_cast(ctx0, ggml_reshape_3d(ctx0, cand_run, top_k, slots, n_blocks),
            GGML_TYPE_F32), scores, 0);
    ggml_tensor * packed = ggml_pad_ext(ctx0, row, 0, n_embd - row_used, 1, 0, 0, 0, 0, 0);
    packed = ggml_reshape_2d(ctx0, packed, n_embd, n_tokens);
    g.cb(packed, "lilicorr_lattice", -1);
    res->t_h_nextn = packed;
    ggml_build_forward_expand(g.gf, packed);
}

// DFlash decoder, dual-mode by batch type:
//   * embd batch  -> fused target features: project + inject K/V into the cache.
//   * token batch -> noise-block diffusion: attend over [committed, MASK...] to generate draft tokens
template <>
llama_model_dflash::graph<false>::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_inp = hparams.n_embd_inp_enc();
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * inp_pos  = build_inp_pos();

    // optional iSWA: pick the matching attention input
    const bool use_iswa = hparams.swa_type != LLAMA_SWA_TYPE_NONE;

    llm_graph_input_attn_kv      * inp_attn      = nullptr;
    llm_graph_input_attn_kv_iswa * inp_attn_iswa = nullptr;
    if (use_iswa) {
        inp_attn_iswa = build_attn_inp_kv_iswa();
    } else {
        inp_attn = build_attn_inp_kv();
    }

    const float kq_scale = hparams.f_attention_scale != 0.0f ? hparams.f_attention_scale : 1.0f/sqrtf(float(n_embd_head));

    // drafts for M-RoPE targets use degenerate sections (temporal dim only)
    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    auto build_rope = [&](ggml_tensor * cur, ggml_tensor * pos) {
        return rope_type == GGML_ROPE_TYPE_MROPE
            ? ggml_rope_multi(ctx0, cur, pos, nullptr,
                    n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow)
            : ggml_rope_ext(ctx0, cur, pos, model.layers[0].rope_freqs,
                    n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow);
    };

    ASSERT_EMBD_OR_TOKEN(ubatch);

    // KV cache injection
    //
    // MAD-LAB: `!ubatch.token`, not just `ubatch.embd`. This dual-mode switch used to key
    // on embd alone, which was unambiguous while an embd batch could only ever be target
    // features for injection -- llama_batch_init(ctx, n_embd_enc, n_seq) allocates embd
    // and leaves token null, so an injection batch never carries ids. A services-mode
    // draft batch carries BOTH: precomputed token embeddings (because this model has no
    // embedding table of its own) AND the ids (because the driver needs them for the
    // out-of-graph Markov head). Without this guard that batch would be misrouted into
    // the injection path and the draft body would never run.
    if ((ubatch.embd || ubatch.embd_row) && !ubatch.token) {
        // MAD-LAB 2026-09-07 / upstream ggml-org#27310: FUSED encoder.
        //
        // The injection batch carries the RAW concatenated target features, n_embd_inp
        // = hparams.n_embd_inp_enc() = n_extract * dflash_hc_mult * n_embd wide, and the
        // encoder (fc + output_norm_enc, plus this fork's optional aux_norm_enc) runs
        // HERE, inside the injection graph. This is upstream's contract; the matching
        // host-side width lives in common/speculative.cpp (n_embd_inject, asserted at
        // init against llama_model_n_embd_inp_enc()) and the matching batch-side width
        // in llama_context::decode (the dflash_enc_embd branch).
        //
        // It replaces this fork's previous SPLIT contract, which ran the encoder as a
        // separate llama_encode() in common/speculative.cpp and injected its OUTPUT --
        // an n_embd-wide already-encoded row round-tripped through the host embd_nextn
        // channel, whose row width and row ORDER are re-derived per graph. That is the
        // split graph_dsv4 still uses, deliberately and separately (see graph_dsv4).
        //
        // The `!ubatch.token` guard is kept and is load-bearing here: a DSpark
        // services-mode DRAFT batch carries BOTH embd (precomputed token embeddings,
        // n_embd_inp() wide) and token ids, and must not be routed into this branch --
        // if it were, it would be read at the far wider encoder-input stride.
        auto inp = std::make_unique<llm_graph_input_embd>(n_embd_inp);

        ggml_tensor * inp_target = build_inp_target_features(*this, *inp, n_embd_inp);
        cb(inp_target, "inp_target_features", -1);

        res->add_input(std::move(inp));

        // fuse the target features through the encoder
        ggml_tensor * inp_g = build_dflash_encode(*this, model, inp_target);
        cb(inp_g, "inp_g_embeddings", -1);

        for (int il = 0; il < n_layer; ++il) {
            const auto & layer = model.layers[il];

            ggml_tensor * Kcur = build_lora_mm(layer.wk, inp_g, layer.wk_s);
            const bool shared_kv = layer.wv == nullptr;
            ggml_tensor * Vcur = shared_kv ? Kcur : build_lora_mm(layer.wv, inp_g, layer.wv_s);

            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
            Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

            Kcur = build_norm(Kcur, layer.attn_k_norm, NULL, LLM_NORM_RMS, il);
            if (shared_kv) {
                Vcur = ggml_rms_norm(ctx0, Vcur, hparams.f_norm_rms_eps);
            }
            Kcur = build_rope(Kcur, inp_pos);
            cb(Kcur, "Kcur_injected", il);
            cb(Vcur, "Vcur_injected", il);

            if (use_iswa) {
                // route each layer's K/V to its sub-cache: SWA layers -> sliding cache, full -> dense
                const bool    is_swa = hparams.is_swa(il);
                const auto  * kv     = is_swa ? inp_attn_iswa->mctx->get_swa() : inp_attn_iswa->mctx->get_base();
                ggml_tensor * k_idxs = is_swa ? inp_attn_iswa->get_k_idxs_swa() : inp_attn_iswa->get_k_idxs();
                ggml_tensor * v_idxs = is_swa ? inp_attn_iswa->get_v_idxs_swa() : inp_attn_iswa->get_v_idxs();
                // rotate K/V into the cache's rotated space
                ggml_tensor * k_rot  = is_swa ? inp_attn_iswa->self_k_rot_swa[il] : inp_attn_iswa->self_k_rot[il];
                ggml_tensor * v_rot  = is_swa ? inp_attn_iswa->self_v_rot_swa[il] : inp_attn_iswa->self_v_rot[il];
                if (k_rot) {
                    Kcur = llama_mul_mat_hadamard(ctx0, Kcur, k_rot);
                }
                if (v_rot) {
                    Vcur = llama_mul_mat_hadamard(ctx0, Vcur, v_rot);
                }
                ggml_build_forward_expand(gf, kv->cpy_k(ctx0, Kcur, k_idxs, il));
                ggml_build_forward_expand(gf, kv->cpy_v(ctx0, Vcur, v_idxs, il));
            } else {
                // rotate K/V into the cache's rotated space
                if (inp_attn->self_k_rot[il]) {
                    Kcur = llama_mul_mat_hadamard(ctx0, Kcur, inp_attn->self_k_rot[il]);
                }
                if (inp_attn->self_v_rot[il]) {
                    Vcur = llama_mul_mat_hadamard(ctx0, Vcur, inp_attn->self_v_rot[il]);
                }
                ggml_build_forward_expand(gf, inp_attn->mctx->cpy_k(ctx0, Kcur, inp_attn->get_k_idxs(), il));
                ggml_build_forward_expand(gf, inp_attn->mctx->cpy_v(ctx0, Vcur, inp_attn->get_v_idxs(), il));
            }
        }

        res->t_embd = inp_g;
        if (!cparams.embeddings_layer_inp.empty() && cparams.embeddings_layer_inp[0]) {
            res->t_layer_inp[0] = inp_g;
        }
        if (model.lilicorr_pass_hidden_proj) {
            // Expose context features for retrieval by LiliCorr
            res->t_h_nextn = inp_g;
        }

        ggml_build_forward_expand(gf, inp_g);
        return;
    }

    ggml_tensor * inp_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp_tokens);
    res->t_inp_tokens = inp_tokens;

    ggml_tensor * inp_anchor = nullptr;
    llm_graph_input_embd * inp_embd = nullptr; // MAD-LAB: services mode adds its embd input here
    if (model.lilicorr_pass_hidden_proj && ubatch.embd_state && n_tokens == (int64_t) hparams.dflash_block_size * ubatch.n_seqs_unq) {
        // LiliCorr sets inp_anchor to pass the context features to the lattice scorer
        auto inp = std::make_unique<llm_graph_input_embd_h>(n_embd, n_embd);
        inp->tokens = inp_tokens;
        inp->h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_input(inp->h);
        inp_anchor = inp->h;
        res->add_input(std::move(inp));
    } else {
        auto inp = std::make_unique<llm_graph_input_embd>(n_embd);
        inp->tokens = inp_tokens;
        inp_embd = inp.get();
        res->add_input(std::move(inp));
    }

    // MAD-LAB: token embeddings, own table or supplied by the driver.
    //
    // A sidecar DFlash/DSpark GGUF ships no token_embd of its own -- it is trained
    // against the target's embedding space and used to borrow model_other->tok_embd
    // through ctx_other. That cannot work when the target is Meta-split (-sm tensor):
    // the borrowed tensor is pre-allocated in the target's Meta buffer, and a draft
    // scheduler that does not own that buffer type cannot schedule it. Co-scheduling
    // the target's Meta backend into this context was tried and abandoned -- the meta
    // backend's split-state algebra recurses into every src and has no representation
    // for "resident on one foreign device", so mixed meta/simple graphs fail in ways
    // that get progressively harder to detect.
    //
    // Instead the driver gathers the rows through the TARGET context
    // (llama_token_embed_gather) and hands them in on the SAME ubatch that carries the
    // token ids. llm_graph_input_embd::set_input fills `tokens` and `embd` from
    // independent branches, and llama_batch_allocr propagates both independently, so a
    // dual-carry batch is well formed. We still need the token ids: the DSpark Markov
    // head conditions on them, not on the embeddings.
    //
    // MAD-LAB 2026-09-07: services mode is a DSPARK-SIDECAR-ONLY fallback. Upstream's
    // DFlash and DFlash2 heads also ship no tok_embd/output, but they borrow the
    // target's through ctx_other exactly as upstream does (see the ctx_other gate in
    // llama_context's constructor, which arms cparams.ctx_other for precisely this
    // case). Only the DSpark sidecar -- the one that carries markov_w1 -- has a target
    // that may be Meta-split, and only it needs the driver to hand in the embeddings
    // and to run the head projection out of graph. Keying services mode on "no output
    // tensor" alone stole the upstream path from every DFlash2 head and left the
    // selector lattice unbuilt.
    const bool dspark_services = model.dspark_markov_w1 != nullptr;

    ggml_tensor * tok_embd = model.tok_embd; // the table actually read (nullptr in services mode)
    ggml_tensor * inpL;
    if (tok_embd != nullptr) {
        inpL = ggml_get_rows(ctx0, tok_embd, inp_tokens);
    } else if (!dspark_services) {
        // upstream: tok_embd from the target model (shared via ctx_other)
        GGML_ASSERT(cparams.ctx_other != nullptr);
        const auto * model_other = llama_get_model(cparams.ctx_other);
        GGML_ASSERT(model_other->tok_embd != nullptr && "DFlash decoder requires the target model's token embeddings");
        // WP_DFLASH_BORROW_META: token_embd.weight is always MIRRORED under
        // split-mode tensor (see wp_dflash_borrow_meta_mirrored() above), so if
        // the target is Meta-split and the draft's own device is one of the
        // split devices, borrow that device's simple clone directly instead of
        // the raw meta tensor -- avoids the ggml-backend.cpp pre-allocated-tensor
        // abort without needing a self-contained copy of this tensor.
        // model.output_norm is always draft-owned (created a few lines above
        // this whole embedding block, non-optional), so its buffer names the
        // draft's own device.
        ggml_tensor * tok_embd_borrowed =
                wp_dflash_borrow_meta_mirrored(model_other->tok_embd, model.output_norm);
        tok_embd = tok_embd_borrowed ? tok_embd_borrowed : model_other->tok_embd;
        inpL = ggml_get_rows(ctx0, tok_embd, inp_tokens);
    } else {
        GGML_ASSERT(inp_embd != nullptr && "DSpark services mode does not combine with the LiliCorr anchor input");
        inp_embd->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_input(inp_embd->embd);
        inpL = inp_embd->embd;

        // Nothing in THIS graph consumes the ids: the embeddings arrive precomputed and
        // the Markov head that used to read the ids now runs out-of-graph. But an input
        // leaf that never reaches the graph is never seen by ggml-alloc, so it would be
        // handed to llm_graph_input_embd::set_input with a null buffer -- and set_input
        // writes `tokens` for ANY ubatch carrying ids, including the token-only probe
        // decode that common_context_can_seq_rm() runs against this context at load time
        // (tools/server/server-context.cpp). Keep the leaf in the graph so it is still
        // allocated; it stays a dead input, which costs n_tokens*4 bytes.
        //
        // The mirror case is safe by construction: on that probe the ubatch carries no
        // embd, so inp->embd is allocated but unwritten and the body computes from
        // uninitialised memory -- which is fine, because the probe only checks the
        // return code and discards the result.
        ggml_build_forward_expand(gf, inp_tokens);
    }

    if (hparams.f_embedding_scale != 0.0f) {
        inpL = ggml_scale(ctx0, inpL, hparams.f_embedding_scale);
    }
    cb(inpL, "inp_noise_embd", -1);

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * noise_norm = build_norm(inpL, layer.attn_norm, NULL, LLM_NORM_RMS, il);
        cb(noise_norm, "noise_norm", il);

        ggml_tensor * attn_dynamic = nullptr;
        if (layer.dflash_attn_conv_proj) {
            attn_dynamic = build_lora_mm(layer.dflash_attn_conv_proj, noise_norm);
            noise_norm = build_dflash2_conv(*this, noise_norm, attn_dynamic, layer.dflash_attn_conv_base, 0);
            cb(noise_norm, "attn_conv_in", il);
        }

        ggml_tensor * Qcur = build_lora_mm(layer.wq, noise_norm, layer.wq_s);
        ggml_tensor * Kcur = build_lora_mm(layer.wk, noise_norm, layer.wk_s);
        const bool shared_kv = layer.wv == nullptr;
        ggml_tensor * Vcur = shared_kv ? Kcur : build_lora_mm(layer.wv, noise_norm, layer.wv_s);

        Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens);
        Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
        Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

        Qcur = build_norm(Qcur, layer.attn_q_norm, NULL, LLM_NORM_RMS, il);
        Kcur = build_norm(Kcur, layer.attn_k_norm, NULL, LLM_NORM_RMS, il);
        if (shared_kv) {
            Vcur = ggml_rms_norm(ctx0, Vcur, hparams.f_norm_rms_eps);
        }

        Qcur = build_rope(Qcur, inp_pos);
        Kcur = build_rope(Kcur, inp_pos);
        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);

        // Softplus output gate (gated decoder block, e.g. dflash.decoder_arch =
        // "laguna"). Projected from the *pre-attention* hidden state, matching the
        // reference, and applied to the attention output before o_proj -- so wo is
        // deferred out of build_attn when a gate is present.
        ggml_tensor * gate = layer.wqkv_gate
            ? build_lora_mm(layer.wqkv_gate, noise_norm)
            : nullptr;
        if (gate) {
            cb(gate, "attn_gate_proj", il);
        }

        // cache-aware, non-causal attention
        ggml_tensor * wo_deferred = gate ? nullptr : layer.wo;

        ggml_tensor * cur = use_iswa
            ? build_attn(inp_attn_iswa, wo_deferred, NULL, NULL, Qcur, Kcur, Vcur, nullptr, layer.attn_sinks, nullptr, kq_scale, il)
            : build_attn(inp_attn,      wo_deferred, NULL, NULL, Qcur, Kcur, Vcur, nullptr, layer.attn_sinks, nullptr, kq_scale, il);

        if (gate) {
            gate = ggml_softplus(ctx0, gate);
            cb(gate, "attn_gate_softplus", il);

            const int64_t n_gate_tokens = cur->ne[1];

            if (layer.wqkv_gate->ne[1] == n_head) {
                // per-head: broadcast one scalar per head across head_dim
                cur  = ggml_reshape_3d(ctx0, cur,  n_embd_head, n_head, n_gate_tokens);
                gate = ggml_reshape_3d(ctx0, gate, 1,           n_head, n_gate_tokens);
                cur  = ggml_mul(ctx0, cur, gate);
                cur  = ggml_reshape_2d(ctx0, cur, n_embd_head * n_head, n_gate_tokens);
            } else {
                // per-element: gate spans the full attention output
                cur = ggml_mul(ctx0, cur, gate);
            }
            cb(cur, "attn_gated", il);

            cur = build_lora_mm(layer.wo, cur);
            cb(cur, "attn_o_proj", il);
        }

        if (hparams.f_attn_value_scale != 0.0f) {
            cur = ggml_scale(ctx0, cur, hparams.f_attn_value_scale);
            cb(cur, "attn_out_scaled", il);
        }

        if (attn_dynamic) {
            cur = build_dflash2_conv(*this, cur, attn_dynamic, layer.dflash_attn_conv_base, 1);
            cb(cur, "attn_conv_out", il);
        }

        if (layer.attn_post_norm) {
            cur = build_norm(cur, layer.attn_post_norm, NULL, LLM_NORM_RMS, il);
            cb(cur, "attn_post_norm", il);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpL);
        cb(ffn_inp, "ffn_inp", il);

        cur = build_norm(ffn_inp, layer.ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        ggml_tensor * ffn_dynamic = nullptr;
        if (layer.dflash_ffn_conv_proj) {
            ffn_dynamic = build_lora_mm(layer.dflash_ffn_conv_proj, cur);
            cur = build_dflash2_conv(*this, cur, ffn_dynamic, layer.dflash_ffn_conv_base, 0);
            cb(cur, "ffn_conv_in", il);
        }

        cur = build_ffn(cur,
                layer.ffn_up,   NULL, layer.ffn_up_s,
                layer.ffn_gate, NULL, layer.ffn_gate_s,
                layer.ffn_down, NULL, layer.ffn_down_s,
                NULL,
                hparams.llm_ffn_op, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        if (ffn_dynamic) {
            cur = build_dflash2_conv(*this, cur, ffn_dynamic, layer.dflash_ffn_conv_base, 1);
            cb(cur, "ffn_conv_out", il);
        }

        if (layer.ffn_post_norm) {
            cur = build_norm(cur, layer.ffn_post_norm, NULL, LLM_NORM_RMS, il);
            cb(cur, "ffn_post_norm", il);
        }

        cur = ggml_add(ctx0, cur, ffn_inp);
        if (layer.out_scale) {
            cur = ggml_mul(ctx0, cur, layer.out_scale);
        }
        cb(cur, "l_out", il);

        inpL = cur;
    }

    ggml_tensor * cur = build_norm(inpL, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);

    res->t_embd = cur;
    if (cparams.embeddings_layer_inp[0]) {
        res->t_layer_inp[0] = cur;
        cb(cur, "result_embd_capture", -1);
        ggml_build_forward_expand(gf, cur);
    }

    // MAD-LAB: services mode -- the LM head is not reachable from this context.
    //
    // A sidecar ships no output.weight and used to borrow model_other->output here.
    // Under -sm tensor that tensor lives in the target's Meta buffer, which this
    // scheduler cannot own (see the note on the embedding path above). So graph A
    // ENDS at the post-norm hidden state, which res->t_embd already exposes through
    // the ordinary embeddings output path -- no new export plumbing needed.
    //
    // The driver completes the step in two more calls:
    //   1. llama_output_project(ctx_tgt, hidden, n_tokens)  -> base logits, computed
    //      tensor-parallel on the target where the head actually lives.
    //   2. llama_dspark_markov_head(ctx_dft, base, tokens, hidden, ...) -> final
    //      logits + confidences, using the sidecar's OWN markov weights on this device.
    //
    // Splitting here is cheap because the head is ONE batched mul_mat over all block
    // positions: build_dspark_markov_head consumes res->t_logits only through
    // ggml_view_2d slices, and its argmax chain feeds ggml_get_rows(w1, prev) -- the
    // sidecar's weights -- not the head. So this costs one projection per draft step,
    // not one per block position.
    if (model.output == nullptr && dspark_services) {
        // Export through the NEXTN channel, not the embeddings one.
        //
        // res->t_embd is set just above, but reading it would mean turning on
        // cparams.embeddings, and llm_graph_context::build_pooling() gates ONLY on that
        // flag -- not on pooling_type -- so enabling it makes pooling run on this arch's
        // ENCODER graph too, which sets t_h_nextn and deliberately never sets t_embd.
        // That aborts at llama-graph.cpp:4252 on a null pooling input.
        //
        // t_h_nextn is already the channel this arch exports on (see the encoder), it is
        // gated by cparams.embeddings_nextn which the driver already enables, and in
        // services mode it is otherwise unused because the Markov head that used to write
        // it now runs out-of-graph. So the hidden state rides a path that already works.
        res->t_h_nextn = cur;

        ggml_build_forward_expand(gf, cur);
        return;
    }

    // upstream: lm_head from the target model (shared via ctx_other)
    ggml_tensor * output   = model.output;
    ggml_tensor * output_s = model.output_s;
    // An ml8 target head carries its centroids/rotation in the TARGET's registry;
    // this context's registry is the draft's and would miss it.
    const ml8_registry * output_reg = nullptr;
    if (output == nullptr) {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        const auto * model_other = llama_get_model(cparams.ctx_other);
        GGML_ASSERT(model_other->output != nullptr && "DFlash decoder requires the target model's output projection");
        output   = model_other->output;
        output_s = model_other->output_s;
        if (model_other->ml8_reg.find(output) != nullptr) {
            output_reg = &model_other->ml8_reg;
        }
    } else if (model.borrowed_head_buf != nullptr && model.ml8_reg.find(output) != nullptr) {
        // MAD-LAB: the draft's device-local copy of a Meta-split target head
        // (llama_model_localize_borrowed_head) -- its sidecars live in the draft's registry.
        output_reg = &model.ml8_reg;
    }

    // DFlash2 (selector head present) needs the full per-token logits for
    // build_dflash2_selector() below (dflash.cpp:854 asserts t_logits->ne[1] ==
    // n_tokens); only cap rows for plain DFlash1/DSpark exports, which have no
    // selector and read logits through the sampler instead. Keep this predicate
    // in lockstep with llama-context.cpp's output_reserve() cap_logit_rows.
    if (!model.dflash_selector_hidden) {
        cur = cap_lm_head_rows(cur);
    }
    if (output_reg != nullptr) {
        cur = build_ml8_or_mul_mat(ctx0, *output_reg, output, cur, &ml8_fp8b128_qrot_memo);
        if (output_s) {
            cur = ggml_mul(ctx0, cur, output_s);
        }
    } else {
        cur = build_lora_mm(output, cur, output_s);
    }

    // DFlash2 feeds these logits to the selector, so they need the target's output
    // transforms; DFlash1 and DSpark read them through the sampler instead
    if (model.dflash_selector_hidden) {
        if (hparams.f_logit_scale != 0.0f) {
            cur = ggml_scale(ctx0, cur, hparams.f_logit_scale);
        }
        if (hparams.f_final_logit_softcapping > 0.0f) {
            cur = ggml_scale(ctx0, cur, 1.0f / hparams.f_final_logit_softcapping);
            cur = ggml_tanh(ctx0, cur);
            cur = ggml_scale(ctx0, cur, hparams.f_final_logit_softcapping);
        }
    }

    // reduced-draft-vocab exports: scatter the draft logits to the target vocabulary via d2t
    if (model.d2t) {
        const int64_t n_draft_vocab = cur->ne[0];
        const int64_t n_outputs     = cur->ne[1];
        const int64_t n_vocab       = (int64_t) model.vocab.n_tokens();

        GGML_ASSERT(model.d2t->type == GGML_TYPE_I64);
        GGML_ASSERT(model.d2t->ne[0] == n_draft_vocab);

        ggml_tensor * logits = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_vocab, n_outputs), -INFINITY);
        cur = ggml_set_rows(ctx0, logits,
                ggml_reshape_3d(ctx0, cur,       1,             n_draft_vocab, n_outputs),
                ggml_reshape_3d(ctx0, model.d2t, n_draft_vocab, 1,             1));
        cur = ggml_reshape_2d(ctx0, cur, n_vocab, n_outputs);
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    // DSpark: bias the draft logits with the Markov head
    if (model.dspark_markov_w1) {
        build_dspark_markov_head(*this, model, inp_tokens);
    }

    if (model.dflash_selector_hidden) {
        build_dflash2_selector(*this, model, inp_tokens);
    } else if (model.lilicorr_pass_hidden_proj && ubatch.embd_state && n_tokens == (int64_t) hparams.dflash_block_size * ubatch.n_seqs_unq) {
        build_lilicorr_scores(*this, model, tok_embd, inp_anchor);
    }
}

// DSV4 DSpark decoder, dual-mode by batch type (see the DFlash decoder above):
//   * embd batch  -> project main_x through each stage's wkv and inject K into the ring cache
//   * token batch -> noise block through 3 full DSV4 stages (hc + MLA + MoE), markov + confidence heads
// MAD-LAB: reuse the sidecar DSV4 graph for stages embedded in the target model.
llama_model_dflash::graph_dsv4::graph_dsv4(const llm_graph_params & params,
                                           int stage_base, int n_stages) :
    llama_model_deepseek4::graph(params, no_build{}) {
    const int64_t n_embd_inp       = hparams.n_embd_inp_enc();
    GGML_UNUSED(n_embd_inp); // MAD-LAB: graph_dsv4 keeps the split-encoder contract, see below
    const int64_t n_embd_head      = hparams.n_embd_head_k();
    const int64_t n_embd_head_rope = hparams.n_rot();
    const int64_t n_embd_head_nope = n_embd_head - n_embd_head_rope;

    ggml_tensor * inp_pos = build_inp_pos();

    llm_graph_input_attn_k_iswa * inp_attn = build_attn_inp_k_iswa();
    const int n_st = n_stages > 0 ? n_stages : n_layer;

    // KV cache injection: fused target features from the encoder
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd) {
        auto inp = std::make_unique<llm_graph_input_embd>(n_embd);

        inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_input(inp->embd);

        // MAD-LAB: SPLIT-encoder contract, deliberately NOT upstream's fused one.
        //
        // This is the DS4 in-model DSpark path (arch DFLASH with dsv4_hc_mult > 0,
        // selected in build_arch_graph). Upstream #27310 fused fc + output_norm_enc into
        // BOTH dflash graphs; this fork fused it into graph<false> only. graph_dsv4 keeps
        // its own contract: the injection batch carries an ALREADY-ENCODED row, n_embd
        // wide, produced by a separate llama_encode() on the host side, and its taps are
        // collapsed to n_embd_tgt per layer rather than hc_mult-wide. The two contracts
        // are kept apart by width, not by luck -- common/speculative.cpp sizes
        // batch_inject per impl (n_embd_inject) and llama_context::decode's
        // dflash_enc_embd branch is gated on dsv4_hc_mult == 0, so a DS4 injection batch
        // is never read at the encoder-input stride. Changing either side means changing
        // all three. n_embd_inp is intentionally unused in this branch.
        ggml_tensor * inp_g = inp->embd;
        cb(inp_g, "inp_g_embeddings", -1);

        res->add_input(std::move(inp));

        for (int il = 0; il < n_st; ++il) {
            const int il_m = stage_base + il;
            const auto & layer = model.layers[il_m];

            // main-track KV: kv_norm(wkv(main_x)) with rope on the trailing dims, same
            // rope parameters as the uncompressed layers in build_attention_impl
            ggml_tensor * kv = build_lora_mm(layer.wkv, inp_g);
            kv = build_norm(kv, layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il_m);
            kv = ggml_reshape_3d(ctx0, kv, n_embd_head, 1, n_tokens);

            kv = ggml_rope_ext(ctx0, kv, inp_pos, nullptr, n_embd_head_rope, rope_type, 0,
                    freq_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            kv = ggml_rope_set_offset(kv, n_embd_head_nope);
            cb(kv, "kv_injected", il_m);

            if (inp_attn->self_k_rot_swa[il_m]) {
                kv = llama_mul_mat_hadamard(ctx0, kv, inp_attn->self_k_rot_swa[il_m]);
            }
            ggml_build_forward_expand(gf, inp_attn->mctx->get_swa()->cpy_k(ctx0, kv, inp_attn->get_k_idxs_swa(), il_m));
        }

        res->t_embd = inp_g;
        if (cparams.embeddings_layer_inp[0]) {
            res->t_layer_inp[0] = inp_g;
        }

        ggml_build_forward_expand(gf, inp_g);
        return;
    }

    // tok_embd from the target model (shared via ctx_other)
    auto * tok_embd = model.tok_embd;
    if (tok_embd == nullptr) {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        const auto * model_other = llama_get_model(cparams.ctx_other);

        GGML_ASSERT(model_other->tok_embd != nullptr && "DSpark decoder requires the target model's token embeddings");
        tok_embd = model_other->tok_embd;
    }

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    ggml_tensor * inp_tokens = inp->tokens;

    ggml_tensor * inpL = ggml_get_rows(ctx0, tok_embd, inp->tokens);
    cb(inpL, "inp_noise_embd", -1);

    res->add_input(std::move(inp));

    const int64_t hc = hparams.dsv4_hc_mult;
    inpL = ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens);
    inpL = ggml_repeat_4d(ctx0, inpL, n_embd, hc, n_tokens, 1);
    cb(inpL, "hc_init", -1);

    for (int il = 0; il < n_st; ++il) {
        const int il_m = stage_base + il;
        const auto & layer = model.layers[il_m];

        ggml_tensor * residual = inpL;
        ggml_tensor * post = nullptr;
        ggml_tensor * comb = nullptr;

        ggml_tensor * cur = build_hc_pre(inpL,
                layer.hc_attn_fn,
                layer.hc_attn_scale,
                layer.hc_attn_base,
                &post, &comb, il_m);
        cb(cur, "hc_attn_pre", il_m);

        cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il_m);
        cb(cur, "attn_norm", il_m);

        cur = build_attention(inp_attn, cur, inp_pos, il_m);

        inpL = build_hc_post(cur, residual, post, comb, il_m);
        cb(inpL, "hc_attn_post", il_m);

        residual = inpL;
        cur = build_hc_pre(inpL,
                layer.hc_ffn_fn,
                layer.hc_ffn_scale,
                layer.hc_ffn_base,
                &post, &comb, il_m);
        cb(cur, "hc_ffn_pre", il_m);

        cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il_m);
        cb(cur, "ffn_norm", il_m);

        ggml_tensor * moe_out = build_moe_ffn(cur,
                layer.ffn_gate_inp,
                layer.ffn_up_exps,
                layer.ffn_gate_exps,
                layer.ffn_down_exps,
                layer.ffn_exp_probs_b,
                n_expert, hparams.n_expert_used(),
                LLM_FFN_SILU, hparams.expert_weights_norm,
                hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func,
                il_m);
        cb(moe_out, "ffn_moe_out", il_m);

        ggml_tensor * ffn_shexp = build_ffn(cur,
                layer.ffn_up_shexp, nullptr, nullptr,
                layer.ffn_gate_shexp, nullptr, nullptr,
                layer.ffn_down_shexp, nullptr, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il_m);
        cb(ffn_shexp, "ffn_shexp", il_m);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il_m);

        inpL = build_hc_post(cur, residual, post, comb, il_m);
        cb(inpL, "l_out", il_m);
    }

    ggml_tensor * cur = build_hc_head(inpL, model.hc_head_fn, model.hc_head_scale, model.hc_head_base);
    cb(cur, "hc_head", -1);

    // confidence head input: the reference scores the pre-norm collapsed hidden state
    res->t_embd = cur;
    if (!cparams.embeddings_layer_inp.empty() && cparams.embeddings_layer_inp[0]) {
        res->t_layer_inp[0] = cur;
        cb(cur, "layer_inp", 0);
        ggml_build_forward_expand(gf, cur);
    }

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);

    // Slice to output rows BEFORE the vocab projection. Draft only needs logits
    // for the speculative block; prefill injects via the embd path (no logits).
    // Unsliced this is n_vocab * n_tokens * 4 — 1.01 GiB at 129280 x 2048 —
    // for a 3-layer head that never fills those rows.
    {
        ggml_tensor * out_ids = build_inp_out_ids();
        const int64_t nt  = n_tokens;
        const int64_t row = ggml_nelements(cur) / nt;
        GGML_ASSERT(row * nt == ggml_nelements(cur));
        cur = ggml_reshape_2d(ctx0, cur, row, nt);
        cur = ggml_get_rows(ctx0, cur, out_ids);
        cb(cur, "result_out_ids", -1);
    }

    // lm_head from the target model (shared via ctx_other)
    auto * output   = model.output;
    auto * output_s = model.output_s;
    if (output == nullptr) {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        const auto * model_other = llama_get_model(cparams.ctx_other);
        GGML_ASSERT(model_other->output != nullptr && "DSpark decoder requires the target model's output projection");
        output   = model_other->output;
        output_s = model_other->output_s;
    }

    cur = cap_lm_head_rows(cur);
    cur = build_lora_mm(output, cur, output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    if (model.dspark_markov_w1) {
        build_dspark_markov_head(*this, model, inp_tokens);
    }
    // MAD-LAB: end
}

// Mistral Large 4 DSpark, dual-mode like graph_dsv4:
// - embd batch: write latent K of target_norm(fc(features)) to the cache, no attn norm
// - token batch: decode [anchor, mask_1, ...] block, non-causal
llama_model_dflash::graph_mistral_large4::graph_mistral_large4(const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_inp        = hparams.n_embd_inp_enc();
    const int64_t kv_lora_rank      = hparams.n_lora_kv;
    const int64_t n_embd_head_k_mla = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_v_mla = hparams.n_embd_head_v_mla();
    const int64_t n_embd_head_nope  = n_embd_head_k_mla - n_rot;

    const float kq_scale = 1.0f/sqrtf(float(n_embd_head_k_mla));

    ggml_tensor * inp_pos = build_inp_pos();

    llm_graph_input_attn_k_iswa * inp_attn = build_attn_inp_k_iswa();

    // no LeRoPE in the draft
    const auto rope = [&](ggml_tensor * t) {
        return ggml_rope_ext(ctx0, t, inp_pos, nullptr, n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                ext_factor, attn_factor, beta_fast, beta_slow);
    };

    const auto build_kv = [&](ggml_tensor * x, int il) -> std::pair<ggml_tensor *, ggml_tensor *> {
        const auto & layer = model.layers[il];

        ggml_tensor * kv_cmpr_pe = ggml_mul_mat(ctx0, layer.wkv_a_mqa, x);
        cb(kv_cmpr_pe, "kv_cmpr_pe", il);

        ggml_tensor * kv_cmpr = ggml_view_2d(ctx0, kv_cmpr_pe, kv_lora_rank, n_tokens,
                ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_rot), 0);
        kv_cmpr = build_norm(kv_cmpr, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);
        kv_cmpr = ggml_reshape_3d(ctx0, kv_cmpr, kv_lora_rank, 1, n_tokens);
        cb(kv_cmpr, "kv_cmpr", il);

        ggml_tensor * k_pe = ggml_view_3d(ctx0, kv_cmpr_pe, n_rot, 1, n_tokens,
                ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_rot),
                ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_rot),
                ggml_row_size(kv_cmpr_pe->type, kv_lora_rank));
        k_pe = rope(k_pe);
        cb(k_pe, "k_pe", il);

        return { ggml_concat(ctx0, kv_cmpr, k_pe, 0), kv_cmpr };
    };

    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd || ubatch.embd_row) {
        auto inp = std::make_unique<llm_graph_input_embd>(n_embd_inp);

        ggml_tensor * inp_target = build_inp_target_features(*this, *inp, n_embd_inp);
        cb(inp_target, "inp_target_features", -1);

        res->add_input(std::move(inp));

        ggml_tensor * inp_g = build_lora_mm(model.fc, inp_target, model.fc_s);
        inp_g = build_norm(inp_g, model.output_norm_enc, nullptr, LLM_NORM_RMS, -1);
        cb(inp_g, "main_x", -1);

        for (int il = 0; il < n_layer; ++il) {
            ggml_tensor * kv = build_kv(inp_g, il).first;
            cb(kv, "kv_injected", il);

            if (inp_attn->self_k_rot_swa[il]) {
                kv = llama_mul_mat_hadamard(ctx0, kv, inp_attn->self_k_rot_swa[il]);
            }
            ggml_build_forward_expand(gf, inp_attn->mctx->get_swa()->cpy_k(ctx0, kv, inp_attn->get_k_idxs_swa(), il));
        }

        res->t_embd = inp_g;

        ggml_build_forward_expand(gf, inp_g);
        return;
    }

    auto * tok_embd = model.tok_embd;
    if (tok_embd == nullptr) {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        const auto * model_other = llama_get_model(cparams.ctx_other);
        GGML_ASSERT(model_other->tok_embd != nullptr && "DSpark decoder requires the target model's token embeddings");
        tok_embd = model_other->tok_embd;
    }

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    ggml_tensor * inp_tokens = inp->tokens;

    res->add_input(std::move(inp));

    const int64_t n_blocks     = ubatch.n_seqs_unq;
    const int64_t block_drafts = n_blocks > 0 ? n_tokens / n_blocks : 0;

    ggml_tensor * inpL;
    if (block_drafts > 0 && n_tokens % n_blocks == 0 && block_drafts <= (int64_t) hparams.dflash_block_size) {
        // slot k > 0 uses mask row k - 1
        ggml_tensor * anchors = ggml_view_2d(ctx0, inp_tokens, 1, n_blocks, (size_t) block_drafts * inp_tokens->nb[0], 0);
        anchors = ggml_get_rows(ctx0, tok_embd, ggml_cont_1d(ctx0, anchors, n_blocks));
        inpL = ggml_reshape_3d(ctx0, anchors, n_embd, 1, n_blocks);
        if (block_drafts > 1) {
            ggml_tensor * masks = ggml_view_3d(ctx0, model.dspark_mask_embd, n_embd, block_drafts - 1, 1,
                    model.dspark_mask_embd->nb[1], model.dspark_mask_embd->nb[2], 0);
            masks = ggml_repeat_4d(ctx0, ggml_cast(ctx0, masks, GGML_TYPE_F32), n_embd, block_drafts - 1, n_blocks, 1);
            inpL = ggml_concat(ctx0, inpL, masks, 1);
        }
        inpL = ggml_reshape_2d(ctx0, inpL, n_embd, n_tokens);
    } else {
        // not a draft block (e.g. graph reserve)
        inpL = ggml_get_rows(ctx0, tok_embd, inp_tokens);
    }
    cb(inpL, "inp_noise_embd", -1);

    // the whole block shares the mask row of its first query (the anchor)
    inp_attn->self_attn_mask_swa.block_uniform = true;

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        ggml_tensor * cur = build_norm(inpL, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        {
            ggml_tensor * q = ggml_mul_mat(ctx0, layer.wq, cur);
            cb(q, "q", il);

            // {n_embd_head_nope, n_tokens, n_head}
            ggml_tensor * q_nope = ggml_view_3d(ctx0, q, n_embd_head_nope, n_head, n_tokens,
                    ggml_row_size(q->type, n_embd_head_k_mla),
                    ggml_row_size(q->type, n_embd_head_k_mla) * n_head, 0);
            q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);

            // {kv_lora_rank, n_head, n_tokens}
            ggml_tensor * q_nope_absorbed = ggml_mul_mat(ctx0, layer.wk_b, q_nope);
            q_nope_absorbed = ggml_permute(ctx0, q_nope_absorbed, 0, 2, 1, 3);
            cb(q_nope_absorbed, "q_nope_absorbed", il);

            ggml_tensor * q_pe = ggml_view_3d(ctx0, q, n_rot, n_head, n_tokens,
                    ggml_row_size(q->type, n_embd_head_k_mla),
                    ggml_row_size(q->type, n_embd_head_k_mla) * n_head,
                    ggml_row_size(q->type, n_embd_head_nope));
            q_pe = rope(q_pe);
            cb(q_pe, "q_pe", il);

            ggml_tensor * Qcur = ggml_concat(ctx0, q_nope_absorbed, q_pe, 0);
            cb(Qcur, "Qcur", il);

            auto [Kcur, Vcur] = build_kv(cur, il);
            cb(Kcur, "Kcur", il);

            // apply wv_b after attn, so the K rotation is already undone
            ggml_tensor * out = build_attn(inp_attn,
                    nullptr, nullptr, nullptr,
                    Qcur, Kcur, Vcur,
                    nullptr, nullptr, nullptr,
                    kq_scale, il);
            cb(out, "attn_latent", il);

            // {kv_lora_rank, n_tokens, n_head} -> {n_embd_head_v_mla, n_tokens, n_head}
            out = ggml_reshape_3d(ctx0, out, kv_lora_rank, n_head, n_tokens);
            out = ggml_mul_mat(ctx0, layer.wv_b, ggml_permute(ctx0, out, 0, 2, 1, 3));
            out = ggml_cont_2d(ctx0, ggml_permute(ctx0, out, 0, 2, 1, 3), n_embd_head_v_mla*n_head, n_tokens);

            cur = build_lora_mm(layer.wo, out, layer.wo_s);
            cb(cur, "attn_out", il);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpL);
        cb(ffn_inp, "ffn_inp", il);

        cur = build_norm(ffn_inp, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        cur = build_ffn(cur,
                layer.ffn_up,   nullptr, nullptr,
                layer.ffn_gate, nullptr, nullptr,
                layer.ffn_down, nullptr, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        inpL = ggml_add(ctx0, cur, ffn_inp);
        cb(inpL, "l_out", il);
    }

    ggml_tensor * cur = build_norm(inpL, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    auto * output   = model.output;
    auto * output_s = model.output_s;
    if (output == nullptr) {
        GGML_ASSERT(cparams.ctx_other != nullptr);
        const auto * model_other = llama_get_model(cparams.ctx_other);
        GGML_ASSERT(model_other->output != nullptr && "DSpark decoder requires the target model's output projection");
        output   = model_other->output;
        output_s = model_other->output_s;
    }

    ggml_tensor * logits = build_lora_mm(output, cur, output_s);

    // softcap does not apply to the markov bias
    if (hparams.f_final_logit_softcapping) {
        logits = ggml_scale(ctx0, logits, 1.0f / hparams.f_final_logit_softcapping);
        logits = ggml_tanh(ctx0, logits);
        logits = ggml_scale(ctx0, logits, hparams.f_final_logit_softcapping);
    }
    cb(logits, "result_output", -1);
    res->t_logits = logits;

    if (model.dspark_markov_w1) {
        build_dspark_markov_head(*this, model, inp_tokens, cur);
    }
}

std::unique_ptr<llm_graph_context> llama_model_dflash::build_arch_graph(const llm_graph_params & params) const {
    switch (params.gtype) {
        case LLM_GRAPH_TYPE_ENCODER:
            return std::make_unique<graph<true>>(params);
        case LLM_GRAPH_TYPE_DEFAULT:
        case LLM_GRAPH_TYPE_DECODER:
            if (hparams.n_lora_kv > 0) {
                return std::make_unique<graph_mistral_large4>(params);
            }
            if (hparams.dsv4_hc_mult > 0 && hparams.dsv4_hc_single_pass) {
                // upstream's separate-GGUF V4.1 DSpark (graph_dsv41) is not carried by this fork: its graph
                // inherits upstream's deepseek41 stack. Our V4.1 DSpark head lives inside the deepseek41 GGUF.
                GGML_ABORT("DFLASH GGUF with dsv4_hc_single_pass (upstream DeepSeek-V4.1 DSpark) is not supported by this fork");
            }
            if (hparams.dsv4_hc_mult > 0) {
                return std::make_unique<graph_dsv4>(params);
            }
            return std::make_unique<graph<false>>(params);
        default:
            GGML_ABORT("invalid graph type");
    };
}
