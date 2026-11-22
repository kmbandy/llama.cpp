#include "models.h"
#include "pipeline/pipe-local-experts.h"
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "pipe-expert-dispatch-graph.h"
#include "dsv41-row-group-schedule.h"

#include <algorithm>
#include <cinttypes>
#include <cstring>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>
#include <unistd.h>
#include <sys/mman.h>

#include "ggml-hc-fuse.h"

// bad metadata must be catchable: GGML_ASSERT aborts the whole process
static void qwen4exp_require_nonzero(const llama_model_loader & ml, llm_kv kid, uint32_t value) {
    if (value == 0) {
        throw std::runtime_error(format("%s must be greater than zero, got %u", ml.llm_kv(kid).c_str(), value));
    }
}

// get_arr() copies a short array as-is, leaving a zero tail the n-gram hash silently drops
static void qwen4exp_require_arr_len(llama_model_loader & ml, llm_kv kid, uint32_t n_min) {
    uint32_t n_arr = 0;
    ml.get_arr_n(kid, n_arr, true);
    if (n_arr < n_min) {
        throw std::runtime_error(format("%s has %u entries, but at least %u are required",
                                        ml.llm_kv(kid).c_str(), n_arr, n_min));
    }
}

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // HC; low_rank is qwen4exp-specific, DeepSeek-V4 leaves it absent (full rank)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    // a count of 1 has nothing to mix: transformers configuration_qwen4_exp.py:196, vLLM
    // config.py:49 and SGLang configs/qwen4_exp.py:38 all raise on hc_count <= 1
    if (hparams.dsv4_hc_mult <= 1) {
        throw std::runtime_error(format("%s must be greater than one, got %u",
                                        ml.llm_kv(LLM_KV_HYPER_CONNECTION_COUNT).c_str(), hparams.dsv4_hc_mult));
    }
    qwen4exp_require_nonzero(ml, LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);

    // The MTP block reads the hyper-connection STREAMS, not the collapsed hidden
    // state, so the nextn read-back and common/speculative.cpp move
    // hc_count*n_embd per token rather than n_embd.
    hparams.n_embd_out_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);

    // QSA pools the indexer keys of blocks of compress_ratio cells, one block size for the whole model
    hparams.indexer_kpool = 0;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        const uint32_t r = hparams.dsv4_compress_ratios[il];
        if (r == 0) {
            continue;
        }
        if (hparams.indexer_kpool != 0 && r != hparams.indexer_kpool) {
            throw std::runtime_error(format("QSA layers must share one compress ratio, got %u and %u", hparams.indexer_kpool, r));
        }
        hparams.indexer_kpool = r;
    }
    if (hparams.indexer_kpool == 1 || (hparams.indexer_kpool > 0 && hparams.indexer_top_k % hparams.indexer_kpool != 0)) {
        throw std::runtime_error(format("QSA needs a compress ratio above 1 that divides the budget, got %u and %u",
                                        hparams.indexer_kpool, hparams.indexer_top_k));
    }
    // the reference groups the visible tokens in cache order and always keeps the tail
    // raw key, and the block's last row holds its pooled key once the block completes;
    // LLAMA_QSA_IDX_INPLACE=0 restores the raw key | pooled key rows (twice the cache) for A/B
    {
        const char * e = getenv("LLAMA_QSA_IDX_INPLACE");
        hparams.indexer_kpool_inplace = e == nullptr || e[0] != '0';
    }
    hparams.indexer_kpool_row         = hparams.indexer_kpool_inplace ? 1 : 2;
    hparams.indexer_kpool_by_order    = true;
    hparams.indexer_kpool_select_tail = true;

    // PLE n-gram hash embeddings; if the key group is absent every field stays zero
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        if (n_ple != 1) {
            // hparams holds one set of hash constants, so several PLE modules cannot be represented
            throw std::runtime_error(format("%s lists %u layers, but only one PLE layer is supported",
                                            ml.llm_kv(LLM_KV_PLE_LAYERS).c_str(), n_ple));
        }
        for (uint32_t il : ple_layers) {
            if (il >= hparams.n_layer_all) {
                throw std::runtime_error(format("PLE layer %u is out of range", il));
            }
            hparams.is_ple_impl.set(il);
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        // optional: files written before this key fall back to the EOS token
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
        qwen4exp_require_nonzero(ml, LLM_KV_PLE_CONV_KERNEL,             hparams.ple_conv_kernel);
        qwen4exp_require_nonzero(ml, LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_per_layer);

        hparams.ple_n_heads  = (hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        hparams.ple_head_dim = hparams.n_embd_per_layer;
        hparams.ple_embd_token = hparams.ple_image_token_id != 0
            ? (llama_token) hparams.ple_image_token_id
            : (llama_token) hparams.ple_eos_token_id;
        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        if (hparams.ple_n_heads == 0 || hparams.ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %u is out of range", hparams.ple_n_heads));
        }

        qwen4exp_require_arr_len(ml, LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_ngram_size);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_OFFSETS,      hparams.ple_n_heads);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_VOCAB_SIZES,  hparams.ple_n_heads);

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);

        // the file stores the head ranges as uint64, so read at that width and narrow to the int32 the gather uses
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_offsets     = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_vocab_sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, head_vocab_sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (head_vocab_sizes[h] == 0 ||
                head_offsets[h]     > INT32_MAX ||
                head_vocab_sizes[h] > INT32_MAX ||
                head_offsets[h] + head_vocab_sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = (uint32_t) head_offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) head_vocab_sizes[h];
        }
    }

    // linear attention everywhere except every full_attention_interval-th layer
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        qwen4exp_require_nonzero(ml, LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    // the PLE conv history is a row of the recurrent cache, which linear layers alone have
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_ple(i) && !hparams.is_recr(i)) {
            throw std::runtime_error(format("PLE layer %u is not a linear attention layer", i));
        }
    }

    switch (hparams.n_layer()) {
        case 48: type = LLM_TYPE_A3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

// WP_QWEN4EXP_HC_MERGE=1 (default off): when the GGUF has no hc_*_down_inject tensors, build the
// [down | inject] ML8_FP8 weight at load time from the two GGUF tensors. Off under WP_QWEN4EXP_HC_FUSE=1.
static bool qwen4exp_hc_merge_enabled() {
    const char * e = std::getenv("WP_QWEN4EXP_HC_MERGE");
    const char * f = std::getenv("WP_QWEN4EXP_HC_FUSE");
    const char * g = std::getenv("WP_HC_FUSE_GPU");
    return e != nullptr && e[0] == '1' && !(f != nullptr && f[0] == '1') && !(g != nullptr && g[0] == '1');
}

// WP_QWEN4EXP_FFN_MERGE=1 (default off): ML8 layers load the shared gate|up (FP8) and the router|shared-gate (f32)
// as one concat tensor each. Read by the loader and by the graph builders, so both agree.
static bool qwen4exp_ffn_merge_enabled() {
    const char * e = std::getenv("WP_QWEN4EXP_FFN_MERGE");
    return e != nullptr && e[0] == '1';
}

void llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    const auto nf = nextn_flags(ml, LLM_TENSOR_HC_ATTN_NORM);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // there is no output_norm: the final hyper-connection mixer carries it
    // the gammas load as [n_embd, hc] so the grouped norm multiplies them without a graph reshape
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, trunk_flags | TENSOR_ALLOW_RESHAPE);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    // flat [ple_head_dim, n_rows] gather target
    if (hparams.ple_n_heads > 0) {
        // the head ranges are what the gather indexes, so they set the minimum row count
        int64_t ple_rows = 0;
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            ple_rows = std::max(ple_rows, (int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);
        }

        // the converter pads the table; a model synthesised from metadata has no tensor to ask
        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        int64_t ple_cols = hparams.ple_head_dim;
        if (const auto * ple_w = ml.get_weight(ple_name.c_str())) {
            if (ple_w->tensor->ne[1] < ple_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the PLE head ranges (%" PRId64 ")",
                                                ple_name.c_str(), ple_w->tensor->ne[1], ple_rows));
            }
            ple_rows = ple_w->tensor->ne[1];

            // ML8_4 rows are whole 64-column blocks: ple_head_dim rounded up to a multiple of 64.
            // The graph gathers the padded row and views the first ple_head_dim columns.
            if (ple_w->tensor->type == GGML_TYPE_ML8_4) {
                const int64_t padded = (hparams.ple_head_dim + 63) / 64 * 64;
                if (ple_w->tensor->ne[0] != hparams.ple_head_dim && ple_w->tensor->ne[0] != padded) {
                    throw std::runtime_error(format("%s is ML8_4 with %" PRId64 " columns, expected %" PRId64 " or %" PRId64,
                                                    ple_name.c_str(), ple_w->tensor->ne[0], (int64_t) hparams.ple_head_dim, padded));
                }
                ple_cols = ple_w->tensor->ne[0];
            }
        }

        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                           { ple_cols, ple_rows }, TENSOR_READ_LAZY);
        // an FP8 table keeps its checkpoint bytes, so its per-tensor scale is applied after the gather
        per_layer_tok_embd_s = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "scale"), { 1 }, TENSOR_NOT_REQUIRED);
        if (per_layer_tok_embd_s && per_layer_tok_embd_s->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("%s must be F32", per_layer_tok_embd_s->name));
        }

        if (per_layer_tok_embd->type == GGML_TYPE_ML8_4) {
            // same sidecar convention as the other ml8 weights: "<tensor name without .weight>.centroids"
            ggml_tensor * centroids = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "centroids"),
                                                    { 16, ple_cols / 64 }, 0);
            // no rotation and no AWQ for a gather table
            ml8_reg.register_weight(per_layer_tok_embd, ml8_sidecars{ centroids, nullptr, nullptr });
        }
    }

    // ml8-4 sidecar registration, mirroring llama_model_qwen35::load_arch_tensors
    // (src/models/qwen35.cpp) and llama_model_qwen35moe::load_arch_tensors for the
    // routed experts. Every sidecar is TENSOR_NOT_REQUIRED and a non-ml8 weight
    // returns early, so non-ml8 GGUFs build exactly the graph they did before.
    // The forge writes, per ML8_4 weight W: W (ML8_4), W.centroids, and when the
    // rotation is kronecker W.rotation_h_a and W.rotation_meta; block_hadamard
    // weights (attn_output, ssm_out) carry only W.rotation_meta.
    auto is_ml8_sidecar_weight = [](const struct ggml_tensor * w) {
        return w && llama_ml8_is_idx_type(w->type);
    };

    auto load_ml8_sidecars = [&](
            struct ggml_tensor * weight,
            llm_tensor tensor_id,
            int il_,
            int64_t k_dim,
            struct ggml_tensor ** out_centroids,
            struct ggml_tensor ** out_rotation_h_a,
            struct ggml_tensor ** out_rotation_meta,
            struct ggml_tensor ** out_awq_scale) {
        if (!is_ml8_sidecar_weight(weight)) {
            return;
        }
        *out_centroids = create_tensor(tn(tensor_id, "centroids", il_),
                                       { llama_ml8_centroid_ne0(weight->type), k_dim / 64 }, TENSOR_NOT_REQUIRED);
        *out_awq_scale = create_tensor(tn(tensor_id, "awq_scale", il_),
                                       { k_dim }, TENSOR_NOT_REQUIRED);
        const auto * h_a_meta = ml.get_tensor_meta(tn(tensor_id, "rotation_h_a", il_).str().c_str());
        if (h_a_meta != nullptr) {
            const int64_t a = h_a_meta->ne[0];
            *out_rotation_h_a = create_tensor(tn(tensor_id, "rotation_h_a", il_),
                                              { a, a }, TENSOR_NOT_REQUIRED);
        }
        const auto * meta_meta = ml.get_tensor_meta(tn(tensor_id, "rotation_meta", il_).str().c_str());
        if (meta_meta != nullptr) {
            *out_rotation_meta = create_tensor(tn(tensor_id, "rotation_meta", il_),
                                               { 4 }, TENSOR_NOT_REQUIRED);
        }
    };

    // rotation_meta I32[4] = [a_dim, b_dim, in_features, kind_id], read straight from the
    // GGUF because load_arch_tensors runs before the backend buffers are populated
    auto read_rotation_meta = [&](llm_tensor tensor_id, int il_, int32_t (&out)[4]) -> bool {
        const std::string name = tn(tensor_id, "rotation_meta", il_).str();
        const auto * w = ml.get_weight(name.c_str());
        if (w == nullptr) {
            return false;
        }
        GGML_ASSERT(w->idx < ml.files.size());
        ml.files.at(w->idx)->seek(w->offs, SEEK_SET);
        ml.files.at(w->idx)->read_raw(out, sizeof(out));
        return true;
    };

    auto fill_rotation_meta = [&](ml8_sidecars & sc, struct ggml_tensor * rotation_meta,
                                  llm_tensor tensor_id, int il_) {
        if (rotation_meta == nullptr) {
            return;
        }
        int32_t meta[4];
        if (!read_rotation_meta(tensor_id, il_, meta)) {
            return;
        }
        const int32_t kind_id = meta[3];
        GGML_ASSERT((kind_id == GGML_ML8_ROTATION_KIND_KRONECKER_ORTH_SYLVESTER ||
                     kind_id == GGML_ML8_ROTATION_KIND_BLOCK_HADAMARD) &&
                    "rotation_meta: unrecognized kind_id");
        GGML_ASSERT((kind_id == GGML_ML8_ROTATION_KIND_KRONECKER_ORTH_SYLVESTER) == (sc.rotation_h_a != nullptr) &&
                    "rotation_meta kind_id / rotation_h_a presence mismatch");
        sc.rotation_b_dim          = meta[1];
        sc.rotation_block_hadamard = (kind_id == GGML_ML8_ROTATION_KIND_BLOCK_HADAMARD);
    };

    // dense ML8_4 weight: create its sidecars and register (weight -> sidecars) so
    // build_lora_mm routes the matmul through build_ml8_or_mul_mat. A miss is a plain mul_mat.
    auto register_ml8_weight = [&](struct ggml_tensor * weight,
                                   llm_tensor tensor_id, int il_, int64_t k_dim) {
        if (!is_ml8_sidecar_weight(weight)) {
            return;
        }
        struct ggml_tensor * centroids     = nullptr;
        struct ggml_tensor * rotation_h_a  = nullptr;
        struct ggml_tensor * rotation_meta = nullptr;
        struct ggml_tensor * awq_scale     = nullptr;
        load_ml8_sidecars(weight, tensor_id, il_, k_dim,
                          &centroids, &rotation_h_a, &rotation_meta, &awq_scale);
        ml8_sidecars sc{ centroids, rotation_h_a, awq_scale };
        fill_rotation_meta(sc, rotation_meta, tensor_id, il_);
        ml8_reg.register_weight(weight, sc);
    };

    // routed-expert ML8_4 stacks: centroids are 3D over the expert axis; rotation and
    // awq are shared per (layer, kind), so one of each per tensor (as qwen35moe)
    auto load_ml8_moe_sidecars = [&](
            struct ggml_tensor * weight,
            llm_tensor tensor_id,
            int il_,
            int64_t k_dim,
            int64_t n_expert_,
            struct ggml_tensor ** out_centroids,
            struct ggml_tensor ** out_rotation_h_a,
            struct ggml_tensor ** out_rotation_meta,
            struct ggml_tensor ** out_awq_scale) {
        if (!weight || (weight->type != GGML_TYPE_ML8_4 && weight->type != GGML_TYPE_ML8_4_SOA)) {
            return;
        }
        *out_centroids = create_tensor(tn(tensor_id, "centroids", il_),
                                       { 16, k_dim / 64, n_expert_ }, TENSOR_NOT_REQUIRED);
        *out_awq_scale = create_tensor(tn(tensor_id, "awq_scale", il_),
                                       { k_dim }, TENSOR_NOT_REQUIRED);
        const auto * h_a_meta = ml.get_tensor_meta(tn(tensor_id, "rotation_h_a", il_).str().c_str());
        if (h_a_meta != nullptr) {
            const int64_t a = h_a_meta->ne[0];
            *out_rotation_h_a  = create_tensor(tn(tensor_id, "rotation_h_a", il_),
                                               { a, a }, TENSOR_NOT_REQUIRED);
            *out_rotation_meta = create_tensor(tn(tensor_id, "rotation_meta", il_),
                                               { 4 }, TENSOR_NOT_REQUIRED);
        }
    };

    // untied ML8_4 lm_head: its own sidecars. A tied head (output == token_embd) has no
    // output.* sidecars in the GGUF and is left unregistered.
    if (output != tok_embd) {
        register_ml8_weight(output, LLM_TENSOR_OUTPUT, -1, n_embd);
    }

    auto load_block = [&](int il, int flags) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp(il) ? hparams.n_ff_exp(il) : n_ff / n_expert_used;
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        // matmuls that read the same input: try the merged [a | b] weight the converter writes, else the separate ones
        auto create_merged = [&](llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b, int64_t n_in, int64_t n_a, int64_t n_b,
                ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
            if (flags & TENSOR_SKIP) {
                const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
                create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, skip | TENSOR_SKIP_IF_VIRTUAL);
                create_tensor(tn(t_a,      "weight", il), { n_in, n_a },       skip);
                create_tensor(tn(t_b,      "weight", il), { n_in, n_b },       skip);
                return;
            }
            merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!merged && qwen4exp_hc_merge_enabled()) {
                // no GGUF merged tensor: concat the two at load (a and b are never allocated).
                // Rows padded to 16: radiance and the rdna4 GEMM need N % 16 == 0.
                const std::string name_a = tn(t_a, "weight", il).str();
                const std::string name_b = tn(t_b, "weight", il).str();
                if (ml.get_tensor_meta(name_a.c_str()) && ml.get_tensor_meta(name_b.c_str())) {
                    const std::vector<std::string> parts = { name_a, name_b };
                    merged = create_tensor(ml, tn(t_merged, "weight", il), { n_in, GGML_PAD(n_a + n_b, 16) }, flags, &parts);
                    static bool logged = false;
                    if (merged && !logged) {
                        logged = true;
                        LLAMA_LOG_INFO("%s: WP_QWEN4EXP_HC_MERGE: built %s rows %lld (%lld + %lld, padded)\n", __func__,
                                merged->name, (long long) merged->ne[1], (long long) n_a, (long long) n_b);
                    }
                    return;
                }
            }
            if (!merged) {
                a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, flags);
                b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, flags);
            }
        };

        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        if (!hparams.is_recr(il)) {
            // full attention: wq holds [q|gate] interleaved per head
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

            // fork: an MTP block converted by the fork's older converter runs dense (ratio 0) and
            // may carry no indexer, so the indexer is optional there
            const int idx_flags = flags | (il >= n_layer && hparams.dsv4_compress_ratios[il] == 0 ? TENSOR_NOT_REQUIRED : 0);
            const int64_t idx_dim = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, idx_flags);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, idx_flags);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, idx_flags);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, idx_flags);

            // ML8_4 QSA projections (the indexer projections fall back to q8_0 in the forge and stay plain).
            // Input dim is n_embd for q/k/v; wo's input is n_embd_head_k * n_head.
            register_ml8_weight(layer.wqkv, LLM_TENSOR_ATTN_QKV,  il, n_embd);
            register_ml8_weight(layer.wq,   LLM_TENSOR_ATTN_Q,    il, n_embd);
            register_ml8_weight(layer.wk,   LLM_TENSOR_ATTN_K,    il, n_embd);
            register_ml8_weight(layer.wv,   LLM_TENSOR_ATTN_V,    il, n_embd);
            register_ml8_weight(layer.wo,   LLM_TENSOR_ATTN_OUT,  il, n_embd_head_k * n_head);
        } else {
            create_merged(LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE, n_embd, key_dim * 2 + value_dim, value_dim,
                    layer.wqkv_z, layer.wqkv, layer.wqkv_gate);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, flags);
            create_merged(LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA, n_embd, n_v_heads, n_v_heads,
                    layer.ssm_beta_alpha_cat, layer.ssm_beta, layer.ssm_alpha);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, flags);

            // ML8_4 GDN projections. wqkv / wqkv_gate take n_embd; ssm_out takes value_dim.
            // ssm_beta / ssm_alpha fall back to q8_0 in the forge and are not registered.
            register_ml8_weight(layer.wqkv,      LLM_TENSOR_ATTN_QKV,  il, n_embd);
            register_ml8_weight(layer.wqkv_gate, LLM_TENSOR_ATTN_GATE, il, n_embd);
            register_ml8_weight(layer.ssm_out,   LLM_TENSOR_SSM_OUT,   il, value_dim);
        }

        if (hparams.is_ple(il)) {
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { n_embd, hc_dim }, flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { n_embd, n_embd }, flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, hc_dim }, flags);
        }

        // WP_QWEN4EXP_FFN_MERGE: an ML8 layer loads the router and the shared gate as one f32 weight
        // [router rows | shared gate row], and the shared gate|up as one FP8 weight [gate rows | up rows].
        // The parts are never allocated. Other layers keep the separate tensors.
        const auto ffn_meta_type = [&](llm_tensor t) {
            const ggml_tensor * m = ml.get_tensor_meta(tn(t, "weight", il).str().c_str());
            return m ? m->type : GGML_TYPE_COUNT;
        };
        const ggml_type gate_exps_type = ffn_meta_type(LLM_TENSOR_FFN_GATE_EXPS);
        const bool ffn_merge = !(flags & TENSOR_SKIP) && qwen4exp_ffn_merge_enabled() &&
            (gate_exps_type == GGML_TYPE_ML8_4 || gate_exps_type == GGML_TYPE_ML8_4_SOA) &&
            ffn_meta_type(LLM_TENSOR_FFN_GATE_SHEXP)     == GGML_TYPE_ML8_FP8 &&
            ffn_meta_type(LLM_TENSOR_FFN_UP_SHEXP)       == GGML_TYPE_ML8_FP8 &&
            ffn_meta_type(LLM_TENSOR_FFN_GATE_INP)       == GGML_TYPE_F32 &&
            ffn_meta_type(LLM_TENSOR_FFN_GATE_INP_SHEXP) == GGML_TYPE_F32;

        if (ffn_merge) {
            const std::vector<std::string> parts = {
                tn(LLM_TENSOR_FFN_GATE_INP,       "weight", il).str(),
                tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il).str(),
            };
            layer.ffn_gate_inp_merged = create_tensor(ml, tn(LLM_TENSOR_FFN_GATE_INP_MERGED, "weight", il),
                    { n_embd, n_expert + 1 }, flags, &parts);
        } else {
            layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        }

        // expert_flags is OURS: with expert dispatch the routed experts live
        // with the dispatch target (remote workers or the in-process provider), so the spine must not load them. The router (ffn_gate_inp)
        // and the shared expert stay resident -- only the ROUTED experts are external.
        const int expert_flags = flags | (routed_experts_external ? TENSOR_SKIP | TENSOR_NOT_REQUIRED : 0);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, expert_flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, expert_flags);

        // ML8_4 routed-expert sidecars (no-op unless the expert stacks are ml8-typed).
        // Rotation and awq are shared per (layer, kind), as in qwen35moe.
        load_ml8_moe_sidecars(layer.ffn_gate_exps, LLM_TENSOR_FFN_GATE_EXPS, il, n_embd, n_expert,
                              &layer.ffn_gate_exps_centroids, &layer.ffn_gate_exps_rotation_h_a,
                              &layer.ffn_gate_exps_rotation_meta, &layer.ffn_gate_exps_awq_scale);
        load_ml8_moe_sidecars(layer.ffn_up_exps,   LLM_TENSOR_FFN_UP_EXPS,   il, n_embd, n_expert,
                              &layer.ffn_up_exps_centroids,   &layer.ffn_up_exps_rotation_h_a,
                              &layer.ffn_up_exps_rotation_meta,   &layer.ffn_up_exps_awq_scale);
        load_ml8_moe_sidecars(layer.ffn_down_exps, LLM_TENSOR_FFN_DOWN_EXPS, il, n_ff_exp, n_expert,
                              &layer.ffn_down_exps_centroids, &layer.ffn_down_exps_rotation_h_a,
                              &layer.ffn_down_exps_rotation_meta, &layer.ffn_down_exps_awq_scale);

        if (ffn_merge) {
            const std::vector<std::string> parts = {
                tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", il).str(),
                tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", il).str(),
            };
            layer.ffn_gate_up_shexp_merged = create_tensor(ml, tn(LLM_TENSOR_FFN_GATE_UP_SHEXP_MERGED, "weight", il),
                    { n_embd, 2 * n_ff_shexp }, flags, &parts);
        } else {
            layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
            layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
            layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        }
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
    };

    for (int il = 0; il < n_layer; ++il) {
        load_block(il, trunk_flags);
    }

    // the MTP block: one full-attention QSA layer fed by [enorm(e) ; hnorm(h)_s] -> eh_proj per hc stream
    for (int il = n_layer; il < n_layer_all; ++il) {
        load_block(il, mtp_flags);

        auto & nextn = layers[il].nextn;
        nextn.eh_proj      = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,      "weight", il), { 2*n_embd, n_embd }, mtp_flags);
        nextn.enorm        = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,        "weight", il), { n_embd }, mtp_flags);
        // fork: one RMS over the WHOLE hc*n_embd row (sglang pre_fc_norm_hidden is
        // GemmaRMSNorm(hc_count*hidden_size)); the gamma loads as [n_embd, hc] for the multiply
        nextn.hnorm        = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,        "weight", il), { n_embd, hc }, mtp_flags | TENSOR_ALLOW_RESHAPE);
        // fork: optional so MTP files from the fork's older converter (no blk.N.nextn_hc_head) still
        // load; graph_mtp then falls back to the model-level mixer
        nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { n_embd, hc }, mtp_flags | TENSOR_ALLOW_RESHAPE | TENSOR_NOT_REQUIRED);
        nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, mtp_flags | TENSOR_NOT_REQUIRED);
        nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, mtp_flags | TENSOR_NOT_REQUIRED);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

// DFlash drafters read the layer inputs as [n_embd, T] rows, so collapse the streams
static ggml_tensor * hc_stream_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];

    ggml_tensor * acc = ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], s*x->nb[1]));
    }

    return ggml_scale(ctx, acc, 1.0f / (float) hc);
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
// build_hc_mix returns the mixed [n_embd, T] stream and the [hc, T] scatter weights.
// WP_QWEN4EXP_HC_FUSE=1 replaces the read chain (norm, down, inject, silu, up, mix) with
// GGML_OP_HC_READ_DOWN + GGML_OP_HC_READ_MIX for sublayer mixers (default off).
static bool qwen4exp_hc_fuse_enabled() {
    const char * e = std::getenv("WP_QWEN4EXP_HC_FUSE");
    return e != nullptr && e[0] == '1';
}

// WP_HC_FUSE_GPU=1 (default off): the same 2-op read on CUDA/HIP, for decode-sized batches
// (n_tokens <= QWEN4EXP_HC_FUSE_GPU_MAX_ROWS). Needs MT_ML8_FP8_RADIANCE=1 so the hc_down/up
// weights have an fp8a8 plane; otherwise supports_op rejects the ops and they run on CPU.
static constexpr int64_t QWEN4EXP_HC_FUSE_GPU_MAX_ROWS = 32;
static bool qwen4exp_hc_fuse_gpu_enabled() {
    const char * e = std::getenv("WP_HC_FUSE_GPU");
    return e != nullptr && e[0] == '1';
}

// WP_HC_FUSE_IMPL=radiance: the fused read's inject comes back as 2*sigmoid(...) (radiance's epilogue),
// so the graph skips its own sigmoid and scale-2 in build_hc_combine.
static bool qwen4exp_hc_inject_activated() {
    const char * e = std::getenv("WP_HC_FUSE_IMPL");
    return e != nullptr && std::strcmp(e, "radiance") == 0;
}

llama_model_qwen4exp::graph::hc_mix
llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // radiance serves prefill-sized chunks only; shorter ones keep the unfused chain (inject_activated stays off)
    const bool gpu_fuse = qwen4exp_hc_fuse_gpu_enabled() && x->ne[2] <= QWEN4EXP_HC_FUSE_GPU_MAX_ROWS;
    if ((qwen4exp_hc_fuse_enabled() || gpu_fuse) && il >= 0 && w_down && w_inject && w_up && !w_down_inject &&
        (!qwen4exp_hc_inject_activated() || x->ne[2] >= GGML_HC_FUSE_RADIANCE_MIN_ROWS)) {
        // dst [lr + hc, T]: silu(down) then the raw inject rows; the mix op reads the silu part.
        const bool act = qwen4exp_hc_inject_activated();
        ggml_tensor * down = ggml_hc_read_down(ctx0, x, w_norm, w_down, w_inject, hparams.f_norm_rms_eps, act);
        cb(down, "hc_read_down", il);
        ggml_tensor * mixed = ggml_hc_read_mix(ctx0, down, x, w_norm, w_up, hparams.f_norm_rms_eps);
        cb(mixed, "hc_mixed", il);
        const int64_t n_lo = w_up->ne[0];
        ggml_tensor * inject = ggml_view_2d(ctx0, down, hc, nt, down->nb[1], ggml_row_size(down->type, n_lo));
        cb(inject, "hc_inject", il);
        return { mixed, inject, act };
    }

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma
    // the converter folded each gamma to (1 + w)
    ggml_tensor * xn = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), w_norm);
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    ggml_tensor * lo = nullptr;
    ggml_tensor * inject = nullptr;
    if (w_down_inject) {
        // one matmul for both: the hc_down rows, then the hc_inject rows
        // rows [0, n_lo) are hc_down, then hc inject rows; a merged weight may carry pad rows past those
        const int64_t n_lo = w_up->ne[0];
        ggml_tensor * lo_inject = build_lora_mm(w_down_inject, xn);
        // scale the combined rows before the split; both lo and inject use 1/hc
        lo_inject = ggml_scale(ctx0, lo_inject, 1.0f / (float) hc);
        lo     = ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0);
        inject = ggml_view_2d(ctx0, lo_inject, hc, nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo));
        cb(inject, "hc_inject", il);
    } else {
        lo = ggml_scale(ctx0, build_lora_mm(w_down, xn), 1.0f / (float) hc);
    }
    lo = ggml_silu(ctx0, lo);
    ggml_tensor * gate = build_lora_mm(w_up, lo);
    cb(gate, "hc_gate", il);

    ggml_tensor * mixed = nullptr;
    if (cparams.fused_dsv4_hc_pre && il >= 0) {
        // sigmoid gate and mean over the streams in one op
        mixed = ggml_dsv4_hc_pre_gated(ctx0,
                ggml_reshape_3d(ctx0, xn,   n_embd, hc, nt),
                ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, mixed, il});
    } else {
        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        // collapse the streams by their mean
        mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx0, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx0, mixed, s);
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    }
    cb(mixed, "hc_mixed", il);

    if (!w_down_inject && w_inject) {
        inject = ggml_scale(ctx0, build_lora_mm(w_inject, xn), 1.0f / (float) hc);
        cb(inject, "hc_inject", il);
    }

    return { mixed, inject };
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        bool          inject_activated,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * w = inject;
    if (!inject_activated) {
        w = ggml_sigmoid(ctx0, inject);
        w = ggml_scale(ctx0, w, 2.0f);
    }

    ggml_tensor * cur = nullptr;
    if (cparams.fused_dsv4_hc_post && il >= 0) {
        // identity comb: every stream adds the same block output, scaled by its own weight
        cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, cur, il});
    } else {
        w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

        ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
        b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

        cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    }
    cb(cur, "hc_combine", il);

    return cur;
}

// fork: both constructors set up the expert-dispatch shexp split. Same gate as deepseek4:
// split issue/wait so GPU shexp overlaps the worker RPC. WP_DISPATCH_SPLIT_SHEXP=0 restores
// the combined form (finish the wait, then run shexp).
static bool qwen4exp_dispatch_split_shexp_enabled() {
    const char * e = std::getenv("WP_DISPATCH_SPLIT_SHEXP");
    return (e == nullptr) || (e[0] != '0');
}

llama_model_qwen4exp::graph::graph(const llm_graph_params & params, no_build) :
    llm_build_delta_net_base(params) {
    moe_dispatch_split_shexp = (expert_dispatch != nullptr) && qwen4exp_dispatch_split_shexp_enabled();
}

llama_model_qwen4exp::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    moe_dispatch_split_shexp = (expert_dispatch != nullptr) && qwen4exp_dispatch_split_shexp_enabled();

    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    // WP_QWEN4EXP_LAYER_CUT (Stage 3): params.layer_cut builds exactly one of
    // the 49 stages instead of the whole trunk below. build_trunk_layer/
    // build_trunk_head hold the actual per-layer/head bodies, shared verbatim
    // by both paths, so the default-off (layer_cut == false) path below is
    // untouched code, not a parallel reimplementation.
    if (params.layer_cut) {
        build_trunk_staged(hc, params.stage_il);
        return;
    }

    auto * inp = build_inp_mem_hybrid();

    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);
    ggml_build_forward_expand(gf, inpL);

    // the QSA layers share one set of k-pool inputs
    // the CUDA lightning indexer takes 32 or 64 heads, QSA has a few, so it scores with plain ops
    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_idx && hparams.indexer_kpool > 0) {
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // Rows are trimmed after the trunk instead of at the last layer when either:
    //   - the MTP head is reading the residual streams by raw token position, or
    //   - routed experts are dispatched (remote workers or the in-process provider). build_issue/build_wait size their
    //     payloads from n_tokens, so a last-layer FFN running on n_outputs rows sends a view
    //     past the end of the issue buffer and trips ggml.c:1933 on the first decode.
    const bool keep_all_rows =
        (cparams.embeddings_nextn && !cparams.embeddings_nextn_masked) ||
        expert_dispatch != nullptr;

    // the wide residual starts as hc identical copies of the embedding
    ggml_tensor * res_hc = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);
    // make sure hc_init is in the same graph split as the first layer (-sm tensor)
    ggml_build_forward_expand(gf, res_hc);

    // WP_QWEN4EXP_LAYER_CUT_TRACE diagnostic (default off, zero cost when
    // unset): mirror the staged path's per-stage boundary trace so the two
    // are directly diffable. Retaining 48 wide res_hc outputs as graph
    // outputs (protecting them from allocator reuse) is VRAM-real for a wide
    // ubatch, so this only engages for a small diagnostic prompt -- capped at
    // trace_max_tokens. llama_context::process_ubatch does the actual
    // readback+print after compute (this constructor only marks the tensors).
    static const bool wp_layer_cut_trace = [] {
        const char * e = std::getenv("WP_QWEN4EXP_LAYER_CUT_TRACE");
        return e != nullptr && e[0] == '1';
    }();
    static constexpr uint32_t trace_max_tokens = 256;
    const bool trace_this_build = wp_layer_cut_trace && (uint32_t) n_tokens <= trace_max_tokens;

    if (trace_this_build) {
        res->t_trace_layer_out.assign(n_layer, nullptr);
    }

    // WP_SPINE_ROW_GROUPS=G (2..4): G row lanes when the gate passes (nothing is built when it does not), else
    // WP_SPINE_SEQ_LANES=G (decode): G sequence lanes on the same contract, else the loop
    if (trace_this_build || (!build_trunk_row_groups(params, inp, mctx_hyb, inp_kpool, hc, res_hc) &&
                             !build_trunk_seq_lanes(params, inp, mctx_hyb, inp_kpool, hc, res_hc))) {
        for (int il = 0; il < n_layer; ++il) {
            res_hc = build_trunk_layer(inp, mctx_hyb, inp_kpool, inp_pos, inp_out_ids, hc, keep_all_rows, res_hc, il);

            if (trace_this_build) {
                // set_output protects res_hc from reuse before process_ubatch's post-compute readback
                ggml_build_forward_expand(gf, res_hc);
                ggml_set_output(res_hc);
                res->t_trace_layer_out[il] = res_hc;
            }
        }
    }

    build_trunk_head(res_hc, hc, keep_all_rows, inp_out_ids);
}

// The per-layer body: PLE, HC pre-mix, attention (recurrent or full per is_recr),
// last-layer row masking, HC combine, FFN, HC combine again. This is the semantic
// boundary the layer-cut plan cuts on (the post-FFN res_hc produced here). Called
// once per layer from the constructor, or once total from build_trunk_staged.
ggml_tensor * llama_model_qwen4exp::graph::build_trunk_layer(
        llm_graph_input_mem_hybrid * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool * inp_kpool,
        ggml_tensor * inp_pos,
        ggml_tensor * inp_out_ids,
        int64_t hc,
        bool keep_all_rows,
        ggml_tensor * res_hc,
        int il) {
    res->t_layer_inp[il] = res_hc;

    // DFlash2 layer-input tap: the drafter was trained on the COMPLETED output of layer il-1
    // (= this layer's input res_hc), averaged over the hc streams (see the capture patch,
    // hidden.unflatten(-1,(hc,hidden)).mean(-2)). The tap row is therefore the hc-mean,
    // n_embd wide, which is the width llama_context_layer_inp_size() sizes host rows to.
    // Untapped layers keep the raw 4-stream res_hc above, unchanged.
    if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
        ggml_tensor * x = res_hc->type == GGML_TYPE_F32 ? res_hc : ggml_cast(ctx0, res_hc, GGML_TYPE_F32);
        x = hc_stream_mean(ctx0, x);                             // [n_embd, n_tokens]
        cb(x, "layer_inp_hc_mean", il);
        ggml_build_forward_expand(gf, x);
        res->t_layer_inp[il] = x;
    }

    if (std::getenv("WP_PLE_TRACE") && il <= 2) {
        fprintf(stderr, "ple trace: build_trunk_layer il=%d is_ple=%d ple_n_heads=%u n_tokens=%lld\n",
            il, (int) hparams.is_ple(il), hparams.ple_n_heads, (long long) n_tokens);
    }
    // WP_PLE_SKIP=1: diagnostic -- leave the PLE block out of the graph entirely
    // (the sidecar table is still loaded). Distinguishes the block's serving
    // machinery (mmap'd CPU table, get_rows split, conv-history rs row) from
    // its arithmetic, which an all-zero table already showed to be a no-op.
    static const bool s_ple_skip = std::getenv("WP_PLE_SKIP") != nullptr;
    if (hparams.is_ple(il) && !s_ple_skip) {
        res_hc = build_ple(inp->get_recr(), mctx_hyb, res_hc, il);
    }

    hc_mix attn_mix = build_hc_mix(res_hc,
            model.layers[il].hc_attn_norm,
            model.layers[il].hc_attn_down,
            model.layers[il].hc_attn_up,
            model.layers[il].hc_attn_inject,
            model.layers[il].hc_attn_down_inject,
            il);
    ggml_tensor * cur = attn_mix.cur;

    ggml_build_forward_expand(gf, cur);

    if (hparams.is_recr(il)) {
        cur = build_layer_attn_linear(inp->get_recr(), cur, il);
    } else {
        cur = build_layer_attn(inp->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
    }

    if (il == n_layer - 1 && inp_out_ids && !keep_all_rows) {
        // everything below is per token, so drop the rows that produce no output
        cur    = ggml_get_rows(ctx0, cur,    inp_out_ids);
        attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);

        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, attn_mix.inject_activated, il);

    hc_mix ffn_mix = build_hc_mix(res_hc,
            model.layers[il].hc_ffn_norm,
            model.layers[il].hc_ffn_down,
            model.layers[il].hc_ffn_up,
            model.layers[il].hc_ffn_inject,
            model.layers[il].hc_ffn_down_inject,
            il);
    cur = ffn_mix.cur;

    cur = build_layer_ffn(cur, il);
    cb(cur, "ffn_out", il);

    res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, ffn_mix.inject_activated, il);

    // "l_last" is the layer output name that build_cvec and imatrix look for
    cb(res_hc, "l_last", il);

    return res_hc;
}

// Terminal head: h_nextn publication, output-row selection, final HC mixer (the
// output norm), embeddings, logits. No cut inside this stage.
ggml_tensor * llama_model_qwen4exp::graph::build_trunk_head(
        ggml_tensor * res_hc,
        int64_t hc,
        bool keep_all_rows,
        ggml_tensor * inp_out_ids) {
    // the MTP head reads the hc-wide residual, before the final mixer
    res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
    cb(res->t_h_nextn, "h_nextn", -1);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    // rows the last layer kept for h_nextn or for the expert dispatch are dropped here
    if (keep_all_rows && inp_out_ids) {
        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    // the final mixer is the output norm: there is no separate one
    hc_mix head_mix = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, -1);
    ggml_tensor * cur = head_mix.cur;

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur, model.output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    return cur;
}

llama_model_qwen4exp::graph_mtp::graph_mtp(const llm_graph_params & params) :
    graph(params, no_build{}) {
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "qwen4exp MTP has a single block");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int64_t hc = hparams.dsv4_hc_mult;
    GGML_ASSERT(hparams.n_embd_out() == (uint32_t) (n_embd*hc) && "qwen4exp MTP hidden width mismatch");

    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && layer.nextn.enorm && layer.nextn.hnorm &&
            "MTP block missing, load the model with MTP enabled");

    // fork: files from the fork's older converter carry no blk.N.nextn_hc_head; there the
    // model-level mixer stands in (an MTP-only file put the MTP's own mixer there)
    const bool own_head = layer.nextn.hc_head_norm != nullptr;
    GGML_ASSERT((own_head || model.hc_head_norm) && "MTP head mixer missing");

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd_out());

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd_out());

    ggml_tensor * tok_embd;
    if (ubatch.token) {
        tok_embd = ggml_get_rows(ctx0, model.tok_embd, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    ggml_tensor * h = inp->h;

    res->add_input(std::move(inp));

    auto * inp_hyb = build_inp_mem_hybrid();
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);

    // the draft memory has no recurrent layer, but its input still has to be allocated
    ggml_build_forward_expand(gf, inp_hyb->get_recr()->s_copy);

    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_hyb->get_idx() && hparams.indexer_kpool > 0) {
        GGML_ASSERT(mctx_hyb->get_idx()->get_n_kv() == mctx_hyb->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // fork: the reference norms the WHOLE hc row once (sglang qwen4_exp_mtp.py
    // pre_fc_norm_hidden = GemmaRMSNorm(hc_count*hidden_size)) and only then splits it into
    // streams; a per-stream RMS (upstream #29761) gives different activations
    ggml_tensor * h_norm = ggml_rms_norm(ctx0, h, hparams.f_norm_rms_eps);
    h_norm = ggml_mul(ctx0, ggml_reshape_3d(ctx0, h_norm, n_embd, hc, n_tokens), layer.nextn.hnorm);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e_norm = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * res_hc = build_lora_mm(layer.nextn.eh_proj, ggml_concat(ctx0, e_norm, h_norm, 0)); // [n_embd, hc, n_tokens]
    cb(res_hc, "mtp_eh_proj", il);

    hc_mix attn_mix = build_hc_mix(res_hc, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, layer.hc_attn_inject, layer.hc_attn_down_inject, il);
    ggml_tensor * cur    = attn_mix.cur;
    cur    = build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
    res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, attn_mix.inject_activated, il);

    hc_mix ffn_mix = build_hc_mix(res_hc, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject, layer.hc_ffn_down_inject, il);
    cur    = ffn_mix.cur;
    cur    = build_layer_ffn(cur, il);
    res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, ffn_mix.inject_activated, il);

    // the next draft step reads this residual as its h
    ggml_tensor * flat     = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, n_tokens);
    ggml_tensor * flat_out = inp_out_ids ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;
    res->t_h_nextn = cparams.embeddings_nextn_masked ? flat_out : flat;
    cb(res->t_h_nextn, "h_nextn", il);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    hc_mix head_mix = build_hc_mix(ggml_reshape_3d(ctx0, flat_out, n_embd, hc, flat_out->ne[1]),
            own_head ? layer.nextn.hc_head_norm : model.hc_head_norm,
            own_head ? layer.nextn.hc_head_down : model.hc_head_down,
            own_head ? layer.nextn.hc_head_up   : model.hc_head_up,
            nullptr, nullptr, il);
    cur = head_mix.cur;
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur, model.output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

// WP_QWEN4EXP_LAYER_CUT driver (Stage 3): builds exactly one stage into this
// (fresh, per-call) llm_graph_context's ctx0/gf. Shared inputs (hybrid-memory
// handle, positions, output ids) are rebuilt here every call rather than
// cached across stages -- see the "not rebound per stage" deviation in the
// Stage 3 summary. The res_hc boundary crosses stages via
// res->t_stage_in/t_stage_out, which llama_context::process_ubatch_staged
// copies through a host buffer between stage computations.
void llama_model_qwen4exp::graph::build_trunk_staged(int64_t hc, int32_t stage_il) {
    // BUGFIX 2026-09-01 (spine crash, gdb-confirmed, twice):
    // llm_graph_result::set_inputs() unconditionally binds EVERY registered
    // input object, so every input TENSOR any builder created for this stage
    // must be allocator-reachable in THIS stage's graph, whether or not this
    // stage's own compute happens to consume it. On the whole-graph path that
    // is automatic: 48 layers guarantee something downstream references each
    // input eventually. A single staged layer is not guaranteed that -- the
    // first fix here handled build_inp_mem_hybrid()'s two sides one class at
    // a time (self_k_idxs/self_v_idxs/self_kq_mask/s_copy/...), and the crash
    // promptly moved to inp_pos (llm_graph_input_pos), proving the bug is
    // structural, not per-class: ANY input the builder registers -- inp_pos,
    // inp_out_ids, PLE inputs, indexer/QSA inputs, whatever gets added later
    // -- has the same failure mode if this stage's ops don't happen to use
    // it. Fixed generically instead: sweep every tensor this llm_graph_context
    // created (ggml_get_first_tensor/ggml_get_next_tensor over ctx0, the
    // context this stage's graph lives in) and forward-expand every one that
    // carries GGML_TENSOR_FLAG_INPUT -- the exact flag ggml_set_input() sets
    // (ggml.h) and every build_inp_* helper in this file goes through
    // (build_inp_embd/build_inp_pos/build_inp_out_ids/build_inp_mem_hybrid's
    // sub-builders/build_qsa_top_k's llm_graph_input_qsa -- all create their
    // tensors via ggml_new_tensor_* + ggml_set_input(), no exceptions found).
    // Called once at the very end of this function, after every builder call
    // that might register an input has run (including the ones lazily
    // created deep inside build_trunk_layer/build_trunk_head, e.g. QSA), so
    // nothing added after an earlier sweep point could be missed.
    auto sweep_stage_inputs = [this]() {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx0); t != nullptr; t = ggml_get_next_tensor(ctx0, t)) {
            if (t->flags & GGML_TENSOR_FLAG_INPUT) {
                ggml_build_forward_expand(gf, t);
            }
        }
    };

    auto * inp = build_inp_mem_hybrid();

    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_idx && hparams.indexer_kpool > 0) {
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const bool keep_all_rows =
        (cparams.embeddings_nextn && !cparams.embeddings_nextn_masked) ||
        expert_dispatch != nullptr;

    // FIX 2b (adversarial review 2026-09-01): every non-terminal stage always
    // produces n_tokens rows (build_trunk_layer only drops rows early when
    // il == n_layer-1 && !keep_all_rows), and this stage's t_stage_in below is
    // always allocated [n_embd, hc, n_tokens] -- so the terminal stage's input
    // is only the right shape for what the last trunk stage actually wrote if
    // keep_all_rows was true THERE too. That currently holds only because
    // llama_context::layer_cut_eligible() requires expert_dispatch != nullptr
    // (llama-context.cpp), which is the same condition that makes
    // keep_all_rows true here -- two independently-written formulas that
    // happen to agree, not a single shared source of truth. Assert it rather
    // than silently mis-shape the boundary if either one ever changes alone.
    GGML_ASSERT(keep_all_rows &&
            "layer_cut requires keep_all_rows (expert_dispatch != nullptr); "
            "see llama_context::layer_cut_eligible()");

    if (stage_il == (int32_t) n_layer) {
        // terminal head stage: read the boundary the last trunk-layer stage produced
        ggml_tensor * res_hc_in = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, hc, n_tokens);
        ggml_set_input(res_hc_in);
        ggml_set_name(res_hc_in, "layer_cut_stage_in");
        res->t_stage_in = res_hc_in;

        build_trunk_head(res_hc_in, hc, keep_all_rows, inp_out_ids);
        sweep_stage_inputs();
        return;
    }

    ggml_tensor * res_hc_in;
    if (stage_il == 0) {
        // stage 0 includes embedding setup and the initial wide residual --
        // no cross-stage boundary needed for its input
        ggml_tensor * inpL = build_inp_embd(model.tok_embd);
        cb(inpL, "model.input_embed", -1);

        res_hc_in = ggml_repeat_4d(ctx0,
                ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
                n_embd, hc, n_tokens, 1);
        cb(res_hc_in, "hc_init", -1);
    } else {
        res_hc_in = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, hc, n_tokens);
        ggml_set_input(res_hc_in);
        ggml_set_name(res_hc_in, "layer_cut_stage_in");
        res->t_stage_in = res_hc_in;
    }

    // build_trunk_layer already names this via cb(res_hc, "l_last", il) --
    // leave that name alone (build_cvec/imatrix look for it), just mark it as
    // this stage's graph output
    ggml_tensor * res_hc_out = build_trunk_layer(
            inp, mctx_hyb, inp_kpool, inp_pos, inp_out_ids, hc, keep_all_rows, res_hc_in, stage_il);

    // unlike the whole-graph loop, nothing downstream in THIS stage's graph
    // depends on res_hc_out (the whole-graph path relies on the next
    // iteration's build_hc_mix, or h_nextn at the last layer, to pull it in
    // transitively) -- so it needs an explicit forward_expand or it is silently
    // dropped from gf and never computed.
    ggml_build_forward_expand(gf, res_hc_out);

    res->t_stage_out = res_hc_out;

    sweep_stage_inputs();
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    if (model.layers[il].wqkv_z) {
        // qkv and z read the same input: one matmul, then the qkv rows and the z rows
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input, model.layers[il].wqkv_gate_s);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen4exp::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    // the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated);
}

// QSA k-pool inputs, shared by the QSA layers: blocks of compress_ratio cells in sequence order, see llama_memory_hybrid_idx
// LLAMA_QSA_FUSED=1: the fused QSA ops (GGML_OP_QSA_*, ggml.h) on decode ubatches, in place, with the pool-visibility
// inputs and the flash-attention mask path. Any other graph keeps the op chains.
static bool qwen4exp_qsa_fused_enabled() {
    static const bool v = [] { const char * e = getenv("LLAMA_QSA_FUSED"); return e != nullptr && e[0] == '1'; }();
    return v;
}

// decode = below the smallest batch that takes the R4D sparse attention (LLAMA_QSA_R4D_MIN_Q, default 32)
static int64_t qwen4exp_qsa_r4d_min_q() {
    static const int64_t v = [] {
        const char * e = getenv("LLAMA_QSA_R4D_MIN_Q");
        return (int64_t) (e != nullptr && e[0] != '\0' ? atoll(e) : 32);
    }();
    return v;
}

// the index K storage of layer il as the [idx_dim, cells] view that the fused ops address by global cell row, the
// same rows as kpool_access (see llama_memory_hybrid_idx_context::get_kpool_access). Walks from a view of the
// storage (get_k) to its base tensor. nullptr when the storage is not contiguous F16 rows (the caller falls back).
static ggml_tensor * qwen4exp_qsa_idx_cache(ggml_context * ctx, const llama_kv_cache_context * mctx_idx, int32_t il) {
    ggml_tensor * k = mctx_idx->get_k(ctx, il);
    while (k->view_src != nullptr) {
        k = k->view_src;
    }
    if (k->type != GGML_TYPE_F16 || k->nb[0] != sizeof(ggml_fp16_t)) {
        return nullptr;
    }
    return ggml_view_2d(ctx, k, k->ne[0], k->ne[1]*k->ne[2], k->nb[1], 0);
}

class llama_model_qwen4exp::llm_graph_input_kpool : public llm_graph_input_i {
public:
    llm_graph_input_kpool(const llama_memory_hybrid_idx_context * mctx, uint32_t kpool) : mctx(mctx), kpool(kpool) {}
    virtual ~llm_graph_input_kpool() = default;

    void set_input(const llama_ubatch * ubatch) override {
        // every tensor written below must be allocated, which build_inp_kpool guarantees by listing it in the graph
        const struct { const char * name; const ggml_tensor * t; } written[] = {
            { "k_idxs", k_idxs }, { "pool_cells", pool_cells }, { "pool_idxs", pool_idxs },
            { "pool_mask", pool_mask }, { "pool_vis", pool_vis }, { "tail_idxs", tail_idxs },
            { "new_pool_idxs", new_pool_idxs }, { "new_pool_rep", new_pool_rep }, { "new_pool_pos", new_pool_pos },
            { "new_pool_keep", new_pool_keep }, { "fk_tok", fk_tok },
        };
        for (const auto & w : written) {
            if (w.t != nullptr && w.t->buffer == nullptr) {
                GGML_ABORT("qwen4exp k-pool input '%s' has no buffer: the graph does not list it, so set_input would write nowhere",
                           w.name);
            }
        }

        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        mctx->set_input_kpool(pool_cells, pool_idxs, pool_mask, tail_idxs, nullptr, new_pool_idxs, new_pool_rep,
                              ubatch, new_pool_pos, new_pool_keep, pool_vis);
        if (fk_tok != nullptr) {
            set_input_fused_qsa();
        }
    }

    // fused QSA (LLAMA_QSA_FUSED): for each new entry member, the token index of its cell in this ubatch (-1 for an
    // old cell), and for each entry its rep cell (-1 for a pad entry, which the fused op skips). Host buffers, see
    // set_input_kpool. The real entries are the leading ones: keep[n_new + i] is i for a real entry, n_new + i for a pad.
    void set_input_fused_qsa() {
        const int64_t n_tok = k_idxs->ne[0];
        const int64_t * kid = (const int64_t *) k_idxs->data;
        const int32_t * nidx = (const int32_t *) new_pool_idxs->data;
        const int32_t * keep = (const int32_t *) new_pool_keep->data;
        int32_t * mtok = (int32_t *) fk_tok->data;           // [4*n_new] member token indices, then [n_new] rep cells
        int32_t * frep = mtok + 4*n_new;

        const int64_t NG = n_new;
        int64_t n_real = 0;
        while (n_real < NG && keep[NG + n_real] < NG) {
            ++n_real;
        }

        std::unordered_map<int64_t, int32_t> tok_of_cell;
        tok_of_cell.reserve((size_t) n_tok);
        for (int64_t t = 0; t < n_tok; ++t) {
            tok_of_cell[kid[t]] = (int32_t) t;
        }

        for (int64_t i = 0; i < NG; ++i) {
            frep[i] = i < n_real ? keep[i] : -1;
            for (uint32_t k = 0; k < kpool; ++k) {
                int32_t tk = -1;
                if (i < n_real) {
                    const auto it = tok_of_cell.find(nidx[i*kpool + k]);
                    if (it != tok_of_cell.end()) {
                        tk = it->second;
                    }
                }
                mtok[i*kpool + k] = tk;
            }
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        bool res = true;

        res &= k_idxs->ne[0]     == params.ubatch.n_tokens;
        res &= pool_cells->ne[0] == mctx->get_n_kpool();
        res &= pool_vis ? pool_vis->ne[0] == 2*(int64_t) params.ubatch.n_tokens : pool_mask->ne[1] == params.ubatch.n_tokens;
        res &= tail_idxs->ne[1]  == params.ubatch.n_tokens;
        // the scatter mask shape follows n_kv
        res &= n_kv              == idx->get_n_kv();
        res &= n_new             == mctx->get_n_kpool_new();

        return res;
    }

    ggml_tensor * k_idxs        = nullptr; // I64 [n_tokens]
    ggml_tensor * pool_cells    = nullptr; // I32 [n_pool]         cell caching each block's pooled key
    ggml_tensor * pool_idxs     = nullptr; // I32 [kpool, n_pool]  member cells per block, n_kv sentinel for the padded blocks
    ggml_tensor * pool_mask     = nullptr; // unused here (glm5-next's host mask): see pool_vis
    ggml_tensor * pool_vis      = nullptr; // F32 [2*n_tokens]     each token's visible pools [start, end), then the ends
    ggml_tensor * pool_ramp     = nullptr; // F32 [n_pool]         0, 1, ..., n_pool - 1
    ggml_tensor * tail_idxs     = nullptr; // I32 [kpool - 1, n_tokens]
    ggml_tensor * new_pool_idxs = nullptr; // I32 [kpool, n_new]   members of the blocks to re-pool this ubatch
    ggml_tensor * new_pool_flat = nullptr; // I32 [kpool*n_new]    view of new_pool_idxs, shared by the QSA layers
    ggml_tensor * new_pool_rep  = nullptr; // I64 [n_new]          cell to write each new pooled key into
    ggml_tensor * new_pool_pos  = nullptr; // I32 [4*n_new]        M-RoPE position of each new block's first member
    // in-place rows only (indexer_kpool_inplace), null otherwise
    ggml_tensor * new_pool_keep = nullptr; // I32 [2*n_new]        rep cell, then the select row: i for a real entry, n_new + i for a pad
    ggml_tensor * new_pool_rep32 = nullptr; // I32 [n_new]         view: rep cell
    ggml_tensor * new_pool_sel   = nullptr; // I32 [n_new]         view: select row
    // LLAMA_QSA_FUSED only (decode, in place), null otherwise: see set_input_fused_qsa
    ggml_tensor * fk_tok         = nullptr; // I32 [(kpool+1)*n_new] new-token index of each member, -1 for an old cell,
                                            //                     then the rep cell of each entry, -1 for a pad

    // a row-group lane's compact fresh-pool tensors (WP_QSA_LANE_OWN_POOLS, see llm_graph_input_qwen4exp_rg_own), null
    // in every other graph: the new pools the lane owns, padded to own_M entries, see build_qsa_keys
    ggml_tensor * own_members = nullptr; // I32 [kpool*own_M]  member cells of each entry
    ggml_tensor * own_pos     = nullptr; // I32 [4*own_M]      M-RoPE positions, section-major with stride own_M
    ggml_tensor * own_rep     = nullptr; // I32 [own_M]        rep cell of each entry
    ggml_tensor * own_sel     = nullptr; // I32 [own_M]        select row: j for an owned entry, own_M + j for a pad
    int64_t       own_M       = 0;

    // a row-group lane's view (WP_SPINE_ROW_GROUPS, never registered as an input): its tokens start at row tok0 of
    // the per-token inputs (tail_idxs, pool_vis), and pool_vis holds vis_n starts before the ends (0: n_tokens)
    int64_t tok0  = 0;
    int64_t vis_n = 0;

    const llama_memory_hybrid_idx_context * mctx;
    const uint32_t kpool;
    uint32_t n_new = 0; // padded to a stable bound, never below 1
    uint32_t n_sel = 0;
    uint32_t n_kv  = 0;
};

llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool(const llama_memory_hybrid_idx_context * mctx_hyb) {
    const auto * mctx_idx = mctx_hyb->get_idx();
    GGML_ASSERT(mctx_idx != nullptr);

    const uint32_t kpool  = hparams.indexer_kpool;
    const uint32_t n_pool = mctx_hyb->get_n_kpool();

    auto inp = std::make_unique<llm_graph_input_kpool>(mctx_hyb, kpool);

    inp->k_idxs     = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    inp->pool_cells = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
    inp->pool_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
    // the [n_pool, n_tokens] visibility mask is built per query tile on the device from each token's pool range,
    // instead of a host input that grows with n_kv*n_tokens (1.5 GiB at 393k cells and ubatch 8192)
    // LLAMA_QSA_POOL_VIS=0 keeps the host mask, for A/B
    static const bool use_vis = [] {
        const char * e = getenv("LLAMA_QSA_POOL_VIS");
        return e == nullptr || e[0] != '0';
    }();
    ggml_tensor * vis_or_mask = use_vis ?
        (inp->pool_vis  = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 2*n_tokens)) :
        (inp->pool_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens));
    inp->tail_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, n_tokens);
    ggml_set_input(inp->pool_cells);
    ggml_set_input(inp->pool_idxs);
    ggml_set_input(vis_or_mask);
    ggml_set_input(inp->tail_idxs);

    // set_input fills them all, so keep them allocated even when no op reads them
    ggml_build_forward_expand(gf, inp->pool_cells);
    ggml_build_forward_expand(gf, inp->pool_idxs);
    ggml_build_forward_expand(gf, vis_or_mask);
    ggml_build_forward_expand(gf, inp->tail_idxs);

    // pool index ramp as a cumulative sum, as the dump rows in build_qsa_sel_tile: an arange has no source to split on
    inp->pool_ramp = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_pool), 1.0f)), 1.0f, -1.0f);

    inp->n_kv  = mctx_idx->get_n_kv();
    inp->n_new = mctx_hyb->get_n_kpool_new();
    // the top blocks plus the tail
    inp->n_sel = kpool*std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool) + kpool - 1;

    inp->new_pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, inp->n_new);
    ggml_set_input(inp->new_pool_idxs);
    // one view for all layers: each view of a host input is a separate upload
    inp->new_pool_flat = ggml_reshape_1d(ctx0, inp->new_pool_idxs, kpool*inp->n_new);
    // one scatter row per new pool, each a distinct rep row (see kpool_build_state)
    inp->new_pool_rep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, inp->n_new);
    ggml_set_input(inp->new_pool_rep);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*inp->n_new);
    ggml_set_input(inp->new_pool_pos);
    if (hparams.indexer_kpool_inplace) {
        inp->new_pool_keep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 2*inp->n_new);
        ggml_set_input(inp->new_pool_keep);
        // one pair of views for all layers, as new_pool_flat
        inp->new_pool_rep32 = ggml_view_1d(ctx0, inp->new_pool_keep, inp->n_new, 0);
        inp->new_pool_sel   = ggml_view_1d(ctx0, inp->new_pool_keep, inp->n_new, inp->n_new*sizeof(int32_t));
    }

    // set_input_kpool writes every one of these on every graph, but a graph only allocates the leaves it lists:
    // ggml_build_forward_expand registers a leaf (ggml.c, ggml_visit_parents_graph), and the allocator gives buffers only
    // to listed leaves. The fused QSA graph reads the flat member and pos inputs but not new_pool_rep or new_pool_keep,
    // so without these lines set_input hit a null buffer. Keep them allocated in every graph.
    ggml_build_forward_expand(gf, inp->new_pool_idxs);
    ggml_build_forward_expand(gf, inp->new_pool_rep);
    ggml_build_forward_expand(gf, inp->new_pool_pos);
    if (inp->new_pool_keep != nullptr) {
        ggml_build_forward_expand(gf, inp->new_pool_keep);
    }

    // LLAMA_QSA_FUSED: decode, in place, pool visibility (see set_input_fused_qsa)
    if (qwen4exp_qsa_fused_enabled() && n_tokens < qwen4exp_qsa_r4d_min_q() && hparams.indexer_kpool_inplace &&
        inp->pool_vis != nullptr) {
        inp->fk_tok = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t) (kpool + 1)*inp->n_new);
        ggml_set_input(inp->fk_tok);
        ggml_build_forward_expand(gf, inp->fk_tok);
    }

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

// QSA attends to the top blocks of compress_ratio cells plus the incomplete tail, like the glm5-next k-pool indexer
// a block is scored by one pooled key: the mean of its raw indexer keys, normed and rotated to its first member
llama_model_qwen4exp::graph::qsa_keys llama_model_qwen4exp::graph::build_qsa_keys(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        int                                     il) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->pool_cells->ne[0];
    const int64_t n_new   = inp_kpool->n_new;

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    const bool inplace = hparams.indexer_kpool_inplace;

    // LLAMA_QSA_FUSED: one op stores the new raw keys and the new pooled keys in the index cache and returns the indexer
    // queries (GGML_OP_QSA_POOL_QPREP). Replaces the cpy_k, the pool gather and the q prep below. Only for the decode
    // inputs, the in-place pool without own pools or row-group lanes, flash attention with the fused mask, and the
    // IMRoPE / head shape the fused kernels are written for; anything else keeps the op chain.
    // The shapes are checked here, before any op is constructed: the reason of the first refusal is logged once.
    if (qwen4exp_qsa_fused_enabled()) {
        const llama_rope_params rp = model.get_rope_params(cparams, il);
        ggml_tensor * cache = qwen4exp_qsa_idx_cache(ctx0, mctx_idx, il);   // [idx_dim, cells] f16, in place; null if not
        const int64_t idx_dim = hparams.indexer_head_size;
        const int64_t n_idx_h = hparams.indexer_n_head;
        const int64_t n_embd_head = hparams.n_embd_head_v();
        const char * why =
            inp_kpool->fk_tok == nullptr ? "no fused inputs (decode ubatch only)" :
            !inplace ? "pool not in place" :
            inp_kpool->own_sel != nullptr ? "own-pools lane" :
            inp_kpool->tok0 != 0 || inp_kpool->vis_n != 0 || rg_lane != nullptr ? "row-group lane" :
            !cparams.flash_attn ? "flash attention off" :
            !cparams.fused_top_k_mask ? "fused top-k mask off" :
            inp_kpool->pool_vis == nullptr ? "pool visibility inputs off" :
            inp_kpool->kpool != 4 ? "compress ratio != 4" :
            idx_dim != 128 || n_idx_h != 4 ? "indexer is not 4 heads x 128" :
            hparams.indexer_top_k / inp_kpool->kpool != 512 ? "indexer top_k != 2048" :
            hparams.n_head(il) != 24 || hparams.n_head_kv(il) != 2 || n_embd_head != 256 ? "attention is not 24/2 heads x 256" :
            rp.type != GGML_ROPE_TYPE_IMROPE || rp.n_rot != 64 || rp.n_offs != 0 || rp.factors != nullptr ||
                rp.freq_scale != 1.0f || rp.ext_factor != 0.0f || rp.attn_factor != 1.0f ? "rope is not IMRoPE 64, unit scale" :
            cache == nullptr || cache->ne[0] != idx_dim ? "index K storage is not F16 x 128" :
            inp_kpool->fk_tok->ne[0] != (int64_t) (inp_kpool->kpool + 1)*n_new ? "fused member/rep input has the wrong size" :
            inp_kpool->new_pool_pos->ne[0] != 4*n_new || inp_kpool->new_pool_flat->ne[0] != (int64_t) inp_kpool->kpool*n_new ? "new-pool inputs have the wrong size" :
            inp_kpool->k_idxs->ne[0] != n_tokens ? "k_idxs size != n_tokens" : nullptr;

        if (why == nullptr) {
            ggml_tensor * kraw = build_lora_mm(model.layers[il].index_k_proj, cur);   // [idx_dim, n_tokens]
            ggml_tensor * qraw = build_lora_mm(model.layers[il].index_q_proj, cur);   // [n_idx_h*idx_dim, n_tokens]
            qraw = ggml_reshape_3d(ctx0, qraw, idx_dim, n_idx_h, n_tokens);           // [idx_dim, n_idx_h, n_tokens]
            int32_t sec[4];
            for (int i = 0; i < 4; ++i) {
                sec[i] = hparams.rope_sections[i];
            }
            ggml_tensor * qout = ggml_qsa_pool_qprep(ctx0, kraw, qraw, cache, inp_kpool->k_idxs, inp_pos,
                    inp_kpool->fk_tok, inp_kpool->new_pool_flat, inp_kpool->new_pool_pos,
                    model.layers[il].index_k_norm, model.layers[il].index_q_norm,
                    (int32_t) n_new, (int32_t) n_new, rp.freq_base, rp.n_rot, sec, hparams.f_norm_rms_eps);
            cb(qout, "indexer_qout", il);

            qsa_keys keys;
            keys.pooled = cache;   // the score op reads the pooled rows from the same in-place cache
            keys.q      = qout;
            return keys;
        }

        static bool s_refusal_logged = false;
        if (!s_refusal_logged) {
            s_refusal_logged = true;
            LLAMA_LOG_WARN("%s: LLAMA_QSA_FUSED=1 but layer %d uses the op chain: %s\n", __func__, il, why);
        }
    }

    // cache rows store the raw key (pooling precedes norm and rotation, so it gets neither), then either a pooled
    // slot beside it or, in place, the block's last row is overwritten by its pooled key once the block completes
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    cb(k_raw, "indexer_k_raw", il);

    ggml_tensor * packed = nullptr;
    if (inplace) {
        packed = ggml_reshape_3d(ctx0, k_raw, idx_dim, 1, n_tokens);
    } else {
        ggml_tensor * pzero = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, idx_dim, n_tokens), 0.0f);
        packed = ggml_reshape_3d(ctx0, ggml_concat(ctx0, k_raw, pzero, 0), 2*idx_dim, 1, n_tokens);
    }
    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, packed, inp_kpool->k_idxs, il));

    // the raw keys and the persistent pooled slots, see llama_memory_hybrid_idx::mem_idx_stale
    auto kpool_cache = mctx_hyb->get_kpool_access(ctx0, il, idx_dim);

    // a row-group lane with WP_QSA_LANE_OWN_POOLS pools only the fresh pools it owns: the compact tensors of
    // llm_graph_input_qwen4exp_rg_own, whose entries are the same pools with the same member cells and positions
    const bool own = inplace && inp_kpool->own_sel != nullptr;
    const int64_t n_fresh = own ? inp_kpool->own_M : n_new;

    // pool only the blocks this ubatch completes or regroups
    ggml_tensor * rows = kpool_cache.gather_key_gate(own ? inp_kpool->own_members : inp_kpool->new_pool_flat);
    rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, n_fresh);

    // mean over the members; kpool is small, so summing slices beats a transpose plus sum_rows
    ggml_tensor * pooled_new = nullptr;
    for (int64_t i = 0; i < kpool; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_fresh, rows->nb[2], i*rows->nb[1]);
        pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice) : ggml_cont(ctx0, slice);
    }
    pooled_new = ggml_scale(ctx0, pooled_new, 1.0f/(float) kpool);
    pooled_new = build_norm(pooled_new, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);

    pooled_new = ggml_reshape_3d(ctx0, pooled_new, idx_dim, 1, n_fresh);
    pooled_new = build_rope(pooled_new, own ? inp_kpool->own_pos : inp_kpool->new_pool_pos, il);
    pooled_new = ggml_reshape_2d(ctx0, pooled_new, idx_dim, n_fresh);
    cb(pooled_new, "indexer_pool_k_new", il);

    // scatter the fresh pooled keys into their rep rows, then gather all n_pool of them by cell:
    // the older pools come from the rows earlier ubatches wrote
    if (inplace) {
        // a pad entry's row holds a live raw key or pooled key, so it must be written back unchanged:
        // pick, per entry, the fresh pooled key or the row's current content (an exact f16 -> f32 -> f16 round trip)
        ggml_tensor * old = kpool_cache.gather_pooled(own ? inp_kpool->own_rep : inp_kpool->new_pool_rep32);  // [idx_dim, n_fresh]
        ggml_tensor * both = ggml_concat(ctx0, pooled_new, old, 1);                                          // [idx_dim, 2*n_fresh]
        pooled_new = ggml_get_rows(ctx0, both, own ? inp_kpool->own_sel : inp_kpool->new_pool_sel);          // [idx_dim, n_fresh]
    }
    ggml_build_forward_expand(gf, kpool_cache.scatter_pooled(pooled_new, own ? inp_kpool->own_rep : inp_kpool->new_pool_rep));
    if (own) {
        // WP_QSA_LANE_OWN_POOLS: the parent k-pool inputs are no longer read by this lane's graph, but their host data
        // is still filled by set_input_kpool and read by the lane's rg_own input. A no-op view keeps each allocated.
        ggml_tensor * keep_alive[] = {
            inp_kpool->new_pool_flat, inp_kpool->new_pool_pos, inp_kpool->new_pool_rep32, inp_kpool->new_pool_rep,
            inp_kpool->new_pool_sel, inp_kpool->new_pool_idxs, inp_kpool->new_pool_keep,
        };
        for (ggml_tensor * t : keep_alive) {
            if (t != nullptr) {
                ggml_build_forward_expand(gf, ggml_view_1d(ctx0, t, 1, 0));
            }
        }
    }
    ggml_tensor * pooled = kpool_cache.gather_pooled(inp_kpool->pool_cells);
    pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
    cb(pooled, "indexer_k", il);

    ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj, cur);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = build_rope(q, inp_pos, il);
    cb(q, "indexer_q", il);

    qsa_keys keys;
    keys.pooled = pooled;
    keys.q      = q;
    return keys;
}

// The selection of tokens [t0, t0 + nt) of the ubatch. Prefill scores and masks one query tile at a time, so the
// [n_pool, nt] scores and the [n_kv, nt] mask stay a tile wide instead of growing with the ubatch.
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel_tile(
        llm_graph_input_kpool * inp_kpool,
        const qsa_keys &        keys,
        int64_t                 t0,
        int64_t                 nt,
        int                     il,
        bool                    as_idx) {
    if (keys.q->op == GGML_OP_QSA_POOL_QPREP) {
        // LLAMA_QSA_FUSED (see build_qsa_keys): the score and the masked top-k are one op each over the decode ubatch
        GGML_ASSERT(!as_idx && t0 == 0 && nt == n_tokens && inp_kpool->tok0 == 0);
        ggml_tensor * score = ggml_qsa_score(ctx0, keys.pooled, inp_kpool->pool_cells, keys.q, inp_kpool->pool_vis,
                (int32_t) inp_kpool->pool_cells->ne[0]);
        cb(score, "indexer_score", il);
        ggml_tensor * sel = ggml_qsa_select_mask(ctx0, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs,
                (int32_t) inp_kpool->n_kv);
        cb(sel, "indexer_sel", il);
        return sel;
    }

    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->pool_cells->ne[0];

    ggml_tensor * pooled    = keys.pooled;
    ggml_tensor * q         = keys.q;
    ggml_tensor * tail_idxs = inp_kpool->tail_idxs;
    // a row-group lane indexes the per-token inputs from its first row (tok0); q is the lane's own
    const int64_t ta    = inp_kpool->tok0 + t0;
    const int64_t vis_n = inp_kpool->vis_n > 0 ? inp_kpool->vis_n : n_tokens;
    if (nt != n_tokens) {
        q = ggml_view_3d(ctx0, q, idx_dim, n_idx_h, nt, q->nb[1], q->nb[2], t0*q->nb[2]);
    }
    if (nt != tail_idxs->ne[1]) {
        tail_idxs = ggml_view_2d(ctx0, tail_idxs, tail_idxs->ne[0], nt, tail_idxs->nb[1], ta*tail_idxs->nb[1]);
    }

    // pool p is visible to token i iff start_i <= p < end_i. With c = start + end - 1 and w = end - start, that is
    // |2p - c| < w, i.e. w - |2p - c| >= 1 (all integers, exact in f32): 0 where visible, -inf elsewhere, as f16
    ggml_tensor * pool_mask = nullptr;
    if (inp_kpool->pool_vis == nullptr) {
        GGML_ASSERT(inp_kpool->tok0 == 0 && "a row-group lane needs the pool_vis inputs");
        pool_mask = inp_kpool->pool_mask;
        if (nt != n_tokens) {
            pool_mask = ggml_view_2d(ctx0, pool_mask, pool_mask->ne[0], nt, pool_mask->nb[1], t0*pool_mask->nb[1]);
        }
    } else {
        const size_t esz = ggml_element_size(inp_kpool->pool_vis);
        ggml_tensor * vs = ggml_view_2d(ctx0, inp_kpool->pool_vis, 1, nt, esz, ta*esz);
        ggml_tensor * ve = ggml_view_2d(ctx0, inp_kpool->pool_vis, 1, nt, esz, (vis_n + ta)*esz);
        ggml_tensor * c  = ggml_scale_bias(ctx0, ggml_add(ctx0, vs, ve), 1.0f, -1.0f);   // [1, nt]
        ggml_tensor * w  = ggml_sub(ctx0, ve, vs);                                        // [1, nt]
        ggml_tensor * x  = ggml_repeat_4d(ctx0, ggml_scale(ctx0, inp_kpool->pool_ramp, 2.0f), n_pool, nt, 1, 1);
        ggml_tensor * d  = ggml_abs(ctx0, ggml_sub(ctx0, x, c));                          // |2p - c|
        ggml_tensor * v  = ggml_clamp(ctx0, ggml_scale_bias(ctx0, ggml_sub(ctx0, d, w), -1.0f, 0.0f), 0.0f, 1.0f);
        pool_mask = ggml_cast(ctx0, ggml_log(ctx0, v), GGML_TYPE_F16);                    // [n_pool, nt]
        cb(pool_mask, "indexer_pool_mask", il);
    }

    // the reference sums the rectified head scores unweighted, scaled by 1/sqrt(head_dim),
    // which is the lightning indexer with every head weight set to that scale
    ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, nt), 1.0f/sqrtf((float) idx_dim));
    ggml_tensor * score = ggml_lightning_indexer(ctx0, q, pooled, weights, pool_mask); // [n_pool, nt]
    res->add_fused_node({LLM_FUSED_OP_LIGHTNING_INDEXER, score, il});
    cb(score, "indexer_score", il);

    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);
    ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool); // [n_top_pool, nt], unordered
    cb(top_k, "indexer_top_k", il);

    // flash attention requires an f16 mask
    const ggml_type type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    // keep the cells of the live picked pools and the tail, -inf elsewhere
    // all retained cells are in the token's sequence, so the kq_mask is not needed
    if (cparams.fused_top_k_mask && !as_idx) {
        GGML_ASSERT(kpool*n_top_pool + tail_idxs->ne[0] == inp_kpool->n_sel);

        ggml_tensor * keep = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, type_mask, inp_kpool->n_kv), 0.0f);
        ggml_tensor * sel  = ggml_top_k_mask(ctx0, keep, top_k, score, inp_kpool->pool_idxs, tail_idxs); // [n_kv, nt]
        res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, sel, il});
        cb(sel, "indexer_sel", il);

        return sel;
    }

    // the top blocks, then the incomplete tail with n_kv for missing cells
    ggml_tensor * sel_idx = ggml_get_rows(ctx0, inp_kpool->pool_idxs,
            ggml_reshape_1d(ctx0, top_k, n_top_pool*nt)); // [kpool, n_top_pool*nt]
    sel_idx = ggml_reshape_2d(ctx0, sel_idx, kpool*n_top_pool, nt);
    sel_idx = ggml_concat(ctx0, sel_idx, tail_idxs, 0);
    const int64_t n_sel = sel_idx->ne[0];
    GGML_ASSERT(n_sel == inp_kpool->n_sel);

    if (as_idx) {
        // a picked pool is live when visible (a visible score is a rectified sum >= 0, an invisible one -inf);
        // a dead pool's cells become -1, live = 1 keeps the cell: idx*live + (live - 1)
        ggml_tensor * top_score = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, n_pool, nt), top_k); // [1, n_top_pool, nt]
        ggml_tensor * live_pool = ggml_clamp(ctx0, ggml_scale_bias(ctx0, top_score, 1.0f, 1.0f), 0.0f, 1.0f);
        live_pool = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, live_pool, kpool, n_top_pool, nt, 1), kpool*n_top_pool, nt);
        ggml_tensor * live = ggml_concat(ctx0, live_pool,
                ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, tail_idxs->ne[0], nt), 1.0f), 0); // [n_sel, nt]
        ggml_tensor * idx_f = ggml_cast(ctx0, sel_idx, GGML_TYPE_F32);
        idx_f = ggml_add(ctx0, ggml_mul(ctx0, idx_f, live), ggml_scale_bias(ctx0, live, 1.0f, -1.0f));
        ggml_tensor * idx = ggml_cast(ctx0, idx_f, GGML_TYPE_I32);
        cb(idx, "indexer_sel_idx", il);
        return idx;
    }

    ggml_build_forward_expand(gf, sel_idx);

    // TODO: figure out to reduce the large copmute buffer that this creates

    // scatter zeros for the selected cells into an all -inf row, each dead slot into its own dump row n_kv + slot
    // seeding from sel_idx ties the scatter storage lifetime to this layer
    const int64_t n_kv = inp_kpool->n_kv;

    ggml_tensor * mask_all = ggml_new_tensor_4d(ctx0, type_mask, n_kv + n_sel, 1, 1, 1);
    mask_all = ggml_fill(ctx0, mask_all, -INFINITY);
    mask_all = ggml_repeat_4d(ctx0, mask_all, n_kv + n_sel, nt, 1, 1);
    mask_all = ggml_reshape_3d(ctx0, mask_all, 1, n_kv + n_sel, nt);

    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, type_mask, n_sel, 1, 1, 1);
    zeros = ggml_fill(ctx0, zeros, 0.0f);
    zeros = ggml_repeat_4d(ctx0, zeros, n_sel, nt, 1, 1);
    zeros = ggml_reshape_3d(ctx0, zeros, 1, n_sel, nt);

    // live slots address disjoint cells, but padded pools and missing tail cells share the n_kv sentinel, and
    // top_k fills a short selection with invisible pools that can overlap the tail, so the scatter would write
    // some cells from several threads: map every dead slot to its own dump row, idx = dump + live*(idx - dump)
    // a picked pool is live when visible: a visible score is a rectified sum >= 0, an invisible one is -inf
    ggml_tensor * top_score = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, n_pool, nt), top_k); // [1, n_top_pool, nt]
    ggml_tensor * live_pool = ggml_clamp(ctx0, ggml_scale_bias(ctx0, top_score, 1.0f, 1.0f), 0.0f, 1.0f);
    live_pool = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, live_pool, kpool, n_top_pool, nt, 1), kpool*n_top_pool, nt);
    // a tail cell is live unless it is the n_kv sentinel
    ggml_tensor * live_tail = ggml_cast(ctx0, tail_idxs, GGML_TYPE_F32);
    live_tail = ggml_clamp(ctx0, ggml_scale_bias(ctx0, live_tail, -1.0f, (float) n_kv), 0.0f, 1.0f);
    ggml_tensor * live = ggml_concat(ctx0, live_pool, live_tail, 0); // [n_sel, nt]

    // dump rows n_kv + slot as a cumulative sum: the meta backend cannot split an arange, which has no source
    ggml_tensor * dump  = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ggml_fill(ctx0, live, 1.0f)), 1.0f, (float) (n_kv - 1));
    ggml_tensor * idx_f = ggml_cast(ctx0, sel_idx, GGML_TYPE_F32);
    idx_f   = ggml_add(ctx0, ggml_mul(ctx0, ggml_sub(ctx0, idx_f, dump), live), dump);
    sel_idx = ggml_cast(ctx0, idx_f, GGML_TYPE_I32);

    ggml_tensor * sel = ggml_set_rows(ctx0, mask_all, zeros, ggml_reshape_3d(ctx0, sel_idx, n_sel, nt, 1));

    sel = ggml_view_2d(ctx0, sel, n_kv, nt, sel->nb[2], 0);
    sel = ggml_cont(ctx0, sel);
    cb(sel, "indexer_sel", il);

    return sel;
}

// Dense GQA self-attention over the cells that the QSA mask keeps.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        llm_graph_input_kpool *   inp_kpool,
        const qsa_keys &          keys,
        float                     kq_scale,
        int                       il) {
    const int64_t n_sel = inp_kpool->n_sel;

    // rotate q/k/v before they reach a quantized cache, as the dense path does. the indexer
    // has already scored with its own query in build_qsa_keys, so the selection is unaffected.
    if (inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
    }

    if (inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    // decode sequence lanes: a lane over a slice of the ubatch's streams attends over just its own streams of K/V.
    // The op_params (the turbo-fp8 centroid LUT pointers) are copied over from the cache views, see llama-kv-cache.cpp.
    if (rg_lane != nullptr && rg_lane->nstrm > 0) {
        GGML_ASSERT(rg_lane->strm0 >= 0 && rg_lane->strm0 + rg_lane->nstrm <= k->ne[3]);
        GGML_ASSERT(rg_lane->strm0 + rg_lane->nstrm <= v->ne[3]);

        ggml_tensor * k_lane = ggml_view_4d(ctx0, k, k->ne[0], k->ne[1], k->ne[2], rg_lane->nstrm,
                k->nb[1], k->nb[2], k->nb[3], rg_lane->strm0*k->nb[3]);
        memcpy(k_lane->op_params, k->op_params, sizeof(k->op_params));
        ggml_format_name(k_lane, "%s-lane", k->name);
        k = k_lane;

        ggml_tensor * v_lane = ggml_view_4d(ctx0, v, v->ne[0], v->ne[1], v->ne[2], rg_lane->nstrm,
                v->nb[1], v->nb[2], v->nb[3], rg_lane->strm0*v->nb[3]);
        memcpy(v_lane->op_params, v->op_params, sizeof(v->op_params));
        ggml_format_name(v_lane, "%s-lane", v->name);
        v = v_lane;
    }

    // TurboQuant: K is WHT-rotated at store (set-rows) and build_attn_mha un-rotates the
    // output, so Q must be forward-rotated here exactly as the build_attn wrappers do.
    // This path bypasses those wrappers; without this the KQ dot runs rotated-K against
    // an unrotated Q (same defect as the 2026-08-03 DS4 turbo4 fix).
    if (k->type == GGML_TYPE_TURBO3_0 || k->type == GGML_TYPE_TURBO4_0 || k->type == GGML_TYPE_TURBO2_0) {
        if (q->ne[0] % 128 != 0) {
            const int64_t pad = ((q->ne[0] + 127) / 128) * 128 - q->ne[0];
            q = ggml_pad(ctx0, q, pad, 0, 0, 0);
        }
        if (!ggml_is_contiguous(q)) { q = ggml_cont(ctx0, q); }
        ggml_tensor * innerq_scale = mctx_cur->get_turbo_innerq_scale_inv();
        q = ggml_turbo_wht(ctx0, q, 0, 0, innerq_scale);  // 0 = forward, 0 = auto group size
        cb(q, "q_turbo_rot", il);
    }

    // the selection replaces the kq_mask. Prefill runs it a query tile at a time: the scores, the [n_kv, nt] mask and
    // the attention scratch of one tile are freed before the next tile's are allocated, so they no longer scale with
    // the ubatch. Tiles are a split of independent query rows over the same K/V, so the numerics are unchanged.
    // Several streams keep the single pass: their tokens are interleaved per stream in the mask.
    const int64_t n_stream = k->ne[3];
    static const int64_t q_tile = [] {
        const char * e = getenv("LLAMA_QSA_Q_TILE");
        const long long v = e != nullptr && e[0] != '\0' ? atoll(e) : 512;
        return (int64_t) (v > 0 ? v : INT64_MAX);
    }();
    const int64_t nt_tile = n_stream == 1 ? std::min<int64_t>(q_tile, n_tokens) : n_tokens;

    // ml8_4_kv: radiance's per-query sparse attention on the vendored R4D kernel (LLAMA_QSA_R4D=0 keeps flash attn
    // over the selection mask; LLAMA_QSA_R4D_MIN_Q is the smallest batch that takes it, default 32: decode stays on
    // the flash-attn vec kernel)
    static const bool    qsa_r4d       = [] { const char * e = getenv("LLAMA_QSA_R4D"); return e == nullptr || e[0] != '0'; }();
    static const int64_t qsa_r4d_min_q = [] { const char * e = getenv("LLAMA_QSA_R4D_MIN_Q"); return (int64_t) (e != nullptr && e[0] != '\0' ? atoll(e) : 32); }();
    const bool use_r4d_sel = qsa_r4d && k->type == GGML_TYPE_TURBO4_FP8_BS256 && v->type == GGML_TYPE_TURBO4_FP8_BS256 &&
                             n_tokens >= qsa_r4d_min_q;

    ggml_tensor * cur = nullptr;
    for (int64_t t0 = 0; t0 < n_tokens; t0 += nt_tile) {
        const int64_t nt = std::min<int64_t>(nt_tile, n_tokens - t0);

        ggml_tensor * q_t = nt == n_tokens ? q :
            ggml_view_3d(ctx0, q, q->ne[0], q->ne[1], nt, q->nb[1], q->nb[2], t0*q->nb[2]);

        ggml_tensor * out = nullptr;
        if (use_r4d_sel) {
            // radiance's QSA attention: every query a row of its own selected cells (ggml_flash_attn_ext_sel,
            // R4D gqa 12 decode kernel on the ml8_4_kv cache), no mask
            ggml_tensor * sel_idx = build_qsa_sel_tile(inp_kpool, keys, t0, nt, il, true);
            GGML_ASSERT(nt % n_stream == 0);
            ggml_tensor * q4 = ggml_view_4d(ctx0, q_t, q_t->ne[0], q_t->ne[1], nt/n_stream, n_stream,
                    q_t->nb[1], q_t->nb[2], q_t->nb[2]*(nt/n_stream), 0);
            q4 = ggml_permute(ctx0, q4, 0, 2, 1, 3);
            const void * lut_k = nullptr;
            const void * lut_v = nullptr;
            memcpy(&lut_k, k->op_params, sizeof(lut_k));
            memcpy(&lut_v, v->op_params, sizeof(lut_v));
            out = ggml_flash_attn_ext_sel(ctx0, q4, ggml_permute(ctx0, k, 0, 2, 1, 3), ggml_permute(ctx0, v, 0, 2, 1, 3),
                    sel_idx, kq_scale);
            memcpy((char *) out->op_params + 32, &lut_k, sizeof(lut_k));
            memcpy((char *) out->op_params + 40, &lut_v, sizeof(lut_v));
            out = ggml_reshape_2d(ctx0, out, out->ne[0]*out->ne[1], nt);
        } else {
            ggml_tensor * sel = build_qsa_sel_tile(inp_kpool, keys, t0, nt, il);
            GGML_ASSERT(sel->ne[0] == k->ne[2] && sel->ne[1] % n_stream == 0);
            sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1]/n_stream, 1, n_stream);
            cb(sel, "kq_mask_qsa", il);

            out = build_attn_mha(q_t, k, v, nullptr, sel, nullptr, nullptr, nullptr, n_sel, kq_scale, il);
        }
        cb(out, "kqv_out", il);

        if (nt == n_tokens) {
            cur = out;
        } else if (cur == nullptr) {
            GGML_ASSERT(out->ne[1] == nt && ggml_n_dims(out) <= 2);
            // [D, nt] -> [D, n_tokens], zero filled; each later tile is written into its rows in place
            cur = ggml_pad(ctx0, out, 0, (int) (n_tokens - nt), 0, 0);
        } else {
            cur = ggml_set_2d_inplace(ctx0, cur, out, cur->nb[1], t0*cur->nb[1]);
        }
    }

    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *   inp_kpool,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no cache or no ratio means dense
    const bool qsa = inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0;

    qsa_keys keys;
    if (qsa) {
        keys = build_qsa_keys(mctx_hyb, inp_kpool, cur, inp_pos, il);
    }

    if (qsa && keys.q->op == GGML_OP_QSA_POOL_QPREP) {
        // LLAMA_QSA_FUSED: q and k norm, the gate copy and IMRoPE in one prologue op, the sigmoid gate in one epilogue
        // op. V and the quantized KV store stay as they are. The shapes are the ones build_qsa_keys checked.
        const llama_rope_params rp = model.get_rope_params(cparams, il);
        int32_t sec[4];
        for (int i = 0; i < 4; ++i) {
            sec[i] = hparams.rope_sections[i];
        }
        const int64_t T = n_tokens;

        ggml_tensor * Qfull  = build_lora_mm(model.layers[il].wq, cur, model.layers[il].wq_s);  // [12288, T]
        ggml_tensor * Kfull  = build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s);  // [512, T]
        ggml_tensor * Vcur   = build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s);
        ggml_tensor * packed = ggml_qsa_prologue(ctx0, Qfull, Kfull, model.layers[il].attn_q_norm,
                model.layers[il].attn_k_norm, inp_pos, rp.n_rot, sec, rp.freq_base, hparams.f_norm_rms_eps);
        cb(packed, "qsa_prologue", il);

        // packed: qrot [256, 24, T] | gate [6144, T] | krot [256, 2, T], each contiguous
        ggml_tensor * Qcur = ggml_view_3d(ctx0, packed, n_embd_head, n_head, T,
                n_embd_head*sizeof(float), n_head*n_embd_head*sizeof(float), 0);
        ggml_tensor * gate = ggml_view_2d(ctx0, packed, n_head*n_embd_head, T,
                n_head*n_embd_head*sizeof(float), (size_t) n_head*n_embd_head*T*sizeof(float));
        ggml_tensor * Kcur = ggml_view_3d(ctx0, packed, n_embd_head, n_head_kv, T,
                n_embd_head*sizeof(float), n_head_kv*n_embd_head*sizeof(float),
                (size_t) (n_head*n_embd_head + n_head*n_embd_head)*T*sizeof(float));
        Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, T);

        const float kq_scale_f = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;
        ggml_tensor * attn = build_attn_qsa(inp, Qcur, Kcur, Vcur, inp_kpool, keys, kq_scale_f, il);
        cb(attn, "attn_pregate", il);

        if (!ggml_is_contiguous(attn)) {
            attn = ggml_cont(ctx0, attn);
        }
        attn = ggml_reshape_2d(ctx0, attn, n_head*n_embd_head, T);
        cur  = ggml_qsa_epilogue(ctx0, attn, gate);
        cb(cur, "attn_gated", il);

        cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
        cb(cur, "attn_output", il);
        return cur;
    }

    // Qwen3Next uses a single Q projection that outputs query + gate
    ggml_tensor * Qcur_full = build_lora_mm(model.layers[il].wq, cur, model.layers[il].wq_s); // [ (n_embd_head * 2) * n_head, n_tokens ]
    cb(Qcur_full, "Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s);
    cb(Kcur, "Kcur", il);

    ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s);
    cb(Vcur, "Vcur", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    // Schedule the Q norm and the gate copy now, so the [2*n_embd_head*n_head, n_tokens] Qcur_full dies
    // here instead of staying live through attention (the gate is otherwise only reached by the
    // post-attention multiply). Same ops, same inputs: numerics unchanged, -192 MiB peak at ubatch 8192.
    ggml_build_forward_expand(gf, Qcur);
    ggml_build_forward_expand(gf, gate);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (qsa) {
        cur = build_attn_qsa(inp, Qcur, Kcur, Vcur, inp_kpool, keys, kq_scale, il);
    } else {
        cur = build_attn(inp,
                    nullptr, nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (model.layers[il].ssm_beta_alpha_cat) {
        // beta and alpha read the same input: one matmul, then the beta rows and the alpha rows
        ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta = build_lora_mm(model.layers[il].ssm_beta, cur, model.layers[il].ssm_beta_s);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);

    // LLAMA_GDN_MIX_FUSED (default off): gate, conv, delta-rule scan and gated norm as one GGML_OP_GDN_MIX node.
    // Decode only; any other shape or cache mode keeps the op chain below.
    {
        static const bool gdn_mix_env = [] {
            const char * e = getenv("LLAMA_GDN_MIX_FUSED");
            return e != nullptr && atoi(e) != 0;
        }();
        ggml_tensor * conv_states_fused = gdn_mix_env ? mctx_cur->get_r_l(il) : nullptr;
        ggml_tensor * ssm_states_fused  = gdn_mix_env ? mctx_cur->get_s_l(il) : nullptr;
        // first condition that keeps the op chain; nullptr when the fused op is taken
        const char * gdn_mix_why = nullptr;
        if (!gdn_mix_env) {
            gdn_mix_why = "LLAMA_GDN_MIX_FUSED not set";
        } else if (cparams.n_rs_seq != 0 && !mctx_cur->gdn_replay()) {
            gdn_mix_why = "n_rs_seq > 0 (rollback without LLAMA_GDN_REPLAY)";
        } else if (mctx_cur->gdn_replay() && inp->s_gdn_in_place) {
            gdn_mix_why = "LLAMA_GDN_INPLACE (replay state read in place)";
        } else if (mctx_cur->gdn_replay() && mctx_cur->get_n_rs_seq() > 15) {
            gdn_mix_why = "n_rs_seq > 15 (K_log > 16)";
        } else if (mctx_cur->gdn_replay() && mctx_cur->get_l_l(il)->ne[0] !=
                   (int64_t) num_k_heads * head_k_dim + (int64_t) num_v_heads * head_v_dim + 2 * num_v_heads) {
            gdn_mix_why = "replay log row layout";
        } else if (inp->lane_active()) {
            gdn_mix_why = "seq lanes";
        } else if (rs_read_head) {
            gdn_mix_why = "rs_read_head";
        } else if (n_seq_tokens > 18) {
            gdn_mix_why = "n_seq_tokens > 18";
        } else if (head_k_dim != 128 || head_v_dim != 128) {
            gdn_mix_why = "head dim != 128";
        } else if (model.layers[il].ssm_conv1d->ne[0] != 4) {
            gdn_mix_why = "conv kernel != 4";
        } else if (conv_states_fused->type != GGML_TYPE_F32 || ssm_states_fused->type != GGML_TYPE_F32) {
            gdn_mix_why = "recurrent state not f32";
        }

        {
            // one line per process, from the first graph built (not per ubatch)
            static bool gdn_mix_logged = false;
            if (!gdn_mix_logged) {
                gdn_mix_logged = true;
                if (gdn_mix_why == nullptr) {
                    LLAMA_LOG_INFO("%s: GDN_MIX fused path taken (layer %d, n_seq_tokens %lld)\n", __func__, il, (long long) n_seq_tokens);
                } else {
                    LLAMA_LOG_INFO("%s: GDN_MIX fused path not taken (layer %d): %s\n", __func__, il, gdn_mix_why);
                }
            }
        }

        const bool gdn_mix_ok = gdn_mix_why == nullptr;

        if (gdn_mix_ok) {
            auto rit = rs_rows.find(conv_states_fused);
            if (rit == rs_rows.end()) {
                rit = rs_rows.emplace(conv_states_fused, build_rs(inp, conv_states_fused, conv_states_fused->ne[0], n_seqs)).first;
            }
            ggml_tensor * conv_rows = rit->second;                                        // [(CK-1)*C, n_seqs]
            ggml_tensor * ssm_rows  = build_rs(inp, ssm_states_fused, hparams.n_embd_s(), n_seqs);  // [HK*HK*NVH, n_seqs]

            // LLAMA_GDN_REPLAY (rollback): node A replays each seq's n_replay logged tokens onto its gathered state
            // (group 0 or the base group 1, as the unfused build_recurrent_attn_replay), node B is the fused op
            // with the replay outputs. Both are GGML_OP_GDN_MIX (ggml.h); K_log = n_rs_seq + 1.
            const bool replay = mctx_cur->gdn_replay();
            const int64_t K_log = replay ? (int64_t) mctx_cur->get_n_rs_seq() + 1 : 0;
            ggml_tensor * log_all = replay ? mctx_cur->get_l_l(il) : nullptr;
            ggml_tensor * ssm_rep = nullptr;
            ggml_tensor * fused = nullptr;
            if (replay) {
                GGML_ASSERT(inp->n_replay != nullptr && inp->gdn_log_idx != nullptr && !inp->s_gdn_in_place);
                ggml_tensor * log_rows = ggml_get_rows(ctx0, log_all, inp->gdn_log_idx);   // [row, K_log*n_seqs]
                ssm_rep = ggml_gdn_mix_replay_state(ctx0, ssm_rows, log_rows, inp->n_replay,
                        (int32_t) num_k_heads, (int32_t) head_k_dim, (int32_t) K_log);
                cb(ssm_rep, "gdn_mix_replay_state", il);
                fused = ggml_gdn_mix_replay(ctx0, qkv_mixed, z, beta, alpha,
                        model.layers[il].ssm_conv1d, model.layers[il].ssm_dt, model.layers[il].ssm_a, model.layers[il].ssm_norm,
                        conv_rows, ssm_rep,
                        (int32_t) n_seq_tokens, (int32_t) num_k_heads, (int32_t) head_k_dim, hparams.f_norm_rms_eps,
                        (int32_t) K_log);
            } else {
                fused = ggml_gdn_mix(ctx0, qkv_mixed, z, beta, alpha,
                        model.layers[il].ssm_conv1d, model.layers[il].ssm_dt, model.layers[il].ssm_a, model.layers[il].ssm_norm,
                        conv_rows, ssm_rows,
                        (int32_t) n_seq_tokens, (int32_t) num_k_heads, (int32_t) head_k_dim, hparams.f_norm_rms_eps);
            }
            cb(fused, "gdn_mix", il);

            if (replay) {
                // dst = [ out | K conv slots | group 0 | group 1 | log ] (ggml.h); every cache write the unfused
                // replay path makes: K conv slots (Kw = min(T, K_log) written), group 0, group 1, the last L log rows
                const int64_t kv_head    = inp->lane_head();
                const int64_t mem        = mctx_cur->get_size();
                const int64_t Kw         = n_seq_tokens < K_log ? n_seq_tokens : K_log;
                const int64_t row        = log_all->ne[0];
                const int64_t out_elems  = head_v_dim * num_v_heads * n_seq_tokens * n_seqs;
                const int64_t conv_elems = conv_rows->ne[0];
                const int64_t ssm_elems  = hparams.n_embd_s();
                const size_t  es         = ggml_element_size(fused);
                const size_t  off_conv   = out_elems * es;
                const size_t  off_g0     = (out_elems + K_log * n_seqs * conv_elems) * es;
                const size_t  off_g1     = off_g0 + n_seqs * ssm_elems * es;
                const size_t  off_log    = off_g1 + n_seqs * ssm_elems * es;

                // conv slot s of seq i -> cache row s*mem + kv_head + i
                ggml_tensor * conv_src = ggml_view_3d(ctx0, fused, conv_elems, n_seqs, Kw,
                        conv_elems * es, n_seqs * conv_elems * es, off_conv);
                ggml_tensor * conv_dst = ggml_view_3d(ctx0, conv_states_fused, conv_elems, n_seqs, Kw,
                        conv_states_fused->nb[1], mem * conv_states_fused->nb[1], kv_head * conv_states_fused->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, conv_src, conv_dst));

                // group 0: the newest state; group 1: the state before the last min(T, K_log) tokens, which is the
                // replayed input state when the ubatch fits the log (the snapshot of node B otherwise)
                ggml_tensor * g0_src = ggml_view_2d(ctx0, fused, ssm_elems, n_seqs, ssm_elems * es, off_g0);
                ggml_tensor * g0_dst = ggml_view_2d(ctx0, ssm_states_fused, ssm_elems, n_seqs,
                        ssm_states_fused->nb[1], kv_head * ssm_states_fused->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, g0_src, g0_dst));

                ggml_tensor * g1_src = n_seq_tokens > K_log
                        ? ggml_view_2d(ctx0, fused, ssm_elems, n_seqs, ssm_elems * es, off_g1)
                        : ssm_rep;
                ggml_tensor * g1_dst = ggml_view_2d(ctx0, ssm_states_fused, ssm_elems, n_seqs,
                        ssm_states_fused->nb[1], (mem + kv_head) * ssm_states_fused->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, g1_src, g1_dst));

                // log rows: token t of the last L tokens of seq i -> cache row (kv_head + i) * K_log + t
                ggml_tensor * log_src = ggml_view_3d(ctx0, fused, row, Kw, n_seqs,
                        row * es, Kw * row * es, off_log);
                ggml_tensor * log_dst = ggml_view_3d(ctx0, log_all, row, Kw, n_seqs,
                        log_all->nb[1], K_log * log_all->nb[1], kv_head * K_log * log_all->nb[1]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, log_src, log_dst));

                ggml_tensor * final_output = ggml_view_2d(ctx0, fused, head_v_dim * num_v_heads, n_seq_tokens * n_seqs,
                        head_v_dim * num_v_heads * es, 0);
                cb(final_output, "final_output", il);

                cur = build_lora_mm(model.layers[il].ssm_out, final_output, model.layers[il].ssm_out_s);
                cb(cur, "linear_attn_out", il);

                return cur;
            }

            // fused dst = [ out | conv_state_new | ssm_state_new ], written back to the cache cells as the op chain did
            const int64_t out_elems  = head_v_dim * num_v_heads * n_seq_tokens * n_seqs;
            const int64_t conv_elems = conv_rows->ne[0];
            const int64_t ssm_elems  = hparams.n_embd_s();
            const size_t  es         = ggml_element_size(fused);

            ggml_tensor * conv_new = ggml_view_2d(ctx0, fused, conv_elems, n_seqs, conv_elems * es, out_elems * es);
            ggml_tensor * conv_cell = ggml_view_2d(ctx0, conv_states_fused, conv_elems, n_seqs,
                    conv_states_fused->nb[1], inp->lane_head() * conv_states_fused->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, conv_new, conv_cell));

            ggml_tensor * ssm_new = ggml_view_2d(ctx0, fused, ssm_elems, n_seqs, ssm_elems * es, (out_elems + conv_elems * n_seqs) * es);
            ggml_tensor * ssm_cell = ggml_view_2d(ctx0, ssm_states_fused, ssm_elems, n_seqs,
                    ssm_states_fused->nb[1], inp->lane_head() * ssm_states_fused->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, ssm_new, ssm_cell));

            ggml_tensor * final_output = ggml_view_2d(ctx0, fused, head_v_dim * num_v_heads, n_seq_tokens * n_seqs,
                    head_v_dim * num_v_heads * es, 0);
            cb(final_output, "final_output", il);

            cur = build_lora_mm(model.layers[il].ssm_out, final_output, model.layers[il].ssm_out_s);
            cb(cur, "linear_attn_out", il);

            return cur;
        }
    }

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,
            conv_kernel_size - 1, conv_channels, il);

    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);

    ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output, model.layers[il].ssm_out_s);
    cb(cur, "linear_attn_out", il);

    return cur;
}

// WP_QWEN4EXP_FFN_MERGE (default off). Each merged field is null unless the loader built it; null keeps the old path.
bool llama_model_qwen4exp::graph::ffn_merge_on() {
    return qwen4exp_ffn_merge_enabled();
}

// shared expert gate|up as one FP8 matmul [2*n_ff_shexp, T], split into gate and up views, then SwiGLU and down.
// Same ops as build_ffn(LLM_FFN_SILU, LLM_FFN_PAR) with no biases and no scales.
ggml_tensor * llama_model_qwen4exp::graph::build_shexp_merged(ggml_tensor * cur, const int il) {
    const auto & layer = model.layers[il];
    GGML_ASSERT(layer.ffn_gate_up_shexp_merged != nullptr && layer.ffn_down_shexp != nullptr);
    GGML_ASSERT(!layer.ffn_gate_shexp_s && !layer.ffn_up_shexp_s && !layer.ffn_down_shexp_s);
    GGML_ASSERT(!(hparams.swiglu_clamp_shexp[il] > 1e-6f) && "WP_QWEN4EXP_FFN_MERGE: clamped shexp SwiGLU not merged");

    ggml_tensor * gu = build_lora_mm(layer.ffn_gate_up_shexp_merged, cur);
    cb(gu, "ffn_shexp_gate_up", il);

    const int64_t n_half = gu->ne[0] / 2;
    ggml_tensor * gate = ggml_view_2d(ctx0, gu, n_half, gu->ne[1], gu->nb[1], 0);
    ggml_tensor * up   = ggml_view_2d(ctx0, gu, n_half, gu->ne[1], gu->nb[1], n_half * gu->nb[0]);

    ggml_tensor * act = ggml_swiglu_split(ctx0, gate, up);
    cb(act, "ffn_swiglu", il);

    return build_lora_mm(layer.ffn_down_shexp, act);
}

// router and shared-expert gate as one f32 matmul [n_expert + 1, T]: router logits [n_expert, T] (contiguous copy)
// and shared gate logits [1, T] (view, consumed by a sigmoid).
std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_router_merged(ggml_tensor * cur, const int il) {
    const auto & layer = model.layers[il];
    GGML_ASSERT(layer.ffn_gate_inp_merged != nullptr);

    ggml_tensor * all = build_lora_mm(layer.ffn_gate_inp_merged, cur);
    cb(all, "ffn_moe_router_merged", il);

    ggml_tensor * logits = ggml_cont(ctx0, ggml_view_2d(ctx0, all, n_expert, all->ne[1], all->nb[1], 0));
    ggml_tensor * gate   = ggml_view_2d(ctx0, all, 1, all->ne[1], all->nb[1], n_expert * all->nb[0]);
    return { logits, gate };
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    GGML_ASSERT(model.layers[il].ffn_gate_inp != nullptr || (ffn_merge_on() && model.layers[il].ffn_gate_inp_merged != nullptr));

    const auto & layer = model.layers[il];
    // ML8_4 routed experts (the forge's ml8_4 expert stacks) take the ml8 MoE path, as in qwen35moe;
    // any other layer, including non-ml8 GGUFs, keeps the plain build_moe_ffn
    const bool is_ml8_moe = layer.ffn_gate_exps &&
                            (layer.ffn_gate_exps->type == GGML_TYPE_ML8_4 ||
                             layer.ffn_gate_exps->type == GGML_TYPE_ML8_4_SOA) &&
                            layer.ffn_gate_exps_centroids != nullptr;

    // WP_LOCAL_EXPERT_OWNER: a provider-owned layer takes the dispatch path (build_moe_ffn adds the local node).
    const bool local_layer = pipe_local_experts::get_provider() != nullptr && il >= 0 &&
                             pipe_local_experts::get_provider()->has_layer(il);
    if (local_layer && is_ml8_moe) {
        GGML_ABORT("WP_LOCAL_EXPERT_OWNER: local layer cannot take the in-graph ML8 MoE path");
    }

    // WP_QWEN4EXP_FFN_MERGE: the ml8 MoE takes router logits from the merged router, which also gives the shared gate
    const bool router_merged = is_ml8_moe && ffn_merge_on() && layer.ffn_gate_inp_merged != nullptr;
    ggml_tensor * router_logits = nullptr;
    ggml_tensor * shexp_gate_logits = nullptr;
    if (router_merged) {
        auto rm = build_router_merged(cur, il);
        router_logits = rm.first;
        shexp_gate_logits = rm.second;
    }

    // LLAMA_MOE_ROUTE_FUSED (default off): the shared expert and its gate logits are built before the routed experts so
    // build_moe_ffn_ml8 can fuse the routing (ggml_moe_route_post) and the tail (ggml_moe_tail). Plain dispatch only.
    const bool gu_merged = ffn_merge_on() && layer.ffn_gate_up_shexp_merged != nullptr;
    const bool shexp_present = gu_merged || layer.ffn_up_shexp != nullptr;
    auto build_shexp_out = [&]() -> ggml_tensor * {
        const ggml_tensor * shw = gu_merged ? layer.ffn_gate_up_shexp_merged : layer.ffn_up_shexp;
        ggml_tensor * t = gu_merged ? build_shexp_merged(shexp_after_issue(cur, il, shw), il) :
            build_ffn(shexp_after_issue(cur, il, shw),
                layer.ffn_up_shexp, NULL, layer.ffn_up_shexp_s,
                layer.ffn_gate_shexp, NULL, layer.ffn_gate_shexp_s,
                layer.ffn_down_shexp, NULL, layer.ffn_down_shexp_s,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(t, "ffn_shexp", il);
        return t;
    };
    llm_moe_shexp_fuse shf;
    ggml_tensor * ffn_shexp_pre  = nullptr;
    ggml_tensor * shexp_gate_pre = nullptr;
    const bool fuse_req = is_ml8_moe && shexp_present && !local_layer && expert_dispatch == nullptr &&
                          llm_moe_route_fused_enabled();
    if (fuse_req) {
        ffn_shexp_pre = build_shexp_out();
        shexp_gate_pre = shexp_gate_logits ? shexp_gate_logits : build_lora_mm(layer.ffn_gate_inp_shexp, cur);
        shf.shexp        = ffn_shexp_pre;
        shf.shexp_logits = shexp_gate_pre;
    }
    // Dispatch mode (generic MoE with expert_dispatch): only the routing is fused. The shared gate logits go into shf
    // before the routed experts; the shared expert FFN stays after the issue (shexp_after_issue), built below as before.
    const bool disp_fuse_req = !is_ml8_moe && expert_dispatch != nullptr && shexp_present && llm_moe_route_fused_enabled();
    if (disp_fuse_req) {
        shexp_gate_pre = build_lora_mm(layer.ffn_gate_inp_shexp, cur);
        shf.shexp_logits = shexp_gate_pre;
    }

    ggml_tensor * moe_out;
    if (is_ml8_moe) {
        moe_out = build_moe_ffn_ml8(cur,
            layer.ffn_gate_inp,
            layer.ffn_up_exps,   layer.ffn_up_exps_centroids,
            layer.ffn_up_exps_rotation_h_a,   layer.ffn_up_exps_awq_scale,
            layer.ffn_gate_exps, layer.ffn_gate_exps_centroids,
            layer.ffn_gate_exps_rotation_h_a, layer.ffn_gate_exps_awq_scale,
            layer.ffn_down_exps, layer.ffn_down_exps_centroids,
            layer.ffn_down_exps_rotation_h_a, layer.ffn_down_exps_awq_scale,
            n_expert, n_expert_used,
            /* norm_w */ true, hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il, router_logits, fuse_req ? &shf : nullptr);
    } else {
        // WP_LOCAL_GPU_PREDICT=1 (default off): small-batch decode predicts layer il+1's routed experts on the GPU from
        // this layer's FFN input (the router logits, top-M). build_moe_ffn attaches the host op that prefetches them
        // from the local provider, so the paging starts one layer early. Off = no extra nodes.
        static const bool gpu_predict_on = [] {
            const char * e = std::getenv("WP_LOCAL_GPU_PREDICT");
            return e != nullptr && e[0] == '1';
        }();
        static const int64_t gpu_predict_max_tokens = [] {
            const char * e = std::getenv("WP_LOCAL_GPU_PREDICT_MAX_TOKENS");
            return e != nullptr && e[0] != '\0' ? (int64_t) std::atoll(e) : (int64_t) 32;
        }();
        static const int64_t gpu_predict_m_env = [] {
            const char * e = std::getenv("WP_LOCAL_GPU_PREDICT_M");
            return e != nullptr && e[0] != '\0' ? (int64_t) std::atoll(e) : (int64_t) 0;
        }();
        pipe_local_experts::provider * next_prov = pipe_local_experts::get_provider();
        if (gpu_predict_on && expert_dispatch != nullptr && cur->ne[1] <= gpu_predict_max_tokens &&
            il + 1 < n_layer && (model.layers[il + 1].ffn_gate_inp != nullptr || (ffn_merge_on() && model.layers[il + 1].ffn_gate_inp_merged != nullptr)) &&
            next_prov != nullptr && next_prov->has_layer(il + 1)) {
            const int64_t pred_m = std::min<int64_t>(n_expert,
                std::max<int64_t>(1, gpu_predict_m_env > 0 ? gpu_predict_m_env : n_expert_used));
            // router logits of layer il+1 on this layer's FFN input: [n_expert, n_tokens]. Top-k on the raw logits
            // picks the same experts as the softmax gate; the ids are I32 [pred_m, n_tokens].
            ggml_tensor * pred_logits = ffn_merge_on() && model.layers[il + 1].ffn_gate_inp_merged != nullptr ?
                build_router_merged(cur, il + 1).first : build_lora_mm(model.layers[il + 1].ffn_gate_inp, cur);
            cb(pred_logits, "ffn_moe_pred_next_logits", il);
            ggml_tensor * pred_ids = ggml_top_k(ctx0, pred_logits, (int) pred_m);
            cb(pred_ids, "ffn_moe_pred_next", il);
            // Expand now so the logits/top-k land in this layer's GPU segment ahead of the issue op: the host predict
            // op then shares the issue op's CPU split instead of adding a GPU split (and a sync) after it.
            ggml_build_forward_expand(gf, pred_ids);
            expert_dispatch->set_pred_next(il, pred_ids);
        }
        moe_out = build_moe_ffn(cur,
            layer.ffn_gate_inp,
            layer.ffn_up_exps,
            layer.ffn_gate_exps,
            layer.ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, layer.ffn_gate_up_exps, nullptr, nullptr, 1e-5f, disp_fuse_req ? &shf : nullptr);
    }
    cb(moe_out, "ffn_moe_out", il);

    // fused path taken: build_moe_ffn_ml8 already produced the layer FFN output (routed experts + gated shared expert)
    if (shf.out != nullptr) {
        return shf.out;
    }

    // shared experts, as in the Qwen3Next reference
    if (shexp_present) {
        ggml_tensor * ffn_shexp = ffn_shexp_pre ? ffn_shexp_pre : build_shexp_out();

        // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token)
        ggml_tensor * shared_gate = shf.sg; // fused dispatch route: sigmoid already applied
        if (shared_gate == nullptr) {
            shared_gate = shexp_gate_pre ? shexp_gate_pre :
                shexp_gate_logits ? shexp_gate_logits : build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
            cb(shared_gate, "shared_expert_gate", il);

            shared_gate = ggml_sigmoid(ctx0, shared_gate);
            cb(shared_gate, "shared_expert_gate_sigmoid", il);
        }

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        cur = complete_moe_dispatch(moe_out, ffn_shexp, il);
    } else {
        if (local_layer) {
            GGML_ABORT("WP_LOCAL_EXPERT_OWNER: local layer needs a shared expert (complete_moe_dispatch folds the local partial)");
        }
        cur = moe_out;
    }

    return cur;
}

// build_layer_ffn up to the expert wait, for a row-group lane: the routed experts' issue and the gated shared expert
// (pinned after the issue by shexp_after_issue), which build_trunk_row_groups completes later with
// complete_moe_dispatch. Same ops as build_layer_ffn, the wait just moves.
std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_layer_ffn_issue(ggml_tensor * cur, const int il) {
    GGML_ASSERT(model.layers[il].ffn_gate_inp != nullptr || (ffn_merge_on() && model.layers[il].ffn_gate_inp_merged != nullptr));

    const auto & layer = model.layers[il];
    // ML8_4 routed experts (the forge's ml8_4 expert stacks) take the ml8 MoE path, as in qwen35moe;
    // any other layer, including non-ml8 GGUFs, keeps the plain build_moe_ffn
    const bool is_ml8_moe = layer.ffn_gate_exps &&
                            (layer.ffn_gate_exps->type == GGML_TYPE_ML8_4 ||
                             layer.ffn_gate_exps->type == GGML_TYPE_ML8_4_SOA) &&
                            layer.ffn_gate_exps_centroids != nullptr;

    // WP_LOCAL_EXPERT_OWNER: a provider-owned layer takes the dispatch path (build_moe_ffn adds the local node).
    const bool local_layer = pipe_local_experts::get_provider() != nullptr && il >= 0 &&
                             pipe_local_experts::get_provider()->has_layer(il);
    if (local_layer && is_ml8_moe) {
        GGML_ABORT("WP_LOCAL_EXPERT_OWNER: local layer cannot take the in-graph ML8 MoE path");
    }

    // WP_QWEN4EXP_FFN_MERGE: the ml8 MoE takes router logits from the merged router, which also gives the shared gate
    const bool router_merged = is_ml8_moe && ffn_merge_on() && layer.ffn_gate_inp_merged != nullptr;
    ggml_tensor * router_logits = nullptr;
    ggml_tensor * shexp_gate_logits = nullptr;
    if (router_merged) {
        auto rm = build_router_merged(cur, il);
        router_logits = rm.first;
        shexp_gate_logits = rm.second;
    }

    // Dispatch mode (see build_layer_ffn): the shared gate logits are built before the routed experts, the shared FFN after.
    llm_moe_shexp_fuse shf;
    const bool disp_fuse_req = !is_ml8_moe && expert_dispatch != nullptr && llm_moe_route_fused_enabled() &&
        (ffn_merge_on() && model.layers[il].ffn_gate_up_shexp_merged != nullptr || model.layers[il].ffn_up_shexp != nullptr);
    if (disp_fuse_req) {
        shf.shexp_logits = shexp_gate_logits ? shexp_gate_logits : build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
    }

    ggml_tensor * moe_out;
    if (is_ml8_moe) {
        moe_out = build_moe_ffn_ml8(cur,
            layer.ffn_gate_inp,
            layer.ffn_up_exps,   layer.ffn_up_exps_centroids,
            layer.ffn_up_exps_rotation_h_a,   layer.ffn_up_exps_awq_scale,
            layer.ffn_gate_exps, layer.ffn_gate_exps_centroids,
            layer.ffn_gate_exps_rotation_h_a, layer.ffn_gate_exps_awq_scale,
            layer.ffn_down_exps, layer.ffn_down_exps_centroids,
            layer.ffn_down_exps_rotation_h_a, layer.ffn_down_exps_awq_scale,
            n_expert, n_expert_used,
            /* norm_w */ true, hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il, router_logits);
    } else {
        moe_out = build_moe_ffn(cur,
            layer.ffn_gate_inp,
            layer.ffn_up_exps,
            layer.ffn_gate_exps,
            layer.ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, layer.ffn_gate_up_exps, nullptr, nullptr, 1e-5f, disp_fuse_req ? &shf : nullptr);
    }
    cb(moe_out, "ffn_moe_out", il);

    // shared experts, as in the Qwen3Next reference
    const bool gu_merged = ffn_merge_on() && model.layers[il].ffn_gate_up_shexp_merged != nullptr;
    if (gu_merged || model.layers[il].ffn_up_shexp != nullptr) {
        const ggml_tensor * shw = gu_merged ? model.layers[il].ffn_gate_up_shexp_merged : model.layers[il].ffn_up_shexp;
        ggml_tensor * ffn_shexp = gu_merged ? build_shexp_merged(shexp_after_issue(cur, il, shw), il) :
            build_ffn(shexp_after_issue(cur, il, shw),
                model.layers[il].ffn_up_shexp, NULL, model.layers[il].ffn_up_shexp_s,
                model.layers[il].ffn_gate_shexp, NULL, model.layers[il].ffn_gate_shexp_s,
                model.layers[il].ffn_down_shexp, NULL, model.layers[il].ffn_down_shexp_s,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token)
        ggml_tensor * shared_gate = shf.sg; // fused dispatch route: sigmoid already applied
        if (shared_gate == nullptr) {
            shared_gate = shf.shexp_logits ? shf.shexp_logits :
                shexp_gate_logits ? shexp_gate_logits : build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
            cb(shared_gate, "shared_expert_gate", il);

            shared_gate = ggml_sigmoid(ctx0, shared_gate);
            cb(shared_gate, "shared_expert_gate_sigmoid", il);
        }

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        return { moe_out, ffn_shexp };
    }
    GGML_ABORT("WP_SPINE_ROW_GROUPS: qwen4exp lanes need the shared expert");
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

// one PLE row: ctx[0] = this token, ctx[s] = s positions back (already cut to EOS); writes ple_n_heads ids
static void qwen4exp_ple_row(const llama_hparams & hp, const int64_t * ctx, int32_t * row) {
    const int64_t n_gram  = hp.ple_ngram_size;
    const int64_t per_gram = hp.ple_heads_per_ngram;
    for (int64_t n = 2; n <= n_gram; ++n) {
        uint64_t mixed = (uint64_t) ctx[0] * hp.ple_layer_multipliers[0];
        for (int64_t j = 1; j < n; ++j) {
            mixed ^= (uint64_t) ctx[j] * hp.ple_layer_multipliers[j];
        }
        const int64_t base = (n - 2) * per_gram;
        for (int64_t g = 0; g < per_gram; ++g) {
            const int64_t h_i = base + g;
            row[h_i] = (int32_t) (mixed % hp.ple_head_vocab_sizes[h_i] + hp.ple_head_offsets[h_i]);
        }
    }
}

// WP_ENGRAM_PREFETCH=1 turns on the pinned PLE page cache; WP_ENGRAM_LOOKAHEAD=0 keeps the pins but
// drops the next-window hint (see qwen4exp_ple_pin_step)
static bool qwen4exp_ple_pin_on() {
    static const bool on = [] {
        const char * e = std::getenv("WP_ENGRAM_PREFETCH");
        return e && e[0] == '1';
    }();
    return on;
}

static bool qwen4exp_ple_lookahead_on() {
    static const bool on = [] {
        const char * l = std::getenv("WP_ENGRAM_LOOKAHEAD");
        return !(l && l[0] == '0');
    }();
    return on;
}

static llama_engram_pin_cache & qwen4exp_ple_pins() {
    // intentionally leaked: its worker thread lives for the whole process
    static llama_engram_pin_cache * c = [] {
        llama_engram_pin_config cfg;
        cfg.log_tag              = "ple pin cache";
        cfg.prefill_budget_bytes = llama_engram_pin_env_budget_bytes("WP_ENGRAM_PIN_PREFILL_MB", 800);
        cfg.decode_budget_bytes  = llama_engram_pin_env_budget_bytes("WP_ENGRAM_PIN_DECODE_MB", 200);
        return new llama_engram_pin_cache(cfg);
    }();
    return *c;
}

// Pin the PLE pages of this ubatch. The next window of a registered prompt is hashed from the hint
// alone: the PLE hash of token p reads only tokens p, p-1, ..., p-(ngram-1), never future ones, so the
// prompt tokens fix every future row. Predecessors before the sequence start read as EOS, as in set_input.
static void qwen4exp_ple_pin_step(const ggml_tensor * table, const llama_hparams & hp, const llama_ubatch * ubatch,
                                  llama_prompt_hint * hint, const int32_t * idx, size_t n_idx) {
    if (table->buffer == nullptr || table->data == nullptr || !ggml_backend_buffer_is_host(table->buffer) ||
        table->ne[1] <= 0 || table->nb[1] == 0 || ubatch->n_tokens == 0) {
        return;
    }
    auto & cache = qwen4exp_ple_pins();
    const llama_row_span span{ table->data, table->nb[1], table->ne[1] };

    const int64_t n_tok   = ubatch->n_tokens;
    const int64_t n_gram  = hp.ple_ngram_size;
    const int64_t n_heads = hp.ple_n_heads;
    const int64_t eos     = hp.ple_eos_token_id;
    const int64_t n_prev  = n_gram - 1;

    llama_prompt_window w;
    if (qwen4exp_ple_lookahead_on() && hint != nullptr && ubatch->token != nullptr && ubatch->pos != nullptr) {
        llama_prompt_hint_next_window(*hint, ubatch->seq_id[0][0],
                ubatch->pos[0], ubatch->pos[n_tok - 1], ubatch->token[0], ubatch->token[n_tok - 1], n_tok, n_prev, w);
    }

    // 1) the rows this ubatch reads
    cache.touch_rows(span, idx, n_idx, w.prefill, "current rows");

    // 2) prompt ubatch only: the rows of the next window of the prompt
    if (!w.prefill || w.w_start >= w.w_end) {
        return;
    }
    std::vector<int32_t> rows((size_t) ((w.w_end - w.w_start) * n_heads));
    std::vector<int64_t> ctx((size_t) n_gram);
    for (int64_t p = w.w_start; p < w.w_end; ++p) {
        ctx[0] = w.at(p);
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            const int64_t q = p - s;
            const llama_token t = (cut || q < 0) ? LLAMA_TOKEN_NULL : w.at(q);
            cut = cut || t < 0 || t == eos;
            ctx[(size_t) s] = cut ? eos : t;
        }
        qwen4exp_ple_row(hp, ctx.data(), rows.data() + (p - w.w_start) * n_heads);
    }
    cache.touch_rows(span, rows.data(), rows.size(), true, "next window");
}

// WP_PLE_PREFETCH=1: fault the PLE rows of this ubatch in parallel before the CPU gather runs.
// The gather (ggml_ml8_get_rows) reads ~ple_n_heads*n_tokens scattered ~100 B rows of a 34 GB mmap'd
// table that is mostly not in the page cache; each thread of the CPU split faults its rows one by one.
// Here a small persistent pool read-touches the distinct non-resident pages concurrently, so the
// NVMe latencies overlap (~1 instead of ~N serial). Read-only: no writes to the mapping, no mlock.
// WP_PLE_PREFETCH_THREADS (default 8, max 32) sets the pool size; WP_PLE_PREFETCH_LOG=1 logs stats.
static bool qwen4exp_ple_par_on() {
    static const bool on = [] { const char * e = std::getenv("WP_PLE_PREFETCH"); return e && e[0] == '1'; }();
    return on;
}

namespace {
struct ple_par_touch {
    std::mutex              mtx;
    std::condition_variable cv_work, cv_done;
    std::vector<std::thread> threads;
    const volatile char * const * pages = nullptr;   // current job
    size_t                  n_pages = 0;
    std::atomic<size_t>     next{0};
    uint64_t                gen     = 0;
    int                     n_active = 0;            // workers still inside the current job

    explicit ple_par_touch(int n) {
        for (int i = 0; i < n; ++i) {
            threads.emplace_back([this] { loop(); });
            threads.back().detach();
        }
    }
    // the instance is intentionally leaked (workers are detached and live for the process)
    void drain() {
        for (;;) {
            const size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= n_pages) {
                return;
            }
            (void) *pages[i];   // read fault: brings the page into the page cache and maps it
        }
    }
    void loop() {
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lk(mtx);
        for (;;) {
            cv_work.wait(lk, [&] { return gen != seen; });
            seen = gen;
            lk.unlock();
            drain();
            lk.lock();
            if (--n_active == 0) {
                cv_done.notify_all();
            }
        }
    }
    // blocks until every page has been touched
    void run(const volatile char * const * p, size_t n) {
        std::unique_lock<std::mutex> lk(mtx);
        pages = p; n_pages = n; next.store(0);
        n_active = (int) threads.size();
        ++gen;
        lk.unlock();
        cv_work.notify_all();
        drain();
        lk.lock();
        cv_done.wait(lk, [&] { return n_active == 0; });
    }
};
} // namespace

static void qwen4exp_ple_par_prefetch(const ggml_tensor * table, const int32_t * idx, size_t n_idx) {
    static const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0 || n_idx == 0 || table->data == nullptr || table->buffer == nullptr ||
        !ggml_backend_buffer_is_host(table->buffer) || table->nb[1] == 0) {
        return;
    }
    static ple_par_touch * pool = [] {
        const char * e = std::getenv("WP_PLE_PREFETCH_THREADS");
        int n = e ? std::atoi(e) : 8;
        n = std::max(1, std::min(n, 32));
        return new ple_par_touch(std::max(1, n - 1));   // the caller works too
    }();
    static const bool log_on = [] { const char * e = std::getenv("WP_PLE_PREFETCH_LOG"); return e && e[0] == '1'; }();
    // every PLE layer has its own input but they hash the same rows: skip an identical repeat
    static thread_local std::vector<int32_t> last;
    if (last.size() == n_idx && std::memcmp(last.data(), idx, n_idx * sizeof(int32_t)) == 0) {
        return;
    }
    last.assign(idx, idx + n_idx);

    const int64_t t0 = ggml_time_us();
    const size_t row_bytes = ggml_row_size(table->type, table->ne[0]);
    const uintptr_t base = (uintptr_t) table->data;
    std::vector<uintptr_t> pg;   // distinct page start addresses; bounded by n_idx * pages-per-row
    pg.reserve(n_idx * 2);
    for (size_t i = 0; i < n_idx; ++i) {
        if (idx[i] < 0 || idx[i] >= table->ne[1]) {
            continue;
        }
        const uintptr_t a = base + (size_t) idx[i] * table->nb[1];
        for (uintptr_t p = a / page * page; p < a + row_bytes; p += page) {
            pg.push_back(p);
        }
    }
    std::sort(pg.begin(), pg.end());
    pg.erase(std::unique(pg.begin(), pg.end()), pg.end());
    const size_t n_pg = pg.size();

    // skip the resident pages (mincore is read-only and cheap)
    std::vector<const volatile char *> cold;
    cold.reserve(n_pg);
    for (uintptr_t p : pg) {
        unsigned char v = 0;
        if (mincore((void *) p, (size_t) page, &v) != 0 || !(v & 1)) {
            cold.push_back((const volatile char *) p);
        }
    }
    if (!cold.empty()) {
        // queue every cold page's read at once (async readahead, high NVMe queue depth), then fault them in
        for (const volatile char * p : cold) {
            (void) madvise((void *) p, (size_t) page, MADV_WILLNEED);
        }
        pool->run(cold.data(), cold.size());
    }

    if (log_on) {
        static uint64_t n_calls = 0, n_pages = 0, n_cold = 0, us = 0;
        ++n_calls; n_pages += n_pg; n_cold += cold.size(); us += (uint64_t) (ggml_time_us() - t0);
        if (n_calls <= 4 || n_calls % 256 == 0) {
            LLAMA_LOG_WARN("ple par-prefetch: calls=%" PRIu64 " last: rows=%zu pages=%zu cold=%zu | avg pages=%.1f cold=%.1f wait=%.0f us\n",
                n_calls, n_idx, n_pg, cold.size(), (double) n_pages / n_calls, (double) n_cold / n_calls, (double) us / n_calls);
        }
    }
}

class llm_graph_input_qwen4exp_ple : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_ple(const llama_model & model,
                        const llama_kv_cache_context * mctx) : model(model), mctx(mctx) {}
    virtual ~llm_graph_input_qwen4exp_ple() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn();
        return rows && rows->ne[0] == (int64_t) model.hparams.ple_n_heads * params.ubatch.n_tokens;
    }

    ggml_tensor * rows = nullptr;   // I32 [ple_n_heads * n_tokens]

    const llama_model & model;

    // the predecessor tokens live in the attention KV cells (ext.tok)
    const llama_kv_cache_context * mctx;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;

    // the registered prompt (llama_set_prompt_hint); only read by the WP_ENGRAM_PREFETCH pin step
    std::shared_ptr<llama_prompt_hint> hint;
};

void llm_graph_input_qwen4exp_ple::set_input(const llama_ubatch * ubatch) {
    const auto & hparams = model.hparams;
    static const bool trace_entry = std::getenv("WP_PLE_TRACE") != nullptr;
    if (trace_entry) {
        LLAMA_LOG_WARN("ple trace: set_input n_tokens=%lld rows=%p\n", (long long) ubatch->n_tokens, (void *) rows);
    }

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hparams.ple_image_token_id != 0
        ? (llama_token) hparams.ple_image_token_id
        : (llama_token) hparams.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[k]);
        return is_embd ? img_tok : ubatch->token[k];
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t eos      = hparams.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    std::vector<int32_t> idx(n_heads * n_tokens);

    GGML_ASSERT(mctx != nullptr);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
    mctx->get_prev_tokens(*ubatch, n_prev, prev);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // an EOS in the window resets everything at or before it
        // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
        // the EOS of the token itself does not cut its own context, as in the reference
        std::vector<int64_t> ctx(n_gram);
        ctx[0] = tok_of(i);
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            // predecessor s positions back; prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
            const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[i*n_prev + (n_prev - s)];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        // WP_PLE_TRACE=1: print the n-gram window the hash sees for the first tokens of a ubatch
        static const bool trace = std::getenv("WP_PLE_TRACE") != nullptr;
        if (trace && i < 8) {
            LLAMA_LOG_WARN("ple trace: ubatch n_tokens=%lld i=%lld tok=%lld prev1=%lld prev2=%lld cut=%d\n",
                (long long) n_tokens, (long long) i, (long long) ctx[0], (long long) ctx[1],
                (long long) (n_gram > 2 ? ctx[2] : -1), (int) cut);
        }

        qwen4exp_ple_row(hparams, ctx.data(), idx.data() + i * n_heads);
    }

    {
        ggml_tensor * ple = model.per_layer_tok_embd;

        const bool prefetch = model.can_prefetch.count(ple);
        if (prefetch) {
            if (qwen4exp_ple_pin_on()) {
                // WP_PLE_PREFETCH=1 with the pin cache: fault this ubatch's rows in parallel first,
                // so the pin cache's serial touch finds them resident.
                if (qwen4exp_ple_par_on()) {
                    qwen4exp_ple_par_prefetch(ple, idx.data(), idx.size());
                }
                qwen4exp_ple_pin_step(ple, hparams, ubatch, hint.get(), idx.data(), idx.size());
            } else if (qwen4exp_ple_par_on()) {
                qwen4exp_ple_par_prefetch(ple, idx.data(), idx.size());
            } else {
                llama_prefetch_rows(ple, idx.data(), idx.size());
            }
        }
    }

    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
}

// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.
ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int                  il) {
    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs)).first;
    }
    ggml_tensor * rows = it->second;

    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    build_conv_state_store(inp, conv_states_all, conv_input, state_cols, 0);

    return conv_input;
}

// fork: built per PLE layer, not once per graph (upstream #27880): the WP_QWEN4EXP_LAYER_CUT
// staged path builds each layer as its own graph, so every PLE layer needs its own rows input
ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;
    const int64_t n_heads = hparams.ple_n_heads;

    static const bool trace_build = std::getenv("WP_PLE_TRACE") != nullptr;
    if (trace_build) {
        LLAMA_LOG_WARN("ple trace: build_ple il=%d n_tokens=%lld\n", il, (long long) n_tokens);
    }
    // the attention cells see every ubatch regardless of the layer types
    // a row-group lane views its rows of one full-width input per PLE layer, made by whichever lane gets there first
    const int64_t rows_n = rg_lane ? rg_lane->R : n_tokens;
    ggml_tensor * rows = rg_lane ? (*rg_lane->ple_rows)[il] : nullptr;
    if (rows == nullptr) {
        auto ple_inp = std::make_unique<llm_graph_input_qwen4exp_ple>(model, mctx_hyb->get_attn());

        ple_inp->hint = static_cast<const llama_model_qwen4exp &>(model).ple_hint;
        ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * rows_n);
        ggml_set_input(ple_inp->rows);
        rows = ple_inp->rows;
        res->add_input(std::move(ple_inp));
        if (rg_lane) {
            (*rg_lane->ple_rows)[il] = rows;
        }
    }
    if (rg_lane) {
        rows = ggml_view_1d(ctx0, rows, n_heads * n_tokens, rg_lane->r0 * n_heads * ggml_element_size(rows));
    }

    // gather then flatten the heads: get_rows lays the head dimension out slowest, as the reference does
    ggml_tensor * emb;
    if (llama_ml8_is_idx_type(model.per_layer_tok_embd->type)) {
        // ML8_4 table: dequantize the gathered rows through the centroid sidecar, then keep the
        // logical ple_head_dim columns of the 64-padded row
        const ml8_sidecars * ple_sc = model.ml8_reg.find(model.per_layer_tok_embd);
        GGML_ASSERT(ple_sc && ple_sc->centroids && "ML8_4 PLE table requires its centroids sidecar");
        emb = ggml_ml8_get_rows(ctx0, model.per_layer_tok_embd, ple_sc->centroids, rows);
        emb = ggml_view_2d(ctx0, emb, hparams.ple_head_dim, rows->ne[0], emb->nb[1], 0);
        emb = ggml_cont(ctx0, emb);
    } else {
        emb = ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);
    }
    // per-tensor scale of the table (upstream .scale handling), applied after the gather
    if (model.per_layer_tok_embd_s) {
        emb = ggml_scale(ctx0, emb, model.per_layer_tok_embd_scale);
    }
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", il);

    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);
    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);

    // both norms group over one hc stream, with a [n_embd, hc] weight
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps), w);
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, model.layers[il].ple_norm_query);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // depthwise causal conv, dilated by the n-gram size, as a sum of shifted copies
    // ggml_conv_1d_dw is documented as unreliable:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
    ggml_tensor * padded = build_conv_state_at(inp, inp->mctx->get_p_l(il),
            ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
            hist, hc_dim, il);

    ggml_tensor * conv_out = nullptr;
    for (int64_t k = 0; k < kern; ++k) {
        // tap k reads (kern-1-k)*dilation positions back
        const int64_t start = hist - (kern - 1 - k) * dil;

        ggml_tensor * shifted = ggml_cont(ctx0,
                ggml_transpose(ctx0,
                        ggml_view_3d(ctx0, padded, n_seq_tokens, hc_dim, n_seqs,
                                padded->nb[1], padded->nb[2],
                                ggml_row_size(padded->type, start))));

        // column k of the [kern, hc_dim] kernel is one weight per channel
        ggml_tensor * wk = ggml_cont(ctx0,
                ggml_view_2d(ctx0, model.layers[il].ple_conv1d, 1, hc_dim,
                        model.layers[il].ple_conv1d->nb[1],
                        k * model.layers[il].ple_conv1d->nb[0]));
        // this kernel keeps the file type, so cast it before it multiplies an f32 activation
        wk = ggml_reshape_1d(ctx0, wk, hc_dim);
        if (wk->type != GGML_TYPE_F32) {
            wk = ggml_cast(ctx0, wk, GGML_TYPE_F32);
        }

        ggml_tensor * term = ggml_mul(ctx0, shifted, wk);
        conv_out = conv_out ? ggml_add(ctx0, conv_out, term) : term;
    }

    conv_out = ggml_silu(ctx0, conv_out);
    conv_out = ggml_reshape_3d(ctx0, ggml_cont(ctx0, conv_out), n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}

// WP_SPINE_ROW_GROUPS=G (prefill, G = 2, 3 or 4): the trunk as G row lanes, lane g = [r0[g], r0[g] + w[g]), on the
// row-group schedule (dsv41_row_group_schedule for G = 2, qwen4exp_row_group_schedule otherwise). All lanes build into
// this result's graph. Their inputs are the full-ubatch ones, viewed by rows, except the RoPE positions and the
// in-place pool select, which are small per-lane inputs.

// the most lanes a ubatch is split into
static constexpr int RG_MAX_LANES = 4;

// a lane's M-RoPE positions: the ubatch lays them out section-major, pos[j*R + i]
class llm_graph_input_qwen4exp_rg_pos : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_rg_pos(int64_t r0, int64_t w, int64_t R, int64_t n_pos) : r0(r0), w(w), R(R), n_pos(n_pos) {}
    virtual ~llm_graph_input_qwen4exp_rg_pos() = default;

    // pos is I32 [n_pos*w] with w and R fixed for the lane split; set_input reads the ubatch's positions every step
    bool can_reuse(const llm_graph_params & params) override {
        return pos != nullptr && params.ubatch.n_tokens == (uint32_t) R;
    }

    void set_input(const llama_ubatch * ubatch) override {
        GGML_ASSERT(ubatch->n_tokens == (uint32_t) R && ubatch->pos != nullptr);
        std::vector<int32_t> d((size_t) (n_pos*w));
        for (int64_t j = 0; j < n_pos; ++j) {
            for (int64_t i = 0; i < w; ++i) {
                d[(size_t) (j*w + i)] = ubatch->pos[j*R + r0 + i];
            }
        }
        ggml_backend_tensor_set(pos, d.data(), 0, d.size()*sizeof(int32_t));
    }

    ggml_tensor * pos = nullptr; // I32 [n_pos*w]

private:
    const int64_t r0;
    const int64_t w;
    const int64_t R;
    const int64_t n_pos;
};

// the new pools lane g takes: take[i] for entry i of the parent k-pool. A fresh pool (sel[i] == i in the parent) goes to
// the lane g that owns the highest-indexed lane among the cells of its members (lane 0 when no later lane owns one).
// bounds[l] is the first row of lane l and bounds[G] = R. Reads the parent's host data.
static std::vector<uint8_t> rg_take_flags(const llama_model_qwen4exp::llm_graph_input_kpool * parent,
        const std::vector<int64_t> & bounds, int g) {
    const int64_t n_new = (int64_t) parent->n_new;
    const int64_t kpool = (int64_t) parent->kpool;
    const int     G     = (int) bounds.size() - 1;

    const int32_t * keep = (const int32_t *) parent->new_pool_keep->data;
    const int32_t * nidx = (const int32_t *) parent->new_pool_idxs->data;
    const int64_t * kid  = (const int64_t *) parent->k_idxs->data;

    // the cells of each lane's tokens, sorted
    std::vector<std::vector<int64_t>> cells((size_t) G);
    for (int l = 0; l < G; ++l) {
        for (int64_t i = bounds[l]; i < bounds[l + 1]; ++i) {
            cells[l].push_back(kid[i]);
        }
        std::sort(cells[l].begin(), cells[l].end());
    }

    std::vector<uint8_t> take((size_t) n_new);
    for (int64_t i = 0; i < n_new; ++i) {
        const bool fresh = keep[n_new + i] == i;
        // the highest lane owning one of the entry's member cells; lane 0 when none of the later lanes does
        int owner = 0;
        if (fresh) {
            for (int l = G - 1; l >= 1 && owner == 0; --l) {
                for (int64_t m = 0; m < kpool; ++m) {
                    if (std::binary_search(cells[l].begin(), cells[l].end(), (int64_t) nidx[i*kpool + m])) {
                        owner = l;
                        break;
                    }
                }
            }
        }
        take[(size_t) i] = fresh && owner == g;
    }
    return take;
}

// one lane's select row of the in-place k-pool (see build_qsa_keys). Every fresh pool the lane takes (rg_take_flags)
// keeps its fresh key (sel[i] = i); every other entry keeps its row (n_new + i).
// Reads the parent k-pool input's host data, so it must be registered after that input.
class llm_graph_input_qwen4exp_rg_sel : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_rg_sel(const llama_model_qwen4exp::llm_graph_input_kpool * parent, int g,
            std::vector<int64_t> bounds) :
        parent(parent), g(g), bounds(std::move(bounds)) {}
    virtual ~llm_graph_input_qwen4exp_rg_sel() = default;

    // sel_t is I32 [n_new], n_new the parent k-pool's: reusable while the current step's n_new is the same
    bool can_reuse(const llm_graph_params & params) override {
        const auto * idx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);
        return sel_t != nullptr && idx != nullptr && sel_t->ne[0] == (int64_t) idx->get_n_kpool_new();
    }

    void set_input(const llama_ubatch * ubatch) override {
        GGML_UNUSED(ubatch);
        const int64_t n_new = (int64_t) parent->n_new;

        const std::vector<uint8_t> take = rg_take_flags(parent, bounds, g);

        std::vector<int32_t> sel((size_t) n_new);
        for (int64_t i = 0; i < n_new; ++i) {
            sel[(size_t) i] = take[(size_t) i] ? (int32_t) i : (int32_t) (n_new + i);
        }

        GGML_ASSERT(ggml_backend_buffer_is_host(sel_t->buffer));
        std::memcpy(sel_t->data, sel.data(), sel.size()*sizeof(int32_t));
    }

    ggml_tensor * sel_t = nullptr; // I32 [n_new]

private:
    const llama_model_qwen4exp::llm_graph_input_kpool * parent;
    const int g;
    const std::vector<int64_t> bounds;
};

static int64_t qsa_lane_own_bound(const llama_ubatch & ubatch, int64_t r0, int64_t w, int64_t kpool, int64_t n_new);

// WP_QSA_LANE_OWN_POOLS: one lane's compact fresh-pool tensors, in place of rg_sel's full-size select row. Slot j < cnt
// holds the j-th fresh pool the lane takes (rg_take_flags, ascending entry order), with its member cells, M-RoPE
// positions and rep cell. Slots cnt <= j < own_M are pads: each a distinct non-taken entry, computed on its own valid
// cells and discarded, its select row own_M + j, so it writes its rep cell's current content back unchanged. Every
// other entry's rep cell is left alone, which is the same content the full-size path writes back for it.
// own_M bounds cnt, see qsa_lane_own_bound. Reads the parent k-pool input's host data, so it must follow that input.
class llm_graph_input_qwen4exp_rg_own : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_rg_own(const llama_model_qwen4exp::llm_graph_input_kpool * parent, int g,
            std::vector<int64_t> bounds, int64_t own_M) :
        parent(parent), g(g), bounds(std::move(bounds)), M(own_M) {}
    virtual ~llm_graph_input_qwen4exp_rg_own() = default;

    // the four tensors are sized by M, which is qsa_lane_own_bound of the lane's rows and n_new: reusable while
    // recomputing M for the current ubatch and n_new gives the same value
    bool can_reuse(const llm_graph_params & params) override {
        const auto * idx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);
        if (idx == nullptr || own_sel == nullptr || own_members == nullptr || own_pos == nullptr || own_rep == nullptr) {
            return false;
        }
        const int64_t n_new_now = (int64_t) idx->get_n_kpool_new();
        const int64_t w_g       = bounds[g + 1] - bounds[g];
        const int64_t M_now     = qsa_lane_own_bound(params.ubatch, bounds[g], w_g, (int64_t) parent->kpool, n_new_now);
        return M_now == M && own_sel->ne[0] == M;
    }

    void set_input(const llama_ubatch * ubatch) override {
        GGML_UNUSED(ubatch);
        // Unused by this graph (e.g. no in-place QSA consumer was built): the scheduler never allocated the tensors.
        if (own_sel == nullptr || own_sel->buffer == nullptr || own_members == nullptr || own_members->buffer == nullptr ||
            own_pos == nullptr || own_pos->buffer == nullptr || own_rep == nullptr || own_rep->buffer == nullptr) {
            return;
        }
        const int64_t n_new = (int64_t) parent->n_new;
        const int64_t kpool = (int64_t) parent->kpool;

        const std::vector<uint8_t> take = rg_take_flags(parent, bounds, g);

        std::vector<int64_t> slot;
        for (int64_t i = 0; i < n_new; ++i) {
            if (take[(size_t) i]) {
                slot.push_back(i);
            }
        }
        const int64_t cnt = (int64_t) slot.size();
        GGML_ASSERT(cnt <= M && "WP_QSA_LANE_OWN_POOLS: a lane owns more fresh pools than qsa_lane_own_bound");
        // pads: non-taken entries, distinct from each other and from the owned ones (their rep cells are distinct)
        for (int64_t i = 0; i < n_new && (int64_t) slot.size() < M; ++i) {
            if (!take[(size_t) i]) {
                slot.push_back(i);
            }
        }
        GGML_ASSERT((int64_t) slot.size() == M);

        const int32_t * keep = (const int32_t *) parent->new_pool_keep->data;
        const int32_t * nidx = (const int32_t *) parent->new_pool_idxs->data;
        const int32_t * npos = (const int32_t *) parent->new_pool_pos->data;

        std::vector<int32_t> mem((size_t) (kpool*M));
        std::vector<int32_t> pos((size_t) (4*M));
        std::vector<int32_t> rep((size_t) M);
        std::vector<int32_t> sel((size_t) M);
        for (int64_t j = 0; j < M; ++j) {
            const int64_t e = slot[(size_t) j];
            for (int64_t m = 0; m < kpool; ++m) {
                mem[(size_t) (j*kpool + m)] = nidx[e*kpool + m];
            }
            // section-major, stride n_new, as new_pool_pos
            for (int64_t q = 0; q < 4; ++q) {
                pos[(size_t) (q*M + j)] = npos[q*n_new + e];
            }
            rep[(size_t) j] = keep[e];
            sel[(size_t) j] = j < cnt ? (int32_t) j : (int32_t) (M + j);
        }

        const std::vector<std::pair<ggml_tensor *, const void *>> out = {
            { own_members, mem.data() }, { own_pos, pos.data() }, { own_rep, rep.data() }, { own_sel, sel.data() },
        };
        for (const auto & [t, data] : out) {
            GGML_ASSERT(ggml_backend_buffer_is_host(t->buffer));
            std::memcpy(t->data, data, ggml_nbytes(t));
        }
    }

    ggml_tensor * own_members = nullptr; // I32 [kpool*M]
    ggml_tensor * own_pos     = nullptr; // I32 [4*M]
    ggml_tensor * own_rep     = nullptr; // I32 [M]
    ggml_tensor * own_sel     = nullptr; // I32 [M]

private:
    const llama_model_qwen4exp::llm_graph_input_kpool * parent;
    const int g;
    const std::vector<int64_t> bounds;
    const int64_t M;
};

// WP_QSA_LANE_OWN_POOLS: the most fresh pools lane (rows [r0, r0 + w)) can own, capped at n_new. An owned pool has a
// member cell among the lane's tokens. Pools of one sequence are blocks of kpool consecutive ranks, and the lane's
// ranks of one sequence are consecutive, so they meet at most ceil(n/kpool) + 1 blocks per sequence.
static int64_t qsa_lane_own_bound(const llama_ubatch & ubatch, int64_t r0, int64_t w, int64_t kpool, int64_t n_new) {
    std::vector<int64_t> cnt(LLAMA_MAX_SEQ, 0);
    for (int64_t r = r0; r < r0 + w; ++r) {
        for (int32_t k = 0; k < ubatch.n_seq_id[r]; ++k) {
            ++cnt[ubatch.seq_id[r][k]];
        }
    }
    int64_t bound = 0;
    for (int64_t c : cnt) {
        if (c > 0) {
            bound += (c + kpool - 1)/kpool + 1;
        }
    }
    return std::max<int64_t>(1, std::min(bound, n_new));
}

// the zero replay count of the lanes that read a predecessor's newest state: nothing of the predecessor's log is replayed
class llm_graph_input_qwen4exp_rg_zero : public llm_graph_input_i {
public:
    virtual ~llm_graph_input_qwen4exp_rg_zero() = default;

    // n_replay is I32 [n_seqs]
    bool can_reuse(const llm_graph_params & params) override {
        return n_replay != nullptr && n_replay->ne[0] == (int64_t) params.ubatch.n_seqs;
    }

    void set_input(const llama_ubatch * ubatch) override {
        GGML_UNUSED(ubatch);
        if (n_replay->buffer) {
            ggml_backend_tensor_memset(n_replay, 0, 0, ggml_nbytes(n_replay));
        }
    }

    ggml_tensor * n_replay = nullptr; // I32 [n_seqs]
};

// the G-lane emission order: PRE(g,0) for every lane, then per layer POST(g,l) and PRE(g,l+1) for g = 0..G-1 in turn.
// For G = 2 this is the same order as dsv41_row_group_schedule.
static std::vector<dsv41_rg_step> qwen4exp_row_group_schedule(int G, int n_layer) {
    std::vector<dsv41_rg_step> s;
    if (n_layer <= 0) {
        return s;
    }
    for (int g = 0; g < G; ++g) {
        s.push_back({ dsv41_rg_kind::PRE, g, 0 });
    }
    for (int l = 0; l < n_layer; ++l) {
        for (int g = 0; g < G; ++g) {
            s.push_back({ dsv41_rg_kind::POST, g, l });
            if (l + 1 < n_layer) {
                s.push_back({ dsv41_rg_kind::PRE, g, l + 1 });
            }
        }
    }
    return s;
}

bool llama_model_qwen4exp::graph::build_trunk_row_groups(
        const llm_graph_params & params,
        llm_graph_input_mem_hybrid * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool * inp_kpool,
        int64_t hc,
        ggml_tensor *& res_hc) {
    const char * e = std::getenv("WP_SPINE_ROW_GROUPS");
    if (e == nullptr || e[0] < '2' || e[0] > '4' || e[1] != '\0') {
        return false;
    }
    const int G = e[0] - '0';

    // WP_QSA_LANE_OWN_POOLS=1: each lane pools only the fresh k-pool blocks it owns (see build_qsa_keys), read once
    static const bool own_pools = [] {
        const char * o = std::getenv("WP_QSA_LANE_OWN_POOLS");
        return o != nullptr && o[0] == '1' && o[1] == '\0';
    }();

    const uint32_t R = ubatch.n_tokens;
    // lanes 0..G-2 take k rows each, R/G rounded down to a multiple of 256; the last lane takes the remainder
    const uint32_t k = (R / G) / 256 * 256;

    int64_t r0[RG_MAX_LANES] = {};
    int64_t w[RG_MAX_LANES]  = {};
    for (int g = 0; g < G; ++g) {
        r0[g] = (int64_t) g * k;
        w[g]  = g < G - 1 ? (int64_t) k : (int64_t) R - (int64_t) (G - 1) * k;
    }
    // the first lane narrower than the rs replay window, or -1
    int narrow_lane = -1;
    for (int g = 0; g < G && narrow_lane < 0; ++g) {
        if (w[g] < (int64_t) cparams.n_rs_seq + 1) {
            narrow_lane = g;
        }
    }

    uint32_t min_rows = 1024;
    if (const char * m = std::getenv("WP_SPINE_ROW_GROUPS_MIN_ROWS")) {
        min_rows = (uint32_t) std::max(1, std::atoi(m));
    }

    const llama_kv_cache_context * attn_ctx = mctx_hyb->get_attn();
    const char * why = nullptr;
    if (params.gtype != LLM_GRAPH_TYPE_DEFAULT) {
        why = "not-default-graph";
    } else if (params.cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT || params.cparams.ctx_other != nullptr) {
        why = "draft-context";
    } else if (layer_cut) {
        why = "layer-cut";
    } else if (ubatch.embd != nullptr || ubatch.type != nullptr || ubatch.token == nullptr) {
        why = "embd-ubatch";
    } else if (ubatch.n_seqs_unq != 1 || ubatch.n_seqs != 1 || !ubatch.equal_seqs()) {
        // lanes are built as one sequence set of their own rows (n_seqs = 1)
        why = "multi-seq";
    } else if (ubatch.pos == nullptr) {
        why = "no-pos";
    } else if (R < min_rows || k == 0 || k >= R) {
        why = "rows-out-of-range";
    } else if (narrow_lane >= 0) {
        why = narrow_lane == 1 ? "lane-b-narrow" : "lane-narrow";
    } else if (expert_dispatch == nullptr || !moe_dispatch_split_shexp) {
        why = "no-split-dispatch";
    } else if (expert_dispatch->dispatch_chunks() != 1) {
        why = "dispatch-chunks";
    } else if (inp_kpool == nullptr || inp_kpool->pool_vis == nullptr) {
        why = "no-kpool";
    } else if (mctx_hyb->get_n_stream() != 1) {
        why = "multi-stream";
    } else if (inp->get_recr()->s_gdn_in_place) {
        // the in-place replay op reads its state rows from the cache and asserts verify-width ubatches only
        why = "gdn-inplace";
    } else if (attn_ctx == nullptr || inp->get_attn()->is_paged || inp->get_attn()->get_k_idxs() == nullptr ||
               inp->get_attn()->get_v_idxs() == nullptr ||
               inp->get_attn()->get_k_idxs()->ne[0] != (int64_t) R || inp->get_attn()->get_v_idxs()->ne[0] != (int64_t) R) {
        why = "attn-idxs";
    } else {
        for (int il = 0; il < n_layer && why == nullptr; ++il) {
            if (!hparams.is_recr(il) && hparams.dsv4_compress_ratios[il] == 0) {
                why = "dense-layer";
            } else if (model.layers[il].ffn_gate_inp == nullptr || model.layers[il].ffn_up_shexp == nullptr) {
                why = "no-shexp";
            }
        }
    }

    if (std::getenv("WP_SPINE_ROW_GROUPS_LOG") != nullptr) {
        char wbuf[160] = "";
        size_t nw = 0;
        for (int g = 0; g < G; ++g) {
            nw += (size_t) snprintf(wbuf + nw, sizeof(wbuf) - nw, "%s%lld", g ? "," : "", (long long) w[g]);
        }
        LLAMA_LOG_WARN("%s: WP_SPINE_ROW_GROUPS=%d %s R=%u k=%u lanes=%d widths=%s n_layer=%d reason=%s\n", __func__,
                G, why ? "fallback" : "active", R, k, G, wbuf, n_layer, why ? why : "active");
    }
    if (why != nullptr) {
        return false;
    }

    const int64_t n_pos = hparams.n_pos_per_embd();

    // the lanes' PLE rows: one full-width input per PLE layer, made by whichever lane gets there first
    std::map<int, ggml_tensor *> ple_rows;
    rg_lane_ctx lane_ctx[RG_MAX_LANES];

    // one lane builder per lane, on the lane's slice of the ubatch; the lanes share res, so their ops share the graph
    std::unique_ptr<graph> ln[RG_MAX_LANES];
    std::unique_ptr<llm_graph_input_attn_kv> lane_attn[RG_MAX_LANES];
    std::unique_ptr<llm_graph_input_kpool>   lane_kpool[RG_MAX_LANES];
    ggml_tensor * lane_pos[RG_MAX_LANES] = {};
    std::unique_ptr<llm_graph_input_rs> lane_rs;

    // the lane builders keep a reference to their params' ubatch, so all lanes' params live for the whole build
    llm_graph_params lane_params[RG_MAX_LANES] = { params, params, params, params };
    for (int g = 0; g < G; ++g) {
        llama_ubatch u = ubatch;
        u.n_tokens       = (uint32_t) w[g];
        u.n_seq_tokens   = (uint32_t) w[g];
        u.n_seqs         = 1;
        u.b_equal_seqs   = 1;
        u.token          = ubatch.token + r0[g];
        u.embd           = nullptr;
        u.embd_state     = nullptr;
        u.embd_row       = nullptr;
        u.type           = nullptr;
        u.n_seq_id       = ubatch.n_seq_id + r0[g];
        u.seq_id         = ubatch.seq_id + r0[g];
        u.output         = ubatch.output ? ubatch.output + r0[g] : nullptr;
        u.decision_order = ubatch.decision_order ? ubatch.decision_order + r0[g] : nullptr;
        // u.pos stays the full array: it is section-major, so a lane cannot take a plain slice of it

        lane_params[g].ubatch = u;
        ln[g].reset(new graph(lane_params[g], no_build{}));

        graph & L = *ln[g];
        L.row_group_idx = g;
        L.row_group_count = G;
        L.rs_read_head  = g >= 1;
        lane_ctx[g].r0  = r0[g];
        lane_ctx[g].R   = (int64_t) R;
        lane_ctx[g].ple_rows = &ple_rows;
        L.rg_lane = &lane_ctx[g];
    }
    // the lane builders reset this result's params; the full ubatch's are restored for the rest of the build
    res->set_params(params);

    ggml_tensor * lane_sel[RG_MAX_LANES] = {};

    // lanes 1..G-1 read the newest state of the lane before them (group 0 at the head row for lane 1) and replay
    // nothing; each lane's own log and states then overwrite its predecessor's
    if (inp->get_recr()->s_copy_s != nullptr) {
        auto zero_inp = std::make_unique<llm_graph_input_qwen4exp_rg_zero>();
        zero_inp->n_replay = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_seqs);
        ggml_set_input(zero_inp->n_replay);
        lane_rs = std::make_unique<llm_graph_input_rs>(*inp->get_recr());
        lane_rs->n_replay = zero_inp->n_replay;
        res->add_input(std::move(zero_inp));
    }

    // the lane first rows: lane g = [bounds[g], bounds[g+1])
    std::vector<int64_t> bounds((size_t) G + 1);
    for (int g = 0; g < G; ++g) {
        bounds[g] = r0[g];
    }
    bounds[G] = (int64_t) R;

    for (int g = 0; g < G; ++g) {
        // the attention indices of the lane's rows, as views of the full ubatch's (not registered)
        lane_attn[g] = std::make_unique<llm_graph_input_attn_kv>(*inp->get_attn());
        lane_attn[g]->self_k_idxs = ggml_view_1d(ctx0, inp->get_attn()->self_k_idxs, w[g],
                r0[g]*inp->get_attn()->self_k_idxs->nb[0]);
        lane_attn[g]->self_v_idxs = ggml_view_1d(ctx0, inp->get_attn()->self_v_idxs, w[g],
                r0[g]*inp->get_attn()->self_v_idxs->nb[0]);

        // the k-pool with the lane's rows (not registered); its pool inputs are shared
        lane_kpool[g] = std::make_unique<llm_graph_input_kpool>(*inp_kpool);
        lane_kpool[g]->k_idxs = ggml_view_1d(ctx0, inp_kpool->k_idxs, w[g], r0[g]*inp_kpool->k_idxs->nb[0]);
        lane_kpool[g]->tok0   = r0[g];
        lane_kpool[g]->vis_n  = (int64_t) R;
        if (hparams.indexer_kpool_inplace && own_pools) {
            // WP_QSA_LANE_OWN_POOLS: the lane pools only its own fresh pools, in place of the full-size select row
            const int64_t M = qsa_lane_own_bound(ubatch, r0[g], w[g], (int64_t) inp_kpool->kpool, (int64_t) inp_kpool->n_new);
            auto own_inp = std::make_unique<llm_graph_input_qwen4exp_rg_own>(inp_kpool, g, bounds, M);
            own_inp->own_members = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t) inp_kpool->kpool*M);
            own_inp->own_pos     = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*M);
            own_inp->own_rep     = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, M);
            own_inp->own_sel     = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, M);
            ggml_set_input(own_inp->own_members);
            ggml_set_input(own_inp->own_pos);
            ggml_set_input(own_inp->own_rep);
            ggml_set_input(own_inp->own_sel);
            lane_kpool[g]->own_members = own_inp->own_members;
            lane_kpool[g]->own_pos     = own_inp->own_pos;
            lane_kpool[g]->own_rep     = own_inp->own_rep;
            lane_kpool[g]->own_sel     = own_inp->own_sel;
            lane_kpool[g]->own_M       = M;
            res->add_input(std::move(own_inp));
        } else if (hparams.indexer_kpool_inplace) {
            auto sel_inp = std::make_unique<llm_graph_input_qwen4exp_rg_sel>(inp_kpool, g, bounds);
            sel_inp->sel_t = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, inp_kpool->n_new);
            ggml_set_input(sel_inp->sel_t);
            lane_sel[g] = sel_inp->sel_t;
            res->add_input(std::move(sel_inp));
            lane_kpool[g]->new_pool_sel = lane_sel[g];
        }

        auto pos_inp = std::make_unique<llm_graph_input_qwen4exp_rg_pos>(r0[g], w[g], (int64_t) R, n_pos);
        pos_inp->pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pos*w[g]);
        ggml_set_input(pos_inp->pos);
        lane_pos[g] = pos_inp->pos;
        res->add_input(std::move(pos_inp));
    }

    // the layer inputs: each lane's rows of the embedding's wide residual
    ggml_tensor * inpL[RG_MAX_LANES] = {};
    for (int g = 0; g < G; ++g) {
        inpL[g] = ggml_view_3d(ctx0, res_hc, n_embd, hc, w[g], res_hc->nb[1], res_hc->nb[2], r0[g]*res_hc->nb[2]);
    }

    rg_pre pend[RG_MAX_LANES];
    ggml_tensor * tap_in[RG_MAX_LANES] = {};
    auto rs_of = [&](int g) { return g == 0 || !lane_rs ? inp->get_recr() : lane_rs.get(); };
    const bool ple_skip = std::getenv("WP_PLE_SKIP") != nullptr;

    // S_pre(g,l): PLE, attention, the FFN mixes, the expert issue, and the gated shared expert
    auto pre = [&](int g, int il) {
        graph & L = *ln[g];
        const auto & layer = model.layers[il];
        ggml_tensor * x = inpL[g];
        GGML_ASSERT(x->ne[2] == w[g] && "row-group lane: layer input rows != lane width");

        if (hparams.is_ple(il) && !ple_skip) {
            x = L.build_ple(rs_of(g), mctx_hyb, x, il);
            GGML_ASSERT(x->ne[2] == w[g] && "row-group lane: PLE output rows != lane width");
        }

        auto attn_mix = L.build_hc_mix(x,
                layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up,
                layer.hc_attn_inject, layer.hc_attn_down_inject, il);
        ggml_tensor * cur = attn_mix.cur;
        GGML_ASSERT(cur->ne[1] == w[g] && "row-group lane: attention input rows != lane width");
        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recr(il)) {
            cur = L.build_layer_attn_linear(rs_of(g), cur, il);
        } else {
            cur = L.build_layer_attn(lane_attn[g].get(), mctx_hyb, lane_kpool[g].get(), cur, lane_pos[g], il);
        }

        x = L.build_hc_combine(x, cur, attn_mix.inject, attn_mix.inject_activated, il);

        auto ffn_mix = L.build_hc_mix(x,
                layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up,
                layer.hc_ffn_inject, layer.hc_ffn_down_inject, il);

        auto issued = L.build_layer_ffn_issue(ffn_mix.cur, il);

        pend[g].res_hc  = x;
        pend[g].inject  = ffn_mix.inject;
        pend[g].inject_activated = ffn_mix.inject_activated;
        pend[g].moe_out = issued.first;
        pend[g].shexp   = issued.second;
        ggml_build_forward_expand(gf, pend[g].res_hc);
        ggml_build_forward_expand(gf, pend[g].shexp);
    };

    // S_post(g,l): wait, add, the FFN combine. The result is the lane's next layer input.
    auto post = [&](int g, int il) {
        graph & L = *ln[g];
        ggml_tensor * cur = L.complete_moe_dispatch(pend[g].moe_out, pend[g].shexp, il);
        L.cb(cur, "ffn_out", il);

        ggml_tensor * x = L.build_hc_combine(pend[g].res_hc, cur, pend[g].inject, pend[g].inject_activated, il);
        L.cb(x, "l_last", il);
        ggml_build_forward_expand(gf, x);
        inpL[g] = x;
    };

    for (const dsv41_rg_step & s : qwen4exp_row_group_schedule(G, n_layer)) {
        const int il = s.layer;
        if (s.kind == dsv41_rg_kind::POST) {
            post(s.group, il);
            continue;
        }

        // the layer-input tap: each lane's rows are captured before its PRE overwrites them; the last lane's PRE
        // concatenates all lanes in order
        const bool tap = (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il];
        if (tap) {
            tap_in[s.group] = inpL[s.group];
            if (s.group == G - 1) {
                ggml_tensor * whole = tap_in[0];
                for (int g = 1; g < G; ++g) {
                    whole = ggml_concat(ctx0, whole, tap_in[g], 2);
                }
                if (whole->type != GGML_TYPE_F32) {
                    whole = ggml_cast(ctx0, whole, GGML_TYPE_F32);
                }
                res->t_layer_inp[il] = hc_stream_mean(ctx0, whole);
                cb(res->t_layer_inp[il], "layer_inp_hc_mean", il);
                ggml_build_forward_expand(gf, res->t_layer_inp[il]);
            }
        }
        pre(s.group, il);
    }

    // rows back in order for the shared head (out_ids, output norm, lm_head)
    ggml_tensor * whole_hc = inpL[0];
    for (int g = 1; g < G; ++g) {
        whole_hc = ggml_concat(ctx0, whole_hc, inpL[g], 2);
    }
    res_hc = whole_hc;
    GGML_ASSERT(res_hc->ne[2] == (int64_t) R);

    return true;
}

// WP_DECODE_SEQ_LANES=G (or its older name WP_SPINE_SEQ_LANES=G; decode, G = 2..4; default off): the trunk as G
// sequence lanes. The ubatch's N sequences are consecutive (split_equal, one cache stream each, seq-major rows: sequence s
// owns rows [s*nst, (s+1)*nst)), and lane g takes a run of ns[g] whole sequences from s0[g]. Lanes are independent (no
// state is handed from one lane to the next), so each lane has its own recurrent input over its sequences and attends
// over its own streams. Otherwise the same lane builders, inputs and schedule as build_trunk_row_groups.
//
// DESIGN (why and how)
//   Goal: overlap one lane's host-side expert work (issue, local page-ins, remote round trip) with the other lane's GPU
//   dense segment. Decode per layer is otherwise serial: dense -> issue -> prepare/remote -> experts -> next layer.
//   - Partition: whole sequences, contiguous in the ubatch (seq-major under equal_seqs). N=3, G=2 -> lanes {s0,s1},{s2}
//     (the first N % G lanes take one more). A DFlash2 verify ubatch (3 x 4 rows) gives lanes of 8 and 4 rows.
//   - Builders: one graph(lane_params[g], no_build) per lane over a sliced ubatch copy (token/seq_id/output/... offset by
//     r0[g]; seq_idx remapped per lane). lane_params outlive the build (llm_graph_context keeps a ubatch reference).
//   - KV: one stream per sequence. Each lane writes through views of the parent's k/v idxs (its rows) and reads only its
//     own streams [strm0, strm0 + nstrm) of K/V (build_attn_qsa view; turbo LUT op_params copied over).
//   - QSA k-pool: a lane copy of the shared kpool input with k_idxs sliced, tok0 = r0, vis_n = R, plus a per-lane
//     select input (rg_sel) or WP_QSA_LANE_OWN_POOLS own-pool inputs. The pool inputs themselves are shared.
//   - GDN / conv recurrent state: per sequence, so lanes own disjoint state rows. A lane copy of the parent rs input
//     with seq0/nseq set and s_copy/n_replay/gdn_log_idx viewed over its sequences. No rs_read_head (prefill's lane B
//     replay is not needed: nothing crosses lanes). lane_safe(N) requires n_rs == N so the windows tile the rows.
//     DFlash2 verify rollback (n_replay / gdn_log_idx) is per sequence and is sliced the same way.
//   - hc state: res_hc is per row; each lane carries a [n_embd, hc, w] view of the embedding's wide residual.
//   - PLE: one full-width input per PLE layer shared by the lanes (ple_rows), each lane reading its rows.
//   - Draft tap (DFlash2 layers via cparams.embeddings_layer_inp): each lane's layer input is captured before its PRE,
//     and the last lane's PRE concatenates the lanes in order and takes the hc-mean -> same rows, same order as off.
//   - Expert dispatch: each lane's issue/wait is keyed (layer, row_group_idx = g) in the dispatcher (op_context key,
//     wait slot, local partial key il*8 + g + 1, decode gate slot), i.e. G independent dispatches per layer. Sync CPU
//     issue: rg_stage (hint stash, see below). Async decode publish: rg_big (each lane its own request, hints from lane 0
//     only). Schedule: qwen4exp_row_group_schedule (PRE A0, PRE B0, then POST g / PRE g at l+1 interleaved), so lane A's
//     wait sits behind lane B's dense work in graph order.
//   - Output rows: lane outputs are concatenated along rows in lane order = original row order (lanes are contiguous
//     runs), then the shared head (out_ids, final mixer, lm_head) runs once, unchanged.
//   PERFORMANCE PREREQUISITE: with the CPU issue op every lane's issue is its own graph split and forces a full-stream
//   sync, so nothing overlaps and lanes are slower (2026-11-17, par3 with CPU issue: 53 t/s with 2 lanes, 25 t/s with 3).
//   Lanes need the async GPU issue underneath: WP_ASYNC_ISSUE_GPU=1 WP_ASYNC_ISSUE_DECODE=1.
//   Hint stash: on the sync issue path a seq lane takes the dispatcher's rg_stage branch (lanes 0..G-2 stash their routing,
//   lane G-1 emits the per-layer hints over the union); row_group_lanes() returns G for ops of <= 64 rows.
bool llama_model_qwen4exp::graph::build_trunk_seq_lanes(
        const llm_graph_params & params,
        llm_graph_input_mem_hybrid * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool * inp_kpool,
        int64_t hc,
        ggml_tensor *& res_hc) {
    const char * e = std::getenv("WP_DECODE_SEQ_LANES");
    if (e == nullptr) {
        e = std::getenv("WP_SPINE_SEQ_LANES");
    }
    if (e == nullptr || e[0] < '2' || e[0] > '4' || e[1] != '\0') {
        return false;
    }
    const int G = e[0] - '0';

    // WP_QSA_LANE_OWN_POOLS=1: as in build_trunk_row_groups
    static const bool own_pools = [] {
        const char * o = std::getenv("WP_QSA_LANE_OWN_POOLS");
        return o != nullptr && o[0] == '1' && o[1] == '\0';
    }();

    const uint32_t R   = ubatch.n_tokens;
    const uint32_t N   = ubatch.n_seqs;
    const uint32_t nst = ubatch.n_seq_tokens;

    uint32_t max_rows = 64;
    if (const char * m = std::getenv("WP_SPINE_SEQ_LANES_MAX_ROWS")) {
        max_rows = (uint32_t) std::max(1, std::atoi(m));
    }

    // lane g takes ns[g] sequences from s0[g]; the first N % G lanes take one more than the rest
    int64_t s0[RG_MAX_LANES] = {};
    int64_t ns[RG_MAX_LANES] = {};
    int64_t r0[RG_MAX_LANES] = {};
    int64_t w[RG_MAX_LANES]  = {};
    if ((uint32_t) G <= N) {
        int64_t s = 0;
        for (int g = 0; g < G; ++g) {
            ns[g] = (int64_t) N / G + (g < (int64_t) N % G ? 1 : 0);
            s0[g] = s;
            r0[g] = s0[g] * (int64_t) nst;
            w[g]  = ns[g] * (int64_t) nst;
            s    += ns[g];
        }
    }

    // one id per row, row i of sequence i / nst, and the ubatch's unique ids are the sequences in order
    bool seq_rows_ok = nst > 0 && R == N * nst && ubatch.n_seqs_unq == N && ubatch.seq_id != nullptr &&
                       ubatch.n_seq_id != nullptr && ubatch.seq_id_unq != nullptr;
    for (uint32_t i = 0; seq_rows_ok && i < R; ++i) {
        seq_rows_ok = ubatch.n_seq_id[i] == 1 && ubatch.seq_id[i][0] == ubatch.seq_id_unq[i / nst];
    }
    // The attention cache's K/V view spans the contiguous stream range [min, max] of the ubatch's streams
    // (llama_kv_cache::get_k, seq_to_stream is the identity with several streams). A lane slices it at stream index s0[g],
    // which is right only if the ubatch's sequence ids are consecutive and ascending (e.g. slots {0,2} with slot 1 idle
    // give a 3-stream view for 2 sequences, and lane 1 would attend over slot 1's stream).
    bool seq_ids_dense = seq_rows_ok;
    for (uint32_t s = 1; seq_ids_dense && s < N; ++s) {
        seq_ids_dense = ubatch.seq_id_unq[s] == ubatch.seq_id_unq[s - 1] + 1;
    }

    const llama_kv_cache_context * attn_ctx = mctx_hyb->get_attn();
    const char * why = nullptr;
    if (params.gtype != LLM_GRAPH_TYPE_DEFAULT) {
        why = "not-default-graph";
    } else if (params.cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT || params.cparams.ctx_other != nullptr) {
        why = "draft-context";
    } else if (layer_cut) {
        why = "layer-cut";
    } else if (ubatch.embd != nullptr || ubatch.type != nullptr || ubatch.token == nullptr) {
        why = "embd-ubatch";
    } else if (ubatch.pos == nullptr) {
        why = "no-pos";
    } else if (!ubatch.equal_seqs() || N < 2 || (uint32_t) G > N) {
        why = "seq-shape";
    } else if (!seq_rows_ok) {
        why = "seq-rows";
    } else if (!seq_ids_dense) {
        why = "seq-ids-gap";
    } else if (R > max_rows) {
        why = "rows-over-max";
    } else if (std::getenv("WP_SCORE_SUMMARY") != nullptr) {
        why = "env-score-summary";
    } else if (const char * hr = std::getenv("WP_HINT_ROUTER2"); hr != nullptr && std::atoi(hr) > 0) {
        why = "env-hint-router2";
    } else if (const char * lp = std::getenv("WP_LOCAL_GPU_PREDICT"); lp != nullptr && lp[0] == '1' && lp[1] == '\0') {
        why = "env-local-gpu-predict";
    } else if (expert_dispatch == nullptr || !moe_dispatch_split_shexp) {
        why = "no-split-dispatch";
    } else if (expert_dispatch->dispatch_chunks() != 1) {
        why = "dispatch-chunks";
    } else if (inp_kpool == nullptr || inp_kpool->pool_vis == nullptr) {
        why = "no-kpool";
    } else if (mctx_hyb->get_n_stream() < N) {
        // one cache stream per sequence: the lanes' stream slices need the ubatch to span all of its sequences
        why = "streams";
    } else if (inp->get_recr() == nullptr || inp->get_recr()->s_gdn_in_place) {
        // the in-place replay op reads its state rows from the cache and asserts verify-width ubatches only
        why = "gdn-inplace";
    } else if (mctx_hyb->get_recr() == nullptr || !mctx_hyb->get_recr()->lane_safe(N)) {
        why = "rs-not-lane-safe";
    } else if (attn_ctx == nullptr || inp->get_attn()->is_paged || inp->get_attn()->get_k_idxs() == nullptr ||
               inp->get_attn()->get_v_idxs() == nullptr ||
               inp->get_attn()->get_k_idxs()->ne[0] != (int64_t) R || inp->get_attn()->get_v_idxs()->ne[0] != (int64_t) R) {
        why = "attn-idxs";
    } else {
        for (int il = 0; il < n_layer && why == nullptr; ++il) {
            if (!hparams.is_recr(il) && hparams.dsv4_compress_ratios[il] == 0) {
                why = "dense-layer";
            } else if (model.layers[il].ffn_gate_inp == nullptr || model.layers[il].ffn_up_shexp == nullptr) {
                why = "no-shexp";
            }
        }
    }

    if (std::getenv("WP_SPINE_SEQ_LANES_LOG") != nullptr) {
        char wbuf[160] = "";
        size_t nw = 0;
        for (int g = 0; g < G; ++g) {
            nw += (size_t) snprintf(wbuf + nw, sizeof(wbuf) - nw, "%s%lld", g ? "," : "", (long long) ns[g]);
        }
        LLAMA_LOG_WARN("%s: seq lanes G=%d %s R=%u N=%u nst=%u lanes=%d seqs=%s n_layer=%d reason=%s\n", __func__,
                G, why ? "fallback" : "active", R, N, nst, G, wbuf, (int) n_layer, why ? why : "active");
    } else {
        // once per distinct reason (and once for the first active build), so a refused gate is visible without _LOG
        static std::mutex mu;
        static std::vector<std::string> seen;
        const std::string key = why ? why : "active";
        std::lock_guard<std::mutex> lock(mu);
        if (std::find(seen.begin(), seen.end(), key) == seen.end()) {
            seen.push_back(key);
            LLAMA_LOG_WARN("%s: decode seq lanes G=%d %s (R=%u N=%u nst=%u reason=%s; logged once per reason)\n",
                    __func__, G, why ? "fallback" : "active", R, N, nst, key.c_str());
        }
    }
    if (why != nullptr) {
        return false;
    }

    const int64_t n_pos = hparams.n_pos_per_embd();

    // the lanes' PLE rows: one full-width input per PLE layer, made by whichever lane gets there first
    std::map<int, ggml_tensor *> ple_rows;
    rg_lane_ctx lane_ctx[RG_MAX_LANES];

    std::unique_ptr<graph> ln[RG_MAX_LANES];
    std::unique_ptr<llm_graph_input_attn_kv> lane_attn[RG_MAX_LANES];
    std::unique_ptr<llm_graph_input_kpool>   lane_kpool[RG_MAX_LANES];
    std::unique_ptr<llm_graph_input_rs>      lane_rs[RG_MAX_LANES];
    ggml_tensor * lane_pos[RG_MAX_LANES] = {};
    // each lane's seq_idx, indexed by sequence id: the lane's own sequences get their local index, others -1
    int32_t lane_seq_idx[RG_MAX_LANES][LLAMA_MAX_SEQ];

    // the lane builders keep a reference to their params' ubatch, so all lanes' params live for the whole build
    llm_graph_params lane_params[RG_MAX_LANES] = { params, params, params, params };
    for (int g = 0; g < G; ++g) {
        for (int32_t & x : lane_seq_idx[g]) {
            x = -1;
        }
        for (int64_t j = 0; j < ns[g]; ++j) {
            lane_seq_idx[g][ubatch.seq_id_unq[s0[g] + j]] = (int32_t) j;
        }

        llama_ubatch u = ubatch;
        u.n_tokens       = (uint32_t) w[g];
        u.n_seq_tokens   = (uint32_t) nst;
        u.n_seqs         = (uint32_t) ns[g];
        u.n_seqs_unq     = (uint32_t) ns[g];
        u.b_equal_seqs   = 1;
        u.token          = ubatch.token + r0[g];
        u.embd           = nullptr;
        u.embd_state     = nullptr;
        u.embd_row       = nullptr;
        u.type           = nullptr;
        u.n_seq_id       = ubatch.n_seq_id + r0[g];
        u.seq_id         = ubatch.seq_id + r0[g];
        u.seq_id_unq     = ubatch.seq_id_unq + s0[g];
        u.seq_idx        = lane_seq_idx[g];
        u.output         = ubatch.output ? ubatch.output + r0[g] : nullptr;
        u.decision_order = ubatch.decision_order ? ubatch.decision_order + r0[g] : nullptr;
        // u.pos stays the full array: it is section-major, so a lane cannot take a plain slice of it

        lane_params[g].ubatch = u;
        ln[g].reset(new graph(lane_params[g], no_build{}));

        graph & L = *ln[g];
        L.row_group_idx = g;
        L.row_group_count = G;
        // lanes are independent sequences: no lane reads the state another lane wrote
        L.rs_read_head  = false;
        lane_ctx[g].r0   = r0[g];
        lane_ctx[g].R    = (int64_t) R;
        lane_ctx[g].ple_rows = &ple_rows;
        lane_ctx[g].strm0 = s0[g];
        lane_ctx[g].nstrm = ns[g];
        L.rg_lane = &lane_ctx[g];
    }
    // the lane builders reset this result's params; the full ubatch's are restored for the rest of the build
    res->set_params(params);

    // each lane's recurrent input: the parent's index tensors viewed over the lane's sequences (n_rs == N, so each
    // sequence's cell is one index entry). seq0/nseq make the state reads and writes address the lane's cells.
    const llm_graph_input_rs * P = inp->get_recr();
    for (int g = 0; g < G; ++g) {
        auto rs = std::make_unique<llm_graph_input_rs>(*P);
        rs->seq0 = (uint32_t) s0[g];
        rs->nseq = (uint32_t) ns[g];

        const size_t o = (size_t) s0[g];
        rs->s_copy      = ggml_view_1d(ctx0, P->s_copy, ns[g], o*P->s_copy->nb[0]);
        rs->s_copy_main = ggml_view_1d(ctx0, P->s_copy, ns[g], o*P->s_copy->nb[0]);
        if (P->s_copy_s != nullptr) {
            rs->s_copy_s      = ggml_view_1d(ctx0, P->s_copy_s, ns[g], o*P->s_copy_s->nb[0]);
            rs->s_copy_s_main = ggml_view_1d(ctx0, P->s_copy_s, ns[g], o*P->s_copy_s->nb[0]);
        }
        if (P->n_replay != nullptr) {
            rs->n_replay = ggml_view_1d(ctx0, P->n_replay, ns[g], o*P->n_replay->nb[0]);
        }
        if (P->gdn_log_idx != nullptr) {
            // K log rows per sequence: gdn_log_idx is [N*K]
            GGML_ASSERT(P->gdn_log_idx->ne[0] % N == 0 && "seq lanes: gdn_log_idx is not per sequence");
            const int64_t K = P->gdn_log_idx->ne[0] / (int64_t) N;
            rs->gdn_log_idx = ggml_view_1d(ctx0, P->gdn_log_idx, ns[g]*K, o*K*P->gdn_log_idx->nb[0]);
        }
        // s_copy_tail is not used by a lane (a lane has no custom state getter, see build_rs), so it stays the parent's
        lane_rs[g] = std::move(rs);
    }

    // the lane first rows: lane g = [bounds[g], bounds[g+1])
    std::vector<int64_t> bounds((size_t) G + 1);
    for (int g = 0; g < G; ++g) {
        bounds[g] = r0[g];
    }
    bounds[G] = (int64_t) R;

    ggml_tensor * lane_sel[RG_MAX_LANES] = {};
    for (int g = 0; g < G; ++g) {
        // the attention indices of the lane's rows, as views of the full ubatch's (not registered)
        lane_attn[g] = std::make_unique<llm_graph_input_attn_kv>(*inp->get_attn());
        lane_attn[g]->self_k_idxs = ggml_view_1d(ctx0, inp->get_attn()->self_k_idxs, w[g],
                r0[g]*inp->get_attn()->self_k_idxs->nb[0]);
        lane_attn[g]->self_v_idxs = ggml_view_1d(ctx0, inp->get_attn()->self_v_idxs, w[g],
                r0[g]*inp->get_attn()->self_v_idxs->nb[0]);

        // the k-pool with the lane's rows (not registered); its pool inputs are shared
        lane_kpool[g] = std::make_unique<llm_graph_input_kpool>(*inp_kpool);
        lane_kpool[g]->k_idxs = ggml_view_1d(ctx0, inp_kpool->k_idxs, w[g], r0[g]*inp_kpool->k_idxs->nb[0]);
        lane_kpool[g]->tok0   = r0[g];
        lane_kpool[g]->vis_n  = (int64_t) R;
        if (hparams.indexer_kpool_inplace && own_pools) {
            // WP_QSA_LANE_OWN_POOLS: the lane pools only its own fresh pools, in place of the full-size select row
            const int64_t M = qsa_lane_own_bound(ubatch, r0[g], w[g], (int64_t) inp_kpool->kpool, (int64_t) inp_kpool->n_new);
            auto own_inp = std::make_unique<llm_graph_input_qwen4exp_rg_own>(inp_kpool, g, bounds, M);
            own_inp->own_members = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t) inp_kpool->kpool*M);
            own_inp->own_pos     = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*M);
            own_inp->own_rep     = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, M);
            own_inp->own_sel     = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, M);
            ggml_set_input(own_inp->own_members);
            ggml_set_input(own_inp->own_pos);
            ggml_set_input(own_inp->own_rep);
            ggml_set_input(own_inp->own_sel);
            lane_kpool[g]->own_members = own_inp->own_members;
            lane_kpool[g]->own_pos     = own_inp->own_pos;
            lane_kpool[g]->own_rep     = own_inp->own_rep;
            lane_kpool[g]->own_sel     = own_inp->own_sel;
            lane_kpool[g]->own_M       = M;
            res->add_input(std::move(own_inp));
        } else if (hparams.indexer_kpool_inplace) {
            auto sel_inp = std::make_unique<llm_graph_input_qwen4exp_rg_sel>(inp_kpool, g, bounds);
            sel_inp->sel_t = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, inp_kpool->n_new);
            ggml_set_input(sel_inp->sel_t);
            lane_sel[g] = sel_inp->sel_t;
            res->add_input(std::move(sel_inp));
            lane_kpool[g]->new_pool_sel = lane_sel[g];
        }

        auto pos_inp = std::make_unique<llm_graph_input_qwen4exp_rg_pos>(r0[g], w[g], (int64_t) R, n_pos);
        pos_inp->pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pos*w[g]);
        ggml_set_input(pos_inp->pos);
        lane_pos[g] = pos_inp->pos;
        res->add_input(std::move(pos_inp));
    }

    // the layer inputs: each lane's rows of the embedding's wide residual
    ggml_tensor * inpL[RG_MAX_LANES] = {};
    for (int g = 0; g < G; ++g) {
        inpL[g] = ggml_view_3d(ctx0, res_hc, n_embd, hc, w[g], res_hc->nb[1], res_hc->nb[2], r0[g]*res_hc->nb[2]);
    }

    rg_pre pend[RG_MAX_LANES];
    ggml_tensor * tap_in[RG_MAX_LANES] = {};
    auto rs_of = [&](int g) { return lane_rs[g].get(); };
    const bool ple_skip = std::getenv("WP_PLE_SKIP") != nullptr;

    // S_pre(g,l): PLE, attention, the FFN mixes, the expert issue, and the gated shared expert
    auto pre = [&](int g, int il) {
        graph & L = *ln[g];
        const auto & layer = model.layers[il];
        ggml_tensor * x = inpL[g];
        GGML_ASSERT(x->ne[2] == w[g] && "seq lane: layer input rows != lane width");

        if (hparams.is_ple(il) && !ple_skip) {
            x = L.build_ple(rs_of(g), mctx_hyb, x, il);
            GGML_ASSERT(x->ne[2] == w[g] && "seq lane: PLE output rows != lane width");
        }

        auto attn_mix = L.build_hc_mix(x,
                layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up,
                layer.hc_attn_inject, layer.hc_attn_down_inject, il);
        ggml_tensor * cur = attn_mix.cur;
        GGML_ASSERT(cur->ne[1] == w[g] && "seq lane: attention input rows != lane width");
        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recr(il)) {
            cur = L.build_layer_attn_linear(rs_of(g), cur, il);
        } else {
            cur = L.build_layer_attn(lane_attn[g].get(), mctx_hyb, lane_kpool[g].get(), cur, lane_pos[g], il);
        }

        x = L.build_hc_combine(x, cur, attn_mix.inject, attn_mix.inject_activated, il);

        auto ffn_mix = L.build_hc_mix(x,
                layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up,
                layer.hc_ffn_inject, layer.hc_ffn_down_inject, il);

        auto issued = L.build_layer_ffn_issue(ffn_mix.cur, il);

        pend[g].res_hc  = x;
        pend[g].inject  = ffn_mix.inject;
        pend[g].inject_activated = ffn_mix.inject_activated;
        pend[g].moe_out = issued.first;
        pend[g].shexp   = issued.second;
        ggml_build_forward_expand(gf, pend[g].res_hc);
        ggml_build_forward_expand(gf, pend[g].shexp);
    };

    // S_post(g,l): wait, add, the FFN combine. The result is the lane's next layer input.
    auto post = [&](int g, int il) {
        graph & L = *ln[g];
        ggml_tensor * cur = L.complete_moe_dispatch(pend[g].moe_out, pend[g].shexp, il);
        L.cb(cur, "ffn_out", il);

        ggml_tensor * x = L.build_hc_combine(pend[g].res_hc, cur, pend[g].inject, pend[g].inject_activated, il);
        L.cb(x, "l_last", il);
        ggml_build_forward_expand(gf, x);
        inpL[g] = x;
    };

    for (const dsv41_rg_step & s : qwen4exp_row_group_schedule(G, n_layer)) {
        const int il = s.layer;
        if (s.kind == dsv41_rg_kind::POST) {
            post(s.group, il);
            continue;
        }

        // the layer-input tap: each lane's rows are captured before its PRE overwrites them; the last lane's PRE
        // concatenates all lanes in order
        const bool tap = (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il];
        if (tap) {
            tap_in[s.group] = inpL[s.group];
            if (s.group == G - 1) {
                ggml_tensor * whole = tap_in[0];
                for (int g = 1; g < G; ++g) {
                    whole = ggml_concat(ctx0, whole, tap_in[g], 2);
                }
                if (whole->type != GGML_TYPE_F32) {
                    whole = ggml_cast(ctx0, whole, GGML_TYPE_F32);
                }
                res->t_layer_inp[il] = hc_stream_mean(ctx0, whole);
                cb(res->t_layer_inp[il], "layer_inp_hc_mean", il);
                ggml_build_forward_expand(gf, res->t_layer_inp[il]);
            }
        }
        pre(s.group, il);
    }

    // rows back in order for the shared head (out_ids, output norm, lm_head)
    ggml_tensor * whole_hc = inpL[0];
    for (int g = 1; g < G; ++g) {
        whole_hc = ggml_concat(ctx0, whole_hc, inpL[g], 2);
    }
    res_hc = whole_hc;
    GGML_ASSERT(res_hc->ne[2] == (int64_t) R);

    return true;
}
