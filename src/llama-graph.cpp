#include "llama-graph.h"

#include "ggml-ml8.h"
#include "llama-ml8-registry.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "llama-batch.h"
#include "llama-cparams.h"
#include "llama-sampler.h"

#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-paged.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-dsa-iswa.h"
#include "llama-kv-cache-msa.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-recurrent.h"
#include "pipeline/pipe-expert-dispatch-graph.h"
#include "pipeline/pipe-local-experts.h"

#include <atomic>
#include <cassert>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <array>
#include <cstring>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>

// dedup helpers

static ggml_tensor * build_attn_inp_kq_mask(
        ggml_context * ctx,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams,
        bool force_f16 = false) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;
    const auto n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;

    // flash attention and the lightning indexer require an f16 mask
    const auto type = (cparams.flash_attn || force_f16) ? GGML_TYPE_F16 : GGML_TYPE_F32;

    ggml_tensor * res = ggml_new_tensor_4d(ctx, type, n_kv, n_tokens/n_stream, 1, n_stream);
    ggml_set_input(res);
    ggml_set_name(res, "attn_inp_kq_mask");

    return res;
}

static bool can_reuse_kq_mask(
        ggml_tensor * kq_mask,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;
    const auto n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;

    bool res = true;

    res &= (kq_mask->ne[0] == n_kv);
    res &= (kq_mask->ne[1] == n_tokens/n_stream);
    res &= (kq_mask->ne[2] == 1);
    res &= (kq_mask->ne[3] == n_stream);

    return res;
}

static bool can_reuse_attn_mask(
        const llm_attn_mask & attn_mask,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams) {
    const uint32_t n_kv_rows = cparams.fused_kv_rows ? mctx->get_n_kv_rows() : 0;
    const uint32_t n_slices  = llama_kv_cache::get_n_kv_slices(ubatch);
    const auto     n_tokens  = ubatch.n_tokens;

    // the current ubatch uses rows only when rows are enabled and it can split into streams
    const bool use_rows = n_kv_rows > 0 && n_slices > 0;

    // the previous mask and the current ubatch must agree on the layout
    if (use_rows != (attn_mask.rows != nullptr)) {
        return false;
    }

    if (!use_rows) {
        return can_reuse_kq_mask(attn_mask.raw, mctx, ubatch, cparams);
    }

    bool res = true;
    res &= attn_mask.n_kv == mctx->get_n_kv();
    res &= attn_mask.rows->ne[0] == n_kv_rows;
    res &= attn_mask.rows->ne[1] == n_slices;
    res &= attn_mask.raw->ne[0] == n_kv_rows;
    res &= attn_mask.raw->ne[1] == n_tokens/n_slices;
    res &= attn_mask.raw->ne[3] == n_slices;

    return res;
}

// KQ mask over the cell lists of kv_rows, or over the whole cache if kv_rows is not used
static llm_attn_mask build_attn_inp_attn_mask(
        ggml_context * ctx,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams) {
    llm_attn_mask attn_mask;

    attn_mask.n_kv = mctx->get_n_kv();

    const uint32_t n_kv_rows = cparams.fused_kv_rows ? mctx->get_n_kv_rows() : 0;

    if (n_kv_rows == 0) {
        attn_mask.rows = nullptr;
        attn_mask.raw = build_attn_inp_kq_mask(ctx, mctx, ubatch, cparams);
    } else {
        const uint32_t n_slices = llama_kv_cache::get_n_kv_slices(ubatch);

        attn_mask.rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv_rows, n_slices);
        ggml_set_input(attn_mask.rows);
        ggml_set_name(attn_mask.rows, "attn_inp_kv_rows");

        attn_mask.raw = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv_rows, ubatch.n_tokens/n_slices, 1, n_slices);
        ggml_set_input(attn_mask.raw);
        ggml_set_name(attn_mask.raw, "attn_inp_kq_mask");
    }

    return attn_mask;
}

// impl

void llm_graph_input_embd::set_input(const llama_ubatch * ubatch) {
    if (ubatch->token) {
        const int64_t n_tokens = ubatch->n_tokens;

        ggml_backend_tensor_set(tokens, ubatch->token, 0, n_tokens*ggml_element_size(tokens));
    }

    if (ubatch->embd_row && embd_rows) {
        const int64_t n_tokens = ubatch->n_tokens;

        ggml_backend_tensor_set(embd_rows, ubatch->embd_row, 0, n_tokens*ggml_element_size(embd_rows));
    }

    if (ubatch->embd && embd && !ubatch->is_mixed()) {
        GGML_ASSERT(n_embd == embd->ne[0]);

        const int64_t n_tokens = ubatch->n_tokens;

        ggml_backend_tensor_set(embd, ubatch->embd, 0, n_tokens*n_embd*ggml_element_size(embd));
    }

    if (ubatch->is_mixed() && embd) {
        GGML_ASSERT(mixed_tokens && mixed_slots && mixed_embd && "mixed token/embd ubatch is not supported here");

        std::vector<int32_t> ids;
        std::vector<int64_t> slots;
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            if (!ubatch->type[i]) {
                ids.push_back(ubatch->token[i]);
                slots.push_back(i);
            }
        }
        GGML_ASSERT((int64_t) ids.size() == mixed_tokens->ne[0]);
        GGML_ASSERT(n_embd == mixed_embd->ne[0]);

        ggml_backend_tensor_set(mixed_tokens, ids.data(),    0, ggml_nbytes(mixed_tokens));
        ggml_backend_tensor_set(mixed_slots,  slots.data(),  0, ggml_nbytes(mixed_slots));
        ggml_backend_tensor_set(mixed_embd,   ubatch->embd,  0, ggml_nbytes(mixed_embd));
    }

    if (scale_rows) {
        const int64_t n_tokens = ubatch->n_tokens;

        std::vector<float> data(n_tokens);
        for (int64_t i = 0; i < n_tokens; ++i) {
            const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[i]);
            data[i] = is_embd ? 1.0f : scale_tok;
        }
        ggml_backend_tensor_set(scale_rows, data.data(), 0, ggml_nbytes(scale_rows));
    }
}

// Key stride of local_expert_partials: one block per layer for row_group_idx -1 .. k_offset_groups - 1.
static constexpr int64_t k_local_partial_stride = 8;
static_assert(k_local_partial_stride > pipe_local_experts::k_offset_groups, "local partial key stride too small");

// WP_LOCAL_SKIP_DIAG=1 (default off, read once): stderr diagnostics for the first 200 local-node builds and the first 200
// complete_moe_dispatch skip evaluations.
static bool local_skip_diag_on() {
    static const bool on = [] {
        const char * e = std::getenv("WP_LOCAL_SKIP_DIAG");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return on;
}
static std::atomic<int> g_local_skip_diag_build{ 0 };
static std::atomic<int> g_local_skip_diag_eval{ 0 };

// Registered shapes of the fused MoE route op (GGML_OP_MOE_ROUTE_POST). The CUDA kernel is specialised to these
// (MR_E / MR_K in ggml-cuda/moe-route-fused.cu). Any other shape keeps the generic op chain.
struct moe_route_post_shape {
    int64_t n_expert;
    int64_t n_expert_used;
};
static constexpr moe_route_post_shape k_moe_route_post_shapes[] = {
    { 512, 10 },
};

static bool moe_route_post_shape_registered(int64_t n_expert, int64_t n_expert_used) {
    for (const moe_route_post_shape & s : k_moe_route_post_shapes) {
        if (s.n_expert == n_expert && s.n_expert_used == n_expert_used) {
            return true;
        }
    }
    return false;
}

// number of token rows of the mixed path, a non-mixed ubatch is sized for the worst case
static int64_t llm_graph_n_tok_rows(const llama_ubatch & ubatch) {
    if (!ubatch.is_mixed()) {
        return ubatch.n_tokens;
    }
    int64_t n = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        n += !ubatch.type[i];
    }
    return n;
}

bool llm_graph_input_embd::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= (!params.ubatch.token) || (tokens && tokens->ne[0] == params.ubatch.n_tokens);
    res &= (!params.ubatch.embd)  || (embd   &&   embd->ne[1] == params.ubatch.n_tokens);
    res &= (!mixed_tokens) || mixed_tokens->ne[0] == llm_graph_n_tok_rows(params.ubatch);
    res &= (!mixed_embd)   || mixed_embd->ne[1]   == params.ubatch.n_tokens;
    res &= (!scale_rows) || scale_rows->ne[1] == params.ubatch.n_tokens;
    res &= (!params.ubatch.embd_row) || (embd_rows && embd_rows->ne[0] == params.ubatch.n_tokens);

    return res;
}

void llm_graph_input_hidden::set_input(const llama_ubatch * ubatch) {
    if (ubatch->token != nullptr || ubatch->embd == nullptr) {
        throw std::runtime_error(
            "pipeline: a stage without token_embd must be driven by an embd batch "
            "(the previous stage's hidden state), not by token ids");
    }

    GGML_ASSERT(n_embd == hidden->ne[0]);

    const int64_t n_tokens = ubatch->n_tokens;

    ggml_backend_tensor_set(hidden, ubatch->embd, 0, n_tokens*n_embd*ggml_element_size(hidden));
}

bool llm_graph_input_hidden::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= (!params.ubatch.embd) || (hidden && hidden->ne[1] == params.ubatch.n_tokens);

    return res;
}

static thread_local ggml_tensor * g_embd_state_dev_src   = nullptr;
static thread_local int32_t       g_embd_state_dev_shift = 0;

void llm_graph_set_embd_state_device(ggml_tensor * src, int32_t shift) {
    g_embd_state_dev_src   = src;
    g_embd_state_dev_shift = shift;
}

// Copy this ubatch's embd_state rows from the device source where the batch rows allow it.
// Returns false (nothing copied) when the rows are not one ascending run or out of range.
static bool llm_embd_state_from_device(ggml_tensor * h, const llama_ubatch * ubatch, int64_t n_embd_state) {
    ggml_tensor * src = g_embd_state_dev_src;
    if (src == nullptr || ubatch->data == nullptr || ubatch->data->batch_idxs.size() != (size_t) ubatch->n_tokens ||
            src->type != GGML_TYPE_F32 || src->ne[0] != n_embd_state || h->type != GGML_TYPE_F32) {
        return false;
    }
    const auto &  idx   = ubatch->data->batch_idxs;
    const int64_t n     = ubatch->n_tokens;
    const int32_t shift = g_embd_state_dev_shift;
    for (int64_t i = 1; i < n; ++i) {
        if (idx[i] != idx[0] + (int32_t) i) {
            return false;
        }
    }
    // host rows (batch idx < shift) come first in an ascending run
    const int64_t n_host = std::min<int64_t>(std::max<int64_t>(shift - idx[0], 0), n);
    const int64_t n_dev  = n - n_host;
    const int64_t dev0   = idx[0] + n_host - shift;
    if (n_dev > 0 && (dev0 < 0 || dev0 + n_dev > src->ne[1])) {
        return false;
    }
    const size_t row = (size_t) n_embd_state * sizeof(float);
    if (n_host > 0) {
        GGML_ASSERT(ubatch->embd_state && "host embd_state rows required below the device shift");
        ggml_backend_tensor_set(h, ubatch->embd_state, 0, n_host * row);
    }
    if (n_dev > 0) {
        ggml_init_params ip = { 2 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * vctx = ggml_init(ip);
        ggml_tensor * sv = ggml_view_2d(vctx, src, n_embd_state, n_dev, src->nb[1], dev0 * src->nb[1]);
        ggml_tensor * dv = ggml_view_2d(vctx, h, n_embd_state, n_dev, h->nb[1], n_host * h->nb[1]);
        ggml_backend_view_init(sv);
        ggml_backend_view_init(dv);
        ggml_backend_tensor_copy(sv, dv);
        ggml_free(vctx);
    }
    return true;
}

void llm_graph_input_embd_h::set_input(const llama_ubatch * ubatch) {
    ASSERT_EMBD_OR_TOKEN(*ubatch);

    const int64_t n_tokens = ubatch->n_tokens;

    if (ubatch->token) {
        ggml_backend_tensor_set(tokens, ubatch->token, 0, n_tokens*ggml_element_size(tokens));
    } else {
        // note: mtmd embedding input goes through here
        GGML_ASSERT(ubatch->embd);
        GGML_ASSERT(n_embd == embd->ne[0]);

        ggml_backend_tensor_set(embd, ubatch->embd, 0, n_tokens*n_embd*ggml_element_size(embd));
    }

    if (h_rows) {
        GGML_ASSERT(ubatch->data && ubatch->data->embd_state_row.size() == (size_t) n_tokens);
        ggml_backend_tensor_set(h_rows, ubatch->data->embd_state_row.data(), 0, n_tokens*ggml_element_size(h_rows));
        return;
    }

    GGML_ASSERT(ubatch->embd_state && "this graph requires a state embedding, see llama_batch_ext_set_embd_state()");
    GGML_ASSERT(n_embd_state == h->ne[0]);

    if (llm_embd_state_from_device(h, ubatch, n_embd_state)) {
        return;
    }
    ggml_backend_tensor_set(h, ubatch->embd_state, 0, n_tokens*n_embd_state*ggml_element_size(h));
}

bool llm_graph_input_embd_h::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= (!params.ubatch.token)      || (tokens && tokens->ne[0] == params.ubatch.n_tokens);
    res &= (!params.ubatch.embd)       || (embd   && embd->ne[1]   == params.ubatch.n_tokens);
    res &= (!params.ubatch.embd_state) || (h      && h->ne[1]      == params.ubatch.n_tokens);

    const bool has_rows = params.ubatch.data && !params.ubatch.data->embd_state_row.empty();
    res &= has_rows == (h_rows != nullptr);
    res &= !has_rows || h_rows->ne[0] == params.ubatch.n_tokens;

    return res;
}

void llm_graph_input_batch_idxs::set_input(const llama_ubatch * ubatch) {
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ubatch->data && ubatch->data->batch_idxs.size() == (size_t) n_tokens);
    GGML_ASSERT(ggml_backend_buffer_is_host(idxs->buffer));

    int64_t * data = (int64_t *) idxs->data;
    for (int64_t i = 0; i < n_tokens; ++i) {
        data[i] = ubatch->data->batch_idxs[i];
    }
}

bool llm_graph_input_batch_idxs::can_reuse(const llm_graph_params & params) {
    return idxs->ne[0] == params.ubatch.n_tokens;
}

void llm_graph_input_pos::set_input(const llama_ubatch * ubatch) {
    // a leaf the built graph never consumes (row groups read their own per-group
    // RoPE positions) gets no buffer; there is nothing to fill
    if (ubatch->pos && pos && pos->buffer) {
        const int64_t n_tokens = ubatch->n_tokens;

        const bool has_embd = ubatch->is_mixed() || ubatch->token == nullptr;
        if (rope_section_order == LLAMA_ROPE_SECTION_ORDER_TYXZ || !has_embd) {
            ggml_backend_tensor_set(pos, ubatch->pos, 0, n_tokens*n_pos_per_embd*ggml_element_size(pos));
            return;
        }

        // input is always [t, y, x, z]
        // token entries are expanded by the batch to [p, p, p, 0]
        GGML_ASSERT(n_pos_per_embd == 4);

        // slot index per section, slots are t = 0, y = 1, x = 2, z = 3
        std::array<int64_t, 4> slot_of_section = { 0, 1, 2, 3 };
        switch (rope_section_order) {
            case LLAMA_ROPE_SECTION_ORDER_TYXZ: break;
            case LLAMA_ROPE_SECTION_ORDER_ZYXT: slot_of_section = { 3, 1, 2, 0 }; break;
            default: GGML_ABORT("unsupported rope section order");
        }

        std::vector<llama_pos> pos_data(n_tokens*n_pos_per_embd);
        for (int64_t i = 0; i < n_tokens; ++i) {
            const bool is_embd = ubatch->is_mixed() ? ubatch->type[i] != 0 : true;
            for (int64_t s = 0; s < 4; ++s) {
                const int64_t slot = is_embd ? slot_of_section[s] : s;
                pos_data[s*n_tokens + i] = ubatch->pos[slot*n_tokens + i];
            }
        }
        ggml_backend_tensor_set(pos, pos_data.data(), 0, pos_data.size()*ggml_element_size(pos));
    }
}

bool llm_graph_input_pos::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= pos->ne[0] == params.ubatch.n_tokens*n_pos_per_embd;

    return res;
}

void llm_graph_input_attn_temp::set_input(const llama_ubatch * ubatch) {
    if (ubatch->pos && attn_scale) {
        const int64_t n_tokens = ubatch->n_tokens;

        GGML_ASSERT(f_attn_temp_scale != 0.0f);
        GGML_ASSERT(n_attn_temp_floor_scale != 0);

        std::vector<float> attn_scale_data(n_tokens, 0.0f);
        if (attn_temp_pow) {
            // (1 + (pos + offset) / length) ^ power
            for (int i = 0; i < n_tokens; ++i) {
                const double pos = ubatch->pos[i];
                attn_scale_data[i] = (float) std::exp((double) f_attn_temp_scale *
                    std::log1p((pos + f_attn_temp_offset) / (double) n_attn_temp_floor_scale));
            }
        } else {
            for (int i = 0; i < n_tokens; ++i) {
                const float pos = ubatch->pos[i];
                attn_scale_data[i] = std::log(
                    std::floor((pos + f_attn_temp_offset) / n_attn_temp_floor_scale) + 1.0
                ) * f_attn_temp_scale + 1.0;
            }
        }

        ggml_backend_tensor_set(attn_scale, attn_scale_data.data(), 0, n_tokens*ggml_element_size(attn_scale));
    }
}

bool llm_graph_input_attn_temp::can_reuse(const llm_graph_params & params) {
    // only the power form opts in; the log form keeps no reuse
    return attn_temp_pow && attn_scale != nullptr && attn_scale->ne[2] == params.ubatch.n_tokens;
}

void llm_graph_input_pos_bucket::set_input(const llama_ubatch * ubatch) {
    if (pos_bucket) {
        const int64_t n_tokens = ubatch->n_tokens;

        GGML_ASSERT(ggml_backend_buffer_is_host(pos_bucket->buffer));
        GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

        int32_t * data = (int32_t *) pos_bucket->data;

        for (int j = 0; j < n_tokens; ++j) {
            for (int i = 0; i < n_tokens; ++i) {
                data[j*n_tokens + i] = llama_relative_position_bucket(ubatch->pos[i], ubatch->pos[j], hparams.n_rel_attn_bkts, true);
            }
        }
    }
}

void llm_graph_input_pos_bucket_kv::set_input(const llama_ubatch * ubatch) {
    if (pos_bucket) {
        mctx->set_input_pos_bucket(pos_bucket, ubatch);
    }
}

void llm_graph_input_out_ids::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(out_ids);

    // a pipeline-band context that does not own the final layer never consumes
    // out_ids (models gate its ggml_get_rows on il == n_layer - 1), so gallocr
    // leaves it unallocated; likewise a zero-output ubatch has nothing to
    // write. In both cases the input is inert -- skip it.
    if (n_outputs == 0 || out_ids->buffer == nullptr) {
        return;
    }

    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ggml_backend_buffer_is_host(out_ids->buffer));
    int32_t * data = (int32_t *) out_ids->data;

    if (n_outputs == n_tokens) {
        for (int i = 0; i < n_tokens; ++i) {
            data[i] = (int32_t) (i - row_offset);
        }

        return;
    }

    GGML_ASSERT(ubatch->output);

    int n_outputs = 0;

    for (int i = 0; i < n_tokens; ++i) {
        if (ubatch->output[i]) {
            data[n_outputs++] = (int32_t) (i - row_offset);
        }
    }
}

bool llm_graph_input_out_ids::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= n_outputs == params.n_outputs;

    return res;
}

void llm_graph_input_moe_ids::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(ggml_backend_buffer_is_host(ids->buffer));

    const int64_t n_used   = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];

    // seed from the position: new ids for each step, also when the graph is rebuilt
    std::mt19937 rng(ubatch->pos ? (uint32_t) ubatch->pos[0] : 0);

    std::vector<int32_t> perm(n_expert);
    std::iota(perm.begin(), perm.end(), 0);

    int32_t * data = (int32_t *) ids->data;

    // partial Fisher-Yates: n_used distinct experts per token
    for (int64_t i = 0; i < n_tokens; ++i) {
        for (int64_t j = 0; j < n_used; ++j) {
            std::swap(perm[j], perm[j + rng() % (n_expert - j)]);
            data[i*n_used + j] = perm[j];
        }
    }
}

bool llm_graph_input_moe_ids::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= ids->ne[1] == params.ubatch.n_tokens;

    return res;
}

void llm_graph_input_mean::set_input(const llama_ubatch * ubatch) {
    if (cparams.embeddings   &&
       (cparams.pooling_type == LLAMA_POOLING_TYPE_MEAN ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_RANK )) {

        const int64_t n_tokens     = ubatch->n_tokens;
        const int64_t n_seq_tokens = ubatch->n_seq_tokens;
        const int64_t n_seqs_unq   = ubatch->n_seqs_unq;

        GGML_ASSERT(mean);
        GGML_ASSERT(ggml_backend_buffer_is_host(mean->buffer));

        float * data = (float *) mean->data;
        memset(mean->data, 0, n_tokens*n_seqs_unq*ggml_element_size(mean));

        std::vector<uint64_t> sums(n_seqs_unq, 0);
        for (int i = 0; i < n_tokens; i += n_seq_tokens) {
            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id  = ubatch->seq_id[i][s];
                const int32_t      seq_idx = ubatch->seq_idx[seq_id];

                sums[seq_idx] += ubatch->n_seq_tokens;
            }
        }

        std::vector<float> div(n_seqs_unq, 0.0f);
        for (int s = 0; s < n_seqs_unq; ++s) {
            const uint64_t sum = sums[s];
            if (sum > 0) {
                div[s] = 1.0f/float(sum);
            }
        }

        for (int i = 0; i < n_tokens; i += n_seq_tokens) {
            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id  = ubatch->seq_id[i][s];
                const int32_t      seq_idx = ubatch->seq_idx[seq_id];

                for (int j = 0; j < n_seq_tokens; ++j) {
                    data[seq_idx*n_tokens + i + j] = div[seq_idx];
                }
            }
        }
    }
}

void llm_graph_input_cls::set_input(const llama_ubatch * ubatch) {
    const int64_t n_tokens     = ubatch->n_tokens;
    const int64_t n_seqs_unq   = ubatch->n_seqs_unq;

    if (cparams.embeddings && (
        cparams.pooling_type == LLAMA_POOLING_TYPE_CLS  ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_RANK ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_LAST
    )) {
        GGML_ASSERT(cls);
        GGML_ASSERT(ggml_backend_buffer_is_host(cls->buffer));

        uint32_t * data = (uint32_t *) cls->data;
        memset(cls->data, 0, n_seqs_unq*ggml_element_size(cls));

        std::vector<int> target_pos(n_seqs_unq, -1);
        std::vector<int> target_row(n_seqs_unq, -1);

        const bool last = (
             cparams.pooling_type == LLAMA_POOLING_TYPE_LAST ||
            (cparams.pooling_type == LLAMA_POOLING_TYPE_RANK && cparams.causal_attn)
        );

        for (int i = 0; i < n_tokens; ++i) {
            const llama_pos pos = ubatch->pos[i];

            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id  = ubatch->seq_id[i][s];
                const int32_t      seq_idx = ubatch->seq_idx[seq_id];

                if (
                    (target_pos[seq_idx] == -1) ||
                    ( last && pos >= target_pos[seq_idx]) ||
                    (!last && pos <  target_pos[seq_idx])
                ) {
                    target_pos[seq_idx] = pos;
                    target_row[seq_idx] = i;
                }
            }
        }

        for (int s = 0; s < n_seqs_unq; ++s) {
            if (target_row[s] >= 0) {
                data[s] = target_row[s];
            }
        }
    }
}

// WP_TP_TRACE=1: the recurrent-state ubatch inputs, on BOTH ranks.
//
// Under cross-host TP the ubatch split and every set_input() is DERIVED independently on each
// rank rather than shipped (see the header of src/llama-tp-lockstep.cpp), so nothing on the wire
// proves that the two ranks agree about WHICH recurrent cells this ubatch reads, which cell is
// the one being zeroed, or where the new state is written back. That agreement is a precondition
// for the chunked GDN path being correct, and it is invisible from outside. One line per
// recurrent ubatch on each rank; join the two logs on the decode's operation counter and diff.
// NOTE: llm_graph_input_rs::set_input is NOT the only writer of s_copy. The hybrid input classes
// (llm_graph_input_mem_hybrid / _k / _iswa) each inline the same loop instead of delegating to it,
// and qwen35 - like every hybrid GDN arch - goes through build_inp_mem_hybrid(), so
// llm_graph_input_rs::set_input never runs for this model. The trace therefore lives in a shared
// helper that every one of those four sites calls.
static bool llm_graph_rs_trace_enabled() {
    static const bool enabled = []() {
        const char * e = getenv("WP_TP_TRACE");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return enabled;
}

static void llm_graph_rs_trace(const llm_graph_input_rs * inp_rs,
                               const llama_memory_recurrent_context * rctx,
                               const llama_ubatch * ubatch) {
    if (!llm_graph_rs_trace_enabled() || inp_rs == nullptr || rctx == nullptr) {
        return;
    }
    // rs_z is the cell whose state row build_rs() zeroes via ggml_scale_inplace (build_rs, below),
    // i.e. the ONLY thing that makes a reused recurrent row read as a fresh zero state. head is
    // where the new state is written back (the ggml_cpy destination in
    // llm_build_delta_net_base::build_recurrent_attn). s_copy is the gather map the state is read
    // through. Under cross-host TP all three are DERIVED independently on each rank rather than
    // shipped, so if any of them differs the two halves of the world are running different
    // recurrent state and nothing on the wire would say so.
    const int64_t n_rs = rctx->get_n_rs();
    std::string s_copy_str;
    if (inp_rs->s_copy && inp_rs->s_copy->data) {
        const int32_t * data = (const int32_t *) inp_rs->s_copy->data;
        for (int64_t i = 0; i < n_rs && i < 16; ++i) {
            s_copy_str += (i ? "," : "") + std::to_string(data[i]);
        }
        if (n_rs > 16) {
            s_copy_str += ",...";
        }
    }
    LLAMA_LOG_INFO("WP_TP_TRACE rs set_input n_tokens=%u n_seqs=%u n_seq_tokens=%u "
                   "n_rs=%lld head=%u rs_z=%d s_copy=[%s]\n",
            ubatch ? ubatch->n_tokens : 0, ubatch ? ubatch->n_seqs : 0,
            ubatch ? ubatch->n_seq_tokens : 0,
            (long long) n_rs, rctx->get_head(), rctx->get_rs_z(), s_copy_str.c_str());
}

// fill an rs input's state-copy rows from its recurrent context. The LLAMA_GDN_REPLAY inputs read the
// rollback index first: s_copy() consumes it.
static void llm_graph_rs_fill_copies(llm_graph_input_rs * inp, const llama_memory_recurrent_context * mctx) {
    const int64_t n_rs = mctx->get_n_rs();

    if (inp->s_copy_s) {
        GGML_ASSERT(ggml_backend_buffer_is_host(inp->s_copy_s->buffer));
        int32_t * data = (int32_t *) inp->s_copy_s->data;
        for (int64_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->s_copy_s(i);
        }
    }
    if (inp->n_replay) {
        GGML_ASSERT(ggml_backend_buffer_is_host(inp->n_replay->buffer));
        int32_t * data = (int32_t *) inp->n_replay->data;
        for (int64_t i = 0; i < inp->n_replay->ne[0]; ++i) {
            data[i] = mctx->n_replay(i);
        }
    }
    if (inp->gdn_log_idx) {
        GGML_ASSERT(ggml_backend_buffer_is_host(inp->gdn_log_idx->buffer));
        int32_t *     data  = (int32_t *) inp->gdn_log_idx->data;
        const int64_t K_log = mctx->get_n_rs_seq() + 1;
        for (int64_t i = 0; i < inp->n_replay->ne[0]; ++i) {
            const int64_t cell = mctx->gdn_log_cell(i);
            for (int64_t t = 0; t < K_log; ++t) {
                data[i * K_log + t] = (int32_t) (cell * K_log + t);
            }
        }
    }
    // with every recurrent state read in place nothing reads s_copy, so the allocator gives it no buffer
    // (s_copy(i) has no side effect then: in place requires n_rs_seq == 0)
    if (inp->s_copy && inp->s_copy->buffer) {
        GGML_ASSERT(ggml_backend_buffer_is_host(inp->s_copy->buffer));
        int32_t * data = (int32_t *) inp->s_copy->data;
        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (int64_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->s_copy(i);
        }
    }
}

void llm_graph_input_rs::set_input_rep(const llama_memory_recurrent_context * mctx, const llama_ubatch * ubatch) {
    if (!has_rep) {
        return;
    }

    const int64_t n_seqs = ubatch->n_seqs;

    int32_t * reps = (int32_t *) rep_n->data;
    int32_t * cols = (int32_t *) rep_cols->data;

    GGML_ASSERT(ggml_backend_buffer_is_host(rep_n->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(rep_cols->buffer));

    for (int64_t s = 0; s < n_seqs; ++s) {
        const int64_t n_rep = mctx->get_rs_rep(s);
        GGML_ASSERT(n_rep <= n_pend);

        reps[s] = n_rep;

        // the conv history is [window | pending]: the window after the kept tokens
        for (int64_t c = 0; c < n_conv; ++c) {
            cols[s*n_conv + c] = n_rep + c;
        }
    }
}

void llm_graph_input_rs::set_input(const llama_ubatch * ubatch) {
    llm_graph_rs_fill_copies(this, mctx);

    set_input_rep(mctx, ubatch);

    llm_graph_rs_trace(this, mctx, ubatch);
}

bool llm_graph_input_rs::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_recurrent_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= s_copy->ne[0] == mctx->get_n_rs();

    res &= s_copy_main->ne[0] == params.ubatch.n_seqs;

    res &= (s_copy_s != nullptr) == mctx->gdn_replay();
    if (n_replay) {
        res &= n_replay->ne[0] == params.ubatch.n_seqs;
    }

    res &= head == mctx->get_head();
    res &= rs_z == mctx->get_rs_z();
    res &= s_in_place == mctx->states_in_place(params.ubatch.n_seqs, params.ubatch.n_seq_tokens);
    res &= s_gdn_in_place == mctx->gdn_states_in_place(params.ubatch.n_seqs, params.ubatch.n_seq_tokens);

    return res;
}

void llm_graph_input_cross_embd::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    if (cross_embd && !cross->v_embd.empty()) {
        assert(cross_embd->type == GGML_TYPE_F32);

        ggml_backend_tensor_set(cross_embd, cross->v_embd.data(), 0, ggml_nbytes(cross_embd));
    }
}

template <typename T>
static void print_mask(const T * data, int64_t n_tokens, int64_t n_kv, int64_t n_swa, llama_swa_type swa_type) {
    LLAMA_LOG_DEBUG("%s: === Attention mask ===\n", __func__);
    const char * swa_type_str = "unknown";

    switch (swa_type) {
        case LLAMA_SWA_TYPE_NONE:      swa_type_str = "LLAMA_SWA_TYPE_NONE"; break;
        case LLAMA_SWA_TYPE_STANDARD:  swa_type_str = "LLAMA_SWA_TYPE_STANDARD"; break;
        case LLAMA_SWA_TYPE_CHUNKED:   swa_type_str = "LLAMA_SWA_TYPE_CHUNKED"; break;
        case LLAMA_SWA_TYPE_SYMMETRIC: swa_type_str = "LLAMA_SWA_TYPE_SYMMETRIC"; break;
    };

    LLAMA_LOG_DEBUG("%s: n_swa : %d, n_kv: %d, swa_type: %s\n", __func__, (int)n_swa, (int)n_kv, swa_type_str);
    LLAMA_LOG_DEBUG("%s: '0' = can attend, '∞' = masked\n", __func__);
    LLAMA_LOG_DEBUG("%s: Rows = query tokens, Columns = key/value tokens\n\n", __func__);

    LLAMA_LOG_DEBUG("    ");
    for (int j = 0; j < std::min((int64_t)20, n_kv); ++j) {
        LLAMA_LOG_DEBUG("%2d", j);
    }
    LLAMA_LOG_DEBUG("\n");

    for (int i = 0; i < std::min((int64_t)20, n_tokens); ++i) {
        LLAMA_LOG_DEBUG(" %2d ", i);
        for (int j = 0; j < std::min((int64_t)20, n_kv); ++j) {
            float val = llama_cast<float>(data[i * n_kv + j]);
            if (val == -INFINITY) {
                LLAMA_LOG_DEBUG(" ∞");
            } else {
                LLAMA_LOG_DEBUG(" 0");
            }
        }
        LLAMA_LOG_DEBUG("\n");
    }
}

void llm_graph_input_attn_no_cache::set_input(const llama_ubatch * ubatch) {
    const int64_t n_kv     = self_attn_mask.raw->ne[0];
    const int64_t n_tokens = ubatch->n_tokens;

    const auto fill_mask = [&](auto * data, int64_t ne, int n_swa, llama_swa_type swa_type, bool causal, const int32_t * group) {
        using T = std::remove_reference_t<decltype(*data)>;
        std::fill(data, data + ne, llama_cast<T>(-INFINITY));

        for (int i1 = 0; i1 < n_tokens; ++i1) {
            const llama_seq_id s1 = ubatch->seq_id[i1][0];
            const llama_pos    p1 = ubatch->pos[i1];
            const int32_t      g1 = group ? group[i1] : 0;

            const uint64_t idst = i1*n_kv;

            for (int i0 = 0; i0 < n_tokens; ++i0) {
                const llama_seq_id s0 = ubatch->seq_id[i0][0];
                const llama_pos p0    = ubatch->pos[i0];
                const int32_t   g0    = group ? group[i0] : 0;

                // mask different sequences
                if (s0 != s1) {
                    continue;
                }

                // mask other questions, see llama_batch_ext_set_decision_group()
                if (g0 != 0 && g1 != 0 && g0 != g1) {
                    continue;
                }

                // mask future tokens
                if (causal && p0 > p1) {
                    continue;
                }

                // apply SWA if any
                if (llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                    continue;
                }

                data[idst + i0] = llama_cast<T>(hparams.use_alibi ? -std::abs(p0 - p1) : 0.0f);
            }
        }

        if (debug) {
            print_mask(data, n_tokens, n_kv, n_swa, swa_type);
        }
    };

    // see llama_non_causal_type
    const bool causal     = cparams.causal_attn;
    const bool causal_swa = cparams.causal_attn || hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY;

    GGML_ASSERT(self_attn_mask.raw);
    GGML_ASSERT(ggml_backend_buffer_is_host(self_attn_mask.raw->buffer));
    if (self_attn_mask.raw->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) self_attn_mask.raw->data, ggml_nelements(self_attn_mask.raw), 0, LLAMA_SWA_TYPE_NONE, causal, ubatch->decision_group);
    } else {
        fill_mask((float       *) self_attn_mask.raw->data, ggml_nelements(self_attn_mask.raw), 0, LLAMA_SWA_TYPE_NONE, causal, ubatch->decision_group);
    }

    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
        GGML_ASSERT(self_attn_mask_swa.raw);
        GGML_ASSERT(ggml_backend_buffer_is_host(self_attn_mask_swa.raw->buffer));
        if (self_attn_mask_swa.raw->type == GGML_TYPE_F16) {
            fill_mask((ggml_fp16_t *) self_attn_mask_swa.raw->data, ggml_nelements(self_attn_mask_swa.raw), hparams.n_swa, hparams.swa_type, causal_swa, nullptr);
        } else {
            fill_mask((float       *) self_attn_mask_swa.raw->data, ggml_nelements(self_attn_mask_swa.raw), hparams.n_swa, hparams.swa_type, causal_swa, nullptr);
        }
    }
}

void llm_graph_input_attn_kv::set_input(const llama_ubatch * ubatch) {
    // Paged path: slot_mapping, context_lens, and q_lens are all per-graph
    // (MAD-114). block_table is still resident on the cache because it's
    // large and append-only — the WAR-hazard cases there are masked by the
    // sync inside prepare_batch_tensors' synchronous H2D path.
    if (is_paged) {
        GGML_ASSERT(paged_slot_mapping != nullptr);
        GGML_ASSERT(paged_context_lens != nullptr);
        GGML_ASSERT(paged_q_lens       != nullptr);
        GGML_ASSERT(mctx_paged         != nullptr);

        const auto * paged_parent = mctx_paged->parent();
        std::vector<int32_t> slots((size_t) ubatch->n_tokens, -1);
        const bool ok = paged_parent->compute_slot_mapping(ubatch, slots.data());
        GGML_ASSERT(ok && "paged compute_slot_mapping failed — block_table out of sync with ubatch positions");

        update_paged_attn_max_ctx_len();
        // MAD-LAB (draft-KV-paged num_seqs fix, 2026-09-12): ubatch->n_seqs_unq
        // is the number of DISTINCT sequence ids actually present in this
        // ubatch — exactly "the live sequence count for the call" that
        // mt_pagedattn_aiter.cu's dispatch heuristics need but cannot derive
        // from any of the paged tensors themselves (they're all fixed at the
        // cache's static n_seq_max width). See the declaration comment on
        // update_paged_attn_n_seqs_active() (llama-graph.h) for why.
        update_paged_attn_n_seqs_active(ubatch->n_seqs_unq);
        update_paged_attn_q_lens((uint32_t) ubatch->n_tokens);
        ggml_backend_tensor_set(paged_slot_mapping, slots.data(), 0,
                                sizeof(int32_t) * slots.size());
        ggml_backend_tensor_set(paged_context_lens, paged_parent->h_context_lens_data(), 0,
                                sizeof(int32_t) * paged_parent->h_context_lens_size());
        ggml_backend_tensor_set(paged_q_lens,       paged_parent->h_q_lens_data(),       0,
                                sizeof(int32_t) * paged_parent->h_q_lens_size());
        return;
    }

    // the idxs are left unallocated when the KV cache is bypassed during training
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->set_input_k_idxs(self_k_idxs, ubatch);
    }
    if (self_v_idxs && self_v_idxs->buffer) {
        mctx->set_input_v_idxs(self_v_idxs, ubatch);
    }

    // the mask is left unallocated when the graph only stores K/V without attending
    // (e.g. DFlash's KV-injection pass)
    if (self_attn_mask.raw && self_attn_mask.raw->buffer) {
        mctx->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn);
    }
}

int32_t llm_graph_input_attn_kv::paged_max_ctx_len() const {
    GGML_ASSERT(is_paged && mctx_paged != nullptr);

    const auto * paged_parent = mctx_paged->parent();
    const size_t n_seqs = paged_parent->h_q_lens_size();
    GGML_ASSERT(paged_parent->h_context_lens_size() == n_seqs);

    const int32_t * q_lens = paged_parent->h_q_lens_data();
    const int32_t * context_lens = paged_parent->h_context_lens_data();
    int32_t max_ctx_len = 0;
    for (size_t s = 0; s < n_seqs; ++s) {
        if (q_lens[s] > 0 && context_lens[s] > max_ctx_len) {
            max_ctx_len = context_lens[s];
        }
    }

    return max_ctx_len;
}

void llm_graph_input_attn_kv::update_paged_attn_max_ctx_len() {
    // LLAMA_PAGED_MAX_CTX_BUCKET=N: round the max context up to a multiple of N (capped at the
    // op's block-table capacity). op_params are part of the HIP-graph replay compare, so the exact
    // value forces a recapture every decode step; the kernels read the per-seq lengths on device
    // and only size splits/scratch from this, so a larger bound is safe.
    static const int32_t bucket = [] {
        const char * e = std::getenv("LLAMA_PAGED_MAX_CTX_BUCKET");
        return e != nullptr ? std::max(0, std::atoi(e)) : 0;
    }();
    int32_t max_ctx_len = paged_max_ctx_len();
    if (bucket > 0 && max_ctx_len > 0 && !paged_attn_ops.empty()) {
        const int32_t * p   = (const int32_t *) paged_attn_ops[0]->op_params;
        const int32_t   cap = p[1] * p[2]; // block_size * max_blocks_per_seq
        max_ctx_len = (max_ctx_len + bucket - 1) / bucket * bucket;
        if (cap > 0) {
            max_ctx_len = std::min(max_ctx_len, cap);
        }
    }
    for (ggml_tensor * op : paged_attn_ops) {
        // MAD-378 / predequant-sync-fix-0912: plain `op->op_params[5] = max_ctx_len`
        // only updates the meta (unsplit) tensor. Under tensor-split-attn the meta
        // backend's per-device sub-op that actually executes the kernel is a separate
        // ggml_tensor cloned once at graph-build time (ggml-backend-meta.cpp,
        // ggml_backend_meta_buffer_init_tensor_impl), before this function's first
        // call ever ran (op_params defaults to 0 then) -- so on a graph that gets
        // reused rather than rebuilt across ubatches, the split clone's op_params[5]
        // was frozen at 0 forever and the CUDA-side dispatcher always fell back to
        // the full-capacity scratch bound. ggml_backend_meta_buffer_set_op_param_i32()
        // re-propagates to any already-materialized per-device clone as well as the
        // meta tensor, so both the unsplit and tensor-split-attn paths pick up the
        // current per-ubatch max context length.
        ggml_backend_meta_buffer_set_op_param_i32(op, 5, max_ctx_len);
    }
}

void llm_graph_input_attn_kv::update_paged_attn_n_seqs_active(uint32_t n_seqs_active) {
    // op_params[6]: same per-device-clone propagation as op_params[5] above
    // (MAD-378) — see the declaration comment in llama-graph.h. 0 means
    // "unset" (e.g. a cold graph executed before its first set_input, same
    // convention as op_params[4]/[5]), and the CUDA-side reader falls back
    // to block_tables->ne[1] (the cache's static n_seq_max) in that case, so
    // a graph that somehow executes before set_input still behaves exactly
    // as it did before this change.
    //
    // MAD-LAB (draft-KV-paged fault-analysis fix, 2026-09-12): clamp to the
    // cache's own n_seq_max before it ever reaches op_params[6] — a cache
    // can never legitimately have more live sequences than it was
    // constructed with, so a larger ubatch->n_seqs_unq (e.g. a reserve/
    // warmup-time synthetic ubatch, whose seq_id_unq can be sized to a
    // placeholder capacity rather than a real live count — see
    // llama_batch_allocr::ubatch_reserve(), src/llama-batch.cpp:399-429)
    // must never be trusted downstream. The CUDA-side readers
    // (mt_pagedattn_aiter.cu's num_seqs_dispatch,
    // mt_aiter_unified_attn.cpp's num_seqs_for_dispatch) independently
    // re-clamp against their own local n_seq_max too — this is defense in
    // depth, fixing the value at its source rather than relying solely on
    // the two CUDA-side clamps.
    GGML_ASSERT(mctx_paged != nullptr);
    const uint32_t n_seq_max = mctx_paged->parent()->n_seq_max();
    const uint32_t n_seqs_active_clamped = n_seqs_active > n_seq_max ? n_seq_max : n_seqs_active;
    for (ggml_tensor * op : paged_attn_ops) {
        ggml_backend_meta_buffer_set_op_param_i32(op, 6, (int32_t) n_seqs_active_clamped);
    }
}

void llm_graph_input_attn_kv::update_paged_attn_q_lens(uint32_t n_tokens_total) {
    // See the declaration comment in llama-graph.h for the full contract. Computed straight from
    // the host-side q_lens mirror the paged cache already maintains (h_q_lens_data()) — the same
    // source paged_max_ctx_len() reads above — so this needs no device readback, and is pushed
    // through ggml_backend_meta_buffer_set_op_param_i32() so it reaches every per-device meta
    // clone already materialized under tensor-split-attn, exactly like op_params[5]/[6].
    GGML_ASSERT(mctx_paged != nullptr);
    const auto * paged_parent = mctx_paged->parent();
    const size_t     n_seqs = paged_parent->h_q_lens_size();
    const int32_t * q_lens = paged_parent->h_q_lens_data();

    int32_t uniform_q_len = 0;
    bool    uniform       = true;
    bool    all_decode    = true;
    bool    have_active   = false;
    for (size_t s = 0; s < n_seqs; ++s) {
        const int32_t ql = q_lens[s];
        if (ql <= 0) {
            continue; // slot not live this call
        }
        have_active = true;
        if (ql != 1) {
            all_decode = false;
        }
        if (uniform_q_len == 0) {
            uniform_q_len = ql;
        } else if (ql != uniform_q_len) {
            uniform = false;
        }
    }
    uniform = uniform && have_active;

    // n_seq_max <= 8: op_params[8..15] has room for one int32 per slot. Above that there's
    // nowhere to put them — flag it (bit2) and leave [8..15] at 0 so a stale/partial read can't
    // be mistaken for real per-seq values.
    const bool too_many_slots = n_seqs > 8;

    int32_t flags = 0;
    if (uniform) {
        flags |= 1; // bit0: q_lens uniform across active seqs (op_params[4] is meaningful)
    }
    if (have_active && all_decode) {
        flags |= 2; // bit1: pure decode (every active seq has q_len==1)
    }
    if (too_many_slots) {
        flags |= 4; // bit2: n_seq_max > 8, op_params[8..15] not populated
    }

    // op_params[4]'s value semantics stay exactly what build_attn's graph-build-time assignment
    // already set (equal_seqs() ? n_seq_tokens : n_tokens, llama-graph.cpp ~3565): the shared
    // q_len when uniform, else the ubatch's total token count — an always-safe, always-oversized
    // upper bound. This is deliberately NOT 0 in the non-uniform case, so ggml-cuda/
    // mt_pagedattn.cu's tile/decode gates (which read op_params[4] purely as that upper bound,
    // never as a uniformity signal) see no behavior change. op_params[7] bit0 is the ONLY
    // uniformity signal a consumer (ggml-cuda/mt_pagedattn_r4d.cu) should branch on.
    const int32_t q_len_param = uniform ? uniform_q_len : (int32_t) n_tokens_total;
    for (ggml_tensor * op : paged_attn_ops) {
        ggml_backend_meta_buffer_set_op_param_i32(op, 4, q_len_param);
        ggml_backend_meta_buffer_set_op_param_i32(op, 7, flags);
        for (size_t s = 0; s < 8; ++s) {
            const int32_t v = (!too_many_slots && s < n_seqs) ? q_lens[s] : 0;
            ggml_backend_meta_buffer_set_op_param_i32(op, 8 + (int) s, v);
        }
    }
}

bool llm_graph_input_attn_kv::can_reuse(const llm_graph_params & params) {
    if (is_paged) {
        // Paged path can reuse the graph as long as the batch shape
        // matches the slot_mapping tensor we sized at build time. Block
        // table state changes don't invalidate the graph (it's an input
        // tensor whose contents update each batch).
        const auto * new_paged = dynamic_cast<const llama_kv_cache_paged_context *>(params.mctx);
        if (!new_paged) {
            return false;
        }
        this->mctx_paged = new_paged;
        return paged_slot_mapping != nullptr
            && paged_slot_mapping->ne[0] == params.ubatch.n_tokens;
    }

    const auto * mctx = static_cast<const llama_kv_cache_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
  //res &= self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there

    res &= can_reuse_attn_mask(self_attn_mask, mctx, params.ubatch, params.cparams);

    return res;
}

void llm_graph_input_attn_k::set_input(const llama_ubatch * ubatch) {
    mctx->set_input_k_idxs(self_k_idxs, ubatch);

    mctx->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn);
}

bool llm_graph_input_attn_k::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_context *>(params.mctx);

    return can_reuse_impl(params);
}

bool llm_graph_input_attn_k::can_reuse_impl(const llm_graph_params & params) {
    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;

    res &= can_reuse_attn_mask(self_attn_mask, mctx, params.ubatch, params.cparams);

    return res;
}

llm_graph_input_attn_kv_msa::llm_graph_input_attn_kv_msa(
        const llama_hparams & hparams,
        const llama_cparams & cparams,
        const llama_kv_cache_msa_context * mctx) :
    llm_graph_input_attn_kv(hparams, cparams, mctx->get_base()),
    mctx_msa(mctx) {
}

void llm_graph_input_attn_kv_msa::set_input(const llama_ubatch * ubatch) {
    llm_graph_input_attn_kv::set_input(ubatch);

    if (self_k_idxs_idx) {
        mctx_msa->get_idx()->set_input_k_idxs(self_k_idxs_idx, ubatch);
    }
}

bool llm_graph_input_attn_kv_msa::can_reuse(const llm_graph_params & params) {
    mctx_msa = static_cast<const llama_kv_cache_msa_context *>(params.mctx);

    // the parent class operates on the base cache context
    this->mctx = mctx_msa->get_base();

    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
    if (self_k_idxs_idx) {
        res &= self_k_idxs_idx->ne[0] == params.ubatch.n_tokens;
    }

    res &= can_reuse_attn_mask(self_attn_mask, this->mctx, params.ubatch, params.cparams);

    return res;
}

void llm_graph_input_attn_k_dsa::set_input(const llama_ubatch * ubatch) {
    mctx->get_mla()->set_input_k_idxs(self_k_idxs_mla, ubatch);

    // leave unallocated when the top-k layers use the indexer mask
    if (self_attn_mask_mla.raw->buffer) {
        mctx->get_mla()->set_input_attn_mask(self_attn_mask_mla, ubatch, cparams.causal_attn);
    }

    mctx->get_lid()->set_input_k_idxs(self_k_idxs_lid, ubatch);

    mctx->get_lid()->set_input_attn_mask(self_attn_mask_lid, ubatch, cparams.causal_attn);
}

bool llm_graph_input_attn_k_dsa::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_dsa_context *>(params.mctx);

    return can_reuse_impl(params);
}

bool llm_graph_input_attn_k_dsa::can_reuse_impl(const llm_graph_params & params) {
    bool res = true;

    res &= self_k_idxs_mla->ne[0] == params.ubatch.n_tokens;
    res &= self_k_idxs_lid->ne[0] == params.ubatch.n_tokens;

    res &= can_reuse_attn_mask(self_attn_mask_mla, mctx->get_mla(), params.ubatch, params.cparams);
    res &= can_reuse_attn_mask(self_attn_mask_lid, mctx->get_lid(), params.ubatch, params.cparams);

    return res;
}

void llm_graph_input_attn_k_dsa_iswa::set_input(const llama_ubatch * ubatch) {
    inp_dsa->set_input(ubatch);
    inp_swa->set_input(ubatch);
}

bool llm_graph_input_attn_k_dsa_iswa::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_dsa_iswa_context *>(params.mctx);

    inp_dsa->mctx = mctx->get_dsa();
    inp_swa->mctx = mctx->get_swa();

    bool res = true;

    res &= inp_dsa->can_reuse_impl(params);
    res &= inp_swa->can_reuse_impl(params);

    return res;
}

void llm_graph_input_attn_kv_iswa::set_input(const llama_ubatch * ubatch) {
    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->get_base()->set_input_k_idxs(self_k_idxs, ubatch);
        if (self_v_idxs) {
            mctx->get_base()->set_input_v_idxs(self_v_idxs, ubatch);
        }
    }

    // the kq mask guards on its own buffer: shared cells leave idxs unbacked while the mask stays live
    mctx->get_base()->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn);

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        mctx->get_swa()->set_input_k_idxs(self_k_idxs_swa, ubatch);
        if (self_v_idxs_swa) {
            mctx->get_swa()->set_input_v_idxs(self_v_idxs_swa, ubatch);
        }
    }

    mctx->get_swa()->set_input_attn_mask(self_attn_mask_swa, ubatch, cparams.causal_attn);
}

bool llm_graph_input_attn_kv_iswa::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
      //res &= self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    }

    if (self_attn_mask.raw && self_attn_mask.raw->buffer) {
        res &= can_reuse_attn_mask(self_attn_mask, mctx->get_base(), params.ubatch, params.cparams);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        res &= self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
      //res &= self_v_idxs_swa->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    }

    if (self_attn_mask_swa.raw && self_attn_mask_swa.raw->buffer) {
        res &= can_reuse_attn_mask(self_attn_mask_swa, mctx->get_swa(), params.ubatch, params.cparams);
    }

    return res;
}

void llm_graph_input_attn_k_iswa::set_input(const llama_ubatch * ubatch) {
    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->get_base()->set_input_k_idxs(self_k_idxs, ubatch);
    }

    // the kq mask guards on its own buffer: shared cells leave idxs unbacked while the mask stays live
    mctx->get_base()->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn);

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        mctx->get_swa()->set_input_k_idxs(self_k_idxs_swa, ubatch);
    }

    mctx->get_swa()->set_input_attn_mask(self_attn_mask_swa, ubatch, cparams.causal_attn);
}

bool llm_graph_input_attn_k_iswa::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
    }

    if (self_attn_mask.raw && self_attn_mask.raw->buffer) {
        res &= can_reuse_attn_mask(self_attn_mask, mctx->get_base(), params.ubatch, params.cparams);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        res &= self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
    }

    if (self_attn_mask_swa.raw && self_attn_mask_swa.raw->buffer) {
        res &= can_reuse_attn_mask(self_attn_mask_swa, mctx->get_swa(), params.ubatch, params.cparams);
    }

    return res;
}

// CED prefill trim NaN fix (2026-09-22): host-to-host tail copy from a
// graph-wide kq_mask leaf (already correctly filled by the ordinary,
// unmodified fill path -- dsv4_set_kq_mask or llama_kv_cache::
// set_input_kq_mask, called just before this) into its dedicated
// trailing-width counterpart (ced_kq_mask_trailing). Both tensors are
// ordinary host-resident ggml graph inputs at this point in set_input()
// (a CPU-side preparation step that runs before any GPU compute), so this
// is a plain memcpy per stream row-block -- no ggml_view, no ggml_cont, no
// GPU kernel reading a view of an input leaf. That is deliberate: see
// llm_graph_input_dsv4_raw::ced_kq_mask_trailing's doc comment for why the
// GPU-side view+cont this replaces produced wrong data for some rows.
// No-op (returns immediately) whenever `trailing` wasn't built, i.e.
// whenever the CED trim is inactive for this graph -- matching every other
// CED helper's "no separate active flag" discipline.
static void dsv4_copy_kq_mask_trailing(ggml_tensor * full, ggml_tensor * trailing, uint32_t offset) {
    if (full == nullptr || trailing == nullptr || !full->buffer || !trailing->buffer) {
        return;
    }

    GGML_ASSERT(ggml_backend_buffer_is_host(full->buffer) &&
            "CED prefill trim: kq_mask trailing-copy source must be a host-resident input leaf");
    GGML_ASSERT(ggml_backend_buffer_is_host(trailing->buffer) &&
            "CED prefill trim: kq_mask trailing-copy destination must be a host-resident input leaf");
    GGML_ASSERT(full->type == trailing->type);
    GGML_ASSERT(full->ne[0] == trailing->ne[0]);
    GGML_ASSERT(full->ne[2] == trailing->ne[2] && full->ne[3] == trailing->ne[3]);

    const uint32_t width = (uint32_t) trailing->ne[1];
    GGML_ASSERT((uint64_t) offset + width <= (uint64_t) full->ne[1] &&
            "CED prefill trim: trailing kq_mask window falls outside the full mask's own token range");

    const size_t row_bytes = ggml_row_size(full->type, full->ne[0]);
    for (int64_t s = 0; s < full->ne[3]; ++s) {
        const char * src = (const char *) full->data     + (size_t) s * full->nb[3]     + (size_t) offset * row_bytes;
        char       * dst = (char       *) trailing->data + (size_t) s * trailing->nb[3];
        memcpy(dst, src, (size_t) width * row_bytes);
    }
}

static void dsv4_set_i64(ggml_tensor * dst, const std::vector<int64_t> & src) {
    if (!dst || !dst->buffer) {
        return;
    }

    GGML_ASSERT(dst->ne[0] == (int64_t) src.size());
    ggml_backend_tensor_set(dst, src.data(), 0, src.size()*ggml_element_size(dst));
}

static void dsv4_set_i32(ggml_tensor * dst, const std::vector<int32_t> & src) {
    if (!dst || !dst->buffer) {
        return;
    }

    GGML_ASSERT(dst->ne[0] == (int64_t) src.size());
    ggml_backend_tensor_set(dst, src.data(), 0, src.size()*ggml_element_size(dst));
}

static void dsv4_set_kq_mask(
        ggml_tensor * dst,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream) {
    if (!dst || !dst->buffer) {
        return;
    }

    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16);
    GGML_ASSERT(n_stream > 0);
    GGML_ASSERT(n_tokens%n_stream == 0);
    GGML_ASSERT(dst->ne[0] == plan.n_kv);
    GGML_ASSERT(dst->ne[1] == (int64_t) n_tokens/n_stream);
    GGML_ASSERT(dst->ne[2] == 1);
    GGML_ASSERT(dst->ne[3] == n_stream);
    GGML_ASSERT((int64_t) plan.n_visible.size() == (int64_t) n_tokens);
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    if (dst->type == GGML_TYPE_F32) {
        float * data = (float *) dst->data;

        for (int64_t i = 0; i < (int64_t) n_tokens; ++i) {
            const int32_t n_visible = plan.n_visible[i];

            for (int64_t j = 0; j < dst->ne[0]; ++j) {
                data[i*dst->ne[0] + j] = j < n_visible ? 0.0f : -INFINITY;
            }
        }
    } else if (dst->type == GGML_TYPE_F16) {
        ggml_fp16_t * data = (ggml_fp16_t *) dst->data;
        const ggml_fp16_t fp16_ninf = llama_cast<ggml_fp16_t>(-INFINITY);
        const ggml_fp16_t fp16_zero = llama_cast<ggml_fp16_t>(0.0f);

        for (int64_t i = 0; i < (int64_t) n_tokens; ++i) {
            const int32_t n_visible = plan.n_visible[i];

            for (int64_t j = 0; j < dst->ne[0]; ++j) {
                data[i*dst->ne[0] + j] = j < n_visible ? fp16_zero : fp16_ninf;
            }
        }
    }
}

// Rows [offset, offset + dst->ne[1]) of every stream of the causal compressed mask, written
// straight from the plan (the CED trailing copy; the full-width leaf may not be in the graph).
static void dsv4_set_kq_mask_rows(
        ggml_tensor * dst,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream,
        uint32_t offset) {
    if (!dst || !dst->buffer) {
        return;
    }

    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16);
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(n_stream > 0 && n_tokens%n_stream == 0);
    GGML_ASSERT(dst->ne[0] == plan.n_kv && dst->ne[2] == 1 && dst->ne[3] == n_stream);
    GGML_ASSERT((int64_t) plan.n_visible.size() == (int64_t) n_tokens);

    const int64_t per_stream = (int64_t) n_tokens/n_stream;
    const int64_t width      = dst->ne[1];
    GGML_ASSERT((int64_t) offset + width <= per_stream &&
            "CED prefill trim: trailing kq_mask window falls outside the ubatch's own token range");

    const ggml_fp16_t fp16_ninf = llama_cast<ggml_fp16_t>(-INFINITY);
    const ggml_fp16_t fp16_zero = llama_cast<ggml_fp16_t>(0.0f);
    for (int64_t s = 0; s < n_stream; ++s) {
        for (int64_t t = 0; t < width; ++t) {
            const int32_t n_visible = plan.n_visible[s*per_stream + offset + t];
            char * row = (char *) dst->data + s*dst->nb[3] + t*dst->nb[1];
            if (dst->type == GGML_TYPE_F32) {
                float * data = (float *) row;
                for (int64_t j = 0; j < dst->ne[0]; ++j) {
                    data[j] = j < n_visible ? 0.0f : -INFINITY;
                }
            } else {
                ggml_fp16_t * data = (ggml_fp16_t *) row;
                for (int64_t j = 0; j < dst->ne[0]; ++j) {
                    data[j] = j < n_visible ? fp16_zero : fp16_ninf;
                }
            }
        }
    }
}

// kq_lim (I32 [1, width, 1, n_stream]): the visible-row count of tokens [offset, offset + width)
// of every stream -- the causal compressed mask without its n_kv width.
static void dsv4_set_kq_lim(
        ggml_tensor * dst,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream,
        uint32_t offset) {
    if (!dst || !dst->buffer) {
        return;
    }

    GGML_ASSERT(dst->type == GGML_TYPE_I32 && ggml_is_contiguous(dst));
    GGML_ASSERT(n_stream > 0 && n_tokens%n_stream == 0);
    GGML_ASSERT(dst->ne[0] == 1 && dst->ne[2] == 1 && dst->ne[3] == n_stream);
    GGML_ASSERT((int64_t) plan.n_visible.size() == (int64_t) n_tokens);

    const int64_t per_stream = (int64_t) n_tokens/n_stream;
    const int64_t width      = dst->ne[1];
    GGML_ASSERT((int64_t) offset + width <= per_stream);

    std::vector<int32_t> lim((size_t) (width*n_stream));
    for (int64_t s = 0; s < n_stream; ++s) {
        for (int64_t t = 0; t < width; ++t) {
            lim[s*width + t] = plan.n_visible[s*per_stream + offset + t];
        }
    }
    ggml_backend_tensor_set(dst, lim.data(), 0, lim.size()*sizeof(int32_t));
}

static ggml_tensor * dsv4_build_raw_kq_mask(
        ggml_context * ctx,
        const llama_kv_cache_dsv4_raw_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams,
        int64_t n_stream) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;

    GGML_ASSERT(n_stream > 0);
    GGML_ASSERT(n_tokens%n_stream == 0);

    const auto type = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    ggml_tensor * res = ggml_new_tensor_4d(ctx, type, n_kv, n_tokens/n_stream, 1, n_stream);
    ggml_set_input(res);
    ggml_set_name(res, "attn_inp_kq_mask");

    return res;
}

static bool dsv4_can_reuse_raw_kq_mask(
        ggml_tensor * kq_mask,
        const llama_kv_cache_dsv4_raw_context * mctx,
        const llama_ubatch & ubatch,
        int64_t n_stream) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;

    GGML_ASSERT(n_stream > 0);

    bool res = true;

    res &= (kq_mask->ne[0] == n_kv);
    res &= (kq_mask->ne[1] == n_tokens/n_stream);
    res &= (kq_mask->ne[2] == 1);
    res &= (kq_mask->ne[3] == n_stream);

    return res;
}

static std::string dsv4_plan_positions(const std::vector<int32_t> & values) {
    std::ostringstream ss;
    ss << "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            ss << ", ";
        }
        ss << values[i];
    }
    ss << "]";
    return ss.str();
}

static bool dsv4_compress_debug() {
    static const bool debug = []() {
        const char * env = getenv("LLAMA_DSV4_COMPRESS_DEBUG");
        return env && atoi(env) > 0;
    }();

    return debug;
}

static void dsv4_set_comp_inputs(
        const llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        const char * name,
        bool debug,
        uint32_t n_tokens,
        int64_t n_stream) {
    dsv4_set_i32(inp.state_pos, plan.state_pos);
    dsv4_set_i32(inp.state_persist_src_idxs, plan.state_persist_src_idxs);
    dsv4_set_i32(inp.state_persist_dst_idxs, plan.state_persist_dst_idxs);
    dsv4_set_i32(inp.state_restore_src_idxs, plan.state_restore_src_idxs);
    dsv4_set_i32(inp.state_restore_dst_idxs, plan.state_restore_dst_idxs);
    dsv4_set_i32(inp.state_snapshot_src_idxs, plan.state_snapshot_src_idxs);
    dsv4_set_i32(inp.state_snapshot_dst_idxs, plan.state_snapshot_dst_idxs);
    dsv4_set_i32(inp.state_read_idxs, plan.state_read_idxs);
    dsv4_set_i64(inp.state_write_idxs, plan.state_write_idxs);
    dsv4_set_i32(inp.state_write_pos, plan.state_write_pos);
    dsv4_set_kq_mask(inp.kq_mask, plan, n_tokens, n_stream);
    dsv4_set_kq_lim(inp.kq_lim, plan, n_tokens, n_stream, 0);

    if (debug || dsv4_compress_debug()) {
        LLAMA_LOG_INFO("%s: %s n_tokens=%u, n_stream=%d, state_persist_dst=%s, state_write_pos=%s\n",
                __func__, name, n_tokens, (int) n_stream,
                dsv4_plan_positions(plan.state_persist_dst_idxs).c_str(),
                dsv4_plan_positions(plan.state_write_pos).c_str());
    }
}

static bool dsv4_can_reuse_tensor_1d(ggml_tensor * t, int64_t ne0) {
    return (t == nullptr && ne0 == 0) || (t != nullptr && t->ne[0] == ne0);
}

static bool dsv4_can_reuse_kq_mask(
        ggml_tensor * t,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream) {
    if (plan.n_kv == 0) {
        return t == nullptr;
    }

    GGML_ASSERT(n_stream > 0);

    return t != nullptr &&
           t->ne[0] == plan.n_kv &&
           t->ne[1] == (int64_t) n_tokens/n_stream &&
           t->ne[2] == 1 &&
           t->ne[3] == n_stream;
}

static bool dsv4_can_reuse_comp_input(
        const llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream) {
    bool res = true;
    res &= dsv4_can_reuse_tensor_1d(inp.state_pos, plan.state_pos.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_persist_src_idxs, plan.state_persist_src_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_persist_dst_idxs, plan.state_persist_dst_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_restore_src_idxs, plan.state_restore_src_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_restore_dst_idxs, plan.state_restore_dst_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_snapshot_src_idxs, plan.state_snapshot_src_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_snapshot_dst_idxs, plan.state_snapshot_dst_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_read_idxs, plan.state_read_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_write_idxs, plan.state_write_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_write_pos, plan.state_write_pos.size());
    res &= dsv4_can_reuse_kq_mask(inp.kq_mask, plan, n_tokens, n_stream);
    res &= plan.n_kv == 0 ? inp.kq_lim == nullptr
                          : inp.kq_lim != nullptr && inp.kq_lim->ne[1] == (int64_t) n_tokens/n_stream &&
                            inp.kq_lim->ne[3] == n_stream;

    return res;
}

static ggml_tensor * dsv4_build_input_1d(
        ggml_context * ctx,
        ggml_type type,
        int64_t ne0,
        const std::string & name) {
    if (ne0 == 0) {
        return nullptr;
    }

    ggml_tensor * res = ggml_new_tensor_1d(ctx, type, ne0);
    ggml_set_input(res);
    ggml_set_name(res, name.c_str());

    return res;
}

static void dsv4_build_comp_inputs(
        ggml_context * ctx,
        llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        const char * name,
        const std::string & tag,
        const llama_cparams & cparams,
        int64_t n_stream) {
    inp.state_pos = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_pos.size(), std::string("dsv4_") + name + tag + "_state_pos");
    inp.state_persist_src_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_persist_src_idxs.size(), std::string("dsv4_") + name + tag + "_state_persist_src_idxs");
    inp.state_persist_dst_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_persist_dst_idxs.size(), std::string("dsv4_") + name + tag + "_state_persist_dst_idxs");
    inp.state_restore_src_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_restore_src_idxs.size(), std::string("dsv4_") + name + tag + "_state_restore_src_idxs");
    inp.state_restore_dst_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_restore_dst_idxs.size(), std::string("dsv4_") + name + tag + "_state_restore_dst_idxs");
    inp.state_snapshot_src_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_snapshot_src_idxs.size(), std::string("dsv4_") + name + tag + "_state_snapshot_src_idxs");
    inp.state_snapshot_dst_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_snapshot_dst_idxs.size(), std::string("dsv4_") + name + tag + "_state_snapshot_dst_idxs");
    inp.state_read_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_read_idxs.size(), std::string("dsv4_") + name + tag + "_state_read_idxs");
    inp.state_write_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I64, plan.state_write_idxs.size(), std::string("dsv4_") + name + tag + "_state_write_idxs");
    inp.state_write_pos = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_write_pos.size(), std::string("dsv4_") + name + tag + "_state_write_pos");

    if (plan.n_kv > 0) {
        const int64_t n_tokens = (int64_t) plan.n_visible.size();

        GGML_ASSERT(n_stream > 0);
        GGML_ASSERT(n_tokens%n_stream == 0);

        inp.kq_mask = ggml_new_tensor_4d(ctx, (strcmp(name, "lid") == 0 || cparams.flash_attn) ? GGML_TYPE_F16 : GGML_TYPE_F32, plan.n_kv, n_tokens/n_stream, 1, n_stream);
        ggml_set_input(inp.kq_mask);
        ggml_set_name(inp.kq_mask, (std::string("dsv4_") + name + tag + "_kq_mask").c_str());

        inp.kq_lim = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 1, n_tokens/n_stream, 1, n_stream);
        ggml_set_input(inp.kq_lim);
        ggml_set_name(inp.kq_lim, (std::string("dsv4_") + name + tag + "_kq_lim").c_str());
    }
}

void llm_graph_input_dsv4_raw::set_input(const llama_ubatch * ubatch) {
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->set_input_k_idxs(self_k_idxs);
    }

    if (ced_k_idxs_trailing && ced_k_idxs_trailing->buffer) {
        mctx->set_input_k_idxs_trailing(ced_k_idxs_trailing, ced_k_idxs_trailing_offset);
    }

    // CED prefill trim fix (round 2): fill the dedicated trailing-positions
    // leaf straight from ubatch->pos -- see ced_pos_trailing's doc comment
    // above for why this sources from the ubatch directly rather than from
    // the already-built inp_pos tensor.
    if (ced_pos_trailing && ced_pos_trailing->buffer) {
        GGML_ASSERT(ggml_backend_buffer_is_host(ced_pos_trailing->buffer) &&
                "CED prefill trim: pos trailing-copy destination must be a host-resident input leaf");
        GGML_ASSERT(ubatch->pos != nullptr &&
                "CED prefill trim: ubatch has no positions to source the trailing pos leaf from");

        const uint32_t width = (uint32_t) ced_pos_trailing->ne[0];
        GGML_ASSERT((uint64_t) ced_pos_trailing_offset + width <= (uint64_t) ubatch->n_tokens &&
                "CED prefill trim: trailing pos window falls outside this ubatch's own token range");

        ggml_backend_tensor_set(ced_pos_trailing, ubatch->pos + ced_pos_trailing_offset, 0,
                (size_t) width * ggml_element_size(ced_pos_trailing));
    }

    if (self_attn_mask.raw && self_attn_mask.raw->buffer) {
        mctx->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn, ced_replay_floor);
        dsv4_copy_kq_mask_trailing(self_attn_mask.raw, ced_kq_mask_trailing, ced_k_idxs_trailing_offset);
    }
}

void llm_graph_input_dsv4::set_input(const llama_ubatch * ubatch) {
    const auto & plan_csa = mctx->get_csa_plan(*ubatch);
    const auto & plan_hca = mctx->get_hca_plan(*ubatch);
    const auto & plan_lid = mctx->get_lid_plan(*ubatch);
    const int64_t n_stream = plan_csa.n_stream;

    inp_raw->mctx = mctx->get_raw();
    inp_raw->set_input(ubatch);

    dsv4_set_comp_inputs(inp_csa, plan_csa, "csa", debug > 0, ubatch->n_tokens, n_stream);
    dsv4_set_comp_inputs(inp_hca, plan_hca, "hca", debug > 0, ubatch->n_tokens, n_stream);
    dsv4_set_comp_inputs(inp_lid, plan_lid, "lid", debug > 0, ubatch->n_tokens, n_stream);

    // the trailing copies come from the plan, not the full-width leaf: with the kq_lim path the
    // full [n_kv, n_tokens] mask is not in the graph at all, so it has no buffer to copy from
    dsv4_set_kq_mask_rows(inp_csa.ced_kq_mask_trailing, plan_csa, ubatch->n_tokens, n_stream, ced_mask_trailing_offset);
    dsv4_set_kq_mask_rows(inp_hca.ced_kq_mask_trailing, plan_hca, ubatch->n_tokens, n_stream, ced_mask_trailing_offset);
    dsv4_set_kq_mask_rows(inp_lid.ced_kq_mask_trailing, plan_lid, ubatch->n_tokens, n_stream, ced_mask_trailing_offset);
    dsv4_set_kq_lim(inp_csa.ced_kq_lim_trailing, plan_csa, ubatch->n_tokens, n_stream, ced_mask_trailing_offset);
    dsv4_set_kq_lim(inp_hca.ced_kq_lim_trailing, plan_hca, ubatch->n_tokens, n_stream, ced_mask_trailing_offset);
    dsv4_set_kq_lim(inp_lid.ced_kq_lim_trailing, plan_lid, ubatch->n_tokens, n_stream, ced_mask_trailing_offset);
}

bool llm_graph_input_dsv4::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_dsv4_context *>(params.mctx);

    this->mctx = mctx;
    inp_raw->mctx = mctx->get_raw();

    bool res = true;

    const auto & plan_csa = mctx->get_csa_plan(params.ubatch);
    const auto & plan_hca = mctx->get_hca_plan(params.ubatch);
    const auto & plan_lid = mctx->get_lid_plan(params.ubatch);
    const int64_t n_stream = plan_csa.n_stream;

    const auto * raw_ctx = mctx->get_raw();
    inp_raw->mctx = raw_ctx;

    if (inp_raw->self_k_idxs && inp_raw->self_k_idxs->buffer) {
        res &= inp_raw->self_k_idxs->ne[0] == raw_ctx->get_n_write();
    }
    if (inp_raw->self_attn_mask.raw && inp_raw->self_attn_mask.raw->buffer) {
        res &= dsv4_can_reuse_raw_kq_mask(inp_raw->self_attn_mask.raw, raw_ctx, params.ubatch, n_stream);
    }

    res &= dsv4_can_reuse_comp_input(inp_csa, plan_csa, params.ubatch.n_tokens, n_stream);
    res &= dsv4_can_reuse_comp_input(inp_hca, plan_hca, params.ubatch.n_tokens, n_stream);
    res &= dsv4_can_reuse_comp_input(inp_lid, plan_lid, params.ubatch.n_tokens, n_stream);

    return res;
}

// Test hooks (declared by tests/test-dsv4-rowgroup-inputs.cpp; the graph header
// cannot name comp_plan because llama-kv-cache.h includes it). These are the
// exact builders/fillers the row-group input uses.
void llm_graph_dsv4_build_comp_input(
        ggml_context * ctx,
        llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        const char * name,
        const std::string & tag,
        const llama_cparams & cparams,
        int64_t n_stream);
void llm_graph_dsv4_fill_comp_input(
        const llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream);
void llm_graph_dsv4_copy_kq_mask_rows(ggml_tensor * full, ggml_tensor * rows, uint32_t r0);

// WP_SPINE_ROW_GROUPS (S3). kind: 0 = csa, 1 = hca, 2 = lid.
static llama_dsv4_comp_plan_split dsv4_group_split_plans(
        const llama_kv_cache_dsv4_context * mctx,
        int kind,
        const llama_ubatch & ubatch,
        uint32_t k) {
    const llama_dsv4_comp_state * st = kind == 0 ? mctx->get_csa_state() : kind == 1 ? mctx->get_hca_state() : mctx->get_lid_state();
    const llama_kv_cache_dsv4_comp_context * comp = kind == 0 ? mctx->get_csa() : kind == 1 ? mctx->get_hca() : mctx->get_lid();

    return llama_dsv4_split_comp_plan(ubatch, st->get_ratio(), st->get_overlap(), st->get_state_size(),
            comp->get_write_capacity(), st->get_n_stream(), st->get_n_rs_seq(), mctx->get_rs_idx_ubatch(), k);
}

static const llama_kv_cache_dsv4_context::comp_plan & dsv4_group_plan(
        const llama_dsv4_comp_plan_split & split, int group) {
    return group == 0 ? split.a : split.b;
}

static const char * dsv4_kind_name(int kind) {
    return kind == 0 ? "csa" : kind == 1 ? "hca" : "lid";
}

llm_graph_input_dsv4_rowgroup::llm_graph_input_dsv4_rowgroup(
        const llama_cparams & cparams,
        const llama_kv_cache_dsv4_context * mctx,
        int      group,
        uint32_t k,
        uint32_t R) :
    facade(std::make_unique<llm_graph_input_dsv4>(cparams,
                std::make_unique<llm_graph_input_dsv4_raw>(cparams, mctx->get_raw()), mctx)),
    cparams(cparams),
    mctx(mctx),
    group(group),
    k(k),
    r0(group == 0 ? 0 : k),
    width(group == 0 ? k : R - k) {
    GGML_ASSERT(group == 0 || group == 1);
    GGML_ASSERT(k > 0 && k < R);
}

void llm_graph_input_dsv4_rowgroup::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(r0 + width <= ubatch->n_tokens);

    facade->mctx = mctx;
    auto * raw = facade->inp_raw.get();
    const auto * raw_ctx = mctx->get_raw();
    raw->mctx = raw_ctx;

    if (inp_pos && inp_pos->buffer) {
        GGML_ASSERT(ubatch->pos != nullptr);
        ggml_backend_tensor_set(inp_pos, ubatch->pos + r0, 0, (size_t) width * ggml_element_size(inp_pos));
    }

    if (raw->self_k_idxs && raw->self_k_idxs->buffer) {
        raw_ctx->set_input_k_idxs_trailing(raw->self_k_idxs, r0);
    }

    if (raw->self_attn_mask.raw && raw->self_attn_mask.raw->buffer) {
        GGML_ASSERT(parent_kq_mask && "row group: parent raw kq_mask must be built before the group input");
        llm_graph_dsv4_copy_kq_mask_rows(parent_kq_mask, raw->self_attn_mask.raw, r0);
    }

    llm_graph_input_dsv4::comp_input * comps[3] = { &facade->inp_csa, &facade->inp_hca, &facade->inp_lid };
    for (int kind = 0; kind < 3; ++kind) {
        const auto split = dsv4_group_split_plans(mctx, kind, *ubatch, k);
        llm_graph_dsv4_fill_comp_input(*comps[kind], dsv4_group_plan(split, group), width, 1);
    }
}

bool llm_graph_input_dsv4_rowgroup::can_reuse(const llm_graph_params & params) {
    const auto * mctx_new = static_cast<const llama_kv_cache_dsv4_context *>(params.mctx);

    this->mctx = mctx_new;
    facade->mctx = mctx_new;

    const auto * raw_ctx = mctx_new->get_raw();
    facade->inp_raw->mctx = raw_ctx;

    bool res = true;

    // the split plans assume consecutive positions; allow_reuse() does not compare them
    const llama_ubatch & ub = params.ubatch;
    res &= ub.pos != nullptr;
    for (uint32_t i = 1; res && i < ub.n_tokens; ++i) {
        res &= ub.pos[i] == ub.pos[0] + (llama_pos) i;
    }

    if (inp_pos && inp_pos->buffer) {
        res &= inp_pos->ne[0] == (int64_t) width;
    }

    auto * raw = facade->inp_raw.get();
    if (raw->self_k_idxs && raw->self_k_idxs->buffer) {
        res &= raw->self_k_idxs->ne[0] == (int64_t) width;
    }
    if (raw->self_attn_mask.raw && raw->self_attn_mask.raw->buffer) {
        res &= raw->self_attn_mask.raw->ne[0] == (int64_t) raw_ctx->get_n_kv() &&
               raw->self_attn_mask.raw->ne[1] == (int64_t) width &&
               raw->self_attn_mask.raw->ne[2] == 1 && raw->self_attn_mask.raw->ne[3] == 1;
    }

    const llm_graph_input_dsv4::comp_input * comps[3] = { &facade->inp_csa, &facade->inp_hca, &facade->inp_lid };
    for (int kind = 0; kind < 3; ++kind) {
        const auto split = dsv4_group_split_plans(mctx_new, kind, params.ubatch, k);
        res &= dsv4_can_reuse_comp_input(*comps[kind], dsv4_group_plan(split, group), width, 1);
    }

    return res;
}

void llm_graph_dsv4_build_comp_input(
        ggml_context * ctx,
        llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        const char * name,
        const std::string & tag,
        const llama_cparams & cparams,
        int64_t n_stream) {
    dsv4_build_comp_inputs(ctx, inp, plan, name, tag, cparams, n_stream);
}

void llm_graph_dsv4_fill_comp_input(
        const llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream) {
    dsv4_set_comp_inputs(inp, plan, "dsv4", false, n_tokens, n_stream);
}

void llm_graph_dsv4_copy_kq_mask_rows(ggml_tensor * full, ggml_tensor * rows, uint32_t r0) {
    dsv4_copy_kq_mask_trailing(full, rows, r0);
}

llm_graph_input_dsv4_rowgroup * llm_graph_context::build_inp_dsv4_rowgroup(
        const llm_graph_input_dsv4 * parent, int group, uint32_t k) const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_dsv4_context *>(mctx);
    const auto * raw_ctx  = mctx_cur->get_raw();

    GGML_ASSERT(parent && parent->inp_raw && parent->inp_raw->self_attn_mask.raw);
    GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "DSV4 expects SWA raw cache");

    const uint32_t R = ubatch.n_tokens;
    const int64_t n_stream = mctx_cur->get_csa_plan(ubatch).n_stream;
    GGML_ASSERT(n_stream == 1 && "WP_SPINE_ROW_GROUPS: row groups require a single stream");
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "WP_SPINE_ROW_GROUPS: row groups assume flat RoPE positions");

    auto inp = std::make_unique<llm_graph_input_dsv4_rowgroup>(cparams, mctx_cur, group, k, R);
    auto & f = *inp->facade;
    const uint32_t width = inp->get_width();
    const std::string tag = group == 0 ? "_gA" : group == 1 ? "_gB" : group == 2 ? "_gC" : "_gD";

    inp->inp_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, width);
    ggml_set_input(inp->inp_pos);
    ggml_set_name(inp->inp_pos, ("inp_pos" + tag).c_str());

    f.inp_raw->self_k_idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, width);
    ggml_set_input(f.inp_raw->self_k_idxs);
    ggml_set_name(f.inp_raw->self_k_idxs, ("dsv4_raw_k_idxs" + tag).c_str());

    const auto type = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;
    f.inp_raw->self_attn_mask.raw = ggml_new_tensor_4d(ctx0, type, raw_ctx->get_n_kv(), width, 1, 1);
    f.inp_raw->self_attn_mask.n_kv = raw_ctx->get_n_kv();
    ggml_set_input(f.inp_raw->self_attn_mask.raw);
    ggml_set_name(f.inp_raw->self_attn_mask.raw, ("attn_inp_kq_mask" + tag).c_str());
    inp->parent_kq_mask = parent->inp_raw->self_attn_mask.raw;

    f.inp_raw->self_k_rot = raw_ctx->get_k_rot();

    llm_graph_input_dsv4::comp_input * comps[3] = { &f.inp_csa, &f.inp_hca, &f.inp_lid };
    for (int kind = 0; kind < 3; ++kind) {
        const auto split = dsv4_group_split_plans(mctx_cur, kind, ubatch, k);
        dsv4_build_comp_inputs(ctx0, *comps[kind], dsv4_group_plan(split, group), dsv4_kind_name(kind), tag, cparams, n_stream);
    }

    f.inp_csa.k_rot = mctx_cur->get_csa()->get_k_rot();
    f.inp_hca.k_rot = mctx_cur->get_hca()->get_k_rot();
    f.inp_lid.k_rot = mctx_cur->get_lid()->get_k_rot();

    return (llm_graph_input_dsv4_rowgroup *) res->add_input(std::move(inp));
}

void llm_graph_input_attn_cross::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(cross_attn_mask.raw);

    const int64_t n_enc    = cross_attn_mask.raw->ne[0];
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ggml_backend_buffer_is_host(cross_attn_mask.raw->buffer));
    GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

    const auto fill_mask = [&](auto * data) {
        using T = std::remove_reference_t<decltype(*data)>;
        for (int i = 0; i < n_tokens; ++i) {
            GGML_ASSERT(!cross->seq_ids_enc.empty() && "llama_encode must be called first");
            for (int j = 0; j < n_enc; ++j) {
                float f = -INFINITY;

                for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                    const llama_seq_id seq_id = ubatch->seq_id[i][s];

                    if (cross->seq_ids_enc[j].find(seq_id) != cross->seq_ids_enc[j].end()) {
                        f = 0.0f;
                    }
                }

                data[i*n_enc + j] = llama_cast<T>(f);
            }
        }
    };

    if (cross_attn_mask.raw->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) cross_attn_mask.raw->data);
    } else {
        fill_mask((float *) cross_attn_mask.raw->data);
    }
}

void llm_graph_input_mem_hybrid::set_input(const llama_ubatch * ubatch) {
    // MAD-114: paged path mirrors llm_graph_input_attn_kv::set_input — all
    // three per-graph tensors (slot_mapping, context_lens, q_lens) are
    // populated here from the cache's host mirrors.
    if (inp_attn->is_paged) {
        GGML_ASSERT(inp_attn->paged_slot_mapping != nullptr);
        GGML_ASSERT(inp_attn->paged_context_lens != nullptr);
        GGML_ASSERT(inp_attn->paged_q_lens       != nullptr);
        GGML_ASSERT(inp_attn->mctx_paged         != nullptr);

        const auto * paged_parent = inp_attn->mctx_paged->parent();
        std::vector<int32_t> slots((size_t) ubatch->n_tokens, -1);
        const bool ok = paged_parent->compute_slot_mapping(ubatch, slots.data());
        GGML_ASSERT(ok && "paged hybrid set_input: compute_slot_mapping failed");

        inp_attn->update_paged_attn_max_ctx_len();
        inp_attn->update_paged_attn_q_lens((uint32_t) ubatch->n_tokens);
        ggml_backend_tensor_set(inp_attn->paged_slot_mapping, slots.data(), 0,
                                sizeof(int32_t) * slots.size());
        ggml_backend_tensor_set(inp_attn->paged_context_lens, paged_parent->h_context_lens_data(), 0,
                                sizeof(int32_t) * paged_parent->h_context_lens_size());
        ggml_backend_tensor_set(inp_attn->paged_q_lens,       paged_parent->h_q_lens_data(),       0,
                                sizeof(int32_t) * paged_parent->h_q_lens_size());
    } else {
        mctx->get_attn()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);
        mctx->get_attn()->set_input_v_idxs(inp_attn->self_v_idxs, ubatch);

        // kv_rows and the mask stay unallocated if all attention layers have their own (e.g. qwen4exp QSA)
        mctx->get_attn()->set_input_attn_mask(inp_attn->self_attn_mask, ubatch, cparams.causal_attn);
    }

    inp_rs->set_input_rep(mctx->get_recr(), ubatch);

    llm_graph_rs_trace(inp_rs.get(), mctx->get_recr(), ubatch);
}

bool llm_graph_input_mem_hybrid::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    if (inp_attn->is_paged) {
        // Paged attn: graph reusable when the new batch's n_tokens still
        // matches the slot_mapping tensor we sized at build time, and the
        // attn ctx is still paged.
        const auto * new_paged = mctx->get_attn_paged();
        if (!new_paged) {
            return false;
        }
        inp_attn->mctx_paged = new_paged;
        res &= inp_attn->paged_slot_mapping != nullptr
            && inp_attn->paged_slot_mapping->ne[0] == params.ubatch.n_tokens;
    } else {
        res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;
      //res &= inp_attn->self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there

        res &= can_reuse_attn_mask(inp_attn->self_attn_mask, mctx->get_attn(), params.ubatch, params.cparams);
    }

    res &= inp_rs->s_copy->ne[0] == mctx->get_recr()->get_n_rs();

    res &= inp_rs->s_copy_main->ne[0] == params.ubatch.n_seqs;

    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();
    res &= inp_rs->s_in_place == mctx->get_recr()->states_in_place(params.ubatch.n_seqs, params.ubatch.n_seq_tokens);
    res &= inp_rs->s_gdn_in_place == mctx->get_recr()->gdn_states_in_place(params.ubatch.n_seqs, params.ubatch.n_seq_tokens);

    return res;
}

// TODO: Hybrid input classes are a bit redundant.
// Instead of creating a hybrid input, the graph can simply create 2 separate inputs.
// Refactoring is required in the future.
void llm_graph_input_mem_hybrid_k::set_input(const llama_ubatch * ubatch) {
    mctx->get_attn()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);

    // leave the mask unallocated if all attention layers have their own (e.g. glm5-next DSA)
    if (inp_attn->self_attn_mask.raw->buffer) {
        mctx->get_attn()->set_input_attn_mask(inp_attn->self_attn_mask, ubatch, cparams.causal_attn);
    }

    llm_graph_rs_fill_copies(inp_rs.get(), mctx->get_recr());

    inp_rs->set_input_rep(mctx->get_recr(), ubatch);

    llm_graph_rs_trace(inp_rs.get(), mctx->get_recr(), ubatch);
}

bool llm_graph_input_mem_hybrid_k::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;

    res &= can_reuse_attn_mask(inp_attn->self_attn_mask, mctx->get_attn(), params.ubatch, params.cparams);

    res &= inp_rs->s_copy->ne[0] == mctx->get_recr()->get_n_rs();

    res &= inp_rs->s_copy_main->ne[0] == params.ubatch.n_seqs;

    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();
    res &= inp_rs->s_in_place == mctx->get_recr()->states_in_place(params.ubatch.n_seqs, params.ubatch.n_seq_tokens);
    res &= inp_rs->s_gdn_in_place == mctx->get_recr()->gdn_states_in_place(params.ubatch.n_seqs, params.ubatch.n_seq_tokens);

    return res;
}

void llm_graph_input_mem_hybrid_iswa::set_input(const llama_ubatch * ubatch) {
    const auto * attn_ctx = mctx->get_attn();

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        attn_ctx->get_base()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);
        attn_ctx->get_base()->set_input_v_idxs(inp_attn->self_v_idxs, ubatch);
    }

    if (inp_attn->self_attn_mask.raw && inp_attn->self_attn_mask.raw->buffer) {
        attn_ctx->get_base()->set_input_attn_mask(inp_attn->self_attn_mask, ubatch, cparams.causal_attn);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        attn_ctx->get_swa()->set_input_k_idxs(inp_attn->self_k_idxs_swa, ubatch);
        attn_ctx->get_swa()->set_input_v_idxs(inp_attn->self_v_idxs_swa, ubatch);
    }

    if (inp_attn->self_attn_mask_swa.raw && inp_attn->self_attn_mask_swa.raw->buffer) {
        attn_ctx->get_swa()->set_input_attn_mask(inp_attn->self_attn_mask_swa, ubatch, cparams.causal_attn);
    }

    llm_graph_rs_fill_copies(inp_rs.get(), mctx->get_recr());

    inp_rs->set_input_rep(mctx->get_recr(), ubatch);

    llm_graph_rs_trace(inp_rs.get(), mctx->get_recr(), ubatch);
}

bool llm_graph_input_mem_hybrid_iswa::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    const auto * attn_ctx = mctx->get_attn();

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;
      //res &= inp_attn->self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    }

    res &= can_reuse_attn_mask(inp_attn->self_attn_mask, attn_ctx->get_base(), params.ubatch, params.cparams);

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        res &= inp_attn->self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
      //res &= inp_attn->self_v_idxs_swa->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    }

    res &= can_reuse_attn_mask(inp_attn->self_attn_mask_swa, attn_ctx->get_swa(), params.ubatch, params.cparams);

    res &= inp_rs->s_copy->ne[0] == mctx->get_recr()->get_n_rs();

    res &= inp_rs->s_copy_main->ne[0] == params.ubatch.n_seqs;

    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();
    res &= inp_rs->s_in_place == mctx->get_recr()->states_in_place(params.ubatch.n_seqs, params.ubatch.n_seq_tokens);
    res &= inp_rs->s_gdn_in_place == mctx->get_recr()->gdn_states_in_place(params.ubatch.n_seqs, params.ubatch.n_seq_tokens);

    return res;
}

void llm_graph_input_mem_hybrid_iswa_rel::set_input(const llama_ubatch * ubatch) {
    const auto * attn_ctx = mctx->get_attn();

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        attn_ctx->get_base()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);
        attn_ctx->get_base()->set_input_v_idxs(inp_attn->self_v_idxs, ubatch);
    }

    if (inp_attn->self_attn_mask.raw && inp_attn->self_attn_mask.raw->buffer) {
        attn_ctx->get_base()->set_input_attn_mask(inp_attn->self_attn_mask, ubatch, cparams.causal_attn);
    }

    if (self_rel_pos->buffer) {
        attn_ctx->get_base()->set_input_relative_pos(self_rel_pos, ubatch, extent);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        attn_ctx->get_swa()->set_input_k_idxs(inp_attn->self_k_idxs_swa, ubatch);
        attn_ctx->get_swa()->set_input_v_idxs(inp_attn->self_v_idxs_swa, ubatch);
    }

    if (inp_attn->self_attn_mask_swa.raw && inp_attn->self_attn_mask_swa.raw->buffer) {
        attn_ctx->get_swa()->set_input_attn_mask(inp_attn->self_attn_mask_swa, ubatch, cparams.causal_attn);
    }

    if (self_rel_pos_swa->buffer) {
        attn_ctx->get_swa()->set_input_relative_pos(self_rel_pos_swa, ubatch, extent_swa);
    }

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    // with every recurrent state read in place nothing reads s_copy, so the allocator gives it no buffer
    // (same guard as llm_graph_input_rs::set_input above)
    if (inp_rs->s_copy && inp_rs->s_copy->buffer) {
        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }

    inp_rs->set_input_rep(mctx->get_recr(), ubatch);
}

bool llm_graph_input_mem_hybrid_iswa_rel::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    const auto * attn_ctx = mctx->get_attn();

    // the masks are always dense, see build_inp_mem_hybrid_iswa_rel()

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;
    }

    res &= can_reuse_kq_mask(inp_attn->self_attn_mask.raw, attn_ctx->get_base(), params.ubatch, params.cparams);

    res &= self_rel_pos->ne[0] == attn_ctx->get_base()->get_n_kv();
    res &= self_rel_pos->ne[1] == params.ubatch.n_tokens;

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        res &= inp_attn->self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
    }

    res &= can_reuse_kq_mask(inp_attn->self_attn_mask_swa.raw, attn_ctx->get_swa(), params.ubatch, params.cparams);

    res &= self_rel_pos_swa->ne[0] == attn_ctx->get_swa()->get_n_kv();
    res &= self_rel_pos_swa->ne[1] == params.ubatch.n_tokens;

    res &= inp_rs->s_copy->ne[0] == mctx->get_recr()->get_n_rs();

    res &= inp_rs->s_copy_main->ne[0] == params.ubatch.n_seqs;

    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();
    res &= inp_rs->s_in_place == mctx->get_recr()->states_in_place(params.ubatch.n_seqs, params.ubatch.n_seq_tokens);
    res &= inp_rs->s_gdn_in_place == mctx->get_recr()->gdn_states_in_place(params.ubatch.n_seqs, params.ubatch.n_seq_tokens);

    return res;
}

void llm_graph_input_sampling::set_input(const llama_ubatch * ubatch) {
    // set the inputs only for the active samplers in the current ubatch
    std::unordered_set<llama_seq_id> active_samplers;
    for (uint32_t i = 0; i < ubatch->n_tokens; i++) {
        if (ubatch->output[i]) {
            llama_seq_id seq_id = ubatch->seq_id[i][0];
            active_samplers.insert(seq_id);
        }
    }

    for (auto seq_id : active_samplers) {
        if (samplers.find(seq_id) == samplers.end()) {
            continue;
        }

        auto & sampler = samplers[seq_id];

        if (sampler->iface->backend_set_input) {
            sampler->iface->backend_set_input(sampler);
        }
    }
}

bool llm_graph_input_sampling::can_reuse(const llm_graph_params & params) {
    if (samplers.size() != params.samplers.size()) {
        return false;
    }

    for (const auto & [seq_id, sampler] : params.samplers) {
        if (samplers[seq_id] != sampler) {
            return false;
        }
    }

    return true;
}

//
// llm_graph_result
//

llm_graph_result::llm_graph_result(int64_t max_nodes) : max_nodes(max_nodes) {
    reset();

    const char * LLAMA_GRAPH_RESULT_DEBUG = getenv("LLAMA_GRAPH_RESULT_DEBUG");
    debug = LLAMA_GRAPH_RESULT_DEBUG ? atoi(LLAMA_GRAPH_RESULT_DEBUG) : 0;
}

int64_t llm_graph_result::get_max_nodes() const {
    return max_nodes;
}

void llm_graph_result::set_max_nodes(int64_t max_nodes) {
    this->max_nodes = max_nodes;
}

void llm_graph_result::reset() {
    t_inp_tokens  = nullptr;
    t_inp_embd    = nullptr;
    t_logits      = nullptr;
    t_embd        = nullptr;
    t_embd_pooled = nullptr;
    t_h_nextn     = nullptr;
    t_stage_out   = nullptr;
    t_stage_in    = nullptr;
    t_trace_layer_out.clear();

    t_layer_inp.resize(LLAMA_MAX_LAYERS + 1);
    std::fill(t_layer_inp.begin(), t_layer_inp.end(), nullptr);
    layer_inp_skipped = false;

    t_argmax = nullptr;
    t_dspark_conf = nullptr;
    t_topk_ids  = nullptr;
    t_topk_vals = nullptr;

    t_sampled.clear();
    t_sampled_probs.clear();
    t_sampled_logits.clear();
    t_candidates.clear();
    t_sampling_all.clear();
    t_moe_ids.clear();

    params = {};

    inputs.clear();
    fused_nodes.clear();
    hdmd_inputs.clear();

    const size_t meta_size = ggml_tensor_overhead()*max_nodes + ggml_graph_overhead_custom(max_nodes, false);
    if (meta_size != buf_compute_meta_size) {
        // not make_unique: it would zero the whole reserve and make its pages resident
        buf_compute_meta.reset(new uint8_t[meta_size]);
        buf_compute_meta_size = meta_size;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ buf_compute_meta_size,
        /*.mem_buffer =*/ buf_compute_meta.get(),
        /*.no_alloc   =*/ true,
    };

    ctx_compute.reset(ggml_init(params));

    gf = ggml_new_graph_custom(ctx_compute.get(), max_nodes, false);
}

void llm_graph_result::set_inputs(const llama_ubatch * ubatch) {
    for (auto & input : inputs) {
        input->set_input(ubatch);
    }
}

void llm_graph_result::set_outputs(const llm_graph_params & params) {
    if (t_logits != nullptr) {
        ggml_set_output(t_logits);
    }
    if (t_embd != nullptr) {
        ggml_set_output(t_embd);
    }
    if (t_embd_pooled != nullptr) {
        ggml_set_output(t_embd_pooled);
    }
    if (t_h_nextn != nullptr) {
        ggml_set_output(t_h_nextn);
    }
    if (t_stage_out != nullptr) {
        ggml_set_output(t_stage_out);
    }
    {
        const auto & embeddings_layer_inp = params.cparams.embeddings_layer_inp;
        for (size_t il = 0; il < embeddings_layer_inp.size() && !params.cparams.embeddings_layer_inp_dev; ++il) {
            if (embeddings_layer_inp[il]) {
                if (t_layer_inp[il] == nullptr && layer_inp_skipped) {
                    continue;
                }
                GGML_ASSERT(t_layer_inp[il] != nullptr && "layer input tensor is null");
                ggml_set_output(t_layer_inp[il]);
            }
        }
    }
    // the chains are read on the host after compute, so keep every one alive
    for (auto * tensor : t_sampling_all) {
        if (tensor != nullptr) {
            ggml_set_output(tensor);
        }
    }
}

bool llm_graph_result::can_reuse(const llm_graph_params & params) {
    if (!this->params.allow_reuse(params)) {
        if (debug > 1) {
            LLAMA_LOG_DEBUG("%s: cannot reuse graph due to incompatible graph parameters\n", __func__);
        }

        return false;
    }

    if (debug > 1) {
        LLAMA_LOG_DEBUG("%s: checking compatibility of %d inputs:\n", __func__, (int) inputs.size());
    }

    bool res = true;

    for (auto & input : inputs) {
        const bool cur = input->can_reuse(params);

        if (debug > 1) {
            LLAMA_LOG_DEBUG("%s: can_reuse = %d\n", "placeholder", cur);
        }

        res = res && cur;
    }

    if (debug > 0) {
        LLAMA_LOG_DEBUG("%s: can reuse graph = %d\n", __func__, res);
    }

    return res;
}

llm_graph_input_i * llm_graph_result::add_input(llm_graph_input_ptr input) {
    inputs.emplace_back(std::move(input));
    return inputs.back().get();
}

void llm_graph_result::add_fused_node(llm_graph_fused_node result) {
    fused_nodes.push_back(result);
}

ggml_tensor * llm_graph_result::get_hdmd_input(const ggml_tensor * cur, const ggml_tensor * rot) const {
    const auto it = hdmd_inputs.find({ cur, rot });
    return it == hdmd_inputs.end() ? nullptr : it->second;
}

void llm_graph_result::set_hdmd_input(const ggml_tensor * cur, const ggml_tensor * rot, ggml_tensor * res) {
    hdmd_inputs[{ cur, rot }] = res;
}

void llm_graph_result::set_params(const llm_graph_params & params) {
    this->params = params;
}

//
// llm_graph_context
//

llm_graph_context::llm_graph_context(const llm_graph_params & params) :
    model            (*params.model),
    hparams          (model.hparams),
    cparams          (params.cparams),
    ubatch           (params.ubatch),
    prec_policy      (model.prec_policy),
    n_embd           (hparams.n_embd),
    n_layer          (hparams.n_layer()),
    n_layer_nextn    (hparams.n_layer_nextn),
    n_rot            (hparams.n_rot()),
    n_ctx            (cparams.n_ctx),
    n_head           (hparams.n_head()),
    n_head_kv        (hparams.n_head_kv()),
    n_embd_head_k    (hparams.n_embd_head_k()),
    n_embd_k_gqa     (hparams.n_embd_k_gqa()),
    n_embd_head_v    (hparams.n_embd_head_v()),
    n_embd_v_gqa     (hparams.n_embd_v_gqa()),
    n_expert         (hparams.n_expert),
    n_expert_used    (hparams.n_expert_used()),
    freq_base        (cparams.rope_freq_base),
    freq_scale       (cparams.rope_freq_scale),
    ext_factor       (cparams.yarn_ext_factor),
    attn_factor      (cparams.yarn_attn_factor),
    beta_fast        (cparams.yarn_beta_fast),
    beta_slow        (cparams.yarn_beta_slow),
    norm_eps         (hparams.f_norm_eps),
    norm_rms_eps     (hparams.f_norm_rms_eps),
    n_tokens         (ubatch.n_tokens),
    n_outputs        (params.n_outputs),
    n_ctx_orig       (cparams.n_ctx_orig_yarn),
    pooling_type     (cparams.pooling_type),
    rope_type        (hparams.rope_type),
    sched            (params.sched),
    backend_cpu      (params.backend_cpu),
    cvec             (params.cvec),
    loras            (params.loras),
    ml8_reg          (params.ml8_reg),
    mctx             (params.mctx),
    cross            (params.cross),
    expert_dispatch  (params.expert_dispatch),
    moe_cache        (params.moe_cache),
    layer_cut        (params.layer_cut),
    stage_il         (params.stage_il),
    hdmd             (model.hdmd.rot.empty() ? nullptr : &model.hdmd),
    layer_inp_dev    (params.layer_inp_dev),
    layer_inp_src    (params.layer_inp_src),
    h_nextn_dev      (params.h_nextn_dev),
    h_nextn_src      (params.h_nextn_src),
    w_scales         (params.w_scales),
    samplers         (params.samplers),
    cb_func          (params.cb),
    res              (params.res),
    ctx0             (res->get_ctx()),
    gf               (res->get_gf()) {
        res->set_params(params);
        if (expert_dispatch != nullptr) {
            expert_dispatch->begin_graph_build(ctx0);
        }
    }

void llm_graph_context::cb(ggml_tensor * cur, const char * name, int il) const {
    if (cb_func) {
        if (row_group_idx >= 0) {
            // WP_SPINE_ROW_GROUPS: tag group-emitted names, e.g. ffn_moe_issued_gA-12
            const char * rg_tag = row_group_idx == 0 ? "_gA" : row_group_idx == 1 ? "_gB" : row_group_idx == 2 ? "_gC" : "_gD";
            const std::string tagged = std::string(name) + rg_tag;
            cb_func(ubatch, cur, tagged.c_str(), il);
            return;
        }
        cb_func(ubatch, cur, name, il);
    }
}

ggml_tensor * llm_graph_context::shexp_after_issue(ggml_tensor * cur, int il, const ggml_tensor * w_hint) {
    if (!moe_dispatch_split_shexp || expert_dispatch == nullptr || il < 0 || cur == nullptr) {
        return cur;
    }
    // WP_SHEXP_SPINE_PIN=1 (default off), in-process local experts only: build the shared-expert input from the spine's
    // own data and pin it to the GPU that holds the shared-expert weights. Unpinned, graph-order expansion placed these
    // nodes (and the shexp FP8_QUANT_ROT) on the local-expert GPU, so the spine's shexp split waited for the routed
    // experts. The default issue edge is kept as a dead end on the local GPU so the dispatch structure is unchanged.
    // Bit-identical to the gated form: elem0 += +0 (same +0 construction as WP_SHEXP_NO_GATE).
    static const bool spine_pin = [] {
        const char * e = std::getenv("WP_SHEXP_SPINE_PIN");
        return e != nullptr && e[0] == '1';
    }();
    ggml_backend_t local_be = expert_dispatch->local_compute_backend();
    if (spine_pin && w_hint != nullptr && w_hint->buffer != nullptr && local_be != nullptr && sched != nullptr) {
        ggml_backend_t spine_be = nullptr;
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(w_hint->buffer);
        for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
            ggml_backend_t b = ggml_backend_sched_get_backend(sched, i);
            if (b != local_be && ggml_backend_dev_type(ggml_backend_get_device(b)) == GGML_BACKEND_DEVICE_TYPE_GPU &&
                ggml_backend_supports_buft(b, buft)) {
                spine_be = b;
                break;
            }
        }
        if (spine_be != nullptr) {
            ggml_tensor * keep = ggml_scale(ctx0, ggml_view_1d(ctx0, cur, 1, 0), 1.0f);   // 1 element: a graph output, never freed
            ggml_backend_sched_set_tensor_backend(sched, keep, local_be);
            keep = expert_dispatch->after_issue(ctx0, keep, il, row_group_idx);
            ggml_backend_sched_set_tensor_backend(sched, keep, local_be);
            ggml_build_forward_expand(gf, keep);
            ggml_tensor * g    = ggml_scale(ctx0, cur, 1.0f);
            ggml_tensor * e0   = ggml_view_1d(ctx0, cur, 1, 0);
            ggml_tensor * sq   = ggml_sqr(ctx0, e0);
            ggml_tensor * zero = ggml_scale_bias(ctx0, sq, 0.0f, 0.0f);
            g = ggml_acc_inplace(ctx0, g, zero, g->nb[1], g->nb[2], g->nb[3], 0);
            for (ggml_tensor * t : { g->src[0], sq, zero, g }) {
                ggml_backend_sched_set_tensor_backend(sched, t, spine_be);
            }
            cb(g, "ffn_shexp_in", il);
            return g;
        }
    }
    // Distinct tensor so acc_inplace cannot alias the activations issue reads.
    // scale(1) is a real op (new storage); after_issue then pins that storage
    // to the issue node. Issue copies `cur` first; this acc runs after.
    ggml_tensor * gated = ggml_scale(ctx0, cur, 1.0f);
    static const bool no_gate = [] {
        const char * e = std::getenv("WP_SHEXP_NO_GATE");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    if (no_gate) {
        // Opt-in: no data edge to the CPU issue node, so the shexp FFN stays in
        // the GPU split BEFORE issue (no separate post-issue GPU split, no 4-byte
        // H2D of the issue output). The issue output is always exactly +0.0f, so
        // the original gate was `elem0 += +0`. Reproduce it GPU-locally with a
        // +0 derived from cur itself (sqr(x)*0+0 = +0 for every finite x) so the
        // result stays bit-identical, incl. -0.0 -> +0.0 canonicalisation.
        ggml_tensor * e0   = ggml_view_1d(ctx0, cur, 1, 0);
        ggml_tensor * zero = ggml_scale_bias(ctx0, ggml_sqr(ctx0, e0), 0.0f, 0.0f);
        gated = ggml_acc_inplace(ctx0, gated, zero, gated->nb[1], gated->nb[2], gated->nb[3], 0);
        cb(gated, "ffn_shexp_in", il);
        return gated;
    }
    gated = expert_dispatch->after_issue(ctx0, gated, il, row_group_idx);
    cb(gated, "ffn_shexp_in", il);
    return gated;
}

// Link codecs for the cross-device copies of the local-expert MoE (prefill only). Knobs read once per process.
enum class link_codec { f32, bf16, fp8 };

static link_codec link_codec_a_knob() {
    static const link_codec c = [] {
        const char * e = std::getenv("WP_LINK_CODEC_A");
        if (e == nullptr || e[0] == '\0' || std::strcmp(e, "f32") == 0) {
            return link_codec::f32;
        }
        if (std::strcmp(e, "bf16") == 0) {
            return link_codec::bf16;
        }
        if (std::strcmp(e, "fp8") == 0) {
            return link_codec::fp8;
        }
        LLAMA_LOG_WARN("WP_LINK_CODEC_A=%s not supported (f32, bf16 or fp8), using f32\n", e);
        return link_codec::f32;
    }();
    return c;
}

static link_codec link_codec_b_knob() {
    static const link_codec c = [] {
        const char * e = std::getenv("WP_LINK_CODEC_B");
        if (e == nullptr || e[0] == '\0' || std::strcmp(e, "f32") == 0) {
            return link_codec::f32;
        }
        if (std::strcmp(e, "bf16") == 0) {
            return link_codec::bf16;
        }
        LLAMA_LOG_WARN("WP_LINK_CODEC_B=%s not supported (f32 or bf16), using f32\n", e);
        return link_codec::f32;
    }();
    return c;
}

static int64_t link_codec_min_tokens() {
    static const int64_t v = [] {
        const char * e = std::getenv("WP_LINK_CODEC_MIN_TOKENS");
        const long long n = (e != nullptr && e[0] != '\0') ? std::atoll(e) : 513;
        return (int64_t) (n > 0 ? n : 513);
    }();
    return v;
}

// WP_LOCAL_EXPERT_ACT_MODE as the MoE op sees it (0 auto, 1 fp8, 2 bf16). Same parse as the override below.
static int link_codec_act_mode() {
    const char * e = std::getenv("WP_LOCAL_EXPERT_ACT_MODE");
    if (e != nullptr && e[0] == '1' && e[1] == '\0') {
        return 1;
    }
    if (e != nullptr && e[0] == '2' && e[1] == '\0') {
        return 2;
    }
    return 0;
}

// First GPU backend of the schedule that is not the local expert GPU (the spine: the rest of the graph).
static ggml_backend_t link_codec_spine_backend(ggml_backend_sched_t sched, ggml_backend_t local_be) {
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
        ggml_backend_t b = ggml_backend_sched_get_backend(sched, i);
        if (b != local_be && ggml_backend_dev_type(ggml_backend_get_device(b)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            return b;
        }
    }
    return nullptr;
}

ggml_tensor * llm_graph_context::build_local_experts_partial(ggml_tensor * x,
                                                             ggml_tensor * selected,
                                                             ggml_tensor * weights,
                                                             int           il,
                                                             float         swiglu_clamp,
                                                             int32_t       group,
                                                             int32_t       chunk_index,
                                                             bool          last_chunk) const {
    pipe_local_experts::provider * local = pipe_local_experts::get_provider();
    GGML_ASSERT(local != nullptr && local->has_layer(il));
    GGML_ASSERT(expert_dispatch != nullptr);

    const int64_t n_embd = x->ne[0];
    const int64_t n_tok  = selected->ne[1];
    const int64_t n_used = selected->ne[0];
    GGML_ASSERT(x->ne[1] == n_tok && weights->ne[1] == n_used && weights->ne[2] == n_tok);

    ggml_tensor * mask = local->mask(il);
    GGML_ASSERT(mask != nullptr && mask->type == GGML_TYPE_I32);
    const pipe_local_experts::layer_consts cl = local->consts(il);
    const int slot = expert_dispatch->local_offset_slot(group, chunk_index);

    // The GPU backend that owns the arena. Pinned on every node this function creates, so the local node
    // and its input chain never land on CPU (the paired wait stays on CPU).
    ggml_backend_t local_backend = expert_dispatch->local_compute_backend();
    GGML_ASSERT(local_backend != nullptr);

    // Link codecs (WP_LINK_CODEC_A/B, prefill only). Default f32: nothing below changes the graph.
    const link_codec codec_a_req = link_codec_a_knob();
    const link_codec codec_b_req = link_codec_b_knob();
    const bool       codec_pre   = (codec_a_req != link_codec::f32 || codec_b_req != link_codec::f32) &&
                                   n_tok >= link_codec_min_tokens();
    ggml_backend_t   spine_be    = codec_pre ? link_codec_spine_backend(sched, local_backend) : nullptr;
    const bool       codec_x_ok  = spine_be != nullptr && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x);
    const link_codec codec_b     = codec_x_ok ? codec_b_req : link_codec::f32;

    // WP_LOCAL_DEVTABLE: decode-sized nodes (and every decode publish) read the provider's static per-layer device
    // tables (pinned VRAM slot or in-place pinned host blob per expert): no ring, no decode gate, no phase tag.
    ggml_tensor * dt_g = nullptr;
    ggml_tensor * dt_u = nullptr;
    ggml_tensor * dt_d = nullptr;
    const bool devtable = pipe_local_experts::devtable_knob() &&
                          (n_tok <= pipe_local_experts::devtable_max_tokens() ||
                           expert_dispatch->decode_gate_active(il, slot)) &&
                          local->devtable(il, &dt_g, &dt_u, &dt_d);
    // Same condition as before, with the terms named. decode_gate_active is a const lookup, so evaluating it first is safe.
    const bool gate_active  = expert_dispatch->decode_gate_active(il, slot);

    // A=fp8 is exact only on devtable nodes without a decode gate (no ring: the ring path orders page-ins on x).
    // The op's own activation rule must pick fp8, and S must be above the small-route cut-off (1024, the op's
    // kRouteSmallSlots), so the packed x never reaches the bf16 or fused path.
    bool fp8_a = false;
    if (codec_a_req == link_codec::fp8 && codec_x_ok) {
        const int64_t S      = n_tok * n_used;
        const int64_t n_as   = mask->ne[0];
        const int     act    = link_codec_act_mode();
        const bool    bf16_act = act == 2 || (act != 1 && S <= 10 * n_as);
        fp8_a = devtable && !gate_active && !bf16_act && S > 1024 &&
                cl.rot_kind_gu == GGML_ML8_ROTATION_KIND_KRONECKER_ORTH_SYLVESTER;
    }
    // A=bf16: x is cast to bf16 on the spine and the bf16 tensor crosses. The op reads bf16 x directly (both the bf16
    // and the fp8 activation paths). codec_x_ok implies codec_pre, so n_tok >= WP_LINK_CODEC_MIN_TOKENS holds here.
    const bool       bf16_a   = codec_a_req == link_codec::bf16 && codec_x_ok;
    const link_codec codec_a  = fp8_a ? link_codec::fp8 : (bf16_a ? link_codec::bf16 : link_codec::f32);

    static std::atomic<bool> warned_a{false};
    static std::atomic<bool> warned_b{false};
    if (codec_pre && codec_a != codec_a_req && !warned_a.exchange(true)) {
        LLAMA_LOG_WARN("WP_LINK_CODEC_A=%s not applied to this node (fp8: needs a devtable prefill node with KRON rotation, "
                       "fp8 activations and n_tok*top_k > 1024; bf16: needs a second GPU and f32 contiguous x): using f32\n",
                       codec_a_req == link_codec::fp8 ? "fp8" : "bf16");
    }
    if (codec_pre && codec_b != codec_b_req && !warned_b.exchange(true)) {
        LLAMA_LOG_WARN("WP_LINK_CODEC_B=bf16 not applied (needs a second GPU and f32 contiguous x): using f32\n");
    }

    // Input x. A=f32 (default): a fresh copy of x, pinned after the issue op (same pattern as shexp_after_issue), so the
    // page-ins prepare() enqueued for this chunk are issued before the node runs.
    // A=fp8: x is rotated and quantised on the spine (ML8_WIRE_PACK fp8 mode) and the packed carrier crosses.
    // A=bf16: x is cast to bf16 on the spine and the bf16 tensor crosses. Both gate on x, pinned to the spine.
    ggml_tensor * x_in = nullptr;
    ggml_tensor * rw2  = nullptr;
    if (codec_a == link_codec::fp8 || codec_a == link_codec::bf16) {
        // Ordering gate on x (as the f32 arm), on the spine. The spine-side codec reads the gated copy.
        ggml_tensor * x_cp = ggml_scale(ctx0, x, 1.0f);
        ggml_backend_sched_set_tensor_backend(sched, x_cp, spine_be);
        ggml_tensor * x_g = expert_dispatch->after_issue(ctx0, x_cp, il, row_group_idx);
        ggml_backend_sched_set_tensor_backend(sched, x_g, spine_be);
        if (codec_a == link_codec::fp8) {
            ggml_tensor * h_a_sp = local->h_a_gu_spine(il, spine_be);
            GGML_ASSERT(h_a_sp != nullptr);
            x_in = ggml_fp8_wire_pack(ctx0, x_g, h_a_sp, cl.rot_kind_gu);
        } else {
            x_in = ggml_cast(ctx0, x_g, GGML_TYPE_BF16);
        }
        ggml_backend_sched_set_tensor_backend(sched, x_in, spine_be);
        rw2 = ggml_reshape_2d(ctx0, weights, n_used, n_tok);
    } else {
        ggml_tensor * x_cp = ggml_scale(ctx0, x, 1.0f);
        ggml_backend_sched_set_tensor_backend(sched, x_cp, local_backend);
        x_in = expert_dispatch->after_issue(ctx0, x_cp, il, row_group_idx);
        ggml_backend_sched_set_tensor_backend(sched, x_in, local_backend);
        x_in = ggml_reshape_2d(ctx0, x_in, n_embd, n_tok);
        rw2 = ggml_reshape_2d(ctx0, weights, n_used, n_tok);
    }
    // The spine's top-k ids are an argsort view (row stride n_expert), but the op needs dense [top_k, T] I32.
    // A=fp8/bf16: the contiguous copy runs on the spine (batched P2P path, no host-staged copy).
    ggml_tensor * ids_in = ggml_cont(ctx0, selected);
    ggml_backend_sched_set_tensor_backend(sched, ids_in, codec_a != link_codec::f32 ? spine_be : local_backend);

    // Ring mode (WP_LOCAL_EXPERT_RING, prefill): the pager's copy stream fills this layer's ring slot. The GATE
    // spins on the device until that copy is done and passes the ids through, so the masked node reads the ring
    // without any host wait. The SIGNAL after the node releases the slot for the pager. Default: no ring.
    // Ring mode also switches the arena and the offset tables to the static ring tensors; decode-sized nodes keep
    // the pool arena and the per-chunk tables written by prepare().
    // Last consumer of the layer in this graph: the last chunk, and with row groups the last lane (lane G-1). Only
    // the last consumer's SIGNAL advances gen_done; every arm's GATE reads it (expect = gen_done + 1 at run time).
    const bool ring_last = last_chunk && (row_group_idx < 0 || row_group_idx == row_group_count - 1);
    const pipe_local_experts::ring_bind ring =
        devtable ? pipe_local_experts::ring_bind{} : local->ring_arm(il, n_tok, ring_last, expert_dispatch->ring_granted());
    ggml_tensor * arena_in = local->arena(il);
    ggml_tensor * off_g_in = devtable ? dt_g : local->off_gate(il, slot);
    ggml_tensor * off_u_in = devtable ? dt_u : local->off_up(il, slot);
    ggml_tensor * off_d_in = devtable ? dt_d : local->off_down(il, slot);
    if (ring.flag != nullptr) {
        ids_in = ggml_wp_flag_gate(ctx0, ids_in, ring.flag, ring.gen_done, ring.timeout_ms, ring.fail);
        ggml_backend_sched_set_tensor_backend(sched, ids_in, local_backend);
        arena_in = ring.arena;
        off_g_in = ring.off_gate;
        off_u_in = ring.off_up;
        off_d_in = ring.off_down;
    }
    // WP_ASYNC_ISSUE_DECODE: this (layer, slot) was built as a decode publish (dispatcher, build time). Its ids wait on the
    // device gate that prepare_signal() writes on the compute stream; the SIGNAL after the node advances gen_done. The
    // pool arena and the slot's offset tables are used, as without the gate.
    pipe_local_experts::decode_gate dgate{};
    const bool gate_pre     = !devtable && ring.flag == nullptr && gate_active;
    // decode_gate_bind runs only when gate_pre holds (diagnostic prints gate_bind=0 when it did not run).
    const bool gate_bind    = gate_pre && local->decode_gate_bind(il, slot, dgate);
    const bool decode_gated = gate_bind;
    // WP_LOCAL_SKIP_WAIT_ADD async: the device-table path has no decode gate; its prepare is a no-op for a decode publish
    // (provider devtable_prepare_noop mirrors prepare()'s early return). complete_moe_dispatch accepts this bit too.
    const bool devtable_noop = devtable && ring.flag == nullptr && !gate_bind &&
                               local->devtable_prepare_noop(il, n_tok, gate_active);
    if (local_skip_diag_on() && g_local_skip_diag_build.fetch_add(1) < 200) {
        std::fprintf(stderr, "WP_LOCAL_SKIP_DIAG build il=%d group=%d devtable=%d ring=%d gate_active=%d gate_pre=%d "
                     "gate_bind=%d decode_gated=%d devtable_noop=%d\n", il, group, (int) devtable,
                     (int) (ring.flag != nullptr), (int) gate_active, (int) gate_pre, (int) gate_bind,
                     (int) decode_gated, (int) devtable_noop);
    }
    if (decode_gated && !dgate.internal_gate) {
        ids_in = ggml_wp_flag_gate(ctx0, ids_in, dgate.flag, dgate.gen_done, dgate.timeout_ms, dgate.fail);
        ggml_backend_sched_set_tensor_backend(sched, ids_in, local_backend);
    }
    // WP_LOCAL_SKIP_WAIT_ADD async: complete_moe_dispatch skips the wait only for a gated local node (dispatcher side).
    expert_dispatch->note_local_gated(il, group, decode_gated);
    expert_dispatch->note_local_devtable(il, group, devtable_noop);

    ggml_tensor * h_a_gu = local->h_a_gu(il);
    ggml_tensor * h_a_dn = local->h_a_dn(il);
    // A null h_a makes the op skip the rotation silently, so a Kronecker role must have its factor.
    GGML_ASSERT((cl.rot_kind_gu != GGML_ML8_ROTATION_KIND_KRONECKER_ORTH_SYLVESTER || h_a_gu != nullptr) &&
                (cl.rot_kind_dn != GGML_ML8_ROTATION_KIND_KRONECKER_ORTH_SYLVESTER || h_a_dn != nullptr));

    ggml_tensor * fy = ggml_ml8_moe_ffn_masked(ctx0, x_in, ids_in, rw2,
            arena_in, off_g_in, off_u_in, off_d_in,
            mask, h_a_gu, h_a_dn,
            (int) n_embd, cl.n_ff, (int) mask->ne[0], (int) n_used, swiglu_clamp,
            cl.rot_a_gu, cl.rot_b_gu, cl.rot_a_dn, cl.rot_b_dn);
    // WP_LOCAL_EXPERT_ACT_MODE: unset -> leave the op default (act_mode 0 = auto). "1" forces fp8
    // activations, "2" forces bf16 (op_params[12], same index the CUDA op reads).
    {
        static const int32_t s_act_mode_override = []() {
            const char * e = std::getenv("WP_LOCAL_EXPERT_ACT_MODE");
            if (e == nullptr || e[0] == '\0') {
                return -1;
            }
            if (e[0] == '1' && e[1] == '\0') {
                LLAMA_LOG_INFO("local experts: act_mode override=%d\n", 1);
                return 1;
            }
            if (e[0] == '2' && e[1] == '\0') {
                LLAMA_LOG_INFO("local experts: act_mode override=%d\n", 2);
                return 2;
            }
            LLAMA_LOG_WARN("WP_LOCAL_EXPERT_ACT_MODE=%s not recognized (expected 1 or 2), ignoring\n", e);
            return -1;
        }();
        if (s_act_mode_override >= 0) {
            ggml_ml8_moe_ffn_set_act_mode(fy, s_act_mode_override);
        }
    }
    // Rotation kind as the worker's moe_v1 node: the op only selects kind 1 (h_a set) or none by default.
    if (cl.rot_kind_gu == GGML_ML8_ROTATION_KIND_BLOCK_HADAMARD) {
        fy->op_params[10] = GGML_ML8_ROTATION_KIND_BLOCK_HADAMARD;
    }
    if (cl.rot_kind_dn == GGML_ML8_ROTATION_KIND_BLOCK_HADAMARD) {
        fy->op_params[11] = GGML_ML8_ROTATION_KIND_BLOCK_HADAMARD;
    }
    // WP_LOCAL_PHASED: tag the node with its (layer, slot) key. The CUDA op then takes the page-in waits the prepare
    // armed for that key mid-op (resident experts first). No armed entry: the op runs exactly as untagged.
    if (pipe_local_experts::phased_knob() && !devtable) {
        fy->op_params[14] = pipe_local_experts::phase_key(il, slot);
        // WP_LOCAL_PHASED_RESIDENT: no GATE op above; the node waits on the bound gate words itself.
        fy->op_params[15] = (decode_gated && dgate.internal_gate) ? 1 : 0;
    }
    ggml_backend_sched_set_tensor_backend(sched, fy, local_backend);
    cb(fy, "ffn_moe_local_ml8", il);
    // WP_LOCAL_PHASED_FORK=1 (with WP_LOCAL_PHASED=1): the node's late pass runs on a side stream; everything that reads
    // fy (the SIGNAL and the cast) is placed where the partial is consumed (complete_moe_dispatch, i.e. the lane's POST),
    // so the other lanes' work in between is not queued behind the late wait. fy itself is expanded here.
    static const bool fork_defer = [] {
        const char * e = std::getenv("WP_LOCAL_PHASED_FORK");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    const bool defer = fork_defer && pipe_local_experts::phased_knob() && !devtable && moe_dispatch_split_shexp;
    const int64_t defer_key = (int64_t) il * k_local_partial_stride + (row_group_idx + 1);
    if (defer) {
        ggml_build_forward_expand(gf, fy);
    }
    if (ring.flag != nullptr) {
        // Consumer done with the ring slot once fy has run on this stream. Dead end, so it is forward-expanded.
        ggml_tensor * sig = ggml_wp_flag_signal(ctx0, fy, ring.consumed, ring_last ? ring.gen_done : nullptr);
        ggml_backend_sched_set_tensor_backend(sched, sig, local_backend);
        if (defer) {
            local_expert_deferred.emplace_back(defer_key, sig);
        } else {
            ggml_build_forward_expand(gf, sig);
        }
    } else if (decode_gated) {
        ggml_tensor * sig = ggml_wp_flag_signal(ctx0, fy, dgate.consumed, dgate.gen_done);
        ggml_backend_sched_set_tensor_backend(sched, sig, local_backend);
        if (defer) {
            local_expert_deferred.emplace_back(defer_key, sig);
        } else {
            ggml_build_forward_expand(gf, sig);
        }
    }
    // WP_LINK_CODEC_B=bf16: fy (bf16, the op's own output) crosses as-is and the f32 cast runs on the spine.
    ggml_tensor * out = ggml_cast(ctx0, fy, GGML_TYPE_F32);
    ggml_backend_sched_set_tensor_backend(sched, out, codec_b == link_codec::bf16 ? spine_be : local_backend);
    cb(out, "ffn_moe_local", il);
    if (!defer) {
        ggml_build_forward_expand(gf, out);
    }
    return out;
}

ggml_tensor * llm_graph_context::complete_moe_dispatch(ggml_tensor * moe_or_issued,
                                                       ggml_tensor * shexp,
                                                       int           il) {
    if (moe_dispatch_split_shexp && expert_dispatch != nullptr && il >= 0) {
        // WP_LOCAL_EXPERT_OWNER: fold the local partial into the same sum as the remote wait. It is added to the
        // already-gated shared expert, so the shared-expert gate does not scale it.
        const int64_t local_key = (int64_t) il * k_local_partial_stride + (row_group_idx + 1);
        bool local_added = false;
        for (auto it = local_expert_partials.begin(); it != local_expert_partials.end(); ++it) {
            if (it->first == local_key) {
                shexp = ggml_add(ctx0, shexp, it->second);
                cb(shexp, "ffn_shexp_local", il);
                local_expert_partials.erase(it);
                local_added = true;
                break;
            }
        }
        // WP_LOCAL_PHASED_FORK: the deferred SIGNALs of this layer/lane go right after the partial's consumer.
        if (!local_expert_deferred.empty()) {
            ggml_build_forward_expand(gf, shexp);
            for (auto it = local_expert_deferred.begin(); it != local_expert_deferred.end();) {
                if (it->first == local_key) {
                    ggml_build_forward_expand(gf, it->second);
                    it = local_expert_deferred.erase(it);
                } else {
                    ++it;
                }
            }
        }
        // WP_LOCAL_SKIP_WAIT_ADD (local-only, see local_skip_wait_active): there is no remote partial, so the sum is the
        // shexp with the local partial already added above. No wait node, no wait-add, no zero add. Only when the local
        // partial was found; otherwise the legacy path below runs.
        if (local_added && expert_dispatch->local_skip_wait_active(shexp->ne[1])) {
            expert_dispatch->note_wait_expanded(ctx0, il, row_group_idx);
            return shexp;
        }
        // WP_WAIT_ZEROCOPY / WP_WAIT_GPU_FLAG (default off -> mode 0 -> unchanged
        // path below). GGML_OP_WAIT_ADD computes shexp + partial in ONE fp32 add,
        // the same arithmetic and operand order as the ggml_add(shexp, wait) below.
        // Called first on every path (creates the wait slot), also when the async skip below is taken.
        const int wait_mode = expert_dispatch->wait_add_mode(shexp, il, row_group_idx);
        // WP_LOCAL_SKIP_WAIT_ADD async (mode 2 = device-gated publish): no wait node, no wait-add, no zero add. The
        // poller publishes this epoch without the zero fill (skip_wait). Only for a gated local partial that was added;
        // prefill, ring-gated and chunked nodes keep the wait.
        const bool async_skip = local_added && wait_mode == 2 && expert_dispatch->local_async_skip_ok(il, row_group_idx);
        if (local_skip_diag_on() && g_local_skip_diag_eval.fetch_add(1) < 200) {
            char terms[256];
            expert_dispatch->local_async_skip_diag(il, row_group_idx, terms, sizeof(terms));
            std::fprintf(stderr, "WP_LOCAL_SKIP_DIAG eval il=%d group=%d local_added=%d wait_mode=%d async_skip=%d %s\n",
                         il, row_group_idx, (int) local_added, wait_mode, (int) async_skip, terms);
        }
        if (async_skip) {
            expert_dispatch->note_skip_wait_built(il, row_group_idx);
            expert_dispatch->note_wait_expanded(ctx0, il, row_group_idx);
            return shexp;
        }
        if (wait_mode != 0) {
            ggml_tensor * wait = nullptr;
            if (wait_mode == 1) {
                // Host still blocks and folds, but into the pinned slot; the GPU op
                // only keeps an ordering edge to this node (never copied).
                wait = expert_dispatch->build_wait(ctx0, il, row_group_idx);
                ggml_backend_sched_set_tensor_backend(sched, wait, backend_cpu);
                cb(wait, "ffn_moe_out", il);
                expert_dispatch->mark_wait_tensor(wait, il, row_group_idx);
            }
            ggml_tensor * joined = expert_dispatch->build_wait_add(ctx0, shexp, wait, il, row_group_idx);
            expert_dispatch->note_wait_expanded(ctx0, il, row_group_idx);
            cb(joined, "ffn_out", il);
            return joined;
        }
        // shexp FFN is already pinned to issue via shexp_after_issue on its
        // input. Do NOT after_issue the shexp *output* — that made the GPU
        // FFN a split that finished before wait, so skip-sync only overlapped
        // a 1-element acc with recv.
        moe_or_issued = expert_dispatch->build_wait(ctx0, il, row_group_idx);
        ggml_backend_sched_set_tensor_backend(sched, moe_or_issued, backend_cpu);
        cb(moe_or_issued, "ffn_moe_out", il);
        expert_dispatch->mark_wait_tensor(moe_or_issued, il, row_group_idx);
        expert_dispatch->note_wait_expanded(ctx0, il, row_group_idx);
    }
    // shexp first so expand visits the GPU FFN split before CPU wait. The
    // scheduler leaves MAP_CUSTOM2 wait splits unsynced against the previous
    // GPU, so shexp stays in flight during recv.
    ggml_tensor * out = ggml_add(ctx0, shexp, moe_or_issued);
    cb(out, "ffn_out", il);
    return out;
}



ggml_tensor * llm_graph_context::build_cvec(
         ggml_tensor * cur,
                 int   il) const {
    return cvec->apply_to(ctx0, cur, il);
}

ggml_tensor * llm_graph_context::build_hadamard_input(
          ggml_tensor * w,
          ggml_tensor * cur) const {
    if (!hdmd) {
        return cur;
    }
    const auto it = hdmd->rot.find(w);
    if (it == hdmd->rot.end()) {
        return cur;
    }
    const auto & t = it->second;
    if (ggml_tensor * x = res->get_hdmd_input(cur, t.rot)) {
        return x;
    }
    ggml_tensor * x = cur;
    if (t.perm_rep > 1) {
        // tiled [hd, nk, rep] -> grouped [hd, rep, nk] feature order
        x = ggml_is_contiguous(x) ? x : ggml_cont(ctx0, x);
        const int64_t ne1 = x->ne[1], ne2 = x->ne[2], ne3 = x->ne[3];
        x = ggml_reshape_4d(ctx0, x, t.perm_hd, t.perm_nk, t.perm_rep, ne1*ne2*ne3);
        x = ggml_cont(ctx0, ggml_permute(ctx0, x, 0, 2, 1, 3));
        x = ggml_reshape_4d(ctx0, x, t.perm_hd*t.perm_nk*t.perm_rep, ne1, ne2, ne3);
    }
    if (t.signs) {
        x = ggml_mul(ctx0, x, t.signs);
    }
    x = llama_mul_mat_hadamard(ctx0, x, t.rot);
    res->set_hdmd_input(cur, t.rot, x);
    return x;
}

static ggml_tensor * build_rope_impl(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * pos, const llama_hparams & hparams, const llama_rope_params & rp) {
    if (rp.n_rot == 0) {
        return cur;
    }

    if (rp.type & GGML_ROPE_TYPE_MROPE) {
        int sections[GGML_MROPE_SECTIONS];
        std::copy(hparams.rope_sections.begin(), hparams.rope_sections.end(), sections);

        return ggml_rope_multi(ctx, cur, pos, rp.factors,
                rp.n_rot, sections, rp.type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
                rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    }

    return ggml_rope_ext(ctx, cur, pos, rp.factors,
            rp.n_rot, rp.type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
            rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
}

ggml_tensor * llm_graph_context::build_rope(ggml_tensor * cur, ggml_tensor * pos, int il) const {
    return build_rope_impl(ctx0, cur, pos, hparams, model.get_rope_params(cparams, il));
}

ggml_tensor * llm_graph_context::build_rope_indexer(ggml_tensor * cur, ggml_tensor * pos, int il) const {
    const llama_rope_params rp = model.get_rope_params_indexer(cparams, il);

    ggml_tensor * res = build_rope_impl(ctx0, cur, pos, hparams, rp);

    return rp.n_rot > 0 && rp.n_offs > 0 ? ggml_rope_set_offset(res, rp.n_offs) : res;
}

ggml_tensor * llm_graph_context::get_weight_scale(const ggml_tensor * w) const {
    ggml_tensor * s = w_scales ? w_scales->get(w) : nullptr;
    // weights shared from the target model
    if (s == nullptr && cparams.ctx_other) {
        s = llama_get_model(cparams.ctx_other)->w_scales.get(w);
    }
    return s;
}

ggml_tensor * llm_graph_context::get_input_scale(const ggml_tensor * w) const {
    ggml_tensor * s = w_scales ? w_scales->get_input(w) : nullptr;
    // weights shared from the target model
    if (s == nullptr && cparams.ctx_other) {
        s = llama_get_model(cparams.ctx_other)->w_scales.get_input(w);
    }
    return s;
}

ggml_tensor * llm_graph_context::build_lora_mm(
          ggml_tensor * w,
          ggml_tensor * cur,
          ggml_tensor * w_s,
          enum ggml_type out_type,
          ggml_tensor * gate) const {
    const bool hdmd_w = hdmd && hdmd->rot.count(w) > 0;
    if (gate && (!ml8_reg || !loras->empty() || hdmd_w)) {
        // no in-kernel gate available (plain mul_mat, or LoRA needs the gated activation too)
        // a Hadamard-folded weight also needs the gate applied in the primal basis, before the transform
        ggml_tensor * g = ggml_cont_2d(ctx0, gate, cur->ne[0], ggml_nelements(gate) / cur->ne[0]);
        cur  = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, g));
        gate = nullptr;
    }
    // a Hadamard-folded weight reads the transformed input; a LoRA delta lives in the primal basis and reads `cur`
    ggml_tensor * cur_mm = build_hadamard_input(w, cur);
    // out_type (LLAMA_ACT_BF16): see this function's declaration in llama-graph.h; bf16 out_type is only
    // reachable through the ml8 registry, so assert directly at this call boundary for a clearer message.
    GGML_ASSERT((ml8_reg || out_type == GGML_TYPE_F32) &&
        "build_lora_mm: bf16 out_type requires an ml8 registry (ML8_4/FP8_B128/ML8_FP8 weight)");
    ggml_tensor * res;
    ggml_tensor * w_s_post = nullptr;
    if (ml8_reg) {
        // Route the base matmul through the ml8 helper when a registry is present. For non-ml8 weights and
        // registry misses build_ml8_or_mul_mat is a pass-through to ggml_mul_mat(ctx0, w, cur), so the weight
        // scale is applied after it as an output-channel multiply, exactly as before the automatic .scale
        // mechanism (AWQ acts input-side, the scale output-side). The fused ggml_mul_mat_ext path below is
        // only taken without a registry.
        res = build_ml8_or_mul_mat(ctx0, *ml8_reg, w, cur_mm, &ml8_fp8b128_qrot_memo, out_type, gate);
        w_s_post = w_s ? w_s : get_weight_scale(w);
    } else if (w_s) {
        // explicit (fork) scale wins over the automatic one: plain matmul, scale applied after it
        res = ggml_mul_mat(ctx0, w, cur_mm);
        w_s_post = w_s;
    } else {
        res = ggml_mul_mat_ext(ctx0, w, cur_mm, get_weight_scale(w), get_input_scale(w));
    }

    if (w->type == GGML_TYPE_NVFP4) {
        ggml_prec_set_acc(res, GGML_PREC_BF16);
    }

    prec_policy.apply(res, w);

    if (w_s_post) {
        res = ggml_mul(ctx0, res, w_s_post);
    }

    for (const auto & lora : *loras) {
        llama_adapter_lora_weight * lw = lora.first->get_weight(w);
        if (lw == nullptr) {
            continue;
        }

        const float adapter_scale = lora.second;
        const float scale = lw->get_scale(lora.first->alpha, adapter_scale);

        ggml_tensor * ab_cur = ggml_mul_mat(
                ctx0, lw->b,
                ggml_mul_mat(ctx0, lw->a, cur)
                );

        ab_cur = ggml_scale(ctx0, ab_cur, scale);
        res = ggml_add(ctx0, res, ab_cur);
    }

    return res;
}

llm_graph_amax_src1 llm_graph_context::build_amax_src1_f16(
          ggml_tensor * cur) const {
    llm_graph_amax_src1 result = {
        /*.res     =*/ cur,
        /*.scale_s =*/ nullptr,
    };

    const int64_t n_embd = cur->ne[0];

    // amax = max|cur| along the rows for each [expert, token] -> [1, n_expert, n_tokens]
    ggml_tensor * ab = ggml_abs(ctx0, cur);
    ggml_tensor * amax = ggml_pool_1d(ctx0, ab, GGML_OP_POOL_MAX, n_embd, n_embd, 0);

    // ref: https://github.com/ggml-org/llama.cpp/pull/26223
    constexpr float k_log2_e = 1.4426950408889634f; // 1 / ln(2)
    constexpr float k_ln_2   = 0.6931471805599453f;

    ggml_tensor * e;
    // note: this can technically be:
    // e = ggml_scale(ctx0, amax, 1.0f/32768.0f);
    // but we leave x32 headroom for the F16 sums of 32 values in Q8 activation blocks
    e = ggml_scale(ctx0, amax, 1.0f/1024.0f);
    e = ggml_log  (ctx0, e);
    e = ggml_scale(ctx0, e, k_log2_e);
    e = ggml_ceil (ctx0, e);
    e = ggml_clamp(ctx0, e, 0.0f, 127.0f);
    e = ggml_scale(ctx0, e, k_ln_2);
    e = ggml_exp  (ctx0, e);

    result = {
        /*.res     =*/ ggml_div(ctx0, cur, e),
        /*.scale_s =*/ e,
    };

    return result;
}

ggml_tensor * llm_graph_context::build_lora_mm_id(
          ggml_tensor * w,   // ggml_tensor * as
          ggml_tensor * cur, // ggml_tensor * b
          ggml_tensor * ids,
          ggml_tensor * slots,
                 bool   cached) const {
    ggml_tensor * w_s = get_weight_scale(w);
    ggml_tensor * x_s = get_input_scale(w);
    // as in build_lora_mm: the folded weight reads the transformed input, the LoRA delta reads `cur`
    ggml_tensor * cur_mm = build_hadamard_input(w, cur);
    // the experts in the MoE cache are selected by their slots
    ggml_tensor * res = slots == nullptr ?
        ggml_mul_mat_id_ext(ctx0, w, cur_mm, ids, w_s, x_s) :
        ggml_mul_mat_id_ext(ctx0, cached ? moe_cache->get_experts(w) : w, cur_mm, slots,
            w_s ? (cached ? moe_cache->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT) : w_s) : nullptr,
            x_s ? (cached ? moe_cache->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT)  : x_s) : nullptr);

    if (w->type == GGML_TYPE_NVFP4) {
        ggml_prec_set_acc(res, GGML_PREC_BF16);
    }

    // after the NVFP4 default, so that the policy can request a higher precision
    prec_policy.apply(res, w);

    for (const auto & lora : *loras) {
        llama_adapter_lora_weight * lw = lora.first->get_weight(w);
        if (lw == nullptr) {
            continue;
        }

        const float alpha = lora.first->alpha;
        const float rank  = (float) lw->b->ne[0];
        const float scale = alpha ? lora.second * alpha / rank : lora.second;

        ggml_tensor * ab_cur = ggml_mul_mat_id(
                ctx0, lw->b,
                ggml_mul_mat_id(ctx0, lw->a, cur, ids),
                ids
                );

        ab_cur = ggml_scale(ctx0, ab_cur, scale);
        res = ggml_add(ctx0, res, ab_cur);
    }

    return res;
}

ggml_tensor * llm_graph_context::build_norm(
         ggml_tensor * cur,
         ggml_tensor * mw,
         ggml_tensor * mb,
       llm_norm_type   type,
                 int   il) const {
    switch (type) {
        case LLM_NORM:       cur = ggml_norm    (ctx0, cur, hparams.f_norm_eps);     break;
        case LLM_NORM_RMS:   cur = ggml_rms_norm(ctx0, cur, hparams.f_norm_rms_eps); break;
        case LLM_NORM_GROUP:
            {
                cur = ggml_reshape_3d(ctx0, cur, cur->ne[0], 1, cur->ne[1]);
                cur = ggml_group_norm(ctx0, cur, hparams.n_norm_groups, hparams.f_norm_group_eps);
                cur = ggml_reshape_2d(ctx0, cur, cur->ne[0],    cur->ne[2]);
            } break;
    }

    if (mw || mb) {
        cb(cur, "norm", il);
    }

    if (mw) {
        cur = ggml_mul(ctx0, cur, mw);
        if (mb) {
            cb(cur, "norm_w", il);
        }
    }

    if (mb) {
        cur = ggml_add(ctx0, cur, mb);
    }

    return cur;
}


llm_graph_qkv llm_graph_context::build_qkv(
        const llama_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_embd_head,
                  int64_t   n_head,
                  int64_t   n_head_kv,
                      int   il) const {
    return build_qkv(layer, cur,
            n_embd_head, n_head,
            n_embd_head, n_head_kv,
            n_embd_head, n_head_kv,
            il);
}

llm_graph_qkv llm_graph_context::build_qkv(
        const llama_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_embd_head_q,
                  int64_t   n_head_q,
                  int64_t   n_embd_head_k,
                  int64_t   n_head_k,
                  int64_t   n_embd_head_v,
                  int64_t   n_head_v,
                      int   il,
                     bool   reshape) const {
    const int64_t n_embd_q = n_embd_head_q * n_head_q;
    const int64_t n_embd_k = n_embd_head_k * n_head_k;

    ggml_tensor * Qcur, * Kcur, * Vcur;

    if (layer.wqkv) {
        // fused QKV path
        ggml_tensor * qkv = build_lora_mm(layer.wqkv, cur);
        cb(qkv, "wqkv", il);
        if (layer.wqkv_b) {
            qkv = ggml_add(ctx0, qkv, layer.wqkv_b);
            cb(qkv, "wqkv_b", il);
        } else if (layer.wq_b && layer.wk_b && layer.wv_b) {
            // Fused weights may coexist with separate Q/K/V biases in legacy or custom GGUFs.
            ggml_tensor * qkv_b = ggml_concat(ctx0, ggml_concat(ctx0, layer.wq_b, layer.wk_b, 0), layer.wv_b, 0);
            qkv = ggml_add(ctx0, qkv, qkv_b);
            cb(qkv, "wqkv_b", il);
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            qkv = ggml_clamp(ctx0, qkv, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(qkv, "wqkv_clamped", il);
        }
        if (reshape) {
            Qcur = ggml_view_3d(ctx0, qkv, n_embd_head_q, n_head_q, n_tokens,
                ggml_row_size(qkv->type, n_embd_head_q), qkv->nb[1], 0);
            Kcur = ggml_view_3d(ctx0, qkv, n_embd_head_k, n_head_k, n_tokens,
                ggml_row_size(qkv->type, n_embd_head_k), qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q));
            Vcur = ggml_view_3d(ctx0, qkv, n_embd_head_v, n_head_v, n_tokens,
                ggml_row_size(qkv->type, n_embd_head_v), qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q + n_embd_k));
        } else {
            Qcur = ggml_view_2d(ctx0, qkv, n_embd_q, n_tokens, qkv->nb[1], 0);
            Kcur = ggml_view_2d(ctx0, qkv, n_embd_k, n_tokens, qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q));
            Vcur = ggml_view_2d(ctx0, qkv, n_embd_head_v * n_head_v, n_tokens, qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q + n_embd_k));
        }
        if (!reshape) {
            Qcur = ggml_cont(ctx0, Qcur);
            Kcur = ggml_cont(ctx0, Kcur);
            Vcur = ggml_cont(ctx0, Vcur);
        }
    } else {
        // separate Q/K/V path
        Qcur = build_lora_mm(layer.wq, cur);
        if (reshape) {
            cb(Qcur, "Qcur", il);
        }
        if (layer.wq_b) {
            Qcur = ggml_add(ctx0, Qcur, layer.wq_b);
            if (reshape) {
                cb(Qcur, "Qcur", il);
            }
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            Qcur = ggml_clamp(ctx0, Qcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Qcur, "Qcur_clamped", il);
        }
        Kcur = build_lora_mm(layer.wk, cur);
        if (reshape) {
            cb(Kcur, "Kcur", il);
        }
        if (layer.wk_b) {
            Kcur = ggml_add(ctx0, Kcur, layer.wk_b);
            if (reshape) {
                cb(Kcur, "Kcur", il);
            }
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            Kcur = ggml_clamp(ctx0, Kcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Kcur, "Kcur_clamped", il);
        }
        Vcur = build_lora_mm(layer.wv, cur);
        if (reshape) {
            cb(Vcur, "Vcur", il);
        }
        if (layer.wv_b) {
            Vcur = ggml_add(ctx0, Vcur, layer.wv_b);
            if (reshape) {
                cb(Vcur, "Vcur", il);
            }
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            Vcur = ggml_clamp(ctx0, Vcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Vcur, "Vcur_clamped", il);
        }
        if (reshape) {
            Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head_q, n_head_q, n_tokens);
            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head_k, n_head_k, n_tokens);
            Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head_v, n_head_v, n_tokens);
        }
    }

    if (reshape) {
        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
    }

    return { Qcur, Kcur, Vcur };
}


ggml_tensor * llm_graph_context::build_ffn(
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
                 int   il) const {
    const llm_arch arch = model.arch;

    ggml_tensor * tmp = up ? build_lora_mm(up, cur) : cur;
    cb(tmp, "ffn_up", il);

    if (up_b) {
        tmp = ggml_add(ctx0, tmp, up_b);
        cb(tmp, "ffn_up_b", il);
    }

    if (gate) {
        switch (type_gate) {
            case LLM_FFN_SEQ:
                {
                    cur = build_lora_mm(gate, tmp);
                    cb(cur, "ffn_gate", il);
                } break;
            case LLM_FFN_PAR:
                {
                    cur = build_lora_mm(gate, cur);
                    cb(cur, "ffn_gate", il);
                } break;
        }

        if (gate_b) {
            cur = ggml_add(ctx0, cur, gate_b);
            cb(cur, "ffn_gate_b", il);
        }

    } else {
        cur = tmp;
    }

    switch (type_op) {
        case LLM_FFN_SILU:
            if (gate && type_gate == LLM_FFN_PAR) {
                if (il >= 0) {
                    const float limit = hparams.swiglu_clamp_shexp[il];
                    constexpr float eps = 1e-6f;
                    if (limit > eps) {
                        if (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 || arch == LLM_ARCH_GLM5_NEXT || (arch == LLM_ARCH_DFLASH && hparams.dsv4_hc_mult > 0)) {
                            cur = ggml_swiglu_clamp(ctx0, cur, tmp, limit);
                        } else {
                            tmp = ggml_clamp(ctx0, tmp, -limit, limit);
                            cb(tmp, "ffn_up_clamped", il);
                            ggml_tensor * gate_act = ggml_silu(ctx0, cur);
                            cb(gate_act, "ffn_silu", il);
                            gate_act = ggml_clamp(ctx0, gate_act, -INFINITY, limit);
                            cb(gate_act, "ffn_silu_clamped", il);
                            cur = ggml_mul(ctx0, gate_act, tmp);
                        }
                        cb(cur, "ffn_swiglu_limited", il);
                        type_gate = LLM_FFN_SEQ;
                        break;
                    }
                }

                cur = ggml_swiglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_swiglu", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_silu(ctx0, cur);
                cb(cur, "ffn_silu", il);
            } break;
        case LLM_FFN_GELU:
            if (gate && type_gate == LLM_FFN_PAR) {
                cur = ggml_geglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_geglu", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_gelu(ctx0, cur);
                cb(cur, "ffn_gelu", il);
                if (act_scales != NULL) {
                    cur = ggml_div(ctx0, cur, act_scales);
                    cb(cur, "ffn_act", il);
                }
            } break;
        case LLM_FFN_GELU_ERF:
            if (gate && type_gate == LLM_FFN_PAR) {
                cur = ggml_geglu_erf_split(ctx0, cur, tmp);
                cb(cur, "ffn_geglu_erf", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_gelu_erf(ctx0, cur);
                cb(cur, "ffn_gelu_erf", il);
                if (act_scales != NULL) {
                    cur = ggml_div(ctx0, cur, act_scales);
                    cb(cur, "ffn_act", il);
                }
            } break;
        case LLM_FFN_RELU:
            if (gate && type_gate == LLM_FFN_PAR) {
                cur = ggml_reglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_reglu", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_relu(ctx0, cur);
                cb(cur, "ffn_relu", il);
            } break;
        case LLM_FFN_RELU_SQR:
            {
                cur = ggml_relu(ctx0, cur);
                cb(cur, "ffn_relu", il);

                cur = ggml_sqr(ctx0, cur);
                cb(cur, "ffn_sqr(relu)", il);
            } break;
        case LLM_FFN_SWIGLU:
            {
                cur = ggml_swiglu(ctx0, cur);
                cb(cur, "ffn_swiglu", il);
            } break;
        case LLM_FFN_SWIGLU_OAI_MOE:
            if (gate && type_gate == LLM_FFN_PAR) {
                // same alpha/limit constants as gpt-oss
                const float alpha = 1.702f;
                const float limit = 7.0f;
                cur = ggml_swiglu_oai(ctx0, cur, tmp, alpha, limit);
                cb(cur, "ffn_swiglu_oai", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                GGML_ABORT("LLM_FFN_SWIGLU_OAI_MOE requires a parallel gate");
            } break;
        case LLM_FFN_GEGLU:
            {
                cur = ggml_geglu(ctx0, cur);
                cb(cur, "ffn_geglu", il);
            } break;
        case LLM_FFN_GEGLU_ERF:
            {
                cur = ggml_geglu_erf(ctx0, cur);
                cb(cur, "ffn_geglu_erf", il);
            } break;
        case LLM_FFN_REGLU:
            {
                cur = ggml_reglu(ctx0, cur);
                cb(cur, "ffn_reglu", il);
            } break;
        case LLM_FFN_SITU:
            GGML_ABORT("not yet supported");
        default:
            GGML_ABORT("fatal error");
    }

    if (gate && type_gate == LLM_FFN_PAR) {
        cur = ggml_mul(ctx0, cur, tmp);
        cb(cur, "ffn_gate_par", il);
    }

    if (down) {
        cur = build_lora_mm(down, cur);
    }

    if (down_b) {
        cb(cur, "ffn_down", il);
    }

    if (down_b) {
        cur = ggml_add(ctx0, cur, down_b);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_moe_ffn(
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
         ggml_tensor * probs_in,
         ggml_tensor * gate_up_exps,
         ggml_tensor * selected_experts_in,
         ggml_tensor * post_exp_norm,
               float   post_exp_norm_eps,
        llm_moe_shexp_fuse * shf) const {
    return build_moe_ffn(
        cur,
        gate_inp,  /* gate_inp_b  */ nullptr,
        up_exps,   /* up_exps_b   */ nullptr,
        gate_exps, /* gate_exps_b */ nullptr,
        down_exps, /* down_exps_b */ nullptr,
        exp_probs_b,
        n_expert,
        n_expert_used,
        type_op,
        norm_w,
        w_scale,
        gating_op,
        il,
        probs_in,
        gate_up_exps,
        /* gate_up_exps_b */ nullptr,
        selected_experts_in,
        post_exp_norm,
        post_exp_norm_eps,
        shf
    );
}

ggml_tensor * llm_graph_context::build_moe_ffn(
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
         ggml_tensor * probs_in,
         ggml_tensor * gate_up_exps,
         ggml_tensor * gate_up_exps_b,
         ggml_tensor * selected_experts_in,
         ggml_tensor * post_exp_norm,
               float   post_exp_norm_eps,
        llm_moe_shexp_fuse * shf) const {
    const llm_arch arch = model.arch;
    const int64_t n_embd   = cur->ne[0];
    const int64_t n_tokens = cur->ne[1];
    const bool weight_before_ffn = arch == LLM_ARCH_LLAMA4; // for llama4, we apply the sigmoid-ed weights before the FFN

    ggml_tensor * logits = nullptr;

    if (probs_in == nullptr) {
        logits = build_lora_mm(gate_inp, cur); // [n_expert, n_tokens]
        cb(logits, "ffn_moe_logits", il);
    } else {
        logits = probs_in;
    }

    if (gate_inp_b) {
        logits = ggml_add(ctx0, logits, gate_inp_b);
        cb(logits, "ffn_moe_logits_biased", il);
    }

    ggml_tensor * probs = nullptr;
    switch (gating_op) {
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX:
            {
                probs = ggml_soft_max(ctx0, logits); // [n_expert, n_tokens]
            } break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID:
            {
                probs = ggml_sigmoid(ctx0, logits); // [n_expert, n_tokens]
            } break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT:
            {
                probs = logits; // [n_expert, n_tokens]
            } break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS:
            {
                probs = ggml_sqrt(ctx0, ggml_softplus(ctx0, logits)); // [n_expert, n_tokens]
            } break;
        default:
            GGML_ABORT("fatal error");
    }
    cb(probs, "ffn_moe_probs", il);

    // add experts selection bias - introduced in DeepSeek V3
    // leave probs unbiased as it's later used to get expert weights
    ggml_tensor * selection_probs = probs;
    if (exp_probs_b != nullptr) {
        selection_probs = ggml_add(ctx0, probs, exp_probs_b);
        cb(selection_probs, "ffn_moe_probs_biased", il);
    }

    // llama4 doesn't have exp_probs_b, and sigmoid is only used after top_k
    // see: https://github.com/meta-llama/llama-models/blob/699a02993512fb36936b1b0741e13c06790bcf98/models/llama4/moe.py#L183-L198
    if (arch == LLM_ARCH_LLAMA4) {
        selection_probs = logits;
    }

    if (arch == LLM_ARCH_GROVEMOE) {
        selection_probs = ggml_sigmoid(ctx0, logits); // [n_expert, n_tokens]
        cb(selection_probs, "ffn_moe_probs_biased", il);
    }

    // select top n_group_used expert groups
    // https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/modeling_deepseek.py#L440-L457
    if (hparams.n_expert_groups > 1 && n_tokens > 0) {
        const int64_t n_exp_per_group = n_expert / hparams.n_expert_groups;

        // organize experts into n_expert_groups
        ggml_tensor * selection_groups = ggml_reshape_3d(ctx0, selection_probs, n_exp_per_group, hparams.n_expert_groups, n_tokens); // [n_exp_per_group, n_expert_groups, n_tokens]

        ggml_tensor * group_scores = ggml_argsort_top_k(ctx0, selection_groups, 2); // [2, n_expert_groups, n_tokens]
        group_scores = ggml_get_rows(ctx0, ggml_reshape_4d(ctx0, selection_groups, 1, selection_groups->ne[0], selection_groups->ne[1], selection_groups->ne[2]), group_scores); // [1, 2, n_expert_groups, n_tokens]

        // get top n_group_used expert groups
        group_scores = ggml_sum_rows(ctx0, ggml_reshape_3d(ctx0, group_scores, group_scores->ne[1], group_scores->ne[2], group_scores->ne[3])); // [1, n_expert_groups, n_tokens]
        group_scores = ggml_reshape_2d(ctx0, group_scores, group_scores->ne[1], group_scores->ne[2]); // [n_expert_groups, n_tokens]

        ggml_tensor * expert_groups = ggml_argsort_top_k(ctx0, group_scores, hparams.n_group_used); // [n_group_used, n_tokens]
        cb(expert_groups, "ffn_moe_group_topk", il);

        // mask out the other groups
        selection_probs = ggml_get_rows(ctx0, selection_groups, expert_groups); // [n_exp_per_group, n_group_used, n_tokens]
        selection_probs = ggml_set_rows(ctx0, ggml_fill(ctx0, selection_groups, -INFINITY), selection_probs, expert_groups); // [n_exp_per_group, n_expert_groups, n_tokens]
        selection_probs = ggml_reshape_2d(ctx0, selection_probs, n_expert, n_tokens); // [n_expert, n_tokens]
        cb(selection_probs, "ffn_moe_probs_masked", il);
    }

    // LLAMA_MOE_ROUTE_FUSED, qwen4exp dispatch (shf in dispatch mode, shexp == nullptr): one GGML_OP_MOE_ROUTE_POST
    // replaces soft_max .. div after the router logits, and the shared gate sigmoid (shf->sg). The ids and weights keep
    // the chain's shapes: I32 [K, T] and [1, K, T] f32. Every other config keeps the op chain below.
    ggml_tensor * selected_experts = nullptr;   // I32 [K, T] (fused) or top_k view [K, T] (chain)
    ggml_tensor * weights          = nullptr;   // [1, K, T] f32
    ggml_tensor * probs_2d         = nullptr;   // chain only, WP_SCORE_SUMMARY
    const bool route_fused = shf != nullptr && shf->shexp == nullptr && shf->shexp_logits != nullptr &&
        expert_dispatch != nullptr && arch == LLM_ARCH_QWEN4EXP && llm_moe_route_fused_enabled() &&
        !expert_dispatch->score_summary_enabled() &&
        probs_in == nullptr && gate_inp_b == nullptr && exp_probs_b == nullptr && selected_experts_in == nullptr &&
        post_exp_norm == nullptr && !weight_before_ffn && hparams.n_expert_groups <= 1 &&
        gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX && norm_w && (w_scale == 0.0f || w_scale == 1.0f) &&
        moe_route_post_shape_registered(n_expert, n_expert_used) &&
        logits->type == GGML_TYPE_F32 && logits->ne[0] == n_expert && logits->ne[1] == n_tokens &&
        logits->ne[2] == 1 && logits->ne[3] == 1 &&
        logits->nb[0] == sizeof(float) && logits->nb[1] == n_expert * sizeof(float) &&
        shf->shexp_logits->type == GGML_TYPE_F32 && shf->shexp_logits->ne[0] == 1 &&
        shf->shexp_logits->ne[1] == n_tokens && shf->shexp_logits->nb[0] == sizeof(float);
    if (route_fused) {
        ggml_tensor * rt = ggml_moe_route_post(ctx0, logits, shf->shexp_logits, (int32_t) n_expert_used);
        cb(rt, "ffn_moe_route_post", il);
        selected_experts = ggml_moe_route_post_ids(ctx0, rt);
        weights = ggml_reshape_3d(ctx0, ggml_moe_route_post_weights(ctx0, rt), 1, n_expert_used, n_tokens);
        shf->sg = ggml_moe_route_post_shgate(ctx0, rt);
        cb(selected_experts, "ffn_moe_topk", il);
        cb(weights, "ffn_moe_weights", il);
        cb(shf->sg, "shared_expert_gate_sigmoid", il);
        ggml_build_forward_expand(gf, weights);
    } else {
        // select experts
        selected_experts = selected_experts_in;
        if (selected_experts == nullptr) {
            selected_experts = ggml_argsort_top_k(ctx0, selection_probs, n_expert_used); // [n_expert_used, n_tokens]
            cb(selected_experts->src[0], "ffn_moe_argsort", il);
        }
        cb(selected_experts, "ffn_moe_topk", il);

        // [n_expert, n_tokens] router probs, kept before the reshape below (which
        // makes ne[0] == 1). WP_SCORE_SUMMARY indexes experts along ne[0].
        probs_2d = probs;
        if (arch == LLM_ARCH_GROVEMOE && n_expert != hparams.n_expert) {
            // TODO: Use scalar div instead when/if implemented
            ggml_tensor * f_sel = ggml_cast(ctx0, selected_experts, GGML_TYPE_F32);
            selected_experts = ggml_cast(ctx0, ggml_scale(ctx0, f_sel, 1.0f / float(hparams.n_group_experts)), GGML_TYPE_I32);
            probs = ggml_reshape_3d(ctx0, probs, 1, hparams.n_expert, n_tokens);
        } else {
            probs = ggml_reshape_3d(ctx0, probs, 1, n_expert, n_tokens);
        }

        weights = ggml_get_rows(ctx0, probs, selected_experts); // [1, n_expert_used, n_tokens]
        cb(weights, "ffn_moe_weights", il);


        if (gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT) {
            weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);
            weights = ggml_soft_max(ctx0, weights); // [n_expert_used, n_tokens]
            weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
            cb(weights, "ffn_moe_weights_softmax", il);
        }

        if (norm_w) {
            weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);

            ggml_tensor * weights_sum = ggml_sum_rows(ctx0, weights); // [1, n_tokens]
            cb(weights_sum, "ffn_moe_weights_sum", il);

            if (arch == LLM_ARCH_DEEPSEEK41) {
                // model.py Gate.forward: weights / (sum + 1e-20); the sum can fall below the F16 clamp below
                weights_sum = ggml_scale_bias(ctx0, weights_sum, 1.0f, 1e-20f);
            } else if (hparams.expert_weights_norm_eps > 0.0f) {
                weights_sum = ggml_scale_bias(ctx0, weights_sum, 1.0f, hparams.expert_weights_norm_eps);
            } else {
                // Avoid division by zero, clamp to smallest number representable by F16
                weights_sum = ggml_clamp(ctx0, weights_sum, 6.103515625e-5, INFINITY);
            }
            cb(weights_sum, "ffn_moe_weights_sum_clamped", il);

            weights = ggml_div(ctx0, weights, weights_sum); // [n_expert_used, n_tokens]
            cb(weights, "ffn_moe_weights_norm", il);

            weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
        }
        if (w_scale != 0.0f && w_scale != 1.0f) {
            weights = ggml_scale(ctx0, weights, w_scale);
            cb(weights, "ffn_moe_weights_scaled", il);
        }

        //call early so that topk-moe can be used
        ggml_build_forward_expand(gf, weights);
    }

    if (expert_dispatch != nullptr) {
        const auto has_exps_scale = [this](const ggml_tensor * w) { return w != nullptr && get_weight_scale(w) != nullptr; };
        if (type_op != LLM_FFN_SILU || weight_before_ffn || up_exps_b != nullptr ||
            gate_exps_b != nullptr || down_exps_b != nullptr || gate_up_exps_b != nullptr ||
            has_exps_scale(up_exps) || has_exps_scale(gate_up_exps) ||
            has_exps_scale(gate_exps) || has_exps_scale(down_exps)) {
            throw std::runtime_error("expert dispatch does not support this expert FFN variant");
        }
        // il >= 0 guard mirrors the clamped SwiGLU switch below, which reads
        // swiglu_clamp_exp only when il >= 0. The dispatch target (remote worker or local provider) applies the clamp; this
        // path returns before the switch, so passing it on is the ONLY way the
        // limit reaches the expert FFN at all.
        const float dispatch_swiglu_clamp = il >= 0 ? hparams.swiglu_clamp_exp[il] : 0.0f;
        const bool chunked = expert_dispatch->dispatch_chunks() == 2 && n_tokens >= 64;
        const bool split_shexp = moe_dispatch_split_shexp && il >= 0;
        // WP_LOCAL_EXPERT_OWNER: qwen4exp only. With a provider that owns this layer, the local experts run as a
        // masked ML8 node after the issue (split path only); the dispatch keeps the other owners' experts.
        pipe_local_experts::provider * local_prov = arch == LLM_ARCH_QWEN4EXP ? pipe_local_experts::get_provider() : nullptr;
        const bool local_on = local_prov != nullptr && il >= 0 && local_prov->has_layer(il);
        if (local_on && !split_shexp) {
            GGML_ABORT("WP_LOCAL_EXPERT_OWNER: local experts need the split shexp dispatch path");
        }
        static std::atomic<int> dispatch_gate_logged{ 0 };
        if (il == 0 && n_tokens >= 64 &&
            dispatch_gate_logged.fetch_add(1, std::memory_order_relaxed) < 6) {
            LLAMA_LOG_WARN(
                "expert dispatch gate: dispatcher=%p dispatch_chunks=%d n_tokens=%lld n_seqs=%u split_shexp=%d il=%d chunked=%d\n",
                (void *) expert_dispatch, expert_dispatch->dispatch_chunks(), (long long) n_tokens,
                ubatch.n_seqs, split_shexp, il, chunked);
        }
        ggml_tensor * moe_out = nullptr;
        if (split_shexp) {
            if (expert_dispatch->dispatch_chunks() == 2) {
                GGML_ASSERT(expert_dispatch->begin_issue_build(ctx0, il));
            }
            if (chunked) {
                // WP_LOCAL_GPU_PREDICT: the chunked issue does not carry the predict op; drop a pending prediction
                // so it cannot attach to a later layer.
                expert_dispatch->clear_pred_next();
                const int64_t n_first = n_tokens / 2;
                const int64_t n_second = n_tokens - n_first;
                const int64_t n_expert_used_i = selected_experts->ne[0];
                ggml_tensor * cur_a = ggml_view_2d(ctx0, cur, n_embd, n_first, cur->nb[1], 0);
                ggml_tensor * cur_b = ggml_view_2d(ctx0, cur, n_embd, n_second, cur->nb[1], n_first * cur->nb[1]);
                ggml_tensor * selected_a = ggml_view_2d(ctx0, selected_experts, n_expert_used_i, n_first,
                                                        selected_experts->nb[1], 0);
                ggml_tensor * selected_b = ggml_view_2d(ctx0, selected_experts, n_expert_used_i, n_second,
                                                        selected_experts->nb[1], n_first * selected_experts->nb[1]);
                ggml_tensor * weights_a = ggml_view_3d(ctx0, weights, weights->ne[0], weights->ne[1], n_first,
                                                       weights->nb[1], weights->nb[2], 0);
                ggml_tensor * weights_b = ggml_view_3d(ctx0, weights, weights->ne[0], weights->ne[1], n_second,
                                                       weights->nb[1], weights->nb[2], n_first * weights->nb[2]);
                ggml_tensor * issue_a = expert_dispatch->build_issue(
                    ctx0, cur_a, selected_a, weights_a, il, dispatch_swiglu_clamp, 0, 2, nullptr,
                    cur, selected_experts, weights, 0);
                ggml_tensor * issue_b = expert_dispatch->build_issue(
                    ctx0, cur_b, selected_b, weights_b, il, dispatch_swiglu_clamp, 1, 2, issue_a,
                    cur, selected_experts, weights, n_first);
                moe_out = ggml_concat(ctx0, issue_a, issue_b, 1);
                if (local_on) {
                    // Same group / chunk as the issue_a / issue_b build_issue() calls above (group -1).
                    ggml_tensor * local_a = build_local_experts_partial(cur_a, selected_a, weights_a, il, dispatch_swiglu_clamp, -1, 0, false);
                    ggml_tensor * local_b = build_local_experts_partial(cur_b, selected_b, weights_b, il, dispatch_swiglu_clamp, -1, 1, true);
                    local_expert_partials.emplace_back((int64_t) il * k_local_partial_stride + (row_group_idx + 1),
                                                       ggml_concat(ctx0, local_a, local_b, 1));
                }
            } else {
                // WP_SCORE_SUMMARY=1 only (decode, unchunked): hand the unbiased router
                // probs to the issue op as an extra read-only source.
                if (n_tokens <= 16 && expert_dispatch->score_summary_enabled()) {
                    expert_dispatch->set_score_probs(il, probs_2d);
                }
                // row_group_idx >= 0 (WP_SPINE_ROW_GROUPS): keyed by the dispatcher's op_context key, chunk 0 of 1.
                moe_out = expert_dispatch->build_issue(ctx0, cur, selected_experts, weights, il,
                                                       dispatch_swiglu_clamp, 0, 1, nullptr, nullptr, nullptr,
                                                       nullptr, 0, row_group_idx);
                if (local_on) {
                    local_expert_partials.emplace_back((int64_t) il * k_local_partial_stride + (row_group_idx + 1),
                        build_local_experts_partial(cur, selected_experts, weights, il, dispatch_swiglu_clamp,
                                                    row_group_idx, 0, true));
                }
                // WP_LOCAL_GPU_PREDICT: the predict op runs after the issue (`after` = moe_out) on the CPU backend,
                // with the issue op, so it never gets ahead of the send.
                if (ggml_tensor * pred = expert_dispatch->build_pred_next_op(ctx0, il, moe_out)) {
                    ggml_backend_sched_set_tensor_backend(sched, pred, backend_cpu);
                    ggml_build_forward_expand(gf, pred);
                }
            }
        } else {
            // WP_LOCAL_GPU_PREDICT: this path does not carry the predict op; drop a pending prediction.
            expert_dispatch->clear_pred_next();
            moe_out = expert_dispatch->build(ctx0, cur, selected_experts, weights, il, dispatch_swiglu_clamp,
                                             chunked);
        }
        if (moe_out->op == GGML_OP_WP_ISSUE_PUBLISH) {
            // WP_ASYNC_ISSUE_GPU: the publish op is a GPU op (copies the request to host-mapped memory and signals
            // the poller); it must run on the spine's GPU backend, never on the CPU backend like the CPU issue op.
            ggml_backend_t gpu_backend = expert_dispatch->local_compute_backend();
            if (gpu_backend == nullptr) {
                // invariant: a GPU backend, found by device type (no GPU backend means a CPU-only build)
                for (int i = 0; i < ggml_backend_sched_get_n_backends(sched) && gpu_backend == nullptr; ++i) {
                    ggml_backend_t b = ggml_backend_sched_get_backend(sched, i);
                    if (ggml_backend_dev_type(ggml_backend_get_device(b)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                        gpu_backend = b;
                    }
                }
                if (gpu_backend == nullptr) {
                    gpu_backend = backend_cpu;
                }
            }
            ggml_backend_sched_set_tensor_backend(sched, moe_out, gpu_backend);
        } else {
            ggml_backend_sched_set_tensor_backend(sched, moe_out, backend_cpu);
        }
        cb(moe_out, split_shexp ? "ffn_moe_issued" : "ffn_moe_out", il);
        if (moe_out->op == GGML_OP_MAP_CUSTOM3 || expert_dispatch->is_score_issue_tensor(moe_out)) {
            expert_dispatch->mark_issue_tensor(moe_out, il, 0, row_group_idx);
        }
        return moe_out;
    }

    // benchmark only: the expert GEMMs use random ids, the router above is not changed
    if (cparams.moe_random_routing && n_expert == hparams.n_expert && n_expert_used <= hparams.n_expert_used_max() && n_tokens <= ubatch.n_tokens) {
        // fused top-k kernels write the router ids together with the weights, so keep the ids alive until here
        // the empty get_rows is skipped by the backends, it only adds this dependency
        ggml_build_forward_expand(gf, ggml_get_rows(ctx0, weights, ggml_view_2d(ctx0, selected_experts, 0, n_tokens, selected_experts->nb[1], 0)));

        selected_experts = build_inp_moe_ids(n_expert_used, n_tokens);

        // host experts: compute the ids on the device, as the router ids are, because the MoE cache and the expert copy read them there
        if (down_exps->buffer && ggml_backend_buffer_is_host(down_exps->buffer)) {
            selected_experts = ggml_cont(ctx0, selected_experts);
        }
    }

    // compute the expert input before the slot lookup, so that the scheduler prefetches it for the CPU part (the router can read a different tensor)
    ggml_build_forward_expand(gf, cur);

    // the experts of host-resident layers may be read from the MoE cache (see llama_moe_cache::build_lookup)
    const llama_moe_cache_lookup cache = moe_cache == nullptr ? llama_moe_cache_lookup{} :
        moe_cache->build_lookup(*this, { il, up_exps, gate_exps, down_exps, gate_up_exps, weight_before_ffn }, selected_experts);

    cur = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);

    if (weight_before_ffn) {
        // repeat cur to [n_embd, n_expert_used, n_tokens]
        ggml_tensor * repeated = ggml_repeat_4d(ctx0, cur, n_embd, n_expert_used, n_tokens, 1);
        cur = ggml_mul(ctx0, repeated, weights);
        cb(cur, "ffn_moe_weighted", il);
    }

    // the experts selected by mm_ids, up to the down projection, from the MoE cache if cached
    // ids are the selected experts, for the biases and scales
    auto build_experts = [&](ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached) {
        ggml_tensor * up = nullptr;

        if (gate_up_exps) {
            // merged gate_up path: one mul_mat_id, then split into gate and up views
            ggml_tensor * gate_up = build_lora_mm_id(gate_up_exps, cur, ids, mm_ids, cached); // [n_ff*2, n_expert_used, n_tokens]
            cb(gate_up, "ffn_moe_gate_up", il);

            if (gate_up_exps_b) {
                gate_up = ggml_add_id(ctx0, gate_up, gate_up_exps_b, ids);
                cb(gate_up, "ffn_moe_gate_up_biased", il);
            }

            const int64_t n_ff = gate_up->ne[0] / 2;
            cur = ggml_view_3d(ctx0, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2], gate_up->nb[1], gate_up->nb[2], 0);
            cb(cur, "ffn_moe_gate", il);
            up  = ggml_view_3d(ctx0, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2], gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);
            cb(up, "ffn_moe_up", il);
        } else {
            // separate gate and up path
            up = build_lora_mm_id(up_exps, cur, ids, mm_ids, cached); // [n_ff, n_expert_used, n_tokens]
            cb(up, "ffn_moe_up", il);

            if (up_exps_b) {
                up = ggml_add_id(ctx0, up, up_exps_b, ids);
                cb(up, "ffn_moe_up_biased", il);
            }

            if (gate_exps) {
                cur = build_lora_mm_id(gate_exps, cur, ids, mm_ids, cached); // [n_ff, n_expert_used, n_tokens]
                cb(cur, "ffn_moe_gate", il);
            } else {
                cur = up;
            }

            if (gate_exps_b) {
                cur = ggml_add_id(ctx0, cur, gate_exps_b, ids);
                cb(cur, "ffn_moe_gate_biased", il);
            }
        }

        const bool has_gate = gate_exps || gate_up_exps;

        switch (type_op) {
            case LLM_FFN_SILU:
                if (gate_exps) {
                    if (il >= 0) {
                        const float limit = hparams.swiglu_clamp_exp[il];
                        constexpr float eps = 1e-6f;
                        if (limit > eps) {
                            if (arch == LLM_ARCH_MAPLE || arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 || arch == LLM_ARCH_GLM5_NEXT || (arch == LLM_ARCH_DFLASH && hparams.dsv4_hc_mult > 0) || arch == LLM_ARCH_HY_V4 || arch == LLM_ARCH_HY_V4_FLASH) {
                                cur = ggml_swiglu_clamp(ctx0, cur, up, limit);
                            } else {
                                up = ggml_clamp(ctx0, up, -limit, limit);
                                cb(up, "ffn_moe_up_clamped", il);
                                ggml_tensor * gate_act = ggml_silu(ctx0, cur);
                                cb(gate_act, "ffn_moe_silu", il);
                                gate_act = ggml_clamp(ctx0, gate_act, -INFINITY, limit);
                                cb(gate_act, "ffn_moe_silu_clamped", il);
                                cur = ggml_mul(ctx0, gate_act, up);
                            }
                            cb(cur, "ffn_moe_swiglu_limited", il);
                            break;
                        }
                    }
                }

                if (has_gate) {
                    cur = ggml_swiglu_split(ctx0, cur, up);
                    cb(cur, "ffn_moe_swiglu", il);
                } else {
                    cur = ggml_silu(ctx0, cur);
                    cb(cur, "ffn_moe_silu", il);
                } break;
            case LLM_FFN_SITU:
                {
                    // situ(gate, up) = beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb)
                    GGML_ASSERT(has_gate);
                    const float beta = hparams.situ_beta;
                    const float lb   = hparams.situ_linear_beta;

                    ggml_tensor * act = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/beta)), beta);
                    act = ggml_mul(ctx0, act, ggml_sigmoid(ctx0, cur));
                    if (lb > 0.0f) {
                        up = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, up, 1.0f/lb)), lb);
                    }
                    cur = ggml_mul(ctx0, act, up);
                    cb(cur, "ffn_moe_situ", il);
                } break;
            case LLM_FFN_GELU:
                if (has_gate) {
                    cur = ggml_geglu_split(ctx0, cur, up);
                    cb(cur, "ffn_moe_geglu", il);
                } else {
                    cur = ggml_gelu(ctx0, cur);
                    cb(cur, "ffn_moe_gelu", il);
                } break;
            case LLM_FFN_SWIGLU_OAI_MOE:
                {
                    // TODO: move to hparams?
                    constexpr float alpha = 1.702f;
                    constexpr float limit = 7.0f;
                    cur = ggml_swiglu_oai(ctx0, cur, up, alpha, limit);
                    cb(cur, "ffn_moe_swiglu_oai", il);
                } break;
            case LLM_FFN_RELU:
                if (has_gate) {
                    cur = ggml_reglu_split(ctx0, cur, up);
                    cb(cur, "ffn_moe_reglu", il);
                } else {
                    cur = ggml_relu(ctx0, cur);
                    cb(cur, "ffn_moe_relu", il);
                } break;
            case LLM_FFN_RELU_SQR:
                if (has_gate) {
                    // TODO: add support for gated squared relu
                    GGML_ABORT("fatal error: gated squared relu not implemented");
                } else {
                    cur = ggml_relu(ctx0, cur);
                    cur = ggml_sqr(ctx0, cur);
                    cb(cur, "ffn_moe_relu_sqr", il);
                } break;
            default:
                GGML_ABORT("fatal error");
        }

        // TODO: this graph-level rescaling should only be applied when the corresponding backend does not support
        //       ggml_prec_set_src(experts, GGML_PREC_BF16, 1);
        //       the amax op cannot be split across devices, so these architectures are denied -sm tensor [TAG_MOE_AMAX_SCALE]
        //       ref: https://github.com/ggml-org/llama.cpp/pull/30656#issuecomment-6269597922
        const bool use_amax = llm_arch_mmid_down_bf16(arch) && prec_policy.get_src1(down_exps) != GGML_PREC_BF16;

        llm_graph_amax_src1 amax_src1 = { nullptr, nullptr };

        if (use_amax) {
            amax_src1 = build_amax_src1_f16(cur);
            cur = amax_src1.res;
        }

        ggml_tensor * experts = build_lora_mm_id(down_exps, cur, ids, mm_ids, cached); // [n_embd, n_expert_used, n_tokens]
        cb(experts, "ffn_moe_down", il);

        if (amax_src1.scale_s) {
            experts = ggml_mul(ctx0, experts, amax_src1.scale_s);
        }

        return experts;
    };

    ggml_tensor * experts = cache.slots == nullptr ?
        build_experts(cur, selected_experts, nullptr, true) :
        moe_cache->build_experts(*this, cache, cur, selected_experts,
                [](ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data) {
                    return (*static_cast<decltype(build_experts) *>(user_data))(cur, ids, mm_ids, cached);
                }, &build_experts);

    if (down_exps_b) {
        experts = ggml_add_id(ctx0, experts, down_exps_b, selected_experts);
        cb(experts, "ffn_moe_down_biased", il);
    }

    // an expert output can be scaled by a norm weight, then normalized, before the router weights apply
    if (post_exp_norm) {
        experts = ggml_mul(ctx0, experts, post_exp_norm);
        experts = ggml_rms_norm(ctx0, experts, post_exp_norm_eps);
        cb(experts, "ffn_moe_post_exp_norm", il);
    }

    if (!weight_before_ffn) {
        experts = ggml_mul(ctx0, experts, weights);
        cb(experts, "ffn_moe_weighted", il);
    }

    ggml_build_forward_expand(gf, experts);

    ggml_tensor * cur_experts[LLAMA_MAX_EXPERTS] = { nullptr };

    assert(n_expert_used > 0);

    // order the views before the adds
    // Use per-layer n_expert_used to bound the graph even during warmup (avoids
    // the large-add-nodes issue for uniform arches; for Puzzle the per-layer
    // value is correct). ref: https://github.com/ggml-org/llama.cpp/pull/14753
    const uint32_t n_expert_used_il = hparams.n_expert_used(il);
    for (uint32_t i = 0; i < n_expert_used_il; ++i) {
        cur_experts[i] = ggml_view_2d(ctx0, experts, n_embd, n_tokens, experts->nb[2], i*experts->nb[1]);

        ggml_build_forward_expand(gf, cur_experts[i]);
    }

    // aggregate experts
    ggml_tensor * moe_out = cur_experts[0];

    for (uint32_t i = 1; i < n_expert_used_il; ++i) {
        moe_out = ggml_add(ctx0, moe_out, cur_experts[i]);

        ggml_build_forward_expand(gf, moe_out);
    }

    if (n_expert_used_il == 1) {
        // avoid returning a non-contiguous tensor
        moe_out = ggml_cont(ctx0, moe_out);
    }

    cb(moe_out, "ffn_moe_out", il);

    return moe_out;
}

// ml8-4 MoE FFN — same routing/aggregation as build_moe_ffn but each routed
// expert matmul is the ml8 path: apply input transform (AWQ * Kronecker
// rotation) then ggml_ml8_mul_mat_id with per-expert centroid LUT sidecar.
// Only the SILU/SWIGLU op-type is implemented (covers Qwen3.5/3.6 MoE).
bool llm_moe_route_fused_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("LLAMA_MOE_ROUTE_FUSED");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

ggml_tensor * llm_graph_context::build_moe_ffn_ml8(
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
         ggml_tensor * logits_pre,
        llm_moe_shexp_fuse * shf) const {
    auto is_ml8 = [](const ggml_tensor * t) {
        return t && (t->type == GGML_TYPE_ML8_4 || t->type == GGML_TYPE_ML8_4_SOA);
    };
    GGML_ASSERT(!(up_exps && up_exps->type == GGML_TYPE_ML8_3) &&
                "ml8 moe: ML8_3 expert weights are not supported (dense ML8_MUL_MAT / ML8_GET_ROWS only)");
    GGML_ASSERT(is_ml8(up_exps)   && "ml8 moe: up_exps must be ml8 (AOS or SOA)");
    GGML_ASSERT(is_ml8(gate_exps) && "ml8 moe: gate_exps must be ml8 (AOS or SOA)");
    GGML_ASSERT(is_ml8(down_exps) && "ml8 moe: down_exps must be ml8 (AOS or SOA)");
    GGML_ASSERT(up_exps_centroids   && "ml8 moe: up_exps centroids sidecar missing");
    GGML_ASSERT(gate_exps_centroids && "ml8 moe: gate_exps centroids sidecar missing");
    GGML_ASSERT(down_exps_centroids && "ml8 moe: down_exps centroids sidecar missing");

    const int64_t n_embd   = cur->ne[0];
    const int64_t n_tokens = cur->ne[1];

    // ── Routing: identical to build_moe_ffn (softmax / sigmoid gate → top-k).
    // logits_pre: router logits already computed by the caller (merged router weight, view taken upstream)
    ggml_tensor * logits = logits_pre ? logits_pre : build_lora_mm(gate_inp, cur);
    cb(logits, "ffn_moe_logits", il);

    // ── LLAMA_MOE_ROUTE_FUSED: one GGML_OP_MOE_ROUTE_POST replaces soft_max .. div and the shared gate sigmoid.
    // Only on the arena path below (it reads the ids and route weights directly); every other config keeps the op chain.
    const llama_ml8_moe_v1 * arena = nullptr;
    if (il >= 0 && il < (int) model.layers.size()) {
        const llama_ml8_moe_v1 & v1 = model.layers[il].ml8_moe_v1;
        const bool no_awq_r = !up_exps_awq_scale && !gate_exps_awq_scale && !down_exps_awq_scale;
        if (v1.active() && no_awq_r && v1.n_expert == n_expert && v1.n_embd == n_embd) {
            arena = &v1;
        }
    }
    const bool route_fused = shf != nullptr && shf->shexp != nullptr && shf->shexp_logits != nullptr && arena != nullptr &&
        llm_moe_route_fused_enabled() &&
        gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX && norm_w && (w_scale == 0.0f || w_scale == 1.0f) &&
        moe_route_post_shape_registered(n_expert, n_expert_used) &&
        logits->type == GGML_TYPE_F32 && logits->ne[0] == n_expert && logits->ne[2] == 1 && logits->ne[3] == 1 &&
        logits->nb[0] == sizeof(float) && logits->nb[1] == n_expert * sizeof(float) &&
        shf->shexp_logits->type == GGML_TYPE_F32 && shf->shexp_logits->ne[0] == 1 &&
        shf->shexp_logits->ne[1] == n_tokens && shf->shexp_logits->nb[0] == sizeof(float) &&
        shf->shexp->type == GGML_TYPE_F32 && shf->shexp->ne[0] == n_embd && shf->shexp->ne[1] == n_tokens;

    ggml_tensor * selected_experts = nullptr;   // I32 [K, T]
    ggml_tensor * weights          = nullptr;   // [1, K, T] f32 (chain) or [K, T] f32 (fused)
    ggml_tensor * sg_route         = nullptr;   // [1, T] f32 sigmoid of the shared gate (fused only)
    if (route_fused) {
        ggml_tensor * rt = ggml_moe_route_post(ctx0, logits, shf->shexp_logits, (int32_t) n_expert_used);
        cb(rt, "ffn_moe_route_post", il);
        selected_experts = ggml_moe_route_post_ids(ctx0, rt);
        weights          = ggml_moe_route_post_weights(ctx0, rt);
        sg_route         = ggml_moe_route_post_shgate(ctx0, rt);
        cb(selected_experts, "ffn_moe_topk", il);
        cb(weights, "ffn_moe_weights", il);
    } else {
        ggml_tensor * probs = nullptr;
        switch (gating_op) {
            case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX:
                probs = ggml_soft_max(ctx0, logits); break;
            case LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID:
                probs = ggml_sigmoid(ctx0, logits); break;
            case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT:
                probs = logits; break;
            default:
                GGML_ABORT("ml8 moe: unsupported gating_op");
        }
        cb(probs, "ffn_moe_probs", il);

        selected_experts = ggml_top_k(ctx0, probs, n_expert_used);
        cb(selected_experts, "ffn_moe_topk", il);

        probs = ggml_reshape_3d(ctx0, probs, 1, n_expert, n_tokens);
        weights = ggml_get_rows(ctx0, probs, selected_experts);
        cb(weights, "ffn_moe_weights", il);

        if (gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT) {
            weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);
            weights = ggml_soft_max(ctx0, weights);
            weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
        }

        if (norm_w) {
            weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);
            ggml_tensor * weights_sum = ggml_sum_rows(ctx0, weights);
            weights_sum = ggml_clamp(ctx0, weights_sum, 6.103515625e-5, INFINITY);
            weights = ggml_div(ctx0, weights, weights_sum);
            weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
        }
        if (w_scale != 0.0f && w_scale != 1.0f) {
            weights = ggml_scale(ctx0, weights, w_scale);
        }

        ggml_build_forward_expand(gf, weights);
    }

    cur = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);

    // ── Input transform helper: AWQ multiply (per-channel) then Kronecker
    // rotation. Matches the dense ml8 apply_input_xform in qwen35.cpp:540+.
    auto apply_xform = [&](ggml_tensor * x, ggml_tensor * awq, ggml_tensor * h_a) {
        if (awq) {
            x = ggml_mul(ctx0, x, awq);
        }
        if (h_a) {
            const int64_t a = h_a->ne[0];
            const int64_t b = x->ne[0] / a;
            x = ggml_ml8_apply_rotation(ctx0, x, h_a, a, b);
        }
        return x;
    };

    // ── Fused path: one GGML_OP_ML8_MOE_FFN node over the moe_v1 arena (llama-ml8-moe-arena.cpp).
    // Taken only when the layer has an arena (built at load only if the device supports the op),
    // no AWQ scale is present (the fused op has no AWQ input), and the expert count matches.
    // The fused op applies the same kronecker rotation as apply_xform, with clamp = 0 (qwen4exp has
    // no swiglu clamp) and the route weights already normalised/scaled above. Output is BF16; cast it.
    if (il >= 0 && il < (int) model.layers.size()) {
        const llama_layer & Lf = model.layers[il];
        const llama_ml8_moe_v1 & v1 = Lf.ml8_moe_v1;
        const bool no_awq = !up_exps_awq_scale && !gate_exps_awq_scale && !down_exps_awq_scale;
        if (v1.active() && no_awq && v1.n_expert == n_expert && v1.n_embd == n_embd) {
            GGML_ASSERT(hparams.n_expert_used(il) == n_expert_used);
            // gate and up share one h_a (verified bytewise at load); down uses its own.
            ggml_tensor * x2  = ggml_reshape_2d(ctx0, cur, n_embd, n_tokens);
            ggml_tensor * rw2 = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);
            ggml_tensor * fy  = ggml_ml8_moe_ffn(ctx0, x2, selected_experts, rw2,
                    v1.arena, v1.off_gate, v1.off_up, v1.off_down,
                    Lf.ffn_gate_exps_rotation_h_a, Lf.ffn_down_exps_rotation_h_a,
                    v1.n_embd, v1.n_ff, v1.n_expert, n_expert_used,
                    /* swiglu_clamp */ 0.0f,
                    v1.rot_a_gu, v1.rot_b_gu, v1.rot_a_dn, v1.rot_b_dn);
            cb(fy, "ffn_moe_ml8_fused", il);
            if (route_fused) {
                // fused tail: out = shexp * sg + float(fy), one op (replaces cast, mul and add of the caller)
                ggml_tensor * out = ggml_moe_tail(ctx0, fy, shf->shexp, sg_route);
                cb(out, "ffn_out", il);
                ggml_build_forward_expand(gf, out);
                shf->out = out;
                return out;
            }
            ggml_tensor * fout = ggml_cast(ctx0, fy, GGML_TYPE_F32);
            cb(fout, "ffn_moe_out", il);
            ggml_build_forward_expand(gf, fout);
            return fout;
        }
    }

    // ── Up + Gate matmuls (split path — no merged gate_up_exps in ml8 yet).
    // ggml_ml8_mul_mat_id requires x of shape [K, n_expert_used, n_tokens] — no
    // auto-broadcast like standard mul_mat_id. cur is [n_embd, 1, n_tokens]
    // so we repeat it explicitly. Apply the AWQ+rotation BEFORE repeat (cheap:
    // transform once instead of n_expert_used times; result is identical since
    // both ops are per-input-channel / per-token, not per-expert).
    ggml_tensor * up_in_xf = apply_xform(cur, up_exps_awq_scale, up_exps_rotation_h_a);
    ggml_tensor * up_in = ggml_repeat_4d(ctx0, up_in_xf, n_embd, n_expert_used, n_tokens, 1);
    ggml_tensor * up = ggml_ml8_mul_mat_id(ctx0, up_exps, up_exps_centroids, up_in, selected_experts);
    cb(up, "ffn_moe_up", il);

    ggml_tensor * gate_in_xf = apply_xform(cur, gate_exps_awq_scale, gate_exps_rotation_h_a);
    ggml_tensor * gate_in = ggml_repeat_4d(ctx0, gate_in_xf, n_embd, n_expert_used, n_tokens, 1);
    ggml_tensor * gate = ggml_ml8_mul_mat_id(ctx0, gate_exps, gate_exps_centroids, gate_in, selected_experts);
    cb(gate, "ffn_moe_gate", il);

    // ── SwiGLU (Qwen3.5/3.6 always uses LLM_FFN_SILU with gate present).
    cur = ggml_swiglu_split(ctx0, gate, up);
    cb(cur, "ffn_moe_swiglu", il);

    // ── Down matmul.
    ggml_tensor * down_in = apply_xform(cur, down_exps_awq_scale, down_exps_rotation_h_a);
    ggml_tensor * experts = ggml_ml8_mul_mat_id(ctx0, down_exps, down_exps_centroids, down_in, selected_experts);
    cb(experts, "ffn_moe_down", il);

    // ── Weight by router probs, then aggregate per expert.
    experts = ggml_mul(ctx0, experts, weights);
    cb(experts, "ffn_moe_weighted", il);

    ggml_build_forward_expand(gf, experts);

    ggml_tensor * cur_experts[LLAMA_MAX_EXPERTS] = { nullptr };
    assert(n_expert_used > 0);

    for (uint32_t i = 0; i < hparams.n_expert_used(il); ++i) {
        cur_experts[i] = ggml_view_2d(ctx0, experts, n_embd, n_tokens, experts->nb[2], i*experts->nb[1]);
        ggml_build_forward_expand(gf, cur_experts[i]);
    }

    ggml_tensor * moe_out = cur_experts[0];
    for (uint32_t i = 1; i < hparams.n_expert_used(il); ++i) {
        moe_out = ggml_add(ctx0, moe_out, cur_experts[i]);
        ggml_build_forward_expand(gf, moe_out);
    }

    if (hparams.n_expert_used(il) == 1) {
        moe_out = ggml_cont(ctx0, moe_out);
    }

    cb(moe_out, "ffn_moe_out", il);
    return moe_out;
}

// input embeddings with optional lora
ggml_tensor * llm_graph_context::build_inp_embd(ggml_tensor * tok_embd, float tok_scale) const {
    const int64_t n_embd_inp = hparams.n_embd_inp();
    const int64_t n_embd     = hparams.n_embd;

    assert(n_embd_inp >= n_embd);

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd_inp);

    // mixed path (ubatch.is_mixed()): set_rows the token rows into a copy of the embd rows, with its own inputs as select branches must not share tensors
    // TODO: use inp->tokens and inp->embd once ggml_build_forward_select allows it
    const bool has_mixed = llm_arch_supports_mixed_batch(model.arch) && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT;

    const int64_t n_tok_rows = has_mixed ? llm_graph_n_tok_rows(ubatch) : 0;

    // we have 3 standard paths to produce the input embeddings for the first layer:
    // - embd0: extract from the token embeddings weight (`tok_embd`) using the input token ids
    // - embd1: pass raw embeddings, skipping the `tok_embd`
    // - embd2: mixed path of both tokens ids + raw embeddings (if supported)
    ggml_tensor * embd0 = nullptr;
    ggml_tensor * embd1 = nullptr;
    ggml_tensor * embd2 = nullptr;

    // construct the input tensors
    {
        inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_tokens);
        cb(inp->tokens, "inp_tokens", -1);
        ggml_set_input(inp->tokens);
        res->t_inp_tokens = inp->tokens;

        inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_inp, ubatch.n_tokens);
        cb(inp->embd, "inp_embd", -1);
        ggml_set_input(inp->embd);

        if (has_mixed) {
            inp->mixed_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tok_rows);
            cb(inp->mixed_tokens, "inp_mixed_tokens", -1);
            ggml_set_input(inp->mixed_tokens);
        }
    }

    // the embeddings placeholders for the 3 paths
    // we use ggml_build_forward_order to make the GET_ROWS ops stick at the beginning of the compute graph
    // this way the embeddings remain in the host buffer, and the GET_ROWS run before any other computations
    {
        // MAD-256: a native 4-bit (ML8_4) token_embd cannot use the standard
        // get_rows (its to_float aborts — it needs the per-K-group centroid
        // LUT). Route through ggml_ml8_get_rows, which dequantizes natively via
        // the registered centroid sidecar. Stays 4-bit; no inline bf16 dequant.
        // ML8_3 token_embd (8-entry LUT) takes the same path.
        auto get_tok_rows = [&](ggml_tensor * ids) {
            if (llama_ml8_is_idx_type(tok_embd->type)) {
                const ml8_sidecars * tok_sc = ml8_reg ? ml8_reg->find(tok_embd) : nullptr;
                GGML_ASSERT(tok_sc && tok_sc->centroids &&
                            "ML8_3/ML8_4 token_embd requires registered centroids for ggml_ml8_get_rows");
                return ggml_ml8_get_rows(ctx0, tok_embd, tok_sc->centroids, ids);
            }
            return ggml_get_rows(ctx0, tok_embd, ids);
        };

        embd0 = get_tok_rows(inp->tokens);
        ggml_build_forward_order(gf, embd0);

        embd1 = inp->embd;

        if (has_mixed) {
            embd2 = get_tok_rows(inp->mixed_tokens);
            ggml_build_forward_order(gf, embd2);
        }
    }

    // helper for extracting token embeddings with lora and padding
    // TODO: when lora is active, this is likely going to cause issues similar to https://github.com/ggml-org/llama.cpp/pull/30160
    //       need to add lora tests and refactor the logic to make the lora GET_ROWS go at the front of the graph
    auto build_tok = [&](ggml_tensor * cur, ggml_tensor * ids) {
        // a Hadamard-latent table stores rotated rows: restore the primal basis, h = s * (H z)
        if (hdmd) {
            if (const auto it = hdmd->inv.find(tok_embd); it != hdmd->inv.end()) {
                cur = llama_mul_mat_hadamard(ctx0, cur, it->second.rot);
                if (it->second.signs) {
                    cur = ggml_mul(ctx0, cur, it->second.signs);
                }
            }
        }

        // apply lora for embedding tokens if needed
        for (const auto & lora : *loras) {
            llama_adapter_lora_weight * lw = lora.first->get_weight(tok_embd);
            if (lw == nullptr) {
                continue;
            }

            const float adapter_scale = lora.second;
            const float scale = lw->get_scale(lora.first->alpha, adapter_scale);

            ggml_tensor * inpL_delta = ggml_scale(ctx0, ggml_mul_mat(
                        ctx0, lw->b, // non-transposed lora_b
                        ggml_get_rows(ctx0, lw->a, ids)
                        ), scale);

            cur = ggml_add(ctx0, cur, inpL_delta);
        }

        if (n_embd_inp != n_embd) {
            cur = ggml_pad(ctx0, cur, hparams.n_embd_inp() - n_embd, 0, 0, 0);
        }

        return cur;
    };

    // select one of the 3 inputs, based on the batch contents
    // ref: https://github.com/ggml-org/llama.cpp/pull/18550
    std::array<ggml_tensor *, 3> inps = {};

    // token embeddings path (ubatch.token != nullptr)
    inps[0] = build_tok(embd0, inp->tokens);

    // vector embeddings path (ubatch.embd != nullptr)
    inps[1] = embd1;

    assert(ggml_are_same_shape (inps[0], inps[1]));
    assert(ggml_are_same_stride(inps[0], inps[1]));

    if (has_mixed) {
        inp->mixed_slots = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tok_rows);
        cb(inp->mixed_slots, "inp_mixed_slots", -1);
        ggml_set_input(inp->mixed_slots);

        inp->mixed_embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_inp, ubatch.n_tokens);
        cb(inp->mixed_embd, "inp_mixed_embd", -1);
        ggml_set_input(inp->mixed_embd);

        // note: set_rows writes into its destination, so it gets a copy of the input
        ggml_tensor * embd_mixed = build_tok(embd2, inp->mixed_tokens);
        inps[2] = ggml_set_rows(ctx0, ggml_dup(ctx0, inp->mixed_embd), embd_mixed, inp->mixed_slots);

        assert(ggml_are_same_shape (inps[0], inps[2]));
        assert(ggml_are_same_stride(inps[0], inps[2]));
    }

    const int idx = ubatch.is_mixed() ? 2 : ubatch.token ? 0 : 1;

    ggml_tensor * cur = ggml_build_forward_select(gf, inps.data(), has_mixed ? 3 : 2, idx);

    if (n_embd_inp != n_embd) {
        cur = ggml_view_2d(ctx0, cur, n_embd, n_tokens, cur->nb[1], 0);
    }

    res->t_inp_embd = cur;

    // NOTE: For deepstack models, only apply scale to token inputs (ie text-only input).
    //  Raw embeddings are assumed to be multimodal inputs that should not be scaled.
    const bool scale_tok_only = hparams.f_embedding_scale != 0.0f && hparams.n_deepstack_layers > 0;

    // For Granite architecture
    if (hparams.f_embedding_scale != 0.0f && !scale_tok_only) {
        if (!ggml_is_contiguous(cur)) {
            cur = ggml_cont(ctx0, cur);
        }
        cur = ggml_scale(ctx0, cur, hparams.f_embedding_scale);
    }

    // scale the token rows only, applied after the select so that the graph is the same for any batch contents
    inp->scale_tok = tok_scale*(scale_tok_only ? hparams.f_embedding_scale : 1.0f);
    if (inp->scale_tok != 1.0f) {
        inp->scale_rows = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, ubatch.n_tokens);
        cb(inp->scale_rows, "inp_scale_rows", -1);
        ggml_set_input(inp->scale_rows);

        if (!ggml_is_contiguous(cur)) {
            cur = ggml_cont(ctx0, cur);
        }
        cur = ggml_mul(ctx0, cur, inp->scale_rows);
    }

    cb(cur, "embd", -1);

    res->add_input(std::move(inp));

    // make sure the produced embeddings are immediately materialized in the ggml graph
    // ref: https://github.com/ggml-org/llama.cpp/pull/18599
    ggml_build_forward_expand(gf, cur);

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_hidden() const {
    // Cross-machine pipeline parallelism: a stage whose band does not start
    // at layer 0 has no token_embd. Its input is the previous stage's hidden
    // state, supplied as the batch's embd input ([n_embd, n_tokens], F32).
    // The transport is responsible for getting those floats into
    // ubatch.embd; here we only build the graph-side input tensor.
    //
    // note: graph_reserve() builds with synthetic TOKEN ubatches, so the
    // graph must build regardless of the batch kind -- the token/embd
    // distinction is enforced per-decode in llm_graph_input_hidden::set_input.
    const int64_t n_embd = hparams.n_embd;

    auto inp = std::make_unique<llm_graph_input_hidden>(n_embd);

    auto & cur = inp->hidden;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, ubatch.n_tokens);
    cb(cur, "inp_hidden", -1);
    ggml_set_input(cur);

    res->t_inp_embd = cur;

    res->add_input(std::move(inp));

    // materialize immediately, same as the embedding path
    ggml_build_forward_expand(gf, cur);

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_embd_state(llm_graph_input_embd_h * inp, int64_t n_embd_state) const {
    if (ubatch.data && !ubatch.data->embd_state_row.empty()) {
        GGML_ASSERT(h_nextn_src != nullptr && h_nextn_src->ne[0] == n_embd_state);

        inp->h_rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp->h_rows);
        ggml_set_name(inp->h_rows, "mtp_h_rows");

        return ggml_get_rows(ctx0, h_nextn_src, inp->h_rows);
    }

    ggml_tensor * h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_state, n_tokens);
    ggml_set_input(h);
    ggml_set_name(h, "mtp_h_input");

    return h;
}

ggml_tensor * llm_graph_context::build_inp_pos() const {
    auto inp = std::make_unique<llm_graph_input_pos>(hparams.n_pos_per_embd(), hparams.rope_section_order);

    auto & cur = inp->pos;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t)n_tokens*hparams.n_pos_per_embd());
    ggml_set_input(cur);
    cb(cur, "inp_pos", -1);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_attn_scale() const {
    auto inp = std::make_unique<llm_graph_input_attn_temp>(hparams.n_attn_temp_floor_scale, hparams.f_attn_temp_scale, hparams.f_attn_temp_offset, hparams.attn_temp_pow);

    auto & cur = inp->attn_scale;

    // this need to be 1x1xN for broadcasting
    cur = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, 1, n_tokens);
    ggml_set_input(cur);
    cb(cur, "inp_attn_scale", -1);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_out_ids(int64_t row_offset) const {
    // note: when all tokens are output, we could skip this optimization to spare the ggml_get_rows() calls,
    //       but this would make the graph topology depend on the number of output tokens, which can interfere with
    //       features that require constant topology such as pipeline parallelism
    //       ref: https://github.com/ggml-org/llama.cpp/pull/14275#issuecomment-2987424471
    //if (n_outputs < n_tokens) {
    //    return nullptr;
    //}

    auto inp = std::make_unique<llm_graph_input_out_ids>(hparams, cparams, n_outputs, row_offset);

    auto & cur = inp->out_ids;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_outputs);
    ggml_set_input(cur);
    ggml_set_name(cur, "out_ids");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::cap_lm_head_rows(ggml_tensor * cur) const {
    if (cur == nullptr) {
        return nullptr;
    }

    // Pooling embedding graphs need every output row through the head.
    if (cparams.embeddings &&
        (cparams.pooling_type == LLAMA_POOLING_TYPE_MEAN ||
         cparams.pooling_type == LLAMA_POOLING_TYPE_RANK)) {
        return cur;
    }

    // MAD-LAB: llama_context::output_reserve() sizes the logits buffer off this
    // same predicate. Slicing here for an arch it does not know about would write
    // fewer rows than the buffer expects; not slicing for one it does cap would
    // overflow it. Keep the two in lockstep.
    if (!llm_arch_caps_lm_head_rows(model.arch)) {
        return cur;
    }

    const int64_t n_rows = cur->ne[1];
    if (n_rows <= (int64_t) llm_graph_logit_row_cap) {
        return cur;
    }

    // Last-window view: spec/decode logits sit at the end of the ubatch.
    // Prefill embeddings stay on `cur`; only the vocab mul_mat shrinks.
    ggml_tensor * view = ggml_view_2d(ctx0, cur, cur->ne[0], (int64_t) llm_graph_logit_row_cap,
                                      cur->nb[1], cur->nb[1] * (n_rows - (int64_t) llm_graph_logit_row_cap));
    ggml_set_name(view, "lm_head_rows");
    return view;
}

ggml_tensor * llm_graph_context::build_inp_mean() const {
    auto inp = std::make_unique<llm_graph_input_mean>(cparams);

    auto & cur = inp->mean;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_tokens, ubatch.n_seqs_unq);
    ggml_set_input(cur);
    ggml_set_name(cur, "mean");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_cls() const {
    auto inp = std::make_unique<llm_graph_input_cls>(cparams, model.arch);

    auto & cur = inp->cls;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_seqs_unq);
    ggml_set_input(cur);
    ggml_set_name(cur, "cls");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_moe_ids(int64_t n_used, int64_t n_rows) const {
    auto & ts = res->t_moe_ids;

    if (ts.empty()) {
        auto inp = std::make_unique<llm_graph_input_moe_ids>(hparams.n_expert);

        auto & cur = inp->ids;

        cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, hparams.n_expert_used_max(), n_tokens);
        ggml_set_input(cur);
        cb(cur, "inp_moe_ids", -1);

        ts.push_back(cur);

        res->add_input(std::move(inp));
    }

    // one tensor per shape: each distinct tensor is copied to the device on each ubatch
    for (auto * t : ts) {
        if (t->ne[0] == n_used && t->ne[1] == n_rows) {
            return t;
        }
    }

    ts.push_back(ggml_view_2d(ctx0, ts[0], n_used, n_rows, ts[0]->nb[1], 0));

    return ts.back();
}

ggml_tensor * llm_graph_context::build_inp_cross_embd() const {
    auto inp = std::make_unique<llm_graph_input_cross_embd>(cross);

    auto & cur = inp->cross_embd;

    // if we have the output embeddings from the encoder, use them directly
    // TODO: needs more work to be correct, for now just use the tensor shape
    //if (cross->t_embd) {
    //    cur = ggml_view_tensor(ctx0, cross->t_embd);

    //    return cur;
    //}

    const auto n_embd = !cross->v_embd.empty() ? cross->n_embd : hparams.n_embd_inp();
    const auto n_enc  = !cross->v_embd.empty() ? cross->n_enc  : hparams.n_ctx_train;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_enc);
    ggml_set_input(cur);
    ggml_set_name(cur, "cross_embd");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_pos_bucket_enc() const {
    auto inp = std::make_unique<llm_graph_input_pos_bucket>(hparams);

    auto & cur = inp->pos_bucket;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_tokens, n_tokens);
    ggml_set_input(cur);
    ggml_set_name(cur, "pos_bucket_enc");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_pos_bucket_dec() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_pos_bucket_kv>(hparams, mctx_cur);

    const auto n_kv = mctx_cur->get_n_kv();

    auto & cur = inp->pos_bucket;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv, n_tokens);
    ggml_set_input(cur);
    ggml_set_name(cur, "pos_bucket_dec");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_pos_bias(ggml_tensor * pos_bucket, ggml_tensor * attn_rel_b) const {
    ggml_tensor * pos_bucket_1d = ggml_reshape_1d(ctx0, pos_bucket, pos_bucket->ne[0] * pos_bucket->ne[1]);
    cb(pos_bucket_1d, "pos_bucket_1d", -1);

    ggml_tensor * pos_bias = ggml_get_rows(ctx0, attn_rel_b, pos_bucket_1d);

    pos_bias = ggml_reshape_3d(ctx0, pos_bias, pos_bias->ne[0], pos_bucket->ne[0], pos_bucket->ne[1]);
    pos_bias = ggml_permute   (ctx0, pos_bias, 2, 0, 1, 3);
    pos_bias = ggml_cont      (ctx0, pos_bias);

    cb(pos_bias, "pos_bias", -1);

    return pos_bias;
}

ggml_tensor * llm_graph_context::build_attn_mha(
         ggml_tensor * q,
         ggml_tensor * k,
         ggml_tensor * v,
         ggml_tensor * kq_mask,
         ggml_tensor * kv_rows,
         ggml_tensor * bias,
         ggml_tensor * bias_idxs,
         ggml_tensor * sinks,
         ggml_tensor * v_mla,
             int64_t   n_kv_max,
               float   kq_scale,
                 int   il,
         ggml_tensor * k_scale,
         ggml_tensor * v_scale) const {
    const bool v_trans = v->nb[1] > v->nb[2];

    // split the batch into streams if needed
    const auto n_stream = kv_rows ? kv_rows->ne[1] : k->ne[3];

    // the stream dim steps over one stream's worth of dim-2 (tokens): (ne[2]/n_stream) rows of stride nb[2].
    // q->nb[3]/n_stream only equals that for a contiguous q; nope-only MLA (glm5-next) passes a permuted
    // q_absorbed where nb[3] != ne[2]*nb[2], so using nb[3] read another head's queries for streams s >= 1.
    q = ggml_view_4d(ctx0, q, q->ne[0], q->ne[1], q->ne[2]/n_stream, n_stream, q->nb[1], q->nb[2], q->nb[2]*(q->ne[2]/n_stream), 0);

    // ml8_4_kv: get_k/get_v stash the per-layer LUT device pointer in the view op_params; the permutes
    // below replace those views, so carry the pointers onto the flash-attn node (op_params bytes 32/40).
    const void * ml8kv_lut_k = nullptr;
    const void * ml8kv_lut_v = nullptr;
    if (k->type == GGML_TYPE_TURBO4_FP8_BS256) { memcpy(&ml8kv_lut_k, k->op_params, sizeof(ml8kv_lut_k)); }
    if (v->type == GGML_TYPE_TURBO4_FP8_BS256) { memcpy(&ml8kv_lut_v, v->op_params, sizeof(ml8kv_lut_v)); }

    q = ggml_permute(ctx0, q, 0, 2, 1, 3);
    k = ggml_permute(ctx0, k, 0, 2, 1, 3);
    v = ggml_permute(ctx0, v, 0, 2, 1, 3);

    // TurboQuant note: graph-side Q rotation (pre-rotate-queries) is implemented below
    // in the flash-attn path. The VEC kernel bug (wrong Q/K stride in
    // vec_dot_fattn_vec_KQ_turbo3_0) was fixed in fattn-common.cuh to match f16 pattern.

    ggml_tensor * cur;

    const bool use_flash_attn = cparams.flash_attn && (!bias || bias_idxs);
    GGML_ASSERT(use_flash_attn || kv_rows == nullptr);
    if (use_flash_attn) {
        GGML_ASSERT(!bias || bias_idxs);

        if (k_scale) {
            q = ggml_mul(ctx0, q, k_scale);
        }

        if (v_trans) {
            v = ggml_transpose(ctx0, v);
        }

        // this can happen when KV cache is not used (e.g. an embedding model with non-causal attn)
        if (k->type == GGML_TYPE_F32) {
            k = ggml_cast(ctx0, k, GGML_TYPE_F16);
        }

        if (v->type == GGML_TYPE_F32) {
            v = ggml_cast(ctx0, v, GGML_TYPE_F16);
        }

        if (kv_rows) {
            cur = ggml_flash_attn_ext_rows(ctx0, q, k, v, kq_mask, kv_rows, kq_scale, hparams.f_max_alibi_bias,
                                           hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f);
        } else {
            cur = ggml_flash_attn_ext(ctx0, q, k, v, kq_mask, kq_scale, hparams.f_max_alibi_bias,
                                      hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f);
        }
        res->add_fused_node({kv_rows ? LLM_FUSED_OP_FLASH_ATTN_KV_ROWS : LLM_FUSED_OP_FLASH_ATTN, cur, il});

        ggml_flash_attn_ext_set_bias(cur, bias, bias_idxs);
        ggml_flash_attn_ext_set_sinks(cur, sinks);
        GGML_ASSERT(n_kv_max >= 0 && n_kv_max <= INT32_MAX);
        ggml_flash_attn_ext_set_n_kv_max(cur, static_cast<int32_t>(n_kv_max));
        ggml_prec_set_acc(cur, GGML_PREC_F32);
        memcpy((char *) cur->op_params + 32, &ml8kv_lut_k, sizeof(ml8kv_lut_k));
        memcpy((char *) cur->op_params + 40, &ml8kv_lut_v, sizeof(ml8kv_lut_v));

        // TurboQuant: inverse WHT on FA output when V values are WHT-rotated.
        // For MLA, V is a view of K with different ne[0] (e.g. V=512, K=576).
        // Group size must come from K (which determines the WHT rotation), not V.
        if (v->type == GGML_TYPE_TURBO3_0 || v->type == GGML_TYPE_TURBO4_0 || v->type == GGML_TYPE_TURBO2_0) {
            const bool k_is_turbo = (k->type == GGML_TYPE_TURBO3_0 || k->type == GGML_TYPE_TURBO4_0 || k->type == GGML_TYPE_TURBO2_0);
            const ggml_tensor * group_src = k_is_turbo ? k : v;
            const int turbo_group = (group_src->ne[0] % 128 == 0) ? 128 : 64;
            if (cur->ne[0] % turbo_group == 0) {
                if (!ggml_is_contiguous(cur)) { cur = ggml_cont(ctx0, cur); }
                ggml_tensor * innerq_scale = mctx ? mctx->get_turbo_innerq_scale_inv() : nullptr;
                cur = ggml_turbo_wht(ctx0, cur, 1, turbo_group, innerq_scale);  // 1 = inverse
            }
        }

        if (v_mla) {
#if 0
            // v_mla can be applied as a matrix-vector multiplication with broadcasting across dimension 3 == n_tokens.
            // However, the code is optimized for dimensions 0 and 1 being large, so this is inefficient.
            cur = ggml_reshape_4d(ctx0, cur, v_mla->ne[0], 1, n_head, n_tokens);
            cur = build_lora_mm(v_mla, cur);
#else
            // It's preferable to do the calculation as a matrix-matrix multiplication with n_tokens in dimension 1.
            // The permutations are noops and only change how the tensor data is interpreted.
            cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
            cur = build_lora_mm(v_mla, cur);
            cb(cur, "fattn_mla", il);
            cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
            cur = ggml_cont(ctx0, cur); // Needed because ggml_reshape_2d expects contiguous inputs.
#endif
        }

        cur = ggml_reshape_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);
        if (v_scale) {
            cur = ggml_mul(ctx0, cur, v_scale);
        }
    } else {
        // add the bias to the mask
        if (bias) {
            ggml_tensor * bias_dense = bias;
            if (bias_idxs) {
                // convert the indexed bias to dense
                ggml_tensor * bias_table = ggml_cont(ctx0, ggml_permute(ctx0, bias, 1, 0, 2, 3));
                bias_dense = ggml_get_rows(ctx0, bias_table, bias_idxs);
                bias_dense = ggml_reshape_4d(ctx0, bias_dense, q->ne[2], bias_idxs->ne[0], q->ne[1], n_stream);
                bias_dense = ggml_permute(ctx0, bias_dense, 2, 0, 1, 3);
            }
            bias_dense = ggml_cast(ctx0, bias_dense, kq_mask->type);
            cb(bias_dense, "kq_bias", il);
            kq_mask = ggml_add(ctx0, bias_dense, kq_mask);
            cb(kq_mask, "kq_mask_bias", il);
        }
        // A cache without an exported scale uses a unit scale.
        if ((ggml_needs_scale(k->type) && !k_scale) || (ggml_needs_scale(v->type) && !v_scale)) {
            ggml_tensor * unit_scale = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1), 1.0f);
            if (ggml_needs_scale(k->type) && !k_scale) {
                k_scale = unit_scale;
            }
            if (ggml_needs_scale(v->type) && !v_scale) {
                v_scale = unit_scale;
            }
        }
        ggml_tensor * kq = ggml_mul_mat_ext(ctx0, k, q, k_scale, nullptr);
        cb(kq, "kq", il);

        ggml_prec_set_acc(kq, GGML_PREC_BF16);

        if (model.arch == LLM_ARCH_GROK) {
            // need to do the following:
            // multiply by attn_output_multiplier
            // and then :
            // kq = 30 * tanh(kq / 30)
            // before the softmax below

            kq = ggml_tanh(ctx0, ggml_scale(ctx0, kq, hparams.f_attn_out_scale / hparams.f_attn_logit_softcapping));
            cb(kq, "kq_tanh", il);
            kq = ggml_scale(ctx0, kq, hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled", il);
        }

        if (hparams.attn_soft_cap) {
            kq = ggml_scale(ctx0, kq, 1.0f / hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled_1", il);
            kq = ggml_tanh (ctx0, kq);
            cb(kq, "kq_tanh", il);
            kq = ggml_scale(ctx0, kq, hparams.f_attn_logit_softcapping);
            cb(kq, "kq_scaled_2", il);
        }

        kq = ggml_soft_max_ext(ctx0, kq, kq_mask, kq_scale, hparams.f_max_alibi_bias);
        ggml_soft_max_add_sinks(kq, sinks);
        cb(kq, "kq_soft_max", il);

        if (!v_trans) {
            // note: avoid this branch
            v = ggml_cont(ctx0, ggml_transpose(ctx0, v));
            cb(v, "v_cont", il);
        }

        ggml_tensor * kqv = ggml_mul_mat_ext(ctx0, v, kq, v_scale, nullptr);
        cb(kqv, "kqv", il);

        // TurboQuant: inverse WHT on attention output (non-FA path)
        if (v->type == GGML_TYPE_TURBO3_0 || v->type == GGML_TYPE_TURBO4_0 || v->type == GGML_TYPE_TURBO2_0) {
            const bool k_is_turbo = (k->type == GGML_TYPE_TURBO3_0 || k->type == GGML_TYPE_TURBO4_0 || k->type == GGML_TYPE_TURBO2_0);
            const ggml_tensor * group_src = k_is_turbo ? k : v;
            const int turbo_group = (group_src->ne[0] % 128 == 0) ? 128 : 64;
            if (kqv->ne[0] % turbo_group == 0) {
                if (!ggml_is_contiguous(kqv)) { kqv = ggml_cont(ctx0, kqv); }
                ggml_tensor * innerq_scale = mctx ? mctx->get_turbo_innerq_scale_inv() : nullptr;
                kqv = ggml_turbo_wht(ctx0, kqv, 1, turbo_group, innerq_scale);
            }
        }

        // for MLA with the absorption optimization, we need to "decompress" from MQA back to MHA
        if (v_mla) {
            kqv = build_lora_mm(v_mla, kqv);
            cb(kqv, "kqv_mla", il);
        }

        cur = ggml_permute(ctx0, kqv, 0, 2, 1, 3);

        // recombine streams
        cur = ggml_cont_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);

        if (!cparams.offload_kqv) {
            // all nodes between the KV store and the attention output are run on the CPU
            ggml_backend_sched_set_tensor_backend(sched, cur, backend_cpu);
        }
    }

    // TurboQuant: graph-side inverse WHT on attention output (undoes V rotation)

    ggml_build_forward_expand(gf, cur);

    return cur;
}

llm_graph_input_attn_no_cache * llm_graph_context::build_attn_inp_no_cache() const {
    auto inp = std::make_unique<llm_graph_input_attn_no_cache>(hparams, cparams);

    // flash attention requires an f16 mask
    const auto type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    // note: there is no KV cache, so the KV values are the tokens of the batch, padded like the KV cache (see llama_kv_cache::get_n_kv)
    const int64_t n_kv = GGML_PAD(n_tokens, 256);

    inp->self_attn_mask.raw = ggml_new_tensor_4d(ctx0, type_mask, n_kv, n_tokens, 1, 1);
    ggml_set_input(inp->self_attn_mask.raw);
    cb(inp->self_attn_mask.raw, "self_kq_mask", -1);

    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
        inp->self_attn_mask_swa.raw = ggml_new_tensor_4d(ctx0, type_mask, n_kv, n_tokens, 1, 1);
        ggml_set_input(inp->self_attn_mask_swa.raw);
    } else {
        inp->self_attn_mask_swa.raw = nullptr;
    }

    return (llm_graph_input_attn_no_cache *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_no_cache * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    GGML_UNUSED(n_tokens);

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, k_cur);
    ggml_build_forward_expand(gf, v_cur);

    const bool is_swa = hparams.is_swa(il);

    const auto & kq_mask = is_swa ? inp->self_attn_mask_swa.raw : inp->self_attn_mask.raw;
    const auto & kv_rows = is_swa ? inp->self_attn_mask_swa.rows : inp->self_attn_mask.rows;

    // [TAG_NO_CACHE_PAD]
    // TODO: if ubatch.equal_seqs() == true, we can split the three tensors below into ubatch.n_seqs_unq streams
    //       but it might not be worth it: https://github.com/ggml-org/llama.cpp/pull/15636
    //assert(!ubatch.equal_seqs() || (k_cur->ne[3] == 1 && k_cur->ne[3] == ubatch.n_seqs_unq));

    ggml_tensor * q = q_cur;
    ggml_tensor * k = k_cur;
    ggml_tensor * v = v_cur;

    // the KV values and the KQ bias are padded with zeros up to the KV dimension of the mask
    const int64_t n_kv_pad = kq_mask->ne[0] - k->ne[2];

    k = ggml_pad(ctx0, k, 0, 0, n_kv_pad, 0);
    v = ggml_pad(ctx0, v, 0, 0, n_kv_pad, 0);

    if (kq_b) {
        kq_b = ggml_pad(ctx0, kq_b, n_kv_pad, 0, 0, 0);
    }

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_mask, kv_rows, kq_b, nullptr, sinks, v_mla, 0, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

static std::unique_ptr<llm_graph_input_attn_kv> build_attn_inp_kv_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_kv_cache_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_attn_kv>(hparams, cparams, mctx_cur);

    {
        GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

        inp->self_k_idxs = mctx_cur->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs = mctx_cur->build_input_v_idxs(ctx0, ubatch);

        inp->self_attn_mask = build_attn_inp_attn_mask(ctx0, mctx_cur, ubatch, cparams);
    }

    inp->self_k_rot = mctx_cur->get_k_rot();
    inp->self_v_rot = mctx_cur->get_v_rot();

    return inp;
}

// Phase 3.4b/3.6: paged-context input builder. Used by both the standalone
// non-hybrid path (build_attn_inp_kv) and the hybrid attn-sub path
// (build_inp_mem_hybrid) when the bound attention cache is paged. Returns
// an input class whose only-populated fields are paged_* + is_paged + mctx_paged.
static std::unique_ptr<llm_graph_input_attn_kv> build_attn_inp_kv_paged_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_kv_cache_paged_context * mctx_paged) {

    auto inp = std::make_unique<llm_graph_input_attn_kv>(hparams, cparams, /*mctx=*/nullptr);
    inp->is_paged   = true;
    inp->mctx_paged = mctx_paged;

    auto * paged_parent = mctx_paged->parent();
    inp->paged_block_table = paged_parent->block_table_tensor();

    // MAD-114: context_lens and q_lens MUST be per-graph, not the persistent
    // tensors on the cache. Hybrid models issue prefill + decode back-to-back
    // and the persistent versions get overwritten by pass-B's prepare while
    // pass-A's late attention layers are still reading them (HIP/RDNA gfx1201
    // doesn't honor same-stream kernel-to-kernel ordering, so a host write
    // can land before pass-A's reads complete). Allocating per-graph in ctx0
    // gives each forward pass its own non-aliasing memory.
    const int64_t n_seq_max = (int64_t) paged_parent->n_seq_max();
    inp->paged_context_lens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_seq_max);
    ggml_set_input(inp->paged_context_lens);
    ggml_set_name(inp->paged_context_lens, "paged_context_lens");

    inp->paged_q_lens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_seq_max);
    ggml_set_input(inp->paged_q_lens);
    ggml_set_name(inp->paged_q_lens, "paged_q_lens");

    // slot_mapping was already per-graph; that's why it never raced.
    const int64_t n_tokens = (int64_t) ubatch.n_tokens;
    inp->paged_slot_mapping = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->paged_slot_mapping);
    ggml_set_name(inp->paged_slot_mapping, "paged_slot_mapping");

    return inp;
}

llm_graph_input_attn_kv * llm_graph_context::build_attn_inp_kv() const {
    // Phase 3.4b: detect paged context and route to the paged input
    // builder. Paged input populates only paged_* fields on the returned
    // class; build_attn dispatches on inp->is_paged.
    if (const auto * mctx_paged = dynamic_cast<const llama_kv_cache_paged_context *>(mctx)) {
        auto inp = build_attn_inp_kv_paged_impl(ctx0, ubatch, hparams, cparams, mctx_paged);
        return (llm_graph_input_attn_kv *) res->add_input(std::move(inp));
    }

    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = build_attn_inp_kv_impl(ctx0, ubatch, hparams, cparams, mctx_cur);

    return (llm_graph_input_attn_kv *) res->add_input(std::move(inp));
}

static void build_attn_scale_kv_inputs(
        ggml_context * ctx,
        const llama_kv_cache_context * mctx,
        ggml_tensor * & k,
        ggml_tensor * & v,
        int32_t il) {
    if (k) {
        if (ggml_tensor * scale = mctx->get_k_scale(il)) {
            k = ggml_div(ctx, k, scale);
        }
    }

    if (v) {
        if (ggml_tensor * scale = mctx->get_v_scale(il)) {
            v = ggml_div(ctx, v, scale);
        }
    }
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla, // TODO: remove
            float     kq_scale,
            int       il) const {
    GGML_ASSERT(v_mla == nullptr);

    // Phase 3.4b: paged dispatch. When the bound memory context was a
    // llama_kv_cache_paged_context, build_attn_inp_kv set is_paged on the
    // input and populated the 4 paged tensors (block_table, context_lens,
    // q_lens, slot_mapping). Wire the scatter + paged_attn call here and
    // return early so the regular non-paged path below is skipped.
    if (inp->is_paged) {
        GGML_UNUSED(kq_b);
        GGML_UNUSED(sinks);

        // The paged kernel reads K/V from the per-layer block-indexed
        // cache. Look up this layer's storage handles via the parent.
        auto * paged_parent = inp->mctx_paged->parent();
        const auto & layer  = paged_parent->layer((uint32_t) il);
        const int    block_size = (int) paged_parent->block_size();
        const int    n_kv_heads = (int) layer.n_kv_heads;

        // 1) Q/K/V need F16 (kernel + cache are F16). Cast post-lora
        //    sources from F32 if needed; ensure contiguity (RoPE returns
        //    a view, the kernel reads a flat offset).
        auto to_f16_cont = [&](ggml_tensor * t) -> ggml_tensor * {
            ggml_tensor * x = t;
            if (x->type != GGML_TYPE_F16) {
                x = ggml_cast(ctx0, x, GGML_TYPE_F16);
            }
            if (!ggml_is_contiguous(x)) {
                x = ggml_cont(ctx0, x);
            }
            return x;
        };
        // Turbo paged kernel quantizes 128-element blocks (QK_TURBO=128); a
        // head_dim < 128 (e.g. LFM2.5 head_dim 64) is smaller than one block,
        // which the kernel rejects. Zero-pad each head to 128 so the proven
        // HS=128 path runs: the turbo WHT identity makes <WHT(Qp),WHT(Kp)> ==
        // <Q,K>, and the padded V dims contribute zero and are sliced off the
        // output below. Mirrors the non-paged turbo path. ggml_pad needs F32,
        // so pad before the F16 cast.
        const bool paged_turbo_pad =
            (layer.k->type == GGML_TYPE_TURBO2_0 ||
             layer.k->type == GGML_TYPE_TURBO3_0 ||
             layer.k->type == GGML_TYPE_TURBO4_0);
        const int64_t paged_orig_head = q_cur->ne[0];
        const bool    paged_pad_head  = paged_turbo_pad && (paged_orig_head % 128 != 0);
        auto pad_head_to_128 = [&](ggml_tensor * t) -> ggml_tensor * {
            const int64_t pad = ((paged_orig_head + 127) / 128) * 128 - paged_orig_head;
            ggml_tensor * x = (t->type == GGML_TYPE_F32) ? t : ggml_cast(ctx0, t, GGML_TYPE_F32);
            return ggml_pad(ctx0, x, pad, 0, 0, 0);
        };
        ggml_tensor * q_cast = to_f16_cont(paged_pad_head ? pad_head_to_128(q_cur) : q_cur);
        ggml_tensor * k_cast = to_f16_cont(paged_pad_head ? pad_head_to_128(k_cur) : k_cur);
        ggml_tensor * v_cast = to_f16_cont(paged_pad_head ? pad_head_to_128(v_cur) : v_cur);

        // 2) Forward-expand the source nodes so they're fully computed
        //    before paged_attn reads them.
        ggml_build_forward_expand(gf, q_cast);
        ggml_build_forward_expand(gf, k_cast);
        ggml_build_forward_expand(gf, v_cast);

        // 3) Fused scatter+attention. The single op writes K_cur/V_cur
        //    into layer.k/layer.v at slot_mapping positions, then runs
        //    attention against the just-written cache — all inside one
        //    kernel separated by intra-block __syncthreads(). Sidesteps
        //    the HIP/RDNA inter-kernel ordering bug (ROCm/hip#3882, #3887)
        //    by eliminating the kernel-to-kernel handoff entirely.
        ggml_tensor * cur = ggml_paged_attn_mt(
            ctx0,
            q_cast, layer.k, layer.v,
            inp->paged_block_table,
            inp->paged_context_lens,
            inp->paged_q_lens,
            k_cast, v_cast,
            inp->paged_slot_mapping,
            block_size, n_kv_heads, kq_scale);
        // MAD-348: thread this graph's true per-seq max q_len into op_params[4].
        // The CUDA flash-decode gate needs the PER-SEQ q_len (the decode kernel
        // processes one seq per block), but only had total_q_tokens on host — a
        // sum-across-seqs over-estimate that forced GQA-4 x par>4 pure decode
        // onto the 24x-slower scalar kernel (mt_paged_attention_kernel). For an
        // equal_seqs ubatch every seq has n_seq_tokens; otherwise n_tokens is a
        // safe upper bound (never under-gates -> no per-block DECODE_MAX_Q
        // overflow). 0 would mean "unset" -> dispatch keeps the old behavior.
        cur->op_params[4] = ubatch.equal_seqs() ? (int32_t) ubatch.n_seq_tokens
                                                : (int32_t) ubatch.n_tokens;
        // MAD-378: op_params[5] (max live context) is populated by
        // update_paged_attn_max_ctx_len() from set_input(), which runs before
        // every execution including on reused graphs. Do NOT query it here at
        // graph-build time — during warmup the paged context is not in a state
        // where that query is safe, and doing so hangs startup (MAD-384).
        // ggml zeroes op_params at creation, and 0 means "unset" -> the
        // dispatcher falls back to the allocated-capacity bound, so a graph
        // that somehow executes without set_input still behaves correctly.
        inp->paged_attn_ops.push_back(cur);
        cb(cur, "kqv_paged_out", il);

        // 5) Cast back to F32 to match the regular path's contract — the
        //    regular build_attn_mha returns F32, and downstream wo
        //    projection (often quantized weight × F32 activation) is
        //    typically wired only for F32 activations.
        cur = ggml_cast(ctx0, cur, GGML_TYPE_F32);

        // Slice the turbo head padding back off (see paged_pad_head above):
        // output mirrors q as [padded_head, n_heads, n_tokens]; keep the first
        // paged_orig_head dims per head.
        if (paged_pad_head) {
            cur = ggml_cont(ctx0, ggml_view_3d(ctx0, cur, paged_orig_head, cur->ne[1], cur->ne[2],
                                               cur->nb[1], cur->nb[2], 0));
        }

        // 6) Reshape to (head_dim*n_heads, n_tokens) for the wo projection.
        const int64_t n_embd_full = q_cur->ne[0] * q_cur->ne[1];
        const int64_t n_tokens    = q_cur->ne[2];
        cur = ggml_reshape_2d(ctx0, ggml_is_contiguous(cur) ? cur : ggml_cont(ctx0, cur), n_embd_full, n_tokens);

        // 6) wo / wo_b post-projection (mirrors the regular path's tail).
        if (wo) {
            cur = build_lora_mm(wo, cur);
        }
        if (wo_b) {
            cur = ggml_add(ctx0, cur, wo_b);
        }
        return cur;
    }

    if (inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
    }

    if (inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    const auto * mctx_cur = inp->mctx;

    build_attn_scale_kv_inputs(ctx0, mctx_cur, k_cur, v_cur, il);

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    ggml_tensor * q = q_cur;
    ggml_tensor * k;
    ggml_tensor * v;

    if (cparams.training) {
        GGML_ASSERT(mctx_cur->get_n_kv() == n_tokens);

        k = k_cur;
        v = v_cur;
    } else {
        {
            const auto & k_idxs = inp->get_k_idxs();
            const auto & v_idxs = inp->get_v_idxs();

            ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
            ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
        }

        k = mctx_cur->get_k(ctx0, il);
        v = mctx_cur->get_v(ctx0, il);
    }

    // TurboQuant pre-rotate-queries: O(d log d) WHT rotation via custom op
    // Q shape: (n_embd_head, n_head, n_tokens)
    // For zero-padded models (head_dim not 128-aligned), pad Q to match padded K dim first.
    if (k->type == GGML_TYPE_TURBO3_0 || k->type == GGML_TYPE_TURBO4_0 || k->type == GGML_TYPE_TURBO2_0) {
        // Pad Q per-head to next multiple of 128 if needed
        if (q->ne[0] % 128 != 0) {
            const int64_t pad = ((q->ne[0] + 127) / 128) * 128 - q->ne[0];
            q = ggml_pad(ctx0, q, pad, 0, 0, 0);
        }
        if (!ggml_is_contiguous(q)) { q = ggml_cont(ctx0, q); }
        ggml_tensor * innerq_scale = mctx_cur->get_turbo_innerq_scale_inv();
        q = ggml_turbo_wht(ctx0, q, 0, 0, innerq_scale);  // 0 = forward, 0 = auto group size from q->ne[0]
    }

    const auto & kq_mask = inp->self_attn_mask.raw;
    const auto & kv_rows = inp->self_attn_mask.rows;

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_mask, kv_rows, kq_b, nullptr, sinks, v_mla, 0, kq_scale, il,
            mctx_cur->get_k_scale(il), mctx_cur->get_v_scale(il));
    cb(cur, "kqv_out", il);

    // TurboQuant: if V was padded, the output has padded dimensions.
    // Extract original V head_dim after inverse WHT (applied inside build_attn_mha).
    if (k->type == GGML_TYPE_TURBO3_0 || k->type == GGML_TYPE_TURBO4_0 || k->type == GGML_TYPE_TURBO2_0) {
        const int64_t orig_v_head = hparams.n_embd_head_v(il);
        // cur is 2D: (n_embd_head * n_head, n_tokens) after build_attn_mha
        const int64_t padded_v_head = v->ne[0];
        if (padded_v_head != orig_v_head) {
            // Reshape to 4D, extract original head_dim, reshape back to 2D
            // turbo zero-padded V: build_attn_mha output has one V vector per QUERY head
            // (n_head, not n_head_kv), so derive the head count from cur. Using n_head_kv
            // breaks GQA models (e.g. LFM2.5: 32 q-heads vs 8 kv-heads, head_dim 64).
            const int64_t n_head_v = cur->ne[0] / padded_v_head;
            const int64_t n_tokens_cur = cur->ne[1];
            cur = ggml_reshape_3d(ctx0, cur, padded_v_head, n_head_v, n_tokens_cur);
            // ggml_view_3d to extract first orig_v_head elements per head
            cur = ggml_view_3d(ctx0, cur, orig_v_head, n_head_v, n_tokens_cur,
                               cur->nb[1], cur->nb[2], 0);
            cur = ggml_cont(ctx0, cur);
            cur = ggml_reshape_2d(ctx0, cur, orig_v_head * n_head_v, n_tokens_cur);
        }
    }

    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    if (wo) {
        cur = build_lora_mm(wo, cur);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

static std::unique_ptr<llm_graph_input_attn_k> build_attn_inp_k_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_kv_cache_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_attn_k>(hparams, cparams, mctx_cur);

    {
        GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

        inp->self_k_idxs = mctx_cur->build_input_k_idxs(ctx0, ubatch);

        inp->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, mctx_cur, ubatch, cparams);
    }

    return inp;
}

llm_graph_input_attn_k * llm_graph_context::build_attn_inp_k() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = build_attn_inp_k_impl(ctx0, ubatch, hparams, cparams, mctx_cur);

    return (llm_graph_input_attn_k *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_k * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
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

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    const auto & kq_mask = inp->self_attn_mask.raw;
    const auto & kv_rows = inp->self_attn_mask.rows;

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = ggml_view_4d(ctx0, k, v_cur->ne[0], k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

    // TurboQuant: pre-rotate Q for K-only (MLA) attention
    // For zero-padded models, pad Q to match padded K dim first.
    if (k->type == GGML_TYPE_TURBO3_0 || k->type == GGML_TYPE_TURBO4_0 || k->type == GGML_TYPE_TURBO2_0) {
        // Pad Q per-head to next multiple of 128 if needed
        if (q->ne[0] % 128 != 0) {
            const int64_t pad = ((q->ne[0] + 127) / 128) * 128 - q->ne[0];
            q = ggml_pad(ctx0, q, pad, 0, 0, 0);
        }
        if (!ggml_is_contiguous(q)) { q = ggml_cont(ctx0, q); }
        ggml_tensor * innerq_scale = mctx_cur->get_turbo_innerq_scale_inv();
        q = ggml_turbo_wht(ctx0, q, 0, 0, innerq_scale);  // 0 = forward, 0 = auto group size
    }

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_mask, kv_rows, kq_b, nullptr, sinks, v_mla, 0, kq_scale, il);
    cb(cur, "kqv_out", il);

    // TurboQuant: if V was padded (MLA: V is view of K, may have padded dim),
    // extract original V head_dim after inverse WHT.
    if (k->type == GGML_TYPE_TURBO3_0 || k->type == GGML_TYPE_TURBO4_0 || k->type == GGML_TYPE_TURBO2_0) {
        const int64_t orig_v_head = v_cur->ne[0];  // original V head_dim from model
        const int64_t padded_v_head = v->ne[0];     // padded V head_dim in cache
        if (padded_v_head != orig_v_head) {
            // cur is 2D: (padded_v_head * n_head, n_tokens) after build_attn_mha
            // turbo zero-padded V: build_attn_mha output has one V vector per QUERY head
            // (n_head, not n_head_kv), so derive the head count from cur. Using n_head_kv
            // breaks GQA models (e.g. LFM2.5: 32 q-heads vs 8 kv-heads, head_dim 64).
            const int64_t n_head_v = cur->ne[0] / padded_v_head;
            const int64_t n_tokens_cur = cur->ne[1];
            cur = ggml_reshape_3d(ctx0, cur, padded_v_head, n_head_v, n_tokens_cur);
            cur = ggml_view_3d(ctx0, cur, orig_v_head, n_head_v, n_tokens_cur,
                               cur->nb[1], cur->nb[2], 0);
            cur = ggml_cont(ctx0, cur);
            cur = ggml_reshape_2d(ctx0, cur, orig_v_head * n_head_v, n_tokens_cur);
        }
    }

    if (wo) {
        cur = build_lora_mm(wo, cur);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_fused_top_k_mask(
        ggml_tensor * kq_mask,
        ggml_tensor * top_k,
                int   il) const {
    top_k = ggml_reshape_4d(ctx0, top_k, top_k->ne[0], kq_mask->ne[1], kq_mask->ne[2], kq_mask->ne[3]);

    ggml_tensor * cur = ggml_top_k_mask(ctx0, kq_mask, top_k, nullptr, nullptr, nullptr);
    res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, cur, il});

    return cur;
}

ggml_tensor * llm_graph_context::build_top_k_mask(
        ggml_tensor * kq_mask,
        ggml_tensor * top_k,
                int   il) const {
    if (cparams.fused_top_k_mask) {
        return build_fused_top_k_mask(kq_mask, top_k, il);
    }

    // prepare new kq mask - starts filled with -INFINITY
    ggml_tensor * kq_mask_all = ggml_fill(ctx0, kq_mask, -INFINITY);

    // reshape KQ mask into tensor with rows of size 1:
    // [n_kv, n_batch, 1, n_stream] -> [1, n_kv, n_batch, n_stream]
    kq_mask_all = ggml_view_4d(ctx0, kq_mask_all, 1, kq_mask_all->ne[0], kq_mask_all->ne[1], kq_mask_all->ne[3], kq_mask_all->nb[0], kq_mask_all->nb[1], kq_mask_all->nb[2], 0);

    // reshape top_k indices: [n_top_k, n_batch, 1, n_stream] -> [n_top_k, n_batch, n_stream, 1]
    ggml_tensor * top_k_3d = ggml_view_4d(ctx0, top_k, top_k->ne[0], top_k->ne[1], top_k->ne[3], 1, top_k->nb[1], top_k->nb[2], top_k->ne[3]*top_k->nb[3], 0);

    // prepare zero-filled tensor with rows of size 1: [1, n_top_k, n_batch, n_stream]
    // this will be our source of zero values for unmasking top k mask elements
    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, top_k_3d->ne[0], top_k_3d->ne[1], top_k_3d->ne[2]);
    zeros = ggml_fill(ctx0, zeros, 0.0f);

    // modify KQ mask by unmasking elements that are in top_k indices
    // ggml_set_rows([1, n_kv, n_batch, n_stream], [1, n_top_k, n_batch, n_stream], [n_top_k, n_batch, n_stream, 1])
    ggml_tensor * kq_mask_top_k = ggml_set_rows(ctx0, kq_mask_all, zeros, top_k_3d);

    // reshape to restore the original shape of KQ mask:
    // [1, n_kv, n_batch, n_stream] -> [n_kv, n_batch, 1, n_stream]
    kq_mask_top_k = ggml_view_4d(ctx0, kq_mask_top_k, kq_mask_top_k->ne[1], kq_mask_top_k->ne[2], 1, kq_mask_top_k->ne[3], kq_mask_top_k->nb[2], kq_mask_top_k->nb[3], kq_mask_top_k->nb[3], 0);

    // combine with the original kq mask
    return ggml_add(ctx0, kq_mask_top_k, kq_mask);
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_k_dsa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
        ggml_tensor * top_k,
            float     kq_scale,
            int       il) const {
    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);

    if (v_cur) {
        ggml_build_forward_expand(gf, v_cur);
    }

    if (k_cur) {
        ggml_build_forward_expand(gf, k_cur);
    }

    const auto * mctx_cur = inp->mctx->get_mla();

    // store to KV cache
    // note: k_cur is null for layers that reuse the KV cache of another layer
    if (k_cur) {
        const auto & k_idxs = inp->get_k_idxs_mla();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    // top_k indexes the cells, and the indexer mask of the same type is built the same way
    // let's use it, so when no other layer reads the MLA mask is not allocated
    ggml_tensor * kq_mask = inp->self_attn_mask_mla.raw;
    if (inp->self_attn_mask_lid.raw->type == kq_mask->type) {
        kq_mask = inp->self_attn_mask_lid.raw;
    }

    ggml_tensor * kq_mask_top_k = build_top_k_mask(kq_mask, top_k, il);

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);

    // MLA: V is a view of the first n_embd_v elements of K
    const int64_t n_embd_v = v_cur ? v_cur->ne[0] : v_mla->ne[0];
    ggml_tensor * v = ggml_view_4d(ctx0, k, n_embd_v, k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_mask_top_k, nullptr, kq_b, nullptr, sinks, v_mla, top_k->ne[0], kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

// the iswa build_attn with the KQ mask and kv_rows given by the caller, which has to keep them in sync
static ggml_tensor * build_attn_iswa_impl(
        const llm_graph_context & gctx,
        llm_graph_input_attn_kv_iswa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_mask,
        ggml_tensor * kv_rows,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il,
        ggml_tensor * bias = nullptr,
        ggml_tensor * bias_idxs = nullptr) {
    ggml_context * ctx0 = gctx.ctx0;
    ggml_cgraph  * gf   = gctx.gf;

    const auto & hparams = gctx.hparams;
    const auto & cparams = gctx.cparams;

    const bool is_swa = hparams.is_swa(il);

    auto * k_rot = is_swa ? inp->self_k_rot_swa[il] : inp->self_k_rot[il];
    auto * v_rot = is_swa ? inp->self_v_rot_swa[il] : inp->self_v_rot[il];

    if (k_rot) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, k_rot);
        if (k_cur) {
            k_cur = llama_mul_mat_hadamard(ctx0, k_cur, k_rot);
        }
    }
    if (v_rot) {
        if (v_cur) {
            v_cur = llama_mul_mat_hadamard(ctx0, v_cur, v_rot);
        }
    }

    const auto * mctx_iswa = inp->mctx;
    const auto * mctx_cur = is_swa ? mctx_iswa->get_swa() : mctx_iswa->get_base();

    build_attn_scale_kv_inputs(ctx0, mctx_cur, k_cur, v_cur, il);

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);

    if (k_cur) {
        ggml_build_forward_expand(gf, k_cur);
    }

    if (v_cur) {
        ggml_build_forward_expand(gf, v_cur);
    }

    // whole seq fits into batch in training mode
    const bool use_kv_cur = cparams.training && k_cur && v_cur;
    if (use_kv_cur) {
        GGML_ASSERT(mctx_cur->get_n_kv() == gctx.n_tokens);
    }

    const bool store_kv = !use_kv_cur || hparams.n_layer_kv_from_start >= 0;

    // optionally store to KV cache
    if (store_kv && k_cur) {
        const auto & k_idxs = is_swa ? inp->get_k_idxs_swa() : inp->get_k_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    if (store_kv && v_cur) {
        const auto & v_idxs = is_swa ? inp->get_v_idxs_swa() : inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k = use_kv_cur ? k_cur : mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = use_kv_cur ? v_cur : mctx_cur->get_v(ctx0, il);

    // TurboQuant: pre-rotate Q for ISWA attention (pad to 128-aligned if needed)
    if (k->type == GGML_TYPE_TURBO3_0 || k->type == GGML_TYPE_TURBO4_0 || k->type == GGML_TYPE_TURBO2_0) {
        if (q->ne[0] % 128 != 0) {
            const int64_t pad = ((q->ne[0] + 127) / 128) * 128 - q->ne[0];
            q = ggml_pad(ctx0, q, pad, 0, 0, 0);
        }
        if (!ggml_is_contiguous(q)) { q = ggml_cont(ctx0, q); }
        ggml_tensor * innerq_scale = mctx_cur->get_turbo_innerq_scale_inv();
        q = ggml_turbo_wht(ctx0, q, 0, 0, innerq_scale);
    }

    ggml_tensor * cur = gctx.build_attn_mha(q, k, v, kq_mask, kv_rows, bias, bias_idxs, sinks, v_mla, 0, kq_scale, il,
            mctx_cur->get_k_scale(il), mctx_cur->get_v_scale(il));
    gctx.cb(cur, "kqv_out", il);

    // TurboQuant: if V was padded, extract original V head_dim after inverse WHT
    if (k->type == GGML_TYPE_TURBO3_0 || k->type == GGML_TYPE_TURBO4_0 || k->type == GGML_TYPE_TURBO2_0) {
        const int64_t orig_v_head = hparams.n_embd_head_v(il);
        const int64_t padded_v_head = v->ne[0];
        if (padded_v_head != orig_v_head) {
            // turbo zero-padded V: build_attn_mha output has one V vector per QUERY head
            // (n_head, not n_head_kv), so derive the head count from cur. Using n_head_kv
            // breaks GQA models (e.g. LFM2.5: 32 q-heads vs 8 kv-heads, head_dim 64).
            const int64_t n_head_v = cur->ne[0] / padded_v_head;
            const int64_t n_tokens_cur = cur->ne[1];
            cur = ggml_reshape_3d(ctx0, cur, padded_v_head, n_head_v, n_tokens_cur);
            cur = ggml_view_3d(ctx0, cur, orig_v_head, n_head_v, n_tokens_cur,
                               cur->nb[1], cur->nb[2], 0);
            cur = ggml_cont(ctx0, cur);
            cur = ggml_reshape_2d(ctx0, cur, orig_v_head * n_head_v, n_tokens_cur);
        }
    }

    if (v_rot) {
        cur = llama_mul_mat_hadamard(ctx0, cur, v_rot);
    }

    if (wo) {
        cur = gctx.build_lora_mm(wo, cur);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_kv_iswa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    const bool is_swa = hparams.is_swa(il);

    const auto & kq_mask = is_swa ? inp->self_attn_mask_swa.raw  : inp->self_attn_mask.raw;
    const auto & kv_rows = is_swa ? inp->self_attn_mask_swa.rows : inp->self_attn_mask.rows;

    return build_attn_iswa_impl(*this, inp, wo, wo_b, q_cur, k_cur, v_cur, kq_mask, kv_rows, sinks, v_mla, kq_scale, il, kq_b, nullptr);
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_k_iswa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    const bool is_swa = hparams.is_swa(il);

    auto * k_rot = is_swa ? inp->self_k_rot_swa[il] : inp->self_k_rot[il];

    if (k_rot) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, k_rot);
        if (k_cur) {
            k_cur = llama_mul_mat_hadamard(ctx0, k_cur, k_rot);
        }
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);

    if (k_cur) {
        ggml_build_forward_expand(gf, k_cur);
    }

    const auto * mctx_iswa = inp->mctx;
    const auto * mctx_cur = is_swa ? mctx_iswa->get_swa() : mctx_iswa->get_base();

    // optionally store to KV cache
    if (k_cur) {
        const auto & k_idxs = is_swa ? inp->get_k_idxs_swa() : inp->get_k_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    const auto & kq_mask = is_swa ? inp->self_attn_mask_swa.raw : inp->self_attn_mask.raw;
    const auto & kv_rows = is_swa ? inp->self_attn_mask_swa.rows : inp->self_attn_mask.rows;

    // MLA-style attention: the cached K is used as V
    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = ggml_view_4d(ctx0, k, v_cur->ne[0], k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_mask, kv_rows, kq_b, nullptr, sinks, v_mla, 0, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (k_rot) {
        cur = llama_mul_mat_hadamard(ctx0, cur, k_rot);
    }

    if (wo) {
        cur = build_lora_mm(wo, cur);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

llm_graph_input_attn_cross * llm_graph_context::build_attn_inp_cross() const {
    auto inp = std::make_unique<llm_graph_input_attn_cross>(cross);

    const int32_t n_enc = !cross->v_embd.empty() ? cross->n_enc : hparams.n_ctx_train;

    // flash attention requires an f16 mask
    const auto type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    inp->cross_attn_mask.raw = ggml_new_tensor_4d(ctx0, type_mask, n_enc, n_tokens, 1, 1);
    ggml_set_input(inp->cross_attn_mask.raw);

    return (llm_graph_input_attn_cross *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_cross * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, k_cur);
    ggml_build_forward_expand(gf, v_cur);

    const auto & kq_mask = inp->cross_attn_mask.raw;
    const auto & kv_rows = inp->cross_attn_mask.rows;

    ggml_tensor * q = q_cur;
    ggml_tensor * k = k_cur;
    ggml_tensor * v = v_cur;

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_mask, kv_rows, kq_b, nullptr, sinks, v_mla, 0, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

static std::unique_ptr<llm_graph_input_attn_k_dsa> build_attn_inp_k_dsa_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_kv_cache_dsa_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_attn_k_dsa>(hparams, cparams, mctx_cur);

    {
        inp->self_k_idxs_mla = mctx_cur->get_mla()->build_input_k_idxs(ctx0, ubatch);

        inp->self_attn_mask_mla.raw = build_attn_inp_kq_mask(ctx0, mctx_cur->get_mla(), ubatch, cparams);
    }

    {
        inp->self_k_idxs_lid = mctx_cur->get_lid()->build_input_k_idxs(ctx0, ubatch);

        inp->self_attn_mask_lid.raw = build_attn_inp_kq_mask(ctx0, mctx_cur->get_lid(), ubatch, cparams, true);

        inp->self_k_rot_lid = mctx_cur->get_lid()->get_k_rot();
    }

    return inp;
}

llm_graph_input_attn_k_dsa * llm_graph_context::build_attn_inp_k_dsa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_dsa_context *>(mctx);

    auto inp = build_attn_inp_k_dsa_impl(ctx0, ubatch, hparams, cparams, mctx_cur);

    return (llm_graph_input_attn_k_dsa *) res->add_input(std::move(inp));
}

llm_graph_input_attn_k_dsa_iswa * llm_graph_context::build_attn_inp_k_dsa_iswa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_dsa_iswa_context *>(mctx);

    auto inp_dsa = build_attn_inp_k_dsa_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_dsa());

    // build_attn_inp_k_impl rejects SWA caches, so construct the input directly
    auto inp_swa = std::make_unique<llm_graph_input_attn_k>(hparams, cparams, mctx_cur->get_swa());

    inp_swa->self_k_idxs = mctx_cur->get_swa()->build_input_k_idxs(ctx0, ubatch);

    inp_swa->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, mctx_cur->get_swa(), ubatch, cparams);

    auto inp = std::make_unique<llm_graph_input_attn_k_dsa_iswa>(std::move(inp_dsa), std::move(inp_swa), mctx_cur);

    return (llm_graph_input_attn_k_dsa_iswa *) res->add_input(std::move(inp));
}

llm_graph_input_attn_kv_msa * llm_graph_context::build_attn_inp_kv_msa(bool msa_enabled) const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_msa_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_attn_kv_msa>(hparams, cparams, mctx_cur);

    const auto * mctx_base = mctx_cur->get_base();
    const auto * mctx_idx  = mctx_cur->get_idx();

    {
        GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

        inp->self_k_idxs = mctx_base->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs = mctx_base->build_input_v_idxs(ctx0, ubatch);

        inp->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, mctx_base, ubatch, cparams);
    }

    inp->self_k_rot = mctx_base->get_k_rot();
    inp->self_v_rot = mctx_base->get_v_rot();

    if (msa_enabled) {
        inp->self_k_idxs_idx = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    }

    return (llm_graph_input_attn_kv_msa *) res->add_input(std::move(inp));
}

// TODO: maybe separate the inner implementation into a separate function
//       like with the non-sliding window equivalent
//       once sliding-window hybrid caches are a thing.
llm_graph_input_attn_kv_iswa * llm_graph_context::build_attn_inp_kv_iswa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_iswa_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, mctx_cur);

    {
        inp->self_k_idxs = mctx_cur->get_base()->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs = mctx_cur->get_base()->build_input_v_idxs(ctx0, ubatch);

        inp->self_attn_mask = build_attn_inp_attn_mask(ctx0, mctx_cur->get_base(), ubatch, cparams);
    }

    {
        GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache for non-SWA");

        inp->self_k_idxs_swa = mctx_cur->get_swa()->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs_swa = mctx_cur->get_swa()->build_input_v_idxs(ctx0, ubatch);

        inp->self_attn_mask_swa = build_attn_inp_attn_mask(ctx0, mctx_cur->get_swa(), ubatch, cparams);
    }

    inp->self_k_rot = mctx_cur->get_base()->get_k_rot();
    inp->self_v_rot = mctx_cur->get_base()->get_v_rot();

    inp->self_k_rot_swa = mctx_cur->get_swa()->get_k_rot();
    inp->self_v_rot_swa = mctx_cur->get_swa()->get_v_rot();

    return (llm_graph_input_attn_kv_iswa *) res->add_input(std::move(inp));
}

llm_graph_input_attn_k_iswa * llm_graph_context::build_attn_inp_k_iswa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_iswa_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_attn_k_iswa>(hparams, cparams, mctx_cur);

    {
        inp->self_k_idxs = mctx_cur->get_base()->build_input_k_idxs(ctx0, ubatch);

        inp->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, mctx_cur->get_base(), ubatch, cparams);
    }

    {
        GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache for non-SWA");

        inp->self_k_idxs_swa = mctx_cur->get_swa()->build_input_k_idxs(ctx0, ubatch);

        inp->self_attn_mask_swa.raw = build_attn_inp_kq_mask(ctx0, mctx_cur->get_swa(), ubatch, cparams);
    }

    inp->self_k_rot = mctx_cur->get_base()->get_k_rot();

    inp->self_k_rot_swa = mctx_cur->get_swa()->get_k_rot();

    return (llm_graph_input_attn_k_iswa *) res->add_input(std::move(inp));
}

llm_graph_input_dsv4 * llm_graph_context::build_inp_dsv4() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_dsv4_context *>(mctx);
    const auto * raw_ctx  = mctx_cur->get_raw();

    auto inp_raw = std::make_unique<llm_graph_input_dsv4_raw>(cparams, raw_ctx);

    const int64_t n_stream = mctx_cur->get_csa_plan(ubatch).n_stream;

    GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "DSV4 expects SWA raw cache");

    inp_raw->self_k_idxs = raw_ctx->build_input_k_idxs(ctx0, ubatch);
    inp_raw->self_attn_mask.raw = dsv4_build_raw_kq_mask(ctx0, raw_ctx, ubatch, cparams, n_stream);

    inp_raw->self_k_rot = raw_ctx->get_k_rot();
    auto inp = std::make_unique<llm_graph_input_dsv4>(cparams, std::move(inp_raw), mctx_cur);

    dsv4_build_comp_inputs(ctx0, inp->inp_csa, mctx_cur->get_csa_plan(ubatch), "csa", "", cparams, n_stream);
    dsv4_build_comp_inputs(ctx0, inp->inp_hca, mctx_cur->get_hca_plan(ubatch), "hca", "", cparams, n_stream);
    dsv4_build_comp_inputs(ctx0, inp->inp_lid, mctx_cur->get_lid_plan(ubatch), "lid", "", cparams, n_stream);
    inp->inp_csa.k_rot = mctx_cur->get_csa()->get_k_rot();
    inp->inp_hca.k_rot = mctx_cur->get_hca()->get_k_rot();
    inp->inp_lid.k_rot = mctx_cur->get_lid()->get_k_rot();

    return (llm_graph_input_dsv4 *) res->add_input(std::move(inp));
}

uint32_t llm_graph_input_rs::lane_head() const {
    return mctx->get_head() + seq0;
}

// decode sequence lanes: head row, sequence count and zero row of the lane window (identity when unset)
static uint32_t rs_lane_head(const llm_graph_input_rs * inp) {
    return inp->lane_active() ? inp->lane_head() : inp->mctx->get_head();
}

static void rs_lane_check_seqs(const llm_graph_input_rs * inp, int64_t n_seqs) {
    GGML_ASSERT(!inp->lane_active() || n_seqs == (int64_t) inp->nseq);
}

// the lane's rows are the whole of its window: an extra copy row (n_rs > nseq) belongs to no lane
static uint32_t rs_lane_n_rs(const llm_graph_input_rs * inp, uint32_t n_rs) {
    if (!inp->lane_active()) {
        return n_rs;
    }
    // n_rs is the whole ubatch's count; the seq-lane gate (lane_safe) guarantees it equals the ubatch's sequence
    // count, so the lane's window [seq0, seq0+nseq) lies inside it and the lane owns exactly nseq rows.
    GGML_ASSERT(inp->seq0 + inp->nseq <= n_rs && "decode sequence lanes: lane window outside the ubatch rows");
    return inp->nseq;
}

// rs_z only when it is a row of the lane window, otherwise another lane clears it
static int32_t rs_lane_zero(const llm_graph_input_rs * inp, int32_t rs_z) {
    if (!inp->lane_active() || rs_z < 0) {
        return rs_z;
    }
    const uint32_t h = inp->lane_head();
    return ((uint32_t) rs_z >= h && (uint32_t) rs_z < h + inp->nseq) ? rs_z : -1;
}

ggml_tensor * llm_graph_context::build_rs(
        ggml_tensor * s,
        ggml_tensor * state_copy,
        ggml_tensor * state_copy_main,
            int32_t   state_size,
            int32_t   n_seqs,
           uint32_t   n_rs,
           uint32_t   rs_head,
           uint32_t   rs_size,
            int32_t   rs_zero,
        const llm_graph_get_rows_fn & get_state_rows) const {

    GGML_UNUSED(rs_size);
    ggml_tensor * states = ggml_reshape_2d(ctx0, s, state_size, s->ne[1]);

    // Clear a single state which will then be copied to the other cleared states.
    // Note that this is a no-op when the view is zero-sized.
    ggml_tensor * state_zero = ggml_view_1d(ctx0, states, state_size*(rs_zero >= 0), rs_zero*states->nb[1]*(rs_zero >= 0));
    ggml_build_forward_expand(gf, ggml_fill_inplace(ctx0, state_zero, 0.0f));

    // copy states
    // NOTE: assuming the copy destinations are ALL contained between rs_head and rs_head + n_rs
    // one gather of the states i0..n_rs (ubatch states then extra states), sized by n_rs so the reserve covers every split
    // {state_size, rs_size} -> {state_size, n_rs - i0}
    const int64_t i0 = n_rs - state_copy->ne[0];

    ggml_tensor * states_all = ggml_get_rows(ctx0, states, state_copy);

    ggml_tensor * output_states = get_state_rows ?
        get_state_rows(ctx0, states, state_copy_main) :
        ggml_view_2d(ctx0, states_all, state_size, n_seqs, states_all->nb[1], 0);
    ggml_build_forward_expand(gf, output_states);

    // copy extra states which won't be changed further (between n_seqs and n_rs)
    ggml_tensor * states_extra = ggml_view_2d(ctx0, states_all, state_size, n_rs - n_seqs, states_all->nb[1], (n_seqs - i0)*states_all->nb[1]);
    ggml_build_forward_expand(gf,
        ggml_cpy(ctx0,
            states_extra,
            ggml_view_2d(ctx0, s, state_size, (n_rs - n_seqs), s->nb[1], (rs_head + n_seqs)*s->nb[1])));

    return output_states;
}

static std::unique_ptr<llm_graph_input_rs> build_rs_inp_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_memory_recurrent_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_rs>(mctx_cur);

    const int64_t n_rs   = mctx_cur->get_n_rs();
    const int64_t n_seqs = ubatch.n_seqs;

    inp->s_copy = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_rs);
    ggml_set_input(inp->s_copy);
    ggml_set_name(inp->s_copy, "rs_s_copy");

    inp->s_copy_main = ggml_view_1d(ctx0, inp->s_copy, n_seqs, 0);
    inp->s_copy_tail = ggml_view_1d(ctx0, inp->s_copy, n_rs - 1, inp->s_copy->nb[0]);

    if (mctx_cur->gdn_replay()) {
        inp->s_copy_s = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_rs);
        ggml_set_input(inp->s_copy_s);
        ggml_set_name(inp->s_copy_s, "rs_s_copy_gdn");
        inp->s_copy_s_main = ggml_view_1d(ctx0, inp->s_copy_s, n_seqs, 0);

        inp->n_replay = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_seqs);
        ggml_set_input(inp->n_replay);
        ggml_set_name(inp->n_replay, "rs_gdn_n_replay");

        inp->gdn_log_idx = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_seqs * (mctx_cur->get_n_rs_seq() + 1));
        ggml_set_input(inp->gdn_log_idx);
        ggml_set_name(inp->gdn_log_idx, "rs_gdn_log_idx");
    }

    inp->head = mctx_cur->get_head();
    inp->rs_z = mctx_cur->get_rs_z();
    inp->s_in_place = mctx_cur->states_in_place(n_seqs, ubatch.n_seq_tokens);
    inp->s_gdn_in_place = mctx_cur->gdn_states_in_place(n_seqs, ubatch.n_seq_tokens);

    inp->has_rep = mctx_cur->get_rs_replay();
    if (inp->has_rep) {
        // the widest conv window of the model: the delta-net conv, or the PLE n-gram conv (qwen4exp)
        const int64_t n_conv_r = hparams.ssm_d_conv - 1;
        const int64_t n_conv_p = hparams.ple_conv_state() > 0 ? (int64_t) (hparams.ple_conv_kernel - 1)*hparams.ple_ngram_size : 0;

        inp->n_conv = std::max(n_conv_r, n_conv_p);
        inp->n_pend = cparams.n_rs_seq + 1;

        inp->rep_cols = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, inp->n_conv, n_seqs);
        ggml_set_input(inp->rep_cols);
        ggml_set_name(inp->rep_cols, "rs_rep_cols");

        const auto win = [&](int64_t n) {
            return n == inp->n_conv ? inp->rep_cols : ggml_view_2d(ctx0, inp->rep_cols, n, n_seqs, inp->rep_cols->nb[1], 0);
        };

        inp->rep_cols_r = win(n_conv_r);
        inp->rep_cols_p = n_conv_p > 0 ? win(n_conv_p) : nullptr;

        inp->rep_n = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_seqs);
        ggml_set_input(inp->rep_n);
        ggml_set_name(inp->rep_n, "rs_rep_n");
    }

    return inp;
}

llm_graph_input_rs * llm_graph_context::build_rs_inp() const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    auto inp = build_rs_inp_impl(ctx0, ubatch, hparams, cparams, mctx_cur);

    return (llm_graph_input_rs *) res->add_input(std::move(inp));
}

// LLAMA_RS_IN_PLACE_CONV=0: keep gathering the conv state (the delta-net state stays in place)
static bool in_place_conv_enabled() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_RS_IN_PLACE_CONV");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

ggml_tensor * llm_graph_context::build_rs(
        llm_graph_input_rs * inp,
        ggml_tensor * s,
            int32_t   state_size,
            int32_t   n_seqs,
        const llm_graph_get_rows_fn & get_state_rows) const {
    const auto * kv_state = inp->mctx;

    rs_lane_check_seqs(inp, n_seqs);

    // under LLAMA_GDN_REPLAY this is group 0 (the newest state) at the head row, which lane A wrote
    if (rs_read_head && !get_state_rows) {
        GGML_ASSERT(n_seqs == 1 && (inp->lane_active() ? inp->nseq : kv_state->get_n_rs()) == 1 && "WP_SPINE_ROW_GROUPS: lane B needs a single sequence");
        ggml_tensor * states = ggml_reshape_2d(ctx0, s, state_size, s->ne[1]);
        return ggml_view_2d(ctx0, states, state_size, n_seqs, states->nb[1], rs_lane_head(inp)*states->nb[1]);
    }

    // LLAMA_GDN_REPLAY: the delta-net state cache (cache_s_l*) is gathered through its own rows
    if (inp->s_copy_s != nullptr && !get_state_rows && strncmp(s->name, "cache_s_l", 9) == 0) {
        if (inp->s_gdn_in_place) {
            // the delta-net op reads row s_copy_s[i] of the cache itself (see build_recurrent_attn_replay);
            // this view only carries the shape. The zero row is still cleared first, in graph order.
            ggml_tensor * states = ggml_reshape_2d(ctx0, s, state_size, s->ne[1]);
            const int32_t rs_zero = rs_lane_zero(inp, kv_state->get_rs_z());
            ggml_tensor * state_zero = ggml_view_1d(ctx0, states, state_size*(rs_zero >= 0), rs_zero*states->nb[1]*(rs_zero >= 0));
            ggml_build_forward_expand(gf, ggml_scale_inplace(ctx0, state_zero, 0));
            return ggml_view_2d(ctx0, states, state_size, n_seqs, states->nb[1], rs_lane_head(inp)*states->nb[1]);
        }
        return build_rs_gdn_state(inp, s, state_size, n_seqs);
    }

    // every ubatch seq already sits in its own cell: hand the delta-net kernel the cache rows directly
    // instead of gathering n_seqs full states into a temporary (the kernel reads each state element
    // before writing it back to the same place). The zero row is still cleared first, in graph order.
    // the conv state (cache_r_l*) too: ggml-cuda's concat-elided conv reads each channel's window before it
    // writes that channel's new state back to the same row (the fused decode conv-state write)
    if (inp->s_in_place && !get_state_rows &&
        (strncmp(s->name, "cache_s_l", 9) == 0 || (strncmp(s->name, "cache_r_l", 9) == 0 && in_place_conv_enabled()))) {
        ggml_tensor * states = ggml_reshape_2d(ctx0, s, state_size, s->ne[1]);
        const int32_t rs_zero = rs_lane_zero(inp, kv_state->get_rs_z());
        ggml_tensor * state_zero = ggml_view_1d(ctx0, states, state_size*(rs_zero >= 0), rs_zero*states->nb[1]*(rs_zero >= 0));
        ggml_build_forward_expand(gf, ggml_scale_inplace(ctx0, state_zero, 0));
        return ggml_view_2d(ctx0, states, state_size, n_seqs, states->nb[1], rs_lane_head(inp)*states->nb[1]);
    }

    // a custom getter reads the states of the ubatch straight from the cache, so the gather skips the first
    // state: it still holds the n_rs - n_seqs extra states and copies no state of a single sequence ubatch
    // (s_copy_tail is sized for the whole ubatch, so the custom getter is not lane-correct)
    GGML_ASSERT(!(inp->lane_active() && get_state_rows) && "decode sequence lanes: custom state getter not supported");
    ggml_tensor * state_copy = get_state_rows ? inp->s_copy_tail : inp->s_copy;

    return build_rs(s, state_copy, inp->s_copy_main, state_size, n_seqs,
                    rs_lane_n_rs(inp, kv_state->get_n_rs()), rs_lane_head(inp), kv_state->get_size(),
                    rs_lane_zero(inp, kv_state->get_rs_z()),
                    get_state_rows);
}

ggml_tensor * llm_graph_context::build_rs_gdn_state(
        llm_graph_input_rs * inp,
        ggml_tensor * s,
            int32_t   state_size,
            int32_t   n_seqs) const {
    GGML_ASSERT(inp->s_copy_s != nullptr);
    const auto * kv_state = inp->mctx;

    rs_lane_check_seqs(inp, n_seqs);

    return build_rs(s, inp->s_copy_s, inp->s_copy_s_main, state_size, n_seqs,
                    rs_lane_n_rs(inp, kv_state->get_n_rs()), rs_lane_head(inp), kv_state->get_size(),
                    rs_lane_zero(inp, kv_state->get_rs_z()),
                    nullptr);
}

void llm_graph_context::build_conv_state_store(
        llm_graph_input_rs * inp,
        ggml_tensor * s,
        ggml_tensor * conv_x,
            int64_t   n_cols,
             size_t   offs) const {
    const auto * mctx_cur = inp->mctx;

    const int64_t n        = conv_x->ne[0] - n_cols; // n_seq_tokens
    const int64_t channels = conv_x->ne[1];
    const int64_t n_seqs   = conv_x->ne[2];

    rs_lane_check_seqs(inp, n_seqs);

    const size_t row_size  = s->nb[1];
    const size_t cell_offs = rs_lane_head(inp)*row_size + offs;

    if (cparams.n_rs_seq == 0) {
        ggml_tensor * last = ggml_view_3d(ctx0, conv_x,
                n_cols, channels, n_seqs,
                conv_x->nb[1], conv_x->nb[2],
                ggml_row_size(conv_x->type, n));

        ggml_tensor * cell = ggml_view_2d(ctx0, s,
                n_cols*channels, n_seqs,
                row_size, cell_offs);

        ggml_build_forward_expand(gf, ggml_cpy(ctx0, last, cell));
        return;
    }

    // [TAG_RECURRENT_ROLLBACK_SPLITS]
    // this logic assumes that the last (n_rs_seq + 1) tokens of a sequence in a batch are inside
    //   the same ubatch, which `split_equal()` guarantees via its n_keep_tail argument
    // a rollback of k tokens reads slot k, and the memory allows k < n only (see rs_max), so slots from n on are left unwritten
    const int64_t K  = (int64_t) cparams.n_rs_seq + 1;
    const int64_t Kw = std::min(n, K);

    // each conv layer builds its own slot order {K-1, ..., 0}, on the device of the layer, and takes its tail
    // {Kw-1, ..., 0}; the size K never depends on the ubatch, so the reserved graph covers them all
    ggml_tensor * s_slot_rev = ggml_arange(ctx0, 0.0f, (float) K, 1.0f);
    s_slot_rev = ggml_scale_bias(ctx0, s_slot_rev, -1.0f, (float) (K - 1));
    s_slot_rev = ggml_cast(ctx0, s_slot_rev, GGML_TYPE_I32);
    cb(s_slot_rev, "s_slot_rev", -1);

    ggml_tensor * slot_order = ggml_view_1d(ctx0, s_slot_rev, Kw, ggml_row_size(GGML_TYPE_I32, K - Kw));

    // window w starts at column n - (Kw - 1) + w (ascending time) and is rollback slot Kw - 1 - w,
    // consecutive windows start one element apart, so they overlap
    ggml_tensor * windows = ggml_view_4d(ctx0, conv_x,
            n_cols, Kw, channels, n_seqs,
            ggml_element_size(conv_x), conv_x->nb[1], conv_x->nb[2],
            ggml_row_size(conv_x->type, n - (Kw - 1)));

    // [n_cols, slot, channel, seq] view of the cells of this ubatch
    ggml_tensor * slots = ggml_view_4d(ctx0, s,
            n_cols, K, channels, n_seqs,
            (size_t) mctx_cur->get_size()*row_size, ggml_row_size(s->type, n_cols), row_size,
            cell_offs);

    ggml_build_forward_expand(gf, ggml_set_rows(ctx0, slots, windows, slot_order));
}

ggml_tensor * llm_graph_context::build_rwkv_token_shift_load(
    llm_graph_input_rs * inp,
    const llama_ubatch & ubatch,
                   int   il) const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    const auto token_shift_count = hparams.token_shift_count;

    const int64_t n_seqs  = ubatch.n_seqs;

    ggml_tensor * token_shift_all = mctx_cur->get_r_l(il);

    ggml_tensor * token_shift = build_rs(
            inp, token_shift_all,
            hparams.n_embd_r(), n_seqs);

    token_shift = ggml_reshape_3d(ctx0, token_shift, hparams.n_embd, token_shift_count, n_seqs);

    return token_shift;
}

ggml_tensor * llm_graph_context::build_rwkv_token_shift_store(
         ggml_tensor * token_shift,
  const llama_ubatch & ubatch,
                 int   il) const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    const auto token_shift_count = hparams.token_shift_count;
    const auto n_embd = hparams.n_embd;

    const int64_t n_seqs = ubatch.n_seqs;

    const auto kv_head = mctx_cur->get_head();

    return ggml_cpy(
        ctx0,
        ggml_view_1d(ctx0, token_shift, n_embd * n_seqs * token_shift_count, 0),
        ggml_view_1d(ctx0, mctx_cur->get_r_l(il), hparams.n_embd_r()*n_seqs, hparams.n_embd_r()*kv_head*ggml_element_size(mctx_cur->get_r_l(il)))
    );
}

llm_graph_input_mem_hybrid * llm_graph_context::build_inp_mem_hybrid() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_context *>(mctx);

    auto inp_rs   = build_rs_inp_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_recr());

    // Phase 3.6: dispatch attn-side input on paged-vs-regular. When the
    // hybrid was built with --kv-tier-paged-blocks, get_attn_paged()
    // returns the paged context and get_attn() returns nullptr; route
    // to the paged input builder accordingly.
    std::unique_ptr<llm_graph_input_attn_kv> inp_attn;
    if (const auto * mctx_paged = mctx_cur->get_attn_paged()) {
        inp_attn = build_attn_inp_kv_paged_impl(ctx0, ubatch, hparams, cparams, mctx_paged);
    } else {
        inp_attn = build_attn_inp_kv_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_attn());
    }

    auto inp = std::make_unique<llm_graph_input_mem_hybrid>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid *) res->add_input(std::move(inp));
}

llm_graph_input_mem_hybrid_k * llm_graph_context::build_inp_mem_hybrid_k() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_context *>(mctx);

    auto inp_rs   = build_rs_inp_impl     (ctx0, ubatch, hparams, cparams, mctx_cur->get_recr());
    auto inp_attn = build_attn_inp_k_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_attn());

    auto inp = std::make_unique<llm_graph_input_mem_hybrid_k>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid_k *) res->add_input(std::move(inp));
}

llm_graph_input_mem_hybrid_iswa * llm_graph_context::build_inp_mem_hybrid_iswa() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_iswa_context *>(mctx);

    auto inp_rs = build_rs_inp_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_recr());

    // build iswa attention input
    const auto * attn_ctx = mctx_cur->get_attn();

    auto inp_attn = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, attn_ctx);

    {
        inp_attn->self_k_idxs = attn_ctx->get_base()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs = attn_ctx->get_base()->build_input_v_idxs(ctx0, ubatch);

        inp_attn->self_attn_mask = build_attn_inp_attn_mask(ctx0, attn_ctx->get_base(), ubatch, cparams);
    }

    {
        inp_attn->self_k_idxs_swa = attn_ctx->get_swa()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs_swa = attn_ctx->get_swa()->build_input_v_idxs(ctx0, ubatch);

        inp_attn->self_attn_mask_swa = build_attn_inp_attn_mask(ctx0, attn_ctx->get_swa(), ubatch, cparams);
    }

    inp_attn->self_k_rot = attn_ctx->get_base()->get_k_rot();
    inp_attn->self_v_rot = attn_ctx->get_base()->get_v_rot();

    inp_attn->self_k_rot_swa = attn_ctx->get_swa()->get_k_rot();
    inp_attn->self_v_rot_swa = attn_ctx->get_swa()->get_v_rot();

    auto inp = std::make_unique<llm_graph_input_mem_hybrid_iswa>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid_iswa *) res->add_input(std::move(inp));
}

llm_graph_input_mem_hybrid_iswa_rel * llm_graph_context::build_inp_mem_hybrid_iswa_rel(
        uint32_t extent,
        uint32_t extent_swa) const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_iswa_context *>(mctx);

    auto inp_rs = build_rs_inp_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_recr());

    const auto * attn_ctx = mctx_cur->get_attn();

    auto inp_attn = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, attn_ctx);

    // dense masks: the bias is gathered by the distance to each cell of the K/V view
    {
        inp_attn->self_k_idxs = attn_ctx->get_base()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs = attn_ctx->get_base()->build_input_v_idxs(ctx0, ubatch);

        inp_attn->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, attn_ctx->get_base(), ubatch, cparams);
    }

    {
        inp_attn->self_k_idxs_swa = attn_ctx->get_swa()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs_swa = attn_ctx->get_swa()->build_input_v_idxs(ctx0, ubatch);

        inp_attn->self_attn_mask_swa.raw = build_attn_inp_kq_mask(ctx0, attn_ctx->get_swa(), ubatch, cparams);
    }

    inp_attn->self_k_rot = attn_ctx->get_base()->get_k_rot();
    inp_attn->self_v_rot = attn_ctx->get_base()->get_v_rot();

    inp_attn->self_k_rot_swa = attn_ctx->get_swa()->get_k_rot();
    inp_attn->self_v_rot_swa = attn_ctx->get_swa()->get_v_rot();

    auto inp = std::make_unique<llm_graph_input_mem_hybrid_iswa_rel>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur, extent, extent_swa);

    inp->self_rel_pos = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, attn_ctx->get_base()->get_n_kv(), ubatch.n_tokens);
    ggml_set_input(inp->self_rel_pos);
    ggml_set_name(inp->self_rel_pos, "attn_inp_rel_pos");

    inp->self_rel_pos_swa = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, attn_ctx->get_swa()->get_n_kv(), ubatch.n_tokens);
    ggml_set_input(inp->self_rel_pos_swa);
    ggml_set_name(inp->self_rel_pos_swa, "attn_inp_rel_pos_swa");

    return (llm_graph_input_mem_hybrid_iswa_rel *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_mem_hybrid_iswa_rel * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * bias,
        ggml_tensor * sinks,
            float     kq_scale,
            int       il) const {
    const bool is_swa = hparams.is_swa(il);

    auto * inp_attn = inp->get_attn();

    const auto & attn_mask = is_swa ? inp_attn->self_attn_mask_swa : inp_attn->self_attn_mask;

    GGML_ASSERT(attn_mask.rows == nullptr);
    ggml_tensor * bias_idxs = is_swa ? inp->self_rel_pos_swa : inp->self_rel_pos;

    return build_attn_iswa_impl(*this, inp_attn, wo, wo_b, q_cur, k_cur, v_cur, attn_mask.raw, nullptr,
            sinks, nullptr, kq_scale, il, bias, bias_idxs);
}

void llm_graph_context::build_dense_out(
    ggml_tensor * dense_2,
    ggml_tensor * dense_2_b,
    ggml_tensor * dense_3) const {
    if (!cparams.embeddings || !(dense_2 || dense_2_b || dense_3)) {
        return;
    }
    ggml_tensor * cur = res->t_embd_pooled != nullptr ? res->t_embd_pooled : res->t_embd;
    GGML_ASSERT(cur != nullptr && "missing t_embd_pooled/t_embd");

    if (dense_2) {
        cur = build_lora_mm(dense_2, cur);
    }
    if (dense_2_b) {
        cur = ggml_add(ctx0, cur, dense_2_b);
    }
    if (dense_3) {
        cur = build_lora_mm(dense_3, cur);
    }
    cb(cur, "result_embd_pooled", -1);
    res->t_embd_pooled = cur;
    ggml_build_forward_expand(gf, cur);
}


void llm_graph_context::build_pooling(
        ggml_tensor * cls,
        ggml_tensor * cls_b,
        ggml_tensor * cls_out,
        ggml_tensor * cls_out_b,
        ggml_tensor * cls_norm) const {
    const llm_arch arch = model.arch;

    if (!cparams.embeddings) {
        // a graph without logits still computes t_embd, so that it is never empty
        if (res->t_logits == nullptr && res->t_embd != nullptr) {
            ggml_build_forward_expand(gf, res->t_embd);
        }
        return;
    }

    ggml_tensor * inp = res->t_embd;

    //// find result_norm tensor for input
    //for (int i = ggml_graph_n_nodes(gf) - 1; i >= 0; --i) {
    //    inp = ggml_graph_node(gf, i);
    //    if (strcmp(inp->name, "result_norm") == 0 || strcmp(inp->name, "result_embd") == 0) {
    //        break;
    //    }

    //    inp = nullptr;
    //}

    GGML_ASSERT(inp != nullptr && "missing result_norm/result_embd tensor");

    ggml_tensor * cur;

    switch (pooling_type) {
        case LLAMA_POOLING_TYPE_NONE:
            {
                cur = inp;
            } break;
        case LLAMA_POOLING_TYPE_MEAN:
            {
                ggml_tensor * inp_mean = build_inp_mean();
                cur = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, inp)), inp_mean);
            } break;
        case LLAMA_POOLING_TYPE_CLS:
        case LLAMA_POOLING_TYPE_LAST:
            {
                ggml_tensor * inp_cls = build_inp_cls();
                cur = ggml_get_rows(ctx0, inp, inp_cls);
            } break;
        case LLAMA_POOLING_TYPE_RANK:
            {
                // fork: LLAMA_EMBED (llama-nemotron-rerank-1b-v2) takes the same mean-first path
                if (hparams.pooling_type_cls == LLAMA_POOLING_TYPE_MEAN || arch == LLM_ARCH_LLAMA_EMBED) {
                    // modern bert with classifier_pooling = "mean" builds mean first then applies prediction head and classifier
                    // https://github.com/huggingface/transformers/blob/main/src/transformers/models/modernbert/modular_modernbert.py#L1404-1411
                    // llama-nemotron-rerank also uses mean pooling (pooling_type="avg" in HF config)
                    ggml_tensor * inp_mean = build_inp_mean();
                    cur = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, inp)), inp_mean);
                } else {
                    ggml_tensor * inp_cls = build_inp_cls();
                    cur = ggml_get_rows(ctx0, inp, inp_cls);
                }

                // classification head
                // https://github.com/huggingface/transformers/blob/5af7d41e49bbfc8319f462eb45253dcb3863dfb7/src/transformers/models/roberta/modeling_roberta.py#L1566
                if (cls) {
                    cur = build_lora_mm(cls, cur);
                    if (cls_b) {
                        cur = ggml_add(ctx0, cur, cls_b);
                    }
                    cur = ggml_unary(ctx0, cur, hparams.act_cls);
                    if (cls_norm) {
                        // head norm
                        cur = build_norm(cur, cls_norm, NULL, LLM_NORM, -1);
                    }
                }

                // some models don't have `cls_out`, for example: https://huggingface.co/jinaai/jina-reranker-v1-tiny-en
                // https://huggingface.co/jinaai/jina-reranker-v1-tiny-en/blob/cb5347e43979c3084a890e3f99491952603ae1b7/modeling_bert.py#L884-L896
                // Single layer classification head (direct projection)
                // https://github.com/huggingface/transformers/blob/f4fc42216cd56ab6b68270bf80d811614d8d59e4/src/transformers/models/bert/modeling_bert.py#L1476
                if (cls_out) {
                    cur = build_lora_mm(cls_out, cur);
                    if (cls_out_b) {
                        cur = ggml_add(ctx0, cur, cls_out_b);
                    }
                }

                // softmax for qwen3 reranker
                if (arch == LLM_ARCH_QWEN3 || arch == LLM_ARCH_QWEN3VL) {
                    cur = ggml_soft_max(ctx0, cur);
                }
            } break;
        default:
            {
                GGML_ABORT("unknown pooling type");
            }
    }

    cb(cur, "result_embd_pooled", -1);
    res->t_embd_pooled = cur;

    ggml_build_forward_expand(gf, cur);
}

void llm_graph_context::build_logits() const {
    // a pooled embeddings context outputs one vector per sequence, so its graph skips the LM head
    if (cparams.embeddings && pooling_type != LLAMA_POOLING_TYPE_NONE) {
        res->t_logits = nullptr;
    }

    // the models declare t_logits without expanding it, so the LM head is computed only when it is expanded here
    if (res->t_logits != nullptr) {
        ggml_build_forward_expand(gf, res->t_logits);
    }
}

bool llama_gpu_argmax_enabled() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_GPU_ARGMAX");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

// LLAMA_GPU_TOPK: the candidate count K+1 (default 21; 0 disables). The graph computes Kc = K+1 + 8 ids so that up to
// 8 -inf-biased (masked) tokens can be dropped on the CPU and still leave K+1 candidates.
static int32_t llama_gpu_topk_kc() {
    static const int32_t kc = [] {
        const char * e = getenv("LLAMA_GPU_TOPK");
        const int32_t v = e != nullptr ? atoi(e) : 21;
        return v > 0 ? v + 8 : 0;
    }();
    return kc;
}

void llm_graph_context::build_topk() const {
    // same gating as build_argmax
    const int32_t kc = llama_gpu_topk_kc();
    if (kc <= 0 || cparams.tensor_split || cparams.ctx_other != nullptr || !samplers.empty() || !res->t_logits ||
            res->t_logits->type != GGML_TYPE_F32 || !ggml_is_matrix(res->t_logits) || res->t_logits->ne[0] < kc) {
        return;
    }

    ggml_tensor * t_logits = res->t_logits;
    const int64_t n_vocab  = t_logits->ne[0];
    const int64_t n_rows   = t_logits->ne[1];

    // ids: I32 [kc, n_rows]; vals: gather of the f32 logits at those ids (bit-exact copy of the row entries)
    ggml_tensor * t_ids  = ggml_top_k(ctx0, t_logits, kc);
    ggml_tensor * t_col  = ggml_reshape_3d(ctx0, t_logits, 1, n_vocab, n_rows); // [1, n_vocab, n_rows]
    ggml_tensor * t_vals = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, t_col, t_ids), kc, n_rows); // [kc, n_rows]

    ggml_set_name(t_ids,  "result_topk_ids");
    ggml_set_name(t_vals, "result_topk_vals");
    ggml_set_output(t_ids);
    ggml_set_output(t_vals);
    ggml_build_forward_expand(gf, t_ids);
    ggml_build_forward_expand(gf, t_vals);

    res->t_topk_ids  = t_ids;
    res->t_topk_vals = t_vals;

    static bool logged = false;
    if (!logged) {
        logged = true;
        LLAMA_LOG_INFO("llama: GPU top-K logits engaged (Kc=%d)\n", (int) kc);
    }
}

void llm_graph_context::build_argmax() const {
    build_topk();

    // the target context only (a draft context's "logits" are its own head/selector output), and not
    // alongside backend sampling, which has its own sampled-token outputs
    // (and not under tensor parallelism: the logits are split by vocab row across devices, and ARGMAX is a
    // per-row op the meta backend cannot run on a row split -- under tensor split the argmax runs per vocab
    // shard from llama-context (wp_tp_argmax_read) instead of as a graph op)
    if (!llama_gpu_argmax_enabled() || cparams.tensor_split || cparams.ctx_other != nullptr || !samplers.empty() || !res->t_logits ||
            res->t_logits->type != GGML_TYPE_F32 || !ggml_is_matrix(res->t_logits)) {
        return;
    }
    res->t_argmax = ggml_argmax(ctx0, res->t_logits);
    ggml_set_name(res->t_argmax, "result_argmax");
    ggml_set_output(res->t_argmax);
    ggml_build_forward_expand(gf, res->t_argmax);
}

void llm_graph_context::build_layer_inp_dev() const {
    if (!cparams.embeddings_layer_inp_dev || layer_inp_dev == nullptr) {
        return;
    }

    auto inp = std::make_unique<llm_graph_input_batch_idxs>();

    inp->idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tokens);
    ggml_set_input(inp->idxs);

    // row layout: [layer_0 | layer_1 | ...] in ascending layer id order
    int64_t col = 0;
    for (size_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }

        ggml_tensor * src = res->t_layer_inp[il];
        GGML_ASSERT(src != nullptr && "layer input tensor is null");
        GGML_ASSERT(src->ne[0] == n_embd);

        ggml_tensor * dst = ggml_view_2d(ctx0, layer_inp_dev, n_embd, layer_inp_dev->ne[1], layer_inp_dev->nb[1], col*n_embd*ggml_element_size(layer_inp_dev));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx0, dst, ggml_reshape_2d(ctx0, src, n_embd, n_tokens), inp->idxs));
        col++;
    }
    GGML_ASSERT(col*n_embd == layer_inp_dev->ne[0]);

    res->add_input(std::move(inp));
}

void llm_graph_context::build_h_nextn_dev() const {
    ggml_tensor * src = res->t_h_nextn;
    if (h_nextn_dev == nullptr || src == nullptr) {
        return;
    }

    // the device buffer is only enabled for the unmasked extraction, which has a row per batch token
    GGML_ASSERT(src->ne[0] == h_nextn_dev->ne[0] && ggml_nrows(src) == n_tokens);

    auto inp = std::make_unique<llm_graph_input_batch_idxs>();

    inp->idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tokens);
    ggml_set_input(inp->idxs);

    ggml_build_forward_expand(gf, ggml_set_rows(ctx0, h_nextn_dev, ggml_reshape_2d(ctx0, src, src->ne[0], n_tokens), inp->idxs));

    res->add_input(std::move(inp));
}

void llm_graph_context::build_sampling() const {
    if (samplers.empty() || !res->t_logits) {
        return;
    }

    std::array<ggml_tensor *, 2> outs;
    outs[0] = res->t_logits;

    auto inp_sampling = std::make_unique<llm_graph_input_sampling>(samplers);
    res->add_input(std::move(inp_sampling));

    std::map<llama_seq_id, std::vector<uint32_t>> sampling_rows;
    uint32_t n_rows = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.output[i]) {
            sampling_rows[ubatch.seq_id[i][0]].push_back(n_rows++);
        }
    }

    res->t_sampled.resize(n_rows, nullptr);
    res->t_sampled_probs.resize(n_rows, nullptr);
    res->t_sampled_logits.resize(n_rows, nullptr);
    res->t_candidates.resize(n_rows, nullptr);

    // res->t_logits will contain logits for all tokens that want the logits calculated (logits=1 or output=1)
    GGML_ASSERT(res->t_logits != nullptr && "missing t_logits tensor");

    // the padding row gives the chains without a row of the ubatch a valid input, even with no output at all
    ggml_tensor * logits_t = ggml_pad(ctx0, res->t_logits, 0, 1, 0, 0);

    for (const auto & entry : samplers) {
        if (entry.second->iface->backend_reset) {
            entry.second->iface->backend_reset(entry.second);
        }
    }

    static const std::vector<uint32_t> no_rows;

    // every sampler builds n_outputs_max_per_seq chains, like the reserve, so the graph keeps its topology
    // whatever rows the ubatch outputs: a chain without a row works on the first row and is not selected
    for (const auto & [seq_id, sampler] : samplers) {
        const auto it = sampling_rows.find(seq_id);
        const auto & rows = it != sampling_rows.end() ? it->second : no_rows;

        for (uint32_t i = 0; i < cparams.n_outputs_max_per_seq; ++i) {
            const bool     active = i < rows.size();
            const uint32_t row    = active ? rows[i] : 0;
            const int      i_out  = active ? 1       : 0;

            ggml_tensor * logits_seq = ggml_view_1d(ctx0, logits_t, logits_t->ne[0], row * logits_t->nb[1]);
            ggml_format_name(logits_seq, "logits_seq_%d_%u", seq_id, i);

            struct llama_sampler_data data = {
                /*.logits       =*/ logits_seq,
                /*.probs        =*/ nullptr,
                /*.sampled      =*/ nullptr,
                /*.candidates   =*/ nullptr,
            };

            assert(sampler->iface->backend_apply);
            sampler->iface->backend_apply(sampler, ctx0, gf, &data);

            if (data.sampled     != nullptr) { res->t_sampling_all.push_back(data.sampled);     }
            if (data.probs       != nullptr) { res->t_sampling_all.push_back(data.probs);       }
            if (data.logits      != nullptr) { res->t_sampling_all.push_back(data.logits);      }
            if (data.candidates  != nullptr) { res->t_sampling_all.push_back(data.candidates);  }

            if (data.sampled != nullptr) {
                if (active) {
                    res->t_sampled[row] = data.sampled;
                }
                outs[1] = data.sampled;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }

            if (data.probs != nullptr) {
                if (active) {
                    res->t_sampled_probs[row] = data.probs;
                }
                outs[1] = data.probs;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }

            if (data.logits != nullptr) {
                if (active) {
                    res->t_sampled_logits[row] = data.logits;
                }
                outs[1] = data.logits;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }

            if (data.candidates != nullptr) {
                if (active) {
                    res->t_candidates[row] = data.candidates;
                }
                outs[1] = data.candidates;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }
        }
    }

    // TODO: Call backend_accept after all samplers have been applied.
    /*
    for (const auto & [seq_id, sampler] : samplers) {
        const auto it = sampling_rows.find(seq_id);
        if (it == sampling_rows.end()) {
            continue;
        }

        for (uint32_t row : it->second) {
            ggml_tensor * selected_token = res->t_sampled[row];
            if (selected_token != nullptr && sampler->iface->backend_accept) {
                sampler->iface->backend_accept(sampler, ctx0, gf, selected_token);
            }
        }
    }
    */
}

int32_t llama_relative_position_bucket(llama_pos x, llama_pos y, uint64_t n_buckets, bool bidirectional) {
    // TODO move to hparams if a T5 variant appears that uses a different value
    const int64_t max_distance = 128;

    if (bidirectional) {
        n_buckets >>= 1;
    }

    const int64_t max_exact = n_buckets >> 1;

    int32_t relative_position = x - y;
    int32_t relative_bucket = 0;

    if (bidirectional) {
        relative_bucket += (relative_position > 0) * n_buckets;
        relative_position = std::abs(relative_position);
    } else {
        relative_position = -std::min<int32_t>(relative_position, 0);
    }

    int32_t relative_position_if_large = floorf(max_exact + logf(1.0 * relative_position / max_exact) * (n_buckets - max_exact) / log(1.0 * max_distance / max_exact));
    relative_position_if_large = std::min<int32_t>(relative_position_if_large, n_buckets - 1);
    relative_bucket += (relative_position < max_exact ? relative_position : relative_position_if_large);

    return relative_bucket;
}
