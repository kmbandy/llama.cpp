#include "llama-dflash2-fast.h"

#include "llama-context.h"
#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-cuda/dflash2-fast/dflash2-fast.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

// Host side of the engine DFlash2 drafter. Mirrors src/llama-dspark-fast.cpp: the device entry points come from the
// backend registry of the drafter's device, the target's token_embd is read on the host, and the target's layer-input
// device buffer feeds the context K/V writes.

static bool dflash2_env_on(const char * name) {
    const char * e = std::getenv(name);
    return e != nullptr && std::atoi(e) != 0;
}

bool llama_dflash2_fast_enabled() {
    static const bool v = dflash2_env_on("DFLASH2_FAST");
    return v;
}

bool llama_dflash2_fast_check_enabled() {
    static const bool v = dflash2_env_on("DFLASH2_FAST_CHECK");
    return v;
}

namespace {

constexpr int64_t E_HID   = DFLASH2_FAST_HIDDEN;   // 2304
constexpr int64_t FEAT    = DFLASH2_FAST_FEAT;     // 9216 = 4 taps x 2304
constexpr int32_t RING    = DFLASH2_FAST_RING;     // 2064
constexpr int32_t WINDOW  = 2047;
constexpr int32_t NMASK   = DFLASH2_FAST_MASK;     // 7
constexpr int64_t N_TAPS  = 4;
constexpr int32_t QDIM    = DFLASH2_FAST_QHEADS * DFLASH2_FAST_HD;   // 4096
constexpr int32_t KVDIM   = DFLASH2_FAST_KVHEADS * DFLASH2_FAST_HD;  // 1024
constexpr int64_t INTER   = DFLASH2_FAST_INTER;    // 6912
constexpr int64_t CONV_PROJ = 2 * 2 * 144;         // 576 = 2 parts x 2 taps x 144 groups
constexpr size_t  MAX_DEV_COPY = (size_t) 64 << 20;

uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return (uint16_t) ((u >> 16) | 0x40u);   // NaN
    }
    u += 0x7fffu + ((u >> 16) & 1u);             // round to nearest even
    return (uint16_t) (u >> 16);
}

float bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// device allocations this module owns (weight copies, the mask row); freed with the state
struct owned_mem {
    std::vector<ggml_context *>        ctxs;
    std::vector<ggml_backend_buffer_t> bufs;

    ~owned_mem() { release(); }

    void release() {
        for (auto * b : bufs) {
            ggml_backend_buffer_free(b);
        }
        for (auto * c : ctxs) {
            ggml_free(c);
        }
        bufs.clear();
        ctxs.clear();
    }
};

// copies nbytes of host memory into a new device allocation on buft; returns its device pointer (null on failure)
const void * upload_bytes(owned_mem & mem, ggml_backend_buffer_type_t buft, const void * src, size_t nbytes) {
    ggml_init_params ip = { ggml_tensor_overhead() * 2, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) {
        return nullptr;
    }
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) nbytes);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (buf == nullptr) {
        ggml_free(ctx);
        return nullptr;
    }
    ggml_backend_tensor_set(t, src, 0, nbytes);
    mem.ctxs.push_back(ctx);
    mem.bufs.push_back(buf);
    return t->data;
}

// device pointer of a constant weight: device-resident tensors pass through; host-resident ones (the target keeps
// token_embd and some small tensors on the CPU) are copied once to the drafter's device, within MAX_DEV_COPY
const void * dev_ptr(owned_mem & mem, const ggml_tensor * t, ggml_backend_buffer_type_t dbuft) {
    if (t == nullptr || t->buffer == nullptr || t->data == nullptr) {
        return nullptr;
    }
    if (!ggml_backend_buffer_is_host(t->buffer)) {
        return t->data;
    }
    const size_t nb = ggml_nbytes(t);
    if (dbuft == nullptr || nb > MAX_DEV_COPY) {
        return nullptr;
    }
    std::vector<uint8_t> tmp(nb);
    ggml_backend_tensor_get(t, tmp.data(), 0, nb);
    return upload_bytes(mem, dbuft, tmp.data(), nb);
}

bool shape_is(const ggml_tensor * t, ggml_type ty, int64_t n0, int64_t n1, int64_t n2 = 1) {
    return t != nullptr && t->type == ty && t->ne[0] == n0 && t->ne[1] == n1 && t->ne[2] == n2 && ggml_is_contiguous(t);
}

struct dflash2_state {
    const llama_model *      dm = nullptr;   // drafter
    const llama_model *      tm = nullptr;   // target
    ggml_backend_buffer_type_t dbuft = nullptr;
    ggml_backend_dev_t       dev = nullptr;
    void *                   fn_draft = nullptr;
    void *                   fn_ctx   = nullptr;
    void *                   fn_chain = nullptr;
    void *                   fn_prob  = nullptr;
    int32_t                  mask_id  = -1;
    owned_mem                mem;
    dflash2_fast_weights     w{};
};

dflash2_state * g_state     = nullptr;
const llama_model * g_neg_dm = nullptr;   // last drafter / target pair that was rejected (no retry, no log flood)
const llama_model * g_neg_tm = nullptr;

// returns the state for this drafter / target pair, building it on first use; null when unsupported
bool dflash2_build(dflash2_state & s, llama_context * ctx_dft, const llama_context * ctx_tgt);

dflash2_state * dflash2_get(llama_context * ctx_dft, const llama_context * ctx_tgt) {
    const llama_model * dm = llama_get_model(ctx_dft);
    const llama_model * tm = llama_get_model(ctx_tgt);
    if (dm == nullptr || tm == nullptr) {
        return nullptr;
    }
    if (g_state != nullptr && g_state->dm == dm && g_state->tm == tm) {
        return g_state;
    }
    if (dm == g_neg_dm && tm == g_neg_tm) {
        return nullptr;
    }
    delete g_state;
    g_state = new dflash2_state();
    g_state->dm = dm;
    g_state->tm = tm;
    if (!dflash2_build(*g_state, ctx_dft, ctx_tgt)) {
        delete g_state;
        g_state = nullptr;
        g_neg_dm = dm;
        g_neg_tm = tm;
        return nullptr;
    }
    return g_state;
}

#define DFLASH2_REJECT(why) do { LLAMA_LOG_WARN("%s: DFLASH2_FAST: %s; ggml drafter path used\n", __func__, (why)); return false; } while (0)

bool dflash2_build(dflash2_state & s, llama_context * ctx_dft, const llama_context * ctx_tgt) {
    const llama_model & dm = *s.dm;
    const llama_model & tm = *s.tm;
    const llama_hparams & hp = dm.hparams;
    const llama_hparams & thp = tm.hparams;

    // shape and scalar gates: exactly the drafter the device kernels implement
    if (dm.arch != LLM_ARCH_DFLASH) DFLASH2_REJECT("drafter is not DFlash");
    if (!hp.dflash_embd_norm_target || hp.dflash_block_size != DFLASH2_FAST_BLOCK) DFLASH2_REJECT("not a DFlash2 head (embd_norm_target / block size)");
    if (hp.n_layer() != DFLASH2_FAST_LAYERS || hp.n_embd != E_HID) DFLASH2_REJECT("drafter layer count / width");
    if (hp.n_head(0) != DFLASH2_FAST_QHEADS || hp.n_head_kv(0) != DFLASH2_FAST_KVHEADS) DFLASH2_REJECT("drafter head count");
    if (hp.n_embd_head_k_full != DFLASH2_FAST_HD || hp.n_embd_head_v_full != DFLASH2_FAST_HD ||
            hp.n_embd_head_k_swa != DFLASH2_FAST_HD || hp.n_embd_head_v_swa != DFLASH2_FAST_HD || hp.n_rot() != DFLASH2_FAST_HD) {
        DFLASH2_REJECT("drafter head dimension");
    }
    if (hp.dflash_selector_top_k != DFLASH2_FAST_TOPK || hp.dflash_selector_rank != DFLASH2_FAST_RANK) {
        DFLASH2_REJECT("selector top-k / rank");
    }
    // the device applies the softcap after the selector correction only; the ggml lattice does the same when this is set
    if (!hp.dflash_selector_softcap_after || !(hp.f_final_logit_softcapping > 0.0f)) DFLASH2_REJECT("selector softcap is not after the correction");
    if (hp.f_embedding_scale != 0.0f) DFLASH2_REJECT("drafter embedding scale");
    if (llama_model_rope_type(&dm) != LLAMA_ROPE_TYPE_NEOX || ctx_dft->get_rope_freq_scale() != 1.0f) {
        DFLASH2_REJECT("RoPE is not NEOX without frequency scaling");
    }
    if (dm.dflash_selector_prev == nullptr || dm.dflash_selector_next == nullptr || dm.dflash_selector_hidden == nullptr ||
            dm.fc == nullptr || dm.output_norm == nullptr || dm.output_norm_enc == nullptr || dm.output == nullptr) {
        DFLASH2_REJECT("drafter tensors missing");
    }
    if (hp.dflash_valid_vocab_size == 0 || hp.dflash_valid_vocab_size > dm.dflash_selector_prev->ne[1]) {
        DFLASH2_REJECT("valid vocab size");
    }
    if (dm.target_layer_ids.size() != N_TAPS) DFLASH2_REJECT("tap count (fc expects 4 x 2304)");
    for (size_t k = 1; k < dm.target_layer_ids.size(); ++k) {
        if (dm.target_layer_ids[k] <= dm.target_layer_ids[k - 1]) DFLASH2_REJECT("tap layers are not ascending");
    }
    const int64_t vocab = hp.dflash_valid_vocab_size;
    const ggml_tensor * tok_embd = tm.tok_embd;
    if (tok_embd == nullptr || (tok_embd->type != GGML_TYPE_BF16 && tok_embd->type != GGML_TYPE_F32) || tok_embd->ne[0] != E_HID) {
        DFLASH2_REJECT("target token_embd");
    }
    if (!shape_is(tm.tok_norm, GGML_TYPE_F32, E_HID, 1)) DFLASH2_REJECT("target token_embd_norm");

    // drafter weights: all BF16 / F32 as the device struct expects
    const ggml_tensor * out = dm.output;
    if (!shape_is(dm.fc, GGML_TYPE_BF16, FEAT, E_HID) || dm.fc_s != nullptr || dm.fc_in_s != nullptr) DFLASH2_REJECT("fc weight");
    if (!shape_is(dm.output_norm_enc, GGML_TYPE_F32, E_HID, 1) || !shape_is(dm.output_norm, GGML_TYPE_F32, E_HID, 1)) {
        DFLASH2_REJECT("encoder / final norm");
    }
    if (out == nullptr || out->type != GGML_TYPE_BF16 || out->ne[0] != E_HID || out->ne[1] < vocab || dm.output_s != nullptr) {
        DFLASH2_REJECT("LM head");
    }
    if (!shape_is(dm.dflash_selector_hidden, GGML_TYPE_BF16, E_HID, DFLASH2_FAST_RANK) ||
            !shape_is(dm.dflash_selector_prev, GGML_TYPE_BF16, DFLASH2_FAST_RANK, dm.dflash_selector_prev->ne[1]) ||
            !shape_is(dm.dflash_selector_next, GGML_TYPE_BF16, DFLASH2_FAST_RANK, dm.dflash_selector_prev->ne[1]) ||
            dm.dflash_selector_prev->ne[1] < vocab) {
        DFLASH2_REJECT("selector tensors");
    }

    // device for every weight: the first device-resident tensor decides; host copies go there too
    ggml_backend_buffer_type_t dbuft = nullptr;
    for (const ggml_tensor * t : { (const ggml_tensor *) dm.fc, (const ggml_tensor *) out, (const ggml_tensor *) dm.layers[0].wq }) {
        if (t != nullptr && t->buffer != nullptr && !ggml_backend_buffer_is_host(t->buffer)) {
            dbuft = ggml_backend_buffer_get_type(t->buffer);
            break;
        }
    }
    if (dbuft == nullptr || ggml_backend_buft_is_host(dbuft)) DFLASH2_REJECT("drafter weights are not on a device");
    s.dbuft = dbuft;
    s.dev   = ggml_backend_buft_get_device(dbuft);
    ggml_backend_reg_t reg = s.dev != nullptr ? ggml_backend_dev_backend_reg(s.dev) : nullptr;
    if (reg == nullptr) DFLASH2_REJECT("device backend registry");
    s.fn_draft = ggml_backend_reg_get_proc_address(reg, "dflash2_fast_draft_run");
    s.fn_ctx   = ggml_backend_reg_get_proc_address(reg, "dflash2_fast_ctx_run");
    s.fn_chain = ggml_backend_reg_get_proc_address(reg, "dflash2_fast_chain_run");
    s.fn_prob  = ggml_backend_reg_get_proc_address(reg, "dflash2_fast_last_prob");
    if (s.fn_draft == nullptr || s.fn_ctx == nullptr) DFLASH2_REJECT("engine entry points not exported (ggml-cuda dflash2-fast not built)");

    dflash2_fast_weights & w = s.w;
    w.fc          = (const uint16_t *) dev_ptr(s.mem, dm.fc, dbuft);
    w.hidden_norm = (const float *)    dev_ptr(s.mem, dm.output_norm_enc, dbuft);
    w.final_norm  = (const float *)    dev_ptr(s.mem, dm.output_norm, dbuft);
    w.embed_norm  = (const float *)    dev_ptr(s.mem, tm.tok_norm, dbuft);
    w.head        = (const uint16_t *) dev_ptr(s.mem, out, dbuft);
    w.n_head_rows = (int32_t) out->ne[1];
    w.vocab       = (int32_t) vocab;
    w.sel_proj    = (const uint16_t *) dev_ptr(s.mem, dm.dflash_selector_hidden, dbuft);
    w.pred_cb     = (const uint16_t *) dev_ptr(s.mem, dm.dflash_selector_prev, dbuft);
    w.succ_cb     = (const uint16_t *) dev_ptr(s.mem, dm.dflash_selector_next, dbuft);
    w.target_eps  = thp.f_norm_rms_eps;
    w.eps         = hp.f_norm_rms_eps;
    w.theta       = ctx_dft->get_rope_freq_base();
    w.softcap     = hp.f_final_logit_softcapping;
    if (!w.fc || !w.hidden_norm || !w.final_norm || !w.embed_norm || !w.head || !w.sel_proj || !w.pred_cb || !w.succ_cb) {
        DFLASH2_REJECT("drafter weights are not device-resident (and too large to copy)");
    }

    for (int il = 0; il < DFLASH2_FAST_LAYERS; ++il) {
        const llama_layer & ly = dm.layers[il];
        dflash2_fast_layer_weights & d = w.layer[il];
        if (!shape_is(ly.attn_norm, GGML_TYPE_F32, E_HID, 1) || !shape_is(ly.ffn_norm, GGML_TYPE_F32, E_HID, 1) ||
                !shape_is(ly.attn_q_norm, GGML_TYPE_F32, DFLASH2_FAST_HD, 1) || !shape_is(ly.attn_k_norm, GGML_TYPE_F32, DFLASH2_FAST_HD, 1)) {
            DFLASH2_REJECT("layer norms");
        }
        if (!shape_is(ly.wq, GGML_TYPE_BF16, E_HID, QDIM) || !shape_is(ly.wk, GGML_TYPE_BF16, E_HID, KVDIM) ||
                !shape_is(ly.wv, GGML_TYPE_BF16, E_HID, KVDIM) || !shape_is(ly.wo, GGML_TYPE_BF16, QDIM, E_HID) ||
                !shape_is(ly.ffn_gate, GGML_TYPE_BF16, E_HID, INTER) || !shape_is(ly.ffn_up, GGML_TYPE_BF16, E_HID, INTER) ||
                !shape_is(ly.ffn_down, GGML_TYPE_BF16, INTER, E_HID)) {
            DFLASH2_REJECT("layer projections");
        }
        if (!shape_is(ly.dflash_attn_conv_proj, GGML_TYPE_BF16, E_HID, CONV_PROJ) ||
                !shape_is(ly.dflash_ffn_conv_proj, GGML_TYPE_BF16, E_HID, CONV_PROJ) ||
                !shape_is(ly.dflash_attn_conv_base, GGML_TYPE_F32, E_HID, 2, 2) ||
                !shape_is(ly.dflash_ffn_conv_base, GGML_TYPE_F32, E_HID, 2, 2)) {
            DFLASH2_REJECT("conv tensors");
        }
        d.in_norm   = (const float *)    dev_ptr(s.mem, ly.attn_norm, dbuft);
        d.post_norm = (const float *)    dev_ptr(s.mem, ly.ffn_norm, dbuft);
        d.q_norm    = (const float *)    dev_ptr(s.mem, ly.attn_q_norm, dbuft);
        d.k_norm    = (const float *)    dev_ptr(s.mem, ly.attn_k_norm, dbuft);
        d.wq        = (const uint16_t *) dev_ptr(s.mem, ly.wq, dbuft);
        d.wk        = (const uint16_t *) dev_ptr(s.mem, ly.wk, dbuft);
        d.wv        = (const uint16_t *) dev_ptr(s.mem, ly.wv, dbuft);
        d.wo        = (const uint16_t *) dev_ptr(s.mem, ly.wo, dbuft);
        d.gate      = (const uint16_t *) dev_ptr(s.mem, ly.ffn_gate, dbuft);
        d.up        = (const uint16_t *) dev_ptr(s.mem, ly.ffn_up, dbuft);
        d.down      = (const uint16_t *) dev_ptr(s.mem, ly.ffn_down, dbuft);
        d.ac_proj   = (const uint16_t *) dev_ptr(s.mem, ly.dflash_attn_conv_proj, dbuft);
        d.mc_proj   = (const uint16_t *) dev_ptr(s.mem, ly.dflash_ffn_conv_proj, dbuft);
        d.ac_base   = (const float *)    dev_ptr(s.mem, ly.dflash_attn_conv_base, dbuft);
        d.mc_base   = (const float *)    dev_ptr(s.mem, ly.dflash_ffn_conv_base, dbuft);
        if (!d.in_norm || !d.post_norm || !d.q_norm || !d.k_norm || !d.wq || !d.wk || !d.wv || !d.wo || !d.gate ||
                !d.up || !d.down || !d.ac_proj || !d.mc_proj || !d.ac_base || !d.mc_base) {
            DFLASH2_REJECT("layer weights are not device-resident (and too large to copy)");
        }
    }

    // mask row: embed_norm(token_embd[mask]) on the host, like the graph (rms_norm with the target eps, then embed_norm)
    s.mask_id = llama_vocab_mask(llama_model_get_vocab(&dm));
    if (s.mask_id < 0 || s.mask_id >= tok_embd->ne[1]) DFLASH2_REJECT("mask token id");
    {
        std::vector<float> x(E_HID);
        std::vector<uint8_t> raw((size_t) E_HID * ggml_type_size(tok_embd->type));
        ggml_backend_tensor_get(tok_embd, raw.data(), (size_t) s.mask_id * tok_embd->nb[1], raw.size());
        for (int64_t e = 0; e < E_HID; ++e) {
            x[e] = tok_embd->type == GGML_TYPE_F32 ? ((const float *) raw.data())[e]
                                                    : bf16_to_f32(((const uint16_t *) raw.data())[e]);
        }
        double ss = 0.0;
        for (float v : x) ss += (double) v * v;
        const float inv = 1.0f / std::sqrt((float) (ss / E_HID) + thp.f_norm_rms_eps);
        std::vector<float> wf(E_HID);
        ggml_backend_tensor_get(tm.tok_norm, wf.data(), 0, E_HID * sizeof(float));
        std::vector<uint16_t> mrow(E_HID);
        for (int64_t e = 0; e < E_HID; ++e) {
            mrow[e] = f32_to_bf16(x[e] * inv * wf[e]);
        }
        w.mask_row = (const uint16_t *) upload_bytes(s.mem, dbuft, mrow.data(), mrow.size() * sizeof(uint16_t));
        if (w.mask_row == nullptr) DFLASH2_REJECT("mask row upload");
    }

    LLAMA_LOG_INFO("%s: DFLASH2_FAST: drafter on %s (vocab %lld, head rows %d, mask token %d)\n", __func__,
            ggml_backend_dev_name(s.dev), (long long) vocab, (int) w.n_head_rows, s.mask_id);
    (void) ctx_tgt;
    return true;
}

// one log line per outcome so a run shows whether the engine path was taken
void dflash2_log_outcome(bool ok, const char * what) {
    static bool logged_ok = false;
    static bool logged_no = false;
    if (ok && !logged_ok) {
        logged_ok = true;
        LLAMA_LOG_INFO("%s: DFLASH2_FAST: %s on engine kernels\n", __func__, what);
    } else if (!ok && !logged_no) {
        logged_no = true;
        LLAMA_LOG_WARN("%s: DFLASH2_FAST: %s failed (device or shape), falling back\n", __func__, what);
    }
}

} // namespace

bool llama_dflash2_fast_draft(llama_context * ctx_dft, llama_context * ctx_tgt, int32_t n_seq,
                              const int32_t * anchor_ids, const int32_t * anchor_pos,
                              int32_t * out_drafts, float * out_prob, const int32_t * ring_seq) {
    if (n_seq < 1 || n_seq > DFLASH2_FAST_MAX_SEQ || anchor_ids == nullptr || anchor_pos == nullptr ||
            out_drafts == nullptr || out_prob == nullptr) {
        return false;
    }
    if (ring_seq != nullptr) {
        uint32_t used = 0;
        for (int32_t b = 0; b < n_seq; ++b) {
            const int32_t r = ring_seq[b];
            if (r < 0 || r >= DFLASH2_FAST_MAX_SEQ || (used & (1u << r))) {
                return false;
            }
            used |= 1u << r;
        }
    }
    dflash2_state * s = dflash2_get(ctx_dft, ctx_tgt);
    if (s == nullptr) {
        return false;
    }

    // anchor rows: the target's token_embd rows of the anchor ids, BF16 (the device applies embed_norm)
    const ggml_tensor * tok = s->tm->tok_embd;
    std::vector<uint16_t> rows((size_t) n_seq * E_HID);
    std::vector<uint8_t>  raw((size_t) E_HID * ggml_type_size(tok->type));
    for (int32_t b = 0; b < n_seq; ++b) {
        const int32_t id = anchor_ids[b];
        if (id < 0 || id >= tok->ne[1] || anchor_pos[b] < 0) {
            dflash2_log_outcome(false, "draft (anchor id or position out of range)");
            return false;
        }
        ggml_backend_tensor_get(tok, raw.data(), (size_t) id * tok->nb[1], raw.size());
        uint16_t * dst = rows.data() + (size_t) b * E_HID;
        for (int64_t e = 0; e < E_HID; ++e) {
            dst[e] = tok->type == GGML_TYPE_F32 ? f32_to_bf16(((const float *) raw.data())[e])
                                                 : ((const uint16_t *) raw.data())[e];
        }
    }

    std::vector<int32_t> anchors(anchor_ids, anchor_ids + n_seq);
    std::vector<int32_t> pos(anchor_pos, anchor_pos + n_seq);

    dflash2_fast_draft_args a = {};
    a.weights     = &s->w;
    a.n_seq       = n_seq;
    a.anchor_rows = rows.data();
    a.anchor_ids  = anchors.data();
    a.pos         = pos.data();
    a.out_drafts  = out_drafts;
    a.out_prob    = out_prob;
    a.ring        = RING;
    a.window      = WINDOW;
    a.ring_seq    = ring_seq;

    using draft_fn = int (*)(const dflash2_fast_draft_args *);
    const int rc = reinterpret_cast<draft_fn>(s->fn_draft)(&a);
    if (rc != 0) {
        dflash2_log_outcome(false, "draft");
        return false;
    }
    dflash2_log_outcome(true, "draft step");
    return true;
}

bool llama_dflash2_fast_context(llama_context * ctx_dft, llama_context * ctx_tgt, int32_t n,
                                const int32_t * rows, const int32_t * pos, const int32_t * seq) {
    if (n <= 0) {
        return true;
    }
    if (rows == nullptr || pos == nullptr || seq == nullptr) {
        return false;
    }
    dflash2_state * s = dflash2_get(ctx_dft, ctx_tgt);
    if (s == nullptr) {
        return false;
    }

    // the target's layer inputs, written by its decode into the device buffer (rows are batch indices of that decode)
    const ggml_tensor * taps = ctx_tgt->get_layer_inp_dev();
    if (taps == nullptr || taps->buffer == nullptr || ggml_backend_buffer_is_host(taps->buffer) ||
            taps->type != GGML_TYPE_F32 || taps->ne[0] != FEAT) {
        dflash2_log_outcome(false, "context (target layer-input device buffer missing or not 4 x 2304 wide)");
        return false;
    }
    if (ggml_backend_buft_get_device(ggml_backend_buffer_get_type(taps->buffer)) != s->dev) {
        dflash2_log_outcome(false, "context (target taps on another device than the drafter)");
        return false;
    }
    for (int32_t i = 0; i < n; ++i) {
        if (rows[i] < 0 || rows[i] >= taps->ne[1] || pos[i] < 0 || seq[i] < 0 || seq[i] >= DFLASH2_FAST_MAX_SEQ) {
            dflash2_log_outcome(false, "context (row, position or sequence out of range)");
            return false;
        }
    }

    // the tap writes of the target's decode must be complete before the device reads them
    llama_synchronize(ctx_tgt);

    dflash2_fast_ctx_args a = {};
    a.weights = &s->w;
    a.n_rows  = n;
    a.taps    = (const float *) taps->data;
    a.taps_ld = (int32_t) taps->ne[0];
    a.rows    = rows;
    a.pos     = pos;
    a.seq     = seq;
    a.ring    = RING;

    using ctx_fn = int (*)(const dflash2_fast_ctx_args *);
    const int rc = reinterpret_cast<ctx_fn>(s->fn_ctx)(&a);
    if (rc != 0) {
        dflash2_log_outcome(false, "context");
        return false;
    }
    dflash2_log_outcome(true, "context K/V");
    return true;
}

static llama_context * g_chain_tgt = nullptr;
static llama_context * g_chain_dft = nullptr;

void llama_dflash2_chain_attach(llama_context * ctx_tgt, llama_context * ctx_dft) {
    g_chain_tgt = ctx_tgt;
    g_chain_dft = ctx_dft;
}

bool llama_dflash2_chain_get(llama_context ** ctx_tgt, llama_context ** ctx_dft) {
    if (!g_chain_tgt || !g_chain_dft) return false;
    if (ctx_tgt) *ctx_tgt = g_chain_tgt;
    if (ctx_dft) *ctx_dft = g_chain_dft;
    return true;
}

bool llama_dflash2_chain_round(const llama_dflash2_chain_round_args & r) {
    if (!g_chain_tgt || !g_chain_dft) return false;
    dflash2_state * s = dflash2_get(g_chain_dft, g_chain_tgt);
    if (s == nullptr || s->fn_chain == nullptr) {
        dflash2_log_outcome(false, "chain round (no state or no dflash2_fast_chain_run)");
        return false;
    }
    dflash2_fast_chain_args a = {};
    a.weights = &s->w;
    a.S = r.S; a.W = r.W;
    a.ctl = r.ctl; a.ctl_stride = r.ctl_stride; a.ctl_seq = r.ctl_seq; a.ctl_p = r.ctl_p; a.ctl_anch = r.ctl_anch;
    a.ctl_draft = r.ctl_draft;
    a.taps = r.taps; a.taps_ld = r.taps_ld;
    a.batch_pos = r.batch_pos;
    a.emb = r.emb; a.emb_stride = r.emb_stride;
    a.ring = RING; a.window = WINDOW;
    a.draft = r.draft ? 1 : 0;
    a.ev_wait = r.ev_wait; a.ev_done = r.ev_done;
    using chain_fn = int (*)(const dflash2_fast_chain_args *);
    const int rc = reinterpret_cast<chain_fn>(s->fn_chain)(&a);
    if (rc != 0) {
        dflash2_log_outcome(false, "chain round");
        return false;
    }
    return true;
}

const float * llama_dflash2_chain_prob(int dev_slot) {
    if (!g_chain_tgt || !g_chain_dft) return nullptr;
    dflash2_state * s = dflash2_get(g_chain_dft, g_chain_tgt);
    if (s == nullptr || s->fn_prob == nullptr) return nullptr;
    using prob_fn = const float * (*)(int);
    return reinterpret_cast<prob_fn>(s->fn_prob)(dev_slot);
}
