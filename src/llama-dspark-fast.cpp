#include "llama-dspark-fast.h"

#include "llama-context.h"
#include "llama-impl.h"
#include "llama-cparams.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-model.h"

#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "../ggml/src/ggml-cuda/dspark-fast/dspark-fast.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

// dflash.cpp: the shortlist head tensors (same cache and gather as graph_inkling_dspark)
bool llama_dspark_fast_shortlist(const llama_model * draft, const llama_model * target,
        const ggml_tensor ** out_w, const ggml_tensor ** fold_w, const ggml_tensor ** fold_b,
        const ggml_tensor ** ids, int64_t * n_sl);

static bool llama_dspark_fast_env(const char * name) {
    const char * e = std::getenv(name);
    return e != nullptr && std::atoi(e) != 0;
}

bool llama_dspark_fast_enabled() {
    static const bool v = llama_dspark_fast_env("DSPARK_FAST");
    return v;
}

bool llama_dspark_fast_check_enabled() {
    static const bool v = llama_dspark_fast_env("DSPARK_FAST_CHECK");
    return v;
}

namespace {

bool is_bf16(const ggml_tensor * t) { return t != nullptr && t->type == GGML_TYPE_BF16; }
bool is_f32 (const ggml_tensor * t) { return t != nullptr && t->type == GGML_TYPE_F32; }
// device-resident: the kernels dereference the tensor's data pointer on the GPU
bool on_dev (const ggml_tensor * t) { return t != nullptr && t->buffer != nullptr && !ggml_backend_buffer_is_host(t->buffer); }
// device pointer of a constant weight: its own data if device-resident, else a one-time device copy (memoized; small
// host-resident tensors only, e.g. input-layer norms / mask embeddings that llama.cpp keeps on the CPU). null: unsupported.
const void * dev_data(const ggml_tensor * t, ggml_backend_buffer_type_t dbuft) {
    if (t == nullptr || t->data == nullptr) return nullptr;
    if (on_dev(t)) return t->data;
    if (t->buffer == nullptr || dbuft == nullptr || ggml_nbytes(t) > (64u << 20)) return nullptr;
    static std::unordered_map<const ggml_tensor *, ggml_tensor *> copies;
    auto it = copies.find(t);
    if (it != copies.end()) return it->second->data;
    ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) return nullptr;
    ggml_tensor * c = ggml_dup_tensor(ctx, t);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, dbuft);
    if (buf == nullptr) { ggml_free(ctx); return nullptr; }
    ggml_backend_tensor_set(c, t->data, 0, ggml_nbytes(t));   // host-readable source (CPU_Mapped / ROCm_Host)
    copies.emplace(t, c);                                      // ctx + buf live for the process (constant weights)
    return c->data;
}

} // namespace

#define DSF_REJECT() do { static int dsf_n = 0; if (dsf_n++ < 4) LLAMA_LOG_WARN("DSPARK_FAST: gate at line %d rejected\n", __LINE__); return false; } while (0)

static bool llama_dspark_fast_draft_impl(llama_context * ctx_dft, const llama_context * ctx_tgt, const llama_dspark_fast_step & st) {
    constexpr int32_t E_HD = 128;

    const llama_model * dm = llama_get_model(ctx_dft);
    const llama_model * tm = llama_get_model(ctx_tgt);
    if (dm == nullptr || tm == nullptr || dm->arch != LLM_ARCH_DFLASH) {
        { DSF_REJECT(); }
    }
    const llama_hparams & hp = dm->hparams;
    const int32_t L = (int32_t) hp.n_layer();
    if (!hp.dflash_rnn_hidden || L <= 0 || L > DSPARK_FAST_MAX_LAYERS) {
        { DSF_REJECT(); }
    }
    if (st.n_blk <= 0 || st.W < 1 || st.n_blk * st.W > DSPARK_FAST_MAX_T) {
        { DSF_REJECT(); }
    }
    const int32_t E  = (int32_t) hp.n_embd;
    const int32_t R  = (int32_t) hp.dflash_markov_rank;
    const int32_t nh = (int32_t) hp.n_head(0);
    const int32_t nkv = (int32_t) hp.n_head_kv(0);
    const int32_t ff = (int32_t) hp.n_ff(0);
    if (R != 256 || hp.n_embd_head_k_full != E_HD || hp.n_embd_head_v_full != E_HD || hp.n_embd_head_k_swa != E_HD ||
            hp.n_embd_head_v_swa != E_HD || hp.n_rot() != E_HD ||
            nh <= 0 || nkv <= 0 || nh % nkv != 0 || E <= 0 || ff <= 0) {
        { DSF_REJECT(); }
    }
    if (llama_model_rope_type(dm) != LLAMA_ROPE_TYPE_NEOX || ctx_dft->get_rope_freq_scale() != 1.0f) {
        { DSF_REJECT(); }   // NEOX with no frequency scaling only (the device kernel implements exactly that)
    }

    // weights
    const ggml_tensor * tok_embd = tm->tok_embd;
    const ggml_tensor * tok_norm = tm->tok_norm;
    if (tok_embd == nullptr || (tok_embd->type != GGML_TYPE_BF16 && tok_embd->type != GGML_TYPE_F32) ||
            !is_f32(tok_norm) || tok_norm->ne[0] != E) {
        { DSF_REJECT(); }
    }
    if (!is_f32(dm->dspark_mask_embd) || !is_f32(dm->output_norm) || !is_f32(dm->dflash_markov_dflare_norm) ||
            !is_bf16(dm->dspark_joint_proj) || !is_f32(dm->dspark_joint_proj_b) || !is_bf16(dm->dspark_markov_w1) ||
            dm->dspark_joint_proj->ne[0] != 2 * R + 2 * E || dm->dspark_joint_proj->ne[1] != 3 * R) {
        { DSF_REJECT(); }
    }
    const int64_t n_vocab = dm->dspark_markov_w1->ne[1];

    // shortlist head (borrowed from the target output)
    const ggml_tensor * sl_w = nullptr, * sl_fw = nullptr, * sl_fb = nullptr, * sl_ids = nullptr;
    int64_t n_sl = 0;
    if (!llama_dspark_fast_shortlist(dm, tm, &sl_w, &sl_fw, &sl_fb, &sl_ids, &n_sl)) {
        { DSF_REJECT(); }
    }
    if (!is_bf16(sl_w) || sl_w->ne[0] != E || !is_bf16(sl_fw) || sl_fw->ne[0] != R || sl_fw->ne[1] != n_sl ||
            !is_f32(sl_fb) || sl_ids->type != GGML_TYPE_I32 || ggml_nelements(sl_ids) != n_sl || sl_w->ne[1] != n_sl) {
        { DSF_REJECT(); }
    }

    // f_rnn ring
    const ggml_tensor * ring = ctx_dft->get_dspark_frnn_ring();
    if (!is_f32(ring) || ring->ne[0] != E) {
        { DSF_REJECT(); }
    }

    // layers and the cache sub-caches they read
    llama_memory_t mem = llama_get_memory(ctx_dft);
    auto * iswa = dynamic_cast<llama_kv_cache_iswa *>(mem);
    if (iswa == nullptr) {
        { DSF_REJECT(); }
    }
    llama_kv_cache * kvs[2] = { iswa->get_base(), iswa->get_swa() };
    if (kvs[0] == nullptr || kvs[1] == nullptr) {
        { DSF_REJECT(); }
    }
    for (int k = 0; k < 2; ++k) {
        if (kvs[k]->get_n_stream() != 1 || kvs[k]->is_v_transposed()) {
            { DSF_REJECT(); }
        }
    }
    const int32_t n_blk = st.n_blk, W = st.W, T = n_blk * W;

    uint32_t cap_u = 0;
    for (int k = 0; k < 2; ++k) {
        cap_u = std::max<uint32_t>(cap_u, kvs[k]->dspark_fast_cell_count());
    }
    const int32_t cap = (int32_t) cap_u;
    if (cap <= 0) {
        { DSF_REJECT(); }
    }

    // per-kind (base, SWA) committed cell lists per block. Collected at the sub-cache capacity stride, then packed to
    // the largest real count so the per-step upload is a few KB, not n_blk * capacity (thread_local: no per-step alloc)
    thread_local std::vector<int32_t> cells[2], cpos[2], cnt[2];
    int32_t cap_eff = 1;
    for (int k = 0; k < 2; ++k) {
        if (cells[k].size() < (size_t) n_blk * cap) {
            cells[k].resize((size_t) n_blk * cap);
            cpos[k].resize((size_t) n_blk * cap);
        }
        cnt[k].assign((size_t) n_blk, 0);
        for (int32_t b = 0; b < n_blk; ++b) {
            const int32_t n = kvs[k]->dspark_fast_cells(st.seq[b], st.n_ctx[b], cap,
                    cells[k].data() + (size_t) b * cap, cpos[k].data() + (size_t) b * cap);
            if (n < 0) {
                { DSF_REJECT(); }
            }
            cnt[k][b] = n;
            cap_eff = std::max(cap_eff, n);
        }
    }
    for (int k = 0; k < 2; ++k) {
        for (int32_t b = 1; b < n_blk; ++b) {   // b * cap_eff <= b * cap: moving forward in place is safe
            std::memmove(cells[k].data() + (size_t) b * cap_eff, cells[k].data() + (size_t) b * cap, sizeof(int32_t) * cnt[k][b]);
            std::memmove(cpos[k].data()  + (size_t) b * cap_eff, cpos[k].data()  + (size_t) b * cap, sizeof(int32_t) * cnt[k][b]);
        }
    }

    dspark_fast_args a;
    std::memset(&a, 0, sizeof(a));
    a.n_blk = n_blk;
    a.W     = W;
    a.E     = E;
    a.n_layer = L;
    a.nh    = nh;
    a.nkv   = nkv;
    a.hd    = E_HD;
    a.ff    = ff;
    a.R     = R;
    a.N     = (int32_t) n_sl;
    a.n_vocab = (int32_t) n_vocab;
    a.n_swa = (int32_t) hp.n_swa;
    a.cap   = cap_eff;   // packed stride of the cell lists
    a.eps   = hp.f_norm_rms_eps;
    a.rope_base = ctx_dft->get_rope_freq_base();
    a.kq_scale  = hp.f_attention_scale != 0.0f ? hp.f_attention_scale : 1.0f / std::sqrt((float) E_HD);
    a.softcap   = hp.f_final_logit_softcapping;
    a.tok_embd  = tok_embd->data;
    a.tok_embd_f32 = tok_embd->type == GGML_TYPE_F32 ? 1 : 0;
    // every tensor the kernels dereference must be device-resident: small host ones get a one-time device copy
    ggml_backend_buffer_t wbuf0 = dm->layers[0].wq->buffer;
    ggml_backend_buffer_type_t dbuft = (wbuf0 != nullptr && !ggml_backend_buffer_is_host(wbuf0)) ? ggml_backend_buffer_get_type(wbuf0) : nullptr;
    auto devp = [&](const ggml_tensor * t) -> const void * {
        const void * p = dev_data(t, dbuft);
        if (p == nullptr) {
            static int dsf_nr = 0;
            if (dsf_nr++ < 4) LLAMA_LOG_WARN("DSPARK_FAST: %s is not device-resident and cannot be copied\n", t ? t->name : "(null)");
        }
        return p;
    };
    // the target keeps token_embd in host memory (CPU_Mapped with mmap, ROCm_Host when pinned): gather the anchor
    // rows here and upload them with the step pack instead of dereferencing the host pointer on the device
    std::vector<float> tok_rows;
    if (!on_dev(tok_embd)) {
        if (tok_embd->buffer == nullptr) { DSF_REJECT(); }
        const int64_t n_vocab_t = tok_embd->ne[1];
        tok_rows.resize((size_t) st.n_blk * E);
        for (int32_t b = 0; b < st.n_blk; ++b) {
            const int32_t tok = st.anchors[b];
            if (tok < 0 || tok >= n_vocab_t) { DSF_REJECT(); }
            const char * row = (const char *) tok_embd->data + (size_t) tok * tok_embd->nb[1];
            float * dst = tok_rows.data() + (size_t) b * E;
            if (tok_embd->type == GGML_TYPE_F32) {
                std::memcpy(dst, row, sizeof(float) * E);
            } else {
                const uint16_t * src = (const uint16_t *) row;
                for (int32_t e = 0; e < E; ++e) {
                    const uint32_t u = (uint32_t) src[e] << 16;
                    std::memcpy(dst + e, &u, sizeof(float));
                }
            }
        }
        a.h_tok_rows = tok_rows.data();
    }
    a.tok_norm     = (const float *) devp(tok_norm);
    a.mask_embd    = (const float *) devp(dm->dspark_mask_embd);
    a.output_norm  = (const float *) devp(dm->output_norm);
    a.dflare_norm  = (const float *) devp(dm->dflash_markov_dflare_norm);
    a.joint_w      = devp(dm->dspark_joint_proj);
    a.joint_b      = (const float *) devp(dm->dspark_joint_proj_b);
    a.markov_w1    = devp(dm->dspark_markov_w1);
    a.sl_out_w     = devp(sl_w);
    a.sl_fold_w    = devp(sl_fw);
    a.sl_fold_b    = (const float *) devp(sl_fb);
    a.sl_ids       = (const int32_t *) devp(sl_ids);
    a.ring         = (const float *) (on_dev(ring) ? ring->data : nullptr);   // written per step: never copied
    if (!a.tok_norm || !a.mask_embd || !a.output_norm || !a.dflare_norm || !a.joint_w || !a.joint_b || !a.markov_w1 ||
            !a.sl_out_w || !a.sl_fold_w || !a.sl_fold_b || !a.sl_ids || !a.ring) {
        DSF_REJECT();
    }
    a.h_anchor     = st.anchors;
    a.h_ring_idx   = st.ring_idx;
    a.h_out_ids    = st.out_ids;
    a.h_out_margin = st.out_margin;
    for (int k = 0; k < 2; ++k) {
        a.h_cell[k]    = cells[k].data();
        a.h_cellpos[k] = cpos[k].data();
        a.h_cell_n[k]  = cnt[k].data();
    }

    static_assert(sizeof(llama_pos) == sizeof(int32_t), "dspark-fast: llama_pos must be int32");
    a.h_pos = reinterpret_cast<const int32_t *>(st.pos);

    for (int32_t il = 0; il < L; ++il) {
        const bool swa = hp.is_swa(il);
        const int  k   = swa ? 1 : 0;
        const llama_layer & ly = dm->layers[il];
        dspark_fast_layer & d = a.layer[il];
        d.attn_norm = devp(ly.attn_norm);
        d.wq = devp(ly.wq);
        d.wk = devp(ly.wk);
        d.wv = devp(ly.wv);
        d.wo = devp(ly.wo);
        d.q_norm = devp(ly.attn_q_norm);
        d.k_norm = devp(ly.attn_k_norm);
        d.ffn_norm = devp(ly.ffn_norm);
        d.ffn_gate = devp(ly.ffn_gate);
        d.ffn_up   = devp(ly.ffn_up);
        d.ffn_down = devp(ly.ffn_down);
        if (!d.attn_norm || !d.wq || !d.wk || !d.wv || !d.wo || !d.q_norm || !d.k_norm || !d.ffn_norm || !d.ffn_gate ||
                !d.ffn_up || !d.ffn_down) {
            DSF_REJECT();
        }
        ggml_tensor * kt = kvs[k]->get_k_storage(il);
        ggml_tensor * vt = kvs[k]->get_v_storage(il);
        if (kt == nullptr || vt == nullptr || kt->type != GGML_TYPE_F16 || vt->type != GGML_TYPE_F16 ||
                kt->ne[0] != nkv * E_HD || vt->ne[0] != nkv * E_HD || kt->nb[0] != sizeof(uint16_t) ||
                kt->nb[1] != vt->nb[1]) {
            { DSF_REJECT(); }
        }
        d.k_cache = kt->data;
        d.v_cache = vt->data;
        d.cache_row_halves = (int64_t) (kt->nb[1] / sizeof(uint16_t));
        d.is_swa = swa ? 1 : 0;
    }

    // dispatch: the backend registry of the draft weights' device exposes the device entry point
    ggml_backend_buffer_t wbuf = dm->layers[0].wq->buffer;
    if (wbuf == nullptr || ggml_backend_buffer_get_type(wbuf) == nullptr ||
            ggml_backend_buft_is_host(ggml_backend_buffer_get_type(wbuf))) {
        { DSF_REJECT(); }
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(wbuf));
    ggml_backend_reg_t reg = dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) {
        { DSF_REJECT(); }
    }
    using run_fn = int (*)(const dspark_fast_args *);
    void * fp = ggml_backend_reg_get_proc_address(reg, "dspark_fast_run");
    if (fp == nullptr) {
        { DSF_REJECT(); }
    }

    // the ggml inject decode on ctx_dft must be complete before the device reads the cache and the f_rnn ring
    llama_synchronize(ctx_dft);

    const int rc = reinterpret_cast<run_fn>(fp)(&a);
    if (rc != 0) {
        { DSF_REJECT(); }
    }
    // rows with i == 0 are the anchors (the device writes rows i >= 1 only)
    for (int32_t b = 0; b < n_blk; ++b) {
        st.out_ids[(size_t) b * W]    = st.anchors[b];
        st.out_margin[(size_t) b * W] = 0.0f;
    }
    (void) T;
    return true;
}

// one log line per outcome (first success, first fallback) so a run shows whether the engine draft step was used
bool llama_dspark_fast_draft(llama_context * ctx_dft, const llama_context * ctx_tgt, const llama_dspark_fast_step & st) {
    static bool logged_ok = false;
    static bool logged_no = false;
    const bool ok = llama_dspark_fast_draft_impl(ctx_dft, ctx_tgt, st);
    if (ok && !logged_ok) {
        logged_ok = true;
        LLAMA_LOG_INFO("%s: DSPARK_FAST: draft step on engine kernels (blocks %d, width %d)\n", __func__, (int) st.n_blk, (int) st.W);
    } else if (!ok && !logged_no) {
        logged_no = true;
        LLAMA_LOG_WARN("%s: DSPARK_FAST: unsupported configuration (shape, weights, cache layout, or missing env), ggml draft used\n", __func__);
    }
    return ok;
}
