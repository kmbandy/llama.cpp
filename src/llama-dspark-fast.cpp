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

#if defined(GGML_USE_HIP) || defined(GGML_USE_CUDA)
#include "../ggml/src/ggml-cuda/mt_turbo_fp8_lut_registry.h"
#include "ggml-cuda.h"
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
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

// device buffer type of the first device-resident tensor (drafter layer weights may be host-resident)
ggml_backend_buffer_type_t dev_buft_of(std::initializer_list<const ggml_tensor *> ts) {
    for (const ggml_tensor * t : ts) {
        if (on_dev(t)) return ggml_backend_buffer_get_type(t->buffer);
    }
    return nullptr;
}

// device pointer of a GEMV weight: host-resident ones pass their host pointer when ml8 is on (the device quantizes it
// once, DSPARK_FAST_ML8 / DSPARK_FAST_HEAD_ML8); otherwise dev_data (small host tensors are copied, others null)
const void * wptr(const ggml_tensor * t, bool ml8, ggml_backend_buffer_type_t dbuft) {
    if (on_dev(t)) return t->data;
    if (ml8 && t != nullptr && t->buffer != nullptr && ggml_backend_buffer_is_host(t->buffer) && t->data != nullptr) {
        return t->data;
    }
    return dev_data(t, dbuft);
}

// ml8_4_kv K / V cache (GGML_TYPE_TURBO4_FP8_BS256, one type for both): ne[0] = nkv * 128, row = nkv / 2 blocks of 162 B
bool ml8_cache_ok(const ggml_tensor * kt, const ggml_tensor * vt, int32_t nkv) {
    return kt != nullptr && vt != nullptr && kt->type == GGML_TYPE_TURBO4_FP8_BS256 && vt->type == kt->type &&
           nkv > 0 && nkv % 2 == 0 && kt->ne[0] == (int64_t) nkv * 128 && vt->ne[0] == kt->ne[0] &&
           kt->nb[0] == ggml_type_size(kt->type) && kt->nb[1] == vt->nb[1] &&
           kt->nb[1] == (size_t) (nkv / 2) * ggml_type_size(kt->type) && on_dev(kt) && on_dev(vt);
}

#if defined(GGML_USE_HIP) || defined(GGML_USE_CUDA)
// the HIP device that owns a KV tensor's buffer, or -1 (as llama_turbo_fp8_dev_of in llama-kv-cache.cpp)
int ml8_dev_of(const ggml_tensor * t) {
    while (t != nullptr && t->buffer == nullptr && t->view_src != nullptr) {
        t = t->view_src;
    }
    if (t == nullptr || t->buffer == nullptr) {
        return -1;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
    for (int i = 0; i < ggml_backend_cuda_get_device_count(); ++i) {
        if (buft == ggml_backend_cuda_buffer_type(i)) {
            return i;
        }
    }
    return -1;
}

// centroid LUTs of layer il, resolved on the K tensor's device (the V tensor must be on the same device)
bool ml8_luts(int32_t il, const ggml_tensor * kt, const ggml_tensor * vt, const uint8_t ** lut_k, const uint8_t ** lut_v) {
    const int dev = ml8_dev_of(kt);
    if (dev < 0 || ml8_dev_of(vt) != dev) {
        return false;
    }
    *lut_k = mt_turbo_fp8::get_lut_device_ptr_on(il, mt_turbo_fp8::KV_K, dev);
    *lut_v = mt_turbo_fp8::get_lut_device_ptr_on(il, mt_turbo_fp8::KV_V, dev);
    return *lut_k != nullptr && *lut_v != nullptr;
}
#else
bool ml8_luts(int32_t, const ggml_tensor *, const ggml_tensor *, const uint8_t **, const uint8_t **) {
    return false;
}
#endif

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

    // the cache capacity is only checked here, not used as a size: the host lists scale with the live cells
    if (kvs[0]->dspark_fast_cell_count() == 0 && kvs[1]->dspark_fast_cell_count() == 0) {
        { DSF_REJECT(); }
    }

    // per-kind (base, SWA) committed cell lists per block, packed at the largest live count of the kind
    // (thread_local: no per-step alloc). DSPARK_VR_CELLS=0: one shared stride for both kinds (legacy)
    thread_local std::vector<int32_t> cells[2], cpos[2], cnt[2];
    static const bool vr_cells = [] { const char * e = std::getenv("DSPARK_VR_CELLS"); return e == nullptr || std::atoi(e) != 0; }();
    int32_t cap_eff[2] = { 1, 1 };
    for (int k = 0; k < 2; ++k) {
        cnt[k].assign((size_t) n_blk, 0);
        for (int32_t b = 0; b < n_blk; ++b) {
            const int32_t n = kvs[k]->dspark_fast_cells_count(st.seq[b], st.n_ctx[b]);
            cnt[k][b] = n;
            cap_eff[k] = std::max(cap_eff[k], n);
        }
    }
    if (!vr_cells) {
        cap_eff[0] = cap_eff[1] = std::max(cap_eff[0], cap_eff[1]);
    }
    for (int k = 0; k < 2; ++k) {
        if (cells[k].size() < (size_t) n_blk * cap_eff[k]) {
            cells[k].resize((size_t) n_blk * cap_eff[k]);
            cpos[k].resize((size_t) n_blk * cap_eff[k]);
        }
        for (int32_t b = 0; b < n_blk; ++b) {
            const int32_t n = kvs[k]->dspark_fast_cells(st.seq[b], st.n_ctx[b], cap_eff[k],
                    cells[k].data() + (size_t) b * cap_eff[k], cpos[k].data() + (size_t) b * cap_eff[k]);
            if (n != cnt[k][b]) {
                { DSF_REJECT(); }
            }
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
    a.cap   = std::max(cap_eff[0], cap_eff[1]);   // packed stride of the cell lists (max over kinds)
    a.cap_k[0] = cap_eff[0];                      // per-kind packed stride
    a.cap_k[1] = cap_eff[1];
    a.eps   = hp.f_norm_rms_eps;
    a.rope_base = ctx_dft->get_rope_freq_base();
    a.kq_scale  = hp.f_attention_scale != 0.0f ? hp.f_attention_scale : 1.0f / std::sqrt((float) E_HD);
    a.softcap   = hp.f_final_logit_softcapping;
    a.tok_embd  = tok_embd->data;
    a.tok_embd_f32 = tok_embd->type == GGML_TYPE_F32 ? 1 : 0;
    // every tensor the kernels dereference must be device-resident: small host ones get a one-time device copy
    ggml_backend_buffer_type_t dbuft = dev_buft_of({ dm->layers[0].wq, dm->dspark_markov_w1, dm->output_norm });
    static const bool ml8_layers = [] { const char * e = std::getenv("DSPARK_FAST_ML8"); return e && std::atoi(e) != 0; }();
    static const bool ml8_head   = [] { const char * e = std::getenv("DSPARK_FAST_HEAD_ML8"); return e && std::atoi(e) != 0; }();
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
    a.sl_out_w     = wptr(sl_w, ml8_head, dbuft);
    a.sl_fold_w    = wptr(sl_fw, ml8_layers, dbuft);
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
        d.wq = wptr(ly.wq, ml8_layers, dbuft);
        d.wk = wptr(ly.wk, ml8_layers, dbuft);
        d.wv = wptr(ly.wv, ml8_layers, dbuft);
        d.wo = wptr(ly.wo, ml8_layers, dbuft);
        d.q_norm = devp(ly.attn_q_norm);
        d.k_norm = devp(ly.attn_k_norm);
        d.ffn_norm = devp(ly.ffn_norm);
        d.ffn_gate = wptr(ly.ffn_gate, ml8_layers, dbuft);
        d.ffn_up   = wptr(ly.ffn_up, ml8_layers, dbuft);
        d.ffn_down = wptr(ly.ffn_down, ml8_layers, dbuft);
        if (!d.attn_norm || !d.wq || !d.wk || !d.wv || !d.wo || !d.q_norm || !d.k_norm || !d.ffn_norm || !d.ffn_gate ||
                !d.ffn_up || !d.ffn_down) {
            DSF_REJECT();
        }
        ggml_tensor * kt = kvs[k]->get_k_storage(il);
        ggml_tensor * vt = kvs[k]->get_v_storage(il);
        const bool f16 = kt != nullptr && vt != nullptr && kt->type == GGML_TYPE_F16 && vt->type == GGML_TYPE_F16;
        if (f16) {
            if (kt->ne[0] != nkv * E_HD || vt->ne[0] != nkv * E_HD || kt->nb[0] != sizeof(uint16_t) ||
                    kt->nb[1] != vt->nb[1]) {
                { DSF_REJECT(); }
            }
        } else if (!ml8_cache_ok(kt, vt, nkv) || !ml8_luts(il, kt, vt, &d.lut_k, &d.lut_v)) {
            { DSF_REJECT(); }
        }
        d.k_cache = kt->data;
        d.v_cache = vt->data;
        d.cache_row_halves = f16 ? (int64_t) (kt->nb[1] / sizeof(uint16_t)) : 0;
        d.kv_ml8 = f16 ? 0 : 1;
        d.cache_row_bytes = f16 ? 0 : (int64_t) kt->nb[1];
        if (f16) {
            d.lut_k = nullptr;
            d.lut_v = nullptr;
        }
        d.is_swa = swa ? 1 : 0;
        d.n_cells = kt->ne[1];
    }

    // DSPARK_FAST_KV_ML8: hand the cells written since the last run to the device (it re-quantizes them into the shadow)
    static const bool kv_ml8 = [] { const char * e = std::getenv("DSPARK_FAST_KV_ML8"); return e && std::atoi(e) != 0; }();
    // DSPARK_FAST_KV_ML8_CMP=1: fixed-trajectory comparison of the shadow (ml8_4) draft ids against the f16 ids (below)
    static const bool kv_ml8_cmp = [] { const char * e = std::getenv("DSPARK_FAST_KV_ML8_CMP"); return e && std::atoi(e) != 0; }();
    static std::vector<int32_t> dirty_hold[2];
    // an ml8_4_kv cache is read directly: no f16 shadows (kv_ml8 wins over the shadow env switches)
    bool cache_ml8 = false;
    for (int32_t il = 0; il < L; ++il) {
        cache_ml8 = cache_ml8 || a.layer[il].kv_ml8 != 0;
    }
    const bool ml8_hand = (kv_ml8 || kv_ml8_cmp) && !cache_ml8;   // the comparison keeps the shadows in sync as well
    a.kv_ml8 = ml8_hand ? 1 : 0;
    for (int k = 0; k < 2; ++k) {
        a.h_dirty[k] = nullptr; a.n_dirty[k] = 0;
        if (!ml8_hand) continue;
        kvs[k]->dspark_dirty_enable();
        dirty_hold[k].swap(kvs[k]->dspark_dirty());
        kvs[k]->dspark_dirty().clear();
        a.h_dirty[k] = dirty_hold[k].data();
        a.n_dirty[k] = (int32_t) dirty_hold[k].size();
    }

    // dispatch: the backend registry of the draft weights' device exposes the device entry point
    if (dbuft == nullptr || ggml_backend_buft_is_host(dbuft)) {
        { DSF_REJECT(); }
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(dbuft);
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

    const run_fn run = reinterpret_cast<run_fn>(fp);
    if (!kv_ml8_cmp || cache_ml8) {
        const int rc = run(&a);
        if (rc != 0) {
            { DSF_REJECT(); }
        }
    } else {
        // shadow path first (it also performs the dirty sync), its ids are kept aside
        const int rc_q = run(&a);
        if (rc_q != 0) {
            { DSF_REJECT(); }
        }
        const size_t n_ids = (size_t) n_blk * (size_t) W;
        std::vector<int32_t> ids_q(a.h_out_ids, a.h_out_ids + n_ids);
        // then the f16 path on the same inputs; its results stay in st.out_ids / st.out_margin (trajectory follows f16)
        a.n_dirty[0] = a.n_dirty[1] = 0;
        a.kv_ml8 = 0;
        const int rc = run(&a);
        if (rc != 0) {
            { DSF_REJECT(); }
        }
        // per block b and draft row i = 1 .. W-1 (row 0 is the anchor): count differing ids and the first divergence
        static long long cmp_calls = 0, cmp_blocks = 0, cmp_rows = 0, cmp_differ = 0, cmp_identical = 0;
        static long long cmp_hist[16] = {};
        ++cmp_calls;
        for (int32_t b = 0; b < n_blk; ++b) {
            int first = -1;
            for (int32_t i = 1; i < W; ++i) {
                const size_t r = (size_t) b * W + i;
                ++cmp_rows;
                if (ids_q[r] != st.out_ids[r]) {
                    ++cmp_differ;
                    if (first < 0) {
                        first = i;
                    }
                }
            }
            ++cmp_blocks;
            if (first < 0) {
                ++cmp_identical;
            } else {
                ++cmp_hist[first];
            }
        }
        if (cmp_calls % 200 == 0) {
            std::string hist;
            for (int32_t i = 1; i < W; ++i) {
                hist += " i" + std::to_string(i) + " " + std::to_string(cmp_hist[i]);
            }
            LLAMA_LOG_WARN("DSPARK_FAST_KV_ML8_CMP calls %lld blocks %lld draft rows %lld differ %lld (%.2f%%) first-diff hist%s ... identical blocks %lld\n",
                    cmp_calls, cmp_blocks, cmp_rows, cmp_differ,
                    cmp_rows > 0 ? 100.0 * (double) cmp_differ / (double) cmp_rows : 0.0, hist.c_str(), cmp_identical);
        }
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

// ---- DSPARK_FAST_INJ ---------------------------------------------------------------------------------------------

static std::atomic<bool> g_dspark_inj_forced_off{false};

bool llama_dspark_fast_inj_enabled() {
    static const bool v = llama_dspark_fast_env("DSPARK_FAST_INJ");
    return v && !g_dspark_inj_forced_off.load();
}

void llama_dspark_fast_inj_force_off() {
    g_dspark_inj_forced_off.store(true);
}

int32_t llama_dspark_fast_inj_max_rows() {
    return DSPARK_INJ_MAX_T;
}

bool llama_dspark_fast_inj_check_enabled() {
    static const bool v = llama_dspark_fast_env("DSPARK_FAST_INJ_CHECK");
    return v;
}

bool llama_dspark_fast_inj_applies(const llama_model * dm, int32_t n_tokens) {
    if (!llama_dspark_fast_inj_enabled() || dm == nullptr || n_tokens < 1 || n_tokens > DSPARK_INJ_MAX_T) {
        return false;
    }
    if (dm->arch != LLM_ARCH_DFLASH || !dm->hparams.dflash_rnn_hidden || dm->dflash_fuse_weight == nullptr) {
        return false;
    }
    const llama_hparams & hp = dm->hparams;
    const int64_t E = hp.n_embd, L = hp.n_layer();
    if (L <= 0 || L > DSPARK_FAST_MAX_LAYERS || hp.n_embd_inp_enc() % E != 0 || hp.n_embd_head_k_full != 128 ||
            hp.n_embd_head_k_swa != 128) {
        return false;
    }
    const int64_t n_taps = hp.n_embd_inp_enc() / E;
    const ggml_tensor * fw = dm->dflash_fuse_weight;
    if (n_taps < 1 || n_taps > 8 || !is_f32(fw) || fw->ne[0] != n_taps || fw->ne[1] != L + 1) {
        return false;
    }
    const int64_t KD = (int64_t) hp.n_head_kv(0) * 128;
    for (int64_t il = 0; il < L; ++il) {
        const llama_layer & ly = dm->layers[il];
        if (!is_bf16(ly.dflash_wk_ctx) || !is_bf16(ly.dflash_wv_ctx) || !is_f32(ly.dflash_dflare_norm) ||
                !is_f32(ly.dflash_k_norm_ctx) || ly.dflash_wk_ctx->ne[0] != E || ly.dflash_wk_ctx->ne[1] != KD ||
                ly.dflash_wv_ctx->ne[0] != E || ly.dflash_wv_ctx->ne[1] != KD || ly.dflash_k_norm_ctx->ne[0] != 128 ||
                (int64_t) hp.n_head_kv(il) * 128 != KD) {
            return false;
        }
    }
    return llama_model_rope_type(dm) == LLAMA_ROPE_TYPE_NEOX;
}

bool llama_dspark_fast_inj_skip_graph(const llama_model * dm, int32_t n_tokens) {
    return !llama_dspark_fast_inj_check_enabled() && llama_dspark_fast_inj_applies(dm, n_tokens);
}

bool llama_dspark_fast_inject(llama_context * ctx_dft, const llama_context * ctx_tgt, int32_t n, const int32_t * rows,
                              const llama_pos * pos, const llama_seq_id * seq, const int64_t * ring_idx) {
    static int n_fail_log = 0;
    auto fail = [&](const char * why) {
        if (n_fail_log++ < 4) LLAMA_LOG_WARN("DSPARK_FAST_INJ: %s\n", why);
        return false;
    };
    const llama_model * dm = llama_get_model(ctx_dft);
    if (!llama_dspark_fast_inj_applies(dm, n)) return fail("not applicable");
    const llama_hparams & hp = dm->hparams;
    const int32_t E = (int32_t) hp.n_embd, L = (int32_t) hp.n_layer();
    const int32_t n_taps = (int32_t) (hp.n_embd_inp_enc() / E);
    if (ctx_dft->get_rope_freq_scale() != 1.0f) return fail("rope freq scale");

    const ggml_tensor * taps = ctx_tgt->get_layer_inp_dev();
    if (!on_dev(taps) || taps->type != GGML_TYPE_F32 || taps->ne[0] != (int64_t) n_taps * E) return fail("target taps buffer");
    const ggml_tensor * ring = ctx_dft->get_dspark_frnn_ring();
    if (!on_dev(ring) || !is_f32(ring) || ring->ne[0] != E) return fail("f_rnn ring");

    llama_memory_t mem = llama_get_memory(ctx_dft);
    auto * iswa = dynamic_cast<llama_kv_cache_iswa *>(mem);
    if (iswa == nullptr || iswa->get_base() == nullptr || iswa->get_swa() == nullptr) return fail("cache is not iswa");
    llama_kv_cache * kvs[2] = { iswa->get_base(), iswa->get_swa() };

    // cell of every token in each sub-cache: the last applied ubatch (this injection) matched by (seq, pos)
    std::vector<int32_t> cell[2];
    for (int k = 0; k < 2; ++k) {
        if (kvs[k]->get_n_stream() != 1 || kvs[k]->is_v_transposed()) return fail("cache layout");
        const auto & li = kvs[k]->dspark_last_idx();
        const auto & lp = kvs[k]->dspark_last_pos();
        const auto & ls = kvs[k]->dspark_last_seq();
        if ((int32_t) li.size() != n) return fail("last ubatch size != injection rows");
        cell[k].assign(n, -1);
        for (int32_t t = 0; t < n; ++t) {
            for (size_t j = 0; j < li.size(); ++j) {
                if (lp[j] == pos[t] && ls[j] == seq[t]) { cell[k][t] = li[j]; break; }
            }
            if (cell[k][t] < 0) return fail("token cell not found");
        }
    }

    ggml_backend_buffer_type_t dbuft = dev_buft_of({ dm->layers[0].dflash_wk_ctx, dm->layers[0].wq, dm->dspark_markov_w1, dm->output_norm });
    static const bool ml8_layers = [] { const char * e = std::getenv("DSPARK_FAST_ML8"); return e && std::atoi(e) != 0; }();
    dspark_fast_inj_args a;
    std::memset(&a, 0, sizeof(a));
    a.n = n; a.E = E; a.n_layer = L; a.nkv = (int32_t) hp.n_head_kv(0); a.hd = 128; a.n_taps = n_taps;
    a.eps = hp.f_norm_rms_eps;
    a.rope_base = ctx_dft->get_rope_freq_base();
    a.taps = (const float *) taps->data;
    a.taps_ld = taps->ne[0];
    a.fuse_w = (const float *) dev_data(dm->dflash_fuse_weight, dbuft);
    a.ring = (float *) ring->data;
    a.h_rows = rows;
    a.h_ring_idx = ring_idx;
    static_assert(sizeof(llama_pos) == sizeof(int32_t), "llama_pos must be int32");
    a.h_pos = reinterpret_cast<const int32_t *>(pos);
    a.h_cell[0] = cell[0].data();
    a.h_cell[1] = cell[1].data();
    float err[24] = {};   // device INJ_ERR_WORDS: maxima, counts, ml8 first-mismatch record
    a.check = llama_dspark_fast_inj_check_enabled() ? 1 : 0;
    a.h_err = err;
    if (a.fuse_w == nullptr) return fail("fuse weight not device-resident");
    for (int32_t il = 0; il < L; ++il) {
        const llama_layer & ly = dm->layers[il];
        const int k = hp.is_swa(il) ? 1 : 0;
        dspark_fast_inj_layer & d = a.layer[il];
        // check mode runs the bf16 K/V GEMMs (no ML8 copy), so a host-resident wk / wv cannot be used there
        if (a.check && (!on_dev(ly.dflash_wk_ctx) || !on_dev(ly.dflash_wv_ctx))) return fail("host weights in check mode");
        const bool ml8_gemm = ml8_layers && !a.check;   // same as gemm_ml8 in dspark_fast_inject_run
        d.wk = wptr(ly.dflash_wk_ctx, ml8_gemm, dbuft);
        d.wv = wptr(ly.dflash_wv_ctx, ml8_gemm, dbuft);
        d.dflare_norm = (const float *) dev_data(ly.dflash_dflare_norm, dbuft);
        d.k_norm = (const float *) dev_data(ly.dflash_k_norm_ctx, dbuft);
        ggml_tensor * kt = kvs[k]->get_k_storage(il);
        ggml_tensor * vt = kvs[k]->get_v_storage(il);
        if (!d.wk || !d.wv || !d.dflare_norm || !d.k_norm) return fail("weights not device-resident");
        const bool f16 = kt != nullptr && vt != nullptr && kt->type == GGML_TYPE_F16 && vt->type == GGML_TYPE_F16;
        if (f16 ? (kt->ne[0] != (int64_t) a.nkv * 128 || vt->ne[0] != (int64_t) a.nkv * 128 || kt->nb[1] != vt->nb[1] ||
                   !on_dev(kt) || !on_dev(vt))
                : !ml8_cache_ok(kt, vt, a.nkv)) {
            return fail("cache K/V storage");
        }
        if (!f16 && !ml8_luts(il, kt, vt, &d.lut_k, &d.lut_v)) return fail("ml8 cache LUTs");
        d.k_cache = kt->data;
        d.v_cache = vt->data;
        d.cache_row_halves = f16 ? (int64_t) (kt->nb[1] / sizeof(uint16_t)) : 0;
        d.kv_ml8 = f16 ? 0 : 1;
        d.cache_row_bytes = f16 ? 0 : (int64_t) kt->nb[1];
        if (f16) {
            d.lut_k = nullptr;
            d.lut_v = nullptr;
        }
        d.is_swa = k;
    }

    if (dbuft == nullptr) return fail("no device buffer type");
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(dbuft);
    ggml_backend_reg_t reg = dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
    void * fp = reg != nullptr ? ggml_backend_reg_get_proc_address(reg, "dspark_fast_inject_run") : nullptr;
    if (fp == nullptr) return fail("no dspark_fast_inject_run entry");

    // the injection graph (cell bookkeeping, and in check mode the K/V / ring writes) must be complete
    llama_synchronize(ctx_dft);
    using run_fn = int (*)(const dspark_fast_inj_args *);
    const int rc = reinterpret_cast<run_fn>(fp)(&a);
    if (rc != 0) return fail("device run failed");

    static int n_ok = 0;
    if (n_ok++ == 0) LLAMA_LOG_WARN("DSPARK_FAST_INJ: injection K/V and f_rnn rows on engine kernels (%s)\n", a.check ? "check" : "active");
    if (a.check) {
        if (a.layer[0].kv_ml8 != 0) {
            // ml8: err[0] / err[2] are the max dequant diffs of K / V, err[6] / err[7] the differing blocks
            static int n_ml8_chk = 0;
            if (n_ml8_chk++ < 5) {
                LLAMA_LOG_WARN("DSPARK_FAST_INJ_CHECK ml8 n=%d: differing blocks K %d V %d (of %lld each) | max dequant diff K %.3g V %.3g "
                               "| ring abs %.3g rel %.3g\n",
                               n, (int) err[6], (int) err[7], (long long) n * L * (a.nkv / 2), err[0], err[2], err[4], err[5]);
            }
            // first mismatch of the process, once: raw words 8..21 written by the device (flag, token, kind, layer, block, cell, bytes)
            static bool logged_first = false;
            uint32_t rec[14];
            std::memcpy(rec, &err[8], sizeof(rec));
            if (rec[0] != 0 && !logged_first) {
                logged_first = true;
                const uint8_t * b = reinterpret_cast<const uint8_t *>(&err[14]);
                char gh[3 * 16 + 1], fh[3 * 16 + 1];
                for (int i = 0; i < 16; ++i) {
                    std::snprintf(gh + 3 * i, 4, " %02x", (unsigned) b[i]);
                    std::snprintf(fh + 3 * i, 4, " %02x", (unsigned) b[16 + i]);
                }
                // rec: [0] flag, [1] token, [2] layer, [3] block, [4] kind (0 K, 1 V), [5] cell
                LLAMA_LOG_WARN("DSPARK_FAST_INJ_CHECK ml8 first mismatch: %s token %u layer %u block %u cell %u\n"
                               "  ggml row [0..15]:%s\n  fast blk [0..15]:%s\n",
                               rec[4] == 0 ? "K" : "V", rec[1], rec[2], rec[3], rec[5], gh, fh);
            }
        } else {
            static float worst[6] = {};
            static int n_chk = 0;
            for (int i = 0; i < 6; ++i) worst[i] = std::max(worst[i], err[i]);
            if (n_chk < 5 || n_chk % 100 == 0) {
                LLAMA_LOG_WARN("DSPARK_FAST_INJ_CHECK #%d n=%d: K abs %.3g rel %.3g | V abs %.3g rel %.3g | ring abs %.3g rel %.3g "
                               "(worst so far K %.3g/%.3g V %.3g/%.3g ring %.3g/%.3g)\n", n_chk, n, err[0], err[1], err[2], err[3],
                               err[4], err[5], worst[0], worst[1], worst[2], worst[3], worst[4], worst[5]);
            }
            ++n_chk;
        }
    }
    return true;
}
