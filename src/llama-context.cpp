#include "llama-context.h"


#include "pipeline/pipe-tp-comm.h"
#include "pipeline/pipe-tp-msg.h"

#include "ggml.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "../ggml/src/ggml-impl.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-memory.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-recurrent.h"
#include "llama-kv-cache-paged.h"
#include "memory-tier/mt-tiered.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-ml8-registry.h"
#include "llama-weight-pager.h"
#include "weight-pager/wp-pager.h"
#include "weight-pager/wp-eval-cb.h"
#include "weight-pager/wp-pager-set.h"
#include "llama-moe-cache.h"
#include "llama-ext.h"
#include "llama-sampler.h"
#include "llama.h"
#include "pipeline/pipe-expert-dispatch-graph.h"
#include "pipeline/pipe-local-experts.h"
#include "pipeline/pipe-span-trace.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cinttypes>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <unistd.h>  // getpid (WP_ROUTER_SCORE_LOG)
#include <unordered_map>
#include <unordered_set>
#include <vector>

// WP ubatch-width hint into ggml-cuda's graph-capture prefill classifier
// (defined in ggml-cuda.cu; weak so CPU/Vulkan-only builds link clean).
extern "C" void ggml_cuda_wp_set_ubatch_width_hint(int32_t n_tokens) __attribute__((weak));

// WP_DRAFT_STATS: live hipGraph/cudaGraph counters, per backend (defined in
// ggml-cuda.cu, already exported for the worker's 5s banner -- see
// ggml/include/ggml-cuda.h). Same weak-symbol pattern as the hint above: null
// on any build that doesn't link ggml-cuda's wp extensions.
extern "C" bool ggml_backend_cuda_wp_graph_counts(
        ggml_backend_t backend,
        uint64_t * captures, uint64_t * replays, uint64_t * fallbacks,
        uint64_t * cap_newkey, uint64_t * cap_lru) __attribute__((weak));

//
// llama_context
//

// WP_CED_NAN_TRACE=1 (2026-09-22, CED prefill trim NaN investigation):
// env-gated, post-compute, read-only finite check on a fixed watch-list of
// CED-relevant named tensors (src/models/deepseek41.cpp's `cb(...)` calls
// format node names as "<label>-<il>"). Installed as a
// ggml_backend_sched eval-callback -- the same mechanism
// examples/eval-callback and wp::weight_pager_eval_cb already use -- which
// only ever reads tensor data back to the host AFTER the scheduler has
// computed and synchronized it (ggml-backend.cpp's
// ggml_backend_sched_graph_compute_async: `ggml_backend_graph_compute_async`
// then `synchronize_backend` then the ask=false callback). It inserts no
// new ggml op into the graph and does not alter graph topology, so it
// cannot reproduce the earlier ggml_map_custom1_inplace interference (that
// bug came from adding a graph NODE that itself forced a CPU<->GPU split
// and corrupted k_idxs -- this is not a node, it is a scheduler-level hook
// that fires after nodes already have their real, final values). Default
// off; a single memoized getenv check is the only cost when unset.
//
// Caveat, stated rather than hidden: `model.wp_pager` (the weight pager)
// ALREADY installs its own eval-callback unconditionally whenever paging is
// enabled (see the two `ggml_backend_sched_set_eval_callback` call sites
// below), completely replacing `cparams.cb_eval` rather than composing with
// it. Since this deployment routes MoE work through the weight pager, this
// trace chains onto that existing callback (calls it first, unchanged, on
// both ask=true and ask=false) rather than assuming cparams.cb_eval is
// live. On ask=true this trace ORs its own "I want this tensor" decision
// onto the pager's -- it can only ever ADD sync points for nodes the pager
// wasn't already going to stop at, never remove one the pager needed -- so
// the pager's own patching behavior is unperturbed. The scheduler already
// runs every node through this same ask/ask=false round trip whenever the
// pager is active (that is the pager's normal mode of operation, not
// something this trace introduces), so the "does the instrument disable
// CUDA/HIP graph capture or op fusion" concern that would otherwise apply
// to a plain cb_eval install does not add a NEW mode here -- it is already
// the deployment's normal mode when the pager is active. The one thing this
// trace changes beyond the pager's existing behavior is: a few additional
// nodes (the watch-list) now also get individually synced+read back, which
// can only ever split what would otherwise be a fused multi-node
// sub-dispatch into more, smaller ones for those specific nodes -- it
// cannot change which kernel runs or what values it produces.
static bool wp_ced_nan_trace_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("WP_CED_NAN_TRACE");
        return e != nullptr && strcmp(e, "1") == 0;
    }();
    return enabled;
}

static bool wp_ced_nan_trace_watch(const char * name) {
    // WP_CED_NAN_TRACE_ALL=1: watch every tensor, not just the CED stems below
    static const bool all = [] { const char * e = getenv("WP_CED_NAN_TRACE_ALL"); return e && e[0] == '1'; }();
    if (all) {
        return true;
    }
    static const char * const stems[] = {
        "qr-", "q-", "kv-", "comp_state_kv-", "comp_state_score-",
        "idx_k_new-", "comp_kv_rot-", "raw_k-", "comp_k-", "k_all-",
        "kq_mask-", "comp_top_k_mask-", "attn_out_raw-", "hc_attn_pre-",
        "hc_attn_post-", "hc_attn_post_ffn_scope_narrow-", "attn_norm-",
        "ffn_norm-", "hc_ffn_pre-", "ffn_moe_out-", "ffn_shexp-",
        "ffn_shexp_in-", "ffn_out-", "l_last-", "layer_inp-",
    };
    for (const char * s : stems) {
        if (strncmp(name, s, strlen(s)) == 0) {
            return true;
        }
    }
    return false;
}

static std::atomic<int> wp_ced_nan_trace_hits{0};
static std::atomic<int> wp_ced_nan_trace_row_hits{0};

// -inf is a LEGITIMATE value in a kq_mask / comp_top_k_mask tensor (that is
// literally what "masked out" means, see llama-kv-cache.cpp's `mask_drop =
// llama_cast<T>(-INFINITY)`), so the generic non-finite scan below is noisy
// (expected) for these two tensor kinds. The actual bug signature for a
// mask is a query ROW (fixed i1, varying i0/kv-position) that is masked out
// in EVERY column -- that is what turns into an all-(-inf) softmax input
// and a NaN attention output for that row. Scan row-by-row for exactly
// that, independent of and in addition to the generic element scan.
static bool wp_ced_nan_trace_is_mask_name(const char * name) {
    return strncmp(name, "kq_mask-", 8) == 0 || strncmp(name, "comp_top_k_mask-", 16) == 0 ||
           strncmp(name, "raw_mask-", 9) == 0;
}

static std::atomic<bool> wp_ced_nan_trace_row_dump_done{false};

// One-shot (first matching tensor only): dump the per-row count of valid
// (finite, i.e. non-masked) columns for a kq_mask tensor, for every row --
// to see whether the row that later shows up NaN in attn_out_raw has a
// conspicuously different valid count than its neighbors. Layer filter:
// WP_CED_NAN_TRACE_LAYER=<il> (unset = first kq_mask tensor seen). Only the
// last 20 rows are printed.
static void wp_ced_nan_trace_dump_row_counts(const struct ggml_tensor * t, const uint8_t * data) {
    static const char * const layer_env = getenv("WP_CED_NAN_TRACE_LAYER");
    bool expected = false;
    if (strncmp(t->name, "kq_mask-", 8) != 0 ||
        (layer_env != nullptr && strcmp(t->name + 8, layer_env) != 0) ||
        !wp_ced_nan_trace_row_dump_done.compare_exchange_strong(expected, true)) {
        return;
    }
    fprintf(stderr, "WP_CED_NAN_TRACE: row valid-counts for %s ne=[%lld,%lld,%lld,%lld]:\n",
            t->name, (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3]);
    const int64_t i1_start = t->ne[1] > 20 ? t->ne[1] - 20 : 0;
    for (int64_t i1 = i1_start; i1 < t->ne[1]; ++i1) {
        int64_t valid = 0;
        int64_t first_valid = -1, last_valid = -1;
        for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
            const size_t off = (size_t) i1*t->nb[1] + (size_t) i0*t->nb[0];
            float v = (t->type == GGML_TYPE_F16)
                ? ggml_fp16_to_fp32(*(const ggml_fp16_t *) &data[off])
                : *(const float *) &data[off];
            if (std::isfinite(v)) {
                if (first_valid < 0) first_valid = i0;
                last_valid = i0;
                ++valid;
            }
        }
        fprintf(stderr, "  i1=%lld valid=%lld first=%lld last=%lld\n",
                (long long) i1, (long long) valid, (long long) first_valid, (long long) last_valid);
    }
    fflush(stderr);
}

static void wp_ced_nan_trace_check_fully_masked_rows(const struct ggml_tensor * t, const uint8_t * data) {
    for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
        bool any_finite = false;
        for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
            const size_t off = (size_t) i1*t->nb[1] + (size_t) i0*t->nb[0];
            float v = (t->type == GGML_TYPE_F16)
                ? ggml_fp16_to_fp32(*(const ggml_fp16_t *) &data[off])
                : *(const float *) &data[off];
            if (std::isfinite(v)) {
                any_finite = true;
                break;
            }
        }
        if (!any_finite && t->ne[0] > 0) {
            if (wp_ced_nan_trace_row_hits.fetch_add(1, std::memory_order_relaxed) < 200) {
                fprintf(stderr,
                    "WP_CED_NAN_TRACE: FULLY MASKED ROW in %s ne=[%lld,%lld,%lld,%lld] row i1=%lld "
                    "(every one of %lld columns is -inf -- softmax over this row is NaN)\n",
                    t->name, (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
                    (long long) i1, (long long) t->ne[0]);
                fflush(stderr);
            }
        }
    }
}

// Reads `t` back to host (if not already host-resident) and scans for the
// first non-finite element, reporting the (i0,i1,i2,i3) index and value.
// Called only with ask=false, i.e. only after the scheduler has actually
// computed and synchronized this node -- see the doc comment above.
static void wp_ced_nan_trace_check(const struct ggml_tensor * t) {
    if (ggml_is_quantized(t->type)) {
        return;
    }
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16) {
        return;
    }
    const size_t n_bytes = ggml_nbytes(t);
    if (n_bytes == 0) {
        return;
    }
    std::vector<uint8_t> buf;
    const uint8_t * data;
    if (ggml_backend_buffer_is_host(t->buffer)) {
        data = (const uint8_t *) t->data;
    } else {
        buf.resize(n_bytes);
        ggml_backend_tensor_get(t, buf.data(), 0, n_bytes);
        data = buf.data();
    }

    const bool is_mask = wp_ced_nan_trace_is_mask_name(t->name);
    if (is_mask && t->type != GGML_TYPE_BF16) {
        wp_ced_nan_trace_check_fully_masked_rows(t, data);
        if (strncmp(t->name, "kq_mask-", 8) == 0) {
            wp_ced_nan_trace_dump_row_counts(t, data);
        }
        return; // element-level -inf in a mask is expected; don't spam it
    }

    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                    const size_t off = (size_t) i3*t->nb[3] + (size_t) i2*t->nb[2] +
                                        (size_t) i1*t->nb[1] + (size_t) i0*t->nb[0];
                    float v;
                    if (t->type == GGML_TYPE_F32) {
                        v = *(const float *) &data[off];
                    } else if (t->type == GGML_TYPE_F16) {
                        v = ggml_fp16_to_fp32(*(const ggml_fp16_t *) &data[off]);
                    } else {
                        v = ggml_bf16_to_fp32(*(const ggml_bf16_t *) &data[off]);
                    }
                    if (!std::isfinite(v)) {
                        if (wp_ced_nan_trace_hits.fetch_add(1, std::memory_order_relaxed) < 200) {
                            fprintf(stderr,
                                "WP_CED_NAN_TRACE: non-finite in %s type=%s ne=[%lld,%lld,%lld,%lld] "
                                "at i0=%lld i1=%lld i2=%lld i3=%lld value=%g\n",
                                t->name, ggml_type_name(t->type),
                                (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
                                (long long) i0, (long long) i1, (long long) i2, (long long) i3, (double) v);
                            fflush(stderr);
                        }
                        return; // first bad element in this tensor is enough
                    }
                }
            }
        }
    }
}

// WP_CED_VALUE_DUMP=<path> (2026-09-22, CED correctness investigation): like
// WP_CED_NAN_TRACE, but instead of scanning for non-finite values, appends a
// small numeric summary of the LAST ROW (highest i1, i.e. the last query
// token this tensor's graph node computed for -- under the CED trim that is
// always the prompt's actual last token, since the trim only ever keeps the
// trailing window) of every watched tensor to a plain-text file: the tensor
// name, its shape, and the first 8 elements plus the L2 norm of that row.
// This is exactly the "dump specific named tensors for the final token's
// row" comparison the correctness task asked for: run once with
// WP_DSV41_CED_PREFILL=0 (untrimmed) and once with =1 (trimmed), same
// prompt, and diff the two dump files -- the first tensor/layer where the
// last row's values diverge beyond float noise is where the trim actually
// breaks from the reference. Default off (no file path => disabled); a
// single memoized getenv is the only cost otherwise. Independent of
// WP_CED_NAN_TRACE (both can be on at once; they chain the same way).
static const char * wp_ced_value_dump_path() {
    static const char * const path = std::getenv("WP_CED_VALUE_DUMP");
    return path;
}

// Only these stems: all are plain 2D [dim, n_tokens] tensors (token axis is
// ne[1]) in this file's own graph, so "last row" is unambiguous, and this is
// a small enough set to keep the per-tensor host readback cheap. Deliberately
// narrower than wp_ced_nan_trace_watch's list (which also matches 3D/4D
// tensors like q/kv/hc_attn_post where ne[1] is NOT the token axis -- fine
// for a NaN scan of the whole tensor, wrong for a single "last row" read).
static bool wp_ced_value_dump_watch(const char * name) {
    static const char * const stems[] = {
        "attn_norm-", "ffn_norm-", "comp_state_kv-", "comp_state_score-",
        "idx_k_new-", "attn_out_raw-", "ffn_out-", "result_norm",
    };
    for (const char * s : stems) {
        if (strncmp(name, s, strlen(s)) == 0) {
            return true;
        }
    }
    return false;
}

static void wp_ced_value_dump_check(const struct ggml_tensor * t) {
    const char * path = wp_ced_value_dump_path();
    if (!path || !wp_ced_value_dump_watch(t->name)) {
        return;
    }
    if (ggml_is_quantized(t->type)) {
        return;
    }
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16) {
        return;
    }
    if (t->ne[1] <= 0 || t->ne[2] != 1 || t->ne[3] != 1) {
        return; // not a plain 2D [dim, n_tokens] tensor -- see the watch list's doc comment
    }
    const int64_t i1 = t->ne[1] - 1; // last row on the token axis
    const int64_t i2 = 0;
    const int64_t i3 = 0;

    // Read back ONLY this one row, not the whole tensor -- ggml_backend_tensor_get
    // over a full multi-thousand-row tensor just to look at the last row is what
    // made an earlier version of this dump take minutes per layer under HIP.
    const size_t row_off   = (size_t) i1 * t->nb[1];
    const size_t row_bytes = (size_t) t->nb[1] > 0 ? (size_t) t->nb[1] : ggml_row_size(t->type, t->ne[0]);
    std::vector<uint8_t> buf;
    const uint8_t * data;
    if (ggml_backend_buffer_is_host(t->buffer)) {
        data = (const uint8_t *) t->data;
    } else {
        buf.resize(row_bytes);
        ggml_backend_tensor_get(t, buf.data(), row_off, row_bytes);
        data = buf.data() - row_off; // so the same off-based indexing below still works
    }

    auto read_f = [&](int64_t i0) -> float {
        const size_t off = (size_t) i3*t->nb[3] + (size_t) i2*t->nb[2] +
                            (size_t) i1*t->nb[1] + (size_t) i0*t->nb[0];
        if (t->type == GGML_TYPE_F32) {
            return *(const float *) &data[off];
        } else if (t->type == GGML_TYPE_F16) {
            return ggml_fp16_to_fp32(*(const ggml_fp16_t *) &data[off]);
        } else {
            return ggml_bf16_to_fp32(*(const ggml_bf16_t *) &data[off]);
        }
    };

    double sumsq = 0.0;
    for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
        const float v = read_f(i0);
        if (std::isfinite(v)) {
            sumsq += (double) v * (double) v;
        }
    }

    FILE * f = std::fopen(path, "a");
    if (!f) {
        return;
    }
    fprintf(f, "%s ne=[%lld,%lld,%lld,%lld] row=%lld l2=%.6g first8=[",
            t->name, (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
            (long long) i1, std::sqrt(sumsq));
    for (int64_t i0 = 0; i0 < t->ne[0] && i0 < 8; ++i0) {
        fprintf(f, "%s%.6g", i0 ? "," : "", (double) read_f(i0));
    }
    fprintf(f, "]\n");
    std::fclose(f);
}

static ggml_backend_sched_eval_callback wp_ced_nan_trace_inner_cb = nullptr;
static void *                           wp_ced_nan_trace_inner_ud = nullptr;

static bool wp_ced_nan_trace_chain_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    bool inner_need = true;
    if (wp_ced_nan_trace_inner_cb) {
        inner_need = wp_ced_nan_trace_inner_cb(t, ask, user_data);
    }
    const bool mine_want = t != nullptr && (wp_ced_nan_trace_watch(t->name) || wp_ced_value_dump_path() != nullptr);
    if (ask) {
        return inner_need || mine_want;
    }
    static const bool print_all = [] { const char * e = getenv("WP_CED_NAN_TRACE_ALL"); return e && e[0] == '2'; }();
    if (print_all && t != nullptr) {
        static FILE * nf = [] { char b[64]; snprintf(b, sizeof(b), "/tmp/wp-nodetrace.%d.txt", (int) getpid()); return fopen(b, "w"); }();
        fprintf(nf ? nf : stderr, "NODE %p+%zu %s op=%s type=%s ne=[%lld,%lld,%lld,%lld] src0=%s src1=%s\n", t->data, ggml_nbytes(t), t->name, ggml_op_desc(t), ggml_type_name(t->type),
                (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
                t->src[0] ? t->src[0]->name : "-", t->src[1] ? t->src[1]->name : "-");
        if (t->type == GGML_TYPE_I32 && ggml_nelements(t) <= 64 && t->data && ggml_is_contiguous(t)) {
            int32_t v[64];
            ggml_backend_tensor_get(t, v, 0, ggml_nbytes(t));
            fprintf(nf ? nf : stderr, "  I32 =");
            for (int64_t k = 0; k < ggml_nelements(t); ++k) { fprintf(nf ? nf : stderr, " %d", v[k]); }
            fprintf(nf ? nf : stderr, "\n");
        }
        fflush(nf ? nf : stderr);
    }
    if (t != nullptr && wp_ced_nan_trace_watch(t->name)) {
        wp_ced_nan_trace_check(t);
        wp_ced_value_dump_check(t);
    }
    return true; // never abort the graph -- this is observation only
}

// WP_ROUTER_SCORE_LOG=1 (diagnostic, default off): for each DS4.1 MoE layer
// and token row, append the unbiased router probs (ffn_moe_probs-L, f16,
// 384 wide) and the selected ids (ffn_moe_topk-L) to a binary file. The
// exp_probs_b bias of each layer is written once. Observe-only: tensors are
// read after compute and never written. The extra ask=true nodes only add
// sync points; the default CUDA router fusion rejects 384 experts
// (ggml-cuda/topk-moe.cu ggml_cuda_should_use_topk_moe), so kernels are unchanged.
// Record and header layout: ~/ds4-runs/dsv41/tier/score/read_scores.py.
// Knobs: WP_ROUTER_SCORE_LOG_FILE (default /tmp/wp-router-scores.<pid>.bin),
// WP_ROUTER_SCORE_LOG_PREFILL=1 (also log graphs with n_tokens > 16).
static const uint32_t WP_RS_VERSION     = 1;
static const uint32_t WP_RS_REC_ROUTE   = 1;
static const uint32_t WP_RS_REC_BIAS    = 2;
static const int      WP_RS_MAX_LAYER   = 256;
static const int      WP_RS_MAX_ROWS    = 16;
static const int      WP_RS_MAX_USED    = 8;
static const size_t   WP_RS_FLUSH_BYTES = (size_t) 16 << 20;

static bool wp_rs_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("WP_ROUTER_SCORE_LOG");
        return e != nullptr && strcmp(e, "1") == 0;
    }();
    return enabled;
}

static bool wp_rs_prefill() {
    static const bool on = [] {
        const char * e = getenv("WP_ROUTER_SCORE_LOG_PREFILL");
        return e != nullptr && strcmp(e, "1") == 0;
    }();
    return on;
}

struct wp_rs_state {
    std::mutex mu;
    FILE *     f = nullptr;
    std::vector<uint8_t> buf;
    uint32_t   seq     = 0;
    int64_t    last_il = INT64_MAX; // a layer index <= this starts a new graph
    bool       bias_done[WP_RS_MAX_LAYER] = {};
    bool       stage_valid[WP_RS_MAX_LAYER] = {};
    uint32_t   stage_seq[WP_RS_MAX_LAYER] = {};
    uint32_t   stage_rows[WP_RS_MAX_LAYER] = {};
    uint32_t   stage_n_expert[WP_RS_MAX_LAYER] = {};
    std::vector<uint16_t> stage_probs[WP_RS_MAX_LAYER];
};

static wp_rs_state * wp_rs_st = nullptr;
static ggml_backend_sched_eval_callback wp_rs_inner_cb = nullptr;
static void *                           wp_rs_inner_ud = nullptr;

template <typename T> static void wp_rs_put(std::vector<uint8_t> & b, T v) {
    const size_t o = b.size();
    b.resize(o + sizeof(T));
    memcpy(b.data() + o, &v, sizeof(T));
}

// Caller holds wp_rs_st->mu.
static void wp_rs_flush_locked() {
    if (wp_rs_st->buf.empty()) {
        return;
    }
    if (!wp_rs_st->f) {
        char def[256];
        snprintf(def, sizeof(def), "/tmp/wp-router-scores.%d.bin", (int) getpid());
        const char * p = getenv("WP_ROUTER_SCORE_LOG_FILE");
        wp_rs_st->f = fopen(p ? p : def, "wb");
        if (!wp_rs_st->f) {
            wp_rs_st->buf.clear();
            return;
        }
        // header: magic[8] "WPRSCOR1", u32 version, u32 header_bytes=32, u32 prob_dtype=1 (f16),
        // u32 reserved, u64 pid
        std::vector<uint8_t> h;
        h.insert(h.end(), {'W', 'P', 'R', 'S', 'C', 'O', 'R', '1'});
        wp_rs_put<uint32_t>(h, WP_RS_VERSION);
        wp_rs_put<uint32_t>(h, 32);
        wp_rs_put<uint32_t>(h, 1);
        wp_rs_put<uint32_t>(h, 0);
        wp_rs_put<uint64_t>(h, (uint64_t) getpid());
        fwrite(h.data(), 1, h.size(), wp_rs_st->f);
    }
    fwrite(wp_rs_st->buf.data(), 1, wp_rs_st->buf.size(), wp_rs_st->f);
    wp_rs_st->buf.clear();
}

static void wp_rs_at_exit() {
    if (!wp_rs_st) {
        return;
    }
    std::lock_guard<std::mutex> lk(wp_rs_st->mu);
    wp_rs_flush_locked();
    if (wp_rs_st->f) {
        fclose(wp_rs_st->f);
        wp_rs_st->f = nullptr;
    }
}

// Parses the layer index from a cb() name such as "ffn_moe_probs-42".
// Returns -1 when the name does not have exactly this prefix or no index.
static int wp_rs_layer(const char * name, const char * prefix) {
    const size_t n = strlen(prefix);
    if (strncmp(name, prefix, n) != 0) {
        return -1;
    }
    const int il = atoi(name + n);
    return (il >= 0 && il < WP_RS_MAX_LAYER) ? il : -1;
}

static bool wp_rs_rows_ok(const struct ggml_tensor * t) {
    return wp_rs_prefill() || t->ne[1] <= WP_RS_MAX_ROWS;
}

static bool wp_rs_wants(const struct ggml_tensor * t) {
    if (t->ne[2] != 1 || t->ne[3] != 1 || !wp_rs_rows_ok(t)) {
        return false;
    }
    if (wp_rs_layer(t->name, "ffn_moe_probs-") >= 0 || wp_rs_layer(t->name, "ffn_moe_topk-") >= 0) {
        return true;
    }
    const int il = wp_rs_layer(t->name, "ffn_moe_probs_biased-");
    return il >= 0 && !wp_rs_st->bias_done[il] && t->src[1] != nullptr;
}

// Returns the host-readable bytes of t (copies if the buffer is not host).
static const uint8_t * wp_rs_read(const struct ggml_tensor * t, std::vector<uint8_t> & tmp) {
    if (!t->buffer) {
        return nullptr;
    }
    const size_t n = ggml_nbytes(t);
    if (ggml_backend_buffer_is_host(t->buffer)) {
        return (const uint8_t *) t->data;
    }
    tmp.resize(n);
    ggml_backend_tensor_get(t, tmp.data(), 0, n);
    return tmp.data();
}

static void wp_rs_observe(const struct ggml_tensor * t) {
    std::lock_guard<std::mutex> lk(wp_rs_st->mu);
    std::vector<uint8_t> tmp;

    const int il_p = wp_rs_layer(t->name, "ffn_moe_probs-");
    if (il_p >= 0 && wp_rs_rows_ok(t) && t->type == GGML_TYPE_F32 && t->ne[2] == 1 && t->ne[3] == 1) {
        if (il_p <= wp_rs_st->last_il) {
            wp_rs_st->seq++;
        }
        wp_rs_st->last_il = il_p;
        const uint8_t * d = wp_rs_read(t, tmp);
        if (!d) {
            return;
        }
        const int64_t n_expert = t->ne[0];
        const int64_t rows     = t->ne[1];
        std::vector<uint16_t> & sp = wp_rs_st->stage_probs[il_p];
        sp.resize((size_t) (n_expert * rows));
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t i = 0; i < n_expert; ++i) {
                const float v = *(const float *) (d + r * t->nb[1] + i * t->nb[0]);
                sp[(size_t) (r * n_expert + i)] = ggml_fp32_to_fp16(v);
            }
        }
        wp_rs_st->stage_valid[il_p]    = true;
        wp_rs_st->stage_seq[il_p]      = wp_rs_st->seq;
        wp_rs_st->stage_rows[il_p]     = (uint32_t) rows;
        wp_rs_st->stage_n_expert[il_p] = (uint32_t) n_expert;
        return;
    }

    const int il_k = wp_rs_layer(t->name, "ffn_moe_topk-");
    if (il_k >= 0 && wp_rs_rows_ok(t) && wp_rs_st->stage_valid[il_k]) {
        wp_rs_st->stage_valid[il_k] = false;
        const int64_t n_used = t->ne[0];
        const int64_t rows   = t->ne[1];
        if (n_used > WP_RS_MAX_USED || rows != (int64_t) wp_rs_st->stage_rows[il_k] || t->type != GGML_TYPE_I32) {
            return;
        }
        const uint8_t * d = wp_rs_read(t, tmp);
        if (!d) {
            return;
        }
        const uint32_t n_expert = wp_rs_st->stage_n_expert[il_k];
        const std::vector<uint16_t> & sp = wp_rs_st->stage_probs[il_k];
        std::vector<uint8_t> & b = wp_rs_st->buf;
        for (int64_t r = 0; r < rows; ++r) {
            const uint32_t rec_bytes = 16 + 16 + 32 + 2 * n_expert;
            wp_rs_put<uint32_t>(b, WP_RS_REC_ROUTE);
            wp_rs_put<uint32_t>(b, rec_bytes);
            wp_rs_put<uint32_t>(b, wp_rs_st->stage_seq[il_k]);
            wp_rs_put<uint32_t>(b, (uint32_t) il_k);
            wp_rs_put<uint32_t>(b, (uint32_t) rows);
            wp_rs_put<uint32_t>(b, (uint32_t) r);
            wp_rs_put<uint32_t>(b, n_expert);
            wp_rs_put<uint32_t>(b, (uint32_t) n_used);
            for (int k = 0; k < WP_RS_MAX_USED; ++k) {
                const int32_t id = k < n_used ? *(const int32_t *) (d + r * t->nb[1] + k * t->nb[0]) : -1;
                wp_rs_put<int32_t>(b, id);
            }
            const size_t o = b.size();
            b.resize(o + 2 * n_expert);
            memcpy(b.data() + o, sp.data() + (size_t) r * n_expert, 2 * n_expert);
        }
        if (b.size() >= WP_RS_FLUSH_BYTES) {
            wp_rs_flush_locked();
        }
        return;
    }

    const int il_b = wp_rs_layer(t->name, "ffn_moe_probs_biased-");
    if (il_b >= 0 && !wp_rs_st->bias_done[il_b] && t->src[1] && t->src[1]->type == GGML_TYPE_F32) {
        wp_rs_st->bias_done[il_b] = true;
        const ggml_tensor * bias = t->src[1];
        const uint8_t * d = wp_rs_read(bias, tmp);
        if (!d) {
            return;
        }
        const uint32_t n_expert = (uint32_t) bias->ne[0];
        std::vector<uint8_t> & b = wp_rs_st->buf;
        wp_rs_put<uint32_t>(b, WP_RS_REC_BIAS);
        wp_rs_put<uint32_t>(b, 16 + 8 + 4 * n_expert);
        wp_rs_put<uint32_t>(b, 0);
        wp_rs_put<uint32_t>(b, (uint32_t) il_b);
        wp_rs_put<uint32_t>(b, n_expert);
        wp_rs_put<uint32_t>(b, 0);
        const size_t o = b.size();
        b.resize(o + 4 * n_expert);
        for (uint32_t i = 0; i < n_expert; ++i) {
            memcpy(b.data() + o + 4 * i, d + i * bias->nb[0], 4);
        }
    }
}

// Lock-free name filter so the hot path only takes the mutex for watched nodes.
static bool wp_rs_is_watched(const struct ggml_tensor * t) {
    return (wp_rs_layer(t->name, "ffn_moe_probs-") >= 0 || wp_rs_layer(t->name, "ffn_moe_topk-") >= 0 ||
                       wp_rs_layer(t->name, "ffn_moe_probs_biased-") >= 0);
}

static bool wp_rs_chain_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    (void) user_data;
    bool inner_need = true;
    if (wp_rs_inner_cb) {
        inner_need = wp_rs_inner_cb(t, ask, wp_rs_inner_ud);
    }
    if (t == nullptr || !wp_rs_is_watched(t)) {
        return inner_need;
    }
    if (ask) {
        return inner_need || wp_rs_wants(t);
    }
    wp_rs_observe(t);
    return inner_need;
}

// Call at each eval-callback install site, before the CED trace chains on.
static void wp_router_score_install(ggml_backend_sched_eval_callback & eval_cb, void * & eval_cb_user_data) {
    if (!wp_rs_enabled()) {
        return;
    }
    if (!wp_rs_st) {
        wp_rs_st = new wp_rs_state();
        std::atexit(wp_rs_at_exit);
    }
    wp_rs_inner_cb = eval_cb;
    wp_rs_inner_ud = eval_cb_user_data;
    eval_cb = wp_rs_chain_cb;
}

// Call at each `ggml_backend_sched_set_eval_callback` site, after `eval_cb`/
// `eval_cb_user_data` have been resolved to whatever they would otherwise be
// (cparams.cb_eval, or the weight pager's callback when paging is active).
// Chains the trace onto whichever of those is already selected rather than
// replacing it.
// WP_NODE_HASH=<prefix>[|<prefix>...] (debug, default off): after each graph node whose name starts with one of
// the prefixes is computed, print "NODEHASH <name> n=<bytes> h=<fnv1a>" of its output (host readback, syncs).
static ggml_backend_sched_eval_callback wp_node_hash_inner_cb = nullptr;
static void *                           wp_node_hash_inner_ud = nullptr;

static const std::vector<std::string> & wp_node_hash_prefixes() {
    static const std::vector<std::string> v = [] {
        std::vector<std::string> out;
        const char * e = getenv("WP_NODE_HASH");
        if (e == nullptr) {
            return out;
        }
        std::string s(e);
        size_t pos = 0;
        while (pos <= s.size()) {
            const size_t c = s.find('|', pos);
            const std::string tok = s.substr(pos, c == std::string::npos ? std::string::npos : c - pos);
            if (!tok.empty()) {
                out.push_back(tok);
            }
            if (c == std::string::npos) {
                break;
            }
            pos = c + 1;
        }
        return out;
    }();
    return v;
}

static bool wp_node_hash_watch(const ggml_tensor * t) {
    if (t == nullptr || t->data == nullptr || !ggml_is_contiguous(t)) {
        return false;
    }
    for (const std::string & p : wp_node_hash_prefixes()) {
        if (strncmp(t->name, p.c_str(), p.size()) == 0) {
            return true;
        }
    }
    return false;
}

static bool wp_node_hash_chain_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    bool inner_need = true;
    if (wp_node_hash_inner_cb) {
        inner_need = wp_node_hash_inner_cb(t, ask, user_data);
    }
    const bool mine = wp_node_hash_watch(t);
    if (ask) {
        return inner_need || mine;
    }
    if (mine) {
        std::vector<uint8_t> buf(ggml_nbytes(t));
        ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
        uint64_t h = UINT64_C(14695981039346656037);
        for (uint8_t b : buf) {
            h ^= b;
            h *= UINT64_C(1099511628211);
        }
        // WP_NODE_HASH_FILE=<path>: write to <path>.<pid> instead of stderr (journald rate-limits and drops lines)
        static FILE * s_f = [] {
            const char * p = getenv("WP_NODE_HASH_FILE");
            if (p == nullptr || p[0] == '\0') {
                return (FILE *) nullptr;
            }
            const std::string fn = std::string(p) + "." + std::to_string((long long) getpid());
            return fopen(fn.c_str(), "w");
        }();
        fprintf(s_f ? s_f : stderr, "NODEHASH %s n=%zu h=%llu\n", t->name, buf.size(), (unsigned long long) h);
        if (s_f && t->name[0] == 'r' && strncmp(t->name, "result_output", 13) == 0) {
            fflush(s_f);
        }
    }
    return true;
}

static void wp_ced_nan_trace_install(ggml_backend_sched_eval_callback & eval_cb, void * & eval_cb_user_data) {
    wp_router_score_install(eval_cb, eval_cb_user_data);
    if (!wp_node_hash_prefixes().empty()) {
        wp_node_hash_inner_cb = eval_cb;
        wp_node_hash_inner_ud = eval_cb_user_data;
        eval_cb           = wp_node_hash_chain_cb;
        eval_cb_user_data = wp_node_hash_inner_ud;
    }
    if (!wp_ced_nan_trace_enabled() && !wp_ced_value_dump_path()) {
        return;
    }
    wp_ced_nan_trace_inner_cb = eval_cb;
    wp_ced_nan_trace_inner_ud = eval_cb_user_data;
    eval_cb           = wp_ced_nan_trace_chain_cb;
    eval_cb_user_data = wp_ced_nan_trace_inner_ud;
}

// check that each folded weight in the graph gets its Hadamard transform, and each latent lookup gets the inverse
// without this check, an arch that skips the transform helpers loads and computes wrong results
static void llama_verify_hadamard_graph(
        ggml_cgraph * gf,
        const llama_hadamard_rotations & rotations,
        const llama_hadamard_rotations & inverses,
        const llama_moe_cache * moe_cache) {
    // the MoE cache gives the matmul a copy of the expert weights, so the copy also needs the transform of its source
    llama_hadamard_rotations forward = rotations;
    for (const auto & [w, t] : rotations) {
        if (const ggml_tensor * cached = moe_cache ? moe_cache->get_experts(w) : nullptr) {
            forward.emplace(cached, t);
        }
    }

    auto unwrap = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        return t;
    };

    std::map<const ggml_tensor *, bool> lookups; // get_rows results of latent tables

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);

        if (node->op == GGML_OP_GET_ROWS && inverses.count(node->src[0])) {
            lookups.emplace(node, false);
            continue;
        }

        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT && ((const int32_t *) node->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD) {
            const auto lk = lookups.find(unwrap(node->src[1]));
            if (lk != lookups.end()) {
                lk->second = true;
            }
            continue;
        }

        const auto it = forward.find(node->src[0]);
        if (it == forward.end()) {
            if (inverses.count(node->src[0])) {
                throw std::runtime_error(format(
                    "Hadamard-latent table '%s' is used as a head without a forward transform", node->src[0]->name));
            }
            continue;
        }
        const ggml_tensor * src = unwrap(node->src[1]);
        const bool transformed = src && src->op == GGML_OP_MUL_MAT &&
            ((const int32_t *) src->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD &&
            src->src[0] == it->second.rot;
        if (!transformed) {
            throw std::runtime_error(format(
                "Hadamard-folded weight '%s' is consumed without its activation transform; "
                "this graph's matmul path does not support prism.hadamard folding",
                node->src[0]->name));
        }
    }

    for (const auto & [node, ok] : lookups) {
        if (!ok) {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_tensor * n2 = ggml_graph_node(gf, i);
                for (int s = 0; s < GGML_MAX_SRC && n2->src[s]; ++s) {
                    if (unwrap(n2->src[s]) == node) {
                        LLAMA_LOG_WARN("%s: latent lookup '%s' consumed by op=%s name='%s' src%d hint=%d\n",
                                __func__, node->name, ggml_op_name(n2->op), n2->name, s,
                                ((const int32_t *) n2->op_params)[1]);
                    }
                }
            }
            throw std::runtime_error(format(
                "Hadamard-latent table '%s' is read without the inverse transform",
                node->src[0]->name));
        }
    }
}

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
        // MAD-LAB: map the in-model DSpark context to its draft graph.
        case LLAMA_CONTEXT_TYPE_DSPARK : return LLM_GRAPH_TYPE_DECODER_DSPARK;
    }
    throw std::runtime_error("Unsupported ctx type");
}

static constexpr uint32_t k_meta_overlap_default_split = 2;
static constexpr uint32_t k_meta_overlap_min_ubatch = 2;
// Two sub-batches are enough to overlap (the rolling loop needs a pair). This
// was 4 ("amortize startup and drain"), which silently ran every batch of
// 2-3 sub-batches serially -- and the server's end-of-prompt checkpoint
// split (tools/server: break 4 + n_ubatch before the end) makes the final
// batch of EVERY prompt exactly n_ubatch tokens = 2 sub-batches. Measured
// 2026-09-16 (qwen38-27b-q8-tp, 8011-token prompt): the 5959-token first
// batch overlapped, the 2048-token tail did not.
static constexpr uint32_t k_meta_overlap_min_subbatches = 2;

// GGML_META_OVERLAP_DECODE=1 (default off): let the rolling overlap engage for a
// SHORT batch (n_tokens < n_ubatch, e.g. a spec-decode verify of 2 seqs x 8 draft
// tokens). The sub-batch is derived from the batch itself: n_tokens / split
// (floor, so the number of full sub-batches is always >= split). Capped at 64
// tokens (8 seqs x 8 verify tokens, the widest decode width in the CUDA graph
// cache comments) so prompt tails are not silently changed.
static constexpr uint32_t k_meta_overlap_decode_max_tokens = 64;

static bool meta_overlap_decode_enabled() {
    static const bool enabled = []() {
        const char * value = std::getenv("GGML_META_OVERLAP_DECODE");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

enum class meta_overlap_mode {
    rolling,
    pairs,
    disabled,
};

static meta_overlap_mode meta_overlap_scheduling_mode() {
    static const meta_overlap_mode requested = []() {
        const char * value = std::getenv("GGML_META_OVERLAP_MODE");
        if (value == nullptr || std::strcmp(value, "rolling") == 0) {
            return meta_overlap_mode::rolling;
        }
        if (std::strcmp(value, "pairs") == 0) {
            return meta_overlap_mode::pairs;
        }

        LLAMA_LOG_WARN("%s: invalid GGML_META_OVERLAP_MODE='%s'; meta overlap disabled\n", __func__, value);
        return meta_overlap_mode::disabled;
    }();

    return requested;
}

static const char * meta_overlap_mode_name(meta_overlap_mode mode) {
    switch (mode) {
        case meta_overlap_mode::rolling:  return "rolling";
        case meta_overlap_mode::pairs:    return "pairs";
        case meta_overlap_mode::disabled: return "disabled";
    }

    GGML_ABORT("invalid meta overlap mode");
}

static uint32_t meta_overlap_split_factor(uint32_t n_ubatch) {
    static const uint32_t requested = []() -> uint32_t {
        const char * value = std::getenv("GGML_META_OVERLAP_SPLIT");
        if (value == nullptr) {
            return k_meta_overlap_default_split;
        }

        char * end = nullptr;
        errno = 0;
        const unsigned long split = std::strtoul(value, &end, 10);
        if (errno != 0 || value[0] == '\0' || end == value || *end != '\0' ||
                split > std::numeric_limits<uint32_t>::max() || split == 0) {
            LLAMA_LOG_WARN("%s: invalid GGML_META_OVERLAP_SPLIT='%s'; meta overlap disabled\n", __func__, value);
            return 0;
        }

        if (split == 1) {
            LLAMA_LOG_INFO("%s: GGML_META_OVERLAP_SPLIT=1; meta batch splitting disabled\n", __func__);
        }

        return (uint32_t) split;
    }();

    if (requested <= 1) {
        return requested;
    }
    // Called once per decode; warn once per distinct n_ubatch, not per call.
    static uint32_t warned_n_ubatch = 0;
    if (n_ubatch % requested != 0) {
        if (warned_n_ubatch != n_ubatch) {
            warned_n_ubatch = n_ubatch;
            LLAMA_LOG_WARN("%s: GGML_META_OVERLAP_SPLIT=%u does not divide n_ubatch=%u; meta overlap disabled\n",
                           __func__, requested, n_ubatch);
        }
        return 0;
    }

    const uint32_t subbatch = n_ubatch / requested;
    if (subbatch < k_meta_overlap_min_ubatch) {
        if (warned_n_ubatch != n_ubatch) {
            warned_n_ubatch = n_ubatch;
            LLAMA_LOG_WARN("%s: GGML_META_OVERLAP_SPLIT=%u makes sub-batch=%u below minimum %u; meta overlap disabled\n",
                           __func__, requested, subbatch, k_meta_overlap_min_ubatch);
        }
        return 0;
    }

    return requested;
}

// LLAMA_TP_ROLLING=1 (default off): rolling overlap for SHARD tensor parallelism (hparams.tp_world > 1
// and no meta device). Each row-parallel AllReduce is a graph node; the graph is cut into segments at
// those nodes and two sub-batches (A on sched, B on sched_overlap) are interleaved segment by segment,
// so one sub-batch's AllReduce runs under the other's compute. Sub-batch = n_ubatch / LLAMA_TP_ROLLING_SPLIT.
static bool tp_rolling_enabled() {
    static const bool enabled = []() {
        const char * value = std::getenv("LLAMA_TP_ROLLING");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

// LLAMA_TP_ROLLING_DECODE=1 (default off): also overlap a short decode batch of >= 2 sequences, cut on
// sequence boundaries (same rule as GGML_META_OVERLAP_DECODE). Only meaningful with LLAMA_TP_ROLLING=1.
static bool tp_rolling_decode_enabled() {
    static const bool enabled = []() {
        const char * value = std::getenv("LLAMA_TP_ROLLING_DECODE");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

// LLAMA_TP_ROLLING_SLOTS in {2,3,4} (default 2): how many sub-batches may have an AllReduce in flight.
static uint32_t tp_rolling_slots() {
    static const uint32_t requested = []() -> uint32_t {
        const char * value = std::getenv("LLAMA_TP_ROLLING_SLOTS");
        if (value == nullptr) {
            return 2;
        }
        const long n = std::strtol(value, nullptr, 10);
        if (n < 2 || n > 4 || value[0] == '\0') {
            LLAMA_LOG_WARN("%s: invalid LLAMA_TP_ROLLING_SLOTS='%s' (want 2, 3 or 4); using 2\n", __func__, value);
            return 2;
        }
        return (uint32_t) n;
    }();
    return requested;
}

static uint32_t tp_rolling_split_factor(uint32_t n_ubatch) {
    // LLAMA_TP_ROLLING_SPLIT in {2,3,4}: sub-batch = n_ubatch / split (floor). No divisibility
    // requirement: the memory splitter takes any ubatch size, and a 4384-token n_ubatch is not
    // divisible by 3.
    static const uint32_t requested = []() -> uint32_t {
        const char * value = std::getenv("LLAMA_TP_ROLLING_SPLIT");
        if (value == nullptr) {
            return k_meta_overlap_default_split;
        }

        char * end = nullptr;
        errno = 0;
        const unsigned long split = std::strtoul(value, &end, 10);
        if (errno != 0 || value[0] == '\0' || end == value || *end != '\0' || split < 2 || split > 4) {
            LLAMA_LOG_WARN("%s: invalid LLAMA_TP_ROLLING_SPLIT='%s' (want 2, 3 or 4); TP rolling overlap disabled\n", __func__, value);
            return 0;
        }
        return (uint32_t) split;
    }();

    if (requested < 2) {
        return 0;
    }
    static uint32_t warned_n_ubatch = 0;
    if (n_ubatch / requested < k_meta_overlap_min_ubatch) {
        if (warned_n_ubatch != n_ubatch) {
            warned_n_ubatch = n_ubatch;
            LLAMA_LOG_WARN("%s: LLAMA_TP_ROLLING_SPLIT=%u gives a sub-batch below %u tokens at n_ubatch=%u; "
                           "TP rolling overlap disabled\n", __func__, requested, k_meta_overlap_min_ubatch, n_ubatch);
        }
        return 0;
    }
    return requested;
}

// Token-path DSpark/MTP graphs run a vocab lm_head. Prefill injects via the
// embd path (logits off) and can realloc. Draft itself is SPEC_NMAX/block_size
// tokens. Reserving n_ubatch here is a 2048-wide 3-layer graph (~1 GiB) on the
// spine that the 3-layer head never needs at init. n_outputs_max stays n_batch
// so encoder output_reserve(n_tokens) still passes.
static constexpr uint32_t k_draft_graph_tokens = llm_graph_logit_row_cap;

static bool is_draft_ctx(const llama_cparams & cparams) {
    // MAD-LAB: a SIDECAR draft (a separate DFlash/DSpark or EAGLE3 GGUF passed with
    // -md) keeps ctx_type DEFAULT -- its graph is chosen by arch, and asking for
    // LLAMA_CONTEXT_TYPE_DSPARK here would be rejected outright by
    // llama_init_from_model, which requires n_layer_nextn > 0 and a sidecar has none.
    // Without a second signal such a context misses the reserve clamp below and
    // reserves n_vocab * min(n_ubatch, n_outputs_max) floats of logits it can never
    // fill -- half a gigabyte at n_vocab 248320 -- next to an already-split target.
    //
    // cparams.ctx_other is propagated only to a context that borrows the target's
    // tok_embd/output (see the arch gate in the constructor), which is exactly the
    // set of sidecar draft contexts, so it is a sound stand-in here.
    return cparams.ctx_type == LLAMA_CONTEXT_TYPE_DSPARK ||
           cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP    ||
           cparams.ctx_other != nullptr;
}

// OUTPUT-ROW / LM-head cap only: how many logit rows a draft-ctx graph ever
// needs (governs draft_graph_n_outputs() below and, transitively, the
// pinned host logits arena). This is independent of the graph's TOKEN WIDTH
// (see draft_graph_n_tokens() below) -- a draft ctx can legitimately need to
// run a wide attention/FFN pass over many input tokens (prompt catch-up)
// while still only ever producing a handful of output rows from it
// (cap_lm_head_rows(), llama-graph.cpp).
static uint32_t draft_graph_n_output_tokens(const llama_cparams & cparams, uint32_t n_tokens) {
    if (!is_draft_ctx(cparams)) {
        return n_tokens;
    }

    const uint32_t n_draft_tokens = cparams.n_outputs_max_per_seq == 0
        ? k_draft_graph_tokens
        : std::min(cparams.n_outputs_max_per_seq, k_draft_graph_tokens);
    return std::min(n_tokens, n_draft_tokens);
}

// GRAPH TOKEN WIDTH used to size the reserved compute buffer (attention
// scratch, FFN intermediate, etc. -- everything that scales with n_tokens,
// not just the output/logits rows capped by draft_graph_n_output_tokens()
// above).
//
// 2026-09-12 scratch-bound-and-draft-vram-0912: this used to also clamp to
// n_outputs_max_per_seq (i.e. reused draft_graph_n_output_tokens' cap
// verbatim), on the assumption that a draft ctx's live process_ubatch() call
// is never wider than n_max+1 tokens. That held only while
// common_speculative_init_result() force-clamped the draft ctx's own
// cparams.n_ubatch down to n_max+1 (see 38a88719e's predecessor state,
// mtp-draft-prefill-cost-0912.txt) -- decode()'s batch splitter
// (memory->init_batch(*balloc, cparams.n_ubatch, ...)) never handed
// process_ubatch() more than n_max+1 tokens at a time, so reserving a
// n_max+1-wide graph was a true worst case.
//
// 38a88719e removed that n_ubatch clamp (it was serializing prompt catch-up
// into ~410 tiny sub-batch graph builds per target ubatch, a 26-31% prefill
// regression) without updating this reserve, so the RESERVED graph width
// (n_max+1) stopped being an upper bound on the LIVE one (up to
// cparams.n_ubatch, e.g. 2048): the first real prompt catch-up call had to
// grow the compute buffer on the fly, which is what OOM'd on the tight
// device ("allocating 488.00 MiB on device N: cudaMalloc failed").
// common/speculative.cpp now reintroduces an n_ubatch cap for the draft ctx
// (WP_MTP_DRAFT_UBATCH, default 256) specifically so this reserve and the
// live graph width agree again -- size the reserve from that real cap
// (cparams.n_ubatch) instead of n_outputs_max_per_seq, so no runtime growth
// is needed on the actual (bounded) worst case.
static uint32_t draft_graph_n_tokens(const llama_cparams & cparams, uint32_t n_tokens) {
    if (!is_draft_ctx(cparams)) {
        return n_tokens;
    }

    return std::min(n_tokens, cparams.n_ubatch);
}

static uint32_t draft_graph_n_outputs(const llama_cparams & cparams, uint32_t n_tokens) {
    const uint32_t cap = std::min(n_tokens, cparams.n_outputs_max);
    return is_draft_ctx(cparams) ? std::min(cap, draft_graph_n_output_tokens(cparams, n_tokens)) : cap;
}

// Worst-case pp reserve used to pass n_outputs == n_ubatch. On DS4 that
// makes build_inp_out_ids take the identity path (n_outputs == n_tokens)
// and materializes n_vocab*n_ubatch logits (~1 GiB) plus matching
// pinned host output/sampler arenas - parked for the life of the process.
// Runtime can grow via output_reserve/gallocr; n_outputs_max stays n_batch
// so a DSpark prefill that really asks for 223 rows still fits the assert.
// Keep n_outputs strictly below n_tokens so get_rows stays on.
static uint32_t reserve_graph_n_outputs(const llama_cparams & cparams, uint32_t n_tokens) {
    uint32_t n = draft_graph_n_outputs(cparams, n_tokens);
    // Pooling graphs need n_outputs == n_tokens (graph_reserve re-establishes
    // that). DSpark sets embeddings so it can tap nextn/hidden — that must
    // NOT uncap the vocab lm_head or we re-park n_vocab*n_ubatch on host.
    if (cparams.embeddings &&
        (cparams.pooling_type == LLAMA_POOLING_TYPE_MEAN ||
         cparams.pooling_type == LLAMA_POOLING_TYPE_RANK)) {
        return n == 0 ? 1 : n;
    }
    if (n_tokens > 1) {
        n = std::min(n, k_draft_graph_tokens);
        if (n >= n_tokens) {
            n = n_tokens - 1;
        }
    }
    return n == 0 ? 1 : n;
}

static const char * wp_spine_profile_trace_path() {
    static const char * const path = [] {
        const char * value = std::getenv("WP_SPINE_PROFILE_TRACE");
        return value != nullptr && value[0] != '\0' ? value : nullptr;
    }();
    return path;
}

static bool wp_spine_profile_trace_enabled() {
    return wp_spine_profile_trace_path() != nullptr;
}

static bool wp_spine_layer_profile_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("WP_SPINE_LAYER_PROFILE");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

// MAD-LAB: same flag common/speculative.cpp and tools/server/server-context.cpp
// gate their WP_SPEC_PREFILL_STATS timers/log lines on -- reused here only to
// gate the nextn-staging enable/write LOG_INF lines below (see
// draft-sync-cost-0912.txt), not to take any timing measurements in this file.
static bool wp_spec_prefill_stats_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("WP_SPEC_PREFILL_STATS");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

// MAD-LAB: gates the narrow, per-layer wait in sync_embeddings_layer_inp()
// (see llama-context.h). Default (unset) is byte-for-byte the original
// llama_get_embeddings_layer_inp() behaviour: a full ctx->synchronize().
static bool wp_layer_inp_narrow_sync_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("WP_LAYER_INP_NARROW_SYNC");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

// WP_SPINE_LAYER_PROFILE_MIN_TOKENS (default 64 = prefill only, the old
// hard-coded gate). Set to 1 to profile decode / spec-verify ubatches too.
static uint32_t wp_spine_layer_profile_min_tokens() {
    static const uint32_t v = [] {
        const char * e = std::getenv("WP_SPINE_LAYER_PROFILE_MIN_TOKENS");
        const long n = (e != nullptr && e[0] != '\0') ? std::strtol(e, nullptr, 10) : 64;
        return n > 0 ? (uint32_t) n : 64u;
    }();
    return v;
}

static void wp_spine_layer_profile_split_cb(
        const char * backend_name,
        const ggml_cgraph * graph,
        int split_id,
        int n_splits,
        bool before,
        void * user_data) {
    auto * dispatcher = static_cast<pipe_expert_dispatcher::graph_dispatcher *>(user_data);
    if (dispatcher != nullptr) {
        dispatcher->spine_layer_profile_split(
            backend_name, graph, split_id, n_splits, before, std::chrono::steady_clock::now());
    }
}

static void wp_spine_profile_trace_write(
        uint32_t n_tokens,
        uint64_t ns_graph,
        const pipe_expert_dispatcher::graph_dispatcher::spine_profile_stats & stats) {
    static std::mutex mutex;
    static FILE * file = nullptr;
    static bool opened = false;

    std::lock_guard<std::mutex> lock(mutex);
    if (!opened) {
        file = std::fopen(wp_spine_profile_trace_path(), "w");
        opened = true;
    }
    if (file == nullptr) {
        return;
    }

    std::fprintf(file,
                 "WP_SPINE_FORWARD target n_tokens=%u ns_graph=%llu ns_dispatch_issue_total=%llu "
                 "ns_dispatch_wait_total=%llu ns_between_issue_and_wait_total=%llu "
                 "ns_before_first_issue=%llu ns_after_last_wait=%llu ns_gaps=%llu n_layers=%zu\n",
                 n_tokens,
                 (unsigned long long) ns_graph,
                 (unsigned long long) stats.ns_dispatch_issue_total,
                 (unsigned long long) stats.ns_dispatch_wait_total,
                 (unsigned long long) stats.ns_between_issue_and_wait_total,
                 (unsigned long long) stats.ns_before_first_issue,
                 (unsigned long long) stats.ns_after_last_wait,
                 (unsigned long long) stats.ns_gaps,
                 stats.n_layers);
    std::fflush(file);
}

class expert_dispatch_decode_scope {
  public:
    explicit expert_dispatch_decode_scope(pipe_expert_dispatcher::graph_dispatcher * dispatcher) :
        dispatcher_(dispatcher) {
        if (dispatcher_ != nullptr) {
            dispatcher_->begin_decode();
        }
    }

    ~expert_dispatch_decode_scope() {
        if (dispatcher_ != nullptr) {
            dispatcher_->end_decode();
        }
    }

  private:
    pipe_expert_dispatcher::graph_dispatcher * dispatcher_;
};

// Hand the dispatcher a host copy of every hash-layer tid2eid table, so the
// spine can answer "which experts will this token need on layers 0..H" without a
// forward pass and without a WeightPager.
//
// WHY THIS LIVES HERE AND NOT UNDER THE PAGER. llama.cpp:482 already does this
// same extraction -- but INSIDE the weight-pager setup, which llama.cpp:107
// skips entirely when --weight-paging is absent. The spine of the cross-machine
// layout runs the dense model with no paging at all, so that copy has never once
// been made on this topology. The lookup does not need a pager; only the
// expert->page half did, and that half now lives on the workers.
//
// Best effort by construction: prefetch is optional, so a table this cannot read
// must not fail the model load. But it is ALL OR NOTHING -- half a hash block
// registered would hint some layers and silently skip others, and the resulting
// half-measurement would read as a weak positive.
static void register_hash_oracle(const llama_model &                        model,
                                 pipe_expert_dispatcher::graph_dispatcher & dispatcher) {
    if (!pipe_expert_dispatcher::graph_dispatcher::hint_enabled()) {
        return;   // do not pay ~4 MB/layer of host copies for a feature that is off
    }
    const uint32_t n_hash = model.hparams.dsv4_hash_layer_count;
    if (n_hash == 0) {
        return;   // not a hash-routed model; nothing to register, not an error
    }

    try {
        std::vector<int32_t> host;
        for (uint32_t il = 0; il < n_hash && il < model.layers.size(); ++il) {
            const ggml_tensor * t = model.layers[il].ffn_gate_tid2eid;
            if (t == nullptr || t->type != GGML_TYPE_I32 ||
                t->ne[0] <= 0 || t->ne[1] <= 0) {
                throw std::runtime_error(
                    "hash layer " + std::to_string(il) + " has no usable tid2eid tensor");
            }
            const int32_t n_used  = (int32_t) t->ne[0];
            const int32_t n_vocab = (int32_t) t->ne[1];
            const size_t  n       = (size_t) n_used * (size_t) n_vocab;
            host.resize(n);
            if (t->buffer != nullptr) {
                ggml_backend_tensor_get(t, host.data(), 0, n * sizeof(int32_t));
            } else if (t->data != nullptr) {
                std::memcpy(host.data(), t->data, n * sizeof(int32_t));
            } else {
                throw std::runtime_error(
                    "hash layer " + std::to_string(il) + " tid2eid tensor has no data");
            }
            dispatcher.register_hash_layer((int32_t) il, n_used, n_vocab, host.data());
        }
    } catch (const std::exception & e) {
        dispatcher.clear_hash_oracle();
        LLAMA_LOG_WARN("%s: hash-layer prefetch oracle disabled: %s\n", __func__, e.what());
        return;
    }

    LLAMA_LOG_INFO("%s: hash-layer prefetch oracle ready: %zu layer(s)\n",
                   __func__, dispatcher.hash_oracle_layers());
}

// Hand the dispatcher a host f32 copy of each available routed layer's router
// (ffn_gate_inp + exp_probs_b) so the spine can score layer L from layer L-2's
// dispatch activations. The loaded tensors are reused; the gguf is not read
// again. The host copies are gated on WP_HINT_ROUTER2 actually asking for them.
static void register_router_oracle(const llama_model &                        model,
                                   pipe_expert_dispatcher::graph_dispatcher & dispatcher) {
    if (pipe_expert_dispatcher::graph_dispatcher::router2_topm() <= 0) {
        return;   // do not pay the host copies for a feature that is off
    }
    // WP_ROUTER2_ZERO_BIAS=1: register routers without ffn_exp_probs_b (zero bias), from layer 1.
    static const bool zero_bias = [] { const char * e = getenv("WP_ROUTER2_ZERO_BIAS"); return e && e[0] == '1'; }();
    const uint32_t min_il   = zero_bias ? 1u : 2u;
    const uint32_t n_layer  = model.hparams.n_layer();
    const int32_t  n_embd   = (int32_t) model.hparams.n_embd;
    const int32_t  n_expert = (int32_t) model.hparams.n_expert;
    try {
        std::vector<uint8_t> raw;
        std::vector<float>   w_host;
        std::vector<float>   b_host;
        std::vector<uint32_t> skipped;
        size_t registered = 0;
        const auto to_f32 = [&raw](const ggml_tensor * t, size_t n, std::vector<float> & out) {
            out.resize(n);
            const size_t bytes = ggml_nbytes(t);
            raw.resize(bytes);
            if (t->buffer != nullptr) {
                ggml_backend_tensor_get(t, raw.data(), 0, bytes);
            } else if (t->data != nullptr) {
                std::memcpy(raw.data(), t->data, bytes);
            } else {
                throw std::runtime_error(std::string(t->name) + " has no data");
            }
            if (t->type == GGML_TYPE_F32) {
                std::memcpy(out.data(), raw.data(), n * sizeof(float));
                return;
            }
            const auto * traits = ggml_get_type_traits(t->type);
            if (traits == nullptr || traits->to_float == nullptr) {
                throw std::runtime_error(std::string(t->name) + " has no f32 conversion");
            }
            traits->to_float(raw.data(), out.data(), (int64_t) n);
        };
        // Inspect all main-stack layers for coverage. Register targets 2..N only;
        // layers 0 and 1 have no two-layer lead.
        for (uint32_t il = 0; il < n_layer; ++il) {
            if (il >= model.layers.size()) {
                skipped.push_back(il);
                continue;
            }
            const ggml_tensor * w = model.layers[il].ffn_gate_inp;
            const ggml_tensor * b = model.layers[il].ffn_exp_probs_b;
            // A tensor that was created but never loaded (e.g. an MTP layer's
            // router on a spine that does not load its MTP stages) has no data
            // to read: treat it as absent rather than asserting in tensor_get.
            const auto unloaded = [](const ggml_tensor * t) {
                return t == nullptr || t->data == nullptr;
            };
            const bool has_b = !unloaded(b);
            if (unloaded(w) || (!has_b && !zero_bias)) {
                skipped.push_back(il);
                continue;
            }
            if (il < min_il) {
                continue;
            }
            if (w->ne[0] != n_embd || w->ne[1] != n_expert ||
                ggml_nelements(w) != (int64_t) n_embd * n_expert ||
                (has_b && ggml_nelements(b) != n_expert)) {
                throw std::runtime_error(
                    "layer " + std::to_string(il) + " has inconsistent router tensor dimensions");
            }
            to_f32(w, (size_t) n_embd * (size_t) n_expert, w_host);
            if (has_b) {
                to_f32(b, (size_t) n_expert, b_host);
            } else {
                b_host.assign((size_t) n_expert, 0.0f);
            }
            dispatcher.register_router_layer((int32_t) il, n_expert, n_embd,
                                             w_host.data(), b_host.data());
            ++registered;
        }
        if (registered == 0) {
            throw std::runtime_error("no layers have usable router tensors");
        }

        std::string skipped_text = "[";
        for (size_t i = 0; i < skipped.size(); ++i) {
            if (i > 0) {
                skipped_text += ",";
            }
            skipped_text += std::to_string(skipped[i]);
        }
        skipped_text += "]";
        LLAMA_LOG_INFO("%s: router2 oracle ready: %zu layer(s), skipped %s (missing tensors), lookahead +2, top-%d\n",
                       __func__, dispatcher.router_oracle_layers(), skipped_text.c_str(),
                       pipe_expert_dispatcher::graph_dispatcher::router2_topm());
    } catch (const std::exception & e) {
        dispatcher.clear_router_oracle();
        LLAMA_LOG_WARN("%s: cross-layer router oracle disabled: %s\n", __func__, e.what());
        return;
    }
}

int llama_context::expert_prefetch_hint(const llama_token * tokens, int n_tokens,
                                        int n_certain, const float * conf) {
    if (expert_dispatch == nullptr || tokens == nullptr || n_tokens <= 0) {
        return 0;
    }
    // n_certain < 0 means "all of them", which is what every caller that has no
    // prediction wants and keeps the common case unannotated.
    const size_t certain = n_certain < 0 ? (size_t) n_tokens
                                         : (size_t) std::min(n_certain, n_tokens);
    return (int) expert_dispatch->prefetch_for_tokens(tokens, (size_t) n_tokens, certain, conf);
}

int llama_expert_prefetch_hint(struct llama_context * ctx,
                               const llama_token * tokens,
                               int n_tokens,
                               int n_certain,
                               const float * conf) {
    if (ctx == nullptr) {
        return 0;
    }
    return ctx->expert_prefetch_hint(tokens, n_tokens, n_certain, conf);
}

bool llama_context::hint_trace_enabled() const {
    return expert_dispatch != nullptr && pipe_expert_dispatcher::graph_dispatcher::hint_trace_enabled();
}

void llama_context::hint_trace_draft(uint32_t n_slots, const llama_token * tokens, const float * conf,
                                     llama_token anchor, const float * hidden, uint32_t n_embd_h, uint32_t flags) {
    if (!hint_trace_enabled()) {
        return;
    }
    expert_dispatch->trace_draft(n_slots, (const int32_t *) tokens, conf, (int32_t) anchor, hidden, n_embd_h, flags);
}

void llama_context::hint_trace_accept(llama_seq_id seq, uint32_t n_draft, const llama_token * draft,
                                      uint32_t n_accepted, const llama_token * emitted, uint32_t n_emitted,
                                      uint32_t flags) {
    if (!hint_trace_enabled()) {
        return;
    }
    expert_dispatch->trace_accept(seq, n_draft, (const int32_t *) draft, n_accepted,
                                  (const int32_t *) emitted, n_emitted, flags);
}

bool llama_hint_trace_enabled(struct llama_context * ctx) {
    return ctx != nullptr && ctx->hint_trace_enabled();
}

void llama_hint_trace_draft(struct llama_context * ctx, uint32_t n_slots, const llama_token * tokens,
                            const float * conf, llama_token anchor, const float * hidden,
                            uint32_t n_embd_h, uint32_t flags) {
    if (ctx != nullptr) {
        ctx->hint_trace_draft(n_slots, tokens, conf, anchor, hidden, n_embd_h, flags);
    }
}

void llama_hint_trace_accept(struct llama_context * ctx, llama_seq_id seq, uint32_t n_draft,
                             const llama_token * draft, uint32_t n_accepted,
                             const llama_token * emitted, uint32_t n_emitted, uint32_t flags) {
    if (ctx != nullptr) {
        ctx->hint_trace_accept(seq, n_draft, draft, n_accepted, emitted, n_emitted, flags);
    }
}

struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t n_tokens_per_seq;
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/ "Flash Attention",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_flash_attn_kv_rows_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN_KV_ROWS,
    /*.name             =*/ "Flash Attention over K/V rows",
    /*.n_tokens_per_seq =*/ 1,
};

// MAD-LAB (D2): fork keeps the non-fused lightning indexer fallback, so the LID op is probed
static const llm_fused_op_probe llm_fused_op_lid_probe = {
    /*.op               =*/ LLM_FUSED_OP_LIGHTNING_INDEXER,
    /*.name             =*/ "Lightning Indexer",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/ "fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/ "fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/ "fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_top_k_mask_probe = {
    /*.op               =*/ LLM_FUSED_OP_TOP_K_MASK,
    /*.name             =*/ "fused top-k mask",
    /*.n_tokens_per_seq =*/ 1,
};

// RDNA4_INKLING_FAST: memories whose state the engine owns, keyed by the memory object. A partial llama_memory_seq_rm
// on such a memory cannot use the ggml cells (the recurrent half of the hybrid cache rejects a partial removal, and
// the engine has no ggml storage to roll back), so the cell metadata is rebuilt to the requested length from the
// engine's token history (llama_inkling_fast::sync_memory_len). The engine rewinds itself exactly on its next decode
// at that position, or when its state is saved.
struct inkling_mem_reg {
    llama_inkling_fast * eng;
    const llama_vocab  * vocab;
    uint32_t n_batch, n_ubatch, n_ppe;
    bool cheap_rm;   // recurrent half truncates in place (no-storage rollback): a partial seq_rm is metadata-only
};
static std::mutex g_inkling_mem_mutex;
static std::unordered_map<const llama_memory_i *, inkling_mem_reg> g_inkling_mem_regs;

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    // MTP uses the embd input for the hidden state
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd(),
                llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    // MAD-LAB: a speculative context reuses its parent's dispatcher connection.
    const bool expert_dispatch_borrowed =
        params.ctx_other != nullptr && params.ctx_other->expert_dispatch != nullptr;
    bool expert_dispatch_enabled =
        (params.expert_dispatch != nullptr && params.expert_dispatch[0] != '\0') || expert_dispatch_borrowed;
    if (model.routed_experts_external && !expert_dispatch_enabled) {
        throw std::runtime_error(
            "model metadata 'weight_pager.routed_experts_external' is true but "
            "--expert-dispatch is missing; refusing to run without routed experts");
    }
    // A sidecar MTP/DFlash GGUF ships its own routed experts in-file. It still
    // inherits the target's --expert-dispatch string (and ctx_other, which would
    // otherwise borrow the spine's worker connection). Dispatching those layers
    // hits workers that only hold the trunk. Compute MoE locally unless this
    // model actually marked experts as external.
    if (expert_dispatch_enabled && !model.routed_experts_external) {
        LLAMA_LOG_INFO("%s: --expert-dispatch ignored; model ships routed experts in-file\n", __func__);
        expert_dispatch_enabled = false;
    }
    if (expert_dispatch_enabled) {
        // MAD-LAB: QWEN4EXP joins the list. Its build_layer_ffn calls the same
        // build_moe_ffn, and it satisfies that function's dispatch preconditions:
        // LLM_FFN_SILU, no expert biases, no per-expert scales, and a shared expert
        // that is computed on the spine and added after the dispatch returns.
        // QWEN35MOE (Qwen3.5-A3B / Qwen3.6-35B-A3B) added 2026-09-21 on the same
        // standard: build_layer_ffn -> build_moe_ffn(LLM_FFN_SILU, norm_w, SOFTMAX),
        // no expert biases, no per-expert scales for non-ml8 experts, sigmoid-gated
        // shared expert computed on the spine after the routed sum.
        if (model.arch != LLM_ARCH_DEEPSEEK2 && model.arch != LLM_ARCH_GLM_DSA &&
            model.arch != LLM_ARCH_DEEPSEEK4 && model.arch != LLM_ARCH_QWEN4EXP &&
            model.arch != LLM_ARCH_DEEPSEEK41 && model.arch != LLM_ARCH_QWEN35MOE) {
            throw std::runtime_error("expert dispatch currently supports only models using the DeepSeek2, GLM-DSA, DeepSeek4, DeepSeek41, Qwen4Exp or Qwen35MoE graph");
        }
        // last_no_defer_layer = last main-graph MoE index (excludes NextN/MTP).
        // Worker HELLO lists can include the MTP block (e.g. layer 78) which the
        // main stack never dispatches; using that max as "last" left every
        // token's real last MoE deferred and inflated n_deferred_late.
        const int32_t last_no_defer =
            hparams.n_layer() > 0 ? (int32_t) hparams.n_layer() - 1 : -1;
        if (expert_dispatch_borrowed) {
            expert_dispatch = params.ctx_other->expert_dispatch;
            // MAD-LAB: keep dispatcher borrowing visible at the server's default log threshold.
            LLAMA_LOG_WARN("%s: borrowing expert dispatcher from parent context (%zu workers)\n",
                           __func__, expert_dispatch->n_workers());
        } else {
            // Layers whose router is narrower than hparams.n_expert (V4.1's MTP
            // stages route over 128 of 384): pass their own width so the
            // dispatcher does not demand coverage of experts that do not exist.
            // A NextN/MTP layer this model did not load (spec decode off) gets 0:
            // workers may still advertise it, but nothing will ever dispatch to it.
            std::map<int32_t, int32_t> layer_n_expert;
            // WP_DISPATCH_ALLOW_LOCAL_ONLY: dense main-stack layers have no routed experts to cover.
            const char * local_only_gate = std::getenv("WP_DISPATCH_ALLOW_LOCAL_ONLY");
            const bool local_only_dense_zero = local_only_gate != nullptr && local_only_gate[0] == '1';
            for (uint32_t il = 0; il < hparams.n_layer_all && il < model.layers.size(); ++il) {
                const ggml_tensor * gate_inp = model.layers[il].ffn_gate_inp;
                if (gate_inp == nullptr) {
                    // WP_DISPATCH_ALLOW_LOCAL_ONLY: only a layer with no routed-expert tensors at all is dense.
                    const bool has_routed = model.layers[il].ffn_gate_exps != nullptr ||
                                            model.layers[il].ffn_up_exps != nullptr;
                    if (il >= hparams.n_layer() || (local_only_dense_zero && !has_routed)) {
                        layer_n_expert[(int32_t) il] = 0;
                    }
                } else if (gate_inp->ne[1] != (int64_t) hparams.n_expert) {
                    layer_n_expert[(int32_t) il] = (int32_t) gate_inp->ne[1];
                }
            }
            if (local_only_dense_zero) {
                int32_t n_zero = 0;
                for (const auto & kv : layer_n_expert) {
                    n_zero += kv.second == 0 && kv.first < (int32_t) hparams.n_layer();
                }
                LLAMA_LOG_WARN("%s: WP_DISPATCH_ALLOW_LOCAL_ONLY: layer_n_expert entries=%zu, main-stack zero-count=%d, "
                               "n_layer=%u, n_layer_all=%u, n_expert=%u, model.layers=%zu\n",
                               __func__, layer_n_expert.size(), (int) n_zero, hparams.n_layer(),
                               hparams.n_layer_all, hparams.n_expert, model.layers.size());
            }
            expert_dispatch_owned.reset(new pipe_expert_dispatcher::graph_dispatcher(
                params.expert_dispatch,
                (int32_t) hparams.n_embd,
                (int32_t) hparams.n_ff_exp(),
                (int32_t) hparams.n_expert,
                (int32_t) hparams.n_expert_used(),
                last_no_defer,
                (int32_t) model.vocab.token_mask(),
                layer_n_expert));
            expert_dispatch = expert_dispatch_owned.get();
            LLAMA_LOG_INFO("%s: connected %zu expert workers\n", __func__, expert_dispatch->n_workers());
            register_hash_oracle(model, *expert_dispatch_owned);
            register_router_oracle(model, *expert_dispatch_owned);
        }
    }

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    cparams.type_state = params.type_state == GGML_TYPE_COUNT ? GGML_TYPE_F32 : params.type_state;
    if (cparams.n_rs_seq > 0 && (!llm_arch_supports_rs_rollback(model.arch) || !hparams.causal_attn)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }

    // delta-net rollback keeps one state and the inputs of the last ubatch; the gdn op replays the kept tokens before the new ones
    // upstream #31669 mechanism. The fork keeps its own rollback / LLAMA_GDN_REPLAY, so this is OFF unless LLAMA_RS_REPLAY=1
    // (sync 2026-12-01: upstream replay is not validated against the fork's qwen35 / delta-net graphs)
    cparams.rs_replay = getenv("LLAMA_RS_REPLAY") != nullptr && atoi(getenv("LLAMA_RS_REPLAY")) != 0 && cparams.n_rs_seq > 0 && (
            model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP ||
            model.arch == LLM_ARCH_CLOVER_MOE ||
            // KDA
            model.arch == LLM_ARCH_KIMI_K3 || model.arch == LLM_ARCH_KIMI_K31 || model.arch == LLM_ARCH_GLM5_NEXT ||
            model.arch == LLM_ARCH_BAILINGMOE3 || model.arch == LLM_ARCH_RAON1_MINI);

    cparams.n_threads               = params.n_threads;
    cparams.n_threads_batch         = params.n_threads_batch;
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings              = params.embeddings;
    cparams.embeddings_nextn        = false;
    cparams.dspark_state            = &dspark_state;
    cparams.embeddings_nextn_masked = false;
    cparams.embd_sparse_outputs     = params.embd_sparse_outputs;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.no_perf                 = params.no_perf;

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    cparams.embeddings_layer_inp_external.resize(hparams.n_layer() + 1, false);
    cparams.embeddings_layer_inp_dev = false;
    cparams.embeddings_nextn_dev     = false;
    cparams.ctx_state_src            = nullptr;
    embd_layer_inp.resize(hparams.n_layer() + 1);

    cparams.ctx_type          = params.ctx_type;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    cparams.ctx_other = nullptr;
    cparams.tensor_split = model.split_mode() == LLAMA_SPLIT_MODE_TENSOR;
    if (cparams.tensor_split) {
        // the ml8-4 radiance activation-pipeline fusion (MT_ML8_4_RADIANCE_FUSE / _REDIRECT_YOUT, ggml-cuda.cu) gives
        // wrong output on per-device shards (garbage text, zero draft acceptance on a two-GPU TP alias with mixed VRAM sizes);
        // it runs inside each device's sub-graph and cannot tell, so turn it off before the backend first reads it
        // WP_TP_RADIANCE=1 bypasses this force-off (bisect/debug only): the radiance env vars are left as set.
        const char * wp_tp_radiance = getenv("WP_TP_RADIANCE");
        if (wp_tp_radiance != nullptr && wp_tp_radiance[0] == '1') {
            static bool wp_tp_radiance_logged = false;
            if (!wp_tp_radiance_logged) {
                wp_tp_radiance_logged = true;
                const char * fuse = getenv("MT_ML8_4_RADIANCE_FUSE");
                const char * redir = getenv("MT_ML8_4_RADIANCE_REDIRECT_YOUT");
                LLAMA_LOG_WARN("%s: WP_TP_RADIANCE=1 -- ml8-4 radiance NOT forced off under --split-mode tensor "
                               "(MT_ML8_4_RADIANCE_FUSE=%s MT_ML8_4_RADIANCE_REDIRECT_YOUT=%s)\n", __func__,
                               fuse ? fuse : "unset", redir ? redir : "unset");
            }
        } else {
            for (const char * v : { "MT_ML8_4_RADIANCE_FUSE", "MT_ML8_4_RADIANCE_REDIRECT_YOUT" }) {
                const char * e = getenv(v);
                if (e != nullptr && e[0] != '0') {
                    LLAMA_LOG_WARN("%s: %s=%s ignored under --split-mode tensor\n", __func__, v, e);
                    setenv(v, "0", 1);
                }
            }
        }
    }

    // TODO: more generic
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        if (params.ctx_other == nullptr) {
            // TODO: change from runtime_error to llama_exception to avoid printing error message
            throw std::runtime_error("Gemma4Assistant requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH) {
        if (model.tok_embd == nullptr || model.output == nullptr) {
            if (params.ctx_other == nullptr) {
                throw std::runtime_error(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
            }
            cparams.ctx_other = params.ctx_other;
        } else if (model.arch == LLM_ARCH_DFLASH) {
            // used to read the target's layer input device buffer
            cparams.ctx_other = params.ctx_other;
        }
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    cparams.yarn_attn_factor = model.get_yarn_attn_factor(cparams);
    if (cparams.yarn_ext_factor != 0) {
        const float factor = 1.0f / cparams.rope_freq_scale;
        // ggml re-applies mscale * (1 + 0.1f * logf(1.0f / freq_scale)) when ext_factor != 0, so cancel it here
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }
    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    // MAD-LAB (2026-09-04): upstream 866322481 "context : disable non-fused GDN and
    // LID ops" sets auto_flid to false, because upstream deleted the reason to probe.
    // THIS FORK STILL HAS THE NON-FUSED LIGHTNING INDEXER FALLBACK (src/models/deepseek4.cpp)
    // and probes it for backend+device support in resolve_fused_ops(). Restored, with an
    // env escape hatch: WP_AUTO_FLID=0 -> upstream behaviour (forced on, no probe).
    // (2026-11 sync: upstream also removed the fused-GDN cparams, so the matching
    // WP_AUTO_FGDN probe is gone with them.)
    static const bool s_auto_flid = [] {
        const char * v = std::getenv("WP_AUTO_FLID"); return v == nullptr || v[0] != '0';
    }();

    // the KV cache is shared with ctx_other, so follow its flash attention setting instead of resolving it here:
    // the probe disables it when the layers and the shared KV are on different devices, which breaks a quantized V cache
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        const bool flash_attn_other = cparams.ctx_other->get_cparams().flash_attn;
        if (!cparams.auto_fa && cparams.flash_attn != flash_attn_other) {
            LLAMA_LOG_WARN("%s: flash_attn = %d does not match the context the KV cache is shared with, using %d\n",
                    __func__, cparams.flash_attn, flash_attn_other);
        }
        cparams.flash_attn = flash_attn_other;
        cparams.auto_fa    = false;
    }

    // SYNC-TODO(D2): fork keeps the non-fused LID fallback (deepseek41.cpp); upstream always fuses.
    cparams.fused_lid = true;
    cparams.auto_flid = s_auto_flid;

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    cparams.auto_fhc           = true;

    // only the indexer models build this mask, skip the probe for the others
    cparams.fused_top_k_mask = true;
    cparams.auto_ftkm        = hparams.indexer_top_k > 0;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0 ?
            cparams.n_outputs_max : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    cparams.op_offload     = params.op_offload;
    cparams.kv_unified     = params.kv_unified;
    cparams.kv_quantized   = ggml_is_quantized(params.type_k) || ggml_is_quantized(params.type_v);

    // the Hy4 flash pools gather their members from a single KV stream
    if (model.arch == LLM_ARCH_HY_V4_FLASH && !cparams.kv_unified && cparams.n_seq_max > 1) {
        LLAMA_LOG_WARN("%s: %s needs a unified KV cache, the sequences share n_ctx\n", __func__, llm_arch_name(model.arch));
        cparams.kv_unified = true;
    }

    cparams.moe_cache_size      = params.moe_cache_size;
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;

    // resolved after flash attention, see resolve_fused_ops()
    {
        cparams.fused_kv_rows = false;

        const char * LLAMA_KV_ROWS_DISABLE = getenv("LLAMA_KV_ROWS_DISABLE");
        if (!LLAMA_KV_ROWS_DISABLE) {
            cparams.auto_fkvr = cparams.kv_unified;
        } else {
            LLAMA_LOG_INFO("%s: LLAMA_KV_ROWS_DISABLE set, disabling kv_rows\n", __func__);
            cparams.auto_fkvr = false;
        }
    }

    // initialized later
    cparams.pipeline_parallel = false;
    cparams.training = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    {
        const char * LLAMA_MOE_RANDOM_ROUTING = getenv("LLAMA_MOE_RANDOM_ROUTING");
        cparams.moe_random_routing = LLAMA_MOE_RANDOM_ROUTING ? (atoi(LLAMA_MOE_RANDOM_ROUTING) != 0) : false;

        if (cparams.moe_random_routing && hparams.n_expert > 0) {
            LLAMA_LOG_WARN("%s: MoE random routing enabled - the output is not valid, use for benchmarks only\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch              = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: rs_replay             = %s\n",   __func__, cparams.rs_replay ? "true" : "false");
    LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
    LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (!hparams.vocab_only) {
        // GPU backends
        for (const auto & dev : model.devices) {
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // tensors of ctx_other (e.g. a shared KV cache) can be on devices that this model does not use
        if (cparams.ctx_other) {
            for (const auto & dev_other : llama_get_model(cparams.ctx_other)->devices) {
                const bool found = std::any_of(model.devices.begin(), model.devices.end(),
                        [&](const llama_device & dev) { return dev.dev == dev_other.dev; });
                if (found) {
                    continue;
                }
                ggml_backend_t backend = ggml_backend_dev_init(dev_other.dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev_other.dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // Cross-host tensor parallelism: open the persistent peer connection and install the
        // cross-host reducer on the meta backend. Without it the meta backend performs only its
        // local (intra-process) reduce, which is exactly the pre-TP behaviour.
        //
        // The step logs below exist because the first two-machine run stalled for twenty minutes
        // somewhere in this constructor with no output at all, and there was no way to tell from
        // the log whether it had reached the socket, the KV allocation or neither. Each phase now
        // announces itself. They are gated on tp_peer so a non-TP run's log is unchanged.
        const bool tp_trace = params.tp_peer != nullptr && params.tp_peer[0] != '\0';
        if (tp_trace) {
            LLAMA_LOG_INFO("%s: cross-host TP: backends initialised (%zu local, plus CPU); "
                           "looking for a meta device or a tensor-parallel shard\n", __func__, backends.size() - 1);
        }
        // Opens the peer connection for a world of n_world devices of which this process owns
        // [rank_first, rank_first + n_local). `meta` is the meta backend to install the cross-host
        // reducer on, or nullptr for a shard model (-sm none): there the partial sums are reduced
        // inside the graph by the devices themselves, so the host hook is not used at all, and the
        // two processes only need the lockstep (HELLO, mirrored batches, mirrored memory ops).
        auto tp_connect = [&](size_t n_world, size_t rank_first, size_t n_local, ggml_backend_t meta) {
            if (params.tp_peer == nullptr || params.tp_peer[0] == '\0') {
                throw std::runtime_error(
                    "cross-host tensor parallelism needs --tp-peer: the meta device spans a world "
                    "wider than this process's devices but no peer address was given");
            }
            std::string host;
            int port = 0;
            if (!pipe_tp_comm::parse_peer(params.tp_peer, &host, &port)) {
                throw std::runtime_error(format("invalid --tp-peer '%s', expected host:port", params.tp_peer));
            }

            // Widest partial that can be exchanged: the PARTIAL nodes are the row-parallel
            // projections' outputs, n_embd wide per token. Sized here so the hot path never
            // allocates; a wider node grows it once rather than failing.
            const size_t max_values = (size_t) hparams.n_embd * cparams.n_ubatch;
            // Default 30 minutes (WP_TP_CONNECT_TIMEOUT_MS), not 60 seconds. The old minute was
            // shorter than the difference between the two ranks' model loads on this rig, which
            // is what killed the first two-machine run. The port itself is bound long before this
            // point by llama_tp_prebind_peer(), so on the leader this is only the accept.
            const int timeout_ms = params.tp_connect_timeout_ms > 0
                ? params.tp_connect_timeout_ms
                : pipe_tp_comm::default_connect_timeout_ms();

            // TWO INDEPENDENT ROLES, and conflating them is what broke the live run.
            //   tp_is_rank0  the LEADER role: who samples, who mirrors batches and memory ops, and
            //                which operand is S_rank0 in the fixed-order add. Always device 0.
            //   do_listen    the SOCKET role: who binds and who dials. Set by the firewall, not by
            //                the topology - the target host is default-deny inbound, so the only
            //                direction that connects is main dialling 2026. Rank 0 remains the
            //                leader either way; only the socket flips.
            tp_is_rank0 = (rank_first == 0);
            const bool do_listen = llama_tp_should_listen(params.tp_peer, (int32_t) rank_first, params.tp_listen);
            LLAMA_LOG_INFO("%s: cross-host TP: rank owns world devices [%zu,%zu) of %zu; %s, %s %s:%d\n",
                    __func__, rank_first, rank_first + n_local, n_world,
                    tp_is_rank0 ? "LEADER" : "FOLLOWER",
                    do_listen ? "listening on" : "connecting to", host.c_str(), port);

            LLAMA_LOG_INFO("%s: cross-host TP: %s (cap %.0f s, WP_TP_CONNECT_TIMEOUT_MS)\n",
                    __func__,
                    do_listen ? "waiting for the peer rank to connect" : "connecting to the peer rank",
                    timeout_ms / 1000.0);
            tp_comm = do_listen
                ? pipe_tp_comm::listen (host, port, max_values, timeout_ms)
                : pipe_tp_comm::connect(host, port, max_values, timeout_ms);
            if (!tp_comm) {
                throw std::runtime_error(format("cross-host tensor parallelism: failed to establish the peer connection to %s:%d", host.c_str(), port));
            }
            LLAMA_LOG_INFO("%s: cross-host TP: peer connection established\n", __func__);

            // Startup equality gate (spec D.2). Anything that would make the two ranks build
            // different graphs or different row maps has to fail HERE, loudly, and not a hundred
            // layers into the first token.
            if (!tp_hello_exchange((uint32_t) n_world, (uint32_t) rank_first, (uint32_t) n_local,
                                   (uint32_t) params.type_k, (uint32_t) params.type_v)) {
                throw std::runtime_error("cross-host tensor parallelism: the HELLO handshake with the peer rank failed");
            }

            if (meta != nullptr) {
                ggml_backend_meta_set_cross_host_reduce(meta, llama_context::tp_cross_host_reduce, this);
            }

            if (tp_is_rank0) {
                // NOTE: the process-wide leader registration happens in llama_init_from_model,
                // AFTER this constructor has returned successfully. Doing it here would leave
                // g_llama_tp_leader pointing at a half-built object if any later step of the
                // constructor threw - and ~llama_context, which is what clears it, does not run
                // for a constructor that threw.
                if (g_llama_tp_leader != nullptr) {
                    throw std::runtime_error("cross-host tensor parallelism: a second leader context in one process is not supported");
                }
            } else {
                LLAMA_LOG_INFO("%s: cross-host TP: this rank is a FOLLOWER - no sampler, no HTTP; "
                               "it decodes only what the leader mirrors to it\n", __func__);
            }
        };

        // Meta-device tensor parallelism (-sm tensor): the meta backend already knows the world.
        for (auto & backend : backends) {
            if (!ggml_backend_meta_is_meta(backend.get())) {
                continue;
            }
            const size_t n_world    = ggml_backend_meta_n_world(backend.get());
            const size_t rank_first = ggml_backend_meta_rank_first(backend.get());
            const size_t n_local    = ggml_backend_meta_n_local(backend.get());
            if (n_world <= n_local) {
                continue; // single-process tensor parallelism, nothing to connect
            }
            tp_connect(n_world, rank_first, n_local, backend.get());
        }

        // Shard model (tp.world in the GGUF, -sm none): an ordinary single-device model per rank.
        // The world and this rank's device come from the file, not from the meta backend, and no
        // cross-host reducer is installed. Shard files are only meaningful in this mode.
        if (model.hparams.tp_world > 1) {
            if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
                throw std::runtime_error(format(
                    "this model is a tensor-parallel shard (tp.world = %u, tp.rank = %u) and must be "
                    "loaded with -sm none on its own device; --split-mode tensor cannot be used with it",
                    model.hparams.tp_world, model.hparams.tp_rank));
            }
            if (tp_comm) {
                throw std::runtime_error("cross-host tensor parallelism: a tensor-parallel shard model cannot be combined with a meta device");
            }
            if (model.hparams.tp_rank >= model.hparams.tp_world) {
                throw std::runtime_error(format("tensor-parallel shard: tp.rank %u is outside tp.world %u",
                    model.hparams.tp_rank, model.hparams.tp_world));
            }
            if (params.tp_peer == nullptr || params.tp_peer[0] == '\0') {
                throw std::runtime_error(format(
                    "this model is a tensor-parallel shard (tp.world = %u, tp.rank = %u): it needs "
                    "--tp-world %u --tp-rank %u --tp-peer HOST:PORT to reach the other rank",
                    model.hparams.tp_world, model.hparams.tp_rank,
                    model.hparams.tp_world, model.hparams.tp_rank));
            }
            tp_connect(model.hparams.tp_world, model.hparams.tp_rank, 1, nullptr);
        }

        if (tp_trace) {
            LLAMA_LOG_INFO("%s: cross-host TP: peer handshake done; continuing context "
                           "construction (output buffer, then the KV/SSM allocation)\n", __func__);
        }

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        // RDNA4_INKLING_FAST: the engine owns the KV and conv state. Decided before the memory is created:
        // the ggml memory then keeps only its bookkeeping (no_alloc), see below.
        if (!model.no_alloc() && !cparams.embeddings) {  // not in the no-alloc fit probe
            // positions per sequence: the per-stream size, or an even share of a unified cache (the engine keeps each
            // sequence's KV separately, so a unified pool cannot be over-committed by one sequence)
            const uint32_t n_seq = std::max<uint32_t>(1, cparams.n_seq_max);
            const uint32_t n_ctx_seq = cparams.kv_unified ? cparams.n_ctx / n_seq : cparams.n_ctx_seq;
            inkling_fast = llama_inkling_fast::create(model, n_ctx_seq, cparams.n_batch, n_seq);
        }

        llama_memory_params params_mem = {
            /*.type_k                      =*/ params.type_k,
            /*.type_v                      =*/ params.type_v,
            /*.swa_full                    =*/ params.swa_full,
            /*.ctx_type                    =*/ cparams.ctx_type,
            /*.kv_tier_enabled             =*/ params.kv_tier_enabled,
            /*.kv_tier_hot_pct             =*/ params.kv_tier_hot_pct,
            /*.kv_tier_warm_pct            =*/ params.kv_tier_warm_pct,
            /*.kv_tier_cold_pct            =*/ params.kv_tier_cold_pct,
            /*.kv_tier_ssd_path            =*/ params.kv_tier_ssd_path,
            /*.kv_tier_eviction_policy     =*/ params.kv_tier_eviction_policy,
            /*.kv_tier_compression         =*/ params.kv_tier_compression,
            /*.kv_tier_attention_threshold =*/ params.kv_tier_attention_threshold,
            /*.kv_tier_warm_device         =*/ params.kv_tier_warm_device,
            /*.kv_tier_warm_mlock          =*/ params.kv_tier_warm_mlock,
            /*.kv_tier_total_ctx           =*/ params.kv_tier_total_ctx,
            /*.kv_tier_semantic_index      =*/ params.kv_tier_semantic_index,
            /*.kv_tier_semantic_query_prefix=*/ params.kv_tier_semantic_query_prefix,
            /*.kv_tier_semantic_doc_prefix =*/ params.kv_tier_semantic_doc_prefix,
            /*.kv_tier_semantic_threshold  =*/ params.kv_tier_semantic_threshold,
            /*.kv_tier_semantic_topk       =*/ params.kv_tier_semantic_topk,
            /*.kv_tier_semantic_parallel   =*/ params.kv_tier_semantic_parallel,
            /*.kv_tier_semantic_threads    =*/ params.kv_tier_semantic_threads,
            /*.kv_tier_paged_blocks        =*/ params.kv_tier_paged_blocks,
            /*.kv_tier_paged_block_size    =*/ params.kv_tier_paged_block_size,
            /*.kv_tier_cold_resume         =*/ params.kv_tier_cold_resume,
            /*.kv_tier_instance_id         =*/ params.kv_tier_instance_id,
            /*.kv_tier_cold_budget_mb      =*/ params.kv_tier_cold_budget_mb,
            /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
            /*.no_alloc  =*/ model.no_alloc() || inkling_fast != nullptr,
        };

        memory.reset(model.create_memory(params_mem, cparams));
        if (!memory) {
            inkling_fast.reset();
        }
        if (inkling_fast) {
            size_t sim_bytes = 0;
            for (const auto & [buft, size] : memory->memory_breakdown()) {
                sim_bytes += size;
            }
            LLAMA_LOG_INFO("%s: RDNA4_INKLING_FAST: ggml KV/recurrent memory has no storage (would allocate %.2f MiB)\n",
                           __func__, sim_bytes / 1024.0 / 1024.0);
        }

        if (inkling_fast && memory) {
            // the recurrent half of the hybrid cache may move its tail back without storage (FP-D2a)
            bool cheap_rm = false;
            if (auto * hy = dynamic_cast<llama_memory_hybrid_iswa *>(memory.get())) {
                if (auto * rc = hy->get_mem_recr()) {
                    rc->set_no_storage_rollback(true);
                    cheap_rm = true;
                }
            }
            std::lock_guard<std::mutex> lock(g_inkling_mem_mutex);
            g_inkling_mem_regs[memory.get()] = { inkling_fast.get(), &model.vocab, cparams.n_batch, cparams.n_ubatch,
                                                 (uint32_t) model.hparams.n_pos_per_embd(), cheap_rm };
        }

        // Serialization-only knob: no effect on the live state, so it is set
        // after construction rather than threaded through every memory ctor.
        if (memory && cparams.type_state != GGML_TYPE_F32) {
            memory->set_state_type(cparams.type_state);
            LLAMA_LOG_INFO("%s: recurrent state will be serialized as %s\n",
                           __func__, ggml_type_name(cparams.type_state));
        }
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        // host buffer for CPU-backend state copies: first GPU device, else the first device
        ggml_backend_dev_t host_buft_dev = nullptr;
        for (const auto & d : model.devices) {
            if (ggml_backend_dev_type(d.dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                host_buft_dev = d.dev;
                break;
            }
        }
        if (host_buft_dev == nullptr && !model.devices.empty()) {
            host_buft_dev = model.devices[0].dev;
        }

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && host_buft_dev != nullptr) {
                // use the host buffer of a GPU device for faster transfer of the intermediate state
                auto * host_buft = ggml_backend_dev_host_buffer_type(host_buft_dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // WP_LOCAL_EXPERT_OWNER: the local masked node runs on the GPU backend of the device holding the
        // provider's arena (matched by device identity). A device with no backend in this context is a
        // misconfiguration: fail loudly rather than silently moving the experts to another GPU. The old
        // first-GPU fallback is only taken with explicit opt-in WP_LOCAL_EXPERT_ALLOW_GPU_FALLBACK=1.
        if (expert_dispatch_owned != nullptr && pipe_local_experts::get_provider() != nullptr) {
            const ggml_backend_dev_t local_dev = pipe_local_experts::get_provider()->device();
            const std::string local_name = local_dev ? ggml_backend_dev_name(local_dev) : "(null)";
            ggml_backend_t local_backend = nullptr;
            for (ggml_backend_t b : backend_ptrs) {
                if (local_dev != nullptr && ggml_backend_get_device(b) == local_dev) {
                    local_backend = b;
                    break;
                }
            }
            if (local_backend == nullptr) {
                std::string available;
                for (ggml_backend_t b : backend_ptrs) {
                    ggml_backend_dev_t d = ggml_backend_get_device(b);
                    if (!available.empty()) {
                        available += ", ";
                    }
                    available += std::string(ggml_backend_dev_name(d)) + " (" + ggml_backend_dev_description(d) + ")";
                }
                const char * opt_in = std::getenv("WP_LOCAL_EXPERT_ALLOW_GPU_FALLBACK");
                if (opt_in != nullptr && std::string(opt_in) == "1") {
                    for (ggml_backend_t b : backend_ptrs) {
                        if (ggml_backend_dev_type(ggml_backend_get_device(b)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                            local_backend = b;
                            break;
                        }
                    }
                    LLAMA_LOG_WARN("%s: local expert device '%s' not in the backend list, using the first GPU backend "
                                   "(WP_LOCAL_EXPERT_ALLOW_GPU_FALLBACK=1); available: %s\n",
                                   __func__, local_name.c_str(), available.c_str());
                }
                if (local_backend == nullptr) {
                    throw std::runtime_error("WP_LOCAL_EXPERT_OWNER: local expert device '" + local_name +
                                             "' has no backend in this context; available backends: " + available +
                                             ". Set WP_LOCAL_EXPERT_ALLOW_GPU_FALLBACK=1 to use the first GPU backend");
                }
            }
            expert_dispatch_owned->set_local_compute_backend(local_backend);
        }

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > model.hparams.n_layer_all &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            !model.has_tensor_overrides() &&
            cparams.moe_cache_size == 0; // not supported by the MoE cache

        // Weight-paging hetero split injects tensor_buft_overrides (experts vs
        // dense). Pipeline PP on that layout tries multi-device compute buffers
        // that do not fit (measured: ~94 GiB compute reserve fails on the first GPU). Force off.
        if (pipeline_parallel && model.wp_pager != nullptr) {
            pipeline_parallel = false;
            LLAMA_LOG_WARN("%s: pipeline parallelism disabled under weight-paging multi-device\n",
                           __func__);
        }

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        if (cparams.moe_cache_size > 0) {
            moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft, cparams.moe_cache_size, cparams.moe_cache_cpu_share);
        }

        sched_reserve();

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }
}

llama_context::~llama_context() {
    // wait for any pending asynchronous copies into the output buffers before they are freed
    synchronize();

    {
        std::lock_guard<std::mutex> lock(g_inkling_mem_mutex);
        g_inkling_mem_regs.erase(memory.get());
    }

    // MAD-LAB (WP_CKPT_ASYNC): finish + detach every still-outstanding async
    // checkpoint capture before the pinned pool (ckpt_pinned_tgt/dft) and the
    // backends below go away -- see ckpt_async_teardown()'s comment for the
    // segfault this fixes (tools/server frees this context before destroying
    // the server_slot objects whose checkpoints can still hold a handle).
    ckpt_async_teardown();

    // MAD-LAB (pinned-host nextn staging): free any cached nextn_stage_event[]
    // handles before the pinned buffers/device go away below. No-op for every
    // context that never enabled pinned staging.
    for (int slot = 0; slot < 2; slot++) {
        if (nextn_stage_event[slot] != nullptr) {
            ggml_backend_event_free(nextn_stage_event[slot]);
        }
    }
    if (nextn_stage_dev_buf != nullptr) {
        ggml_backend_buffer_free(nextn_stage_dev_buf);
        nextn_stage_dev_buf = nullptr;
    }
    if (nextn_stage_dev_ctx != nullptr) {
        ggml_free(nextn_stage_dev_ctx);
        nextn_stage_dev_ctx = nullptr;
    }

    // MAD-LAB (WP_LAYER_INP_NARROW_SYNC): free any per-layer events created
    // by extract_layer_inputs(). No-op unless the env var was set.
    for (ggml_backend_event_t ev : embd_layer_inp_event) {
        if (ev != nullptr) {
            ggml_backend_event_free(ev);
        }
    }

    // Close the tensor-parallel world cleanly: without this the follower's next recv sees a socket
    // error and exits 1, which looks like a fault in the logs when it was an ordinary shutdown.
    if (g_llama_tp_leader == this) {
        tp_mirror_ctrl(PIPE_TP_CTRL_SHUTDOWN, 0, 0, 0, 0, 0);
        g_llama_tp_leader = nullptr;
    }

    // when training, ggml_opt allocates extra buffers through the scheduler, so the sizes no longer match the expectation
    if (!model.no_alloc() && !opt_ctx) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);
}

void llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func = __func__;
    auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
        if (!enabled) {
            return;
        }

        const uint32_t n_tokens_probe = probe.n_tokens_per_seq*n_seqs;

        auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
        }

        bool device_mismatch = false;
        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            ggml_backend_dev_t device_layer = model.dev_layer(node.il);

            if (device_fused != device_layer) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        func, node.il,
                        device_layer ? ggml_backend_dev_name(device_layer) : "none",
                        probe.name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                device_mismatch = true;
                break;
            }
        }

        if (device_mismatch) {
            // C4: under the WP two-GPU resident-dense router, a disabled FA
            // means the non-FA path will try to allocate the full ~40 GB KQ
            // matrix on a GPU and OOM / fault. Refuse loudly instead of
            // silently falling through. See the attention-island design:
            // layer-home + KV + FA must co-locate on the resident device.
            //
            // NOTE(fork): the 2026-07-31 upstream sync folded the per-op auto
            // resolution into this generic lambda, so the guard is scoped to
            // the flash-attention probe here to keep its original semantics.
            if (probe.op == LLM_FUSED_OP_FLASH_ATTN && model.wp_pager != nullptr && model.n_devices() > 1) {
                throw std::runtime_error(
                    "weight-paging cross-device: Flash Attention resolved to DISABLED "
                    "(FA node device != layer/KV device). The non-FA attention path "
                    "would OOM a full attention matrix. Ensure the resident device "
                    "hosts attention+KV+FA (home-device inversion / --weight-paging-resident-device).");
            }

            if (probe.op == LLM_FUSED_OP_FLASH_ATTN && !cparams.auto_fa) {
                LLAMA_LOG_WARN("%s: flash attention was requested explicitly (-fa on) but is not supported on this device layout\n", func);
            }

            enabled = false;
            LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", func, probe.name);
        } else {
            enabled = true;
            LLAMA_LOG_INFO("%s: %s enabled\n", func, probe.name);
        }
    };

    // explicit -fa on is probed too, so a FA node on the wrong device is caught before the kernel runs
    if (cparams.auto_fa || cparams.flash_attn) {
        resolve(llm_fused_op_flash_attn_probe, cparams.flash_attn);
    }
    cparams.auto_fa = false;

    // the fallback attends to the whole unified cache with a dense mask
    if (cparams.auto_fkvr) {
        cparams.fused_kv_rows = cparams.flash_attn;
        resolve(llm_fused_op_flash_attn_kv_rows_probe, cparams.fused_kv_rows);
        cparams.auto_fkvr = false;
    }

    // D2: the fork keeps the non-fused LID fallback, so the fused LID op is probed
    if (cparams.auto_flid) {
        LLAMA_LOG_INFO("%s: resolving fused Lightning Indexer support:\n", func);
        resolve(llm_fused_op_lid_probe, cparams.fused_lid);
        cparams.auto_flid = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        resolve(llm_fused_op_dsv4_hc_pre_probe,  cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }

    if (cparams.auto_ftkm) {
        LLAMA_LOG_INFO("%s: resolving fused top-k mask support:\n", func);
        resolve(llm_fused_op_top_k_mask_probe, cparams.fused_top_k_mask);
        cparams.auto_ftkm = false;
    }
}

static int llama_graph_n_input_tensors(ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> users;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            users[node].push_back(node);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * src = node->src[j];
            if (!src) {
                break;
            }
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                users[src].push_back(node);
            }
        }
    }

    for (const auto & [tensor, nodes] : users) {
        GGML_ASSERT(tensor->op == GGML_OP_NONE);
        for (const ggml_tensor * node : nodes) {
            LLAMA_LOG_DEBUG("%s: input tensor '%32s' [%s, ne = { %5" PRId64 ", %5" PRId64 ", %5" PRId64 ", %5" PRId64 " }] is used by node '%s' (%s)\n",
                    __func__, tensor->name, ggml_type_name(tensor->type),
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    node->name, ggml_op_name(node->op));
        }
    }

    return (int) users.size();
}

void llama_context::sched_new(const sched_params & params) {
    // reusing the scheduler avoids reallocating its buffers (incl. the compute buffers)
    if (sched && params.can_reuse(sched_params_cur)) {
        LLAMA_LOG_DEBUG("%s: reusing scheduler: max_nodes = %zu (current max_nodes = %zu)\n",
                __func__, params.max_nodes, sched_params_cur.max_nodes);
        return;
    }

    sched.reset(ggml_backend_sched_new(
            backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload));

    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this);

    sched_params_cur = params;
}

void llama_context::sched_reserve() {
    if (!sched_need_reserve) {
        return;
    }

    sched_need_reserve = false;

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    synchronize();
    sched_overlap.reset();
    gf_res_overlap.reset();
    sched_tp_extra.clear();
    gf_res_tp_extra.clear();

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs = cparams.n_seq_max;
    // Always reserve for the full n_ubatch -- see the note on sched_overlap in
    // llama-context.h. The overlap path runs sub-batches of n_ubatch/split, so
    // this is a strict upper bound for both configurations.
    const uint32_t n_tokens_ubatch = std::min(cparams.n_ctx, cparams.n_ubatch);
    const uint32_t n_tokens = draft_graph_n_tokens(cparams, n_tokens_ubatch);

    const size_t max_nodes = this->graph_max_nodes();

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    gf_res_prev.reset(new llm_graph_result(max_nodes));
    gf_res_reserve.reset(new llm_graph_result(max_nodes));
    // WP_GRAPH_RESULT_SLOTS: slot 0 aliases gf_res_prev; a re-reserve must not leave it
    // pointing at the result just freed (wp_reset_graph_results would reset() it).
    if (!gf_slots.empty()) {
        gf_slots[0].res = gf_res_prev.get();
    }

    // The rolling meta-overlap loop needs the scheduler's rotating input copies
    // (parallel=true, GGML_SCHED_MAX_COPIES device-side copies + completion
    // events): with a single copy every slot boundary had to
    // ggml_backend_synchronize() the meta backend -- draining BOTH devices --
    // before the next sub-batch's inputs could be written (TPPHASE prepare_meta
    // 1.2 s per slot 0 boundary at 8k, then ~30 ms of host work with an empty
    // GPU). Meta events are composite over the simple devices.
    sched_rolling_parallel = false;
    for (ggml_backend_t b : backend_ptrs) {
        if (ggml_backend_is_meta(b) && ggml_backend_meta_overlap_enabled(b)) {
            sched_rolling_parallel = true;
        }
    }
    if (sched_rolling_parallel && getenv("WP_SCHED_ROLLING_SERIAL") != nullptr) {
        sched_rolling_parallel = false; // A/B: the old single-copy scheduler
    }
    // Shard TP rolling (LLAMA_TP_ROLLING): the same need for rotating input copies, with the two
    // sub-batches' inputs living in different scheds while A's segments are still in flight.
    if (tp_rolling_enabled() && model.hparams.tp_world > 1) {
        sched_rolling_parallel = true;
    }

    sched_new({
        /*.max_nodes  =*/ max_nodes,
        /*.parallel   =*/ cparams.pipeline_parallel || sched_rolling_parallel,
        /*.op_offload =*/ cparams.op_offload,
    });

    // RDNA4_INKLING_FAST: the ggml graph never runs (decode() hands the batch to the engine), skip the reserve
    if (inkling_fast) {
        LLAMA_LOG_INFO("%s: RDNA4_INKLING_FAST: ggml graph reserve skipped\n", __func__);
        return;
    }

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);
    if (is_draft_ctx(cparams)) {
        LLAMA_LOG_INFO("%s: draft graph reserve n_tokens=%u n_outputs=%u (n_ubatch=%u n_outputs_max=%u)\n",
                       __func__, n_tokens, draft_graph_n_outputs(cparams, n_tokens),
                       (unsigned) cparams.n_ubatch, (unsigned) cparams.n_outputs_max);
    }

    resolve_fused_ops(mctx.get(), n_seqs);

    // reserve worst-case graph
    int n_splits_pp        = -1;
    int n_nodes_pp         = -1;
    int n_inputs_pp        = -1;
    int n_input_tensors_pp = -1;

    int n_splits_tg        = -1;
    int n_nodes_tg         = -1;
    int n_inputs_tg        = -1;
    int n_input_tensors_tg = -1;

    // DSpark/MTP token-path graphs include a full-vocab lm_head. Prefill uses
    // the embd-inject path (logits off). Reserving n_outputs == n_ubatch here
    // materializes 129280 * n_ubatch * 4 bytes of dead logits (~1 GiB at 2048)
    // AND a matching pinned host output arena that never shrinks. The 08-12
    // draft_graph_n_outputs cap only hit the draft ctx; the main spine still
    // reserved n_outputs == n_tokens and skipped get_rows. Same cap on main.
    // n_outputs_max stays n_batch so a live DSpark prefill can still grow.
    const uint32_t n_outputs_pp = reserve_graph_n_outputs(cparams, n_tokens);
    LLAMA_LOG_INFO("%s: reserve graph logit rows = %u (n_tokens=%u n_outputs_max=%u)\n",
                   __func__, n_outputs_pp, n_tokens, (unsigned) cparams.n_outputs_max);

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(),
                model.no_alloc(), model.no_alloc() ? backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                sched_new({
                    /*.max_nodes  =*/ max_nodes,
                    /*.parallel   =*/ false,
                    /*.op_offload =*/ cparams.op_offload,
                });
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get());
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }

        n_splits_pp        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp         = ggml_graph_n_nodes(gf);
        n_inputs_pp        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_pp = this->n_input_tensors;

        graph_has_logits = get_gf_res_reserve()->get_logits() != nullptr;
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    if (cparams.training) {
        // no tg graph for training
        n_splits_tg = n_splits_pp;
        n_nodes_tg  = n_nodes_pp;
    } else {
        auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.no_alloc());
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }

        n_splits_tg        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg         = ggml_graph_n_nodes(gf);
        n_inputs_tg        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_tg = this->n_input_tensors;
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: the worst case graph is not always reached for `n_seqs > 1`
        //       need to implement a more robust mechanism that tries a few different inputs and analyzes the results
        ggml_cgraph * gf = nullptr;
        switch (model.arch) {
            case LLM_ARCH_KIMI_LINEAR:
            case LLM_ARCH_MINIMAX_01:
                // [TAG_RESERVE_DIAG_DECAY]
                // the `inp_diag_decay` tensor size scales with `n_seq_tokens^2` which
                // makes `n_seqs == 1` use more memory for the compute graph compared to `n_seqs > 1`
                gf = graph_reserve(n_tokens, 1,      n_outputs_pp, mctx.get(), model.no_alloc());
                break;
            default:
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.no_alloc());
        };

        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.no_alloc()) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }

    {
        const bool diff = n_nodes_pp != n_nodes_tg || n_splits_pp != n_splits_tg ||
                          n_inputs_pp != n_inputs_tg || n_input_tensors_pp != n_input_tensors_tg;

        const auto val = [diff](int v_pp, int v_tg) -> std::string {
            return diff ? format("%d / %d", v_pp, v_tg) : format("%d", v_pp);
        };

        LLAMA_LOG_INFO("%s: graph%s: nodes = %s, splits = %s, input objects = %s, input tensors = %s\n",
                __func__,
                diff ? format(" (pp bs=%d, tg bs=%d)", n_tokens, n_seqs).c_str() : "",
                val(n_nodes_pp, n_nodes_tg).c_str(),
                val(n_splits_pp, n_splits_tg).c_str(),
                val(n_inputs_pp, n_inputs_tg).c_str(),
                val(n_input_tensors_pp, n_input_tensors_tg).c_str());
    }

    // WP_GRAPH_RESULT_SLOTS: see llama_context::wp_graph_slot in llama-context.h.
    // Slot 0 ALIASES gf_res_prev (same llm_graph_result object, not a copy), so
    // every existing gf_res_prev call site keeps operating on slot 0 and the
    // N == 1 path allocates nothing extra and behaves byte-identically.
    {
        const size_t n_slots = wp_graph_result_slots();
        if (n_slots > 1) {
            gf_slots.clear();
            gf_slots_owned.clear();
            gf_slots_sched.clear();
            gf_slots.resize(n_slots);
            // slot 0 reuses this context's result AND scheduler (non-owning), so
            // it behaves exactly as the single-slot path does.
            gf_slots[0].res = gf_res_prev.get();
            gf_slots[0].sch = nullptr; // resolved to sched.get() at use, see below
            for (size_t i = 1; i < n_slots; ++i) {
                gf_slots_owned.emplace_back(new llm_graph_result(max_nodes));
                gf_slots[i].res = gf_slots_owned.back().get();
                // EACH SLOT NEEDS ITS OWN ALLOCATOR -- see wp_graph_slot in the
                // header for why sharing one is a memory-corruption bug. Not
                // graph_reserve()d: ggml_gallocr_reserve_n sizes it on first use
                // for the shapes this slot actually sees.
                gf_slots_sched.emplace_back(ggml_backend_sched_new(
                    backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
                    max_nodes, cparams.pipeline_parallel, cparams.op_offload));
                gf_slots[i].sch = gf_slots_sched.back().get();
            }
            LLAMA_LOG_INFO("%s: WP_GRAPH_RESULT_SLOTS = %zu graph-result slots "
                           "(slot 0 aliases gf_res_prev; %zu extra graph buffers)\n",
                           __func__, n_slots, n_slots - 1);
        }
    }

    const int64_t t_end_us = ggml_time_us();

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));
}

void llama_context::synchronize() {
    // RDNA4_INKLING_FAST: wait for the greedy ids of the last committed batch (not for a pipelined lookahead step)
    if (inkling_fast) {
        inkling_fast->sync();
    }
    if (!sched) {
        return;
    }

    ggml_backend_sched_synchronize(sched.get());
    if (sched_overlap) {
        ggml_backend_sched_synchronize(sched_overlap.get());
    }

    // WP_GRAPH_RESULT_SLOTS: extra slots run on their own schedulers, so a
    // compute launched on one of them is NOT drained by the line above.
    for (auto & slot_sched : gf_slots_sched) {
        if (slot_sched) {
            ggml_backend_sched_synchronize(slot_sched.get());
        }
    }

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        // reset the previous graph result to make sure that it won't be reused
        // TODO: change the mctx->apply() to return information if a graph reserve is needed
        //       reset the graph result only if the memory module did reset the scheduler
        // WP: must invalidate EVERY slot, not just slot 0 (see wp_reset_graph_results)
        wp_reset_graph_results();
        if (gf_res_overlap) {
            gf_res_overlap->reset();
        }
        if (sched_overlap) {
            ggml_backend_sched_reset(sched_overlap.get());
        }
        for (size_t k = 0; k < sched_tp_extra.size(); k++) {
            ggml_backend_sched_reset(sched_tp_extra[k].get());
            if (gf_res_tp_extra[k]) {
                gf_res_tp_extra[k]->reset();
            }
        }

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        // Worst-case reservation: full n_ubatch regardless of the overlap
        // state, same reasoning as sched_reserve().
        const uint32_t n_tokens = draft_graph_n_tokens(cparams, std::min(cparams.n_ctx, cparams.n_ubatch));

        const uint32_t n_outputs_max = reserve_graph_n_outputs(cparams, n_tokens);

        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    if (inkling_fast) {
        inkling_fast->materialize_logits();   // IKF_GPU_ARGMAX: rows held on device are copied now
    }
    wp_materialize_logits();
    output_reorder();

    return logits.data;
}

// MAD-LAB logits-on-head. Project already-output_norm'd hidden states through the
// LM head into this context's logits buffer.
//
// This exists because a dense-segment HEAD never builds the LM head: its band ends
// mid-model, so llama_model_qwen35::graph returns at the band check long before
// output_norm/output. The head still LOADS output.weight (the stage GGUF carries
// it and the MTP draft graph uses it live), so the weights are resident and
// correctly split -- only the graph node is missing. Rather than perturb the decode
// graph, we run a two-node graph on a DEDICATED scheduler:
//
//   logits[n_vocab, n_tokens] = output[n_embd, n_vocab] @ hidden[n_embd, n_tokens]
//
// A dedicated sched is deliberate: llama_context caches gf_res_prev and relies on
// ggml_backend_sched graph reuse across decodes. Borrowing the decode sched would
// force a reset between every decode and the projection, throwing away that reuse
// and re-running allocation twice per token.
//
// SPLIT-TENSOR NOTE: under -sm tensor, model.output is GGML_BACKEND_SPLIT_AXIS_1
// (split along n_vocab, the OUTPUT rows) and `inp` -- a leaf in a compute buffer --
// is GGML_OP_NONE => MIRRORED. ggml-backend-meta's handle_mul_mat maps
// (AXIS_1, MIRRORED) to an AXIS_0 result: every device computes a DISJOINT SLICE OF
// VOCAB ROWS over the full K=n_embd, and the gather is a concatenation. There is no
// cross-device reduction and therefore no summation-order change from the split
// itself. See the report for the residual per-device kernel-shape risk.
// MAD-LAB: `out`, when non-null, redirects the result away from this context's logits
// buffer into a caller buffer ([n_tokens][n_vocab] F32 row-major). The speculative
// services path needs that: it projects a DRAFT hidden state through the TARGET's head,
// and writing into the target's logits would clobber the verification state that the
// spec loop is about to read. With out == nullptr the behaviour is exactly as before.
bool llama_context::output_project(const float * hidden, int32_t n_tokens, float * out) {
    if (hidden == nullptr || n_tokens <= 0) {
        LLAMA_LOG_ERROR("%s: invalid arguments\n", __func__);
        return false;
    }
    if (model.output == nullptr) {
        LLAMA_LOG_ERROR("%s: model has no LM head (output.weight)\n", __func__);
        return false;
    }
    if (!loras->empty()) {
        // build_lora_mm would add adapter terms we do not replicate here; refuse
        // rather than silently produce logits that differ from the decode path.
        LLAMA_LOG_ERROR("%s: LoRA adapters are not supported on the head projection path\n", __func__);
        return false;
    }

    // Drain any pending output swaps BEFORE we write. The path this replaces went
    // through get_logits(), which calls output_reorder() and then CLEARS
    // output_swaps; skipping it would leave the swaps pending and a later
    // get_logits_ith() would permute the rows we are about to write. The reorder
    // itself operates on pre-projection buffer contents and is inconsequential --
    // draining the queue is the part that matters.
    //
    // Skipped entirely when writing to a caller buffer: this context's outputs are then
    // neither read nor written, so its pending state must be left exactly as it was.
    if (out == nullptr) {
        output_reorder();
    }

    const int64_t n_embd  = model.hparams.n_embd;
    const int64_t n_vocab = model.vocab.n_tokens();

    if (out == nullptr && (logits.data == nullptr || (size_t) n_tokens * n_vocab > logits.size)) {
        LLAMA_LOG_ERROR("%s: logits buffer holds %zu floats, need %" PRId64 "\n",
                __func__, logits.size, (int64_t) n_tokens * n_vocab);
        return false;
    }

    // these logits replace whatever a decode left (deferred or not)
    wp_lazy_logits.pending = false;
    wp_argmax_valid        = false;
    wp_topk_valid          = false;

    if (!sched_proj) {
        // input leaf + mul_mat (+ optional output_s scale); the meta backend may
        // expand each into per-device nodes, so leave generous headroom.
        sched_proj.reset(ggml_backend_sched_new(
            backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
            /*graph_size =*/ 64, /*parallel =*/ false, cparams.op_offload));
        if (!sched_proj) {
            LLAMA_LOG_ERROR("%s: failed to create the projection scheduler\n", __func__);
            return false;
        }
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead()*16 + ggml_graph_overhead_custom(64, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_proj { ggml_init(params) };
    if (!ctx_proj) {
        LLAMA_LOG_ERROR("%s: failed to create the projection ggml context\n", __func__);
        return false;
    }
    ggml_context * ctx0 = ctx_proj.get();

    ggml_tensor * inp = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_name(inp, "proj_inp_hidden");
    ggml_set_input(inp);

    // Mirror llm_graph_context::build_lora_mm exactly (minus LoRA, refused above):
    // the ml8 helper is a pure pass-through to ggml_mul_mat for non-ml8 weights and
    // registry misses, so this is byte-identical for a BF16 head and still correct
    // if the LM head is ever ml8-typed.
    ggml_tensor * cur = build_ml8_or_mul_mat(ctx0, model.ml8_reg, model.output, inp);
    if (model.output_s) {
        cur = ggml_mul(ctx0, cur, model.output_s);
    }
    ggml_set_name(cur, "proj_result_output");
    ggml_set_output(cur);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 64, false);
    ggml_build_forward_expand(gf, cur);

    ggml_backend_sched_reset(sched_proj.get());
    if (!ggml_backend_sched_alloc_graph(sched_proj.get(), gf)) {
        LLAMA_LOG_ERROR("%s: failed to allocate the projection graph\n", __func__);
        return false;
    }

    ggml_backend_tensor_set(inp, hidden, 0, (size_t) n_tokens * n_embd * sizeof(float));

    const ggml_status status = ggml_backend_sched_graph_compute(sched_proj.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: projection compute failed with status %d\n", __func__, (int) status);
        return false;
    }

    // cur is [n_vocab, n_tokens]; the logits buffer is row-major [n_tokens][n_vocab],
    // which is the same byte layout.
    ggml_backend_tensor_get(cur, out != nullptr ? out : logits.data, 0,
            (size_t) n_tokens * n_vocab * sizeof(float));

    return true;
}

// MAD-LAB speculative service: gather token_embd rows on the context that OWNS them.
//
// A sidecar DFlash/DSpark draft has no embedding table of its own and used to reach
// into model_other->tok_embd through ctx_other. Under -sm tensor that tensor is
// pre-allocated in this context's Meta buffer, which the draft's scheduler cannot own,
// so the draft asks us to do the lookup and hands the rows in on its next ubatch.
//
// Shares sched_proj with output_project(): both are tiny, synchronous, and reset the
// scheduler before building, so they can never be in flight at the same time.
bool llama_context::token_embed_gather(const llama_token * tokens, int32_t n_tokens, float * out) {
    if (tokens == nullptr || out == nullptr || n_tokens <= 0) {
        LLAMA_LOG_ERROR("%s: invalid arguments\n", __func__);
        return false;
    }
    if (model.tok_embd == nullptr) {
        LLAMA_LOG_ERROR("%s: model has no token embeddings (token_embd.weight)\n", __func__);
        return false;
    }

    const int64_t n_embd = model.hparams.n_embd;

    if (!sched_proj) {
        sched_proj.reset(ggml_backend_sched_new(
            backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
            /*graph_size =*/ 64, /*parallel =*/ false, cparams.op_offload));
        if (!sched_proj) {
            LLAMA_LOG_ERROR("%s: failed to create the projection scheduler\n", __func__);
            return false;
        }
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead()*16 + ggml_graph_overhead_custom(64, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_gather { ggml_init(params) };
    if (!ctx_gather) {
        LLAMA_LOG_ERROR("%s: failed to create the gather ggml context\n", __func__);
        return false;
    }
    ggml_context * ctx0 = ctx_gather.get();

    ggml_tensor * inp = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_name(inp, "gather_inp_tokens");
    ggml_set_input(inp);

    // get_rows dequantizes to F32 regardless of the table's storage type, so the BF16
    // target head/table is read, never rewritten -- storage stays untouched.
    ggml_tensor * cur = ggml_get_rows(ctx0, model.tok_embd, inp);
    ggml_set_name(cur, "gather_result_embd");
    ggml_set_output(cur);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 64, false);
    ggml_build_forward_expand(gf, cur);

    ggml_backend_sched_reset(sched_proj.get());
    if (!ggml_backend_sched_alloc_graph(sched_proj.get(), gf)) {
        LLAMA_LOG_ERROR("%s: failed to allocate the gather graph\n", __func__);
        return false;
    }

    ggml_backend_tensor_set(inp, tokens, 0, (size_t) n_tokens * sizeof(llama_token));

    const ggml_status status = ggml_backend_sched_graph_compute(sched_proj.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: gather compute failed with status %d\n", __func__, (int) status);
        return false;
    }

    ggml_backend_tensor_get(cur, out, 0, (size_t) n_tokens * n_embd * sizeof(float));

    return true;
}

// MAD-LAB speculative service: replay the DSpark Markov/confidence head standalone.
//
// Runs on the DRAFT context, whose model owns markov_w1/w2 and conf_proj. `base` is the
// LM-head projection computed on the TARGET context (output_project), because the head
// itself is not reachable from here. Everything the head actually chains over --
// get_rows(w1, prev) and the argmax feeding it -- uses this model's own weights, which
// is why one projection per draft step suffices rather than one per block position.
bool llama_context::dspark_markov_head(const float * base,
                                       const llama_token * tokens,
                                       const float * hidden,
                                       int32_t n_tokens,
                                       int32_t n_blocks,
                                       float * out_conf) {
    if (base == nullptr || tokens == nullptr || hidden == nullptr ||
            n_tokens <= 0 || n_blocks <= 0) {
        LLAMA_LOG_ERROR("%s: invalid arguments\n", __func__);
        return false;
    }
    if (model.dspark_markov_w1 == nullptr) {
        LLAMA_LOG_ERROR("%s: model has no DSpark Markov head\n", __func__);
        return false;
    }

    const int64_t n_embd  = model.hparams.n_embd;
    const int64_t n_vocab = model.vocab.n_tokens();

    // Land the result in this context's logits buffer, exactly where a local decode
    // would have put it, so common_sampler_sample(ctx_dft, idx) needs no changes.
    if (logits.data == nullptr || (size_t) n_tokens * n_vocab > logits.size) {
        LLAMA_LOG_ERROR("%s: logits buffer holds %zu floats, need %" PRId64 "\n",
                __func__, logits.size, (int64_t) n_tokens * n_vocab);
        return false;
    }

    wp_lazy_logits.pending = false;
    wp_argmax_valid        = false;
    wp_topk_valid          = false;

    output_reorder();

    // The head builds ~10 nodes per block position plus the trailing permutes; block_size
    // is single digits, so 512 is generous. The meta backend never sees this graph (the
    // draft context is single-device by construction), so no per-device expansion.
    static constexpr int k_graph_size = 512;

    if (!sched_proj) {
        sched_proj.reset(ggml_backend_sched_new(
            backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
            /*graph_size =*/ k_graph_size, /*parallel =*/ false, cparams.op_offload));
        if (!sched_proj) {
            LLAMA_LOG_ERROR("%s: failed to create the markov scheduler\n", __func__);
            return false;
        }
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead()*k_graph_size + ggml_graph_overhead_custom(k_graph_size, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_head { ggml_init(params) };
    if (!ctx_head) {
        LLAMA_LOG_ERROR("%s: failed to create the markov ggml context\n", __func__);
        return false;
    }
    ggml_context * ctx0 = ctx_head.get();

    ggml_tensor * inp_base = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_vocab, n_tokens);
    ggml_set_name(inp_base, "markov_inp_base");
    ggml_set_input(inp_base);

    ggml_tensor * inp_tok = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_name(inp_tok, "markov_inp_tokens");
    ggml_set_input(inp_tok);

    ggml_tensor * inp_hid = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_name(inp_hid, "markov_inp_hidden");
    ggml_set_input(inp_hid);

    ggml_tensor * out  = nullptr;
    ggml_tensor * conf = nullptr;

    if (!llama_dspark_build_markov_graph(ctx0, model, inp_tok, inp_base, inp_hid,
                n_blocks, &out, &conf)) {
        // The head declines this shape (more drafts per block than it was trained for).
        // Mirror the in-graph behaviour: leave the projected logits unbiased. Confidence
        // is unknown, so report 1.0 and let the caller's own conf_min gate be a no-op
        // rather than silently truncating the block on a fabricated low score.
        std::memcpy(logits.data, base, (size_t) n_tokens * n_vocab * sizeof(float));
        if (out_conf) {
            std::fill_n(out_conf, n_tokens, 1.0f);
        }
        return true;
    }

    ggml_set_output(out);
    ggml_set_output(conf);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, k_graph_size, false);
    ggml_build_forward_expand(gf, out);
    ggml_build_forward_expand(gf, conf);

    ggml_backend_sched_reset(sched_proj.get());
    if (!ggml_backend_sched_alloc_graph(sched_proj.get(), gf)) {
        LLAMA_LOG_ERROR("%s: failed to allocate the markov graph\n", __func__);
        return false;
    }

    ggml_backend_tensor_set(inp_base, base,   0, (size_t) n_tokens * n_vocab * sizeof(float));
    ggml_backend_tensor_set(inp_tok,  tokens, 0, (size_t) n_tokens * sizeof(llama_token));
    ggml_backend_tensor_set(inp_hid,  hidden, 0, (size_t) n_tokens * n_embd * sizeof(float));

    const ggml_status status = ggml_backend_sched_graph_compute(sched_proj.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: markov compute failed with status %d\n", __func__, (int) status);
        return false;
    }

    // out is [n_vocab, n_tokens]; the logits buffer is row-major [n_tokens][n_vocab],
    // which is the same byte layout.
    ggml_backend_tensor_get(out, logits.data, 0, (size_t) n_tokens * n_vocab * sizeof(float));
    if (out_conf) {
        ggml_backend_tensor_get(conf, out_conf, 0, (size_t) n_tokens * sizeof(float));
    }

    return true;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

void llama_context::wp_flush_lazy_logits() {
    if (!wp_lazy_logits.pending) {
        return;
    }
    wp_lazy_logits.pending = false;
    const int64_t n_vocab = model.vocab.n_tokens();
    ggml_backend_tensor_get_async(wp_lazy_logits.backend, wp_lazy_logits.t, logits.data + wp_lazy_logits.dst_row*n_vocab, 0,
            wp_lazy_logits.n_copy*n_vocab*sizeof(float));
}

// WP_TP_ARGMAX=1 opts in to the per-shard argmax path below (default off: full logits readback + CPU argmax)
static bool wp_tp_argmax_enabled() {
    static const bool on = [] {
        const char * e = getenv("WP_TP_ARGMAX");
        return e != nullptr && atoi(e) == 1;
    }();
    return on;
}

// WP_TP_ARGMAX_DEBUG=1 (with WP_TP_ARGMAX=1): one-time per-device log of the shard argmax read, plus a CPU
// argmax of the gathered logits row 0 for comparison
static bool wp_tp_argmax_debug_enabled() {
    static const bool on = [] {
        const char * e = getenv("WP_TP_ARGMAX_DEBUG");
        return e != nullptr && atoi(e) == 1;
    }();
    return on;
}

// LLAMA_GPU_ARGMAX under tensor split. The logits row is split along the vocab across the local devices, and
// ggml_argmax cannot run on that split inside the meta graph. So each device argmaxes its own vocab shard (a
// small graph on that device's simple backend), and the host reads per device the shard-local index and the
// shard value at that index (4 bytes each per row), then keeps the global first max (ties -> lower index, as
// ggml_argmax does). Shards are concatenated in device order along ne0, so shard j starts at the sum of the
// widths of shards 0..j-1. Returns false, with wp_argmax untouched, when a shard is not local or not materialized.
bool llama_context::wp_tp_argmax_read(ggml_tensor * t_logits, ggml_backend_t backend_res, int64_t n_copy, int64_t dst_row) {
    const size_t n_dev = ggml_backend_meta_n_local(backend_res);
    if (n_dev == 0 || ggml_backend_meta_n_world(backend_res) != n_dev) {
        return false; // a remote rank's shard cannot be read from this process
    }

    std::vector<ggml_tensor *> shards(n_dev, nullptr);
    for (size_t j = 0; j < n_dev; ++j) {
        ggml_tensor * s = ggml_backend_meta_get_simple_tensor(t_logits, j);
        if (s == nullptr || s->type != GGML_TYPE_F32 || s->ne[1] < n_copy || s->ne[0] > INT32_MAX) {
            return false;
        }
        shards[j] = s;
    }
    if (wp_tp_shards.size() != n_dev) {
        wp_tp_shards.resize(n_dev);
    }

    std::vector<float>   best_val(n_copy, 0.0f);
    std::vector<int64_t> best_idx(n_copy, -1);
    std::vector<int32_t> loc(n_copy);

    // the meta graph that produced t_logits runs on every device's stream (with pipelined steps), and
    // ggml_backend_graph_compute() on one simple backend only drains that device. Drain all of them before
    // any shard graph or tensor_get reads the logits, or the read races the producer and sees zeros.
    ggml_backend_synchronize(backend_res);

    const bool dbg = wp_tp_argmax_debug_enabled();
    static bool dbg_done = false;
    const bool dbg_now = dbg && !dbg_done;
    std::vector<int64_t> dbg_li(n_dev, -1);
    std::vector<float>   dbg_v(n_dev, 0.0f);

    int64_t offset = 0;
    for (size_t j = 0; j < n_dev; ++j) {
        ggml_tensor * s = shards[j];
        const int64_t w = s->ne[0];
        if (w == 0) {
            continue; // an empty chunk contributes no vocab entries
        }

        wp_tp_shard & d = wp_tp_shards[j];
        d.backend = ggml_backend_meta_simple_backend(backend_res, j);
        if (d.in != s || d.in_data != s->data || d.in_ne1 != s->ne[1] || d.n_tok != n_copy || d.gf == nullptr) {
            ggml_init_params ip = {
                /*.mem_size   =*/ ggml_tensor_overhead()*2 + ggml_graph_overhead() + 1024,
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            d.ctx.reset(ggml_init(ip));
            if (!d.ctx) {
                return false;
            }
            d.out = ggml_argmax(d.ctx.get(), s);
            ggml_set_output(d.out);
            d.gf = ggml_new_graph(d.ctx.get());
            // add only the argmax node: ggml_build_forward_expand would walk the shard's src chain, and
            // simple tensors keep src links into the whole meta graph (ggml-backend-meta.cpp ~2307), so it
            // would overflow the default 2048-node graph (GGML_ASSERT n_nodes < size in ggml.c visit_parents)
            ggml_graph_add_node(d.gf, d.out);
            // ggml_graph_add_node does NOT set GGML_TENSOR_FLAG_COMPUTE (only ggml_build_forward_expand does).
            // The CUDA compute loops (ggml-cuda.cu ~10539 and ~11851) skip every node without that flag, so the
            // argmax never ran and the read returned the zero-initialised buffer (local_idx=0 on every device).
            d.out->flags |= GGML_TENSOR_FLAG_COMPUTE;
            d.buf.reset(ggml_backend_alloc_ctx_tensors(d.ctx.get(), d.backend));
            if (!d.buf) {
                d.gf = nullptr;
                return false;
            }
            d.in      = s;
            d.in_data = s->data;
            d.in_ne1  = s->ne[1];
            d.n_tok   = n_copy;
        }

        const ggml_status gst = ggml_backend_graph_compute(d.backend, d.gf);
        if (gst != GGML_STATUS_SUCCESS) {
            if (dbg_now) {
                LLAMA_LOG_WARN("WP_TP_ARGMAX_DEBUG dev=%zu graph_compute failed status=%d\n", j, (int) gst);
            }
            return false;
        }
        ggml_backend_tensor_get(d.out, loc.data(), 0, n_copy*sizeof(int32_t));

        for (int64_t r = 0; r < n_copy; ++r) {
            const int64_t li = loc[r];
            if (li < 0 || li >= w) {
                return false;
            }
            float v = 0.0f;
            ggml_backend_tensor_get(s, &v, (size_t) r*s->nb[1] + (size_t) li*s->nb[0], sizeof(float));
            const int64_t gi = offset + li;
            if (dbg_now && r == 0) {
                dbg_li[j] = li;
                dbg_v[j]  = v;
                LLAMA_LOG_WARN("WP_TP_ARGMAX_DEBUG dev=%zu shard ne0=%lld ne1=%lld nb0=%zu nb1=%zu offset=%lld "
                        "local_idx=%lld local_max=%g global_idx=%lld graph_status=%d out_buf=%p out_data=%p out_flags=0x%x\n",
                        j, (long long) w, (long long) s->ne[1],
                        s->nb[0], s->nb[1], (long long) offset, (long long) li, v, (long long) gi, (int) gst,
                        (const void *) d.out->buffer, (const void *) d.out->data, (unsigned) d.out->flags);
            }
            if (best_idx[r] < 0 || v > best_val[r] || (v == best_val[r] && gi < best_idx[r])) {
                best_val[r] = v;
                best_idx[r] = gi;
            }
        }
        offset += w;
    }

    if (dbg_now) {
        dbg_done = true;
        const int64_t n_vocab_t = t_logits->ne[0];
        std::vector<float> ref((size_t) n_vocab_t, 0.0f);
        ggml_backend_tensor_get_async(backend_res, t_logits, ref.data(), 0, ref.size()*sizeof(float));
        ggml_backend_synchronize(backend_res);
        int64_t cpu_idx = 0;
        for (int64_t k = 1; k < n_vocab_t; ++k) {
            if (ref[k] > ref[cpu_idx]) {
                cpu_idx = k;
            }
        }
        LLAMA_LOG_WARN("WP_TP_ARGMAX_DEBUG row0 logits ne0=%lld ne1=%lld total_shard_width=%lld tp_global_idx=%lld "
                "cpu_argmax_idx=%lld cpu_max=%g cpu_at_tp_idx=%g\n",
                (long long) n_vocab_t, (long long) t_logits->ne[1], (long long) offset, (long long) best_idx[0],
                (long long) cpu_idx, ref[cpu_idx],
                best_idx[0] >= 0 && best_idx[0] < n_vocab_t ? ref[best_idx[0]] : NAN);
    }

    if ((int64_t) wp_argmax.size() < dst_row + n_copy) {
        wp_argmax.resize(dst_row + n_copy);
    }
    for (int64_t r = 0; r < n_copy; ++r) {
        wp_argmax[dst_row + r] = (int32_t) best_idx[r];
    }
    wp_argmax_valid = true;
    return true;
}

void llama_context::wp_materialize_logits() {
    if (!wp_lazy_logits.pending) {
        return;
    }
    ggml_backend_t backend = wp_lazy_logits.backend;
    wp_flush_lazy_logits();
    ggml_backend_synchronize(backend);
}

// DSPARK_PROXY_CONF: softmax probability of output i's argmax id, or -1 when the graph did not produce it
float llama_context::get_dspark_conf_ith(int32_t i) {
    if (!wp_argmax_valid || !wp_dspark_conf_valid) {
        return -1.0f;
    }
    output_reorder();
    try {
        const int64_t j = output_resolve_row(i);
        const int64_t n_vocab = model.vocab.n_tokens();
        const int64_t n_logit_rows = n_vocab > 0 ? (int64_t) (logits.size / (size_t) n_vocab) : 0;
        const int64_t first_logit = std::max<int64_t>(0, (int64_t) n_outputs - n_logit_rows);
        const int64_t r = j - first_logit;
        if (r < 0 || r >= (int64_t) wp_dspark_conf.size()) {
            return -1.0f;
        }
        return wp_dspark_conf[r];
    } catch (const std::exception &) {
        return -1.0f;
    }
}

bool llama_context::get_gumbel_rows(const int32_t * idx, int32_t n, const float * inv_temp, const uint64_t * keys,
                                    const llama_token * ban, int32_t n_ban, llama_token * out) {
    if (!inkling_fast || !inkling_fast->gpu_argmax()) {
        return false;
    }
    try {
        output_reorder();
        std::vector<int64_t> rows(n);
        for (int32_t k = 0; k < n; ++k) {
            rows[k] = output_resolve_row(idx[k]);
        }
        std::vector<int32_t> ids(n);
        if (!inkling_fast->gumbel_rows(rows.data(), n, inv_temp, keys, ban, n_ban, ids.data())) {
            return false;
        }
        for (int32_t k = 0; k < n; ++k) {
            out[k] = (llama_token) ids[k];
        }
        return true;
    } catch (const std::exception &) {
        return false;
    }
}

bool llama_context::get_reject_rows(const int32_t * idx, int32_t n, const float * inv_temp, const uint64_t * keys,
                                    const llama_token * excl, const llama_token * ban, int32_t n_ban, float * out) {
    if (!inkling_fast || !inkling_fast->gpu_argmax()) {
        return false;
    }
    try {
        output_reorder();
        std::vector<int64_t> rows(n);
        for (int32_t k = 0; k < n; ++k) {
            rows[k] = output_resolve_row(idx[k]);
        }
        return inkling_fast->reject_rows(rows.data(), n, inv_temp, keys, excl, ban, n_ban, out);
    } catch (const std::exception &) {
        return false;
    }
}

llama_token llama_context::get_argmax_ith(int32_t i) {
    // RDNA4_INKLING_FAST (IKF_GPU_ARGMAX): the engine's greedy id of this output row. NULL (not produced) sends the caller
    // to the logits, which the engine copies on request.
    if (inkling_fast && inkling_fast->gpu_argmax()) {
        try {
            output_reorder();
            const int64_t j = output_resolve_row(i);
            int32_t id = 0;
            if (inkling_fast->argmax_row(j, &id)) {
                return (llama_token) id;
            }
        } catch (const std::exception &) {
        }
        return LLAMA_TOKEN_NULL;
    }
    if (!wp_argmax_valid) {
        return LLAMA_TOKEN_NULL;
    }
    output_reorder();
    try {
        const int64_t j = output_resolve_row(i);
        const int64_t n_vocab = model.vocab.n_tokens();
        const int64_t n_logit_rows = n_vocab > 0 ? (int64_t) (logits.size / (size_t) n_vocab) : 0;
        const int64_t first_logit = std::max<int64_t>(0, (int64_t) n_outputs - n_logit_rows);
        const int64_t r = j - first_logit;
        if (r < 0 || r >= (int64_t) wp_argmax.size()) {
            return LLAMA_TOKEN_NULL;
        }
        return wp_argmax[r];
    } catch (const std::exception &) {
        return LLAMA_TOKEN_NULL;
    }
}

// returns Kc when the top-Kc candidates of output i are available (writes min(n, Kc) entries when ids and vals are
// non-null), 0 otherwise. Does not materialize the deferred full logits row.
int32_t llama_context::get_topk_ith(int32_t i, llama_token * ids, float * vals, int32_t n) {
    if (!wp_topk_valid || wp_topk_kc <= 0) {
        return 0;
    }
    output_reorder();
    try {
        const int64_t kc = wp_topk_kc;
        const int64_t j = output_resolve_row(i);
        const int64_t n_vocab = model.vocab.n_tokens();
        const int64_t n_logit_rows = n_vocab > 0 ? (int64_t) (logits.size / (size_t) n_vocab) : 0;
        const int64_t first_logit = std::max<int64_t>(0, (int64_t) n_outputs - n_logit_rows);
        const int64_t r = j - first_logit;
        if (r < 0 || (r + 1)*kc > (int64_t) wp_topk_ids.size()) {
            return 0;
        }
        if (ids != nullptr && vals != nullptr) {
            const int64_t m = std::min<int64_t>(n, kc);
            for (int64_t k = 0; k < m; ++k) {
                ids[k]  = wp_topk_ids [r*kc + k];
                vals[k] = wp_topk_vals[r*kc + k];
            }
        }
        return (int32_t) kc;
    } catch (const std::exception &) {
        return 0;
    }
}

float * llama_context::get_logits_ith(int32_t i) {
    if (inkling_fast) {
        inkling_fast->materialize_logits();   // IKF_GPU_ARGMAX: rows held on device are copied now
    }
    wp_materialize_logits();
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        const int64_t n_vocab = model.vocab.n_tokens();
        const int64_t n_logit_rows = n_vocab > 0 ? (int64_t) (logits.size / (size_t) n_vocab) : 0;
        const int64_t first_logit = std::max<int64_t>(0, (int64_t) n_outputs - n_logit_rows);
        if (j < first_logit) {
            throw std::runtime_error("no logits for embedding-only output row");
        }
        return logits.data + (j - first_logit)*n_vocab;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        GGML_ASSERT(n_embd_nextn > 0);
        const uint32_t n_embd = n_embd_nextn;

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

void llama_context::nextn_stage_enable() {
    // MAD-LAB: idempotent -- callers (common/speculative.cpp's draft-mtp
    // ctor) may call this more than once; only the first call matters.
    if (nextn_stage_enabled) {
        return;
    }
    nextn_stage_enabled = true;

    // MAD-LAB (pinned-host handoff, draft-handoff-device-0912.txt):
    // WP_MTP_HANDOFF=host keeps the pre-existing pageable nextn_stage[]
    // vectors + full ctx->synchronize() read (byte-for-byte the original,
    // pre-this-feature behavior) for A/B; anything else, including unset,
    // defaults to pinned-host staging. The actual pinned buffers are
    // allocated lazily in nextn_stage_pinned_ensure() on the first
    // extraction write, once n_embd (the nextn width) and t_h_nextn's
    // backend are known -- a pinned-allocation failure (or, in principle, a
    // non-CUDA/HIP backend with no host buffer type) falls back to the
    // plain vectors transparently for the rest of this context's lifetime.
    const char * handoff_env = getenv("WP_MTP_HANDOFF");
    nextn_stage_pinned_enabled = !(handoff_env != nullptr && strcmp(handoff_env, "host") == 0);

    if (wp_spec_prefill_stats_enabled()) {
        LLAMA_LOG_INFO("%s: nextn staging enabled on ctx=%p (handoff=%s)\n",
                __func__, (void *) this, nextn_stage_pinned_enabled ? "pinned" : "host");
    }
}

bool llama_context::nextn_stage_device_ensure(ggml_backend_t backend0, uint32_t n_embd) {
    if (nextn_stage_dev_failed) {
        return false;
    }
    if (nextn_stage_dev[0] != nullptr) {
        return nextn_stage_dev[0]->ne[0] == (int64_t) n_embd;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend0);
    if (dev == nullptr || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
        nextn_stage_dev_failed = true;
        return false;
    }
    ggml_init_params ip = { 2 * ggml_tensor_overhead(), nullptr, true };
    nextn_stage_dev_ctx = ggml_init(ip);
    for (int slot = 0; slot < 2; ++slot) {
        nextn_stage_dev[slot] = ggml_new_tensor_2d(nextn_stage_dev_ctx, GGML_TYPE_F32, n_embd, std::max<int64_t>(cparams.n_batch, 1));
        ggml_format_name(nextn_stage_dev[slot], "nextn_stage_dev%d", slot);
    }
    nextn_stage_dev_buf = ggml_backend_alloc_ctx_tensors_from_buft(nextn_stage_dev_ctx, ggml_backend_get_default_buffer_type(backend0));
    if (nextn_stage_dev_buf == nullptr) {
        LLAMA_LOG_WARN("%s: VRAM nextn stage allocation failed -- staging through the host\n", __func__);
        ggml_free(nextn_stage_dev_ctx);
        nextn_stage_dev_ctx = nullptr;
        nextn_stage_dev[0] = nextn_stage_dev[1] = nullptr;
        nextn_stage_dev_failed = true;
        return false;
    }
    LLAMA_LOG_INFO("%s: nextn rows handed to the draft in VRAM (%.1f MiB)\n", __func__,
                   ggml_backend_buffer_get_size(nextn_stage_dev_buf) / (1024.0 * 1024.0));
    return true;
}

ggml_tensor * llama_context::get_nextn_stage_device(int slot) const {
    if (slot < 0 || slot > 1 || !nextn_stage_dev_valid[slot]) {
        return nullptr;
    }
    return nextn_stage_dev[slot];
}

// Device whose host (pinned) buffer type the NextN/draft staging and checkpoint pools use: the device running
// the last (NextN / final) layer, else the first GPU backend, else the first backend.
static ggml_backend_dev_t wp_nextn_host_device(const llama_model & model, const std::vector<ggml_backend_ptr> & backends) {
    const int n_layer = (int) model.hparams.n_layer();
    if (n_layer > 0) {
        ggml_backend_dev_t d = nullptr;
        try { d = model.dev_layer(n_layer - 1); } catch (...) { d = nullptr; }
        if (d != nullptr && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            return d;
        }
    }
    for (const auto & b : backends) {
        ggml_backend_dev_t d = ggml_backend_get_device(b.get());
        if (d != nullptr && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            return d;
        }
    }
    return backends.empty() ? nullptr : ggml_backend_get_device(backends[0].get());
}

bool llama_context::nextn_stage_pinned_ensure(ggml_backend_t backend0, uint32_t n_embd) {
    if (nextn_stage_pinned_buf[0] && nextn_stage_pinned_buf[1]) {
        return true; // already allocated (allocated-once, not grow-only in practice --
                      // see the header comment: n_batch is the worst case a prompt
                      // chunk can be, so a second, wider need should not occur).
    }

    const uint32_t cap = (uint32_t) std::max<int64_t>(cparams.n_batch, 1);
    const size_t   nbytes = (size_t) cap * n_embd * sizeof(float);

    ggml_backend_dev_t device0 = ggml_backend_get_device(backend0);
    ggml_backend_dev_t host_dev = wp_nextn_host_device(model, backends);
    ggml_backend_buffer_type_t host_buft = host_dev != nullptr ? ggml_backend_dev_host_buffer_type(host_dev) : nullptr;
    if (host_buft == nullptr) {
        LLAMA_LOG_WARN("%s: device %s has no pinned host buffer type -- falling back to the "
                        "pageable host handoff for this context\n",
                        __func__, ggml_backend_dev_name(device0));
        nextn_stage_pinned_enabled = false;
        return false;
    }

    for (int slot = 0; slot < 2; slot++) {
        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(host_buft, nbytes);
        if (!buf) {
            LLAMA_LOG_WARN("%s: failed to allocate a %.1f MiB pinned host nextn stage buffer "
                            "(slot %d, %u x %u F32) -- falling back to the pageable host handoff "
                            "for this context\n",
                            __func__, nbytes / (1024.0 * 1024.0), slot, cap, n_embd);
            nextn_stage_pinned_buf[0].reset();
            nextn_stage_pinned_buf[1].reset();
            nextn_stage_pinned_enabled = false;
            return false;
        }
        nextn_stage_pinned_buf[slot].reset(buf);
        nextn_stage_pinned_data[slot] = (float *) ggml_backend_buffer_get_base(buf);

        if (nextn_stage_event[slot] == nullptr) {
            nextn_stage_event[slot] = ggml_backend_event_new(device0);
            if (nextn_stage_event[slot] == nullptr) {
                // No event support on this device -- resolve_pending()'s
                // ggml_backend_event_synchronize() would be a no-op, silently
                // NOT waiting for the copy. Unsafe to proceed with the pinned
                // path in that case (the whole point is the event-scoped
                // wait); fall back to pageable+full-sync instead of shipping
                // a race.
                LLAMA_LOG_WARN("%s: device %s has a pinned host buffer type but no event support "
                                "-- falling back to the pageable host handoff for this context\n",
                                __func__, ggml_backend_dev_name(device0));
                nextn_stage_pinned_buf[0].reset();
                nextn_stage_pinned_buf[1].reset();
                nextn_stage_pinned_enabled = false;
                return false;
            }
        }
    }

    nextn_stage_pinned_cap = cap;
    return true;
}

const float * llama_context::get_embeddings_nextn_staged_at(int slot, uint32_t * n_tokens_out) {
    // MAD-LAB: see nextn_stage_enable()/nextn_stage_index() in
    // llama-context.h and draft-sync-cost-0912.txt. Reads an EXPLICIT slot
    // (the caller must have recorded nextn_stage_index() right after the
    // decode() call it wants) rather than guessing "the other slot from
    // whatever's current" -- that guess is only correct when exactly one
    // more decode() call has happened since, which is false when resolving
    // at a flush point with no further decode() in between (a prompt that
    // fits in one chunk, or the last pending chunk of any prompt).
    //
    // MAD-LAB (pinned-host handoff, draft-handoff-device-0912.txt): when
    // pinned staging is active, the wait below is ggml_backend_event_
    // synchronize() on the event recorded right after THIS slot's D2H copy
    // was issued -- it blocks only until that specific copy has landed, NOT
    // the whole scheduler/stream queue, so whatever GPU work the caller has
    // ALREADY enqueued for a later chunk (the intended pipelining pattern:
    // issue the next llama_decode(), THEN call this for the PRIOR call's
    // slot) keeps running concurrently with this wait rather than being
    // drained by it. This function must NOT call ctx->synchronize() /
    // llama_synchronize() on the pinned path -- that would drain the WHOLE
    // scheduler (both devices, every queued split) and reintroduce
    // exactly the cost this feature exists to remove. The host-fallback
    // path (WP_MTP_HANDOFF=host) is the one place a full synchronize() is
    // still correct, since that path never issued anything async to begin
    // with (pageable D2H is already synchronous, see the extraction block).
    if (n_tokens_out) {
        *n_tokens_out = 0;
    }
    if (!nextn_stage_enabled || slot < 0 || slot > 1) {
        return nullptr;
    }

    if (nextn_stage_pinned_enabled && nextn_stage_pinned_data[slot] != nullptr) {
        if (nextn_stage_n_tokens[slot] == 0) {
            return nullptr;
        }

        if (nextn_stage_event[slot] != nullptr) {
            ggml_backend_event_synchronize(nextn_stage_event[slot]);
        }

        if (n_tokens_out) {
            *n_tokens_out = nextn_stage_n_tokens[slot];
        }
        return nextn_stage_pinned_data[slot];
    }

    if (nextn_stage[slot].empty() || nextn_stage_n_tokens[slot] == 0) {
        return nullptr;
    }

    synchronize();

    if (n_tokens_out) {
        *n_tokens_out = nextn_stage_n_tokens[slot];
    }
    return nextn_stage[slot].data();
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

float * llama_context::sync_embeddings_layer_inp(uint32_t lid) {
    // A pending reorder touches every output buffer -- logits, embd,
    // embd_nextn, sampling, and embd_layer_inp for every OTHER lid too --
    // most of which this lid's event/backend says nothing about, and
    // output_reorder() consumes output_swaps on its first call (see
    // llama-context.h). So the narrow wait is only safe when there is
    // nothing pending for output_reorder() to do; otherwise fall back to the
    // original full synchronize(), which is also what covers the
    // WP_LAYER_INP_NARROW_SYNC-unset default path below.
    // embd_batch_idxs (upstream ggml-org#29019) is the same kind of pending reorder: the
    // narrow path is only safe while it is the identity
    bool idxs_identity = true;
    for (size_t i = 0; i < embd_batch_idxs.size() && idxs_identity; ++i) {
        idxs_identity = embd_batch_idxs[i] == (int32_t) i;
    }
    bool waited_narrow = false;
    if (wp_layer_inp_narrow_sync_enabled() && output_swaps.empty() && idxs_identity &&
            lid < embd_layer_inp_backend.size() && embd_layer_inp_backend[lid] != nullptr) {
        if (lid < embd_layer_inp_event.size() && embd_layer_inp_event[lid] != nullptr) {
            ggml_backend_event_synchronize(embd_layer_inp_event[lid]);
        } else {
            // No event for this lid (ggml_backend_event_new() returned null
            // for its device) -- still far narrower than draining every
            // scheduler on every device.
            ggml_backend_synchronize(embd_layer_inp_backend[lid]);
        }
        waited_narrow = true;
    }

    if (!waited_narrow) {
        synchronize();
    }

    return get_embeddings_layer_inp(lid);
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the toggle changes the graph shape (pooled: logits only; pooling NONE: the reserve graph outputs all tokens,
    // which crashed ggml_gallocr on the first /completion), so re-reserve on every toggle
    if (cparams.embeddings != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings = value;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    // Cross-host TP: a graph-shaping setting, so the follower must take it too (see tp_follower_step).
    if (tp_is_leader()) {
        tp_mirror_ctrl(PIPE_TP_CTRL_EMBD_NEXTN, 0, 0, masked ? 1 : 0, 0, value ? 1 : 0);
    }

    if (cparams.embeddings_nextn != value || cparams.embeddings_nextn_masked != masked) {
        // these flags change the graph shape
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;

    // the device rows are batch rows of the unmasked extraction
    if (cparams.embeddings_nextn_dev && (!value || masked)) {
        cparams.embeddings_nextn_dev = false;
        h_nextn_dev_alloc();
    }
}

void llama_context::set_dspark_sampling(bool value) {
    if (cparams.dspark_sample == value) {
        return;
    }
    cparams.dspark_sample = value;

    // the graph topology changes (Gumbel inputs + token export), drop cached graphs
    wp_reset_graph_results();
}

void llama_context::set_dspark_noise(const float * noise, const float * inv_t, const llama_seq_id * seq_ids,
                                     int64_t n_vocab, int64_t n_blocks, int64_t block_len) {
    dspark_state.applied   = false;
    dspark_state.noise     = noise;
    dspark_state.n_vocab   = n_vocab;
    dspark_state.n_blocks  = n_blocks;
    dspark_state.block_len = block_len;
    const bool have = noise && inv_t && seq_ids;
    dspark_state.inv_t.assign(inv_t, inv_t + (have ? n_blocks : 0));
    dspark_state.seq_ids.assign(seq_ids, seq_ids + (have ? n_blocks : 0));
}

void llama_context::set_dspark_frnn(const float * rows, const llama_seq_id * seq_ids, int64_t n_embd, int64_t n_blocks) {
    const bool have = rows && seq_ids && n_embd > 0 && n_blocks > 0;
    dspark_state.frnn_n_embd = have ? n_embd : 0;
    dspark_state.frnn.assign(rows, rows + (have ? n_embd*n_blocks : 0));
    dspark_state.frnn_seq_ids.assign(seq_ids, seq_ids + (have ? n_blocks : 0));
}

bool llama_context::set_dspark_frnn_ring_init(int64_t n_embd, int64_t cap) {
    if (dspark_state.frnn_ring) {
        return dspark_state.frnn_n_embd == n_embd && dspark_state.frnn_ring->ne[0] == n_embd && dspark_state.frnn_ring->ne[1] == cap;
    }
    if (n_embd <= 0 || cap <= 0) {
        return false;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_frnn_ring.reset(ggml_init(params));
    if (!ctx_frnn_ring) {
        return false;
    }

    ggml_tensor * ring = ggml_new_tensor_2d(ctx_frnn_ring.get(), GGML_TYPE_F32, n_embd, cap);
    ggml_set_name(ring, "dspark_frnn_ring");

    // the draft graph gathers from the ring and the injection graph scatters into it: keep it on the first layer's device
    ggml_backend_dev_t dev = model.dev_layer(0);
    ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_buffer_type(dev) : ggml_backend_cpu_buffer_type();
    buf_frnn_ring.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_frnn_ring.get(), buft));
    if (!buf_frnn_ring) {
        LLAMA_LOG_ERROR("%s: failed to allocate the f_rnn ring (%lld x %lld)\n", __func__, (long long) n_embd, (long long) cap);
        ctx_frnn_ring.reset();
        return false;
    }
    ggml_backend_buffer_clear(buf_frnn_ring.get(), 0);

    dspark_state.frnn_ring      = ring;
    dspark_state.frnn_n_embd    = n_embd;
    sched_need_reserve = true;
    return true;
}

void llama_context::set_dspark_frnn_ring_idx(const int32_t * idx, int64_t n) {
    dspark_state.frnn_ring_idx.assign(idx, idx + (idx && n > 0 ? n : 0));
}

void llama_context::set_dspark_frnn_inj_idx(const int64_t * idx, int64_t n) {
    dspark_state.frnn_inj_idx.assign(idx, idx + (idx && n > 0 ? n : 0));
}

void llama_context::set_no_output_head(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.no_output_head == value) {
        return;
    }

    cparams.no_output_head = value;

    // the graph SHAPE changes (the LM head disappears), so the reserved
    // worst-case graph and any cached graph must be rebuilt.
    wp_reset_graph_results();
    if (gf_res_overlap) {
        gf_res_overlap->reset();
    }
    if (sched_overlap) {
        ggml_backend_sched_reset(sched_overlap.get());
    }
    for (size_t k = 0; k < sched_tp_extra.size(); k++) {
        ggml_backend_sched_reset(sched_tp_extra[k].get());
        if (gf_res_tp_extra[k]) {
            gf_res_tp_extra[k]->reset();
        }
    }
    sched_need_reserve = true;
}

// MAD-LAB: arm a layer whose rows this context cannot compute and will be given.
//
// Deliberately NOT set_embeddings_layer_inp(): that also makes
// llm_graph_result::set_outputs mark t_layer_inp[lid] a graph output and assert it is
// non-null, which is impossible when `lid` lies outside this process's pipeline band --
// the graph never builds that layer. This only reserves the host buffer.
void llama_context::set_embeddings_layer_inp_external(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid < cparams.embeddings_layer_inp_external.size());

    if (cparams.embeddings_layer_inp[lid] && enable) {
        // Both producers for one buffer: whichever wrote last would win, silently.
        GGML_ABORT("layer %u is already extracted locally; it cannot also be supplied externally", lid);
    }

    if (tp_is_leader()) {
        tp_mirror_ctrl(PIPE_TP_CTRL_EMBD_INP_EXT, (int32_t) lid, 0, 0, 0, enable ? 1 : 0);
    }

    cparams.embeddings_layer_inp_external[lid] = enable;

    // output_reserve() sizes the tap buffers, so the change only lands on the next one.
    sched_need_reserve = true;
}

bool llama_context::is_embeddings_layer_inp_external(uint32_t lid) const {
    return lid < cparams.embeddings_layer_inp_external.size() &&
           cparams.embeddings_layer_inp_external[lid];
}

bool llama_context::set_layer_inp_data(uint32_t lid, const float * data, int32_t n_tokens) {
    if (data == nullptr || n_tokens <= 0) {
        LLAMA_LOG_ERROR("%s: invalid arguments\n", __func__);
        return false;
    }
    if (lid >= embd_layer_inp.size() || !cparams.embeddings_layer_inp_external[lid]) {
        LLAMA_LOG_ERROR("%s: layer %u is not armed for external supply\n", __func__, lid);
        return false;
    }
    if (!embd_layer_inp[lid].has_data()) {
        LLAMA_LOG_ERROR("%s: layer %u buffer is not allocated\n", __func__, lid);
        return false;
    }

    const size_t row = (size_t) model.hparams.n_embd;
    const size_t n   = (size_t) n_tokens * row;

    if (n > embd_layer_inp[lid].size) {
        LLAMA_LOG_ERROR("%s: layer %u buffer holds %zu floats, need %zu\n",
                __func__, lid, embd_layer_inp[lid].size, n);
        return false;
    }

    // Row-major, token-major, in BATCH order -- the same layout extract_layer_inputs()
    // produces and the same one the DFlash tap reader indexes by absolute batch index.
    std::memcpy(embd_layer_inp[lid].data, data, n * sizeof(float));

    return true;
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    // bound against the container, not n_layer(), so this stays correct if the
    // +1 head-input slot sizing ever changes. Equivalent to upstream's
    // "lid <= n_layer()" for the current sizing.
    GGML_ASSERT(lid < cparams.embeddings_layer_inp.size());

    if (tp_is_leader()) {
        tp_mirror_ctrl(PIPE_TP_CTRL_EMBD_INP, (int32_t) lid, 0, 0, 0, enable ? 1 : 0);
    }

    cparams.embeddings_layer_inp[lid] = enable;

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    sched_need_reserve = true;

    if (cparams.embeddings_layer_inp_dev) {
        layer_inp_dev_alloc();
    }
}

void llama_context::set_embeddings_layer_inp_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.embeddings_layer_inp_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_dev = value;

    layer_inp_dev_alloc();
}

bool llama_context::supports_embd_row() const {
    // the DFlash/DSpark decoder graphs read the device buffer
    if (model.arch != LLM_ARCH_DFLASH) {
        return false;
    }

    const ggml_tensor * src = cparams.ctx_other ? cparams.ctx_other->get_layer_inp_dev() : nullptr;
    if (src == nullptr) {
        return false;
    }

    // one of our backends must be able to read the buffer, e.g. not a draft on another GPU than the target output
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

ggml_backend_t llama_context::backend_from_dev(ggml_backend_dev_t dev) const {
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == dev) {
            return backend.get();
        }
    }
    return nullptr;
}

void llama_context::layer_inp_dev_alloc() {
    synchronize();

    layer_inp_dev     = nullptr;
    layer_inp_dev_dev = nullptr;
    layer_inp_backend = nullptr;
    buf_layer_inp_dev.reset();
    ctx_layer_inp_dev.reset();

    if (!cparams.embeddings_layer_inp_dev) {
        return;
    }

    int64_t n_layer_inp = 0;
    for (bool enabled : cparams.embeddings_layer_inp) {
        n_layer_inp += enabled ? 1 : 0;
    }
    if (n_layer_inp == 0) {
        return;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_layer_inp_dev.reset(ggml_init(params));

    layer_inp_dev = ggml_new_tensor_2d(ctx_layer_inp_dev.get(), GGML_TYPE_F32, n_layer_inp*model.hparams.n_embd, cparams.n_batch);
    ggml_set_name(layer_inp_dev, "layer_inp_dev");

    layer_inp_dev_dev = model.dev_output();
    auto * buft = layer_inp_dev_dev ? ggml_backend_dev_buffer_type(layer_inp_dev_dev) : ggml_backend_cpu_buffer_type();

    buf_layer_inp_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_layer_inp_dev.get(), buft));
    if (!buf_layer_inp_dev) {
        // e.g. a large n_batch that does not fit next to the model, keep the host copies
        LLAMA_LOG_WARN("%s: failed to allocate the layer input device buffer, using host copies\n", __func__);
        cparams.embeddings_layer_inp_dev = false;
        layer_inp_dev     = nullptr;
        layer_inp_dev_dev = nullptr;
        ctx_layer_inp_dev.reset();
        return;
    }

    LLAMA_LOG_INFO("%s: %10s layer input buffer size = %8.2f MiB (%d layers)\n", __func__,
            ggml_backend_buffer_name(buf_layer_inp_dev.get()), ggml_backend_buffer_get_size(buf_layer_inp_dev.get())/1024.0/1024.0, (int) n_layer_inp);

    layer_inp_backend = layer_inp_dev_dev ? backend_from_dev(layer_inp_dev_dev) : nullptr;
    if (layer_inp_backend && !ev_layer_inp_written) {
        ev_layer_inp_written.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read_recorded = false;
    }
}

bool llama_context::h_nextn_dev_alloc() {
    synchronize();

    auto reset = [&]() {
        h_nextn_dev     = nullptr;
        h_nextn_dev_dev = nullptr;
        h_nextn_backend = nullptr;
        buf_h_nextn_dev.reset();
        ctx_h_nextn_dev.reset();
        ev_h_nextn_written_recorded = false;
        ev_h_nextn_read_recorded    = false;
    };

    // __func__ inside the lambda would be "operator()"
    const char * func = __func__;
    auto fail = [&](const char * why) {
        LLAMA_LOG_WARN("%s: %s, extracting the h_nextn rows to host memory\n", func, why);
        cparams.embeddings_nextn_dev = false;
        reset();
        return false;
    };

    reset();

    if (!cparams.embeddings_nextn_dev) {
        return true;
    }

    h_nextn_dev_dev = model.dev_output();
    h_nextn_backend = h_nextn_dev_dev ? backend_from_dev(h_nextn_dev_dev) : nullptr;
    if (h_nextn_backend == nullptr) {
        return fail("no device backend for the model output");
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_h_nextn_dev.reset(ggml_init(params));

    h_nextn_dev = ggml_new_tensor_2d(ctx_h_nextn_dev.get(), GGML_TYPE_F32, model.hparams.n_embd_out(), cparams.n_batch + cparams.n_seq_max);
    ggml_set_name(h_nextn_dev, "h_nextn_dev");

    buf_h_nextn_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_h_nextn_dev.get(), ggml_backend_dev_buffer_type(h_nextn_dev_dev)));
    if (!buf_h_nextn_dev) {
        return fail("failed to allocate the h_nextn device buffer");
    }

    if (!ev_h_nextn_written) {
        ev_h_nextn_written.reset(ggml_backend_event_new(h_nextn_dev_dev));
        ev_h_nextn_read.reset(ggml_backend_event_new(h_nextn_dev_dev));
    }
    if (!ev_h_nextn_written || !ev_h_nextn_read) {
        return fail("the device has no events");
    }

    LLAMA_LOG_INFO("%s: %10s h_nextn buffer size = %8.2f MiB\n", __func__,
            ggml_backend_buffer_name(buf_h_nextn_dev.get()), ggml_backend_buffer_get_size(buf_h_nextn_dev.get())/1024.0/1024.0);

    return true;
}

bool llama_context::set_embeddings_nextn_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the device rows are batch rows, so the extraction must not be masked
    if (value && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked)) {
        return false;
    }

    if (cparams.embeddings_nextn_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn_dev = value;

    return h_nextn_dev_alloc() && cparams.embeddings_nextn_dev == value;
}

bool llama_context::get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    if (ev_h_nextn_written_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_written.get());
    } else {
        synchronize();
    }
    ggml_backend_tensor_get(h_nextn_dev, out, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    // a reader may still read these rows
    if (ev_h_nextn_read_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_read.get());
    }
    ggml_backend_tensor_set(h_nextn_dev, data, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_ctx_state_src(llama_context * ctx_src) {
    if (cparams.ctx_state_src != ctx_src) {
        sched_need_reserve = true;
    }
    cparams.ctx_state_src = ctx_src;
    return supports_state_row();
}

bool llama_context::supports_state_row() const {
    // the MTP graphs read the rows, see llm_graph_context::build_inp_embd_state()
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        return false;
    }

    // the rows replace the host state rows, so they must have the width the graph takes for those
    const ggml_tensor * src = cparams.ctx_state_src ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr;
    if (src == nullptr || src->ne[0] != (int64_t) llama_batch_ext_select_n_embd_state(cparams.ctx_type, model.hparams)) {
        return false;
    }

    // one of our backends must be able to read the buffer
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

void llama_context::set_layer_inp_tail(int32_t n_tail) {
    // Cross-host TP: the tail decides which rows of the tap buffers the graph reads, so the
    // follower must be given the same value before its next batch.
    if (tp_is_leader()) {
        tp_mirror_ctrl(PIPE_TP_CTRL_LAYER_INP_TAIL, n_tail, 0, 0, 0, 0);
    }

    layer_inp_tail = n_tail > 0 ? n_tail : 0;
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // no scheduler reserve needed because graph shapes must not depend on causal_attn, a flip only rebuilds the graph

    cparams.causal_attn = value;
}

bool llama_context::get_causal_attn() const {
    return cparams.causal_attn;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    if (sampler && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        static bool warned = false;
        if (!warned) {
            LLAMA_LOG_WARN("%s: backend sampling not supported with SPLIT_MODE_TENSOR; using CPU\n", __func__);
            warned = true;
        }
        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }
        sampling.samplers.erase(seq_id);
        return false;
    }

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq);

        sampling.samplers[seq_id] = sampler;

        sched_need_reserve = true;

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }

        sampling.samplers.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);

    sched_need_reserve = true;

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

// WP_QWEN4EXP_LAYER_CUT (Stage 3, pipelined-prefill): gate for the staged
// (49-explicit-stage) decode path. Plan item 1's required conditions:
//   arch == QWEN4EXP, gtype == DEFAULT, non-draft context, pooling_type NONE,
//   a real prefill-shaped ubatch (>= 64 tokens in ONE sequence). LLM_GRAPH_TYPE_DECODER_MTP
//   is excluded by the gtype check alone (graph_mtp keeps its own separate whole graph --
//   plan item 3).
//
// BUGFIX 2026-09-01 (spine crash, gdb-confirmed): this used to check
// ubatch.n_tokens >= 64. n_tokens is n_seq_tokens * n_seqs (llama-batch.h), so
// a batched CONTINUOUS-BATCHING decode step -- many concurrent sequences, one
// new token each -- can have n_tokens >= 64 while every sequence is
// contributing exactly one token (n_seq_tokens == 1). That is not a prefill
// shape at all: it is what "host logits rows = 4" (a handful of sequences
// wanting output out of a large multi-sequence decode ubatch) looked like in
// the crash. process_ubatch_staged's stage bodies (QSA block budgeting,
// keep_all_rows dispatch sizing, the single res_hc boundary buffer) all
// assume one growing causal prefix, not N independent one-token sequences.
// The correct discriminator is tokens PER sequence, not the flattened total.
//
// Two exclusions beyond the architect's list, both flagged in the Stage 3
// summary rather than silently added:
//   - cparams.embeddings_layer_inp[*]/embeddings_layer_inp_external[*]: a
//     staged trunk-layer stage is a separate llm_graph_result per layer, so
//     t_layer_inp[il] does not survive past that stage's llm_graph_result the
//     way plan item 6 requires. Retaining all 48 t_layer_inp tensors would
//     violate item 4's "never retain all 48 intermediates", so instead this
//     combination simply falls back to the whole-graph path.
//   - expert_dispatch == nullptr: the staged driver reuses build_issue/
//     build_wait/HC-combine exactly as item 2 requires ("stay within one layer
//     stage"), which only makes sense when a dispatcher is actually attached;
//     without one there is no reason to pay the stage-boundary host round trip.
//
// Adversarial-review additions (2026-09-01), also flagged rather than silent:
//   - cparams.pipeline_parallel: pipeline parallelism gives the scheduler
//     multiple copies/events per backend so ggml_backend_sched_graph_compute_async
//     calls can overlap; process_ubatch_staged calls ggml_backend_sched_reset()
//     49 times per token, once per stage, and nothing in this codebase
//     exercises that against pipeline-parallel's multi-copy/event bookkeeping.
//     A locally layer-split dense trunk plus expert dispatch would otherwise
//     pass every other check here, so this is excluded explicitly rather than
//     left as an assumption.
//   - spec-verify batches: n_seq_tokens is also the verify-block width during
//     speculative decoding (draft length + 1). If a deployment ever ran
//     n_draft+1 >= 64 -- far above any sane draft length today -- a verify
//     step, not just a prefill, would stage and pay 48 serial round trips on
//     what is supposed to be the latency-critical path. This gate assumes
//     draft length stays far below 64 and does not special-case gtype/verify
//     shape beyond the width check; if draft lengths ever grow into that
//     range this assumption needs revisiting.
//   - multi-slot continuous batching: this gate has no notion of "other slots
//     are ready to decode right now". One slot's staged prefill still
//     serializes all 49 stage computes before this llama_context can move on,
//     so other slots' ready decodes wait behind it exactly as they would
//     behind a slow whole-graph prefill -- an accepted stage-3 trade-off, not
//     a regression this gate tries to avoid (stage 4's seam is where
//     interleaving across slots/ubatches would actually help).
bool llama_context::layer_cut_eligible(const llama_ubatch & ubatch, llm_graph_type gtype) const {
    static const bool wp_layer_cut_env = [] {
        const char * e = getenv("WP_QWEN4EXP_LAYER_CUT");
        return e != nullptr && e[0] == '1';
    }();

    if (!wp_layer_cut_env) {
        return false;
    }

    static const bool wp_dispatch_chunks_env = [] {
        const char * e = getenv("WP_DISPATCH_CHUNKS");
        return e != nullptr && std::atoi(e) == 2;
    }();
    if (wp_dispatch_chunks_env) {
        static const bool wp_layer_cut_chunks_warned = [] {
            LLAMA_LOG_WARN("layer_cut: WP_QWEN4EXP_LAYER_CUT refused while "
                           "WP_DISPATCH_CHUNKS=2 is active; dispatch chunks win\n");
            return true;
        }();
        (void) wp_layer_cut_chunks_warned;
        return false;
    }

    // FIX 7 (adversarial review 2026-09-01): one-time, process-wide warning
    // (C++ static init is thread-safe and runs exactly once) rather than
    // reserve-aware sizing. WP_QWEN4EXP_LAYER_CUT_TRACE's whole-graph
    // retention (qwen4exp.cpp: 48 res_hc outputs marked ggml_set_output and
    // held until process_ubatch reads them back) is never simulated by
    // sched_reserve()/graph_reserve() -- those size compute buffers for the
    // untraced shape -- so a traced run can legitimately ALLOC_FAIL on a
    // short prompt that would otherwise fit. Teaching graph_reserve about a
    // diagnostic-only, env-gated retention pattern felt like the wrong amount
    // of permanent machinery for a bring-up tool; a loud warning that this is
    // a known, accepted rough edge of the trace path is the cheap honest fix.
    static const bool wp_layer_cut_trace_warned = [] {
        const char * e = getenv("WP_QWEN4EXP_LAYER_CUT_TRACE");
        if (e != nullptr && e[0] == '1') {
            LLAMA_LOG_WARN("layer_cut: WP_QWEN4EXP_LAYER_CUT_TRACE=1 -- diagnostic-only, retains "
                           "per-layer res_hc outputs that sched_reserve() does not account for; "
                           "a traced run may fail graph allocation on a short prompt even though "
                           "the same prompt untraced would not. Use small prompts (a few hundred "
                           "tokens) when tracing.\n");
        }
        return true;
    }();
    (void) wp_layer_cut_trace_warned;

    if (model.arch != LLM_ARCH_QWEN4EXP || gtype != LLM_GRAPH_TYPE_DEFAULT) {
        return false;
    }

    if (is_draft_ctx(cparams) || cparams.pooling_type != LLAMA_POOLING_TYPE_NONE) {
        return false;
    }

    // n_seq_tokens, not n_tokens: see the bugfix note above. Also require a
    // single sequence set -- the staged path's res_hc boundary is one flat
    // [n_embd, hc, n_tokens] buffer with no per-sequence structure, which is
    // only sound for the one-growing-prefix shape real prefill has.
    if (ubatch.n_seq_tokens < 64 || ubatch.n_seqs != 1) {
        return false;
    }

    if (expert_dispatch == nullptr) {
        return false;
    }

    // FIX 3 (adversarial review 2026-09-01): see the pipeline_parallel note above.
    if (cparams.pipeline_parallel) {
        return false;
    }

    for (bool b : cparams.embeddings_layer_inp) {
        if (b) {
            return false;
        }
    }
    for (bool b : cparams.embeddings_layer_inp_external) {
        if (b) {
            return false;
        }
    }

    return true;
}

// WP_GRAPH_RESULT_SLOTS=N: number of cached graph-result slots. Default 1, which
// is exactly today's single-gf_res_prev behaviour (gf_slots stays empty and no
// selection code runs at all). Parsed once; values < 1 clamp to 1.
// WP_GRAPH_RESULT_SLOTS_DRAFT=N overrides it for a context that borrows from a
// target (cparams.ctx_other set, e.g. a DFlash draft). Such a context alternates
// an inject graph and a draft graph every speculative step, so a single slot
// rebuilds both each time; the target keeps its own setting (an extra target
// slot can be handed a prefill ubatch and size a second full compute buffer).
size_t llama_context::wp_graph_result_slots() const {
    auto parse = [](const char * name) -> long long {
        const char * e = getenv(name);
        if (e == nullptr || e[0] == '\0') {
            return 0;
        }
        return atoll(e);
    };
    static const long long n_all   = parse("WP_GRAPH_RESULT_SLOTS");
    static const long long n_draft = parse("WP_GRAPH_RESULT_SLOTS_DRAFT");
    // DSPARK_GRAPH_REUSE=1 (draft contexts only, unless WP_GRAPH_RESULT_SLOTS_DRAFT is set): one graph slot per
    // (gtype, n_tokens, embd) so the injection graph (embd) and the draft graph (tokens) stop evicting each other.
    // 3 slots: the draft block (fixed shape), the injection (its n_tokens varies per step) and one spare.
    static const bool dspark_graph_reuse = [] {
        const char * e = getenv("DSPARK_GRAPH_REUSE");
        return e != nullptr && atoi(e) == 1;
    }();
    long long v = (cparams.ctx_other != nullptr && n_draft > 0) ? n_draft : n_all;
    if (cparams.ctx_other != nullptr && n_draft <= 0 && dspark_graph_reuse && v < 3) {
        v = 3;
    }
    if (v < 1) {
        return 1;
    }
    // a slot costs one graph-metadata buffer; keep the knob sane
    return (size_t) std::min<long long>(v, 8);
}

// Pick the slot for (gtype, n_tokens): exact key match, else an unkeyed slot,
// else least-recently-used. Returns nullptr in single-slot mode so the caller
// falls through to the untouched gf_res_prev path.
llama_context::wp_graph_slot * llama_context::wp_pick_graph_slot(llm_graph_type gtype, uint32_t n_tokens, bool embd) {
    if (gf_slots.empty()) {
        return nullptr;
    }

    size_t best = 0;
    for (size_t i = 0; i < gf_slots.size(); ++i) {
        if (gf_slots[i].keyed && gf_slots[i].gtype == gtype && gf_slots[i].n_tokens == n_tokens && gf_slots[i].embd == embd) {
            gf_slots[i].last_use = ++gf_slot_clock;
            return &gf_slots[i];
        }
    }
    // no key match: prefer an unused slot, else evict the LRU one
    bool found_free = false;
    for (size_t i = 0; i < gf_slots.size(); ++i) {
        if (!gf_slots[i].keyed) {
            best = i;
            found_free = true;
            break;
        }
    }
    if (!found_free) {
        for (size_t i = 1; i < gf_slots.size(); ++i) {
            if (gf_slots[i].last_use < gf_slots[best].last_use) {
                best = i;
            }
        }
        // the evicted slot's cached topology no longer describes this key
        gf_slots[best].res->reset();
    }
    gf_slots[best].gtype    = gtype;
    gf_slots[best].n_tokens = n_tokens;
    gf_slots[best].embd     = embd;
    gf_slots[best].keyed    = true;
    gf_slots[best].last_use = ++gf_slot_clock;
    return &gf_slots[best];
}

// Invalidate every cached graph result. Callers that previously did
// `gf_res_prev->reset()` to guarantee "this graph must not be reused" must go
// through here, or an extra slot would keep serving a stale topology.
void llama_context::wp_reset_graph_results() {
    gf_res_prev->reset();
    for (auto & slot : gf_slots) {
        if (slot.res != nullptr && slot.res != gf_res_prev.get()) {
            slot.res->reset();
        }
        slot.keyed    = false;
        slot.last_use = 0;
    }
    // an extra slot's scheduler holds the allocation for the topology we just
    // invalidated; reset it so the next use re-splits and re-allocates.
    for (auto & slot_sched : gf_slots_sched) {
        if (slot_sched) {
            ggml_backend_sched_reset(slot_sched.get());
        }
    }
}

// DSPARK_STEP_TIMING=1: host-side wall timeline of the speculative step, one stderr line per event
// ("DSPARK_STEP_TIMING t=<ms since first event> dt=<ms> <ctx> <what> ..."). Off = one cached bool check.
// ctx is "drft" for a context that borrows from a target (cparams.ctx_other), else "tgt".
static bool dspark_step_timing() {
    static const bool on = [] { const char * e = getenv("DSPARK_STEP_TIMING"); return e != nullptr && atoi(e) != 0; }();
    return on;
}
static double dspark_now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static double dspark_rel_ms(double t) {
    static const double t0 = dspark_now_ms();
    return t - t0;
}
struct dspark_api_scope {
    const char * what;
    llama_context * ctx;
    int32_t n;
    double t0;
    dspark_api_scope(const char * what, llama_context * ctx, int32_t n = -1)
        : what(what), ctx(ctx), n(n), t0(dspark_step_timing() ? dspark_now_ms() : 0.0) {}
    ~dspark_api_scope() {
        if (!dspark_step_timing()) {
            return;
        }
        const double t1 = dspark_now_ms();
        fprintf(stderr, "DSPARK_STEP_TIMING t=%.3f dt=%.3f %s %s n=%d\n", dspark_rel_ms(t1), t1 - t0,
                llama_get_ctx_other(ctx) != nullptr ? "drft" : "tgt", what, (int) n);
    }
};
// phase marker inside a call: prints the time since the previous marker (t_last is advanced)
static void dspark_phase(const char * what, double & t_last) {
    if (!dspark_step_timing()) {
        return;
    }
    const double t = dspark_now_ms();
    fprintf(stderr, "DSPARK_STEP_TIMING t=%.3f dt=%.3f tgt %s\n", dspark_rel_ms(t), t - t_last, what);
    t_last = t;
}

// While a context sets its graph inputs, route host->device tensor sets onto that context's own
// GPU stream (ggml_backend_cuda_set_input_backend), so the host does not wait for the device to
// drain before every ubatch and one context's uploads do not queue behind another context's graph.
// Only for a context whose whole graph runs on one local GPU (see input_async_eligible());
// multi-GPU / meta contexts and contexts with expert dispatch or weight paging keep the
// synchronous path.
bool llama_context::input_async_eligible() const {
    return expert_dispatch == nullptr && model.wp_pager == nullptr;
}

struct wp_input_async_scope {
    using fn_t = void (*)(ggml_backend_t);
    fn_t fn = nullptr;

    // nesting-safe: only the outermost scope on a thread switches the upload mode
    static int & depth() { static thread_local int d = 0; return d; }

    wp_input_async_scope(const std::vector<ggml_backend_ptr> & backends, bool eligible) {
        if (depth()++ > 0 || !eligible) {
            return;
        }
        static const fn_t s_fn = []() -> fn_t {
            // Capability query: the first backend registry exporting the stream-based input hook.
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_dev_get(i));
                if (reg != nullptr) {
                    if (void * fn = ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_input_backend")) {
                        return (fn_t) fn;
                    }
                }
            }
            return nullptr;
        }();
        if (s_fn == nullptr) {
            return;
        }
        ggml_backend_t gpu = nullptr;
        for (const auto & b : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(b.get());
            if (dev != nullptr && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                if (gpu != nullptr) {
                    return;   // more than one GPU backend
                }
                gpu = b.get();
            }
        }
        if (gpu != nullptr) {
            fn = s_fn;
            fn(gpu);
        }
    }
    ~wp_input_async_scope() {
        --depth();
        if (fn != nullptr) {
            fn(nullptr);
        }
    }
};

// WP_INPUT_HASH_TRACE: 1 = header + per-input readback hash (syncs); 2 = header only
// (host-side source hashing is not cheaply accessible from the input setters).
static int wp_input_hash_trace_mode() {
    static const int mode = []() {
        const char * v = getenv("WP_INPUT_HASH_TRACE");
        return v ? atoi(v) : 0;
    }();
    return mode;
}

static uint64_t wp_input_hash_fnv1a(const void * data, size_t size) {
    const auto * bytes = static_cast<const uint8_t *>(data);
    uint64_t hash = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < size; ++i) {
        hash ^= bytes[i];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

static void wp_input_hash_trace(const void * ctx_id, ggml_cgraph * gf, const llama_ubatch & ubatch,
                                bool reused) {
    const int mode = wp_input_hash_trace_mode();
    if (mode <= 0) {
        return;
    }
    static std::mutex mtx;
    static std::unordered_map<const void *, uint64_t> counters;
    std::lock_guard<std::mutex> lock(mtx);
    const uint64_t counter = counters[ctx_id]++;

    unsigned n_out = 0;
    if (ubatch.output) {
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            n_out += ubatch.output[i] != 0;
        }
    }
    fprintf(stderr, "INPH %p %" PRIu64 " BEGIN n_tokens=%u n_outputs=%u pos0=%d graph_reused=%d\n",
            ctx_id, counter, (unsigned) ubatch.n_tokens, n_out,
            (ubatch.pos ? (int) ubatch.pos[0] : -1), reused ? 1 : 0);
    if (mode != 1 || gf == nullptr) {
        return;
    }
    std::vector<uint8_t> buf;
    auto dump = [&](ggml_tensor * t) {
        if (t == nullptr || !(t->flags & GGML_TENSOR_FLAG_INPUT) || t->buffer == nullptr || t->data == nullptr) {
            return;
        }
        const size_t nb = ggml_nbytes(t);
        buf.resize(nb);
        ggml_backend_tensor_get(t, buf.data(), 0, nb);
        fprintf(stderr, "INPH %p %" PRIu64 " n_tokens=%u name=%s type=%s ne=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "] hash=%016" PRIx64 "\n",
                ctx_id, counter, (unsigned) ubatch.n_tokens, t->name, ggml_type_name(t->type),
                t->ne[0], t->ne[1], t->ne[2], t->ne[3], wp_input_hash_fnv1a(buf.data(), nb));
    };
    for (int i = 0; i < gf->n_leafs; ++i) {
        dump(gf->leafs[i]);
    }
    for (int i = 0; i < gf->n_nodes; ++i) {
        dump(gf->nodes[i]);
    }
}

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret,
                                                 ggml_backend_sched_t sched_override, llm_graph_result * res_override, bool defer_compute,
                                                 bool disable_reuse) {
    // a deferred logits readback (LLAMA_GPU_ARGMAX) must be issued before this ubatch can rebuild the graph
    // or reuse the compute buffer its tensor lives in
    wp_flush_lazy_logits();

    const ggml_host_phase_scope host_phase_ubatch(GGML_HOST_PHASE_UBATCH);
    const int32_t wp_ih_n_reused0 = n_reused;
    const double dst_t0 = dspark_step_timing() ? dspark_now_ms() : 0.0;
    double dst_t_reuse = dst_t0, dst_t_built = dst_t0, dst_t_pre_inputs = dst_t0, dst_t_inputs = dst_t0;
    if (!sched_override && layer_cut_eligible(ubatch, gtype)) {
        return process_ubatch_staged(ubatch, gtype, mctx, ret);
    }

    ggml_backend_sched_t sched_active = sched_override ? sched_override : sched.get();

    // The whole-graph path never sets layer_cut_slot.state_torn/failed (it
    // is atomic -- one graph_compute, no partial per-layer advancement to
    // contain), but it must still clear them here: decode()'s failure
    // cleanup consults state_torn whenever THIS call's res comes back null,
    // and without this a stale true left by an EARLIER, unrelated staged
    // failure (a different ubatch, possibly a different llama_decode() call
    // entirely) would wrongly trigger full-sequence removal on a whole-graph
    // failure that has nothing to do with torn recurrent state.
    layer_cut_slot.failed     = false;
    layer_cut_slot.state_torn = false;

    if (mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }

    // WP_GRAPH_RESULT_SLOTS: pick the slot for this (gtype, n_tokens), unless the
    // caller supplied an explicit override (res_override/sched_override bypass
    // the slot cache entirely -- that's the TP-overlap/staged path's own
    // bookkeeping, e.g. gf_res_overlap). Returns null in single-slot mode or
    // when overridden, in which case everything below is unchanged.
    wp_graph_slot * slot     = res_override ? nullptr : wp_pick_graph_slot(gtype, ubatch.n_tokens, ubatch.embd != nullptr);
    const int       slot_idx = slot == nullptr ? -1 : (int) (slot - gf_slots.data());

    // Every scheduler touched below is THIS slot's. Slot 0 (and single-slot mode)
    // resolves to the context's own `sched`, so the unset path is unchanged.
    // sched_override still takes precedence when the caller supplied one.
    if (!sched_override) {
        sched_active = (slot == nullptr || slot->sch == nullptr) ? sched.get() : slot->sch;
        // the local shadows the member; record the choice so sched_cur() names the
        // scheduler that owns this result when the caller extracts its outputs
        this->sched_active = sched_active;
    }

    auto * res = res_override ? res_override : (slot == nullptr ? gf_res_prev.get() : slot->res);
    auto * gf  = res->get_gf();

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    const auto gparams = graph_params(res, ubatch, mctx, gtype, sched_active);

    // WP_LOCAL_EXPERT_RING: the generations are counted at run time (gen_done), so a reused graph is valid. Its
    // consumer plan is restored by ring_rearm_last(); ring_commit() below then queues this execution's copies.
    pipe_local_experts::provider * wp_local_ring_provider = pipe_local_experts::get_provider();
    const bool wp_ring_on = wp_local_ring_provider != nullptr && wp_local_ring_provider->ring_active();
    // The ring is process-wide: with several contexts only the token holder pages a prefill-sized batch through it.
    // A context that cannot take the token immediately builds this batch on the non-ring local prepare path.
    const bool wp_ring_granted = wp_ring_on && expert_dispatch != nullptr &&
        wp_local_ring_provider->ring_try_acquire(expert_dispatch, ubatch.n_tokens);
    if (expert_dispatch != nullptr) {
        expert_dispatch->set_ring_granted(wp_ring_granted);
    }
    struct wp_ring_token_guard {
        pipe_local_experts::provider * p;
        const void * owner;
        bool held;
        ~wp_ring_token_guard() { if (held) { p->ring_release(owner); } }
    } wp_ring_guard{ wp_local_ring_provider, expert_dispatch, wp_ring_granted };

    bool graph_reusable = false;
    {
        const ggml_host_phase_scope host_phase_reuse(GGML_HOST_PHASE_REUSE);
        graph_reusable = !graph_reuse_disable && !disable_reuse && res->can_reuse(gparams);
        if (graph_reusable && wp_ring_on) {
            graph_reusable = wp_local_ring_provider->ring_rearm_last(res, wp_ring_granted);   // no plan for res: rebuild
        }
    }

    if (dspark_step_timing()) { dst_t_reuse = dspark_now_ms(); }
    if (graph_reusable) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        // with pipeline parallelism, the previous graph_compute_async may still be running
        // on the GPU. we must synchronize before set_inputs to avoid overwriting input tensors
        // that the previous compute is still reading.
        if (cparams.pipeline_parallel) {
            ggml_backend_sched_synchronize(sched_active);
        }

        // No cross-slot re-allocation needed: this slot owns its scheduler, so its
        // tensor addresses are still exactly the ones its last allocation assigned
        // and no other slot's allocation can have disturbed them.
        if (slot_idx >= 0) {
            gf_slot_hits++;
        }
        n_reused++;
    } else {
        if (slot_idx >= 0) {
            gf_slot_misses++;
        }
        res->reset();

        ggml_backend_sched_reset(sched_active);
        
        // Use the new wp::WeightPager eval callback when paging is enabled.
        // Note: GGML_CUDA_DISABLE_GRAPHS is now managed by wp::WeightPager
        // itself (RAII over init/shutdown — fixes B-P5 env-var leak), so
        // we no longer setenv here.
        ggml_backend_sched_eval_callback eval_cb = cparams.cb_eval;
        void * eval_cb_user_data = cparams.cb_eval_user_data;
        if (model.wp_pager) {
            eval_cb = wp::weight_pager_eval_cb;
            eval_cb_user_data = model.wp_pager.get();
        }
        wp_ced_nan_trace_install(eval_cb, eval_cb_user_data);
        ggml_backend_sched_set_eval_callback(sched_active, eval_cb, eval_cb_user_data);

        //const auto t_start_us = ggml_time_us();

        if (wp_ring_on) {
            wp_local_ring_provider->ring_build_begin(res, wp_ring_granted);
        }
        {
            const ggml_host_phase_scope host_phase_build(GGML_HOST_PHASE_BUILD);
            gf = model.build_graph(gparams);
        }

        //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        if (dspark_step_timing()) { dst_t_built = dspark_now_ms(); }
        if (!ggml_backend_sched_alloc_graph(sched_active, gf)) {
            LLAMA_LOG_ERROR("%s: ggml_backend_sched_alloc_graph returned false\n", __func__);
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }

        // WP_GRAPH_ORDER_DUMP=<dir> (debug, default off): once per process, write the node order of the first
        // graph with >= 1024 tokens (index, op, name, data, bytes, src names) to <dir>/graph-order.<pid>.txt.
        static const char * order_dump_dir = getenv("WP_GRAPH_ORDER_DUMP");
        static bool order_dumped = false;
        // WP_GRAPH_ORDER_DUMP_TOKENS=lo:hi (optional): dump the first graph with lo <= n_tokens <= hi instead
        // (e.g. 12:12 for a 3-sequence decode verify ubatch).
        static const std::pair<uint32_t, uint32_t> order_dump_range = [] {
            std::pair<uint32_t, uint32_t> r{1024u, UINT32_MAX};
            if (const char * e = getenv("WP_GRAPH_ORDER_DUMP_TOKENS")) {
                unsigned lo = 0, hi = 0;
                if (sscanf(e, "%u:%u", &lo, &hi) == 2 && lo <= hi) {
                    r = {lo, hi};
                }
            }
            return r;
        }();
        if (order_dump_dir != nullptr && order_dump_dir[0] != '\0' && !order_dumped &&
                ubatch.n_tokens >= order_dump_range.first && ubatch.n_tokens <= order_dump_range.second) {
            order_dumped = true;
            char path[512];
            snprintf(path, sizeof(path), "%s/graph-order.%d.txt", order_dump_dir, (int) getpid());
            if (FILE * f = fopen(path, "w")) {
                const int n = ggml_graph_n_nodes(gf);
                for (int i = 0; i < n; ++i) {
                    const ggml_tensor * t = ggml_graph_node(gf, i);
                    fprintf(f, "%d %s %s %p %zu", i, ggml_op_desc(t), t->name, t->data, ggml_nbytes(t));
                    for (int j = 0; j < GGML_MAX_SRC; ++j) {
                        if (t->src[j] != nullptr) {
                            fprintf(f, " s%d=%s@%p", j, t->src[j]->name, t->src[j]->data);
                        }
                    }
                    fprintf(f, "\n");
                }
                fclose(f);
            }
        }
    }

    // WP_GRAPH_RESULT_SLOTS: reuse accounting, once per 256 decisions. Same
    // counter family as the "graphs reused" line in slot print_timing, but split
    // hit/miss so a run says whether the extra slots actually earned their keep.
    if (slot_idx >= 0 && ((gf_slot_hits + gf_slot_misses) % 256) == 0) {
        const int32_t total = gf_slot_hits + gf_slot_misses;
        LLAMA_LOG_INFO("%s: graph-result slots: n=%zu hits=%d misses=%d (%.1f%% reuse)\n",
                       __func__, gf_slots.size(), gf_slot_hits, gf_slot_misses,
                       total > 0 ? 100.0 * (double) gf_slot_hits / (double) total : 0.0);
    }

    // set the input data for the input tensors
    {
        //const auto t_start_us = ggml_time_us();

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        const ggml_host_phase_scope host_phase_inputs(GGML_HOST_PHASE_SET_INPUTS);
        const wp_input_async_scope input_async(backends, input_async_eligible());
        if (dspark_step_timing()) { dst_t_pre_inputs = dspark_now_ms(); }
        res->set_inputs(&ubatch);

        wp_input_hash_trace(this, res->get_gf(), ubatch, n_reused != wp_ih_n_reused0);
        if (dspark_step_timing()) { dst_t_inputs = dspark_now_ms(); }

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }

    if (defer_compute) {
        ret = GGML_STATUS_SUCCESS;
        return res;
    }

    // WP_SPINE_STATS=1: time the spine's own graph compute. The expert
    // dispatcher already reports pack/issue/wait/unpack per token, but the DENSE
    // side has only ever been known by subtracting that from eval time -- two
    // numbers measured in different places. This makes it direct:
    //   dense = spine graph compute - dispatcher total
    // (the dispatch custom op blocks INSIDE this call, so it is included here).
    static const char * wp_spine_env = getenv("WP_SPINE_STATS");
    static const bool wp_spine_stats = wp_spine_env != nullptr;
    // WP_SPINE_STATS=2 also logs EVERY call, not just the running mean. The mean
    // concealed a 60% run-to-run swing in dense time (76.8-122.8 ms/token), and
    // a mean cannot distinguish "a few huge outliers" from "everything shifted".
    static const bool wp_spine_each = wp_spine_stats && wp_spine_env[0] == '2';
    const bool wp_spine_profile_trace = wp_spine_profile_trace_enabled() && !is_draft_ctx(cparams);
    const bool wp_spine_layer_profile = wp_spine_layer_profile_enabled() &&
                                        ubatch.n_tokens >= wp_spine_layer_profile_min_tokens() &&
                                        !is_draft_ctx(cparams) &&
                                        expert_dispatch != nullptr;
    static std::atomic<uint64_t> wp_spine_layer_profile_ubatch_index{ 0 };
    const uint64_t wp_spine_layer_profile_index = wp_spine_layer_profile
        ? wp_spine_layer_profile_ubatch_index.fetch_add(1, std::memory_order_relaxed) : 0;
    // PREFILL AND DECODE ARE ACCUMULATED SEPARATELY (2026-08-03). They were folded
    // into ONE running mean, which is worse than useless here: a prefill ubatch and
    // a decode step differ by up to n_ubatch (512) in token count and by orders of
    // magnitude in expert working set, so their mean describes neither and drifts
    // with the prompt/predict ratio of whatever run produced it. A "mean ms/call"
    // that changes when you change n_predict is not measuring the model.
    // The per-token column is the comparable one ACROSS phases: prefill amortises
    // its cost over n_tokens, decode cannot.
    // THREE phases. n_tokens > 1 is NOT "prefill": with speculative decoding
    // (DSpark is in the config of record) decode advances by verifying draft
    // blocks of ~2-6 tokens, so a 2-way split labels every verify batch as
    // prefill. Measured 2026-08-03: 6 real prefill ubatches (512/223) against
    // 228 verify batches, i.e. a 2-way "prefill" bucket is ~97% verify by count.
    // Real prefill ubatches are n_ubatch-sized; verify blocks are bounded by the
    // draft length, so nothing lands between them and 64 is not a tuning knob.
    static uint64_t wp_gc_ns [3] = {0, 0, 0};  // [0]=decode [1]=spec-verify [2]=prefill
    static uint64_t wp_gc_n  [3] = {0, 0, 0};
    static uint64_t wp_gc_tok[3] = {0, 0, 0};
    static const char * const wp_ph_name[3] = { "decode ", "verify ", "PREFILL" };
    // WP_DRAFT_STATS=1: split the MTP draft head's per-call cost instead of
    // guessing from the pooled spine numbers above (which conflate draft and
    // trunk calls, since these are function-local statics shared by every
    // llama_context instance running this same code). Gated on is_draft_ctx()
    // so it only ever fires for the draft context; unset is one getenv() plus
    // one bool check, same footprint as WP_SPINE_STATS above.
    static const char * wp_draft_env = getenv("WP_DRAFT_STATS");
    static const bool   wp_draft_stats = wp_draft_env != nullptr && wp_draft_env[0] == '1';
    const bool wp_draft_active = wp_draft_stats && is_draft_ctx(cparams);
    static uint64_t wp_draft_decode_ns = 0;
    static uint64_t wp_draft_n         = 0;
    static bool     wp_draft_shape_logged = false;
    static uint64_t wp_draft_hits_last  = 0;
    static uint64_t wp_draft_caps_last  = 0;
    static uint64_t wp_draft_falls_last = 0;
    // WP_STEP_STATS=1: lets tools/server/server-context.cpp (a foreign TU
    // with only this class's public surface) read the wall-ns of this
    // context's most recently completed graph_compute() call, to split its
    // own "trunk llama_decode total" timer into graph_compute vs everything
    // else, per decode step. Separate from WP_DRAFT_STATS/WP_SPINE_STATS
    // above: this one is not gated on is_draft_ctx(), it records for
    // whichever context calls process_ubatch (trunk or draft).
    static const char * wp_step_env   = getenv("WP_STEP_STATS");
    static const bool   wp_step_stats = wp_step_env != nullptr && wp_step_env[0] == '1';
    // WP: publish the true ubatch width to the CUDA/HIP graph-capture layer.
    // Its prefill-shape heuristic misclassifies decode fragments whose wide
    // dim is context (lightning-indexer mul_mats) — with the hint it keys on
    // the real batch width instead. Weak symbol: no-op off-CUDA builds.
    if (ggml_cuda_wp_set_ubatch_width_hint) {
        ggml_cuda_wp_set_ubatch_width_hint((int32_t) ubatch.n_tokens);
    }
    // WP_TP_TRACE=1: give the meta backend's COMPUTE-flag trace the ubatch width it cannot see.
    ggml_backend_meta_trace_set_ubatch((int32_t) ubatch.n_tokens);
    const int wp_ph = ubatch.n_tokens >= 64 ? 2 : (ubatch.n_tokens > 1 ? 1 : 0);
    if (wp_draft_active && !wp_draft_shape_logged) {
        wp_draft_shape_logged = true;
        const int n_nodes  = gf ? ggml_graph_n_nodes(gf) : -1;
        const int n_splits = ggml_backend_sched_get_n_splits(sched_active);
        LLAMA_LOG_WARN("wp draft-stats: graph shape (first call) n_nodes=%d n_splits=%d n_tokens=%u\n",
                       n_nodes, n_splits, ubatch.n_tokens);
    }
    const auto wp_gc_t0 = (wp_spine_stats || wp_spine_profile_trace || wp_spine_layer_profile || wp_draft_active || wp_step_stats)
        ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
    if (wp_spine_profile_trace && expert_dispatch != nullptr) {
        expert_dispatch->spine_profile_begin(wp_gc_t0);
    }
    if (wp_spine_layer_profile) {
        expert_dispatch->spine_layer_profile_begin(
            wp_spine_layer_profile_index, ubatch.n_tokens, wp_gc_t0);
        ggml_backend_sched_set_split_callback(
            sched_active, wp_spine_layer_profile_split_cb, expert_dispatch);
    }
    if (wp_ring_on) {
        wp_local_ring_provider->ring_commit(res, wp_ring_granted);   // this graph is about to run: queue its ring copies
    }
    const double dst_t_gc0 = dspark_step_timing() ? dspark_now_ms() : 0.0;
    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1, sched_active);
    if (dspark_step_timing()) {
        const double t1 = dspark_now_ms();
        const double t_b = graph_reusable ? dst_t_reuse : dst_t_built;
        const double t_p = graph_reusable ? dst_t_reuse : dst_t_pre_inputs;
        fprintf(stderr, "DSPARK_STEP_TIMING t=%.3f dt=%.3f %s ubatch n=%u embd=%d reused=%d | reuse_check=%.3f build=%.3f alloc=%.3f set_inputs=%.3f graph_compute_call=%.3f\n",
                dspark_rel_ms(t1), t1 - dst_t0, cparams.ctx_other != nullptr ? "drft" : "tgt", ubatch.n_tokens,
                (int) (ubatch.embd != nullptr), (int) graph_reusable,
                dst_t_reuse - dst_t0, graph_reusable ? 0.0 : t_b - dst_t_reuse, graph_reusable ? 0.0 : t_p - t_b,
                dst_t_inputs - dst_t_pre_inputs, t1 - dst_t_gc0);
    }
    if (wp_spine_layer_profile) {
        expert_dispatch->spine_layer_profile_end(std::chrono::steady_clock::now());
        ggml_backend_sched_set_split_callback(sched_active, nullptr, nullptr);
    }
    if (wp_spine_profile_trace) {
        const auto wp_gc_t1 = std::chrono::steady_clock::now();
        const uint64_t ns_graph = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(wp_gc_t1 - wp_gc_t0).count();
        const auto stats = expert_dispatch == nullptr
            ? pipe_expert_dispatcher::graph_dispatcher::spine_profile_stats{}
            : expert_dispatch->spine_profile_end(wp_gc_t1);
        wp_spine_profile_trace_write(ubatch.n_tokens, ns_graph, stats);
    }
    if (wp_spine_stats) {
        const uint64_t wp_call_ns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - wp_gc_t0).count();
        wp_gc_ns [wp_ph] += wp_call_ns;
        wp_gc_tok[wp_ph] += ubatch.n_tokens;
        ++wp_gc_n[wp_ph];
        if (wp_spine_each) {
            LLAMA_LOG_WARN("spine: gc_call %s n_tokens=%u %.3f ms (%.3f ms/tok)\n",
                           wp_ph_name[wp_ph],
                           ubatch.n_tokens, wp_call_ns / 1e6,
                           wp_call_ns / 1e6 / (double) std::max<uint32_t>(1, ubatch.n_tokens));
        }
        if ((wp_gc_n[0] + wp_gc_n[1] + wp_gc_n[2]) % 16 == 0) {
            for (int ph = 0; ph < 3; ++ph) {
                if (wp_gc_n[ph] == 0) {
                    continue;
                }
                LLAMA_LOG_WARN("spine: graph_compute %s n=%llu tok=%llu total=%.2f ms "
                               "mean=%.2f ms/call %.3f ms/tok\n",
                               wp_ph_name[ph],
                               (unsigned long long) wp_gc_n [ph],
                               (unsigned long long) wp_gc_tok[ph],
                               wp_gc_ns[ph] / 1e6,
                               wp_gc_ns[ph] / 1e6 / (double) wp_gc_n [ph],
                               wp_gc_ns[ph] / 1e6 / (double) std::max<uint64_t>(1, wp_gc_tok[ph]));
            }
        }
    }
    if (wp_draft_active) {
        const uint64_t wp_draft_call_ns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - wp_gc_t0).count();
        wp_draft_decode_ns += wp_draft_call_ns;
        ++wp_draft_n;

        if (wp_draft_n % 256 == 0) {
            uint64_t hits = 0, caps = 0, falls = 0, newkey = 0, lru = 0;
            bool have_counts = false;
            if (ggml_backend_cuda_wp_graph_counts != nullptr) {
                ggml_tensor * t_logits = res ? res->get_logits() : nullptr;
                ggml_backend_t backend_res = t_logits
                    ? ggml_backend_sched_get_tensor_backend(sched_active, t_logits) : nullptr;
                have_counts = backend_res != nullptr &&
                    ggml_backend_cuda_wp_graph_counts(backend_res, &caps, &hits, &falls, &newkey, &lru);
            }
            // Delta since the last banner, same idea as the "interval(...)" field
            // in the "wp hip-graphs" line (ggml-cuda.cu) -- tells us whether the
            // draft graph is actually being replayed, or capturing/falling back
            // on every call, without needing to isolate it from the pooled
            // process-wide counters that line prints.
            const uint64_t dhits  = have_counts ? hits  - wp_draft_hits_last  : 0;
            const uint64_t dcaps  = have_counts ? caps  - wp_draft_caps_last  : 0;
            const uint64_t dfalls = have_counts ? falls - wp_draft_falls_last : 0;
            if (have_counts) {
                wp_draft_hits_last  = hits;
                wp_draft_caps_last  = caps;
                wp_draft_falls_last = falls;
            }
            LLAMA_LOG_WARN("wp draft-stats: decode n=%llu total=%.2f ms mean=%.3f ms/call "
                           "hipgraph_delta(hits=%llu captures=%llu fallbacks=%llu)%s\n",
                           (unsigned long long) wp_draft_n,
                           wp_draft_decode_ns / 1e6,
                           wp_draft_decode_ns / 1e6 / (double) wp_draft_n,
                           (unsigned long long) dhits, (unsigned long long) dcaps,
                           (unsigned long long) dfalls,
                           have_counts ? "" : " (counters unavailable: non-CUDA/HIP backend)");
        }
    }
    if (wp_step_stats) {
        // SUM, not overwrite: llama_context::decode() resets this to 0 at
        // entry, and one decode() call can split into several ubatches
        // (each its own process_ubatch()/graph_compute()) -- a wide prefill
        // batch being the common case. A caller reading this after decode()
        // returns wants the total, not just the last ubatch's slice.
        wp_last_gc_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - wp_gc_t0).count();
    }
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        ret = status;
        return nullptr;
    }
    if (expert_dispatch && expert_dispatch->failed()) {
        const std::string message = expert_dispatch->failure_message();
        LLAMA_LOG_ERROR("%s: expert dispatch failed: %s\n", __func__, message.c_str());
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }

    // WP_QWEN4EXP_LAYER_CUT_TRACE diagnostic (default off, zero cost when
    // unset): whole-graph counterpart to process_ubatch_staged's per-stage
    // boundary trace, so the two are directly diffable against the same
    // prompt. qwen4exp's build_trunk_layer loop only populates
    // res->t_trace_layer_out when the env var is set AND the ubatch is small
    // (see the VRAM note there), so this is a no-op for every other arch/call.
    {
        static const bool wp_layer_cut_trace = [] {
            const char * e = getenv("WP_QWEN4EXP_LAYER_CUT_TRACE");
            return e != nullptr && e[0] == '1';
        }();
        if (wp_layer_cut_trace && !res->t_trace_layer_out.empty()) {
            ggml_backend_sched_synchronize(sched_active);
            std::vector<float> host;
            for (uint32_t il = 0; il < res->t_trace_layer_out.size(); ++il) {
                ggml_tensor * t = res->t_trace_layer_out[il];
                if (t == nullptr) {
                    continue;
                }
                const size_t n_elem = ggml_nelements(t);
                host.resize(n_elem);
                ggml_backend_tensor_get(t, host.data(), 0, n_elem * sizeof(float));
                double sum = 0.0;
                for (float v : host) {
                    sum += v;
                }
                LLAMA_LOG_WARN("layer_cut: wholegraph layer %u res_hc sum=%.6f n=%zu\n", il, sum, n_elem);
            }
            if (res->t_logits != nullptr) {
                const size_t n_elem = ggml_nelements(res->t_logits);
                host.resize(n_elem);
                ggml_backend_tensor_get(res->t_logits, host.data(), 0, n_elem * sizeof(float));
                double sum = 0.0;
                for (float v : host) {
                    sum += v;
                }
                LLAMA_LOG_WARN("layer_cut: wholegraph logits sum=%.6f n=%zu\n", sum, n_elem);
            }
        }
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

// WP_QWEN4EXP_LAYER_CUT (Stage 3) serial stage-list executor. Replaces only the
// execution decision at process_ubatch's graph_compute(res->get_gf(), ...) seam
// (plan item 5): each of the n_layer+1 stages is built and computed, in order,
// through the SAME sched/graph_compute path process_ubatch already uses, and
// fully completes (including the host readback below) before the next stage's
// model.build_graph() is even called. No second outstanding dispatch.
//
// Deviations from the plan, flagged here (see the Stage 3 summary for the full
// rationale on each):
//   - shared QSA/hybrid-memory/position/output-id inputs are rebuilt by every
//     stage's fresh llm_graph_context rather than cached once on the slot and
//     reused -- correctness-safe (same ubatch every time) but not the
//     "not rebound per stage" the plan asked for.
//   - the res_hc boundary between stages is a host round trip
//     (ggml_backend_tensor_get/set) through layer_cut_slot.boundary_host,
//     not an allocator-managed device ping-pong.
//   - non-terminal stages reuse one scratch llm_graph_result (reset each stage;
//     no attempt at graph reuse between stages); only the terminal stage reuses gf_res_prev,
//     so callers of process_ubatch keep reading the object they always have.
//   - graph_reserve() is untouched: it still reserves for the full 48-layer
//     shape, a safe superset of any single stage's footprint, rather than the
//     "max simultaneous stage" sizing item 5 describes.
llm_graph_result * llama_context::process_ubatch_staged(
        const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    // the staged walk reuses gf_res_prev, which belongs to slot 0 == `sched`
    sched_active = sched.get();

    const uint32_t n_layer = model.hparams.n_layer();

    // FIX 5 (adversarial review 2026-09-01): every early-failure return in
    // this function goes through this instead of a bare `return nullptr`, so
    // the slot never observably holds a stale res_terminal/cur from a walk
    // that didn't finish -- see llm_graph_stage_slot::failed's comment. reset()
    // runs first so a walk that fails before reaching the stage loop (e.g. the
    // mctx->apply() check below) still leaves the slot in a clean, explicitly-
    // invalid state rather than whatever the PREVIOUS successful walk left.
    layer_cut_slot.reset();
    layer_cut_slot.ubatch   = &ubatch;
    layer_cut_slot.mctx     = mctx;
    layer_cut_slot.n_stages = n_layer + 1; // + terminal head stage

    // Containment for the torn-recurrent-state gap (2026-09-01 review): set
    // true right before the FIRST call to graph_compute for any stage (below,
    // inside the loop) and never cleared for the rest of this walk. A failure
    // recorded through fail() while this is still false happened strictly
    // before any stage's graph_compute -- e.g. mctx->apply() or stage 0's own
    // build/alloc -- so nothing was written to persistent per-layer state and
    // no special cleanup is needed. Once true, fail() marks the slot
    // state_torn: see llm_graph_stage_slot::state_torn for why (per-layer
    // recurrent rollback is out of scope, so a partially-advanced token must
    // be treated as unrecoverable, not partially undone).
    bool computed_any = false;

    auto fail = [this, &computed_any]() -> llm_graph_result * {
        // The per-stage failed() check runs before the boundary readback sync
        // that used to provide this barrier. Synchronize before decode()'s
        // sequence removal so it cannot race in-flight writes.
        if (computed_any) {
            ggml_backend_sched_synchronize(sched.get());
        }
        layer_cut_slot.res_terminal = nullptr;
        layer_cut_slot.failed       = true;
        layer_cut_slot.state_torn   = computed_any;
        return nullptr;
    };

    // applied exactly once, before any stage graph is built -- the per-stage
    // graphs below only read the already-applied mctx, so recurrent/KV writes
    // (which live as nodes inside whichever single stage's graph owns them)
    // cannot be double-applied by re-entering apply() per stage (plan item 9).
    if (mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return fail();
    }

    // one line per staged ubatch: enough to attribute WHICH batches run staged
    // (a gate that cannot see its engagements in the log is not a gate)
    LLAMA_LOG_WARN("layer_cut: staged ubatch n_tokens=%u n_seqs=%u n_seq_tokens=%u gtype=%d\n",
                   ubatch.n_tokens, ubatch.n_seqs, ubatch.n_seq_tokens, (int) gtype);

    // FIX 6 (adversarial review 2026-09-01): one scratch llm_graph_result,
    // reset() and reused for every non-terminal stage, instead of 48 separate
    // ones all held alive until the loop ends -- only boundary_host (already
    // a small host buffer) needs to survive past the stage that produced it,
    // so there is nothing to gain from keeping 48 distinct llm_graph_result
    // objects (and their ctx_compute buffers) around at once.
    //
    // The original sin was 48 simultaneous full-size scratch objects. One
    // reused full-size object fixes that, and a provably sufficient budget is
    // safer than a tuned fraction that hard-aborts when a stage is wider than
    // average (stage 0 embedding+PLE, or full-attention layers with dispatch
    // custom ops).
    const int64_t stage_max_nodes = gf_res_prev->get_max_nodes();
    auto scratch_res = std::make_unique<llm_graph_result>(stage_max_nodes);

    llm_graph_result * res_terminal = nullptr;

    for (uint32_t stage_il = 0; stage_il <= n_layer; ++stage_il) {
        const bool is_terminal = (stage_il == n_layer);

        llm_graph_result * res;
        if (is_terminal) {
            // the terminal stage's result becomes process_ubatch's return value,
            // exactly as gf_res_prev does on the whole-graph path (plan item 6)
            res = gf_res_prev.get();
            res->reset();
        } else {
            scratch_res->reset();
            res = scratch_res.get();
        }

        auto gparams = graph_params(res, ubatch, mctx, gtype);
        gparams.layer_cut = true;
        gparams.stage_il  = (int32_t) stage_il;

        ggml_backend_sched_reset(sched.get());

        // matches process_ubatch's rebuild branch: re-set after every reset,
        // not just once, in case reset drops it
        ggml_backend_sched_eval_callback eval_cb = cparams.cb_eval;
        void * eval_cb_user_data = cparams.cb_eval_user_data;
        if (model.wp_pager) {
            eval_cb = wp::weight_pager_eval_cb;
            eval_cb_user_data = model.wp_pager.get();
        }
        wp_ced_nan_trace_install(eval_cb, eval_cb_user_data);
        ggml_backend_sched_set_eval_callback(sched.get(), eval_cb, eval_cb_user_data);

        ggml_cgraph * gf = model.build_graph(gparams);
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize stage %u graph\n", __func__, stage_il);
            ret = GGML_STATUS_FAILED;
            return fail();
        }

        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            LLAMA_LOG_ERROR("%s: ggml_backend_sched_alloc_graph returned false (stage %u)\n", __func__, stage_il);
            ret = GGML_STATUS_ALLOC_FAILED;
            return fail();
        }

        // the ordinary per-ubatch inputs (positions, masks, QSA, hybrid-memory
        // handles) this stage rebuilt for itself
        res->set_inputs(&ubatch);

        wp_input_hash_trace(this, gf, ubatch, false);

        // stage 0 builds its own input from the embedding and has no t_stage_in;
        // every later stage reads the previous stage's boundary here
        if (res->t_stage_in != nullptr) {
            GGML_ASSERT(!layer_cut_slot.boundary_host.empty() && "layer_cut boundary read before write");
            // FIX 2a (adversarial review 2026-09-01): ggml_backend_tensor_set
            // silently accepts an undersized write (it just copies `size`
            // bytes), so a shape mismatch between the producing stage's
            // t_stage_out and this stage's t_stage_in would leave the tensor's
            // tail uninitialized instead of failing loudly. Both are built
            // from the same [n_embd, hc, n_tokens] shape (qwen4exp.cpp), so
            // this should never fire -- assert it instead of trusting that.
            GGML_ASSERT(layer_cut_slot.boundary_host.size() == (size_t) ggml_nelements(res->t_stage_in) &&
                    "layer_cut boundary size does not match this stage's t_stage_in");
            ggml_backend_tensor_set(res->t_stage_in, layer_cut_slot.boundary_host.data(),
                    0, layer_cut_slot.boundary_host.size() * sizeof(float));
        }

        // FIX 1 (adversarial review 2026-09-01, highest priority): symmetric
        // with the whole-graph path's hint immediately before ITS
        // graph_compute (above, in process_ubatch). Staged mode has 49
        // graph_compute calls per token instead of one; without a hint before
        // EVERY one of them, the CUDA graph-capture layer's prefill-shape
        // heuristic keeps reading whatever the last unrelated decode step (or
        // stage) left behind -- typically 1 -- and mis-keys its capture
        // cache for the rest of the process (measured: sustained 35% decode
        // regression after any staged prefill, plus fallback-kernel
        // acceptance drift). ubatch.n_tokens is identical across all 49
        // stages, so this is cheap and correct to repeat every iteration.
        if (ggml_cuda_wp_set_ubatch_width_hint) {
            ggml_cuda_wp_set_ubatch_width_hint((int32_t) ubatch.n_tokens);
        }

        // Containment for the torn-recurrent-state gap: from this point on
        // (this stage's graph_compute may write persistent per-layer conv/SSM
        // state), any failure -- this stage's own compute, a later stage's
        // build/alloc/compute, or a dispatch failure caught after this
        // compute -- must be treated as leaving torn per-layer state. Set
        // BEFORE the call, not after, so even a failure inside graph_compute
        // itself is covered (we cannot know how much of that stage's graph
        // executed before it errored).
        computed_any = true;

        const auto status = graph_compute(gf, ubatch.n_tokens > 1);
        if (status != GGML_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: failed to compute stage %u graph, status: %d\n", __func__, stage_il, status);
            ret = status;
            return fail();
        }

        // FIX 4 (adversarial review 2026-09-01): check per stage, not just
        // once after the loop -- otherwise a worker timeout on, say, stage 5
        // silently burns 43 more stage computes (each paying its own RPC
        // round trip) before process_ubatch_staged ever reports the failure.
        if (expert_dispatch && expert_dispatch->failed()) {
            const std::string message = expert_dispatch->failure_message();
            LLAMA_LOG_ERROR("%s: expert dispatch failed at stage %u: %s\n", __func__, stage_il, message.c_str());
            ret = GGML_STATUS_FAILED;
            return fail();
        }

        // capture the boundary this stage produced, for the next stage to read;
        // this and the tensor_set above are the whole cross-stage handoff -- no
        // intermediate stage's activations are retained beyond this one copy
        if (res->t_stage_out != nullptr) {
            ggml_backend_sched_synchronize(sched.get());
            const size_t n_elem = ggml_nelements(res->t_stage_out);
            layer_cut_slot.boundary_host.resize(n_elem);
            ggml_backend_tensor_get(res->t_stage_out, layer_cut_slot.boundary_host.data(), 0, n_elem * sizeof(float));

            // plan item 7: hooks only, the identity gate itself is the controller's
            // job. A running sum is not a real hash, but it is cheap and enough to
            // catch a stage boundary going NaN/zero/wildly-off during bring-up.
            static const bool wp_layer_cut_trace = [] {
                const char * e = getenv("WP_QWEN4EXP_LAYER_CUT_TRACE");
                return e != nullptr && e[0] == '1';
            }();
            if (wp_layer_cut_trace) {
                double sum = 0.0;
                for (float v : layer_cut_slot.boundary_host) {
                    sum += v;
                }
                LLAMA_LOG_WARN("layer_cut: stage %u boundary sum=%.6f n=%zu\n", stage_il, sum, n_elem);
            }
        }

        layer_cut_slot.cur = stage_il + 1;

        if (is_terminal) {
            res_terminal = res;
        }
    }

    // WP_QWEN4EXP_LAYER_CUT_TRACE endpoint check, matching the whole-graph
    // path's logits print (llama_context::process_ubatch) for a direct diff.
    // The terminal stage has no t_stage_out (nothing downstream reads its
    // res_hc further), so unlike every other stage, nothing has synchronized
    // its compute yet -- do that first.
    {
        static const bool wp_layer_cut_trace = [] {
            const char * e = getenv("WP_QWEN4EXP_LAYER_CUT_TRACE");
            return e != nullptr && e[0] == '1';
        }();
        if (wp_layer_cut_trace && res_terminal != nullptr && res_terminal->t_logits != nullptr) {
            ggml_backend_sched_synchronize(sched.get());
            const size_t n_elem = ggml_nelements(res_terminal->t_logits);
            std::vector<float> host(n_elem);
            ggml_backend_tensor_get(res_terminal->t_logits, host.data(), 0, n_elem * sizeof(float));
            double sum = 0.0;
            for (float v : host) {
                sum += v;
            }
            LLAMA_LOG_WARN("layer_cut: stage logits sum=%.6f n=%zu\n", sum, n_elem);
        }
    }

    layer_cut_slot.res_terminal = res_terminal;

    ret = GGML_STATUS_SUCCESS;

    return res_terminal;
}

// fork: the embd row width of a decode batch. Upstream picks one width per context
// (llama_batch_ext_select_n_embd_inp); the fork's width also depends on whether the batch
// carries token ids. The history of each gate is kept below.
//
// *** STOPGAP, NOT THE INTENDED DESIGN. READ THIS BEFORE CHANGING IT. ***
//
// DSPARK IS SUPPOSED TO RUN ON FOUR 4096-WIDE STREAMS. n_embd_out() is exactly
// that: deepseek4.cpp:130 sets n_embd_out_impl = dsv4_hc_mult * n_embd
// = 4 * 4096 = 16384. Including LLAMA_CONTEXT_TYPE_DSPARK below (the state this
// fork shipped, and DELIBERATE -- we diverged from upstream, which gates on MTP
// alone, precisely because upstream was not faithful to real DSpark) is the
// CORRECT INTENT. Narrowing the reader to 4096 -- which is what excluding DSPARK
// does -- hard-codes a ONE-STREAM DSpark and is wrong as a design.
//
// THE ACTUAL DEFECT IS UPSTREAM OF HERE: the 4-stream path is NOT WIRED.
//   source  llama_get_embeddings_nextn -> ctx->n_embd_nextn = 4096  (ONE stream)
//   writer  speculative.cpp:1123  memcpy n_chunk * n_embd_dec (4096), contiguous
//   alloc   speculative.cpp:1001  llama_batch_init(n_batch, n_embd_dec=4096)
// The encoder emits one stream and the writer lays rows down back-to-back at
// 4096. MEASURED CONSEQUENCE: because batch_inject is decoded one chunk at a
// time with n_chunk <= n_ubatch, split_simple always yields idxs = 0..n_chunk-1,
// so ubatch_add's copy is contiguous from offset 0 at EITHER stride and the graph
// sees the SAME 4096-wide bytes both ways. Verified by A/B: 4 arms, acceptance
// byte-identical at 0.57616 (87/151, mean len 1.98) with the toggle on and off.
// So DSpark currently runs on 1 of its 4 streams REGARDLESS of this condition --
// consistent with mean accepted len ~2.0 against a trained block size of 5.
//
// WHY THIS LINE IS CURRENTLY MTP-ONLY ANYWAY: with the writer supplying only
// 4096, the 16384 stride reads past the end of batch_inject's embd buffer once
// n_chunk > 512 (alloc 2048*4096*4 = 32 MiB; row 512 starts at 512*16384*4 =
// exactly 32 MiB) -> SIGSEGV at idxs[i]==512, which is what killed n_ubatch=1024.
// n_ubatch=512 masked it for a year by capping the chunk one row inside the cliff.
//
// THE REAL FIX (not yet done): make the encoder produce all 4 streams and widen
// speculative.cpp:1001/1123 to n_embd_out(), then restore DSPARK here permanently.
// Do NOT "fix" a future OOB by narrowing this again.
// WP_DSPARK_MTP_EMBD=1 restores the PRE-FIX behaviour (DSPARK included above) so the
// two can be A/B'd in one harness run with NO REBUILD between arms -- one variable.
// WHY THIS TOGGLE EXISTS: after the fix, draft acceptance fell to 0.576/0.627 with
// mean len ~2.0, BELOW THE ENTIRE HISTORICAL RECORD (0.799-0.988, mean len 3.5-5.9).
// That is the OPPOSITE of what the fix predicts -- the old path was supposedly reading
// past the buffer, which should have produced WORSE drafts, not better. Either the
// prompt change explains it, or the 16384 stride is INTENTIONAL (the DSpark decoder
// consuming hc_mult=4 rows per step), in which case the allocation+writer are the
// broken pair and should be 4x wider instead. Do not resolve this by argument.
// Default (unset) = FIXED behaviour, which is also the only one that does not segfault
// at n_ubatch > 512.
// *** 2026-08-04 EVENING: DSPARK NOW TAKES n_embd_out PERMANENTLY. ***
// The segfault this stopgap was avoiding was never in this condition -- it was that
// common/speculative.cpp allocated batch_inject at n_embd (4096) while the nextn
// buffer's rows are n_embd_out (16384 = hc_mult*n_embd), so a chunk > 512 tokens
// overran the allocation. That is now fixed at source (n_embd_nextn), so excluding
// DSPARK here is no longer necessary -- and it was actively harmful: it fed the
// draft head ONE of its four Manifold-Constrained Hyper-Connection streams, which
// is what dropped acceptance to 0.576-0.627 / mean len ~2.0 against a historical
// 0.799-0.988 / 3.5-5.9. DSpark is SUPPOSED to run on four 4096-wide streams.
// WP_DSPARK_MTP_EMBD=0 restores the narrowed behaviour for A/B only.
// MAD-LAB 2026-09-07 / upstream ggml-org#27310: DFlash embd batches carry the raw
// target features at the ENCODER INPUT width, because the encoder is fused into the
// injection graph (src/models/dflash.cpp, graph<false>).
//
// Upstream's condition is just `arch == DFLASH && batch_inp.embd`. That is too wide
// for this fork, which has two more kinds of DFlash embd batch, and both must keep
// their existing width:
//   * a DSpark services-mode DRAFT batch carries embd (precomputed token embeddings,
//     n_embd_inp() wide) AND token ids -- hence `!batch_inp.token`, the same guard
//     graph<false> uses to pick its injection branch;
//   * the DS4 in-model DSpark head (arch DFLASH, dsv4_hc_mult > 0) runs graph_dsv4,
//     which deliberately keeps the SPLIT-encoder contract and is handed an
//     already-encoded n_embd_out()-wide row -- hence `dsv4_hc_mult == 0`.
// The three gates (here, graph<false>'s branch, and speculative.cpp's n_embd_inject)
// are the same predicate written three times; keep them in step.
//
// This is checked BEFORE mtp_embd: an in-model DSpark ctx is LLAMA_CONTEXT_TYPE_DSPARK
// and would otherwise be captured by mtp_embd first, but dsv4_hc_mult > 0 excludes it
// here anyway, so the two are disjoint by construction.
static size_t llama_fork_n_embd(const llama_cparams & cparams, const llama_model & model, bool has_token) {
    static const bool s_dspark_mtp_embd = [](){
        const char * e = std::getenv("WP_DSPARK_MTP_EMBD");
        return e == nullptr || e[0] != '0';   // default ON
    }();

    const auto & hparams = model.hparams;

    if (model.arch == LLM_ARCH_DFLASH && !has_token && hparams.dsv4_hc_mult == 0) {
        return hparams.n_embd_inp_enc();
    }
    // WP_DSPARK_FUSED_ENC: DS4.1 injection batches carry the raw concatenated taps
    if (!has_token && llama_model_dspark_fused_enc(&model)) {
        return hparams.n_embd_inp_enc();
    }
    if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP ||
            (s_dspark_mtp_embd && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DSPARK)) {
        return hparams.n_embd_out();
    }
    return hparams.n_embd_inp();
}

static size_t llama_batch_fork_n_embd(const llama_context & ctx, const llama_batch_ext & batch) {
    bool has_token = false;
    for (const auto & tok : batch.tokens) {
        has_token = has_token || tok.id != LLAMA_TOKEN_NULL;
    }
    return llama_fork_n_embd(ctx.get_cparams(), ctx.get_model(), has_token);
}

int llama_context::encode(const llama_batch_ext & batch_inp, bool sparse_outputs) {
    wp_argmax_valid        = false;
    wp_topk_valid          = false;
    wp_lazy_logits.pending = false;
    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    // Cross-host tensor parallelism: mirror this batch to the follower rank BEFORE anything is
    // derived from it. The follower runs the identical batch through the identical batch allocator
    // and ubatch split, so the two ranks' graphs - and therefore their per-layer reduce exchanges -
    // line up without the split itself ever going on the wire. A leader whose peer is gone fails
    // the batch here rather than blocking on the first reduce.
    if (tp_is_leader() && !tp_mirror_batch(batch_inp, true)) {
        return -1;
    }

    const auto & hparams = model.hparams;

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != hparams.n_embd_inp_enc()) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the encoder input %u\n",
                __func__, batch_inp.n_embd, hparams.n_embd_inp_enc());
        return -1;
    }

    if (!batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0) {
        LLAMA_LOG_ERROR("%s: embd row batches are not supported by encode\n", __func__);
        return -1;
    }

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_vocab = model.vocab.n_tokens();

    // note: during encode, we skip position continuity checks and output all tokens
    //       a decoder without memory (see decode()) outputs the marked tokens, unless it extracts embeddings
    if (!balloc->init(batch_inp, model.vocab, memory || cparams.embeddings)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    if (n_tokens > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: the encoder reads the batch in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens, cparams.n_ubatch);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    sched_reserve();

    n_queued_tokens += n_tokens;

    // Encoder outputs are the rows that actually produce logits, not every
    // token in the ubatch. Passing n_tokens here used to allocate
    // n_vocab*n_ubatch of pinned host logits on every DSpark encode.
    // fork: sparse encoder outputs are only honoured for a llama_batch that carried logits
    // (sparse_outputs, set by the compat wrapper); llama_batch_ext callers get the rows the
    // batch allocator marks as outputs, as upstream
    uint32_t n_enc_outputs = balloc->get_n_outputs();
    if (sparse_outputs) {
        n_enc_outputs = 0;
        for (uint32_t i = 0; i < n_tokens; ++i) {
            n_enc_outputs += batch_inp.tokens[i].output;
        }
        if (n_enc_outputs == 0) {
            n_enc_outputs = 1;
        }
    }

    // reserve output buffer
    if (output_reserve(n_enc_outputs) < n_enc_outputs) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_enc_outputs);
        return -2;
    };

    if (sparse_outputs) {
        uint32_t o = 0;
        for (uint32_t i = 0; i < n_tokens; ++i) {
            if (batch_inp.tokens[i].output && o < n_enc_outputs) {
                output_ids[o++] = (int32_t) i;
            }
        }
        n_outputs = o;
    } else {
        const auto & out_ids = balloc->get_out_ids();
        for (uint32_t i = 0; i < n_enc_outputs; ++i) {
            output_ids[out_ids[i]] = i;
        }

        n_outputs = n_enc_outputs;
    }

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    // Cross-host TP: see the note in decode() -- a follower rank owns no rows of the LM head,
    // so its logits/embeddings tensors are slices of world devices it does not have, and it has
    // no consumer for either. Skip the readback; n_outputs is left alone so the graph stays in
    // lockstep with the leader.
    const bool tp_skip_output_readback = tp_is_follower();

    // extract logits
    if (logits.data && t_logits && !tp_skip_output_readback) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched_cur(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        const int64_t n_graph_rows = t_logits->ne[1];
        const int64_t n_copy = std::min<int64_t>({ (int64_t) n_enc_outputs, n_graph_rows,
                n_vocab > 0 ? (int64_t) (logits.size / (size_t) n_vocab) : 0 });
        if (n_copy > 0) {
            ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_copy*n_vocab*sizeof(float));
        }
    }

    // extract embeddings
    if (embd.data && t_embd && !tp_skip_output_readback) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched_cur(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_outputs*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_outputs*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched_cur(), t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        // MAD-LAB: use the width produced by this graph, not a model-wide width.
        GGML_ASSERT(t_h_nextn->ne[0] <= UINT32_MAX);
        n_embd_nextn = t_h_nextn->ne[0];
        GGML_ASSERT(n_embd_nextn > 0);
        const int64_t n_rows_h = ggml_nrows(t_h_nextn);
        GGML_ASSERT(n_rows_h*n_embd_nextn <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_rows_h*n_embd_nextn*sizeof(float));
    }

    // TODO: hacky solution
    if (model.arch == LLM_ARCH_T5 && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

template<typename T>
static void copy_tensor_async_rows(
    const std::vector<ggml_tensor *> & tensors,
    const buffer_view<T> & dst,
    size_t stride,
    uint32_t row_offset,
    ggml_backend_sched_t sched,
    std::vector<uint32_t> * counts = nullptr) {
    if (!dst.has_data()) {
        return;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * tensor = tensors[i];
        if (tensor == nullptr) {
            continue;
        }

        const uint32_t row = row_offset + i;
        const size_t n_elements = ggml_nelements(tensor);
        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampling tensor must be contiguous for async copy");
        GGML_ASSERT(n_elements <= stride);
        GGML_ASSERT((size_t) row * stride + n_elements <= dst.size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        T * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        if (counts) {
            GGML_ASSERT(row < counts->size());
            (*counts)[row] = n_elements;
        }
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

int llama_context::decode(const llama_batch_ext & batch_inp) {
    const ggml_host_phase_scope host_phase_decode(GGML_HOST_PHASE_DECODE);
    wp_argmax_valid        = false;
    wp_topk_valid          = false;
    wp_lazy_logits.pending = false;
    // WP_STEP_STATS=1: reset the per-decode-call graph_compute accumulator
    // (see wp_last_graph_compute_ns() in llama-context.h) so process_ubatch()
    // below can SUM across every ubatch this call splits into (a wide
    // prefill batch is multiple ubatches/graph_computes per one decode()
    // call) instead of a caller only ever seeing the last one. Cached
    // getenv, same footprint as the other WP_* toggles in this function.
    {
        static const char * wp_step_env   = getenv("WP_STEP_STATS");
        static const bool   wp_step_stats = wp_step_env != nullptr && wp_step_env[0] == '1';
        if (wp_step_stats) {
            wp_last_gc_ns = 0;
        }
    }

    // The draft-mtp prefill pipeline issues back-to-back decodes on this context without
    // reading outputs in between, so set_input() for this call would overwrite input tensors
    // (positions, masks, paged block tables / context_lens) of the previous, possibly still
    // queued graph. Drain this context's own work first; the target keeps overlapping.
    if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        synchronize();
    }

    // every host->device upload of this decode (paged block tables in the memory apply, the
    // inputs, the scheduler's split inputs) is staged on this context's stream; see
    // wp_input_async_scope
    const wp_input_async_scope input_async_decode(backends, input_async_eligible());

    // draft-mtp: embd_state rows from the target's VRAM stage for this call only
    struct embd_state_dev_scope {
        bool on;
        embd_state_dev_scope(ggml_tensor * src, int32_t shift) : on(src != nullptr) {
            if (on) {
                llm_graph_set_embd_state_device(src, shift);
            }
        }
        ~embd_state_dev_scope() {
            if (on) {
                llm_graph_set_embd_state_device(nullptr, 0);
            }
        }
    } embd_state_dev(embd_state_dev_src, embd_state_dev_shift);
    embd_state_dev_src = nullptr;
    double dst_tl = dspark_step_timing() ? dspark_now_ms() : 0.0;   // DSPARK_STEP_TIMING phase clock

    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    // Cross-host tensor parallelism: mirror this batch to the follower rank BEFORE anything is
    // derived from it. The follower runs the identical batch through the identical batch allocator
    // and ubatch split, so the two ranks' graphs - and therefore their per-layer reduce exchanges -
    // line up without the split itself ever going on the wire. A leader whose peer is gone fails
    // the batch here rather than blocking on the first reduce.
    if (tp_is_leader() && !tp_mirror_batch(batch_inp, false)) {
        return -1;
    }

    // fork: besides upstream's per-context width, accept the fork's per-batch embd width
    // (DSpark n_embd_out rows, DFlash encoder-width injection; see llama_batch_fork_n_embd)
    if (batch_inp.n_embd > 0 && batch_inp.n_embd != batch_inp.n_embd_inp &&
            batch_inp.n_embd != llama_batch_fork_n_embd(*this, batch_inp)) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the decoder input %zu\n",
                __func__, batch_inp.n_embd, batch_inp.n_embd_inp);
        return -1;
    }

    const bool has_embd_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0;
    if (has_embd_row && !supports_embd_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read embd rows (needs a DFlash/DSpark decoder and a layer input device buffer in ctx_other)\n", __func__);
        return -1;
    }

    const bool has_state_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].state_row >= 0;
    if (has_state_row && !supports_state_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read state rows (needs an MTP context and an h_nextn device buffer in ctx_state_src)\n", __func__);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();

    // when computing embeddings, all tokens are output -- unless the caller opted into
    // sparse outputs (system1-rows), in which case only the flagged rows are output
    // (a llama_batch without logits is marked all-output by the compat wrapper)
    const bool output_all   = cparams.embeddings &&
                               !(cparams.embd_sparse_outputs &&
                                 cparams.pooling_type == LLAMA_POOLING_TYPE_NONE);
    // non-causal attention needs the whole sequence in one ubatch
    const bool embd_all     = output_all || !cparams.causal_attn;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    // embedding contexts output every token even when no token is explicitly marked as output
    if (has_samplers) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (const auto & tok : batch_inp.tokens) {
            if (!output_all && !tok.output) {
                continue;
            }

            for (auto seq_id : tok.seq_ids) {
                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    continue;
                }

                seq_output_count[seq_id]++;
                auto sampler = sampling.samplers.find(seq_id);
                if (sampler != sampling.samplers.end() &&
                        seq_output_count[seq_id] > (int32_t) cparams.n_outputs_max_per_seq) {
                    LLAMA_LOG_ERROR("%s: backend sampling supports at most %u outputs per sequence "
                            "(seq_id %d had %d)\n", __func__, cparams.n_outputs_max_per_seq,
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    dspark_phase("decode.entry+samplers-check", dst_tl);
    if (!balloc->init(batch_inp, vocab, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }
    dspark_phase("decode.balloc_init", dst_tl);

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    GGML_ASSERT(n_tokens_all <= cparams.n_batch);

    GGML_ASSERT((cparams.causal_attn || cparams.n_ubatch >= n_tokens_all) && "non-causal attention requires n_ubatch >= n_tokens");

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();
    dspark_phase("decode.embd_seq_sync", dst_tl);

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    output_swaps.clear();
    embd_batch_idxs.clear();

    ggml_backend_t overlap_meta = nullptr;
    for (ggml_backend_t backend : backend_ptrs) {
        if (ggml_backend_is_meta(backend) && ggml_backend_meta_overlap_enabled(backend)) {
            overlap_meta = backend;
            break;
        }
    }
    static const bool overlap_layer_cut_env = [] {
        const char * e = getenv("WP_QWEN4EXP_LAYER_CUT");
        return e != nullptr && e[0] == '1';
    }();
    // Shard tensor parallelism (no meta device, LLAMA_TP_ROLLING=1): the segment-interleaved
    // rolling loop below. The same gates as the meta overlap apply.
    const bool tp_shard_rolling = overlap_meta == nullptr && tp_rolling_enabled() &&
        model.hparams.tp_world > 1 && !cparams.pipeline_parallel && !model.no_alloc() &&
        !llm_arch_is_recurrent(model.arch) && !is_draft_ctx(cparams) && !overlap_layer_cut_env;
    const meta_overlap_mode overlap_mode = overlap_meta != nullptr
        ? meta_overlap_scheduling_mode()
        : (tp_shard_rolling ? meta_overlap_mode::rolling : meta_overlap_mode::disabled);
    // A draft context (MTP/DFlash sidecar, n_ubatch of a few tokens) can never
    // overlap; do not validate the split against it or it warns every decode.
    const uint32_t validated_overlap_split = overlap_mode != meta_overlap_mode::disabled && !is_draft_ctx(cparams)
        ? (overlap_meta != nullptr ? meta_overlap_split_factor(cparams.n_ubatch) : tp_rolling_split_factor(cparams.n_ubatch))
        : 1;
    const uint32_t overlap_split = validated_overlap_split > 1 ? validated_overlap_split : 1;
    // Short decode/verify batch (n_tokens < n_ubatch). The memory splitter (split_equal) fills
    // sub-batches round-robin across sequences, and keeps a sequence's trailing (1 + n_rs_seq)
    // rollback tokens together only when the sub-batch is larger than that tail (its hard
    // GGML_ASSERT(n_ubatch > n_keep_tail)). So the overlap sub-batch is
    // max(longest sequence, rollback tail + 1). With a rollback tail (n_rs_seq > 0) that makes
    // each sub-batch hold WHOLE sequences, so a sequence's rollback snapshots never straddle the
    // A/B boundary. Without one (n_rs_seq == 0) split_equal round-robins the sequences, which is
    // the same same-sequence-across-slots shape prefill already runs. Needs >= 2 sequences.
    uint32_t overlap_decode_ubatch = 0;
    bool overlap_decode_batch = false;
    const bool overlap_decode_enabled = overlap_meta != nullptr ? meta_overlap_decode_enabled() : tp_rolling_decode_enabled();
    if (overlap_decode_enabled && overlap_split > 1 &&
            n_tokens_all < cparams.n_ubatch && n_tokens_all <= k_meta_overlap_decode_max_tokens) {
        const llama_batch & b = balloc->get_batch();
        std::map<llama_seq_id, uint32_t> per_seq;
        for (uint32_t i = 0; i < n_tokens_all; ++i) {
            per_seq[b.seq_id[i][0]]++;
        }
        uint32_t max_seq_tokens = 0;
        for (const auto & kv : per_seq) {
            max_seq_tokens = std::max(max_seq_tokens, kv.second);
        }
        const uint32_t keep_tail = cparams.n_rs_seq > 0 ? cparams.n_rs_seq + 1 : 0;
        overlap_decode_ubatch = std::max(max_seq_tokens, keep_tail + 1);
        // n_tokens > overlap_decode_ubatch implies >= 2 sub-batches: a sub-batch never exceeds it.
        overlap_decode_batch = per_seq.size() >= k_meta_overlap_min_subbatches &&
            n_tokens_all > overlap_decode_ubatch;
        static bool warned_single_seq = false;
        if (!overlap_decode_batch && !warned_single_seq) {
            warned_single_seq = true;
            LLAMA_LOG_INFO("%s: GGML_META_OVERLAP_DECODE=1: batch of %u tokens over %zu sequence(s) cannot be "
                           "split on sequence boundaries (rollback tail %u); no decode overlap\n",
                           __func__, n_tokens_all, per_seq.size(), keep_tail);
        }
    }
    const bool overlap_split_changed = sched_overlap_split != overlap_split;
    if (overlap_split_changed && overlap_split > 1) {
        LLAMA_LOG_INFO("%s: meta overlap split=%u, n_ubatch=%u, sub-batch=%u\n",
                       __func__, overlap_split, cparams.n_ubatch, cparams.n_ubatch / overlap_split);
    }
    sched_overlap_split = overlap_split;
    // Shard TP prefill: two full sub-batches are enough (the segment loop needs a pair).
    const bool tp_shard_prefill = tp_shard_rolling && overlap_split > 1 &&
        n_tokens_all >= 2 * (cparams.n_ubatch / overlap_split);
    const bool overlap_candidate = (overlap_meta != nullptr || tp_shard_rolling) &&
        overlap_mode != meta_overlap_mode::disabled &&
        !cparams.pipeline_parallel &&
        !model.no_alloc() &&
        !llm_arch_is_recurrent(model.arch) &&
        !is_draft_ctx(cparams) &&
        !overlap_layer_cut_env &&
        (n_tokens_all >= cparams.n_ubatch || tp_shard_prefill || overlap_decode_batch) &&
        validated_overlap_split > 1;
    // The overlap toggling on or off, or changing its split, does NOT
    // invalidate the reservation: it is sized for the full n_ubatch either
    // way (see llama-context.h). Forcing a re-reserve here cost a full
    // sched teardown/rebuild twice per served request.
    sched_reserve();
    dspark_phase("decode.overlap_plan+sched_reserve", dst_tl);

    bool did_optimize = false;

    // handle any pending shifts/copies
    memory_update(false);
    dspark_phase("decode.memory_update(pending shifts/copies/seq_rm)", dst_tl);

    llama_memory_context_ptr mctx;

    const bool overlap_active = overlap_candidate;
    // Full-width batches split n_ubatch; a short decode batch uses the sequence-aligned size above.
    const uint32_t memory_ubatch = !overlap_active ? cparams.n_ubatch
        : (n_tokens_all >= cparams.n_ubatch || tp_shard_prefill) ? cparams.n_ubatch / overlap_split
        : overlap_decode_ubatch;

    if (overlap_active && !sched_overlap) {
        const size_t max_nodes = gf_res_prev->get_max_nodes();
        sched_overlap.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
                                                   max_nodes, sched_rolling_parallel, cparams.op_offload));
        gf_res_overlap.reset(new llm_graph_result(max_nodes));
    }
    // Shard TP rolling with more than two slots: one more scheduler + result per extra slot.
    if (overlap_active && tp_shard_rolling) {
        const size_t max_nodes = gf_res_prev->get_max_nodes();
        while (sched_tp_extra.size() + 2 < tp_rolling_slots()) {
            sched_tp_extra.emplace_back(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
                                                               max_nodes, sched_rolling_parallel, cparams.op_offload));
            gf_res_tp_extra.emplace_back(new llm_graph_result(max_nodes));
        }
    }


    while (true) {
        mctx = memory->init_batch(*balloc, memory_ubatch, embd_all);
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        if (memory_update(true)) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }
    dspark_phase("decode.memory init_batch (ubatch split + kv slot find)", dst_tl);

    // RDNA4_INKLING_FAST (IKF_GPU_ARGMAX): the engine's ids and held logits of the previous call stop being readable
    if (inkling_fast) {
        inkling_fast->begin_decode();
    }

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    };
    dspark_phase("decode.output_reserve", dst_tl);

    // RDNA4_INKLING_FAST: the dedicated engine replaces the ggml graph (single sequence, token input).
    // The ggml memory was initialized above (init_batch + apply per ubatch) so positions stay tracked.
    if (inkling_fast) {
        const auto & out_ids = balloc->get_out_ids();
        for (int64_t i = 0; i < (int64_t) n_outputs_all; ++i) {
            output_ids[out_ids[i]] = i;
        }
        dspark_phase("inkling.output_ids", dst_tl);

        // layer-input taps (DSpark): the same buffers and row layout as extract_layer_inputs() / set_layer_inp_dev
        // (host: embd_layer_inp[lid] rows in batch order; device: layer_inp_dev, column block per enabled id).
        llama_inkling_taps taps;
        const bool dev_taps = cparams.embeddings_layer_inp_dev;
        for (uint32_t lid = 0; lid < cparams.embeddings_layer_inp.size(); ++lid) {
            if (!cparams.embeddings_layer_inp[lid]) {
                continue;
            }
            taps.ids.push_back(lid);
            if (!dev_taps) {
                if (!embd_layer_inp[lid].has_data()) {
                    LLAMA_LOG_ERROR("%s: layer input buffer %u not allocated\n", __func__, lid);
                    return -2;
                }
                taps.host.push_back(embd_layer_inp[lid].data);
            }
        }
        if (dev_taps && !taps.ids.empty()) {
            if (!layer_inp_dev) {
                LLAMA_LOG_ERROR("%s: layer input device buffer not allocated\n", __func__);
                return -2;
            }
            taps.dev = (float *) layer_inp_dev->data;
            // do not overwrite rows the reader (drafter) has not consumed yet: the engine writes from the host
            if (ev_layer_inp_read && ev_layer_inp_read_recorded) {
                ggml_backend_event_synchronize(ev_layer_inp_read.get());
            }
        }
        const bool use_taps = !taps.ids.empty();
        dspark_phase("inkling.taps_setup (ev wait on drafter read)", dst_tl);

        int64_t out_prev = 0;
        int64_t tok_prev = 0;   // batch offset of the ubatch (host rows); device rows use batch_idxs as the graph does
        llama_memory_context_i * m = mctx.get();
        do {
            const llama_ubatch ub = m->get_ubatch();
            if (ub.embd != nullptr || ub.token == nullptr) {
                LLAMA_LOG_ERROR("%s: RDNA4_INKLING_FAST supports token batches only\n", __func__);
                return -1;
            }

            std::vector<uint32_t> out_tok;
            for (uint32_t i = 0; i < ub.n_tokens; ++i) {
                if (n_outputs_all == n_tokens_all || ub.output[i]) {
                    out_tok.push_back(i);
                }
            }

            if (use_taps) {
                taps.rows.resize(ub.n_tokens);
                for (uint32_t i = 0; i < ub.n_tokens; ++i) {
                    taps.rows[i] = dev_taps && ub.data && ub.data->batch_idxs.size() == ub.n_tokens
                        ? (int64_t) ub.data->batch_idxs[i]
                        : tok_prev + (int64_t) i;
                }
            }
            dspark_phase("inkling.ub_prep (out_tok, tap rows)", dst_tl);

            if (!m->apply()) {
                LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
                return -2;
            }
            dspark_phase("inkling.mem_apply (memory ctx apply)", dst_tl);
            if (!inkling_fast->decode(ub, out_tok, logits.data, vocab.n_tokens(), out_prev, use_taps ? &taps : nullptr)) {
                LLAMA_LOG_ERROR("%s: inkling fast engine decode returned false (ubatch n_tokens %u, outputs %zu) at %s:%d\n",
                                __func__, ub.n_tokens, out_tok.size(), __FILE__, __LINE__);
                return -2;
            }
            dspark_phase("inkling_fast->decode (engine call, incl. pre-chunk work)", dst_tl);
            // IKF_TAP_TRACE=1: L2 norm of the first and last tap row the engine just wrote (host taps), per ubatch
            if (use_taps && !dev_taps && std::getenv("IKF_TAP_TRACE")) {
                for (size_t j = 0; j < taps.ids.size(); ++j) {
                    double n0 = 0.0, n1 = 0.0;
                    const int64_t r0 = taps.rows[0], r1 = taps.rows[ub.n_tokens - 1];
                    for (int64_t k = 0; k < model.hparams.n_embd; ++k) {
                        n0 += (double) taps.host[j][r0 * model.hparams.n_embd + k] * taps.host[j][r0 * model.hparams.n_embd + k];
                        n1 += (double) taps.host[j][r1 * model.hparams.n_embd + k] * taps.host[j][r1 * model.hparams.n_embd + k];
                    }
                    fprintf(stderr, "IKF_TAP_TRACE n_tokens=%u lid=%u row0=%lld norm=%.4g row_last=%lld norm=%.4g ptr=%p\n",
                            ub.n_tokens, taps.ids[j], (long long) r0, std::sqrt(n0), (long long) r1, std::sqrt(n1), (void *) taps.host[j]);
                }
            }
            out_prev += (int64_t) out_tok.size();
            tok_prev += (int64_t) ub.n_tokens;
            dspark_phase("inkling.ub_post (IKF_TAP_TRACE/accounting)", dst_tl);
        } while (m->next());
        dspark_phase("inkling.m->next", dst_tl);

        if (use_taps && dev_taps && layer_inp_dev && ev_layer_inp_written) {
            ggml_backend_event_record(ev_layer_inp_written.get(), layer_inp_backend);
        }

        n_outputs = (int32_t) out_prev;
        dspark_phase("inkling.end (event record)", dst_tl);
        return 0;
    }

    // start a new sampling transaction for this logical batch
    for (const auto & entry : sampling.samplers) {
        llama_sampler_backend_begin(entry.second);
    }

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;

    // MAD-LAB: flip the nextn staging write-slot once per top-level decode()
    // call (not per ubatch -- multiple ubatches/sub-batches of THIS call
    // accumulate into the SAME slot at increasing offsets below, mirroring
    // embd_nextn's own within-call accumulation). No-op when staging was
    // never enabled. See nextn_stage_enable() / llama-context.h.
    if (nextn_stage_enabled) {
        nextn_stage_write = 1 - nextn_stage_write;
        nextn_stage_n_tokens[nextn_stage_write] = 0;
        // prompt-sized calls stage on the device (the draft reads them there); small verify
        // calls keep the full host copy. Decided once per call so all its ubatches agree.
        nextn_stage_dev_call = !nextn_stage_dev_failed && n_tokens_all > 32 && cparams.n_seq_max == 1;
        nextn_stage_dev_valid[nextn_stage_write] = nextn_stage_dev_call;
        nextn_stage_chunk_id++;
        nextn_stage_copy_ns = 0; // reset-then-sum across this call's ubatches, see wp_nextn_stage_copy_ns()
    }

    uint32_t n_ubatches_tp = 0; // WP_TP_TRACE only; see tp_trace_decode() below
    // MAD-LAB: the decode scope uses the shared dispatcher when borrowed.
    expert_dispatch_decode_scope dispatch_stats_scope(expert_dispatch);
    // WP_HINT_TRACE type 5 BATCH: input token ids of this decode call (<= 32 rows). Off = one branch.
    if (expert_dispatch != nullptr && pipe_expert_dispatcher::graph_dispatcher::hint_trace_enabled() &&
        !batch_inp.tokens.empty() && batch_inp.tokens[0].id != LLAMA_TOKEN_NULL) {
        std::vector<int32_t> trace_ids;
        trace_ids.reserve(batch_inp.tokens.size());
        for (const auto & t : batch_inp.tokens) {
            trace_ids.push_back((int32_t) t.id);
        }
        expert_dispatch->trace_batch(trace_ids.data(), (uint32_t) trace_ids.size(),
                                     (int32_t) batch_inp.tokens[0].pos[0]);
    }

    // ordering for the layer input device buffer
    llama_context * inject_src     = has_embd_row ? cparams.ctx_other : nullptr;
    ggml_backend_t  inject_backend = nullptr;
    if (inject_src) {
        inject_backend = inject_src->ev_layer_inp_written ? backend_from_dev(inject_src->layer_inp_dev_dev) : nullptr;
        if (inject_backend) {
            // wait on the host: a device-side wait would stall our queue for the whole target batch,
            // which trips the Metal command buffer timeout on long prompts
            ggml_backend_event_synchronize(inject_src->ev_layer_inp_written.get());
        } else {
            inject_src->synchronize();
        }
    }
    if (layer_inp_dev && ev_layer_inp_read && ev_layer_inp_read_recorded) {
        // do not overwrite rows the reader has not consumed yet
        ggml_backend_event_wait(layer_inp_backend, ev_layer_inp_read.get());
    }

    // ordering for the h_nextn device buffer, as for the layer input buffer
    llama_context * state_src     = has_state_row ? cparams.ctx_state_src : nullptr;
    ggml_backend_t  state_backend = nullptr;
    if (state_src) {
        state_backend = backend_from_dev(state_src->h_nextn_dev_dev);
        if (state_src->ev_h_nextn_written_recorded) {
            ggml_backend_event_synchronize(state_src->ev_h_nextn_written.get());
        } else {
            state_src->synchronize();
        }
    }
    const bool write_h_nextn = cparams.embeddings_nextn_dev && h_nextn_dev != nullptr;
    if (write_h_nextn && ev_h_nextn_read_recorded) {
        ggml_backend_event_wait(h_nextn_backend, ev_h_nextn_read.get());
    }

    auto prepare_ubatch = [&](const llama_ubatch & ubatch) -> int32_t {

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;
        }

        // Token-derived prefetch hints before the graph runs. Hash hints use
        // WP_PREFETCH_HINT; n-gram hints use WP_HINT_NGRAM.
        //
        // HERE because this is the last point where the ubatch's token ids are
        // known and NOTHING has been dispatched yet. The lead time bought is the
        // spine's embedding + layer-0 attention, which for a 2048-token prefill
        // ubatch is real work, and layers 1 and 2 get progressively more. That
        // lead time is the entire reason to expect a different outcome from the
        // 2026-07 attempt, which predicted within the token being decoded and
        // could not cover a ~5 ms cold read.
        //
        // ubatch.token is null for an embedding-input batch; tid2eid is a TOKEN
        // ID table, so there is simply nothing to look up and nothing to send.
        if (expert_dispatch != nullptr) {
            // Lag-1 reuse is token-id-free: it offers the previous decode's
            // real expert ids. Prefill (n_tokens > 32) would be a near-dense
            // union and would evict the decode working set, so drop the stash
            // instead of flushing it into that sweep.
            if (ubatch.n_tokens > 32) {
                expert_dispatch->clear_reuse_hints();
            } else {
                expert_dispatch->flush_reuse_hints();
            }
        }
        if (expert_dispatch != nullptr && ubatch.token != nullptr) {
            expert_dispatch->note_batch_tokens(ubatch.token, ubatch.n_tokens);
            // Filter the mask token at the hint site (throughput-analysis section 6.1):
            // during a draft decode this ubatch is [id_last, mask x k], and the
            // tid2eid rows for mask_token_id are noise -- the dispatcher's
            // (layer, provenance) dedup eats the repeats after the first block,
            // but one garbage frame-set per session still pollutes the hint logs.
            //
            // Prefill: only the last K tokens feed the following decode. Hinting
            // the whole 2048-token ubatch stuffed thousands of L0-2 pages onto
            // the worker queue; they could not land and evicted the useful tail.
            static const uint32_t hint_last_k = [] {
                const char * e = std::getenv("WP_PREFETCH_LAST_K");
                const long   v = (e != nullptr && e[0] != '\0') ? strtol(e, nullptr, 10) : 32;
                return v > 0 ? (uint32_t) v : 32u;
            }();
            const llama_token mask = model.vocab.token_mask();
            std::vector<int32_t> filtered;
            filtered.reserve(std::min(ubatch.n_tokens, hint_last_k));
            const uint32_t start = ubatch.n_tokens > hint_last_k ? ubatch.n_tokens - hint_last_k : 0;
            for (uint32_t i = start; i < ubatch.n_tokens; ++i) {
                if (mask == LLAMA_TOKEN_NULL || ubatch.token[i] != mask) {
                    filtered.push_back(ubatch.token[i]);
                }
            }
            if (!filtered.empty()) {
                expert_dispatch->prefetch_ngram_for_tokens(filtered.data(), filtered.size());
                expert_dispatch->prefetch_for_tokens(filtered.data(), filtered.size());
            }
        }

        return (int32_t) n_outputs;
    };

    auto handle_failed_ubatch = [&](const llama_ubatch & ubatch, ggml_status status) -> int {
        {
            // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
            llama_pos pos_min[LLAMA_MAX_SEQ];
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::numeric_limits<llama_pos>::max();
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const auto & seq_id = ubatch.seq_id[i][0];

                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
            }

            // Containment for the torn-recurrent-state gap (WP_QWEN4EXP_LAYER_CUT,
            // 2026-09-01 review): layer_cut_slot.state_torn is true only when the
            // process_ubatch() call that just failed was a staged walk that had
            // already reached at least one stage's graph_compute -- i.e. some
            // trunk layer's persistent conv/SSM state may have advanced for this
            // token while later layers' never ran. llama-memory-recurrent.cpp:182-183
            // states plainly that these models "can't have a state partially
            // erased" mid-sequence -- there is no per-layer undo -- so the only
            // sound containment is to stop trusting this sequence's recurrent
            // state at all: remove it OUTRIGHT (p0=0) instead of the normal
            // pos_min partial removal. The caller still just sees a failed
            // decode either way; the difference is that a retry/continuation
            // re-prefills this sequence from scratch instead of silently
            // resuming on torn per-layer state. process_ubatch()'s whole-graph
            // branch always clears this flag (see its comment), so it is only
            // ever true here immediately after a staged failure.
            const bool state_torn = layer_cut_slot.state_torn;

            if (state_torn) {
                // Coupled sequence IDs share the torn recurrent state, so remove every ID in the failed set.
                bool seq_seen[LLAMA_MAX_SEQ] = {};
                if (ubatch.n_seqs_unq > 0 && ubatch.seq_id_unq != nullptr) {
                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id = ubatch.seq_id_unq[s];
                        if (seq_seen[seq_id]) {
                            continue;
                        }

                        seq_seen[seq_id] = true;
                        LLAMA_LOG_WARN("%s: layer_cut: staged decode left recurrent state torn (seq_id = %d) -- "
                                       "removing memory module entries for seq_id = %d, pos = [0, +inf) (full sequence)\n",
                                       __func__, seq_id, seq_id);
                        memory->seq_rm(seq_id, 0, -1);
                    }
                } else {
                    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
                            const llama_seq_id seq_id = ubatch.seq_id[i][j];
                            if (seq_seen[seq_id]) {
                                continue;
                            }

                            seq_seen[seq_id] = true;
                            LLAMA_LOG_WARN("%s: layer_cut: staged decode left recurrent state torn (seq_id = %d) -- "
                                           "removing memory module entries for seq_id = %d, pos = [0, +inf) (full sequence)\n",
                                           __func__, seq_id, seq_id);
                            memory->seq_rm(seq_id, 0, -1);
                        }
                    }
                }
            } else {
                for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                    if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                        continue;
                    }

                    LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);
                    memory->seq_rm(s, pos_min[s], -1);
                }
            }

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                case GGML_STATUS_FAILED:       return -3;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
            return -3;
        }

    };

    auto extract_ubatch = [&](const llm_graph_result * res, const llama_ubatch & ubatch,
                              int32_t n_outputs_ubatch, int64_t output_prev, int64_t token_prev,
                              ggml_backend_sched_t sched_active) {
        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        // Cross-host tensor parallelism: a follower rank must not read its outputs back.
        //
        // The LM head is restricted to rank 0's world devices (n_head_devices, see
        // llama_meta_device_get_split_state in src/llama-model.cpp), so output.weight has
        // ZERO rows on every device the follower owns. The logits node is
        // mul_mat(output.weight, cur), which the meta backend types as an AXIS_0 split
        // carrying output.weight's world ne[] -- i.e. all of its non-empty chunks live on
        // devices the follower does not have. ggml_backend_meta_get_tensor_async() cannot
        // gather a remote slice and asserts ("cannot read back a remote slice of a split
        // tensor", ggml/src/ggml-backend-meta.cpp), which is what killed the follower during
        // the first live warm-up decode.
        //
        // The follower has no sampler, no HTTP and no caller for logits or embeddings, so the
        // fix is simply not to read them. n_outputs and the logits flags are deliberately NOT
        // changed: they feed the graph tail's output selection, and a rank whose n_outputs
        // differs from its peer's builds a differently shaped graph, which deadlocks the
        // lockstep instead of returning a wrong answer (spec risk R1).
        //
        // On the leader this is a no-op: it owns every non-empty chunk of the logits tensor,
        // so its gather is local and yields the full 248320-wide vocab row with zero wire
        // traffic. That is the whole point of pinning the LM head to rank 0.
        const bool tp_skip_output_readback = tp_is_follower();
        const ggml_host_phase_scope host_phase_output(GGML_HOST_PHASE_OUTPUT);

        // async decode: drain the graph before any D2H readback below, so a readback never queues
        // behind a host-latch decode gate on the compute stream (deadlocks against the page-in H2D)
        if (!tp_skip_output_readback && pipe_local_experts::async_decode_active()) {
            ggml_backend_sched_synchronize(sched_active);
        }

        // LLAMA_GPU_ARGMAX under tensor split: the argmax is per vocab shard, run host-driven (wp_tp_argmax_read)
        const bool tp_argmax = wp_tp_argmax_enabled() && llama_gpu_argmax_enabled() && cparams.tensor_split && cparams.ctx_other == nullptr &&
                sampling.samplers.empty() && t_logits != nullptr && t_logits->type == GGML_TYPE_F32 && ggml_is_matrix(t_logits);

        // DSPARK_GPU_ARGMAX: a graph without a logits tensor (t_logits == nullptr) returns its per-row ids as
        // res->t_argmax (I32, one per output row, all outputs in this ubatch). Read them back; no logits are copied.
        if (t_logits == nullptr) {
            wp_argmax_valid = false;
            wp_dspark_conf_valid = false;
            ggml_tensor * t_ids = res->get_argmax();
            ggml_backend_t backend_ids = t_ids ? ggml_backend_sched_get_tensor_backend(sched_active, t_ids) : nullptr;
            if (t_ids && backend_ids && !tp_skip_output_readback && t_ids->type == GGML_TYPE_I32 &&
                    n_outputs_ubatch > 0 && n_outputs_ubatch == n_outputs_all && t_ids->ne[0] == n_outputs_ubatch) {
                if ((int64_t) wp_argmax.size() < output_prev + n_outputs_ubatch) {
                    wp_argmax.resize(std::max<int64_t>(output_prev + n_outputs_ubatch, n_outputs_all));
                }
                ggml_backend_tensor_get_async(backend_ids, t_ids, wp_argmax.data() + output_prev, 0, n_outputs_ubatch*sizeof(int32_t));
                wp_argmax_valid = true;

                // DSPARK_PROXY_CONF: the probability of each of those ids, same row layout
                ggml_tensor * t_conf = res->get_dspark_conf();
                if (t_conf && t_conf->type == GGML_TYPE_F32 && t_conf->ne[0] == n_outputs_ubatch) {
                    ggml_backend_t backend_conf = ggml_backend_sched_get_tensor_backend(sched_active, t_conf);
                    if ((int64_t) wp_dspark_conf.size() < output_prev + n_outputs_ubatch) {
                        wp_dspark_conf.resize(std::max<int64_t>(output_prev + n_outputs_ubatch, n_outputs_all));
                    }
                    ggml_backend_tensor_get_async(backend_conf, t_conf, wp_dspark_conf.data() + output_prev, 0, n_outputs_ubatch*sizeof(float));
                    wp_dspark_conf_valid = true;
                }
            }
        }

        // extract logits
        if (logits.data && t_logits && n_outputs_ubatch > 0 && !tp_skip_output_readback &&
                needs_raw_logits(ubatch, sampling.samplers)) {
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched_active, t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            const int64_t n_graph_rows = t_logits->ne[1];
            const int64_t n_copy = std::min<int64_t>({ n_outputs_ubatch, n_graph_rows,
                    n_vocab > 0 ? (int64_t) (logits.size / (size_t) n_vocab) : 0 });
            const int64_t dst_row = output_prev + n_outputs_ubatch - n_copy;

            if (n_copy > 0) {
                GGML_ASSERT( output_prev + n_outputs_ubatch <= n_outputs_all);
                GGML_ASSERT((dst_row + n_copy)*n_vocab <= (int64_t) logits.size);
                float * logits_out = logits.data + dst_row*n_vocab;
                // LLAMA_GPU_ARGMAX: this ubatch holds every output of the call and its argmax is read back,
                // so a greedy reader needs no logits -- defer the copy until something reads them
                // (wp_materialize_logits; t_logits stays valid until this context's next graph compute)
                // LLAMA_GPU_TOPK: the sampler reads the top-Kc candidates copied below, so the full row can wait too
                if ((res->get_argmax() != nullptr || res->get_topk_ids() != nullptr || tp_argmax) && n_outputs_ubatch == n_outputs_all && n_copy == n_outputs_ubatch) {
                    wp_lazy_logits.pending = true;
                    wp_lazy_logits.t       = t_logits;
                    wp_lazy_logits.backend = backend_res;
                    wp_lazy_logits.dst_row = dst_row;
                    wp_lazy_logits.n_copy  = n_copy;
                } else {
                    ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_copy*n_vocab*sizeof(float));
                }
            }
            wp_dspark_conf_valid = false; // a logits ubatch carries no conf: only the ids path below sets it
            if (ggml_tensor * t_argmax = res->get_argmax(); t_argmax != nullptr && n_copy > 0) {
                if ((int64_t) wp_argmax.size() < dst_row + n_copy) {
                    wp_argmax.resize(std::max<int64_t>(dst_row + n_copy, n_outputs_all));
                }
                ggml_backend_tensor_get_async(backend_res, t_argmax, wp_argmax.data() + dst_row, 0, n_copy*sizeof(int32_t));
                wp_argmax_valid = true;
            } else if (tp_argmax && n_copy > 0) {
                // clear first: a failed per-shard argmax must not leave an earlier token's result valid. The
                // deferred logits (wp_lazy_logits.pending) are then materialized by the sampler's get_logits path
                wp_argmax_valid = false;
                wp_tp_argmax_read(t_logits, backend_res, n_copy, dst_row);
            }

            // LLAMA_GPU_TOPK: this ubatch's top-Kc ids and their exact logits (async, a few KB per row)
            if (ggml_tensor * t_ids = res->get_topk_ids(); t_ids != nullptr && res->get_topk_vals() != nullptr && n_copy > 0) {
                ggml_tensor * t_vals = res->get_topk_vals();
                ggml_backend_t backend_topk = ggml_backend_sched_get_tensor_backend(sched_active, t_ids);
                const int64_t kc = t_ids->ne[0];
                GGML_ASSERT(kc > 0 && t_vals->ne[0] == kc && backend_topk != nullptr);
                const size_t need = (size_t) (dst_row + n_copy) * (size_t) kc;
                if (wp_topk_ids.size() < need) {
                    const size_t cap = std::max<size_t>(need, (size_t) n_outputs_all * (size_t) kc);
                    wp_topk_ids.resize(cap);
                    wp_topk_vals.resize(cap);
                }
                wp_topk_kc = kc;
                ggml_backend_tensor_get_async(backend_topk, t_ids,  wp_topk_ids.data()  + dst_row*kc, 0, n_copy*kc*sizeof(int32_t));
                ggml_backend_tensor_get_async(backend_topk, t_vals, wp_topk_vals.data() + dst_row*kc, 0, n_copy*kc*sizeof(float));
                wp_topk_valid = true;
            }
        }

        // extract embeddings
        if (embd.data && t_embd && n_outputs_ubatch > 0 && !tp_skip_output_readback) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched_active, t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float * embd_out = embd.data + output_prev*n_embd_out;

                        if (n_outputs_ubatch) {
                            GGML_ASSERT( output_prev + n_outputs_ubatch <= n_outputs_all);
                            GGML_ASSERT((output_prev + n_outputs_ubatch)*n_embd_out <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs_ubatch*n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        // [TAG_EXTRACT_TARGET_EMBEDDINGS]
        bool extract_all_idxs = extract_layer_inputs(res, token_prev, ubatch.n_tokens, sched_active, n_tokens_all);

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs_ubatch       : (int64_t) ubatch.n_tokens;
            const int64_t offset = masked ? output_prev  : token_prev;

            // the unmasked consumer owns every row position even for a ubatch whose graph has no nextn
            // tensor (rows stay unwritten), so embd_batch_idxs must still advance for it
            if (embd_nextn.data && !masked && n_rows > 0 && !tp_skip_output_readback && !write_h_nextn &&
                    cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
                extract_all_idxs = true;
            }

            // the device buffer replaces the host extraction, see build_h_nextn_dev()
            if (embd_nextn.data && t_h_nextn && n_rows > 0 && !tp_skip_output_readback && !write_h_nextn &&
                    cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched_active, t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                // MAD-LAB: use the width produced by this graph, not a model-wide width.
                GGML_ASSERT(t_h_nextn->ne[0] <= UINT32_MAX);
                n_embd_nextn = t_h_nextn->ne[0];
                GGML_ASSERT(n_embd_nextn > 0);
                const uint32_t n_embd  = n_embd_nextn;
                float * embd_nextn_out = embd_nextn.data + offset*n_embd;

                GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                // With draft-mtp prefill staging on, prompt-sized chunks are read only from the stage
                // slot below (resolve_pending); the live embd_nextn copy is for small verify batches.
                // Skipping it halves the hidden-state D2H, which is expensive on a narrow host link.
                const bool skip_live_nextn = nextn_stage_enabled && !masked && n_rows > 32;
                if (!skip_live_nextn) {
                    ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));
                }

                // MAD-LAB: optional second copy into a caller-owned staging slot, so
                // a caller (draft-mtp prefill pipelining -- see
                // draft-sync-cost-0912.txt) can read THIS call's nextn rows via
                // llama_get_embeddings_nextn_staged_at() one decode() call later,
                // after it has already issued the NEXT decode() -- instead of
                // forcing a synchronize() here that blocks the next decode() from
                // being issued at all. Opt-in via nextn_stage_enable(); a single
                // bool check (false) for every context that never calls it, so
                // this changes nothing for embd_nextn/get_embeddings_nextn() or any
                // of their existing callers (Gemma4/GLM4-MoE/Cohere2MoE/... all
                // still read the unchanged buffer above exactly as before).
                // Unmasked-only ( !masked ): masked (single-row) callers only ever
                // need one row at a time and don't have the per-chunk drain problem
                // this exists for.
                if (nextn_stage_enabled && !masked) {
                    const bool wp_pp_stats = wp_spec_prefill_stats_enabled();
                    const auto wp_pp_t0 = wp_pp_stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();

                    // MAD-LAB (pinned-host handoff, draft-handoff-device-0912.txt):
                    // reach device 0's OWN simple backend/tensor for the MIRRORED
                    // t_h_nextn via the meta accessors (device 0's mirror already
                    // holds the full rows after the final AllReduce, same as every
                    // other device's) and issue the D2H get directly on that simple
                    // backend rather than through the meta wrapper -- so the event
                    // recorded right after it is on the SAME backend/stream the copy
                    // itself runs on. ggml-backend-meta.cpp's own event_new/
                    // event_record are nullptr ("Not implemented"); the underlying
                    // simple CUDA/HIP backend genuinely supports events, which is
                    // the whole reason to reach it directly instead of going through
                    // ggml_backend_tensor_get_async(backend_h, t_h_nextn, ...) (the
                    // Meta wrapper's own MIRRORED dispatch, used by the unconditional
                    // embd_nextn copy just above, which already forwards to device
                    // 0's simple backend internally -- but gives the caller no way to
                    // record an event on it afterward).
                    bool wrote_pinned = false;
                    // Single-device (non-meta) backends take the same pinned path on
                    // backend_h itself; without this the copy fell through to the
                    // pageable vector while the reader, still in pinned mode, only
                    // looked at the never-written pinned slot (have=0).
                    if (nextn_stage_pinned_enabled) {
                        const bool is_meta = ggml_backend_is_meta(backend_h);
                        ggml_backend_t dev0_backend = is_meta ? ggml_backend_meta_simple_backend(backend_h, 0) : backend_h;
                        ggml_tensor  * dev0_tensor  = is_meta ? ggml_backend_meta_get_simple_tensor(t_h_nextn, 0) : t_h_nextn;
                        if (dev0_backend != nullptr && dev0_tensor != nullptr &&
                                nextn_stage_pinned_ensure(dev0_backend, n_embd)) {
                            float * dst = nextn_stage_pinned_data[nextn_stage_write] + offset*n_embd;
                            // Genuinely async now: dst is PINNED (page-locked) host
                            // memory (nextn_stage_pinned_ensure() allocated it via
                            // ggml_backend_dev_host_buffer_type()), so cudaMemcpyAsync/
                            // hipMemcpyAsync does not fall back to a synchronous copy
                            // the way it does for pageable memory -- see
                            // draft-handoff-device-0912.txt's "PROBLEM" section for the
                            // root cause this directly targets.
                            if (nextn_stage_dev_call && !is_meta && nextn_stage_device_ensure(dev0_backend, n_embd) &&
                                    offset + n_rows <= nextn_stage_dev[nextn_stage_write]->ne[1]) {
                                // rows stay in VRAM for the draft (D2D, cheap); only the last row of
                                // this ubatch goes to the host slot (pending_h / verify bookkeeping)
                                ggml_tensor * dslot = nextn_stage_dev[nextn_stage_write];
                                ggml_init_params vp = { 2 * ggml_tensor_overhead(), nullptr, true };
                                ggml_context * vctx = ggml_init(vp);
                                ggml_tensor * dv = ggml_view_2d(vctx, dslot, n_embd, n_rows, dslot->nb[1], offset * dslot->nb[1]);
                                ggml_backend_view_init(dv);
                                ggml_tensor * sv = dev0_tensor;
                                if (dev0_tensor->ne[1] != n_rows) {
                                    sv = ggml_view_2d(vctx, dev0_tensor, n_embd, n_rows, dev0_tensor->nb[1], 0);
                                    ggml_backend_view_init(sv);
                                }
                                ggml_backend_tensor_copy_async(dev0_backend, dev0_backend, sv, dv);
                                ggml_free(vctx);
                                const size_t row_b = (size_t) n_embd * sizeof(float);
                                ggml_backend_tensor_get_async(dev0_backend, dev0_tensor, dst + (n_rows - 1) * n_embd, (n_rows - 1) * row_b, row_b);
                            } else {
                                nextn_stage_dev_valid[nextn_stage_write] = false;
                                ggml_backend_tensor_get_async(dev0_backend, dev0_tensor, dst, 0, n_rows*n_embd*sizeof(float));
                            }

                            // Record IMMEDIATELY after issuing the copy, on the same
                            // backend -- this is what lets resolve_pending() (one chunk
                            // later) wait for exactly this copy via
                            // ggml_backend_event_synchronize() without draining the
                            // whole scheduler. Chunks spanning multiple ubatches
                            // re-record the SAME event on the SAME stream each ubatch;
                            // waiting on the last recording implies every earlier one on
                            // that stream already completed too (CUDA/HIP streams
                            // execute in issue order), so the final wait still covers
                            // the whole chunk correctly.
                            ggml_backend_event_record(nextn_stage_event[nextn_stage_write], dev0_backend);
                            wrote_pinned = true;
                        }
                    }

                    if (!wrote_pinned) {
                        // Host fallback: WP_MTP_HANDOFF=host, or the pinned
                        // allocation/meta lookup declined for this build -- pageable
                        // std::vector, read back with a full ctx->synchronize() at
                        // get_embeddings_nextn_staged_at() -- byte-for-byte the
                        // original, pre-pinned-handoff behavior, kept as the A/B
                        // control.
                        auto & slot = nextn_stage[nextn_stage_write];
                        const size_t need = (size_t) (offset + n_rows) * n_embd;
                        if (slot.size() < need) {
                            slot.resize(need);
                        }
                        ggml_backend_tensor_get_async(backend_h, t_h_nextn, slot.data() + offset*n_embd, 0, n_rows*n_embd*sizeof(float));
                    }
                    nextn_stage_n_tokens[nextn_stage_write] = (uint32_t) std::max<int64_t>(nextn_stage_n_tokens[nextn_stage_write], offset + n_rows);

                    if (wp_pp_stats) {
                        const uint64_t ns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - wp_pp_t0).count();
                        nextn_stage_copy_ns += ns;
                        // Requirement (3): one line per chunk, slot + rows + which
                        // path actually stored the data this call. `ns` here is just
                        // the ISSUE/enqueue cost (this bucket is d4_extract, folded in
                        // by tools/server/server-context.cpp) -- with the pinned path
                        // this should now read a few ms, not the multi-second
                        // drain the pageable path pays.
                        LLAMA_LOG_INFO("%s: nextn stage write chunk_id=%" PRIu64 " slot=%d +%" PRId64 " rows -> cumulative=%u "
                                "path=%s (issue took %.3f ms, call total so far %.3f ms)\n",
                                __func__, nextn_stage_chunk_id, nextn_stage_write, n_rows,
                                nextn_stage_n_tokens[nextn_stage_write],
                                wrote_pinned ? "pinned" : "host",
                                ns / 1e6, nextn_stage_copy_ns / 1e6);
                    }
                }
                extract_all_idxs = extract_all_idxs || !masked;
            }
        }

        if (extract_all_idxs) {
            GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
            GGML_ASSERT(embd_batch_idxs.size() == (size_t) token_prev);
            const auto & batch_idxs = ubatch.data->batch_idxs;
            embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
        }

        if (has_samplers && !tp_skip_output_readback) {
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      output_prev, sched_active);
            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, output_prev, sched_active, &sampling.logits_count);
            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, output_prev, sched_active, &sampling.probs_count);
            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, output_prev, sched_active, &sampling.candidates_count);
        }

    };

    auto normalize_compute_status = [&](ggml_status status) {
        if (status != GGML_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        }
        if (status == GGML_STATUS_SUCCESS && expert_dispatch && expert_dispatch->failed()) {
            const std::string message = expert_dispatch->failure_message();
            LLAMA_LOG_ERROR("%s: expert dispatch failed: %s\n", __func__, message.c_str());
            status = GGML_STATUS_FAILED;
        }
        return status;
    };

    // Number of FULL sub-batches. A ragged tail (the last sub-batch shorter than
    // the rest) is expected and handled by draining the pipeline for it -- it must
    // NOT disable the overlap for the whole request.
    //
    // This previously required n_tokens_all % memory_ubatch == 0. That holds for a
    // benchmark, which sends a round prompt length, and essentially never holds in
    // production: an 8404-token request against a 1024 sub-batch leaves 212 tokens
    // over, so the overlap silently did not run for ANY real request. Same shape as
    // the n_splits == 1 bug -- a condition true in every test and false in the field.
    const uint32_t n_overlap_subbatches = overlap_decode_batch
        ? k_meta_overlap_min_subbatches
        : n_tokens_all / memory_ubatch;
    // Four sub-batches amortize startup and drain overhead; this is not the two-reduce pipeline depth.
    const bool overlap_has_enough_work = n_overlap_subbatches >= k_meta_overlap_min_subbatches;
    const bool continuous_overlap = overlap_active && overlap_has_enough_work;

    // Diagnose the case that cost a full evening: the split factor applies and
    // the geometry looks right, but continuous_overlap is false, so the whole
    // pipeline silently does not run. Report the ACTUAL batch shape rather than
    // leaving the absence of a banner to be interpreted.
    if (overlap_active && !continuous_overlap) {
        static bool warned_shape = false;
        if (!warned_shape) {
            warned_shape = true;
            LLAMA_LOG_WARN("%s: meta overlap INACTIVE: n_tokens_all=%u memory_ubatch=%u "
                           "-> %u full sub-batches (need >= %u)\n",
                           __func__, n_tokens_all, memory_ubatch, n_overlap_subbatches,
                           k_meta_overlap_min_subbatches);
        }
    }

    // Set only when the rolling sliding-window schedule is actually driven, so
    // the banner below distinguishes "rolling" from "asked for rolling, ran the
    // paired fallback".
    bool rolling_fast_path = false;

    // Set only when the shard TP segment loop below is driven (see the banner at the end).
    bool tp_shard_driven = false;

    if (continuous_overlap && tp_shard_rolling) {
        // Shard TP rolling overlap (LLAMA_TP_ROLLING=1), round-robin over N slots (LLAMA_TP_ROLLING_SLOTS).
        // Sub-batch q runs on slot (q % N) and its graph is computed one AllReduce segment at a time
        // (ggml_backend_sched_graph_compute_async_segments_*). One round visits the slots in index order;
        // for slot j the round does: finish j's pending AllReduce (end), extract + refill j if its
        // sub-batch is complete, then step j's next segment. So up to N sub-batches have a reduce in
        // flight, and sub-batch q+1's segment k is enqueued after sub-batch q's segment k (same stream).
        // Both ranks run this same sequence, so the AllReduce launch order matches.
        struct tp_shard_slot {
            llama_ubatch            ub;
            int32_t                 n_out    = 0;
            const llm_graph_result * res     = nullptr;
            ggml_backend_sched_t    sched    = nullptr;
            int                     n_seg    = 0;
            int                     next_seg = 0;
            uint64_t                seq      = 0;     // sub-batch order within this decode call
            bool                    active   = false;
            bool                    stepped  = false; // every segment enqueued; finish + extract pending
        };

        const int n_slots = std::min<int>(tp_rolling_slots(), 2 + (int) sched_tp_extra.size());
        const bool timing = std::getenv("LLAMA_TP_ROLLING_TIMING") != nullptr;
        int64_t t_step = 0, t_end = 0, t_refill = 0, t_extract = 0;
        int64_t n_step = 0, n_end = 0, n_refill = 0, n_sub = 0;

        auto slot_sched = [&](int i) -> ggml_backend_sched_t {
            return i == 0 ? sched.get() : i == 1 ? sched_overlap.get() : sched_tp_extra[i - 2].get();
        };
        auto slot_res = [&](int i) -> llm_graph_result * {
            return i == 0 ? gf_res_prev.get() : i == 1 ? gf_res_overlap.get() : gf_res_tp_extra[i - 2].get();
        };

        auto setup_threads = [&](bool batched) {
            const int n_threads = batched ? cparams.n_threads_batch : cparams.n_threads;
            const ggml_threadpool_t tp = batched ? threadpool_batch : threadpool;
            if (backend_cpu != nullptr) {
                auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
                auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
                if (set_threadpool_fn) {
                    set_threadpool_fn(backend_cpu, tp);
                }
            }
            for (const auto & set_n_threads_fn : set_n_threads_fns) {
                set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
            }
        };

        // Whole sub-batch on one scheduler, no segments (fallback only).
        auto run_serial = [&](llama_ubatch & ub, const llm_graph_result * res, ggml_backend_sched_t s, int32_t n_out) {
            setup_threads(ub.n_tokens > 1);
            const auto st = normalize_compute_status(graph_compute(res->get_gf(), ub.n_tokens > 1, s));
            if (st != GGML_STATUS_SUCCESS) {
                return st;
            }
            extract_ubatch(res, ub, n_out, n_outputs_prev, n_tokens_prev, s);
            n_outputs_prev += n_out;
            n_tokens_prev  += ub.n_tokens;
            n_ubatches_tp++; // WP_TP_TRACE only; see tp_trace_decode() below
            return GGML_STATUS_SUCCESS;
        };

        std::vector<tp_shard_slot> slots(n_slots);
        for (int i = 0; i < n_slots; i++) {
            slots[i].sched = slot_sched(i);
        }
        bool has_current = true; // mctx points at a sub-batch that has not been prepared yet
        uint64_t next_seq = 0;   // sequence number handed to the next prepared sub-batch

        // Build the sub-batch graph for slot i (no compute). Advances mctx past it.
        auto prep = [&](int i, ggml_status & st) {
            tp_shard_slot & s = slots[i];
            s.ub    = mctx->get_ubatch();
            s.n_out = prepare_ubatch(s.ub);
            s.res   = process_ubatch(s.ub, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), st,
                                     s.sched, slot_res(i), true, true);
            if (s.res == nullptr) {
                return false;
            }
            has_current = mctx->next();
            return true;
        };

        auto begin_slot = [&](int i) {
            setup_threads(slots[i].ub.n_tokens > 1);
            return ggml_backend_sched_graph_compute_async_segments_begin(slots[i].sched);
        };

        auto fail_all = [&](ggml_status st) {
            ggml_backend_sched_graph_compute_async_segments_defer_off(sched.get());
            int result = 0;
            for (int i = n_slots - 1; i >= 0; i--) {
                if (slots[i].res != nullptr && slots[i].active) {
                    result = handle_failed_ubatch(slots[i].ub, st);
                }
            }
            return result;
        };

        ggml_status st = GGML_STATUS_SUCCESS;
        int n_init = 0;
        while (n_init < n_slots && has_current) {
            if (!prep(n_init, st)) {
                for (int i = n_init - 1; i >= 0; i--) {
                    handle_failed_ubatch(slots[i].ub, st);
                }
                return handle_failed_ubatch(slots[n_init].ub, st);
            }
            slots[n_init].seq = next_seq++;
            n_init++;
        }

        bool seg_ok = true;
        for (int i = 0; i < n_init; i++) {
            slots[i].n_seg = ggml_backend_sched_graph_compute_async_segments_setup(slots[i].sched);
            seg_ok = seg_ok && slots[i].n_seg >= 1;
        }

        if (!seg_ok) {
            // No CUDA TP hooks (or no AR split): nothing has been begun, so run what is prepared and the
            // rest of the batch serially, in order.
            static bool warned_unavailable = false;
            if (!warned_unavailable) {
                warned_unavailable = true;
                LLAMA_LOG_WARN("%s: TP rolling overlap unavailable (segments of slot 0=%d; needs the CUDA "
                               "tensor-parallel allreduce hooks); running serially\n",
                               __func__, slots[0].n_seg);
            }
            for (int i = 0; i < n_init; i++) {
                const auto s2 = run_serial(slots[i].ub, slots[i].res, slots[i].sched, slots[i].n_out);
                if (s2 != GGML_STATUS_SUCCESS) {
                    return handle_failed_ubatch(slots[i].ub, s2);
                }
            }
            while (has_current) {
                llama_ubatch ub = mctx->get_ubatch();
                const int32_t n_out = prepare_ubatch(ub);
                ggml_status s2 = GGML_STATUS_SUCCESS;
                const auto * res = process_ubatch(ub, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), s2,
                                                  sched.get(), gf_res_prev.get(), true, true);
                if (res == nullptr) {
                    return handle_failed_ubatch(ub, s2);
                }
                has_current = mctx->next();
                s2 = run_serial(ub, res, sched.get(), n_out);
                if (s2 != GGML_STATUS_SUCCESS) {
                    return handle_failed_ubatch(ub, s2);
                }
            }
        } else {
            static bool logged_bufs = false;
            if (!logged_bufs) {
                logged_bufs = true;
                for (int i = 0; i < n_slots; i++) {
                    size_t bytes = 0;
                    for (ggml_backend_t b : backend_ptrs) {
                        bytes += ggml_backend_sched_get_buffer_size(slots[i].sched, b);
                    }
                    LLAMA_LOG_WARN("%s: TP rolling slot %d: compute buffers %.1f MiB\n", __func__, i,
                                   bytes / (1024.0 * 1024.0));
                }
            }
            for (int i = 0; i < n_init; i++) {
                const int64_t t0 = timing ? ggml_time_us() : 0;
                st = begin_slot(i);
                if (timing) { t_refill += ggml_time_us() - t0; n_refill++; }
                if (st != GGML_STATUS_SUCCESS) {
                    return fail_all(st);
                }
                slots[i].active   = true;
                slots[i].next_seg = 0;
                slots[i].stepped  = false;
            }

            uint64_t next_extract = 0; // sub-batches complete in order; checked below
            while (true) {
                bool any_active = false;
                for (int j = 0; j < n_slots; j++) {
                    tp_shard_slot & S = slots[j];
                    if (S.active) {
                        // (a) finish S's pending reduce; once every segment of S is enqueued, run its post-splits
                        const int64_t t0 = timing ? ggml_time_us() : 0;
                        st = ggml_backend_sched_graph_compute_async_segments_end(S.sched, (size_t) j);
                        if (timing) { t_end += ggml_time_us() - t0; n_end++; }
                        if (st != GGML_STATUS_SUCCESS) {
                            return fail_all(st);
                        }
                        if (S.stepped) {
                            if (S.seq != next_extract) {
                                LLAMA_LOG_ERROR("%s: TP rolling: sub-batch %llu completed before %llu\n", __func__,
                                                (unsigned long long) S.seq, (unsigned long long) next_extract);
                                return fail_all(GGML_STATUS_FAILED);
                            }
                            next_extract++;
                            const int64_t t1 = timing ? ggml_time_us() : 0;
                            extract_ubatch(S.res, S.ub, S.n_out, n_outputs_prev, n_tokens_prev, S.sched);
                            n_outputs_prev += S.n_out;
                            n_tokens_prev  += S.ub.n_tokens;
                            n_ubatches_tp++; // WP_TP_TRACE only; see tp_trace_decode() below
                            if (timing) { t_extract += ggml_time_us() - t1; n_sub++; }
                            S.active = false;

                            // (b) refill the slot with the next sub-batch of this decode call
                            if (has_current) {
                                const int64_t t2 = timing ? ggml_time_us() : 0;
                                if (!prep(j, st)) {
                                    return fail_all(st);
                                }
                                if (ggml_backend_sched_graph_compute_async_segments_setup(S.sched) < 1) {
                                    LLAMA_LOG_ERROR("%s: TP rolling: segment setup failed mid-batch\n", __func__);
                                    return fail_all(GGML_STATUS_FAILED);
                                }
                                S.seq = next_seq++;
                                st = begin_slot(j);
                                if (timing) { t_refill += ggml_time_us() - t2; n_refill++; }
                                if (st != GGML_STATUS_SUCCESS) {
                                    return fail_all(st);
                                }
                                S.active   = true;
                                S.next_seg = 0;
                                S.stepped  = false;
                            }
                        }
                    }

                    // (c) step S's next segment (deferred AR slot = j is set inside the call)
                    if (S.active && S.next_seg < S.n_seg) {
                        bool fin = false;
                        const int64_t t0 = timing ? ggml_time_us() : 0;
                        st = ggml_backend_sched_graph_compute_async_segments_step(S.sched, (size_t) j, &fin);
                        if (timing) { t_step += ggml_time_us() - t0; n_step++; }
                        if (st != GGML_STATUS_SUCCESS) {
                            return fail_all(st);
                        }
                        S.next_seg++;
                        S.stepped = S.next_seg == S.n_seg;
                    }
                    any_active = any_active || S.active;
                }
                if (!any_active) {
                    break;
                }
            }
            ggml_backend_sched_graph_compute_async_segments_defer_off(sched.get());
            tp_shard_driven = true;
        }

        if (timing) {
            LLAMA_LOG_WARN("%s: TPTIMING slots=%d n_tokens=%u sub_batches=%lld step n=%lld avg_us=%.1f | finish n=%lld avg_us=%.1f | "
                           "refill n=%lld avg_us=%.1f | extract total_us=%lld\n",
                           __func__, n_slots, n_tokens_all, (long long) n_sub,
                           (long long) n_step, n_step ? (double) t_step / n_step : 0.0,
                           (long long) n_end,  n_end  ? (double) t_end  / n_end  : 0.0,
                           (long long) n_refill, n_refill ? (double) t_refill / n_refill : 0.0,
                           (long long) t_extract);
        }
    } else if (continuous_overlap && overlap_mode == meta_overlap_mode::rolling) {
        struct overlap_slot {
            llama_ubatch            ubatch;
            int32_t                 n_outputs = 0;
            const llm_graph_result * res = nullptr;
            ggml_backend_sched_t    sched = nullptr;
            size_t                  i_slot = 0;
            size_t                  n_steps = 0;
            bool                    pending = false;
            bool                    finished = false;
        };

        overlap_slot slot_a = { {}, 0, nullptr, sched.get(),         0 };
        overlap_slot slot_b = { {}, 0, nullptr, sched_overlap.get(), 1 };

        auto setup_graph_compute = [&](bool batched) {
            const int n_threads = batched ? cparams.n_threads_batch : cparams.n_threads;
            const ggml_threadpool_t tp = batched ? threadpool_batch : threadpool;
            if (backend_cpu != nullptr) {
                auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
                auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
                if (set_threadpool_fn) {
                    set_threadpool_fn(backend_cpu, tp);
                }
            }
            for (const auto & set_n_threads_fn : set_n_threads_fns) {
                set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
            }
        };

        // WP_TP_PHASE=1: host time of the per-ubatch phases that sit between a
        // slot's last submitted step and its next graph's first kernel. While
        // they run the GPUs hold ~2 subgraph steps of queued work, so anything
        // beyond that is idle on every GPU (op-profile "GAPg>RMS_NORM").
        static const bool tp_phase = getenv("WP_TP_PHASE") != nullptr;

        auto prepare_slot = [&](overlap_slot & slot, ggml_status & status) {
            const int64_t t0 = tp_phase ? ggml_time_us() : 0;
            slot.ubatch = mctx->get_ubatch();
            slot.n_outputs = prepare_ubatch(slot.ubatch);
            const int64_t t1 = tp_phase ? ggml_time_us() : 0;
            slot.res = process_ubatch(slot.ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status,
                                      slot.sched, slot.i_slot == 0 ? gf_res_prev.get() : gf_res_overlap.get(), true, true);
            if (tp_phase) {
                LLAMA_LOG_WARN("TPPHASE prepare slot=%zu n_tokens=%u prepare_ubatch_us=%lld process_ubatch_us=%lld\n",
                               slot.i_slot, slot.ubatch.n_tokens, (long long) (t1 - t0), (long long) (ggml_time_us() - t1));
            }
            return slot.res != nullptr;
        };

        auto begin_slot = [&](overlap_slot & slot, ggml_status & status) {
            const int64_t t0 = tp_phase ? ggml_time_us() : 0;
            setup_graph_compute(slot.ubatch.n_tokens > 1);
            status = ggml_backend_sched_graph_compute_async_meta_begin(
                slot.sched, slot.res->get_gf(), slot.i_slot, &slot.n_steps);
            if (tp_phase) {
                LLAMA_LOG_WARN("TPPHASE begin slot=%zu n_steps=%zu begin_us=%lld\n",
                               slot.i_slot, slot.n_steps, (long long) (ggml_time_us() - t0));
            }
            return status == GGML_STATUS_SUCCESS;
        };

        auto step_slot = [&](overlap_slot & slot, ggml_status & status) {
            status = ggml_backend_sched_graph_compute_async_meta_step(
                slot.sched, slot.i_slot, (int) slot.i_slot, &slot.pending, &slot.finished);
            return status == GGML_STATUS_SUCCESS;
        };

        auto end_slot = [&](overlap_slot & slot, ggml_status & status) {
            if (!slot.pending) {
                return true;
            }
            status = ggml_backend_sched_graph_compute_async_meta_end(slot.sched, slot.i_slot, (int) slot.i_slot);
            if (status != GGML_STATUS_SUCCESS) {
                return false;
            }
            slot.pending = false;
            return true;
        };

        auto extract_slot = [&](const overlap_slot & slot) {
            const int64_t t0 = tp_phase ? ggml_time_us() : 0;
            extract_ubatch(slot.res, slot.ubatch, slot.n_outputs, n_outputs_prev, n_tokens_prev, slot.sched);
            if (tp_phase) {
                LLAMA_LOG_WARN("TPPHASE extract slot=%zu n_outputs=%d extract_us=%lld\n",
                               slot.i_slot, slot.n_outputs, (long long) (ggml_time_us() - t0));
            }
            n_outputs_prev += slot.n_outputs;
            n_tokens_prev  += slot.ubatch.n_tokens;
            n_ubatches_tp++; // WP_TP_TRACE only; see tp_trace_decode() below
        };

        auto fail_slots = [&](const overlap_slot & first, const overlap_slot & second, ggml_status status) {
            const int result = handle_failed_ubatch(first.ubatch, status);
            handle_failed_ubatch(second.ubatch, status);
            return result;
        };

        auto finish_slot = [&](overlap_slot & slot, ggml_status & status) {
            while (!slot.finished) {
                if (!end_slot(slot, status) || !step_slot(slot, status)) {
                    return false;
                }
            }
            return end_slot(slot, status);
        };

        ggml_status status;
        if (!prepare_slot(slot_a, status)) {
            return handle_failed_ubatch(slot_a.ubatch, status);
        }
        GGML_ASSERT(mctx->next());
        if (!prepare_slot(slot_b, status)) {
            return fail_slots(slot_b, slot_a, status);
        }

        const bool rolling_supported =
            ggml_backend_sched_graph_compute_async_meta_supported(slot_a.sched) &&
            ggml_backend_sched_graph_compute_async_meta_supported(slot_b.sched);
        if (!rolling_supported) {
            // Loud once per process: a silent degradation here is what made four
            // earlier fixes to the rolling loop measure as inert -- the loop was
            // never entered. Report the discriminating numbers, not just "off".
            static bool warned = false;
            if (!warned) {
                warned = true;
                LLAMA_LOG_WARN("%s: rolling overlap unavailable (sched a: splits=%d meta_split=%d, "
                               "sched b: splits=%d meta_split=%d); using the paired schedule\n", __func__,
                               ggml_backend_sched_get_n_splits(slot_a.sched),
                               ggml_backend_sched_graph_compute_async_meta_split(slot_a.sched),
                               ggml_backend_sched_get_n_splits(slot_b.sched),
                               ggml_backend_sched_graph_compute_async_meta_split(slot_b.sched));
            }
        }

        if (!rolling_supported ||
                !begin_slot(slot_a, status) || !begin_slot(slot_b, status) ||
                slot_a.n_steps != slot_b.n_steps || slot_a.n_steps < 2) {
            // Fallback: the PAIRED schedule for the whole batch, not just for the
            // first two sub-batches. The old tail loop ran every remaining
            // sub-batch on its own with no overlap at all, so a batch of eight
            // got one overlapped pair and six serial sub-batches -- indis-
            // tinguishable from GGML_META_OVERLAP=0 in throughput terms.
            const auto pair_status = normalize_compute_status(
                graph_compute(slot_a.res->get_gf(), slot_a.ubatch.n_tokens > 1, slot_a.sched,
                              slot_b.res->get_gf(), slot_b.sched));
            if (pair_status != GGML_STATUS_SUCCESS) {
                return fail_slots(slot_b, slot_a, pair_status);
            }
            extract_slot(slot_a);
            extract_slot(slot_b);
            while (mctx->next()) {
                if (!prepare_slot(slot_a, status)) {
                    return handle_failed_ubatch(slot_a.ubatch, status);
                }
                if (!mctx->next()) {
                    const auto tail_status = normalize_compute_status(
                        graph_compute(slot_a.res->get_gf(), slot_a.ubatch.n_tokens > 1, slot_a.sched));
                    if (tail_status != GGML_STATUS_SUCCESS) {
                        return handle_failed_ubatch(slot_a.ubatch, tail_status);
                    }
                    extract_slot(slot_a);
                    break;
                }
                if (!prepare_slot(slot_b, status)) {
                    return fail_slots(slot_b, slot_a, status);
                }
                const auto tail_status = normalize_compute_status(
                    graph_compute(slot_a.res->get_gf(), slot_a.ubatch.n_tokens > 1, slot_a.sched,
                                  slot_b.res->get_gf(), slot_b.sched));
                if (tail_status != GGML_STATUS_SUCCESS) {
                    return fail_slots(slot_b, slot_a, tail_status);
                }
                extract_slot(slot_a);
                extract_slot(slot_b);
            }
        } else if (!step_slot(slot_a, status) || !step_slot(slot_b, status) || !end_slot(slot_a, status)) {
            return fail_slots(slot_a, slot_b, status);
        } else {
            rolling_fast_path = true;
            const size_t n_steps = slot_a.n_steps;
            bool done = false;
            while (!done) {
                for (size_t i = 1; i < n_steps; ++i) {
                    if (!step_slot(slot_a, status)) {
                        return fail_slots(slot_a, slot_b, status);
                    }
                    if (i + 1 != n_steps) {
                        if (!end_slot(slot_b, status) || !step_slot(slot_b, status) || !end_slot(slot_a, status)) {
                            return fail_slots(slot_a, slot_b, status);
                        }
                        continue;
                    }

                    if (!mctx->next()) {
                        if (!end_slot(slot_b, status) || !step_slot(slot_b, status)) {
                            return fail_slots(slot_a, slot_b, status);
                        }
                        extract_slot(slot_a);
                        extract_slot(slot_b);
                        done = true;
                        break;
                    }

                    extract_slot(slot_a);
                    if (!prepare_slot(slot_a, status) || !begin_slot(slot_a, status)) {
                        return fail_slots(slot_a, slot_b, status);
                    }
                    if (slot_a.n_steps != n_steps) {
                        // Ragged tail: a shorter sub-batch has a different step
                        // count and cannot be interleaved. Drain the in-flight
                        // slot, then run the tail to completion on its own.
                        if (getenv("WP_TP_TRACE") != nullptr) {
                            LLAMA_LOG_WARN("%s: rolling ragged tail (slot a): n_tokens=%u n_steps=%zu vs %zu\n",
                                           __func__, slot_a.ubatch.n_tokens, slot_a.n_steps, n_steps);
                        }
                        if (!finish_slot(slot_b, status)) {
                            return fail_slots(slot_a, slot_b, status);
                        }
                        extract_slot(slot_b);
                        if (!step_slot(slot_a, status) || !finish_slot(slot_a, status)) {
                            return fail_slots(slot_a, slot_b, status);
                        }
                        extract_slot(slot_a);
                        done = true;
                        break;
                    }
                    if (!step_slot(slot_a, status) || !end_slot(slot_b, status) || !step_slot(slot_b, status)) {
                        return fail_slots(slot_a, slot_b, status);
                    }
                    extract_slot(slot_b);

                    if (!mctx->next()) {
                        if (!finish_slot(slot_a, status)) {
                            return fail_slots(slot_a, slot_b, status);
                        }
                        extract_slot(slot_a);
                        done = true;
                        break;
                    }
                    if (!prepare_slot(slot_b, status) || !begin_slot(slot_b, status)) {
                        return fail_slots(slot_a, slot_b, status);
                    }
                    if (slot_b.n_steps != n_steps) {
                        // Ragged tail, mirror of the slot_a case above.
                        if (getenv("WP_TP_TRACE") != nullptr) {
                            LLAMA_LOG_WARN("%s: rolling ragged tail (slot b): n_tokens=%u n_steps=%zu vs %zu\n",
                                           __func__, slot_b.ubatch.n_tokens, slot_b.n_steps, n_steps);
                        }
                        if (!finish_slot(slot_a, status)) {
                            return fail_slots(slot_a, slot_b, status);
                        }
                        extract_slot(slot_a);
                        if (!step_slot(slot_b, status) || !finish_slot(slot_b, status)) {
                            return fail_slots(slot_a, slot_b, status);
                        }
                        extract_slot(slot_b);
                        done = true;
                        break;
                    }
                    if (!step_slot(slot_b, status) || !end_slot(slot_a, status)) {
                        return fail_slots(slot_a, slot_b, status);
                    }
                }
            }
        }
    } else while (true) {
        const auto ubatch_a = mctx->get_ubatch();
        const int32_t n_outputs_a = prepare_ubatch(ubatch_a);

        ggml_status status_a;
        const auto * res_a = overlap_active
            ? process_ubatch(ubatch_a, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status_a,
                             sched.get(), gf_res_prev.get(), true, true)
            : process_ubatch(ubatch_a, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status_a);
        if (!res_a) {
            return handle_failed_ubatch(ubatch_a, status_a);
        }

        if (!overlap_active || !mctx->next()) {
            const auto status = overlap_active
                ? graph_compute(res_a->get_gf(), ubatch_a.n_tokens > 1, sched.get())
                : status_a;
            if (overlap_active) {
                const auto normalized_status = normalize_compute_status(status);
                if (normalized_status != GGML_STATUS_SUCCESS) {
                    return handle_failed_ubatch(ubatch_a, normalized_status);
                }
            }
            extract_ubatch(res_a, ubatch_a, n_outputs_a, n_outputs_prev, n_tokens_prev,
                           overlap_active ? sched.get() : sched_cur());
            n_outputs_prev += n_outputs_a;
            n_tokens_prev  += ubatch_a.n_tokens;
            n_ubatches_tp++; // WP_TP_TRACE only; see tp_trace_decode() below
            if (!overlap_active) {
                if (!mctx->next()) {
                    break;
                }
            } else {
                break;
            }
            continue;
        }

        const auto ubatch_b = mctx->get_ubatch();
        const int32_t n_outputs_b = prepare_ubatch(ubatch_b);

        ggml_status status_b;
        const auto * res_b = process_ubatch(ubatch_b, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status_b,
                                             sched_overlap.get(), gf_res_overlap.get(), true, true);
        if (!res_b) {
            const int result = handle_failed_ubatch(ubatch_b, status_b);
            handle_failed_ubatch(ubatch_a, status_b);
            return result;
        }

        const auto status = normalize_compute_status(
            graph_compute(res_a->get_gf(), ubatch_a.n_tokens > 1, sched.get(),
                          res_b->get_gf(), sched_overlap.get()));
        if (status != GGML_STATUS_SUCCESS) {
            const int result = handle_failed_ubatch(ubatch_b, status);
            handle_failed_ubatch(ubatch_a, status);
            return result;
        }

        extract_ubatch(res_a, ubatch_a, n_outputs_a, n_outputs_prev, n_tokens_prev, sched.get());
        n_outputs_prev += n_outputs_a;
        n_tokens_prev  += ubatch_a.n_tokens;
        n_ubatches_tp++; // WP_TP_TRACE only; see tp_trace_decode() below
        extract_ubatch(res_b, ubatch_b, n_outputs_b, n_outputs_prev, n_tokens_prev, sched_overlap.get());
        n_outputs_prev += n_outputs_b;
        n_tokens_prev  += ubatch_b.n_tokens;
        n_ubatches_tp++; // WP_TP_TRACE only; see tp_trace_decode() below

        if (!mctx->next()) {
            break;
        }
    }

    if (continuous_overlap && tp_shard_rolling) {
        LLAMA_LOG_INFO("%s: TP rolling overlap (shard)%s, split=%u, n_ubatch=%u, sub-batch=%u\n",
                       __func__, tp_shard_driven ? " (segment pairs)" : " (SERIAL FALLBACK)",
                       overlap_split, cparams.n_ubatch, memory_ubatch);
    } else if (continuous_overlap) {
        LLAMA_LOG_INFO("%s: meta overlap mode=%s%s, split=%u, n_ubatch=%u, sub-batch=%u\n",
                       __func__, meta_overlap_mode_name(overlap_mode),
                       overlap_mode == meta_overlap_mode::rolling
                           ? (rolling_fast_path ? " (sliding window)" : " (PAIRED FALLBACK)") : "",
                       overlap_split, cparams.n_ubatch, memory_ubatch);
    }

    if (layer_inp_dev && ev_layer_inp_written) {
        ggml_backend_event_record(ev_layer_inp_written.get(), layer_inp_backend);
    }
    if (write_h_nextn) {
        ggml_backend_event_record(ev_h_nextn_written.get(), h_nextn_backend);
        ev_h_nextn_written_recorded = true;
    }
    if (state_src) {
        if (state_backend) {
            ggml_backend_event_record(state_src->ev_h_nextn_read.get(), state_backend);
            state_src->ev_h_nextn_read_recorded = true;
        } else {
            synchronize();
        }
    }
    if (inject_src) {
        if (inject_backend) {
            ggml_backend_event_record(inject_src->ev_layer_inp_read.get(), inject_backend);
            inject_src->ev_layer_inp_read_recorded = true;
        } else {
            synchronize();
        }
    }

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    // Cross-host tensor parallelism, WP_TP_TRACE=1: one line per decode on BOTH ranks carrying
    // every number the two of them must agree on. Diffing the leader's and the follower's traces
    // line by line is what turns "the second request answers EOS" into a specific first
    // disagreement. Off by default, and unreachable without --tp-world.
    if (tp_enabled()) {
        tp_trace_decode(/*is_encode =*/ false, n_tokens_all, n_outputs_all, n_ubatches_tp,
                batch_inp.tokens.front().pos[0], batch_inp.tokens.back().pos[0]);
    }

    return 0;
}

//
// output
//

static uint32_t llama_context_layer_inp_size(const llama_model & model) {
    const auto & hparams = model.hparams;
    if (model.arch == LLM_ARCH_DEEPSEEK4) {
        // MAD-LAB: DSpark layer-input taps collapse hyper-connection streams.
        return hparams.n_embd;
    }
    return hparams.n_embd;
}

uint32_t llama_context::output_reserve(int32_t n_outputs) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd_layer_inp = llama_context_layer_inp_size(model);
    const auto n_embd_out = hparams.n_embd_out();

    bool has_logits     = !cparams.embeddings || graph_has_logits;
    bool has_embd       = cparams.embeddings;
    bool has_embd_nextn = cparams.embeddings_nextn;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    // Vocab logits are only needed for the decode/spec window. DSpark prefill
    // asks for hundreds of *embedding* rows; sizing logits by that request is
    // what parked n_vocab*2048 in host pinned memory after the sampling copies were cut.
    //
    // MAD-LAB: gate this on llm_arch_caps_lm_head_rows(), the SAME predicate the
    // graph uses in cap_lm_head_rows(). Capping unconditionally was a bug: only
    // DEEPSEEK4/DFLASH graphs slice the head, so for every other arch the graph
    // still emitted all n_outputs rows into a 32-row buffer and decode() aborted
    // on `(dst_row + n_copy)*n_vocab <= logits.size`. The pooling exemption stays
    // because cap_lm_head_rows() exempts pooling graphs too.
    //
    // MAD-LAB: DFlash2 exports (model.dflash_selector_hidden != nullptr) are
    // exempted here too, mirroring the same predicate the graph uses in
    // src/models/dflash.cpp's DFlash decoder to skip cap_lm_head_rows() --
    // the selector head needs full per-token logits, so the output buffer
    // must be sized for n_outputs_max rows, not the 32-row cap.
    const bool cap_logit_rows =
        llm_arch_caps_lm_head_rows(model.arch) &&
        !model.dflash_selector_hidden &&
        !(cparams.embeddings &&
          (cparams.pooling_type == LLAMA_POOLING_TYPE_MEAN ||
           cparams.pooling_type == LLAMA_POOLING_TYPE_RANK));

    const int64_t n_logit_rows = has_logits
        ? (cap_logit_rows ? std::min(n_outputs_max, (int64_t) k_draft_graph_tokens)
                          : n_outputs_max)
        : 0;

    logits.size     = has_logits     ? n_vocab*n_logit_rows      : 0;
    embd.size       = has_embd       ? n_embd_out*n_outputs_max  : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_out*n_outputs_max  : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        // unmasked: nextn row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        embd_nextn.size = (size_t) n_embd_out * n_batch;
    }

    for (size_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        // An externally supplied layer needs exactly the same host buffer; only the
        // producer differs (the wire, not this context's graph). With the device buffer
        // on, the enabled layer inputs live there instead of on the host.
        if ((cparams.embeddings_layer_inp[il] && !cparams.embeddings_layer_inp_dev) || cparams.embeddings_layer_inp_external[il]) {
            embd_layer_inp_float_count += (size_t) n_embd_layer_inp * n_batch;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    // Sampling only runs on the decode/spec window (a handful of rows). Prefill
    // that asks for many logit rows still needs `logits`, not 3 extra vocab
    // copies — those are what turned a 1 GiB logits buffer into ~4 GiB of
    // pinned host memory and parked it for the process lifetime.
    const bool has_sampling = !sampling.samplers.empty() &&
                              n_outputs_max <= (int64_t) k_draft_graph_tokens;
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + embd_nextn.size + embd_layer_inp_float_count + backend_float_count) * sizeof(float) +
        (                                                                         backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
        LLAMA_LOG_INFO("%s: host logits rows = %u (requested=%ld n_outputs_max=%ld) buffer = %.2f MiB\n",
                __func__, (unsigned) n_logit_rows, (long) n_outputs, (long) n_outputs_max,
                new_size / (1024.0 * 1024.0));
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn ? buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if ((cparams.embeddings_layer_inp[il] && !cparams.embeddings_layer_inp_dev) || cparams.embeddings_layer_inp_external[il]) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd_layer_inp * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);

    return n_outputs_max;
}

bool llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens,
                                         ggml_backend_sched_t sched_override, size_t n_batch_tokens) {
    ggml_backend_sched_t sched_active = sched_override ? sched_override : sched.get();
    bool extracted = false;
    if (cparams.embeddings_layer_inp_dev) {
        return extracted;
    }
    // this whole ubatch lies before the rows the consumer reads (llama_set_layer_inp_tail):
    // skip its copies, but report the rows as present so the batch bookkeeping stays in step
    const bool skip_rows = layer_inp_tail > 0 && n_batch_tokens > 0 &&
                           token_offset + n_tokens + (size_t) layer_inp_tail <= n_batch_tokens;
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t && res->layer_inp_skipped) {
            const size_t row_floats = (size_t) llama_context_layer_inp_size(model);
            GGML_ASSERT((token_offset + n_tokens) * row_floats <= embd_layer_inp[il].size);
            std::memset(embd_layer_inp[il].data + token_offset * row_floats, 0, n_tokens * row_floats * sizeof(float));
            extracted = true; // zero rows still occupy batch positions: embd_batch_idxs must stay in step
            continue;
        }
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }
        if (skip_rows) {
            extracted = true;
            continue;
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);

        // One row per token, as wide as the host buffer's rows. A tap past DS4.1's CED
        // seam under the prefill trim carries only the ubatch's trailing rows (DSpark
        // reads just its n_swa window of them): land those on the LAST rows and zero
        // the leading ones.
        const size_t row_floats = (size_t) llama_context_layer_inp_size(model);
        GGML_ASSERT(row_floats > 0);
        GGML_ASSERT(nfloats % row_floats == 0);
        const size_t t_rows = nfloats / row_floats;
        GGML_ASSERT(t_rows <= n_tokens);
        if (t_rows < n_tokens) {
            GGML_ASSERT((token_offset + n_tokens) * row_floats <= embd_layer_inp[il].size);
            std::memset(embd_layer_inp[il].data + token_offset * row_floats, 0,
                        (n_tokens - t_rows) * row_floats * sizeof(float));
        }
        const size_t dst_offset = (token_offset + n_tokens - t_rows) * row_floats;
        GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);

        // Pure views/reshapes used as layer-input taps may not receive a sched
        // backend; walk view_src to the tensor that owns the buffer.
        ggml_backend_t backend = nullptr;
        for (ggml_tensor * cur = t; cur != nullptr; cur = cur->view_src) {
            backend = ggml_backend_sched_get_tensor_backend(sched_active, cur);
            if (backend != nullptr) {
                break;
            }
        }
        GGML_ASSERT(backend != nullptr);
        // Tensor-split backends require a zero source offset.
        ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);

        // MAD-LAB (WP_LAYER_INP_NARROW_SYNC): record an event on the SAME
        // backend right after issuing the copy above, so
        // sync_embeddings_layer_inp() can wait for exactly this layer's copy
        // instead of a full ctx->synchronize(). Always track the backend
        // (cheap, needed as the fallback below); only pay for event_new()
        // when the narrow path is actually enabled. Events are created once
        // per lid and re-recorded (not reallocated) on every later
        // extraction, same pattern as nextn_stage_event in llama-context.h --
        // waiting on the latest recording implies every earlier one on that
        // backend's stream already completed (streams execute in issue
        // order), so this is correct even if extraction for a given lid
        // happens more than once before it is read.
        if (embd_layer_inp_backend.size() <= il) {
            embd_layer_inp_backend.resize(embd_layer_inp.size(), nullptr);
        }
        embd_layer_inp_backend[il] = backend;

        if (wp_layer_inp_narrow_sync_enabled()) {
            if (embd_layer_inp_event.size() <= il) {
                embd_layer_inp_event.resize(embd_layer_inp.size(), nullptr);
            }
            if (embd_layer_inp_event[il] == nullptr) {
                embd_layer_inp_event[il] = ggml_backend_event_new(ggml_backend_get_device(backend));
            }
            if (embd_layer_inp_event[il] != nullptr) {
                ggml_backend_event_record(embd_layer_inp_event[il], backend);
            }
        }
        extracted = true;
    }
    return extracted;
}

void llama_context::output_reorder() {
    const uint64_t n_vocab          = model.vocab.n_tokens();
    const uint64_t n_embd           = model.hparams.n_embd;
    // upstream: embd rows are n_embd_out wide (hc_mult * n_embd on DS4).
    const uint64_t n_embd_out       = model.hparams.n_embd_out();
    // n_embd_nextn is only set when the LOCAL graph produces the nextn tap.
    // A pipeline-band head keeps embd_nextn as a landing zone for the tail
    // segment's wire sideband (filled AFTER decode by the server), so
    // size > 0 with width == 0 is legitimate there -- the swap loop below is
    // then a no-op, which is correct: wire data arrives already in batch order.
    // (Was a hard assert; relaxed 2026-08-15 for dense-segment MTP.)
    // ours: the per-layer-input capture has its own row width.
    const uint64_t n_embd_layer_inp = llama_context_layer_inp_size(model);
    GGML_UNUSED(n_embd);

    if (!output_swaps.empty()) {
        wp_materialize_logits(); // the swaps permute logits rows
    }
    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        const uint64_t n_logit_rows = n_vocab > 0 ? (uint64_t) (logits.size / n_vocab) : 0;
        if (wp_argmax_valid && i0 < wp_argmax.size() && i1 < wp_argmax.size()) {
            std::swap(wp_argmax[i0], wp_argmax[i1]);
        }
        if (wp_topk_valid && wp_topk_kc > 0 && (i0 + 1)*wp_topk_kc <= wp_topk_ids.size() && (i1 + 1)*wp_topk_kc <= wp_topk_ids.size()) {
            for (int64_t k = 0; k < wp_topk_kc; ++k) {
                std::swap(wp_topk_ids[i0*wp_topk_kc + k], wp_topk_ids[i1*wp_topk_kc + k]);
                std::swap(wp_topk_vals[i0*wp_topk_kc + k], wp_topk_vals[i1*wp_topk_kc + k]);
            }
        }
        if (logits.size > 0 && i0 < n_logit_rows && i1 < n_logit_rows) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd.data[i0*n_embd_out + k], embd.data[i1*n_embd_out + k]);
            }
        }

        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            for (uint64_t k = 0; k < n_embd_nextn; k++) {
                std::swap(embd_nextn.data[i0*n_embd_nextn + k], embd_nextn.data[i1*n_embd_nextn + k]);
            }
        }

        if (!sampling.samplers.empty() && sampling.logits.size > 0) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.sampled.data[i0],     sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
    }

    output_swaps.clear();

    // [TAG_EXTRACT_TARGET_EMBEDDINGS]
    // Layer inputs and unmasked NextN embeddings contain all token rows, independent of logits selection.
    for (size_t i = 0; i < embd_batch_idxs.size(); ++i) {
        while (embd_batch_idxs[i] != (int32_t) i) {
            const int32_t j = embd_batch_idxs[i];
            GGML_ASSERT(j >= 0 && (size_t) j < embd_batch_idxs.size());
            // fork: nextn rows are n_embd_nextn wide (0 on a pipeline-band head, whose rows arrive
            // from the wire already in batch order)
            if (embd_nextn.has_data() && !cparams.embeddings_nextn_masked) {
                for (size_t k = 0; k < n_embd_nextn; ++k) {
                    std::swap(embd_nextn.data[i*n_embd_nextn + k], embd_nextn.data[j*n_embd_nextn + k]);
                }
            }
            for (size_t lid = 0; lid < embd_layer_inp.size(); ++lid) {
                auto & layer = embd_layer_inp[lid];
                // fork: externally supplied rows arrive from the wire already in batch order
                if (cparams.embeddings_layer_inp_external[lid] || !layer.has_data()) {
                    continue;
                }
                for (size_t k = 0; k < n_embd_layer_inp; ++k) {
                    std::swap(layer.data[i*n_embd_layer_inp + k], layer.data[j*n_embd_layer_inp + k]);
                }
            }
            std::swap(embd_batch_idxs[i], embd_batch_idxs[j]);
        }
    }
    embd_batch_idxs.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes() const {
    uint32_t res = std::max<uint32_t>(1024u, model.graph_nodes_per_tensor()*model.n_tensors());
    for (const auto & lora : model.loras) {
        res += lora->get_n_nodes();
    }

    // the MoE cache adds a lookup to each MoE layer, and a second expert path with a CPU share (up to ~16 tensors per layer),
    // which the per-tensor estimates above do not cover for models with few tensors per layer
    if (cparams.moe_cache_size > 0) {
        res += 32u*model.hparams.n_layer_all;
    }

    // a quantized KV cache may rotate Q and K (K cache) and V and the attention output (V cache) of each layer,
    // 3 nodes per rotation plus the rotation matrices, which the per-tensor estimate above does not cover for
    // models with few tensors per layer (e.g. fused QKV)
    if (cparams.kv_quantized) {
        res += 16u*model.hparams.n_layer_all;
    }

    // every sampler builds n_outputs_max_per_seq chains, see llm_graph_context::build_sampling
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        res += llama_sampler_backend_n_nodes(sampler) * cparams.n_outputs_max_per_seq;
    }

    if (cparams.training) {
        res *= 4;
    }

    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

// pack sampler outputs into as few sequences as possible before using sequences without samplers
static void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t i = s * n_seq_tokens + t;
            ubatch.n_seq_id[i] = 1;
            ubatch.seq_id[i] = &ubatch.seq_id_unq[s];
        }
    }

    // sequences with a sampler that fit in this ubatch
    std::vector<uint32_t> sampler_seqs;
    std::vector<bool> has_sampler(n_seqs, false);
    for (const auto & entry : samplers) {
        const llama_seq_id seq_id = entry.first;
        if (seq_id < 0 || (uint32_t) seq_id >= n_seqs) {
            continue;
        }

        sampler_seqs.push_back(seq_id);
        has_sampler[seq_id] = true;
    }

    uint32_t n_outputs_set = 0;

    const uint32_t n_outputs_per_seq = std::min(n_seq_tokens, n_outputs_max_per_seq);
    for (uint32_t s : sampler_seqs) {
        if (n_outputs_set >= n_outputs) {
            break;
        }

        for (uint32_t t = 0; t < n_outputs_per_seq && n_outputs_set < n_outputs; ++t) {
            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    // use sequences without samplers for any remaining outputs
    for (uint32_t t = 0; t < n_seq_tokens && n_outputs_set < n_outputs; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_outputs_set < n_outputs; ++s) {
            if (has_sampler[s]) {
                continue;
            }

            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1);

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    // For embedding models with mean/rank pooling, build_pooling multiplies t_embd (reduced to
    // [n_outputs, ...] via out_ids) by inp_mean of shape [n_tokens, n_seqs], which requires
    // n_outputs == n_tokens. Rounding n_tokens up to a multiple of n_seqs above can break that
    // invariant (callers compute n_outputs from the unrounded n_tokens), so re-establish it here.
    if (cparams.embeddings &&
        (cparams.pooling_type == LLAMA_POOLING_TYPE_MEAN || cparams.pooling_type == LLAMA_POOLING_TYPE_RANK) &&
        n_outputs != n_tokens) {
        n_outputs = n_tokens;
    }

    // reserve always drives THIS context's scheduler, never a slot's; pin it so
    // sched_cur() cannot hand a stale slot scheduler to graph_params/pins below
    sched_active = sched.get();

    ggml_backend_sched_reset(sched.get());

    // when the scheduler is reset, we cannot reuse the old graph, so we reset the previous graph result to prevent that
    wp_reset_graph_results();

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, cparams.n_outputs_max_per_seq);

    auto * res = gf_res_reserve.get();

    const auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type));

    res->reset();

    auto * gf = model.build_graph(gparams);

    // check the graph before scheduling: cross-backend copies break the producer chain that the check follows
    if (!hadamard_verified && gf && (!model.hdmd.rot.empty() || !model.hdmd.inv.empty())) {
        llama_verify_hadamard_graph(gf, model.hdmd.rot, model.hdmd.inv, moe_cache.get());
        hadamard_verified = true;
    }

    this->n_input_tensors = llama_graph_n_input_tensors(gf);
    this->n_outputs = save_n_outputs;

    // RESERVE_DUMP: debug dump of the largest intermediate tensors of the reserve graph.
    // Enabled by LLAMA_RESERVE_DUMP=<nonzero int>, read once. Runs before scheduling,
    // so intermediates have no buffer yet; weights / KV cache (buffer set) and views are skipped.
    {
        static const bool reserve_dump = []() {
            const char * e = getenv("LLAMA_RESERVE_DUMP");
            return e != nullptr && atoi(e) != 0;
        }();

        if (reserve_dump && gf) {
            std::unordered_set<const ggml_tensor *> seen;
            std::vector<std::pair<size_t, const ggml_tensor *>> items;
            size_t total = 0;

            auto consider = [&](const ggml_tensor * t) {
                if (t == nullptr || t->buffer != nullptr || t->view_src != nullptr) {
                    return;
                }
                if (!seen.insert(t).second) {
                    return;
                }
                const size_t nb = ggml_nbytes(t);
                items.emplace_back(nb, t);
                total += nb;
            };

            const int n_nodes_dump = ggml_graph_n_nodes(gf);
            for (int i = 0; i < n_nodes_dump; ++i) {
                const ggml_tensor * node = ggml_graph_node(gf, i);
                consider(node);
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    consider(node->src[s]);
                }
            }

            std::sort(items.begin(), items.end(), [](const auto & a, const auto & b) {
                return a.first > b.first;
            });

            const size_t n_show = std::min<size_t>(items.size(), 20);
            for (size_t i = 0; i < n_show; ++i) {
                const ggml_tensor * t = items[i].second;
                LLAMA_LOG_WARN("RESERVE_DUMP n_tokens=%u n_outputs=%u: %8.2f MiB  %-12s %-6s [%lld, %lld, %lld, %lld]  %s\n",
                        n_tokens, n_outputs, items[i].first / (1024.0 * 1024.0),
                        ggml_op_desc(t), ggml_type_name(t->type),
                        (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
                        ggml_get_name(t));
            }
            LLAMA_LOG_WARN("RESERVE_DUMP total intermediate %.2f MiB over %zu tensors\n",
                    total / (1024.0 * 1024.0), items.size());
        }
    }

    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched.get(), gf);
        }
    } else if (!ggml_backend_sched_reserve(sched.get(), gf)) {
        GGML_ASSERT(!sizes);
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        return nullptr;
    }

    return gf;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype,
                  ggml_backend_sched_t sched_override) const {
    ggml_backend_sched_t sched_active = sched_override ? sched_override : sched.get();
    return {
        /*.model       =*/ &model,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ sched_active,
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.ml8_reg     =*/ &model.ml8_reg,
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        // MAD-LAB: pass the borrowed or owned dispatcher to graph construction.
        /*.expert_dispatch =*/ expert_dispatch,
        /*.moe_cache   =*/ moe_cache.get(),
        /*.layer_inp_dev =*/ layer_inp_dev,
        /*.layer_inp_src =*/ supports_embd_row() ? cparams.ctx_other->get_layer_inp_dev() : nullptr,
        /*.h_nextn_dev   =*/ cparams.embeddings_nextn_dev ? h_nextn_dev : nullptr,
        /*.h_nextn_src   =*/ supports_state_row() ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr,
        /*.w_scales    =*/ &model.w_scales,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ graph_get_cb(sched_active),
        /*.res         =*/ res,
    };
}

void llama_context::sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data) {
    // reallocating after the backend assignments changed is expected, trace only the unexpected ones
    if (backend_ids_changed) {
        return;
    }

    auto * lctx = static_cast<llama_context *>(user_data);

    if (graph_size_changed) {
        lctx->n_reallocs_diff++;
    } else {
        lctx->n_reallocs_same++;
    }

    LLAMA_LOG_INFO("%s: graph reallocation: nodes = %d (changed = %d), splits = %d, n_same = %d, n_diff = %d\n",
            __func__, ggml_graph_n_nodes(gf), graph_size_changed, ggml_backend_sched_get_n_splits(sched),
            lctx->n_reallocs_same, lctx->n_reallocs_diff);
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched,
        ggml_backend_sched_t sched_override,
            ggml_cgraph * gf_pair,
        ggml_backend_sched_t sched_pair) {
    ggml_backend_sched_t sched_active = sched_override ? sched_override : sched.get();
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    decltype(ggml_threadpool_pause) * pause_fn = nullptr;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
        pause_fn = (decltype(ggml_threadpool_pause) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_pause");
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    copy_experts.reset();

    // WP_PAGED_BATCH: mark each MUL_MAT_ID and its ids-producer as batch-range
    // break points before the scheduler splits/computes gf, so the eval-cb can
    // isolate every routing op (fixes the batched-MoE read-before-produce fault).
    // No-op unless the pager is active; cheap (cached, skips when topology unchanged).
    if (model.wp_pager) {
        model.wp_pager->mark_routing_boundaries(gf);
        if (gf_pair != nullptr) {
            model.wp_pager->mark_routing_boundaries(gf_pair);
        }
    }

    if (gf_pair != nullptr) {
        GGML_ASSERT(sched_pair != nullptr);
    }
    // The scheduler's own split-input copies (ggml_backend_tensor_copy from CPU input tensors)
    // go through the same synchronous upload path as set_inputs(); stage them on this
    // context's stream too, or the host drains the device at every ubatch's split boundary.
    const wp_input_async_scope input_async(backends, input_async_eligible());
    // WP_SPINE_SPAN_TRACE: graph thread timeline (see pipe-span-trace.h). Off = one branch.
    pipe_span::ThreadGuard span_graph(pipe_span::ROLE_GRAPH);
    auto status = [&] {
        pipe_span::Scope span_prep(pipe_span::S_GRAPH_PREP, -1, 0, 0);
        return gf_pair != nullptr
            ? ggml_backend_sched_graph_compute_async_pair(sched_active, gf, sched_pair, gf_pair)
            : ggml_backend_sched_graph_compute_async(sched_active, gf);
    }();
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // stop polling while the other backends wrap up
    if (tp != nullptr && pause_fn != nullptr && ggml_backend_sched_get_n_splits(sched.get()) > 1) {
        pause_fn(tp);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

bool llama_context::sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);

    // the slot maps of the MoE cache
    if (lctx->moe_cache && lctx->moe_cache->copy(backend, src, dst, graph)) {
        return true;
    }

    auto & st = lctx->copy_experts;

    // the ids must be computed before the split starts, so only the first node of the split is considered
    if (ggml_graph_n_nodes(graph) == 0) {
        return false;
    }
    const ggml_tensor * node = ggml_graph_node(graph, 0);
    if (node->op != GGML_OP_MUL_MAT_ID || node->src[0] != dst) {
        return false;
    }

    // Later loop passes can select different experts from the same device copy.
    // TODO: copy only the experts needed by each pass (see #32807 and #32809).
    if (lctx->model.arch == LLM_ARCH_INKLING2_LOOP) {
        return false;
    }

    const ggml_tensor * ids = node->src[2];
    if (ggml_nelements(ids) == 0) {
        return true;
    }

    const int64_t n_expert    = src->ne[2];
    const size_t  expert_size = src->nb[2];

    if (ids != st.ids || (int64_t) st.used.size() != n_expert) {
        st.ids_data.resize(ggml_nbytes(ids)/sizeof(int32_t));
        ggml_backend_tensor_get_async(backend, ids, st.ids_data.data(), 0, ggml_nbytes(ids));
        ggml_backend_synchronize(backend);

        st.used.assign(n_expert, false);
        for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
            for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
                const int32_t id = st.ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];
                GGML_ASSERT(id >= 0 && id < n_expert);
                st.used[id] = true;
            }
        }

        st.ids = ids;
    }

    // group consecutive experts and copy them together
    for (int64_t first = 0; first < n_expert; ) {
        if (!st.used[first]) {
            first++;
            continue;
        }
        int64_t last = first;
        while (last + 1 < n_expert && st.used[last + 1]) {
            last++;
        }

        // the experts in the MoE cache are copied from device memory, the others are uploaded
        int64_t next = first;
        for (int64_t e = first; e <= last && lctx->moe_cache; ) {
            const int64_t n = lctx->moe_cache->copy_experts(backend, src, dst, e, last);
            if (n == 0) {
                e++;
                continue;
            }
            if (next < e) {
                ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + next*expert_size, next*expert_size, (e - next)*expert_size);
            }
            e   += n;
            next = e;
        }

        // copy a bit extra to ensure there are no NaNs in the padding of the last expert, this is necessary for MMQ in the CUDA backend
        const size_t offset  = next*expert_size;
        const size_t padding = last < n_expert - 1 ? std::min<size_t>(expert_size, 512) : 0;
        const size_t size    = (last + 1 - next)*expert_size + padding;
        if (size > 0) {
            ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + offset, offset, size);
        }

        first = last + 1;
    }

    return true;
}

llm_graph_cb llama_context::graph_get_cb(ggml_backend_sched_t sched_override) const {
    ggml_backend_sched_t sched_active = sched_override ? sched_override : sched.get();
    // WP hetero (experts on paging GPU, attn on resident): resolve once.
    // FFN-island weights (ffn_norm / gate_inp / shexp) live on the paging buft.
    ggml_backend_t backend_paging = nullptr;
    const bool wp_hetero =
        model.wp_pager != nullptr && model.n_devices() > 1 && model.has_tensor_overrides();
    if (wp_hetero && !model.layers.empty()) {
        const ggml_tensor * w = model.layers[0].ffn_norm;
        if (w == nullptr) {
            w = model.layers[0].ffn_gate_inp;
        }
        if (w == nullptr) {
            w = model.layers[0].ffn_down_shexp;
        }
        if (w != nullptr && w->buffer != nullptr) {
            ggml_backend_dev_t pdev =
                ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w->buffer));
            for (const auto & backend : backends) {
                if (ggml_backend_get_device(backend.get()) == pdev) {
                    backend_paging = backend.get();
                    break;
                }
            }
        }
    }

    return [this, wp_hetero, backend_paging, sched_active](
                   const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > model.hparams.n_layer_all;
        if (ubatch.n_tokens < 32 || full_offload) {
            if (wp_hetero && backend_paging != nullptr) {
                // Under WP router, layer-home is the resident/eGPU (FA+KV).
                // Pinning every "norm" there yanks ffn_norm onto the other GPU and then
                // restages the whole MoE chain (ffn_moe_*) across the link.
                // Keep FFN-island activations on the paging GPU instead.
                // Only FFN-island names. Do NOT pin generic hc_pre/hc_mixes/etc
                // (shared by attn HC on the resident GPU).
                const bool ffn_island =
                    strcmp(name, "ffn_norm") == 0 ||
                    strcmp(name, "ffn_shexp") == 0 ||
                    strcmp(name, "ffn_out") == 0 ||
                    strcmp(name, "l_out") == 0 ||
                    // upstream renamed the DS4 per-layer output tensor l_out -> l_last
                    // in the 2026-07-31 sync; match both or the island pin silently
                    // stops firing on DeepSeek V4 and the MoE chain restages over TB3.
                    strcmp(name, "l_last") == 0 ||
                    strncmp(name, "ffn_moe_", 8) == 0 ||
                    strncmp(name, "hc_ffn", 6) == 0;

                if (ffn_island && ggml_backend_supports_op(backend_paging, cur)) {
                    ggml_backend_sched_set_tensor_backend(sched_active, cur, backend_paging);
                }
                // Deliberately skip the generic "norm" -> layer-home pin.
                return;
            }

            if (il != -1 && (strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0)) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched_active, cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    // Size-only: account for the encoded size without pulling the rows off the
    // device. Must stay in step with llama_io_write_i::write_tensor_as().
    void write_tensor_as(ggml_tensor * /* tensor */, size_t /* offset */, size_t n_rows, size_t n_per_row, ggml_type dst_type) override {
        if (skip_tensors) {
            return;
        }

        size_written += n_rows * ggml_row_size(dst_type, n_per_row);
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

class llama_io_write_host : public llama_io_write_i {
public:
    llama_io_write_host(
            uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_write_host() {
        if (winfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(winfos.size());
        offsets.reserve(winfos.size());
        sizes.reserve(winfos.size());
        data_offsets.reserve(winfos.size());

        for (const auto & winfo : winfos) {
            tensors.push_back(winfo.tensor);
            offsets.push_back(winfo.offset);
            sizes.push_back(winfo.size);
            data_offsets.push_back(winfo.data_offset);
        }

        std::vector<const ggml_tensor *> const_tensors(tensors.begin(), tensors.end());
        ggml_backend_tensor_get_n(const_tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), winfos.size());
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later during destruction
        winfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;
};

// MAD-LAB (WP_CKPT_ASYNC): async twin of llama_io_write_host, used only by
// llama_ckpt_async_capture() below. Writes plain bytes (magic/seq_id) into
// pinned host staging synchronously (cheap, a handful of bytes), but issues
// every write_tensor() as ggml_backend_tensor_get_async() on that tensor's
// OWN backend/stream instead of a blocking ggml_backend_tensor_get(). No
// per-copy wait here: the caller (llama_ckpt_async_capture) calls finish()
// once, after every write_tensor() has been issued, to record ONE
// completion event per backend actually touched -- CUDA/HIP streams execute
// in issue order, so an event recorded after the LAST copy to a given
// backend only fires once every earlier copy to that same backend has
// landed too. Bytes land in `ptr` (pinned) at the exact same offsets a
// llama_io_write_host would have used, so the resulting buffer is
// byte-identical once the caller waits on those events.
class llama_io_write_host_async : public llama_io_write_i {
public:
    llama_io_write_host_async(ggml_backend_sched_t sched, uint8_t * p, size_t len)
        : sched(sched), ptr(p), buf_size(len) {}

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        if (backend == nullptr) {
            // Not part of the scheduled graph (shouldn't happen for live KV/recurrent
            // state tensors) -- fall back to a blocking copy rather than leave the
            // region unfilled.
            ggml_backend_tensor_get(tensor, ptr, offset, size);
        } else {
            ggml_backend_tensor_get_async(backend, tensor, ptr, offset, size);
            touched.insert(backend);
        }

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

    // Call once, after every write()/write_tensor() call has been issued.
    // Returns one completion event per backend actually used; empty (but
    // still valid -- everything already landed) if no backend supported
    // events, in which case this already synchronously drained whichever
    // backends lacked one.
    //
    // Transparently correct for `backend == the meta/TP backend` (recurrent/
    // hybrid state under tensor-split lands there, see
    // ggml_backend_meta_get_tensor_async's segmented branch above): the meta
    // device's event iface (ggml-backend-meta.cpp's
    // ggml_backend_meta_device_event_new/_free/_synchronize, wired at
    // ggml_backend_meta_device_iface) allocates one real event PER SIMPLE
    // DEVICE and ggml_backend_event_record()/synchronize() fan out to every
    // one of them (ggml_backend_meta_event_record/_wait, wired at
    // ggml_backend_meta_i) -- so calling ggml_backend_get_device()/
    // ggml_backend_event_new()/ggml_backend_event_record() on the meta
    // backend here already does the "one event per simple backend touched"
    // that a hand-rolled ggml_backend_meta_simple_backend() loop would, with
    // no special-casing needed.
    std::vector<ggml_backend_event_t> finish() {
        std::vector<ggml_backend_event_t> events;
        events.reserve(touched.size());
        for (ggml_backend_t backend : touched) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            ggml_backend_event_t ev = dev != nullptr ? ggml_backend_event_new(dev) : nullptr;
            if (ev != nullptr) {
                ggml_backend_event_record(ev, backend);
                events.push_back(ev);
            } else {
                // No event support on this device -- the only safe fallback is to
                // drain it here, synchronously, before finish() returns.
                ggml_backend_synchronize(backend);
            }
        }
        return events;
    }

private:
    ggml_backend_sched_t sched;
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;
    std::set<ggml_backend_t> touched;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_read_host() {
        if (rinfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(rinfos.size());
        offsets.reserve(rinfos.size());
        sizes.reserve(rinfos.size());
        data_offsets.reserve(rinfos.size());

        for (const auto & rinfo : rinfos) {
            tensors.push_back(rinfo.tensor);
            offsets.push_back(rinfo.offset);
            sizes.push_back(rinfo.size);
            data_offsets.push_back(rinfo.data_offset);
        }

        ggml_backend_tensor_set_n(tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), rinfos.size());
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for later during destruction
        rinfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void discard() override {
        rinfos.clear();
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    const uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        ggml_backend_tensor_set(tensor, temp_buffer.data(), offset, size);
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs)  {
    }

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            GGML_ASSERT(winfo.size % ggml_type_size(winfo.tensor->type) == 0);
            const int64_t n = winfo.size/ggml_type_size(winfo.tensor->type)*ggml_blck_size(winfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            std::vector<const ggml_tensor *> srcs(mbuf_cur.org.begin(), mbuf_cur.org.end());
            std::vector<ggml_tensor *> dsts(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
            ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.org.size());
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs) {
    }

    ~llama_io_read_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            GGML_ASSERT(rinfo.size % ggml_type_size(rinfo.tensor->type) == 0);
            const int64_t n = rinfo.size/ggml_type_size(rinfo.tensor->type)*ggml_blck_size(rinfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            if (mbuf_cur.n_tensors == mbuf.n_tensors) {
                // an equal tensor count does not imply the same chunking, e.g. save ranges [2,1] vs restore runs [1,2]
                bool same_chunking = true;
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    if (ggml_nbytes(mbuf_cur.cpy[i]) != ggml_nbytes(mbuf.org[i])) {
                        same_chunking = false;
                        break;
                    }
                }

                if (same_chunking) {
                    // same chunking: copy 1:1 by index
                    std::vector<const ggml_tensor *> srcs(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
                    std::vector<ggml_tensor *> dsts(mbuf.org.begin(), mbuf.org.end());
                    ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.cpy.size());
                    continue;
                }
            }

            // different chunking: copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org)
            // with a byte cursor. Write and read enumerate the same logical data in the same order but may chunk
            // it differently (even with an equal number of tensors), so copy across tensor boundaries rather than
            // 1:1 by index.
            const size_t total = mbuf_cur.total_size;

            ggml_init_params params_scratch = {
                /*.mem_size   =*/ 2*(mbuf_cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx_scratch = ggml_init(params_scratch);

            size_t src_pos  = 0;
            size_t dst_pos  = 0;
            size_t src_j    = 0;
            size_t dst_i    = 0;
            size_t src_base = 0;
            size_t dst_base = 0;

            std::vector<const ggml_tensor *> chunk_srcs;
            std::vector<ggml_tensor *> chunk_dsts;
            chunk_srcs.reserve(mbuf_cur.cpy.size() + mbuf.org.size());
            chunk_dsts.reserve(mbuf_cur.cpy.size() + mbuf.org.size());

            while (src_pos < total) {
                const auto & src_t = mbuf_cur.cpy[src_j];
                const auto & dst_t = mbuf.org[dst_i];

                const size_t src_size = ggml_nbytes(src_t);
                const size_t dst_size = ggml_nbytes(dst_t);

                const size_t src_off  = src_pos - src_base;
                const size_t dst_off  = dst_pos - dst_base;

                const size_t n_copy = std::min(src_size - src_off, dst_size - dst_off);

                GGML_ASSERT(n_copy % ggml_type_size(src_t->type) == 0);
                const int64_t n_el = n_copy / ggml_type_size(src_t->type) * ggml_blck_size(src_t->type);

                auto * src_v = ggml_view_1d(ctx_scratch, src_t, n_el, src_off);
                ggml_backend_view_init(src_v);
                auto * dst_v = ggml_view_1d(ctx_scratch, dst_t, n_el, dst_off);
                ggml_backend_view_init(dst_v);

                chunk_srcs.push_back(src_v);
                chunk_dsts.push_back(dst_v);

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    ++src_j;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    ++dst_i;
                }
            }

            GGML_ASSERT(src_pos == total && dst_pos == total);
            // any tensors left unvisited hold no data
            for (size_t i = src_j; i < mbuf_cur.cpy.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf_cur.cpy[i]) == 0);
            }
            for (size_t i = dst_i; i < mbuf.org.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i]) == 0);
            }

            ggml_backend_tensor_copy_n(chunk_srcs.data(), chunk_dsts.data(), chunk_srcs.size());

            ggml_free(ctx_scratch);
        }

        GGML_ASSERT(buf_size == 0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});
    }

    void discard() override {
        rinfos.clear();
        buf_size = 0;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_host io(dst, size);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    llama_io_read_host io(src, size);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_write_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id]);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size);
    }

    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

// MAD-LAB (WP_CKPT_ASYNC): opaque handle returned by llama_ckpt_async_capture()
// (declared in llama-ext.h). Does NOT own pinned memory -- `pinned_base`/
// `slot` point into one of llama_context's persistent pinned pool slots
// (llama_context::ckpt_pinned_tgt/dft, llama-context.h) -- only the small
// bookkeeping (events + where the final bytes go) is owned here. `done`
// makes finish() idempotent: whichever runs first, an explicit
// llama_ckpt_async_wait() (checkpoint consumed/evicted) or the pinned pool
// reclaiming `slot` for a later capture (llama_context::ckpt_async_capture()),
// correctly lands the bytes exactly once; the other becomes a no-op.
struct llama_ckpt_async_state {
    std::vector<ggml_backend_event_t> events;
    uint8_t *                         dst         = nullptr;
    size_t                            size        = 0;
    void *                            pinned_base = nullptr;
    llama_context::pinned_slot *      slot        = nullptr; // non-owning; may outlive this state
    llama_context *                   owner_ctx   = nullptr; // non-owning; nulled by ckpt_async_teardown() before it can dangle -- see llama-context.h's ckpt_async_live
    bool                              done        = false;
    // Set by llama_ckpt_async_abandon(): nobody owns/will-wait-on this handle
    // any more, so whichever of {a pool slot reclaim, context teardown} next
    // calls llama_ckpt_async_state_finish() on it must also delete it and
    // deregister it from ckpt_async_live -- see both call sites below.
    bool                              abandoned   = false;
};

// MAD-LAB (WP_CKPT_ASYNC_LOG=1): trace who forces a wait on an async
// checkpoint capture and why -- read once, shared by every wait site in this
// file and in common/common.cpp's wait_tgt()/wait_dft().
static bool llama_ckpt_async_log_enabled() {
    static const bool v = [] {
        const char * env = std::getenv("WP_CKPT_ASYNC_LOG");
        return env != nullptr && env[0] == '1';
    }();
    return v;
}

// Lands `state`'s bytes into its `dst` if not already done: synchronizes and
// frees its events, then does the (fast, host-to-host) copy out of the pinned
// slot. Never touches `state->slot` itself (the pool's ggml_backend_buffer_ptr
// is not owned here) or deletes `state` (the caller decides that -- see
// llama_ckpt_async_wait() and the reclaim step in ckpt_async_capture()).
static void llama_ckpt_async_state_finish(llama_ckpt_async_state * state, const char * reason) {
    if (state == nullptr || state->done) {
        return;
    }

    if (!state->events.empty() && llama_ckpt_async_log_enabled()) {
        LLAMA_LOG_WARN("WP_CKPT_ASYNC_LOG: forced wait on a checkpoint capture, reason=%s, %zu event(s), %.1f MiB\n",
                        reason ? reason : "?", state->events.size(), state->size / (1024.0 * 1024.0));
    }

    for (ggml_backend_event_t ev : state->events) {
        ggml_backend_event_synchronize(ev);
        ggml_backend_event_free(ev);
    }
    state->events.clear();

    if (state->dst != nullptr && state->size > 0 && state->pinned_base != nullptr) {
        memcpy(state->dst, state->pinned_base, state->size);
    }

    state->done = true;
}

// Deregisters and deletes `state` if (and only if) llama_ckpt_async_abandon()
// was called on it: an abandoned state is one nothing else references any
// more (its owning common_prompt_checkpoint discarded it without waiting),
// so whichever of {a pool slot reclaim, context teardown} finishes it next --
// see the two call sites below -- is also the one responsible for freeing it,
// since llama_ckpt_async_wait() will never be called on it by anyone.
// `state` must already be detached from its pool slot (state->slot ==
// nullptr) before this is called -- both call sites do that first.
static void llama_ckpt_async_state_reap_if_abandoned(llama_ckpt_async_state * state) {
    if (state == nullptr || !state->abandoned) {
        return;
    }
    if (state->owner_ctx != nullptr) {
        auto & live = state->owner_ctx->ckpt_async_live;
        live.erase(std::remove(live.begin(), live.end(), state), live.end());
    }
    delete state;
}

llama_ckpt_async_handle_t llama_context::ckpt_async_capture(
        llama_seq_id seq_id, llama_state_seq_flags flags, uint8_t * dst, size_t size, bool is_dft) {
    if (size == 0 || backends.empty()) {
        return nullptr;
    }

    // Two rotating slots per direction -- see the pinned_slot comment in
    // llama-context.h for why 2, not 1 or a per-checkpoint allocation.
    pinned_slot * ring  = is_dft ? ckpt_pinned_dft : ckpt_pinned_tgt;
    uint32_t &    next  = is_dft ? ckpt_pinned_next_dft : ckpt_pinned_next_tgt;
    pinned_slot & slot  = ring[next % 2];
    next++;

    // Reclaim: if this slot's previous occupant hasn't landed yet, finish it
    // now -- an event wait scoped to ONE prior capture, not a device sync.
    // In steady state (2 checkpoints/prompt, 2 slots/direction) this never
    // actually blocks: this slot's previous occupant is 2 captures old by
    // the time it is reused. WP_CKPT_ASYNC_LOG=1 reports it when it does.
    if (slot.owner != nullptr) {
        llama_ckpt_async_state_finish(slot.owner, "pinned slot reclaimed by a newer capture");
        llama_ckpt_async_state * old = slot.owner;
        old->slot  = nullptr; // the reclaiming capture below takes over the slot
        slot.owner = nullptr;
        llama_ckpt_async_state_reap_if_abandoned(old); // frees `old` if abandon_tgt()/abandon_dft() already ran on it
    }

    // Grow-only, allocated at most once per slot in steady state (a given
    // model/context always asks for the same ckpt_size): NO allocation on the
    // hot path once every slot has seen its first (largest) request. This is
    // the fix for the 90 ms-2.6 s per-capture cost of allocating/freeing a
    // fresh pinned buffer every time -- see the llama-ext.h comment.
    // Growing sizes EVERY idle slot in the ring, not just the one this capture
    // lands in: a 150 MiB pinned allocation costs ~1.3 s on ROCm (it is
    // registered with every device), and growing one slot per capture meant
    // the warmup prompt paid slot 0 while the FIRST REAL prompt paid slot 1
    // (chain 177: 2515 ms then 1391 ms captures, then 64 ms). Sizing the whole
    // ring on the first grow moves all of it into warmup.
    if (!slot.buf || slot.cap < size) {
        // Pinned host memory is registered with every GPU; use the device running the last (NextN) layer.
        ggml_backend_dev_t dev0 = wp_nextn_host_device(model, backends);
        ggml_backend_buffer_type_t host_buft = dev0 != nullptr ? ggml_backend_dev_host_buffer_type(dev0) : nullptr;
        if (host_buft == nullptr) {
            return nullptr;
        }

        for (int i = 0; i < 2; ++i) {
            pinned_slot & s = ring[i];
            if (s.buf && s.cap >= size) {
                continue;
            }
            if (&s != &slot && s.owner != nullptr) {
                continue; // in flight -- it grows on its own turn
            }

            ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(host_buft, size);
            if (buf == nullptr) {
                if (&s == &slot) {
                    LLAMA_LOG_WARN("%s: failed to grow the pinned checkpoint staging pool to %.1f MiB -- "
                                    "falling back to the synchronous capture for this checkpoint\n",
                                    __func__, size / (1024.0 * 1024.0));
                    return nullptr;
                }
                break; // the other slot can retry when it is used
            }

            s.buf.reset(buf);
            s.cap = size;

            if (llama_ckpt_async_log_enabled()) {
                LLAMA_LOG_WARN("WP_CKPT_ASYNC_LOG: grew pinned pool slot %d (is_dft=%d) to %.1f MiB "
                                "(one-time cost, not paid again for this slot)\n",
                                i, (int) is_dft, size / (1024.0 * 1024.0));
            }
        }
    }

    uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(slot.buf.get());

    auto state = std::make_unique<llama_ckpt_async_state>();
    state->dst         = dst;
    state->size        = size;
    state->pinned_base = base;
    state->slot        = &slot;
    state->owner_ctx   = this;

    llama_io_write_host_async io(sched.get(), base, size);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        const size_t n = state_seq_write_data(io, seq_id, flags);
        if (n != size) {
            LLAMA_LOG_WARN("%s: async checkpoint size mismatch: expected %zu, got %zu -- "
                            "falling back to the synchronous capture for this checkpoint\n",
                            __func__, size, n);
            return nullptr;
        }
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error issuing async checkpoint capture: %s\n", __func__, err.what());
        return nullptr;
    }

    state->events = io.finish();

    slot.owner = state.get();
    ckpt_async_live.push_back(state.get());

    return state.release();
}

llama_ckpt_async_handle_t llama_ckpt_async_capture(
        llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags, uint8_t * dst, size_t size, bool is_dft) {
    if (ctx == nullptr) {
        return nullptr;
    }
    return ctx->ckpt_async_capture(seq_id, flags, dst, size, is_dft);
}

// MAD-LAB (WP_CKPT_ASYNC): called first thing in ~llama_context(), BEFORE any
// member (sched, backends, the ckpt_pinned_tgt/dft pool) is torn down. Fixes a
// segfault: tools/server's server_context_impl frees its llama_context before
// destroying its server_slot objects. ~common_prompt_checkpoint() itself no
// longer blocks on a still-outstanding capture (it calls abandon_tgt()/
// abandon_dft(), not wait_tgt()/wait_dft() -- see common/common.cpp), so a
// checkpoint destructor running AFTER this llama_context is gone no longer
// tries to memcpy out of it either way. But an abandoned-and-still-slot-owned
// state's GPU event is still real and still outstanding, and its destination
// is still ckpt_pinned_tgt/dft's memory -- if this llama_context were simply
// destroyed with no teardown, that pinned host memory could be unmapped/freed
// while the device's DMA engine is still actively writing into it (real
// corruption, not just a dangling pointer), and the small llama_ckpt_async_state
// bookkeeping struct itself would leak (nothing left to reclaim its slot and
// free it). So: while backends/devices/the pool are still alive, actually
// synchronize + land (or, for an abandoned one, just synchronize and free)
// every outstanding capture here, THEN detach it (owner_ctx = slot = nullptr,
// and delete it outright if abandoned) so nothing later touches this
// (by-then-dangling) llama_context* or its pool again -- see
// llama_ckpt_async_wait()/llama_ckpt_async_abandon() below, both of which
// check owner_ctx/slot for exactly that. If a checkpoint is instead destroyed
// (and abandons, or a restore waits) BEFORE this context is torn down, that
// call already erased/freed itself via ckpt_async_live, so this loop simply
// finds fewer entries -- correct regardless of teardown order on the
// caller's side.
void llama_context::ckpt_async_teardown() {
    for (llama_ckpt_async_state * state : ckpt_async_live) {
        llama_ckpt_async_state_finish(state, "context teardown");
        state->owner_ctx = nullptr;
        state->slot       = nullptr;
        // An abandoned state (llama_ckpt_async_abandon() already ran on it --
        // its owning checkpoint discarded/destroyed it without waiting) will
        // never have llama_ckpt_async_wait() called on it by anyone, so this
        // is the last chance to free it. (Bulk-cleared from ckpt_async_live
        // below, so no per-element erase needed here the way the pool's
        // reclaim-path reaper does it.)
        if (state->abandoned) {
            delete state;
        }
    }
    ckpt_async_live.clear();
}

void llama_ckpt_async_wait(llama_ckpt_async_handle_t h) {
    if (h == nullptr) {
        return;
    }

    // Callers: load_tgt()/load_dft() (a real restore -- the bytes ARE about
    // to be read) and common_prompt_checkpoint's copy ctor/assignment
    // reading a SOURCE object's bytes before copying them. Destruction/
    // eviction/overwrite of a checkpoint's OWN bytes goes through
    // llama_ckpt_async_abandon() below instead, which does not block.
    llama_ckpt_async_state_finish(h, "checkpoint consumed (restore, or copied as another checkpoint's source)");

    // Break the pool's back-reference before freeing `h` -- if the pinned
    // slot hasn't been reclaimed by a newer capture yet, `slot->owner` still
    // points at `h`; leaving it dangling would use-after-free the next time
    // that slot is reclaimed.
    if (h->slot != nullptr && h->slot->owner == h) {
        h->slot->owner = nullptr;
    }

    // Deregister from the owning context's live-capture list -- but only if
    // that context hasn't already torn itself down (ckpt_async_teardown()
    // nulls owner_ctx precisely so this branch is skipped once it has, since
    // by then owner_ctx would otherwise be a dangling llama_context*).
    if (h->owner_ctx != nullptr) {
        auto & live = h->owner_ctx->ckpt_async_live;
        live.erase(std::remove(live.begin(), live.end(), h), live.end());
    }

    delete h;
}

void llama_ckpt_async_abandon(llama_ckpt_async_handle_t h) {
    if (h == nullptr) {
        return;
    }

    // Nobody will read h->dst again -- it's about to be resized, freed, or
    // reused by whoever is discarding this handle. Detach it so that
    // whenever finish() DOES eventually run (a pool slot reclaim, or context
    // teardown -- see both below), it skips the memcpy instead of writing
    // into memory that may no longer mean what it did.
    h->dst = nullptr;

    if (h->slot == nullptr) {
        // Already detached from the pinned pool (a slot reclaim or context
        // teardown already ran finish() on it) -- there is nothing left to
        // do in the background, so free it right here.
        if (llama_ckpt_async_log_enabled() && !h->done) {
            LLAMA_LOG_WARN("WP_CKPT_ASYNC_LOG: abandon of an already-detached checkpoint capture "
                            "(finishing/freeing it now instead of blocking)\n");
        }
        llama_ckpt_async_state_finish(h, "abandoned checkpoint, already detached from pinned pool");
        if (h->owner_ctx != nullptr) {
            auto & live = h->owner_ctx->ckpt_async_live;
            live.erase(std::remove(live.begin(), live.end(), h), live.end());
        }
        delete h;
        return;
    }

    // Still slot-owned: do NOT touch its event(s) or ckpt_async_live here --
    // that is precisely the synchronous work this function exists to avoid
    // on the caller's thread. Leave `h` exactly where it is (still
    // slot.owner, still in ckpt_async_live) and mark it abandoned so that
    // whichever of {a later capture reclaiming this slot,
    // llama_context::ckpt_async_teardown()} finishes it next also frees it
    // (llama_ckpt_async_state_reap_if_abandoned(), llama-context.cpp) --
    // since nothing else references `h` any more, and llama_ckpt_async_wait()
    // will never be called on it again.
    h->abandoned = true;
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_read_i> io = std::make_unique<llama_io_read_host>(src, size);

    try {
        if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
            // read the magic and the src seq_id with the host io, then switch to the device io
            uint32_t magic_read;
            io->read(&magic_read, sizeof(magic_read));
            if (io_magic != magic_read) {
                throw std::runtime_error("wrong sequence state magic");
            }

            llama_seq_id seq_id_read;
            io->read(&seq_id_read, sizeof(seq_id_read));

            const auto it = mem_storage.find(seq_id_read);
            if (it == mem_storage.end()) {
                throw std::runtime_error(format("no device state stored for seq_id %d", seq_id_read));
            }

            io = std::make_unique<llama_io_read_device>(src, size, it->second);
        }

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        return state_seq_read_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io->discard();
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (tokens_out == nullptr) {
            const size_t n_token_max = (file.size() - file.tell()) / sizeof(llama_token);
            if (n_token_count > n_token_max) {
                LLAMA_LOG_ERROR("%s: token count in sequence state file exceeds the file size! %u > %zu\n", __func__, n_token_count, n_token_max);
                return 0;
            }

            *n_token_count_out = n_token_count;
            return file.tell();
        }

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

static void inkling_fast_sync_length(llama_inkling_fast & eng, llama_memory_i * mem, llama_seq_id seq);
static void inkling_fast_read_state(llama_inkling_fast & eng, llama_memory_i * mem, const llama_vocab & vocab,
                                    uint32_t n_batch, uint32_t n_ubatch, uint32_t n_pos_per_embd, llama_io_read_i & io,
                                    llama_seq_id seq, bool partial);

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);
    wp_materialize_logits();

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (inkling_fast) {
        // RDNA4_INKLING_FAST: the engine owns the state (the ggml KV has no storage)
        LLAMA_LOG_DEBUG("%s: - writing inkling fast state\n", __func__);
        // one blob per sequence (a single-sequence context writes exactly the single-sequence format)
        for (int sq = 0; sq < inkling_fast->n_seq(); ++sq) {
            inkling_fast_sync_length(*inkling_fast, memory.get(), sq);
            if (!inkling_fast->state_write(io, dynamic_cast<llama_io_write_dummy *>(&io) != nullptr, sq)) {
                throw std::runtime_error("inkling fast: state save failed");
            }
        }
    } else if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

// RDNA4_INKLING_FAST: the logical length is the memory cells' (seq_rm lowers it without touching the engine);
// the engine rewinds to it exactly before any state is written. A memory longer than the engine is an error.
static void inkling_fast_sync_length(llama_inkling_fast & eng, llama_memory_i * mem, llama_seq_id seq) {
    const llama_pos len = mem ? std::max<llama_pos>(0, mem->seq_pos_max(seq) + 1) : 0;
    if (!eng.sync_to(seq, len)) {
        throw std::runtime_error(format("inkling fast: cannot take state of sequence %d at length %d (engine at %d)",
                                        (int) seq, (int) len, (int) eng.n_past(seq)));
    }
}

// RDNA4_INKLING_FAST: restore the engine from a blob, then make the memory cells match its length.
static void inkling_fast_read_state(llama_inkling_fast & eng, llama_memory_i * mem, const llama_vocab & vocab,
                                    uint32_t n_batch, uint32_t n_ubatch, uint32_t n_pos_per_embd, llama_io_read_i & io,
                                    llama_seq_id seq, bool partial) {
    llama_pos n = 0;
    if (!eng.state_read(io, seq, &n, partial)) {
        throw std::runtime_error("inkling fast: state restore rejected");
    }
    if (!eng.sync_memory(mem, vocab, n_batch, n_ubatch, n_pos_per_embd, seq)) {
        throw std::runtime_error("inkling fast: memory could not take the restored length");
    }
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (inkling_fast) {
        LLAMA_LOG_DEBUG("%s: - reading inkling fast state\n", __func__);
        for (int sq = 0; sq < inkling_fast->n_seq(); ++sq) {
            inkling_fast_read_state(*inkling_fast, memory.get(), model.vocab, cparams.n_batch, cparams.n_ubatch,
                                    model.hparams.n_pos_per_embd(), io, sq, false);
        }
    } else if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (inkling_fast) {
        // PARTIAL_ONLY is honoured (conv + SWA rings only, see llama_inkling_fast::state_write); SWA_ONLY is still
        // treated as the full sequence state
        if (seq_id < 0 || seq_id >= inkling_fast->n_seq()) {
            throw std::runtime_error("inkling fast: sequence out of range");
        }
        inkling_fast_sync_length(*inkling_fast, memory.get(), seq_id);
        const bool partial = (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != 0;
        if (!inkling_fast->state_write(io, dynamic_cast<llama_io_write_dummy *>(&io) != nullptr, seq_id, partial)) {
            throw std::runtime_error("inkling fast: state save failed");
        }
        return io.n_bytes();
    }

    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (inkling_fast) {
        if (seq_id < 0 || seq_id >= inkling_fast->n_seq()) {
            throw std::runtime_error("inkling fast: sequence out of range");
        }
        inkling_fast_read_state(*inkling_fast, memory.get(), model.vocab, cparams.n_batch, cparams.n_ubatch,
                                model.hparams.n_pos_per_embd(), io, seq_id,
                                (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != 0);
        return io.n_bytes();
    }

    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    data.n_reallocs_same = n_reallocs_same;
    data.n_reallocs_diff = n_reallocs_diff;

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;

    // note: the reallocation counters are not reset - they track the lifetime totals for this context
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (moe_cache) {
        for (const auto & [buft, size] : moe_cache->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (model.no_alloc()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += backend_buf_exp_size[i];
        }
    } else {
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
    }
    return ret;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;
    }

    // gradients cannot flow through the KV cache, so the attention reads the K and V of the current ubatch directly
    if (n_ubatch == cparams.n_ctx) {
        cparams.training = true;
    } else {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) != n_ctx (%u), the K and V projections will not receive gradients\n", __func__, n_ubatch, cparams.n_ctx);
    }

    // the training graph is different, need to reserve again
    sched_need_reserve = true;
    sched_reserve();

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch_ext                & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.clear();
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            const int32_t   idx = batch.add_token(0);
            const llama_pos pos = pos_ctx + pos_batch;
            if (idx < 0 || !batch.set_token_id(idx, tokens[pos_ctx + pos_batch])) {
                LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
                return;
            }
            batch.set_token_pos(idx, &pos);
            batch.set_output(idx, true);
        }

        if (!balloc->init(batch, model.vocab, true)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            return;
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            // borrows gf_res_prev (slot 0), which belongs to the context scheduler
            sched_active = sched.get();

            auto * res = gf_res_prev.get();

            const auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));

            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            copy_experts.reset();
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    llama_batch_ext batch(this);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_outputs_max               =*/ 0,
        /*.n_outputs_max_per_seq       =*/ 1,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.type_state                  =*/ GGML_TYPE_F32,
        /*.moe_cache_size              =*/ 0,
        /*.moe_cache_cpu_share         =*/ 0.0f,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.embd_sparse_outputs         =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.kv_tier_enabled             =*/ false,
        /*.kv_tier_hot_pct             =*/ 25.0f,
        /*.kv_tier_warm_pct            =*/ 25.0f,
        /*.kv_tier_cold_pct            =*/ 50.0f,
        /*.kv_tier_ssd_path            =*/ nullptr,
        /*.kv_tier_eviction_policy     =*/ 3,
        /*.kv_tier_compression         =*/ 1,
        /*.kv_tier_attention_threshold =*/ 0.1f,
        /*.kv_tier_warm_device         =*/ -1,
        /*.kv_tier_warm_mlock          =*/ true,
        /*.kv_tier_total_ctx           =*/ 0,
        /*.kv_tier_semantic_index      =*/ nullptr,
        /*.kv_tier_semantic_query_prefix=*/ nullptr,
        /*.kv_tier_semantic_doc_prefix =*/ nullptr,
        /*.kv_tier_semantic_threshold  =*/ 0.65f,
        /*.kv_tier_semantic_topk       =*/ 5,
        /*.kv_tier_semantic_parallel   =*/ 1,
        /*.kv_tier_semantic_threads    =*/ 0,
        /*.kv_tier_paged_blocks        =*/ false,
        /*.kv_tier_paged_block_size    =*/ 0,
        /*.kv_tier_cold_resume         =*/ false,
        /*.kv_tier_instance_id         =*/ nullptr,
        /*.kv_tier_cold_budget_mb      =*/ 0,
        /*.ctx_other                   =*/ nullptr,
        /*.expert_dispatch             =*/ nullptr,
        /*.tp_peer                     =*/ nullptr,
        /*.tp_connect_timeout_ms       =*/ 0,
        /*.tp_listen                   =*/ -1,
    };

    return result;
}

bool llama_context::tp_cross_host_reduce(void * ud, float * data, size_t n_values) {
    llama_context * ctx = (llama_context *) ud;
    if (!ctx->tp_comm) {
        return false;
    }
    return ctx->tp_comm->exchange_add(data, n_values, ctx->tp_is_rank0);
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (model->get_split_state_ud.n_devices == 1) {
            LLAMA_LOG_WARN("%s: SPLIT_MODE_TENSOR being used for a single device is not recommended\n", __func__);
        }
    }

    if ((model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41) && params.type_k != params.type_v) {
        LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    const bool fp8_cache = params.type_k == GGML_TYPE_F8_E4M3 || params.type_v == GGML_TYPE_F8_E4M3;
    // Direct cache consumers do not use the shared attention scaling helpers.
    if (fp8_cache && (model->hparams.is_mla() ||
            model->arch == LLM_ARCH_DEEPSEEK32 ||
            model->arch == LLM_ARCH_DEEPSEEK4 ||
            model->arch == LLM_ARCH_DEEPSEEK41 ||
            model->arch == LLM_ARCH_GLM_DSA ||
            model->arch == LLM_ARCH_GLM5_NEXT ||
            model->arch == LLM_ARCH_DOTS3NOTE ||
            model->arch == LLM_ARCH_MISTRAL_LARGE4 ||
            model->arch == LLM_ARCH_HY_V4 ||
            model->arch == LLM_ARCH_MINIMAX_M3 ||
            model->arch == LLM_ARCH_QWEN4EXP ||
            model->arch == LLM_ARCH_DFLASH)) {
        LLAMA_LOG_ERROR("%s: FP8 cache is not supported for architecture '%s'\n", __func__, llm_arch_name(model->arch));
        return nullptr;
    }

    if (fp8_cache) {
        for (uint32_t il = 0; il < model->hparams.n_layer_all; ++il) {
            if (!model->hparams.has_kv(il)) {
                continue;
            }

            for (ggml_tensor * scale : { model->layers[il].k_cache_s, model->layers[il].v_cache_s }) {
                if (!scale || !scale->data) {
                    continue;
                }

                float value;
                ggml_backend_tensor_get(scale, &value, 0, sizeof(value));
                if (!std::isfinite(value) || value == 0.0f) {
                    LLAMA_LOG_ERROR("%s: FP8 cache scale '%s' must be finite and nonzero\n", __func__, ggml_get_name(scale));
                    return nullptr;
                }
            }
        }
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        const bool k_is_turbo = (params.type_k == GGML_TYPE_TURBO2_0 ||
                                 params.type_k == GGML_TYPE_TURBO3_0 ||
                                 params.type_k == GGML_TYPE_TURBO4_0);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            uint32_t head_k = model->hparams.n_embd_head_k(il);
            // Turbo types zero-pad heads to next multiple of 128 in llama-kv-cache.cpp
            if (k_is_turbo && head_k % 128 != 0) {
                head_k = ((head_k + 127) / 128) * 128;
            }
            if (head_k % blck_size != 0) {
                // ml8_4_kv (BS=256) on the DSpark drafter: the whole K row is a multiple of 256
                if (params.type_k == GGML_TYPE_TURBO4_FP8_BS256 && model->arch == LLM_ARCH_DFLASH &&
                        (model->hparams.n_embd_head_k(il) * model->hparams.n_head_kv(il)) % 256 == 0) {
                    static bool warned_k = false;
                    if (!warned_k) {
                        LLAMA_LOG_WARN("%s: ml8_4_kv on the DSpark drafter: blocks span two %u-dim heads; only the DSpark fast path reads this cache (ggml attention on it is unsupported)\n",
                            __func__, model->hparams.n_embd_head_k(il));
                        warned_k = true;
                    }
                    continue;
                }
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        const bool v_is_turbo = (params.type_v == GGML_TYPE_TURBO2_0 ||
                                 params.type_v == GGML_TYPE_TURBO3_0 ||
                                 params.type_v == GGML_TYPE_TURBO4_0);
        const bool is_mla = model->hparams.is_mla();
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            uint32_t head_v = model->hparams.n_embd_head_v(il);
            // Turbo types zero-pad; MLA has no separate V cache (V = view of K)
            if (v_is_turbo && !is_mla && head_v % 128 != 0) {
                head_v = ((head_v + 127) / 128) * 128;
            }
            if (head_v % blck_size != 0) {
                // ml8_4_kv (BS=256) on the DSpark drafter: the whole V row is a multiple of 256
                if (params.type_v == GGML_TYPE_TURBO4_FP8_BS256 && model->arch == LLM_ARCH_DFLASH &&
                        (model->hparams.n_embd_head_v(il) * model->hparams.n_head_kv(il)) % 256 == 0) {
                    static bool warned_v = false;
                    if (!warned_v) {
                        LLAMA_LOG_WARN("%s: ml8_4_kv on the DSpark drafter: blocks span two %u-dim heads; only the DSpark fast path reads this cache (ggml attention on it is unsupported)\n",
                            __func__, model->hparams.n_embd_head_v(il));
                        warned_v = true;
                    }
                    continue;
                }
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    // NOTE(fork): the 2026-07-31 upstream sync added a generic
    // "quantized V cache requires flash_attn" resolver above (AUTO -> ENABLED,
    // explicit DISABLED -> error), which subsumes the turbo *V* case and our old
    // duplicate error check. It keys on type_v only, so a turbo *K* cache paired
    // with an unquantized V still needs this. Semantics follow upstream now:
    // an explicit --flash-attn off is an error rather than a silent override.
    if (params.type_k == GGML_TYPE_TURBO2_0 || params.type_k == GGML_TYPE_TURBO3_0 ||
        params.type_k == GGML_TYPE_TURBO4_0) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for turbo K cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        } else if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: turbo K cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    // router_layer >= 0 means n_layer_nextn is repurposed for a router layer, not real MTP
    if ((params.ctx_type == LLAMA_CONTEXT_TYPE_MTP || params.ctx_type == LLAMA_CONTEXT_TYPE_DSPARK) &&
        (model->hparams.n_layer_nextn == 0 || model->hparams.router_layer >= 0)) {
        LLAMA_LOG_WARN("%s: context type MTP/DSpark requested but model has no nextn layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);

        // Cross-host tensor parallelism: this context is now fully built, so it is safe to publish
        // it as the process's leader. Every llama_memory_* entry point mirrors through this one
        // pointer, and ~llama_context clears it.
        if (ctx->tp_is_leader()) {
            g_llama_tp_leader = ctx;
        }

        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != model->hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, model->hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, model->hparams.n_ctx_train);
        }

        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_causal_attn();
}

void llama_synchronize(llama_context * ctx) {
    const dspark_api_scope dst_scope("llama_synchronize", ctx);
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    const dspark_api_scope dst_scope("llama_get_logits_ith(sync)", ctx, i);
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

void llama_set_dspark_sampling(llama_context * ctx, bool value) {
    ctx->set_dspark_sampling(value);
}

void llama_dspark_set_noise(llama_context * ctx, const float * noise, const float * inv_t,
                            const llama_seq_id * seq_ids,
                            int64_t n_vocab, int64_t n_blocks, int64_t block_len) {
    ctx->set_dspark_noise(noise, inv_t, seq_ids, n_vocab, n_blocks, block_len);
}

void llama_dspark_set_frnn(llama_context * ctx, const float * rows, const llama_seq_id * seq_ids, int64_t n_embd,
                           int64_t n_blocks) {
    ctx->set_dspark_frnn(rows, seq_ids, n_embd, n_blocks);
}

bool llama_dspark_frnn_ring_init(llama_context * ctx, int64_t n_embd, int64_t cap) {
    return ctx->set_dspark_frnn_ring_init(n_embd, cap);
}

void llama_dspark_set_frnn_ring_idx(llama_context * ctx, const int32_t * idx, int64_t n) {
    ctx->set_dspark_frnn_ring_idx(idx, n);
}

void llama_dspark_set_frnn_inj_idx(llama_context * ctx, const int64_t * idx, int64_t n) {
    ctx->set_dspark_frnn_inj_idx(idx, n);
}

bool llama_dspark_noise_applied(const llama_context * ctx) {
    return ctx->get_dspark_noise_applied();
}

void llama_set_no_output_head(llama_context * ctx, bool value) {
    ctx->set_no_output_head(value);
}

bool llama_token_embed_gather(llama_context * ctx, const llama_token * tokens, int32_t n_tokens, float * out) {
    return ctx->token_embed_gather(tokens, n_tokens, out);
}

bool llama_dspark_markov_head(llama_context * ctx,
                              const float * base,
                              const llama_token * tokens,
                              const float * hidden,
                              int32_t n_tokens,
                              int32_t n_blocks,
                              float * out_conf) {
    return ctx->dspark_markov_head(base, tokens, hidden, n_tokens, n_blocks, out_conf);
}

bool llama_output_project_to(llama_context * ctx, const float * hidden, int32_t n_tokens, float * out) {
    return ctx->output_project(hidden, n_tokens, out);
}

bool llama_output_project(llama_context * ctx, const float * hidden, int32_t n_tokens) {
    return ctx->output_project(hidden, n_tokens);
}

void llama_set_embeddings_layer_inp_external(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp_external(lid, value);
}

void llama_set_layer_inp_tail(llama_context * ctx, int32_t n_tail) {
    ctx->set_layer_inp_tail(n_tail);
}

bool llama_set_layer_inp_data(llama_context * ctx, uint32_t lid, const float * data, int32_t n_tokens) {
    return ctx->set_layer_inp_data(lid, data, n_tokens);
}

bool llama_get_embeddings_layer_inp_external(const llama_context * ctx, uint32_t lid) {
    return ctx->is_embeddings_layer_inp_external(lid);
}

bool llama_set_embeddings_nextn_dev(llama_context * ctx, bool value) {
    return ctx->set_embeddings_nextn_dev(value);
}

bool llama_get_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, float * out) {
    return ctx->get_h_nextn_rows(row0, n_rows, out);
}

bool llama_set_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, const float * data) {
    return ctx->set_h_nextn_rows(row0, n_rows, data);
}

bool llama_set_ctx_state_src(llama_context * ctx, llama_context * ctx_src) {
    return ctx->set_ctx_state_src(ctx_src);
}

void llama_set_embeddings_layer_inp_dev(llama_context * ctx, bool value) {
    ctx->set_embeddings_layer_inp_dev(value);
}

bool llama_supports_embd_row(const llama_context * ctx) {
    return ctx->supports_embd_row();
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    const dspark_api_scope dst_scope("llama_get_embeddings_nextn(sync)", ctx);
    ctx->synchronize();

    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn_ith(i);
}

void llama_enable_embd_nextn_staging(llama_context * ctx) {
    ctx->nextn_stage_enable();
}

int llama_get_embd_nextn_stage_index(llama_context * ctx) {
    return ctx->nextn_stage_index();
}

uint64_t llama_get_nextn_stage_copy_ns(llama_context * ctx) {
    return ctx->wp_nextn_stage_copy_ns();
}

struct ggml_tensor * llama_get_nextn_stage_device(llama_context * ctx, int slot) {
    return ctx->get_nextn_stage_device(slot);
}

void llama_set_embd_state_device(llama_context * ctx, struct ggml_tensor * src, int32_t shift) {
    ctx->set_embd_state_device(src, shift);
}

const float * llama_get_embeddings_nextn_staged_at(llama_context * ctx, int slot, uint32_t * n_tokens) {
    return ctx->get_embeddings_nextn_staged_at(slot, n_tokens);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    // MAD-LAB (WP_LAYER_INP_NARROW_SYNC): sync_embeddings_layer_inp() narrows
    // the wait to this layer's own copy instead of ctx->synchronize()'s full
    // drain of every scheduler on every device (default, env var unset,
    // behaves identically to the old ctx->synchronize() + get_embeddings_layer_inp()
    // pair below).
    const dspark_api_scope dst_scope("llama_get_embeddings_layer_inp", ctx, (int32_t) lid);
    return ctx->sync_embeddings_layer_inp(lid);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

llama_token llama_get_argmax_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_argmax_ith(i);
}

// IKF_CHAIN session: the engine's chain API (see llama.h)
bool llama_context::chain_begin(const llama_seq_id * seqs, const llama_token * anchors, int32_t n_slots, int32_t width) {
    if (!inkling_fast || seqs == nullptr || n_slots <= 0) {
        return false;
    }
    // the engine applies a memory seq_rm (the server's rollback after accept) lazily at its next decode: take each
    // sequence to the memory's committed length first, so the chain starts at the committed position
    for (int32_t i = 0; i < n_slots; ++i) {
        const llama_pos len = memory ? std::max<llama_pos>(0, memory->seq_pos_max(seqs[i]) + 1) : 0;
        if (!inkling_fast->sync_to(seqs[i], len)) {
            LLAMA_LOG_WARN("%s: sequence %d cannot take length %d (engine at %d)\n", __func__, (int) seqs[i], (int) len,
                           (int) inkling_fast->n_past(seqs[i]));
            return false;
        }
    }
    return inkling_fast->chain_begin(seqs, anchors, n_slots, width);
}

bool llama_context::chain_set_sampling(int32_t slot, float temp, int32_t top_k, float top_p, float min_p, uint64_t seed) {
    return inkling_fast && inkling_fast->chain_set_sampling((int) slot, temp, (int) top_k, top_p, min_p, seed);
}

bool llama_context::chain_step() {
    return inkling_fast && inkling_fast->chain_step();
}

bool llama_context::chain_read(int32_t round, const int32_t ** rec, const int32_t ** btok) {
    return inkling_fast && inkling_fast->chain_read(round, rec, btok);
}

int32_t llama_context::chain_rounds_left() {
    return inkling_fast ? inkling_fast->chain_rounds_left() : 0;
}

bool llama_context::chain_end(llama_pos * out_n_past, llama_token * out_anchor) {
    if (!inkling_fast) {
        return false;
    }
    const int64_t t0 = ggml_time_us();
    bool ok = inkling_fast->chain_end(out_n_past, out_anchor);
    const int64_t t1 = ggml_time_us();
    // the chain writes no ggml cells: every sequence's cell metadata follows the engine's committed length
    // append only the session's positions: the memory still holds every sequence up to where the session began (a sequence
    // the session did not touch is unchanged and skipped)
    for (int sq = 0; sq < inkling_fast->n_seq(); ++sq) {
        const llama_pos have = memory ? memory->seq_pos_max(sq) + 1 : 0;
        if (have == inkling_fast->n_past(sq)) continue;
        bool r = have > 0 && have < inkling_fast->n_past(sq) &&
                 inkling_fast->sync_memory_append(memory.get(), model.vocab, cparams.n_batch, cparams.n_ubatch,
                                                  model.hparams.n_pos_per_embd(), sq, have);
        if (!r) {
            r = inkling_fast->sync_memory(memory.get(), model.vocab, cparams.n_batch, cparams.n_ubatch,
                                          model.hparams.n_pos_per_embd(), sq);
        }
        ok = r && ok;
    }
    LLAMA_LOG_WARN("%s: engine chain_end %.1f ms, memory sync of %d sequences %.1f ms\n", __func__, (t1 - t0) / 1e3,
                   inkling_fast->n_seq(), (ggml_time_us() - t1) / 1e3);
    // as decode(): the previous call's outputs are no longer readable
    inkling_fast->begin_decode();
    wp_lazy_logits.pending = false;
    wp_argmax_valid        = false;
    wp_topk_valid          = false;
    return ok;
}

int32_t llama_context::chain_last_error() const {
    return inkling_fast ? inkling_fast->chain_last_error() : -1;
}

bool llama_context::chain_finish() {
    return inkling_fast && inkling_fast->chain_finish();
}

bool llama_chain_begin(llama_context * ctx, const llama_seq_id * seqs, const llama_token * anchors, int32_t n_slots, int32_t width) {
    return ctx->chain_begin(seqs, anchors, n_slots, width);
}

bool llama_chain_set_sampling(llama_context * ctx, int32_t slot, float temp, int32_t top_k, float top_p, float min_p, uint64_t seed) {
    return ctx->chain_set_sampling(slot, temp, top_k, top_p, min_p, seed);
}

bool llama_chain_step(llama_context * ctx) {
    return ctx->chain_step();
}

bool llama_chain_read(llama_context * ctx, int32_t round, const int32_t ** rec, const int32_t ** btok) {
    return ctx->chain_read(round, rec, btok);
}

int32_t llama_chain_rounds_left(llama_context * ctx) {
    return ctx->chain_rounds_left();
}

bool llama_chain_end(llama_context * ctx, llama_pos * out_n_past, llama_token * out_anchor) {
    return ctx->chain_end(out_n_past, out_anchor);
}

int32_t llama_chain_last_error(llama_context * ctx) {
    return ctx->chain_last_error();
}

bool llama_chain_finish(llama_context * ctx) {
    return ctx->chain_finish();
}

int32_t llama_sample_gumbel_rows(llama_context * ctx, const int32_t * idx, int32_t n, const float * inv_temp, const uint64_t * keys,
                                 const llama_token * ban, int32_t n_ban, llama_token * out) {
    if (n <= 0 || n_ban < 0) {
        return 0;
    }
    ctx->synchronize();

    return ctx->get_gumbel_rows(idx, n, inv_temp, keys, ban, n_ban, out) ? n : 0;
}

int32_t llama_sample_reject_rows(llama_context * ctx, const int32_t * idx, int32_t n, const float * inv_temp, const uint64_t * keys,
                                 const llama_token * excl, const llama_token * ban, int32_t n_ban, float * out) {
    if (n <= 0 || n_ban < 0) {
        return 0;
    }
    ctx->synchronize();

    return ctx->get_reject_rows(idx, n, inv_temp, keys, excl, ban, n_ban, out) ? n : 0;
}

float llama_get_dspark_conf_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_dspark_conf_ith(i);
}

void llama_get_dspark_conf(llama_context * ctx, float * out, int32_t n) {
    ctx->synchronize();

    for (int32_t i = 0; i < n; ++i) {
        out[i] = ctx->get_dspark_conf_ith(i);
    }
}

int32_t llama_get_topk_ith(llama_context * ctx, int32_t i, llama_token * ids, float * vals, int32_t n) {
    ctx->synchronize();

    return ctx->get_topk_ith(i, ids, vals, n);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    // Cross-host tensor parallelism: these six functions are the ONE place every KV/SSM mutation
    // in the tree bottoms out - common_memory::seq_rm/seq_cp/seq_add, llama-cli's context shift,
    // the server's prompt-cache truncation and speculative rollback, and
    // common_context_can_seq_rm()'s probe all arrive here. Mirroring at this seam means a new
    // call site cannot forget to mirror. g_llama_tp_leader is null unless --tp-world is in use,
    // so a non-TP run pays one predictable null check per call and nothing else.
    if (g_llama_tp_leader) {
        llama_tp_mirror_memory(mem, PIPE_TP_CTRL_MEM_CLEAR, 0, 0, 0, 0, data ? 1 : 0);
    }

    mem->clear(data);

    if (g_llama_tp_leader) {
        llama_tp_trace_mem("leader  ", PIPE_TP_CTRL_MEM_CLEAR, 0, 0, 0, 0, data ? 1 : 0, -1);
    }
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    if (g_llama_tp_leader) {
        llama_tp_mirror_memory(mem, PIPE_TP_CTRL_SEQ_RM, seq_id, p0, p1, 0, 0);
    }

    // RDNA4_INKLING_FAST: partial removal of a sequence on an engine-owned memory (see inkling_mem_reg)
    if (seq_id >= 0 && p0 > 0 && p1 < 0) {
        inkling_mem_reg reg {};
        bool engine_owned = false;
        {
            std::lock_guard<std::mutex> lock(g_inkling_mem_mutex);
            const auto it = g_inkling_mem_regs.find(mem);
            if (it != g_inkling_mem_regs.end()) {
                reg = it->second;
                engine_owned = true;
            }
        }
        // cheap_rm: the cells move back in place (O(removed)); the engine's own rewind runs on its next decode at p0
        if (engine_owned && !reg.cheap_rm && seq_id < reg.eng->n_seq() && p0 < reg.eng->n_past(seq_id)) {
            return reg.eng->sync_memory_len(mem, *reg.vocab, reg.n_batch, reg.n_ubatch, reg.n_ppe, seq_id, p0);
        }
    }

    const bool res = mem->seq_rm(seq_id, p0, p1);

    // The return value is traced because it is the ONE piece of state that differs between the
    // ranks without any frame going missing: only the leader's answer is observed, and its
    // callers branch on it (the server clears the whole sequence when a partial remove is
    // refused, common_context_seq_rm() aborts). A false here on one rank and a true on the other
    // is a silent divergence of everything that follows.
    if (g_llama_tp_leader) {
        llama_tp_trace_mem("leader  ", PIPE_TP_CTRL_SEQ_RM, seq_id, p0, p1, 0, 0, res ? 1 : 0);
    }

    return res;
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    if (g_llama_tp_leader) {
        llama_tp_mirror_memory(mem, PIPE_TP_CTRL_SEQ_CP, seq_id_src, seq_id_dst, p0, p1, 0);
    }

    // RDNA4_INKLING_FAST: the engine owns the KV; copy the source sequence's state at its logical length
    {
        llama_inkling_fast * eng = nullptr;
        {
            std::lock_guard<std::mutex> lock(g_inkling_mem_mutex);
            const auto it = g_inkling_mem_regs.find(mem);
            if (it != g_inkling_mem_regs.end()) {
                eng = it->second.eng;
            }
        }
        if (eng && seq_id_src != seq_id_dst) {
            if ((p0 > 0) || (p1 >= 0 && p1 <= mem->seq_pos_max(seq_id_src))) {
                LLAMA_LOG_ERROR("%s: RDNA4_INKLING_FAST copies whole sequences only (p0 %d, p1 %d)\n", __func__, p0, p1);
            } else {
                const llama_pos len = std::max<llama_pos>(0, mem->seq_pos_max(seq_id_src) + 1);
                if (!eng->sync_to(seq_id_src, len) || !eng->seq_cp(seq_id_src, seq_id_dst)) {
                    LLAMA_LOG_ERROR("%s: RDNA4_INKLING_FAST sequence copy %d -> %d failed\n", __func__, seq_id_src, seq_id_dst);
                }
            }
        }
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (g_llama_tp_leader) {
        llama_tp_trace_mem("leader  ", PIPE_TP_CTRL_SEQ_CP, seq_id_src, seq_id_dst, p0, p1, 0, -1);
    }
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    if (g_llama_tp_leader) {
        llama_tp_mirror_memory(mem, PIPE_TP_CTRL_SEQ_KEEP, seq_id, 0, 0, 0, 0);
    }

    mem->seq_keep(seq_id);

    if (g_llama_tp_leader) {
        llama_tp_trace_mem("leader  ", PIPE_TP_CTRL_SEQ_KEEP, seq_id, 0, 0, 0, 0, -1);
    }
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    if (g_llama_tp_leader) {
        llama_tp_mirror_memory(mem, PIPE_TP_CTRL_SEQ_ADD, seq_id, p0, p1, delta, 0);
    }

    mem->seq_add(seq_id, p0, p1, delta);

    if (g_llama_tp_leader) {
        llama_tp_trace_mem("leader  ", PIPE_TP_CTRL_SEQ_ADD, seq_id, p0, p1, delta, 0, -1);
    }
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    if (g_llama_tp_leader) {
        llama_tp_mirror_memory(mem, PIPE_TP_CTRL_SEQ_DIV, seq_id, p0, p1, d, 0);
    }

    mem->seq_div(seq_id, p0, p1, d);

    if (g_llama_tp_leader) {
        llama_tp_trace_mem("leader  ", PIPE_TP_CTRL_SEQ_DIV, seq_id, p0, p1, d, 0, -1);
    }
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

// MAD-LAB snapshot checkpoints (llama-ext.h): recurrent memory behind mem, or null.
// The checkpoint is written with PARTIAL_ONLY, which for a hybrid serializes the
// recurrent state alone (the paged attention cache contributes nothing), so a paged
// hybrid -- including one wrapped by --kv-tiered -- takes the snapshot path too.
static llama_memory_recurrent * llama_memory_rs_view_target(llama_memory_t mem) {
    if (auto * tiered = dynamic_cast<mt::llama_memory_tiered *>(mem)) {
        mem = tiered->inner_for_test();
    }
    if (auto * mh = dynamic_cast<llama_memory_hybrid *>(mem)) {
        return mh->get_mem_recr();
    }

    return dynamic_cast<llama_memory_recurrent *>(mem);
}

bool llama_memory_rs_view_supported(llama_memory_t mem) {
    // under LLAMA_GDN_REPLAY rs_view_set always declines (the base group is not a snapshot), so the
    // server must not plan on the snapshot checkpoint and should take its ordinary checkpoints
    const auto * mr = llama_memory_rs_view_target(mem);
    return mr != nullptr && !mr->gdn_replay;
}

bool llama_memory_rs_pending(llama_memory_t mem, llama_seq_id seq_id) {
    const auto * mr = llama_memory_rs_view_target(mem);
    return mr != nullptr && mr->rs_pending(seq_id);
}

// Cross-host TP: the rs view and the paged eviction are reached by the server on the leader's
// target context, and both change state the follower must hold identically, so they are mirrored
// like the six functions above. A follower calls these same entry points while applying the frame;
// g_llama_tp_leader is null in that process, so nothing is re-mirrored.
bool llama_memory_rs_view_set(llama_memory_t mem, llama_seq_id seq_id, uint32_t rollback) {
    if (g_llama_tp_leader) {
        llama_tp_mirror_memory(mem, PIPE_TP_CTRL_RS_VIEW_SET, seq_id, (int32_t) rollback, 0, 0, 0);
    }

    auto * mr = llama_memory_rs_view_target(mem);
    const bool res = mr != nullptr && mr->rs_view_set(seq_id, rollback);

    if (g_llama_tp_leader) {
        llama_tp_trace_mem("leader  ", PIPE_TP_CTRL_RS_VIEW_SET, seq_id, (int32_t) rollback, 0, 0, 0, res ? 1 : 0);
    }

    return res;
}

void llama_memory_rs_view_clear(llama_memory_t mem, llama_seq_id seq_id) {
    if (g_llama_tp_leader) {
        llama_tp_mirror_memory(mem, PIPE_TP_CTRL_RS_VIEW_CLEAR, seq_id, 0, 0, 0, 0);
    }

    if (auto * mr = llama_memory_rs_view_target(mem)) {
        mr->rs_view_clear(seq_id);
    }

    if (g_llama_tp_leader) {
        llama_tp_trace_mem("leader  ", PIPE_TP_CTRL_RS_VIEW_CLEAR, seq_id, 0, 0, 0, 0, -1);
    }
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

// MAD-120 Phase 2: paged-attn admission / preemption helpers. The
// underlying cache is reached through the hybrid wrapper when paged is
// active; non-paged memory short-circuits to the no-admission-control
// answer (true) and the no-op evict (-1).
//
// When --kv-tiered is enabled, llama_get_memory returns a
// llama_memory_tiered that WRAPS the hybrid; we unwrap one level.
static llama_kv_cache_paged * llama_memory_paged_cast(llama_memory_t mem) {
    if (!mem) return nullptr;
    // Unwrap llama_memory_tiered if it's the outer layer.
    if (auto * tiered = dynamic_cast<mt::llama_memory_tiered *>(mem)) {
        mem = tiered->inner_for_test();
        if (!mem) return nullptr;
    }
    auto * hybrid = dynamic_cast<llama_memory_hybrid *>(mem);
    if (!hybrid) return nullptr;
    if (!hybrid->is_paged_attn()) return nullptr;
    return hybrid->get_mem_attn_paged();
}

bool llama_memory_paged_can_admit(
        llama_memory_t       mem,
        llama_seq_id         seq_id,
        uint32_t             n_new_tokens,
        const llama_seq_id * accepted,
        size_t               n_accepted) {
    auto * paged = llama_memory_paged_cast(mem);
    if (!paged) return true;
    std::vector<llama_seq_id> acc;
    acc.reserve(n_accepted);
    for (size_t i = 0; i < n_accepted; ++i) acc.push_back(accepted[i]);
    return paged->can_admit(seq_id, n_new_tokens, acc);
}

int llama_memory_paged_evict_seq(llama_memory_t mem, llama_seq_id seq_id) {
    if (g_llama_tp_leader) {
        llama_tp_mirror_memory(mem, PIPE_TP_CTRL_PAGED_EVICT, seq_id, 0, 0, 0, 0);
    }

    auto * paged = llama_memory_paged_cast(mem);
    const int res = paged ? paged->evict_seq_to_warm(seq_id) : -1;

    if (g_llama_tp_leader) {
        llama_tp_trace_mem("leader  ", PIPE_TP_CTRL_PAGED_EVICT, seq_id, 0, 0, 0, 0, res);
    }

    return res;
}

// llama state API

static void llama_tp_refuse_state_restore(const char * fn) {
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set()) {
        LLAMA_LOG_ERROR("%s: not supported under cross-host tensor parallelism: the peer rank holds "
                        "a different shard of this state and cannot be restored from one blob. Run "
                        "with --ctx-checkpoints 0 --cache-ram 0 and without slot save/restore. "
                        "(Further refusals are not logged.)\n", fn);
    }
}

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    // Cross-host tensor parallelism: a state RESTORE is the one memory mutation this design does
    // not mirror. Rank 1's KV and SSM state is a DIFFERENT SHARD of the same logical state (its
    // own rows of cache_k/v and cache_r/s), so rank 0's blob is meaningless there - and
    // llama-memory-recurrent's serialiser writes n_embd_s, so shipping it would be rejected
    // rather than silently misapplied. Restoring on rank 0 alone would leave the two ranks with
    // different KV contents and produce a plausible wrong answer, so it is refused instead.
    // Server context checkpoints and /slots restore therefore have to be off under --tp-world.
    if (g_llama_tp_leader == ctx) {
        llama_tp_refuse_state_restore(__func__);
        return 0;
    }

    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    if (g_llama_tp_leader == ctx) {
        llama_tp_refuse_state_restore(__func__);
        return false;
    }

    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}
size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    // Cross-host tensor parallelism: a state RESTORE is the one memory mutation this design does
    // not mirror. Rank 1's KV and SSM state is a DIFFERENT SHARD of the same logical state (its
    // own rows of cache_k/v and cache_r/s), so rank 0's blob is meaningless there - and
    // llama-memory-recurrent's serialiser writes n_embd_s, so shipping it would be rejected
    // rather than silently misapplied. Restoring on rank 0 alone would leave the two ranks with
    // different KV contents and produce a plausible wrong answer, so it is refused instead.
    // Server context checkpoints and /slots restore therefore have to be off under --tp-world.
    if (g_llama_tp_leader == ctx) {
        llama_tp_refuse_state_restore(__func__);
        return 0;
    }

    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    // Cross-host tensor parallelism: a state RESTORE is the one memory mutation this design does
    // not mirror. Rank 1's KV and SSM state is a DIFFERENT SHARD of the same logical state (its
    // own rows of cache_k/v and cache_r/s), so rank 0's blob is meaningless there - and
    // llama-memory-recurrent's serialiser writes n_embd_s, so shipping it would be rejected
    // rather than silently misapplied. Restoring on rank 0 alone would leave the two ranks with
    // different KV contents and produce a plausible wrong answer, so it is refused instead.
    // Server context checkpoints and /slots restore therefore have to be off under --tp-world.
    if (g_llama_tp_leader == ctx) {
        llama_tp_refuse_state_restore(__func__);
        return 0;
    }

    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

// compat: llama_batch -> llama_batch_ext -> encode/decode

int llama_context::encode(const llama_batch & batch_inp) {
    // MTP hook batches carry both token (next-token id) and embd (h_nextn row),
    // so accept either present rather than requiring exactly one.
    GGML_ASSERT(batch_inp.token || batch_inp.embd);

    llama_batch_compat compat(this, batch_inp, model.hparams.n_embd_inp_enc());
    // fork: a llama_batch with logits asks for sparse encoder outputs (DSpark encode)
    return encode(*compat.batch_ext, batch_inp.logits != nullptr);
}

int llama_context::decode(const llama_batch & batch_inp) {
    GGML_ASSERT(batch_inp.token || batch_inp.embd);

    // fork: carry the embd rows at the fork's per-batch width (llama_fork_n_embd)
    const size_t n_embd_row = batch_inp.embd ? llama_fork_n_embd(cparams, model, batch_inp.token != nullptr) : 0;
    auto mark_outputs = [&](llama_batch_ext & ext) {
        if (!batch_inp.logits && cparams.embeddings) {
            // fork: without logits an embeddings context outputs every row, also under embd_sparse_outputs
            for (auto & tok : ext.tokens) {
                tok.output = true;
            }
        }
    };
    if (batch_inp.embd && !compat_ext_busy) {
        if (!compat_ext) {
            compat_ext = std::make_unique<llama_batch_ext>(this);
        }
        compat_ext->clear(); // keeps capacity
        compat_ext->mem = llama_get_memory(this); // memory can be recreated between calls
        llama_batch_compat::init(*compat_ext, batch_inp, n_embd_row);
        mark_outputs(*compat_ext);
        compat_ext_busy = true;
        const int ret = decode(*compat_ext);
        compat_ext_busy = false;
        return ret;
    }
    llama_batch_compat compat(this, batch_inp, n_embd_row);
    mark_outputs(*compat.batch_ext);
    return decode(*compat.batch_ext);
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const dspark_api_scope dst_scope("llama_decode", ctx, batch.n_tokens);
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
    LLAMA_LOG_INFO("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    const dspark_api_scope dst_scope(type == LLAMA_PROCESS_TYPE_DECODE ? "llama_process(decode)" : "llama_process(encode)", ctx);
    switch (type) {
        case LLAMA_PROCESS_TYPE_ENCODE: return ctx->encode(*batch);
        case LLAMA_PROCESS_TYPE_DECODE: return ctx->decode(*batch);
    }
    return -1;
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}
