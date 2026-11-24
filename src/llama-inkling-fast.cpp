// Host engine for the Inkling-2 fast path (arch inkling2_loop). Schedule transcribed from
// src/models/inkling2.cpp (build_layer, build_output) and src/models/inkling2-loop.cpp (graph).
//
// Device work goes to ggml/src/ggml-cuda/inkling/*.cu through ggml_backend_reg_get_proc_address (libllama has no
// HIP headers). The ABI structs below mirror ggml/src/ggml-cuda/inkling/inkling-fast.h; keep them in sync.

#include "llama-inkling-fast.h"

#define IKF_FAIL_NULL do { LLAMA_LOG_ERROR("inkling fast path: step failed at %s:%d\n", __FILE__, __LINE__); return nullptr; } while (0)

#include "llama-batch.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"
#include "llama-vocab.h"
#include "models/models.h"

#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int IKF_MAX_CHUNK   = 2048;  // == IKF_MAX_CHUNK in inkling-fast.h (keep in sync)
constexpr int IKF_MAX_STATES  = 8;     // == IKF_MAX_STATES in inkling-fast.h
constexpr int IKF_HEAD_GROUP  = 64;    // output rows per LM-head group (bounds the logits scratch)
constexpr int IKF_GRAPH_T_MAX = 16;    // batches 2..IKF_GRAPH_T_MAX are graph-replayed (IKF_GRAPH_MULTI, default on)
constexpr int IKF_MS_T        = 32;    // == IKF_MS_T in inkling-fast.h: table capacity (runtime cap: ikf_t_fast())
constexpr int IKF_GRAPH_KEY_T = IKF_MS_T + 1;   // graph / program key stride: > any graphed Tc and n_out (<= Tc)
constexpr int IKF_MAX_SEQ     = 16;    // sequences one engine serves
constexpr int IKF_W_BF16      = 0;     // == IKF_W_BF16 in inkling-fast.h
constexpr int IKF_W_F32       = 1;     // == IKF_W_F32 in inkling-fast.h
constexpr int IKF_W_ML8       = 2;     // == IKF_W_ML8 in inkling-fast.h (GGML_TYPE_ML8_FP8 after ikf_ml8_repack)
constexpr int IKF_KV_BF16     = 0;     // == IKF_KV_BF16 in inkling-fast.h
constexpr int IKF_KV_ML8_4    = 1;     // == IKF_KV_ML8_4 in inkling-fast.h
// ML8_4 block bytes for sc fp16 scales per 256-value block (== ikf_ml8_layout<SC>::BLK in inkling-fast.h): 2*sc + 160.
// Row bytes per position per K (or V) = 4 blocks: 656 (sc = 2, default) or 648 (sc = 1, IKF_KV_SCALES=1).
constexpr int ikf_ml8_blk(int sc) { return 2 * sc + 160; }

// IKF_T_MAX (1..IKF_MS_T, default IKF_MS_T): largest batch on the decode path (device MS table, per-token decode
// attention, per-sequence state indexed on device). T <= cap: decode path; T > cap: prefill path (one host sequence,
// GEMM / flash prefill kernels). With IKF_T_MAX=16 the routing is the one the engine had when IKF_MS_T was 16.
// Batches of 17..cap tokens use the per-token decode attention (multi = 1), the prefill GEMM / MoE / router ops (all
// valid for any T) and the unfused post conv + mix (the fused ikf_post_mix has a grid barrier, kept at T <= 16).
static int ikf_t_fast() {
    static const int v = [] {
        const char * e = std::getenv("IKF_T_MAX");
        const int x = e ? std::atoi(e) : IKF_MS_T;
        return std::min(std::max(x, 1), IKF_MS_T);
    }();
    return v;
}

// IKF_MEM_LOG=1: print VRAM allocation accounting (per call site, engine totals).
static bool ikf_mem_log() {
    static const bool on = [] { const char * e = std::getenv("IKF_MEM_LOG"); return e && std::atoi(e) != 0; }();
    return on;
}

// IKF_T32_FIRST=1: verify batches up to 32 tokens are graph-replayed (default 16), fused post conv + mix (IKF_FUSE_T
// default 32) and one router launch (IKF_ROUTER_T32 default 1). Unset = unchanged. Off under IKF_RUNNER (the runner
// records the router only up to IKS_PF_MIN_T tokens).
static bool ikf_t32_first() {
    static const bool v = [] {
        const char * e = std::getenv("IKF_T32_FIRST");
        const char * r = std::getenv("IKF_RUNNER");
        return e && std::atoi(e) == 1 && !(r && std::atoi(r) != 0);
    }();
    return v;
}

// largest batch length that is graph-replayed (multi-token graphs need Tc <= ikf_t_fast() as well)
static int ikf_graph_t_max() {
    return ikf_t32_first() ? IKF_MS_T : IKF_GRAPH_T_MAX;
}

// ---- ABI mirror of inkling-fast.h (layout must match) ----
struct ikf_seg {
    const void * W; int wtype; int rows; int K;
    const float * x; int x_ld;
    float * y; int y_ld;
    int accumulate;
};

struct ikf_attn_prep_args {
    const float * q; const float * k; const float * v; const float * r;
    const float * kdyn; const float * vdyn;
    const float * k_conv_w; const float * v_conv_w; const float * q_clip_w; const float * rel_clip_w;
    float * conv_state;
    void * k_cache; void * v_cache; int cap; int is_swa;
    int kv_fmt; const uint8_t * k_lut; const uint8_t * v_lut; float * kv_tmp;
    const int32_t * pos;
    float * q_out; float * r_out;
    int n_head, n_head_kv, hd, n_rel, L;
    float qk_clip, rel_clip, eps_rms, log_scale_alpha;
    int log_scale_floor;
    int kv_rot;
    int kv_sc;
    const int32_t * ms;
    size_t conv_seq;
    float * cs;              // IKF_CSFOLD: K / V conv steps of this visit, null: none
    size_t cs_seq, cs_step;
};

struct ikf_attn_args {
    const float * q; const float * r; const float * sink; const float * gate;
    const float * rel_bias;
    const void * k_cache; const void * v_cache; int cap; int is_swa; int window; int extent;
    int kv_fmt; const uint8_t * k_lut; const uint8_t * v_lut;
    const int32_t * pos;
    float * out;
    int n_head, n_head_kv, hd, n_rel;
    float scale;
    void * ws; size_t ws_bytes;
    int kv_sc;
    const int32_t * ms;
    int multi;
    int seg_all;
    const void * prep;       // IKF_ATT_PREPFOLD: ikf_attn_prep_args of this visit, null: none
};

// Kernel entry points and runtime calls, resolved by name from the device backend. Streams and device
// pointers are passed as void *; the ABI is the same as the hipStream_t / pointer signatures.
struct Api {
    bool (*gemv_multi)(const ikf_seg *, int, int, void *);
    bool (*gemm_bf16)(const void *, int, int, const float *, int, float *, int, int, int, void *, size_t, void *);
    bool (*cvt_bf16)(const float *, int, int, int, uint16_t *, void *) = nullptr;                       // optional (W14)
    bool (*gemm_bf16_x16)(const void *, int, int, const uint16_t *, int, float *, int, int, int, void *) = nullptr;
    size_t (*gemm_ws)(int, int, int);
    bool (*mix_rms)(const float * const *, int, const float *, int, float * const *, float * const *,
                    const float * const *, float, int, int, void *);
    bool (*loop_messages)(const float * const *, int, const float * const *, int, float *, int, int, void *);
    bool (*ctrl_pair)(const float *, const float *, float *, int, int, void *);
    bool (*ctrl_blend)(const float *, const float *, const float *, const float *, float *, const float *, float *,
                       float, int, int, void *);
    bool (*mix_pair)(const float * const *, int, const float *, int, const float *, float * const *, float *, int, int, void *);
    bool (*post_mix)(const float *, const float *, float *, int, int, int, const float *, float *, float *,
                     const float * const *, int, const float *, int, const float *, float * const *, float * const *,
                     const float * const *, float *, float, const int32_t *, size_t, int, int, void *);
    bool (*post_mix_cs)(const float *, const float *, float *, int, int, int, const float *, float *, float *,
                        const float * const *, int, const float *, int, const float *, float * const *, float * const *,
                        const float * const *, float *, float, const int32_t *, size_t, int, int, float *, size_t, size_t,
                        void *) = nullptr;   // IKF_CONV_FOLD
    // IKF_WO_PMA: WO GEMV + post conv + mix (ikf_wo_post_mix). Returns -1 with nothing launched when not supported
    int (*wo_post_mix)(const ikf_seg *, int, const float *, const float *, float *, int, int, int, const float *, float *,
                       float *, const float * const *, int, const float *, int, const float *, float * const *,
                       float * const *, const float * const *, float *, float, const int32_t *, size_t, int, int, float *,
                       size_t, size_t, void *) = nullptr;
    bool (*ctrl_blend3)(const float *, const float *, const float *, const float *, float *, const float * const *,
                        float *, float, int, int, void *);
    bool (*router)(const float *, const float *, float *, const float *, int, int, float, int32_t *, float *,
                   const uint8_t *, int64_t, const uint8_t *, int64_t, const uint8_t **, const uint8_t **, int, int, void *);
    bool (*attn_prep)(const ikf_attn_prep_args *, int, void *);
    // IKF_QKV_PREP: the qkv GEMV (one WMMA launch) with the attention prep folded in; -1: not supported, nothing launched
    int (*qkv_prep)(const ikf_seg *, int, const int *, const int *, int, const ikf_attn_prep_args *, void *) = nullptr;
    bool (*gemv_wmma)(const ikf_seg *, int, int, void *) = nullptr;   // rfp_gemv_wmma (IKF_QKV_ALLWMMA / the check)
    bool (*post_conv)(const float *, const float *, float *, int, int, int, const float *, float *, const int32_t *, size_t,
                      int, int, void *);
    bool (*conv_steps)(const float *, int, int, int, int, const float *, size_t, float *, size_t, size_t, const int32_t *,
                       int, void *) = nullptr;
    bool (*conv_steps2)(const float *, const float *, int, int, int, const float *, size_t, float *, size_t, size_t,
                        const int32_t *, int, void *) = nullptr;                                  // IKF_CONV_STEPS1
    bool (*ctrl_fused)(int, const float *, const float *, const float *, float *, float *, float *, const float * const *,
                       const void * const *, const void * const *, const void * const *, int, const float *, float *, int64_t,
                       float, int, int, int, void *) = nullptr;   // IKF_CTRL_FUSED
    bool (*ctrl_fused2)(int, const float *, const float *, const float *, float *, float *, float *, const float * const *,
                       const void * const *, const void * const *, const void * const *, int, const float *, float *, int64_t,
                       float, int, int, int, void *) = nullptr;   // IKF_CTRL_FUSED=2
    bool (*route)(const float *, const float *, int, int, float, int32_t *, float *, const uint8_t *, int64_t,
                  const uint8_t *, int64_t, const uint8_t **, const uint8_t **, int, void *);
    bool (*softcap)(float *, int, int, float, int, void *);
    bool (*attn)(const ikf_attn_args *, int, int, void *);
    size_t (*attn_ws)(int, int, int, int);
    bool (*kv_init)(int, int, int, int);
    const uint8_t * (*kv_lut)(int, int);
    bool (*moe_gate_up)(int, const uint8_t * const *, const float *, const float *, int, int, int, float, float,
                        float *, int, void *);
    bool (*moe_down)(int, const uint8_t * const *, const float *, int, int, int, float *, int, int, void *);
    bool (*ml8_repack)(void *, int, int, void *, void *) = nullptr;
    bool   (*rec_begin)(void) = nullptr;            // rfp_rec_begin
    void * (*rec_end)(void) = nullptr;              // rfp_rec_end (rfp_prog *)
    void   (*prog_free)(void *) = nullptr;          // rfp_prog_free
    bool   (*prog_launch)(void *, void *) = nullptr; // ikf_prog_launch (Inkling runner)
    // IKF_RUNNER=2: segmented recording (rfp-prog.h); light segments launch through light_launch (ikf_light_launch)
    bool   (*seg_rec_begin)(bool (*)(const void *, void *)) = nullptr;                // rfp_rec_begin_seg
    bool   (*seg_replay_begin)(const void *, bool (*)(const void *, void *)) = nullptr; // rfp_rec_begin_replay
    bool   (*seg_flush)(void *) = nullptr;                                            // rfp_rec_seg_flush
    void * (*seg_rec_end)(void) = nullptr;                                            // rfp_rec_end_seg (segment list)
    bool   (*seg_replay_end)(void) = nullptr;                                         // rfp_rec_end_replay
    void   (*seg_list_free)(void *) = nullptr;                                        // rfp_seglist_free
    bool   (*light_launch)(const void *, void *) = nullptr;                           // ikf_light_launch
    bool   (*seg_pre)(void *) = nullptr;                                              // ikf_seg_pre (abort check)
    void   (*seg_post)(void *) = nullptr;                                             // ikf_seg_post (abort watch)
    bool (*moe_wmma)(int, const uint8_t * const *, const uint8_t * const *, const float *, const float *, int, int, int,
                     float, float, float *, int, int, void *) = nullptr;
    bool (*ml8_to_bf16)(const void *, int, int, uint16_t *, void *) = nullptr;
    bool (*ml8_quantize)(const void *, int, int, void *, void *) = nullptr;   // IKF_HEAD_ML8: bf16 -> ML8 copy
    bool (*moe_grouped)(int, const uint8_t * const *, const uint8_t * const *, const float *, const float *, int, int, int,
                        float, float, float *, float *, int, int, void *);
    bool (*moe_dedup)(int, const uint8_t * const *, const uint8_t * const *, const float *, const float *, int, int, int,
                      float, float, float *, float *, int, int, void *) = nullptr;   // IKF_MOE_DEDUP
    bool (*embed_norm)(const void *, const int32_t *, const float *, float *, int, int, float, void *);
    bool (*rmsnorm)(const float *, const float *, float *, int, int, float, void *);
    bool (*rmsnorm_cp)(const float *, const float *, float *, int, int, float, float *, void *) = nullptr;   // IKF_FUSE
    bool (*gather)(const float *, const int32_t *, float *, int, int, void *);
    bool (*situ)(const float *, const float *, float *, int64_t, int, float, float, void *);
    bool (*moe_combine)(const float *, float *, int, int, int, int, void *);
    bool (*moe_defer)(int) = nullptr;     // rfp_moe_defer_next (IKF_FOLD_COMBINE)
    bool (*moe_flush)(void) = nullptr;    // rfp_moe_flush_combine (IKF_FOLD_COMBINE)
    void * (*rt_malloc)(size_t);
    void   (*rt_free)(void *);
    void   (*mem_info)(size_t *, size_t *) = nullptr;   // ikf_rt_mem_info (optional, IKF_MEM_LOG)
    void * (*rt_host_malloc)(size_t);
    void   (*rt_host_free)(void *);
    void * (*stream_create)(void);
    void   (*stream_destroy)(void *);
    int    (*stream_sync)(void *);
    int    (*memcpy)(void *, const void *, size_t, int, void *);
    int    (*memcpy2d)(void *, size_t, const void *, size_t, size_t, size_t, void *) = nullptr;   // optional
    int    (*memset)(void *, int, size_t, void *);
    int    (*graph_begin)(void *);
    void * (*graph_end)(void *);
    int    (*graph_launch)(void *, void *);
    void   (*graph_free)(void *);
    bool   (*radiance_moe)(const float *, int64_t, int64_t, bool, const int *, int, int, int, const void *, int64_t,
                           const float *, float *, int, int, void *, size_t, void *);
    size_t (*radiance_ws)(int, int, int, int, int, int);
    bool   (*ml8_moe)(const float *, int64_t, int64_t, bool, const int *, int, int, int, const void *, int64_t,
                      const float *, float *, int, int, void *, size_t, void *);
    bool   (*ml8_moe_pf)(const float *, int64_t, int64_t, bool, const int *, int, int, int, const void *, int64_t,
                      const float *, float *, int, int, void *, size_t, void *);
    bool   (*radiance_moe_pf)(const float *, int64_t, int64_t, bool, const int *, int, int, int, const void *, int64_t,
                      const float *, float *, int, int, void *, size_t, void *);
    size_t (*ml8_ws)(int, int, int, int, int, int);
    // IKF_PREFETCH (ik-prefetch.cu), optional: expert prefetch and the fork/join events
    bool (*pf_prefetch)(const int32_t *, int, int, int, int, int, const uint8_t *, int64_t, int64_t, const uint8_t *,
                        int64_t, int64_t, unsigned *, int, void *) = nullptr;   // (ids, T, stride, N, E, max_e, gu.., dn.., sink, blocks, stream)
    void * (*ev_new)(void) = nullptr;
    void   (*ev_free)(void *) = nullptr;
    bool   (*ev_record)(void *, void *) = nullptr;   // (event, stream)
    bool   (*ev_wait)(void *, void *) = nullptr;     // (event, stream)
    // IKF_GPU_ARGMAX / IKF_PIPE (optional: absent kernels turn the feature off)
    bool   (*argmax_rows)(const float *, int, int, int32_t *, int32_t *, void *) = nullptr;   // (x, n, V, out, tok, stream)
    int    (*ev_sync)(void *) = nullptr;             // host wait for an event
};

template <typename F>
F sym(void * p) {
    return reinterpret_cast<F>(p);
}

// ---- IKF_ROUTE_DUMP=<path> (debug, eager): per decode batch with T in 2..32, the router's top-8 experts of every visit ----
// File records (int32 fields, little endian):
//   visit record:  {step, visit, T} then T rows x 8 expert ids (the router's top-8 of that visit, row = batch row)
//   map record:    {step, -1, T}   then T rows x {seq, pos} (the batch row's sequence and position), written once per batch
// step: 1-based id of the batch, bumped per batch (run_chunk). llama_ikf_route_dump_step() returns the latest id, so the
// server can tag its acceptance lines (<path>.acc) with the verify batch they judge.
static int g_rd_step = 0;
static FILE * route_dump_file() {
    static FILE * f = [] {
        const char * p = std::getenv("IKF_ROUTE_DUMP");
        return p && *p ? std::fopen(p, "wb") : nullptr;
    }();
    return f;
}
static void route_dump_i32(const int32_t * v, size_t n) {
    if (FILE * f = route_dump_file()) {
        std::fwrite(v, sizeof(int32_t), n, f);
        std::fflush(f);
    }
}

// ---- IKF_ROUTE_LOOKAHEAD=1 and IKF_PREFETCH=N (debug / perf, both off by default) ----
// Predictor: router of visit v+1 applied to visit v's router input NF_v, with top-IKF_PRED_K selection. The route op
// emits its ids in descending score order, so the first m entries are the top-m prediction (m = 8, 10, 12, 16).
// Scratch only: the stream and the model outputs are unchanged.
constexpr int IKF_PRED_K = 16;   // IKS_MAXK of the device router

bool lk_env_on() {
    static const bool on = [] { const char * e = std::getenv("IKF_ROUTE_LOOKAHEAD"); return e && std::atoi(e) != 0; }();
    return on;
}

struct LkBatch {
    bool on = false;                 // IKF_ROUTE_LOOKAHEAD: stats on (graphs and the runner are off)
    int v = 0;                       // visit index inside the current batch
    bool have = false;               // pa holds the prediction for visit v (made at visit v-1)
    std::vector<int> slots;          // visit index -> layer slot, in enqueue order
    float * RL = nullptr, * Wp = nullptr;                  // predictor router logits / weights scratch
    const uint8_t ** GUP = nullptr, ** DNP = nullptr;      // predictor router ptr tables scratch
    int32_t * dPred = nullptr;       // device predictions [visit][IKF_MAX_CHUNK][IKF_PRED_K]
    std::vector<int32_t> pa;         // host copy of the prediction for visit v [T][IKF_PRED_K]
};

constexpr int kLkM[4] = { 8, 10, 12, 16 };   // prediction sizes scored

struct LkPred {
    long n_tok = 0, n_union = 0;
    double mass_tot = 0;
    double ov[4] = {}, ovu[4] = {}, cov[4] = {};               // per prediction size: token overlap, union overlap, mass
    int kmax = 0;
    std::vector<long> hist = std::vector<long>(65, 0);          // top-8 overlap count of each token (clamped to 64)
    std::vector<double> ov_v, ovu_v;                            // per visit index, top-8: token sum, union sum
    std::vector<long> n_v, nu_v;
};

void lk_print(const char * name, const LkPred & p) {
    if (p.n_tok == 0) {
        fprintf(stderr, "IKF_ROUTE_LOOKAHEAD %s: no data\n", name);
        return;
    }
    fprintf(stderr, "IKF_ROUTE_LOOKAHEAD %s: tokens=%ld visit batches=%ld\n", name, p.n_tok, p.n_union);
    for (int mi = 0; mi < 4; ++mi) {
        fprintf(stderr, "  top-%-2d: token overlap |pred & act|/k = %.4f | union overlap = %.4f | weight mass covered = %.4f\n",
                kLkM[mi], p.ov[mi] / (double) p.n_tok, p.ovu[mi] / (double) std::max(1L, p.n_union),
                p.cov[mi] / std::max(1e-30, p.mass_tot));
    }
    fprintf(stderr, "  top-8 per-token overlap distribution (fraction of tokens):\n   ");
    for (int c = p.kmax; c >= 0; --c) {
        fprintf(stderr, " %d/%d=%.4f", c, p.kmax, (double) p.hist[c] / (double) p.n_tok);
    }
    fprintf(stderr, "\n  top-8 per visit (v predicted from v-1; token mean / union mean):\n");
    for (size_t v = 0; v < p.n_v.size(); ++v) {
        if (v == 0 || p.n_v[v] == 0) {
            fprintf(stderr, "   v%02zu n/a\n", v);
            continue;
        }
        fprintf(stderr, "   v%02zu %.4f / %.4f\n", v, p.ov_v[v] / (double) p.n_v[v],
                p.nu_v[v] ? p.ovu_v[v] / (double) p.nu_v[v] : 0.0);
    }
}

struct LkStats {
    LkPred pred;
    ~LkStats() {
        if (pred.n_tok) lk_print("(predictor: router_{v+1} on NF_v, top-16 selection)", pred);
    }
};

LkStats g_lk;

// Scores the predictions P (row stride IKF_PRED_K) against the actual routing A / Wt ([T][k]) of visit vis.
void lk_score(LkPred & p, size_t vis, const int32_t * P, const int32_t * A, const float * Wt, int T, int k, int n_expert) {
    if (k <= 0) return;
    p.kmax = std::max(p.kmax, k);
    if (p.ov_v.size() <= vis) {
        p.ov_v.resize(vis + 1, 0.0); p.ovu_v.resize(vis + 1, 0.0); p.n_v.resize(vis + 1, 0); p.nu_v.resize(vis + 1, 0);
    }
    std::vector<char> au(n_expert, 0);
    std::vector<std::vector<char>> pu(4, std::vector<char>(n_expert, 0));
    for (int t = 0; t < T; ++t) {
        const int32_t * pt = P + (size_t) t * IKF_PRED_K;
        int cnt[4] = { 0, 0, 0, 0 };
        for (int j = 0; j < k; ++j) {
            const int32_t a = A[t * k + j];
            const float w = Wt[t * k + j];
            if (a < 0 || a >= n_expert) continue;
            au[a] = 1;
            p.mass_tot += w;
            for (int mi = 0; mi < 4; ++mi) {
                bool in = false;
                for (int i = 0; i < kLkM[mi] && !in; ++i) in = pt[i] == a;
                if (in) { cnt[mi]++; p.cov[mi] += w; }
            }
        }
        for (int mi = 0; mi < 4; ++mi) {
            for (int i = 0; i < kLkM[mi]; ++i) {
                const int32_t e = pt[i];
                if (e >= 0 && e < n_expert) pu[mi][e] = 1;
            }
            p.ov[mi] += cnt[mi] / (double) k;
        }
        p.hist[std::min(cnt[0], 64)]++;
        p.n_tok++;
        p.ov_v[vis] += cnt[0] / (double) k;
        p.n_v[vis]++;
    }
    long ua = 0;
    for (int e = 0; e < n_expert; ++e) ua += au[e];
    if (ua == 0) return;
    p.n_union++;
    long inter0 = 0;
    for (int mi = 0; mi < 4; ++mi) {
        long inter = 0;
        for (int e = 0; e < n_expert; ++e) inter += au[e] & pu[mi][e];
        p.ovu[mi] += inter / (double) ua;
        if (mi == 0) inter0 = inter;
    }
    p.ovu_v[vis] += inter0 / (double) ua;
    p.nu_v[vis]++;
}

} // namespace

struct llama_inkling_fast::impl {
    using loop_layer = llama_model_inkling2::loop_layer;

    struct Wt {
        const ggml_tensor * t = nullptr;
        int wtype = IKF_W_BF16;
    };

    struct Layer {
        Wt wq, wk, wv, wo, wqkv_gate, attn_rel, attn_sink_proj, attn_k_conv_proj, attn_v_conv_proj;
        Wt gate_inp;
        const ggml_tensor * attn_rel_bias = nullptr, * attn_rel_clip = nullptr, * attn_q_clip = nullptr;
        const ggml_tensor * attn_k_conv = nullptr, * attn_v_conv = nullptr, * attn_post_conv = nullptr;
        const ggml_tensor * ffn_post_conv = nullptr;
        const ggml_tensor * attn_norm = nullptr, * attn_q_inp_norm = nullptr, * attn_k_inp_norm = nullptr;
        const ggml_tensor * attn_v_inp_norm = nullptr;
        const ggml_tensor * attn_res_query = nullptr, * ffn_res_query = nullptr, * ffn_norm = nullptr;
        const ggml_tensor * exp_bias = nullptr;
        const ggml_tensor * gu = nullptr, * dn = nullptr;
        int etype = 0;
        int F = 0, k = 0, n_head = 0, n_head_kv = 0, hd = 0, n_rel = 0, nk = 0, cap = 0;
        bool swa = false;
        void * kc = nullptr, * vc = nullptr;                 // [cap] bf16 or ml8_4 rows (see kv_fmt)
        const uint8_t * lutk = nullptr, * lutv = nullptr;    // ml8_4 LUTs (device) for this visit
        float * conv = nullptr;
        float * qq = nullptr;   // SWA loop mix: attn_res_query row 0 replicated 3x ([3][D]), see layer()
    };

    const llama_model * model = nullptr;
    Api api {};
    void * reg = nullptr;
    void * st  = nullptr;
    std::vector<std::pair<void *, bool>> allocs;   // (ptr, pinned host)
    std::map<int, std::pair<size_t, int>> mem_by_line;   // IKF_MEM_LOG: call line -> (bytes, allocs)
    // Captured graphs of batch bodies keyed by Tc * IKF_GRAPH_KEY_T + n_out (one graph per batch length and
    // output count; the device pointers are fixed, positions and output indices are read on device). nullptr = the
    // capture could not be instantiated: that key runs eagerly.
    std::map<int, void *> graphs;
    // IKF_RUNNER=1: persistent-runner programs (rdna4-fast/rfp-prog.h) recorded instead of graphs, same keys
    std::map<int, void *> progs;
    // IKF_RUNNER=2: segment lists (rfp_seglist, recorded eagerly on the first call of a key) and their captured graphs
    std::map<int, void *> seglists;
    std::map<int, void *> seggraphs;

    int D = 0, V = 0, n_slot = 0, n_phys = 0, start = 0, end = 0, n_passes = 0, len = 0;
    int n_ctx = 0, block = 0, n_swa = 0, nconv = 0, nsconv = 0, n_extent_full = 0, n_expert = 0, gate_rank = 0;
    int chunk = IKF_MAX_CHUNK;       // prefill chunk: max batch T and size of the large per-chunk buffers (IKF_CHUNK)
    int nh_max = 0, hd_max = 0, nkv_max = 0, nk_max = 0, nrel_max = 0, k_max = 0, F_max = 0;
    int log_floor = 1;
    float eps = 1e-6f, qk_clip = 0, rel_clip = 0, log_alpha = 0, situ_beta = 1, situ_lb = 0, softcap = 0, w_scale = 1;
    int nb = 0;      // attention-residual blocks of the current pass in BS
    bool ready = false;

    // ---- sequences ----
    // Per-sequence device state lives side by side (inkling-fast.h IKF_MS_T): KV rows of sequence s at rows
    // [s*cap, (s+1)*cap) of each visit's cache, conv history at conv_all + s*conv_seq. Batches of T <= IKF_MS_T read the
    // sequence of every token from the device table MS (so one captured graph serves every sequence mix); larger
    // batches are single-sequence and get host-offset pointers (cur_seq).
    int n_seq = 1;
    size_t conv_seq = 0;      // floats of conv history per sequence (n_slot * conv_elems)
    bool dchunk = false;      // decode-path batch with 16 < T <= cap: dense / router / MoE run in 16-token decode chunks
    int cur_seq = 0;          // sequence of an eager batch with T > IKF_MS_T
    bool cur_multi = false;   // the current batch holds more than one sequence
    bool cur_segall = false;  // IKF_ATT_FUSE: every segment has GQA * len <= 16 (ikf_attn_args::seg_all)
    // graph / program key bits of the batch shape (the launch set of the attention depends on them)
    int key_mode() const { return (cur_multi ? 1 : 0) + (cur_segall ? 2 : 0) + (rec_steps ? 4 : 0); }
    int32_t * MS = nullptr;   // device [3][IKF_MS_T] sequence table (see inkling-fast.h)

    std::vector<Layer> L;
    std::vector<loop_layer> loops;   // core loop controllers, index ip - start
    LkBatch lk;                      // IKF_ROUTE_LOOKAHEAD / predictor state (off unless an env var is set)
    bool rd_on = false;              // IKF_ROUTE_DUMP: the batch being run is a dumped verify batch (eager, synced)
    int rd_visit = 0;                // IKF_ROUTE_DUMP: router visit index within the batch (0..visits-1)
    // ---- IKF_GRAPH_CHECK=1 (debug): a graphed batch with Tc > IKF_GRAPH_T_MAX runs twice from the same state: pass 0 =
    // fresh graph capture (checkpoint copies after every visit), pass 1 = eager body. The eager result is the output.
    // Prints the first visit whose checkpoint differs, the LOG rows and the conv state (max abs diff). Needs IKF_RUNNER unset.
    bool gc_on = false;              // checkpoint copies enabled (capture of pass 0, or pass 1)
    int gc_pass = 0;                 // 0 = graph pass, 1 = eager pass
    int gc_vis = 0;                  // visit index within the current pass
    std::vector<int> gc_slot;        // layer slot of each visit
    std::vector<float *> gc_ck[2];   // [pass][visit] checkpoint [IKF_MS_T][D] (rows of the batch in use)
    float * gc_conv0 = nullptr;      // conv_all snapshot before the batch
    bool pf_on = false;              // IKF_PREFETCH: prefetch of the next visit's predicted experts on pf_stream
    bool pf_pending = false;         // a prefetch was forked after the previous visit's MoE and is not yet joined
    bool oracle_on = false;          // IKF_PREFETCH_ORACLE: prefetch of the actual routed experts, main stream
    int pf_n = 0, pf_blocks = 32, or_blocks = 128;   // predicted experts per token; prefetch blocks; oracle blocks
    int64_t pf_max_bytes = 48LL << 20;                // IKF_PREFETCH_MAXB: byte cap per prefetch
    void * pf_stream = nullptr, * ev_fork = nullptr, * ev_join = nullptr;   // ev_join = prefetch done
    unsigned * pf_sink = nullptr;    // dummy store target of the prefetch kernel

    // scratch (T_max rows)
    float *A = nullptr, *B = nullptr, *Y = nullptr, *PRE = nullptr, *MSG = nullptr;
    float *MSG1[2] = {};            // prefill (T > IKF_MS_T): messages of one core layer, double buffer [4][T][D]
    float *BANKS = nullptr;         // prefill: bank snapshot, IKF_MAX_STATES blocks of chunk * D floats
    float *N0 = nullptr, *N1 = nullptr, *N2 = nullptr, *M0 = nullptr, *M1 = nullptr, *M2 = nullptr, *C = nullptr;
    float *Qr = nullptr, *Kr = nullptr, *Vr = nullptr, *KD = nullptr, *VD = nullptr, *Rr = nullptr, *SK = nullptr;
    float *G = nullptr, *Qo = nullptr, *Ro = nullptr, *ATT = nullptr, *WO = nullptr;
    float *PAIR = nullptr, *GT = nullptr, *GA = nullptr, *GF = nullptr;
    float *RL = nullptr, *NF = nullptr, *MF = nullptr, *W = nullptr, *GUP = nullptr, *H = nullptr, *DN = nullptr,
          *MO = nullptr;
    float *HN = nullptr, *HX = nullptr, *LOG = nullptr;
    float *BS[IKF_MAX_STATES] = {};
    int32_t *TOK = nullptr, *POS = nullptr, *IDX = nullptr, *IDX0 = nullptr, *RIDS = nullptr;
    const uint8_t ** GUP_PTR = nullptr, ** DNP_PTR = nullptr;
    int32_t * stage = nullptr;   // pinned host: [TOK | POS | IDX], IKF_MAX_CHUNK each, then the MS table (3*IKF_MS_T)
    // token_embd lives in host memory (llama.cpp keeps the input embedding on the CPU): rows are gathered on the
    // CPU into emb_stage (pinned) and uploaded to EMB [T][D] bf16; embed_norm then reads EMB with identity ids.
    bool emb_host = false;
    uint16_t * emb_stage = nullptr; uint16_t * EMB = nullptr; int32_t * IOTA = nullptr;
    // IKF_PIPE: the embedding table is copied to the device (TE, V-row bf16 of token_embd) so the lookup of a
    // device-fed token needs no host gather; emb_dev selects it for every batch when the table is on the host.
    uint16_t * TE = nullptr;
    bool emb_dev = false;

    // ---- IKF_GPU_ARGMAX / IKF_PIPE state ----
    // gpu_argmax: the greedy id of every output row is computed on device (IDS) and copied D2H asynchronously into
    // ids_ring; the logits stay on device (lazy_*) until llama_get_logits* asks for them. pipe_on (single sequence,
    // T = 1 greedy): the step after a committed one is enqueued before the host reads its input, its input being the
    // device argmax (TOK). pipe_pend: that lookahead step (position sq[0].n_past) is enqueued and not yet validated.
    bool gpu_argmax = false;
    bool pipe_on = false;
    bool pipe_pend = false;
    int  pipe_miss = 0;                 // consecutive lookahead misses (sampled output): see pipe_t1
    int32_t * IDS = nullptr;            // device [IKF_MAX_CHUNK] argmax ids of one batch
    int32_t * ids_ring = nullptr;       // pinned host [2][IKF_MAX_CHUNK]: half h holds ids of the rows of that batch
    void * ev_ids[2] = {};              // recorded behind the ids copy of half h
    void * ev_h2d[2] = {};              // recorded behind the staging upload of half h (reuse guard of the staging)
    float * LOG0 = nullptr;             // LOG as allocated (even positions in pipe mode)
    float * LOG1 = nullptr;             // [V] odd-position logit row (pipe mode): the lookahead never overwrites LOG0
    float * conv_pre = nullptr;         // [conv_seq] conv state before the pending lookahead step (undo)
    int32_t * pipe_stage = nullptr;     // pinned host [2][3*IKF_MS_T + 2*IKF_MAX_CHUNK]: MS | TOK | POS per parity
    float * lazy_src = nullptr;         // LOG rows of the last graphed batch, copied to lazy_dst when requested
    float * lazy_dst = nullptr;
    int     lazy_n = 0;
    bool    lazy_on = false;
    bool    ids_ok = false;             // ids of the current decode call are produced (no eager chunk so far)
    int64_t dec_row0 = 0;               // first logit row of the current decode call
    int64_t ids_row0 = 0;               // ids valid for rows [ids_row0, ids_row0 + ids_n) at ids_ring[ids_half * IKF_MAX_CHUNK + row - ids_row0]
    int     ids_n = 0;
    int     ids_half = 0;
    void * ws_gemm = nullptr, * ws_att = nullptr, * ws_moe = nullptr;
    int kv_fmt = IKF_KV_ML8_4;      // IKF_KV env: ml8_4 (default) or bf16
    int kv_sc = 2;                  // ml8_4 fp16 scales per 256-value block: IKF_KV_SCALES 2 (default) or 1 (legacy)
    float * kvtmp = nullptr;        // ml8_4: f32 K|V rows of one prep call [chunk][2*nk_max]
    uint16_t * w16 = nullptr;       // ML8 dense weights: bf16 dequant scratch of one weight (prefill), w16_elems values
    void * head_ml8 = nullptr;      // IKF_HEAD_ML8: ML8 copy of output.weight (rows V), used for n <= IKF_MS_T only
    bool head_host = false;         // output.weight is host memory: head_ml8 is the only head copy, no device head
    size_t w16_elems = 0;
    size_t ws_gemm_bytes = 0, ws_att_bytes = 0, ws_moe_bytes = 0;

    // ---- rewind / state (see the design notes in reports/FP-W8.txt) ----
    // Conv history of all visit slots in one arena (slot il at conv_all + il * conv_elems), so a snapshot is one
    // device-to-device copy. Snapshot arena: SN_DEC decode-end snapshots then SN_CHK chunk-end snapshots.
    static constexpr int SN_DEC = 16;
    static constexpr int SN_CHK = 2;
    float * conv_all = nullptr;
    size_t conv_elems = 0;                 // floats of conv history per visit slot
    float * snap_arena = nullptr;          // [n_seq][SN_DEC + SN_CHK][conv_seq]
    // A ring slot of SWA layer holds positions [n - cap, n). Positions [q - n_swa + 1, q) are needed by a query at
    // q, so a restore to q is exact iff n - q <= cap - n_swa + 1 (min over the SWA visit slots; see create()).
    int64_t swa_slack = 0;
    struct Seq {
        int n_past = 0;
        std::vector<int32_t> hist;         // token id at each position [0, n_past)
        std::vector<int32_t> ends;         // lengths at which a batch (decode step or prefill chunk) ended, increasing
        int32_t snap_pos[SN_DEC + SN_CHK];
        int dec_next = 0, chk_next = 0;
        int32_t step_start = 0, step_len = 0;   // last batch with recorded steps: start position, length (0 = none)
        Seq() { for (int32_t & x : snap_pos) x = -1; }
    };
    std::vector<Seq> sq;
    // Fast rewind (IKF_REWIND_FAST): every batch of 2..n_tok tokens records the conv history after each prefix
    // (steps_all[q][j-1]), so a rewind inside the last batch of q is one copy (rewind_fast). IKF_REWIND_CHECK=1 also
    // runs the replay and compares the two conv states.
    bool fast_rw = false, fast_chk = false, rec_steps = false;   // rec_steps: the batch being run records its steps
    bool conv_fold = false;   // IKF_CONV_FOLD: WO / MO conv steps written by the post conv + mix (not by ikf_conv_steps)
    bool wo_pma = false;      // IKF_WO_PMA: the WO GEMV runs inside the post conv + mix (ikf_wo_post_mix)
    bool conv_kv = false;     // IKF_CSFOLD: K / V conv steps written by the attention prep (not by ikf_conv_steps / _2)
    bool ctrl_fused_on = false, conv2_on = false, router_t32 = false;
    int ctrl_fused_mode = 0;   // IKF_CTRL_FUSED: 1 (one launch, grid barrier) or 2 (three launches, no barrier)
    // IKF_CTRL_FUSED, IKF_CONV_STEPS1, IKF_ROUTER_T32 (off under IKF_RUNNER)
    const float * cp_src = nullptr; float * cp_dst = nullptr; int64_t cp_n = 0; bool cp_done = false;   // block push folded into ikf_ctrl_fused
    int n_tok = 0;                         // steps per sequence (IKF_REWIND_STEPS, default ikf_t_fast())
    float * steps_all = nullptr;           // [n_seq][n_tok][conv_seq]
    float * chk_conv = nullptr, * chk_fast = nullptr, * chk_snap = nullptr;   // check scratch

    float * conv_of(int s) const { return conv_all + (size_t) s * conv_seq; }
    float * snap_of(int s, int i) const { return snap_arena + ((size_t) s * (SN_DEC + SN_CHK) + i) * conv_seq; }
    float * step_of(int s, int j) const { return steps_all + ((size_t) s * n_tok + (size_t) (j - 1)) * conv_seq; }
    size_t kv_row_bytes(const Layer & l) const {
        return kv_fmt == IKF_KV_ML8_4 ? (size_t) l.n_head_kv * l.hd / 256 * ikf_ml8_blk(kv_sc)
                                      : (size_t) l.n_head_kv * l.hd * sizeof(uint16_t);
    }
    std::vector<uint8_t> host_stage;       // host staging for state I/O

    // ---- layer-input taps (see llama_inkling_taps) ----
    // Device scratch [n_tap_slots][chunk][D] f32, slot j = tap ids[j]. The copies are graph nodes of the captured
    // T=1 graph (fixed pointers); rows are scattered to the caller's buffers after the chunk's stream sync.
    float * tapd = nullptr;
    int n_tap_slots = 0;
    uint64_t tap_key = 0;                  // bitmask of the active tap ids
    const float * tap_key_base = nullptr;  // scratch base the active config was built for
    std::vector<uint32_t> tap_ids;         // active ids, ascending
    std::vector<int> tap_of_visit;         // [n_slot] -> tap slot of visit v, or -1
    int tap_hn = -1;                       // tap slot of id n_slot (final normed hidden), or -1
    std::vector<float> host_tap;           // host staging of one tap slot (host mode scatter)

    float * tap_buf(int j) const { return tapd + (size_t) j * chunk * D; }
    int tap_at(int visit) const { return visit >= 0 && visit < (int) tap_of_visit.size() ? tap_of_visit[visit] : -1; }

    // Sets the active tap configuration. A change of the ids or of the scratch base drops the captured graphs
    // (their copies are baked in). Called once per decode() call before any work.
    bool configure_taps(const llama_inkling_taps * taps) {
        std::vector<uint32_t> ids;
        if (taps) ids = taps->ids;
        uint64_t mask = 0;
        for (uint32_t id : ids) {
            if (id > (uint32_t) n_slot || (mask >> id) & 1u) return false;   // out of range or duplicate
            mask |= (uint64_t) 1 << id;
        }
        std::sort(ids.begin(), ids.end());
        const int nt = (int) ids.size();
        if (nt > n_tap_slots) {
            float * nb = fa((int64_t) nt * chunk * D);
            if (!nb) return false;
            tapd = nb;
            n_tap_slots = nt;
        }
        if (mask != tap_key || tapd != tap_key_base) {
            drop_graphs();   // the tap copies are graph nodes with the old ids and scratch base
            tap_key = mask;
            tap_key_base = tapd;
            tap_ids = ids;
            tap_of_visit.assign(n_slot, -1);
            tap_hn = -1;
            for (int j = 0; j < nt; ++j) {
                if (ids[j] == (uint32_t) n_slot) tap_hn = j; else tap_of_visit[ids[j]] = j;
            }
        }
        return true;
    }

    // Scatter the chunk's tap rows (Tc rows of each slot) to the caller's destinations: host rows at rows[t] of
    // host[j], device rows at rows[t] of dev (row stride ids.size()*D, column block j).
    //
    // Split in two so the caller can queue the copies BEFORE the chunk's single stream sync (IKF_TAP_FUSED_SYNC=1,
    // default): issue_taps() only enqueues async copies on the stream, finish_taps() (after the sync) scatters rows
    // of a staged (non-contiguous) host export. The bytes written are identical to the old per-slot copy+sync path.
    bool issue_taps(const llama_inkling_taps & tp, const int64_t * rows, int Tc, bool & staged) {
        staged = false;
        const int nt = (int) tp.ids.size();
        const size_t rowb = (size_t) D * sizeof(float);
        if (tp.dev) {
            const size_t dst_stride = (size_t) nt * rowb;
            for (int j = 0; j < nt; ++j) {
                for (int t = 0; t < Tc;) {
                    // runs of consecutive destination rows: one strided 2D copy per run (was one copy per row: nt*Tc
                    // tiny D2D copies per chunk); per-row copies if the 2D entry is missing or refuses (runner record)
                    int t1 = t + 1;
                    while (t1 < Tc && rows[t1] == rows[t1 - 1] + 1) ++t1;
                    char * dst = (char *) tp.dev + (size_t) rows[t] * dst_stride + (size_t) j * rowb;
                    const float * src = tap_buf(j) + (size_t) t * D;
                    if (!(t1 - t > 1 && api.memcpy2d && api.memcpy2d(dst, dst_stride, src, rowb, rowb, (size_t) (t1 - t), st) == 0)) {
                        for (int u = t; u < t1; ++u) {
                            char * d1 = (char *) tp.dev + (size_t) rows[u] * dst_stride + (size_t) j * rowb;
                            if (api.memcpy(d1, tap_buf(j) + (size_t) u * D, rowb, 2, st) != 0) return false;
                        }
                    }
                    t = t1;
                }
            }
            return true;
        }
        bool contiguous = true;
        for (int t = 1; t < Tc && contiguous; ++t) contiguous = rows[t] == rows[0] + t;
        if (contiguous) {
            // rows land back to back in the caller's buffer: copy straight into it, no staging, no host scatter
            for (int j = 0; j < nt; ++j) {
                if (api.memcpy(tp.host[j] + (size_t) rows[0] * D, tap_buf(j), (size_t) Tc * rowb, 1, st) != 0) return false;
            }
            return true;
        }
        staged = true;
        host_tap.resize((size_t) nt * Tc * D);
        for (int j = 0; j < nt; ++j) {
            if (api.memcpy(host_tap.data() + (size_t) j * Tc * D, tap_buf(j), (size_t) Tc * rowb, 1, st) != 0) return false;
        }
        return true;
    }

    // after the stream sync: host scatter of a staged export
    bool finish_taps(const llama_inkling_taps & tp, const int64_t * rows, int Tc, bool staged) {
        if (!staged) return true;
        const int nt = (int) tp.ids.size();
        const size_t rowb = (size_t) D * sizeof(float);
        for (int j = 0; j < nt; ++j) {
            for (int t = 0; t < Tc; ++t) {
                std::memcpy(tp.host[j] + (size_t) rows[t] * D, host_tap.data() + ((size_t) j * Tc + t) * D, rowb);
            }
        }
        return true;
    }

    // legacy path (IKF_TAP_FUSED_SYNC=0): copy + sync per slot after the chunk sync
    bool write_taps(const llama_inkling_taps & tp, const int64_t * rows, int Tc) {
        const int nt = (int) tp.ids.size();
        const size_t rowb = (size_t) D * sizeof(float);
        if (tp.dev) {
            bool staged = false;
            if (!issue_taps(tp, rows, Tc, staged)) return false;
        } else {
            host_tap.resize((size_t) Tc * D);
            for (int j = 0; j < nt; ++j) {
                if (api.memcpy(host_tap.data(), tap_buf(j), (size_t) Tc * rowb, 1, st) != 0) return false;
                if (api.stream_sync(st) != 0) return false;
                for (int t = 0; t < Tc; ++t) {
                    std::memcpy(tp.host[j] + (size_t) rows[t] * D, host_tap.data() + (size_t) t * D, rowb);
                }
            }
        }
        return api.stream_sync(st) == 0;
    }

    void drop_graphs() {
        for (auto & g : graphs) {
            if (g.second) api.graph_free(g.second);
        }
        graphs.clear();
        for (auto & g : progs) {
            if (g.second && api.prog_free) api.prog_free(g.second);
        }
        progs.clear();
        for (auto & g : seggraphs) {
            if (g.second) api.graph_free(g.second);
        }
        seggraphs.clear();
        for (auto & g : seglists) {
            if (g.second && api.seg_list_free) api.seg_list_free(g.second);
        }
        seglists.clear();
    }

    ~impl() {
        drop_graphs();
        for (auto & a : allocs) {
            if (a.second) {
                api.rt_host_free(a.first);
            } else {
                api.rt_free(a.first);
            }
        }
        if (st) api.stream_destroy(st);
        if (pf_stream) api.stream_destroy(pf_stream);
        if (api.ev_free) {
            if (ev_fork) api.ev_free(ev_fork);
            if (ev_join) api.ev_free(ev_join);
            for (int h = 0; h < 2; ++h) {
                if (ev_ids[h]) api.ev_free(ev_ids[h]);
                if (ev_h2d[h]) api.ev_free(ev_h2d[h]);
            }
        }
    }

    void * dalloc(size_t n, int line = __builtin_LINE()) {
        void * p = api.rt_malloc(n);
        if (p) {
            allocs.push_back({ p, false });
            api.memset(p, 0, n, st);
            if (ikf_mem_log()) {
                auto & m = mem_by_line[line];
                m.first += n;
                m.second += 1;
            }
        }
        return p;
    }

    float * fa(int64_t n, int line = __builtin_LINE()) { return (float *) dalloc((size_t) n * sizeof(float), line); }

    ikf_seg seg(const Wt & w, int rows, int K, const float * x, int x_ld, float * y, int y_ld, int acc = 0) const {
        ikf_seg s {};
        s.W = w.t->data; s.wtype = w.wtype; s.rows = rows; s.K = K;
        s.x = x; s.x_ld = x_ld; s.y = y; s.y_ld = y_ld; s.accumulate = acc;
        return s;
    }

    static Wt wt(const ggml_tensor * t) {
        Wt w;
        w.t = t;
        w.wtype = t->type == GGML_TYPE_F32 ? IKF_W_F32 : t->type == GGML_TYPE_ML8_FP8 ? IKF_W_ML8 : IKF_W_BF16;
        return w;
    }

    // Dense projections, any T. T <= 16: one multi-GEMV launch. T > 16: BF16 via the prefill GEMM,
    // F32 via 16-row GEMV chunks (no F32 prefill GEMM yet).
    // IKF_QKV_PREP_CHECK=1 (debug, eager): (1) the default qkv route, its GEMV outputs saved; (2) snapshot of the prep's
    // state (layer conv history, K / V cache, conv steps), the single WMMA launch + ikf_attn_prep, GEMV route diff logged,
    // results saved; (3) the snapshot restored, the folded launch (ikf_qkv_prep), its outputs compared bitwise with (2).
    // The state after the call is the fold's (or (2)'s if the fold is not supported). False: a launch failed.
    bool qkv_check(const ikf_seg * segs, int ns, const ikf_seg * qs, int nq, const int * qb, const int * qr,
                   const ikf_attn_prep_args & pa, const Layer & l, float * lconv, void * lkc, void * lvc, bool swa, int T) {
        (void) lconv;   // the layer's history is interleaved in conv_all: the whole buffer is snapshot
        static int n_chk = 0;
        const size_t cb = (size_t) n_seq * conv_seq * sizeof(float);
        const size_t kb = (size_t) n_seq * l.cap * kv_row_bytes(l);
        const size_t sb = pa.cs ? (size_t) n_seq * n_tok * conv_seq * sizeof(float) : 0;
        const size_t qob = (size_t) T * pa.n_head * pa.hd * sizeof(float), rob = (size_t) T * pa.n_head * pa.n_rel * sizeof(float);
        size_t yb = 0;
        for (int i = 0; i < ns; ++i) yb += (size_t) T * segs[i].y_ld * sizeof(float);
        const size_t need = 2 * (cb + 2 * kb + sb) + qob + rob + yb;
        static char * buf = nullptr;
        static size_t have = 0;
        if (need > have) { buf = (char *) api.rt_malloc(need); have = buf ? need : 0; }
        if (!buf) { LLAMA_LOG_WARN("IKF_QKV_PREP_CHECK fail point 1\n"); return false; }
        char * p = buf;
        auto take = [&](size_t n) { char * r = p; p += n; return r; };
        char * c0 = take(cb), * k0 = take(kb), * v0 = take(kb), * s0 = take(sb);
        char * c1 = take(cb), * k1 = take(kb), * v1 = take(kb), * s1 = take(sb), * q1 = take(qob), * r1 = take(rob);
        char * yd = take(yb);
        float * cs_base = pa.cs ? steps_all : nullptr;
        auto cp = [&](void * d, const void * src, size_t n) { return n == 0 || api.memcpy(d, src, n, 2, st) == 0; };
        // (1) default route
        if (!cp(c0, conv_all, cb) || !cp(k0, lkc, kb) || !cp(v0, lvc, kb) || !cp(s0, cs_base, sb)) { LLAMA_LOG_WARN("IKF_QKV_PREP_CHECK fail point 2\n"); return false; }
        if (!dense(const_cast<ikf_seg *>(segs), ns, T)) { LLAMA_LOG_WARN("IKF_QKV_PREP_CHECK fail point 3\n"); return false; }
        {
            size_t o = 0;
            for (int i = 0; i < ns; ++i) { const size_t n = (size_t) T * segs[i].y_ld * sizeof(float); if (!cp(yd + o, segs[i].y, n)) { LLAMA_LOG_WARN("IKF_QKV_PREP_CHECK fail point 4\n"); return false; } o += n; }
        }
        // (2) single WMMA launch + prep (the reference of the fold)
        if (!api.gemv_wmma(qs, nq, T, st) || !api.attn_prep(&pa, T, st)) { LLAMA_LOG_WARN("IKF_QKV_PREP_CHECK fail point 5\n"); return false; }
        if (!cp(c1, conv_all, cb) || !cp(k1, lkc, kb) || !cp(v1, lvc, kb) || !cp(s1, cs_base, sb) || !cp(q1, pa.q_out, qob) ||
            !cp(r1, pa.r_out, rob)) { LLAMA_LOG_WARN("IKF_QKV_PREP_CHECK fail point 6\n"); return false; }
        api.stream_sync(st);
        const bool log = n_chk++ < 48;
        auto host = [&](const void * d, size_t n) { std::vector<char> h(n); if (n) api.memcpy(h.data(), d, n, 1, st); return h; };
        if (log) {
            std::string msg;
            size_t o = 0;
            static const char * nm[8] = { "q", "rel", "sink", "gate", "k", "v", "kd", "vd" };
            for (int i = 0; i < ns; ++i) {
                const size_t n = (size_t) T * segs[i].y_ld;
                const std::vector<char> a = host(yd + o, n * 4), b = host(segs[i].y, n * 4);
                o += n * 4;
                float mx = 0.0f, ref = 0.0f;
                for (size_t j = 0; j < n; ++j) {
                    const float x = ((const float *) a.data())[j], y = ((const float *) b.data())[j];
                    mx = std::max(mx, std::fabs(x - y)); ref = std::max(ref, std::fabs(x));
                }
                char t[96];
                snprintf(t, sizeof t, " %s %.2g/%.2g", nm[i], mx, ref);
                msg += t;
            }
            LLAMA_LOG_WARN("IKF_QKV_PREP_CHECK route T %d swa %d (maxdiff/maxabs):%s\n", T, swa ? 1 : 0, msg.c_str());
        }
        // (3) the fold on the restored state
        if (!cp(conv_all, c0, cb) || !cp(lkc, k0, kb) || !cp(lvc, v0, kb) || !cp(cs_base, s0, sb)) { LLAMA_LOG_WARN("IKF_QKV_PREP_CHECK fail point 7\n"); return false; }
        const int r = api.qkv_prep(qs, nq, qb, qr, T, &pa, st);
        if (r == 0) { LLAMA_LOG_WARN("IKF_QKV_PREP_CHECK fail point 8\n"); return false; }
        if (r < 0) {
            if (log) LLAMA_LOG_WARN("IKF_QKV_PREP_CHECK: fold not supported (T %d swa %d)\n", T, swa ? 1 : 0);
            return cp(conv_all, c1, cb) && cp(lkc, k1, kb) && cp(lvc, v1, kb) && cp(cs_base, s1, sb) && cp(pa.q_out, q1, qob) &&
                   cp(pa.r_out, r1, rob);
        }
        api.stream_sync(st);
        if (log) {
            auto ndiff = [&](const void * d_ref, const void * d_now, size_t n) {
                const std::vector<char> a = host(d_ref, n), b = host(d_now, n);
                size_t c = 0;
                for (size_t j = 0; j < n; ++j) c += a[j] != b[j];
                return c;
            };
            {
                const size_t n = qob / 4;
                const std::vector<char> a = host(q1, qob), b = host(pa.q_out, qob);
                float mx = 0.0f, rel = 0.0f;
                for (size_t j = 0; j < n; ++j) {
                    const float x = ((const float *) a.data())[j], y = ((const float *) b.data())[j];
                    mx = std::max(mx, std::fabs(x - y));
                    if (x != 0.0f) rel = std::max(rel, std::fabs(x - y) / std::fabs(x));
                }
                LLAMA_LOG_WARN("IKF_QKV_PREP_CHECK qo maxabs %.3g maxrel %.3g\n", mx, rel);
            }
            LLAMA_LOG_WARN("IKF_QKV_PREP_CHECK fold T %d swa %d: differing bytes qo %zu ro %zu conv %zu kc %zu vc %zu cs %zu\n", T,
                           swa ? 1 : 0, ndiff(q1, pa.q_out, qob), ndiff(r1, pa.r_out, rob), ndiff(c1, conv_all, cb),
                           ndiff(k1, lkc, kb), ndiff(v1, lvc, kb), sb ? ndiff(s1, cs_base, sb) : (size_t) 0);
        }
        return true;
    }

    bool dense(ikf_seg * segs, int n, int T) {
        if (T <= 16) {
            return api.gemv_multi(segs, n, T, st);
        }
        if (dchunk) {
            // IKF_VERIFY_ROUTE_OLD=1: 16-token chunks as before (A/B). Default: one multi-GEMV launch over all T
            // (16 < T <= 32): the WMMA segments read each weight once, ikf_gemv_multi chunks the rest itself.
            static const bool route_old = [] { const char * e = std::getenv("IKF_VERIFY_ROUTE_OLD"); return e && std::atoi(e) == 1; }();
            if (!route_old) return api.gemv_multi(segs, n, T, st);
            // decode path (16 < T <= cap): the same fp32-activation GEMV launches as T <= 16, 16 tokens at a time. Each chunk
            // reads rows [t0, t0+tc) of every x and writes the same rows of every y (disjoint output row ranges).
            ikf_seg cs[8];
            if (n > 8) return false;
            for (int t0 = 0; t0 < T; t0 += 16) {
                const int tc = std::min(16, T - t0);
                for (int i = 0; i < n; ++i) {
                    cs[i] = segs[i];
                    cs[i].x = segs[i].x + (size_t) t0 * segs[i].x_ld;
                    cs[i].y = segs[i].y + (size_t) t0 * segs[i].y_ld;
                }
                if (!api.gemv_multi(cs, n, tc, st)) return false;
            }
            return true;
        }
        // W14: convert each distinct input to bf16 once (segments sharing x reuse it), then one GEMM per weight
        static const bool x16_on = [] { const char * e = std::getenv("IKF_GEMM_X16"); return !e || std::atoi(e) != 0; }();
        const float * x16_src = nullptr; int x16_K = 0;
        for (int i = 0; i < n; ++i) {
            const ikf_seg & s = segs[i];
            if (s.wtype == IKF_W_BF16 && x16_on && api.cvt_bf16 && api.gemm_bf16_x16 &&
                    (size_t) T * s.K * sizeof(uint16_t) <= ws_gemm_bytes) {
                uint16_t * x16 = (uint16_t *) ws_gemm;
                if (s.x != x16_src || s.K != x16_K) {
                    if (!api.cvt_bf16(s.x, s.x_ld, T, s.K, x16, st)) return false;
                    x16_src = s.x; x16_K = s.K;
                }
                if (!api.gemm_bf16_x16(s.W, s.rows, s.K, x16, s.K, s.y, s.y_ld, T, s.accumulate, st)) return false;
                continue;
            }
            if (s.wtype == IKF_W_ML8 && w16 && (size_t) s.rows * s.K <= w16_elems && x16_on && api.cvt_bf16 &&
                    api.gemm_bf16_x16 && (size_t) T * s.K * sizeof(uint16_t) <= ws_gemm_bytes) {
                // ML8 prefill: dequantize the weight to bf16 (w16 scratch), then the bf16 GEMM
                uint16_t * x16 = (uint16_t *) ws_gemm;
                if (s.x != x16_src || s.K != x16_K) {
                    if (!api.cvt_bf16(s.x, s.x_ld, T, s.K, x16, st)) return false;
                    x16_src = s.x; x16_K = s.K;
                }
                if (!api.ml8_to_bf16(s.W, s.rows, s.K, w16, st)) return false;
                if (!api.gemm_bf16_x16(w16, s.rows, s.K, x16, s.K, s.y, s.y_ld, T, s.accumulate, st)) return false;
                continue;
            }
            if (s.wtype == IKF_W_BF16) {
                x16_src = nullptr;   // the fallback below reuses ws_gemm
                if (!api.gemm_bf16(s.W, s.rows, s.K, s.x, s.x_ld, s.y, s.y_ld, T, s.accumulate, ws_gemm,
                                   ws_gemm_bytes, st)) {
                    return false;
                }
                continue;
            }
            for (int t0 = 0; t0 < T; t0 += 16) {
                ikf_seg c = s;
                c.x = s.x + (size_t) t0 * s.x_ld;
                c.y = s.y + (size_t) t0 * s.y_ld;
                if (!api.gemv_multi(&c, 1, std::min(16, T - t0), st)) {
                    return false;
                }
            }
        }
        return true;
    }

    // Pending post conv (decode, T == 1): the ffn post conv of the previous visit is not run; it is fused into the
    // next visit's mix (ikf_post_mix) or into the head, or flushed with the plain ikf_post_conv.
    struct pend_pc {
        bool on = false;
        const float * x = nullptr; const float * w = nullptr; float * st = nullptr;
        int ch_off = 0, L = 0; const float * res = nullptr; float * out = nullptr;
        int T = 1;
        float * cs = nullptr; size_t cs_seq = 0, cs_step = 0;   // IKF_CONV_FOLD: conv steps of this site (MO), else null
    } pend;

    bool flush_pend() {
        // IKF_FOLD_COMBINE: a deferred MoE combine (pend.x) is run before any reader of pend.x
        if (api.moe_flush && !api.moe_flush()) return false;
        if (!pend.on) return true;
        pend.on = false;
        if (pend.cs) {   // steps not folded into a mix: recorded here, before the history update (pend.x is still MO)
            if (!api.conv_steps(pend.x, D, D, pend.ch_off, nconv, pend.st, conv_seq, pend.cs, pend.cs_seq, pend.cs_step, MS,
                                pend.T, st)) {
                return false;
            }
            pend.cs = nullptr;
        }
        return api.post_conv(pend.x, pend.w, pend.st, pend.ch_off, nsconv, pend.L, pend.res, pend.out, MS, conv_seq,
                             pend.T, D, st);
    }

    // fused: pending post conv (z = pend.out, last state) + mix. Clears the pending post conv.
    bool post_mix_pend(const float * const * states, int ns, const float * query, int nq, const float * msg,
                       float * const * mixed, float * pair, float * const * normed, const float * const * norms,
                       float * copy) {
        const bool ok = pend.cs
            ? api.post_mix_cs(pend.x, pend.w, pend.st, pend.ch_off, nsconv, pend.L, pend.res, pend.out, copy, states, ns,
                              query, nq, msg, mixed, normed, norms, pair, eps, MS, conv_seq, pend.T, D, pend.cs, pend.cs_seq,
                              pend.cs_step, st)
            : api.post_mix(pend.x, pend.w, pend.st, pend.ch_off, nsconv, pend.L, pend.res, pend.out, copy, states, ns, query,
                           nq, msg, mixed, normed, norms, pair, eps, MS, conv_seq, pend.T, D, st);
        pend.cs = nullptr;
        pend.on = false;
        return ok;
    }

    // ikf_ctrl_fused (mode 1) or ikf_ctrl_fused2 (mode 2); same arguments
    bool run_ctrl_fused(int nc, const float * raw, const float * msg, const float * pair, float * gt, float * out,
                        float * normed, const float * const * norm_w, const void * const * wd, const void * const * wg,
                        const void * const * wf, int wtype, const float * cp_src, float * cp_dst, int64_t cp_n, int T) {
        if (ctrl_fused_mode == 2) {
            return api.ctrl_fused2(nc, raw, msg, pair, gt, out, normed, norm_w, wd, wg, wf, wtype, cp_src, cp_dst, cp_n,
                                   eps, T, D, gate_rank, st);
        }
        return api.ctrl_fused(nc, raw, msg, pair, gt, out, normed, norm_w, wd, wg, wf, wtype, cp_src, cp_dst, cp_n, eps, T,
                              D, gate_rank, st);
    }

    // Weight type (IKF_W_BF16 / IKF_W_ML8) shared by the down / gain / forget tensors of controllers c0..c0+n-1, or -1.
    static int ctrl_wt(const loop_layer & lp, int n, int c0) {
        const ggml_type t0 = lp.ctrl_down[c0]->type;
        const int wt = t0 == GGML_TYPE_BF16 ? IKF_W_BF16 : t0 == GGML_TYPE_ML8_FP8 ? IKF_W_ML8 : -1;
        if (wt < 0) return -1;
        for (int j = c0; j < c0 + n; ++j) {
            const ggml_type tj[3] = { lp.ctrl_down[j]->type, lp.ctrl_gain[j]->type, lp.ctrl_forget[j]->type };
            for (ggml_type t : tj) {
                if (t != t0) return -1;
            }
        }
        return wt;
    }

    // Controller: gate = down(pair(raw, msg)); out = blend(raw, msg, tanh(gain), tanh(forget)); normed = rmsnorm(out).
    // pair_ready: PAIR already holds the pair rows (ikf_mix_pair / ikf_post_mix with pair output).
    bool control(const float * raw, const float * msg, const loop_layer & lp, int c, const float * norm_w,
                 float * normed, int T, bool pair_ready) {
        const int cwt = ctrl_fused_on && T <= IKF_MS_T ? ctrl_wt(lp, 1, c) : -1;
        if (cwt >= 0) {
            // IKF_CTRL_FUSED=1: down, gain/forget, blend and norm in one launch (ikf_ctrl_fused, one controller)
            if (!pair_ready && !api.ctrl_pair(raw, msg, PAIR, T, D, st)) return false;
            const float * nw[1] = { norm_w };
            const void * const wd[1] = { lp.ctrl_down[c]->data };
            const void * const wg[1] = { lp.ctrl_gain[c]->data };
            const void * const wf[1] = { lp.ctrl_forget[c]->data };
            if (run_ctrl_fused(1, raw, msg, PAIR, GT, C, normed, nw, wd, wg, wf, cwt, nullptr, nullptr, 0, T)) {
                return true;
            }
            // declined (no co-resident grid, launch refused): the GEMV path below
        }
        if (!pair_ready && !api.ctrl_pair(raw, msg, PAIR, T, D, st)) {
            return false;
        }
        ikf_seg s1 = seg(wt(lp.ctrl_down[c]), gate_rank, 2 * D, PAIR, 2 * D, GT, gate_rank);
        if (!dense(&s1, 1, T)) {
            return false;
        }
        ikf_seg s2[2] = { seg(wt(lp.ctrl_gain[c]), D, gate_rank, GT, gate_rank, GA, D),
                          seg(wt(lp.ctrl_forget[c]), D, gate_rank, GT, gate_rank, GF, D) };
        if (!dense(s2, 2, T)) {
            return false;
        }
        return api.ctrl_blend(raw, msg, GA, GF, nullptr, norm_w, normed, eps, T, D, st);
    }

    // Attention controllers of a loop pass (q, k, v) on stacked batches: raw3 and msg3 are [3][T][D] (controller j at
    // j*T*D), normed3 receives [3][T][D]. Same math as three control() calls. pair and blend are row-wise, so they run
    // once over 3T rows when 3T fits one launch (3T <= IKF_MAX_CHUNK), else once per controller. The down and
    // gain/forget GEMVs take one segment per controller. shared_norm: all three blends use norm_w[0] (SWA attn_norm);
    // otherwise norm_w[j] (full layers: q/k/v input norms), one stacked blend (ikf_ctrl_blend3).
    bool control_qkv(const float * raw3, const float * msg3, const loop_layer & lp, const float * const * norm_w,
                     bool shared_norm, float * normed3, int T, bool pair_ready) {
        const int qwt = ctrl_fused_on && T <= IKF_MS_T ? ctrl_wt(lp, 3, 0) : -1;
        if (qwt >= 0) {
            // IKF_CTRL_FUSED=1: the three controllers in one launch (ikf_ctrl_fused, nc = 3; strides match this layout)
            if (!pair_ready && !api.ctrl_pair(raw3, msg3, PAIR, 3 * T, D, st)) return false;
            const float * nw[3] = { norm_w[0], shared_norm ? norm_w[0] : norm_w[1], shared_norm ? norm_w[0] : norm_w[2] };
            const void * const wd[3] = { lp.ctrl_down[0]->data, lp.ctrl_down[1]->data, lp.ctrl_down[2]->data };
            const void * const wg[3] = { lp.ctrl_gain[0]->data, lp.ctrl_gain[1]->data, lp.ctrl_gain[2]->data };
            const void * const wf[3] = { lp.ctrl_forget[0]->data, lp.ctrl_forget[1]->data, lp.ctrl_forget[2]->data };
            // the block push (cp_src -> cp_dst, set by the visit) runs in this launch; cp_done tells the visit
            const float * src = cp_dst ? cp_src : nullptr;
            float * dst = cp_dst;
            if (run_ctrl_fused(3, raw3, msg3, PAIR, GT, C, normed3, nw, wd, wg, wf, qwt, src, dst, cp_n, T)) {
                cp_done = dst != nullptr;
                return true;
            }
            // declined: the GEMV path below; the visit copies the block push
        }
        const size_t TD = (size_t) T * D;
        const size_t TR = (size_t) T * gate_rank;
        const bool stacked = 3 * T <= IKF_MAX_CHUNK;
        if (!pair_ready) {
            if (stacked) {
                if (!api.ctrl_pair(raw3, msg3, PAIR, 3 * T, D, st)) return false;
            } else {
                for (int j = 0; j < 3; ++j) {
                    if (!api.ctrl_pair(raw3 + j * TD, msg3 + j * TD, PAIR + 2 * j * TD, T, D, st)) return false;
                }
            }
        }
        ikf_seg s1[3];
        for (int j = 0; j < 3; ++j) {
            s1[j] = seg(wt(lp.ctrl_down[j]), gate_rank, 2 * D, PAIR + 2 * j * TD, 2 * D, GT + j * TR, gate_rank);
        }
        if (!dense(s1, 3, T)) return false;
        ikf_seg s2[6];
        for (int j = 0; j < 3; ++j) {
            s2[2 * j]     = seg(wt(lp.ctrl_gain[j]),   D, gate_rank, GT + j * TR, gate_rank, GA + j * TD, D);
            s2[2 * j + 1] = seg(wt(lp.ctrl_forget[j]), D, gate_rank, GT + j * TR, gate_rank, GF + j * TD, D);
        }
        if (!dense(s2, 6, T)) return false;
        if (stacked && shared_norm) {
            // out = nullptr: the blended state C has no reader on this path (blend kernels skip a null out)
            return api.ctrl_blend(raw3, msg3, GA, GF, nullptr, norm_w[0], normed3, eps, 3 * T, D, st);
        }
        if (stacked) {
            return api.ctrl_blend3(raw3, msg3, GA, GF, nullptr, norm_w, normed3, eps, T, D, st);
        }
        for (int j = 0; j < 3; ++j) {
            if (!api.ctrl_blend(raw3 + j * TD, msg3 + j * TD, GA + j * TD, GF + j * TD, nullptr, norm_w[j],
                                normed3 + j * TD, eps, T, D, st)) {
                return false;
            }
        }
        return true;
    }

    // One layer visit. X: input stream, Z: output stream (!= X). msg: pass>0 messages [4][T][D] or null.
    // T == 1: the ffn post conv is deferred (pend) and returned as Z unwritten; the next consumer runs it.
    float * layer(int slot, int ip, float * X, float * Z, int T, const float * msg, const loop_layer * lp, int tap = -1) {
        const Layer & l = L[slot];
        const bool swa = l.swa;
        const int nq = swa ? 1 : 3;
        const int nh = l.n_head, nkv = l.n_head_kv, hd = l.hd, nr = l.n_rel, nk = l.nk;
        const bool push = ip % block == 0;
        // fused post conv + mix (ikf_post_mix, deferred ffn post conv) for every decode-size batch; IKF_FUSE_T=<t>
        // limits it to T <= t (1 = the old T = 1 only behaviour)
        static const int fuse_t = [] { const char * e = std::getenv("IKF_FUSE_T"); return e ? std::atoi(e) : (ikf_t32_first() ? 32 : 16); }();
        // IKF_FUSE=1: launch-count fusions (prelude block push folded into the first norm); unset = unchanged
        static const bool fuse_cp = [] { const char * e = std::getenv("IKF_FUSE"); return e && std::atoi(e) == 1; }();
        const bool f1 = T <= std::min(fuse_t, ikf_t_fast());
        // per-sequence state: decode-size batches index it on device through MS, larger ones are one host sequence
        const bool use_ms = T <= ikf_t_fast();
        const int32_t * ms = use_ms ? MS : nullptr;
        const size_t so = use_ms ? 0 : (size_t) cur_seq;
        float * const lconv = l.conv + so * conv_seq;
        const size_t kvo = so * (size_t) l.cap * kv_row_bytes(l);
        void * const lkc = (char *) l.kc + kvo;
        void * const lvc = (char *) l.vc + kvo;

        if (pend.on && pend.out != X && !flush_pend()) IKF_FAIL_NULL;

        // SWA layers share one normed input, except on loop passes where the q/k/v controllers make them differ
        const bool shared_in = swa && !msg;
        float * in[3] = { N0, shared_in ? N0 : N1, shared_in ? N0 : N2 };
        bool pushed = false;   // block push already stored by a fused mix
        // the block push copies this visit's input: fused into the mix when the input is pending (decode)
        float * push_dst = (push && nb < IKF_MAX_STATES - 1) ? BS[nb] : nullptr;
        if (l.attn_res_query) {
            const float * states[IKF_MAX_STATES];
            int ns = 0;
            for (int i = 0; i < nb; ++i) states[ns++] = BS[i];
            states[ns++] = X;
            const float * q_query = (const float *) l.attn_res_query->data;
            const bool fuse = f1 && pend.on;
            if (!msg) {
                float * normed[3] = { N0, N1, N2 };
                const float * norms[3] = { swa ? (const float *) l.attn_norm->data : nullptr, nullptr, nullptr };
                if (!swa) {
                    norms[0] = (const float *) l.attn_q_inp_norm->data;
                    norms[1] = (const float *) l.attn_k_inp_norm->data;
                    norms[2] = (const float *) l.attn_v_inp_norm->data;
                }
                if (fuse) {
                    pushed = push && push_dst;
                    if (!post_mix_pend(states, ns, q_query, nq, nullptr, nullptr, nullptr, normed, norms,
                                       push ? push_dst : nullptr)) IKF_FAIL_NULL;
                } else {
                    if (!flush_pend()) IKF_FAIL_NULL;
                    if (!api.mix_rms(states, ns, q_query, nq, nullptr, normed, norms, eps, T, D, st)) {
                        IKF_FAIL_NULL;
                    }
                }
            } else {
                // raw mixes of q, k, v stacked as [3][T][D] (M0 is the base) and the pair rows of the controllers
                float * mixed[3] = { M0, M1, M2 };
                const float * qq = swa ? l.qq : q_query;
                const float * norms[3] = {
                    swa ? (const float *) l.attn_norm->data : (const float *) l.attn_q_inp_norm->data,
                    swa ? (const float *) l.attn_norm->data : (const float *) l.attn_k_inp_norm->data,
                    swa ? (const float *) l.attn_norm->data : (const float *) l.attn_v_inp_norm->data,
                };
                if (fuse) {
                    pushed = push && push_dst;
                    if (!post_mix_pend(states, ns, qq, 3, msg, mixed, PAIR, nullptr, nullptr,
                                       push ? push_dst : nullptr)) IKF_FAIL_NULL;
                } else {
                    if (!flush_pend()) IKF_FAIL_NULL;
                    if (!api.mix_pair(states, ns, qq, 3, msg, mixed, PAIR, T, D, st)) IKF_FAIL_NULL;
                }
                // block push of this visit's input (X is unchanged until the visit output): folded into the fused
                // controller launch when IKF_CTRL_FUSED is on, else copied after it (same order as the push below)
                const bool cp_fold = push && !pushed && nb < IKF_MAX_STATES - 1 && ctrl_fused_on;
                if (cp_fold) { cp_src = X; cp_dst = BS[nb]; cp_n = (int64_t) T * D; }
                if (!control_qkv(M0, msg, *lp, norms, swa, N0, T, true)) {
                    IKF_FAIL_NULL;
                }
                if (cp_dst && !cp_done && api.memcpy(cp_dst, cp_src, (size_t) cp_n * sizeof(float), 2, st) != 0) {
                    IKF_FAIL_NULL;
                }
                cp_dst = nullptr;
                cp_src = nullptr;
                cp_done = false;
                if (cp_fold) pushed = true;
            }
        } else {
            // prelude layer 0: no attention-residual mix, plain RMSNorm of the stream
            if (!flush_pend()) IKF_FAIL_NULL;
            const float * nw0 = (const float *) (swa ? l.attn_norm : l.attn_q_inp_norm)->data;
            if (fuse_cp && push_dst && api.rmsnorm_cp) {
                // IKF_FUSE: the block push of this visit (a copy of X) is written by the first norm launch
                if (!api.rmsnorm_cp(X, nw0, N0, T, D, eps, push_dst, st)) IKF_FAIL_NULL;
                pushed = true;
            } else if (!api.rmsnorm(X, nw0, N0, T, D, eps, st)) {
                IKF_FAIL_NULL;
            }
            if (!swa) {
                if (!api.rmsnorm(X, (const float *) l.attn_k_inp_norm->data, N1, T, D, eps, st)) IKF_FAIL_NULL;
                if (!api.rmsnorm(X, (const float *) l.attn_v_inp_norm->data, N2, T, D, eps, st)) IKF_FAIL_NULL;
            }
        }

        // layer-input tap: the stream entering this visit. Materialized here on every path (the fused mix above writes
        // the pending post conv into X), so the copy is ordered after it on the stream.
        if (tap >= 0 && api.memcpy(tap_buf(tap), X, (size_t) T * D * sizeof(float), 2, st) != 0) IKF_FAIL_NULL;

        ikf_seg segs[8];
        int ns = 0;
        segs[ns++] = seg(l.wq, nh * hd, D, in[0], D, Qr, nh * hd);
        segs[ns++] = seg(l.attn_rel, nr * nh, D, in[0], D, Rr, nr * nh);
        segs[ns++] = seg(l.attn_sink_proj, nh, D, in[0], D, SK, nh);
        segs[ns++] = seg(l.wqkv_gate, nh * hd, D, in[0], D, G, nh * hd);
        segs[ns++] = seg(l.wk, nkv * hd, D, in[1], D, Kr, nkv * hd);
        segs[ns++] = seg(l.wv, nkv * hd, D, in[2], D, Vr, nkv * hd);
        if (!swa) {
            segs[ns++] = seg(l.attn_k_conv_proj, nconv * nkv, D, in[1], D, KD, nconv * nkv);
            segs[ns++] = seg(l.attn_v_conv_proj, nconv * nkv, D, in[2], D, VD, nconv * nkv);
        }
        const bool fold_kv = rec_steps && conv_kv;   // IKF_CSFOLD: the prep below writes the K / V steps
        ikf_attn_prep_args pa {};
        pa.q = Qr; pa.k = Kr; pa.v = Vr; pa.r = Rr;
        pa.kdyn = swa ? nullptr : KD; pa.vdyn = swa ? nullptr : VD;
        pa.k_conv_w = (const float *) l.attn_k_conv->data; pa.v_conv_w = (const float *) l.attn_v_conv->data;
        pa.q_clip_w = (const float *) l.attn_q_clip->data; pa.rel_clip_w = (const float *) l.attn_rel_clip->data;
        pa.conv_state = lconv;
        pa.k_cache = lkc; pa.v_cache = lvc; pa.cap = l.cap; pa.is_swa = swa ? 1 : 0;
        pa.ms = ms; pa.conv_seq = conv_seq;
        pa.cs = fold_kv ? steps_all + (size_t) slot * conv_elems : nullptr;
        pa.cs_seq = (size_t) n_tok * conv_seq; pa.cs_step = conv_seq;
        pa.kv_fmt = kv_fmt; pa.k_lut = l.lutk; pa.v_lut = l.lutv; pa.kv_tmp = kvtmp;
        pa.pos = POS;
        pa.q_out = Qo; pa.r_out = Ro;
        pa.n_head = nh; pa.n_head_kv = nkv; pa.hd = hd; pa.n_rel = nr; pa.L = nconv;
        pa.qk_clip = qk_clip; pa.rel_clip = rel_clip; pa.eps_rms = eps; pa.log_scale_alpha = log_alpha;
        pa.log_scale_floor = log_floor;
        // IKF_KV_ROT=1: rotate K (and Q) per head before the ml8_4 quantizer; the LUTs must be fit on rotated K
        static const int kv_rot = [] { const char * e = std::getenv("IKF_KV_ROT"); return e ? std::atoi(e) : 0; }();
        pa.kv_rot = (kv_fmt == IKF_KV_ML8_4) ? kv_rot : 0;
        pa.kv_sc = kv_sc;
        // IKF_ATT_PREPFOLD: ikf_attn runs the prep (folded into its seg kernel, or as its own launch)
        static const bool pf_env = [] { const char * e = std::getenv("IKF_ATT_PREPFOLD"); return e && std::atoi(e) != 0; }();

        // IKF_QKV_PREP=1: the qkv segments in ONE WMMA launch, ordered [KD, VD, rel, k, v, q, sink, gate] (the prep inputs
        // first), with the attention prep folded in (ikf_qkv_prep: the block completing a head runs its prep). The small
        // segments (rel, sink, KD, VD) move from the scalar launch to the WMMA kernel (reordered sums, ~1e-6).
        // IKF_QKV_ALLWMMA=1: the same single launch without the fold, then the prep as usual (numerics reference of the
        // fold). IKF_QKV_PREP_CHECK=1 (debug, eager: IKF_GRAPH_MULTI=0): default route, ALLWMMA + prep, then the fold on the
        // restored state; logs the route diff of the GEMV outputs and the bitwise diff of the fold's outputs.
        static const int qkv_mode = [] {
            const char * c = std::getenv("IKF_QKV_PREP_CHECK"), * p = std::getenv("IKF_QKV_PREP"), * w = std::getenv("IKF_QKV_ALLWMMA");
            return (c && std::atoi(c) == 1) ? 3 : (p && std::atoi(p) == 1) ? 2 : (w && std::atoi(w) == 1) ? 1 : 0;
        }();
        static const bool route_old_q = [] { const char * e = std::getenv("IKF_VERIFY_ROUTE_OLD"); return e && std::atoi(e) == 1; }();
        bool qkv_done = false;
        if (qkv_mode > 0 && T > 16 && T <= 32 && dchunk && !route_old_q && use_ms && !(rec_steps && !fold_kv) && !pf_env &&
                api.gemv_wmma && api.qkv_prep && slot != dump_slot()) {
            ikf_seg qs[8];
            int qb[8], qr[8], nq = 0;
            auto add = [&](const ikf_seg & g, int b, int r) { qs[nq] = g; qb[nq] = b; qr[nq] = r; nq++; };
            if (!swa) { add(segs[6], nh, nconv); add(segs[7], nh, nconv); }
            add(segs[1], 0, nr);  add(segs[4], nh, hd);  add(segs[5], nh, hd);
            add(segs[0], 0, hd);  add(segs[2], 0, 0);    add(segs[3], 0, 0);
            if (qkv_mode == 1) {
                if (!api.gemv_wmma(qs, nq, T, st)) IKF_FAIL_NULL;
                if (!api.attn_prep(&pa, T, st)) IKF_FAIL_NULL;
                qkv_done = true;
            } else if (qkv_mode == 2) {
                const int r = api.qkv_prep(qs, nq, qb, qr, T, &pa, st);
                if (r == 0) IKF_FAIL_NULL;
                qkv_done = r > 0;
                static bool said = false;
                if (!said) { said = true; LLAMA_LOG_INFO("%s: IKF_QKV_PREP %s (T %d)\n", __func__, qkv_done ? "active" : "not supported", T); }
            } else {
                qkv_done = qkv_check(segs, ns, qs, nq, qb, qr, pa, l, lconv, lkc, lvc, swa, T);
                if (!qkv_done) IKF_FAIL_NULL;
            }
        }
        if (!qkv_done) {
            if (!dense(segs, ns, T)) IKF_FAIL_NULL;
            if (rec_steps && !fold_kv) {
                if (conv2_on) {
                    if (!rec_conv2(slot, Kr, Vr, nkv * hd, lconv, T)) IKF_FAIL_NULL;
                } else if (!rec_conv(slot, Kr, nkv * hd, nkv * hd, 0, lconv, T) ||
                           !rec_conv(slot, Vr, nkv * hd, nkv * hd, nkv * hd, lconv, T)) {
                    IKF_FAIL_NULL;
                }
            }
            if (!pf_env && !api.attn_prep(&pa, T, st)) IKF_FAIL_NULL;
        }
        kv_dump(slot, T, nkv * hd);
        if (slot == dump_slot()) { dump("N0", 0, slot, N0, T); dump("N1", 0, slot, N1, T); dump("N2", 0, slot, N2, T); dump("Qo", 0, 0, Qo, T, nh * hd); dump("Ro", 0, 0, Ro, T, nh * nr); dump("SK", 0, 0, SK, T, nh); if (kv_fmt == IKF_KV_BF16) { dump_bf16("Kc", slot, (const uint16_t *) l.kc, T, nkv * hd); dump_bf16("Vc", slot, (const uint16_t *) l.vc, T, nkv * hd); } }

        ikf_attn_args aa {};
        aa.q = Qo; aa.r = Ro; aa.sink = SK; aa.gate = G;
        aa.rel_bias = (const float *) l.attn_rel_bias->data;
        aa.k_cache = lkc; aa.v_cache = lvc; aa.cap = l.cap; aa.is_swa = swa ? 1 : 0;
        aa.ms = ms; aa.multi = (use_ms && (cur_multi || T > 16)) ? 1 : 0;   // T > 16: per-token decode kernels (no WMMA verify kernel past 16)
        aa.seg_all = (use_ms && cur_segall) ? 1 : 0;
        aa.prep = pf_env ? (const void *) &pa : nullptr;
        aa.kv_fmt = kv_fmt; aa.k_lut = l.lutk; aa.v_lut = l.lutv; aa.kv_sc = kv_sc;
        aa.window = swa ? n_swa : n_ctx;
        aa.extent = swa ? n_swa : n_extent_full;
        aa.pos = POS; aa.out = ATT;
        aa.n_head = nh; aa.n_head_kv = nkv; aa.hd = hd; aa.n_rel = nr;
        aa.scale = 1.0f / std::sqrt((float) hd);
        aa.ws = ws_att; aa.ws_bytes = ws_att_bytes;
        if (!api.attn(&aa, T, l.cap, st)) IKF_FAIL_NULL;

        ikf_seg wo = seg(l.wo, D, nh * hd, ATT, nh * hd, WO, D);
        if (slot == dump_slot()) dump("ATT", 0, 0, ATT, T, nh * hd);

        // block push: the first layer of a block stores its input and drops the residual
        if (push) {
            if (nb >= IKF_MAX_STATES - 1) {
                LLAMA_LOG_ERROR("%s: too many attention-residual blocks for the fast path\n", __func__);
                IKF_FAIL_NULL;
            }
            if (!pushed && api.memcpy(BS[nb], X, (size_t) T * D * sizeof(float), 2, st) != 0) IKF_FAIL_NULL;
            nb++;
        }

        // attention post conv (+residual) and the FFN input mix, optionally controlled by the FFN message
        const float * fstates[IKF_MAX_STATES];
        int nst = 0;
        for (int i = 0; i < nb; ++i) fstates[nst++] = BS[i];
        fstates[nst++] = Y;
        const float * fq = (const float *) l.ffn_res_query->data;
        const float * fmsg = msg ? msg + (size_t) 3 * T * D : nullptr;
        // IKF_CONV_FOLD: the WO steps are written by the post mix below (f1 only); the other paths record them here
        const bool fold_wo = rec_steps && conv_fold && f1;
        float * const wo_cs = fold_wo ? steps_all + (size_t) slot * conv_elems : nullptr;
        // IKF_WO_PMA: the WO GEMV runs inside the post conv + mix below (no WO dense launch). -1: not supported for this
        // shape (nothing launched), the dense WO and the plain post mix run as before.
        bool wo_done = false;
        // IKF_WO_PMA_CHECK=1 (debug): run the WO_PMA path into scratch copies (conv state snapshot / restore), then the
        // plain path as usual, and log the max abs difference of Y, the mix outputs and the conv history.
        static const bool pma_check = [] { const char * e = std::getenv("IKF_WO_PMA_CHECK"); return e && std::atoi(e) == 1; }();
        bool pma_cmp = false;
        const size_t conv_bytes = (size_t) n_seq * conv_seq * sizeof(float);
        static float *pc_cs0 = nullptr, *pc_csp = nullptr, *pc_y = nullptr, *pc_a = nullptr, *pc_b = nullptr;
        const bool pma_chk_t = pma_check && T >= 4 && T <= 32;   // the WO_PMA route needs T >= 4 (eager with IKF_GRAPH_MULTI=0)
        if (pma_chk_t && wo_pma && !pc_cs0) {
            pc_cs0 = (float *) api.rt_malloc(conv_bytes);
            pc_csp = (float *) api.rt_malloc(conv_bytes);
            pc_y = (float *) api.rt_malloc((size_t) 32 * D * sizeof(float));
            pc_a = (float *) api.rt_malloc((size_t) 32 * D * sizeof(float));
            pc_b = (float *) api.rt_malloc((size_t) 3 * 32 * 2 * D * sizeof(float));
        }
        if (wo_pma && f1 && slot != dump_slot() && (!rec_steps || fold_wo)) {
            if (pma_chk_t) api.memcpy(pc_cs0, conv_all, conv_bytes, 2, st);
            int fr;
            if (!msg) {
                float * normed[1] = { NF };
                const float * nw[1] = { (const float *) l.ffn_norm->data };
                fr = api.wo_post_mix(&wo, 1, WO, (const float *) l.attn_post_conv->data, lconv, 2 * nk, nsconv, nconv,
                                     push ? nullptr : X, Y, nullptr, fstates, nst, fq, 1, nullptr, nullptr, normed, nw,
                                     nullptr, eps, ms, conv_seq, T, D, wo_cs, (size_t) n_tok * conv_seq, conv_seq, st);
            } else {
                float * mixed[1] = { MF };
                fr = api.wo_post_mix(&wo, 1, WO, (const float *) l.attn_post_conv->data, lconv, 2 * nk, nsconv, nconv,
                                     push ? nullptr : X, Y, nullptr, fstates, nst, fq, 1, fmsg, mixed, nullptr, nullptr,
                                     PAIR, eps, ms, conv_seq, T, D, wo_cs, (size_t) n_tok * conv_seq, conv_seq, st);
            }
            if (fr == 0) IKF_FAIL_NULL;
            wo_done = fr > 0;
            if (pma_chk_t && wo_done) {
                api.memcpy(pc_y, Y, (size_t) T * D * sizeof(float), 2, st);
                if (!msg) api.memcpy(pc_a, NF, (size_t) T * D * sizeof(float), 2, st);
                else { api.memcpy(pc_a, MF, (size_t) T * D * sizeof(float), 2, st);
                       api.memcpy(pc_b, PAIR, (size_t) T * 2 * D * sizeof(float), 2, st); }
                api.memcpy(pc_csp, conv_all, conv_bytes, 2, st);
                api.memcpy(conv_all, pc_cs0, conv_bytes, 2, st);   // restore: the plain path runs on the same state
                wo_done = false;
                pma_cmp = true;
            }
        }
        if (!wo_done) {
            if (!dense(&wo, 1, T)) IKF_FAIL_NULL;
            if (slot == dump_slot()) dump("WO", 0, 0, WO, T);
        }
        if (rec_steps && !fold_wo && !rec_conv(slot, WO, D, D, 2 * nk, lconv, T)) IKF_FAIL_NULL;
        if (f1) {
            // post conv of the attention output (WO -> Y) fused with the FFN mix
            if (!msg) {
                float * normed[1] = { NF };
                const float * nw[1] = { (const float *) l.ffn_norm->data };
                const bool ok = wo_done ? true : wo_cs
                    ? api.post_mix_cs(WO, (const float *) l.attn_post_conv->data, lconv, 2 * nk, nsconv, nconv,
                                      push ? nullptr : X, Y, nullptr, fstates, nst, fq, 1, nullptr, nullptr, normed, nw,
                                      nullptr, eps, ms, conv_seq, T, D, wo_cs, (size_t) n_tok * conv_seq, conv_seq, st)
                    : api.post_mix(WO, (const float *) l.attn_post_conv->data, lconv, 2 * nk, nsconv, nconv,
                                   push ? nullptr : X, Y, nullptr, fstates, nst, fq, 1, nullptr, nullptr, normed, nw,
                                   nullptr, eps, ms, conv_seq, T, D, st);
                if (!ok) {
                    IKF_FAIL_NULL;
                }
            } else {
                float * mixed[1] = { MF };
                const bool ok = wo_done ? true : wo_cs
                    ? api.post_mix_cs(WO, (const float *) l.attn_post_conv->data, lconv, 2 * nk, nsconv, nconv,
                                      push ? nullptr : X, Y, nullptr, fstates, nst, fq, 1, fmsg, mixed, nullptr, nullptr,
                                      PAIR, eps, ms, conv_seq, T, D, wo_cs, (size_t) n_tok * conv_seq, conv_seq, st)
                    : api.post_mix(WO, (const float *) l.attn_post_conv->data, lconv, 2 * nk, nsconv, nconv,
                                   push ? nullptr : X, Y, nullptr, fstates, nst, fq, 1, fmsg, mixed, nullptr, nullptr,
                                   PAIR, eps, ms, conv_seq, T, D, st);
                if (!ok) {
                    IKF_FAIL_NULL;
                }
                if (!control(MF, fmsg, *lp, 3, (const float *) l.ffn_norm->data, NF, T, true)) IKF_FAIL_NULL;
            }
        } else {
            if (!api.post_conv(WO, (const float *) l.attn_post_conv->data, lconv, 2 * nk, nsconv, nconv,
                               push ? nullptr : X, Y, ms, conv_seq, T, D, st)) {
                IKF_FAIL_NULL;
            }
            if (!msg) {
                float * normed[1] = { NF };
                const float * nw[1] = { (const float *) l.ffn_norm->data };
                if (!api.mix_rms(fstates, nst, fq, 1, nullptr, normed, nw, eps, T, D, st)) IKF_FAIL_NULL;
            } else {
                float * mixed[1] = { MF };
                if (!api.mix_pair(fstates, nst, fq, 1, fmsg, mixed, PAIR, T, D, st)) IKF_FAIL_NULL;
                if (!control(MF, fmsg, *lp, 3, (const float *) l.ffn_norm->data, NF, T, true)) IKF_FAIL_NULL;
            }
        }

        if (pma_cmp) {
            static int n_cmp = 0;
            api.stream_sync(st);
            auto maxdiff = [&](const float * dev_a, const float * dev_b, size_t n) {
                std::vector<float> ha(n), hb(n);
                api.memcpy(ha.data(), dev_a, n * sizeof(float), 1, st);
                api.memcpy(hb.data(), dev_b, n * sizeof(float), 1, st);
                float mx = 0.0f; size_t at = 0;
                for (size_t i = 0; i < n; ++i) { const float d = std::fabs(ha[i] - hb[i]); if (d > mx) { mx = d; at = i; } }
                return std::make_pair(mx, at);
            };
            const auto dy = maxdiff(pc_y, Y, (size_t) T * D);
            const auto da = maxdiff(pc_a, msg ? MF : NF, (size_t) T * D);
            const auto db = msg ? maxdiff(pc_b, PAIR, (size_t) T * 2 * D) : std::make_pair(0.0f, (size_t) 0);
            const auto dc = maxdiff(pc_csp, conv_all, (size_t) n_seq * conv_seq);
            if (n_cmp++ < 24)
                LLAMA_LOG_WARN("IKF_WO_PMA_CHECK slot %d T %d msg %d: Y %.3g@%zu | %s %.3g@%zu | PAIR %.3g@%zu | conv %.3g@%zu\n",
                               slot, T, msg ? 1 : 0, dy.first, dy.second, msg ? "MF" : "NF", da.first, da.second,
                               db.first, db.second, dc.first, dc.second);
        }
        const int k = l.k, F = l.F;
        if (slot == dump_slot()) { dump("Y", 0, 0, Y, T); dump("NF", 0, 0, NF, T); }
        // decode path with 16 < T <= cap: the T <= 16 router (per-expert-wave kernel) in 16-token chunks; every chunk
        // writes its own rows of RL / RIDS / W / GUP_PTR / DNP_PTR (row stride n_expert or k). IKF_ROUTER_T32=1: one chunk.
        const int rchunk = (dchunk && !router_t32) ? 16 : T;
        for (int t0 = 0; t0 < T; t0 += rchunk) {
            const int tc = std::min(rchunk, T - t0);
            if (!api.router(NF + (size_t) t0 * D, (const float *) l.gate_inp.t->data, RL + (size_t) t0 * n_expert,
                            l.exp_bias ? (const float *) l.exp_bias->data : nullptr,
                            n_expert, k, w_scale, RIDS + (size_t) t0 * k, W + (size_t) t0 * k, (const uint8_t *) l.gu->data,
                            (int64_t) l.gu->nb[2], (const uint8_t *) l.dn->data, (int64_t) l.dn->nb[2],
                            GUP_PTR + (size_t) t0 * k, DNP_PTR + (size_t) t0 * k, tc, D, st)) {
                IKF_FAIL_NULL;
            }
        }
        // IKF_ROUTE_DUMP (eager dumped batch, see run_chunk): this visit's top-8 per row, read back before the MoE
        if (rd_on) {
            static bool rd_warned = false;
            if (k != 8) {
                if (!rd_warned) LLAMA_LOG_WARN("%s: IKF_ROUTE_DUMP needs top-8 routing (k=%d): not dumped\n", __func__, k);
                rd_warned = true;
            } else {
                const size_t na = (size_t) T * k;
                std::vector<int32_t> ids(na);
                if (api.memcpy(ids.data(), RIDS, na * sizeof(int32_t), 1, st) != 0) IKF_FAIL_NULL;
                if (api.stream_sync(st) != 0) IKF_FAIL_NULL;
                const int32_t hdr[3] = { g_rd_step, rd_visit, T };
                route_dump_i32(hdr, 3);
                route_dump_i32(ids.data(), na);
            }
        }
        rd_visit++;
        if ((lk.on || pf_on) && !visit_hook(NF, T, k)) IKF_FAIL_NULL;
        // IKF_ROUTE_STATS=1 (debug, needs eager batches: IKF_GRAPH_MULTI=0): distinct experts per visit for 2..16 tokens
        static const bool route_stats = std::getenv("IKF_ROUTE_STATS") != nullptr;
        if (route_stats && T > 1 && T <= 16) {
            static long n_vis = 0, n_pairs = 0, n_dist = 0;
            static std::vector<int> pass_sets;
            std::vector<int32_t> ids((size_t) T * k);
            api.memcpy(ids.data(), RIDS, ids.size() * sizeof(int32_t), 1, st);
            api.stream_sync(st);
            std::vector<char> seen(n_expert, 0);
            int d = 0;
            for (int32_t e : ids) if (e >= 0 && e < n_expert && !seen[e]) { seen[e] = 1; ++d; }
            n_vis++; n_pairs += (long) ids.size(); n_dist += d;
            if (n_vis % 4800 == 0) {
                fprintf(stderr, "IKF_ROUTE_STATS T=%d: %ld visits, %.2f pairs/visit, %.2f distinct experts/visit\n", T, n_vis,
                               (double) n_pairs / n_vis, (double) n_dist / n_vis);
            }
        }
        // IKF_PREFETCH: join this visit's prefetch (forked after the previous visit's MoE) before its MoE
        if (pf_pending && !pf_join()) IKF_FAIL_NULL;
        // IKF_PREFETCH_ORACLE: this visit's actual routed experts prefetched on the main stream (measurement)
        if (oracle_on && !oracle_prefetch(slot, T, k)) IKF_FAIL_NULL;
        // small multi-token batches (spec verify): the per-(token,slot) matvec re-reads every expert per pair; from
        // T >= IKF_MOE_GROUPED_T (default 0 = off: fails at T=16, ~1% gain at T=8, 2026-11-23) use the expert-grouped radiance kernels, which read each routed expert once
        static const int moe_grouped_t = [] { const char * e = std::getenv("IKF_MOE_GROUPED_T"); return e ? std::atoi(e) : 0; }();
        // IKF_MOE_GRP=<t>: T in [t, 16] runs the expert-grouped GEMV (ikf_moe_grouped: each distinct expert of the batch
        // read once for all its tokens, fp32 activations as the per-pair kernels; multi-sequence decode)
        static const int moe_grp_t = [] { const char * e = std::getenv("IKF_MOE_GRP"); return e ? std::atoi(e) : 0; }();
        // IKF_MOE_WMMA_T=<t> (default 6; 0 = off): T in [t, 16] runs the expert-grouped WMMA MoE (ikf_moe_wmma)
        static const int moe_wmma_t = [] { const char * e = std::getenv("IKF_MOE_WMMA_T"); return e ? std::atoi(e) : 6; }();
        // IKF_MOE_DEDUP=1 (default off): T in [2, 16] runs the expert-dedup MoE (ikf_moe_dedup), ahead of the others
        static const bool moe_dedup_on = [] { const char * e = std::getenv("IKF_MOE_DEDUP"); return e && std::atoi(e) == 1; }();
        // IKF_VERIFY_ROUTE_OLD=1: 16 < T <= cap MoE in 16-token chunks as before (A/B)
        static const bool route_old = [] { const char * e = std::getenv("IKF_VERIFY_ROUTE_OLD"); return e && std::atoi(e) == 1; }();
        // IKF_FOLD_COMBINE=1: the combine of a single WMMA MoE whose output is the deferred ffn post conv (pend.x = MO)
        // is left to the post mix that consumes it (rfp_moe_take_fold). Not with recorded steps (they read MO here), dumps.
        static const bool fold_comb = [] { const char * e = std::getenv("IKF_FOLD_COMBINE"); return e && std::atoi(e) == 1; }();
        const bool defer_mo = fold_comb && f1 && api.moe_defer && api.moe_flush && (!rec_steps || conv_fold) && slot != dump_slot();
        if (dchunk && !route_old && api.moe_wmma && moe_wmma_t > 0 && T >= moe_wmma_t && T * k <= 256) {
            // decode path with 16 < T <= cap: one expert-grouped WMMA MoE over all T tokens (each routed expert read once)
            if (defer_mo) api.moe_defer(1);
            const bool ok_mo = api.moe_wmma(l.etype, GUP_PTR, DNP_PTR, NF, W, k, D, F, situ_beta, situ_lb, MO, 0, T, st);
            if (defer_mo) api.moe_defer(0);
            if (!ok_mo) IKF_FAIL_NULL;
        } else if (dchunk) {
            // decode path with 16 < T <= cap: the T <= 16 MoE kernels, one 16-token chunk at a time (tables, activations,
            // route weights, H scratch and outputs are all offset by the chunk's first row)
            for (int t0 = 0; t0 < T; t0 += 16) {
                const int tc = std::min(16, T - t0);
                const uint8_t ** gp = GUP_PTR + (size_t) t0 * k;
                const uint8_t ** dp = DNP_PTR + (size_t) t0 * k;
                float * nf = NF + (size_t) t0 * D, * w = W + (size_t) t0 * k, * mo = MO + (size_t) t0 * D;
                float * h = H + (size_t) t0 * k * F;
                if (api.moe_wmma && moe_wmma_t > 0 && tc >= moe_wmma_t) {
                    if (!api.moe_wmma(l.etype, gp, dp, nf, w, k, D, F, situ_beta, situ_lb, mo, 0, tc, st)) IKF_FAIL_NULL;
                } else {
                    if (!api.moe_gate_up(l.etype, gp, nf, w, k, D, F, situ_beta, situ_lb, h, tc, st)) IKF_FAIL_NULL;
                    if (!api.moe_down(l.etype, dp, h, k, F, D, mo, 0, tc, st)) IKF_FAIL_NULL;
                }
            }
        } else if (moe_dedup_on && api.moe_dedup && T >= 2 && T <= 16 && k <= 8) {
            static bool dedup_announced = false;
            if (!dedup_announced) { dedup_announced = true; fprintf(stderr, "IKF_MOE_DEDUP active\n"); }
            if (!api.moe_dedup(l.etype, GUP_PTR, DNP_PTR, NF, W, k, D, F, situ_beta, situ_lb, H, MO, 0, T, st)) IKF_FAIL_NULL;
        } else if (T <= 16 && api.moe_wmma && moe_wmma_t > 0 && T >= moe_wmma_t) {
            if (defer_mo) api.moe_defer(1);
            const bool ok_mo = api.moe_wmma(l.etype, GUP_PTR, DNP_PTR, NF, W, k, D, F, situ_beta, situ_lb, MO, 0, T, st);
            if (defer_mo) api.moe_defer(0);
            if (!ok_mo) IKF_FAIL_NULL;
        } else if (T <= 16 && moe_grp_t > 0 && T >= moe_grp_t) {
            if (!api.moe_grouped(l.etype, GUP_PTR, DNP_PTR, NF, W, k, D, F, situ_beta, situ_lb, H, MO, 0, T, st)) IKF_FAIL_NULL;
        } else if (T <= 16 && (T < moe_grouped_t || moe_grouped_t <= 0)) {
            if (!api.moe_gate_up(l.etype, GUP_PTR, NF, W, k, D, F, situ_beta, situ_lb, H, T, st)) IKF_FAIL_NULL;
            if (!api.moe_down(l.etype, DNP_PTR, H, k, F, D, MO, 0, T, st)) IKF_FAIL_NULL;
        } else if (!moe_prefill(l, k, F, T)) {
            IKF_FAIL_NULL;
        }

        if (slot == dump_slot()) dump("MO", 0, 0, MO, T);
        // IKF_PREFETCH: fork the prefetch of the next visit's predicted experts (joined before that visit's MoE)
        if (pf_on && !pf_fork_next(T)) IKF_FAIL_NULL;
        // IKF_CONV_FOLD: the MO steps are written by the deferred post mix (pend.cs); flush_pend records them otherwise
        const bool fold_mo = rec_steps && conv_fold && f1;
        if (rec_steps && !fold_mo && !rec_conv(slot, MO, D, D, 2 * nk + D, lconv, T)) IKF_FAIL_NULL;
        if (f1) {
            // ffn post conv (+residual Y) is deferred: fused into the next visit's mix or the head
            pend.on = true; pend.x = MO; pend.w = (const float *) l.ffn_post_conv->data; pend.st = lconv;
            pend.ch_off = 2 * nk + D; pend.L = nconv; pend.res = Y; pend.out = Z; pend.T = T;
            pend.cs = fold_mo ? steps_all + (size_t) slot * conv_elems : nullptr;
            pend.cs_seq = (size_t) n_tok * conv_seq; pend.cs_step = conv_seq;
            return Z;
        }
        if (!api.post_conv(MO, (const float *) l.ffn_post_conv->data, lconv, 2 * nk + D, nsconv, nconv, Y, Z, ms, conv_seq,
                           T, D, st)) {
            IKF_FAIL_NULL;
        }
        return Z;
    }

    int mt_pick(int T) const {
        static const int mt_max1 = [] {
            const char * e = std::getenv("RDNA4_NVFP4_RADIANCE_MT_MAX1");
            const int v = e ? std::atoi(e) : 0;
            return v >= 1 ? v : 255;
        }();
        return T <= mt_max1 ? 1 : 4;
    }

    // Prefill MoE (T > 16): radiance grouped GEMMs, SITU with the route weight, top-k combine.
    bool moe_prefill(const Layer & l, int k, int F, int T) {
        const bool nv = l.etype != 1;   // NVFP4 (C1 or W16 order: the radiance kernels read RDNA4_NVFP4_W16 themselves)
        const int mt  = mt_pick(T);
        const size_t ws_gu = nv ? api.radiance_ws(n_expert, k, T, 2 * F, D, mt) : api.ml8_ws(n_expert, k, T, 2 * F, D, mt);
        const size_t ws_dn = nv ? api.radiance_ws(n_expert, k, T, D, F, mt) : api.ml8_ws(n_expert, k, T, D, F, mt);
        if (ws_gu == 0 || ws_dn == 0 || std::max(ws_gu, ws_dn) > ws_moe_bytes) {
            LLAMA_LOG_ERROR("%s: MoE GEMM workspace unavailable for T=%d\n", __func__, T);
            return false;
        }
        const int64_t gu_stride = (int64_t) l.gu->nb[2], dn_stride = (int64_t) l.dn->nb[2];
        // large T: the LDS-tiled prefill kernels (port of r9700-stack r9k_moe_4bit_prefill; same blobs and tables)
        static const int pf_min = [] { const char * e = std::getenv("IKF_MOE_PF_T"); return e ? std::atoi(e) : 128; }();
        const bool pf = pf_min >= 0 && T > pf_min;
        auto MOE_NV = (pf && api.radiance_moe_pf) ? api.radiance_moe_pf : api.radiance_moe;
        auto MOE_ML = (pf && api.ml8_moe_pf) ? api.ml8_moe_pf : api.ml8_moe;
        const bool ok1 = nv
            ? MOE_NV(NF, D * 4, D * 4, true, RIDS, n_expert, k, T, l.gu->data, gu_stride, nullptr, GUP, 2 * F, D, ws_moe, ws_moe_bytes, st)
            : MOE_ML(NF, D * 4, D * 4, true, RIDS, n_expert, k, T, l.gu->data, gu_stride, nullptr, GUP, 2 * F, D, ws_moe, ws_moe_bytes, st);
        if (!ok1) return false;
        if (!api.situ(GUP, W, H, (int64_t) T * k, F, situ_beta, situ_lb, st)) return false;
        const int64_t row_slot = (int64_t) F * 4, row_tok = (int64_t) k * F * 4;
        const bool ok2 = nv
            ? MOE_NV(H, row_slot, row_tok, false, RIDS, n_expert, k, T, l.dn->data, dn_stride, nullptr, DN, D, F, ws_moe, ws_moe_bytes, st)
            : MOE_ML(H, row_slot, row_tok, false, RIDS, n_expert, k, T, l.dn->data, dn_stride, nullptr, DN, D, F, ws_moe, ws_moe_bytes, st);
        if (!ok2) return false;
        return api.moe_combine(DN, MO, T, k, D, 0, st);
    }

    // IKF_DUMP=1 (debug, eager prefill only): after each visit print sum / sum of squares / first values of the
    // last token row, to diff against llama-eval-callback (l_out-<slot>) on the ggml path.
    static int dump_slot() {
        static const int v = [] { const char * e = std::getenv("IKF_DUMP_SLOT"); return e ? std::atoi(e) : 0; }();
        return v;
    }
    void dump(const char * tag, int v, int slot, const float * dptr, int T, int W = 0) {
        static const bool on = std::getenv("IKF_DUMP") != nullptr;
        if (!on || T == 1) return;
        if (W == 0) W = D;
        std::vector<float> h((size_t) T * W);
        api.memcpy(h.data(), dptr, h.size() * sizeof(float), 1, st);
        api.stream_sync(st);
        double sum = 0, sq = 0;
        for (float x : h) { sum += x; sq += (double) x * x; }
        const float * last = h.data() + (size_t) (T - 1) * W;
        if (const char * dir = std::getenv("IKF_FAST_DUMP_DIR")) {
            static int dump_call = 0;
            if (std::strcmp(tag, "embd") == 0) ++dump_call;   // one file set per engine call (IKF_FAST_DUMP_DIR)
            const std::string path = std::string(dir) + "/c" + std::to_string(dump_call) + "-" + tag + "-" + std::to_string(slot) + ".bin";
            if (FILE * f = std::fopen(path.c_str(), "wbx")) { std::fwrite(h.data(), sizeof(float), h.size(), f); std::fclose(f); }
        }
        LLAMA_LOG_WARN("IKF %-6s v=%2d slot=%2d sum=%.6g sq=%.6g last[0..3]=%.5g %.5g %.5g %.5g\n", tag, v, slot, sum, sq,
                       last[0], last[1], last[2], last[3]);
    }

    void dump_bf16(const char * tag, int slot, const uint16_t * dptr, int T, int W) {
        static const bool on = std::getenv("IKF_DUMP") != nullptr;
        if (!on || T == 1) return;
        std::vector<uint16_t> h((size_t) T * W);
        api.memcpy(h.data(), dptr, h.size() * sizeof(uint16_t), 1, st);
        api.stream_sync(st);
        double sum = 0;
        for (uint16_t b : h) { uint32_t u = (uint32_t) b << 16; float f; std::memcpy(&f, &u, 4); sum += f; }
        LLAMA_LOG_WARN("IKF %-6s v= 0 slot=%2d sum=%.6g\n", tag, slot, sum);
    }

    // IKF_KV_DUMP_DIR (calibration, ml8_4 only, T > 1): append this visit's pre-quantization K and V rows as fp16 to
    // <dir>/l<slot>_k.fp16 and l<slot>_v.fp16 ([tokens][C]) for scripts/calibration/fit_centroids_from_dump.py.
    void kv_dump(int slot, int T, int C) {
        static const char * dir = std::getenv("IKF_KV_DUMP_DIR");
        if (!dir || T == 1 || kv_fmt != IKF_KV_ML8_4 || !kvtmp) return;
        std::vector<float> h((size_t) T * 2 * C);
        api.memcpy(h.data(), kvtmp, h.size() * sizeof(float), 1, st);
        api.stream_sync(st);
        std::vector<uint16_t> k((size_t) T * C), v((size_t) T * C);
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < C; ++c) {
                k[(size_t) t * C + c] = ggml_fp32_to_fp16(h[(size_t) t * 2 * C + c]);
                v[(size_t) t * C + c] = ggml_fp32_to_fp16(h[(size_t) t * 2 * C + C + c]);
            }
        }
        for (int w = 0; w < 2; ++w) {
            const std::string path = std::string(dir) + "/l" + std::to_string(slot) + (w ? "_v" : "_k") + ".fp16";
            if (FILE * f = std::fopen(path.c_str(), "ab")) {
                std::fwrite((w ? v : k).data(), sizeof(uint16_t), (size_t) T * C, f);
                std::fclose(f);
            }
        }
    }

    int32_t * pred_of(int v) const { return lk.dPred + (size_t) v * IKF_MAX_CHUNK * IKF_PRED_K; }

    // Router of slot `slot` on x [T][D] with top-IKF_PRED_K selection: ids into `ids` (scratch only).
    bool lk_predict(const float * x, int slot, int32_t * ids, int T) {
        const Layer & ln = L[slot];
        return api.router(x, (const float *) ln.gate_inp.t->data, lk.RL,
                          ln.exp_bias ? (const float *) ln.exp_bias->data : nullptr, n_expert, IKF_PRED_K, w_scale, ids,
                          lk.Wp, (const uint8_t *) ln.gu->data, (int64_t) ln.gu->nb[2], (const uint8_t *) ln.dn->data,
                          (int64_t) ln.dn->nb[2], lk.GUP, lk.DNP, T, D, st);
    }

    // Called after the real router of the current visit (nf = its router input, k = its top-k). Predicts visit v+1 into
    // scratch (no sync). IKF_ROUTE_LOOKAHEAD: reads back this visit's actual routing and the prediction made at visit
    // v-1, scores them and keeps the new prediction (syncs the stream). The prefetch itself is pf_fork_next (after MoE).
    bool visit_hook(const float * nf, int T, int k) {
        const int v = lk.v++;
        const bool has_next = v + 1 < (int) lk.slots.size();
        if (has_next && !lk_predict(nf, lk.slots[v + 1], pred_of(v + 1), T)) return false;
        if (lk.on) {
            const size_t na = (size_t) T * k;
            std::vector<int32_t> act(na);
            std::vector<float> actw(na);
            std::vector<int32_t> nx;
            if (api.memcpy(act.data(), RIDS, na * sizeof(int32_t), 1, st) != 0) return false;
            if (api.memcpy(actw.data(), W, na * sizeof(float), 1, st) != 0) return false;
            if (has_next) {
                nx.resize((size_t) T * IKF_PRED_K);
                if (api.memcpy(nx.data(), pred_of(v + 1), nx.size() * sizeof(int32_t), 1, st) != 0) return false;
            }
            if (api.stream_sync(st) != 0) return false;
            if (lk.have) lk_score(g_lk.pred, v, lk.pa.data(), act.data(), actw.data(), T, k, n_expert);
            lk.have = has_next;
            if (has_next) lk.pa = std::move(nx);
        }
        return true;
    }

    // IKF_PREFETCH, after visit v's MoE (v = lk.v - 1): the side stream prefetches the predicted experts of visit v+1.
    // The main stream joins it right before visit v+1's MoE (pf_join), so the prefetch overlaps only the work between.
    bool pf_fork_next(int T) {
        const int v = lk.v - 1;
        if (v + 1 >= (int) lk.slots.size()) return true;
        const Layer & ln = L[lk.slots[v + 1]];
        const int64_t gb = (int64_t) ln.gu->nb[2], db = (int64_t) ln.dn->nb[2];
        const int64_t per = std::max<int64_t>(1, gb + db);
        const int max_e = (int) std::max<int64_t>(1, std::min<int64_t>(n_expert, pf_max_bytes / per));
        if (!api.ev_record(ev_fork, st) || !api.ev_wait(ev_fork, pf_stream)) return false;
        if (!api.pf_prefetch(pred_of(v + 1), T, IKF_PRED_K, pf_n, n_expert, max_e, (const uint8_t *) ln.gu->data, gb, gb,
                             (const uint8_t *) ln.dn->data, db, db, pf_sink, pf_blocks, pf_stream)) {
            return false;
        }
        if (!api.ev_record(ev_join, pf_stream)) return false;
        pf_pending = true;
        return true;
    }

    // joins the prefetch of the current visit (forked after the previous visit's MoE)
    bool pf_join() {
        pf_pending = false;
        return api.ev_wait(ev_join, st);
    }

    // IKF_PREFETCH_ORACLE: the actual routed experts of this visit (RIDS, [T][k]) prefetched on the main stream, full grid
    bool oracle_prefetch(int slot, int T, int k) {
        const Layer & ln = L[slot];
        const int64_t gb = (int64_t) ln.gu->nb[2], db = (int64_t) ln.dn->nb[2];
        return api.pf_prefetch(RIDS, T, k, k, n_expert, n_expert, (const uint8_t *) ln.gu->data, gb, gb,
                               (const uint8_t *) ln.dn->data, db, db, pf_sink, or_blocks, st);
    }

    // Embedding + all visits. Returns the stream buffer that holds the final stream state.
    float * enqueue_layers(int T) {
        dchunk = T > 16 && T <= ikf_t_fast();
        nb = 0;
        lk.v = 0;
        lk.have = false;
        pf_pending = false;
        // the q/k/v blocks are stacked [3][T][D] with the stride of THIS call's T (control_qkv / mix_pair index
        // them as base + j*T*D), not the allocation's chunk
        N1 = N0 + (size_t) T * D; N2 = N0 + (size_t) 2 * T * D;
        M1 = M0 + (size_t) T * D; M2 = M0 + (size_t) 2 * T * D;
        if (!api.embed_norm(emb_dev ? (const void *) TE : emb_host ? (const void *) EMB : model->tok_embd->data,
                            (emb_host && !emb_dev) ? IOTA : TOK,
                            (const float *) model->tok_norm->data, A, T, D, eps, st)) {
            IKF_FAIL_NULL;
        }
        float * cur = A;
        auto other = [&](float * p) { return p == A ? B : A; };
        dump("embd", -1, -1, cur, T);
        int visit = 0;

        // the last prelude visit writes PRE: every pass restarts from it (no copy); the visits never write PRE again
        for (int il = 0; il < start; ++il) {
            cur = layer(il, il, cur, il == start - 1 ? PRE : other(cur), T, nullptr, nullptr, tap_at(visit));
            if (!cur) IKF_FAIL_NULL;
            dump("l_out", visit++, il, cur, T);
            gc_point(il, cur, T);
        }
        const int np = nb;
        // output of the previous pass (A or B); read only by the next pass's loop_messages, which runs before any write
        const float * bank_out = nullptr;
        // prefill (T > IKF_MS_T): messages per core layer from a snapshot of the bank, right before that layer
        const bool jit_msg = T > IKF_MS_T;
        for (int pass = 0; pass < n_passes; ++pass) {
            const float * qs[64] = {};
            const float * snap[IKF_MAX_STATES] = {};
            int nsnap = 0;
            if (pass > 0) {
                // messages of this pass from the previous pass bank: its blocks after the first core block, then its output
                const float * bank[IKF_MAX_STATES];
                int nbk = 0;
                for (int i = np + 1; i < nb; ++i) bank[nbk++] = BS[i];
                bank[nbk++] = bank_out;
                for (int c = 0; c < len; ++c) qs[c] = (const float *) loops[c].msg_query->data;
                if (!flush_pend()) IKF_FAIL_NULL;   // bank_out may be a pending post conv
                if (jit_msg) {
                    // the bank entries are overwritten by this pass: keep a device copy of each
                    for (int i = 0; i < nbk; ++i) {
                        float * dst = BANKS + (size_t) i * chunk * D;
                        if (api.memcpy(dst, bank[i], (size_t) T * D * sizeof(float), 2, st) != 0) IKF_FAIL_NULL;
                        snap[i] = dst;
                    }
                    nsnap = nbk;
                } else {
                    if (!api.loop_messages(bank, nbk, qs, len, MSG, T, D, st)) IKF_FAIL_NULL;
                }
                nb = np;
                cur = PRE;
            }
            for (int ip = start; ip < end; ++ip) {
                const int slot = pass == 0 ? ip : n_phys + (pass - 1) * len + (ip - start);
                const float * msg = nullptr;
                if (pass > 0 && jit_msg) {
                    // one core layer; the double buffer keeps the previous layer's messages for its deferred work
                    float * m1 = MSG1[(ip - start) & 1];
                    if (!api.loop_messages(snap, nsnap, &qs[ip - start], 1, m1, T, D, st)) IKF_FAIL_NULL;
                    msg = m1;
                } else if (pass > 0) {
                    msg = MSG + (size_t) (ip - start) * 4 * T * D;
                }
                cur = layer(slot, ip, cur, other(cur), T, msg, pass > 0 ? &loops[ip - start] : nullptr, tap_at(visit));
                if (!cur) IKF_FAIL_NULL;
                dump("l_out", visit++, slot, cur, T);
                gc_point(slot, cur, T);
            }
            bank_out = cur;
        }
        for (int il = end; il < n_phys; ++il) {
            cur = layer(il, il, cur, other(cur), T, nullptr, nullptr, tap_at(visit));
            if (!cur) IKF_FAIL_NULL;
            dump("l_out", visit++, il, cur, T);
            gc_point(il, cur, T);
        }
        return cur;
    }

    // Output residual mix + output norm for all T rows into HN (decode: fused with the pending ffn post conv).
    bool head_prepare(float * cur, int T) {
        const float * states[IKF_MAX_STATES];
        int ns = 0;
        for (int i = 0; i < nb; ++i) states[ns++] = BS[i];
        states[ns++] = cur;
        float * normed[1] = { HN };
        const float * nw[1] = { (const float *) model->output_norm->data };
        const float * q = (const float *) model->output_res_query->data;
        if (T <= ikf_t_fast() && pend.on && pend.out == cur && pend.T == T) {
            return post_mix_pend(states, ns, q, 1, nullptr, nullptr, nullptr, normed, nw, nullptr);
        }
        if (!flush_pend()) return false;
        return api.mix_rms(states, ns, q, 1, nullptr, normed, nw, eps, T, D, st);
    }

    // LM head on x rows (n) into LOG [n][V], softcapped.
    bool head_logits(const float * x, int n) {
        if (head_host) {   // host head: only the ML8 copy, in chunks of IKF_MS_T rows
            for (int r0 = 0; r0 < n; r0 += IKF_MS_T) {
                const int rows = std::min(IKF_MS_T, n - r0);
                float * y = LOG + (size_t) r0 * V;
                ikf_seg hs = seg(wt(model->output), V, D, x + (size_t) r0 * D, D, y, V);
                hs.W = head_ml8;
                hs.wtype = IKF_W_ML8;
                if (!dense(&hs, 1, rows)) return false;
                if (softcap != 0.0f && !api.softcap(y, V, V, softcap, rows, st)) return false;
            }
            return true;
        }
        ikf_seg s = seg(wt(model->output), V, D, x, D, LOG, V);
        if (head_ml8 && n <= IKF_MS_T) {   // decode / verify: the ML8 copy (prefill groups keep the bf16 head)
            s.W = head_ml8;
            s.wtype = IKF_W_ML8;
        }
        if (!dense(&s, 1, n)) return false;
        if (softcap != 0.0f && !api.softcap(LOG, V, V, softcap, n, st)) return false;
        return true;
    }

    // LM head for n selected rows (device idx) into LOG [n][V], softcapped.
    bool head_group(int n, const int32_t * idx) {
        if (!api.gather(HN, idx, HX, n, D, st)) return false;
        return head_logits(HX, n);
    }

    // One decode token (T = 1) over the staged TOK/POS; the graph body.
    bool step_t1(bool with_head) {
        float * cur = enqueue_layers(1);
        if (!cur) return false;
        // the final normed hidden (tap n_layer) is every row's HN, with or without outputs
        if (with_head || tap_hn >= 0) {
            if (!head_prepare(cur, 1)) return false;
            if (tap_hn >= 0 && api.memcpy(tap_buf(tap_hn), HN, (size_t) D * sizeof(float), 2, st) != 0) return false;
        }
        if (with_head) {
            return head_logits(HN, 1);   // HN is row 0 (T = 1): no gather
        }
        return flush_pend();
    }

    // Device work of one batch: embedding, all visits, layer taps, and the LM head of n_out rows when head_inside
    // (T > 1: rows gathered by device IDX[0..n_out), already uploaded; T == 1: HN row 0). Host-sync free and reads
    // positions from POS, so it is capturable. Host bookkeeping (n_past, hist, snapshots) stays in run_chunk.
    bool body(int Tc, int n_out, bool head_inside) {
        if (Tc == 1) {
            return step_t1(n_out == 1);
        }
        float * cur = enqueue_layers(Tc);
        if (!cur) return false;
        if ((n_out > 0 || tap_hn >= 0) && !head_prepare(cur, Tc)) return false;
        if (!flush_pend()) return false;   // no head: the last visit's deferred ffn post conv (conv state) still runs
        if (tap_hn >= 0 && api.memcpy(tap_buf(tap_hn), HN, (size_t) Tc * D * sizeof(float), 2, st) != 0) return false;
        if (head_inside && n_out > 0) return head_group(n_out, IDX);
        return true;
    }

    // IKF_RUNNER=2: heavy kernels stay graph nodes, the light ops between them run as one light runner launch per segment.
    // The first call of a key runs the step eagerly with the segments recorded (that run is the step's result); later
    // calls replay the step as one graph (captured on the second call).
    bool run_segmented(int Tc, int n_out) {
        if (!(api.seg_rec_begin && api.seg_replay_begin && api.seg_flush && api.seg_rec_end && api.seg_replay_end &&
              api.seg_list_free && api.light_launch && api.seg_pre && api.seg_post && api.graph_begin)) {
            LLAMA_LOG_ERROR("%s: IKF_RUNNER=2 needs the segmented runner entry points\n", __func__);
            return false;
        }
        const int key = (Tc * IKF_GRAPH_KEY_T + n_out) * 8 + key_mode();
        if (!api.seg_pre(st)) return false;
        auto lit = seglists.find(key);
        if (lit == seglists.end()) {
            if (!api.seg_rec_begin(api.light_launch)) return false;
            const bool ok = body(Tc, n_out, true);
            const bool fok = api.seg_flush(st);
            void * list = api.seg_rec_end();
            api.seg_post(st);
            if (!ok || !fok || !list) {
                if (list) api.seg_list_free(list);
                LLAMA_LOG_ERROR("%s: segmented recording failed (T=%d, outputs=%d)\n", __func__, Tc, n_out);
                return false;
            }
            seglists.emplace(key, list);
            LLAMA_LOG_DEBUG("%s: recorded segmented program T=%d outputs=%d\n", __func__, Tc, n_out);
            return ok;
        }
        void * list = lit->second;
        // one step of the segments: the light phases are dropped (REPLAY) and each segment launches as it ends
        auto replay = [&]() -> bool {
            if (!api.seg_replay_begin(list, api.light_launch)) return false;
            bool ok = body(Tc, n_out, true);
            ok = api.seg_flush(st) && ok;
            return api.seg_replay_end() && ok;
        };
        auto git = seggraphs.find(key);
        if (git == seggraphs.end()) {
            if (api.graph_begin(st) != 0) {
                const bool ok = replay();
                api.seg_post(st);
                return ok;
            }
            const bool okc = replay();
            void * exec = api.graph_end(st);
            if (!okc) {
                if (exec) api.graph_free(exec);
                LLAMA_LOG_ERROR("%s: segmented graph capture failed (T=%d, outputs=%d)\n", __func__, Tc, n_out);
                return false;
            }
            git = seggraphs.emplace(key, exec).first;
            if (!exec) {
                LLAMA_LOG_WARN("%s: segmented graph instantiation failed (T=%d, outputs=%d); eager\n", __func__, Tc, n_out);
                const bool ok = replay();
                api.seg_post(st);
                return ok;
            }
        }
        if (!git->second) {
            const bool ok = replay();
            api.seg_post(st);
            return ok;
        }
        const bool ok = api.graph_launch(git->second, st) == 0;
        api.seg_post(st);
        return ok;
    }

    // ---- IKF_GRAPH_CHECK (debug, see the members above) ----
    // checkpoint of the visit output cur [T][D] (device copy; a graph node when captured)
    void gc_point(int slot, const float * cur, int T) {
        if (!gc_on) return;
        const int v = gc_vis++;
        if (v >= (int) gc_ck[gc_pass].size()) return;
        gc_slot[v] = slot;
        api.memcpy(gc_ck[gc_pass][v], cur, (size_t) T * D * sizeof(float), 2, st);
    }

    // buffers of the check, allocated before any capture (dalloc is not a capture-time operation)
    bool gc_ensure() {
        if (!gc_ck[0].empty()) return true;
        const int nv = start + n_passes * (end - start) + (n_phys - end);
        if (nv <= 0) return false;
        for (int p = 0; p < 2; ++p) {
            gc_ck[p].assign(nv, nullptr);
            for (auto & x : gc_ck[p]) {
                x = fa((int64_t) IKF_MS_T * D);
                if (!x) return false;
            }
        }
        gc_slot.assign(nv, -1);
        gc_conv0 = fa((int64_t) n_seq * (int64_t) conv_seq);
        return gc_conv0 != nullptr;
    }

    static double gc_maxabs(const float * a, const float * b, size_t n) {
        double m = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double d = std::fabs((double) a[i] - (double) b[i]);
            if (!(d <= m)) m = d;   // NaN-propagating
        }
        return m;
    }

    // Graph pass (fresh capture) then eager pass from the same conv state. Leaves the eager result in LOG and conv_all.
    bool gc_check(int Tc, int n_out) {
        if (!gc_ensure()) {
            fprintf(stderr, "IKF_GRAPH_CHECK: buffers unavailable, batch not checked\n");
            return run_graphed(Tc, n_out);
        }
        const int key = ((Tc * IKF_GRAPH_KEY_T + n_out) * 8 + key_mode()) * 2 + (LOG == LOG1 && LOG1 ? 1 : 0);
        const size_t cn = (size_t) n_seq * conv_seq;
        const size_t lg_n = (size_t) n_out * V;
        const size_t row = (size_t) Tc * D;
        if (api.stream_sync(st) != 0) return false;
        if (api.memcpy(gc_conv0, conv_all, cn * sizeof(float), 2, st) != 0) return false;

        // pass 0: fresh graph (drop the cached one so the capture includes the checkpoint copies)
        auto drop = [&]() {
            auto it = graphs.find(key);
            if (it != graphs.end()) {
                if (it->second) api.graph_free(it->second);
                graphs.erase(it);
            }
        };
        drop();
        gc_pass = 0; gc_vis = 0; gc_on = true;
        const bool ok_g = run_graphed(Tc, n_out);
        gc_on = false;
        drop();
        if (!ok_g || api.stream_sync(st) != 0) return false;
        const int nv = gc_vis;
        std::vector<float> lg_g(lg_n), cv_g(cn);
        if (lg_n && api.memcpy(lg_g.data(), LOG, lg_n * sizeof(float), 1, st) != 0) return false;
        if (api.memcpy(cv_g.data(), conv_all, cn * sizeof(float), 1, st) != 0) return false;
        if (api.stream_sync(st) != 0) return false;

        // pass 1: eager body from the snapshot (same inputs, same key)
        if (api.memcpy(conv_all, gc_conv0, cn * sizeof(float), 2, st) != 0) return false;
        gc_pass = 1; gc_vis = 0; gc_on = true;
        const bool ok_e = body(Tc, n_out, true);
        gc_on = false;
        if (!ok_e || api.stream_sync(st) != 0) return false;
        std::vector<float> lg_e(lg_n), cv_e(cn);
        if (lg_n && api.memcpy(lg_e.data(), LOG, lg_n * sizeof(float), 1, st) != 0) return false;
        if (api.memcpy(cv_e.data(), conv_all, cn * sizeof(float), 1, st) != 0) return false;
        if (api.stream_sync(st) != 0) return false;

        // report
        std::vector<float> a(row), b(row);
        int first = -1, n_bad = 0;
        double first_d = 0.0, worst_d = 0.0;
        int worst_v = -1;
        for (int v = 0; v < nv; ++v) {
            if (api.memcpy(a.data(), gc_ck[0][v], row * sizeof(float), 1, st) != 0) return false;
            if (api.memcpy(b.data(), gc_ck[1][v], row * sizeof(float), 1, st) != 0) return false;
            if (api.stream_sync(st) != 0) return false;
            const double d = gc_maxabs(a.data(), b.data(), row);
            if (d > 0.0) {
                ++n_bad;
                if (first < 0) { first = v; first_d = d; }
                if (d > worst_d || worst_v < 0) { worst_d = d; worst_v = v; }
            }
        }
        const double lg_d = gc_maxabs(lg_g.data(), lg_e.data(), lg_n);
        const double cv_d = gc_maxabs(cv_g.data(), cv_e.data(), cn);
        if (first >= 0) {
            fprintf(stderr, "IKF_GRAPH_CHECK T=%d out=%d: FIRST DIFF visit=%d slot=%d max_abs=%.9g | differing visits=%d/%d worst visit=%d max_abs=%.9g\n",
                    Tc, n_out, first, gc_slot[first], first_d, n_bad, nv, worst_v, worst_d);
        } else {
            fprintf(stderr, "IKF_GRAPH_CHECK T=%d out=%d: visits identical (%d)\n", Tc, n_out, nv);
        }
        fprintf(stderr, "IKF_GRAPH_CHECK T=%d out=%d: logits max_abs=%.9g conv_state max_abs=%.9g\n", Tc, n_out, lg_d, cv_d);
        return true;
    }

    // Runs body(Tc, n_out) through its graph, captured on first use. Capture records without executing, so a graph
    // that cannot be instantiated runs the body eagerly (and that key stays eager).
    bool run_graphed(int Tc, int n_out) {
        static const int runner_mode = [] { const char * e = std::getenv("IKF_RUNNER"); return e ? std::atoi(e) : 0; }();
        if (runner_mode == 2 && !rd_on) return run_segmented(Tc, n_out);
        if (runner_mode == 1 && !rd_on && api.rec_begin && api.prog_launch) {
            const int key = (Tc * IKF_GRAPH_KEY_T + n_out) * 8 + key_mode();
            auto it = progs.find(key);
            static const bool trace = std::getenv("IKF_RUNNER_TRACE") != nullptr;
            if (it == progs.end()) {
                if (trace) fprintf(stderr, "IKF_RUNNER: recording T=%d out=%d\n", Tc, n_out);
                if (!api.rec_begin()) return false;
                const bool ok = body(Tc, n_out, true);
                void * prog = api.rec_end();
                if (trace) fprintf(stderr, "IKF_RUNNER: recorded ok=%d prog=%p\n", (int) ok, prog);
                if (!ok || !prog) {
                    if (prog) api.prog_free(prog);
                    LLAMA_LOG_ERROR("%s: runner program recording failed (T=%d, outputs=%d)\n", __func__, Tc, n_out);
                    return false;
                }
                it = progs.emplace(key, prog).first;
                LLAMA_LOG_DEBUG("%s: recorded runner program T=%d outputs=%d\n", __func__, Tc, n_out);
            }
            if (trace) fprintf(stderr, "IKF_RUNNER: launch\n");
            const bool lok = api.prog_launch(it->second, st);
            if (trace) { const int sr = api.stream_sync(st); fprintf(stderr, "IKF_RUNNER: launched ok=%d sync=%d\n", (int) lok, sr); }
            return lok;
        }
        // the sequence mix is device data (MS), but a multi-sequence batch takes the per-token attention kernel.
        // The LOG row parity (IKF_PIPE: LOG1 for odd positions) is part of the key: the head writes LOG at capture.
        const int key = ((Tc * IKF_GRAPH_KEY_T + n_out) * 8 + key_mode()) * 2 + (LOG == LOG1 && LOG1 ? 1 : 0);
        auto it = graphs.find(key);
        if (it == graphs.end()) {
            if (api.graph_begin(st) != 0) {
                return body(Tc, n_out, true);
            }
            const bool okc = body(Tc, n_out, true);
            void * exec = api.graph_end(st);
            if (!okc) {
                if (exec) api.graph_free(exec);
                LLAMA_LOG_ERROR("%s: graph capture failed (T=%d, outputs=%d)\n", __func__, Tc, n_out);
                return false;
            }
            it = graphs.emplace(key, exec).first;
            if (!exec) {
                LLAMA_LOG_WARN("%s: graph instantiation failed (T=%d, outputs=%d); eager\n", __func__, Tc, n_out);
                return body(Tc, n_out, true);
            }
            LLAMA_LOG_DEBUG("%s: captured batch graph T=%d outputs=%d\n", __func__, Tc, n_out);
        }
        if (!it->second) {
            return body(Tc, n_out, true);
        }
        return api.graph_launch(it->second, st) == 0;
    }

    // ---- one batch (T <= IKF_MAX_CHUNK) ----
    // tok / tseq: Tc token ids and their sequences. The tokens of one sequence are contiguous (a segment) and continue
    // at that sequence's n_past. More than one segment needs Tc <= IKF_MS_T. rel: chunk-relative rows that want logits,
    // in order; logits row row0 + k <- rel[k]. Per segment: appends the tokens to the sequence's hist, advances its
    // n_past, records the batch end and snapshots its conv history. The batch end is the only point where a rewind
    // may restore (replaying the recorded batches of one sequence reproduces its state; a batch shared with other
    // sequences replays alone, which can differ in the last bits of the T-dependent kernels).
    bool run_chunk(const int32_t * tok, const int32_t * tseq, int Tc, const std::vector<int32_t> & rel, float * logits,
                   int64_t n_vocab, int64_t row0, const llama_inkling_taps * taps = nullptr, const int64_t * rows = nullptr) {
        const int n_out = (int) rel.size();
        // the SWA ring (cap = n_swa + chunk) and the chunk buffers hold at most chunk rows per batch
        if (Tc > chunk) {
            LLAMA_LOG_ERROR("%s: batch of %d tokens exceeds the chunk size %d (IKF_CHUNK)\n", __func__, Tc, chunk);
            return false;
        }
        const auto t_chunk0 = std::chrono::steady_clock::now();   // DSPARK_STEP_TIMING
        // segments
        int seg0[IKF_MS_T + 1];
        int nseg = 0;
        for (int t = 0; t < Tc; ++t) {
            if (t == 0 || tseq[t] != tseq[t - 1]) {
                if (nseg == IKF_MS_T) {
                    LLAMA_LOG_ERROR("%s: too many sequence segments in one batch\n", __func__);
                    return false;
                }
                seg0[nseg++] = t;
            }
        }
        seg0[nseg] = Tc;
        if (nseg > 1 && Tc > ikf_t_fast()) {
            LLAMA_LOG_ERROR("%s: a multi-sequence batch is limited to %d tokens\n", __func__, ikf_t_fast());
            return false;
        }
        for (int g = 0; g < nseg; ++g) {
            for (int h = 0; h < g; ++h) {
                if (tseq[seg0[h]] == tseq[seg0[g]]) {
                    LLAMA_LOG_ERROR("%s: sequence %d is not contiguous in the batch\n", __func__, tseq[seg0[g]]);
                    return false;
                }
            }
            const int q = tseq[seg0[g]];
            if (q < 0 || q >= n_seq || sq[q].n_past + (seg0[g + 1] - seg0[g]) > n_ctx) {
                LLAMA_LOG_ERROR("%s: sequence %d out of range or its context of %d tokens exceeded\n", __func__, q, n_ctx);
                return false;
            }
        }
        cur_seq = tseq[0];
        cur_multi = nseg > 1;
        {
            // IKF_ATT_FUSE: the segment WMMA kernel covers a segment when GQA * len <= 16 (GQA = 3)
            static const bool fuse_on = [] { const char * e = std::getenv("IKF_ATT_FUSE"); return e && std::atoi(e) != 0; }();
            cur_segall = cur_multi && fuse_on;
            for (int g = 0; g < nseg && cur_segall; ++g) {
                if (3 * (seg0[g + 1] - seg0[g]) > 16) cur_segall = false;
            }
        }
        // longest segment (one sequence's rows in this batch): the kernels write its steps 0..len-1 (t - g0), stride n_tok
        int max_seg = 0;
        for (int g = 0; g < nseg; ++g) max_seg = std::max(max_seg, seg0[g + 1] - seg0[g]);
        rec_steps = fast_rw && Tc >= 2 && Tc <= ikf_t_fast() && max_seg <= n_tok;
        // IKF_ROUTE_DUMP: verify-size batches are dumped (eager: the route reads need the host, so no graphs or runner)
        rd_on = Tc >= 2 && Tc <= 32 && route_dump_file() != nullptr;
        rd_visit = 0;
        if (rd_on) {
            g_rd_step++;
        }

        // IKF_GPU_ARGMAX leaves uploads in flight after this call: the staging is rewritten below, so its last upload
        // must have run. The logits of the previous graphed batch of this decode call are copied before LOG is reused.
        if (gpu_argmax && ev_h2d[0] && api.ev_sync(ev_h2d[0]) != 0) return false;
        if (lazy_on && !materialize()) return false;
        LOG = LOG0;

        int32_t * sms = stage - 3 * IKF_MS_T;   // MS table, right before TOK in the stage (and on the device)
        for (int g = 0; g < nseg; ++g) {
            const int q = tseq[seg0[g]];
            for (int t = seg0[g]; t < seg0[g + 1]; ++t) {
                stage[t] = tok[t];
                stage[IKF_MAX_CHUNK + t] = sq[q].n_past + (t - seg0[g]);
                if (Tc <= ikf_t_fast()) {
                    sms[t] = q;
                    sms[IKF_MS_T + t] = seg0[g];
                    sms[2 * IKF_MS_T + t] = seg0[g + 1] - seg0[g];
                }
            }
        }
        if (rd_on) {   // IKF_ROUTE_DUMP map record: row -> (seq, pos), positions as staged above
            const int32_t hdr[3] = { g_rd_step, -1, Tc };
            route_dump_i32(hdr, 3);
            for (int t = 0; t < Tc; ++t) {
                const int32_t sp[2] = { (int32_t) tseq[t], stage[IKF_MAX_CHUNK + t] };
                route_dump_i32(sp, 2);
            }
        }
        // MS, TOK and POS are one device block (MS | TOK | POS): one upload
        api.memcpy(MS, sms, (size_t) (3 * IKF_MS_T + IKF_MAX_CHUNK + Tc) * sizeof(int32_t), 0, st);
        if (emb_host && !emb_dev) {
            const size_t row = (size_t) D * sizeof(uint16_t);
            const char * base = (const char *) model->tok_embd->data;
            for (int t = 0; t < Tc; ++t) {
                std::memcpy((char *) emb_stage + t * row, base + (size_t) tok[t] * model->tok_embd->nb[1], row);
            }
            api.memcpy(EMB, emb_stage, (size_t) Tc * row, 0, st);
        }
        if (gpu_argmax) {
            if (!api.ev_record(ev_h2d[0], st)) return false;   // staging reuse guard (see above)
        }

        // graphed: decode (T = 1) always; verify-size batches (2..ikf_graph_t_max()) unless IKF_GRAPH_MULTI=0 or a debug
        // dump (host reads inside the body) is on. Graphed batches gather their head rows on device (IDX, uploaded
        // before the launch) and return LOG rows 0..n_out-1 to the caller.
        static const bool multi_on = [] { const char * e = std::getenv("IKF_GRAPH_MULTI"); return !e || std::strcmp(e, "0") != 0; }();
        static const bool dbg_on = std::getenv("IKF_DUMP") != nullptr || std::getenv("IKF_KV_DUMP_DIR") != nullptr;
        const bool graphed = !lk.on && !rd_on && (Tc == 1 || (multi_on && !dbg_on && Tc <= std::min(ikf_graph_t_max(), ikf_t_fast())));   // graphs bake the MS-table form: decode path only
        if (graphed) {
            if (Tc > 1 && n_out > 0) {
                for (int g = 0; g < n_out; ++g) {
                    stage[2 * IKF_MAX_CHUNK + g] = rel[g];
                }
                if (api.memcpy(IDX, stage + 2 * IKF_MAX_CHUNK, (size_t) n_out * sizeof(int32_t), 0, st) != 0) return false;
                // the IDX upload reads stage too: re-record the staging guard behind it (the next call waits on it
                // before rewriting stage; the guard recorded after the MS upload does not cover this copy)
                if (gpu_argmax && !api.ev_record(ev_h2d[0], st)) return false;
            }
            static const bool gc_env = [] { const char * e = std::getenv("IKF_GRAPH_CHECK"); return e && std::atoi(e) == 1; }();
            const bool gc_here = gc_env && Tc > IKF_GRAPH_T_MAX;
            if (!(gc_here ? gc_check(Tc, n_out) : run_graphed(Tc, n_out))) return false;
            if (gpu_argmax && n_out > 0) {
                // greedy ids of these rows: async D2H behind the batch, no sync. The logits are not copied here: they
                // are copied when llama_get_logits* asks (materialize), or when the next batch needs LOG.
                const int64_t off = row0 - dec_row0;
                if (ids_ok && off >= 0 && off + n_out <= IKF_MAX_CHUNK) {
                    if (!api.argmax_rows(LOG, n_out, (int) n_vocab, IDS, nullptr, st)) return false;
                    if (api.memcpy(ids_ring + off, IDS, (size_t) n_out * sizeof(int32_t), 3, st) != 0) return false;
                    if (!api.ev_record(ev_ids[0], st)) return false;
                    ids_half = 0;
                    ids_row0 = dec_row0;
                    ids_n    = (int) (off + n_out);
                } else {
                    ids_ok = false;
                    ids_n  = 0;
                }
                lazy_src = LOG;
                lazy_dst = logits + row0 * n_vocab;
                lazy_n   = n_out;
                lazy_on  = true;
            } else if (n_out > 0 && api.memcpy(logits + row0 * n_vocab, LOG, (size_t) n_out * n_vocab * sizeof(float), 1, st) != 0) {
                return false;
            }
        } else {
            // eager head groups: greedy ids per group on device; one group's logits stay on device (lazy) as well
            const int64_t off = row0 - dec_row0;
            const bool ids_here = gpu_argmax && ids_ok && n_out > 0 && off >= 0 && off + n_out <= IKF_MAX_CHUNK;
            const bool lazy_here = ids_here && n_out <= IKF_HEAD_GROUP;
            if (n_out > 0 && !ids_here) {
                ids_ok = false;   // the ids of this decode call would have a gap: no ids from here on
                ids_n  = 0;
            }
            if (!body(Tc, n_out, false)) return false;
            // LM head for the chunk outputs, in groups (eager: T > ikf_graph_t_max() or graphs off)
            for (int g0 = 0; n_out > 0 && g0 < n_out; g0 += IKF_HEAD_GROUP) {
                const int n = std::min(IKF_HEAD_GROUP, n_out - g0);
                // a later group rewrites stage while the previous group's IDX upload may still be queued: drain first
                if (g0 > 0 && api.stream_sync(st) != 0) return false;
                for (int g = 0; g < n; ++g) {
                    stage[2 * IKF_MAX_CHUNK + g] = rel[g0 + g];
                }
                if (api.memcpy(IDX, stage + 2 * IKF_MAX_CHUNK, (size_t) n * sizeof(int32_t), 0, st) != 0) return false;
                if (!head_group(n, IDX)) return false;
                if (ids_here) {
                    if (!api.argmax_rows(LOG, n, (int) n_vocab, IDS, nullptr, st)) return false;
                    if (api.memcpy(ids_ring + off + g0, IDS, (size_t) n * sizeof(int32_t), 3, st) != 0) return false;
                }
                if (!lazy_here) {
                    const int64_t row = row0 + g0;
                    if (api.memcpy(logits + row * n_vocab, LOG, (size_t) n * n_vocab * sizeof(float), 1, st) != 0) {
                        return false;
                    }
                }
            }
            if (ids_here) {
                if (!api.ev_record(ev_ids[0], st)) return false;
                ids_half = 0;
                ids_row0 = dec_row0;
                ids_n    = (int) (off + n_out);
            }
            if (lazy_here) {
                lazy_src = LOG;
                lazy_dst = logits + row0 * n_vocab;
                lazy_n   = n_out;
                lazy_on  = true;
            }
        }
        static const bool tap_fused = [] { const char * e = std::getenv("IKF_TAP_FUSED_SYNC"); return !e || std::atoi(e) != 0; }();
        static const bool step_timing = [] { const char * e = std::getenv("DSPARK_STEP_TIMING"); return e && std::atoi(e) != 0; }();
        const bool have_taps = taps && !taps->ids.empty() && rows;
        const auto t_sync0 = step_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
        bool taps_staged = false;
        if (have_taps && tap_fused) {
            // tap export copies ride in the same stream segment as the logits readback: one sync for both
            if (!issue_taps(*taps, rows, Tc, taps_staged)) return false;
        }
        // IKF_GPU_ARGMAX, graphed batch, no taps: nothing host-side is read here (ids and logits are copied by event or
        // on request), so the batch is not drained; every later host read of device data is stream-ordered.
        const bool no_drain = gpu_argmax && graphed && n_out > 0 && !have_taps;
        if (!no_drain && api.stream_sync(st) != 0) return false;
        const auto t_sync1 = step_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
        if (have_taps) {
            if (tap_fused ? !finish_taps(*taps, rows, Tc, taps_staged) : !write_taps(*taps, rows, Tc)) return false;
        }
        if (step_timing) {
            const auto t_end = std::chrono::steady_clock::now();
            auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
                return std::chrono::duration<double, std::milli>(b - a).count();
            };
            fprintf(stderr, "DSPARK_STEP_TIMING engine Tc=%d n_out=%d taps=%d fused=%d | enqueue_to_sync_done_ms=%.3f (stream_sync=%.3f) tap_post_ms=%.3f\n",
                    Tc, n_out, have_taps ? (int) taps->ids.size() : 0, (int) tap_fused,
                    ms(t_chunk0, t_sync1), ms(t_sync0, t_sync1), ms(t_sync1, t_end));
        }

        for (int g = 0; g < nseg; ++g) {
            Seq & q = sq[tseq[seg0[g]]];
            const int n = seg0[g + 1] - seg0[g];
            q.step_start = q.n_past;
            q.step_len = rec_steps ? n : 0;
            q.n_past += n;
            q.hist.insert(q.hist.end(), tok + seg0[g], tok + seg0[g + 1]);
            if (q.ends.empty() || q.ends.back() != q.n_past) q.ends.push_back(q.n_past);
            save_snap(tseq[seg0[g]], n > 1);
        }
        return true;
    }

    // ---- IKF_GPU_ARGMAX / IKF_PIPE ----

    // Copies the held logit rows (lazy_src) to the caller's buffer on request. Synchronous (kind 1) on the stream.
    bool materialize() {
        if (!lazy_on) return true;
        lazy_on = false;
        return api.memcpy(lazy_dst, lazy_src, (size_t) lazy_n * V * sizeof(float), 1, st) == 0;
    }

    // Drops the pending lookahead step (IKF_PIPE). Its KV rows lie at positions >= n_past: they are masked for every
    // query of the committed length and overwritten by the next real step. Its conv update is undone from conv_pre,
    // the state before the lookahead was enqueued (which is the state at n_past).
    void pipe_undo() {
        if (!pipe_pend) return;
        api.memcpy(conv_of(0), conv_pre, conv_seq * sizeof(float), 2, st);
        pipe_pend = false;
    }

    // One T = 1 step of sequence 0 at position pos, enqueued without a host sync. fed: the input token is the device
    // TOK (the argmax of the previous step, written in stream order), so only POS is uploaded; otherwise tok is
    // uploaded with the MS table. The step's greedy id goes to ids_ring[(pos & 1) * IKF_MAX_CHUNK] and its logit row
    // is LOG of the same parity (LOG0 / LOG1), so the lookahead never overwrites the row of the step being sampled.
    bool t1_launch(int pos, int32_t tok, bool fed) {
        const int par = pos & 1;
        const size_t slot_n = (size_t) 3 * IKF_MS_T + 2 * IKF_MAX_CHUNK;   // MS | TOK | POS: the device block's layout
        int32_t * sl = pipe_stage + (size_t) par * slot_n;
        if (ev_h2d[par] && api.ev_sync(ev_h2d[par]) != 0) return false;   // this slot's previous upload has run
        if (!fed) {
            sl[0] = 0; sl[IKF_MS_T] = 0; sl[2 * IKF_MS_T] = 1;           // one segment of one token, sequence 0
            sl[3 * IKF_MS_T] = tok;
        }
        sl[3 * IKF_MS_T + IKF_MAX_CHUNK] = pos;
        if (fed) {
            if (api.memcpy(POS, sl + 3 * IKF_MS_T + IKF_MAX_CHUNK, sizeof(int32_t), 0, st) != 0) return false;
        } else {
            if (api.memcpy(MS, sl, (3 * IKF_MS_T + IKF_MAX_CHUNK + 1) * sizeof(int32_t), 0, st) != 0) return false;
        }
        if (!api.ev_record(ev_h2d[par], st)) return false;
        LOG = par ? LOG1 : LOG0;
        if (!run_graphed(1, 1)) return false;
        // greedy id of the row, and the device feed of the next step (TOK[0]: the graph has already read its input)
        if (!api.argmax_rows(LOG, 1, V, IDS, TOK, st)) return false;
        if (api.memcpy(ids_ring + (size_t) par * IKF_MAX_CHUNK, IDS, sizeof(int32_t), 3, st) != 0) return false;
        return api.ev_record(ev_ids[par], st);
    }

    // IKF_PIPE: one decode call of sequence 0 at position pos (== n_past) with input x; its logits are row out_row.
    // A pending lookahead step is kept when x is the greedy id of the last committed step (the device fed it); otherwise
    // it is undone and the step relaunched with x. The step is then committed (host bookkeeping as run_chunk), and the
    // next step is enqueued with the device argmax as its input before this call returns.
    bool pipe_t1(int pos, int32_t x, int64_t out_row, float * logits, int64_t n_vocab_) {
        bool fed = false;
        if (pipe_pend) {
            const int hp = (pos - 1) & 1;   // the committed step (pos - 1)
            if (api.ev_sync(ev_ids[hp]) != 0) return false;
            const int32_t prev = ids_ring[(size_t) hp * IKF_MAX_CHUNK];
            if (prev == x) {
                fed = true;
                pipe_miss = 0;
            } else {
                // a sampled (non-greedy) stream misses every time and would pay two steps per token: after a run of
                // misses the pipeline turns off for this engine (the logits path is exact without it)
                pipe_undo();
                if (++pipe_miss >= 8) {
                    pipe_on = false;
                    LLAMA_LOG_INFO("%s: IKF_PIPE off: %d consecutive lookahead misses (sampled output)\n", __func__, pipe_miss);
                }
            }
        }
        cur_seq   = 0;
        cur_multi = false;
        cur_segall = false;
        rec_steps = false;
        if (!fed && !t1_launch(pos, x, false)) return false;
        // commit the step at pos (its input is x)
        Seq & q = sq[0];
        q.step_start = q.n_past;
        q.step_len   = 0;
        q.n_past    += 1;
        q.hist.push_back(x);
        if (q.ends.empty() || q.ends.back() != q.n_past) q.ends.push_back(q.n_past);
        save_snap(0, false);
        pipe_pend = false;
        // outputs of the committed step: its id (argmax_row) and its logits (lazy, from its parity's LOG row)
        const int par = pos & 1;
        ids_half = par;
        ids_row0 = out_row;
        ids_n    = 1;
        lazy_src = par ? LOG1 : LOG0;
        lazy_dst = logits + out_row * n_vocab_;
        lazy_n   = 1;
        lazy_on  = true;
        // lookahead: the conv state before it is the state now (after pos); its input is the device argmax of pos
        if (pipe_on && pos + 1 < n_ctx) {
            if (api.memcpy(conv_pre, conv_of(0), conv_seq * sizeof(float), 2, st) != 0) return false;
            if (!t1_launch(pos + 1, 0, true)) return false;
            pipe_pend = true;
        }
        return true;
    }

    // Conv history snapshot of sequence s at its current length. Decode-step ends go to the SN_DEC ring, prefill-chunk
    // ends to the SN_CHK ring (a 512-token chunk end is otherwise evicted by the next 16 decode steps).
    void save_snap(int s, bool is_chunk) {
        Seq & q = sq[s];
        int idx;
        if (is_chunk) {
            idx = SN_DEC + q.chk_next;
            q.chk_next = (q.chk_next + 1) % SN_CHK;
        } else {
            idx = q.dec_next;
            q.dec_next = (q.dec_next + 1) % SN_DEC;
        }
        q.snap_pos[idx] = q.n_past;
        api.memcpy(snap_of(s, idx), conv_of(s), conv_seq * sizeof(float), 2, st);
    }

    void reset_seq(int s) {
        Seq & q = sq[s];
        q.n_past = 0;
        q.hist.clear();
        q.ends.clear();
        for (int i = 0; i < SN_DEC + SN_CHK; ++i) q.snap_pos[i] = -1;
        q.step_len = 0;
        if (conv_all) api.memset(conv_of(s), 0, conv_seq * sizeof(float), st);
    }

    void reset_state() {
        pipe_pend = false;   // the reset below rewrites the conv state; the lookahead is dropped with it
        lazy_on   = false;
        ids_n     = 0;
        for (int s = 0; s < n_seq; ++s) reset_seq(s);
        api.stream_sync(st);
    }

    // Records the conv history after each token of the batch for one conv site of visit slot (T <= n_tok, ms table).
    // Called before the op that updates that site's history; x is the site's input [T][ld].
    // K and V sites of one visit (same C, slot) in one launch (IKF_CONV_STEPS1=1).
    bool rec_conv2(int slot, const float * x0, const float * x1, int C, const float * lconv, int T) {
        return api.conv_steps2(x0, x1, C, C, nconv, lconv, conv_seq, steps_all + (size_t) slot * conv_elems,
                               (size_t) n_tok * conv_seq, conv_seq, MS, T, st);
    }

    bool rec_conv(int slot, const float * x, int ld, int C, int ch_off, const float * lconv, int T) {
        return api.conv_steps(x, ld, C, ch_off, nconv, lconv, conv_seq, steps_all + (size_t) slot * conv_elems,
                              (size_t) n_tok * conv_seq, conv_seq, MS, T, st);
    }

    // Fast path: p inside the last recorded batch of s, and the SWA rings still hold [p - n_swa + 1, p) (the same
    // check as rewind_replay: n_past - p <= swa_slack). KV rows >= p are overwritten by later tokens, as on replay.
    bool fast_ok(int s, int32_t p) const {
        const Seq & q = sq[s];
        return fast_rw && q.step_len >= 2 && p > q.step_start && p <= q.step_start + q.step_len &&
               (int64_t) q.n_past - p <= swa_slack;
    }

    // Conv state after p tokens of the last batch of s: one copy of the recorded step. No replay, no KV work.
    bool rewind_fast(int s, int32_t p) {
        Seq & q = sq[s];
        static const bool step_timing = [] { const char * e = std::getenv("DSPARK_STEP_TIMING"); return e && std::atoi(e) != 0; }();
        const auto t0 = std::chrono::steady_clock::now();
        const int32_t N = q.n_past;
        if (api.memcpy(conv_of(s), step_of(s, p - q.step_start), conv_seq * sizeof(float), 2, st) != 0) return false;
        q.n_past = p;
        q.hist.resize(p);
        while (!q.ends.empty() && q.ends.back() > p) q.ends.pop_back();
        if (q.ends.empty() || q.ends.back() != p) q.ends.push_back(p);
        for (int i = 0; i < SN_DEC + SN_CHK; ++i) {
            if (q.snap_pos[i] > p) q.snap_pos[i] = -1;
        }
        save_snap(s, false);
        if (step_timing) {
            if (api.stream_sync(st) != 0) return false;
            const double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            fprintf(stderr, "DSPARK_STEP_TIMING engine rewind_fast seq=%d %d->%d dt=%.3f\n", s, (int) N, (int) p, dt);
        }
        return true;
    }

    // IKF_REWIND_CHECK: runs the fast path and the replay from the same state, prints how far their conv states differ,
    // and keeps the replay result (the reference behaviour).
    bool rewind_checked(int s, int32_t p) {
        const size_t cb = conv_seq * sizeof(float);
        const Seq saved = sq[s];
        if (api.memcpy(chk_conv, conv_of(s), cb, 2, st) != 0 ||
            api.memcpy(chk_snap, snap_of(s, 0), (SN_DEC + SN_CHK) * cb, 2, st) != 0) {
            return false;
        }
        if (!rewind_fast(s, p)) return false;
        if (api.memcpy(chk_fast, conv_of(s), cb, 2, st) != 0) return false;
        sq[s] = saved;
        if (api.memcpy(conv_of(s), chk_conv, cb, 2, st) != 0 ||
            api.memcpy(snap_of(s, 0), chk_snap, (SN_DEC + SN_CHK) * cb, 2, st) != 0) {
            return false;
        }
        const bool ok = rewind_replay(s, p);
        std::vector<float> hf(conv_seq), hr(conv_seq);
        if (api.stream_sync(st) != 0 || api.memcpy(hf.data(), chk_fast, cb, 1, st) != 0 ||
            api.memcpy(hr.data(), conv_of(s), cb, 1, st) != 0 || api.stream_sync(st) != 0) {
            return false;
        }
        double max_abs = 0.0;
        size_t n_bit = 0;
        for (size_t i = 0; i < conv_seq; ++i) {
            if (std::memcmp(&hf[i], &hr[i], sizeof(float)) != 0) n_bit++;
            max_abs = std::max(max_abs, (double) std::fabs(hf[i] - hr[i]));
        }
        fprintf(stderr, "IKF_REWIND_CHECK seq=%d %d->%d step=%d max_abs_diff=%.9g bit_diff=%zu of %zu\n", s, (int) saved.n_past,
                (int) p, (int) (p - saved.step_start), max_abs, n_bit, conv_seq);
        return ok;
    }

    bool rewind(int s, int32_t p) {
        pipe_undo();   // IKF_PIPE: a pending lookahead step is not part of the committed state
        if (p >= 0 && p < sq[s].n_past && fast_ok(s, p)) {
            return fast_chk ? rewind_checked(s, p) : rewind_fast(s, p);
        }
        return rewind_replay(s, p);
    }

    // Exact rewind of sequence s to p (0 <= p < n_past). Picks the largest snapshot at q <= p that the SWA rings still
    // cover (n_past - q <= swa_slack; q = 0 is the zero state and always valid), restores its conv history, and replays
    // the recorded batch boundaries in (q, p] with the same kernel path and T as the original run.
    bool rewind_replay(int s, int32_t p) {
        Seq & sqs = sq[s];
        const int32_t N = sqs.n_past;
        if (p < 0 || p > N) return false;
        if (p == N) return true;

        int32_t q = 0;
        int qi = -1;
        for (int i = 0; i < SN_DEC + SN_CHK; ++i) {
            const int32_t c = sqs.snap_pos[i];
            if (c > 0 && c <= p && c > q && (int64_t) N - c <= swa_slack) {
                q = c;
                qi = i;
            }
        }
        if (qi >= 0) {
            api.memcpy(conv_of(s), snap_of(s, qi), conv_seq * sizeof(float), 2, st);
        } else {
            api.memset(conv_of(s), 0, conv_seq * sizeof(float), st);
        }
        if (p > 0 && qi >= 0) {
            LLAMA_LOG_DEBUG("%s: inkling fast rewind seq %d %d -> %d: conv snapshot at %d, replaying %d tokens\n", __func__, s, N, p, q, p - q);
        } else if (p > 0) {
            LLAMA_LOG_INFO("%s: inkling fast rewind seq %d %d -> %d: no usable snapshot, full re-prefill of %d tokens\n", __func__, s, N, p, p);
        }

        // the replay tokens and the recorded boundaries in (q, p]; everything after q is discarded
        std::vector<int32_t> tail(sqs.hist.begin() + q, sqs.hist.begin() + p);
        std::vector<int32_t> bnd;
        for (int32_t e : sqs.ends) {
            if (e > q && e < p) bnd.push_back(e);
        }
        bnd.push_back(p);
        for (int i = 0; i < SN_DEC + SN_CHK; ++i) {
            if (sqs.snap_pos[i] > q) sqs.snap_pos[i] = -1;
        }
        sqs.hist.resize(q);
        while (!sqs.ends.empty() && sqs.ends.back() > q) sqs.ends.pop_back();
        sqs.n_past = q;

        std::vector<int32_t> tseq((size_t) IKF_MAX_CHUNK, s);
        int32_t start = q;
        for (int32_t e : bnd) {
            while (start < e) {
                const int Tc = std::min<int>(chunk, e - start);
                if (!run_chunk(tail.data() + (start - q), tseq.data(), Tc, {}, nullptr, 0, 0)) return false;
                start += Tc;
            }
        }
        return sq[s].n_past == p;
    }

    // ---- state blob ----
    bool host_get(void * dst_host, const void * src_dev, size_t n) {
        return api.memcpy(dst_host, src_dev, n, 1, st) == 0 && api.stream_sync(st) == 0;
    }
};

// ---- create / methods ----

std::unique_ptr<llama_inkling_fast> llama_inkling_fast::create(const llama_model & model, uint32_t n_ctx, uint32_t n_batch,
                                                               uint32_t n_seq) {
    (void) n_batch;
    const char * env = std::getenv("RDNA4_INKLING_FAST");
    if (!env || std::strcmp(env, "1") != 0) {
        return nullptr;
    }
    if (model.arch != LLM_ARCH_INKLING2_LOOP) {
        return nullptr;   // e.g. the DSpark drafter context: not an error
    }
    auto fail = [&](const char * why) {
        LLAMA_LOG_ERROR("%s: inkling fast path disabled: %s\n", __func__, why);
        return std::unique_ptr<llama_inkling_fast>();
    };

    if (!model.tok_embd || !model.tok_embd->buffer) {
        return fail("token embedding is not loaded");
    }
    if (!model.output || !model.output->buffer) {
        return fail("output head is not loaded");
    }
    // token_embd is allowed on the host (handled by a CPU row gather); a host lm head needs its ML8 copy
    const ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(model.output->buffer);
    const bool host_head = ggml_backend_buft_is_host(buft);
    const char * e_h8 = std::getenv("IKF_HEAD_ML8");
    if (host_head && (!e_h8 || std::atoi(e_h8) == 0)) {
        return fail("output.weight on the host needs IKF_HEAD_ML8=1");
    }
    // the device comes from the lm head, or from output_norm (a device tensor) when the head is on the host
    const ggml_tensor * dev_w = host_head ? model.output_norm : model.output;
    if (!dev_w || !dev_w->buffer) {
        return fail("no device weight to take the backend from");
    }
    const ggml_backend_buffer_type_t dbuft = ggml_backend_buffer_get_type(dev_w->buffer);
    if (ggml_backend_buft_is_host(dbuft)) {
        return fail("weights are on the host");
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(dbuft);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (!reg) {
        return fail("no backend registry for the weight device");
    }

    std::unique_ptr<llama_inkling_fast> self(new llama_inkling_fast());
    self->p.reset(new impl());
    impl & s = *self->p;
    s.model = &model;
    s.reg = reg;
    s.head_host = host_head;

    auto get = [&](const char * name) { return ggml_backend_reg_get_proc_address(reg, name); };
#define IKF_BIND(field, type, name)                                  \
    do {                                                             \
        void * fp = get(name);                                       \
        if (!fp) return fail("kernel missing: " name);               \
        s.api.field = sym<type>(fp);                                 \
    } while (0)
    IKF_BIND(gemv_multi, bool (*)(const ikf_seg *, int, int, void *), "ikf_gemv_multi");
    IKF_BIND(gemm_bf16, bool (*)(const void *, int, int, const float *, int, float *, int, int, int, void *, size_t, void *), "ikf_gemm_bf16");
    if (void * fp = get("ikf_cvt_bf16")) s.api.cvt_bf16 = sym<bool (*)(const float *, int, int, int, uint16_t *, void *)>(fp);
    if (void * fp = get("rfp_rec_begin")) s.api.rec_begin = sym<bool (*)(void)>(fp);
    if (void * fp = get("rfp_rec_end")) s.api.rec_end = sym<void * (*)(void)>(fp);
    if (void * fp = get("rfp_prog_free")) s.api.prog_free = sym<void (*)(void *)>(fp);
    if (void * fp = get("ikf_prog_launch")) s.api.prog_launch = sym<bool (*)(void *, void *)>(fp);
    if (void * fp = get("rfp_rec_begin_seg")) s.api.seg_rec_begin = sym<bool (*)(bool (*)(const void *, void *))>(fp);
    if (void * fp = get("rfp_rec_begin_replay")) s.api.seg_replay_begin = sym<bool (*)(const void *, bool (*)(const void *, void *))>(fp);
    if (void * fp = get("rfp_rec_seg_flush")) s.api.seg_flush = sym<bool (*)(void *)>(fp);
    if (void * fp = get("rfp_rec_end_seg")) s.api.seg_rec_end = sym<void * (*)(void)>(fp);
    if (void * fp = get("rfp_rec_end_replay")) s.api.seg_replay_end = sym<bool (*)(void)>(fp);
    if (void * fp = get("rfp_seglist_free")) s.api.seg_list_free = sym<void (*)(void *)>(fp);
    if (void * fp = get("ikf_light_launch")) s.api.light_launch = sym<bool (*)(const void *, void *)>(fp);
    if (void * fp = get("ikf_seg_pre")) s.api.seg_pre = sym<bool (*)(void *)>(fp);
    if (void * fp = get("ikf_seg_post")) s.api.seg_post = sym<void (*)(void *)>(fp);
    if (void * fp = get("ikf_qkv_prep")) s.api.qkv_prep = sym<int (*)(const ikf_seg *, int, const int *, const int *, int, const ikf_attn_prep_args *, void *)>(fp);
    if (void * fp = get("rfp_gemv_wmma")) s.api.gemv_wmma = sym<bool (*)(const ikf_seg *, int, int, void *)>(fp);
    if (void * fp = get("ikf_moe_dedup")) s.api.moe_dedup = sym<bool (*)(int, const uint8_t * const *, const uint8_t * const *, const float *, const float *, int, int, int, float, float, float *, float *, int, int, void *)>(fp);
    if (void * fp = get("ikf_moe_wmma")) s.api.moe_wmma = sym<bool (*)(int, const uint8_t * const *, const uint8_t * const *, const float *, const float *, int, int, int, float, float, float *, int, int, void *)>(fp);
    if (void * fp = get("ikf_ml8_repack")) s.api.ml8_repack = sym<bool (*)(void *, int, int, void *, void *)>(fp);
    if (void * fp = get("ikf_expert_prefetch")) s.api.pf_prefetch = sym<bool (*)(const int32_t *, int, int, int, int, int, const uint8_t *, int64_t, int64_t, const uint8_t *, int64_t, int64_t, unsigned *, int, void *)>(fp);
    if (void * fp = get("ikf_event_new")) s.api.ev_new = sym<void * (*)(void)>(fp);
    if (void * fp = get("ikf_event_free")) s.api.ev_free = sym<void (*)(void *)>(fp);
    if (void * fp = get("ikf_event_record")) s.api.ev_record = sym<bool (*)(void *, void *)>(fp);
    if (void * fp = get("ikf_event_wait")) s.api.ev_wait = sym<bool (*)(void *, void *)>(fp);
    if (void * fp = get("ikf_argmax_rows")) s.api.argmax_rows = sym<bool (*)(const float *, int, int, int32_t *, int32_t *, void *)>(fp);
    if (void * fp = get("ikf_rt_event_sync")) s.api.ev_sync = sym<int (*)(void *)>(fp);
    if (void * fp = get("ikf_ml8_to_bf16")) s.api.ml8_to_bf16 = sym<bool (*)(const void *, int, int, uint16_t *, void *)>(fp);
    if (void * fp = get("ikf_ml8_quantize_bf16")) s.api.ml8_quantize = sym<bool (*)(const void *, int, int, void *, void *)>(fp);
    if (void * fp = get("ikf_gemm_bf16_x16")) s.api.gemm_bf16_x16 = sym<bool (*)(const void *, int, int, const uint16_t *, int, float *, int, int, int, void *)>(fp);
    IKF_BIND(gemm_ws, size_t (*)(int, int, int), "ikf_gemm_ws_bytes");
    IKF_BIND(mix_rms, bool (*)(const float * const *, int, const float *, int, float * const *, float * const *, const float * const *, float, int, int, void *), "ikf_mix_rms");
    IKF_BIND(loop_messages, bool (*)(const float * const *, int, const float * const *, int, float *, int, int, void *), "ikf_loop_messages");
    IKF_BIND(ctrl_pair, bool (*)(const float *, const float *, float *, int, int, void *), "ikf_ctrl_pair");
    IKF_BIND(ctrl_blend, bool (*)(const float *, const float *, const float *, const float *, float *, const float *, float *, float, int, int, void *), "ikf_ctrl_blend");
    IKF_BIND(mix_pair, bool (*)(const float * const *, int, const float *, int, const float *, float * const *, float *, int, int, void *), "ikf_mix_pair");
    IKF_BIND(post_mix, bool (*)(const float *, const float *, float *, int, int, int, const float *, float *, float *, const float * const *, int, const float *, int, const float *, float * const *, float * const *, const float * const *, float *, float, const int32_t *, size_t, int, int, void *), "ikf_post_mix_ms");
    if (void * fp = get("ikf_wo_post_mix")) s.api.wo_post_mix = sym<int (*)(const ikf_seg *, int, const float *, const float *, float *, int, int, int, const float *, float *, float *, const float * const *, int, const float *, int, const float *, float * const *, float * const *, const float * const *, float *, float, const int32_t *, size_t, int, int, float *, size_t, size_t, void *)>(fp);   // IKF_WO_PMA (optional)
    if (void * fp = get("ikf_post_mix_cs")) s.api.post_mix_cs = sym<bool (*)(const float *, const float *, float *, int, int, int, const float *, float *, float *, const float * const *, int, const float *, int, const float *, float * const *, float * const *, const float * const *, float *, float, const int32_t *, size_t, int, int, float *, size_t, size_t, void *)>(fp);   // IKF_CONV_FOLD (optional)
    IKF_BIND(ctrl_blend3, bool (*)(const float *, const float *, const float *, const float *, float *, const float * const *, float *, float, int, int, void *), "ikf_ctrl_blend3");
    IKF_BIND(router, bool (*)(const float *, const float *, float *, const float *, int, int, float, int32_t *, float *, const uint8_t *, int64_t, const uint8_t *, int64_t, const uint8_t **, const uint8_t **, int, int, void *), "ikf_router");
    IKF_BIND(attn_prep, bool (*)(const ikf_attn_prep_args *, int, void *), "ikf_attn_prep");
    IKF_BIND(post_conv, bool (*)(const float *, const float *, float *, int, int, int, const float *, float *, const int32_t *, size_t, int, int, void *), "ikf_post_conv_ms");
    if (void * fp = get("ikf_conv_steps")) s.api.conv_steps = sym<bool (*)(const float *, int, int, int, int, const float *, size_t, float *, size_t, size_t, const int32_t *, int, void *)>(fp);
    if (void * fp = get("ikf_conv_steps2")) s.api.conv_steps2 = sym<bool (*)(const float *, const float *, int, int, int, const float *, size_t, float *, size_t, size_t, const int32_t *, int, void *)>(fp);
    if (void * fp = get("ikf_ctrl_fused2")) s.api.ctrl_fused2 = sym<bool (*)(int, const float *, const float *, const float *, float *, float *, float *, const float * const *, const void * const *, const void * const *, const void * const *, int, const float *, float *, int64_t, float, int, int, int, void *)>(fp);
    if (void * fp = get("ikf_ctrl_fused")) s.api.ctrl_fused = sym<bool (*)(int, const float *, const float *, const float *, float *, float *, float *, const float * const *, const void * const *, const void * const *, const void * const *, int, const float *, float *, int64_t, float, int, int, int, void *)>(fp);
    IKF_BIND(route, bool (*)(const float *, const float *, int, int, float, int32_t *, float *, const uint8_t *, int64_t, const uint8_t *, int64_t, const uint8_t **, const uint8_t **, int, void *), "ikf_route");
    IKF_BIND(softcap, bool (*)(float *, int, int, float, int, void *), "ikf_softcap");
    IKF_BIND(attn, bool (*)(const ikf_attn_args *, int, int, void *), "ikf_attn");
    IKF_BIND(attn_ws, size_t (*)(int, int, int, int), "ikf_attn_ws_bytes");
    IKF_BIND(kv_init, bool (*)(int, int, int, int), "ikf_kv_init");
    IKF_BIND(kv_lut, const uint8_t * (*)(int, int), "ikf_kv_lut");
    IKF_BIND(moe_gate_up, bool (*)(int, const uint8_t * const *, const float *, const float *, int, int, int, float, float, float *, int, void *), "ikf_moe_gate_up");
    IKF_BIND(moe_down, bool (*)(int, const uint8_t * const *, const float *, int, int, int, float *, int, int, void *), "ikf_moe_down");
    IKF_BIND(moe_grouped, bool (*)(int, const uint8_t * const *, const uint8_t * const *, const float *, const float *, int, int, int, float, float, float *, float *, int, int, void *), "ikf_moe_grouped");
    {
        const char * kvenv = std::getenv("IKF_KV");
        if (kvenv && std::strcmp(kvenv, "bf16") == 0) {
            s.kv_fmt = IKF_KV_BF16;
        } else if (!kvenv || !*kvenv || std::strcmp(kvenv, "ml8_4") == 0) {
            s.kv_fmt = IKF_KV_ML8_4;
        } else {
            return fail("IKF_KV must be ml8_4 (default) or bf16");
        }
        const char * scenv = std::getenv("IKF_KV_SCALES");
        if (!scenv || !*scenv || std::strcmp(scenv, "2") == 0) {
            s.kv_sc = 2;      // one fp16 scale per 128-value kv head: 164-B blocks, 656-B rows
        } else if (std::strcmp(scenv, "1") == 0) {
            s.kv_sc = 1;      // legacy: one fp16 scale per 256 values: 162-B blocks, 648-B rows
        } else {
            return fail("IKF_KV_SCALES must be 2 (default) or 1");
        }
    }
    IKF_BIND(embed_norm, bool (*)(const void *, const int32_t *, const float *, float *, int, int, float, void *), "ikf_embed_norm");
    IKF_BIND(rmsnorm, bool (*)(const float *, const float *, float *, int, int, float, void *), "ikf_rmsnorm");
    if (void * fp = get("ikf_rmsnorm_cp")) s.api.rmsnorm_cp = sym<bool (*)(const float *, const float *, float *, int, int, float, float *, void *)>(fp);
    IKF_BIND(gather, bool (*)(const float *, const int32_t *, float *, int, int, void *), "ikf_gather_rows");
    IKF_BIND(situ, bool (*)(const float *, const float *, float *, int64_t, int, float, float, void *), "ikf_situ");
    IKF_BIND(moe_combine, bool (*)(const float *, float *, int, int, int, int, void *), "ikf_moe_combine");
    if (void * fp = get("rfp_moe_defer_next")) s.api.moe_defer = sym<bool (*)(int)>(fp);
    if (void * fp = get("rfp_moe_flush_combine")) s.api.moe_flush = sym<bool (*)(void)>(fp);
    IKF_BIND(rt_malloc, void * (*)(size_t), "ikf_rt_malloc");
    if (void * fp = get("ikf_rt_mem_info")) s.api.mem_info = sym<void (*)(size_t *, size_t *)>(fp);
    IKF_BIND(rt_free, void (*)(void *), "ikf_rt_free");
    IKF_BIND(rt_host_malloc, void * (*)(size_t), "ikf_rt_host_malloc");
    IKF_BIND(rt_host_free, void (*)(void *), "ikf_rt_host_free");
    IKF_BIND(stream_create, void * (*)(void), "ikf_rt_stream_create");
    IKF_BIND(stream_destroy, void (*)(void *), "ikf_rt_stream_destroy");
    IKF_BIND(stream_sync, int (*)(void *), "ikf_rt_stream_sync");
    IKF_BIND(memcpy, int (*)(void *, const void *, size_t, int, void *), "ikf_rt_memcpy");
    if (void * fp = get("ikf_rt_memcpy2d")) s.api.memcpy2d = sym<int (*)(void *, size_t, const void *, size_t, size_t, size_t, void *)>(fp);
    IKF_BIND(memset, int (*)(void *, int, size_t, void *), "ikf_rt_memset");
    IKF_BIND(graph_begin, int (*)(void *), "ikf_rt_graph_begin");
    IKF_BIND(graph_end, void * (*)(void *), "ikf_rt_graph_end");
    IKF_BIND(graph_launch, int (*)(void *, void *), "ikf_rt_graph_launch");
    IKF_BIND(graph_free, void (*)(void *), "ikf_rt_graph_free");
    IKF_BIND(radiance_moe, bool (*)(const float *, int64_t, int64_t, bool, const int *, int, int, int, const void *, int64_t, const float *, float *, int, int, void *, size_t, void *), "rdna4_gemm_nvfp4_radiance_moe");
    IKF_BIND(radiance_ws, size_t (*)(int, int, int, int, int, int), "rdna4_nvfp4_radiance_moe_ws_bytes");
    IKF_BIND(ml8_moe, bool (*)(const float *, int64_t, int64_t, bool, const int *, int, int, int, const void *, int64_t, const float *, float *, int, int, void *, size_t, void *), "rdna4_gemm_ml8fp8_moe");
    // optional: LDS-tiled prefill MoE kernels (used for T > IKF_MOE_PF_T, default 128)
    if (void * fp = get("rdna4_gemm_nvfp4_radiance_moe_prefill")) s.api.radiance_moe_pf = sym<bool (*)(const float *, int64_t, int64_t, bool, const int *, int, int, int, const void *, int64_t, const float *, float *, int, int, void *, size_t, void *)>(fp);
    if (void * fp = get("rdna4_gemm_ml8fp8_moe_prefill")) s.api.ml8_moe_pf = sym<bool (*)(const float *, int64_t, int64_t, bool, const int *, int, int, int, const void *, int64_t, const float *, float *, int, int, void *, size_t, void *)>(fp);
    IKF_BIND(ml8_ws, size_t (*)(int, int, int, int, int, int), "rdna4_ml8fp8_moe_ws_bytes");
#undef IKF_BIND

    if (ikf_mem_log()) {
        size_t fr = 0, dt = 0;
        if (s.api.mem_info) s.api.mem_info(&fr, &dt);
        LLAMA_LOG_WARN("IKF_MEM engine init start: free %.1f MiB\n", (double) fr / (1024.0 * 1024.0));
    }

    // ---- model checks and layer table ----
    const auto & hp = model.hparams;
    const auto & m  = static_cast<const llama_model_inkling2_loop &>(model);

    auto need_f32 = [&](const ggml_tensor * t, const char * what, int il) {
        if (!t || t->type != GGML_TYPE_F32) {
            LLAMA_LOG_ERROR("%s: inkling fast path needs F32 %s (layer %d)\n", __func__, what, il);
            return false;
        }
        return true;
    };
    auto need_dense = [&](const ggml_tensor * t, const char * what, int il) {
        if (!t || (t->type != GGML_TYPE_BF16 && t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_ML8_FP8)) {
            LLAMA_LOG_ERROR("%s: inkling fast path needs BF16/F32 %s (layer %d)\n", __func__, what, il);
            return false;
        }
        return true;
    };

    s.D           = (int) hp.n_embd;
    s.V           = (int) hp.n_vocab_unpadded;
    s.n_slot      = (int) hp.n_layer();
    s.n_phys      = (int) m.n_phys;
    s.start       = (int) m.core_start;
    s.end         = (int) m.core_end;
    s.n_passes    = (int) m.n_passes;
    s.len         = s.end - s.start;
    s.n_ctx       = (int) n_ctx;
    if (n_seq < 1 || n_seq > (uint32_t) IKF_MAX_SEQ) {
        LLAMA_LOG_WARN("%s: inkling fast path serves 1..%d sequences (asked %u); disabled\n", __func__, IKF_MAX_SEQ, n_seq);
        return nullptr;
    }
    s.n_seq       = (int) n_seq;
    s.block       = (int) hp.attn_res_block_size;
    s.n_swa       = (int) hp.n_swa;
    s.nconv       = (int) hp.n_shortconv_l_cache;
    s.nsconv      = (int) hp.n_sconv_channels;
    s.n_extent_full = (int) hp.n_relative_extent;
    s.n_expert    = (int) hp.n_expert;
    s.gate_rank   = (int) m.gate_rank;
    s.eps         = hp.f_norm_rms_eps;
    s.qk_clip     = hp.f_qk_clip;
    s.rel_clip    = hp.f_relative_clip;
    s.log_alpha   = hp.f_log_scale_alpha;
    s.log_floor   = (int) hp.n_log_scale_floor;
    s.situ_beta   = hp.situ_beta;
    s.situ_lb     = hp.situ_linear_beta;
    s.softcap     = hp.f_final_logit_softcapping;
    s.w_scale     = hp.expert_weights_scale;

    if (s.start <= 0 || s.end <= s.start || s.n_passes < 1 || s.len <= 0 || s.n_slot < s.n_phys || s.len > 64) {
        return fail("unsupported loop layout");
    }
    if (s.nconv < 2 || s.block <= 0 || s.n_swa <= 0 || s.n_ctx <= 0 || s.D <= 0) {
        return fail("unsupported model dimensions");
    }

    // IKF_CHUNK=n: prefill chunk (clamped to 64..IKF_MAX_CHUNK, rounded down to a multiple of 32). Unset = IKF_MAX_CHUNK.
    if (const char * e_ck = std::getenv("IKF_CHUNK")) {
        s.chunk = std::min(std::max(std::atoi(e_ck), 64), IKF_MAX_CHUNK) / 32 * 32;
        LLAMA_LOG_INFO("%s: IKF_CHUNK=%d\n", __func__, s.chunk);
    }

    s.loops.assign(m.loop_layers.begin(), m.loop_layers.end());
    s.L.resize(s.n_slot);
    for (int il = 0; il < s.n_slot; ++il) {
        const llama_layer & ll = model.layers[il];
        impl::Layer & l = s.L[il];
        l.swa = hp.is_swa(il);
        l.n_head = (int) hp.n_head(il);
        l.n_head_kv = (int) hp.n_head_kv(il);
        l.hd = (int) hp.n_embd_head_k(il);
        l.nk = l.hd * l.n_head_kv;
        l.n_rel = (int) hp.n_relative;
        l.k = (int) hp.n_expert_used(il);
        l.F = (int) (ll.ffn_gate_up_exps ? ll.ffn_gate_up_exps->ne[1] / 2 : 0);

        if (!need_dense(ll.wq, "attn_q", il) || !need_dense(ll.wk, "attn_k", il) || !need_dense(ll.wv, "attn_v", il) ||
            !need_dense(ll.wo, "attn_out", il) || !need_dense(ll.wqkv_gate, "attn_gate", il) ||
            !need_dense(ll.attn_rel, "attn_rel", il) || !need_dense(ll.attn_sink_proj, "attn_sink", il)) {
            return fail("unsupported dense weight type");
        }
        l.wq = impl::wt(ll.wq); l.wk = impl::wt(ll.wk); l.wv = impl::wt(ll.wv); l.wo = impl::wt(ll.wo);
        l.wqkv_gate = impl::wt(ll.wqkv_gate); l.attn_rel = impl::wt(ll.attn_rel);
        l.attn_sink_proj = impl::wt(ll.attn_sink_proj);
        l.attn_rel_bias = ll.attn_rel_bias; l.attn_rel_clip = ll.attn_rel_clip; l.attn_q_clip = ll.attn_q_clip;
        l.attn_k_conv = ll.attn_k_conv; l.attn_v_conv = ll.attn_v_conv; l.attn_post_conv = ll.attn_post_conv;
        l.ffn_post_conv = ll.ffn_post_conv; l.attn_norm = ll.attn_norm; l.attn_q_inp_norm = ll.attn_q_inp_norm;
        l.attn_k_inp_norm = ll.attn_k_inp_norm; l.attn_v_inp_norm = ll.attn_v_inp_norm;
        l.attn_res_query = ll.attn_res_query; l.ffn_res_query = ll.ffn_res_query; l.ffn_norm = ll.ffn_norm;
        if (!l.swa) {
            if (!need_dense(ll.attn_k_conv_proj, "k_conv_proj", il) || !need_dense(ll.attn_v_conv_proj, "v_conv_proj", il)) {
                return fail("unsupported dense weight type");
            }
            l.attn_k_conv_proj = impl::wt(ll.attn_k_conv_proj);
            l.attn_v_conv_proj = impl::wt(ll.attn_v_conv_proj);
        }
        if (!need_f32(ll.attn_rel_bias, "attn_rel_bias", il) || !need_f32(ll.attn_rel_clip, "attn_rel_clip", il) ||
            !need_f32(ll.attn_q_clip, "attn_q_clip", il) || !need_f32(ll.attn_k_conv, "attn_k_conv", il) ||
            !need_f32(ll.attn_v_conv, "attn_v_conv", il) || !need_f32(ll.attn_post_conv, "attn_post_conv", il) ||
            !need_f32(ll.ffn_post_conv, "ffn_post_conv", il) || !need_f32(ll.ffn_norm, "ffn_norm", il) ||
            !need_f32(ll.ffn_res_query, "ffn_res_query", il) || !need_f32(ll.ffn_gate_inp, "ffn_gate_inp", il)) {
            return fail("unsupported F32 tensor type");
        }
        if (l.swa) {
            if (!need_f32(ll.attn_norm, "attn_norm", il)) return fail("unsupported F32 tensor type");
        } else if (!need_f32(ll.attn_q_inp_norm, "q_inp_norm", il) || !need_f32(ll.attn_k_inp_norm, "k_inp_norm", il) ||
                   !need_f32(ll.attn_v_inp_norm, "v_inp_norm", il)) {
            return fail("unsupported F32 tensor type");
        }
        if (il > 0 && !need_f32(ll.attn_res_query, "attn_res_query", il)) return fail("unsupported F32 tensor type");
        l.gate_inp = impl::wt(ll.ffn_gate_inp);
        l.exp_bias = ll.ffn_exp_probs_b;
        if (l.exp_bias && !need_f32(l.exp_bias, "exp_probs_b", il)) return fail("unsupported F32 tensor type");

        const ggml_tensor * gu = ll.ffn_gate_up_exps, * dn = ll.ffn_down_exps;
        if (!gu || !dn || !gu->buffer || !dn->buffer) {
            return fail("expert tensors are missing");
        }
        const bool nv = (gu->flags & GGML_TENSOR_FLAG_NVFP4_RADIANCE) && (dn->flags & GGML_TENSOR_FLAG_NVFP4_RADIANCE);
        const bool ml = (gu->flags & GGML_TENSOR_FLAG_ML8_FP8_MOE) && (dn->flags & GGML_TENSOR_FLAG_ML8_FP8_MOE);
        if (!nv && !ml) {
            return fail("experts must be loaded in the radiance packed layouts (RDNA4_NVFP4_RADIANCE=1 or RDNA4_ML8FP8_MOE=1)");
        }
        // RDNA4_NVFP4_W16=1: the repack wrote the NVFP4 experts in the 16-byte lane order (etype 2, IKF_E_NVFP4W)
        static const bool nv_w16 = [] { const char * e = std::getenv("RDNA4_NVFP4_W16"); return e && e[0] == '1'; }();
        l.etype = nv ? (nv_w16 ? 2 : 0) : 1;
        l.gu = gu;
        l.dn = dn;

        l.cap = l.swa ? s.n_swa + s.chunk : s.n_ctx;
        s.nh_max  = std::max(s.nh_max, l.n_head);
        s.hd_max  = std::max(s.hd_max, l.hd);
        s.nkv_max = std::max(s.nkv_max, l.n_head_kv);
        s.nk_max  = std::max(s.nk_max, l.nk);
        s.nrel_max = std::max(s.nrel_max, l.n_rel);
        s.k_max   = std::max(s.k_max, l.k);
        s.F_max   = std::max(s.F_max, l.F);
    }

    for (int c = 0; c < s.len; ++c) {
        if (!need_f32(s.loops[c].msg_query, "loop msg_query", s.start + c)) return fail("unsupported loop tensor type");
    }
    if (!need_dense(model.output, "output", -1) || !need_f32(model.output_norm, "output_norm", -1) ||
        !need_f32(model.output_res_query, "output_res_query", -1) || !need_f32(model.tok_norm, "tok_norm", -1)) {
        return fail("unsupported head tensor type");
    }
    if (model.tok_embd->type != GGML_TYPE_BF16) {
        return fail("token embedding must be BF16");
    }
    for (int c = 0; c < s.len; ++c) {
        const llama_model_inkling2::loop_layer & lp = s.loops[c];
        for (int j = 0; j < 4; ++j) {
            if (!need_dense(lp.ctrl_down[j], "ctrl_down", s.start + c) || !need_dense(lp.ctrl_gain[j], "ctrl_gain", s.start + c) ||
                !need_dense(lp.ctrl_forget[j], "ctrl_forget", s.start + c)) {
                return fail("unsupported controller tensor type");
            }
        }
    }

    // ---- stream, scratch, state ----
    s.st = s.api.stream_create();
    if (!s.st) return fail("stream creation failed");

    const int T = s.chunk, D = s.D;
    const int nh = s.nh_max, hd = s.hd_max, kv = s.nk_max, rk = s.gate_rank, nexp = s.n_expert;
    const int kk = s.k_max, F = s.F_max;

    s.A = s.fa((int64_t) T * D); s.B = s.fa((int64_t) T * D); s.Y = s.fa((int64_t) T * D);
    s.PRE = s.fa((int64_t) T * D);
    // messages: decode / verify size; prefill (T > IKF_MS_T) computes them one core layer at a time (see the pass loop)
    s.MSG = s.fa((int64_t) std::max(1, s.len) * 4 * std::min(T, IKF_MS_T) * D);
    if (T > IKF_MS_T) {
        s.MSG1[0] = s.fa((int64_t) 4 * T * D);
        s.MSG1[1] = s.fa((int64_t) 4 * T * D);
        s.BANKS = s.fa((int64_t) IKF_MAX_STATES * T * D);
    }
    // q/k/v blocks stacked as [3][T][D] so one row-wise launch covers all three controllers (see control_qkv)
    float * N3 = s.fa((int64_t) 3 * T * D), * MX = s.fa((int64_t) 3 * T * D);
    s.N0 = N3; s.N1 = N3 + (size_t) T * D; s.N2 = N3 + (size_t) 2 * T * D;
    s.M0 = MX; s.M1 = MX + (size_t) T * D; s.M2 = MX + (size_t) 2 * T * D;
    s.C = s.fa((int64_t) 3 * T * D);
    s.Qr = s.fa((int64_t) T * nh * hd); s.Qo = s.fa((int64_t) T * nh * hd); s.G = s.fa((int64_t) T * nh * hd);
    s.ATT = s.fa((int64_t) T * nh * hd);
    s.Kr = s.fa((int64_t) T * s.nk_max); s.Vr = s.fa((int64_t) T * s.nk_max);
    s.KD = s.fa((int64_t) T * s.nconv * s.nkv_max); s.VD = s.fa((int64_t) T * s.nconv * s.nkv_max);
    s.Rr = s.fa((int64_t) T * s.nrel_max * nh); s.Ro = s.fa((int64_t) T * s.nrel_max * nh);
    s.SK = s.fa((int64_t) T * nh);
    s.WO = s.fa((int64_t) T * D);
    // controller scratch: 3 stacked controllers (attention q/k/v); the FFN controller uses the first T rows
    s.PAIR = s.fa((int64_t) 3 * T * 2 * D); s.GT = s.fa((int64_t) 3 * T * rk); s.GA = s.fa((int64_t) 3 * T * D);
    s.GF = s.fa((int64_t) 3 * T * D);
    s.RL = s.fa((int64_t) T * nexp); s.NF = s.fa((int64_t) T * D); s.MF = s.fa((int64_t) T * D);
    s.W = s.fa((int64_t) T * kk); s.GUP = s.fa((int64_t) T * kk * 2 * F); s.H = s.fa((int64_t) T * kk * F);
    s.DN = s.fa((int64_t) T * kk * D); s.MO = s.fa((int64_t) T * D);
    s.HN = s.fa((int64_t) T * D); s.HX = s.fa((int64_t) IKF_HEAD_GROUP * D);
    s.LOG = s.fa((int64_t) IKF_HEAD_GROUP * s.V);
    for (int i = 0; i < IKF_MAX_STATES; ++i) s.BS[i] = s.fa((int64_t) T * D);
    s.MS = (int32_t *) s.dalloc((size_t) (3 * IKF_MS_T + 2 * IKF_MAX_CHUNK) * sizeof(int32_t));   // MS | TOK | POS, one upload
    s.TOK = s.MS ? s.MS + 3 * IKF_MS_T : nullptr;
    s.POS = s.TOK ? s.TOK + IKF_MAX_CHUNK : nullptr;
    s.IDX = (int32_t *) s.dalloc((size_t) T * sizeof(int32_t));
    s.IDX0 = (int32_t *) s.dalloc(sizeof(int32_t));
    s.RIDS = (int32_t *) s.dalloc((size_t) T * kk * sizeof(int32_t));
    s.GUP_PTR = (const uint8_t **) s.dalloc((size_t) T * kk * sizeof(void *));
    s.DNP_PTR = (const uint8_t **) s.dalloc((size_t) T * kk * sizeof(void *));
    // IKF_ROUTE_LOOKAHEAD=1 (stats; graphs and the runner off), IKF_PREFETCH=N (expert prefetch on a side stream, joined
    // before the next visit's MoE) and IKF_PREFETCH_ORACLE=1 (actual routed experts prefetched on the main stream).
    // Read once here, so graph capture sees a fixed structure.
    {
        const char * e_pf = std::getenv("IKF_PREFETCH");
        const int pfn = e_pf ? std::atoi(e_pf) : 0;
        const char * e_or = std::getenv("IKF_PREFETCH_ORACLE");
        bool pf = pfn > 0;
        bool oracle = e_or && std::atoi(e_or) != 0;
        const bool prefetch_api = s.api.pf_prefetch && s.api.ev_new && s.api.ev_free && s.api.ev_record && s.api.ev_wait;
        if (pf && (pfn > IKF_PRED_K || s.n_expert > 256 || !prefetch_api)) {
            LLAMA_LOG_WARN("%s: IKF_PREFETCH=%d unavailable (needs 1..%d, <= 256 experts, ik-prefetch.cu); off\n", __func__,
                           pfn, IKF_PRED_K);
            pf = false;
        }
        if (oracle && (s.n_expert > 256 || !s.api.pf_prefetch)) {
            LLAMA_LOG_WARN("%s: IKF_PREFETCH_ORACLE unavailable (needs <= 256 experts, ik-prefetch.cu); off\n", __func__);
            oracle = false;
        }
        for (int il = 0; (pf || oracle) && il < s.n_slot; ++il) {
            const impl::Layer & l = s.L[il];
            if (l.gu->nb[2] % 16 != 0 || l.dn->nb[2] % 16 != 0 || ((uintptr_t) l.gu->data) % 16 != 0 ||
                ((uintptr_t) l.dn->data) % 16 != 0) {
                LLAMA_LOG_WARN("%s: IKF_PREFETCH / ORACLE off: expert tensors not 16-byte aligned\n", __func__);
                pf = false;
                oracle = false;
                break;
            }
        }
        if (lk_env_on() || pf) {
            s.lk.on = lk_env_on();
            for (int il = 0; il < s.start; ++il) s.lk.slots.push_back(il);
            for (int pass = 0; pass < s.n_passes; ++pass) {
                for (int ip = s.start; ip < s.end; ++ip) {
                    s.lk.slots.push_back(pass == 0 ? ip : s.n_phys + (pass - 1) * s.len + (ip - s.start));
                }
            }
            for (int il = s.end; il < s.n_phys; ++il) s.lk.slots.push_back(il);
            const size_t nvis = s.lk.slots.size();
            s.lk.RL = s.fa((int64_t) T * nexp);
            s.lk.Wp = s.fa((int64_t) T * IKF_PRED_K);
            s.lk.GUP = (const uint8_t **) s.dalloc((size_t) T * IKF_PRED_K * sizeof(void *));
            s.lk.DNP = (const uint8_t **) s.dalloc((size_t) T * IKF_PRED_K * sizeof(void *));
            s.lk.dPred = (int32_t *) s.dalloc(nvis * IKF_MAX_CHUNK * IKF_PRED_K * sizeof(int32_t));
            if (!s.lk.RL || !s.lk.Wp || !s.lk.GUP || !s.lk.DNP || !s.lk.dPred) {
                return fail("IKF_ROUTE_LOOKAHEAD / IKF_PREFETCH scratch allocation failed");
            }
        }
        if (pf || oracle) {
            const char * e_blk = std::getenv("IKF_PREFETCH_BLOCKS");
            const char * e_mb = std::getenv("IKF_PREFETCH_MAXB");
            s.pf_blocks = std::min(256, std::max(1, e_blk ? std::atoi(e_blk) : 32));
            s.or_blocks = std::min(256, std::max(1, e_blk ? std::atoi(e_blk) : 128));
            if (e_mb && std::atoi(e_mb) > 0) s.pf_max_bytes = (int64_t) std::atoi(e_mb) << 20;
            s.pf_sink = (unsigned *) s.dalloc(4096 * sizeof(unsigned));
            if (!s.pf_sink) return fail("IKF_PREFETCH sink allocation failed");
        }
        if (pf) {
            s.pf_on = true;
            s.pf_n = pfn;
            s.pf_stream = s.api.stream_create();
            s.ev_fork = s.api.ev_new();
            s.ev_join = s.api.ev_new();
            if (!s.pf_stream || !s.ev_fork || !s.ev_join) return fail("IKF_PREFETCH setup failed");
            LLAMA_LOG_INFO("%s: IKF_PREFETCH=%d experts/token, %d prefetch blocks, cap %lld MiB, side stream\n", __func__,
                           pfn, s.pf_blocks, (long long) (s.pf_max_bytes >> 20));
        }
        if (oracle) {
            s.oracle_on = true;
            LLAMA_LOG_INFO("%s: IKF_PREFETCH_ORACLE=1: actual routed experts prefetched on the main stream, %d blocks\n",
                           __func__, s.or_blocks);
        }
        if (s.lk.on) {
            LLAMA_LOG_WARN("%s: IKF_ROUTE_LOOKAHEAD=1: graphs and the runner are off, routing stats go to stderr\n",
                           __func__);
        }
    }
    if (!s.A || !s.B || !s.Y || !s.PRE || !s.MSG || !N3 || !MX || !s.N0 || !s.N1 || !s.N2 || !s.M0 || !s.M1 || !s.M2 ||
        !s.C || !s.Qr || !s.Qo || !s.G || !s.ATT || !s.Kr || !s.Vr || !s.KD || !s.VD || !s.Rr || !s.Ro || !s.SK ||
        !s.WO || !s.PAIR || !s.GT || !s.GA || !s.GF || !s.RL || !s.NF || !s.MF || !s.W || !s.GUP || !s.H || !s.DN ||
        !s.MO || !s.HN || !s.HX || !s.LOG || !s.TOK || !s.POS || !s.IDX || !s.IDX0 || !s.RIDS || !s.GUP_PTR ||
        !s.DNP_PTR || (T > IKF_MS_T && (!s.MSG1[0] || !s.MSG1[1] || !s.BANKS))) {
        return fail("device allocation failed");
    }
    int32_t * stage_all = (int32_t *) s.api.rt_host_malloc((size_t) (3 * IKF_MS_T + 3 * IKF_MAX_CHUNK) * sizeof(int32_t));
    if (!stage_all) return fail("pinned host allocation failed");
    s.allocs.push_back({ stage_all, true });
    std::memset(stage_all, 0, (size_t) 3 * IKF_MS_T * sizeof(int32_t));
    s.stage = stage_all + 3 * IKF_MS_T;   // the MS table sits right before TOK (run_chunk)

    s.emb_host = ggml_backend_buft_is_host(ggml_backend_buffer_get_type(model.tok_embd->buffer));
    if (s.emb_host) {
        s.EMB  = (uint16_t *) s.dalloc((size_t) T * D * sizeof(uint16_t));
        s.IOTA = (int32_t *) s.dalloc((size_t) T * sizeof(int32_t));
        s.emb_stage = (uint16_t *) s.api.rt_host_malloc((size_t) T * D * sizeof(uint16_t));
        if (!s.EMB || !s.IOTA || !s.emb_stage) return fail("embedding staging allocation failed");
        s.allocs.push_back({ s.emb_stage, true });
        for (int t = 0; t < T; ++t) s.stage[t] = t;
        s.api.memcpy(s.IOTA, s.stage, (size_t) T * sizeof(int32_t), 0, s.st);
        if (s.api.stream_sync(s.st) != 0) return fail("embedding staging init failed");
    }

    // workspaces, sized for the largest shape and both radiance MT values
    s.ws_gemm_bytes = 0;
    for (int rows : { nh * hd, s.nkv_max * hd, s.nrel_max * nh, s.V, nh, D, rk, s.nconv * s.nkv_max }) {
        for (int K : { D, rk, 2 * D, nh * hd }) {
            s.ws_gemm_bytes = std::max(s.ws_gemm_bytes, s.api.gemm_ws(rows, K, T));
        }
    }
    if (s.ws_gemm_bytes) s.ws_gemm = s.dalloc(s.ws_gemm_bytes);
    {
        // SWA layers pass their ring cap as n_kv_max; the decode/verify plan (T <= 16) uses many more splits per token
        // than the prefill plan, so size for the worst T, not just the chunk size
        const int nkv = std::max(s.n_ctx, s.n_swa + s.chunk);
        s.ws_att_bytes = 0;
        for (int tt : { 1, 2, 4, 8, 16, 24, IKF_MS_T, T }) s.ws_att_bytes = std::max(s.ws_att_bytes, s.api.attn_ws(tt, nh, hd, nkv));
    }
    if (s.ws_att_bytes) s.ws_att = s.dalloc(s.ws_att_bytes);
    for (int mt : { 1, 4 }) {
        const size_t a1 = s.api.radiance_ws(nexp, kk, T, 2 * F, D, mt), a2 = s.api.radiance_ws(nexp, kk, T, D, F, mt);
        const size_t b1 = s.api.ml8_ws(nexp, kk, T, 2 * F, D, mt), b2 = s.api.ml8_ws(nexp, kk, T, D, F, mt);
        s.ws_moe_bytes = std::max({ s.ws_moe_bytes, a1, a2, b1, b2 });
    }
    if (s.ws_moe_bytes) s.ws_moe = s.dalloc(s.ws_moe_bytes);

    // ml8_4 KV: LUT registry (fingerprint arch inkling2_loop, n_layer = visit slots) and the f32 prep scratch.
    // Layout per visit: [cap][4] blocks x ikf_ml8_blk(kv_sc) B for K, then the same for V (656 B per position for kv_sc 2,
    // 648 for kv_sc 1). bf16: [cap][nkv][hd].
    if (s.kv_fmt == IKF_KV_ML8_4) {
        for (int il = 0; il < s.n_slot; ++il) {
            const impl::Layer & l = s.L[il];
            if (l.hd != 128 || (l.n_head_kv * l.hd) % 256 != 0) {
                return fail("ml8_4 KV needs head_dim 128 and n_head_kv*head_dim a multiple of 256 (IKF_KV=bf16 otherwise)");
            }
        }
        if (!s.api.kv_init(s.n_slot, s.D, 128, s.nkv_max)) {
            return fail("ml8_4 KV LUT registry unavailable (IKF_KV=bf16 selects bf16 KV)");
        }
        s.kvtmp = s.fa((int64_t) s.chunk * 2 * s.nk_max);
        if (!s.kvtmp) return fail("KV scratch allocation failed");
    }

    // conv history arena (one block for all visit slots) and its snapshot ring
    s.conv_elems = (size_t) (s.nconv - 1) * s.nsconv;
    s.conv_seq = (size_t) s.n_slot * s.conv_elems;
    s.conv_all = s.fa((int64_t) s.n_seq * (int64_t) s.conv_seq);
    s.snap_arena = s.fa((int64_t) s.n_seq * (impl::SN_DEC + impl::SN_CHK) * (int64_t) s.conv_seq);
    s.sq.assign((size_t) s.n_seq, impl::Seq());
    if (!s.conv_all || !s.snap_arena) return fail("conv state allocation failed");

    // fast rewind (IKF_REWIND_FAST, default off): step arena of n_tok conv histories per sequence. The four conv sites
    // (K and V of attn prep, attn post conv, ffn post conv) must cover every channel of a visit.
    {
        const char * e_fast = std::getenv("IKF_REWIND_FAST");
        const char * e_chk  = std::getenv("IKF_REWIND_CHECK");
        const char * e_run  = std::getenv("IKF_RUNNER");
        s.fast_rw = e_fast && std::atoi(e_fast) != 0 && !(e_run && std::atoi(e_run) != 0) && s.api.conv_steps != nullptr;
        // the runner records the visit ops: the new paths stay off under IKF_RUNNER (their kernels are not recorded)
        const bool no_run = !(e_run && std::atoi(e_run) != 0);
        const char * e_cf = std::getenv("IKF_CTRL_FUSED");
        const char * e_c1 = std::getenv("IKF_CONV_STEPS1");
        const char * e_r3 = std::getenv("IKF_ROUTER_T32");
        if (!e_r3 && ikf_t32_first() && no_run) {
            // the backend reads IKF_ROUTER_T32 on its first router launch (ikf_router_tmax): set it before that
#if defined(_WIN32)
            _putenv_s("IKF_ROUTER_T32", "1");
#else
            setenv("IKF_ROUTER_T32", "1", 0);
#endif
            e_r3 = "1";
        }
        const int cfm = e_cf ? std::atoi(e_cf) : 0;
        s.ctrl_fused_mode = no_run && s.api.ctrl_fused != nullptr && (cfm == 1 || (cfm == 2 && s.api.ctrl_fused2 != nullptr)) ? cfm : 0;
        s.ctrl_fused_on = s.ctrl_fused_mode != 0;
        s.conv2_on      = e_c1 && std::atoi(e_c1) == 1 && s.fast_rw && s.api.conv_steps2 != nullptr;
        s.router_t32    = e_r3 && std::atoi(e_r3) == 1 && no_run;
        for (int il = 0; il < s.n_slot && s.fast_rw; ++il) {
            if (2 * s.L[il].nk + 2 * s.D != s.nsconv) s.fast_rw = false;
        }
        // IKF_REWIND_STEPS=<n>: step slots per sequence, clamped to [2, ikf_t_fast()]; unset: ikf_t_fast()
        const char * e_rs = std::getenv("IKF_REWIND_STEPS");
        const int rs = e_rs ? std::min(std::max(std::atoi(e_rs), 2), ikf_t_fast()) : ikf_t_fast();
        if (s.fast_rw) {
            s.n_tok = rs;
            s.steps_all = s.fa((int64_t) s.n_seq * s.n_tok * (int64_t) s.conv_seq);
            s.fast_rw = s.steps_all != nullptr;
        }
        if (e_rs) {
            LLAMA_LOG_INFO("%s: IKF_REWIND_STEPS=%d (steps arena %.1f MiB)\n", __func__, rs,
                           s.fast_rw ? (double) s.n_seq * rs * s.conv_seq * sizeof(float) / (1024.0 * 1024.0) : 0.0);
        }
        {
            const char * e_fold = std::getenv("IKF_CONV_FOLD");   // WO / MO conv steps from the post conv + mix
            s.conv_fold = e_fold && std::atoi(e_fold) == 1 && s.fast_rw && s.api.post_mix_cs != nullptr;
            const char * e_wo = std::getenv("IKF_WO_PMA");   // WO GEMV + post conv + mix in one launch pair
            s.wo_pma = e_wo && std::atoi(e_wo) == 1 && s.fast_rw && s.api.wo_post_mix != nullptr;
        }
        {
            const char * e_ckv = std::getenv("IKF_CSFOLD");   // K / V conv steps from the attention prep
            s.conv_kv = e_ckv && std::atoi(e_ckv) == 1 && s.fast_rw;
        }
        s.fast_chk = s.fast_rw && e_chk && std::atoi(e_chk) != 0;
        if (s.fast_chk) {
            s.chk_conv = s.fa((int64_t) s.conv_seq);
            s.chk_fast = s.fa((int64_t) s.conv_seq);
            s.chk_snap = s.fa((int64_t) (impl::SN_DEC + impl::SN_CHK) * (int64_t) s.conv_seq);
            s.fast_chk = s.chk_conv && s.chk_fast && s.chk_snap;
        }
        if (e_fast && std::atoi(e_fast) != 0) {
            LLAMA_LOG_INFO("%s: inkling fast rewind %s (steps %zu MiB, check %d)\n", __func__, s.fast_rw ? "on" : "off",
                           s.fast_rw ? (size_t) s.n_seq * s.n_tok * s.conv_seq * sizeof(float) >> 20 : (size_t) 0,
                           (int) s.fast_chk);
        }
    }
    // SWA ring slack: a restore to q is exact iff n_past - q <= cap - n_swa + 1 (see impl::rewind)
    s.swa_slack = INT64_MAX;
    for (int il = 0; il < s.n_slot; ++il) {
        if (s.L[il].swa) s.swa_slack = std::min<int64_t>(s.swa_slack, (int64_t) s.L[il].cap - s.n_swa + 1);
    }

    // per-visit KV and conv state; SWA attention-residual query replicated x3 (the stacked q/k/v mix of a loop pass)
    for (int il = 0; il < s.n_slot; ++il) {
        impl::Layer & l = s.L[il];
        const bool ml8 = s.kv_fmt == IKF_KV_ML8_4;
        const size_t kvb = (size_t) s.n_seq * l.cap * s.kv_row_bytes(l);   // [n_seq][cap] rows
        (void) ml8;
        l.kc = s.dalloc(kvb);
        l.vc = s.dalloc(kvb);
        l.conv = s.conv_all + (size_t) il * s.conv_elems;
        if (!l.kc || !l.vc) {
            return fail("KV or conv state allocation failed");
        }
        if (ml8) {
            l.lutk = s.api.kv_lut(il, 0);
            l.lutv = s.api.kv_lut(il, 1);
            if (!l.lutk || !l.lutv) return fail("ml8_4 KV LUT missing for a visit slot");
        }
        if (l.swa && l.attn_res_query) {
            l.qq = s.fa((int64_t) 3 * D);
            if (!l.qq) return fail("query replication allocation failed");
            for (int j = 0; j < 3; ++j) {
                if (s.api.memcpy(l.qq + (size_t) j * D, l.attn_res_query->data, (size_t) D * sizeof(float), 2, s.st) != 0) {
                    return fail("query replication failed");
                }
            }
        }
    }
    if (s.api.stream_sync(s.st) != 0) return fail("state init failed");

    // ML8_FP8 dense weights (ml8-8): repacked in place once per tensor into the IKF_W_ML8 layout (same bytes; the
    // ggml path cannot read them afterwards, so a process uses them through the fast path only). Loop passes share
    // the physical layer's tensors, hence the process-wide set.
    {
        static std::mutex mu;
        static std::set<const void *> done;
        std::vector<const ggml_tensor *> ml8;
        auto add = [&](const ggml_tensor * t) {
            if (t && t->type == GGML_TYPE_ML8_FP8 && std::find(ml8.begin(), ml8.end(), t) == ml8.end()) ml8.push_back(t);
        };
        for (const impl::Layer & l : s.L) {
            for (const impl::Wt * w : { &l.wq, &l.wk, &l.wv, &l.wo, &l.wqkv_gate, &l.attn_rel, &l.attn_sink_proj,
                                        &l.attn_k_conv_proj, &l.attn_v_conv_proj }) {
                add(w->t);
            }
        }
        for (const auto & lp : s.loops) {
            for (int j = 0; j < 4; ++j) { add(lp.ctrl_down[j]); add(lp.ctrl_gain[j]); add(lp.ctrl_forget[j]); }
        }
        if (!s.head_host) add(model.output);   // host head: no device repack (its ML8 copy is made below)
        if (!ml8.empty()) {
            if (!s.api.ml8_repack || !s.api.ml8_to_bf16) return fail("ML8_FP8 dense weights need ikf_ml8_repack / ikf_ml8_to_bf16");
            size_t max_bytes = 0;
            for (const ggml_tensor * t : ml8) {
                max_bytes = std::max(max_bytes, ggml_nbytes(t));
                if (t != model.output) s.w16_elems = std::max<size_t>(s.w16_elems, (size_t) t->ne[0] * t->ne[1]);
            }
            std::lock_guard<std::mutex> lk(mu);
            void * tmp = s.api.rt_malloc(max_bytes);
            if (!tmp) return fail("ML8 repack scratch allocation failed");
            if (ikf_mem_log()) {
                LLAMA_LOG_WARN("IKF_MEM repack tmp %zu bytes\n", max_bytes);
            }
            int n_new = 0;
            for (const ggml_tensor * t : ml8) {
                if (t->ne[0] % 32 != 0 || t->ne[2] != 1 || t->ne[3] != 1) {
                    s.api.rt_free(tmp);
                    return fail("ML8_FP8 dense weight shape not supported");
                }
                if (done.count(t->data)) continue;
                if (!s.api.ml8_repack(t->data, (int) t->ne[1], (int) t->ne[0], tmp, s.st)) {
                    s.api.rt_free(tmp);
                    return fail("ML8 repack failed");
                }
                done.insert(t->data);
                ++n_new;
            }
            const int rc = s.api.stream_sync(s.st);
            s.api.rt_free(tmp);
            if (rc != 0) return fail("ML8 repack failed");
            if (s.w16_elems) {
                s.w16 = (uint16_t *) s.dalloc(s.w16_elems * sizeof(uint16_t));
                if (!s.w16) return fail("ML8 dequant scratch allocation failed");
            }
            LLAMA_LOG_INFO("%s: inkling fast path: %zu ML8_FP8 dense weights (%d repacked now)\n", __func__, ml8.size(), n_new);
        }
    }

    // IKF_HEAD_ML8=1 (default off): ML8 copy of the bf16 LM head for decode / verify (head_logits, n <= IKF_MS_T).
    // output.weight stays bf16 (DSpark drafter, shortlist gather). Extra device bytes: rows*K + rows*K/32*2.
    if (const char * e = std::getenv("IKF_HEAD_ML8"); e && std::atoi(e) != 0) {
        const ggml_tensor * ho = model.output;
        if (ho->type != GGML_TYPE_BF16 || ho->ne[0] % 32 != 0 || ho->ne[1] < s.V || ho->ne[2] != 1 || ho->ne[3] != 1) {
            if (s.head_host) return fail("IKF_HEAD_ML8: host output.weight must be bf16 with K % 32 == 0 and rows >= V");
            LLAMA_LOG_WARN("%s: IKF_HEAD_ML8 ignored: output.weight must be bf16 with K %% 32 == 0 and rows >= V\n", __func__);
        } else {
            const int K = (int) ho->ne[0];
            const size_t bytes = (size_t) s.V * K + (size_t) s.V * (K / 32) * sizeof(uint16_t);
            s.head_ml8 = s.dalloc(bytes);
            if (!s.head_ml8 || !s.api.ml8_quantize) {
                return fail("IKF_HEAD_ML8: ML8 head copy failed");
            }
            if (s.head_host) {
                // host head: stage the bf16 rows on the device, quantize from there, then free the staging copy
                const size_t hb = ggml_nbytes(ho);
                void * tmp = s.api.rt_malloc(hb);
                if (!tmp) return fail("IKF_HEAD_ML8: host head staging allocation failed");
                const bool ok = s.api.memcpy(tmp, ho->data, hb, 0, s.st) == 0 &&
                                s.api.ml8_quantize(tmp, s.V, K, s.head_ml8, s.st);
                const int rc = s.api.stream_sync(s.st);
                s.api.rt_free(tmp);
                if (!ok || rc != 0) {
                    return fail("IKF_HEAD_ML8: ML8 head copy failed");
                }
            } else if (!s.api.ml8_quantize(ho->data, s.V, K, s.head_ml8, s.st) || s.api.stream_sync(s.st) != 0) {
                return fail("IKF_HEAD_ML8: ML8 head copy failed");
            }
            LLAMA_LOG_INFO("%s: inkling fast path: LM head copy in ML8 (%zu bytes, decode/verify)\n", __func__, bytes);
        }
    }

    // IKF_GPU_ARGMAX / IKF_PIPE (off unless the flag is set and the kernels are present; the logits path is the fallback).
    // IKF_PIPE adds the one-step lookahead for a single sequence; its token_embd copy lets the lookup run on device.
    s.LOG0 = s.LOG;
    {
        const char * e_am = std::getenv("IKF_GPU_ARGMAX");
        const char * e_pp = std::getenv("IKF_PIPE");
        const char * e_rn = std::getenv("IKF_RUNNER");
        const bool want_am = e_am && std::atoi(e_am) != 0;
        const bool want_pp = e_pp && std::atoi(e_pp) != 0;
        const bool runner  = e_rn && std::atoi(e_rn) != 0;
        const bool am_ok   = s.api.argmax_rows && s.api.ev_sync && s.api.ev_new && s.api.ev_record && s.api.ev_free &&
                             !runner && !s.lk.on && !s.pf_on && !s.oracle_on;
        if ((want_am || want_pp) && !am_ok) {
            LLAMA_LOG_WARN("%s: IKF_GPU_ARGMAX / IKF_PIPE ignored (kernels or events missing, or runner / route / prefetch debug on)\n", __func__);
        } else if (want_am) {
            s.IDS      = (int32_t *) s.dalloc((size_t) IKF_MAX_CHUNK * sizeof(int32_t));
            s.ids_ring = (int32_t *) s.api.rt_host_malloc((size_t) 2 * IKF_MAX_CHUNK * sizeof(int32_t));
            if (!s.IDS || !s.ids_ring) return fail("argmax buffer allocation failed");
            s.allocs.push_back({ s.ids_ring, true });
            std::memset(s.ids_ring, 0, (size_t) 2 * IKF_MAX_CHUNK * sizeof(int32_t));
            for (int h = 0; h < 2; ++h) {
                s.ev_ids[h] = s.api.ev_new();
                s.ev_h2d[h] = s.api.ev_new();
                if (!s.ev_ids[h] || !s.ev_h2d[h]) return fail("argmax event allocation failed");
            }
            s.gpu_argmax = true;
            LLAMA_LOG_INFO("%s: IKF_GPU_ARGMAX=1: greedy ids on device, logits copied on request\n", __func__);
            if (want_pp) {
                if (s.n_seq != 1) {
                    LLAMA_LOG_WARN("%s: IKF_PIPE is single-sequence only (n_seq %d): off\n", __func__, s.n_seq);
                } else {
                    const size_t slot_n = (size_t) 3 * IKF_MS_T + 2 * IKF_MAX_CHUNK;
                    s.LOG1      = s.fa((int64_t) s.V);
                    s.conv_pre  = s.fa((int64_t) s.conv_seq);
                    s.pipe_stage = (int32_t *) s.api.rt_host_malloc(2 * slot_n * sizeof(int32_t));
                    if (!s.LOG1 || !s.conv_pre || !s.pipe_stage) return fail("pipe buffer allocation failed");
                    s.allocs.push_back({ s.pipe_stage, true });
                    std::memset(s.pipe_stage, 0, 2 * slot_n * sizeof(int32_t));
                    if (s.emb_host) {
                        const size_t nb = ggml_nbytes(model.tok_embd);
                        s.TE = (uint16_t *) s.dalloc(nb);
                        if (!s.TE || s.api.memcpy(s.TE, model.tok_embd->data, nb, 0, s.st) != 0 || s.api.stream_sync(s.st) != 0) {
                            return fail("token_embd device copy failed");
                        }
                        s.emb_dev = true;
                    }
                    s.pipe_on = true;
                    LLAMA_LOG_INFO("%s: IKF_PIPE=1: one-step greedy lookahead (token_embd copied to device: %s)\n", __func__,
                                   s.emb_dev ? "yes" : "no, already device-resident");
                }
            }
        } else if (want_pp) {
            LLAMA_LOG_WARN("%s: IKF_PIPE needs IKF_GPU_ARGMAX=1: off\n", __func__);
        }
    }

    if (ikf_mem_log()) {
        size_t fr = 0, dt = 0;
        if (s.api.mem_info) s.api.mem_info(&fr, &dt);
        LLAMA_LOG_WARN("IKF_MEM engine init end: free %.1f MiB\n", (double) fr / (1024.0 * 1024.0));
        std::vector<std::pair<size_t, int>> rows;   // (bytes, line), sorted by bytes below
        size_t tot = 0;
        for (const auto & kv : s.mem_by_line) {
            rows.push_back({ kv.second.first, kv.first });
            tot += kv.second.first;
        }
        std::sort(rows.begin(), rows.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
        for (const auto & r : rows) {
            const auto & e = s.mem_by_line.at(r.second);
            LLAMA_LOG_WARN("IKF_MEM line %d: %.1f MiB in %d allocs\n", r.second, (double) e.first / (1024.0 * 1024.0), e.second);
        }
        LLAMA_LOG_WARN("IKF_MEM engine total %.1f MiB\n", (double) tot / (1024.0 * 1024.0));
        if (s.api.mem_info) {
            size_t fr2 = 0, dt2 = 0;
            s.api.mem_info(&fr2, &dt2);
            LLAMA_LOG_WARN("IKF_MEM device free %.1f MiB of %.1f MiB\n", (double) fr2 / (1024.0 * 1024.0),
                           (double) dt2 / (1024.0 * 1024.0));
        }
    }

    s.ready = true;
    LLAMA_LOG_INFO("%s: inkling fast path ready: %d visits, %d passes, %d-token chunks, %d sequence(s) x n_ctx %d, kv %s\n", __func__,
                   s.n_slot, s.n_passes, s.chunk, s.n_seq, s.n_ctx,
                   s.kv_fmt == IKF_KV_ML8_4 ? (s.kv_sc == 1 ? "ml8_4 (1 scale/256, 162 B blocks)" : "ml8_4 (2 scales/256, 164 B blocks)") : "bf16");
    (void) n_batch;
    self->p->ready = true;
    return self;
}

llama_inkling_fast::llama_inkling_fast() = default;
llama_inkling_fast::~llama_inkling_fast() = default;

void llama_inkling_fast::reset() {
    p->reset_state();
}

bool llama_inkling_fast::gpu_argmax() const {
    return p->gpu_argmax;
}

void llama_inkling_fast::begin_decode() {
    p->lazy_on = false;   // the previous call's logits are not readable any more
    p->ids_n   = 0;
}

bool llama_inkling_fast::materialize_logits() {
    return p->materialize();
}

bool llama_inkling_fast::sync() {
    if (p->ids_n <= 0) {
        return true;
    }
    return p->api.ev_sync(p->ev_ids[p->ids_half]) == 0;
}

bool llama_inkling_fast::argmax_row(int64_t row, int32_t * id) {
    impl & s = *p;
    if (!s.gpu_argmax || s.ids_n <= 0 || row < s.ids_row0 || row >= s.ids_row0 + s.ids_n) {
        return false;
    }
    if (s.api.ev_sync(s.ev_ids[s.ids_half]) != 0) {
        return false;
    }
    *id = s.ids_ring[(size_t) s.ids_half * IKF_MAX_CHUNK + (size_t) (row - s.ids_row0)];
    return true;
}

// IKF_ROUTE_DUMP: id of the latest dumped batch (0 before the first); see the route-dump note above
LLAMA_API int llama_ikf_route_dump_step(void) {
    return g_rd_step;
}

int llama_inkling_fast::n_seq() const {
    return p->n_seq;
}

llama_pos llama_inkling_fast::n_past(llama_seq_id seq) const {
    return seq >= 0 && seq < p->n_seq ? p->sq[seq].n_past : 0;
}

bool llama_inkling_fast::sync_to(llama_seq_id seq, llama_pos q) {
    impl & s = *p;
    s.pipe_undo();
    if (seq < 0 || seq >= s.n_seq) return false;
    if (q < 0 || q > s.sq[seq].n_past) return false;
    if (q == s.sq[seq].n_past) return true;
    return s.rewind(seq, q);
}

bool llama_inkling_fast::seq_cp(llama_seq_id src, llama_seq_id dst) {
    impl & s = *p;
    s.pipe_undo();
    if (src < 0 || src >= s.n_seq || dst < 0 || dst >= s.n_seq) return false;
    if (src == dst) return true;
    const impl::Seq & a = s.sq[src];
    // KV rows: full slots hold positions [0, n_past), SWA rings the first min(n_past, cap) slots
    for (int il = 0; il < s.n_slot; ++il) {
        const impl::Layer & l = s.L[il];
        const size_t rb = s.kv_row_bytes(l);
        const size_t nrows = l.swa ? (size_t) std::min<int64_t>(a.n_past, l.cap) : (size_t) a.n_past;
        if (nrows == 0) continue;
        const size_t so = (size_t) src * l.cap * rb, d = (size_t) dst * l.cap * rb;
        if (s.api.memcpy((char *) l.kc + d, (const char *) l.kc + so, nrows * rb, 2, s.st) != 0 ||
            s.api.memcpy((char *) l.vc + d, (const char *) l.vc + so, nrows * rb, 2, s.st) != 0) {
            return false;
        }
    }
    if (s.api.memcpy(s.conv_of(dst), s.conv_of(src), s.conv_seq * sizeof(float), 2, s.st) != 0 ||
        s.api.memcpy(s.snap_of(dst, 0), s.snap_of(src, 0), (size_t) (impl::SN_DEC + impl::SN_CHK) * s.conv_seq * sizeof(float),
                     2, s.st) != 0 ||
        s.api.stream_sync(s.st) != 0) {
        return false;
    }
    s.sq[dst] = a;
    s.sq[dst].step_len = 0;   // the steps of src are not copied
    return true;
}

bool llama_inkling_fast::decode(const llama_ubatch & ub, const std::vector<uint32_t> & out_tokens, float * logits,
                                int64_t n_vocab, int64_t out_row0, const llama_inkling_taps * taps) {
    impl & s = *p;
    // DSPARK_STEP_TIMING: phase clock for the pre-chunk work of this call (the per-chunk engine line is in run_chunk)
    static const bool step_timing_dec = [] { const char * e = std::getenv("DSPARK_STEP_TIMING"); return e && std::atoi(e) != 0; }();
    auto dec_ms = [](std::chrono::steady_clock::time_point a) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
    };
    const auto t_dec0 = std::chrono::steady_clock::now();
    if (!ub.token || ub.n_tokens == 0) {
        LLAMA_LOG_ERROR("%s: inkling fast path needs token input\n", __func__);
        return false;
    }
    if (n_vocab != s.V) {
        LLAMA_LOG_ERROR("%s: vocabulary size mismatch\n", __func__);
        return false;
    }
    const int Tall = (int) ub.n_tokens;

    // IKF_GPU_ARGMAX / IKF_PIPE: this call starts a new set of outputs (the previous ids and lazy logits are not
    // readable any more: the context calls begin_decode per llama_decode, the engine per ubatch). A pending lookahead
    // step survives only for the exact continuation: one token at n_past, its output wanted, one sequence, no taps.
    const bool pipe_call = s.pipe_on && Tall == 1 && out_tokens.size() == 1 && out_tokens[0] == 0 && s.n_seq == 1 &&
                           (!ub.seq_id || !ub.seq_id[0] || ub.seq_id[0][0] == 0) && (!ub.n_seq_id || ub.n_seq_id[0] == 1) &&
                           !(taps && !taps->ids.empty()) && ub.pos[0] >= 0;
    if (s.pipe_pend && !(pipe_call && ub.pos[0] == s.sq[0].n_past)) {
        s.pipe_undo();
    }
    s.dec_row0 = out_row0;
    s.ids_ok   = s.gpu_argmax;

    // sequence of every token; one sequence per token, the tokens of a sequence contiguous with contiguous positions
    std::vector<int32_t> tseq((size_t) Tall);
    std::vector<int> segs;   // segment starts
    for (int i = 0; i < Tall; ++i) {
        const llama_seq_id q = ub.seq_id ? ub.seq_id[i][0] : 0;
        if ((ub.n_seq_id && ub.n_seq_id[i] != 1) || q < 0 || q >= s.n_seq) {
            LLAMA_LOG_ERROR("%s: token %d: the fast path needs exactly one sequence in [0, %d) per token\n", __func__, i, s.n_seq);
            return false;
        }
        tseq[i] = q;
        if (i == 0 || q != tseq[i - 1]) {
            segs.push_back(i);
        } else if (ub.pos[i] != ub.pos[i - 1] + 1) {
            LLAMA_LOG_ERROR("%s: non-contiguous positions in ubatch\n", __func__);
            return false;
        }
    }
    segs.push_back(Tall);
    for (size_t g = 0; g + 1 < segs.size(); ++g) {
        const int i0 = segs[g], n = segs[g + 1] - i0, q = tseq[i0];
        for (size_t h = 0; h < g; ++h) {
            if (tseq[segs[h]] == q) {
                LLAMA_LOG_ERROR("%s: sequence %d is split in the ubatch\n", __func__, q);
                return false;
            }
        }
        const llama_pos p0 = ub.pos[i0];
        if (p0 < 0) {
            LLAMA_LOG_ERROR("%s: negative position\n", __func__);
            return false;
        }
        // a start below n_past is a rewind (exact, see impl::rewind); pos 0 is the reset case of the same mechanism
        if (p0 < s.sq[q].n_past) {
            const int32_t n_before = s.sq[q].n_past;
            const auto t_rw = std::chrono::steady_clock::now();
            const bool rw_ok = s.rewind(q, p0);
            if (step_timing_dec) {
                fprintf(stderr, "DSPARK_STEP_TIMING engine rewind seq=%d %d->%d dt=%.3f\n", (int) q, (int) n_before, (int) p0, dec_ms(t_rw));
            }
            if (!rw_ok) {
                LLAMA_LOG_ERROR("%s: rewind of sequence %d to %d failed\n", __func__, q, (int) p0);
                return false;
            }
        }
        if (p0 != s.sq[q].n_past) {
            LLAMA_LOG_ERROR("%s: sequence %d positions must continue at %d (got %d)\n", __func__, q, s.sq[q].n_past, (int) p0);
            return false;
        }
        if (s.sq[q].n_past + n > s.n_ctx) {
            LLAMA_LOG_ERROR("%s: sequence %d: per-sequence context of %d tokens exceeded\n", __func__, q, s.n_ctx);
            return false;
        }
    }

    if (step_timing_dec) {
        fprintf(stderr, "DSPARK_STEP_TIMING engine prep(validate+segments+rewinds) Tall=%d dt=%.3f\n", Tall, dec_ms(t_dec0));
    }
    const auto t_cfg0 = std::chrono::steady_clock::now();
    const bool use_taps = taps != nullptr && !taps->ids.empty();
    if (use_taps) {
        if (taps->rows.size() < ub.n_tokens || (!taps->dev && taps->host.size() != taps->ids.size())) {
            LLAMA_LOG_ERROR("%s: tap destinations do not match the ubatch\n", __func__);
            return false;
        }
        if (!s.configure_taps(taps)) {
            LLAMA_LOG_ERROR("%s: tap configuration rejected\n", __func__);
            return false;
        }
    } else if (!s.configure_taps(nullptr)) {
        return false;
    }
    if (step_timing_dec) {
        fprintf(stderr, "DSPARK_STEP_TIMING engine configure_taps taps=%d dt=%.3f\n", use_taps ? (int) taps->ids.size() : 0, dec_ms(t_cfg0));
    }

    if (pipe_call && s.pipe_on) {
        return s.pipe_t1(ub.pos[0], ub.token[0], out_row0, logits, n_vocab);
    }

    // chunks in ubatch order: whole segments packed while they fit the decode cap (ikf_t_fast) tokens (one multi-sequence batch); a
    // longer segment runs alone in chunks of up to s.chunk (IKF_CHUNK)
    std::vector<std::pair<int, int>> chunks;   // [c0, c1)
    const int tcap = ikf_t_fast();   // decode-path cap (runtime IKF_T_MAX)
    for (size_t g = 0; g + 1 < segs.size();) {
        const int i0 = segs[g], n = segs[g + 1] - i0;
        if (n > tcap) {
            for (int c0 = i0; c0 < i0 + n; c0 += s.chunk) chunks.push_back({ c0, std::min(i0 + n, c0 + s.chunk) });
            ++g;
            continue;
        }
        size_t h = g + 1;
        while (h + 1 < segs.size() && segs[h + 1] - i0 <= tcap && segs[h + 1] - segs[h] <= tcap) ++h;
        chunks.push_back({ i0, segs[h] });
        g = h;
    }

    size_t next_out = 0;
    for (const auto & ch : chunks) {
        const int c0 = ch.first, Tc = ch.second - ch.first;

        // outputs of this chunk: chunk-relative rows, and their global logit rows start at out_row0 + next_out
        size_t k1 = next_out;
        while (k1 < out_tokens.size() && (int) out_tokens[k1] < c0 + Tc) ++k1;
        std::vector<int32_t> rel;
        for (size_t k = next_out; k < k1; ++k) rel.push_back((int32_t) (out_tokens[k] - c0));

        if (!s.run_chunk(ub.token + c0, tseq.data() + c0, Tc, rel, logits, n_vocab, out_row0 + (int64_t) next_out,
                         use_taps ? taps : nullptr, use_taps ? taps->rows.data() + c0 : nullptr)) {
            return false;
        }
        next_out = k1;
    }
    if (step_timing_dec) {
        fprintf(stderr, "DSPARK_STEP_TIMING engine decode total chunks=%d dt=%.3f\n", (int) chunks.size(), dec_ms(t_dec0));
    }
    return true;
}

// ---- state blob ----

namespace {

constexpr uint32_t IKF_STATE_MAGIC   = 0x53464b49u;   // 'IKFS'
constexpr uint32_t IKF_STATE_VERSION = 1;

struct ikf_state_hdr {
    uint32_t magic, version, kv_fmt, n_slot, n_ctx, D, nsconv, nconv, n_swa, n_ends;
    int32_t  n_past;
    uint32_t reserved;
};

struct ikf_state_slot {
    uint32_t cap, is_swa, rowbytes, nrows;   // nrows: used KV rows (see llama_inkling_fast::state_write)
};

} // namespace

bool llama_inkling_fast::state_write(llama_io_write_i & io, bool dry, llama_seq_id seq) {
    impl & s = *p;
    s.pipe_undo();
    const bool ml8 = s.kv_fmt == IKF_KV_ML8_4;
    if (seq < 0 || seq >= s.n_seq) {
        LLAMA_LOG_ERROR("%s: sequence %d out of range\n", __func__, seq);
        return false;
    }
    const impl::Seq & q = s.sq[seq];
    if ((int64_t) q.hist.size() != q.n_past) {
        LLAMA_LOG_ERROR("%s: token history out of sync\n", __func__);
        return false;
    }

    ikf_state_hdr h {};
    h.magic = IKF_STATE_MAGIC; h.version = IKF_STATE_VERSION; h.kv_fmt = (uint32_t) s.kv_fmt;
    h.n_slot = (uint32_t) s.n_slot; h.n_ctx = (uint32_t) s.n_ctx; h.D = (uint32_t) s.D;
    h.nsconv = (uint32_t) s.nsconv; h.nconv = (uint32_t) s.nconv; h.n_swa = (uint32_t) s.n_swa;
    h.n_ends = (uint32_t) q.ends.size(); h.n_past = q.n_past;
    h.reserved = ml8 ? (uint32_t) s.kv_sc : 0u;   // ml8_4 scales per block (rejects a blob from the other layout)
    io.write(&h, sizeof(h));

    std::vector<ikf_state_slot> sl(s.n_slot);
    for (int il = 0; il < s.n_slot; ++il) {
        const impl::Layer & l = s.L[il];
        const uint32_t rowbytes = ml8 ? (uint32_t) ((size_t) l.n_head_kv * l.hd / 256 * ikf_ml8_blk(s.kv_sc))
                                      : (uint32_t) ((size_t) l.n_head_kv * l.hd * sizeof(uint16_t));
        // the used rows are the prefix [0, nrows): full slots by position, SWA rings by slot (= position % cap)
        const uint32_t nrows = l.swa ? (uint32_t) std::min<int64_t>(q.n_past, l.cap) : (uint32_t) q.n_past;
        sl[il] = { (uint32_t) l.cap, l.swa ? 1u : 0u, rowbytes, nrows };
    }
    io.write(sl.data(), sl.size() * sizeof(ikf_state_slot));
    if (q.n_past > 0) io.write(q.hist.data(), (size_t) q.n_past * sizeof(int32_t));
    if (!q.ends.empty()) io.write(q.ends.data(), q.ends.size() * sizeof(int32_t));

    auto put = [&](const void * dev, size_t n) -> bool {
        if (n == 0) return true;
        if (dry) {
            io.write(nullptr, n);
            return true;
        }
        s.host_stage.resize(n);
        if (!s.host_get(s.host_stage.data(), dev, n)) return false;
        io.write(s.host_stage.data(), n);
        return true;
    };
    for (int il = 0; il < s.n_slot; ++il) {
        const impl::Layer & l = s.L[il];
        const size_t nb = (size_t) sl[il].nrows * sl[il].rowbytes;
        const size_t ko = (size_t) seq * l.cap * sl[il].rowbytes;
        if (!put((const char *) l.kc + ko, nb) || !put((const char *) l.vc + ko, nb) ||
            !put(l.conv + (size_t) seq * s.conv_seq, s.conv_elems * sizeof(float))) {
            LLAMA_LOG_ERROR("%s: device-to-host copy failed while writing state\n", __func__);
            return false;
        }
    }
    return true;
}

bool llama_inkling_fast::state_read(llama_io_read_i & io, llama_seq_id seq, llama_pos * n_out) {
    impl & s = *p;
    s.pipe_undo();
    if (seq < 0 || seq >= s.n_seq) {
        LLAMA_LOG_ERROR("%s: sequence %d out of range\n", __func__, seq);
        return false;
    }
    const bool ml8 = s.kv_fmt == IKF_KV_ML8_4;
    auto bad = [&](const char * why) {
        LLAMA_LOG_ERROR("%s: inkling state rejected: %s\n", __func__, why);
        return false;
    };

    ikf_state_hdr h {};
    io.read(&h, sizeof(h));
    if (h.magic != IKF_STATE_MAGIC)        return bad("bad magic");
    if (h.version != IKF_STATE_VERSION)    return bad("unsupported version");
    if (h.kv_fmt != (uint32_t) s.kv_fmt || h.n_slot != (uint32_t) s.n_slot || h.n_ctx != (uint32_t) s.n_ctx ||
        h.D != (uint32_t) s.D || h.nsconv != (uint32_t) s.nsconv || h.nconv != (uint32_t) s.nconv ||
        h.n_swa != (uint32_t) s.n_swa) {
        return bad("engine shape differs (model, context size or KV format)");
    }
    if (h.reserved != (ml8 ? (uint32_t) s.kv_sc : 0u)) return bad("ml8_4 scales per block differ (IKF_KV_SCALES)");
    if (h.n_past < 0 || h.n_past > s.n_ctx || h.n_ends > (uint32_t) h.n_past) return bad("length");

    std::vector<ikf_state_slot> sl(s.n_slot);
    io.read(sl.data(), sl.size() * sizeof(ikf_state_slot));
    for (int il = 0; il < s.n_slot; ++il) {
        const impl::Layer & l = s.L[il];
        const uint32_t rowbytes = ml8 ? (uint32_t) ((size_t) l.n_head_kv * l.hd / 256 * ikf_ml8_blk(s.kv_sc))
                                      : (uint32_t) ((size_t) l.n_head_kv * l.hd * sizeof(uint16_t));
        const uint32_t nrows = l.swa ? (uint32_t) std::min<int64_t>(h.n_past, l.cap) : (uint32_t) h.n_past;
        if (sl[il].cap != (uint32_t) l.cap || sl[il].is_swa != (l.swa ? 1u : 0u) || sl[il].rowbytes != rowbytes ||
            sl[il].nrows != nrows) {
            return bad("visit slot layout differs");
        }
    }

    std::vector<int32_t> hist((size_t) h.n_past);
    if (h.n_past > 0) io.read(hist.data(), hist.size() * sizeof(int32_t));
    for (int32_t t : hist) {
        if (t < 0 || t >= s.V) return bad("token id out of range");
    }
    std::vector<int32_t> ends(h.n_ends);
    if (h.n_ends > 0) io.read(ends.data(), ends.size() * sizeof(int32_t));
    for (size_t i = 0; i < ends.size(); ++i) {
        if (ends[i] <= 0 || ends[i] > h.n_past || (i > 0 && ends[i] <= ends[i - 1])) return bad("batch list");
    }
    if (!ends.empty() && ends.back() != h.n_past) return bad("batch list does not end at the length");

    // from here on the device state is overwritten; any failure leaves the engine empty
    try {
        s.reset_seq(seq);
        for (int il = 0; il < s.n_slot; ++il) {
            const impl::Layer & l = s.L[il];
            const size_t nb = (size_t) sl[il].nrows * sl[il].rowbytes;
            const size_t nc = s.conv_elems * sizeof(float);
            for (int which = 0; which < 3; ++which) {
                const size_t n = which < 2 ? nb : nc;
                if (n == 0) continue;
                s.host_stage.resize(n);
                io.read(s.host_stage.data(), n);
                const size_t ko = (size_t) seq * l.cap * sl[il].rowbytes;
                void * dev = which == 0 ? (void *) ((char *) l.kc + ko) : which == 1 ? (void *) ((char *) l.vc + ko)
                                        : (void *) (l.conv + (size_t) seq * s.conv_seq);
                if (s.api.memcpy(dev, s.host_stage.data(), n, 0, s.st) != 0 || s.api.stream_sync(s.st) != 0) {
                    throw std::runtime_error("host-to-device copy failed");
                }
            }
        }
    } catch (...) {
        s.reset_seq(seq);
        s.api.stream_sync(s.st);
        throw;
    }

    impl::Seq & q = s.sq[seq];
    q.n_past = h.n_past;
    q.step_len = 0;
    q.hist = std::move(hist);
    q.ends = std::move(ends);
    *n_out = h.n_past;
    return true;
}

bool llama_inkling_fast::sync_memory(llama_memory_i * mem, const llama_vocab & vocab, uint32_t n_batch,
                                     uint32_t n_ubatch, uint32_t n_pos_per_embd, llama_seq_id seq) {
    return sync_memory_len(mem, vocab, n_batch, n_ubatch, n_pos_per_embd, seq, n_past(seq));
}

bool llama_inkling_fast::sync_memory_len(llama_memory_i * mem, const llama_vocab & vocab, uint32_t n_batch,
                                         uint32_t n_ubatch, uint32_t n_pos_per_embd, llama_seq_id seq, llama_pos len) {
    impl & s = *p;
    if (!mem) return len == 0;
    if (seq < 0 || seq >= s.n_seq) return false;
    if (len < 0 || len > s.sq[seq].n_past) return false;
    const std::vector<int32_t> & hist = s.sq[seq].hist;
    // metadata only: the memory is no_alloc, so clearing the sequence and the cell bookkeeping of init_batch / apply
    // are the same calls decode() makes, with the engine's own tokens and positions
    if (s.n_seq == 1) {
        mem->clear(false);
    } else if (!mem->seq_rm(seq, -1, -1)) {
        return false;
    }
    const uint32_t n = (uint32_t) len;
    const uint32_t chunk = std::max<uint32_t>(1, std::min(n_batch, n_ubatch));
    for (uint32_t done = 0; done < n;) {
        const uint32_t k = std::min(n - done, chunk);
        llama_batch_ext batch(k, 0, 0, s.n_seq, mem, vocab.n_tokens(), n_pos_per_embd);
        for (uint32_t i = 0; i < k; ++i) {
            const int32_t idx = batch.add_token(seq);
            llama_pos pos = (llama_pos) (done + i);
            if (idx < 0 || !batch.set_token_id(idx, hist[done + i]) || !batch.set_token_pos(idx, &pos)) {
                LLAMA_LOG_ERROR("%s: failed to build the memory batch\n", __func__);
                return false;
            }
        }
        llama_batch_allocr balloc(n_pos_per_embd);
        if (!balloc.init(batch, vocab, false)) {
            LLAMA_LOG_ERROR("%s: memory batch rejected\n", __func__);
            return false;
        }
        llama_memory_context_ptr mctx = mem->init_batch(balloc, n_ubatch, false);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: memory could not take the restored positions\n", __func__);
            return false;
        }
        do {
            if (!mctx->apply()) return false;
        } while (mctx->next());
        done += k;
    }
    return true;
}
