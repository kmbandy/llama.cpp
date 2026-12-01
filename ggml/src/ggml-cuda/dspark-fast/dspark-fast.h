// dspark-fast.h -- DSpark (Inkling-2, markov_head_type rnn_hidden) drafter DRAFT step on engine kernels.
//
// Scope: the block layers, the head and the Markov chain of src/models/dflash.cpp graph_inkling_dspark (draft branch).
// The inject (context K/V into the ggml cache, f_rnn ring) still runs on the ggml path before this step.
// Block K/V is kept in scratch owned by this step, so the ggml cache holds only committed context cells.
//
// Pure C ABI, no HIP types. src/llama-dspark-fast.cpp includes this header and mirrors nothing: keep the two in sync
// by editing this file only.
//
// Export: dspark_fast_proc_address("dspark_fast_run") through ggml_backend_reg_get_proc_address (ggml-cuda.cu, GGML_HIP_INKLING).

#ifndef DSPARK_FAST_H
#define DSPARK_FAST_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DSPARK_FAST_MAX_LAYERS 8
#define DSPARK_FAST_MAX_T      32   // n_blk * W rows of one step (ikf_gemv_multi T cap)

struct dspark_fast_layer {
    const void * attn_norm;                         // f32 [E]
    const void * wq;                                // bf16 [QD][E]
    const void * wk;                                // bf16 [KD][E]
    const void * wv;                                // bf16 [KD][E]
    const void * wo;                                // bf16 [E][QD]
    const void * q_norm;                            // f32 [hd]
    const void * k_norm;                            // f32 [hd]
    const void * ffn_norm;                          // f32 [E]
    const void * ffn_gate;                          // bf16 [ff][E]
    const void * ffn_up;                            // bf16 [ff][E]
    const void * ffn_down;                          // bf16 [E][ff]
    void *       k_cache;                           // f16 [cells][KD] of the sub-cache this layer reads (SWA or base); ml8 rows if kv_ml8
    void *       v_cache;                           // f16 [cells][KD]; ml8 rows if kv_ml8
    int64_t      cache_row_halves;                  // elements per cell row (KD)
    int32_t      is_swa;                            // 1: SWA sub-cache and window rule
    int64_t      n_cells;                           // cells of the sub-cache (DSPARK_FAST_KV_ML8 shadow size)
    int32_t      kv_ml8;                            // 1: k_cache / v_cache are ml8_4_kv (GGML_TYPE_TURBO4_FP8_BS256) rows
    const uint8_t * lut_k;                          // ml8: device, 16 E4M3 bytes (K centroid LUT of this layer)
    const uint8_t * lut_v;                          // ml8: device, 16 E4M3 bytes (V centroid LUT of this layer)
    int64_t      cache_row_bytes;                   // ml8: bytes per cell row (nkv / 2 blocks of 162 B)
};

struct dspark_fast_args {
    // shape
    int32_t n_blk;      // drafting blocks (sequences), n_blk * W <= DSPARK_FAST_MAX_T
    int32_t W;          // tokens per block (anchor + drafted)
    int32_t E;          // n_embd
    int32_t n_layer;    // <= DSPARK_FAST_MAX_LAYERS
    int32_t nh;         // query heads
    int32_t nkv;        // kv heads
    int32_t hd;         // head dim, must be 128
    int32_t ff;         // ffn width
    int32_t R;          // markov rank, must be 256
    int32_t N;          // shortlist size (rows of out_w / fold)
    int32_t n_vocab;    // markov_w1 rows (padded vocab)
    int32_t n_swa;      // SWA window
    int32_t cap;        // cells per sequence in the host lists below (max over kinds)
    int32_t cap_k[2];   // packed stride per kind (0: use cap); DSPARK_VR_CELLS=0 leaves both = cap
    float   eps;        // rms eps
    float   rope_base;  // NEOX rope, full head dim
    float   kq_scale;   // 1/sqrt(hd)
    float   softcap;    // final logit softcap (<=0: off)
    // embeddings (target, borrowed) and mask embedding
    const void * tok_embd;      // bf16 or f32 [n_vocab_target][E]
    int32_t      tok_embd_f32;  // 1: f32, 0: bf16
    const float * h_tok_rows;   // host [n_blk][E] f32 anchor rows gathered from a host-resident tok_embd (null: read tok_embd on device)
    const float * tok_norm;     // f32 [E] device (null: h_tok_norm)
    const float * h_tok_norm;   // f32 [E] host copy of a host-resident tok_norm, uploaded once (constant weight)
    const float * mask_embd;    // f32 [E]
    // layers
    struct dspark_fast_layer layer[DSPARK_FAST_MAX_LAYERS];
    const float * output_norm;  // f32 [E]
    const float * dflare_norm;  // f32 [E] (markov_dflare_norm, f_rnn)
    // rnn head (borrowed from the drafter GGUF)
    const void  * joint_w;      // bf16 [3R][2R+2E] (ggml {5120, 768}: rows 768, K 5120)
    const float * joint_b;      // f32 [3R]
    const void  * markov_w1;    // bf16 [n_vocab][R] (row = token id)
    // shortlist head (borrowed from the target output via dflash shortlist state)
    const void    * sl_out_w;   // bf16 [N][E]
    const void    * sl_fold_w;  // bf16 [N][R]
    const float   * sl_fold_b;  // f32 [N]
    const int32_t * sl_ids;     // i32 [N] device: shortlist index -> token id
    // f_rnn ring: f32 [cap_ring][E]
    const float * ring;
    // per-step host inputs
    const int32_t * h_anchor;      // [n_blk]
    const int32_t * h_pos;         // [n_blk*W] RoPE position per row
    const int32_t * h_ring_idx;    // [n_blk] ring slot of each block's f_rnn row
    const int32_t * h_cell[2];     // [kind][n_blk*cap] committed cell index (kind 0 base, 1 SWA)
    const int32_t * h_cellpos[2];  // [kind][n_blk*cap] position of that cell
    const int32_t * h_cell_n[2];   // [kind][n_blk] number of committed cells of the block's sequence
    // DSPARK_FAST_KV_ML8: attention reads an ml8_4 shadow of the f16 cache (kv_sc 2 blocks, canonical LUT); the cells
    // written since the last run (h_dirty[kind], n_dirty[kind]) are re-quantized from the f16 rows first
    int32_t kv_ml8;
    const int32_t * h_dirty[2];
    int32_t n_dirty[2];
    // outputs (host): row r = b*W + i. Rows with i == 0 are not written by the device; the caller fills the anchor.
    int32_t * h_out_ids;           // [n_blk*W]
    float   * h_out_margin;        // [n_blk*W] top1 - top2 softcapped logit (ties: 0)
};

// Runs the draft step on the module's own stream and waits for it. Returns 0 on success, nonzero on a device error.
// Callers check every argument before the call: nothing is launched for an unsupported shape.
int dspark_fast_run(const struct dspark_fast_args * a);

// ---- DSPARK_FAST_INJ: the injection decode on engine kernels ---------------------------------------------------
// Math of graph_inkling_dspark's injection branch (src/models/dflash.cpp): per committed token t (target tap rows)
//   alpha = softmax(fuse_w row), m_row = sum_k alpha[row][k] * tap_k (sequential mul then add, as the ggml chain)
//   rows 0..n_layer-1: c = rms(m) * dflare_norm; K = rms_head(wk_ctx . c) * k_norm_ctx, RoPE NEOX at pos; V = wv_ctx . c
//     K, V -> f16 cache rows of the token's cell in the layer's sub-cache (base: dense layers, SWA: SWA layers)
//   row n_layer: m -> f_rnn ring row ring_idx[t] (f32)
// check != 0: nothing is written; the values are compared with what the ggml injection graph wrote (run before) and
// the max abs / max rel error per kind is returned in h_err[0..5] (K abs, K rel, V abs, V rel, ring abs, ring rel).
// ml8 (layer kv_ml8): K / V rows are compared byte-wise per 256-value block, h_err[0] / h_err[2] hold the max |dequant diff|
// and h_err[6] / h_err[7] the number of differing K / V blocks (h_err[1] / h_err[3] stay 0).
#define DSPARK_INJ_MAX_T 32
struct dspark_fast_inj_layer {
    const void  * wk;         // bf16 [nkv*hd][E]
    const void  * wv;         // bf16 [nkv*hd][E]
    const float * dflare_norm;// f32 [E]
    const float * k_norm;     // f32 [hd]
    void        * k_cache;    // f16 rows of the layer's sub-cache
    void        * v_cache;
    int64_t       cache_row_halves;
    int32_t       is_swa;
    int32_t       kv_ml8;             // 1: k_cache / v_cache are ml8_4_kv rows (see dspark_fast_layer)
    const uint8_t * lut_k;            // ml8: device, 16 E4M3 bytes
    const uint8_t * lut_v;            // ml8: device, 16 E4M3 bytes
    int64_t       cache_row_bytes;    // ml8: bytes per cell row
};
struct dspark_fast_inj_args {
    int32_t n;                // tokens (<= DSPARK_INJ_MAX_T)
    int32_t E, n_layer, nkv, hd, n_taps;
    float   eps, rope_base;
    const float * taps;       // device: target layer-input taps [rows][taps_ld]
    int64_t       taps_ld;    // floats per tap row (n_taps * E)
    const float * fuse_w;     // device f32 [n_layer+1][n_taps]
    float       * ring;       // device f32 f_rnn ring [slots][E]
    const int32_t * h_rows;   // [n] tap row of each token
    const int32_t * h_pos;    // [n]
    const int32_t * h_cell[2];// [kind][n] cell of each token (kind 0 base, 1 SWA)
    const int64_t * h_ring_idx; // [n] ring slot of each token
    int32_t check;
    float * h_err;            // [8] (check): K abs, K rel, V abs, V rel, ring abs, ring rel, ml8 K blocks differing, ml8 V blocks differing
    struct dspark_fast_inj_layer layer[DSPARK_FAST_MAX_LAYERS];
};
int dspark_fast_inject_run(const struct dspark_fast_inj_args * a);

// ---- Asynchronous entry points (device inputs, no H2D / D2H / host sync per call) ----------------------------------
// Every per-round input is a DEVICE pointer. The call enqueues the same kernels as dspark_fast_run / _inject_run on the
// drafter stream of the current device and returns without waiting. Ordering: the stream waits on ev_wait (if set)
// before any work; ev_done (required) is recorded on the stream after the last kernel. Host-side one-time setup (weight
// repack, ml8 weight quantize, shortlist init, the first tok_norm upload) may still run synchronously on the first call.
// Returns 0 on success, nonzero if the call was not enqueued (bad args, unsupported mode, allocation failure).
// Not supported in async mode: a->kv_ml8 (shadow / dirty path), the ATT3 check path, the sim dump, margins (not read
// back), a->h_* per-round fields (ignored).
struct dspark_fast_dev_in {
    const int32_t * anchor;      // [n_blk]
    const float   * tok_rows;    // [n_blk][E] f32 anchor embedding rows (always used; replaces tok_embd lookup)
    const int32_t * pos;         // [n_blk*W]
    const int32_t * ring_idx;    // [n_blk]
    const int32_t * cell[2];     // [n_blk*cap_k[k]] per kind (0 base, 1 SWA)
    const int32_t * cpos[2];     // same layout, positions
    const int32_t * cnt[2];      // [n_blk]
    int32_t         nt_max_bound[2]; // host upper bound of max cnt over blocks per kind: used ONLY to choose nsplit
    int32_t       * out_ids;     // [n_blk*W] device; rows i>=1 written (row 0 untouched)
    void          * ev_wait;     // hipEvent_t or nullptr: the drafter stream waits on it before any work
    void          * ev_done;     // hipEvent_t (required): recorded on the drafter stream after the last kernel
};
int dspark_fast_run_async(const struct dspark_fast_args * a, const struct dspark_fast_dev_in * d);

struct dspark_fast_inj_dev_in {
    const int32_t * rows; const int32_t * pos; const int32_t * cell[2]; const int64_t * ring_idx; // [n] each
    void * ev_wait; void * ev_done;
};
// same math as dspark_fast_inject_run; a->check must be 0; a->h_* per-token fields are ignored
int dspark_fast_inject_async(const struct dspark_fast_inj_args * a, const struct dspark_fast_inj_dev_in * d);

// hipStream_t (as void *) of the drafter stream of the current device; created on first use (nonblocking)
void * dspark_fast_stream_current(void);

// ggml_backend_reg_get_proc_address hook (ggml-cuda.cu, GGML_HIP_INKLING).
void * dspark_fast_proc_address(const char * name);

#ifdef __cplusplus
}
#endif

#endif // DSPARK_FAST_H
