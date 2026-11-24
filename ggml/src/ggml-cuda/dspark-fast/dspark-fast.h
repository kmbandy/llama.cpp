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
    void *       k_cache;                           // f16 [cells][KD] of the sub-cache this layer reads (SWA or base)
    void *       v_cache;                           // f16 [cells][KD]
    int64_t      cache_row_halves;                  // elements per cell row (KD)
    int32_t      is_swa;                            // 1: SWA sub-cache and window rule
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
    int32_t cap;        // cells per sequence in the host lists below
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
    // outputs (host): row r = b*W + i. Rows with i == 0 are not written by the device; the caller fills the anchor.
    int32_t * h_out_ids;           // [n_blk*W]
    float   * h_out_margin;        // [n_blk*W] top1 - top2 softcapped logit (ties: 0)
};

// Runs the draft step on the module's own stream and waits for it. Returns 0 on success, nonzero on a device error.
// Callers check every argument before the call: nothing is launched for an unsupported shape.
int dspark_fast_run(const struct dspark_fast_args * a);

// ggml_backend_reg_get_proc_address hook (ggml-cuda.cu, GGML_HIP_INKLING).
void * dspark_fast_proc_address(const char * name);

#ifdef __cplusplus
}
#endif

#endif // DSPARK_FAST_H
