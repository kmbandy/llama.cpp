// dflash2-fast.h -- DFlash 2 drafter (Inkling-2 Mini) block kernels on HIP, RDNA4 (gfx1201, wave32).
//
// Ported from FlashRT csrc/kernels/inkling2/inkling2_dflash2.cu (Apache-2.0). Batched over n_seq sequences:
// row r = seq * 8 + j (j = block row: 0 the anchor, 1..7 the mask rows). The drafter KV is a per-sequence ring:
// position p of (layer, seq, K or V, kv head) lives at slot p % ring.
//
// Pure C ABI, no HIP types. Every launcher returns DFLASH2_FAST_OK (0) or a nonzero DFLASH2_FAST_E* code.
// The stream is a hipStream_t cast to void * (null: the default stream). No PDL: plain stream order.
//
// Program per round (GEMVs run outside this module): embed; per layer: conv (coef part 0) -> qk -> attention ->
// conv_add_norm (coef part 1) -> conv (coef part 0) -> silu -> conv_add_norm (coef part 1, next norm).
// Context: ctx_write after the context GEMVs. Mask rows: topk (both phases) after the LM head, select last.
//
// Whole steps: dflash2_fast_draft_run / dflash2_fast_ctx_run run the FlashRT draft / context programs with the
// engine's ikf_gemv_multi for every product (ML8 copies of the BF16 weights). Their weights and the KV ring live in
// the per-device state of dflash2-fast.cu.

#ifndef DFLASH2_FAST_H
#define DFLASH2_FAST_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DFLASH2_FAST_OK       0
#define DFLASH2_FAST_EINVAL   1   // bad arguments: nothing launched
#define DFLASH2_FAST_EHIP     2   // launch error

#define DFLASH2_FAST_BLOCK    8   // block rows per sequence
#define DFLASH2_FAST_HIDDEN   2304
#define DFLASH2_FAST_QHEADS   32
#define DFLASH2_FAST_KVHEADS  8
#define DFLASH2_FAST_HD       128
#define DFLASH2_FAST_MASK     7   // mask rows per sequence (block rows 1..7)
#define DFLASH2_FAST_RANK     256
#define DFLASH2_FAST_TOPK     16
#define DFLASH2_FAST_MAX_LAYERS 8

// whole-step constants (the drafter of the Inkling-2 Mini checkpoint)
#define DFLASH2_FAST_LAYERS   5       // drafter layers
#define DFLASH2_FAST_MAX_SEQ  4       // sequences per step (n_seq <= 4): T = 8 * n_seq <= 32 GEMV rows
#define DFLASH2_FAST_RING     2064    // KV ring slots per (layer, seq, K/V, kv head): 2048 + 16
#define DFLASH2_FAST_INTER    6912    // MLP intermediate size
#define DFLASH2_FAST_FEAT     9216    // context feature width: 4 target features x 2304 (fc K order)

typedef struct dflash2_fast_params {
    // shape and scalars
    int32_t n_seq;          // sequences (grid y / z); row r = seq * 8 + j
    int32_t layer;          // qk, attention: layer index (0 .. 7)
    int32_t layers;         // ctx_write: layers written (1 .. 8)
    int32_t rows;           // ctx_write: context rows per sequence (<= ring)
    int32_t ring;           // KV slots per (layer, seq, K/V, kv head): position p at slot p % ring
    int32_t window;         // attention: keys left of a query; row j sees keys [start + j - window, start + 8)
    int32_t count_add;      // ctx_write: row j is at position pos - count - count_add + j
    int32_t inter;          // silu: MLP intermediate size
    int32_t vocab;          // topk: logits per mask row
    int32_t kv_seqs;        // sequences per layer in the kv ring (its stride; 0: n_seq)
    float   theta;          // RoPE base (NeoX, full head dim)
    float   eps;            // drafter RMSNorm epsilon
    float   eps2;           // embed: target RMSNorm epsilon (embed_norm)
    float   softcap;        // select: softcap after the selector correction (> 0)

    // per sequence
    const int32_t * pos;        // [n_seq] block start = anchor position (ctx_write: target position after the step)
    const int32_t * seq_map;    // qk / attention: [n_seq] ring sequence of block row seq (null: seq itself; IKF_CHAIN)
    const int32_t * count;      // [n_seq] ctx_write: accepted counts (null: 0)
    const int32_t * anchor;     // [n_seq] anchor token ids

    // embed / conv / residual
    const uint16_t * embed;      // [target vocab][2304] BF16 target embedding (rows indexed by anchor)
    const uint16_t * embed_norm; // [2304] BF16
    const uint16_t * mask_row;   // [2304] BF16 normalized mask embedding
    const uint16_t * norm_w;     // [2304] BF16 RMSNorm weight of the next norm (conv_add_norm: null = residual only)
    const uint16_t * src;        // [n_seq*8][2304] BF16 conv input rows (null: src_f32)
    const float    * src_f32;    // [n_seq*8][2304] FP32 conv input rows (used when src is null)
    uint16_t * dst;              // [n_seq*8][2304] BF16 conv output (conv)
    const uint16_t * coef;       // [n_seq*8][2][2][144] BF16 conv coefficients: row, part, tap, group
    int32_t coef_part;           // 0: input convolution, 1: output convolution
    const uint16_t * base;       // [2][2304] BF16 conv base kernel (tap 0, then tap 1)
    float    * dh;               // [n_seq*8][2304] FP32 residual stream (BF16 values)
    uint16_t * x;                // [n_seq*8][2304] BF16 normalized rows

    // qk / attention
    const uint16_t * qkv;        // [n_seq*8][48*128] BF16 projections: 32 q heads, 8 k heads, 8 v heads
    const uint16_t * q_norm;     // [128] BF16 query head norm
    const uint16_t * k_norm;     // [128] BF16 key head norm (qk)
    uint16_t * q_out;            // [n_seq*8][32*128] BF16 normalized, rotated queries
    uint16_t * kv;               // [layers][kv_seqs][2][8][ring][128] BF16 drafter K / V ring (K: 0, V: 1)
    uint16_t * attn_out;         // [n_seq*8][32*128] BF16 attention output

    // silu
    const uint16_t * gu;         // [n_seq*8][2*inter] BF16 gate | up
    uint16_t * act;              // [n_seq*8][inter] BF16

    // ctx_write
    const float * kvc;           // [layers][n_seq][rows][2][8][128] FP32 context K / V projections
    const uint16_t * k_norm_l[DFLASH2_FAST_MAX_LAYERS];  // [layers] BF16 key head norm per layer

    // topk: logits [n_seq*7][vocab]
    const float * logits;        // [n_seq*7][vocab] FP32 logits of the mask rows
    float    * top_vals;         // [n_seq*7][16] the 16 largest logits, descending
    int64_t  * top_ids;          // [n_seq*7][16] their token ids (lower id first on ties)
    float    * top_prob;         // [n_seq*7] largest softmax probability
    float    * top_part;         // [n_seq*7][64][34] FP32 scratch of phase 1

    // select
    const int64_t * cand;        // [n_seq*7][16] candidate ids (descending logits)
    const float   * vals;        // [n_seq*7][16] their logits
    const uint16_t * hp;         // [n_seq*7][256] BF16 projected mask rows
    const uint16_t * pred_cb;    // [vocab][256] BF16 predecessor codebook
    const uint16_t * succ_cb;    // [vocab][256] BF16 successor codebook
    int32_t * drafts;            // [n_seq*7] greedy path (output)

    // FP32 operand paths (DFLASH2_FAST_F32IO). A producer with x_f32 / dst_f32 / att_f32 / act_f32 also writes the
    // FP32 copy (BF16-rounded values). A consumer with coef_f32 / qkv_f32 / gu_f32 / hp_f32 reads FP32 and rounds.
    float *       x_f32;         // embed, conv_add_norm: [n_seq*8][2304] FP32 copy of x
    float *       dst_f32;       // conv: [n_seq*8][2304] FP32 copy of dst
    const float * coef_f32;      // conv: [n_seq*8][576] FP32 coefficients (null: coef)
    float *       att_f32;       // attention: [n_seq*8][4096] FP32 copy of attn_out
    const float * qkv_f32;       // qk: [n_seq*8][6144] FP32 projections (null: qkv)
    const float * gu_f32;        // silu: [n_seq*8][2*inter] FP32 gate | up (null: gu)
    float *       act_f32;       // silu: [n_seq*8][inter] FP32 copy of act
    const float * hp_f32;        // select: [n_seq*7][256] FP32 projected mask rows (null: hp)

    // topk: logits row stride and real token ids of the logits indices (the scan covers vocab indices)
    int32_t        logits_ld;    // logits row stride (0: vocab)
    const int32_t * id_map;      // [vocab] real token id per logits index (null: identity)
} dflash2_fast_params;

// Launchers. Grid / block:
//   embed, conv, conv_add_norm, qk : (8, n_seq), 256        attention : (8 kv heads, n_seq), 256
//   silu : (ceil(8 * inter / 256), n_seq), 256              ctx_write : (rows, layers, n_seq), 256
//   topk : phase 1 (7 * n_seq, 64), 256; phase 2 (7 * n_seq), 32
//   select : (n_seq), 512
int dflash2_fast_embed(const dflash2_fast_params * p, void * st);
int dflash2_fast_conv(const dflash2_fast_params * p, void * st);
int dflash2_fast_conv_add_norm(const dflash2_fast_params * p, void * st);
int dflash2_fast_qk(const dflash2_fast_params * p, void * st);
int dflash2_fast_attention(const dflash2_fast_params * p, void * st);
int dflash2_fast_silu(const dflash2_fast_params * p, void * st);
int dflash2_fast_ctx_write(const dflash2_fast_params * p, void * st);
int dflash2_fast_topk(const dflash2_fast_params * p, void * st);
int dflash2_fast_select(const dflash2_fast_params * p, void * st);

// ------------------------------------------------------------------------------------------------ whole steps
// Weights: device pointers the host supplies once. All BF16 unless the field says F32. The struct and the arrays it
// points to must stay alive and unchanged after the first call on a device (the device copies are made then).
typedef struct dflash2_fast_layer_weights {
    const float *    in_norm;    // [2304] F32 input RMSNorm
    const float *    post_norm;  // [2304] F32 post-attention RMSNorm
    const float *    q_norm;     // [128] F32 query head RMSNorm
    const float *    k_norm;     // [128] F32 key head RMSNorm
    const uint16_t * wq;         // [4096][2304] BF16 query projection (heads 0..31)
    const uint16_t * wk;         // [1024][2304] BF16 key projection (kv heads 0..7)
    const uint16_t * wv;         // [1024][2304] BF16 value projection (kv heads 0..7)
    const uint16_t * wo;         // [2304][4096] BF16 output projection
    const uint16_t * gate;       // [6912][2304] BF16 MLP gate
    const uint16_t * up;         // [6912][2304] BF16 MLP up
    const uint16_t * down;       // [2304][6912] BF16 MLP down
    const uint16_t * ac_proj;    // [576][2304] BF16 attention-conv coefficient projection (576 = 2 parts x 2 taps x 144)
    const uint16_t * mc_proj;    // [576][2304] BF16 MLP-conv coefficient projection (same layout)
    const float *    ac_base;    // [2][2][2304] F32 attention-conv base kernel: [part][tap][channel] (gguf ne=[2304,2,2])
    const float *    mc_base;    // [2][2][2304] F32 MLP-conv base kernel: [part][tap][channel] (gguf ne=[2304,2,2])
} dflash2_fast_layer_weights;

typedef struct dflash2_fast_weights {
    const uint16_t * fc;          // [2304][9216] BF16 context feature projection (features in fc K order)
    const float *    hidden_norm; // [2304] F32 RMSNorm of the projected context features
    const float *    final_norm;  // [2304] F32 drafter final RMSNorm (mask rows)
    const float *    embed_norm;  // [2304] F32 target embed_norm (anchor row)
    const uint16_t * mask_row;    // [2304] BF16 normalized mask embedding (host-precomputed)
    const uint16_t * head;        // [n_head_rows][2304] BF16 LM head; rows 0..vocab-1 are used
    int32_t          n_head_rows; // rows of head (>= vocab)
    int32_t          vocab;       // logits per mask row (real vocab, top-k range, selector codebook rows)
    const uint16_t * sel_proj;    // [256][2304] BF16 candidate selector projection (used as BF16)
    const uint16_t * pred_cb;     // [vocab][256] BF16 predecessor codebook
    const uint16_t * succ_cb;     // [vocab][256] BF16 successor codebook
    float            target_eps;  // target RMSNorm epsilon (anchor embed_norm)
    float            eps;         // drafter RMSNorm epsilon
    float            theta;       // RoPE base
    float            softcap;     // selector softcap (> 0)
    dflash2_fast_layer_weights layer[DFLASH2_FAST_LAYERS];
} dflash2_fast_weights;

// Env flags of dflash2_fast_draft_run (read by the device state, see dflash2-fast.cu):
//   DFLASH2_FAST_SHORTLIST=<ranked id file>, DFLASH2_FAST_SHORTLIST_N (default 32768): head over the shortlist, read at
//     the first call per weights pointer. DFLASH2_FAST_F32IO=1: FP32 GEMV operands, no converter launches.
//   DFLASH2_FAST_HEAD_FP4=1: the LM head (full, or the shortlist rows) runs on an NVFP4 copy (E2M1 codes, E4M3 scale
//     per 16 values, FP32 scale per row) with dfl_head_fp4_kernel instead of the ML8 GEMV. Read at the first call per
//     weights pointer. With the shortlist the FP4 copy is made of the shortlist rows. Off: unchanged.
//   DFLASH2_FAST_HEAD_FP4_CHECK=1 (with HEAD_FP4): once per process, the first draft also runs the ML8 head and prints
//     max |diff|, max |logit| and the top-1 agreement of each mask row. Keeps the ML8 head copy allocated.
//   DFLASH2_FAST_HEAD_FP4_OLD=1 (with HEAD_FP4): the old dfl_head_fp4_kernel (per-lane x loads) instead of the staged
//     kernel (x in LDS as bf16, T <= 8). Logits may differ from the old kernel in the last bits; top-1 must agree.
//   DFLASH2_FAST_SPLITK: not implemented (see the report in dflash2-fast.cu).

// One draft step (FlashRT _draft_program) for n_seq sequences. Block row j of sequence s is at position pos[s] + j.
typedef struct dflash2_fast_draft_args {
    const dflash2_fast_weights * weights; // model weights (see above)
    int32_t n_seq;                // sequences in the step (1 .. 4)
    const uint16_t * anchor_rows; // host [n_seq][2304] BF16 target embedding row of each anchor (gathered by the host)
    const int32_t * anchor_ids;   // host [n_seq] anchor token ids (selector predecessor of step 0)
    const int32_t * pos;          // host [n_seq] anchor position (block start)
    int32_t * out_drafts;         // host [n_seq][7] greedy draft token ids (output)
    float   * out_prob;           // host [n_seq][7] largest softmax probability of each mask row (output)
    int32_t   ring;               // KV ring slots: must equal DFLASH2_FAST_RING
    int32_t   window;             // attention: keys left of a query (2047); window + 8 <= ring
    const int32_t * ring_seq;     // host [n_seq] ring slot of block s (0 .. 3, distinct); null: ring slot s
} dflash2_fast_draft_args;

// One context step (FlashRT _context_calls) for n_rows context rows; rows are processed in chunks of 32.
// Row i takes the four features taps[rows[i] * taps_ld + 0 .. 9216) (fc K order: 4 target features of 2304 each),
// is written at position pos[i] of sequence seq[i].
typedef struct dflash2_fast_ctx_args {
    const dflash2_fast_weights * weights; // model weights (see above)
    int32_t n_rows;               // context rows (>= 1)
    const float * taps;           // device FP32 tap buffer base (row stride taps_ld floats)
    int32_t taps_ld;              // floats per tap row (>= 9216)
    const int32_t * rows;         // host [n_rows] tap row index of each context row
    const int32_t * pos;          // host [n_rows] drafter position of each context row
    const int32_t * seq;          // host [n_rows] sequence of each context row (0 .. 3)
    int32_t ring;                 // KV ring slots: must equal DFLASH2_FAST_RING
} dflash2_fast_ctx_args;

// IKF_CHAIN: one chained drafter step with every input on the device and no host sync (stream-ordered behind ev_wait,
// ev_done recorded behind it). Context: the S x W rows of the batch just verified (tap row t = s * W + i, position
// batch_pos[t], sequence ctl[s][ctl_seq]) are written to the ring (every row: positions past the accepted prefix are at
// or after the next anchor, which the drafter never attends, and the next verify overwrites them). draft != 0: then the
// draft step of the S slots, slot s = ring sequence s (the caller guarantees ctl[s][ctl_seq] == s), anchor id
// ctl[s][ctl_anch] at position ctl[s][ctl_p], its embedding row read from the bf16 token table emb (device-visible,
// emb_stride elements per row); drafts 1 .. W-1 go to ctl[s][ctl_draft + i - 1]. Same kernels as the two calls above.
typedef struct dflash2_fast_chain_args {
    const dflash2_fast_weights * weights;
    int32_t S, W;                 // slots (<= 4) and rows per slot (2 .. 8); S * W <= 32
    int32_t * ctl;                // device [S][ctl_stride] control rows (IKF_CHAIN CTL)
    int32_t ctl_stride, ctl_seq, ctl_p, ctl_anch, ctl_draft;
    const float * taps;           // device FP32 tap buffer of the verified batch
    int32_t taps_ld;
    const int32_t * batch_pos;    // device [S * W] positions of the verified batch rows
    const uint16_t * emb;         // device-visible bf16 token table
    int64_t emb_stride;           // elements per token row
    int32_t ring, window;
    int32_t draft;                // 0: context write only (the session's last batch)
    void * ev_wait, * ev_done;    // hipEvent_t (nullable)
} dflash2_fast_chain_args;
int dflash2_fast_chain_run(const dflash2_fast_chain_args * a);
// device probabilities of the last draft step of device slot dv (row s * DFLASH2_FAST_MASK + i, draft i + 1 of slot s)
const float * dflash2_fast_last_prob(int dv);

// Both run on the device of the calling thread (one state per device, one call at a time per process).
// Each call syncs its own stream before it returns.
int dflash2_fast_draft_run(const dflash2_fast_draft_args * a);
int dflash2_fast_ctx_run(const dflash2_fast_ctx_args * a);
// Ring slots are overwritten by position, so nothing is cleared. Ignores seq outside 0 .. 3.
void dflash2_fast_reset(int seq);
// Returns the function for "dflash2_fast_draft_run", "dflash2_fast_ctx_run" or "dflash2_fast_reset"; else null.
void * dflash2_fast_proc_address(const char * name);

#ifdef __cplusplus
}
#endif

#endif // DFLASH2_FAST_H
