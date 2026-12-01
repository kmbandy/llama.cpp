// inkling-fast.h -- C API of the dedicated Inkling-2 (inkling2_loop) execution path, gfx1201.
//
// One header = the contract between the kernel files (ik-gemv.cu, ik-attn.cu, ik-small.cu, ik-moe.cu) and the
// host engine (src/llama-inkling-fast.cpp). Every entry point:
//   - takes T = tokens in this call (decode T=1, verify T<=16, prefill chunk T<=IKF_MAX_CHUNK) and a hipStream_t,
//   - is host-sync free and hipGraph-capturable (no hipMalloc, no hipMemcpy to host, no host reads of device data),
//   - reads device-side scalars (position, ids) from device pointers, never as host args, so one captured decode
//     graph replays at every position,
//   - returns false only on an unsupported shape (checked on the host from host args).
// Activations: f32 row-major [T][n] unless stated. Weights: the model's own device tensors, ggml layout
// (BF16 / F32 row-major [rows][K], K contiguous); experts in the radiance packed layouts
// (nvfp4_radiance_layout.h, ml8fp8_moe_layout.h) -- the engine never keeps a second copy of any weight.

#ifndef INKLING_FAST_H
#define INKLING_FAST_H

#include <hip/hip_runtime.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
// ML8_4 block layout for SC scales per 256-value block (SC = 1 or 2); see the KV format comment above.
template <int SC> struct ikf_ml8_layout {
    static_assert(SC == 1 || SC == 2, "ikf ml8_4: SC must be 1 or 2");
    static constexpr int IDX  = 2 * SC;          // offset of the 128 index bytes in a block
    static constexpr int SGN  = 2 * SC + 128;    // offset of the 32 sign bytes in a block
    static constexpr int BLK  = 2 * SC + 160;    // block bytes (162 or 164)
    static constexpr int ROW  = 4 * BLK;         // bytes per position per K (or V): 648 or 656
    static constexpr int UNITS = 16 * (ROW / 8); // uint2 units of one 16-slot tile of K (or V) rows
};
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define IKF_MAX_CHUNK 4096  // prefill chunk; SWA ring capacity = window + IKF_MAX_CHUNK (2048 -> 4096 for TP2 prefill sub-chunks of 2048)
#define IKF_MAX_SEG   8     // segments per multi-GEMV launch
#define IKF_MAX_STATES 8    // attention-residual states mixed at once (blocks + cur)

// Multi-sequence batches (T <= IKF_MS_T). The engine keeps per-sequence state side by side: KV rows of sequence s at
// cache rows [s*cap, (s+1)*cap) of every visit, conv history of sequence s at conv_state + s*conv_seq floats. A batch
// may mix sequences; the tokens of one sequence are contiguous with increasing positions. ms (device int32, 3 rows of
// IKF_MS_T): ms[t] = sequence of token t, ms[IKF_MS_T + t] = batch index of the first token of t's sequence segment,
// ms[2*IKF_MS_T + t] = tokens in that segment. ms == null: one sequence at the base pointers (offsets applied by the
// caller), segment = the whole batch -- the only form allowed for T > IKF_MS_T.
// IKF_MS_T is the table capacity (max T with a table). The engine picks the runtime cap (IKF_T_MAX, 16..32).
#define IKF_MS_T 32

// KV cache formats. Default ml8_4 = turbo4_fp8_bs256-style blocks (ggml-common.h block_turbo4_fp8_bs256 is the
// 1-scale ancestor): block of 256 elements = 2*SC B fp16 scales | 128 B 4-bit centroid indices (element 2p low nibble,
// 2p+1 high) | 32 B sign bits (element j sign = bit j%8 of sign byte j/8); value = sign * lut[idx] * scale,
// lut = 16 E4M3. SC = scales per block (kv_sc field; engine env IKF_KV_SCALES):
//   SC = 2 (default, 164 B): scales[0] for elements 0..127, scales[1] for 128..255, i.e. one fp16 scale per 128-value
//                            kv head (block = 2 heads). Layout: [0..3] scales | [4..131] indices | [132..163] signs.
//   SC = 1 (legacy, 162 B):  one fp16 scale per 256 values. Layout: [0..1] scale | [2..129] indices | [130..161] signs.
// Index and sign addressing is the same in both (same nibble/sign bit order); only the scale lookup and the block-relative
// offsets of the index and sign bytes (ikf_ml8_layout<SC>::IDX, ::SGN) differ.
// Element e of block b, scale index = (e % 256) / (256 / SC). One position = 8 kv heads x 128 = 1024 elements = 4
// blocks: row = 4 * BLK bytes (656 B for SC = 2, 648 B for SC = 1), K and V separately. No row padding; every block
// starts at a multiple of 2 bytes (BLK is even), 4 bytes for SC = 2.
// HPB = 1 (split slabs, ikf_attn_args::kv_hpb, SC = 2 only): one block per kv head of 88 B: [0..63] index nibbles |
// [64..79] sign bytes | [80..81] fp16 scale | [82..87] pad (88 = 8-byte multiple: 8-byte row loads). Same index, sign and scale per element as the 2-head block.
#define IKF_ML8_BLOCK_BYTES_1S 162
#define IKF_ML8_ROW_BYTES_1S   648
#define IKF_ML8_BLOCK_BYTES_2S 164
#define IKF_ML8_ROW_BYTES_2S   656
enum ikf_kvfmt { IKF_KV_BF16 = 0, IKF_KV_ML8_4 = 1 };

// ---------------------------------------------------------------------------------------------------------------
// 1. Dense projections (ik-gemv.cu, agent A1)
// ---------------------------------------------------------------------------------------------------------------
// Weight dtype of a segment.
enum ikf_wtype { IKF_W_BF16 = 0, IKF_W_F32 = 1, IKF_W_ML8 = 2 };
// IKF_W_ML8: GGML_TYPE_ML8_FP8 weights after ikf_ml8_repack (in place, same bytes): [rows][K] OCP e4m3 bytes, then
// [rows][K/32] fp16 scales (value = e4m3 * scale of its 32-element K group). K % 32 == 0.

// One segment: y[t][0..rows) (+)= W[rows][K] . x[t][0..K)   (x row stride x_ld, y row stride y_ld, in elements)
struct ikf_seg {
    const void * W;      int wtype;  int rows;  int K;
    const float * x;     int x_ld;
    float * y;           int y_ld;
    int accumulate;      // 1: y += result (residual fused), 0: y = result
};
// All segments in ONE launch (decode/verify, T <= 16). Bandwidth target >= 80% of 640 GB/s on the 2304x3072 class;
// must not hit the RDNA4 grid.x %256 slowdown (pad/stripe the grid). T in 1..16, each weight read once for all T.
bool ikf_gemv_multi(const struct ikf_seg * segs, int n_seg, int T, hipStream_t st);

// Prefill: y[T][rows] = x[T][K] . W^T, BF16 weights, f32 in/out (hipBLASLt or WMMA kernel; caller provides workspace).
bool ikf_gemm_bf16(const void * W, int rows, int K, const float * x, int x_ld, float * y, int y_ld, int T,
                   int accumulate, void * ws, size_t ws_bytes, hipStream_t st);
size_t ikf_gemm_ws_bytes(int rows, int K, int T_max);
// W14 prefill (T > 16): x converted to bf16 ONCE per distinct input (x16 = [T][K] contiguous, K = row stride; K % 4 == 0,
// x 16-byte aligned), then one rocBLAS GEMM per weight on the converted rows (no per-segment conversion).
bool ikf_cvt_bf16(const float * x, int x_ld, int T, int K, uint16_t * x16, hipStream_t st);
bool ikf_gemm_bf16_x16(const void * W, int rows, int K, const uint16_t * x16, int x16_ld, float * y, int y_ld, int T,
                       int accumulate, hipStream_t st);
bool ikf_ctrl_gfo(const uint16_t * gt16, int gt_ld, const uint16_t * const * wg, const uint16_t * const * wf, int nc,
                  const float * cur, const float * msg, float * o, const float * nw0, const float * nw1, const float * nw2,
                  float * normed, float eps, int rows, int rows_per_w, int rows_per_j, int D, hipStream_t st);
bool ikf_gemm_ml8_x16(const void * W, int rows, int K, const uint16_t * x16, int x_ld, void * y, int y_ld, int T, int accumulate,
                      int out16, hipStream_t st);
bool ikf_gemm_bf16_x16_o16(const void * W, int rows, int K, const uint16_t * x16, int x16_ld, uint16_t * y16, int y_ld,
                           int T, hipStream_t st);
// ML8 weights. ikf_ml8_repack rewrites a GGML_TYPE_ML8_FP8 tensor ([rows][K/32] blocks of fp16 scale + 32 e4m3) in
// place into the IKF_W_ML8 layout above; tmp: device scratch of rows*K*34/32 bytes. Not idempotent: call once per tensor.
// ikf_ml8_to_bf16 dequantizes a repacked weight into w16 [rows][K] bf16 (prefill: then ikf_gemm_bf16_x16).
bool ikf_ml8_repack(void * W, int rows, int K, void * tmp, hipStream_t st);
bool ikf_ml8_to_bf16(const void * W, int rows, int K, uint16_t * w16, hipStream_t st);
// bf16 W [rows][K] -> IKF_W_ML8 layout in dst (device; rows*K + rows*K/32*2 bytes): the LM head copy (IKF_HEAD_ML8).
// Same numerics as quantize_row_ml8_fp8_ref. The source is not modified.
bool ikf_ml8_quantize_bf16(const void * W, int rows, int K, void * dst, hipStream_t st);
// F32 W [rows][K] . x[T][K]^T (rocBLAS SGEMM, FP32): router logits at T > 16 (ikf_router uses it internally).
bool ikf_gemm_f32(const float * W, int rows, int K, const float * x, int x_ld, float * y, int y_ld, int T,
                  int accumulate, hipStream_t st);

// ---------------------------------------------------------------------------------------------------------------
// 2. Small fused ops (ik-small.cu, agent A3). Inkling math is defined by src/models/inkling2.cpp; match it.
// ---------------------------------------------------------------------------------------------------------------
// Attention-residual mix (inkling2.cpp graph::mix) fused with the following RMSNorms:
//   states s_0..s_{n-1} (each [T][D] f32; the last one is cur), each RMS-normed (eps 1e-6) -> scores with query q_j
//   (D, scaled 1/sqrt(D)) -> softmax over states -> out_j = sum_i p_i * rmsnorm(s_i)  (the NORMED states, as mix does).
//   States order: newest block first, cur LAST (inkling2.cpp:181-183).
//   For j in 0..n_q-1: mixed_j -> written to mix_out[j] (raw, needed by the controllers) if non-null, and
//   rmsnorm(mixed_j, eps) (* norm_w[j] if non-null) written to normed_out[j] if normed_out[j] non-null.
bool ikf_mix_rms(const float * const * states, int n_states, const float * query /*[n_q][D]*/, int n_q,
                 float * const * mix_out, float * const * normed_out, const float * const * norm_w, float eps,
                 int T, int D, hipStream_t st);

// Loop messages of a pass for ALL core layers in one launch: for core layer c (0..n_core-1) and controller j (0..3),
// msg[c][j][T][D] = mix(bank states, msg_query[c] row j). msg_query[c]: [4][D] f32. bank_out (prev pass output)
// is the LAST state (inkling2-loop.cpp:95-111). j = 0 q, 1 k, 2 v, 3 ffn.
bool ikf_loop_messages(const float * const * bank, int n_bank, const float * const * msg_query, int n_core,
                       float * msg /*[n_core][4][T][D]*/, int T, int D, hipStream_t st);

// Controller input: pair[t] = concat(rmsnorm(cur[t]), rmsnorm(msg[t])) (eps 1e-6), [T][2D]. The rank-64 down GEMV
// and the gain/forget GEMVs go through ikf_gemv_multi; then the blend below.
bool ikf_ctrl_pair(const float * cur, const float * msg, float * pair, int T, int D, hipStream_t st);
// gain/forget PRE-activation. out = cur - tanh(forget)*cur + tanh(gain)*msg, then optional rmsnorm(out)*norm_w -> normed (null = skip).
bool ikf_ctrl_blend(const float * cur, const float * msg, const float * gain, const float * forget, float * out,
                    const float * norm_w, float * normed, float eps, int T, int D, hipStream_t st);

// W5 fused entry points (T = 1 unless stated). Same math as the calls they replace; see ik-small.cu.
// Mix + pair rows for the loop controllers: mix_out (raw, optional), pair [n_q][T][2D] = [rmsnorm(mix_j) | rmsnorm(msg_j)]
// with msg [n_q][T][D] (query j at msg + j*T*D). Replaces ikf_mix_rms + ikf_ctrl_pair. Any T <= IKF_MAX_CHUNK.
bool ikf_mix_pair(const float * const * states, int n_states, const float * query, int n_q, const float * msg,
                  float * const * mix_out, float * pair, int T, int D, hipStream_t st);
// T = 1 only. z = conv(x) (+res) with the conv state update (ikf_post_conv), then the mix over states[0..n_states),
// states[n_states-1] MUST equal z. Outputs as ikf_mix_rms (mix_out / normed_out / norm_w) and optional pair rows
// (msg [n_q][D], pair [n_q][2D]). copy: optional second destination of z (block push). Fuses post_conv + mix_rms.
bool ikf_post_mix(const float * x, const float * conv_w, float * conv_state, int ch_offset, int n_ch_state, int L,
                  const float * res, float * z, float * copy, const float * const * states, int n_states,
                  const float * query, int n_q, const float * msg, float * const * mix_out, float * const * normed_out,
                  const float * const * norm_w, float * pair, float eps, int T, int D, hipStream_t st);
// Same with a multi-sequence table: the conv history is conv_state + ms[0] * conv_seq (ms null = ikf_post_mix).
bool ikf_post_mix_ms(const float * x, const float * conv_w, float * conv_state, int ch_offset, int n_ch_state, int L,
                     const float * res, float * z, float * copy, const float * const * states, int n_states,
                     const float * query, int n_q, const float * msg, float * const * mix_out, float * const * normed_out,
                     const float * const * norm_w, float * pair, float eps, const int32_t * ms, size_t conv_seq,
                     int T, int D, hipStream_t st);
// Stacked full-layer blend: cur/msg/gain/forget are [3T][D] (controller j = rows j*T..), normed row r uses norm_w[r/T].
bool ikf_ctrl_blend3(const float * cur, const float * msg, const float * gain, const float * forget, float * out,
                     const float * const * norm_w, float * normed, float eps, int T, int D, hipStream_t st);
// Router: logits[t][e] = gate[e].x[t] (F32 gate [n_expert][D], n_expert % 8 == 0, <= 256), then the ikf_route
// selection/weights/ptr tables. Replaces the router gemv + ikf_route pair (one launch).
bool ikf_router(const float * x, const float * gate, float * logits, const float * bias, int n_expert, int k,
                float w_scale, int32_t * ids, float * w, const uint8_t * gu_packed, int64_t gu_estride,
                const uint8_t * dn_packed, int64_t dn_estride, const uint8_t ** gu_ptr, const uint8_t ** dn_ptr,
                int T, int D, hipStream_t st);

// Attention prep for one visit (inkling2.cpp build_layer, the block before build_attn), all T tokens:
//   k/v short conv (weights [D_kv][L] ggml ne0=L, causal over the conv history + this chunk, dynamic taps for full
//   layers from kdyn/vdyn [T][n_head_kv*L], residual, scale 1/sqrt((dyn?2:1)*L+1)), updates conv_state;
//   q clip (per-channel q_clip [n_head][hd], L2 threshold qk_clip), k clip (no scale), v rmsnorm (eps_rms),
//   r clip (rel_clip [n_head][n_rel], threshold rel_clip), tau multiply of q and r on full layers;
//   writes K,V into the visit's cache at device position pos[t] (ring index pos % cap for SWA), format kv_fmt:
//     IKF_KV_BF16:  [cap][n_head_kv][hd] uint16 bf16 (k_cache / v_cache), written directly.
//     IKF_KV_ML8_4: K and V rows are first written as f32 to kv_tmp [T][2*n_head_kv*hd] (K | V per row), then a
//                   quantize kernel (ik-small.cu ikf_kv_quant_k, port of k_set_rows_turbo4_fp8_bs256, set-rows.cu)
//                   writes [cap][4] blocks x 162 B into k_cache / v_cache with k_lut / v_lut (device, 16 bytes each).
//   writes q_out [T][n_head][hd] f32 and r_out [T][n_head][n_rel] f32 for the attention kernel.
struct ikf_attn_prep_args {
    const float * q; const float * k; const float * v; const float * r;   // raw projections [T][...]
    const float * kdyn; const float * vdyn;                               // null on SWA layers
    const float * k_conv_w; const float * v_conv_w; const float * q_clip_w; const float * rel_clip_w;
    float * conv_state;      // this visit's history, ggml layout index ch*(L-1)+k (ne0 = L-1), K at channel 0, V at D_kv
    void * k_cache; void * v_cache; int cap; int is_swa;   // see kv_fmt
    int kv_fmt;              // ikf_kvfmt
    const uint8_t * k_lut; const uint8_t * v_lut;          // ML8_4: device LUTs (16 E4M3 bytes), this visit
    float * kv_tmp;          // ML8_4: scratch [T][2*n_head_kv*hd] f32
    const int32_t * pos;     // device [T]
    float * q_out; float * r_out;
    int n_head, n_head_kv, hd, n_rel, L;
    float qk_clip, rel_clip, eps_rms, log_scale_alpha; int log_scale_floor;
    int kv_rot;              // ML8_4 only: 1 = normalized Walsh-Hadamard rotation of K and Q per head (q.k unchanged)
    int kv_sc;               // ML8_4 only: fp16 scales per 256-value block, 1 or 2 (see the KV format comment)
    const int32_t * ms;      // multi-sequence table (see IKF_MS_T) or null
    size_t conv_seq;         // floats between the conv histories of consecutive sequences (ms != null)
    float * cs;              // IKF_CSFOLD: K / V conv steps of this visit (ikf_conv_steps layout), null: none
    size_t cs_seq, cs_step;  // cs: floats between sequences / between steps (step j at (j-1) * cs_step)
    int c1;                  // > 0: full-layer rows with p >= c1 go to the *_hi buffers (ml8_4 only; KV spill)
    void * k_hi_cache;       // pre-biased (KS - c1 * ROW), may be peer-mapped dev0 memory
    void * v_hi_cache;
    int cap_hi;              // rows per seq of the hi buffer (n_ctx - c1)
};
bool ikf_attn_prep(const struct ikf_attn_prep_args * a, int T, hipStream_t st);

// Short conv + residual for the attention output and the FFN output (post convs), fused with the residual update
// of inkling2.cpp: c = (x + conv(x)) / sqrt(L+1) (inkling2.cpp:237; channel offset into conv_state), then
// out = res + c if res != null else c.
bool ikf_post_conv(const float * x, const float * conv_w, float * conv_state, int ch_offset, int n_ch_state, int L,
                   const float * res, float * out, int T, int D, hipStream_t st);
// Same with a multi-sequence table (ms, conv_seq: see IKF_MS_T; ms null = ikf_post_conv).
bool ikf_post_conv_ms(const float * x, const float * conv_w, float * conv_state, int ch_offset, int n_ch_state, int L,
                      const float * res, float * out, const int32_t * ms, size_t conv_seq, int T, int D, hipStream_t st);
// Conv history after each prefix of a T-token batch (fast rewind). x [T][ld] conv input, channels ch_offset.. of
// conv (+ sequence * conv_seq, ms as above). dst[q][j-1][ch*(L-1) + k] = history after j tokens of q's segment, with
// sequence strides dst_seq / dst_step in floats. Read-only on conv: run before the op that updates it.
bool ikf_conv_steps(const float * x, int ld, int C, int ch_off, int L, const float * conv, size_t conv_seq, float * dst,
                    size_t dst_seq, size_t dst_step, const int32_t * ms, int T, hipStream_t st);

// Router: logits = gate_inp(F32 [n_expert][D]) . x via ikf_gemv_multi; this does sigmoid, +bias for the selection
// only, top-k, normalize the selected sigmoid weights (eps 1e-20), * w_scale; writes ids [T][k] int32, w [T][k] f32,
// and the per-slot expert pointer table for the MoE kernels (ptr[t*k+s] = packed + ids*estride) for both blobs.
bool ikf_route(const float * logits, const float * bias, int n_expert, int k, float w_scale, int32_t * ids,
               float * w, const uint8_t * gu_packed, int64_t gu_estride, const uint8_t * dn_packed, int64_t dn_estride, /* estrides in BYTES */
               const uint8_t ** gu_ptr, const uint8_t ** dn_ptr, int T, hipStream_t st);

// Final head: logits[t][0..n_vocab_out) = cap*tanh((W.x)/cap) -- via ikf_gemv_multi then this softcap (in place).
bool ikf_softcap(float * logits, int n, int ld, float cap, int T, hipStream_t st);

// ---------------------------------------------------------------------------------------------------------------
// 3. Attention (ik-attn.cu, agent A2)
// ---------------------------------------------------------------------------------------------------------------
// out[t][h][hd] = softmax_j( scale*q.k_j + bias(h, d_tj) ; with sink logit sink[t][h] ) . v_j, then * sigmoid(gate)
//   d_tj = pos[t] - pos_j (causal, j <= t; SWA: d < window). bias(h,d) = sum_r r[t][h][r]*rel_bias[r][d] for
//   d < extent, 0 otherwise (the ggml_pad row). Sink = an extra logit with zero value vector.
//   GQA n_head/n_head_kv. KV per kv_fmt (see ikf_attn_prep_args); SWA ring index = pos % cap.
//   ML8_4 keys/values are dequantized in-kernel with k_lut / v_lut (f32 LDS copies); bf16 is read as before.
//   Decode/verify (T<=16): split-KV + combine, the combine applies the sigmoid(gate) multiply.
//   Prefill (T up to IKF_MAX_CHUNK): flash-style tiles with the same bias, attending to the cache (earlier chunks)
//   plus this chunk (already written by ikf_attn_prep).
struct ikf_attn_args {
    const float * q; const float * r; const float * sink; const float * gate;   // [T][...]; sink RAW (enters as scale*sink),
                                                                            // gate pre-sigmoid
    const float * rel_bias;            // [extent][n_rel] f32 (ggml ne0 = n_rel)
    const void * k_cache; const void * v_cache; int cap; int is_swa; int window; int extent;
    int kv_fmt;                        // ikf_kvfmt
    const uint8_t * k_lut; const uint8_t * v_lut;   // ML8_4 only (device, 16 bytes each)
    const int32_t * pos;               // device [T]; keys are positions max(0, pos-window+1) .. pos[t]
    float * out;                       // [T][n_head*hd]
    int n_head, n_head_kv, hd, n_rel; float scale;
    void * ws; size_t ws_bytes;        // split-KV partials
    int kv_sc;                         // ML8_4 only: fp16 scales per 256-value block, 1 or 2 (must match the cache)
    const int32_t * ms;                // multi-sequence table (see IKF_MS_T) or null: token t reads cache rows of
                                       // sequence ms[t] (rows ms[t]*cap ..)
    int multi;                         // host: 1 = the batch holds more than one sequence (per-token kernels)
    int seg_all;                       // host: 1 = every segment has GQA * len <= 16 * seg_nt (IKF_ATT_FUSE: no SKIPFIT launch)
    int seg_nt;                        // host: query tiles (16 rows each) per kv head of the shard segment kernel, 1..3
                                       // (ceil(GQA * longest segment / 16)); 0 or 1 = the 16-row kernel. Shard (4 kv heads) only
    const struct ikf_attn_prep_args * prep;   // IKF_ATT_PREPFOLD: this visit's prep (folded into the seg kernel, or run
                                       // by ikf_attn before it); null: none
    int kv_hpb;                        // split entry points only: kv heads per ml8 block, 0 or 2 = the block layout of
                                       // the KV format comment, 1 = one 88 B block per head (SC = 2, n_head_kv 3 or 5)
    int kv_split_mult;                 // kv_hpb 1 only: key-split multiplier, 0 = auto (1), 1..8 explicit
    int k_lo;                          // first key position considered (0 = today); full layers only
    int k_hi;                          // one past last key position considered; <= 0 = unbounded (today)
    const float * x_acc;               // optional extra partial for the combine: [T][n_head][hd] f32, null = none
    const float * x_ml;                // its (m, l): [T][n_head][2] f32 (m = -inf, l = 0 => contributes nothing)
};
bool ikf_attn(const struct ikf_attn_args * a, int T, int n_kv_max /*host upper bound on keys*/, hipStream_t st);
// ws layout: ns_ws * T * n_head * (hd + 2) floats, ns_ws = split count planned for n_kv_max (see ik-attn.cu
// ikf_attn_plan): ns = min(ceil(n_kv / 256), 128) decode (T<=16), min(ceil(n_kv / 1024), 16) prefill (T>16).
// Bounded: <= 128 splits per kv head at decode, <= 16 at prefill; keys per split grow with n_kv instead.
size_t ikf_attn_ws_bytes(int T, int n_head, int hd, int n_kv_max);
// Cross-device split entry points (phase 1): single sequence, ML8_4, T 1..4, non-fused decode path. The split plan is
// the full-attention one (SWA n_eff is applied by the two calls below, not here).
//   ikf_attn_split_plan: ns splits of kps keys each, as ikf_attn plans them for n_kv_max.
//   ikf_attn_splits: runs splits [s_lo, s_hi) only and writes their partials to a->ws at their normal offsets (a->ws may
//     be a peer pointer). No combine. Empty range: true, no launch.
//   ikf_attn_combine_only: the combine over all ns splits of a->ws into a->out (sink, gate), as ikf_attn does.
bool ikf_attn_split_plan(int T, int n_kv_max, int * ns, int * kps);
bool ikf_attn_splits(const struct ikf_attn_args * a, int T, int n_kv_max, int s_lo, int s_hi, hipStream_t st);
bool ikf_attn_combine_only(const struct ikf_attn_args * a, int T, int n_kv_max, hipStream_t st);
// KV spill (full layers, ml8_4, single sequence or ms table, T 1..IKF_MAX_CHUNK; no fused variants, prep = null):
//   ikf_attn_part1: the non-fused split kernels of ikf_attn over a->k_lo..a->k_hi into a->ws (ws = ikf_attn_ws_bytes).
//   ikf_attn_part2: the combine of part1's ws (+ a->x_acc / x_ml as one more split), sink, gate -> a->out.
//     part1 and part2 must get the same n_kv_max (it fixes the ws layout). With x_acc null, part1 + part2 == ikf_attn
//     non-fused (bit-identical).
//   ikf_attn_partial: part1, then one merge into acc_out [T][n_head][hd] (relative to merged m) and ml_out [T][n_head][2]
//     (m, l). No sink, no gate. Output may be peer memory. Empty (m = -inf) rows write (acc 0, m -inf, l 0).
bool ikf_attn_part1(const struct ikf_attn_args * a, int T, int n_kv_max, hipStream_t st);
bool ikf_attn_part2(const struct ikf_attn_args * a, int T, int n_kv_max, hipStream_t st);
bool ikf_attn_partial(const struct ikf_attn_args * a, int T, int n_kv_max, float * acc_out, float * ml_out, hipStream_t st);
// KV spill handshake (ik-xdev.cu): one-thread kernels, graph capturable. signal: *flag = *base + ofs (system fence).
// wait: spins until (int)(*flag - (*base + ofs)) >= 0; spin limit sets *err = 1 (err may be null) and returns.
// Returns 0 on launch success, -1 on bad args or launch failure.
int ikf_spill_signal(unsigned * flag, const unsigned * base, unsigned ofs, hipStream_t st);
int ikf_spill_wait(const unsigned * flag, const unsigned * base, unsigned ofs, unsigned * err, hipStream_t st);
// kv_hpb 1 sizing: ws bytes of the split entry points (fixed xs stride), and their split plan (ns, kps) for these args.
size_t ikf_attn_ws_bytes_xs(int T, int n_head, int hd, int n_kv_max);
bool ikf_attn_split_plan_xs(const struct ikf_attn_args * a, int T, int n_kv_max, int * ns, int * kps);

// W14 situ for prefill row counts: same math as ikf_situ (ik-engine-misc.cu), float4 lanes. Needs F % 4 == 0,
// n_flat <= 65535, 16-byte aligned gu and h; returns false otherwise (caller falls back to ikf_situ).
bool ikf_situ_pf(const float * gu, const float * w, float * h, int64_t n_flat, int F, float beta, float lb,
                 hipStream_t st);

// ML8_4 KV LUTs (ik-engine-misc.cu, wraps mt_turbo_fp8::init / get_lut_device_ptr_on). ikf_kv_init registers the
// model fingerprint {arch "inkling2_loop", n_layer, n_embd, head_dim, n_kv_heads} and returns false when the
// registry cannot initialize or MT_TURBO_FP8_HADAMARD is set (Hadamard K rotation is not implemented here).
// ikf_kv_lut(layer, which) returns the device pointer of the 16-byte E4M3 LUT (which 0 = K, 1 = V) on the current
// device, or nullptr. Layer = visit slot.
bool ikf_kv_init(int n_layer, int n_embd, int head_dim, int n_kv_heads);
const uint8_t * ikf_kv_lut(int layer, int which);

// ---------------------------------------------------------------------------------------------------------------
// 4. MoE (ik-moe.cu, agent A4). Weights in the radiance packed layouts; ptr tables from ikf_route.
// ---------------------------------------------------------------------------------------------------------------
// IKF_E_NVFP4W: NVFP4 radiance blobs in the W16 order (RDNA4_NVFP4_W16=1, nvfp4_radiance_layout.h)
enum ikf_etype { IKF_E_NVFP4R = 0, IKF_E_ML8FP8 = 1, IKF_E_NVFP4W = 2 };
// h[t*k+s][0..F) = situ(gate, up) * w[t][s] where [gate|up] = Wgu(ptr) . x[t]  (Wgu rows 2F: gate rows 0..F, up F..2F
//   -- llama-graph.cpp:4015-4019), situ(g,u) = beta*tanh(g/beta)*sigmoid(g) * lb*tanh(u/lb).
//   The graph applies the routing weight after down (llama-graph.cpp:4169); down is linear, so applying it here
//   to h is exact up to f32 rounding.
bool ikf_moe_gate_up(int etype, const uint8_t * const * gu_ptr, const float * x, const float * w, int k, int D, int F,
                     float beta, float lb, float * h, int T, hipStream_t st);
// y[t] (=|+=) sum_s Wd(ptr[t*k+s]) . h[t*k+s]   -- the top-k combine is in-kernel (no atomics: one block owns rows
// of one token and loops the k slots), accumulate=1 adds into y (residual).
bool ikf_moe_down(int etype, const uint8_t * const * dn_ptr, const float * h, int k, int F, int D, float * y,
                  int accumulate, int T, hipStream_t st);
// Grouped variant for T >= 2 (one call replaces ikf_moe_gate_up + ikf_moe_down): distinct experts in the batch are
// bucketed on device and each expert's weights are read once for all pairs routed to it. y (=|+=) as ikf_moe_down.
// h is the gate_up scratch [T*k][F] (same as above). Scratch is in __device__ globals: calls must share one stream.
bool ikf_moe_grouped(int etype, const uint8_t * const * gu_ptr, const uint8_t * const * dn_ptr, const float * x,
                     const float * w, int k, int D, int F, float beta, float lb, float * h, float * y,
                     int accumulate, int T, hipStream_t st);
// Expert-dedup variant of ikf_moe_grouped (T = 2..16, IKF_MOE_DEDUP): same arguments, scratch and contract.
bool ikf_moe_dedup(int etype, const uint8_t * const * gu_ptr, const uint8_t * const * dn_ptr, const float * x,
                   const float * w, int k, int D, int F, float beta, float lb, float * h, float * y, int accumulate,
                   int T, hipStream_t st);
// WMMA grouped variant (T = 2..16): every distinct expert of the batch read once, bf16 WMMA with exact weights and
// hi/lo-split activations. y (=|+=) as ikf_moe_down. Scratch in __device__ globals: calls must share one stream.
bool ikf_moe_wmma(int etype, const uint8_t * const * gu_ptr, const uint8_t * const * dn_ptr, const float * x,
                  const float * w, int k, int D, int F, float beta, float lb, float * y, int accumulate, int T,
                  hipStream_t st);
// ikf_moe_wmma with skip_null (IKF_EXPERT_SPLIT): null gate pointers are not computed and add nothing (rfp-moe.cu).
bool ikf_moe_wmma_x(int etype, const uint8_t * const * gu_ptr, const uint8_t * const * dn_ptr, const float * x,
                    const float * w, int k, int D, int F, float beta, float lb, float * y, int accumulate, int T,
                    hipStream_t st, int skip_null, const int32_t * drop_ids, int drop_ge, int defer);
// Prefill T > 16 uses the existing radiance grouped GEMMs (rdna4_gemm_nvfp4_radiance_moe / ml8fp8 equivalent)
// with ids from ikf_route; the engine calls those directly.

#ifdef __cplusplus
}
#endif

#endif // INKLING_FAST_H
