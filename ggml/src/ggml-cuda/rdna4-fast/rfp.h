// rfp.h -- RDNA4 fast-path kernel library (gfx1201, wave32, HIP): model-independent building blocks shared by the
// dedicated model engines (src/llama-inkling-fast.cpp first). Model-specific kernels (attention variants, mixes,
// controllers, ...) live with their model (ggml-cuda/inkling/ for Inkling-2) and call into this library.
//
// Conventions (same as inkling-fast.h):
//   - every entry point takes T = tokens of the call and a hipStream_t, is host-sync free and hipGraph-capturable,
//     and returns false only on an unsupported shape / argument (checked on the host);
//   - activations f32 row-major [T][n]; weights stay in the model's own device tensors (no second copy);
//   - scratch is in __device__ globals: calls that share scratch must be ordered on one stream.
// Exposed to libllama through ggml_backend_reg_get_proc_address (rfp_proc_address).

#ifndef RFP_H
#define RFP_H

#include <hip/hip_runtime.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---------------------------------------------------------------------------------------------------------------
// 1. Dense weights
// ---------------------------------------------------------------------------------------------------------------
// Weight formats of a dense segment.
//   RFP_W_BF16: ggml BF16 [rows][K].
//   RFP_W_F32:  ggml F32  [rows][K].
//   RFP_W_ML8:  GGML_TYPE_ML8_FP8 after rfp_ml8_repack (in place, same bytes): [rows][K] OCP e4m3, then
//               [rows][K/32] fp16 scales (value = e4m3 * scale of its 32-element K group). K % 32 == 0.
enum rfp_wtype { RFP_W_BF16 = 0, RFP_W_F32 = 1, RFP_W_ML8 = 2 };

// y[t][0..rows) (+)= W[rows][K] . x[t][0..K)  (x row stride x_ld, y row stride y_ld, in elements).
// Layout-identical to ikf_seg (inkling-fast.h).
struct rfp_seg {
    const void * W;      int wtype;  int rows;  int K;
    const float * x;     int x_ld;
    float * y;           int y_ld;
    int accumulate;      // 1: y += result, 0: y = result
};
#define RFP_MAX_SEG 8

// Multi-token GEMV on the matrix cores, T = 2..16 tokens, up to RFP_MAX_SEG segments in one launch. Weights enter the
// bf16 WMMA exactly (bf16 as stored, e4m3 widened; ML8 group scales applied in f32), x is split into bf16 hi + lo
// (~16-bit activations), f32 accumulate. Segments need wtype BF16 or ML8, K % 32 == 0, 16-byte aligned W and x,
// x_ld % 4 == 0. Low-row segments split K across blocks (deterministic last-block sum).
bool rfp_gemv_wmma(const struct rfp_seg * segs, int n_seg, int T, hipStream_t st);

// v3 of the same GEMV (IKF_GEMV_V3=1): persistent blocks over the 64-row tiles of all segments, x chunks staged in
// LDS, weight loads in flight per wave. Same numerics; no split-K. False when unsupported or while recording.
bool rfp_gemv_v3(const struct rfp_seg * segs, int n_seg, int T, hipStream_t st);

// In-place repack of a GGML_TYPE_ML8_FP8 tensor ([rows][K/32] blocks of fp16 scale + 32 e4m3) into the RFP_W_ML8
// layout. tmp: device scratch of rows*K*34/32 bytes. Not idempotent: once per tensor.
bool rfp_ml8_repack(void * W, int rows, int K, void * tmp, hipStream_t st);
// Dequantize an RFP_W_ML8 weight into w16 [rows][K] bf16 (prefill: then a bf16 GEMM).
bool rfp_ml8_to_bf16(const void * W, int rows, int K, uint16_t * w16, hipStream_t st);

// ---------------------------------------------------------------------------------------------------------------
// 2. Routed experts (MoE)
// ---------------------------------------------------------------------------------------------------------------
// Expert blob formats (one blob per expert matrix, located through per-pair pointer tables):
//   RFP_E_NVFP4R: radiance NVFP4 (aiter-integration/rdna4_fp8_gemm/nvfp4_radiance_layout.h)
//   RFP_E_ML8FP8: radiance ML8 FP8 (ml8fp8_moe_layout.h)
// Both are stored in WMMA A-fragment order, so a lane's word is its fragment.
//   RFP_E_NVFP4W: NVFP4 radiance values in the 16-byte lane layout (nvfp4r_w16_* in nvfp4_radiance_layout.h): per
//                 (16-row tile, quad of 16-K groups) a lane's 4 W words are one uint4 and its 4 scale bytes one u32.
//                 V2 paths only (variants 1 and 3).
enum rfp_etype { RFP_E_NVFP4R = 0, RFP_E_ML8FP8 = 1, RFP_E_NVFP4W = 2 };

// Gated activation h = act(g, u) applied to the gate (g) and up (u) projections.
//   RFP_ACT_SITU:   a*tanh(g/a)*sigmoid(g) * b*tanh(u/b)    (b <= 0: plain u)   (Inkling-2 LLM_FFN_SITU)
//   RFP_ACT_SWIGLU: silu(g) * u
//   RFP_ACT_GEGLU:  gelu_tanh(g) * u
enum rfp_act { RFP_ACT_SITU = 0, RFP_ACT_SWIGLU = 1, RFP_ACT_GEGLU = 2 };

struct rfp_moe_desc {
    int etype;                       // rfp_etype, all experts of the layer
    int act;                         // rfp_act
    float act_a, act_b;              // SITU beta, lb (unused otherwise)
    int D, F;                        // model width, expert width. D % 128 == 0, F % 128 == 0, D <= RFP_MOE_MAX_D, F <= RFP_MOE_MAX_F
    int k, T;                        // experts per token (<= 16), tokens (1..16)
    // per (token, slot) pair p = t*k + s: expert blob pointers (as written by the router)
    const uint8_t * const * gate_ptr;   // fused gate|up blob [2F][D] when up_ptr == null (gate rows 0..F), else gate [F][D]
    const uint8_t * const * up_ptr;     // separate up blob [F][D], or null
    const uint8_t * const * down_ptr;   // down blob [D][F]
    const float * x; int x_ld;       // [T][D]
    const float * w;                 // routing weight per pair [T*k] (applied to h: exact by linearity of down)
    float * y; int y_ld;             // [T][D] output
    int accumulate;                  // 1: y += sum, 0: y = sum
    int skip_null;                   // 1 (expert split): pairs with a null gate_ptr form no group and add nothing to y
    const int32_t * drop_ids;        // expert split (device 0): pair p is dropped when drop_ids[p] >= drop_ge (null: none)
    int drop_ge;
    // fused-queue counters (device memory, RW_CTR_N words, see rfp-moe-body.cuh): null = the module's own counters.
    // rfp_moe_per_stream_ctr(1) gives each stream its own block (set by the engine when more than one engine exists).
    unsigned int * ctr;
    // MoE workspace (scratch + counter block, see rw_ws in rfp-moe-body.cuh): null = the module's own. Set per stream when
    // more than one engine runs (rfp_moe_per_stream_ctr); a recorded launch keeps null.
    void * ws;
    // IKF_TP=2 streamed exchange (rfp_moe_tp_stream_next; null tp_units = off): the fused queue runs the down tiles in
    // 192-column chunks and the last wave of each chunk writes that chunk's combined partial as ml16_12 units (seq =
    // tp_base[0] + tp_e + 1) at tp_units (job t * D/192 + chunk, 25 units each) and, when tp_push is set, also into
    // tp_push (the peer's mailbox slot); y is not written and no combine runs.
    void * tp_units;
    void * tp_push;
    const unsigned int * tp_base;
    unsigned int tp_e;
    unsigned int tp_flags;   // bit 0: agent-scope fence after the emit (units read on this device, e.g. by a push agent)
    // Layout flags, set by rfp_moe_wmma_v from the process env (never by callers): s16 = ML8 scales are fp16
    // (RDNA4_ML8FP8_MOE_S16), gs = NVFP4 G is one scalar per expert (RDNA4_NVFP4_G_SCALAR). Both 0 = default layout.
    int s16;
    int gs;
};
#define RFP_MOE_MAX_D 8192
#define RFP_MOE_MAX_F 4096
#define RFP_MOE_MAX_T 32   // tokens per launch (T * k <= 256 pairs)

// Expert-grouped MoE on the matrix cores: the distinct experts of the batch are bucketed on device and each one's
// weights are read once for all its member tokens (bf16 WMMA, exact weights, hi/lo activations, f32 activation and
// routing weight). Deterministic fixed-order slot sum. Three launches (prep, fused gate/up + down, combine), graph-
// capturable; IKF_MOE_RW_OLD=1 restores the four-launch split (gate/up, down) for A/B. Same numerics in both.
bool rfp_moe_wmma(const struct rfp_moe_desc * d, hipStream_t st);
// Same, with the path chosen by the caller (A/B benches): 0 = fused, 1 = fused V2 (IKF_MOE_V2), 2 = split (IKF_MOE_RW_OLD).
bool rfp_moe_wmma_v(const struct rfp_moe_desc * d, hipStream_t st, int variant);
// IKF_FOLD_COMBINE: the next rfp_moe_wmma call (accumulate 0, y_ld == D, not recorded) skips its combine launch and keeps
// the combine pending. The consumer either folds it into its own read (rfp_moe_take_fold, the post mix) or runs it
// (rfp_moe_flush_combine). Any other reader of y must call rfp_moe_flush_combine first.
bool rfp_moe_defer_next(int on);
// IKF_TP=2: the next rfp_moe_wmma call streams its partial as ml16_12 units (rfp_moe_desc.tp_*); units null = off
bool rfp_moe_tp_stream_next(void * units, void * push, const unsigned int * base, unsigned int e, unsigned int flags);
bool rfp_moe_flush_combine(void);
// >0 engines in the process: the fused MoE queue counters are per stream (0 = module globals, the single-engine default)
void rfp_moe_per_stream_ctr(int on);
// MoE abort check (per stream, several engines only; 0 = nothing to check): _async enqueues the copy and clears the abort word
// on the stream; the caller syncs; _read returns 1 when that copy shows an abort (group, its gate/up count, tile total).
int rfp_moe_check_abort_async(hipStream_t st);
int rfp_moe_check_abort_read(hipStream_t st, unsigned int * grp, unsigned int * seen, unsigned int * ntp, unsigned int * timeouts);
// device-segment token (shared by the engines and the DSpark drafter, see rfp-moe.cu): wait / record take the table's mutex
void rfp_tok_engines(int delta);
void rfp_tok_wait(int dev, hipStream_t st);
void rfp_tok_record(int dev, hipStream_t st);
void rfp_tok_batch_lock(void);
void rfp_tok_batch_unlock(void);
// Pending combine of y ([T][D] rows, stride D): true and the down outputs (rows [T*k][D], pair p = t*k + s) and k when y
// is the deferred output. Clears the pending combine.
bool rfp_moe_take_fold(const float * y, int D, const float ** dn, int * k);

// name -> entry point (ggml-cuda.cu proc-address hook), null if unknown
void * rfp_proc_address(const char * name);

#ifdef __cplusplus
}
#endif

#endif // RFP_H
