// qsa-fused.cuh -- fused kernels for the qwen4exp QSA (k-pool lightning indexer) full-attention layers and the
// attention prologue/epilogue. Standalone: includes only the HIP/CUDA runtime, no ggml headers, so it builds
// in the ggml-cuda tree and in the scratch harness alike. Launch wrappers are at the bottom; they take ggml-style
// pointers and byte strides. The op-level glue (ggml_cuda_op_qsa_*) is described in
// scratch/decode/struct/qsafuse/INTEGRATION.txt and is NOT wired into ggml yet.
//
// Model constants (Qwen3.8-Next QSA layer, from the GGUF): indexer heads 4 x 128, kpool (compress ratio) 4,
// indexer_top_k 2048 (-> 512 pools), attention 24 q heads / 2 kv heads x 256, rope n_rot 64, neox pairing,
// IMRoPE sections {11, 11, 10, 0}, freq_base 1e7, rms eps 1e-6.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(GGML_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define QSA_STREAM_T hipStream_t
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define QSA_STREAM_T cudaStream_t
#endif

#if defined(__HIP_PLATFORM_AMD__) || defined(GGML_USE_HIP)
#define QSA_FULL_MASK 0xffffffffffffffffull   // HIP warp-sync masks are 64-bit
#else
#define QSA_FULL_MASK 0xffffffffu
#endif

#define QS_HD    128     // indexer head dim (also the index K cache row width)
#define QS_NIH   4       // indexer heads
#define QS_KP    4       // kpool: compress ratio, cells per block
#define QS_TOPK  2048    // indexer_top_k in cells; pools kept = QS_TOPK / QS_KP
#define QA_HD    256     // attention head dim
#define QA_NH    24      // attention q heads
#define QA_NKV   2       // attention kv heads
#define QS_SEL_NT 1024   // threads per token in the select kernel

// RoPE as ggml's rope_multi (IMROPE) computes it on CUDA. ts = powf(freq_base, -2 / n_rot), host side.
// Pair p (0 <= p < n_rot/2) rotates (x[p], x[p + n_rot/2]) by theta = (float) pos[k(p)] * powf(ts, p),
// where k(p) is the IMRoPE section component (see qsa_rope_comp in qsa-fused.cu).
struct qsa_rope {
    float ts;       // powf(freq_base, -2.0f / n_rot)
    int   n_rot;    // 64
    int   sec[4];   // mrope sections {11, 11, 10, 0}
    float eps;      // rms_norm eps, 1e-6
};

// ---------------------------------------------------------------------------------------------
// A. qsa_pool_qprep: new pooled keys (+rms, rope, F16 scatter into their rep cell), raw index-key
//    store of the new tokens (cpy_k), index q prep (rms, weight, rope).
//    kproj  f32 [T][128]        index_k_proj output, token-major (ggml nb1 = 512 B)
//    qproj  f32 [T][4][128]     index_q_proj output
//    cache  f16 [N][128]        index K cache, row c at (char*) cache + c * cache_nb1
//    k_idxs i64 [T]             cell of each new token
//    pos4   i32 [4][T]          M-RoPE positions of each token, section-major (inp_pos)
//    mem_tok/mem_cell i32 [n_new][4]  member of each new block: new-token index or -1, and its cell
//    rep    i32 [n_new]         rep cell of each new block (last member; receives the pooled key); -1 for a pad entry
//                               (the block returns without writing)
//    ppos4  i32 [4][ppos_stride] M-RoPE positions of each new block (new_pool_pos, section-major)
//    wk, wq f32 [128]           index_k_norm, index_q_norm
//    qout   f32 [T][4][128]     out
// Blocks: n_new pool blocks, then 4T q-head blocks, then T raw-store blocks (rep cells are skipped there).
struct qsa_pool_qprep_args {
    const float *   kproj;
    const float *   qproj;
    __half *        cache;
    size_t          cache_nb1;
    const int64_t * k_idxs;   // I64 in ggml (build_input_k_idxs)
    const int32_t * pos4;
    const int32_t * mem_tok;
    const int32_t * mem_cell;
    const int32_t * rep;
    const int32_t * ppos4;
    int             ppos_stride;   // row stride of ppos4 (n_new_g in the graph, n_new in the harness)
    const float *   wk;
    const float *   wq;
    float *         qout;
    int             n_new;
    int             T;
    qsa_rope        rope;
};
void qsa_pool_qprep(const qsa_pool_qprep_args & a, QSA_STREAM_T st);

// ---------------------------------------------------------------------------------------------
// B. qsa_score: lightning indexer score per (token, pool) with the pool visibility inline.
//    pool_cells i32 [n_pool]  rep cell of every pool (padded pools address a valid row)
//    qout  f32 [T][4][128]
//    vis_beg, vis_end f32 [T] (ggml pool_vis layout: starts then ends): token t sees pools [beg, end).
//          Multi-sequence: pools are laid out per sequence, so beg is the sequence's first pool.
//    score f32 [T][n_pool]    -inf where not visible
// T < 8: one warp per pool (lightning_indexer_kernel_vec order). T >= 8: token-tiled, 8 tokens per block,
// each key row read once per tile (lightning_indexer_kernel_tile per-element order, unchanged).
struct qsa_score_args {
    const __half *  cache;
    size_t          cache_nb1;
    const int32_t * pool_cells;
    const float *   qout;
    const float *   vis_beg;
    const float *   vis_end;
    float *         score;
    int             n_pool;
    int             T;
};
void qsa_score(const qsa_score_args & a, QSA_STREAM_T st);

// ---------------------------------------------------------------------------------------------
// C. qsa_select_mask: top-min(n_pool, 512) pools per token (ours' top_k semantics) + top_k_mask.
//    pool_members i32 [n_pool][4]  cells of each pool's members (n_kv sentinel for pads)
//    tail         i32 [T][3]       incomplete-block cells of each token (n_kv sentinel for missing)
//    mask         f16 [T][n_kv]    out: 0 on kept cells, -inf elsewhere (flash-attn mask layout)
struct qsa_select_args {
    const float *   score;
    const int32_t * pool_members;
    const int32_t * tail;
    __half *        mask;
    int             n_pool;
    int             T;
    int             n_kv;
};
void qsa_select_mask(const qsa_select_args & a, QSA_STREAM_T st);

// ---------------------------------------------------------------------------------------------
// P. qa_prologue: q and k rms-norm (attn_q_norm / attn_k_norm), gate copy, rope. K/V are NOT stored here:
//    the production attention cache is ml8_4_kv (TURBO4_FP8_BS256), which is hadamard-rotated and quantized
//    by ggml's set_rows, so the cache write stays a ggml op on the krot output below.
//    qfull f32 [T][24][512]   wq output (per head: 256 q then 256 gate)
//    kfull f32 [T][2][256]    wk output
//    pos4  i32 [4][T]
//    qrot  f32 [T][24][256]   out (Qcur after rope, pre-hadamard)
//    gate  f32 [T][24][256]   out
//    krot  f32 [T][2][256]    out (Kcur after rope, pre-hadamard)
// Blocks: T * 26, one per (token, q head) or (token, kv head), 256 threads.
struct qsa_prologue_args {
    const float * qfull;
    const float * kfull;
    const float * wqn;
    const float * wkn;
    const int32_t * pos4;
    float *       qrot;
    float *       gate;
    float *       krot;
    int           T;
    qsa_rope      rope;
};
void qa_prologue(const qsa_prologue_args & a, QSA_STREAM_T st);

// E. qa_epilogue: out[i] = attn[i] * sigmoid(gate[i]) over n elements (ggml sigmoid then mul).
void qa_epilogue(const float * attn, const float * gate, float * out, int n, QSA_STREAM_T st);
