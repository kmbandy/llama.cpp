#pragma once

#include "llama.h"

#include <cstdint>

struct llama_context;

// DSPARK_FAST=1: the DSpark drafter's draft step (block layers, head, Markov chain) runs on the engine kernels in
// ggml/src/ggml-cuda/dspark-fast/. The inject decode (context K/V, f_rnn ring) stays on the ggml path.
// DSPARK_FAST_CHECK=1: both paths run each step; the ggml ids are used and the first differing row is logged.

// per-step inputs, filled by common/speculative.cpp. Row layout: row r = b * W + i, blocks in batch order.
struct llama_dspark_fast_step {
    int32_t              n_blk  = 0;        // drafting blocks (sequences)
    int32_t              W      = 0;        // block width
    const int32_t      * anchors  = nullptr; // [n_blk] anchor token of each block (batch row b*W)
    const llama_pos    * pos      = nullptr; // [n_blk*W] RoPE position of each batch row
    const llama_seq_id * seq      = nullptr; // [n_blk] sequence of each block
    const llama_pos    * n_ctx    = nullptr; // [n_blk] committed context: cache cells with pos < n_ctx are context
    const int32_t      * ring_idx = nullptr; // [n_blk] f_rnn ring slot of each block
    int32_t            * out_ids    = nullptr; // [n_blk*W] out: greedy id per row (row i==0 is the anchor)
    float              * out_margin = nullptr; // [n_blk*W] out: top1 - top2 softcapped logit of the row
};

// Env switches (read once).
bool llama_dspark_fast_enabled();
bool llama_dspark_fast_check_enabled();

// Runs the draft step. Returns false, with nothing launched, when the drafter / target / shape / memory layout is not
// supported; the caller then uses the ggml path. Syncs ctx_dft before and waits for the step before returning.
bool llama_dspark_fast_draft(llama_context * ctx_dft, const llama_context * ctx_tgt, const llama_dspark_fast_step & st);
