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

// DSPARK_FAST_INJ=1: the injection decode's context K/V and f_rnn ring rows are computed on the engine kernels.
// The drafter's llama_process still runs for the injection ubatch (cell allocation and all cache bookkeeping stay on
// the ggml path); for ubatches this path takes, the graph skips the K/V / ring work (llama_dspark_fast_inj_skip_graph,
// called by the graph builder) and the driver calls llama_dspark_fast_inject right after, which writes them into the
// cells ggml allocated. DSPARK_FAST_INJ_CHECK=1: the graph runs in full and llama_dspark_fast_inject compares instead
// of writing (max abs / rel error of K, V and the ring rows, logged).
bool llama_dspark_fast_inj_enabled();
// process-wide: turns the injection fast path off for the rest of the run (graph and driver both read it)
void llama_dspark_fast_inj_force_off();
// most rows one injection ubatch may hold on the fast path
int32_t llama_dspark_fast_inj_max_rows();
bool llama_dspark_fast_inj_check_enabled();
// deterministic (model + shape only), shared by the graph builder and the driver so they always agree
bool llama_dspark_fast_inj_applies(const llama_model * dm, int32_t n_tokens);
bool llama_dspark_fast_inj_skip_graph(const llama_model * dm, int32_t n_tokens);
// rows: target layer-input row of each token; pos / seq: of each token; ring_idx: f_rnn ring slot of each token.
// Returns false on any unsupported layout or device error (the caller aborts when the graph skipped the work).
bool llama_dspark_fast_inject(llama_context * ctx_dft, const llama_context * ctx_tgt, int32_t n, const int32_t * rows,
                              const llama_pos * pos, const llama_seq_id * seq, const int64_t * ring_idx);

// ---- DSpark chained drafter (bench) -------------------------------------------------------------------------------------
// Runs the draft and inject from device-resident per-round inputs. Setup is one-time and synchronous. Round r: prep
// (r > 0: inject of the previous verify window), draft, output into CTL. Everything is enqueued on the drafter stream.
struct llama_dspark_chain;
struct llama_dspark_chain_cfg {
    int32_t S, W, rounds;
    const int32_t * seq;        // [S] host
    const int32_t * Pd;         // [S] host
    const int32_t * ring_slot0; // [S] host: host f_rnn ring slot of position Pd-1, -1 none
    const int32_t * ctl;        // device CTL (device 0, read in place)
    const uint16_t * emb_bf16; size_t emb_stride_elems;  // device-0 bf16 token embedding table (target tok_embd copy)
    void * stream;              // optional: stream for setup copies (nullptr = drafter stream)
};
// nullptr on any unsupported config (logged)
llama_dspark_chain * llama_dspark_chain_setup(const llama_dspark_chain_cfg & cfg);
bool llama_dspark_chain_round(llama_dspark_chain * c, int r, void * ev_wait, void * ev_done);
// synchronous read of the sticky error word (after a run)
int32_t llama_dspark_chain_err(llama_dspark_chain * c);
void llama_dspark_chain_free(llama_dspark_chain * c);
// the pair given to llama_dspark_chain_attach
bool llama_dspark_chain_get(llama_context ** ctx_tgt, llama_context ** ctx_dft);
