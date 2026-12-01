#pragma once

#include "llama.h"
#include "llama-io.h"

#include <cstdint>
#include <memory>
#include <vector>

struct llama_model;
struct llama_ubatch;
struct llama_memory_i;
struct llama_vocab;

// DSpark layer-input taps (FP-D2a). Tap id k < n_layer(): the AttnRes partial stream entering visit k (visit order as
// the ggml path: prelude, core passes, coda; same numbering as t_layer_inp in inkling2-loop.cpp). Tap id n_layer(): the
// final normed hidden (the lm head input, every row, before any output gather). Both layouts match the ggml path:
//   host mode:   host[j][row * n_embd + d]           (embd_layer_inp[id], n_batch rows)
//   device mode: dev[row * (ids.size() * n_embd) + j * n_embd + d]   (layer_inp_dev, column block j = ids[j])
struct llama_inkling_taps {
    std::vector<uint32_t> ids;     // enabled tap ids, ascending
    std::vector<float *>  host;    // host mode: destination per id (empty in device mode)
    float *               dev = nullptr;   // device mode: destination base (nullptr in host mode)
    std::vector<int64_t>  rows;    // destination row (batch index) of each token of the ubatch being decoded
};

// Dedicated execution path for arch inkling2_loop (RDNA4_INKLING_FAST=1). Owns its own KV, conv and
// block state; reads the model weights in place. Serves n_seq sequences (each with its own n_ctx positions); a ubatch
// may mix sequences (decode of several slots is one batch: the weights are read once for all of them).
class llama_inkling_fast {
public:
    // nullptr (with a log line) when the env flag is off, the arch differs, or a precondition fails.
    // n_ctx: positions per sequence.
    static std::unique_ptr<llama_inkling_fast> create(const llama_model & model, uint32_t n_ctx, uint32_t n_batch,
                                                      uint32_t n_seq);

    ~llama_inkling_fast();

    // Runs one ubatch. Every token belongs to exactly one sequence; the tokens of a sequence are contiguous with
    // contiguous positions that start at that sequence's n_past() or below (a start below is a rewind, see sync_to).
    // out_tokens: ubatch token indices that want logits, in order; logit row of out_tokens[k] is out_row0 + k.
    // taps (optional): the layer-input taps of this ubatch are written to taps->host / taps->dev at taps->rows.
    bool decode(const llama_ubatch & ub, const std::vector<uint32_t> & out_tokens, float * logits, int64_t n_vocab,
                int64_t out_row0, const llama_inkling_taps * taps = nullptr);

    // IKF_GPU_ARGMAX: greedy ids and lazy logits. begin_decode() is called by the context at the start of every
    // llama_decode: the previous call's ids and logits become invalid. argmax_row(row, &id) is false when the id of that
    // logit row is not produced (the caller then reads the logits). materialize_logits() copies the logits of the last
    // batch if they were held back (llama_get_logits*). sync() waits for the ids of the last batch.
    bool gpu_argmax() const;
    void begin_decode();
    bool materialize_logits();
    bool sync();
    bool argmax_row(int64_t row, int32_t * id);
    // IKF_CHAIN session (engine side of the device-chained speculative round; impl::chain_begin in llama-inkling-fast.cpp).
    // chain_begin: S slots (seqs[s], anchors[s]) of W verify rows each, from the state the last decode left, which must be a
    // graphed two-card verify batch of exactly S x W rows (anchors[s] = its id after row s*W+W-1, seqs[s] at n_past). Enqueues
    // the drafts of round 0. chain_step: enqueues one round (verify, accept, record, rewind, the next round's drafts); false
    // past the session's rounds, or when round r - CH_RING has not been read yet. chain_read(r): waits for round r and returns
    // its records (S x (W + 2) ints per round: n_acc, P, ids[W] per slot) and batch tokens (S x W ints) from pinned ring memory,
    // valid until round r + CH_RING is enqueued. Rounds are read in order. chain_end: drains both cards and the drafter,
    // reads the unread rounds, commits the host state of all rounds, releases the drafter chain and restores the engine's
    // lazy / batch flags; out_npast (optional, S ints) receives each slot's committed n_past. Up to 62 rounds per session.
    // Server path: chain_end also commits the drafter (last window, committed tokens) and keeps its chain alive; out_anchor
    // (optional, S ints) receives each slot's next token to feed. chain_finish (after the drafter adopted every slot) frees it.
    // chain_begin is refused until then. The caller guarantees the state chain_begin documents (llama-inkling-fast.cpp).
    bool chain_begin(const int32_t * seqs, const int32_t * anchors, int S, int W);
    // chain_set_sampling: sampler of slot `slot` of the next chain_begin (temp > 0: sampled, else greedy). Refused while a
    // session is open. Cleared at chain_end / chain_finish. Sampled rounds draw each row with ikf_chain_sample.
    bool chain_set_sampling(int slot, float temp, int top_k, float top_p, float min_p, uint64_t seed);
    bool chain_step();
    bool chain_read(int r, const int32_t ** rec, const int32_t ** btok);
    bool chain_end(int32_t * out_npast, int32_t * out_anchor = nullptr);
    // class of the last chain_end: 0 ok, 1 target/device failed, 2 target committed but the drafter commit failed
    int chain_last_error() const;
    bool chain_finish();
    int chain_rounds_left() const;
    // WP_SAMPLE_GPU_GUMBEL: exact temperature samples of the held logit rows rows[k] (false if not held or unavailable)
    bool gumbel_rows(const int64_t * rows, int n, const float * inv_t, const uint64_t * keys, const int32_t * ban, int n_ban,
                     int32_t * out);
    // WP_SAMPLE_FAST_TEMP=3 rejection verify: per held row lse, best Gumbel candidate and excl[k*16+e] scores (out: n * 35)
    bool reject_rows(const int64_t * rows, int n, const float * inv_t, const uint64_t * keys, const int32_t * excl,
                     const int32_t * ban, int n_ban, float * out);

    // Forget all positions of every sequence (the next decode of a sequence must start at 0).
    void reset();

    int n_seq() const;

    llama_pos n_past(llama_seq_id seq) const;

    // Makes the logical length of seq equal to p (p <= n_past(seq)): rewinds exactly. False if p > n_past(seq).
    bool sync_to(llama_seq_id seq, llama_pos p);

    // dst becomes a copy of src (KV rows, conv history, snapshots, token history). The caller syncs src first.
    bool seq_cp(llama_seq_id src, llama_seq_id dst);

    // State blob of one sequence: header, token history, batch ends, then per visit slot the used KV rows and the
    // conv history. The caller must have synced the length first (sync_to). dry: size only, the io receives no device
    // data (llama_io_write_dummy). A blob restores into any sequence of an engine of the same shape.
    // partial: conv + SWA ring rows only (no full-attention KV rows); such a blob restores only onto a sequence whose
    // current token history starts with the blob's history.
    bool state_write(llama_io_write_i & io, bool dry, llama_seq_id seq, bool partial = false);

    // Reads a blob written by state_write() into seq. Validates the whole header before touching device state. On
    // success *n_out is the restored length; on failure the sequence is reset and false returned. partial must match
    // the blob's partial flag; a partial restore keeps the sequence's full-attention KV rows and n_past >= the blob's.
    bool state_read(llama_io_read_i & io, llama_seq_id seq, llama_pos * n_out, bool partial = false);

    // Sets the ggml memory cells of seq (metadata only; the memory is no_alloc with the engine) to exactly positions
    // [0, n_past(seq)), so seq_pos_max / batch position checks agree with the engine.
    bool sync_memory(llama_memory_i * mem, const llama_vocab & vocab, uint32_t n_batch, uint32_t n_ubatch,
                     uint32_t n_pos_per_embd, llama_seq_id seq);

    // Same for the first len positions (0 <= len <= n_past(seq)): fallback for a partial seq_rm on an engine-owned
    // memory whose recurrent half cannot be truncated in place (see llama_memory_recurrent::set_no_storage_rollback).
    bool sync_memory_append(llama_memory_i * mem, const llama_vocab & vocab, uint32_t n_batch, uint32_t n_ubatch,
                            uint32_t n_pos_per_embd, llama_seq_id seq, llama_pos from);   // memory holds [0, from) already
    bool sync_memory_len(llama_memory_i * mem, const llama_vocab & vocab, uint32_t n_batch, uint32_t n_ubatch,
                         uint32_t n_pos_per_embd, llama_seq_id seq, llama_pos len);

private:
    struct impl;
    std::unique_ptr<impl> p;

    llama_inkling_fast();
};
