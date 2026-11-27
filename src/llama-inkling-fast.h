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
    bool sync_memory_len(llama_memory_i * mem, const llama_vocab & vocab, uint32_t n_batch, uint32_t n_ubatch,
                         uint32_t n_pos_per_embd, llama_seq_id seq, llama_pos len);

private:
    struct impl;
    std::unique_ptr<impl> p;

    llama_inkling_fast();
};
