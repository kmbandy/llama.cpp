#pragma once

#include "llama.h"

#include <cstdint>

struct llama_context;

// DFLASH2_FAST=1: the DFlash2 drafter (Inkling-2) runs on the engine kernels in ggml/src/ggml-cuda/dflash2-fast/.
// The draft step (anchor embed, drafter layers, LM head, selector walk) and the context K/V writes go through
// dflash2_fast_draft_run / dflash2_fast_ctx_run. The ggml drafter path stays the fallback.
// DFLASH2_FAST_CHECK=1: both paths run; the ggml drafts are used and fast / ggml agreement is logged.
// sequences the engine ring holds (slot ids 0 .. 3)
constexpr int32_t LLAMA_DFLASH2_FAST_MAX_SEQ = 4;

bool llama_dflash2_fast_enabled();
bool llama_dflash2_fast_check_enabled();

// Draft step for n_seq sequences (n_seq <= 4). Without ring_seq, block s uses the engine's ring slot s, so the caller
// passes every slot 0 .. n_seq-1 (non-drafting slots: any anchor, pos = their committed position). Row s * 7 + i of
// out_drafts is draft i + 1 of slot s. out_drafts and out_prob hold n_seq * 7 entries each.
// With ring_seq (distinct slots 0 .. 3), block b is ring slot ring_seq[b] and the rows are in block order: only the
// drafting slots are computed, row b * 7 + i is draft i + 1 of ring_seq[b].
// Returns false, with nothing launched or nothing written, when the configuration is unsupported or the device fails.
bool llama_dflash2_fast_draft(llama_context * ctx_dft, llama_context * ctx_tgt, int32_t n_seq,
                              const int32_t * anchor_ids, const int32_t * anchor_pos,
                              int32_t * out_drafts, float * out_prob, const int32_t * ring_seq = nullptr);

// Context K/V writes for n rows: rows[i] is the target layer-input device row (batch index of the target decode, the
// row of the target's layer_inp_dev buffer), pos[i] its position, seq[i] its sequence (0 .. 3).
// Returns false on any unsupported layout or device error.
bool llama_dflash2_fast_context(llama_context * ctx_dft, llama_context * ctx_tgt, int32_t n,
                                const int32_t * rows, const int32_t * pos, const int32_t * seq);

// IKF_CHAIN with the DFlash2 drafter: the speculative impl attaches its contexts (IKF_CHAIN=1, DFLASH2_FAST=1); the engine
// reads them back at chain_begin and runs one chained drafter step per round (dflash2_fast_chain_run: context write of the
// verified batch rows, then the draft of slots 0 .. S-1 into the CTL draft words; no host sync).
void llama_dflash2_chain_attach(llama_context * ctx_tgt, llama_context * ctx_dft);
bool llama_dflash2_chain_get(llama_context ** ctx_tgt, llama_context ** ctx_dft);
struct llama_dflash2_chain_round_args {
    int32_t S, W;
    int32_t * ctl; int32_t ctl_stride, ctl_seq, ctl_p, ctl_anch, ctl_draft;
    const float * taps; int32_t taps_ld;
    const int32_t * batch_pos;
    const uint16_t * emb; int64_t emb_stride;
    bool draft;
    void * ev_wait, * ev_done;
};
bool llama_dflash2_chain_round(const llama_dflash2_chain_round_args & r);
// device probabilities of the last chain draft step of device slot dev_slot: row s * LLAMA_DFLASH2_CHAIN_PROB_LD + i is the
// largest softmax probability of draft i + 1 of slot s. Null when no chain is attached or the state is not built.
#define LLAMA_DFLASH2_CHAIN_PROB_LD 7   // = DFLASH2_FAST_MASK
const float * llama_dflash2_chain_prob(int dev_slot);
