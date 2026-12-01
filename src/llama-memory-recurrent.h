#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-memory.h"

#include <map>
#include <set>
#include <vector>

//
// llama_memory_recurrent
//

// TODO: extract the cache state used for graph computation into llama_memory_recurrent_context_i
//       see the implementation of llama_kv_cache_context_i for an example how to do it
class llama_memory_recurrent : public llama_memory_i {
public:
    llama_memory_recurrent(
            const llama_model & model,
                         bool   no_alloc,
                    ggml_type   type_r,
                    ggml_type   type_s,
                         bool   offload,
                     uint32_t   mem_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_rs_seq,
                         bool   rs_replay,
        const layer_filter_cb & filter);

    ~llama_memory_recurrent() = default;

    void set_state_type(ggml_type type) override { type_state = type; }

    // RDNA4_INKLING_FAST: the state of this memory is owned by the engine (metadata only, no storage). A partial
    // removal then only moves the tail cell back (the engine rewinds its own state on the next decode).
    void set_no_storage_rollback(bool on) { no_storage_rollback = on; }

    // Encoding actually used for a serialized S row. Only f32 state is
    // re-encodable, and an encoding without a dequantizer is refused rather
    // than silently ignored, so a saved state is never unreadable.
    ggml_type state_write_type(ggml_type live) const {
        if (type_state == live || live != GGML_TYPE_F32) {
            return live;
        }
        const ggml_type_traits * qt = ggml_get_type_traits(type_state);
        if (qt == nullptr || qt->to_float == nullptr || ggml_blck_size(type_state) <= 0) {
            return live;
        }
        return type_state;
    }

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    bool prepare(const std::vector<llama_ubatch> & ubatches);

    // find a contiguous slot of memory cells and emplace the ubatch there
    bool find_slot(const llama_ubatch & ubatch);

    bool get_can_shift() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    // tier-system inner view — populates recur_seqs (one entry per active seq).
    mt::InnerView make_tier_view() const override;
    int mt_restore_recurrent_slot(llama_seq_id seq_id) override;

    uint32_t head = 0; // the location where the batch will be placed in the cache (see find_slot())
    uint32_t size = 0; // total number of cells, shared across all sequences
    uint32_t used = 0; // used cells (i.e. at least one seq_id)

    // number of recurrent-state snapshots per seq for rollback; tensors are widened to (1 + n_rs_seq) groups
    uint32_t n_rs_seq = 0;

    // per-seq rollback index
    std::vector<uint32_t> rs_idx;

    // LLAMA_GDN_REPLAY=1 (delta-net models with n_rs_seq > 0): instead of (1 + n_rs_seq) full-state
    // snapshots per seq, keep two state groups (0 = current, 1 = base: the state before the tokens
    // logged by the seq's last ubatch) and a per-token log of the delta-net inputs (k, v, g, beta).
    // A rollback by r tokens re-applies the first (logged - r) logged tokens to the base inside the
    // next graph's GATED_DELTA_NET (see ggml_cuda_gdn_replay). The conv state keeps its snapshots.
    bool gdn_replay = false;
    bool no_storage_rollback = false;  // see set_no_storage_rollback()
    uint32_t gdn_log_row = 0;          // floats per logged token: k + v + g + beta
    std::vector<ggml_tensor *> l_l;    // per layer [gdn_log_row, size * (1 + n_rs_seq)]
    std::vector<uint32_t> gdn_n_logged; // per seq: tokens its last ubatch logged (<= 1 + n_rs_seq)
    std::vector<uint32_t> gdn_n_replay; // per seq: tokens to replay from the base in the current ubatch
    // deferred commit: keep one state plane plus the inputs of the last ubatch, replay the accepted part in the next ubatch
    bool rs_replay = false;

    void set_rs_idx(llama_seq_id seq_id, uint32_t idx);

    // serialize the state `rollback` tokens back (snapshot slot) without touching the live state
    bool rs_view_set(llama_seq_id seq_id, uint32_t rollback);
    void rs_view_clear(llama_seq_id seq_id);

    // LLAMA_GDN_REPLAY: a rollback is pending, so the live state is not materialized until the next ubatch
    bool rs_pending(llama_seq_id seq_id) const;

    // computed before each graph build
    uint32_t n = 0;

    // first zero-ed state
    int32_t rs_z = -1;

    // TODO: optimize for recurrent state needs
    struct mem_cell {
        llama_pos pos  = -1;
        int32_t   src  = -1; // used to know where states should be copied from
        int32_t   src0 = -1; // like src, but only used when setting the inputs (allowing to copy once)
        int32_t   tail = -1;

        // largest rollback whose snapshot the last ubatch guarantees: a ubatch of n <= n_rs_seq + 1 tokens
        // writes snapshots 0..n-1, a longer one only guarantees the final state (ggml_ssm_scan)
        uint32_t rs_max = 0;

        // rs_replay: valid tokens in the pending rows, and the pending tokens the current ubatch replays
        uint32_t rs_pend = 0;
        uint32_t rs_rep  = 0;

        std::set<llama_seq_id> seq_id;

        bool has_seq_id(const llama_seq_id & id) const {
            return seq_id.find(id) != seq_id.end();
        }

        bool is_empty() const {
            return seq_id.empty();
        }

        bool is_same_seq(const mem_cell & other) const {
            return seq_id == other.seq_id;
        }
    };

    std::vector<mem_cell> cells;

    // per layer
    std::vector<ggml_tensor *> r_l;
    std::vector<ggml_tensor *> s_l;
    // a second conv history that must stay replicated across devices, so it cannot share the r row
    std::vector<ggml_tensor *> p_l;
    // rs_replay pending gdn inputs: k, v, and the gates then the betas
    std::vector<ggml_tensor *> spk_l;
    std::vector<ggml_tensor *> spv_l;
    std::vector<ggml_tensor *> spgb_l;

private:
    //const llama_model & model;
    const llama_hparams & hparams;

    const uint32_t n_seq_max = 1;

    // Encoding used when recurrent state is serialized. GGML_TYPE_F32 (the
    // live type) means "store natively" -- saves stay exact.
    ggml_type type_state = GGML_TYPE_F32;

    // ggml contexts for the RS cache along with the allocated backend buffers:
    llama_memory_bufs ctxs_bufs;

    // true if no layers - can happen if the layer filter removes all layers
    bool is_empty() const;

    size_t total_size() const;

    size_t size_r_bytes() const;
    size_t size_s_bytes() const;
    size_t size_p_bytes() const;

    // LLAMA_GDN_REPLAY state save: one entry per saved cell, in cell order
    struct gdn_save_row {
        uint32_t s_row;    // group-0 row of the cell (its delta-net state when no rollback is pending)
        uint32_t cell;     // logical cell (its base row and log rows)
        uint32_t n_replay; // pending rollback: logged tokens of the cell re-applied to its base
        bool     replay;   // pending rollback: the saved delta-net state is replayed on the host
    };

    // LLAMA_GDN_REPLAY: the delta-net state of layer il after a pending rollback of `cell` (the base group
    // with its first n_replay logged tokens applied, i.e. what the next graph's replay writes to group 0),
    // encoded as the saved S row of type enc
    bool gdn_replay_row(int32_t il, uint32_t cell, uint32_t n_replay, ggml_type enc, std::vector<uint8_t> & out) const;

    void state_write_meta(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_seq_id seq_id = -1) const;
    void state_write_data(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges,
                          const std::vector<gdn_save_row> * gdn_rows) const;

    bool state_read_meta(llama_io_read_i & io, uint32_t cell_count, llama_seq_id dest_seq_id = -1);
    bool state_read_data(llama_io_read_i & io, uint32_t cell_count);

    void state_clear(llama_seq_id seq_id, uint32_t cell_head, uint32_t cell_count);
};

class llama_memory_recurrent_context : public llama_memory_context_i {
public:
    // used for errors
    llama_memory_recurrent_context(llama_memory_status status);

    // used to create a full-cache or update context
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem);

    // used to create a batch processing context from a batch
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_memory_recurrent_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_memory_recurrent_context specific API
    //

    uint32_t get_n_rs() const;
    uint32_t get_head() const;
    int32_t  get_rs_z() const;
    uint32_t get_size() const;

    ggml_tensor * get_r_l(int32_t il) const;
    ggml_tensor * get_s_l(int32_t il) const;
    ggml_tensor * get_p_l(int32_t il) const;
    ggml_tensor * get_spk_l (int32_t il) const;
    ggml_tensor * get_spv_l (int32_t il) const;
    ggml_tensor * get_spgb_l(int32_t il) const;

    int32_t s_copy(int i) const;

    // every state of the n_seqs ubatch rows is already in its own cell (src0 == cell, no extra states,
    // no rollback indexing): the delta-net state can be read in place instead of gathered
    bool states_in_place(uint32_t n_seqs, uint32_t n_seq_tokens) const;

    // LLAMA_GDN_REPLAY + LLAMA_GDN_INPLACE=1: every ubatch seq sits in its own cell, so the delta-net op
    // can read its group-0/group-1 row straight from the cache (rows s_copy_s) instead of a gather
    bool gdn_states_in_place(uint32_t n_seqs, uint32_t n_seq_tokens) const;

    // decode sequence lanes split the ubatch's recurrent rows between lanes; each lane must only read and write
    // its own rows, which holds only when every cell is self-sourced and there are no extra copy rows
    bool lane_safe(uint32_t n_seqs) const;

    // LLAMA_GDN_REPLAY: delta-net state row (group 0 or the base group 1) and tokens to replay for
    // cell i of the batch range; must be read before s_copy(i), which consumes the rollback index
    bool    gdn_replay() const;
    int32_t s_copy_s(int i) const;
    int32_t n_replay(int i) const;
    int32_t gdn_log_cell(int i) const; // cell whose log rows hold seq i's last ubatch (its src0 after a move)
    uint32_t get_n_rs_seq() const;
    ggml_tensor * get_l_l(int32_t il) const;
    bool     get_rs_replay() const;
    bool     get_rs_snapshots() const; // rollback keeps per-seq snapshots: the states are never in place
    uint32_t get_rs_rep(int i) const; // pending tokens replayed by ubatch seq i

private:
    const llama_memory_status status;

    llama_memory_recurrent * mem;

    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    // TODO: extract all the state like `head` and `n` here
    //

    const bool is_full = false;
};
