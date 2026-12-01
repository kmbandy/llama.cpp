#include "models.h"

#include "llama-impl.h"
#include "llama-memory-recurrent.h"

#include <cstdlib>

llm_build_delta_net_base::llm_build_delta_net_base(const llm_graph_params & params) : llm_graph_context(params) {}

std::pair<ggml_tensor *, ggml_tensor *> llm_build_delta_net_base::build_delta_net(
        ggml_tensor * q,
        ggml_tensor * k,
        ggml_tensor * v,
        ggml_tensor * g,
        ggml_tensor * b,
        ggml_tensor * s) {
    const int64_t S_k      = q->ne[0];
    const int64_t H_k      = q->ne[1];
    const int64_t n_tokens = q->ne[2];
    const int64_t n_seqs   = q->ne[3];

    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];

    GGML_ASSERT(S_k == S_v);
    GGML_ASSERT(H_v % H_k == 0);

    GGML_ASSERT(q->ne[0] == S_k && q->ne[1] == H_k && q->ne[2] == n_tokens && q->ne[3] == n_seqs);
    GGML_ASSERT(k->ne[0] == S_k && k->ne[1] == H_k && k->ne[2] == n_tokens && k->ne[3] == n_seqs);
    GGML_ASSERT(v->ne[0] == S_v && v->ne[1] == H_v && v->ne[2] == n_tokens && v->ne[3] == n_seqs);

    GGML_ASSERT(g->ne[0] == 1   || g->ne[0] == S_v);
    GGML_ASSERT(                   g->ne[1] == H_v && g->ne[2] == n_tokens && g->ne[3] == n_seqs);
    GGML_ASSERT(b->ne[0] == 1   && b->ne[1] == H_v && b->ne[2] == n_tokens && b->ne[3] == n_seqs);
    GGML_ASSERT(s->ne[0] == S_v && s->ne[1] == S_v && s->ne[2] == H_v      && s->ne[3] == n_seqs);

    // output carries the final state. state s is 4D [S_v, S_v, H_v, n_seqs].
    ggml_tensor * result = ggml_gated_delta_net_ext(ctx0, q, k, v, g, b, s, nullptr, nullptr, nullptr, nullptr, false);
    ggml_tensor * output = ggml_view_4d(ctx0, result,
            S_v, H_v, n_tokens, n_seqs,
            ggml_row_size(result->type, S_v),
            ggml_row_size(result->type, S_v * H_v),
            ggml_row_size(result->type, S_v * H_v * n_tokens), 0);

    ggml_tensor * new_state = ggml_view_4d(ctx0, result,
            S_v, S_v, H_v, n_seqs,
            ggml_row_size(result->type, S_v),
            ggml_row_size(result->type, S_v * S_v),
            ggml_row_size(result->type, S_v * S_v * H_v),
            ggml_row_size(result->type, S_v * H_v * n_tokens * n_seqs));

    return {output, new_state};
}

ggml_tensor * llm_build_delta_net_base::build_conv_state(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        qkv_mixed,
        int64_t              conv_kernel_size,
        int64_t              conv_channels,
        int                  il) {
    const int64_t n_seqs = ubatch.n_seqs;
    GGML_ASSERT(!inp->lane_active() || n_seqs == (int64_t) inp->nseq);

    const uint32_t kv_head  = inp->lane_head(); // == mctx->get_head() when no lane window is set
    const uint32_t mem_size = inp->mctx->get_size();

    if (cparams.rs_replay) {
        return build_conv_state_replay(inp, conv_states_all, qkv_mixed, conv_kernel_size - 1, conv_channels, il);
    }

    ggml_tensor * conv_states = build_rs(inp, conv_states_all, hparams.n_embd_r(), n_seqs);
    cb(conv_states, "conv_states", il);

    conv_states = ggml_reshape_3d(ctx0, conv_states, conv_kernel_size - 1, conv_channels, n_seqs);
    cb(conv_states, "conv_states_reshaped", il);

    // a bf16 qkv: the state's columns are earlier qkv columns, so casting it to bf16 loses nothing
    if (conv_states->type != qkv_mixed->type) {
        conv_states = ggml_cast(ctx0, conv_states, qkv_mixed->type);
        cb(conv_states, "conv_states_cast", il);
    }

    // qkv_mixed->ne[1] >= K-1 + n_rs_seq: the new conv state (and every rollback slot) lies entirely
    // in qkv_mixed, so it is read from there and conv_input is only consumed by ssm_conv
    const bool direct = qkv_mixed->ne[1] >= conv_kernel_size - 1 + (int64_t) cparams.n_rs_seq;

    ggml_tensor * qkv_mixed_src = qkv_mixed;

    // [K-1] columns of qkv_mixed starting at combined column s_idx (requires direct), as [K-1, C, S]
    auto qkv_tail = [&](int64_t s_idx) {
        ggml_tensor * win = ggml_view_3d(ctx0, qkv_mixed_src,
                conv_channels, conv_kernel_size - 1, n_seqs,
                qkv_mixed_src->nb[1], qkv_mixed_src->nb[2],
                (s_idx - (conv_kernel_size - 1)) * qkv_mixed_src->nb[1]);
        return ggml_transpose(ctx0, win);
    };

    qkv_mixed = ggml_transpose(ctx0, qkv_mixed);
    cb(qkv_mixed, "qkv_mixed_transposed", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, conv_states, qkv_mixed, 0);
    cb(conv_input, "conv_input", il);

    if (!direct) {
        // conv_input holds the full history (old state + new columns): upstream's single set_rows store.
        // The old state was already copied into conv_input by the concat, so the immediate write is safe.
        // (bf16 qkv: the store's set_rows wants the state's dtype, so cast the short history first)
        ggml_tensor * conv_hist = conv_input->type == conv_states_all->type ? conv_input :
            ggml_cast(ctx0, conv_input, conv_states_all->type);
        build_conv_state_store(inp, conv_states_all, conv_hist, conv_kernel_size - 1, 0);
        return conv_input;
    }

    // direct: conv_input is only consumed by ssm_conv; the new state (and every rollback slot) is read from
    // qkv_mixed and written after SSM_CONV (deferred, see flush_pending_conv_state_writes)
    const int64_t row_count = (conv_kernel_size - 1) * conv_channels;

    const size_t row_size  = ggml_row_size(conv_states_all->type, row_count);

    if (cparams.n_rs_seq == 0) {
        const int64_t s_idx  = conv_input->ne[0] - conv_states->ne[0];
        const int64_t s_slot = 0;

        ggml_tensor * conv_state_last = direct ? qkv_tail(s_idx) :
            ggml_view_3d(ctx0, conv_input,
                    conv_kernel_size - 1, conv_channels, n_seqs,
                    conv_input->nb[1], conv_input->nb[2],
                    ggml_row_size(conv_input->type, s_idx));
        cb(conv_state_last, "conv_state_last", il);

        ggml_tensor * conv_state_update =
            ggml_view_2d(ctx0, conv_states_all,
                    row_count, n_seqs, conv_states_all->nb[1],
                    (s_slot * mem_size + kv_head) * row_size);
        cb(conv_state_update, "conv_state_update", il);

        // deferred: the write must run after SSM_CONV has read the old state (see flush_*)
        pending_conv_state_writes.push_back(ggml_cpy(ctx0, conv_state_last, conv_state_update));
    } else {
        // [TAG_RECURRENT_ROLLBACK_SPLITS]
        // this logic assumes that the last (n_rs_seq + 1) tokens of a sequence in a batch are inside
        //   the same ubatch, which `split_equal()` guarantees via its n_keep_tail argument

        const int64_t K = (int64_t) cparams.n_rs_seq + 1;

        // NOTE: this loop cannot be collapsed into a single repeat+cpy. Each
        // iteration's s_idx = max(0, n_tokens - K + t) advances by one column
        // per t (n_tokens is always >> K in practice, so the clamp is a no-op),
        // so the K per-slot views are a *sliding* W-wide window over the last
        // K+W-1 columns of conv_input, each overlapping-but-distinct from its
        // neighbors by one time step -- not K copies of the same state. Every
        // slot must therefore get its own genuinely different data; the K
        // separate ggml_cpy launches are required for correctness.
        //
        // It also cannot be collapsed into a single *strided* ggml_cpy either
        // (checked 2026-09-20, MAD_GDN_SNAP_BATCH follow-up). The K reads
        // from conv_input *are* expressible as one overlapping view:
        //   src(w, c, j) = conv_input[s_idx0 + j + w, c],  j = 0..K-1
        //   ggml_view_3d(conv_input, W, C, K, /*nb1=*/conv_input->nb[1],
        //                /*nb2=*/conv_input->nb[0], /*offset=*/row_size(s_idx0))
        //   where s_idx0 = n_tokens - K + 1 (j = t - 1).
        // And the K destination slots *are* at a uniform stride:
        //   dst(slot) = conv_states_all + (slot*mem_size + kv_head)*row_size.
        // But the mapping between them is order-REVERSED, not a simple
        // reindex: s_idx(t) = n_tokens - K + t increases with t, while
        // s_slot(t) = K - t decreases with t. So the lowest destination
        // address (slot 0) must receive the *last* source column (j = K-1,
        // the most recent state) and the highest destination address
        // (slot K-1) the *first* source column (j = 0, the oldest). A single
        // ggml_view/ggml_cpy computes every address as base + index*nb with
        // nb >= 0 (as does every non-contiguous CUDA kernel in this codebase,
        // e.g. concat_non_cont / cpy's strided path), so address is
        // monotonically non-decreasing in the loop index on both sides --
        // there is no non-negative nb2 that reverses one side relative to the
        // other, and ggml has no reverse/flip view primitive to compose in
        // between. Faking a negative stride via unsigned-wraparound pointer
        // arithmetic would work arithmetically on this hardware but is an
        // unsupported, untested pattern with no precedent anywhere in
        // ggml/llama.cpp, and this is on the hot correctness path for every
        // GDN layer's recurrent state -- not something to introduce without
        // being able to run and verify it. So this stays a K-iteration loop;
        // no MAD_GDN_SNAP_BATCH gate was added since there is no batched
        // implementation to gate.
        for (int64_t t = 1; t <= K; ++t) {
            const int64_t s_idx  = std::max<int64_t>(0, conv_input->ne[0] - conv_states->ne[0] - K + t);
            const int64_t s_slot = K - t;

            ggml_tensor * conv_state_last = direct ? qkv_tail(s_idx) :
                ggml_view_3d(ctx0, conv_input,
                        conv_kernel_size - 1, conv_channels, n_seqs,
                        conv_input->nb[1], conv_input->nb[2],
                        ggml_row_size(conv_input->type, s_idx));

            ggml_tensor * conv_state_update =
                ggml_view_2d(ctx0,
                        conv_states_all, row_count, n_seqs,
                        conv_states_all->nb[1],
                        (s_slot * mem_size + kv_head) * row_size);

            // deferred: the write must run after SSM_CONV has read the old state (see flush_*)
            pending_conv_state_writes.push_back(ggml_cpy(ctx0, conv_state_last, conv_state_update));
        }
    }

    return conv_input;
}

// qkv selects one third of the shared convolution state row: Q, K or V.
ggml_tensor * llm_build_delta_net_base::build_kda_conv1d(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        conv_states_seq,
        int64_t              qkv,
        ggml_tensor *        x_proj,
        ggml_tensor *        conv_w,
        int64_t              d_conv,
        int64_t              head_dim,
        int64_t              n_heads,
        int64_t              n_seq_tokens,
        int64_t              n_seqs,
        int                  il) {
    const int64_t d_inner         = head_dim * n_heads;
    const int64_t conv_state_size = (d_conv - 1) * d_inner;
    const int64_t n_embd_r_total  = 3 * conv_state_size;

    ggml_tensor * x_3d = ggml_reshape_3d(ctx0, x_proj, d_inner, n_seq_tokens, n_seqs);

    ggml_tensor * conv_x = nullptr;
    if (cparams.rs_replay) {
        // the row holds the q, k and v conv histories one after the other
        conv_x = build_conv_state_replay(inp, conv_states_all, x_3d, d_conv - 1, d_inner, il, conv_states_seq, qkv);
    } else {
        ggml_tensor * conv_state = ggml_view_3d(ctx0, conv_states_seq, d_conv - 1, d_inner, n_seqs,
            (d_conv - 1)   * ggml_element_size(conv_states_seq),
            n_embd_r_total * ggml_element_size(conv_states_seq),
            qkv * conv_state_size * ggml_element_size(conv_states_seq));

        conv_x = ggml_concat(ctx0, conv_state, ggml_transpose(ctx0, x_3d), 0);

        build_conv_state_store(inp, conv_states_all, conv_x, d_conv - 1,
            ggml_row_size(conv_states_all->type, qkv * conv_state_size));
    }

    ggml_tensor * conv_weight = ggml_reshape_2d(ctx0, conv_w, d_conv, d_inner);
    ggml_tensor * conv_out    = ggml_ssm_conv(ctx0, conv_x, conv_weight);
    conv_out = ggml_reshape_2d(ctx0, conv_out, d_inner, n_tokens);
    conv_out = ggml_silu(ctx0, conv_out);

    return ggml_reshape_4d(ctx0, conv_out, head_dim, n_heads, n_seq_tokens, n_seqs);
}

// [TAG_RECURRENT_REPLAY]
// rs_replay keeps one committed state per seq plus the inputs of the last ubatch when it is short enough to be rolled
// back (2 <= n_seq_tokens <= n_rs_seq + 1). The next ubatch first replays the pending tokens that seq_rm kept, commits
// the result and then runs its own tokens. Must match the rule in llama_memory_recurrent::find_slot.
// Every ubatch builds the same nodes, with or without pending tokens, so the allocation planned at reserve time
// stays valid and the scheduler never re-plans.
static bool rs_replay_keep(const llama_cparams & cparams, int64_t n_seq_tokens) {
    return n_seq_tokens >= 2 && n_seq_tokens <= (int64_t) cparams.n_rs_seq + 1;
}

ggml_tensor * llm_build_delta_net_base::build_conv_state_replay(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              n_conv,
        int64_t              channels,
        int                  il,
        ggml_tensor *        hist_rows,
        int64_t              blk) {
    const auto * mctx_cur = inp->mctx;

    const auto kv_head = mctx_cur->get_head();

    const int64_t n_hist       = n_conv + cparams.n_rs_seq + 1;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(conv_states_all->ne[0] % (channels*n_hist) == 0);
    const int64_t n_blk = conv_states_all->ne[0] / (channels*n_hist);

    GGML_ASSERT(blk >= 0 && blk < n_blk);
    GGML_ASSERT(x->ne[0] == channels && x->ne[1] == n_seq_tokens && x->ne[2] == n_seqs);
    GGML_ASSERT(n_conv <= inp->n_conv);

    if (hist_rows == nullptr) {
        hist_rows = build_rs(inp, conv_states_all, conv_states_all->ne[0], n_seqs);
    }
    GGML_ASSERT(hist_rows->ne[0] == conv_states_all->ne[0] && hist_rows->ne[1] == n_seqs);

    // channels first: [window | pending], the histories of a row one after the other
    ggml_tensor * hist = nullptr;
    if (n_blk == 1) {
        hist = ggml_reshape_3d(ctx0, hist_rows, channels, n_hist, n_seqs);
    } else {
        hist = ggml_reshape_4d(ctx0, hist_rows, channels, n_hist, n_blk, n_seqs);
        hist = ggml_view_3d(ctx0, hist, channels, n_hist, n_seqs, hist->nb[1], hist->nb[3], blk*hist->nb[2]);
    }
    cb(hist, "conv_hist", il);

    ggml_tensor * win_cols = n_conv == inp->rep_cols_r->ne[0] ? inp->rep_cols_r : inp->rep_cols_p;
    GGML_ASSERT(win_cols && win_cols->ne[0] == n_conv);

    // [channels, n_conv + n_seq_tokens]: the window after the kept pending tokens, then the new tokens
    // (built channels first, a transposed concat is much slower than a concat and a transpose)
    ggml_tensor * cols = ggml_concat(ctx0, ggml_get_rows(ctx0, hist, win_cols), x, 1);

    ggml_tensor * conv_input = ggml_cont(ctx0, ggml_transpose(ctx0, cols));
    cb(conv_input, "conv_input", il);

    // keep: the new tokens stay pending behind the committed window, else commit the last n_conv columns
    const int64_t n_dst = rs_replay_keep(cparams, n_seq_tokens) ? n_conv + n_seq_tokens : n_conv;

    ggml_tensor * tail = ggml_view_3d(ctx0, cols, channels, n_dst, n_seqs, cols->nb[1], cols->nb[2],
            (n_conv + n_seq_tokens - n_dst)*cols->nb[1]);
    // the rows as [channels, n_blk*n_hist, cells], so that the view of the ubatch cells keeps their strides (-sm tensor)
    ggml_tensor * hist_all = ggml_reshape_3d(ctx0, conv_states_all, channels, n_blk*n_hist, conv_states_all->ne[1]);
    ggml_tensor * hist_dst = ggml_view_3d(ctx0, hist_all, channels, n_dst, n_seqs, hist_all->nb[1], hist_all->nb[2],
            kv_head*hist_all->nb[2] + blk*n_hist*hist_all->nb[1]);
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, tail, hist_dst));

    return conv_input;
}

// The conv-state cache write must come after the SSM_CONV that reads the same cache slot. ggml only
// orders nodes by data dependency and does not see that the read and write alias the cache, so the
// writes are appended to gf here, after build_conv_state() returned, the layer's SSM_CONV is already
// in gf (it is an ancestor of the attention output expanded below), and the writes therefore run
// after it. Without this order, a direct-branch write (cpy from qkv_mixed) can run before the read.
void llm_build_delta_net_base::flush_pending_conv_state_writes() {
    for (ggml_tensor * w : pending_conv_state_writes) {
        ggml_build_forward_expand(gf, w);
    }
    pending_conv_state_writes.clear();
}

// LLAMA_GDN_REPLAY (see llama_memory_recurrent::gdn_replay): the cache keeps the current state (group 0),
// the base state before this ubatch's logged tokens (group 1) and the last L = min(T, 1 + n_rs_seq) tokens'
// delta-net inputs. The op first re-applies each seq's n_replay logged tokens of the PREVIOUS ubatch to its
// input state in place (a rollback read the base group), then runs as usual; the log and the base are written
// after it, so the replay reads the old log.
ggml_tensor * llm_build_delta_net_base::build_recurrent_attn_replay(
        llm_graph_input_rs * inp,
        ggml_tensor *        ssm_states_all,
        ggml_tensor *        q,
        ggml_tensor *        k,
        ggml_tensor *        v,
        ggml_tensor *        g,
        ggml_tensor *        b,
        ggml_tensor *        s,
        int                  il) {
    const auto * mctx_cur   = inp->mctx;
    const uint32_t kv_head  = inp->lane_head(); // == mctx->get_head() when no lane window is set
    const uint32_t mem_size = mctx_cur->get_size();

    const int64_t S_v          = s->ne[0];
    const int64_t H_v          = s->ne[2];
    const int64_t n_seqs       = s->ne[3];
    const int64_t n_seq_tokens = q->ne[2];
    const int64_t S_k          = k->ne[0];
    GGML_ASSERT(!inp->lane_active() || n_seqs == (int64_t) inp->nseq);
    const int64_t H_k          = hparams.ssm_n_group;
    const int64_t D            = S_v * S_v * H_v;
    const int64_t K_log        = mctx_cur->get_n_rs_seq() + 1;
    const int64_t L            = std::min<int64_t>(n_seq_tokens, K_log);
    const int64_t t0           = n_seq_tokens - L;

    ggml_tensor * log_all = mctx_cur->get_l_l(il);
    const int64_t row     = log_all->ne[0];
    GGML_ASSERT(g->ne[0] == 1 && "LLAMA_GDN_REPLAY: scalar-gate delta net only");
    GGML_ASSERT(k->ne[1] % H_k == 0 && row == S_k * H_k + S_v * H_v + 2 * H_v);
    GGML_ASSERT(inp->n_replay != nullptr && inp->n_replay->ne[0] == n_seqs);

    // a ubatch longer than the log also emits the state before its last K_log tokens (snapshot K_log)
    const bool    long_ubatch = n_seq_tokens > K_log;
    const int64_t K_op        = long_ubatch ? K_log + 1 : 1;

    ggml_tensor * gdn_out = ggml_gated_delta_net(ctx0, q, k, v, g, b, s, K_op);
    const size_t log_nb = log_all->nb[1];
    // the previous ubatch's log of each seq lives at its source cell (src0), which differs from
    // kv_head + s when find_slot moved the seq to gather a non-consecutive ubatch
    gdn_out->src[6] = ggml_get_rows(ctx0, log_all, inp->gdn_log_idx);
    gdn_out->src[7] = inp->n_replay;
    if (inp->s_gdn_in_place) {
        // read each seq's state row s_copy_s[i] (group 0, or the base group 1 on a pending rollback)
        // straight from the cache; the op writes both groups from registers (cache fusion)
        GGML_ASSERT(!long_ubatch && "LLAMA_GDN_INPLACE: verify-width ubatches only");
        gdn_out->src[8] = inp->s_copy_s_main;
        gdn_out->src[9] = ssm_states_all;
    }
    // SYNC (upstream #32078): the GDN op is always fused now, so the LLM_FUSED_OP_GDN_{CH,AR} fused-node
    // registration (and its backend-support probe in llama_context) no longer exists.

    const int64_t attn_score_elems    = S_v * H_v * n_seq_tokens * n_seqs;
    const int64_t state_size_per_snap = D * n_seqs;

    ggml_tensor * output = ggml_view_4d(ctx0, gdn_out,
        S_v, H_v, n_seq_tokens, n_seqs,
        ggml_row_size(gdn_out->type, S_v),
        ggml_row_size(gdn_out->type, S_v * H_v),
        ggml_row_size(gdn_out->type, S_v * H_v * n_seq_tokens),
        0);
    cb(output, "attn_output", il);

    const size_t row_size = hparams.n_embd_s() * ggml_element_size(ssm_states_all);

    // group 0 <- newest state (the first cpy after the op, so the cache fusion can write it directly)
    ggml_build_forward_expand(gf, ggml_cpy(ctx0,
        ggml_view_2d(ctx0, gdn_out, D, n_seqs, ggml_row_size(gdn_out->type, D),
                     ggml_row_size(gdn_out->type, attn_score_elems)),
        ggml_view_2d(ctx0, ssm_states_all, D, n_seqs, ssm_states_all->nb[1], (size_t) kv_head * row_size)));

    // group 1 <- the state before the first logged token: the replayed input state, or snapshot K_log
    ggml_tensor * base = long_ubatch
        ? ggml_view_2d(ctx0, gdn_out, D, n_seqs, ggml_row_size(gdn_out->type, D),
                       ggml_row_size(gdn_out->type, attn_score_elems + K_log * state_size_per_snap))
        : ggml_reshape_2d(ctx0, s, D, n_seqs);
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, base,
        ggml_view_2d(ctx0, ssm_states_all, D, n_seqs, ssm_states_all->nb[1], (size_t) (mem_size + kv_head) * row_size)));

    // log the last L tokens' k (first H_k heads; a repeated k tiles them), v, g, beta: row (cell, j)
    const size_t f   = sizeof(float);
    const size_t off = (size_t) kv_head * K_log * log_nb;
    // WP_GDN_LOG_CPY_GROUP (default 1; 0 = legacy interleaved expand): expand all four log sources
    // before the four copies so the CPY nodes are consecutive for the CUDA copy-grouping fusion.
    static const bool log_cpy_group = [] {
        const char * e = std::getenv("WP_GDN_LOG_CPY_GROUP");
        return e == nullptr || std::atoi(e) != 0;
    }();
    auto log_views = [&](ggml_tensor * src, int64_t ne0, int64_t ne1, size_t col_off,
                         ggml_tensor *& sv, ggml_tensor *& dv) {
        sv = ggml_view_4d(ctx0, src, ne0, ne1, L, n_seqs, src->nb[1], src->nb[2], src->nb[3],
                          (size_t) t0 * src->nb[2]);
        dv = ggml_view_4d(ctx0, log_all, ne0, ne1, L, n_seqs, ne0 * f, log_nb, K_log * log_nb,
                          off + col_off * f);
    };
    ggml_tensor * sv[4] = {};
    ggml_tensor * dv[4] = {};
    log_views(k, S_k, H_k, 0,                                   sv[0], dv[0]);
    log_views(v, S_v, H_v, S_k * H_k,                           sv[1], dv[1]);
    log_views(g, 1,   H_v, S_k * H_k + S_v * H_v,               sv[2], dv[2]);
    log_views(b, 1,   H_v, S_k * H_k + S_v * H_v + H_v,         sv[3], dv[3]);
    if (log_cpy_group) {
        for (int i = 0; i < 4; ++i) {
            ggml_build_forward_expand(gf, sv[i]);
        }
    }
    for (int i = 0; i < 4; ++i) {
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, sv[i], dv[i]));
    }

    flush_pending_conv_state_writes();
    return output;
}

// upstream rs_replay (#31669) variant, kept off by default (cparams.rs_replay needs LLAMA_RS_REPLAY=1)
ggml_tensor * llm_build_delta_net_base::build_recurrent_attn_rs_replay(
        llm_graph_input_rs * inp,
        ggml_tensor *        ssm_states_all,
        ggml_tensor *        q,
        ggml_tensor *        k,
        ggml_tensor *        v,
        ggml_tensor *        g,
        ggml_tensor *        b,
        ggml_tensor *        s,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const auto kv_head = mctx_cur->get_head();

    const int64_t n_pend       = cparams.n_rs_seq + 1;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    const int64_t S_k = k->ne[0];
    const int64_t H_k = k->ne[1];
    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];
    const int64_t g0  = g->ne[0];

    const size_t row_size = ggml_row_size(ssm_states_all->type, hparams.n_embd_s());

    // the pending inputs of the cells: k [S_k, H_k, n_pend], v [S_v, H_v, n_pend], gb [g0, H_v, 2*n_pend] (the gates,
    // then the betas). The views of the ubatch cells keep the strides of these 4D views, so that -sm tensor can split
    // them by heads
    ggml_tensor * spk  = mctx_cur->get_spk_l(il);
    ggml_tensor * spv  = mctx_cur->get_spv_l(il);
    ggml_tensor * spgb = mctx_cur->get_spgb_l(il);

    ggml_tensor * ck  = ggml_reshape_4d(ctx0, spk,  S_k, H_k,   n_pend, spk->ne[1]);
    ggml_tensor * cv  = ggml_reshape_4d(ctx0, spv,  S_v, H_v,   n_pend, spv->ne[1]);
    ggml_tensor * cgb = ggml_reshape_4d(ctx0, spgb, g0,  H_v, 2*n_pend, spgb->ne[1]);

    const auto gather = [&](ggml_tensor * rows, ggml_tensor * c) {
        // the gdn op can store the new inputs into these rows while it replays them, so it reads a copy
        return ggml_reshape_4d(ctx0, build_rs(inp, rows, rows->ne[0], n_seqs, nullptr), c->ne[0], c->ne[1], c->ne[2], n_seqs);
    };

    ggml_tensor * pk  = gather(spk,  ck);
    ggml_tensor * pv  = gather(spv,  cv);
    ggml_tensor * pgb = gather(spgb, cgb);

    const bool keep = rs_replay_keep(cparams, n_seq_tokens);

    ggml_tensor * state_dst = ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), n_seqs, ssm_states_all->nb[1], kv_head*row_size);

    // store the inputs of the new tokens as pending; only used when keep, a longer ubatch stores its first n_pend tokens
    const auto store_inputs = [&]() {
        const int64_t n_st = std::min(n_seq_tokens, n_pend);

        const auto store = [&](ggml_tensor * x, ggml_tensor * c, int64_t t0) {
            ggml_tensor * x_st = ggml_view_4d(ctx0, x, x->ne[0], x->ne[1], n_st, n_seqs, x->nb[1], x->nb[2], x->nb[3], 0);
            ggml_tensor * dst  = ggml_view_4d(ctx0, c, x->ne[0], x->ne[1], n_st, n_seqs, c->nb[1], c->nb[2], c->nb[3],
                    kv_head*c->nb[3] + t0*c->nb[2]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, x_st, dst));
        };

        store(k, ck,  0);
        store(v, cv,  0);
        store(g, cgb, 0);
        store(b, cgb, n_pend);
    };

    // the gdn op replays the kept pending tokens, then runs the new tokens
    ggml_tensor * result = ggml_gated_delta_net_ext(ctx0, q, k, v, g, b, s, pk, pv, pgb, inp->rep_n, keep);

    ggml_tensor * output = ggml_view_4d(ctx0, result, S_v, H_v, n_seq_tokens, n_seqs,
            ggml_row_size(result->type, S_v),
            ggml_row_size(result->type, S_v*H_v),
            ggml_row_size(result->type, S_v*H_v*n_seq_tokens), 0);
    cb(output, "attn_output", il);

    // keep: the state after the replay, else the final state
    ggml_tensor * new_state = ggml_view_2d(ctx0, result, hparams.n_embd_s(), n_seqs,
            ggml_row_size(result->type, hparams.n_embd_s()),
            ggml_row_size(result->type, S_v*H_v*n_seq_tokens*n_seqs));
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_state, state_dst));

    store_inputs();

    return output;
}

ggml_tensor * llm_build_delta_net_base::build_recurrent_attn(
        llm_graph_input_rs * inp,
        ggml_tensor *        ssm_states_all,
        ggml_tensor *        q,
        ggml_tensor *        k,
        ggml_tensor *        v,
        ggml_tensor *        g,
        ggml_tensor *        b,
        ggml_tensor *        s,
        int                  il) {
    if (cparams.rs_replay) {
        return build_recurrent_attn_rs_replay(inp, ssm_states_all, q, k, v, g, b, s, il);
    }

    const auto * mctx_cur   = inp->mctx;
    const uint32_t kv_head  = inp->lane_head(); // == mctx->get_head() when no lane window is set
    const uint32_t mem_size = mctx_cur->get_size();

    const int64_t S_v          = s->ne[0];
    const int64_t H_v          = s->ne[2];
    const int64_t n_seqs       = s->ne[3];
    const int64_t n_seq_tokens = q->ne[2];
    GGML_ASSERT(!inp->lane_active() || n_seqs == (int64_t) inp->nseq);

    const bool keep = cparams.n_rs_seq > 0;

    if (!keep) {
        auto attn_out = build_delta_net(q, k, v, g, b, s);
        ggml_tensor * output    = attn_out.first;
        ggml_tensor * new_state = attn_out.second;
        cb(output, "attn_output", il);
        cb(new_state, "new_state", il);

        ggml_build_forward_expand(gf,
                ggml_cpy(ctx0, new_state,
                    ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), n_seqs, ssm_states_all->nb[1],
                        kv_head * hparams.n_embd_s() * ggml_element_size(ssm_states_all))));

        flush_pending_conv_state_writes();
        return output;
    }

    const int64_t D = S_v * S_v * H_v;
    const int64_t K = cparams.n_rs_seq + 1;

    if (mctx_cur->gdn_replay()) {
        return build_recurrent_attn_replay(inp, ssm_states_all, q, k, v, g, b, s, il);
    }

    // state s is 4D [S_v, S_v, H_v, n_seqs]; K snapshot slots are written into the output.
    ggml_tensor * gdn_out = ggml_gated_delta_net(ctx0, q, k, v, g, b, s, K);
    const int64_t attn_score_elems    = S_v * H_v * n_seq_tokens * n_seqs;
    const int64_t state_size_per_snap = S_v * S_v * H_v * n_seqs;

    ggml_tensor * output = ggml_view_4d(ctx0, gdn_out,
        S_v, H_v, n_seq_tokens, n_seqs,
        ggml_row_size(gdn_out->type, S_v),
        ggml_row_size(gdn_out->type, S_v * H_v),
        ggml_row_size(gdn_out->type, S_v * H_v * n_seq_tokens),
        0);
    cb(output, "attn_output", il);

    const size_t row_size = hparams.n_embd_s() * ggml_element_size(ssm_states_all);

    // op writes the last min(n_seq_tokens, K) snapshots; trailing slots are left unwritten
    const int64_t n_written = std::min<int64_t>(n_seq_tokens, K);

    // write the produced snapshots into the recurrent cache (snapshot slot i -> rollback group i)
    ggml_tensor * src = ggml_view_3d(ctx0, gdn_out,
        D, n_seqs, n_written,
        ggml_row_size(gdn_out->type, D),
        ggml_row_size(gdn_out->type, state_size_per_snap),
        ggml_row_size(gdn_out->type, attn_score_elems));

    ggml_tensor * dst = ggml_view_3d(ctx0, ssm_states_all,
        D, n_seqs, n_written,
        ssm_states_all->nb[1],
        (size_t) mem_size * row_size,
        (size_t) kv_head * row_size);

    ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));

    flush_pending_conv_state_writes();
    return output;
}
