#include "server-context.h"
#include <atomic>
#include <thread>
#include "base64.hpp"
#include "server-chat.h"
#include "server-common.h"
#include "server-decision.h"
#include "server-http.h"
#include "server-task.h"
#include "server-queue.h"
#include "server-slot-store.h"
#include "../src/llama-model.h"
#include "../src/llama-context.h"
#include "../src/llama-ext.h"
#include "../src/llama-kv-cache-paged.h"
#include "../src/llama-memory-hybrid.h"
#include "../src/memory-tier/mt-tiered.h"
#include "../src/weight-pager/wp-pager.h"
#include "../src/weight-pager/wp-pager-set.h"
#include "../src/pipeline/pipe-dense-segment-client.h"
#include "../src/pipeline/pipe-dense-segment-manifest.h"
#include "server-realtime.h"
#include "server-schema.h"
#include "server-slot-sched.h"
#include "server-stream.h"

#include "build-info.h"
#include "common.h"
#include "fit.h"
#include "llama.h"
#include "log.h"
#include "sampling.h"
#include "reasoning-budget.h"
#include "speculative.h"
#include "spec-adapt.h"
#include "spec-alloc.h"
#include "wp-spec-timers.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "base64.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cinttypes>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <memory>
#include <filesystem>
#include <mutex>
#include <random>
#include <thread>
#include <utility>
#include <fstream>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <malloc.h>

// AR pipeline state dump (defined in ggml-cuda.cu / allreduce.cu, exported
// via ggml/include/ggml-cuda.h). Declared locally + weak, same pattern as
// ggml_backend_cuda_wp_graph_counts in src/llama-context.cpp, so this stays
// null (and is skipped below) on any build that doesn't link ggml-cuda's TP
// internal-AllReduce path -- no hard #include "ggml-cuda.h" dependency here.
extern "C" void ggml_backend_cuda_ar_dump_state(const char * reason) __attribute__((weak));

// fix problem with std::min and std::max
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

constexpr int HTTP_POLLING_SECONDS = 1;

// set once a target sequence state turns out to be unserializable (size 0, e.g. IKF_TP=2): prompt cache saves and
// context checkpoints are skipped for the rest of the run
static std::atomic<bool> g_tgt_state_unsupported{false};

static bool server_ds4_const_shape_enabled() {
    const char * value = std::getenv("WP_DS4_CONST_SHAPE");
    return value != nullptr && value[0] == '1';
}

// WP_SPEC_FULL_CLONE=1: post_decode() snapshots the sampler with the full clone (scratch included).
// Unset: the snapshot skips the scratch buffers, the rollback state is the same.
static bool server_spec_full_clone() {
    static const bool enabled = [] {
        const char * value = std::getenv("WP_SPEC_FULL_CLONE");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

// MAD-LAB / verify-width padding is a separate, opt-in knob from
// WP_DS4_CONST_SHAPE (2026-08-24 split). WP_DS4_CONST_SHAPE=1 alone no
// longer implies a default width of 7: measured live, that implicit pad
// drove every verify step to worst-case-width dense compute (decode
// 2.56->1.39 t/s, -45%) because DS4 verify cost scales with tokens
// verified (see server_spec_const_width() call sites below) -- padding is
// not free dispatch overhead, it is real additional expert routing/compute.
// WP_SPEC_CONST_WIDTH must be set explicitly to pad the verify batch; it
// is deprecated in favor of running const-shape unpadded. Neither var set,
// or WP_SPEC_CONST_WIDTH=0 -> width 0 -> byte-identical to the pre-existing
// off path either way.
// IKF_CHAIN=1: device-chained speculative rounds (update_slots() -> ikf_chain_try_begin()). Read once.
static bool ikf_chain_env() {
    static const bool s_on = [] {
        const char * e = std::getenv("IKF_CHAIN");
        return e != nullptr && std::atoi(e) == 1;
    }();
    return s_on;
}

// DSPARK_NMAX_ADAPT=<hi>:<theta>[:<alpha>] (with DSPARK_NMAX_SOLO=<lo>): a single generating slot drafts <hi> tokens while the
// EMA (rate alpha, default 0.15) of "the first 3 drafts of a round were all accepted" is above theta (down again below
// theta - 0.15), else <lo>. Fed by normal verify rounds and IKF_CHAIN rounds; a chain session whose width no longer matches
// (after >= 16 read rounds) ends so the next session starts at the new width. Unset: off.
struct server_nmax_adapt_cfg { int32_t hi = 0; int32_t lo = 0; float theta = 0.0f; float alpha = 0.15f; };
static const server_nmax_adapt_cfg & server_nmax_adapt() {
    static const server_nmax_adapt_cfg c = [] {
        server_nmax_adapt_cfg r;
        const char * e = std::getenv("DSPARK_NMAX_ADAPT");
        const char * l = std::getenv("DSPARK_NMAX_SOLO");
        if (!e || !l) return r;
        float th = 0.0f, al = 0.15f; int hi = 0;
        const int n = sscanf(e, "%d:%f:%f", &hi, &th, &al);
        if (n < 2 || hi < 1 || atoi(l) < 1 || hi == atoi(l)) return r;
        r.hi = hi; r.lo = atoi(l); r.theta = th; r.alpha = n >= 3 ? al : 0.15f;
        return r;
    }();
    return c;
}

static int32_t server_spec_const_width() {
    static const int32_t width = [] {
        const char * value = std::getenv("WP_SPEC_CONST_WIDTH");
        return value != nullptr ? std::atoi(value) : 0;
    }();
    return width;
}

// WP_SPEC_DYNW=1: per-request dynamic verify width (port of radiance patch_dynwidth.py).
// Each slot keeps an EMA of its accepted draft count. With WP_SPEC_DYNW_MIN_BATCH (default 5)
// or more generating slots, the draft is truncated to ceil(ema) + margin (floor). Cold start
// keeps the full draft. The EMA is observed below the min batch too, so it stays warm.
static constexpr float  spec_dynw_alpha  = 0.35f;
static constexpr size_t spec_dynw_margin = 2;
static constexpr size_t spec_dynw_floor  = 2;

static bool server_spec_dynw_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("WP_SPEC_DYNW");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

static bool server_spec_dynw_common() {
    static const bool common = [] {
        const char * value = std::getenv("WP_SPEC_DYNW_COMMON");
        return value != nullptr && value[0] == '1';
    }();
    return common;
}

static int32_t server_spec_dynw_min_batch() {
    static const int32_t min_batch = [] {
        const char * value = std::getenv("WP_SPEC_DYNW_MIN_BATCH");
        return value != nullptr ? std::atoi(value) : 5;
    }();
    return min_batch;
}

// WP_SPEC_BUSY_NMAX=N (unset or <= 0 = off): load-based draft cap. WP_SPEC_BUSY_MIN=K (default 2)
// is the generating-slot count at which drafts are cut to N. Measured on this rig: par3 is fastest
// at draft length 3 while par1 prefers 5, so a single fixed cap cannot suit both.
static int32_t server_spec_busy_nmax() {
    static const int32_t nmax = [] {
        const char * value = std::getenv("WP_SPEC_BUSY_NMAX");
        return value != nullptr ? std::atoi(value) : 0;
    }();
    return nmax;
}

static int32_t server_spec_busy_min() {
    static const int32_t min_busy = [] {
        const char * value = std::getenv("WP_SPEC_BUSY_MIN");
        return value != nullptr ? std::atoi(value) : 2;
    }();
    return min_busy;
}

// WP_STEP_STATS=1: per-server-decode-step wall-clock breakdown. One "step"
// is one non-idle update_slots() tick (pre_decode -> render -> decode ->
// post_decode for whichever streams had work). Splits that wall into:
//   (a) trunk llama_decode total, and inside it, graph_compute (SUM across
//       every ubatch of that decode() call -- see
//       llama_context::wp_last_graph_compute_ns(), llama-context.h/.cpp)
//       vs everything else in decode() (batch prep, logits/embd/nextn
//       readbacks, llama_synchronize)
//   (b) speculative draft generation (the common_speculative_draft(spec)
//       call in pre_decode()), plus how many llama_decode(ctx_dft) calls
//       that cost (common_speculative_last_n_draft_decodes()) and how many
//       draft tokens were accepted (accepted.size()-1 at the
//       common_speculative_accept() call site) -- lets ms/step be
//       normalised per accepted token
//   (c) acceptance / token processing (the post_decode() call: trunk
//       sampling, common_speculative_accept, slot bookkeeping, response
//       posting)
//   (d) everything else in the tick (residual)
// g134 found the pooled mean over ALL steps unusable: prefill ticks (huge
// trunk batches) swamped the mean of the many small verify ticks that are
// what this was meant to characterise. So steps are bucketed by the trunk
// batch width of the tick's LAST decode() call: <= 8 tokens = "decode"
// (verify-sized), > 8 = "prefill" -- separate running sums, separate
// banners, decode every 128 steps (they are frequent), prefill every 8
// (they are rare and everyone already knows they are slow).
// Unset: one getenv() + one bool check per call site, no timers taken --
// same footprint as the other WP_* toggles in this file.
static bool wp_step_stats_enabled() {
    static const bool enabled = [] {
        const char * v = std::getenv("WP_STEP_STATS");
        return v != nullptr && v[0] == '1';
    }();
    return enabled;
}

// WP_VRAM_LOG=1 to print the per-GPU free/used suffix appended to "slot
// release:" below (fires on every slot release, so silent by default).
static bool wp_vram_log_enabled() {
    static const bool enabled = [] {
        const char * v = std::getenv("WP_VRAM_LOG");
        return v != nullptr && v[0] == '1';
    }();
    return enabled;
}

// WP_STEP_STATS sub-timers (same gate): wall inside the big "other" / "trunk" pieces.
struct wp_step_stats_sub {
    uint64_t llama_decode_ns = 0; // llama_decode(ctx_tgt) in decode()
    uint64_t sync_ns         = 0; // decode()'s llama_synchronize(ctx_tgt)
    uint64_t spec_ns         = 0; // common_speculative_process() in decode()
    uint64_t spec_post_ns    = 0; // common_speculative_process() in post_decode() (deferred catch-up)
    uint64_t ckpt_ns         = 0; // create_checkpoint()
    uint64_t n_ckpt          = 0;
    uint64_t lookup_ns       = 0; // SLOT_STATE_STARTED block (prompt-cache lookup / restore)
    uint64_t admit_ns        = 0; // paged admission over generating slots
    uint64_t pre_decode_ns   = 0; // pre_decode() total
    uint64_t render_ns       = 0; // server_batch::render()

    void add(const wp_step_stats_sub & o) {
        llama_decode_ns += o.llama_decode_ns; sync_ns += o.sync_ns; spec_ns += o.spec_ns;
        spec_post_ns += o.spec_post_ns; ckpt_ns += o.ckpt_ns; n_ckpt += o.n_ckpt;
        lookup_ns += o.lookup_ns; admit_ns += o.admit_ns; pre_decode_ns += o.pre_decode_ns;
        render_ns += o.render_ns;
    }
};

// RAII accumulator: adds the scope's wall to *acc (and bumps *cnt) when WP_STEP_STATS=1.
struct wp_ss_timer {
    uint64_t * acc;
    uint64_t * cnt;
    std::chrono::steady_clock::time_point t0;
    wp_ss_timer(uint64_t * a, uint64_t * c = nullptr)
            : acc(wp_step_stats_enabled() ? a : nullptr), cnt(c),
              t0(acc ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point()) {}
    ~wp_ss_timer() {
        if (acc) {
            *acc += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0).count();
            if (cnt) { ++*cnt; }
        }
    }
};

struct wp_step_stats_bucket {
    uint64_t n_steps          = 0;
    uint64_t step_ns          = 0;
    uint64_t trunk_ns         = 0;
    uint64_t gc_ns            = 0;
    uint64_t draft_ns         = 0;
    uint64_t accept_ns        = 0;
    uint64_t other_ns         = 0;
    uint64_t n_draft_decodes  = 0; // sum of llama_decode(ctx_dft) calls
    uint64_t n_accepted       = 0; // sum of accepted draft tokens
    uint64_t n_decodes        = 0; // sum of trunk llama_decode calls per tick
    uint64_t n_tokens         = 0; // sum of trunk batch tokens per tick
    uint64_t n_replays        = 0; // sum of checkpoint-restore replay events
    wp_step_stats_sub sub;       // sub-timers, summed over steps
};

struct wp_step_stats_state {
    // buckets: [0] plain (no draft verified, no prompt tokens), [1..8] "spec s=k"
    // (k slots verified a draft this tick, 8 = 8+), [9] mixed (tick also ran prompt tokens)
    static constexpr int WP_SS_SPEC_MAX = 8;
    static constexpr int WP_SS_MIXED    = 9;
    static constexpr int WP_SS_N        = 10;

    // per-tick scratch, reset at the top of a counted update_slots() tick
    std::chrono::steady_clock::time_point tick_t0;
    int32_t  tick_last_n_tokens  = 0; // trunk batch width of the last decode() this tick
    uint64_t tick_trunk_ns       = 0;
    uint64_t tick_gc_ns          = 0;
    uint64_t tick_draft_ns       = 0;
    uint64_t tick_accept_ns      = 0;
    uint64_t tick_n_draft_decodes = 0;
    uint64_t tick_n_accepted      = 0;
    uint64_t tick_n_decodes       = 0;
    uint64_t tick_n_tokens        = 0;
    uint64_t tick_n_replays       = 0;
    uint64_t tick_n_spec          = 0; // slots that verified a draft this tick
    uint64_t tick_n_prompt        = 0; // decode() calls carrying prompt tokens this tick
    wp_step_stats_sub tick_sub;

    wp_step_stats_bucket bucket[WP_SS_N];
};

// One instance for the whole process (server_context has exactly one
// update_slots() driver); a free function + function-local static keeps
// this out of the class definition so the hunk touching it stays small.
static wp_step_stats_state & wp_step_stats() {
    static wp_step_stats_state s;
    return s;
}

static void wp_step_stats_print(const char * label, const wp_step_stats_bucket & b) {
    const double n = (double) b.n_steps;
    const double trunk_other_ms = (b.trunk_ns - b.gc_ns) / 1e6 / n;
    SRV_INF("wp step-stats: %-7s n=%" PRIu64 " step=%.3f ms trunk_decode=%.3f "
            "(gc=%.3f other=%.3f) draft=%.3f accept=%.3f other=%.3f ms/step "
            "n_draft_calls=%.2f decodes/tick=%.2f tokens/tick=%.1f n_accepted=%.2f "
            "replays=%" PRIu64 " (means over n; replays is the total)\n",
            label,
            b.n_steps,
            b.step_ns   / 1e6 / n,
            b.trunk_ns  / 1e6 / n,
            b.gc_ns     / 1e6 / n,
            trunk_other_ms,
            b.draft_ns  / 1e6 / n,
            b.accept_ns / 1e6 / n,
            b.other_ns  / 1e6 / n,
            b.n_draft_decodes / n,
            b.n_decodes / n,
            b.n_tokens  / n,
            b.n_accepted / n,
            b.n_replays);
    if (b.n_steps > 0) {
        const wp_step_stats_sub & u = b.sub;
        SRV_INF("wp step-stats:   sub %-7s llama_decode=%.3f sync=%.3f spec=%.3f spec_post=%.3f "
                "ckpt=%.3f (n/step=%.3f) lookup=%.3f admit=%.3f pre_decode=%.3f render=%.3f ms/step\n",
                label, u.llama_decode_ns / 1e6 / n, u.sync_ns / 1e6 / n, u.spec_ns / 1e6 / n,
                u.spec_post_ns / 1e6 / n, u.ckpt_ns / 1e6 / n, u.n_ckpt / n, u.lookup_ns / 1e6 / n,
                u.admit_ns / 1e6 / n, u.pre_decode_ns / 1e6 / n, u.render_ns / 1e6 / n);
    }
}

// WP_SPEC_PREFILL_STATS=1: per-prompt wall-clock breakdown of the draft-mtp
// hidden-state handoff cost during PROMPT PROCESSING (prefill), added to
// investigate the residual 9-20% prefill regression documented in
// draft-prefill-handoff-0912.txt (raising the target n_batch so a whole
// prompt is one server decode() call did NOT fix it -- see
// spec-prefill-stats-0912.txt for the write-up this instrumentation feeds).
//
// A "prompt" here is one slot's SLOT_STATE_STARTED -> SLOT_STATE_DONE_PROMPT
// span. Buckets, accumulated across every server-side decode() call that
// prompt takes (n_batch-bounded outer chunks -- see run_stream_decode_loop()):
//   a. target-side drain: llama_get_embeddings_nextn(ctx_tgt) /
//      ctx_tgt->synchronize() inside common_speculative_process() --
//      common/speculative.cpp (the non-mem-shared branch of
//      common_speculative_impl_draft_mtp::process()), src/llama-context.cpp
//      6574-6577 / 1350-1358.
//   b. host copies of hidden states in/out + the draft llama_batch build,
//      same process() call, common/speculative.cpp.
//   c. llama_decode(ctx_dft, ...) catch-up chunks (summed), plus chunk and
//      token counts -- same process() call.
//   (a)-(c) are pulled from common_speculative_wp_prefill_last_call_stats()
//   right after each common_speculative_process() call in decode() below.
//   d1. checkpoint capture drain: create_checkpoint()'s
//       llama_synchronize(slot.ctx_tgt) (~3738), when do_checkpoint fires
//       mid-prompt (params_base.n_ctx_checkpoints > 0 and slot.can_speculate()
//       makes checkpoints_reachable true for a spec-mtp slot regardless of
//       cache_prompt -- server-context.cpp ~5550-5553).
//   d2. decode()'s own llama_synchronize(ctx_tgt) when has_output (~5801).
//   d3. everything else inside the common_speculative_process() call
//       (server-context.cpp ~6039) that isn't (a)+(b)+(c) -- batch_in
//       seq-id bookkeeping, dispatch/call overhead.
//   e. denominator: slot.stats.t_prompt_ms() (the target's own existing
//      prompt-eval wall, t_prompt_last - t_start), read at the
//      SLOT_STATE_DONE_PROMPT -> GENERATING transition where the summary
//      line below is printed.
// Also tracked: n_target_decode_calls (how many times decode() ran
// llama_decode(ctx_tgt, ...) for this prompt) and n_target_ubatches (sum of
// ceil(n_tokens_this_call / llama_n_ubatch(ctx_tgt)) -- the number of
// internal sub-batches llama_decode()'s own splitter will have produced;
// not read back from llama-context.cpp, computed from the same inputs it
// uses, since there is no existing per-call ubatch-count accessor).
//
// Scoped to server_stream (not server_slot): decode() operates on a whole
// stream's rendered batch, and the fast path here is one active
// prompt-processing slot per stream (this instrumentation's target
// use case), matching WP_STEP_STATS' existing pooled-not-per-slot design
// above. If more than one slot in the same stream is mid-prefill at once,
// the numbers pool across them instead of separating by slot.
//
// Unset: one getenv() + one bool check per call site, no timers taken --
// same zero-cost-when-off shape as WP_STEP_STATS.
static bool wp_spec_prefill_stats_enabled() {
    static const bool enabled = [] {
        const char * v = std::getenv("WP_SPEC_PREFILL_STATS");
        return v != nullptr && v[0] == '1';
    }();
    return enabled;
}

struct wp_spec_prefill_stats_state {
    bool     active            = false; // true from SLOT_STATE_STARTED reset until the next flush
    uint64_t a_sync_ns         = 0;
    uint64_t b_copy_ns         = 0;
    uint64_t c_decode_ns       = 0;
    uint32_t c_n_chunks        = 0;
    uint64_t c_n_tokens        = 0;
    uint64_t d1_checkpoint_ns  = 0;
    uint64_t d2_decode_sync_ns = 0;
    uint64_t d3_process_other_ns = 0;
    // MAD-LAB: bucket d4 -- wall time spent INSIDE llama_context::decode()
    // itself issuing the nextn staging copy (ggml_backend_tensor_get_async
    // into llama_context's nextn_stage[] buffer), summed per target decode
    // call via llama_get_nextn_stage_copy_ns(ctx_tgt) right after each
    // llama_decode(ctx_tgt, ...) call below. This is NOT inside a/b/c
    // (those live entirely inside common_speculative_process(), called
    // AFTER decode() returns) -- it measures the in-decode extraction cost
    // the a/b/c buckets structurally cannot see. 0 unless staging is
    // actually enabled (draft-mtp's single-head pipelined path -- see
    // draft-sync-cost-0912.txt) and WP_SPEC_PREFILL_STATS is set.
    uint64_t d4_extract_ns    = 0;
    uint32_t n_target_decode_calls = 0;
    uint32_t n_target_ubatches     = 0;

    void reset() {
        *this = wp_spec_prefill_stats_state{};
        active = true;
    }
};

// MAD-125: walk the active memory pointer chain and return the
// llama_kv_cache_paged at the bottom (if any). Three nestings to cover:
//   - paged is the raw active memory (rare standalone test case)
//   - paged is the attention member of llama_memory_hybrid (hybrid models)
//   - llama_memory_hybrid is wrapped by mt::llama_memory_tiered (the
//     tiered + paged + hybrid stack — Qwen3.x family with --kv-tiered
//     and --kv-tier-paged-blocks).
// Returns nullptr when the active memory isn't running paged-blocks.
static llama_kv_cache_paged * mt_get_paged_cache(llama_memory_i * mem) {
    if (!mem) return nullptr;
    if (auto * p = dynamic_cast<llama_kv_cache_paged *>(mem)) return p;
    if (auto * h = dynamic_cast<llama_memory_hybrid *>(mem))  return h->get_mem_attn_paged();
    if (auto * t = dynamic_cast<mt::llama_memory_tiered *>(mem)) {
        return mt_get_paged_cache(t->inner_for_test());
    }
    return nullptr;
}

// MAD-122/125: write fingerprints for the token range [p0, p1). When a
// paged_cache is supplied we emit one BGE-small embedding per logical
// block via llama_kv_cache_paged::record_paged_block_fingerprint so
// query-time semantic prefetch can score at block granularity. When
// paged_cache is null we fall back to the legacy chunk-level path
// (one embedding for the whole range, position-keyed) on the tier
// wrapper — the dispatch happens at the call site so this function
// stays a single helper.
//
// mt_tier is required either way: it owns the embed_text / bge-small
// model. paged_cache is the destination; null = legacy path.
//
// Returns the number of fingerprints actually recorded.
static int mt_record_fingerprints_for_range(
        mt::llama_memory_tiered * mt_tier,
        llama_kv_cache_paged    * paged_cache,
        llama_context           * ctx,
        llama_seq_id              seq_id,
        const llama_tokens      & toks,
        int                       p0,
        int                       p1,
        uint32_t                  block_size) {
    if (!mt_tier || p1 <= p0) return 0;
    const int hi = std::min<int>(p1, (int) toks.size());
    if (hi <= p0) return 0;

    if (!paged_cache) {
        llama_tokens chunk(toks.begin() + p0, toks.begin() + hi);
        const std::string text = common_detokenize(ctx, chunk, /*special=*/ false);
        const auto emb = mt_tier->embed_text(text);
        if (emb.empty()) return 0;
        std::vector<llama_pos> positions;
        positions.reserve(hi - p0);
        for (int i = p0; i < hi; ++i) positions.push_back((llama_pos) i);
        mt_tier->record_chunk_fingerprint(
            std::move(positions), emb, mt::SemanticIndex::Tier::Warm);
        return 1;
    }

    // Paged path: walk in block_size strides starting from a block-aligned
    // floor. paged_backup is itself block-aligned so p0 should already be
    // on a boundary, but rounding down keeps the lblock arithmetic clean
    // even if a future caller passes an unaligned range.
    const uint32_t bsize = block_size > 0 ? block_size : 16u;
    const int aligned_p0 = (int)((uint32_t) p0 / bsize) * (int) bsize;
    std::vector<uint32_t> lblocks;
    std::vector<std::string> texts;
    for (int b = aligned_p0; b < hi; b += (int) bsize) {
        const int chunk_hi = std::min(b + (int) bsize, hi);
        if (chunk_hi <= b) continue;
        llama_tokens chunk(toks.begin() + b, toks.begin() + chunk_hi);
        const std::string text = common_detokenize(ctx, chunk, /*special=*/ false);
        texts.push_back(text);
        lblocks.push_back((uint32_t) b / bsize);
    }
    const auto embeddings = mt_tier->embed_text_batch(texts);
    int n_recorded = 0;
    for (size_t i = 0; i < embeddings.size(); ++i) {
        if (embeddings[i].empty()) continue;
        paged_cache->record_paged_block_fingerprint(
            seq_id, lblocks[i], embeddings[i], mt::SemanticIndex::Tier::Warm);
        ++n_recorded;
    }
    return n_recorded;
}

static common_speculative_output_limits server_output_limits(const common_params & params) {
    if (!params.mmproj.path.empty()) {
        const auto mcaps = mtmd_get_cap_from_file(params.mmproj.path.c_str());
        if (mcaps.gen_audio) {
            // some TTS models decode with embeddings output for the whole batch
            return { params.n_batch, params.n_batch };
        }
    }

    if (params.embedding ||
            (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED && params.pooling_type != LLAMA_POOLING_TYPE_NONE)) {
        return { params.n_batch, 1 };
    }

    // Any speculative run may need output rows at PREFILL positions, not just for
    // the decode-time draft block. DS4/DSpark asked for 223 output rows on the
    // first prompt-processing call of a 739-token prompt, against the
    // n_parallel*(1+n_max) budget below (~28), and tripped
    //   llama-context.cpp:2435 GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max)
    // killing the server mid-request. It only ever worked because every previous
    // measurement used a ~5-token prompt, which fit under the budget by accident.
    //
    // n_batch is the true upper bound on outputs in a batch, and this cap is only
    // an assert ceiling -- output_reserve() allocates for the REQUESTED count, not
    // for the cap -- so raising it costs no memory until the rows are really used.
    //
    // 2026-08-10 upstream sync: common_speculative_get_output_limits() below
    // returns precisely the n_parallel*(1+n_max) budget this comment documents as
    // insufficient, and now also caps PER-SEQUENCE outputs at 1+n_max. That
    // per-seq cap is enforced by its own abort in llama_context::decode, and one
    // DFlash sequence drafting a block exceeds it unaided. Hold both at n_batch.
    if (!params.speculative.types.empty()) {
        return { (int32_t) params.n_batch, (int32_t) params.n_batch };
    }

    auto result = common_speculative_get_output_limits(
            params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));

    result.total   = std::max<int32_t>(1, result.total);
    result.per_seq = std::max<int32_t>(1, result.per_seq);
    return result;
}

// a checkpoint restore dropped tokens the target had accepted - re-accept them rather than verify again
static std::vector<llama_token> server_accept_replay(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    for (size_t i = 0; i < draft.size(); ++i) {
        // the token is discarded - the call is what advances the sampler over this position
        common_sampler_sample(smpl, ctx, idxs[i]);
        common_sampler_accept(smpl, draft[i], true);
        result.push_back(draft[i]);
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// MAD-LAB IKF_ROUTE_DUMP: one line "step seq n_accepted" per slot per verify step (<path>.acc). step matches the
// route dump's batch id (llama_ikf_route_dump_step() at the verify decode); n_accepted = accepted draft tokens.
static void server_route_dump_acc(int seq, size_t n_accepted) {
    static FILE * f = [] {
        const char * p = std::getenv("IKF_ROUTE_DUMP");
        return p && *p ? std::fopen((std::string(p) + ".acc").c_str(), "w") : nullptr;
    }();
    if (f) {
        fprintf(f, "%d %d %zu\n", llama_ikf_route_dump_step(), seq, n_accepted);
        fflush(f);
    }
}

// MAD-LAB DSPARK_SIM_DUMP (debug): target logits at the verify rows (<prefix>.tgt), accept counts (<prefix>.acc)
static const char * server_sim_prefix() {
    static const char * p = std::getenv("DSPARK_SIM_DUMP");
    return p && *p ? p : nullptr;
}

static int g_server_sim_verify = -1;   // verify counter, shared by .tgt and .acc

static void server_sim_dump_tgt(llama_context * ctx, const std::vector<int32_t> & idxs, const llama_tokens & draft) {
    const char * pre = server_sim_prefix();
    if (pre == nullptr) {
        return;
    }
    static std::vector<int32_t> slids;
    static FILE * f = nullptr;
    static bool warned = false;
    const int verify_idx = ++g_server_sim_verify;
    if (slids.empty()) {
        char path[1024];
        snprintf(path, sizeof(path), "%s.slids", pre);
        if (FILE * fs = std::fopen(path, "rb")) {
            fseek(fs, 0, SEEK_END);
            const long sz = ftell(fs);
            fseek(fs, 0, SEEK_SET);
            slids.resize(sz > 0 ? (size_t) sz / sizeof(int32_t) : 0);
            const size_t got = slids.empty() ? 0 : fread(slids.data(), sizeof(int32_t), slids.size(), fs);
            slids.resize(got);
            fclose(fs);
        }
        if (slids.empty()) {
            return;   // no shortlist dump yet: skip this step
        }
    }
    if (f == nullptr) {
        char path[1024];
        snprintf(path, sizeof(path), "%s.tgt", pre);
        f = std::fopen(path, "ab");
    }
    if (f == nullptr) {
        return;
    }

    const llama_model * model = llama_get_model(ctx);
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int32_t N = (int32_t) slids.size();
    const int32_t K = std::min<int32_t>(64, n_vocab);
    const float Ts[4] = { 0.6f, 0.7f, 0.8f, 1.0f };

    for (size_t k = 0; k < idxs.size(); ++k) {
        const float * lg = llama_get_logits_ith(ctx, idxs[k]);
        if (lg == nullptr) {
            if (!warned) {
                fprintf(stderr, "DSPARK_SIM_DUMP: null target logits at verify row %zu, skipping\n", k);
                warned = true;
            }
            continue;
        }

        float m = -INFINITY;
        for (int32_t v = 0; v < n_vocab; ++v) {
            m = std::max(m, lg[v]);
        }
        float lse[4];
        for (int t = 0; t < 4; ++t) {
            double sum = 0.0;
            for (int32_t v = 0; v < n_vocab; ++v) {
                sum += std::exp((double) (lg[v] - m) / Ts[t]);
            }
            lse[t] = (float) ((double) m / Ts[t] + std::log(sum));
        }

        std::vector<int32_t> order(n_vocab);
        for (int32_t v = 0; v < n_vocab; ++v) {
            order[v] = v;
        }
        std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](int32_t x, int32_t y) {
            return lg[x] > lg[y] || (lg[x] == lg[y] && x < y);
        });

        const int32_t hdr[8] = { 0x54475431, verify_idx, (int32_t) k, -1, n_vocab,
                k < draft.size() ? (int32_t) draft[k] : -1, (int32_t) draft.size(), N };
        fwrite(hdr, sizeof(int32_t), 8, f);
        fwrite(lse, sizeof(float), 4, f);
        for (int32_t j = 0; j < 64; ++j) {
            const int32_t id = j < K ? order[j] : -1;
            const float   lv = j < K ? lg[id]   : -INFINITY;
            fwrite(&id, sizeof(int32_t), 1, f);
            fwrite(&lv, sizeof(float), 1, f);
        }
        std::vector<float> zs(N);
        for (int32_t j = 0; j < N; ++j) {
            const int32_t id = slids[j];
            zs[j] = id >= 0 && id < n_vocab ? lg[id] : NAN;
        }
        fwrite(zs.data(), sizeof(float), N, f);
    }
    fflush(f);
}

static void server_sim_dump_acc(size_t n_draft, size_t n_accepted) {
    if (server_sim_prefix() == nullptr) {
        return;
    }
    static FILE * f = nullptr;
    if (f == nullptr) {
        char path[1024];
        snprintf(path, sizeof(path), "%s.acc", server_sim_prefix());
        f = std::fopen(path, "ab");
    }
    if (f) {
        fprintf(f, "%d %zu %zu\n", g_server_sim_verify, n_draft, n_accepted);
        fflush(f);
    }
}

// synthetic draft verification for benchmarking - accept draft tokens at random instead of by match with the target
// on replay the draft was already accepted before a context checkpoint restore, so repeat the same decisions
static std::vector<llama_token> server_sample_and_accept_synth(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft,
        const std::vector<double> & synth_probs,
        std::mt19937 & rng,
        bool is_replay) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);
    GGML_ASSERT(synth_probs.size() >= draft.size());

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    for (size_t i = 0; i < draft.size(); ++i) {
        const llama_token id = common_sampler_sample(smpl, ctx, idxs[i]);
        const bool accept = is_replay || dist(rng) < synth_probs[i];
        // do not accept a drafted EOG token - it would end the generation early
        // on replay the last token is from the target and can be EOG, so skip this check
        if (accept && (is_replay || !llama_vocab_is_eog(vocab, draft[i]))) {
            // synthetic draft tokens do not advance grammar or reasoning state
            // the last replay token is from the target and must advance both
            const bool is_replay_target = is_replay && i + 1 == draft.size();
            common_sampler_accept(smpl, draft[i], is_replay_target);
            result.push_back(draft[i]);
            continue;
        }

        common_sampler_accept(smpl, id, true);
        result.push_back(id);
        return result;
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// DSPARK_STEP_TIMING=1: host wall time of server loop phases, one stderr line per phase
// ("DSPARK_STEP_TIMING t=<ms> dt=<ms> srv <phase> [slot=<id>]"). Off = one cached bool check.
// t origin is per process file (first server event), so compare dt values across the two files.
static bool srv_step_timing_on() {
    static const bool on = [] { const char * e = std::getenv("DSPARK_STEP_TIMING"); return e != nullptr && std::atoi(e) != 0; }();
    return on;
}
static double srv_step_now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static double srv_step_origin_ms() {
    static const double t0 = srv_step_now_ms();
    return t0;
}
struct srv_step_scope {
    const char * what;
    int          slot;
    double       t0 = 0.0;
    srv_step_scope(const char * what, int slot = -1) : what(what), slot(slot) {
        if (srv_step_timing_on()) {
            srv_step_origin_ms();
            t0 = srv_step_now_ms();
        }
    }
    ~srv_step_scope() {
        if (!srv_step_timing_on()) {
            return;
        }
        const double t1 = srv_step_now_ms();
        if (slot >= 0) {
            fprintf(stderr, "DSPARK_STEP_TIMING t=%.3f dt=%.3f srv %s slot=%d\n", t1 - srv_step_origin_ms(), t1 - t0, what, slot);
        } else {
            fprintf(stderr, "DSPARK_STEP_TIMING t=%.3f dt=%.3f srv %s\n", t1 - srv_step_origin_ms(), t1 - t0, what);
        }
    }
};

// state diagram: https://github.com/ggml-org/llama.cpp/pull/9283
enum slot_state {
    SLOT_STATE_IDLE,
    SLOT_STATE_WAIT_OTHER, // after assigning a task, but waiting for parent slot to process prompt
    SLOT_STATE_STARTED,    // after assigning a task and about to process prompt
    SLOT_STATE_PROCESSING_PROMPT,
    SLOT_STATE_DONE_PROMPT,
    SLOT_STATE_GENERATING,
};

struct server_slot; // forward declaration

struct server_batch {
    llama_batch batch;
    bool batch_rendered = false;

    // upstream's common_batch (llama_batch_ext), rendered only for sub-batches the legacy llama_batch
    // cannot express: tokens mixed with embeddings, or decision_order (joint decision heads, Clef vision)
    // see render_ext(). Everything else keeps decoding through the legacy llama_batch above.
    common_batch view;

    struct token {
        int32_t id_slot;
        llama_token token;
        std::array<llama_pos, GGML_MROPE_SECTIONS> pos; // only pos[0] is used for text tokens
        bool output;
        bool is_prompt; // for stats tracking
        int32_t decision_order = 0;
        int32_t decision_group = 0;
        int32_t i_embd = -1; // row in embd, -1 if this is a token
    };
    std::vector<token> tokens;
    int32_t n_tokens_alloc = 0;
    int32_t n_embd = 0;

    // track if given slot can be batched with slots already in the batch
    server_slot * slot_batched = nullptr;

    // embedding entries, they can be mixed with tokens if the context supports it (see needs_ext())
    // in the legacy (non-mixed) case we temporarily swap out the tokens arr and restore it on clear()
    llama_token * tokens_ptr = nullptr;
    std::vector<float> embd; // n_embd per row

    bool has_decision_order = false;

    float  alora_scale       = -1.0f;
    size_t alora_disabled_id = 0;

    server_batch() {
        batch.pos = nullptr; // sentinel: uninitialized batch
    }

    ~server_batch() {
        if (batch.pos != nullptr) {
            clear();
            llama_batch_free(batch);
        }
    }

    void init(int32_t n_tokens_alloc, int32_t n_embd) {
        this->n_tokens_alloc = n_tokens_alloc;
        this->n_embd = n_embd;
        batch = llama_batch_init(n_tokens_alloc, 0, 1);
        view = common_batch(); // rebound to the current context on first render_ext()
        tokens_ptr = batch.token;
        tokens.reserve(n_tokens_alloc);
    }

    bool add(int32_t id_slot, llama_token token, llama_pos pos, bool output, bool is_prompt) {
        GGML_ASSERT(batch.pos != nullptr);
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, token, { pos, 0, 0, 0 }, output, is_prompt });
        return true;
    }

    // embd_in has n_embd values, pos has GGML_MROPE_SECTIONS values
    bool add_embd(int32_t id_slot, const float * embd_in, const llama_pos * pos, bool output, bool is_prompt) {
        GGML_ASSERT(batch.pos != nullptr);
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, LLAMA_TOKEN_NULL, { pos[0], pos[1], pos[2], pos[3] }, output, is_prompt });
        tokens.back().i_embd = (int32_t) (embd.size() / n_embd);
        embd.insert(embd.end(), embd_in, embd_in + n_embd);
        return true;
    }

    bool has_embd() const {
        return !embd.empty();
    }

    // true if the batch holds both tokens and embeddings
    bool is_mixed() const {
        return has_embd() && embd.size() != (size_t) tokens.size() * n_embd;
    }

    // true if the batch cannot be expressed as a legacy llama_batch and has to go through render_ext()
    bool needs_ext() const {
        return is_mixed() || has_decision_order;
    }

    void clear() {
        tokens.clear();
        embd.clear();
        common_batch_clear(batch);
        slot_batched      = nullptr;
        alora_scale       = -1.0f;
        alora_disabled_id = 0;
        batch_rendered    = false;
        has_decision_order = false;
        if (batch.token == nullptr) {
            batch.token = tokens_ptr;
            batch.embd  = nullptr;
        }
    }

    int32_t size() const {
        return (int32_t)tokens.size();
    }

    // remove the entries after the first n
    void truncate(int32_t n) {
        GGML_ASSERT(n >= 0 && n <= size());
        GGML_ASSERT(!batch_rendered);
        for (int32_t i = n; i < size(); i++) {
            if (tokens[i].i_embd >= 0) {
                embd.resize((size_t) tokens[i].i_embd * n_embd);
                break;
            }
        }
        tokens.resize(n);
    }

    void set_output(int32_t idx, bool output) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].output = output;
    }

    void set_all_output() {
        for (auto & token : tokens) {
            token.output = true;
        }
    }

    void set_decision_order(int32_t idx, int32_t order) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].decision_order = order;
        has_decision_order = has_decision_order || order != 0;
    }

    void set_decision_group(int32_t idx, int32_t group) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].decision_group = group;
        // a non-zero decision group needs the llama_batch_ext path, like decision_order (see needs_ext())
        has_decision_order = has_decision_order || group != 0;
    }

    // renders the whole batch as a legacy llama_batch; the entries stay addressable by index
    // (embedding entries of a mixed batch only get a placeholder token here, see needs_ext())
    void render() {
        GGML_ASSERT(!batch_rendered);
        GGML_ASSERT(batch.pos != nullptr);
        common_batch_clear(batch);
        for (int32_t i = 0; i < size(); i++) {
            const auto & t = tokens[i];
            common_batch_add(batch, t.token, t.pos[0], { t.id_slot }, t.output);
        }
        if (has_embd() && !is_mixed()) {
            batch.token = nullptr; // will be restored on clear()
            batch.embd  = embd.data();
        }
        batch_rendered = true;
    }

    // M-RoPE positions of the current embedding view: section-major, pos_embd[j*n + i], as the llama_batch
    // compat layer reads them for embedding batches (only the first n_pos_per_embd sections are used)
    mutable std::vector<llama_pos> pos_embd;

    llama_batch get_view(int32_t off, int32_t n_tokens) const {
        GGML_ASSERT(batch.pos != nullptr);
        GGML_ASSERT(batch_rendered);
        GGML_ASSERT(off >= 0 && off < size());
        GGML_ASSERT(n_tokens > 0 && off + n_tokens <= size());

        auto * token = batch.token ? batch.token + off          : nullptr;
        auto * embd  = batch.embd  ? batch.embd  + off * n_embd : nullptr;

        llama_pos * pos = batch.pos + off;
        if (embd) {
            // an embedding view carries the full per-section positions (image grids, broadcast text positions)
            pos_embd.resize((size_t) n_tokens * GGML_MROPE_SECTIONS);
            for (int32_t j = 0; j < GGML_MROPE_SECTIONS; j++) {
                for (int32_t i = 0; i < n_tokens; i++) {
                    pos_embd[(size_t) j * n_tokens + i] = tokens[off + i].pos[j];
                }
            }
            pos = pos_embd.data();
        }

        llama_batch view = {
            n_tokens,
            token,
            embd,
            pos,
            batch.n_seq_id + off,
            batch.seq_id   + off,
            batch.logits   + off,
        };

        return view;
    }

    // render the sub-batch [off, off + n_tokens) into the common_batch (llama_batch_ext), for needs_ext() batches
    // index i in the returned batch is index off + i here; decode it with llama_process()
    common_batch & render_ext(llama_context * ctx, int32_t off, int32_t n_tokens) {
        GGML_ASSERT(off >= 0 && off < size());
        GGML_ASSERT(n_tokens > 0 && off + n_tokens <= size());

        if (view.batch == nullptr) {
            view = common_batch(ctx);
        }

        view.clear();
        for (int32_t i = off; i < off + n_tokens; i++) {
            const auto & t = tokens[i];
            if (t.i_embd >= 0) {
                view.add_embd({ embd.data() + (size_t) t.i_embd * n_embd, 1, (size_t) n_embd }, t.pos.data(), t.id_slot, t.output);
            } else {
                view.add(t.token, t.pos[0], t.id_slot, t.output);
            }
            view.tokens.back().decision_order = t.decision_order;
            view.tokens.back().decision_group = t.decision_group;
        }
        return view;
    }
};

struct server_slot {
    int id;

    // MAD-LAB DS4-Flash pipeline-streams: this slot's index WITHIN its
    // stream (0..stream.slots.size()-1), NOT the global slot id. Every
    // per-stream resource -- spec/spec2's dparams array (sized by that
    // stream's slot count via common_speculative_init(..., n_slots_a-or-b)),
    // and each llama_context's own KV/seq-id space (sequence ids for a
    // context must be dense from 0 for THAT context, not globally unique
    // across both contexts) -- is indexed by this, never by `id`. Set once
    // at slot construction in init(): stream_slot_idx == id for stream A
    // (slots [0, n_slots_a) happen to line up with their own local index,
    // which is exactly why a stream-B bug here went undetected until a live
    // run actually exercised stream B -- see the pipeline-streams stage-2
    // post-mortem). `id` remains the GLOBAL slot id and stays the only
    // thing used for task routing (pop_deferred_task, get_slot_by_id),
    // logging (SLT_*), and response id_slot fields -- never for indexing
    // into a per-stream resource.
    int stream_slot_idx = 0;

    // Invalidates fingerprint jobs when this slot is released or reused.
    uint64_t fp_epoch = 0;

    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;

    // High-water mark of positions backed up to warm by the proactive eviction
    // trigger. The next eviction starts here so we don't repeatedly try to
    // back up positions that are already in warm (which would be a no-op and
    // would leave the inner cache to overflow on long generations). Reset
    // when the slot's KV gets cleared (prompt_clear / reset).
    llama_pos kv_evict_through = 0;

    common_memory mem;

    // multimodal
    mtmd_context * mctx = nullptr;
    mtmd::batch_ptr mbatch = nullptr;

    struct tts_ctx {
        mtmd_helper::gen_audio ctx;
        std::vector<float> h_state_prompt; // the first h_state after step_prompt done
        const float * h_state;
        llama_token   sampled;
        int32_t       n_decoded;
        bool          stop;
        bool is_supported() const {
            return ctx.valid();
        }
        void reset() {
            ctx.reset();
            h_state_prompt.clear();
            h_state   = nullptr;
            sampled   = LLAMA_TOKEN_NULL;
            n_decoded = 0;
            stop      = false;
        }
    };
    tts_ctx tts;

    // speculative decoding
    common_speculative * spec;

    llama_tokens spec_draft;

    // draft candidates per token in spec_draft; only draft-simple and draft-mtp fill it
    std::vector<std::vector<llama_token_data>> spec_draft_q;
    // MAD-LAB: DFlash2 fast drafter per-row top probability of spec_draft (DFLASH2_ALLOC); empty when not filled
    std::vector<float> spec_draft_conf;
    // DFLASH2_LOOKUP state: the parked n-gram draft of this step, the source of the verified draft (1 = lookup) and the
    // per-row accept counts of lookup drafts (this request; prior 0.3 per row)
    llama_tokens spec_draft_lookup;
    int          spec_src = 0;
    double       lk_acc[8] = {}, lk_trl[8] = {};
    void lk_probs(double * p) const { for (int i = 0; i < 8; ++i) p[i] = (lk_acc[i] + 0.6) / (lk_trl[i] + 2.0); }

    // DSPARK_NMAX_ADAPT state: EMA of full acceptance of the first 3 drafts, current choice, draft size of the last verify
    float   adapt_e3      = 0.0f;
    bool    adapt_hi      = false;
    int32_t adapt_last_nd = 0;

    void adapt_note(int32_t n_acc, int32_t n_draft) {
        const auto & c = server_nmax_adapt();
        if (c.hi <= 0 || n_draft < 3) return;
        adapt_e3 += c.alpha * ((n_acc >= 3 ? 1.0f : 0.0f) - adapt_e3);
        if (!adapt_hi && adapt_e3 > c.theta) adapt_hi = true;
        else if (adapt_hi && adapt_e3 < c.theta - 0.15f) adapt_hi = false;
    }
    llama_tokens spec_prompt;
    std::vector<int32_t> spec_i_batch;
    common_prompt_checkpoint spec_ckpt;
    bool spec_is_replay = false;
    // WP_SPEC_DYNW: EMA of accepted draft tokens for the current request (cleared in reset())
    bool  spec_dynw_has_ema = false;
    float spec_dynw_ema     = 0.0f;
    std::mt19937 spec_synth_rng;
    // MAD-LAB: DSpark speculative sampling (--spec-draft-sampling stochastic)
    common_speculative_draft_q spec_dspark_q;     // draft distribution of spec_draft, filled by the drafter
    std::mt19937               spec_accept_rng;   // accept/reject + residual + bonus draws
    bool                       spec_replay_stoch = false; // the replayed draft is a stochastic round's output
    bool                       spec_replay_reject = false; // the replayed draft was verified by upstream rejection (#27694)

    // TODO: move members that belong to the task (such as `generated`, `has_new_line`) to task_results_state
    //       see https://github.com/ggml-org/llama.cpp/pull/18283#issuecomment-3710175837
    std::unique_ptr<const server_task> task;
    std::unique_ptr<const server_task> task_prev; // used for debugging

    // used to determine the slot that has been used the longest
    int64_t t_last_used = -1;

    // generation props
    int32_t n_ctx   = 0;  // context size per slot
    int32_t n_keep  = 0;
    int32_t i_batch = -1;

    // MAD-LAB: (prompt - 4) checkpoint pending from the GDN snapshots of this slot's batch.
    // Set in pre_decode(), consumed in run_stream_decode_loop().
    bool snap_ckpt_pending  = false;
    int32_t snap_ckpt_batch = 0; // tokens in the batch that must be decoded in one call
    // ...and, once that batch has decoded, taken right after the first token is sent (the
    // rollback snapshots stay valid until the next target decode)
    bool snap_ckpt_deferred = false;

    // MAD-LAB: DFlash prompt catch-up deferred until after the first token is sampled
    bool spec_prompt_deferred = false;

    // effective generation limit for the current task, -1 means unlimited
    int32_t n_predict_max = -1;

    // MAD-141: counts how many consecutive update_slots() iterations have
    // preempted this slot via the MAD-120 admission gate without making
    // any progress (evict_seq returned 0). Once it crosses
    // kPagedPreemptDeadlockThreshold, the slot's request is unservable
    // (the prompt simply doesn't fit alongside the rest of the live
    // workload) and we fail it with a 503-equivalent rather than spin
    // until the upstream "n_empty_consecutive > 3" safety abort fires.
    // Reset on slot.reset() and any iteration where the slot DOES make
    // progress through the prefill path.
    int32_t paged_preempt_no_progress_count = 0;

    size_t last_nl_pos = 0;

    common_chat_input generated;
    std::string  debug_generated_text;
    llama_tokens generated_tokens;
    size_t n_sent_text = 0; // number of sent text character (i.e. handle partial UTF-8 on streaming)

    std::vector<completion_token_output> generated_token_probs;

    bool has_next_token = true;
    bool has_new_line   = false;
    bool truncated      = false;

    stop_type stop;

    std::string stopping_word;

    // state
    slot_state state = SLOT_STATE_IDLE;

    server_prompt prompt;

    bool prompt_save(server_prompt_cache & prompt_cache) const {
        if (prompt.tokens.size() == 0 || g_tgt_state_unsupported.load()) {
            return false;
        }

        const int64_t t_start = ggml_time_us();

        // MAD-LAB DS4-Flash pipeline-streams: stream-local seq id, see
        // server_slot::stream_slot_idx.
        const size_t cur_size_tgt =           llama_state_seq_get_size_ext(ctx_tgt, stream_slot_idx, LLAMA_STATE_SEQ_FLAGS_NONE);
        if (cur_size_tgt == 0) {
            // a zero-size target state restores nothing: not cacheable
            g_tgt_state_unsupported.store(true);
            SLT_WRN(*this, "%s", "target state is not serializable (size 0): prompt cache disabled\n");
            return false;
        }

        const size_t cur_size_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, stream_slot_idx, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;

        const size_t cur_size = cur_size_tgt + cur_size_dft;

        SRV_TRC(" - saving prompt with length %d, total state size = %.3f MiB (draft: %.3f MiB)\n",
                (int) prompt.tokens.size(), cur_size / (1024.0 * 1024.0), cur_size_dft / (1024.0 * 1024.0));

        auto * cur = prompt_cache.alloc(prompt, cur_size_tgt, cur_size_dft);
        if (cur == nullptr) {
            return false;
        }

        // MAD-LAB: stream-local seq id (pipeline streams)
        const size_t n_tgt = llama_state_seq_get_data_ext(ctx_tgt, cur->data.main.data(), cur_size_tgt, stream_slot_idx, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t n_dft = ctx_dft ? llama_state_seq_get_data_ext(ctx_dft, cur->data.drft.data(), cur_size_dft, stream_slot_idx, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;
        if (n_tgt != cur_size_tgt || n_dft != cur_size_dft) {
            SLT_ERR(*this, "%s", "failed to save complete prompt state\n");
            prompt_cache.states.pop_back();
            return false;
        }

        SLT_TRC(*this, "prompt cache save took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);

        return true;
    }

    bool prompt_load(server_prompt_cache & prompt_cache, const server_tokens & tokens, const std::vector<common_adapter_lora_info> & lora_new) {
        bool res = prompt_cache.load(prompt, tokens, lora_new, ctx_tgt, ctx_dft, stream_slot_idx); // MAD-LAB: stream-local seq id
        if (!res) {
            SLT_WRN(*this, "%s", "failed to load prompt from cache\n");
        }

        return res;
    }

    void prompt_clear() {
        SLT_TRC(*this, "clearing prompt with %zu tokens\n", prompt.tokens.size());

        mem.seq_rm(stream_slot_idx, -1, -1); // MAD-LAB: stream-local seq id

        prompt.clear();
        kv_evict_through = 0;
    }

    std::vector<common_adapter_lora_info> lora;
    int32_t alora_invocation_start = -1;

    // sampling
    json json_schema;

    common_sampler_ptr smpl;

    llama_token sampled; // in speculative mode, this is the last accepted token

    // for TTS models, this is the embd generated from prev step, decode this to generate next hidden state
    // corresponding to one token position (size = n_embd)
    // for realtime transcription, these are the rows from the last audio stream step (size = n_rows * n_embd)
    std::vector<float> inp_embd;

    // realtime transcription, see SERVER_TASK_TYPE_TRANSCRIBE_RT
    mtmd::audio_stream_ptr audio_stream;
    bool audio_wait = false; // the stream needs more audio before it can produce rows
    std::deque<int64_t> audio_commit_rows; // end row of each non-final commit not yet completed

    // realtime conversation, see SERVER_TASK_TYPE_REALTIME
    std::unique_ptr<server_realtime_slot> rt;

    server_slot_stats stats;

    // accepted tokens per draft position
    // not in server_slot_stats to avoid copying to every task result
    std::vector<uint64_t> n_accepted_per_pos;

    std::function<void(int /* id_slot */)>   callback_on_release;
    std::function<void(const server_slot &)> callback_on_reset; // called before reset()

    // this is for printing timings with slot progress, not part of metrics
    int64_t t_print_last = 0;
    int32_t n_gen_last = 0;

    void reset() {
        SLT_DBG(*this, "%s", "\n");

        spec_is_replay = false;
        spec_dynw_has_ema = false; // new request: no accept history yet
        adapt_e3 = 0.0f; adapt_hi = false; adapt_last_nd = 0;
        spec_draft_lookup.clear(); spec_src = 0;
        for (int i = 0; i < 8; ++i) { lk_acc[i] = 0.0; lk_trl[i] = 0.0; }
        spec_dynw_ema     = 0.0f;
        snap_ckpt_pending = false;
        snap_ckpt_deferred = false;
        spec_prompt_deferred = false;

        paged_preempt_no_progress_count    = 0;  // MAD-141

        last_nl_pos    = 0;
        generated      = {};
        has_new_line   = false;
        truncated      = false;
        stop           = STOP_TYPE_NONE;
        stopping_word  = "";
        n_sent_text    = 0;

        if (can_speculate()) {
            spec_draft.clear();
            spec_draft_q.clear();
            spec_dspark_q.clear();
            spec_replay_stoch = false;
            spec_replay_reject = false;
            spec_i_batch.clear();
            spec_ckpt.clear();
        }
        generated_tokens.clear();
        generated_token_probs.clear();
        json_schema = json();

        task_prev = std::move(task);
        task.reset();

        // note: callback_on_reset() must have run before this, see release()
        stats = {};
        n_accepted_per_pos.clear();

        n_predict_max = -1;

        llama_set_sampler(ctx_tgt, stream_slot_idx, nullptr); // MAD-LAB: stream-local seq id

        // clear alora start
        alora_invocation_start = -1;

        // clear multimodal state
        mbatch.reset();

        tts.reset();

        audio_stream.reset();
        audio_wait = false;
        audio_commit_rows.clear();
        inp_embd.clear();
        rt.reset();
    }

    void init_sampler() const {
        common_sampler_reset(smpl.get());

        if (!task->need_sampling()) {
            return;
        }

        const int64_t t_start = ggml_time_us();

        int n_text = 0;

        for (int i = 0; i < (int) prompt.tokens.size(); i++) {
            const llama_token id = prompt.tokens[i];

            if (id != LLAMA_TOKEN_NULL) {
                common_sampler_accept(smpl.get(), id, false);
                n_text++;
            }
        }

        SLT_TRC(*this, "init sampler, took %0.2f ms, tokens: text = %d, total = %d\n",
                (ggml_time_us() - t_start) / 1000.0, n_text, (int) prompt.tokens.size());
    }

    // The trunk needs to emit logits at every prefill position when either:
    //  - the task asked for embeddings, or
    //  - any speculative impl needs target embeddings (MTP's hook reads
    //    h_pre_norm at every prompt position; common_speculative_need_embd
    //    queries all impls).
    bool need_embd() const {
        GGML_ASSERT(task);
        return task->need_embd();
    }

    bool can_split() const {
        GGML_ASSERT(task);
        // a decision over a non-causal context reads the whole prompt in one batch
        if (task->type == SERVER_TASK_TYPE_DECISION && !llama_get_causal_attn(ctx_tgt)) {
            return false;
        }
        // MTP supports splitting - uses task->need_embd() not need_embd()
        if (!task->need_embd()) {
            return true;
        }
        // if the context does not have a memory module then all embeddings have to be computed within a single ubatch
        if (!llama_get_memory(ctx_tgt)) {
            return false;
        }
        // context can be chunked/split if the pooling type is LAST
        const auto pooling = llama_pooling_type(ctx_tgt);
        if (pooling == LLAMA_POOLING_TYPE_LAST) {
            return true;
        }
        // causal rerankers read the last token and have a KV cache, so they can also be chunked/split.
        if (pooling == LLAMA_POOLING_TYPE_RANK && llama_get_causal_attn(ctx_tgt)) {
            return true;
        }
        // a decision task reads its outputs from the last batch
        if (task->type == SERVER_TASK_TYPE_DECISION) {
            return true;
        }
        return false;
    }

    bool can_batch_with(server_slot & other_slot) const {
        GGML_ASSERT(task);

        // a joint decision head reads the whole batch
        if (!task->decision.order.empty() || !other_slot.task->decision.order.empty()) {
            return false;
        }

        // lfm3 d1 has no memory, its prompt is read as one flat ubatch and the short convs would mix the sequences
        // TODO: batch them along the sequence dimension, this needs ubatches of sequences with unequal lengths
        if (task->decision.no_batching || other_slot.task->decision.no_batching) {
            return false;
        }

        return task->type == other_slot.task->type
            && inp_embd.size() == other_slot.inp_embd.size()
            && are_lora_equal(lora, other_slot.lora);
    }

    // returns -1 if the generation is limitless
    int32_t n_remaining() const {
        return n_predict_max == -1 ? -1 : n_predict_max - (int32_t) stats.n_gen;
    }

    bool has_budget() const {
        return n_predict_max == -1 || n_remaining() > 0;
    }

    bool is_processing() const {
        return state != SLOT_STATE_IDLE;
    }

    bool can_speculate() const {
        return !!spec;
    }

    // at temp 0 both p and q are point masses, so rejection is the same as sample-and-match
    bool use_spec_rejection() const {
        return task && task->params.sampling.temp > 0.0f;
    }

    void add_token(const completion_token_output & token) {
        if (!is_processing()) {
            SLT_WRN(*this, "%s", "slot is not processing\n");
            return;
        }

        generated_token_probs.push_back(token);
    }

    int get_n_draft_max() const {
        GGML_ASSERT(task);

        if (!can_speculate()) {
            return 0;
        }

        // determine the max draft that fits the current slot state
        // note: slot.prompt is not yet expanded with the `id` token sampled above
        //       also, need to leave space for 1 extra token to allow context shifts
        int n_draft_max = n_ctx - prompt.n_tokens() - 2;

        if (n_remaining() > 0) {
            n_draft_max = std::min(n_draft_max, n_remaining() - 1);
        }

        const int32_t spec_const_width = server_spec_const_width();
        if (spec_const_width > 0) {
            n_draft_max = std::min(n_draft_max, spec_const_width);
        }

        SLT_DBG(*this, "max possible draft: %d\n", n_draft_max);

        return n_draft_max;
    }

    // WP_SPEC_DYNW: fold one real verify round into the EMA (accepted+1 on a full draft, as radiance)
    void spec_dynw_observe(size_t n_accepted, size_t n_draft) {
        if (n_draft == 0) {
            return;
        }
        const float obs = (float) n_accepted + (n_accepted >= n_draft ? 1.0f : 0.0f);
        spec_dynw_ema     = spec_dynw_has_ema ? spec_dynw_alpha * obs + (1.0f - spec_dynw_alpha) * spec_dynw_ema : obs;
        spec_dynw_has_ema = true;
    }

    // WP_SPEC_DYNW: per-request width ceil(ema) + margin, floored; SIZE_MAX on cold start (no cap)
    size_t spec_dynw_width() const {
        if (!spec_dynw_has_ema) {
            return SIZE_MAX;
        }
        return std::max(spec_dynw_floor, (size_t) std::ceil(spec_dynw_ema) + spec_dynw_margin);
    }

    // WP_SPEC_DYNW: truncate the fresh draft to w tokens (no-op when it is already within w)
    void spec_dynw_truncate(size_t w) {
        if (spec_draft.empty() || w >= spec_draft.size()) {
            return;
        }
        spec_draft.resize(w);
        if (spec_draft_q.size() > w) {
            spec_draft_q.resize(w);
        }
        if (spec_dspark_q.n() > w) {
            spec_dspark_q.pre_join();
            spec_dspark_q.logits.resize(w * (size_t) spec_dspark_q.n_vocab);
            if (spec_dspark_q.pre_max.size() > w) {
                spec_dspark_q.pre_max.resize(w);
            }
            if (spec_dspark_q.pre_z.size() > w) {
                spec_dspark_q.pre_z.resize(w);
            }
        }
    }

    // add sampled token of this slot to the batch, optionally add the speculative draft tokens if any
    void handle_last_sampled_token(server_batch & batch) {
        bool add_ok = true;
        // the audio stream has no token before the first step, track the position with a dummy token
        const llama_token tok_track = sampled == LLAMA_TOKEN_NULL ? 0 : sampled;
        if (spec_draft.empty()) {
            // The single-token path is ordinary decode/NLL-gate scoring, not a verify batch.
            // no speculative decoding
            i_batch = batch.size();

            if (!inp_embd.empty()) {
                const int32_t n_rows = (int32_t) inp_embd.size() / batch.n_embd;
                GGML_ASSERT((int32_t) inp_embd.size() == n_rows * batch.n_embd);
                i_batch = batch.size() + n_rows - 1;
                for (int32_t i = 0; i < n_rows; i++) {
                    // text embeddings broadcast the same position across the M-RoPE sections
                    const llama_pos p = prompt.tokens.pos_next();
                    const llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, 0 };
                    // MAD-LAB: stream-local seq id, not global slot id
                    add_ok &= batch.add_embd(stream_slot_idx, inp_embd.data() + (size_t) i * batch.n_embd, pos, i == n_rows - 1, false);
                    if (i < n_rows - 1) {
                        prompt.tokens.push_back(tok_track);
                    }
                }
                if (audio_stream) {
                    inp_embd.clear(); // rows are consumed, the next step produces new ones
                }
            } else {
                add_ok &= batch.add(stream_slot_idx, sampled, prompt.tokens.pos_next(), true, false); // MAD-LAB: stream-local seq id, not global slot id
            }

            SLT_DBG(*this, "slot decode token, id=%d, n_ctx = %d, n_tokens = %d, truncated = %d\n",
                    sampled, n_ctx, prompt.n_tokens(), truncated);
        } else {
            SLT_DBG(*this, "generate_draft: id=%d, #tokens=%zu, #draft=%zu, pos_next=%d\n",
                    sampled, prompt.tokens.size(), spec_draft.size(), prompt.tokens.pos_next());

            GGML_ASSERT(spec_i_batch.empty());

            spec_i_batch.push_back(batch.size());
            for (size_t i = 0; i < spec_draft.size(); i++) {
                spec_i_batch.push_back(batch.size() + i + 1);
            }

            auto pos0 = prompt.tokens.pos_next();

            add_ok &= batch.add(stream_slot_idx, sampled, pos0++, true, false); // MAD-LAB: stream-local seq id
            for (auto token : spec_draft) {
                add_ok &= batch.add(stream_slot_idx, token, pos0++, true, false); // MAD-LAB: stream-local seq id
            }

            // MAD-LAB / WP_SPEC_CONST_WIDTH (HIP-graph shape invariance):
            // Every tensor leading dim in the DSV4 decode graph is ubatch.n_tokens
            // (comp/lid kq_mask ne[1], lid_top_k, raw k_idxs, the top-k SET_ROWS
            // index/value counts -- the whole (a)/(b)/(c)/(d) set from the shape
            // map). A spec verify batch is 1 + (accepted-forward drafts), and that
            // draft count varies 0..n_max EVERY step, so n_tokens churns and the
            // HIP-graph capture key never repeats -> capture never holds. Pad the
            // draft portion up to a CONSTANT width with masked phantom tokens so
            // every spec verify step submits exactly the same token count.
            //
            // Phantoms are pure batch padding: SAME sequence (keeps n_seqs_unq==1 ->
            // plan.n_stream constant), output=true (keeps the LM-head row count
            // constant), and they are deliberately NOT recorded in spec_i_batch and NOT pushed into
            // prompt.tokens -- so they are invisible to sampling/acceptance and to
            // the prompt. They occupy the positions a full-length draft would have
            // used; real tokens never attend to them (causal mask, strictly higher
            // positions); their KV is discarded by the unconditional
            // seq_rm(slot.id, pos_next, -1) that runs after every verify step (see
            // the accept path).
            //
            // Config, not hardcode: default off preserves current serving; set it to
            // the configured spec draft n-max and enable alongside WP_HIP_GRAPHS for
            // the capture run.
            //
            // MAD-LAB / WP_DS4_CONST_SHAPE (2026-08-24: DECOUPLED from this pad).
            // WP_DS4_CONST_SHAPE=1 no longer implies a default width here -- it used
            // to default the pin to 7 (spec-draft-n-max) when WP_SPEC_CONST_WIDTH
            // was unset, but that made every verify step pay dense compute at the
            // worst-case width even when the real accepted-draft count was small:
            // DS4 decode cost is ~linear in tokens verified (each extra verify
            // position routes several more experts), so padding is not free
            // dispatch overhead, it is real added compute -- measured decode
            // 2.56->1.39 t/s (-45%) with const-shape alone. WP_DS4_CONST_SHAPE keeps
            // the OTHER canonicalization axes constant (n_stream, index-vector rank,
            // indexer/CSA top-k KV-length padding -- see ds4_const_shape_enabled()
            // call sites in src/models/deepseek4.cpp) which is where the measured
            // expert-fingerprint stability comes from; it does NOT touch verify
            // width. Width padding is now WP_SPEC_CONST_WIDTH's decision alone,
            // independent of WP_DS4_CONST_SHAPE, and is a manual opt-in for capture
            // experiments (effectively deprecated). Unset/0 -> width 0 -> padding
            // branch below never fires -> byte-identical to the pre-existing off
            // path.
            const int32_t spec_const_width = server_spec_const_width();
            if (server_ds4_const_shape_enabled() && spec_const_width > 0) {
                GGML_ASSERT((int32_t) spec_draft.size() <= spec_const_width);
            }
            if (spec_const_width > 0 && (int32_t) spec_draft.size() < spec_const_width) {
                const llama_token mask_tok =
                    llama_vocab_mask(llama_model_get_vocab(llama_get_model(ctx_tgt)));
                if (mask_tok != LLAMA_TOKEN_NULL) {
                    for (int32_t i = (int32_t) spec_draft.size(); i < spec_const_width; ++i) {
                        add_ok &= batch.add(stream_slot_idx, mask_tok, pos0++, /*output=*/ true, false); // MAD-LAB: stream-local seq id
                    }
                } else if (server_ds4_const_shape_enabled()) {
                    GGML_ABORT("WP_DS4_CONST_SHAPE requires a vocabulary mask token for verify padding");
                }
            }
        }

        GGML_ASSERT(add_ok && "batch must be large enough to hold the sampled and draft tokens");

        prompt.tokens.push_back(tok_track);
        prompt.tokens.insert(spec_draft);
    }

    void release() {
        if (is_processing()) {
            GGML_ASSERT(task);

            ++fp_epoch;

            SLT_INF(*this, "stop processing: n_tokens = %d, truncated = %d\n", prompt.n_tokens(), truncated);

            if (ctx_tgt != nullptr) {
                const llama_pos cache_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), stream_slot_idx);
                SLT_INF(*this, "slot release: n_tokens = %d, cache_pos_max = %d\n", prompt.n_tokens(), cache_pos_max);
            }

            // host RSS at every release so a multi-turn run shows per-turn growth in the log
            {
                long rss_pages = -1;
                if (FILE * f = fopen("/proc/self/statm", "r")) {
                    long vsz_pages = 0;
                    if (fscanf(f, "%ld %ld", &vsz_pages, &rss_pages) != 2) {
                        rss_pages = -1;
                    }
                    fclose(f);
                }
                const long page_kb = sysconf(_SC_PAGESIZE) / 1024;
                const struct mallinfo2 mi = mallinfo2();
                // MAD-LAB 2026-09-13: free VRAM per GPU at every release too, so host and
                // device memory are on the same timeline in one log.
                if (wp_vram_log_enabled()) {
                    std::string vram;
                    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
                            continue;
                        }
                        size_t free_b = 0, total_b = 0;
                        ggml_backend_dev_memory(dev, &free_b, &total_b);
                        char buf[128];
                        snprintf(buf, sizeof(buf), " %s free=%.0f used=%.0f MiB", ggml_backend_dev_name(dev),
                                 free_b / 1048576.0, (total_b - free_b) / 1048576.0);
                        vram += buf;
                    }
                    SLT_INF(*this, "slot release: vram:%s\n", vram.c_str());
                }
                SLT_INF(*this, "slot release: host rss = %.1f MiB, heap in-use = %.1f MiB, heap free-retained = %.1f MiB, mmap'd = %.1f MiB, arena = %.1f MiB\n",
                        rss_pages < 0 ? -1.0 : rss_pages * page_kb / 1024.0,
                        mi.uordblks / 1048576.0, mi.fordblks / 1048576.0, mi.hblkhd / 1048576.0, mi.arena / 1048576.0);
            }

            t_last_used = ggml_time_us();

            state = SLOT_STATE_IDLE;

            // do not keep context of the child slots - the parent's context is enough
            // nor of the stateless slots - no task ever reuses it
            if (task->is_child() || task->is_stateless() || audio_stream || task->type == SERVER_TASK_TYPE_REALTIME) {
                prompt_clear();
            }

            // mtmd_helper always re-eval the whole prompt
            if (task->type == SERVER_TASK_TYPE_TTS) {
                prompt_clear();
            }

            callback_on_reset(*this);

            reset();

            callback_on_release(id);
        }
    }

    size_t find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop) {
        GGML_ASSERT(task);

        size_t stop_pos = std::string::npos;

        for (const std::string & word : task->params.antiprompt) {
            if (word.empty()) {
                continue;
            }

            size_t pos;

            if (is_full_stop) {
                const size_t tmp      = word.size() + last_token_size;
                const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;

                pos = text.find(word, from_pos);
            } else {
                // otherwise, partial stop
                pos = string_find_partial_stop(text, word);
            }

            if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
                if (is_full_stop) {
                    stop           = STOP_TYPE_WORD;
                    stopping_word  = word;
                    has_next_token = false;
                }
                stop_pos = pos;
            }
        }

        return stop_pos;
    }

    void print_timings_tg() {
        if (stats.n_gen < 100) {
            return;
        }

        const int64_t t_now = ggml_time_us();

        if (t_now - t_print_last < 3*1000*1000) {
            return;
        }

        const double n_gen_second     = stats.n_gen_tps();
        const double n_gen_second_win = 1e6 / (t_now - t_print_last) * (stats.n_gen - n_gen_last);

        t_print_last = t_now;
        n_gen_last = stats.n_gen;

        SLT_INF(*this, "n_gen = %6d, tg = %6.2f t/s, tg_3s = %6.2f t/s\n", (int) stats.n_gen, n_gen_second, n_gen_second_win);
    }

    void print_timings_pp() const {
        const double t_prompt_total = stats.t_prompt_ms();

        if (t_prompt_total < 3000.0) {
            return;
        }

        const double n_prompt_second = stats.n_prompt_tps();
        const double f_progress = task->n_tokens() > 0 ? (double) prompt.n_tokens() / task->n_tokens() : 0.0;

        SLT_INF(*this, "prompt processing, n_tokens = %6d, progress = %.2f, t = %6.2f s / %.2f tokens per second\n",
                (int) stats.n_prompt_processed, f_progress, t_prompt_total / 1e3, n_prompt_second);
    }

    void print_timings() const {
        const double t_prompt_total = stats.t_prompt_ms();
        const double t_gen_total    = stats.t_gen_ms();

        const double t_prompt        = stats.t_prompt_per_token_ms();
        const double n_prompt_second = stats.n_prompt_tps();

        const double t_gen        = stats.t_gen_per_token_ms();
        const double n_gen_second = stats.n_gen_tps();

        SLT_INF(*this,
                "prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_prompt_total, (int) stats.n_prompt_processed, t_prompt, n_prompt_second);

        SLT_INF(*this,
                "       eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_gen_total, (int) stats.n_gen, t_gen, n_gen_second);

        SLT_INF(*this,
                "      total time = %10.2f ms / %5d tokens\n",
                t_prompt_total + t_gen_total, (int) (stats.n_prompt_processed + stats.n_gen));

        SLT_INF(*this,
                "   graphs reused = %10d\n",
                llama_perf_context(ctx_tgt).n_reused);

        SLT_INF(*this,
                "  graph reallocs = %10d    / %5d        (same size) / (changed size)\n",
                llama_perf_context(ctx_tgt).n_reallocs_same, llama_perf_context(ctx_tgt).n_reallocs_diff);

        const int32_t n_draft_total       = stats.n_draft_tokens;
        const int32_t n_draft_accepted    = stats.n_draft_accepted;
        const int32_t n_draft_verif_steps = stats.n_draft_verif_steps;

        if (n_draft_total > 0) {
            const float  draft_ratio  = (float) n_draft_accepted / n_draft_total;
            const double mean_acc_len = n_draft_verif_steps > 0 ? 1.0 + (double) n_draft_accepted / (double) n_draft_verif_steps : 1.0;

            std::string acceptance_rates_per_pos;
            if (n_draft_verif_steps > 0) {
                for (size_t i = 0; i < n_accepted_per_pos.size(); ++i) {
                    if (i > 0) {
                        acceptance_rates_per_pos += ", ";
                    }
                    acceptance_rates_per_pos += string_format("%.3f", (double) n_accepted_per_pos[i] / (double) n_draft_verif_steps);
                }
            }

            SLT_INF(*this,
                    "draft acceptance = %0.5f (%5d accepted / %5d generated), mean len = %5.2f\n",
                    draft_ratio, n_draft_accepted, n_draft_total, mean_acc_len);
            // Promoted from TRC to INF (2026-08-16). This is a cumulative SURVIVAL curve
            // -- n_accepted_per_pos[i] counts verification steps that accepted at least
            // i+1 tokens, so entry i is P(accepted length > i) and the series is
            // monotonically non-increasing. It is the only line that distinguishes "the
            // drafter is weak everywhere" from "position 0 is fine and the chain dies
            // after it", and a conf gate that clamps drafting to ~1 token/block hides
            // that difference from every aggregate number, including mean length.
            //
            // It prints once per slot at task completion, not per token, so making it
            // visible costs nothing.
            SLT_INF(*this,
                    "     acc per pos = (%s)\n", acceptance_rates_per_pos.c_str());
        }

        common_speculative_print_stats(spec);
    }

    json to_json(bool only_metrics = false) const {
        json res;

        res = {
            {"id",            id},
            {"n_ctx",         n_ctx},
            {"speculative",   can_speculate()},
            {"is_processing", is_processing()},
        };

        const auto & ptask = task ? task : task_prev;

        if (ptask) {
            res["id_task"] = ptask->id;
            res["n_prompt_tokens"]           = (int32_t) prompt.tokens.size();
            res["n_prompt_tokens_processed"] = stats.n_prompt_processed;
            res["n_prompt_tokens_cache"]     = stats.n_prompt_cached;
            res["params"] = ptask->params.to_json(only_metrics);
            res["next_token"] = json::array({
                {
                    {"has_next_token", has_next_token},
                    {"has_new_line",   has_new_line},
                    {"n_remain",       n_remaining()},
                    {"n_decoded",      stats.n_gen},
                }
            });

            if (!only_metrics) {
                res["prompt"] = ptask->tokens.detokenize(ctx_tgt, true);
                res["generated"] = generated.empty() ? debug_generated_text : generated.text;
            }
        }

        return res;
    }

    // the other slot continues from the tokens processed so far
    void copy_prompt_to(server_slot & other) const {
        mem.seq_rm(other.id,     -1, -1);
        mem.seq_cp(id, other.id, -1, -1);

        other.prompt = prompt.clone();
    }

    void copy_state_to(server_slot & other) const {
        GGML_ASSERT(state == SLOT_STATE_DONE_PROMPT);

        // MAD-LAB DS4-Flash pipeline-streams: `mem` here is THIS slot's own
        // memory wrapper (bound to this->ctx_tgt/ctx_dft), so seq_cp only
        // makes sense if `other` shares the same underlying KV memory --
        // i.e. the same stream. That is also exactly why the ids below must
        // be stream_slot_idx (dense per-context seq space), not global id.
        // Parent/child slot assignment is not currently stream-aware (see
        // activate_parent_child_tasks()'s comment); if a parent and its
        // child ever land in different streams this call is wrong
        // regardless of which id flavor is used (seq_cp cannot copy KV
        // across two separate llama_context instances) -- a pre-existing,
        // separately-flagged gap this fix does not close.
        GGML_ASSERT(ctx_tgt == other.ctx_tgt && "copy_state_to: parent/child slots must share the same stream's context");
        mem.seq_rm(other.stream_slot_idx,                   -1, -1);
        mem.seq_cp(stream_slot_idx, other.stream_slot_idx,  -1, -1);

        other.i_batch = i_batch;

        other.stats = stats;

        other.prompt = prompt.clone();
        other.init_sampler();
    }
};

// encode the mtmd chunk at idx, batched with as many of the next chunks as possible
// returns 0 on success
static int encode_mtmd_chunk(const server_slot & slot, mtmd::batch_ptr & mbatch, size_t idx) {
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);

    mbatch.reset(mtmd_batch_init(mctx));
    int32_t res = mtmd_batch_add_chunk(mbatch.get(), chunk.get());
    GGML_ASSERT(res == 0); // we should never have an empty batch

    // try batching as much as possible
    int n_added = 1;
    size_t idx_cur = idx;
    while (res == 0) {
        auto [next_chunk, next_idx] = input_tokens.find_next_media_chunk(idx_cur);
        if (next_chunk == nullptr) {
            break;
        }
        res = mtmd_batch_add_chunk(mbatch.get(), next_chunk->get());
        n_added += (res == 0 ? 1 : 0);
        idx_cur = next_idx;
        SLT_DBG(slot, "try adding media chunk idx = %zu to batch, res = %d\n", next_idx, res);
        // if res != 0, batch is full or chunk is not compatible -> this loop breaks
    }

    // TODO @ngxson : move this log line to debug when it become more stable
    SLT_TRC(slot, "encoding mtmd batch from idx = %zu, n_chunks = %d\n", idx, n_added);

    res = mtmd_batch_encode(mbatch.get());
    if (res != 0) {
        SLT_ERR(slot, "failed to encode mtmd batch for chunk idx = %zu, res = %d\n", idx, res);
        return -1;
    }

    return 0;
}

// returns 0 on success
// caller need to update prompt.tokens after a successful call to keep track of the processing progress
// note: this is not a member of server_slot because we want to run it inside yield_to_queue
//       slot is passed as const to avoid accidental modification of the slot state
//       some pointers are allowed to be used, they are not used by to_json()
static int process_mtmd_chunk(const server_slot & slot, mtmd::batch_ptr & mbatch, size_t idx, size_t & n_tokens_out) {
    GGML_ASSERT(slot.mctx);
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);
    int32_t res = 0;

    auto try_decode = [&]() -> int32_t {
        if (mbatch) {
            float * embd = mtmd_batch_get_output_embd(mbatch.get(), chunk.get());
            if (embd) {
                void * cb_data = slot.spec;
                static auto cb = [](const mtmd_helper_embd_batch * b, void * user_data) -> int32_t {
                    common_speculative * spec = static_cast<common_speculative *>(user_data);

                    // upstream's helper now hands over a view; rebuild the llama_batch the fork's
                    // speculative implementations consume (pos is section-major in both)
                    std::vector<int32_t>      n_seq_id(b->n_tokens, 1);
                    std::vector<llama_seq_id> seq_id_val(b->n_tokens, b->seq_id);
                    std::vector<llama_seq_id *> seq_id(b->n_tokens);
                    std::vector<int8_t>       logits(b->n_tokens, 0);
                    for (int32_t i = 0; i < b->n_tokens; ++i) {
                        seq_id[i] = &seq_id_val[i];
                    }

                    llama_batch batch = {};
                    batch.n_tokens = b->n_tokens;
                    batch.embd     = const_cast<float *>(b->embd);
                    batch.pos      = const_cast<llama_pos *>(b->pos);
                    batch.n_seq_id = n_seq_id.data();
                    batch.seq_id   = seq_id.data();
                    batch.logits   = logits.data();

                    return common_speculative_process(spec, batch) ? 0 : 1;
                };

                llama_pos new_n_past; // unused for now
                res = mtmd_helper_decode_image_chunk(
                    mctx,
                    slot.ctx_tgt,
                    chunk.get(),
                    embd,
                    slot.prompt.tokens.pos_next(),
                    slot.stream_slot_idx, // MAD-LAB: stream-local seq id
                    llama_n_batch(slot.ctx_tgt),
                    &new_n_past,
                    cb,
                    cb_data
                );
                if (res != 0) {
                    SLT_ERR(slot, "failed to decode mtmd chunk, idx = %zu, res = %d\n", idx, res);
                    return -1;
                }
                n_tokens_out = mtmd_input_chunk_get_n_tokens(chunk.get());
                return 0; // success
            }
        }
        return 1; // (non-error) need to create & encode batch
    };

    // if the batch is already exist, try searching & encode
    res = try_decode();
    if (res == 0) {
        return 0;
    }
    if (res < 0) {
        // fatal error
        return res;
    }

    // otherwise, the batch is either uninitialized or is used up
    // we need to create & encode a new batch
    if (encode_mtmd_chunk(slot, mbatch, idx) != 0) {
        return -1;
    }

    return try_decode();
}

// MAD-LAB DS4-Flash pipeline-streams: bundles every piece of per-stream
// state that pre_decode()/decode()/post_decode() used to read off
// server_context_impl directly (ctx_tgt, ctx_dft, spec, the shared `batch`,
// the shared `slots`, and the previously function-local-static
// paged_admit_rotor). STAGE 1 (this struct's introduction): exactly one
// instance exists, built from stream A's values (ctx_tgt/ctx_dft/spec/batch
// unchanged from today), and pre_decode()/decode()/post_decode() are
// converted to take it as a parameter instead of reading `this->` members
// -- called from update_slots() unconditionally, at both
// n_pipeline_streams==1 and >=2, so the default path is byte-identical by
// construction (there is only one server_stream either way in this stage).
// STAGE 2 (not yet implemented) adds a second instance wired to
// ctx_tgt2/spec2/batch_b and a second call, driven on its own thread.
//
// mem_for_admit is deliberately NOT a field here: today's code computes it
// fresh each tick via llama_get_memory(ctx_tgt) as a pre_decode() LOCAL, not
// a stored member, so pre_decode() keeps doing exactly that off
// stream.ctx_tgt -- storing a second copy here would just be a second,
// potentially-stale, source of truth for the same pointer.
//
// alora_scale/alora_disabled_id are NOT fields here either: they already
// live on server_batch (batch.alora_scale / batch.alora_disabled_id, see
// server_batch above), so routing pre_decode()/update_slots() through
// stream.batch already makes them per-stream for free.
//
// n_swa is NOT a field here: it is llama_model_n_swa(model), a property of
// the shared model_tgt weights, identical for every stream by construction
// (all streams share one loaded model) -- there is nothing to bundle.
struct server_stream {
    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;
    llama_model   * model_dft = nullptr;
    common_speculative * spec = nullptr;

    common_context_seq_rm_type ctx_tgt_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;
    common_context_seq_rm_type ctx_dft_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    // this stream's server_batch (server_context_impl::batch for stream A,
    // ::batch_b for stream B in stage 2) -- pointer because server_batch
    // owns a llama_batch with a non-trivial destructor and is not meant to
    // be copied.
    server_batch * batch = nullptr;

    // this stream's slots, in ascending slot-id order. At
    // n_pipeline_streams==1 this is every slot, in the same order
    // std::vector<server_slot>::begin()..end() would give -- so iterate()
    // over this list is byte-identical to iterate(slots, ...) over the raw
    // member today.
    std::vector<server_slot *> slots;

    // was a function-local `static uint64_t paged_admit_rotor` inside
    // pre_decode() -- moved here because a static local is ONE counter
    // shared by every call, which is correct for a single stream but wrong
    // once stage 2 calls pre_decode() twice (once per stream) with
    // genuinely separate paged-KV pools (server_context_impl::ctx_tgt vs
    // ctx_tgt2) and no shared admission budget between them.
    uint64_t paged_admit_rotor = 0;

    // was server_context_impl::n_empty_consecutive -- same reasoning: an
    // impl-level member would be shared across streams once there are two,
    // conflating "stream A produced 4 empty batches in a row" with "stream
    // B did," which is not what the upstream safety abort (decode(),
    // ++n_empty_consecutive > 3) means to detect.
    int32_t n_empty_consecutive = 0;

    // WP_SPEC_PREFILL_STATS: per-prompt accumulator for this stream. See the
    // struct's declaration (above server_context_impl) for what each field
    // measures. No-op fields when WP_SPEC_PREFILL_STATS is unset.
    wp_spec_prefill_stats_state wp_pp_stats;
};

// add an encoded mtmd chunk to the batch of the text tokens, instead of decoding it on its own like process_mtmd_chunk()
// embd is the output of the encoder for this chunk
// returns false if the batch is full
static bool add_mtmd_chunk(const server_slot & slot, const mtmd_input_chunk * chunk, const float * embd, server_batch & batch) {
    // positions are the ones of mtmd_helper_decode_image_chunk()
    const auto * image    = mtmd_input_chunk_get_tokens_image(chunk);
    const bool   is_mrope = mtmd_decode_use_mrope(slot.mctx);
    const size_t n_tokens = mtmd_input_chunk_get_n_tokens(chunk);
    const size_t n_embd   = batch.n_embd;
    const llama_pos pos_0 = slot.prompt.tokens.pos_next();

    for (size_t i = 0; i < n_tokens; i++) {
        const llama_pos p = pos_0 + (llama_pos) i;
        llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, p };
        if (is_mrope && image) {
            const mtmd_decoder_pos rel = mtmd_image_tokens_get_decoder_pos(image, pos_0, i);
            pos[0] = rel.t;
            pos[1] = rel.y;
            pos[2] = rel.x;
            pos[3] = rel.z;
        }
        if (!batch.add_embd(slot.stream_slot_idx, embd + i * n_embd, pos, slot.need_embd(), /* is_prompt */ true)) {
            return false;
        }
    }
    return true;
}

//
// server_context_impl (private implementation)
//

// MAD-LAB pipeline-streams: LLAMA_PIPELINE_STREAM_B_BATCH (default 512) caps stream B's n_batch / n_ubatch
// (and its draft context's, see the params_dft2 block). Stream B is decode-only in practice, but prompts on its
// slots still prefill, chunked by stream B's own llama_n_batch(stream.ctx_tgt) in pre_decode().
static int32_t pipeline_stream_b_batch() {
    static const int32_t v = [] {
        const char * e = std::getenv("LLAMA_PIPELINE_STREAM_B_BATCH");
        const long n = (e != nullptr && e[0] != '\0') ? std::strtol(e, nullptr, 10) : 512;
        return n > 0 ? (int32_t) n : (int32_t) 512;
    }();
    return v;
}

// MAD-LAB pipeline-streams: memory snapshot for host RAM accounting. MemAvailable from /proc/meminfo, the rest from
// /proc/self/status. Values are reported in MB (kB / 1024), -1 when the field is missing.
static void pipeline_streams_mem_log(const char * stage) {
    auto read_kb = [](const char * path, const char * key) -> long long {
        FILE * f = std::fopen(path, "r");
        if (f == nullptr) {
            return -1;
        }
        char line[256];
        long long out = -1;
        const size_t klen = std::strlen(key);
        while (std::fgets(line, sizeof(line), f) != nullptr) {
            if (std::strncmp(line, key, klen) == 0) {
                out = std::strtoll(line + klen, nullptr, 10);
                break;
            }
        }
        std::fclose(f);
        return out;
    };
    auto to_mb = [](long long kb) -> long long { return kb < 0 ? -1 : kb / 1024; };
    const long long mem_avail  = to_mb(read_kb("/proc/meminfo",     "MemAvailable:"));
    const long long vm_rss     = to_mb(read_kb("/proc/self/status", "VmRSS:"));
    const long long rss_anon   = to_mb(read_kb("/proc/self/status", "RssAnon:"));
    const long long rss_file   = to_mb(read_kb("/proc/self/status", "RssFile:"));
    const long long rss_shmem  = to_mb(read_kb("/proc/self/status", "RssShmem:"));
    SRV_INF("pipeline-streams mem: %s MemAvailable=%lld VmRSS=%lld RssAnon=%lld RssFile=%lld RssShmem=%lld\n",
            stage, mem_avail, vm_rss, rss_anon, rss_file, rss_shmem);
}

struct server_context_impl {
    friend struct server_context;
    friend struct server_routes;

public:
    // only use these pointers outside of this class:
    //  - when not in sleeping state
    //  - and, with thread-safe APIs (e.g., tokenizer calls)
    llama_model * model_tgt = nullptr;

    mtmd_context * mctx = nullptr;
    mtmd_helper_cap mtmd_cap = {};
    // note: video_params.ffmpeg_bin_dir points into params_base, which outlives this struct
    mtmd_helper_init_opt init_opt = mtmd_helper_init_opt_default();
    const llama_vocab * vocab = nullptr;

    // prompt of the "asr" chat template, for live ASR
    llama_tokens asr_prompt;

    bool has_cap_tts() const {
        return mtmd_cap.audio_gen;
    }

    bool has_cap_chat() const {
        return mtmd_cap.chat;
    }

    server_decision_context decision;

    server_queue    queue_tasks;
    server_response queue_results;

    // note: chat_params must not be refreshed upon existing sleeping state
    server_chat_params chat_params;

    server_state_callback_t callback_state = [](server_state, json) -> void {};

    server_context_impl() {
        mtmd_helper_log_set(common_log_default_callback, nullptr);
    }

    ~server_context_impl() {
        if (!sleeping) {
            // destroy() is already called when entering sleeping state
            // we don't call it again here to avoid double free
            destroy();
        }
    }

    server_metrics get_metrics() const {
        return metrics;
    }

    void reset_metrics_bucket() {
        metrics.reset_bucket();
    }

private:
    // note: accessing these fields outside of this class is not thread-safe
    // use server_context methods instead

    common_params params_base;

    // note: keep these alive - they determine the lifetime of the model, context, etc.
    common_init_result_ptr llama_init;

    llama_context * ctx_tgt = nullptr;

    // MAD-LAB DS4-Flash pipeline-streams: stream B's context (nullptr unless
    // params_base.n_pipeline_streams >= 2). Built directly off model_tgt via
    // llama_init_from_model() (NOT common_init_from_params(), which would
    // reload the model) so it shares model_tgt's already-loaded weights but
    // gets its own KV cache and -- because llama_context_params::ctx_other
    // is left null, see src/llama-context.cpp:622-660 -- its own expert
    // connection (remote-worker layout: a second --expert-dispatch connection;
    // in-process layout: no connection, see the local provider). Design (b),
    // see update_slots() PIPELINE-STREAMS comment. Owned here; freed in
    // destroy() with llama_free().
    llama_context * ctx_tgt2 = nullptr;

    server_batch batch;

    // MAD-LAB DS4-Flash pipeline-streams (stage 2): stream B's own batch,
    // init()-sized identically to `batch` (see the stream_b population
    // block in init()). Never touched by the main thread while the
    // stream-B thread is running this tick's decode.
    server_batch batch_b;

    llama_model   * model_dft = nullptr;
    llama_context * ctx_dft   = nullptr;

    // MAD-LAB DS4-Flash pipeline-streams: stream B's own draft/MTP context,
    // bound to ctx_tgt2 (never ctx_tgt) -- see the spec2 construction block
    // in init(), a straight mirror of the model_dft/ctx_dft block below but
    // targeting ctx_tgt2. For MTP/DSpark-self speculative (the dflash
    // config) this taps model_tgt's already-loaded weights, same as
    // model_dft/ctx_dft; for an external --model-draft it loads a second
    // copy of the draft model (documented, not silently duplicated).
    llama_model   * model_dft2 = nullptr;
    llama_context * ctx_dft2   = nullptr;

    common_speculative_init_result_ptr spec_init;

    common_context_seq_rm_type ctx_tgt_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;
    common_context_seq_rm_type ctx_dft_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    common_speculative_ptr spec;

    // MAD-LAB DS4-Flash pipeline-streams: stream B's own common_speculative
    // instance (item 2 of the pipeline-streams task -- today spec/spec_init
    // above is ONE shared instance for all slots, a known compromise; a
    // second stream gets its own draft state instead of sharing stream A's).
    // Built the same way spec_init/spec are built below, against ctx_tgt2.
    // nullptr unless params_base.n_pipeline_streams >= 2 AND speculative
    // decoding is configured.
    common_speculative_init_result_ptr spec_init2;
    common_speculative_ptr spec2;

    std::unique_ptr<pipe_dense_segment_client::client> segment_client;
    uint64_t segment_session_id = 1;
    uint64_t segment_cache_epoch = 1;
    uint64_t segment_next_seq_id = 1;

    bool add_bos_token = true;

    int32_t n_ctx; // total context for all clients / slots

    // set to llama_model_n_swa(model)
    // if swa_full is enabled, this is set to 0 to simulate a non-SWA model
    int32_t n_swa;

    // n_swa for server_prompt::get_reuse(): 0 with a recurrent state, which holds one position only
    int32_t n_swa_reuse;

    // slots / clients
    std::vector<server_slot> slots;

    struct fp_job {
        llama_seq_id seq;
        uint32_t     lblock;
        uint64_t     epoch;
        std::string  text;
    };

    struct fp_result {
        llama_seq_id     seq;
        uint32_t         lblock;
        uint64_t         epoch;
        std::vector<float> emb;
    };

    std::thread                fp_worker_;
    std::mutex                 fp_job_mtx_;
    std::condition_variable    fp_job_cv_;
    std::deque<fp_job>         fp_jobs_;
    std::mutex                 fp_res_mtx_;
    std::deque<fp_result>      fp_results_;
    std::atomic<bool>          fp_worker_stop_{false};
    mt::llama_memory_tiered *  fp_embedder_ = nullptr;

    int trace = 0;        // env: LLAMA_TRACE
    int spec_phase = 0;   // WP_SPEC_PHASE: per-block phase timing for speculative decode
    int slots_debug = 0;  // env: LLAMA_SERVER_SLOTS_DEBUG
    int slots_n_diff = 0; // env: LLAMA_SERVER_SLOTS_N_DIFF

    // DSPARK_DEV_PATH=1 (item 4): the responses built in post_decode() (accept, process_token) are queued after the NEXT
    // verify decode is enqueued, not before the next draft. Only the hand-off to queue_results moves: each response is
    // built from the slot when it is produced. Single stream only (the list is not shared with the stream B thread).
    bool                                defer_sends_enabled = false; // set in init
    bool                                defer_sends_window  = false; // true only around post_decode()
    std::vector<server_task_result_ptr> deferred_sends;

    void send_result(server_task_result_ptr && res) {
        if (defer_sends_window) {
            deferred_sends.push_back(std::move(res));
        } else {
            queue_results.send(std::move(res));
        }
    }

    void flush_deferred_sends() {
        if (!defer_sends_enabled || deferred_sends.empty()) {
            return;
        }
        for (auto & res : deferred_sends) {
            queue_results.send(std::move(res));
        }
        deferred_sends.clear();
    }

    // MAD-LAB DS4-Flash pipeline-streams (stage 1): stream A's bundle --
    // replaces the standalone n_empty_consecutive member and the
    // function-local `static uint64_t paged_admit_rotor` that used to live
    // inside pre_decode(). Populated once slots/spec/batch exist, at the
    // end of init() (see the "pipeline-streams: build stream A's
    // server_stream" block). pre_decode()/decode()/post_decode() are called
    // with this unconditionally today (n_pipeline_streams==1 and >=2 alike)
    // -- there is exactly one server_stream in play until stage 2 adds a
    // second, so this is a pure representation change, not a behavior one.
    server_stream stream_a;

    // MAD-LAB DS4-Flash pipeline-streams (stage 2): stream B's bundle,
    // populated in init() only when n_pipeline_streams >= 2 (wired to
    // ctx_tgt2/ctx_dft2/model_dft2/spec2/batch_b and the second half of
    // `slots`). Left default-constructed (all null/empty) otherwise --
    // never read in that case because stream_b_thread_ is never spawned and
    // the tick logic below skips it.
    server_stream stream_b;

    // MAD-LAB DS4-Flash pipeline-streams (stage 2): persistent thread for
    // stream B, spawned once in init() when n_pipeline_streams >= 2 (never
    // otherwise -- the n_pipeline_streams==1 path never touches any of
    // this). Parked on stream_b_cv_ between ticks; woken by
    // run_stream_b_tick_if_any() setting stream_b_has_work_ and notifying;
    // signals completion by clearing stream_b_has_work_ and notifying
    // stream_b_done_cv_, which update_slots() waits on before returning.
    // See run_stream_tick()/update_slots() for the per-tick protocol and
    // the PIPELINE-STREAMS comment there for why this is a per-tick join
    // (not fully independent cross-tick ticking) as a first cut.
    std::thread             stream_b_thread_;
    std::mutex               stream_b_mtx_;
    std::condition_variable  stream_b_cv_;       // main thread -> stream-B thread: "you have work"
    std::condition_variable  stream_b_done_cv_;   // stream-B thread -> main thread: "done"
    bool                     stream_b_has_work_ = false;
    bool                     stream_b_done_ = true; // starts "done" (idle)
    std::atomic<bool>        stream_b_thread_stop_{false};

    // pipeline-streams per-tick telemetry (see update_slots(); LLAMA_PIPELINE_STREAMS_LOG_EVERY, default 64)
    std::atomic<int64_t>     ps_b_t0_{0}, ps_b_t1_{0};
    int64_t ps_ticks = 0, ps_sum_na = 0, ps_sum_nb = 0, ps_sum_ta = 0, ps_sum_tb = 0, ps_both = 0, ps_overlap = 0;

    // MAD-LAB DS4-Flash pipeline-streams (stage 2) metrics decision: a
    // narrow lock around the handful of server_metrics calls inside
    // decode()/post_decode() (on_decoded/on_prompt_eval/on_prediction),
    // rather than deferring all metrics collection to after the join.
    // Chosen over "main-thread-after-join" because those calls are already
    // interleaved token-by-token with per-slot sampling logic throughout
    // post_decode() -- buffering and merging counts after the fact would
    // mean threading a second, parallel bookkeeping structure through the
    // same body this stage just finished de-duplicating via `stream`.
    // server_metrics's own counters are plain (non-atomic) members, so
    // without this lock two threads calling on_decoded/on_prompt_eval/
    // on_prediction concurrently would race on ++/max updates -- narrow
    // enough (increment-sized critical sections) not to meaningfully
    // serialize the two streams' actual decode work, which is what this
    // whole design is for.
    std::recursive_mutex metrics_mtx_; // recursive: metrics_post_decode() -> metrics_queue/flush_prompt()

    std::unique_ptr<server_prompt_cache> prompt_cache;

    server_metrics metrics;

    // queued prompt stats - llama_decode() is async, so the timing is only valid after a sync
    // note: kept out of server_metrics, which is copied as-is into the task result
    int64_t  t_decode_start  = 0; // start of the last submitted decode
    int64_t  t_prompt_start  = 0; // start of the oldest queued prompt decode
    uint64_t n_prompt_queued = 0;

    json json_ui_settings = json::object();

    server_slot_sched slot_sched;

    std::string model_name; // name of the loaded model, to be used by API
    std::set<std::string> model_aliases; // additional names for the model
    std::set<std::string> model_tags;    // informational tags

    bool sleeping = false;

    int64_t t_last_load_progress_ms = 0;

    void start_fp_worker(mt::llama_memory_tiered * mt_tier) {
        if (fp_worker_.joinable()) {
            return;
        }

        fp_embedder_ = mt_tier;
        fp_worker_stop_.store(false);
        fp_worker_ = std::thread([this] {
            for (;;) {
                std::vector<fp_job> batch;
                {
                    std::unique_lock<std::mutex> lock(fp_job_mtx_);
                    fp_job_cv_.wait(lock, [this] {
                        return fp_worker_stop_.load() || !fp_jobs_.empty();
                    });
                    if (fp_worker_stop_.load() && fp_jobs_.empty()) {
                        return;
                    }
                    while (!fp_jobs_.empty() && batch.size() < 16) {
                        batch.push_back(std::move(fp_jobs_.front()));
                        fp_jobs_.pop_front();
                    }
                }

                std::vector<std::string> texts;
                texts.reserve(batch.size());
                for (const fp_job & job : batch) {
                    texts.push_back(job.text);
                }

                const auto embeddings = fp_embedder_->embed_text_batch(texts);
                {
                    std::lock_guard<std::mutex> lock(fp_res_mtx_);
                    for (size_t i = 0; i < batch.size(); ++i) {
                        if (i >= embeddings.size() || embeddings[i].empty()) {
                            continue;
                        }
                        fp_results_.push_back({
                            batch[i].seq,
                            batch[i].lblock,
                            batch[i].epoch,
                            embeddings[i],
                        });
                    }
                }
            }
        });
    }

    void stop_fp_worker() {
        fp_worker_stop_.store(true);
        fp_job_cv_.notify_all();
        if (fp_worker_.joinable()) {
            fp_worker_.join();
        }

        fp_embedder_ = nullptr;
        {
            std::lock_guard<std::mutex> lock(fp_job_mtx_);
            fp_jobs_.clear();
        }
        {
            std::lock_guard<std::mutex> lock(fp_res_mtx_);
            fp_results_.clear();
        }
    }

    // MAD-LAB DS4-Flash pipeline-streams (stage 2): takes the stream's own
    // ctx_tgt now (was the impl member, i.e. always stream A's). Note the
    // fp_worker_/start_fp_worker() background embedder below this point is
    // NOT per-stream -- it is one shared worker/queue for the whole
    // server, and start_fp_worker() is a no-op once any mt_tier has
    // claimed it (first caller wins, see its "if (fp_worker_.joinable())
    // return;" guard). If --kv-tier-semantic-index is ever combined with
    // --pipeline-streams >= 2, whichever stream's mt_tier calls this first
    // gets fingerprinting; the other stream's fingerprint jobs are silently
    // never embedded. Not a crash and not decode-result corruption --
    // fingerprinting is already documented as best-effort/droppable
    // elsewhere in this function -- but it is a real, un-fixed limitation
    // of this stage, flagged rather than silently accepted.
    void drain_paged_fingerprints(llama_context * ctx_tgt) {
        if (!params_base.kv_tier_paged_blocks) {
            return;
        }

        auto * paged_cache = mt_get_paged_cache(llama_get_memory(ctx_tgt));
        if (!paged_cache) {
            return;
        }

        // Always drain the eviction queue on the inference thread, even when the
        // semantic index is off, so pending_fp_evicted_ cannot grow without bound
        // on a tiered-but-nosem run that evicts (the evict_block_to_warm hook
        // records unconditionally).
        auto evicted = paged_cache->take_pending_fp_evicted();

        if (params_base.kv_semantic_index.empty()) {
            return;  // semantic off: nothing to fingerprint, queue already cleared
        }

        auto * mt_tier = dynamic_cast<mt::llama_memory_tiered *>(llama_get_memory(ctx_tgt));
        if (!mt_tier) {
            return;
        }

        start_fp_worker(mt_tier);

        if (!evicted.empty()) {
            // Backpressure: eviction can outrun the ~285 ms CPU embed. If the
            // worker is already far behind, drop new jobs rather than grow the
            // queue (and the detokenize cost) unboundedly. Fingerprinting is
            // best-effort — a dropped block simply isn't semantically restorable
            // until it is re-evicted with the worker caught up.
            constexpr size_t kMaxPendingJobs = 512;
            size_t backlog;
            {
                std::lock_guard<std::mutex> lock(fp_job_mtx_);
                backlog = fp_jobs_.size();
            }
            if (backlog < kMaxPendingJobs) {
                const uint32_t bsize = (uint32_t) std::max(1, params_base.kv_tier_paged_block_size);
                std::vector<fp_job> jobs;
                jobs.reserve(evicted.size());
                for (const auto & [seq, lblock] : evicted) {
                    server_slot * slot = get_slot_by_id(seq);
                    if (!slot) {
                        continue;
                    }

                    const auto & toks = slot->prompt.tokens.get_text_tokens();
                    const int p0 = (int) lblock * (int) bsize;
                    const int p1 = p0 + (int) bsize;
                    if (p1 > (int) toks.size()) {
                        continue;
                    }

                    llama_tokens chunk(toks.begin() + p0, toks.begin() + p1);
                    jobs.push_back({
                        seq,
                        lblock,
                        slot->fp_epoch,
                        common_detokenize(ctx_tgt, chunk, /*special=*/ false),
                    });
                }

                if (!jobs.empty()) {
                    std::lock_guard<std::mutex> lock(fp_job_mtx_);
                    for (fp_job & job : jobs) {
                        fp_jobs_.push_back(std::move(job));
                    }
                    fp_job_cv_.notify_one();
                }
            }
        }

        std::deque<fp_result> done;
        {
            std::lock_guard<std::mutex> lock(fp_res_mtx_);
            done.swap(fp_results_);
        }
        for (fp_result & result : done) {
            server_slot * slot = get_slot_by_id(result.seq);
            if (!slot || slot->fp_epoch != result.epoch) {
                continue;
            }
            paged_cache->record_paged_block_fingerprint(
                result.seq, result.lblock, std::move(result.emb), mt::SemanticIndex::Tier::Warm);
        }
    }

    // MAD-LAB DS4-Flash pipeline-streams (stage 2): stop stream_b_thread_
    // before anything it might touch (ctx_tgt2, stream_b.*) gets freed.
    // Safe to call even if the thread was never spawned (join is only
    // attempted if joinable).
    void stop_stream_b_thread() {
        stream_b_thread_stop_.store(true);
        {
            std::lock_guard<std::mutex> lock(stream_b_mtx_);
            stream_b_cv_.notify_all();
        }
        if (stream_b_thread_.joinable()) {
            stream_b_thread_.join();
        }
    }

    void destroy() {
        stop_stream_b_thread();
        stop_fp_worker();

        spec.reset();
        spec_init.reset();
        spec2.reset();
        spec_init2.reset();
        segment_client.reset();

        ctx_dft   = nullptr;
        model_dft = nullptr;
        ctx_dft2   = nullptr; // MAD-LAB: owned by spec_init2, just reset above
        model_dft2 = nullptr;
        // MAD-LAB: stream_a/stream_b hold copies of these pointers; clear
        // them too so nothing downstream can read a freed context between
        // destroy() and the next init() (relevant on the sleep/wake path).
        stream_a = server_stream{};
        stream_b = server_stream{};

        // ctx_tgt2 is NOT owned by llama_init (unlike ctx_tgt) -- it was
        // built directly via llama_init_from_model(), so it must be freed
        // explicitly, and before llama_init.reset() destroys model_tgt.
        if (ctx_tgt2 != nullptr) {
            llama_free(ctx_tgt2);
            ctx_tgt2 = nullptr;
        }

        llama_init.reset();

        ctx_tgt = nullptr;
        model_tgt = nullptr;

        mtmd_free(mctx);
        mctx = nullptr;
    }

    void handle_sleeping_state(bool new_state) {
        GGML_ASSERT(sleeping != new_state);
        if (new_state) {
            if (callback_state) {
                callback_state(SERVER_STATE_SLEEPING, {});
                // note: for sleeping == false, event is emitted by load_model()
            }
            SRV_INF("%s", "server is entering sleeping state\n");
            destroy();
        } else {
            SRV_INF("%s", "server is exiting sleeping state\n");
            if (!load_model(params_base)) {
                GGML_ABORT("failed to reload model after sleeping");
            }
        }
        sleeping = new_state;
    }

    struct load_progress_data {
        server_context_impl * ctx;
        std::string stage;
        std::vector<std::string> stages;
        int64_t t_last_load_progress_ms = 0;
        load_progress_data(server_context_impl * ctx, const std::string & stage) : ctx(ctx), stage(stage) {}
    };
    static bool load_progress_callback(float progress, void * user_data) {
        auto * d = static_cast<load_progress_data *>(user_data);
        GGML_ASSERT(d);
        // always emit the first and final sample; throttle the rest to one per 200ms
        {
            auto & t_last = d->t_last_load_progress_ms;
            const int64_t t_now = ggml_time_ms();
            const bool first = t_last == 0;
            const bool done  = progress >= 1.0f;
            const bool throttled = !first && !done && (t_now - t_last) < 200;
            if (throttled) {
                return true;
            }
            t_last = t_now;
        }
        if (d->ctx->callback_state) {
            d->ctx->callback_state(SERVER_STATE_LOADING, {
                {"stages", d->stages},
                {"current", d->stage},
                {"value", progress},
            });
        }
        return true;
    }

    // load the model and initialize llama_context
    // this may also be called to resume from sleeping state
    bool load_model(common_params & params) {
        load_progress_data load_progress_text  (this, "text_model");
        load_progress_data load_progress_mmproj(this, "mmproj_model");
        load_progress_data load_progress_spec  (this, "spec_model");

        const bool is_resume = sleeping;

        // MAD-134: validate tier-related config BEFORE model load so
        // operators get fast clear failure instead of late crashes.
        if (!params.kv_semantic_index.empty()) {
            struct stat st;
            if (::stat(params.kv_semantic_index.c_str(), &st) != 0) {
                SRV_ERR("--kv-tier-semantic-index '%s' does not exist or is not "
                        "readable. Either provide a valid bge-small / nomic-embed gguf "
                        "file, or omit the flag to disable semantic prefetch.\n",
                        params.kv_semantic_index.c_str());
                return false;
            }
        }
        if (params.kv_tiered_enabled && params.kv_tier_cold_pct > 0.0f &&
            !params.kv_tier_ssd_path.empty()) {
            // Try to mkdir + create a test file to confirm writability.
            const std::string test_dir = params.kv_tier_ssd_path;
            (void) ::mkdir(test_dir.c_str(), 0700);  // ok if exists
            const std::string test_path = test_dir + "/.write_test_" +
                                          std::to_string(::getpid());
            int fd = ::open(test_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
            if (fd < 0) {
                SRV_ERR("--kv-tier-ssd-path '%s' is not writable (errno %d: %s). "
                        "Pick a different path or fix permissions.\n",
                        test_dir.c_str(), errno, strerror(errno));
                return false;
            }
            ::close(fd);
            ::unlink(test_path.c_str());
        }

        params_base = params;

        // MAD-LAB DS4-Flash pipeline-streams: run-gate. --pipeline-streams N>=2 only takes effect
        // when LLAMA_PIPELINE_STREAMS_RUN=1. Otherwise it is forced back to 1 HERE, before ctx
        // splitting / ctx_tgt2 / spec2 / batch_b / stream_b_thread_ are constructed, so stream B
        // costs no RAM/VRAM and the run is byte-identical to the single-stream path.
        if (params_base.n_pipeline_streams >= 2) {
            const char * v = getenv("LLAMA_PIPELINE_STREAMS_RUN");
            if (!(v && v[0] == '1')) {
                SRV_WRN("pipeline-streams: --pipeline-streams %d requested but LLAMA_PIPELINE_STREAMS_RUN != 1; "
                        "running single-stream (stream B is NOT constructed)\n", params_base.n_pipeline_streams);
                params_base.n_pipeline_streams = 1;
            }
        }

        // MAD-LAB DS4-Flash pipeline-streams: split --ctx-size evenly across
        // streams up front, before ctx_tgt (stream A) is built below, so
        // both/all streams are sized symmetrically and stream A's
        // construction goes through the exact same common_init_from_params()
        // path it always has (no separate code path for stream A). At
        // n_pipeline_streams==1 this is a no-op division by 1 -- byte-
        // identical to today per the campaign's exactness rule.
        //
        // Chosen sizing: params.n_ctx (the existing --ctx-size /
        // LLAMA_ARG_CTX_SIZE knob) / n_pipeline_streams, floor-divided, with
        // n_ctx==0 (== "use the model's trained context") left untouched --
        // splitting an auto-sized ctx here would require knowing the
        // model's default ctx before common_init_from_params() computes it,
        // which is not available yet. No new --ctx-size-per-stream flag was
        // added; if a use case needs asymmetric per-stream sizing later,
        // that is the natural extension point.
        if (params_base.n_pipeline_streams >= 2) {
            if (!params_base.segment_manifest.empty()) {
                SRV_ERR("%s", "--pipeline-streams >= 2 is not supported together with "
                               "--segment-manifest (dense segment client is not yet "
                               "duplicated per stream; unset one of the two)\n");
                return false;
            }
            if (params_base.n_ctx > 0) {
                const int32_t split = params_base.n_ctx / params_base.n_pipeline_streams;
                SRV_INF("pipeline-streams: splitting --ctx-size %d across %d streams -> %d per stream\n",
                        params_base.n_ctx, params_base.n_pipeline_streams, split);
                params_base.n_ctx = split;
            } else {
                SRV_WRN("%s", "pipeline-streams: --ctx-size is 0 (model default); "
                               "each stream will independently get the model's full "
                               "trained context instead of an even split -- pass an "
                               "explicit --ctx-size to size streams predictably\n");
            }
        }

        const int32_t spec_const_width = server_spec_const_width();
        if (server_ds4_const_shape_enabled() && spec_const_width > 0 &&
                params_base.speculative.draft.n_max > spec_const_width) {
            SRV_WRN("ds4: WP_DS4_CONST_SHAPE=1 clamps spec-draft-n-max from %d to %d\n",
                    params_base.speculative.draft.n_max, spec_const_width);
            params_base.speculative.draft.n_max = spec_const_width;
        }
        if (!params_base.segment_manifest.empty() && params_base.n_cache_reuse > 0) {
            SRV_WRN("%s", "dense segments do not support shifted prompt reuse; disabling --cache-reuse\n");
            params_base.n_cache_reuse = 0;
        }
        if (params_base.kv_tiered_enabled && params_base.kv_tier_hot_pct > 0.0f && params_base.kv_tier_hot_pct < 100.0f) {
            // Save the original n_ctx so the cache layer can size pools
            // based on the full ctx budget, not just the hot slice.
            params_base.kv_tier_total_ctx = params_base.n_ctx;

            if (params_base.kv_tier_paged_blocks) {
                // MAD-120: with paged-blocks the cache itself handles the
                // hot↔warm tiering — model sees full n_ctx, paged cache
                // evicts/restores blocks transparently. NO pre-shrink.
                SRV_INF("tiered KV (paged): total ctx=%d (model sees full); cache hot=%.0f%% warm=%.0f%% cold=%.0f%% — paged cache handles tier movement\n",
                        params_base.kv_tier_total_ctx,
                        params_base.kv_tier_hot_pct,
                        params_base.kv_tier_warm_pct,
                        params_base.kv_tier_cold_pct);
            } else {
                // Legacy non-paged tiered cache: model sees only hot-tier
                // worth of ctx; cache stores the rest transparently via
                // migrate_tokens. Pre-shrink keeps the model in-bounds.
                params_base.n_ctx = std::max(512, (int)(params_base.n_ctx * params_base.kv_tier_hot_pct / 100.0f));
                SRV_INF("tiered KV: total ctx=%d, hot ctx=%d (%.0f%%)\n",
                        params_base.kv_tier_total_ctx,
                        params_base.n_ctx,
                        params_base.kv_tier_hot_pct);
            }
        }
        const auto output_limits = server_output_limits(params_base);
        params_base.n_outputs_max = output_limits.total;
        params_base.n_outputs_max_per_seq = output_limits.per_seq;

        const bool has_mmproj = !params.mmproj.path.empty();
        const bool has_draft = params.speculative.has_dft();
        const bool spec_mtp = std::find(params_base.speculative.types.begin(),
                                        params_base.speculative.types.end(),
                                        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end();
        // MAD-LAB: include in-model DSpark in the server speculative gate.
        const bool spec_dspark = std::find(params_base.speculative.types.begin(),
                                           params_base.speculative.types.end(),
                                           COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) != params_base.speculative.types.end();
        const bool spec_dspark_self = spec_dspark && !has_draft;
        const bool has_spec = has_draft || spec_mtp || spec_dspark_self;
        // MAD-LAB: end

        if (callback_state) {
            std::vector<std::string> stages = {"text_model"};
            if (has_spec) {
                stages.push_back("spec_model");
            }
            if (has_mmproj) {
                stages.push_back("mmproj_model");
            }
            load_progress_text.stages   = stages;
            load_progress_mmproj.stages = stages;
            load_progress_spec.stages   = stages;

            // trigger 0% progress
            load_progress_callback(0.0f, &load_progress_text);
        }


        SRV_INF("loading model '%s'\n", params.model.get_name().c_str());
        SRV_TRC("local path '%s'\n", params.model.path.c_str());

        std::string & mmproj_path = params_base.mmproj.path;
        mtmd_context_params mparams = mtmd_context_params_default();
        if (has_mmproj) {
            mparams.use_gpu          = params_base.mmproj_use_gpu;
            mparams.device           = params_base.mmproj_device;
            mparams.print_timings    = false;
            mparams.n_threads        = params_base.cpuparams.n_threads;
            mparams.flash_attn_type  = params_base.flash_attn_type;
            mparams.warmup           = params_base.warmup;
            mparams.image_min_tokens = params_base.image_min_tokens;
            mparams.image_max_tokens = params_base.image_max_tokens;
            mparams.batch_max_tokens = params_base.mtmd_batch_max_tokens;
            mparams.media_marker     = get_media_marker();
            // progress callback
            mparams.progress_callback           = load_progress_callback;
            mparams.progress_callback_user_data = &load_progress_mmproj;
        }

        // get the memory usage of mmproj, also used to check image_max_tokens against n_ubatch
        mtmd_memory_usage mmproj_usage = {{}, -1, false};
        int64_t mmproj_usage_t_us = 0;
        if (has_mmproj) {
            int64_t t_start = ggml_time_us();
            mmproj_usage = mtmd_get_memory_usage(mmproj_path.c_str(), mparams);
            mmproj_usage_t_us = ggml_time_us() - t_start;
        }

        // optionally fit mmproj memory usage
        // on resume params_base already holds the margin from the first load
        if (has_mmproj && params_base.fit_params && !is_resume) {
            const auto & mmproj_mem = mmproj_usage.backend_mem_usage;
            const int64_t t_elapsed = mmproj_usage_t_us;
            if (!mmproj_mem.empty()) {
                size_t total = 0;
                for (auto & [dev, size] : mmproj_mem) {
                    total += size;
                }
                SRV_TRC("[mtmd] estimated worst-case memory usage of mmproj is %.2f MiB (took %.2f ms)\n", total / (1024.0 * 1024.0), t_elapsed / 1000.0);
                GGML_ASSERT(!params_base.fit_params_target.empty());
                for (auto & [dev, size] : mmproj_mem) {
                    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                        if (ggml_backend_dev_get(i) == dev) {
                            if (i < params_base.fit_params_target.size()) {
                                SRV_DBG("[mtmd] adding %.2f MiB to fit_params_target for device %s\n", size / (1024.0 * 1024.0), ggml_backend_dev_name(dev));
                                params_base.fit_params_target[i] += size;
                            }
                            break;
                        }
                    }
                }
            } else {
                SRV_ERR("%s", "[mtmd] failed to get memory usage of mmproj\n");
            }
        }

        // note: the draft / MTP context is fitted together with the target model, see common_fit_extra_model

        // attach a progress callback
        {
            params_base.load_progress_callback = load_progress_callback;
            params_base.load_progress_callback_user_data = &load_progress_text;
        }

        llama_init = common_init_from_params(params_base);

        model_tgt = llama_init->model();
        ctx_tgt   = llama_init->context();

        if (model_tgt == nullptr) {
            SRV_ERR("failed to load model, '%s'\n", params_base.model.path.c_str());
            return false;
        }

        if (ctx_tgt == nullptr) {
            SRV_ERR("failed to create_context with model '%s'\n", params_base.model.path.c_str());
            return false;
        }

        // MAD-LAB DS4-Flash pipeline-streams: build stream B's context.
        // Deliberately NOT common_init_from_params() again -- that reloads
        // the model from disk into a second set of weights. Instead go
        // straight to llama_init_from_model() with model_tgt (already
        // loaded) and a llama_context_params derived from the SAME
        // (already ctx-split, see above) params_base used for ctx_tgt.
        // Because llama_context_params::ctx_other is left at its default
        // (null) here, the llama_context constructor takes the "not
        // borrowed" branch at src/llama-context.cpp:642-660 and opens its
        // OWN expert connection (remote-worker layout: a second dispatch
        // connection; in-process layout: no connection) -- this is design
        // (b) (two independent dispatchers) from the pipeline-streams task;
        // no change to src/llama-context.cpp was needed. Contrast with the
        // existing MTP/draft context further below, which sets
        // params_base.speculative.draft.ctx_tgt = ctx_tgt (see
        // common_speculative_init_from_params(), which threads that through
        // to llama_context_params::ctx_other) to deliberately borrow
        // (design (a)) -- appropriate there because the draft context's
        // expert traffic is meant to ride the SAME worker connection as the
        // target's (remote-worker layout), not a design to copy for pipeline-streams.
        if (params_base.n_pipeline_streams >= 2) {
            pipeline_streams_mem_log("before stream B construction");
            llama_context_params cparams2 = common_context_params_to_llama(params_base);
            {
                // LLAMA_PIPELINE_STREAM_B_BATCH: cap stream B's batch shape. llama_context clamps n_ubatch to n_batch
                // (src/llama-context.cpp, cparams.n_ubatch = min(n_batch, ...)), so setting both to min(value, original) is enough.
                const uint32_t b_cap   = (uint32_t) pipeline_stream_b_batch();
                const uint32_t nb_orig = cparams2.n_batch;
                const uint32_t nu_orig = cparams2.n_ubatch == 0 ? nb_orig : cparams2.n_ubatch;
                cparams2.n_batch  = std::min(b_cap, nb_orig);
                cparams2.n_ubatch = std::min(b_cap, nu_orig);
                SRV_INF("pipeline-streams: stream B n_batch=%u n_ubatch=%u (orig n_batch=%u n_ubatch=%u, LLAMA_PIPELINE_STREAM_B_BATCH=%u)\n",
                        cparams2.n_batch, cparams2.n_ubatch, nb_orig, nu_orig, b_cap);
            }
            ctx_tgt2 = llama_init_from_model(model_tgt, cparams2);
            if (ctx_tgt2 == nullptr) {
                // the failure can come from either expert layout: a remote worker refusing a second
                // connection (--expert-dispatch) or the in-process local provider (no connection)
                SRV_ERR("%s", "pipeline-streams: failed to create stream B context "
                               "(remote layout: the worker may refuse a second expert-dispatch "
                               "connection, check WP_WORKER_MULTI_CONN on the worker side; "
                               "in-process layout: check the local expert provider)\n");
                return false;
            }
            SRV_INF("pipeline-streams: stream B context constructed with its own "
                    "expert-dispatch connection (n_ctx=%d)\n", llama_n_ctx(ctx_tgt2));
            pipeline_streams_mem_log("after ctx_tgt2");
            SRV_INF("%s", "pipeline-streams: dual-stream serving enabled (LLAMA_PIPELINE_STREAMS_RUN=1): "
                          "slots [n_a, n_parallel) decode on stream B's context/thread\n");
        }

        vocab = llama_model_get_vocab(model_tgt);

        try {
            decision.init(model_tgt);
        } catch (const std::exception & e) {
            SRV_ERR("failed to init decision model: %s\n", e.what());
            return false;
        }

        n_ctx = llama_n_ctx(ctx_tgt);

        add_bos_token = llama_vocab_get_add_bos(vocab);

        if (!params_base.segment_manifest.empty()) {
            const auto manifest = pipe_dense_segment::load_manifest(params_base.segment_manifest);
            const auto & head = manifest.segments.front();
            if (head.layer_first != params_base.pipeline_layer_first ||
                head.layer_last != params_base.pipeline_layer_last ||
                llama_model_n_layer(model_tgt) != manifest.n_layer ||
                llama_model_n_embd(model_tgt) != manifest.n_embd) {
                SRV_ERR("%s", "dense segment manifest does not match the local head stage\n");
                return false;
            }
            // NEXTN SIDEBAND NEED. Only draft-mtp reads the target's nextn -- see the
            // consume site further down, which gates on
            // common_speculative_need_embd_nextn(), a predicate only
            // common_speculative_impl_draft_mtp answers true. Declaring it here lets the
            // tail skip serializing an n_embd f32 run per token on every other arm,
            // including the production draft-dspark default.
            //
            // spec_mtp is the right source rather than the built `spec`: the client
            // performs its HELLO in this constructor, well before the speculative stack
            // exists, and the spec TYPE is known from params from the start.
            //
            // WP_SEGMENT_PROJ_CHECK also reads terminal.nextn (it projects the tail's
            // hidden state on the head and diffs against the tail's own logits), so it
            // has to keep the sideband alive even without draft-mtp -- otherwise the
            // diagnostic would quietly measure nothing.
            const bool segment_proj_check = [] {
                const char * v = std::getenv("WP_SEGMENT_PROJ_CHECK");
                return v != nullptr && v[0] == '1';
            }();
            segment_client = std::make_unique<pipe_dense_segment_client::client>(
                manifest, (uint32_t) llama_vocab_n_tokens(vocab), spec_mtp || segment_proj_check);
            if (segment_client->has_remote_segments()) {
                // Logits-on-head: under PIPE_SEGMENT_TERMINAL_HIDDEN the terminal
                // response is the post-output_norm hidden state (n_embd), and this
                // server finishes the LM head locally with llama_output_project().
                // Under the legacy LOGITS arm it is n_vocab and is memcpy'd
                // straight into the logits buffer as before.
                const bool terminal_hidden =
                    segment_client->terminal_kind() == PIPE_SEGMENT_TERMINAL_HIDDEN;
                const uint32_t expect_width = terminal_hidden
                    ? (uint32_t) llama_model_n_embd(model_tgt)
                    : (uint32_t) llama_vocab_n_tokens(vocab);
                if (segment_client->terminal_width() != expect_width) {
                    SRV_ERR("dense segment terminal width %u does not match the expected %u\n",
                            segment_client->terminal_width(), expect_width);
                    return false;
                }
                // Fail here, not on the first token: under logits-on-head the head
                // stage GGUF MUST carry output.weight, because nothing else in the
                // pipeline computes the projection any more.
                if (terminal_hidden && model_tgt->output == nullptr) {
                    SRV_ERR("%s", "logits-on-head requires output.weight in the head stage; "
                                  "rerun with WP_SEGMENT_TAIL_LOGITS=1 on head and tail\n");
                    return false;
                }
                SRV_INF("dense segment terminal payload = %s (%u f32/token)\n",
                        terminal_hidden ? "HIDDEN (logits-on-head)" : "LOGITS", expect_width);
                // Make the negotiated sideband visible at startup: this is the number
                // the bytes-on-wire measurement should be read against.
                SRV_INF("dense segment nextn sideband = %s (%u f32/token)\n",
                        segment_client->nextn_width() != 0 ? "NEEDED" : "not needed",
                        segment_client->nextn_width());
            }
            // INTERIOR TAPS. Arm the head's host buffers for every layer a remote
            // segment will forward, BEFORE the speculative stack is constructed at the
            // bottom of load_model: the draft's band check consults these to tell
            // "outside my band, impossible" from "outside my band, supplied by a peer".
            //
            // Arming is driven by the manifest rather than by the draft's
            // target_layers because the segment client performs its HELLO while
            // constructing, above, and the draft model is not loaded until later --
            // there is no point at which the draft's requirements are known early
            // enough to negotiate. The two are cross-checked in the draft instead, so a
            // manifest that under-declares fails loudly there.
            for (size_t i = 1; i < segment_client->manifest().segments.size(); ++i) {
                for (const uint32_t lid : segment_client->manifest().segments[i].tap_layers) {
                    llama_set_embeddings_layer_inp_external(ctx_tgt, lid, true);
                    SRV_INF("dense segment %u forwards interior tap for layer %u\n",
                            segment_client->manifest().segments[i].id, lid);
                }
            }

            segment_client->reset(segment_session_id, segment_cache_epoch);
            if (spec_mtp && segment_client->has_remote_segments()) {
                const uint32_t depth = segment_client->recurrent_snapshots();
                const uint32_t requested = (uint32_t) std::max(0, params_base.speculative.draft.n_max);
                if (depth == 0) {
                    SRV_ERR("%s", "dense segments report no recurrent snapshots for draft-mtp\n");
                    return false;
                }
                if (requested > depth) {
                    SRV_WRN("dense segments have %u recurrent snapshots; clamping --spec-draft-n from %u\n",
                            depth, requested);
                    params_base.speculative.draft.n_max = (int32_t) depth;
                }
            }
        }

        if (has_spec) {
            // spec_mtp doesn't use load a model internally, so we report 0.0 and 1.0 manually
            load_progress_callback(0.0f, &load_progress_spec);
            load_progress_spec.t_last_load_progress_ms = 0;  // reset so internal cbs aren't delayed

            {
                // target is placed now: pick the default drafter device by free VRAM measured post-load, store it
                common_resolve_drafter_devices(params_base);
                common_params params_dft = common_base_params_to_speculative(params_base);

                // progress callback
                params_dft.load_progress_callback           = load_progress_callback;
                params_dft.load_progress_callback_user_data = &load_progress_spec;

                // NOTE(fork): the 2026-07-31 upstream sync moved draft/MTP context
                // creation into common_speculative_init_from_params, so these two fork
                // behaviours now have to be expressed on params_dft rather than on a
                // hand-built cparams_mtp.

                // Optional per-MTP context-size cap via --spec-draft-n-ctx.
                // 0 = inherit target ctx (default). Capped at target ctx.
                if (params_base.speculative.draft.n_ctx > 0) {
                    const uint32_t tgt_n_ctx   = llama_n_ctx_seq(ctx_tgt);
                    const int32_t  draft_n_ctx = params_base.speculative.draft.n_ctx;
                    params_dft.n_ctx = (int32_t) (((uint32_t) draft_n_ctx < tgt_n_ctx)
                        ? (uint32_t) draft_n_ctx
                        : tgt_n_ctx);
                }

                // Disable hot/warm/cold TIERING on the draft context — it's a small
                // re-eval context with no working-set pressure, so the multi-tier
                // heuristics (sized off --kv-tiered pct splits) don't apply here.
                // Tier features stay on for ctx_tgt.
                //
                // MAD-LAB (draft-KV-paged, 2026-09-12): paged BLOCKS (single-tier,
                // no warm/cold) are a separate knob from tiering, and are exactly
                // what lets this draft context share the target's paged KV cache
                // class + GGML_OP_PAGED_ATTN_MT (AITER) attention path instead of
                // a plain llama_kv_cache. Route to it only when the operator asked
                // for a paged-only cache type via --spec-cache-type-k/-v (today
                // that's turbo4_fp8_bs256) — otherwise a plain draft cache type
                // (e.g. the default f16) has no reason to pay for the paged block
                // table, so keep the pre-existing forced-off behavior for it.
                // paged_blocks_explicit suppresses the MAD-134 auto-default either
                // way, so this is never re-enabled/disabled by the heuristic.
                const bool draft_wants_paged_kv =
                    params_dft.cache_type_k == GGML_TYPE_TURBO4_FP8_BS256 ||
                    params_dft.cache_type_v == GGML_TYPE_TURBO4_FP8_BS256;
                params_dft.kv_tiered_enabled             = false;
                params_dft.kv_tier_paged_blocks          = draft_wants_paged_kv;
                params_dft.kv_tier_paged_blocks_explicit = true;
                params_dft.kv_tier_total_ctx             = 0;

                spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
                model_dft = spec_init->model();
                ctx_dft   = spec_init->context();

                if (has_draft && model_dft == nullptr) {
                    SRV_ERR("failed to load draft model, '%s'\n", params_dft.model.path.c_str());
                    return false;
                }

                if (ctx_dft == nullptr) {
                    SRV_ERR("%s", "failed to create MTP context\n");
                    return false;
                }

                params_base.speculative.draft.ctx_tgt = ctx_tgt;
                params_base.speculative.draft.ctx_dft = ctx_dft;
            }

            load_progress_callback(1.0f, &load_progress_spec);

            // MAD-LAB DS4-Flash pipeline-streams (item 2): stream B's own
            // draft/MTP context, bound to ctx_tgt2. Straight mirror of the
            // block above, with every ctx_tgt below replaced by ctx_tgt2 and
            // every *_dft replaced by *_dft2, so stream B's draft state can
            // never touch stream A's target context or KV. Gated separately
            // from `has_spec` so a pipeline-streams==1 run (or a streams>=2
            // run with segment_manifest set, which already refused to start
            // above) takes exactly the code path it always has.
            if (params_base.n_pipeline_streams >= 2 && ctx_tgt2 != nullptr) {
                common_params params_dft2 = common_base_params_to_speculative(params_base);

                params_dft2.load_progress_callback           = load_progress_callback;
                params_dft2.load_progress_callback_user_data = &load_progress_spec;

                // LLAMA_PIPELINE_STREAM_B_BATCH: stream B's draft context gets the same batch cap as ctx_tgt2, so the
                // draft's embd inject batch (common/speculative.cpp, sized from llama_n_ubatch(ctx_dft) on the fused
                // path) follows the B context's n_ubatch instead of the global -ub.
                {
                    const int32_t b_cap   = pipeline_stream_b_batch();
                    const int32_t nb_orig = params_dft2.n_batch;
                    const int32_t nu_orig = params_dft2.n_ubatch == 0 ? nb_orig : params_dft2.n_ubatch;
                    params_dft2.n_batch  = std::min(b_cap, nb_orig);
                    params_dft2.n_ubatch = std::min(b_cap, nu_orig);
                }

                if (params_base.speculative.draft.n_ctx > 0) {
                    const uint32_t tgt_n_ctx   = llama_n_ctx_seq(ctx_tgt2);
                    const int32_t  draft_n_ctx = params_base.speculative.draft.n_ctx;
                    params_dft2.n_ctx = (int32_t) (((uint32_t) draft_n_ctx < tgt_n_ctx)
                        ? (uint32_t) draft_n_ctx
                        : tgt_n_ctx);
                }

                // See the stream-A block above (draft_wants_paged_kv) for the
                // reasoning — same mirror as everywhere else in this block.
                const bool draft_wants_paged_kv2 =
                    params_dft2.cache_type_k == GGML_TYPE_TURBO4_FP8_BS256 ||
                    params_dft2.cache_type_v == GGML_TYPE_TURBO4_FP8_BS256;
                params_dft2.kv_tiered_enabled             = false;
                params_dft2.kv_tier_paged_blocks          = draft_wants_paged_kv2;
                params_dft2.kv_tier_paged_blocks_explicit = true;
                params_dft2.kv_tier_total_ctx             = 0;

                spec_init2 = common_speculative_init_from_params(params_dft2, model_tgt, ctx_tgt2);
                model_dft2 = spec_init2->model();
                ctx_dft2   = spec_init2->context();

                if (has_draft && model_dft2 == nullptr) {
                    SRV_ERR("%s", "pipeline-streams: failed to load stream B's draft model\n");
                    return false;
                }

                if (ctx_dft2 == nullptr) {
                    SRV_ERR("%s", "pipeline-streams: failed to create stream B's MTP/draft context\n");
                    return false;
                }

                if (has_draft) {
                    SRV_WRN("%s", "pipeline-streams: stream B loaded its OWN copy of "
                                  "the external draft model (--model-draft) -- this "
                                  "doubles draft-model VRAM; MTP/DSpark-self speculative "
                                  "does not hit this path (no separate draft weights)\n");
                }

                SRV_INF("%s", "pipeline-streams: stream B draft/MTP context constructed, "
                              "bound to ctx_tgt2\n");
                pipeline_streams_mem_log("after ctx_dft2/spec2");
            }
        }

        if (has_mmproj) {
            if (callback_state) {
                callback_state(SERVER_STATE_LOADING, {{"stage", "mmproj_model"}});
            }

            if (!is_resume) {
                mtmd_helper_log_set(common_log_default_callback, nullptr);
            }

            // the image must fit in one ubatch if the model needs non-causal attention on it
            // a non-causal model also has the text of the prompt in that ubatch, leave half of it to the text
            {
                const int n_ubatch = llama_n_ubatch(ctx_tgt);
                const bool is_mixed = use_mixed_batch(ctx_tgt);
                if (is_mixed || mmproj_usage.use_non_causal) {
                    const int n_max = is_mixed ? n_ubatch / 2 : n_ubatch;
                    if (mmproj_usage.image_max_tokens > n_max) {
                        SRV_WRN("cap image_max_tokens (original=%d) to %d (n_ubatch = %d) because %s\n", mmproj_usage.image_max_tokens, n_max, n_ubatch,
                                is_mixed ? "the model processes the prompt in one ubatch" : "model needs non-causal attention on image");
                        SRV_WRN("%s\n", "increase n_ubatch (-ub) to increase vision token budget");
                        mparams.image_max_tokens = n_max;
                        mparams.image_min_tokens = std::min(mparams.image_min_tokens, n_max);
                    }
                }
            }

            mctx = mtmd_init_from_file(mmproj_path.c_str(), model_tgt, mparams);
            if (mctx == nullptr) {
                SRV_ERR("failed to load multimodal model, '%s'\n", mmproj_path.c_str());
                return false;
            }
            SRV_INF("loaded multimodal model, '%s'\n", mmproj_path.c_str());

            init_opt.video_params.fps_target = params_base.video_fps;
            init_opt.video_params.timestamp_interval_ms = params_base.video_timestamp_interval_ms;
            init_opt.video_params.ffmpeg_bin_dir = params_base.video_ffmpeg_bin_dir.empty()
                                ? nullptr : params_base.video_ffmpeg_bin_dir.c_str();

            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by multimodal, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by multimodal, it will be disabled");
            }
        }

        mtmd_cap = mtmd_helper_get_capabilities(model_tgt, mctx);
        // the helper only knows about the built-in video decoder
        mtmd_cap.video = mtmd_cap.video || (mtmd_cap.vision && init_opt.video_params.decoder != nullptr);

        if (!llama_memory_can_shift(llama_get_memory(ctx_tgt))) {
            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                if (params_base.kv_tier_paged_blocks) {
                    // MAD-128: paged-blocks deliberately doesn't support
                    // position-shift in-place (would require re-indexing
                    // every block_table entry + per-block reindex of the
                    // GPU K/V layout). Instead: when a slot hits its
                    // context limit, the server stops it with
                    // STOP_TYPE_LIMIT and the caller resubmits as a fresh
                    // request — paged's prompt-cache + semantic prefetch
                    // recover most of the prefix on the next prefill.
                    SRV_WRN("%s\n", "ctx_shift disabled: --kv-tier-paged-blocks "
                            "is set; paged attention manages context via "
                            "tier movement, not in-place shift. Slots will "
                            "stop at n_ctx; clients should re-submit fresh "
                            "requests (prompt cache + semantic prefetch "
                            "will recover the prefix). Plan capacity "
                            "accordingly.");
                } else {
                    SRV_WRN("%s\n", "ctx_shift is not supported by this context, it will be disabled");
                }
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by this context, it will be disabled");
            }
        }

        if (llama_model_n_swa(model_tgt) == 0) {
            if (params_base.swa_full) {
                params_base.swa_full = false;
                SRV_WRN("%s\n", "swa_full is not supported by this model, it will be disabled");
            }
        }

        n_swa = params_base.swa_full ? 0 : llama_model_n_swa(model_tgt);

        // the min position of a hybrid memory is the position of its recurrent state, not the start of the SWA window
        n_swa_reuse = llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt) ? 0 : n_swa;

        // Necessary similarity of prompt for slot selection
        slot_sched.slot_prompt_similarity = params_base.slot_prompt_similarity;

        const int n_ctx_train = llama_model_n_ctx_train(model_tgt);

        {
            // note: the capping itself is done in n_ctx_slot(), here we only report it
            const int n_ctx_seq = n_ctx_slot_uncapped();

            if (params_base.kv_unified_per_slot > 0) {
                if (n_ctx_seq > params_base.kv_unified_per_slot) {
                    SRV_INF("capping per-slot context (%d) to --kv-unified-per-slot (%d)\n",
                            n_ctx_seq, params_base.kv_unified_per_slot);
                } else if (params_base.kv_unified_per_slot > n_ctx_seq) {
                    // cap is above the per-slot pool capacity, so it can never bind
                    SRV_WRN(
                        "--kv-unified-per-slot (%d) exceeds the per-slot pool capacity (%d) - cap has no effect, "
                        "slots are limited to %d (raise the KV pool with -c, or unset -c to size it to "
                        "n_parallel * kv_unified_per_slot)\n",
                        params_base.kv_unified_per_slot, n_ctx_seq, n_ctx_seq);
                }
            }

            if (n_ctx_slot() > n_ctx_train) {
                // MAD-LAB: do NOT cap here (upstream does) -- the caller configures rope scaling
                // (--rope-scale / --rope-scaling yarn) to extend past the training context.
                SRV_WRN("the slot context (%d) exceeds the training context of the model (%d) - using rope scaling to extend\n",
                        n_ctx_slot(), n_ctx_train);
            }
        }

        slots.clear();

        ctx_tgt_seq_rm_type = common_context_can_seq_rm(ctx_tgt);
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            SRV_WRN("%s", "speculative decoding not supported by this context\n");
        }

        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
            SRV_TRC("%s", "speculative decoding will use checkpoints\n");
        }

        // setup slots
        SRV_INF("initializing, n_slots = %d, n_ctx_slot = %d, kv_unified = '%s'\n",
                params_base.n_parallel, n_ctx_slot(), params_base.kv_unified ? "true" : "false");

        // initialize slots
        for (int i = 0; i < params_base.n_parallel; i++) {
            slots.emplace_back();
        }

        {
            const char * e = std::getenv("DSPARK_DEV_PATH");
            defer_sends_enabled = e != nullptr && std::atoi(e) == 1 && params_base.n_pipeline_streams < 2;
        }

        // try speculative decoding
        if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            try {
                spec.reset(common_speculative_init(params_base.speculative, params_base.n_parallel));
            } catch (const std::exception & e) {
                SRV_ERR("failed to initialize speculative decoding context: %s\n", e.what());
                if (params_base.speculative.has_synth()) {
                    return false;
                }
            }
        }

        // MAD-LAB DS4-Flash pipeline-streams (item 3): build spec2 -- the
        // stream-B mirror of spec above -- now that ctx_tgt2/ctx_dft2 exist
        // (built earlier in this function, gated on
        // params_base.n_pipeline_streams >= 2). common_speculative_init()
        // reads its target/draft contexts off the common_params_speculative
        // it is given (params.draft.ctx_tgt / params.draft.ctx_dft), so a
        // shallow copy of params_base.speculative with those two fields
        // overridden to ctx_tgt2/ctx_dft2 is enough to get a fully
        // independent instance -- it does NOT share any state with `spec`.
        common_context_seq_rm_type ctx_tgt2_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;
        common_context_seq_rm_type ctx_dft2_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;
        if (ctx_tgt2 != nullptr) {
            ctx_tgt2_seq_rm_type = common_context_can_seq_rm(ctx_tgt2);
            if (ctx_tgt2_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
                common_params_speculative speculative_b = params_base.speculative;
                speculative_b.draft.ctx_tgt = ctx_tgt2;
                speculative_b.draft.ctx_dft = ctx_dft2;
                try {
                    // n_seq sized for however many slots stream B ends up
                    // with -- computed the same way the slot split below
                    // computes n_slots_b, kept in sync deliberately (both
                    // read params_base.n_parallel and n_pipeline_streams).
                    const int n_slots_b = params_base.n_parallel / params_base.n_pipeline_streams;
                    spec2.reset(common_speculative_init(speculative_b, std::max(1, n_slots_b)));
                } catch (const std::exception & e) {
                    SRV_ERR("pipeline-streams: failed to initialize stream B speculative decoding: %s\n", e.what());
                }
            }
            if (ctx_dft2) {
                ctx_dft2_seq_rm_type = common_context_can_seq_rm(ctx_dft2);
            }
            if (!spec2) {
                spec_init2.reset();
                ctx_dft2   = nullptr;
                model_dft2 = nullptr;
            }
        }

        if (ctx_dft) {
            ctx_dft_seq_rm_type = common_context_can_seq_rm(ctx_dft);
        }

        if (spec) {
            SRV_TRC("%s", "speculative decoding context initialized\n");
        } else {
            spec_init.reset();
            ctx_dft   = nullptr;
            model_dft = nullptr;
        }

        // MAD-LAB DS4-Flash pipeline-streams (item 3): assign slots to
        // streams. Stream B gets slots [n_slots_a, n_parallel), stream A
        // gets [0, n_slots_a) -- a contiguous split rather than interleaved
        // parity so slot-id-based logging/debugging stays easy to read
        // ("slots 0..N/2-1 are stream A"). At n_pipeline_streams==1,
        // n_slots_a == n_parallel and every slot is stream A, unchanged
        // from today.
        const int n_slots_b = (params_base.n_pipeline_streams >= 2)
            ? params_base.n_parallel / params_base.n_pipeline_streams
            : 0;
        const int n_slots_a = params_base.n_parallel - n_slots_b;

        if (!spec && params_base.speculative.has_synth()) {
            SRV_ERR("%s", "synthetic acceptance requires an initialized speculative decoding context\n");
            return false;
        }

        for (int i = 0; i < params_base.n_parallel; i++) {
            server_slot & slot = slots[i];

            const bool is_stream_b = i >= n_slots_a && ctx_tgt2 != nullptr;

            slot.id      = i;
            // MAD-LAB DS4-Flash pipeline-streams: stream-local index, dense
            // from 0 within EACH stream -- stream A is slots [0, n_slots_a)
            // so stream_slot_idx == id there (that equality is exactly what
            // let a missing conversion go undetected for stream A); stream
            // B is slots [n_slots_a, n_parallel), so its stream_slot_idx is
            // id - n_slots_a, i.e. also dense from 0.
            slot.stream_slot_idx = is_stream_b ? (i - n_slots_a) : i;
            slot.ctx_tgt = is_stream_b ? ctx_tgt2 : ctx_tgt;
            slot.ctx_dft = is_stream_b ? ctx_dft2 : ctx_dft;
            slot.mem.init(slot.ctx_tgt, slot.ctx_dft);
            slot.spec    = is_stream_b ? spec2.get() : spec.get();
            slot.n_ctx   = n_ctx_slot();

            slot.mctx                   = mctx;
            slot.prompt.tokens.has_mtmd = mctx != nullptr;

            if (has_cap_tts()) {
                slot.tts.ctx.init(slot.ctx_tgt, mctx);
                if (!slot.tts.is_supported()) {
                    SRV_ERR("%s", "the context cannot run the audio generation of this model\n");
                    return false;
                }
            }

            SLT_TRC(slot, "new slot, n_ctx = %d, stream = %s\n", slot.n_ctx, is_stream_b ? "B" : "A");

            slot.callback_on_release = [this](int id_slot) {
                queue_tasks.pop_deferred_task(id_slot);
            };

            slot.callback_on_reset = [this](const server_slot & slot) {
                // flush the generated token stats before reset()
                if (slot.stats.n_gen > 0) {
                    metrics_on_prediction(slot);
                }
            };

            slot.reset();
        }

        if (params_base.n_pipeline_streams >= 2) {
            SRV_INF("pipeline-streams: %d slots on stream A, %d slots on stream B "
                    "(ctx_tgt2_seq_rm=%d, ctx_dft2_seq_rm=%d)\n",
                    n_slots_a, n_slots_b, (int) ctx_tgt2_seq_rm_type, (int) ctx_dft2_seq_rm_type);
            // MAD-LAB DS4-Flash pipeline-streams: the hard refusal that used
            // to be here is gone -- update_slots()/decode()/post_decode()
            // now route every slot's decode through its OWN stream's
            // context end to end (server_stream, run_stream_decode_loop(),
            // the transitive-helper audit converting try_clear_idle_slots/
            // launch_slot_with_task/process_token/populate_token_probs/
            // send_final_response/send_rerank/drain_paged_fingerprints to
            // slot.*/stream.* reads). stream_b + batch_b + stream_b_thread_
            // are wired up just below.
        }

        {
            const char * LLAMA_TRACE = getenv("LLAMA_TRACE");
            trace = LLAMA_TRACE ? atoi(LLAMA_TRACE) : 0;

            if (trace) {
                SRV_WRN("LLAMA_TRACE = %d\n", trace);
            }
        }

        {
            const char * WP_SPEC_PHASE = getenv("WP_SPEC_PHASE");
            spec_phase = WP_SPEC_PHASE ? atoi(WP_SPEC_PHASE) : 0;

            if (spec_phase) {
                SRV_WRN("WP_SPEC_PHASE = %d\n", spec_phase);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_DEBUG = getenv("LLAMA_SERVER_SLOTS_DEBUG");
            slots_debug = LLAMA_SERVER_SLOTS_DEBUG ? atoi(LLAMA_SERVER_SLOTS_DEBUG) : 0;

            if (slots_debug) {
                SRV_WRN("LLAMA_SERVER_SLOTS_DEBUG = %d\n", slots_debug);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_N_DIFF = getenv("LLAMA_SERVER_SLOTS_N_DIFF");
            slots_n_diff = LLAMA_SERVER_SLOTS_N_DIFF ? atoi(LLAMA_SERVER_SLOTS_N_DIFF) : 0;

            if (slots_n_diff) {
                SRV_WRN("LLAMA_SERVER_SLOTS_N_DIFF = %d\n", slots_n_diff);
            }
        }

        // the update_slots() logic will always submit a maximum of n_batch or n_parallel tokens
        // note that n_batch can be > n_ctx (e.g. for non-causal attention models such as BERT where the KV cache is not used)
        {
            const int32_t n_batch = llama_n_batch(ctx_tgt);
            const int32_t n_embd  = llama_model_n_embd_inp(model_tgt);
            batch.init(std::max(n_batch, n_slots_a), n_embd);
        }

        // MAD-LAB DS4-Flash pipeline-streams (stage 2): populate stream_a
        // with just its own slots -- [0, n_slots_a), not "every slot"
        // anymore now that a stream B can exist.
        {
            stream_a.ctx_tgt   = ctx_tgt;
            stream_a.ctx_dft   = ctx_dft;
            stream_a.model_dft = model_dft;
            stream_a.spec      = spec.get();
            stream_a.ctx_tgt_seq_rm_type = ctx_tgt_seq_rm_type;
            stream_a.ctx_dft_seq_rm_type = ctx_dft_seq_rm_type;
            stream_a.batch     = &batch;
            stream_a.slots.clear();
            stream_a.slots.reserve((size_t) n_slots_a);
            for (int i = 0; i < n_slots_a; i++) {
                stream_a.slots.push_back(&slots[i]);
            }
            stream_a.paged_admit_rotor    = 0;
            stream_a.n_empty_consecutive  = 0;
        }

        // MAD-LAB DS4-Flash pipeline-streams (stage 2): batch_b + stream_b +
        // stream_b_thread_, only when n_pipeline_streams >= 2. batch_b is
        // init()-sized the same way `batch` is above, just against
        // n_slots_b instead of n_slots_a. stream_b_thread_ is spawned here
        // (once, for the lifetime of this init()) rather than per-tick --
        // see stream_b_thread_main()/run_stream_decode_loop() for its body
        // and update_slots() for the per-tick dispatch/join protocol.
        if (params_base.n_pipeline_streams >= 2) {
            const int32_t n_batch = llama_n_batch(ctx_tgt2);
            const int32_t n_embd  = llama_model_n_embd_inp(model_tgt);
            batch_b.init(std::max(n_batch, n_slots_b), n_embd);

            stream_b.ctx_tgt   = ctx_tgt2;
            stream_b.ctx_dft   = ctx_dft2;
            stream_b.model_dft = model_dft2;
            stream_b.spec      = spec2.get();
            stream_b.ctx_tgt_seq_rm_type = ctx_tgt2_seq_rm_type;
            stream_b.ctx_dft_seq_rm_type = ctx_dft2_seq_rm_type;
            stream_b.batch     = &batch_b;
            stream_b.slots.clear();
            stream_b.slots.reserve((size_t) n_slots_b);
            for (int i = n_slots_a; i < params_base.n_parallel; i++) {
                stream_b.slots.push_back(&slots[i]);
            }
            stream_b.paged_admit_rotor    = 0;
            stream_b.n_empty_consecutive  = 0;

            stream_b_thread_stop_.store(false);
            {
                std::lock_guard<std::mutex> lock(stream_b_mtx_);
                stream_b_has_work_ = false;
                stream_b_done_ = true;
            }
            stream_b_thread_ = std::thread([this] { stream_b_thread_main(); });
        }

        // decision requests rarely repeat a state, the prompt cache is opt-in for decision models
        if (decision.type != COMMON_DECISION_TYPE_NONE && !params_base.cache_ram_explicit) {
            SRV_INF("%s", "decision model: prompt cache disabled by default, use `--cache-ram N` to enable it\n");
            params_base.cache_ram_mib    = 0;
            params_base.cache_idle_slots = false;
        }

        if (params_base.cache_ram_mib != 0) {
            if (params_base.cache_ram_mib < 0) {
                SRV_TRC("prompt cache is enabled, size limit: %s\n", "no limit");
            } else {
                SRV_TRC("prompt cache is enabled, size limit: %d MiB\n", params_base.cache_ram_mib);
            }
            SRV_TRC("%s", "use `--cache-ram 0` to disable the prompt cache\n");

            prompt_cache = std::make_unique<server_prompt_cache>(params_base.cache_ram_mib, n_ctx);
        } else {
            SRV_TRC("%s", "prompt cache is disabled - use `--cache-ram N` to enable it\n");
        }
        SRV_TRC("%s", "for more info see https://github.com/ggml-org/llama.cpp/pull/16391\n");

        if (params_base.n_ctx_checkpoints > 0) {
            SRV_TRC("context checkpoints enabled, max = %d, min spacing = %d\n",
                    params_base.n_ctx_checkpoints, params_base.checkpoint_min_step);
        } else {
            SRV_TRC("%s", "context checkpoints disabled\n");
        }

        model_name = server_get_model_name(params_base);

        model_aliases = params_base.model_alias;
        model_tags    = params_base.model_tags;

        // propagate new defaults back to caller
        params = params_base;

        if (!is_resume) {
            return init();
        }

        if (callback_state) {
            callback_state(SERVER_STATE_READY, {});
        }

        return true;
    }

    // unlike load_model(), this is only called once during initialization
    bool init() {
        GGML_ASSERT(ctx_tgt   != nullptr);
        GGML_ASSERT(model_tgt != nullptr);

        GGML_ASSERT(!sleeping);

        // wiring up server queues
        queue_tasks.on_new_task([this](server_task && task, bool is_yielding) {
            return process_single_task(std::move(task), is_yielding);
        });
        queue_tasks.on_update_slots([this]() {
            update_slots();
        });
        queue_tasks.on_sleeping_state([this](bool sleeping) {
            handle_sleeping_state(sleeping);
        });

        metrics.init();

        if (params_base.cache_idle_slots) {
            if (params_base.cache_ram_mib == 0) {
                SRV_WRN("%s", "--cache-idle-slots requires --cache-ram, disabling\n");
                params_base.cache_idle_slots = false;
            } else {
                if (params_base.kv_unified) {
                    SRV_TRC("%s", "idle slots will be saved to prompt cache and cleared upon starting a new task\n");
                } else {
                    // without a unified KV cache, clearing a slot frees no reusable room, so we only
                    // publish a RAM-cache copy of idle slots (their KV stays in VRAM) [TAG_IDLE_SLOT_CLEAR]
                    SRV_TRC("%s", "idle slots will be saved to prompt cache upon starting a new task\n");
                }
                SRV_DBG("%s", "__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__\n");
            }
        }

        {
            const std::string & cfg = params_base.ui_config_json;
            if (!cfg.empty()) {
                try {
                    json json_settings = json::parse(cfg);
                    json_ui_settings = json_settings;
                } catch (const std::exception & e) {
                    SRV_ERR("%s: failed to parse UI config: %s\n", __func__, e.what());
                    return false;
                }
            }
        }

        // populate chat template params
        {
            common_chat_templates_ptr chat_templates;
            bool enable_thinking = false;

            try {
                chat_templates = common_chat_templates_init(model_tgt, params_base.chat_template);

                SRV_TRC("%s: chat template, example_format: '%s'\n", __func__,
                    common_chat_format_example(chat_templates.get(), params_base.use_jinja, params_base.default_template_kwargs).c_str());

                // thinking is enabled if:
                // 1. It's not explicitly disabled via --reasoning off
                // 2. The chat template supports it
                const bool template_supports_thinking = params_base.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
                enable_thinking = params_base.enable_reasoning != 0 && template_supports_thinking;
                SRV_TRC("%s: chat template, thinking = %d\n", __func__, enable_thinking);
            } catch (const std::exception & e) {
                SRV_ERR("%s: chat template parsing error: %s\n", __func__, e.what());
                SRV_ERR("%s: please consider disabling jinja via --no-jinja, or use a custom chat template via --chat-template\n", __func__);
                SRV_ERR("%s: for example: --no-jinja --chat-template chatml\n", __func__);
                return false;
            }

            try {
                asr_prompt = server_chat_get_asr_prompt(model_tgt);
            } catch (const std::exception & e) {
                SRV_ERR("%s: \"asr\" chat template error: %s\n", __func__, e.what());
                return false;
            }

            // IMPORTANT: chat_params is reused across sleeping / resuming states,
            //            never store llama_context/llama_model pointers in chat_params,
            //            as they may be invalidated after sleeping
            chat_params = {
                /* use_jinja             */ params_base.use_jinja,
                /* prefill_assistant     */ params_base.prefill_assistant,
                /* reasoning_format      */ params_base.reasoning_format,
                /* chat_template_kwargs  */ params_base.default_template_kwargs,
                /* tmpls                 */ std::move(chat_templates),
                /* allow_image           */ mtmd_cap.vision,
                /* allow_audio           */ mtmd_cap.audio,
                /* allow_video           */ mtmd_cap.video,
                /* enable_thinking       */ enable_thinking,
                /* reasoning_budget      */ params_base.sampling.reasoning_budget_tokens,
                /* reasoning_budget_msg  */ params_base.sampling.reasoning_budget_message,
                /* media_path            */ params_base.media_path,
                /* media_allow_private   */ params_base.media_allow_private_urls,
                /* force_pure_content    */ params_base.force_pure_content_parser,
                /* json_schema           */ params_base.sampling.json_schema
            };

            {
                auto caps = common_chat_templates_get_caps(chat_params.tmpls.get());
                auto it = params_base.default_template_kwargs.find("preserve_reasoning");
                bool supported = caps.at("supports_preserve_reasoning").get<bool>();
                bool specified = params_base.preserve_reasoning_specified;
                // note: the kwarg is enabled by default if not specified explicitly, so check the value
                bool enabled = it != params_base.default_template_kwargs.end() && it->second == "true";
                if (supported) {
                    SRV_TRC("preserve_reasoning kwarg: %s\n",
                            it == params_base.default_template_kwargs.end() ? "unset (template default)" : it->second.c_str());
                } else {
                    SRV_TRC("%s", "preserve_reasoning kwarg: not supported by template\n");
                }
                if (supported && !specified) {
                    SRV_WRN("%s", "chat template supports preserving reasoning, it is enabled by default (may use more tokens, disable via --no-reasoning-preserve)\n");
                }
                if (supported && !enabled) {
                    SRV_INF("%s", "chat template supports preserving reasoning, consider enabling it via --reasoning-preserve\n");
                }
                if (!supported && specified && enabled) {
                    SRV_WRN("%s", "chat template does NOT support preserving reasoning, --reasoning-preserve has no effect\n");
                }
            }
        }

        return true;
    }

    server_slot * get_slot_by_id(int id_slot) {
        // note: allow id_slot to be out of bounds (wrap around)
        id_slot = id_slot % slots.size();

        for (server_slot & slot : slots) {
            if (slot.id == id_slot) {
                return &slot;
            }
        }

        return nullptr;
    }

    // MAD-LAB --slot-autosave: persist slot 0 (target seq state, draft seq state, speculator
    // state, prompt tokens, context checkpoints) across a graceful shutdown, and restore it at
    // startup before the server reports ready. Single file, written to <path>.tmp then renamed.
    //
    // layout (host endian, same-machine only):
    //   hdr | identity string | tokens | tgt state | dft state | spec state | n_ckpt * (rec | tgt | dft | spec) | trailer
    struct slot_autosave_hdr {
        char     magic[8];
        uint32_t version;
        uint32_t n_ckpt;
        uint32_t id_len;
        uint32_t reserved;
        int64_t  n_tokens;
        int64_t  pos_max_tgt;
        int64_t  pos_max_dft;
        uint64_t sz_tok;
        uint64_t sz_tgt;
        uint64_t sz_dft;
        uint64_t sz_spec;
    };

    struct slot_autosave_ckpt_rec {
        int64_t  n_tokens;
        int32_t  pos_min;
        int32_t  pos_max;
        uint64_t sz_tgt;
        uint64_t sz_dft;
        uint64_t sz_spec;
    };

    static constexpr uint32_t SLOT_AUTOSAVE_VERSION = 1;
    static constexpr char SLOT_AUTOSAVE_MAGIC[8]   = {'W','P','S','L','O','T','A','S'};
    static constexpr char SLOT_AUTOSAVE_TRAILER[8] = {'S','A','T','R','A','I','L','R'};

    // everything that must be identical for the saved state to be valid in this process.
    // per_slot_file: the --slot-autosave-dir variant, which leaves slots.size() out so that a
    // --parallel change does not invalidate the per-slot files of slots that still exist.
    std::string slot_autosave_identity(const server_slot & slot, bool per_slot_file = false) const {
        std::error_code ec;
        const auto & mpath = params_base.model.path;
        const auto msize   = std::filesystem::file_size(mpath, ec);
        const auto mtime   = std::filesystem::last_write_time(mpath, ec).time_since_epoch().count();

        std::string spec_types;
        for (const auto t : params_base.speculative.types) {
            spec_types += common_speculative_type_to_str(t) + ",";
        }

        const std::string n_slots_field = per_slot_file ? std::string() : string_format("n_slots=%zu;", slots.size());

        return string_format(
            "build=%s;model=%s;msize=%ju;mtime=%lld;n_ctx=%d;slot_n_ctx=%d;%sctk=%d;ctv=%d;"
            "spec=%s;dft=%d;dft_n_ctx=%d;dft_msize=%zu;dft_ctk=%d;dft_ctv=%d;mtmd=%d",
            llama_build_info(), mpath.c_str(), (uintmax_t) msize, (long long) mtime,
            n_ctx, slot.n_ctx, n_slots_field.c_str(), (int) params_base.cache_type_k, (int) params_base.cache_type_v,
            spec_types.c_str(), slot.ctx_dft != nullptr,
            slot.ctx_dft ? (int) llama_n_ctx(slot.ctx_dft) : 0,
            model_dft ? (size_t) llama_model_size(model_dft) : (size_t) 0,
            (int) params_base.speculative.draft.cache_type_k, (int) params_base.speculative.draft.cache_type_v,
            mctx != nullptr);
    }

    struct slot_autosave_written {
        int64_t  n_tokens     = 0;
        uint32_t n_ckpt       = 0;
        size_t   n_bytes      = 0; // whole record, excluding the trailer
        size_t   sz_tgt       = 0;
        size_t   sz_dft       = 0;
        size_t   n_ckpt_bytes = 0;
    };

    // shared by slot_autosave() and slot_autosave_all(): writes one slot's record to <path>.tmp,
    // fsyncs and renames it onto path. Throws on any failure after removing the tmp file.
    slot_autosave_written slot_autosave_write_record(server_slot & slot, const std::string & path, const std::string & identity) {
        const llama_seq_id seq = slot.stream_slot_idx;
        const std::string tmp  = path + ".tmp";
        FILE * f = nullptr;

        try {
            if (slot.can_speculate() && !common_speculative_flush_prefill(slot.spec)) {
                throw std::runtime_error("failed to flush pending speculative prefill state");
            }

            const std::vector<char> packed = slot.prompt.tokens.serialize(); // throws on multimodal chunks

            const llama_pos pos_max_tgt = llama_memory_seq_pos_max(llama_get_memory(slot.ctx_tgt), seq);
            const llama_pos pos_max_dft = slot.ctx_dft ? llama_memory_seq_pos_max(llama_get_memory(slot.ctx_dft), seq) : -1;
            if (pos_max_tgt < 0) {
                throw std::runtime_error("target KV cache is empty");
            }

            std::vector<uint8_t> data_tgt(llama_state_seq_get_size_ext(slot.ctx_tgt, seq, LLAMA_STATE_SEQ_FLAGS_NONE));
            if (llama_state_seq_get_data_ext(slot.ctx_tgt, data_tgt.data(), data_tgt.size(), seq, LLAMA_STATE_SEQ_FLAGS_NONE) != data_tgt.size()) {
                throw std::runtime_error("failed to read target seq state");
            }

            std::vector<uint8_t> data_dft;
            if (slot.ctx_dft) {
                data_dft.resize(llama_state_seq_get_size_ext(slot.ctx_dft, seq, LLAMA_STATE_SEQ_FLAGS_NONE));
                if (llama_state_seq_get_data_ext(slot.ctx_dft, data_dft.data(), data_dft.size(), seq, LLAMA_STATE_SEQ_FLAGS_NONE) != data_dft.size()) {
                    throw std::runtime_error("failed to read draft seq state");
                }
            }

            std::vector<uint8_t> data_spec;
            common_speculative_get_state(slot.spec, seq, data_spec);

            slot_autosave_hdr hdr = {};
            memcpy(hdr.magic, SLOT_AUTOSAVE_MAGIC, sizeof(hdr.magic));
            hdr.version     = SLOT_AUTOSAVE_VERSION;
            hdr.n_ckpt      = (uint32_t) slot.prompt.checkpoints.size();
            hdr.id_len      = (uint32_t) identity.size();
            hdr.n_tokens    = slot.prompt.n_tokens();
            hdr.pos_max_tgt = pos_max_tgt;
            hdr.pos_max_dft = pos_max_dft;
            hdr.sz_tok      = packed.size();
            hdr.sz_tgt      = data_tgt.size();
            hdr.sz_dft      = data_dft.size();
            hdr.sz_spec     = data_spec.size();

            f = fopen(tmp.c_str(), "wb");
            if (f == nullptr) {
                throw std::runtime_error("cannot open " + tmp + " for writing");
            }

            bool ok = true;
            const auto put = [&](const void * p, size_t n) {
                ok = ok && (n == 0 || fwrite(p, 1, n, f) == n);
            };

            put(&hdr, sizeof(hdr));
            put(identity.data(), identity.size());
            put(packed.data(),   packed.size());
            put(data_tgt.data(), data_tgt.size());
            put(data_dft.data(), data_dft.size());
            put(data_spec.data(), data_spec.size());

            size_t n_ckpt_bytes = 0;
            for (const auto & ckpt_ptr : slot.prompt.checkpoints) {
                const common_prompt_checkpoint & ckpt = *ckpt_ptr;
                ckpt.wait_tgt("slot_autosave"); // a WP_CKPT_ASYNC capture may still be in flight
                ckpt.wait_dft("slot_autosave");

                slot_autosave_ckpt_rec rec = {};
                rec.n_tokens = ckpt.n_tokens;
                rec.pos_min  = ckpt.pos_min;
                rec.pos_max  = ckpt.pos_max;
                rec.sz_tgt   = ckpt.data_tgt.size();
                rec.sz_dft   = ckpt.data_dft.size();
                rec.sz_spec  = ckpt.data_spec.size();
                put(&rec, sizeof(rec));
                put(ckpt.data_tgt.data(),  ckpt.data_tgt.size());
                put(ckpt.data_dft.data(),  ckpt.data_dft.size());
                put(ckpt.data_spec.data(), ckpt.data_spec.size());
                n_ckpt_bytes += ckpt.size();
            }

            put(SLOT_AUTOSAVE_TRAILER, sizeof(SLOT_AUTOSAVE_TRAILER));

            ok = ok && fflush(f) == 0 && fsync(fileno(f)) == 0;
            ok = (fclose(f) == 0) && ok;
            f = nullptr;
            if (!ok) {
                throw std::runtime_error("write error on " + tmp);
            }

            std::error_code ec;
            std::filesystem::rename(tmp, path, ec);
            if (ec) {
                throw std::runtime_error("rename failed: " + ec.message());
            }

            slot_autosave_written out;
            out.n_tokens     = hdr.n_tokens;
            out.n_ckpt       = hdr.n_ckpt;
            out.n_bytes      = sizeof(hdr) + identity.size() + packed.size() + data_tgt.size() +
                               data_dft.size() + data_spec.size() + n_ckpt_bytes;
            out.sz_tgt       = data_tgt.size();
            out.sz_dft       = data_dft.size();
            out.n_ckpt_bytes = n_ckpt_bytes;
            return out;
        } catch (...) {
            if (f != nullptr) {
                fclose(f);
            }
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            throw;
        }
    }

    // called on the main thread after start_loop() returned (queue stopped, nothing is decoding)
    void slot_autosave() {
        const std::string & path = params_base.slot_autosave;
        if (path.empty()) {
            return;
        }
        if (sleeping || ctx_tgt == nullptr) {
            SRV_INF("%s", "slot autosave: skipped, server is sleeping (no context)\n");
            return;
        }

        server_slot * slot = get_slot_by_id(0);
        if (slot == nullptr || slot->ctx_tgt == nullptr) {
            return;
        }

        size_t n_skipped = 0;
        for (const auto & other : slots) {
            if (&other != slot && other.prompt.n_tokens() > 0) {
                n_skipped++;
            }
        }
        if (n_skipped > 0) {
            SRV_WRN("slot autosave: only slot 0 is saved, %zu other slot(s) with cached prompts skipped\n", n_skipped);
        }

        if (slot->is_processing()) {
            SRV_WRN("%s", "slot autosave: slot 0 is mid-request, skipped\n");
            return;
        }
        if (slot->prompt.n_tokens() == 0) {
            SRV_INF("%s", "slot autosave: slot 0 has an empty prompt, nothing to save\n");
            return;
        }

        const int64_t t_start = ggml_time_us();

        try {
            const std::string identity = slot_autosave_identity(*slot);
            const slot_autosave_written w = slot_autosave_write_record(*slot, path, identity);

            SRV_INF("slot autosave: saved %d tokens to '%s': %.1f MiB (tgt %.1f, dft %.1f, %u checkpoints %.1f) in %.0f ms\n",
                    (int) w.n_tokens, path.c_str(), w.n_bytes / 1048576.0, w.sz_tgt / 1048576.0,
                    w.sz_dft / 1048576.0, w.n_ckpt, w.n_ckpt_bytes / 1048576.0,
                    (ggml_time_us() - t_start) / 1000.0);
        } catch (const std::exception & err) {
            SRV_WRN("slot autosave: FAILED, no state saved (%s)\n", err.what());
        }
    }

    // shared by slot_autorestore() and slot_autorestore_all(): reads, validates and restores one
    // record into slot. Returns false with why set on any problem; the caller clears the slot.
    bool slot_autorestore_read(server_slot & slot, const std::string & path, bool per_slot_file, std::string & why, size_t & n_bytes) {
        const llama_seq_id seq = slot.stream_slot_idx;
        FILE * f = fopen(path.c_str(), "rb");

        try {
            if (f == nullptr) {
                throw std::runtime_error("cannot open file");
            }

            std::error_code ec;
            const uintmax_t fsize = std::filesystem::file_size(path, ec);
            size_t remaining = ec ? 0 : (size_t) fsize;

            // reads exactly n bytes, bounded by what is left in the file
            const auto get = [&](void * p, size_t n) {
                if (n > remaining || (n > 0 && fread(p, 1, n, f) != n)) {
                    throw std::runtime_error("truncated or corrupt file");
                }
                remaining -= n;
            };
            const auto get_vec = [&](auto & v, uint64_t n) { // std::vector<uint8_t> or common_state_data
                if (n > remaining) {
                    throw std::runtime_error("truncated or corrupt file");
                }
                v.resize(n);
                get(v.data(), n);
            };

            slot_autosave_hdr hdr = {};
            get(&hdr, sizeof(hdr));
            if (memcmp(hdr.magic, SLOT_AUTOSAVE_MAGIC, sizeof(hdr.magic)) != 0) {
                throw std::runtime_error("bad magic");
            }
            if (hdr.version != SLOT_AUTOSAVE_VERSION) {
                throw std::runtime_error(string_format("unsupported version %u (want %u)", hdr.version, SLOT_AUTOSAVE_VERSION));
            }
            if (hdr.id_len > 65536 || hdr.n_ckpt > 4096 || hdr.n_tokens <= 0) {
                throw std::runtime_error("implausible header");
            }

            std::string identity(hdr.id_len, '\0');
            get(identity.data(), identity.size());
            const std::string identity_now = slot_autosave_identity(slot, per_slot_file);
            if (identity != identity_now) {
                throw std::runtime_error("config mismatch, file: {" + identity + "} now: {" + identity_now + "}");
            }

            if (hdr.n_tokens > slot.n_ctx) {
                throw std::runtime_error("saved prompt does not fit in the slot context");
            }
            if (hdr.sz_tok % sizeof(llama_token) != 0) {
                throw std::runtime_error("bad token section size");
            }
            if ((slot.ctx_dft != nullptr) != (hdr.sz_dft > 0)) {
                throw std::runtime_error("draft state presence does not match the current draft context");
            }

            llama_tokens packed(hdr.sz_tok / sizeof(llama_token));
            get(packed.data(), hdr.sz_tok);
            server_tokens restored = server_tokens::deserialize(packed, mctx != nullptr);
            if ((int64_t) restored.size() != hdr.n_tokens) {
                throw std::runtime_error("token count mismatch");
            }
            if (!restored.validate(slot.ctx_tgt)) {
                throw std::runtime_error("invalid tokens in file");
            }

            std::vector<uint8_t> data;

            get_vec(data, hdr.sz_tgt);
            if (llama_state_seq_set_data_ext(slot.ctx_tgt, data.data(), data.size(), seq, 0) != data.size()) {
                throw std::runtime_error("failed to restore target seq state");
            }
            if (llama_memory_seq_pos_max(llama_get_memory(slot.ctx_tgt), seq) != hdr.pos_max_tgt) {
                throw std::runtime_error("target pos_max after restore does not match the file");
            }

            if (slot.ctx_dft) {
                get_vec(data, hdr.sz_dft);
                if (llama_state_seq_set_data_ext(slot.ctx_dft, data.data(), data.size(), seq, 0) != data.size()) {
                    throw std::runtime_error("failed to restore draft seq state");
                }
                if (llama_memory_seq_pos_max(llama_get_memory(slot.ctx_dft), seq) != hdr.pos_max_dft) {
                    throw std::runtime_error("draft pos_max after restore does not match the file");
                }
            }

            get_vec(data, hdr.sz_spec);
            if (!data.empty()) {
                common_speculative_set_state(slot.spec, seq, data);
            }

            slot.prompt.clear();
            slot.prompt.tokens = std::move(restored);

            for (uint32_t i = 0; i < hdr.n_ckpt; i++) {
                slot_autosave_ckpt_rec rec = {};
                get(&rec, sizeof(rec));

                auto ckpt = std::make_shared<common_prompt_checkpoint>();
                ckpt->id_task = -1; // not created by a task - restored from a file
                ckpt->update_pos(rec.n_tokens, rec.pos_min, rec.pos_max);
                get_vec(ckpt->data_tgt,  rec.sz_tgt);
                get_vec(ckpt->data_dft,  rec.sz_dft);
                get_vec(ckpt->data_spec, rec.sz_spec);
                slot.prompt.checkpoints.push_back(std::move(ckpt));
            }

            char trailer[sizeof(SLOT_AUTOSAVE_TRAILER)];
            get(trailer, sizeof(trailer));
            if (memcmp(trailer, SLOT_AUTOSAVE_TRAILER, sizeof(trailer)) != 0 || remaining != 0) {
                throw std::runtime_error("bad trailer");
            }

            n_bytes = (size_t) fsize;
            fclose(f);
            f = nullptr;
            return true;
        } catch (const std::exception & err) {
            why = err.what();
        }

        if (f != nullptr) {
            fclose(f);
        }
        return false;
    }

    // drops everything a failed restore may have written into the slot
    void slot_autorestore_clear(server_slot & slot) {
        const llama_seq_id seq = slot.stream_slot_idx;
        slot.prompt_clear();
        slot.mem.seq_rm(seq, -1, -1);
        common_speculative_reset(slot.spec, seq);
    }

    // called on the main thread after load_model() succeeded and before the server reports ready.
    // never throws; on any problem the file is removed and the slot is left cold.
    void slot_autorestore() {
        const std::string & path = params_base.slot_autosave;
        if (path.empty()) {
            return;
        }

        std::error_code ec;
        if (!std::filesystem::exists(path, ec)) {
            SRV_INF("slot autorestore: no file at '%s', starting cold\n", path.c_str());
            return;
        }

        server_slot * slot = sleeping ? nullptr : get_slot_by_id(0);
        if (slot == nullptr || slot->ctx_tgt == nullptr) {
            return;
        }

        const int64_t t_start = ggml_time_us();
        std::string why;
        size_t n_bytes = 0;

        if (slot_autorestore_read(*slot, path, false, why, n_bytes)) {
            SRV_INF("slot autorestore: restored %d tokens from '%s': %.1f MiB (%zu checkpoints) in %.0f ms\n",
                    slot->prompt.n_tokens(), path.c_str(), n_bytes / 1048576.0, slot->prompt.checkpoints.size(),
                    (ggml_time_us() - t_start) / 1000.0);
            return;
        }

        // failure: leave slot 0 cold and remove the file so it is not retried
        slot_autorestore_clear(*slot);
        std::filesystem::remove(path, ec);
        SRV_WRN("slot autorestore: REJECTED '%s' (%s), file removed, starting cold\n", path.c_str(), why.c_str());
    }

    // --slot-autosave-dir save. Same call point as slot_autosave(): queue stopped, slots quiescent.
    // One file per slot <dir>/slot-<id>.wpslot. A slot with no prompt loses its file so stale state
    // never comes back. A failing slot never stops the others.
    void slot_autosave_all() {
        const std::string & dir = params_base.slot_autosave_dir;
        if (dir.empty()) {
            return;
        }
        if (sleeping || ctx_tgt == nullptr) {
            SRV_INF("%s", "slot autosave-dir: skipped, server is sleeping (no context)\n");
            return;
        }
        // same normalised symlink check the store uses: never write through an alias dir
        // that is a symlink (restore and prune refuse it too), so nothing is saved there
        if (!slot_store_alias_dir_ok(dir)) {
            SRV_WRN("slot autosave-dir: refusing to save into '%s' (symlink, '/' or not a plain dir); nothing saved\n", dir.c_str());
            return;
        }
        // the alias dir does not exist until the first save: create it (and re-check it) before
        // any slot writes, otherwise every slot fails to open its .tmp file
        if (!slot_store_ensure_dir(dir)) {
            SRV_WRN("slot autosave-dir: cannot prepare '%s'; nothing saved\n", dir.c_str());
            return;
        }

        for (server_slot & slot : slots) {
            const std::string path = slot_store_file(dir, slot.id);
            std::error_code ec;

            if (slot.ctx_tgt == nullptr) {
                continue;
            }
            if (slot.is_processing()) {
                SRV_WRN("slot autosave-dir: slot %d is mid-request, skipped\n", slot.id);
                continue;
            }
            if (slot.prompt.n_tokens() == 0) {
                if (std::filesystem::remove(path, ec)) {
                    SRV_INF("slot autosave-dir: slot %d has an empty prompt, removed its old state file\n", slot.id);
                }
                continue;
            }

            const int64_t t_start = ggml_time_us();

            try {
                const std::string identity = slot_autosave_identity(slot, true);
                const slot_autosave_written w = slot_autosave_write_record(slot, path, identity);

                SRV_INF("slot autosave-dir: saved slot %d (%d tok, %.1f MiB, %.0f ms)\n",
                        slot.id, (int) w.n_tokens, w.n_bytes / 1048576.0, (ggml_time_us() - t_start) / 1000.0);
            } catch (const std::exception & err) {
                // serialize() throws on multimodal chunks; those slots are skipped, not fatal
                SRV_WRN("slot autosave-dir: slot %d not saved, skipped (%s)\n", slot.id, err.what());
            } catch (...) {
                // a non-std throw must not abort the remaining slots or shutdown
                SRV_WRN("slot autosave-dir: slot %d not saved, skipped (unknown exception)\n", slot.id);
            }
        }

        slot_store_touch(dir);

        std::filesystem::path dir_path(dir);
        if (dir_path.filename().empty()) {
            dir_path = dir_path.parent_path(); // trailing separator
        }
        std::string root = dir_path.parent_path().string();
        if (root.empty()) {
            root = ".";
        }
        const uint64_t budget = (uint64_t) params_base.slot_autosave_budget_mb * 1024ull * 1024ull;
        const uint64_t freed  = slot_store_prune(root, dir, budget);
        if (freed > 0) {
            SRV_INF("slot autosave-dir: pruned %.1f MiB of least recently used state under '%s'\n", freed / 1048576.0, root.c_str());
        }
    }

    // --slot-autosave-dir restore. Same call point as slot_autorestore(): after load_model(), before ready.
    // Never throws. Every file for an existing slot is restored independently; a rejected slot is
    // cleared and its file removed. Files for slot ids that do not exist are removed.
    void slot_autorestore_all() {
        const std::string & dir = params_base.slot_autosave_dir;
        if (dir.empty()) {
            return;
        }
        if (sleeping || ctx_tgt == nullptr) {
            return;
        }

        for (const int id : slot_store_list(dir)) {
            const std::string path = slot_store_file(dir, id);
            std::error_code ec;

            if (id < 0 || (size_t) id >= slots.size()) {
                std::filesystem::remove(path, ec);
                SRV_WRN("slot autosave-dir: removed '%s', slot %d does not exist (%zu slots)\n", path.c_str(), id, slots.size());
                continue;
            }

            server_slot * slot = get_slot_by_id(id);
            if (slot == nullptr || slot->ctx_tgt == nullptr) {
                std::filesystem::remove(path, ec);
                SRV_WRN("slot autosave-dir: removed '%s', slot %d has no context\n", path.c_str(), id);
                continue;
            }

            std::string why = "unknown error";
            size_t n_bytes = 0;
            bool ok = false;
            try {
                ok = slot_autorestore_read(*slot, path, true, why, n_bytes);
            } catch (const std::exception & err) {
                why = err.what();
            } catch (...) {
                why = "unknown exception";
            }

            if (ok) {
                SRV_INF("slot autosave-dir: restored slot %d (%d tok)\n", id, (int) slot->prompt.n_tokens());
                continue;
            }

            slot_autorestore_clear(*slot);
            std::filesystem::remove(path, ec);
            SRV_WRN("slot autosave-dir: REJECTED slot %d '%s' (%s), file removed, slot starts cold\n", id, path.c_str(), why.c_str());
        }
    }

    server_slot * get_slot_by_cmpl_id(const std::string & cmpl_id) {
        if (cmpl_id.empty()) {
            return nullptr;
        }

        for (server_slot & slot : slots) {
            if (slot.is_processing() && slot.task && slot.task->params.oaicompat_cmpl_id == cmpl_id) {
                return &slot;
            }
        }

        return nullptr;
    }

    std::vector<server_slot_info> get_slot_infos() const {
        std::vector<server_slot_info> res;
        for (const server_slot & slot : slots) {
            res.push_back({ slot.id, slot.task.get(), slot.is_processing(), slot.t_last_used, &slot.prompt });
        }
        return res;
    }

    // [MAD-445] Cross-request prefix cache, live-slot fast path.
    //
    // If another slot on the SAME stream (same ctx_tgt / same underlying llama_memory_t,
    // required because llama_memory_seq_cp cannot cross two independent contexts) already
    // holds a live, token-exact-prefix match for `task.tokens` that is longer than what
    // `dst` currently has cached, give `dst` a cheap refcounted share of that donor's KV
    // blocks (and, for hybrid GDN models, a copy of the small recurrent state) via
    // llama_memory_seq_cp, instead of paying for either a full re-prefill or a byte-level
    // round-trip through the (much larger) --cache-ram whole-prompt cache.
    //
    // Correctness: llama_memory_seq_cp for the paged KV backend shares physical blocks by
    // refcount (copy-on-write on first divergent write), so the bytes `dst` sees for
    // positions [0, lcp_len) are bit-identical to the donor's until dst.: temp-0 output for
    // the shared prefix is unaffected by construction. For the hybrid wrapper, seq_cp also
    // copies the recurrent (GDN) state cell, so this only produces a correct result when the
    // donor's OWN recurrent state actually reflects having processed exactly `lcp_len`
    // tokens and nothing past that — which is why we require the donor to be idle (not
    // mid-decode) and use only the donor's already-committed prompt length as the copy
    // range, never a length that includes any of the donor's own generated continuation.
    //
    // This does not touch --cache-ram / server_prompt_cache at all; it is a strictly
    // additive, disabled-by-default fast path (see params_base.prefix_cache).
    bool try_adopt_live_prefix(server_slot & dst, const server_task & task) {
        if (!params_base.prefix_cache) {
            return false;
        }

        if (task.type != SERVER_TASK_TYPE_COMPLETION) {
            return false;
        }

        server_slot * donor = nullptr;
        size_t        lcp_best = dst.prompt.tokens.get_common_prefix(task.tokens);

        for (server_slot & cand : slots) {
            if (&cand == &dst || cand.is_processing()) {
                continue;
            }

            // seq_cp only makes sense within the same underlying memory / context
            if (cand.ctx_tgt != dst.ctx_tgt) {
                continue;
            }

            if (cand.prompt.tokens.empty()) {
                continue;
            }

            const size_t lcp_cur = cand.prompt.tokens.get_common_prefix(task.tokens);

            if ((int32_t) lcp_cur >= params_base.prefix_cache_min_tokens && lcp_cur > lcp_best) {
                lcp_best = lcp_cur;
                donor    = &cand;
            }
        }

        if (donor == nullptr) {
            return false;
        }

        SLT_INF(dst, "adopting live prefix of %zu tokens from slot %d via seq_cp (prefix-cache)\n",
                lcp_best, donor->id);

        const int64_t t_start = ggml_time_us();

        // fully vacate dst's own sequence before sharing the donor's blocks into it
        dst.prompt_clear();

        llama_memory_seq_cp(llama_get_memory(dst.ctx_tgt), donor->stream_slot_idx, dst.stream_slot_idx, 0, (llama_pos) lcp_best);
        if (dst.ctx_dft) {
            llama_memory_seq_cp(llama_get_memory(dst.ctx_dft), donor->stream_slot_idx, dst.stream_slot_idx, 0, (llama_pos) lcp_best);
        }

        dst.prompt.tokens = donor->prompt.tokens.clone();
        dst.prompt.tokens.keep_first(lcp_best);
        // the donor's context checkpoints reference the donor's own seq id and pos range;
        // they are not transferable to dst's freshly-shared blocks, so start dst with none.
        // update_slots() will create fresh checkpoints for dst as it continues decoding.
        dst.prompt.checkpoints.clear();

        SLT_TRC(dst, "prefix-cache adoption took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);

        return true;
    }

    server_slot * get_available_slot(const server_task & task) {
        server_slot * ret = nullptr;

        bool update_cache = false;

        // if a specific slot is requested, use it (still goes through cache update logic below)
        if (task.id_slot != -1) {
            ret = get_slot_by_id(task.id_slot);
            if (ret) {
                // a busy slot is returned untouched, the caller defers the task
                if (ret->is_processing()) {
                    return ret;
                }

                SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
            }
        }

        // find the slot that has at least n% prompt similarity
        if (slot_sched.slot_prompt_similarity != 0.0f) {
            float f_sim_best = 0;

            for (server_slot & slot : slots) {
                if (task.id_slot != -1 && slot.id != task.id_slot) {
                    continue;
                }

                // skip the slot if it is not available
                if (slot.is_processing()) {
                    SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing());
                    continue;
                }

                const auto & tokens = slot.prompt.tokens;

                // skip the slot if it does not contains cached tokens
                if (tokens.empty()) {
                    SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                    continue;
                }

                // fraction of the Longest Common Prefix length with respect to the input prompt length
                const size_t lcp_len = tokens.get_common_prefix(task.tokens);
                const float f_sim_cur = float(lcp_len) / task.tokens.size();

                SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_sched.slot_prompt_similarity);

                // select the current slot if the criteria match
                if (f_sim_cur > f_sim_best && f_sim_cur > slot_sched.slot_prompt_similarity) {
                    f_sim_best = f_sim_cur;

                    ret = &slot;
                }
            }

            if (ret != nullptr) {
                const float f_keep = (f_sim_best*task.tokens.size()) / ret->prompt.tokens.size();

                if (task.id_slot == -1) {
                    SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                            f_sim_best, slot_sched.slot_prompt_similarity, f_keep);
                }

                // if we are about to lose a large portion of the existing context - save it in the prompt cache
                if (f_keep < 0.5f) {
                    update_cache = true;
                }
            }
        }

        // find an empty slot, or the one that has been least recently used
        if (ret == nullptr) {
            const auto free_slots = get_free_slots(1, -1);

            // LLAMA_SLOT_LOWEST_FREE=1: take the lowest-id idle slot instead of the LRU one, so concurrent
            // requests occupy consecutive seq ids -- a hybrid recurrent model only batches consecutive seqs
            // into one ubatch (split_equal sequential), so slots 0 and 2 would run as two forwards
            static const bool lowest_free = [] {
                const char * e = std::getenv("LLAMA_SLOT_LOWEST_FREE");
                return e != nullptr && e[0] == '1';
            }();
            server_slot * lowest = nullptr;
            if (lowest_free && !free_slots.empty()) {
                for (server_slot & slot : slots) {
                    if (!slot.is_processing() && (task.id_slot == -1 || slot.id == task.id_slot)) {
                        lowest = &slot;
                        break;
                    }
                }
            }

            if (lowest != nullptr) {
                ret = lowest;

                SLT_INF(*ret, "selected lowest free slot, n_tokens = %d\n", ret->prompt.n_tokens());

                update_cache = true;
            } else if (!free_slots.empty()) {
                ret = free_slots[0];

                SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt.n_tokens(), ret->t_last_used);

                update_cache = true;
            }
        }

        if (ret) {
            // cache prompts only for the tasks that reuse them
            // (prompt_cache presence is checked after the [MAD-445] live-prefix fast path below)
            update_cache = update_cache && !task.is_stateless();

            // [MAD-445] try the cheap live-slot prefix fast path first, and only in the
            // exact scenarios where the code below would otherwise pay for either a full
            // re-prefill or a --cache-ram byte-level round-trip (ret's own content is being
            // discarded / ret was LRU-picked while mostly idle). If some OTHER live slot
            // already has a longer match, sharing its blocks is strictly cheaper than either
            // of those; if not, this is a no-op and falls through unchanged.
            if (update_cache && try_adopt_live_prefix(*ret, task)) {
                update_cache = false;
            }

            update_cache = update_cache && prompt_cache;

            if (update_cache) {
                SRV_TRC("%s", "updating prompt cache\n");

                const int64_t t_start = ggml_time_us();

                ret->prompt_save(*prompt_cache);

                if (!ret->prompt_load(*prompt_cache, task.tokens, get_task_lora(task))) {
                    ret->prompt_clear();
                }

                prompt_cache->update();

                SRV_TRC("prompt cache update took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
            }
        }

        return ret;
    }

    // save idle slots (except id_slot_keep) to the prompt cache; with a unified KV cache, also clear them
    void cache_idle_slots(int32_t id_slot_keep = -1) {
        if (!params_base.cache_idle_slots) {
            return;
        }

        for (auto & slot : slots) {
            if (slot.id != id_slot_keep && !slot.is_processing()) {
                SLT_TRC(slot, "%s", "saving idle slot to prompt cache\n");

                if (slot.prompt_save(*prompt_cache)) {
                    SLT_DBG(slot, "%s", "__TEST_TAG_CACHE_IDLE_SLOT__\n");
                    prompt_cache->update();
                }

                if (params_base.kv_unified) {
                    // [TAG_IDLE_SLOT_CLEAR]
                    slot.prompt_clear();
                }
            }
        }
    }

    // call only when the task is sure to launch on the slot
    void update_prompt_cache(server_slot & slot, const server_task & task) {
        SRV_TRC("%s", "updating prompt cache\n");

        const int64_t t_start = ggml_time_us();

        slot.prompt_save(*prompt_cache);

        const auto lora = get_task_lora(task);

        if (!slot.prompt_load(*prompt_cache, task.tokens, lora)) {
            slot.prompt_clear();

            // with a unified KV cache, the restore can fail because idle slots still hold the cells it needs
            // the cache entry is kept on failure, so free those slots and retry once
            if (params_base.kv_unified && params_base.cache_idle_slots) {
                cache_idle_slots(slot.id);

                SLT_INF(slot, "%s", "retrying prompt restore after clearing idle slots\n");

                if (!slot.prompt_load(*prompt_cache, task.tokens, lora)) {
                    slot.prompt_clear();
                }
            }
        }

        prompt_cache->update();

        SRV_TRC("prompt cache update took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
    }

    // return true if at least one slot has been cleared
    // TODO: improve logic
    //       - smarter decision which slot to clear (LRU or longest prompt?)
    //       - move slot to level 2 cache instead of removing?
    //       - instead of purging, try to store and resume later?
    // MAD-LAB DS4-Flash pipeline-streams (stage 2): scoped to stream.slots
    // -- purging a slot only helps if it frees KV space in the STREAM
    // that just failed to decode; a stream-B slot's KV lives in ctx_tgt2,
    // which does nothing for a stream-A retry (and vice versa) now that
    // the two streams have separate paged-KV pools.
    bool try_clear_idle_slots(server_stream & stream) {
        bool res = false;

        if (!params_base.kv_unified) {
            return res;
        }

        for (auto * slot_ptr : stream.slots) {
            auto & slot = *slot_ptr;
            if (slot.is_processing()) {
                continue;
            }

            if (slot.prompt.n_tokens() > 0) {
                SRV_WRN("purging slot %d with %zu tokens\n", slot.id, slot.prompt.tokens.size());

                slot.prompt_clear();

                res = true;

                // clear slots one by one
                break;
            }
        }

        return res;
    }

    std::vector<common_adapter_lora_info> construct_lora_list(const std::map<int, float> & config) const {
        std::vector<common_adapter_lora_info> output = params_base.lora_adapters; // copy
        for (size_t i = 0; i < output.size(); ++i) {
            auto it = config.find(i);
            if (it != config.end()) {
                output[i].scale = it->second;
            } else {
                output[i].scale = 0.0f;
            }
        }
        return output;
    }

    // per-request lora if given, otherwise the global config
    std::vector<common_adapter_lora_info> get_task_lora(const server_task & task) const {
        return task.params.lora.empty() ? params_base.lora_adapters : construct_lora_list(task.params.lora);
    }

    bool launch_slot_with_task(server_slot & slot, server_task && task) {
        if (!task.params.cache_prompt && slot.can_speculate() && slot.ctx_dft) {
            if (!llama_memory_seq_rm(llama_get_memory(slot.ctx_dft), slot.stream_slot_idx, -1, -1)) {
                GGML_ABORT("failed to reset draft sequence %d\n", slot.stream_slot_idx);
            }
            common_speculative_reset(slot.spec, slot.stream_slot_idx);
        }

        auto task_loras = get_task_lora(task);

        // the state can come from the prompt cache, so it is compared with its own lora config, not with the one of the last task
        if (!are_lora_equal(task_loras, slot.prompt.lora)) {
            // if lora has changed, check to see if the cache should be cleared
            if (lora_should_clear_cache(slot.prompt.lora, task_loras)) {
                SLT_TRC(slot, "clearing cache for lora change. %zu loras -> %zu loras\n", slot.prompt.lora.size(), task_loras.size());
                slot.prompt.clear();
            } else {
                SLT_TRC(slot, "keeping cache for alora. %zu target loras\n", task_loras.size());
            }
        }
        slot.lora = task_loras;

        // if using alora, make sure it's only a single one requested and active
        size_t alora_invocation_start = task.tokens.size();
        if (lora_all_alora(slot.lora)) {
            const auto & enabled_ids = lora_get_enabled_ids(slot.lora);
            // TODO: This will error out if a user requests two aloras, but only
            // provides the activation string for one. We could, instead search
            // for all requested alora activation strings and then either keep
            // only the last one, or reject if multiple are found.
            if (enabled_ids.size() != 1) {
                send_error(task, "Cannot run multiple aLoRAs in a single request", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            const auto & lora = slot.lora[enabled_ids[0]].ptr;

            // get the pointer and count for the invocation tokens
            const uint64_t      n_invocation_tokens = llama_adapter_get_alora_n_invocation_tokens(lora);
            const llama_token * invocation_tokens   = llama_adapter_get_alora_invocation_tokens  (lora);

            // scan backwards through the prompt tokens to find the last
            // occurrence of the invocation sequence
            int match_idx = static_cast<int>(n_invocation_tokens) - 1;
            for (int i = task.tokens.size() - 1; i >= 0; --i) {
                // the token in this position matches the next token to find in
                // the invocation sequence
                if (task.tokens[i] == invocation_tokens[match_idx]) {
                    // if it's a full match, we've found the start
                    if (match_idx == 0) {
                        alora_invocation_start = i;
                        break;
                    }
                    // otherwise, check the next token in the sequence
                    --match_idx;
                } else {
                    // no match in this position, so start looking over again
                    match_idx = static_cast<int>(n_invocation_tokens) - 1;
                }
            }

            // if the activation string is not found, disable the alora
            if (alora_invocation_start == task.tokens.size()) {
                SLT_DBG(slot, "alora %zu requested, but not found. deactivating\n", enabled_ids[0]);
                slot.lora[enabled_ids[0]].scale = 0.0f;
            } else {
                SLT_DBG(slot, "alora %zu activated starting at %zu\n", enabled_ids[0], alora_invocation_start);
                slot.alora_invocation_start = alora_invocation_start;
            }
        }

        slot.prompt.lora = slot.lora;

        if (!task.tokens.validate(slot.ctx_tgt)) { // MAD-LAB: this slot's own stream's context
            send_error(task, "Prompt contains invalid tokens", ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        SLT_DBG(slot, "launching slot : %s\n", safe_json_to_str(slot.to_json()).c_str());

        if (task.type == SERVER_TASK_TYPE_TTS) {
            GGML_ASSERT(has_cap_tts()); // should already checked in route handler
            if (!slot.tts.is_supported()) {
                slot.tts.ctx.init(ctx_tgt, slot.mctx);
            }
            // mtmd_helper always re-eval the whole prompt
            slot.prompt_clear();
            task.tts_inp.data.seq_id = slot.id;
            const int32_t ret = slot.tts.ctx.set_input(task.tts_inp.get());
            if (ret == 2) {
                send_error(task, "invalid TTS input: the model may not support \"speed\", \"loudness\", \"cfg_scale\" or \"flow_steps\", see the server log", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            if (ret != 0) {
                send_error(task, "failed to process TTS prompt", ERROR_TYPE_SERVER);
                return false;
            }
        }

        // realtime transcription: the rows come from the audio stream, the helper may bias some tokens
        if (task.type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            auto sparams = mtmd_audio_stream_params_default();
            sparams.prompt   = asr_prompt.data();
            sparams.n_prompt = asr_prompt.size();
            slot.audio_stream.reset(mtmd_audio_stream_init(mctx, sparams));
            if (!slot.audio_stream) {
                send_error(task, "failed to initialize the audio stream", ERROR_TYPE_SERVER);
                return false;
            }
            if (!asr_prompt.empty()) {
                for (const auto & b : mtmd_helper::audio_stream_logit_bias(mctx, model_tgt)) {
                    task.params.sampling.logit_bias.push_back(b);
                }
            }
        }

        // initialize samplers
        if (task.need_sampling()) {
            try {
                slot.smpl.reset(common_sampler_init(model_tgt, task.params.sampling));
            } catch (std::exception & e) {
                std::string err_msg = std::string("Failed to initialize samplers: ") + e.what();
                send_error(task, err_msg, ERROR_TYPE_INVALID_REQUEST);
                return false;
            }

            const bool need_pre_sample_logits = task.params.sampling.n_probs > 0 && !task.params.post_sampling_probs;

            bool use_backend_sampling = task.params.sampling.backend_sampling;

            // TODO: getting pre sampling logits is not yet supported with backend sampling
            use_backend_sampling &= !need_pre_sample_logits;

            // TODO: check verify if this actually works with TTS
            use_backend_sampling &= task.type != SERVER_TASK_TYPE_TTS;

            // TODO: tmp until backend sampling is fully implemented
            if (use_backend_sampling) {
                llama_set_sampler(slot.ctx_tgt, slot.stream_slot_idx, common_sampler_get(slot.smpl.get())); // MAD-LAB: stream-local seq id
            } else {
                llama_set_sampler(slot.ctx_tgt, slot.stream_slot_idx, nullptr); // MAD-LAB: stream-local seq id
            }

            SLT_INF(slot, "sampler chain: %s\n", common_sampler_print(slot.smpl.get()).c_str());
            SLT_TRC(slot, "sampler params: \n%s\n", task.params.sampling.print().c_str());

            {
                const auto * rbudget  = common_sampler_get_rbudget(slot.smpl.get());
                const auto   rb_state = common_reasoning_budget_get_state(rbudget);
                SLT_INF(slot, "reasoning budget: %s initial_state=%d budget_tokens=%d\n",
                        rbudget ? "active" : "inactive", (int)rb_state,
                        task.params.sampling.reasoning_budget_tokens);
            }

            if (spec && params_base.speculative.draft.sampling == COMMON_SPECULATIVE_DRAFT_SAMPLING_STOCHASTIC) {
                // derived from the request seed so a fixed seed reproduces the draft noise and the
                // accept/reject draws; xor keeps the stream apart from the target sampler's own
                const uint32_t seed = task.params.sampling.seed == LLAMA_DEFAULT_SEED
                    ? std::random_device{}()
                    : task.params.sampling.seed;
                slot.spec_accept_rng.seed(seed ^ 0x5DEECE66u);
                slot.spec_dspark_q.clear();
                slot.spec_replay_stoch = false;
                slot.spec_replay_reject = false;
            }

            if (spec && !common_speculative_get_synth_probs(spec.get()).empty()) {
                const uint32_t seed = task.params.sampling.seed == LLAMA_DEFAULT_SEED
                    ? std::random_device{}()
                    : task.params.sampling.seed;
                slot.spec_synth_rng.seed(seed);
            }
        } else {
            slot.smpl.reset();
        }

        ++slot.fp_epoch;
        // the per-request limit takes priority over the global one
        slot.n_predict_max = task.params.n_predict != -1 ? task.params.n_predict : params_base.n_predict;

        slot.task = std::make_unique<const server_task>(std::move(task));

        if (slot.task->type == SERVER_TASK_TYPE_TTS) {
            slot.state = SLOT_STATE_PROCESSING_PROMPT;
        } else {
            slot.state = slot.task->is_child()
                ? SLOT_STATE_WAIT_OTHER // wait for the parent to process prompt
                : SLOT_STATE_STARTED;
        }

        // no prompt, the rows come from the audio stream, which audio controls reach from now on
        if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            slot.prompt_clear();
            slot.init_sampler();
            slot.sampled = LLAMA_TOKEN_NULL;
            slot.i_batch = -1;
            slot.stats.update_prompt_start();
            slot.state = SLOT_STATE_GENERATING;
            send_partial_response(slot, {}, false, true);
        }

        // no prompt either, the session appends text and audio and asks for responses with its controls
        if (slot.task->type == SERVER_TASK_TYPE_REALTIME) {
            slot.rt = std::make_unique<server_realtime_slot>(ctx_tgt, mctx, slot.id, slot.n_ctx, slot.task->params.sampling,
                                                             queue_results, slot.task->id, slot.task->index);
            slot.prompt_clear();
            slot.stats.update_prompt_start();
            slot.state      = SLOT_STATE_GENERATING;
            slot.audio_wait = true;
            send_partial_response(slot, {}, false, true);
        }

        // reset server kill-switch counter
        // MAD-LAB DS4-Flash pipeline-streams (stage 2): resets THIS slot's
        // own stream's counter, not always stream_a.
        stream_for_slot(slot).n_empty_consecutive = 0;

        SLT_INF(slot, "processing task, is_child = %d\n", slot.task->is_child());
        return true;
    }

    bool process_token(completion_token_output & result, server_slot & slot) {
        // remember which tokens were sampled - used for repetition penalties during sampling
        const std::string token_str = result.text_to_send;
        slot.sampled = result.tok;

        SLT_DBG(slot, "token: id=%d '%s' rbudget_state=%d\n",
                (int)result.tok, token_str.c_str(),
                (int)common_reasoning_budget_get_state(common_sampler_get_rbudget(slot.smpl.get())));

        slot.generated.append(token_str, result.tok);
        if (slot.task->params.return_tokens) {
            slot.generated_tokens.push_back(result.tok);
        }
        slot.has_next_token = true;

        // check if there is incomplete UTF-8 character at the end
        bool incomplete = validate_utf8(slot.generated.text) < slot.generated.text.size();

        // search stop word and delete it
        if (!incomplete) {
            size_t pos = std::min(slot.n_sent_text, slot.generated.text.size());

            const std::string str_test = slot.generated.text.substr(pos);
            bool send_text = true;

            size_t stop_pos = slot.find_stopping_strings(str_test, token_str.size(), true);
            if (stop_pos != std::string::npos) {
                slot.generated.truncate(pos + stop_pos);
                pos = std::min(slot.n_sent_text, slot.generated.text.size());
            } else if (slot.has_next_token && !llama_vocab_is_eog(vocab, result.tok) ) {
                stop_pos = slot.find_stopping_strings(str_test, token_str.size(), false);
                send_text = stop_pos == std::string::npos;
            }

            // check if there is any token to predict
            if (send_text) {
                // no send the stop word in the response
                result.text_to_send = slot.generated.text.substr(pos, std::string::npos);
                slot.n_sent_text += result.text_to_send.size();
                // add the token to slot queue and cache
            } else {
                result.text_to_send = "";
            }

            slot.add_token(result);
            if (slot.task->params.stream) {
                send_partial_response(slot, result, false);
            }
        }

        if (incomplete) {
            slot.has_next_token = true;
        }

        // Proactive tiered cache eviction: when hot tier reaches 80% capacity,
        // back up oldest tokens to warm/cold so the read side can restore
        // them later. Works for all architectures including hybrids that
        // auto-disable ctx_shift (Qwen3.6, DeepSeek V4) — for those, this
        // is the ONLY path that populates mt::'s warm + cold tiers
        // (otherwise the seq_rm-time backup hook never fires).
        //
        // **Threshold capacity**: use the physical attention cache cell
        // count, NOT slot.n_ctx. For hybrid models (Qwen3.6, DeepSeek V4)
        // the attention KV cache is sized for a sliding window — much
        // smaller than the user-facing context (recurrent layers carry
        // the long context). Comparing against slot.n_ctx makes the
        // trigger fire too late and the inner cache 500s with "failed
        // to find free space in the KV cache" before we ever get a
        // chance to evict.
        if (params_base.kv_tiered_enabled) {
            const int n_tokens = slot.prompt.n_tokens();

            auto * mt_tier = dynamic_cast<mt::llama_memory_tiered *>(llama_get_memory(slot.ctx_tgt)); // MAD-LAB: this slot's own stream's context
            uint32_t cap = (uint32_t)slot.n_ctx;
            if (mt_tier) {
                const uint32_t phys = mt_tier->physical_attn_cells();
                if (phys > 0) cap = phys;
            }

            const int evict_threshold = (int)(cap * 0.80f);

            // If the slot was truncated (new task with no shared prefix
            // wipes the inner cache via memory_seq_rm), kv_evict_through
            // is stale — it points past the now-much-smaller live cache.
            // Reset to start eviction from scratch on this fresh slot.
            // Self-heals without having to instrument every memory_seq_rm
            // site in the server.
            if ((int)slot.kv_evict_through > n_tokens) {
                slot.kv_evict_through = 0;
            }

            // Live-in-hot count = total positions minus what we've already
            // backed up. Without subtracting, the trigger keeps firing on
            // every step once n_tokens passes the threshold but does nothing
            // (the [0, n_evict) range is already in warm) and the inner
            // cache overflows on long generations.
            const int n_live_hot = n_tokens - (int)slot.kv_evict_through;
            if (n_live_hot >= evict_threshold) {
                const int n_evict = std::max(1, (int)(cap * 0.20f));

                if (mt_tier) {
                    // Eviction window starts at the cursor — the next
                    // not-yet-backed-up positions. Cursor advances by the
                    // RANGE WIDTH on success, NOT the count of positions
                    // returned. For the position-keyed path these match;
                    // for the paged-blocks path they don't (block-aligned
                    // backups can return fewer positions than the
                    // requested range when n_evict isn't a multiple of
                    // block_size). Advancing by range width keeps
                    // subsequent triggers from re-asking for partial
                    // ranges that already got a block-rounded sweep.
                    // (If backup returns 0, we DO NOT advance — that
                    // means total failure and we want the next trigger
                    // to retry the same range.)
                    const llama_pos p0 = slot.kv_evict_through;
                    const llama_pos p1 = p0 + (llama_pos)n_evict;
                    const uint32_t backed_up = mt_tier->backup_proactive(
                        slot.stream_slot_idx, p0, p1); // MAD-LAB: stream-local seq id
                    if (backed_up > 0) {
                        // Semantic fingerprint: embed the detokenized chunk
                        // so a future query (likely a separate request with
                        // no shared prefix) can find this chunk via cosine
                        // similarity and prefetch it back to hot before
                        // attention runs. Mirrors the context-shift-time
                        // fingerprinting; only fires when --kv-tier-semantic-index
                        // is set and the chunk isn't multimodal.
                        //
                        // MAD-122: under --kv-tier-paged-blocks the helper
                        // emits one fingerprint per logical block instead of
                        // one for the whole chunk, so query-time prefetch can
                        // score at block granularity.
                        if (!params_base.kv_semantic_index.empty() && !slot.prompt.tokens.has_mtmd) {
                            const auto & toks = slot.prompt.tokens.get_text_tokens();
                            llama_kv_cache_paged * paged_cache = params_base.kv_tier_paged_blocks
                                ? mt_get_paged_cache(llama_get_memory(slot.ctx_tgt)) : nullptr; // MAD-LAB
                            const int n_fp = mt_record_fingerprints_for_range(
                                mt_tier, paged_cache, slot.ctx_tgt, slot.stream_slot_idx, toks, p0, p1, // MAD-LAB: stream-local seq id
                                (uint32_t) params_base.kv_tier_paged_block_size);
                            if (n_fp > 0) {
                                SLT_INF(slot, "tier semantic: %d %s fingerprint(s) [%d,%d) for proactive backup\n",
                                        n_fp,
                                        paged_cache ? "paged-block" : "chunk",
                                        p0, p1);
                            }
                        }
                        // Advance to the requested range end, not the count
                        // of positions actually backed up. See the comment
                        // above this branch — block-aligned paged backups
                        // can return fewer positions than requested when
                        // n_evict isn't a clean multiple of block_size.
                        slot.kv_evict_through = p1;
                        SLT_DBG(slot, "proactive mt:: backup: %u/%d positions [%d,%d) at %d live / %u hot capacity\\n",
                                backed_up, n_evict, p0, p1, n_live_hot, cap);
                    }
                }
            }
        }

        // if context shifting is disabled, make sure that we don't run out of context
        if (!params_base.ctx_shift && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
            slot.truncated      = true;
            slot.stop           = STOP_TYPE_LIMIT;
            slot.has_next_token = false;

            // MAD-128: clear log when paged hits the limit — the operator
            // needs to know this is a "resubmit and rely on prompt cache"
            // situation, not a hard failure. SLT_INF (not DBG) so it lands
            // in the default log level.
            if (params_base.kv_tier_paged_blocks) {
                SLT_INF(slot, "paged: hit n_ctx limit (n_tokens=%d, n_ctx=%d) — "
                        "stopping slot. Client should re-submit as a fresh "
                        "request; the prompt cache + semantic prefetch will "
                        "recover the prefix.\n",
                        slot.prompt.n_tokens(), slot.n_ctx);
            } else {
                SLT_DBG(slot, "stopped due to running out of context capacity, prompt.n_tokens() = %d, task.n_tokens = %d, n_gen = %d, n_ctx = %d\n",
                        slot.prompt.n_tokens(), slot.task->n_tokens(), (int) slot.stats.n_gen, slot.n_ctx);
            }
        }

        // check the limits
        if (slot.stats.n_gen > 0 && slot.has_next_token && !slot.has_budget()) {
            slot.stop           = STOP_TYPE_LIMIT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped by limit, n_gen = %d, n_predict = %d\n", (int) slot.stats.n_gen, slot.task->params.n_predict);
        }

        if (slot.has_new_line) {
            // require that each new line has a whitespace prefix (i.e. indentation) of at least slot.params.n_indent
            if (slot.task->params.n_indent > 0) {
                // check the current indentation
                // TODO: improve by not doing it more than once for each new line
                if (slot.last_nl_pos > 0) {
                    size_t pos = slot.last_nl_pos;

                    int n_indent = 0;
                    while (pos < slot.generated.text.size() && (slot.generated.text[pos] == ' ' || slot.generated.text[pos] == '\t')) {
                        n_indent++;
                        pos++;
                    }

                    if (pos < slot.generated.text.size() && n_indent < slot.task->params.n_indent) {
                        slot.stop           = STOP_TYPE_LIMIT;
                        slot.has_next_token = false;

                        // cut the last line
                        slot.generated.truncate(pos);

                        SLT_DBG(slot, "stopped by indentation limit, n_gen = %d, n_indent = %d\n", (int) slot.stats.n_gen, n_indent);
                    }
                }

                // find the next new line
                {
                    const size_t pos = slot.generated.text.find('\n', slot.last_nl_pos);

                    if (pos != std::string::npos) {
                        slot.last_nl_pos = pos + 1;
                    }
                }
            }
        }

        // check if there is a new line in the generated text
        if (result.text_to_send.find('\n') != std::string::npos) {
            slot.has_new_line = true;

            // if we have seen a new line, we stop after a certain time limit, but only upon another new line
            if (slot.task->params.t_max_predict_ms > 0 && slot.stats.t_gen_ms() > slot.task->params.t_max_predict_ms) {
                slot.stop           = STOP_TYPE_LIMIT;
                slot.has_next_token = false;

                SLT_DBG(slot, "stopped by time limit, n_gen = %d, t_max_predict_ms = %d ms\n", (int) slot.stats.n_gen, (int) slot.task->params.t_max_predict_ms);
            }
        }

        if (llama_vocab_is_eog(vocab, result.tok)) {
            slot.stop           = STOP_TYPE_EOS;
            slot.has_next_token = false;

            SLT_DBG(slot, "%s", "stopped by EOS\n");
        }

        SLT_DBG(slot, "n_gen = %d, n_remaining = %d, next token: %5d '%s'\n", (int) slot.stats.n_gen, slot.n_remaining(), result.tok, token_str.c_str());

        return slot.has_next_token; // continue
    }

    void populate_token_probs(const server_slot & slot, completion_token_output & result, bool post_sampling, bool special, int idx) const {
        const size_t n_probs_request = slot.task->params.sampling.n_probs;

        if (post_sampling) {
            const auto * cur_p = common_sampler_get_candidates(slot.smpl.get(), true);
            const size_t max_probs = cur_p->size;
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                if (cur_p->data[i].id == result.tok) {
                    result.prob = cur_p->data[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                // Some samplers do return 0.0 probabilities, others don't.
                // Filter 0.0 probailities, to ensure the behavior is consistent.
                if (cur_p->data[i].p == 0.0) {
                    break;
                }

                result.probs.push_back({
                    cur_p->data[i].id,
                    common_token_to_piece(slot.ctx_tgt, cur_p->data[i].id, special), // MAD-LAB
                    cur_p->data[i].p
                });
            }
        } else {
            std::vector<llama_token_data> cur = get_token_probabilities(slot.ctx_tgt, idx, n_probs_request); // MAD-LAB
            const size_t max_probs = cur.size();
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                // set probability for sampled token
                if (cur[i].id == result.tok) {
                    result.prob = cur[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                result.probs.push_back({
                    cur[i].id,
                    common_token_to_piece(slot.ctx_tgt, cur[i].id, special), // MAD-LAB
                    cur[i].p
                });
            }
        }
    }

    void send_error(const server_task & task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(task.id, error, type);
    }

    void send_error(const server_slot & slot, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(slot.task->id, error, type, slot.task->n_tokens(), slot.n_ctx);
    }

    void send_error(const int id_task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER, const int32_t n_prompt_tokens = 0, const int32_t n_ctx = 0) {
        SRV_ERR("task id = %d, error: %s\n", id_task, error.c_str());

        if (type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
            GGML_ASSERT(n_ctx > 0 && n_prompt_tokens > 0);
        }

        auto res = std::make_unique<server_task_result_error>();
        res->id              = id_task;
        res->err_type        = type;
        res->err_msg         = error;
        res->n_prompt_tokens = n_prompt_tokens;
        res->n_ctx           = n_ctx;

        send_result(std::move(res));
    }

    void send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress, bool is_begin = false) {
        auto res = std::make_unique<server_task_result_cmpl_partial>();

        res->id    = slot.task->id;
        res->index = slot.task->index;

        if (is_progress) {
            res->is_progress        = true;
            res->progress.total     = slot.task->n_tokens();
            res->progress.cache     = slot.stats.n_prompt_cached;
            res->progress.processed = slot.prompt.tokens.size();
            res->progress.time_ms   = slot.stats.t_elapsed_us() / 1000;
        }
        if (is_begin) {
            res->is_begin = true;
        } else {
            res->content = slot.generated.substr(slot.n_sent_text - tkn.text_to_send.size(), tkn.text_to_send.size());
            res->tokens.assign(1, tkn.tok);
        }

        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            res->prob_output = tkn; // copy the token probs
        }

        // populate timings if this is final response or timings_per_token is enabled
        if (slot.stop != STOP_TYPE_NONE || slot.task->params.timings_per_token) {
            res->stats = slot.stats;
        }

        send_result(std::move(res));
    }

    void send_tts_result(server_slot & slot, int32_t sample_rate, const char * data, size_t data_len, bool final) {
        auto res = std::make_unique<server_task_result_tts>();

        res->id          = slot.task->id;
        res->index       = slot.task->index;
        res->sample_rate = sample_rate;
        res->audio.assign(data, data_len);
        res->final       = final;

        send_result(std::move(res));
    }

    void send_final_response(server_slot & slot) {
        auto res = std::make_unique<server_task_result_cmpl_final>();

        res->id      = slot.task->id;
        res->id_slot = slot.id;

        res->index = slot.task->index;

        // keep copy of last generated text for debugging purposes
        if (slots_debug) {
            slot.debug_generated_text = slot.generated.text;
        }

        // in stream mode, content and tokens are already in last partial chunk
        if (slot.task->params.stream) {
            res->content     = {};
            res->tokens      = llama_tokens{};
        } else {
            res->content     = std::move(slot.generated);
            res->tokens      = std::move(slot.generated_tokens);
        }
        res->stats           = slot.stats;
        res->prompt          = slot.task->tokens.detokenize(slot.ctx_tgt, true); // MAD-LAB: this slot's own stream context
        res->response_fields = std::move(slot.task->params.response_fields);

        res->truncated             = slot.truncated;
        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->n_tokens_cached       = slot.prompt.n_tokens();
        res->has_new_line          = slot.has_new_line;
        res->stopping_word         = slot.stopping_word;
        res->stop                  = slot.stop;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->stream            = slot.task->params.stream;
        res->include_usage     = slot.task->params.include_usage;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            if (!slot.task->params.stream && slot.stop == STOP_TYPE_WORD) {
                const llama_tokens stop_word_toks = common_tokenize(slot.ctx_tgt, slot.stopping_word, false); // MAD-LAB

                size_t safe_offset = std::min(slot.generated_token_probs.size(), stop_word_toks.size());
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end() - safe_offset);
            } else {
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end());
            }
        }

        res->generation_params = slot.task->params; // copy the parameters

        send_result(std::move(res));
    }

    void send_embedding(const server_slot & slot, const llama_batch & batch) {
        auto res = std::make_unique<server_task_result_embd>();
        res->id        = slot.task->id;
        res->index     = slot.task->index;
        res->n_tokens  = slot.task->n_tokens();
        res->res_type  = slot.task->params.res_type;

        const int n_embd_out = llama_model_n_embd_out(model_tgt);

        std::vector<float> embd_res(n_embd_out, 0.0f);

        for (int i = 0; i < batch.n_tokens; ++i) {
            if (!batch.logits[i] || batch.seq_id[i][0] != slot.stream_slot_idx) {
                continue;
            }

            const float * embd = nullptr;
            if (llama_pooling_type(slot.ctx_tgt) == LLAMA_POOLING_TYPE_NONE) {
                embd = llama_get_embeddings_ith(slot.ctx_tgt, i);
            } else {
                embd = llama_get_embeddings_seq(slot.ctx_tgt, batch.seq_id[i][0]);
            }

            if (embd == nullptr) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.token[i], batch.seq_id[i][0]);

                res->embedding.push_back(std::vector<float>(n_embd_out, 0.0f));
                continue;
            }

            // normalize only when there is pooling
            if (llama_pooling_type(slot.ctx_tgt) != LLAMA_POOLING_TYPE_NONE) {
                common_embd_normalize(embd, embd_res.data(), n_embd_out, slot.task->params.embd_normalize);
                res->embedding.push_back(embd_res);
                break;
            }

            res->embedding.emplace_back(embd, embd + n_embd_out);
        }

        SLT_DBG(slot, "%s", "sending embeddings\n");

        send_result(std::move(res));
    }

    void send_decision(const server_slot & slot, const llama_batch & batch, int32_t i_batch) {
        auto res = std::make_unique<server_task_result_decision>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        const auto & decision = slot.task->decision;

        if (decision.pooled) {
            const float * embd = llama_get_embeddings_seq(slot.ctx_tgt, slot.id);
            if (embd == nullptr) {
                send_error(slot, "failed to get the class scores", ERROR_TYPE_SERVER);
                return;
            }
            res->scores.assign(embd, embd + llama_model_n_embd_out(model_tgt));
        } else if (!decision.labels.empty()) {
            const int32_t n_vocab = llama_vocab_n_tokens(vocab);
            const size_t  n_out   = decision.label_groups.empty() ? decision.labels.size() : decision.label_groups.size();
            GGML_ASSERT(decision.label_pos.empty() || decision.label_pos.size() == n_out);
            size_t i = 0;
            for (size_t o = 0; o < n_out; o++) {
                const int32_t i_out  = decision.label_pos.empty() ? i_batch : i_batch - (slot.task->n_tokens() - 1 - decision.label_pos[o]);
                const float * logits = llama_get_logits_ith(slot.ctx_tgt, i_out);
                if (logits == nullptr) {
                    send_error(slot, "failed to get logits", ERROR_TYPE_SERVER);
                    return;
                }
                const size_t n = decision.label_groups.empty() ? 1 : decision.label_groups[o];
                GGML_ASSERT(n > 0 && i + n <= decision.labels.size());
                float score = -INFINITY;
                for (size_t j = i; j < i + n; j++) {
                    GGML_ASSERT(decision.labels[j] >= 0 && decision.labels[j] < n_vocab);
                    score = std::max(score, logits[decision.labels[j]]);
                }
                res->scores.push_back(score);
                i += n;
            }
        } else {
            // the outputs of this slot in this batch are the last tokens of the prompt
            std::vector<int32_t> idx;
            for (int i = 0; i < batch.n_tokens; ++i) {
                if (batch.logits[i] && batch.seq_id[i][0] == slot.stream_slot_idx) {
                    idx.push_back(i);
                }
            }
            const int32_t pos_first = slot.prompt.n_tokens() - (int32_t) idx.size();
            auto get_embd = [&](int32_t pos) -> const float * {
                const int32_t i = pos - pos_first;
                return i >= 0 && i < (int32_t) idx.size() ? llama_get_embeddings_ith(slot.ctx_tgt, idx[i]) : nullptr;
            };

            // joint head (decision model): the scores are the first rows
            for (int32_t i = 0; i < decision.n_scores; i++) {
                const float * embd = i < (int32_t) idx.size() ? llama_get_embeddings_ith(slot.ctx_tgt, idx[i]) : nullptr;
                if (embd == nullptr) {
                    send_error(slot, "failed to get embeddings", ERROR_TYPE_SERVER);
                    return;
                }
                res->scores.push_back(embd[0]);
            }

            const int32_t n_embd_out = llama_model_n_embd_out(model_tgt);
            const int32_t n_pointer  = n_embd_out / 2;
            const float * embd_q = decision.pointer >= 0 ? get_embd(decision.pointer) : nullptr;
            GGML_ASSERT(decision.column >= 0 && decision.column < n_embd_out);

            for (const int32_t marker : decision.markers) {
                const float * embd = get_embd(marker);
                if (embd == nullptr || (decision.pointer >= 0 && embd_q == nullptr)) {
                    send_error(slot, "failed to get embeddings, the question and its options must fit in one batch", ERROR_TYPE_SERVER);
                    return;
                }
                if (decision.pointer < 0) {
                    res->scores.push_back(embd[decision.column]);
                    continue;
                }
                float dot = 0.0f;
                for (int32_t i = 0; i < n_pointer; i++) {
                    dot += embd_q[i] * embd[n_pointer + i];
                }
                res->scores.push_back(dot / sqrtf((float) n_pointer));
            }
        }

        SLT_DBG(slot, "%s", "sending decision result\n");

        send_result(std::move(res));
    }

    void send_rerank(const server_slot & slot, const llama_batch & batch) {
        auto res = std::make_unique<server_task_result_rerank>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        for (int i = 0; i < batch.n_tokens; ++i) {
            if (!batch.logits[i] || batch.seq_id[i][0] != slot.stream_slot_idx) {
                continue;
            }

            const float * embd = llama_get_embeddings_seq(slot.ctx_tgt, batch.seq_id[i][0]); // MAD-LAB
            if (embd == NULL) {
                embd = llama_get_embeddings_ith(slot.ctx_tgt, i); // MAD-LAB
            }

            if (embd == NULL) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.token[i], batch.seq_id[i][0]);

                res->score = -1e6;
                continue;
            }

            res->score = embd[0];
        }

        SLT_DBG(slot, "sending rerank result, res.score = %f\n", res->score);

        send_result(std::move(res));
    }

    //
    // Functions to process the task
    //

    // tokenize the input if it's set by CLI, return false on error
    bool tokenize_cli_input(server_task & task) {
        try {
            auto & prompt = task.cli_prompt;
            if (mctx != nullptr) {
                task.tokens = process_mtmd_prompt(mctx, prompt, task.cli_files, init_opt);
            } else {
                task.tokens = std::move(tokenize_input_prompts(vocab, mctx, prompt, true, true, init_opt)[0]);
            }
            task.cli_prompt.clear();
            task.cli_files.clear();
        } catch (const std::exception & e) {
            send_error(task, std::string("Failed to format input: ") + e.what(), ERROR_TYPE_INVALID_REQUEST);
            return false;
        }
        return true;
    }

    std::vector<server_slot *> get_free_slots(size_t n_slots_needed, int exclude_id_slot) {
        std::vector<server_slot *> free_slots;
        for (auto & slot : slots) {
            if (!slot.is_processing() && slot.id != exclude_id_slot) {
                free_slots.push_back(&slot);
            }
        }

        std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot * a, const server_slot * b) {
            if ((a->prompt.n_tokens() == 0) != (b->prompt.n_tokens() == 0)) {
                return a->prompt.n_tokens() == 0;
            }
            return a->t_last_used < b->t_last_used;
        });

        free_slots.resize(std::min(free_slots.size(), n_slots_needed));

        return free_slots;
    }

    // launch multiple slots for parent + child tasks
    bool launch_slots_with_parent_task(server_slot & parent_slot, std::vector<server_slot *> & child_slots, server_task && parent_task) {
        GGML_ASSERT(!parent_slot.is_processing());
        GGML_ASSERT(parent_task.is_parent());
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());

        int id_parent = parent_task.id;

        SRV_TRC("launching slots for parent task id_task = %d with %zu child tasks\n", id_parent, parent_task.child_tasks.size());

        // to be called in case of failure to release all launched slots
        auto release_slots = [this, id_parent]() {
            for (auto & slot : slots) {
                if (slot.is_processing() && (
                        slot.task->id == id_parent ||
                        slot.task->id_parent == id_parent
                )) {
                    slot.release();
                }
            }
        };

        // launch all child tasks first
        size_t idx = 0;
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());
        for (auto * slot : child_slots) {
            // keep the state that the child task is about to overwrite
            if (prompt_cache && slot->prompt_save(*prompt_cache)) {
                prompt_cache->update();
            }

            int id_child = parent_task.child_tasks[idx].id;
            if (!launch_slot_with_task(*slot, std::move(parent_task.child_tasks[idx]))) {
                SRV_ERR("failed to launch slot with child task, id_task = %d\n", id_child);
                release_slots();
                return false;
            }
            idx++;
        }

        // finally, launch the parent task
        if (!launch_slot_with_task(parent_slot, std::move(parent_task))) {
            SRV_ERR("failed to launch slot with task, id_task = %d\n", id_parent);
            release_slots();
            return false;
        }

        return true;
    }

    // n_tokens_cur: the number of tokens added to the batch for the current slot
    // wp_pp_stats: non-null only when the caller wants this checkpoint's
    // capture drain folded into a WP_SPEC_PREFILL_STATS per-prompt total
    // (bucket d1) -- see the caller in pre_decode(), which already has its
    // stream's wp_pp_stats in scope; kept as a plain out-param rather than
    // threading server_stream through here, per the no-server_stream-needed
    // note below.
    //
    // ctx_dft_seq_rm_type: the caller's (pre_decode's) precomputed
    // common_context_can_seq_rm(ctx_dft) classification for this slot's
    // draft context. Passed in rather than recomputed here because
    // common_context_can_seq_rm() decodes a probe batch and clears the
    // memory -- it is an init-time-only call (see server_context_impl::init()),
    // never something to run per checkpoint.
    // MAD-LAB: DFlash is the only draft type configured
    bool spec_dflash_only() const {
        // the types list keeps its default NONE entry when --spec-type adds one (e.g. {NONE, DFLASH})
        bool any_dflash = false;
        for (const common_speculative_type t : params_base.speculative.types) {
            if (t == COMMON_SPECULATIVE_TYPE_NONE) {
                continue;
            }
            if (t != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) {
                return false;
            }
            any_dflash = true;
        }
        return any_dflash;
    }

    // MAD-LAB: prompt checkpoint at (prompt end - 4), read from the GDN rollback snapshot
    // written by the batch that decoded the whole prompt (see snap_ckpt_* in server_slot).
    void create_snapshot_checkpoint(server_slot & slot, common_context_seq_rm_type ctx_dft_seq_rm_type) {
        const llama_memory_t mem  = llama_get_memory(slot.ctx_tgt);
        const llama_seq_id seq_id = slot.stream_slot_idx;
        const int64_t n_last      = 4;

        const llama_pos pos_min = llama_memory_seq_pos_min(mem, seq_id);
        const llama_pos pos_max = llama_memory_seq_pos_max(mem, seq_id) - (llama_pos) n_last;

        if (!llama_memory_rs_view_set(mem, seq_id, (uint32_t) n_last)) {
            SLT_WRN(slot, "%s", "snapshot checkpoint skipped: no recurrent rollback view\n");
            return;
        }

        // the view must be dropped even if the capture throws
        struct view_guard {
            llama_memory_t mem;
            llama_seq_id   seq_id;
            ~view_guard() { llama_memory_rs_view_clear(mem, seq_id); }
        } guard { mem, seq_id };

        create_checkpoint(slot, n_last, pos_min, pos_max, ctx_dft_seq_rm_type);
    }

    void create_checkpoint(server_slot & slot, const int64_t n_tokens_cur, llama_pos pos_min, llama_pos pos_max,
                            common_context_seq_rm_type ctx_dft_seq_rm_type,
                            wp_spec_prefill_stats_state * wp_pp_stats = nullptr) {
        wp_ss_timer t_ckpt(&wp_step_stats().tick_sub.ckpt_ns, &wp_step_stats().tick_sub.n_ckpt);
        if (g_tgt_state_unsupported.load()) {
            return;
        }
        const int id_task = slot.task->id;

        // MAD-LAB: under LLAMA_GDN_REPLAY a draft rejected by the last verify leaves a rollback that only the
        // next ubatch applies, so the state at this position does not exist yet; skip rather than abort
        if (llama_memory_rs_pending(llama_get_memory(slot.ctx_tgt), slot.stream_slot_idx)) {
            SLT_INF(slot, "checkpoint skipped at n_tokens = %" PRId64 ": recurrent rollback pending\n",
                    (int64_t) slot.prompt.n_tokens() - n_tokens_cur);
            return;
        }

        // evict checkpoints within min-step of a previous checkpoint, unless they were
        // created by the current task
        // only when the list is full, otherwise short prompts keep just the oldest checkpoint
        int64_t last = -1;
        for (auto it = slot.prompt.checkpoints.begin();
                slot.prompt.checkpoints.size() + 1 >= (size_t) params_base.n_ctx_checkpoints &&
                it != slot.prompt.checkpoints.end(); ) {
            const auto & cur = **it;
            if (cur.id_task != id_task && last >= 0 && cur.n_tokens <= last + params_base.checkpoint_min_step) {
                SLT_TRC(slot, "erasing context checkpoint too close to an earlier one (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                        cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

                it = slot.prompt.checkpoints.erase(it);
                continue;
            }

            last = cur.n_tokens;
            ++it;
        }

        while (slot.prompt.checkpoints.size() >= (size_t) params_base.n_ctx_checkpoints) {
            // make room for the new checkpoint, if needed
            const auto & cur = *slot.prompt.checkpoints.front();

            SLT_WRN(slot, "erasing old context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                    cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

            slot.prompt.checkpoints.erase(slot.prompt.checkpoints.begin());
        }

        // replace an existing checkpoint at the same n_tokens instead of appending a duplicate
        {
            const int64_t n_tokens_new = slot.prompt.n_tokens() - n_tokens_cur;
            for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end(); ) {
                if ((*it)->n_tokens == n_tokens_new) {
                    SLT_TRC(slot, "superseding context checkpoint at n_tokens = %" PRId64 "\n", (*it)->n_tokens);
                    it = slot.prompt.checkpoints.erase(it);
                } else {
                    ++it;
                }
            }
        }

        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        auto & cur = *ckpt;

        cur.id_task = id_task;

        // [TAG_CHECKPOINTS_FIX_POS_MIN]
        // TODO: here we incorrectly deterimne that the saved checkpoint data covers the [pos_min, pos_max] range
        //       this is not true for SWA models: https://github.com/ggml-org/llama.cpp/pull/24411#issuecomment-4677983225
        cur.update_pos(slot.prompt.n_tokens() - n_tokens_cur, pos_min, pos_max);

        // MAD-LAB DS4-Flash pipeline-streams: create_checkpoint() isn't
        // parameterized by server_stream (it doesn't need to be) -- slot.
        // ctx_tgt/ctx_dft/spec are already this slot's own stream's context
        // (wired at slot construction in init(), see the earlier
        // pipeline-streams slot-split work), which for any slot in
        // stream.slots is by construction the same pointer as
        // stream.ctx_tgt/ctx_dft/spec. Using the per-slot fields here avoids
        // adding a parameter to a function whose only per-tick input is
        // already the slot.
        // State capture has to see a quiesced device, so llama_state_seq_get_data_ext()
        // implicitly drains whatever compute is still in flight. Draining first, on its
        // own clock, keeps that GPU time out of the copy figure -- otherwise the
        // checkpoint gets blamed for the tail of the ubatch that preceded it.
        const int64_t t_ckpt_0 = ggml_time_us();
        llama_synchronize(slot.ctx_tgt);
        const int64_t t_ckpt_sync = ggml_time_us();

        if (wp_pp_stats != nullptr && wp_pp_stats->active) {
            wp_pp_stats->d1_checkpoint_ns += (uint64_t) (t_ckpt_sync - t_ckpt_0) * 1000;
        }

        cur.update_tgt(slot.ctx_tgt, slot.stream_slot_idx, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY); // MAD-LAB: stream-local seq id
        if (cur.data_tgt.empty()) {
            // zero-size target state: no checkpoint, and no further attempts this run
            g_tgt_state_unsupported.store(true);
            SLT_WRN(slot, "%s", "target state is not serializable (size 0): context checkpoints disabled\n");
            return;
        }
        const int64_t t_ckpt_tgt = ggml_time_us();

        // MAD-LAB fix (draft-paged-holes-0912): draft-mtp's single-head pipeline
        // (common/speculative.cpp's pipeline_pending/capture_pending/resolve_pending,
        // driven from process()'s is_prefill_chunk path) defers part of the PRIOR
        // prefill chunk's ctx_dft catch-up decode() by one process() call, so that
        // it can overlap with the caller's already-issued ctx_tgt decode for the
        // CURRENT chunk. cur.pos_max above was just read from ctx_tgt, which is
        // always fully caught up (llama_decode(ctx_tgt, ...) precedes every
        // process() call -- see server-context.cpp decode()/pre_decode()). But
        // if a chunk is still pending at this point, ctx_dft's *actual* KV only
        // reaches the end of the chunk before that -- one whole deferred chunk
        // short of cur.pos_max. update_dft() below would silently snapshot that
        // shorter state under the longer pos_max/n_tokens recorded above.
        //
        // A later restore of this checkpoint (the prefix-reuse path at
        // server-context.cpp ~5571, or a context-shift/rollback restore) trusts
        // pos_max/n_tokens to size how much of ctx_dft is valid and skips
        // re-decoding that range. Since the draft's paged block-table row only
        // has physical blocks for what update_dft() actually captured, the
        // skipped range is left with its default -1 ("not resident") entries --
        // now sitting INSIDE what the server believes is live prefix. That is
        // the paged-cache draft-context hole this fixes at its source: flush the
        // pending chunk into ctx_dft first, so update_dft() captures a state that
        // truly reaches cur.pos_max and no gap can be recorded in the first
        // place. (The kernel-side negative-block-table guard in
        // aiter-integration/kernels/unified_attention.py is kept as
        // belt-and-braces for any hole from an as-yet-unidentified source; this
        // is the fix for the one that measurement traced to this checkpoint
        // path.) No-op (single llama_memory_seq_rm-guarded early return) for any
        // spec impl that doesn't defer work: chain_heads/is_mem_shared configs
        // never set pipeline_pending, so flush_pending() is a no-op for them.
        if (slot.can_speculate()) {
            if (!common_speculative_flush_prefill(slot.spec)) {
                SLT_ERR(slot, "%s", "failed to flush pending speculative prefill state before checkpoint\n");
                throw std::runtime_error("failed to flush pending speculative prefill state before checkpoint");
            }
        }

        // Only capture ctx_dft's state when its memory cannot be rolled back with a
        // plain partial seq_rm (COMMON_CONTEXT_SEQ_RM_TYPE_FULL: e.g. a recurrent/hybrid
        // draft memory whose history is gone after any seq_rm). For a pure-attention
        // draft context (DFlash: LLM_ARCH_DFLASH is not in llm_arch_is_hybrid/is_recurrent,
        // so common_context_can_seq_rm(ctx_dft) reports PART), the restore path already
        // rolls ctx_dft back correctly via slot.mem.seq_rm(..., p0, -1) below (server-context.cpp,
        // the "truncate any tokens that are beyond n_past" block) -- capturing and later
        // restoring the entire draft KV here is dead weight. This mirrors the gate the
        // per-draft-step speculative checkpoint already applies (use_ckpt_dft_full above,
        // in the "make checkpoints if needed" iterate()). Neither llama_kv_cache::state_write
        // nor llama_kv_cache_paged::state_write honour LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY
        // (they ignore `flags` outright -- only the *_iswa caches filter on it), so without
        // this gate update_dft() below unconditionally serializes ctx_dft's full KV every
        // checkpoint regardless of the flag.
        if (ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
            cur.update_dft(slot.ctx_dft, slot.stream_slot_idx, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY); // MAD-LAB: stream-local seq id
        } else {
            cur.clear_dft();
        }
        // stash the draft's speculative state with the checkpoint
        common_speculative_get_state(slot.spec, slot.stream_slot_idx, cur.data_spec); // MAD-LAB: stream-local seq id (spec's dparams sized per-stream)
        const int64_t t_ckpt_end = ggml_time_us();

        const double ms_sync = (t_ckpt_sync - t_ckpt_0)   / 1000.0;
        const double ms_tgt  = (t_ckpt_tgt  - t_ckpt_sync) / 1000.0;
        const double ms_rest = (t_ckpt_end  - t_ckpt_tgt)  / 1000.0;
        const double mib_tgt = (double) cur.data_tgt.size() / 1024 / 1024;

        SLT_INF(slot,
                "checkpoint timing: drain = %.2f ms, tgt capture = %.2f ms (%.3f MiB, %.0f MiB/s), dft+spec = %.2f ms, total = %.2f ms\n",
                ms_sync, ms_tgt, mib_tgt, ms_tgt > 0.0 ? mib_tgt / (ms_tgt / 1000.0) : 0.0, ms_rest,
                (t_ckpt_end - t_ckpt_0) / 1000.0);

        // A checkpoint's tgt capture is normally ~180 ms; an outlier this
        // large is exactly the shape of symptom a stuck TP allreduce could
        // produce underneath it (the capture blocks on device sync). Dump
        // the AR pipeline's host-side state alongside the slow capture so a
        // postmortem doesn't have to guess whether an AR was already wedged
        // at this point. PRINT-ONLY: no behaviour here depends on the dump.
        if (ms_tgt > 2000.0) {
            if (ggml_backend_cuda_ar_dump_state != nullptr) {
                ggml_backend_cuda_ar_dump_state("slow-checkpoint");
            } else {
                SLT_WRN(slot,
                        "slow checkpoint tgt capture (%.2f ms) but no CUDA/HIP AR pipeline is linked into this "
                        "build; cannot dump AR state\n",
                        ms_tgt);
            }
        }

        slot.prompt.checkpoints.push_back(std::move(ckpt));

        SLT_TRC(slot,
                "created context checkpoint %d of %d (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                (int) slot.prompt.checkpoints.size(), params_base.n_ctx_checkpoints, cur.pos_min,
                cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);
    }

    // checkpoints are appended to the slot save file, after the llama state payload
    // they cannot be recreated from the final state alone (a recurrent state cannot be rewound)
    static constexpr uint32_t SLOT_CKPT_MAGIC   = 0x504b4353; // "SCKP"
    static constexpr uint32_t SLOT_CKPT_VERSION = 1;

    static bool ckpt_read(std::ifstream & ifs, void * dst, size_t size, size_t & n_read) {
        if (!ifs.read((char *) dst, size)) {
            return false;
        }
        n_read += size;
        return true;
    }

    template <typename Buf>
    static bool ckpt_read_buf(std::ifstream & ifs, Buf & buf, size_t n_avail, size_t & n_read) {
        uint64_t n = 0;
        // check the size against the bytes left in the file before allocating, the size field may be corrupted
        if (!ckpt_read(ifs, &n, sizeof(n), n_read) || n > n_avail - n_read) {
            return false;
        }
        buf.resize(n);
        return n == 0 || ckpt_read(ifs, buf.data(), n, n_read);
    }

    static void ckpt_write(std::ofstream & ofs, const void * src, size_t size, size_t & n_written) {
        ofs.write((const char *) src, size);
        n_written += size;
    }

    template <typename Buf>
    static void ckpt_write_buf(std::ofstream & ofs, const Buf & buf, size_t & n_written) {
        const uint64_t n = buf.size();
        ckpt_write(ofs, &n, sizeof(n), n_written);
        if (n > 0) {
            ckpt_write(ofs, buf.data(), n, n_written);
        }
    }

    // returns false if the appendix could not be written completely
    bool save_slot_checkpoints(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
        n_written = 0;
        if (slot.prompt.checkpoints.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_CKPT_MAGIC;
        const uint32_t version = SLOT_CKPT_VERSION;
        const uint32_t count   = (uint32_t) slot.prompt.checkpoints.size();
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write(ofs, &count,   sizeof(count),   n_written);
        for (const auto & ckpt : slot.prompt.checkpoints) {
            const auto & cur = *ckpt;
            ckpt_write(ofs, &cur.n_tokens, sizeof(cur.n_tokens), n_written);
            ckpt_write(ofs, &cur.pos_min,  sizeof(cur.pos_min),  n_written);
            ckpt_write(ofs, &cur.pos_max,  sizeof(cur.pos_max),  n_written);
            ckpt_write_buf(ofs, cur.data_tgt,  n_written);
            ckpt_write_buf(ofs, cur.data_dft,  n_written);
            ckpt_write_buf(ofs, cur.data_spec, n_written);
        }
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s' - the appendix is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended %u context checkpoint(s) (%.3f MiB) to '%s'\n",
                count, (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable appendix
    size_t load_slot_checkpoints(const std::string & filepath, size_t offset, server_slot & slot) const {
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset; // bytes after the llama state payload
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        uint32_t count   = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_CKPT_MAGIC) {
            return 0;
        }
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_CKPT_VERSION ||
            !ckpt_read(ifs, &count,   sizeof(count),   n_read)) {
            SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        std::list<std::shared_ptr<common_prompt_checkpoint>> checkpoints;
        for (uint32_t i = 0; i < count; ++i) {
            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            auto & cur = *ckpt;
            cur.id_task = -1; // not created by a task - marks a checkpoint restored from a slot file
            if (!ckpt_read(ifs, &cur.n_tokens, sizeof(cur.n_tokens), n_read) ||
                !ckpt_read(ifs, &cur.pos_min,  sizeof(cur.pos_min),  n_read) ||
                !ckpt_read(ifs, &cur.pos_max,  sizeof(cur.pos_max),  n_read) ||
                !ckpt_read_buf(ifs, cur.data_tgt,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, cur.data_dft,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, cur.data_spec, n_avail, n_read)) {
                SLT_WRN(slot, "truncated context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            // a saved checkpoint always holds a target state - an empty blob would roll back without restoring anything
            if (cur.data_tgt.empty()) {
                SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            checkpoints.push_back(std::move(ckpt));
            if (checkpoints.size() > (size_t) params_base.n_ctx_checkpoints) {
                checkpoints.pop_front();
            }
        }
        // the slot file does not check the draft context - test-load one draft checkpoint, drop the draft data if it does not fit
        // MAD-LAB: this slot's own stream context and stream-local seq id (pipeline streams)
        if (slot.ctx_dft != nullptr && !checkpoints.empty() && !checkpoints.back()->data_dft.empty()) {
            const bool ok = checkpoints.back()->load_dft(slot.ctx_dft, slot.stream_slot_idx, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            llama_memory_seq_rm(llama_get_memory(slot.ctx_dft), slot.stream_slot_idx, -1, -1);
            if (!ok) {
                SLT_WRN(slot, "draft context checkpoint data in '%s' does not match the draft context - dropped\n", filepath.c_str());
                for (auto & cur : checkpoints) {
                    cur->clear_dft();
                }
            }
        }
        slot.prompt.checkpoints.assign(checkpoints.begin(), checkpoints.end());
        SLT_INF(slot, "restored %zu context checkpoint(s) from '%s'\n", slot.prompt.checkpoints.size(), filepath.c_str());
        return n_read;
    }

    // the live draft state follows the checkpoints: the full draft context and the speculative state
    // the llama state payload holds the target context only
    static constexpr uint32_t SLOT_DRAFT_MAGIC   = 0x54464453; // "SDFT"
    static constexpr uint32_t SLOT_DRAFT_VERSION = 1;

    // returns false if the draft state could not be written completely
    bool save_slot_draft(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
        n_written = 0;
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        if (ctx_dft != nullptr) {
            data_dft.resize(llama_state_seq_get_size_ext(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE));
            llama_state_seq_get_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
        }
        common_speculative_get_state(spec.get(), slot.id, data_spec);
        if (data_dft.empty() && data_spec.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_DRAFT_MAGIC;
        const uint32_t version = SLOT_DRAFT_VERSION;
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write_buf(ofs, data_dft,  n_written);
        ckpt_write_buf(ofs, data_spec, n_written);
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s' - the draft state is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended the draft state (%.3f MiB) to '%s'\n", (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable draft state
    // the draft starts empty unless the file holds a draft state that fits the draft context
    size_t load_slot_draft(const std::string & filepath, size_t offset, server_slot & slot) const {
        if (ctx_dft != nullptr) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
        }
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset;
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_DRAFT_MAGIC) {
            return 0;
        }
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_DRAFT_VERSION ||
            !ckpt_read_buf(ifs, data_dft,  n_avail, n_read) ||
            !ckpt_read_buf(ifs, data_spec, n_avail, n_read)) {
            SLT_WRN(slot, "invalid draft state in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        if (!data_dft.empty()) {
            if (ctx_dft == nullptr ||
                llama_state_seq_set_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) != data_dft.size()) {
                if (ctx_dft != nullptr) {
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
                }
                SLT_WRN(slot, "draft state in '%s' does not match the draft context - dropped\n", filepath.c_str());
                return n_read;
            }
        }
        if (!data_spec.empty()) {
            common_speculative_set_state(spec.get(), slot.id, data_spec);
        }
        SLT_INF(slot, "restored the draft state (%.3f MiB) from '%s'\n", (float) n_read / 1024 / 1024, filepath.c_str());
        return n_read;
    }

    // returns false to decline the task, it is offered again after the decode is done
    bool process_single_task(server_task && task, bool is_yielding) {
        // while yielding, an encode / decode is running and only reading the server state is safe
        if (is_yielding && task.type != SERVER_TASK_TYPE_METRICS && task.type != SERVER_TASK_TYPE_SLOT_GET) {
            SRV_DBG("decoding, decline task, id_task = %d\n", task.id);
            return false;
        }

        switch (task.type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_TRANSCRIBE_RT:
            case SERVER_TASK_TYPE_REALTIME:
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
            case SERVER_TASK_TYPE_TTS:
            case SERVER_TASK_TYPE_DECISION:
                {
                    if (task.need_sampling() && !decision.can_generate()) {
                        send_error(task, "This model is a decision model without text generation, use /v1/systemone", ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    // special case: if input is provided via CLI, tokenize it first
                    // otherwise, no need to tokenize as it's already done inside the HTTP thread
                    if (task.cli) {
                        if (!tokenize_cli_input(task)) {
                            break;
                        }
                    }

                    const int id_task = task.id;

                    // D8: fork slot selector (get_available_slot); upstream server_slot_sched is not used for selection
                    // SYNC-TODO: slot_sched (server-slot-sched.*) is still constructed and its select()/get_free_slots() are unused; port its policy or drop it.
                    server_slot * slot = get_available_slot(task);

                    //
                    // slot scheduling logic
                    //

                    if (slot == nullptr) {
                        // if no slot is available, we defer this task for processing later
                        SRV_DBG("no slot is available, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    std::vector<server_slot *> child_slots;
                    if (task.is_parent()) {
                        // try getting free slots for all child tasks
                        size_t n_child_tasks = task.child_tasks.size();
                        child_slots = get_free_slots(n_child_tasks, slot->id);
                        if (child_slots.size() < n_child_tasks) {
                            SRV_DBG("not enough free slots for child tasks, n_free = %zu, n_children = %zu, defer task, id_task = %d\n", child_slots.size(), n_child_tasks, id_task);
                            queue_tasks.defer(std::move(task));
                            break;
                        }
                    }

                    // the task is not deferred past this point
                    if (task.is_parent()) {
                        if (!launch_slots_with_parent_task(*slot, child_slots, std::move(task))) {
                            SRV_ERR("failed to launch slot with parent task, id_task = %d\n", id_task);
                            break; // drop the task
                        }
                    } else if (!launch_slot_with_task(*slot, std::move(task))) {
                        SRV_ERR("failed to launch slot with task, id_task = %d\n", id_task);
                        break; // drop the task
                    }

                    cache_idle_slots();
                } break;
            case SERVER_TASK_TYPE_CANCEL:
                {
                    // release slot linked with the task id
                    for (auto & slot : slots) {
                        if (slot.task && slot.task->id == task.id_target) {
                            slot.release();
                            break;
                        }
                    }
                } break;
            case SERVER_TASK_TYPE_CONTROL:
                {
                    auto res = std::make_unique<server_task_result_control>();
                    res->id = task.id;

                    server_slot * slot = get_slot_by_cmpl_id(task.params.control_cmpl_id);
                    if (slot == nullptr) {
                        SRV_WRN("control %d on unknown completion id=%s, no live slot\n",
                                (int) task.params.control_action, task.params.control_cmpl_id.c_str());
                        res->success = false;
                        res->message = "no active completion for this id";
                        send_result(std::move(res));
                        break;
                    }

                    if (task.params.control_action == SERVER_CONTROL_ACTION_REASONING_END) {
                        // the budget sampler only exists when reasoning control was armed
                        if (!slot->task->params.sampling.reasoning_control) {
                            res->success = false;
                            res->message = "reasoning control not enabled for this completion";
                            send_result(std::move(res));
                            break;
                        }
                        // act on the live slot mid generation, never defer
                        common_sampler_reasoning_budget_force(slot->smpl.get());
                        res->success = true;
                    } else if (slot->rt) {
                        // a cancel acts now, everything else runs after what is already queued
                        if (task.params.control_action == SERVER_CONTROL_ACTION_RESPONSE_CANCEL) {
                            slot->rt->cancel();
                        } else {
                            slot->rt->push({
                                task.params.control_action,
                                std::move(task.params.control_text),
                                std::move(task.params.control_audio),
                                task.params.control_response,
                            });
                        }
                        slot->audio_wait = false;
                        res->success = true;
                    } else if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END) {
                        if (!slot->audio_stream) {
                            res->success = false;
                            res->message = "not a realtime transcription slot";
                        } else {
                            auto * stream = slot->audio_stream.get();
                            if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND) {
                                mtmd_audio_stream_push(stream, task.params.control_audio.data(), task.params.control_audio.size());
                            } else {
                                const int32_t ret = mtmd_audio_stream_flush(stream, task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END);
                                // a non-final commit completes its item once the rows of its audio are decoded
                                if (ret == 0 && task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT) {
                                    slot->audio_commit_rows.push_back(mtmd_audio_stream_get_n_rows_flushed(stream));
                                }
                            }
                            slot->audio_wait = false;
                            res->success = true;
                        }
                    } else {
                        res->success = false;
                        res->message = "unknown control action";
                    }

                    send_result(std::move(res));
                } break;
            case SERVER_TASK_TYPE_NEXT_RESPONSE:
                {
                    // do nothing
                } break;
            case SERVER_TASK_TYPE_METRICS:
                {
                    int n_processing_slots = 0;

                    for (server_slot & slot : slots) {
                        if (slot.is_processing()) {
                            n_processing_slots++;
                        }
                    }
                    SRV_DBG("n_processing_slots = %d\n", n_processing_slots);

                    auto res = std::make_unique<server_task_result_metrics>();
                    res->id                  = task.id;
                    res->n_processing_slots  = n_processing_slots;
                    res->n_tasks_deferred    = queue_tasks.queue_tasks_deferred_size();
                    res->metrics             = metrics;

            // MAD-133: Add paged-tier metrics when --kv-tier-paged-blocks
            // is on. Reads counters directly from the live cache (single-
            // thread contract — main thread is the only mutator; metrics
            // endpoint runs on the HTTP thread but only READS volatile
            // uint64s, which is safe-ish on x86/ARM64 for monotonic counters).
            if (ctx_tgt) {
                llama_kv_cache_paged * paged_cache = mt_get_paged_cache(llama_get_memory(ctx_tgt));
                if (paged_cache) {
                    auto add_counter = [&](const char * name, const char * help, uint64_t value) {
                        res->extra_counters.push_back({ name, help, (double) value });
                    };
                    auto add_gauge = [&](const char * name, const char * help, uint64_t value) {
                        res->extra_gauges.push_back({ name, help, (double) value });
                    };

                    add_counter("paged_evict_hot_to_warm_total",   "Hot→warm evictions",            paged_cache->evict_h2w_total());
                    add_counter("paged_evict_warm_to_cold_total",  "Warm→cold evictions",           paged_cache->evict_w2c_total());
                    add_counter("paged_evict_cold_to_drop_total",  "Cold-block drops (no recovery)", paged_cache->evict_c2drop_total());
                    add_counter("paged_restore_warm_to_hot_total", "Warm→hot restores",             paged_cache->restore_w2h_total());
                    add_counter("paged_restore_cold_to_hot_total", "Cold→hot restores",             paged_cache->restore_c2h_total());
                    add_counter("paged_seq_preempt_total",         "MAD-120 whole-seq preemptions", paged_cache->seq_preempt_total());
                    add_counter("paged_seq_restore_total",         "MAD-120 whole-seq restores",    paged_cache->seq_restore_total());

                    add_counter("paged_semantic_attempts_total",        "MAD-129 semantic restore attempts",         paged_cache->semantic_attempts_total());
                    add_counter("paged_semantic_hits_total",            "MAD-129 semantic restore attempts that restored ≥1 block", paged_cache->semantic_hits_total());
                    add_counter("paged_semantic_blocks_restored_total", "MAD-129 total blocks restored via semantic", paged_cache->semantic_blocks_restored_total());

                    add_gauge("paged_blocks_capacity_gpu",   "GPU pool size (blocks)",   paged_cache->n_blocks_total());
                    add_gauge("paged_blocks_capacity_warm",  "Warm pool size (blocks)",  paged_cache->n_warm_blocks());
                    add_gauge("paged_blocks_capacity_cold",  "Cold pool size (blocks)",  paged_cache->n_cold_blocks());
                    add_gauge("paged_fingerprints",          "MAD-129 paged-block fingerprints currently held", paged_cache->n_paged_fingerprints());
                }
            }

            // Add weight pager metrics if enabled
            if (model_tgt && model_tgt->wp_pager) {
                // Multi-device paging: these gauges describe the PROCESS, so sum across
                // every pager. Reporting primary() alone would compile and quietly
                // under-report whenever more than one device is paging.
                auto * pagers = model_tgt->wp_pager.get();
                double wp_n_pages = 0, wp_loaded = 0, wp_pending = 0, wp_async = 0;
                double wp_page_ins = 0, wp_evictions = 0, wp_prefetch_hits = 0;
                double wp_prefetch_misses = 0, wp_sync_fallbacks = 0, wp_io_bytes = 0;
                double wp_io_seconds = 0, wp_lru_hot = 0, wp_lru_pinned = 0;
                double wp_dense_prefetch = 0, wp_xlayer_sub = 0, wp_xlayer_hit = 0;
                double wp_rp_set = 0, wp_rp_consumed = 0, wp_rp_discarded = 0;
                for (const auto & wp_entry : pagers->entries()) {
                    const auto * wp_p = wp_entry.pager.get();
                    if (wp_p == nullptr) {
                        continue;
                    }
                    const auto & s = wp_p->stats();
                    wp_n_pages          += (double) wp_p->n_pages();
                    wp_loaded           += (double) wp_p->loaded_pages();
                    wp_pending          += (double) wp_p->pending_prefetches();
                    wp_async             = wp_p->async_prefetch_enabled() ? 1.0 : wp_async;
                    wp_page_ins         += (double) s.page_ins;
                    wp_evictions        += (double) s.evictions;
                    wp_prefetch_hits    += (double) s.prefetch_hits;
                    wp_prefetch_misses  += (double) s.prefetch_misses;
                    wp_sync_fallbacks   += (double) s.sync_fallbacks;
                    wp_io_bytes         += (double) s.io_bytes;
                    wp_io_seconds       += s.io_seconds;
                    wp_lru_hot          += (double) s.lru_walk_hot_skips;
                    wp_lru_pinned       += (double) s.lru_walk_pinned_skips;
                    wp_dense_prefetch   += (double) s.dense_prefetch_submitted;
                    wp_xlayer_sub       += (double) s.cross_layer_prefetch_submitted;
                    wp_xlayer_hit       += (double) s.cross_layer_hit_in_ensure;
                    wp_rp_set           += (double) s.routing_ptrs_set;
                    wp_rp_consumed      += (double) s.routing_ptrs_consumed;
                    wp_rp_discarded     += (double) s.routing_ptrs_discarded_unconsumed;
                }
                const double io_gb = wp_io_bytes / 1000000000.0;
                // Summed device-seconds: with concurrent pagers this is aggregate I/O
                // time, not wall time, so the derived rate is per-device-second.
                const double io_gbps = wp_io_seconds > 0.0 ? io_gb / wp_io_seconds : 0.0;
                auto add_wp_gauge = [&](const char * name, const char * help, double value) {
                    res->extra_gauges.push_back({ name, help, value });
                };

                add_wp_gauge("llama_weight_pager_pages_total", "Total number of weight pages tracked", wp_n_pages);
                add_wp_gauge("llama_weight_pager_loaded_pages", "Number of pages currently loaded in VRAM", wp_loaded);
                add_wp_gauge("llama_weight_pager_in_flight_prefetches", "Number of in-flight prefetch requests", wp_pending);
                add_wp_gauge("llama_weight_pager_async_prefetch_enabled", "Async prefetch enabled (1=true, 0=false)", wp_async);
                add_wp_gauge("llama_weight_pager_page_ins_total", "Total weight pages read into VRAM", wp_page_ins);
                add_wp_gauge("llama_weight_pager_evictions_total", "Total weight pager pool evictions", wp_evictions);
                add_wp_gauge("llama_weight_pager_prefetch_hits_total", "Total ensure calls where prefetch was already complete", wp_prefetch_hits);
                add_wp_gauge("llama_weight_pager_prefetch_misses_total", "Total ensure calls where prefetch was missing or incomplete", wp_prefetch_misses);
                add_wp_gauge("llama_weight_pager_sync_fallbacks_total", "Total ensure calls that used synchronous page-in fallback", wp_sync_fallbacks);
                add_wp_gauge("llama_weight_pager_io_bytes_total", "Total weight pager bytes read", wp_io_bytes);
                add_wp_gauge("llama_weight_pager_io_seconds_total", "Total measured weight pager IO seconds", wp_io_seconds);
                add_wp_gauge("llama_weight_pager_io_effective_gb_s", "Effective weight pager read bandwidth in GB/s", io_gbps);
                add_wp_gauge("llama_weight_pager_lru_walk_hot_skips_total", "Total LRU walk skips of hot slots", wp_lru_hot);
                add_wp_gauge("llama_weight_pager_lru_walk_pinned_skips_total", "Total LRU walk skips of pinned slots", wp_lru_pinned);
                if (wp_dense_prefetch > 0) {
                    add_wp_gauge("llama_weight_pager_dense_prefetch_submitted_total", "Total successful dense forward-prefetch submissions", wp_dense_prefetch);
                }
                add_wp_gauge("llama_weight_pager_cross_layer_prefetch_submitted_total", "Total successful cross-layer prefetch submissions", wp_xlayer_sub);
                add_wp_gauge("llama_weight_pager_cross_layer_hit_in_ensure_total", "Total ensure-time hits from cross-layer prefetch candidates", wp_xlayer_hit);
                add_wp_gauge("llama_weight_pager_routing_ptrs_set_total", "Total routed expert pointer arrays armed", wp_rp_set);
                add_wp_gauge("llama_weight_pager_routing_ptrs_consumed_total", "Total routed expert pointer arrays consumed by MMQ/MMVQ", wp_rp_consumed);
                add_wp_gauge("llama_weight_pager_routing_ptrs_discarded_unconsumed_total", "Total routed expert pointer arrays discarded before MMQ/MMVQ consumed them", wp_rp_discarded);
            }

                    if (task.metrics_reset_bucket) {
                        metrics.reset_bucket();
                    }
                    send_result(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_GET:
                {
                    json slots_data = json::array();

                    int n_idle_slots = 0;

                    for (server_slot & slot : slots) {
                        if (!slot.is_processing()) {
                            n_idle_slots++;
                        }

                        slots_data.push_back(slot.to_json(slots_debug == 0));
                    }
                    SRV_DBG("n_idle_slots = %d\n", n_idle_slots);

                    auto res = std::make_unique<server_task_result_slots>();
                    res->id           = task.id;
                    res->slots_data   = std::move(slots_data);
                    res->n_idle_slots = n_idle_slots;

                    send_result(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_SAVE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    std::vector<char> packed;
                    try {
                        packed = slot->prompt.tokens.serialize();
                    } catch (const std::exception & err) {
                        send_error(task, err.what(), ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    GGML_ASSERT(packed.size() % sizeof(llama_token) == 0);
                    const size_t nwrite = llama_state_seq_save_file(
                        slot->ctx_tgt, filepath.c_str(), slot->stream_slot_idx, // MAD-LAB: stream-local seq id, this slot's own stream context
                        reinterpret_cast<const llama_token *>(packed.data()), packed.size() / sizeof(llama_token));
                    if (nwrite == 0) {
                        send_error(task, "Unable to save slot", ERROR_TYPE_SERVER);
                        break;
                    }

                    size_t nwrite_ckpt = 0;
                    if (!save_slot_checkpoints(filepath, *slot, nwrite_ckpt)) {
                        send_error(task, "Unable to save slot: incomplete context checkpoints", ERROR_TYPE_SERVER);
                        break;
                    }

                    size_t nwrite_dft = 0;
                    if (!save_slot_draft(filepath, *slot, nwrite_dft)) {
                        send_error(task, "Unable to save slot: incomplete draft state", ERROR_TYPE_SERVER);
                        break;
                    }

                    const int64_t t_end = ggml_time_us();
                    const double t_save_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = true;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nwrite + nwrite_ckpt + nwrite_dft;
                    res->t_ms     = t_save_ms;
                    send_result(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_RESTORE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    size_t nread = 0;
                    try {
                        size_t n_packed = 0;
                        llama_tokens packed;
                        nread = llama_state_seq_load_file(slot->ctx_tgt, filepath.c_str(), slot->stream_slot_idx, nullptr, 0, &n_packed);
                        if (nread != 0) {
                            packed.resize(std::max<size_t>(1, n_packed));
                            nread = llama_state_seq_load_file(slot->ctx_tgt, filepath.c_str(), slot->stream_slot_idx, packed.data(), packed.size(), &n_packed);
                        }
                        if (nread == 0) {
                            throw std::runtime_error("No available space in KV cache or invalid slot save file");
                        }
                        packed.resize(n_packed);

                        server_tokens restored = server_tokens::deserialize(packed, mctx != nullptr);

                        if (restored.size() > (size_t) slot->n_ctx) {
                            throw std::runtime_error("Restored prompt does not fit in the slot context");
                        }

                        if (!restored.validate(slot->ctx_tgt)) {
                            throw std::runtime_error("Invalid tokens in slot save file");
                        }

                        slot->prompt.clear();
                        slot->prompt.tokens = std::move(restored);
                    } catch (const std::exception & err) {
                        slot->prompt_clear();
                        send_error(task, std::string("Unable to restore slot: ") + err.what(), ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }

                    // nread is the end offset of the llama state payload within the file
                    const size_t nread_ckpt = load_slot_checkpoints(filepath, nread, *slot);
                    const size_t nread_dft  = load_slot_draft(filepath, nread + nread_ckpt, *slot);

                    const int64_t t_end = ggml_time_us();
                    const double t_restore_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = false;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nread + nread_ckpt + nread_dft;
                    res->t_ms     = t_restore_ms;
                    send_result(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_ERASE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    // Erase token cache
                    const size_t n_erased = slot->prompt.tokens.size();

                    slot->prompt_clear();

                    auto res = std::make_unique<server_task_result_slot_erase>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->n_erased = n_erased;
                    send_result(std::move(res));
                } break;
            case SERVER_TASK_TYPE_GET_LORA:
                {
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    auto & loras = params_base.lora_adapters;
                    auto res = std::make_unique<server_task_result_get_lora>();
                    res->id = task.id;
                    for (size_t i = 0; i < loras.size(); ++i) {
                        auto & lora = loras[i];
                        std::string alora_invocation_string = "";
                        const uint64_t n_alora_tokens = llama_adapter_get_alora_n_invocation_tokens(lora.ptr);
                        llama_tokens alora_invocation_tokens;
                        if (n_alora_tokens) {
                            const llama_token * alora_tokens = llama_adapter_get_alora_invocation_tokens(lora.ptr);
                            for (uint64_t j = 0; j < n_alora_tokens; ++j) {
                                alora_invocation_string += common_token_to_piece(vocab, alora_tokens[j]);
                                alora_invocation_tokens.push_back(alora_tokens[j]);
                            }
                        }
                        res->loras.push_back(server_task_result_get_lora::lora{
                            lora,
                            alora_invocation_string,
                            alora_invocation_tokens,
                        });
                    }
                    send_result(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SET_LORA:
                {
                    auto new_loras = construct_lora_list(task.set_lora);
                    // logging
                    for (size_t i = 0; i < new_loras.size(); ++i) {
                        SRV_TRC("set lora adapter idx=%zu scale=%f\n", i, new_loras[i].scale);
                    }
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    params_base.lora_adapters = new_loras;
                    auto res = std::make_unique<server_task_result_apply_lora>();
                    res->id = task.id;
                    send_result(std::move(res));
                } break;
        }

        return true;
    }

    void iterate(std::vector<server_slot> & slots, std::function<void(server_slot &)> callback) {
        for (int pass = 0; pass < 2; ++pass) {
            for (auto & slot : slots) {
                const bool is_child = slot.is_processing() && slot.task->is_child();
                if (is_child != (pass == 1)) {
                    continue;
                }
                try {
                    callback(slot);
                } catch (const std::exception & e) {
                    SLT_ERR(slot, "got exception: %s\n", e.what());
                    send_error(slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                    slot.release();
                }
            }
        }
    }

    void iterate(std::vector<server_slot *> & slots, std::function<void(server_slot &)> callback) {
        for (auto & slot : slots) {
            try {
                callback(*slot);
            } catch (const std::exception & e) {
                SLT_ERR(*slot, "got exception: %s\n", e.what());
                send_error(*slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                slot->release();
            }
        }
    }

    void abort_all_slots(const std::string & reason) {
        for (auto & slot : slots) {
            if (slot.is_processing()) {
                send_error(slot, reason, ERROR_TYPE_SERVER);
                slot.release();
            }
        }
    }

    // MAD-LAB DS4-Flash pipeline-streams (stage 2): scoped variant, used
    // from within a per-stream tick (pre_decode()/run_stream_tick()
    // exception handling) so a stream-A failure cannot abort stream-B's
    // in-flight slots (separate contexts, separate failure domains) and
    // vice versa. The unscoped abort_all_slots() above is kept for the
    // few call sites that are genuinely global (e.g. shutdown).
    void abort_all_slots(server_stream & stream, const std::string & reason) {
        for (auto * slot_ptr : stream.slots) {
            auto & slot = *slot_ptr;
            if (slot.is_processing()) {
                send_error(slot, reason, ERROR_TYPE_SERVER);
                slot.release();
            }
        }
    }

    // MAD-LAB DS4-Flash pipeline-streams (stage 2): maps a slot to its
    // stream by comparing slot.ctx_tgt against each stream's ctx_tgt --
    // slot.ctx_tgt was wired to the correct stream's context at slot
    // construction in init() and never changes afterward, so this is a
    // safe, cheap way for code that only has a `server_slot&` (not a
    // `server_stream&`) to find the right stream. Falls back to stream_a
    // if stream_b was never constructed (n_pipeline_streams < 2) or if the
    // slot somehow doesn't match either (should not happen; defensive).
    // MAD-LAB pipeline-streams: true only on stream_b_thread_. queue_tasks.yield_to_queue() is
    // single-owner (asserts !worker.busy, "cannot be nested"), so stream B must NOT use it while
    // stream A may be inside it; B runs the work inline instead (metrics tasks are still served
    // during A's yields).
    static bool & tl_is_stream_b_thread() {
        static thread_local bool v = false;
        return v;
    }

    template <typename F>
    void yield_or_run(F && work) {
        if (tl_is_stream_b_thread()) {
            work();
        } else {
            queue_tasks.yield_to_queue(std::function<void()>(std::forward<F>(work)));
        }
    }

    server_stream & stream_for_slot(server_slot & slot) {
        if (stream_b.ctx_tgt != nullptr && slot.ctx_tgt == stream_b.ctx_tgt) {
            return stream_b;
        }
        return stream_a;
    }

    // @ngxson : for debugging only
    int64_t t_pre_decode  = 0;
    int64_t t_decode      = 0;
    int64_t t_post_decode = 0;
    int64_t t_sampl       = 0;
    int64_t n_pre_decode  = 0;
    int64_t n_decode      = 0;
    int64_t n_post_decode = 0;
    int64_t n_sampl       = 0;
// #define DEBUG_TIMINGS
#ifdef DEBUG_TIMINGS
    struct scoped_timer {
        int64_t & t;
        int64_t & n;
        int64_t t_start;
        scoped_timer(int64_t & t_, int64_t & n_) : t(t_), n(n_) {
            t_start = ggml_time_us();
        }
        ~scoped_timer() {
            t += ggml_time_us() - t_start;
            n++;
        }
    };
#else
    struct scoped_timer {
        scoped_timer(int64_t &, int64_t &) {}
        ~scoped_timer() {}
    };
#endif

    // fill slot.inp_embd with the next rows of the audio stream
    // returns false if the slot has nothing to decode now
    bool slot_audio_step(server_slot & slot) {
        if (!slot.inp_embd.empty()) {
            return true; // rows from a previous step, not decoded yet
        }

        const int32_t n = mtmd_audio_stream_step(slot.audio_stream.get(), slot.sampled);

        // complete the commits whose rows have their text sampled, before the new rows: their text goes to the next item
        const int64_t n_rows = mtmd_audio_stream_get_n_rows(slot.audio_stream.get());
        while (!slot.audio_commit_rows.empty() && slot.audio_commit_rows.front() <= n_rows) {
            slot.audio_commit_rows.pop_front();
            auto res = std::make_unique<server_task_result_cmpl_partial>();
            res->id                   = slot.task->id;
            res->index                = slot.task->index;
            res->n_decoded            = slot.stats.n_gen;
            res->n_prompt_tokens      = slot.task->n_tokens();
            res->res_type             = slot.task->params.res_type;
            res->oaicompat_model      = slot.task->params.oaicompat_model;
            res->oaicompat_cmpl_id    = slot.task->params.oaicompat_cmpl_id;
            res->audio_commit_drained = true;
            send_result(std::move(res));
        }

        if (n > 0) {
            // new sequence (e.g. live ASR restart): drop the old one, the text goes on in a new line
            if (mtmd_audio_stream_is_seq_start(slot.audio_stream.get())) {
                slot.prompt_clear();
                if (slot.n_sent_text > 0) {
                    completion_token_output sep;
                    sep.tok          = LLAMA_TOKEN_NULL;
                    sep.text_to_send = "\n";
                    slot.generated.append(common_chat_input(sep.text_to_send));
                    slot.n_sent_text += sep.text_to_send.size();
                    send_partial_response(slot, sep, false);
                }
            }
            const float * rows = mtmd_audio_stream_get_output_embd(slot.audio_stream.get());
            slot.inp_embd.assign(rows, rows + (size_t) n * batch.n_embd);
            slot.audio_wait = false;
            return true;
        }
        if (n == 0) {
            slot.audio_wait = true;
            return false;
        }
        if (n == -2) {
            send_error(slot, "audio stream error", ERROR_TYPE_SERVER);
            slot.release();
            return false;
        }

        // end of stream
        slot.stop           = STOP_TYPE_EOS;
        slot.has_next_token = false;
        slot.print_timings();
        send_final_response(slot);
        slot.release();
        return false;
    }

    // PIPELINE-STREAMS (MAD-LAB DS4-Flash): WIRED, gated by LLAMA_PIPELINE_STREAMS_RUN=1 (see
    // init()). Per tick: pre_decode/render for both streams serially on this thread, stream B's
    // decode/post_decode on stream_b_thread_ concurrently with stream A's here, then join. Shared
    // state touched from both threads: queue_results.send (mutex-protected), metrics (metrics_mtx_),
    // queue_tasks.yield_to_queue (A only; B runs inline via yield_or_run), wp_step_stats (diagnostic
    // only, unsynchronized -- do not enable WP_STEP_STATS together with dual-stream).
    // IKF_CHAIN: device-chained greedy DSpark rounds for all generating slots (stream A only).
    // Entered from update_slots() after a normal full-width verify tick; while active, one round is stepped per tick
    // and read back one tick late (one round stays in flight). See ikf_chain_exit() for the teardown.
    struct ikf_chain_state {
        bool    verify_ok    = false; // the last pre_decode() built a full-width verify batch with nothing else in it
        int32_t verify_width = 0;     // n_max + 1
        std::vector<llama_seq_id> verify_seqs; // stream slot ids of that verify batch, ascending

        bool    active     = false;
        bool    stop_req   = false;   // a slot stopped in a read round: exit at the end of this tick
        int32_t n_slots    = 0;
        int32_t width      = 0;
        int32_t stepped    = 0;
        int32_t read       = 0;
        int32_t n_emitted  = 0;
        int32_t backoff    = 0;       // ticks to skip before the next llama_chain_begin() try
        bool    disabled   = false;   // a session end failed: chain mode is off for the rest of the process
        int64_t t_begin_us = 0;
        std::vector<server_slot *> slots;
        std::vector<int>           task_ids; // task id of each chain slot, a changed id means the slot was reused
        std::vector<llama_seq_id>  seqs;
        std::vector<llama_token>   anchors;
        std::vector<char>          stopped;
    };
    ikf_chain_state ikf_chain;

    bool ikf_chain_slot_alive(int32_t i) {
        const server_slot & s = *ikf_chain.slots[i];
        return s.is_processing() && s.task && s.task->id == ikf_chain.task_ids[i];
    }

    bool ikf_chain_all_alive() {
        for (int32_t i = 0; i < ikf_chain.n_slots; ++i) {
            if (!ikf_chain_slot_alive(i)) {
                return false;
            }
        }
        return true;
    }

    // a slot that is processing but not part of the chain (a new request was assigned to it): the chain must end so the
    // normal loop can serve it (its prompt is not processed while the chain owns the ticks)
    bool ikf_chain_outsider() {
        for (const server_slot & s : slots) {
            if (!s.is_processing()) continue;
            bool in = false;
            for (int32_t i = 0; i < ikf_chain.n_slots && !in; ++i) in = ikf_chain.slots[i] == &s;
            if (!in) return true;
        }
        return false;
    }

    // process one read round r for every chain slot: commit the round's tokens, then emit ids[0..n]
    bool ikf_chain_read_round(int32_t r) {
        auto & c = ikf_chain;
        const int32_t S = c.n_slots;
        const int32_t W = c.width;

        const int32_t * rec  = nullptr;
        const int32_t * btok = nullptr;
        if (!llama_chain_read(ctx_tgt, r, &rec, &btok)) {
            SRV_ERR("IKF_CHAIN: llama_chain_read(%d) failed\n", r);
            return false;
        }

        for (int32_t i = 0; i < S; ++i) {
            if (!ikf_chain_slot_alive(i)) {
                continue;
            }

            const int32_t * ri  = rec + (size_t) i * (W + 2);
            const int32_t   n   = ri[0];
            const int32_t * ids = ri + 2;
            if (n < 0 || n >= W) {
                SRV_ERR("IKF_CHAIN: round %d slot %d: n_acc %d out of range\n", r, i, (int) n);
                return false;
            }

            server_slot & slot = *c.slots[i];

            // anchor + accepted drafts are in the KV now (positions P..P+n), as the normal path adds them before emitting
            const llama_token * committed = btok + (size_t) i * W;
            slot.prompt.tokens.insert(std::vector<llama_token>(committed, committed + n + 1));

            slot.stats.n_draft_tokens      += W - 1;
            slot.stats.n_draft_accepted    += n;
            slot.stats.n_draft_verif_steps += 1;
            slot.adapt_note(n, W - 1);

            if (c.stopped[i]) {
                continue;
            }

            for (int32_t j = 0; j <= n; ++j) {
                completion_token_output result;

                result.tok          = ids[j];
                result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, params_base.special ||
                    slot.task->params.sampling.preserved_tokens.find(result.tok) != slot.task->params.sampling.preserved_tokens.end());
                result.prob         = 1.0f;

                slot.stats.n_gen += 1;
                if (slot.stats.n_gen == 1) {
                    slot.stats.update_prompt_last();
                }
                slot.stats.update_gen_last();
                c.n_emitted++;

                if (!process_token(result, slot)) {
                    c.stopped[i] = 1;
                    c.stop_req   = true;
                    break;
                }
            }

            if (!c.stopped[i]) {
                slot.sampled = ids[n];
            }
        }

        return true;
    }

    // stop the chain: drain the enqueued rounds, commit the device state, adopt the drafter state, finish the stopped slots
    void ikf_chain_exit(const char * reason, bool drain) {
        auto & c = ikf_chain;
        const int32_t S = c.n_slots;

        bool ok = true;
        if (drain) {
            while (c.read < c.stepped) {
                if (!ikf_chain_read_round(c.read)) {
                    ok = false;
                    break;
                }
                c.read++;
            }
        }

        std::vector<llama_pos>   n_past(S, 0);
        std::vector<llama_token> anch(S, LLAMA_TOKEN_NULL);
        const int64_t t_e0 = ggml_time_us();
        const bool end_ok = llama_chain_end(ctx_tgt, n_past.data(), anch.data());
        const int64_t t_e1 = ggml_time_us();
        // 0 ok, 1 target/device failed, 2 target committed but the drafter commit failed
        const int32_t end_err = end_ok ? 0 : llama_chain_last_error(ctx_tgt);
        if (!end_ok) {
            SRV_ERR("IKF_CHAIN: llama_chain_end failed (%s, class %d)\n", reason, (int) end_err);
            ok = false;
            c.disabled = true;
            SRV_WRN("IKF_CHAIN disabled after a failed session end (class %d)\n", (int) end_err);
        }

        bool warned = false;
        for (int32_t i = 0; i < S; ++i) {
            if (!ikf_chain_slot_alive(i)) {
                continue;
            }
            server_slot & slot = *c.slots[i];

            // class 2 (drafter-only failure) is NOT recoverable in place: the drafter cache is missing the session's positions
            // and its next injection is rejected (positions must be contiguous), so it is treated like class 1 below.
            // A real fallback must keep the drafter positions contiguous (metadata commit even when the K/V copy fails).
            if (false && end_err == 2 && slot.prompt.tokens.pos_next() == n_past[i]) {
                // the target is committed: keep the slot on the normal path, drop the drafter's f_rnn map of the seq
                if (!warned) {
                    SRV_WRN("IKF_CHAIN: drafter commit failed at session end (class %d): slots continue on the normal path\n", 2);
                    warned = true;
                }
                slot.sampled = anch[i];
                common_speculative_reset(stream_a.spec, slot.stream_slot_idx);
                continue;
            }

            if (!end_ok || slot.prompt.tokens.pos_next() != n_past[i]) {
                SLT_ERR(slot, "IKF_CHAIN: state mismatch (prompt pos_next %d, chain n_past %d, end %d): releasing the slot\n",
                        (int) slot.prompt.tokens.pos_next(), (int) n_past[i], (int) end_ok);
                ok = false;
                send_error(slot, "IKF_CHAIN state mismatch", ERROR_TYPE_SERVER);
                slot.release();
                continue;
            }

            slot.sampled = anch[i];
            if (!common_speculative_chain_adopt(stream_a.spec, slot.stream_slot_idx, n_past[i], anch[i])) {
                SLT_WRN(slot, "IKF_CHAIN: drafter state adopt failed (P %d)\n", (int) n_past[i]);
            }
        }

        const int64_t t_e2 = ggml_time_us();
        llama_chain_finish(ctx_tgt);
        SRV_INF("IKF_CHAIN exit timing: chain_end %.1f ms, adopt %.1f ms, finish %.1f ms, last begin %.1f ms\n",
                (t_e1 - t_e0) / 1e3, (t_e2 - t_e1) / 1e3, (ggml_time_us() - t_e2) / 1e3, ikf_t_begin / 1e3);

        for (int32_t i = 0; i < S; ++i) {
            if (c.stopped[i] && ikf_chain_slot_alive(i)) {
                server_slot & slot = *c.slots[i];
                slot.print_timings();
                send_final_response(slot);
                slot.release();
            }
        }

        const double ms_per_round = c.read > 0 ? (ggml_time_us() - c.t_begin_us) / 1000.0 / c.read : 0.0;
        SRV_INF("IKF_CHAIN timing: %lld ticks, step %.3f ms/tick, read+process %.3f ms/tick, between ticks %.3f ms/tick\n",
                (long long) ikf_n_ticks, ikf_n_ticks ? ikf_t_step / 1e3 / ikf_n_ticks : 0.0, ikf_n_ticks ? ikf_t_read / 1e3 / ikf_n_ticks : 0.0,
                ikf_n_ticks > 1 ? ikf_t_gap / 1e3 / (ikf_n_ticks - 1) : 0.0);
        ikf_t_step = ikf_t_read = ikf_t_gap = ikf_t_last = ikf_n_ticks = 0;
        SRV_INF("IKF_CHAIN exit: reason=%s ok=%d rounds=%d (stepped %d) tokens=%d, %.3f ms/round (host wall)\n",
                reason, (int) ok, c.read, c.stepped, c.n_emitted, ms_per_round);

        c.active   = false;
        c.stop_req = false;
        c.verify_ok = false;
        c.stepped  = 0;
        c.read     = 0;
        c.n_emitted = 0;
        c.slots.clear();
        c.task_ids.clear();
        c.seqs.clear();
        c.anchors.clear();
        c.stopped.clear();
    }

    // one chain step: enqueue a round, read the one that is two rounds old (if any)
    // per-tick phase timing of the chain (us), logged at exit
    int64_t ikf_t_begin = 0;
    int64_t ikf_t_step = 0, ikf_t_read = 0, ikf_t_gap = 0, ikf_t_last = 0, ikf_n_ticks = 0;

    void ikf_chain_step() {
        auto & c = ikf_chain;
        const int64_t t0 = ggml_time_us();
        if (ikf_t_last > 0) ikf_t_gap += t0 - ikf_t_last;
        ikf_n_ticks++;

        if (!ikf_chain_all_alive()) {
            ikf_chain_exit("a chain slot was released by a task", true);
            return;
        }
        if (ikf_chain_outsider()) {
            ikf_chain_exit("a new request took a slot", true);
            return;
        }

        if (!llama_chain_step(ctx_tgt)) {
            ikf_chain_exit("llama_chain_step failed", true);
            return;
        }
        c.stepped++;
        const int64_t t1 = ggml_time_us();
        ikf_t_step += t1 - t0;

        if (c.stepped - c.read >= 2) {
            if (!ikf_chain_read_round(c.read)) {
                ikf_chain_exit("llama_chain_read failed", true);
                return;
            }
            c.read++;
        }
        ikf_t_read += ggml_time_us() - t1;
        ikf_t_last = ggml_time_us();

        const auto & ad = server_nmax_adapt();
        if (c.stop_req) {
            ikf_chain_exit("a slot stopped", true);
        } else if (ad.hi > 0 && c.n_slots == 1 && c.read >= 16 && c.width != 1 + (c.slots[0]->adapt_hi ? ad.hi : ad.lo)) {
            ikf_chain_exit("adaptive width change", true);
        } else if (llama_chain_rounds_left(ctx_tgt) <= 0) {
            ikf_chain_exit("no rounds left", true);
        }
    }

    // sampled chain slots: the device sampler (ikf_chain_sample) draws with the default llama chain only for these knobs
    static bool ikf_chain_samp_ok(const common_params_sampling & sp) {
        static const std::vector<enum common_sampler_type> def_samplers = common_params_sampling{}.samplers;
        if (sp.top_k < 1 || sp.top_k > 128 || !(sp.top_p > 0.0f && sp.top_p <= 1.0f) || !(sp.min_p >= 0.0f && sp.min_p < 1.0f)) {
            return false;
        }
        if (sp.typ_p < 1.0f || sp.xtc_probability != 0.0f || sp.top_n_sigma > 0.0f || sp.dynatemp_range > 0.0f) {
            return false;
        }
        if (sp.adaptive_target >= 0.0f || sp.ignore_eos || !sp.logit_bias.empty() || sp.samplers != def_samplers) {
            return false;
        }
        return true;
    }

    // enter chain mode if this tick may be chained; returns true when the chain is active after this call
    bool ikf_chain_try_begin() {
        auto & c = ikf_chain;

        if (c.disabled) {
            return false;
        }
        if (c.backoff > 0) {
            c.backoff--;
            return false;
        }
        if (!c.verify_ok || c.verify_seqs.empty() || stream_b.ctx_tgt != nullptr || stream_a.spec == nullptr || stream_a.ctx_dft == nullptr) {
            return false;
        }

        // every processing slot must be plain and in the last verify batch. A slot with temp > 0 is sampled on device (needs
        // ikf_chain_samp_ok); a session with any sampled slot applies that check to every slot.
        bool any_sampled = false;
        for (server_slot * s : stream_a.slots) {
            any_sampled = any_sampled || (s->is_processing() && s->task && s->task->params.sampling.temp > 0.0f);
        }
        int32_t n_proc = 0;
        for (server_slot * s : stream_a.slots) {
            if (!s->is_processing()) {
                continue;
            }
            n_proc++;
            if (s->state != SLOT_STATE_GENERATING || s->audio_stream || s->audio_wait || !s->task ||
                    s->task->is_parent() || s->task->is_child() ||
                    s->task->type == SERVER_TASK_TYPE_TTS || s->task->type == SERVER_TASK_TYPE_REALTIME) {
                return false;
            }
            const auto & sp = s->task->params.sampling;
            if (sp.n_probs > 0 || sp.mirostat != 0 || sp.penalty_repeat != 1.0f ||
                    sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f || sp.dry_multiplier != 0.0f ||
                    sp.grammar.type != COMMON_GRAMMAR_TYPE_NONE) {
                return false;
            }
            if ((sp.temp > 0.0f || any_sampled) && !ikf_chain_samp_ok(sp)) {
                return false;
            }
            // an active reasoning budget is enforced by the host sampler (counting / forcing the end of thinking): the chain
            // bypasses it, so such a slot stays on the normal path until its budget state is done (or it has none)
            if (const llama_sampler * rb = s->smpl ? common_sampler_get_rbudget(s->smpl.get()) : nullptr) {
                if (common_reasoning_budget_get_state(rb) != REASONING_BUDGET_DONE) {
                    return false;
                }
            }
        }
        if (n_proc != (int32_t) c.verify_seqs.size()) {
            return false;
        }

        const int32_t n_max = common_speculative_n_max(stream_a.spec);
        const int32_t W     = c.verify_width;
        if (W <= 1 || W > n_max + 1) {
            return false;
        }

        c.slots.clear();
        c.task_ids.clear();
        c.seqs.clear();
        c.anchors.clear();
        for (llama_seq_id q : c.verify_seqs) {
            server_slot * found = nullptr;
            for (server_slot * s : stream_a.slots) {
                if (s->is_processing() && s->stream_slot_idx == q) {
                    found = s;
                }
            }
            if (found == nullptr || found->sampled == LLAMA_TOKEN_NULL) {
                return false;
            }
            c.slots.push_back(found);
            c.task_ids.push_back(found->task->id);
            c.seqs.push_back(q);
            c.anchors.push_back(found->sampled);
        }

        const int32_t S = (int32_t) c.seqs.size();

        // the sampler of every slot (temp 0 = greedy); a request seed reproduces its draws, else a fresh random seed
        bool samp_ok = true;
        for (int32_t i = 0; i < S && samp_ok; ++i) {
            const auto & sp = c.slots[i]->task->params.sampling;
            uint64_t seed = 0;
            if (sp.temp > 0.0f) {
                if (sp.seed != LLAMA_DEFAULT_SEED) {
                    seed = sp.seed;
                } else {
                    const uint64_t hi = std::random_device{}();
                    seed = (hi << 32) | (uint64_t) std::random_device{}();
                }
            }
            const float temp = sp.temp > 0.0f ? sp.temp : 0.0f;
            samp_ok = llama_chain_set_sampling(ctx_tgt, i, temp, sp.top_k, sp.top_p, sp.min_p, seed);
        }

        const int64_t t_b0 = ggml_time_us();
        const bool b_ok = samp_ok && llama_chain_begin(ctx_tgt, c.seqs.data(), c.anchors.data(), S, W);
        ikf_t_begin = ggml_time_us() - t_b0;
        if (!b_ok) {
            static bool warned = false;
            if (!warned) {
                warned = true;
                SRV_WRN("IKF_CHAIN: llama_chain_begin refused (S=%d, W=%d): staying on the normal path\n", S, W);
            }
            c.backoff  = 1;   // refusals are cheap (no room in the IKF_TP_PK window, shape): retry after the next normal tick
            c.slots.clear();
            c.task_ids.clear();
            c.seqs.clear();
            c.anchors.clear();
            return false;
        }

        c.active     = true;
        c.n_slots    = S;
        c.width      = W;
        c.stepped    = 0;
        c.read       = 0;
        c.n_emitted  = 0;
        c.stop_req   = false;
        c.verify_ok  = false;
        c.stopped.assign(S, 0);
        c.t_begin_us = ggml_time_us();

        const int32_t rounds = llama_chain_rounds_left(ctx_tgt);
        if (rounds < 4) {
            SRV_INF("IKF_CHAIN enter: S=%d W=%d rounds=%d: not enough room, ending at once\n", S, W, rounds);
            c.backoff = 1;
            ikf_chain_exit("no room", true);
            return false;
        }

        SRV_INF("IKF_CHAIN enter: S=%d W=%d rounds=%d\n", S, W, rounds);
        return true;
    }

    void update_slots() {
        // flushes the responses deferred by the last post_decode() on every exit of this call (an idle tick has no decode)
        struct deferred_send_flush {
            server_context_impl & ctx;
            ~deferred_send_flush() { ctx.flush_deferred_sends(); }
        } deferred_send_flush_guard { *this };

#ifdef DEBUG_TIMINGS
        static int64_t t_prev = 0;
        int64_t t_start = ggml_time_us();
        if (t_start - t_prev > 5 * 1000 * 1000) { // every 5 seconds
            t_prev = t_start;
            SRV_INF("n_pre_decode      = %" PRId64 "\n", n_pre_decode);
            SRV_INF("avg t_pre_decode  = %f ms\n", (double) t_pre_decode / n_pre_decode / 1000.0);
            SRV_INF("avg t_decode      = %f ms\n", (double) t_decode / n_decode / 1000.0);
            SRV_INF("avg t_post_decode = %f ms\n", (double) t_post_decode / n_post_decode / 1000.0);
            SRV_INF("avg t_sampl       = %f ms\n", (double) t_sampl / n_sampl / 1000.0);
        }
#endif

        if (wp_step_stats_enabled()) {
            auto & st = wp_step_stats();
            st.tick_t0             = std::chrono::steady_clock::now();
            st.tick_last_n_tokens  = 0;
            st.tick_trunk_ns       = 0;
            st.tick_gc_ns          = 0;
            st.tick_draft_ns       = 0;
            st.tick_accept_ns      = 0;
            st.tick_n_draft_decodes = 0;
            st.tick_n_accepted      = 0;
            st.tick_n_decodes       = 0;
            st.tick_n_tokens        = 0;
            st.tick_n_replays       = 0;
            st.tick_n_spec          = 0;
            st.tick_n_prompt        = 0;
            st.tick_sub             = {};
        }

        drain_paged_fingerprints(ctx_tgt);
        if (stream_b.ctx_tgt != nullptr) {
            drain_paged_fingerprints(stream_b.ctx_tgt);
        }

        // check if all slots are idle
        // a realtime slot waiting for audio has no work, the next audio control task wakes the loop
        {
            bool all_idle = true;

            for (auto & slot : slots) {
                if (slot.is_processing() && !slot.audio_wait) {
                    all_idle = false;
                    break;
                }
            }

            if (all_idle) {
                SRV_TRC("%s", "all slots are idle\n");

                metrics_flush_idle();

                return; // skip further processing

            } else {
                SRV_DBG("%s", "posting NEXT_RESPONSE\n");

                server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
                task.id = queue_tasks.get_new_id();
                queue_tasks.post(std::move(task));
            }
        }

        // IKF_CHAIN: while chained, the chain drives these slots; pre_decode/decode/post_decode do not run
        if (ikf_chain_env()) {
            if (ikf_chain.active || ikf_chain_try_begin()) {
                ikf_chain_step();
                return;
            }
        }

        // MAD-LAB DS4-Flash pipeline-streams (stage 2) PIPELINE-STREAMS
        // threading model:
        //   1. pre_decode() + render() run SEQUENTIALLY on this (the main/
        //      task-queue) thread for BOTH streams, one after the other,
        //      before either stream's decode starts. This is deliberate,
        //      not a missed overlap opportunity: pre_decode() is where all
        //      the KV-tier/checkpoint/cache-reuse/paged-admission state
        //      mutation happens, and stream_a/stream_b touch fully
        //      disjoint state there (separate rotor, separate slots,
        //      separate batch) so nothing stops them running concurrently
        //      too -- but that state is also the least-audited part of
        //      this refactor, so the first cut keeps it single-threaded
        //      and puts the persistent thread ONLY around the part that
        //      actually blocks on the GPU/dispatcher (decode()) and the
        //      per-token sampling after it (post_decode()), which is where
        //      the real wall-clock overlap this design exists for comes
        //      from.
        //   2. run_stream_decode_loop(stream_b) is dispatched to
        //      stream_b_thread_ ONLY if pre_decode(stream_b) actually
        //      produced work (batch_b.size() > 0) -- idle-skip: the thread
        //      is never woken for an empty tick, so it never holds
        //      anything a busy stream A needs, and the "join" below is a
        //      no-op wait on a condition already satisfied.
        //   3. This thread then runs run_stream_decode_loop(stream_a)
        //      directly -- this is where stream A's llama_decode()/GPU
        //      submission can overlap stream B's (running concurrently on
        //      stream_b_thread_).
        //   4. join_stream_b_tick() blocks until stream B's dispatched tick
        //      (if any) completes, before this function returns.
        // This is a PER-TICK JOIN (first cut), not fully independent
        // cross-tick ticking: the surrounding harness (server_queue::
        // start_loop(), on which see the earlier per-round audit) is built
        // around exactly one update_slots() call representing "this tick,
        // all slots," and fully decoupling stream B onto its own cadence
        // would mean splitting start_loop() itself into two independent
        // task-admission/dispatch loops -- a materially bigger change than
        // giving stream B's blocking llama_decode() its own thread. If a
        // live gate shows the per-tick join is costing real overlap (stream
        // A regularly finishing well before stream B, or vice versa, and
        // waiting idle), that cross-tick decoupling is the known next step.
        try {
            scoped_timer t(t_pre_decode, n_pre_decode);
            {
                wp_ss_timer t_pd(&wp_step_stats().tick_sub.pre_decode_ns);
                pre_decode(stream_a);
            }
            {
                wp_ss_timer t_rn(&wp_step_stats().tick_sub.render_ns);
                batch.render();
            }
        } catch (const std::exception & e) {
            SRV_ERR("pre_decode() failed: %s\n", e.what());
            abort_all_slots(stream_a, "pre_decode() failed: " + std::string(e.what()));

            // the batch is half-built and not rendered, skip now to avoid UB
            return;
        }

        // note: TTS slots bypass the shared batch entirely
        try {
            process_tts_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_tts_slots() failed: %s\n", e.what());
            abort_all_slots("process_tts_slots() failed: " + std::string(e.what()));
        }

        // so do the realtime conversations
        try {
            process_realtime_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_realtime_slots() failed: %s\n", e.what());
            abort_all_slots("process_realtime_slots() failed: " + std::string(e.what()));
        }

        bool stream_b_dispatched = false;
        if (stream_b.ctx_tgt != nullptr) {
            try {
                scoped_timer t(t_pre_decode, n_pre_decode);
                {
                    wp_ss_timer t_pd(&wp_step_stats().tick_sub.pre_decode_ns);
                    pre_decode(stream_b);
                }
                {
                    wp_ss_timer t_rn(&wp_step_stats().tick_sub.render_ns);
                    batch_b.render();
                }
            } catch (const std::exception & e) {
                SRV_ERR("pre_decode() (stream B) failed: %s\n", e.what());
                abort_all_slots(stream_b, "pre_decode() failed: " + std::string(e.what()));
            }

            if (batch_b.size() > 0) {
                stream_b_dispatched = true;
                std::lock_guard<std::mutex> lock(stream_b_mtx_);
                stream_b_has_work_ = true;
                stream_b_done_ = false;
                stream_b_cv_.notify_one();
            }
        }

        const int32_t ps_na = batch.size();
        const int32_t ps_nb = stream_b.ctx_tgt != nullptr ? batch_b.size() : 0;
        const int64_t ta0 = ggml_time_us();
        run_stream_decode_loop(stream_a);
        const int64_t ta1 = ggml_time_us();

        if (stream_b_dispatched) {
            std::unique_lock<std::mutex> lock(stream_b_mtx_);
            stream_b_done_cv_.wait(lock, [this] { return stream_b_done_; });
        }

        if (stream_b.ctx_tgt != nullptr && (ps_na > 0 || ps_nb > 0)) {
            const int64_t tb0 = ps_b_t0_.load(), tb1 = ps_b_t1_.load();
            ps_ticks++;
            ps_sum_na += ps_na;
            ps_sum_nb += ps_nb;
            ps_sum_ta += ps_na > 0 ? ta1 - ta0 : 0;
            if (stream_b_dispatched) {
                ps_sum_tb += tb1 - tb0;
                if (ps_na > 0) {
                    ps_both++;
                    ps_overlap += std::max<int64_t>(0, std::min(ta1, tb1) - std::max(ta0, tb0));
                }
            }
            static const int64_t log_every = [] {
                const char * e = getenv("LLAMA_PIPELINE_STREAMS_LOG_EVERY");
                return (int64_t) (e ? std::max(1, atoi(e)) : 64);
            }();
            if (ps_ticks % log_every == 0) {
                SRV_INF("pipeline-streams: last %lld ticks: A avg batch %.1f, avg decode %.2f ms | "
                        "B avg batch %.1f, avg decode %.2f ms | both-active ticks %lld, avg overlap %.2f ms\n",
                        (long long) log_every,
                        (double) ps_sum_na / log_every, ps_sum_ta / 1000.0 / log_every,
                        (double) ps_sum_nb / log_every, ps_sum_tb / 1000.0 / log_every,
                        (long long) ps_both, ps_both ? ps_overlap / 1000.0 / ps_both : 0.0);
                ps_sum_na = ps_sum_nb = ps_sum_ta = ps_sum_tb = ps_both = ps_overlap = 0;
            }
        }

        // MAD-LAB DS4-Flash pipeline-streams: the n_cmpl>1 parent/child
        // activation walk needs to see every slot regardless of stream, so
        // it runs once here, in the single-threaded part of the tick, after
        // stream A's (and stream B's already-joined) decode/post_decode
        // work for this tick is done -- see activate_parent_child_tasks()
        // for why it isn't parameterized.
        activate_parent_child_tasks();

        if (wp_step_stats_enabled()) {
            auto & st = wp_step_stats();
            if (st.tick_last_n_tokens > 0) { // a tick with no decode() call has nothing to bucket
                const uint64_t step_ns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - st.tick_t0).count();
                const uint64_t known_ns = st.tick_trunk_ns + st.tick_draft_ns + st.tick_accept_ns;
                const uint64_t other_ns = step_ns > known_ns ? step_ns - known_ns : 0;

                // mixed: the tick also ran prompt tokens; else keyed by slots that verified a draft
                const int idx = st.tick_n_prompt > 0 ? wp_step_stats_state::WP_SS_MIXED
                              : (int) std::min<uint64_t>(st.tick_n_spec, wp_step_stats_state::WP_SS_SPEC_MAX);
                auto & b = st.bucket[idx];

                b.step_ns         += step_ns;
                b.trunk_ns        += st.tick_trunk_ns;
                b.gc_ns           += st.tick_gc_ns;
                b.draft_ns        += st.tick_draft_ns;
                b.accept_ns       += st.tick_accept_ns;
                b.other_ns        += other_ns;
                b.n_draft_decodes += st.tick_n_draft_decodes;
                b.n_accepted      += st.tick_n_accepted;
                b.n_decodes       += st.tick_n_decodes;
                b.n_tokens        += st.tick_n_tokens;
                b.n_replays       += st.tick_n_replays;
                b.sub.add(st.tick_sub);
                ++b.n_steps;

                const uint64_t period = idx == wp_step_stats_state::WP_SS_MIXED ? 8 : idx == 0 ? 128 : 64;
                if (b.n_steps % period == 0) {
                    char label[16];
                    if (idx == wp_step_stats_state::WP_SS_MIXED) {
                        snprintf(label, sizeof(label), "mixed");
                    } else if (idx == 0) {
                        snprintf(label, sizeof(label), "plain");
                    } else {
                        snprintf(label, sizeof(label), "spec s=%d", idx);
                    }
                    wp_step_stats_print(label, b);
                }
            }
        }
    }

    // MAD-LAB DS4-Flash pipeline-streams (stage 2): the chunked decode()/
    // post_decode() loop, extracted out of update_slots() so it can run for
    // either stream -- stream A on the calling (main) thread, stream B on
    // stream_b_thread_. Assumes stream.batch has already been rendered by a
    // preceding pre_decode(stream) + stream.batch->render() (done in
    // update_slots(), sequentially for both streams -- see the threading
    // model comment there for why pre_decode is not itself dual-threaded in
    // this stage). Also applies the lora/embeddings-per-batch setup that
    // used to live inline in update_slots(), now per-stream (was reading
    // the impl-level `ctx_tgt`/`batch` members, i.e. always stream A's).
    void run_stream_decode_loop(server_stream & stream) {
        server_batch & sbatch = *stream.batch;

        GGML_ASSERT(sbatch.slot_batched || sbatch.size() == 0);

        if (sbatch.slot_batched) {
            auto & slot_batched      = sbatch.slot_batched;
            auto & alora_scale       = sbatch.alora_scale;
            auto & alora_disabled_id = sbatch.alora_disabled_id;

            // TODO @ngxson : alora handling is too messy, need to refactor it to be more clear and maintainable
            // apply lora, only need to do it once per batch
            common_set_adapter_lora(stream.ctx_tgt, slot_batched->lora);

            // if the lora is temporarily disabled for an alora, re-enable it
            // for next time
            if (alora_scale > 0.0f) {
                SRV_DBG("re-enabling alora with scale %f\n", alora_scale);
                slot_batched->lora[alora_disabled_id].scale = alora_scale;
            }

            // MAD-LAB: segment_client is guaranteed null whenever
            // n_pipeline_streams >= 2 (init() refuses --segment-manifest +
            // --pipeline-streams together), so this is dead-but-correct at
            // N=2 and unchanged at N=1.
            llama_set_embeddings(stream.ctx_tgt, slot_batched->need_embd() ||
                (segment_client && segment_client->has_remote_segments()));
        }

        if (segment_client && segment_client->has_remote_segments()) {
            sbatch.set_all_output();
        }

        llama_batch batch_view;
        int32_t off_next = 0;
        int32_t n_batch = llama_n_batch(stream.ctx_tgt);
        for (int32_t off = 0; off < sbatch.size(); off = off_next) {
            const int32_t n_tokens = std::min(n_batch, sbatch.size() - off);
            try {
                scoped_timer t(t_decode, n_decode);
                // TODO @ngxson : maybe handle n_batch == 1 here instead of inside decode()

                batch_view = sbatch.get_view(off, n_tokens);
                const auto wp_step_t0 = wp_step_stats_enabled() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
                bool ok = decode(stream, n_batch, off, batch_view);
                // the verify decode of this step is enqueued: now hand the previous step's responses to the queue
                flush_deferred_sends();
                if (wp_step_stats_enabled()) {
                    auto & st = wp_step_stats();
                    st.tick_trunk_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - wp_step_t0).count();
                    st.tick_gc_ns += stream.ctx_tgt->wp_last_graph_compute_ns();
                    st.tick_last_n_tokens = n_tokens;
                    st.tick_n_decodes++;
                    st.tick_n_tokens += n_tokens;
                    for (int32_t i = off; i < off + n_tokens; ++i) {
                        if (sbatch.tokens[i].is_prompt) {
                            st.tick_n_prompt++;
                            break;
                        }
                    }
                }
                drain_paged_fingerprints(stream.ctx_tgt);
#ifdef DEBUG_TIMINGS
                llama_synchronize(stream.ctx_tgt);
#endif

                if (ok) {
                    // move the head of the batch forward with the number of tokens we just processed
                    off_next = off + n_tokens;

                    // MAD-LAB: snapshot checkpoints need the whole batch in this one decode call
                    for (server_slot * slot_ptr : stream.slots) {
                        server_slot & slot_ckpt = *slot_ptr;
                        if (!slot_ckpt.snap_ckpt_pending) {
                            continue;
                        }

                        slot_ckpt.snap_ckpt_pending = false;

                        if (off == 0 && n_tokens == sbatch.size() && sbatch.size() == slot_ckpt.snap_ckpt_batch) {
                            slot_ckpt.snap_ckpt_deferred = true; // created in post_decode()
                        }
                    }

                    // on successful decode, restore the original batch size
                    n_batch = llama_n_batch(stream.ctx_tgt);
                } else {
                    // try again with the updated n_batch
                    continue;
                }
            } catch (const std::exception & e) {
                SRV_ERR("decode() failed: %s\n", e.what());
                abort_all_slots(stream, "decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }

            try {
                scoped_timer t(t_post_decode, n_post_decode);
                const auto wp_step_t0 = wp_step_stats_enabled() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
                {
                    srv_step_scope t_pd("post_decode");
                    defer_sends_window = defer_sends_enabled;
                    try {
                        post_decode(stream, n_tokens, off, batch_view);
                    } catch (...) {
                        defer_sends_window = false;
                        throw;
                    }
                    defer_sends_window = false;
                }
                if (wp_step_stats_enabled()) {
                    wp_step_stats().tick_accept_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - wp_step_t0).count();
                }
            } catch (const std::exception & e) {
                SRV_ERR("post_decode() failed: %s\n", e.what());
                abort_all_slots(stream, "post_decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }
        }
    }

    // realtime conversations (SERVER_TASK_TYPE_REALTIME) drive their own decode loop, see server_realtime_slot
    void process_realtime_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || !slot.rt) {
                return;
            }
            if (!slot.rt->update()) {
                send_error(slot, slot.rt->error, slot.rt->error_type);
                slot.release();
                return;
            }
            slot.audio_wait = slot.rt->is_idle();
        });
    }

    void process_tts_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || slot.task->type != SERVER_TASK_TYPE_TTS) {
                return;
            }

            llama_set_embeddings(slot.ctx_tgt, true);

            if (slot.state == SLOT_STATE_PROCESSING_PROMPT) {
                const int32_t ret = slot.tts.ctx.step_prompt(llama_n_batch(slot.ctx_tgt));
                if (ret < 0) {
                    send_error(slot, "TTS prompt processing failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (ret == 0) {
                    // done prompt, do sample and save h_state_prompt
                    slot.tts.sampled = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, -1);
                    common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
                    const float * h_embd = llama_get_embeddings_ith(slot.ctx_tgt, -1);
                    slot.tts.h_state_prompt.assign(h_embd, h_embd + llama_model_n_embd(model_tgt));
                    slot.tts.h_state = slot.tts.h_state_prompt.data();
                    slot.state = SLOT_STATE_GENERATING;
                }
                return;
            }

            const int32_t n_predict = slot.tts.ctx.max_frames(slot.n_predict_max);
            if (slot.tts.stop || slot.tts.n_decoded >= n_predict) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                // generation truly ends here: force out any sub-window remainder still buffered
                if (slot.tts.ctx.flush() != 0 || slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "failed to finalize TTS output", ERROR_TYPE_SERVER);
                } else {
                    send_tts_result(slot, sample_rate, data, data_len, true);
                }
                slot.release();
                return;
            }

            const float * h_state_next = nullptr;
            bool          stop         = false;
            if (slot.tts.ctx.step_gen(slot.tts.sampled, slot.tts.h_state, &h_state_next, &stop) != 0) {
                send_error(slot, "TTS generation failed", ERROR_TYPE_SERVER);
                slot.release();
                return;
            }
            if (h_state_next == nullptr) {
                // end-of-speech without a new frame (e.g. pocket-tts eos head)
                slot.tts.stop = true;
                return;
            }
            slot.tts.h_state = h_state_next;
            slot.tts.n_decoded++;
            slot.tts.stop = stop;

            if (!stop) {
                slot.tts.sampled = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, -1);
                common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
            }

            if (slot.task->params.stream) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                if (slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "TTS streaming output failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (data_len > 0) {
                    send_tts_result(slot, sample_rate, data, data_len, false);
                }
            }
        });
    }

    // MAD-LAB DS4-Flash pipeline-streams (stage 2): body of stream_b_thread_.
    // Parked on stream_b_cv_ waiting for stream_b_has_work_; runs exactly
    // run_stream_decode_loop(stream_b) (pre_decode/render for stream B
    // already happened on the main thread before this was signaled -- see
    // update_slots()); signals stream_b_done_cv_ when finished. Exits when
    // stream_b_thread_stop_ is set (destroy()).
    void stream_b_thread_main() {
        tl_is_stream_b_thread() = true;
        for (;;) {
            std::unique_lock<std::mutex> lock(stream_b_mtx_);
            stream_b_cv_.wait(lock, [this] {
                return stream_b_thread_stop_.load() || stream_b_has_work_;
            });
            if (stream_b_thread_stop_.load() && !stream_b_has_work_) {
                return;
            }
            stream_b_has_work_ = false;
            lock.unlock();

            const int64_t tb0 = ggml_time_us();
            try {
                run_stream_decode_loop(stream_b);
            } catch (const std::exception & e) {
                SRV_ERR("stream B decode loop failed: %s\n", e.what());
            }
            // MAD-LAB: stream B has no explicit warmup pass (common_init_from_params only warms ctx_tgt), so the
            // first completed stream B decode loop is logged as its "warmup" point. Stream B thread only.
            {
                static bool s_mem_logged_first_b = false;
                if (!s_mem_logged_first_b) {
                    s_mem_logged_first_b = true;
                    pipeline_streams_mem_log("after first stream B warmup");
                }
            }
            ps_b_t0_.store(tb0);
            ps_b_t1_.store(ggml_time_us());

            lock.lock();
            stream_b_done_ = true;
            lock.unlock();
            stream_b_done_cv_.notify_one();
        }
    }

    // MAD-LAB DS4-Flash pipeline-streams (stage 1): pre_decode() reads ONLY
    // through `stream` now, via the shadow locals right below -- no member
    // access to ctx_tgt/ctx_dft/model_dft/spec/ctx_tgt_seq_rm_type/
    // ctx_dft_seq_rm_type/batch/slots/paged_admit_rotor survives past this
    // point in the function; every one of those names is redeclared here to
    // alias the struct instead, so ordinary C++ name lookup routes every
    // existing reference in the ~800-line body below to `stream` with zero
    // further textual changes, EXCEPT the handful the compiler forces
    // because the shadow's type differs from the member's (see the two
    // `slots` fixups below, and the `spec.get()` -> `spec` fixups, both
    // marked MAD-LAB inline). This is a pure parameterization: no branch,
    // no reordering, no new logic -- called once, unconditionally, with
    // stream_a, whether n_pipeline_streams is 1 or >= 2.
    void pre_decode(server_stream & stream) {
        llama_context * const ctx_tgt   = stream.ctx_tgt;
        llama_context * const ctx_dft   = stream.ctx_dft;
        common_speculative * const spec = stream.spec;
        const common_context_seq_rm_type ctx_tgt_seq_rm_type = stream.ctx_tgt_seq_rm_type;
        const common_context_seq_rm_type ctx_dft_seq_rm_type = stream.ctx_dft_seq_rm_type;
        server_batch & batch = *stream.batch;
        uint64_t & paged_admit_rotor = stream.paged_admit_rotor;
        int32_t & n_empty_consecutive = stream.n_empty_consecutive;
        // MAD-LAB: was `std::vector<server_slot> & slots` (the impl
        // member); now this stream's slot list. Type change is
        // deliberate -- iterate(slots, ...) below auto-resolves to the
        // std::vector<server_slot*> overload (same callback signature, zero
        // body change); any bare `for (auto & slot : slots)` would instead
        // fail to compile (slot becomes server_slot*), which is exactly how
        // the two direct-index sites below were found and fixed.
        std::vector<server_slot *> & slots = stream.slots;
        if (ikf_chain_env() && &stream == &stream_a) {
            ikf_chain.verify_ok = false; // set again below if this tick builds a full-width verify batch
        }

        // apply context-shift if needed
        // TODO: simplify and improve
        iterate(slots, [&](server_slot & slot) {
            if (slot.task && (slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME)) {
                // TTS and realtime conversation slots drive their own decode loop, never enter the shared batch
                return;
            }
            if (slot.state == SLOT_STATE_GENERATING && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
                if (!params_base.ctx_shift) {
                    // this check is redundant (for good)
                    // we should never get here, because generation should already stopped in process_token()
                    send_error(slot, "context shift is disabled", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                if (mctx) {
                    // we should never reach this because params_base.ctx_shift is automatically disabled if mmproj is loaded
                    // we don't support ctx_shift because an image chunk may contains multiple tokens
                    GGML_ABORT("not supported by multimodal");
                }

                if (slot.task->is_parent() || slot.task->is_child()) {
                    send_error(slot, "context shift cannot be used for shared prompt", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                // Shift context
                int n_keep = slot.task->params.n_keep < 0 ? slot.task->n_tokens() : slot.task->params.n_keep;

                if (add_bos_token) {
                    n_keep += 1;
                }

                n_keep = std::min(slot.n_ctx - 4, n_keep);

                const int n_left    = slot.prompt.n_tokens() - n_keep;
                int       n_discard = slot.task->params.n_discard ? slot.task->params.n_discard : (n_left / 2);

                // ref: https://github.com/ggml-org/llama.cpp/pull/24786
                n_discard = std::clamp(n_discard, 0, std::max(0, n_left - 1));

                SLT_WRN(slot, "slot context shift, n_keep = %d, n_left = %d, n_discard = %d\n", n_keep, n_left, n_discard);

                // MAD-122/125: capture a semantic fingerprint of the tokens
                // about to be shifted out so a future query can pull the chunk
                // back via restore_semantic. Fires only when
                // --kv-tier-semantic-index is set AND the active memory is the
                // tier wrapper. The wrapper's seq_rm-time K/V backup runs
                // separately on the seq_rm call below; this attaches the
                // fingerprint to that backup.
                if (auto * mt_tier = dynamic_cast<mt::llama_memory_tiered *>(llama_get_memory(ctx_tgt))) {
                    if (!params_base.kv_semantic_index.empty() && !slot.prompt.tokens.has_mtmd && n_keep >= 0) {
                        const auto & toks = slot.prompt.tokens.get_text_tokens();
                        llama_kv_cache_paged * paged_cache = params_base.kv_tier_paged_blocks
                            ? mt_get_paged_cache(llama_get_memory(ctx_tgt)) : nullptr;
                        const int n_fp = mt_record_fingerprints_for_range(
                            mt_tier, paged_cache, ctx_tgt, slot.stream_slot_idx, toks, n_keep, n_keep + n_discard, // MAD-LAB: stream-local seq id
                            (uint32_t) params_base.kv_tier_paged_block_size);
                        if (n_fp > 0) {
                            SLT_INF(slot, "tier semantic: %d %s fingerprint(s) [%d,%d) for context shift\n",
                                    n_fp,
                                    paged_cache ? "paged-block" : "chunk",
                                    n_keep, n_keep + n_discard);
                        }
                    }
                }

                // slot.mem covers both the target and draft contexts (upstream 2026-07-31).
                slot.mem.seq_rm (slot.stream_slot_idx, n_keep            , n_keep + n_discard);
                slot.mem.seq_add(slot.stream_slot_idx, n_keep + n_discard, slot.prompt.tokens.pos_next(), -n_discard);

                // add generated tokens to cache
                // ref: https://github.com/ggml-org/llama.cpp/pull/16818#discussion_r2473269481
                {
                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                    llama_tokens new_tokens = slot.prompt.tokens.get_tokens(); // copy
                    for (size_t i = n_keep + n_discard; i < new_tokens.size(); i++) {
                        new_tokens[i - n_discard] = new_tokens[i];
                    }

                    new_tokens.resize(slot.prompt.tokens.size() - n_discard);

                    slot.prompt.clear();
                    slot.prompt.tokens.insert(new_tokens);
                }

                slot.prompt.checkpoints.clear();
                slot.truncated = true;
            }
        });

        // start populating the batch for this iteration
        batch.clear();

        // track if given slot can be batched with slots already in the batch
        auto & slot_batched = batch.slot_batched;

        // MAD-120 Phase 2: paged-attn admission control. Track which seq
        // ids have already been admitted to this iteration's batch. Each
        // slot we want to add is gated by llama_memory_paged_can_admit;
        // if hot can't fit it alongside the already-admitted set, the
        // slot is preempted (whole-slot evict to warm) and skipped this
        // iteration. A non-paged backend short-circuits can_admit to
        // true, so this is a no-op there. paged_evicted_this_iter tracks
        // anyone we sent to warm so we don't try to admit them right
        // back in the prefill loop below.
        //
        // Anti-starvation: rotate which slot is iterated first across
        // admission decisions. Without this, with 4 slots and hot fitting
        // only 3, slot 3 always loses the admission race because it's
        // evaluated last and the first three fill the budget. Applied to
        // the admission pass only (where slots compete for hot); the
        // draft-params collection pass is read-only state gathering and
        // runs in natural order.
        llama_memory_t mem_for_admit = llama_get_memory(ctx_tgt);
        std::vector<llama_seq_id> paged_admitted;
        std::vector<llama_seq_id> paged_evicted_this_iter;
        paged_admitted.reserve(slots.size());

        // MAD-LAB: paged_admit_rotor is stream.paged_admit_rotor now (shadowed
        // above), not a function-local static -- see the server_stream comment.
        const size_t    n_slots_total     = slots.size();
        const size_t    rotor_off         = (n_slots_total > 0)
                                                ? (size_t)(paged_admit_rotor % n_slots_total)
                                                : 0;
        ++paged_admit_rotor;

        // MAD-LAB: slots[i] is now server_slot* (stream-scoped vector), so
        // this needs a dereference where it didn't before -- the compiler
        // caught this one (return type server_slot& vs the pointer the old
        // body would have produced).
        auto rotated_slot = [&](size_t i) -> server_slot & {
            return *slots[(rotor_off + i) % n_slots_total];
        };

        std::vector<server_slot *> generating;
        std::vector<server_slot *> drafting;


        // determine which slots are generating and drafting
        iterate(slots, [&](server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                return;
            }

            if (slot.audio_stream && !slot_audio_step(slot)) {
                return; // waiting for audio, or the stream ended
            }

            // check if we can batch this slot with the previous one
            if (!slot_batched) {
                slot_batched = &slot;
            } else if (!slot_batched->can_batch_with(slot)) {
                return;
            }

            generating.push_back(&slot);

            if (spec) {
                common_speculative_get_draft_params(spec, slot.stream_slot_idx).drafting = false; // MAD-LAB: spec is now a raw ptr

                const bool use_ckpt_tgt = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
                const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

                const int n_draft_max = slot.get_n_draft_max();

                // DSPARK_ADAPT: a slot parked at k=0 skips the drafter (probing now and then); no fresh draft then
                const bool adapt_skip = common_spec_adapt_get().on && slot.spec_draft.empty() &&
                        !common_spec_adapt_get().allow_draft(slot.stream_slot_idx);

                if (n_draft_max > 0 && !adapt_skip) {
                    GGML_ASSERT(slot.can_speculate());

                    // stale candidates: a replay never reads them, a new draft refills them
                    slot.spec_draft_q.clear();
                    slot.spec_draft_conf.clear();

                    if (!slot.spec_draft.empty()) {
                        // we have a previous (partial) draft to reuse
                        if (use_ckpt_tgt) {
                            GGML_ASSERT(!slot.spec_ckpt.empty());
                        }
                    } else {
                        GGML_ASSERT(slot.spec_i_batch.empty());
                        wp_spec_timers::scope tm_setup(wp_spec_timers::PH_SETUP_PER_SLOT);

                        slot.spec_ckpt.update_pos(
                                slot.prompt.n_tokens(),
                                llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.stream_slot_idx),
                                llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.stream_slot_idx));
                        slot.spec_ckpt.data_spec.clear();
                        common_speculative_get_state(spec, slot.stream_slot_idx, slot.spec_ckpt.data_spec);

                        if (use_ckpt_dft) {
                            slot.spec_ckpt.update_dft(ctx_dft, slot.stream_slot_idx, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                        }

                        slot.spec_prompt = slot.prompt.tokens.get_text_tokens();

                        const bool spec_reject = slot.use_spec_rejection();

                        common_speculative_get_draft_params(spec, slot.stream_slot_idx) = { // MAD-LAB: spec is now a raw ptr
                            /* .drafting = */ true,
                            /* .n_max    = */ n_draft_max,
                            /* .pos0     = */ slot.prompt.tokens.pos_next(),
                            /* .id_last  = */ slot.sampled,
                            /* .prompt   = */ &slot.spec_prompt,
                            /* .result   = */ &slot.spec_draft,
                            /* .result_q = */ spec_reject ? &slot.spec_draft_q : nullptr,
                            /* .temp     = */ slot.task->params.sampling.temp,
                            /* .seed     = */ slot.task->params.sampling.seed,
                        };
                        common_speculative_get_draft_params(spec, slot.stream_slot_idx).result_conf = &slot.spec_draft_conf;
                        slot.spec_draft_lookup.clear();
                        slot.spec_src = 0;
                        common_speculative_get_draft_params(spec, slot.stream_slot_idx).result_lookup = &slot.spec_draft_lookup;
                        common_speculative_get_draft_params(spec, slot.stream_slot_idx).n_solo =
                                (server_nmax_adapt().hi > 0 && slot.adapt_hi) ? server_nmax_adapt().hi : 0;

                        // MAD-LAB: ask the drafter to sample its chain when the request can be verified
                        // by speculative sampling (temp > 0, plain sampler chain); greedy otherwise.
                        if (params_base.speculative.draft.sampling == COMMON_SPECULATIVE_DRAFT_SAMPLING_STOCHASTIC &&
                                slot.task && common_sampler_spec_sampling_ok(slot.smpl.get())) {
                            auto & dp = common_speculative_get_draft_params(spec, slot.stream_slot_idx);
                            dp.dspark_temp = slot.task->params.sampling.temp;
                            dp.noise_seed  = ((uint64_t) slot.spec_accept_rng() << 32) | (uint64_t) slot.spec_accept_rng();
                            dp.dspark_q    = &slot.spec_dspark_q;
                        }

                        drafting.push_back(&slot);
                    }
                }
            }
        });

        // generate the actual drafts (if any)
        if (!drafting.empty()) {
            const int64_t t0 = spec_phase ? ggml_time_us() : 0;
            const auto wp_step_t0 = wp_step_stats_enabled() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
            const auto adapt_t_dr0 = std::chrono::steady_clock::now();
            {
                srv_step_scope t_draft("draft_call");
                yield_or_run([&]() {
                    common_speculative_draft(spec); // MAD-LAB: spec is now a raw ptr
                });
            }
            if (common_spec_adapt_get().on && !common_spec_alloc_get().on) {
                srv_step_scope t_adapt("adapt_plan");
                // DSPARK_ADAPT: global (all slots) draft-length selection, after the batched draft call
                auto & adapt = common_spec_adapt_get();
                adapt.observe_draft(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - adapt_t_dr0).count(),
                        (int) drafting.size());
                std::vector<common_spec_adapt::entry> es;
                std::vector<server_slot *> es_slot;
                for (auto * s : drafting) {
                    if (!s->spec_draft.empty()) {
                        es.push_back({ (int) s->stream_slot_idx, (int) s->spec_draft.size() });
                        es_slot.push_back(s);
                    }
                }
                if (!es.empty()) {
                    std::vector<int> ks;
                    adapt.plan(es, (int) generating.size(), (int) drafting.size(), ks);
                    for (size_t i = 0; i < es_slot.size(); ++i) {
                        es_slot[i]->spec_dynw_truncate((size_t) ks[i]); // 0 -> plain decode for that slot
                    }
                }
            }
            wp_spec_timers::step_done();
            if (server_spec_dynw_enabled() && generating.size() >= (size_t) server_spec_dynw_min_batch()) {
                // WP_SPEC_DYNW_COMMON=1: one width per step (max over the drafting slots) bounds the verify shapes
                size_t w_common = 0;
                for (auto * s : drafting) {
                    w_common = std::max(w_common, s->spec_dynw_width());
                }
                for (auto * s : drafting) {
                    s->spec_dynw_truncate(server_spec_dynw_common() ? w_common : s->spec_dynw_width());
                }
            }
            // WP_SPEC_BUSY_NMAX: with >= WP_SPEC_BUSY_MIN generating slots, cap every draft at N tokens
            if (server_spec_busy_nmax() > 0 && generating.size() >= (size_t) server_spec_busy_min()) {
                for (auto * s : drafting) {
                    s->spec_dynw_truncate((size_t) server_spec_busy_nmax());
                }
            }
            if (common_spec_alloc_get().on) {
                // DFLASH2_ALLOC: verify width from the drafter's per-row confidences (greedy fast path only)
                auto & alloc = common_spec_alloc_get();
                std::vector<server_slot *> qual;
                std::vector<const std::vector<float> *> confs;
                std::vector<int> caps;
                int npast_max = 0;   // DFLASH2_ALLOC regime: context position of the deepest drafting slot
                for (auto * s : drafting) {
                    if (s->spec_draft.empty()) {
                        continue;
                    }
                    caps.push_back((int) s->spec_draft.size());
                    npast_max = std::max(npast_max, (int) s->prompt.n_tokens());
                    // greedy drafts only: a sampled draft (draft q present) keeps the stochastic verify path
                    if (s->spec_draft_conf.size() != s->spec_draft.size() ||
                            !s->spec_draft_q.empty() || s->spec_dspark_q.n() > 0) {
                        continue;
                    }
                    qual.push_back(s);
                    confs.push_back(&s->spec_draft_conf);
                }
                if (qual.size() >= 2) {
                    // one common width for all drafting slots: equal verify rows per sequence -> one merged verify batch
                    const int k = alloc.choose_common(confs, caps, npast_max);
                    for (auto * s : drafting) {
                        if (s->spec_draft.empty()) {
                            continue;
                        }
                        s->spec_dynw_truncate((size_t) k); // 0 -> plain decode for all slots
                        s->spec_draft_conf.resize(std::min(s->spec_draft_conf.size(), (size_t) k));
                    }
                } else if (qual.size() == 1) {
                    auto * s = qual[0];
                    double r_d = 0.0;
                    const int k = alloc.choose(s->spec_draft_conf.data(), (int) s->spec_draft_conf.size(), (int) s->prompt.n_tokens(), &r_d);
                    // DFLASH2_LOOKUP: the parked lookup draft replaces the DFlash2 draft when its expected tokens per ms are higher
                    int k_l = 0;
                    double r_l = 0.0;
                    if (!s->spec_draft_lookup.empty()) {
                        double pl[8];
                        s->lk_probs(pl);
                        k_l = alloc.choose_lookup(pl, (int) std::min<size_t>(s->spec_draft_lookup.size(), 7), (int) s->prompt.n_tokens(), &r_l);
                    }
                    if (k_l > 0 && r_l > r_d) {
                        s->spec_draft.assign(s->spec_draft_lookup.begin(), s->spec_draft_lookup.begin() + k_l);
                        s->spec_draft_conf.clear();
                        s->spec_src = 1;
                    } else {
                        s->spec_dynw_truncate((size_t) k); // 0 -> plain decode for that slot
                        s->spec_draft_conf.resize(std::min(s->spec_draft_conf.size(), (size_t) k));
                    }
                }
            }
            if (wp_step_stats_enabled()) {
                auto & st = wp_step_stats();
                st.tick_draft_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - wp_step_t0).count();
                st.tick_n_draft_decodes += common_speculative_last_n_draft_decodes(spec);
            }
            if (spec_phase) {
                size_t n_drafted = 0;
                for (const auto * s : drafting) {
                    n_drafted += s->spec_draft.size();
                }
                SRV_INF("SPECPHASE draft_us=%" PRId64 " n_drafted=%zu\n", ggml_time_us() - t0, n_drafted);
            }
        }

        // make checkpoints if needed
        const int64_t t_ckpt0 = spec_phase ? ggml_time_us() : 0;
        iterate(drafting, [&](server_slot & slot) {
            auto & draft = slot.spec_draft;
            auto & ckpt  = slot.spec_ckpt;

            slot.stats.n_draft_tokens += draft.size();
            slot.adapt_last_nd = (int32_t) draft.size();

            // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
            const bool use_ckpt_dft_full = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

            if (ctx_dft) {
                if (use_ckpt_dft_full) {
                    // fork: a failed restore degrades (as before the sync) instead of aborting the server
                    if (!ckpt.load_dft(ctx_dft, slot.stream_slot_idx, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
                        SLT_WRN(slot, "%s", "failed to restore the draft context checkpoint\n");
                    }
                }

                if (!llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.stream_slot_idx, ckpt.pos_max + 1, -1)) {
                    GGML_ABORT("failed to remove sequence %d\n", slot.stream_slot_idx);
                }
            }

            if (!draft.empty()) {
                const bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                   (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_tgt));

                const bool use_ckpt_dft =
                   (ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_dft));

                if (use_ckpt_tgt) {
                    //const int64_t t_start = ggml_time_us();

                    ckpt.update_tgt(ctx_tgt, slot.stream_slot_idx, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

                    //const int64_t t_total = ggml_time_us() - t_start;
                    //printf("checkpoint total: %f ms\n", t_total / 1000.0);

                    SLT_DBG(slot, "created speculative checkpoint (pos_min = %d, pos_max = %d, n_tokens = %d, size = %.3f MiB, draft = %.3f MiB)\n",
                            ckpt.pos_min, ckpt.pos_max, slot.prompt.n_tokens(),
                            (float) ckpt.size() / 1024 / 1024,
                            (float) ckpt.data_dft.size() / 1024 / 1024);
                }

                if (use_ckpt_dft) {
                    ckpt.update_dft(ctx_dft, slot.stream_slot_idx, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }
            }
        });
        if (spec_phase && !drafting.empty()) {
            SRV_INF("SPECPHASE ckpt_us=%" PRId64 "\n", ggml_time_us() - t_ckpt0);
        }

        // update the batch with the sampled/drafted tokens.
        // MAD-120: this is the admission pass — gate handle_last_sampled_token on
        // can_admit and iterate with anti-starvation rotation over the generating set.
        const auto wp_adm_t0 = wp_step_stats_enabled() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
        const size_t n_generating = generating.size();
        const size_t admit_rotor_off = (n_generating > 0)
                                           ? (size_t)(paged_admit_rotor % n_generating)
                                           : 0;
        const int32_t spec_const_width = server_spec_const_width();
        // admission runs in rotated order (fairness when the pool is full), but the admitted slots'
        // tokens are appended in seq-id order: a rotated batch order makes the sequential ubatch
        // split regroup the seqs and llama_context::output_reorder() then permute every logits row
        // back on the host (tens of MB per verify step)
        std::vector<server_slot *> admitted_gen;
        admitted_gen.reserve(n_generating);
        int32_t pending_rows = 0; // rows the admitted slots will append below
        for (size_t _i = 0; _i < n_generating; ++_i) {
            auto & slot = *generating[(admit_rotor_off + _i) % n_generating];

            const int32_t n_verify_tokens = slot.spec_draft.empty()
                ? 1
                : 1 + std::max(spec_const_width, (int32_t) slot.spec_draft.size());
            if (spec_const_width > 0 && !slot.spec_draft.empty() &&
                    batch.size() + pending_rows + n_verify_tokens > batch.n_tokens_alloc) {
                SLT_DBG(slot, "deferring constant-shape verify: need %d batch rows, have %d\n",
                        n_verify_tokens, batch.n_tokens_alloc - batch.size());
                continue;
            }

            // MAD-120: admission. Reserve the complete padded verify batch when enabled.
            if (!llama_memory_paged_can_admit(
                        mem_for_admit, slot.stream_slot_idx,
                        spec_const_width > 0 && !slot.spec_draft.empty() ? n_verify_tokens : 1,
                        paged_admitted.data(), paged_admitted.size())) {
                int n_evicted = llama_memory_paged_evict_seq(mem_for_admit, slot.stream_slot_idx);
                SLT_INF(slot, "MAD-120 preempt (decode): hot pool full, "
                              "evicted %d block(s) to warm; will retry next iter\n",
                              n_evicted);
                paged_evicted_this_iter.push_back(slot.stream_slot_idx);
                continue;
            }

            admitted_gen.push_back(&slot);
            paged_admitted.push_back(slot.stream_slot_idx);
            pending_rows += n_verify_tokens;
        }
        std::sort(admitted_gen.begin(), admitted_gen.end(), [](const server_slot * a, const server_slot * b) {
            return a->stream_slot_idx < b->stream_slot_idx;
        });
        {
            srv_step_scope t_bgen("batch_build_gen");
            for (server_slot * slot : admitted_gen) {
                slot->handle_last_sampled_token(batch);
            }
        }
        if (ikf_chain_env() && &stream == &stream_a) {
            // IKF_CHAIN: remember the verify shape for ikf_chain_try_begin(); full = W rows for every slot, nothing else
            const int32_t n_max_ikf = stream.spec != nullptr ? common_speculative_n_max(stream.spec) : 0;
            bool full = stream.spec != nullptr && n_max_ikf > 0 && !admitted_gen.empty() &&
                    (int32_t) batch.size() == pending_rows;
            ikf_chain.verify_seqs.clear();
            // the width actually verified (n_max + 1, or less when the drafter caps it, e.g. DSPARK_NMAX_SOLO for one slot);
            // every slot must have the same width
            int32_t w_ikf = 0;
            for (const server_slot * slot : admitted_gen) {
                ikf_chain.verify_seqs.push_back(slot->stream_slot_idx);
                const int32_t w = 1 + std::max(spec_const_width, (int32_t) slot->spec_draft.size());
                if (slot->spec_draft.empty() || (w_ikf != 0 && w != w_ikf) || w > n_max_ikf + 1) {
                    full = false;
                }
                w_ikf = w;
            }
            ikf_chain.verify_width = w_ikf;
            ikf_chain.verify_ok    = full;
        }
        if (wp_step_stats_enabled()) {
            wp_step_stats().tick_sub.admit_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - wp_adm_t0).count();
        }

        // process in chunks of params.n_batch
        int32_t n_batch  = llama_n_batch(ctx_tgt);
        int32_t n_ubatch = llama_n_ubatch(ctx_tgt);

        auto & alora_scale       = batch.alora_scale;
        auto & alora_disabled_id = batch.alora_disabled_id;

        // next, batch any pending prompts without exceeding n_batch
        if (params_base.cont_batching || batch.size() == 0) {
            bool add_ok = true; // false means the batch is full, skip remaining slots

            // Preserve anti-starvation rotation: feed iterate() a snapshot of
            // slots in rotated order (rotated_slot/n_slots_total, defined above)
            // instead of slots' natural order, so one client can't perpetually
            // win first dibs on batch capacity.
            std::vector<server_slot *> rotated_slots;
            rotated_slots.reserve(n_slots_total);
            for (size_t _j = 0; _j < n_slots_total; ++_j) {
                rotated_slots.push_back(&rotated_slot(_j));
            }

            iterate(rotated_slots, [&](server_slot & slot) {
                if (!add_ok || batch.size() >= n_batch) {
                    return; // batch is full, skip remaining slots
                }

                if (!slot.is_processing() || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                    return;
                }

                // check if we can batch this slot with the previous one
                if (slot_batched && !slot_batched->can_batch_with(slot)) {
                    return;
                }

                // check if this is a child slot
                if (slot.state == SLOT_STATE_WAIT_OTHER) {
                    SLT_DBG(slot, "%s", "waiting for parent slot to complete\n");
                    SLT_DBG(slot, "%s", "__TEST_TAG_WAIT_PARENT_SLOT__\n");
                    return;
                }

                // no prompt, the rows come from the audio stream
                if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
                    return;
                }

                // MAD-120 Phase 2: paged-attn admission control for prefill.
                // We use the slot's full prompt size as a conservative
                // estimate of the new tokens this slot wants to add. If
                // the candidate's working set wouldn't fit alongside the
                // already-admitted seqs, evict the candidate and skip it
                // this iteration.
                if (slot.is_processing() && (slot.state == SLOT_STATE_PROCESSING_PROMPT ||
                                              slot.state == SLOT_STATE_STARTED)) {
                    const uint32_t n_new_est = slot.task ? (uint32_t) slot.task->n_tokens() : 0;
                    if (!llama_memory_paged_can_admit(
                                mem_for_admit, slot.stream_slot_idx, n_new_est,
                                paged_admitted.data(), paged_admitted.size())) {
                        // Already evicted above? skip the duplicate evict.
                        bool already = false;
                        for (auto sid : paged_evicted_this_iter) {
                            if (sid == slot.stream_slot_idx) { already = true; break; }
                        }
                        int n_evicted = 0;
                        if (!already) {
                            n_evicted = llama_memory_paged_evict_seq(mem_for_admit, slot.stream_slot_idx);
                            SLT_INF(slot, "MAD-120 preempt (prefill): hot pool full, "
                                          "evicted %d block(s) to warm; will retry next iter\n",
                                          n_evicted);
                            paged_evicted_this_iter.push_back(slot.stream_slot_idx);
                        }

                        // MAD-141: deadlock break. evict_seq returns 0 when
                        // the slot has no GPU-resident blocks to give back —
                        // typically because nothing has been prefilled yet
                        // and the prompt itself is too large for the hot
                        // budget. Without this guard the slot loops forever
                        // until the upstream n_empty_consecutive safety
                        // abort fires and crashes the server. Track
                        // consecutive no-progress preempt iterations and
                        // fail the request cleanly once it's clearly stuck.
                        constexpr int32_t kPagedPreemptDeadlockThreshold = 4;
                        if (n_evicted <= 0) {
                            ++slot.paged_preempt_no_progress_count;
                            if (slot.paged_preempt_no_progress_count >= kPagedPreemptDeadlockThreshold) {
                                SLT_ERR(slot,
                                        "MAD-141: paged admission stuck for %d iters with no eviction "
                                        "progress (n_new_est=%u). Prompt does not fit alongside the "
                                        "live workload. Failing request.\n",
                                        slot.paged_preempt_no_progress_count, n_new_est);
                                send_error(slot,
                                           string_format(
                                               "paged KV admission could not fit a %u-token request "
                                               "alongside the active workload after %d retries. "
                                               "Reduce the prompt or wait for slots to drain.",
                                               n_new_est, slot.paged_preempt_no_progress_count),
                                           ERROR_TYPE_SERVER);
                                slot.release();
                                // Releasing a deadlocked slot IS progress — reset
                                // the empty-batch streak so the upstream safety
                                // abort doesn't fire on this same iteration just
                                // because we haven't built a token batch yet.
                                n_empty_consecutive = 0;
                                return;
                            }
                        }
                        return;
                    }
                    // Slot was admitted — any prior no-progress streak ends here.
                    slot.paged_preempt_no_progress_count = 0;
                    paged_admitted.push_back(slot.stream_slot_idx);
                }

                // this slot still has a prompt to be processed
                if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED) {
                    const auto & input_tokens = slot.task->tokens;

                    // used to determine the number of tokens added to the batch for the current slot
                    const auto n_tokens_prev = batch.size();

                    // TODO: maybe move branch to outside of this loop in the future
                    {
                    wp_ss_timer t_lk(&wp_step_stats().tick_sub.lookup_ns);
                    if (slot.state == SLOT_STATE_STARTED) {
                        slot.stats.update_prompt_start();

                        slot.state = SLOT_STATE_PROCESSING_PROMPT;

                        // MAD-LAB: hand the whole text prompt to the model up front (positions = token
                        // index), so DeepSeek-4.1 can prefetch the next ubatch's engram pages while the
                        // current one computes. Media prompts are skipped (their positions do not map 1:1).
                        if (!input_tokens.has_mtmd) {
                            const llama_tokens hint_toks = input_tokens.get_text_tokens();
                            llama_set_prompt_hint(slot.ctx_tgt, slot.stream_slot_idx, hint_toks.data(), hint_toks.size());
                        }

                        SLT_TRC(slot, "new prompt, n_ctx_slot = %d, n_keep = %d, task.n_tokens = %d\n",
                                slot.n_ctx, slot.task->params.n_keep, slot.task->n_tokens());

                        // print prompt tokens (for debugging)
                        /*if (1) {
                            // first 16 tokens (avoid flooding logs)
                            for (int i = 0; i < std::min<int>(16, input_tokens.size()); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        } else {
                            // all
                            for (int i = 0; i < (int) input_tokens.size(); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        }*/

                        // keep track how many tokens we can reuse from the previous state
                        int n_past = 0;

                        // empty prompt passed -> release the slot and send empty response
                        if (input_tokens.empty()) {
                            SLT_WRN(slot, "%s", "empty prompt - releasing slot\n");

                            slot.print_timings();
                            send_final_response(slot);
                            slot.release();

                            return;
                        }

                        // TODO: support memory-less logits computation
                        // a decision reads its logits from the one batch of its prompt
                        if (slot.task->need_logits() && !llama_get_memory(ctx_tgt) && slot.task->type != SERVER_TASK_TYPE_DECISION) {
                            send_error(slot, "the current context does not support logits computation. skipping", ERROR_TYPE_SERVER);
                            slot.release();
                            return;
                        }

                        if (!slot.can_split()) {
                            if (slot.task->n_tokens() > n_ubatch) {
                                send_error(slot,
                                           string_format(
                                               "input (%d tokens) is too large to process. increase the physical batch "
                                               "size (current batch size: %d)",
                                               slot.task->n_tokens(), n_ubatch),
                                           ERROR_TYPE_SERVER);
                                slot.release();
                                return;
                            }

                            if (slot.task->n_tokens() > slot.n_ctx) {
                                send_error(
                                    slot,
                                    string_format(
                                        "input (%d tokens) is larger than the max context size (%d tokens). skipping",
                                        slot.task->n_tokens(), slot.n_ctx),
                                    ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }
                        } else {
                            if (slot.task->n_tokens() >= slot.n_ctx) {
                                send_error(slot,
                                           string_format("request (%d tokens) exceeds the available context size (%d "
                                                         "tokens), try increasing it",
                                                         slot.task->n_tokens(), slot.n_ctx),
                                           ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }

                            // mt:: tier semantic restore: BEFORE prefix-match,
                            // try to pull any semantically-similar warm-tier
                            // chunks back into hot. The restored content gets
                            // tagged with its original positions, so when
                            // get_common_prefix runs next it can extend its
                            // match if the new prompt happens to overlap
                            // with what was just restored. Fires only when
                            // --kv-tier-semantic-index is set and the wrapper
                            // is the active memory.
                            if (auto * mt_tier = dynamic_cast<mt::llama_memory_tiered *>(llama_get_memory(ctx_tgt))) {
                                if (!params_base.kv_semantic_index.empty() && !input_tokens.has_mtmd) {
                                    // MAD-122/125: paged-blocks routes through
                                    // llama_kv_cache_paged (the active tier
                                    // layer for hybrid+paged). Non-paged falls
                                    // back to the chunk-level wrapper path.
                                    llama_kv_cache_paged * paged_cache = params_base.kv_tier_paged_blocks
                                        ? mt_get_paged_cache(llama_get_memory(ctx_tgt)) : nullptr;

                                    // MAD-348: do NOT pay an embedder forward pass to
                                    // build a query vector for a search that provably
                                    // cannot return anything. restore_semantic_paged()
                                    // only acts on fingerprinted blocks that are mapped
                                    // and NOT already hot; if every block is resident,
                                    // it returns 0 no matter what the query vector is.
                                    //
                                    // This is not a micro-optimisation. The embed runs
                                    // SYNCHRONOUSLY on the single-threaded server loop
                                    // (measured: ~285 ms/call, CPU embedder), so every
                                    // wasted call stalls the batch carrying every other
                                    // slot's decode token. On a short-context, high
                                    // fan-out workload nothing is ever evicted, so this
                                    // fired on every request and restored nothing.
                                    const bool can_restore = paged_cache
                                        ? paged_cache->has_restorable_blocks(slot.stream_slot_idx)
                                        : true;  // chunk path has no cheap predicate; unchanged


                                    if (can_restore) {
                                        // Embed the new prompt (or its leading window).
                                        // bge-small caps at ~512 tokens; truncate the
                                        // prompt to that for the query embedding.
                                        const auto & qtoks = input_tokens.get_text_tokens();
                                        const int q_max = std::min<int>(512, (int) qtoks.size());
                                        if (q_max > 0) {
                                            llama_tokens q(qtoks.begin(), qtoks.begin() + q_max);
                                            const std::string qtext = common_detokenize(ctx_tgt, q, /*special=*/ false);
                                            const auto qemb = mt_tier->embed_text(qtext, mt::EmbedRole::Query);
                                            if (!qemb.empty()) {
                                                const uint32_t restored = paged_cache
                                                    ? paged_cache->restore_semantic_paged(
                                                          slot.stream_slot_idx, qemb,
                                                          params_base.kv_semantic_top_k,
                                                          params_base.kv_semantic_threshold)
                                                    : mt_tier->restore_semantic(
                                                          slot.stream_slot_idx, qemb,
                                                          params_base.kv_semantic_top_k,
                                                          params_base.kv_semantic_threshold);
                                                if (restored > 0) {
                                                    SLT_INF(slot, "tier semantic: restored %u positions/blocks via cosine search (%s path)\n",
                                                            restored,
                                                            paged_cache ? "paged-block" : "chunk");
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            // the outputs of a decision are read from one batch
                            const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;
                            if (n_decision_first >= 0 && slot.task->n_tokens() - n_decision_first > n_batch) {
                                send_error(slot,
                                           string_format("the question and its options (%d tokens) are too large to process. "
                                                         "increase the batch size (current batch size: %d)",
                                                         slot.task->n_tokens() - n_decision_first, n_batch),
                                           ERROR_TYPE_INVALID_REQUEST);
                                slot.release();
                                return;
                            }

                            if (slot.task->params.cache_prompt && !slot.task->is_stateless()) {
                                // reuse any previously computed tokens that are common with the new prompt
                                n_past = slot.prompt.tokens.get_common_prefix(input_tokens);

                                // the children start from the shared prefix, do not go past it
                                if (slot.task->n_tokens_shared > 0) {
                                    n_past = std::min(n_past, slot.task->n_tokens_shared);
                                }

                                // the outputs of a decision are read from the batch, so its first position must be evaluated
                                if (n_decision_first >= 0) {
                                    n_past = std::min(n_past, n_decision_first);
                                }

                                // if there is an alora invoked, don't cache after the invocation start
                                if (slot.alora_invocation_start > 0) {
                                    SLT_DBG(slot, "only caching to alora invocation start (n_past = %d, alora_invocation_start = %d)\n", n_past, slot.alora_invocation_start);
                                    n_past = std::min(n_past, slot.alora_invocation_start - 1);
                                }

                                const auto n_cache_reuse = slot.task->params.n_cache_reuse;

                                const bool can_cache_reuse =
                                    llama_memory_can_shift(llama_get_memory(ctx_tgt)) &&
                                    !slot.prompt.tokens.has_mtmd;

                                if (!can_cache_reuse && n_cache_reuse > 0) {
                                    SLT_WRN(slot, "cache reuse is not supported - ignoring n_cache_reuse = %d\n", n_cache_reuse);
                                }

                                // reuse chunks from the cached prompt by shifting their KV cache in the new position
                                if (can_cache_reuse && n_cache_reuse > 0) {
                                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                                    size_t head_c = n_past; // cache
                                    size_t head_p = n_past; // current prompt

                                    if (mctx) {
                                        // we should never reach this
                                        GGML_ABORT("not supported by multimodal");
                                    }

                                    SLT_DBG(slot, "trying to reuse chunks with size > %d, n_past = %d\n", n_cache_reuse, n_past);

                                    while (head_c < slot.prompt.tokens.size() &&
                                           head_p < input_tokens.size()) {

                                        size_t n_match = 0;
                                        while (head_c + n_match < slot.prompt.tokens.size() &&
                                               head_p + n_match < input_tokens.size()       &&
                                               slot.prompt.tokens[head_c + n_match] == input_tokens[head_p + n_match]) {
                                            n_match++;
                                        }

                                        if (n_match >= (size_t) n_cache_reuse) {
                                            SLT_TRC(slot, "reusing chunk with size %zu, shifting KV cache [%zu, %zu) -> [%zu, %zu)\n", n_match, head_c, head_c + n_match, head_p, head_p + n_match);
                                            //for (size_t i = head_p; i < head_p + n_match; i++) {
                                            //    SLT_DBG(slot, "cache token %3zu: %6d '%s'\n", i, prompt_tokens[i], common_token_to_piece(ctx_tgt, prompt_tokens[i]).c_str());
                                            //}

                                            const int64_t kv_shift = (int64_t) head_p - (int64_t) head_c;

                                            slot.mem.seq_rm (slot.stream_slot_idx, head_p, head_c);
                                            slot.mem.seq_add(slot.stream_slot_idx, head_c, head_c + n_match, kv_shift);

                                            for (size_t i = 0; i < n_match; i++) {
                                                slot.prompt.tokens.set_token(head_p + i, slot.prompt.tokens[head_c + i]);
                                                n_past++;
                                            }

                                            head_c += n_match;
                                            head_p += n_match;
                                        } else {
                                            head_c += 1;
                                        }
                                    }

                                    SLT_DBG(slot, "after context reuse, new n_past = %d\n", n_past);
                                }
                            } else {
                                // if we don't cache the prompt, we have to remove all previous tokens
                                n_past = 0;
                            }

                            if (segment_client && segment_client->has_remote_segments()) {
                                // v1: every request starts from a clean slate on every segment.
                                // Cross-segment prompt reuse is a later optimization; the
                                // reuse negotiation left head/segment state inconsistent and
                                // cost determinism (2026-08-15).
                                if (segment_cache_epoch == UINT64_MAX) {
                                    throw std::runtime_error("dense segment cache epoch is exhausted");
                                }
                                segment_client->reset(segment_session_id, ++segment_cache_epoch);
                                n_past = 0;
                            }

                            llama_pos pos_next = slot.prompt.tokens.pos_next(n_past);

                            // number of cached tokens shared with the new prompt, before any checkpoint is restored
                            const int n_prefix = n_past;

                            // ref: https://github.com/ggml-org/llama.cpp/pull/24110
                            const bool has_new_tokens = (n_past < slot.task->n_tokens());

                            if (n_past > 0 && n_past <= slot.prompt.n_tokens()) {
                                const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.stream_slot_idx);
                                if (pos_min == -1) {
                                    SLT_ERR(slot, "n_past = %d, slot.prompt.tokens.size() = %d, seq_id = %d, pos_min = %d\n", n_past, (int) slot.prompt.tokens.size(), slot.stream_slot_idx, pos_min);
                                    GGML_ABORT("pos_min == -1, but n_past > 0 - should not happen: https://github.com/ggml-org/llama.cpp/pull/13833#discussion_r2116181237");
                                }

                                // when the prompt prefix does not match, print the tokens around the mismatch
                                // this is useful for debugging prompt caching
                                if (slots_debug) {
                                    const int np0 = std::max<int>(n_past - slots_n_diff, 0);
                                    const int np1 = std::min<int>(n_past + slots_n_diff + 2, std::min(slot.prompt.tokens.size(), slot.task->tokens.size()));

                                    std::stringstream ss0;
                                    std::stringstream ss1;

                                    std::stringstream st0;
                                    std::stringstream st1;

                                    ss0 << "old: ... ";
                                    ss1 << "new: ... ";

                                    for (int i = np0; i < np1; i++) {
                                        if (i == n_past) {
                                            ss0 << " | ";
                                            ss1 << " | ";
                                        }

                                        {
                                            const auto token = slot.prompt.tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss0 << piece;
                                            st0 << std::setw(8) << token;
                                        }

                                        {
                                            const auto token = slot.task->tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss1 << piece;
                                            st1 << std::setw(8) << token;
                                        }
                                    }

                                    SLT_WRN(slot, "%s\n", ss0.str().c_str());
                                    SLT_WRN(slot, "%s\n", ss1.str().c_str());

                                    SLT_WRN(slot, "%s\n", st0.str().c_str());
                                    SLT_WRN(slot, "%s\n", st1.str().c_str());
                                }

                                // SYNC-TODO: verify DS4 stream checkpoint reuse after sync (pos_min_thold search moved upstream into server_prompt::get_reuse)
                                auto reuse = slot.prompt.get_reuse(n_past, has_new_tokens, n_swa_reuse, pos_min);

                                if (reuse.ckpt) {
                                    const auto & cur = *reuse.ckpt;

                                    // restore the context checkpoint (MAD-LAB: stream-local seq id)
                                    if (!cur.load_tgt(ctx_tgt, slot.stream_slot_idx, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) ||
                                        !cur.load_dft(ctx_dft, slot.stream_slot_idx, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
                                        // fork: never abort on a failed restore (upstream aborts unless the checkpoint came
                                        // from a slot file); fall back to full prompt re-processing, which is always safe
                                        if (cur.id_task == -1) {
                                            SLT_WRN(slot, "%s", "failed to load context checkpoint restored from a slot file\n");
                                        } else {
                                            SLT_WRN(slot, "failed to load context checkpoint (id_task = %d), falling back to full prompt re-processing\n", cur.id_task);
                                        }
                                        reuse = {};
                                    } else {
                                        // restore the draft's speculative state
                                        common_speculative_set_state(spec, slot.stream_slot_idx, cur.data_spec); // MAD-LAB: spec is now a raw ptr

                                        SLT_TRC(slot, "restored context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_past = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, reuse.n_past, (float) cur.size() / 1024 / 1024);
                                    }
                                }

                                if (reuse.n_past == 0 && !reuse.ckpt) {
                                    SLT_TRC(slot, "forcing full prompt re-processing due to lack of cache data (likely due to SWA or hybrid/recurrent memory, see %s)\n",
                                            "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055");
                                }

                                pos_next = reuse.pos_next;
                                n_past   = reuse.n_past;
                            }

                            {
                                // erase any checkpoints with pos_max > pos_next, or that cover tokens not shared with the new prompt
                                for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end();) {
                                    const auto & cur = **it;
                                    if (cur.pos_max > pos_next || cur.n_tokens > n_prefix) {
                                        SLT_TRC(slot, "erased invalidated context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_swa = %d, pos_next = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, n_swa, pos_next, (float) cur.size() / 1024 / 1024);
                                        it = slot.prompt.checkpoints.erase(it);
                                    } else {
                                        ++it;
                                    }
                                }
                            }
                        }

                        // [TAG_PROMPT_LOGITS]
                        if (n_past == slot.task->n_tokens() && n_past > 0) {
                            SLT_WRN(slot, "need to evaluate at least 1 token for each active slot (n_past = %d, task.n_tokens() = %d)\n", n_past, slot.task->n_tokens());
                            n_past--;
                            SLT_WRN(slot, "n_past was set to %d\n", n_past);
                        }

                        slot.stats.n_prompt_cached    = n_past;
                        slot.stats.n_prompt_processed = 0;

                        if (wp_spec_prefill_stats_enabled() && slot.can_speculate()) {
                            stream.wp_pp_stats.reset();
                        }

                        metrics.add_prompt_cached(n_past);

                        slot.prompt.tokens.keep_first(n_past);

                        // this is to signal the client that the request has started processing
                        if (slot.task->params.stream) {
                            if (slot.task->params.return_progress) {
                                // send initial 0% progress update if needed
                                send_partial_response(slot, {}, true);
                            } else {
                                // otherwise, for streaming without progress, signal HTTP to send the headers (i.e. 200 status)
                                send_partial_response(slot, {}, false, true);
                            }
                        }
                    } // end of SLOT_STATE_STARTED
                    }

                    if (!slot.can_split()) {
                        // cannot fit the prompt in the current batch - will try next iter
                        // with non-causal attention the whole batch must fit in one ubatch, see llama_decode
                        const int32_t n_batch_max = llama_get_causal_attn(ctx_tgt) ? n_batch : std::min(n_batch, n_ubatch);
                        if (batch.size() + slot.task->n_tokens() > n_batch_max) {
                            return;
                        }
                    }

                    // note: the prompt timing is advanced in post_decode(), so it does not cover
                    //       the tokens added to the batch below
                    slot.print_timings_pp();

                    // truncate any tokens that are beyond n_past for this slot
                    const llama_pos p0 = slot.prompt.tokens.pos_next();

                    SLT_TRC(slot, "cached n_tokens = %d, memory_seq_rm [%d, end)\n", slot.prompt.n_tokens(), p0);

                    const llama_pos cache_pos_max_trim = llama_memory_seq_pos_max(llama_get_memory(slot.ctx_tgt), slot.stream_slot_idx);
                    {
                        const llama_pos cache_pos_max = cache_pos_max_trim;
                        if (p0 > cache_pos_max + 1) {
                            SLT_WRN(slot, "TOKEN/CACHE DRIFT: p0 = %d, n_tokens = %d, n_prompt_cached = %d, cache_pos_max = %d\n",
                                    p0, slot.prompt.n_tokens(), slot.stats.n_prompt_cached, cache_pos_max);
                        } else {
                            SLT_INF(slot, "continuation trim: p0 = %d, n_tokens = %d, n_prompt_cached = %d, cache_pos_max = %d\n",
                                    p0, slot.prompt.n_tokens(), slot.stats.n_prompt_cached, cache_pos_max);
                        }
                    }

                    slot.mem.seq_rm(slot.stream_slot_idx, p0, -1);

                    // common_speculative_reset() is a no-op for DFlash but is needed for
                    // MTP drafts: it clears per-seq speculative bookkeeping (i_last,
                    // chain_h, pending_h/verify_h) that goes stale once the seq_rm above
                    // truncates the KV range it was tracking to p0. It touches no KV
                    // memory, so it's safe to call unconditionally here, and must sit
                    // after the seq_rm so p0 already reflects the trimmed range.
                    //
                    // On a plain continuation (p0 == pos_max + 1) nothing is stale, and impls
                    // that say so (draft-mtp: the reset would resolve its pipelined prefill
                    // catch-up and serialize target and draft) skip it; others keep the reset.
                    const bool trim_removed = p0 <= cache_pos_max_trim;
                    if (slot.can_speculate() && slot.ctx_dft &&
                            (trim_removed || common_speculative_reset_on_continuation(slot.spec))) {
                        common_speculative_reset(slot.spec, slot.stream_slot_idx);
                        SLT_DBG(slot, "draft cache trimmed to p0=%d\n", p0);
                    }

                    // shared prompt prefix: once it is processed, the children continue from it with their own prompt
                    bool wait_shared = false;
                    if (slot.task->n_tokens_shared > 0) {
                        const bool is_shared_done = slot.prompt.n_tokens() == slot.task->n_tokens_shared;
                        for (server_slot * other_ptr : slots) {
                            server_slot & other = *other_ptr;
                            if (other.state != SLOT_STATE_WAIT_OTHER || other.task->id_parent != slot.task->id) {
                                continue;
                            }
                            if (is_shared_done) {
                                SLT_TRC(slot, " - copying shared prompt (%d tokens) to child %d\n", slot.prompt.n_tokens(), other.id);
                                slot.copy_prompt_to(other);
                                other.state = SLOT_STATE_STARTED;
                            } else {
                                wait_shared = true;
                            }
                        }
                    }

                    // If using an alora, there may be uncached tokens that come
                    // before the invocation sequence. When this happens, the
                    // tokens before the invocation sequence need to be
                    // processed without the adapter in a separate batch, then
                    // the adapter needs to be enabled for the remaining tokens.
                    if (lora_all_alora(slot.lora) && slot.alora_invocation_start - 1 > slot.prompt.n_tokens()) {
                        SLT_DBG(slot, "processing pre-alora tokens without the adapter (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                        const auto & enabled_loras = lora_get_enabled_ids(slot.lora);
                        GGML_ASSERT(enabled_loras.size() == 1);
                        alora_scale = slot.lora[enabled_loras[0]].scale;
                        slot.lora[enabled_loras[0]].scale = 0.0f;
                        alora_disabled_id = enabled_loras[0];
                    }

                    // A prompt context checkpoint exists to be RESTORED by a later request
                    // that reuses this slot's prompt tokens, and that restore only runs for
                    // cache_prompt=true (a cache_prompt=false task resets n_past to 0 at
                    // the reuse step, and the speculative rollback restores slot.spec_ckpt,
                    // a separate per-draft-cycle snapshot, never these checkpoints).
                    // A task with cache_prompt=false therefore writes checkpoints that
                    // nothing in its own request can use, and on a recurrent model that
                    // weight is real: 149.626 MiB of state serialized per checkpoint on
                    // Qwen3.8-27B, twice per request, plus the chunk boundary it forces.
                    // Measured on the 8404-token warm-server arm: 1113 -> 1203 t/s prefill
                    // (+8.1%) with checkpointing off, and llama_decode calls per request
                    // falling 3 -> 2. The checkpoint break is what splits the final 4
                    // prompt tokens into their own llama_decode, so skipping it here also
                    // removes that second target forward pass from TTFT.
                    const bool checkpoints_reachable = slot.task->params.cache_prompt;

                    bool do_checkpoint = params_base.n_ctx_checkpoints > 0 && checkpoints_reachable;

                    // Whether a checkpoint is the ONLY way to roll this memory back to an
                    // earlier position (as opposed to a cheap partial seq_rm). True for
                    // hybrid/recurrent memory (COMMON_CONTEXT_SEQ_RM_TYPE_FULL/RS -- e.g.
                    // qwen35's recurrent state has no history, so a continuation can only
                    // resume from a checkpoint) and for SWA models (n_swa > 0), where the
                    // window has already dropped what a partial seq_rm would need.
                    const bool checkpoints_required =
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
                            n_swa > 0;

                    static const bool wp_spec_no_checkpoints = [] {
                        const char * env = std::getenv("WP_SPEC_PREFILL_NO_CHECKPOINTS");
                        return env != nullptr && env[0] == '1';
                    }();
                    // The env override may only skip checkpoints when they are not
                    // structurally required -- otherwise a checkpoint-less continuation
                    // on one of these models finds no checkpoint to restore from (see the
                    // "forcing full prompt re-processing" path above) and is forced into a
                    // full re-prefill (n_past reset to 0) on every turn, which is far more
                    // expensive than the checkpoint it was trying to avoid.
                    do_checkpoint = do_checkpoint && !(wp_spec_no_checkpoints && slot.can_speculate() && !checkpoints_required);

                    // make checkpoints only for completion tasks
                    do_checkpoint = do_checkpoint && slot.task->type == SERVER_TASK_TYPE_COMPLETION;

                    // make a checkpoint of the parts of the memory that cannot be rolled back.
                    // checkpoints are created only if:
                    // - the model does not support partial sequence removal
                    // - the model uses SWA (and we are not using `swa_full`)
                    // - the model supports partial sequence removal but only up to a fixed bound
                    do_checkpoint = do_checkpoint && checkpoints_required;

                    // TODO: do the same for all models, then remove process_mtmd_chunk()
                    if (use_mixed_batch(ctx_tgt) && !slot.can_split() && input_tokens.has_mtmd) {
                        if (!add_prompt_mixed(slot, batch)) {
                            return;
                        }
                    }

                    bool has_mtmd = false;

                    // check if we should process the mtmd chunk
                    while (true) {
                        auto cur_token_idx = slot.prompt.n_tokens();
                        if (
                            cur_token_idx >= slot.task->n_tokens() ||
                            input_tokens[cur_token_idx] != LLAMA_TOKEN_NULL // encountered a text token
                        ) {
                            break;
                        }

                        // process the mtmd chunk
                        // note: it submits its own decode, potentially be async
                        //       so the timing is queued and flushed on the next sync
                        metrics_pre_decode();

                        // encode on the worker thread, so we can still handle metrics tasks
                        size_t n_tokens_out = 0;
                        int32_t res = 0;
                        yield_or_run([&]() {
                            res = process_mtmd_chunk(slot, slot.mbatch, cur_token_idx, n_tokens_out);
                        });

                        if (res != 0) {
                            SLT_ERR(slot, "failed to process mtmd chunk, res = %d\n", res);
                            send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                            slot.release();
                            return; // the slot is done, skip it entirely
                        }

                        metrics_queue_prompt(n_tokens_out);
                        slot.stats.n_prompt_processed += n_tokens_out;
                        slot.stats.update_prompt_last();

                        // add the mtmd chunk to cache
                        {
                            const auto & chunk = input_tokens.find_chunk(cur_token_idx);
                            // the chunk is already in the KV cache at this point, so we don't need to keep its data around
                            slot.prompt.tokens.push_back_placeholder(chunk.get());
                        }

                        has_mtmd = true;
                    }

                    const auto & spans = slot.task->params.message_spans;
                    const auto last_user_pos = spans.last_user_message_pos();

                    // WP_PREFILL_TAIL_MIN (env, default 0 = off, every other
                    // model's batching unchanged): when set, and filling this
                    // slot's batch all the way to n_batch would leave a
                    // nonzero remainder no bigger than WP_PREFILL_TAIL_MIN for
                    // the slot's next (final) batch, shrink THIS batch so
                    // that final one has > WP_PREFILL_TAIL_MIN tokens
                    // instead. Exists for architectures whose decoder-range
                    // work can be skipped entirely on non-final batches (see
                    // src/models/deepseek41.cpp, WP_DSV41_CED_SKIP_NONFINAL):
                    // that trim's replay window must land entirely inside the
                    // final batch, with no dependency on a preceding
                    // (skipped) batch's decoder state -- see the CED prefill
                    // trim report for the hazard this closes. Strictly
                    // greater, not >=: graph::graph()'s own trim gate requires
                    // n_tokens > W (a final batch of EXACTLY W tokens still
                    // refuses the trim and falls back to the untrimmed path,
                    // which is the hazard this exists to avoid -- caught live
                    // during A/B testing with WP_PREFILL_TAIL_MIN==W). Setting
                    // this to W therefore closes the gap with one token to
                    // spare; setting it lower reopens exactly that edge case.
                    // Bounds only this server-side batch-fill loop; if
                    // n_batch > n_ubatch, llama_decode()'s own internal ubatch
                    // split is a separate boundary this does not cover.
                    static const int32_t wp_prefill_tail_min = []() {
                        const char * e = std::getenv("WP_PREFILL_TAIL_MIN");
                        return (e == nullptr || e[0] == '\0') ? 0 : std::max(0, std::atoi(e));
                    }();

                    int32_t n_batch_slot_cap = n_batch;
                    if (wp_prefill_tail_min > 0) {
                        const int64_t budget    = (int64_t) n_batch - (int64_t) n_tokens_prev;
                        const int64_t remaining = (int64_t) slot.task->n_tokens() - (int64_t) slot.prompt.n_tokens();
                        if (budget > 0 && remaining > budget) {
                            // +4: the checkpoint break splits the last 4 prompt tokens off the
                            // final batch, so leave enough that what precedes them is still > W.
                            const int64_t tail_after = remaining - budget;
                            if (tail_after > 0 && tail_after <= wp_prefill_tail_min + 4) {
                                const int64_t shrunk_budget = remaining - (wp_prefill_tail_min + 1 + 4);
                                if (shrunk_budget > 0 && shrunk_budget < budget) {
                                    n_batch_slot_cap = (int32_t) (n_tokens_prev + shrunk_budget);
                                }
                            }
                        }
                    }

                    const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;

                    // MAD-LAB: take the (prompt - 4) checkpoint from the GDN rollback snapshots
                    // of the batch that decodes the rest of the prompt, so it is not split.
                    bool snap_eligible = false;
                    if (do_checkpoint && !has_mtmd && slot.can_speculate() && n_swa == 0 &&
                            llama_n_rs_seq(ctx_tgt) >= 5 &&
                            ctx_dft_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_FULL &&
                            ctx_dft_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_RS &&
                            slot.task->n_tokens_shared == 0 &&
                            llama_memory_rs_view_supported(llama_get_memory(ctx_tgt))) {
                        const int64_t n_remaining = (int64_t) slot.task->n_tokens() - (int64_t) slot.prompt.n_tokens();

                        size_t n_active = 0;
                        for (const server_slot * other_ptr : slots) {
                            n_active += other_ptr->is_processing() ? 1 : 0;
                        }

                        snap_eligible = spec_dflash_only() && n_active == 1 &&
                            n_remaining >= 5 && n_remaining <= n_batch_slot_cap;
                    }

                    // add prompt tokens for processing in the current batch
                    while (slot.prompt.n_tokens() < slot.task->n_tokens() && batch.size() < n_batch_slot_cap) {
                        // get next token to process
                        llama_token cur_tok = input_tokens[slot.prompt.n_tokens()];
                        if (cur_tok == LLAMA_TOKEN_NULL) {
                            break; // end of text chunk
                        }

                        // stop at the end of the shared prefix, the children are started from this state
                        if (wait_shared && slot.prompt.n_tokens() == slot.task->n_tokens_shared) {
                            break;
                        }

                        // the outputs of a decision are read from one batch, do not split them
                        if (slot.prompt.n_tokens() == n_decision_first && batch.size() + slot.task->n_tokens() - n_decision_first > n_batch) {
                            break;
                        }

                        // if this is an alora request with pre-invocation
                        // tokens that are not cached, we need to stop filling
                        // this batch at those pre-invocation tokens.
                        if (alora_scale > 0 && slot.prompt.n_tokens() == slot.alora_invocation_start - 1) {
                            SLT_DBG(slot, "stop prompt batch filling at (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                            break;
                        }

                        // embedding requires all tokens in the batch to be output;
                        // MTP also wants logits at every prompt position so the
                        // streaming hook can mirror t_h_nextn into ctx_dft.
                        add_ok &= batch.add(slot.stream_slot_idx,
                            cur_tok,
                            /* pos       = */ slot.prompt.tokens.pos_next(),
                            /* output    = */ slot.need_embd(),
                            /* is_prompt = */ true);
                        if (!slot.task->decision.order.empty()) {
                            batch.set_decision_order(batch.size() - 1, slot.task->decision.order[slot.prompt.n_tokens()]);
                        }
                        if (!slot.task->decision.group.empty()) {
                            batch.set_decision_group(batch.size() - 1, slot.task->decision.group[slot.prompt.n_tokens()]);
                        }
                        slot.prompt.tokens.push_back(cur_tok);

                        // break at the last user message, or at user messages at least min step past the last checkpoint
                        // WP_PREFILL_NO_USER_CHECKPOINT=1 (MAD-LAB): skip these breaks. On a
                        // sweep-bound expert-dispatch model every batch streams nearly all
                        // experts of its layers, so the break turns the previous assistant
                        // turn into its own ~10 s pass (DS4.1 agent turns, 2026-10-01). The
                        // continuation reuse comes from the {4}-before-end checkpoint below;
                        // only editing/regenerating the last user message loses its restore point.
                        static const bool wp_no_user_checkpoint = [] {
                            const char * env = std::getenv("WP_PREFILL_NO_USER_CHECKPOINT");
                            return env != nullptr && env[0] == '1';
                        }();
                        if (do_checkpoint && !wp_no_user_checkpoint && spans.is_user_start(slot.prompt.n_tokens())) {
                            const auto pos = slot.prompt.n_tokens();
                            const auto & checkpoints = slot.prompt.checkpoints;

                            if (pos == last_user_pos || checkpoints.empty() || pos > checkpoints.back()->n_tokens + params_base.checkpoint_min_step) {
                                break;
                            }
                        }

                        // process the last few tokens of the prompt separately in order to allow for a checkpoint to be created.
                        // create checkpoints that many tokens before the end of the prompt:
                        //  - 4 + n_ubatch
                        //  - 4
                        // ref: https://github.com/ggml-org/llama.cpp/pull/20288
                        if (do_checkpoint) {
                            // MAD-LAB: with WP_SPEC_PREFILL_NO_CHECKPOINTS=1 the mid-prompt
                            // (4 + n_ubatch) checkpoint is dropped even when checkpoints are
                            // structurally required: only the final one (4 before the end)
                            // is needed for a continuation to resume, and the extra break
                            // turns the last n_ubatch tokens of every prompt into their own
                            // llama_decode call (measured 2026-09-16: that tail batch ran
                            // without the meta overlap and the batch before it got a ragged
                            // sub-batch; 3 -> 2 decode calls per request).
                            static const int checkpoint_offsets_full[] = {4 + n_ubatch, 4};
                            static const int checkpoint_offsets_tail[] = {4};
                            const int * checkpoint_offsets = wp_spec_no_checkpoints ? checkpoint_offsets_tail : checkpoint_offsets_full;
                            const int   n_checkpoint_offsets = wp_spec_no_checkpoints ? 1 : 2;

                            bool should_break = false;
                            for (int io = 0; io < n_checkpoint_offsets; ++io) {
                                const int offset = checkpoint_offsets[io];
                                if (snap_eligible && offset == 4) {
                                    continue; // MAD-LAB: taken from the snapshot slots, see below
                                }
                                const int n_last = std::min(n_batch, offset);
                                if (slot.task->n_tokens() == slot.prompt.n_tokens() + n_last) {
                                    should_break = true;
                                    break;
                                }
                            }
                            if (should_break) {
                                break;
                            }
                        }
                    }

                    // the number of tokens added to the batch for the current slot
                    const auto n_tokens_cur = batch.size() - n_tokens_prev;

                    const auto n_tokens_start = slot.prompt.n_tokens() - n_tokens_cur;

                    // Under WP_SPEC_PREFILL_NO_CHECKPOINTS the offset break loop above only
                    // stops the prompt {4} tokens before the end (checkpoint_offsets_tail)
                    // instead of also stopping at {4 + n_ubatch} (checkpoint_offsets_full).
                    // Left at n_ubatch here, "near the end" fires far too early relative to
                    // that narrower offset: e.g. an 8204-token prompt with n_batch = 8192,
                    // n_ubatch = 2048 hits the natural end of its first (n_batch-sized) decode
                    // with 12 tokens left; 12 < n_ubatch so near_prompt_end was true, and it
                    // both defeats the "skip ordinary mid-prompt checkpoints" gate below and
                    // bypasses the min-checkpoint-spacing gate further down, forcing a full
                    // checkpoint at n_tokens=8192 -- 8 tokens before the loop breaks again for
                    // the real {4}-offset checkpoint at n_tokens=8200. checkpoints_required
                    // (see ~line 5941) says whether checkpoints are needed for this memory
                    // type AT ALL, not whether this particular early one is: it is not, since
                    // the {4}-offset break already guarantees a checkpoint at the true end for
                    // any continuation/rollback to resume from. Narrowing the "near the end"
                    // window to the same {4} used by that offset removes the redundant early
                    // checkpoint (0.3-0.36s of recurrent-state serialization) while leaving the
                    // real end-of-prompt checkpoint -- and default behaviour with the env var
                    // unset -- untouched.
                    const int near_prompt_end_window = wp_spec_no_checkpoints ? 4 : n_ubatch;
                    const bool near_prompt_end = slot.task->n_tokens() < slot.prompt.n_tokens() + near_prompt_end_window;

                    const bool is_user_start = spans.is_user_start(n_tokens_start);
                    const bool is_last_user_message = n_tokens_start == last_user_pos;

                    // entire prompt has been processed
                    if (slot.prompt.n_tokens() == slot.task->n_tokens()) {
                        slot.state = SLOT_STATE_DONE_PROMPT;

                        GGML_ASSERT(batch.size() > 0);

                        // extract the logits only for the last token
                        batch.set_output(batch.size() - 1, true);

                        // and at the answer of each packed question
                        for (const int32_t pos : slot.task->decision.label_pos) {
                            batch.set_output(batch.size() - slot.task->n_tokens() + pos, true);
                        }

                        slot.stats.n_gen = 0;
                        slot.i_batch     = batch.size() - 1;

                        slot.init_sampler();
                        SLT_INF(slot, "prompt processing done, n_tokens = %d, batch.n_tokens = %d\n", slot.prompt.n_tokens(), batch.size());
                    } else {
                        // WP_PREFILL_TAIL_MIN: the checkpoint break above can still leave a
                        // final batch of only 4 tokens. Ask for an output on this batch's last
                        // token so it counts as final: the decoder then runs here (trimmed to
                        // its trailing window, or at full depth if the batch is that short)
                        // instead of being skipped (WP_DSV41_CED_SKIP_NONFINAL), and the short
                        // batch after it attends to real decoder state.
                        // The +4 is the checkpoint break's tail offset: the next batch is then
                        // n_left - 4 tokens, which is still too short to trim on its own.
                        const int64_t n_left = (int64_t) slot.task->n_tokens() - (int64_t) slot.prompt.n_tokens();
                        if (wp_prefill_tail_min > 0 && n_left <= wp_prefill_tail_min + 4) {
                            batch.set_output(batch.size() - 1, true);
                        }

                        // skip ordinary mid-prompt checkpoints, unless the batch starts a user
                        // message or we are near the end of the prompt
                        if (!is_user_start && !near_prompt_end) {
                            do_checkpoint = false;
                        }
                    }

                    const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.stream_slot_idx);
                    const auto pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.stream_slot_idx);

                    // nothing to checkpoint yet
                    // TODO: is this check needed?
                    if (do_checkpoint && pos_min < 0) {
                        do_checkpoint = false;
                    }

                    // do not checkpoint after mtmd chunks
                    do_checkpoint = do_checkpoint && !has_mtmd;

                    // no need to create checkpoints that are too close together, unless it's the last user message
                    do_checkpoint = do_checkpoint && (
                            slot.prompt.checkpoints.empty() ||
                            is_last_user_message || near_prompt_end ||
                            n_tokens_start > slot.prompt.checkpoints.back()->n_tokens + params_base.checkpoint_min_step);
                    SLT_DBG(slot, "main/do_checkpoint = %s, pos_min = %d, pos_max = %d\n", do_checkpoint ? "yes" : "no", pos_min, pos_max);

                    // MAD-LAB: a surviving checkpoint at this exact position already holds this state
                    // (restoring the cache erases every checkpoint past the matched prefix), so
                    // re-capturing it is a ~150 MiB copy on the TTFT path for nothing
                    if (do_checkpoint) {
                        const int64_t n_tokens_ckpt = (int64_t) slot.prompt.n_tokens() - n_tokens_cur;
                        for (auto & ckpt : slot.prompt.checkpoints) {
                            if (ckpt->n_tokens == n_tokens_ckpt) {
                                // re-tag it for this task (spares it from the min-step eviction) when this
                                // slot is its only holder; a checkpoint shared with the prompt cache is
                                // immutable (#30137) and is reused as it is
                                if (ckpt.use_count() == 1) {
                                    std::const_pointer_cast<common_prompt_checkpoint>(ckpt)->id_task = slot.task->id;
                                }
                                do_checkpoint = false;
                                break;
                            }
                        }
                    }

                    // MAD-LAB: the (prompt - 4) checkpoint is taken after this batch's decode; a
                    // checkpoint at this batch's start that exists only for being near the prompt
                    // end is superseded by it (user-message boundaries keep theirs)
                    const bool snap_will_take = snap_eligible && slot.state == SLOT_STATE_DONE_PROMPT && n_tokens_cur >= 5;
                    if (do_checkpoint && snap_will_take && !is_user_start && !is_last_user_message) {
                        do_checkpoint = false;
                    }

                    // note: we create the checkpoint before calling llama_decode(), so the current batch is not
                    //       yet processed and therefore it is not part of the checkpoint.
                    if (do_checkpoint) {
                        create_checkpoint(slot, n_tokens_cur, pos_min, pos_max, ctx_dft_seq_rm_type,
                            wp_spec_prefill_stats_enabled() ? &stream.wp_pp_stats : nullptr);
                    }

                    if (snap_will_take) {
                        slot.snap_ckpt_pending = true;
                        slot.snap_ckpt_batch   = (int32_t) n_tokens_cur;
                    }
                }

                if (!slot_batched) {
                    slot_batched = &slot;
                }
            });
        }
    }

    // see https://github.com/ggml-org/llama.cpp/pull/29969
    // TODO @ngxson : maybe remove this once we use "mixed" batch everywhere
    // MAD-LAB: takes the stream's context (pipeline streams), not the impl-level ctx_tgt of stream A
    static bool use_mixed_batch(llama_context * ctx) {
        return !llama_get_memory(ctx) || !llama_get_causal_attn(ctx);
    }

    // add the rest of the prompt to the batch, the mtmd chunks are added as embeddings next to the text tokens
    // the caller makes sure that it fits in the batch
    // returns false on error, the slot is then released
    // MAD-LAB: adds to the stream's batch (pipeline streams), not the impl-level batch of stream A
    bool add_prompt_mixed(server_slot & slot, server_batch & batch) {
        const auto & input_tokens = slot.task->tokens;
        const auto n_tokens_prev = batch.size();

        while (slot.prompt.n_tokens() < slot.task->n_tokens()) {
            const auto cur_token_idx = slot.prompt.n_tokens();
            const llama_token cur_tok = input_tokens[cur_token_idx];

            if (cur_tok != LLAMA_TOKEN_NULL) {
                const bool add_ok = batch.add(slot.stream_slot_idx, // MAD-LAB: stream-local seq id
                    cur_tok,
                    /* pos       = */ slot.prompt.tokens.pos_next(),
                    /* output    = */ slot.need_embd(),
                    /* is_prompt = */ true);
                GGML_ASSERT(add_ok);
                if (!slot.task->decision.order.empty()) {
                    batch.set_decision_order(batch.size() - 1, slot.task->decision.order[cur_token_idx]);
                }
                if (!slot.task->decision.group.empty()) {
                    batch.set_decision_group(batch.size() - 1, slot.task->decision.group[cur_token_idx]);
                }
                slot.prompt.tokens.push_back(cur_tok);
                continue;
            }

            const auto & chunk = input_tokens.find_chunk(cur_token_idx);

            float * embd = slot.mbatch ? mtmd_batch_get_output_embd(slot.mbatch.get(), chunk.get()) : nullptr;
            if (!embd) {
                // encode on the worker thread, so we can still handle metrics tasks
                int32_t res = 0;
                yield_or_run([&]() {
                    res = encode_mtmd_chunk(slot, slot.mbatch, cur_token_idx);
                });
                embd = res == 0 ? mtmd_batch_get_output_embd(slot.mbatch.get(), chunk.get()) : nullptr;
            }

            if (!embd || !add_mtmd_chunk(slot, chunk.get(), embd, batch)) {
                SLT_ERR(slot, "%s", "failed to process mtmd chunk\n");
                // the batch must not keep the entries of a released slot
                batch.truncate(n_tokens_prev);
                send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                slot.release();
                return false;
            }

            slot.prompt.tokens.push_back_placeholder(chunk.get());
        }

        return true;
    }

    // MAD-LAB DS4-Flash pipeline-streams (stage 1): decode() reads ONLY
    // through `stream` now -- same shadowing approach as pre_decode() above.
    // The n_cmpl>1 parent/child activation loop that used to live at the
    // end of this function has been HOISTED to update_slots() (see
    // activate_parent_child_tasks()) instead of parameterized: unlike
    // everything else here, it genuinely needs to see every slot regardless
    // of stream (a child could in principle land on a different stream's
    // slot than its parent), so it belongs in the single-threaded part of
    // the tick, not inside a per-stream call that will eventually run on a
    // per-stream thread.
    //
    // returns true = success ; false = retry with smaller batch size
    // throw std::runtime_error on fatal error
    bool decode(server_stream & stream, int32_t & n_batch, int32_t off, llama_batch & batch_view) {
        llama_context * const ctx_tgt   = stream.ctx_tgt;
        common_speculative * const spec = stream.spec;
        server_batch & batch = *stream.batch;
        int32_t & n_empty_consecutive = stream.n_empty_consecutive;
        std::vector<server_slot *> & slots = stream.slots;

        SRV_DBG("n_batch (effective) = %d, off = %d\n", n_batch, off);

        metrics_pre_decode();

        if (batch.size() == 0) {
            SRV_WRN("%s", "no tokens to decode\n");

            if (++n_empty_consecutive > 3) {
                GGML_ABORT("fatal error - please provide logs and repro in %s\n", "https://github.com/ggml-org/llama.cpp/pull/20277");
            }

            return true; // nothing to decode
        } else {
            n_empty_consecutive = 0;
        }

        // TODO @ngxson : dft model may have different n_embd than the tgt model, so we check & reject if that's the case
        // this case is not currently used by any models, but may need to be supported in the future
        if (spec && batch.needs_ext()) {
            // MAD-LAB: spec consumes the legacy llama_batch view, which cannot express mixed token/embd
            // entries or decision_order (decision / non-causal models do not use speculative decoding)
            SRV_ERR("%s", "unsupported batch.needs_ext + spec case\n");
            throw std::runtime_error("unsupported batch.needs_ext + spec case");
        }
        if (spec && batch.has_embd()) {
            // MAD-LAB: model_dft/model_tgt are NOT stream fields -- model_tgt
            // is the one shared model every stream decodes against, and
            // stream.model_dft (added for exactly this check) is this
            // stream's own draft/MTP model, mirroring model_dft/model_tgt today.
            if (stream.model_dft && llama_model_n_embd_inp(stream.model_dft) != llama_model_n_embd_inp(model_tgt)) {
                SRV_ERR("%s", "unsupported batch.has_embd + spec case\n");
                throw std::runtime_error("unsupported batch.has_embd + spec case");
            }
        }

        bool has_output = false;
        for (int i = off; i < off + batch_view.n_tokens; ++i) {
            has_output |= batch.tokens[i].output;
        }

        const int64_t t_local0 = spec_phase ? ggml_time_us() : 0;

        // WP_SPEC_PREFILL_STATS: classify this decode() call as prompt
        // processing using the same trunk-width heuristic WP_STEP_STATS
        // already uses (n_tokens <= 8 == verify-sized, > 8 == prefill) --
        // see wp_spec_prefill_stats_state's declaration above.
        const bool wp_pp = wp_spec_prefill_stats_enabled() && spec != nullptr &&
                            stream.wp_pp_stats.active && batch_view.n_tokens > 8;

        // yield to the queue, so we can still handle metrics tasks while decoding
        // note: the sync is done here too, so that the wait is also covered by the yield
        int ret = 0;
        uint64_t wp_pp_d2_ns = 0;
        const auto adapt_t_step0 = std::chrono::steady_clock::now();
        yield_or_run([&]() {
            {
                wp_ss_timer t_ld(&wp_step_stats().tick_sub.llama_decode_ns);
                if (batch.needs_ext()) {
                    // mixed token/embd entries or decision_order: not expressible as a llama_batch
                    ret = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.render_ext(ctx_tgt, off, batch_view.n_tokens).get());
                } else {
                    ret = llama_decode(ctx_tgt, batch_view);
                }
            }
            if (ret == 0 && has_output) {
                // bucket d2: decode()'s own post-decode drain (distinct from
                // the target-side drain inside common_speculative_process(),
                // bucket a, further below).
                const auto wp_pp_t0 = wp_pp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
                {
                    wp_ss_timer t_sy(&wp_step_stats().tick_sub.sync_ns);
                    llama_synchronize(ctx_tgt);
                }
                if (wp_pp) {
                    wp_pp_d2_ns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - wp_pp_t0).count();
                }
            }
        });

        if (ret == 0 && has_output && common_spec_adapt_get().on && off == 0 && batch_view.n_tokens <= 64 &&
                (size_t) batch_view.n_tokens == (size_t) batch.size()) {
            // DSPARK_ADAPT: decode-sized step (no prompt chunk) -> cost(T) table
            common_spec_adapt_get().observe_step(batch_view.n_tokens,
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - adapt_t_step0).count());
        }
        if (ret == 0 && has_output && common_spec_alloc_get().on && off == 0 && batch_view.n_tokens <= 8 &&
                (size_t) batch_view.n_tokens == (size_t) batch.size()) {
            // DFLASH2_ALLOC: decode-sized step (no prompt chunk) -> C(T) table, T = verified rows
            common_spec_alloc_get().observe_step(batch_view.n_tokens,
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - adapt_t_step0).count());
        }

        if (wp_pp && ret == 0) {
            auto & st = stream.wp_pp_stats;
            st.d2_decode_sync_ns += wp_pp_d2_ns;
            // bucket d4: time spent inside the llama_decode(ctx_tgt, ...)
            // call just above doing the nextn staging copy -- see
            // wp_spec_prefill_stats_state::d4_extract_ns's declaration.
            // Read unconditionally (not has_output-gated like d2): staging
            // writes happen for every ubatch of this call whenever staging
            // is enabled, regardless of whether this call also needed
            // logits.
            st.d4_extract_ns += llama_get_nextn_stage_copy_ns(ctx_tgt);
            st.n_target_decode_calls += 1;
            const uint32_t n_ubatch = std::max<uint32_t>(1, llama_n_ubatch(ctx_tgt));
            st.n_target_ubatches += (uint32_t) ((batch_view.n_tokens + n_ubatch - 1) / n_ubatch);
        }

        if (spec_phase) {
            SRV_INF("SPECPHASE local_decode_us=%" PRId64 " n_tokens=%d\n", ggml_time_us() - t_local0, batch_view.n_tokens);
        }

        // MAD-LAB DS4-Flash pipeline-streams (stage 2): narrow lock -- see
        // metrics_mtx_'s declaration for why. server_metrics's counters
        // are not otherwise thread-safe, and this can now be called from
        // either stream's thread.
        {
            std::lock_guard<std::recursive_mutex> lock(metrics_mtx_);
            metrics.n_decode++;
            for (const auto * slot : slots) {
                if (slot->is_processing()) {
                    metrics.n_busy_slots++;
                }
                metrics.n_tokens_max = std::max(metrics.n_tokens_max, (uint64_t) slot->prompt.n_tokens());
            }
        }

        if (ret != 0) {
            {
                std::string err;

                if (n_batch == 1 && ret == 1) {
                    // TODO: try to terminate only the largest active slot/sequence and continue with the rest
                    //       need to remove the tokens from the current batch too
                    err = "Context size has been exceeded.";
                }

                if (ret == -1) {
                    err = "Invalid input batch.";
                }

                if (ret < -1) {
                    // TODO: update slot state based on llama_memory_seq_pos_min() and llama_memory_seq_pos_max()
                    err = "Compute error.";
                }

                // TODO: handle ret == 2 (abort) when we start aborting

                if (!err.empty()) {
                    SRV_ERR("%s off = %d, n_batch = %d, ret = %d\n", err.c_str(), off, n_batch, ret);

                    // MAD-LAB: scoped to stream.slots -- a decode() failure
                    // on this stream's context must not touch the other
                    // stream's slots (separate contexts, separate KV pools).
                    for (auto * slot_ptr : slots) {
                        auto & slot = *slot_ptr;
                        if (slot.is_processing()) {
                            send_error(slot, err);
                            slot.release();

                            // note: it's complicated to keep track of how much of the current batch has been
                            //       processed before the error occurred, so we simply clear the entire context
                            slot.prompt_clear();
                        }
                    }

                    // stop, do not retry with smaller batch size
                    throw std::runtime_error(err);
                }
            }

            // retry with half the batch size to try to find a free slot in the KV cache
            if (!try_clear_idle_slots(stream)) {
                n_batch /= 2;
            }

            SRV_WRN("failed to find free space in the KV cache, retrying with smaller batch size, off = %d, n_batch = %d, ret = %d\n", off, n_batch, ret);

            return false; // retry with the updated n_batch
        } else {
            // success, apply batch metrics
            srv_step_scope t_met("metrics_post_decode");
            metrics_post_decode(stream, off, batch_view.n_tokens, has_output);
        }

        if (segment_client && segment_client->has_remote_segments()) {
            const int32_t n_embd = llama_model_n_embd(model_tgt);
            const int32_t n_vocab = llama_vocab_n_tokens(vocab);
            const float * hidden = llama_get_embeddings(ctx_tgt);
            if (hidden == nullptr) {
                throw std::runtime_error("local dense segment did not return hidden activations");
            }
            std::vector<float> activations(hidden, hidden + (size_t) batch_view.n_tokens * n_embd);
            std::vector<int32_t> positions(batch_view.pos, batch_view.pos + batch_view.n_tokens);
            if (segment_next_seq_id == 0 || segment_next_seq_id == UINT64_MAX) {
                throw std::runtime_error("dense segment sequence space is exhausted");
            }
            const int64_t t_seg0 = spec_phase ? ggml_time_us() : 0;
            segment_client->begin_forward(
                segment_session_id, segment_next_seq_id++, (uint32_t) batch_view.n_tokens,
                positions, activations);
            const pipe_segment_fwd_resp terminal = segment_client->finish_forward();
            if (spec_phase) {
                SRV_INF("SPECPHASE seg_fwd_us=%" PRId64 " n_tokens=%d terminal_bytes=%zu nextn_bytes=%zu\n",
                        ggml_time_us() - t_seg0, batch_view.n_tokens,
                        terminal.activations.size() * sizeof(float),
                        terminal.nextn.size() * sizeof(float));
            }

            if (segment_client->terminal_kind() == PIPE_SEGMENT_TERMINAL_HIDDEN) {
                // LOGITS-ON-HEAD. terminal.activations is the tail's
                // post-output_norm hidden state ([n_tokens][n_embd] f32) -- exactly
                // the tensor the tail's LM head would have consumed. Finish the
                // projection here, straight into ctx_tgt's logits buffer, so the
                // sampler and common_speculative_process see the same thing they
                // always did. 5120 vs 248320 floats per token on the wire.
                if (terminal.activations.size() != (size_t) batch_view.n_tokens * n_embd) {
                    throw std::runtime_error("dense segment terminal hidden state has an invalid width");
                }
                const int64_t t_proj0 = spec_phase ? ggml_time_us() : 0;
                if (!llama_output_project(ctx_tgt, terminal.activations.data(), batch_view.n_tokens)) {
                    throw std::runtime_error("head-side LM head projection failed");
                }
                if (spec_phase) {
                    SRV_INF("SPECPHASE head_project_us=%" PRId64 " n_tokens=%d\n",
                            ggml_time_us() - t_proj0, batch_view.n_tokens);
                }
            } else {
                float * logits = ctx_tgt->get_logits();
                if (terminal.activations.size() != (size_t) batch_view.n_tokens * n_vocab || logits == nullptr) {
                    throw std::runtime_error("dense segment terminal logits have an invalid width");
                }
                std::memcpy(logits, terminal.activations.data(),
                            terminal.activations.size() * sizeof(float));

                // WP_SEGMENT_PROJ_CHECK=1: measure the head-side projection against
                // the tail's, IN THE SAME PROCESS AND THE SAME STEP, without changing
                // what the sampler consumes.
                //
                // This works because terminal.nextn is ALREADY the post-output_norm
                // hidden state for every token (qwen35.cpp sets t_h_nextn from the
                // output_norm output, and the tail runs unmasked so it covers all
                // rows) -- the exact input the tail's own LM head consumed. So we can
                // project it here and diff against the logits the tail computed, with
                // the tail's arm still driving generation. That quantifies the
                // Vulkan-vs-HIP/split-matmul deviation on real activations BEFORE
                // switching the wire over, and reports argmax agreement, which is the
                // only thing temp-0 token parity actually depends on.
                static const bool proj_check = [] {
                    const char * v = std::getenv("WP_SEGMENT_PROJ_CHECK");
                    return v != nullptr && v[0] == '1';
                }();
                if (proj_check && !terminal.nextn.empty() &&
                    terminal.nextn.size() == (size_t) batch_view.n_tokens * n_embd &&
                    model_tgt->output != nullptr) {
                    std::vector<float> reference(terminal.activations);
                    if (llama_output_project(ctx_tgt, terminal.nextn.data(), batch_view.n_tokens)) {
                        double max_abs = 0.0;
                        double max_rel = 0.0;
                        int    n_argmax_diff = 0;
                        for (int t = 0; t < batch_view.n_tokens; ++t) {
                            const float * a = reference.data() + (size_t) t * n_vocab; // tail
                            const float * b = logits          + (size_t) t * n_vocab; // head
                            int am_a = 0;
                            int am_b = 0;
                            for (int v = 0; v < n_vocab; ++v) {
                                const double d = std::fabs((double) a[v] - (double) b[v]);
                                max_abs = std::max(max_abs, d);
                                const double m = std::fabs((double) a[v]);
                                if (m > 1e-3) {
                                    max_rel = std::max(max_rel, d / m);
                                }
                                if (a[v] > a[am_a]) am_a = v;
                                if (b[v] > b[am_b]) am_b = v;
                            }
                            if (am_a != am_b) {
                                ++n_argmax_diff;
                                SRV_WRN("PROJCHECK ARGMAX FLIP tok=%d tail=%d head=%d "
                                        "tail_logit=%.6f head_logit=%.6f\n",
                                        t, am_a, am_b, a[am_a], b[am_b]);
                            }
                        }
                        SRV_INF("PROJCHECK n_tokens=%d max_abs=%.6e max_rel=%.6e argmax_flips=%d\n",
                                batch_view.n_tokens, max_abs, max_rel, n_argmax_diff);
                    }
                    // restore the tail's logits: the LOGITS arm must remain the one
                    // driving generation, so the check never perturbs the trajectory
                    std::memcpy(logits, reference.data(), reference.size() * sizeof(float));
                }
            }
            // Consume the tail's NextN sideband only if the speculative arm actually
            // reads it. Only draft-mtp does -- see
            // common_speculative_impl_draft_mtp::need_embd_nextn(); every other impl
            // inherits the base `false`. A DFlash/DSpark SIDECAR conditions on interior
            // layer taps plus its OWN draft context's nextn, and never on the target's.
            //
            // The tail ships this payload unconditionally (nextn_width is decided at the
            // worker's load time and is not negotiated), so on the dspark arm it arrives
            // for a context that never allocated the receiving buffer: only draft-mtp
            // calls llama_set_embeddings_nextn(ctx_tgt, ...). Keying on presence rather
            // than on need therefore tripped the null check on a payload nobody wanted.
            //
            // Pairs with the need && empty check below: need+present consumes,
            // need+absent errors, !need+present is ignored.
            if (spec && common_speculative_need_embd_nextn(spec) && !terminal.nextn.empty()) { // MAD-LAB: spec is a raw ptr
                float * nextn = ctx_tgt->get_embeddings_nextn();
                if (terminal.nextn.size() != (size_t) batch_view.n_tokens * n_embd || nextn == nullptr) {
                    throw std::runtime_error("dense segment terminal NextN activations have an invalid width");
                }
                std::memcpy(nextn, terminal.nextn.data(),
                            terminal.nextn.size() * sizeof(float));
                // the local graph never produces the tap on a banded head, so
                // declare the wire width for the *_ith accessors
                ctx_tgt->set_embeddings_nextn_width((uint32_t) n_embd);
            }

            // INTERIOR TAPS: install every layer hidden state the remote segments
            // forwarded, so llama_get_embeddings_layer_inp() returns it as if this
            // process had computed it. Safe here because llama_decode() has already
            // completed for this batch_view -- extract_layer_inputs() has run and was a
            // no-op for these layers -- and nothing reads the taps until
            // common_speculative_process() below.
            for (const auto & tap : segment_client->taps()) {
                if (tap.width != (uint32_t) n_embd ||
                    tap.rows.size() != (size_t) batch_view.n_tokens * n_embd) {
                    throw std::runtime_error("dense segment interior tap has an invalid width");
                }
                if (!llama_set_layer_inp_data(ctx_tgt, tap.layer, tap.rows.data(), batch_view.n_tokens)) {
                    throw std::runtime_error("failed to install a forwarded interior tap");
                }
            }
            if (spec && common_speculative_need_embd_nextn(spec) && terminal.nextn.empty()) { // MAD-LAB: spec is a raw ptr
                throw std::runtime_error("dense segment terminal did not return NextN activations");
            }
        }

        // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
        //       for now, always re-evaluate for simplicity
        //       ref: https://github.com/ggml-org/llama.cpp/pull/22728#issuecomment-4400925384
        if (spec_phase && spec) {
            // Diagnostic: how much of the target decode is still in flight when the
            // speculative process() starts (its first embeddings read would block on it).
            const int64_t t_sync0 = ggml_time_us();
            llama_synchronize(ctx_tgt);
            SRV_INF("SPECPHASE tgt_sync_us=%" PRId64 "\n", ggml_time_us() - t_sync0);
        }
        const int64_t t_proc0 = spec_phase ? ggml_time_us() : 0;
        const auto wp_pp_proc_t0 = wp_pp ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
        // MAD-LAB: DFlash catch-up of a prompt completed by this single call runs after the first token
        // is sampled (post_decode). Only one active slot, DFlash-only, whole batch in this call.
        server_slot * spec_defer_slot = nullptr;
        if (spec && off == 0 && off + batch_view.n_tokens == batch.size() && spec_dflash_only() &&
                !(segment_client && segment_client->has_remote_segments())) {
            size_t n_active = 0;
            server_slot * only = nullptr;
            for (server_slot * other : slots) {
                if (other->is_processing()) {
                    ++n_active;
                    only = other;
                }
            }
            if (n_active == 1 && only->state == SLOT_STATE_DONE_PROMPT && only->can_speculate() &&
                    only->task->type == SERVER_TASK_TYPE_COMPLETION) {
                spec_defer_slot = only;
                spec_defer_slot->spec_prompt_deferred = true;
            }
        }

        // MAD-LAB: a sliding-window draft only ever keeps the last prompt_tail prompt tokens, and
        // the next batch's catch-up drops older cells (see the DFlash process() tail logic). So a
        // prompt batch followed by at least that many more prompt tokens of the same single slot
        // feeds the draft nothing it keeps: skip its catch-up (and the tap gather behind it).
        bool spec_skip_batch = false;
        if (spec && !spec_defer_slot && spec_dflash_only() &&
                !(segment_client && segment_client->has_remote_segments())) {
            const int32_t tail = common_speculative_prompt_tail(spec);
            server_slot * only = nullptr;
            size_t n_active = 0;
            for (server_slot * other : slots) {
                if (other->is_processing()) {
                    ++n_active;
                    only = other;
                }
            }
            // one-pass prefill puts the whole prompt in one batch, so the slot is already
            // DONE_PROMPT while its earlier views decode; n_after is 0 for the final view
            if (tail > 0 && n_active == 1 &&
                    (only->state == SLOT_STATE_PROCESSING_PROMPT || only->state == SLOT_STATE_DONE_PROMPT)) {
                const int64_t n_after = (int64_t) only->task->n_tokens() - only->prompt.n_tokens() +
                                        (int64_t) batch.size() - (off + batch_view.n_tokens);
                spec_skip_batch = n_after >= tail;
            }
        }

        if (spec && !spec_defer_slot && !spec_skip_batch) {
            bool ok = true;
            yield_or_run([&]() {
                wp_ss_timer t_sp(&wp_step_stats().tick_sub.spec_ns);
                ok = common_speculative_process(spec, batch_view); // MAD-LAB: spec is a raw ptr
            });

            if (!ok) {
                SRV_ERR("%s", "failed to process speculative batch\n");

                // TODO: handle error
                throw std::runtime_error("failed to process speculative batch");
            }
        }
        if (spec_phase && spec) {
            SRV_INF("SPECPHASE process_us=%" PRId64 "\n", ggml_time_us() - t_proc0);
        }
        if (wp_pp && spec && !spec_defer_slot && !spec_skip_batch) {
            // buckets a/b/c: pulled from the impl's last-call snapshot (see
            // common_speculative_wp_prefill_last_call_stats() in
            // common/speculative.cpp). bucket d3: whatever this
            // common_speculative_process() call's wall time doesn't account
            // for once a+b+c are subtracted -- seq-id bookkeeping in
            // process() (the i_batch_beg/end scan) plus dispatch overhead.
            const uint64_t wall_ns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - wp_pp_proc_t0).count();
            const auto call = common_speculative_wp_prefill_last_call_stats(spec);
            auto & st = stream.wp_pp_stats;
            st.a_sync_ns   += call.a_sync_ns;
            st.b_copy_ns   += call.b_copy_ns;
            st.c_decode_ns += call.c_decode_ns;
            st.c_n_chunks  += call.c_n_chunks;
            st.c_n_tokens  += call.c_n_tokens;
            const uint64_t abc_ns = call.a_sync_ns + call.b_copy_ns + call.c_decode_ns;
            st.d3_process_other_ns += wall_ns > abc_ns ? wall_ns - abc_ns : 0;
        }

        // MAD-LAB DS4-Flash pipeline-streams: the n_cmpl>1 parent/child
        // activation loop that used to live here has been hoisted to
        // activate_parent_child_tasks(), called once from update_slots()
        // after every stream's decode() has run this tick -- see that
        // function for why.

        return true;
    }

    // MAD-LAB DS4-Flash pipeline-streams: hoisted out of decode() (see the
    // comment there). Handles `n_cmpl > 1` tasks -- when a parent's prompt
    // finishes, copy its state to every child slot waiting on it. This
    // genuinely needs to see every slot regardless of stream (a child could
    // land on a different stream's slot than its parent -- slot->stream
    // assignment is not request-aware), so unlike the rest of decode()/
    // post_decode() it is NOT parameterized by server_stream and stays a
    // single call over the full `slots` member, run from the
    // single-threaded part of the tick (i.e. after any per-stream threads
    // for this tick have already been joined).
    void activate_parent_child_tasks() {
        for (auto & slot : slots) {
            if (slot.state == SLOT_STATE_DONE_PROMPT && slot.task->is_parent()) {
                std::vector<server_slot *> children;
                for (auto & other : slots) {
                    if (other.state == SLOT_STATE_WAIT_OTHER && slot.task->id == other.task->id_parent) {
                        children.push_back(&other);
                    }
                }

                // all children slots should already launched by launch_slots_with_parent_task()
                // copy state to the child slots
                for (auto & child : children) {
                    SLT_TRC(slot, " - copying state to child %d\n", child->id);

                    GGML_ASSERT(child->state == SLOT_STATE_WAIT_OTHER);
                    // children with their own prompt are started at the end of the shared prefix
                    GGML_ASSERT(slot.task->n_tokens_shared == 0);

                    slot.copy_state_to(*child);
                    child->state = SLOT_STATE_DONE_PROMPT;
                }
            }
        }
    }

    // MAD-LAB DS4-Flash pipeline-streams (stage 1): post_decode() reads
    // ONLY through `stream` now. Most of this function already used
    // slot.ctx_tgt/slot.ctx_dft/slot.spec (per-slot fields wired to the
    // right stream since the earlier pipeline-streams slot-split work) --
    // the shadows below only matter for the handful of bare
    // ctx_tgt_seq_rm_type/ctx_tgt/spec.get() reads that weren't already
    // going through the slot.
    void post_decode(server_stream & stream, int32_t n_batch_tokens, int32_t off, llama_batch & batch_view) {
        llama_context * const ctx_tgt   = stream.ctx_tgt;
        common_speculative * const spec = stream.spec;
        const common_context_seq_rm_type ctx_tgt_seq_rm_type = stream.ctx_tgt_seq_rm_type;
        std::vector<server_slot *> & slots = stream.slots;

        // for checking if a given batch index is inside batch_view
        auto is_inside_view = [&](int32_t idx) {
            return idx >= off && idx < off + n_batch_tokens;
        };

        // TODO @ngxson : it's tricky to make sub-batch compatible with common_sampler_sample_and_accept_n,
        // so for now we will throw an error in this case: https://github.com/ggml-org/llama.cpp/issues/24840
        iterate(slots, [&](server_slot & slot) {
            for (auto & i : slot.spec_i_batch) {
                if (!is_inside_view(i)) {
                    throw std::runtime_error(string_format("speculative batch index %d is not inside the current sub-batch [%d, %d)", i, off, off + n_batch_tokens));
                }
            }
        });

        // MAD-LAB: DFlash prompt catch-up deferred from decode(), then the begin() it was ordered before
        // MAD-LAB: the (prompt - 4) snapshot checkpoint, off the TTFT path (see snap_ckpt_deferred)
        auto run_deferred_snapshot = [&](server_slot & slot) {
            if (!slot.snap_ckpt_deferred) {
                return;
            }
            slot.snap_ckpt_deferred = false;
            srv_step_scope t_ck("ckpt_snapshot", slot.stream_slot_idx);
            create_snapshot_checkpoint(slot, stream.ctx_dft_seq_rm_type);
        };

        auto run_deferred_spec_prompt = [&](server_slot & slot) {
            if (!slot.spec_prompt_deferred) {
                return;
            }

            slot.spec_prompt_deferred = false;

            bool ok = true;
            yield_or_run([&]() {
                wp_ss_timer t_sp(&wp_step_stats().tick_sub.spec_post_ns);
                ok = common_speculative_process(spec, batch_view); // MAD-LAB: spec is a raw ptr
            });
            if (!ok) {
                SRV_ERR("%s", "failed to process speculative batch\n");
                throw std::runtime_error("failed to process speculative batch");
            }

            if (slot.state == SLOT_STATE_GENERATING && slot.can_speculate()) {
                common_speculative_begin(spec, slot.stream_slot_idx, slot.prompt.tokens.get_text_tokens()); // MAD-LAB: spec is a raw ptr
            }
        };

        auto accept_special_token = [&](server_slot & slot, llama_token token) {
            return params_base.special ||
                slot.task->params.sampling.preserved_tokens.find(token) != slot.task->params.sampling.preserved_tokens.end();
        };

        iterate(slots, [&](server_slot & slot) {
            // optionally send prompt processing progress
            if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->params.stream && slot.task->params.return_progress) {
                    send_partial_response(slot, {}, true);
                }
            }

            if (!is_inside_view(slot.i_batch)) {
                // the required token not in this sub-batch, skip
                return;
            }

            if (slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->type == SERVER_TASK_TYPE_EMBEDDING) {
                    // prompt evaluated for embedding
                    send_embedding(slot, batch_view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_RERANK) {
                    send_rerank(slot, batch_view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_DECISION) {
                    send_decision(slot, batch_view, slot.i_batch - off);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                GGML_ASSERT(slot.task->need_sampling());

                // prompt evaluated for next-token prediction
                slot.state = SLOT_STATE_GENERATING;

                // MAD-LAB: prefill-sync pipelining (see
                // draft-sync-cost-0912.txt) -- draft-mtp's single-head path
                // defers part of its LAST process() call's work by one
                // call. Resolve it now, BEFORE common_speculative_begin()
                // below: draft() reads per-sequence state (pending_h/i_last)
                // that a still-pending chunk hasn't written yet. No-op for
                // every other implementation and for chain_heads/gemma4
                // draft-mtp configs (they never defer anything).
                if (slot.can_speculate()) {
                    if (!common_speculative_flush_prefill(spec)) {
                        SRV_ERR("%s", "failed to flush pending speculative prefill state\n");
                        throw std::runtime_error("failed to flush pending speculative prefill state");
                    }
                }

                // WP_SPEC_PREFILL_STATS: flush this prompt's accumulated
                // buckets now, one line, before common_speculative_begin()
                // below resets the spec state for generation. See
                // wp_spec_prefill_stats_state's declaration for what each
                // field measures and spec-prefill-stats-0912.txt for the
                // write-up. Folds in whatever the flush above just resolved
                // (common_speculative_wp_prefill_last_call_stats() reflects
                // resolve_pending()'s timings the same way it reflects a
                // normal process() call's -- see common/speculative.cpp).
                if (wp_spec_prefill_stats_enabled() && slot.can_speculate() && stream.wp_pp_stats.active) {
                    {
                        const auto call = common_speculative_wp_prefill_last_call_stats(spec);
                        auto & st = stream.wp_pp_stats;
                        st.a_sync_ns   += call.a_sync_ns;
                        st.b_copy_ns   += call.b_copy_ns;
                        st.c_decode_ns += call.c_decode_ns;
                        st.c_n_chunks  += call.c_n_chunks;
                        st.c_n_tokens  += call.c_n_tokens;
                    }
                    auto & st = stream.wp_pp_stats;
                    const double t_prompt_ms = slot.stats.t_prompt_ms();
                    auto pct = [&](uint64_t ns) {
                        return t_prompt_ms > 0.0 ? (double) ns / 1e6 / t_prompt_ms * 100.0 : 0.0;
                    };
                    LOG_INF("wp spec-prefill: prompt_eval = %.2f ms / %" PRIu64 " tok | "
                            "a_sync = %.2f ms (%.1f%%) | b_copy = %.2f ms (%.1f%%) | "
                            "c_decode = %.2f ms (%.1f%%, chunks=%u, tok=%" PRIu64 ") | "
                            "d1_ckpt = %.2f ms (%.1f%%) | d2_dsync = %.2f ms (%.1f%%) | "
                            "d3_other = %.2f ms (%.1f%%) | d4_extract = %.2f ms (%.1f%%) | "
                            "tgt_decode_calls=%u tgt_ubatches=%u\n",
                            t_prompt_ms, (uint64_t) slot.stats.n_prompt_processed,
                            st.a_sync_ns / 1e6, pct(st.a_sync_ns),
                            st.b_copy_ns / 1e6, pct(st.b_copy_ns),
                            st.c_decode_ns / 1e6, pct(st.c_decode_ns), st.c_n_chunks, st.c_n_tokens,
                            st.d1_checkpoint_ns / 1e6, pct(st.d1_checkpoint_ns),
                            st.d2_decode_sync_ns / 1e6, pct(st.d2_decode_sync_ns),
                            st.d3_process_other_ns / 1e6, pct(st.d3_process_other_ns),
                            st.d4_extract_ns / 1e6, pct(st.d4_extract_ns),
                            st.n_target_decode_calls, st.n_target_ubatches);
                    st.active = false;
                }

                if (slot.can_speculate() && !slot.spec_prompt_deferred) {
                    common_speculative_begin(spec, slot.stream_slot_idx, slot.prompt.tokens.get_text_tokens()); // MAD-LAB: spec is a raw ptr
                }
            } else if (slot.state != SLOT_STATE_GENERATING) {
                return;
            }

            if (slot.can_speculate() && !slot.spec_draft.empty()) {
                return; // sample using speculative decoding
            }

            // shifted according to the current sub-batch
            const int tok_idx = slot.i_batch - off;

            llama_token id;
            {
                scoped_timer timer(t_sampl, n_sampl);
                srv_step_scope t_smp("sample_nonspec", slot.stream_slot_idx);
                id = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, tok_idx);
            }

            slot.i_batch = -1;

            common_sampler_accept(slot.smpl.get(), id, true);

            // here we have synchronized the llama_context (due to the sampling above), so we can do time measurement
            const int64_t t_now = ggml_time_us();

            slot.stats.n_gen += 1;

            if (slot.stats.n_gen == 1) {
                slot.stats.update_prompt_last();
                slot.t_print_last = t_now;
                slot.n_gen_last = 0;
            }

            slot.stats.update_gen_last();

            completion_token_output result;
            result.tok          = id;
            result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
            result.prob         = 1.0f; // TODO: set it here instead of doing inside populate_token_probs

            if (slot.task->params.sampling.n_probs > 0) {
                populate_token_probs(slot, result, slot.task->params.post_sampling_probs, params_base.special, tok_idx);
            }

            // MAD-LAB: the first token is out before the deferred DFlash prompt catch-up runs
            bool keep_going = true;
            {
                srv_step_scope t_emit("emit_token_nonspec", slot.stream_slot_idx);
                keep_going = process_token(result, slot);
            }
            run_deferred_snapshot(slot);
            run_deferred_spec_prompt(slot);

            if (!keep_going) {
                // release slot because of stop condition
                slot.print_timings();
                send_final_response(slot);
                slot.release();

                return;
            }

            slot.print_timings_tg();
        });

        iterate(slots, [&](server_slot & slot) {
            run_deferred_snapshot(slot);
            run_deferred_spec_prompt(slot);
        });

        // speculative decoding - main model sample and accept
        iterate(slots, [&](server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING || !slot.can_speculate() ||
                    slot.spec_draft.empty() || slot.spec_i_batch.empty()) {
                return;
            }

            // save the original draft size
            const size_t n_draft = slot.spec_draft.size();

            GGML_ASSERT(n_draft > 0);

            // batch indices of the draft tokens, used to get the token probabilities below
            auto spec_i_batch = std::move(slot.spec_i_batch);

            // verify and try to accept the draft
            bool segment_trim_required = false;
            {
                common_sampler_ptr smpl_save;
                {
                    wp_spec_timers::scope tm_clone(wp_spec_timers::PH_VERIFY_CLONE);
                    srv_step_scope t_clone("verify_clone", slot.stream_slot_idx);
                    smpl_save.reset(server_spec_full_clone()
                        ? common_sampler_clone(slot.smpl.get())
                        : common_sampler_clone_state(slot.smpl.get()));
                }

                GGML_ASSERT(spec_i_batch.size() == n_draft + 1);
                GGML_ASSERT(slot.spec_draft_q.empty() || (slot.spec_draft_q.size() == slot.spec_draft.size()));
                const auto & synth_probs = common_speculative_get_synth_probs(spec);
                // MAD-LAB: DSpark speculative sampling (--spec-draft-sampling stochastic) when the drafter sampled
                // this draft (spec_dspark_q holds one draft-logit row per token), or when replaying a stochastic
                // round's already-accepted output. Takes precedence over upstream's rejection path below; the two
                // never both apply to one draft (DSpark fills spec_dspark_q, MTP/draft-simple fill spec_draft_q).
                const bool stoch_replay = slot.spec_is_replay && slot.spec_replay_stoch;
                const bool stoch_round  = !stoch_replay && !slot.spec_is_replay &&
                        slot.spec_dspark_q.temp > 0.0f && slot.spec_dspark_q.n() >= n_draft;
                const bool use_stoch    = synth_probs.empty() && (stoch_replay || stoch_round);
                std::vector<float> accept_probs;

                // MAD-LAB DSPARK_SIM_DUMP: target logits at the verify rows (debug, no-op when unset)
                server_sim_dump_tgt(slot.ctx_tgt, spec_i_batch, slot.spec_draft);

                // upstream #27694: drafters that fill no distribution fall back to sample-and-match
                const bool use_rejection = !use_stoch && slot.use_spec_rejection() && !slot.spec_draft_q.empty();

                std::vector<llama_token> accepted;
                {
                wp_spec_timers::scope tm_vs(wp_spec_timers::PH_VERIFY_SAMPLE);
                srv_step_scope t_vs("verify_sample_accept", slot.stream_slot_idx);
                if (!synth_probs.empty()) {
                    // synthetic acceptance replaces verification entirely, so it comes first
                    accepted = server_sample_and_accept_synth(
                            slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft,
                            synth_probs, slot.spec_synth_rng, slot.spec_is_replay);
                } else if (use_stoch) {
                    // WP_DSPARK_Q_PRECOMPUTE: join the normaliser worker (no-op when it never started)
                    slot.spec_dspark_q.pre_join();
                    const bool q_pre = !stoch_replay && slot.spec_dspark_q.pre_ready() &&
                            slot.spec_dspark_q.pre_z.size() >= n_draft;
                    accepted = common_sampler_sample_and_accept_n_stochastic(
                            slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft,
                            stoch_replay ? nullptr : slot.spec_dspark_q.logits.data(),
                            slot.spec_dspark_q.n_vocab, slot.spec_dspark_q.temp,
                            slot.spec_accept_rng, stoch_replay, &accept_probs,
                            q_pre ? slot.spec_dspark_q.pre_max.data() : nullptr,
                            q_pre ? slot.spec_dspark_q.pre_z.data()   : nullptr);
                } else if (slot.spec_is_replay && slot.spec_replay_reject) {
                    // only when the round being replayed was verified by rejection; otherwise (e.g. greedy DSpark at
                    // temp > 0) keep master's sample-and-match so default behaviour is unchanged
                    accepted = server_accept_replay(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);
                } else if (use_rejection) {
                    accepted = common_sampler_sample_and_accept_n_rejection(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft, slot.spec_draft_q);
                } else {
                    accepted = common_sampler_sample_and_accept_n(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);
                }
                }
                slot.spec_draft_q.clear();
                slot.spec_dspark_q.clear(); // consumed with its draft
                if (use_stoch && !accept_probs.empty()) {
                    float mean = 0.0f;
                    for (float a : accept_probs) { mean += a; }
                    SLT_DBG(slot, "speculative sampling: %zu/%zu tested, mean accept prob %.3f\n",
                            accept_probs.size(), n_draft, mean / (float) accept_probs.size());
                }

                GGML_ASSERT(accepted.size() >= 1);
                server_route_dump_acc(slot.stream_slot_idx, accepted.size() - 1);
                server_sim_dump_acc(n_draft, accepted.size());

                // WP_SPEC_DYNW: a replay round re-runs an already judged prefix, so observe only real rounds
                if (server_spec_dynw_enabled() && !slot.spec_is_replay) {
                    slot.spec_dynw_observe(accepted.size() - 1, n_draft);
                }
                if (common_spec_adapt_get().on && !slot.spec_is_replay) {
                    common_spec_adapt_get().observe_verify(slot.stream_slot_idx, (int) n_draft, (int) accepted.size() - 1);
                }
                if (slot.spec_src == 1 && !slot.spec_is_replay && n_draft > 0) {   // DFLASH2_LOOKUP: per-row accepts of the lookup draft
                    const int na = (int) accepted.size() - 1;
                    for (int i = 0; i <= std::min(na, (int) n_draft - 1) && i < 8; ++i) {
                        slot.lk_trl[i] += 1.0;
                        if (i < na) slot.lk_acc[i] += 1.0;
                    }
                }
                if (common_spec_alloc_get().on && !slot.spec_is_replay && slot.spec_draft_conf.size() == n_draft) {
                    common_spec_alloc_get().observe(slot.spec_draft_conf.data(), (int) n_draft, (int) accepted.size() - 1);
                }
                // DFLASH2_ALLOC_TRACE=1: one line per verified round (seq, n_past, draft confidences, accepted drafts) for
                // offline width-policy simulation
                {
                    static const bool trace = [] { const char * e = std::getenv("DFLASH2_ALLOC_TRACE"); return e && e[0] == '1'; }();
                    if (trace && !slot.spec_is_replay && slot.spec_draft_conf.size() == n_draft && n_draft > 0) {
                        std::string cs;
                        for (size_t i = 0; i < n_draft; ++i) {
                            char b[16];
                            snprintf(b, sizeof(b), "%s%.4f", i ? "," : "", slot.spec_draft_conf[i]);
                            cs += b;
                        }
                        fprintf(stderr, "DF2TRACE seq=%d npast=%d n=%d acc=%d conf=%s\n", (int) slot.stream_slot_idx,
                                (int) slot.prompt.n_tokens(), (int) n_draft, (int) accepted.size() - 1, cs.c_str());
                    }
                }
                slot.spec_draft_conf.clear();

                // WP_HINT_TRACE type 7 ACCEPT record (no-op unless tracing is on). flags bit2 = replay round.
                if (llama_hint_trace_enabled(slot.ctx_tgt)) {
                    uint32_t trace_flags = 0;
                    if (slot.spec_is_replay) {
                        trace_flags |= 4;
                    }
                    llama_hint_trace_accept(slot.ctx_tgt, slot.stream_slot_idx, (uint32_t) n_draft,
                            slot.spec_draft.data(), (uint32_t) (accepted.size() - 1),
                            accepted.data(), (uint32_t) accepted.size(), trace_flags);
                }

                // MAD-LAB (WP_MTP_DRAFT_SWA_DEBUG): for the first 32 draft
                // rejections that occur once the sequence position exceeds the
                // draft-mtp SWA ring's window (WP_MTP_DRAFT_SWA), log the
                // rejected position plus the draft's proposed token vs. the
                // target's actual sampled token (id + decoded piece), so a
                // "plausible but wrong" draft (out-of-distribution windowing)
                // can be told apart from a "degenerate/garbage" one (a ring/
                // masking bug) from the log alone -- see
                // mtp-swa-sliding-0912.txt task item (b). Env-gated, cached
                // after the first check, zero cost beyond that when unset.
                if (accepted.size() - 1 < n_draft) {
                    static const bool     wp_dbg_on = [] {
                        const char * env = std::getenv("WP_MTP_DRAFT_SWA_DEBUG");
                        return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
                    }();
                    static const uint32_t wp_dbg_n_swa = [] {
                        const char * env = std::getenv("WP_MTP_DRAFT_SWA");
                        if (env == nullptr || env[0] == '\0') {
                            return (uint32_t) 0;
                        }
                        const long v = std::strtol(env, nullptr, 10);
                        return v > 0 ? (uint32_t) std::max(256L, v) : (uint32_t) 0;
                    }();

                    if (wp_dbg_on && wp_dbg_n_swa > 0) {
                        static std::atomic<int> wp_dbg_n_logged{0};

                        const llama_pos pos_rejected = (llama_pos) slot.prompt.n_tokens() + (llama_pos) (accepted.size() - 1);

                        if (pos_rejected > (llama_pos) wp_dbg_n_swa && wp_dbg_n_logged.load(std::memory_order_relaxed) < 32) {
                            const int n = wp_dbg_n_logged.fetch_add(1, std::memory_order_relaxed);
                            if (n < 32) {
                                const llama_token tok_draft  = slot.spec_draft[accepted.size() - 1];
                                const llama_token tok_target = accepted.back();

                                SRV_INF("[WP_MTP_DRAFT_SWA_DEBUG] rejection #%d pos=%d draft_tok=%d (%s) target_tok=%d (%s)\n",
                                        n + 1, (int) pos_rejected,
                                        (int) tok_draft, common_token_to_piece(slot.ctx_tgt, tok_draft).c_str(),
                                        (int) tok_target, common_token_to_piece(slot.ctx_tgt, tok_target).c_str());
                            }
                        }
                    }
                }

                const uint32_t n_rollback = slot.spec_draft.size() + 1 - accepted.size();
                segment_trim_required = n_rollback > 0;

                // the recurrent snapshots are only guaranteed for batches of up to n_rs_seq + 1 tokens, so a longer draft uses its checkpoint
                const bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                    (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_draft > llama_n_rs_seq(ctx_tgt));

                // check for partial draft acceptance
                if (n_rollback > 0) {
                    if (use_ckpt_tgt) {
                        if (trace > 0) {
                            SLT_INF(slot, "accepted %2zu/%2zu draft tokens (restore checkpoint)\n", accepted.size() - 1, slot.spec_draft.size());
                        }

                        // partial acceptance is not supported by the context -> truncate the draft and restore the state
                        slot.spec_is_replay = true;
                        if (wp_step_stats_enabled()) {
                            wp_step_stats().tick_n_replays++;
                        }
                        slot.spec_replay_stoch = use_stoch;
                        slot.spec_replay_reject = use_rejection;
                        slot.spec_draft = std::move(accepted);

                        const auto & ckpt = slot.spec_ckpt;

                        SLT_DBG(slot, "restoring speculative checkpoint (pos_min = %d, pos_max = %d, size = %zu)\n", ckpt.pos_min, ckpt.pos_max, ckpt.size());

                        // fork: warn instead of aborting, as before the sync (the restore result used to be ignored)
                        wp_spec_timers::scope tm_rb(wp_spec_timers::PH_ROLLBACK_RESTORE);
                        if (!ckpt.load_tgt(slot.ctx_tgt, slot.stream_slot_idx, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
                            SLT_WRN(slot, "%s", "failed to restore the speculative checkpoint (target)\n");
                        }

                        if (slot.ctx_dft) {
                            if (!ckpt.load_dft(slot.ctx_dft, slot.stream_slot_idx, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
                                SLT_WRN(slot, "%s", "failed to restore the speculative checkpoint (draft)\n");
                            }
                        }
                        common_speculative_set_state(spec, slot.stream_slot_idx, ckpt.data_spec);

                        if (segment_client && segment_client->has_remote_segments()) {
                            segment_client->trim(segment_session_id, segment_cache_epoch,
                                                 (uint32_t) (ckpt.pos_max + 1));
                        }
                        slot.mem.seq_rm(slot.stream_slot_idx, ckpt.pos_max + 1, -1);

                        slot.prompt.tokens.keep_first(ckpt.n_tokens);
                        common_sampler_copy(smpl_save.get(), slot.smpl.get());

                        return;
                    }
                }

                if (trace > 0) {
                    SLT_INF(slot, "accepted %2zu/%2zu draft tokens\n", accepted.size() - 1, n_draft);
                }

                if (wp_step_stats_enabled()) {
                    wp_step_stats().tick_n_accepted += accepted.size() - 1;
                    wp_step_stats().tick_n_spec++;
                }
                {
                    wp_spec_timers::scope tm_acc(wp_spec_timers::PH_SPEC_ACCEPT);
                    srv_step_scope t_sacc("spec_accept", slot.stream_slot_idx);
                    common_speculative_accept(spec, slot.stream_slot_idx, accepted.size() - 1); // MAD-LAB: spec is a raw ptr
                }

                slot.spec_draft = std::move(accepted);
            }

            const auto ids = std::move(slot.spec_draft);

            size_t n_accepted = ids.size() - 1;
            if (slot.spec_is_replay && n_accepted > 0) {
                n_accepted--;
            }
            slot.spec_is_replay = false;
            slot.spec_replay_stoch = false;
            slot.spec_replay_reject = false;

            slot.stats.update_gen_last();

            // update how many tokens out of those tested were accepted
            slot.stats.n_draft_accepted += n_accepted;
            slot.stats.n_draft_verif_steps += 1;
            slot.adapt_note((int32_t) n_accepted, slot.adapt_last_nd);

            auto & n_accepted_per_pos = slot.n_accepted_per_pos;
            if (n_accepted_per_pos.empty()) {
                n_accepted_per_pos.resize(common_speculative_n_max(spec), 0);
            }
            for (size_t i = 0; i < n_accepted && i < n_accepted_per_pos.size(); ++i) {
                n_accepted_per_pos[i]++;
            }

            // add accepted tokens to the prompt
            slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - n_draft);
            slot.prompt.tokens.insert({ids.begin(), ids.end() - 1});

            slot.sampled = ids.back(); // last accepted token
            SLT_DBG(slot, "add accepted tokens: sampled=%d, ids.size=%zu, n_draft=%zu\n", slot.sampled, ids.size(), n_draft);

            if (segment_trim_required && segment_client && segment_client->has_remote_segments()) {
                const int64_t t_trim0 = spec_phase ? ggml_time_us() : 0;
                segment_client->trim(segment_session_id, segment_cache_epoch,
                                     (uint32_t) slot.prompt.tokens.pos_next());
                if (spec_phase) {
                    SRV_INF("SPECPHASE trim_us=%" PRId64 "\n", ggml_time_us() - t_trim0);
                }
            }
            {
                const llama_pos gen_pos_next = slot.prompt.tokens.pos_next();
                const llama_pos cache_pos_max = llama_memory_seq_pos_max(llama_get_memory(slot.ctx_tgt), slot.stream_slot_idx);
                if (gen_pos_next > cache_pos_max + 1) {
                    SLT_WRN(slot, "TOKEN/CACHE DRIFT gen: pos_next = %d, n_tokens = %d, cache_pos_max = %d\n",
                            gen_pos_next, slot.prompt.n_tokens(), cache_pos_max);
                }
            }
            {
                srv_step_scope t_kvr("accept_kv_trim", slot.stream_slot_idx);
                slot.mem.seq_rm(slot.stream_slot_idx, slot.prompt.tokens.pos_next(), -1);
            }

            srv_step_scope t_emit("emit_tokens_spec", slot.stream_slot_idx);
            for (size_t i = 0; i < ids.size(); ++i) {
                completion_token_output result;

                result.tok          = ids[i];
                result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
                result.prob         = 1.0f; // set later

                // post_sampling_probs is not supported with speculative decoding
                if (slot.task->params.sampling.n_probs > 0 && !slot.task->params.post_sampling_probs) {
                    populate_token_probs(slot, result, false, params_base.special, spec_i_batch[i]);
                }

                slot.stats.n_gen += 1;

                if (slot.stats.n_gen == 1) {
                    slot.stats.update_prompt_last();
                }

                slot.stats.update_gen_last();

                // MAD-LAB: periodic generation trace (reasoning-budget state included)
                if (slot.stats.n_gen % 1024 == 0 || slot.stats.n_gen == 1) {
                    const auto * rbudget  = common_sampler_get_rbudget(slot.smpl.get());
                    const int32_t n_think = common_reasoning_budget_get_n_thinking(rbudget);
                    const auto    rb_st   = common_reasoning_budget_get_state(rbudget);
                    SLT_INF(slot, "generate: n_gen=%d n_past=%d t/s=%.2f rbudget_state=%d n_thinking=%d token_id=%d\n",
                            (int) slot.stats.n_gen, slot.prompt.n_tokens(), slot.stats.n_gen_tps(),
                            (int) rb_st, n_think, (int) ids[i]);
                }

                if (!process_token(result, slot)) {
                    slot.print_timings();
                    send_final_response(slot);
                    slot.release();

                    return;
                }
            }

            slot.print_timings_tg();

            SLT_DBG(slot, "accepted %d/%d draft tokens, new n_tokens = %d\n", (int) n_accepted, (int) n_draft, slot.prompt.n_tokens());
        });
    }

    // context size of a single slot, before the --kv-unified-per-slot cap
    //
    // MAD-LAB: the kv_tier_total_ctx override exists ONLY to undo the legacy non-paged
    // tiered path's pre-shrink of params_base.n_ctx. The PAGED-blocks path deliberately
    // does NOT pre-shrink, so llama_n_ctx_seq() is already correct there and applying the
    // override would hand every slot the undivided total.
    int n_ctx_slot_uncapped() const {
        const bool tiered_ctx_override = params_base.kv_tiered_enabled
                                      && params_base.kv_tier_total_ctx > 0
                                      && !params_base.kv_tier_paged_blocks;

        return tiered_ctx_override ? params_base.kv_tier_total_ctx : llama_n_ctx_seq(ctx_tgt);
    }

    // context size of a single slot, capped by --kv-unified-per-slot
    // note: unlike upstream, this fork does NOT cap to the model's training context --
    // rope scaling (--rope-scale / --rope-scaling yarn) is the supported way to extend it
    int n_ctx_slot() const {
        int res = n_ctx_slot_uncapped();

        if (params_base.kv_unified_per_slot > 0) {
            res = std::min(res, params_base.kv_unified_per_slot);
        }

        return res;
    }

    server_response_reader get_response_reader() {
        return server_response_reader(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
    }

    //
    // metrics helpers
    //

    // call before submitting a decode, so that the queued prompt stats can be timed
    void metrics_pre_decode() {
        std::lock_guard<std::recursive_mutex> lock(metrics_mtx_);
        t_decode_start = ggml_time_us();
    }

    // the batch is submitted, but its compute may not be done yet
    void metrics_queue_prompt(uint64_t n_tokens) {
        std::lock_guard<std::recursive_mutex> lock(metrics_mtx_);
        if (n_tokens == 0) {
            return;
        }
        if (n_prompt_queued == 0) {
            t_prompt_start = t_decode_start;
        }
        n_prompt_queued += n_tokens;
    }

    // call only after the context is synchronized, otherwise the time is meaningless
    void metrics_flush_prompt() {
        std::lock_guard<std::recursive_mutex> lock(metrics_mtx_);
        if (n_prompt_queued == 0) {
            return;
        }
        metrics.add_prompt(n_prompt_queued, ggml_time_us() - t_prompt_start);
        n_prompt_queued = 0;
    }

    // has_output is computed by the caller, which also already synchronized the context if it is set
    void metrics_post_decode(server_stream & stream, int32_t off, int32_t n_tokens, bool has_output) {
        std::lock_guard<std::recursive_mutex> lock(metrics_mtx_);
        // MAD-LAB pipeline-streams: batch + t.id_slot are STREAM-local (id_slot is
        // slot.stream_slot_idx), so index through the stream, not the impl-level batch/slots.
        server_batch & batch = *stream.batch;
        metrics.n_decode++;
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                metrics.n_busy_slots++;
            }
            metrics.n_tokens_max = std::max(metrics.n_tokens_max, (uint64_t) slot.prompt.n_tokens());
        }

        // apply enqueued prompt tokens stats
        // note: a slot can be released before we get here, which clears its stats
        //       the tokens were still computed, counted in the global metrics, not in slot
        uint64_t n_prompt_tokens = 0;

        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];

            if (!t.is_prompt) {
                continue; // generated tokens are handled after sampling
            }

            n_prompt_tokens++;

            auto & slot = *stream.slots[t.id_slot];
            if (slot.stats.is_set()) {
                slot.stats.n_prompt_processed++;
            }
        }

        metrics_queue_prompt(n_prompt_tokens);

        if (has_output) {
            // the context is already synchronized, so the timings are correct
            metrics_flush_prompt();
        }

        // advance the prompt timing of the slots that had tokens in this batch
        // note: a second pass, it must run after the sync to reflect the compute
        const int64_t t_now = ggml_time_us();
        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];
            auto & slot = *stream.slots[t.id_slot];
            if (t.is_prompt && slot.stats.is_set()) {
                slot.stats.set_prompt_last(t_now);
            }
        }
    }

    // flush any queued prompt metrics if all slots are now idle
    void metrics_flush_idle() {
        std::lock_guard<std::recursive_mutex> lock(metrics_mtx_);
        if (n_prompt_queued == 0) {
            return;
        }

        llama_synchronize(ctx_tgt);
        metrics_flush_prompt();
    }

    void metrics_on_prediction(const server_slot & slot) {
        std::lock_guard<std::recursive_mutex> lock(metrics_mtx_);
        const uint64_t t_us    = slot.stats.t_gen_us();
        const uint64_t n       = slot.stats.n_gen;
        const uint64_t n_steps = slot.stats.n_gen_steps();

        metrics.predict       .add(n, n_steps, t_us);
        metrics.predict_bucket.add(n, n_steps, t_us);

        metrics.n_draft_tokens      += slot.stats.n_draft_tokens;
        metrics.n_draft_accepted    += slot.stats.n_draft_accepted;
        metrics.n_draft_verif_steps += slot.stats.n_draft_verif_steps;

        auto & dst = metrics.n_accepted_per_pos;
        const auto & src = slot.n_accepted_per_pos;

        if (dst.size() < src.size()) {
            dst.resize(src.size(), 0);
        }
        for (size_t i = 0; i < src.size(); i++) {
            dst[i] += src[i];
        }
    }
};

//
// server_context (public API)
//

server_context::server_context() : impl(new server_context_impl()) {}
server_context::~server_context() = default;

bool server_context::load_model(common_params & params) {
    return impl->load_model(params);
}

void server_context::start_loop() {
    auto & params = impl->params_base;
    impl->queue_tasks.start_loop(params.sleep_idle_seconds * 1000);
}

void server_context::terminate() {
    impl->queue_tasks.terminate();
    impl->queue_results.terminate();
}

void server_context::slot_autosave() {
    impl->slot_autosave();
}

void server_context::slot_autorestore() {
    impl->slot_autorestore();
}

void server_context::slot_autosave_all() {
    impl->slot_autosave_all();
}

void server_context::slot_autorestore_all() {
    impl->slot_autorestore_all();
}

llama_context * server_context::get_llama_context() const {
    return impl->ctx_tgt;
}

server_response_reader server_context::get_response_reader() {
    return impl->get_response_reader();
}

server_context_meta server_context::get_meta() const {
    auto bos_id = llama_vocab_bos(impl->vocab);
    auto eos_id = llama_vocab_eos(impl->vocab);
    auto bos_token_str = bos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, bos_id, true) : "";
    auto eos_token_str = eos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, eos_id, true) : "";

    const char * ftype_name = llama_ftype_name(llama_model_ftype(impl->model_tgt));

    std::vector<std::string> tts_voices;
    if (impl->mctx) {
        for (int32_t i = 0; i < mtmd_gen_audio_get_info(impl->mctx).n_voices; i++) {
            tts_voices.push_back(mtmd_gen_audio_voice_name(impl->mctx, i));
        }
    }

    return server_context_meta {
        /* build_info              */ std::string(llama_build_info()),
        /* model_name              */ impl->model_name,
        /* model_aliases           */ impl->model_aliases,
        /* model_tags              */ impl->model_tags,
        /* model_path              */ impl->params_base.model.path,
        /* model_output_modalities */ server_model_output_modalities(impl->model_tgt, impl->has_cap_chat(), impl->has_cap_tts()),
        /* has_mtmd                */ impl->mctx != nullptr,
        /* has_inp_image           */ impl->chat_params.allow_image,
        /* has_inp_audio           */ impl->chat_params.allow_audio,
        /* has_inp_video           */ impl->chat_params.allow_video,
        /* has_cap_chat            */ impl->has_cap_chat(),
        /* has_cap_tts             */ impl->has_cap_tts(),
        /* has_audio_stream        */ impl->mtmd_cap.audio_stream,
        /* tts_voices              */ std::move(tts_voices),
        /* json_ui_settings        */ impl->json_ui_settings,
        /* slot_n_ctx              */ impl->n_ctx_slot(),
        /* pooling_type            */ llama_pooling_type(impl->ctx_tgt),

        /* chat_params             */ impl->chat_params,
        /* chat_template_caps      */ common_chat_templates_get_caps(impl->chat_params.tmpls.get()),

        /* bos_token_str           */ bos_token_str,
        /* eos_token_str           */ eos_token_str,
        /* fim_pre_token           */ llama_vocab_fim_pre(impl->vocab),
        /* fim_sub_token           */ llama_vocab_fim_suf(impl->vocab),
        /* fim_mid_token           */ llama_vocab_fim_mid(impl->vocab),
        /* fim_pad_token           */ llama_vocab_fim_pad(impl->vocab),
        /* fim_rep_token           */ llama_vocab_fim_rep(impl->vocab),
        /* fim_sep_token           */ llama_vocab_fim_sep(impl->vocab),

        /* logit_bias_eog          */ impl->params_base.sampling.logit_bias_eog,

        /* model_vocab_type        */ llama_vocab_type(impl->vocab),
        /* model_vocab_n_tokens    */ llama_vocab_n_tokens(impl->vocab),
        /* model_n_ctx_train       */ llama_model_n_ctx_train(impl->model_tgt),
        /* model_n_embd_inp        */ llama_model_n_embd(impl->model_tgt),
        /* model_n_params          */ llama_model_n_params(impl->model_tgt),
        /* model_size              */ llama_model_size(impl->model_tgt),
        /* model_ftype             */ ftype_name,
    };
}

// generator-like API for HTTP response generation
// may have bypass_sleep = true if the task does not use ctx_server
struct server_res_generator : server_res_spipe {
    server_response_reader rd;
    server_queue * queue_awake = nullptr; // set while this response keeps the server awake
    server_res_generator(server_queue & queue_tasks, server_response & queue_results, int sleep_idle_seconds, bool bypass_sleep = false)
            : rd(queue_tasks, queue_results, HTTP_POLLING_SECONDS) {
        // fast path in case sleeping is disabled
        bypass_sleep |= sleep_idle_seconds < 0;
        if (!bypass_sleep) {
            queue_tasks.wait_until_no_sleep();
            queue_awake = &queue_tasks;
        }
    }
    ~server_res_generator() {
        if (queue_awake) {
            queue_awake->release_inflight();
        }
    }
    void ok(const json & response_data) {
        status = 200;
        data = safe_json_to_str(response_data);
    }
    void error(const json & error_data) {
        status = json_value(error_data, "code", 500);
        data = safe_json_to_str({{ "error", error_data }});
    }
};

void server_context::set_state_callback(server_state_callback_t callback) {
    impl->callback_state = std::move(callback);
}

void server_context::set_video_decoder(const mtmd_helper_video_decoder * decoder) {
    impl->init_opt.video_params.decoder = decoder;
}

//
// server_routes
//

std::unique_ptr<server_res_generator> server_routes::handle_completions_impl(
            const server_http_req & req,
            server_task_type type,
            const json & data,
            const std::vector<raw_buffer> & files,
            task_response_type res_type,
            const common_chat_session & chat_session) {
    GGML_ASSERT(type == SERVER_TASK_TYPE_COMPLETION || type == SERVER_TASK_TYPE_INFILL);

    auto res = create_response();
    auto completion_id = gen_chatcmplid();
    auto & rd = res->rd;
    auto & params = this->params;

    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_chat()) {
        res->error(format_error_response("this server does not support chat/completions", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    int32_t sse_ping_interval = params.sse_ping_interval;

    try {
        std::vector<server_task> tasks;

        const auto & prompt = data.at("prompt");
        // TODO: this log can become very long, put it behind a flag or think about a more compact format
        //SRV_DBG("Prompt: %s\n", prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());

        if (!params.path_prompts_log_dir.empty()) {
            const auto file_path = std::filesystem::path(params.path_prompts_log_dir) / string_format("%012" PRId64 ".txt", ggml_time_ms());
            std::ofstream f(file_path);
            if (f) {
                f << (prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());
            } else {
                SRV_ERR("failed to create %s\n", file_path.string().c_str());
            }
        }

        // process prompt
        std::vector<server_tokens> inputs;

        if (res_type != TASK_RESPONSE_TYPE_NONE && ctx_server.mctx != nullptr) {
            // This is the case used by OAI compatible chat path with MTMD. TODO It can be moved to the path below.
            inputs.push_back(process_mtmd_prompt(ctx_server.mctx, prompt.get<std::string>(), files, ctx_server.init_opt));
        } else {
            // Everything else, including multimodal completions.
            inputs = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, true, true, ctx_server.init_opt);
        }

        // tasks.reserve(inputs.size()); // TODO: this is inaccurate due to child tasks

        for (size_t i = 0; i < inputs.size(); i++) {
            server_task task = server_task(type);

            task.id = rd.get_new_id();

            task.tokens = std::move(inputs[i]);
            task.params = server_schema::eval_llama_cmpl_schema(
                    ctx_server.vocab,
                    params,
                    meta->logit_bias_eog,
                    data);

            task.apply_chat_session(chat_session);

            task.id_slot = json_value(data, "id_slot", -1);
            sse_ping_interval = task.params.sse_ping_interval;

            // OAI-compat
            task.params.res_type          = res_type;
            task.params.oaicompat_cmpl_id = completion_id;
            task.params.oaicompat_model   = meta->model_name;

            // prepare child tasks
            if (task.params.n_cmpl > 1) {
                int n_children = task.params.n_cmpl - 1;
                for (int j = 0; j < n_children; j++) {
                    task.add_child(task.id, rd.get_new_id());
                }
            }

            tasks.push_back(std::move(task));
        }

        rd.post_tasks(std::move(tasks), chat_session);
    } catch (const std::exception & e) {
        res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool stream = json_value(data, "stream", false);

    if (!stream) {
        // non-stream, wait for the results
        auto all_results = rd.wait_for_all(req.should_stop);
        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        } else {
            json arr = json::array();
            for (auto & res : all_results.results) {
                GGML_ASSERT(dynamic_cast<server_task_result_cmpl_final*>(res.get()) != nullptr);
                arr.push_back(res->to_json());
            }
            GGML_ASSERT(!arr.empty() && "empty results");
            if (arr.size() == 1) {
                // if single request, return single object instead of array
                res->ok(arr[0]);
            } else if (res_type == TASK_RESPONSE_TYPE_OAI_CHAT || res_type == TASK_RESPONSE_TYPE_OAI_CMPL) {
                // if multiple results in OAI format, we need to re-format them
                json & usage   = arr[0]["usage"];
                json & choices = arr[0]["choices"];
                for (size_t i = 1; i < arr.size(); i++) {
                    choices.push_back(std::move(arr[i]["choices"][0]));
                }

                // OAI counts generated tokens across all choices
                int64_t n_completion_tokens = 0;
                for (auto & item : arr) {
                    n_completion_tokens += item["usage"]["completion_tokens"].get<int64_t>();
                }
                usage["completion_tokens"] = n_completion_tokens;
                usage["total_tokens"]      = usage["prompt_tokens"].get<int64_t>() + n_completion_tokens;

                res->ok(arr[0]);
            } else {
                // multi-results, non-OAI compat
                res->ok(arr);
            }
        }
    } else {
        // in streaming mode, the first error must be treated as non-stream response
        // this is to match the OAI API behavior
        // ref: https://github.com/ggml-org/llama.cpp/pull/16486#discussion_r2419657309
        auto first_result = rd.next(req.should_stop);
        if (first_result == nullptr) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }

        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }

        GGML_ASSERT(
            dynamic_cast<server_task_result_cmpl_partial*>(first_result.get()) != nullptr ||
            dynamic_cast<server_task_result_cmpl_final*>  (first_result.get()) != nullptr
        );

        // next responses are streamed
        // to be sent immediately
        json first_result_json = first_result->to_json();
        if (first_result_json == nullptr) {
            res->data = ""; // simply send HTTP headers and status code
        } else if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
            res->data = format_anthropic_sse(first_result_json);
        } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
            res->data = format_oai_resp_sse(first_result_json);
        } else {
            res->data = format_oai_sse(first_result_json);
        }
        res->status = 200;
        res->content_type = "text/event-stream";
        res->set_next([res_this = res.get(), res_type, sse_ping_interval](std::string & output) -> bool {
            static auto format_error = [](task_response_type res_type, const json & res_json) {
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    return format_anthropic_sse({
                        {"event", "error"},
                        {"data", res_json},
                    });
                } else {
                    return format_oai_sse(json {{ "error", res_json }});
                }
            };

            auto effective_should_stop = [&res_this]() {
                return res_this->should_stop();
            };

            try {
                if (effective_should_stop()) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    return false; // should_stop condition met
                }

                if (!res_this->data.empty()) {
                    // flush the first chunk
                    output = std::move(res_this->data);
                    res_this->data.clear();
                    return true;
                }

                server_response_reader & rd = res_this->rd;

                // check if there is more data
                if (!rd.has_next()) {
                    switch (res_type) {
                        case TASK_RESPONSE_TYPE_NONE:
                        case TASK_RESPONSE_TYPE_OAI_RESP:
                        case TASK_RESPONSE_TYPE_ANTHROPIC:
                            output = "";
                            break;

                        default:
                            output = "data: [DONE]\n\n";
                            break;
                    }
                    SRV_DBG("%s", "all results received, terminating stream\n");
                    return false; // no more data, terminate
                }

                // receive subsequent results
                bool timeout = false;
                int64_t start_time = ggml_time_ms();
                auto result = rd.next([&timeout, &start_time, sse_ping_interval, &effective_should_stop]() {
                    if (effective_should_stop()) {
                        return true; // should_stop condition met
                    } else if (sse_ping_interval > 0 && ggml_time_ms() - start_time > (int64_t)sse_ping_interval * 1000) {
                        timeout = true;
                        return true; // timeout
                    }
                    return false;
                });

                if (timeout) {
                    // some clients may time out (e.g. undici) will time out if no data is received for a while, so we need to send a ping to keep the connection alive
                    SRV_DBG("%s", "sending SSE ping\n");
                    output = ":\n\n";
                    return true;
                }

                if (result == nullptr) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    GGML_ASSERT(effective_should_stop());
                    return false; // should_stop condition met
                }

                // send the results
                if (result->is_error()) {
                    json res_json = result->to_json();
                    output = format_error(res_type, res_json);
                    SRV_DBG("%s", "error received during streaming, terminating stream\n");
                    return false; // terminate on error
                } else {
                    GGML_ASSERT(
                        dynamic_cast<server_task_result_cmpl_partial*>(result.get()) != nullptr
                        || dynamic_cast<server_task_result_cmpl_final*>(result.get()) != nullptr
                    );
                    json res_json = result->to_json();
                    if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                        output = format_anthropic_sse(res_json);
                    } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
                        output = format_oai_resp_sse(res_json);
                    } else {
                        output = format_oai_sse(res_json);
                    }
                }

                // has next data, continue
                return true;

            } catch (const std::exception & e) {
                json error_json = format_error_response(e.what(), ERROR_TYPE_SERVER);
                output = format_error(res_type, error_json);

                // terminate on exception
                return false;
            }
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::create_response(bool bypass_sleep) {
    return std::make_unique<server_res_generator>(queue_tasks, queue_results, params.sleep_idle_seconds, bypass_sleep);
}

server_routes::server_routes(const common_params & params, server_context & ctx_server)
        : params(params),
          ctx_server(*ctx_server.impl),
          queue_tasks(ctx_server.impl->queue_tasks),
          queue_results(ctx_server.impl->queue_results) {
    init_routes();

    // note: this must be registered before load_model()
    //       so that on sleep phase, the callback is called before ctx is destroyed
    queue_tasks.on_sleeping_state([this](bool is_sleeping) {
        update_cached_responses(is_sleeping);
    });
}

static json get_res_model_info(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return {
        {"id",       meta.model_name},
        {"aliases",  meta.model_aliases},
        {"tags",     meta.model_tags},
        {"object",   "model"},
        {"architecture", server_model_architecture_json(
            meta.has_inp_image,
            meta.has_inp_audio,
            meta.has_inp_video,
            meta.model_output_modalities)},
        {"created",  std::time(0)},
        {"owned_by", "llamacpp"},
        {"meta",     {
            {"vocab_type",  meta.model_vocab_type},
            {"n_vocab",     meta.model_vocab_n_tokens},
            {"n_ctx",       meta.slot_n_ctx},
            {"n_ctx_train", meta.model_n_ctx_train},
            {"n_embd",      meta.model_n_embd_inp},
            {"n_params",    meta.model_n_params},
            {"size",        meta.model_size},
            {"ftype",       meta.model_ftype},
        }},
    };
}

static json get_res_models(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return json{
        {"models", json::array({
            {
                {"name",  meta.model_name},
                {"model", meta.model_name},
                {"modified_at", ""},
                {"size", ""},
                {"digest", ""}, // dummy value, llama.cpp does not support managing model file's hash
                {"type", "model"},
                {"description", ""},
                {"tags", json::array({""})},
                {"capabilities", meta.has_mtmd ? json::array({"completion","multimodal"}) : json::array({"completion"})},
                {"parameters", ""},
                {"details", {
                    {"parent_model", ""},
                    {"format", "gguf"},
                    {"family", ""},
                    {"families", json::array({""})},
                    {"parameter_size", ""},
                    {"quantization_level", ""}
                }}
            }
        })},
        {"object", "list"},
        {"data", json::array({
            get_res_model_info(meta),
        })}
    };
}

static json get_res_props(const server_context_meta & meta, const common_params & params, bool is_sleeping) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    task_params tparams;
    tparams.sampling = params.sampling;
    json default_generation_settings_for_props = json {
        { "params", tparams.to_json(true) },
        { "n_ctx",  meta.slot_n_ctx },
    };

    std::string tmpl_default = common_chat_templates_source(meta.chat_params.tmpls.get(), "");
    std::string tmpl_tools   = common_chat_templates_source(meta.chat_params.tmpls.get(), "tool_use");

    json props = {
        { "default_generation_settings", default_generation_settings_for_props },
        { "total_slots",                 params.n_parallel },
        { "model_alias",                 meta.model_name },
        { "model_ftype",                 meta.model_ftype },
        { "model_path",                  meta.model_path },
        { "modalities",                  json {
            {"vision", meta.has_inp_image},
            {"video",  meta.has_inp_video},
            {"audio",  meta.has_inp_audio},
        } },
        { "media_marker",                get_media_marker() },
        { "endpoint_slots",              params.endpoint_slots },
        { "endpoint_props",              params.endpoint_props },
        { "endpoint_metrics",            params.endpoint_metrics },
        { "ui",                          params.ui },
        { "ui_settings",                 meta.json_ui_settings },
        { "chat_template",               tmpl_default },
        { "chat_template_caps",          meta.chat_template_caps },
        { "bos_token",                   meta.bos_token_str },
        { "eos_token",                   meta.eos_token_str },
        { "build_info",                  meta.build_info },
        { "is_sleeping",                 is_sleeping },
        { "cors_proxy_enabled",          params.ui_mcp_proxy },
        { "ui_agent",                    params.ui_agent },
    };

    if (!params.server_connect_code.empty()) {
        props["connect_code"] = params.server_connect_code;
    }
    if (!meta.tts_voices.empty()) {
        props["voices"] = meta.tts_voices;
    }
    if (params.use_jinja) {
        if (!tmpl_tools.empty()) {
            props["chat_template_tool_use"] = tmpl_tools;
        }
    }

    return props;
}

json server_routes::get_model_info() const {
    return get_res_model_info(*meta);
}

// body of /tts and /v1/audio/speech; multipart form fields arrive as strings, the numeric and boolean params get their types back
static json parse_tts_body(const server_http_req & req) {
    json body = json::parse(req.body);
    for (const char * k : { "top_k", "n_predict", "max_tokens", "seed", "flow_steps" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stoll(body[k].get<std::string>());
        }
    }
    for (const char * k : { "top_p", "temperature", "repeat_penalty", "repetition_penalty", "speed", "loudness", "cfg_scale" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stof(body[k].get<std::string>());
        }
    }
    if (body.contains("stream") && body["stream"].is_string()) {
        body["stream"] = body["stream"] == "true";
    }
    return body;
}

void server_routes::init_routes() {
    // IMPORTANT: all lambda functions must start with create_response()
    // this is to ensure that the server_res_generator can handle sleeping case correctly

    this->get_health = [this](const server_http_req &) {
        // error and loading states are handled by middleware
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        res->ok({{"status", "ok"}});
        return res;
    };

    this->get_metrics = [this](const server_http_req & req) {
        auto res = create_response(true);
        if (!params.endpoint_metrics) {
            res->error(format_error_response("This server does not support metrics endpoint. Start it with `--metrics`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // render response using cached_metrics
        auto use_cached_metrics = [&]() {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->headers["Process-Start-Time-Unix"] = std::to_string(cached_metrics.t_start);
            server_task_result_metrics tmp;
            tmp.metrics = cached_metrics;
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = tmp.to_metrics();
            // the gauges are averaged over the window between two scrapes
            cached_metrics.reset_bucket();
            should_reset_buckets = true;
        };

        if (queue_tasks.is_sleeping()) {
            use_cached_metrics();

        } else {
            // request slots data using task queue
            {
                server_task task(SERVER_TASK_TYPE_METRICS);
                task.id = res->rd.get_new_id();
                // the gauges are averaged over the window between two scrapes
                task.metrics_reset_bucket = true;
                res->rd.post_task(std::move(task), true); // high-priority task
            }

            // a task posted right before sleeping is never processed, do not wait for it
            auto result = res->rd.next([&]{
                return req.should_stop() || queue_tasks.is_sleeping();
            });
            if (!result) {
                if (!req.should_stop()) {
                    use_cached_metrics();
                }
                return res;
            }

            if (result->is_error()) {
                res->error(result->to_json());
                return res;
            }

            auto res_task = dynamic_cast<server_task_result_metrics*>(result.get());
            GGML_ASSERT(res_task != nullptr);

            res->headers["Process-Start-Time-Unix"] = std::to_string(res_task->metrics.t_start);
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = res_task->to_metrics();
        }

        return res;
    };

    this->get_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (!params.endpoint_slots) {
            res->error(format_error_response("This server does not support slots endpoint. Start it with `--slots`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // request slots data using task queue
        {
            server_task task(SERVER_TASK_TYPE_SLOT_GET);
            task.id = res->rd.get_new_id();
            res->rd.post_task(std::move(task), true); // high-priority task
        }

        // get the result
        auto result = res->rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        auto * res_task = dynamic_cast<server_task_result_slots*>(result.get());
        GGML_ASSERT(res_task != nullptr);

        // optionally return "fail_on_no_slot" error
        if (!req.get_param("fail_on_no_slot").empty()) {
            if (res_task->n_idle_slots == 0) {
                res->error(format_error_response("no slot available", ERROR_TYPE_UNAVAILABLE));
                return res;
            }
        }

        // MAD-133: enrich each slot's JSON with paged-tier residency
        // (blocks_hot / blocks_warm / blocks_cold / fingerprints).
        // Skipped when paged isn't on or the slot's id is missing.
        json slots_out = res_task->to_json();
        if (slots_out.is_array() && ctx_server.ctx_tgt) {
            llama_kv_cache_paged * paged_cache = mt_get_paged_cache(llama_get_memory(ctx_server.ctx_tgt));
            if (paged_cache) {
                for (auto & slot : slots_out) {
                    if (!slot.contains("id")) continue;
                    const llama_seq_id sid = slot["id"].get<llama_seq_id>();
                    if (sid < 0) continue;
                    slot["tier"] = {
                        {"blocks_hot",   paged_cache->n_gpu_blocks_for(sid)},
                        {"blocks_warm",  paged_cache->n_warm_blocks_for(sid)},
                        {"blocks_cold",  paged_cache->n_blocks_cold_for(sid)},
                        {"fingerprints", paged_cache->n_fingerprints_for_seq(sid)},
                    };
                }
            }
        }

        res->ok(slots_out);
        return res;
    };

    this->post_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (params.slot_save_path.empty()) {
            res->error(format_error_response("This server does not support slots action. Start it with `--slot-save-path`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::string id_slot_str = req.get_param("id_slot");

        int id_slot;
        try {
            id_slot = std::stoi(id_slot_str);
        } catch (const std::exception &) {
            res->error(format_error_response("Invalid slot ID", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        std::string action = req.get_param("action");

        if (action == "save") {
            return handle_slots_save(req, id_slot);
        }
        if (action == "restore") {
            return handle_slots_restore(req, id_slot);
        }
        if (action == "erase") {
            return handle_slots_erase(req, id_slot);
        }

        res->error(format_error_response("Invalid action", ERROR_TYPE_INVALID_REQUEST));
        return res;
    };

    this->get_props = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_props);
        } else {
            res->ok(get_res_props(*meta, params, false));
        }
        return res;
    };

    this->post_props = [this](const server_http_req &) {
        auto res = create_response();
        if (!params.endpoint_props) {
            res->error(format_error_response("This server does not support changing global properties. Start it with `--props`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }
        // update any props here

        res->ok({{ "success", true }});
        return res;
    };

    this->post_infill = [this](const server_http_req & req) {
        auto res = create_response();
        // check model compatibility
        std::string err;
        if (llama_vocab_fim_pre(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "prefix token is missing. ";
        }
        if (llama_vocab_fim_suf(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "suffix token is missing. ";
        }
        if (llama_vocab_fim_mid(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "middle token is missing. ";
        }
        if (!err.empty()) {
            res->error(format_error_response(string_format("Infill is not supported by this model: %s", err.c_str()), ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // validate input
        json data = json::parse(req.body);
        if (data.contains("prompt") && !data.at("prompt").is_string()) {
            // prompt is optional
            res->error(format_error_response("\"prompt\" must be a string", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_prefix")) {
            res->error(format_error_response("\"input_prefix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_suffix")) {
            res->error(format_error_response("\"input_suffix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (data.contains("input_extra") && !data.at("input_extra").is_array()) {
            // input_extra is optional
            res->error(format_error_response("\"input_extra\" must be an array of {\"filename\": string, \"text\": string}", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        json input_extra = json_value(data, "input_extra", json::array());
        for (const auto & chunk : input_extra) {
            // { "text": string, "filename": string }
            if (!chunk.contains("text") || !chunk.at("text").is_string()) {
                res->error(format_error_response("extra_context chunk must contain a \"text\" field with a string value", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            // filename is optional
            if (chunk.contains("filename") && !chunk.at("filename").is_string()) {
                res->error(format_error_response("extra_context chunk's \"filename\" field must be a string", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
        }
        data["input_extra"] = input_extra; // default to empty array if it's not exist

        std::string prompt = json_value(data, "prompt", std::string());
        std::vector<server_tokens> tokenized_prompts = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, false, true, ctx_server.init_opt);
        SRV_DBG("creating infill tasks, n_prompts = %d\n", (int) tokenized_prompts.size());
        data["prompt"] = format_prompt_infill(
            ctx_server.vocab,
            data.at("input_prefix"),
            data.at("input_suffix"),
            data.at("input_extra"),
            params.n_batch,
            params.n_predict,
            meta->slot_n_ctx,
            params.spm_infill,
            tokenized_prompts[0].get_tokens() // TODO: this could maybe be multimodal.
        );

        std::vector<raw_buffer> files; // dummy
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_INFILL,
            data,
            files,
            TASK_RESPONSE_TYPE_NONE); // infill is not OAI compatible
    };

    this->post_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_NONE);
    };

    this->post_completions_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_OAI_CMPL);
    };

    this->post_chat_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = json::parse(req.body);
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_CHAT,
            session);
    };

    this->post_chat_completions_tok = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_CHAT);
    };

    this->post_control = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        const std::string cmpl_id = json_value(body, "id", std::string());
        const std::string action  = json_value(body, "action", std::string());
        if (cmpl_id.empty()) {
            res->error(format_error_response("missing completion id", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (action != "reasoning_end") {
            res->error(format_error_response("unknown control action", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id              = rd.get_new_id();
            task.params.control_cmpl_id = cmpl_id;
            task.params.control_action  = SERVER_CONTROL_ACTION_REASONING_END;
            rd.post_task(std::move(task));
        }

        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res;
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        res->ok(result->to_json());
        return res;
    };

    this->post_responses_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_responses_to_chatcmpl(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: OpenAI Responses -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_RESP,
            session);
    };

    this->post_responses_tok_oai = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_RESP);
    };

    this->post_transcriptions_oai = [this](const server_http_req & req) {
        auto res = create_response();

        if (!meta->has_mtmd || !meta->chat_params.allow_audio) {
            res->error(format_error_response("The current model does not support audio input.", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::vector<raw_buffer> files;
        json body = convert_transcriptions_to_chatcmpl(
            json::parse(req.body),
            meta->chat_params.tmpls.get(),
            req.files,
            files);
        SRV_DBG("%s\n", "Request converted: OpenAI Transcriptions -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_ASR,
            session);
    };

    // realtime transcription over websocket, modeled after the OpenAI realtime API
    // audio is PCM16 mono at the model sample rate, sent as base64 in input_audio_buffer.append events
    // input_audio_buffer.commit with "final": true ends the input, closing the socket also ends it
    this->ws_realtime = [this](const server_http_req & req, server_http_context::ws_conn & conn) {
        // make sure sleep state is handled by create_response()
        auto res = create_response();

        auto send_event = [&conn](json ev) {
            ev["event_id"] = "event_" + random_string();
            conn.send(safe_json_to_str(ev));
        };
        auto send_error_event = [&send_event](const std::string & message, const std::string & type) {
            send_event(json {
                {"type", "error"},
                {"error", {
                    {"type",    type},
                    {"code",    nullptr},
                    {"message", message},
                    {"param",   nullptr},
                }},
            });
        };

        // models that answer after the audio hold a conversation, see server-realtime.h
        // live transcription: Voxtral Realtime (no chat), or an "asr" model in a session opened with ?intent=transcription
        const bool live_asr = !ctx_server.asr_prompt.empty() && req.get_param("intent") == "transcription";
        if (ctx_server.mtmd_cap.audio_duplex || (ctx_server.mtmd_cap.audio_stream && ctx_server.mtmd_cap.chat && !live_asr)) {
            server_realtime_conversation({queue_tasks, queue_results, *meta, params, ctx_server.mctx, ctx_server.mtmd_cap, ctx_server.vocab}, conn);
            return;
        }

        if (!meta->has_audio_stream) {
            send_error_event("The current model does not support realtime transcription.", "invalid_request_error");
            conn.close();
            return;
        }

        const std::string session_id = "sess_" + random_string();
        const int model_rate = mtmd_get_audio_sample_rate(ctx_server.mctx);
        json session_config = json {
            {"id",     session_id},
            {"object", "realtime.transcription_session"},
            {"type",   "transcription"},
            {"audio",  {{"input", {
                {"format",          {{"type", "audio/pcm"}, {"rate", model_rate}}},
                {"transcription",   {{"model", meta->model_name}}},
                {"turn_detection",  nullptr},
                {"noise_reduction", nullptr},
            }}}},
        };

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_TRANSCRIBE_RT);
            task.id = rd.get_new_id();
            task.params.sampling          = params.sampling;
            task.params.stream            = true;
            task.params.oaicompat_cmpl_id = session_id;
            task.params.oaicompat_model   = meta->model_name;
            rd.post_task(std::move(task));
        }

        // the slot answers once its audio stream is live, the session starts there
        {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result || result->is_error()) {
                if (result) {
                    send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                }
                conn.close();
                return;
            }
        }
        send_event(json {{"type", "session.created"}, {"session", session_config}});

        // one item per committed audio buffer, deltas are attributed to the current item
        std::mutex  mutex_item;
        std::string item_id = "item_" + random_string();
        std::string item_prev; // the committed item before item_id, empty for the first one
        std::string item_text;

        // called with mutex_item held
        auto send_completed = [&]() {
            send_event(json {
                {"type",          "conversation.item.input_audio_transcription.completed"},
                {"item_id",       item_id},
                {"content_index", 0},
                {"transcript",    item_text},
            });
            item_text.clear();
        };

        auto post_control = [&](server_control_action action, std::vector<float> && audio) {
            server_response_reader ctl(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id                     = ctl.get_new_id();
            task.params.control_action  = action;
            task.params.control_cmpl_id = session_id;
            task.params.control_audio   = std::move(audio);
            ctl.post_task(std::move(task));
            auto result = ctl.next([&conn]() { return !conn.is_open(); });
            auto * control = result ? dynamic_cast<server_task_result_control *>(result.get()) : nullptr;
            return control && control->success;
        };

        // client events are read on this thread, the transcript is sent from the thread below
        std::atomic<bool> input_ended{false};
        std::thread reader([&]() {
            int                        input_rate = model_rate;
            mtmd_helper::resampler_ptr resampler; // input_rate -> model_rate
            std::string msg;
            while (conn.read(msg) != 0) {
                json ev;
                try {
                    ev = json::parse(msg);
                } catch (const std::exception &) {
                    send_error_event("invalid JSON", "invalid_request_error");
                    continue;
                }
                const std::string type = json_value(ev, "type", std::string());
                if (type == "session.update" || type == "transcription_session.update") {
                    const json session = json_value(ev, "session", json::object());
                    const json audio   = session.is_object() ? session.value("audio", json::object()) : json::object();
                    const json in      = audio.is_object() ? audio.value("input", json::object()) : json::object();
                    if (in.is_object() && in.contains("format") && in["format"].is_object()) {
                        const int rate = json_value(in["format"], "rate", input_rate);
                        if (rate < 8000 || rate > 192000) {
                            send_error_event("session.update: the input audio rate must be between 8000 and 192000 Hz", "invalid_request_error");
                            continue;
                        }
                        if (rate != input_rate) {
                            input_rate = rate;
                            resampler.reset();
                            session_config["audio"]["input"]["format"]["rate"] = rate;
                        }
                    }
                    send_event(json {{"type", "session.updated"}, {"session", session_config}});
                } else if (type == "input_audio_buffer.append") {
                    std::string pcm;
                    try {
                        pcm = base64::decode(json_value(ev, "audio", std::string()));
                    } catch (const std::exception &) {
                        send_error_event("invalid base64 audio", "invalid_request_error");
                        continue;
                    }
                    std::vector<float> samples(pcm.size() / 2);
                    for (size_t i = 0; i < samples.size(); i++) {
                        int16_t v;
                        memcpy(&v, pcm.data() + 2 * i, sizeof(v));
                        samples[i] = v / 32768.0f;
                    }
                    if (!resampler) {
                        resampler.reset(mtmd_helper_resampler_init(input_rate, model_rate));
                        if (!resampler) {
                            send_error_event("failed to initialize the audio resampler", "server_error");
                            break;
                        }
                    }
                    const float * out = nullptr;
                    const int64_t n   = mtmd_helper_resampler_process(resampler.get(), samples.data(), samples.size(), &out);
                    if (n < 0) {
                        send_error_event("failed to resample the audio", "server_error");
                        break;
                    }
                    if (n == 0) {
                        continue;
                    }
                    if (out != samples.data()) {
                        samples.assign(out, out + n);
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_APPEND, std::move(samples))) {
                        break;
                    }
                } else if (type == "input_audio_buffer.commit") {
                    // "final": true ends the input, the last item is completed when the stream drains
                    if (json_value(ev, "final", false)) {
                        input_ended = true;
                        post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
                        continue;
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_COMMIT, {})) {
                        break;
                    }
                    // completed is sent once the rows of the committed audio are decoded (audio_commit_drained below)
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_event(json {
                        {"type",             "input_audio_buffer.committed"},
                        {"previous_item_id", item_prev.empty() ? json(nullptr) : json(item_prev)},
                        {"item_id",          item_id},
                    });
                } else if (type == "input_audio_buffer.clear") {
                    send_event(json {{"type", "input_audio_buffer.cleared"}});
                } else {
                    send_error_event("unknown event type: " + type, "invalid_request_error");
                }
            }
            if (!input_ended.exchange(true)) {
                post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
            }
            // the result loop waits on the socket, nobody reads it from here on
            conn.close();
        });

        while (true) {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result) {
                break; // connection closed
            }
            if (result->is_error()) {
                send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                break;
            }
            if (auto * partial = dynamic_cast<server_task_result_cmpl_partial *>(result.get())) {
                if (partial->audio_commit_drained) {
                    // complete the committed item and open the next one
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_completed();
                    item_prev = item_id;
                    item_id   = "item_" + random_string();
                } else if (!partial->content.text.empty()) {
                    std::lock_guard<std::mutex> lock(mutex_item);
                    item_text += partial->content.text;
                    send_event(json {
                        {"type",          "conversation.item.input_audio_transcription.delta"},
                        {"item_id",       item_id},
                        {"content_index", 0},
                        {"delta",         partial->content.text},
                    });
                }
            } else if (result->is_stop()) {
                std::lock_guard<std::mutex> lock(mutex_item);
                send_completed();
                break;
            }
        }

        input_ended = true;
        conn.close();
        reader.join();
    };

    this->post_anthropic_messages = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_anthropic_to_oai(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_ANTHROPIC,
            session);
    };

    this->post_anthropic_count_tokens = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_ANTHROPIC);
    };

    // same with handle_chat_completions, but without inference part
    this->post_apply_template = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy, unused
        common_chat_session session;   // dummy, unused
        json body = json::parse(req.body);
        json data = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        res->ok({{ "prompt", std::move(data.at("prompt")) }});
        return res;
    };

    this->get_models = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_models);
        } else {
            res->ok(get_res_models(*meta));
        }
        return res;
    };

    this->post_tokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        json tokens_response = json::array();
        if (body.count("content") != 0) {
            const bool add_special = json_value(body, "add_special", false);
            const bool parse_special = json_value(body, "parse_special", true);
            const bool with_pieces = json_value(body, "with_pieces", false);

            llama_tokens tokens = tokenize_mixed(ctx_server.vocab, body.at("content"), add_special, parse_special);

            if (with_pieces) {
                for (const auto& token : tokens) {
                    std::string piece = common_token_to_piece(ctx_server.vocab, token);
                    json piece_json;

                    // Check if the piece is valid UTF-8
                    if (is_valid_utf8(piece)) {
                        piece_json = piece;
                    } else {
                        // If not valid UTF-8, store as array of byte values
                        piece_json = json::array();
                        for (unsigned char c : piece) {
                            piece_json.push_back(static_cast<int>(c));
                        }
                    }

                    tokens_response.push_back({
                        {"id", token},
                        {"piece", piece_json}
                    });
                }
            } else {
                tokens_response = tokens;
            }
        }

        res->ok(json{{"tokens", std::move(tokens_response)}});
        return res;
    };

    this->post_detokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        std::string content;
        if (body.count("tokens") != 0) {
            const llama_tokens tokens = body.at("tokens").get<llama_tokens>();
            content = tokens_to_str(ctx_server.vocab, tokens);
        }

        res->ok(json{{"content", std::move(content)}});
        return res;
    };

    this->post_embeddings = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_NONE);
    };

    this->post_embeddings_oai = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_OAI_EMBD);
    };

    this->post_rerank = [this](const server_http_req & req) {
        return handle_rerank_impl(req);
    };

    this->post_tts = [this](const server_http_req & req) {
        return handle_tts_impl(req, parse_tts_body(req));
    };

    this->post_speech_oai = [this](const server_http_req & req) {
        json body = convert_speech_to_tts(parse_tts_body(req));
        SRV_DBG("%s\n", "Request converted: OpenAI Speech -> TTS");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        return handle_tts_impl(req, std::move(body));
    };

    this->post_systemone = [this](const server_http_req & req) {
        auto res = create_response();
        const auto & decision = ctx_server.decision;
        if (decision.type == COMMON_DECISION_TYPE_NONE) {
            res->error(format_error_response("This model is not a decision model", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        const json body = json::parse(req.body);
        const auto questions = decision.parse_questions(body, meta->has_inp_audio);
        const size_t set_size = decision.set_size(questions);

        std::vector<raw_buffer> files;
        const json state = decision.prepare_state(decision.parse_state(body, files));
        if (!files.empty() && (!decision.can_use_images() || !meta->has_inp_image)) {
            res->error(format_error_response("This server does not support image input for decisions. For a model that supports it, start it with `--mmproj`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // one task per variant of each question, or one task for all the questions, or per packed set
        const bool is_packed = decision.is_joint() || set_size > 0;
        auto & rd = res->rd;
        {
            std::vector<server_task> tasks;
            if (decision.is_joint()) {
                server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                task.id = rd.get_new_id();
                decision.fill_task_joint(state, questions, files, ctx_server.mctx, ctx_server.init_opt, task);
                tasks.push_back(std::move(task));
            } else if (set_size > 0) {
                for (size_t i = 0; i < questions.size(); i += set_size) {
                    const std::vector<server_decision_question> set(questions.begin() + i, questions.begin() + std::min(questions.size(), i + set_size));
                    server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                    task.id = rd.get_new_id();
                    decision.fill_task_set(state, set, files, ctx_server.mctx, ctx_server.init_opt, task);
                    tasks.push_back(std::move(task));
                }
            } else {
                for (const auto & question : questions) {
                    for (size_t variant = 0; variant < decision.n_variants(question); variant++) {
                        server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                        task.id = rd.get_new_id();
                        decision.fill_task(state, questions, question, variant, files, ctx_server.mctx, ctx_server.init_opt, task);
                        tasks.push_back(std::move(task));
                    }
                }
            }
            if (decision.can_share_prompt()) {
                tasks = server_decision_group_tasks(std::move(tasks), params.n_parallel);
            }
            rd.post_tasks(std::move(tasks));
        }

        auto all_results = rd.wait_for_all(req.should_stop);

        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        }

        json answers = json::object();
        int32_t n_tokens = 0;
        size_t i_result = 0;
        size_t i_score  = 0;
        for (const auto & question : questions) {
            std::vector<std::vector<float>> scores;
            if (is_packed) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result].get());
                GGML_ASSERT(result != nullptr && i_score + question.options.size() <= result->scores.size());
                scores.emplace_back(result->scores.begin() + i_score, result->scores.begin() + i_score + question.options.size());
                if (i_score == 0) {
                    n_tokens += result->n_tokens;
                }
                i_score += question.options.size();
                if (i_score == result->scores.size()) {
                    i_result++;
                    i_score = 0;
                }
            }
            for (size_t variant = 0; !is_packed && variant < decision.n_variants(question); variant++) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result++].get());
                GGML_ASSERT(result != nullptr);
                scores.push_back(result->scores);
                n_tokens += result->n_tokens;
            }
            answers[question.id] = decision.format_answer(question, scores, !files.empty());
        }

        res->ok(json{
            {"model",   meta->model_name},
            {"answers", answers},
            {"usage",   {
                {"input_tokens",  n_tokens},
                {"output_tokens", 0},
            }},
        });
        return res;
    };

    this->get_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_GET_LORA);
            task.id = rd.get_new_id();
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_get_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };

    this->post_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        if (!body.is_array()) {
            res->error(format_error_response("Request body must be an array", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_SET_LORA);
            task.id = rd.get_new_id();
            task.set_lora = parse_lora_request(body);
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_apply_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_save(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_SAVE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_restore(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_RESTORE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_save_load*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_erase(const server_http_req & req, int id_slot) {
    auto res = create_response();
    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_ERASE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot = id_slot;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_erase*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_embeddings_impl(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    if (!params.embedding) {
        res->error(format_error_response("This server does not support embeddings. Start it with `--embeddings`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    if (res_type != TASK_RESPONSE_TYPE_NONE && meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
        res->error(format_error_response("Pooling type 'none' is not OAI compatible. Please use a different pooling type", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const json body = json::parse(req.body);

    // for the shape of input/content, see tokenize_input_prompts()
    json prompt;
    if (body.count("input") != 0) {
        prompt = body.at("input");
    } else if (body.contains("content")) {
        res_type = TASK_RESPONSE_TYPE_NONE; // "content" field is not OAI compatible
        prompt = body.at("content");
    } else {
        res->error(format_error_response("\"input\" or \"content\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool use_base64 = false;
    if (body.count("encoding_format") != 0) {
        const std::string & format = body.at("encoding_format");
        if (format == "base64") {
            use_base64 = true;
        } else if (format != "float") {
            res->error(format_error_response("The format to return the embeddings in. Can be either float or base64", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    // same shapes as tokenize_input_prompts(), plus OAI content: { "content": [ { "type": "text"|"image_url"|"input_audio"|"input_video", ... } ] }
    auto tokenize_entry = [&](const json & p) {
        if (p.is_object() && p.contains("content")) {
            return tokenize_oai_content_array(ctx_server.vocab, ctx_server.mctx, meta->chat_params, p.at("content"), true, true, ctx_server.init_opt);
        }
        return tokenize_input_subprompt(ctx_server.vocab, ctx_server.mctx, p, true, true, ctx_server.init_opt);
    };

    // dispatch to the appropriate tokenizer based on the shape of the input
    std::vector<server_tokens> tokenized_prompts;
    if (prompt.is_array() && !json_is_array_and_contains_numbers(prompt)) {
        for (const auto & p : prompt) {
            tokenized_prompts.push_back(tokenize_entry(p));
        }
    } else {
        tokenized_prompts.push_back(tokenize_entry(prompt));
    }
    if (tokenized_prompts.empty()) {
        res->error(format_error_response("\"input\" must not be empty", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    for (const auto & tokens : tokenized_prompts) {
        // this check is necessary for models that do not add BOS token to the input
        if (tokens.empty()) {
            res->error(format_error_response("Input content cannot be empty", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int embd_normalize = params.embd_normalize;
    if (body.count("embd_normalize") != 0) {
        embd_normalize = body.at("embd_normalize").get<int>();
        if (meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
            SRV_DBG("embd_normalize is not supported by pooling type %d, ignoring it\n", meta->pooling_type);
        }
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        for (size_t i = 0; i < tokenized_prompts.size(); i++) {
            server_task task = server_task(SERVER_TASK_TYPE_EMBEDDING);

            task.id     = rd.get_new_id();
            task.tokens = std::move(tokenized_prompts[i]);

            // OAI-compat
            task.params.res_type = res_type;
            task.params.embd_normalize = embd_normalize;

            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_embd*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = res_type == TASK_RESPONSE_TYPE_OAI_EMBD
        ? format_embeddings_response_oaicompat(body, meta->model_name, responses, use_base64)
        : json(responses);
    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_rerank_impl(const server_http_req & req) {
    auto res = create_response();
    if (!params.embedding || params.pooling_type != LLAMA_POOLING_TYPE_RANK) {
        res->error(format_error_response("This server does not support reranking. Start it with `--reranking`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const json body = json::parse(req.body);

    // if true, use TEI API format, otherwise use Jina API format
    // Jina: https://jina.ai/reranker/
    // TEI: https://huggingface.github.io/text-embeddings-inference/#/Text%20Embeddings%20Inference/rerank
    bool is_tei_format = body.contains("texts");

    // expand one rerank input item: plain string or {"text": str|[str], "image": url|data-uri|raw-base64|[urls]}
    auto parse_item = [&](const json & item, std::string & out_text, std::vector<raw_buffer> & out_files) {
        if (item.is_string()) {
            out_text = item.get<std::string>();
            return;
        }
        if (!item.is_object()) {
            throw std::invalid_argument("rerank input must be a string or an object of the form {\"text\": ..., \"image\": ...}");
        }
        if (item.contains("video") || item.contains("fps") || item.contains("max_frames")) {
            throw std::invalid_argument("video/fps/max_frames are not supported for rerank input");
        }
        json text = item.value("text", json());
        if (text.is_string()) {
            out_text += text.get<std::string>();
        } else if (text.is_array()) {
            for (const auto & t : text) {
                if (!t.is_string()) {
                    throw std::invalid_argument("\"text\" array elements must be strings");
                }
                out_text += t.get<std::string>();
            }
        } else if (!text.is_null()) {
            throw std::invalid_argument("\"text\" must be a string or an array of strings");
        }
        json image = item.value("image", json());
        auto add_image = [&](const std::string & url) {
            // marker is appended by format_prompt_rerank, one per decoded file
            try {
                handle_media(out_files, url, params.media_path, params.media_allow_private_urls);
            } catch (const std::runtime_error & e) {
                throw std::invalid_argument(e.what());
            }
        };
        if (image.is_string()) {
            add_image(image.get<std::string>());
        } else if (image.is_array()) {
            for (const auto & u : image) {
                if (!u.is_string()) {
                    throw std::invalid_argument("\"image\" array elements must be strings");
                }
                add_image(u.get<std::string>());
            }
        } else if (!image.is_null()) {
            throw std::invalid_argument("\"image\" must be a string or an array of strings");
        }
    };

    // Parse query
    std::string query_str;
    std::vector<raw_buffer> query_files;
    if (body.count("query") == 1) {
        try {
            parse_item(body.at("query"), query_str, query_files);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    } else {
        res->error(format_error_response("\"query\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Resolve Jina/TEI format ambiguity
    json documents_json = json_value(body, "documents",
        json_value(body, "texts", json::array()));
    if (!documents_json.is_array() || documents_json.empty()) {
        res->error(format_error_response("\"documents\" must be a non-empty array of strings or objects", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Parse documents
    std::vector<std::string>          documents(documents_json.size());
    std::vector<std::vector<raw_buffer>> document_files(documents_json.size());
    for (size_t i = 0; i < documents_json.size(); i++) {
        try {
            parse_item(documents_json[i], documents[i], document_files[i]);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int top_n = json_value(body, "top_n", (int)documents.size());
    if (top_n < 0) {
        res->error(format_error_response("\"top_n\" must be >= 0", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        tasks.reserve(documents.size());
        for (size_t i = 0; i < documents.size(); i++) {
            auto tmp = format_prompt_rerank(ctx_server.model_tgt, ctx_server.vocab, ctx_server.mctx, query_str, documents[i], query_files, document_files[i], ctx_server.init_opt);
            server_task task = server_task(SERVER_TASK_TYPE_RERANK);
            task.id     = rd.get_new_id();
            task.tokens = std::move(tmp);
            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_rerank*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = format_response_rerank(
        body,
        meta->model_name,
        responses,
        is_tei_format,
        documents,
        top_n);

    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_tts_impl(const server_http_req & req, json body) {
    auto res = create_response();
    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_tts()) {
        res->error(format_error_response("this server does not support audio generation", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const auto info = mtmd_gen_audio_get_info(ctx_server.mctx);

    std::string prompt = json_value(body, "input", json_value(body, "prompt", std::string()));
    if (prompt.empty()) {
        res->error(format_error_response("\"input\" must be a non-empty string", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const std::string response_format = json_value(body, "response_format", std::string("wav"));
    const bool pcm16 = response_format == "pcm16";

    server_task task(SERVER_TASK_TYPE_TTS);
    server_schema::eval_tts_schema(params, task, body);
    const bool stream = task.params.stream;
    // a model with a "tts" chat template (e.g. LFM3-Audio) speaks the prompt rendered from it
    const std::string lang       = json_value(body, "lang", params.tts_lang);
    // speaker_ref in the request overrides the default voice
    const bool has_speaker_ref   = req.files.count("speaker_ref") > 0 || !json_value(body, "speaker_ref_b64", std::string()).empty();
    const std::string voice      = json_value(body, "voice", has_speaker_ref ? std::string() : params.tts_voice);
    // raw_prompt: the input goes to the model as is (e.g. phonemes), the "tts" chat template is skipped
    const bool raw_prompt        = json_value(body, "raw_prompt", false);
    const auto g2p = [this](const std::string & word) {
        char buf[512];
        return mtmd_gen_audio_g2p(ctx_server.mctx, word.c_str(), buf, sizeof(buf)) > 0 ? std::string(buf) : std::string();
    };
    const std::string tts_prompt = raw_prompt ? std::string() : common_chat_get_tts_prompt(meta->chat_params.tmpls.get(), prompt, lang, voice, g2p);
    // a model with predefined voices only speaks with one of them
    mtmd::bitmap_ptr voice_ref;
    if (!voice.empty() && info.n_voices > 0) {
        voice_ref.reset(mtmd_gen_audio_get_voice(ctx_server.mctx, voice.c_str()));
        if (!voice_ref) {
            res->error(format_error_response("unknown voice \"" + voice + "\", see \"voices\" in GET /props", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }
    task.tts_inp.set_prompt(tts_prompt.empty() ? prompt : tts_prompt);
    task.tts_inp.set_lang(lang);
    task.tts_inp.set_speaker_ref_text(json_value(body, "speaker_ref_text", std::string()));
    task.tts_inp.data.stream    = stream;
    task.tts_inp.data.out_type  = response_format == "pcm" || pcm16
        ? MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM
        : MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    // note: -1 is clamped to 0 by the sampler, it will disable the penalty
    task.params.sampling.penalty_last_n = task.params.n_predict > 0 ? task.params.n_predict : 512;
    task.params.sampling.seed = task.tts_inp.data.seed; // same seed for the codec/vocoder RNG
    if (task.tts_inp.data.top_k > 0) {
        task.params.sampling.top_k = task.tts_inp.data.top_k;
    }
    if (task.tts_inp.data.top_p > 0) {
        task.params.sampling.top_p = task.tts_inp.data.top_p;
    }
    if (task.tts_inp.data.temp >= 0) {
        task.params.sampling.temp = task.tts_inp.data.temp;
    }

    // speaker reference: either an uploaded form file ("speaker_ref") or a base64 JSON field ("speaker_ref_b64")
    const unsigned char * speaker_ref_data = nullptr;
    size_t speaker_ref_len  = 0;
    std::string speaker_ref_b64_decoded;

    auto speaker_ref_file = req.files.find("speaker_ref");
    if (speaker_ref_file != req.files.end()) {
        speaker_ref_data = speaker_ref_file->second.data.data();
        speaker_ref_len  = speaker_ref_file->second.data.size();
    } else {
        std::string speaker_ref_b64 = json_value(body, "speaker_ref_b64", std::string());
        if (!speaker_ref_b64.empty()) {
            try {
                speaker_ref_b64_decoded = base64::decode(speaker_ref_b64);
            } catch (const std::exception &) {
                res->error(format_error_response("\"speaker_ref_b64\" is not valid base64", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            speaker_ref_data = (const unsigned char *) speaker_ref_b64_decoded.data();
            speaker_ref_len  = speaker_ref_b64_decoded.size();
        }
    }

    if (speaker_ref_len > 0) {
        if (voice_ref) {
            res->error(format_error_response("\"voice\" and \"speaker_ref\" cannot be used together", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (!mtmd_support_audio(ctx_server.mctx)) {
            res->error(format_error_response("this model has no voice encoder, \"speaker_ref\" cannot be used", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        auto wrapper = mtmd_helper_bitmap_init_from_buf(ctx_server.mctx, speaker_ref_data, speaker_ref_len, false, ctx_server.init_opt);
        if (!wrapper.bitmap) {
            res->error(format_error_response("failed to decode \"speaker_ref\"", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(wrapper.bitmap));
    } else if (voice_ref) {
        task.tts_inp.set_speaker_ref(std::move(voice_ref));
    } else if (info.n_voices > 0) {
        // without a voice prompt the model produces near silence: the first voice is the default
        const char * first = mtmd_gen_audio_voice_name(ctx_server.mctx, 0);
        SRV_WRN("no voice given, speaking with \"%s\"\n", first);
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(mtmd_gen_audio_get_voice(ctx_server.mctx, first)));
    } else {
        SRV_WRN("%s", "no speaker reference provided, the model may behave randomly\n");
    }

    auto & rd = res->rd;
    task.id = rd.get_new_id();
    rd.post_task(std::move(task));

    // raw LE samples, channels interleaved; audio/L16 would imply 16-bit big-endian (RFC 2586)
    const std::string pcm_type = "audio/pcm;rate=" + std::to_string(info.sample_rate) +
        (info.n_channels > 1 ? ";channels=" + std::to_string(info.n_channels) : "");
    const std::string content_type = pcm16 ? pcm_type + ";encoding=signed-int;bits=16"
        : response_format == "pcm" ? pcm_type + ";encoding=float;bits=32"
        : "audio/wav";

    // the pipeline outputs float32 samples
    auto take_audio = [pcm16](server_task_result_tts * tts_res) {
        const std::string & audio = tts_res->audio;
        return pcm16 ? pcm_f32_to_s16((const float *) audio.data(), audio.size() / sizeof(float)) : std::move(tts_res->audio);
    };

    if (!stream) {
        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
        GGML_ASSERT(tts_res != nullptr);
        res->status       = 200;
        res->content_type = content_type;
        res->data         = take_audio(tts_res);
        return res;
    } else {
        auto first_result = rd.next(req.should_stop);
        if (!first_result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }
        auto * first_tts_res = dynamic_cast<server_task_result_tts *>(first_result.get());
        GGML_ASSERT(first_tts_res != nullptr);

        res->status       = 200;
        res->content_type = content_type;
        res->data          = take_audio(first_tts_res);
        bool is_done       = first_tts_res->final;

        res->set_next([res_this = res.get(), is_done, take_audio](std::string & output) mutable -> bool {
            // flush buffered audio before is_done - the first result can already be final
            if (!res_this->data.empty()) {
                output = std::move(res_this->data);
                res_this->data.clear();
                return true;
            }
            if (is_done) {
                return false;
            }
            if (res_this->should_stop()) {
                return false;
            }

            server_response_reader & rd = res_this->rd;
            if (!rd.has_next()) {
                return false;
            }
            auto result = rd.next([&res_this]() { return res_this->should_stop(); });
            if (!result || result->is_error()) {
                return false;
            }
            auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
            GGML_ASSERT(tts_res != nullptr);
            output  = take_audio(tts_res);
            is_done = tts_res->final;
            return true;
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_count_tokens(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    std::vector<raw_buffer> files;
    json body = json::parse(req.body);
    bool is_oai = false;

    switch (res_type) {
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            {
                is_oai = true;
            } break;
        case TASK_RESPONSE_TYPE_OAI_RESP:
            {
                is_oai = true;
                body = server_chat_convert_responses_to_chatcmpl(body);
            } break;
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            {
                body = server_chat_convert_anthropic_to_oai(body);
            } break;
        default:
            res->error(format_error_response("invalid res_type", ERROR_TYPE_INVALID_REQUEST));
            return res;
    }

    common_chat_session session; // dummy, unused
    json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
    json prompt = body_parsed.at("prompt");
    // SRV_DBG("prompt = %s\n", prompt.dump().c_str());

    // TODO @ngxson : refactor this code block, move this to server-common and reuse it in other places
    size_t n_tokens;
    if (ctx_server.mctx != nullptr) {
        if (!prompt.is_string()) {
            throw std::runtime_error("for mtmd, input prompt must be a string.");
        }
        n_tokens = process_mtmd_prompt(ctx_server.mctx, prompt.get<std::string>(), files, ctx_server.init_opt, true).size();
    } else {
        n_tokens = tokenize_mixed(ctx_server.vocab, prompt, true, true).size();
    }

    json response = {{"input_tokens", static_cast<int64_t>(n_tokens)}};
    if (is_oai) {
        response["object"] = "response.input_tokens";
    }
    res->ok(response);
    return res;
}

void server_routes::update_cached_responses(bool is_sleeping) {
    // caller is task_queue, so ctx_server can be accessed without holding locks
    std::unique_lock<std::mutex> lock(mutex_cache);

    if (is_sleeping) {
        cached_models  = get_res_models(*meta);
        cached_props   = get_res_props(*meta, params, true);
        cached_metrics = ctx_server.get_metrics();

        should_reset_buckets = false;

        SRV_DBG("%s\n", "cached responses updated");

    } else if (should_reset_buckets) {
        // a scrape during sleep already reported these buckets
        ctx_server.reset_metrics_bucket();

        should_reset_buckets = false;
    }
}
