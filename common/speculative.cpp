#include "speculative.h"
#include <cstdio>

#include "common.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"
#include "spec-adapt.h"
#include "wp-spec-timers.h"

#include "../src/llama-ext.h" // staging API: llama_set_embeddings_nextn / llama_get_embeddings_nextn_ith (used by MTP)

#include "../src/llama-dspark-fast.h"
#include "../src/llama-dflash2-fast.h"
#include "../src/llama-graph.h"
#include "../src/llama-model.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <thread>
#include <random>
#include <cinttypes>
#include <cstdlib>

#define SPC_DBG(fmt, ...) LOG_DBG("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_TRC(fmt, ...) LOG_TRC("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_INF(fmt, ...) LOG_INF("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_WRN(fmt, ...) LOG_WRN("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_ERR(fmt, ...) LOG_ERR("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

// MAD-LAB / WP_DSPARK_DEBUG: env-gated DSpark draft instrumentation.
//
// Read once. Off by default and costs one predictable branch per draft call when off.
// Everything behind this gate is read-only: no cache mutation, no sampler state change,
// no effect on which tokens are drafted. A run with the gate on must produce byte-identical
// draft/accept counts to a run with it off -- if it does not, the instrumentation itself is
// perturbing the path and nothing measured under it can be trusted.
// DSPARK_TRACE=1: one line per draft/accept step (anchor, f_rnn source, drafted, accepted)
static bool dspark_trace_on() {
    static const bool s_on = [](){
        const char * e = std::getenv("DSPARK_TRACE");
        return e && e[0] == '1';
    }();
    return s_on;
}

// DSPARK_STEP_TIMING=1: drafter (ctx_dft) decode calls and their host wall time, summed between
// two common_speculative_draft() calls and printed there. Atomics: stream A and B may both run.
static std::atomic<uint64_t> g_dspark_drafter_calls{0};
static std::atomic<uint64_t> g_dspark_drafter_us{0};

static bool dspark_step_timing_on() {
    static const bool s_on = [](){
        const char * e = std::getenv("DSPARK_STEP_TIMING");
        return e && e[0] == '1';
    }();
    return s_on;
}

// DSPARK_GPU_ARGMAX=1: the Inkling rnn_hidden drafter graph returns per-row argmax ids (llama_get_argmax_ith)
// instead of the [n_vocab, n_block] logits. Mirrors the same env read in src/models/dflash.cpp.
static bool dspark_gpu_argmax_env() {
    static const bool s_on = [](){
        const char * e = std::getenv("DSPARK_GPU_ARGMAX");
        return e != nullptr && std::atoi(e) == 1;
    }();
    return s_on;
}

// DSPARK_PROXY_CONF=<p>: the DSpark Markov head has no confidence head, so its own softmax probability of each drafted
// token stands in for one. The draft is cut at the first position below p, never below DSPARK_PROXY_CONF_MIN tokens
// (default 1). Unset or <= 0: off. Needs the ids path (DSPARK_GPU_ARGMAX=1); see the graph in src/models/dflash.cpp.
static float dspark_proxy_conf_thr_env() {
    const char * e = std::getenv("DSPARK_PROXY_CONF");
    return e != nullptr ? (float) std::atof(e) : 0.0f;
}

static int32_t dspark_proxy_conf_min_env() {
    const char * e = std::getenv("DSPARK_PROXY_CONF_MIN");
    return e != nullptr ? std::max(0, std::atoi(e)) : 1;
}

static int32_t dspark_drafter_decode(llama_context * ctx, const llama_batch & batch) {
    const int64_t t0 = ggml_time_us();
    const int32_t rc = llama_decode(ctx, batch);
    g_dspark_drafter_us.fetch_add((uint64_t) (ggml_time_us() - t0), std::memory_order_relaxed);
    g_dspark_drafter_calls.fetch_add(1, std::memory_order_relaxed);
    return rc;
}

// DSPARK_DEV_PATH=1 (item 1): the injection rows are not gathered on the host. Each batch entry i is row rows[i] of the
// target's layer input device buffer (ctx_other), read by the injection graph (build_inp_target_features). The entry's
// seq, pos and output flag are those of the host-side batch `b`, which is kept as the bookkeeping for the f_rnn readback.
// IKF_CHAIN_BENCH_DFT: attaches the context pair and mirrors the f_rnn ring slots for the chained drafter (bench only)
static bool dspark_chain_bench_env() {
    static const bool s_chain = [](){
        const char * e = std::getenv("IKF_CHAIN");
        return e != nullptr && std::atoi(e) == 1;
    }();
    const char * e = std::getenv("IKF_CHAIN_BENCH_DFT");
    return s_chain || (e != nullptr && std::atoi(e) != 0);
}

static bool dspark_dev_path_env() {
    static const bool s_on = [](){
        const char * e = std::getenv("DSPARK_DEV_PATH");
        return e != nullptr && std::atoi(e) == 1;
    }();
    return s_on;
}

static int32_t dspark_drafter_decode_dev(llama_context * ctx, common_batch & cb, const llama_batch & b,
                                         const std::vector<int32_t> & rows) {
    const int64_t t0 = ggml_time_us();
    cb.clear();
    for (int32_t i = 0; i < b.n_tokens; ++i) {
        const int32_t idx = cb.add_embd_row(rows[i], &b.pos[i], b.seq_id[i][0], b.logits[i] != 0);
        GGML_ASSERT(idx == i);
    }
    const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, cb.get());
    g_dspark_drafter_us.fetch_add((uint64_t) (ggml_time_us() - t0), std::memory_order_relaxed);
    g_dspark_drafter_calls.fetch_add(1, std::memory_order_relaxed);
    return rc;
}

static bool wp_dspark_debug() {
    static const bool s_on = [](){
        const char * e = std::getenv("WP_DSPARK_DEBUG");
        return e && e[0] == '1';
    }();
    return s_on;
}

// MAD-LAB: fill `out` with n iid Gumbel(0,1) samples, g = -log(-log(u)), counter-based (splitmix64 of
// seed and index) so the stream is a pure function of `seed`, independent of the thread count.
static void wp_fill_gumbel(float * out, size_t n, uint64_t seed) {
    const auto fill = [out, seed](size_t beg, size_t end) {
        for (size_t i = beg; i < end; ++i) {
            uint64_t z = seed + 0x9E3779B97F4A7C15ull * (uint64_t) (i + 1);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            z =  z ^ (z >> 31);
            // u in (0, 1): 24 random bits offset by half a step. -log(u) is taken in double
            // (a float u would round up to exactly 1.0 for the top bit patterns -> g = +inf).
            const double u = ((double) (z >> 40) + 0.5) * (1.0 / 16777216.0);
            out[i] = -std::log((float) -std::log(u));
        }
    };

    const size_t n_thr = n >= (1u << 16) ? std::min<size_t>(8, std::max(1u, std::thread::hardware_concurrency())) : 1;
    if (n_thr <= 1) {
        fill(0, n);
        return;
    }
    std::vector<std::thread> thr;
    const size_t chunk = (n + n_thr - 1) / n_thr;
    for (size_t t = 1; t < n_thr; ++t) {
        thr.emplace_back(fill, std::min(n, t*chunk), std::min(n, (t + 1)*chunk));
    }
    fill(0, std::min(n, chunk));
    for (auto & th : thr) {
        th.join();
    }
}

// WP_DSPARK_CONF_LOG=<path>: calibration log for the DSpark confidence head. One line per
// drafted position per verify step, appended when the target verdict arrives (accept()):
//   step seq pos conf prefix accepted
// conf is the raw head output c_i, prefix is prod_{j<=i} c_j, accepted is 1/0. Read once;
// unset = nullptr, so the off path is one predictable branch and no state is kept.
// Read-only: it never changes what is drafted. Works in every conf mode.
static FILE * wp_dspark_conf_log() {
    static FILE * s_f = [](){
        const char * e = std::getenv("WP_DSPARK_CONF_LOG");
        return (e && e[0]) ? std::fopen(e, "a") : nullptr;
    }();
    return s_f;
}

// WP_SPEC_PREFILL_STATS=1: see common_speculative_wp_prefill_call_stats in
// speculative.h. Read once; when unset, process() takes none of the
// std::chrono timestamps below the gate -- same zero-cost-when-off shape as
// wp_dspark_debug()/wp_spec_hash_trace() above.
static bool wp_spec_prefill_stats_enabled() {
    static const bool s_on = [](){
        const char * e = std::getenv("WP_SPEC_PREFILL_STATS");
        return e && e[0] == '1';
    }();
    return s_on;
}

// WP_SPEC_SKIP_CATCHUP=1: diagnostic-only. Skips ALL draft-mtp draft-context
// work during prompt processing -- the deferred one-chunk-behind prompt
// catch-up (resolve_pending()/flush_pending()/common_speculative_flush_prefill())
// and the per-chunk draft llama_decode() of prompt tokens -- to isolate the
// draft's prompt-time GPU cost. Target prefill, nextn embedding staging,
// checkpoint creation, and decode-time drafting are untouched. Decode-time
// acceptance is expected to collapse when this is on; it is a measurement
// arm, not a production mode. Read once; default off, so the production path
// is byte-identical when unset.
static bool wp_spec_skip_catchup() {
    static const bool s_on = [](){
        const char * e = std::getenv("WP_SPEC_SKIP_CATCHUP");
        const bool on = e && e[0] == '1';
        if (on) {
            SPC_INF("%s", "wp spec: WP_SPEC_SKIP_CATCHUP=1 -- draft prompt catch-up disabled (diagnostic)\n");
        }
        return on;
    }();
    return s_on;
}

static bool wp_spec_hash_trace() {
    static const bool s_on = [](){
        const char * e = std::getenv("WP_SPEC_HASH_TRACE");
        return e && e[0] == '1';
    }();
    return s_on;
}

static uint64_t wp_spec_fnv1a(const void * data, size_t size) {
    const auto * bytes = static_cast<const uint8_t *>(data);
    uint64_t hash = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < size; ++i) {
        hash ^= bytes[i];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

static void wp_spec_fnv1a_update(uint64_t & hash, const void * data, size_t size) {
    const auto * bytes = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < size; ++i) {
        hash ^= bytes[i];
        hash *= UINT64_C(1099511628211);
    }
}

// WP_DSPARK_Q_PRECOMPUTE=1: opt-in worker-thread precompute of the stochastic-accept q normaliser stats.
static bool wp_dspark_q_precompute() {
    static const bool s_on = [](){
        const char * e = std::getenv("WP_DSPARK_Q_PRECOMPUTE");
        return e && *e && std::strcmp(e, "0") != 0;
    }();
    return s_on;
}

// WP_DSPARK_HASH_TRACE=1: read-only FNV-1a trace ("DSPH " lines on stderr) used to align two
// greedy runs by order via a monotonically increasing per-process counter. Read once; unset
// = no hashing, no extra syncs beyond what the traced code already does.
static bool wp_dsph_on() {
    static const bool s_on = [](){
        const char * e = std::getenv("WP_DSPARK_HASH_TRACE");
        return e && e[0] == '1';
    }();
    return s_on;
}

static uint64_t wp_dsph_next() {
    static uint64_t s_n = 0;
    return s_n++;
}

static uint64_t wp_dsph_hash(const void * data, size_t size) {
    const auto * bytes = static_cast<const uint8_t *>(data);
    uint64_t hash = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < size; ++i) {
        hash ^= bytes[i];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

static int32_t wp_dsph_zero_rows(const float * rows, int64_t n_rows, int64_t n_cols) {
    int32_t n_zero = 0;
    for (int64_t r = 0; r < n_rows; ++r) {
        bool z = true;
        for (int64_t c = 0; c < n_cols && z; ++c) {
            z = rows[r * n_cols + c] == 0.0f;
        }
        n_zero += z ? 1 : 0;
    }
    return n_zero;
}

// MAD-LAB / verify-width padding is a separate, opt-in knob from
// WP_DS4_CONST_SHAPE (2026-08-24 split, mirrors tools/server/server-context.cpp
// server_spec_const_width()). WP_DS4_CONST_SHAPE=1 alone no longer defaults
// this to 7 -- padding the drafter's block to a constant width is real added
// compute on the hot verify path, not free dispatch overhead (measured: DS4
// decode cost is ~linear in tokens verified). WP_SPEC_CONST_WIDTH must be set
// explicitly to enable it; deprecated in favor of running const-shape unpadded.
static int32_t wp_ds4_const_shape_width() {
    static const int32_t width = [] {
        const char * value = std::getenv("WP_SPEC_CONST_WIDTH");
        return value != nullptr ? std::atoi(value) : 0;
    }();
    return width;
}

// MAD-LAB / WP_DSPARK_ANCHOR_ABLATE: anchor-sensitivity probe.
//
// Set to a token id to REPLACE the anchor (dp.id_last) in the DSpark noise block with that
// fixed id, every step, while leaving the injected context KV and everything else alone.
//
// This is the controlled experiment the fantasy-shift observation demands. The anchor is the
// ONLY channel through which the target's correction reaches the drafter: the correction sits
// at position n_past and its target features are not injected until the NEXT process() call,
// so at draft time it exists solely as the anchor slot's token embedding. Therefore:
//   corrupt the anchor and acceptance barely moves -> the anchor is provably being ignored,
//     and the defect is somewhere on the anchor's path into the graph
//   corrupt the anchor and acceptance collapses    -> the anchor is working, the drafter is
//     simply self-consistent, and the fantasy-shift has an innocent explanation
// 0 / unset = off.
static llama_token wp_dspark_anchor_ablate() {
    static const llama_token s_tok = [](){
        const char * e = std::getenv("WP_DSPARK_ANCHOR_ABLATE");
        return e ? (llama_token) std::atoi(e) : 0;
    }();
    return s_tok;
}

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

// Rebuild seq_id's draft sampler at the target's temperature: rejection weighs q against p, so
// both have to sample alike. Only temp and seed carry over; the draft keeps its own top_k.
static void spec_retune(
        std::vector<common_sampler_ptr> & smpls,
        std::vector<common_params_sampling> & cfg,
        const llama_model * model,
        llama_seq_id seq_id,
        float temp,
        uint32_t seed) {
    if (cfg.size() != smpls.size()) {
        const size_t n_old = cfg.size();
        cfg.resize(smpls.size());

        // the initial sampler has no temperature, so no request may match the cache and skip a rebuild
        for (size_t i = n_old; i < cfg.size(); ++i) {
            cfg[i].temp = NAN;
        }
    }

    auto & cur = cfg[seq_id];

    if (cur.temp == temp && cur.seed == seed) {
        return;
    }

    cur.temp = temp;
    cur.seed = seed;

    common_params_sampling sparams;
    sparams.no_perf  = false;
    sparams.top_k    = 10;
    sparams.temp     = cur.temp;
    // must be explicit, the default reseeds at random; mixed so it differs from the target's
    sparams.seed     = cur.seed == LLAMA_DEFAULT_SEED ? cur.seed : cur.seed ^ 0x85ebca6bu;
    sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };

    smpls[seq_id].reset(common_sampler_init(model, sparams));
}

const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",          COMMON_SPECULATIVE_TYPE_NONE},
    {"draft-simple",  COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-eagle3",  COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-mtp",     COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-dflash",  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-dspark",  COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
    {"draft-dflash2",  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2},   // MAD-LAB: routed to the monolithic dflash impl
    {"draft-lilicorr", COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR},  // MAD-LAB: routed to the monolithic dflash impl
    {"ngram-simple",  COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-map-k",   COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k4v", COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-mod",     COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-cache",   COMMON_SPECULATIVE_TYPE_NGRAM_CACHE}
};

static std::string common_speculative_get_devices_str(const std::vector<ggml_backend_dev_t> & devices) {
    std::string result;
    for (size_t i = 0; i < devices.size(); i++) {
        if (devices[i] == nullptr) {
            continue;
        }
        if (!result.empty()) result += ", ";
        result += ggml_backend_dev_name(devices[i]);
    }
    return result.empty() ? "default" : result;
}

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const auto vocab_type_tgt = llama_vocab_type(vocab_tgt);
    SPC_DBG("vocab_type tgt: %d\n", vocab_type_tgt);

    const auto vocab_type_dft = llama_vocab_type(vocab_dft);
    SPC_DBG("vocab_type dft: %d\n", vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        SPC_WRN("draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        SPC_WRN("draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        SPC_WRN("draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            SPC_DBG("draft model vocab must closely match target model to use speculation but "
                    "target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                SPC_DBG("draft model vocab must match target model to use speculation but "
                        "token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

static bool common_speculative_capture_enabled() {
    static const bool enabled = [] {
        const char * path = std::getenv("WP_DRAFT_CAPTURE");
        return path != nullptr && path[0] != '\0';
    }();
    return enabled;
}

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;
    int32_t n_max; // maximum draft length after implementation-specific limits

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    std::vector<size_t> n_acc_tokens_per_pos; // number of tokens accepted per draft position.
    std::vector<double> n_draft_conf_sum;
    std::vector<size_t> n_draft_conf_count;
    std::vector<size_t> n_draft_len_hist;

    // MAD-LAB / multi-sequence-safe: count of ragged (non-block-aligned) ubatches the
    // DSpark Markov head skipped, forcing that call's confidence to an explicit 0 instead
    // of serving it stale. Only common_speculative_impl_draft_dflash ever increments this
    // (via llama_dspark_markov_ragged_skipped_fetch_reset(), src/models/dflash.cpp); every
    // other implementation leaves it at 0. Should stay 0 for a correctly configured
    // DSpark draft context -- see the hard n_ubatch check in that constructor. Printed
    // unconditionally in common_speculative_print_stats() so a nonzero value is visible
    // in the normal stats line, not just in a log grep.
    size_t n_markov_ragged_skipped = 0;

    // WP_STEP_STATS: number of llama_decode(ctx_dft) calls issued by the
    // MOST RECENT draft(dparams) call. Only common_speculative_impl_draft_mtp
    // sets this (its draft() while(n_drafting>0) loop, one llama_decode per
    // iteration); every other implementation leaves it at 0. Read back via
    // common_speculative_last_n_draft_decodes() so a caller (server-context.cpp)
    // can normalise a decode step's ms by how many draft calls it cost.
    size_t n_decode_calls_last = 0;

    // WP_SPEC_PREFILL_STATS: wall-clock breakdown of the MOST RECENT
    // process() call's draft-mtp hidden-state handoff, in nanoseconds. Only
    // common_speculative_impl_draft_mtp::process() sets these (guarded by
    // wp_spec_prefill_stats_enabled(), zero-cost when unset -- the timers
    // are not taken at all in that case, these fields just stay 0); every
    // other implementation leaves them at 0. Read back via
    // common_speculative_wp_prefill_last_call_stats() so a caller
    // (server-context.cpp) can fold them into a per-prompt accumulator.
    // See common_speculative_wp_prefill_call_stats in speculative.h for
    // what each field measures.
    uint64_t wp_pp_a_sync_ns   = 0;
    uint64_t wp_pp_b_copy_ns   = 0;
    uint64_t wp_pp_c_decode_ns = 0;
    uint32_t wp_pp_c_n_chunks  = 0;
    uint64_t wp_pp_c_n_tokens  = 0;

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    common_speculative_impl(common_speculative_type type, uint32_t n_seq, int32_t n_max) : type(type), n_seq(n_seq), n_max(n_max) {}

    virtual ~common_speculative_impl() = default;

    virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;

    virtual void reset(llama_seq_id /*seq_id*/) {}

    virtual bool process(const llama_batch & batch) = 0;

    // MAD-LAB: prefill-sync pipelining (see draft-sync-cost-0912.txt). Some
    // implementations (currently draft-mtp's single-head path) defer part of
    // a process() call's work by one call so its target-side sync overlaps
    // the NEXT target decode() instead of blocking it from being issued.
    // Must be called once after the LAST process() call for a prompt and
    // before the first draft() call for it, to resolve whatever is still
    // pending. No-op (true) for every implementation that doesn't defer.
    virtual bool flush_pending() { return true; }

    // Prompt tokens the draft cache retains per sequence (sliding-window drafts), or 0
    // when it needs the whole prompt. A prompt batch followed by at least this many more
    // prompt tokens contributes nothing the draft will keep.
    virtual int32_t prompt_tail() const { return 0; }

    // Whether the draft state must be reset before every prompt chunk, including a plain
    // continuation that removed nothing from the cache. Impls whose reset only drops state
    // the trim made stale override this with false.
    virtual bool reset_on_continuation() const { return true; }

    virtual void draft(common_speculative_draft_params_vec & dparams) = 0;

    virtual void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) = 0;

    // (optional) serialize/restore per-seq internal state (e.g. eagle3's deferred boundary).
    virtual bool get_state(llama_seq_id /*seq_id*/, std::vector<uint8_t> & /*data*/) const { return false; }
    virtual void set_state(llama_seq_id /*seq_id*/, const std::vector<uint8_t> & /*data*/) {}

    // true if this implementation requires the target context to extract pre-norm embeddings
    virtual bool need_embd_nextn() const { return false; }

    // (optional) after a chain session committed seq_id to length P: re-point the f_rnn row state at P - 1
    virtual bool chain_adopt(llama_seq_id /*seq_id*/, llama_pos /*P*/) { return false; }

    virtual bool get_draft_capture(
            llama_seq_id /*seq_id*/, const float *& /*embeddings*/, int32_t & /*n_embd*/) const {
        return false;
    }
};

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    llama_batch batch;

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        if (!ctx_dft) {
            throw std::runtime_error("draft-simple requires a draft context");
        }

        SPC_TRC("%s", "adding speculative implementation 'draft-simple'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f\n", this->params.n_max, this->params.n_min, this->params.p_min);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = llama_batch_init(llama_n_batch(ctx_dft), 0, 1);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers.assign(1, COMMON_SAMPLER_TYPE_TOP_K);

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        SPC_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            SPC_ERR("%s", "the target and draft vocabs are not compatible\n");

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            SPC_ERR("n_seq mismatch: %d != %d\n", n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }
    }

    ~common_speculative_impl_draft_simple() override {
        llama_batch_free(batch);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
    }

    bool process(const llama_batch & batch) override {
        auto * ctx_dft = params.ctx_dft;

        llama_batch batch_dft = batch;
        batch_dft.logits = nullptr;

        const int ret = llama_decode(ctx_dft, batch_dft);

        if (ret != 0) {
            SPC_ERR("failed to decode draft batch, ret = %d\n", ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        common_batch_clear(batch);

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            common_batch_add(batch, dp.id_last, dp.pos0, { seq_id }, true);
        }

        int ret = llama_decode(ctx_dft, batch);
        if (ret != 0) {
            SPC_ERR("llama_decode returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            common_batch_clear(batch);

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                common_batch_add(batch, id, dp.pos0 + i + 1, { seq_id }, true);
            }

            if (batch.n_tokens == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_decode(ctx_dft, batch);
            if (ret != 0) {
                SPC_ERR("llama_decode[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (auto & dp : dparams) {
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};


// EAGLE3 speculative decoding state
//
// Input of draft decoder: (This is different compared to MTP)
//   At "pos P", the decoder takes input pair (t_{P+1}, g_P), with RoPE at P.
//     - t_{P+1} = token at sequence pos P+1 (the *next* token after P)
//     - g_P     = encoder output = projection of target's extracted hidden states at P
//
// Deferred boundary (MTP doesn't have this issue):
//   Within a single process() call with n_tokens, we can only write decoder KV for
//   training pos 0..n_tokens-2. The last training pos (n_tokens-1) needs t_{n_tokens}
//   which lies *outside* this batch — it is the token target will sample next or the first token from next ubatch.
//   So the last training pos of each process() call is *deferred* to whichever next call has
//   the missing token in hand:
//     - multi-ubatch prefill: the next process()'s first token completes the pair
//                              (handled by the per-seq "cross-ubatch bridge")
//     - single-ubatch prefill / after verify: draft()'s seed step uses "dp.id_last"
//                              (target's freshest sample) to complete the pair
//
// Per-seq carry-over state:
//   pending_g_last    [n_embd_dec]  ┐  the deferred boundary's (g, pos). Set by
//   pending_pos_last  llama_pos     ┘  process() at end of ubatch (= last row);
//                                       rebased by accept() to first-non-accepted pos.
//   verify_g          [N × n_embd_dec] snapshot of process()'s encoder output;
//   verify_pos_first  llama_pos         consumed by accept() to recover the right
//   verify_g_rows     int32_t           pending_g_last row for any n_accepted value.
//
// Performance is overall good but there is waste in verify cycle:
//   process() runs encoder + decoder on the *full* verify batch including rows for
//   rejected drafts. The KV at those positions is then dropped.
//
// TODO: Not sure if we need optimization for this waste?
// If so we may need hybrid stash:
//      in verify mode, have process() only stash features and let draft() seed run
//      encoder+decoder on n_accepted+1 rows).
struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    common_params_speculative_draft params;
    llama_batch batch;

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;       // draft hidden size
    int32_t n_embd_enc = 0;       // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;       // target model hidden size
    int32_t n_layer_tgt = 0;      // target model layer count

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // [per-seq] deferred boundary state
    std::vector<std::vector<float>> pending_g_last;
    std::vector<llama_pos>          pending_pos_last;

    // [per-seq] snapshot of the most recent process()'s encoder output
    std::vector<std::vector<float>> verify_g;         // [n_seq][n_rows * n_embd_dec]
    std::vector<llama_pos>          verify_pos_first; // [n_seq] — pos of verify_g[seq][0]
    std::vector<int32_t>            verify_g_rows;    // [n_seq] — number of rows

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;

    std::vector<float> g_embd_buf;

    common_speculative_impl_draft_eagle3(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        SPC_TRC("%s", "adding speculative implementation 'draft-eagle3'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f, backend_sampling=%d\n", params.draft.n_max, params.draft.n_min, params.draft.p_min, (int) params.draft.backend_sampling);

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "EAGLE3 requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n != 3) {
            throw std::runtime_error("draft model is not eagle3 (expected 3 extract layers, got " +
                                     std::to_string(target_layer_ids_n) + ")");
        }

        n_embd_tgt = llama_model_n_embd(model_tgt);
        n_embd_dec = llama_model_n_embd(model_dft);
        n_embd_enc = (int32_t) target_layer_ids_n * n_embd_tgt;
        n_layer_tgt = llama_model_n_layer(model_tgt);

        const int32_t n_b = (int32_t) llama_n_batch(ctx_dft);
        batch = llama_batch_init(/*n_tokens=*/ n_b, /*embd=*/ n_embd_dec, /*n_seq_max=*/ 1);
        // llama_batch_init allocates only one of token/embd; eagle3 decoder needs both.
        // TODO: fix, how to call without malloc
        batch.token = (llama_token *) malloc(sizeof(llama_token) * n_b);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' hidden states
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            if (target_layer_ids[k] < n_layer_tgt) {
                llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
            } else if (target_layer_ids[k] == n_layer_tgt) {
                llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
            } else {
                GGML_ABORT("EAGLE3: target layer id %d exceeds target n_layer %d", target_layer_ids[k], n_layer_tgt);
            }
        }

        // turn on extraction of the draft model's pre-norm hidden state
        // (used both for the encoder output g_embd and the decoder pre-norm output).
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        pending_g_last.assign(n_seq, std::vector<float>(n_embd_dec, 0.0f));
        pending_pos_last.assign(n_seq, -1);

        verify_g.assign(n_seq, std::vector<float>());
        verify_pos_first.assign(n_seq, -1);
        verify_g_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_eagle3() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();

        if (batch.token != nullptr) {
            free(batch.token);
            batch.token = nullptr;
        }
        llama_batch_free(batch);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        // expected state after prefill: ctx_dft has pos 0..N-2 (last position is deferred to
        // draft()'s seed step). Warn only if more than one position is missing.
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 2) {
            SPC_WRN("ctx_dft pos_max=%d < N-2=%d — process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 2);
        }
    }

    bool process(const llama_batch & batch_in) override {
        if (batch_in.n_tokens <= 0) {
            return true;
        }

        if (batch_in.token == nullptr || batch_in.embd != nullptr) {
            return true;
        }

        const int32_t n_tokens = batch_in.n_tokens;

        // i_batch_beg[seq] / i_batch_end[seq]: inclusive batch indices of this seq's
        // first/last token in batch_in. Assumes per-seq tokens are contiguous within
        // the ubatch (server's default ordering).
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int k = 0; k < n_tokens; ++k) {
            GGML_ASSERT(batch_in.n_seq_id[k] == 1);
            const llama_seq_id seq_id = batch_in.seq_id[k][0];
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // Interleave each extract_layer's hidden state into a contiguous buffer of
        // shape [n_tokens, target_layer_ids_n * n_embd_tgt]. Then run EAGLE3 encoder
        // to get one g_embd row per token.
        features_buf.resize((size_t) n_tokens * n_embd_enc, 0.0f);

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = target_layer_ids[k] < n_layer_tgt
                ? llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k])
                : llama_get_embeddings_nextn(ctx_tgt);
            if (!layer) {
                GGML_ABORT("EAGLE3: target layer %d input not extracted.", target_layer_ids[k]);
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                float * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                const float * src = layer + (size_t) i * n_embd_tgt;
                std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
            }
        }

        g_embd_buf.resize((size_t) n_tokens * n_embd_dec);

        // llama_encode() requires the full encoder batch to fit in n_ubatch.
        // Allow batch > ubatch: eagle3's per-token encoder can be chunked safely.
        const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t i = 0; i < n_tokens; i += n_ubatch_dft) {
            const int32_t n_chunk = std::min(n_ubatch_dft, n_tokens - i);

            llama_batch enc_batch = {
                /*.n_tokens =*/ n_chunk,
                /*.token    =*/ nullptr,
                /*.embd     =*/ features_buf.data() + (size_t) i * n_embd_enc,
                /*.pos      =*/ nullptr,
                /*.n_seq_id =*/ nullptr,
                /*.seq_id   =*/ nullptr,
                /*.logits   =*/ nullptr,
            };
            const int32_t rc = llama_encode(ctx_dft, enc_batch);
            if (rc != 0) {
                SPC_ERR("llama_encode(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        rc, (int) n_chunk, (int) i);
                return false;
            }

            // g_embd has shape [n_chunk, n_embd_dec] in ctx_dft's pre-norm embeddings buffer.
            const float * g_embd_chunk = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(g_embd_chunk && "EAGLE3 encoder produced no output.");
            std::memcpy(g_embd_buf.data() + (size_t) i * n_embd_dec,
                        g_embd_chunk,
                        (size_t) n_chunk * n_embd_dec * sizeof(float));
        }

        const float * g_embd = g_embd_buf.data();

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // EAGLE3 decoder input convention: at memory pos P the input pair is
        // (token[P+1], g_embd[P]). This shifts the token index "left by one" relative to g_embd.
        //
        // Per seq, in order:
        //   (a) cross-ubatch bridge — when applicable, write the previously-deferred
        //       pos using this ubatch's first token + pending_g_last.
        //   (b) main write loop — for k in [beg, end-1], write (token[k+1], g_embd[k])
        //       at pos[k]. The last training pos (k=end) is left unwritten = new
        //       deferred boundary, completed by the next process() or draft() call.
        //   (c) refresh deferred state — stash this ubatch's full g_embd into verify_g,
        //       update pending_g_last / pending_pos_last to the last row.
        common_batch_clear(batch);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            const int32_t end = i_batch_end[seq_id];
            if (beg < 0 || end < 0) {
                continue;
            }

            // cross-ubatch bridge — complete the prior ubatch's deferred boundary.
            // Fires iff all three preconditions hold:
            //   1) pending_pos_last >= 0
            //   2) pending_pos_last + 1 == pos[beg]
            //   3) pending_pos_last > dft_pos_max // TODO: is this check needed?
            const llama_pos pending_pos = pending_pos_last[seq_id];
            if (pending_pos >= 0 && pending_pos + 1 == batch_in.pos[beg]) {
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (pending_pos > dft_pos_max) {
                    common_batch_add(batch, batch_in.token[beg], pending_pos, { seq_id }, /*logits=*/ false);
                    std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd_dec,
                                pending_g_last[seq_id].data(), row_bytes);
                }
            }

            for (int32_t k = beg; k < end; ++k) {
                common_batch_add(batch, batch_in.token[k + 1], batch_in.pos[k], { seq_id }, /*logits=*/ false);
                std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd_dec,
                            g_embd + (size_t) k * n_embd_dec, row_bytes);
            }

            // refresh deferred state
            const int32_t n_rows = end - beg + 1;
            verify_pos_first[seq_id] = batch_in.pos[beg];
            pending_pos_last[seq_id] = batch_in.pos[end];
            verify_g_rows[seq_id]    = n_rows;
            verify_g[seq_id].resize((size_t) n_rows * n_embd_dec, 0.0f);
            std::memcpy(verify_g[seq_id].data(),       g_embd + (size_t) beg * n_embd_dec, row_bytes * n_rows);
            std::memcpy(pending_g_last[seq_id].data(), g_embd + (size_t) end * n_embd_dec, row_bytes);
        }

        if (batch.n_tokens > 0) {
            const int32_t rc = llama_decode(ctx_dft, batch);
            if (rc != 0) {
                SPC_ERR("llama_decode(ctx_dft) failed rc=%d (n_tokens=%d, ubatch_pos[0]=%d)\n",
                        rc, (int) batch.n_tokens, (int) batch_in.pos[0]);
                return false;
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        common_batch_clear(batch);

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // Complete the deferred boundary pair (dp.id_last, pending_g_last) at memory
        // pos pending_pos_last. dp.id_last is target's freshest sample (= corrected
        // token after verify, or first generated token after prefill), matching the
        // EAGLE3 input convention (token[P+1], g_embd[P]) at pos P.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (pending_pos_last[seq_id] < 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pending_pos_last[seq_id], -1);

            common_batch_add(batch, dp.id_last, pending_pos_last[seq_id], { seq_id }, true);
            std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd_dec,
                        pending_g_last[seq_id].data(),
                        row_bytes);
        }

        if (batch.n_tokens == 0) {
            return;
        }

        int ret = llama_decode(ctx_dft, batch);
        if (ret != 0) {
            SPC_ERR("llama_decode returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            common_batch_clear(batch);

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                // pre-norm hidden state of this position becomes g_embd for the next step
                const float * prenorm = llama_get_embeddings_nextn_ith(ctx_dft, i_batch);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                // (configurable via --spec-draft-p-min, set to 0.0 to disable early-stop)
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                common_batch_add(batch, id, pending_pos_last[seq_id] + (i + 1), { seq_id }, true);
                std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd_dec, prenorm, row_bytes);
            }

            if (batch.n_tokens == 0) {
                break;
            }

            ret = llama_decode(ctx_dft, batch);
            if (ret != 0) {
                SPC_ERR("llama_decode[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_g_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_g = std::min<int32_t>(n_accepted, n_rows - 1);
        pending_pos_last[seq_id] = verify_pos_first[seq_id] + i_g;
        std::memcpy(pending_g_last[seq_id].data(),
                    verify_g[seq_id].data() + (size_t) i_g * n_embd_dec,
                    (size_t) n_embd_dec * sizeof(float));
    }

    // we only need to stash the deferred boundary's g_embd row for recurrent/hybrid targets:
    // their single-position checkpoints drop it on restore
    bool need_boundary_stash() const {
        const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
        return llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (!need_boundary_stash()) {
            return false;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || pending_pos_last[seq_id] < 0) {
            return false;
        }

        const llama_pos          pos = pending_pos_last[seq_id];
        const std::vector<float> & g = pending_g_last[seq_id];

        data.resize(sizeof(llama_pos) + g.size() * sizeof(float));
        std::memcpy(data.data(),                     &pos,     sizeof(llama_pos));
        std::memcpy(data.data() + sizeof(llama_pos), g.data(), g.size() * sizeof(float));
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!need_boundary_stash()) {
            return;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (data.size() != sizeof(llama_pos) + (size_t) n_embd_dec * sizeof(float)) {
            return;
        }

        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));

        pending_pos_last[seq_id] = pos;
        pending_g_last[seq_id].resize(n_embd_dec);
        std::memcpy(pending_g_last[seq_id].data(), data.data() + sizeof(llama_pos), (size_t) n_embd_dec * sizeof(float));
    }
};

// DFlash: block-diffusion drafting with a draft-side KV cache injection
// DFlash2 drafts per block: the engine's whole-step output width (block rows 1..7)
constexpr int32_t NMASK_DFLASH2 = 7;

// DFLASH2_FAST_COMPACT_CHECK: compacted (c_*, block b = slot c_seq[b]) vs full (f_*, slot s at s * NMASK) drafts
static void dflash2_compact_check_log(int32_t n_c, const int32_t * c_seq, const int32_t * c_drafts, const float * c_prob,
                                      const int32_t * f_drafts, const float * f_prob) {
    int32_t n_diff = 0, first_b = -1, first_i = -1;
    float   max_dp = 0.0f;
    for (int32_t b = 0; b < n_c; ++b) {
        for (int32_t i = 0; i < NMASK_DFLASH2; ++i) {
            const size_t c = (size_t) b * NMASK_DFLASH2 + i;
            const size_t f = (size_t) c_seq[b] * NMASK_DFLASH2 + i;
            if (c_drafts[c] != f_drafts[f]) {
                if (n_diff == 0) {
                    first_b = b;
                    first_i = i;
                }
                ++n_diff;
            }
            max_dp = std::max(max_dp, std::fabs(c_prob[c] - f_prob[f]));
        }
    }
    if (first_b < 0) {
        LOG_INF("DFLASH2_FAST_COMPACT_CHECK: slots %d, diff ids 0, first none, max abs prob diff %.9g\n",
                (int) n_c, (double) max_dp);
        return;
    }
    const size_t c = (size_t) first_b * NMASK_DFLASH2 + first_i;
    const size_t f = (size_t) c_seq[first_b] * NMASK_DFLASH2 + first_i;
    LOG_INF("DFLASH2_FAST_COMPACT_CHECK: slots %d, diff ids %d, first (slot %d, row %d, id_compact %d, id_full %d, "
            "prob_compact %.9g, prob_full %.9g), max abs prob diff %.9g\n",
            (int) n_c, (int) n_diff, (int) c_seq[first_b], (int) first_i, (int) c_drafts[c], (int) f_drafts[f],
            (double) c_prob[c], (double) f_prob[f], (double) max_dp);
}

// DFLASH2_FAST_CHECK: fast vs ggml greedy drafts. Per draft call the counts accumulate over the drafting slots; the
// first 3 calls log verbosely, then a running agreement rate every 256 calls.
struct dflash2_check_acc {
    int64_t positions = 0; // draft positions compared
    int64_t agree     = 0; // positions where the fast and ggml drafts are equal
    int64_t prefix    = 0; // positions inside each slot's leading run of equal drafts
    int32_t slots     = 0;
};

static void dflash2_check_log(const dflash2_check_acc & a) {
    static int64_t calls = 0, tot_pos = 0, tot_agree = 0;
    ++calls;
    tot_pos   += a.positions;
    tot_agree += a.agree;
    if (calls <= 3) {
        LOG_INF("DFLASH2_FAST_CHECK call %lld: slots %d, positions %lld, agree %lld (prefix %lld)\n",
                (long long) calls, (int) a.slots, (long long) a.positions, (long long) a.agree, (long long) a.prefix);
    } else if (calls % 256 == 0) {
        LOG_INF("DFLASH2_FAST_CHECK running: calls %lld, positions %lld, agree %lld (%.2f%%)\n",
                (long long) calls, (long long) tot_pos, (long long) tot_agree,
                tot_pos > 0 ? 100.0 * (double) tot_agree / (double) tot_pos : 0.0);
    }
}

struct common_speculative_impl_draft_dflash : public common_speculative_impl {
    common_params_speculative_draft params;

    llama_batch batch;        // noise tokens
    llama_batch batch_inject; // target features for KV cache injection

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;  // draft hidden size
    int32_t n_embd_enc = 0;  // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;  // target model hidden size
    int32_t hc_mult    = 1;  // target residual streams per tapped layer
    int32_t n_embd_nextn = 0; // row width of the nextn embeddings buffer = n_embd_out

    // MAD-LAB 2026-09-07 / upstream ggml-org#27310 -- THE INJECTION CONTRACT, made explicit.
    //
    // This one impl class drives two structurally different draft graphs, and they do NOT
    // share an injection width. Which one is in play is decided once, here, from the draft
    // model's metadata -- never inferred per call site:
    //
    //   fused_enc == true   sidecar DFlash / DFlash2 heads (dsv4_hc_mult == 0).
    //                       src/models/dflash.cpp graph<false>. Upstream's FUSED contract:
    //                       batch_inject carries RAW target features, n_embd_enc wide,
    //                       and model.fc + output_norm_enc run inside the injection graph.
    //                       One llama_decode per chunk, no llama_encode, no host round trip.
    //
    //   fused_enc == false  DS4 in-model DSpark head (dsv4_hc_mult > 0).
    //                       src/models/dflash.cpp graph_dsv4. This fork's SPLIT contract,
    //                       unchanged: a separate llama_encode() produces the encoded row,
    //                       it is read back through llama_get_embeddings_nextn() and
    //                       injected already-encoded, n_embd_nextn (= n_embd_out) wide.
    //
    // n_embd_inject is the single width every batch_inject user must go through. The two
    // widths are generally different (25600 vs 5120 on the head of record), which is
    // exactly why the 2026-09-07 attempt 7d30712e7 was wrong: it moved the SHARED width to
    // the fused one while leaving graph_dsv4 on the split contract.
    bool    fused_enc     = false;
    int32_t n_embd_inject = 0;

    int32_t     block_size    = 0;
    llama_token mask_token_id = 0;

    bool    is_lilicorr    = false;
    int32_t lilicorr_top_k = 0;
    size_t lilicorr_rows = 0;
    std::vector<float> lilicorr_embd;
    std::vector<llama_pos> lilicorr_pos;

    bool    is_dflash2     = false;
    bool    is_mrope       = false;
    int32_t selector_top_k = 0;
    int32_t prefill_tail = 0;

    // DFLASH2_FAST (src/llama-dflash2-fast.cpp): context K/V and the draft step on the engine kernels. Set once in the
    // constructor (env, DFlash2 head, fused encoder, <= 4 slots, greedy drafting); dflash2_fast_failed turns it off
    // for the rest of the run after a device error that left context rows out of the ggml cache.
    bool dflash2_fast        = false;
    bool dflash2_fast_failed = false;
    // a chunk's ggml injection was skipped: the ggml drafter cache is short, so the ggml draft is no longer valid
    bool dflash2_ggml_kv_skipped = false;

    int32_t prompt_tail() const override { return prefill_tail; }

    // DFlash2 probabilistic drafting: one generator per sequence and the seed it was last seeded with (-1: reseed)
    std::vector<std::mt19937> dflash2_rng;
    std::vector<int64_t>      dflash2_seed;

    // draft-dspark: the draft carries a Markov head and uses an anchor-first block layout
    const bool is_dspark;

    // dspark speculators
    bool sample_from_anchor = true;

    // block-internal attention
    bool causal_attn = false;

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;

    // MAD-LAB / WP_DSPARK_DEBUG: instrumentation state only, never read by the decode path.
    // dbg_n_draft counts draft() calls so the expensive per-slot dump can be capped at the
    // first few. dbg_blk_* remember the previous block's position span per seq so process()
    // can report whether it is injecting features over positions the last block drafted.
    int32_t              dbg_n_draft = 0;
    std::vector<int32_t> dbg_blk_pos0;   // anchor position of the previous block, -1 = none
    std::vector<int32_t> dbg_blk_pos1;   // last MASK position of the previous block

    // MAD-LAB: sidecar services mode. True when the draft model carries no LM head of
    // its own, i.e. it used to borrow the target's tok_embd/output through ctx_other.
    // That borrowing is impossible once the target is Meta-split (-sm tensor), so the
    // two borrowed ops run on the target and the results cross as host buffers:
    //   embd_buf  [n_tokens, n_embd_dec]  gathered token embeddings, fed in on the batch
    //   base_buf  [n_tokens, n_vocab]     LM-head projection of the exported hidden state
    //   conf_buf  [n_tokens]              Markov-head acceptance confidences
    bool               services_mode = false;
    int32_t            n_vocab_dft   = 0;
    std::vector<float> embd_buf;
    std::vector<float> hidden_buf;
    std::vector<float> base_buf;
    std::vector<float> conf_buf;

    // MAD-LAB: DSpark speculative sampling (--spec-draft-sampling stochastic). The in-graph Markov chain
    // is sampled with Gumbel-max noise generated here from the request-derived dp.noise_seed; the
    // chosen tokens come back on the nextn rows and the draft logits are kept for the verifier.
    bool                      sampling_stochastic = false;
    std::vector<float>        noise_buf;
    std::vector<float>        inv_t_buf;
    std::vector<llama_seq_id> noise_seq;

    const bool collect_conf_stats;

    // The previous block's drafted tokens, carried across draft() calls to be
    // hinted at the top of the next one -- see the hint site in draft() for why
    // this block's own tokens cannot buy any lead time.
    std::vector<llama_token> prev_draft_toks;

    // The Markov head's acceptance confidence for each of those tokens, same
    // order and length. Without it the hint site can only say "these tokens
    // might come next"; with it, it can say how likely each one is, which is
    // what the expert-level gate in prefetch_for_tokens spends its budget on.
    std::vector<float> prev_draft_conf;

    // WP_DSPARK_CONF_LOG: per-seq confidences of the last draft, awaiting its verdict.
    std::vector<std::vector<float>> log_conf;
    uint64_t                        log_step = 0;

    std::vector<std::vector<float>> capture_embd;
    int32_t capture_n_embd = 0;

    // WP_HINT_TRACE DRAFT records: layer-input slot 1 of ctx_dft carries the post-norm hidden
    // that feeds the LM head (DS4.1 in-graph path only; see deepseek41.cpp build_dspark_stages).
    bool trace_hidden = false;

    // WP_SPEC_PREDICT_PREV=0 turns the predicted half off and leaves only
    // id_last, which is ground truth. One binary, both arms, and it isolates
    // exactly the part that can be wrong.
    const bool spec_predict_prev = [] {
        const char * e = std::getenv("WP_SPEC_PREDICT_PREV");
        return e == nullptr || e[0] != '0';
    }();

    // How many of the previous block's tokens to hint. 0 = all.
    const int spec_predict_n = [] {
        const char * e = std::getenv("WP_SPEC_PREDICT_N");
        const long   v = (e != nullptr && e[0] != '\0') ? strtol(e, nullptr, 10) : 2;
        return v > 0 ? (int) v : 0;
    }();
    // inject target features from the target's device buffer instead of host copies (env LLAMA_DFLASH_DEV=0 disables)
    bool use_dev_features = false;
    // DSPARK_DEV_PATH=1: injection rows are read from the target's layer input device buffer (see dspark_drafter_decode_dev)
    bool dev_path = false;
    common_batch dev_inject;

    // DSPARK_DEV_PATH with rnn_hidden: f_rnn rows live in the drafter's device ring (llama_dspark_frnn_ring_init). frnn_slot
    // mirrors frnn_rows (same positions, same pruning order) with ring slot ids; frnn_free holds each sequence's unused slots.
    bool                                      frnn_dev = false;
    int32_t                                   frnn_slots_per_seq = 0; // 2*block_size + 1: one spare for insert-then-prune
    int32_t                                   frnn_zero_slot = -1;    // never written: zero f_rnn row
    int32_t                                   frnn_dump_slot = -1;    // written by the injection for rows that are not kept
    std::vector<std::map<llama_pos, int32_t>> frnn_slot;
    std::vector<std::vector<int32_t>>         frnn_free;
    std::vector<int64_t>                      frnn_inj_idx;   // per injection batch row: ring slot to write
    std::vector<int32_t>                      frnn_draft_idx; // per draft block: ring slot to gather

    // return the slots of the entries [from, end) of a sequence to its free list
    void frnn_dev_release(llama_seq_id seq_id, std::map<llama_pos, int32_t>::iterator from) {
        auto & m = frnn_slot[seq_id];
        for (auto it = from; it != m.end(); ++it) {
            frnn_free[seq_id].push_back(it->second);
        }
        m.erase(from, m.end());
    }

    // injection decode, device path: the same map operations as the host readback this replaces (keep each flagged row,
    // prune to 2*block_size), then the ring slot of every batch row. A row whose slot was pruned or superseded by a later
    // row of the same position in this batch is sent to the dump slot.
    void frnn_dev_plan_inject(const llama_batch & b) {
        struct ins { int32_t row; llama_seq_id seq; llama_pos pos; int32_t slot; };
        std::vector<ins> made;
        const size_t keep = (size_t) 2 * block_size;
        for (int32_t i = 0; i < b.n_tokens; ++i) {
            if (!b.logits[i]) {
                continue;
            }
            const llama_seq_id seq_id = b.seq_id[i][0];
            const llama_pos    pos    = b.pos[i];
            auto & m = frnn_slot[seq_id];
            int32_t slot = -1;
            auto f = m.find(pos);
            if (f != m.end()) {
                slot = f->second;
            } else {
                GGML_ASSERT(!frnn_free[seq_id].empty());
                slot = frnn_free[seq_id].back();
                frnn_free[seq_id].pop_back();
                m[pos] = slot;
            }
            made.push_back({ i, seq_id, pos, slot });
            while (m.size() > keep) {
                frnn_free[seq_id].push_back(m.begin()->second);
                m.erase(m.begin());
            }
        }

        frnn_inj_idx.assign((size_t) b.n_tokens, (int64_t) frnn_dump_slot);
        std::set<std::pair<llama_seq_id, llama_pos>> seen;
        for (size_t k = made.size(); k-- > 0; ) {
            const ins & r = made[k];
            if (!seen.insert({ r.seq, r.pos }).second) {
                continue; // a later row of this batch holds the same position
            }
            const auto & m = frnn_slot[r.seq];
            auto f = m.find(r.pos);
            if (f != m.end() && f->second == r.slot) {
                frnn_inj_idx[r.row] = r.slot;
            }
        }
        if (dspark_chain_bench_env()) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) frnn_slot.size(); ++seq_id) {
                for (const auto & kv : frnn_slot[seq_id]) {
                    llama_dspark_chain_set_ring_slot(seq_id, kv.first, kv.second);
                }
            }
        }
    }

    // a chain session committed seq_id to length P (llama_dspark_chain_commit, then the flush): release the entries at
    // pos >= P, and give P - 1 a ring slot holding its private f_rnn row. The caller sets the draft position after this.
    bool chain_adopt(llama_seq_id seq_id, llama_pos P) override {
        // DFlash2: the chained rounds wrote every verified row's context into the engine ring by position; the next normal
        // step drafts from its own batch anchor, so there is no drafter state to adopt
        if (is_dflash2 && dflash2_fast) {
            return P >= 1 && seq_id >= 0;
        }
        if (!frnn_dev || P < 1 || seq_id < 0 || seq_id >= (llama_seq_id) frnn_slot.size()) {
            return false;
        }
        llama_dspark_chain * chain = llama_dspark_chain_current();
        const int32_t s = llama_dspark_chain_slot_of(chain, seq_id);
        if (s < 0) {
            return false;
        }

        auto & m = frnn_slot[seq_id];
        frnn_dev_release(seq_id, m.lower_bound(P));

        // the slot is picked before anything else changes, so a refused copy leaves the entries as they are
        auto f = m.find(P - 1);
        int32_t slot = -1;
        if (f != m.end()) {
            slot = f->second;
        } else {
            if (frnn_free[seq_id].empty()) {
                return false;
            }
            slot = frnn_free[seq_id].back();
        }
        if (!llama_dspark_chain_copy_frnn(chain, s, (int32_t) (P - 1), slot)) {
            return false;
        }

        if (f == m.end()) {
            frnn_free[seq_id].pop_back();
            m[P - 1] = slot;
            const size_t keep = (size_t) 2 * block_size;
            while (m.size() > keep) {
                frnn_free[seq_id].push_back(m.begin()->second);
                m.erase(m.begin());
            }
        }

        llama_dspark_chain_clear_ring_slots(seq_id, P);
        if (dspark_chain_bench_env()) {
            llama_dspark_chain_set_ring_slot(seq_id, P - 1, slot);
        }

        // the hints were drafted from the old tail; they no longer follow the adopted anchor
        prev_draft_toks.clear();
        prev_draft_conf.clear();
        return true;
    }

    // MAD-LAB D2b: Inkling rnn_hidden DSpark drafter (markov head in-graph, no confidence head).
    // The f_rnn input is the raw tap mix of each sequence's last committed token (position pos0 - 1).
    bool is_rnn_hidden = false;
    bool is_embd_norm_target = false; // Inkling-2 DFlash2: raw visit tap ids on a whole-model target
    // per sequence: injected position -> raw f_rnn mix row (n_embd_dec floats)
    std::vector<std::map<llama_pos, std::vector<float>>> frnn_rows;
    std::vector<float>        frnn_host; // [n_blocks][n_embd_dec] handed to llama_dspark_set_frnn()
    std::vector<llama_seq_id> frnn_seq;  // [n_blocks] sequence of each block
    bool                      frnn_warned = false;
    // DSPARK_TRACE=1 (D4): per-sequence record of the last draft step, printed at accept time
    std::vector<int64_t>      trace_step;        // draft calls per sequence
    std::vector<llama_pos>    trace_anchor;      // anchor position (dparams.pos0) of the last draft
    std::vector<llama_pos>    trace_frnn_pos;    // f_rnn row position used by the last draft (-1 = zeros)
    std::vector<int32_t>      trace_n_drafted;   // tokens returned by the last draft
    // DSPARK_PROXY_CONF: cut threshold on the Markov softmax probability (<= 0: off) and the minimum kept draft length
    float   proxy_conf_thr = 0.0f;
    int32_t proxy_conf_min = 1;
    bool    proxy_uniform  = false; // DSPARK_PROXY_CONF_UNIFORM: one draft length for all drafting slots (default n_seq > 1)
    int32_t proxy_tmax     = 0;     // DSPARK_PROXY_CONF_TMAX: cap on verify rows per step (0: 16/32 bucket)
    std::vector<float> dspark_conf_host; // proxy probability per batch row, read once per draft step

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq,
            common_speculative_type type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)
        : common_speculative_impl(type, n_seq, params.draft.n_max)
        , params(params.draft)
        , is_dspark(type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
        , collect_conf_stats(params.draft.conf_mode == COMMON_SPECULATIVE_DRAFT_CONF_MODE_PER_TOKEN || wp_dspark_debug())
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "DFlash requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        GGML_ASSERT(target_layer_ids_n > 0 && "DFlash model has no target_layer_ids");

        n_embd_tgt    = llama_model_n_embd(model_tgt);
        n_embd_dec    = llama_model_n_embd(model_dft);
        hc_mult       = (int32_t) llama_model_dflash_hc_mult(model_dft);
        GGML_ASSERT(hc_mult > 0);
        // *** THE ROW WIDTH OF THE nextn BUFFER IS n_embd_out, NOT n_embd. ***
        // llama_get_embeddings_nextn() returns embd.data + j*n_embd_out (llama-context
        // .cpp:1032), and for DS4-Flash n_embd_out = dsv4_hc_mult * n_embd = 4*4096 =
        // 16384 -- the four Manifold-Constrained Hyper-Connection residual streams.
        // Every consumer below used n_embd_dec (4096) to stride that buffer, which is
        // correct ONLY for row 0. Two consequences, both measured on 2026-08-04:
        //   1. the injection memcpy under-copied and the batch was under-allocated, so
        //      a chunk > 512 tokens ran past the end (n_chunk*16384 > n_batch*4096).
        //      That is the segfault at n_ubatch=1024 and the silent corruption at 2048.
        //   2. the conf_min gate read conf[idx*4096] out of 16384-wide rows, i.e. a
        //      quarter into the WRONG row for every idx > 0, so block truncation fired
        //      on arbitrary values. That is why the drafter emitted ~3 of a trained 5
        //      and mean accepted length sat at ~2.0 against a historical 3.5-5.9.
        n_embd_nextn  = llama_model_n_embd_out(model_dft);
        GGML_ASSERT(n_embd_nextn >= n_embd_dec);
        // MAD-LAB: DSpark target taps are collapsed to n_embd_tgt at extraction.
        n_embd_enc    = (int32_t) target_layer_ids_n * n_embd_tgt;

        // MAD-LAB 2026-09-07 / #27310: pick the injection contract (see the member decls).
        fused_enc     = llama_model_dsv4_hc_mult(model_dft) == 0;
        // WP_DSPARK_FUSED_ENC=1: DS4.1 in-model head also takes the fused contract (fc + output_norm_enc in the
        // injection graph, raw taps in batch_inject). Default off = split encode + D2H + memcpy, unchanged.
        if (!fused_enc && llama_model_dspark_fused_enc(model_dft)) {
            fused_enc = true;
        }
        n_embd_inject = fused_enc ? n_embd_enc : n_embd_nextn;

        if (fused_enc) {
            // The fused graph declares its input at hparams.n_embd_inp_enc() =
            // n_extract * dflash_hc_mult * n_embd(draft). The gather above produces
            // n_extract * n_embd(target) COLLAPSED columns. These agree exactly when
            // dflash_hc_mult == 1 and the two models share a hidden size -- true for
            // every DFlash-family head on this box -- and disagree otherwise, in which
            // case the fused graph would be handed a row of the wrong stride and the
            // drafter would be conditioned on garbage with no visible error.
            //
            // hc_mult > 1 is therefore REFUSED, loudly, at init. The caller
            // (common_speculative_init_from_params / server-context.cpp) catches
            // std::runtime_error here and disables speculative decoding rather than
            // serving a silently mis-shaped drafter. Landing hc_mult > 1 means deciding
            // whether the gather must emit hc_mult streams per tap or the model must
            // size the encoder input collapsed -- that needs the head loaded to answer.
            const int32_t n_embd_inp_enc = (int32_t) llama_model_n_embd_inp_enc(model_dft);
            if (n_embd_inject != n_embd_inp_enc) {
                throw std::runtime_error(string_format(
                    "%s: DFlash fused-encoder width mismatch: the host gathers %d "
                    "(n_extract=%u x n_embd_tgt=%d, collapsed taps) but the draft graph's "
                    "encoder input is %d (n_extract x dflash.hc_mult=%d x n_embd_dft=%d). "
                    "Only hc_mult == 1 with matching hidden sizes is supported on the "
                    "fused path; refusing to inject a mis-strided feature row.",
                    __func__, n_embd_inject, target_layer_ids_n, n_embd_tgt,
                    n_embd_inp_enc, hc_mult, n_embd_dec));
            }
        }

        const char * block_size_source = "default";
        block_size = 16;
        if (const uint32_t model_block_size = llama_model_dflash_block_size(model_dft); model_block_size > 0) {
            block_size = (int32_t) model_block_size;
            block_size_source = "accessor";
        } else {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
                block_size = std::atoi(buf);
                block_size_source = "metadata-probe";
            }
        }

        // MAD-LAB 2026-09-07: upstream reads all three keys unconditionally; the fork's
        // block_size accessor short-circuit had buried sample_from_anchor and
        // attention.causal inside the metadata-probe branch, so a head whose block_size
        // came from the accessor silently ran with the DEFAULTS for both -- non-causal
        // block attention on a head that asks for causal, for instance.
        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.sample_from_anchor", buf, sizeof(buf)) >= 0) {
                sample_from_anchor = std::strcmp(buf, "true") == 0;
            }
            if (llama_model_meta_val_str(model_dft, "dflash.attention.causal", buf, sizeof(buf)) >= 0) {
                causal_attn = std::strcmp(buf, "true") == 0;
            }
        }

        selector_top_k = llama_model_dflash_selector_top_k(model_dft);
        is_dflash2     = selector_top_k > 0;

        const char * tail_env = std::getenv("WP_DFLASH_PREFILL_TAIL");
        if (tail_env != nullptr && tail_env[0] == '1' && is_dflash2 && fused_enc && !is_dspark) {
            const auto & hp = model_dft->hparams;
            bool all_swa = hp.swa_type == LLAMA_SWA_TYPE_STANDARD && hp.n_swa > 0;
            for (uint32_t il = 0; il < hp.n_layer(); ++il) {
                all_swa = all_swa && hp.is_swa(il);
            }
            if (all_swa) {
                prefill_tail = llama_model_n_swa(model_dft);
            }
            SPC_INF("DFlash prompt tail retention = %d tokens per sequence per process call\n", prefill_tail);
            // the target's layer-input taps are then read only for those rows: skip copying the rest
            llama_set_layer_inp_tail(ctx_tgt, prefill_tail);
        }
        // DSpark's stages are sliding-window, so the prompt catch-up only ever needs the
        // last n_swa rows: nothing earlier stays visible to a draft query. Trimming it
        // here is also what lets DS4.1 keep its CED prefill trim with the taps live
        // (the target only computes decoder-range taps for each ubatch's trailing rows).
        // WP_DSPARK_PREFILL_TAIL=0 restores the full catch-up.
        if (is_dspark) {
            const char * dsp_tail_env = std::getenv("WP_DSPARK_PREFILL_TAIL");
            const auto & hp = model_dft->hparams;
            bool stages_swa = hp.swa_type == LLAMA_SWA_TYPE_STANDARD && hp.n_swa > 0 && hp.n_layer_all > hp.n_layer();
            for (uint32_t il = hp.n_layer(); il < hp.n_layer_all; ++il) {
                stages_swa = stages_swa && hp.is_swa(il);
            }
            if (stages_swa && !(dsp_tail_env != nullptr && dsp_tail_env[0] == '0')) {
                prefill_tail = (int32_t) hp.n_swa;
            }
            SPC_INF("DSpark prompt tail retention = %d tokens per sequence per process call\n", prefill_tail);
        }
        dflash2_rng.resize(n_seq);
        dflash2_seed.assign(n_seq, -1);
        char lilicorr_meta[32] = {};
        lilicorr_top_k = llama_model_meta_val_str(model_dft, "lilicorr.candidate_topk", lilicorr_meta, sizeof(lilicorr_meta)) >= 0
                ? std::atoi(lilicorr_meta) : 0;
        is_lilicorr = lilicorr_top_k > 0;
        if (is_lilicorr) {
            lilicorr_rows = (size_t) block_size + 1;
            const size_t lilicorr_slots = (size_t) n_seq * lilicorr_rows;
            lilicorr_embd.resize(lilicorr_slots * (size_t) n_embd_dec);
            lilicorr_pos.assign(lilicorr_slots, -1);
            // MAD-LAB: this fork drafts DFlash through llama_batch (common_batch_add), which has no
            // per-token state slot for LiliCorr's anchor features; refuse rather than draft garbage
            GGML_ABORT("LiliCorr draft models are not supported by this fork's DFlash path yet");
        }
        mask_token_id = llama_vocab_mask(llama_model_get_vocab(model_dft));

        // MAD-LAB: a sidecar GGUF ships no LM head, which is the signal that this draft
        // cannot produce logits in its own graph and that the two borrowed ops
        // (token_embd gather, LM-head projection) must be routed through the target.
        //
        // MAD-LAB 2026-09-07: ...but that is true of upstream's DFlash/DFlash2 heads too,
        // and those borrow the target's tok_embd/output through ctx_other exactly as
        // upstream does (src/models/dflash.cpp, graph<false>). Only the DSpark sidecar --
        // the one carrying markov_w1, whose target may be Meta-split under -sm tensor --
        // needs the out-of-graph gather/projection/markov replay. Gating on "no output
        // tensor" alone routed every upstream-format DFlash2 head into the services path,
        // where llama_dspark_markov_head() failed on a model that has no Markov head and
        // draft() returned before it could ever read the DFlash2 selector lattice.
        {
            char head_type[32] = {};
            is_rnn_hidden = llama_model_meta_val_str(model_dft, "dflash.markov_head_type", head_type, sizeof(head_type)) >= 0 &&
                            std::strcmp(head_type, "rnn_hidden") == 0;
        }
        {
            char embd_norm[8] = {};
            is_embd_norm_target = llama_model_meta_val_str(model_dft, "dflash.embd_norm_target", embd_norm, sizeof(embd_norm)) >= 0 &&
                                  std::strcmp(embd_norm, "true") == 0;
        }
        services_mode = !llama_model_has_output_head(model_dft) && llama_model_has_dspark_markov(model_dft) && !is_rnn_hidden;
        n_vocab_dft   = llama_vocab_n_tokens(llama_model_get_vocab(model_dft));
        frnn_rows.assign(n_seq, {});
        trace_step.assign(n_seq, 0);
        trace_anchor.assign(n_seq, -1);
        trace_frnn_pos.assign(n_seq, -1);
        trace_n_drafted.assign(n_seq, 0);

        if (is_dspark && this->params.sampling == COMMON_SPECULATIVE_DRAFT_SAMPLING_STOCHASTIC) {
            if (is_rnn_hidden) {
                LOG_WRN("%s: --spec-draft-sampling stochastic is not implemented for the rnn_hidden head; staying greedy\n", __func__);
            } else if (services_mode) {
                LOG_WRN("%s: --spec-draft-sampling stochastic needs the in-graph Markov head (services_mode=0); staying greedy\n", __func__);
            } else {
                llama_set_dspark_sampling(ctx_dft, true);
                sampling_stochastic = true;
                LOG_WRN("%s: - draft sampling = stochastic (Gumbel-max chain + speculative-sampling verification for temp > 0)\n", __func__);
            }
        }

        // DSPARK_PROXY_CONF replaces the confidence head: --spec-draft-p-min is not used for the cut in that mode
        if (is_dspark) {
            proxy_conf_thr = dspark_proxy_conf_thr_env();
            proxy_conf_min = dspark_proxy_conf_min_env();
            const char * u = std::getenv("DSPARK_PROXY_CONF_UNIFORM");
            proxy_uniform  = u != nullptr ? std::atoi(u) == 1 : n_seq > 1;
            const char * tm = std::getenv("DSPARK_PROXY_CONF_TMAX");
            proxy_tmax      = tm != nullptr ? std::max(0, std::atoi(tm)) : 0;
        }
        if (proxy_conf_thr > 0.0f && !(is_rnn_hidden && dspark_gpu_argmax_env())) {
            throw std::runtime_error("DSPARK_PROXY_CONF needs the rnn_hidden drafter with DSPARK_GPU_ARGMAX=1");
        }

        if (is_dspark && this->params.p_min > 0.0f && proxy_conf_thr <= 0.0f) {
            char buf[16] = {};
            const bool has_conf =
                llama_model_meta_val_str(model_dft, "dflash.has_confidence_head", buf, sizeof(buf)) < 0 ||
                std::strcmp(buf, "true") == 0;
            if (!has_conf) {
                throw std::runtime_error("DSpark draft has no confidence head: please set --spec-draft-p-min 0");
            }
        }

        // DSPARK_GPU_ARGMAX: the drafter graph then returns ids only (no logits), so every probe that reads the
        // draft logits rows must be off. All of these are fixed per process (env / ctor), so this cannot flip later.
        if (is_rnn_hidden && dspark_gpu_argmax_env() &&
                (sampling_stochastic || wp_dspark_debug() || wp_dsph_on() || common_speculative_capture_enabled() ||
                 common_spec_adapt_get().on)) {
            throw std::runtime_error("DSPARK_GPU_ARGMAX=1 needs greedy draft sampling and DSPARK_ADAPT, WP_DSPARK_DEBUG, "
                                     "WP_DSPARK_HASH_TRACE and draft capture all off");
        }

        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(type).c_str());
        // conf_min at WARN: llama-server default logger threshold is 3; libllama
        // INFO maps to 4 and is filtered, WARN maps to 2 and passes. A gate whose
        // value you cannot see in the log has cost this project multiple
        // retracted measurement sets.
        LOG_WRN("%s: - n_max=%d, n_min=%d, p_min=%.2f, conf_min=%.2f, conf_mode=%s, conf_prefix_min=%.2f (0=gate off)\n",
                __func__, this->params.n_max, this->params.n_min, this->params.p_min, this->params.conf_min,
                this->params.conf_mode == COMMON_SPECULATIVE_DRAFT_CONF_MODE_PER_TOKEN ? "per-token" :
                this->params.conf_mode == COMMON_SPECULATIVE_DRAFT_CONF_MODE_PREFIX ? "prefix" : "chain",
                (double) this->params.conf_prefix_min);
        LOG_WRN("%s: - block_size=%d (source=%s), mask_token_id=%d, n_extract=%u, hc_mult=%d, sample_from_anchor=%s, causal_attn=%s\n", __func__, block_size, block_size_source, mask_token_id, target_layer_ids_n, hc_mult, sample_from_anchor ? "true" : "false", causal_attn ? "true" : "false");
        // MAD-LAB 2026-09-07: causal_attn and the tap list are the two head-metadata
        // values that silently ran on defaults before the 2026-09-07 probe hoist, and
        // an acceptance regression from either is invisible without them in the log.
        {
            std::string taps;
            for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                taps += (k ? "," : "") + std::to_string(target_layer_ids[k]);
            }
            LOG_WRN("%s: - target_layers=[%s], n_embd_tgt=%d, n_embd_enc=%d, n_embd_nextn=%d, n_embd_dec=%d\n",
                    __func__, taps.c_str(), n_embd_tgt, n_embd_enc, n_embd_nextn, n_embd_dec);
            // MAD-LAB / #27310: the injection contract, printed so a width mismatch is
            // visible in the log even when the init-time refusal does not fire.
            LOG_WRN("%s: - fused_enc=%d (1 = upstream #27310 fused fc+output_norm_enc in graph<false>; 0 = split encoder + graph_dsv4), n_embd_inject=%d, n_embd_inp_enc=%u, dflash_hc_mult=%d, dsv4_hc_mult=%u\n",
                    __func__, (int) fused_enc, n_embd_inject,
                    llama_model_n_embd_inp_enc(model_dft), hc_mult,
                    llama_model_dsv4_hc_mult(model_dft));
        }
        LOG_WRN("%s: - is_dflash2=%d, selector_top_k=%d, has_markov=%d, has_output_head=%d\n", __func__,
                (int) is_dflash2, selector_top_k, (int) llama_model_has_dspark_markov(model_dft),
                (int) llama_model_has_output_head(model_dft));
        LOG_WRN("%s: - services_mode=%d (1 = DSpark sidecar without an LM head: token_embd gather and head projection run on the target; 0 = upstream path, tok_embd/output borrowed via ctx_other when absent)\n",
                __func__, (int) services_mode);
        if (is_rnn_hidden) {
            LOG_WRN("%s: - Inkling rnn_hidden DSpark head (taps = %u): markov head in-graph, f_rnn fed from the injection decode\n",
                    __func__, target_layer_ids_n);
        }

        // DFlash input is [id_last, <mask> * (block_size-1)]: in-place denoising yields at most
        // block_size-1 draft tokens, anchor-first DSpark yields a full block_size draft tokens
        const int32_t n_draft_max = is_dspark && sample_from_anchor ? block_size : block_size - 1;
        if (this->params.n_max > n_draft_max || this->params.n_min > n_draft_max) {
            LOG_WRN("%s: requested draft size (n_max=%d, n_min=%d) exceeds the trained block size %d -- clamping to %d\n",
                    __func__, this->params.n_max, this->params.n_min, block_size, n_draft_max);
            this->params.n_max = std::min(this->params.n_max, n_draft_max);
            this->params.n_min = std::min(this->params.n_min, n_draft_max);
        }
        this->n_max = this->params.n_max;

        // Keep the draft result within the server verify width. The verify
        // batch has one sampled row in addition to the draft rows.
        const int32_t const_shape_width = wp_ds4_const_shape_width();
        if (const_shape_width > 0) {
            const int32_t draft_width = const_shape_width;
            this->params.n_max = std::min(this->params.n_max, draft_width);
            this->params.n_min = std::min(this->params.n_min, draft_width);
        }

        // MAD-LAB / multi-sequence-safe: PREVENT torn DSpark blocks, don't just tolerate
        // them. draft() (below) packs one equal-width block per drafting sequence into a
        // single shared llama_decode(ctx_dft, ...) call -- up to n_seq blocks of
        // n_shape_tokens each, back-to-back in one llama_batch. llama_kv_cache::init_batch()
        // (src/llama-kv-cache.cpp) splits that batch with split_simple() whenever ctx_dft
        // runs a single unified KV stream (n_stream==1, the common --parallel>1 config,
        // inherited from the target's --kv-unified unless overridden), and split_simple()
        // slices strictly by raw token position with NO regard for sequence boundaries. If
        // the worst-case batch (every slot drafting a full-width block at once) is larger
        // than ctx_dft's n_ubatch, split_simple() can cut straight through the middle of a
        // block -- one ubatch ends up holding a partial block from one sequence plus a few
        // leading tokens of the next, which is exactly the shape the DSpark Markov head
        // (src/models/dflash.cpp, llama_dspark_build_markov_graph) cannot recover a correct
        // chained-Markov bias or confidence for.
        //
        // Only the DSpark markov head imposes this block-alignment requirement (plain
        // DFlash denoising is fine split across ubatches -- the KV cache still accumulates
        // correctly), so only enforce it when the draft model actually carries markov
        // weights. Fail HARD at construction, not with a warning that can go unread: the
        // caller (common_speculative_init_from_params, tools/server/server-context.cpp)
        // already catches std::runtime_error from this constructor and disables speculative
        // decoding rather than crashing the server, so this degrades the server to "no
        // speculative decoding" with a clear, actionable message instead of either aborting
        // mid-request (the original crash) or silently degrading the confidence channel.
        if (llama_model_has_dspark_markov(model_dft)) {
            const int32_t n_block_tokens_max = this->params.n_max + (is_dspark ? 0 : 1);
            const int32_t n_shape_tokens_max = const_shape_width > 0 ? const_shape_width + 1 : n_block_tokens_max;
            const int64_t n_ubatch_dft       = llama_n_ubatch(ctx_dft);
            const int64_t worst_case_tokens  = (int64_t) n_seq * n_shape_tokens_max;

            if (worst_case_tokens > n_ubatch_dft) {
                throw std::runtime_error(string_format(
                    "%s: ctx_dft's n_ubatch (%d) is too small for DSpark multi-sequence "
                    "drafting: with n_parallel=%u sequences each drafting a block of up to "
                    "%d tokens, the shared draft batch can reach %" PRId64 " tokens, which "
                    "the KV cache's ubatch splitter can tear mid-block once n_ubatch is "
                    "smaller than that. Raise the draft context's --ubatch-size (-ub, or "
                    "the draft-specific override if this rig has one) to at least %" PRId64
                    ", or reduce --parallel / the draft block width.",
                    __func__, (int) n_ubatch_dft, n_seq, n_shape_tokens_max,
                    worst_case_tokens, worst_case_tokens));
            }
        }

        // DSPARK_FAST_INJ: the injection graph skips the context K/V work for ubatches of up to
        // llama_dspark_fast_inj_max_rows() rows, and the driver writes it afterwards. That needs each such
        // ubatch to be a single ubatch of ctx_dft. Otherwise switch the fast path off (graph and driver share
        // the predicate) instead of aborting mid-request.
        if (llama_dspark_fast_inj_applies(model_dft, 1) && llama_n_ubatch(ctx_dft) < llama_dspark_fast_inj_max_rows()) {
            LOG_WRN("%s: DSPARK_FAST_INJ disabled: ctx_dft's n_ubatch (%u) is below the %d injection rows the fast path needs\n",
                    __func__, (unsigned) llama_n_ubatch(ctx_dft), llama_dspark_fast_inj_max_rows());
            llama_dspark_fast_inj_force_off();
        }

        batch        = llama_batch_init(llama_n_batch(ctx_dft), 0,             n_seq);
        // MAD-LAB / #27310: n_embd_inject, per the contract picked above -- n_embd_enc on
        // the fused sidecar path, n_embd_nextn (= n_embd_out, NOT n_embd_dec) on the DS4
        // split path. process() chunks strictly by n_ubatch, so on the fused path n_ubatch
        // rows is exactly what has to fit and n_batch rows would waste
        // (n_batch-n_ubatch)*n_embd_enc*4 bytes; the split path keeps its n_batch
        // allocation byte-for-byte as it was.
        batch_inject = llama_batch_init(fused_enc ? llama_n_ubatch(ctx_dft)
                                                  : llama_n_batch(ctx_dft), n_embd_inject, n_seq);

        // embd batches on an M-RoPE draft need 4 position rows per token
        is_mrope = llama_model_rope_type(model_dft) == LLAMA_ROPE_TYPE_MROPE;
        if (is_mrope) {
            free(batch_inject.pos);
            batch_inject.pos = (llama_pos *) malloc(sizeof(llama_pos) * 4 * llama_n_batch(ctx_dft));
        }

        smpls.resize(n_seq);
        if (common_speculative_capture_enabled()) {
            capture_embd.resize(n_seq);
        }
        dbg_blk_pos0.assign(n_seq, -1);
        dbg_blk_pos1.assign(n_seq, -1);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(model_dft, sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        // (not in stochastic mode: the host needs the draft's full logits rows for q)
        if (this->params.backend_sampling && !is_dflash2 && !is_lilicorr && !sampling_stochastic) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // MAD-LAB: every target tap must be resident in THIS process.
        //
        // A DFlash/DSpark sidecar conditions on the target's hidden states at fixed layers
        // (dflash.target_layers). Under a cross-machine dense pipeline this head builds
        // only the layers in its own band, so a tap outside the band is never produced:
        // llama_set_embeddings_layer_inp() accepts the id -- it IS a valid layer of the
        // full model -- but t_layer_inp[il] stays null and llm_graph_result::set_outputs
        // aborts on the first real decode, a long way from the cause. Fail here instead,
        // with the numbers that explain it. The server catches this and runs without
        // speculative decoding rather than dying.
        // rnn_hidden taps are visit ids (up to 48) on a single-process target: no band to check
        if (is_embd_norm_target) {
            const llama_model * model_tgt = llama_get_model(ctx_tgt);
            int32_t band_first = 0;
            int32_t band_last  = 0;
            llama_model_pipeline_band(model_tgt, &band_first, &band_last);
            if (band_first != 0 || band_last != llama_model_n_layer(model_tgt) - 1) {
                throw std::runtime_error(string_format(
                    "%s: the draft taps visit ids (raw) and needs a whole-model target, but this process owns only target layers [%d, %d]",
                    __func__, band_first, band_last));
            }
        } else if (!is_rnn_hidden) {
            const llama_model * model_tgt = llama_get_model(ctx_tgt);

            int32_t band_first = 0;
            int32_t band_last  = 0;
            llama_model_pipeline_band(model_tgt, &band_first, &band_last);

            // MAD-LAB: a target_layer of n_layer() taps the boundary AFTER the last main
            // layer, not the (nonexistent) input to a layer n_layer() -- see
            // set_layer_boundary_inp(il+1, ...) in src/models/deepseek4.cpp, called once
            // per il from *inside* the per-layer loop, so the tap at n_layer() falls out
            // of the very last loop iteration (il = n_layer()-1) rather than requiring a
            // layer n_layer() to be built. This is exactly how DSpark's nextn head taps
            // the target: target_layer_ids holds n_layer() itself (43 here), meaning
            // "everything the main stack produced", and any process that has computed
            // through the model's last main layer already holds it -- no extra graph
            // output, no cross-process forward needed.
            //
            // band_last = pipeline_layer_last() is the index of the last main layer this
            // process COMPUTES, so the boundary tap immediately after it (band_last + 1)
            // is always available in-band too. Only extend that far when this process
            // owns the model's main layers end-to-end (band_first == 0 and band_last ==
            // n_layer()-1) -- i.e. not pipeline-banded, or banded but the band happens to
            // cover the whole thing. A dense-segment worker that owns only a prefix or
            // middle slice must still get that boundary tap from the manifest, same as
            // before: this does not change behavior for band_last < n_layer()-1.
            const int32_t n_layer_tgt   = llama_model_n_layer(model_tgt);
            const int32_t band_last_eff = (band_first == 0 && band_last == n_layer_tgt - 1)
                ? band_last + 1
                : band_last;

            for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                const int32_t il = target_layer_ids[k];
                if (il >= band_first && il <= band_last_eff) {
                    continue;
                }
                // Out of band, but a dense-segment peer may be forwarding it. The head
                // arms those before constructing us (tools/server/server-context.cpp),
                // so this is the point where the manifest's declared taps are checked
                // against what the draft actually needs. A manifest that under-declares
                // fails HERE rather than leaving the draft on a stale buffer -- which
                // would change no verified token and so survive every parity test.
                if (llama_get_embeddings_layer_inp_external(ctx_tgt, (uint32_t) il)) {
                    continue;
                }
                throw std::runtime_error(string_format(
                    "%s: the draft taps target layer %d, but this process owns only target layers "
                    "[%d, %d] and no dense segment is forwarding it. Add %d to the owning segment's "
                    "\"tap_layers\" in the manifest (on the head AND the worker), run against a target "
                    "that owns the whole model, or use a draft whose target_layers fit the band.",
                    __func__, il, band_first, band_last, il));
            }
        }

        // turn on extraction of the target layers' input embeddings -- but only for the
        // layers this process actually computes. An externally supplied tap already has
        // its buffer reserved, and arming it here would additionally demand a graph
        // output the banded graph cannot produce.
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const uint32_t il = (uint32_t) target_layer_ids[k];
            if (llama_get_embeddings_layer_inp_external(ctx_tgt, il)) {
                continue;
            }
            llama_set_embeddings_layer_inp(ctx_tgt, il, true);
        }

        // fork: upstream's device-features path (#31506) is OFF. Our injection (fused batch gather, the
        // DS4 split encoder, services mode, batched inject) reads host copies of the target layer inputs;
        // arming the device buffer would make llama_get_embeddings_layer_inp() return nothing for them.
        // Revisit for plain DFlash sidecar heads (fused_enc && !is_dspark && !services_mode && !inj_batch).
        use_dev_features = false;
        LOG_INF("%s: DFlash target features via host copies\n", __func__);

        // DSPARK_DEV_PATH=1 (item 1): arm the target's layer-input device buffer, read by the injection graph through
        // embd rows. Only the plain fused DSpark path: no host gather (so no host readers of the taps), no debug/capture.
        // Armed after the per-layer flags above (the buffer is sized from them). Falls back to host copies otherwise.
        if (dspark_dev_path_env() && is_dspark && fused_enc && !services_mode && !is_mrope &&
                !wp_dsph_on() && !common_speculative_capture_enabled()) {
            llama_set_embeddings_layer_inp_dev(ctx_tgt, true);
            if (llama_supports_embd_row(ctx_dft)) {
                dev_path  = true;
                dev_inject = common_batch(ctx_dft);
                LOG_INF("%s: DSPARK_DEV_PATH=1: injection reads the target layer inputs from the device buffer\n", __func__);
            } else {
                llama_set_embeddings_layer_inp_dev(ctx_tgt, false);
                LOG_WRN("%s: DSPARK_DEV_PATH=1 but the drafter cannot read the target device buffer, using host copies\n", __func__);
            }
        }

        // DFLASH2_FAST: the context K/V reads the target's layer inputs from the device buffer (llama_dflash2_fast_context),
        // so arm it here. The host copies stay armed as well (the ggml path and DFLASH2_FAST_CHECK read them). Greedy only:
        // the probabilistic and p_min paths need the ggml lattice, so they keep the ggml drafter whole.
        dflash2_fast = is_dflash2 && llama_dflash2_fast_enabled() && n_seq <= LLAMA_DFLASH2_FAST_MAX_SEQ &&
                       fused_enc && !services_mode && !is_mrope && !wp_dsph_on() && !common_speculative_capture_enabled() &&
                       !this->params.probabilistic && !(this->params.p_min > 0.0f);
        if (dflash2_fast) {
            llama_set_embeddings_layer_inp_dev(ctx_tgt, true);
            // armed taps are not copied to the host, so the ggml injection (check mode / fallback) reads device rows too
            if (!dev_path && llama_supports_embd_row(ctx_dft)) {
                dev_path   = true;
                dev_inject = common_batch(ctx_dft);
            } else if (!dev_path) {
                llama_set_embeddings_layer_inp_dev(ctx_tgt, false);
                dflash2_fast = false;
                LOG_WRN("%s: DFLASH2_FAST=1 but the drafter cannot read the target device buffer, disabled\n", __func__);
            }
        }
        if (dflash2_fast) {
            LOG_WRN("%s: DFLASH2_FAST=1: context K/V and draft step on the engine kernels%s\n", __func__,
                    llama_dflash2_fast_check_enabled() ? " (check mode: ggml path also runs)" : "");
        }
        // IKF_CHAIN=1: the engine's chained rounds run the DFlash2 drafter step on the device (llama_dflash2_chain_round)
        if (dflash2_fast && !llama_dflash2_fast_check_enabled()) {
            const char * ec = std::getenv("IKF_CHAIN");
            if (ec && std::atoi(ec) == 1) {
                llama_dflash2_chain_attach(this->params.ctx_tgt, ctx_dft);
                LOG_WRN("%s: IKF_CHAIN=1: DFlash2 drafter attached to the device-chained rounds\n", __func__);
            }
        }

        // DSPARK_DEV_PATH=1 with rnn_hidden (item 2): the f_rnn rows stay on the device, in a ring of 2*block_size + 1 slots
        // per sequence, plus one zero slot and one dump slot. Falls back to the host map (readback) if the ring cannot be made.
        if (dev_path && is_rnn_hidden) {
            frnn_slots_per_seq = 2 * block_size + 1;
            const int64_t cap = (int64_t) n_seq * frnn_slots_per_seq + 2;
            if (llama_dspark_frnn_ring_init(ctx_dft, n_embd_dec, cap)) {
                if (dspark_chain_bench_env()) {
                    llama_dspark_chain_attach(this->params.ctx_tgt, ctx_dft);
                }
                frnn_dev       = true;
                frnn_zero_slot = (int32_t) (cap - 2);
                frnn_dump_slot = (int32_t) (cap - 1);
                frnn_slot.assign(n_seq, {});
                frnn_free.assign(n_seq, {});
                for (int32_t seq = 0; seq < n_seq; ++seq) {
                    for (int32_t k = 0; k < frnn_slots_per_seq; ++k) {
                        frnn_free[seq].push_back(seq * frnn_slots_per_seq + k);
                    }
                }
                LOG_INF("%s: DSPARK_DEV_PATH=1: f_rnn rows on the device (ring %lld slots)\n", __func__, (long long) cap);
            } else {
                LOG_WRN("%s: DSPARK_DEV_PATH=1: f_rnn ring unavailable, f_rnn rows go through the host\n", __func__);
            }
        }

        if (is_rnn_hidden) {
            // f_rnn rows come back through the embeddings output of the injection decode (res->t_embd)
            llama_set_embeddings(ctx_dft, true);
        } else {
            // DFlash2 reads its selector lattice from h_nextn and never consumes raw logits.
            llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ !is_dflash2 && !is_lilicorr);
        }
        if (common_speculative_capture_enabled()) {
            llama_set_embeddings_layer_inp(ctx_dft, 0, true);
        }
        if (is_dspark && !services_mode && llama_hint_trace_enabled(this->params.ctx_tgt)) {
            char arch[32] = { 0 };
            if (llama_model_meta_val_str(model_dft, "general.architecture", arch, sizeof(arch)) >= 0 &&
                std::strcmp(arch, "deepseek41") == 0) {
                // Armed only around the draft decode in draft(): process()'s encode/inject
                // graphs never build the DSpark head, and an armed slot asserts there.
                trace_hidden = true;
            }
        }
        llama_set_causal_attn(ctx_dft, causal_attn); // DFlash needs non-causal attention unless the model says otherwise
    }

    ~common_speculative_impl_draft_dflash() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();

        llama_batch_free(batch);
        llama_batch_free(batch_inject);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        // reseed per request rather than per round, or two identical requests differ
        dflash2_seed[seq_id] = -1;

        const int32_t N = (int32_t) prompt.size();

        // rnn_hidden: the server and speculative-simple call process() on the prompt BEFORE begin(),
        // so this prompt's f_rnn rows are already here. Keep them; drop only rows past the prompt
        // (left over from an earlier, longer request). reset() clears the rest.
        if (is_rnn_hidden && N > 0) {
            if (frnn_dev) {
                frnn_dev_release(seq_id, frnn_slot[seq_id].upper_bound((llama_pos) N - 1));
            } else {
                auto & rows = frnn_rows[seq_id];
                rows.erase(rows.upper_bound((llama_pos) N - 1), rows.end());
            }
        }

        if (N <= 0) {
            return;
        }

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
        if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_max, N - 1);
        }
    }

    void reset(llama_seq_id seq_id) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (frnn_dev) {
            frnn_dev_release(seq_id, frnn_slot[seq_id].begin());
        } else {
            frnn_rows[seq_id].clear();
        }
    }

    bool process(const llama_batch & batch_in) override {
        if (trace_hidden) {
            llama_set_embeddings_layer_inp(this->params.ctx_dft, 1, false);
        }
        if (batch_in.n_tokens <= 0) {
            return true;
        }

        // Target prefill may contain token IDs or multimodal embeddings. Both
        // produce the target-layer features used to seed the draft KV cache, so
        // embeddings are injected too, except the pinned ones skipped below.
        // TODO: revisit after https://github.com/ggml-org/llama.cpp/pull/24669 is merged
        const bool has_tokens     = batch_in.token != nullptr;
        const bool has_embeddings = batch_in.embd  != nullptr;
        if (has_tokens == has_embeddings) {
            return true;
        }

        const int32_t n_tokens = batch_in.n_tokens;

        // per-seq inclusive batch range (assumes each seq's tokens are contiguous in the batch)
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            GGML_ASSERT(batch_in.n_seq_id[k] == 1);
            const llama_seq_id seq_id = batch_in.seq_id[k][0];
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);

        // WP_DSPARK_HASH_TRACE (1/4): hash every tap over the whole ubatch the target just
        // produced, BEFORE injection selects rows. llama_get_embeddings_layer_inp() syncs
        // (ctx->synchronize(), or the lid's own event wait) before returning, so the async
        // device->host copy from extract_layer_inputs() has landed.
        if (wp_dsph_on()) {
            const int64_t n_rows_t = batch_in.n_tokens;
            const int64_t n_emb_t  = n_embd_tgt;
            for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                if (!layer) {
                    continue;
                }
                const int64_t n_last = std::min<int64_t>(128, n_rows_t);
                const int32_t p0 = n_rows_t > 0 ? (int32_t) batch_in.pos[0] : -1;
                const int32_t p1 = n_rows_t > 0 ? (int32_t) batch_in.pos[n_rows_t - 1] : -1;
                fprintf(stderr, "DSPH %" PRIu64 " tap lid=%d n_rows=%" PRId64 " n_embd=%" PRId64
                        " pos=[%d,%d] hash_all=%016" PRIx64 " hash_last128=%016" PRIx64 " zero_rows=%d\n",
                        wp_dsph_next(), (int) target_layer_ids[k], n_rows_t, n_emb_t, p0, p1,
                        wp_dsph_hash(layer, (size_t) (n_rows_t * n_emb_t) * sizeof(float)),
                        wp_dsph_hash(layer + (n_rows_t - n_last) * n_emb_t, (size_t) (n_last * n_emb_t) * sizeof(float)),
                        wp_dsph_zero_rows(layer, n_rows_t, n_emb_t));
            }
        }

        // WP_DFLASH_INJECT_BATCH=1: gather every sequence's injection rows into one draft decode instead of
        // one decode per sequence (8 at par 8). Rows of different sequences are independent; the fused-encoder
        // path only (features go straight into batch_inject.embd), no M-RoPE, no per-chunk debug capture.
        static const bool inj_batch_env = [] {
            const char * e = std::getenv("WP_DFLASH_INJECT_BATCH");
            return e != nullptr && std::atoi(e) != 0;
        }();
        // DSPARK_BATCH_SLOTS=1 (draft-dspark only): one injection decode for all slots' rows, f_rnn read back
        // per row in the flush. Default 0 until measured.
        static const bool dspark_batch_slots_env = [] {
            const char * e = std::getenv("DSPARK_BATCH_SLOTS");
            return e != nullptr && std::atoi(e) != 0;
        }();
        // DSPARK_GPU_ARGMAX=1 implies the batched injection: one decode and one readback per step instead of one per
        // sequence (the ids path is only ever used with it; the per-seq path stays the default otherwise)
        const bool dspark_batch = (dspark_batch_slots_env || dspark_gpu_argmax_env()) && is_dspark && fused_enc && !wp_dsph_on();
        const bool inj_batch = dspark_batch || (inj_batch_env && fused_enc && !wp_dsph_on() && !is_rnn_hidden);
        int32_t inj_n = 0;
        std::vector<llama_pos> inj_pos; // M-RoPE: the 4 position sections are laid out per batch size at flush
        std::vector<int32_t> inj_dev_rows; // dev path: target layer-input device row of each batch_inject entry
        auto inj_decode = [&]() -> int32_t {
            if (!dev_path) {
                return dspark_drafter_decode(ctx_dft, batch_inject);
            }
            if (frnn_dev) {
                frnn_dev_plan_inject(batch_inject);
                llama_dspark_set_frnn_inj_idx(ctx_dft, frnn_inj_idx.data(), batch_inject.n_tokens);
            }
            const int32_t rc = dspark_drafter_decode_dev(ctx_dft, dev_inject, batch_inject, inj_dev_rows);
            // DSPARK_FAST_INJ: the injection graph skipped the context K/V + f_rnn ring work for this ubatch (same
            // deterministic predicate as the graph builder); write it on the engine kernels now. In check mode the
            // graph ran in full and this only compares.
            if (rc == 0 && frnn_dev && llama_dspark_fast_inj_applies(llama_get_model(ctx_dft), batch_inject.n_tokens)) {
                const int32_t n_inj = batch_inject.n_tokens;
                std::vector<llama_seq_id> inj_seq((size_t) n_inj);
                for (int32_t i = 0; i < n_inj; ++i) {
                    inj_seq[i] = batch_inject.seq_id[i][0];
                }
                const bool ok = llama_dspark_fast_inject(ctx_dft, ctx_tgt, n_inj, inj_dev_rows.data(), batch_inject.pos,
                                                         inj_seq.data(), frnn_inj_idx.data());
                if (!ok && !llama_dspark_fast_inj_check_enabled()) {
                    GGML_ABORT("DSPARK_FAST_INJ: the injection graph skipped the K/V / f_rnn work but the engine path failed");
                }
            }
            inj_dev_rows.clear();
            return rc;
        };
        auto inj_flush = [&]() -> bool {
            if (inj_n == 0) {
                return true;
            }
            batch_inject.n_tokens = inj_n;
            if (is_mrope) {
                for (int32_t i = 0; i < inj_n; ++i) {
                    batch_inject.pos[0 * inj_n + i] = inj_pos[i];
                    batch_inject.pos[1 * inj_n + i] = inj_pos[i];
                    batch_inject.pos[2 * inj_n + i] = inj_pos[i];
                    batch_inject.pos[3 * inj_n + i] = 0;
                }
            }
            const int32_t rc = inj_decode();
            if (rc != 0) {
                LOG_ERR("%s: batched llama_decode(ctx_dft) failed rc=%d (n_tokens=%d)\n", __func__, rc, (int) inj_n);
                return false;
            }
            const int64_t t_rb0 = ggml_time_us();
            if (is_rnn_hidden && !frnn_dev) {
                // rows of every sequence in this batch; the output row index is the batch row index
                for (int32_t i = 0; i < inj_n; ++i) {
                    if (!batch_inject.logits[i]) {
                        continue;
                    }
                    const llama_seq_id seq_id = batch_inject.seq_id[i][0];
                    const float * fr = llama_get_embeddings_ith(ctx_dft, i);
                    if (fr == nullptr) {
                        LOG_ERR("%s: no f_rnn row from the injection decode (seq=%d)\n", __func__, (int) seq_id);
                        return false;
                    }
                    auto & rows = frnn_rows[seq_id];
                    rows[batch_inject.pos[i]].assign(fr, fr + n_embd_dec);
                    while (rows.size() > (size_t) 2 * block_size) {
                        rows.erase(rows.begin());
                    }
                }
            }
            g_dspark_drafter_us.fetch_add((uint64_t) (ggml_time_us() - t_rb0), std::memory_order_relaxed);
            inj_n = 0;
            return true;
        };

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }
            // WP_SPEC_CONST_WIDTH pads the verify batch with trailing mask tokens.
            // They are not real positions: keep their hidden states out of the
            // draft cache.
            if (wp_ds4_const_shape_width() > 0 && has_tokens && mask_token_id != LLAMA_TOKEN_NULL) {
                while (i_batch_end[seq_id] > i_batch_beg[seq_id] &&
                       batch_in.token[i_batch_end[seq_id]] == mask_token_id) {
                    --i_batch_end[seq_id];
                }
            }
            const int32_t n_rows_in = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            if (prefill_tail > 0 && has_tokens && n_rows_in > prefill_tail) {
                bool contiguous = true;
                for (int32_t i = i_batch_beg[seq_id] + 1; i <= i_batch_end[seq_id]; ++i) {
                    contiguous = contiguous && batch_in.seq_id[i][0] == seq_id &&
                        (int64_t) batch_in.pos[i] == (int64_t) batch_in.pos[i - 1] + 1;
                }
                if (contiguous) {
                    // Injection rows are independent; retain the full visible window.
                    i_batch_beg[seq_id] = i_batch_end[seq_id] - prefill_tail + 1;
                    // A multi-batch prompt skips ahead of what the draft cache holds
                    // (e.g. 8191 -> 16256), and a batch must continue at seq_pos_max+1.
                    // Every cached cell is older than this tail, i.e. outside the
                    // window, so drop them and start the sequence over.
                    llama_memory_t mem_dft = llama_get_memory(ctx_dft);
                    const llama_pos p_max = llama_memory_seq_pos_max(mem_dft, seq_id);
                    if (p_max >= 0 && (llama_pos) batch_in.pos[i_batch_beg[seq_id]] > p_max + 1) {
                        llama_memory_seq_rm(mem_dft, seq_id, -1, -1);
                    }
                }
            }
            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;

            // an M-RoPE image pins all its rows to one position, so a windowed draft
            // cache cannot free cells for it - skip it, the draft can jump over the gap
            const bool pos_pinned = batch_in.pos[i_batch_beg[seq_id]] == batch_in.pos[i_batch_end[seq_id]];
            if (has_embeddings && n_rows > 1 && pos_pinned) {
                continue;
            }

            if (wp_spec_prefill_stats_enabled()) {
                SPC_INF("DFlash inject seq=%d input_rows=%d kept_rows=%d chunks=%d\n",
                        seq_id, n_rows_in, n_rows, 1 + (n_rows - 1) / n_ubatch);
            }

            // (c) MAD-LAB / WP_DSPARK_DEBUG: encoder/injection census.
            //
            // Reports how many context tokens get feature cells this call and over which
            // positions, plus the draft cache's state BEFORE the injection decode, plus
            // whether any of these positions was drafted by the previous block. The last
            // one is the "wrong-token features at committed positions" suspect: a position
            // the previous block MASK-drafted and the target then rejected must still be
            // injected with the TARGET's features, never left carrying draft-derived ones.
            if (wp_dspark_debug()) {
                const int32_t p_beg = batch_in.pos[i_batch_beg[seq_id]];
                const int32_t p_end = batch_in.pos[i_batch_end[seq_id]];

                int32_t   n_cells = -1, n_ge = -1, n_dup = -1;
                llama_pos p_min   = -1, p_max = -1;
                const bool ok = llama_dspark_kv_census(llama_get_memory(ctx_dft), seq_id,
                        p_beg, &n_cells, &n_ge, &n_dup, &p_min, &p_max);

                const int32_t b0 = dbg_blk_pos0[seq_id];
                const int32_t b1 = dbg_blk_pos1[seq_id];
                const bool overlaps_prev_block = (b0 >= 0) && (p_beg <= b1) && (p_end >= b0);

                SPC_INF("DBG inject seq=%d rows=%d pos=[%d,%d] | pre-inject cache: ok=%d "
                        "cells=%d pos=[%d,%d] at_or_above_%d=%d dup=%d | prev_block=[%d,%d] overlap=%d\n",
                        seq_id, n_rows, p_beg, p_end,
                        (int) ok, n_cells, (int) p_min, (int) p_max, p_beg, n_ge, n_dup,
                        b0, b1, (int) overlaps_prev_block);
            }

            for (int32_t offset = 0; offset < n_rows; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

                // DFLASH2_FAST: the chunk's context rows go to the engine K/V ring, read from the target's layer-input
                // device buffer (rows = target batch indices, the rows the host gather below reads). A written chunk skips
                // the ggml injection; DFLASH2_FAST_CHECK keeps it so both caches fill. A failure after a skipped chunk
                // leaves the ggml cache short, so the draft step stops drafting for the rest of the run (see draft()).
                if (dflash2_fast && !dflash2_fast_failed) {
                    std::vector<int32_t> d2_rows(n_chunk), d2_pos(n_chunk), d2_seq(n_chunk, (int32_t) seq_id);
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        d2_rows[i] = i_batch_beg[seq_id] + offset + i;
                        d2_pos[i]  = batch_in.pos[d2_rows[i]];
                    }
                    if (llama_dflash2_fast_context(ctx_dft, ctx_tgt, n_chunk, d2_rows.data(), d2_pos.data(), d2_seq.data())) {
                        if (!llama_dflash2_fast_check_enabled()) {
                            dflash2_ggml_kv_skipped = true;
                            continue;
                        }
                    } else {
                        dflash2_fast_failed = true;
                        LOG_WRN("%s: DFLASH2_FAST: context write failed (seq %d, pos %d); drafting stops on the engine path for this run\n",
                                __func__, (int) seq_id, (int) d2_pos[0]);
                    }
                }

                // MAD-LAB 2026-09-07 / upstream ggml-org#27310: gather this chunk's target
                // features, interleaved by extract layer. On the FUSED path they go
                // straight into batch_inject.embd and llama_decode() below runs
                // model.fc + output_norm_enc inside the draft graph -- one graph, no
                // llama_encode, no host round trip through the embd_nextn channel whose
                // row width and row ORDER are re-derived per graph. On the DS4 SPLIT path
                // (graph_dsv4) they are staged in features_buf and encoded separately,
                // exactly as before.
                // batched: append this chunk after the rows already gathered (flush when it would not fit)
                if (inj_batch && inj_n + n_chunk > n_ubatch && !inj_flush()) {
                    return false;
                }
                const int32_t base = inj_batch ? inj_n : 0;
                batch_inject.n_tokens = base + n_chunk;

                float * features = batch_inject.embd + (size_t) base * n_embd_enc;
                if (!fused_enc) {
                    features_buf.resize((size_t) n_chunk * n_embd_enc);
                    features = features_buf.data();
                }

                if (dev_path) {
                    // no host gather: the injection graph reads these rows of the target's layer input device buffer
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        inj_dev_rows.push_back(i_batch_beg[seq_id] + offset + i);
                    }
                } else {
                wp_spec_timers::scope tm_gather(wp_spec_timers::PH_INJECT_GATHER);
                for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                    const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                    if (!layer) {
                        GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                    }
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        // MAD-LAB: DSpark taps are collapsed per layer, like EAGLE3.
                        const int32_t n_embd_layer = n_embd_tgt;
                        float       * dst = features + (size_t) i * n_embd_enc + k * (size_t) n_embd_layer;
                        const float * src = layer + (size_t) (i_batch_beg[seq_id] + offset + i) * n_embd_layer;
                        std::memcpy(dst, src, (size_t) n_embd_layer * sizeof(float));
                    }
                }
                }

                // DSPARK_TAP_DUMP=<file>: append the raw tap rows of this chunk (same format on the fast and ggml paths)
                if (const char * dump_path = dev_path ? nullptr : std::getenv("DSPARK_TAP_DUMP")) {
                    if (FILE * fd = std::fopen(dump_path, "ab")) {
                        const int32_t hdr[5] = { (int32_t) seq_id, (int32_t) batch_in.pos[i_batch_beg[seq_id] + offset],
                                                 n_chunk, (int32_t) target_layer_ids_n, (int32_t) n_embd_tgt };
                        std::fwrite(hdr, sizeof(hdr), 1, fd);
                        std::fwrite(features, sizeof(float), (size_t) n_chunk * n_embd_enc, fd);
                        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                            const float * lp = features + (size_t) (n_chunk - 1) * n_embd_enc + (size_t) k * n_embd_tgt;
                            double nn = 0.0;
                            for (int32_t e = 0; e < n_embd_tgt; ++e) { nn += (double) lp[e] * lp[e]; }
                            fprintf(stderr, "DSPARK_TAP_DUMP pos0=%d n_chunk=%d tap=%d last_row_norm=%.4g\n",
                                    hdr[1], n_chunk, (int) target_layer_ids[k], std::sqrt(nn));
                        }
                        std::fclose(fd);
                    }
                }

                if (!fused_enc) {
                    // fuse extracted features through DFlash encoder
                    llama_batch enc_batch = {
                        /*.n_tokens =*/ n_chunk,
                        /*.token    =*/ nullptr,
                        /*.embd     =*/ features_buf.data(),
                        /*.pos      =*/ nullptr,
                        /*.n_seq_id =*/ nullptr,
                        /*.seq_id   =*/ nullptr,
                        /*.logits   =*/ nullptr,
                    };

                    const int32_t rc_enc = llama_encode(ctx_dft, enc_batch);
                    if (rc_enc != 0) {
                        LOG_ERR("%s: llama_encode(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                                __func__, rc_enc, (int) n_chunk, (int) offset);
                        return false;
                    }

                    const float * inp_g = llama_get_embeddings_nextn(ctx_dft);
                    GGML_ASSERT(inp_g && "DFlash encoder produced no output.");

                    // inject the DFlash decoder K/V cache at the tokens' target positions
                    std::memcpy(batch_inject.embd, inp_g, (size_t) n_chunk * n_embd_nextn * sizeof(float));
                    {
                        // WP_CAPTURE_DFLASH (read-only, gated): DFlash predictive hidden inp_g[i]
                        // (predicts pos+1) + target position. In the DFlash class process(). Off by default.
                        static const int s_cap_df = [](){ const char* e=std::getenv("WP_CAPTURE_DFLASH"); return (e&&e[0]=='1')?1:0; }();
                        if (s_cap_df) {
                            static FILE* s_df_fp = std::fopen("/home/kmbandy/wp_logs/accounting/dflash_capture.bin","wb");
                            if (s_df_fp) {
                                for (int32_t i = 0; i < n_chunk; ++i) {
                                    int32_t hdr[2] = { (int32_t) batch_in.pos[i_batch_beg[seq_id] + offset + i], (int32_t) n_embd_nextn };
                                    std::fwrite(hdr, sizeof(hdr), 1, s_df_fp);
                                    std::fwrite(inp_g + (size_t) i * n_embd_nextn, sizeof(float), (size_t) n_embd_nextn, s_df_fp);
                                }
                                std::fflush(s_df_fp);
                            }
                        }
                    }
                }

                for (int32_t i = 0; i < n_chunk; ++i) {
                    const llama_pos p = batch_in.pos[i_batch_beg[seq_id] + offset + i];
                    batch_inject.pos[base + i] = p;
                    if (inj_batch) {
                        if ((int32_t) inj_pos.size() < base + n_chunk) {
                            inj_pos.resize(base + n_chunk);
                        }
                        inj_pos[base + i] = p;
                    } else if (is_mrope) {
                        batch_inject.pos[1 * n_chunk + i] = p;
                        batch_inject.pos[2 * n_chunk + i] = p;
                        batch_inject.pos[3 * n_chunk + i] = 0;
                    }
                    batch_inject.n_seq_id[base + i]  = 1;
                    batch_inject.seq_id[base + i][0] = seq_id;
                    // rnn_hidden: export f_rnn for the last W rows: the verify window (anchor + n_max drafts)
                    // and, on prefill, the last prompt row. W <= n_max + 1 = the per-seq output limit.
                    batch_inject.logits[base + i]    = is_rnn_hidden &&
                        i_batch_beg[seq_id] + offset + i + std::min<int32_t>(block_size, this->params.n_max + 1) > i_batch_end[seq_id];
                }
                if (inj_batch) {
                    inj_n += n_chunk;
                    continue;
                }
                // WP_DSPARK_HASH_TRACE (2/4): the feature rows actually injected (post
                // gather, fused layout [n_chunk][n_embd_enc]) and the draft cache census.
                if (wp_dsph_on()) {
                    int32_t   n_cells = -1, n_ge = -1, n_dup = -1;
                    llama_pos p_min   = -1, p_max = -1;
                    const bool ok = llama_dspark_kv_census(llama_get_memory(ctx_dft), seq_id,
                            (int32_t) batch_inject.pos[0], &n_cells, &n_ge, &n_dup, &p_min, &p_max);
                    fprintf(stderr, "DSPH %" PRIu64 " inject seq=%d offset=%d n_chunk=%d n_embd_enc=%d fused=%d"
                            " pos=[%d,%d] feat_hash=%016" PRIx64 " | pre-decode cache ok=%d cells=%d pos=[%d,%d] dup=%d\n",
                            wp_dsph_next(), (int) seq_id, (int) offset, (int) n_chunk, (int) n_embd_enc, (int) fused_enc,
                            (int) batch_inject.pos[0], (int) batch_inject.pos[n_chunk - 1],
                            wp_dsph_hash(features, (size_t) n_chunk * n_embd_enc * sizeof(float)),
                            (int) ok, n_cells, (int) p_min, (int) p_max, n_dup);
                }
                static const bool s_inject_phase = [] { const char * e = std::getenv("WP_SPEC_PHASE"); return e && e[0] != '0'; }();
                const int64_t t_inj0 = s_inject_phase ? ggml_time_us() : 0;
                int32_t rc_dec = 0;
                {
                    wp_spec_timers::scope tm_inj(wp_spec_timers::PH_INJECT_DECODE);
                    rc_dec = inj_decode();
                }
                if (s_inject_phase) {
                    const int64_t t_inj1 = ggml_time_us();
                    llama_synchronize(ctx_dft);
                    SPC_INF("SPECPHASE inject_decode_us=%" PRId64 " sync_us=%" PRId64 " n_rows=%d offset=%d n_ubatch=%d\n",
                            t_inj1 - t_inj0, ggml_time_us() - t_inj1, (int) n_chunk, (int) offset, (int) n_ubatch);
                }
                if (rc_dec != 0) {
                    LOG_ERR("%s: llama_decode(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc_dec, (int) n_chunk, (int) offset);
                    return false;
                }

                if (is_rnn_hidden && !frnn_dev) {
                    auto & rows = frnn_rows[seq_id];
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        if (!batch_inject.logits[i]) {
                            continue;
                        }
                        const float * fr = llama_get_embeddings_ith(ctx_dft, i);
                        if (fr == nullptr) {
                            LOG_ERR("%s: no f_rnn row from the injection decode (seq=%d)\n", __func__, (int) seq_id);
                            return false;
                        }
                        rows[batch_inject.pos[i]].assign(fr, fr + n_embd_dec);
                    }
                    while (rows.size() > (size_t) 2 * block_size) {
                        rows.erase(rows.begin());
                    }
                    if (dspark_trace_on()) {
                        int32_t n_flag = 0;
                        for (int32_t i = 0; i < n_chunk; ++i) {
                            n_flag += batch_inject.logits[i] ? 1 : 0;
                        }
                        fprintf(stderr, "DSPARK_TRACE inject seq=%d rows=[%d,%d] n_chunk=%d n_frnn_rows=%d kept=%d\n",
                                (int) seq_id, (int) batch_in.pos[i_batch_beg[seq_id] + offset],
                                (int) batch_in.pos[i_batch_beg[seq_id] + offset + n_chunk - 1],
                                (int) n_chunk, (int) n_flag, (int) rows.size());
                    }
                }
            }
        }

        if (inj_batch && !inj_flush()) {
            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        common_batch_clear(batch);

        // build one batch holding every drafting sequence's noise block into a single decode)
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        if (common_speculative_capture_enabled()) {
            capture_n_embd = 0;
            for (auto & rows : capture_embd) {
                rows.clear();
            }
        }

        // DSPARK_NMAX_SOLO=<n>: when a single sequence drafts this step, its block uses min(n_max, n) drafts (single
        // stream measured best at n_max 3 vs 4 at np4: 116.8 vs 112.7 t/s; np4 itself stays best at 4)
        static const int32_t nmax_solo = [] { const char * e = std::getenv("DSPARK_NMAX_SOLO"); return e ? std::atoi(e) : 0; }();
        int32_t n_drafting = 0;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            n_drafting += dparams[seq_id].drafting ? 1 : 0;
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t solo_cap = dp.n_solo > 0 ? dp.n_solo : nmax_solo;
            const int32_t n_draft = (solo_cap > 0 && n_drafting == 1) ? std::min<int32_t>(params.n_max, solo_cap) : params.n_max;

            const int32_t n_block_tokens = n_draft + (is_dspark && sample_from_anchor ? 0 : 1);
            const int32_t const_shape_width = wp_ds4_const_shape_width();
            // Same +1 rule as n_block_tokens: anchor-first DSpark blocks are exactly
            // n_draft wide. A blanket width + 1 appended a stray mask token to every
            // anchor-first block, and the drafter attends non-causally, so that one
            // token changed every draft (DS4.1 acceptance 3.3 -> 1.4 tok/step).
            const int32_t n_shape_tokens = const_shape_width > 0
                ? const_shape_width + (is_dspark && sample_from_anchor ? 0 : 1)
                : n_block_tokens;
            GGML_ASSERT(n_block_tokens <= n_shape_tokens);
            i_block_beg[seq_id] = batch.n_tokens;
            n_block    [seq_id] = n_block_tokens;
            // MAD-LAB / WP_DSPARK_ANCHOR_ABLATE: normally anchor_id == dp.id_last.
            llama_token anchor_id = dp.id_last;
            if (wp_dspark_anchor_ablate() != 0) {
                anchor_id = wp_dspark_anchor_ablate();
                if (dbg_n_draft < 3) {
                    SPC_WRN("ANCHOR ABLATION ACTIVE: replacing id_last=%d with %d "
                            "(this run's acceptance numbers are a probe, not a measurement)\n",
                            dp.id_last, anchor_id);
                }
            }

            for (int32_t i = 0; i < n_block_tokens; ++i) {
                common_batch_add(batch, i == 0 ? anchor_id : mask_token_id, n + i, { seq_id }, !is_dflash2);
            }

            if (n_block_tokens < n_shape_tokens) {
                if (mask_token_id == LLAMA_TOKEN_NULL) {
                    GGML_ABORT("WP_DS4_CONST_SHAPE requires a vocabulary mask token for draft padding");
                }
                for (int32_t i = n_block_tokens; i < n_shape_tokens; ++i) {
                    common_batch_add(batch, mask_token_id, n + i, { seq_id }, !is_dflash2);
                }
            }

            // (a) MAD-LAB / WP_DSPARK_DEBUG: draft-cache census, BEFORE the block decode.
            //
            // This is the measurement that settles the stale-cell question. The drafter is
            // non-causal with no sliding window, so every resident cell of this sequence is
            // visible to every slot of the block regardless of position. Therefore:
            //   dup  == 0 and at_or_above_n == 0  -> cache is clean, pollution ruled OUT
            //   dup  >  0                         -> duplicate cells stacked on positions
            //   at_or_above_n > 0                 -> leftover cells from previous blocks
            // A clean cache here retires the hypothesis for good and explains the zero
            // delta from the seq_rm attempt: it was removing nothing.
            if (wp_dspark_debug()) {
                int32_t   n_cells = -1, n_ge = -1, n_dup = -1;
                llama_pos p_min   = -1, p_max = -1;
                const bool ok = llama_dspark_kv_census(llama_get_memory(ctx_dft), seq_id,
                        n, &n_cells, &n_ge, &n_dup, &p_min, &p_max);

                SPC_INF("DBG census seq=%d call=%d n_past=%d block=[%d,%d] | ok=%d cells=%d "
                        "pos=[%d,%d] at_or_above_%d=%d dup=%d | expect clean: cells==n_past, "
                        "at_or_above==0, dup==0\n",
                        seq_id, dbg_n_draft, n, n, n + n_block_tokens - 1,
                        (int) ok, n_cells, (int) p_min, (int) p_max, n, n_ge, n_dup);
            }

            dbg_blk_pos0[seq_id] = n;
            dbg_blk_pos1[seq_id] = n + n_block_tokens - 1;
        }

        if (batch.n_tokens == 0) {
            return;
        }

        // *** THE PREFETCH HINT THAT ACTUALLY BUYS LEAD TIME. ***
        //
        // dp.id_last is the last ACCEPTED token, so it is the first token of the
        // target's next verify batch -- ground truth, not a prediction. Its DS4
        // hash-layer experts (blocks 0..2) are needed by that verify pass, and
        // between here and there sits the ENTIRE draft decode below: on DSpark,
        // three NextN layers measured at ~12.6 ms each. That is ~38 ms of lead
        // against a ~5 ms cold expert read.
        //
        // Contrast with the post-draft hook further down, and with the per-ubatch
        // hint in llama_context::decode: both fire microseconds before the pass
        // that consumes them, so they cover the right experts with almost no time
        // to fetch them. The whole 2026-07 cross-layer attempt failed for exactly
        // this reason -- a sub-10 ms horizon cannot hide a 5 ms read, and a
        // predictor at 0.973 precision@rank-1 still lost at every width. LEAD
        // TIME, NOT PREDICTION QUALITY, IS THE VARIABLE.
        //
        // Before llama_decode, so no dispatch is in flight on these sockets.
        // Advisory: cannot throw, cannot block, ignores its own failures.
        {
            wp_spec_timers::scope tm_hint(wp_spec_timers::PH_DRAFT_HINT);
            std::vector<llama_token> known;
            known.reserve(n_seq + prev_draft_toks.size());
            size_t n_certain = 0;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_block_beg[seq_id] >= 0) {
                    known.push_back(dparams[seq_id].id_last);
                }
            }
            n_certain = known.size();

            // *** THE PREDICTED HALF, AND WHY IT IS HERE AND NOT BELOW. ***
            //
            // id_last above is ONE token of a verify batch that holds about six.
            // The other five are this block's drafted tokens -- ground truth for
            // the verify, known only when the decode below FINISHES, which is
            // microseconds before the pass that consumes them. So the ~38 ms of
            // lead this site owns is currently spent on 1 token in 6. DSpark
            // denoises the whole masked block in a single decode, so there is no
            // earlier moment at which this block's tokens exist -- no amount of
            // re-ordering fixes that.
            //
            // What DOES exist here, with the full window ahead of it, is the
            // PREVIOUS block's tokens. Consecutive tokens share ~2.4 of 6 experts
            // (lag-1 overlap 0.399 against a 0.023 chance baseline, measured
            // 2026-07-19 over 1200 token-steps), so they are a 17x-chance
            // predictor of this block's expert set with real lead time.
            //
            // This is a PREDICTION and it can be wrong -- unlike id_last, which
            // cannot. That is what mispredict counts, and it is why the
            // amplification gate has to be read before this is called a win. The
            // 2026-07 attempts failed on lead time, not on prediction quality;
            // this trades a little of the second for a lot of the first.
            // VOLUME IS A SEPARATE KNOB FROM SIGNAL. The first matrix run hinted
            // the WHOLE previous block: 1222 extra expert ids, which produced 76
            // FEWER used. Not a queueing problem -- spec_dropped was 0 and the
            // queue never exceeded 9 -- but a POOL one. With a lease every
            // speculative page holds a slot for its window, so extra hints and
            // lease occupancy multiply, and the marginal hint displaces a better
            // one already resident.
            //
            // Overlap also decays with distance (lag-1 0.399, lag-2 0.335, lag-3
            // 0.301 against 0.023 chance), so the nearest tokens carry most of
            // the signal and the tail carries most of the cost. WP_SPEC_PREDICT_N
            // takes the first N; 0 means all of them, which is the run above.
            //
            // SIGNAL, NOT JUST VOLUME. WP_SPEC_PREDICT_N cuts the tail by
            // POSITION, which is a proxy: it assumes token 3 is worth less than
            // token 1 because it is further away. The drafter already computed
            // the thing that proxy stands in for -- the acceptance confidence it
            // uses for its own conf_min truncation -- so carry it. Downstream,
            // an expert's confidence is the chance any token wanting it is real,
            // and WP_PREFETCH_CONF_MIN drops the rest. Without this the
            // predicted frame is the union of everything the block touched and
            // the only available cap truncates by expert id.
            std::vector<float> conf(known.size(), 1.0f);   // certain half: 1.0
            if (spec_predict_prev && !prev_draft_toks.empty()) {
                const size_t take = spec_predict_n > 0
                    ? std::min((size_t) spec_predict_n, prev_draft_toks.size())
                    : prev_draft_toks.size();
                known.insert(known.end(), prev_draft_toks.begin(),
                             prev_draft_toks.begin() + (ptrdiff_t) take);
                for (size_t i = 0; i < take; ++i) {
                    conf.push_back(i < prev_draft_conf.size() ? prev_draft_conf[i] : 1.0f);
                }
            }

            if (!known.empty()) {
                // n_certain = the id_last entries added first. Everything after
                // them came from the previous block and is a guess.
                llama_expert_prefetch_hint(this->params.ctx_tgt, known.data(),
                                           (int) known.size(), (int) n_certain,
                                           conf.data());
            }
        }

        // MAD-LAB: services mode -- gather the token embeddings on the TARGET.
        //
        // The draft graph consumes them as the embd half of this batch instead of doing
        // get_rows on a table it does not own. llm_graph_input_embd::set_input fills
        // `tokens` and `embd` from independent branches and llama_batch_allocr carries
        // both through, so the dual carry is well formed. The ids still have to be there:
        // the Markov head conditions on them, not on the embeddings.
        if (services_mode) {
            embd_buf.resize((size_t) batch.n_tokens * n_embd_dec);

            if (!llama_token_embed_gather(this->params.ctx_tgt, batch.token, batch.n_tokens, embd_buf.data())) {
                LOG_ERR("%s: token_embed_gather failed\n", __func__);
                return;
            }

            batch.embd = embd_buf.data();
        }

        // MAD-LAB / multi-sequence-safe: the constructor's hard n_ubatch >=
        // n_seq*n_shape_tokens check (see above) is what actually prevents
        // llama_kv_cache::init_batch()'s split_simple() from ever tearing this batch
        // mid-block, so there is nothing to re-check per call here anymore -- this is
        // just the debug-build tripwire confirming that invariant still holds should
        // this function's batch-sizing math ever drift out of sync with the
        // constructor's.
        assert(batch.n_tokens <= (int32_t) llama_n_ubatch(ctx_dft));

        // WP_DSPARK_HASH_TRACE (3/4): the draft block input, just before the draft decode.
        if (wp_dsph_on()) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_block_beg[seq_id] < 0) {
                    continue;
                }
                const int32_t b0 = i_block_beg[seq_id];
                const int32_t nb = n_block[seq_id];
                const uint64_t h_emb = batch.embd
                    ? wp_dsph_hash(batch.embd + (size_t) b0 * n_embd_dec, (size_t) nb * n_embd_dec * sizeof(float))
                    : 0;
                fprintf(stderr, "DSPH %" PRIu64 " draft_in seq=%d anchor=%d n_block_tokens=%d n_batch=%d"
                        " pos=[%d,%d] tok_hash=%016" PRIx64 " has_embd=%d embd_hash=%016" PRIx64 "\n",
                        wp_dsph_next(), (int) seq_id, (int) batch.token[b0], (int) nb, (int) batch.n_tokens,
                        (int) batch.pos[b0], (int) batch.pos[b0 + nb - 1],
                        wp_dsph_hash(batch.token + b0, (size_t) nb * sizeof(llama_token)),
                        (int) (batch.embd != nullptr), h_emb);
            }
        }

        // MAD-LAB: stochastic draft chain -- hand the graph its Gumbel noise for this decode.
        // Blocks are keyed by sequence id (the graph input maps them onto the ubatch order).
        // Requests that are not stochastic ride along with 1/T = 1 and zero noise, which is
        // exactly the greedy argmax chain.
        std::vector<char> seq_stochastic(n_seq, 0);
        bool noise_armed = false;
        std::unique_ptr<wp_spec_timers::scope> tm_noise(new wp_spec_timers::scope(wp_spec_timers::PH_DRAFT_NOISE));
        if (sampling_stochastic && !services_mode) {
            int32_t n_blocks_noise = 0;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_block_beg[seq_id] < 0) {
                    continue;
                }
                const auto & dp = dparams[seq_id];
                seq_stochastic[seq_id] = dp.dspark_q != nullptr && dp.dspark_temp > 0.0f;
                n_blocks_noise++;
            }
            const bool any_stochastic = std::any_of(seq_stochastic.begin(), seq_stochastic.end(), [](char c) { return c != 0; });
            if (any_stochastic && n_blocks_noise > 0 && batch.n_tokens % n_blocks_noise == 0) {
                const int64_t block_len = batch.n_tokens / n_blocks_noise;
                const size_t  per_block = (size_t) block_len * n_vocab_dft;
                noise_buf.assign(per_block * n_blocks_noise, 0.0f);
                inv_t_buf.assign(n_blocks_noise, 1.0f);
                noise_seq.assign(n_blocks_noise, 0);
                int32_t b = 0;
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_block_beg[seq_id] < 0) {
                        continue;
                    }
                    noise_seq[b] = seq_id;
                    if (seq_stochastic[seq_id]) {
                        inv_t_buf[b] = 1.0f / dparams[seq_id].dspark_temp;
                        wp_fill_gumbel(noise_buf.data() + per_block * b, per_block, dparams[seq_id].noise_seed);
                    }
                    b++;
                }
                llama_dspark_set_noise(ctx_dft, noise_buf.data(), inv_t_buf.data(), noise_seq.data(),
                                       n_vocab_dft, n_blocks_noise, block_len);
                noise_armed = true;
            } else {
                std::fill(seq_stochastic.begin(), seq_stochastic.end(), 0);
            }
        }

        // rnn_hidden: block b takes the f_rnn row of the b-th drafting sequence, at its last committed position
        if (is_rnn_hidden && frnn_dev) {
            frnn_seq.clear();
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_block_beg[seq_id] >= 0) {
                    frnn_seq.push_back(seq_id);
                }
            }
            const int64_t n_blk = (int64_t) frnn_seq.size();
            frnn_draft_idx.assign((size_t) n_blk, frnn_zero_slot);
            for (int64_t b = 0; b < n_blk; ++b) {
                const llama_seq_id seq_id = frnn_seq[b];
                const llama_pos    p_last = dparams[seq_id].pos0 - 1;
                const auto & m = frnn_slot[seq_id];
                auto it = m.upper_bound(p_last);
                trace_frnn_pos[seq_id] = -1;
                if (it != m.begin()) {
                    --it;
                    frnn_draft_idx[b] = it->second;
                    trace_frnn_pos[seq_id] = it->first;
                    if (it->first != p_last && !frnn_warned) {
                        LOG_WRN("%s: f_rnn row for position %d missing, using position %d\n", __func__, (int) p_last, (int) it->first);
                        frnn_warned = true;
                    }
                } else if (!frnn_warned) {
                    LOG_WRN("%s: no f_rnn row for seq %d (position %d): feeding zeros\n", __func__, (int) seq_id, (int) p_last);
                    frnn_warned = true;
                }
            }
            llama_dspark_set_frnn_ring_idx(ctx_dft, frnn_draft_idx.data(), n_blk);
        } else if (is_rnn_hidden) {
            frnn_seq.clear();
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_block_beg[seq_id] >= 0) {
                    frnn_seq.push_back(seq_id);
                }
            }
            const int64_t n_blk = (int64_t) frnn_seq.size();
            frnn_host.assign((size_t) n_blk * n_embd_dec, 0.0f);
            for (int64_t b = 0; b < n_blk; ++b) {
                const llama_seq_id seq_id = frnn_seq[b];
                const llama_pos    p_last = dparams[seq_id].pos0 - 1;
                const auto & rows = frnn_rows[seq_id];
                auto it = rows.upper_bound(p_last);
                trace_frnn_pos[seq_id] = -1;
                if (it != rows.begin()) {
                    --it;
                    std::memcpy(frnn_host.data() + (size_t) b * n_embd_dec, it->second.data(), (size_t) n_embd_dec * sizeof(float));
                    trace_frnn_pos[seq_id] = it->first;
                    if (it->first != p_last && !frnn_warned) {
                        LOG_WRN("%s: f_rnn row for position %d missing, using position %d\n", __func__, (int) p_last, (int) it->first);
                        frnn_warned = true;
                    }
                } else if (!frnn_warned) {
                    LOG_WRN("%s: no f_rnn row for seq %d (position %d): feeding zeros\n", __func__, (int) seq_id, (int) p_last);
                    frnn_warned = true;
                }
            }
            llama_dspark_set_frnn(ctx_dft, frnn_host.data(), frnn_seq.data(), n_embd_dec, n_blk);
        }

        // DFLASH2_FAST: the whole draft step (anchor embed, drafter layers, LM head, selector walk) on the engine kernels,
        // one call for every slot. Slot s is ring slot s, so the call always covers slots 0 .. n_seq-1: a non-drafting
        // slot rides along at its committed position, its block rows land past that position where the next context
        // write overwrites them. Anchor = the block's first batch row (dp.id_last), position = its batch position.
        const bool d2_check   = llama_dflash2_fast_check_enabled();
        bool d2_fast_ok       = false;
        bool d2_no_draft      = false;   // the ggml cache is short and the engine did not draft: no drafts this step
        const size_t d2_n = dflash2_fast ? (size_t) n_seq * NMASK_DFLASH2 : 0;
        std::vector<int32_t> d2_drafts(d2_n, 0);
        std::vector<float>   d2_prob(d2_n, 0.0f);
        if (dflash2_fast && !dflash2_fast_failed) {
            std::vector<int32_t> d2_anchor((size_t) n_seq, 0), d2_pos((size_t) n_seq, 0);
            for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                if (i_block_beg[s] >= 0) {
                    d2_anchor[s] = batch.token[i_block_beg[s]];
                    d2_pos[s]    = batch.pos[i_block_beg[s]];
                } else {
                    d2_pos[s] = std::max<int32_t>(0, dparams[s].pos0);
                }
            }
            // DFLASH2_FAST_COMPACT=1: the step computes only the drafting slots (i_block_beg >= 0); block b is ring slot
            // c_seq[b], and its drafts are scattered back to that slot's rows. Default: every slot is computed.
            static const bool d2_compact = [] { const char * e = std::getenv("DFLASH2_FAST_COMPACT"); return e != nullptr && std::atoi(e) != 0; }();
            // DFLASH2_FAST_COMPACT_CHECK=N: the first N compacted calls with a drafting slot also run the full step
            static const int32_t d2_compact_check_n = [] { const char * e = std::getenv("DFLASH2_FAST_COMPACT_CHECK"); return e != nullptr ? std::atoi(e) : 0; }();
            static int32_t d2_compact_check_done = 0;
            if (d2_compact) {
                std::vector<int32_t> c_anchor, c_pos, c_seq;
                for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                    if (i_block_beg[s] >= 0) {
                        c_anchor.push_back(d2_anchor[s]);
                        c_pos.push_back(d2_pos[s]);
                        c_seq.push_back((int32_t) s);
                    }
                }
                const int32_t n_c = (int32_t) c_seq.size();
                if (n_c == 0) {
                    d2_fast_ok = true;   // no slot drafts: nothing to compute
                } else {
                    std::vector<int32_t> c_drafts((size_t) n_c * NMASK_DFLASH2, 0);
                    std::vector<float>   c_prob  ((size_t) n_c * NMASK_DFLASH2, 0.0f);
                    d2_fast_ok = llama_dflash2_fast_draft(ctx_dft, params.ctx_tgt, n_c, c_anchor.data(), c_pos.data(),
                                                          c_drafts.data(), c_prob.data(), c_seq.data());
                    for (int32_t b = 0; d2_fast_ok && b < n_c; ++b) {
                        const size_t dst = (size_t) c_seq[b] * NMASK_DFLASH2;
                        for (int32_t i = 0; i < NMASK_DFLASH2; ++i) {
                            d2_drafts[dst + i] = c_drafts[(size_t) b * NMASK_DFLASH2 + i];
                            d2_prob  [dst + i] = c_prob  [(size_t) b * NMASK_DFLASH2 + i];
                        }
                    }
                    // check: the full step runs after the compacted one and its drafts are the ones used
                    if (d2_fast_ok && d2_compact_check_done < d2_compact_check_n) {
                        ++d2_compact_check_done;
                        d2_fast_ok = llama_dflash2_fast_draft(ctx_dft, params.ctx_tgt, n_seq, d2_anchor.data(), d2_pos.data(),
                                                              d2_drafts.data(), d2_prob.data());
                        if (d2_fast_ok) {
                            dflash2_compact_check_log(n_c, c_seq.data(), c_drafts.data(), c_prob.data(),
                                                      d2_drafts.data(), d2_prob.data());
                        }
                    }
                }
            } else {
                d2_fast_ok = llama_dflash2_fast_draft(ctx_dft, params.ctx_tgt, n_seq, d2_anchor.data(), d2_pos.data(),
                                                      d2_drafts.data(), d2_prob.data());
            }
            if (!d2_fast_ok) {
                // a failed engine step is not retried: with check off the ggml cache may be short (see the context hook)
                dflash2_fast_failed = true;
                LOG_WRN("%s: DFLASH2_FAST: draft step failed; drafting stops on the engine path for this run\n", __func__);
            }
        }
        d2_no_draft = dflash2_ggml_kv_skipped && !d2_check && !d2_fast_ok;
        const bool d2_fast_only = d2_fast_ok && !d2_check;
        dflash2_check_acc d2_stats;
        d2_stats.slots = n_seq;

        // decode all sequence's noise block in a single batch
        tm_noise.reset();
        if (trace_hidden) {
            llama_set_embeddings_layer_inp(ctx_dft, 1, true);
        }
        // DSPARK_GPU_ARGMAX: greedy rows are read from the graph's argmax ids. Only on the plain greedy branch below:
        // no stochastic noise, and no DSPARK_ADAPT / debug / hash-trace probe that reads the logits rows.
        const bool gpu_argmax_step = is_rnn_hidden && dspark_gpu_argmax_env() && !sampling_stochastic && !services_mode && !sample_from_anchor &&
                !common_spec_adapt_get().on && !wp_dspark_debug() && !wp_dsph_on() && !common_speculative_capture_enabled();
        // DSPARK_FAST=1: the draft step on the engine kernels (block layers, head, Markov chain) replaces the draft decode.
        // DSPARK_FAST_CHECK=1: the ggml decode runs too, its ids are used, and the first differing row is logged.
        // Runs before the decode: it reads committed cells and the f_rnn ring, which the block decode does not change.
        std::vector<int32_t> fast_ids;
        std::vector<float>   fast_margin;
        bool fast_ok = false;
        if (gpu_argmax_step && frnn_dev && proxy_conf_thr <= 0.0f && llama_dspark_fast_enabled()) {
            const int32_t n_blk_f = (int32_t) frnn_seq.size();
            const int32_t W_f     = n_blk_f > 0 ? (int32_t) (batch.n_tokens / n_blk_f) : 0;
            bool shape_ok = n_blk_f > 0 && W_f > 0 && W_f * n_blk_f == batch.n_tokens &&
                            (int32_t) frnn_draft_idx.size() == n_blk_f;
            for (int32_t b = 0; shape_ok && b < n_blk_f; ++b) {
                shape_ok = i_block_beg[frnn_seq[b]] == b * W_f && n_block[frnn_seq[b]] == W_f;
            }
            if (shape_ok) {
                std::vector<int32_t>      anchors(n_blk_f);
                std::vector<llama_seq_id> seqs(n_blk_f);
                std::vector<llama_pos>    n_ctx(n_blk_f);
                for (int32_t b = 0; b < n_blk_f; ++b) {
                    seqs[b]    = frnn_seq[b];
                    anchors[b] = batch.token[b * W_f];
                    n_ctx[b]   = dparams[seqs[b]].pos0;
                }
                fast_ids.assign(batch.n_tokens, 0);
                fast_margin.assign(batch.n_tokens, 0.0f);
                llama_dspark_fast_step fst;
                fst.n_blk      = n_blk_f;
                fst.W          = W_f;
                fst.anchors    = anchors.data();
                fst.pos        = batch.pos;
                fst.seq        = seqs.data();
                fst.n_ctx      = n_ctx.data();
                fst.ring_idx   = frnn_draft_idx.data();
                fst.out_ids    = fast_ids.data();
                fst.out_margin = fast_margin.data();
                fast_ok = llama_dspark_fast_draft(ctx_dft, params.ctx_tgt, fst);
            }
        }
        const bool fast_only = fast_ok && !llama_dspark_fast_check_enabled();

        // ml8_4_kv drafter cache: the ggml draft cannot attend over it, so a step the fast path did not take gets no draft
        const bool drafter_ml8 = params.cache_type_k == GGML_TYPE_TURBO4_FP8_BS256 || params.cache_type_v == GGML_TYPE_TURBO4_FP8_BS256;
        if (!fast_ok && drafter_ml8) {
            static bool warned = false;
            if (!warned) {
                warned = true;
                LOG_WRN("DSpark: fast draft unavailable with an ml8_4_kv drafter cache, no draft this step\n");
            }
            if (noise_armed) {
                llama_dspark_set_noise(ctx_dft, nullptr, nullptr, nullptr, 0, 0, 0);
            }
            batch.embd = nullptr;
            for (auto & dp : dparams) {
                if (dp.drafting && dp.result) {
                    dp.result->clear();
                }
                if (dp.drafting && dp.result_q) {
                    dp.result_q->clear();
                }
            }
            return;
        }

        if (d2_no_draft) {
            // DFLASH2_FAST skipped the ggml context rows and the engine did not draft: no drafts this step
            static bool d2_warned = false;
            if (!d2_warned) {
                d2_warned = true;
                LOG_WRN("%s: DFLASH2_FAST: engine draft unavailable after skipped context rows, no drafts for this run\n", __func__);
            }
            if (noise_armed) {
                llama_dspark_set_noise(ctx_dft, nullptr, nullptr, nullptr, 0, 0, 0);
            }
            batch.embd = nullptr;
            for (auto & dp : dparams) {
                if (dp.drafting && dp.result) {
                    dp.result->clear();
                }
                if (dp.drafting && dp.result_q) {
                    dp.result_q->clear();
                }
            }
            return;
        }

        int ret = 0;
        if (!fast_only && !d2_fast_only) {
            wp_spec_timers::scope tm_dec(wp_spec_timers::PH_DRAFT_DECODE);
            ret = dspark_drafter_decode(ctx_dft, batch);
        }

        if (noise_armed) {
            // the graph input flags whether it really consumed the noise; never trust a stochastic
            // draft the graph did not sample (shape mismatch), fall back to greedy for the round
            if (!llama_dspark_noise_applied(ctx_dft)) {
                std::fill(seq_stochastic.begin(), seq_stochastic.end(), 0);
                SPC_WRN("%s", "stochastic draft noise was not applied by the graph; this round is greedy\n");
            }
            llama_dspark_set_noise(ctx_dft, nullptr, nullptr, nullptr, 0, 0, 0);
        }

        // Detach before any path can free the batch: llama_batch_free() frees ->embd,
        // and this buffer is owned by embd_buf.
        batch.embd = nullptr;

        // MAD-LAB / multi-sequence-safe: fold in whatever the graph build(s) inside that
        // llama_decode() just tallied. is_dspark is the only type that ever wires up the
        // Markov head, so this stays 0 for every other impl; polled unconditionally
        // (regardless of `ret`) since the counter reflects graph construction, not decode
        // success.
        if (is_dspark) {
            n_markov_ragged_skipped += (size_t) llama_dspark_markov_ragged_skipped_fetch_reset();
        }

        if (ret != 0) {
            LOG_WRN("%s: llama_decode returned %d\n", __func__, ret);
            return;
        }

        if (gpu_argmax_step) {
            // llama_get_argmax_ith() reads host memory filled by an async copy: wait for the draft decode
            llama_synchronize(ctx_dft);
            if (proxy_conf_thr > 0.0f) {
                dspark_conf_host.resize((size_t) batch.n_tokens);
                llama_get_dspark_conf(ctx_dft, dspark_conf_host.data(), batch.n_tokens);
            }
        }

        // MAD-LAB: services mode -- finish the step the draft graph could not.
        //
        // Graph A stopped after output_norm and exported the hidden state on the ordinary
        // embeddings path. Project it through the TARGET's head -- into our OWN buffer, so
        // the target's verification logits are left exactly as the spec loop expects them
        // -- then replay the Markov head on the draft. That writes the biased logits into
        // ctx_dft's own logits buffer, so every sampler call below is unchanged.
        //
        // One projection per draft step, not one per block position: the head is a single
        // batched mul_mat and the Markov chain conditions only on the sidecar's own w1/w2.
        if (services_mode) {
            const int32_t n_tok = batch.n_tokens;

            int32_t n_blocks_drafting = 0;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_block_beg[seq_id] >= 0) {
                    n_blocks_drafting++;
                }
            }

            // The decoder exported the post-output_norm hidden state on the nextn channel
            // (see src/models/dflash.cpp). Those rows are n_embd_nextn wide, which equals
            // n_embd_dec only when hc_mult == 1; compact to a tight [n_tok][n_embd_dec]
            // block, which is what both services below expect.
            const float * nextn = llama_get_embeddings_nextn(ctx_dft);
            if (nextn == nullptr) {
                LOG_ERR("%s: draft exported no hidden state on the nextn channel\n", __func__);
                return;
            }

            hidden_buf.resize((size_t) n_tok * n_embd_dec);
            for (int32_t i = 0; i < n_tok; ++i) {
                std::memcpy(hidden_buf.data() + (size_t) i * n_embd_dec,
                            nextn              + (size_t) i * n_embd_nextn,
                            (size_t) n_embd_dec * sizeof(float));
            }

            const float * hidden = hidden_buf.data();

            base_buf.resize((size_t) n_tok * n_vocab_dft);
            if (!llama_output_project_to(this->params.ctx_tgt, hidden, n_tok, base_buf.data())) {
                LOG_ERR("%s: output_project_to(ctx_tgt) failed\n", __func__);
                return;
            }

            conf_buf.assign(n_tok, 1.0f);
            if (!llama_dspark_markov_head(ctx_dft, base_buf.data(), batch.token, hidden,
                        n_tok, n_blocks_drafting, conf_buf.data())) {
                LOG_ERR("%s: dspark_markov_head(ctx_dft) failed\n", __func__);
                return;
            }
        }

        if (common_speculative_capture_enabled()) {
            capture_n_embd = n_embd_dec;
        }
        const float * capture_rows = capture_n_embd > 0 ? llama_get_embeddings_layer_inp(ctx_dft, 0) : nullptr;

        // Parallel to each sequence's `result`: how likely the drafter thinks
        // each token it just proposed is. Carried to the next draft() for the
        // predicted half of the prefetch hint.
        std::vector<std::vector<float>> draft_conf(n_seq);
        std::vector<std::vector<float>> draft_conf_all(n_seq);

        // DSPARK_PROXY_CONF_UNIFORM: one draft length for every drafting slot, the largest per-slot cut, capped by
        // DSPARK_PROXY_CONF_TMAX rows or the 16/32 verify-row bucket the uncut step fits. Every slot keeps what its own cut kept.
        int32_t proxy_L = -1;
        if (proxy_conf_thr > 0.0f && gpu_argmax_step && proxy_uniform) {
            const int32_t i_cut_beg = sample_from_anchor ? 0 : 1;
            int32_t L_max = 0, n_drafting = 0, rows_uncut = 0;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_block_beg[seq_id] < 0) {
                    continue;
                }
                const int32_t beg = i_block_beg[seq_id];
                const int32_t N   = n_block[seq_id];
                int32_t k = 0; // tokens the per-slot cut would keep
                for (int32_t i = i_cut_beg; i < N; ++i) {
                    if (k >= proxy_conf_min && dspark_conf_host[(size_t) (beg + i)] < proxy_conf_thr) {
                        break;
                    }
                    ++k;
                }
                L_max = std::max(L_max, k);
                n_drafting++;
                rows_uncut += N;
            }
            int32_t rows_cap = proxy_tmax;
            if (rows_cap <= 0 && rows_uncut > 0) {
                rows_cap = rows_uncut <= 16 ? 16 : rows_uncut <= 32 ? 32 : 0;
            }
            if (rows_cap > 0 && n_drafting > 0) {
                L_max = std::min(L_max, std::max(0, rows_cap / n_drafting - 1));
            }
            proxy_L = L_max;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // WP_DSPARK_HASH_TRACE (4/4a): logits rows the sampler reads, per block position
            // (llama_get_logits_ith synchronizes ctx_dft, so the data is valid), plus the
            // services-mode hidden/base rows that feed them.
            if (wp_dsph_on() && !is_dflash2) {
                for (int32_t i = 0; i < n_block_tokens; ++i) {
                    const int32_t idx = beg + i;
                    const float * lg = llama_get_logits_ith(ctx_dft, idx);
                    fprintf(stderr, "DSPH %" PRIu64 " draft_logits seq=%d i=%d idx=%d logits_hash=%016" PRIx64,
                            wp_dsph_next(), (int) seq_id, (int) i, (int) idx,
                            lg ? wp_dsph_hash(lg, (size_t) n_vocab_dft * sizeof(float)) : 0);
                    if (services_mode && (size_t) (idx + 1) * n_embd_dec <= hidden_buf.size()) {
                        fprintf(stderr, " hidden_hash=%016" PRIx64,
                                wp_dsph_hash(hidden_buf.data() + (size_t) idx * n_embd_dec, (size_t) n_embd_dec * sizeof(float)));
                    }
                    fprintf(stderr, "\n");
                }
            }

            // (b) MAD-LAB / WP_DSPARK_DEBUG: per-slot dump, first few draft calls only.
            //
            // THE decisive distinction we do not currently have: do deep slots emit
            // plausible-but-wrong continuations (a QUALITY problem -- the head is working,
            // it just is not good enough) or degenerate output (a CORRUPTION problem --
            // repeats of slot 0, the MASK id itself, punctuation/byte junk, or a near-flat
            // top-1/top-2 gap)? Read the top-3 and the logit gap, not just the argmax.
            //
            // Read-only: uses llama_get_logits_ith directly and never touches the sampler,
            // so the tokens actually drafted below are unaffected.
            if (wp_dspark_debug() && dbg_n_draft < 3) {
                // Anchor identity, so the log shows WHICH committed token each call was
                // conditioned on. If call N+1's proposals repeat call N's at the same
                // absolute positions while THIS line changes, the anchor is being ignored.
                SPC_INF("DBG anchor seq=%d call=%d n_past=%d id_last=%d '%s'\n",
                        seq_id, dbg_n_draft, (int) dp.pos0, dp.id_last,
                        common_token_to_piece(ctx_dft, dp.id_last).c_str());

                const float * conf_dbg = services_mode
                    ? (conf_buf.empty() ? nullptr : conf_buf.data())
                    : (is_rnn_hidden ? nullptr : llama_get_embeddings_nextn(ctx_dft));
                const size_t conf_stride_dbg = services_mode ? 1 : (size_t) n_embd_nextn;

                for (int32_t i = 0; i < n_block_tokens; ++i) {
                    const int32_t idx = beg + i;

                    const float * lg = llama_get_logits_ith(ctx_dft, idx);
                    if (lg == nullptr) {
                        SPC_INF("DBG slot seq=%d call=%d i=%d: no logits\n", seq_id, dbg_n_draft, i);
                        continue;
                    }

                    // -FLT_MAX rather than -INFINITY: no <cmath> dependency needed here,
                    // and it seeds the top-3 scan identically for any real logit.
                    int32_t t[3] = { -1, -1, -1 };
                    float   v[3] = { -3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f };
                    for (int32_t k = 0; k < n_vocab_dft; ++k) {
                        const float x = lg[k];
                        if (x > v[0]) { v[2]=v[1]; t[2]=t[1]; v[1]=v[0]; t[1]=t[0]; v[0]=x; t[0]=k; }
                        else if (x > v[1]) { v[2]=v[1]; t[2]=t[1]; v[1]=x; t[1]=k; }
                        else if (x > v[2]) { v[2]=x; t[2]=k; }
                    }

                    const float c = conf_dbg ? conf_dbg[(size_t) idx * conf_stride_dbg] : -1.0f;

                    // raw-vs-resolved discriminator for the pos>=2 exact-zero readout:
                    // the raw pointer indexes by batch position; _ith resolves through the
                    // output-row map. Disagreement = layout bug; agreement on 0 = the graph
                    // never wrote the row.
                    float c_ith = -1.0f;
                    if (!services_mode && !is_rnn_hidden) {
                        const float * row_ith = llama_get_embeddings_nextn_ith(ctx_dft, idx);
                        if (row_ith != nullptr) {
                            c_ith = row_ith[0];
                        }
                    }
                    SPC_INF("DBG confrow seq=%d i=%d raw=%.3e ith=%.3e\n", seq_id, i, c, c_ith);

                    SPC_INF("DBG slot seq=%d call=%d i=%d pos=%d conf=%.3e gap=%.3f | "
                            "top1=%6d (%8.3f) '%s' | top2=%6d (%8.3f) '%s' | top3=%6d (%8.3f) '%s'%s\n",
                            seq_id, dbg_n_draft, i, (int) dp.pos0 + i, c, v[0] - v[1],
                            t[0], v[0], common_token_to_piece(ctx_dft, t[0]).c_str(),
                            t[1], v[1], common_token_to_piece(ctx_dft, t[1]).c_str(),
                            t[2], v[2], common_token_to_piece(ctx_dft, t[2]).c_str(),
                            t[0] == mask_token_id ? "  <<< ARGMAX IS THE MASK TOKEN" : "");
                }
            }

            // WP_HINT_TRACE: per-slot drafted token (-1 = not drafted) and raw confidence.
            const bool trace_draft_rec = is_dspark && llama_hint_trace_enabled(this->params.ctx_tgt);
            std::vector<int32_t> slot_tok;
            std::vector<float>   slot_conf;
            if (trace_draft_rec) {
                slot_tok.assign((size_t) n_block_tokens, -1);
                slot_conf.assign((size_t) n_block_tokens, 1.0f);
            }

            if (d2_fast_ok && !d2_check) {
                // DFLASH2_FAST: the engine's greedy drafts (block rows 1 .. n_take), the lattice walk is skipped
                result.clear();
                if (dp.result_conf) {
                    dp.result_conf->clear();
                }
                const int32_t n_take = std::min<int32_t>(NMASK_DFLASH2, n_block[seq_id] - 1);
                for (int32_t i = 0; i < n_take; ++i) {
                    result.push_back((llama_token) d2_drafts[(size_t) seq_id * NMASK_DFLASH2 + i]);
                    if (dp.result_conf) {
                        dp.result_conf->push_back(d2_prob[(size_t) seq_id * NMASK_DFLASH2 + i]);
                    }
                }
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                    if (dp.result_conf) {
                        dp.result_conf->clear();
                    }
                }
                continue;
            }

            if (is_dflash2 || is_lilicorr) {
                // Both DFlash and LiliCorr greedily walk the candidate lattice.
                const float * lattice = nullptr;
                {
                    wp_spec_timers::scope tm_lat(wp_spec_timers::PH_DRAFT_LATTICE);
                    lattice = llama_get_embeddings_nextn(ctx_dft);
                }
                GGML_ASSERT(lattice && "DFlash2 selector produced no lattice");
                wp_spec_timers::scope tm_sel(wp_spec_timers::PH_DRAFT_SELECT);

                // DFlash2 can instead sample each step and hand q to the verifier for rejection sampling
                const bool sample = is_dflash2 && params.probabilistic && dp.result_q;

                // greedy keeps temperature 1, sampling uses the target's
                const float temp = sample ? dp.temp : 1.0f;

                if (sample && dflash2_seed[seq_id] != dp.seed) {
                    dflash2_seed[seq_id] = dp.seed;
                    // the default seed means random; mixed so it differs from the target's, as in spec_retune
                    dflash2_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
                }

                std::vector<float>   probs;
                std::vector<int32_t> sorted_idx;

                int32_t predecessor = 0;
                for (int32_t i = 1; i < (is_dflash2 ? n_block_tokens : params.n_max + 1); ++i) {
                    const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                    const int32_t top_k = is_dflash2 ? selector_top_k : lilicorr_top_k;
                    const float * scores = row + top_k + (size_t) predecessor * top_k;

                    predecessor = (int32_t) std::distance(scores,
                            std::max_element(scores, scores + top_k));
                    if (params.p_min > 0.0f || sample) {
                        // softmax(scores / temp) at the argmax, i.e. 1 / sum(exp((s_k - s_max) / temp))
                        probs.resize(top_k);
                        float sum = 0.0f;
                        for (int32_t k = 0; k < top_k; ++k) {
                            probs[k] = std::exp((scores[k] - scores[predecessor]) / temp);
                            sum += probs[k];
                        }
                        if (1.0f / sum < params.p_min) {
                            break;
                        }
                        for (int32_t k = 0; k < top_k; ++k) {
                            probs[k] /= sum;
                        }
                    }
                    if (sample) {
                        // ggml_top_k leaves candidates unordered, so walk them by token id to keep a seed's draft stable
                        sorted_idx.resize(top_k);
                        for (int32_t k = 0; k < top_k; ++k) {
                            sorted_idx[k] = k;
                        }
                        std::sort(sorted_idx.begin(), sorted_idx.end(), [row](int32_t a, int32_t b) { return row[a] < row[b]; });

                        // a round-off overshoot keeps the argmax, which has q > 0
                        double u = std::uniform_real_distribution<double>(0.0, 1.0)(dflash2_rng[seq_id]);
                        for (const int32_t k : sorted_idx) {
                            u -= probs[k];
                            if (u < 0.0) {
                                predecessor = k;
                                break;
                            }
                        }

                        auto & q = dp.result_q->emplace_back();
                        q.reserve(top_k);
                        for (int32_t k = 0; k < top_k; ++k) {
                            q.push_back({ (llama_token) row[k], scores[k], probs[k] });
                        }
                    }
                    result.push_back((llama_token) row[predecessor]);
                }

                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                    if (sample) {
                        dp.result_q->clear();
                    }
                }
                if (d2_fast_ok && d2_check) {
                    // DFLASH2_FAST_CHECK: engine drafts vs this ggml walk (ggml drafts are the ones used)
                    const int32_t n_take = std::min<int32_t>(NMASK_DFLASH2, n_block[seq_id] - 1);
                    bool in_prefix = true;
                    for (int32_t i = 0; i < n_take; ++i) {
                        const bool same = i < (int32_t) result.size() &&
                                          result[i] == (llama_token) d2_drafts[(size_t) seq_id * NMASK_DFLASH2 + i];
                        d2_stats.positions++;
                        if (same) {
                            d2_stats.agree++;
                            if (in_prefix) {
                                d2_stats.prefix++;
                            }
                        } else {
                            in_prefix = false;
                        }
                    }
                }
                continue;
            }

            if (is_dspark) {
                // DSpark predicts the next token from position 0 and optionally truncates
                // at the first position below the confidence threshold.
                // MAD-LAB: in services mode the Markov head ran out-of-graph, so its
                // confidences are in conf_buf -- one float per token -- instead of being
                // broadcast across the n_embd_out-wide nextn embeddings buffer. Carry the
                // stride explicitly rather than assuming either layout.
                // Resolved UNCONDITIONALLY now: conf_min decides whether to
                // TRUNCATE the block, but the prefetch hint wants the per-token
                // confidence either way. The gate below stays keyed on conf_min
                // so behaviour with the gate off is unchanged.
                const float * conf        = services_mode
                    ? (conf_buf.empty() ? nullptr : conf_buf.data())
                    : (is_rnn_hidden ? nullptr : llama_get_embeddings_nextn(ctx_dft));

                // MAD-LAB 2026-08-21: in-graph rows MUST be read through the
                // output-row map. The raw pointer indexes by batch position, but the
                // masked nextn buffer's row order is the OUTPUT order — for this
                // batch shape rows 2+ land elsewhere and the raw read returned
                // literal unwritten 0.0f, silently truncating every draft at
                // length 2 regardless of floor (verified raw=0.000e+00 vs
                // ith=~1.0 on-rig). services_mode conf_buf is per-token dense and
                // keeps the direct read.
                const auto conf_row = [&](int32_t idx) -> float {
                    if (services_mode) {
                        return conf[idx];
                    }
                    const float * row = llama_get_embeddings_nextn_ith(ctx_dft, idx);
                    return row != nullptr ? row[0] : 1.0f;
                };

                // MAD-LAB: per-token mode treats a decreasing head score as a
                // survival score and gates on its conditional ratio.
                const auto gate_conf_at = [&](int32_t i) {
                    const int32_t idx = beg + i;
                    const float raw_conf = conf ? conf_row(idx) : 1.0f;
                    if (params.conf_mode != COMMON_SPECULATIVE_DRAFT_CONF_MODE_PER_TOKEN || i == 0 || !conf) {
                        return raw_conf;
                    }
                    const float prev_conf = conf ? conf_row(idx - 1) : 1.0f;
                    return std::min(1.0f, raw_conf / std::max(prev_conf, 1.0e-6f));
                };

                // bonus-anchor drafts read the mask positions only (upstream #26958)
                const int32_t i_draft_beg = sample_from_anchor ? 0 : 1;

                if (collect_conf_stats) {
                    for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                        draft_conf_all[seq_id].push_back(gate_conf_at(i));
                    }
                }

                if (trace_draft_rec && conf) {
                    for (int32_t i = 0; i < n_block_tokens; ++i) {
                        slot_conf[(size_t) i] = conf_row(beg + i);
                    }
                }

                float prefix_prod = 1.0f;
                common_spec_adapt_get().clear_p(seq_id); // DSPARK_ADAPT: p[] stays aligned with result[]

                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    const int32_t idx = beg + i;

                    // DSPARK_PROXY_CONF: the graph's argmax probability is the position's confidence (ids path only)
                    const bool  proxy_on  = proxy_conf_thr > 0.0f && gpu_argmax_step;
                    const float proxy_p   = proxy_on ? (idx < (int32_t) dspark_conf_host.size() ? dspark_conf_host[(size_t) idx] : -1.0f) : 1.0f;
                    if (proxy_on && proxy_p < 0.0f) {
                        LOG_ERR("%s: DSPARK_PROXY_CONF: no probability for draft row %d (seq %d)\n", __func__, idx, (int) seq_id);
                        return;
                    }
                    const float raw_conf = proxy_on ? proxy_p : (conf ? conf_row(idx) : 1.0f);
                    const float gate_conf = gate_conf_at(i);

                    // MAD-LAB: chain mode keeps the legacy ungated first position;
                    // per-token mode applies the floor to every predicted position.
                    const bool gate_position = params.conf_mode == COMMON_SPECULATIVE_DRAFT_CONF_MODE_PER_TOKEN || i > 0;

                    // MAD-LAB: prefix mode drafts position i only if the whole prefix survives,
                    // prod_{j<=i} c_j >= conf_prefix_min. The product starts at the first drafted
                    // position and also gates it (a lone c_0 below T drafts nothing); a position
                    // that stops the loop here is not drafted, so nothing needs rolling back.
                    // Without a confidence row there is nothing to gate on, as in the other modes.
                    if (params.conf_mode == COMMON_SPECULATIVE_DRAFT_CONF_MODE_PREFIX) {
                        prefix_prod *= raw_conf;
                        if (conf && prefix_prod < params.conf_prefix_min) {
                            break;
                        }
                    } else if (gate_position && conf && params.conf_min > 0.0f && gate_conf < params.conf_min) {
                        break;
                    }

                    // DSPARK_PROXY_CONF cut: the chain conditions on earlier ids only, so cutting here changes nothing before it
                    if (proxy_on && (proxy_L >= 0
                                ? (int32_t) result.size() >= proxy_L
                                : ((int32_t) result.size() >= proxy_conf_min && proxy_p < proxy_conf_thr))) {
                        break;
                    }

                    llama_token id = LLAMA_TOKEN_NULL;
                    float trace_p = -1.0f; // top-1 prob, only known on the greedy sampler path

                    if (seq_stochastic[seq_id]) {
                        // MAD-LAB: the token the graph's Gumbel-max chain actually picked (column 1 of
                        // the nextn row) -- the very token the next Markov position was conditioned on.
                        // q_i = softmax(draft logits / T) is kept for the verifier.
                        const float * row    = llama_get_embeddings_nextn_ith(ctx_dft, idx);
                        const float * logits = llama_get_logits_ith(ctx_dft, idx);
                        const float   tokf   = row != nullptr ? row[1] : -1.0f;
                        if (logits == nullptr || !(tokf >= 0.0f && tokf < (float) n_vocab_dft)) {
                            // cannot trust this block: end the stochastic draft here (a prefix stays valid)
                            break;
                        }
                        id = (llama_token) tokf;
                        auto & q = *dp.dspark_q;
                        if (q.n_vocab == 0) {
                            q.temp    = dp.dspark_temp;
                            q.n_vocab = n_vocab_dft;
                        }
                        if (q.logits.empty() && wp_dspark_q_precompute()) {
                            // no realloc once the worker owns the pointer; at most n_block_tokens rows
                            q.logits.reserve((size_t) n_block_tokens * (size_t) n_vocab_dft);
                        }
                        q.logits.insert(q.logits.end(), logits, logits + n_vocab_dft);
                    } else if (gpu_argmax_step && fast_ok) {
                        // DSPARK_FAST: the engine draft step's greedy ids, same row layout as llama_get_argmax_ith.
                        // DSPARK_FAST_CHECK also reads the ggml id and logs the first differing row with the margin.
                        id = (llama_token) fast_ids[idx];
                        if (llama_dspark_fast_check_enabled()) {
                            const llama_token g = llama_get_argmax_ith(ctx_dft, idx);
                            if (g != id) {
                                static int n_fast_logged = 0;
                                if (n_fast_logged++ < 200) {
                                    LOG_WRN("DSPARK_FAST_CHECK: row %d ggml %d fast %d fast_margin %.6g\n",
                                            (int) idx, (int) g, (int) id, (double) fast_margin[idx]);
                                }
                            }
                        }
                    } else if (gpu_argmax_step) {
                        // DSPARK_GPU_ARGMAX: the graph's argmax over the same softcapped logits; equals the top-1 of the
                        // host branch below (top-k canonical ties: lowest id). p is not computed on this path.
                        id = llama_get_argmax_ith(ctx_dft, idx);
                        if (id == LLAMA_TOKEN_NULL) {
                            LOG_ERR("%s: DSPARK_GPU_ARGMAX: no argmax id for draft row %d (seq %d)\n", __func__, idx, (int) seq_id);
                            return;
                        }
                    } else {
                        common_sampler_sample(smpl, ctx_dft, idx, true);

                        const auto * cur_p = common_sampler_get_candidates(smpl, true);

                        for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                            LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                                    seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                                    common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                        }

                        id = cur_p->data[0].id;
                        trace_p = cur_p->data[0].p;
                    }

                    common_sampler_accept(smpl, id, true);

                    result.push_back(id);
                    draft_conf[seq_id].push_back(raw_conf);
                    if (common_spec_adapt_get().on) {
                        // DSPARK_ADAPT: drafter top-1 prob of this position; the sampler's p when it has one,
                        // else the softmax max of the (already host-resident) logits row
                        float pa = trace_p;
                        if (!(pa > 0.0f)) {
                            pa = common_spec_adapt_top1_prob(llama_get_logits_ith(ctx_dft, idx), n_vocab_dft,
                                    seq_stochastic[seq_id] && dp.dspark_temp > 0.0f ? 1.0f / dp.dspark_temp : 1.0f);
                        }
                        common_spec_adapt_get().push_p(seq_id, pa);
                    }
                    // WP_DSPARK_HASH_TRACE (4/4b): per-position raw conf and chosen token.
                    if (wp_dsph_on()) {
                        fprintf(stderr, "DSPH %" PRIu64 " draft_tok seq=%d i=%d idx=%d raw_conf=%.9e gate_conf=%.9e"
                                " tok=%d p=%.6f\n",
                                wp_dsph_next(), (int) seq_id, (int) i, (int) idx, (double) raw_conf, (double) gate_conf,
                                (int) id, (double) trace_p);
                    }
                    if (trace_draft_rec) {
                        slot_tok[(size_t) i] = (int32_t) id;
                    }

                    if (capture_n_embd > 0) {
                        const float * row = capture_rows + (size_t) idx * capture_n_embd;
                        capture_embd[seq_id].insert(capture_embd[seq_id].end(), row, row + capture_n_embd);
                    }
                }

                // WP_DSPARK_Q_PRECOMPUTE: q.logits is complete -- start the normaliser-stats worker now so
                // it overlaps with the rest of the step; the verifier joins it before first use.
                if (seq_stochastic[seq_id] && dp.dspark_q != nullptr && wp_dspark_q_precompute() &&
                        dp.dspark_q->n() > 0) {
                    dp.dspark_q->pre_start();
                }
            } else {
                // greedily read the predicted block at this sequence's noise positions 1..n_block_tokens-1
                for (int32_t i = 1; i < n_block_tokens; ++i) {
                    common_sampler_sample(smpl, ctx_dft, beg + i, true);

                    const auto * cur_p = common_sampler_get_candidates(smpl, true);

                    for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                        LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                                seq_id, k, i - 1, cur_p->data[k].id, cur_p->data[k].p,
                                common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                    }

                    const llama_token id = cur_p->data[0].id;

                    if (cur_p->data[0].p < params.p_min) {
                        break;
                    }

                    common_sampler_accept(smpl, id, true);

                    result.push_back(id);
                    draft_conf[seq_id].push_back(cur_p->data[0].p);

                    if (capture_n_embd > 0) {
                        const float * row = capture_rows + (size_t) (beg + i) * capture_n_embd;
                        capture_embd[seq_id].insert(capture_embd[seq_id].end(), row, row + capture_n_embd);
                    }
                }
            }

            if (trace_draft_rec) {
                if (result.size() < (size_t) params.n_min) {
                    std::fill(slot_tok.begin(), slot_tok.end(), -1);   // driver gets nothing
                }
                // Hidden = vector fed to the LM head: in-graph = layer-inp slot 1 (batch-row
                // indexed, n_embd_dec wide); services mode = hidden_buf (token indexed).
                const float * h_rows = nullptr;
                uint32_t      h_flags = 0;
                if (services_mode) {
                    if (!hidden_buf.empty()) {
                        h_rows = hidden_buf.data() + (size_t) beg * n_embd_dec;
                        h_flags = 1u | 2u;
                    }
                } else if (trace_hidden) {
                    const float * rows = llama_get_embeddings_layer_inp(ctx_dft, 1);
                    if (rows != nullptr) {
                        h_rows = rows + (size_t) beg * n_embd_dec;
                        h_flags = 1u | 2u;
                    }
                }
                llama_hint_trace_draft(this->params.ctx_tgt, (uint32_t) n_block_tokens, slot_tok.data(),
                                       slot_conf.data(), dp.id_last, h_rows,
                                       h_rows != nullptr ? (uint32_t) n_embd_dec : 0u,
                                       h_flags | ((uint32_t) seq_id << 8));
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
                common_spec_adapt_get().clear_p(seq_id);
                if (dp.dspark_q) {
                    dp.dspark_q->clear();
                }
                draft_conf[seq_id].clear();
                if (common_speculative_capture_enabled()) {
                    capture_embd[seq_id].clear();
                }
            }

            if (dspark_trace_on()) {
                trace_step[seq_id]++;
                trace_anchor[seq_id]    = dp.pos0;
                trace_n_drafted[seq_id] = (int32_t) result.size();
                fprintf(stderr, "DSPARK_TRACE draft seq=%d step=%lld anchor_pos=%d id_last=%d p_last=%d frnn_pos=%d n_drafted=%d\n",
                        seq_id, (long long) trace_step[seq_id], (int) dp.pos0, (int) dp.id_last,
                        (int) dp.pos0 - 1, (int) trace_frnn_pos[seq_id], (int) result.size());
            }

            if (collect_conf_stats) {
                if (n_draft_len_hist.size() <= result.size()) {
                    n_draft_len_hist.resize(result.size() + 1, 0);
                }
                n_draft_len_hist[result.size()]++;
                for (size_t i = 0; i < draft_conf_all[seq_id].size(); ++i) {
                    if (n_draft_conf_sum.size() <= i) {
                        n_draft_conf_sum.resize(i + 1, 0.0);
                        n_draft_conf_count.resize(i + 1, 0);
                    }
                    n_draft_conf_sum[i] += draft_conf_all[seq_id][i];
                    n_draft_conf_count[i]++;
                }
            }
        }

        // WP_DSPARK_CONF_LOG: remember what was drafted until accept() reports the verdict.
        if (is_dspark && wp_dspark_conf_log() != nullptr) {
            log_conf.resize(n_seq);
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                log_conf[seq_id] = i_block_beg[seq_id] < 0 ? std::vector<float>() : draft_conf[seq_id];
            }
        }

        // Draft-driven expert prefetch: pass actual draft token ids so the
        // pager can resolve DS4 hash-layer tid2eid experts (cold pages) and
        // pin last-pass actives across the draft->verify gap. Empty clears.
        std::vector<llama_token> draft_toks;
        std::vector<float>       draft_confs;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            const auto & res = *dparams[seq_id].result;
            draft_toks.insert(draft_toks.end(), res.begin(), res.end());
            // Same concatenation order, so draft_confs[i] belongs to
            // draft_toks[i]. A sequence that produced no confidences (a path
            // that pushed tokens without one) pads to 1.0 rather than shifting
            // every later token onto the wrong confidence.
            const auto & cf = draft_conf[seq_id];
            draft_confs.insert(draft_confs.end(), cf.begin(),
                               cf.begin() + (ptrdiff_t) std::min(cf.size(), res.size()));
            draft_confs.resize(draft_toks.size(), 1.0f);
        }
        const int n_sub = draft_toks.empty()
            ? llama_wp_on_draft_tokens(this->params.ctx_tgt, nullptr, 0)
            : llama_wp_on_draft_tokens(this->params.ctx_tgt, draft_toks.data(),
                                       (int) draft_toks.size());
        if (n_sub > 0) {
            LOG_DBG("%s: draft-prefetch submitted %d expert pages (n_draft_toks=%zu)\n",
                    __func__, n_sub, draft_toks.size());
        }

        // Do NOT hint the just-drafted tokens here. Verify is the next thing
        // on the wire, so those pages have ~0 lead: they only lengthen the
        // worker's late list. The hint at the top of draft() (id_last + optional
        // previous block) is the one with real lead. llama_wp_on_draft_tokens
        // above still pins the in-process pager for layouts that have one.

        // Carry this block forward. At the top of the NEXT draft these become the
        // predicted half of the hint, with the whole draft decode as lead.
        prev_draft_toks = draft_toks;
        prev_draft_conf = draft_confs;

        if (d2_fast_ok && d2_check) {
            dflash2_check_log(d2_stats);
        }

        // MAD-LAB / WP_DSPARK_DEBUG: draft-call counter (instrumentation only).
        dbg_n_draft++;
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        // Clear draft-window + retain pins after target verify.
        llama_wp_on_draft_tokens(this->params.ctx_tgt, nullptr, 0);

        if (dspark_trace_on() && !is_other && seq_id >= 0 && (size_t) seq_id < trace_step.size()) {
            fprintf(stderr, "DSPARK_TRACE accept seq=%d step=%lld anchor_pos=%d n_drafted=%d n_accepted=%d committed_upto=%d\n",
                    (int) seq_id, (long long) trace_step[seq_id], (int) trace_anchor[seq_id],
                    (int) trace_n_drafted[seq_id], (int) n_accepted, (int) trace_anchor[seq_id] + (int) n_accepted);
        }

        // n_accepted counts accepted draft tokens (bonus excluded), so position i was
        // accepted iff i < n_accepted. is_other = another impl's verdict, not ours.
        FILE * f = is_other ? nullptr : wp_dspark_conf_log();
        if (f != nullptr && seq_id >= 0 && (size_t) seq_id < log_conf.size() && !log_conf[seq_id].empty()) {
            float prefix = 1.0f;
            for (size_t i = 0; i < log_conf[seq_id].size(); ++i) {
                prefix *= log_conf[seq_id][i];
                std::fprintf(f, "%" PRIu64 " %d %zu %.6f %.6f %d\n",
                        log_step, (int) seq_id, i, (double) log_conf[seq_id][i], (double) prefix, i < n_accepted ? 1 : 0);
            }
            std::fflush(f);
            log_conf[seq_id].clear();
            log_step++;
        }
    }

    bool get_draft_capture(llama_seq_id seq_id, const float *& embeddings, int32_t & n_embd) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) capture_embd.size() || capture_n_embd <= 0 || capture_embd[seq_id].empty()) {
            return false;
        }
        embeddings = capture_embd[seq_id].data();
        n_embd = capture_n_embd;
        return true;
    }
};

struct common_speculative_impl_draft_mtp : public common_speculative_impl {
    // A plain continuation leaves nothing stale; resetting there resolves the pipelined
    // prefill catch-up right after the previous chunk was issued, which blocks the host on it
    // and serializes target and draft for the whole prompt.
    bool reset_on_continuation() const override { return false; }

    common_params_speculative_draft params; // reuses the draft-model params slot (ctx_tgt/ctx_dft)

    llama_batch batch;

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd = 0;

    // One MTP draft driver, three modes (set once in the ctor):
    //   is_mem_shared (gemma4): shares the target KV, runs all heads in one graph.
    //   chain_heads (step35): n_mtp_layers trained heads, one per draft step.
    //   neither (qwen35 / qwen35moe): a single trained MTP head.
    int32_t n_mtp_layers  = 1;
    bool    is_mem_shared = false;   // gemma4
    bool    chain_heads   = false;   // derived in the ctor: n_mtp_layers > 1 && !is_mem_shared

    // Per-sequence cross-batch carryover: pair (h_p, x_{p+1}) at MTP pos p+1.
    // The last h-row of one process() call needs the first token of the NEXT
    // call to pair with, so it's stashed here until that next call fires.
    std::vector<std::vector<float>> pending_h;   // [n_seq][n_embd]

    std::vector<int32_t> i_batch_beg;
    std::vector<int32_t> i_batch_end;

    // Hidden rows from the most recent target verification batch, grouped by seq.
    // Row 0 corresponds to the sampled token, row N to the Nth accepted draft token.
    std::vector<std::vector<float>> verify_h;
    std::vector<int32_t> verify_h_rows;

    // MAD-LAB: prefill-sync pipelining (see draft-sync-cost-0912.txt).
    // Scoped STRICTLY to the single-head, non-shared-KV case (n_mtp_layers
    // == 1, i.e. !chain_heads -- qwen35/qwen35moe's one trained MTP head,
    // the setup this was measured on). is_mem_shared (gemma4) already skips
    // the whole catch-up decode and never sets pipeline_enabled; chain_heads
    // models (multi-head MTP) always take the original, byte-for-byte
    // unmodified path in process() below -- pipelining is wired in only
    // through the two `if (!chain_heads)` branches there, so nothing about
    // their control flow, KV writes, or per-head bookkeeping changes.
    //
    // process() for chunk K+1 captures chunk K+1's batch (tokens/pos/seq_id,
    // a cheap CPU-only copy -- NOT the sync) and, if a PRIOR chunk (K) is
    // still pending, resolves it now: sync + read ctx_tgt's *staged* nextn
    // rows for chunk K (llama_get_embeddings_nextn_staged_at(), by the
    // EXPLICIT stage slot capture_pending() recorded for chunk K via
    // llama_get_embd_nextn_stage_index() right after chunk K's own
    // decode() call -- NOT "the other slot from whatever's current now",
    // which is only correct when exactly one more decode() has happened in
    // between and breaks at a flush with nothing left to overlap; see
    // draft-sync-cost-0912.txt) +
    // the shift-copy + the draft's own catch-up llama_decode(ctx_dft, ...)
    // for chunk K + the verify_h/pending_h bookkeeping chunk K's tail needs.
    // Because chunk K+1's own llama_decode(ctx_tgt, ...) was already issued
    // by the caller (server-context.cpp's decode()) before this
    // process(batch_in) call runs, that sync drains chunk K+1's freshly
    // enqueued GPU work too -- i.e. it's no longer wasted idle wait time in
    // front of chunk K+1's issuance, it overlaps with chunk K+1's own
    // compute. See draft-sync-cost-0912.txt for the full mechanism and the
    // wall-time argument for why this is a real reduction, not just a
    // relabeling.
    //
    // flush_pending() (called once by the caller, right before the first
    // draft() for this prompt -- see common_speculative_flush_prefill())
    // resolves whatever chunk is still pending after the LAST process()
    // call, exactly like every prior resolve, just with nothing left to
    // overlap it with (same cost as today's per-chunk sync, paid once
    // instead of N times).
    bool pipeline_enabled = false;
    bool pipeline_pending = false;

    std::vector<llama_token>  pend_token;
    std::vector<llama_pos>    pend_pos;
    std::vector<llama_seq_id> pend_seq_id;
    int32_t pend_n_tokens = 0;
    std::vector<int32_t> pend_i_batch_beg;
    std::vector<int32_t> pend_i_batch_end;
    // MAD-LAB: which nextn_stage slot (0/1) THIS pending chunk's decode()
    // call wrote -- recorded explicitly at capture time via
    // llama_get_embd_nextn_stage_index(), NOT re-derived at resolve time.
    // "the other slot from whatever's current now" is only correct when
    // exactly one more decode() call has happened since capture, which is
    // false at a flush with nothing left to overlap (a prompt that fits in
    // one chunk, or any prompt's LAST pending chunk) -- see
    // draft-sync-cost-0912.txt for the have=0/need=N bug this fixes.
    int pend_stage_slot = -1;

    uint64_t hash_trace_step = 0;
    std::vector<llama_token> hash_trace_tokens;
    std::vector<int32_t> hash_trace_i_batch;

    // Per-call scratch. process() and draft() rebuild these before reading them.
    std::vector<int>                i_last;
    std::vector<std::vector<float>> chain_h;

    // target h rows on the device (llama_set_embeddings_nextn_dev): the catch-up in process() reads row k - 1 of the last
    // target decode in place, and row n_batch_tgt + seq_id for the first token of seq_id, uploaded from pending_h
    // pending_h stays on the host: process() and accept() fetch it before the next target decode overwrites the rows
    bool    dev_rows    = false;
    int32_t n_batch_tgt = 0;
    std::vector<int32_t> verify_row0; // [n_seq] device row of the first verify row, see verify_h_rows

    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "MTP requires ctx_tgt and ctx_dft to be set");

        n_embd = llama_model_n_embd_out(llama_get_model(ctx_dft));
        GGML_ASSERT(n_embd == llama_model_n_embd_out(llama_get_model(ctx_tgt)) &&
                "MTP input row width must match the target h_nextn width");
        n_mtp_layers = std::max(1, (int) llama_model_n_layer_nextn(llama_get_model(ctx_dft)));

        SPC_TRC("%s", "adding speculative implementation 'draft-mtp'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%.2f, n_embd=%d, backend_sampling=%d\n", this->params.n_max, this->params.n_min, this->params.p_min, n_embd, (int) this->params.backend_sampling);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        const int32_t n_b = (int32_t) llama_n_batch(ctx_dft);
        batch = llama_batch_init(/*n_tokens=*/ n_b, /*embd=*/ n_embd, /*n_seq_max=*/ 1);
        // llama_batch_init allocates only one of token/embd; MTP needs both.
        // TODO: fix, how to call without malloc
        batch.token = (llama_token *) malloc(sizeof(llama_token) * n_b);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // fork: the target's h rows stay unmasked even with shared memory -- the prompt-chunk
        // catch-up reads them (upstream masks them when is_mem_shared; we keep our design, see dev_rows)
        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        is_mem_shared = llama_get_ctx_other(ctx_dft) == ctx_tgt;
        chain_heads   = n_mtp_layers > 1 && !is_mem_shared;

        // MAD-LAB: prefill-sync pipelining (see draft-sync-cost-0912.txt).
        // MUST happen here, at construction, NOT lazily on the first
        // process() call -- server-context.cpp's decode() always issues
        // ctx_tgt's llama_decode() for a prompt's FIRST chunk before this
        // spec's process() is ever called, so enabling staging inside
        // process() would be one decode() call too late: that first
        // chunk's own extraction would already have run with
        // nextn_stage_enabled still false and never write anything into
        // the stage buffer, leaving resolve_pending() to find nothing
        // there when it later tries to read it (have=0). Enabling here,
        // before ANY decode() on ctx_tgt has happened for this spec, means
        // even the very first chunk's extraction sees staging on. Scoped
        // to the case that actually uses it (see the pipeline_* member
        // comments above); gemma4/chain_heads never call
        // get_embeddings_nextn_staged_at() so there is no reason to pay
        // the extra per-ubatch copy for them.
        if (!is_mem_shared && !chain_heads) {
            llama_enable_embd_nextn_staging(ctx_tgt);
            pipeline_enabled = true;
        }

        if (chain_heads) {
            this->params.n_max = std::min(this->params.n_max, n_mtp_layers);

            chain_h.assign(n_seq, {});
            for (auto & c : chain_h) {
                c.reserve((size_t) (this->params.n_max + 1) * n_embd);
            }
        }
        this->n_max = this->params.n_max;

        pending_h.assign(n_seq, std::vector<float>(n_embd, 0.0f));

        i_last.assign(n_seq, -1);
        i_batch_beg.assign(n_seq, -1);
        i_batch_end.assign(n_seq, -1);

        verify_h.assign(n_seq, {});
        verify_h_rows.assign(n_seq, 0);

        pend_i_batch_beg.assign(n_seq, -1);
        pend_i_batch_end.assign(n_seq, -1);
    }

    ~common_speculative_impl_draft_mtp() override {
        auto * ctx_dft = this->params.ctx_dft;
        if (dev_rows) {
            llama_set_ctx_state_src(ctx_dft, nullptr);
            llama_set_embeddings_nextn_dev(this->params.ctx_tgt, false);
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();

        if (batch.token != nullptr) {
            free(batch.token);
            batch.token = nullptr;
        }
        llama_batch_free(batch);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);

        if (pos_max < N - 1 && !is_mem_shared) {
            SPC_WRN("ctx_dft pos_max=%d < N-1=%d - "
                    "process() hook may not have run on every prefill ubatch "
                    "(need_embd / logits=1 on every prompt position?). "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 1);
        }
    }

    void reset(llama_seq_id seq_id) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        // MAD-LAB: if a chunk is still pending (prefill-sync pipelining --
        // see process()/resolve_pending()), resolve it now, BEFORE clearing
        // this seq's state below. Otherwise a later resolve_pending() /
        // flush_pending() would silently resurrect pending_h/verify_h for a
        // sequence that was just reset. Cheap no-op when nothing is
        // pending. May touch OTHER seq_ids present in the same pending
        // chunk too -- harmless, it's the same work they'd need resolved
        // eventually anyway, just done a little earlier.
        if (pipeline_pending) {
            resolve_pending();
        }

        std::fill(pending_h[seq_id].begin(), pending_h[seq_id].end(), 0.0f);
        verify_h[seq_id].clear();
        verify_h_rows[seq_id] = 0;
        i_last[seq_id] = -1;
        i_batch_beg[seq_id] = -1;
        i_batch_end[seq_id] = -1;
        if (chain_heads) {
            chain_h[seq_id].clear();
        }
        common_sampler_reset(smpls[seq_id].get());
        if (backend_chains[seq_id]) {
            llama_sampler_reset(backend_chains[seq_id]);
        }
    }

    bool process(const llama_batch & batch_in) override {
        if (batch_in.n_tokens <= 0) {
            return true;
        }

        // TODO: how to make it work with vision tokens?
        if (batch_in.token == nullptr || batch_in.embd != nullptr) {
            return true;
        }

        const int32_t n_tokens = batch_in.n_tokens;

        if (wp_spec_hash_trace()) {
            hash_trace_tokens.assign(batch_in.token, batch_in.token + n_tokens);
            hash_trace_i_batch.resize(n_tokens);
            for (int32_t i = 0; i < n_tokens; ++i) {
                hash_trace_i_batch[i] = i;
            }
        }

        // remember the first and last batch index for each sequence
        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                GGML_ASSERT(batch_in.n_seq_id[k] == 1);

                if (batch_in.seq_id[k][0] == seq_id) {
                    i_batch_end[seq_id] = k;
                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                    }
                }
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        // if kv is shared with target (e.g Gemma4), then we can skip the
        // catch-up decode entirely -- ORIGINAL, unmodified path.
        if (is_mem_shared) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_batch_end[seq_id] < 0) {
                    continue;
                }

                const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
                verify_h_rows[seq_id] = n_rows;
                verify_h[seq_id].resize((size_t) n_rows * n_embd);

                for (int32_t i = 0; i < n_rows; ++i) {
                    const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, i_batch_beg[seq_id] + i);
                    std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
                }

                std::memcpy(pending_h[seq_id].data(),
                        verify_h[seq_id].data() + (size_t) (n_rows - 1) * n_embd, row_bytes);
            }

            return true;
        }

        if (chain_heads) {
            // ORIGINAL, unmodified multi-head path -- MAD-LAB prefill-sync
            // pipelining (see draft-sync-cost-0912.txt) is scoped to the
            // single-head case only; chain models keep this exact
            // byte-for-byte behavior, sync included, every call.
            const bool wp_pp_stats = wp_spec_prefill_stats_enabled();
            if (wp_pp_stats) {
                wp_pp_a_sync_ns   = 0;
                wp_pp_b_copy_ns   = 0;
                wp_pp_c_decode_ns = 0;
                wp_pp_c_n_chunks  = 0;
                wp_pp_c_n_tokens  = 0;
            }

            const auto wp_pp_t_b0 = wp_pp_stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();

            common_batch_clear(batch);

            for (int k = 0; k < n_tokens; ++k) {
                common_batch_add(batch, batch_in.token[k], batch_in.pos[k], { batch_in.seq_id[k][0] }, 0);
            }

            // shift the tgt embeddings to the right by one position
            // assumes that the tokens in the batch are sequential for each sequence
            // i.e. we cannot have seq_id like this: [0, 0, 0, 1, 1, 0, 1, 1]
            //                                                       ^--- this is a problem
            // TODO:this is generally true, but would be nice to assert it
            {
                const auto wp_pp_t_a0 = wp_pp_stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
                const float * h_tgt = llama_get_embeddings_nextn(ctx_tgt);
                if (wp_pp_stats) {
                    wp_pp_a_sync_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - wp_pp_t_a0).count();
                }
                std::memcpy(batch.embd + (size_t) 1 * n_embd, h_tgt, row_bytes * (n_tokens-1));
            }

            auto set_h = [&](int idx, const float * h_row) {
                std::memcpy(batch.embd + (size_t) idx * n_embd, h_row, row_bytes);
            };

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_batch_beg[seq_id] < 0) {
                    continue;
                }

                set_h(i_batch_beg[seq_id], pending_h[seq_id].data());
            }

            if (wp_pp_stats) {
                wp_pp_b_copy_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - wp_pp_t_b0).count() - wp_pp_a_sync_ns;
            }

            auto * mem_dft = llama_get_memory(ctx_dft);

            bool ok = true;
            for (int head = 0; head < n_mtp_layers; ++head) {
                // ref: https://github.com/ggml-org/llama.cpp/pull/24340/changes#r3413498544
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] < 0) {
                        continue;
                    }
                    llama_memory_seq_rm(mem_dft, seq_id, batch_in.pos[i_batch_beg[seq_id]], -1);
                }
                llama_set_nextn_layer_offset(ctx_dft, head);

                const auto wp_pp_t_c0 = wp_pp_stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
                const int32_t rc = llama_decode(ctx_dft, batch);
                if (wp_pp_stats) {
                    wp_pp_c_decode_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - wp_pp_t_c0).count();
                    wp_pp_c_n_chunks += 1;
                    wp_pp_c_n_tokens += (uint64_t) n_tokens;
                }
                if (rc != 0) {
                    SPC_ERR("llama_decode(ctx_dft) head=%d failed rc=%d (pos=%d)\n",
                            head, (int) rc, (int) batch_in.pos[0]);
                    ok = false;
                    break;
                }
            }

            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
            if (!ok) {
                return false;
            }

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_batch_end[seq_id] < 0) {
                    continue;
                }

                const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
                verify_h_rows[seq_id] = n_rows;
                verify_h[seq_id].resize((size_t) n_rows * n_embd);

                for (int32_t i = 0; i < n_rows; ++i) {
                    const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, i_batch_beg[seq_id] + i);
                    std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
                }

                std::memcpy(pending_h[seq_id].data(),
                        verify_h[seq_id].data() + (size_t) (n_rows - 1) * n_embd, row_bytes);
            }

            return true;
        }

        // Single-head case (!is_mem_shared && !chain_heads, i.e.
        // n_mtp_layers == 1 -- qwen35/qwen35moe). Staging is enabled once,
        // at construction time (see the ctor, above) -- NOT lazily here.
        // It must be on before the very first decode() call this spec ever
        // sees on ctx_tgt, which already happened by the time this
        // process() call runs (server-context.cpp issues
        // llama_decode(ctx_tgt, ...) before calling process()); enabling it
        // lazily here would be one decode() call too late for chunk 1.
        // GGML_ASSERT, not a silent bail: if this ever fires, staging
        // wasn't enabled where it needs to be and resolve_pending() would
        // otherwise fail confusingly later with "have=0".
        GGML_ASSERT(pipeline_enabled && "nextn staging must be enabled in the ctor, not lazily in process()");

        // MAD-LAB: this SAME call site (server-context.cpp decode(), the
        // ONE place that calls common_speculative_process() for real token
        // batches) fires for BOTH prompt prefill chunks AND every
        // generation-time verify step -- see draft-sync-cost-0912.txt's
        // second bugfix. Only prefill chunks may be deferred: draft(),
        // called immediately after a verify-step process() call, needs
        // pending_h/verify_h/i_last refreshed for THAT call right now, not
        // one process() call later, and a verify call never gets a later
        // flush_pending() to resolve it (that only fires once per prompt,
        // at prompt-done) -- deferring one would leave it pending forever,
        // corrupting the NEXT thing that finally does drain it (this is
        // exactly what produced the observed "pos=8017 rc=-1" crash: a
        // stale, wrong-phase batch sitting in pend_* got resolved against
        // the wrong KV state at the next prompt's flush).
        //
        // A verify batch is at most n_max+1 tokens (the last accepted/
        // sampled token plus up to n_max drafted tokens); a real prefill
        // chunk is the server's whole n_batch-bounded slab, always far
        // larger for any config that would benefit from pipelining at all.
        // Using n_max+1 as the cutoff (rather than an arbitrary constant)
        // means a prompt/chunk that happens to be small enough to be
        // ambiguous just falls back to the always-correct synchronous
        // path instead of guessing wrong -- see process_single_head_sync().
        const bool is_prefill_chunk = n_tokens > (this->n_max + 1);

        if (!is_prefill_chunk) {
            // Generation-time verify call: byte-for-byte the ORIGINAL
            // synchronous single-head behavior (process_single_head_sync()
            // below), never deferred.
            if (pipeline_pending) {
                // Defensive only: flush_pending() is supposed to have
                // already resolved the last prefill chunk before
                // generation starts, so this should never fire. If it
                // ever does, resolve it now rather than silently
                // dropping/misordering state.
                if (!resolve_pending()) {
                    return false;
                }
            }
            return process_single_head_sync(batch_in, n_tokens);
        }

        // WP_SPEC_SKIP_CATCHUP: diagnostic short-circuit. Skip the deferred
        // catch-up entirely for prompt chunks -- no resolve of a prior
        // pending chunk, no capture of this one, no draft llama_decode().
        // pipeline_pending is left false, so resolve_pending()/flush_pending()
        // stay no-ops for the rest of this prompt (see their own top-of-
        // function guards). Decode-time drafting keeps reading whatever
        // pending_h/verify_h it last had -- acceptance collapsing is expected.
        if (wp_spec_skip_catchup()) {
            return true;
        }

        // Prefill chunk: deferred/pipelined path. See draft-sync-cost-0912.txt
        // and the pipeline_* member comments above for the mechanism.
        bool ok = true;
        if (pipeline_pending) {
            // Resolve the PRIOR chunk now. ctx_tgt's llama_decode() for
            // THIS chunk (batch_in) was already issued by the caller before
            // this process(batch_in) call (see server-context.cpp decode():
            // llama_decode(ctx_tgt, ...) always precedes
            // common_speculative_process()), so resolve_pending()'s sync
            // overlaps that already-enqueued GPU work instead of blocking
            // its issuance.
            ok = resolve_pending();
        }

        capture_pending(batch_in, n_tokens);
        pipeline_pending = true;

        return ok;
    }

    // MAD-LAB: byte-for-byte the ORIGINAL (pre-pipelining) single-head
    // process() body -- builds the draft batch, reads ctx_tgt's nextn rows
    // via the LIVE (not staged) accessor (an immediate, un-overlapped
    // synchronize() -- correct and necessary here: this path is only used
    // for generation-time verify calls, one at a time, with nothing later
    // to overlap the wait with), runs the single catch-up
    // llama_decode(ctx_dft, ...), and fills verify_h/pending_h. Used for
    // (a) every generation-time verify call in the pipelined single-head
    // case, and (b) any prefill chunk small enough to be classified as a
    // verify call by the n_max+1 heuristic above (safe fallback, just
    // forgoes pipelining for that one chunk).
    bool process_single_head_sync(const llama_batch & batch_in, int32_t n_tokens) {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        const bool wp_pp_stats = wp_spec_prefill_stats_enabled();
        if (wp_pp_stats) {
            wp_pp_a_sync_ns   = 0;
            wp_pp_b_copy_ns   = 0;
            wp_pp_c_decode_ns = 0;
            wp_pp_c_n_chunks  = 0;
            wp_pp_c_n_tokens  = 0;
        }

        const auto wp_pp_t_b0 = wp_pp_stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();

        common_batch_clear(batch);
        for (int k = 0; k < n_tokens; ++k) {
            common_batch_add(batch, batch_in.token[k], batch_in.pos[k], { batch_in.seq_id[k][0] }, 0);
        }

        {
            const auto wp_pp_t_a0 = wp_pp_stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
            const float * h_tgt = llama_get_embeddings_nextn(ctx_tgt);
            if (wp_pp_stats) {
                wp_pp_a_sync_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - wp_pp_t_a0).count();
            }
            std::memcpy(batch.embd + (size_t) 1 * n_embd, h_tgt, row_bytes * (n_tokens-1));
        }

        auto set_h = [&](int idx, const float * h_row) {
            std::memcpy(batch.embd + (size_t) idx * n_embd, h_row, row_bytes);
        };

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }
            set_h(i_batch_beg[seq_id], pending_h[seq_id].data());
        }

        if (wp_pp_stats) {
            wp_pp_b_copy_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - wp_pp_t_b0).count() - wp_pp_a_sync_ns;
        }

        const auto wp_pp_t_c0 = wp_pp_stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
        const int32_t rc = llama_decode(ctx_dft, batch);
        if (wp_pp_stats) {
            wp_pp_c_decode_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - wp_pp_t_c0).count();
            wp_pp_c_n_chunks += 1;
            wp_pp_c_n_tokens += (uint64_t) n_tokens;
        }
        if (rc != 0) {
            SPC_ERR("llama_decode(ctx_dft) failed rc=%d (pos=%d)\n", (int) rc, (int) batch_in.pos[0]);
            return false;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            // fork: this path never shares memory with the target (that case returned above) and keeps
            // the rows on the host (dev_rows is off), so every row of the sequence is read back
            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            verify_h_rows[seq_id] = n_rows;
            verify_h[seq_id].resize((size_t) n_rows * n_embd);

            for (int32_t i = 0; i < n_rows; ++i) {
                const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, i_batch_beg[seq_id] + i);
                std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
            }

            std::memcpy(pending_h[seq_id].data(),
                    verify_h[seq_id].data() + (size_t) (n_rows - 1) * n_embd, row_bytes);
        }

        return true;
    }

    // MAD-LAB: cheap CPU-only snapshot of the just-decoded chunk (tokens,
    // positions, single seq_id per token, and this call's i_batch_beg/end),
    // so resolve_pending() can replay it one process() call later without
    // touching ctx_tgt again. No sync, no GPU work -- see process() above.
    void capture_pending(const llama_batch & batch_in, int32_t n_tokens) {
        pend_token.assign(batch_in.token, batch_in.token + n_tokens);
        pend_pos.assign(batch_in.pos, batch_in.pos + n_tokens);
        pend_seq_id.resize(n_tokens);
        for (int32_t k = 0; k < n_tokens; ++k) {
            pend_seq_id[k] = batch_in.seq_id[k][0];
        }
        pend_n_tokens    = n_tokens;
        pend_i_batch_beg = i_batch_beg;
        pend_i_batch_end = i_batch_end;
        // Record which stage slot THIS chunk's already-completed decode()
        // call wrote -- ctx_tgt's decode() for batch_in ran before this
        // process(batch_in) call (see server-context.cpp decode()), so the
        // index is already fixed by the time we read it here.
        pend_stage_slot  = llama_get_embd_nextn_stage_index(this->params.ctx_tgt);
        if (wp_spec_prefill_stats_enabled()) {
            SPC_INF("captured pending chunk: tokens=%d stage_slot=%d (pair with the "
                    "\"nextn stage write ... slot=%d\" line llama-context.cpp just logged)\n",
                    n_tokens, pend_stage_slot, pend_stage_slot);
        }
    }

    // MAD-LAB: resolves whatever chunk capture_pending() last captured --
    // the deferred half of process()'s original single-head body: sync +
    // read the STAGED (not live) nextn rows for that chunk + the shift-copy
    // + the draft's own catch-up llama_decode(ctx_dft, ...) + the
    // verify_h/pending_h bookkeeping. Only called for !is_mem_shared &&
    // !chain_heads (see process() / flush_pending()).
    bool resolve_pending() {
        if (!pipeline_pending) {
            return true;
        }
        // WP_SPEC_SKIP_CATCHUP: defensive no-op. process() never sets
        // pipeline_pending while this is on, so this should be unreachable,
        // but bail out here too rather than ever running the catch-up decode.
        if (wp_spec_skip_catchup()) {
            pipeline_pending = false;
            return true;
        }
        pipeline_pending = false;

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        const int32_t  n_tokens  = pend_n_tokens;
        const size_t   row_bytes = (size_t) n_embd * sizeof(float);

        const bool wp_pp_stats = wp_spec_prefill_stats_enabled();
        if (wp_pp_stats) {
            wp_pp_a_sync_ns   = 0;
            wp_pp_b_copy_ns   = 0;
            wp_pp_c_decode_ns = 0;
            wp_pp_c_n_chunks  = 0;
            wp_pp_c_n_tokens  = 0;
        }

        const auto wp_pp_t_b0 = wp_pp_stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();

        common_batch_clear(batch);
        for (int32_t k = 0; k < n_tokens; ++k) {
            common_batch_add(batch, pend_token[k], pend_pos[k], { pend_seq_id[k] }, 0);
        }

        const auto wp_pp_t_a0 = wp_pp_stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
        uint32_t n_staged = 0;
        const float * h_tgt = llama_get_embeddings_nextn_staged_at(ctx_tgt, pend_stage_slot, &n_staged);
        if (wp_pp_stats) {
            wp_pp_a_sync_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - wp_pp_t_a0).count();
        }
        if (h_tgt == nullptr || (int32_t) n_staged < n_tokens) {
            SPC_ERR("draft-mtp: staged nextn rows missing/short for pending chunk "
                    "(have=%u need=%d stage_slot=%d) -- staging must be enabled before "
                    "the chunk's own decode() call; see draft-sync-cost-0912.txt\n",
                    n_staged, n_tokens, pend_stage_slot);
            return false;
        }

        // single-device handoff: the target kept this chunk's rows in VRAM and sent only the
        // last row of each ubatch to the host; the draft reads rows 1.. from there directly
        ggml_tensor * h_dev = llama_get_nextn_stage_device(ctx_tgt, pend_stage_slot);
        if (h_dev != nullptr) {
            int  n_active = 0;
            bool whole    = true;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (pend_i_batch_beg[seq_id] >= 0) {
                    ++n_active;
                    whole = whole && pend_i_batch_beg[seq_id] == 0 && pend_i_batch_end[seq_id] == n_tokens - 1;
                }
            }
            if (n_active != 1 || !whole) {
                SPC_ERR("draft-mtp: device-staged chunk is not one whole sequence (n_active=%d)\n", n_active);
                return false;
            }
            llama_set_embd_state_device(ctx_dft, h_dev, 1);
        } else {
            std::memcpy(batch.embd + (size_t) 1 * n_embd, h_tgt, row_bytes * (n_tokens - 1));
        }

        auto set_h = [&](int idx, const float * h_row) {
            std::memcpy(batch.embd + (size_t) idx * n_embd, h_row, row_bytes);
        };

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (pend_i_batch_beg[seq_id] < 0) {
                continue;
            }
            set_h(pend_i_batch_beg[seq_id], pending_h[seq_id].data());
        }

        if (wp_pp_stats) {
            wp_pp_b_copy_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - wp_pp_t_b0).count() - wp_pp_a_sync_ns;
        }

        const auto wp_pp_t_c0 = wp_pp_stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
        const int32_t rc = llama_decode(ctx_dft, batch);
        if (wp_pp_stats) {
            wp_pp_c_decode_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - wp_pp_t_c0).count();
            wp_pp_c_n_chunks += 1;
            wp_pp_c_n_tokens += (uint64_t) n_tokens;
        }
        if (rc != 0) {
            SPC_ERR("llama_decode(ctx_dft) pending-chunk failed rc=%d (pos=%d)\n",
                    (int) rc, pend_n_tokens > 0 ? (int) pend_pos[0] : -1);
            return false;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (pend_i_batch_end[seq_id] < 0) {
                continue;
            }

            // device handoff: only the chunk's last row reached the host (all a prompt chunk needs)
            const int32_t row0   = h_dev != nullptr ? pend_i_batch_end[seq_id] : pend_i_batch_beg[seq_id];
            const int32_t n_rows = pend_i_batch_end[seq_id] - row0 + 1;
            verify_h_rows[seq_id] = n_rows;
            verify_h[seq_id].resize((size_t) n_rows * n_embd);

            for (int32_t i = 0; i < n_rows; ++i) {
                const float * h = h_tgt + (size_t) (row0 + i) * n_embd;
                std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
            }

            std::memcpy(pending_h[seq_id].data(),
                    verify_h[seq_id].data() + (size_t) (n_rows - 1) * n_embd, row_bytes);
        }

        return true;
    }

    bool flush_pending() override {
        // is_mem_shared / chain_heads never set pipeline_pending, so this is
        // a no-op for them (matches the base class default).
        return resolve_pending();
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        n_decode_calls_last = 0; // WP_STEP_STATS: see the field's declaration

        common_batch_clear(batch);

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            common_batch_add(batch, dp.id_last, dp.pos0, { seq_id }, true);
            std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd, pending_h[seq_id].data(), row_bytes);

            i_last[seq_id] = batch.n_tokens - 1;

            if (chain_heads) {
                chain_h[seq_id].assign(pending_h[seq_id].begin(), pending_h[seq_id].end());
            }
        }

        if (wp_spec_hash_trace() && n_drafting > 0) {
            uint64_t vh = UINT64_C(14695981039346656037);
            uint64_t ph = UINT64_C(14695981039346656037);
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }
                const auto & verify = verify_h[seq_id];
                const auto & pending = pending_h[seq_id];
                wp_spec_fnv1a_update(vh, verify.data(), verify.size() * sizeof(float));
                wp_spec_fnv1a_update(ph, pending.data(), pending.size() * sizeof(float));
            }

            const uint64_t de = wp_spec_fnv1a(batch.embd, (size_t) batch.n_tokens * n_embd * sizeof(float));
            std::fprintf(stderr, "SPECHASH step=%" PRIu64 " width=%d toks=", hash_trace_step++, (int) hash_trace_tokens.size());
            for (size_t i = 0; i < hash_trace_tokens.size(); ++i) {
                std::fprintf(stderr, "%s%d", i == 0 ? "" : ",", (int) hash_trace_tokens[i]);
            }
            std::fprintf(stderr, " spec_i_batch=");
            for (size_t i = 0; i < hash_trace_i_batch.size(); ++i) {
                std::fprintf(stderr, "%s%d", i == 0 ? "" : ",", hash_trace_i_batch[i]);
            }
            std::fprintf(stderr, " vh=%016" PRIx64 " ph=%016" PRIx64 " de=%016" PRIx64 "\n", vh, ph, de);
            std::fflush(stderr);
        }

        int i = 0;

        while (n_drafting > 0) {
            // each step decodes under a different head, i.e. a different decoder layer, and
            // KV is per layer. process() filled this layer's KV only for positions < pos0
            // (prompt + accepted prefix) — nothing in the draft region yet. so reset the
            // draft region (the seq_rm lower bound is pos0, leaving the prompt KV intact)
            // and select head i so it rebuilds its own layer's KV there; decoding just the
            // latest token would leave its attention reading cells only another head wrote.
            if (chain_heads) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        llama_memory_seq_rm(mem_dft, seq_id, dparams[seq_id].pos0, -1);
                    }
                }
                llama_set_nextn_layer_offset(ctx_dft, i);
            }

            // WP_DRAFT_STATS=1: split "wall ms of llama_decode" from "ms spent
            // waiting for the copy + sampling" so the 16 ms/draft-token figure
            // can be attributed instead of guessed at. The decode-side graph
            // shape/HIP-graph-counter half of this lives in
            // src/llama-context.cpp (process_ubatch, same env var, gated on
            // is_draft_ctx()) -- that is the only place with the ggml_cgraph
            // and backend-scheduler handles needed for those two numbers.
            // Unset: one getenv() + one bool check, no timers taken.
            static const char * wp_draft_env    = getenv("WP_DRAFT_STATS");
            static const bool   wp_draft_stats  = wp_draft_env != nullptr && wp_draft_env[0] == '1';
            static uint64_t wp_draft_decode_ns  = 0;
            static uint64_t wp_draft_wait_ns    = 0;
            static uint64_t wp_draft_sample_ns  = 0;
            static uint64_t wp_draft_calls      = 0;

            const auto wp_t0 = wp_draft_stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();

            int ret = llama_decode(ctx_dft, batch);
            if (ret != 0) {
                SPC_ERR("llama_decode[%d] returned %d\n", i, ret);
                break;
            }
            ++n_decode_calls_last; // WP_STEP_STATS

            const auto wp_t1 = wp_draft_stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
            if (wp_draft_stats) {
                // Isolate the "copy/wait" component explicitly: without this,
                // that wait happens implicitly inside the first
                // common_sampler_sample() call below (llama_synchronize() at
                // sampling.cpp:594) and gets folded into "sampling" instead.
                llama_synchronize(ctx_dft);
            }
            const auto wp_t2 = wp_draft_stats ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();

            // rebuild the batch for the next step: the growing-KV paths re-add only the
            // new token (the KV already holds the prefix), while chained heads re-add the
            // whole prefix at the next head. dropped sequences are simply not re-added.
            common_batch_clear(batch);

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_last[seq_id], true);
                const float * h_row = llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448031546
                    chain_h[seq_id].insert(chain_h[seq_id].end(), h_row, h_row + n_embd);

                    const int n_rows = (int) result.size() + 1; // id_last + tokens drafted so far
                    for (int t = 0; t < n_rows; ++t) {
                        const llama_token tok = (t == 0) ? dp.id_last : result[t - 1];
                        common_batch_add(batch, tok, dp.pos0 + t, { seq_id }, t == n_rows - 1);
                        std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd,
                                    chain_h[seq_id].data() + (size_t) t * n_embd, row_bytes);
                    }
                } else if (is_mem_shared) {
                    // note: with shared memory (e.g. Gemma4 assistants) we use the same position for all draft tokens
                    // ref: https://github.com/huggingface/transformers/blob/effde20942e3f82a1b97449f60b3a48c5ff96145/docs/source/en/model_doc/gemma4_assistant.md?plain=1#L36-L37
                    common_batch_add(batch, id, dp.pos0, { seq_id }, true);
                    std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd, h_row, row_bytes);
                } else {
                    common_batch_add(batch, id, dp.pos0 + i + 1, { seq_id }, true);
                    std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd, h_row, row_bytes);
                }

                i_last[seq_id] = batch.n_tokens - 1;
            }

            if (wp_draft_stats) {
                const auto wp_t3 = std::chrono::steady_clock::now();
                wp_draft_decode_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(wp_t1 - wp_t0).count();
                wp_draft_wait_ns   += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(wp_t2 - wp_t1).count();
                wp_draft_sample_ns += (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(wp_t3 - wp_t2).count();
                ++wp_draft_calls;

                if (wp_draft_calls % 256 == 0) {
                    // Plain LOG_WRN, not SPC_WRN: the latter's "spec %12.*s: "
                    // prefix right-justifies __func__ in a 12-wide field
                    // ("spec        draft: wp draft-stats: ..."), so a
                    // straight substring grep for "wp draft-stats: sample"
                    // still matches, but a grep anchored on "spec draft:"
                    // (single space) does not -- likely why an earlier probe
                    // of this line reported zero matches even though it was
                    // firing. Dropping the prefix here removes the ambiguity
                    // and matches the plain style of the other two
                    // "wp draft-stats: ..." banners (llama-context.cpp).
                    LOG_WRN("wp draft-stats: sample n=%" PRIu64 " decode=%.3f wait=%.3f sample=%.3f "
                            "ms/call (mean over %" PRIu64 " calls)\n",
                            wp_draft_calls,
                            wp_draft_decode_ns / 1e6 / (double) wp_draft_calls,
                            wp_draft_wait_ns   / 1e6 / (double) wp_draft_calls,
                            wp_draft_sample_ns / 1e6 / (double) wp_draft_calls,
                            wp_draft_calls);
                }
            }

            if (batch.n_tokens == 0) {
                break;
            }

            ++i;
        }

        if (chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_h_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);
        if (dev_rows) {
            // process() already fetched the last row
            if (i_h != n_rows - 1) {
                llama_get_embeddings_nextn_rows(params.ctx_tgt, verify_row0[seq_id] + i_h, 1, pending_h[seq_id].data());
            }
            return;
        }
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].data() + (size_t) i_h * n_embd, row_bytes);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || n_embd <= 0) {
            return false;
        }

        const int32_t n_rows = verify_h_rows[seq_id];
        const auto & pending = pending_h[seq_id];
        const auto & verify  = verify_h[seq_id];
        if (n_rows < 0 || pending.size() != (size_t) n_embd ||
                verify.size() != (size_t) n_rows * (size_t) n_embd) {
            return false;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        data.resize(sizeof(n_rows) + row_bytes + verify.size() * sizeof(float));

        size_t offset = 0;
        std::memcpy(data.data() + offset, &n_rows, sizeof(n_rows));
        offset += sizeof(n_rows);
        std::memcpy(data.data() + offset, pending.data(), row_bytes);
        offset += row_bytes;
        if (!verify.empty()) {
            std::memcpy(data.data() + offset, verify.data(), verify.size() * sizeof(float));
        }
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || n_embd <= 0) {
            return;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        if (data.size() < sizeof(int32_t) + row_bytes) {
            return;
        }

        int32_t n_rows = 0;
        std::memcpy(&n_rows, data.data(), sizeof(n_rows));
        if (n_rows < 0) {
            return;
        }

        const size_t verify_size = (size_t) n_rows * (size_t) n_embd;
        if (data.size() != sizeof(n_rows) + row_bytes + verify_size * sizeof(float)) {
            return;
        }

        pending_h[seq_id].resize(n_embd);
        std::memcpy(pending_h[seq_id].data(), data.data() + sizeof(n_rows), row_bytes);

        verify_h[seq_id].resize(verify_size);
        if (!verify_h[seq_id].empty()) {
            std::memcpy(verify_h[seq_id].data(), data.data() + sizeof(n_rows) + row_bytes, verify_h[seq_id].size() * sizeof(float));
        }
        verify_h_rows[seq_id] = n_rows;
    }

    bool need_embd_nextn() const override {
        return true;
    }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq, params.ngram_simple.size_m)
        , params(params.ngram_simple)
        , config(config)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-simple'\n");
        SPC_TRC("- size_n=%d, size_m=%d, min_hits=%d\n",
                this->params.size_n, this->params.size_m, this->params.min_hits);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(config.key_only ? COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K
            : COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, n_seq, config.size_value)
    {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }

        SPC_TRC("adding speculative implementation '%s'\n", common_speculative_type_to_str(this->type).c_str());
        SPC_TRC("- size_key=%d, size_value=%d, key_only=%d, min_hits=%d\n",
                config.size_key, config.size_value, config.key_only, config.min_hits);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        common_ngram_map_begin(config[seq_id], prompt);
    }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_ngram_map_draft(config[seq_id], *dp.prompt, dp.id_last, *dp.result);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_ASSERT((seq_id < (llama_seq_id) config.size()));

        if (is_other) {
            return;
        }

        common_ngram_map_accept(config[seq_id], n_accepted);
    }
};

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    common_params_speculative_ngram_mod params;

    // shared across all sequences
    common_ngram_mod mod;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // length of the last drafted n-gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        int n_low = 0;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq, params.ngram_mod.n_max)
        , params(params.ngram_mod)
        , mod(params.ngram_mod.n_match, 4*1024*1024)
        , verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        SPC_TRC("%s", "adding speculative implementation 'ngram-mod'\n");
        SPC_TRC("- n_match=%d, n_max=%d, n_min=%d\n",
                this->params.n_match, this->params.n_max, this->params.n_min);
        SPC_TRC("- mod size=%zu (%.3f MB)\n",
                mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            SPC_WRN("ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", this->params.n_match);
        }

        sinfos.resize(n_seq);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & sinfo = sinfos[seq_id];

        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;

        const size_t n = mod.get_n();
        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        sinfo.i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        SPC_TRC("ngram_mod occupancy = %zu/%zu (%.2f)\n", mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            SPC_WRN("ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", f, f_thold);

            mod.reset();
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;

        const size_t cur_len = prompt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (sinfo.i_last + 32 < cur_len) {
            for (size_t i = sinfo.i_last; i < cur_len - n; ++i) {
                mod.add(prompt.data() + i);
            }

            sinfo.i_last = cur_len - n;
        }

        result.resize(n + params.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < params.n_max; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // store length of drafted n-gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            return;
        }

        auto & sinfo = sinfos[seq_id];

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (f_acc < 0.25) {
                sinfo.n_low++;
                if (sinfo.n_low >= 5) {
                    if (verbose) {
                        SPC_TRC("low acceptance streak (%d) - resetting ngram_mod\n", sinfo.n_low);
                    }

                    mod.reset();
                    sinfo.n_low = 0;
                    sinfo.i_last = 0;
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }
};

struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    common_params_speculative_ngram_cache params;

    uint16_t n_draft;

    struct seq_info {
        size_t cache_size = 0; // number of tokens in n-gram cache

        common_ngram_cache ngram_cache_context;
        common_ngram_cache ngram_cache_dynamic;
        common_ngram_cache ngram_cache_static;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq, n_draft)
        , params(params.ngram_cache)
        , n_draft(n_draft)
    {
        const auto & ngram = params.ngram_cache;

        SPC_TRC("%s", "adding speculative implementation 'ngram-cache'\n");
        SPC_TRC("- n_draft=%d, cache_static=%s, cache_dynamic=%s\n",
                n_draft,
                ngram.lookup_cache_static.empty() ? "none" : ngram.lookup_cache_static.c_str(),
                ngram.lookup_cache_dynamic.empty() ? "none" : ngram.lookup_cache_dynamic.c_str());

        sinfos.resize(n_seq);

        if (!ngram.lookup_cache_static.empty()) {
            try {
                auto ngram_cache_static = common_ngram_cache_load(ngram.lookup_cache_static);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_static = ngram_cache_static;
                }
            } catch (const std::ifstream::failure &) {
                SPC_ERR("failed to open static lookup cache: %s\n", ngram.lookup_cache_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!ngram.lookup_cache_dynamic.empty()) {
            try {
                auto ngram_cache_dynamic = common_ngram_cache_load(ngram.lookup_cache_dynamic);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_dynamic = ngram_cache_dynamic;
                }
            } catch (const std::ifstream::failure &) {
                std::error_code ec;
                const bool exists = std::filesystem::exists(ngram.lookup_cache_dynamic, ec);
                if (!exists && !ec) {
                    // missing file is created on destruction
                    SPC_WRN("dynamic lookup cache file does not exist: %s, starting with empty cache\n",
                            ngram.lookup_cache_dynamic.c_str());
                } else {
                    SPC_ERR("failed to open dynamic lookup cache: %s\n", ngram.lookup_cache_dynamic.c_str());
                    GGML_ABORT("Couldn't read dynamic lookup cache");
                }
            }
        }
    }

    ~common_speculative_impl_ngram_cache() override {
        if (params.lookup_cache_dynamic.empty() || sinfos.empty()) {
            return;
        }

        auto & dynamic_cache = sinfos.front().ngram_cache_dynamic;
        for (auto & sinfo : sinfos) {
            common_ngram_cache_merge(dynamic_cache, sinfo.ngram_cache_context);
        }

        SPC_INF("saving dynamic lookup cache at %s\n", params.lookup_cache_dynamic.c_str());
        common_ngram_cache_save(dynamic_cache, params.lookup_cache_dynamic);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        sinfos[seq_id].cache_size = 0;
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        llama_tokens inp;
        inp.reserve(prompt.size() + 1);
        for (size_t j = 0; j < prompt.size(); ++j) {
            inp.push_back(prompt[j]);
        }
        inp.push_back(dparams.id_last);

        if (sinfo.cache_size < inp.size()) {
            // Update context ngram cache with the full history so n-grams
            // ending at the new tokens have their preceding context
            common_ngram_cache_update(
                    sinfo.ngram_cache_context,
                    LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    inp, inp.size() - sinfo.cache_size, false);
            sinfo.cache_size = inp.size();
        }

        result.push_back(dparams.id_last);

        common_ngram_cache_draft(
                inp, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                sinfo.ngram_cache_dynamic,
                sinfo.ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;

    std::vector<double> synth_probs;
};

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static std::unique_ptr<common_speculative_impl_ngram_cache> create_state_ngram_cache(
        const common_speculative_config & config,
        uint32_t n_seq) {
    uint16_t n_draft = 8; // TODO get from config?

    return std::make_unique<common_speculative_impl_ngram_cache>(config.params, n_seq, n_draft);
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:          return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:  return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:  return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:     return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:  return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:  return "draft-dspark";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2: return "draft-dflash2";
        case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: return "draft-lilicorr";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:  return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:   return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:     return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:   return "ngram-cache";
        default:                                    return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

std::vector<common_speculative_type> common_speculative_types_from_gguf(const std::string & path) {
    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    gguf_context_ptr gguf_ctx(gguf_init_from_file(path.c_str(), gguf_params));
    if (!gguf_ctx) {
        return {};
    }

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return {};
    }

    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    if (arch != "dflash") {
        const uint32_t block_count = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), (arch + ".block_count").c_str()));

        if (gguf_find_tensor(gguf_ctx.get(), ("blk." + std::to_string(block_count - 1) + ".nextn.eh_proj.weight").c_str()) >= 0) {
            return { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        }

        return {};
    }

    // the Markov head distinguishes draft-dspark from draft-dflash
    const auto type = gguf_find_tensor(gguf_ctx.get(), "markov_w1.weight") >= 0
                    ? COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK
                    : COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;

    SPC_INF("auto-detected speculative type '%s' from the draft model metadata\n", common_speculative_type_to_str(type).c_str());

    return { type };
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

int32_t common_speculative_n_max(const common_params_speculative * spec) {
    int32_t n_max = 0;

    for (const auto type : spec->types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                n_max = std::max(n_max, std::max(0, spec->draft.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                n_max = std::max(n_max, (int32_t) spec->ngram_simple.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k4v.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                n_max = std::max(n_max, std::max(0, spec->ngram_mod.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                n_max = std::max(n_max, (int32_t) 8);
                break;
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    return n_max;
}

int32_t common_speculative_n_max(const common_speculative * spec) {
    int32_t n_max = 0;

    if (spec == nullptr) {
        return n_max;
    }

    for (const auto & impl : spec->impls) {
        n_max = std::max(n_max, std::max(0, impl->n_max));
    }

    return n_max;
}

std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max) {
    const bool has_length = spec->synth_len != -1.0;
    const bool has_rates  = !spec->synth_rates.empty();

    if (!has_length && !has_rates) {
        return {};
    }
    if (has_length && has_rates) {
        throw std::invalid_argument("synthetic acceptance length and rates are mutually exclusive");
    }

    if (n_max <= 0) {
        throw std::invalid_argument("synthetic acceptance requires at least one speculative token");
    }

    if (has_rates) {
        const auto & rates = spec->synth_rates;
        if (rates.size() != (size_t) n_max) {
            throw std::invalid_argument(string_format(
                    "synthetic acceptance rates must contain %d values, got %zu", n_max, rates.size()));
        }

        for (size_t i = 0; i < rates.size(); ++i) {
            if (!std::isfinite(rates[i]) || rates[i] < 0.0 || rates[i] > 1.0) {
                throw std::invalid_argument("synthetic acceptance rates must be finite and within [0, 1]");
            }
            if (i > 0 && rates[i] > rates[i - 1]) {
                throw std::invalid_argument("synthetic acceptance rates must be monotonically non-increasing");
            }
        }

        return rates;
    }

    const double length = spec->synth_len;
    const double length_max = (double) n_max + 1.0;
    if (!std::isfinite(length) || length < 1.0 || length > length_max) {
        throw std::invalid_argument(string_format(
                "synthetic acceptance length must be finite and within [1, %.0f]", length_max));
    }

    double p = 0.0;
    if (length == length_max) {
        p = 1.0;
    } else if (length > 1.0) {
        double p_min = 0.0;
        double p_max = 1.0;
        for (int i = 0; i < 32; ++i) {
            const double p_mid = 0.5 * (p_min + p_max);
            double sum = 0.0;
            double term = p_mid;
            for (int32_t j = 0; j < n_max; ++j) {
                sum += term;
                term *= p_mid;
            }

            if (sum < length - 1.0) {
                p_min = p_mid;
            } else {
                p_max = p_mid;
            }
        }
        p = 0.5 * (p_min + p_max);
    }

    std::vector<double> rates;
    rates.reserve(n_max);
    double rate = p;
    for (int32_t i = 0; i < n_max; ++i) {
        rates.push_back(rate);
        rate *= p;
    }

    return rates;
}

const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec) {
    GGML_ASSERT(spec);
    return spec->synth_probs;
}

// Pick the GPU/IGPU with the most free VRAM right now (runtime query). nullptr if there is none.
static ggml_backend_dev_t common_pick_most_free_gpu(size_t & best_free) {
    ggml_backend_dev_t best = nullptr;
    best_free = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        if (best == nullptr || free > best_free) {
            best      = dev;
            best_free = free;
        }
    }
    return best;
}

// Resolve the default drafter device (no -devd, no --device) and STORE it in params.speculative.draft.devices.
// Call this AFTER the target model is loaded: free VRAM is then measured with the target placed. The server
// calls it once before building the drafter params, so both stream contexts use the same stored device.
// common_base_params_to_speculative() before that point (the fit budget runs pre-load) only uses a
// non-stored pre-load estimate (it can differ from the post-load pick).
void common_resolve_drafter_devices(common_params & params) {
    if (!params.speculative.has_dft() || !params.speculative.draft.devices.empty() || !params.devices.empty()) {
        return;
    }
    size_t best_free = 0;
    ggml_backend_dev_t best = common_pick_most_free_gpu(best_free);
    if (best != nullptr) {
        params.speculative.draft.devices = { best, nullptr }; // nullptr-terminated, as parse_device_list() builds it
        LOG_INF("%s: no -devd or --device: drafter placed on %s (most free VRAM after target load: %zu MiB)\n",
                __func__, ggml_backend_dev_name(best), best_free / 1024 / 1024);
    }
}

common_params common_base_params_to_speculative(const common_params & params) {
    const bool has_draft = params.speculative.has_dft();

    const auto & params_spec = params.speculative.draft;
    common_params result = params;

    result.embedding    = false;
    result.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;

    if (has_draft) {
        // default to global devices value (--device is inherited by result as-is)
        if (!params_spec.devices.empty()) {
            result.devices           = params_spec.devices;
        } else if (params.devices.empty()) {
            // not resolved yet (fit budget, pre-load): non-stored estimate; the server stores the post-load pick
            size_t best_free = 0;
            ggml_backend_dev_t best = common_pick_most_free_gpu(best_free);
            if (best != nullptr) {
                result.devices = { best, nullptr };
            }
        }
        result.model                 = params_spec.mparams;
        // MAD-LAB: sidecars belong to the target GGUF; a separate draft model
        // must not pick up the target's Engram tables.
        result.model_sidecars.clear();
        result.model_sidecar_ptrs.clear();
        result.n_gpu_layers          = params_spec.n_gpu_layers;
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;

        // MAD-LAB: a sidecar draft must never inherit the target's split mode.
        //
        // split_mode is a top-level common_params field, not part of
        // common_params_model, so `result = params` above carries the target's
        // -sm through even though result.devices has just been replaced by the
        // draft's own -devd list. Under -sm tensor that makes
        // llama_prepare_model_devices() wrap the draft's devices in a SECOND Meta
        // device -- a degenerate one-device Meta for a single-GPU `-devd` -- with its own
        // split-state userdata, distinct from the target's Meta device.
        //
        // Two different Meta devices in one scheduler is not a supported state. The
        // draft's meta buffers hold 1 simple buffer while the target's meta backend
        // indexes 2, so the first draft decode aborts in
        // ggml_backend_meta_buffer_simple_tensor() at ggml-backend-meta.cpp:476.
        //
        // The draft is a small standalone model that wants to sit whole on its own
        // device; tensor-parallelising it would add an AllReduce per layer to a
        // latency-critical path for no bandwidth win. There is also no CLI surface
        // to request it (there is no -smd to pair with -devd). LAYER is the default
        // and the right answer: the borrowed target tensors still run
        // tensor-parallel on the target's Meta backend, which the draft context
        // co-schedules (see the MAD-LAB note in llama_context's backend init).
        result.split_mode = LLAMA_SPLIT_MODE_LAYER;

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
            result.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }
    }

    result.cache_type_k  = params_spec.cache_type_k;
    result.cache_type_v  = params_spec.cache_type_v;
    // MAD-LAB: reserve one output row per sequence plus the largest speculative block.
    //
    // 2026-08-03: that budget is NOT sufficient. It covers only the decode-time
    // draft block, but the DS4/DSpark PREFILL path requests output rows at prompt
    // positions too -- measured 223 rows on the first prompt-processing call of a
    // 739-token prompt, against a budget of n_parallel*(1+n_max) ~= 28 -- which
    // trips llama-context.cpp:2435 and aborts the server mid-request. It only ever
    // appeared to work because every prior measurement used a ~5-token prompt that
    // fit under the budget by accident.
    //
    // n_batch is the host-buffer / encoder ceiling (output_reserve asserts against
    // it). It is NOT free: sched_reserve sizes the GPU logits tensor to
    // min(n_ubatch, n_outputs_max). Draft graphs now cap that reserve separately
    // (draft_graph_n_outputs) so this ceiling does not materialize
    // n_vocab*n_ubatch*4 of dead logits.
    result.n_outputs_max = params.n_batch;

    // 2026-08-10 upstream sync: upstream sets n_outputs_max_per_seq = 1 here.
    // We deliberately do NOT. That cparam is enforced by a hard abort in
    // llama_context::decode (the seq_output_count check), so 1 would reinstate
    // exactly the failure the block above removed, only relocated from a global
    // ceiling to a per-sequence one: upstream's draft loop samples one token per
    // sequence per step, while DFlash/DSpark draft a whole BLOCK per sequence and
    // the prefill path measured 223 output rows for a single sequence.
    // Leaving it 0 means "no per-seq limit beyond n_outputs_max" (llama-context
    // resolves 0 to cparams.n_outputs_max), which is the pre-sync behaviour.
    result.n_outputs_max_per_seq = 0;

    if (params_spec.n_ubatch > 0) {
        result.n_ubatch = params_spec.n_ubatch;
    }

    // the MoE cache is only used by the target context
    result.moe_cache_size = 0;

    // dflash/dspark decode the whole noise block in a single pass and sample every block position on the backend
    // TODO: refactor such properties to be announced by the speculative types
    //       something like `struct common_speculative_type_props common_speculative_type_get_props(...);`
    const bool has_block_draft = std::any_of(
        params.speculative.types.begin(), params.speculative.types.end(),
        [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH || t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 || t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
        });
    if (has_block_draft) {
        // per-seq output positions: DFlash decodes anchor + n_max masks (n_max + 1); DSpark n_max -> +1 covers both
        const int32_t per_seq = std::max(1, params_spec.n_max + 1);
        result.n_outputs_max = params.n_parallel * per_seq;
        if (params_spec.backend_sampling) {
            result.n_outputs_max_per_seq = per_seq;
        }
    }

    return result;
}

struct common_speculative_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top
    llama_model_ptr   model;
    llama_context_ptr context;
};

common_speculative_init_result::common_speculative_init_result(
    common_params & params,
      llama_model * model_tgt,
    llama_context * ctx_tgt) :
    pimpl(new impl{}) {
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp = std::find(params.speculative.types.begin(),
                                    params.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();
    // MAD-LAB: DSpark may live inside the target GGUF or in a sidecar.
    const bool spec_dspark = std::find(params.speculative.types.begin(),
                                       params.speculative.types.end(),
                                       COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) != params.speculative.types.end();
    const bool spec_dspark_self = spec_dspark && !has_draft &&
                                  llama_model_n_layer_nextn(model_tgt) > 0;
    const bool spec_self = spec_mtp || spec_dspark_self;
    GGML_ASSERT(has_draft || spec_self);
    // MAD-LAB: end

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    // Draft decoding emits at most the anchor plus n_max tokens per sequence.
    // Cap the graph's output-row budget (n_outputs_max_per_seq) to that --
    // is_draft_ctx()'s draft_graph_n_tokens()/draft_graph_n_outputs() in
    // llama-context.cpp already derive the *reserved* graph size (and the
    // live LM-head row count) from n_outputs_max_per_seq, clamped again to
    // llm_graph_logit_row_cap (32). That reserve does NOT read cparams.n_ubatch
    // directly -- see llama-context.cpp:1174-1175 -- so it is unaffected by
    // whatever n_ubatch is left at below.
    //
    // 2026-09-12 WP_MTP_PREFILL_COST: cparams.n_ubatch here used to be clamped
    // to the same n_draft_tokens (<= 5 for --spec-draft-n-max 4), on the
    // reasoning above ("keep prompt processing within the same startup graph
    // reserve") -- but the reserve was already independent of n_ubatch, so that
    // clamp bought nothing and cost everything: cparams.n_ubatch is also the
    // chunk size llama_context::decode() uses to split an incoming batch
    // (memory->init_batch(*balloc, cparams.n_ubatch, ...), llama-context.cpp
    // ~3603-3614). common_speculative_impl_draft_mtp::process() feeds the
    // draft context ctx_tgt's per-target-ubatch catch-up batch (up to the
    // TARGET's n_ubatch, e.g. 2048) in one llama_decode(ctx_dft, batch) call;
    // with ctx_dft's n_ubatch clamped to 5 that call was silently exploded
    // into ceil(n_tokens/5) sub-batches -- ~410 per 2048-token target ubatch,
    // ~3200 for a 16k prompt -- each a full graph build + backend-sched launch
    // for a chunk almost entirely below the wavefront/launch-overhead floor.
    // That serialized, launch-bound loop (not the actual one-layer compute,
    // which is cheap) is what was measured as a 26-31% prefill throughput hit
    // on Qwen3.8-27B draft-mtp vs. no-spec. Leaving n_ubatch at its normal
    // (target-matching) value lets that catch-up batch run as ~1 big ubatch
    // instead of hundreds of tiny ones. KV contents and accepted-token
    // selection are unchanged: the decode-time draft loop
    // (common_speculative_impl_draft_mtp::draft()) still only ever submits
    // n_max+1 tokens per call regardless of how large n_ubatch is (larger
    // capacity, not larger use), and the LM-head/output-row cap governing what
    // draft() reads back is n_outputs_max_per_seq, set below exactly as before.
    if ((has_draft || spec_self) && params.speculative.draft.n_max_explicit) {
        const uint32_t n_draft_tokens = (uint32_t) std::max<int64_t>(
                1, (int64_t) params.speculative.draft.n_max + 1);
        cparams.n_outputs_max_per_seq = n_draft_tokens;
    }

    // 2026-09-12 scratch-bound-and-draft-vram-0912 (fixes the load-time OOM
    // 38a88719e introduced): 38a88719e removed the (n_max+1)-token n_ubatch
    // clamp above to stop common_speculative_impl_draft_mtp::process()'s
    // prompt catch-up (up to the TARGET's n_ubatch tokens, e.g. 2048, in one
    // llama_decode(ctx_dft, batch) call) from being silently exploded into
    // ceil(n_tokens/5) ~410 tiny sub-batch graph builds per target ubatch --
    // that fixed the 26-31% prefill regression (mtp-draft-prefill-cost-0912.txt)
    // but broke a load-time invariant: is_draft_ctx()'s draft_graph_n_tokens()
    // (llama-context.cpp, used by sched_reserve()) sizes the draft ctx's
    // RESERVED compute-buffer graph WIDTH (attention scratch, FFN
    // intermediate -- not just logit rows, those stay capped separately via
    // n_outputs_max_per_seq / cap_lm_head_rows) from n_outputs_max_per_seq
    // (5), on the assumption process_ubatch() would never see more than
    // n_max+1 tokens in one call. With the clamp gone, the catch-up call
    // really does build/execute a graph up to cparams.n_ubatch tokens wide
    // (2048) -- ~400x the reserved width -- so the backend scheduler has to
    // grow the compute buffer on the fly the first time that happens. On the
    // tight device in this alias (little free VRAM once the target's KV +
    // weight split lands) that on-the-fly growth is exactly the observed
    // "allocating 488.00 MiB on device N: cudaMalloc failed" load abort.
    //
    // Fix: reintroduce an n_ubatch cap for the draft ctx -- big enough to
    // keep the catch-up sub-batch count sane (still far fewer than the
    // pre-38a88719e ~410/target-ubatch) while keeping the RESERVED compute
    // buffer small enough to fit the tight device. draft_graph_n_tokens() is
    // changed alongside this (llama-context.cpp) to size the reserve from
    // cparams.n_ubatch instead of n_outputs_max_per_seq, so the reserve and
    // the live graph width agree again -- no runtime buffer growth, no OOM.
    // Configurable via WP_MTP_DRAFT_UBATCH so it can be measured; default 256
    // (8 catch-up sub-batches per 2048-token target ubatch, vs. ~410
    // pre-38a88719e and 1 -- but OOM-prone -- immediately post-38a88719e).
    // Decode-time draft width (n_max+1 = 5 tokens/step) and draft KV contents
    // are untouched: cparams.n_ubatch only bounds catch-up chunk size and
    // reserve sizing, never the per-step draft() call.
    if (has_draft || spec_self) {
        static const uint32_t wp_mtp_draft_ubatch = [] {
            const char * env = std::getenv("WP_MTP_DRAFT_UBATCH");
            if (env != nullptr && env[0] != '\0') {
                const long v = std::strtol(env, nullptr, 10);
                if (v > 0) {
                    return (uint32_t) v;
                }
            }
            return (uint32_t) 256;
        }();
        cparams.n_ubatch = std::min(cparams.n_ubatch, wp_mtp_draft_ubatch);
        // Block drafters (DFlash/DSpark) cap n_outputs_max at n_parallel*(n_max+1)
        // for the decode step, but the prompt catch-up encodes up to n_ubatch rows
        // per call (see the chunk loop in process()), and output_reserve asserts
        // against n_outputs_max -- a 256-row chunk vs an 8-row budget aborted DS4.1
        // on its first prompt. Cover the chunk; the host rows cost n_vocab*n_ubatch*4.
        cparams.n_outputs_max = std::max(cparams.n_outputs_max, cparams.n_ubatch);
    }

    // MAD-LAB: select the graph for an in-model DSpark context.
    if (spec_mtp) {
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    } else if (spec_dspark_self) {
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_DSPARK;
    }
    // MAD-LAB: end

    // the draft context holds as many tokens per sequence as the target context
    cparams.n_ctx = llama_n_ctx(ctx_tgt);

    // note: for small models maybe we can set this to the maximum possible draft from all speculative types
    //       the extra memory for small models is likely negligible?
    cparams.n_rs_seq  = 0;
    cparams.ctx_other = ctx_tgt;
    // Inkling rnn_hidden DSpark reads f_rnn rows through the embeddings channel of the injection decode: only the
    // flagged rows may be outputs (else every injected row is, which trips the per-seq backend-sampling limit and
    // costs a full logits projection per committed token). Harmless for other drafters (they flag their rows).
    cparams.embd_sparse_outputs = true;

    std::string model_path;
    if (has_draft) {
        model_path = params.speculative.draft.mparams.path;
        LOG_INF("%s: loading draft model '%s'\n", __func__, model_path.c_str());

        // The draft is a whole standalone model: never inherit the target's
        // cross-machine pipeline band. common_base_params_to_speculative() does
        // `result = params` and then overrides only result.model (a
        // common_params_model), but pipeline_layer_first/last are top-level
        // common_params fields, so they survive into the draft's mparams via
        // common_model_params_to_llama(). A banded head then rejects the draft at
        // llama-model.cpp:2514, whose layer range lies outside the target's band.
        //
        // This is also what severs the segment-manifest coupling: the manifest
        // itself is only ever read from params_base in the server, and the sole way
        // it reaches the draft is that the head sets pipeline_layer_first/last from
        // it (server-context.cpp:1675). Clearing them here is the complete fix.
        mparams.pipeline_layer_first = -1;
        mparams.pipeline_layer_last  = -1;

        // get_paths() covers a sharded draft; model_path (above) is its first path, used for logs.
        llama_model * model_dft = common_model_load(params.speculative.draft.mparams.get_paths(), mparams);
        if (model_dft == NULL) {
            LOG_ERR("%s: failed to load draft model, '%s'\n", __func__, model_path.c_str());
            return;
        }

        pimpl->model.reset(model_dft);

        // MAD-LAB: a sidecar draft that ships no LM head cannot produce logits in its own
        // graph. Its decoder stops after output_norm and exports the hidden state, which
        // the driver then projects through the target's head.
        //
        // That export rides the NEXTN channel (res->t_h_nextn), which the DFlash impl
        // already turns on with llama_set_embeddings_nextn(), so nothing extra is needed
        // here. Deliberately NOT cparams.embeddings: build_pooling() gates only on that
        // flag and would then run on this arch's encoder graph, which never sets t_embd.
        if (!llama_model_has_output_head(model_dft)) {
            LOG_INF("%s: draft has no LM head -- it will borrow the target's output projection via ctx_other, "
                    "or (DSpark sidecar only) export the hidden state via the nextn channel\n", __func__);

            // The nextn copy in llama_context::decode is guarded on pooling being NONE.
            // The DFlash arm already depends on that for its confidence read, but it was
            // only ever inherited from the defaults; make it explicit, because the hidden
            // state the whole services path is built on now rides the same guard. A draft
            // context never wants pooling, so this is unconditionally right here.
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;

            // MAD-LAB: under -sm tensor the target's head is Meta-split, which this draft's
            // single-device scheduler cannot place. WP_DFLASH_BORROW_META=1 gives the draft
            // its own device-local copy of the head (no-op otherwise).
            llama_model_localize_borrowed_head(model_dft, model_tgt);
        }

        llama_context * ctx_dft = llama_init_from_model(model_dft, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    // MAD-LAB: create the second context on the target for MTP or in-model DSpark.
    } else if (spec_self) {
        model_path = params.model.path;

        LOG_INF("%s: creating MTP draft context against the target model '%s'\n", __func__, model_path.c_str());

        llama_context * ctx_dft = llama_init_from_model(model_tgt, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    }
    // MAD-LAB: end
}

common_speculative_init_result::~common_speculative_init_result() = default;

llama_model * common_speculative_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_speculative_init_result::context() {
    return pimpl->context.get();
}

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt) {
    return std::make_unique<common_speculative_init_result>(params, model_tgt, ctx_tgt);
}

common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft) {
    const int64_t per_seq = 1 + (int64_t) std::max(0, n_draft);
    const int64_t total   = (int64_t) n_parallel * per_seq;

    return {
        /* .total   = */ (int32_t) std::min<int64_t>(n_batch, total),
        /* .per_seq = */ (int32_t) std::min<int64_t>(n_batch, per_seq),
    };
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);

        auto add_config_if_enabled = [&](common_speculative_type type, bool available = true) {
            if (available && (enabled_configs & (1u << type))) {
                configs.emplace_back(type, params);
            }
        };

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 13);

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE);

        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_MTP,    params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH, params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK, params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2, params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR, params.draft.ctx_dft != nullptr);
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    for (const common_speculative_config & config : configs) {
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(
                        config.params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(
                        config.params, n_seq, config.type));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram = */ ngram_size_key,
                    /* .size_mgram = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k4v), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                impls.push_back(create_state_ngram_cache(config, n_seq));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    // the n-gram drafters ignore p_min, and DSpark uses it as the cutoff of its confidence head
    const bool uses_p_min = std::any_of(configs.begin(), configs.end(), [](const common_speculative_config & c) {
        switch (c.type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                return false;
            default:
                return true;
        }
    });

    if (params.draft.probabilistic && params.draft.p_min > 0.0f && uses_p_min) {
        LOG_WRN("%s: --spec-draft-p-min %.2f stops sampled drafts early, consider setting it to 0 with --spec-draft-sampling probabilistic\n",
                __func__, (double) params.draft.p_min);
    }

    common_speculative_ptr result(new common_speculative {
        /* .dparams     = */ common_speculative_draft_params_vec(n_seq),
        /* .impls       = */ std::move(impls),
        /* .impl_last   = */ std::vector<common_speculative_impl *>(n_seq, nullptr),
        /* .synth_probs = */ {},
    });

    const int32_t n_max_configured = common_speculative_n_max(&params);
    const int32_t n_max_effective  = common_speculative_n_max(result.get());
    const auto rates = common_speculative_synth_rates_resolve(&params, n_max_effective);

    std::vector<std::string> rates_str;
    rates_str.reserve(rates.size());
    result->synth_probs.reserve(rates.size());
    double rate_prev = 1.0;
    double acceptance_length = 1.0;
    for (const double rate : rates) {
        result->synth_probs.push_back(rate_prev > 0.0 ? rate / rate_prev : 0.0);
        rates_str.push_back(string_format("%.6g", rate));
        rate_prev = rate;
        acceptance_length += rate;
    }
    if (!result->synth_probs.empty()) {
        SPC_WRN("%s", "synthetic speculative acceptance is enabled for benchmarking; generated output is not valid\n");
        if (n_max_effective != n_max_configured) {
            SPC_WRN("synthetic acceptance draft limit was reduced from %d to %d by the initialized speculative implementations\n",
                    n_max_configured, n_max_effective);
        }
        SPC_INF("synthetic acceptance: n_max = %zu, mean length = %.6f, rates = [%s]\n",
                rates.size(), acceptance_length, string_join(rates_str, ", ").c_str());
    }

    return result.release();
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    delete spec;
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        llama_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (llama_seq_id) spec->dparams.size());

    return spec->dparams[seq_id];
}

void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    common_spec_adapt_get().reset_seq((int) seq_id); // DSPARK_ADAPT: new generation, calibration stays

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(seq_id, prompt);
        impl->n_call_begin++;
    }
}

void common_speculative_reset(common_speculative * spec, llama_seq_id seq_id) {
    if (spec == nullptr || seq_id < 0 || seq_id >= (llama_seq_id) spec->dparams.size()) {
        return;
    }

    spec->dparams[seq_id] = {};
    spec->impl_last[seq_id] = nullptr;

    for (auto & impl : spec->impls) {
        impl->reset(seq_id);
    }
}

bool common_speculative_process(common_speculative * spec, const llama_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->process(batch);
    }

    return result;
}

bool common_speculative_process(common_speculative * spec, const common_batch & batch) {
    const int32_t n = batch.size();
    if (n == 0) {
        return common_speculative_process(spec, llama_batch {});
    }

    const bool   has_token = batch.has_token();
    const bool   has_embd  = batch.has_embd();
    const size_t n_embd    = has_embd ? batch.tokens[0].embd.n_rows * batch.tokens[0].embd.n_embd : 0;

    std::vector<llama_token>               token(n);
    std::vector<float>                     embd(n_embd * n);
    std::vector<llama_pos>                 pos(n);
    std::vector<int32_t>                   n_seq_id(n);
    std::vector<std::vector<llama_seq_id>> seq_ids(n);
    std::vector<llama_seq_id *>            seq_id(n);
    std::vector<int8_t>                    logits(n);

    for (int32_t i = 0; i < n; ++i) {
        const auto & t = batch.tokens[i];
        token[i] = t.id;
        pos[i]   = t.pos[0];
        if (has_embd) {
            std::memcpy(embd.data() + (size_t) i * n_embd, t.embd.data, n_embd * sizeof(float));
        }
        seq_ids[i].push_back(t.seq_id);
        seq_ids[i].insert(seq_ids[i].end(), t.seq_ids_extra.begin(), t.seq_ids_extra.end());
        n_seq_id[i] = (int32_t) seq_ids[i].size();
        seq_id[i]   = seq_ids[i].data();
        logits[i]   = t.output;
    }

    llama_batch b = {};
    b.n_tokens = n;
    b.token    = has_token ? token.data() : nullptr;
    b.embd     = has_embd  ? embd.data()  : nullptr;
    b.pos      = pos.data();
    b.n_seq_id = n_seq_id.data();
    b.seq_id   = seq_id.data();
    b.logits   = logits.data();

    return common_speculative_process(spec, b);
}

bool common_speculative_flush_prefill(common_speculative * spec) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->flush_pending();
    }

    return result;
}

bool common_speculative_reset_on_continuation(const common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }
    for (const auto & impl : spec->impls) {
        if (impl->reset_on_continuation()) {
            return true;
        }
    }
    return false;
}

int32_t common_speculative_prompt_tail(const common_speculative * spec) {
    if (spec == nullptr || spec->impls.empty()) {
        return 0;
    }
    int32_t tail = INT32_MAX;
    for (const auto & impl : spec->impls) {
        tail = std::min(tail, impl->prompt_tail()); // any full-prompt impl (0) wins
    }
    return tail;
}

bool common_speculative_need_embd_nextn(common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->need_embd_nextn()) {
            return true;
        }
    }

    return false;
}

size_t common_speculative_last_n_draft_decodes(const common_speculative * spec) {
    if (spec == nullptr) {
        return 0;
    }

    size_t total = 0;
    for (auto & impl : spec->impls) {
        total += impl->n_decode_calls_last;
    }
    return total;
}

common_speculative_wp_prefill_call_stats common_speculative_wp_prefill_last_call_stats(const common_speculative * spec) {
    common_speculative_wp_prefill_call_stats result;
    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result.a_sync_ns   += impl->wp_pp_a_sync_ns;
        result.b_copy_ns   += impl->wp_pp_b_copy_ns;
        result.c_decode_ns += impl->wp_pp_c_decode_ns;
        result.c_n_chunks  += impl->wp_pp_c_n_chunks;
        result.c_n_tokens  += impl->wp_pp_c_n_tokens;
    }
    return result;
}

static void common_speculative_capture_draft(const common_speculative_impl * impl,
                                              llama_seq_id seq_id,
                                              const llama_tokens & tokens) {
    static FILE * file = []() -> FILE * {
        const char * path = std::getenv("WP_DRAFT_CAPTURE");
        if (path == nullptr || path[0] == '\0') {
            return nullptr;
        }
        FILE * result = std::fopen(path, "ab");
        if (result == nullptr) {
            return nullptr;
        }
        return result;
    }();
    static uint64_t block_id = 0;
    static bool header_written = false;
    if (file == nullptr || impl == nullptr || tokens.empty()) {
        return;
    }
    const float * embeddings = nullptr;
    int32_t n_embd = 0;
    if (!impl->get_draft_capture(seq_id, embeddings, n_embd) || n_embd <= 0 || embeddings == nullptr ||
            tokens.size() * (size_t) n_embd > SIZE_MAX / sizeof(float)) {
        return;
    }
    if (!header_written) {
        std::fseek(file, 0, SEEK_END);
        if (std::ftell(file) == 0) {
            const uint32_t header[4] = { 0x31445057u, 1u, (uint32_t) n_embd, 1u };
            std::fwrite(header, sizeof(header), 1, file);
        }
        header_written = true;
    }
    const uint32_t marker = 0x31445257u;
    const uint64_t id = block_id++;
    const uint32_t n_drafted = (uint32_t) tokens.size();
    std::fwrite(&marker, sizeof(marker), 1, file);
    std::fwrite(&id, sizeof(id), 1, file);
    std::fwrite(&n_drafted, sizeof(n_drafted), 1, file);
    std::fwrite(tokens.data(), sizeof(llama_token), tokens.size(), file);
    std::fwrite(embeddings, sizeof(float), tokens.size() * (size_t) n_embd, file);
    std::fflush(file);
}

void common_speculative_draft(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    auto & dparams = spec->dparams;

    {
        int n_drafting = 0;

        for (auto & dp : dparams) {
            GGML_ASSERT(!dp.drafting || dp.result->empty());

            if (dp.drafting) {
                n_drafting++;

                // MAD-LAB: a stale stochastic draft distribution must never be paired with a new draft
                if (dp.dspark_q) {
                    dp.dspark_q->clear();
                }
            }
        }

        if (n_drafting == 0) {
            return;
        }
    }

    static const bool lookup_priced = [] { const char * e = std::getenv("DFLASH2_LOOKUP"); return e && e[0] == '1'; }();
    for (auto & impl : spec->impls) {
        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(dparams);
            impl->n_call_draft++;
        }

        // DFLASH2_LOOKUP: park the n-gram draft (at most 7 tokens) and keep the slot drafting for the next impl
        const bool is_ngram = impl->type == COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE || impl->type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K ||
                              impl->type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V || impl->type == COMMON_SPECULATIVE_TYPE_NGRAM_MOD ||
                              impl->type == COMMON_SPECULATIVE_TYPE_NGRAM_CACHE;
        if (lookup_priced && is_ngram) {
            for (auto & dp : dparams) {
                if (!dp.drafting || dp.result == nullptr || dp.result->empty()) {
                    continue;
                }
                if (dp.result_lookup) {
                    *dp.result_lookup = std::move(*dp.result);
                    if (dp.result_lookup->size() > 7) dp.result_lookup->resize(7);
                }
                dp.result->clear();
                if (dp.result_q) dp.result_q->clear();
            }
            continue;
        }

        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            auto & result = *dp.result;

            // a new draft has been sampled
            if (dp.drafting && !result.empty()) {
                dp.drafting = false;

                if (dp.n_max > 0) {
                    if (!result.empty() && (int) result.size() > dp.n_max) {
                        SPC_DBG("truncating draft to %d tokens\n", dp.n_max);
                        result.resize(dp.n_max);

                        // trim the candidates only if the drafter produced them (n-gram drafters do not)
                        if (dp.result_q && !dp.result_q->empty()) {
                            dp.result_q->resize(dp.n_max);
                        }
                    }
                }

                if (!result.empty()) {
                    SPC_DBG("called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n",
                            common_speculative_type_to_str(impl.get()->type).c_str(), dp.prompt->size(),
                            impl.get()->n_call_draft, result.size());

                    // remember which implementation was used
                    spec->impl_last[seq_id] = impl.get();

                    impl->n_gen_drafts++;
                    impl->n_gen_tokens += result.size();
                    common_speculative_capture_draft(impl.get(), seq_id, result);
                }
            }

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    // these sequences failed to generate a draft
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];

        if (dp.drafting) {
            dp.drafting = false;
        }
    }

    // covers the injection decodes of the verify batch since the last call, plus this block draft
    if (dspark_step_timing_on()) {
        const uint64_t n_calls = g_dspark_drafter_calls.exchange(0, std::memory_order_relaxed);
        const uint64_t n_us    = g_dspark_drafter_us.exchange(0, std::memory_order_relaxed);
        if (n_calls > 0) {
            LOG_INF("DSPARK_STEP_TIMING drafter_decodes=%" PRIu64 " drafter_host_ms=%.3f\n",
                    n_calls, (double) n_us / 1e3);
        }
    }
}

void common_speculative_accept(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted) {
    common_speculative_impl * impl = spec->impl_last[seq_id];

    if (impl == nullptr) {
        GGML_ASSERT(n_accepted == 0);
        return;
    }

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);

        if (impl->n_acc_tokens_per_pos.size() < n_accepted) {
            impl->n_acc_tokens_per_pos.resize(n_accepted, 0);
        }

        for (size_t i = 0; i < n_accepted; ++i) {
            impl->n_acc_tokens_per_pos[i]++;
        }

        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        impl->accept(seq_id, n_accepted, false);
        impl->n_call_accept++;
    }

    // accept with the rest of the implementations, using is_other == true
    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            impl_other->accept(seq_id, n_accepted, true);
        }
    }
}

bool common_speculative_chain_adopt(common_speculative * spec, llama_seq_id seq_id, llama_pos P, llama_token bonus) {
    if (spec == nullptr || seq_id < 0 || seq_id >= (llama_seq_id) spec->dparams.size() || P < 1) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (!impl->chain_adopt(seq_id, P)) {
            continue;
        }

        auto & dp = spec->dparams[seq_id];
        dp.pos0    = P;
        dp.id_last = bonus;
        return true;
    }

    return false;
}

// TODO: support the case of more than one speculative implementations having a state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->get_state(seq_id, data)) {
            return true;
        }
    }

    return false;
}

void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->set_state(seq_id, data);
    }
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        std::string str_stats;
        if (impl->n_call_accept > 0) {
            const double mean =
                1.0 + (double) impl->n_acc_tokens / (double) impl->n_call_accept;
            std::ostringstream tmp;
            tmp << std::fixed << std::setprecision(3);
            for (size_t i = 0; i < impl->n_acc_tokens_per_pos.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << (double) impl->n_acc_tokens_per_pos[i] / (double) impl->n_call_accept;
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << mean;
            str_stats = ", #mean acc len = " + oss.str() + ", #acc rate/pos = (" + tmp.str() + ")";
        }

        if (!impl->n_draft_len_hist.empty()) {
            std::ostringstream tmp;
            for (size_t i = 0; i < impl->n_draft_len_hist.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << i << ":" << impl->n_draft_len_hist[i];
            }
            str_stats += ", #draft len hist = (" + tmp.str() + ")";
        }
        if (!impl->n_draft_conf_count.empty()) {
            std::ostringstream tmp;
            // scientific, not fixed: a saturated-sigmoid mean (~1e-5) and a true 0.0
            // are indistinguishable at %.3f, and that distinction is the whole point
            // of this counter on the dspark arm.
            tmp << std::scientific << std::setprecision(3);
            for (size_t i = 0; i < impl->n_draft_conf_count.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << (double) impl->n_draft_conf_sum[i] / (double) impl->n_draft_conf_count[i];
            }
            str_stats += ", #draft conf/pos = (" + tmp.str() + ")";
        }

        // MAD-LAB / multi-sequence-safe: nonzero here means a ragged ubatch reached the
        // DSpark Markov head despite the draft context's load-time n_ubatch guard (see
        // common_speculative_impl_draft_dflash's constructor) -- that call's confidence
        // was forced to 0 rather than served stale, but the invariant that's supposed to
        // make this impossible was violated somewhere. Treat any nonzero value here as a
        // bug to chase down, not a tuning knob.
        if (impl->n_markov_ragged_skipped > 0) {
            str_stats += ", #markov ragged skipped = " + std::to_string(impl->n_markov_ragged_skipped);
        }

        // Promoted from TRC to INF (2026-08-16), alongside the server-side "acc per pos"
        // line. This counter (n_acc_tokens_per_pos) is tallied independently of the
        // server's n_accepted_per_pos, so having both visible gives a cross-check: if
        // the two per-position curves disagree, the accounting itself is wrong, which is
        // worth knowing before reading anything into either. Prints once per stats call.
        SPC_INF("statistics %16s: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_stats.c_str(),
                str_perf.c_str());
    }
}
