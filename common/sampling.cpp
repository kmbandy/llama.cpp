#include "sampling.h"

#include "common.h"
#include "fit.h"
#include "log.h"
#include "reasoning-budget.h"
#include "speculative.h"
#include "wp-spec-timers.h"

#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstring>
#include <functional>
#include <random>
#include <unordered_map>
#include <vector>

// the ring buffer works similarly to std::deque, but with a fixed capacity
// TODO: deduplicate with llama-impl.h
template<typename T>
struct ring_buffer {
    ring_buffer(size_t cap) : capacity(cap), data(cap) {}

    T & front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    const T & front() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    T & back() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    const T & back() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    void push_back(const T & value) {
        if (sz == capacity) {
            // advance the start when buffer is full
            first = (first + 1) % capacity;
        } else {
            sz++;
        }
        data[pos] = value;
        pos = (pos + 1) % capacity;
    }

    T pop_front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        T value = data[first];
        first = (first + 1) % capacity;
        sz--;
        return value;
    }

    const T & rat(size_t i) const {
        if (i >= sz) {
            throw std::runtime_error("ring buffer: index out of bounds");
        }
        return data[(first + sz - i - 1) % capacity];
    }

    std::vector<T> to_vector() const {
        std::vector<T> result;
        result.reserve(sz);
        for (size_t i = 0; i < sz; i++) {
            result.push_back(data[(first + i) % capacity]);
        }
        return result;
    }

    void clear() {
        // here only reset the status of the buffer
        sz = 0;
        first = 0;
        pos = 0;
    }

    bool empty() const {
        return sz == 0;
    }

    size_t size() const {
        return sz;
    }

    size_t capacity = 0;
    size_t sz = 0;
    size_t first = 0;
    size_t pos = 0;
    std::vector<T> data;
};

static bool topk_logit_gt(const llama_token_data & a, const llama_token_data & b) {
    return a.logit > b.logit;
}

// canonical ties (LLAMA_GPU_TOPK>0, llama-sampler.cpp): higher logit first, equal logits by ascending id; a strict
// total order, so every exact selection under it yields the same k pairs in the same order as the library's sort
static bool topk_logit_gt_canon(const llama_token_data & a, const llama_token_data & b) {
    return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
}

// the first index >= i with x[index] > thr, or n. Same predicate as the scalar `x[i] > thr` (false for NaN), so the
// selection visits exactly the indices the plain loop would act on. The AVX2 form tests 8 values per compare; in a
// top-k scan almost no value beats the running threshold, so nearly every block is one compare + movemask.
static int topk_next_above_scalar(const float * x, int i, int n, float thr) {
    for (; i < n; ++i) {
        if (x[i] > thr) {
            return i;
        }
    }
    return n;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
__attribute__((target("avx2"))) static int topk_next_above_avx2(const float * x, int i, int n, float thr) {
    const __m256 t = _mm256_set1_ps(thr);
    for (; i + 8 <= n; i += 8) {
        const int m = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(x + i), t, _CMP_GT_OQ));
        if (m != 0) {
            return i + __builtin_ctz((unsigned) m);
        }
    }
    return topk_next_above_scalar(x, i, n, thr);
}
static int topk_next_above(const float * x, int i, int n, float thr) {
    static const bool avx2 = __builtin_cpu_supports("avx2");
    return avx2 ? topk_next_above_avx2(x, i, n, thr) : topk_next_above_scalar(x, i, n, thr);
}
#else
static int topk_next_above(const float * x, int i, int n, float thr) {
    return topk_next_above_scalar(x, i, n, thr);
}
#endif

bool common_sampler_topk_select(const float * logits, int n, int k, std::vector<llama_token_data> & out,
                                const llama_token * masks, int n_masks) {
    if (k <= 0 || k > 128 || k + n_masks >= n) {
        return false;
    }
    static const bool canonical = [] {
        const char * e = getenv("LLAMA_GPU_TOPK");
        return e == nullptr || atoi(e) > 0;
    }();
    // without canonical ties the library's order depends on its exact heap sequence, in which the masked ids sit at
    // -inf; skipping them changes that sequence, so masked rows defer to the chain
    if (!canonical && n_masks > 0) {
        return false;
    }
    // a -inf masked token never reaches the top k of the chain while k finite candidates exist (n - n_masks > k),
    // so leaving it out is exact
    const auto masked = [masks, n_masks](int i) {
        for (int m = 0; m < n_masks; ++m) {
            if (masks[m] == i) {
                return true;
            }
        }
        return false;
    };
    const auto comp = canonical ? topk_logit_gt_canon : topk_logit_gt;

    // non-canonical: the same call sequence as std::partial_sort(first, first + k, last, comp) on the identity-ordered
    // vocab array (make_heap on the first k, then pop_heap for each element that beats the heap top), so ties resolve
    // as the library's do. canonical: the order is total, any exact selection matches. In both, ids are visited in
    // ascending order, so a later id beats the heap top only with a strictly larger logit.
    out.resize(k + 1);
    int i = 0;
    for (int filled = 0; filled < k; ++i) {
        if (n_masks > 0 && masked(i)) {
            continue;
        }
        out[filled++] = llama_token_data{ i, logits[i], 0.0f };
    }
    std::make_heap(out.begin(), out.begin() + k, comp);

    float thr = out[0].logit;
    for (i = topk_next_above(logits, i, n, thr); i < n; i = topk_next_above(logits, i + 1, n, thr)) {
        if (n_masks > 0 && masked(i)) {
            continue;
        }
        out[k] = llama_token_data{ i, logits[i], 0.0f };
        std::pop_heap(out.begin(), out.begin() + k + 1, comp);
        thr = out[0].logit;
    }

    std::sort_heap(out.begin(), out.begin() + k, comp);
    out.resize(k);

    return true;
}

// LLAMA_GPU_TOPK (default 21 = K+1 candidates; 0 disables): the GPU top-Kc candidates of each row (see llama-graph.cpp)
static int32_t gpu_topk_env() {
    static const int32_t v = [] {
        const char * e = getenv("LLAMA_GPU_TOPK");
        return e != nullptr ? atoi(e) : 21;
    }();
    return v;
}

// LLAMA_GPU_TOPK_SHADOW=1: also read the full row and compare the candidate array built from it (ids, logits, order)
static bool gpu_topk_shadow_on() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_GPU_TOPK_SHADOW");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

static std::atomic<uint64_t> g_topk_rows_served{0};
static std::atomic<uint64_t> g_topk_tie_fallbacks{0};   // total of the three reasons below
static std::atomic<uint64_t> g_topk_nonfinite{0};       // NaN/inf among the unmasked Kc candidates
static std::atomic<uint64_t> g_topk_tie_below_k{0};     // strict decrease fails inside the first k values
static std::atomic<uint64_t> g_topk_tie_boundary{0};    // strict decrease fails at the k / k+1 boundary
static std::atomic<uint64_t> g_topk_inelig_fallbacks{0};
static std::atomic<uint64_t> g_topk_shadow_checked{0};
static std::atomic<uint64_t> g_topk_shadow_mismatch{0};
static std::atomic<uint64_t> g_topk_diag_printed{0};

// printed once at process exit (only when the GPU top-K path was used at all)
struct gpu_topk_stats_report {
    ~gpu_topk_stats_report() {
        const uint64_t served = g_topk_rows_served.load();
        const uint64_t tie    = g_topk_tie_fallbacks.load();
        const uint64_t inel   = g_topk_inelig_fallbacks.load();
        if (served + tie + inel == 0) {
            return;
        }
        fprintf(stderr, "llama: GPU top-K sampler stats: rows served=%llu, tie/non-finite fallbacks=%llu "
                "(nonfinite=%llu, tie_below_k=%llu, tie_boundary=%llu), ineligible fallbacks=%llu, "
                "shadow checked=%llu, shadow mismatches=%llu\n",
                (unsigned long long) served, (unsigned long long) tie,
                (unsigned long long) g_topk_nonfinite.load(), (unsigned long long) g_topk_tie_below_k.load(),
                (unsigned long long) g_topk_tie_boundary.load(), (unsigned long long) inel,
                (unsigned long long) g_topk_shadow_checked.load(), (unsigned long long) g_topk_shadow_mismatch.load());
    }
};
static gpu_topk_stats_report g_topk_stats_report;

// WP_SAMPLE_FAST_TEMP: 0 off, 1 exact single-thread fast path, 3 same with a vectorized expf (AVX2/FMA, x86-64).
static int wp_fast_temp_mode() {
    static const int mode = [] {
        const char * e = getenv("WP_SAMPLE_FAST_TEMP");
        return e != nullptr ? atoi(e) : 0;
    }();
    return mode;
}

// WP_SAMPLE_GPU_GUMBEL=1: exact temperature draws on the device (Gumbel-max); default off
static bool wp_gpu_gumbel_on() {
    static const bool on = [] {
        const char * e = getenv("WP_SAMPLE_GPU_GUMBEL");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

// WP_GUMBEL_STATS=1: counters for the device draws, logged every 1024 calls
static bool wp_gumbel_stats_on() {
    static const bool on = [] {
        const char * e = getenv("WP_GUMBEL_STATS");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

static struct {
    int    batched_calls = 0, batched_ok = 0, batched_rows = 0, batched_draws = 0;
    int    single_calls  = 0, single_ok  = 0, single_draws  = 0;
    int    row_ok_fail   = 0;
    double batched_us    = 0.0;
    double single_us     = 0.0;
    int    reject_calls = 0, reject_ok = 0, reject_rows = 0, reject_fallback_row = 0;
    double reject_us    = 0.0;
} g_gumbel_stats;

// counts one rejection-verify device call on entry; logs when it ends on a multiple of 1024 calls
struct wp_reject_stats_scope {
    const bool on = wp_gumbel_stats_on();

    wp_reject_stats_scope() {
        if (on) {
            g_gumbel_stats.reject_calls++;
        }
    }

    ~wp_reject_stats_scope() {
        if (!on) {
            return;
        }
        const auto & g = g_gumbel_stats;
        if (g.reject_calls % 1024 != 0) {
            return;
        }
        LOG_INF("WP_GUMBEL_STATS reject calls=%d ok=%d rows=%d fallback_row=%d us/call=%.1f\n", g.reject_calls, g.reject_ok,
                g.reject_rows, g.reject_fallback_row, g.reject_calls > 0 ? g.reject_us / g.reject_calls : 0.0);
    }
};

// counts one call on entry; logs when it ends on a multiple of 1024 calls
struct wp_gumbel_stats_scope {
    const bool batched;

    explicit wp_gumbel_stats_scope(bool b) : batched(b) {
        if (wp_gumbel_stats_on()) {
            (batched ? g_gumbel_stats.batched_calls : g_gumbel_stats.single_calls)++;
        }
    }

    ~wp_gumbel_stats_scope() {
        if (!wp_gumbel_stats_on()) {
            return;
        }
        const auto & g = g_gumbel_stats;
        if ((g.batched_calls + g.single_calls) % 1024 != 0) {
            return;
        }
        LOG_INF("WP_GUMBEL_STATS batched %d/%d rows=%d us/call=%.1f | single %d/%d us/call=%.1f | row_ok_fail=%d\n",
                g.batched_ok, g.batched_calls, g.batched_rows,
                g.batched_draws > 0 ? g.batched_us / g.batched_draws : 0.0,
                g.single_ok, g.single_calls,
                g.single_draws > 0 ? g.single_us / g.single_draws : 0.0,
                g.row_ok_fail);
    }
};

struct common_sampler {
    common_params_sampling params;

    struct llama_sampler * grmr;
    struct llama_sampler * rbudget;
    struct llama_sampler * chain;

    ring_buffer<llama_token> prev;

    std::vector<llama_token_data> cur;

    llama_token_data_array cur_p;

    // for rejection sampling; independent of the draft, or the target distribution is not preserved
    std::mt19937 rng;

    // greedy chain in which no sampler can move the argmax: sample() takes the argmax of the raw
    // logits instead of materializing and filtering an n_vocab candidate array
    bool fast_greedy = false;
    std::vector<llama_logit_bias> biases; // user logit biases + model suppress tokens (-INFINITY)

    // top-k fast path: the chain's first effective sampler is top-k, so cur is filled with the top-k pairs only
    bool fast_topk = false;
    int32_t fast_topk_k = 0;
    bool fast_topk_gpu = false;                  // GPU top-Kc candidates (LLAMA_GPU_TOPK) may serve this chain
    bool fast_topk_wp  = false;                  // WP_SAMPLE_FAST_TOPK full-row selection (no biases at all)
    bool gpu_topk_allowed = true;                // caller-side eligibility (common_sampler_set_gpu_topk_allowed)
    std::vector<llama_token> topk_masks;         // -inf biased and suppressed ids: removed from the GPU candidates
    std::vector<llama_token> topk_ids;           // scratch: llama_get_topk_ith output
    std::vector<float>       topk_vals;          // scratch
    std::vector<llama_token_data> topk_cand;     // scratch

    // WP_SAMPLE_FAST_TEMP: pure-temperature chain (temp -> dist, every other sampler a no-op at these params)
    // sampled without materializing the candidate array. fast_temp is the creation-time eligibility;
    // fast_temp_allowed is cleared by callers that read the full candidate set (rejection / stochastic verify).
    bool fast_temp = false;
    bool fast_temp_allowed = true;
    bool last_fast_temp = false;                 // the last common_sampler_sample() took the fast path
    std::vector<float> fast_temp_p;              // scratch: scaled logits, then exp(z - max)
    std::vector<llama_token> fast_temp_ban;      // -inf logit biases (ignore_eos): probability exactly 0

    void reset() {
        prev.clear();

        llama_sampler_reset(chain);
    }

    void set_logits(struct llama_context * ctx, int idx) {
        const float *       sampled_probs  = llama_get_sampled_probs_ith     (ctx, idx);
        const float *       sampled_logits = llama_get_sampled_logits_ith    (ctx, idx);
        const llama_token * sampled_ids    = llama_get_sampled_candidates_ith(ctx, idx);

        const llama_model * model = llama_get_model(ctx);
        const llama_vocab * vocab = llama_model_get_vocab(model);

        const int n_vocab = llama_vocab_n_tokens(vocab);

        if (sampled_probs) {
            const uint32_t sampled_probs_count = llama_get_sampled_probs_count_ith(ctx, idx);
            cur.resize(sampled_probs_count);
            for (uint32_t i = 0; i < sampled_probs_count; ++i) {
                cur[i] = llama_token_data{sampled_ids[i], sampled_logits[i], sampled_probs[i]};
            }
        } else if (sampled_logits) {
            const uint32_t sampled_logits_count = llama_get_sampled_logits_count_ith(ctx, idx);
            cur.resize(sampled_logits_count);
            for (uint32_t i = 0; i < sampled_logits_count; i++) {
                cur[i] = llama_token_data{sampled_ids[i], sampled_logits[i], 0.0f};
            }
        } else {
            const auto * logits = llama_get_logits_ith(ctx, idx);
            GGML_ASSERT(logits != nullptr);
            cur.resize(n_vocab);
            for (llama_token token_id = 0; token_id < n_vocab; token_id++) {
                cur[token_id] = llama_token_data{token_id, logits[token_id], 0.0f};
            }
        }

        cur_p = { cur.data(), cur.size(), -1, false };
    }

    common_time_meas tm() {
        return common_time_meas(t_total_us, params.no_perf);
    }

    mutable int64_t t_total_us = 0;
};

std::string common_params_sampling::print() const {
    char result[1024];

    snprintf(result, sizeof(result),
            "\trepeat_last_n = %d, repeat_penalty = %.3f, frequency_penalty = %.3f, presence_penalty = %.3f\n"
            "\tdry_multiplier = %.3f, dry_base = %.3f, dry_allowed_length = %d, dry_penalty_last_n = %d\n"
            "\ttop_k = %d, top_p = %.3f, min_p = %.3f, xtc_probability = %.3f, xtc_threshold = %.3f, typical_p = %.3f, top_n_sigma = %.3f, temp = %.3f\n"
            "\tmirostat = %d, mirostat_lr = %.3f, mirostat_ent = %.3f, adaptive_target = %.3f, adaptive_decay = %.3f",
            penalty_last_n, penalty_repeat, penalty_freq, penalty_present,
            dry_multiplier, dry_base, dry_allowed_length, dry_penalty_last_n,
            top_k, top_p, min_p, xtc_probability, xtc_threshold, typ_p, top_n_sigma, temp,
            mirostat, mirostat_eta, mirostat_tau, adaptive_target, adaptive_decay);

    return std::string(result);
}

struct common_sampler * common_sampler_init(
        const struct llama_model * model,
        struct common_params_sampling & params) {
    if (!std::isfinite(params.penalty_repeat) ||
        params.penalty_repeat <= 0.0f ||
        !std::isfinite(1.0f/params.penalty_repeat)) {
        throw std::invalid_argument("penalty_repeat must be finite and greater than 0");
    }
    if (!std::isfinite(params.penalty_freq)) {
        throw std::invalid_argument("penalty_freq must be finite");
    }
    if (!std::isfinite(params.penalty_present)) {
        throw std::invalid_argument("penalty_present must be finite");
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    if (!common_grammar_value(params.grammar).empty()) {
        for (const auto & b : params.logit_bias) {
            if (b.bias == -INFINITY && llama_vocab_is_eog(vocab, b.token)) {
                throw std::invalid_argument("EOG tokens cannot be banned when a grammar is set");
            }
        }
    }
    llama_sampler_chain_params lparams = llama_sampler_chain_default_params();

    lparams.no_perf = params.no_perf;

    llama_sampler * grmr = nullptr;
    llama_sampler * rbudget = nullptr;
    llama_sampler * chain = llama_sampler_chain_init(lparams);

    std::vector<llama_sampler *> samplers;

    const std::string & grammar_str = common_grammar_value(params.grammar);
    if (grammar_str.compare(0, 11, "%llguidance") == 0) {
#ifdef LLAMA_USE_LLGUIDANCE
        grmr = llama_sampler_init_llg(vocab, "lark", grammar_str.c_str());
#else
        throw std::runtime_error("failed to parse grammar: llguidance is not enabled");
#endif // LLAMA_USE_LLGUIDANCE
    } else {
        std::vector<std::string> trigger_patterns;
        std::vector<llama_token> trigger_tokens;
        for (const auto & trigger : params.grammar_triggers) {
            switch (trigger.type) {
                case COMMON_GRAMMAR_TRIGGER_TYPE_WORD:
                {
                    const auto & word = trigger.value;
                    trigger_patterns.push_back(regex_escape(word));
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:
                {
                    trigger_patterns.push_back(trigger.value);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL:
                {
                    const auto & pattern = trigger.value;
                    std::string anchored = "^$";
                    if (!pattern.empty()) {
                        anchored = (pattern.front() != '^' ? "^" : "")
                            + pattern
                            + (pattern.back() != '$' ? "$" : "");
                    }
                    trigger_patterns.push_back(anchored);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:
                {
                    const auto token = trigger.token;
                    trigger_tokens.push_back(token);
                    break;
                }
                default:
                    throw std::runtime_error(
                        "unknown grammar trigger type: " + std::to_string(trigger.type));
            }
        }

        std::vector<const char *> trigger_patterns_c;
        trigger_patterns_c.reserve(trigger_patterns.size());
        for (const auto & regex : trigger_patterns) {
            trigger_patterns_c.push_back(regex.c_str());
        }

        if (!grammar_str.empty()) {
             if (params.grammar_lazy) {
                 grmr = llama_sampler_init_grammar_lazy_patterns(vocab, grammar_str.c_str(), "root",
                         trigger_patterns_c.data(), trigger_patterns_c.size(),
                         trigger_tokens.data(), trigger_tokens.size());
             } else {
                 grmr = llama_sampler_init_grammar(vocab, grammar_str.c_str(), "root");
             }
        }
    }
    if (!grmr && !grammar_str.empty()) {
        throw std::runtime_error("failed to parse grammar");
    }

    // Compute prefill tokens from the generation prompt
    std::vector<llama_token> prefill_tokens;
    if (!params.generation_prompt.empty()) {
        GGML_ASSERT(vocab != nullptr);
        auto tokens = common_tokenize(vocab, params.generation_prompt, false, true);
        for (size_t i = 0; i < tokens.size(); i++) {
            std::string piece = common_token_to_piece(vocab, tokens[i], true);
            if (i == 0 && std::isspace(piece[0]) && !std::isspace(params.generation_prompt[0])) {
                // Some tokenizers will add a space before the first special token, need to exclude
                continue;
            }
            LOG_DBG("%s: prefill token: %d = %s\n", __func__, tokens[i], piece.c_str());
            prefill_tokens.push_back(tokens[i]);
        }
    }

    // Feed generation prompt tokens to the grammar sampler so it advances past
    // tokens the template already placed in the prompt.
    // Only applies to output-format and tool-call grammars; user-supplied grammars must not be prefilled.
    if (grmr && !params.grammar_lazy && common_grammar_needs_prefill(params.grammar)) {
        try {
            for (const auto & token : prefill_tokens) {
                llama_sampler_accept(grmr, token);
                LOG_DBG("%s: grammar accepted prefill token (%d)\n", __func__, token);
            }
        } catch (std::exception &e) {
            LOG_ERR("%s: error initializing grammar sampler for grammar:\n%s\n\nGeneration prompt:\n'%s'\n", __func__,
                common_grammar_value(params.grammar).c_str(), params.generation_prompt.c_str());
            throw e;
        }
    }

    // reasoning budget sampler (skip when budget is unlimited unless a lazy grammar is active, which needs rbudget for thinking-block suppression)
    if (!params.reasoning_budget_start.empty() && !params.reasoning_budget_end.empty() && (params.grammar_lazy || params.reasoning_budget_tokens >= 0 || params.reasoning_control)) {
        rbudget = common_reasoning_budget_init(
            vocab,
            {params.reasoning_budget_start},
            params.reasoning_budget_end,
            params.reasoning_budget_forced,
            params.reasoning_budget_tokens < 0 ? INT_MAX : params.reasoning_budget_tokens);

        for (const auto & token : prefill_tokens) {
            llama_sampler_accept(rbudget, token);
            LOG_DBG("%s: reasoning-budget accepted prefill token (%d)\n", __func__, token);
        }
    }

    // logit bias: user biases + model suppress tokens (-INFINITY)
    {
        std::vector<llama_logit_bias> merged = params.logit_bias;

        int32_t n_suppress = 0;
        const llama_token * suppress = llama_vocab_get_suppress_tokens(vocab, &n_suppress);
        for (int32_t i = 0; i < n_suppress; ++i) {
            merged.push_back({ suppress[i], -INFINITY });
        }

        if (!merged.empty()) {
            samplers.push_back(llama_sampler_init_logit_bias(llama_vocab_n_tokens(vocab), merged.size(), merged.data()));
        }
    }

    if (params.mirostat == 0) {

        bool use_adaptive_p = false; // see below

        for (const auto & cnstr : params.samplers) {
            switch (cnstr) {
                case COMMON_SAMPLER_TYPE_DRY:
                    {
                        std::vector<const char *> c_breakers;
                        c_breakers.reserve(params.dry_sequence_breakers.size());
                        for (const auto & str : params.dry_sequence_breakers) {
                            c_breakers.push_back(str.c_str());
                        }
                        samplers.push_back(llama_sampler_init_dry(vocab, params.dry_multiplier, params.dry_base, params.dry_allowed_length, params.dry_penalty_last_n, c_breakers.data(), c_breakers.size()));
                    }
                    break;
                case COMMON_SAMPLER_TYPE_TOP_K:
                    samplers.push_back(llama_sampler_init_top_k(params.top_k));
                    break;
                case COMMON_SAMPLER_TYPE_TOP_P:
                    samplers.push_back(llama_sampler_init_top_p(params.top_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
                    samplers.push_back(llama_sampler_init_top_n_sigma(params.top_n_sigma));
                    break;
                case COMMON_SAMPLER_TYPE_MIN_P:
                    samplers.push_back(llama_sampler_init_min_p(params.min_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_XTC:
                    samplers.push_back(llama_sampler_init_xtc(params.xtc_probability, params.xtc_threshold, params.min_keep, params.seed));
                    break;
                case COMMON_SAMPLER_TYPE_TYPICAL_P:
                    samplers.push_back(llama_sampler_init_typical(params.typ_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TEMPERATURE:
                    samplers.push_back(llama_sampler_init_temp_ext(params.temp, params.dynatemp_range, params.dynatemp_exponent));
                    break;
                case COMMON_SAMPLER_TYPE_INFILL:
                    samplers.push_back(llama_sampler_init_infill(vocab));
                    break;
                case COMMON_SAMPLER_TYPE_PENALTIES:
                    samplers.push_back(llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), params.penalty_last_n, params.penalty_repeat, params.penalty_freq, params.penalty_present));
                    break;
                case COMMON_SAMPLER_TYPE_ADAPTIVE_P:
                    // the `adaptive-p` sampler is like `dist` and `mirostat` in that it selects
                    // a single token, so we will add `dist` at the end of the chain by default,
                    // unless the user specifically included `adaptive-p`. we set this flag here
                    // so we know to add the sampler at the very end.
                    use_adaptive_p = true;
                    break;
                default:
                    GGML_ASSERT(false && "unknown sampler type");
            }
        }
        if (use_adaptive_p) {
            // only if user explicitly included adaptive-p sampler
            samplers.push_back(llama_sampler_init_adaptive_p(params.adaptive_target, params.adaptive_decay, params.seed));
        } else {
            // Keep distribution sampling when callers request probabilities.
            const bool greedy = params.n_probs == 0 && !params.samplers.empty() &&
                ((params.samplers.back() == COMMON_SAMPLER_TYPE_TEMPERATURE && params.temp == 0.0f && params.dynatemp_range == 0.0f) ||
                 (params.samplers.back() == COMMON_SAMPLER_TYPE_TOP_K && params.top_k == 1));
            samplers.push_back(greedy ? llama_sampler_init_greedy() : llama_sampler_init_dist(params.seed));
        }
    } else if (params.mirostat == 1) {
        samplers.push_back(llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat(llama_vocab_n_tokens(vocab), params.seed, params.mirostat_tau, params.mirostat_eta, 100));
    } else if (params.mirostat == 2) {
        samplers.push_back(llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat_v2(params.seed, params.mirostat_tau, params.mirostat_eta));
    } else {
        GGML_ASSERT(false && "unknown mirostat version");
    }

    for (auto * smpl : samplers) {
        llama_sampler_chain_add(chain, smpl);
    }

    if (grmr && params.backend_sampling) {
        LOG_WRN("%s: backend sampling is not compatible with grammar, disabling\n", __func__);

        params.backend_sampling = false;
    }

    if (rbudget && params.backend_sampling) {
        LOG_WRN("%s: backend sampling is not compatible with reasoning budget, disabling\n", __func__);

        params.backend_sampling = false;
    }

    auto * result = new common_sampler {
        /* .params  = */ params,
        /* .grmr    = */ grmr,
        /* .rbudget = */ rbudget,
        /* .chain   = */ chain,
        /* .prev    = */ ring_buffer<llama_token>(std::max(32, params.n_prev)),
        /* .cur     = */ {},
        /* .cur_p   = */ {},
        // mix it, the chain and the draft are seeded from this one too
        /* .rng     = */ std::mt19937(llama_sampler_get_seed(chain) ^ 0x9e3779b9u),
    };

    // exact greedy fast path: the chain ends in greedy and every sampler before it either keeps the
    // argmax (top-k/p, min-p, typical, top-n-sigma, temperature) or is a no-op at these params.
    // LLAMA_SAMPLER_FAST_GREEDY=0 disables.
    {
        static const bool enabled = [] {
            const char * e = getenv("LLAMA_SAMPLER_FAST_GREEDY");
            return e == nullptr || atoi(e) != 0;
        }();
        const bool greedy_tail = params.n_probs == 0 && !params.samplers.empty() &&
            ((params.samplers.back() == COMMON_SAMPLER_TYPE_TEMPERATURE && params.temp == 0.0f && params.dynatemp_range == 0.0f) ||
             (params.samplers.back() == COMMON_SAMPLER_TYPE_TOP_K && params.top_k == 1));
        bool ok = enabled && greedy_tail && params.mirostat == 0 && !grmr && !rbudget &&
                  !params.backend_sampling;
        for (const auto & cnstr : params.samplers) {
            switch (cnstr) {
                case COMMON_SAMPLER_TYPE_DRY:         ok = ok && params.dry_multiplier == 0.0f; break;
                case COMMON_SAMPLER_TYPE_XTC:         ok = ok && params.xtc_probability <= 0.0f; break;
                case COMMON_SAMPLER_TYPE_PENALTIES:   ok = ok && (params.penalty_last_n == 0 ||
                                                                  (params.penalty_repeat == 1.0f && params.penalty_freq == 0.0f &&
                                                                   params.penalty_present == 0.0f)); break;
                case COMMON_SAMPLER_TYPE_INFILL:
                case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  ok = false; break;
                default: break;
            }
        }
        result->fast_greedy = ok;
        if (ok) {
            result->biases = params.logit_bias;
            int32_t n_suppress = 0;
            const llama_token * sup = llama_vocab_get_suppress_tokens(vocab, &n_suppress);
            for (int32_t i = 0; i < n_suppress; ++i) {
                result->biases.push_back({ sup[i], -INFINITY });
            }
        }
    }

    // exact top-k fast path: the chain's first effective sampler is top-k and no earlier sampler
    // (or logit bias / reasoning budget / grammar) reads or moves the full candidate set.
    // WP_SAMPLE_FAST_TOPK=1 enables the full-row CPU selection (default OFF; no logit biases at all).
    // LLAMA_GPU_TOPK (default on) enables the GPU top-Kc candidates, which also admit -inf biases (masked on the CPU).
    {
        static const bool wp_enabled = [] {
            const char * e = getenv("WP_SAMPLE_FAST_TOPK");
            return e != nullptr && atoi(e) != 0;
        }();
        int32_t n_suppress = 0;
        const llama_token * suppress = llama_vocab_get_suppress_tokens(vocab, &n_suppress);
        // the CPU selection also serves chains with a grammar or a reasoning budget: both are checked per call in
        // common_sampler_sample (a non-first grammar only judges the chain's pick and resamples from the full row; the
        // budget sampler is a pass-through outside REASONING_BUDGET_FORCING). The GPU candidates do not.
        bool ok = params.mirostat == 0 && !params.backend_sampling;
        // a -inf bias masks its token out of the chain exactly; any other bias changes candidate values
        bool bias_ok = true;
        std::vector<llama_token> masks;
        for (const auto & lb : params.logit_bias) {
            if (std::isinf(lb.bias) && lb.bias < 0.0f) {
                masks.push_back(lb.token);
            } else {
                bias_ok = false;
            }
        }
        for (int32_t i = 0; i < n_suppress; ++i) {
            masks.push_back(suppress[i]);
        }
        int32_t k = 0;
        for (const auto & cnstr : params.samplers) {
            if (cnstr == COMMON_SAMPLER_TYPE_PENALTIES) {
                // no-op when disabled (llama_sampler_penalties::is_disabled)
                ok = ok && (params.penalty_last_n == 0 ||
                            (params.penalty_repeat == 1.0f && params.penalty_freq == 0.0f && params.penalty_present == 0.0f));
            } else if (cnstr == COMMON_SAMPLER_TYPE_DRY) {
                ok = ok && params.dry_multiplier == 0.0f;
            } else if (cnstr == COMMON_SAMPLER_TYPE_TOP_N_SIGMA) {
                ok = ok && params.top_n_sigma <= 0.0f;
            } else if (cnstr == COMMON_SAMPLER_TYPE_TOP_K) {
                k = params.top_k;
                break;
            } else {
                ok = false;
                break;
            }
        }
        const bool wp_ok  = wp_enabled && ok && bias_ok && masks.size() <= 64;
        const bool gpu_ok = ok && !grmr && !rbudget && bias_ok && masks.size() <= 8 && params.n_probs == 0 && gpu_topk_env() > 0;
        result->fast_topk_wp  = wp_ok  && k > 0 && k <= 128;
        result->fast_topk_gpu = gpu_ok && k > 0 && k <= 128;
        result->fast_topk    = result->fast_topk_wp || result->fast_topk_gpu;
        result->fast_topk_k  = k;
        result->topk_masks   = masks;
    }

    // exact pure-temperature fast path (WP_SAMPLE_FAST_TEMP=1, default OFF). Eligible only when the chain is
    // exactly [temp, dist] once every other sampler is a no-op (each condition mirrors that sampler's
    // init/apply early return in src/llama-sampler.cpp). The per-call checks are in common_sampler_sample.
    {
        const bool fast_temp_env = wp_fast_temp_mode() != 0;
        // only -inf biases (ignore_eos) are allowed: they become probability-0 tokens (fast_temp_ban)
        bool bias_ok = true;
        for (const auto & lb : params.logit_bias) {
            if (lb.bias == -INFINITY) {
                result->fast_temp_ban.push_back(lb.token);
            } else {
                bias_ok = false;
            }
        }
        bool ok = fast_temp_env && params.temp > 0.0f && params.mirostat == 0 && !params.backend_sampling &&
                  !grmr && params.n_probs == 0 && bias_ok;
        int32_t n_suppress = 0;
        (void) llama_vocab_get_suppress_tokens(vocab, &n_suppress);
        ok = ok && n_suppress == 0;
        int n_temp = 0;
        for (const auto & cnstr : params.samplers) {
            switch (cnstr) {
                case COMMON_SAMPLER_TYPE_TEMPERATURE:
                    // llama_sampler_init_temp_ext: delta <= 0 is the static temp; delta > 0 is dynamic temp
                    ok = ok && params.dynatemp_range <= 0.0f;
                    n_temp++;
                    break;
                case COMMON_SAMPLER_TYPE_PENALTIES:
                    // llama_sampler_init_penalties / is_disabled(): same condition as the top-k fast path
                    ok = ok && (params.penalty_last_n == 0 ||
                                (params.penalty_repeat == 1.0f && params.penalty_freq == 0.0f && params.penalty_present == 0.0f));
                    break;
                case COMMON_SAMPLER_TYPE_DRY:
                    // llama_sampler_init_dry: dry_multiplier == 0 is empty
                    ok = ok && params.dry_multiplier == 0.0f;
                    break;
                case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
                    // init: n <= 0 is empty (apply returns for n <= 0 too)
                    ok = ok && params.top_n_sigma <= 0.0f;
                    break;
                case COMMON_SAMPLER_TYPE_TOP_K:
                    // init: k <= 0 is empty
                    ok = ok && params.top_k <= 0;
                    break;
                case COMMON_SAMPLER_TYPE_TYPICAL_P:
                    // init and apply: p >= 1 returns
                    ok = ok && params.typ_p >= 1.0f;
                    break;
                case COMMON_SAMPLER_TYPE_TOP_P:
                    // init and apply: p >= 1 returns
                    ok = ok && params.top_p >= 1.0f;
                    break;
                case COMMON_SAMPLER_TYPE_MIN_P:
                    // init and apply: p <= 0 returns
                    ok = ok && params.min_p <= 0.0f;
                    break;
                case COMMON_SAMPLER_TYPE_XTC:
                    // llama_sample_xtc_apply: returns (without drawing) for probability <= 0 or threshold > 0.5
                    ok = ok && (params.xtc_probability <= 0.0f || params.xtc_threshold > 0.5f);
                    break;
                default:
                    // INFILL, ADAPTIVE_P and anything else: not a no-op
                    ok = false;
                    break;
            }
        }
        ok = ok && n_temp == 1;
        result->fast_temp = ok;
    }

    return result;
}

void common_sampler_free(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    llama_sampler_free(gsmpl->grmr);
    llama_sampler_free(gsmpl->rbudget);
    llama_sampler_free(gsmpl->chain);

    delete gsmpl;
}

static bool grammar_should_apply(struct common_sampler * gsmpl) {
    if (!gsmpl->grmr) {
        return false;
    }
    if (!gsmpl->rbudget) {
        return true;
    }
    if (gsmpl->params.grammar_lazy) {
        // if grammar is lazy, only apply when reasoning budget is not active
        const auto state = common_reasoning_budget_get_state(gsmpl->rbudget);
        return state == REASONING_BUDGET_IDLE || state == REASONING_BUDGET_DONE;
    }
    return true;
}

void common_sampler_accept(struct common_sampler * gsmpl, llama_token token, bool is_generated) {
    if (!gsmpl) {
        return;
    }

    const auto tm = gsmpl->tm();

    // grammar_should_apply() checks the reasoning budget state, so calculate this before we accept
    const auto accept_grammar = is_generated && grammar_should_apply(gsmpl);

    if (gsmpl->rbudget && is_generated) {
        llama_sampler_accept(gsmpl->rbudget, token);

        // if done, replay end sequence which may contain a grammar trigger
        const bool is_done = common_reasoning_budget_get_state(gsmpl->rbudget) == REASONING_BUDGET_DONE;
        if (gsmpl->grmr && !accept_grammar && is_done) {
            const llama_tokens * end_seq = common_reasoning_budget_get_end_match(gsmpl->rbudget);
            if (end_seq) {
                for (const llama_token end_token : *end_seq) {
                    llama_sampler_accept(gsmpl->grmr, end_token);
                }
            }
        }
    }

    if (gsmpl->grmr && accept_grammar) {
        llama_sampler_accept(gsmpl->grmr, token);
    }

    llama_sampler_accept(gsmpl->chain, token);

    gsmpl->prev.push_back(token);
}

void common_sampler_reset(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    gsmpl->reset();
}

struct common_sampler * common_sampler_clone(common_sampler * gsmpl) {
    auto * res = new common_sampler {
        /* .params  = */ gsmpl->params,
        /* .grmr    = */ llama_sampler_clone(gsmpl->grmr),
        /* .rbudget = */ llama_sampler_clone(gsmpl->rbudget),
        /* .chain   = */ llama_sampler_clone(gsmpl->chain),
        /* .prev    = */ gsmpl->prev,
        /* .cur     = */ gsmpl->cur,
        /* .cur_p   = */ gsmpl->cur_p,
        /* .rng     = */ gsmpl->rng,
    };
    res->fast_topk   = gsmpl->fast_topk;
    res->fast_topk_k = gsmpl->fast_topk_k;
    res->fast_topk_gpu   = gsmpl->fast_topk_gpu;
    res->fast_topk_wp    = gsmpl->fast_topk_wp;
    res->gpu_topk_allowed = gsmpl->gpu_topk_allowed;
    res->topk_masks      = gsmpl->topk_masks;
    res->fast_temp       = gsmpl->fast_temp;
    res->fast_temp_allowed = gsmpl->fast_temp_allowed;
    res->fast_temp_ban   = gsmpl->fast_temp_ban;
    return res;
}

// cur and cur_p are scratch: set_logits() or the greedy fast path rewrites them before any read
struct common_sampler * common_sampler_clone_state(common_sampler * gsmpl) {
    auto * res = new common_sampler {
        /* .params  = */ gsmpl->params,
        /* .grmr    = */ llama_sampler_clone(gsmpl->grmr),
        /* .rbudget = */ llama_sampler_clone(gsmpl->rbudget),
        /* .chain   = */ llama_sampler_clone(gsmpl->chain),
        /* .prev    = */ gsmpl->prev,
        /* .cur     = */ {},
        /* .cur_p   = */ {},
        /* .rng     = */ gsmpl->rng,
    };
    res->fast_temp         = gsmpl->fast_temp;
    res->fast_temp_allowed = gsmpl->fast_temp_allowed;
    res->fast_temp_ban     = gsmpl->fast_temp_ban;
    return res;
}

void common_sampler_copy(const common_sampler * src, common_sampler * dst) {
    if (!src || !dst || src == dst) {
        return;
    }

    GGML_ASSERT((src->grmr == nullptr) == (dst->grmr == nullptr));
    GGML_ASSERT((src->rbudget == nullptr) == (dst->rbudget == nullptr));

    llama_sampler_copy(src->grmr,    dst->grmr);
    llama_sampler_copy(src->rbudget, dst->rbudget);
    llama_sampler_copy(src->chain,   dst->chain);

    dst->params     = src->params;
    dst->prev       = src->prev;
    dst->cur        = src->cur;
    dst->cur_p      = src->cur_p;
    dst->cur_p.data = src->cur_p.data ? dst->cur.data() : nullptr; // re-point to dst's buffer
    dst->rng        = src->rng;
    dst->t_total_us = src->t_total_us;
    dst->fast_topk   = src->fast_topk;
    dst->fast_topk_k = src->fast_topk_k;
    dst->fast_topk_gpu    = src->fast_topk_gpu;
    dst->fast_topk_wp     = src->fast_topk_wp;
    dst->gpu_topk_allowed = src->gpu_topk_allowed;
    dst->topk_masks       = src->topk_masks;
    dst->fast_temp        = src->fast_temp;
    dst->fast_temp_allowed = src->fast_temp_allowed;
    dst->fast_temp_ban     = src->fast_temp_ban;
}

void common_perf_print(const struct llama_context * ctx, const struct common_sampler * gsmpl) {
    // TODO: measure grammar performance

    const double t_sampling_ms = gsmpl ? 1e-3*gsmpl->t_total_us : 0;

    llama_perf_sampler_data data_smpl;
    llama_perf_context_data data_ctx;

    memset(&data_smpl, 0, sizeof(data_smpl));
    memset(&data_ctx,  0, sizeof(data_ctx));

    if (gsmpl) {
        auto & data = data_smpl;

        data = llama_perf_sampler(gsmpl->chain);

        // note: the sampling time includes the samplers time + extra time spent in common/sampling
        LOG_INF("%s:    sampling time = %10.2f ms\n", __func__, t_sampling_ms);
        LOG_INF("%s:    samplers time = %10.2f ms / %5d tokens\n", __func__, data.t_sample_ms, data.n_sample);
    }

    if (ctx) {
        auto & data = data_ctx;

        data = llama_perf_context(ctx);

        const double t_end_ms = 1e-3 * ggml_time_us();

        const double t_total_ms = t_end_ms - data.t_start_ms;
        const double t_unacc_ms = t_total_ms - (t_sampling_ms + data.t_p_eval_ms + data.t_eval_ms);
        const double t_unacc_pc = 100.0 * t_unacc_ms /  t_total_ms;

        LOG_INF("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
        LOG_INF("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
        LOG_INF("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
        LOG_INF("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
        LOG_INF("%s: unaccounted time = %10.2f ms / %5.1f %%      (total - sampling - prompt eval - eval) / (total)\n", __func__, t_unacc_ms, t_unacc_pc);
        LOG_INF("%s:    graphs reused = %10d\n", __func__, data.n_reused);
        LOG_INF("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);

        common_memory_breakdown_print(ctx);
    }
}

struct llama_sampler * common_sampler_get(const struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return nullptr;
    }

    return gsmpl->chain;
}

// Row argmax for the greedy fast path. A freshly downloaded logits row (n_vocab floats, ~1 MB) is not in
// cache, so a single thread is DRAM-bound (~60 us at 248k); the row is split over a small persistent pool.
// Returns the first index of the maximum (same token as a strict-'>' scan).
struct common_argmax_pool {
    static constexpr int N = 4;
    std::mutex m;
    std::condition_variable cv, cv_done;
    std::vector<std::thread> threads;
    const float * x = nullptr;
    int n = 0, gen = 0, done = 0;
    float part[N];
    bool stop = false;

    static float max_range(const float * x, int i0, int i1) {
        constexpr int L = 16;
        float lane[L];
        for (int j = 0; j < L; ++j) {
            lane[j] = -INFINITY;
        }
        int i = i0;
        for (; i + L <= i1; i += L) {
            for (int j = 0; j < L; ++j) {
                lane[j] = x[i + j] > lane[j] ? x[i + j] : lane[j];
            }
        }
        float m = -INFINITY;
        for (int j = 0; j < L; ++j) {
            m = lane[j] > m ? lane[j] : m;
        }
        for (; i < i1; ++i) {
            m = x[i] > m ? x[i] : m;
        }
        return m;
    }
    void range(int t, int & i0, int & i1) const {
        const int chunk = (n / N + 15) & ~15;
        i0 = std::min(n, t * chunk);
        i1 = t == N - 1 ? n : std::min(n, (t + 1) * chunk);
    }
    common_argmax_pool() {
        for (int t = 1; t < N; ++t) {
            threads.emplace_back([this, t] {
                int seen = 0;
                for (;;) {
                    std::unique_lock<std::mutex> lk(m);
                    cv.wait(lk, [&] { return stop || gen != seen; });
                    if (stop) {
                        return;
                    }
                    seen = gen;
                    const float * xx = x;
                    int i0, i1;
                    range(t, i0, i1);
                    lk.unlock();
                    const float r = max_range(xx, i0, i1);
                    lk.lock();
                    part[t] = r;
                    if (++done == N - 1) {
                        cv_done.notify_one();
                    }
                }
            });
        }
    }
    ~common_argmax_pool() {
        {
            std::lock_guard<std::mutex> lk(m);
            stop = true;
        }
        cv.notify_all();
        for (auto & th : threads) {
            th.join();
        }
    }
    int argmax(const float * xx, int nn, float & best) {
        {
            std::lock_guard<std::mutex> lk(m);
            x = xx;
            n = nn;
            done = 0;
            ++gen;
        }
        cv.notify_all();
        int i0, i1;
        range(0, i0, i1);
        part[0] = max_range(xx, i0, i1);
        {
            std::unique_lock<std::mutex> lk(m);
            cv_done.wait(lk, [&] { return done == N - 1; });
        }
        best = part[0];
        for (int t = 1; t < N; ++t) {
            best = part[t] > best ? part[t] : best;
        }
        int b = 0;
        while (b < nn - 1 && !(xx[b] == best)) {
            ++b;
        }
        return b;
    }
};

static int common_argmax_row(const float * x, int n, float & best) {
    static const bool pool_on = [] {
        const char * e = getenv("LLAMA_SAMPLER_ARGMAX_THREADS");
        return e == nullptr || atoi(e) != 0;
    }();
    if (pool_on && n >= 65536) {
        static common_argmax_pool pool;
        static std::mutex use;  // one row at a time through the shared pool
        std::lock_guard<std::mutex> lk(use);
        return pool.argmax(x, n, best);
    }
    best = common_argmax_pool::max_range(x, 0, n);
    int b = 0;
    while (b < n - 1 && !(x[b] == best)) {
        ++b;
    }
    return b;
}

enum class topk_gpu_status { OK, TIE, INELIGIBLE };

// exact top-k from the GPU top-Kc candidates. Accepted only when the k+1 leading candidates (after dropping the
// masked ids) have strictly decreasing logits: then the top-k set and its order are unique, and equal the full-row
// selection, since every candidate outside the list has a logit <= the Kc-th listed logit <= cand[k]. On success
// out holds the k pairs in descending order.
// LLAMA_GPU_TOPK_DIAG=1: one line per fallback row (first 20 only)
static bool gpu_topk_diag_on() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_GPU_TOPK_DIAG");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

static void gpu_topk_diag(const char * reason, int k, int kc, int n_masked, const std::vector<llama_token_data> & cand, bool sorted) {
    if (!gpu_topk_diag_on() || g_topk_diag_printed.fetch_add(1) >= 20) {
        return;
    }
    fprintf(stderr, "llama: GPU top-K diag reason=%s k=%d Kc=%d masked_dropped=%d sorted=%d first_cand:",
            reason, k, kc, n_masked, sorted ? 1 : 0);
    const size_t m = std::min<size_t>(cand.size(), (size_t) k + 2);
    for (size_t i = 0; i < m; ++i) {
        fprintf(stderr, " (%d, %.9g)", cand[i].id, cand[i].logit);
    }
    fprintf(stderr, "\n");
}

// NOTE: the non-finite check covers every unmasked Kc candidate, not only the first k+1. Sorting needs finite
// values (NaN breaks the order), so the first k+1 cannot be selected before the check.
static topk_gpu_status gpu_topk_candidates(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, int k,
        std::vector<llama_token_data> & out) {
    const int32_t kc = llama_get_topk_ith(ctx, idx, nullptr, nullptr, 0);
    if (kc <= 0) {
        return topk_gpu_status::INELIGIBLE;
    }
    auto & ids  = gsmpl->topk_ids;
    auto & vals = gsmpl->topk_vals;
    ids.resize(kc);
    vals.resize(kc);
    if (llama_get_topk_ith(ctx, idx, ids.data(), vals.data(), kc) != kc) {
        return topk_gpu_status::INELIGIBLE;
    }

    auto & cand = gsmpl->topk_cand;
    cand.clear();
    int32_t n_masked = 0;
    bool nonfinite = false;
    for (int32_t i = 0; i < kc; ++i) {
        if (std::find(gsmpl->topk_masks.begin(), gsmpl->topk_masks.end(), ids[i]) != gsmpl->topk_masks.end()) {
            n_masked++; // -inf bias: the chain removes this token, so it is not a candidate
            continue;
        }
        nonfinite = nonfinite || !std::isfinite(vals[i]);
        cand.push_back(llama_token_data{ ids[i], vals[i], 0.0f });
    }
    if (nonfinite) {
        g_topk_nonfinite++;
        gpu_topk_diag("nonfinite", k, kc, n_masked, cand, false);
        return topk_gpu_status::TIE;
    }
    if ((int64_t) cand.size() < (int64_t) k + 1) {
        gpu_topk_diag("short", k, kc, n_masked, cand, false);
        return topk_gpu_status::INELIGIBLE;
    }

    std::sort(cand.begin(), cand.end(), [](const llama_token_data & a, const llama_token_data & b) {
        return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
    });
    // the k-th value must be strictly above the smallest listed value. Then every logit >= it is listed (any
    // unlisted logit is <= the smallest listed one), so the whole tie block around the k-th element is inside the
    // list and the (logit desc, id asc) order over the list equals the full-row order.
    if (!(cand[k - 1].logit > cand.back().logit)) {
        g_topk_tie_boundary++;
        gpu_topk_diag("tie_boundary", k, kc, n_masked, cand, true);
        return topk_gpu_status::TIE;
    }

    out.assign(cand.begin(), cand.begin() + k);
    return topk_gpu_status::OK;
}

// LLAMA_GPU_TOPK_SHADOW: rebuild the candidates from the full row (masked ids at -inf) and compare them with got
static void gpu_topk_shadow_check(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, int k,
        const std::vector<llama_token_data> & got) {
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    const float * logits = llama_get_logits_ith(ctx, idx);
    if (logits == nullptr) {
        return;
    }
    std::vector<float> row(logits, logits + n_vocab);
    for (llama_token m : gsmpl->topk_masks) {
        if (m >= 0 && m < n_vocab) {
            row[m] = -INFINITY;
        }
    }
    // reference: the full row under the same total order the chain uses (logit desc, id asc)
    std::vector<llama_token_data> all(n_vocab);
    for (int i = 0; i < n_vocab; ++i) {
        all[i] = llama_token_data{ i, row[i], 0.0f };
    }
    std::partial_sort(all.begin(), all.begin() + k, all.end(), [](const llama_token_data & a, const llama_token_data & b) {
        return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
    });
    const std::vector<llama_token_data> ref(all.begin(), all.begin() + k);
    g_topk_shadow_checked++;

    bool same = ref.size() == got.size();
    size_t first = 0;
    for (size_t i = 0; same && i < ref.size(); ++i) {
        if (ref[i].id != got[i].id || ref[i].logit != got[i].logit) {
            same = false;
            first = i;
        }
    }
    if (!same) {
        g_topk_shadow_mismatch++;
        fprintf(stderr, "llama: GPU top-K shadow MISMATCH idx=%d k=%d sizes(full=%zu gpu=%zu) first_diff=%zu", idx, k, ref.size(), got.size(), first);
        if (first < ref.size() && first < got.size()) {
            fprintf(stderr, " full=(%d, %.9g) gpu=(%d, %.9g)", ref[first].id, ref[first].logit, got[first].id, got[first].logit);
        }
        fprintf(stderr, "\n");
    }
}

void common_sampler_set_gpu_topk_allowed(struct common_sampler * gsmpl, bool allowed) {
    gsmpl->gpu_topk_allowed = allowed;
}

void common_sampler_set_fast_temp_allowed(struct common_sampler * gsmpl, bool allowed) {
    gsmpl->fast_temp_allowed = allowed;
}

namespace {
// holds fast_temp_allowed off while a caller reads the full candidate array after sampling
struct fast_temp_suspend {
    common_sampler * g;
    bool             prev;
    explicit fast_temp_suspend(common_sampler * s) : g(s), prev(s->fast_temp_allowed) { g->fast_temp_allowed = false; }
    ~fast_temp_suspend() { g->fast_temp_allowed = prev; }
};
} // namespace

// fast_temp_ban: score -inf (exp gives 0) and recompute the max over the rest, so a banned max cannot underflow the rest
static float wp_fast_temp_apply_ban(const std::vector<llama_token> & ban, float * p, int n_vocab, float max_l) {
    if (ban.empty()) {
        return max_l;
    }
    for (const llama_token t : ban) {
        if (t >= 0 && t < n_vocab) {
            p[t] = -INFINITY;
        }
    }
    float m = -INFINITY;
    for (int i = 0; i < n_vocab; ++i) {
        m = std::max(m, p[i]);
    }
    return m;
}

// Exact replay of the pure-temperature chain over the raw logits (see common_sampler_init for eligibility):
//   temp_impl:     cur_p->data[i].logit /= temp                      (float division, as in llama-sampler.cpp)
//   dist_apply:    max over scaled logits (unsorted path), p = expf(logit - max_l) stored as float,
//                  sum_cum accumulated in double, rnd = dist(rng) (one draw), sum_tgt = sum_cum*rnd,
//                  first i with running double sum_run >= sum_tgt, fallback to the last token,
//                  selected p = p / sum_cum (float /= double, as dist_apply does)
// Returns false without drawing if the chain does not end in dist; the caller then takes the full path.
// WP_SAMPLE_FAST_TEMP=3: mode-1 structure with a vectorized expf. fast_expf is a range-reduced polynomial exp
// (Cephes expf coefficients). The scalar version and the AVX2 kernel perform the same operations in the same order
// (explicit fma, round-to-nearest-even), so the scalar tail matches the vector lanes bit for bit.
static constexpr float wp_fx_log2e = 1.44269504088896341f;
static constexpr float wp_fx_c1    = 0.693359375f;       // ln2, high part (exact in float)
static constexpr float wp_fx_c2    = -2.12194440e-4f;    // ln2, low part
static constexpr float wp_fx_p0    = 1.9875691500E-4f;
static constexpr float wp_fx_p1    = 1.3981999507E-3f;
static constexpr float wp_fx_p2    = 8.3334519073E-3f;
static constexpr float wp_fx_p3    = 4.1665795894E-2f;
static constexpr float wp_fx_p4    = 1.6666665459E-1f;
static constexpr float wp_fx_p5    = 5.0000001201E-1f;

static inline float wp_fast_expf_scalar(float x) {
    if (!(x >= -103.0f)) {
        return 0.0f;
    }
    const float xc = x >= -87.3f ? x : -87.3f;
    const float n  = std::nearbyint(xc * wp_fx_log2e);
    float r = std::fma(-n, wp_fx_c1, xc);
    r = std::fma(-n, wp_fx_c2, r);
    float y = wp_fx_p0;
    y = std::fma(y, r, wp_fx_p1);
    y = std::fma(y, r, wp_fx_p2);
    y = std::fma(y, r, wp_fx_p3);
    y = std::fma(y, r, wp_fx_p4);
    y = std::fma(y, r, wp_fx_p5);
    const float z = r * r;
    y = std::fma(y, z, r);
    y = y + 1.0f;
    const int ni = (int) n;
    const uint32_t bits = (uint32_t) (ni + 127) << 23;
    float s;
    std::memcpy(&s, &bits, sizeof(s));
    return y * s;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>

#define WP_FT_TARGET __attribute__((target("avx2,fma")))

static bool wp_fast_temp_avx2_ok() {
    static const bool ok = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    }();
    return ok;
}


WP_FT_TARGET static inline __m256 wp_fast_expf_avx2(__m256 x) {
    const __m256 mask = _mm256_cmp_ps(x, _mm256_set1_ps(-103.0f), _CMP_GE_OQ);
    const __m256 xc   = _mm256_max_ps(x, _mm256_set1_ps(-87.3f));
    const __m256 n    = _mm256_round_ps(_mm256_mul_ps(xc, _mm256_set1_ps(wp_fx_log2e)),
                                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(wp_fx_c1), xc);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(wp_fx_c2), r);
    __m256 y = _mm256_set1_ps(wp_fx_p0);
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(wp_fx_p1));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(wp_fx_p2));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(wp_fx_p3));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(wp_fx_p4));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(wp_fx_p5));
    const __m256 z = _mm256_mul_ps(r, r);
    y = _mm256_fmadd_ps(y, z, r);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));
    const __m256i ni = _mm256_cvtps_epi32(n);
    const __m256 s = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23));
    return _mm256_and_ps(mask, _mm256_mul_ps(y, s));
}

// mode 3 body (AVX2/FMA). Same passes and selection as the mode-1 path; only the exp and the sum order differ.
// WP_SAMPLE_FAST_TEMP=3 rejection verify: unnormalised temperature probabilities into gsmpl->fast_temp_p (same AVX2 passes
// as the select below), returning their double sum; no RNG draw.
WP_FT_TARGET static double common_sampler_fast_temp_probs_avx2(struct common_sampler * gsmpl, const float * logits, int n_vocab) {
    const float temp = gsmpl->params.temp;
    auto & p = gsmpl->fast_temp_p;
    if ((int) p.size() != n_vocab) {
        p.resize(n_vocab);
    }
    float * pp = p.data();
    const int n8 = n_vocab & ~7;
    const __m256 vtemp = _mm256_set1_ps(temp);
    __m256 vmax = _mm256_set1_ps(-INFINITY);
    for (int i = 0; i < n8; i += 8) {
        const __m256 sv = _mm256_div_ps(_mm256_loadu_ps(logits + i), vtemp);
        _mm256_storeu_ps(pp + i, sv);
        vmax = _mm256_max_ps(vmax, sv);
    }
    alignas(32) float mx[8];
    _mm256_store_ps(mx, vmax);
    float max_l = mx[0];
    for (int k = 1; k < 8; ++k) max_l = std::max(max_l, mx[k]);
    for (int i = n8; i < n_vocab; ++i) {
        const float sv = logits[i] / temp;
        pp[i] = sv;
        max_l = std::max(max_l, sv);
    }
    max_l = wp_fast_temp_apply_ban(gsmpl->fast_temp_ban, pp, n_vocab, max_l);
    if (max_l == -INFINITY) {
        return 0.0; // every token banned: all weights 0
    }
    const __m256 vmaxl = _mm256_set1_ps(max_l);
    __m256d acc[4] = { _mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd() };
    int blk = 0;
    for (int i = 0; i < n8; i += 8, ++blk) {
        const __m256 e = wp_fast_expf_avx2(_mm256_sub_ps(_mm256_loadu_ps(pp + i), vmaxl));
        _mm256_storeu_ps(pp + i, e);
        const int k = (blk & 1) * 2;
        acc[k]     = _mm256_add_pd(acc[k],     _mm256_cvtps_pd(_mm256_castps256_ps128(e)));
        acc[k + 1] = _mm256_add_pd(acc[k + 1], _mm256_cvtps_pd(_mm256_extractf128_ps(e, 1)));
    }
    alignas(32) double a[16];
    for (int k = 0; k < 4; ++k) _mm256_store_pd(a + 4 * k, acc[k]);
    double sum = 0.0;
    for (int j = 0; j < 16; ++j) sum += a[j];
    for (int i = n8; i < n_vocab; ++i) {
        const float e = wp_fast_expf_scalar(pp[i] - max_l);
        pp[i] = e;
        sum += (double) e;
    }
    return sum;
}

// WP_REJECT_CHECK=N: every Nth rejection-verify call, the CPU lse of row 0 (log of the AVX2 probs sum plus the max of the
// scaled logits, banned ids excluded) against the device lse
static void wp_reject_check(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, float lse_gpu, int n_vocab) {
    static const int every = [] {
        const char * e = getenv("WP_REJECT_CHECK");
        return e != nullptr ? atoi(e) : 0;
    }();
    static long long n_call = 0;
    if (every <= 0 || n_call++ % every != 0) {
        return;
    }
    const float * logits = llama_get_logits_ith(ctx, idx);
    if (logits == nullptr) {
        return;
    }
    const float temp = gsmpl->params.temp;
    double mx = -INFINITY;
    for (int j = 0; j < n_vocab; ++j) {
        const bool banned = std::find(gsmpl->fast_temp_ban.begin(), gsmpl->fast_temp_ban.end(), j) != gsmpl->fast_temp_ban.end();
        if (!banned && logits[j] > -INFINITY) {
            mx = std::max(mx, (double) (logits[j] / temp));
        }
    }
    const double sum = common_sampler_fast_temp_probs_avx2(gsmpl, logits, n_vocab);
    const double cpu = std::log(sum) + mx;
    LOG_INF("WP_REJECT_CHECK row0 lse gpu=%.6f cpu=%.6f diff=%.3e\n", lse_gpu, cpu, lse_gpu - cpu);
}

WP_FT_TARGET static bool common_sampler_fast_temp_select_avx2(struct common_sampler * gsmpl, const float * logits, int n_vocab, llama_token & id) {
    const float temp = gsmpl->params.temp;
    auto & p = gsmpl->fast_temp_p;
    if ((int) p.size() != n_vocab) {
        p.resize(n_vocab);
    }
    float * pp = p.data();
    const int n8 = n_vocab & ~7;
    const __m256 vtemp = _mm256_set1_ps(temp);

    // pass 1: s = logits / temp (IEEE division, as the scalar path), running max (order-independent)
    __m256 vmax = _mm256_set1_ps(-INFINITY);
    for (int i = 0; i < n8; i += 8) {
        const __m256 s = _mm256_div_ps(_mm256_loadu_ps(logits + i), vtemp);
        _mm256_storeu_ps(pp + i, s);
        vmax = _mm256_max_ps(vmax, s);
    }
    alignas(32) float mx[8];
    _mm256_store_ps(mx, vmax);
    float max_l = mx[0];
    for (int k = 1; k < 8; ++k) {
        max_l = std::max(max_l, mx[k]);
    }
    for (int i = n8; i < n_vocab; ++i) {
        const float s = logits[i] / temp;
        pp[i] = s;
        max_l = std::max(max_l, s);
    }
    max_l = wp_fast_temp_apply_ban(gsmpl->fast_temp_ban, pp, n_vocab, max_l);
    if (max_l == -INFINITY) {
        return false; // every token banned
    }

    // optional self-check of fast_expf against libm on the first calls (reads x before pass 2 overwrites it)
    static const bool check_on = [] {
        const char * e = getenv("WP_SAMPLE_FAST_TEMP_CHECK");
        return e != nullptr && atoi(e) != 0;
    }();
    static std::atomic<int> check_calls{0};
    if (check_on) {
        const int c = check_calls.fetch_add(1);
        if (c < 20) {
            double max_rel = 0.0;
            float  x_at    = 0.0f;
            for (int i = 0; i < n_vocab; ++i) {
                const float x   = pp[i] - max_l;
                const float ref = expf(x);
                if (ref >= 1.17549435e-38f) { // normal range only
                    const double rel = std::fabs((double) wp_fast_expf_scalar(x) - (double) ref) / (double) ref;
                    if (rel > max_rel) {
                        max_rel = rel;
                        x_at    = x;
                    }
                }
            }
            fprintf(stderr, "WP_SAMPLE_FAST_TEMP_CHECK call=%d n=%d max_rel_err=%.3e at x=%.6g\n", c, n_vocab, max_rel, (double) x_at);
        }
    }

    // pass 2: e = fast_expf(s - max_l) stored as float; double sum in 4 accumulators, fixed reduction order
    const __m256 vmaxl = _mm256_set1_ps(max_l);
    __m256d acc[4] = { _mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd() };
    int blk = 0;
    for (int i = 0; i < n8; i += 8, ++blk) {
        const __m256 x = _mm256_sub_ps(_mm256_loadu_ps(pp + i), vmaxl);
        const __m256 e = wp_fast_expf_avx2(x);
        _mm256_storeu_ps(pp + i, e);
        const __m256d lo = _mm256_cvtps_pd(_mm256_castps256_ps128(e));
        const __m256d hi = _mm256_cvtps_pd(_mm256_extractf128_ps(e, 1));
        const int k = (blk & 1) * 2;
        acc[k]     = _mm256_add_pd(acc[k], lo);
        acc[k + 1] = _mm256_add_pd(acc[k + 1], hi);
    }
    alignas(32) double a[16];
    for (int k = 0; k < 4; ++k) {
        _mm256_store_pd(a + 4 * k, acc[k]);
    }
    double sum_cum = 0.0;
    for (int j = 0; j < 16; ++j) {
        sum_cum += a[j];
    }
    for (int i = n8; i < n_vocab; ++i) {
        const float e = wp_fast_expf_scalar(pp[i] - max_l);
        pp[i] = e;
        sum_cum += (double) e;
    }

    double rnd = 0.0;
    if (!llama_sampler_chain_dist_uniform(gsmpl->chain, &rnd)) {
        return false; // nothing drawn yet
    }

    // selection: sequential double scan, as dist_apply
    const double sum_tgt = sum_cum*rnd;
    double sum_run = 0.0;
    int    sel     = -1;
    for (int i = 0; i < n_vocab; ++i) {
        sum_run += pp[i];
        if (sum_run >= sum_tgt && (gsmpl->fast_temp_ban.empty() || pp[i] > 0.0f)) {
            sel = i;
            break;
        }
    }
    if (sel < 0) {
        // sum_cum was summed in a different order than this scan: pick the last token with mass
        for (int i = n_vocab - 1; i >= 0; --i) {
            if (pp[i] > 0.0f) {
                sel = i;
                break;
            }
        }
    }
    if (sel < 0) {
        sel = n_vocab - 1;
    }

    float p_sel = pp[sel];
    p_sel /= sum_cum;
    const float z_sel = logits[sel] / temp;

    gsmpl->cur.resize(1);
    gsmpl->cur[0] = llama_token_data{ sel, z_sel, p_sel };
    gsmpl->cur_p  = { gsmpl->cur.data(), 1, 0, false };

    id = sel;
    return true;
}
#endif // __x86_64__

static bool common_sampler_fast_temp_select(struct common_sampler * gsmpl, const float * logits, int n_vocab, llama_token & id) {
    if (n_vocab <= 1) {
        return false; // dist's single-candidate branch: leave it to the chain
    }

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (wp_fast_temp_mode() == 3 && wp_fast_temp_avx2_ok()) {
        return common_sampler_fast_temp_select_avx2(gsmpl, logits, n_vocab, id);
    }
#endif

    const float temp = gsmpl->params.temp;
    auto & p = gsmpl->fast_temp_p;
    if ((int) p.size() != n_vocab) {
        p.resize(n_vocab);
    }

    // temp_impl + the max loop of dist_apply (cur_p is unsorted)
    float max_l = logits[0] / temp;
    p[0] = max_l;
    for (int i = 1; i < n_vocab; ++i) {
        const float s = logits[i] / temp;
        p[i] = s;
        max_l = std::max(max_l, s);
    }
    max_l = wp_fast_temp_apply_ban(gsmpl->fast_temp_ban, p.data(), n_vocab, max_l);
    if (max_l == -INFINITY) {
        return false; // every token banned
    }

    // softmax numerators, as dist_apply: float p, double sum
    double sum_cum = 0.0f;
    for (int i = 0; i < n_vocab; ++i) {
        const float e = expf(p[i] - max_l);
        p[i] = e;
        sum_cum += e;
    }

    double rnd = 0.0;
    if (!llama_sampler_chain_dist_uniform(gsmpl->chain, &rnd)) {
        return false;
    }

    const double sum_tgt = sum_cum*rnd;

    double sum_run = 0.0f;
    int    sel     = -1;
    for (int i = 0; i < n_vocab; ++i) {
        sum_run += p[i];
        if (sum_run >= sum_tgt && (gsmpl->fast_temp_ban.empty() || p[i] > 0.0f)) {
            sel = i;
            break;
        }
    }
    if (sel < 0) {
        sel = n_vocab - 1; // dist_apply fallback
    }

    float p_sel = p[sel];
    p_sel /= sum_cum;
    const float z_sel = logits[sel] / temp;

    gsmpl->cur.resize(1);
    gsmpl->cur[0] = llama_token_data{ sel, z_sel, p_sel };
    gsmpl->cur_p  = { gsmpl->cur.data(), 1, 0, false };

    id = sel;
    return true;
}

// the per-row conditions of the pure-temperature fast branch in common_sampler_sample
static bool fast_temp_row_ok(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, bool grammar_first) {
    return gsmpl->fast_temp && gsmpl->fast_temp_allowed &&
           llama_get_sampled_token_ith(ctx, idx) == LLAMA_TOKEN_NULL &&
           llama_get_sampled_logits_ith(ctx, idx) == nullptr && llama_get_sampled_probs_ith(ctx, idx) == nullptr &&
           !(grammar_first && grammar_should_apply(gsmpl)) &&
           !(gsmpl->rbudget && common_reasoning_budget_get_state(gsmpl->rbudget) == REASONING_BUDGET_FORCING);
}

// WP_GUMBEL_CHECK=N: every Nth device draw adds p[id] and sum_j p_j^2 (the mean of p[id] under exact sampling) to S1, S2
static void wp_gumbel_check(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, llama_token id) {
    static const int every = [] {
        const char * e = getenv("WP_GUMBEL_CHECK");
        return e != nullptr ? atoi(e) : 0;
    }();
    static long long n_draw = 0, n_chk = 0;
    static double s1 = 0.0, s2 = 0.0;
    if (every <= 0 || n_draw++ % every != 0) {
        return;
    }
    const float * logits = llama_get_logits_ith(ctx, idx);
    if (logits == nullptr) {
        return;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    const float temp = gsmpl->params.temp;
    std::vector<char> banned(n_vocab, 0);
    for (const llama_token t : gsmpl->fast_temp_ban) {
        if (t >= 0 && t < n_vocab) {
            banned[t] = 1;
        }
    }
    double mx = -INFINITY;
    for (int j = 0; j < n_vocab; ++j) {
        if (!banned[j] && logits[j] > -INFINITY) {
            mx = std::max(mx, (double) (logits[j] / temp));
        }
    }
    std::vector<double> p(n_vocab, 0.0);
    double sum = 0.0;
    for (int j = 0; j < n_vocab; ++j) {
        if (!banned[j] && logits[j] > -INFINITY) {
            p[j] = std::exp((double) (logits[j] / temp) - mx);
            sum += p[j];
        }
    }
    if (sum <= 0.0) {
        return;
    }
    double sq = 0.0;
    for (int j = 0; j < n_vocab; ++j) {
        p[j] /= sum;
        sq += p[j] * p[j];
    }
    if (id >= 0 && id < n_vocab) {
        s1 += p[id];
    }
    s2 += sq;
    n_chk++;
    if (n_chk % 256 == 0) {
        LOG_INF("WP_GUMBEL_CHECK n=%lld mean_p_sel=%.5f expected=%.5f ratio=%.4f\n", n_chk, s1 / n_chk, s2 / n_chk,
                s2 > 0.0 ? s1 / s2 : 0.0);
    }
}

// one device draw per row (n <= 32); keys from the sampler stream. false: the caller samples on the host
static bool gumbel_draw(struct common_sampler * gsmpl, struct llama_context * ctx, const int32_t * rows, int32_t n, llama_token * ids, bool batched) {
    float    inv_t[32];
    uint64_t keys[32];
    for (int32_t k = 0; k < n; ++k) {
        const uint64_t hi = gsmpl->rng();
        const uint64_t lo = gsmpl->rng();
        keys[k]  = (hi << 32) | lo;
        inv_t[k] = 1.0f / gsmpl->params.temp;
    }
    const int32_t n_ban = (int32_t) gsmpl->fast_temp_ban.size();
    const bool stats = wp_gumbel_stats_on();
    const auto t0 = std::chrono::steady_clock::now();
    const int32_t got = llama_sample_gumbel_rows(ctx, rows, n, inv_t, keys, gsmpl->fast_temp_ban.data(), n_ban, ids);
    if (stats) {
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        auto & g = g_gumbel_stats;
        if (batched) {
            g.batched_us += us;
            g.batched_draws++;
        } else {
            g.single_us += us;
            g.single_draws++;
        }
    }
    if (got != n) {
        return false;
    }
    if (stats) {
        if (batched) {
            g_gumbel_stats.batched_ok++;
            g_gumbel_stats.batched_rows += n;
        } else {
            g_gumbel_stats.single_ok++;
        }
    }
    for (int32_t k = 0; k < n; ++k) {
        wp_gumbel_check(gsmpl, ctx, rows[k], ids[k]);
    }
    return true;
}

llama_token common_sampler_sample(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, bool grammar_first) {
    {
        wp_spec_timers::scope tm_sync(wp_spec_timers::PH_SAMPLE_SYNC);
        llama_synchronize(ctx);
    }

    // start measuring sampling time after the llama_context synchronization in order to not measure any ongoing async operations
    const auto tm = gsmpl->tm();

    llama_token id = LLAMA_TOKEN_NULL;

    auto & grmr  = gsmpl->grmr;
    auto & rbudget = gsmpl->rbudget;
    auto & chain = gsmpl->chain;
    auto & cur_p = gsmpl->cur_p; // initialized by set_logits

    gsmpl->last_fast_temp = false;

    if (gsmpl->fast_greedy && llama_get_sampled_token_ith(ctx, idx) == LLAMA_TOKEN_NULL &&
        llama_get_sampled_logits_ith(ctx, idx) == nullptr && llama_get_sampled_probs_ith(ctx, idx) == nullptr) {
        // LLAMA_GPU_ARGMAX: the graph's own argmax (same first-index tie rule); without logit biases it is
        // the answer, and the logits are never read back. The candidate logit is unknown (n_probs == 0 here).
        // A non-positive bias can only lower a token, so it cannot lift one above an unbiased argmax
        // (e.g. ignore_eos's -inf on EOG); a biased argmax or any positive bias takes the logits path.
        bool biases_ok = true;
        for (const auto & lb : gsmpl->biases) {
            biases_ok = biases_ok && lb.bias <= 0.0f;
        }
        if (biases_ok) {
            const llama_token am = llama_get_argmax_ith(ctx, idx);
            bool am_biased = false;
            for (const auto & lb : gsmpl->biases) {
                am_biased = am_biased || lb.token == am;
            }
            if (am != LLAMA_TOKEN_NULL && !am_biased) {
                gsmpl->cur.resize(1);
                gsmpl->cur[0] = llama_token_data{ am, 0.0f, 0.0f };
                cur_p = { gsmpl->cur.data(), 1, 0, true };
                return am;
            }
        }
        const float * logits = llama_get_logits_ith(ctx, idx);
        GGML_ASSERT(logits != nullptr);
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
        float best_l = -INFINITY;
        int   best   = common_argmax_row(logits, n_vocab, best_l);
        // the logit-bias sampler only moves the biased tokens: an unbiased raw argmax stays the
        // argmax unless a biased token's adjusted logit beats it. A biased raw argmax takes the full chain.
        bool exact = true;
        for (const auto & lb : gsmpl->biases) {
            if (lb.token == best) {
                exact = false;
                break;
            }
        }
        if (exact) {
            for (const auto & lb : gsmpl->biases) {
                const float l = logits[lb.token] + lb.bias;
                if (l > best_l) {
                    best_l = l;
                    best   = lb.token;
                }
            }
        }
        if (exact) {
            gsmpl->cur.resize(1);
            gsmpl->cur[0] = llama_token_data{ best, best_l, 0.0f };
            cur_p = { gsmpl->cur.data(), 1, 0, true };
            return best;
        }
    }

    // pure-temperature fast path (WP_SAMPLE_FAST_TEMP): raw full-vocab logits only, nothing ahead of the chain
    // reads the full row (grammar applied first, forcing reasoning budget), and the caller reads no candidates
    if (fast_temp_row_ok(gsmpl, ctx, idx, grammar_first)) {
        wp_spec_timers::scope tm_fast(wp_spec_timers::PH_SAMPLE_CHAIN);
        if (wp_gpu_gumbel_on()) {
            wp_gumbel_stats_scope stats_scope(false);
            const int32_t row = idx;
            llama_token   id  = LLAMA_TOKEN_NULL;
            if (gumbel_draw(gsmpl, ctx, &row, 1, &id, false)) {
                gsmpl->cur.resize(1);
                gsmpl->cur[0] = llama_token_data{ id, 0.0f, 0.0f };
                cur_p = { gsmpl->cur.data(), 1, 0, false };
                gsmpl->last_fast_temp = true;
                return id;
            }
        }
        const float * logits = llama_get_logits_ith(ctx, idx);
        if (logits != nullptr) {
            const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
            llama_token sel = LLAMA_TOKEN_NULL;
            if (common_sampler_fast_temp_select(gsmpl, logits, n_vocab, sel)) {
                gsmpl->last_fast_temp = true;
                return sel;
            }
        }
    }

    {
        wp_spec_timers::scope tm_setl(wp_spec_timers::PH_SAMPLE_SETLOGITS);

        // top-k fast path: only raw full-vocab logits (no backend-sampled candidates or token)
        bool topk_done = false;
        if (llama_get_sampled_token_ith(ctx, idx) == LLAMA_TOKEN_NULL &&
                llama_get_sampled_logits_ith(ctx, idx) == nullptr && llama_get_sampled_probs_ith(ctx, idx) == nullptr) {
            if (gpu_topk_env() > 0) {
                if (gsmpl->fast_topk_gpu && gsmpl->gpu_topk_allowed) {
                    const topk_gpu_status st = gpu_topk_candidates(gsmpl, ctx, idx, gsmpl->fast_topk_k, gsmpl->cur);
                    if (st == topk_gpu_status::OK) {
                        topk_done = true;
                        g_topk_rows_served++;
                        if (gpu_topk_shadow_on()) {
                            gpu_topk_shadow_check(gsmpl, ctx, idx, gsmpl->fast_topk_k, gsmpl->cur);
                        }
                    } else if (st == topk_gpu_status::TIE) {
                        g_topk_tie_fallbacks++;
                    } else {
                        g_topk_inelig_fallbacks++;
                    }
                } else {
                    g_topk_inelig_fallbacks++;
                }
            }
            // exact only while nothing ahead of the chain reads the full row: a grammar applied first can mask every
            // top-k token, a forcing reasoning budget can force a token outside them
            const bool full_row_first = (grammar_first && grammar_should_apply(gsmpl)) ||
                (rbudget && common_reasoning_budget_get_state(rbudget) == REASONING_BUDGET_FORCING);
            if (!topk_done && gsmpl->fast_topk_wp && !full_row_first) {
                const float * logits = llama_get_logits_ith(ctx, idx);
                GGML_ASSERT(logits != nullptr);
                const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
                topk_done = common_sampler_topk_select(logits, n_vocab, gsmpl->fast_topk_k, gsmpl->cur,
                                                       gsmpl->topk_masks.data(), (int) gsmpl->topk_masks.size());
            }
            if (topk_done) {
                // already sorted and sized to k: the chain's top-k step is then a no-op
                cur_p = { gsmpl->cur.data(), gsmpl->cur.size(), -1, true };
            }
        }

        if (!topk_done) {
            gsmpl->set_logits(ctx, idx);
        }
    }

    // Check if a backend sampler has already sampled a token in which case we
    // return that token id directly.
    {
        id = llama_get_sampled_token_ith(ctx, idx);

        if (id != LLAMA_TOKEN_NULL) {
            LOG_DBG("%s: Backend sampler selected token: '%d'. Will not run any CPU samplers\n", __func__, id);

            GGML_ASSERT(!gsmpl->grmr    && "using grammar in combination with backend sampling is not supported");
            GGML_ASSERT(!gsmpl->rbudget && "using reasoning budget in combination with backend sampling is not supported");

            for (size_t i = 0; i < cur_p.size; ++i) {
                if (cur_p.data[i].id == id) {
                    cur_p.selected = i;
                    break;
                }
            }

            return id;
        }
    }

    // apply reasoning budget first
    llama_sampler_apply(rbudget, &cur_p);

    if (grammar_first && grammar_should_apply(gsmpl)) {
        llama_sampler_apply(grmr, &cur_p);
    }

    {
        wp_spec_timers::scope tm_chain(wp_spec_timers::PH_SAMPLE_CHAIN);
        llama_sampler_apply(chain, &cur_p);
    }

    id = cur_p.data[cur_p.selected].id;

    if (grammar_first || !grammar_should_apply(gsmpl)) {
        return id;
    }

    // check if it the sampled token fits the grammar (grammar-based rejection sampling)
    {
        llama_token_data       single_token_data       = { id, 1.0f, 0.0f };
        llama_token_data_array single_token_data_array = { &single_token_data, 1, -1, false };

        llama_sampler_apply(grmr, &single_token_data_array);

        const bool is_valid = single_token_data_array.data[0].logit != -INFINITY;
        if (is_valid) {
            return id;
        }
    }

    // resampling:
    // if the token is not valid, sample again, but first apply the grammar sampler and then the sampling chain
    gsmpl->set_logits(ctx, idx);

    llama_sampler_apply(rbudget,  &cur_p);

    if (grammar_should_apply(gsmpl)) {
        llama_sampler_apply(grmr,  &cur_p);
    }

    llama_sampler_apply(chain, &cur_p);

    GGML_ASSERT(cur_p.selected != -1 && "no selected token during sampling - check your sampling configuration");

    id = cur_p.data[cur_p.selected].id;

    return id;
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, bool grammar_first) {
    GGML_ASSERT(idxs.size() == draft.size() + 1 && "idxs.size() must be draft.size() + 1");

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));

    // WP_SAMPLE_GPU_GUMBEL: all rows drawn in one device call, before any of them is accepted. A drawn row is used
    // only while the reasoning budget is not forcing. Once an accept makes it forcing, the remaining rows take the
    // per-row path, which applies the forcing rules.
    if (wp_gpu_gumbel_on() && idxs.size() <= 32 &&
            (!gsmpl->rbudget || common_reasoning_budget_get_state(gsmpl->rbudget) != REASONING_BUDGET_FORCING)) {
        wp_gumbel_stats_scope stats_scope(true);
        bool ok = true;
        for (const int idx : idxs) {
            ok = ok && fast_temp_row_ok(gsmpl, ctx, idx, grammar_first);
        }
        if (!ok && wp_gumbel_stats_on()) {
            g_gumbel_stats.row_ok_fail++;
        }
        int32_t rows[32];
        for (size_t k = 0; ok && k < idxs.size(); ++k) {
            rows[k] = idxs[k];
        }
        std::vector<llama_token> ids(idxs.size());
        ok = ok && gumbel_draw(gsmpl, ctx, rows, (int32_t) idxs.size(), ids.data(), true);
        if (ok) {
            bool pre = true;   // ids[k] still valid for row k
            auto take = [&](size_t k) -> llama_token {
                llama_token id = LLAMA_TOKEN_NULL;
                if (pre) {
                    id = ids[k];
                    gsmpl->cur.resize(1);
                    gsmpl->cur[0] = llama_token_data{ id, 0.0f, 0.0f };
                    gsmpl->cur_p  = { gsmpl->cur.data(), 1, 0, false };
                    gsmpl->last_fast_temp = true;
                } else {
                    id = common_sampler_sample(gsmpl, ctx, idxs[k], grammar_first);
                }
                common_sampler_accept(gsmpl, id, true);
                pre = pre && !(gsmpl->rbudget && common_reasoning_budget_get_state(gsmpl->rbudget) == REASONING_BUDGET_FORCING);
                result.push_back(id);
                return id;
            };
            size_t i = 0;
            for (; i < draft.size(); i++) {
                const llama_token id = take(i);
                if (draft[i] != id || (llama_vocab_is_eog(vocab, id) && i + 1 < draft.size())) {
                    break;
                }
            }
            if (i == draft.size()) {
                take(i);
            }
            return result;
        }
    }

    size_t i = 0;
    for (; i < draft.size(); i++) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);

        // do not accept draft tokens after an EOG - they are not output but would stay in the context
        // on replay the last token is from the target and can be EOG, so a trailing EOG is still accepted
        if (draft[i] != id || (llama_vocab_is_eog(vocab, id) && i + 1 < draft.size())) {
            break;
        }
    }

    if (i == draft.size()) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);
    }

    return result;
}

static float prob_of(const llama_token_data * data, size_t n, llama_token id) {
    for (size_t k = 0; k < n; ++k) {
        if (data[k].id == id) {
            return data[k].p;
        }
    }
    return 0.0f;
}

// Accept a drafted token with probability min(1, p/q), else draw from norm(max(0, p - q)).
// Preserves the target distribution exactly, and accepts more often than matching does when the
// draft samples instead of taking its argmax.
std::vector<llama_token> common_sampler_sample_and_accept_n_rejection(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<std::vector<llama_token_data>> & draft_q, bool grammar_first) {
    GGML_ASSERT(idxs.size()    == draft.size() + 1 && "idxs.size() must be draft.size() + 1");
    GGML_ASSERT(draft_q.size() == draft.size() && "draft_q must have one entry per draft token");


#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    // WP_SAMPLE_FAST_TEMP=3, pure-temperature chain (no grammar, no forcing reasoning budget, no backend sampling):
    // accept / residual / bonus draws straight from the AVX2 temperature probabilities -- no candidate fill, no
    // sampler chain, no sort. Same accept rule and residual distribution as the exact path below.
    if (wp_fast_temp_mode() == 3 && wp_fast_temp_avx2_ok() && gsmpl->fast_temp && gsmpl->fast_temp_allowed &&
            gsmpl->grmr == nullptr &&
            !(gsmpl->rbudget && common_reasoning_budget_get_state(gsmpl->rbudget) == REASONING_BUDGET_FORCING)) {
        bool eligible = true;
        for (int idx : idxs) {
            if (llama_get_sampled_token_ith(ctx, idx) != LLAMA_TOKEN_NULL || llama_get_sampled_logits_ith(ctx, idx) != nullptr ||
                    llama_get_sampled_probs_ith(ctx, idx) != nullptr) {
                eligible = false;
                break;
            }
        }
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
        if (eligible && n_vocab > 1) {
            std::vector<llama_token> res;
            res.reserve(idxs.size());
            std::uniform_real_distribution<float> uni(0.0f, 1.0f);
            static thread_local std::vector<float> q_tab;
            auto draw_from = [&](const float * pp, double scale, const std::vector<llama_token_data> * q) -> llama_token {
                // pp[k]*scale = p_k; with q: residual max(0, p_k - q_k), else p itself
                if (q != nullptr) {
                    llama_token q_max = 0;
                    for (const auto & e : *q) q_max = std::max(q_max, e.id);
                    if ((size_t) q_max >= q_tab.size()) q_tab.assign((size_t) q_max + 1, 0.0f);
                    for (const auto & e : *q) q_tab[e.id] = e.p;
                }
                auto r_of = [&](int k) {
                    float r = (float) (pp[k] * scale);
                    if (q != nullptr && (size_t) k < q_tab.size()) r -= q_tab[k];
                    return r > 0.0f ? r : 0.0f;
                };
                double tot = 0.0;
                for (int k = 0; k < n_vocab; ++k) tot += r_of(k);
                llama_token id = LLAMA_TOKEN_NULL;
                if (tot > 0.0) {
                    double u = (double) uni(gsmpl->rng) * tot;
                    for (int k = 0; k < n_vocab; ++k) {
                        const float r = r_of(k);
                        if (r <= 0.0f) continue;
                        id = k;
                        u -= r;
                        if (u <= 0.0) break;
                    }
                }
                if (q != nullptr) {
                    for (const auto & e : *q) q_tab[e.id] = 0.0f;
                }
                return id;
            };
            // WP_SAMPLE_GPU_GUMBEL: one device call gives every row's lse, best Gumbel candidate and the scores of its
            // q-support. Nothing is accepted before it returns, so a failed call falls through to the CPU rows below.
            const bool gpu_rows = wp_gpu_gumbel_on() && idxs.size() <= 32 && draft_q.size() == draft.size() &&
                    std::all_of(idxs.begin(), idxs.end(), [&](int idx) { return fast_temp_row_ok(gsmpl, ctx, idx, grammar_first); }) &&
                    std::all_of(draft_q.begin(), draft_q.end(), [](const std::vector<llama_token_data> & q) { return q.size() <= 16; });
            if (gpu_rows) {
                wp_reject_stats_scope stats_scope;
                const bool stats = wp_gumbel_stats_on();
                constexpr int rej_stride = 3 + 2 * 16;
                const int32_t n_rows = (int32_t) idxs.size();
                int32_t     rows[32];
                float       inv_t[32];
                uint64_t    keys[32];
                llama_token excl[32 * 16];
                float       q_of[32 * 16];
                for (int32_t k = 0; k < n_rows; ++k) {
                    rows[k]  = idxs[k];
                    inv_t[k] = 1.0f / gsmpl->params.temp;
                    const uint64_t hi = gsmpl->rng();
                    const uint64_t lo = gsmpl->rng();
                    keys[k] = (hi << 32) | lo;
                    for (int e = 0; e < 16; ++e) {
                        excl[16 * k + e] = -1;
                        q_of[16 * k + e] = 0.0f;
                    }
                    if (k < (int32_t) draft.size()) {
                        int m = 0;
                        for (const auto & qe : draft_q[k]) {
                            bool dup = qe.id < 0 || qe.id >= n_vocab;
                            for (int j = 0; j < m; ++j) dup = dup || excl[16 * k + j] == qe.id;
                            if (!dup) {
                                excl[16 * k + m] = qe.id;
                                q_of[16 * k + m] = qe.p;
                                m++;
                            }
                        }
                    }
                }

                std::vector<float> out((size_t) n_rows * rej_stride);
                const int32_t n_ban = (int32_t) gsmpl->fast_temp_ban.size();
                const auto t0 = std::chrono::steady_clock::now();
                const bool got = llama_sample_reject_rows(ctx, rows, n_rows, inv_t, keys, excl, gsmpl->fast_temp_ban.data(), n_ban, out.data()) == n_rows;
                if (stats) {
                    g_gumbel_stats.reject_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                }

                bool rows_ok = got;
                for (int32_t k = 0; rows_ok && k < n_rows; ++k) {
                    rows_ok = std::isfinite(out[(size_t) k * rej_stride]);
                }
                if (rows_ok) {
                    if (stats) {
                        g_gumbel_stats.reject_ok++;
                        g_gumbel_stats.reject_rows += n_rows;
                    }
                    wp_reject_check(gsmpl, ctx, idxs[0], out[0], n_vocab);

                    for (size_t j = 0; j <= draft.size(); ++j) {
                        const float *       o   = out.data() + j * rej_stride;
                        const float         lse = o[0];
                        const float         inv = inv_t[j];
                        const llama_token * ex  = excl + 16 * j;
                        const float *       qv  = q_of + 16 * j;
                        if (j < draft.size()) {
                            const llama_token x   = draft[j];
                            const float       q_x = prob_of(draft_q[j].data(), draft_q[j].size(), x);
                            float             p_x = 0.0f;
                            for (int e = 0; q_x > 0.0f && e < 16; ++e) {
                                if (x >= 0 && ex[e] == x) {
                                    const float l = o[3 + 2 * e];
                                    p_x = l > -INFINITY ? (float) std::exp((double) (l * inv) - lse) : 0.0f;
                                    break;
                                }
                            }
                            if (q_x > 0.0f && (p_x >= q_x || uni(gsmpl->rng) < p_x / q_x)) {
                                common_sampler_accept(gsmpl, x, true);
                                res.push_back(x);
                                continue;
                            }
                        }

                        // residual max(0, p - q) as Gumbel-max over unnormalised weights: the non-support best keeps
                        // its score; a q-support id e has weight p_e - q_e, i.e. log(p_e - q_e) + lse + G_e
                        llama_token id   = LLAMA_TOKEN_NULL;
                        double      best = -INFINITY;
                        int32_t     b_id = -1;
                        std::memcpy(&b_id, &o[2], sizeof(b_id));
                        if (b_id >= 0) {
                            best = o[1];
                            id   = b_id;
                        }
                        for (int e = 0; e < 16; ++e) {
                            const float l = o[3 + 2 * e];
                            if (ex[e] < 0 || !(l > -INFINITY)) {
                                continue;
                            }
                            const double r = std::exp((double) (l * inv) - lse) - (double) qv[e];
                            if (!(r > 0.0)) {
                                continue;
                            }
                            const double sc = std::log(r) + lse + o[4 + 2 * e];
                            if (sc > best) {
                                best = sc;
                                id   = ex[e];
                            }
                        }

                        if (id == LLAMA_TOKEN_NULL) {
                            // no residual mass on the device: this row's own distribution, as the CPU rows do
                            const float * logits = llama_get_logits_ith(ctx, idxs[j]);
                            if (logits == nullptr) {
                                break;
                            }
                            const double sum = common_sampler_fast_temp_probs_avx2(gsmpl, logits, n_vocab);
                            id = draw_from(gsmpl->fast_temp_p.data(), sum > 0.0 ? 1.0 / sum : 0.0, nullptr);
                            if (stats) {
                                g_gumbel_stats.reject_fallback_row++;
                            }
                            if (id == LLAMA_TOKEN_NULL) {
                                break;
                            }
                        }
                        common_sampler_accept(gsmpl, id, true);
                        res.push_back(id);
                        return res;
                    }
                    GGML_ASSERT(res.empty() && "gpu rejection verify failed after accepting tokens");
                }
            }

            bool ok = true;
            size_t i = 0;
            for (; i < draft.size() && ok; i++) {
                const float * logits = llama_get_logits_ith(ctx, idxs[i]);
                if (logits == nullptr) { ok = false; break; }
                const double sum = common_sampler_fast_temp_probs_avx2(gsmpl, logits, n_vocab);
                const float * pp = gsmpl->fast_temp_p.data();
                const double scale = sum > 0.0 ? 1.0 / sum : 0.0;
                const auto & q = draft_q[i];
                const float q_x = prob_of(q.data(), q.size(), draft[i]);
                const float p_x = (draft[i] >= 0 && draft[i] < n_vocab) ? (float) (pp[draft[i]] * scale) : 0.0f;
                if (q_x > 0.0f && (p_x >= q_x || uni(gsmpl->rng) < p_x / q_x)) {
                    common_sampler_accept(gsmpl, draft[i], true);
                    res.push_back(draft[i]);
                    continue;
                }
                llama_token id = draw_from(pp, scale, &q);
                if (id == LLAMA_TOKEN_NULL) id = draw_from(pp, scale, nullptr);   // q covered all of p
                if (id == LLAMA_TOKEN_NULL) { ok = false; break; }
                common_sampler_accept(gsmpl, id, true);
                res.push_back(id);
                return res;
            }
            if (ok && i == draft.size()) {
                const float * logits = llama_get_logits_ith(ctx, idxs[i]);
                if (logits != nullptr) {
                    const double sum = common_sampler_fast_temp_probs_avx2(gsmpl, logits, n_vocab);
                    const llama_token id = draw_from(gsmpl->fast_temp_p.data(), sum > 0.0 ? 1.0 / sum : 0.0, nullptr);
                    if (id != LLAMA_TOKEN_NULL) {
                        common_sampler_accept(gsmpl, id, true);
                        res.push_back(id);
                        return res;
                    }
                }
            }
            GGML_ASSERT(res.empty() && "fast rejection verify failed after accepting tokens");
        }
    }
#endif

    // reads the candidate array after sampling (common_sampler_get_candidates)
    const fast_temp_suspend no_fast_temp(gsmpl);

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    // draws come from the sampler's own stream, so they stay independent of what was drafted
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    std::vector<llama_token_data> residual;

    std::vector<llama_token_data> cand; // candidate array masked by the grammar, if there is one

    size_t i = 0;
    for (; i < draft.size(); i++) {
        // leaves the target distribution in the candidate array
        const llama_token id_tgt = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        // unsorted: the accept test and the residual draw below visit every candidate, so order is irrelevant to the
        // distribution; sorting ~200k candidates per verify row cost ~10 ms each (2026-11-29)
        const auto * cur_p = common_sampler_get_candidates(gsmpl, false);
        const auto & q     = draft_q[i];

        const bool masked = !grammar_first && grammar_should_apply(gsmpl);
        if (masked) {
            cand.assign(cur_p->data, cur_p->data + cur_p->size);
            llama_token_data_array arr = { cand.data(), cand.size(), -1, false };
            llama_sampler_apply(gsmpl->grmr, &arr);
        }

        // a candidate the grammar rejects carries no probability, whatever the target thinks
        auto p_raw = [&](size_t k) {
            return masked && cand[k].logit == -INFINITY ? 0.0f : cur_p->data[k].p;
        };

        // masking drops probability mass, so rescale what is left or the residual is over-weighted
        float p_sum = 0.0f;
        if (masked) {
            for (size_t k = 0; k < cur_p->size; ++k) {
                p_sum += p_raw(k);
            }
        }

        const float p_norm = masked && p_sum > 0.0f ? 1.0f/p_sum : 1.0f;

        auto p_of = [&](size_t k) {
            return p_raw(k)*p_norm;
        };

        // q_x is never 0 for a token the draft produced, but guard the divide
        const float q_x = prob_of(q.data(), q.size(), draft[i]);

        float p_x = 0.0f;
        // a full-vocab candidate fill is in token-id order: index directly, else scan
        if ((size_t) draft[i] < cur_p->size && cur_p->data[draft[i]].id == draft[i]) {
            p_x = p_of((size_t) draft[i]);
        } else {
            for (size_t k = 0; k < cur_p->size; ++k) {
                if (cur_p->data[k].id == draft[i]) {
                    p_x = p_of(k);
                    break;
                }
            }
        }

        if (q_x > 0.0f && (p_x >= q_x || uni(gsmpl->rng) < p_x / q_x)) {
            common_sampler_accept(gsmpl, draft[i], true);
            result.push_back(draft[i]);
            continue;
        }

        // rejected: tokens outside q's support keep all of p
        residual.clear();
        float sum = 0.0f;
        {
            // q has a handful of entries (DFlash2: top-16): mark them in a per-call table instead of scanning q for
            // every candidate
            static thread_local std::vector<float> q_tab;
            llama_token q_max = 0;
            for (const auto & e : q) q_max = std::max(q_max, e.id);
            if ((size_t) q_max >= q_tab.size()) q_tab.assign((size_t) q_max + 1, -1.0f);
            for (const auto & e : q) q_tab[e.id] = e.p;
            for (size_t k = 0; k < cur_p->size; ++k) {
                const llama_token id = cur_p->data[k].id;
                const float qv = (size_t) id < q_tab.size() && q_tab[id] >= 0.0f ? q_tab[id] : 0.0f;
                const float r = p_of(k) - qv;
                if (r > 0.0f) {
                    residual.push_back({ id, 0.0f, r });
                    sum += r;
                }
            }
            for (const auto & e : q) q_tab[e.id] = -1.0f;
        }

        llama_token id = id_tgt;
        if (sum > 0.0f) {
            float u = uni(gsmpl->rng) * sum;
            id = residual.back().id;
            for (const auto & e : residual) {
                u -= e.p;
                if (u <= 0.0f) {
                    id = e.id;
                    break;
                }
            }
        }

        common_sampler_accept(gsmpl, id, true);
        result.push_back(id);

        break;
    }

    if (i == draft.size()) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);
    }

    return result;
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const llama_tokens & draft, bool grammar_first) {
    std::vector<int> idxs(draft.size() + 1);
    for (size_t i = 0; i < idxs.size(); ++i) {
        idxs[i] = i;
    }

    return common_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft, grammar_first);
}

std::vector<llama_token> common_spec_verify_stochastic(
        size_t                        n_draft,
        const llama_token           * draft,
        const std::function<void(size_t, std::vector<llama_token_data> &)> & target_p,
        const std::function<double(size_t, llama_token)>                    & q_prob,
        const std::function<void(size_t, llama_token)>                      & on_token,
        std::mt19937                & rng,
        std::vector<float>          * accept_probs) {
    std::vector<llama_token>      result;
    std::vector<llama_token_data> cand;
    result.reserve(n_draft + 1);

    std::uniform_real_distribution<double> uni(0.0, 1.0);

    // inverse-CDF draw from non-negative weights w (not necessarily normalized)
    const auto draw = [&](const std::vector<double> & w, double sum) -> size_t {
        const double target = uni(rng) * sum;
        double run = 0.0;
        size_t last = 0;
        for (size_t j = 0; j < w.size(); ++j) {
            if (w[j] > 0.0) {
                last = j;
                run += w[j];
                if (run > target) {
                    return j;
                }
            }
        }
        return last; // rounding: fall back to the last candidate with mass
    };

    std::vector<double> w;

    for (size_t i = 0; i < n_draft; ++i) {
        target_p(i, cand);

        const llama_token x = draft[i];

        double p_x = 0.0;
        for (const auto & c : cand) {
            if (c.id == x) {
                p_x = c.p;
                break;
            }
        }

        const double q_x = q_prob(i, x);
        const double a   = q_x > 0.0 ? std::min(1.0, p_x / q_x) : (p_x > 0.0 ? 1.0 : 0.0);

        if (accept_probs) {
            accept_probs->push_back((float) a);
        }

        if (uni(rng) < a) {
            on_token(i, x);
            result.push_back(x);
            continue;
        }

        // rejected: resample from norm(max(0, p - q))
        w.assign(cand.size(), 0.0);
        double sum = 0.0;
        for (size_t j = 0; j < cand.size(); ++j) {
            w[j] = std::max(0.0, (double) cand[j].p - q_prob(i, cand[j].id));
            sum += w[j];
        }
        if (!(sum > 0.0)) {
            // p <= q everywhere up to rounding (only reachable when p ~= q): p itself is the safe choice
            for (size_t j = 0; j < cand.size(); ++j) {
                w[j] = cand[j].p;
                sum += w[j];
            }
        }
        const llama_token id = cand[draw(w, sum)].id;
        on_token(i, id);
        result.push_back(id);
        return result;
    }

    // every draft token accepted: bonus token from p_n
    target_p(n_draft, cand);
    w.assign(cand.size(), 0.0);
    double sum = 0.0;
    for (size_t j = 0; j < cand.size(); ++j) {
        w[j] = cand[j].p;
        sum += w[j];
    }
    const llama_token id = cand[draw(w, sum)].id;
    on_token(n_draft, id);
    result.push_back(id);

    return result;
}

bool common_sampler_spec_sampling_ok(const struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return false;
    }
    // Grammar: the grammar mask is applied after (or instead of) the plain chain, so the chain's
    // candidates are not the distribution the grammar-constrained exact path samples from. Keep the
    // exact-match path for grammar requests.
    if (gsmpl->grmr) {
        return false;
    }
    const auto & p = gsmpl->params;
    if (!(p.temp > 0.0f) || p.mirostat != 0 || p.xtc_probability > 0.0f) {
        return false;
    }
    for (const auto t : p.samplers) {
        if (t == COMMON_SAMPLER_TYPE_ADAPTIVE_P) {
            return false;
        }
    }
    return true;
}

// noinline: one out-of-line instance shared by the lazy path and the precompute worker thread
__attribute__((noinline))
void common_spec_q_norm_stats(const float * row, int32_t n_vocab, double inv_t, double & m_out, double & z_out) {
    double m = -INFINITY;
    for (int32_t k = 0; k < n_vocab; ++k) {
        m = std::max(m, (double) row[k]);
    }
    double z = 0.0;
    for (int32_t k = 0; k < n_vocab; ++k) {
        z += std::exp(((double) row[k] - m) * inv_t);
    }
    m_out = m;
    z_out = z;
}

void common_speculative_draft_q::pre_start() {
    pre_join();
    const size_t rows = n();
    pre_max.assign(rows, 0.0);
    pre_z  .assign(rows, 0.0);
    if (rows == 0 || !(temp > 0.0f)) {
        return;
    }
    const double  inv_t = 1.0 / (double) temp;
    const float * base  = logits.data();
    const int32_t nv    = n_vocab;
    double * pm = pre_max.data();
    double * pz = pre_z.data();
    pre_th = std::thread([=]() {
        for (size_t i = 0; i < rows; ++i) {
            common_spec_q_norm_stats(base + i * (size_t) nv, nv, inv_t, pm[i], pz[i]);
        }
    });
}

std::vector<llama_token> common_sampler_sample_and_accept_n_stochastic(
        struct common_sampler * gsmpl,
        struct llama_context  * ctx,
        const std::vector<int> & idxs,
        const llama_tokens    & draft,
        const float           * q_logits,
        int32_t                 n_vocab_q,
        float                   q_temp,
        std::mt19937          & rng,
        bool                    is_replay,
        std::vector<float>    * accept_probs,
        const double          * q_pre_max,
        const double          * q_pre_z) {
    GGML_ASSERT(idxs.size() == draft.size() + 1 && "idxs.size() must be draft.size() + 1");

    // target_p reads the candidate array after common_sampler_sample()
    const fast_temp_suspend no_fast_temp(gsmpl);

    llama_synchronize(ctx);

    // backend sampling already picked the target tokens: no host distribution to test against
    const bool backend_sampled = llama_get_sampled_token_ith(ctx, idxs.front()) != LLAMA_TOKEN_NULL;

    if (is_replay && common_sampler_spec_sampling_ok(gsmpl)) {
        // the draft is the stochastic round's own (already distribution-correct) output
        std::vector<llama_token> result;
        result.reserve(idxs.size());
        for (size_t i = 0; i < draft.size(); ++i) {
            common_sampler_accept(gsmpl, draft[i], true);
            result.push_back(draft[i]);
        }
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[draft.size()]);
        common_sampler_accept(gsmpl, id, true);
        result.push_back(id);
        return result;
    }

    if (!common_sampler_spec_sampling_ok(gsmpl) || backend_sampled || q_logits == nullptr ||
            !(q_temp > 0.0f) || n_vocab_q <= 0) {
        return common_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft);
    }

    // per-position log-sum-exp of the draft logits at q_temp, computed lazily (a rejection stops the walk)
    std::vector<double> q_max(draft.size(), 0.0);
    std::vector<double> q_z  (draft.size(), 0.0);
    std::vector<char>   q_ok (draft.size(), 0);
    const double inv_t = 1.0 / (double) q_temp;

    const auto q_prob = [&](size_t i, llama_token tok) -> double {
        const float * row = q_logits + i * (size_t) n_vocab_q;
        if (!q_ok[i]) {
            if (q_pre_max != nullptr && q_pre_z != nullptr) {
                q_max[i] = q_pre_max[i];
                q_z  [i] = q_pre_z  [i];
            } else {
                common_spec_q_norm_stats(row, n_vocab_q, inv_t, q_max[i], q_z[i]);
            }
            q_ok [i] = 1;
        }
        if (tok < 0 || tok >= n_vocab_q || !(q_z[i] > 0.0)) {
            return 0.0;
        }
        return std::exp(((double) row[tok] - q_max[i]) * inv_t) / q_z[i];
    };

    // target distribution = softmax over what the sampler chain left in cur_p (already temperature-scaled)
    const auto target_p = [&](size_t i, std::vector<llama_token_data> & cand) {
        common_sampler_sample(gsmpl, ctx, idxs[i]);

        const auto & cp = gsmpl->cur_p;
        cand.clear();
        double m = -INFINITY;
        for (size_t k = 0; k < cp.size; ++k) {
            m = std::max(m, (double) cp.data[k].logit);
        }
        double z = 0.0;
        for (size_t k = 0; k < cp.size; ++k) {
            const double e = std::isinf(m) ? 0.0 : std::exp((double) cp.data[k].logit - m);
            z += e;
        }
        for (size_t k = 0; k < cp.size; ++k) {
            const double e = z > 0.0 ? std::exp((double) cp.data[k].logit - m) / z : (k == 0 ? 1.0 : 0.0);
            if (e > 0.0) {
                cand.push_back({ cp.data[k].id, cp.data[k].logit, (float) e });
            }
        }
        if (cand.empty() && cp.size > 0) {
            cand.push_back({ cp.data[0].id, cp.data[0].logit, 1.0f });
        }
    };

    const auto on_token = [&](size_t, llama_token tok) {
        common_sampler_accept(gsmpl, tok, true);
    };

    return common_spec_verify_stochastic(draft.size(), draft.data(), target_p, q_prob, on_token, rng, accept_probs);
}

uint32_t common_sampler_get_seed(const struct common_sampler * gsmpl) {
    return llama_sampler_get_seed(gsmpl->chain);
}

const struct llama_sampler * common_sampler_get_rbudget(const struct common_sampler * gsmpl) {
    if (!gsmpl) { return nullptr; }
    return gsmpl->rbudget;
}

bool common_sampler_reasoning_budget_force(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return false;
    }

    return common_reasoning_budget_force(gsmpl->rbudget);
}

// helpers

llama_token_data_array * common_sampler_get_candidates(struct common_sampler * gsmpl, bool do_sort) {
    const auto tm = gsmpl->tm();

    if (gsmpl->last_fast_temp) {
        // the fast path never materializes the candidate array: a caller that needs it must clear
        // common_sampler_set_fast_temp_allowed() before sampling
        GGML_ABORT("%s: candidates requested after a WP_SAMPLE_FAST_TEMP sample; disable the fast path for this sampler\n", __func__);
    }

    auto * res = &gsmpl->cur_p;

    if (do_sort && !res->sorted) {
        // remember the selected token before sorting
        const llama_token id = res->data[res->selected].id;

        std::sort(res->data, res->data + res->size, [](const llama_token_data & a, const llama_token_data & b) {
            return a.p > b.p;
        });

        // restore the selected token after sorting
        for (size_t i = 0; i < res->size; ++i) {
            if (res->data[i].id == id) {
                res->selected = i;
                break;
            }
        }

        res->sorted = true;
    }

    return res;
}

llama_token common_sampler_last(const struct common_sampler * gsmpl) {
    return gsmpl->prev.rat(0);
}

std::string common_sampler_print(const struct common_sampler * gsmpl) {
    std::string result = "logits ";

    for (int i = 0; i < llama_sampler_chain_n(gsmpl->chain); i++) {
        const auto * smpl = llama_sampler_chain_get(gsmpl->chain, i);
        result += std::string("-> ");
        result += std::string(llama_sampler_name(smpl)) + " ";
    }

    return result;
}

std::string common_sampler_prev_str(common_sampler * gsmpl, llama_context * ctx_main, int n) {
    n = std::min(n, (int) gsmpl->prev.size());

    if (n <= 0) {
        return "";
    }

    std::string result;
    result.reserve(8*n); // 8 is the average length of a token [citation needed], TODO: compute this from the vocab

    for (int i = n - 1; i >= 0; i--) {
        const llama_token id = gsmpl->prev.rat(i);

        GGML_ASSERT(id != LLAMA_TOKEN_NULL && "null token in the sampling history - should not happen");

        result += common_token_to_piece(ctx_main, id);
    }

    return result;
}

char common_sampler_type_to_chr(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return 'd';
        case COMMON_SAMPLER_TYPE_TOP_K:       return 'k';
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return 'y';
        case COMMON_SAMPLER_TYPE_TOP_P:       return 'p';
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return 's';
        case COMMON_SAMPLER_TYPE_MIN_P:       return 'm';
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return 't';
        case COMMON_SAMPLER_TYPE_XTC:         return 'x';
        case COMMON_SAMPLER_TYPE_INFILL:      return 'i';
        case COMMON_SAMPLER_TYPE_PENALTIES:   return 'e';
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return 'a';
        default : return '?';
    }
}

std::string common_sampler_type_to_str(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return "dry";
        case COMMON_SAMPLER_TYPE_TOP_K:       return "top_k";
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return "typ_p";
        case COMMON_SAMPLER_TYPE_TOP_P:       return "top_p";
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return "top_n_sigma";
        case COMMON_SAMPLER_TYPE_MIN_P:       return "min_p";
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return "temperature";
        case COMMON_SAMPLER_TYPE_XTC:         return "xtc";
        case COMMON_SAMPLER_TYPE_INFILL:      return "infill";
        case COMMON_SAMPLER_TYPE_PENALTIES:   return "penalties";
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return "adaptive_p";
        default : return "";
    }
}

std::vector<common_sampler_type> common_sampler_types_from_names(const std::vector<std::string> & names) {
    // sampler names can be written multiple ways; generate aliases from canonical names
    static const auto sampler_name_map = []{
        // canonical sampler name mapping
        std::unordered_map<std::string, common_sampler_type> canonical_name_map {
            { "dry",         COMMON_SAMPLER_TYPE_DRY         },
            { "top_k",       COMMON_SAMPLER_TYPE_TOP_K       },
            { "top_p",       COMMON_SAMPLER_TYPE_TOP_P       },
            { "top_n_sigma", COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
            { "typ_p",       COMMON_SAMPLER_TYPE_TYPICAL_P   },
            { "min_p",       COMMON_SAMPLER_TYPE_MIN_P       },
            { "temperature", COMMON_SAMPLER_TYPE_TEMPERATURE },
            { "xtc",         COMMON_SAMPLER_TYPE_XTC         },
            { "infill",      COMMON_SAMPLER_TYPE_INFILL      },
            { "penalties",   COMMON_SAMPLER_TYPE_PENALTIES   },
            { "adaptive_p",  COMMON_SAMPLER_TYPE_ADAPTIVE_P  }
        };
        std::unordered_map<std::string, common_sampler_type> alias_name_map;
        for (const auto & entry : canonical_name_map) {
            const std::string & canonical = entry.first;
            if (canonical.find('_') == std::string::npos) {
                continue;
            }
            // kebab-case: "top-k", "min-p", etc.
            {
                std::string kebab_case = canonical;
                std::replace(kebab_case.begin(), kebab_case.end(), '_', '-');
                alias_name_map.insert({kebab_case, entry.second});
            }
            // no dash: "topk", "minp", etc.
            {
                std::string no_dash = canonical;
                no_dash.erase(std::remove(no_dash.begin(), no_dash.end(), '_'), no_dash.end());
                alias_name_map.insert({no_dash, entry.second});
            }
        }
        // misc. aliases
        alias_name_map.insert({"nucleus", COMMON_SAMPLER_TYPE_TOP_P});
        alias_name_map.insert({"temp",    COMMON_SAMPLER_TYPE_TEMPERATURE});
        alias_name_map.insert({"typ",     COMMON_SAMPLER_TYPE_TYPICAL_P});
        // include aliases + canonical names in the complete mapping
        alias_name_map.merge(canonical_name_map);
        return alias_name_map;
    }();

    std::vector<common_sampler_type> samplers;
    samplers.reserve(names.size());

    for (const auto & name : names) {
        std::string name_lower = name;
        std::transform(name_lower.begin(), name_lower.end(), name_lower.begin(), ::tolower);
        auto sampler = sampler_name_map.find(name_lower);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
            continue;
        }
        LOG_WRN("%s: unable to match sampler by name '%s'\n", __func__, name_lower.c_str());
    }

    return samplers;
}

std::vector<common_sampler_type> common_sampler_types_from_chars(const std::string & chars) {
    std::unordered_map<char, common_sampler_type> sampler_name_map = {
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_DRY),         COMMON_SAMPLER_TYPE_DRY },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_K),       COMMON_SAMPLER_TYPE_TOP_K },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TYPICAL_P),   COMMON_SAMPLER_TYPE_TYPICAL_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_P),       COMMON_SAMPLER_TYPE_TOP_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_N_SIGMA), COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_MIN_P),       COMMON_SAMPLER_TYPE_MIN_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TEMPERATURE), COMMON_SAMPLER_TYPE_TEMPERATURE },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_XTC),         COMMON_SAMPLER_TYPE_XTC },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_INFILL),      COMMON_SAMPLER_TYPE_INFILL },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_PENALTIES),   COMMON_SAMPLER_TYPE_PENALTIES },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_ADAPTIVE_P),  COMMON_SAMPLER_TYPE_ADAPTIVE_P },
    };

    std::vector<common_sampler_type> samplers;
    samplers.reserve(chars.size());

    for (const auto & c : chars) {
        const auto sampler = sampler_name_map.find(c);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
        } else {
            LOG_WRN("%s: unable to match sampler by char '%c'\n", __func__, c);
        }
    }

    return samplers;
}

void common_sampling_add_preserved_tokens(common_params_sampling & sampling, const llama_vocab * vocab, const std::vector<std::string> & tokens) {
    GGML_ASSERT(vocab != nullptr);
    for (const auto & t : tokens) {
        auto ids = common_tokenize(vocab, t, false, true);
        if (ids.size() == 1) {
            sampling.preserved_tokens.insert(ids[0]);
        }
    }
}

void common_sampling_add_grammar_triggers(common_params_sampling & sampling, const llama_vocab * vocab, std::vector<common_grammar_trigger> triggers) {
    GGML_ASSERT(vocab != nullptr);
    for (auto & trigger : triggers) {
        if (trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD) {
            const auto & word = trigger.value;
            auto ids = common_tokenize(vocab, word, false, true);
            if (ids.size() == 1) {
                auto token = ids[0];
                if (std::find(sampling.preserved_tokens.begin(), sampling.preserved_tokens.end(), (llama_token) token) == sampling.preserved_tokens.end()) {
                    throw std::runtime_error("Grammar trigger word should be marked as preserved token: " + word);
                }
                common_grammar_trigger token_trigger;
                token_trigger.type  = COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN;
                token_trigger.value = word;
                token_trigger.token = token;
                sampling.grammar_triggers.push_back(std::move(token_trigger));
            } else {
                sampling.grammar_triggers.push_back({COMMON_GRAMMAR_TRIGGER_TYPE_WORD, word});
            }
        } else {
            sampling.grammar_triggers.push_back(std::move(trigger));
        }
    }
    if (sampling.grammar_lazy && sampling.grammar_triggers.empty()) {
        throw std::runtime_error("Error: no triggers set for lazy grammar!");
    }
}
