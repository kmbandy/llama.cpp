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

bool common_sampler_topk_select(const float * logits, int n, int k, std::vector<llama_token_data> & out) {
    if (k <= 0 || k > 128 || k >= n) {
        return false;
    }
    // LLAMA_GPU_TOPK>0 orders ties by token id (llama-sampler.cpp); this heap selection does not, so it defers to the chain
    static const bool canonical = [] {
        const char * e = getenv("LLAMA_GPU_TOPK");
        return e == nullptr || atoi(e) > 0;
    }();
    if (canonical) {
        return false;
    }

    // same call sequence as std::partial_sort(first, first + k, last, comp) on the identity-ordered
    // vocab array: make_heap on the first k, then pop_heap for each element that beats the heap top
    out.resize(k + 1);
    for (int i = 0; i < k; ++i) {
        out[i] = llama_token_data{ i, logits[i], 0.0f };
    }
    std::make_heap(out.begin(), out.begin() + k, topk_logit_gt);

    float thr = out[0].logit;
    for (int i = k; i < n; ++i) {
        if (logits[i] > thr) {
            out[k] = llama_token_data{ i, logits[i], 0.0f };
            std::pop_heap(out.begin(), out.begin() + k + 1, topk_logit_gt);
            thr = out[0].logit;
        }
    }

    std::sort_heap(out.begin(), out.begin() + k, topk_logit_gt);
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
        bool ok = params.mirostat == 0 && !grmr && !rbudget && !params.backend_sampling;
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
        const bool wp_ok  = wp_enabled && ok && params.logit_bias.empty() && n_suppress == 0;
        const bool gpu_ok = ok && bias_ok && masks.size() <= 8 && params.n_probs == 0 && gpu_topk_env() > 0;
        result->fast_topk_wp  = wp_ok  && k > 0 && k <= 128;
        result->fast_topk_gpu = gpu_ok && k > 0 && k <= 128;
        result->fast_topk    = result->fast_topk_wp || result->fast_topk_gpu;
        result->fast_topk_k  = k;
        result->topk_masks   = masks;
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
    return res;
}

// cur and cur_p are scratch: set_logits() or the greedy fast path rewrites them before any read
struct common_sampler * common_sampler_clone_state(common_sampler * gsmpl) {
    return new common_sampler {
        /* .params  = */ gsmpl->params,
        /* .grmr    = */ llama_sampler_clone(gsmpl->grmr),
        /* .rbudget = */ llama_sampler_clone(gsmpl->rbudget),
        /* .chain   = */ llama_sampler_clone(gsmpl->chain),
        /* .prev    = */ gsmpl->prev,
        /* .cur     = */ {},
        /* .cur_p   = */ {},
        /* .rng     = */ gsmpl->rng,
    };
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
            if (!topk_done && gsmpl->fast_topk_wp) {
                const float * logits = llama_get_logits_ith(ctx, idx);
                GGML_ASSERT(logits != nullptr);
                const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
                topk_done = common_sampler_topk_select(logits, n_vocab, gsmpl->fast_topk_k, gsmpl->cur);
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

        const auto * cur_p = common_sampler_get_candidates(gsmpl, true);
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
        for (size_t k = 0; k < cur_p->size; ++k) {
            if (cur_p->data[k].id == draft[i]) {
                p_x = p_of(k);
                break;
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
        for (size_t k = 0; k < cur_p->size; ++k) {
            const float r = p_of(k) - prob_of(q.data(), q.size(), cur_p->data[k].id);
            if (r > 0.0f) {
                residual.push_back({ cur_p->data[k].id, 0.0f, r });
                sum += r;
            }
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
