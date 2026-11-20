#include "pipe-prefetch-hints.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace pipe_expert_dispatcher {
namespace {

static constexpr char     NGRAM_MAGIC[8] = { 'W', 'P', 'N', 'G', 'R', 'A', 'M', '\0' };
static constexpr uint32_t NGRAM_VERSION  = 1;

void read_exact(std::ifstream & input, void * data, size_t size) {
    input.read(static_cast<char *>(data), (std::streamsize) size);
    if (!input) {
        throw std::runtime_error("truncated n-gram hint table");
    }
}

uint16_t read_u16(std::ifstream & input) {
    uint8_t data[2];
    read_exact(input, data, sizeof(data));
    return (uint16_t) data[0] | ((uint16_t) data[1] << 8);
}

uint32_t read_u32(std::ifstream & input) {
    uint8_t data[4];
    read_exact(input, data, sizeof(data));
    return (uint32_t) data[0] | ((uint32_t) data[1] << 8) | ((uint32_t) data[2] << 16) | ((uint32_t) data[3] << 24);
}

uint64_t read_u64(std::ifstream & input) {
    uint64_t result = 0;
    for (int shift = 0; shift < 64; shift += 8) {
        uint8_t byte = 0;
        read_exact(input, &byte, 1);
        result |= (uint64_t) byte << shift;
    }
    return result;
}

std::vector<int32_t> rank_top(const std::vector<double> & scores, int32_t top_m) {
    top_m = std::max<int32_t>(0, std::min<int32_t>(top_m, hint_expert_cap((int32_t) scores.size())));
    std::vector<int32_t> ranked(scores.size());
    std::iota(ranked.begin(), ranked.end(), 0);
    std::partial_sort(ranked.begin(), ranked.begin() + top_m, ranked.end(), [&scores](int32_t a, int32_t b) {
        if (scores[(size_t) a] != scores[(size_t) b]) {
            return scores[(size_t) a] > scores[(size_t) b];
        }
        return a < b;
    });
    ranked.resize((size_t) top_m);
    std::sort(ranked.begin(), ranked.end());
    return ranked;
}

// rank_top plus a softmax probability floor. Ported from the whole-expert
// pager's RouterPredictor::predict (wp-router-predictor.cpp), which is the
// version this mechanism was proven in.
//
// The softmax runs over ALL n_expert pooled scores, so the denominator is the
// layer's whole routing mass and the resulting p is comparable across layers --
// that is what makes ONE threshold meaningful for every layer. Scores are
// shifted by the max before exp() for the usual overflow reason.
//
// Emission stops at the FIRST expert below the floor rather than skipping it:
// the candidates are in descending score order, so every later one is lower too.
std::vector<int32_t> rank_top_gated(const std::vector<double> & scores,
                                    const std::vector<double> & logits,
                                    int32_t top_m, float min_conf) {
    if (scores.empty() || logits.size() != scores.size()) {
        return {};
    }
    // RANK on `scores` (the model's own selection rule), GATE on `logits`.
    const double max_score = *std::max_element(logits.begin(), logits.end());
    double denom = 0.0;
    for (const double s : logits) {
        denom += std::exp(s - max_score);
    }
    if (!(denom > 0.0)) {
        denom = 1.0;
    }

    // Rank first, then gate: rank_top already resolves ties deterministically
    // (score desc, then expert id asc), and the hint dedup downstream depends
    // on the surviving set being a pure function of the activations.
    std::vector<int32_t> ranked = rank_top(scores, top_m);
    // rank_top returns ASCENDING ids, so re-order by score to apply the floor.
    std::sort(ranked.begin(), ranked.end(), [&scores](int32_t a, int32_t b) {
        if (scores[(size_t) a] != scores[(size_t) b]) {
            return scores[(size_t) a] > scores[(size_t) b];
        }
        return a < b;
    });

    std::vector<int32_t> kept;
    kept.reserve(ranked.size());
    for (const int32_t expert : ranked) {
        const double p = std::exp(logits[(size_t) expert] - max_score) / denom;
        if (p < (double) min_conf) {
            break;
        }
        kept.push_back(expert);
    }
    std::sort(kept.begin(), kept.end());   // back to the wire's ascending order
    return kept;
}

// Vector-extension f32x8 for the block logits kernel (GCC/Clang).
typedef float v8f __attribute__((vector_size(32)));

// Raw router logits for a block of token rows: out[t * n_expert + e] = dot(activations row t,
// weights row e). Experts are the OUTER loop and token rows are processed in groups of 4 INNER,
// so each weight row is streamed from memory once per group and reused across the group's
// token rows (activations are small and stay cache-resident). Remainder rows use g < 4.
void router2_logits_block(const float * weights, const float * activations, int64_t n_tokens,
                          int32_t n_expert, int32_t n_embd, std::vector<float> & out) {
    out.resize((size_t) n_tokens * (size_t) n_expert);
    const size_t  ne      = (size_t) n_embd;
    const int32_t vec_end = n_embd - (n_embd % 16);
    for (int32_t e = 0; e < n_expert; ++e) {
        const float * w = weights + (size_t) e * ne;
        for (int64_t t0 = 0; t0 < n_tokens; t0 += 4) {
            const int g = (int) std::min<int64_t>(4, n_tokens - t0);
            v8f   a0[4] = {};
            v8f   a1[4] = {};
            float tail[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (int32_t i = 0; i < vec_end; i += 16) {
                v8f wl, wh;
                __builtin_memcpy(&wl, w + i, sizeof(v8f));
                __builtin_memcpy(&wh, w + i + 8, sizeof(v8f));
                for (int k = 0; k < g; ++k) {
                    const float * h = activations + (size_t) (t0 + k) * ne + i;
                    v8f hl, hh;
                    __builtin_memcpy(&hl, h, sizeof(v8f));
                    __builtin_memcpy(&hh, h + 8, sizeof(v8f));
                    a0[k] += hl * wl;
                    a1[k] += hh * wh;
                }
            }
            for (int32_t i = vec_end; i < n_embd; ++i) {
                for (int k = 0; k < g; ++k) {
                    tail[k] += activations[(size_t) (t0 + k) * ne + (size_t) i] * w[i];
                }
            }
            for (int k = 0; k < g; ++k) {
                const v8f s = a0[k] + a1[k];
                float lanes[8];
                __builtin_memcpy(lanes, &s, sizeof(lanes));
                float dot = tail[k];
                for (int j = 0; j < 8; ++j) {
                    dot += lanes[j];
                }
                out[(size_t) (t0 + k) * (size_t) n_expert + (size_t) e] = dot;
            }
        }
    }
}

// Post-dot pass for one row, starting from precomputed raw logits for
// one row (row_logits[0..n_expert-1]).
double router2_score_from_logits(const float * row_logits, const float * bias, int32_t n_expert,
                                 std::vector<double> & logits, std::vector<double> & scores,
                                 std::vector<int32_t> & order) {
    double max_logit = -std::numeric_limits<double>::infinity();
    for (int32_t expert = 0; expert < n_expert; ++expert) {
        const float dot = row_logits[expert];
        logits[(size_t) expert] = (double) dot;
        const float softplus =
            std::max(dot, 0.0f) + std::log1p(std::exp(-std::fabs(dot)));
        scores[(size_t) expert] = (double) std::sqrt(softplus) + (double) bias[expert];
        order[(size_t) expert]  = expert;
        max_logit = std::max(max_logit, logits[(size_t) expert]);
    }
    double denom = 0.0;
    for (int32_t expert = 0; expert < n_expert; ++expert) {
        denom += std::exp(logits[(size_t) expert] - max_logit);
    }
    if (!(denom > 0.0)) {
        denom = 1.0;
    }
    double best_p = 0.0;
    for (int32_t expert = 0; expert < n_expert; ++expert) {
        best_p = std::max(best_p, std::exp(logits[(size_t) expert] - max_logit) / denom);
    }
    return best_p;
}

}  // namespace

int32_t hint_expert_cap(int32_t n_expert) {
    static const int32_t configured = [] {
        const char * e = std::getenv("WP_HINT_MAX_EXPERTS");
        const long   n = (e != nullptr && e[0] != '\0') ? std::strtol(e, nullptr, 10) : (long) PREFETCH_HINT_MAX_EXPERTS;
        return (int32_t) std::max<long>(1, std::min<long>(n, INT32_MAX));
    }();
    return std::max<int32_t>(0, std::min<int32_t>(configured, n_expert));
}

float router2_margin() {
    static const float value = [] {
        const char * e = std::getenv("WP_HINT_ROUTER2_MARGIN");
        if (e == nullptr || e[0] == '\0') {
            return 0.15f;   // was 0.0 (gate off) in-tree; 0.15 sits in the 0.1-0.2 band the
                            // offline scoring picked (63% useful at 0.2, 26% with no gate)
        }
        const float f = std::strtof(e, nullptr);
        return f > 0.0f ? f : 0.0f;   // 0 = margin gate off (old default)
    }();
    return value;
}

float router2_margin_late() {
    static const float value = [] {
        const char * e = std::getenv("WP_HINT_ROUTER2_MARGIN_LATE");
        if (e == nullptr || e[0] == '\0') {
            return router2_margin();   // unset: rows >= 2 use the same margin
        }
        const float f = std::strtof(e, nullptr);
        return f > 0.0f ? f : 0.0f;
    }();
    return value;
}

namespace {
// Comma or colon list -> one optional double per element (nullopt = empty / "-" / unparsable).
// Colon exists because the router preset's env line is itself comma-separated.
std::vector<std::pair<bool, double>> parse_by_d(const char * name) {
    std::vector<std::pair<bool, double>> out;
    const char * e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') {
        return out;
    }
    std::string s(e);
    size_t      pos = 0;
    while (pos <= s.size()) {
        size_t      end = s.find_first_of(",:", pos);
        if (end == std::string::npos) {
            end = s.size();
        }
        const std::string tok = s.substr(pos, end - pos);
        char *            endp = nullptr;
        const double      v    = std::strtod(tok.c_str(), &endp);
        out.emplace_back(!tok.empty() && endp != tok.c_str() && v >= 0.0, v);
        pos = end + 1;
    }
    return out;
}
}  // namespace

float router2_margin_for_d(int32_t d) {
    static const auto list = parse_by_d("WP_HINT_ROUTER2_MARGIN_BY_D");
    if (d >= 1 && (size_t) d <= list.size() && list[(size_t) d - 1].first) {
        return (float) list[(size_t) d - 1].second;
    }
    return router2_margin();
}

float router2_margin_late_for_d(int32_t d) {
    static const bool late_set = [] {
        const char * e = std::getenv("WP_HINT_ROUTER2_MARGIN_LATE");
        return e != nullptr && e[0] != '\0';
    }();
    return late_set ? router2_margin_late() : router2_margin_for_d(d);
}

int32_t router2_topm_for_d(int32_t d, int32_t base_top_m) {
    static const auto list = parse_by_d("WP_HINT_ROUTER2_TOPM_BY_D");
    if (d >= 1 && (size_t) d <= list.size() && list[(size_t) d - 1].first && list[(size_t) d - 1].second >= 1.0) {
        return std::min<int32_t>(hint_expert_cap(INT32_MAX), (int32_t) list[(size_t) d - 1].second);
    }
    return base_top_m;
}

std::vector<int32_t> router2_top_experts(const float * weights,
                                         const float * bias,
                                         const float * activations,
                                         int64_t       n_tokens,
                                         int32_t       n_expert,
                                         int32_t       n_embd,
                                         int32_t       top_m,
                                         float         min_conf) {
    router2_scratch scratch;
    return router2_top_experts(weights, bias, activations, n_tokens, n_expert, n_embd,
                               top_m, min_conf, scratch);
}

std::vector<int32_t> router2_top_experts(const float *      weights,
                                         const float *      bias,
                                         const float *      activations,
                                         int64_t            n_tokens,
                                         int32_t            n_expert,
                                         int32_t            n_embd,
                                         int32_t            top_m,
                                         float              min_conf,
                                         router2_scratch &  scratch) {
    if (weights == nullptr || bias == nullptr || activations == nullptr || n_tokens <= 0 || n_expert <= 0 ||
        n_embd <= 0 || top_m <= 0) {
        return {};
    }

    top_m = std::min(top_m, n_expert);
    // Reuse the caller's scratch: resize only grows the underlying buffer
    // (never shrinks capacity), and every slot is overwritten below before
    // it is read, so no explicit clear is needed for logits/scores/order.
    std::vector<int> &     hits   = scratch.hits;
    std::vector<double> &  logits = scratch.logits;
    std::vector<double> &  scores = scratch.scores;
    std::vector<int32_t> & order  = scratch.order;
    hits.assign((size_t) n_expert, 0);
    logits.resize((size_t) n_expert);
    scores.resize((size_t) n_expert);
    order.resize((size_t) n_expert);
    router2_logits_block(weights, activations, n_tokens, n_expert, n_embd, scratch.block);
    double best_p = 0.0;
    for (int64_t token = 0; token < n_tokens; ++token) {
        const float * row_logits = scratch.block.data() + (size_t) token * (size_t) n_expert;
        best_p = std::max(best_p, router2_score_from_logits(row_logits, bias, n_expert,
                                                            logits, scores, order));
        // WP_HINT_ROUTER2_MARGIN=x (default 0.15; 0 = off) keeps only experts whose score beats this
        // token's (top_m+1)-th best by at least x. Tuned offline on decode traces of one DeepSeek-V4.1
        // run (top-6 at L+2): no gate reads 26% useful at 44% miss recall, 0.2 reads 63% useful at 20%.
        const float margin = router2_margin();
        const int32_t n_sort = margin > 0.0f ? std::min(top_m + 1, n_expert) : top_m;
        std::partial_sort(order.begin(), order.begin() + n_sort, order.end(),
                          [&scores](int32_t a, int32_t b) {
                              if (scores[(size_t) a] != scores[(size_t) b]) {
                                  return scores[(size_t) a] > scores[(size_t) b];
                              }
                              return a < b;
                          });
        const double floor_score = margin > 0.0f && n_sort > top_m
            ? scores[(size_t) order[(size_t) top_m]] + (double) margin
            : -std::numeric_limits<double>::infinity();
        for (int32_t i = 0; i < top_m; ++i) {
            if (scores[(size_t) order[(size_t) i]] >= floor_score) {
                ++hits[(size_t) order[(size_t) i]];
            }
        }
    }
    if (min_conf > 0.0f && best_p < (double) min_conf) {
        return {};
    }
    std::vector<int32_t> & kept = scratch.kept;
    kept.clear();
    kept.reserve((size_t) n_expert);
    for (int32_t expert = 0; expert < n_expert; ++expert) {
        if (hits[(size_t) expert] > 0) {
            kept.push_back(expert);
        }
    }
    const size_t kept_cap = (size_t) hint_expert_cap(n_expert);
    if (kept.size() > kept_cap) {
        std::nth_element(kept.begin(),
                         kept.begin() + (ptrdiff_t) kept_cap, kept.end(),
                         [&hits](int32_t a, int32_t b) {
                             if (hits[(size_t) a] != hits[(size_t) b]) {
                                 return hits[(size_t) a] > hits[(size_t) b];
                             }
                             return a < b;
                         });
        kept.resize(kept_cap);
        std::sort(kept.begin(), kept.end());
    }
    // Caller receives its own copy -- scratch.kept is overwritten next call.
    return std::vector<int32_t>(kept.begin(), kept.end());
}

std::vector<std::vector<int32_t>> router2_row_tiers(const float *     weights,
                                                    const float *     bias,
                                                    const float *     activations,
                                                    int64_t           n_tokens,
                                                    int32_t           n_expert,
                                                    int32_t           n_embd,
                                                    int32_t           top_m,
                                                    int32_t           row_cap,
                                                    float             min_conf,
                                                    float             margin,
                                                    float             margin_late,
                                                    size_t            total_cap,
                                                    router2_scratch & scratch) {
    std::vector<std::vector<int32_t>> tiers;
    if (weights == nullptr || bias == nullptr || activations == nullptr || n_tokens <= 0 || n_expert <= 0 ||
        n_embd <= 0 || top_m <= 0) {
        return tiers;
    }
    top_m = std::min(top_m, n_expert);
    const int32_t cap = row_cap > 0 ? std::min(row_cap, top_m) : top_m;

    std::vector<int> &     seen   = scratch.hits;   // dedup across rows
    std::vector<double> &  logits = scratch.logits;
    std::vector<double> &  scores = scratch.scores;
    std::vector<int32_t> & order  = scratch.order;
    seen.assign((size_t) n_expert, 0);
    logits.resize((size_t) n_expert);
    scores.resize((size_t) n_expert);
    order.resize((size_t) n_expert);

    // Score every row first: the confidence gate is all-or-nothing on the
    // layer (best p over ALL rows), so a layer that fails it must emit
    // nothing, not just row 0's share.
    router2_logits_block(weights, activations, n_tokens, n_expert, n_embd, scratch.block);
    double best_p = 0.0;
    std::vector<std::vector<int32_t>> ranked((size_t) n_tokens);
    for (int64_t token = 0; token < n_tokens; ++token) {
        const float * row_logits = scratch.block.data() + (size_t) token * (size_t) n_expert;
        best_p = std::max(best_p, router2_score_from_logits(row_logits, bias, n_expert,
                                                            logits, scores, order));
        const float   m      = token >= 2 ? margin_late : margin;
        const int32_t n_sort = m > 0.0f ? std::min(cap + 1, n_expert) : cap;
        std::partial_sort(order.begin(), order.begin() + n_sort, order.end(),
                          [&scores](int32_t a, int32_t b) {
                              if (scores[(size_t) a] != scores[(size_t) b]) {
                                  return scores[(size_t) a] > scores[(size_t) b];
                              }
                              return a < b;
                          });
        const double floor_score = m > 0.0f && n_sort > cap
            ? scores[(size_t) order[(size_t) cap]] + (double) m
            : -std::numeric_limits<double>::infinity();
        // Best-ranked first: a total_cap cut below drops the weakest picks.
        for (int32_t i = 0; i < cap; ++i) {
            if (scores[(size_t) order[(size_t) i]] >= floor_score) {
                ranked[(size_t) token].push_back(order[(size_t) i]);
            }
        }
    }
    if (min_conf > 0.0f && best_p < (double) min_conf) {
        return tiers;
    }
    // Row 0 first, then each later row's experts not already claimed. Every
    // row keeps its own quota (nothing here ranks rows against each other),
    // which is the point: a vote-ranked global cap starves late rows.
    size_t total = 0;
    for (int64_t token = 0; token < n_tokens; ++token) {
        std::vector<int32_t> tier;
        for (const int32_t expert : ranked[(size_t) token]) {
            if (total_cap != 0 && total >= total_cap) {
                break;
            }
            if (seen[(size_t) expert] == 0) {
                seen[(size_t) expert] = 1;
                tier.push_back(expert);
                ++total;
            }
        }
        if (!tier.empty()) {
            std::sort(tier.begin(), tier.end());   // the wire's ascending order
            tiers.push_back(std::move(tier));
        }
    }
    return tiers;
}

void router2_trace_scores(const float *     weights,
                          const float *     bias,
                          const float *     activations,
                          int64_t           n_tokens,
                          int32_t           n_expert,
                          int32_t           n_embd,
                          int32_t           top_n,
                          router2_scratch & scratch,
                          uint16_t *        ids_out,
                          float *           score_out,
                          float *           prob_out) {
    if (weights == nullptr || bias == nullptr || activations == nullptr || n_tokens <= 0 || n_expert <= 0 ||
        n_embd <= 0 || top_n <= 0) {
        return;
    }
    std::vector<double> &  logits = scratch.logits;
    std::vector<double> &  scores = scratch.scores;
    std::vector<int32_t> & order  = scratch.order;
    logits.resize((size_t) n_expert);
    scores.resize((size_t) n_expert);
    order.resize((size_t) n_expert);
    const int32_t n_sort = std::min(top_n, n_expert);
    // Raw logits for all rows in one vectorised block pass (same kernel the
    // selection scorer uses) instead of a scalar dot per row here. Summation
    // order differs from the old per-row scalar dot, so logits can move in the last
    // float bit; the post-dot pass is unchanged.
    router2_logits_block(weights, activations, n_tokens, n_expert, n_embd, scratch.block);
    for (int64_t token = 0; token < n_tokens; ++token) {
        const float * row_logits = scratch.block.data() + (size_t) token * (size_t) n_expert;
        router2_score_from_logits(row_logits, bias, n_expert, logits, scores, order);
        std::partial_sort(order.begin(), order.begin() + n_sort, order.end(),
                          [&scores](int32_t a, int32_t b) {
                              if (scores[(size_t) a] != scores[(size_t) b]) {
                                  return scores[(size_t) a] > scores[(size_t) b];
                              }
                              return a < b;
                          });
        const double max_logit = *std::max_element(logits.begin(), logits.end());
        double       denom     = 0.0;
        for (const double l : logits) {
            denom += std::exp(l - max_logit);
        }
        if (!(denom > 0.0)) {
            denom = 1.0;
        }
        const size_t base = (size_t) token * (size_t) top_n;
        for (int32_t i = 0; i < top_n; ++i) {
            if (i < n_sort) {
                const int32_t e = order[(size_t) i];
                ids_out[base + (size_t) i]   = (uint16_t) e;
                score_out[base + (size_t) i] = (float) scores[(size_t) e];
                prob_out[base + (size_t) i]  = (float) (std::exp(logits[(size_t) e] - max_logit) / denom);
            } else {
                ids_out[base + (size_t) i]   = 0xFFFF;
                score_out[base + (size_t) i] = -std::numeric_limits<float>::infinity();
                prob_out[base + (size_t) i]  = 0.0f;
            }
        }
    }
}

bool parse_pscore_file(const std::string & path, pscore_model & out, std::string * err) {
    static const char * const names[PSF_COUNT] = { "min_d", "rank", "margin", "prob", "n_dist", "layer", "gap", "row", "age" };
    const auto fail = [&](const std::string & m) {
        if (err != nullptr) {
            *err = m;
        }
        return false;
    };
    std::ifstream in(path);
    if (!in) {
        return fail("cannot open " + path);
    }
    pscore_model m;
    std::string  line;
    size_t       lineno = 0;
    while (std::getline(in, line)) {
        ++lineno;
        const size_t a = line.find_first_not_of(" \t\r");
        if (a == std::string::npos || line[a] == '#') {
            continue;
        }
        std::istringstream ss(line);
        std::string        tok;
        ss >> tok;
        const std::string where = path + ":" + std::to_string(lineno) + ": ";
        if (tok == "bias") {
            if (!(ss >> m.bias)) {
                return fail(where + "bad bias");
            }
            continue;
        }
        int factor = -1;
        for (int i = 0; i < PSF_COUNT; ++i) {
            if (tok == names[i]) {
                factor = i;
            }
        }
        pscore_model::bucket b{};
        b.factor = factor;
        if (factor < 0) {
            return fail(where + "unknown factor '" + tok + "'");
        }
        if (!(ss >> b.lo >> b.hi >> b.w) || !(b.lo < b.hi)) {
            return fail(where + "expected '<factor> <lo> <hi> <weight>' with lo < hi");
        }
        m.buckets.push_back(b);
    }
    if (m.buckets.empty()) {
        return fail(path + ": no buckets");
    }
    out = std::move(m);
    return true;
}

double pscore_eval(const pscore_model & model, const pscore_features & f) {
    double z = model.bias;
    for (const pscore_model::bucket & b : model.buckets) {
        const float x = f.v[b.factor];
        if (b.lo <= x && x < b.hi) {
            z += b.w;
        }
    }
    return 1.0 / (1.0 + std::exp(-z));
}

uint64_t ngram_hint_table::key(int32_t token, int32_t layer) {
    return ((uint64_t) (uint32_t) token << 32) | (uint32_t) layer;
}

ngram_hint_table::ngram_hint_table(const std::string & path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("cannot open n-gram hint table: " + path);
    }

    char magic[sizeof(NGRAM_MAGIC)];
    read_exact(input, magic, sizeof(magic));
    if (!std::equal(std::begin(magic), std::end(magic), std::begin(NGRAM_MAGIC))) {
        throw std::runtime_error("bad n-gram hint table magic");
    }
    const uint32_t version   = read_u32(input);
    const uint32_t n_layers  = read_u32(input);
    const uint32_t n_experts = read_u32(input);
    const uint32_t row_width = read_u32(input);
    const uint64_t n_rows    = read_u64(input);
    if (version != NGRAM_VERSION || n_layers == 0 || n_layers > UINT16_MAX || n_experts == 0 ||
        n_experts > UINT16_MAX || row_width == 0 || row_width > PREFETCH_HINT_MAX_EXPERTS || n_rows > SIZE_MAX) {
        throw std::runtime_error("unsupported n-gram hint table header");
    }
    n_layers_  = (int32_t) n_layers;
    n_experts_ = (int32_t) n_experts;
    row_width_ = (int32_t) row_width;

    const auto read_row = [this, &input]() {
        row result;
        result.total             = read_u32(input);
        const uint16_t n_entries = read_u16(input);
        const uint16_t reserved  = read_u16(input);
        if (result.total == 0 || n_entries == 0 || n_entries > (uint16_t) row_width_ || reserved != 0) {
            throw std::runtime_error("invalid n-gram hint row header");
        }
        result.entries.reserve(n_entries);
        uint64_t stored_total = 0;
        for (uint16_t i = 0; i < n_entries; ++i) {
            entry value;
            value.expert = read_u16(input);
            value.count  = read_u32(input);
            if (value.expert >= (uint16_t) n_experts_ || value.count == 0) {
                throw std::runtime_error("invalid n-gram hint row entry");
            }
            for (const entry & previous : result.entries) {
                if (previous.expert == value.expert) {
                    throw std::runtime_error("duplicate expert in n-gram hint row");
                }
            }
            stored_total += value.count;
            result.entries.push_back(value);
        }
        if (stored_total > result.total) {
            throw std::runtime_error("n-gram hint row counts exceed total");
        }
        return result;
    };

    popularity_.reserve(n_layers_);
    for (int32_t layer = 0; layer < n_layers_; ++layer) {
        popularity_.push_back(read_row());
    }

    rows_.reserve((size_t) n_rows);
    for (uint64_t i = 0; i < n_rows; ++i) {
        const uint32_t token_u32 = read_u32(input);
        const uint16_t layer     = read_u16(input);
        const uint16_t reserved  = read_u16(input);
        if (token_u32 > INT32_MAX || layer >= (uint16_t) n_layers_ || reserved != 0) {
            throw std::runtime_error("invalid n-gram hint key");
        }
        const uint64_t row_key = key((int32_t) token_u32, (int32_t) layer);
        if (!rows_.emplace(row_key, read_row()).second) {
            throw std::runtime_error("duplicate n-gram hint key");
        }
    }

    char trailing = 0;
    if (input.read(&trailing, 1)) {
        throw std::runtime_error("trailing data in n-gram hint table");
    }
    if (!input.eof()) {
        throw std::runtime_error("failed reading n-gram hint table");
    }
}

std::vector<int32_t> ngram_hint_table::top_experts(const int32_t * tokens,
                                                   size_t          n_tokens,
                                                   int32_t         layer,
                                                   int32_t         top_m) const {
    if (tokens == nullptr || n_tokens == 0 || layer < 0 || layer >= n_layers_ || top_m <= 0) {
        return {};
    }
    std::vector<double> scores((size_t) n_experts_, 0.0);
    const row &         pop = popularity_[(size_t) layer];
    for (const entry & value : pop.entries) {
        scores[value.expert] += 1.0e-3 * (double) value.count / (double) pop.total;
    }
    for (size_t i = 0; i < n_tokens; ++i) {
        const auto found = rows_.find(key(tokens[i], layer));
        if (found == rows_.end()) {
            continue;
        }
        const row & token_row = found->second;
        for (const entry & value : token_row.entries) {
            scores[value.expert] += (double) value.count / (double) token_row.total;
        }
    }
    return rank_top(scores, top_m);
}

}  // namespace pipe_expert_dispatcher
