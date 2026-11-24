#pragma once

// MAD-LAB: training-free adaptive draft-length controller for DSpark (DSPARK_ADAPT=1, default off).
//
// Each step picks ONE draft length k for the whole batch (uniform across the drafting slots, each capped at its own
// draft n_e) that maximises the expected accepted tokens per second:
//
//   rate(k) = E(k) / (C(T(k)) + D)
//   E(k)    = n_gen + sum_e S_e(min(k, n_e))       S_e(m) = sum_{j<m} surv_e[j]
//   T(k)    = n_gen + sum_e min(k, n_e)            verified tokens of the step
//
// - C(T): target verify step wall time per verified length T. EMA table over the real decode-sized steps (the
//   first step at each T is skipped: graph capture / instantiation). Unobserved T use the prior a0 + b0*T scaled by
//   the observed/prior ratio.
// - D: drafter wall time of one batched draft call, EMA. Charged whenever a slot drafts.
// - surv_e[j] = P(draft position j accepted | j-1 accepted) for slot e: EMA per position, seeded optimistic
//   (DSPARK_ADAPT_SURV0, default 0.8). Reset to the seed when a new generation starts on the slot (reset_seq).
// - the widest draft is kept unless the best narrower k predicts more than DSPARK_ADAPT_MARGIN gain over it.
// - exploration: every DSPARK_ADAPT_PROBE steps k is forced to last k + 1 (also out of a parked k=0 state, where a
//   slot drafts on its probe step), so a cut batch gets the evidence it needs to recover.
//
// Why uniform k: per-slot k makes the verify width ragged every step (a new verified length T each step, the
// engine's graph replay keys on T, and the per-T cost table cannot learn), and the existing server path already
// keeps one width per step for the same reason (WP_SPEC_DYNW_COMMON).
//
// Truncating a draft is always lossless: the target sampler decides every committed token.
//
// Env:
//   DSPARK_ADAPT=1             enable
//   DSPARK_ADAPT_LOG=1         one line per plan on stderr: K max, chosen k, predicted rate, cost, drafter ms, per-slot
//                              k/n and survival estimates
//   DSPARK_ADAPT_PROFILE=1     NO-OP (warns). Dummy target steps are not side-effect free on the fast engine
//   DSPARK_ADAPT_A=12          prior intercept of C(T) = a + b*T, ms (used for unobserved T)
//   DSPARK_ADAPT_B=1.6         prior slope, ms per verified token
//   DSPARK_ADAPT_DRAFT_MS=7.5  seed drafter wall time per drafting step, ms (refined online)
//   DSPARK_ADAPT_SURV0=0.8     optimistic seed of the per-position conditional survival
//   DSPARK_ADAPT_SURV_ALPHA=0.15  EMA rate of the survival estimates after warm-up (warm-up uses 1/(n+2))
//   DSPARK_ADAPT_MARGIN=0.05   relative gain a narrower k must predict over the widest draft to be chosen
//   DSPARK_ADAPT_PROBE=8       exploration period in steps

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// softmax max-probability of one logits row (exact up to terms below exp(-16) of the max); -1 if no row
inline float common_spec_adapt_top1_prob(const float * lg, int32_t n, float inv_t = 1.0f) {
    if (lg == nullptr || n <= 0) {
        return -1.0f;
    }
    float mx = lg[0];
    for (int32_t i = 1; i < n; ++i) {
        mx = lg[i] > mx ? lg[i] : mx;
    }
    const float cut = mx - 16.0f / inv_t;
    double s = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        if (lg[i] > cut) {
            s += std::exp((double) (lg[i] - mx) * inv_t);
        }
    }
    return (float) (1.0 / s);
}

struct common_spec_adapt {
    static constexpr int NP   = 16;   // survival positions tracked per slot (deeper positions share the last one)
    static constexpr int TMAX = 128;  // verified-length cost table size

    bool on      = false;
    bool log     = false;
    bool profile = false;

    int    probe_every = 8;
    double surv0       = 0.8;
    double surv_alpha  = 0.15;
    double a0          = 12.0;   // prior of C(T) = a0 + b0 * T (ms)
    double b0          = 1.6;
    double margin      = 0.05;

    double dcost_ms  = 7.5;      // drafter wall time per drafting step, ms
    bool   dcost_has = false;

    // C(T): measured EMA per verified length; unobserved T use (a0 + b0 T) * ratio
    double  tobs[TMAX + 1];
    int     nobs[TMAX + 1];
    double  ratio     = 1.0;
    bool    ratio_has = false;
    int64_t n_obs_total = 0;

    int  k_last      = -1;     // uniform draft length of the last plan (-1 = none yet)
    bool probe_pending = false;
    int  since_probe = 0;
    int64_t n_plan   = 0;
    double  last_rate = 0.0;

    struct seq_st {
        double c[NP];           // P(position j accepted | j-1 accepted)
        int    n[NP];           // observations per position (warm-up)
        int    skipped = 0;     // steps asked while the batch is parked at k=0
        int    n_cand  = 0;     // drafted length before selection
        int64_t step   = 0;

        void init(double s0) {
            for (int j = 0; j < NP; ++j) { c[j] = s0; n[j] = 0; }
            skipped = 0; n_cand = 0; step = 0;
        }
    };
    std::vector<seq_st> seqs;

    struct entry { int seq; int n; };

    common_spec_adapt() {
        std::memset(nobs, 0, sizeof(nobs));
        for (int t = 0; t <= TMAX; ++t) { tobs[t] = 0.0; }
        on      = env_flag("DSPARK_ADAPT");
        log     = env_flag("DSPARK_ADAPT_LOG");
        profile = env_flag("DSPARK_ADAPT_PROFILE");
        probe_every = std::max(1, (int) env_num("DSPARK_ADAPT_PROBE", 8));
        surv0       = std::min(0.99, std::max(0.01, env_num("DSPARK_ADAPT_SURV0", 0.8)));
        surv_alpha  = std::min(1.0, std::max(0.01, env_num("DSPARK_ADAPT_SURV_ALPHA", 0.15)));
        margin      = std::max(0.0, env_num("DSPARK_ADAPT_MARGIN", 0.05));
        a0          = env_num("DSPARK_ADAPT_A", 12.0);
        b0          = env_num("DSPARK_ADAPT_B", 1.6);
        dcost_ms    = env_num("DSPARK_ADAPT_DRAFT_MS", 7.5);
    }

    static bool env_flag(const char * n) {
        const char * e = std::getenv(n);
        return e != nullptr && e[0] == '1';
    }
    static double env_num(const char * n, double d) {
        const char * e = std::getenv(n);
        return (e != nullptr && e[0] != 0) ? std::atof(e) : d;
    }

    seq_st & st(int seq) {
        if (seq < 0) { seq = 0; }
        if ((size_t) seq >= seqs.size()) {
            const size_t old = seqs.size();
            seqs.resize((size_t) seq + 1);
            for (size_t i = old; i < seqs.size(); ++i) { seqs[i].init(surv0); }
        }
        return seqs[(size_t) seq];
    }

    // ---- per-sequence hooks (signatures used by common/speculative.cpp and the examples) -----------------

    // new generation on this sequence: survival back to the optimistic seed; the cost tables stay global
    void reset_seq(int seq) { st(seq).init(surv0); }

    // the drafter's top-1 probabilities are not used by the survival model; kept as no-ops for the callers
    void clear_p(int /*seq*/) {}
    void push_p (int /*seq*/, float /*p*/) {}

    // pre-draft gate: while the batch is parked at k=0 the drafter is skipped, except on a probe every probe_every
    // asks (a probe makes the next plan draft one token over the parked k)
    bool allow_draft(int seq) {
        if (k_last != 0) {
            return true;
        }
        seq_st & s = st(seq);
        if (++s.skipped < probe_every) {
            return false;
        }
        s.skipped = 0;
        probe_pending = true;
        return true;
    }

    // ---- survival ------------------------------------------------------------------------------------------

    // a verify round: positions 0..min(n_acc, n_draft-1) were "at risk"; position j succeeded iff j < n_acc
    void observe_verify(int seq, int n_draft, int n_acc) {
        seq_st & s = st(seq);
        const int last = std::min(n_acc, n_draft - 1);
        for (int j = 0; j <= last; ++j) {
            const int    pi    = std::min(j, NP - 1);
            const double y     = j < n_acc ? 1.0 : 0.0;
            const double alpha = std::max(surv_alpha, 1.0 / (s.n[pi] + 2));
            s.c[pi] = std::min(0.995, std::max(0.01, s.c[pi] + alpha * (y - s.c[pi])));
            s.n[pi]++;
        }
        if (log) {
            std::fprintf(stderr, "DSPARK_ADAPT verify seq=%d step=%lld k=%d accepted=%d\n", seq,
                    (long long) s.step, n_draft, n_acc);
        }
    }

    // ---- cost model ----------------------------------------------------------------------------------------

    double tcost(int T) const {
        T = std::min(std::max(T, 1), TMAX);
        if (nobs[T] > 0) {
            return tobs[T];
        }
        return std::max(0.0, (a0 + b0 * (double) T) * ratio);
    }

    // one real target step of T verified tokens (verify + injection wall time)
    void observe_step(int T, double ms) {
        if (T < 1 || T > TMAX || !(ms > 0.0)) { return; }
        if (n_obs_total++ == 0) { return; }   // warm-up
        const int c = nobs[T]++;
        if (c == 0) { return; }               // first step at this T: graph capture / instantiation, not steady state
        if (c == 1) {
            tobs[T] = ms;
        } else {
            ms = std::min(ms, 2.0 * tobs[T]);  // guard against stalls
            tobs[T] += std::max(0.1, 1.0 / (c + 1)) * (ms - tobs[T]);
        }
        const double prior = a0 + b0 * (double) T;
        if (prior > 1e-9) {
            const double r = std::min(3.0, std::max(0.3, tobs[T] / prior));
            ratio     = ratio_has ? 0.9 * ratio + 0.1 * r : r;
            ratio_has = true;
        }
    }

    // one batched drafter call; charged as a fixed per-step term whenever a slot drafts
    void observe_draft(double ms, int n_slots) {
        if (n_slots <= 0 || !(ms > 0.0)) { return; }
        dcost_ms  = dcost_has ? dcost_ms + 0.1 * (ms - dcost_ms) : 0.5 * dcost_ms + 0.5 * ms;
        dcost_has = true;
    }

    // ---- planning ------------------------------------------------------------------------------------------
    //
    // entries: sequences holding a fresh draft of n tokens (the drafter already ran, so its cost is a constant of
    // this step). n_gen: all sequences in the step (each contributes one non-speculative token).
    // n_dr: slots the drafter ran for this step. out_k[i] = tokens to keep for entries[i] (0..n), one k for all.
    void plan(const std::vector<entry> & entries, int n_gen, int n_dr, std::vector<int> & out_k) {
        const size_t ne = entries.size();
        out_k.assign(ne, 0);

        std::vector<std::vector<double>> cum(ne);   // cum[e][m] = survival sum of the first m positions
        int Kmax = 0;
        for (size_t e = 0; e < ne; ++e) {
            seq_st & s = st(entries[e].seq);
            const int n = entries[e].n;
            s.n_cand = n;
            s.step++;
            cum[e].assign((size_t) n + 1, 0.0);
            double sv = 1.0;
            for (int j = 0; j < n; ++j) {
                sv *= s.c[std::min(j, NP - 1)];
                cum[e][(size_t) j + 1] = cum[e][(size_t) j] + sv;
            }
            Kmax = std::max(Kmax, n);
        }

        if (++since_probe >= probe_every) {
            since_probe = 0;
            probe_pending = true;
        }
        const bool probe = probe_pending;
        probe_pending = false;

        const double D = n_dr > 0 ? dcost_ms : 0.0;

        auto eval = [&](int k, double & E, int & T) {
            E = n_gen;
            T = n_gen;
            for (size_t e = 0; e < ne; ++e) {
                const int m = std::min(k, entries[e].n);
                E += cum[e][(size_t) m];
                T += m;
            }
            return E / (tcost(T) + D);
        };

        int    k_best = 0;
        double r_best = -1.0;
        double r_max  = 0.0;
        for (int k = 0; k <= Kmax; ++k) {
            double E; int T;
            const double r = eval(k, E, T);
            if (k == Kmax) { r_max = r; }
            if (r > r_best) { r_best = r; k_best = k; }
        }

        // keep the widest draft unless a narrower one predicts a clear gain
        int k_sel = r_best > r_max * (1.0 + margin) ? k_best : Kmax;

        // exploration: step one over the last chosen k
        if (probe && k_last >= 0) {
            k_sel = std::max(k_sel, std::min(Kmax, k_last + 1));
        }

        double E_sel; int T_sel;
        const double rate = eval(k_sel, E_sel, T_sel);
        last_rate = rate;
        k_last    = k_sel;
        n_plan++;

        for (size_t e = 0; e < ne; ++e) {
            out_k[e] = std::min(k_sel, entries[e].n);
            seq_st & s = st(entries[e].seq);
            s.skipped = 0;
        }

        if (log) {
            std::fprintf(stderr, "DSPARK_ADAPT plan=%lld n_gen=%d n_dr=%d Kmax=%d k=%d probe=%d T=%d cost_ms=%.2f draft_ms=%.2f ratio=%.3f pred_tok_per_ms=%.4f r_max=%.4f k_best=%d slots=[",
                    (long long) n_plan, n_gen, n_dr, Kmax, k_sel, probe ? 1 : 0, T_sel, tcost(T_sel) + D, dcost_ms, ratio,
                    rate, r_max, k_best);
            for (size_t e = 0; e < ne; ++e) {
                std::fprintf(stderr, "%s%d:%d/%d", e ? "," : "", entries[e].seq, out_k[e], entries[e].n);
            }
            std::fprintf(stderr, "] surv=[");
            for (size_t e = 0; e < ne; ++e) {
                const seq_st & s = st(entries[e].seq);
                std::fprintf(stderr, "%s%d:", e ? "," : "", entries[e].seq);
                for (int j = 0; j < entries[e].n; ++j) {
                    std::fprintf(stderr, "%s%.3f", j ? "/" : "", s.c[std::min(j, NP - 1)]);
                }
            }
            std::fprintf(stderr, "]\n");
        }
    }
};

inline common_spec_adapt & common_spec_adapt_get() {
    static common_spec_adapt a;
    return a;
}
