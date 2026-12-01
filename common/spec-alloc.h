#pragma once

// MAD-LAB: confidence-driven verify width for DFlash2 (DFLASH2_ALLOC=1, default off).
//
// The DFlash2 fast drafter returns, per draft row, the greedy draft id and its top probability c_i. Each round this
// controller picks the draft length k* that maximises expected tokens per second:
//
//   S_0 = 1,  S_k = prod_{i<k} p(c_i)           chance that the first k drafts are all accepted
//   E_k = sum_{j=0..k} S_j                       expected committed tokens with k drafts (bonus / correction incl.)
//   k*  = argmax_k E_k / (D + C(1 + k))          D: drafter wall time per round, C(r): verify wall time, r rows per stream
//
// - p(c): calibrated per-draft accept chance. 16 confidence bins, each a pair (accepts, trials) with a prior of two
//   pseudo-trials at the bin centre. After a verify round, draft row i (0-based) is a trial, and an accept when
//   i < accepted; rows past the first rejection are not observed, nor are rows the allocator truncated.
//   The initial counts are a fit to 2058 logged rounds (DFLASH2_ALLOC_FIT=0 restores the empty prior). Each bin is
//   scaled down so trials <= 200, which keeps online updates able to move it.
// - C(r) and D are regime-based tables measured on this rig (ms, verify engine time, r = rows per stream 1..8):
//     SHORT   1 stream, context <= 4096         C = 12.0 .. 18.89, D = 2.57
//     DEEP    1 stream, context ~151000         C = 15.3 .. 24.66, D = 3.68
//     MULTI4  4 streams at ~32k (whole round)   C = 20.0 .. 60.82, D = 3.78 (measured at n=4 only)
//   Single stream: C and D interpolate linearly between SHORT and DEEP by context position npast.
//   Multi stream (n >= 2 drafting slots): C_n(r) = MULTI4[r] * (0.25 + 0.75 * n / 4) and D_n = 2.57 + 0.40 * (n - 1) (measured 3.78 at n = 4).
//   This multi-stream extension is approximate: only n = 4 at ~32k was measured.
// - No online refinement of the cost tables (the EMA was removed: it starved k = 3 on prompt-tail batches).
// - Greedy drafting only: the caller hands over confidences only for greedy fast-path drafts. Truncating a draft is
//   lossless: the target sampler decides every committed token.
//
// Env:
//   DFLASH2_ALLOC=1                 enable
//   DFLASH2_ALLOC_LOG=1             every 64 rounds: regime, histogram of chosen k, mean predicted E_k*, cost table, calibration
//   DFLASH2_ALLOC_FIT=0             start the calibration from an empty prior instead of the fitted counts
//   DFLASH2_ALLOC_COST=t1,...,t8    replaces the SHORT C(r) table (ms, r = 1..8); DEEP and MULTI4 are unchanged
//   DFLASH2_ALLOC_DRAFT_MS=3.1      replaces the single-stream D (both regimes), ms
//   DFLASH2_ALLOC_DRAFT_MS_SEQ=0.40 extra drafter wall time per drafting slot beyond the first, ms
//
// choose_common: when 2+ slots draft in one round, one k is shared by all of them (equal verify rows per sequence).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct common_spec_alloc {
    static constexpr int NB    = 16;   // confidence bins
    static constexpr int TSEED = 8;    // measured tables cover r = 1..8
    static constexpr int FIT_TRL_CAP = 200;   // fitted bins are scaled so trials <= this (online updates still move them)

    // measured cost tables, index = rows per stream r (index 0 unused); ms
    static constexpr double SHORT_C[TSEED + 1] = { 0.0, 12.0, 12.85, 13.79, 14.74, 16.05, 17.38, 18.26, 18.89 };
    static constexpr double DEEP_C [TSEED + 1] = { 0.0, 15.3, 16.28, 17.28, 18.34, 19.80, 22.59, 23.43, 24.66 };
    static constexpr double MULTI_C[TSEED + 1] = { 0.0, 20.0, 24.33, 29.73, 31.96, 33.84, 49.0, 55.0, 60.82 };
    static constexpr double SHORT_D = 2.57;   // drafter ms per round, short context / multi-stream base
    static constexpr double DEEP_D  = 3.68;   // drafter ms per round, deep context
    static constexpr double MULTI_D = 3.78;   // measured at n = 4 (documentation; the multi formula is used)
    static constexpr double CTX_SHORT = 4096.0;
    static constexpr double CTX_DEEP  = 151000.0;

    // measured per-bin counts (accepts / trials) from 2058 logged rounds
    static constexpr double FIT_ACC[NB] = { 0, 1, 0, 6, 15, 33, 43, 50, 103, 78, 95, 109, 134, 136, 244, 3960 };
    static constexpr double FIT_TRL[NB] = { 0, 1, 21, 35, 61, 105, 137, 142, 230, 194, 198, 221, 275, 276, 414, 4483 };

    bool on  = false;
    bool log = false;
    bool fit = true;

    double draft_ms_seq = 0.40;       // extra drafter ms per drafting slot beyond the first (multi stream)
    double draft_ovr    = -1.0;       // DFLASH2_ALLOC_DRAFT_MS (>0): fixed single-stream D

    // SHORT C(r) for r = 1..TSEED; DFLASH2_ALLOC_COST replaces it. r > TSEED extrapolates with the table slope.
    double cost_short[TSEED + 1];

    // calibration (shared by all slots)
    double acc[NB];
    double trl[NB];

    // stats for logging
    int64_t n_round  = 0;
    int64_t n_obs    = 0;
    int64_t hist[TSEED + 1];
    int64_t hist_common[TSEED + 1];   // chosen common k (choose_common)
    double  sum_E    = 0.0;
    double  last_w   = 0.0;           // context weight of the last choice (0 = SHORT, 1 = DEEP)
    int     last_n   = 1;             // drafting slots of the last choice
    double  last_d   = SHORT_D;       // drafter ms of the last choice

    common_spec_alloc() {
        for (int t = 0; t <= TSEED; ++t) { cost_short[t] = SHORT_C[t]; hist[t] = 0; hist_common[t] = 0; }
        for (int b = 0; b < NB; ++b) { acc[b] = 0.0; trl[b] = 0.0; }

        on  = env_flag("DFLASH2_ALLOC");
        log = env_flag("DFLASH2_ALLOC_LOG");
        {
            const char * e = std::getenv("DFLASH2_ALLOC_FIT");
            fit = !(e != nullptr && e[0] == '0');
        }
        if (fit) {
            for (int b = 0; b < NB; ++b) {
                double a = FIT_ACC[b];
                double t = FIT_TRL[b];
                if (t > FIT_TRL_CAP) {
                    const double f = FIT_TRL_CAP / t;
                    a *= f;
                    t  = FIT_TRL_CAP;
                }
                acc[b] = a;
                trl[b] = t;
            }
        }
        draft_ms_seq = env_num("DFLASH2_ALLOC_DRAFT_MS_SEQ", 0.40);
        draft_ovr    = env_num("DFLASH2_ALLOC_DRAFT_MS", -1.0);

        const char * e = std::getenv("DFLASH2_ALLOC_COST");
        if (e != nullptr && e[0] != 0) {
            // t1,...,t8 in ms; malformed entries keep the measured SHORT value
            const char * p = e;
            for (int t = 1; t <= TSEED && *p; ++t) {
                char * end = nullptr;
                const double v = std::strtod(p, &end);
                if (end != p && v > 0.0) { cost_short[t] = v; }
                p = end;
                while (*p == ',' || *p == ' ') { ++p; }
            }
        }
    }

    static bool env_flag(const char * n) {
        const char * e = std::getenv(n);
        return e != nullptr && e[0] == '1';
    }
    static double env_num(const char * n, double d) {
        const char * e = std::getenv(n);
        return (e != nullptr && e[0] != 0) ? std::atof(e) : d;
    }

    static int bin_of(float c) {
        if (!(c > 0.0f)) { return 0; }
        return std::min(NB - 1, (int) std::floor(std::min(1.0f, c) * NB));
    }

    // calibrated accept chance of a draft whose confidence falls in bin b
    double p_bin(int b) const {
        const double c_mid = (b + 0.5) / NB;
        return (acc[b] + 2.0 * c_mid) / (trl[b] + 2.0);
    }

    // table lookup at r rows per stream; r > TSEED extrapolates with the slope of the last two entries (never negative)
    static double table_at(const double * t, int r) {
        r = std::max(r, 1);
        if (r <= TSEED) { return t[r]; }
        const double slope = std::max(0.0, t[TSEED] - t[TSEED - 1]);
        return t[TSEED] + slope * (r - TSEED);
    }

    // context weight: 0 = SHORT, 1 = DEEP
    static double ctx_weight(int npast) {
        const double w = ((double) npast - CTX_SHORT) / (CTX_DEEP - CTX_SHORT);
        return std::min(1.0, std::max(0.0, w));
    }

    // single stream: C(r) and D at context position npast
    double tcost_single(int r, double w) const {
        return (1.0 - w) * table_at(cost_short, r) + w * table_at(DEEP_C, r);
    }
    double dcost_single(double w) const {
        if (draft_ovr > 0.0) { return draft_ovr; }
        return (1.0 - w) * SHORT_D + w * DEEP_D;
    }

    // n >= 2 drafting slots: whole-round C for r rows per stream (approximate, measured at n = 4 only)
    static double tcost_multi(int r, int n) {
        return table_at(MULTI_C, r) * (0.25 + 0.75 * (double) n / 4.0);
    }
    double dcost_multi(int n) const {
        const double base = draft_ovr > 0.0 ? draft_ovr : SHORT_D;
        return base + draft_ms_seq * (double) (n - 1);
    }

    // C(r) as the last choice saw it (for the log)
    double tcost_last(int r) const {
        return last_n >= 2 ? tcost_multi(r, last_n) : tcost_single(r, last_w);
    }

    // MAD-LAB: the online cost EMA was removed (regime-based tables replace it). Kept as a no-op for the call site.
    void observe_step(int, double) { }

    const char * regime_name() const {
        if (last_n >= 2) { return "multi4"; }
        if (last_w <= 0.0) { return "short"; }
        if (last_w >= 1.0) { return "deep"; }
        return "mix";
    }

    // choose the draft length for one slot from its per-row confidences conf[0..n). npast: slot context position.
    // Returns k in [0, n].
    int choose(const float * conf, int n, int npast, double * rate_out = nullptr) {
        n_round++;
        const double w = ctx_weight(npast);
        const double d = dcost_single(w);
        last_w = w;
        last_n = 1;
        last_d = d;

        double S = 1.0;   // S_k
        double E = 1.0;   // E_k
        int    k_best = 0;
        double E_best = 1.0;
        double r_best = E / (d + tcost_single(1, w));
        for (int k = 1; k <= n; ++k) {
            S *= p_bin(bin_of(conf[k - 1]));
            E += S;
            const double r = E / (d + tcost_single(1 + k, w));
            if (r > r_best) {
                r_best = r;
                k_best = k;
                E_best = E;
            }
        }
        hist[std::min(k_best, TSEED)]++;
        sum_E += E_best;
        if (log && n_round % 64 == 0) {
            print_log();
        }
        if (rate_out) *rate_out = r_best;
        return k_best;
    }

    // DFLASH2_LOOKUP: a lookup draft of n tokens whose row i is accepted (given rows < i were) with chance p[i]; same cost
    // model as choose (the drafter ran anyway). Returns k in [0, n] and its expected tokens per ms in rate_out.
    int choose_lookup(const double * p, int n, int npast, double * rate_out) const {
        const double w = ctx_weight(npast);
        const double d = dcost_single(w);
        double S = 1.0, E = 1.0;
        int k_best = 0;
        double r_best = E / (d + tcost_single(1, w));
        for (int k = 1; k <= n; ++k) {
            S *= p[k - 1];
            E += S;
            const double r = E / (d + tcost_single(1 + k, w));
            if (r > r_best) { r_best = r; k_best = k; }
        }
        if (rate_out) *rate_out = r_best;
        return k_best;
    }

    // one common k for all drafting slots of a round. confs: per-row confidences of the slots that qualify for the
    // allocator (their E_s(k) is summed); n_max: draft length of every drafting slot (its size is the slot count).
    // npast_max: largest context position among the drafting slots (used only when there is a single slot).
    // Returns k in [0, min n_max].
    int choose_common(const std::vector<const std::vector<float> *> & confs, const std::vector<int> & n_max, int npast_max) {
        if (n_max.empty()) { return 0; }
        const int n = (int) n_max.size();
        int kmax = *std::min_element(n_max.begin(), n_max.end());
        for (const auto * c : confs) { kmax = std::min(kmax, (int) c->size()); }
        kmax = std::max(kmax, 0);
        n_round++;

        std::vector<double> E_tot(kmax + 1, 0.0);   // E_tot[k] = sum_s E_s(k)
        E_tot[0] = (double) confs.size();
        for (const auto * c : confs) {
            double S = 1.0;
            double E = 1.0;
            for (int k = 1; k <= kmax; ++k) {
                S *= p_bin(bin_of((*c)[k - 1]));
                E += S;
                E_tot[k] += E;
            }
        }

        const double w = ctx_weight(npast_max);
        last_w = w;
        last_n = n;
        double d_ms;
        if (n >= 2) {
            d_ms = dcost_multi(n);
        } else {
            d_ms = dcost_single(w);
        }
        last_d = d_ms;

        int    k_best = 0;
        double r_best = -1.0;
        for (int k = 0; k <= kmax; ++k) {
            const double c_ms = n >= 2 ? tcost_multi(1 + k, n) : tcost_single(1 + k, w);
            const double r = E_tot[k] / (d_ms + c_ms);
            if (r > r_best) {   // strict: ties keep the smaller k
                r_best = r;
                k_best = k;
            }
        }
        hist_common[std::min(k_best, TSEED)]++;
        if (log && n_round % 64 == 0) {
            print_log();
        }
        return k_best;
    }

    // one verify round for a slot: rows 0..n_draft-1 were drafted with conf[0..n_draft); n_acc drafts were accepted
    void observe(const float * conf, int n_draft, int n_acc) {
        const int last = std::min(n_acc, n_draft - 1);
        for (int i = 0; i <= last; ++i) {
            const int b = bin_of(conf[i]);
            trl[b] += 1.0;
            if (i < n_acc) { acc[b] += 1.0; }
            n_obs++;
        }
    }

    void print_log() const {
        std::fprintf(stderr, "DFLASH2_ALLOC rounds=%lld observed_rows=%lld mean_E=%.3f regime=%s w=%.3f streams=%d fit=%d k_hist=[",
                (long long) n_round, (long long) n_obs, n_round > 0 ? sum_E / (double) n_round : 0.0,
                regime_name(), last_w, last_n, fit ? 1 : 0);
        for (int k = 0; k <= TSEED; ++k) {
            std::fprintf(stderr, "%s%lld", k ? "," : "", (long long) hist[k]);
        }
        std::fprintf(stderr, "]\nDFLASH2_ALLOC common_hist=[");
        for (int k = 0; k <= TSEED; ++k) {
            std::fprintf(stderr, "%s%lld", k ? "," : "", (long long) hist_common[k]);
        }
        std::fprintf(stderr, "]\nDFLASH2_ALLOC calib:");
        for (int b = 0; b < NB; ++b) {
            std::fprintf(stderr, " [%.3f:%g/%g p=%.3f]", (b + 0.5) / NB, acc[b], trl[b], p_bin(b));
        }
        std::fprintf(stderr, "\nDFLASH2_ALLOC cost_ms r=1..8:");
        for (int r = 1; r <= TSEED; ++r) {
            std::fprintf(stderr, " %.2f", tcost_last(r));
        }
        std::fprintf(stderr, " draft_ms=%.2f\n", last_d);
    }
};

inline common_spec_alloc & common_spec_alloc_get() {
    static common_spec_alloc a;
    return a;
}
