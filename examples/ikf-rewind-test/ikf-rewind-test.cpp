#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

// Teacher-forced rewind test for speculative decoding.
//
// Every step feeds one verify batch [t_i, d_0 .. d_{k-1}] for seq 0 (same shape as speculative-simple),
// where t_i is the true token at position i and d_j are fake drafts for t_{i+1+j}. The longest prefix of
// drafts equal to the true text is accepted, then the rejected tail is rewound with
// llama_memory_seq_rm(ctx, 0, next, -1), the same call speculative-simple makes after its accept step.
// The next verify starts at `next` (first rejected position). The engine (RDNA4_INKLING_FAST) notices the
// position went backwards and rewinds itself on that decode.
//
// Recorded targets are the true tokens at positions P+1 .. P+N. Logits of batch index j predict t_{i+1+j}.

struct ikf_test_opts {
    int32_t     prefill     = 512;
    int32_t     npos        = 512;
    int32_t     draft_k     = 4;
    double      accept_prob = 0.5;
    uint32_t    seed        = 1234;
    bool        plain       = false;
    std::string dump_path;
};

// removes the test-only flags from argv, the rest goes to common_params_parse
static bool ikf_split_args(int argc, char ** argv, ikf_test_opts & o, std::vector<char *> & rest) {
    rest.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool takes_value = a == "--prefill" || a == "--npos" || a == "--draft-k" ||
                                 a == "--accept-prob" || a == "--test-seed" || a == "--dump";
        if (!takes_value && a != "--plain") {
            rest.push_back(argv[i]);
            continue;
        }
        if (a == "--plain") {
            o.plain = true;
            continue;
        }
        if (i + 1 >= argc) {
            LOG_ERR("%s: missing value for %s\n", __func__, a.c_str());
            return false;
        }
        const char * v = argv[++i];
        if      (a == "--prefill")     o.prefill     = std::atoi(v);
        else if (a == "--npos")        o.npos        = std::atoi(v);
        else if (a == "--draft-k")     o.draft_k     = std::atoi(v);
        else if (a == "--accept-prob") o.accept_prob = std::atof(v);
        else if (a == "--test-seed")   o.seed        = (uint32_t) std::strtoul(v, nullptr, 10);
        else if (a == "--dump")        o.dump_path   = v;
    }
    return true;
}

// log-softmax over the full vocab, fp32 logits, double accumulation of the normalizer
static double ikf_nll(const float * logits, int32_t n_vocab, llama_token tok) {
    float mx = logits[0];
    for (int32_t v = 1; v < n_vocab; ++v) {
        mx = std::max(mx, logits[v]);
    }
    double sum = 0.0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        sum += std::exp((double) (logits[v] - mx));
    }
    return -((double) (logits[tok] - mx) - std::log(sum));
}

int main(int argc, char ** argv) {
    common_init();

    ikf_test_opts opts;
    std::vector<char *> rest;
    if (!ikf_split_args(argc, argv, opts, rest)) {
        return 1;
    }

    common_params params;

    rest.push_back(nullptr);
    if (!common_params_parse((int) rest.size() - 1, rest.data(), params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    if (opts.plain) {
        opts.draft_k = 0;
    }

    const int32_t P = opts.prefill;
    const int32_t N = opts.npos;
    const int32_t k = opts.draft_k;

    if (params.prompt.empty()) {
        LOG_ERR("%s: -f <text file> is required\n", __func__);
        return 1;
    }
    if (P < 1 || N < 1 || k < 0 || opts.accept_prob < 0.0 || opts.accept_prob > 1.0) {
        LOG_ERR("%s: invalid --prefill / --npos / --draft-k / --accept-prob\n", __func__);
        return 1;
    }

    // the verify batch holds k+1 outputs, all of them are read back
    params.n_outputs_max         = k + 1;
    params.n_outputs_max_per_seq = k + 1;

    llama_backend_init();
    llama_numa_init(params.numa);

    auto llama_init = common_init_from_params(params);

    llama_model   * model = llama_init->model();
    llama_context * ctx   = llama_init->context();
    if (model == nullptr || ctx == nullptr) {
        LOG_ERR("%s: failed to load model\n", __func__);
        return 1;
    }

    const llama_vocab * vocab   = llama_model_get_vocab(model);
    const int32_t       n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t       n_batch = (int32_t) llama_n_batch(ctx);
    const int32_t       n_ctx   = (int32_t) llama_n_ctx(ctx);

    std::vector<llama_token> toks = common_tokenize(ctx, params.prompt, true, true);

    if ((int64_t) toks.size() < (int64_t) P + N + 1) {
        LOG_ERR("%s: text has %d tokens, need at least %d (prefill + npos + 1)\n", __func__,
                (int) toks.size(), P + N + 1);
        return 1;
    }
    if (n_ctx < P + N + k + 2) {
        LOG_ERR("%s: context %d too small, need at least %d (-c)\n", __func__, n_ctx, P + N + k + 2);
        return 1;
    }
    if (k + 1 > n_batch) {
        LOG_ERR("%s: --draft-k %d needs n_batch >= %d (-b)\n", __func__, k, k + 1);
        return 1;
    }

    FILE * dump_f = nullptr;
    if (!opts.dump_path.empty()) {
        dump_f = std::fopen(opts.dump_path.c_str(), "w");
        if (dump_f == nullptr) {
            LOG_ERR("%s: cannot open dump file %s\n", __func__, opts.dump_path.c_str());
            return 1;
        }
    }

    // prefill t_0 .. t_{P-1}, no outputs needed
    for (int32_t i = 0; i < P; i += n_batch) {
        const int32_t n = std::min(n_batch, P - i);

        common_batch b(ctx);
        for (int32_t j = 0; j < n; ++j) {
            b.add(toks[i + j], i + j, 0, false);
        }

        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
            LOG_ERR("%s: prefill decode failed at pos %d\n", __func__, i);
            return 1;
        }
    }

    // targets are P+1 .. P+N; the loop input positions are P .. P+N-1
    const int32_t end = P + N;

    std::mt19937 rng(opts.seed);
    std::uniform_real_distribution<double> unif(0.0, 1.0);

    std::vector<int64_t> accept_hist(k + 1, 0);
    int64_t n_steps   = 0;
    int64_t n_rewinds = 0;
    int32_t n_rec     = 0;
    double  sum_nll   = 0.0;

    // next verify input position; always equals the context length (n_past) at the top of the loop
    int32_t cur = P;

    common_batch batch(ctx);

    while (cur < end) {
        const int32_t i     = cur;
        const int32_t k_eff = std::min(k, end - i); // drafts for targets up to `end`

        // fake drafts: true token with probability accept_prob, else a wrong token
        std::vector<llama_token> draft(k_eff);
        for (int32_t j = 0; j < k_eff; ++j) {
            const llama_token t = toks[i + 1 + j];
            draft[j] = unif(rng) < opts.accept_prob ? t : (llama_token) ((t + 1) % n_vocab);
        }

        batch.clear();
        batch.add(toks[i], i, 0, true);
        for (int32_t j = 0; j < k_eff; ++j) {
            batch.add(draft[j], i + 1 + j, 0, true);
        }

        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            LOG_ERR("%s: verify decode failed at pos %d\n", __func__, i);
            return 1;
        }
        n_steps++;

        // accept length: longest prefix of drafts equal to the true continuation
        int32_t a = 0;
        while (a < k_eff && draft[a] == toks[i + 1 + a]) {
            a++;
        }

        // logits of batch index j predict t_{i+1+j}, valid for j <= a; targets past `end` are not recorded
        const int32_t j_last = std::min(a, end - i - 1);
        for (int32_t j = 0; j <= j_last; ++j) {
            const int32_t t_pos = i + 1 + j;
            if (t_pos != P + 1 + n_rec) {
                LOG_ERR("%s: internal error, target %d recorded out of order (expected %d)\n", __func__, t_pos, P + 1 + n_rec);
                return 1;
            }

            const float * logits = llama_get_logits_ith(ctx, j);
            if (logits == nullptr) {
                LOG_ERR("%s: no logits for batch index %d\n", __func__, j);
                return 1;
            }

            const double nll = ikf_nll(logits, n_vocab, toks[t_pos]);
            sum_nll += nll;
            n_rec++;

            if (dump_f != nullptr) {
                std::fprintf(dump_f, "%d %d %.9g\n", t_pos, (int) toks[t_pos], nll);
            }
        }

        // rewind the rejected tail exactly as speculative-simple does after accept
        const int32_t next = i + 1 + a;

        accept_hist[a]++;
        if (a < k_eff) {
            n_rewinds++;
        }

        if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, next, -1)) {
            LOG_ERR("%s: llama_memory_seq_rm(0, %d, -1) failed\n", __func__, next);
            return 1;
        }

        cur = next;
    }

    if (dump_f != nullptr) {
        std::fclose(dump_f);
    }

    if (n_rec != N) {
        LOG_ERR("%s: internal error, recorded %d NLLs, expected %d\n", __func__, n_rec, N);
        return 1;
    }

    const double mean_nll = sum_nll / (double) N;
    const double ppl      = std::exp(mean_nll);

    int64_t acc_sum = 0;
    for (int32_t a = 0; a <= k; ++a) {
        acc_sum += accept_hist[a] * a;
    }

    const char * fast_env = std::getenv("IKF_REWIND_FAST");
    const char * chk_env  = std::getenv("IKF_REWIND_CHECK");

    std::printf("ikf-rewind-test mode=%s k=%d accept_prob=%.3f seed=%u prefill=%d npos=%d\n",
                opts.plain ? "plain" : "spec", k, opts.accept_prob, opts.seed, P, N);
    std::printf("env IKF_REWIND_FAST=%s IKF_REWIND_CHECK=%s\n",
                fast_env ? fast_env : "(unset)", chk_env ? chk_env : "(unset)");
    std::printf("steps=%lld rewinds=%lld recorded=%d\n", (long long) n_steps, (long long) n_rewinds, n_rec);
    std::printf("mean_nll=%.9f ppl=%.6f\n", mean_nll, ppl);
    std::printf("mean_accept_len=%.4f\n", n_steps > 0 ? (double) acc_sum / (double) n_steps : 0.0);
    std::printf("accept length histogram:\n");
    for (int32_t a = 0; a <= k; ++a) {
        std::printf("  a=%2d  steps=%8lld  (%6.2f%%)\n", a, (long long) accept_hist[a],
                    n_steps > 0 ? 100.0 * (double) accept_hist[a] / (double) n_steps : 0.0);
    }
    if (!opts.dump_path.empty()) {
        std::printf("per-position NLL written to %s\n", opts.dump_path.c_str());
    }

    llama_backend_free();

    return 0;
}
