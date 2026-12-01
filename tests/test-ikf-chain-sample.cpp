// ikf_chain_sample (ggml/src/ggml-cuda/inkling/ik-chain.cu) vs the llama sampler chain top_k -> top_p -> min_p -> temp -> dist
// (src/llama-sampler.cpp) on synthetic logit rows, V = 200064. Not a ctest (needs the GPU). Build and run by hand:
//   cmake --build <build> --target test-ikf-chain-sample -j
//   HIP_VISIBLE_DEVICES=<idx> <build>/bin/test-ikf-chain-sample
// Per (config, row): N = 100000 draws with distinct keys (BATCH rows per launch, the same logits in every row).
// Checks: every drawn id is in the reference survivor set; Pearson chi-square p > 0.001 (bins with expected < 5 merged);
// |freq - p| < 4 sigma + 1e-4 for every id with p >= 1e-3. temp 0: every draw equals the lowest-id top-1.
// Ties: the reference uses canonical ties (logit desc, id asc) unless LLAMA_GPU_TOPK=0; this test does not change it.
// Exit code 1 on any failure.

#include "llama.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

// mirror of struct ikf_samp_params (ik-chain.cu)
struct ikf_samp_params {
    float   temp;
    float   top_p;
    float   min_p;
    int32_t top_k;
};

// resolved from the ggml-hip library (ik-chain.cu), like rfp_gemv_wmma in test-rfp-gemv-bench
extern "C" bool ikf_chain_sample(const float * logits, int64_t ld, int n_rows, int V, const ikf_samp_params * prm,
                                 const uint64_t * keys, int32_t * out, void * stream);

#define HCHECK(e) do { hipError_t _e = (e); if (_e != hipSuccess) { \
    std::fprintf(stderr, "HIP error '%s' at %s:%d\n", hipGetErrorString(_e), __FILE__, __LINE__); std::exit(1); } } while (0)

static const int V     = 200064;
static const int N     = 100000;
static const int BATCH = 32;          // rows per ikf_chain_sample launch (device limit)
static const int NCALL = N / BATCH;
static_assert(N % BATCH == 0, "N must be a multiple of BATCH");

struct cfg {
    const char * name;
    float temp;
    int   top_k;
    float top_p;
    float min_p;
};

static const cfg CFGS[] = {
    { "A", 0.7f, 40, 0.95f, 0.05f },
    { "B", 1.0f, 40, 1.0f,  0.0f  },
    { "C", 0.3f, 20, 0.9f,  0.1f  },
    { "D", 0.0f, 40, 0.95f, 0.05f },   // greedy
};

struct row_def {
    const char *        name;
    std::vector<float>  l;
};

static std::vector<row_def> make_rows() {
    std::vector<row_def> rows;
    {   // gaussian, sigma 2.5
        std::mt19937 g(1234);
        std::normal_distribution<float> nd(0.0f, 2.5f);
        row_def r{ "gauss", std::vector<float>(V) };
        for (float & x : r.l) {
            x = nd(g);
        }
        rows.push_back(std::move(r));
    }
    {   // 60 distinct top logits (12 down to -2.75); every other token tied at -4, below the top-k cut
        std::mt19937 g(99);
        row_def r{ "ties", std::vector<float>(V, -4.0f) };
        std::vector<int> pos(V);
        std::iota(pos.begin(), pos.end(), 0);
        std::shuffle(pos.begin(), pos.end(), g);
        for (int k = 0; k < 60; ++k) {
            r.l[pos[k]] = 12.0f - 0.25f * (float) k;
        }
        rows.push_back(std::move(r));
    }
    {   // gaussian sigma 1, token 777 far above the rest
        std::mt19937 g(4321);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        row_def r{ "peaked", std::vector<float>(V) };
        for (float & x : r.l) {
            x = nd(g);
        }
        r.l[777] += 12.0f;
        rows.push_back(std::move(r));
    }
    {   // the gaussian row with an exact tie for the top two (ids 5 and 100)
        row_def r = rows[0];
        r.name = "toptie";
        const float mx = *std::max_element(r.l.begin(), r.l.end());
        r.l[5]   = mx + 0.5f;
        r.l[100] = mx + 0.5f;
        rows.push_back(std::move(r));
    }
    return rows;
}

// survivors of the llama chain (finite logits, chain order) and their softmax over the chain logits
struct ref_dist {
    std::vector<int32_t> ids;
    std::vector<double>  p;
};

static ref_dist run_reference(const std::vector<float> & logits, const cfg & c) {
    std::vector<llama_token_data> td(V);
    for (int i = 0; i < V; ++i) {
        td[i].id    = i;
        td[i].logit = logits[i];
        td[i].p     = 0.0f;
    }
    llama_token_data_array cur;
    cur.data     = td.data();
    cur.size     = (size_t) V;
    cur.selected = -1;
    cur.sorted   = false;

    llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain, llama_sampler_init_top_k(c.top_k));
    llama_sampler_chain_add(chain, llama_sampler_init_top_p(c.top_p, 1));
    llama_sampler_chain_add(chain, llama_sampler_init_min_p(c.min_p, 1));
    llama_sampler_chain_add(chain, llama_sampler_init_temp(c.temp));
    llama_sampler_apply(chain, &cur);

    ref_dist r;
    std::vector<double> lg;
    double mx = -HUGE_VAL;
    for (size_t i = 0; i < cur.size; ++i) {
        if (cur.data[i].logit > -INFINITY) {
            r.ids.push_back(cur.data[i].id);
            lg.push_back(cur.data[i].logit);
            mx = std::max(mx, (double) cur.data[i].logit);
        }
    }
    llama_sampler_free(chain);

    double sum = 0.0;
    for (double l : lg) {
        const double e = std::exp(l - mx);
        r.p.push_back(e);
        sum += e;
    }
    for (double & x : r.p) {
        x /= sum;
    }
    return r;
}

static uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

static std::vector<uint64_t> make_keys(uint64_t salt) {
    std::vector<uint64_t> k(N);
    for (int j = 0; j < N; ++j) {
        k[j] = splitmix64((salt << 32) ^ (uint64_t) j);
    }
    return k;
}

// N draws of one row: NCALL launches of BATCH rows, all rows holding the same logits
static bool run_device(const std::vector<float> & logits, const ikf_samp_params & prm, const std::vector<uint64_t> & keys,
                       std::vector<int32_t> & out) {
    std::vector<float> rep((size_t) BATCH * V);
    for (int b = 0; b < BATCH; ++b) {
        std::copy(logits.begin(), logits.end(), rep.begin() + (size_t) b * V);
    }
    const std::vector<ikf_samp_params> prms(BATCH, prm);

    float *           d_l = nullptr;
    ikf_samp_params * d_p = nullptr;
    uint64_t *        d_k = nullptr;
    int32_t *         d_o = nullptr;
    HCHECK(hipMalloc((void **) &d_l, rep.size() * sizeof(float)));
    HCHECK(hipMalloc((void **) &d_p, prms.size() * sizeof(ikf_samp_params)));
    HCHECK(hipMalloc((void **) &d_k, keys.size() * sizeof(uint64_t)));
    HCHECK(hipMalloc((void **) &d_o, (size_t) N * sizeof(int32_t)));
    HCHECK(hipMemcpy(d_l, rep.data(), rep.size() * sizeof(float), hipMemcpyHostToDevice));
    HCHECK(hipMemcpy(d_p, prms.data(), prms.size() * sizeof(ikf_samp_params), hipMemcpyHostToDevice));
    HCHECK(hipMemcpy(d_k, keys.data(), keys.size() * sizeof(uint64_t), hipMemcpyHostToDevice));

    bool ok = true;
    for (int c = 0; c < NCALL && ok; ++c) {
        ok = ikf_chain_sample(d_l, V, BATCH, V, d_p, d_k + (size_t) c * BATCH, d_o + (size_t) c * BATCH, nullptr);
    }
    out.assign(N, -2);
    if (ok) {
        HCHECK(hipMemcpy(out.data(), d_o, (size_t) N * sizeof(int32_t), hipMemcpyDeviceToHost));
    }
    HCHECK(hipFree(d_l));
    HCHECK(hipFree(d_p));
    HCHECK(hipFree(d_k));
    HCHECK(hipFree(d_o));
    return ok;
}

// invalid top_k (device supports 1..128) must give -1
static bool check_invalid_params(const std::vector<float> & logits) {
    float *           d_l = nullptr;
    ikf_samp_params * d_p = nullptr;
    uint64_t *        d_k = nullptr;
    int32_t *         d_o = nullptr;
    HCHECK(hipMalloc((void **) &d_l, (size_t) V * sizeof(float)));
    HCHECK(hipMalloc((void **) &d_p, sizeof(ikf_samp_params)));
    HCHECK(hipMalloc((void **) &d_k, sizeof(uint64_t)));
    HCHECK(hipMalloc((void **) &d_o, sizeof(int32_t)));
    HCHECK(hipMemcpy(d_l, logits.data(), (size_t) V * sizeof(float), hipMemcpyHostToDevice));
    const uint64_t key = 7;
    HCHECK(hipMemcpy(d_k, &key, sizeof(key), hipMemcpyHostToDevice));

    bool pass = true;
    for (int k : { 0, 129 }) {
        const ikf_samp_params p{ 1.0f, 1.0f, 0.0f, k };
        HCHECK(hipMemcpy(d_p, &p, sizeof(p), hipMemcpyHostToDevice));
        const bool ok = ikf_chain_sample(d_l, V, 1, V, d_p, d_k, d_o, nullptr);
        int32_t o = -2;
        HCHECK(hipMemcpy(&o, d_o, sizeof(o), hipMemcpyDeviceToHost));
        const bool good = ok && o == -1;
        std::printf("invalid top_k=%d: launch %s, out %d -> %s\n", k, ok ? "ok" : "refused", o, good ? "PASS" : "FAIL");
        pass = pass && good;
    }
    HCHECK(hipFree(d_l));
    HCHECK(hipFree(d_p));
    HCHECK(hipFree(d_k));
    HCHECK(hipFree(d_o));
    return pass;
}

// regularized upper incomplete gamma Q(a, x) (series below a + 1, continued fraction above)
static double gamma_q(double a, double x) {
    if (x <= 0.0) {
        return 1.0;
    }
    const double lg = std::lgamma(a);
    if (x < a + 1.0) {
        double ap = a, sum = 1.0 / a, del = sum;
        for (int n = 0; n < 10000; ++n) {
            ap  += 1.0;
            del *= x / ap;
            sum += del;
            if (std::fabs(del) < std::fabs(sum) * 1e-15) {
                break;
            }
        }
        return 1.0 - sum * std::exp(-x + a * std::log(x) - lg);
    }
    double b = x + 1.0 - a, c = 1.0 / 1e-300, d = 1.0 / b, h = d;
    for (int i = 1; i < 10000; ++i) {
        const double an = -i * (i - a);
        b += 2.0;
        d = an * d + b;
        if (std::fabs(d) < 1e-300) {
            d = 1e-300;
        }
        c = b + an / c;
        if (std::fabs(c) < 1e-300) {
            c = 1e-300;
        }
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) < 1e-15) {
            break;
        }
    }
    return std::exp(-x + a * std::log(x) - lg) * h;
}

static double chi2_pvalue(double chi2, int df) {
    return gamma_q(0.5 * df, 0.5 * chi2);
}

int main() {
    int fails = 0;
    const std::vector<row_def> rows = make_rows();
    std::printf("# test-ikf-chain-sample: V=%d N=%d batch=%d\n", V, N, BATCH);

    if (!check_invalid_params(rows[0].l)) {
        fails++;
    }

    const size_t ncfg = sizeof(CFGS) / sizeof(CFGS[0]);
    for (size_t ci = 0; ci < ncfg; ++ci) {
        const cfg & c = CFGS[ci];
        const ikf_samp_params prm{ c.temp, c.top_p, c.min_p, c.top_k };
        std::printf("cfg %s: temp=%g top_k=%d top_p=%g min_p=%g\n", c.name, (double) c.temp, c.top_k, (double) c.top_p,
                    (double) c.min_p);

        for (size_t ri = 0; ri < rows.size(); ++ri) {
            const row_def & row = rows[ri];
            const ref_dist ref  = run_reference(row.l, c);
            const std::vector<uint64_t> keys = make_keys(((uint64_t) ci << 8) | (uint64_t) ri);
            std::vector<int32_t> out;
            if (!run_device(row.l, prm, keys, out)) {
                std::printf("  row %-7s: ikf_chain_sample refused the launch -> FAIL\n", row.name);
                fails++;
                continue;
            }

            if (c.temp <= 0.0f) {
                // greedy: lowest id among the maximal logits (the reference's canonical tie order)
                int32_t expect = 0;
                float   best   = -INFINITY;
                for (int i = 0; i < V; ++i) {
                    if (row.l[i] > best) {
                        best   = row.l[i];
                        expect = i;
                    }
                }
                long bad = 0;
                for (int j = 0; j < N; ++j) {
                    bad += out[j] != expect;
                }
                const bool ref_ok = ref.ids.size() == 1 && ref.ids[0] == expect;
                const bool pass   = bad == 0 && ref_ok;
                std::printf("  row %-7s: greedy expect id %d, mismatches %ld/%d, reference survivors %zu -> %s\n", row.name,
                            expect, bad, N, ref.ids.size(), pass ? "PASS" : "FAIL");
                if (!pass) {
                    fails++;
                }
                continue;
            }

            std::vector<char>      in(V, 0);
            std::vector<long long> cnt(V, 0);
            for (int32_t id : ref.ids) {
                in[id] = 1;
            }
            long oob = 0;
            for (int j = 0; j < N; ++j) {
                const int32_t id = out[j];
                if (id < 0 || id >= V || !in[id]) {
                    oob++;
                } else {
                    cnt[id]++;
                }
            }

            // chi-square: bins with expected < 5 are merged into the largest bin
            std::vector<std::pair<double, double>> bins;   // (observed, expected)
            double ro = 0.0, re = 0.0;
            for (size_t k = 0; k < ref.ids.size(); ++k) {
                const double e = N * ref.p[k];
                const double o = (double) cnt[ref.ids[k]];
                if (e >= 5.0) {
                    bins.push_back({ o, e });
                } else {
                    ro += o;
                    re += e;
                }
            }
            if (re > 0.0) {
                if (re >= 5.0 || bins.empty()) {
                    bins.push_back({ ro, re });
                } else {
                    auto it = std::max_element(bins.begin(), bins.end(),
                                               [](const std::pair<double, double> & a, const std::pair<double, double> & b) {
                                                   return a.second < b.second;
                                               });
                    it->first  += ro;
                    it->second += re;
                }
            }
            double chi2 = 0.0;
            for (const auto & b : bins) {
                chi2 += (b.first - b.second) * (b.first - b.second) / b.second;
            }
            const int    df   = (int) bins.size() - 1;
            const double pval = df >= 1 ? chi2_pvalue(chi2, df) : 0.0;

            // per-id band
            int    bound_fail = 0;
            double max_z      = 0.0;
            for (size_t k = 0; k < ref.ids.size(); ++k) {
                const double p = ref.p[k];
                if (p < 1e-3) {
                    continue;
                }
                const double sd = std::sqrt(p * (1.0 - p) / N);
                const double f  = (double) cnt[ref.ids[k]] / N;
                max_z = std::max(max_z, std::fabs(f - p) / sd);
                if (std::fabs(f - p) >= 4.0 * sd + 1e-4) {
                    bound_fail++;
                }
            }

            // a single survivor (df 0): every draw must be it, i.e. oob == 0
            const bool pass = oob == 0 && bound_fail == 0 && (ref.ids.size() == 1 || (df >= 1 && pval > 0.001));
            std::printf("  row %-7s: support %zu, oob %ld, chi2 %.2f df %d p %.4f, max z %.2f, band fails %d -> %s\n",
                        row.name, ref.ids.size(), oob, chi2, df, pval, max_z, bound_fail, pass ? "PASS" : "FAIL");
            if (!pass) {
                fails++;
            }
        }
    }

    std::printf("RESULT: %s (%d failing checks)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
