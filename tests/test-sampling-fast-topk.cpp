// exactness + speed check for the top-k fast path in common_sampler_sample (common/sampling.cpp)
//
// old path: fill the full vocab candidate array, run the chain (top-k partial sort inside)
// new path: common_sampler_topk_select on raw logits, run the same chain (top-k is a no-op)
//
// both paths use fresh chains with the same seed and draw the same number of rng values,
// so the chosen token and the full post-chain candidate array must match on every draw

#include "llama.h"
#include "sampling.h"

#ifdef NDEBUG
#undef NDEBUG
#endif

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static llama_sampler * make_chain(int32_t k, uint32_t seed, int n_vocab = 0, const std::vector<llama_logit_bias> * mask = nullptr) {
    llama_sampler * ch = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (mask && !mask->empty()) {
        llama_sampler_chain_add(ch, llama_sampler_init_logit_bias(n_vocab, (int32_t) mask->size(), mask->data()));
    }
    llama_sampler_chain_add(ch, llama_sampler_init_top_k(k));
    llama_sampler_chain_add(ch, llama_sampler_init_temp(0.6f));
    llama_sampler_chain_add(ch, llama_sampler_init_top_p(0.95f, 0));
    llama_sampler_chain_add(ch, llama_sampler_init_dist(seed));
    return ch;
}

static bool same_array(const llama_token_data_array & a, const llama_token_data_array & b) {
    if (a.size != b.size || a.selected != b.selected || a.sorted != b.sorted) {
        return false;
    }
    for (size_t i = 0; i < a.size; ++i) {
        if (a.data[i].id != b.data[i].id || a.data[i].logit != b.data[i].logit || a.data[i].p != b.data[i].p) {
            return false;
        }
    }
    return true;
}

struct stats {
    long long draws    = 0;
    long long mismatch = 0;
    double t_old_us    = 0; // fill + chain
    double t_new_us    = 0; // select + chain
    double t_sel_us    = 0; // select only
    double t_fill_us   = 0; // old fill only
};

// one draw: run both paths on the same logits and compare. returns false on mismatch
static bool run_draw(llama_sampler * ch_old, llama_sampler * ch_new, const float * logits, int n, int k,
                     std::vector<llama_token_data> & cur_old, std::vector<llama_token_data> & cur_new,
                     stats & st, const std::vector<llama_token> * masks = nullptr) {
    using clk = std::chrono::steady_clock;

    auto t0 = clk::now();
    cur_old.resize(n);
    for (int i = 0; i < n; ++i) {
        cur_old[i] = llama_token_data{ i, logits[i], 0.0f };
    }
    auto t1 = clk::now();
    llama_token_data_array cp_old = { cur_old.data(), cur_old.size(), -1, false };
    llama_sampler_apply(ch_old, &cp_old);
    auto t2 = clk::now();

    auto t3 = clk::now();
    const bool ok_sel = masks ? common_sampler_topk_select(logits, n, k, cur_new, masks->data(), (int) masks->size())
                              : common_sampler_topk_select(logits, n, k, cur_new);
    auto t4 = clk::now();
    if (!ok_sel) {
        std::fprintf(stderr, "select rejected n=%d k=%d\n", n, k);
        return false;
    }
    llama_token_data_array cp_new = { cur_new.data(), cur_new.size(), -1, true };
    llama_sampler_apply(ch_new, &cp_new);
    auto t5 = clk::now();

    st.draws++;
    st.t_fill_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
    st.t_old_us  += std::chrono::duration<double, std::micro>(t2 - t0).count();
    st.t_sel_us  += std::chrono::duration<double, std::micro>(t4 - t3).count();
    st.t_new_us  += std::chrono::duration<double, std::micro>(t5 - t3).count();

    const bool same = cp_old.selected >= 0 && cp_new.selected >= 0 &&
                      cp_old.data[cp_old.selected].id == cp_new.data[cp_new.selected].id &&
                      same_array(cp_old, cp_new);
    if (!same) {
        st.mismatch++;
        if (st.mismatch <= 5) {
            std::fprintf(stderr, "MISMATCH n=%d k=%d draw=%lld old_id=%d new_id=%d size %zu vs %zu\n", n, k, st.draws,
                         cp_old.data[cp_old.selected].id, cp_new.data[cp_new.selected].id, cp_old.size, cp_new.size);
        }
    }
    return same;
}

// logits with many exact ties: values on a coarse grid, plus some all-equal rows
static void fill_logits(std::mt19937 & rng, std::vector<float> & logits, int n, int mode) {
    logits.resize(n);
    switch (mode) {
        case 0: // coarse grid, heavy ties at the top
            for (int i = 0; i < n; ++i) logits[i] = 0.5f * (float) (rng() % 16);
            break;
        case 1: // very coarse, a few levels only
            for (int i = 0; i < n; ++i) logits[i] = (float) (rng() % 3);
            break;
        case 2: // continuous
            {
                std::uniform_real_distribution<float> u(-20.0f, 20.0f);
                for (int i = 0; i < n; ++i) logits[i] = u(rng);
            }
            break;
        default: // all equal
            for (int i = 0; i < n; ++i) logits[i] = 1.25f;
            break;
    }
}

int main(int argc, char ** argv) {
    int draws_big = 2000; // per seed, full vocab
    if (argc > 1) {
        draws_big = std::atoi(argv[1]);
    }

    const uint32_t seeds[] = { 1, 42, 1234, 0x9e3779b9u, 7 };
    const int ks_small[]   = { 1, 2, 5, 20, 40, 64, 128 };

    int failures = 0;

    // 1) small vocab sweeps: many k values, many seeds, all tie modes
    {
        stats st;
        for (uint32_t seed : seeds) {
            for (int k : ks_small) {
                for (int n : { 200, 1000, 5000 }) {
                    if (k >= n) {
                        continue;
                    }
                    std::mt19937 data_rng(seed * 2654435761u + (uint32_t) k * 97u + (uint32_t) n);
                    llama_sampler * ch_old = make_chain(k, seed);
                    llama_sampler * ch_new = make_chain(k, seed);
                    std::vector<llama_token_data> cur_old, cur_new;
                    std::vector<float> logits;
                    for (int t = 0; t < 400; ++t) {
                        fill_logits(data_rng, logits, n, t % 4);
                        if (!run_draw(ch_old, ch_new, logits.data(), n, k, cur_old, cur_new, st)) {
                            failures++;
                        }
                    }
                    llama_sampler_free(ch_old);
                    llama_sampler_free(ch_new);
                }
            }
        }
        std::printf("small vocab: draws=%lld mismatches=%lld\n", st.draws, st.mismatch);
    }

    // 2) full Qwen-sized vocab, server-like chain (top_k=20), tie-heavy and continuous logits
    {
        const int n = 248320;
        const int k = 20;
        stats st;
        for (uint32_t seed : seeds) {
            std::mt19937 data_rng(seed ^ 0xabcdefu);
            llama_sampler * ch_old = make_chain(k, seed);
            llama_sampler * ch_new = make_chain(k, seed);
            std::vector<llama_token_data> cur_old, cur_new;
            std::vector<float> logits;
            for (int t = 0; t < draws_big; ++t) {
                fill_logits(data_rng, logits, n, t % 4);
                if (!run_draw(ch_old, ch_new, logits.data(), n, k, cur_old, cur_new, st)) {
                    failures++;
                }
            }
            llama_sampler_free(ch_old);
            llama_sampler_free(ch_new);
        }
        std::printf("full vocab n=%d k=%d: draws=%lld mismatches=%lld\n", n, k, st.draws, st.mismatch);
        std::printf("  old path (fill + chain): %8.1f us/draw\n", st.t_old_us / st.draws);
        std::printf("  old fill only:           %8.1f us/draw\n", st.t_fill_us / st.draws);
        std::printf("  new path (select + chain): %6.1f us/draw\n", st.t_new_us / st.draws);
        std::printf("  new select only:         %8.1f us/draw\n", st.t_sel_us / st.draws);
        std::printf("  speedup (old/new):       %8.2fx\n", st.t_old_us / st.t_new_us);
    }


    // 3) Inkling-2-Mini vocab, server default top_k=40, with -inf masks (ignore_eos's EOG ban, suppress tokens), the
    //    masked ids placed among the top logits and at the start of the vocab (the heap's initial fill).
    //    Canonical ties only: with LLAMA_GPU_TOPK<=0 the selection declines masked rows (the chain serves them)
    const char * e_topk = std::getenv("LLAMA_GPU_TOPK");
    if (e_topk != nullptr && std::atoi(e_topk) <= 0) {
        std::vector<float> logits(1000, 0.0f);
        std::vector<llama_token_data> out;
        const llama_token m = 3;
        if (common_sampler_topk_select(logits.data(), 1000, 40, out, &m, 1)) {
            std::printf("legacy ties: masked selection should decline\n");
            failures++;
        } else {
            std::printf("legacy ties: masked selection declines (chain path)\n");
        }
    } else {
        const int n = 200058;
        const int k = 40;
        stats st;
        for (uint32_t seed : seeds) {
            std::mt19937 data_rng(seed ^ 0x51ed27u);
            std::vector<llama_token> masks = { 0, 1, 3, 199999, 200057 };
            std::vector<llama_logit_bias> mb;
            for (llama_token m : masks) {
                mb.push_back({ m, -INFINITY });
            }
            llama_sampler * ch_old = make_chain(k, seed, n, &mb);
            llama_sampler * ch_new = make_chain(k, seed, n, &mb);
            std::vector<llama_token_data> cur_old, cur_new;
            std::vector<float> logits;
            for (int t = 0; t < draws_big / 4; ++t) {
                fill_logits(data_rng, logits, n, t % 4);
                logits[1] = logits[3] = logits[199999] = 1e9f;   // masked tokens would win if not masked
                if (!run_draw(ch_old, ch_new, logits.data(), n, k, cur_old, cur_new, st, &masks)) {
                    failures++;
                }
            }
            llama_sampler_free(ch_old);
            llama_sampler_free(ch_new);
        }
        std::printf("inkling vocab n=%d k=%d masked: draws=%lld mismatches=%lld\n", n, k, st.draws, st.mismatch);
        std::printf("  old path (fill + chain): %8.1f us/draw   new path: %6.1f us/draw   speedup %5.2fx\n",
                    st.t_old_us / st.draws, st.t_new_us / st.draws, st.t_old_us / st.t_new_us);
    }

    if (failures != 0) {
        std::printf("FAILED: %d mismatching draws\n", failures);
        return 1;
    }
    std::printf("OK\n");
    return 0;
}
