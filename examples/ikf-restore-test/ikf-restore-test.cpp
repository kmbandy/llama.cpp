#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// Sequence state restore exactness (RDNA4_INKLING_FAST checkpoints).
// Every probe decodes the same batch C = t[K, K+M) at positions K.. with all M outputs, after a context of t[0, K)
// built in the same chunks, so the logits must be bit-identical:
//   ctrl   : seq 1, t[0,K) then C
//   base   : seq 0, t[0,K), save full + partial blobs, then C
//   full   : seq 0 after junk J (positions K..), full restore, then C
//   part   : seq 0 after junk J, partial restore, then C
//   rewind : seq 0 after junk J, llama_memory_seq_rm(0, K, -1), then C
// Then G greedy single-token steps follow each probe (compares the token ids).

struct opts_t { int K = 8192, M = 16, J = 300, G = 32, chunk = 0, side = 0, every = 8, mixed = 0, pchunk = 2048, gap = 0; };

static bool split_args(int argc, char ** argv, opts_t & o, std::vector<char *> & rest) {
    rest.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        int * dst = a == "--K" ? &o.K : a == "--M" ? &o.M : a == "--J" ? &o.J : a == "--G" ? &o.G : a == "--chunk" ? &o.chunk : a == "--side" ? &o.side : a == "--every" ? &o.every : a == "--mixed" ? &o.mixed : a == "--pchunk" ? &o.pchunk : a == "--gap" ? &o.gap : nullptr;
        if (!dst) { rest.push_back(argv[i]); continue; }
        if (i + 1 >= argc) return false;
        *dst = std::atoi(argv[++i]);
    }
    return true;
}

static llama_context * g_ctx; static int g_nb; static int g_nv;

static bool run(const std::vector<llama_token> & t, int p0, int seq, bool all_out, int chunk) {
    for (int i = 0; i < (int) t.size(); i += chunk) {
        const int n = std::min(chunk, (int) t.size() - i);
        common_batch b(g_ctx);
        for (int j = 0; j < n; ++j) b.add(t[i + j], p0 + i + j, seq, all_out || (i + j + 1 == (int) t.size()));
        if (llama_process(g_ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) { LOG_ERR("decode failed seq %d pos %d\n", seq, p0 + i); return false; }
    }
    return true;
}

struct probe_t { std::vector<float> lg; std::vector<llama_token> gen; };

static bool probe(const std::vector<llama_token> & C, int K, int seq, int G, probe_t & r) {
    if (!run(C, K, seq, true, (int) C.size())) return false;
    r.lg.assign((size_t) C.size() * g_nv, 0.f);
    for (int j = 0; j < (int) C.size(); ++j) std::memcpy(&r.lg[(size_t) j * g_nv], llama_get_logits_ith(g_ctx, j), g_nv * sizeof(float));
    const float * l = llama_get_logits_ith(g_ctx, (int) C.size() - 1);
    llama_token tok = (llama_token) (std::max_element(l, l + g_nv) - l);
    r.gen.clear();
    int pos = K + (int) C.size();
    for (int g = 0; g < G; ++g) {
        r.gen.push_back(tok);
        common_batch b(g_ctx); b.add(tok, pos++, seq, true);
        if (llama_process(g_ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) return false;
        l = llama_get_logits_ith(g_ctx, 0);
        tok = (llama_token) (std::max_element(l, l + g_nv) - l);
    }
    return true;
}

static void cmp(const char * name, const probe_t & a, const probe_t & b) {
    double mx = 0; size_t nd = 0; int am = 0, M = (int) (a.lg.size() / g_nv);
    for (size_t i = 0; i < a.lg.size(); ++i) { const double d = std::fabs((double) a.lg[i] - b.lg[i]); if (d > 0) ++nd; mx = std::max(mx, d); }
    for (int j = 0; j < M; ++j) {
        const float * x = &a.lg[(size_t) j * g_nv], * y = &b.lg[(size_t) j * g_nv];
        am += (std::max_element(x, x + g_nv) - x) == (std::max_element(y, y + g_nv) - y);
    }
    int gs = 0; while (gs < (int) a.gen.size() && a.gen[gs] == b.gen[gs]) ++gs;
    std::printf("RESULT %-14s max_abs_diff=%.6g n_diff=%zu argmax_same=%d/%d greedy_same_prefix=%d/%zu %s\n", name, mx, nd, am, M, gs,
                a.gen.size(), (nd == 0 && gs == (int) a.gen.size()) ? "EXACT" : "DIFFERS");
    std::fflush(stdout);
}


// --side 1: checkpoint SAVE side effects. Two sequences, prompts t[0,K) and t[K,2K), prefill interleaved chunk by chunk
// (the last 4 tokens of each prompt as their own batch, as the server does), then G joint decode steps [seq0, seq1] greedy.
// Run A saves nothing; run B saves a PARTIAL_ONLY blob of the chunk's sequence before every prefill batch (server
// create_checkpoint) and of both sequences every `every` decode steps. A and B must match bit for bit.
static int side_test(llama_context * ctx, const std::vector<llama_token> & t, const opts_t & o, int chunk) {
    struct out_t { std::vector<llama_token> ids[2]; std::vector<float> lg; };
    auto pass = [&](bool save, out_t & r) -> bool {
        llama_memory_clear(llama_get_memory(ctx), true);
        std::vector<llama_token> P[2] = { std::vector<llama_token>(t.begin(), t.begin() + o.K), std::vector<llama_token>(t.begin() + o.K, t.begin() + 2 * o.K) };
        std::vector<std::pair<int,int>> bounds[2];
        for (int s = 0; s < 2; ++s) {
            const int body = o.K - 4;
            for (int i = 0; i < body; i += chunk) bounds[s].push_back({ i, std::min(chunk, body - i) });
            bounds[s].push_back({ body, 4 });
        }
        std::vector<uint8_t> blob;
        auto ck = [&](int s) -> bool {
            if (!save) return true;
            blob.resize(llama_state_seq_get_size_ext(ctx, s, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
            return llama_state_seq_get_data_ext(ctx, blob.data(), blob.size(), s, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == blob.size();
        };
        llama_token last[2];
        for (size_t c = 0; c < std::max(bounds[0].size(), bounds[1].size()); ++c) {
            for (int s = 0; s < 2; ++s) {
                if (c >= bounds[s].size()) continue;
                if (c > 0 && !ck(s)) { LOG_ERR("save failed\n"); return false; }
                const auto [i0, n] = bounds[s][c];
                const bool fin = c + 1 == bounds[s].size();
                common_batch b(ctx);
                for (int j = 0; j < n; ++j) b.add(P[s][i0 + j], i0 + j, s, fin && j + 1 == n);
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) { LOG_ERR("prefill failed\n"); return false; }
                if (fin) { const float * l = llama_get_logits_ith(ctx, n - 1); last[s] = (llama_token) (std::max_element(l, l + g_nv) - l); }
            }
        }
        for (int g = 0; g < o.G; ++g) {
            if (g % o.every == 0 && (!ck(0) || !ck(1))) { LOG_ERR("save failed\n"); return false; }
            common_batch b(ctx);
            for (int s = 0; s < 2; ++s) { r.ids[s].push_back(last[s]); b.add(last[s], o.K + g, s, true); }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) { LOG_ERR("decode failed\n"); return false; }
            for (int s = 0; s < 2; ++s) {
                const float * l = llama_get_logits_ith(ctx, s);
                if (g < 8) r.lg.insert(r.lg.end(), l, l + g_nv);
                last[s] = (llama_token) (std::max_element(l, l + g_nv) - l);
            }
        }
        return true;
    };
    out_t a, b, a2;
    if (!pass(false, a) || !pass(true, b) || !pass(false, a2)) return 1;
    auto rep = [&](const char * name, const out_t & x, const out_t & y) {
        double mx = 0; size_t nd = 0;
        for (size_t i = 0; i < x.lg.size(); ++i) { const double d = std::fabs((double) x.lg[i] - y.lg[i]); nd += d > 0; mx = std::max(mx, d); }
        int same[2];
        for (int s = 0; s < 2; ++s) { same[s] = 0; while (same[s] < (int) x.ids[s].size() && x.ids[s][same[s]] == y.ids[s][same[s]]) ++same[s]; }
        std::printf("RESULT %-16s logits(first 8 steps) max_abs_diff=%.6g n_diff=%zu greedy_same seq0=%d/%d seq1=%d/%d %s\n", name, mx, nd,
                    same[0], o.G, same[1], o.G, (nd == 0 && same[0] == o.G && same[1] == o.G) ? "EXACT" : "DIFFERS");
        std::fflush(stdout);
    };
    rep("nosave_repeat", a, a2);
    rep("save_vs_nosave", b, a);
    std::printf("TEST DONE\n");
    return 0;
}

// --mixed 1: one ubatch holding seq 0's PREFILL chunk and seq 1's DECODE token (the server's mixed batches).
// Run A: seq 1 prefilled with t[K,2K) then G greedy decode steps alone; afterwards seq 0 prefilled with t[0,K) alone in
// pchunk-token batches and its last logits read. Run B: the same, but each of seq 1's decode steps shares a batch with
// seq 0's next pchunk-token prefill chunk (while it lasts). seq 1 tokens/logits and seq 0's final logits must match.
static int mixed_test(llama_context * ctx, const std::vector<llama_token> & t, const opts_t & o) {
    struct out_t { std::vector<llama_token> ids; std::vector<float> lg1, lg0; };
    std::vector<llama_token> P0(t.begin(), t.begin() + o.K), P1(t.begin() + o.K, t.begin() + 2 * o.K);
    auto pass = [&](int mix, out_t & r) -> bool {
        llama_memory_clear(llama_get_memory(ctx), true);
        for (int i = 0; i < o.K; i += g_nb) {
            const int n = std::min(g_nb, o.K - i); common_batch b(ctx);
            for (int j = 0; j < n; ++j) b.add(P1[i + j], i + j, 1, i + j + 1 == o.K);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) return false;
        }
        const float * l = llama_get_logits_ith(ctx, -1);
        llama_token last = (llama_token) (std::max_element(l, l + g_nv) - l);
        int p0 = 0;   // seq 0 prefill progress
        for (int g = 0; g < o.G; ++g) {
            common_batch b(ctx);
            int n0 = 0;
            if (mix == 2 && p0 < o.K) {   // seq 0's chunk in its own call, just before seq 1's step
                const int m = std::min(o.pchunk, o.K - p0); common_batch b0(ctx);
                for (int j = 0; j < m; ++j) b0.add(P0[p0 + j], p0 + j, 0, p0 + j + 1 == o.K);
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b0.get()) != 0) return false;
                if (p0 + m == o.K) { const float * l0 = llama_get_logits_ith(ctx, m - 1); r.lg0.assign(l0, l0 + g_nv); }
                p0 += m;
            }
            if (mix == 1 && p0 < o.K) {
                n0 = std::min(o.pchunk, o.K - p0);
                for (int j = 0; j < n0; ++j) b.add(P0[p0 + j], p0 + j, 0, p0 + j + 1 == o.K);
            }
            r.ids.push_back(last);
            b.add(last, o.K + g, 1, true);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) { LOG_ERR("mixed decode failed\n"); return false; }
            if (n0 > 0 && p0 + n0 == o.K) { const float * l0 = llama_get_logits_ith(ctx, n0 - 1); r.lg0.assign(l0, l0 + g_nv); }
            p0 += n0;
            l = llama_get_logits_ith(ctx, n0);
            if (g < 8) r.lg1.insert(r.lg1.end(), l, l + g_nv);
            last = (llama_token) (std::max_element(l, l + g_nv) - l);
        }
        while (p0 < o.K) {   // the rest of seq 0 alone (run A: all of it)
            const int n0 = std::min(o.pchunk, o.K - p0); common_batch b(ctx);
            for (int j = 0; j < n0; ++j) b.add(P0[p0 + j], p0 + j, 0, p0 + j + 1 == o.K);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) return false;
            p0 += n0;
            if (p0 == o.K) { const float * l0 = llama_get_logits_ith(ctx, n0 - 1); r.lg0.assign(l0, l0 + g_nv); }
        }
        return true;
    };
    out_t a, b, b2, c;
    if (!pass(0, a) || !pass(1, b) || !pass(1, b2) || !pass(2, c)) return 1;
    {
        int sc = 0; while (sc < o.G && a.ids[sc] == c.ids[sc]) ++sc;
        int sb = 0; while (sb < o.G && b.ids[sb] == c.ids[sb]) ++sb;
        auto dd = [](const std::vector<float> & x, const std::vector<float> & y) { double m = 0; for (size_t i = 0; i < x.size(); ++i) m = std::max(m, std::fabs((double) x[i] - y[i])); return m; };
        std::printf("RESULT interleaved_vs_alone pchunk=%d seq1 max_abs_diff=%.6g greedy_same=%d/%d | seq0 max_abs_diff=%.6g %s\n", o.pchunk,
                    dd(a.lg1, c.lg1), sc, o.G, dd(a.lg0, c.lg0), (dd(a.lg1, c.lg1) == 0 && dd(a.lg0, c.lg0) == 0 && sc == o.G) ? "EXACT" : "DIFFERS");
        std::printf("RESULT mixed_vs_interleaved pchunk=%d seq1 max_abs_diff=%.6g greedy_same=%d/%d | seq0 max_abs_diff=%.6g %s\n", o.pchunk,
                    dd(b.lg1, c.lg1), sb, o.G, dd(b.lg0, c.lg0), (dd(b.lg1, c.lg1) == 0 && dd(b.lg0, c.lg0) == 0 && sb == o.G) ? "EXACT" : "DIFFERS");
    }
    auto d = [](const std::vector<float> & x, const std::vector<float> & y) { double m = 0; for (size_t i = 0; i < x.size(); ++i) m = std::max(m, std::fabs((double) x[i] - y[i])); return m; };
    int same = 0; while (same < o.G && a.ids[same] == b.ids[same]) ++same;
    const double d1 = d(a.lg1, b.lg1), d0 = d(a.lg0, b.lg0);
    std::printf("RESULT mixed pchunk=%d seq1_decode max_abs_diff=%.6g greedy_same=%d/%d | seq0_prefill_last max_abs_diff=%.6g %s\n",
                o.pchunk, d1, same, o.G, d0, (d1 == 0 && d0 == 0 && same == o.G) ? "EXACT" : "DIFFERS");
    {
        int s2 = 0; while (s2 < o.G && b.ids[s2] == b2.ids[s2]) ++s2;
        const double e1 = d(b.lg1, b2.lg1), e0 = d(b.lg0, b2.lg0);
        std::printf("RESULT mixed_repeat pchunk=%d seq1_decode max_abs_diff=%.6g greedy_same=%d/%d | seq0_prefill_last max_abs_diff=%.6g %s\n",
                    o.pchunk, e1, s2, o.G, e0, (e1 == 0 && e0 == 0 && s2 == o.G) ? "DETERMINISTIC" : "NONDETERMINISTIC");
    }
    std::printf("TEST DONE\n");
    return 0;
}

// --gap 1: two 4096-row prefill chunks of seq 0 separated by N single-token decode steps of seq 1 (the exchange ring is
// untouched by decode steps), N in {10, 88..96}; each N run twice, seq 0's final logits compared (must be identical).
static int gap_test(llama_context * ctx, const std::vector<llama_token> & t) {
    const int C = 4096;
    std::vector<llama_token> P0(t.begin(), t.begin() + 2 * C), P1(t.begin() + 2 * C, t.begin() + 2 * C + 512);
    auto pass = [&](int N, std::vector<float> & out) -> bool {
        llama_memory_clear(llama_get_memory(ctx), true);
        { common_batch b(ctx); for (int j = 0; j < 512; ++j) b.add(P1[j], j, 1, j == 511);
          if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) return false; }
        const float * l = llama_get_logits_ith(ctx, -1);
        llama_token last = (llama_token) (std::max_element(l, l + g_nv) - l);
        { common_batch b(ctx); for (int j = 0; j < C; ++j) b.add(P0[j], j, 0, false);
          if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) return false; }
        for (int g = 0; g < N; ++g) {
            common_batch b(ctx); b.add(last, 512 + g, 1, true);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) return false;
            l = llama_get_logits_ith(ctx, 0); last = (llama_token) (std::max_element(l, l + g_nv) - l);
        }
        { common_batch b(ctx); for (int j = 0; j < C; ++j) b.add(P0[C + j], C + j, 0, j + 1 == C);
          if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) return false; }
        l = llama_get_logits_ith(ctx, -1); out.assign(l, l + g_nv);
        return true;
    };
    for (int N : { 10, 88, 89, 90, 91, 92, 93, 94, 95, 96 }) {
        std::vector<float> a, b;
        if (!pass(N, a) || !pass(N, b)) return 1;
        double m = 0; for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs((double) a[i] - b[i]));
        std::printf("RESULT gap N=%d seq0_second_chunk max_abs_diff=%.6g %s\n", N, m, m == 0 ? "DETERMINISTIC" : "NONDETERMINISTIC");
        std::fflush(stdout);
    }
    std::printf("TEST DONE\n");
    return 0;
}

int main(int argc, char ** argv) {
    common_init();
    opts_t o; std::vector<char *> rest;
    if (!split_args(argc, argv, o, rest)) return 1;
    common_params params; rest.push_back(nullptr);
    if (!common_params_parse((int) rest.size() - 1, rest.data(), params, LLAMA_EXAMPLE_COMMON)) return 1;
    params.n_outputs_max = std::max(o.M, 4); params.n_outputs_max_per_seq = o.M; params.kv_unified = true; params.warmup = false;
    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_context * ctx = init->context(); llama_model * model = init->model();
    if (!ctx || !model) { LOG_ERR("load failed\n"); return 1; }
    g_ctx = ctx; g_nb = (int) llama_n_batch(ctx); const llama_vocab * vocab = llama_model_get_vocab(model); g_nv = llama_vocab_n_tokens(vocab);
    const int chunk = o.chunk > 0 ? o.chunk : g_nb;
    std::vector<llama_token> t = common_tokenize(ctx, params.prompt, true, true);
    if ((int) t.size() < o.K + o.M + o.J + 1) { LOG_ERR("text has %zu tokens, need %d\n", t.size(), o.K + o.M + o.J + 1); return 1; }
    std::vector<llama_token> pre(t.begin(), t.begin() + o.K), C(t.begin() + o.K, t.begin() + o.K + o.M);
    std::vector<llama_token> J; for (int i = 0; i < o.J; ++i) J.push_back(t[(size_t) (o.K + o.M + 1 + (i * 7919) % (t.size() - o.K - o.M - 1))]);
    std::printf("tokens=%zu K=%d M=%d J=%d G=%d chunk=%d n_seq=%u\n", t.size(), o.K, o.M, o.J, o.G, chunk, llama_n_seq_max(ctx)); std::fflush(stdout);
    if (o.gap) { const int rc = gap_test(ctx, t); llama_backend_free(); return rc; }
    if (o.mixed) { const int rc = mixed_test(ctx, t, o); llama_backend_free(); return rc; }
    if (o.side) { const int rc = side_test(ctx, t, o, chunk); llama_backend_free(); return rc; }
    llama_memory_t mem = llama_get_memory(ctx);

    probe_t ctrl, base, pf, pp, pr, pf2;
    if (!run(pre, 0, 1, false, chunk) || !probe(C, o.K, 1, o.G, ctrl)) return 1;
    if (!run(pre, 0, 0, false, chunk)) return 1;
    std::vector<uint8_t> bf(llama_state_seq_get_size_ext(ctx, 0, 0)), bp(llama_state_seq_get_size_ext(ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
    if (llama_state_seq_get_data_ext(ctx, bf.data(), bf.size(), 0, 0) != bf.size()) { LOG_ERR("full save failed\n"); return 1; }
    if (llama_state_seq_get_data_ext(ctx, bp.data(), bp.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != bp.size()) { LOG_ERR("partial save failed\n"); return 1; }
    std::printf("blob full=%.1f MiB partial=%.1f MiB\n", bf.size() / 1048576.0, bp.size() / 1048576.0); std::fflush(stdout);
    if (!probe(C, o.K, 0, o.G, base)) return 1;
    cmp("base_vs_ctrl", base, ctrl);

    auto diverge = [&]() { return run(J, o.K + o.M + o.G, 0, false, std::min((int) J.size(), chunk)); };
    // full restore
    if (!diverge()) return 1;
    if (llama_state_seq_set_data_ext(ctx, bf.data(), bf.size(), 0, 0) != bf.size()) { LOG_ERR("full restore failed\n"); return 1; }
    std::printf("after full restore: pos_max=%d\n", (int) llama_memory_seq_pos_max(mem, 0));
    if (!probe(C, o.K, 0, o.G, pf)) return 1;
    cmp("full_vs_base", pf, base);
    // partial restore
    if (!diverge()) return 1;
    if (llama_state_seq_set_data_ext(ctx, bp.data(), bp.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != bp.size()) { LOG_ERR("partial restore failed\n"); return 1; }
    std::printf("after partial restore: pos_max=%d\n", (int) llama_memory_seq_pos_max(mem, 0));
    if (!probe(C, o.K, 0, o.G, pp)) return 1;
    cmp("partial_vs_base", pp, base);
    // engine rewind
    if (!diverge()) return 1;
    if (!llama_memory_seq_rm(mem, 0, o.K, -1)) { std::printf("RESULT rewind seq_rm refused\n"); }
    else { if (!probe(C, o.K, 0, o.G, pr)) return 1; cmp("rewind_vs_base", pr, base); }
    // full restore again, onto seq 1 (cross-sequence restore)
    if (llama_state_seq_set_data_ext(ctx, bf.data(), bf.size(), 1, 0) != bf.size()) { LOG_ERR("full restore seq1 failed\n"); return 1; }
    if (!probe(C, o.K, 1, o.G, pf2)) return 1;
    cmp("full_seq1_vs_base", pf2, base);
    std::printf("TEST DONE\n");
    llama_backend_free();
    return 0;
}
