// test-nvfp4-radiance.cpp -- NVFP4 MUL_MAT_ID on rdna4 radiance-packed weights (ggml-cuda, gfx1201).
//
// Runs on the R9700 only (selected by device description; the 9070 XT is also gfx1201 and is never used).
// Each MUL_MAT_ID case builds a flagged weight (GGML_TENSOR_FLAG_NVFP4_RADIANCE, packed in place by the backend's
// repack with the per-expert scale2) and an unflagged stock NVFP4 copy of the same bytes. The stock output is
// multiplied by scale2[e] on the host, as llama-graph.cpp does with the '.scale' tensor; the radiance output already
// carries scale2 in its G region. Both are compared with an fp64 CPU reference dequantize_row_nvfp4(w) * scale2[e] . x.
// PASS iff radiance rel RMS <= stock rel RMS, radiance rel RMS <= 0.002 and the radiance output is finite.
// If the stock path itself is above 0.002 the row is marked "[stock > bound]" (not a failure by itself).
//
// Reference sampling: at most 96 routed (slot, token) entries, drawn at random with the fixed seed; every output
// column of a sampled entry is checked.
//
// Routing: uniform (n_used distinct experts per token), one_hot (slot 0 is expert 0 for every token), subset (only
// experts 0..15 are routed, so the others have zero rows).
//
// Roundtrip: device repack bytes must equal the host C1 reference (repack_ref); the host unpack_ref inverts the
// blob back to block_nvfp4 (qs exact, scales exact except 0x7F -> 0). The device unpack is not exported through the
// backend registry (contract C4), so it is not exercised here.
//
// Default run: small shapes, seconds. --inkling: Inkling-2-Mini gate_up (N=2304 K=2304, bcast src1) and down
// (N=2304 K=1152, per-slot src1), n_as=128, n_used=8, T sweep, skewed routing. --perf: radiance vs stock timing on the
// same Inkling shapes.
//
// The radiance entry points live in libggml-hip, which ggml_backend_load_all() loads dynamically, so they are looked
// up by name through the backend registry.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-quants.h"
#include "../ggml/src/ggml-cuda/aiter-integration/rdna4_fp8_gemm/nvfp4_radiance_layout.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr double kBound = 0.002;
constexpr int64_t kMaxRefSamples = 96;
constexpr int kDistinct = 32;   // distinct expert weight sets; expert e uses e % kDistinct

using repack_fn       = bool (*)(ggml_backend_t, const void *, void *, int64_t, int64_t, float);
using packed_bytes_fn = size_t (*)(int64_t, int64_t);

struct env_t {
    ggml_backend_dev_t         dev    = nullptr;
    ggml_backend_t             be     = nullptr;
    ggml_backend_buffer_type_t buft   = nullptr;
    repack_fn                  repack = nullptr;
    packed_bytes_fn            packed = nullptr;
    std::mt19937               rng{ 1234 };
};
env_t E;

struct err_acc {
    double e2 = 0, r2 = 0;
    void add(double got, double ref) { const double d = got - ref; e2 += d * d; r2 += ref * ref; }
    double rel() const { return std::sqrt(e2 / (r2 + 1e-300)); }
};

struct row_result {
    std::string desc;
    double rel_rad   = NAN;
    double rel_stock = NAN;
    bool   skip        = false;
    bool   pass        = false;
    bool   stock_above = false;
    std::string why;
};

enum class routing { uniform, one_hot, subset };

const char * routing_name(routing m) {
    switch (m) {
        case routing::uniform: return "uniform";
        case routing::one_hot: return "one_hot";
        case routing::subset:  return "subset";
    }
    return "?";
}

// per-expert global multiplier (the '<name>.scale' value; folded into G by the loader)
float expert_scale2(int64_t e) {
    return 0.0371f * std::exp2((float) (e % 7) - 3.f) * (1.f + 0.1f * (float) (e % 4));
}

// rows of N-wide weights with a per-row scale spread
void fill_weights(std::vector<float> & w, int64_t N, int64_t K) {
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int64_t n = 0; n < N; ++n) {
        const float rs = 0.02f * std::exp2((float) (n % 7) - 3.f);
        for (int64_t k = 0; k < K; ++k) {
            w[(size_t) (n * K + k)] = nd(E.rng) * rs;
        }
    }
}

void quantize_nvfp4(const float * w, int64_t N, int64_t K, std::vector<uint8_t> & q) {
    q.resize((size_t) ggml_row_size(GGML_TYPE_NVFP4, K) * (size_t) N);
    ggml_quantize_chunk(GGML_TYPE_NVFP4, w, q.data(), 0, N, K, nullptr);
}

// dequantized [N, K] values of stock NVFP4 bytes (no scale2; the reference multiplies it in)
void dequantize_nvfp4(const uint8_t * q, int64_t N, int64_t K, std::vector<float> & d) {
    d.resize((size_t) (N * K));
    dequantize_row_nvfp4((const block_nvfp4 *) q, d.data(), N * K);
}

bool init_device() {
    ggml_backend_load_all();
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU &&
            strstr(ggml_backend_dev_description(d), "R9700") != nullptr) {
            E.dev = d;
            break;
        }
    }
    if (!E.dev) {
        fprintf(stderr, "no R9700 GPU device found; refusing to run on any other device\n");
        return false;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(E.dev);
    E.repack = (repack_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_nvfp4_radiance_repack");
    E.packed = (packed_bytes_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_nvfp4_radiance_packed_bytes");
    if (!E.repack || !E.packed) {
        fprintf(stderr, "radiance NVFP4 entry points not exported by the CUDA/HIP backend\n");
        return false;
    }
    E.be   = ggml_backend_dev_init(E.dev, nullptr);
    E.buft = ggml_backend_dev_buffer_type(E.dev);
    if (!E.be || !E.buft) {
        fprintf(stderr, "failed to init R9700 backend\n");
        return false;
    }
    printf("device: %s\n", ggml_backend_dev_description(E.dev));
    return true;
}

// one device tensor of `bytes` bytes (I8 view), allocated from the R9700 backend
struct dev_tensor {
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor *         t   = nullptr;
    bool alloc(size_t bytes) {
        ggml_init_params ip = { 2 * ggml_tensor_overhead(), nullptr, true };
        ctx = ggml_init(ip);
        t   = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) bytes);
        buf = ggml_backend_alloc_ctx_tensors(ctx, E.be);
        return buf != nullptr;
    }
    ~dev_tensor() {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
    }
};

// ---- host C1 reference (duplicated from tests/test-nvfp4-radiance-layout.cpp repack_ref) ----
// x is block_nvfp4[N][K/64]. Returns false on a scale byte with bit 7 set.
bool repack_ref(const block_nvfp4 * x, int N, int K, float scale2, std::vector<uint8_t> & out) {
    const int nb = K / 64;
    out.assign(nvfp4r_packed_bytes(N, K), 0);
    uint8_t * W = out.data();
    uint8_t * S = W + nvfp4r_off_s(N, K);
    uint8_t * G = W + nvfp4r_off_g(N, K);
    for (int n = 0; n < N; n++) {
        for (int b = 0; b < nb; b++) {
            const block_nvfp4 & blk = x[(size_t) n * nb + b];
            for (int s = 0; s < 4; s++) {
                const uint8_t sc = blk.d[s];
                if (sc & 0x80) {
                    return false;
                }
                const int g = 4 * b + s;
                S[nvfp4r_s_index(N, g, n)] = (sc == 0x7F) ? 0 : sc;
                for (int kk = 0; kk < 16; kk++) {
                    const uint8_t byte = blk.qs[s * 8 + (kk % 8)];
                    const uint8_t code = (kk < 8) ? (byte & 0xF) : (byte >> 4);
                    const size_t w = nvfp4r_w_word(K, n, g, kk);
                    uint32_t word;
                    std::memcpy(&word, W + 4 * w, 4);
                    word |= (uint32_t) code << nvfp4r_w_shift(kk);
                    std::memcpy(W + 4 * w, &word, 4);
                }
            }
        }
        const float s2 = scale2;
        std::memcpy(G + 4 * nvfp4r_g_index(n), &s2, 4);
    }
    return true;
}

// host inverse of the C1 layout: blob -> block_nvfp4[N][K/64] (scales come back with 0x7F already mapped to 0)
void unpack_ref(const uint8_t * blob, int N, int K, std::vector<block_nvfp4> & out) {
    const int nb = K / 64;
    out.assign((size_t) N * nb, block_nvfp4{});
    const uint8_t * W = blob;
    const uint8_t * S = W + nvfp4r_off_s(N, K);
    for (int n = 0; n < N; n++) {
        for (int b = 0; b < nb; b++) {
            block_nvfp4 & blk = out[(size_t) n * nb + b];
            for (int s = 0; s < 4; s++) {
                const int g = 4 * b + s;
                blk.d[s] = S[nvfp4r_s_index(N, g, n)];
                for (int kk = 0; kk < 16; kk++) {
                    uint32_t word;
                    std::memcpy(&word, W + 4 * nvfp4r_w_word(K, n, g, kk), 4);
                    const uint8_t code = (uint8_t) ((word >> nvfp4r_w_shift(kk)) & 0xF);
                    uint8_t & byte = blk.qs[s * 8 + (kk % 8)];
                    byte = (kk < 8) ? (uint8_t) ((byte & 0xF0) | code) : (uint8_t) ((byte & 0x0F) | (code << 4));
                }
            }
        }
    }
}

// ---- roundtrip: device repack bytes == host repack_ref, and unpack_ref(device bytes) == input ----
row_result roundtrip_case(int N, int K) {
    row_result r;
    char buf[128];
    snprintf(buf, sizeof buf, "ROUNDTRIP repack->unpack N=%d K=%d", N, K);
    r.desc = buf;
    const size_t pbytes = E.packed(N, K);
    if (!pbytes) { r.skip = true; r.why = "shape not supported"; return r; }
    const size_t qsz = ggml_row_size(GGML_TYPE_NVFP4, K) * (size_t) N;

    std::vector<block_nvfp4> src((size_t) N * (K / 64));
    std::uniform_int_distribution<int> bd(0, 255), sd(0, 127), one(0, 7);
    for (auto & blk : src) {
        for (auto & d : blk.d) d = (uint8_t) (one(E.rng) == 0 ? 0x7F : sd(E.rng));   // bit 7 clear, 0x7F included
        for (auto & q : blk.qs) q = (uint8_t) bd(E.rng);
    }
    const float s2 = expert_scale2(3);
    std::vector<uint8_t> ref;
    if (!repack_ref(src.data(), N, K, s2, ref)) { r.why = "host reference rejected scales"; return r; }

    dev_tensor din, dpk;
    if (!din.alloc(qsz) || !dpk.alloc(pbytes)) { r.why = "device allocation failed"; return r; }
    ggml_backend_tensor_set(din.t, src.data(), 0, qsz);
    const bool ok = E.repack(E.be, din.t->data, dpk.t->data, N, K, s2);
    ggml_backend_synchronize(E.be);
    std::vector<uint8_t> got(pbytes);
    ggml_backend_tensor_get(dpk.t, got.data(), 0, pbytes);

    size_t ndiff = 0;
    for (size_t i = 0; i < pbytes; ++i) ndiff += got[i] != ref[i];

    std::vector<block_nvfp4> back;
    unpack_ref(got.data(), N, K, back);
    size_t nmis = 0;
    for (size_t i = 0; i < src.size(); ++i) {
        for (int s = 0; s < 4; ++s) {
            const uint8_t want = src[i].d[s] == 0x7F ? 0 : src[i].d[s];
            nmis += back[i].d[s] != want;
        }
        for (int j = 0; j < 32; ++j) nmis += back[i].qs[j] != src[i].qs[j];
    }

    r.rel_rad = (double) ndiff;   // rows report differing bytes, not rel RMS
    r.rel_stock = (double) nmis;
    r.pass = ok && ndiff == 0 && nmis == 0;
    if (!r.pass) r.why = !ok ? "repack declined" : (ndiff ? "packed bytes differ from host reference" : "unpack differs from input");
    return r;
}

// ---- MUL_MAT_ID fixture: n_as experts resident in one 3D flagged tensor plus its stock twin ----
struct nv_fixture {
    int N = 0, K = 0, n_as = 0;
    size_t qsz = 0, stride = 0;
    std::vector<std::vector<uint8_t>> wq;   // stock bytes of the distinct expert sets
    ggml_context *        ctx = nullptr;
    ggml_tensor *         Ws = nullptr, * Wf = nullptr;
    ggml_backend_buffer_t buf_s = nullptr, buf_f = nullptr;

    // returns false if the shape is unsupported, allocation fails, or the repack declines
    bool init(int N_, int K_, int n_as_) {
        N = N_; K = K_; n_as = n_as_;
        const size_t pbytes = E.packed(N, K);
        if (!pbytes) return false;
        qsz    = (size_t) ggml_row_size(GGML_TYPE_NVFP4, K) * (size_t) N;
        stride = nvfp4r_al256(pbytes);

        std::vector<float> wf((size_t) N * K);
        wq.resize(kDistinct);
        for (auto & q : wq) {
            fill_weights(wf, N, K);
            quantize_nvfp4(wf.data(), N, K, q);
        }

        ggml_init_params ip = { 8 * ggml_tensor_overhead(), nullptr, true };
        ctx = ggml_init(ip);
        Ws = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, K, N, n_as);   // stock, contiguous
        Wf = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, K, N, n_as);   // radiance, expert stride nb[2] = P
        Wf->nb[2] = stride;
        Wf->nb[3] = (size_t) n_as * stride;
        Wf->flags |= GGML_TENSOR_FLAG_NVFP4_RADIANCE;
        buf_s = ggml_backend_buft_alloc_buffer(E.buft, (size_t) n_as * qsz + 65536);
        buf_f = ggml_backend_buft_alloc_buffer(E.buft, (size_t) n_as * stride + 65536);
        if (!buf_s || !buf_f) return false;
        ggml_backend_tensor_alloc(buf_s, Ws, ggml_backend_buffer_get_base(buf_s));
        ggml_backend_tensor_alloc(buf_f, Wf, ggml_backend_buffer_get_base(buf_f));

        for (int64_t e = 0; e < n_as; ++e) {
            ggml_backend_tensor_set(Ws, wq[(size_t) (e % kDistinct)].data(), (size_t) e * qsz, qsz);
        }
        bool ok = true;
        for (int64_t e = 0; e < n_as && ok; ++e) {
            ok = E.repack(E.be, (const char *) Ws->data + (size_t) e * qsz,
                          (char *) Wf->data + (size_t) e * stride, N, K, expert_scale2(e));
        }
        ggml_backend_synchronize(E.be);
        return ok;
    }
    ~nv_fixture() {
        if (ctx) ggml_free(ctx);
        if (buf_s) ggml_backend_buffer_free(buf_s);
        if (buf_f) ggml_backend_buffer_free(buf_f);
    }
};

// routed expert indices ids[t][s] (row-major [n_tok][n_used]), distinct within a token
void make_routing(std::vector<int32_t> & ids, int64_t n_as, int64_t n_used, int64_t n_tok, routing mode) {
    ids.resize((size_t) (n_used * n_tok));
    const int64_t lo   = mode == routing::one_hot ? 1 : 0;
    const int64_t hi   = mode == routing::subset ? std::min<int64_t>(16, n_as) : n_as;   // exclusive
    const int64_t s0   = mode == routing::one_hot ? 1 : 0;                                  // slot 0 fixed for one_hot
    std::vector<int32_t> perm((size_t) (hi - lo));
    for (int64_t t = 0; t < n_tok; ++t) {
        std::iota(perm.begin(), perm.end(), (int32_t) lo);
        if (mode == routing::one_hot) ids[(size_t) (t * n_used)] = 0;
        for (int64_t s = s0; s < n_used; ++s) {
            std::uniform_int_distribution<int64_t> d(s - s0, (int64_t) perm.size() - 1);
            std::swap(perm[(size_t) (s - s0)], perm[(size_t) d(E.rng)]);
            ids[(size_t) (t * n_used + s)] = perm[(size_t) (s - s0)];
        }
    }
}

struct mmid_run {
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor * ids = nullptr, * X = nullptr, * Ys = nullptr, * Yf = nullptr;
    ggml_cgraph * gs = nullptr, * gf = nullptr;
    std::vector<int32_t> ids_h;
    std::vector<float>   x;
    int64_t ne11 = 1;
    ~mmid_run() {
        if (ctx) ggml_free(ctx);
        if (buf) ggml_backend_buffer_free(buf);
    }
};

bool build_run(mmid_run & g, const nv_fixture & fx, int64_t n_used, int64_t n_tok, bool bcast, routing mode) {
    make_routing(g.ids_h, fx.n_as, n_used, n_tok, mode);
    g.ne11 = bcast ? 1 : n_used;
    g.x.resize((size_t) fx.K * (size_t) (g.ne11 * n_tok));
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto & v : g.x) v = nd(E.rng);

    ggml_init_params ip = { 16 * ggml_tensor_overhead() + 2 * ggml_graph_overhead(), nullptr, true };
    g.ctx = ggml_init(ip);
    g.ids = ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, n_used, n_tok);
    g.X   = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, fx.K, g.ne11, n_tok);
    g.Ys  = ggml_mul_mat_id(g.ctx, fx.Ws, g.X, g.ids);
    g.Yf  = ggml_mul_mat_id(g.ctx, fx.Wf, g.X, g.ids);
    g.gs  = ggml_new_graph(g.ctx);
    g.gf  = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(g.gs, g.Ys);
    ggml_build_forward_expand(g.gf, g.Yf);
    g.buf = ggml_backend_alloc_ctx_tensors(g.ctx, E.be);
    if (!g.buf) return false;
    ggml_backend_tensor_set(g.ids, g.ids_h.data(), 0, g.ids_h.size() * sizeof(int32_t));
    ggml_backend_tensor_set(g.X, g.x.data(), 0, g.x.size() * sizeof(float));
    return true;
}

// ---- MUL_MAT_ID: Y[N, n_used, n_tok] with expert e = ids[s, t]; checks correctness, finiteness and skew ----
row_result mmid_case(const nv_fixture & fx, int64_t n_used, int64_t n_tok, bool bcast, routing mode) {
    row_result r;
    char buf[200];
    snprintf(buf, sizeof buf, "MUL_MAT_ID %-8s N=%d K=%d n_as=%d n_used=%lld n_tok=%lld src1_ne1=%s",
             routing_name(mode), fx.N, fx.K, fx.n_as, (long long) n_used, (long long) n_tok,
             bcast ? "1" : "n_used");
    r.desc = buf;
    if (!fx.buf_s || !fx.buf_f) { r.why = "fixture allocation failed"; return r; }

    mmid_run g;
    if (!build_run(g, fx, n_used, n_tok, bcast, mode)) { r.why = "device allocation failed"; return r; }
    const ggml_status st1 = ggml_backend_graph_compute(E.be, g.gs);
    const ggml_status st2 = ggml_backend_graph_compute(E.be, g.gf);
    ggml_backend_synchronize(E.be);

    const int64_t N = fx.N, K = fx.K, n_out = N * n_used * n_tok;
    std::vector<float> ys((size_t) n_out), yf((size_t) n_out);
    ggml_backend_tensor_get(g.Ys, ys.data(), 0, ys.size() * sizeof(float));
    ggml_backend_tensor_get(g.Yf, yf.data(), 0, yf.size() * sizeof(float));
    size_t nonfinite = 0;
    for (float v : yf) nonfinite += !std::isfinite(v);

    // fp64 reference on a random sample of routed (slot, token) entries
    const int64_t n_entries = n_used * n_tok;
    std::vector<int64_t> pick((size_t) n_entries);
    std::iota(pick.begin(), pick.end(), 0);
    std::shuffle(pick.begin(), pick.end(), E.rng);
    pick.resize((size_t) std::min<int64_t>(n_entries, kMaxRefSamples));

    err_acc ea_rad, ea_stock;
    std::vector<float> wd;
    for (int64_t idx : pick) {
        const int64_t s = idx % n_used;
        const int64_t t = idx / n_used;
        const int32_t e = g.ids_h[(size_t) (t * n_used + s)];
        const int64_t i11 = bcast ? 0 : s;
        const float * xr = &g.x[(size_t) (K * (i11 + g.ne11 * t))];
        dequantize_nvfp4(fx.wq[(size_t) (e % kDistinct)].data(), N, K, wd);
        const double s2 = expert_scale2(e);
        for (int64_t n = 0; n < N; ++n) {
            double ref = 0;
            const float * wr = &wd[(size_t) (n * K)];
            for (int64_t k = 0; k < K; ++k) ref += (double) wr[k] * (double) xr[k];
            ref *= s2;
            const size_t o = (size_t) (n + N * (s + n_used * t));
            ea_rad.add(yf[o], ref);
            ea_stock.add(ys[o] * s2, ref);
        }
    }
    r.rel_rad   = ea_rad.rel();
    r.rel_stock = ea_stock.rel();
    r.stock_above = r.rel_stock > kBound;

    if (st1 != GGML_STATUS_SUCCESS || st2 != GGML_STATUS_SUCCESS) { r.why = "graph compute failed"; return r; }
    r.pass = nonfinite == 0 && r.rel_rad <= r.rel_stock && r.rel_rad <= kBound;
    if (!r.pass) {
        r.why = nonfinite ? "non-finite output" : (r.rel_rad > kBound ? "radiance rel RMS above bound" : "radiance worse than stock");
    }
    return r;
}

// ---- perf: radiance MUL_MAT_ID vs stock NVFP4 MUL_MAT_ID (host wall of graph_compute + sync) ----
double median3(double a, double b, double c) { return std::max(std::min(a, b), std::min(std::max(a, b), c)); }

// PERF_COLD=1: before every timed call a 256 MB buffer is cleared (untimed) so the L2 / MALL no longer hold the
// expert weights, which is what a real decode step sees.
ggml_backend_buffer_t g_flush_buf = nullptr;
void flush_caches() {
    static const bool cold = std::getenv("PERF_COLD") != nullptr;
    if (!cold) return;
    if (!g_flush_buf) g_flush_buf = ggml_backend_buft_alloc_buffer(E.buft, (size_t) 256 << 20);
    if (g_flush_buf) { ggml_backend_buffer_clear(g_flush_buf, 0); ggml_backend_synchronize(E.be); }
}

double time_graph_ms(ggml_cgraph * gr, int iters) {
    ggml_backend_graph_compute(E.be, gr);   // warmup
    ggml_backend_graph_compute(E.be, gr);
    ggml_backend_synchronize(E.be);
    double rep[3];
    for (int r = 0; r < 3; ++r) {
        double total = 0;
        for (int i = 0; i < iters; ++i) {
            flush_caches();
            const auto t0 = std::chrono::steady_clock::now();
            ggml_backend_graph_compute(E.be, gr);
            ggml_backend_synchronize(E.be);
            total += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        rep[r] = total / iters;
    }
    return median3(rep[0], rep[1], rep[2]);
}

// FNV-1a 64 over raw bytes (PERF_HASH=1: bit-identity check of the radiance output across builds)
uint64_t fnv1a64(const unsigned char * p, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

void perf_mmid(const nv_fixture & fx, int64_t n_used, int64_t n_tok, bool bcast) {
    mmid_run g;
    if (!build_run(g, fx, n_used, n_tok, bcast, routing::uniform)) { printf("| alloc failed\n"); return; }
    const int iters = n_tok >= 512 ? 3 : 10;
    const double ts = time_graph_ms(g.gs, iters);
    const double tf = time_graph_ms(g.gf, iters);
    printf("| N=%-5d K=%-5d n_as=%d n_used=%lld n_tok=%-5lld ne1=%-6s | stock %9.3f ms | radiance %9.3f ms | speedup %5.2fx",
           fx.N, fx.K, fx.n_as, (long long) n_used, (long long) n_tok, bcast ? "1" : "n_used", ts, tf, ts / tf);
    const char * hs = std::getenv("PERF_HASH");
    if (hs && hs[0] == '1') {
        std::vector<unsigned char> yb(ggml_nbytes(g.Yf));
        ggml_backend_tensor_get(g.Yf, yb.data(), 0, yb.size());
        printf(" hash %016llx", (unsigned long long) fnv1a64(yb.data(), yb.size()));
    }
    printf("\n");
    fflush(stdout);
}

void print_row(const row_result & r) {
    if (r.skip) {
        printf("| %-80s | %12s | %12s | SKIP (%s)\n", r.desc.c_str(), "-", "-", r.why.c_str());
        return;
    }
    std::string tail;
    if (!r.why.empty()) tail = " (" + r.why + ")";
    if (r.stock_above)  tail += " [stock > bound]";
    printf("| %-80s | %12.3e | %12.3e | %s%s\n", r.desc.c_str(), r.rel_rad, r.rel_stock,
           r.pass ? "PASS" : "FAIL", tail.c_str());
    fflush(stdout);
}

void tally(const std::vector<row_result> & rows, const char * label) {
    int n_pass = 0, n_fail = 0, n_skip = 0, n_sa = 0;
    for (const auto & r : rows) {
        if (r.skip) n_skip++; else if (r.pass) n_pass++; else n_fail++;
        if (!r.skip && r.stock_above) n_sa++;
    }
    printf("\n%s: %d PASS, %d FAIL, %d SKIP (of %zu cases); %d with stock rel RMS > %.4f\n",
           label, n_pass, n_fail, n_skip, rows.size(), n_sa, kBound);
}

}  // namespace

int main(int argc, char ** argv) {
    ggml_time_init();
    const std::string mode = argc > 1 ? argv[1] : "";
    const bool perf    = mode == "--perf";
    const bool inkling = mode == "--inkling";
    if (!mode.empty() && !perf && !inkling) {
        fprintf(stderr, "usage: %s [--inkling | --perf]\n", argv[0]);
        return 2;
    }
    if (!init_device()) {
        return 2;
    }

    const int64_t ink_ntok[] = { 1, 2, 8, 16, 64, 255, 256, 300, 512, 1024, 2048 };

    if (perf) {
        printf("\nperf: radiance NVFP4 MUL_MAT_ID vs stock NVFP4 MUL_MAT_ID (host wall, median of 3 reps), Inkling shapes\n");
        struct shape { int N, K; bool bcast; };
        const shape shapes[] = { { 2304, 2304, true }, { 2304, 1152, false } };   // gate_up, down
        for (const auto & sh : shapes) {
            nv_fixture fx;
            if (!fx.init(sh.N, sh.K, 128)) { printf("fixture init failed (N=%d K=%d)\n", sh.N, sh.K); return 1; }
            for (int64_t nt : ink_ntok) {
                if (const char * only = std::getenv("PERF_NTOK")) { if (std::atoll(only) != nt) continue; }
                perf_mmid(fx, 8, nt, sh.bcast);
            }
        }
        return 0;
    }

    std::vector<row_result> rows;
    printf("\nrel RMS vs fp64 reference (flagged radiance | stock NVFP4 x scale2; ROUNDTRIP rows: differing bytes), bound %.4f\n",
           kBound);
    printf("| %-80s | %12s | %12s | result\n", "case", "radiance", "stock");

    if (inkling) {
        // gate_up: K=2304 N=2304 (one shared activation row, src1_ne1=1); down: K=1152 N=2304 (per-slot src1).
        // n_as=128, n_used=8. Only with --inkling: the weights are ~0.8 GB of device memory and the fp64 reference
        // per sampled entry is 2304 x K multiply-adds.
        nv_fixture gu, dn;
        if (!gu.init(2304, 2304, 128)) { fprintf(stderr, "gate_up fixture init failed\n"); return 1; }
        if (!dn.init(2304, 1152, 128)) { fprintf(stderr, "down fixture init failed\n"); return 1; }

        for (int64_t nt : ink_ntok) { rows.push_back(mmid_case(gu, 8, nt, true, routing::uniform)); print_row(rows.back()); }
        for (int64_t nt : ink_ntok) { rows.push_back(mmid_case(dn, 8, nt, false, routing::uniform)); print_row(rows.back()); }
        for (routing m : { routing::one_hot, routing::subset }) {
            for (int64_t nt : { 1, 256, 2048 }) {
                rows.push_back(mmid_case(gu, 8, nt, true, m));  print_row(rows.back());
                rows.push_back(mmid_case(dn, 8, nt, false, m)); print_row(rows.back());
            }
        }
        rows.push_back(roundtrip_case(2304, 2304)); print_row(rows.back());
        rows.push_back(roundtrip_case(2304, 1152)); print_row(rows.back());
        tally(rows, "INKLING");
        for (const auto & r : rows) if (!r.skip && !r.pass) return 1;
        return 0;
    }

    // default: small shapes only
    rows.push_back(roundtrip_case(16, 64));   print_row(rows.back());
    rows.push_back(roundtrip_case(256, 512)); print_row(rows.back());
    rows.push_back(roundtrip_case(2304, 1152)); print_row(rows.back());

    {
        nv_fixture fx;
        if (!fx.init(256, 512, 32)) {
            row_result r; r.desc = "MUL_MAT_ID fixture N=256 K=512 n_as=32"; r.why = "fixture init failed";
            rows.push_back(r); print_row(rows.back());
        } else {
            for (int64_t n_used : { 2, 8 }) {
                for (int64_t n_tok : { 1, 5, 64, 200 }) {
                    for (bool bcast : { true, false }) {
                        rows.push_back(mmid_case(fx, n_used, n_tok, bcast, routing::uniform));
                        print_row(rows.back());
                    }
                }
            }
            for (routing m : { routing::one_hot, routing::subset }) {
                rows.push_back(mmid_case(fx, 8, 64, true, m));  print_row(rows.back());
                rows.push_back(mmid_case(fx, 8, 64, false, m)); print_row(rows.back());
            }
        }
    }

    tally(rows, "DEFAULT");
    for (const auto & r : rows) if (!r.skip && !r.pass) return 1;
    return 0;
}
