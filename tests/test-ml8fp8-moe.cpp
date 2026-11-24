// test-ml8fp8-moe.cpp -- ML8_FP8 MUL_MAT_ID on rdna4 radiance-packed weights (ggml-cuda, gfx1201).
//
// Runs on the R9700 only (selected by device description; the 9070 XT is also gfx1201 and is never used).
// Each MUL_MAT_ID case builds a flagged weight (GGML_TENSOR_FLAG_ML8_FP8_MOE, packed in place by the backend's
// repack) and an unflagged stock ML8_FP8 copy of the same bytes. The radiance output is compared with an fp64 CPU
// reference: dot(dequantize_row_ml8_fp8(w), x) over the unquantized activations x. The radiance path quantizes x to
// fp8 hi/lo on the device, so its error is the fp8 activation error plus the fp32 accumulation error.
// PASS iff the radiance output is finite and its rel RMS <= 0.002. The stock output (where it runs) is reported for
// reference only.
//
// Ids: most cases pass ids as a STRIDED VIEW (top-k slice of an [n_as, n_tok] I32 tensor, like the argsort view in
// the model graph); the rest pass a contiguous [n_used, n_tok] tensor.
//
// Stock path: the stock ML8_FP8 MUL_MAT_ID is only run when ggml_backend_supports_op() accepts it and n_tok >= 9
// (decode sizes may abort in the stock path). Set ML8_NO_STOCK=1 to disable the stock comparison entirely.
//
// Routing: uniform (random distinct experts), skewed (expert ~ n_as * u^3, so low ids dominate), one_hot (slot 0 is
// expert 0 for every token).
//
// Roundtrip: device repack bytes must equal the host reference (repack_ref, M1 layout); the blob dequant must equal
// ggml's to_float bit for bit.
//
// Default run: small shapes, seconds. --inkling: Inkling-2-Mini gate_up (N=2304 K=2304, bcast src1) and down
// (N=2304 K=1152, per-slot src1), n_as=128, n_used=8, T sweep, skewed routing. --perf: radiance vs stock timing on
// the same Inkling shapes (stock only where it runs).
//
// The radiance entry points live in libggml-hip, which ggml_backend_load_all() loads dynamically, so they are looked
// up by name through the backend registry. RDNA4_ML8FP8_MOE=1 is set (unless already set) before the backend loads.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-quants.h"
#include "../ggml/src/ggml-cuda/aiter-integration/rdna4_fp8_gemm/ml8fp8_moe_layout.h"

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

// Added by F4 to ggml.h; the literal is used until then.
#ifndef GGML_TENSOR_FLAG_ML8_FP8_MOE
#define GGML_TENSOR_FLAG_ML8_FP8_MOE 1024
#endif

namespace {

constexpr double kBound = 0.002;
constexpr int64_t kMaxRefSamples = 96;
constexpr int kDistinct = 32;        // distinct expert weight sets; expert e uses e % kDistinct
constexpr int64_t kStockMinTok = 9;  // stock ML8_FP8 MUL_MAT_ID is compared only for n_tok >= 9

using repack_fn       = bool (*)(ggml_backend_t, const void *, void *, int64_t, int64_t);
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

bool g_no_stock = false;

struct err_acc {
    double e2 = 0, r2 = 0;
    void add(double got, double ref) { const double d = got - ref; e2 += d * d; r2 += ref * ref; }
    double rel() const { return std::sqrt(e2 / (r2 + 1e-300)); }
};

struct row_result {
    std::string desc;
    double rel_rad = NAN;
    double rel_stock = NAN;   // NAN when the stock path did not run
    bool   skip = false;
    bool   pass = false;
    std::string why;
    std::string note;         // stock status / extra info
};

enum class routing { uniform, skewed, one_hot };

const char * routing_name(routing m) {
    switch (m) {
        case routing::uniform: return "uniform";
        case routing::skewed:  return "skewed";
        case routing::one_hot: return "one_hot";
    }
    return "?";
}

// e4m3fn decode for non-NaN codes (sign of zero kept, as ggml's LUT does).
float e4m3_decode(uint8_t b) {
    const int   exp = (b >> 3) & 0xF;
    const int   man = b & 7;
    const float v   = exp == 0 ? ldexpf((float) man, -9) : ldexpf(1.0f + (float) man / 8.0f, exp - 7);
    return (b & 0x80) ? -v : v;
}

bool same_bits(float a, float b) {
    uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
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

// ggml ML8_FP8 quantize of [N, K] floats: q holds N * (K/32) block_ml8_fp8 (34 bytes each)
void quantize_ml8(const float * w, int64_t N, int64_t K, std::vector<uint8_t> & q) {
    q.resize((size_t) ggml_row_size(GGML_TYPE_ML8_FP8, K) * (size_t) N);
    ggml_quantize_chunk(GGML_TYPE_ML8_FP8, w, q.data(), 0, N, K, nullptr);
}

// ggml to_float of the block bytes: [N, K] floats (no scale; ML8_FP8 has no global multiplier)
void dequant_ml8(const uint8_t * q, int64_t N, int64_t K, std::vector<float> & d) {
    d.resize((size_t) (N * K));
    ggml_get_type_traits(GGML_TYPE_ML8_FP8)->to_float(q, d.data(), N * K);
}

bool init_device() {
    setenv("RDNA4_ML8FP8_MOE", "1", 0);   // default off in the backend until GPU-verified; keep a user override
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
    E.repack = (repack_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_ml8fp8_moe_repack");
    E.packed = (packed_bytes_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_ml8fp8_moe_packed_bytes");
    if (!E.repack || !E.packed) {
        fprintf(stderr, "radiance ML8_FP8 entry points not exported by the CUDA/HIP backend\n");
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

// ---- host M1 reference (duplicated from tests/test-ml8fp8-moe-layout.cpp) ----
// x is block_ml8_fp8[N][K/32]. Returns false on a NaN code or non-finite scale.
bool repack_ref(const block_ml8_fp8 * x, int N, int K, std::vector<uint8_t> & out) {
    out.assign(ml8fp8m_packed_bytes(N, K), 0);
    uint8_t * W = out.data();
    uint8_t * S = W + ml8fp8m_off_s(N, K);
    const int nb = K / 32;
    for (int n = 0; n < N; n++) {
        for (int b = 0; b < nb; b++) {
            const block_ml8_fp8 & blk = x[(size_t) n * nb + b];
            const float s = ggml_fp16_to_fp32(blk.scale);
            if (!std::isfinite(s)) {
                return false;
            }
            std::memcpy(S + 4 * ml8fp8m_s_index(N, b, n), &s, 4);
            for (int kk = 0; kk < 32; kk++) {
                if ((blk.qs[kk] & 0x7F) == 0x7F) {
                    return false;
                }
                W[ml8fp8m_w_byte(K, n, 32 * b + kk)] = blk.qs[kk];
            }
        }
    }
    return true;
}

// host read of an M1 blob: value = e4m3(code) * S[g][n], g = k/32 (row-major [N, K])
void dequant_blob_ref(const uint8_t * blob, int N, int K, std::vector<float> & out) {
    const uint8_t * W = blob;
    const uint8_t * S = W + ml8fp8m_off_s(N, K);
    out.assign((size_t) N * K, 0.0f);
    for (int n = 0; n < N; n++) {
        for (int k = 0; k < K; k++) {
            float sg;
            std::memcpy(&sg, S + 4 * ml8fp8m_s_index(N, k / 32, n), 4);
            out[(size_t) n * K + k] = e4m3_decode(W[ml8fp8m_w_byte(K, n, k)]) * sg;
        }
    }
}

// ---- roundtrip: device repack bytes == host repack_ref, and the blob dequant == ggml to_float bit for bit ----
row_result roundtrip_case(int N, int K) {
    row_result r;
    char buf[128];
    snprintf(buf, sizeof buf, "ROUNDTRIP repack N=%d K=%d (ndiff bytes | nbad floats)", N, K);
    r.desc = buf;
    const size_t pbytes = E.packed(N, K);
    if (!pbytes) { r.skip = true; r.why = "shape not supported"; return r; }

    std::vector<float> wf((size_t) N * K);
    fill_weights(wf, N, K);
    std::vector<uint8_t> q;
    quantize_ml8(wf.data(), N, K, q);
    const auto * src = (const block_ml8_fp8 *) q.data();
    std::vector<uint8_t> ref;
    if (!repack_ref(src, N, K, ref)) { r.why = "host reference rejected blocks"; return r; }

    dev_tensor din, dpk;
    if (!din.alloc(q.size()) || !dpk.alloc(pbytes)) { r.why = "device allocation failed"; return r; }
    ggml_backend_tensor_set(din.t, q.data(), 0, q.size());
    const bool ok = E.repack(E.be, din.t->data, dpk.t->data, N, K);
    ggml_backend_synchronize(E.be);
    std::vector<uint8_t> got(pbytes);
    ggml_backend_tensor_get(dpk.t, got.data(), 0, pbytes);

    size_t ndiff = 0;
    for (size_t i = 0; i < pbytes; ++i) ndiff += got[i] != ref[i];

    std::vector<float> want, back;
    dequant_ml8(q.data(), N, K, want);
    dequant_blob_ref(got.data(), N, K, back);
    size_t nbad = 0;
    for (size_t i = 0; i < want.size(); ++i) nbad += !same_bits(back[i], want[i]);

    r.rel_rad   = (double) ndiff;
    r.rel_stock = (double) nbad;
    r.pass = ok && ndiff == 0 && nbad == 0;
    if (!r.pass) r.why = !ok ? "repack declined" : (ndiff ? "packed bytes differ from host reference" : "dequant differs from to_float");
    return r;
}

// ---- MUL_MAT_ID fixture: n_as experts resident in one 3D flagged tensor plus its stock twin ----
struct ml8_fixture {
    int N = 0, K = 0, n_as = 0;
    size_t qsz = 0, stride = 0;
    std::vector<std::vector<uint8_t>> wq;   // stock block bytes of the distinct expert sets
    ggml_context *        ctx = nullptr;
    ggml_tensor *         Ws = nullptr, * Wf = nullptr;
    ggml_backend_buffer_t buf_s = nullptr, buf_f = nullptr;

    // returns false if the shape is unsupported, allocation fails, or the repack declines
    bool init(int N_, int K_, int n_as_) {
        N = N_; K = K_; n_as = n_as_;
        const size_t pbytes = E.packed(N, K);
        if (!pbytes) return false;
        qsz    = (size_t) ggml_row_size(GGML_TYPE_ML8_FP8, K) * (size_t) N;
        stride = pbytes;

        std::vector<float> wf((size_t) N * K);
        wq.resize(kDistinct);
        for (auto & q : wq) {
            fill_weights(wf, N, K);
            quantize_ml8(wf.data(), N, K, q);
        }

        ggml_init_params ip = { 8 * ggml_tensor_overhead(), nullptr, true };
        ctx = ggml_init(ip);
        Ws = ggml_new_tensor_3d(ctx, GGML_TYPE_ML8_FP8, K, N, n_as);   // stock, contiguous
        Wf = ggml_new_tensor_3d(ctx, GGML_TYPE_ML8_FP8, K, N, n_as);   // radiance, expert stride nb[2] = P
        Wf->nb[2] = stride;
        Wf->nb[3] = (size_t) n_as * stride;
        Wf->flags |= GGML_TENSOR_FLAG_ML8_FP8_MOE;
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
                          (char *) Wf->data + (size_t) e * stride, N, K);
        }
        ggml_backend_synchronize(E.be);
        return ok;
    }
    ~ml8_fixture() {
        if (ctx) ggml_free(ctx);
        if (buf_s) ggml_backend_buffer_free(buf_s);
        if (buf_f) ggml_backend_buffer_free(buf_f);
    }
};

// Per token t: full[t*n_as + j] is a permutation of 0..n_as-1 whose first n_used entries are the routed experts
// (slot order); ids[t*n_used + s] = routed expert of slot s. Distinct within a token.
void make_routing(std::vector<int32_t> & full, std::vector<int32_t> & ids, int64_t n_as, int64_t n_used,
                  int64_t n_tok, routing mode) {
    full.assign((size_t) (n_as * n_tok), 0);
    ids.assign((size_t) (n_used * n_tok), 0);
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    std::uniform_int_distribution<int64_t> ue(0, n_as - 1);
    for (int64_t t = 0; t < n_tok; ++t) {
        std::vector<char> used((size_t) n_as, 0);
        std::vector<int32_t> pick;
        auto add = [&](int64_t e) { used[(size_t) e] = 1; pick.push_back((int32_t) e); };
        if (mode == routing::one_hot) add(0);
        while ((int64_t) pick.size() < n_used) {
            int64_t e;
            if (mode == routing::skewed) {
                const double u = ud(E.rng);
                e = std::min<int64_t>(n_as - 1, (int64_t) (n_as * u * u * u));
            } else {
                e = ue(E.rng);
            }
            if (!used[(size_t) e]) add(e);
        }
        std::vector<int32_t> rest;
        for (int64_t e = 0; e < n_as; ++e) if (!used[(size_t) e]) rest.push_back((int32_t) e);
        std::shuffle(rest.begin(), rest.end(), E.rng);
        for (int64_t s = 0; s < n_used; ++s) ids[(size_t) (t * n_used + s)] = pick[(size_t) s];
        int64_t j = 0;
        for (; j < n_used; ++j) full[(size_t) (t * n_as + j)] = pick[(size_t) j];
        for (size_t r = 0; r < rest.size(); ++r, ++j) full[(size_t) (t * n_as + j)] = rest[r];
    }
}

struct mmid_run {
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor * ids = nullptr, * ids_full = nullptr, * X = nullptr, * Ys = nullptr, * Yf = nullptr;
    ggml_cgraph * gs = nullptr, * gf = nullptr;
    std::vector<int32_t> ids_h, full_h;
    std::vector<float>   x;
    int64_t ne11 = 1;
    ~mmid_run() {
        if (ctx) ggml_free(ctx);
        if (buf) ggml_backend_buffer_free(buf);
    }
};

// strided: ids is the top-k view of an [n_as, n_tok] I32 tensor (view nb[1] = n_as * 4), like the graph's argsort view
bool build_run(mmid_run & g, const ml8_fixture & fx, int64_t n_used, int64_t n_tok, bool bcast, routing mode,
               bool strided) {
    make_routing(g.full_h, g.ids_h, fx.n_as, n_used, n_tok, mode);
    g.ne11 = bcast ? 1 : n_used;
    g.x.resize((size_t) fx.K * (size_t) (g.ne11 * n_tok));
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto & v : g.x) v = nd(E.rng);

    ggml_init_params ip = { 16 * ggml_tensor_overhead() + 2 * ggml_graph_overhead(), nullptr, true };
    g.ctx = ggml_init(ip);
    if (strided) {
        g.ids_full = ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, fx.n_as, n_tok);
        g.ids      = ggml_view_2d(g.ctx, g.ids_full, n_used, n_tok, g.ids_full->nb[1], 0);
    } else {
        g.ids = ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, n_used, n_tok);
    }
    g.X   = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, fx.K, g.ne11, n_tok);
    g.Ys  = ggml_mul_mat_id(g.ctx, fx.Ws, g.X, g.ids);
    g.Yf  = ggml_mul_mat_id(g.ctx, fx.Wf, g.X, g.ids);
    g.gs  = ggml_new_graph(g.ctx);
    g.gf  = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(g.gs, g.Ys);
    ggml_build_forward_expand(g.gf, g.Yf);
    g.buf = ggml_backend_alloc_ctx_tensors(g.ctx, E.be);
    if (!g.buf) return false;
    if (strided) {
        ggml_backend_tensor_set(g.ids_full, g.full_h.data(), 0, g.full_h.size() * sizeof(int32_t));
    } else {
        ggml_backend_tensor_set(g.ids, g.ids_h.data(), 0, g.ids_h.size() * sizeof(int32_t));
    }
    ggml_backend_tensor_set(g.X, g.x.data(), 0, g.x.size() * sizeof(float));
    return true;
}

bool stock_enabled(int64_t n_tok) {
    return !g_no_stock && n_tok >= kStockMinTok;
}

// ---- MUL_MAT_ID: Y[N, n_used, n_tok] with expert e = ids[s, t]; checks correctness and finiteness ----
row_result mmid_case(const ml8_fixture & fx, int64_t n_used, int64_t n_tok, bool bcast, routing mode, bool strided) {
    row_result r;
    char buf[220];
    snprintf(buf, sizeof buf, "MUL_MAT_ID %-7s ids=%-7s N=%d K=%d n_as=%d n_used=%lld n_tok=%lld src1_ne1=%s",
             routing_name(mode), strided ? "strided" : "contig", fx.N, fx.K, fx.n_as, (long long) n_used,
             (long long) n_tok, bcast ? "1" : "n_used");
    r.desc = buf;
    if (!fx.buf_s || !fx.buf_f) { r.why = "fixture allocation failed"; return r; }

    mmid_run g;
    if (!build_run(g, fx, n_used, n_tok, bcast, mode, strided)) { r.why = "device allocation failed"; return r; }
    const ggml_status st_f = ggml_backend_graph_compute(E.be, g.gf);

    bool stock_ok = false;
    if (stock_enabled(n_tok)) {
        stock_ok = ggml_backend_supports_op(E.be, g.Ys);
        if (!stock_ok) r.note = "stock unsupported";
    } else {
        r.note = g_no_stock ? "stock off" : "stock not run (n_tok<=8)";
    }
    ggml_status st_s = GGML_STATUS_SUCCESS;
    if (stock_ok) st_s = ggml_backend_graph_compute(E.be, g.gs);
    ggml_backend_synchronize(E.be);

    const int64_t N = fx.N, K = fx.K, n_out = N * n_used * n_tok;
    std::vector<float> yf((size_t) n_out), ys;
    ggml_backend_tensor_get(g.Yf, yf.data(), 0, yf.size() * sizeof(float));
    if (stock_ok && st_s == GGML_STATUS_SUCCESS) {
        ys.resize((size_t) n_out);
        ggml_backend_tensor_get(g.Ys, ys.data(), 0, ys.size() * sizeof(float));
    }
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
    int32_t wd_e = -1;
    for (int64_t idx : pick) {
        const int64_t s = idx % n_used;
        const int64_t t = idx / n_used;
        const int32_t e = g.ids_h[(size_t) (t * n_used + s)];
        const int64_t i11 = bcast ? 0 : s;
        const float * xr = &g.x[(size_t) (K * (i11 + g.ne11 * t))];
        if (e != wd_e) {
            dequant_ml8(fx.wq[(size_t) (e % kDistinct)].data(), N, K, wd);
            wd_e = e;
        }
        for (int64_t n = 0; n < N; ++n) {
            double ref = 0;
            const float * wr = &wd[(size_t) (n * K)];
            for (int64_t k = 0; k < K; ++k) ref += (double) wr[k] * (double) xr[k];
            const size_t o = (size_t) (n + N * (s + n_used * t));
            ea_rad.add(yf[o], ref);
            if (!ys.empty()) ea_stock.add(ys[o], ref);
        }
    }
    r.rel_rad = ea_rad.rel();
    if (!ys.empty()) r.rel_stock = ea_stock.rel();
    if (stock_ok && st_s != GGML_STATUS_SUCCESS) r.note = "stock compute failed";

    if (st_f != GGML_STATUS_SUCCESS) { r.why = "radiance graph compute failed"; return r; }
    r.pass = nonfinite == 0 && r.rel_rad <= kBound;
    if (!r.pass) r.why = nonfinite ? "non-finite output" : "radiance rel RMS above bound";
    return r;
}

// ---- perf: radiance MUL_MAT_ID vs stock ML8_FP8 MUL_MAT_ID (host wall of graph_compute + sync) ----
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

void perf_mmid(const ml8_fixture & fx, int64_t n_used, int64_t n_tok, bool bcast) {
    mmid_run g;
    if (!build_run(g, fx, n_used, n_tok, bcast, routing::skewed, true)) { printf("| alloc failed\n"); return; }
    const int iters = n_tok >= 512 ? 3 : 10;
    const double tf = time_graph_ms(g.gf, iters);
    const bool stock_ok = stock_enabled(n_tok) && ggml_backend_supports_op(E.be, g.Ys);
    if (stock_ok) {
        const double ts = time_graph_ms(g.gs, iters);
        printf("| N=%-5d K=%-5d n_as=%d n_used=%lld n_tok=%-5lld ne1=%-6s | stock %9.3f ms | radiance %9.3f ms | speedup %5.2fx\n",
               fx.N, fx.K, fx.n_as, (long long) n_used, (long long) n_tok, bcast ? "1" : "n_used", ts, tf, ts / tf);
    } else {
        printf("| N=%-5d K=%-5d n_as=%d n_used=%lld n_tok=%-5lld ne1=%-6s | stock n/a (%s) | radiance %9.3f ms\n",
               fx.N, fx.K, fx.n_as, (long long) n_used, (long long) n_tok, bcast ? "1" : "n_used",
               g_no_stock ? "off" : (n_tok < kStockMinTok ? "n_tok<=8" : "unsupported"), tf);
    }
    fflush(stdout);
}

void print_row(const row_result & r) {
    if (r.skip) {
        printf("| %-84s | %12s | %12s | SKIP (%s)\n", r.desc.c_str(), "-", "-", r.why.c_str());
        return;
    }
    std::string tail;
    if (!r.why.empty())  tail = " (" + r.why + ")";
    if (!r.note.empty()) tail += " [" + r.note + "]";
    char stock[32];
    if (std::isnan(r.rel_stock)) snprintf(stock, sizeof stock, "%12s", "-");
    else                         snprintf(stock, sizeof stock, "%12.3e", r.rel_stock);
    printf("| %-84s | %12.3e | %s | %s%s\n", r.desc.c_str(), r.rel_rad, stock,
           r.pass ? "PASS" : "FAIL", tail.c_str());
    fflush(stdout);
}

void tally(const std::vector<row_result> & rows, const char * label) {
    int n_pass = 0, n_fail = 0, n_skip = 0;
    for (const auto & r : rows) {
        if (r.skip) n_skip++; else if (r.pass) n_pass++; else n_fail++;
    }
    printf("\n%s: %d PASS, %d FAIL, %d SKIP (of %zu cases); bound: radiance rel RMS <= %.4f\n",
           label, n_pass, n_fail, n_skip, rows.size(), kBound);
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
    g_no_stock = std::getenv("ML8_NO_STOCK") != nullptr;
    if (!init_device()) {
        return 2;
    }

    const int64_t ink_ntok[] = { 1, 2, 8, 16, 64, 255, 256, 512, 1024, 2048 };

    if (perf) {
        printf("\nperf: radiance ML8_FP8 MUL_MAT_ID vs stock ML8_FP8 MUL_MAT_ID (host wall, median of 3 reps), Inkling shapes\n");
        struct shape { int N, K; bool bcast; };
        const shape shapes[] = { { 2304, 2304, true }, { 2304, 1152, false } };   // gate_up, down
        for (const auto & sh : shapes) {
            ml8_fixture fx;
            if (!fx.init(sh.N, sh.K, 128)) { printf("fixture init failed (N=%d K=%d)\n", sh.N, sh.K); return 1; }
            for (int64_t nt : ink_ntok) {
                if (const char * only = std::getenv("PERF_NTOK")) { if (std::atoll(only) != nt) continue; }
                perf_mmid(fx, 8, nt, sh.bcast);
            }
        }
        return 0;
    }

    std::vector<row_result> rows;
    printf("\nrel RMS vs fp64 reference (radiance | stock ML8_FP8; ROUNDTRIP rows: differing bytes | bad floats), bound %.4f\n",
           kBound);
    printf("| %-84s | %12s | %12s | result\n", "case", "radiance", "stock");

    if (inkling) {
        // gate_up: K=2304 N=2304 (one shared activation row, src1_ne1=1); down: K=1152 N=2304 (per-slot src1).
        // n_as=128, n_used=8. Only with --inkling: the weights are ~1.5 GB of device memory in total.
        ml8_fixture gu, dn;
        if (!gu.init(2304, 2304, 128)) { fprintf(stderr, "gate_up fixture init failed\n"); return 1; }
        if (!dn.init(2304, 1152, 128)) { fprintf(stderr, "down fixture init failed\n"); return 1; }

        // full T sweep, skewed routing, strided ids (graph layout)
        for (int64_t nt : ink_ntok) { rows.push_back(mmid_case(gu, 8, nt, true, routing::skewed, true));  print_row(rows.back()); }
        for (int64_t nt : ink_ntok) { rows.push_back(mmid_case(dn, 8, nt, false, routing::skewed, true)); print_row(rows.back()); }
        // contiguous [n_used, n_tok] ids for a subset of T
        for (int64_t nt : { 2, 64, 1024 }) {
            rows.push_back(mmid_case(gu, 8, nt, true, routing::skewed, false));  print_row(rows.back());
            rows.push_back(mmid_case(dn, 8, nt, false, routing::skewed, false)); print_row(rows.back());
        }
        // uniform and one_hot routing at small / mid / large T
        for (routing m : { routing::uniform, routing::one_hot }) {
            for (int64_t nt : { 1, 256, 2048 }) {
                rows.push_back(mmid_case(gu, 8, nt, true, m, true));  print_row(rows.back());
                rows.push_back(mmid_case(dn, 8, nt, false, m, true)); print_row(rows.back());
            }
        }
        rows.push_back(roundtrip_case(2304, 2304)); print_row(rows.back());
        rows.push_back(roundtrip_case(2304, 1152)); print_row(rows.back());
        tally(rows, "INKLING");
        for (const auto & r : rows) if (!r.skip && !r.pass) return 1;
        return 0;
    }

    // default: small shapes only
    rows.push_back(roundtrip_case(16, 64));     print_row(rows.back());
    rows.push_back(roundtrip_case(256, 512));   print_row(rows.back());
    rows.push_back(roundtrip_case(2304, 1152)); print_row(rows.back());

    {
        ml8_fixture fx;
        if (!fx.init(256, 512, 32)) {
            row_result r; r.desc = "MUL_MAT_ID fixture N=256 K=512 n_as=32"; r.why = "fixture init failed";
            rows.push_back(r); print_row(rows.back());
        } else {
            for (int64_t n_used : { 2, 8 }) {
                for (int64_t n_tok : { 1, 5, 64, 200 }) {
                    for (bool bcast : { true, false }) {
                        for (bool strided : { true, false }) {
                            rows.push_back(mmid_case(fx, n_used, n_tok, bcast, routing::uniform, strided));
                            print_row(rows.back());
                        }
                    }
                }
            }
            for (routing m : { routing::skewed, routing::one_hot }) {
                rows.push_back(mmid_case(fx, 8, 64, true, m, true));  print_row(rows.back());
                rows.push_back(mmid_case(fx, 8, 64, false, m, false)); print_row(rows.back());
            }
        }
    }

    tally(rows, "DEFAULT");
    for (const auto & r : rows) if (!r.skip && !r.pass) return 1;
    return 0;
}
