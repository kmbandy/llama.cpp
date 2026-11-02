// test-ml8-3-gpu-fuse -- graph-level HIP test of the production radiance FUSION patterns, for ML8_4
// (control) and ML8_3 weights.
//
// GPU RULE: runs ONLY on the RX 9070 XT. Device 0 must be the 9070 (run with HIP_VISIBLE_DEVICES=1);
// the test aborts otherwise. Never run on the R9700.
//
// Graphs are built with real ggml ops in the shapes qwen35 produces around an ML8 projection:
//   attn : ADD(x, resid) -> RMS_NORM -> MUL(norm_w) -> FP8_QUANT_ROT(KRONECKER) -> {q,k,v} ML8_MUL_MAT
//          (pattern A, memo-shared multi-consumer qrot)
//   ffn  : ADD -> RMS_NORM -> MUL -> FP8_QUANT_ROT(BLOCK_HADAMARD) -> {gate,up} ML8_MUL_MAT -> GLU(swiglu,
//          split) -> FP8_QUANT_ROT(BLOCK_HADAMARD) -> down ML8_MUL_MAT
//          (pattern A on the front, pattern B(split) on GLU -> qrot -> down; {gate,up} at M<=band is the
//          decode pair kernel)
//   gdn  : RMS_NORM(128/head) -> MUL(norm_w) -> MUL(SILU(z)) -> RESHAPE -> FP8_QUANT_ROT -> ML8_MUL_MAT
//          (pattern C, GDN output gated norm)
//
// Each graph runs on the CPU backend (reference: the CPU ML8 ops + CPU fp8_quant_rot) and on the HIP
// backend, with identical leaf data (weights, centroids, activations; seeded by tensor name). Outputs are
// compared: radiance-routed outputs (production mask bit set, M above the decode band, K%128==0) by NMSE
// <= 2e-2 (the same bound test-backend-ops uses for radiance shapes); everything else NMSE <= 5e-3; the
// residual ADD output by max-abs (tight).
//
// Fusion firing is proven by diffing ggml_backend_cuda_ml8_radiance_fused_count(pattern) and
// ggml_backend_cuda_ml8_4_pair_fused_count() / ggml_backend_cuda_ml8_3_pair_fused_count() around the HIP
// graph run and comparing to the expectation derived from the environment (fusion mask, prefill mode,
// decode band). Under the default env (no fusion) every count must stay at zero.
//
// Prints "ML83 GPU FUSE OK" and exits 0 on success.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include "ggml-ml8.h"
#include "ggml-quants.h"
#include "ggml-common.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int n_fail = 0;

static int env_int(const char * name, int def) {
    const char * e = std::getenv(name);
    return e != nullptr ? std::atoi(e) : def;
}

// ---------------------------------------------------------------------------
// Deterministic leaf data.
// ---------------------------------------------------------------------------
struct rng_t {
    uint64_t s;
    explicit rng_t(uint64_t seed) : s(seed) {}
    uint64_t next() {   // splitmix64
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * (float) ((next() >> 40) & 0xFFFFFF) / (float) 0x1000000;
    }
};

static uint64_t fnv1a(const char * s) {
    uint64_t h = 1469598103934665603ULL;
    for (; *s; ++s) {
        h ^= (uint8_t) *s;
        h *= 1099511628211ULL;
    }
    return h;
}

// Leaf data is a pure function of (tensor name, type, size): the CPU and HIP graphs get identical bytes.
static void fill_leaf(ggml_tensor * t) {
    rng_t rng(fnv1a(t->name) ^ 0x5EEDULL);
    const size_t nbytes = ggml_nbytes(t);
    std::vector<uint8_t> buf(nbytes);
    if (t->type == GGML_TYPE_ML8_4 || t->type == GGML_TYPE_ML8_3) {
        // ml8-4: {float scale; uint8_t qs[32]} (36 B). ml8-3: {float scale; lo[16]; hi[8]} (28 B).
        const size_t bsz = t->type == GGML_TYPE_ML8_3 ? 28 : 36;
        for (size_t b = 0; b < nbytes / bsz; ++b) {
            const float scale = rng.uniform(0.05f, 0.5f);
            std::memcpy(buf.data() + b * bsz, &scale, 4);
            for (size_t j = 4; j < bsz; ++j) {
                buf[b * bsz + j] = (uint8_t) (rng.next() & 0xFF);
            }
        }
    } else if (t->type == GGML_TYPE_F8_E4M3) {
        // centroid LUT: e4m3fn bytes, normal range, either sign (as test-backend-ops)
        for (size_t i = 0; i < nbytes; ++i) {
            buf[i] = (uint8_t) ((rng.next() & 0x80) | (rng.next() % 0x40));
        }
    } else if (t->type == GGML_TYPE_F32) {
        const bool gain = std::strncmp(t->name, "norm_w", 6) == 0;
        for (size_t i = 0; i < nbytes / 4; ++i) {
            const float v = gain ? rng.uniform(0.5f, 1.5f) : rng.uniform(-1.0f, 1.0f);
            std::memcpy(buf.data() + 4 * i, &v, 4);
        }
    } else if (t->type == GGML_TYPE_BF16) {
        for (size_t i = 0; i < nbytes / 2; ++i) {
            const ggml_bf16_t b = ggml_fp32_to_bf16(rng.uniform(-1.0f, 1.0f));
            std::memcpy(buf.data() + 2 * i, &b.bits, 2);
        }
    } else {
        std::fprintf(stderr, "fill_leaf: unsupported leaf type %s for '%s'\n", ggml_type_name(t->type), t->name);
        std::abort();
    }
    ggml_backend_tensor_set(t, buf.data(), 0, nbytes);
}

// ---------------------------------------------------------------------------
// Environment-derived expectations (must mirror ggml-cuda.cu / ml8.cu gating).
// ---------------------------------------------------------------------------
struct env_cfg {
    int  mask;        // MT_ML8_4_RADIANCE_FUSE
    bool prefill_on;  // MT_ML8_4_PREFILL_RADIANCE != 0
    int64_t band_max; // ggml_cuda_ml8_4_decode_band_max_m(): 64 with MT_ML8_4_DECODE_V2_M64, else 32
    bool pair_on;     // LLAMA_ML8_PAIR_GEMM (default on) and MT_ML8_4_DECODE_V2_M64 for the m64 pair
    bool bf16;        // LLAMA_RESID_BF16: residual stream is bf16
    bool redirect_on; // MT_ML8_4_RADIANCE_REDIRECT (default on): fused qrot written to scratch, redirected
};

static env_cfg read_env() {
    env_cfg c;
    c.mask       = env_int("MT_ML8_4_RADIANCE_FUSE", 0);
    c.prefill_on = env_int("MT_ML8_4_PREFILL_RADIANCE", 0) != 0;
    c.band_max   = env_int("MT_ML8_4_DECODE_V2_M64", 0) != 0 ? 64 : 32;
    const char * pe = std::getenv("LLAMA_ML8_PAIR_GEMM");
    c.pair_on    = (pe == nullptr || pe[0] != '0') && env_int("MT_ML8_4_DECODE_V2_M64", 0) != 0;
    c.bf16       = env_int("LLAMA_RESID_BF16", 0) != 0;
    c.redirect_on = env_int("MT_ML8_4_RADIANCE_REDIRECT", 1) != 0;
    return c;
}

enum scen_t { SC_ATTN, SC_FFN, SC_GDN };

static const char * scen_name(scen_t s) {
    return s == SC_ATTN ? "attn(A: add/rms/mul/qrot-KRON -> q,k,v)" :
           s == SC_FFN  ? "ffn(A -> gate,up -> swiglu -> B(split) qrot -> down)" :
                          "gdn(C: rms/mul/silu-mul/qrot -> ssm_out)";
}

// One built graph: leaves allocated in `ctx`, op nodes in `gf`, outputs to compare.
struct built {
    ggml_context *            ctx = nullptr;
    ggml_cgraph *             gf  = nullptr;
    std::vector<ggml_tensor *> outs;
    std::vector<int>          radiance;   // 1 -> radiance-route NMSE bound, 0 -> plain bound, 2 -> tight max-abs
    std::vector<ggml_backend_buffer_t> bufs;
    int64_t exp_a = 0, exp_b = 0, exp_c = 0, exp_pair = 0, exp_redirect = 0;
};

static ggml_tensor * leaf(ggml_context * ctx, ggml_type t, int64_t ne0, int64_t ne1, const char * name) {
    ggml_tensor * x = ggml_new_tensor_2d(ctx, t, ne0, ne1);
    ggml_set_name(x, name);
    return x;
}

// Phase 1 of every scenario: create the leaves and allocate them persistently on `be` (weights and
// activations live in their own buffer, as in production). Op nodes are added afterwards so the
// intermediate chain goes through ggml_gallocr like the real compute graph (chain-241 aliasing).
static void alloc_leaves(built & b, ggml_backend_t be) {
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(b.ctx, be);
    if (buf == nullptr) {
        std::printf("  [FAIL] leaf allocation failed\n");
        std::exit(1);
    }
    b.bufs.push_back(buf);
    for (ggml_tensor * t = ggml_get_first_tensor(b.ctx); t != nullptr; t = ggml_get_next_tensor(b.ctx, t)) {
        if (t->buffer != nullptr && t->data != nullptr) {
            fill_leaf(t);
        }
    }
}

// Projection: ML8_MUL_MAT(w[K,N], cent, x) with fresh leaves (named <tag>) created in phase 1.
struct proj_leaf { ggml_tensor * w; ggml_tensor * cent; };
static proj_leaf mk_proj(ggml_context * ctx, ggml_type wt, int64_t K, int64_t N, const char * tag) {
    const int64_t n_cent = wt == GGML_TYPE_ML8_3 ? 8 : 16;
    proj_leaf p;
    std::string wn = std::string("w_") + tag;
    std::string cn = std::string("cent_") + tag;
    p.w    = leaf(ctx, wt, K, N, wn.c_str());
    p.cent = ggml_new_tensor_2d(ctx, GGML_TYPE_F8_E4M3, n_cent, K / 64);
    ggml_set_name(p.cent, cn.c_str());
    return p;
}

static ggml_tensor * qrot_block_hadamard(ggml_context * ctx, ggml_tensor * x, int64_t b_dim) {
    return ggml_fp8_quant_rot(ctx, x, nullptr, x->ne[0] / b_dim, b_dim, GGML_FP8_QUANT_ROT_KIND_BLOCK_HADAMARD, 0);
}

// Front shared by attn and ffn: ADD(x, resid) -> RMS_NORM -> MUL(norm_w). Returns the normed tensor.
// Leaves x/resid/norm_w are named (phase 1 creates them) -- see build_attn/build_ffn.
static ggml_tensor * add_rms_mul(ggml_context * ctx, ggml_tensor * x, ggml_tensor * resid, ggml_tensor * norm_w,
                                 ggml_tensor ** add_out) {
    ggml_tensor * add = ggml_add(ctx, x, resid);
    ggml_set_name(add, "add_out");
    *add_out = add;
    ggml_tensor * rms = ggml_rms_norm(ctx, add, 1e-6f);
    return ggml_mul(ctx, rms, norm_w);
}

static built build(scen_t scen, ggml_type wt, int64_t M, const env_cfg & ec, ggml_backend_t be) {
    built b;
    ggml_init_params ip = { 16 << 20, nullptr, true };
    b.ctx = ggml_init(ip);
    b.gf  = nullptr;
    const ggml_type ct  = ec.bf16 ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    const bool      rad = ec.prefill_on && M > ec.band_max;   // radiance route for K%128==0 shapes (all here)
    const bool      mpair = ec.pair_on && M > 16 && M <= ec.band_max && !rad;

    const int64_t K = 2048;
    // Rotation shapes. The bf16 activation qrot is only accepted for production's own shapes (ggml_cuda_
    // supports_op: KRONECKER a<=5 with b=1024, BLOCK_HADAMARD b=128), so the bf16 chain uses those.
    const int64_t kA = ec.bf16 ? 2 : 16;
    const int64_t kB = 128;
    if (scen == SC_ATTN) {
        // leaves
        ggml_tensor * x     = leaf(b.ctx, ct, K, M, "x");
        ggml_tensor * resid = leaf(b.ctx, ct, K, M, "resid");
        ggml_tensor * nw    = leaf(b.ctx, GGML_TYPE_F32, K, 1, "norm_w");
        ggml_tensor * hA    = leaf(b.ctx, GGML_TYPE_F32, kA, kA, "hA");
        const proj_leaf pq = mk_proj(b.ctx, wt, K, 256, "q");
        const proj_leaf pk = mk_proj(b.ctx, wt, K, 256, "k");
        const proj_leaf pv = mk_proj(b.ctx, wt, K, 256, "v");
        alloc_leaves(b, be);
        // graph
        ggml_tensor * add = nullptr;
        ggml_tensor * n   = add_rms_mul(b.ctx, x, resid, nw, &add);
        ggml_tensor * qr  = ggml_fp8_quant_rot(b.ctx, n, hA, kA, K / kA, GGML_FP8_QUANT_ROT_KIND_KRONECKER, 0);
        ggml_set_name(qr, "attn_qrot");
        ggml_tensor * q = ggml_ml8_mul_mat(b.ctx, pq.w, pq.cent, qr);
        ggml_tensor * k = ggml_ml8_mul_mat(b.ctx, pk.w, pk.cent, qr);
        ggml_tensor * v = ggml_ml8_mul_mat(b.ctx, pv.w, pv.cent, qr);
        b.gf = ggml_new_graph(b.ctx);
        ggml_build_forward_expand(b.gf, add);
        ggml_build_forward_expand(b.gf, q);
        ggml_build_forward_expand(b.gf, k);
        ggml_build_forward_expand(b.gf, v);
        b.outs = { add, q, k, v };
        b.radiance = { 2, rad, rad, rad };
        b.exp_a = (ec.mask & 1) && rad ? 1 : 0;
        // q and k are adjacent ML8_MUL_MAT nodes sharing qrot: one decode pair launch (q,k); v stays single.
        b.exp_pair = mpair ? 1 : 0;
    } else if (scen == SC_FFN) {
        ggml_tensor * x     = leaf(b.ctx, ct, K, M, "x");
        ggml_tensor * resid = leaf(b.ctx, ct, K, M, "resid");
        ggml_tensor * nw    = leaf(b.ctx, GGML_TYPE_F32, K, 1, "norm_w");
        const proj_leaf pg = mk_proj(b.ctx, wt, K, 512, "gate");
        const proj_leaf pu = mk_proj(b.ctx, wt, K, 512, "up");
        const proj_leaf pd = mk_proj(b.ctx, wt, 512, 2048, "down");
        alloc_leaves(b, be);
        ggml_tensor * add = nullptr;
        ggml_tensor * n   = add_rms_mul(b.ctx, x, resid, nw, &add);
        ggml_tensor * qr  = qrot_block_hadamard(b.ctx, n, kB);
        ggml_set_name(qr, "ffn_qrot");
        ggml_tensor * gate = ggml_ml8_mul_mat(b.ctx, pg.w, pg.cent, qr);
        ggml_tensor * up   = ggml_ml8_mul_mat(b.ctx, pu.w, pu.cent, qr);
        ggml_tensor * act  = ggml_swiglu_split(b.ctx, gate, up);
        ggml_set_name(act, "ffn_swiglu");
        ggml_tensor * qr2  = qrot_block_hadamard(b.ctx, act, kB);
        ggml_set_name(qr2, "ffn_qrot2");
        ggml_tensor * down = ggml_ml8_mul_mat(b.ctx, pd.w, pd.cent, qr2);
        b.gf = ggml_new_graph(b.ctx);
        ggml_build_forward_expand(b.gf, add);
        ggml_build_forward_expand(b.gf, gate);
        ggml_build_forward_expand(b.gf, up);
        ggml_build_forward_expand(b.gf, act);
        ggml_build_forward_expand(b.gf, down);
        b.outs = { add, down };
        b.radiance = { 2, rad };
        b.exp_a    = (ec.mask & 1) && rad ? 1 : 0;
        b.exp_b    = (ec.mask & 4) && rad ? 1 : 0;
        b.exp_pair = mpair ? 1 : 0;
    } else {   // SC_GDN
        const int64_t H = 16, HD = 128;
        ggml_tensor * g  = ggml_new_tensor_3d(b.ctx, GGML_TYPE_F32, HD, H, M);
        ggml_set_name(g, "gdn_in");
        ggml_tensor * z  = ggml_new_tensor_3d(b.ctx, GGML_TYPE_F32, HD, H, M);
        ggml_set_name(z, "z");
        ggml_tensor * nw = leaf(b.ctx, GGML_TYPE_F32, HD, 1, "norm_w");
        const proj_leaf po = mk_proj(b.ctx, wt, K, 2048, "ssm_out");
        alloc_leaves(b, be);
        ggml_tensor * rms = ggml_rms_norm(b.ctx, g, 1e-6f);
        ggml_tensor * mw  = ggml_mul(b.ctx, rms, nw);
        ggml_tensor * sz  = ggml_silu(b.ctx, z);
        ggml_tensor * mg  = ggml_mul(b.ctx, mw, sz);
        ggml_tensor * mg2 = ggml_reshape_2d(b.ctx, mg, K, M);
        ggml_tensor * qr  = ggml_fp8_quant_rot(b.ctx, mg2, nullptr, K / kB, kB, GGML_FP8_QUANT_ROT_KIND_BLOCK_HADAMARD, 0);
        ggml_set_name(qr, "gdn_qrot");
        ggml_tensor * out = ggml_ml8_mul_mat(b.ctx, po.w, po.cent, qr);
        b.gf = ggml_new_graph(b.ctx);
        ggml_build_forward_expand(b.gf, out);
        b.outs     = { out };
        b.radiance = { rad };
        b.exp_c    = (ec.mask & 8) && rad ? 1 : 0;
    }
    // Every fused qrot (A front, B(split) qrot2, C) is a scratch-written qrot whose consumers are not
    // views, so each one takes the qrot redirect (default on; MT_ML8_4_RADIANCE_REDIRECT=0 disables).
    b.exp_redirect = ec.redirect_on ? b.exp_a + b.exp_b + b.exp_c : 0;
    for (ggml_tensor * o : b.outs) {
        ggml_set_output(o);
    }
    GGML_UNUSED(be);
    return b;
}

static void free_built(built & b) {
    for (auto buf : b.bufs) ggml_backend_buffer_free(buf);
    ggml_free(b.ctx);
}

// Run `b` on backend `be` through a fresh gallocr; returns the outputs as host f32.
static bool run(built & b, ggml_backend_t be, std::vector<std::vector<float>> & out) {
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
    bool ok = ggml_gallocr_alloc_graph(galloc, b.gf);
    if (ok) {
        const ggml_status st = ggml_backend_graph_compute(be, b.gf);
        ok = st == GGML_STATUS_SUCCESS;
        if (!ok) std::printf("  graph status=%d\n", (int) st);
    }
    out.clear();
    if (ok) {
        for (ggml_tensor * o : b.outs) {
            const int64_t n = ggml_nelements(o);
            std::vector<float> v((size_t) n);
            if (o->type == GGML_TYPE_BF16) {
                std::vector<ggml_bf16_t> raw((size_t) n);
                ggml_backend_tensor_get(o, raw.data(), 0, raw.size() * sizeof(ggml_bf16_t));
                for (int64_t i = 0; i < n; ++i) v[(size_t) i] = ggml_bf16_to_fp32(raw[(size_t) i]);
            } else {
                ggml_backend_tensor_get(o, v.data(), 0, v.size() * sizeof(float));
            }
            out.push_back(std::move(v));
        }
    }
    ggml_gallocr_free(galloc);
    return ok;
}

// NMSE (test-backend-ops metric) and max-abs of got vs ref; returns true when within the bound.
static bool compare(const char * label, const std::vector<float> & got, const std::vector<float> & ref,
                    int kind) {
    double se = 0.0, sr = 0.0;
    float maxd = 0.0f, maxr = 0.0f;
    size_t n_bad = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) { n_bad++; continue; }
        const double d = (double) got[i] - (double) ref[i];
        se += d * d;
        sr += (double) ref[i] * (double) ref[i];
        maxd = std::fmax(maxd, (float) std::fabs(d));
        maxr = std::fmax(maxr, std::fabs(ref[i]));
    }
    const double nmse = sr > 0.0 ? se / sr : 0.0;
    bool ok;
    if (kind == 2) {
        // tight: residual add (f32 exact; bf16 residual stream differs by at most one bf16 rounding)
        const float tol = 1e-2f * maxr + 1e-5f;
        ok = n_bad == 0 && maxd <= tol;
        std::printf("  %-44s max|diff|=%.3e max|ref|=%.3e tol=%.3e nmse=%.2e %s\n", label, maxd, maxr, tol, nmse,
                    ok ? "ok" : "FAIL");
    } else {
        const double tol = kind == 1 ? 2e-2 : 5e-3;   // radiance route vs plain route
        ok = n_bad == 0 && nmse <= tol;
        std::printf("  %-44s nmse=%.3e (tol %.0e) max|diff|=%.3e max|ref|=%.3e %s\n", label, nmse, tol, maxd,
                    maxr, ok ? "ok" : "FAIL");
    }
    return ok;
}

// Fusion counter snapshot: [A, B, C, ml8_4 pair, ml8_3 pair].
struct snap_t { int64_t v[6]; };
static snap_t snap() {
    snap_t s;
    s.v[0] = ggml_backend_cuda_ml8_radiance_fused_count(0);
    s.v[1] = ggml_backend_cuda_ml8_radiance_fused_count(1);
    s.v[2] = ggml_backend_cuda_ml8_radiance_fused_count(2);
    s.v[3] = ggml_backend_cuda_ml8_4_pair_fused_count();
    s.v[4] = ggml_backend_cuda_ml8_3_pair_fused_count();
    s.v[5] = ggml_backend_cuda_ml8_radiance_fused_count(3);
    return s;
}

static void run_case(ggml_backend_t cpu, ggml_backend_t gpu, scen_t scen, ggml_type wt, int64_t M,
                     const env_cfg & ec) {
    const char * wn = wt == GGML_TYPE_ML8_3 ? "ML8_3" : "ML8_4";
    std::printf("\n# %s  weights=%s  M=%lld\n", scen_name(scen), wn, (long long) M);

    // CPU reference (same graph, same leaf bytes).
    built bc = build(scen, wt, M, ec, cpu);
    std::vector<std::vector<float>> ref;
    if (!run(bc, cpu, ref)) {
        std::printf("  [FAIL] CPU reference graph failed\n");
        n_fail++;
        free_built(bc);
        return;
    }
    free_built(bc);

    // HIP.
    built bg = build(scen, wt, M, ec, gpu);
    for (int i = 0; i < ggml_graph_n_nodes(bg.gf); ++i) {
        ggml_tensor * node = ggml_graph_node(bg.gf, i);
        if (!ggml_backend_supports_op(gpu, node)) {
            std::printf("  [FAIL] HIP does not support node %d (%s '%s') -- would fall back to CPU\n", i,
                        ggml_op_name(node->op), node->name);
            n_fail++;
        }
    }
    const snap_t s0 = snap();
    std::vector<std::vector<float>> got;
    const bool ok = run(bg, gpu, got);
    const snap_t s1 = snap();
    if (!ok) {
        std::printf("  [FAIL] HIP graph failed\n");
        n_fail++;
        free_built(bg);
        return;
    }

    const int64_t dA = s1.v[0] - s0.v[0], dB = s1.v[1] - s0.v[1], dC = s1.v[2] - s0.v[2];
    const int64_t dP = (wt == GGML_TYPE_ML8_3 ? s1.v[4] - s0.v[4] : s1.v[3] - s0.v[3]);
    const int64_t dR = s1.v[5] - s0.v[5];
    std::printf("  fired: A=%lld (exp %lld)  B(split)=%lld (exp %lld)  C=%lld (exp %lld)  pair=%lld (exp %lld)  redirect=%lld (exp %lld)\n",
                (long long) dA, (long long) bg.exp_a, (long long) dB, (long long) bg.exp_b,
                (long long) dC, (long long) bg.exp_c, (long long) dP, (long long) bg.exp_pair,
                (long long) dR, (long long) bg.exp_redirect);
    if (dA != bg.exp_a || dB != bg.exp_b || dC != bg.exp_c || dP != bg.exp_pair || dR != bg.exp_redirect) {
        std::printf("  [FAIL] fusion firing does not match the environment-derived expectation\n");
        n_fail++;
    }

    for (size_t i = 0; i < ref.size(); ++i) {
        char label[96];
        std::snprintf(label, sizeof(label), "out[%zu] '%s' (%s)", i, bg.outs[i]->name,
                      bg.radiance[i] == 2 ? "tight" : (bg.radiance[i] ? "radiance" : "plain"));
        if (!compare(label, got[i], ref[i], bg.radiance[i])) {
            n_fail++;
        }
    }
    free_built(bg);
}

int main() {
    std::printf("# test-ml8-3-gpu-fuse: radiance fusion patterns A/B(split)/C, ML8_4 control and ML8_3\n");

    const env_cfg ec = read_env();
    std::printf("# env: MT_ML8_4_RADIANCE_FUSE=%d MT_ML8_4_PREFILL_RADIANCE=%d MT_ML8_4_DECODE_V2_M64=%d "
                "(decode band max M=%lld) LLAMA_ML8_PAIR_GEMM=%s LLAMA_RESID_BF16=%d\n",
                ec.mask, (int) ec.prefill_on, env_int("MT_ML8_4_DECODE_V2_M64", 0), (long long) ec.band_max,
                std::getenv("LLAMA_ML8_PAIR_GEMM") ? std::getenv("LLAMA_ML8_PAIR_GEMM") : "(unset=1)",
                (int) ec.bf16);

    ggml_backend_t gpu = ggml_backend_cuda_init(0);
    if (gpu == nullptr) {
        std::printf("ABORT: no HIP device 0 (run with HIP_VISIBLE_DEVICES=1)\n");
        return 2;
    }
    char desc[256] = {0};
    ggml_backend_cuda_get_device_description(0, desc, sizeof(desc));
    std::printf("device 0: %s\n", desc);
    if (std::string(desc).find("9070") == std::string::npos) {
        std::printf("ABORT: device 0 is '%s', not the RX 9070 XT. Run with HIP_VISIBLE_DEVICES=1.\n", desc);
        ggml_backend_free(gpu);
        return 2;
    }
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 8);

    // ML8_4 is the control: its fusions must fire exactly as the ML8_3 run is expected to.
    const ggml_type wts[2] = { GGML_TYPE_ML8_4, GGML_TYPE_ML8_3 };
    for (ggml_type wt : wts) {
        run_case(cpu, gpu, SC_ATTN, wt, 1, ec);
        run_case(cpu, gpu, SC_ATTN, wt, 8, ec);
        run_case(cpu, gpu, SC_ATTN, wt, 33, ec);
        run_case(cpu, gpu, SC_ATTN, wt, 513, ec);
        run_case(cpu, gpu, SC_FFN, wt, 1, ec);
        run_case(cpu, gpu, SC_FFN, wt, 8, ec);
        run_case(cpu, gpu, SC_FFN, wt, 24, ec);
        run_case(cpu, gpu, SC_FFN, wt, 33, ec);
        run_case(cpu, gpu, SC_FFN, wt, 513, ec);
        run_case(cpu, gpu, SC_GDN, wt, 33, ec);
        run_case(cpu, gpu, SC_GDN, wt, 513, ec);
    }

    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    if (n_fail != 0) {
        std::printf("\nML83 GPU FUSE FAILED: %d check(s) failed\n", n_fail);
        return 1;
    }
    std::printf("\nML83 GPU FUSE OK\n");
    return 0;
}
