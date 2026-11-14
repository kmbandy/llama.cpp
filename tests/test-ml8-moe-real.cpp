// test-ml8-moe-real - ml8-4 fused MoE FFN (GGML_OP_ML8_MOE_FFN) on REAL Qwen3.8-Flash-Next expert weights.
//
// This is NOT model inference. It reads one layer's gate/up/down expert stacks (experts 0..N-1) and their
// sidecars (centroids, rotation_h_a, rotation_meta) from the GGUF. Header via the gguf C API; data via
// fseeko+fread at the tensor offsets (the file is never mmapped). Each role is packed with ml8_moe_v1_pack
// into one 256-B-aligned arena, and the op runs once per (T, act_mode) on the CPU backend and, when a GPU
// device exists, on the HIP backend.
//
// SYNTHETIC inputs (there are no real activations without a model run):
//   x        : N(0,1) * exp(N(0,1)) per channel (log-normal channel scale, sigma 1.0), plus 0.1% outlier
//              channels scaled by 20.
//   routing  : top_k = 10 distinct experts per token, drawn from a Zipf(s=1) law over expert index.
//   weights  : uniform(0.1, 1) per slot, normalised per token.
//
// Checks (asserted):
//   NMSE(HIP vs CPU) < 1e-5 when the op takes the bf16 activation path, < 1e-4 for the fp8 path.
//   The path is ml8_moe_pick_bf16_act(act_mode, T*top_k, n_experts) (ggml/src/ml8-moe-rule.h).
// Info only:
//   rel-Frobenius of CPU and HIP output vs an IDEAL double reference: dequantised weights through
//   dequantize_row_ml8_4_with_lut (block scales included), exact rotation in double, no activation
//   quantisation, no bf16 rounding of the intermediate or output.
//   At T=64 the auto path is reported together with both forced modes (act_mode 1 = fp8, 2 = bf16).
//   With the default --experts 64 the auto rule is S <= 10*64 = 640, i.e. T <= 64 (top_k 10) is bf16 and
//   T=512 (S=5120) is fp8. T=64 is the bf16 boundary, so it is reported with both forced modes.
//
// Usage: test-ml8-moe-real [model.gguf] [--layer L] [--experts N]
//   defaults: /mnt/hdd/models/Qwen3.8-Flash-Next-ml8.gguf, L = 10, N = 64 (N >= top_k = 10).
// Exit codes: 0 pass, 1 tolerance failure, 2 setup failure (file, tensor, device, or CPU op).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-common.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"      // ggml_set_op_params_i32 (internal helper, as in ggml-ml8.c)
#include "ggml-ml8.h"
#include "ggml-quants.h"
#include "gguf.h"
#include "ml8-moe-layout.h"
#include "ml8-moe-rule.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <sys/types.h>

static const int64_t kTopK = 10;
static const char *  kDefaultModel = "/mnt/hdd/models/Qwen3.8-Flash-Next-ml8.gguf";

// ---------------------------------------------------------------------------
// GGUF access (header via gguf C API, data via fseeko/fread at tensor offsets)
// ---------------------------------------------------------------------------
struct GgufFile {
    FILE *         f = nullptr;
    gguf_context * g = nullptr;
    int64_t        data_off = 0;

    ~GgufFile() {
        if (g) gguf_free(g);
        if (f) fclose(f);
    }
};

static bool open_gguf(const std::string & path, GgufFile & G) {
    gguf_init_params p{};
    p.no_alloc = true;   // metadata + tensor infos only; no data context
    p.ctx      = nullptr;
    G.g = gguf_init_from_file(path.c_str(), p);
    if (!G.g) return false;
    G.f = fopen(path.c_str(), "rb");
    if (!G.f) return false;
    G.data_off = (int64_t) gguf_get_data_offset(G.g);
    return true;
}

// Reads n bytes starting rel bytes into tensor tid's data.
static bool read_at(GgufFile & G, int64_t tid, size_t rel, void * dst, size_t n) {
    const int64_t off = G.data_off + (int64_t) gguf_get_tensor_offset(G.g, tid) + (int64_t) rel;
    if (fseeko(G.f, (off_t) off, SEEK_SET) != 0) return false;
    return fread(dst, 1, n, G.f) == n;
}

// Returns the id of the first candidate name present in the file, or -1. `used` gets the name.
static int64_t find_first(const gguf_context * g, const std::vector<std::string> & cands, std::string & used) {
    for (const auto & c : cands) {
        const int64_t id = gguf_find_tensor(g, c.c_str());
        if (id >= 0) {
            used = c;
            return id;
        }
    }
    used.clear();
    return -1;
}

// ---------------------------------------------------------------------------
// Model slice
// ---------------------------------------------------------------------------
struct Role {
    std::string        name;          // "gate" | "up" | "down"
    std::string        names;         // tensor names used (for the log)
    int64_t            K = 0, N = 0;  // logical in / out features
    int64_t            KB = 0;        // K / 64
    int64_t            E = 0;         // experts in the file
    std::vector<block_ml8_4> blk;     // [n_as][N][KB]   raw GGUF ML8_4 blocks
    std::vector<uint8_t>     lut;     // [n_as][KB][16]  E4M3 centroid bytes
    int32_t            meta[4] = {0, 0, 0, 0};  // rotation_meta: a_dim, b_dim, in_features, kind_id
    bool               has_ha = false;
    std::vector<float> ha;            // [a][a] row-major, rotation_h_a (kind 1 only)

    int32_t kind() const { return meta[3]; }
};

struct Model {
    int     layer = 0;
    int64_t n_as = 0;
    int64_t n_embd = 0, n_ff = 0;
    float   clamp = 0.0f;
    std::string clamp_src;
    Role    gate, up, down;
    int64_t a_gu = 0, b_gu = 0, a_dn = 0, b_dn = 0;
    std::vector<uint8_t> arena;       // packed moe_v1 blobs, 256-B aligned
    std::vector<int64_t> off_g, off_u, off_d;
};

static std::string base_name(int L, const char * role) {
    return "blk." + std::to_string(L) + ".ffn_" + role + "_exps";
}

static bool load_role(GgufFile & G, int L, const char * role, int64_t n_as, Role & R, std::string & err) {
    R.name = role;
    const std::string base = base_name(L, role);
    std::string used;

    // Weight: blk.L.ffn_<role>_exps.weight, ML8_4 [K, N, E].
    const int64_t wid = find_first(G.g, { base + ".weight" }, used);
    if (wid < 0) { err = "missing tensor " + base + ".weight"; return false; }
    if (gguf_get_tensor_type(G.g, wid) != GGML_TYPE_ML8_4) { err = used + " is not ML8_4"; return false; }
    const int64_t * ne = gguf_get_tensor_ne(G.g, wid);
    R.K = ne[0];
    R.N = ne[1];
    R.E = ne[2];
    if (ne[3] != 1 || R.K % QK_ML8 != 0 || R.N % 16 != 0) { err = used + ": unexpected shape"; return false; }
    if (R.E < n_as) { err = used + ": fewer experts in file than --experts"; return false; }
    R.KB = R.K / QK_ML8;
    R.names = used;

    const size_t per_e = (size_t) R.N * (size_t) R.KB * sizeof(block_ml8_4);
    if (gguf_get_tensor_size(G.g, wid) != per_e * (size_t) R.E) { err = used + ": unexpected byte size"; return false; }
    R.blk.resize((size_t) n_as * (size_t) R.N * (size_t) R.KB);
    if (!read_at(G, wid, 0, R.blk.data(), per_e * (size_t) n_as)) { err = "read failed: " + used; return false; }

    // Centroids: F8_E4M3 [16, KB, E]. Experts are the outer dim, so experts 0..n_as-1 are contiguous.
    std::string cname;
    const int64_t cid = find_first(G.g, { base + ".weight.centroids", base + ".centroids" }, cname);
    if (cid < 0) { err = "missing centroids for " + base; return false; }
    if (gguf_get_tensor_type(G.g, cid) != GGML_TYPE_F8_E4M3) { err = cname + " is not F8_E4M3"; return false; }
    const int64_t * cne = gguf_get_tensor_ne(G.g, cid);
    if (cne[0] != 16 || cne[1] != R.KB || cne[2] != R.E) { err = cname + ": unexpected shape"; return false; }
    const size_t per_c = 16 * (size_t) R.KB;
    R.lut.resize((size_t) n_as * per_c);
    if (!read_at(G, cid, 0, R.lut.data(), per_c * (size_t) n_as)) { err = "read failed: " + cname; return false; }
    R.names += " + " + cname;

    // rotation_meta: I32 [4] = a_dim, b_dim, in_features, kind_id.
    std::string mname;
    const int64_t mid = find_first(G.g, { base + ".weight.rotation_meta", base + ".rotation_meta" }, mname);
    if (mid < 0) { err = "missing rotation_meta for " + base; return false; }
    if (gguf_get_tensor_type(G.g, mid) != GGML_TYPE_I32 || gguf_get_tensor_ne(G.g, mid)[0] != 4) {
        err = mname + " is not I32[4]";
        return false;
    }
    if (!read_at(G, mid, 0, R.meta, sizeof(R.meta))) { err = "read failed: " + mname; return false; }
    R.names += " + " + mname;
    if (R.meta[2] != R.K || (int64_t) R.meta[0] * R.meta[1] != R.K) {
        err = mname + ": a*b != K or in_features != K";
        return false;
    }

    // rotation_h_a: F32 [a, a]. Present for kind 1 (kronecker), absent for kind 2 (block-hadamard).
    std::string hname;
    const int64_t hid = find_first(G.g, { base + ".weight.rotation_h_a", base + ".rotation_h_a" }, hname);
    if (R.kind() == 1) {
        if (hid < 0) { err = "kind 1 but missing rotation_h_a for " + base; return false; }
        const int64_t a = R.meta[0];
        if (gguf_get_tensor_type(G.g, hid) != GGML_TYPE_F32 || gguf_get_tensor_ne(G.g, hid)[0] != a ||
            gguf_get_tensor_ne(G.g, hid)[1] != a) {
            err = hname + ": expected F32 [a, a]";
            return false;
        }
        R.ha.resize((size_t) a * (size_t) a);
        if (!read_at(G, hid, 0, R.ha.data(), R.ha.size() * sizeof(float))) { err = "read failed: " + hname; return false; }
        R.has_ha = true;
        R.names += " + " + hname;
    } else if (R.kind() == 2) {
        if (hid >= 0) { err = hname + " present but kind 2 (block-hadamard) must not have rotation_h_a"; return false; }
    } else {
        err = mname + ": unknown kind_id " + std::to_string(R.kind());
        return false;
    }
    return true;
}

static float read_clamp(const gguf_context * g, int L, std::string & src) {
    const int64_t ai = gguf_find_key(g, "general.architecture");
    if (ai < 0 || gguf_get_kv_type(g, ai) != GGUF_TYPE_STRING) {
        src = "no general.architecture key -> clamp 0";
        return 0.0f;
    }
    const std::string key = std::string(gguf_get_val_str(g, ai)) + ".swiglu_clamp_exp";
    const int64_t ki = gguf_find_key(g, key.c_str());
    if (ki < 0) {
        src = key + " absent from GGUF metadata -> clamp 0";
        return 0.0f;
    }
    float v = 0.0f;
    const enum gguf_type t = gguf_get_kv_type(g, ki);
    if (t == GGUF_TYPE_FLOAT32) {
        v = gguf_get_val_f32(g, ki);
    } else if (t == GGUF_TYPE_ARRAY && gguf_get_arr_type(g, ki) == GGUF_TYPE_FLOAT32 &&
               L < (int) gguf_get_arr_n(g, ki)) {
        v = ((const float *) gguf_get_arr_data(g, ki))[L];
    } else {
        src = key + " has an unsupported type -> clamp 0";
        return 0.0f;
    }
    src = key + "[" + std::to_string(L) + "] = " + std::to_string(v) +
          " (from GGUF; NOTE qwen4exp loader does not read this key, see llama-model.cpp:1943)";
    return v;
}

// ---------------------------------------------------------------------------
// Synthetic activations and routing
// ---------------------------------------------------------------------------
static std::vector<float> make_x(int64_t T, int64_t K, uint64_t seed) {
    // Channel scales and outlier set depend on the seed only, so they are shared across T.
    std::mt19937_64 rs(seed);
    std::normal_distribution<double> n01(0.0, 1.0);
    std::vector<double> chs((size_t) K);
    for (auto & s : chs) s = std::exp(n01(rs));           // log-normal, sigma 1.0
    std::vector<int64_t> perm((size_t) K);
    for (int64_t i = 0; i < K; i++) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), rs);
    const int64_t n_out = std::max<int64_t>(1, (int64_t) std::llround(0.001 * (double) K));
    std::vector<double> mult((size_t) K, 1.0);
    for (int64_t i = 0; i < n_out; i++) mult[perm[i]] = 20.0;

    std::mt19937_64 rt(seed * 1000003ull + (uint64_t) T);
    std::vector<float> x((size_t) T * (size_t) K);
    for (int64_t t = 0; t < T; t++) {
        for (int64_t c = 0; c < K; c++) {
            x[(size_t) t * K + c] = (float) (n01(rt) * chs[c] * mult[c]);
        }
    }
    return x;
}

static void make_routing(int64_t T, int64_t N, uint64_t seed, std::vector<int32_t> & ids, std::vector<float> & w) {
    std::mt19937_64 rr(seed + 77ull * (uint64_t) T);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<double> base((size_t) N);
    for (int64_t e = 0; e < N; e++) base[e] = 1.0 / (double) (e + 1);   // Zipf(s=1) over expert index

    ids.assign((size_t) T * kTopK, 0);
    w.assign((size_t) T * kTopK, 0.0f);
    for (int64_t t = 0; t < T; t++) {
        std::vector<double> pw = base;
        for (int64_t k = 0; k < kTopK; k++) {
            double total = 0.0;
            for (double p : pw) total += p;
            double r = u01(rr) * total;
            int64_t pick = N - 1;
            for (int64_t e = 0; e < N; e++) {
                r -= pw[e];
                if (r <= 0.0) { pick = e; break; }
            }
            ids[(size_t) t * kTopK + k] = (int32_t) pick;
            pw[pick] = 0.0;                                       // distinct experts per token
        }
        double sum = 0.0;
        for (int64_t k = 0; k < kTopK; k++) {
            const double v = 0.1 + 0.9 * u01(rr);
            w[(size_t) t * kTopK + k] = (float) v;
            sum += v;
        }
        for (int64_t k = 0; k < kTopK; k++) {
            w[(size_t) t * kTopK + k] = (float) (w[(size_t) t * kTopK + k] / sum);
        }
    }
}

// ---------------------------------------------------------------------------
// IDEAL double reference
// ---------------------------------------------------------------------------
static void fwht(double * v, int64_t n) {
    for (int64_t len = 1; len < n; len <<= 1) {
        for (int64_t i = 0; i < n; i += 2 * len) {
            for (int64_t j = i; j < i + len; j++) {
                const double u = v[j], w = v[j + len];
                v[j]       = u + w;
                v[j + len] = u - w;
            }
        }
    }
}

// y = unflatten(H_a^T X H_b) with x viewed as [a][b], H_b the normalised Sylvester Hadamard (FWHT).
static std::vector<double> rot_double(const std::vector<double> & x, int64_t a, int64_t b, const std::vector<double> & Ha) {
    std::vector<double> xp((size_t) a * b), y((size_t) a * b);
    for (int64_t k = 0; k < a; k++) {
        for (int64_t l = 0; l < b; l++) {
            double s = 0.0;
            for (int64_t i = 0; i < a; i++) s += Ha[(size_t) i * a + k] * x[(size_t) i * b + l];
            xp[(size_t) k * b + l] = s;
        }
    }
    const double inv = 1.0 / std::sqrt((double) b);
    for (int64_t k = 0; k < a; k++) {
        fwht(&xp[(size_t) k * b], b);
        for (int64_t l = 0; l < b; l++) y[(size_t) k * b + l] = xp[(size_t) k * b + l] * inv;
    }
    return y;
}

// Rotation matrix for a role in double: rotation_h_a for kind 1, identity for kind 2 (I_a (x) H_b).
static std::vector<double> role_ha(const Role & R) {
    const int64_t a = R.meta[0];
    std::vector<double> H((size_t) a * a, 0.0);
    if (R.kind() == 1) {
        for (size_t i = 0; i < H.size(); i++) H[i] = (double) R.ha[i];
    } else {
        for (int64_t i = 0; i < a; i++) H[(size_t) i * a + i] = 1.0;
    }
    return H;
}

static std::vector<double> ideal_ref(const Model & M, int64_t T, const std::vector<float> & x,
                                     const std::vector<int32_t> & ids, const std::vector<float> & rw) {
    const int64_t D = M.n_embd, F = M.n_ff, NA = M.n_as;
    const int64_t KBg = D / QK_ML8, KBd = F / QK_ML8;
    const std::vector<double> Hgu = role_ha(M.gate);
    const std::vector<double> Hdn = role_ha(M.down);

    // Rotated input per token (gate and up share the rotation; the op takes one h_a for both).
    std::vector<double> xr((size_t) T * D);
    for (int64_t t = 0; t < T; t++) {
        std::vector<double> xin((size_t) D);
        for (int64_t i = 0; i < D; i++) xin[i] = (double) x[(size_t) t * D + i];
        const std::vector<double> r = rot_double(xin, M.a_gu, M.b_gu, Hgu);
        std::copy(r.begin(), r.end(), xr.begin() + (size_t) t * D);
    }

    // Group slots by expert so each expert is dequantised once.
    std::vector<std::vector<int64_t>> slots((size_t) NA);
    for (int64_t s = 0; s < T * kTopK; s++) slots[(size_t) ids[(size_t) s]].push_back(s);

    std::vector<double> out((size_t) T * D, 0.0);
    std::vector<float>  wg((size_t) F * D), wu((size_t) F * D), wd((size_t) D * F);
    for (int64_t e = 0; e < NA; e++) {
        if (slots[(size_t) e].empty()) continue;
        for (int64_t n = 0; n < F; n++) {
            dequantize_row_ml8_4_with_lut(&M.gate.blk[(size_t) (e * F + n) * KBg], &M.gate.lut[(size_t) e * KBg * 16],
                                          &wg[(size_t) n * D], D);
            dequantize_row_ml8_4_with_lut(&M.up.blk[(size_t) (e * F + n) * KBg], &M.up.lut[(size_t) e * KBg * 16],
                                          &wu[(size_t) n * D], D);
        }
        for (int64_t n = 0; n < D; n++) {
            dequantize_row_ml8_4_with_lut(&M.down.blk[(size_t) (e * D + n) * KBd], &M.down.lut[(size_t) e * KBd * 16],
                                          &wd[(size_t) n * F], F);
        }
        for (int64_t s : slots[(size_t) e]) {
            const int64_t t = s / kTopK;
            const double  wt = (double) rw[(size_t) s];
            std::vector<double> h((size_t) F);
            for (int64_t n = 0; n < F; n++) {
                double g = 0.0, u = 0.0;
                for (int64_t i = 0; i < D; i++) {
                    g += (double) wg[(size_t) n * D + i] * xr[(size_t) t * D + i];
                    u += (double) wu[(size_t) n * D + i] * xr[(size_t) t * D + i];
                }
                if (M.clamp > 0.0f) {
                    const double c = (double) M.clamp;
                    g = std::min(g, c);
                    u = std::max(std::min(u, c), -c);
                }
                h[(size_t) n] = g / (1.0 + std::exp(-g)) * u;
            }
            const std::vector<double> hr = rot_double(h, M.a_dn, M.b_dn, Hdn);
            for (int64_t n2 = 0; n2 < D; n2++) {
                double y = 0.0;
                for (int64_t i = 0; i < F; i++) y += (double) wd[(size_t) n2 * F + i] * hr[(size_t) i];
                out[(size_t) t * D + n2] += wt * y;
            }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------
static double nmse(const std::vector<double> & g, const std::vector<double> & c) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < c.size(); i++) {
        num += (g[i] - c[i]) * (g[i] - c[i]);
        den += c[i] * c[i];
    }
    return num / den;
}

static double rel_frob(const std::vector<double> & a, const std::vector<double> & b) {
    return std::sqrt(nmse(a, b));
}

static bool all_finite(const std::vector<double> & v) {
    for (double x : v) if (!std::isfinite(x)) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Op execution on one backend
// ---------------------------------------------------------------------------
// clamp_override < 0 uses the model's clamp (M.clamp); >= 0 replaces it (0 = no clamp, as the old path).
static bool run_op(ggml_backend_t be, const Model & M, int64_t T, const std::vector<float> & x,
                   const std::vector<int32_t> & ids, const std::vector<float> & rw, int act_mode,
                   std::vector<double> & out, std::string & err, float clamp_override = -1.0f) {
    const float clamp = clamp_override >= 0.0f ? clamp_override : M.clamp;
    const int64_t D = M.n_embd, F = M.n_ff, NA = M.n_as;

    ggml_init_params ip{};
    ip.mem_size   = 16u * 1024u * 1024u;   // tensor and graph metadata only
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) { err = "ggml_init failed"; return false; }

    ggml_tensor * tx  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, T);
    ggml_tensor * tid = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kTopK, T);
    ggml_tensor * trw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kTopK, T);
    ggml_tensor * ar  = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) M.arena.size());
    ggml_tensor * pg  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, NA);
    ggml_tensor * pu  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, NA);
    ggml_tensor * pd  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, NA);
    ggml_tensor * hgu = M.gate.kind() == 1 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, M.a_gu, M.a_gu) : nullptr;
    ggml_tensor * hdn = M.down.kind() == 1 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, M.a_dn, M.a_dn) : nullptr;

    ggml_tensor * y = ggml_ml8_moe_ffn(ctx, tx, tid, trw, ar, pg, pu, pd, hgu, hdn,
                                       (int) D, (int) F, (int) NA, (int) kTopK, clamp,
                                       (int) M.a_gu, (int) M.b_gu, (int) M.a_dn, (int) M.b_dn);
    if (M.gate.kind() == 2) ggml_set_op_params_i32(y, 10, 2);   // block-hadamard gate/up
    if (M.down.kind() == 2) ggml_set_op_params_i32(y, 11, 2);   // block-hadamard down
    ggml_ml8_moe_ffn_set_act_mode(y, act_mode);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) {
        err = "ggml_backend_alloc_ctx_tensors failed (out of memory?)";
        ggml_free(ctx);
        return false;
    }
    ggml_backend_tensor_set(tx,  x.data(),   0, x.size() * sizeof(float));
    ggml_backend_tensor_set(tid, ids.data(), 0, ids.size() * sizeof(int32_t));
    ggml_backend_tensor_set(trw, rw.data(),  0, rw.size() * sizeof(float));
    ggml_backend_tensor_set(ar,  M.arena.data(), 0, M.arena.size());
    ggml_backend_tensor_set(pg,  M.off_g.data(), 0, (size_t) NA * sizeof(int64_t));
    ggml_backend_tensor_set(pu,  M.off_u.data(), 0, (size_t) NA * sizeof(int64_t));
    ggml_backend_tensor_set(pd,  M.off_d.data(), 0, (size_t) NA * sizeof(int64_t));
    if (hgu) ggml_backend_tensor_set(hgu, M.gate.ha.data(), 0, M.gate.ha.size() * sizeof(float));
    if (hdn) ggml_backend_tensor_set(hdn, M.down.ha.data(), 0, M.down.ha.size() * sizeof(float));

    bool ok = false;
    if (!ggml_backend_supports_op(be, y)) {
        err = "backend does not support GGML_OP_ML8_MOE_FFN";
    } else if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
        err = "graph compute failed";
    } else {
        std::vector<uint16_t> bf((size_t) D * (size_t) T);
        ggml_backend_tensor_get(y, bf.data(), 0, bf.size() * sizeof(uint16_t));
        out.resize(bf.size());
        for (size_t i = 0; i < bf.size(); i++) {
            const uint32_t bits = (uint32_t) bf[i] << 16;
            float f;
            std::memcpy(&f, &bits, sizeof(f));
            out[i] = (double) f;
        }
        ok = true;
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
// Old (unfused) path as build_moe_ffn_ml8 builds it: kron rotation on x, repeat, ggml_ml8_mul_mat_id
// for gate/up/down, swiglu, down rotation, route-weight mul, slot sum. No clamp, no AWQ (as qwen4exp).
static bool run_old_path(ggml_backend_t be, const Model & M, int64_t T, const std::vector<float> & x,
                         const std::vector<int32_t> & ids, const std::vector<float> & rw,
                         std::vector<double> & out, std::string & err) {
    const int64_t D = M.n_embd, F = M.n_ff, NA = M.n_as;
    const int64_t KBd = D / QK_ML8, KBf = F / QK_ML8;

    ggml_init_params ip{};
    ip.mem_size   = 64u * 1024u * 1024u;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) { err = "ggml_init failed"; return false; }

    ggml_tensor * tx  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, T);
    ggml_tensor * tid = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kTopK, T);
    ggml_tensor * trw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kTopK, T);
    ggml_tensor * wg  = ggml_new_tensor_3d(ctx, GGML_TYPE_ML8_4, D, F, NA);
    ggml_tensor * cg  = ggml_new_tensor_3d(ctx, GGML_TYPE_F8_E4M3, 16, KBd, NA);
    ggml_tensor * wu  = ggml_new_tensor_3d(ctx, GGML_TYPE_ML8_4, D, F, NA);
    ggml_tensor * cu  = ggml_new_tensor_3d(ctx, GGML_TYPE_F8_E4M3, 16, KBd, NA);
    ggml_tensor * wd  = ggml_new_tensor_3d(ctx, GGML_TYPE_ML8_4, F, D, NA);
    ggml_tensor * cd  = ggml_new_tensor_3d(ctx, GGML_TYPE_F8_E4M3, 16, KBf, NA);
    ggml_tensor * hgu = M.gate.kind() == 1 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, M.a_gu, M.a_gu) : nullptr;
    ggml_tensor * hdn = M.down.kind() == 1 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, M.a_dn, M.a_dn) : nullptr;

    // gate and up read the same rotated input (h_a_gu), as in build_moe_ffn_ml8 (apply_xform before repeat).
    ggml_tensor * xr  = hgu ? ggml_ml8_apply_rotation(ctx, tx, hgu, M.a_gu, M.b_gu) : tx;
    ggml_tensor * up   = ggml_ml8_mul_mat_id(ctx, wu, cu, ggml_repeat_4d(ctx, xr, D, kTopK, T, 1), tid);
    ggml_tensor * gate = ggml_ml8_mul_mat_id(ctx, wg, cg, ggml_repeat_4d(ctx, xr, D, kTopK, T, 1), tid);
    ggml_tensor * sw   = ggml_swiglu_split(ctx, gate, up);
    ggml_tensor * dn_in = hdn ? ggml_ml8_apply_rotation(ctx, sw, hdn, M.a_dn, M.b_dn) : sw;
    ggml_tensor * experts = ggml_ml8_mul_mat_id(ctx, wd, cd, dn_in, tid);
    experts = ggml_mul(ctx, experts, ggml_reshape_3d(ctx, trw, 1, kTopK, T));

    ggml_tensor * acc = ggml_view_2d(ctx, experts, D, T, experts->nb[2], 0);
    for (int64_t i = 1; i < kTopK; i++) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, experts, D, T, experts->nb[2], i * experts->nb[1]));
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, acc);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) { err = "old path: buffer alloc failed"; ggml_free(ctx); return false; }
    ggml_backend_tensor_set(tx,  x.data(),   0, x.size() * sizeof(float));
    ggml_backend_tensor_set(tid, ids.data(), 0, ids.size() * sizeof(int32_t));
    ggml_backend_tensor_set(trw, rw.data(),  0, rw.size() * sizeof(float));
    ggml_backend_tensor_set(wg,  M.gate.blk.data(), 0, M.gate.blk.size() * sizeof(block_ml8_4));
    ggml_backend_tensor_set(cg,  M.gate.lut.data(), 0, M.gate.lut.size());
    ggml_backend_tensor_set(wu,  M.up.blk.data(),   0, M.up.blk.size() * sizeof(block_ml8_4));
    ggml_backend_tensor_set(cu,  M.up.lut.data(),   0, M.up.lut.size());
    ggml_backend_tensor_set(wd,  M.down.blk.data(), 0, M.down.blk.size() * sizeof(block_ml8_4));
    ggml_backend_tensor_set(cd,  M.down.lut.data(), 0, M.down.lut.size());
    if (hgu) ggml_backend_tensor_set(hgu, M.gate.ha.data(), 0, M.gate.ha.size() * sizeof(float));
    if (hdn) ggml_backend_tensor_set(hdn, M.down.ha.data(), 0, M.down.ha.size() * sizeof(float));

    bool ok = false;
    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
        err = "old path: graph compute failed";
    } else {
        std::vector<float> f((size_t) D * (size_t) T);
        ggml_backend_tensor_get(acc, f.data(), 0, f.size() * sizeof(float));
        out.resize(f.size());
        for (size_t i = 0; i < f.size(); i++) out[i] = (double) f[i];
        ok = true;
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

// Tolerance for fused (bf16 activations, one h_a for gate/up) vs old path, NMSE with the old path as
// reference. Set from the measured value; the old path's activation quantisation differs from the
// fused op's, so this is not zero. Printed for every T; exceeding it counts as a failure.
static constexpr double kOldVsFusedNmseTol = 1e-3;

static int g_fail = 0;

static void check_tol(const char * label, double nm, bool bf16_path) {
    const double tol = bf16_path ? 1e-5 : 1e-4;
    const bool pass = std::isfinite(nm) && nm < tol;
    std::printf("  NMSE(HIP vs CPU) [%s] = %.3e  tol %.0e  %s\n", label, nm, tol, pass ? "PASS" : "FAIL");
    if (!pass) g_fail++;
}

int main(int argc, char ** argv) {
    std::string model = kDefaultModel;
    int L = 10;
    int64_t N = 64;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--layer" && i + 1 < argc) {
            L = std::atoi(argv[++i]);
        } else if (a == "--experts" && i + 1 < argc) {
            N = std::atoll(argv[++i]);
        } else if (!a.empty() && a[0] != '-') {
            model = a;
        } else {
            std::fprintf(stderr, "usage: %s [model.gguf] [--layer L] [--experts N]\n", argv[0]);
            return 2;
        }
    }
    if (N < kTopK) {
        std::fprintf(stderr, "--experts must be >= %lld\n", (long long) kTopK);
        return 2;
    }

    std::printf("# test-ml8-moe-real: GGML_OP_ML8_MOE_FFN on real expert weights (NOT model inference)\n");
    std::printf("# model=%s layer=%d experts=%lld top_k=%lld\n", model.c_str(), L, (long long) N, (long long) kTopK);
    std::printf("# activations and routing are SYNTHETIC (no model run)\n");

    GgufFile G;
    if (!open_gguf(model, G)) {
        std::fprintf(stderr, "ABORT: cannot open GGUF %s\n", model.c_str());
        return 2;
    }

    Model M;
    M.layer = L;
    M.n_as  = N;
    std::string err;
    if (!load_role(G, L, "gate", N, M.gate, err) || !load_role(G, L, "up", N, M.up, err) ||
        !load_role(G, L, "down", N, M.down, err)) {
        std::fprintf(stderr, "ABORT: %s\n", err.c_str());
        return 2;
    }
    M.n_embd = M.gate.K;
    M.n_ff   = M.gate.N;
    if (M.up.K != M.n_embd || M.up.N != M.n_ff || M.down.K != M.n_ff || M.down.N != M.n_embd) {
        std::fprintf(stderr, "ABORT: gate/up/down shapes are inconsistent\n");
        return 2;
    }
    if (M.gate.meta[0] != M.up.meta[0] || M.gate.meta[1] != M.up.meta[1] || M.gate.kind() != M.up.kind() ||
        M.gate.ha != M.up.ha) {
        std::fprintf(stderr, "ABORT: gate/up rotation differ; the op takes one h_a for both\n");
        return 2;
    }
    M.a_gu = M.gate.meta[0];
    M.b_gu = M.gate.meta[1];
    M.a_dn = M.down.meta[0];
    M.b_dn = M.down.meta[1];

    M.clamp = read_clamp(G.g, L, M.clamp_src);

    std::printf("tensors:\n");
    std::printf("  gate: %s  [K=%lld N=%lld E=%lld]\n", M.gate.names.c_str(), (long long) M.gate.K, (long long) M.gate.N, (long long) M.gate.E);
    std::printf("  up  : %s\n", M.up.names.c_str());
    std::printf("  down: %s  [K=%lld N=%lld E=%lld]\n", M.down.names.c_str(), (long long) M.down.K, (long long) M.down.N, (long long) M.down.E);
    std::printf("rotation (rotation_meta[3] = kind_id; 1 = kronecker_orth_sylvester, 2 = block_hadamard):\n");
    std::printf("  gate/up: kind=%d a=%d b=%d h_a=%s\n", M.gate.kind(), M.gate.meta[0], M.gate.meta[1], M.gate.has_ha ? "file" : "none");
    std::printf("  down   : kind=%d a=%d b=%d h_a=%s\n", M.down.kind(), M.down.meta[0], M.down.meta[1], M.down.has_ha ? "file" : "none");
    std::printf("swiglu clamp: %.3f  [%s]\n", M.clamp, M.clamp_src.c_str());

    // Pack every role into one arena, 256-B aligned blobs, experts 0..N-1.
    auto pack_role = [&](Role & R, std::vector<int64_t> & off) {
        off.assign((size_t) N, 0);
        const size_t rb = ml8_moe_v1_role_bytes((int) R.K, (int) R.N);
        std::vector<uint8_t> blob(rb);
        for (int64_t e = 0; e < N; e++) {
            M.arena.resize((M.arena.size() + 255) & ~(size_t) 255, 0);
            off[(size_t) e] = (int64_t) M.arena.size();
            ml8_moe_v1_pack(R.blk.data() + (size_t) e * R.N * R.KB, R.lut.data() + (size_t) e * R.KB * 16,
                            (int) R.K, (int) R.N, blob.data());
            M.arena.insert(M.arena.end(), blob.begin(), blob.end());
        }
    };
    pack_role(M.gate, M.off_g);
    pack_role(M.up,   M.off_u);
    pack_role(M.down, M.off_d);
    std::printf("arena: %.1f MB (%lld experts x 3 roles, moe_v1)\n",
                M.arena.size() / 1e6, (long long) N);

    // Backends: CPU always; HIP/GPU when a device is visible.
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) { std::fprintf(stderr, "ABORT: ggml_backend_cpu_init\n"); return 2; }
    ggml_backend_cpu_set_n_threads(cpu, (int) std::max(1u, std::thread::hardware_concurrency()));

    ggml_backend_t gpu = nullptr;
    ggml_backend_dev_t gdev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (gdev) {
        gpu = ggml_backend_dev_init(gdev, nullptr);
        std::printf("HIP device: %s (%s)\n", ggml_backend_dev_name(gdev), ggml_backend_dev_description(gdev));
        if (!gpu) { std::printf("  ggml_backend_dev_init failed\n"); g_fail++; }
    } else {
        std::printf("HIP device: none visible (CPU only; set HIP_VISIBLE_DEVICES)\n");
    }

    // Sweep.
    const int64_t Ts[] = { 1, 4, 64, 512 };
    const uint64_t seed = 20260714ull;
    for (int64_t T : Ts) {
        std::vector<float>   x;
        std::vector<int32_t> ids;
        std::vector<float>   rw;
        x = make_x(T, M.n_embd, seed);
        make_routing(T, N, seed, ids, rw);

        const bool auto_bf16 = ml8_moe_pick_bf16_act(0, T * kTopK, N);
        std::printf("\n## T=%lld  S=T*top_k=%lld  auto path: %s\n", (long long) T, (long long) (T * kTopK),
                    auto_bf16 ? "bf16" : "fp8");

        const std::vector<double> ideal = ideal_ref(M, T, x, ids, rw);
        if (!all_finite(ideal)) { std::printf("  [FAIL] ideal reference not finite\n"); g_fail++; }

        std::vector<double> C, Gh;
        if (!run_op(cpu, M, T, x, ids, rw, 0, C, err)) {
            std::printf("  [FAIL] CPU op: %s\n", err.c_str());
            g_fail++;
            continue;
        }
        std::printf("  rel-Frob(CPU vs IDEAL) [%s, info] = %.3e\n", auto_bf16 ? "bf16" : "fp8", rel_frob(C, ideal));

        // Old (unfused ml8_mul_mat_id chain) vs fused (GGML_OP_ML8_MOE_FFN), both on CPU, same weights,
        // clamp 0 (qwen4exp). Reference = old path. Info + tolerance check; see kOldVsFusedNmseTol.
        {
            std::vector<double> Old, Fused0;
            if (!run_old_path(cpu, M, T, x, ids, rw, Old, err)) {
                std::printf("  [FAIL] %s\n", err.c_str());
                g_fail++;
            } else if (!run_op(cpu, M, T, x, ids, rw, 0, Fused0, err, 0.0f)) {
                std::printf("  [FAIL] fused CPU (clamp 0): %s\n", err.c_str());
                g_fail++;
            } else {
                const double nm = nmse(Fused0, Old);
                const bool pass = std::isfinite(nm) && nm < kOldVsFusedNmseTol;
                std::printf("  NMSE(fused vs old path, CPU) [%s] = %.3e  tol %.0e  %s\n",
                            auto_bf16 ? "bf16 auto" : "fp8 auto", nm, kOldVsFusedNmseTol, pass ? "PASS" : "FAIL");
                if (!pass) g_fail++;
            }
        }

        if (gpu) {
            if (!run_op(gpu, M, T, x, ids, rw, 0, Gh, err)) {
                std::printf("  [FAIL] HIP op: %s\n", err.c_str());
                g_fail++;
            } else {
                check_tol(auto_bf16 ? "bf16 auto" : "fp8 auto", nmse(Gh, C), auto_bf16);
                std::printf("  rel-Frob(HIP vs IDEAL) [%s, info] = %.3e\n", auto_bf16 ? "bf16" : "fp8", rel_frob(Gh, ideal));
            }
        }

        if (T == 64) {
            for (int mode : { 1, 2 }) {
                const bool bf = ml8_moe_pick_bf16_act(mode, T * kTopK, N);
                const char * name = bf ? "bf16 forced (act_mode 2)" : "fp8 forced (act_mode 1)";
                std::printf("  -- %s\n", name);
                std::vector<double> Cm, Gm;
                if (!run_op(cpu, M, T, x, ids, rw, mode, Cm, err)) {
                    std::printf("  [FAIL] CPU op: %s\n", err.c_str());
                    g_fail++;
                    continue;
                }
                std::printf("  rel-Frob(CPU vs IDEAL) [%s, info] = %.3e\n", bf ? "bf16" : "fp8", rel_frob(Cm, ideal));
                if (gpu) {
                    if (!run_op(gpu, M, T, x, ids, rw, mode, Gm, err)) {
                        std::printf("  [FAIL] HIP op: %s\n", err.c_str());
                        g_fail++;
                    } else {
                        check_tol(name, nmse(Gm, Cm), bf);
                        std::printf("  rel-Frob(HIP vs IDEAL) [%s, info] = %.3e\n", bf ? "bf16" : "fp8", rel_frob(Gm, ideal));
                    }
                }
            }
        }
    }

    if (gpu) ggml_backend_free(gpu);
    ggml_backend_free(cpu);

    if (g_fail) {
        std::printf("\nML8 MOE REAL FAILED: %d check(s)\n", g_fail);
        return 1;
    }
    std::printf("\nML8 MOE REAL OK\n");
    return 0;
}
