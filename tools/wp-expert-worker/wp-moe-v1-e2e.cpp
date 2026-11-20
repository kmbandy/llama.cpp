// wp-moe-v1-e2e: end-to-end correctness check for the weight-pager moe_v1 path.
//
// Sends synthetic expert-dispatch requests to a running llama-wp-expert-worker that serves
// moe_v1 shards, and compares the returned partials against GGML_OP_ML8_MOE_FFN computed on
// the CPU backend. The reference experts are read straight from the ORIGINAL ML8 GGUF
// (per-expert blocks + centroids + rotation), packed in-process with ml8_moe_v1_pack. A pass
// therefore proves: paged slot bytes == resident packed bytes, through the wire and the
// worker's compute_batch_moe_v1 arm (tools/wp-expert-worker/wp-expert-worker.cpp).
//
// Usage:
//   llama-wp-moe-v1-e2e --worker HOST:PORT --layer L --model GGUF
//       [--cases default|T1,T2,...] [--seed N] [--pool N]
//   llama-wp-moe-v1-e2e --worker HOST:PORT --layer L --model GGUF --pages-check
//       [--pages-tokens N] [--park-pid PID] [--park-wait-ms MS]
//
//   --worker   the worker's --listen address (the worker speaks first with HELLO)
//   --model    original ML8 GGUF (required). top_k is read from its expert_used_count key.
//   --layer    layer L; must be served by the worker (checked against the HELLO coverage)
//   --cases    "default" = T in {1,4,24,64,512}, or a comma list of token counts
//   --seed     RNG seed for activations, routing, weights, and the expert pool (default 20260714)
//   --pool     max experts in the request pool, sampled from the owned set (default 64)
//
// WIRE DTYPE: this tool encodes requests with pipe_encode_expert_dispatch_req(), which reads
// WP_EXPERT_WIRE from ITS OWN environment. Run it with the same WP_EXPERT_WIRE as the worker
// (f32 default, or bf16). q8_0 and ml8_4 are rejected. For bf16 the reference is computed on
// activations rounded to bf16 exactly as the wire does (RNE, ggml_fp32_to_bf16_row).
//
// REFERENCE MODE: the worker never calls ggml_ml8_moe_ffn_set_act_mode, so it runs the auto
// rule ml8_moe_pick_bf16_act(0, S = T*top_k, n_as), where n_as is the number of assignments
// plus one if any token has fewer than top_k nonzero weights (dummy pad expert). This tool
// computes the same n_as and the same rule, then FORCES that mode on the CPU reference
// (act_mode 2 = bf16, 1 = fp8) and reports it. Every request here gives each token exactly
// top_k distinct experts, so no pad is ever used.
//
// Checks per case (T in the request, S = T*top_k):
//   NMSE = sum((worker - ref)^2) / sum(ref^2) < 1e-5 for bf16 mode, < 1e-4 for fp8 mode.
//   Also reports max abs error. Shape mismatch, non-finite values, or a worker PIPE_ERROR fail.
//   Output exit code: 0 all PASS, 1 any FAIL, 2 setup error (bad args, GGUF, connect).
//
// --pages-check (paging identity): sends the SAME request three times on one connection.
//   pass 1 : cold if the worker was just started (the first request pages the experts in);
//   pass 2 : warm (already resident);
//   pass 3 : only if --park-pid is given. The tool sends SIGUSR1 (park: VRAM freed, residency
//            snapshot written to the worker's park file) to PID, waits --park-wait-ms, then
//            sends the request. A DISPATCH frame auto-unparks the worker and the experts
//            are re-paged from the shards before the reply.
//   Asserts all passes are bitwise identical to each other (pass 1 == pass 2 == pass 3) and
//   each passes the NMSE gate against the CPU reference. The tool cannot see the worker's
//   residency state itself. The orchestrator should confirm cold/warm/re-page from the
//   worker stderr ("park control armed", "SIGUSR1 received: park", "SIGUSR2 received: unpark").
//
// Reference loader and packing are duplicated from tests/test-ml8-moe-real.cpp, with
// per-expert reads (the test packs experts 0..N-1 only). Keep them in sync if either changes.

#include "pipe-protocol.h"
#include "pipe-transport.h"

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
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <sys/types.h>
#include <unistd.h>

namespace {

int64_t kTopK = 0;   // experts per token, read from the GGUF (set in main before any request)
const std::vector<int64_t> kDefaultCases = { 1, 4, 24, 64, 512 };

struct Args {
    std::string host;
    int         port = 0;
    std::string model;
    int32_t     layer = -1;
    std::vector<int64_t> cases;
    uint64_t    seed = 20260714ull;
    int64_t     pool = 64;
    bool        pages_check = false;
    int64_t     pages_tokens = 4;
    int         park_pid = 0;
    int         park_wait_ms = 3000;
};

int g_fail = 0;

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

bool open_gguf(const std::string & path, GgufFile & G) {
    gguf_init_params p{};
    p.no_alloc = true;
    p.ctx      = nullptr;
    G.g = gguf_init_from_file(path.c_str(), p);
    if (!G.g) return false;
    G.f = fopen(path.c_str(), "rb");
    if (!G.f) return false;
    G.data_off = (int64_t) gguf_get_data_offset(G.g);
    return true;
}

bool read_at(GgufFile & G, int64_t tid, size_t rel, void * dst, size_t n) {
    const int64_t off = G.data_off + (int64_t) gguf_get_tensor_offset(G.g, tid) + (int64_t) rel;
    if (fseeko(G.f, (off_t) off, SEEK_SET) != 0) return false;
    return fread(dst, 1, n, G.f) == n;
}

int64_t find_first(const gguf_context * g, const std::vector<std::string> & cands, std::string & used) {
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
// Layer description read from the GGUF (no expert data kept in memory)
// ---------------------------------------------------------------------------
struct RoleMeta {
    std::string name;
    std::string names;             // tensor names used (log)
    int64_t     wid = -1;          // ML8_4 expert tensor [K, N, E]
    int64_t     cid = -1;          // F8_E4M3 centroids [16, KB, E]
    int64_t     K = 0, N = 0, KB = 0, E = 0;
    int32_t     meta[4] = { 0, 0, 0, 0 };   // rotation_meta: a_dim, b_dim, in_features, kind_id
    bool        has_ha = false;
    std::vector<float> ha;         // [a][a] row-major, rotation_h_a (kind 1 only)

    int32_t kind() const { return meta[3]; }
};

struct LayerInfo {
    int32_t   layer = -1;
    int64_t   n_embd = 0, n_ff = 0;
    int64_t   a_gu = 0, b_gu = 0, a_dn = 0, b_dn = 0;
    float     clamp = 0.0f;
    std::string clamp_src;
    RoleMeta  gate, up, down;
};

struct RoleExpert {
    std::vector<block_ml8_4> blk;  // [N][KB] raw GGUF ML8_4 blocks, one expert
    std::vector<uint8_t>     lut;  // [KB][16] E4M3 centroid bytes, one expert
};

bool load_role_meta(GgufFile & G, int L, const char * role, RoleMeta & R, std::string & err) {
    R.name = role;
    const std::string base = "blk." + std::to_string(L) + ".ffn_" + role + "_exps";
    std::string used;

    R.wid = find_first(G.g, { base + ".weight" }, used);
    if (R.wid < 0) { err = "missing tensor " + base + ".weight"; return false; }
    if (gguf_get_tensor_type(G.g, R.wid) != GGML_TYPE_ML8_4) { err = used + " is not ML8_4"; return false; }
    const int64_t * ne = gguf_get_tensor_ne(G.g, R.wid);
    R.K = ne[0];
    R.N = ne[1];
    R.E = ne[2];
    if (ne[3] != 1 || R.K % QK_ML8 != 0 || R.N % 16 != 0) { err = used + ": unexpected shape"; return false; }
    R.KB = R.K / QK_ML8;
    R.names = used;
    const size_t per_e = (size_t) R.N * (size_t) R.KB * sizeof(block_ml8_4);
    if (gguf_get_tensor_size(G.g, R.wid) != per_e * (size_t) R.E) { err = used + ": unexpected byte size"; return false; }

    std::string cname;
    R.cid = find_first(G.g, { base + ".weight.centroids", base + ".centroids" }, cname);
    if (R.cid < 0) { err = "missing centroids for " + base; return false; }
    if (gguf_get_tensor_type(G.g, R.cid) != GGML_TYPE_F8_E4M3) { err = cname + " is not F8_E4M3"; return false; }
    const int64_t * cne = gguf_get_tensor_ne(G.g, R.cid);
    if (cne[0] != 16 || cne[1] != R.KB || cne[2] != R.E) { err = cname + ": unexpected shape"; return false; }
    R.names += " + " + cname;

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

// top_k = <arch>.expert_used_count (uint32), the router's experts per token.
int64_t read_top_k(const gguf_context * g) {
    const int64_t ai = gguf_find_key(g, "general.architecture");
    if (ai < 0 || gguf_get_kv_type(g, ai) != GGUF_TYPE_STRING) {
        throw std::runtime_error("GGUF has no general.architecture");
    }
    const std::string key = std::string(gguf_get_val_str(g, ai)) + ".expert_used_count";
    const int64_t ki = gguf_find_key(g, key.c_str());
    if (ki < 0 || gguf_get_kv_type(g, ki) != GGUF_TYPE_UINT32) {
        throw std::runtime_error("GGUF has no uint32 " + key);
    }
    return (int64_t) gguf_get_val_u32(g, ki);
}

float read_clamp(const gguf_context * g, int L, std::string & src) {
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
    src = key + "[" + std::to_string(L) + "] = " + std::to_string(v) + " (from GGUF)";
    return v;
}

void load_layer(GgufFile & G, int32_t L, LayerInfo & M) {
    std::string err;
    if (!load_role_meta(G, L, "gate", M.gate, err) || !load_role_meta(G, L, "up", M.up, err) ||
        !load_role_meta(G, L, "down", M.down, err)) {
        throw std::runtime_error(err);
    }
    M.layer = L;
    M.n_embd = M.gate.K;
    M.n_ff   = M.gate.N;
    if (M.up.K != M.n_embd || M.up.N != M.n_ff || M.down.K != M.n_ff || M.down.N != M.n_embd) {
        throw std::runtime_error("gate/up/down shapes are inconsistent");
    }
    if (M.gate.meta[0] != M.up.meta[0] || M.gate.meta[1] != M.up.meta[1] || M.gate.kind() != M.up.kind() ||
        M.gate.ha != M.up.ha) {
        throw std::runtime_error("gate/up rotation differ; the op takes one h_a for both");
    }
    M.a_gu = M.gate.meta[0];
    M.b_gu = M.gate.meta[1];
    M.a_dn = M.down.meta[0];
    M.b_dn = M.down.meta[1];
    M.clamp = read_clamp(G.g, L, M.clamp_src);
}

void read_expert_role(GgufFile & G, const RoleMeta & R, int32_t e, RoleExpert & out) {
    if (e < 0 || (int64_t) e >= R.E) {
        throw std::runtime_error("expert " + std::to_string(e) + " out of range for " + R.name);
    }
    const size_t per_e = (size_t) R.N * (size_t) R.KB * sizeof(block_ml8_4);
    const size_t per_c = 16 * (size_t) R.KB;
    out.blk.resize((size_t) R.N * (size_t) R.KB);
    out.lut.resize(per_c);
    if (!read_at(G, R.wid, (size_t) e * per_e, out.blk.data(), per_e)) {
        throw std::runtime_error("read failed: expert " + std::to_string(e) + " " + R.name + " blocks");
    }
    if (!read_at(G, R.cid, (size_t) e * per_c, out.lut.data(), per_c)) {
        throw std::runtime_error("read failed: expert " + std::to_string(e) + " " + R.name + " centroids");
    }
}

// ---------------------------------------------------------------------------
// Reference arena: the request's experts packed with ml8_moe_v1_pack, 256-B aligned,
// in assignment order (arena index == worker assignment index == ids value).
// ---------------------------------------------------------------------------
struct RefArena {
    std::vector<uint8_t> bytes;
    std::vector<int64_t> off_g, off_u, off_d;
};

void pack_ref(GgufFile & G, const LayerInfo & M, const std::vector<int32_t> & expert_ids, RefArena & A) {
    A.bytes.clear();
    auto pack_role = [&](const RoleMeta & R, std::vector<int64_t> & off) {
        off.assign(expert_ids.size(), 0);
        std::vector<uint8_t> blob(ml8_moe_v1_role_bytes((int) R.K, (int) R.N));
        for (size_t i = 0; i < expert_ids.size(); i++) {
            RoleExpert ex;
            read_expert_role(G, R, expert_ids[i], ex);
            ml8_moe_v1_pack(ex.blk.data(), ex.lut.data(), (int) R.K, (int) R.N, blob.data());
            A.bytes.resize((A.bytes.size() + 255) & ~(size_t) 255, 0);
            off[i] = (int64_t) A.bytes.size();
            A.bytes.insert(A.bytes.end(), blob.begin(), blob.end());
        }
    };
    pack_role(M.gate, A.off_g);
    pack_role(M.up,   A.off_u);
    pack_role(M.down, A.off_d);
}

// ---------------------------------------------------------------------------
// Synthetic activations (same generator as tests/test-ml8-moe-real.cpp make_x)
// ---------------------------------------------------------------------------
std::vector<float> make_x(int64_t T, int64_t K, uint64_t seed) {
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

// ---------------------------------------------------------------------------
// One request: T tokens, each routed to kTopK distinct experts of the pool.
// Equivalent to ids/route_w [top_k, T]; assignments are per expert with weights[T].
// ---------------------------------------------------------------------------
struct Request {
    int64_t                             T = 0;
    std::vector<float>                  x;            // [T, n_embd] f32, before wire rounding
    std::vector<pipe_expert_assignment> assignments;  // expert_id + weights[T], ascending expert id
    std::vector<int32_t>                expert_ids;   // == assignments[a].expert_id
    std::vector<int32_t>                ids;          // [T, kTopK] assignment index, ascending per token
    std::vector<float>                  rw;           // [T, kTopK] route weight per slot
    int64_t                             n_as = 0;     // number of assignments (no pad: see below)
    bool                                pad = false;  // true if a token has < kTopK nonzero weights
};

Request make_request(int64_t T, int64_t D, const std::vector<int32_t> & pool, uint64_t seed) {
    Request q;
    q.T = T;
    q.x = make_x(T, D, seed);
    const int64_t P = (int64_t) pool.size();

    std::mt19937_64 rr(seed + 77ull * (uint64_t) T);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<std::vector<std::pair<int64_t, float>>> picks((size_t) T);  // (pool index, weight)
    std::vector<uint8_t> used((size_t) P, 0);
    std::vector<int64_t> base((size_t) P);
    for (int64_t i = 0; i < P; i++) base[i] = i;
    for (int64_t t = 0; t < T; t++) {
        std::vector<int64_t> p = base;
        for (int64_t k = 0; k < kTopK; k++) {                 // distinct: partial Fisher-Yates
            std::uniform_int_distribution<int64_t> d(k, P - 1);
            std::swap(p[k], p[d(rr)]);
        }
        std::vector<double> v((size_t) kTopK);
        double sum = 0.0;
        for (int64_t k = 0; k < kTopK; k++) {
            v[k] = 0.1 + 0.9 * u01(rr);
            sum += v[k];
        }
        for (int64_t k = 0; k < kTopK; k++) {
            picks[t].push_back({ p[k], (float) (v[k] / sum) });
            used[p[k]] = 1;
        }
    }

    // Assignments = experts actually routed to, in ascending expert id. The worker's
    // n_as = assignments.size() (+1 only if some token has < kTopK nonzero weights).
    std::vector<int64_t> a_of((size_t) P, -1);
    for (int64_t p = 0; p < P; p++) {
        if (!used[p]) continue;
        a_of[p] = (int64_t) q.expert_ids.size();
        q.expert_ids.push_back(pool[p]);
    }
    q.n_as = (int64_t) q.expert_ids.size();
    q.assignments.resize((size_t) q.n_as);
    for (int64_t a = 0; a < q.n_as; a++) {
        q.assignments[a].expert_id = q.expert_ids[a];
        q.assignments[a].weights.assign((size_t) T, 0.0f);
    }
    q.ids.assign((size_t) T * kTopK, 0);
    q.rw.assign((size_t) T * kTopK, 0.0f);
    for (int64_t t = 0; t < T; t++) {
        std::vector<std::pair<int32_t, float>> slots;
        for (const auto & pw : picks[t]) {
            const int64_t a = a_of[pw.first];
            q.assignments[a].weights[t] = pw.second;
            slots.push_back({ (int32_t) a, pw.second });
        }
        std::sort(slots.begin(), slots.end(),
                  [](const std::pair<int32_t, float> & l, const std::pair<int32_t, float> & r) {
                      return l.first < r.first;
                  });
        if ((int64_t) slots.size() != kTopK) q.pad = true;
        for (int64_t k = 0; k < kTopK; k++) {
            q.ids[(size_t) t * kTopK + k] = slots[k].first;
            q.rw[(size_t) t * kTopK + k]  = slots[k].second;
        }
    }
    return q;
}

// ---------------------------------------------------------------------------
// Reference op on the CPU backend
// ---------------------------------------------------------------------------
bool run_ref_op(ggml_backend_t be, const LayerInfo & M, const RefArena & A, int64_t T,
                const std::vector<float> & x, const std::vector<int32_t> & ids,
                const std::vector<float> & rw, int act_mode, std::vector<float> & out, std::string & err) {
    const int64_t D = M.n_embd, F = M.n_ff, NA = (int64_t) A.off_g.size();
    ggml_init_params ip{};
    ip.mem_size   = 16u * 1024u * 1024u;   // tensor and graph metadata only
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) { err = "ggml_init failed"; return false; }
    ggml_tensor * tx  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, T);
    ggml_tensor * tid = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kTopK, T);
    ggml_tensor * trw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kTopK, T);
    ggml_tensor * ar  = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) A.bytes.size());
    ggml_tensor * pg  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, NA);
    ggml_tensor * pu  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, NA);
    ggml_tensor * pd  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, NA);
    ggml_tensor * hgu = M.gate.kind() == 1 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, M.a_gu, M.a_gu) : nullptr;
    ggml_tensor * hdn = M.down.kind() == 1 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, M.a_dn, M.a_dn) : nullptr;
    ggml_tensor * y = ggml_ml8_moe_ffn(ctx, tx, tid, trw, ar, pg, pu, pd, hgu, hdn,
                                       (int) D, (int) F, (int) NA, (int) kTopK, M.clamp,
                                       (int) M.a_gu, (int) M.b_gu, (int) M.a_dn, (int) M.b_dn);
    if (M.gate.kind() == 2) ggml_set_op_params_i32(y, 10, 2);   // block-hadamard gate/up
    if (M.down.kind() == 2) ggml_set_op_params_i32(y, 11, 2);   // block-hadamard down
    ggml_ml8_moe_ffn_set_act_mode(y, act_mode);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) {
        err = "ggml_backend_alloc_ctx_tensors failed";
        ggml_free(ctx);
        return false;
    }
    ggml_backend_tensor_set(tx,  x.data(),   0, x.size() * sizeof(float));
    ggml_backend_tensor_set(tid, ids.data(), 0, ids.size() * sizeof(int32_t));
    ggml_backend_tensor_set(trw, rw.data(),  0, rw.size() * sizeof(float));
    ggml_backend_tensor_set(ar,  A.bytes.data(), 0, A.bytes.size());
    ggml_backend_tensor_set(pg,  A.off_g.data(), 0, (size_t) NA * sizeof(int64_t));
    ggml_backend_tensor_set(pu,  A.off_u.data(), 0, (size_t) NA * sizeof(int64_t));
    ggml_backend_tensor_set(pd,  A.off_d.data(), 0, (size_t) NA * sizeof(int64_t));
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
            out[i] = f;
        }
        ok = true;
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

// ---------------------------------------------------------------------------
// Wire helpers
// ---------------------------------------------------------------------------
pipe_socket_ptr connect_with_retry(const std::string & host, int port, int attempts) {
    for (int i = 0; i < attempts; ++i) {
        pipe_socket_ptr socket = pipe_socket_t::connect(host.c_str(), port);
        if (socket) {
            return socket;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    throw std::runtime_error("failed to connect to " + host + ":" + std::to_string(port));
}

struct Session {
    pipe_socket_ptr      sock;
    uint64_t             seq = 0;
    pipe_expert_hello    hello;
};

// Worker speaks first with HELLO; the client echoes the worker's identity with role=CLIENT
// (validate_client_hello() requires an exact match), as wp-worker-verify does.
Session connect_worker(const std::string & host, int port) {
    Session s;
    s.sock = connect_with_retry(host, port, 400);
    pipe_frame_type type;
    uint64_t seq_id = 0;
    std::vector<uint8_t> payload;
    if (!pipe_recv_frame(*s.sock, type, seq_id, payload) || type != PIPE_HELLO) {
        throw std::runtime_error("did not receive worker HELLO");
    }
    s.hello = pipe_decode_expert_hello(payload.data(), payload.size());
    pipe_expert_hello client = s.hello;
    client.role = PIPE_EXPERT_ROLE_CLIENT;
    const std::vector<uint8_t> hp = pipe_encode_expert_hello(client);
    if (!pipe_send_frame(*s.sock, PIPE_HELLO, 0, hp.data(), hp.size())) {
        throw std::runtime_error("failed to send client HELLO");
    }
    if (!pipe_recv_frame(*s.sock, type, seq_id, payload) || type != PIPE_EXPERT_HELLO_ACK) {
        throw std::runtime_error("did not receive HELLO ack");
    }
    const pipe_expert_hello_ack ack = pipe_decode_expert_hello_ack(payload.data(), payload.size());
    if (!ack.accepted) {
        throw std::runtime_error("worker rejected HELLO: " + ack.reason);
    }
    return s;
}

// Sends an already-encoded DISPATCH_REQ, returns the decoded partial and the round-trip time.
pipe_expert_partial send_encoded(Session & s, const std::vector<uint8_t> & enc, int32_t n_embd, double & ms) {
    const auto t0 = std::chrono::steady_clock::now();
    s.seq++;
    if (!pipe_send_frame(*s.sock, PIPE_EXPERT_DISPATCH_REQ, s.seq, enc.data(), enc.size())) {
        throw std::runtime_error("send failed");
    }
    pipe_frame_type type;
    uint64_t seq_id = 0;
    std::vector<uint8_t> payload;
    if (!pipe_recv_frame(*s.sock, type, seq_id, payload)) {
        throw std::runtime_error("recv failed (worker closed the connection)");
    }
    ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (type == PIPE_ERROR) {
        const pipe_error err = pipe_decode_error(payload.data(), payload.size());
        throw std::runtime_error("worker PIPE_ERROR code=" + std::to_string(err.code) + ": " + err.msg);
    }
    if (type != PIPE_EXPERT_PARTIAL) {
        throw std::runtime_error("unexpected frame type " + std::to_string((uint32_t) type));
    }
    return pipe_decode_expert_partial(payload.data(), payload.size(), n_embd);
}

// Activations as the wire will carry them: bf16 rounds (RNE, as pipe_expert_wire_pack_matrix),
// f32 is exact.
std::vector<float> wire_round(const std::vector<float> & x, int32_t wire) {
    if (wire != PIPE_HIDDEN_BF16) return x;
    std::vector<ggml_bf16_t> b(x.size());
    ggml_fp32_to_bf16_row(x.data(), b.data(), (int64_t) x.size());
    std::vector<float> o(x.size());
    ggml_bf16_to_fp32_row(b.data(), o.data(), (int64_t) x.size());
    return o;
}

// ---------------------------------------------------------------------------
// Metrics and gating
// ---------------------------------------------------------------------------
struct Metrics {
    double nmse = 0.0;
    double max_abs = 0.0;
    bool   finite = true;
};

Metrics compare(const std::vector<float> & w, const std::vector<float> & r) {
    Metrics m;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < r.size(); i++) {
        if (!std::isfinite(w[i])) m.finite = false;
        const double d = (double) w[i] - (double) r[i];
        num += d * d;
        den += (double) r[i] * (double) r[i];
        m.max_abs = std::max(m.max_abs, std::fabs(d));
    }
    m.nmse = den > 0.0 ? num / den : (num == 0.0 ? 0.0 : INFINITY);
    return m;
}

// Auto-rule for this request as the worker evaluates it (act_mode 0 on the worker).
bool worker_auto_bf16(const Request & q) {
    const int64_t n_as = q.n_as + (q.pad ? 1 : 0);
    return ml8_moe_pick_bf16_act(0, q.T * kTopK, n_as);
}

std::vector<int32_t> owned_experts(const pipe_expert_hello & h, int32_t L) {
    std::set<int32_t> s;
    if (!h.coverage.empty()) {
        for (const auto & p : h.coverage) {
            if (p.first == L) s.insert(p.second);
        }
    } else if (std::find(h.layers.begin(), h.layers.end(), L) != h.layers.end()) {
        for (int32_t e = h.expert_first; e <= h.expert_last; e++) s.insert(e);
    }
    return std::vector<int32_t>(s.begin(), s.end());
}

const char * wire_name(int32_t w) {
    return w == PIPE_HIDDEN_BF16 ? "bf16" : "f32";
}

// ---------------------------------------------------------------------------
// Modes
// ---------------------------------------------------------------------------
int run_cases(const Args & a, Session & s, const LayerInfo & M, GgufFile & G,
              const std::vector<int32_t> & pool, ggml_backend_t cpu, int32_t wire) {
    const int64_t D = M.n_embd;
    for (int64_t T : a.cases) {
        std::string label = "T=" + std::to_string(T);
        try {
            Request q = make_request(T, D, pool, a.seed);
            if (q.pad) throw std::runtime_error("internal: a token has < top_k nonzero weights (pad path)");
            const bool bf = worker_auto_bf16(q);
            const int act_mode = bf ? 2 : 1;
            const float tol = bf ? 1e-5f : 1e-4f;

            RefArena A;
            pack_ref(G, M, q.expert_ids, A);
            const std::vector<float> x_ref = wire_round(q.x, wire);
            std::vector<float> ref;
            std::string err;
            if (!run_ref_op(cpu, M, A, T, x_ref, q.ids, q.rw, act_mode, ref, err)) {
                throw std::runtime_error("CPU reference: " + err);
            }

            pipe_expert_dispatch_req req;
            req.layer = M.layer;
            req.n_tokens = (uint32_t) T;
            req.assignments = q.assignments;
            req.activations = q.x;
            req.swiglu_clamp = M.clamp;
            const std::vector<uint8_t> enc = pipe_encode_expert_dispatch_req(req);
            double ms = 0.0;
            const pipe_expert_partial p = send_encoded(s, enc, (int32_t) D, ms);
            if (p.layer != M.layer || p.n_tokens != (uint32_t) T || p.partial.size() != ref.size()) {
                throw std::runtime_error("shape mismatch: worker layer=" + std::to_string(p.layer) +
                                         " n_tokens=" + std::to_string(p.n_tokens) +
                                         " floats=" + std::to_string(p.partial.size()) +
                                         " vs expected layer=" + std::to_string(M.layer) +
                                         " n_tokens=" + std::to_string(T) +
                                         " floats=" + std::to_string(ref.size()));
            }
            const Metrics m = compare(p.partial, ref);
            const bool pass = m.finite && std::isfinite(m.nmse) && m.nmse < tol;
            std::printf("[%s] %s  S=%-5lld n_as=%-4lld mode=%-4s act_mode=%d wire=%s  "
                        "nmse=%.3e (tol %.0e)  max_abs=%.3e  worker_rtt=%.2fms\n",
                        pass ? "PASS" : "FAIL", label.c_str(), (long long) (T * kTopK),
                        (long long) q.n_as, bf ? "bf16" : "fp8", act_mode, wire_name(wire),
                        m.nmse, tol, m.max_abs, ms);
            if (!m.finite) std::printf("       worker output contains non-finite values\n");
            if (!pass) g_fail++;
        } catch (const std::exception & e) {
            std::printf("[FAIL] %s  %s\n", label.c_str(), e.what());
            g_fail++;
        }
    }
    return g_fail;
}

int run_pages_check(const Args & a, Session & s, const LayerInfo & M, GgufFile & G,
                    const std::vector<int32_t> & pool, ggml_backend_t cpu, int32_t wire) {
    const int64_t T = a.pages_tokens;
    const int64_t D = M.n_embd;
    Request q = make_request(T, D, pool, a.seed);
    if (q.pad) throw std::runtime_error("internal: pad path");
    const bool bf = worker_auto_bf16(q);
    const int act_mode = bf ? 2 : 1;
    const float tol = bf ? 1e-5f : 1e-4f;

    RefArena A;
    pack_ref(G, M, q.expert_ids, A);
    std::vector<float> ref;
    std::string err;
    if (!run_ref_op(cpu, M, A, T, wire_round(q.x, wire), q.ids, q.rw, act_mode, ref, err)) {
        throw std::runtime_error("CPU reference: " + err);
    }
    pipe_expert_dispatch_req req;
    req.layer = M.layer;
    req.n_tokens = (uint32_t) T;
    req.assignments = q.assignments;
    req.activations = q.x;
    req.swiglu_clamp = M.clamp;
    // Encode once: all passes send byte-identical frames.
    const std::vector<uint8_t> enc = pipe_encode_expert_dispatch_req(req);

    std::vector<std::vector<float>> outs;
    const int n_pass = a.park_pid > 0 ? 3 : 2;
    for (int pass = 1; pass <= n_pass; pass++) {
        if (pass == 3) {
            // Eviction: SIGUSR1 parks the worker (frees VRAM, writes the residency snapshot).
            // The next DISPATCH auto-unparks and re-pages the experts before its reply.
            std::printf("pages-check: sending SIGUSR1 to pid %d, waiting %d ms\n", a.park_pid, a.park_wait_ms);
            std::fflush(stdout);
            if (::kill((pid_t) a.park_pid, SIGUSR1) != 0) {
                throw std::runtime_error("kill(SIGUSR1) failed for pid " + std::to_string(a.park_pid));
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(a.park_wait_ms));
        }
        double ms = 0.0;
        const pipe_expert_partial p = send_encoded(s, enc, (int32_t) D, ms);
        if (p.layer != M.layer || p.n_tokens != (uint32_t) T || p.partial.size() != ref.size()) {
            throw std::runtime_error("pages-check pass " + std::to_string(pass) + ": shape mismatch");
        }
        const Metrics m = compare(p.partial, ref);
        const char * what = pass == 1 ? "cold (first request)" : (pass == 2 ? "warm" : "after park+re-page");
        const bool ref_ok = m.finite && std::isfinite(m.nmse) && m.nmse < tol;
        std::printf("pages-check pass %d %-22s rtt=%.2fms  nmse_vs_ref=%.3e (tol %.0e) %s\n",
                    pass, what, ms, m.nmse, tol, ref_ok ? "PASS" : "FAIL");
        if (!ref_ok) g_fail++;
        outs.push_back(p.partial);
    }

    bool identical = true;
    for (size_t i = 1; i < outs.size(); i++) {
        const bool same = outs[i].size() == outs[0].size() &&
                          std::memcmp(outs[i].data(), outs[0].data(), outs[0].size() * sizeof(float)) == 0;
        std::printf("pages-check: pass %zu vs pass 1 bitwise %s\n", i + 1, same ? "IDENTICAL" : "DIFFERENT");
        identical = identical && same;
    }
    if (!identical) g_fail++;
    std::printf("pages-check: %s (T=%lld S=%lld n_as=%lld mode=%s)\n",
                identical ? "PASS" : "FAIL", (long long) T, (long long) (T * kTopK),
                (long long) q.n_as, bf ? "bf16" : "fp8");
    return g_fail;
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------
std::vector<int64_t> parse_cases(const std::string & text) {
    if (text == "default") return kDefaultCases;
    std::vector<int64_t> out;
    size_t start = 0;
    while (start <= text.size()) {
        const size_t comma = text.find(',', start);
        const std::string tok = text.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        if (!tok.empty()) {
            const long long v = std::atoll(tok.c_str());
            if (v <= 0) throw std::invalid_argument("--cases: token counts must be positive");
            out.push_back((int64_t) v);
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    if (out.empty()) throw std::invalid_argument("--cases: empty list");
    return out;
}

void print_usage(const char * argv0) {
    std::fprintf(stderr,
        "usage: %s --worker HOST:PORT --layer L [--model GGUF] [--cases default|T1,T2,...]\n"
        "       [--seed N] [--pool N] [--pages-check [--pages-tokens N] [--park-pid PID]\n"
        "       [--park-wait-ms MS]]\n", argv0);
}

bool parse_args(int argc, char ** argv, Args & a) {
    bool have_worker = false;
    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument(arg + " requires a value");
            return argv[++i];
        };
        if (arg == "--worker") {
            const std::string v = next();
            const size_t colon = v.rfind(':');
            if (colon == std::string::npos) throw std::invalid_argument("--worker expects HOST:PORT");
            a.host = v.substr(0, colon);
            a.port = std::atoi(v.substr(colon + 1).c_str());
            have_worker = true;
        } else if (arg == "--model") {
            a.model = next();
        } else if (arg == "--layer") {
            a.layer = (int32_t) std::atoi(next().c_str());
        } else if (arg == "--cases") {
            a.cases = parse_cases(next());
        } else if (arg == "--seed") {
            a.seed = (uint64_t) std::strtoull(next().c_str(), nullptr, 10);
        } else if (arg == "--pool") {
            a.pool = std::atoll(next().c_str());
        } else if (arg == "--pages-check") {
            a.pages_check = true;
        } else if (arg == "--pages-tokens") {
            a.pages_tokens = std::atoll(next().c_str());
        } else if (arg == "--park-pid") {
            a.park_pid = std::atoi(next().c_str());
        } else if (arg == "--park-wait-ms") {
            a.park_wait_ms = std::atoi(next().c_str());
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return false;
        } else {
            throw std::invalid_argument("unknown option: " + arg);
        }
    }
    if (!have_worker) throw std::invalid_argument("--worker HOST:PORT is required");
    if (a.port <= 0) throw std::invalid_argument("--worker port must be positive");
    if (a.layer < 0) throw std::invalid_argument("--layer L is required");
    if (a.model.empty()) throw std::invalid_argument("--model GGUF is required");
    if (a.cases.empty()) a.cases = kDefaultCases;
    if (a.pages_tokens <= 0) throw std::invalid_argument("--pages-tokens must be positive");
    return true;
}

int run(const Args & a) {
    const int32_t wire = pipe_expert_wire_dtype();
    if (wire != PIPE_HIDDEN_F32 && wire != PIPE_HIDDEN_BF16) {
        throw std::runtime_error("this tool supports WP_EXPERT_WIRE=f32|bf16 only");
    }
    std::printf("# wp-moe-v1-e2e: moe_v1 worker partials vs GGML_OP_ML8_MOE_FFN on CPU (original GGUF experts)\n");
    std::printf("# worker=%s:%d layer=%d model=%s wire=%s seed=%llu pool<=%lld\n", a.host.c_str(), a.port,
                a.layer, a.model.c_str(), wire_name(wire), (unsigned long long) a.seed, (long long) a.pool);

    GgufFile G;
    if (!open_gguf(a.model, G)) throw std::runtime_error("cannot open GGUF " + a.model);
    kTopK = read_top_k(G.g);
    if (a.pool < kTopK) throw std::invalid_argument("--pool must be >= top_k (" + std::to_string(kTopK) + ")");
    LayerInfo M;
    load_layer(G, a.layer, M);
    std::printf("# layer %d: n_embd=%lld n_ff=%lld gate_kind=%d clamp=%.3f (%s)\n", a.layer,
                (long long) M.n_embd, (long long) M.n_ff, M.gate.kind(), M.clamp, M.clamp_src.c_str());

    Session s = connect_worker(a.host, a.port);
    if (s.hello.n_embd != M.n_embd || s.hello.n_ff_exp != M.n_ff) {
        throw std::runtime_error("worker hparams (n_embd=" + std::to_string(s.hello.n_embd) + " n_ff_exp=" +
                                 std::to_string(s.hello.n_ff_exp) + ") differ from the GGUF layer");
    }
    const std::vector<int32_t> owned = owned_experts(s.hello, a.layer);
    if ((int64_t) owned.size() < kTopK) {
        throw std::runtime_error("worker serves " + std::to_string(owned.size()) + " experts of layer " +
                                 std::to_string(a.layer) + "; need >= top_k (" + std::to_string(kTopK) + ")");
    }

    // Request pool: a seeded sample of the owned experts, ascending.
    std::mt19937_64 rp(a.seed ^ (0x9E3779B97F4A7C15ull * (uint64_t) (a.layer + 1)));
    std::vector<int32_t> shuffled = owned;
    std::shuffle(shuffled.begin(), shuffled.end(), rp);
    const size_t n_pool = std::min<size_t>(shuffled.size(), (size_t) a.pool);
    std::vector<int32_t> pool(shuffled.begin(), shuffled.begin() + (ptrdiff_t) n_pool);
    std::sort(pool.begin(), pool.end());
    std::printf("# worker owns %zu experts of layer %d; request pool = %zu experts\n",
                owned.size(), a.layer, pool.size());

    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) throw std::runtime_error("ggml_backend_cpu_init failed");
    ggml_backend_cpu_set_n_threads(cpu, (int) std::max(1u, std::thread::hardware_concurrency()));

    int rc = 0;
    if (a.pages_check) {
        rc = run_pages_check(a, s, M, G, pool, cpu, wire);
    } else {
        rc = run_cases(a, s, M, G, pool, cpu, wire);
    }
    ggml_backend_free(cpu);
    std::printf("\n%s (%d failure%s)\n", g_fail == 0 ? "WP MOE V1 E2E PASS" : "WP MOE V1 E2E FAIL",
                g_fail, g_fail == 1 ? "" : "s");
    (void) rc;
    return g_fail == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char ** argv) {
    Args a;
    try {
        if (!parse_args(argc, argv, a)) return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "wp-moe-v1-e2e error: %s\n", e.what());
        print_usage(argv[0]);
        return 2;
    }
    if (!pipe_transport_init()) {
        std::fprintf(stderr, "wp-moe-v1-e2e error: pipe_transport_init failed\n");
        return 2;
    }
    try {
        return run(a);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "wp-moe-v1-e2e error: %s\n", e.what());
        return 2;
    }
}
