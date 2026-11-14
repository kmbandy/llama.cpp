#include "llama-ml8-moe-arena.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-ml8.h"
#include "ml8-moe-layout.h"

#include <cstdlib>
#include <cstring>
#include <vector>

static bool arena_env_disabled() {
    const char * e = std::getenv("LLAMA_ML8_MOE_FUSED");
    return e != nullptr && e[0] == '0';
}

bool llama_ml8_moe_fused_enabled(ggml_backend_buffer_type_t buft) {
    if (arena_env_disabled() || buft == nullptr) {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (dev == nullptr || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
        return false;
    }

    // Probe the device with a minimal no-alloc op node. A backend without the op (today: HIP/CUDA)
    // would fall back to the CPU for that node, and the arena lives in device memory, so the probe
    // must say no for those devices.
    ggml_init_params ip{};
    ip.mem_size   = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) {
        return false;
    }
    ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 1);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, 1);
    ggml_tensor * rw  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 1);
    ggml_tensor * ar  = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, 256);
    ggml_tensor * og  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
    ggml_tensor * ou  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
    ggml_tensor * od  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);
    ggml_tensor * y   = ggml_ml8_moe_ffn(ctx, x, ids, rw, ar, og, ou, od, nullptr, nullptr,
                                         128, 128, 1, 1, 0.0f, 0, 0, 0, 0);
    const bool ok = ggml_backend_dev_supports_op(dev, y);
    ggml_free(ctx);
    return ok;
}

namespace {

// One routed-expert role (gate, up or down) as read from the loaded layer.
struct role_src {
    ggml_tensor *            w    = nullptr;   // ML8_4 [K, N, E], resident
    ggml_tensor *            cent = nullptr;   // F8_E4M3 [16, K/64, E]
    ggml_tensor *            ha   = nullptr;   // F32 [a, a] (kron) or nullptr
    ggml_tensor *            meta = nullptr;   // I32 [4]: a, b, in_features, kind
    int64_t                  K = 0, N = 0;
    int32_t                  m[4] = { 0, 0, 0, 0 };
    std::vector<uint8_t>     lut;              // host copy of cent: [E][K/64][16]
    std::vector<float>       ha_host;          // host copy of ha
};

// Reads and validates one role. On failure `why` names the reason and the layer stays unfused.
bool read_role(role_src & r, int64_t n_as, const char ** why) {
    if (!r.w || r.w->type != GGML_TYPE_ML8_4 || !r.w->buffer) {
        *why = "expert weight is not a resident ML8_4 tensor";
        return false;
    }
    if (!r.cent || r.cent->type != GGML_TYPE_F8_E4M3 || !r.cent->buffer) {
        *why = "centroid sidecar missing or not F8_E4M3";
        return false;
    }
    if (!r.meta || r.meta->type != GGML_TYPE_I32 || r.meta->ne[0] != 4 || !r.meta->buffer) {
        *why = "rotation_meta missing";
        return false;
    }
    if (r.w->ne[2] != n_as || r.w->ne[3] != 1) {
        *why = "unexpected expert count";
        return false;
    }
    r.K = r.w->ne[0];
    r.N = r.w->ne[1];
    if (r.K % QK_ML8 != 0 || r.N % 16 != 0) {
        *why = "K/N not a multiple of 64/16";
        return false;
    }
    const int64_t KB = r.K / QK_ML8;
    if (r.cent->ne[0] != 16 || r.cent->ne[1] != KB || r.cent->ne[2] != n_as) {
        *why = "centroid sidecar shape mismatch";
        return false;
    }
    const size_t exp_bytes = (size_t) r.N * (size_t) KB * sizeof(block_ml8_4);
    if (ggml_nbytes(r.w) != exp_bytes * (size_t) n_as) {
        *why = "expert tensor byte size does not match block_ml8_4 layout";
        return false;
    }

    r.lut.resize(ggml_nbytes(r.cent));
    ggml_backend_tensor_get(r.cent, r.lut.data(), 0, r.lut.size());
    ggml_backend_tensor_get(r.meta, r.m, 0, sizeof(r.m));

    // The old path applies no rotation for block-hadamard experts (h_a == nullptr skips it), so the
    // fused op would not match it. Keep those layers unfused rather than change their numerics.
    if (r.m[3] != 1) {
        *why = "rotation kind is not kronecker (block-hadamard experts stay on the unfused path)";
        return false;
    }
    if (r.ha == nullptr || r.ha->type != GGML_TYPE_F32 || r.ha->ne[0] != r.m[0] || r.ha->ne[1] != r.m[0]) {
        *why = "rotation_h_a missing or not F32 [a, a]";
        return false;
    }
    if ((int64_t) r.m[0] * r.m[1] != r.K || r.m[2] != r.K) {
        *why = "rotation_meta a*b or in_features does not match K";
        return false;
    }
    r.ha_host.resize(ggml_nelements(r.ha));
    ggml_backend_tensor_get(r.ha, r.ha_host.data(), 0, ggml_nbytes(r.ha));
    return true;
}

constexpr size_t kBlobAlign = 256;

size_t align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

// Builds the moe_v1 arena for one layer. Returns false (leaving the layer unfused) on any mismatch.
bool build_layer(llama_model & model, uint32_t il, ggml_backend_buffer_type_t buft, const char ** why) {
    llama_layer & L = model.layers[il];
    if (L.ffn_gate_exps_awq_scale || L.ffn_up_exps_awq_scale || L.ffn_down_exps_awq_scale) {
        *why = "AWQ scale present (the fused op has no AWQ input)";
        return false;
    }

    const int64_t n_as = L.ffn_gate_exps ? L.ffn_gate_exps->ne[2] : 0;

    role_src g, u, d;
    g.w = L.ffn_gate_exps; g.cent = L.ffn_gate_exps_centroids; g.ha = L.ffn_gate_exps_rotation_h_a; g.meta = L.ffn_gate_exps_rotation_meta;
    u.w = L.ffn_up_exps;   u.cent = L.ffn_up_exps_centroids;   u.ha = L.ffn_up_exps_rotation_h_a;   u.meta = L.ffn_up_exps_rotation_meta;
    d.w = L.ffn_down_exps; d.cent = L.ffn_down_exps_centroids; d.ha = L.ffn_down_exps_rotation_h_a; d.meta = L.ffn_down_exps_rotation_meta;

    if (!read_role(g, n_as, why) || !read_role(u, n_as, why) || !read_role(d, n_as, why)) {
        return false;
    }

    // gate/up: [n_embd -> n_ff]; down: [n_ff -> n_embd]
    const int64_t n_embd = g.K;
    const int64_t n_ff   = g.N;
    if (u.K != n_embd || u.N != n_ff || d.K != n_ff || d.N != n_embd) {
        *why = "gate/up/down shapes are inconsistent";
        return false;
    }
    if (n_embd % 128 != 0 || n_ff % 128 != 0) {
        *why = "n_embd / n_ff not a multiple of 128 (fused op requirement)";
        return false;
    }
    // The fused op takes ONE h_a for gate and up, so they must be identical (checked bytewise).
    if (g.m[0] != u.m[0] || g.m[1] != u.m[1] || g.m[3] != u.m[3] || g.ha_host != u.ha_host) {
        *why = "gate and up rotations differ (fused op takes one h_a for both)";
        return false;
    }

    // Arena layout: [gate region][up region][down region], each expert blob 256-B aligned.
    const size_t rb_g = ml8_moe_v1_role_bytes((int) g.K, (int) g.N);
    const size_t rb_u = ml8_moe_v1_role_bytes((int) u.K, (int) u.N);
    const size_t rb_d = ml8_moe_v1_role_bytes((int) d.K, (int) d.N);
    const size_t st_g = align_up(rb_g, kBlobAlign);
    const size_t st_u = align_up(rb_u, kBlobAlign);
    const size_t st_d = align_up(rb_d, kBlobAlign);
    const size_t base_u = (size_t) n_as * st_g;
    const size_t base_d = base_u + (size_t) n_as * st_u;
    const size_t total  = base_d + (size_t) n_as * st_d;

    std::vector<int64_t> off_g_h((size_t) n_as), off_u_h((size_t) n_as), off_d_h((size_t) n_as);
    for (int64_t e = 0; e < n_as; e++) {
        off_g_h[e] = (int64_t) (e * st_g);
        off_u_h[e] = (int64_t) (base_u + e * st_u);
        off_d_h[e] = (int64_t) (base_d + e * st_d);
    }

    ggml_init_params ip{};
    ip.mem_size   = ggml_tensor_overhead() * 8 + ggml_graph_overhead();
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) {
        *why = "ggml_init failed";
        return false;
    }
    ggml_tensor * arena = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) total);
    ggml_tensor * og    = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_as);
    ggml_tensor * ou    = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_as);
    ggml_tensor * od    = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_as);
    ggml_set_name(arena, "ml8_moe_v1_arena");

    // Same device as the expert weights: one buffer holds the arena and its three offset tables.
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (buf == nullptr) {
        ggml_free(ctx);
        *why = "device allocation for the arena failed";
        return false;
    }
    ggml_backend_tensor_set(og, off_g_h.data(), 0, off_g_h.size() * sizeof(int64_t));
    ggml_backend_tensor_set(ou, off_u_h.data(), 0, off_u_h.size() * sizeof(int64_t));
    ggml_backend_tensor_set(od, off_d_h.data(), 0, off_d_h.size() * sizeof(int64_t));

    // Pack one expert at a time: read its ML8_4 blocks, pack with its LUT, upload its blob.
    auto pack_role = [&](const role_src & r, size_t rb, const std::vector<int64_t> & offs) {
        const int64_t KB = r.K / QK_ML8;
        const size_t exp_bytes = (size_t) r.N * (size_t) KB * sizeof(block_ml8_4);
        std::vector<block_ml8_4> src((size_t) r.N * (size_t) KB);
        std::vector<uint8_t>     blob(rb);
        for (int64_t e = 0; e < n_as; e++) {
            ggml_backend_tensor_get(r.w, src.data(), (size_t) e * exp_bytes, exp_bytes);
            ml8_moe_v1_pack(src.data(), r.lut.data() + (size_t) e * (size_t) KB * 16,
                            (int) r.K, (int) r.N, blob.data());
            ggml_backend_tensor_set(arena, blob.data(), (size_t) offs[e], rb);
        }
    };
    pack_role(g, rb_g, off_g_h);
    pack_role(u, rb_u, off_u_h);
    pack_role(d, rb_d, off_d_h);

    llama_ml8_moe_v1 & out = L.ml8_moe_v1;
    out.arena    = arena;
    out.off_gate = og;
    out.off_up   = ou;
    out.off_down = od;
    out.n_embd   = (int32_t) n_embd;
    out.n_ff     = (int32_t) n_ff;
    out.n_expert = (int32_t) n_as;
    out.rot_a_gu = g.m[0];
    out.rot_b_gu = g.m[1];
    out.rot_a_dn = d.m[0];
    out.rot_b_dn = d.m[1];

    // The model owns the arena for its whole lifetime (freed in ~llama_model).
    model.ml8_moe_ctxs.push_back(ctx);
    model.ml8_moe_bufs.push_back(buf);
    return true;
}

} // namespace

void llama_model_build_ml8_moe_arenas(llama_model & model) {
    if (model.arch != LLM_ARCH_QWEN4EXP) {
        return;
    }

    // Device type comes from the first ML8_4 expert tensor; all layers of one model share it here.
    ggml_backend_buffer_type_t buft = nullptr;
    for (const auto & L : model.layers) {
        if (L.ffn_gate_exps && L.ffn_gate_exps->type == GGML_TYPE_ML8_4 && L.ffn_gate_exps->buffer) {
            buft = ggml_backend_buffer_get_type(L.ffn_gate_exps->buffer);
            break;
        }
    }
    if (buft == nullptr || !llama_ml8_moe_fused_enabled(buft)) {
        return;
    }

    int n_built = 0;
    for (uint32_t il = 0; il < model.layers.size(); il++) {
        const auto & L = model.layers[il];
        if (!L.ffn_gate_exps || L.ffn_gate_exps->type != GGML_TYPE_ML8_4) {
            continue; // not an ML8_4 MoE layer (dense, non-ml8, or routed experts external)
        }
        const char * why = nullptr;
        if (build_layer(model, il, buft, &why)) {
            n_built++;
        } else {
            LLAMA_LOG_INFO("%s: layer %u keeps the unfused ml8 MoE path: %s\n", __func__, il, why);
        }
    }
    if (n_built > 0) {
        LLAMA_LOG_INFO("%s: ml8 moe_v1 fused arenas built for %d layer(s) (LLAMA_ML8_MOE_FUSED)\n", __func__, n_built);
    }
}
