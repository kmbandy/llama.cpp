#include "llama-nvfp4-radiance.h"

#include "llama-impl.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>

// ---- packed-size arithmetic (contract C1, mirrored from D/nvfp4_radiance_layout.h) ----
// off_s = N*K/2; off_g = al256(off_s + (K/16)*N); packed = al256(off_g + 4*N)

namespace {

constexpr size_t al256(size_t x) {
    return (x + 255) & ~(size_t) 255;
}

constexpr bool nvfp4r_shape_ok(int64_t N, int64_t K) {
    return N > 0 && K > 0 && N % 16 == 0 && K % 64 == 0;
}

constexpr size_t nvfp4r_off_s(int64_t N, int64_t K) {
    return (size_t) N * (size_t) K / 2;
}

constexpr size_t nvfp4r_off_g(int64_t N, int64_t K) {
    return al256(nvfp4r_off_s(N, K) + (size_t) (K / 16) * (size_t) N);
}

constexpr size_t nvfp4r_packed_bytes(int64_t N, int64_t K, bool gs) {
    return nvfp4r_shape_ok(N, K) ? al256(nvfp4r_off_g(N, K) + 4 * (gs ? (size_t) 1 : (size_t) N)) : 0;
}

// RDNA4_NVFP4_G_SCALAR unset or non-0: one fp32 G per expert matrix (default on; same flag as nvfp4r_gs_env in nvfp4_radiance_layout.h)
bool nvfp4r_gs_env() {
    static const bool on = [] { const char * e = std::getenv("RDNA4_NVFP4_G_SCALAR"); return !e || e[0] != '0'; }();
    return on;
}

} // namespace

size_t llama_nvfp4_radiance_packed_bytes(int64_t N, int64_t K) {
    return nvfp4r_packed_bytes(N, K, nvfp4r_gs_env());
}

// ---- layout ----

bool llama_nvfp4_radiance_make_layout(int64_t ne0, int64_t ne1, int64_t ne2, llama_nvfp4_radiance_layout & out) {
    out = llama_nvfp4_radiance_layout{};
    if (ne0 <= 0 || ne1 <= 0 || ne2 <= 0) {
        return false;
    }
    const size_t P = llama_nvfp4_radiance_packed_bytes(ne1, ne0);
    if (P == 0) {
        return false;
    }
    out.N      = ne1;
    out.K      = ne0;
    out.E      = ne2;
    out.packed = P;
    out.nb2    = P;   // nb[1] stays the stock row stride; the allocation is sized through nb[3]
    return true;
}

// ---- env / device gate ----

static bool env_on() {
    static const bool on = [] {
        const char * e = std::getenv("RDNA4_NVFP4_RADIANCE");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return on;
}

namespace {

using avail_fn_t  = bool (*)(ggml_backend_t);
using repack_fn_t = bool (*)(ggml_backend_t, const void *, void *, int64_t, int64_t, float);

struct dev_fns {
    ggml_backend_t backend = nullptr;
    avail_fn_t     avail   = nullptr;
    repack_fn_t    repack  = nullptr;
};

// One backend instance per device, created on demand and kept for the process lifetime (the loader needs it
// for the repack calls; it is never freed so no CUDA teardown ordering is involved).
std::mutex              g_mu;
std::map<ggml_backend_dev_t, dev_fns> g_devs;

// nullptr unless buft is the default buffer of a CUDA/HIP device whose backend reports radiance support (gfx1201).
bool device_fns_for(ggml_backend_buffer_type_t buft, dev_fns & out) {
    buft = llama_exps_buft_inner(buft);   // IKF_TP=2 expert wrapper (ROCm0_EXPS): the device's default buffer type
    if (buft == nullptr || ggml_backend_buft_is_host(buft)) {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (dev == nullptr || buft != ggml_backend_dev_buffer_type(dev)) {
        return false;   // split / host / other buffer types are not handled
    }
    std::lock_guard<std::mutex> lock(g_mu);
    auto it = g_devs.find(dev);
    if (it == g_devs.end()) {
        dev_fns f;
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        if (reg != nullptr) {
            f.avail  = (avail_fn_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_nvfp4_radiance_available");
            f.repack = (repack_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_nvfp4_radiance_repack");
        }
        if (f.avail != nullptr && f.repack != nullptr) {
            f.backend = ggml_backend_dev_init(dev, nullptr);
            if (f.backend == nullptr || !f.avail(f.backend)) {
                f.avail = nullptr;   // not a gfx1201 device (or no radiance build)
            }
        }
        it = g_devs.emplace(dev, f).first;
    }
    out = it->second;
    return out.backend != nullptr && out.avail != nullptr && out.repack != nullptr;
}

bool name_matches(const char * name) {
    return name != nullptr && (std::strstr(name, "ffn_gate_up_exps") != nullptr ||
                               std::strstr(name, "ffn_down_exps") != nullptr);
}

std::set<const ggml_tensor *> g_loaded;   // tensors already repacked (each physical tensor exactly once)

} // namespace

bool llama_nvfp4_radiance_prepare(ggml_tensor * t, ggml_backend_buffer_type_t buft) {
    if (!env_on() || t == nullptr || t->type != GGML_TYPE_NVFP4 || t->ne[3] != 1) {
        return false;
    }
    const char * name = ggml_get_name(t);
    if (!name_matches(name)) {
        return false;
    }
    llama_nvfp4_radiance_layout L;
    if (!llama_nvfp4_radiance_make_layout(t->ne[0], t->ne[1], t->ne[2], L)) {
        LLAMA_LOG_WARN("%s: NVFP4 radiance: skipping %s: unsupported shape [%lld, %lld, %lld]\n", __func__, name,
                (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2]);
        return false;
    }
    dev_fns f;
    if (!device_fns_for(buft, f)) {
        return false;   // not a gfx1201 device: stock path
    }

    t->flags |= GGML_TENSOR_FLAG_NVFP4_RADIANCE;
    t->nb[2] = L.nb2;
    t->nb[3] = (size_t) L.E * L.nb2;
    LLAMA_LOG_INFO("%s: NVFP4 radiance: %s [%lld, %lld, %lld] N=%lld K=%lld packed=%zu stride=%zu\n", __func__, name,
            (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) L.N, (long long) L.K,
            L.packed, L.nb2);
    return true;
}

bool llama_nvfp4_radiance_claimed(const ggml_tensor * t) {
    return t != nullptr && (t->flags & GGML_TENSOR_FLAG_NVFP4_RADIANCE) != 0;
}

size_t llama_nvfp4_radiance_stock_nbytes(const ggml_tensor * t) {
    return (size_t) t->ne[2] * (size_t) t->ne[1] * (size_t) ggml_row_size(GGML_TYPE_NVFP4, t->ne[0]);
}

bool llama_nvfp4_radiance_load(ggml_tensor * t,
                               const llama_nvfp4_radiance_reader & read_range,
                               const llama_nvfp4_radiance_scale_reader & read_scale) {
    if (!llama_nvfp4_radiance_claimed(t) || t->buffer == nullptr || t->data == nullptr) {
        return false;
    }
    {
        std::lock_guard<std::mutex> lock(g_mu);
        if (!g_loaded.insert(t).second) {
            LLAMA_LOG_ERROR("%s: NVFP4 radiance: tensor %s repacked twice\n", __func__, ggml_get_name(t));
            return false;
        }
    }
    llama_nvfp4_radiance_layout L;
    if (!llama_nvfp4_radiance_make_layout(t->ne[0], t->ne[1], t->ne[2], L)) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
    dev_fns f;
    if (!device_fns_for(buft, f)) {
        return false;
    }

    std::vector<float> scale2((size_t) L.E);
    if (!read_scale(scale2.data(), L.E)) {
        return false;
    }

    const size_t rs        = (size_t) ggml_row_size(GGML_TYPE_NVFP4, L.K);
    const size_t stock_mat = (size_t) L.N * rs;   // stock bytes of one expert matrix
    ggml_backend_buffer_t stage = ggml_backend_buft_alloc_buffer(buft, stock_mat);
    if (stage == nullptr) {
        return false;
    }
    ggml_init_params ip = { 2 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * st = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) stock_mat);
    ggml_backend_tensor_alloc(stage, st, ggml_backend_buffer_get_base(stage));

    std::vector<uint8_t> host(stock_mat);
    bool ok = true;
    uint8_t * base = (uint8_t *) t->data;
    for (int64_t e = 0; e < L.E && ok; ++e) {
        const size_t src_off = (size_t) e * stock_mat;
        const void * src = read_range(src_off, stock_mat, host.data());
        if (src == nullptr) {
            ok = false;
            break;
        }
        ggml_backend_tensor_set(st, src, 0, stock_mat);
        uint8_t * dst = base + (size_t) e * L.nb2;
        ok = f.repack(f.backend, ggml_backend_buffer_get_base(stage), dst, L.N, L.K, scale2[(size_t) e]);
        ggml_backend_synchronize(f.backend);
    }
    ggml_free(ctx);
    ggml_backend_buffer_free(stage);
    return ok;
}

// ---- CPU self-test: size/stride arithmetic for the Inkling expert shapes ----

int llama_nvfp4_radiance_selftest(bool verbose) {
    int fails = 0;
    // Expected sizes follow the env-selected G layout (RDNA4_NVFP4_G_SCALAR: one fp32 per matrix, then 256-B alignment).
    const bool gs_ = nvfp4r_gs_env();
    const long long SELF_GU_P = gs_ ? 2986240LL : 2995200LL;
    const long long SELF_DN_P = gs_ ? 1493248LL : 1502208LL;
    auto check = [&](bool ok, const char * what, long long got, long long want) {
        if (!ok) {
            ++fails;
        }
        if (verbose) {
            std::printf("%s %-58s got=%lld want=%lld\n", ok ? "PASS" : "FAIL", what, got, want);
        }
    };

    // 1) packed bytes, expanded by hand (plan 2.2):
    //    gate_up N=2304 K=2304: off_s=2654208 off_g=2985984 P=2995200 (stock 2985984 + 4N)
    //    down    N=2304 K=1152: off_s=1327104 off_g=1492992 P=1502208 (stock 1492992 + 4N)
    check(llama_nvfp4_radiance_packed_bytes(2304, 2304) == SELF_GU_P, "packed(N=2304,K=2304) gate_up expert",
          (long long) llama_nvfp4_radiance_packed_bytes(2304, 2304), SELF_GU_P);
    check(llama_nvfp4_radiance_packed_bytes(2304, 1152) == SELF_DN_P, "packed(N=2304,K=1152) down expert",
          (long long) llama_nvfp4_radiance_packed_bytes(2304, 1152), SELF_DN_P);
    check(llama_nvfp4_radiance_packed_bytes(16, 64) == 1024, "packed(N=16,K=64) minimal shape",
          (long long) llama_nvfp4_radiance_packed_bytes(16, 64), 1024);
    // shape gate: N%16, K%64
    check(llama_nvfp4_radiance_packed_bytes(2304, 2300) == 0, "shape gate rejects K=2300 (K%64)",
          (long long) llama_nvfp4_radiance_packed_bytes(2304, 2300), 0);
    check(llama_nvfp4_radiance_packed_bytes(2300, 2304) == 0, "shape gate rejects N=2300 (N%16)",
          (long long) llama_nvfp4_radiance_packed_bytes(2300, 2304), 0);

    // 2) layouts for Inkling tensors: gate_up ne=[2304, 2304, 128]; down ne=[1152, 2304, 128]
    llama_nvfp4_radiance_layout gu, dn;
    const bool ok_gu = llama_nvfp4_radiance_make_layout(2304, 2304, 128, gu);
    const bool ok_dn = llama_nvfp4_radiance_make_layout(1152, 2304, 128, dn);
    check(ok_gu && ok_dn, "layouts accepted for Inkling gate_up and down", ok_gu && ok_dn, 1);
    check(gu.N == 2304 && gu.K == 2304 && gu.E == 128, "gate_up: N=2304 K=2304 E=128", (long long) gu.N, 2304);
    check(gu.nb2 == SELF_GU_P, "gate_up: nb2 = P", (long long) gu.nb2, SELF_GU_P);
    check(dn.N == 2304 && dn.K == 1152 && dn.E == 128, "down: N=2304 K=1152 E=128", (long long) dn.N, 2304);
    check(dn.nb2 == SELF_DN_P, "down: nb2 = P", (long long) dn.nb2, SELF_DN_P);

    // stock per-expert bytes: row_size(NVFP4, K) = (K/64)*36; packed = stock + 4N tail (padding)
    const long long stock_gu = 2304LL * (long long) ggml_row_size(GGML_TYPE_NVFP4, 2304);   // 2304 * 1296
    const long long stock_dn = 2304LL * (long long) ggml_row_size(GGML_TYPE_NVFP4, 1152);   // 2304 * 648
    check(stock_gu == 2985984 && (long long) gu.nb2 == stock_gu + (gs_ ? 256 : 4 * 2304),
          "gate_up stride = stock + 4N tail", (long long) gu.nb2, stock_gu + (gs_ ? 256 : 4 * 2304));
    check(stock_dn == 1492992 && (long long) dn.nb2 == stock_dn + (gs_ ? 256 : 4 * 2304),
          "down stride = stock + 4N tail", (long long) dn.nb2, stock_dn + (gs_ ? 256 : 4 * 2304));

    // 3) apply to real ggml tensors (no allocation): flag, strides, allocation bound
    //    The CUDA buffer type reserves max(ggml_nbytes(t), ne[3]*nb[3]) for a flagged tensor (ggml-cuda.cu).
    ggml_init_params ip = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, 2304, 2304, 128);
    const size_t stock_row = t->nb[1];
    t->flags |= GGML_TENSOR_FLAG_NVFP4_RADIANCE;
    t->nb[2] = gu.nb2;
    t->nb[3] = (size_t) gu.E * gu.nb2;
    check((t->flags & GGML_TENSOR_FLAG_NVFP4_RADIANCE) != 0, "applied gate_up: flag set",
          (t->flags & GGML_TENSOR_FLAG_NVFP4_RADIANCE) != 0, 1);
    check(t->nb[2] == SELF_GU_P && t->nb[1] == stock_row && stock_row == 1296,
          "applied gate_up: nb[2]=P, nb[1] stock row (1296)", (long long) t->nb[2], SELF_GU_P);
    check(t->nb[3] == 383385600, "applied gate_up: nb[3] = E*P = 383385600", (long long) t->nb[3], 383385600);
    const long long alloc_bound = std::max<long long>((long long) ggml_nbytes(t), (long long) t->ne[3] * (long long) t->nb[3]);
    const long long end_last = 128LL * SELF_GU_P;   // last expert's end (exclusive)
    check(alloc_bound >= end_last, "applied gate_up: CUDA alloc bound covers last expert", alloc_bound, end_last);
    check(llama_nvfp4_radiance_stock_nbytes(t) == 128LL * 2304 * 1296, "stock nbytes of gate_up = 128*2304*1296",
          (long long) llama_nvfp4_radiance_stock_nbytes(t), 128LL * 2304 * 1296);
    ggml_free(ctx);
    return fails;
}
