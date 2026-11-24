#include "llama-mxfp4-radiance.h"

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

// ---- packed-size arithmetic (gemm_mxfp4_radiance.h / gemm_mxfp4_radiance.hip) ----
// shape gate: N % 16 == 0, K % 128 == 0
// ws_offset = N*K/2, wref_offset = ws_offset + (K/32)*N, packed = wref_offset + N

static bool shape_ok(int64_t N, int64_t K) {
    return N > 0 && K > 0 && N % 16 == 0 && K % 128 == 0;
}

size_t llama_mxfp4_radiance_packed_bytes(int64_t N, int64_t K) {
    if (!shape_ok(N, K)) {
        return 0;
    }
    const int64_t ws_offset   = N * K / 2;
    const int64_t wref_offset = ws_offset + (K / 32) * N;
    return (size_t) (wref_offset + N);
}

// ---- layout ----

bool llama_mxfp4_radiance_make_layout(int64_t ne0, int64_t ne1, int64_t ne2, bool pair, llama_mxfp4_radiance_layout & out) {
    out = llama_mxfp4_radiance_layout{};
    if (ne0 <= 0 || ne1 <= 0 || ne2 <= 0) {
        return false;
    }
    if (pair && (ne1 % 2 != 0)) {
        return false;
    }
    const int64_t n_mats = pair ? 2 : 1;
    const int64_t N = ne1 / n_mats;
    const int64_t K = ne0;
    const size_t  P = llama_mxfp4_radiance_packed_bytes(N, K);
    if (P == 0) {
        return false;
    }
    out.pair   = pair;
    out.N       = N;
    out.K       = K;
    out.n_mats  = n_mats;
    out.E       = ne2;
    out.packed  = P;
    out.mat_off = pair ? P : 0;

    // the expert's bytes: [matrix 0][matrix 1 at mat_off] ending at `end`. The per-expert stride is the packed
    // footprint. nb[1] stays the stock row stride; the allocation is sized through nb[3] (see the CUDA alloc hook).
    const size_t end = (size_t) (n_mats - 1) * out.mat_off + P;
    out.nb2 = end;
    return true;
}

// ---- env / device gate ----

static bool env_on() {
    static const bool on = [] {
        const char * e = std::getenv("RDNA4_MXFP4_RADIANCE");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return on;
}

namespace {

using avail_fn_t  = bool (*)(ggml_backend_t);
using repack_fn_t = bool (*)(ggml_backend_t, const void *, void *, int64_t, int64_t);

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
            f.avail  = (avail_fn_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_mxfp4_radiance_available");
            f.repack = (repack_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_mxfp4_radiance_repack");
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

bool is_pair_name(const char * name) {
    return std::strstr(name, "ffn_gate_up_exps") != nullptr;
}

std::set<const ggml_tensor *> g_loaded;   // tensors already repacked (each physical tensor exactly once)

} // namespace

bool llama_mxfp4_radiance_prepare(ggml_tensor * t, ggml_backend_buffer_type_t buft) {
    if (!env_on() || t == nullptr || t->type != GGML_TYPE_MXFP4 || t->ne[3] != 1) {
        return false;
    }
    const char * name = ggml_get_name(t);
    if (!name_matches(name)) {
        return false;
    }
    const bool pair = is_pair_name(name);
    llama_mxfp4_radiance_layout L;
    if (!llama_mxfp4_radiance_make_layout(t->ne[0], t->ne[1], t->ne[2], pair, L)) {
        LLAMA_LOG_WARN("%s: MXFP4 radiance: skipping %s: unsupported shape [%lld, %lld, %lld]\n", __func__, name,
                (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2]);
        return false;
    }
    dev_fns f;
    if (!device_fns_for(buft, f)) {
        return false;   // not a gfx1201 device: stock path
    }

    t->flags |= GGML_TENSOR_FLAG_MXFP4_RADIANCE;
    if (pair) {
        t->flags |= GGML_TENSOR_FLAG_MXFP4_RADIANCE_PAIR;
        t->op_params[0] = (int32_t) L.mat_off;
    }
    t->nb[2] = L.nb2;
    t->nb[3] = (size_t) L.E * L.nb2;
    LLAMA_LOG_INFO("%s: MXFP4 radiance: %s [%lld, %lld, %lld] N=%lld K=%lld packed=%zu stride=%zu%s\n", __func__, name,
            (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) L.N, (long long) L.K,
            L.packed, L.nb2, pair ? " (gate;up pair)" : "");
    return true;
}

bool llama_mxfp4_radiance_claimed(const ggml_tensor * t) {
    return t != nullptr && (t->flags & GGML_TENSOR_FLAG_MXFP4_RADIANCE) != 0;
}

size_t llama_mxfp4_radiance_stock_nbytes(const ggml_tensor * t) {
    return (size_t) t->ne[2] * (size_t) t->ne[1] * (size_t) ggml_row_size(GGML_TYPE_MXFP4, t->ne[0]);
}

bool llama_mxfp4_radiance_load(ggml_tensor * t, const llama_mxfp4_radiance_reader & read_range) {
    if (!llama_mxfp4_radiance_claimed(t) || t->buffer == nullptr || t->data == nullptr) {
        return false;
    }
    {
        std::lock_guard<std::mutex> lock(g_mu);
        if (!g_loaded.insert(t).second) {
            LLAMA_LOG_ERROR("%s: MXFP4 radiance: tensor %s repacked twice\n", __func__, ggml_get_name(t));
            return false;
        }
    }
    const bool pair = (t->flags & GGML_TENSOR_FLAG_MXFP4_RADIANCE_PAIR) != 0;
    llama_mxfp4_radiance_layout L;
    if (!llama_mxfp4_radiance_make_layout(t->ne[0], t->ne[1], t->ne[2], pair, L)) {
        return false;
    }
    dev_fns f;
    if (!device_fns_for(ggml_backend_buffer_get_type(t->buffer), f)) {
        return false;
    }

    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
    const size_t rs        = (size_t) ggml_row_size(GGML_TYPE_MXFP4, L.K);
    const size_t stock_mat = (size_t) L.N * rs;   // stock bytes of one matrix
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
        for (int64_t m = 0; m < L.n_mats && ok; ++m) {
            const size_t src_off = (size_t) e * (size_t) t->ne[1] * rs + (size_t) m * stock_mat;
            const void * src = read_range(src_off, stock_mat, host.data());
            if (src == nullptr) {
                ok = false;
                break;
            }
            ggml_backend_tensor_set(st, src, 0, stock_mat);
            uint8_t * dst = base + (size_t) e * L.nb2 + (size_t) m * L.mat_off;
            ok = f.repack(f.backend, ggml_backend_buffer_get_base(stage), dst, L.N, L.K);
            ggml_backend_synchronize(f.backend);
        }
    }
    ggml_free(ctx);
    ggml_backend_buffer_free(stage);
    return ok;
}

// ---- CPU self-test: size/stride arithmetic for the Inkling expert shapes ----

int llama_mxfp4_radiance_selftest(bool verbose) {
    int fails = 0;
    auto check = [&](bool ok, const char * what, long long got, long long want) {
        if (!ok) {
            ++fails;
        }
        if (verbose) {
            std::printf("%s %-58s got=%lld want=%lld\n", ok ? "PASS" : "FAIL", what, got, want);
        }
    };

    // 1) packed bytes, expanded by hand from gemm_mxfp4_radiance.h:
    //    ws_offset = N*K/2; wref_offset = ws_offset + (K/32)*N; packed = wref_offset + N
    //    gate/up: N=1152 K=2304 -> ws=1327104 wref=1327104+72*1152=1410048 packed=1411200
    //    down:    N=2304 K=1152 -> ws=1327104 wref=1327104+36*2304=1410048 packed=1412352
    check(llama_mxfp4_radiance_packed_bytes(1152, 2304) == 1411200, "packed(N=1152,K=2304) gate/up matrix",
          (long long) llama_mxfp4_radiance_packed_bytes(1152, 2304), 1411200);
    check(llama_mxfp4_radiance_packed_bytes(2304, 1152) == 1412352, "packed(N=2304,K=1152) down matrix",
          (long long) llama_mxfp4_radiance_packed_bytes(2304, 1152), 1412352);
    // shape gate: N%16, K%128
    check(llama_mxfp4_radiance_packed_bytes(1152, 2300) == 0, "shape gate rejects K=2300 (K%128)",
          (long long) llama_mxfp4_radiance_packed_bytes(1152, 2300), 0);
    check(llama_mxfp4_radiance_packed_bytes(1150, 2304) == 0, "shape gate rejects N=1150 (N%16)",
          (long long) llama_mxfp4_radiance_packed_bytes(1150, 2304), 0);

    // 2) layouts for Inkling tensors: gate_up ne=[2304, 2304, 128] pair; down ne=[1152, 2304, 128]
    llama_mxfp4_radiance_layout gu, dn;
    const bool ok_gu = llama_mxfp4_radiance_make_layout(2304, 2304, 128, true, gu);
    const bool ok_dn = llama_mxfp4_radiance_make_layout(1152, 2304, 128, false, dn);
    check(ok_gu && ok_dn, "layouts accepted for Inkling gate_up and down", ok_gu && ok_dn, 1);
    check(gu.N == 1152 && gu.K == 2304 && gu.n_mats == 2, "gate_up: N=1152 K=2304 n_mats=2", (long long) gu.N, 1152);
    check(gu.mat_off == 1411200 && gu.nb2 == 2822400, "gate_up: mat_off=P nb2=2P",
          (long long) gu.nb2, 2822400);
    check(dn.N == 2304 && dn.K == 1152 && dn.n_mats == 1, "down: N=2304 K=1152 n_mats=1", (long long) dn.N, 2304);
    check(dn.nb2 == 1412352, "down: nb2=P", (long long) dn.nb2, 1412352);

    // stock per-expert bytes must fit inside the padded per-expert stride (padding is the +N Wref tails)
    const long long stock_gu = 2304LL * (long long) ggml_row_size(GGML_TYPE_MXFP4, 2304);   // 2304 rows * 1224 B
    const long long stock_dn = 2304LL * (long long) ggml_row_size(GGML_TYPE_MXFP4, 1152);   // 2304 rows * 612 B
    check(stock_gu == 2820096 && (long long) gu.nb2 >= stock_gu + 2 * 1152, "gate_up stride = stock + 2*N Wref tails",
          (long long) gu.nb2, stock_gu + 2 * 1152);
    check(stock_dn == 1410048 && (long long) dn.nb2 >= stock_dn + 2304, "down stride = stock + N Wref tail",
          (long long) dn.nb2, stock_dn + 2304);

    // 3) apply to real ggml tensors (no allocation): flags, op_params, strides, allocation bound
    //    The CUDA buffer type reserves max(ggml_nbytes(t), ne[3]*nb[3]) for a flagged tensor (ggml-cuda.cu).
    //    ggml_nbytes uses the stock row stride, so nb[3] = n_expert*nb[2] is what must cover the packed experts.
    ggml_init_params ip = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, 2304, 2304, 128);
    const size_t stock_row = t->nb[1];
    t->flags |= GGML_TENSOR_FLAG_MXFP4_RADIANCE | GGML_TENSOR_FLAG_MXFP4_RADIANCE_PAIR;
    t->op_params[0] = (int32_t) gu.mat_off;
    t->nb[2] = gu.nb2;
    t->nb[3] = (size_t) gu.E * gu.nb2;
    check((t->flags & GGML_TENSOR_FLAG_MXFP4_RADIANCE_PAIR) != 0 && t->op_params[0] == 1411200,
          "applied gate_up: PAIR flag and op_params[0]=mat_off", t->op_params[0], 1411200);
    check(t->nb[2] == 2822400 && t->nb[1] == stock_row, "applied gate_up: nb[2] packed, nb[1] stock", (long long) t->nb[2], 2822400);
    const long long alloc_bound = std::max<long long>((long long) ggml_nbytes(t), (long long) t->ne[3] * (long long) t->nb[3]);
    const long long end_last = 127LL * 2822400LL + 2LL * 1411200LL;   // last expert's last byte (exclusive)
    check(alloc_bound >= end_last, "applied gate_up: CUDA alloc bound covers last expert", alloc_bound, end_last);
    check(llama_mxfp4_radiance_stock_nbytes(t) == 128 * 2304 * 1224, "stock nbytes of gate_up = 128*2304*1224",
          (long long) llama_mxfp4_radiance_stock_nbytes(t), 128LL * 2304 * 1224);
    ggml_free(ctx);
    return fails;
}
