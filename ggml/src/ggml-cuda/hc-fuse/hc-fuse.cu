// hc-fuse.cu -- ggml adapter for GGML_OP_HC_READ_DOWN / GGML_OP_HC_READ_MIX.
// Kernels: hc_fuse_kernels.cuh (self-contained). Reference: ggml/src/ggml-cpu/ops.cpp.
//
// Weights (MT_ML8_FP8_RADIANCE=1 required, else supports_op is false and the CPU reference runs):
//   w_down [HN, lr] and w_up [lr, HN]: ML8_FP8 with N >= 16, read from radiance's fp8a8 plane
//     (converted in place on first eager use via ggml_cuda_ml8_fp8_radiance_ensure).
//   w_inject [HN, hc]: ML8_FP8 with N = hc < 16. Never radiance-packed (the small-N ml8 path
//     asserts it), so it is read as raw canonical ML8_FP8 blocks.
// Other tensors: f32. res and norm_w need nb[0] == 4; dst is contiguous.
#include "hc-fuse.cuh"
#include "hc_fuse_kernels.cuh"
#include "../ml8.cuh"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

constexpr int kThreads = hc_fuse::kThreads;
constexpr int kTok     = hc_fuse::kTok;

// Round-up to radiance's 128 block (matches ml8fp8_radiance_wq_bytes / ws_bytes).
int64_t roundup128(int64_t x) { return (x + 127) / 128 * 128; }

// WP_HC_FUSE_WMMA=1 (experimental) enables the WMMA kernels. They take an unquantized bf16 activation, so they
// do NOT match the default ML8 graph numerics; the scalar kernels (quantized activation) are the default.
bool wmma_enabled() {
    static const bool v = [] {
        const char * e = std::getenv("WP_HC_FUSE_WMMA");
        return e != nullptr && e[0] == '1';
    }();
    return v;
}

// WP_HC_FUSE_SCALAR=1 forces the scalar reference kernels.
bool force_scalar() {
    static const bool v = [] {
        const char * e = std::getenv("WP_HC_FUSE_SCALAR");
        return e != nullptr && e[0] == '1';
    }();
    return v;
}

bool is_f32_nb0(const ggml_tensor * t) { return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float); }

// WP_HC_FUSE_IMPL=radiance (and built with GGML_HIP_R4D_HC): the bf16 PF2 path serves the fused read.
bool radiance_impl() {
#if defined(GGML_HIP_R4D_HC)
    static const bool v = [] {
        const char * e = std::getenv("WP_HC_FUSE_IMPL");
        return e != nullptr && std::strcmp(e, "radiance") == 0;
    }();
    return v;
#else
    return false;
#endif
}

// ML8_FP8 weight usable by the radiance path: K along ne[0], K a multiple of 32.
bool radiance_weight_ok(const ggml_tensor * w, int64_t K) {
    return w->type == GGML_TYPE_ML8_FP8 && w->ne[0] == K && K % 32 == 0;
}

bool radiance_shape_ok(int64_t T, int64_t n, int64_t hc, int64_t lr) {
#if defined(GGML_HIP_R4D_HC)
    return hc_rad::shape_ok(T, n, hc, lr);
#else
    GGML_UNUSED(T); GGML_UNUSED(n); GGML_UNUSED(hc); GGML_UNUSED(lr);
    return false;
#endif
}

// bf16 [N][K] copy of a canonical ML8_FP8 weight (element order kept). Converted once, eagerly.
std::mutex g_rad_w_mu;
std::unordered_map<const void *, uint16_t *> g_rad_w;

uint16_t * radiance_weight_lookup(const ggml_tensor * w) {
    std::lock_guard<std::mutex> lock(g_rad_w_mu);
    auto it = g_rad_w.find(w->data);
    return it == g_rad_w.end() ? nullptr : it->second;
}

uint16_t * radiance_weight_ensure(ggml_backend_cuda_context & ctx, const ggml_tensor * w) {
#if defined(GGML_HIP_R4D_HC)
    if (uint16_t * p = radiance_weight_lookup(w)) {
        return p;
    }
    const int64_t K = w->ne[0], N = w->ne[1];
    const size_t nbytes = ggml_nbytes(w);
    cudaStream_t s = ctx.stream();
    const uint8_t * canon = (const uint8_t *) w->data;
    uint8_t * tmp = nullptr;
    if (ggml_cuda_ml8_inplace_is_packed(w->data)) {
        // trfeed-packed in place: read back the canonical blocks, then copy them to the device
        std::vector<uint8_t> host(nbytes);
        ggml_cuda_ml8_inplace_get(s, w, host.data(), 0, nbytes);
        CUDA_CHECK(cudaMalloc((void **) &tmp, nbytes));
        CUDA_CHECK(cudaMemcpyAsync(tmp, host.data(), nbytes, cudaMemcpyHostToDevice, s));
        canon = tmp;
    }
    uint16_t * out = nullptr;
    CUDA_CHECK(cudaMalloc((void **) &out, (size_t) K * (size_t) N * sizeof(uint16_t)));
    const bool ok = hc_rad::decode_ml8(s, canon, (long) K, (long) N, out);
    CUDA_CHECK(cudaStreamSynchronize(s));
    if (tmp != nullptr) {
        CUDA_CHECK(cudaFree(tmp));
    }
    if (!ok) {
        CUDA_CHECK(cudaFree(out));
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_rad_w_mu);
    g_rad_w[w->data] = out;
    return out;
#else
    GGML_UNUSED(ctx); GGML_UNUSED(w);
    return nullptr;
#endif
}

// Weight of the down/up GEMMs: radiance plane, must be eligible for the fp8a8 conversion.
bool plane_weight_ok(const ggml_tensor * w) {
    return w->type == GGML_TYPE_ML8_FP8 && w->ne[1] >= 16 && ggml_cuda_ml8_fp8_radiance_eligible(w);
}

// ML8_FP8 weights uploaded by set_tensor may be trfeed-packed in place (ml8.cu inplace_set). The kernels read
// that layout directly (wview mode 1, hc_packed.cuh), so no readback, no sync, no per-call copy.
hc_fuse::wview canonical_wview(const ggml_tensor * w) {
    hc_fuse::wview v{ (const uint8_t *) w->data, (int64_t) w->nb[1], 0, (int) w->ne[0], (int) w->ne[1] };
    if (ggml_cuda_ml8_inplace_is_packed(w->data)) {
        v.mode = 1;
    }
    return v;
}

// Default: down/up/inject read canonical ML8_FP8 blocks (raw_row64), the same bytes the default graph's
// trfeed-packed GEMM consumes, no MT_ML8_FP8_RADIANCE conversion. WP_HC_FUSE_PLANE=1 (experimental) reads
// radiance's fp8a8 plane instead (128x128 bf16 scales, lossy: NMSE ~4e-4 vs CPU).
bool use_plane_mode() {
    static const bool v = [] {
        const char * e = std::getenv("WP_HC_FUSE_PLANE");
        return e != nullptr && e[0] == '1';
    }();
    return v;
}

// Canonical ML8_FP8 weight read row-wise by raw_row64: K along ne[0], K a multiple of 32.
// The weight's own bytes must still be the trfeed/canonical ones. MT_ML8_FP8_RADIANCE converts in place
// (rad == nullptr: the bytes become radiance's) or into its own buffer (bytes intact). An eligible weight that
// is not converted yet becomes in-place radiance at its first GEMM, so the fused read must not run on it.
bool weight_bytes_readable(const ggml_tensor * w) {
    const uint8_t * wq = nullptr, * ws = nullptr;
    if (ggml_cuda_ml8_fp8_radiance_lookup(w, &wq, &ws)) {
        return wq != (const uint8_t *) w->data;   // converted into its own buffer: own bytes intact
    }
    return !ggml_cuda_ml8_fp8_radiance_enabled() || !ggml_cuda_ml8_fp8_radiance_eligible(w);
}

bool canonical_weight_ok(const ggml_tensor * w, int64_t K) {
    if (w->type != GGML_TYPE_ML8_FP8 || w->ne[0] != K || K % 32 != 0 || w->nb[1] != (K / 32) * 34) {
        return false;
    }
    if (!weight_bytes_readable(w)) {
        return false;
    }
    // trfeed-packed in place only when N % 16 == 0 (ml8.cu); a packed weight must satisfy the packed contract
    return !ggml_cuda_ml8_inplace_is_packed(w->data) || w->ne[1] % 16 == 0;
}

// Inject weight: raw ML8_FP8 (N = hc < 16). Always canonical, no radiance conversion.
bool raw_weight_ok(const ggml_tensor * w, int64_t K) {
    return canonical_weight_ok(w, K) && w->ne[1] < 16;
}

struct plane_ptrs {
    const uint8_t * wq = nullptr;
    const uint16_t * ws = nullptr;
};

// Resolve a plane weight to converted pointers (converts on first use; eager only).
bool resolve_plane(ggml_backend_cuda_context & ctx, const ggml_tensor * w, plane_ptrs & out) {
    const uint8_t * wq = nullptr, * ws = nullptr;
    if (!ggml_cuda_ml8_fp8_radiance_ensure(ctx, w, &wq, &ws)) {
        return false;
    }
    out.wq = wq;
    out.ws = reinterpret_cast<const uint16_t *>(ws);
    return true;
}

}  // namespace

bool ggml_cuda_hc_read_supported(const ggml_tensor * op) {
    if (op->op == GGML_OP_HC_READ_DOWN) {
        const ggml_tensor * res = op->src[0], * nw = op->src[1], * wd = op->src[2], * wi = op->src[3];
        if (!res || !nw || !wd || !wi) return false;
        if (!is_f32_nb0(res) || !is_f32_nb0(nw) || op->type != GGML_TYPE_F32 || op->nb[0] != sizeof(float)) return false;
        const int64_t n = res->ne[0], hc = res->ne[1], T = res->ne[2];
        const int64_t HN = n * hc, lr = wd->ne[1];
        if (res->ne[3] != 1 || hc < 1 || hc > hc_fuse::kMaxHc || lr > hc_fuse::kMaxLr) return false;
        if (nw->ne[0] != n || nw->ne[1] != hc) return false;
        if (wd->ne[0] != HN || wi->ne[0] != HN || wi->ne[1] != hc) return false;
        if (op->ne[0] != lr + hc || op->ne[1] != T) return false;
        if (radiance_impl()) {
            // bf16 PF2 path: no fp8a8 plane exists for hc_* weights under this impl
            // the radiance inject is always 2*sigmoid: only serve ops that ask for that contract
            return ggml_get_op_params_i32(op, 1) != 0 && radiance_shape_ok(T, n, hc, lr) &&
                   radiance_weight_ok(wd, HN) && radiance_weight_ok(wi, HN) && nw->nb[1] == n * (int64_t) sizeof(float);
        }
        if (!use_plane_mode()) {
            return canonical_weight_ok(wd, HN) && raw_weight_ok(wi, HN);
        }
        return plane_weight_ok(wd) && raw_weight_ok(wi, HN);
    }
    if (op->op == GGML_OP_HC_READ_MIX) {
        const ggml_tensor * down = op->src[0], * res = op->src[1], * nw = op->src[2], * wu = op->src[3];
        if (!down || !res || !nw || !wu) return false;
        if (down->type != GGML_TYPE_F32 || !is_f32_nb0(res) || !is_f32_nb0(nw) || op->type != GGML_TYPE_F32) return false;
        const int64_t n = res->ne[0], hc = res->ne[1], T = res->ne[2];
        const int64_t lr = wu->ne[0];
        if (res->ne[3] != 1 || hc < 1 || hc > hc_fuse::kMaxHc || lr > hc_fuse::kMaxLr) return false;
        if (nw->ne[0] != n || nw->ne[1] != hc) return false;
        if (wu->ne[1] != n * hc || down->ne[0] != lr + hc || down->ne[1] != T) return false;
        if (op->ne[0] != n || op->ne[1] != T) return false;
        if (radiance_impl()) {
            return radiance_shape_ok(T, n, hc, lr) && radiance_weight_ok(wu, lr) &&
                   down->nb[1] == (lr + hc) * (int64_t) sizeof(float) && nw->nb[1] == n * (int64_t) sizeof(float);
        }
        if (!use_plane_mode()) {
            return canonical_weight_ok(wu, lr);
        }
        return plane_weight_ok(wu);
    }
    return false;
}

bool ggml_cuda_hc_read_capture_ok(const ggml_tensor * op) {
    const ggml_tensor * w = nullptr;
    if (op->op == GGML_OP_HC_READ_DOWN) w = op->src[2];
    if (op->op == GGML_OP_HC_READ_MIX)  w = op->src[3];
    if (w == nullptr) return true;
    if (!use_plane_mode() && !radiance_impl()) return true;  // canonical or trfeed-packed: both read in-kernel
    if (radiance_impl()) return radiance_weight_lookup(w) != nullptr;
    const uint8_t * wq = nullptr, * ws = nullptr;
    return ggml_cuda_ml8_fp8_radiance_lookup(w, &wq, &ws);
}

void ggml_cuda_op_hc_read_down(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * res = dst->src[0], * nw = dst->src[1], * wd = dst->src[2], * wi = dst->src[3];
    const int64_t n = res->ne[0], hc = res->ne[1], T = res->ne[2];
    const int64_t K = n * hc, lr = wd->ne[1], O = lr + hc;
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int   inj_act = ggml_get_op_params_i32(dst, 1) != 0 ? 1 : 0;

#if defined(GGML_HIP_R4D_HC)
    if (radiance_impl()) {
        const uint16_t * wdb = radiance_weight_ensure(ctx, wd);
        const uint16_t * wib = radiance_weight_ensure(ctx, wi);
        GGML_ASSERT(wdb && wib && "hc_read_down: radiance bf16 weight conversion failed");
        ggml_cuda_pool_alloc<char> scratch(ctx.pool(), hc_rad::down_scratch_bytes(T, n, hc, lr));
        GGML_ASSERT(hc_rad::read_down(ctx.stream(), scratch.get(), (const float *) res->data, res->nb[1], res->nb[2],
                                      (const float *) nw->data, n, hc, T, lr, eps, wdb, wib, (float *) dst->data));
        return;
    }
#endif

    plane_ptrs d;
    const bool plane = use_plane_mode();
    const hc_fuse::wview vd = plane ? hc_fuse::wview{ nullptr, 0, 2, (int) K, (int) lr } : canonical_wview(wd);
    const hc_fuse::wview vi = canonical_wview(wi);
    if (plane) {
        const bool d_ok = resolve_plane(ctx, wd, d);
        GGML_ASSERT(d_ok && "hc_read_down: radiance conversion of w_down declined");
    }

    if (plane && wmma_enabled() && !force_scalar() && lr % 16 == 0 && lr <= hc_fuse::kWmmaLr) {
        const dim3 grid((unsigned) ((T + hc_fuse::kTokW - 1) / hc_fuse::kTokW));
        hc_fuse::hc_read_down_wmma_kernel<<<grid, hc_fuse::kWmmaThreads, 0, ctx.stream()>>>(
            (const char *) res->data, res->nb[1], res->nb[2],
            (const float *) nw->data, (int64_t) (nw->nb[1] / sizeof(float)), (int) n, (int) hc, (int) K, (int) T, eps,
            d.wq, d.ws, (int) lr, (int) roundup128(K),
            (const uint8_t *) wi->data, (int64_t) wi->nb[1], (int) O, 1.0f / (float) hc, inj_act,
            (float *) dst->data);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const dim3 grid((unsigned) ((T + kTok - 1) / kTok));
    hc_fuse::hc_read_down_kernel<<<grid, kThreads, 0, ctx.stream()>>>(
        (const char *) res->data, res->nb[1], res->nb[2],
        (const float *) nw->data, (int64_t) (nw->nb[1] / sizeof(float)), (int) n, (int) hc, (int) K, (int) T, eps,
        d.wq, d.ws, (int) lr, (int) roundup128(K),
        vi, (int) O, 1.0f / (float) hc, inj_act, vd,
        (float *) dst->data);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_hc_read_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * down = dst->src[0], * res = dst->src[1], * nw = dst->src[2], * wu = dst->src[3];
    const int64_t n = res->ne[0], hc = res->ne[1], T = res->ne[2];
    const int64_t lr = wu->ne[0], O_d = down->ne[0];
    const float eps = ggml_get_op_params_f32(dst, 0);

#if defined(GGML_HIP_R4D_HC)
    if (radiance_impl()) {
        const uint16_t * wub = radiance_weight_ensure(ctx, wu);
        GGML_ASSERT(wub && "hc_read_mix: radiance bf16 weight conversion failed");
        ggml_cuda_pool_alloc<char> scratch(ctx.pool(), hc_rad::mix_scratch_bytes(T, n, hc, lr));
        GGML_ASSERT(hc_rad::read_mix(ctx.stream(), scratch.get(), (const float *) down->data, O_d,
                                     (const float *) res->data, res->nb[1], res->nb[2], (const float *) nw->data,
                                     n, hc, T, lr, eps, wub, (float *) dst->data));
        return;
    }
#endif

    plane_ptrs u;
    const bool plane = use_plane_mode();
    const hc_fuse::wview vu = plane ? hc_fuse::wview{ nullptr, 0, 2, (int) lr, (int) (n * hc) } : canonical_wview(wu);
    if (plane) {
        const bool u_ok = resolve_plane(ctx, wu, u);
        GGML_ASSERT(u_ok && "hc_read_mix: radiance conversion of w_up declined");
    }

    if (plane && wmma_enabled() && !force_scalar() && n % 16 == 0 && lr <= hc_fuse::kWmmaLr) {
        const dim3 grid((unsigned) ((T + hc_fuse::kTokW - 1) / hc_fuse::kTokW));
        hc_fuse::hc_read_mix_wmma_kernel<<<grid, hc_fuse::kWmmaThreads, 0, ctx.stream()>>>(
            (const float *) down->data, (int) O_d,
            (const char *) res->data, res->nb[1], res->nb[2],
            (const float *) nw->data, (int64_t) (nw->nb[1] / sizeof(float)), (int) n, (int) hc, (int) lr, (int) T, eps,
            1.0f / (float) hc, u.wq, u.ws, (int) roundup128(lr),
            (float *) dst->data);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const dim3 grid((unsigned) ((T + kTok - 1) / kTok));
    hc_fuse::hc_read_mix_kernel<<<grid, kThreads, 0, ctx.stream()>>>(
        (const float *) down->data, (int) O_d,
        (const char *) res->data, res->nb[1], res->nb[2],
        (const float *) nw->data, (int64_t) (nw->nb[1] / sizeof(float)), (int) n, (int) hc, (int) lr, (int) T, eps,
        1.0f / (float) hc, u.wq, u.ws, (int) roundup128(lr),
        vu,
        (float *) dst->data);
    CUDA_CHECK(cudaGetLastError());
}
