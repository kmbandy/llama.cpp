// ml8-moe-op.cu -- GGML_OP_ML8_MOE_FFN on HIP. Pipeline order matches
// ggml_compute_forward_ml8_moe_ffn (ggml-cpu/ops.cpp):
//   route sort -> rotate+quant x -> gate/up GEMM (+swiglu) -> rotate+quant h -> down GEMM
//   -> route-weighted combine.
// Activation path (op_params[12] act_mode): 0 auto = bf16 when S <= 10*n_as, else fp8 with
// per-128 scales; 1 forces fp8 (MT from select_mt); 2 forces bf16 (MT=1 kernels at any S).
// The rule is shared with the CPU reference through ggml/src/ml8-moe-rule.h.

#include "ml8-moe-op.cuh"

#include "../../ml8-moe-rule.h"

#include "ml8-moe-gemm.cuh"
#include "ml8-moe-quant.cuh"
#include "ml8-moe-route.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace {

constexpr int32_t kLayoutVersion = 1;   // ML8_MOE_V1_LAYOUT_VERSION (ggml/src/ml8-moe-layout.h)
constexpr int kNEmbd = 2560;   // gate/up K, down N
constexpr int kNFF   = 640;    // gate/up N, down K
constexpr int kRotAX = 5;
constexpr int kRotBX = 512;    // rot b for x (K = 2560)
constexpr int kRotBH = 128;    // rot b for h (K = 640)
constexpr int kMaxAs = 1024;
constexpr int kMaxTopK = 16;

#define ML8_MOE_CHECK(call)                                                          \
    do {                                                                             \
        const hipError_t err_ = (call);                                              \
        if (err_ != hipSuccess) {                                                    \
            GGML_ABORT("ml8_moe_ffn: %s failed: %s", #call, hipGetErrorString(err_)); \
        }                                                                            \
    } while (0)

bool rot_kind_ok(int32_t kind, const ggml_tensor * h_a) {
    if (kind == ml8moe::ML8Q_ROT_NONE) {
        return true;
    }
    if (kind == ml8moe::ML8Q_ROT_KRON) {
        return h_a != nullptr && h_a->type == GGML_TYPE_F32 && h_a->ne[0] == kRotAX &&
               h_a->ne[1] == kRotAX && h_a->nb[0] == sizeof(float);
    }
    return false;
}

// Row-major [rows][width] tensor with contiguous rows of the given element size.
bool dense_2d(const ggml_tensor * t, int64_t width, int64_t rows, size_t elt) {
    return t->ne[0] == width && t->ne[1] == rows && t->ne[2] == 1 && t->ne[3] == 1 &&
           t->nb[0] == elt && t->nb[1] == (size_t) width * elt;
}

// x rotate + bf16 out (bf16 path) or rotate + fp8 quant (fp8 path), input F32 or BF16.
hipError_t rot_x_bf16(const ggml_tensor * x, const float * h_a, uint16_t * out, int T,
                      ml8moe::ml8q_rot_kind kind, hipStream_t stream) {
    if (x->type == GGML_TYPE_F32) {
        return ml8moe::rot_bf16_x((const float *) x->data, h_a, out, nullptr, T, kind, stream);
    }
    return ml8moe::rot_bf16_x((const uint16_t *) x->data, h_a, out, nullptr, T, kind, stream);
}

hipError_t rot_x_fp8(const ggml_tensor * x, const float * h_a, uint8_t * aq, float * scales, int T,
                     ml8moe::ml8q_rot_kind kind, hipStream_t stream) {
    if (x->type == GGML_TYPE_F32) {
        return ml8moe::rot_quant_x((const float *) x->data, h_a, aq, scales, nullptr, T, kind, stream);
    }
    return ml8moe::rot_quant_x((const uint16_t *) x->data, h_a, aq, scales, nullptr, T, kind, stream);
}

// Fused route sort + x rotation (one launch instead of two at decode). GGML_ML8_MOE_FUSE_LAUNCH=0
// selects the separate launches. Read per call (host-side only, capture-safe). Default on.
bool fuse_launch_enabled() {
    const char * v = getenv("GGML_ML8_MOE_FUSE_LAUNCH");
    return !(v && v[0] == '0' && v[1] == '\0');
}

hipError_t rot_x_bf16_route(const ggml_tensor * x, const float * h_a, uint16_t * out, int T,
                            ml8moe::ml8q_rot_kind kind, const ml8_moe::route_small_args & r,
                            hipStream_t stream) {
    if (x->type == GGML_TYPE_F32) {
        return ml8moe::rot_bf16_x_route((const float *) x->data, h_a, out, T, kind, r, stream);
    }
    return ml8moe::rot_bf16_x_route((const uint16_t *) x->data, h_a, out, T, kind, r, stream);
}

hipError_t rot_x_fp8_route(const ggml_tensor * x, const float * h_a, uint8_t * aq, float * scales, int T,
                           ml8moe::ml8q_rot_kind kind, const ml8_moe::route_small_args & r,
                           hipStream_t stream) {
    if (x->type == GGML_TYPE_F32) {
        return ml8moe::rot_quant_x_route((const float *) x->data, h_a, aq, scales, T, kind, r, stream);
    }
    return ml8moe::rot_quant_x_route((const uint16_t *) x->data, h_a, aq, scales, T, kind, r, stream);
}

}  // namespace

bool ggml_cuda_ml8_moe_ffn_supported(const ggml_tensor * op) {
    if (op->op != GGML_OP_ML8_MOE_FFN || op->type != GGML_TYPE_BF16) {
        return false;
    }
    const ggml_tensor * x     = op->src[0];
    const ggml_tensor * ids   = op->src[1];
    const ggml_tensor * rw    = op->src[2];
    const ggml_tensor * arena = op->src[3];
    const ggml_tensor * o_g   = op->src[4];
    const ggml_tensor * o_u   = op->src[5];
    const ggml_tensor * o_d   = op->src[6];
    const ggml_tensor * h_a_gu = op->src[7];
    const ggml_tensor * h_a_dn = op->src[8];
    if (!x || !ids || !rw || !arena || !o_g || !o_u || !o_d) {
        return false;
    }
    if (!ggml_is_contiguous(arena)) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_BF16) {
        return false;
    }
    if (ids->type != GGML_TYPE_I32 || rw->type != GGML_TYPE_F32) {
        return false;
    }
    if (o_g->type != GGML_TYPE_I64 || o_u->type != GGML_TYPE_I64 || o_d->type != GGML_TYPE_I64) {
        return false;
    }

    const int32_t * pp = op->op_params;
    if (pp[0] != kLayoutVersion) {
        return false;
    }
    const int64_t n_embd = pp[1];
    const int64_t n_ff   = pp[2];
    const int64_t n_as   = pp[3];
    const int64_t top_k  = pp[4];
    if (n_embd != kNEmbd || n_ff != kNFF) {
        return false;
    }
    if (n_as < 1 || n_as > kMaxAs || top_k < 1 || top_k > kMaxTopK) {
        return false;
    }
    if (pp[5] != kRotAX || pp[6] != kRotBX || pp[7] != kRotAX || pp[8] != kRotBH) {
        return false;
    }
    if (pp[12] < 0 || pp[12] > 2) {   // act_mode: 0 auto, 1 fp8, 2 bf16
        return false;
    }
    if (!rot_kind_ok(pp[10], h_a_gu) || !rot_kind_ok(pp[11], h_a_dn)) {
        return false;
    }

    const int64_t T = op->ne[1];
    if (T < 1 || op->ne[0] != n_embd || op->ne[2] != 1 || op->ne[3] != 1) {
        return false;
    }
    if (!dense_2d(op, n_embd, T, sizeof(uint16_t))) {
        return false;
    }
    if (!dense_2d(x, n_embd, T, ggml_type_size(x->type))) {
        return false;
    }
    if (!dense_2d(ids, top_k, T, sizeof(int32_t)) || !dense_2d(rw, top_k, T, sizeof(float))) {
        return false;
    }
    for (const ggml_tensor * p : { o_g, o_u, o_d }) {
        if (p->ne[0] != n_as || p->ne[1] != 1 || p->ne[2] != 1 || p->ne[3] != 1 || p->nb[0] != sizeof(int64_t)) {
            return false;
        }
    }
    return true;
}

void ggml_cuda_ml8_moe_ffn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_ml8_moe_ffn_supported(dst) && "ml8_moe_ffn: unsupported op reached compute");

    const ggml_tensor * x      = dst->src[0];
    const ggml_tensor * ids    = dst->src[1];
    const ggml_tensor * rw     = dst->src[2];
    const ggml_tensor * arena  = dst->src[3];   // expert role-blob arena; blob(e) = arena + off[e]
    const ggml_tensor * o_g    = dst->src[4];
    const ggml_tensor * o_u    = dst->src[5];
    const ggml_tensor * o_d    = dst->src[6];
    const ggml_tensor * h_a_gu = dst->src[7];
    const ggml_tensor * h_a_dn = dst->src[8];

    const int32_t * pp = dst->op_params;
    const int     top_k  = pp[4];
    const int     n_as   = pp[3];
    const auto    kind_gu = (ml8moe::ml8q_rot_kind) pp[10];
    const auto    kind_dn = (ml8moe::ml8q_rot_kind) pp[11];
    const float   clamp   = ggml_get_op_params_f32(dst, 9);
    const int     T       = (int) dst->ne[1];
    const int     S       = T * top_k;
    const bool    bf16_act = ml8_moe_pick_bf16_act(pp[12], S, n_as);

    const float * ha_gu = kind_gu == ml8moe::ML8Q_ROT_KRON ? (const float *) h_a_gu->data : nullptr;
    const float * ha_dn = kind_dn == ml8moe::ML8Q_ROT_KRON ? (const float *) h_a_dn->data : nullptr;

    hipStream_t stream = ctx.stream();
    ggml_cuda_pool & pool = ctx.pool();

    // Routing scratch. Sizes depend on shapes only.
    ggml_cuda_pool_alloc<int32_t> sorted(pool, (size_t) S);
    ggml_cuda_pool_alloc<int32_t> off(pool, (size_t) n_as + 1);
    ggml_cuda_pool_alloc<int32_t> inv(pool, (size_t) S);
    ggml_cuda_pool_alloc<int32_t> n_invalid(pool, 1);
    const size_t route_bytes = ml8_moe::ml8_moe_route_scratch_bytes(T, top_k, n_as);
    ggml_cuda_pool_alloc<uint8_t> route_scratch(pool, std::max<size_t>(route_bytes, 4));
    ggml_cuda_pool_alloc<uint16_t> y(pool, (size_t) S * kNEmbd);

    // Small path (S <= 1024): the sort runs in the x-rotation launch (block T). Otherwise, or with the
    // env switch off, it is its own launch first.
    const bool fuse = fuse_launch_enabled() && S <= ml8_moe::kRouteSmallSlots;
    const ml8_moe::route_small_args ra{ (const int32_t *) ids->data, sorted.get(), off.get(), inv.get(),
                                        n_invalid.get(), S, n_as };
    if (!fuse) {
        ML8_MOE_CHECK(ml8_moe::ml8_moe_route_sort((const int32_t *) ids->data, sorted.get(), off.get(), inv.get(),
                                                  n_invalid.get(), route_scratch.get(), route_bytes, T, top_k,
                                                  n_as, stream));
    }

    ml8_moe::gemm_args a{};
    a.sorted = sorted.get();
    a.off    = off.get();
    a.arena  = (const uint8_t *) arena->data;
    a.off0   = (const int64_t *) o_g->data;
    a.off1   = (const int64_t *) o_u->data;
    a.n_as   = n_as;
    a.top_k  = top_k;
    a.S      = S;
    a.clamp  = clamp;

    ggml_cuda_pool_alloc<uint16_t> h(pool, (size_t) S * kNFF);
    a.out = h.get();

    if (bf16_act) {
        ggml_cuda_pool_alloc<uint16_t> xq(pool, (size_t) T * kNEmbd);
        ggml_cuda_pool_alloc<uint16_t> hq(pool, (size_t) S * kNFF);

        if (fuse) {
            ML8_MOE_CHECK(rot_x_bf16_route(x, ha_gu, xq.get(), T, kind_gu, ra, stream));
        } else {
            ML8_MOE_CHECK(rot_x_bf16(x, ha_gu, xq.get(), T, kind_gu, stream));
        }
        a.aq = reinterpret_cast<const uint8_t *>(xq.get());
        a.as = nullptr;
        ml8_moe::gate_up<kNEmbd, kNFF, true>(a, stream);
        ML8_MOE_CHECK(hipGetLastError());

        ML8_MOE_CHECK(ml8moe::rot_bf16_h(h.get(), ha_dn, hq.get(), nullptr, S, kind_dn, stream));
        a.aq     = reinterpret_cast<const uint8_t *>(hq.get());
        a.as     = nullptr;
        a.off0   = (const int64_t *) o_d->data;
        a.off1   = nullptr;
        a.out    = y.get();
        a.clamp  = 0.0f;
        ml8_moe::down<kNFF, kNEmbd, true>(a, stream);
        ML8_MOE_CHECK(hipGetLastError());
    } else {
        ggml_cuda_pool_alloc<uint8_t> xq(pool, (size_t) T * kNEmbd);
        ggml_cuda_pool_alloc<float>   xs(pool, (size_t) T * (kNEmbd / ml8moe::ML8Q_GROUP));
        ggml_cuda_pool_alloc<uint8_t> hq(pool, (size_t) S * kNFF);
        ggml_cuda_pool_alloc<float>   hs(pool, (size_t) S * (kNFF / ml8moe::ML8Q_GROUP));

        if (fuse) {
            ML8_MOE_CHECK(rot_x_fp8_route(x, ha_gu, xq.get(), xs.get(), T, kind_gu, ra, stream));
        } else {
            ML8_MOE_CHECK(rot_x_fp8(x, ha_gu, xq.get(), xs.get(), T, kind_gu, stream));
        }
        a.aq = xq.get();
        a.as = xs.get();
        ml8_moe::gate_up_fp8_auto<kNEmbd, kNFF>(a, stream);
        ML8_MOE_CHECK(hipGetLastError());

        ML8_MOE_CHECK(ml8moe::rot_quant_h(h.get(), ha_dn, hq.get(), hs.get(), nullptr, S, kind_dn, stream));
        a.aq     = hq.get();
        a.as     = hs.get();
        a.off0   = (const int64_t *) o_d->data;
        a.off1   = nullptr;
        a.out    = y.get();
        a.clamp  = 0.0f;
        ml8_moe::down_fp8_auto<kNFF, kNEmbd>(a, stream);
        ML8_MOE_CHECK(hipGetLastError());
    }

    ML8_MOE_CHECK(ml8_moe::ml8_moe_combine(y.get(), inv.get(), (const float *) rw->data, nullptr,
                                           (uint16_t *) dst->data, T, top_k, kNEmbd, stream));
}

#undef ML8_MOE_CHECK
