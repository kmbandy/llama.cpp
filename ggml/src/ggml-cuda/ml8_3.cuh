// ml8_3.cuh — GGML_TYPE_ML8_3 (3-bit centroid weights, 8-entry e4m3 LUT per K-group)
// GPU contract for the HIP backend. See ml8_3_common.cu for the in-place device layout
// (design comment at the top of that file) and ml8_3_{decode,prefill,generic}.cu for the
// per-route implementations.
//
// Route contract (all routes take the ML8_MUL_MAT node `dst`, its activation `x`):
//   * x is the ML8_MUL_MAT activation exactly as ml8_mul_mat_core receives it:
//       F32 [K, M]                       raw activations (quantized to fp8 + per-row scale here)
//       I8  [K+4, M] ggml_fp8_quant_rot(G=0): bytes [0, M*K) are row-major e4m3 A, then
//           fp32 a_scale[m] at byte M*K + 4*m
//       I8 with ML8_QROT_FLAG_TILED      radiance fragment-tiled A (prefill only)
//   * dst is F32 [N, M] row-major.
//   * Each route returns false to DECLINE. A decline must happen before any launch when
//     possible; the dispatcher (ggml_cuda_ml8_3_mul_mat) then tries the next route and
//     finally GGML_ABORTs if all decline.

#pragma once

#include "common.cuh"

#include <cstdint>

struct ggml_tensor;

// In-place device view of one repacked ML8_3 weight (see ml8_3_common.cu for the layout).
// All pointers are device pointers into the weight tensor's own buffer, except `lut`
// which points into the centroid sidecar.
struct ml8_3_weight_view {
    const uint8_t * b_lo;     // packed 2-bit lo plane: N*K/4 bytes, rdna4_ml83_decode_pack layout
    const uint8_t * b_hi;     // packed 1-bit hi plane: N*K/8 bytes, rdna4_ml83_decode_pack layout
    const float   * b_scale;  // fp32 [K/64][N] per-(group, column) scale
    const uint8_t * lut;      // F8_E4M3 [K/64][8] centroid table (cent->data; caller adds
                              // lut_group_off*8 bytes for a TP K-slice, op_params[0] of dst)
    int32_t N, K;
};

// Returns false (and leaves *out untouched) if w is not an in-place repacked ML8_3 weight
// (wrong type, shape, centroid sidecar, or the weight was never fully uploaded).
bool ggml_cuda_ml8_3_weight_view(const ggml_tensor * w, const ggml_tensor * cent, ml8_3_weight_view * out);

// Routes. Implemented in ml8_3_decode.cu / ml8_3_prefill.cu / ml8_3_generic.cu.
bool ggml_cuda_ml8_3_decode (ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * x);  // M in 1..64
bool ggml_cuda_ml8_3_prefill(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * x);  // any M (interim: decode in 64-row chunks)
bool ggml_cuda_ml8_3_generic(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * x);  // stub: declines
bool ggml_cuda_ml8_3_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);                         // stub: declines

// Dispatcher used by ml8_mul_mat_core for ML8_3 weights (ml8_3_common.cu). Routes:
// gfx1201: tiled x -> prefill; M > 64 -> prefill; M <= 64 -> decode; then generic.
// Aborts if every route declines.
void ggml_cuda_ml8_3_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * x);

// True iff the device is one the ML8_3 GEMM kernels run on (gfx1201 with AITER/HIP build).
bool ggml_cuda_ml8_3_device_supported(int device);

// supports_op for GGML_OP_ML8_MUL_MAT / GGML_OP_ML8_GET_ROWS with an ML8_3 weight.
bool ggml_cuda_ml8_3_supports_op(int device, const ggml_tensor * op);

// Warm the per-(device, stream) split-K scratch of the ML8_3 decode GEMM before graph
// capture (the scratch cannot be allocated mid-capture). Call on a non-capturing stream.
void ggml_cuda_ml8_3_prewarm_for_capture(int device, cudaStream_t stream);

// Shared shape/type validation for the ML8_3 routes. Returns false on any decline (no side
// effects). On success fills *v (lut already advanced by dst's lut_group_off) and *M.
static inline bool ml8_3_route_check(const ggml_tensor * dst, const ggml_tensor * x,
                                     ml8_3_weight_view * v, int64_t * M) {
    const ggml_tensor * w    = dst->src[0];
    const ggml_tensor * cent = dst->src[1];
    if (w == nullptr || cent == nullptr || x == nullptr) return false;
    if (dst->type != GGML_TYPE_F32) return false;
    if (x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_I8) return false;
    if (!ggml_cuda_ml8_3_weight_view(w, cent, v)) return false;
    const int64_t m = x->ne[1] * x->ne[2] * x->ne[3];
    if (m < 1) return false;
    if (dst->ne[0] != v->N || dst->ne[1] * dst->ne[2] * dst->ne[3] != m) return false;
    if (x->type == GGML_TYPE_F32) {
        if (x->ne[0] != v->K) return false;
    } else {
        if (x->ne[0] != (int64_t) v->K + 4) return false;
    }
    const int32_t off = ggml_get_op_params_i32(dst, 0);
    if (off < 0 || (int64_t) off + v->K / 64 > cent->ne[1]) return false;
    v->lut += (size_t) off * 8;   // F8_E4M3 [8] per K-group
    *M = m;
    return true;
}

// Widest (largest N) ML8_3 weight packed so far on `device`, for prewarming.
struct ml8_3_packed_info {
    const uint8_t * b_lo;
    const uint8_t * b_hi;
    const float   * b_scale;
    int32_t N, K;
};
bool ml8_3_packed_widest(int device, ml8_3_packed_info * out);

// In-place load-time repack (called from ml8.cu's inplace set/get, which owns staging).
// staging: AOS block_ml8_3 bytes [N][K/64] (= ggml_nbytes). packed_base: the tensor's own
// buffer; writes [lo N*K/4][hi N*K/8][b_scale fp32 K/64*N] (total 7*N*K/16 bytes).
void ml8_3_pack_for_layout  (cudaStream_t stream, const uint8_t * staging, uint8_t * packed_base, int32_t N, int32_t K);
// Pack + register as the device's prewarm candidate (what ml8.cu's pack-on-complete calls).
void ml8_3_pack_and_register(cudaStream_t stream, const uint8_t * staging, uint8_t * packed_base, int32_t N, int32_t K);
// Inverse: packed_base -> AOS block_ml8_3 bytes [N][K/64] into aos_out (readback path).
void ml8_3_unpack_for_layout(cudaStream_t stream, const uint8_t * packed_base, uint8_t * aos_out, int32_t N, int32_t K);
