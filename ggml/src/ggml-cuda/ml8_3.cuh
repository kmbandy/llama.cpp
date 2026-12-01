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
bool ggml_cuda_ml8_3_generic(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * x);  // int8 GEMV/GEMM (q8 act, int8 LUT; any HIP arch); MT_ML8_3_GENERIC_FP32=1: fp32 route
bool ggml_cuda_ml8_3_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);                         // GET_ROWS gather, f32 dst (any HIP arch)

// The generic route is compiled into this build (HIP only).
bool ggml_cuda_ml8_3_generic_compiled(void);
// True when the generic route is the first choice on `device`: any non-gfx1201 device, or every
// device with MT_ML8_3_FORCE_GENERIC=1.
bool ggml_cuda_ml8_3_use_generic(int device);

// Dispatcher used by ml8_mul_mat_core for ML8_3 weights (ml8_3_common.cu). Routes:
// gfx1201: tiled x -> prefill; M > 64 -> prefill; M <= 64 -> decode; then generic.
// Aborts if every route declines.
void ggml_cuda_ml8_3_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * x);

// True iff the device is one the ML8_3 GEMM kernels run on (gfx1201 with AITER/HIP build).
bool ggml_cuda_ml8_3_device_supported(int device);

// bf16 dst gate for ML8_3 (analog of ggml_cuda_ml8_4_mul_mat_supports_bf16_out): the radiance
// bf16 epilogue is used only on the radiance prefill route, i.e. M above the ML8_4 decode band,
// MT_ML8_4_PREFILL_RADIANCE != 0 and K % 128 == 0.
bool ggml_cuda_ml8_3_mul_mat_supports_bf16_out(int64_t K, int64_t M);

// Drops every ML8_3 radiance table (colscale + T) cached per weight. Called from
// ggml_cuda_ml8_clear_cache() on every device buffer teardown (ml8.cu).
void ggml_cuda_ml8_3_clear_radiance_cache(void);

// True if any radiance/colscale table's weight key lies in [base, base + size).
bool ggml_cuda_ml8_3_radiance_cache_has_key_in_range(const void * base, size_t size);

// supports_op for GGML_OP_ML8_MUL_MAT / GGML_OP_ML8_GET_ROWS with an ML8_3 weight.
bool ggml_cuda_ml8_3_supports_op(int device, const ggml_tensor * op);

// Graph-fusion pair entry (LLAMA_ML8_PAIR_GEMM): dst0/dst1 are adjacent ML8_MUL_MAT nodes on
// ML8_3 weights with the same I8 activation (gate/up). Writes both dsts with ONE launch and
// returns true, or returns false with nothing launched (caller runs both nodes). Gated like the
// ML8_4 pair: MT_ML8_4_DECODE_V2_M64=1 and 16 < M <= 64. Each output is bit-identical to the
// single decode route for that node (same split width).
bool ggml_cuda_ml8_3_mul_mat_pair_m64(ggml_backend_cuda_context & ctx, ggml_tensor * dst0, ggml_tensor * dst1);

// FFN gate+up+swiglu fusion (ml8_3_prefill.cu). ggml_cuda_ml8_3_ffn_swiglu_supported is the
// boolean gate used by ggml_cuda_ml8_can_fuse_ffn_swiglu (ml8.cu): both mul_mats ML8_3 with the
// same shared I8/F32 activation, M above the decode band, K%128==0, N_half%64==0, gfx1201.
// ggml_cuda_ml8_3_ffn_gate_up_swiglu runs the ONE fused pair GEMM writing silu(gate)*up (F32
// [N_half, M]) and returns false only if the radiance tables could not be built.
bool ggml_cuda_ml8_3_ffn_swiglu_supported(const ggml_tensor * mm_gate, const ggml_tensor * mm_up, const ggml_tensor * glu);
bool ggml_cuda_ml8_3_ffn_gate_up_swiglu(ggml_backend_cuda_context & ctx, const ggml_tensor * mm_gate,
                                        const ggml_tensor * mm_up, ggml_tensor * glu_dst);

// Shared shape/type validation for the ML8_3 routes. Returns false on any decline (no side
// effects). On success fills *v (lut already advanced by dst's lut_group_off) and *M.
static inline bool ml8_3_route_check(const ggml_tensor * dst, const ggml_tensor * x,
                                     ml8_3_weight_view * v, int64_t * M) {
    const ggml_tensor * w    = dst->src[0];
    const ggml_tensor * cent = dst->src[1];
    if (w == nullptr || cent == nullptr || x == nullptr) return false;
    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16) return false;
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

// In-place load-time repack (called from ml8.cu's inplace set/get, which owns staging).
// staging: AOS block_ml8_3 bytes [N][K/64] (= ggml_nbytes). packed_base: the tensor's own
// buffer; writes [lo N*K/4][hi N*K/8][b_scale fp32 K/64*N] (total 7*N*K/16 bytes).
void ml8_3_pack_for_layout(cudaStream_t stream, const uint8_t * staging, uint8_t * packed_base, int32_t N, int32_t K);
// Pack-on-complete entry used by ml8.cu's inplace set (same as ml8_3_pack_for_layout).
void ml8_3_pack_on_complete(cudaStream_t stream, const uint8_t * staging, uint8_t * packed_base, int32_t N, int32_t K);
// Inverse: packed_base -> AOS block_ml8_3 bytes [N][K/64] into aos_out (readback path).
void ml8_3_unpack_for_layout(cudaStream_t stream, const uint8_t * packed_base, uint8_t * aos_out, int32_t N, int32_t K);
