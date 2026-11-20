// ml8-moe-quant.cuh -- Kronecker rotation + per-128 E4M3 activation quantizer for the
// ml8-4 MoE path (HIP, gfx1201 wave32).
//
// Rotation: Q = H_a (x) H_b, H_b the Sylvester Hadamard of size b (b = 512 for the x path with
// K = 2560, b = 128 for the h path with K = 640), H_a an F32 [a, a] matrix (a = 5).
// Index convention (matches GGML_OP_ML8_APPLY_ROTATION, ml8_build_sylvester_cpu in
// ggml/src/ggml-cpu/ops.cpp): row d = i*b + l, i in [0, a), l in [0, b). H_b[j][l] =
// (-1)^popcount(j & l) / sqrt(b), so H_b is symmetric and the FWHT below computes the same map.
//
// Exact f32 operation order (the CPU reference in tests/test-ml8-moe-quant.cpp replays this):
//   1. load: z[i][l] = (f32) x[t][i*b + l]               (bf16 -> f32 is an exact shift)
//   2. unnormalized FWHT per slice i, stages stride = 1, 2, 4, ..., b/2:
//        lower (bit stride clear): z' = z[l] + z[l ^ stride]
//        upper (bit stride set)  : z' = z[l ^ stride] - z[l]
//   3. normalize: w = z * inv_norm, inv_norm = (f32)(1.0 / sqrt((double) b))   (one rounding)
//   4. H_a mix (kronecker only), per lane l, in registers, sequential over i, fused:
//        y[k][l] = fma(H_a[i][k], w[i][l], y[k][l]) for i = 0..a-1, y starts at 0
//      block_hadamard (Q = I_a (x) H_b): y = w. none: identity, no steps 2-4 (y = x).
//   5. groups: G-wide group g = d / 128 of the ROTATED row (d = k*b + l). amax = max_d |y[d]|
//      (exact, order independent). s[g] = amax / 448, or 1.0 when amax == 0.
//   6. quantize: q[d] = fp8_e4m3_hw(y[d] / s[g]) (plain f32 division, not y * (1/s)).
//      fp8_e4m3_hw = fmed3(v, 448, -448), then v_cvt_pk_fp8_f32 (RNE, see below).
//   OUT == bf16: step 6 is replaced by out[d] = bf16_RNE(y[d]) (no scales).
// Steps 2-3 use single ops (__fadd_rn/__fmul_rn), and step 4 is __fmaf_rn / std::fmaf, so the
// result does not depend on FMA contraction. e4m3_rne_satfinite is the software reference.
//
// Rotation-kind semantics (explicit; see the report for why this is not implicit in h_a):
//   ML8Q_ROT_NONE            no rotation, h_a ignored (the spec's "h_a == NULL").
//   ML8Q_ROT_KRON            Q = H_a (x) H_b, h_a required (non-NULL).
//   ML8Q_ROT_BLOCK_HADAMARD  Q = I_a (x) H_b, h_a ignored. This is what GGML_OP_ML8_APPLY_ROTATION
//                            and GGML_OP_FP8_QUANT_ROT (kind 2) mean by h_a == NULL; callers
//                            porting from those ops must pass this kind explicitly.
//
// Launches are capture-safe: kernel launches only, no syncs, no allocations, grid = T (or S).
// The launchers return hipErrorInvalidValue for unsupported shapes (a != 5, b not in {128, 512},
// KRON without h_a) and hipSuccess for T == 0.
//
// Build note: this header is HIP-only (includes <hip/hip_runtime.h>). The matching .cu lives in
// this directory and is NOT picked up by ggml/src/ggml-cuda/CMakeLists.txt, whose file(GLOB) is
// not recursive; it must be added to the build explicitly.

#pragma once

#include "ml8-moe-route-dev.cuh"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace ml8moe {

enum ml8q_rot_kind : int {
    ML8Q_ROT_NONE           = 0,
    ML8Q_ROT_KRON           = 1,
    ML8Q_ROT_BLOCK_HADAMARD = 2,
};

// Quantization group width (elements per scale) on the rotated row.
constexpr int ML8Q_GROUP = 128;

// Fixed shapes used by the MoE path.
constexpr int ML8Q_A      = 5;     // a_dim
constexpr int ML8Q_B_X    = 512;   // b_dim for x  (K = 2560)
constexpr int ML8Q_B_H    = 128;   // b_dim for h  (K = 640)
constexpr int ML8Q_K_X    = ML8Q_A * ML8Q_B_X;   // 2560
constexpr int ML8Q_K_H    = ML8Q_A * ML8Q_B_H;   // 640

// 1/sqrt(b) rounded once to f32 from a double. Both the kernel argument and the host reference
// use this exact value.
inline float inv_norm(int b) {
    return (float) (1.0 / std::sqrt((double) b));
}

// bf16 bit pattern -> f32 (exact).
__host__ __device__ inline float bf16_bits_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

// Tag type: x is a packed ml8_4 wire buffer (18 B per 32 values), not an array of wire4_x. Only the
// *_w4 launchers below use it; the rotation body dequantizes each element in place.
struct wire4_x { uint8_t b; };

__host__ __device__ inline float to_f32(float v) { return v; }
__host__ __device__ inline float to_f32(uint16_t v) { return bf16_bits_to_f32(v); }

// f32 -> OCP E4M3fn, round-to-nearest-even, saturating to +-448 (no inf; NaN -> 0x7F/0xFF).
// Software implementation (the gfx12 v_cvt_pk_fp8_f32 rounding/saturation is not relied on).
// Exact: every step is either a power-of-two scaling or an rintf (RNE in both host and device).
//   |v| >= 448 (incl. inf)  -> 448 (code 0x7E)
//   |v| <  2^-6             -> subnormal grid, step 2^-9: code = rint(|v| * 512)  (8 == 2^-6, 0x08)
//   otherwise               -> r = rint(|v| * 2^(3-E)) in [8,16], code = ((E+7) << 3) + (r - 8)
//                              (r == 16 carries into the exponent field)
__host__ __device__ inline uint8_t e4m3_rne_satfinite(float v) {
    uint32_t bits;
    __builtin_memcpy(&bits, &v, sizeof(bits));
    const uint32_t sbit = (bits >> 31) << 7;
    const uint32_t mag  = bits & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) {
        return (uint8_t) (sbit | 0x7Fu);
    }
    if (mag >= 0x43E00000u) {                 // 448.0f
        return (uint8_t) (sbit | 0x7Eu);
    }
    float av;
    __builtin_memcpy(&av, &mag, sizeof(av));
    if (mag < 0x3C800000u) {                  // 2^-6
        return (uint8_t) (sbit | (uint32_t) rintf(av * 512.0f));
    }
    const uint32_t E = (mag >> 23) - 127u;    // -6 .. 8
    const uint32_t p2_bits = (127u + 3u - E) << 23;
    float p2;
    __builtin_memcpy(&p2, &p2_bits, sizeof(p2));
    const uint32_t r = (uint32_t) rintf(av * p2);   // 8 .. 16
    return (uint8_t) (sbit | ((E + 7u) << 3) + (r - 8u));
}

// Hardware e4m3 (gfx12 v_cvt_pk_fp8_f32). Device only. Verified with
// __builtin_amdgcn_cvt_pk_fp8_f32(float, float, unsigned, bool) -> unsigned, word 0 when
// the bool is false (ROCm clang; used by ck/type_convert.hpp and ml8.cu). Lowers to
// v_cvt_pk_fp8_f32 on gfx1201 (compile probe). fp8_e4m3_hw clamps to +-448 first (fmed3), so the
// cvt only sees |v| <= 448. fp8_e4m3_hw_raw skips the clamp (equivalence test only).
__device__ uint8_t fp8_e4m3_hw(float v);
__device__ uint8_t fp8_e4m3_hw_raw(float v);
#if defined(__HIP_DEVICE_COMPILE__)
__device__ inline uint8_t fp8_e4m3_hw(float v) {
    const float c = __builtin_amdgcn_fmed3f(v, 448.0f, -448.0f);
    return (uint8_t) (__builtin_amdgcn_cvt_pk_fp8_f32(c, 0.0f, 0u, false) & 0xFFu);
}
__device__ inline uint8_t fp8_e4m3_hw_raw(float v) {
    return (uint8_t) (__builtin_amdgcn_cvt_pk_fp8_f32(v, 0.0f, 0u, false) & 0xFFu);
}
#endif

// Launchers. x is [T][K] row-major (K = a*b), h_a is [a][a] F32 (KRON only), aq is [T][K] E4M3,
// scales is [T][K/128] F32. dbg_rot is an optional [T][K] F32 dump of the rotated, pre-quant
// values (nullptr to skip); used by the test for the bitwise rotation check.
hipError_t rot_quant_launch(const float * x, const float * h_a, uint8_t * aq, float * scales,
                            float * dbg_rot, int T, int a, int b, ml8q_rot_kind kind,
                            hipStream_t stream);
hipError_t rot_quant_launch(const uint16_t * x, const float * h_a, uint8_t * aq, float * scales,
                            float * dbg_rot, int T, int a, int b, ml8q_rot_kind kind,
                            hipStream_t stream);

// rot_quant_x: x [T][2560] f32 or bf16 (bits as uint16_t), a = 5, b = 512.
hipError_t rot_quant_x(const float * x, const float * h_a, uint8_t * aq, float * scales,
                       float * dbg_rot, int T, ml8q_rot_kind kind, hipStream_t stream);
hipError_t rot_quant_x(const uint16_t * x, const float * h_a, uint8_t * aq, float * scales,
                       float * dbg_rot, int T, ml8q_rot_kind kind, hipStream_t stream);

// rot_quant_h: x [S][640] bf16 (bits as uint16_t), a = 5, b = 128.
hipError_t rot_quant_h(const uint16_t * x, const float * h_a, uint8_t * aq, float * scales,
                       float * dbg_rot, int S, ml8q_rot_kind kind, hipStream_t stream);

// bf16 output (decode path, no fp8, no scales): out_bf16 [T][K] = bf16_RNE(rotated row).
// bf16 RNE is the compiler's (__bf16) cast, which lowers to integer RNE on gfx1201 (no hw bf16
// cvt is emitted for gfx1201; probe-verified).
hipError_t rot_bf16_launch(const float * x, const float * h_a, uint16_t * out_bf16, float * dbg_rot,
                           int T, int a, int b, ml8q_rot_kind kind, hipStream_t stream);
hipError_t rot_bf16_launch(const uint16_t * x, const float * h_a, uint16_t * out_bf16, float * dbg_rot,
                           int T, int a, int b, ml8q_rot_kind kind, hipStream_t stream);
hipError_t rot_bf16_x(const float * x, const float * h_a, uint16_t * out_bf16, float * dbg_rot, int T,
                      ml8q_rot_kind kind, hipStream_t stream);
hipError_t rot_bf16_x(const uint16_t * x, const float * h_a, uint16_t * out_bf16, float * dbg_rot, int T,
                      ml8q_rot_kind kind, hipStream_t stream);
hipError_t rot_bf16_h(const uint16_t * x, const float * h_a, uint16_t * out_bf16, float * dbg_rot, int S,
                      ml8q_rot_kind kind, hipStream_t stream);

// Fused: the small-path route sort r (S = T * top_k <= 1024, one workgroup) and rot_bf16_x / rot_quant_x
// in ONE launch, grid T + 1 (block T sorts). Same outputs as ml8_moe_route_sort followed by the unfused
// rotation, bit for bit. T >= 1 required. The route outputs (sorted, off, inv, n_invalid) are written by
// block T, so they are only valid after the launch completes.
hipError_t rot_bf16_x_route(const float * x, const float * h_a, uint16_t * out_bf16, int T,
                            ml8q_rot_kind kind, const ml8_moe::route_small_args & r, hipStream_t stream);
hipError_t rot_bf16_x_route(const uint16_t * x, const float * h_a, uint16_t * out_bf16, int T,
                            ml8q_rot_kind kind, const ml8_moe::route_small_args & r, hipStream_t stream);
hipError_t rot_quant_x_route(const float * x, const float * h_a, uint8_t * aq, float * scales, int T,
                             ml8q_rot_kind kind, const ml8_moe::route_small_args & r, hipStream_t stream);
hipError_t rot_quant_x_route(const uint16_t * x, const float * h_a, uint8_t * aq, float * scales, int T,
                             ml8q_rot_kind kind, const ml8_moe::route_small_args & r, hipStream_t stream);

// Same as rot_bf16_x_route / rot_quant_x_route, but x is the packed ml8_4 wire buffer of the [T][2560] input
// (WP_WORKER_FUSED_DECODE): the dequant (identical to ml8_4_dequantize) happens in the rotation load, so the
// separate unpack kernel and the f32 x tensor are not needed.
hipError_t rot_bf16_x_route_w4(const wire4_x * x, const float * h_a, uint16_t * out_bf16, int T,
                               ml8q_rot_kind kind, const ml8_moe::route_small_args & r, hipStream_t stream);
hipError_t rot_quant_x_route_w4(const wire4_x * x, const float * h_a, uint8_t * aq, float * scales, int T,
                                ml8q_rot_kind kind, const ml8_moe::route_small_args & r, hipStream_t stream);

}  // namespace ml8moe
