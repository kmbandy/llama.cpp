// ml8-moe-ref.h -- host reference numerics for the fused ml8-4 MoE op (GGML_OP_ML8_MOE_FFN).
//
// Plain C++ (no HIP, no ggml). Every step below replays the exact f32 operation order of the GPU
// kernels in ggml/src/ggml-cuda/ml8-moe/, so the CPU op and the GPU op differ only by the f32 WMMA
// summation order inside one 64-K group. Consumers: ggml/src/ggml-cpu/ops.cpp (the op),
// tests/test-ml8-moe-{ffn,gemm,quant}.cpp.
//
// Compile with contraction off (a*b + c must not become an FMA): clang honours the pragmas below
// inside each function; GCC needs -ffp-contract=off on the consuming translation unit.
//
// Sections:
//   (a) E4M3 codec: encoder copied bit-for-bit from ml8-moe-quant.cuh (e4m3_rne_satfinite), plus a
//       decoder (exact, every byte).
//   (b) rotate + quantize a row: FWHT per a-slice, normalize, H_a mix (kron only), per-128 group
//       scale and e4m3 quantization (ml8-moe-quant.cuh steps 1-6).
//   (c) GEMM fold: per 64-K group P_g (double sum, cast to f32), per 128-K pair
//       v = P_even*s_even + P_odd*s_odd, acc += v*as (ml8-moe-gemm.cu, Pair fold).
//   (d) epilogues: swiglu with clamp -> bf16, down -> bf16, route combine -> bf16.
//
// Rotation kinds match ml8q_rot_kind in ml8-moe-quant.cuh.
#pragma once

#include "ml8-moe-rule.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ml8ref {

enum rot_kind : int {
    ROT_NONE           = 0,  // no rotation (h_a ignored; the op's h_a == NULL)
    ROT_KRON           = 1,  // Q = H_a (x) H_b, h_a required
    ROT_BLOCK_HADAMARD = 2,  // Q = I_a (x) H_b, h_a ignored
};

constexpr int kQuantGroup = 128;  // activation scale group (rotated row)
constexpr int kWeightGroup = 64;  // weight block / LUT group
constexpr int kMaxA = 64;         // upper bound on a (per-lane scratch in the H_a mix)

// ---------------------------------------------------------------------------
// (a) E4M3 codec
// ---------------------------------------------------------------------------

// f32 -> OCP E4M3fn, round-to-nearest-even, saturating to +-448 (no inf; NaN -> 0x7F/0xFF).
// Bit-for-bit copy of e4m3_rne_satfinite in ml8-moe-quant.cuh (keep the two identical).
inline uint8_t e4m3_rne_satfinite(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint32_t sbit = (bits >> 31) << 7;
    const uint32_t mag  = bits & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) {
        return (uint8_t) (sbit | 0x7Fu);
    }
    if (mag >= 0x43E00000u) {                 // 448.0f
        return (uint8_t) (sbit | 0x7Eu);
    }
    float av;
    std::memcpy(&av, &mag, sizeof(av));
    if (mag < 0x3C800000u) {                  // 2^-6
        return (uint8_t) (sbit | (uint32_t) std::rint(av * 512.0f));
    }
    const uint32_t E = (mag >> 23) - 127u;    // -6 .. 8
    const uint32_t p2_bits = (127u + 3u - E) << 23;
    float p2;
    std::memcpy(&p2, &p2_bits, sizeof(p2));
    const uint32_t r = (uint32_t) std::rint(av * p2);   // 8 .. 16
    return (uint8_t) (sbit | ((E + 7u) << 3) + (r - 8u));
}

// E4M3fn code -> f32 (exact). 0x7F/0xFF decode to NaN.
inline float e4m3_decode(uint8_t c) {
    const int      s = c >> 7;
    const int      e = (c >> 3) & 15;
    const int      m = c & 7;
    if (e == 15 && m == 7) {
        return std::nanf("");
    }
    const float v = e == 0 ? std::ldexp((float) m, -9)
                           : std::ldexp(1.0f + (float) m / 8.0f, e - 7);
    return s ? -v : v;
}

// ---------------------------------------------------------------------------
// bf16 helpers (round-to-nearest-even; NaN stays NaN, quieted). Same bits as the GPU kernels.
// ---------------------------------------------------------------------------

inline uint16_t bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t) ((u >> 16) | 0x40u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// f32 -> bf16 -> f32.
inline float bf16_round(float f) { return bf16_to_f32(bf16_rne(f)); }

// ---------------------------------------------------------------------------
// (b) Rotation and per-128 quantization of one row
// ---------------------------------------------------------------------------

// 1/sqrt(b) rounded once to f32 from a double (ml8-moe-quant.cuh inv_norm).
inline float inv_norm(int b) {
    return (float) (1.0 / std::sqrt((double) b));
}

// Rotate one row x[K], K = a*b, into y[K]. tmp: scratch of K floats. y and tmp must not alias
// each other or x. ROT_NONE copies x.
//
// Order (ml8-moe-quant.cuh steps 2-4):
//   2. unnormalized FWHT per a-slice i, strides 1, 2, ..., b/2:
//        lower (bit stride clear): z' = z[l] + z[l^stride]
//        upper (bit stride set)  : z' = z[l^stride] - z[l]
//   3. w = z * inv_norm(b)                                    (one rounding)
//   4. kron only, per lane l, sequential over i, starting from 0:
//        y[k][l] = fma(H_a[i][k], w[i][l], y) for i = 0..a-1, y starts at 0 (fmaf, one rounding)
//      block_hadamard: y = w.
// Quantize one rotated row y[K] (K % 128 == 0). Per 128-wide group g:
//   amax = max |y|, s[g] = amax/448 (1.0 if amax == 0), q = e4m3_rne_satfinite(y / s[g]).
// codes (nullable): E4M3 bytes [K]. q_dec (nullable): decoded q values [K] (f32).
// sc (nullable): scales [K/128].
inline void quant_row(const float* y, int K, uint8_t* codes, float* q_dec, float* sc) {
    for (int g = 0; g < K / kQuantGroup; g++) {
        const float* grp = y + g * kQuantGroup;
        float amax = 0.0f;
        for (int i = 0; i < kQuantGroup; i++) {
            const float av = std::fabs(grp[i]);
            amax = av > amax ? av : amax;
        }
        const float s = amax == 0.0f ? 1.0f : amax / 448.0f;
        if (sc) sc[g] = s;
        for (int i = 0; i < kQuantGroup; i++) {
            const uint8_t c = e4m3_rne_satfinite(grp[i] / s);
            if (codes) codes[g * kQuantGroup + i] = c;
            if (q_dec) q_dec[g * kQuantGroup + i] = e4m3_decode(c);
        }
    }
}

inline void rotate_row(const float* x, const float* ha, int a, int b, rot_kind kind, float* y, float* tmp) {
    const int K = a * b;
    if (kind == ROT_NONE) {
        std::memcpy(y, x, (size_t) K * sizeof(float));
        return;
    }
    if (a > kMaxA || (kind == ROT_KRON && !ha)) {
        std::abort();
    }
    std::memcpy(y, x, (size_t) K * sizeof(float));
    float* z  = y;
    float* nz = tmp;
    for (int stride = 1; stride < b; stride <<= 1) {
        for (int i = 0; i < a; i++) {
            for (int l = 0; l < b; l++) {
                const float v = z[i * b + l];
                const float p = z[i * b + (l ^ stride)];
                nz[i * b + l] = (l & stride) == 0 ? v + p : p - v;
            }
        }
        float* t = z;
        z  = nz;
        nz = t;
    }
    const float inv = inv_norm(b);
    if (kind == ROT_KRON) {
        for (int l = 0; l < b; l++) {
            float w[kMaxA];
            for (int i = 0; i < a; i++) {
                w[i] = z[i * b + l] * inv;
            }
            for (int k = 0; k < a; k++) {
                float s = 0.0f;
                for (int i = 0; i < a; i++) {
                    s = std::fmaf(ha[i * a + k], w[i], s);
                }
                y[k * b + l] = s;
            }
        }
    } else {
        for (int i = 0; i < K; i++) {
            y[i] = z[i] * inv;
        }
    }
}

// ---------------------------------------------------------------------------
// (c) GEMM fold (ml8-moe-gemm.cu, compute_pair / epilogue)
// ---------------------------------------------------------------------------

// P_g for one 64-K group: w[k] are the E4M3 LUT values of the group's codes (weight scale NOT
// applied), q[k] the decoded activations. Summed in double, k ascending, cast to f32.
inline float gemm_group_sum(const float* w, const float* q) {
    double acc = 0.0;
    for (int k = 0; k < kWeightGroup; k++) {
        acc += (double) w[k] * (double) q[k];
    }
    return (float) acc;
}

// bf16 activations, one 128-K pair (ml8-moe-gemm.cu, BF16 fold): v = fmaf(P_odd, s_odd,
// P_even*s_even), then acc = acc + v (plain add, no activation scale).
inline float gemm_fold_pair_bf16(float acc, float P_even, float s_even, float P_odd, float s_odd) {
    const float a = P_even * s_even;
    const float v = std::fma(P_odd, s_odd, a);
    return acc + v;
}

// bf16 activation row (ml8-moe-quant.cu rot_bf16_*): y is already rotated; each element becomes
// bf16 RNE (no scale). out may alias y.
inline void bf16_act_row(const float* y, int K, float* out) {
    for (int i = 0; i < K; i++) {
        out[i] = bf16_round(y[i]);
    }
}

// One 128-K pair: v = fmaf(P_odd, s_odd, P_even*s_even), then acc = fmaf(v, as, acc). The GPU
// kernel uses the same two __fmaf_rn calls. s_* are the weight block scales of the two groups, as
// the activation scale of the pair. Pairs must be applied in ascending order starting from acc = 0.
// bf16 activations pass as = 1.0f, which makes the second fmaf the plain add acc + v.
inline float gemm_fold_pair(float acc, float P_even, float s_even, float P_odd, float s_odd, float as) {
    const float a = P_even * s_even;
    const float v = std::fma(P_odd, s_odd, a);
    return std::fma(v, as, acc);
}

// ---------------------------------------------------------------------------
// (d) Epilogues
// ---------------------------------------------------------------------------

// gate/up epilogue: if clamp > 0: g = min(g, clamp), u = clamp(u, -clamp, clamp).
// h = bf16_rne(silu(g) * u), silu(g) = g / (1 + expf(-g)). Returns bf16 bits.
inline uint16_t swiglu_bf16(float g, float u, float clamp) {
    if (clamp > 0.0f) {
        g = g < clamp ? g : clamp;
        const float lo = u < -clamp ? -clamp : u;
        u = lo > clamp ? clamp : lo;
    }
    const float silu = g / (1.0f + std::exp(-g));
    const float hv   = silu * u;
    return bf16_rne(hv);
}

// down epilogue: bf16_rne(acc).
inline uint16_t down_bf16(float acc) { return bf16_rne(acc); }

// Route combine, one term: acc = fmaf(w, y, acc). The GPU combine uses __fmaf_rn(w, y, acc).
// Start from acc = 0 and apply the slots in ascending k.
inline float combine_term(float acc, float w, float y) {
    return std::fma(w, y, acc);
}

// Combine finish: optional add applied before rounding, then bf16_rne.
inline uint16_t combine_bf16(float acc, bool has_add, float add) {
    if (has_add) {
        acc = acc + add;
    }
    return bf16_rne(acc);
}

}  // namespace ml8ref
