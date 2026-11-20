// hc_prequant.cu -- elementwise ops around the HC low-rank GEMMs, fused into one kernel each.
// The GEMMs stay on the existing FP8_MUL_MAT path, which consumes an activation in the GGML_OP_FP8_QUANT_ROT (G=32)
// layout: per row K e4m3 bytes, then K/32 f32 group scales (row stride K + 4*K/32 bytes).
//   hc_silu_quant_up: lo = silu(scale_inv * down[o]) for o < lr, then quantize lo exactly as FP8_QUANT_ROT G=32:
//                     scale = max(amax/448, 1e-12), q = e4m3_rne(v * (1/scale)).
//                     Replaces ggml_scale + ggml_silu + ggml_fp8_quant_rot on the up-projection input.
// Same expressions as ggml (silu: x/(1+expf(-x)), scale: x*scale) and the ml8.cu G=32 quantizer, so the bytes are
// identical to the default chain's qrot for the same f32 input. Each thread owns one 32-group (amax is order-free).
#include "hc_prequant.cuh"

namespace {

// verbatim device port of ml8.cu fp8_quant_rot_f32_to_e4m3 (RNE e4m3, same rollover rule)
__device__ __forceinline__ uint8_t qrot_e4m3(float xv) {
    uint32_t bits;
    memcpy(&bits, &xv, 4);
    const uint32_t sign  = (bits >> 31) & 1u;
    const uint32_t exp_b = (bits >> 23) & 0xFFu;
    const uint32_t mant  = bits & 0x7FFFFFu;

    // NaN or Inf input → e4m3 NaN (S.1111.111).
    if (exp_b == 0xFFu) {
        return (uint8_t)((sign << 7) | 0x7Fu);
    }
    // Zero (and fp32 subnormals, which underflow to e4m3 zero).
    if (exp_b == 0) {
        return (uint8_t)(sign << 7);
    }

    const int32_t e_un = (int32_t) exp_b - 127;

    // Saturate to ±448 = e=15, m=6.
    if (e_un >= 9 || (e_un == 8 && mant >= 0x600000u)) {
        return (uint8_t)((sign << 7) | (0xFu << 3) | 0x6u);
    }

    if (e_un >= -6) {
        const uint32_t e_e4m3 = (uint32_t)(e_un + 7);
        const uint32_t guard  = (mant >> 19) & 1u;
        const uint32_t sticky = (mant & ((1u << 19) - 1)) != 0 ? 1u : 0u;
        const uint32_t lsb    = (mant >> 20) & 1u;
        uint32_t       m_e4m3 = (mant >> 20) & 0x7u;
        if (guard && (sticky || lsb)) m_e4m3 += 1;
        uint32_t e_out = e_e4m3;
        if (m_e4m3 == 8) {
            m_e4m3 = 0;
            e_out += 1;
            // Same rollover rule as the CPU reference (see comment
            // above) -- deliberately NOT the `> 15` fix ml8_fp32_to_e4m3 uses.
            if (e_out > 15) {
                return (uint8_t)((sign << 7) | (0xFu << 3) | 0x6u);
            }
        }
        if (e_out == 15 && m_e4m3 == 7) m_e4m3 = 6;
        return (uint8_t)((sign << 7) | (e_out << 3) | m_e4m3);
    }

    // Subnormal e4m3: |x| < 2^-6. m = round(|x| * 2^9) ∈ {0..7}.
    const int32_t shift = 23 - (e_un + 9);
    if (shift > 31) {
        return (uint8_t)(sign << 7);
    }
    const uint32_t implicit = (1u << 23) | mant;
    const uint32_t guard    = (implicit >> (shift - 1)) & 1u;
    const uint32_t sticky   = (implicit & ((1u << (shift - 1)) - 1)) != 0 ? 1u : 0u;
    uint32_t       m_e4m3   = implicit >> shift;
    const uint32_t lsb      = m_e4m3 & 1u;
    if (guard && (sticky || lsb)) m_e4m3 += 1;
    if (m_e4m3 >= 8) {
        return (uint8_t)((sign << 7) | (1u << 3));
    }
    return (uint8_t)((sign << 7) | m_e4m3);
}

}  // namespace

namespace hc_prequant {

// down: [T][O] f32 (O = lr + hc, first lr entries are the down GEMM output); out: [T][lr + 4*lr/32] bytes.
__global__ void hc_silu_quant_up_kernel(const float * __restrict__ down, int O, int lr, float scale_inv,
                                        uint8_t * __restrict__ out, int T) {
    const int G   = lr / 32;
    const int tok = blockIdx.x;
    const int g   = threadIdx.x;
    if (tok >= T || g >= G) return;
    const float * src = down + (int64_t) tok * O + g * 32;
    float v[32];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float x = src[j] * scale_inv;          // ggml_scale(1/hc)
        v[j] = x / (1.0f + expf(-x));                // ggml silu
        amax = fmaxf(amax, fabsf(v[j]));
    }
    const float scale = fmaxf(amax / 448.0f, 1e-12f);
    const float inv   = 1.0f / scale;
    uint8_t * row = out + (int64_t) tok * (lr + 4 * G);
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        row[g * 32 + j] = qrot_e4m3(v[j] * inv);
    }
    float * sc = reinterpret_cast<float *>(row + lr);
    sc[g] = scale;
}

void hc_silu_quant_up(const float * down, int O, int lr, int T, float inv_hc, uint8_t * out, hc_stream_t st) {
    const int G = lr / 32;
    hc_silu_quant_up_kernel<<<T, G, 0, st>>>(down, O, lr, inv_hc, out, T);
}

}  // namespace hc_prequant
