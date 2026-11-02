// test-e4m3-decoders-gpu — exhaustive check of the HIP device OCP e4m3fn (fp8 E4M3) codecs.
//
// GPU RULE: runs ONLY on the RX 9070 XT. Device 0 must be the 9070 (run with
// HIP_VISIBLE_DEVICES=1); the test aborts otherwise. Never run on the R9700.
//
// The device functions below are verbatim copies of the file-local __device__ helpers in
// the production sources (cited above each copy). They are not exported symbols, so the
// test compiles the same bit-level code and launches it, one kernel per decoder/encoder.
// If a production helper changes, update its copy here (the cited line is the source).
//
// Reference (OCP e4m3fn, no infinities, S.1111.111 = NaN):
//   e == 0 : (-1)^s * m * 2^-9
//   e == 15, m == 7 : NaN
//   otherwise : (-1)^s * (1 + m/8) * 2^(e-7)
//
// Device decoders, all 256 bytes:  see the table in main().
// Device encoders, finite inputs (midpoints, one-ulp neighbours, saturation, random sweep),
// compared with the exact RNE reference. Also checks the gfx12 hardware converter
// __builtin_amdgcn_cvt_pk_fp8_f32 against the same reference.
//
// Prints "GPU E4M3 DECODERS OK" and exits 0 on success.

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CHECK_HIP(call)                                                              \
    do {                                                                             \
        hipError_t _e = (call);                                                      \
        if (_e != hipSuccess) {                                                      \
            std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(_e),   \
                         __FILE__, __LINE__);                                        \
            std::exit(2);                                                            \
        }                                                                            \
    } while (0)

// ---------------------------------------------------------------------------
// Verbatim device copies (decoders)
// ---------------------------------------------------------------------------

// ggml/src/ggml-cuda/dequantize.cuh: ggml_cuda_e4m3fn_to_fp32 (ML8_FP8 / FP8_B128 get_rows, convert, ml8.cu repack)
static __device__ __forceinline__ float t_ggml_cuda_e4m3fn_to_fp32(uint8_t b) {
    const uint32_t s = (b >> 7) & 1u;
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 0x7u;

    if (e == 0u && m == 0u) {
        const uint32_t bits = s << 31;
        float f; __builtin_memcpy(&f, &bits, 4); return f;
    }
    if (e == 15u && m == 7u) {
        const uint32_t bits = (s << 31) | (0xFFu << 23) | (1u << 22);
        float f; __builtin_memcpy(&f, &bits, 4); return f;
    }
    if (e == 0u) {
        // Subnormal: (-1)^s * m * 2^-9  →  normalise for fp32
        const int lead = (m >= 4) ? 2 : (m >= 2) ? 1 : 0;
        const uint32_t mant_norm = (m << (3 - lead)) & 0x7u;
        const int exp_un  = lead - 9;
        const uint32_t exp_fp32 = (uint32_t)(exp_un + 127);
        const uint32_t bits = (s << 31) | (exp_fp32 << 23) | (mant_norm << 20);
        float f; __builtin_memcpy(&f, &bits, 4); return f;
    }
    const uint32_t exp_fp32 = e + 120u;
    const uint32_t bits = (s << 31) | (exp_fp32 << 23) | (m << 20);
    float f; __builtin_memcpy(&f, &bits, 4); return f;
}

// ggml/src/ggml-cuda/ml8.cu: ml8_fp8_e4m3_to_fp32 (ML8_4 LUT GEMV / dequant / get_rows)
static __device__ __forceinline__ float t_ml8_fp8_e4m3_to_fp32(uint8_t b) {
    // Standard E4M3: bias=7, m=3 bits. NaN at S.1111.111.
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t exp_b = (b >> 3) & 0xFu;
    const uint32_t mant = b & 0x7u;
    if (exp_b == 0) {
        // Zero or subnormal: (-1)^s * mant * 2^-9 (OCP e4m3fn; no implicit leading 1).
        const float v = (float) mant * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    if (exp_b == 15 && mant == 7) {
        return __builtin_nanf("");
    }
    const int e_real = (int) exp_b - 7;
    const float frac = 1.0f + (float) mant * (1.0f / 8.0f);
    float v;
    v = frac * exp2f((float) e_real);
    return sign ? -v : v;
}

// ggml/src/ggml-cuda/mmq-load-tiles.cuh: ml8_4_e4m3_to_f32 (ML8_4 mmq LUT; no NaN slot handling)
static __device__ __forceinline__ float t_ml8_4_e4m3_to_f32(const uint8_t b) {
    const uint32_t s = b >> 7, e = (b >> 3) & 0xF, m = b & 0x7;
    const float    v = e == 0 ? ldexpf((float) m, -9) : __uint_as_float(((e + 120u) << 23) | (m << 20));
    return s ? -v : v;
}

// ggml/src/ggml-cuda/ml8_3_generic.cu: ml83_e4m3_to_f32 (ML8_3 generic GEMM)
static __device__ __forceinline__ float t_ml83_e4m3_to_f32(uint8_t b) {
    const float sgn = (b & 0x80) ? -1.0f : 1.0f;
    const int   e   = (b >> 3) & 0xF;
    const int   m   = b & 0x7;
    if (e == 0) {
        return sgn * (float) m * 0.001953125f;   // 2^-9
    }
    if (e == 15 && m == 7) {
        return __builtin_nanf("");
    }
    return sgn * ldexpf(1.0f + (float) m * 0.125f, e - 7);
}

// ggml/src/ggml-cuda/allreduce-ml8.cuh: ml8_e4m3_to_f32 (ml8-8 wire codec; no NaN slot handling)
static __device__ __forceinline__ float t_ml8_e4m3_to_f32(uint8_t b) {
    const int s = (b >> 7) & 1;
    const int e = (b >> 3) & 0xF;
    const int m = b & 0x7;
    const float v = (e == 0) ? (1.0f / 64.0f) * ((float) m / 8.0f)
                             : exp2f((float) (e - 7)) * (1.0f + (float) m / 8.0f);
    return s ? -v : v;
}

// ggml/src/ggml-cuda/mt_pagedattn_aiter.cu: fp8_e4m3_to_fp32_aiter (turbo4 fp8 KV scatter LUT; no NaN)
static __device__ __forceinline__ float t_fp8_e4m3_to_fp32_aiter(uint8_t b) {
    int sign = (b >> 7) & 1;
    int e    = (b >> 3) & 0xF;
    int m    = b & 0x7;
    float v  = (e == 0) ? (1.0f / 64.0f) * (m / 8.0f)
                        : __builtin_amdgcn_ldexp(1.0f + m / 8.0f, e - 7);
    return sign ? -v : v;
}

// ggml/src/ggml-cuda/mt_pagedattn_turbo_fp8.cuh: mt_turbo_fp8::e4m3_to_fp32 (no NaN)
static __device__ __forceinline__ float t_turbo_fp8_e4m3_to_fp32(uint8_t b) {
    int sign = (b >> 7) & 1;
    int e    = (b >> 3) & 0xF;
    int m    = b & 0x7;
    float v;
    if (e == 0) v = (1.0f / 64.0f) * (m / 8.0f);
    else        v = __builtin_amdgcn_ldexp(1.0f + m / 8.0f, e - 7);
    return sign ? -v : v;
}

// ggml/src/ggml-cuda/mt_pagedattn_wmma_fp8.cu: wmma_fp8_scatter_detail::e4m3_to_fp32 (no NaN)
static __device__ __forceinline__ float t_wmma_fp8_e4m3_to_fp32(uint8_t b) {
    int sign = (b >> 7) & 1;
    int e    = (b >> 3) & 0xF;
    int m    = b & 0x7;
    float v  = (e == 0) ? (1.0f / 64.0f) * (m / 8.0f)
                        : __builtin_amdgcn_ldexp(1.0f + m / 8.0f, e - 7);
    return sign ? -v : v;
}

// ggml/src/ggml-cuda/set-rows.cu: fp8_e4m3_byte_to_fp32_dev (turbo-FP8 cache LUT; no NaN)
static __device__ __forceinline__ float t_fp8_e4m3_byte_to_fp32_dev(uint8_t b) {
    int sign = (b >> 7) & 1;
    int e    = (b >> 3) & 0xF;
    int m    = b & 0x7;
    float v  = (e == 0) ? (1.0f / 64.0f) * (m / 8.0f)
                        : __builtin_amdgcn_ldexp(1.0f + m / 8.0f, e - 7);
    return sign ? -v : v;
}

// ---------------------------------------------------------------------------
// Verbatim device copies (encoders)
// ---------------------------------------------------------------------------

// ggml/src/ggml-cuda/ml8.cu: ml8_fp32_to_e4m3 (ML8 activation quantizer)
static __device__ __forceinline__ uint8_t t_ml8_fp32_to_e4m3(float xv) {
    uint32_t bits;
    memcpy(&bits, &xv, 4);
    const uint32_t sign  = (bits >> 31) & 1u;
    const uint32_t exp_b = (bits >> 23) & 0xFFu;
    const uint32_t mant  = bits & 0x7FFFFFu;

    if (exp_b == 0xFFu) {
        return (uint8_t)((sign << 7) | 0x7Fu);
    }
    if (exp_b == 0) {
        return (uint8_t)(sign << 7);
    }

    const int32_t e_un = (int32_t) exp_b - 127;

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
            if (e_out > 15) {
                return (uint8_t)((sign << 7) | (0xFu << 3) | 0x6u);
            }
        }
        if (e_out == 15 && m_e4m3 == 7) m_e4m3 = 6;
        return (uint8_t)((sign << 7) | (e_out << 3) | m_e4m3);
    }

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

// ggml/src/ggml-cuda/mt_pagedattn_r4d_scatter.cu: r4d_f32_to_e4m3fn_sw (libr4d paged-fp8 KV scatter)
static __device__ __forceinline__ uint8_t t_r4d_f32_to_e4m3fn_sw(float xv) {
    uint32_t bits;
    memcpy(&bits, &xv, 4);
    const uint32_t sign  = (bits >> 31) & 1u;
    const uint32_t exp_b = (bits >> 23) & 0xFFu;
    const uint32_t mant  = bits & 0x7FFFFFu;

    if (exp_b == 0xFFu) {
        return (uint8_t) ((sign << 7) | 0x7Fu);
    }
    if (exp_b == 0) {
        return (uint8_t) (sign << 7);
    }

    const int32_t e_un = (int32_t) exp_b - 127;

    if (e_un >= 9 || (e_un == 8 && mant >= 0x600000u)) {
        return (uint8_t) ((sign << 7) | (0xFu << 3) | 0x6u);
    }

    if (e_un >= -6) {
        const uint32_t e_e4m3 = (uint32_t) (e_un + 7);
        const uint32_t guard  = (mant >> 19) & 1u;
        const uint32_t sticky = (mant & ((1u << 19) - 1)) != 0 ? 1u : 0u;
        const uint32_t lsb    = (mant >> 20) & 1u;
        uint32_t       m_e4m3 = (mant >> 20) & 0x7u;
        if (guard && (sticky || lsb)) m_e4m3 += 1;
        uint32_t e_out = e_e4m3;
        if (m_e4m3 == 8) {
            m_e4m3 = 0;
            e_out += 1;
            if (e_out > 15) {
                return (uint8_t) ((sign << 7) | (0xFu << 3) | 0x6u);
            }
        }
        if (e_out == 15 && m_e4m3 == 7) m_e4m3 = 6;
        return (uint8_t) ((sign << 7) | (e_out << 3) | m_e4m3);
    }

    const int32_t shift = 23 - (e_un + 9);
    if (shift > 31) {
        return (uint8_t) (sign << 7);
    }
    const uint32_t implicit = (1u << 23) | mant;
    const uint32_t guard    = (implicit >> (shift - 1)) & 1u;
    const uint32_t sticky   = (implicit & ((1u << (shift - 1)) - 1)) != 0 ? 1u : 0u;
    uint32_t       m_e4m3   = implicit >> shift;
    const uint32_t lsb      = m_e4m3 & 1u;
    if (guard && (sticky || lsb)) m_e4m3 += 1;

    if (m_e4m3 >= 8) {
        return (uint8_t) ((sign << 7) | (1u << 3));
    }
    return (uint8_t) ((sign << 7) | m_e4m3);
}

// ggml/src/ggml-cuda/allreduce-ml8.cuh: ml8_f32_to_e4m3 (ml8-8 wire codec; finite inputs only)
static __device__ __forceinline__ uint8_t t_ml8_f32_to_e4m3(float x) {
    const uint32_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    float a = fabsf(x);
    if (!(a > 0.0f))      return (uint8_t) sign;              // zero / NaN-free input
    if (a >= 448.0f)      return (uint8_t) (sign | 0x7Eu);    // saturate to max finite
    if (a < 0.015625f) {                                       // subnormal: 2^-6 threshold
        const int m = (int) rintf(a / 0.001953125f);           // 2^-9 step
        return (uint8_t) (sign | (uint32_t) min(m, 8));
    }
    int e = (int) floorf(log2f(a));
    e = max(-6, min(e, 8));
    float step = exp2f((float) (e - 3));
    int   m    = (int) rintf(a / step) - 8;                    // implicit leading 1
    if (m > 7) { m = 0; e += 1; }                              // mantissa carry
    if (e > 8) return (uint8_t) (sign | 0x7Eu);
    return (uint8_t) (sign | ((uint32_t) (e + 7) << 3) | (uint32_t) (m & 7));
}

// ---------------------------------------------------------------------------
// Kernels: one per function under test
// ---------------------------------------------------------------------------
#define DEFINE_DEC_KERNEL(name, fn)                                                   \
    __global__ void name(const uint8_t * in, float * out, int n) {                    \
        const int i = blockIdx.x * blockDim.x + threadIdx.x;                          \
        if (i < n) out[i] = fn(in[i]);                                                \
    }
#define DEFINE_ENC_KERNEL(name, fn)                                                   \
    __global__ void name(const float * in, uint8_t * out, int n) {                    \
        const int i = blockIdx.x * blockDim.x + threadIdx.x;                          \
        if (i < n) out[i] = fn(in[i]);                                                \
    }

DEFINE_DEC_KERNEL(k_dec_ggml_cuda_e4m3fn,  t_ggml_cuda_e4m3fn_to_fp32)
DEFINE_DEC_KERNEL(k_dec_ml8_fp8,           t_ml8_fp8_e4m3_to_fp32)
DEFINE_DEC_KERNEL(k_dec_ml8_4_mmq,         t_ml8_4_e4m3_to_f32)
DEFINE_DEC_KERNEL(k_dec_ml83_generic,      t_ml83_e4m3_to_f32)
DEFINE_DEC_KERNEL(k_dec_allreduce_ml8,     t_ml8_e4m3_to_f32)
DEFINE_DEC_KERNEL(k_dec_aiter_turbo,       t_fp8_e4m3_to_fp32_aiter)
DEFINE_DEC_KERNEL(k_dec_turbo_fp8,         t_turbo_fp8_e4m3_to_fp32)
DEFINE_DEC_KERNEL(k_dec_wmma_fp8,          t_wmma_fp8_e4m3_to_fp32)
DEFINE_DEC_KERNEL(k_dec_set_rows,          t_fp8_e4m3_byte_to_fp32_dev)

DEFINE_ENC_KERNEL(k_enc_ml8_fp32,          t_ml8_fp32_to_e4m3)
DEFINE_ENC_KERNEL(k_enc_r4d_sw,            t_r4d_f32_to_e4m3fn_sw)
DEFINE_ENC_KERNEL(k_enc_allreduce_ml8,     t_ml8_f32_to_e4m3)

// gfx12 hardware converter, same clamp as ml8.cu fp8_quant_rot_pack4_hw / r4d_f16x2_to_e4m3fn.
__global__ void k_enc_hw_cvt(const float * in, uint8_t * out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = fminf(fmaxf(in[i], -448.0f), 448.0f);
#if defined(__gfx1200__) || defined(__gfx1201__)
        out[i] = (uint8_t) (__builtin_amdgcn_cvt_pk_fp8_f32(x, 0.0f, 0, false) & 0xFF);
#else
        out[i] = 0xFFu;
#endif
    }
}

// ---------------------------------------------------------------------------
// Host reference (exact) and harness
// ---------------------------------------------------------------------------
static double ref_decode(uint8_t c) {
    const int s = (c >> 7) & 1;
    const int e = (c >> 3) & 0xF;
    const int m = c & 0x7;
    if (e == 15 && m == 7) {
        return std::nan("");
    }
    const double v = (e == 0) ? (double) m * std::ldexp(1.0, -9)
                              : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
    return s ? -v : v;
}

// Nearest finite magnitude, ties to even code, saturate at 448. Finite inputs only.
static uint8_t ref_encode(float x) {
    const uint8_t sign = std::signbit(x) ? 0x80u : 0x00u;
    const double  a    = std::fabs((double) x);
    if (a >= 448.0) {
        return (uint8_t) (sign | 0x7Eu);
    }
    int    best   = 0;
    double best_d = a;
    for (int c = 1; c <= 0x7E; ++c) {
        const double d = std::fabs(a - ref_decode((uint8_t) c));
        if (d < best_d || (d == best_d && (c & 1) == 0)) {
            best_d = d;
            best   = c;
        }
    }
    return (uint8_t) (sign | best);
}

template <typename K>
static void run_dec(K kern, const uint8_t * d_in, float * d_out, int n) {
    const int threads = 256;
    hipLaunchKernelGGL(kern, dim3((n + threads - 1) / threads), dim3(threads), 0, 0, d_in, d_out, n);
    CHECK_HIP(hipGetLastError());
    CHECK_HIP(hipDeviceSynchronize());
}

template <typename K>
static void run_enc(K kern, const float * d_in, uint8_t * d_out, int n) {
    const int threads = 256;
    hipLaunchKernelGGL(kern, dim3((n + threads - 1) / threads), dim3(threads), 0, 0, d_in, d_out, n);
    CHECK_HIP(hipGetLastError());
    CHECK_HIP(hipDeviceSynchronize());
}

static int n_fail = 0;

// Decoder check. nan_ok: the function maps S.1111.111 to NaN; otherwise that byte is not checked.
#define CHECK_DECODER(kern, nan_ok)                                                    \
    do {                                                                               \
        uint8_t * d_in = nullptr; float * d_out = nullptr;                             \
        CHECK_HIP(hipMalloc(&d_in, 256));                                              \
        CHECK_HIP(hipMalloc(&d_out, 256 * sizeof(float)));                             \
        uint8_t h_in[256];                                                             \
        for (int i = 0; i < 256; ++i) h_in[i] = (uint8_t) i;                           \
        CHECK_HIP(hipMemcpy(d_in, h_in, 256, hipMemcpyHostToDevice));                  \
        run_dec(kern, d_in, d_out, 256);                                               \
        float h_out[256];                                                              \
        CHECK_HIP(hipMemcpy(h_out, d_out, sizeof(h_out), hipMemcpyDeviceToHost));      \
        int bad = 0;                                                                   \
        for (int i = 0; i < 256; ++i) {                                                \
            const double want = ref_decode((uint8_t) i);                               \
            if (std::isnan(want)) {                                                    \
                if (!(nan_ok)) continue;                                               \
                if (!std::isnan(h_out[i])) { bad++; std::printf("    0x%02x: got=%.9g want=NaN\n", i, h_out[i]); } \
                continue;                                                              \
            }                                                                          \
            if ((double) h_out[i] != want) {                                           \
                if (bad < 8) std::printf("    0x%02x: got=%.9g want=%.9g\n", i, h_out[i], want); \
                bad++;                                                                 \
            }                                                                          \
        }                                                                              \
        std::printf("  %-28s decode 256 bytes: %s (%d mismatches)%s\n", #kern, bad ? "FAIL" : "ok", bad, \
                    (nan_ok) ? "" : "  [NaN byte not checked: decoder has no NaN slot]");  \
        if (bad) n_fail++;                                                             \
        CHECK_HIP(hipFree(d_in));                                                      \
        CHECK_HIP(hipFree(d_out));                                                     \
    } while (0)

int main(void) {
    int n_dev = 0;
    CHECK_HIP(hipGetDeviceCount(&n_dev));
    if (n_dev < 1) {
        std::printf("no HIP device visible\n");
        return 1;
    }
    CHECK_HIP(hipSetDevice(0));
    hipDeviceProp_t prop;
    CHECK_HIP(hipGetDeviceProperties(&prop, 0));
    std::printf("# device 0: %s (%s)\n", prop.name, prop.gcnArchName);
    if (std::string(prop.name).find("9070") == std::string::npos) {
        std::printf("GPU RULE: device 0 is '%s', not the RX 9070 XT. Run with HIP_VISIBLE_DEVICES=1. Aborting.\n", prop.name);
        return 1;
    }

    std::printf("\n# device decoders: all 256 bytes vs exact OCP e4m3fn reference\n");
    CHECK_DECODER(k_dec_ggml_cuda_e4m3fn, true);
    CHECK_DECODER(k_dec_ml8_fp8,          true);
    CHECK_DECODER(k_dec_ml83_generic,     true);
    CHECK_DECODER(k_dec_ml8_4_mmq,        false);
    CHECK_DECODER(k_dec_allreduce_ml8,    false);
    CHECK_DECODER(k_dec_aiter_turbo,      false);
    CHECK_DECODER(k_dec_turbo_fp8,        false);
    CHECK_DECODER(k_dec_wmma_fp8,         false);
    CHECK_DECODER(k_dec_set_rows,         false);

    // Encoder inputs: midpoints of every adjacent pair of positive finite codes (both signs),
    // their one-ulp neighbours, zeros, saturation, and a seeded log-uniform random sweep.
    std::vector<float> x;
    for (int c = 0; c <= 0x7D; ++c) {
        const float lo  = (float) ref_decode((uint8_t) c);
        const float hi  = (float) ref_decode((uint8_t) (c + 1));
        const float mid = 0.5f * (lo + hi);
        for (float v : {mid, -mid, std::nextafter(mid, 0.0f), std::nextafter(mid, 1e30f),
                        std::nextafter(-mid, 0.0f), std::nextafter(-mid, -1e30f)}) {
            x.push_back(v);
        }
    }
    for (float v : {0.0f, -0.0f, 448.0f, -448.0f, 460.0f, 1e9f, -1e9f, 1.0f / 1024, -1.0f / 1024, 1.0f / 512 * 0.9f}) {
        x.push_back(v);
    }
    std::mt19937 rng(0x0e43u);
    std::uniform_real_distribution<double> ulog(-14.0, 10.0);
    for (int i = 0; i < (1 << 18); ++i) {
        const double mag = std::pow(2.0, ulog(rng));
        x.push_back((float) ((rng() & 1) ? -mag : mag));
    }
    const int N = (int) x.size();
    std::vector<uint8_t> want(N);
    for (int i = 0; i < N; ++i) want[i] = ref_encode(x[i]);

    float * d_x = nullptr;
    uint8_t * d_y = nullptr;
    CHECK_HIP(hipMalloc(&d_x, N * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_y, N));
    CHECK_HIP(hipMemcpy(d_x, x.data(), N * sizeof(float), hipMemcpyHostToDevice));

    std::printf("\n# device encoders: %d finite inputs vs exact RNE reference (+-0 equivalent)\n", N);
    struct enc_run { const char * name; int which; };
    const enc_run runs[] = {
        {"ml8_fp32_to_e4m3 (ml8.cu)",              0},
        {"fp8_quant_rot (ml8.cu / radiance)",     0},
        {"r4d_f32_to_e4m3fn_sw (r4d scatter)",    1},
        {"ml8_f32_to_e4m3 (allreduce-ml8.cuh)",   2},
        {"__builtin_amdgcn_cvt_pk_fp8_f32 (hw)",  3},
    };
    for (const enc_run & r : runs) {
        switch (r.which) {
            case 0: run_enc(k_enc_ml8_fp32,      d_x, d_y, N); break;
            case 1: run_enc(k_enc_r4d_sw,        d_x, d_y, N); break;
            case 2: run_enc(k_enc_allreduce_ml8, d_x, d_y, N); break;
            default: run_enc(k_enc_hw_cvt,       d_x, d_y, N); break;
        }
        std::vector<uint8_t> got(N);
        CHECK_HIP(hipMemcpy(got.data(), d_y, N, hipMemcpyDeviceToHost));
        int bad = 0;
        for (int i = 0; i < N; ++i) {
            if (x[i] == 0.0f) {
                if ((got[i] & 0x7Fu) != 0) { if (bad < 8) std::printf("    x=%.9g got=0x%02x want=0x%02x\n", x[i], got[i], want[i]); bad++; }
                continue;
            }
            if (got[i] != want[i]) {
                if (bad < 8) std::printf("    x=%.9g got=0x%02x want=0x%02x\n", x[i], got[i], want[i]);
                bad++;
            }
        }
        std::printf("  %-40s %s (%d mismatches)\n", r.name, bad ? "FAIL" : "ok", bad);
        if (bad) n_fail++;
    }
    CHECK_HIP(hipFree(d_x));
    CHECK_HIP(hipFree(d_y));

    if (n_fail) {
        std::printf("\nGPU E4M3 DECODERS FAILED: %d check group(s)\n", n_fail);
        return 1;
    }
    std::printf("\nGPU E4M3 DECODERS OK\n");
    return 0;
}
