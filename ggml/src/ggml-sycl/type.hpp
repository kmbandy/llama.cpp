#pragma once

#include <sycl/sycl.hpp>
#include <cstdint>
#include <limits>

inline uint8_t float_to_e4m3(float f)
{
    // OCP e4m3fn: round-to-nearest-even, saturate to +-448, NaN -> S.1111.111, no infinities.
    // Same algorithm as quantize_row_f8_e4m3_ref (ggml-turbo-quant.c).
    const uint32_t bits = sycl::bit_cast<uint32_t>(f);
    const uint32_t sign = (bits >> 31) & 0x1u;
    const uint32_t exp  = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;

    if (sycl::isnan(f) || exp == 0xFFu) {
        return static_cast<uint8_t>((sign << 7) | 0x7Fu);
    }
    if (exp == 0) {                                // zero / fp32 subnormal -> e4m3 zero
        return static_cast<uint8_t>(sign << 7);
    }

    const int32_t e_un = static_cast<int32_t>(exp) - 127;
    if (e_un >= 9 || (e_un == 8 && mant >= 0x600000u)) {
        return static_cast<uint8_t>((sign << 7) | 0x7Eu);   // +-448
    }

    if (e_un >= -6) {                              // normal e4m3
        uint32_t e_out  = static_cast<uint32_t>(e_un + 7);
        const uint32_t guard  = (mant >> 19) & 0x1u;
        const uint32_t sticky = (mant & ((1u << 19) - 1)) != 0 ? 1u : 0u;
        const uint32_t lsb    = (mant >> 20) & 0x1u;
        uint32_t m      = (mant >> 20) & 0x7u;
        if (guard && (sticky || lsb)) m += 1;
        if (m == 8) { m = 0; e_out += 1; }
        if (e_out > 15) {
            return static_cast<uint8_t>((sign << 7) | 0x7Eu);
        }
        if (e_out == 15 && m == 7) m = 6;         // never synthesize NaN
        return static_cast<uint8_t>((sign << 7) | (e_out << 3) | m);
    }

    // subnormal e4m3: m = round(|f| * 2^9), m in {0..7}; m == 8 rounds up into 0x08 (2^-6)
    const int32_t shift = 23 - (e_un + 9);
    if (shift > 31) {
        return static_cast<uint8_t>(sign << 7);
    }
    const uint32_t implicit = (1u << 23) | mant;
    const uint32_t guard    = (implicit >> (shift - 1)) & 0x1u;
    const uint32_t sticky   = (implicit & ((1u << (shift - 1)) - 1)) != 0 ? 1u : 0u;
    uint32_t       m        = implicit >> shift;
    const uint32_t lsb      = m & 0x1u;
    if (guard && (sticky || lsb)) m += 1;
    return static_cast<uint8_t>((sign << 7) | m);
}

inline float e4m3_to_float(uint8_t x)
{
    if (x == 0) return 0.0f;

    uint8_t sign = (x >> 7) & 0x1u;
    uint8_t exp  = (x >> 3) & 0xFu;
    uint8_t mant = x & 0x7u;

    // NaN (NVIDIA uses 0x7F / 0xFF as NaN)
    if (exp == 0xF && mant != 0) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    if (exp == 0xF) {                     // 0x7F or 0xFF treated as NaN
        return std::numeric_limits<float>::quiet_NaN();
    }

    float val;

    if (exp == 0) {
        // Subnormal
        val = mant * (1.0f / 8.0f) * sycl::pow(2.0f, -6.0f);
    } else {
        // Normal: implicit leading 1 + bias 7
        val = (1.0f + mant / 8.0f) * sycl::pow(2.0f, static_cast<float>(exp) - 7.0f);
    }

    return sign ? -val : val;
}

// The actual type definition
struct __nv_fp8_e4m3 {
    uint8_t raw;

    __nv_fp8_e4m3() = default;

    explicit __nv_fp8_e4m3(float f) : raw(float_to_e4m3(f)) {}
    explicit __nv_fp8_e4m3(sycl::half h) : raw(float_to_e4m3(static_cast<float>(h))) {}

    operator float() const { return e4m3_to_float(raw); }
    operator sycl::half() const { return static_cast<sycl::half>(static_cast<float>(*this)); }

    // Allow direct access for vector loads/stores
    operator uint8_t&() { return raw; }
    operator uint8_t() const { return raw; }
};

using __nv_fp8x2_e4m3 = sycl::vec<__nv_fp8_e4m3, 2>;
using __nv_fp8x4_e4m3 = sycl::vec<__nv_fp8_e4m3, 4>;

