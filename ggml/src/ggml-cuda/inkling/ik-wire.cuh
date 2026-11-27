// ik-wire.cuh -- ml16_12 wire codec, device side. Header only.
// Include hip/hip_runtime.h and hip/hip_fp16.h before this file.
//
// Math (same as ik_wire_ml16_12_rt in ik-wire-emu.cu):
//   32-value block: s = fp16(amax) rounded toward +inf (so float(s) >= amax), d = float(s) / 2047 in f32.
//   q = clamp(roundf(v * (1 / d)), -2047, 2047) stored as 12-bit two's complement. d == 0 -> all q = 0.
//   Dequant: v = q * d. Encoder and decoder compute d the same way (ik_wire_scale_d).
//   |v - q d| <= d / 2 (plus f32 rounding of v * (1 / d)); no element clamps.
//
// Wire layout for a row of n values (n % 32 == 0, nb = n / 32 blocks). Groups of 6 blocks (192 values):
//   Group g starts at unit 25 g. A unit has 12 data bytes; it travels in a 16 B mailbox unit with seq in word 3.
//     unit 4 j + q (j = block in group, q = 0..3): values 32 j + 8 q .. +7, 8 x 12-bit packed LSB first.
//     unit 4 nb_g (24 for a full group): six fp16 scales, word k = scale 2k | scale 2k+1 << 16.
//   A row uses 4 nb + ceil(nb / 6) units. Only the last group can be partial (nb_g < 6).
//   Full group: 300 B payload (12.5 bits per value), 400 B of mailbox units. f32 is 768 B.
//   n = 2304: 300 units, 3600 B payload, 4800 B of mailbox units, f32 is 9216 B.

#pragma once

#include <stdint.h>

typedef unsigned int ik_wire_v4u __attribute__((ext_vector_type(4)));

// w[0..2] = 12 data bytes, w[3] = seq
struct alignas(16) ik_wire_unit {
    uint32_t w[4];
};

static __host__ __device__ __forceinline__ int ik_wire_row_units(int n) {
    const int nb = n / 32;
    return 4 * nb + (nb + 5) / 6;
}

static __device__ __forceinline__ int ik_wire_sext12(uint32_t u) {
    return (int) ((u & 0xfffu) ^ 0x800u) - 0x800;
}

// 8 values (-2047..2047) -> 96 bits in w[0..2], LSB first
static __device__ __forceinline__ void ik_wire_pack8(const int * q, uint32_t * w) {
    uint64_t lo = 0, hi = 0;
    for (int i = 0; i < 4; ++i) {
        lo |= (uint64_t) ((uint32_t) q[i] & 0xfffu) << (12 * i);
        hi |= (uint64_t) ((uint32_t) q[i + 4] & 0xfffu) << (12 * i);
    }
    w[0] = (uint32_t) lo;
    w[1] = (uint32_t) (lo >> 32) | (uint32_t) (hi << 16);
    w[2] = (uint32_t) (hi >> 16);
}

static __device__ __forceinline__ void ik_wire_unpack8(const uint32_t * w, int * q) {
    const uint64_t lo = (uint64_t) w[0] | ((uint64_t) (w[1] & 0xffffu) << 32);
    const uint64_t hi = (uint64_t) (w[1] >> 16) | ((uint64_t) w[2] << 16);
    for (int i = 0; i < 4; ++i) {
        q[i]     = ik_wire_sext12((uint32_t) (lo >> (12 * i)));
        q[i + 4] = ik_wire_sext12((uint32_t) (hi >> (12 * i)));
    }
}

// fp16 scale bits: amax rounded toward +inf, so the scale is never below amax
static __device__ __forceinline__ uint16_t ik_wire_scale_bits(float amax) {
    const __half h = __float2half(amax);
    if (__half2float(h) < amax) {
        return (uint16_t) (__half_as_ushort(h) + 1);
    }
    return __half_as_ushort(h);
}

// block step d from the scale bits (f32 divide on both sides)
static __device__ __forceinline__ float ik_wire_scale_d(uint16_t s) {
    return __half2float(__ushort_as_half(s)) / 2047.0f;
}

// 32 floats -> 4 unit payloads (3 words each). Returns the fp16 scale bits.
static __device__ __forceinline__ uint16_t ik_wire_quant32(const float * v, uint32_t (* pay)[3]) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        amax = fmaxf(amax, fabsf(v[i]));
    }
    const uint16_t s = ik_wire_scale_bits(amax);
    const float d    = ik_wire_scale_d(s);
    const float id   = d ? 1.0f / d : 0.0f;
    for (int u = 0; u < 4; ++u) {
        int q[8];
        for (int i = 0; i < 8; ++i) {
            q[i] = (int) fminf(fmaxf(roundf(v[8 * u + i] * id), -2047.0f), 2047.0f);
        }
        ik_wire_pack8(q, pay[u]);
    }
    return s;
}

static __device__ __forceinline__ void ik_wire_store(ik_wire_unit * p, const uint32_t * w, uint32_t seq) {
    *(ik_wire_v4u *) p = (ik_wire_v4u) { w[0], w[1], w[2], seq };
}

static __device__ __forceinline__ ik_wire_v4u ik_wire_load(const ik_wire_unit * p) {
    return *(const volatile ik_wire_v4u *) p;
}

// One group of nb_g blocks (1..6) at x. Writes 4 nb_g value units and the scale unit.
static __device__ __forceinline__ void ik_wire_encode_group(const float * x, int nb_g, ik_wire_unit * out, uint32_t seq) {
    uint32_t sc[3] = { 0, 0, 0 };
    for (int j = 0; j < nb_g; ++j) {
        uint32_t pay[4][3];
        const uint16_t db = ik_wire_quant32(x + 32 * j, pay);
        for (int q = 0; q < 4; ++q) {
            ik_wire_store(out + 4 * j + q, pay[q], seq);
        }
        sc[j >> 1] |= (uint32_t) db << (16 * (j & 1));
    }
    ik_wire_store(out + 4 * nb_g, sc, seq);
}

// Row x[0..n) -> ik_wire_row_units(n) units at out, seq in every unit. Groups are dealt round-robin to lanes:
// call with lane = thread index, nlanes = thread count. No sync inside.
static __device__ __forceinline__ void ik_wire_encode_row(const float * x, int n, ik_wire_unit * out, uint32_t seq,
                                                          int lane, int nlanes) {
    const int nb = n / 32;
    const int ng = (nb + 5) / 6;
    for (int g = lane; g < ng; g += nlanes) {
        const int left = nb - 6 * g;
        ik_wire_encode_group(x + 192 * g, left < 6 ? left : 6, out + 25 * g, seq);
    }
}

// Units of one group at in -> nb_g * 32 floats at y. Same lane split as the encoder.
static __device__ __forceinline__ void ik_wire_decode_group(const ik_wire_unit * in, int nb_g, float * y) {
    const ik_wire_v4u s = ik_wire_load(in + 4 * nb_g);
    const uint32_t sw[3] = { s[0], s[1], s[2] };
    for (int j = 0; j < nb_g; ++j) {
        const float dh = ik_wire_scale_d((uint16_t) ((sw[j >> 1] >> (16 * (j & 1))) & 0xffffu));
        for (int q = 0; q < 4; ++q) {
            const ik_wire_v4u u = ik_wire_load(in + 4 * j + q);
            const uint32_t w[3] = { u[0], u[1], u[2] };
            int qv[8];
            ik_wire_unpack8(w, qv);
            for (int i = 0; i < 8; ++i) {
                y[32 * j + 8 * q + i] = (float) qv[i] * dh;
            }
        }
    }
}

static __device__ __forceinline__ void ik_wire_decode_row(const ik_wire_unit * in, int n, float * y, int lane, int nlanes) {
    const int nb = n / 32;
    const int ng = (nb + 5) / 6;
    for (int g = lane; g < ng; g += nlanes) {
        const int left = nb - 6 * g;
        ik_wire_decode_group(in + 25 * g, left < 6 ? left : 6, y + 192 * g);
    }
}

// True when every unit of the row carries seq. Single-thread scan; use it to poll the mailbox.
static __device__ __forceinline__ bool ik_wire_row_ready(const ik_wire_unit * in, int n, uint32_t seq) {
    const int nu = ik_wire_row_units(n);
    for (int u = 0; u < nu; ++u) {
        if (ik_wire_load(in + u)[3] != seq) {
            return false;
        }
    }
    return true;
}
