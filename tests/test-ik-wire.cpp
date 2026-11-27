// test-ik-wire.cpp -- unit test for the ml16_12 wire codec (inkling/ik-wire.cuh), one HIP GPU, no peer access.
// Random rows -> device encode -> device decode. Checked against a host reference of the same math:
//   wire units (all 4 words, seq included), decoded floats (bit-exact), error bound per element.
// Also checks the seq gate: decode with a wrong seq must report not ready and write nothing.
// Not a ctest test. Needs a GPU; run it by hand.
//
// Usage: test-ik-wire
//   One line per (n, case). Exit code 1 if any line is FAIL.
//   Scale: s = fp16(amax) rounded toward +inf, d = float(s) / 2047. No element clamps, so the bound is
//   |x - dec| <= d/2 per element. The test allows d * (1/2 + 1e-3): the f32 rounding of v * (1/d) can push a
//   rounding decision past the half step by up to ~2.4e-4 d. Blocks with amax below the fp16 normal range
//   (< 6.1e-5) use a subnormal s; the bound still holds, but d is coarse there. amax == 0 gives d == 0 (error 0).

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "../ggml/src/ggml-cuda/inkling/ik-wire.cuh"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <random>
#include <string>
#include <vector>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); exit(1); } } while (0)

static const int   kRows   = 8;
static const int   kSeq    = 7;
static const float kSentinel = -12345.0f;

// ---- host reference ----

// fp32 -> fp16 bits, round to nearest even, subnormals, overflow to inf
static uint16_t ref_f2h(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp  = (x >> 23) & 0xffu;
    uint32_t man        = x & 0x7fffffu;
    if (exp == 0xffu) {
        return (uint16_t) (sign | 0x7c00u | (man ? 0x200u : 0u));
    }
    const int e = (int) exp - 112;   // exp - 127 + 15
    if (e >= 31) {
        return (uint16_t) (sign | 0x7c00u);
    }
    if (e <= 0) {
        const int shift = 14 - e;
        if (shift > 25) {
            return (uint16_t) sign;
        }
        man |= 0x800000u;
        uint32_t h          = man >> shift;
        const uint32_t rem  = man & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) {
            h++;
        }
        return (uint16_t) (sign | h);
    }
    uint32_t h         = sign | ((uint32_t) e << 10) | (man >> 13);
    const uint32_t rem = man & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) {
        h++;
    }
    return (uint16_t) h;
}

static float ref_h2f(uint16_t h) {
    const float s = (h & 0x8000u) ? -1.0f : 1.0f;
    const int e   = (h >> 10) & 0x1f;
    const uint32_t m = h & 0x3ffu;
    if (e == 0) {
        return s * ldexpf((float) m, -24);
    }
    if (e == 31) {
        return m ? NAN : s * INFINITY;
    }
    return s * ldexpf((float) (m | 0x400u), e - 25);
}

static uint32_t ref_le32(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

// fp16 scale bits: amax rounded toward +inf (same rule as ik_wire_scale_bits in ik-wire.cuh)
static uint16_t ref_scale_bits(float amax) {
    uint16_t h = ref_f2h(amax);
    if (ref_h2f(h) < amax) {
        h++;
    }
    return h;
}

struct ref_row {
    std::vector<ik_wire_unit> units;   // expected wire units, seq in w[3]
    std::vector<float>        dec;     // expected decoded values
    std::vector<double>       bound;   // allowed |x - dec| per element
};

// Byte-level version of the layout in ik-wire.cuh (12-bit values LSB first, scales little-endian).
static void ref_encode(const float * x, int n, uint32_t seq, ref_row & out) {
    const int nb = n / 32;
    const int ng = (nb + 5) / 6;
    out.units.assign(ik_wire_row_units(n), ik_wire_unit());
    out.dec.assign(n, 0.0f);
    out.bound.assign(n, 0.0);
    for (int g = 0; g < ng; ++g) {
        const int nbg = nb - 6 * g < 6 ? nb - 6 * g : 6;
        const int base = 25 * g;
        uint8_t sb[12];
        memset(sb, 0, sizeof(sb));
        for (int j = 0; j < nbg; ++j) {
            const int b0 = 192 * g + 32 * j;   // first value of this block in the row
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                amax = fmaxf(amax, fabsf(x[b0 + i]));
            }
            const uint16_t db = ref_scale_bits(amax);
            const float dh   = ref_h2f(db) / 2047.0f;
            const float id   = dh != 0.0f ? 1.0f / dh : 0.0f;
            sb[2 * j]     = (uint8_t) (db & 0xffu);
            sb[2 * j + 1] = (uint8_t) (db >> 8);
            for (int q = 0; q < 4; ++q) {
                uint8_t pb[12];
                memset(pb, 0, sizeof(pb));
                for (int i = 0; i < 8; ++i) {
                    const int idx    = b0 + 8 * q + i;
                    const float raw  = roundf(x[idx] * id);
                    const float qf   = fminf(fmaxf(raw, -2047.0f), 2047.0f);
                    const int qi     = (int) qf;
                    const uint32_t u12 = (uint32_t) qi & 0xfffu;
                    for (int k = 0; k < 12; ++k) {
                        if ((u12 >> k) & 1u) {
                            const int p = 12 * i + k;
                            pb[p >> 3] |= (uint8_t) (1u << (p & 7));
                        }
                    }
                    out.dec[idx] = (float) qi * dh;
                    if (dh == 0.0f) {
                        out.bound[idx] = fabs((double) x[idx]);
                    } else {
                        out.bound[idx] = (double) dh * (0.5 + 1e-3);
                    }
                }
                ik_wire_unit & u = out.units[base + 4 * j + q];
                for (int k = 0; k < 3; ++k) {
                    u.w[k] = ref_le32(pb + 4 * k);
                }
                u.w[3] = seq;
            }
        }
        ik_wire_unit & su = out.units[base + 4 * nbg];
        for (int k = 0; k < 3; ++k) {
            su.w[k] = ref_le32(sb + 4 * k);
        }
        su.w[3] = seq;
    }
}

// ---- device kernels ----

// one block per row, 64 lanes (one wave)
static __global__ void __launch_bounds__(64) k_encode(const float * x, ik_wire_unit * u, int n, uint32_t seq) {
    const int r = blockIdx.x;
    ik_wire_encode_row(x + (size_t) r * n, n, u + (size_t) r * ik_wire_row_units(n), seq, threadIdx.x, blockDim.x);
}

// one block per row: lane 0 checks the seq gate, all lanes decode only when it passed
static __global__ void __launch_bounds__(64) k_decode(const ik_wire_unit * u, int n, float * y, int * ready, uint32_t seq) {
    const int r = blockIdx.x;
    const ik_wire_unit * ur = u + (size_t) r * ik_wire_row_units(n);
    __shared__ int ok;
    if (threadIdx.x == 0) {
        ok = ik_wire_row_ready(ur, n, seq) ? 1 : 0;
        ready[r] = ok;
    }
    __syncthreads();
    if (ok) {
        ik_wire_decode_row(ur, n, y + (size_t) r * n, threadIdx.x, blockDim.x);
    }
}

// ---- test driver ----

static bool bits_eq(float a, float b) {
    uint32_t ua, ub;
    memcpy(&ua, &a, 4);
    memcpy(&ub, &b, 4);
    return ua == ub;
}

static bool run_case(const std::string & name, const std::vector<float> & x, int n) {
    const int U = ik_wire_row_units(n);
    const size_t nx = (size_t) kRows * n;
    const size_t nu = (size_t) kRows * U;

    float * dx = nullptr, * dy = nullptr;
    ik_wire_unit * du = nullptr;
    int * dready = nullptr;
    CHECK(hipMalloc(&dx, nx * sizeof(float)));
    CHECK(hipMalloc(&dy, nx * sizeof(float)));
    CHECK(hipMalloc(&du, nu * sizeof(ik_wire_unit)));
    CHECK(hipMalloc(&dready, kRows * sizeof(int)));
    CHECK(hipMemcpy(dx, x.data(), nx * sizeof(float), hipMemcpyHostToDevice));

    hipLaunchKernelGGL(k_encode, dim3(kRows), dim3(64), 0, nullptr, dx, du, n, (uint32_t) kSeq);
    CHECK(hipGetLastError());

    // seq gate: matching seq must pass and decode every row
    std::vector<float> ysent(nx, kSentinel);
    CHECK(hipMemcpy(dy, ysent.data(), nx * sizeof(float), hipMemcpyHostToDevice));
    hipLaunchKernelGGL(k_decode, dim3(kRows), dim3(64), 0, nullptr, du, n, dy, dready, (uint32_t) kSeq);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());

    std::vector<ik_wire_unit> units(nu);
    std::vector<float> dec(nx);
    std::vector<int> ready(kRows);
    CHECK(hipMemcpy(units.data(), du, nu * sizeof(ik_wire_unit), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(dec.data(), dy, nx * sizeof(float), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(ready.data(), dready, kRows * sizeof(int), hipMemcpyDeviceToHost));

    bool units_ok = true, dec_ok = true, bound_ok = true, ready_ok = true;
    double max_err = 0.0;
    int first_bad_unit = -1;
    for (int r = 0; r < kRows; ++r) {
        ref_row ref;
        ref_encode(x.data() + (size_t) r * n, n, (uint32_t) kSeq, ref);
        if (!ready[r]) {
            ready_ok = false;
        }
        for (int u = 0; u < U; ++u) {
            for (int k = 0; k < 4; ++k) {
                if (units[(size_t) r * U + u].w[k] != ref.units[u].w[k] && units_ok) {
                    units_ok = false;
                    first_bad_unit = u;
                }
            }
        }
        for (int i = 0; i < n; ++i) {
            const size_t gi = (size_t) r * n + i;
            if (!bits_eq(dec[gi], ref.dec[i])) {
                dec_ok = false;
            }
            const double err = fabs((double) x[gi] - (double) dec[gi]);
            if (err > max_err) {
                max_err = err;
            }
            if (err > ref.bound[i]) {
                bound_ok = false;
            }
        }
    }

    // seq gate: a wrong seq must report not ready and leave the output untouched
    CHECK(hipMemcpy(dy, ysent.data(), nx * sizeof(float), hipMemcpyHostToDevice));
    hipLaunchKernelGGL(k_decode, dim3(kRows), dim3(64), 0, nullptr, du, n, dy, dready, (uint32_t) (kSeq + 1));
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    std::vector<float> ygate(nx);
    CHECK(hipMemcpy(ygate.data(), dy, nx * sizeof(float), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(ready.data(), dready, kRows * sizeof(int), hipMemcpyDeviceToHost));
    bool gate_ok = true;
    for (int r = 0; r < kRows; ++r) {
        if (ready[r]) {
            gate_ok = false;
        }
    }
    for (size_t i = 0; i < nx; ++i) {
        if (!bits_eq(ygate[i], kSentinel)) {
            gate_ok = false;
        }
    }

    CHECK(hipFree(dx));
    CHECK(hipFree(dy));
    CHECK(hipFree(du));
    CHECK(hipFree(dready));

    const bool ok = units_ok && dec_ok && bound_ok && ready_ok && gate_ok;
    printf("%s n=%-5d case=%-9s units=%s decode=%s bound=%s ready=%s gate=%s max_err=%.6g\n", ok ? "PASS" : "FAIL", n,
           name.c_str(), units_ok ? "ok" : "BAD", dec_ok ? "ok" : "BAD", bound_ok ? "ok" : "BAD",
           ready_ok ? "ok" : "BAD", gate_ok ? "ok" : "BAD", max_err);
    if (!units_ok) {
        printf("  first bad unit index (row 0 or later): %d\n", first_bad_unit);
    }
    return ok;
}

int main() {
    const int sizes[] = { 32, 192, 2304, 4 * 2304 };
    const char * cases[] = { "normal", "outliers", "zeros", "equal", "tiny" };
    std::mt19937 rng(20260124u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::uniform_real_distribution<float> sc(1e-4f, 1e-3f);

    bool all_ok = true;
    for (int n : sizes) {
        for (int c = 0; c < 5; ++c) {
            std::vector<float> x((size_t) kRows * n, 0.0f);
            for (int r = 0; r < kRows; ++r) {
                float * row = x.data() + (size_t) r * n;
                switch (c) {
                    case 0:   // normal
                        for (int i = 0; i < n; ++i) {
                            row[i] = nd(rng);
                        }
                        break;
                    case 1:   // normal with outliers
                        for (int i = 0; i < n; ++i) {
                            row[i] = nd(rng) * (i % 64 == 0 ? 1000.0f : 1.0f);
                        }
                        break;
                    case 2:   // zeros
                        break;
                    case 3:   // all equal
                        for (int i = 0; i < n; ++i) {
                            row[i] = 0.37f;
                        }
                        break;
                    default: {   // tiny: subnormal fp16 scale (every 4th row has amax ~1e-6)
                        const float s = (r % 4 == 3) ? 1e-6f : sc(rng);
                        for (int i = 0; i < n; ++i) {
                            row[i] = s * ud(rng);
                        }
                        break;
                    }
                }
            }
            all_ok = run_case(cases[c], x, n) && all_ok;
        }
    }

    printf("%s\n", all_ok ? "ALL PASS" : "SOME FAIL");
    return all_ok ? 0 : 1;
}
