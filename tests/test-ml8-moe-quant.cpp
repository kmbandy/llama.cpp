// test-ml8-moe-quant.cpp -- GPU correctness test for ml8moe::rot_quant_x / rot_quant_h
// (ggml/src/ggml-cuda/ml8-moe/ml8-moe-quant.cu).
//
// NOT RUN BY CI. Refuses to start unless PM4_ALLOW_GPU_TEST=1 is set, PM4_TEST_PCI_BUS must match
// device 0's pci bus (hex), and a SIGALRM guard hard-stops it after kWallClockSec seconds.
//
// Checks, for each (variant, rotation kind, T):
//   - rotated pre-quant values (debug dump): bitwise identical to the CPU reference
//   - scales [T][K/128]: bitwise identical
//   - aq [T][K] E4M3 bytes: identical
// Also: bf16 output (rot_bf16_*): out bits must equal bf16_RNE(reference rotated value).
// Exhaustive: every f32 with |v| <= 464 through the hardware e4m3 cvt (clamped kernel path must
// match the software codec exactly; a raw no-clamp run is printed for information). Pass
// --skip-exhaustive to skip it.
// Info only: ULP distance of the rotation vs the ggml CPU op order (ml8_rotate_row_cpu order with
// the 0.7071 Sylvester build), and the error of decode(aq) * scale vs the rotated f32 input.
//
// Variants: x_f32 (rot_quant_x, K=2560, b=512), x_bf16 (rot_quant_x, bf16), h_bf16 (rot_quant_h,
// K=640, b=128). Kinds: NONE (h_a ignored), KRON (H_a (x) H_b), BLOCK (I_a (x) H_b).
// T in {1, 3, 17, 256, 2049}. Inputs: N(0,1) rows, outlier rows (x 100), all-zero rows (t % 7 == 3).
//
// Build (see the report for the exact command):
//   hipcc -std=c++17 --offload-arch=gfx1201 -O3 -DNDEBUG -ffp-contract=off \
//     -I ggml/src/ggml-cuda/ml8-moe -I ggml/src/ggml-cuda/ml8-moe \
//     tests/test-ml8-moe-quant.cpp ggml/src/ggml-cuda/ml8-moe/ml8-moe-quant.cu \
//     -o build/test-ml8-moe-quant

#include "ml8-moe-quant.cuh"
#include "../ggml/src/ml8-moe-ref.h"

#include <hip/hip_runtime.h>

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <csignal>
#include <random>
#include <vector>

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

using ml8moe::ML8Q_A;
using ml8moe::ML8Q_GROUP;
using ml8moe::ml8q_rot_kind;

namespace {

constexpr unsigned kWallClockSec = 300;

#define CHECK_HIP(call)                                                                   \
    do {                                                                                  \
        hipError_t e_ = (call);                                                           \
        if (e_ != hipSuccess) {                                                           \
            std::fprintf(stderr, "%s:%d: HIP error %d (%s) from %s\n", __FILE__, __LINE__, \
                         (int) e_, hipGetErrorString(e_), #call);                         \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

// SIGALRM: the wall-clock guard. Async-signal-safe write, then _exit.
void on_wall_clock(int) {
    const char msg[] = "test-ml8-moe-quant: wall-clock guard fired, aborting\n";
    if (write(2, msg, sizeof msg - 1) < 0) {
    }
    _exit(124);
}

// ---- host helpers ----------------------------------------------------------------------------

float dec_e4m3(uint8_t c) {
    return ml8ref::e4m3_decode(c);
}

uint16_t f32_to_bf16_rne(float f) {
    return ml8ref::bf16_rne(f);
}

float bf16_to_f32(uint16_t b) {
    return ml8ref::bf16_to_f32(b);
}

uint32_t bits_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

// Distance in representable f32 steps. Same-value (incl. +0/-0) gives 0.
int64_t ulp_dist(float a, float b) {
    if (a == b) {
        return 0;
    }
    if (std::isnan(a) || std::isnan(b)) {
        return INT64_MAX;
    }
    int32_t ia, ib;
    std::memcpy(&ia, &a, 4);
    std::memcpy(&ib, &b, 4);
    if (ia < 0) ia = INT32_MIN - ia;
    if (ib < 0) ib = INT32_MIN - ib;
    return std::llabs((int64_t) ia - (int64_t) ib);
}

// ---- codec self-test (host) ------------------------------------------------------------------

bool codec_selftest() {
    bool ok = true;
    // Every non-NaN code round-trips.
    for (int c = 0; c < 256; c++) {
        if ((c & 0x7F) == 0x7F) continue;
        const uint8_t r = ml8moe::e4m3_rne_satfinite(dec_e4m3((uint8_t) c));
        if (r != c) {
            std::printf("  codec: roundtrip code 0x%02x -> 0x%02x\n", c, r);
            ok = false;
        }
    }
    // Midpoints between adjacent positive codes: ties go to the even code.
    for (int c = 0; c < 0x7E; c++) {
        const double m = 0.5 * ((double) dec_e4m3((uint8_t) c) + (double) dec_e4m3((uint8_t) (c + 1)));
        const uint8_t even = (c & 1) ? (uint8_t) (c + 1) : (uint8_t) c;
        const uint8_t got  = ml8moe::e4m3_rne_satfinite((float) m);
        const uint8_t gotn = ml8moe::e4m3_rne_satfinite((float) -m);
        if (got != even || gotn != (even | 0x80)) {
            std::printf("  codec: midpoint %d/%d: got 0x%02x (neg 0x%02x), want 0x%02x\n", c, c + 1, got,
                        gotn, even);
            ok = false;
        }
    }
    // Header codec (ml8-moe-ref.h) vs the device codec: identical bytes over a bit-pattern sweep.
    {
        int64_t mism = 0;
        for (uint32_t bits = 0; bits < 0xFFFFFFFFu; bits += 0x3F1u) {
            float v;
            std::memcpy(&v, &bits, 4);
            if (ml8moe::e4m3_rne_satfinite(v) != ml8ref::e4m3_rne_satfinite(v)) mism++;
        }
        if (mism != 0) {
            std::printf("  codec: header vs device encoder mismatches: %lld\n", (long long) mism);
            ok = false;
        }
    }
    // Saturation.
    const float sat_in[] = { 448.0f, 464.0f, 1e30f, INFINITY };
    for (float v : sat_in) {
        if (ml8moe::e4m3_rne_satfinite(v) != 0x7E || ml8moe::e4m3_rne_satfinite(-v) != 0xFE) {
            std::printf("  codec: saturation failed for %g\n", (double) v);
            ok = false;
        }
    }
    // Underflow: 2^-10 is a tie between 0 and 2^-9 -> 0; just above it -> 2^-9.
    if (ml8moe::e4m3_rne_satfinite(std::ldexp(1.0f, -10)) != 0x00 ||
        ml8moe::e4m3_rne_satfinite(std::ldexp(1.0001f, -10)) != 0x01) {
        std::printf("  codec: subnormal underflow failed\n");
        ok = false;
    }
    std::printf("codec self-test: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

// Sylvester H_b exactly as ml8_build_sylvester_cpu builds it (ggml/src/ggml-cpu/ops.cpp).
void build_sylvester_legacy(std::vector<float>& H, int b) {
    H.assign((size_t) b * b, 0.0f);
    H[0] = 1.0f;
    for (int n = 1; n < b; n *= 2) {
        const float inv_sqrt2 = 0.70710678118654752440f;
        for (int i = n - 1; i >= 0; i--) {
            for (int j = n - 1; j >= 0; j--) {
                const float v = H[i * b + j] * inv_sqrt2;
                H[(i    ) * b + (j    )] =  v;
                H[(i    ) * b + (j + n)] =  v;
                H[(i + n) * b + (j    )] =  v;
                H[(i + n) * b + (j + n)] = -v;
            }
        }
    }
}

bool index_convention_check(int b) {
    std::vector<float> H;
    build_sylvester_legacy(H, b);
    const double want_mag = 1.0 / std::sqrt((double) b);
    double max_rel = 0.0;
    bool signs_ok = true;
    for (int i = 0; i < b; i++) {
        for (int j = 0; j < b; j++) {
            const bool neg = __builtin_popcount((unsigned) (i & j)) & 1;
            const float v = H[(size_t) i * b + j];
            if ((v < 0.0f) != neg) signs_ok = false;
            max_rel = std::max(max_rel, std::fabs(std::fabs((double) v) - want_mag) / want_mag);
        }
    }
    std::printf("index convention b=%d: signs (-1)^popcount(i&j) %s, max rel |H|-1/sqrt(b) = %.3g\n", b,
                signs_ok ? "OK" : "MISMATCH", max_rel);
    return signs_ok;
}

// ---- CPU reference (replays the exact f32 order of ml8-moe-quant.cuh) -------------------------

// rotated, pre-quant row y[K]; xr[K] already f32. Shared with the CPU op (ml8-moe-ref.h).
void ref_rotate_row(const float * xr, const float * ha, int a, int b, ml8q_rot_kind kind, float * y) {
    ml8ref::rot_kind k = ml8ref::ROT_NONE;
    if (kind == ml8moe::ML8Q_ROT_KRON) {
        k = ml8ref::ROT_KRON;
    } else if (kind == ml8moe::ML8Q_ROT_BLOCK_HADAMARD) {
        k = ml8ref::ROT_BLOCK_HADAMARD;
    }
    std::vector<float> tmp((size_t) a * b);
    ml8ref::rotate_row(xr, ha, a, b, k, y, tmp.data());
}

// Quantize one rotated row (shared with the CPU op): scale = amax/448 (1 if amax == 0).
void ref_quant_row(const float * y, int K, uint8_t * aq, float * sc) {
    ml8ref::quant_row(y, K, aq, nullptr, sc);
}

// INFO ONLY: the ggml CPU op order (H_a mix on raw x first, then dense H_b with the 0.7071 build).
void legacy_rotate_row(const float * xr, const float * ha, int a, int b, ml8q_rot_kind kind,
                       const std::vector<float> & H, float * y) {
    const int K = a * b;
    if (kind == ml8moe::ML8Q_ROT_NONE) {
        std::copy(xr, xr + K, y);
        return;
    }
    std::vector<float> ab((size_t) K);
    if (kind == ml8moe::ML8Q_ROT_KRON) {
        for (int k = 0; k < a; k++) {
            for (int l = 0; l < b; l++) {
                float s = 0.0f;
                for (int i = 0; i < a; i++) {
                    s += ha[i * a + k] * xr[i * b + l];
                }
                ab[(size_t) k * b + l] = s;
            }
        }
    } else {
        std::copy(xr, xr + K, ab.begin());
    }
    for (int k = 0; k < a; k++) {
        for (int l = 0; l < b; l++) {
            float s = 0.0f;
            for (int j = 0; j < b; j++) {
                s += ab[(size_t) k * b + j] * H[(size_t) j * b + l];
            }
            y[k * b + l] = s;
        }
    }
}

// ---- test cases ------------------------------------------------------------------------------

enum class Variant { X_F32, X_BF16, H_BF16 };

// Inputs: rows of N(0,1), outlier rows (x100), all-zero rows (t % 7 == 3, T > 3).
// For bf16 variants xf holds the bf16-rounded values (exact f32 of xb).
void gen_inputs(int T, int K, bool bf16, std::mt19937 & rng, std::vector<float> & xf,
                std::vector<uint16_t> & xb) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    xf.assign((size_t) T * K, 0.0f);
    xb.assign((size_t) T * K, 0);
    for (int t = 0; t < T; t++) {
        const bool zero    = t % 7 == 3 && T > 3;
        const bool outlier = !zero && t % 5 == 2;
        for (int d = 0; d < K; d++) {
            float v = zero ? 0.0f : nd(rng) * (outlier ? 100.0f : 1.0f);
            if (bf16) {
                xb[(size_t) t * K + d] = f32_to_bf16_rne(v);
                v = bf16_to_f32(xb[(size_t) t * K + d]);
            }
            xf[(size_t) t * K + d] = v;
        }
    }
}

const char * kind_name(ml8q_rot_kind k) {
    switch (k) {
        case ml8moe::ML8Q_ROT_NONE:           return "none";
        case ml8moe::ML8Q_ROT_KRON:           return "kron";
        case ml8moe::ML8Q_ROT_BLOCK_HADAMARD: return "block";
    }
    return "?";
}

// Returns true on a bitwise pass.
bool run_case(hipStream_t stream, Variant var, ml8q_rot_kind kind, int T, const std::vector<float> & ha_host,
              std::mt19937 & rng) {
    const bool is_h = var == Variant::H_BF16;
    const int b = is_h ? ml8moe::ML8Q_B_H : ml8moe::ML8Q_B_X;
    const int a = ML8Q_A;
    const int K = a * b;
    const int G = K / ML8Q_GROUP;
    const bool bf16 = var != Variant::X_F32;
    const char * vname = var == Variant::X_F32 ? "x_f32" : (var == Variant::X_BF16 ? "x_bf16" : "h_bf16");

    std::vector<float> xf;
    std::vector<uint16_t> xb;
    gen_inputs(T, K, bf16, rng, xf, xb);

    const bool use_ha = kind == ml8moe::ML8Q_ROT_KRON;
    const int G_total = T * G;

    // CPU reference.
    std::vector<float> y_ref((size_t) T * K), y_leg((size_t) T * K);
    std::vector<uint8_t> aq_ref((size_t) T * K);
    std::vector<float> sc_ref((size_t) G_total);
    std::vector<float> H;
    build_sylvester_legacy(H, b);
    for (int t = 0; t < T; t++) {
        ref_rotate_row(&xf[(size_t) t * K], ha_host.data(), a, b, kind, &y_ref[(size_t) t * K]);
        ref_quant_row(&y_ref[(size_t) t * K], K, &aq_ref[(size_t) t * K], &sc_ref[(size_t) t * G]);
        legacy_rotate_row(&xf[(size_t) t * K], ha_host.data(), a, b, kind, H, &y_leg[(size_t) t * K]);
    }

    // GPU.
    void * d_x = nullptr;
    float * d_ha = nullptr, * d_sc = nullptr, * d_dbg = nullptr;
    uint8_t * d_aq = nullptr;
    const size_t x_bytes = (size_t) T * K * (bf16 ? sizeof(uint16_t) : sizeof(float));
    CHECK_HIP(hipMalloc(&d_x, x_bytes));
    CHECK_HIP(hipMalloc((void **) &d_aq, (size_t) T * K));
    CHECK_HIP(hipMalloc((void **) &d_sc, (size_t) G_total * sizeof(float)));
    CHECK_HIP(hipMalloc((void **) &d_dbg, (size_t) T * K * sizeof(float)));
    if (use_ha) {
        CHECK_HIP(hipMalloc((void **) &d_ha, (size_t) a * a * sizeof(float)));
        CHECK_HIP(hipMemcpy(d_ha, ha_host.data(), (size_t) a * a * sizeof(float), hipMemcpyHostToDevice));
    }
    if (bf16) {
        CHECK_HIP(hipMemcpy(d_x, xb.data(), x_bytes, hipMemcpyHostToDevice));
    } else {
        CHECK_HIP(hipMemcpy(d_x, xf.data(), x_bytes, hipMemcpyHostToDevice));
    }

    hipError_t rc;
    if (var == Variant::X_F32) {
        rc = ml8moe::rot_quant_x((const float *) d_x, d_ha, d_aq, d_sc, d_dbg, T, kind, stream);
    } else if (var == Variant::X_BF16) {
        rc = ml8moe::rot_quant_x((const uint16_t *) d_x, d_ha, d_aq, d_sc, d_dbg, T, kind, stream);
    } else {
        rc = ml8moe::rot_quant_h((const uint16_t *) d_x, d_ha, d_aq, d_sc, d_dbg, T, kind, stream);
    }
    CHECK_HIP(rc);
    CHECK_HIP(hipStreamSynchronize(stream));

    std::vector<float> dbg((size_t) T * K), sc_gpu((size_t) G_total);
    std::vector<uint8_t> aq_gpu((size_t) T * K);
    CHECK_HIP(hipMemcpy(dbg.data(), d_dbg, dbg.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(sc_gpu.data(), d_sc, sc_gpu.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(aq_gpu.data(), d_aq, aq_gpu.size(), hipMemcpyDeviceToHost));

    CHECK_HIP(hipFree(d_x));
    CHECK_HIP(hipFree(d_aq));
    CHECK_HIP(hipFree(d_sc));
    CHECK_HIP(hipFree(d_dbg));
    if (d_ha) CHECK_HIP(hipFree(d_ha));

    // Compare: rotated values, scales, bytes.
    size_t dbg_bad = 0, sc_bad = 0, aq_bad = 0;
    int64_t dbg_ulp = 0, sc_ulp = 0;
    size_t first_aq = (size_t) -1;
    for (size_t i = 0; i < dbg.size(); i++) {
        if (bits_of(dbg[i]) != bits_of(y_ref[i])) {
            dbg_bad++;
            dbg_ulp = std::max(dbg_ulp, ulp_dist(dbg[i], y_ref[i]));
        }
    }
    for (size_t i = 0; i < sc_gpu.size(); i++) {
        if (bits_of(sc_gpu[i]) != bits_of(sc_ref[i])) {
            sc_bad++;
            sc_ulp = std::max(sc_ulp, ulp_dist(sc_gpu[i], sc_ref[i]));
        }
    }
    for (size_t i = 0; i < aq_gpu.size(); i++) {
        if (aq_gpu[i] != aq_ref[i]) {
            if (first_aq == (size_t) -1) first_aq = i;
            aq_bad++;
        }
    }
    const bool pass = dbg_bad == 0 && sc_bad == 0 && aq_bad == 0;

    // INFO: dequant error vs rotated f32 input.
    double max_abs = 0.0, sum_err2 = 0.0, sum_y2 = 0.0, max_rel_amax = 0.0;
    for (int t = 0; t < T; t++) {
        for (int g = 0; g < G; g++) {
            const size_t base = (size_t) t * K + (size_t) g * ML8Q_GROUP;
            double amax = 0.0;
            for (int j = 0; j < ML8Q_GROUP; j++) {
                amax = std::max(amax, (double) std::fabs(y_ref[base + j]));
            }
            const float s = sc_gpu[(size_t) t * G + g];
            for (int j = 0; j < ML8Q_GROUP; j++) {
                const double deq = (double) dec_e4m3(aq_gpu[base + j]) * (double) s;
                const double err = deq - (double) y_ref[base + j];
                max_abs = std::max(max_abs, std::fabs(err));
                sum_err2 += err * err;
                sum_y2 += (double) y_ref[base + j] * (double) y_ref[base + j];
                if (amax > 0.0) max_rel_amax = std::max(max_rel_amax, std::fabs(err) / amax);
            }
        }
    }
    const double rel_fro = sum_y2 > 0.0 ? std::sqrt(sum_err2 / sum_y2) : 0.0;

    // INFO: ggml CPU op order vs ours.
    int64_t leg_ulp = 0;
    size_t leg_aq_bad = 0;
    for (size_t i = 0; i < y_ref.size(); i++) {
        leg_ulp = std::max(leg_ulp, ulp_dist(y_leg[i], y_ref[i]));
    }
    {
        std::vector<uint8_t> aq_leg((size_t) K);
        std::vector<float> sc_leg((size_t) G);
        for (int t = 0; t < T; t++) {
            ref_quant_row(&y_leg[(size_t) t * K], K, aq_leg.data(), sc_leg.data());
            for (int d = 0; d < K; d++) {
                if (aq_leg[d] != aq_gpu[(size_t) t * K + d]) leg_aq_bad++;
            }
        }
    }

    std::printf("%-7s kind=%-5s T=%-5d %s  rot_mismatch=%zu(maxulp %lld)  sc_mismatch=%zu(maxulp %lld)  "
                "aq_mismatch=%zu",
                vname, kind_name(kind), T, pass ? "PASS" : "FAIL", dbg_bad, (long long) dbg_ulp, sc_bad,
                (long long) sc_ulp, aq_bad);
    if (first_aq != (size_t) -1) {
        const size_t t = first_aq / K, d = first_aq % K;
        std::printf(" first@t%zu,d%zu gpu=0x%02x ref=0x%02x", t, d, aq_gpu[first_aq], aq_ref[first_aq]);
    }
    std::printf("\n    info: deq max_abs_err=%.6g rel_fro=%.6g max_err/group_amax=%.6g | "
                "ggml-op-order: rot maxulp=%lld aq_diff_bytes=%zu\n",
                max_abs, rel_fro, max_rel_amax, (long long) leg_ulp, leg_aq_bad);
    return pass;
}

// bf16 output path: out_bf16 must equal bf16_RNE(reference rotated value), bitwise.
bool run_bf16_case(hipStream_t stream, Variant var, ml8q_rot_kind kind, int T,
                   const std::vector<float> & ha_host, std::mt19937 & rng) {
    const bool is_h = var == Variant::H_BF16;
    const int b = is_h ? ml8moe::ML8Q_B_H : ml8moe::ML8Q_B_X;
    const int a = ML8Q_A;
    const int K = a * b;
    const bool bf16_in = var != Variant::X_F32;
    const char * vname = var == Variant::X_F32 ? "x_f32" : (var == Variant::X_BF16 ? "x_bf16" : "h_bf16");

    std::vector<float> xf;
    std::vector<uint16_t> xb;
    gen_inputs(T, K, bf16_in, rng, xf, xb);

    std::vector<float> y_ref((size_t) T * K);
    std::vector<uint16_t> out_ref((size_t) T * K);
    for (int t = 0; t < T; t++) {
        ref_rotate_row(&xf[(size_t) t * K], ha_host.data(), a, b, kind, &y_ref[(size_t) t * K]);
    }
    for (size_t i = 0; i < y_ref.size(); i++) {
        out_ref[i] = f32_to_bf16_rne(y_ref[i]);
    }

    const size_t x_bytes = (size_t) T * K * (bf16_in ? sizeof(uint16_t) : sizeof(float));
    void * d_x = nullptr;
    float * d_ha = nullptr, * d_dbg = nullptr;
    uint16_t * d_out = nullptr;
    CHECK_HIP(hipMalloc(&d_x, x_bytes));
    CHECK_HIP(hipMalloc((void **) &d_out, (size_t) T * K * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc((void **) &d_dbg, (size_t) T * K * sizeof(float)));
    if (kind == ml8moe::ML8Q_ROT_KRON) {
        CHECK_HIP(hipMalloc((void **) &d_ha, (size_t) a * a * sizeof(float)));
        CHECK_HIP(hipMemcpy(d_ha, ha_host.data(), (size_t) a * a * sizeof(float), hipMemcpyHostToDevice));
    }
    if (bf16_in) {
        CHECK_HIP(hipMemcpy(d_x, xb.data(), x_bytes, hipMemcpyHostToDevice));
    } else {
        CHECK_HIP(hipMemcpy(d_x, xf.data(), x_bytes, hipMemcpyHostToDevice));
    }

    hipError_t rc;
    if (var == Variant::X_F32) {
        rc = ml8moe::rot_bf16_x((const float *) d_x, d_ha, d_out, d_dbg, T, kind, stream);
    } else if (var == Variant::X_BF16) {
        rc = ml8moe::rot_bf16_x((const uint16_t *) d_x, d_ha, d_out, d_dbg, T, kind, stream);
    } else {
        rc = ml8moe::rot_bf16_h((const uint16_t *) d_x, d_ha, d_out, d_dbg, T, kind, stream);
    }
    CHECK_HIP(rc);
    CHECK_HIP(hipStreamSynchronize(stream));

    std::vector<uint16_t> out_gpu((size_t) T * K);
    std::vector<float> dbg((size_t) T * K);
    CHECK_HIP(hipMemcpy(out_gpu.data(), d_out, out_gpu.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(dbg.data(), d_dbg, dbg.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK_HIP(hipFree(d_x));
    CHECK_HIP(hipFree(d_out));
    CHECK_HIP(hipFree(d_dbg));
    if (d_ha) CHECK_HIP(hipFree(d_ha));

    size_t dbg_bad = 0, out_bad = 0, first = (size_t) -1;
    for (size_t i = 0; i < dbg.size(); i++) {
        if (bits_of(dbg[i]) != bits_of(y_ref[i])) dbg_bad++;
    }
    for (size_t i = 0; i < out_gpu.size(); i++) {
        if (out_gpu[i] != out_ref[i]) {
            if (first == (size_t) -1) first = i;
            out_bad++;
        }
    }
    const bool pass = dbg_bad == 0 && out_bad == 0;
    std::printf("bf16-out %-7s kind=%-5s T=%-5d %s  rot_mismatch=%zu  bf16_mismatch=%zu", vname,
                kind_name(kind), T, pass ? "PASS" : "FAIL", dbg_bad, out_bad);
    if (first != (size_t) -1) {
        std::printf(" first@%zu gpu=0x%04x ref=0x%04x", first, out_gpu[first], out_ref[first]);
    }
    std::printf("\n");
    return pass;
}

// ---- exhaustive hardware-vs-software e4m3 equivalence (device) -------------------------------
// Covers every f32 pattern with |v| <= 464 (both signs; +-0, subnormals, and (448, 464]).
// raw == 0: hardware path used by the kernels (clamp, then cvt). raw == 1: cvt without clamp.
// Software reference is the device copy of ml8moe::e4m3_rne_satfinite. Per-exponent-field
// mismatch counters, plus the first 16 mismatches (bits, hw byte, sw byte, exp field).
constexpr uint32_t kMagMax = 0x43E80000u;   // bits of 464.0f
constexpr uint32_t kMagCnt = kMagMax + 1u;  // magnitude patterns per sign

__global__ void fp8_exhaustive_kernel(uint64_t j0, uint64_t n, int raw, unsigned long long * cls_cnt,
                                      uint32_t * smp_n, uint32_t * smp) {
    const uint64_t idx = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    const uint64_t j    = j0 + idx;
    const uint32_t s    = j >= kMagCnt ? 1u : 0u;
    const uint32_t mag  = (uint32_t) (j - (uint64_t) s * kMagCnt);
    const uint32_t bits = (s << 31) | mag;
    float v;
    __builtin_memcpy(&v, &bits, sizeof(v));
    const uint8_t hw = raw ? ml8moe::fp8_e4m3_hw_raw(v) : ml8moe::fp8_e4m3_hw(v);
    const uint8_t sw = ml8moe::e4m3_rne_satfinite(v);
    if (hw != sw) {
        const uint32_t ebin = mag >> 23;
        atomicAdd(&cls_cnt[ebin], 1ull);
        const uint32_t slot = atomicAdd(smp_n, 1u);
        if (slot < 16) {
            smp[slot * 4 + 0] = bits;
            smp[slot * 4 + 1] = hw;
            smp[slot * 4 + 2] = sw;
            smp[slot * 4 + 3] = ebin;
        }
    }
}

bool run_exhaustive(int raw) {
    const uint64_t N = 2ull * kMagCnt;
    const uint64_t chunk = 1ull << 28;
    unsigned long long * d_cnt = nullptr;
    uint32_t * d_smp_n = nullptr, * d_smp = nullptr;
    CHECK_HIP(hipMalloc((void **) &d_cnt, 256 * sizeof(unsigned long long)));
    CHECK_HIP(hipMalloc((void **) &d_smp_n, sizeof(uint32_t)));
    CHECK_HIP(hipMalloc((void **) &d_smp, 16 * 4 * sizeof(uint32_t)));
    CHECK_HIP(hipMemset(d_cnt, 0, 256 * sizeof(unsigned long long)));
    CHECK_HIP(hipMemset(d_smp_n, 0, sizeof(uint32_t)));
    for (uint64_t j0 = 0; j0 < N; j0 += chunk) {
        const uint64_t n = std::min(chunk, N - j0);
        const unsigned blocks = (unsigned) ((n + 255) / 256);
        fp8_exhaustive_kernel<<<dim3(blocks), dim3(256), 0, nullptr>>>(j0, n, raw, d_cnt, d_smp_n, d_smp);
        CHECK_HIP(hipGetLastError());
        CHECK_HIP(hipStreamSynchronize(nullptr));
    }
    unsigned long long cnt[256];
    uint32_t smp_n = 0;
    uint32_t smp[16 * 4];
    CHECK_HIP(hipMemcpy(cnt, d_cnt, sizeof(cnt), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(&smp_n, d_smp_n, sizeof(smp_n), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(smp, d_smp, sizeof(smp), hipMemcpyDeviceToHost));
    CHECK_HIP(hipFree(d_cnt));
    CHECK_HIP(hipFree(d_smp_n));
    CHECK_HIP(hipFree(d_smp));

    unsigned long long total = 0;
    for (int e = 0; e < 256; e++) {
        total += cnt[e];
    }
    std::printf("exhaustive e4m3 %s: %llu values (|v|<=464, both signs), mismatches=%llu\n",
                raw ? "RAW hw (no clamp)" : "clamped hw (kernel path)", (unsigned long long) N, total);
    for (int e = 0; e < 256; e++) {
        if (cnt[e]) {
            std::printf("  exp-field 0x%02x (|v| in [%g, %g)): %llu mismatches\n", e,
                        e == 0 ? 0.0 : std::ldexp(1.0, e - 127), std::ldexp(1.0, e - 126),
                        cnt[e]);
        }
    }
    const uint32_t shown = smp_n < 16 ? smp_n : 16;
    for (uint32_t i = 0; i < shown; i++) {
        float v;
        __builtin_memcpy(&v, &smp[i * 4], sizeof(v));
        std::printf("  sample: v=%.9g bits=0x%08x hw=0x%02x sw=0x%02x\n", (double) v, smp[i * 4],
                    smp[i * 4 + 1], smp[i * 4 + 2]);
    }
    return total == 0;
}

}  // namespace

int main(int argc, char ** argv) {
    (void) argc;
    (void) argv;
    const char * gate = std::getenv("PM4_ALLOW_GPU_TEST");
    if (!gate || std::strcmp(gate, "1") != 0) {
        std::fprintf(stderr,
                     "test-ml8-moe-quant: refusing to run. Set PM4_ALLOW_GPU_TEST=1 to run this GPU test.\n");
        return 2;
    }
    std::signal(SIGALRM, on_wall_clock);
    alarm(kWallClockSec);

    if (!codec_selftest()) {
        return 1;
    }
    bool conv_ok = index_convention_check(ml8moe::ML8Q_B_X) & index_convention_check(ml8moe::ML8Q_B_H);

    int ndev = 0;
    CHECK_HIP(hipGetDeviceCount(&ndev));
    if (ndev < 1) {
        std::fprintf(stderr, "test-ml8-moe-quant: no HIP device\n");
        return 1;
    }
    CHECK_HIP(hipSetDevice(0));
    {
        // Refuse any card but the one named by PM4_TEST_PCI_BUS (hex bus number).
        hipDeviceProp_t prop{};
        CHECK_HIP(hipGetDeviceProperties(&prop, 0));
        const char * want = std::getenv("PM4_TEST_PCI_BUS");
        std::fprintf(stderr, "test-ml8-moe-quant: device 0 = %s, %s, pci bus 0x%02x\n", prop.name,
                     prop.gcnArchName, prop.pciBusID);
        if (!want || (int) std::strtol(want, nullptr, 16) != prop.pciBusID) {
            std::fprintf(stderr, "test-ml8-moe-quant: refusing: PM4_TEST_PCI_BUS=%s does not match\n",
                         want ? want : "(unset)");
            return 2;
        }
    }

    hipStream_t stream = nullptr;
    CHECK_HIP(hipStreamCreate(&stream));

    // Orthogonal H_a (Gram-Schmidt on N(0,1) in double), rounded to f32.
    std::mt19937 hrng(0x6d6c4a00u);
    std::normal_distribution<double> hnd(0.0, 1.0);
    std::vector<float> ha((size_t) ML8Q_A * ML8Q_A);
    {
        std::vector<std::vector<double>> q(ML8Q_A, std::vector<double>(ML8Q_A));
        for (int c = 0; c < ML8Q_A; c++) {
            for (int r = 0; r < ML8Q_A; r++) q[c][r] = hnd(hrng);
            for (int p = 0; p < c; p++) {
                double dot = 0.0;
                for (int r = 0; r < ML8Q_A; r++) dot += q[c][r] * q[p][r];
                for (int r = 0; r < ML8Q_A; r++) q[c][r] -= dot * q[p][r];
            }
            double nrm = 0.0;
            for (int r = 0; r < ML8Q_A; r++) nrm += q[c][r] * q[c][r];
            nrm = std::sqrt(nrm);
            for (int r = 0; r < ML8Q_A; r++) q[c][r] /= nrm;
        }
        // ha[i*a + k] = H_a[i][k] = column k of q.
        for (int i = 0; i < ML8Q_A; i++)
            for (int k = 0; k < ML8Q_A; k++) ha[(size_t) i * ML8Q_A + k] = (float) q[k][i];
    }

    const Variant variants[] = { Variant::X_F32, Variant::X_BF16, Variant::H_BF16 };
    const ml8q_rot_kind kinds[] = { ml8moe::ML8Q_ROT_NONE, ml8moe::ML8Q_ROT_KRON,
                                    ml8moe::ML8Q_ROT_BLOCK_HADAMARD };
    const int Ts[] = { 1, 3, 17, 256, 2049 };

    bool all_pass = conv_ok;
    // Exhaustive hw-vs-sw e4m3 check. The clamped path (kernel path) must match exactly.
    // The raw path is informational: it shows what the cvt does above 448 without the clamp.
    if (!(argc > 1 && std::strcmp(argv[1], "--skip-exhaustive") == 0)) {
        all_pass &= run_exhaustive(0);
        run_exhaustive(1);
    }
    for (size_t vi = 0; vi < sizeof(variants) / sizeof(variants[0]); vi++) {
        std::mt19937 rng(0x6d6c0000u + (uint32_t) vi * 0x1000u);
        for (ml8q_rot_kind kind : kinds) {
            for (int T : Ts) {
                all_pass &= run_case(stream, variants[vi], kind, T, ha, rng);
            }
        }
    }
    for (size_t vi = 0; vi < sizeof(variants) / sizeof(variants[0]); vi++) {
        std::mt19937 rng(0x6d6c7000u + (uint32_t) vi * 0x1000u);
        for (ml8q_rot_kind kind : kinds) {
            for (int T : Ts) {
                all_pass &= run_bf16_case(stream, variants[vi], kind, T, ha, rng);
            }
        }
    }

    CHECK_HIP(hipStreamDestroy(stream));
    std::printf("%s\n", all_pass ? "ALL PASS" : "FAILURES");
    return all_pass ? 0 : 1;
}
