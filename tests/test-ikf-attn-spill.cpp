// test-ikf-attn-spill.cpp -- KV spill check (inkling-fast.h, ikf_attn_part1 / part2 / partial, ikf_attn_prep c1 routing).
// Single GPU. Not a ctest test: run by hand.
//
// Shapes of dev1 in the Inkling TP2 split: n_head 12, n_head_kv 4, hd 128, n_rel 16, ML8_4 kv_sc 2, full attention
// (is_swa 0, extent 1024). A cache position of 4 kv heads = 2 blocks of 164 B = 328 B (K or V).
//
// Attention cases: single sequence N in {40000, 300000}, C1 = N / 3 rounded down to 256, T in {1, 2, 5, 16, 64, 1024}.
// Multi-sequence (ms table, 4 sequences) N = 40000, C1 = 13312, T in {2, 5, 16, 32}.
//   Reference: ikf_attn over all N keys.
//   Spill: part1 (cap = C1, k_hi = C1) on the rows [0, C1); partial (k_lo = C1, k_hi = 0, cap = N - C1) on the rows
//   [C1, N) copied to a second buffer and biased by -C1 rows; part2 (x_acc / x_ml from partial) on part1's ws.
//   Error = max |spill - ref| / max |ref|. Pass: <= 1e-5 for T = 1 and multi (f32 paths).
//   Single sequence T > 1 (bf16 WMMA / prefill): fp64 reference (ref_token_fp64) on tokens {0, T/2, T-1}; pass if
//   err(spill vs fp64) <= 1.5 * err(ikf_attn vs fp64) + 1e-6. Also prints the geometry noise rel(ikf_attn n_kv_max=N,
//   ikf_attn n_kv_max=2N): the same keys with another split plan, no spill involved.
//   C1 = 0 (k_hi = 0): part1 + part2 over the full cache must equal ikf_attn bit for bit.
// Prep cases: T = 24 and T = 8 rows at positions straddling C1 (N = 40000, C1 = 13312). Full-cache prep (c1 = 0) against
// the routed prep (cap = C1, c1 = C1, hi buffer biased by -C1 rows): the bytes of [0, C1) must match the first buffer
// and the bytes of [C1, N) the hi buffer.
//
// The reference is the non-fused path: the fused / LASTCOMB / PREPFOLD / LIVEPLAN / W18 env switches are unset here
// (IKF_ATT_SLOTW is left as set, it selects the same segment kernel on both sides).
//
// Build and run (cmake target under if (GGML_HIP) in tests/CMakeLists.txt):
//   cmake --build <build-dir> --target test-ikf-attn-spill
//   <build-dir>/bin/test-ikf-attn-spill
// Exit 1 if a call returns false, a tolerance is exceeded, or a bit-identity / byte check fails.

#include "../ggml/src/ggml-cuda/inkling/inkling-fast.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int kHead = 12, kKvHead = 4, kHd = 128, kNRel = 16, kExtent = 1024, kWindow = 1024, kL = 4;
constexpr int kBlk = 164;                        // ML8_4 kv_sc 2 block bytes
constexpr size_t kRow = (kKvHead / 2) * kBlk;    // bytes per cache position (K or V), 4 kv heads
constexpr int kC = kKvHead * kHd;                // K / V channels per position
constexpr double kTol = 1e-5;

#define CHECK(x)                                                                                    \
    do {                                                                                            \
        hipError_t e_ = (x);                                                                        \
        if (e_ != hipSuccess) {                                                                     \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e_));              \
            exit(1);                                                                                \
        }                                                                                           \
    } while (0)

const uint8_t kLut[16] = { 0x00, 0x18, 0x20, 0x24, 0x28, 0x2C, 0x30, 0x32, 0x34, 0x36, 0x38, 0x39, 0x3A, 0x3B, 0x3C, 0x3D };

// random ML8_4 rows (n_rows positions): random index / sign bytes, positive finite fp16 scales (exponent 14 or 15)
void fill_cache(uint8_t * d_dst, size_t n_rows, std::mt19937 & rng) {
    const size_t chunk = 65536;
    std::vector<uint8_t> stage(chunk * kRow);
    for (size_t r0 = 0; r0 < n_rows; r0 += chunk) {
        const size_t n = std::min(chunk, n_rows - r0);
        for (size_t i = 0; i < n * kRow; i++) stage[i] = (uint8_t) rng();
        for (size_t row = 0; row < n; row++)
            for (int b = 0; b < kKvHead / 2; b++)
                for (int s = 0; s < 2; s++) {
                    const uint16_t bits = (uint16_t) (((14u + (rng() & 1u)) << 10) | (rng() & 0x3FFu));
                    memcpy(stage.data() + row * kRow + (size_t) b * kBlk + 2 * s, &bits, sizeof(bits));
                }
        CHECK(hipMemcpy(d_dst + r0 * kRow, stage.data(), n * kRow, hipMemcpyHostToDevice));
    }
}

void fill_f(std::vector<float> & v, float lo, float hi, std::mt19937 & rng) {
    std::uniform_real_distribution<float> d(lo, hi);
    for (auto & x : v) x = d(rng);
}

float * to_dev(const std::vector<float> & h) {
    float * d = nullptr;
    CHECK(hipMalloc(&d, h.size() * sizeof(float)));
    CHECK(hipMemcpy(d, h.data(), h.size() * sizeof(float), hipMemcpyHostToDevice));
    return d;
}

float * alloc_f(size_t n) {
    float * d = nullptr;
    CHECK(hipMalloc(&d, n * sizeof(float)));
    return d;
}

uint8_t * alloc_u8(size_t n) {
    uint8_t * d = nullptr;
    CHECK(hipMalloc(&d, n));
    return d;
}

// Token layout of a batch. nseq == 1: the last T positions of the sequence. nseq > 1: min(4, T) segments, segment g is
// sequence g with its tokens at the end of the sequence (positions increasing). ms: 3 * IKF_MS_T (sequence, segment start
// index, segment length per token).
struct Batch {
    std::vector<int32_t> pos;
    std::vector<int32_t> ms;
};

Batch make_batch(int N, int T, int nseq) {
    Batch b;
    b.pos.assign(T, 0);
    b.ms.assign(3 * IKF_MS_T, 0);
    if (nseq == 1) {
        for (int t = 0; t < T; t++) b.pos[t] = N - T + t;
        return b;
    }
    const int nsg = std::min(4, T);
    int t = 0;
    for (int g = 0; g < nsg; g++) {
        const int len = T / nsg + (g < T % nsg ? 1 : 0);
        for (int j = 0; j < len; j++, t++) {
            b.pos[t] = N - len + j;
            b.ms[t] = g;
            b.ms[IKF_MS_T + t] = t - j;
            b.ms[2 * IKF_MS_T + t] = len;
        }
    }
    return b;
}

// max |a - b| and max |ref| over n floats
void diff_stats(const std::vector<float> & ref, const std::vector<float> & a, double & max_abs, double & max_ref) {
    max_abs = 0.0;
    max_ref = 0.0;
    for (size_t i = 0; i < ref.size(); i++) {
        max_abs = std::max(max_abs, (double) std::fabs(ref[i] - a[i]));
        max_ref = std::max(max_ref, (double) std::fabs(ref[i]));
    }
}

// relative error: max |a - ref| / max |ref|
double rel_err(const std::vector<float> & ref, const std::vector<float> & a) {
    double max_abs = 0.0, max_ref = 0.0;
    diff_stats(ref, a, max_abs, max_ref);
    return max_abs / std::max(max_ref, 1e-30);
}

// ---- host fp64 reference (single sequence) ----
// E4M3 (OCP) byte -> float
float e4m3_to_f(uint8_t b) {
    const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
    const float v = e == 0 ? ldexpf((float) m, -9) : ldexpf(1.0f + m / 8.0f, e - 7);
    return s ? -v : v;
}

// fp16 bits -> float (finite values only: the cache scales are positive normals)
float f16_to_f(uint16_t h) {
    const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 0 ? ldexpf((float) m, -24) : ldexpf(1.0f + m / 1024.0f, e - 15);
    return s ? -v : v;
}

// one ML8_4 kv_sc 2 row (4 kv heads, kRow bytes) -> kC floats, head h dim d at h * kHd + d. Layout of inkling-fast.h:
// block = 2 heads (kBlk B): scales [0..3] (fp16, element half of the block), index nibbles [4..131] (element 2p low, 2p+1
// high), sign bits [132..163] (element j sign = bit j % 8 of byte j / 8, set = negative). value = sign * lut[idx] * scale.
void dequant_row(const uint8_t * row, float * out) {
    for (int h = 0; h < kKvHead; h++) {
        const uint8_t * blk = row + (size_t) (h / 2) * kBlk;
        const int half = h % 2;
        const float sc = f16_to_f((uint16_t) (blk[2 * half] | (blk[2 * half + 1] << 8)));
        for (int d = 0; d < kHd; d++) {
            const int e = half * kHd + d;
            const uint8_t byte = blk[4 + e / 2];
            const int nib = (e & 1) ? (byte >> 4) : (byte & 15);
            const float sg = ((blk[132 + e / 8] >> (e % 8)) & 1) ? -1.0f : 1.0f;
            out[h * kHd + d] = sg * e4m3_to_f(kLut[nib]) * sc;
        }
    }
}

// fp64 attention of token t (single sequence, full layer, keys 0 .. pos). Formula of ik-attn.cu: logit_j = scale * q.k_j
// + B_j (bias unscaled, B = 0 outside [0, extent)), sink logit c = sink (raw), extra term exp(c) with zero value,
// out = sum_j exp(logit_j) v_j / (exp(c) + sum_j exp(logit_j)) * sigmoid(gate). out[h * kHd + d] for all kHead heads.
void ref_token_fp64(int t, int pos, const std::vector<float> & hq, const std::vector<float> & hr, const std::vector<float> & hs,
                    const std::vector<float> & hg, const std::vector<float> & hrel, const uint8_t * K, const uint8_t * V,
                    std::vector<double> & out) {
    const double sc = 1.0 / std::sqrt((double) kHd);
    const int gq = kHead / kKvHead;   // GQA group size
    std::vector<double> bias((size_t) kHead * kExtent, 0.0);
    for (int h = 0; h < kHead; h++)
        for (int d = 0; d < kExtent; d++) {
            double b = 0.0;
            for (int r = 0; r < kNRel; r++)
                b += (double) hr[((size_t) t * kHead + h) * kNRel + r] * hrel[(size_t) d * kNRel + r];
            bias[(size_t) h * kExtent + d] = b;
        }
    const size_t np = (size_t) pos + 1;
    std::vector<double> S((size_t) kHead * np);
    std::vector<float> row(kC);
    for (size_t j = 0; j < np; j++) {
        dequant_row(K + j * kRow, row.data());
        const size_t dist = (size_t) pos - j;
        for (int h = 0; h < kHead; h++) {
            const int g = h / gq;
            double dot = 0.0;
            for (int d = 0; d < kHd; d++)
                dot += (double) hq[((size_t) t * kHead + h) * kHd + d] * row[g * kHd + d];
            S[(size_t) h * np + j] = sc * dot + (dist < (size_t) kExtent ? bias[(size_t) h * kExtent + dist] : 0.0);
        }
    }
    std::vector<double> M(kHead), den(kHead);
    for (int h = 0; h < kHead; h++) {
        const double c = (double) hs[(size_t) t * kHead + h];
        double m = c;
        for (size_t j = 0; j < np; j++) m = std::max(m, S[(size_t) h * np + j]);
        M[h] = m;
        den[h] = std::exp(c - m);
    }
    for (int h = 0; h < kHead; h++)
        for (size_t j = 0; j < np; j++) {
            const double w = std::exp(S[(size_t) h * np + j] - M[h]);
            S[(size_t) h * np + j] = w;
            den[h] += w;
        }
    std::vector<double> num((size_t) kHead * kHd, 0.0);
    for (size_t j = 0; j < np; j++) {
        dequant_row(V + j * kRow, row.data());
        for (int h = 0; h < kHead; h++) {
            const int g = h / gq;
            const double w = S[(size_t) h * np + j];
            for (int d = 0; d < kHd; d++) num[(size_t) h * kHd + d] += w * row[g * kHd + d];
        }
    }
    out.assign((size_t) kHead * kHd, 0.0);
    for (int h = 0; h < kHead; h++)
        for (int d = 0; d < kHd; d++) {
            const double gt = hg[((size_t) t * kHead + h) * kHd + d];
            out[(size_t) h * kHd + d] = num[(size_t) h * kHd + d] / den[h] * (1.0 / (1.0 + std::exp(-gt)));
        }
}

bool run_attn_case(int N, int C1, int T, int nseq, std::mt19937 & rng) {
    const size_t nq = (size_t) T * kHead * kHd, nr = (size_t) T * kHead * kNRel, nh = (size_t) T * kHead;
    std::vector<float> hq(nq), hr(nr), hs(nh), hg(nq), hrel((size_t) kExtent * kNRel);
    fill_f(hq, -1.f, 1.f, rng);
    fill_f(hr, -1.f, 1.f, rng);
    fill_f(hs, -1.f, 1.f, rng);
    fill_f(hg, -1.f, 1.f, rng);
    fill_f(hrel, -0.1f, 0.1f, rng);
    float * d_q = to_dev(hq), * d_r = to_dev(hr), * d_sink = to_dev(hs), * d_gate = to_dev(hg), * d_rel = to_dev(hrel);
    float * d_out_ref = alloc_f(nq), * d_out_sp = alloc_f(nq);
    float * d_acc = alloc_f(nq), * d_ml = alloc_f(nh * 2);

    const Batch bt = make_batch(N, T, nseq);
    int32_t * d_pos = nullptr, * d_ms = nullptr;
    CHECK(hipMalloc(&d_pos, T * sizeof(int32_t)));
    CHECK(hipMemcpy(d_pos, bt.pos.data(), T * sizeof(int32_t), hipMemcpyHostToDevice));
    CHECK(hipMalloc(&d_ms, bt.ms.size() * sizeof(int32_t)));
    CHECK(hipMemcpy(d_ms, bt.ms.data(), bt.ms.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    uint8_t * d_lk = alloc_u8(16), * d_lv = alloc_u8(16);
    CHECK(hipMemcpy(d_lk, kLut, 16, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_lv, kLut, 16, hipMemcpyHostToDevice));

    uint8_t * d_K = alloc_u8((size_t) nseq * N * kRow), * d_V = alloc_u8((size_t) nseq * N * kRow);
    fill_cache(d_K, (size_t) nseq * N, rng);
    fill_cache(d_V, (size_t) nseq * N, rng);

    hipStream_t st;
    CHECK(hipStreamCreate(&st));

    // base args: everything but the cache, the outputs and the workspace
    auto make_base = [&]() {
        ikf_attn_args a;
        memset(&a, 0, sizeof(a));
        a.q = d_q;
        a.r = d_r;
        a.rel_bias = d_rel;
        a.sink = d_sink;
        a.gate = d_gate;
        a.is_swa = 0;
        a.window = kWindow;
        a.extent = kExtent;
        a.kv_fmt = IKF_KV_ML8_4;
        a.k_lut = d_lk;
        a.v_lut = d_lv;
        a.pos = d_pos;
        a.n_head = kHead;
        a.n_head_kv = kKvHead;
        a.hd = kHd;
        a.n_rel = kNRel;
        a.scale = 1.0f / sqrtf((float) kHd);
        a.kv_sc = 2;
        a.ms = nseq > 1 ? d_ms : nullptr;
        a.multi = nseq > 1 ? 1 : 0;
        return a;
    };

    const size_t ws_ref_b = ikf_attn_ws_bytes(T, kHead, kHd, N);
    float * d_ws_ref = alloc_f(ws_ref_b / sizeof(float));
    ikf_attn_args ref = make_base();
    ref.k_cache = d_K;
    ref.v_cache = d_V;
    ref.cap = N;
    ref.out = d_out_ref;
    ref.ws = d_ws_ref;
    ref.ws_bytes = ws_ref_b;
    bool ok = ikf_attn(&ref, T, N, st);
    CHECK(hipStreamSynchronize(st));
    std::vector<float> h_ref(nq), h_sp(nq);
    CHECK(hipMemcpy(h_ref.data(), d_out_ref, nq * sizeof(float), hipMemcpyDeviceToHost));

    // geometry noise: the same keys with another split plan (n_kv_max = 2N). Pure float / split-order change.
    const size_t ws_ref2_b = ikf_attn_ws_bytes(T, kHead, kHd, 2 * N);
    float * d_ws_ref2 = alloc_f(ws_ref2_b / sizeof(float));
    float * d_out_ref2 = alloc_f(nq);
    ikf_attn_args ref2 = ref;
    ref2.out = d_out_ref2;
    ref2.ws = d_ws_ref2;
    ref2.ws_bytes = ws_ref2_b;
    ok = ok && ikf_attn(&ref2, T, 2 * N, st);
    CHECK(hipStreamSynchronize(st));
    std::vector<float> h_ref2(nq);
    CHECK(hipMemcpy(h_ref2.data(), d_out_ref2, nq * sizeof(float), hipMemcpyDeviceToHost));
    printf("N=%d T=%d nseq=%d geometry noise: ikf_attn(n_kv_max=N) vs ikf_attn(n_kv_max=2N) rel=%.3e\n", N, T, nseq,
           rel_err(h_ref, h_ref2));
    CHECK(hipFree(d_ws_ref2));
    CHECK(hipFree(d_out_ref2));

    bool pass = true;
    if (C1 == 0) {
        // part1 + part2 over the full cache == ikf_attn (non-fused), bit for bit
        const size_t ws_b = ikf_attn_ws_bytes(T, kHead, kHd, N);
        float * d_ws = alloc_f(ws_b / sizeof(float));
        ikf_attn_args p1 = make_base();
        p1.k_cache = d_K;
        p1.v_cache = d_V;
        p1.cap = N;
        p1.ws = d_ws;
        p1.ws_bytes = ws_b;
        ikf_attn_args p2 = p1;
        p2.out = d_out_sp;
        ok = ok && ikf_attn_part1(&p1, T, N, st) && ikf_attn_part2(&p2, T, N, st);
        CHECK(hipStreamSynchronize(st));
        CHECK(hipMemcpy(h_sp.data(), d_out_sp, nq * sizeof(float), hipMemcpyDeviceToHost));
        const bool same = memcmp(h_ref.data(), h_sp.data(), nq * sizeof(float)) == 0;
        pass = ok && same;
        printf("N=%d C1=0 T=%d nseq=%d part1+part2 vs ikf_attn: %s %s\n", N, T, nseq, same ? "bit-identical" : "DIFFERS",
               ok ? "" : "(call returned false)");
        CHECK(hipFree(d_ws));
    } else {
        // spill: hot rows [0, C1) in buffer A (cap C1), cold rows [C1, N) in buffer B (cap N - C1, pointer biased by -C1 rows)
        const size_t nA = (size_t) nseq * C1 * kRow, nB = (size_t) nseq * (N - C1) * kRow;
        uint8_t * d_A = alloc_u8(nA), * d_VA = alloc_u8(nA), * d_B = alloc_u8(nB), * d_VB = alloc_u8(nB);
        for (int s = 0; s < nseq; s++) {
            const size_t src = (size_t) s * N * kRow, dA = (size_t) s * C1 * kRow, dB = (size_t) s * (N - C1) * kRow;
            CHECK(hipMemcpy(d_A + dA, d_K + src, (size_t) C1 * kRow, hipMemcpyDeviceToDevice));
            CHECK(hipMemcpy(d_VA + dA, d_V + src, (size_t) C1 * kRow, hipMemcpyDeviceToDevice));
            CHECK(hipMemcpy(d_B + dB, d_K + src + (size_t) C1 * kRow, (size_t) (N - C1) * kRow, hipMemcpyDeviceToDevice));
            CHECK(hipMemcpy(d_VB + dB, d_V + src + (size_t) C1 * kRow, (size_t) (N - C1) * kRow, hipMemcpyDeviceToDevice));
        }
        uint8_t * bK = (uint8_t *) ((uintptr_t) d_B - (uintptr_t) C1 * kRow);
        uint8_t * bV = (uint8_t *) ((uintptr_t) d_VB - (uintptr_t) C1 * kRow);

        const size_t ws_c1_b = ikf_attn_ws_bytes(T, kHead, kHd, C1);
        float * d_ws_c1 = alloc_f(ws_c1_b / sizeof(float));
        ikf_attn_args p1 = make_base();
        p1.k_cache = d_A;
        p1.v_cache = d_VA;
        p1.cap = C1;
        p1.k_lo = 0;
        p1.k_hi = C1;
        p1.ws = d_ws_c1;
        p1.ws_bytes = ws_c1_b;
        ok = ok && ikf_attn_part1(&p1, T, C1, st);

        const size_t ws_pt_b = ikf_attn_ws_bytes(T, kHead, kHd, N - C1);
        float * d_ws_pt = alloc_f(ws_pt_b / sizeof(float));
        ikf_attn_args p3 = make_base();
        p3.k_cache = bK;
        p3.v_cache = bV;
        p3.cap = N - C1;
        p3.k_lo = C1;
        p3.k_hi = 0;
        p3.ws = d_ws_pt;
        p3.ws_bytes = ws_pt_b;
        ok = ok && ikf_attn_partial(&p3, T, N - C1, d_acc, d_ml, st);

        ikf_attn_args p2 = p1;
        p2.out = d_out_sp;
        p2.x_acc = d_acc;
        p2.x_ml = d_ml;
        ok = ok && ikf_attn_part2(&p2, T, C1, st);
        CHECK(hipStreamSynchronize(st));
        CHECK(hipMemcpy(h_sp.data(), d_out_sp, nq * sizeof(float), hipMemcpyDeviceToHost));

        const double rel = rel_err(h_ref, h_sp);
        // fp64 reference on up to three sampled tokens (single sequence only): errors of ikf_attn and of the spill vs fp64
        double e_ikf64 = -1.0, e_sp64 = -1.0;
        if (nseq == 1) {
            std::vector<uint8_t> hK((size_t) N * kRow), hV((size_t) N * kRow);
            CHECK(hipMemcpy(hK.data(), d_K, hK.size(), hipMemcpyDeviceToHost));
            CHECK(hipMemcpy(hV.data(), d_V, hV.size(), hipMemcpyDeviceToHost));
            std::vector<int> samp;
            for (int t : { 0, T / 2, T - 1 })
                if (std::find(samp.begin(), samp.end(), t) == samp.end()) samp.push_back(t);
            std::vector<float> g_ref, g_ikf, g_sp;
            for (int t : samp) {
                std::vector<double> o64;
                ref_token_fp64(t, bt.pos[t], hq, hr, hs, hg, hrel, hK.data(), hV.data(), o64);
                for (double x : o64) g_ref.push_back((float) x);
                const size_t off = (size_t) t * kHead * kHd;
                g_ikf.insert(g_ikf.end(), h_ref.begin() + off, h_ref.begin() + off + kHead * kHd);
                g_sp.insert(g_sp.end(), h_sp.begin() + off, h_sp.begin() + off + kHead * kHd);
            }
            e_ikf64 = rel_err(g_ref, g_ikf);
            e_sp64 = rel_err(g_ref, g_sp);
        }
        // criterion: single sequence T > 1 (bf16 WMMA / prefill paths): spill error vs fp64 within 1.5x of the ikf_attn
        // error vs fp64 (+ 1e-6). T = 1 and multi-sequence (f32 paths): spill vs ikf_attn within 1e-5.
        if (nseq == 1 && T > 1) pass = ok && e_sp64 <= 1.5 * e_ikf64 + 1e-6;
        else                    pass = ok && rel <= kTol;
        printf("N=%d C1=%d T=%d nseq=%d spill_vs_ikf=%.3e err_ikf_vs_fp64=%.3e err_spill_vs_fp64=%.3e %s%s\n", N, C1, T, nseq,
               rel, e_ikf64, e_sp64, pass ? "PASS" : "FAIL", ok ? "" : " (call returned false)");

        CHECK(hipFree(d_A));
        CHECK(hipFree(d_VA));
        CHECK(hipFree(d_B));
        CHECK(hipFree(d_VB));
        CHECK(hipFree(d_ws_c1));
        CHECK(hipFree(d_ws_pt));
    }

    CHECK(hipStreamDestroy(st));
    CHECK(hipFree(d_ws_ref));
    CHECK(hipFree(d_q));
    CHECK(hipFree(d_r));
    CHECK(hipFree(d_sink));
    CHECK(hipFree(d_gate));
    CHECK(hipFree(d_rel));
    CHECK(hipFree(d_out_ref));
    CHECK(hipFree(d_out_sp));
    CHECK(hipFree(d_acc));
    CHECK(hipFree(d_ml));
    CHECK(hipFree(d_pos));
    CHECK(hipFree(d_ms));
    CHECK(hipFree(d_lk));
    CHECK(hipFree(d_lv));
    CHECK(hipFree(d_K));
    CHECK(hipFree(d_V));
    return pass;
}

// ikf_attn_prep, full cache (c1 = 0) vs routed (cap C1, c1 = C1, hi buffer biased by -C1 rows). T rows at positions around C1.
bool run_prep_case(int N, int C1, int T, std::mt19937 & rng) {
    std::vector<float> hq((size_t) T * kHead * kHd), hk((size_t) T * kC), hv((size_t) T * kC), hr((size_t) T * kHead * kNRel);
    std::vector<float> hkd((size_t) T * kKvHead * kL), hvd((size_t) T * kKvHead * kL);
    std::vector<float> hkw((size_t) kC * kL), hvw((size_t) kC * kL), hqc((size_t) kHead * kHd), hrc((size_t) kHead * kNRel);
    std::vector<float> hcs((size_t) 2 * kC * (kL - 1));
    fill_f(hq, -1.f, 1.f, rng);
    fill_f(hk, -1.f, 1.f, rng);
    fill_f(hv, -1.f, 1.f, rng);
    fill_f(hr, -1.f, 1.f, rng);
    fill_f(hkd, -0.3f, 0.3f, rng);
    fill_f(hvd, -0.3f, 0.3f, rng);
    fill_f(hkw, -0.3f, 0.3f, rng);
    fill_f(hvw, -0.3f, 0.3f, rng);
    fill_f(hqc, 0.5f, 1.5f, rng);
    fill_f(hrc, 0.5f, 1.5f, rng);
    fill_f(hcs, -1.f, 1.f, rng);
    float * d_q = to_dev(hq), * d_k = to_dev(hk), * d_v = to_dev(hv), * d_r = to_dev(hr);
    float * d_kd = to_dev(hkd), * d_vd = to_dev(hvd), * d_kw = to_dev(hkw), * d_vw = to_dev(hvw);
    float * d_qc = to_dev(hqc), * d_rc = to_dev(hrc), * d_cs0 = to_dev(hcs), * d_cs = alloc_f(hcs.size());
    float * d_qout = alloc_f((size_t) T * kHead * kHd), * d_rout = alloc_f((size_t) T * kHead * kNRel);
    float * d_kvtmp = alloc_f((size_t) T * 2 * kC);

    std::vector<int32_t> hp(T);
    for (int t = 0; t < T; t++) hp[t] = C1 - T / 2 + t;
    int32_t * d_pos = nullptr;
    CHECK(hipMalloc(&d_pos, T * sizeof(int32_t)));
    CHECK(hipMemcpy(d_pos, hp.data(), T * sizeof(int32_t), hipMemcpyHostToDevice));
    uint8_t * d_lk = alloc_u8(16), * d_lv = alloc_u8(16);
    CHECK(hipMemcpy(d_lk, kLut, 16, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_lv, kLut, 16, hipMemcpyHostToDevice));

    uint8_t * d_KR = alloc_u8((size_t) N * kRow), * d_VR = alloc_u8((size_t) N * kRow);
    CHECK(hipMemset(d_KR, 0, (size_t) N * kRow));
    CHECK(hipMemset(d_VR, 0, (size_t) N * kRow));
    uint8_t * d_A = alloc_u8((size_t) C1 * kRow), * d_VA = alloc_u8((size_t) C1 * kRow);
    uint8_t * d_B = alloc_u8((size_t) (N - C1) * kRow), * d_VB = alloc_u8((size_t) (N - C1) * kRow);
    CHECK(hipMemset(d_A, 0, (size_t) C1 * kRow));
    CHECK(hipMemset(d_VA, 0, (size_t) C1 * kRow));
    CHECK(hipMemset(d_B, 0, (size_t) (N - C1) * kRow));
    CHECK(hipMemset(d_VB, 0, (size_t) (N - C1) * kRow));
    uint8_t * bK = (uint8_t *) ((uintptr_t) d_B - (uintptr_t) C1 * kRow);
    uint8_t * bV = (uint8_t *) ((uintptr_t) d_VB - (uintptr_t) C1 * kRow);

    hipStream_t st;
    CHECK(hipStreamCreate(&st));
    auto make = [&](void * kc, void * vc, int cap, int c1, void * khi, void * vhi, int cap_hi) {
        ikf_attn_prep_args a;
        memset(&a, 0, sizeof(a));
        a.q = d_q;
        a.k = d_k;
        a.v = d_v;
        a.r = d_r;
        a.kdyn = d_kd;
        a.vdyn = d_vd;
        a.k_conv_w = d_kw;
        a.v_conv_w = d_vw;
        a.q_clip_w = d_qc;
        a.rel_clip_w = d_rc;
        a.conv_state = d_cs;
        a.k_cache = kc;
        a.v_cache = vc;
        a.cap = cap;
        a.is_swa = 0;
        a.kv_fmt = IKF_KV_ML8_4;
        a.k_lut = d_lk;
        a.v_lut = d_lv;
        a.kv_tmp = d_kvtmp;
        a.pos = d_pos;
        a.q_out = d_qout;
        a.r_out = d_rout;
        a.n_head = kHead;
        a.n_head_kv = kKvHead;
        a.hd = kHd;
        a.n_rel = kNRel;
        a.L = kL;
        a.qk_clip = 2.0f;
        a.rel_clip = 2.0f;
        a.eps_rms = 1e-6f;
        a.log_scale_alpha = 0.0f;
        a.log_scale_floor = 1024;
        a.kv_rot = 0;
        a.kv_sc = 2;
        a.c1 = c1;
        a.k_hi_cache = khi;
        a.v_hi_cache = vhi;
        a.cap_hi = cap_hi;
        return a;
    };

    ikf_attn_prep_args ref = make(d_KR, d_VR, N, 0, nullptr, nullptr, 0);
    CHECK(hipMemcpy(d_cs, d_cs0, hcs.size() * sizeof(float), hipMemcpyDeviceToDevice));
    bool ok = ikf_attn_prep(&ref, T, st);
    ikf_attn_prep_args rt = make(d_A, d_VA, C1, C1, bK, bV, N - C1);
    CHECK(hipMemcpy(d_cs, d_cs0, hcs.size() * sizeof(float), hipMemcpyDeviceToDevice));
    ok = ok && ikf_attn_prep(&rt, T, st);
    CHECK(hipStreamSynchronize(st));

    std::vector<uint8_t> hKR((size_t) N * kRow), hVR((size_t) N * kRow), hA((size_t) C1 * kRow), hVA((size_t) C1 * kRow);
    std::vector<uint8_t> hB((size_t) (N - C1) * kRow), hVB((size_t) (N - C1) * kRow);
    CHECK(hipMemcpy(hKR.data(), d_KR, hKR.size(), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(hVR.data(), d_VR, hVR.size(), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(hA.data(), d_A, hA.size(), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(hVA.data(), d_VA, hVA.size(), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(hB.data(), d_B, hB.size(), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(hVB.data(), d_VB, hVB.size(), hipMemcpyDeviceToHost));

    size_t bad = 0;
    for (size_t i = 0; i < hA.size(); i++) bad += hA[i] != hKR[i];
    for (size_t i = 0; i < hVA.size(); i++) bad += hVA[i] != hVR[i];
    for (size_t i = 0; i < hB.size(); i++) bad += hB[i] != hKR[(size_t) C1 * kRow + i];
    for (size_t i = 0; i < hVB.size(); i++) bad += hVB[i] != hVR[(size_t) C1 * kRow + i];
    const bool pass = ok && bad == 0;
    printf("prep T=%d C1=%d positions [%d, %d]: mismatched bytes %zu %s%s\n", T, C1, hp[0], hp[T - 1], bad,
           pass ? "PASS" : "FAIL", ok ? "" : " (call returned false)");

    CHECK(hipStreamDestroy(st));
    CHECK(hipFree(d_q));
    CHECK(hipFree(d_k));
    CHECK(hipFree(d_v));
    CHECK(hipFree(d_r));
    CHECK(hipFree(d_kd));
    CHECK(hipFree(d_vd));
    CHECK(hipFree(d_kw));
    CHECK(hipFree(d_vw));
    CHECK(hipFree(d_qc));
    CHECK(hipFree(d_rc));
    CHECK(hipFree(d_cs0));
    CHECK(hipFree(d_cs));
    CHECK(hipFree(d_qout));
    CHECK(hipFree(d_rout));
    CHECK(hipFree(d_kvtmp));
    CHECK(hipFree(d_pos));
    CHECK(hipFree(d_lk));
    CHECK(hipFree(d_lv));
    CHECK(hipFree(d_KR));
    CHECK(hipFree(d_VR));
    CHECK(hipFree(d_A));
    CHECK(hipFree(d_VA));
    CHECK(hipFree(d_B));
    CHECK(hipFree(d_VB));
    return pass;
}

} // namespace

int main() {
    // the reference is the non-fused path (see the header comment)
    unsetenv("IKF_ATT_FUSE");
    unsetenv("IKF_ATT_LASTCOMB");
    unsetenv("IKF_ATT_PREPFOLD");
    unsetenv("IKF_ATT_LIVEPLAN");
    unsetenv("IKF_ATT_T1_V2");

    std::mt19937 rng(20261126);
    int fails = 0;

    const int ns_single[] = { 40000, 300000 };
    const int ts_single[] = { 1, 2, 5, 16, 64, 1024 };
    for (int N : ns_single) {
        const int C1 = (N / 3) / 256 * 256;
        for (int T : ts_single) fails += !run_attn_case(N, C1, T, 1, rng);
    }
    for (int T : { 1, 5, 16, 64 }) fails += !run_attn_case(40000, 0, T, 1, rng);

    const int C1m = 13312;
    for (int T : { 2, 5, 16, 32 }) fails += !run_attn_case(40000, C1m, T, 4, rng);
    for (int T : { 5, 32 }) fails += !run_attn_case(40000, 0, T, 4, rng);

    for (int T : { 24, 8 }) fails += !run_prep_case(40000, C1m, T, rng);

    printf("%s: %d failing case(s)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
