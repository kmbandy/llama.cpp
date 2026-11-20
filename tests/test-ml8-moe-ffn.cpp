// test-ml8-moe-ffn - ml8-4 fused MoE FFN (GGML_OP_ML8_MOE_FFN), CPU, plus GPU for the masked op.
//
// (a) Packer round-trip (ml8-moe-layout.h, moe_v1): every code, scale and LUT byte.
// (b) CPU op vs an independent reference that reads the ORIGINAL block_ml8_4 (LUT values via
//     dequantize_row_ml8_4_with_lut) and follows the GPU op order of ml8-moe-ref.h. Reports the
//     error against an ideal double-precision reference (no activation quant, no bf16) as well
//     (print only).
// (c) Output is bit-identical for 1 and 4 threads.
// (d) GPU only: ggml_ml8_moe_ffn_masked (expert_mask). All-ones mask == unmasked op (bit-identical),
//     all-zeros mask == exact zero, M + ~M == full (bf16 tolerance), a token with all top-k experts
//     masked gives a zero row. Skipped (not failed) when no GPU device supports the masked op.
// Both activation paths are covered: bf16 (act_mode 2 / auto decode) and fp8 (act_mode 1 / auto
// prefill). The reference picks the same path by ml8_moe_pick_bf16_act.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-ml8.h"
#include "ggml-impl.h"
#include "ggml-quants.h"
#include "ggml-common.h"
#include "ml8-moe-layout.h"
#include "ml8-moe-ref.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int g_fail = 0;

#define CHECK(cond, ...)                 \
    do {                                 \
        if (!(cond)) {                   \
            std::printf("[FAIL] " __VA_ARGS__); \
            std::printf("\n");           \
            g_fail++;                    \
        }                                \
    } while (0)

static std::mt19937 g_rng(12345);

static float frand(float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    return d(g_rng);
}

// Random orthogonal a x a matrix (row-major, M[i*a+j]) via Gram-Schmidt on gaussians.
static std::vector<float> random_orth(int a) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<std::vector<double>> cols(a, std::vector<double>(a));
    for (int c = 0; c < a; c++) {
        for (int i = 0; i < a; i++) {
            cols[c][i] = nd(g_rng);
        }
        for (int p = 0; p < c; p++) {
            double dot = 0.0;
            for (int i = 0; i < a; i++) dot += cols[c][i] * cols[p][i];
            for (int i = 0; i < a; i++) cols[c][i] -= dot * cols[p][i];
        }
        double nrm = 0.0;
        for (int i = 0; i < a; i++) nrm += cols[c][i] * cols[c][i];
        nrm = std::sqrt(nrm);
        for (int i = 0; i < a; i++) cols[c][i] /= nrm;
    }
    std::vector<float> M(a * a);
    for (int i = 0; i < a; i++)
        for (int j = 0; j < a; j++)
            M[i * a + j] = (float) cols[j][i];
    return M;
}

// ---------------------------------------------------------------------------
// (a) packer round-trip
// ---------------------------------------------------------------------------
static void test_pack_roundtrip(int K, int N) {
    const int KB = K / QK_ML8;
    std::vector<block_ml8_4> blk((size_t) N * KB);
    for (auto & b : blk) {
        b.scale = frand(0.01f, 2.0f);
        for (auto & q : b.qs) q = (uint8_t) (g_rng() & 0xFF);
    }
    std::vector<uint8_t> lut((size_t) KB * 16);
    for (auto & v : lut) v = (uint8_t) (g_rng() & 0xFF);

    std::vector<uint8_t> blob(ml8_moe_v1_role_bytes(K, N));
    CHECK(ml8_moe_v1_role_bytes(K, N) == (size_t) N * K / 2 + (size_t) N * KB * 4 + (size_t) KB * 16,
          "role_bytes(%d,%d) mismatch", K, N);
    ml8_moe_v1_pack(blk.data(), lut.data(), K, N, blob.data());

    int bad_codes = 0, bad_scales = 0, bad_lut = 0;
    for (int n = 0; n < N; n++) {
        for (int k = 0; k < K; k++) {
            const block_ml8_4 & b = blk[(size_t) n * KB + k / QK_ML8];
            const int idx = k % QK_ML8;
            const uint8_t want = (uint8_t) ((b.qs[idx / 2] >> ((idx & 1) * 4)) & 0x0F);
            if (ml8_moe_v1_unpack_code(blob.data(), K, N, n, k) != want) bad_codes++;
        }
        for (int g = 0; g < KB; g++) {
            const float got  = ml8_moe_v1_scale(blob.data(), K, N, n, g);
            const float want = blk[(size_t) n * KB + g].scale;
            if (std::memcmp(&got, &want, sizeof(float)) != 0) bad_scales++;
        }
    }
    for (int g = 0; g < KB; g++)
        for (int c = 0; c < 16; c++)
            if (ml8_moe_v1_lut(blob.data(), K, N, g, c) != lut[(size_t) g * 16 + c]) bad_lut++;

    std::printf("  pack K=%d N=%d: bytes=%zu bad_codes=%d bad_scales=%d bad_lut=%d\n",
                K, N, blob.size(), bad_codes, bad_scales, bad_lut);
    CHECK(bad_codes == 0 && bad_scales == 0 && bad_lut == 0, "pack round-trip K=%d N=%d", K, N);
}

// ---------------------------------------------------------------------------
// Test model: random experts, original blocks + LUTs kept for the reference.
// ---------------------------------------------------------------------------
struct Cfg {
    int n_embd, n_ff, n_as, top_k, T;
    bool x_bf16;
    int a_gu, b_gu, a_dn, b_dn;
    float clamp;
    int act_mode;   // op_params[12]: 0 auto, 1 force fp8, 2 force bf16
};

struct Result {
    std::vector<double> out;    // quantized-path reference
    std::vector<double> ideal;  // no activation quant, no bf16 rounding
};

struct Role {
    int K = 0, N = 0;
    std::vector<block_ml8_4> blk;   // [E][N][K/64]
    std::vector<uint8_t>     lut;   // [E][K/64][16]
    std::vector<std::vector<uint8_t>> blob;  // packed per expert
};

static Role make_role(int K, int N, int n_as) {
    Role r;
    r.K = K;
    r.N = N;
    const int KB = K / QK_ML8;
    r.blk.resize((size_t) n_as * N * KB);
    r.lut.resize((size_t) n_as * KB * 16);
    for (auto & b : r.blk) {
        b.scale = frand(0.02f, 0.1f);
        for (auto & q : b.qs) q = (uint8_t) (g_rng() & 0xFF);
    }
    // Finite E4M3 entries with magnitude < 2: bytes 0x00..0x3F plus sign bit.
    for (auto & v : r.lut) v = (uint8_t) ((g_rng() % 0x40) | ((g_rng() & 1) << 7));
    r.blob.resize(n_as);
    for (int e = 0; e < n_as; e++) {
        r.blob[e].resize(ml8_moe_v1_role_bytes(K, N));
        ml8_moe_v1_pack(r.blk.data() + (size_t) e * N * KB, r.lut.data() + (size_t) e * KB * 16,
                        K, N, r.blob[e].data());
    }
    return r;
}

// Test data for one case. Generated in the order run_case has always used: gate, up, down roles,
// h_a matrices, x, ids, rw, then the arena. Shared by the CPU and GPU cases.
struct Data {
    Role gate, up, down;
    std::vector<float>   Ha_gu, Ha_dn;
    std::vector<float>   x;
    std::vector<int32_t> ids;
    std::vector<float>   rw;
    std::vector<uint8_t> arena_host;   // all expert blobs, each 256-B aligned
    std::vector<int64_t> og, ou, od;   // per-expert byte offsets into arena_host
};

static Data make_data(const Cfg & c) {
    Data d;
    d.gate = make_role(c.n_embd, c.n_ff, c.n_as);
    d.up   = make_role(c.n_embd, c.n_ff, c.n_as);
    d.down = make_role(c.n_ff, c.n_embd, c.n_as);

    if (c.a_gu) d.Ha_gu = c.a_gu == 1 ? std::vector<float>{ 1.0f } : random_orth(c.a_gu);
    if (c.a_dn) d.Ha_dn = c.a_dn == 1 ? std::vector<float>{ 1.0f } : random_orth(c.a_dn);

    // Inputs. x is stored as F32 or BF16; the reference sees the stored values.
    d.x.resize((size_t) c.T * c.n_embd);
    for (auto & v : d.x) v = frand(-1.0f, 1.0f);
    if (c.x_bf16) {
        for (auto & v : d.x) v = ggml_compute_bf16_to_fp32(GGML_FP32_TO_BF16(v));
    }
    d.ids.resize((size_t) c.T * c.top_k);
    for (auto & v : d.ids) v = (int32_t) (g_rng() % (unsigned) c.n_as);
    d.rw.resize((size_t) c.T * c.top_k);
    for (auto & v : d.rw) v = frand(0.0f, 1.0f);

    // All expert blobs go into one arena (each 256-B aligned); the op gets arena + byte offsets.
    d.og.resize((size_t) c.n_as);
    d.ou.resize((size_t) c.n_as);
    d.od.resize((size_t) c.n_as);
    auto place = [&](const std::vector<std::vector<uint8_t>> & blobs, std::vector<int64_t> & off) {
        for (int e = 0; e < c.n_as; e++) {
            d.arena_host.resize((d.arena_host.size() + 255) & ~(size_t) 255, 0);
            off[e] = (int64_t) d.arena_host.size();
            d.arena_host.insert(d.arena_host.end(), blobs[e].begin(), blobs[e].end());
        }
    };
    place(d.gate.blob, d.og);
    place(d.up.blob, d.ou);
    place(d.down.blob, d.od);
    return d;
}

// Naive rotation in double: y = unflatten(H_a^T X H_b), H_b[j][l] = (-1)^popcount(j&l) / sqrt(b).
static std::vector<double> ref_rotate(const std::vector<double> & x, int a, int b, const std::vector<float> & Ha) {
    std::vector<double> xp((size_t) a * b, 0.0), y((size_t) a * b, 0.0);
    for (int k = 0; k < a; k++)
        for (int l = 0; l < b; l++) {
            double s = 0.0;
            for (int i = 0; i < a; i++) s += (double) Ha[i * a + k] * x[i * b + l];
            xp[k * b + l] = s;
        }
    for (int k = 0; k < a; k++)
        for (int l = 0; l < b; l++) {
            double s = 0.0;
            for (int j = 0; j < b; j++) {
                const int sign = __builtin_popcount(j & l) & 1 ? -1 : 1;
                s += xp[k * b + j] * sign / std::sqrt((double) b);
            }
            y[k * b + l] = s;
        }
    return y;
}

// bf16-activation fold, written out naively (independent of gemm_fold_pair_bf16): per 128-K pair,
// P_g = double dot over the 64-K group cast to f32, v = fma(P_odd, s_odd, P_even*s_even), acc += v.
static float row_fold_bf16(const std::vector<float> & w, const block_ml8_4 * blocks, const float * q, int K) {
    float acc = 0.0f;
    for (int p = 0; p < K / 128; p++) {
        float P[2];
        for (int i = 0; i < 2; i++) {
            const int g = 2 * p + i;
            double s = 0.0;
            for (int k = 0; k < 64; k++) {
                s += (double) w[(size_t) g * 64 + k] * (double) q[(size_t) g * 64 + k];
            }
            P[i] = (float) s;
        }
        const float v = std::fma(P[1], blocks[2 * p + 1].scale, P[0] * blocks[2 * p].scale);
        acc = acc + v;
    }
    return acc;
}

// Quantized reference: the op order of ml8-moe-ref.h. Weights come from the ORIGINAL blocks: each
// row is decoded by dequantize_row_ml8_4_with_lut on a copy whose block scale is forced to 1, which
// gives the exact E4M3 LUT values; the block scale enters after the 64-K group sums, as on the GPU.
static std::vector<float> lut_row(const block_ml8_4 * row, const uint8_t * lut, int K) {
    const int KB = K / QK_ML8;
    std::vector<block_ml8_4> b(row, row + KB);
    for (auto & blk : b) {
        blk.scale = 1.0f;
    }
    std::vector<float> out((size_t) K);
    dequantize_row_ml8_4_with_lut(b.data(), lut, out.data(), K);
    return out;
}

// One output element: 128-K pairs ascending, P_g per 64-K group, block scales from the original blocks.
static float row_fold(const std::vector<float> & w, const block_ml8_4 * blocks, const float * q,
                      const float * as, int K) {
    float acc = 0.0f;
    for (int p = 0; p < K / 128; p++) {
        const float P0 = ml8ref::gemm_group_sum(&w[(size_t) (2 * p) * 64], &q[(size_t) (2 * p) * 64]);
        const float P1 = ml8ref::gemm_group_sum(&w[(size_t) (2 * p + 1) * 64], &q[(size_t) (2 * p + 1) * 64]);
        acc = ml8ref::gemm_fold_pair(acc, P0, blocks[2 * p].scale, P1, blocks[2 * p + 1].scale, as[p]);
    }
    return acc;
}

static Result reference(const Cfg & c, const Role & gate, const Role & up, const Role & down,
                        const std::vector<float> & x, const std::vector<int32_t> & ids,
                        const std::vector<float> & rw, const std::vector<float> & Ha_gu,
                        const std::vector<float> & Ha_dn, bool bf16_act) {
    Result R;
    R.out.assign((size_t) c.T * c.n_embd, 0.0);
    R.ideal.assign((size_t) c.T * c.n_embd, 0.0);
    const int KBg = c.n_embd / QK_ML8;
    const int KBd = c.n_ff / QK_ML8;
    const ml8ref::rot_kind kind_gu = c.a_gu ? ml8ref::ROT_KRON : ml8ref::ROT_NONE;
    const ml8ref::rot_kind kind_dn = c.a_dn ? ml8ref::ROT_KRON : ml8ref::ROT_NONE;
    std::vector<float> tmp((size_t) std::max(c.n_embd, c.n_ff));

    for (int t = 0; t < c.T; t++) {
        // Ideal path (double, no quantization): naive rotation of x.
        std::vector<double> xin(c.n_embd);
        for (int i = 0; i < c.n_embd; i++) xin[i] = (double) x[(size_t) t * c.n_embd + i];
        std::vector<double> xr = c.a_gu ? ref_rotate(xin, c.a_gu, c.b_gu, Ha_gu) : xin;

        // Quantized path: op order from ml8-moe-ref.h.
        std::vector<float> xf(x.begin() + (size_t) t * c.n_embd, x.begin() + (size_t) (t + 1) * c.n_embd);
        std::vector<float> xrot((size_t) c.n_embd);
        const float * xsrc = xf.data();
        if (kind_gu != ml8ref::ROT_NONE) {
            ml8ref::rotate_row(xf.data(), Ha_gu.data(), c.a_gu, c.b_gu, kind_gu, xrot.data(), tmp.data());
            xsrc = xrot.data();
        }
        std::vector<float> xq((size_t) c.n_embd), xs((size_t) c.n_embd / 128);
        if (bf16_act) {
            ml8ref::bf16_act_row(xsrc, c.n_embd, xq.data());
        } else {
            ml8ref::quant_row(xsrc, c.n_embd, nullptr, xq.data(), xs.data());
        }

        std::vector<double> y_q((size_t) c.top_k * c.n_embd), y_i((size_t) c.top_k * c.n_embd);

        for (int k = 0; k < c.top_k; k++) {
            const int e = ids[(size_t) t * c.top_k + k];
            const uint8_t * lut_g = gate.lut.data() + (size_t) e * KBg * 16;
            const uint8_t * lut_u = up.lut.data() + (size_t) e * KBg * 16;
            const uint8_t * lut_d = down.lut.data() + (size_t) e * KBd * 16;
            const block_ml8_4 * bg = gate.blk.data() + (size_t) e * c.n_ff * KBg;
            const block_ml8_4 * bu = up.blk.data() + (size_t) e * c.n_ff * KBg;
            const block_ml8_4 * bd = down.blk.data() + (size_t) e * c.n_embd * KBd;

            std::vector<double> h_q(c.n_ff), h_i(c.n_ff);
            std::vector<float> wrow_g((size_t) c.n_embd), wrow_u((size_t) c.n_embd);
            for (int n = 0; n < c.n_ff; n++) {
                const block_ml8_4 * brg = bg + (size_t) n * KBg;
                const block_ml8_4 * bru = bu + (size_t) n * KBg;

                // Quantized: E4M3 LUT weights, fold, swiglu epilogue.
                const std::vector<float> wg = lut_row(brg, lut_g, c.n_embd);
                const std::vector<float> wu = lut_row(bru, lut_u, c.n_embd);
                const float gq = bf16_act ? row_fold_bf16(wg, brg, xq.data(), c.n_embd)
                                          : row_fold(wg, brg, xq.data(), xs.data(), c.n_embd);
                const float uq = bf16_act ? row_fold_bf16(wu, bru, xq.data(), c.n_embd)
                                          : row_fold(wu, bru, xq.data(), xs.data(), c.n_embd);
                h_q[n] = (double) ml8ref::bf16_to_f32(ml8ref::swiglu_bf16(gq, uq, c.clamp));

                // Ideal: dequantized weights (scale applied), double precision.
                dequantize_row_ml8_4_with_lut(brg, lut_g, wrow_g.data(), c.n_embd);
                dequantize_row_ml8_4_with_lut(bru, lut_u, wrow_u.data(), c.n_embd);
                double g_i = 0.0, u_i = 0.0;
                for (int i = 0; i < c.n_embd; i++) {
                    g_i += (double) wrow_g[i] * xr[i];
                    u_i += (double) wrow_u[i] * xr[i];
                }
                if (c.clamp > 0.0f) {
                    g_i = std::fmin(g_i, c.clamp);
                    u_i = std::fmax(std::fmin(u_i, c.clamp), -c.clamp);
                }
                h_i[n] = g_i / (1.0 + std::exp(-g_i)) * u_i;
            }

            // Down: rotate h (f32 of bf16 values), quantize per 128, fold, bf16.
            std::vector<float> hf((size_t) c.n_ff);
            for (int i = 0; i < c.n_ff; i++) hf[i] = (float) h_q[i];
            std::vector<float> hrot((size_t) c.n_ff);
            const float * hsrc = hf.data();
            if (kind_dn != ml8ref::ROT_NONE) {
                ml8ref::rotate_row(hf.data(), Ha_dn.data(), c.a_dn, c.b_dn, kind_dn, hrot.data(), tmp.data());
                hsrc = hrot.data();
            }
            std::vector<float> hq((size_t) c.n_ff), hs((size_t) c.n_ff / 128);
            if (bf16_act) {
                ml8ref::bf16_act_row(hsrc, c.n_ff, hq.data());
            } else {
                ml8ref::quant_row(hsrc, c.n_ff, nullptr, hq.data(), hs.data());
            }
            std::vector<double> hr_i = c.a_dn ? ref_rotate(h_i, c.a_dn, c.b_dn, Ha_dn) : h_i;

            std::vector<float> wrow_d((size_t) c.n_ff);
            for (int n = 0; n < c.n_embd; n++) {
                const block_ml8_4 * brd = bd + (size_t) n * KBd;
                const std::vector<float> wd = lut_row(brd, lut_d, c.n_ff);
                const float acc = bf16_act ? row_fold_bf16(wd, brd, hq.data(), c.n_ff)
                                           : row_fold(wd, brd, hq.data(), hs.data(), c.n_ff);
                y_q[(size_t) k * c.n_embd + n] = (double) ml8ref::bf16_to_f32(ml8ref::down_bf16(acc));

                dequantize_row_ml8_4_with_lut(brd, lut_d, wrow_d.data(), c.n_ff);
                double yi = 0.0;
                for (int i = 0; i < c.n_ff; i++) yi += (double) wrow_d[i] * hr_i[i];
                y_i[(size_t) k * c.n_embd + n] = yi;
            }
        }

        // Route-weighted combine: f32, slots ascending, bf16 at the end. Ideal: double.
        for (int n = 0; n < c.n_embd; n++) {
            float aq = 0.0f;
            double ai = 0.0;
            for (int k = 0; k < c.top_k; k++) {
                const float w = rw[(size_t) t * c.top_k + k];
                aq = ml8ref::combine_term(aq, w, (float) y_q[(size_t) k * c.n_embd + n]);
                ai += (double) w * y_i[(size_t) k * c.n_embd + n];
            }
            R.out[(size_t) t * c.n_embd + n] = (double) ml8ref::bf16_to_f32(ml8ref::combine_bf16(aq, false, 0.0f));
            R.ideal[(size_t) t * c.n_embd + n] = ai;
        }
    }
    return R;
}

static double rel_frob(const std::vector<double> & a, const std::vector<double> & b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); i++) {
        num += (a[i] - b[i]) * (a[i] - b[i]);
        den += b[i] * b[i];
    }
    return std::sqrt(num / den);
}

static bool run_case(const char * name, const Cfg & c) {
    const bool bf16_act = ml8_moe_pick_bf16_act(c.act_mode, (int64_t) c.T * c.top_k, c.n_as);
    std::printf("# case %s: n_embd=%d n_ff=%d n_as=%d top_k=%d T=%d x=%s gu=(a=%d,b=%d) dn=(a=%d,b=%d) clamp=%.1f act_mode=%d (%s)\n",
                name, c.n_embd, c.n_ff, c.n_as, c.top_k, c.T, c.x_bf16 ? "bf16" : "f32",
                c.a_gu, c.b_gu, c.a_dn, c.b_dn, c.clamp, c.act_mode, bf16_act ? "bf16 act" : "fp8 act");

    const Data d = make_data(c);
    const Role & gate = d.gate;
    const Role & up   = d.up;
    const Role & down = d.down;
    const std::vector<float> & Ha_gu = d.Ha_gu;
    const std::vector<float> & Ha_dn = d.Ha_dn;
    const std::vector<float> & x = d.x;
    const std::vector<int32_t> & ids = d.ids;
    const std::vector<float> & rw = d.rw;
    const std::vector<uint8_t> & arena_host = d.arena_host;
    const std::vector<int64_t> & og = d.og;
    const std::vector<int64_t> & ou = d.ou;
    const std::vector<int64_t> & od = d.od;

    // Graph.
    struct ggml_init_params ip {};
    ip.mem_size   = 64 * 1024 * 1024 + arena_host.size();
    ip.mem_buffer = nullptr;
    ip.no_alloc   = false;
    struct ggml_context * ctx = ggml_init(ip);
    CHECK(ctx != nullptr, "ggml_init");

    struct ggml_tensor * tx  = ggml_new_tensor_2d(ctx, c.x_bf16 ? GGML_TYPE_BF16 : GGML_TYPE_F32, c.n_embd, c.T);
    struct ggml_tensor * tid = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.top_k, c.T);
    struct ggml_tensor * trw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.top_k, c.T);
    struct ggml_tensor * ar  = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) arena_host.size());
    struct ggml_tensor * pg  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, c.n_as);
    struct ggml_tensor * pu  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, c.n_as);
    struct ggml_tensor * pd  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, c.n_as);
    struct ggml_tensor * hgu = c.a_gu ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.a_gu, c.a_gu) : nullptr;
    struct ggml_tensor * hdn = c.a_dn ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.a_dn, c.a_dn) : nullptr;

    if (c.x_bf16) {
        for (size_t i = 0; i < x.size(); i++) ((ggml_bf16_t *) tx->data)[i] = GGML_FP32_TO_BF16(x[i]);
    } else {
        std::memcpy(tx->data, x.data(), x.size() * sizeof(float));
    }
    std::memcpy(tid->data, ids.data(), ids.size() * sizeof(int32_t));
    std::memcpy(trw->data, rw.data(), rw.size() * sizeof(float));
    std::memcpy(ar->data, arena_host.data(), arena_host.size());
    std::memcpy(pg->data, og.data(), og.size() * sizeof(int64_t));
    std::memcpy(pu->data, ou.data(), ou.size() * sizeof(int64_t));
    std::memcpy(pd->data, od.data(), od.size() * sizeof(int64_t));
    if (hgu) std::memcpy(hgu->data, Ha_gu.data(), Ha_gu.size() * sizeof(float));
    if (hdn) std::memcpy(hdn->data, Ha_dn.data(), Ha_dn.size() * sizeof(float));

    struct ggml_tensor * y = ggml_ml8_moe_ffn(ctx, tx, tid, trw, ar, pg, pu, pd, hgu, hdn,
                                              c.n_embd, c.n_ff, c.n_as, c.top_k, c.clamp,
                                              c.a_gu, c.b_gu, c.a_dn, c.b_dn);
    ggml_ml8_moe_ffn_set_act_mode(y, c.act_mode);

    auto run = [&](int nth, std::vector<uint16_t> & out) {
        struct ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        ggml_graph_compute_with_ctx(ctx, gf, nth);
        out.resize((size_t) c.T * c.n_embd);
        std::memcpy(out.data(), y->data, out.size() * sizeof(uint16_t));
    };
    std::vector<uint16_t> o1, o4;
    run(1, o1);
    run(4, o4);

    CHECK(o1 == o4, "output differs between 1 and 4 threads");

    std::vector<double> got(o1.size());
    for (size_t i = 0; i < o1.size(); i++) {
        uint16_t b = o1[i];
        float f = ggml_compute_bf16_to_fp32(ggml_bf16_t{ b });
        got[i] = (double) f;
    }

    Result R = reference(c, gate, up, down, x, ids, rw, Ha_gu, Ha_dn, bf16_act);
    const double err_ref   = rel_frob(got, R.out);
    const double err_ideal = rel_frob(got, R.ideal);
    std::printf("  rel Frobenius err vs quantized ref: %.3e (tol 1e-3)\n", err_ref);
    std::printf("  rel Frobenius err vs ideal ref (print only): %.3e\n", err_ideal);
    CHECK(err_ref < 1e-3, "op vs reference error %.3e", err_ref);

    ggml_free(ctx);
    return err_ref < 1e-3;
}

// ---------------------------------------------------------------------------
// (d) GPU: ggml_ml8_moe_ffn_masked (expert_mask). The CPU backend asserts on a mask, so these cases
// run only on a GPU device whose backend supports the op; otherwise they print SKIP and do not fail.
// ---------------------------------------------------------------------------
enum class GpuStatus { OK, UNSUPPORTED, ERROR };

static double bf16_bits_to_f64(uint16_t b) {
    return (double) ggml_compute_bf16_to_fp32(ggml_bf16_t{ b });
}

// One graph run. mask == nullptr: plain ggml_ml8_moe_ffn; otherwise ggml_ml8_moe_ffn_masked with
// *mask (I32 [n_as], nonzero = compute). Output is the bf16 [n_embd, T] result as raw bits.
static GpuStatus gpu_run(ggml_backend_t be, const Cfg & c, const Data & d,
                         const std::vector<int32_t> * mask, std::vector<uint16_t> & out) {
    const int64_t NA = c.n_as;

    ggml_init_params ip{};
    ip.mem_size   = 16u * 1024u * 1024u;   // tensor and graph metadata only
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        return GpuStatus::ERROR;
    }

    ggml_tensor * tx  = ggml_new_tensor_2d(ctx, c.x_bf16 ? GGML_TYPE_BF16 : GGML_TYPE_F32, c.n_embd, c.T);
    ggml_tensor * tid = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.top_k, c.T);
    ggml_tensor * trw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.top_k, c.T);
    ggml_tensor * ar  = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) d.arena_host.size());
    ggml_tensor * pg  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, NA);
    ggml_tensor * pu  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, NA);
    ggml_tensor * pd  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, NA);
    ggml_tensor * mk  = mask ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, NA) : nullptr;
    ggml_tensor * hgu = c.a_gu ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.a_gu, c.a_gu) : nullptr;
    ggml_tensor * hdn = c.a_dn ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.a_dn, c.a_dn) : nullptr;

    ggml_tensor * y = mask
        ? ggml_ml8_moe_ffn_masked(ctx, tx, tid, trw, ar, pg, pu, pd, mk, hgu, hdn,
                                  c.n_embd, c.n_ff, c.n_as, c.top_k, c.clamp,
                                  c.a_gu, c.b_gu, c.a_dn, c.b_dn)
        : ggml_ml8_moe_ffn(ctx, tx, tid, trw, ar, pg, pu, pd, hgu, hdn,
                           c.n_embd, c.n_ff, c.n_as, c.top_k, c.clamp,
                           c.a_gu, c.b_gu, c.a_dn, c.b_dn);
    ggml_ml8_moe_ffn_set_act_mode(y, c.act_mode);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) {
        ggml_free(ctx);
        return GpuStatus::ERROR;
    }
    if (c.x_bf16) {
        std::vector<ggml_bf16_t> xb(d.x.size());
        for (size_t i = 0; i < d.x.size(); i++) xb[i] = GGML_FP32_TO_BF16(d.x[i]);
        ggml_backend_tensor_set(tx, xb.data(), 0, xb.size() * sizeof(ggml_bf16_t));
    } else {
        ggml_backend_tensor_set(tx, d.x.data(), 0, d.x.size() * sizeof(float));
    }
    ggml_backend_tensor_set(tid, d.ids.data(), 0, d.ids.size() * sizeof(int32_t));
    ggml_backend_tensor_set(trw, d.rw.data(), 0, d.rw.size() * sizeof(float));
    ggml_backend_tensor_set(ar,  d.arena_host.data(), 0, d.arena_host.size());
    ggml_backend_tensor_set(pg,  d.og.data(), 0, (size_t) NA * sizeof(int64_t));
    ggml_backend_tensor_set(pu,  d.ou.data(), 0, (size_t) NA * sizeof(int64_t));
    ggml_backend_tensor_set(pd,  d.od.data(), 0, (size_t) NA * sizeof(int64_t));
    if (hgu) ggml_backend_tensor_set(hgu, d.Ha_gu.data(), 0, d.Ha_gu.size() * sizeof(float));
    if (hdn) ggml_backend_tensor_set(hdn, d.Ha_dn.data(), 0, d.Ha_dn.size() * sizeof(float));
    if (mk)  ggml_backend_tensor_set(mk, mask->data(), 0, (size_t) NA * sizeof(int32_t));

    GpuStatus st = GpuStatus::OK;
    if (!ggml_backend_supports_op(be, y)) {
        st = GpuStatus::UNSUPPORTED;
    } else if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) {
        st = GpuStatus::ERROR;
    } else {
        out.resize((size_t) c.T * c.n_embd);
        ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(uint16_t));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return st;
}

// bf16 output is rounded once per token; M + ~M is compared to full after three independent bf16
// roundings (~2-4e-3 rel. Frobenius), so the CPU-vs-reference tolerance of 1e-3 does not apply here.
// 1e-2 still rejects any wrong mask (O(1) error).
static const double kTolSumBf16 = 1e-2;

// Runs the four masked-op checks for one shape. Sets unsupported when the backend lacks the op.
static void run_gpu_suite(ggml_backend_t be, const char * tag, Cfg c) {
    // Forced bf16 activation path for every GPU case: the auto pick depends on the slot count, which
    // the mask changes, so auto would compare different numerics.
    c.act_mode = 2;
    std::printf("# gpu case %s: n_embd=%d n_ff=%d n_as=%d top_k=%d T=%d x=%s gu=(a=%d,b=%d) dn=(a=%d,b=%d) clamp=%.1f act_mode=%d\n",
                tag, c.n_embd, c.n_ff, c.n_as, c.top_k, c.T, c.x_bf16 ? "bf16" : "f32",
                c.a_gu, c.b_gu, c.a_dn, c.b_dn, c.clamp, c.act_mode);

    const Data d = make_data(c);
    const size_t NA   = (size_t) c.n_as;
    const size_t NOUT = (size_t) c.T * c.n_embd;

    // A skip ends only this shape: the first call is the unmasked op, so an unsupported unmasked
    // op means the shape is rejected; an unsupported masked op (with unmasked OK) means the mask is.
    auto run = [&](const std::vector<int32_t> * mask, std::vector<uint16_t> & out) -> bool {
        const GpuStatus st = gpu_run(be, c, d, mask, out);
        if (st == GpuStatus::UNSUPPORTED) {
            std::printf("  [%s] SKIP: %s GGML_OP_ML8_MOE_FFN not supported by the GPU backend for this shape\n",
                        tag, mask ? "masked" : "unmasked");
            return false;
        }
        if (st == GpuStatus::ERROR) {
            CHECK(false, "%s: GPU graph run failed", tag);
            return false;
        }
        return true;
    };

    // Unmasked reference output for this shape.
    std::vector<uint16_t> full;
    if (!run(nullptr, full)) return;

    // 1. All-ones mask: bit-identical to the unmasked op.
    {
        const std::vector<int32_t> ones(NA, 1);
        std::vector<uint16_t> o;
        if (!run(&ones, o)) return;
        size_t diff = 0;
        for (size_t i = 0; i < NOUT; i++) diff += o[i] != full[i];
        std::printf("  [%s] all-ones mask vs unmasked: %zu/%zu words differ\n", tag, diff, NOUT);
        CHECK(diff == 0, "%s: all-ones mask not bit-identical to unmasked (%zu words differ)", tag, diff);
    }

    // 2. All-zeros mask: every token fully masked, so the output is exactly zero.
    {
        const std::vector<int32_t> zeros(NA, 0);
        std::vector<uint16_t> o;
        if (!run(&zeros, o)) return;
        size_t nz = 0;
        for (size_t i = 0; i < NOUT; i++) nz += (o[i] & 0x7FFF) != 0;   // +0 and -0 both count as zero
        std::printf("  [%s] all-zeros mask: %zu/%zu nonzero words\n", tag, nz, NOUT);
        CHECK(nz == 0, "%s: all-zeros mask output not exactly zero (%zu nonzero)", tag, nz);
    }

    // 3. Random mask M and its complement: out(M) + out(~M) must match out(full).
    {
        std::vector<int32_t> M(NA), Mc(NA);
        for (size_t e = 0; e < NA; e++) {
            M[e]  = (g_rng() & 1) ? 1 : 0;
            Mc[e] = 1 - M[e];
        }
        std::vector<uint16_t> oM, oC;
        if (!run(&M, oM) || !run(&Mc, oC)) return;
        std::vector<double> sum(NOUT), fv(NOUT);
        double max_abs = 0.0, max_out = 0.0;
        for (size_t i = 0; i < NOUT; i++) {
            sum[i] = bf16_bits_to_f64(oM[i]) + bf16_bits_to_f64(oC[i]);
            fv[i]  = bf16_bits_to_f64(full[i]);
            max_abs = std::max(max_abs, std::fabs(sum[i] - fv[i]));
            max_out = std::max(max_out, std::fabs(fv[i]));
        }
        const double rel = rel_frob(sum, fv);
        std::printf("  [%s] M + ~M vs full: max abs err %.3e (max |out| %.3e), rel Frobenius %.3e (tol %.0e)\n",
                    tag, max_abs, max_out, rel, kTolSumBf16);
        CHECK(rel < kTolSumBf16, "%s: M + ~M vs full rel Frobenius %.3e", tag, rel);
    }

    // 4. Token t0 with every top-k expert masked: its output row must be exactly zero.
    {
        const int t0 = (int) (g_rng() % (unsigned) c.T);
        std::vector<int32_t> P(NA, 1);
        for (int k = 0; k < c.top_k; k++) {
            P[(size_t) d.ids[(size_t) t0 * c.top_k + k]] = 0;
        }
        std::vector<uint16_t> o;
        if (!run(&P, o)) return;
        size_t row_nz = 0, other_nz = 0;
        for (int t = 0; t < c.T; t++) {
            for (int n = 0; n < c.n_embd; n++) {
                const bool nz = (o[(size_t) t * c.n_embd + n] & 0x7FFF) != 0;
                if (t == t0) row_nz += nz; else other_nz += nz;
            }
        }
        std::printf("  [%s] token %d fully masked: %zu nonzero words in its row; %zu nonzero in other rows\n",
                    tag, t0, row_nz, other_nz);
        CHECK(row_nz == 0, "%s: fully masked token %d row not zero (%zu nonzero)", tag, t0, row_nz);
        CHECK(other_nz > 0, "%s: vacuous check, no other row is nonzero", tag);
    }
}

static void run_gpu_masked_cases() {
    std::printf("# ml8 MoE FFN masked op (GPU only)\n");
    ggml_backend_t gpu = nullptr;
    ggml_backend_dev_t gdev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (gdev) {
        gpu = ggml_backend_dev_init(gdev, nullptr);
    }
    if (!gpu) {
        std::printf("  SKIP: no GPU device\n");
        return;
    }
    std::printf("  device: %s (%s)\n", ggml_backend_dev_name(gdev), ggml_backend_dev_description(gdev));

    // The HIP support check (ml8-moe-op.cu) fixes n_embd 2560, n_ff 640, rot (a=5,b=512 | a=5,b=128),
    // n_as <= 1024, top_k <= 16. Both shapes below satisfy it; the second has few experts and small top_k.
    {
        // Real Flash-Next shape: n_as 512, top_k 10 (host RAM ~4 GB for the weights).
        Cfg c{};
        c.n_embd = 2560; c.n_ff = 640; c.n_as = 512; c.top_k = 10; c.T = 4;
        c.x_bf16 = true; c.a_gu = 5; c.b_gu = 512; c.a_dn = 5; c.b_dn = 128; c.clamp = 7.0f;
        run_gpu_suite(gpu, "flash-next", c);
    }
    {
        Cfg c{};
        c.n_embd = 2560; c.n_ff = 640; c.n_as = 16; c.top_k = 4; c.T = 17;
        c.x_bf16 = true; c.a_gu = 5; c.b_gu = 512; c.a_dn = 5; c.b_dn = 128; c.clamp = 7.0f;
        run_gpu_suite(gpu, "flash-next-n16", c);
    }
    ggml_backend_free(gpu);
}

int main() {
    std::printf("# ml8 moe_v1 packer round-trip\n");
    test_pack_roundtrip(2560, 640);
    test_pack_roundtrip(640, 2560);

    std::printf("# ml8 MoE FFN CPU op vs reference\n");
    // Shape cases. n_embd=256 uses a=1 (one-element h_a), n_ff=128 likewise.
    {
        Cfg c{};
        c.n_embd = 256; c.n_ff = 128; c.n_as = 16; c.top_k = 4; c.T = 1;
        c.x_bf16 = false; c.a_gu = 1; c.b_gu = 256; c.a_dn = 1; c.b_dn = 128; c.clamp = 0.0f;
        c.act_mode = 0;   // auto: S=4 <= 48 -> bf16
        run_case("small-T1", c);
        c.act_mode = 1;   // forced fp8 at decode size
        run_case("small-T1-fp8", c);
        c.act_mode = 0;
        c.T = 3; c.x_bf16 = true; c.clamp = 7.0f; c.a_dn = 0;  // NULL down rotation path; auto bf16
        run_case("small-T3-bf16-clamp-nodnrot", c);
        c.T = 17; c.x_bf16 = false; c.clamp = 0.0f; c.a_dn = 1; c.b_dn = 128;
        run_case("small-T17", c);   // auto: S=68 > 48 -> fp8
        c.act_mode = 2;   // forced bf16 at prefill size
        run_case("small-T17-bf16", c);
    }
    {
        // Real Flash-Next shape: a=5 orthogonal h_a, b power of two.
        Cfg c{};
        c.n_embd = 2560; c.n_ff = 640; c.n_as = 8; c.top_k = 2; c.T = 2;
        c.x_bf16 = true; c.a_gu = 5; c.b_gu = 512; c.a_dn = 5; c.b_dn = 128; c.clamp = 7.0f;
        c.act_mode = 0;   // auto: S=4 <= 12 -> bf16
        run_case("flash-next", c);
        c.act_mode = 1;   // forced fp8
        run_case("flash-next-fp8", c);
    }

    run_gpu_masked_cases();

    if (g_fail) {
        std::printf("FAILED: %d check(s)\n", g_fail);
        return 1;
    }
    std::printf("OK\n");
    return 0;
}
