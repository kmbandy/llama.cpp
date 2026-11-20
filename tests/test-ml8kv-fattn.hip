// test-ml8kv-fattn.hip -- standalone HIP correctness test for ml8_4_kv (GGML_TYPE_TURBO4_FP8_BS256)
// flash attention on the vec kernel (head_dim 256, 24 Q heads, 2 KV heads, GQA 12).
//
// NOT RUN BY CI. The binary refuses to start unless PM4_ALLOW_GPU_TEST=1 is set, and a SIGALRM
// guard hard-stops it after kWallClockSec seconds. It also refuses unless PM4_TEST_PCI_BUS (hex)
// names the bus of device 0.
//
// Mask modes (per case):
//   mixed:  F16 mask, -inf at ~70% of positions, never a fully masked row.
//   sparse: 2048 random allowed cells per query, the rest -inf (QSA-style sparse attention).
//   dense:  all zeros, no -inf anywhere.
//
// Timing: after the reference check, the flash-attn node alone is re-run kTimedIters times (the
// encoded cache is reused) and the mean host-side time per call is printed. Informational only.
//
// Pipeline (all on the HIP backend, through the public ggml API):
//   1. K/V caches of type TURBO4_FP8_BS256, [256, n_kv, 2], written by ggml_set_rows from random
//      F32 K/V. The GPU encoder packs them. The LUT device pointer is set in the set_rows result
//      op_params, as llama-kv-cache.cpp cpy_k/cpy_v do.
//   2. ggml_flash_attn_ext with Q (F32, as llama passes it), an F16 mask with -inf at ~70% of the
//      positions (never a fully masked row), scale 1/16. The K/V views carry the LUT device pointer
//      in op_params, as llama-kv-cache.cpp get_k/get_v do. The FA node gets bytes 32/40 from those
//      views, as llm_graph_context::build_attn_mha does.
//   3. Host references in double:
//        decoded: decode the ENCODED cache bytes read back from the GPU with the same LUT. This
//                 isolates the FA read side from the encode quantisation error. Gate: rel Frobenius
//                 <= kRelFroTol.
//        raw:     F32 attention on the original K/V. Report only (n_kv <= 2048).
//
// LUT source: mt_turbo_fp8::init() + get_lut_device_ptr() from the runtime registry. The 16-byte
// table is copied back from device memory. With no calibrated file on disk the registry returns the
// embedded canonical Qwen3.5-4B LUT (the same bytes for every layer and K|V).
//
// Build and run: see the report (CMake target test-ml8kv-fattn, gfx12 only).

#include <hip/hip_runtime.h>

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "../ggml/src/ggml-cuda/mt_turbo_fp8_lut_registry.h"

#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <csignal>
#include <random>
#include <vector>
#include <algorithm>

namespace {

constexpr int    kHeadDim   = 256;   // D
constexpr int    kNHeadQ    = 24;
constexpr int    kNHeadKV   = 2;
constexpr int    kGqa       = kNHeadQ / kNHeadKV;   // 12
constexpr int    kBlkBytes  = 162;                  // 2 (fp16 scale) + 128 (4-bit idx) + 32 (signs)
constexpr int    kMaskPad   = 64;                   // GGML_KQ_MASK_PAD
constexpr float  kScale     = 1.0f / 16.0f;         // 1/sqrt(256)
constexpr double kMaskedFrac = 0.7;
constexpr double kRelFroTol = 5e-3;
constexpr unsigned kWallClockSec = 1800;   // dense 393216 x 24 queries takes minutes on the host reference
constexpr int    kSparseKeep = 2048;       // allowed cells per query in sparse mode
constexpr int    kTimedIters = 20;

enum class MaskMode { mixed, sparse, dense, sel };

struct CaseSpec {
    int n_kv;
    int n_q;
    MaskMode mode;
};

constexpr CaseSpec kCases[] = {
    { 512,    1, MaskMode::mixed }, { 512,    8, MaskMode::mixed }, { 512,   64, MaskMode::mixed },
    { 2048,   1, MaskMode::mixed }, { 2048,   8, MaskMode::mixed }, { 2048,  64, MaskMode::mixed },
    { 512,   40, MaskMode::mixed }, { 2048, 128, MaskMode::mixed },
    { 131072,  1, MaskMode::sparse }, { 131072,  8, MaskMode::sparse }, { 131072, 24, MaskMode::sparse },
    { 131072,  1, MaskMode::dense  }, { 131072,  8, MaskMode::dense  }, { 131072, 24, MaskMode::dense  },
    { 393216,  1, MaskMode::sparse }, { 393216,  8, MaskMode::sparse }, { 393216, 24, MaskMode::sparse },
    { 393216,  1, MaskMode::dense  }, { 393216,  8, MaskMode::dense  }, { 393216, 24, MaskMode::dense  },
    // ggml_flash_attn_ext_sel (R4D gqa 12 per-query rows): 1..2048 live cells per query, shuffled, plus dead slots
    { 4096,    1, MaskMode::sel }, { 4096,   37, MaskMode::sel }, { 131072, 64, MaskMode::sel }, { 131072, 256, MaskMode::sel },
};
constexpr int kSelDead = 3;   // dead slots per row: -1, n_kv, and -7

const char * mode_name(MaskMode m) {
    return m == MaskMode::mixed ? "mixed" : m == MaskMode::sparse ? "sparse" : m == MaskMode::sel ? "sel" : "dense";
}

// The embedded canonical Qwen3.5-4B LUT. Used only to report whether the registry returned the
// fallback table. It is not a pass/fail input.
constexpr uint8_t kEmbeddedCanonicalLut[16] = {
    0x0f, 0x1b, 0x21, 0x25, 0x28, 0x2a, 0x2c, 0x2e, 0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x38 };

#define CHECK_HIP(call)                                                                    \
    do {                                                                                   \
        hipError_t e_ = (call);                                                            \
        if (e_ != hipSuccess) {                                                            \
            std::fprintf(stderr, "%s:%d: HIP error %d (%s) from %s\n", __FILE__, __LINE__, \
                         (int) e_, hipGetErrorString(e_), #call);                          \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

// SIGALRM: the wall-clock guard. Async-signal-safe write, then _exit.
void on_wall_clock(int) {
    const char msg[] = "test-ml8kv-fattn: wall-clock guard fired, aborting\n";
    if (write(2, msg, sizeof msg - 1) < 0) {
    }
    _exit(124);
}

// E4M3 (OCP fn) byte -> value. Same formula as fattn_fp8_e4m3_to_f32 in fattn-common.cuh.
double e4m3_to_double(uint8_t b) {
    const int    e = (b >> 3) & 0xF;
    const int    m = b & 0x7;
    const double v = e == 0 ? (1.0 / 64.0) * (m / 8.0) : std::ldexp(1.0 + m / 8.0, e - 7);
    return (b & 0x80) ? -v : v;
}

// Round-trip through fp16, as the Q cast does before the kernel reads it.
double fp16_round(float x) {
    return (double) ggml_fp16_to_fp32(ggml_fp32_to_fp16(x));
}

// Round-trip through bf16 (round to nearest even), as the R4D selection path reads Q.
double bf16_round(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    float r;
    std::memcpy(&r, &u, sizeof(r));
    return (double) r;
}

// Decode element j (0..255) of one 162-byte block with the given dequant LUT.
// Layout: fp16 scale | qs[128] (element 2p in low nibble of qs[p], 2p+1 in high) | signs[32].
double decode_elem(const uint8_t * blk, int j, const double * lut) {
    uint16_t hraw = 0;
    std::memcpy(&hraw, blk, sizeof(hraw));
    const double d   = (double) ggml_fp16_to_fp32((ggml_fp16_t) hraw);
    const uint8_t qs = blk[2 + j / 2];
    const int     idx = (j & 1) ? (qs >> 4) : (qs & 0xF);
    const int     neg = (blk[130 + j / 8] >> (j % 8)) & 1;
    const double  v   = lut[idx] * d;
    return neg ? -v : v;
}

// Masked attention in double on raw (unencoded) K/V. Layouts (ggml order, fastest index first):
//   Q   [D, n_q, 24]       q[d + D*(qi + n_q*h)]        (already fp16-rounded by the caller)
//   K/V [D, n_kv, 2]       x[d + D*(t + n_kv*kvh)]
//   mask F16 [n_kv, qpad]  m[t + n_kv*qi]
//   out [D, 24, n_q]       o[d + D*(h + 24*qi)]
std::vector<double> attn_ref(const std::vector<double> & Q, const std::vector<double> & K,
                             const std::vector<double> & V, const std::vector<ggml_fp16_t> & mask,
                             int n_kv, int n_q) {
    std::vector<double> out((size_t) kHeadDim * kNHeadQ * n_q, 0.0);
    std::vector<double> s((size_t) n_kv);
    for (int qi = 0; qi < n_q; ++qi) {
        for (int h = 0; h < kNHeadQ; ++h) {
            const int kvh = h / kGqa;
            const double * q = &Q[(size_t) kHeadDim * (qi + (size_t) n_q * h)];
            double smax = -INFINITY;
            for (int t = 0; t < n_kv; ++t) {
                const float mv = ggml_fp16_to_fp32(mask[(size_t) t + (size_t) n_kv * qi]);
                if (std::isinf(mv) && mv < 0) {
                    s[t] = -INFINITY;
                    continue;
                }
                const double * k = &K[(size_t) kHeadDim * (t + (size_t) n_kv * kvh)];
                double dot = 0.0;
                for (int d = 0; d < kHeadDim; ++d) dot += q[d] * k[d];
                s[t] = kScale * dot + (double) mv;
                if (s[t] > smax) smax = s[t];
            }
            double denom = 0.0;
            for (int t = 0; t < n_kv; ++t) {
                if (std::isinf(s[t])) continue;
                s[t] = std::exp(s[t] - smax);
                denom += s[t];
            }
            double * o = &out[(size_t) kHeadDim * (h + (size_t) kNHeadQ * qi)];
            for (int t = 0; t < n_kv; ++t) {
                if (std::isinf(s[t])) continue;
                const double p = s[t] / denom;
                const double * v = &V[(size_t) kHeadDim * (t + (size_t) n_kv * kvh)];
                for (int d = 0; d < kHeadDim; ++d) o[d] += p * v[d];
            }
        }
    }
    return out;
}

// Decoded-cache reference that decodes each K/V row once per (query, KV head) and skips -inf cells.
// Same math as attn_ref. Used for every case, so it scales to n_kv = 393216.
std::vector<double> attn_ref_dec(const std::vector<double> & Q, const std::vector<uint8_t> & kb,
                                 const std::vector<uint8_t> & vb, const double * lut_k, const double * lut_v,
                                 const std::vector<ggml_fp16_t> & mask, int n_kv, int n_q) {
    std::vector<double> out((size_t) kHeadDim * kNHeadQ * n_q, 0.0);
    std::vector<double> row(kHeadDim);
    std::vector<int>    allowed;
    std::vector<double> mv_allowed;
    for (int qi = 0; qi < n_q; ++qi) {
        allowed.clear();
        mv_allowed.clear();
        for (int t = 0; t < n_kv; ++t) {
            const float mv = ggml_fp16_to_fp32(mask[(size_t) t + (size_t) n_kv * qi]);
            if (std::isinf(mv) && mv < 0) continue;
            allowed.push_back(t);
            mv_allowed.push_back((double) mv);
        }
        const size_t A = allowed.size();
        std::vector<double> sc((size_t) kNHeadQ * A, -INFINITY);
        for (int kvh = 0; kvh < kNHeadKV; ++kvh) {
            for (size_t a = 0; a < A; ++a) {
                const size_t b = (size_t) allowed[a] + (size_t) n_kv * kvh;
                for (int d = 0; d < kHeadDim; ++d) row[d] = decode_elem(&kb[b * kBlkBytes], d, lut_k);
                for (int g = 0; g < kGqa; ++g) {
                    const int h = kvh * kGqa + g;
                    const double * q = &Q[(size_t) kHeadDim * (qi + (size_t) n_q * h)];
                    double dot = 0.0;
                    for (int d = 0; d < kHeadDim; ++d) dot += q[d] * row[d];
                    sc[(size_t) h * A + a] = kScale * dot + mv_allowed[a];
                }
            }
        }
        for (int h = 0; h < kNHeadQ; ++h) {
            double * p = &sc[(size_t) h * A];
            double smax = -INFINITY;
            for (size_t a = 0; a < A; ++a) if (p[a] > smax) smax = p[a];
            double denom = 0.0;
            for (size_t a = 0; a < A; ++a) { p[a] = std::exp(p[a] - smax); denom += p[a]; }
            for (size_t a = 0; a < A; ++a) p[a] /= denom;
        }
        for (int kvh = 0; kvh < kNHeadKV; ++kvh) {
            for (size_t a = 0; a < A; ++a) {
                const size_t b = (size_t) allowed[a] + (size_t) n_kv * kvh;
                for (int d = 0; d < kHeadDim; ++d) row[d] = decode_elem(&vb[b * kBlkBytes], d, lut_v);
                for (int g = 0; g < kGqa; ++g) {
                    const int h = kvh * kGqa + g;
                    const double pa = sc[(size_t) h * A + a];
                    double * o = &out[(size_t) kHeadDim * (h + (size_t) kNHeadQ * qi)];
                    for (int d = 0; d < kHeadDim; ++d) o[d] += pa * row[d];
                }
            }
        }
    }
    return out;
}

struct Metrics {
    double max_abs;
    double rel_fro;
    bool   finite;
};

Metrics compare(const std::vector<float> & got, const std::vector<double> & ref) {
    Metrics m{0.0, 0.0, true};
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double g = got[i];
        if (!std::isfinite(g)) m.finite = false;
        const double e = g - ref[i];
        m.max_abs = std::fmax(m.max_abs, std::fabs(e));
        num += e * e;
        den += ref[i] * ref[i];
    }
    m.rel_fro = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    return m;
}

// Fetch the K and V LUTs from the registry: device pointers (for op_params) and host copies (reference).
bool fetch_luts(uint8_t lut_k[16], uint8_t lut_v[16], const uint8_t ** dev_k, const uint8_t ** dev_v) {
    mt_turbo_fp8::model_fingerprint fp {
        .arch       = "test_ml8kv_fattn",
        .n_layer    = 1,
        .n_embd     = 2048,
        .head_dim   = kHeadDim,
        .n_kv_heads = kNHeadKV,
    };
    if (!mt_turbo_fp8::init(fp, /*auto_calibrate_if_missing=*/false)) {
        std::fprintf(stderr, "registry init failed\n");
        return false;
    }
    *dev_k = mt_turbo_fp8::get_lut_device_ptr_on(0, mt_turbo_fp8::KV_K, 0);
    *dev_v = mt_turbo_fp8::get_lut_device_ptr_on(0, mt_turbo_fp8::KV_V, 0);
    if (!*dev_k || !*dev_v) {
        std::fprintf(stderr, "registry returned a null LUT device pointer\n");
        return false;
    }
    CHECK_HIP(hipMemcpy(lut_k, *dev_k, 16, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(lut_v, *dev_v, 16, hipMemcpyDeviceToHost));
    return true;
}

// Run one case. Returns pass/fail.
bool run_case(ggml_backend_t backend, const CaseSpec & cs, const uint8_t * dev_lut_k,
              const uint8_t * dev_lut_v, const double * lut_k_f, const double * lut_v_f) {
    const int n_kv = cs.n_kv;
    const int n_q  = cs.n_q;
    const int qpad = (n_q + kMaskPad - 1) / kMaskPad * kMaskPad;
    const uint32_t seed = 0x6d6c6b00u + (uint32_t) n_kv * 131u + (uint32_t) n_q + 7u * (uint32_t) cs.mode;

    // ---- host inputs ----
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> Kf((size_t) kHeadDim * n_kv * kNHeadKV);
    std::vector<float> Vf((size_t) kHeadDim * n_kv * kNHeadKV);
    std::vector<float> Qf((size_t) kHeadDim * n_q * kNHeadQ);
    for (auto & x : Kf) x = nd(rng);
    for (auto & x : Vf) x = nd(rng);
    for (auto & x : Qf) x = nd(rng);

    std::vector<ggml_fp16_t> mask((size_t) n_kv * qpad, ggml_fp32_to_fp16(0.0f));
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    std::uniform_int_distribution<int> pick(0, n_kv - 1);
    if (cs.mode == MaskMode::mixed) {
        for (int qi = 0; qi < n_q; ++qi) {
            int kept = 0;
            for (int t = 0; t < n_kv; ++t) {
                if (ud(rng) < kMaskedFrac) {
                    mask[(size_t) t + (size_t) n_kv * qi] = ggml_fp32_to_fp16(-INFINITY);
                } else {
                    ++kept;
                }
            }
            if (kept == 0) {
                mask[(size_t) pick(rng) + (size_t) n_kv * qi] = ggml_fp32_to_fp16(0.0f);
            }
        }
    } else if (cs.mode == MaskMode::sparse) {
        for (int qi = 0; qi < n_q; ++qi) {
            for (int t = 0; t < n_kv; ++t) mask[(size_t) t + (size_t) n_kv * qi] = ggml_fp32_to_fp16(-INFINITY);
            int kept = 0;
            while (kept < kSparseKeep) {
                const size_t c = (size_t) pick(rng) + (size_t) n_kv * qi;
                if (ggml_fp16_to_fp32(mask[c]) != 0.0f) continue;   // already allowed, draw again
                mask[c] = ggml_fp32_to_fp16(0.0f);
                ++kept;
            }
        }
    }
    // sel: a random live count per query, the live cells as allowed mask entries, the row shuffled with dead slots
    const int n_sel = kSparseKeep + kSelDead;
    std::vector<int32_t> sel_rows;
    if (cs.mode == MaskMode::sel) {
        std::uniform_int_distribution<int> pick_n(1, kSparseKeep);
        sel_rows.resize((size_t) n_sel * n_q);
        for (int qi = 0; qi < n_q; ++qi) {
            for (int t = 0; t < n_kv; ++t) mask[(size_t) t + (size_t) n_kv * qi] = ggml_fp32_to_fp16(-INFINITY);
            const int keep = qi == 0 ? kSparseKeep : pick_n(rng);
            int32_t * row = &sel_rows[(size_t) n_sel * qi];
            int kept = 0;
            while (kept < keep) {
                const int t = pick(rng);
                const size_t c = (size_t) t + (size_t) n_kv * qi;
                if (ggml_fp16_to_fp32(mask[c]) == 0.0f) continue;   // already picked
                mask[c] = ggml_fp32_to_fp16(0.0f);
                row[kept++] = t;
            }
            for (int j = kept; j < n_sel; ++j) {
                const int r = j % kSelDead;
                row[j] = r == 0 ? -1 : r == 1 ? n_kv : -7;
            }
            std::shuffle(row, row + n_sel, rng);
        }
    }

    std::vector<int64_t> idx((size_t) n_kv);
    for (int t = 0; t < n_kv; ++t) idx[t] = t;

    // ---- ggml graph ----
    ggml_init_params ip {};
    ip.mem_size   = (size_t) 32 * 1024 * 1024;
    ip.mem_buffer = nullptr;
    ip.no_alloc   = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        std::fprintf(stderr, "ggml_init failed\n");
        return false;
    }

    ggml_tensor * k_cache = ggml_new_tensor_3d(ctx, GGML_TYPE_TURBO4_FP8_BS256, kHeadDim, n_kv, kNHeadKV);
    ggml_tensor * v_cache = ggml_new_tensor_3d(ctx, GGML_TYPE_TURBO4_FP8_BS256, kHeadDim, n_kv, kNHeadKV);
    ggml_tensor * k_src   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kHeadDim, n_kv, kNHeadKV);
    ggml_tensor * v_src   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kHeadDim, n_kv, kNHeadKV);
    ggml_tensor * rows    = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_kv);

    // Encoder: LUT device pointer goes in the set_rows result op_params (cpy_k/cpy_v pattern).
    ggml_tensor * k_set = ggml_set_rows(ctx, k_cache, k_src, rows);
    ggml_tensor * v_set = ggml_set_rows(ctx, v_cache, v_src, rows);
    std::memcpy(k_set->op_params, &dev_lut_k, sizeof(dev_lut_k));
    std::memcpy(v_set->op_params, &dev_lut_v, sizeof(dev_lut_v));

    // Q F32, as llama passes it to the flash-attn op. The f16 rounding in the host reference is
    // ~2^-11 relative, far inside the 5e-3 gate.
    ggml_tensor * q_f32 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kHeadDim, n_q, kNHeadQ);
    ggml_tensor * q     = q_f32;
    ggml_tensor * msk   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, qpad);

    // Attention reads: K/V views carry the LUT pointer (get_k/get_v pattern).
    ggml_tensor * k_view = ggml_view_3d(ctx, k_cache, kHeadDim, n_kv, kNHeadKV, k_cache->nb[1], k_cache->nb[2], 0);
    ggml_tensor * v_view = ggml_view_3d(ctx, v_cache, kHeadDim, n_kv, kNHeadKV, v_cache->nb[1], v_cache->nb[2], 0);
    std::memcpy(k_view->op_params, &dev_lut_k, sizeof(dev_lut_k));
    std::memcpy(v_view->op_params, &dev_lut_v, sizeof(dev_lut_v));

    ggml_tensor * sel_t = cs.mode == MaskMode::sel ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_sel, n_q) : nullptr;
    ggml_tensor * fa = cs.mode == MaskMode::sel ? ggml_flash_attn_ext_sel(ctx, q, k_view, v_view, sel_t, kScale)
                                                : ggml_flash_attn_ext(ctx, q, k_view, v_view, msk, kScale, 0.0f, 0.0f);
    // build_attn_mha carries the LUT pointers onto the flash-attn node (op_params bytes 32/40).
    std::memcpy((char *) fa->op_params + 32, &dev_lut_k, sizeof(dev_lut_k));
    std::memcpy((char *) fa->op_params + 40, &dev_lut_v, sizeof(dev_lut_v));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, k_set);  // encode first, then attention
    ggml_build_forward_expand(gf, v_set);
    ggml_build_forward_expand(gf, fa);

    // attention node alone, for timing (reads the cache encoded by gf)
    ggml_cgraph * gf_fa = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf_fa, fa);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        std::fprintf(stderr, "ggml_backend_alloc_ctx_tensors failed (n_kv=%d n_q=%d)\n", n_kv, n_q);
        ggml_free(ctx);
        return false;
    }

    ggml_backend_tensor_set(k_src,   Kf.data(),   0, ggml_nbytes(k_src));
    ggml_backend_tensor_set(v_src,   Vf.data(),   0, ggml_nbytes(v_src));
    ggml_backend_tensor_set(q_f32,   Qf.data(),   0, ggml_nbytes(q_f32));
    ggml_backend_tensor_set(rows,    idx.data(),  0, ggml_nbytes(rows));
    ggml_backend_tensor_set(msk,     mask.data(), 0, ggml_nbytes(msk));
    if (sel_t) {
        ggml_backend_tensor_set(sel_t, sel_rows.data(), 0, ggml_nbytes(sel_t));
    }

    const ggml_status st = ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);
    if (st != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "graph compute failed (n_kv=%d n_q=%d) status=%d\n", n_kv, n_q, (int) st);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }

    // ---- read back encoded cache and GPU output ----
    const size_t cache_bytes = (size_t) kBlkBytes * n_kv * kNHeadKV;
    if (ggml_nbytes(k_cache) != cache_bytes || ggml_nbytes(v_cache) != cache_bytes) {
        std::fprintf(stderr, "unexpected cache size: %zu vs %zu\n", ggml_nbytes(k_cache), cache_bytes);
        std::exit(1);
    }
    std::vector<uint8_t> kb(cache_bytes), vb(cache_bytes);
    ggml_backend_tensor_get(k_cache, kb.data(), 0, cache_bytes);
    ggml_backend_tensor_get(v_cache, vb.data(), 0, cache_bytes);
    std::vector<float> got((size_t) kHeadDim * kNHeadQ * n_q);
    ggml_backend_tensor_get(fa, got.data(), 0, got.size() * sizeof(float));

    // ---- host reference (decoded cache) ----
    // Q: fp16-rounded, as the kernel reads it.
    std::vector<double> Qd((size_t) kHeadDim * n_q * kNHeadQ);
    for (size_t i = 0; i < Qd.size(); ++i) Qd[i] = cs.mode == MaskMode::sel ? bf16_round(Qf[i]) : fp16_round(Qf[i]);

    const std::vector<double> ref_dec = attn_ref_dec(Qd, kb, vb, lut_k_f, lut_v_f, mask, n_kv, n_q);
    const Metrics md = compare(got, ref_dec);
    const bool pass  = md.finite && md.rel_fro <= kRelFroTol;

    // Raw F32 K/V report: only for the small cases (dense double copies of the full cache).
    Metrics mr{0.0, 0.0, true};
    const bool have_raw = n_kv <= 2048;
    if (have_raw) {
        const std::vector<double> Kraw(Kf.begin(), Kf.end());
        const std::vector<double> Vraw(Vf.begin(), Vf.end());
        mr = compare(got, attn_ref(Qd, Kraw, Vraw, mask, n_kv, n_q));
    }

    std::printf("case n_kv=%6d n_q=%3d mask=%-6s | vs decoded-cache: max_abs=%.3e rel_fro=%.3e (tol %.1e) | ",
                n_kv, n_q, mode_name(cs.mode), md.max_abs, md.rel_fro, kRelFroTol);
    if (have_raw) {
        std::printf("vs raw F32 (report): max_abs=%.3e rel_fro=%.3e | ", mr.max_abs, mr.rel_fro);
    } else {
        std::printf("vs raw F32: n/a | ");
    }
    std::printf("%s\n", pass ? "PASS" : "FAIL");
    std::fflush(stdout);

    // ---- timing: attention node only, encoded cache reused ----
    for (int w = 0; w < 3; ++w) ggml_backend_graph_compute(backend, gf_fa);
    ggml_backend_synchronize(backend);
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kTimedIters; ++it) ggml_backend_graph_compute(backend, gf_fa);
    ggml_backend_synchronize(backend);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms_per_call = std::chrono::duration<double, std::milli>(t1 - t0).count() / kTimedIters;
    std::printf("  timing n_kv=%6d n_q=%3d mask=%-6s: fa_ms_per_call=%.4f\n",
                n_kv, n_q, mode_name(cs.mode), ms_per_call);
    std::fflush(stdout);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return pass;
}

}  // namespace

int main() {
    const char * gate = std::getenv("PM4_ALLOW_GPU_TEST");
    if (!gate || std::strcmp(gate, "1") != 0) {
        std::fprintf(stderr,
                     "test-ml8kv-fattn: refusing to run. Set PM4_ALLOW_GPU_TEST=1 to run this GPU test.\n");
        return 2;
    }
    // The set_rows path aborts when Hadamard mode is on (MAD-227), so refuse it up front.
    const char * had = std::getenv("MT_TURBO_FP8_HADAMARD");
    if (had && *had && had[0] != '0') {
        std::fprintf(stderr, "test-ml8kv-fattn: refusing: MT_TURBO_FP8_HADAMARD is set (set_rows aborts in Hadamard mode)\n");
        return 2;
    }

    std::signal(SIGALRM, on_wall_clock);
    alarm(kWallClockSec);

    int ndev = 0;
    CHECK_HIP(hipGetDeviceCount(&ndev));
    if (ndev < 1) {
        std::fprintf(stderr, "test-ml8kv-fattn: no HIP device\n");
        return 1;
    }
    CHECK_HIP(hipSetDevice(0));
    {
        // Refuse any card but the one named by PM4_TEST_PCI_BUS (hex bus number).
        hipDeviceProp_t prop{};
        CHECK_HIP(hipGetDeviceProperties(&prop, 0));
        const char * want = std::getenv("PM4_TEST_PCI_BUS");
        std::fprintf(stderr, "test-ml8kv-fattn: device 0 = %s, %s, pci bus 0x%02x\n", prop.name,
                     prop.gcnArchName, prop.pciBusID);
        if (!want || (int) std::strtol(want, nullptr, 16) != prop.pciBusID) {
            std::fprintf(stderr, "test-ml8kv-fattn: refusing: PM4_TEST_PCI_BUS=%s does not match\n",
                         want ? want : "(unset)");
            return 2;
        }
    }

    // LUTs from the registry (device pointers go into op_params, host copies feed the reference).
    uint8_t lut_k[16] = {}, lut_v[16] = {};
    const uint8_t * dev_k = nullptr;
    const uint8_t * dev_v = nullptr;
    if (!fetch_luts(lut_k, lut_v, &dev_k, &dev_v)) {
        return 1;
    }
    std::printf("K LUT:");
    for (int i = 0; i < 16; ++i) std::printf(" %02x", lut_k[i]);
    std::printf("\nV LUT:");
    for (int i = 0; i < 16; ++i) std::printf(" %02x", lut_v[i]);
    std::printf("\nLUT source: %s\n",
                std::memcmp(lut_k, kEmbeddedCanonicalLut, 16) == 0 &&
                        std::memcmp(lut_v, kEmbeddedCanonicalLut, 16) == 0
                    ? "embedded canonical fallback (no calibrated file for this fingerprint)"
                    : "registry table (differs from embedded canonical fallback)");

    double lut_k_f[16], lut_v_f[16];
    for (int i = 0; i < 16; ++i) {
        lut_k_f[i] = e4m3_to_double(lut_k[i]);
        lut_v_f[i] = e4m3_to_double(lut_v[i]);
    }

    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        std::fprintf(stderr, "ggml_backend_cuda_init(0) failed\n");
        return 1;
    }

    bool all_pass = true;
    const char * only_sel = std::getenv("PM4_ONLY_SEL");
    for (const CaseSpec & cs : kCases) {
        if (only_sel && only_sel[0] == '1' && cs.mode != MaskMode::sel) continue;
        all_pass &= run_case(backend, cs, dev_k, dev_v, lut_k_f, lut_v_f);
    }

    ggml_backend_free(backend);
    mt_turbo_fp8::shutdown();

    std::printf("test-ml8kv-fattn: %s\n", all_pass ? "ALL PASS" : "FAILURES");
    return all_pass ? 0 : 1;
}
