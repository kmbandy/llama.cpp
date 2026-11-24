// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Brian Vargyas
// Ported from bkvargyas/r9700-stack @23c3665 kernels/r9k_moe_mxfp4a8.hip (moe_launch) and r9700_vllm/kernels/moe.py
// (pick_mt / config selection) (Apache-2.0). Modified: ggml host entry, f32 hi/lo activations, MT=2 avoided by default.
// gemm_nvfp4_radiance_moe.hip -- C2 host entry for radiance's native NVFP4 x FP8-WMMA MoE GEMM (gfx1201).
//
// Glue only: workspace carve-up, MT / config selection, and the launch sequence
//   prep (rdna4_nvfp4_radiance_prep: align tables + quant hi/lo in one launch, nvfp4_radiance_align.hip)
//   -> decode (N3, rdna4_nvfp4_radiance_gemm_decode). Two launches per call.
// Routing numerics follow NVFP4_PORT_PLAN.txt section 3 (r9k tables, BLK = 16*MT), activation numerics
// section 4 (f32 -> e4m3 hi/lo + per-row scale), and the MT / config policy section 5.3.
// No allocations, no host syncs, no reads of device data: everything is enqueued on `stream`, so the
// call is graph-capturable. The only host state is the env knobs, read once.
//
// Upstream: the routing/tile scheme is r9k_moe_route.hip / r9k_moe_mxfp4a8.hip (Apache-2.0, r9700-stack).

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "gemm_nvfp4_radiance.h"
#include "nvfp4_radiance_layout.h"

namespace {

struct Cfg {
    int wv, sk, npw;
};

struct Env {
    int mt_max1;  // n_tok <= mt_max1 -> MT=1, else MT=4 (never MT=2 by default; plan 5.4)
    Cfg gate_up;  // K >= 2048 (Inkling gate_up K=2304)
    Cfg down;     // K <  2048 (Inkling down   K=1152)
};

// Decode launch limits: block = WV*SK*32 <= 1024 threads, LDS = WV*NPW*SK*256*4 <= 64 KB (plan 5.2 K1).
bool cfg_valid(const Cfg& c) {
    if (c.wv < 1 || c.sk < 1) return false;
    if (c.npw != 1 && c.npw != 2 && c.npw != 4) return false;
    if (c.wv * c.sk * 32 > 1024) return false;
    if (c.wv * c.npw * c.sk * 256 * 4 > 65536) return false;
    return true;
}

bool parse_cfg(const char* s, Cfg& out) {
    Cfg c{};
    if (!s || std::sscanf(s, "%d,%d,%d", &c.wv, &c.sk, &c.npw) != 3 || !cfg_valid(c)) return false;
    out = c;
    return true;
}

// Read once (function-local static: thread-safe, no per-call getenv, nothing captured by a graph).
const Env& env() {
    static const Env e = [] {
        Env v{255, Cfg{2, 4, 2}, Cfg{4, 2, 1}};  // gate_up-like, down-like (plan 5.2 Flash-Next defaults)
        if (const char* s = std::getenv("RDNA4_NVFP4_RADIANCE_MT_MAX1")) {
            const int x = std::atoi(s);
            if (x >= 1) v.mt_max1 = x;
        }
        Cfg c{};
        if (parse_cfg(std::getenv("RDNA4_NVFP4_RADIANCE_CFG_GATE_UP"), c)) v.gate_up = c;
        if (parse_cfg(std::getenv("RDNA4_NVFP4_RADIANCE_CFG_DOWN"), c)) v.down = c;
        return v;
    }();
    return e;
}

int pick_mt(int n_tok) { return n_tok <= env().mt_max1 ? 1 : 4; }

constexpr size_t al256(size_t x) { return (x + 255) & ~(size_t)255; }

// Workspace carve-up (bytes, every sub-buffer 256 B aligned, offsets relative to ws):
//   sorted_ids  cap ints                 (align_cap, pad value numel)
//   expert_ids  cap/blk ints
//   ntpp        1 int
//   A_hi        numel*K bytes  e4m3 row-major
//   A_lo        numel*K bytes  e4m3 row-major
//   a_scale     numel floats
// numel = n_tok*n_used is the worst case (bcast uses n_tok rows); it keeps the size a function of the
// signature only, as rdna4_nvfp4_radiance_moe_ws_bytes requires.
struct Layout {
    size_t cap;
    size_t off_sorted, off_eids, off_ntpp, off_ahi, off_alo, off_scale, total;
};

bool make_layout(int n_as, int n_used, int n_tok, int N, int K, int MT, Layout& L) {
    if (n_as <= 0 || n_used <= 0 || n_tok <= 0) return false;
    if (!nvfp4r_shape_ok(N, K) || K % 128 != 0) return false;  // quant_a needs K % 128 == 0
    if (MT != 1 && MT != 2 && MT != 4) return false;
    const int blk = 16 * MT;
    const size_t cap = rdna4_nvfp4_radiance_align_cap(n_tok, n_used, n_as, blk);
    if (cap == 0 || cap % (size_t)blk != 0) return false;
    const size_t numel = (size_t)n_tok * (size_t)n_used;

    L.cap = cap;
    L.off_sorted = 0;
    size_t o = al256(cap * sizeof(int));
    L.off_eids = o;
    o = al256(o + (cap / blk) * sizeof(int));
    L.off_ntpp = o;
    o = al256(o + sizeof(int));
    L.off_ahi = o;
    o = al256(o + numel * (size_t)K);
    L.off_alo = o;
    o = al256(o + numel * (size_t)K);
    L.off_scale = o;
    o = al256(o + numel * sizeof(float));
    L.total = o;
    return true;
}

// Activation row pitch in floats for quant_a's `ld`, so that row(flat) = x + row(flat) * ld (f32 elements).
// Only uniform strides are representable (no gather buffer is reserved in the workspace); anything else
// returns false. Row addressing per the header: bcast -> row t at t*x_nb2; per-slot -> flat t*n_used+s at
// s*x_nb1 + t*x_nb2.
bool act_ld(bool bcast, int n_tok, int n_used, int K, int64_t x_nb1, int64_t x_nb2, int64_t& ld) {
    const int M = bcast ? n_tok : n_tok * n_used;
    if (M == 1) {
        ld = K;
        return true;
    }
    if (bcast) {
        // M = n_tok > 1: token stride.
        if (x_nb2 <= 0 || x_nb2 % 4 != 0) return false;
        ld = x_nb2 / 4;
    } else if (n_tok == 1) {
        // M = n_used > 1, slot stride.
        if (x_nb1 <= 0 || x_nb1 % 4 != 0) return false;
        ld = x_nb1 / 4;
    } else if (n_used == 1) {
        // M = n_tok > 1, flat == token.
        if (x_nb2 <= 0 || x_nb2 % 4 != 0) return false;
        ld = x_nb2 / 4;
    } else {
        // flat = t*n_used + s must sit at a uniform pitch: s*x_nb1 + t*x_nb2 == flat*x_nb1.
        if (x_nb1 <= 0 || x_nb1 % 4 != 0 || x_nb2 != (int64_t)n_used * x_nb1) return false;
        ld = x_nb1 / 4;
    }
    return ld >= K;
}

}  // namespace

extern "C" {

// Defined in nvfp4_radiance_align.hip (fused routing tables + activation quant, one launch).
bool rdna4_nvfp4_radiance_prep(const int* ids, int n_tok, int n_used, int n_as, int blk, int* sorted_ids,
                               int* expert_ids, int* ntpp, const float* x, int64_t ld, int M, int K,
                               uint8_t* A_hi, uint8_t* A_lo, float* a_scale, hipStream_t stream);

size_t rdna4_nvfp4_radiance_moe_ws_bytes(int n_as, int n_used, int n_tok, int N, int K, int MT) {
    Layout L{};
    if (!make_layout(n_as, n_used, n_tok, N, K, MT, L)) return 0;
    return L.total;
}

bool rdna4_gemm_nvfp4_radiance_moe(const float* x, int64_t x_nb1, int64_t x_nb2, bool bcast, const int* ids,
                                   int n_as, int n_used, int n_tok, const void* packed, int64_t estride,
                                   const float* topk_w, float* dst, int N, int K, void* ws, size_t ws_bytes,
                                   hipStream_t stream) {
    if (!x || !ids || !packed || !dst || !ws) return false;
    if (estride < (int64_t)nvfp4r_packed_bytes(N, K)) return false;  // nvfp4r_packed_bytes is 0 if !shape_ok

    const int MT = pick_mt(n_tok);
    const int blk = 16 * MT;
    Layout L{};
    if (!make_layout(n_as, n_used, n_tok, N, K, MT, L)) return false;
    if (ws_bytes < L.total) return false;
    if (reinterpret_cast<uintptr_t>(ws) % 256 != 0) return false;

    const Cfg cfg = (K >= 2048) ? env().gate_up : env().down;
    if (K % (cfg.sk * 16) != 0) return false;  // decode: K % (SK*16) == 0

    int64_t ld = 0;
    if (!act_ld(bcast, n_tok, n_used, K, x_nb1, x_nb2, ld)) return false;

    char* base = static_cast<char*>(ws);
    int* sorted_ids = reinterpret_cast<int*>(base + L.off_sorted);
    int* expert_ids = reinterpret_cast<int*>(base + L.off_eids);
    int* ntpp = reinterpret_cast<int*>(base + L.off_ntpp);
    uint8_t* A_hi = reinterpret_cast<uint8_t*>(base + L.off_ahi);
    uint8_t* A_lo = reinterpret_cast<uint8_t*>(base + L.off_alo);
    float* a_scale = reinterpret_cast<float*>(base + L.off_scale);

    // 1+2. routing tables (device-side, no host read of ids) and activations (f32 -> e4m3 hi/lo + per-row scale)
    // in one launch. Rows = n_tok (bcast) or n_tok*n_used (per-slot).
    const int M = bcast ? n_tok : n_tok * n_used;
    if (!rdna4_nvfp4_radiance_prep(ids, n_tok, n_used, n_as, blk, sorted_ids, expert_ids, ntpp, x, ld, M, K, A_hi,
                                   A_lo, a_scale, stream))
        return false;

    // 3. grouped decode GEMM. row(flat) = flat / n_used for bcast (gate_up), flat for per-slot (down).
    const int a_row_div = bcast ? n_used : 1;
    const int numel = n_tok * n_used;
    const int max_blocks = static_cast<int>(L.cap / (size_t)blk);  // = expert_ids capacity
    return rdna4_nvfp4_radiance_gemm_decode(sorted_ids, expert_ids, ntpp, A_hi, A_lo, a_scale, a_row_div,
                                            static_cast<const uint8_t*>(packed), estride, topk_w, dst, N, K,
                                            cfg.wv, cfg.sk, cfg.npw, MT, numel, max_blocks, stream);
}

}  // extern "C"
