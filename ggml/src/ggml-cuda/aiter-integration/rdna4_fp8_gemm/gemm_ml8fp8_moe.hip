// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Brian Vargyas
// Ported from bkvargyas/r9700-stack @23c3665 kernels/r9k_moe_mxfp4a8.hip (via gemm_nvfp4_radiance.hip) (Apache-2.0).
// Modified: ML8_FP8 weights (e4m3 B fragments in ml8fp8_moe_layout.h order, loaded directly with no e2m1 unpack),
// fp32 per-(32-K group, column) scale S[g*N+n] instead of e4m3 per-16 scale, two WMMA k-steps (hi and lo each)
// accumulated into the temp per group, no per-row G multiplier in the epilogue, K % (SK*32) guard, env knobs
// RDNA4_ML8FP8_MOE_*. Contract M2 in gemm_ml8fp8_moe.h.
//
// Decode-style grouped GEMM for the ML8_FP8 MoE path (F2 of ML8FP8_MOE_PLAN.txt). Routing tables come from
// rdna4_nvfp4_radiance_align (one block = 16*MT sorted rows); activations are e4m3 hi/lo with one fp32 scale
// per row (rdna4_nvfp4_radiance_prep, unchanged). Weights come from the fragment-order blob (contract M1).

#include "gemm_ml8fp8_moe.h"
#include "ml8fp8_moe_layout.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define WAVE32 32

typedef int   v2i __attribute__((ext_vector_type(2)));
typedef float v8f __attribute__((ext_vector_type(8)));

#if defined(__gfx1201__) || !defined(__HIP_DEVICE_COMPILE__)

// Plain loads and nontemporal loads. The NT form is used only at MT == 1 (decode): each weight and scale word
// is read by one workgroup there (same policy as gemm_nvfp4_radiance.hip:43-58).
template <typename T>
__device__ __forceinline__ T ld_u32off(const T* __restrict__ base, unsigned off) {
  return *(const T*)((const unsigned char*)base + (size_t)off);
}
#ifndef R9K_NT
#define R9K_NT 1
#endif
template <bool NTL, typename T>
__device__ __forceinline__ T ld_nt_u32off(const T* __restrict__ base, unsigned off) {
  if constexpr (NTL && R9K_NT)
    return __builtin_nontemporal_load((const T*)((const unsigned char*)base + (size_t)off));
  else
    return *(const T*)((const unsigned char*)base + (size_t)off);
}

// MT = M tiles per routing block (BLK = 16*MT rows), NPW = 16-wide N tiles per wave.
// One ML8 scale group = 32 K = two 16-wide WMMA K steps (2g, 2g+1); the scale is one fp32 per (group, column),
// so each lane (column n = lane&15) holds one scalar scale per group.
template <int MT, int NPW>
__global__ void __launch_bounds__(1024) ml8fp8r_decode_kernel(
    const uint8_t* __restrict__ A_hi, const uint8_t* __restrict__ A_lo, const float* __restrict__ As,
    const unsigned char* __restrict__ packed, int64_t estride, const float* __restrict__ topk_w,
    float* __restrict__ C, const int* __restrict__ sorted_ids, const int* __restrict__ expert_ids,
    const int* __restrict__ ntpp, int a_row_div, int K, int N, int numel, int WV, int SK, bool s16) {
  // One workgroup row = one routing block of BLK sorted rows. Early exits are block-uniform.
  constexpr int BLK = 16 * MT;
  constexpr int KG = 32;                            // ML8 scale group = 32 K (two 16-wide k-steps)
  const int by = blockIdx.y;
  if (by * BLK >= ntpp[0]) return;
  const int e = expert_ids[by];
  if (e < 0) return;

  // Blob addressing (contract M1): W bytes at +0 (WMMA B-fragment order), fp32 scales at off_s = N*K.
  const unsigned char* const blob = packed + (size_t)e * (size_t)estride;
  const v2i* __restrict__ Wp = (const v2i*)blob;
  const unsigned char* __restrict__ Ws = blob + ml8fp8m_off_s(N, K);   // fp32 or fp16 scales (s16), see below

  extern __shared__ float red[];
  const int tid = threadIdx.x, wave = tid / WAVE32, lane = tid % WAVE32;
  const int col_local = wave / SK, ksplit = wave % SK;
  const int nt0 = (blockIdx.x * WV + col_local) * NPW;
  const int Ks = K / SK, kbase = ksplit * Ks;
  const int nlane = lane & 15, mhalf = (lane >> 4) * 8;
  const int ksteps = K / 16;

  // This lane's A row in each M tile: the sorted flat index, clamped to the block's first row for padding.
  const int first = sorted_ids[by * BLK];
  if (first < 0 || first >= numel) return;          // fully padded block: nothing valid to read or write
  unsigned aoff[MT];                                // byte offset of the lane's A row (+ K half) in A_hi / A_lo
#pragma unroll
  for (int i = 0; i < MT; i++) {
    int flat = sorted_ids[by * BLK + i * 16 + nlane];
    if (flat >= numel) flat = first;
    aoff[i] = (unsigned)(flat / a_row_div) * (unsigned)K + mhalf;
  }

  v8f acc[NPW][MT];
#pragma unroll
  for (int j = 0; j < NPW; j++)
#pragma unroll
    for (int i = 0; i < MT; i++) acc[j][i] = (v8f)(0.f);

  const int ntmax = N / 16 - 1;
  unsigned woff[NPW], soff[NPW];                    // byte offsets: weight fragment stream, scale column
#pragma unroll
  for (int j = 0; j < NPW; j++) {
    const int t = nt0 + j;
    const int wt = t < ntmax ? t : ntmax;
    // 16x16 e4m3 tile = 32 lanes x 8 B = 256 B; lane's 8 B for k-step s at ((wt*ksteps + s)*32 + lane)*8.
    woff[j] = ((unsigned)wt * (unsigned)ksteps * WAVE32 + lane) * 8u;
    soff[j] = (unsigned)(wt * 16 + nlane) * (s16 ? 2u : 4u);   // scale column n, byte offset within group 0
  }

  // Per-group step (macro, not lambda: same reason as gemm_nvfp4_radiance.hip:119-122). Both 16-wide k-steps of
  // the 32-K group and both activation halves (hi, lo) feed WMMAs into the same temp t (4 WMMAs per MT tile),
  // then the temp is scaled by S[g*N+n] (one fp32 per lane) into acc with 8 FMAs per lane.
#define ML8_GROUP(KGV, AF, AFL, WVV)                                                                                  \
  {                                                                                                                   \
    const unsigned gso_ = (unsigned)((KGV) / KG) * (unsigned)N * (s16 ? 2u : 4u);   /* byte offset of group g in S */ \
    _Pragma("unroll")                                                                                               \
    for (int j = 0; j < NPW; j++) {                                                                                 \
      /* widen to fp32 at load: fp16 bits -> ml8fp8m_h2f (exact), fp32 -> as stored */                              \
      const float sc = s16 ? ml8fp8m_h2f(*(const uint16_t*)(Ws + gso_ + soff[j]))                                   \
                           : ld_nt_u32off<(MT == 1)>((const float*)Ws, gso_ + soff[j]);                             \
      v8f t[MT];                                                                                                    \
      _Pragma("unroll")                                                                                             \
      for (int i = 0; i < MT; i++) t[i] = (v8f)(0.f);                                                               \
      _Pragma("unroll")                                                                                             \
      for (int sidx = 0; sidx < 2; sidx++) {                                                                        \
        _Pragma("unroll")                                                                                           \
        for (int i = 0; i < MT; i++) {                                                                              \
          t[i] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(AF[sidx][i], WVV[j][sidx], t[i]);            \
          t[i] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(AFL[sidx][i], WVV[j][sidx], t[i]);           \
        }                                                                                                           \
      }                                                                                                             \
      _Pragma("unroll")                                                                                             \
      for (int i = 0; i < MT; i++)                                                                                  \
        _Pragma("unroll")                                                                                           \
        for (int q = 0; q < 8; q++) acc[j][i][q] = fmaf(t[i][q], sc, acc[j][i][q]);   /* -ffp-contract=off */     \
    }                                                                                                               \
  }

  // Direct path (no LDS staging): A fragments straight from global. 4 groups' weight loads in flight per wave at
  // MT == 1 (same as the NVFP4 kernel).
  constexpr int KU = MT == 1 ? 4 : 1;
#pragma unroll KU
  for (int k = 0; k < Ks; k += KG) {
    const int kg = kbase + k;
    v2i wv[NPW][2];
    v2i af[2][MT], afl[2][MT];
#pragma unroll
    for (int sidx = 0; sidx < 2; sidx++) {
#pragma unroll
      for (int j = 0; j < NPW; j++)
        wv[j][sidx] = ld_nt_u32off<(MT == 1)>(Wp, woff[j] + (unsigned)(kg / 16 + sidx) * (WAVE32 * 8));
#pragma unroll
      for (int i = 0; i < MT; i++) {
        af[sidx][i] = ld_u32off((const v2i*)A_hi, aoff[i] + (unsigned)(kg + sidx * 16));
        afl[sidx][i] = ld_u32off((const v2i*)A_lo, aoff[i] + (unsigned)(kg + sidx * 16));
      }
    }
    ML8_GROUP(kg, af, afl, wv)
  }
#undef ML8_GROUP

  // Reduce the SK partial sums in LDS, one M tile at a time (same as gemm_nvfp4_radiance.hip:172-198).
  const int ncols = WV * NPW;
#pragma unroll
  for (int i = 0; i < MT; i++) {
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NPW; j++) {
      const int slot = ((col_local * NPW + j) * SK + ksplit) * 256;
#pragma unroll
      for (int q = 0; q < 8; q++) red[slot + lane * 8 + q] = acc[j][i][q];
    }
    __syncthreads();
    for (int t = tid; t < ncols * 256; t += blockDim.x) {
      const int col = t >> 8, off = t & 255;
      const int n = (blockIdx.x * ncols + col) * 16 + ((off >> 3) & 15);
      const int mrow = i * 16 + ((off >> 7) << 3) + (off & 7);   // row within the BLK-row block
      if (n >= N) continue;
      const int fr = sorted_ids[by * BLK + mrow];
      if (fr >= numel) continue;                                  // padding row
      float v = 0.f;
      for (int s = 0; s < SK; s++) v += red[(col * SK + s) * 256 + off];
      // Row scale = per-row activation scale (no G multiplier for ML8_FP8); router weight before the store.
      float sc = As[fr / a_row_div];
      if (topk_w) sc *= topk_w[fr];
      C[(size_t)fr * N + n] = v * sc;                             // f32
    }
  }
}

// Grid: x = N tiles / (WV*NPW), y = max_blocks (host-known capacity; *ntpp is device-side).
bool rdna4_ml8fp8_moe_gemm_decode(const int* sorted_ids, const int* expert_ids, const int* ntpp,
                                  const uint8_t* A_hi, const uint8_t* A_lo, const float* a_scale,
                                  int a_row_div, const uint8_t* packed, int64_t estride,
                                  const float* topk_w, float* dst, int N, int K, int WV, int SK, int NPW,
                                  int MT, int numel, int max_blocks, hipStream_t stream) {
  // Launch policy as gemm_nvfp4_radiance.hip:202-214: shape rules, block <= 1024 threads, LDS <= 64 KB.
  // The 32-wide scale group needs each split-K slice to hold whole groups: K % (SK*32) == 0 (stricter than the
  // K % (SK*16) of the NVFP4 path; the header comment still says SK*16, see report).
  if (N % 16 || a_row_div < 1 || numel < 1 || WV < 1 || SK < 1 || max_blocks < 1) return false;
  if (K % (SK * 32)) return false;
  if (WV * SK * WAVE32 > 1024) return false;
  const int ncols = WV * NPW;
  const size_t smem = (size_t)ncols * SK * 256 * sizeof(float);
  if (smem > 64 * 1024) return false;
  const dim3 grid((N / 16 + ncols - 1) / ncols, max_blocks), block(WV * SK * WAVE32);
  const bool s16 = ml8fp8m_s16_env();   // fixed per process: the blob's scale width (ml8fp8_moe_layout.h)

#define ML8FP8R_LAUNCH(MTv, NPv)                                                                                   \
  hipLaunchKernelGGL((ml8fp8r_decode_kernel<MTv, NPv>), grid, block, smem, stream,                                 \
      A_hi, A_lo, a_scale, packed, estride, topk_w, dst, sorted_ids, expert_ids, ntpp, a_row_div, K, N, numel,    \
      WV, SK, s16)
#define ML8FP8R_NPW(MTv)                                                                                           \
  switch (NPW) {                                                                                                   \
    case 1: ML8FP8R_LAUNCH(MTv, 1); break;                                                                         \
    case 2: ML8FP8R_LAUNCH(MTv, 2); break;                                                                         \
    case 4: ML8FP8R_LAUNCH(MTv, 4); break;                                                                         \
    default: return false;                                                                                         \
  }
  switch (MT) {
    case 1: ML8FP8R_NPW(1); break;
    case 2: ML8FP8R_NPW(2); break;
    case 4: ML8FP8R_NPW(4); break;
    default: return false;
  }
#undef ML8FP8R_NPW
#undef ML8FP8R_LAUNCH
  return hipGetLastError() == hipSuccess;
}

#else
// Other-arch device pass: the launcher is never reached off gfx1201 (the dispatcher gates on the device arch).
bool rdna4_ml8fp8_moe_gemm_decode(const int*, const int*, const int*, const uint8_t*, const uint8_t*,
                                  const float*, int, const uint8_t*, int64_t, const float*, float*, int, int,
                                  int, int, int, int, int, int, hipStream_t) {
  return false;
}
#endif   // __gfx1201__ || host pass

// ---- M2 host entry (gemm_nvfp4_radiance_moe.hip clone) ----

namespace {

struct Cfg {
    int wv, sk, npw;
};

struct Env {
    int mt_max1;  // n_tok <= mt_max1 -> MT=1, else MT=4 (never MT=2 by default)
    Cfg gate_up;  // K >= 2048 (Inkling gate_up K=2304)
    Cfg down;     // K <  2048 (Inkling down   K=1152)
};

// Decode launch limits: block = WV*SK*32 <= 1024 threads, LDS = WV*NPW*SK*256*4 <= 64 KB.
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
        Env v{255, Cfg{2, 4, 2}, Cfg{4, 2, 1}};  // gate_up-like, down-like (same defaults as the NVFP4 path)
        if (const char* s = std::getenv("RDNA4_ML8FP8_MOE_MT_MAX1")) {
            const int x = std::atoi(s);
            if (x >= 1) v.mt_max1 = x;
        }
        Cfg c{};
        if (parse_cfg(std::getenv("RDNA4_ML8FP8_MOE_CFG_GATE_UP"), c)) v.gate_up = c;
        if (parse_cfg(std::getenv("RDNA4_ML8FP8_MOE_CFG_DOWN"), c)) v.down = c;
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
// signature only, as rdna4_ml8fp8_moe_ws_bytes requires.
struct Layout {
    size_t cap;
    size_t off_sorted, off_eids, off_ntpp, off_ahi, off_alo, off_scale, total;
};

bool make_layout(int n_as, int n_used, int n_tok, int N, int K, int MT, Layout& L) {
    if (n_as <= 0 || n_used <= 0 || n_tok <= 0) return false;
    if (!ml8fp8m_shape_ok(N, K) || K % 128 != 0) return false;  // quant_a needs K % 128 == 0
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

// Activation row pitch in floats for quant_a's `ld` (same mapping as gemm_nvfp4_radiance_moe.hip).
bool act_ld(bool bcast, int n_tok, int n_used, int K, int64_t x_nb1, int64_t x_nb2, int64_t& ld) {
    const int M = bcast ? n_tok : n_tok * n_used;
    if (M == 1) {
        ld = K;
        return true;
    }
    if (bcast) {
        if (x_nb2 <= 0 || x_nb2 % 4 != 0) return false;
        ld = x_nb2 / 4;
    } else if (n_tok == 1) {
        if (x_nb1 <= 0 || x_nb1 % 4 != 0) return false;
        ld = x_nb1 / 4;
    } else if (n_used == 1) {
        if (x_nb2 <= 0 || x_nb2 % 4 != 0) return false;
        ld = x_nb2 / 4;
    } else {
        if (x_nb1 <= 0 || x_nb1 % 4 != 0 || x_nb2 != (int64_t)n_used * x_nb1) return false;
        ld = x_nb1 / 4;
    }
    return ld >= K;
}

}  // namespace

extern "C" {

// Defined in nvfp4_radiance_align.hip (fused routing tables + activation quant, one launch). Reused unchanged.
bool rdna4_nvfp4_radiance_prep(const int* ids, int n_tok, int n_used, int n_as, int blk, int* sorted_ids,
                               int* expert_ids, int* ntpp, const float* x, int64_t ld, int M, int K,
                               uint8_t* A_hi, uint8_t* A_lo, float* a_scale, hipStream_t stream);

size_t rdna4_ml8fp8_moe_ws_bytes(int n_as, int n_used, int n_tok, int N, int K, int MT) {
    Layout L{};
    if (!make_layout(n_as, n_used, n_tok, N, K, MT, L)) return 0;
    return L.total;
}

bool rdna4_gemm_ml8fp8_moe(const float* x, int64_t x_nb1, int64_t x_nb2, bool bcast, const int* ids,
                           int n_as, int n_used, int n_tok, const void* packed, int64_t estride,
                           const float* topk_w, float* dst, int N, int K, void* ws, size_t ws_bytes,
                           hipStream_t stream) {
    if (!x || !ids || !packed || !dst || !ws) return false;
    if (estride < (int64_t)ml8fp8m_packed_bytes(N, K, ml8fp8m_s16_env())) return false;  // 0 if !shape_ok

    const int MT = pick_mt(n_tok);
    const int blk = 16 * MT;
    Layout L{};
    if (!make_layout(n_as, n_used, n_tok, N, K, MT, L)) return false;
    if (ws_bytes < L.total) return false;
    if (reinterpret_cast<uintptr_t>(ws) % 256 != 0) return false;

    const Cfg cfg = (K >= 2048) ? env().gate_up : env().down;
    if (K % (cfg.sk * 32) != 0) return false;  // decode: K % (SK*32) == 0 (32-wide scale groups)

    int64_t ld = 0;
    if (!act_ld(bcast, n_tok, n_used, K, x_nb1, x_nb2, ld)) return false;

    char* base = static_cast<char*>(ws);
    int* sorted_ids = reinterpret_cast<int*>(base + L.off_sorted);
    int* expert_ids = reinterpret_cast<int*>(base + L.off_eids);
    int* ntpp = reinterpret_cast<int*>(base + L.off_ntpp);
    uint8_t* A_hi = reinterpret_cast<uint8_t*>(base + L.off_ahi);
    uint8_t* A_lo = reinterpret_cast<uint8_t*>(base + L.off_alo);
    float* a_scale = reinterpret_cast<float*>(base + L.off_scale);

    // 1+2. routing tables and activations (f32 -> e4m3 hi/lo + per-row scale) in one launch.
    const int M = bcast ? n_tok : n_tok * n_used;
    if (!rdna4_nvfp4_radiance_prep(ids, n_tok, n_used, n_as, blk, sorted_ids, expert_ids, ntpp, x, ld, M, K, A_hi,
                                   A_lo, a_scale, stream))
        return false;

    // 3. grouped decode GEMM. row(flat) = flat / n_used for bcast (gate_up), flat for per-slot (down).
    const int a_row_div = bcast ? n_used : 1;
    const int numel = n_tok * n_used;
    const int max_blocks = static_cast<int>(L.cap / (size_t)blk);  // = expert_ids capacity
    return rdna4_ml8fp8_moe_gemm_decode(sorted_ids, expert_ids, ntpp, A_hi, A_lo, a_scale, a_row_div,
                                        static_cast<const uint8_t*>(packed),
                                        estride, topk_w, dst, N, K, cfg.wv, cfg.sk, cfg.npw, MT, numel, max_blocks,
                                        stream);
}

}  // extern "C"
