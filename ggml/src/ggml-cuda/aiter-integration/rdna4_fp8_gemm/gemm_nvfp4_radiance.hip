// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Brian Vargyas

// Ported from bkvargyas/r9700-stack @23c3665 kernels/r9k_moe_mxfp4a8.hip (Apache-2.0).
// Modified: NVFP4 decode path only (NV=true, FOLD=false, LDSA=false, FUSE=0 stripped); MT in {1,2,4} x NPW in
// {1,2,4}; blob addressing per nvfp4_radiance_layout.h (contract C1); HILO (A_hi + A_lo, two WMMAs per group);
// f32 output C[flat*N+n] = v*scale; numel and max_blocks passed in; rdna4_nvfp4_radiance_gemm_decode is the entry.
// Decode-style grouped GEMM (K1 of NVFP4_PORT_PLAN.txt). Contract C2 in gemm_nvfp4_radiance.h.
//
// Routing tables come from rdna4_nvfp4_radiance_align (one block = 16*MT sorted rows). Weights are read from the
// fragment-order blob (nvfp4_radiance_layout.h). Activations are e4m3 hi/lo with one fp32 scale per row.

#include "gemm_nvfp4_radiance.h"
#include "nvfp4_radiance_layout.h"

#include <hip/hip_runtime.h>
#include <cstdint>

#define WAVE32 32

typedef int   v2i __attribute__((ext_vector_type(2)));
typedef float v8f __attribute__((ext_vector_type(8)));

#if defined(__gfx1201__) || !defined(__HIP_DEVICE_COMPILE__)

// kMag row 0 only (K:59-60): e2m1 codes 0..7 -> e4m3 bytes 00 30 38 3c 40 44 48 4c. NV never folds (K:199).
__device__ __constant__ unsigned int kMag0[2] = {0x3c383000u, 0x4c484440u};

// e2m1 -> e4m3 for 8 codes in one u32 (K:70-80). Nibble j of wv = element j of the 8-element half.
// Output selectors 0x05010400 / 0x07030602 restore sequential element order.
__device__ __forceinline__ v2i mxfp4_unpack8(unsigned int wv) {
  const unsigned int t0 = kMag0[0], t1 = kMag0[1];
  const unsigned int ev = wv & 0x0F0F0F0Fu;
  const unsigned int od = (wv >> 4) & 0x0F0F0F0Fu;
  const unsigned int be = __builtin_amdgcn_perm(t1, t0, ev & 0x07070707u) | ((ev & 0x08080808u) << 4);
  const unsigned int bo = __builtin_amdgcn_perm(t1, t0, od & 0x07070707u) | ((od & 0x08080808u) << 4);
  v2i out;
  out[0] = (int)__builtin_amdgcn_perm(bo, be, 0x05010400u);
  out[1] = (int)__builtin_amdgcn_perm(bo, be, 0x07030602u);
  return out;
}

// Plain loads and nontemporal loads. The NT form is used only at MT == 1 (decode): each weight and scale byte
// is read by one workgroup there. R9K_NT=0 disables it (K:101-117).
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
// NV path only (K:187 template, NV=true). One NVFP4 scale group = 16 K = one WMMA K step (SPG == 1).
// Each lane holds 8 rows of one output column, so the per-(n, group) scale is one scalar per lane.
template <int MT, int NPW>
__global__ void __launch_bounds__(1024) nvfp4r_decode_kernel(
    const uint8_t* __restrict__ A_hi, const uint8_t* __restrict__ A_lo, const float* __restrict__ As,
    const unsigned char* __restrict__ packed, int64_t estride, const float* __restrict__ topk_w,
    float* __restrict__ C, const int* __restrict__ sorted_ids, const int* __restrict__ expert_ids,
    const int* __restrict__ ntpp, int a_row_div, int K, int N, int numel, int WV, int SK, int w16, int gs) {
  // One workgroup row = one routing block of BLK sorted rows (K:202). Early exits are block-uniform.
  constexpr int BLK = 16 * MT;
  constexpr int KG = 16, SPG = 1;                   // NVFP4 scale group = 16 K (K:307, NV)
  const int by = blockIdx.y;
  if (by * BLK >= ntpp[0]) return;
  const int e = expert_ids[by];
  if (e < 0) return;

  // Blob addressing (contract C1): W at +0, e4m3 scales at off_s, fp32 global multiplier G at off_g.
  // Replaces the upstream Wp_all/Ws_all/Wref_all strides (K:214-219).
  const unsigned char* const blob = packed + (size_t)e * (size_t)estride;
  const unsigned int* __restrict__ Wp = (const unsigned int*)blob;
  const unsigned char* __restrict__ Ws = blob + nvfp4r_off_s(N, K);
  const float* __restrict__ Wg = (const float*)(blob + nvfp4r_off_g(N, K));

  extern __shared__ float red[];
  const int tid = threadIdx.x, wave = tid / WAVE32, lane = tid % WAVE32;
  const int col_local = wave / SK, ksplit = wave % SK;
  const int nt0 = (blockIdx.x * WV + col_local) * NPW;
  const int Ks = K / SK, kbase = ksplit * Ks;
  const int nlane = lane & 15, mhalf = (lane >> 4) * 8;
  const int ksteps = K / 16;

  // This lane's A row in each M tile: the sorted flat index, clamped to the block's first row for padding.
  const int first = sorted_ids[by * BLK];
  if (first < 0 || first >= numel) return;          // fully padded block: nothing valid to read or write (K:223-224)
  unsigned aoff[MT];                                // byte offset of the lane's A row (+ K half) in A_hi / A_lo
#pragma unroll
  for (int i = 0; i < MT; i++) {
    int flat = sorted_ids[by * BLK + i * 16 + nlane];
    if (flat >= numel) flat = first;
    aoff[i] = (unsigned)(flat / a_row_div) * (unsigned)K + mhalf;     // (K:230-231 with FUSE 0)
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
    woff[j] = ((unsigned)wt * (unsigned)ksteps * WAVE32 + lane) * 4u;   // (K:283-284)
    soff[j] = (unsigned)(wt * 16 + nlane);                              // (K:285)
    if (w16) {   // W16 order (nvfp4_radiance_layout.h): lane's quad of words at +lane*16, its quad of scales at +nlane*4
      woff[j] = (unsigned)wt * (unsigned)ksteps * 128u + (unsigned)lane * 16u;
      soff[j] = (unsigned)wt * (unsigned)(K / 64) * 64u + (unsigned)nlane * 4u;
    }
  }

  // Per-group step (macro, not lambda: the lambda form made the compiler wait for each K step's loads before
  // issuing the next step's, K:306-307 comment). The unscaled e2m1 products of a group go to a temporary t, then
  // are scaled into acc with 8 FMAs per lane (K:322-349). HILO: the hi and lo A fragments feed two WMMAs into the
  // same t before the scale step (one weight fragment, two A fragments).
#define R9K_GROUP(KGV, AF, AFL, WVV)                                                                              \
  {                                                                                                               \
    const int g_ = (KGV) / KG;                                                                                    \
    _Pragma("unroll")                                                                                             \
    for (int j = 0; j < NPW; j++) {                                                                               \
      const unsigned int sb = ld_nt_u32off<(MT == 1)>(Ws, (w16 ? ((unsigned)(g_ >> 2) * 64u + (unsigned)(g_ & 3)) : (unsigned)g_ * (unsigned)N) + soff[j]);                 \
      v8f t[MT];                                                                                                  \
      _Pragma("unroll")                                                                                           \
      for (int i = 0; i < MT; i++) t[i] = (v8f)(0.f);                                                             \
      _Pragma("unroll")                                                                                           \
      for (int sidx = 0; sidx < SPG; sidx++) {                                                                    \
        const v2i wf = mxfp4_unpack8(WVV[j][sidx]);                                                               \
        _Pragma("unroll")                                                                                         \
        for (int i = 0; i < MT; i++) {                                                                            \
          t[i] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(AF[sidx][i], wf, t[i]);                     \
          t[i] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(AFL[sidx][i], wf, t[i]);                    \
        }                                                                                                         \
      }                                                                                                           \
      const float sc = __builtin_amdgcn_cvt_f32_fp8((int)sb, 0);                                                  \
      _Pragma("unroll")                                                                                           \
      for (int i = 0; i < MT; i++)                                                                                \
        _Pragma("unroll")                                                                                         \
        for (int q = 0; q < 8; q++) acc[j][i][q] = fmaf(t[i][q], sc, acc[j][i][q]);   /* -ffp-contract=off */    \
    }                                                                                                             \
  }

  // Direct path (no LDS staging): A fragments straight from global (L0/L2 resident at decode M). 4 K steps'
  // weight loads are in flight per wave at MT == 1 (K:347).
  constexpr int KU = MT == 1 ? 4 : 1;
#pragma unroll KU
  for (int k = 0; k < Ks; k += KG) {
    const int kg = kbase + k;
    unsigned int wv[NPW][SPG];
    v2i af[SPG][MT], afl[SPG][MT];
#pragma unroll
    for (int sidx = 0; sidx < SPG; sidx++) {
#pragma unroll
      for (int j = 0; j < NPW; j++)
        wv[j][sidx] = ld_nt_u32off<(MT == 1)>(Wp, woff[j] + (w16 ? (unsigned)((kg / 16 + sidx) >> 2) * 512u + (unsigned)((kg / 16 + sidx) & 3) * 4u
                                                           : (unsigned)(kg / 16 + sidx) * (WAVE32 * 4)));   // (K:357)
#pragma unroll
      for (int i = 0; i < MT; i++) {
        af[sidx][i] = ld_u32off((const v2i*)A_hi, aoff[i] + (unsigned)(kg + sidx * 16));    // (K:369)
        afl[sidx][i] = ld_u32off((const v2i*)A_lo, aoff[i] + (unsigned)(kg + sidx * 16));
      }
    }
    R9K_GROUP(kg, af, afl, wv)
  }
#undef R9K_GROUP

  // Reduce the SK partial sums in LDS, one M tile at a time (K:440-481). Buffer = WV*NPW*SK*256 floats.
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
      // Row scale = global multiplier G[n] (fp32, C1) times the per-row activation scale (K:478).
      float sc = Wg[nvfp4r_g_index(n, gs != 0)] * As[fr / a_row_div];   // gs: the one scalar G (row 0)
      if (topk_w) sc *= topk_w[fr];                               // router weight (K:480), before the store
      C[(size_t)fr * N + n] = v * sc;                             // f32, no bf16 cast (K:481)
    }
  }
}

// Grid: x = N tiles / (WV*NPW), y = max_blocks (host-known capacity; *ntpp is device-side, K:202).
bool rdna4_nvfp4_radiance_gemm_decode(const int* sorted_ids, const int* expert_ids, const int* ntpp,
                                      const uint8_t* A_hi, const uint8_t* A_lo, const float* a_scale,
                                      int a_row_div, const uint8_t* packed, int64_t estride,
                                      const float* topk_w, float* dst, int N, int K, int WV, int SK, int NPW,
                                      int MT, int numel, int max_blocks, hipStream_t stream) {
  // Launch policy from moe_launch (K:560-586): shape rules, block <= 1024 threads, LDS <= 64 KB.
  if (N % 16 || a_row_div < 1 || numel < 1 || WV < 1 || SK < 1 || max_blocks < 1) return false;
  if (K % (SK * 16)) return false;
  if (WV * SK * WAVE32 > 1024) return false;
  const int ncols = WV * NPW;
  const size_t smem = (size_t)ncols * SK * 256 * sizeof(float);
  if (smem > 64 * 1024) return false;
  const dim3 grid((N / 16 + ncols - 1) / ncols, max_blocks), block(WV * SK * WAVE32);

#define NVFP4R_LAUNCH(MTv, NPv)                                                                                    \
  hipLaunchKernelGGL((nvfp4r_decode_kernel<MTv, NPv>), grid, block, smem, stream,                                  \
      A_hi, A_lo, a_scale, packed, estride, topk_w, dst, sorted_ids, expert_ids, ntpp, a_row_div, K, N, numel,    \
      WV, SK, nvfp4r_w16_env() ? 1 : 0, nvfp4r_gs_env() ? 1 : 0)
#define NVFP4R_NPW(MTv)                                                                                            \
  switch (NPW) {                                                                                                   \
    case 1: NVFP4R_LAUNCH(MTv, 1); break;                                                                          \
    case 2: NVFP4R_LAUNCH(MTv, 2); break;                                                                          \
    case 4: NVFP4R_LAUNCH(MTv, 4); break;                                                                          \
    default: return false;                                                                                         \
  }
  switch (MT) {
    case 1: NVFP4R_NPW(1); break;
    case 2: NVFP4R_NPW(2); break;
    case 4: NVFP4R_NPW(4); break;
    default: return false;
  }
#undef NVFP4R_NPW
#undef NVFP4R_LAUNCH
  return hipGetLastError() == hipSuccess;
}

#else
// Other-arch device pass: the launcher is never reached off gfx1201 (the dispatcher gates on the device arch).
// Same convention as gemm_mxfp4_radiance.hip (#else branch).
bool rdna4_nvfp4_radiance_gemm_decode(const int*, const int*, const int*, const uint8_t*, const uint8_t*,
                                      const float*, int, const uint8_t*, int64_t, const float*, float*, int, int,
                                      int, int, int, int, int, int, hipStream_t) {
  return false;
}
#endif   // __gfx1201__ || host pass
