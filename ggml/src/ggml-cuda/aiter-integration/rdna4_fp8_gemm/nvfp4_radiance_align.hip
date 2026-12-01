// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Brian Vargyas

// Ported from bkvargyas/r9700-stack @23c3665 kernels/r9k_moe_route.hip (Apache-2.0). Modified: only the
// moe_align_block_size tables (phases 2-3: block-padded exclusive prefix sum and scatter) are kept, driven
// by a caller-supplied ids[] table instead of softmax/top-k routing (phase 1 dropped); single block with LDS
// counters, no global scratch and no host sync, so it is graph-capturable; ids outside [0, n_as) are treated
// as unused rows; the table is sized by a host-side capacity formula (rdna4_nvfp4_radiance_align_cap).
//
// Derived from r9k_moe_route.hip phases 2-3. The routing (softmax, top-k) stays in the ggml graph.
//
// Fused prep (rdna4_nvfp4_radiance_prep, one launch): block 0 builds the tables, blocks 1..M quantize row
// (blockIdx.x - 1) to e4m3 hi/lo + fp32 scale. The quant numerics are rmx_quant_a_kernel<true> from
// gemm_mxfp4_radiance.hip:860-893 (Apache-2.0, r9700-stack), copied verbatim; the quant rows are
// independent of the table block, so the activations are bit-identical to a separate quant_a launch.
// For tiny routing (numel <= DIRECT_NUMEL_MAX and numel <= n_as) block 0 skips the prefix sum and emits
// one padded block per slot (direct_tables); see the comment there.
//
// Contract (matches the consumers r9k_moe_mxfp4a8.hip / gemm_nvfp4_radiance.h):
//   ids[t] (t = tok*n_used + slot) is the expert of flat row t. Valid expert: 0 <= ids[t] < n_as.
//   An invalid id (negative, >= n_as) makes the row "unused": it is absent from sorted_ids entirely.
//   sorted_ids[i] for i < ntpp[0]: flat row t, or numel (= n_tok*n_used) for padding. Experts ascend in
//   sorted_ids; each expert with rows occupies ceil(count/blk)*blk entries starting at a blk boundary;
//   experts with 0 rows take no space. Row order inside an expert is unspecified (LDS atomics, as in r9k);
//   no consumer relies on it. (The direct path orders blocks by flat index instead.)
//   expert_ids[b] for b < ntpp[0]/blk: expert of block b (every block holds >= 1 real row, so its first
//   row is always valid). expert_ids[b] for b >= ntpp[0]/blk: -1.
//   ntpp[0] = total padded rows (multiple of blk). ntpp[0] <= align_cap.
//   sorted_ids[i] for ntpp[0] <= i < cap: numel (padding), so the whole cap is written.
//   Block size blk must be 16, 32 or 64 (= 16*MT, MT in {1,2,4}).
#include <hip/hip_runtime.h>
#include <stddef.h>
#include <stdint.h>

#include "gemm_nvfp4_radiance.h"

namespace {

constexpr int WAVE = 32;
constexpr int MAX_E = 1024;          // experts (r9k_moe_route.hip MAX_E)
constexpr int ALIGN_NT = 1024;       // standalone align kernel: one block (plan 3)
constexpr int PREP_NT = 256;         // fused prep kernel: quant block size (rmx_quant_a_kernel)
constexpr int DIRECT_NUMEL_MAX = 8;  // direct tables only for tiny routing (n_tok == 1 at n_used == 8)

__device__ __forceinline__ bool valid_expert(int e, int n_as) { return e >= 0 && e < n_as; }

// Host-side argument check shared by the launchers and the capacity query. 0 = unsupported.
bool align_args_ok(int n_tok, int n_used, int n_as, int blk) {
  if (n_tok < 1 || n_used < 1 || n_as < 1 || n_as > MAX_E) return false;
  if (blk != 16 && blk != 32 && blk != 64) return false;
  const int64_t numel = (int64_t)n_tok * n_used;
  const int64_t need = numel + (int64_t)n_as * (blk - 1) + blk;   // worst-case padded rows + rounding
  return need <= INT32_MAX;
}

// r9k phases 1-3 (count, padded scan, scatter) for NT threads in one block. counts/cursor/offs: MAX_E ints,
// scan: NT/WAVE ints, all LDS, supplied by the caller. Every thread of the block must call this.
template <int NT>
__device__ __forceinline__ void align_body(const int* __restrict__ ids, int numel, int n_as, int blk, int cap,
                                           int* __restrict__ sorted_ids, int* __restrict__ expert_ids,
                                           int* __restrict__ ntpp, int* counts, int* cursor, int* offs, int* scan) {
  constexpr int WAVES = NT / WAVE;
  const int tid = threadIdx.x, wave = tid / WAVE, lane = tid % WAVE;

  for (int e = tid; e < MAX_E; e += NT) { counts[e] = 0; cursor[e] = 0; }
  __syncthreads();

  // Count (r9k phase 1 reduced to the count atomics; ids come from the caller).
  for (int t = tid; t < numel; t += NT) {
    const int e = ids[t];
    if (valid_expert(e, n_as)) atomicAdd(&counts[e], 1);
  }
  __syncthreads();

  // Phase 2 (r9k_moe_route.hip:163-188): exclusive prefix sum of the block-padded counts, NT-wide chunks.
  int carry = 0;   // identical in every thread
  for (int base = 0; base < n_as; base += NT) {
    const int e = base + tid;
    const int c = e < n_as ? counts[e] : 0;
    const int n = ((c + blk - 1) / blk) * blk;
    int x = n;
#pragma unroll
    for (int o = 1; o < WAVE; o <<= 1) {
      const int y = __shfl_up(x, o, WAVE);
      if (lane >= o) x += y;
    }
    if (lane == WAVE - 1) scan[wave] = x;
    __syncthreads();
    int wbase = 0, total = 0;
#pragma unroll 1
    for (int wv = 0; wv < WAVES; ++wv) {
      if (wv < wave) wbase += scan[wv];
      total += scan[wv];
    }
    if (e < n_as) offs[e] = carry + wbase + x - n;
    carry += total;
    __syncthreads();
  }
  if (tid == 0) ntpp[0] = carry;

  // Tails: unused blocks get -1, unused sorted slots get the padding value. (Not read by consumers; written so
  // the whole capacity is defined.) Segment writes below never overlap these ranges.
  for (int i = carry + tid; i < cap; i += NT) sorted_ids[i] = numel;
  for (int b = carry / blk + tid; b < cap / blk; b += NT) expert_ids[b] = -1;

  // Per-expert segments: block tags and padding (r9k_moe_route.hip:189-195).
  for (int e = tid; e < n_as; e += NT) {
    const int c = counts[e];
    if (c == 0) continue;
    const int o = offs[e], n = ((c + blk - 1) / blk) * blk;   // o is a multiple of blk
    for (int b = o / blk; b < (o + n) / blk; ++b) expert_ids[b] = e;
    for (int i = o + c; i < o + n; ++i) sorted_ids[i] = numel;
  }

  // Phase 3 (r9k_moe_route.hip:199-203): scatter flat rows with LDS cursors. Writes land in [o, o+c) per expert,
  // disjoint from the padding writes above, so no ordering is needed.
  for (int t = tid; t < numel; t += NT) {
    const int e = ids[t];
    if (!valid_expert(e, n_as)) continue;
    const int pos = offs[e] + atomicAdd(&cursor[e], 1);
    sorted_ids[pos] = t;
  }
}

// Direct tables for tiny routing (numel <= DIRECT_NUMEL_MAX and numel <= n_as, so numel*blk <= cap). Slot t gets
// its own padded block: sorted_ids[t*blk] = t, the other blk-1 entries of the block = numel (padding), and
// expert_ids[t] = ids[t]. An invalid id gives an all-padding block with expert_ids = -1, so every valid flat
// index appears exactly once and no invalid one appears. ntpp = numel*blk. Tails as in align_body.
// Cost trade: a shared expert costs one weight pass per slot instead of one per block. Within a token the top-k
// ids are distinct, so the only duplicates come from different tokens, and numel <= 8 limits that to n_tok >= 2.
// Output is per row either way (each row's result depends only on its own A row, its expert, and its scale).
__device__ __forceinline__ void direct_tables(const int* __restrict__ ids, int numel, int n_as, int blk, int cap,
                                              int* __restrict__ sorted_ids, int* __restrict__ expert_ids,
                                              int* __restrict__ ntpp) {
  const int tid = threadIdx.x;
  for (int t = tid; t < numel; t += PREP_NT) {
    const int e = ids[t];
    const bool ok = valid_expert(e, n_as);
    sorted_ids[t * blk] = ok ? t : numel;
    for (int i = 1; i < blk; ++i) sorted_ids[t * blk + i] = numel;
    expert_ids[t] = ok ? e : -1;
  }
  if (tid == 0) ntpp[0] = numel * blk;
  for (int i = numel * blk + tid; i < cap; i += PREP_NT) sorted_ids[i] = numel;
  for (int b = numel + tid; b < cap / blk; b += PREP_NT) expert_ids[b] = -1;
}

// One row of rmx_quant_a_kernel<true> (gemm_mxfp4_radiance.hip:860-893), numerics verbatim, with the row
// index passed in. 256 threads (PREP_NT). Both hi and lo are written (HILO). lds: 8 floats of LDS.
__device__ __forceinline__ void quant_row_hilo(const float* __restrict__ x, int64_t ld, int K, int row,
                                               unsigned char* __restrict__ q, unsigned char* __restrict__ q_lo,
                                               float* __restrict__ scale, float* lds) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1200__) && !defined(__gfx1201__)
  // fp8 conversion builtins are gfx12-only; the radiance NVFP4 path never runs on other archs (gfx1030 builds)
  __builtin_trap();
#else
  const int tid = threadIdx.x;
  const float *xr = x + (int64_t)row * ld;
  float amax = 0.f;
  for (int k = tid; k < K; k += PREP_NT) amax = fmaxf(amax, fabsf(xr[k]));
  for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_down(amax, o));
  if ((tid & 31) == 0) lds[tid >> 5] = amax;
  __syncthreads();
  if (tid < 32) {
    float v = tid < 8 ? lds[tid] : 0.f;
    for (int o = 4; o; o >>= 1) v = fmaxf(v, __shfl_down(v, o));
    if (tid == 0) lds[0] = v;
  }
  __syncthreads();
  const float sc = fmaxf(lds[0] * (1.f / 448.f), 1.f / (448.f * 512.f));
  const float rs = 1.f / sc;
  if (tid == 0) scale[row] = sc;
  unsigned char *qr = q + (int64_t)row * K;
  unsigned char *qlr = q_lo + (int64_t)row * K;
  for (int k = 2 * tid; k < K; k += 512) {           // K % 128 == 0, so pairs never straddle
    const float a = fminf(fmaxf(xr[k] * rs, -448.f), 448.f);
    const float b = fminf(fmaxf(xr[k + 1] * rs, -448.f), 448.f);
    const unsigned int p = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0u, false) & 0xffffu;
    *(unsigned short *)(qr + k) = (unsigned short)p;
    // residual of the hi part, same scale; lo = e4m3(x/s - hi)
    const float ra = a - __builtin_amdgcn_cvt_f32_fp8(p, 0);
    const float rb = b - __builtin_amdgcn_cvt_f32_fp8(p, 1);
    const unsigned int pl = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(ra, -448.f), 448.f),
                                                            fminf(fmaxf(rb, -448.f), 448.f), 0u, false) & 0xffffu;
    *(unsigned short *)(qlr + k) = (unsigned short)pl;
  }
#endif
}

// Single block of ALIGN_NT threads (standalone align, unchanged behaviour).
__global__ void __launch_bounds__(ALIGN_NT) nvfp4r_align_kernel(const int* __restrict__ ids, int numel, int n_as,
                                                                int blk, int cap, int* __restrict__ sorted_ids,
                                                                int* __restrict__ expert_ids,
                                                                int* __restrict__ ntpp) {
  __shared__ int counts[MAX_E];
  __shared__ int cursor[MAX_E];
  __shared__ int offs[MAX_E];
  __shared__ int scan[ALIGN_NT / WAVE];
  align_body<ALIGN_NT>(ids, numel, n_as, blk, cap, sorted_ids, expert_ids, ntpp, counts, cursor, offs, scan);
}

// Fused prep: grid = 1 + M. Block 0 builds the routing tables (align_body, or direct_tables when `direct`);
// block b >= 1 quantizes activation row b-1. The two roles never share LDS state, and each block takes one role
// uniformly, so the __syncthreads inside each role are block-uniform.
__global__ void __launch_bounds__(PREP_NT) nvfp4r_prep_kernel(const int* __restrict__ ids, int numel, int n_as,
                                                              int blk, int cap, bool direct,
                                                              int* __restrict__ sorted_ids,
                                                              int* __restrict__ expert_ids, int* __restrict__ ntpp,
                                                              const float* __restrict__ x, int64_t ld, int K,
                                                              unsigned char* __restrict__ q,
                                                              unsigned char* __restrict__ q_lo,
                                                              float* __restrict__ scale) {
  __shared__ int counts[MAX_E];
  __shared__ int cursor[MAX_E];
  __shared__ int offs[MAX_E];
  __shared__ int scan[PREP_NT / WAVE];
  __shared__ float qlds[8];
  if (blockIdx.x == 0) {
    if (direct) {
      direct_tables(ids, numel, n_as, blk, cap, sorted_ids, expert_ids, ntpp);
    } else {
      align_body<PREP_NT>(ids, numel, n_as, blk, cap, sorted_ids, expert_ids, ntpp, counts, cursor, offs, scan);
    }
  } else {
    quant_row_hilo(x, ld, K, (int)blockIdx.x - 1, q, q_lo, scale, qlds);
  }
}

}  // namespace

extern "C" {

size_t rdna4_nvfp4_radiance_align_cap(int n_tok, int n_used, int n_as, int blk) {
  if (!align_args_ok(n_tok, n_used, n_as, blk)) return 0;
  const size_t need = (size_t)n_tok * (size_t)n_used + (size_t)n_as * (size_t)(blk - 1);
  return (need + (size_t)blk - 1) / (size_t)blk * (size_t)blk;
}

bool rdna4_nvfp4_radiance_align(const int* ids, int n_tok, int n_used, int n_as, int blk, int* sorted_ids,
                                int* expert_ids, int* ntpp, hipStream_t stream) {
  if (!ids || !sorted_ids || !expert_ids || !ntpp) return false;
  if (!align_args_ok(n_tok, n_used, n_as, blk)) return false;
  const int numel = n_tok * n_used;
  const int cap = (int)rdna4_nvfp4_radiance_align_cap(n_tok, n_used, n_as, blk);
  hipLaunchKernelGGL(nvfp4r_align_kernel, dim3(1), dim3(ALIGN_NT), 0, stream, ids, numel, n_as, blk, cap,
                     sorted_ids, expert_ids, ntpp);
  return hipGetLastError() == hipSuccess;
}

// Routing tables + activation quant in ONE launch (replaces align + rdna4_mxfp4_radiance_quant_a).
// M = activation rows (n_tok for bcast, n_tok*n_used otherwise). x: f32 rows at stride ld (ld >= K). A_hi/A_lo:
// e4m3 [M][K], a_scale: f32 [M]. Table outputs as in rdna4_nvfp4_radiance_align.
bool rdna4_nvfp4_radiance_prep(const int* ids, int n_tok, int n_used, int n_as, int blk, int* sorted_ids,
                               int* expert_ids, int* ntpp, const float* x, int64_t ld, int M, int K,
                               uint8_t* A_hi, uint8_t* A_lo, float* a_scale, hipStream_t stream) {
  if (!ids || !sorted_ids || !expert_ids || !ntpp || !x || !A_hi || !A_lo || !a_scale) return false;
  if (!align_args_ok(n_tok, n_used, n_as, blk)) return false;
  if (M < 1 || K < 128 || K % 128 != 0 || ld < K) return false;
  const int numel = n_tok * n_used;
  const int cap = (int)rdna4_nvfp4_radiance_align_cap(n_tok, n_used, n_as, blk);
  const bool direct = numel <= DIRECT_NUMEL_MAX && numel <= n_as;
  hipLaunchKernelGGL(nvfp4r_prep_kernel, dim3(1 + (unsigned)M), dim3(PREP_NT), 0, stream, ids, numel, n_as, blk,
                     cap, direct, sorted_ids, expert_ids, ntpp, x, ld, K, A_hi, A_lo, a_scale);
  return hipGetLastError() == hipSuccess;
}

}  // extern "C"
