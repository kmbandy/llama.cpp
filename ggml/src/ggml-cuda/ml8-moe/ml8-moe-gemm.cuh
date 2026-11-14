// ml8-moe-gemm.cuh -- decode-path grouped GEMMs for the fused ml8-4 MoE op (HIP, gfx1201, wave32).
//
// Two GEMMs share one kernel body (ml8-moe-gemm.cu):
//   gate_up<K,N>: A rows gathered by token (sorted[i] / top_k); two weight blobs (gate, up);
//                 epilogue: clamp, h = bf16_rne(silu(g) * u); out bf16 [S][N] in sorted order.
//   down<K,N>:    A rows are sorted rows of aq_h; one weight blob; out bf16 [S][N] = bf16_rne(acc).
// Only <2560,640> (gate_up, n_embd -> n_ff) and <640,2560> (down, n_ff -> n_embd) are instantiated.
//
// Weight blob (one per expert per role; W logical [N out][K in]):
//   codes  : N/16 x K/16 tiles of 16x16, 128 bytes each, TRFEED lane order. Tile (nt,kt) at byte
//            (nt*(K/16)+kt)*128. Lane L = nl | (((kl>>3)&1)<<4) owns dword L*4 of the tile; byte
//            (s&3) holds element s (s = kl&7) in its low nibble for s<4 and its high nibble for s>=4.
//            Nibble = index into the group's LUT.
//   scales : f32 at byte N*K/2 + 4*(((n/16)*(K/64)+g)*16 + n%16).
//   lut    : E4M3 [K/64][16] at byte N*K/2 + N*(K/64)*4.
//   Blob bytes = blob_bytes(K,N) = N*K/2 + N*(K/64)*4 + (K/64)*16.
//
// Activations, two variants (template flag BF16 on gate_up / down):
//   fp8 (BF16=false): aq E4M3 bytes [rows][K] with f32 scale as[row][K/128]; fp8 WMMA.
//   bf16 (BF16=true): aq bf16 [rows][K] (passed as uint8_t* to the same struct); no scales (as is
//           unused and may be null); bf16 WMMA. Each 64-K group's E4M3 LUT is expanded once to bf16
//           planes with the hardware cvt; the fold is the fp8 fold without the as multiply.
//
// Numerics: for output (row r, col n): acc = sum over 128-K pairs p (ascending) of
//           (s[n,2p]*P[2p] + s[n,2p+1]*P[2p+1]) * as[r,p], with P[g] the f32 WMMA sum over the 64 k
//           of group g (fresh accumulator per group). fp8: LUT values are the fp8 B operand.
//           bf16: LUT values as bf16 are the B operand, and the as factor is dropped.
//           Scales are applied in f32 after the WMMA in both variants.
//
// Grid: dim3(ceil(S/TH) + min(n_as,S), N/(16*NB)), block 128 (4 waves; wave w owns output columns
// nt*16..nt*16+15 with nt = blockIdx.y*4+w). blockIdx.x is a tile index over expert row tiles;
// tiles beyond the real total exit on device. LDS and one barrier only in the GU SPLIT path; no host reads.
#pragma once

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace ml8_moe {

constexpr int kWaves = 4;  // waves per block; each block covers kWaves*16 output columns

struct gemm_args {
    const uint8_t * aq;      // E4M3 activations [rows][K]
    const float *   as;      // f32 activation scales [rows][K/128]
    const int32_t * sorted;  // gate_up only: sorted pair ids (token = sorted[i] / top_k)
    const int32_t * off;     // [n_as+1] expert offsets into sorted positions
    const uint8_t * arena;   // base of the expert role-blob arena (device); blob(e) = arena + off[e]
    const int64_t * off0;    // [n_as] byte offset of expert e's gate (gate_up) or down blob in arena
    const int64_t * off1;    // [n_as] byte offset of expert e's up blob in arena (gate_up only)
    void *          out;     // bf16 [S][N], sorted order
    int             n_as;
    int             top_k;   // gate_up only
    int             S;       // T * top_k (sizes the tile grid only)
    float           clamp;   // gate_up only; <= 0 disables the clamp
};

constexpr size_t blob_bytes(int K, int N) {
    return (size_t)N * K / 2 + (size_t)N * (K / 64) * 4 + (size_t)(K / 64) * 16;
}

// gate_up: K = n_embd, N = n_ff.  down: K = n_ff, N = n_embd.
// Instantiated: gate_up<2560,640> and down<640,2560> for fp8 MT in {1,2,4}; bf16 MT=1 only.
//
// MT = 16-row M-tiles per wave (tile height 16*MT). MT=1 is the decode tile; MT=2/4 are the prefill
// tiles. For gate_up with MT>1 the GEMM is split: gate on waves 0-1, up on waves 2-3, with an LDS
// exchange for the epilogue. Results are bit-identical across MT.
template <int K, int N, bool BF16 = false, int MT = 1> void gate_up(const gemm_args & a, hipStream_t stream);
template <int K, int N, bool BF16 = false, int MT = 1> void down(const gemm_args & a, hipStream_t stream);

// Shape-only tile choice for fp8 prefill. S = rows (T*top_k), n_as = experts.
//   MT=1 when S <= 3*n_as/2 (decode band); MT=2 when the average rows per expert is < 48; else MT=4.
inline int select_mt(int S, int n_as) {
    if (2 * S <= 3 * n_as) return 1;
    if (S < 48 * n_as) return 2;
    return 4;
}
// fp8 prefill/decode dispatch on select_mt(a.S, a.n_as).
template <int K, int N> void gate_up_fp8_auto(const gemm_args & a, hipStream_t stream);
template <int K, int N> void down_fp8_auto(const gemm_args & a, hipStream_t stream);

}  // namespace ml8_moe
