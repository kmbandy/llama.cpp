// hc_packed.cuh -- read-only index math for the trfeed-packed in-place ML8_FP8 layout (RDNA4 GEMM layout).
// Reference (read only): ggml/src/ggml-cuda/aiter-integration/rdna4_fp8_gemm/gemm_blockscale.hip
// (rdna4_ml8fp8_preshuffle_kernel / unshuffle_kernel, bs_trperm, bs_tile_offset, bs_lane_slot) and
// ggml/src/ggml-cuda/ml8.cu (ml8_fp8_repack_kernel: fp16 scale per (group, row); ml8_fp8_pack_for_layout).
// Layout for a weight with ggml dims [K, N] (K = ne[0] contiguous, N = ne[1] rows), NT = N/16:
//   bytes [0, K*N)         : 16x16 fp8 tiles, tile (kt, nt) at (kt*NT + nt)*256; inside a tile byte
//                            bs_trperm(L, s) where kl = k%16, nl = n%16, L = nl | (((kl>>3)&1)<<4), s = kl&7.
//   bytes [K*N, K*N+2*K/32*N): fp16 scale at ((k/32)*N + n), i.e. the canonical block scale of row n, group k/32.
// Requires K % 32 == 0 and N % 16 == 0 (in-place packing is never applied otherwise).
#pragma once

#include <cstdint>

namespace hc_fuse {

// Within-tile byte for lane L (0..31) and slot s (0..7). Same formula as bs_trperm.
__host__ __device__ __forceinline__ int packed_trperm(int L, int s) {
    const int base = (L & 7) + ((L >> 3) & 1) * 32 + ((L >> 4) & 1) * 128;
    return base + (s & 3) * 8 + ((s >> 2) & 1) * 64;
}

// Byte offset of the e4m3 value of logical element (k, n) in the packed [K, N] matrix. NT = N / 16.
__host__ __device__ __forceinline__ int64_t packed_e4m3_off(int k, int n, int NT) {
    const int kt = k >> 4, kl = k & 15;
    const int nt = n >> 4, nl = n & 15;
    const int L  = nl | (((kl >> 3) & 1) << 4);
    const int s  = kl & 7;
    return (int64_t) (kt * NT + nt) * 256 + packed_trperm(L, s);
}

}  // namespace hc_fuse
