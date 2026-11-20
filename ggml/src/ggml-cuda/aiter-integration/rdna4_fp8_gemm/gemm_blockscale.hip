// gemm_blockscale.hip — MAD-305 Phase 5, production GGML_TYPE_ML8_FP8 block-scale
// GEMM. Reuses the Phase-1 "trfeed" design verified in bench/gemm_trfeed_bench.hip
// (128x128/BK=32/4-wave tile, B fed straight from global via `global_load_tr_b64`
// out of a pre-shuffled weight buffer, A staged wide in LDS) and adds the
// per-32-wide-K-group block-scale epilogue fold described in gemm_capi.h.
//
// BK is fixed at 32 == the activation/weight scale group width (G=32), so the
// per-K-tile WMMA accumulator IS the per-group partial: no group ever spans a
// K-tile boundary (unlike the ml8 4-bit LUT path in gemm_wmma.hip, whose
// group_size is a *multiple* of BK and folds only at group boundaries).
//
// Two tile instantiations share this body:
//   TBM=128, TWAVES_M=2  (4 waves, acc[4][4] per wave)   — M > 32 (prefill).
//   TBM=32,  TWAVES_M=1  (2 waves, acc[2][4] per wave)   — M <= 32 (decode /
//                                                           speculative verify).
// Both are correct for every M in [1, 4096]: A rows >= M are read as zero
// (never touching out-of-bounds activation memory) and C rows >= M are never
// stored.
//
// gfx1201-only (`global_load_tr_b64` + the gfx12 fp8 WMMA builtin are gfx12
// matrix-core intrinsics): the kernel bodies and their host launchers are
// guarded by `#if defined(__gfx1201__)` so other offload-arch device-code
// passes (e.g. gfx1030, built into the same fat binary) compile this
// translation unit down to an inert stub instead of failing on an unknown
// builtin. The byte-shuffle kernels below don't touch gfx12-specific
// intrinsics and compile for every arch.

#include <hip/hip_runtime.h>
#include "../../xgate.cuh"
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include "gemm_capi.h"

typedef int   v2i32 __attribute__((ext_vector_type(2)));
typedef float v8f32 __attribute__((ext_vector_type(8)));

// ─────────────────────────────────────────────────────────────────────────
// global_load_tr_b64 fragment-tile shuffle (verified bench/global_load_tr_contract.md).
// Pure byte permutation — no gfx12-specific instructions, compiles for any arch.
// ─────────────────────────────────────────────────────────────────────────

__host__ __device__ static inline int bs_trperm(int L, int s) {   // L in 0..31, s in 0..7
    int base = (L & 7) + ((L >> 3) & 1) * 32 + ((L >> 4) & 1) * 128;
    return base + (s & 3) * 8 + ((s >> 2) & 1) * 64;
}

__host__ __device__ static inline size_t bs_tile_offset(int kt, int nt, int NT) {
    return (size_t) (kt * NT + nt) * 256;   // 256 bytes per 16x16 fp8 tile
}

// Given tile-local (kl, nl) in [0,16)x[0,16), the (lane L, slot s) that the
// forward preshuffle_B rule (trfeed_common.h) places Blogical[kl*16+nl] into:
// kl = ((L>>4)&1)*8 + s, nl = L&15  =>  L = nl | (((kl>>3)&1)<<4), s = kl&7.
__host__ __device__ static inline void bs_lane_slot(int kl, int nl, int * L, int * s) {
    *L = nl | (((kl >> 3) & 1) << 4);
    *s = kl & 7;
}

// One thread per (k, n) logical element; grid-stride loop. src is the
// transposed-e4m3 [K,N] row-major matrix (K outer, N inner — same convention
// as ml8_fp8_repack_kernel's b_fp8 in ml8.cu); dst is the tile-major
// `global_load_tr_b64` fragment layout (KT*NT tiles of 256 bytes).
__global__ void rdna4_ml8fp8_preshuffle_kernel(
    const uint8_t * __restrict__ src, uint8_t * __restrict__ dst, int K, int N) {
    const size_t total = (size_t) K * (size_t) N;
    const int NT = N / 16;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t) gridDim.x * blockDim.x) {
        const int k = (int) (idx / (size_t) N);
        const int n = (int) (idx % (size_t) N);
        const int kt = k / 16, nt = n / 16, kl = k % 16, nl = n % 16;
        int L, s;
        bs_lane_slot(kl, nl, &L, &s);
        dst[bs_tile_offset(kt, nt, NT) + bs_trperm(L, s)] = src[idx];
    }
}

// Inverse of the above: gather the tile-major fragment layout back into the
// transposed [K,N] row-major byte matrix.
__global__ void rdna4_ml8fp8_unshuffle_kernel(
    const uint8_t * __restrict__ src, uint8_t * __restrict__ dst, int K, int N) {
    const size_t total = (size_t) K * (size_t) N;
    const int NT = N / 16;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t) gridDim.x * blockDim.x) {
        const int k = (int) (idx / (size_t) N);
        const int n = (int) (idx % (size_t) N);
        const int kt = k / 16, nt = n / 16, kl = k % 16, nl = n % 16;
        int L, s;
        bs_lane_slot(kl, nl, &L, &s);
        dst[idx] = src[bs_tile_offset(kt, nt, NT) + bs_trperm(L, s)];
    }
}

extern "C" hipError_t rdna4_preshuffle_b_ml8fp8(
    const void* b_transposed, void* b_shuf, int K, int N, hipStream_t stream) {
    if (K <= 0 || N <= 0 || (K % 16) != 0 || (N % 16) != 0) {
        return hipErrorInvalidValue;
    }
    constexpr int TPB = 256;
    const size_t total = (size_t) K * (size_t) N;
    const int grid = (int) ((total + TPB - 1) / TPB > 65535u ? 65535u : (total + TPB - 1) / TPB);
    rdna4_ml8fp8_preshuffle_kernel<<<grid, TPB, 0, stream>>>(
        (const uint8_t*) b_transposed, (uint8_t*) b_shuf, K, N);
    return hipGetLastError();
}

extern "C" hipError_t rdna4_unshuffle_b_ml8fp8(
    const void* b_shuf, void* b_transposed, int K, int N, hipStream_t stream) {
    if (K <= 0 || N <= 0 || (K % 16) != 0 || (N % 16) != 0) {
        return hipErrorInvalidValue;
    }
    constexpr int TPB = 256;
    const size_t total = (size_t) K * (size_t) N;
    const int grid = (int) ((total + TPB - 1) / TPB > 65535u ? 65535u : (total + TPB - 1) / TPB);
    rdna4_ml8fp8_unshuffle_kernel<<<grid, TPB, 0, stream>>>(
        (const uint8_t*) b_shuf, (uint8_t*) b_transposed, K, N);
    return hipGetLastError();
}

// ─────────────────────────────────────────────────────────────────────────
// Production block-scale GEMM.
//
// The kernel TEMPLATE below is compiled unconditionally (host pass + every
// device-arch pass, e.g. gfx1030 alongside gfx1201, in the same fat binary):
// only the inner WMMA-compute block that uses gfx12-only intrinsics
// (`global_load_tr_b64`, the gfx12 fp8 WMMA builtin) is guarded by
// `#if defined(__gfx1201__)` -- that macro is defined ONLY during the
// gfx1201 device-code compilation pass, so every other arch's device pass
// (and the host-only pass, which never defines any __gfxNNNN__ macro) takes
// the `#else` stub (accumulator stays zero) instead of failing to lower an
// unknown target intrinsic. `supports_op` (ggml-cuda.cu) gates this whole op
// to RDNA4 devices, so the stub path is a build-safety net, never taken at
// runtime.
// ─────────────────────────────────────────────────────────────────────────

constexpr int BS_BN = 128, BS_BK = 32;          // N-tile / K-tile (== scale group width)
constexpr int BS_WAVES_N = 2;
constexpr int BS_WAVE_SIZE = 32;
constexpr int BS_KSTEPS = BS_BK / 16;           // 2 WMMA-K steps per K-tile

// WP_BS_FUSED_KSPLIT: per-output-tile arrival counters for the fused split-K
// epilogue. Zero-initialised at module load and self-resetting (the last
// arriving z-workgroup of a tile sets its counter back to 0), so the state is
// clean for every subsequent launch, including HIP graph replays.
constexpr int BS_FUSED_MAX_TILES = 4096;
// fused finisher pipelining: float4 groups per thread (GB) x z-partials in flight per group (ZB)
constexpr int BS_FIN_GB = 4;
constexpr int BS_FIN_ZB = 8;
__device__ unsigned int bs_fused_counters[BS_FUSED_MAX_TILES];

#if defined(__gfx1201__)
__device__ static inline v2i32 bs_tr_load8(const uint8_t* p) {
    auto g = reinterpret_cast<__attribute__((address_space(1))) v2i32*>(
                 reinterpret_cast<uintptr_t>(const_cast<uint8_t*>(p)));
    return __builtin_amdgcn_global_load_tr_b64_v2i32(g);
}
#endif

// Vectorized LDS fill for one K-slice of A (WIDTH bytes wide), shared by both
// kernels below. NEVER falls back to a per-byte scalar gather: the caller's
// row stride is always a multiple of 4 (K%32==0 for ML8_FP8, K%128==0 for
// FP8_B128 both force it via 32K*33/32-style arithmetic -- see the callers),
// so when it isn't ALSO a multiple of 16 (true for several real production
// K-split shapes, e.g. FP8_B128 ffn_down K=4224/1920/12416 -> row stride
// K+K/32 = 4356/1980/12804, none %16==0) this uses a 4-byte (dword)
// vectorized load instead of int4 -- 4x fewer instructions than scalar, not
// 16x fewer like int4 but still far from the "flat per-K-tile wall" a
// per-byte gather caused. `dst` is TBM*WIDTH bytes of shared memory,
// row-major [TBM][WIDTH]. Rows >= M are zero-filled without ever touching
// a_packed (M is the true token count; the activation buffer has no padding
// rows to safely over-read).
template <int TBM, int WIDTH, int TBLOCK>
__device__ inline void bs_fill_a(
    uint8_t * __restrict__ dst, const uint8_t * __restrict__ a_packed,
    int stride_am_bytes, int tm, int k0, int M, int tid, bool aligned16) {
    if (aligned16) {
        constexpr int VEC = TBM * WIDTH / 16, WV = WIDTH / 16;
        int4 * dstv = reinterpret_cast<int4 *>(dst);
        for (int e = tid; e < VEC; e += TBLOCK) {
            const int r = e / WV, c = e % WV;
            const int gr = tm + r;
            dstv[e] = (gr < M)
                ? *reinterpret_cast<const int4 *>(a_packed + (size_t) gr * (size_t) stride_am_bytes + k0 + c * 16)
                : int4{0, 0, 0, 0};
        }
    } else {
        constexpr int VEC = TBM * WIDTH / 4, WV = WIDTH / 4;
        uint32_t * dstv = reinterpret_cast<uint32_t *>(dst);
        for (int e = tid; e < VEC; e += TBLOCK) {
            const int r = e / WV, c = e % WV;
            const int gr = tm + r;
            dstv[e] = (gr < M)
                ? *reinterpret_cast<const uint32_t *>(a_packed + (size_t) gr * (size_t) stride_am_bytes + k0 + c * 4)
                : 0u;
        }
    }
}

// TBM/TWAVES_M select the M-tile: (128,2) for prefill, (32,1) for decode/verify.
// BN=128/WAVES_N=2 fixed (N tile geometry mirrors the Phase-1 trfeed winner).
// Split-K: when gridDim.z > 1, blockIdx.z selects the K range
// [blockIdx.z*k_per_split, min(K, (blockIdx.z+1)*k_per_split)); k_per_split is a
// multiple of BS_BK. gridDim.z == 1 (or k_per_split >= K) is the full-K path.
// If `partial` is non-null, the fp32 tile is stored to partial[z][M][N] (for the
// ksplit_reduce_kernel below) instead of c.
template <int TBM, int TWAVES_M>
__global__ void __launch_bounds__(TWAVES_M * BS_WAVES_N * BS_WAVE_SIZE)
gemm_ml8fp8_blockscale_kernel(
    const uint8_t * __restrict__ a_packed, int stride_am_bytes,
    const uint8_t * __restrict__ b_shuf, const __half * __restrict__ b_scale_f16,
    float * __restrict__ c, int M, int N, int K,
    int k_per_split, float * __restrict__ partial, bool fused) { XGATE_SCOPE();  // GGML_HIP_XGATE

    constexpr int TWAVES   = TWAVES_M * BS_WAVES_N;
    constexpr int TBLOCK   = TWAVES * BS_WAVE_SIZE;
    constexpr int TFRAGS_M = (TBM / TWAVES_M) / 16;
    constexpr int TFRAGS_N = (BS_BN / BS_WAVES_N) / 16;

    const int tm = blockIdx.y * TBM;
    const int tn = blockIdx.x * BS_BN;
    [[maybe_unused]] const int NT = N / 16;   // only read on the gfx1201 WMMA-compute path below

    const int k_begin = (gridDim.z > 1) ? (int) blockIdx.z * k_per_split : 0;
    const int k_end   = (gridDim.z > 1) ? ((k_begin + k_per_split < K) ? (k_begin + k_per_split) : K) : K;

    __shared__ uint8_t As[TBM * BS_BK];   // row-major [TBM][BK] raw e4m3, K-inner (wide A read)

    const int tid = threadIdx.x, wid = tid / BS_WAVE_SIZE;
    const int wave_m = wid / BS_WAVES_N, wave_n = wid % BS_WAVES_N, lane = tid % BS_WAVE_SIZE;
    const int e_col = lane & 0xF, e_rowbase = ((lane >> 4) & 1) * 8;   // WMMA C-fragment map

    // Running fp32 scaled accumulator (register only — this is the GEMM's real
    // output, summed across K-tiles/scale-groups).
    float regacc[TFRAGS_M][TFRAGS_N][8];
    #pragma unroll
    for (int mi = 0; mi < TFRAGS_M; ++mi)
        #pragma unroll
        for (int ni = 0; ni < TFRAGS_N; ++ni)
            #pragma unroll
            for (int s = 0; s < 8; ++s) regacc[mi][ni][s] = 0.0f;

    // stride_am_bytes is a->ne[0] in bytes; K%32==0 makes it a multiple of 4
    // always, but only a multiple of 16 (needed for the int4 A-fill below)
    // when K%128==0 -- true for every production shape in the contract
    // (5120/4224/1920/12416/3072/17408 are all %128==0), not guaranteed for
    // an arbitrary K%32==0 test shape. Decided once (uniform across the
    // block/grid -- same for every thread), so this if costs nothing in the
    // hot loop itself, just picks which fill loop runs.
    const bool a_row_16b_aligned = (stride_am_bytes % 16) == 0;

    for (int k0 = k_begin; k0 < k_end; k0 += BS_BK) {
        const int g = k0 / BS_BK;   // scale-group index (BK == group width == 32)

        // ---- A fill: wide, K-inner (mirrors gemm_trfeed_bench.hip's int4
        // AVEC loop -- vectorized, never a per-byte scalar gather, which was
        // costing ~16x the instructions of the trfeed hot loop's own A fill
        // and turned out to be the actual "fixed per-K-tile" wall, not the
        // scale fold). Rows >= M are never read (M is the true token count,
        // no padding rows exist in the activation buffer) -- zero-filled.
        bs_fill_a<TBM, BS_BK, TBLOCK>(As, a_packed, stride_am_bytes, tm, k0, M, tid, a_row_16b_aligned);
        __syncthreads();

        // ---- per-K-tile (== per-scale-group) scale-slice preload. Once per
        // tile, NOT per (mi,ni): b_scale's row segment (one scalar per
        // (ni,lane) -- the WMMA C-fragment column is constant across a
        // lane's 8 elements) and a_scale's column slice (one scalar per
        // (mi,lane,s) -- the row varies per s). No global loads happen
        // inside the (mi,ni) fold loop below.
        float bsc[TFRAGS_N];
        #pragma unroll
        for (int ni = 0; ni < TFRAGS_N; ++ni) {
            const int gc = tn + (wave_n * TFRAGS_N + ni) * 16 + e_col;
            bsc[ni] = (gc < N) ? __half2float(b_scale_f16[(size_t) g * (size_t) N + gc]) : 0.0f;
        }
        float asc[TFRAGS_M][8];
        #pragma unroll
        for (int mi = 0; mi < TFRAGS_M; ++mi) {
            const int row0 = tm + (wave_m * TFRAGS_M + mi) * 16;
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int gr = row0 + e_rowbase + s;
                asc[mi][s] = (gr < M)
                    ? *reinterpret_cast<const float*>(
                          a_packed + (size_t) gr * (size_t) stride_am_bytes + K + g * 4)
                    : 0.0f;
            }
        }

#if defined(__gfx1201__)
        // Hoist the K-tile's WMMA operands into small register arrays ONCE
        // (TFRAGS_M/TFRAGS_N x KSTEPS fragments -- e.g. 4x2 + 4x4x2 = 8+8
        // v2i32 for the TBM=128 tile), exactly like gemm_trfeed_bench.hip's
        // trfeed_rb variant. Then process the (mi,ni) fragment grid ONE AT A
        // TIME with a single reusable 8-float WMMA accumulator `tmp`,
        // immediately folding it into the persistent `regacc` and discarding
        // it -- so the extra live state on top of `regacc` (the kernel's
        // real, unavoidable running output) is ~8 floats + the small fa/fb
        // arrays, not a second full acc[TFRAGS_M][TFRAGS_N] set. The
        // previous version kept BOTH a full `tileacc[TFRAGS_M][TFRAGS_N]`
        // AND `regacc` live across the fold, doubling the resident
        // accumulator footprint (256 VGPR + spills on the TBM=128 tile) for
        // no reason -- that was the actual "fixed per-K-tile" wall, not the
        // scale multiply itself.
        const int row_a = lane & 0xF, colhi = (lane >> 4) & 1;
        v2i32 fa[TFRAGS_M][BS_KSTEPS], fb[TFRAGS_N][BS_KSTEPS];
        #pragma unroll
        for (int kk = 0; kk < BS_KSTEPS; ++kk) {
            const int kbase = kk * 16, kt = (k0 + kbase) / 16;
            #pragma unroll
            for (int mi = 0; mi < TFRAGS_M; ++mi) {
                const int lds_row = (wave_m * TFRAGS_M + mi) * 16 + row_a;
                fa[mi][kk] = *reinterpret_cast<const v2i32*>(As + lds_row * BS_BK + kbase + colhi * 8);
            }
            #pragma unroll
            for (int ni = 0; ni < TFRAGS_N; ++ni) {
                const int nt = (tn + (wave_n * TFRAGS_N + ni) * 16) / 16;
                // N need not be a multiple of BS_BN (only of 16); guard the
                // last, partial N-tile so we never global_load_tr past the
                // packed buffer's NT tiles.
                fb[ni][kk] = (nt < NT) ? bs_tr_load8(b_shuf + bs_tile_offset(kt, nt, NT) + lane * 8)
                                       : v2i32{0, 0};
            }
        }
        #pragma unroll
        for (int mi = 0; mi < TFRAGS_M; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < TFRAGS_N; ++ni) {
                v8f32 tmp = v8f32{0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (int kk = 0; kk < BS_KSTEPS; ++kk) {
                    tmp = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa[mi][kk], fb[ni][kk], tmp);
                }
                #pragma unroll
                for (int s = 0; s < 8; ++s) {
                    regacc[mi][ni][s] += tmp[s] * asc[mi][s] * bsc[ni];
                }
            }
        }
#else
        // Non-gfx1201 device pass (e.g. gfx1030 built into the same fat
        // binary): global_load_tr_b64 / the gfx12 fp8 WMMA builtin don't
        // exist for this target. supports_op() never routes here at
        // runtime; regacc simply doesn't accumulate this tile, so this
        // stays a build-safety stub, not a silently-wrong fast path.
        (void) lane; (void) asc; (void) bsc;
#endif
        __syncthreads();   // WAR on As before the next iteration's fill
    }

    // ---- epilogue: direct fp32 store, no LDS scratch needed (register accumulator).
    // Split-K partial path writes this z-slice's [M][N] tile into partial[z].
    float * out = c;
    if (partial != nullptr) out = partial + (size_t) blockIdx.z * (size_t) M * (size_t) N;
    #pragma unroll
    for (int mi = 0; mi < TFRAGS_M; ++mi) {
        const int row0 = tm + (wave_m * TFRAGS_M + mi) * 16;
        #pragma unroll
        for (int ni = 0; ni < TFRAGS_N; ++ni) {
            const int col0 = tn + (wave_n * TFRAGS_N + ni) * 16;
            const int gc = col0 + e_col;
            if (gc >= N) continue;
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int gr = row0 + e_rowbase + s;
                if (gr < M) {
                    out[(size_t) gr * (size_t) N + gc] = regacc[mi][ni][s];
                }
            }
        }
    }

    // ---- fused split-K reduction (fused == WP_BS_FUSED_KSPLIT). Every z-WG has
    // stored its partial tile above. The last WG to arrive for this (x,y) output
    // tile reduces that tile over z in ascending order with exactly the
    // arithmetic of ksplit_reduce_kernel (sum = 0.0f; sum += partial[z][i]),
    // so the result is bit-identical to the two-launch path.
    if (fused) {
        __shared__ unsigned int bs_last;
        const unsigned int tile = (unsigned int) blockIdx.y * gridDim.x + blockIdx.x;
        __threadfence();                       // publish this thread's partial stores
        __syncthreads();
        if (threadIdx.x == 0) {
            bs_last = (atomicAdd(&bs_fused_counters[tile], 1u) == gridDim.z - 1u) ? 1u : 0u;
        }
        __syncthreads();
        if (bs_last) {
            __threadfence();                   // acquire the other z-WGs' partials
            if (threadIdx.x == 0) bs_fused_counters[tile] = 0u;   // self-reset for next launch
            const int rows = (M - tm < TBM) ? (M - tm) : TBM;
            const int cols = (N - tn < BS_BN) ? (N - tn) : BS_BN;
            const size_t total = (size_t) M * (size_t) N;
            const int nz = (int) gridDim.z;
            // Every element still sums z = 0..nz-1 in ascending order from 0.0f (bit-identical to
            // ksplit_reduce_kernel); only the element-level parallelism and the load pipelining change.
            // The finisher was latency-bound (one dependent 4-byte load per z per element).
            const bool vec4 = (((uintptr_t) c | (uintptr_t) partial) & 15u) == 0 && (N % 4) == 0;
            if (vec4) {
                const int cols4 = cols / 4;                 // N % 16 == 0 => cols % 4 == 0
                const int ng4   = rows * cols4;             // float4 groups in this tile
                for (int qb = threadIdx.x; qb < ng4; qb += TBLOCK * BS_FIN_GB) {
                    size_t off[BS_FIN_GB];
                    bool   ok[BS_FIN_GB];
                    float4 acc[BS_FIN_GB];
                    #pragma unroll
                    for (int j = 0; j < BS_FIN_GB; ++j) {
                        const int q  = qb + j * TBLOCK;
                        ok[j]        = q < ng4;
                        const int r  = ok[j] ? q / cols4 : 0;
                        const int c4 = ok[j] ? q % cols4 : 0;
                        off[j]       = (size_t) (tm + r) * (size_t) N + (size_t) (tn + 4 * c4);
                        acc[j]       = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    }
                    for (int z0 = 0; z0 < nz; z0 += BS_FIN_ZB) {
                        float4 v[BS_FIN_ZB][BS_FIN_GB];
                        #pragma unroll
                        for (int zz = 0; zz < BS_FIN_ZB; ++zz) {
                            const int z = z0 + zz;
                            #pragma unroll
                            for (int j = 0; j < BS_FIN_GB; ++j) {
                                v[zz][j] = (z < nz && ok[j])
                                    ? *reinterpret_cast<const float4 *>(partial + (size_t) z * total + off[j])
                                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            }
                        }
                        #pragma unroll
                        for (int zz = 0; zz < BS_FIN_ZB; ++zz) {
                            if (z0 + zz < nz) {
                                #pragma unroll
                                for (int j = 0; j < BS_FIN_GB; ++j) {
                                    acc[j].x += v[zz][j].x;
                                    acc[j].y += v[zz][j].y;
                                    acc[j].z += v[zz][j].z;
                                    acc[j].w += v[zz][j].w;
                                }
                            }
                        }
                    }
                    #pragma unroll
                    for (int j = 0; j < BS_FIN_GB; ++j) {
                        if (ok[j]) *reinterpret_cast<float4 *>(c + off[j]) = acc[j];
                    }
                }
            } else {
                for (int idx = threadIdx.x; idx < rows * cols; idx += TBLOCK) {
                    const size_t i = (size_t) (tm + idx / cols) * (size_t) N + (size_t) (tn + idx % cols);
                    float sum = 0.0f;
                    for (int z = 0; z < nz; ++z) sum += partial[(size_t) z * total + i];
                    c[i] = sum;
                }
            }
        }
    }
}

// Split-K reduction: one thread per (row, col); fixed ascending-z summation order
// so the result is deterministic. partial is [ksplit][M][N], c is [M][N].
__global__ void ksplit_reduce_kernel(
    const float * __restrict__ partial, float * __restrict__ c, int M, int N, int ksplit) { XGATE_SCOPE();  // GGML_HIP_XGATE
    const size_t total = (size_t) M * (size_t) N;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (size_t) gridDim.x * blockDim.x) {
        float sum = 0.0f;
        for (int z = 0; z < ksplit; ++z) sum += partial[(size_t) z * total + i];
        c[i] = sum;
    }
}

template <int TBM, int TWAVES_M>
static hipError_t launch_blockscale(
    const void* a_packed, int stride_am_bytes, const void* b_shuf, const void* b_scale_f16,
    float* c, int M, int N, int K, int ksplit, int k_per_split, float* partial, hipStream_t stream,
    bool fused = false) {
    constexpr int TWAVES = TWAVES_M * BS_WAVES_N;
    constexpr int TBLOCK = TWAVES * BS_WAVE_SIZE;
    const dim3 grid((N + BS_BN - 1) / BS_BN, (M + TBM - 1) / TBM, ksplit);
    // Caller guarantees fused => partial != nullptr, ksplit > 1, tiles <= BS_FUSED_MAX_TILES.
    gemm_ml8fp8_blockscale_kernel<TBM, TWAVES_M><<<grid, TBLOCK, 0, stream>>>(
        (const uint8_t*) a_packed, stride_am_bytes,
        (const uint8_t*) b_shuf, (const __half*) b_scale_f16,
        c, M, N, K, k_per_split, partial, fused && partial != nullptr && ksplit > 1);
    hipError_t rc = hipGetLastError();
    if (rc != hipSuccess || partial == nullptr || fused) return rc;
    const size_t total = (size_t) M * (size_t) N;
    constexpr int RTPB = 256;
    const size_t rblocks = (total + RTPB - 1) / RTPB;
    const int rgrid = (int) (rblocks > 65535u ? 65535u : rblocks);
    ksplit_reduce_kernel<<<rgrid, RTPB, 0, stream>>>(partial, c, M, N, ksplit);
    return hipGetLastError();
}


// ─────────────────────────────────────────────────────────────────────────
// Small-M (M <= 16) decode kernel. Env gate MT_ML8FP8_SMALLM (default off).
//
// One 16-row WMMA fragment covers all of M (rows >= M read as zero). A WG owns
// a 16*NF-wide N strip; its W waves split K in-WG (interleaved chunks of
// SM_U 32-wide K tiles, fixed assignment), each wave keeping NF fp32 C
// fragments. There is NO __syncthreads in the K loop: A (16 rows x 32 bytes
// per tile) and the per-group scales are read straight from global/L2 by each
// wave, and a whole chunk of loads (B via global_load_tr_b64, A, scales) is
// issued before any WMMA so SM_U tiles of bytes are in flight per wave.
// Per-group fold is identical to the TBM=32 kernel: acc += wmma * asc * bsc.
// Epilogue: waves dump accumulators to LDS, then threads sum waves 0..W-1 in
// ascending order (deterministic) and store -- no separate reduce launch.
// ─────────────────────────────────────────────────────────────────────────
constexpr int SM_U = 4;   // K tiles (of 32) issued per wave before compute

template <int W, int NF>
__global__ void __launch_bounds__(W * BS_WAVE_SIZE)
gemm_ml8fp8_smallm_kernel(
    const uint8_t * __restrict__ a_packed, int stride_am_bytes,
    const uint8_t * __restrict__ b_shuf, const __half * __restrict__ b_scale_f16,
    float * __restrict__ c, int M, int N, int K) {

    const int tn   = blockIdx.x * (16 * NF);
    const int tid  = threadIdx.x, wid = tid / BS_WAVE_SIZE, lane = tid % BS_WAVE_SIZE;
    const int e_col = lane & 0xF, e_rowbase = ((lane >> 4) & 1) * 8;
    [[maybe_unused]] const int NT = N / 16;
    [[maybe_unused]] const int KT = K / BS_BK;

    __shared__ float red[W * NF * 8 * BS_WAVE_SIZE];

    float acc[NF][8];
    #pragma unroll
    for (int ni = 0; ni < NF; ++ni)
        #pragma unroll
        for (int s = 0; s < 8; ++s) acc[ni][s] = 0.0f;

#if defined(__gfx1201__)
    const int row_a = lane & 0xF, colhi = (lane >> 4) & 1;
    for (int t0 = wid * SM_U; t0 < KT; t0 += W * SM_U) {
        v2i32 fa[SM_U][BS_KSTEPS], fb[SM_U][NF][BS_KSTEPS];
        float bsc[SM_U][NF], asc[SM_U][8];
        #pragma unroll
        for (int u = 0; u < SM_U; ++u) {
            const int t = t0 + u;
            const bool valid = t < KT;
            #pragma unroll
            for (int kk = 0; kk < BS_KSTEPS; ++kk) {
                v2i32 a = v2i32{0, 0};
                if (valid && row_a < M) {
                    const uint32_t * p = reinterpret_cast<const uint32_t *>(
                        a_packed + (size_t) row_a * (size_t) stride_am_bytes + t * BS_BK + kk * 16 + colhi * 8);
                    a = v2i32{(int) p[0], (int) p[1]};
                }
                fa[u][kk] = a;
                #pragma unroll
                for (int ni = 0; ni < NF; ++ni) {
                    const int nt = tn / 16 + ni;
                    fb[u][ni][kk] = (valid && nt < NT)
                        ? bs_tr_load8(b_shuf + bs_tile_offset(t * BS_KSTEPS + kk, nt, NT) + lane * 8)
                        : v2i32{0, 0};
                }
            }
            #pragma unroll
            for (int ni = 0; ni < NF; ++ni) {
                const int gc = tn + ni * 16 + e_col;
                bsc[u][ni] = (valid && gc < N) ? __half2float(b_scale_f16[(size_t) t * (size_t) N + gc]) : 0.0f;
            }
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int gr = e_rowbase + s;
                asc[u][s] = (valid && gr < M)
                    ? *reinterpret_cast<const float *>(
                          a_packed + (size_t) gr * (size_t) stride_am_bytes + K + t * 4)
                    : 0.0f;
            }
        }
        #pragma unroll
        for (int u = 0; u < SM_U; ++u) {
            #pragma unroll
            for (int ni = 0; ni < NF; ++ni) {
                v8f32 tmp = v8f32{0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (int kk = 0; kk < BS_KSTEPS; ++kk) {
                    tmp = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa[u][kk], fb[u][ni][kk], tmp);
                }
                #pragma unroll
                for (int s = 0; s < 8; ++s) acc[ni][s] += tmp[s] * asc[u][s] * bsc[u][ni];
            }
        }
    }
#else
    (void) wid;
#endif

    #pragma unroll
    for (int ni = 0; ni < NF; ++ni)
        #pragma unroll
        for (int s = 0; s < 8; ++s)
            red[((wid * NF + ni) * 8 + s) * BS_WAVE_SIZE + lane] = acc[ni][s];
    __syncthreads();

    for (int i = tid; i < NF * 8 * BS_WAVE_SIZE; i += W * BS_WAVE_SIZE) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < W; ++w) sum += red[w * NF * 8 * BS_WAVE_SIZE + i];
        const int l = i & 31, s = (i >> 5) & 7, ni = i >> 8;
        const int row = ((l >> 4) & 1) * 8 + s;
        const int col = tn + ni * 16 + (l & 0xF);
        if (row < M && col < N) c[(size_t) row * (size_t) N + col] = sum;
    }
}

template <int W, int NF>
static hipError_t launch_smallm(
    const void* a_packed, int stride_am_bytes, const void* b_shuf, const void* b_scale_f16,
    float* c, int M, int N, int K, hipStream_t stream) {
    const dim3 grid((N + 16 * NF - 1) / (16 * NF));
    gemm_ml8fp8_smallm_kernel<W, NF><<<grid, W * BS_WAVE_SIZE, 0, stream>>>(
        (const uint8_t*) a_packed, stride_am_bytes,
        (const uint8_t*) b_shuf, (const __half*) b_scale_f16, c, M, N, K);
    return hipGetLastError();
}

// Env MT_ML8FP8_SMALLM: "1" routes M<=16 to the kernel above; read once; default off.
static bool ml8fp8_smallm_enabled() {
    static const bool enabled = [] {
        const char * e = std::getenv("MT_ML8FP8_SMALLM");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return enabled;
}

// Always runs the small-M kernel (M <= 16), ignoring the env gate (harness entry).
extern "C" hipError_t rdna4_gemm_ml8fp8_blockscale_smallm(
    const void* a_packed, int stride_am_bytes,
    const void* b_shuf, const void* b_scale_f16,
    float* c, int M, int N, int K, hipStream_t stream) {
    if (M <= 0 || M > 16 || N <= 0 || K <= 0 || (K % 32) != 0 || (N % 16) != 0) {
        return hipErrorInvalidValue;
    }
    // Pick N strip / waves so the grid has >= ~128 WGs where N allows it.
    if (N >= 4096) return launch_smallm<8, 2>(a_packed, stride_am_bytes, b_shuf, b_scale_f16, c, M, N, K, stream);
    if (N > 1024)  return launch_smallm<8, 1>(a_packed, stride_am_bytes, b_shuf, b_scale_f16, c, M, N, K, stream);
    return launch_smallm<16, 1>(a_packed, stride_am_bytes, b_shuf, b_scale_f16, c, M, N, K, stream);
}

// Decode split-K (M<=32 only). Env MT_ML8FP8_DECODE_SPLITK: "0" disables; read once.
static bool ml8fp8_decode_splitk_enabled() {
    static const bool enabled = [] {
        const char * e = std::getenv("MT_ML8FP8_DECODE_SPLITK");
        return !(e != nullptr && e[0] == '0' && e[1] == '\0');
    }();
    return enabled;
}

// Positive integer env knob, read once; falls back to def on unset/invalid.
static int ml8fp8_env_pos_int(const char * name, int def) {
    const char * e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') return def;
    char * end = nullptr;
    const long v = std::strtol(e, &end, 10);
    if (end == e || *end != '\0' || v < 1 || v > (1L << 20)) return def;
    return (int) v;
}
// MT_ML8FP8_DECODE_SPLITK_TARGET: target workgroup count for the decode split (default 128).
static int ml8fp8_decode_splitk_target() {
    static const int v = ml8fp8_env_pos_int("MT_ML8FP8_DECODE_SPLITK_TARGET", 128);
    return v;
}
// MT_ML8FP8_DECODE_SPLITK_MINKT: minimum k-tiles per split (default 4).
static int ml8fp8_decode_splitk_minkt() {
    static const int v = ml8fp8_env_pos_int("MT_ML8FP8_DECODE_SPLITK_MINKT", 4);
    return v;
}

struct MlSplitPlan { int ksplit; int k_per_split; };

// Split rule (M<=32 only, N-blocks < 128): aim for ~target workgroups on the
// 64-CU R9700. ks = min(ceil(target / blocks_n), floor(n_ktiles / minkt)), so
// every split gets >= minkt k-tiles (the last one may be shorter when n_ktiles
// is not a multiple of the per-split tile count). ksplit==1 (k_per_split==K)
// when no split applies. The scratch size below is derived from this same plan.
static MlSplitPlan ml8fp8_decode_split_plan(int M, int N, int K) {
    MlSplitPlan p{1, K};
    if (M <= 0 || M > 32 || !ml8fp8_decode_splitk_enabled()) return p;
    const int blocks_n = (N + BS_BN - 1) / BS_BN;
    const int n_ktiles = K / BS_BK;
    if (blocks_n >= 128 || n_ktiles <= 0) return p;
    const int target = ml8fp8_decode_splitk_target();
    const int minkt  = ml8fp8_decode_splitk_minkt();
    int ks = (target + blocks_n - 1) / blocks_n;
    const int ks_cap = n_ktiles / minkt;
    if (ks > ks_cap) ks = ks_cap;
    if (ks <= 1) return p;
    const int kps = ((n_ktiles + ks - 1) / ks) * BS_BK;
    const int ksplit = (K + kps - 1) / kps;
    if (ksplit <= 1) return p;
    p.ksplit = ksplit;
    p.k_per_split = kps;
    return p;
}

extern "C" size_t rdna4_gemm_ml8fp8_blockscale_scratch_bytes(int M, int N, int K) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % 32) != 0 || (N % 16) != 0) return 0;
    if (M <= 16 && ml8fp8_smallm_enabled()) return 0;   // small-M kernel needs no scratch
    const MlSplitPlan p = ml8fp8_decode_split_plan(M, N, K);
    if (p.ksplit <= 1) return 0;
    return (size_t) p.ksplit * (size_t) M * (size_t) N * sizeof(float);
}

// WP_BS_FUSED_KSPLIT=1 folds the decode split-K reduce into the GEMM launch
// (one launch instead of two). Default off; read once.
static bool ml8fp8_fused_ksplit_enabled() {
    static const bool enabled = [] {
        const char * e = std::getenv("WP_BS_FUSED_KSPLIT");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return enabled;
}

extern "C" hipError_t rdna4_gemm_ml8fp8_blockscale_ex(
    const void* a_packed, int stride_am_bytes,
    const void* b_shuf, const void* b_scale_f16,
    float* c, int M, int N, int K, void* scratch, size_t scratch_bytes, hipStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % 32) != 0 || (N % 16) != 0) {
        return hipErrorInvalidValue;
    }
    // BM=32/TWAVES_M=1 for decode/speculative-verify batches (M<=32); BM=128/
    // TWAVES_M=2 (the Phase-1 trfeed winner's tile) otherwise. Both are exact
    // for every M via the A-load/C-store masking above -- this is a throughput
    // choice (small-M occupancy), not a correctness one.
    if (M <= 16 && ml8fp8_smallm_enabled()) {
        return rdna4_gemm_ml8fp8_blockscale_smallm(a_packed, stride_am_bytes, b_shuf, b_scale_f16,
                                                   c, M, N, K, stream);
    }
    if (M <= 32) {
        const MlSplitPlan p = ml8fp8_decode_split_plan(M, N, K);
        if (p.ksplit > 1 && scratch != nullptr &&
            scratch_bytes >= (size_t) p.ksplit * (size_t) M * (size_t) N * sizeof(float)) {
            const int tiles = ((N + BS_BN - 1) / BS_BN) * ((M + 32 - 1) / 32);
            const bool fused = ml8fp8_fused_ksplit_enabled() && tiles <= BS_FUSED_MAX_TILES;
            return launch_blockscale<32, 1>(a_packed, stride_am_bytes, b_shuf, b_scale_f16, c, M, N, K,
                                            p.ksplit, p.k_per_split, (float*) scratch, stream, fused);
        }
        return launch_blockscale<32, 1>(a_packed, stride_am_bytes, b_shuf, b_scale_f16, c, M, N, K,
                                        1, K, nullptr, stream);
    }
    return launch_blockscale<128, 2>(a_packed, stride_am_bytes, b_shuf, b_scale_f16, c, M, N, K,
                                     1, K, nullptr, stream);
}

extern "C" hipError_t rdna4_gemm_ml8fp8_blockscale(
    const void* a_packed, int stride_am_bytes,
    const void* b_shuf, const void* b_scale_f16,
    float* c, int M, int N, int K, hipStream_t stream) {
    return rdna4_gemm_ml8fp8_blockscale_ex(a_packed, stride_am_bytes, b_shuf, b_scale_f16,
                                           c, M, N, K, nullptr, 0, stream);
}

// ─────────────────────────────────────────────────────────────────────────
// GGML_TYPE_FP8_B128 block-scale GEMM (G=128 scale groups, "round 2").
//
// RDNA shares the WMMA and VALU issue port; folding every 32 K (the ML8_FP8
// kernel above, 8 WMMA/wave between scale multiplies) pays ~150% VALU
// overhead on top of the WMMAs themselves -- measured 34-37 TF vs trfeed's
// 131 TF. Folding every 128 K (32 WMMA/wave between scale multiplies, this
// kernel) cuts the per-WMMA VALU overhead to ~1/6th. FP8_B128's on-disk
// block width IS 128, so this reuses the SAME weight layout
// (FP8_B128_LAYOUT_RDNA4, ml8.cu) and the SAME activation format
// (GGML_OP_FP8_QUANT_ROT's G=128 default output) -- no new on-disk format.
//
// Because the block's N-tile is BN=128 == FP8_B128's own scale-tile width,
// b_scale is now literally ONE fp32 scalar per (block, K-group) shared by
// EVERY fragment in the block -- not a per-column slice like the G=32
// kernel needed. a_scale is still one fp32 per row per K-group (unavoidable:
// rows differ per WMMA C-fragment element), preloaded once per K-group and
// reused across all N sub-fragments, same as before.
//
// Tile/fold structure per 128-wide K-group: stage the FULL 128-wide A slice
// for the block's BM rows in LDS in one bs_fill_a call (BM x 128 bytes: 16KB
// at BM=128), then process the (ni, mi) fragment grid with B hoisted PER ni
// (v2i32 fb[4 sub-tiles][2 k-steps] = 8 v2i32, reused across every mi in the
// block, discarded once the next ni starts) and A read fresh from LDS per
// WMMA step (LDS reads are cheap, unlike B's global_load_tr) -- exactly the
// "hoist fb per ni, loop mi inner" fallback shape for when hoisting the
// WHOLE ni x mi grid's B operands doesn't fit under 256 VGPR.
constexpr int BS_G128           = 128;                 // FP8_B128 scale-group width
constexpr int BS_KT_PER_GROUP   = BS_G128 / BS_BK;      // 4 (32-wide sub-tiles per 128-group)

template <int TBM, int TWAVES_M>
__global__ void __launch_bounds__(TWAVES_M * BS_WAVES_N * BS_WAVE_SIZE)
gemm_fp8b128_blockscale_kernel(
    const uint8_t * __restrict__ a_packed, int stride_am_bytes,
    const uint8_t * __restrict__ b_shuf, const float * __restrict__ b_scale_f32,
    float * __restrict__ c, int M, int N, int K) {

    constexpr int TWAVES   = TWAVES_M * BS_WAVES_N;
    constexpr int TBLOCK   = TWAVES * BS_WAVE_SIZE;
    constexpr int TFRAGS_M = (TBM / TWAVES_M) / 16;
    constexpr int TFRAGS_N = (BS_BN / BS_WAVES_N) / 16;

    const int tm = blockIdx.y * TBM;
    const int tn = blockIdx.x * BS_BN;
    const int n_tiles = N / BS_BN;              // == N/128; caller asserts N%128==0
    [[maybe_unused]] const int NT = N / 16;
    const int n_tile = blockIdx.x;              // this block's fixed FP8_B128 scale-tile index

    __shared__ uint8_t As[TBM * BS_G128];       // row-major [TBM][128], 16 KiB at TBM=128

    const int tid = threadIdx.x, wid = tid / BS_WAVE_SIZE;
    const int wave_m = wid / BS_WAVES_N, wave_n = wid % BS_WAVES_N, lane = tid % BS_WAVE_SIZE;
    const int e_col = lane & 0xF, e_rowbase = ((lane >> 4) & 1) * 8;

    float regacc[TFRAGS_M][TFRAGS_N][8];
    #pragma unroll
    for (int mi = 0; mi < TFRAGS_M; ++mi)
        #pragma unroll
        for (int ni = 0; ni < TFRAGS_N; ++ni)
            #pragma unroll
            for (int s = 0; s < 8; ++s) regacc[mi][ni][s] = 0.0f;

    // See bs_fill_a: stride is always %4==0 (K%128==0 here) but only
    // sometimes %16==0 (e.g. K=4224/1920/12416 -> stride=4356/1980/12804,
    // none %16==0) -- real FP8_B128 K-split shapes hit this, so the dword
    // fallback (never scalar-byte) matters here too, not just in theory.
    const bool a_row_16b_aligned = (stride_am_bytes % 16) == 0;

    for (int kg = 0; kg < K; kg += BS_G128) {
        const int kb = kg / BS_G128;   // FP8_B128 scale-group index

        bs_fill_a<TBM, BS_G128, TBLOCK>(As, a_packed, stride_am_bytes, tm, kg, M, tid, a_row_16b_aligned);
        __syncthreads();

        // One scalar per (block, K-group) -- the whole 128-wide N tile this
        // block owns shares one FP8_B128 weight scale by construction
        // (N%128==0 asserted at dispatch, so BN==128 IS the scale tile).
        const float bsc = b_scale_f32[(size_t) kb * (size_t) n_tiles + (size_t) n_tile];

        // a_scale: one fp32 per row per 128-K group, preloaded once per
        // K-group and reused across every ni sub-fragment below.
        float asc[TFRAGS_M][8];
        #pragma unroll
        for (int mi = 0; mi < TFRAGS_M; ++mi) {
            const int row0 = tm + (wave_m * TFRAGS_M + mi) * 16;
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int gr = row0 + e_rowbase + s;
                asc[mi][s] = (gr < M)
                    ? *reinterpret_cast<const float*>(
                          a_packed + (size_t) gr * (size_t) stride_am_bytes + K + kb * 4)
                    : 0.0f;
            }
        }

#if defined(__gfx1201__)
        const int row_a = lane & 0xF, colhi = (lane >> 4) & 1;
        #pragma unroll
        for (int ni = 0; ni < TFRAGS_N; ++ni) {
            const int nt = (tn + (wave_n * TFRAGS_N + ni) * 16) / 16;
            v2i32 fb[BS_KT_PER_GROUP][BS_KSTEPS];   // 4x2 = 8 v2i32, live only for this ni
            #pragma unroll
            for (int kt = 0; kt < BS_KT_PER_GROUP; ++kt) {
                #pragma unroll
                for (int kk = 0; kk < BS_KSTEPS; ++kk) {
                    const int kt_glob = kg / 16 + kt * BS_KSTEPS + kk;   // absolute 16-wide tile idx
                    fb[kt][kk] = (nt < NT) ? bs_tr_load8(b_shuf + bs_tile_offset(kt_glob, nt, NT) + lane * 8)
                                           : v2i32{0, 0};
                }
            }
            #pragma unroll
            for (int mi = 0; mi < TFRAGS_M; ++mi) {
                v8f32 tmp = v8f32{0, 0, 0, 0, 0, 0, 0, 0};
                const int lds_row = (wave_m * TFRAGS_M + mi) * 16 + row_a;
                #pragma unroll
                for (int kt = 0; kt < BS_KT_PER_GROUP; ++kt) {
                    #pragma unroll
                    for (int kk = 0; kk < BS_KSTEPS; ++kk) {
                        const int kbase = kt * BS_BK + kk * 16;
                        const v2i32 fa = *reinterpret_cast<const v2i32*>(
                            As + lds_row * BS_G128 + kbase + colhi * 8);
                        tmp = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa, fb[kt][kk], tmp);
                    }
                }
                #pragma unroll
                for (int s = 0; s < 8; ++s) {
                    regacc[mi][ni][s] += tmp[s] * asc[mi][s] * bsc;
                }
            }
        }
#else
        (void) lane; (void) asc; (void) bsc;
#endif
        __syncthreads();   // WAR on As before the next iteration's fill
    }

    // ---- epilogue: direct fp32 store (identical shape to the ML8_FP8 kernel).
    #pragma unroll
    for (int mi = 0; mi < TFRAGS_M; ++mi) {
        const int row0 = tm + (wave_m * TFRAGS_M + mi) * 16;
        #pragma unroll
        for (int ni = 0; ni < TFRAGS_N; ++ni) {
            const int col0 = tn + (wave_n * TFRAGS_N + ni) * 16;
            const int gc = col0 + e_col;
            if (gc >= N) continue;
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int gr = row0 + e_rowbase + s;
                if (gr < M) {
                    c[(size_t) gr * (size_t) N + gc] = regacc[mi][ni][s];
                }
            }
        }
    }
}

template <int TBM, int TWAVES_M>
static hipError_t launch_fp8b128_blockscale(
    const void* a_packed, int stride_am_bytes, const void* b_shuf, const float* b_scale_f32,
    float* c, int M, int N, int K, hipStream_t stream) {
    constexpr int TWAVES = TWAVES_M * BS_WAVES_N;
    constexpr int TBLOCK = TWAVES * BS_WAVE_SIZE;
    const dim3 grid((N + BS_BN - 1) / BS_BN, (M + TBM - 1) / TBM);
    gemm_fp8b128_blockscale_kernel<TBM, TWAVES_M><<<grid, TBLOCK, 0, stream>>>(
        (const uint8_t*) a_packed, stride_am_bytes,
        (const uint8_t*) b_shuf, b_scale_f32,
        c, M, N, K);
    return hipGetLastError();
}

// Tile selection is purely a function of M (any M in [1, 4096+], including
// M=1..40 decode/speculative-verify batches and a prompt's ragged last
// ubatch) -- see rdna4_gemm_ml8fp8_blockscale's comment, identical reasoning.
extern "C" hipError_t rdna4_gemm_fp8b128_blockscale(
    const void* a_packed, int stride_am_bytes,
    const void* b_shuf, const float* b_scale_f32,
    float* c, int M, int N, int K, hipStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0 || (K % 128) != 0 || (N % 128) != 0) {
        return hipErrorInvalidValue;
    }
    if (M <= 32) {
        return launch_fp8b128_blockscale<32, 1>(a_packed, stride_am_bytes, b_shuf, b_scale_f32, c, M, N, K, stream);
    }
    return launch_fp8b128_blockscale<128, 2>(a_packed, stride_am_bytes, b_shuf, b_scale_f32, c, M, N, K, stream);
}
