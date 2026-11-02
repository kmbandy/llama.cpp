// gemm_ml83_decode.hip - ml8-3 (3 bpw) decode-band GEMM for gfx1201.
//
// Structure follows gemm_ml84_decode_v2.hip: 16-row M-tiles (DTM=1..4 covers
// M<=64) and 16-wide N-tiles per wave, with the K range split across waves.
//
// Block = 8 waves (256 threads). With KW K-splits per block (KW = 1, 2 or 4),
// wave w = (kw, nwv): kw = w / DWN is the K-split and nwv = w % DWN the N-tile,
// DWN = 8 / KW. Each K-split walks its own contiguous range of K-slabs and
// stages its own A slab in LDS. At the end the 8 wave accumulators go to LDS
// and each output is summed over the KW splits in fixed order, then scaled by
// a_scale. There are no global partials, counters or scratch, and the result
// does not depend on scheduling.
//
// Weight stream: 3 bits per element. Per (group, tile, lane) one 8-byte lo
// load and one 4-byte hi load, so 12 bytes per 32 elements.
//
// Fragment: WMMA 16x16x16 fp8 (w32). Lane L holds column (L&15) and K elements
// 8*(L>>4) + i, i = 0..7, for both A and B.
//
// 3-bit unpack: per 4 elements the index bytes idx_j = lo2_j | hi_j << 2 are
// built with three multiplies. Each multiply places its bits at distinct
// positions (no carries), and a mask keeps only the target bits. Two
// __builtin_amdgcn_perm gathers then pick the e4m3 bytes out of the 8-entry
// group LUT (selector values 0..7 index its 8 bytes; selector bit 3 stays 0).
//
// Tuning (env, read once per process; defaults in ml83_env_tune):
//   MT_ML8_3_DECODE_KW    K-splits per block: 1, 2 or 4 (0 = fill law)
//   MT_ML8_3_DECODE_NT    1 = nontemporal weight loads (default 1)
//   MT_ML8_3_DECODE_DBK   K-slab width 64 or 128 (default 128 when K%128==0)
//   MT_ML8_3_DECODE_FILL  fill-law block target (0 = 110 at M<=24, 78 above)
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <cstdlib>
#include "gemm_ml83_decode.h"

typedef int v2i32 __attribute__((ext_vector_type(2)));
typedef unsigned v2u32 __attribute__((ext_vector_type(2)));
typedef float v8f32 __attribute__((ext_vector_type(8)));

static constexpr int ML83_PAD = 16;        // LDS row pad: keeps every int4 stage store 16-byte aligned
static constexpr int ML83_WAVES = 8;       // waves per block (256 threads)
static constexpr int ML83_MAX_G = 2;       // groups per launch (1 = single, 2 = pair)

// Per-group operands. Group gi uses B_lo[gi], B_hi[gi], lut[gi], b_scale_g[gi]
// and writes C[gi] (row stride N). A and a_scale are shared by all groups.
struct ml83_grp {
    const uint8_t* B_lo[ML83_MAX_G];
    const uint8_t* B_hi[ML83_MAX_G];
    const uint8_t* lut[ML83_MAX_G];
    const float* b_scale_g[ML83_MAX_G];
    float* C[ML83_MAX_G];
};

#if defined(__gfx1201__) || !defined(__HIP_DEVICE_COMPILE__)

// 3-bit index bytes for 4 consecutive elements.
// lo8: element j's 2-bit field at bits 2j..2j+1 (bits 0..7 used).
// h4 : element j's hi bit at bit j (bits 0..3 used).
// Returns byte j = lo2_j | hi_j << 2, bit 3 of every byte clear.
__device__ __forceinline__ uint32_t ml83_idx4(uint32_t lo8, uint32_t h4) {
    // Pairs 0 and 2 go to bytes 0 and 2 (shifts 0 and 12). The term positions
    // of this product are all distinct, so the sum is a bit union.
    const uint32_t spA = __umul24(lo8 & 0x33u, 0x1001u);
    // Pairs 1 and 3 go to bytes 1 and 3 (shifts 6 and 18).
    const uint32_t spB = __umul24(lo8 & 0xCCu, 0x40040u);
    // Hi bit j goes to bit 8j+2. Terms i+7j+2 are distinct, so no carries.
    const uint32_t spH = __umul24(h4 & 0xFu, 0x810204u);
    return ((spA | spB) & 0x03030303u) | (spH & 0x04040404u);
}

// One K-step (8 K elements per lane): the 8 e4m3 bytes of the B fragment.
// L0/L1 are the group LUT's bytes 0..3 and 4..7 (sel 0..3 -> L0, 4..7 -> L1).
__device__ __forceinline__ v2i32 ml83_expand(uint32_t lo16, uint32_t hi8, uint32_t L0, uint32_t L1) {
    const uint32_t x = ml83_idx4(lo16 & 0xFFu, hi8 & 0xFu);                 // elements 0..3
    const uint32_t y = ml83_idx4((lo16 >> 8) & 0xFFu, (hi8 >> 4) & 0xFu);   // elements 4..7
    return v2i32{(int) __builtin_amdgcn_perm(L1, L0, x), (int) __builtin_amdgcn_perm(L1, L0, y)};
}

// grid: (ceil(N/(16*DWN)), G, 1). block: 256 threads. DWN = 8 / KW.
// GPS = K-groups per LDS slab (1 or 2), BK = 64*GPS. DTM = 16-row M-tiles.
template <int GPS, int DTM, int KW, bool NT>
__global__ __launch_bounds__(ML83_WAVES * 32) void ml83_decode_kernel(
    const uint8_t* __restrict__ A, const ml83_grp grp, const float* __restrict__ a_scale,
    int M, int N, int K) {
    constexpr int DWN = ML83_WAVES / KW;        // N-tiles per block
    constexpr int TB = DWN * 32;                // threads per K-split (stage one A slab)
    constexpr int BK = GPS * 64;
    constexpr int ASTRIDE = BK + ML83_PAD;
    constexpr int ABUF = DTM * 16 * ASTRIDE;    // one K-split's A slab in LDS
    constexpr int ATOTAL = DTM * 16 * BK;
    constexpr int NCH = (ATOTAL + TB * 16 - 1) / (TB * 16);
    constexpr int SM_A = KW * ABUF;
    constexpr int SM_R = ML83_WAVES * DTM * 8 * 32 * (int) sizeof(float);   // wave accumulators
    constexpr int SMEM = SM_A > SM_R ? SM_A : SM_R;
    static_assert(SMEM <= 65536, "ml83 decode: LDS over 64 KB");
    // A slabs first, then (after the last K loop) the accumulator exchange reuses the buffer.
    __shared__ __attribute__((aligned(16))) uint8_t smem[SMEM];

    const int gi = blockIdx.y;
    const uint8_t* __restrict__ B_lo = grp.B_lo[gi];
    const uint8_t* __restrict__ B_hi = grp.B_hi[gi];
    const uint8_t* __restrict__ lut = grp.lut[gi];
    const float* __restrict__ b_scale_g = grp.b_scale_g[gi];

    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int kw = wave / DWN, nwv = wave % DWN;
    const int tg = tid - kw * TB;               // thread index within its K-split
    const int n0 = blockIdx.x * DWN * 16;
    const int NT_tiles = N / 16;
    const int nt = n0 / 16 + nwv;               // this wave's 16-column tile
    const bool valid = nt < NT_tiles;
    const int ntc = valid ? nt : 0;             // address-safe tile index
    const int ncol = n0 + nwv * 16 + (lane & 15);
    const int ncolc = valid ? ncol : 0;

    const int slabs = (K / 64) / GPS;
    const int spb = (slabs + KW - 1) / KW;      // slabs per K-split (last split may be short)
    const int s_lo = kw * spb;
    const int s_hi = min(slabs, s_lo + spb);
    uint8_t* sAk = smem + kw * ABUF;
    const int row_a = lane & 15, colhi = (lane >> 4) & 1;

    v8f32 acc[DTM];
    #pragma unroll
    for (int mi = 0; mi < DTM; ++mi) acc[mi] = v8f32{0, 0, 0, 0, 0, 0, 0, 0};

    for (int it = 0; it < spb; ++it) {
        const int s = s_lo + it;
        const bool act = s < s_hi;
        v2u32 lo[GPS], lt[GPS];
        uint32_t hi[GPS];
        float sc[GPS];
        int4 a[NCH];
        if (act) {
            // Weight registers for this slab: GPS groups x (lo 8 B, hi 4 B, LUT 8 B, scale).
            #pragma unroll
            for (int gl = 0; gl < GPS; ++gl) {
                const int g = s * GPS + gl;
                const size_t tile = (size_t) g * NT_tiles + ntc;
                const uint8_t* pl = B_lo + (tile * 32 + lane) * 8;
                const uint8_t* ph = B_hi + (tile * 32 + lane) * 4;
                if (NT) {
                    lo[gl] = __builtin_nontemporal_load(reinterpret_cast<const v2u32*>(pl));
                    hi[gl] = __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(ph));
                } else {
                    lo[gl] = *reinterpret_cast<const v2u32*>(pl);
                    hi[gl] = *reinterpret_cast<const uint32_t*>(ph);
                }
                const uint32_t* pt = reinterpret_cast<const uint32_t*>(lut + (size_t) g * 8);
                lt[gl] = v2u32{pt[0], pt[1]};
                sc[gl] = b_scale_g[(size_t) g * N + ncolc];
            }
            // A slab: global -> registers, staged by this K-split's threads. Rows >= M are
            // zero-filled and never read from memory.
            const int k0 = s * BK;
            #pragma unroll
            for (int c = 0; c < NCH; ++c) {
                const int idx = c * TB * 16 + tg * 16;
                a[c] = int4{0, 0, 0, 0};
                if (idx < ATOTAL) {
                    const int r = idx / BK, cc = idx % BK;
                    if (r < M) a[c] = *reinterpret_cast<const int4*>(A + (size_t) r * K + k0 + cc);
                }
            }
            #pragma unroll
            for (int c = 0; c < NCH; ++c) {
                const int idx = c * TB * 16 + tg * 16;
                if (idx < ATOTAL) {
                    const int r = idx / BK, cc = idx % BK;
                    *reinterpret_cast<int4*>(&sAk[r * ASTRIDE + cc]) = a[c];
                }
            }
        }
        __syncthreads();

        if (act && valid) {
            #pragma unroll
            for (int gl = 0; gl < GPS; ++gl) {
                v8f32 accg[DTM];
                #pragma unroll
                for (int mi = 0; mi < DTM; ++mi) accg[mi] = v8f32{0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (int step = 0; step < 4; ++step) {
                    const uint32_t wd = (step < 2) ? lo[gl][0] : lo[gl][1];
                    const uint32_t lo16 = (step & 1) ? (wd >> 16) : (wd & 0xffffu);
                    const uint32_t hi8 = (hi[gl] >> (8 * step)) & 0xffu;
                    const v2i32 fb = ml83_expand(lo16, hi8, lt[gl][0], lt[gl][1]);
                    #pragma unroll
                    for (int mi = 0; mi < DTM; ++mi) {
                        const v2i32 fa = *reinterpret_cast<const v2i32*>(
                            &sAk[(mi * 16 + row_a) * ASTRIDE + gl * 64 + step * 16 + colhi * 8]);
                        accg[mi] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa, fb, accg[mi]);
                    }
                }
                // Per-(group, column) scale fold, as in gemm_ml84_decode_v2.
                #pragma unroll
                for (int mi = 0; mi < DTM; ++mi) acc[mi] = acc[mi] + sc[gl] * accg[mi];
            }
        }
        __syncthreads();   // LDS reuse barrier
    }

    // Accumulator exchange through LDS (the A slabs are dead after the last barrier).
    float* red = reinterpret_cast<float*>(smem);
    #pragma unroll
    for (int mi = 0; mi < DTM; ++mi) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) red[((wave * DTM + mi) * 8 + e) * 32 + lane] = acc[mi][e];
    }
    __syncthreads();

    // Output (m, c): c is a column of this block's DWN*16 columns. Sum the KW splits
    // in fixed order, then scale by a_scale[m] (a per-row factor, so it commutes).
    const int ncols = DWN * 16;
    for (int p = tid; p < M * ncols; p += ML83_WAVES * 32) {
        const int m = p / ncols, c = p % ncols;
        const int n = n0 + c;
        if (n < N) {
            const int wn = c / 16, cl = c % 16;
            const int mi = m / 16, mr = m % 16, rh = mr / 8, e = mr % 8;
            const int ls = rh * 16 + cl;
            float sum = 0.f;
            for (int k = 0; k < KW; ++k) sum += red[(((k * DWN + wn) * DTM + mi) * 8 + e) * 32 + ls];
            grp.C[gi][(size_t) m * N + n] = a_scale[m] * sum;
        }
    }
}

#else
template <int GPS, int DTM, int KW, bool NT>
__global__ void ml83_decode_kernel(
    const uint8_t* __restrict__ A, const ml83_grp grp, const float* __restrict__ a_scale,
    int M, int N, int K);
#endif

// ---------------------------------------------------------------------------
// Tuning and dispatch.
// ---------------------------------------------------------------------------
namespace {
struct ml83_tune {
    int kw, nt, dbk, fill;
};

int ml83_env_int(const char* name, int def) {
    const char* e = std::getenv(name);
    return (e && *e) ? std::atoi(e) : def;
}

const ml83_tune& ml83_env_tune() {
    static const ml83_tune t = [] {
        ml83_tune r = {};
        r.kw = ml83_env_int("MT_ML8_3_DECODE_KW", 0);
        r.nt = ml83_env_int("MT_ML8_3_DECODE_NT", 1);
        r.dbk = ml83_env_int("MT_ML8_3_DECODE_DBK", 128);
        r.fill = ml83_env_int("MT_ML8_3_DECODE_FILL", 0);
        return r;
    }();
    return t;
}
}  // namespace

// Measured default (RX 9070 XT, DBK=128, bench/gemm_ml83_decode_test sweep of the Qwen3.8-27B
// ML8_3 shapes plus the 5120-class bench shapes): best forced KW per output width N, per M band.
// Bands: small M<=16, mid 17..40, large 41..64. KW 4 / 2 / 1 as in the table; DBK=64 never won.
// Keyed on N only (K was 5120, 6144 or 17408 for the measured N=5120 rows, and 5120 otherwise).
// N not listed -> 0 -> the fill law below.
struct ml83_kw_row {
    int N;
    int kw[3];   // [small, mid, large]
};
static const ml83_kw_row ml83_kw_table[] = {
    {1024,   {4, 4, 4}},
    {5120,   {4, 4, 4}},
    {6144,   {4, 4, 2}},
    {10240,  {2, 2, 2}},
    {12288,  {2, 2, 2}},
    {17408,  {1, 2, 2}},
    {248320, {4, 1, 1}},   // lm_head
};

static int ml83_table_kw(int N, int M) {
    const int band = M <= 16 ? 0 : (M <= 40 ? 1 : 2);
    for (const ml83_kw_row& row : ml83_kw_table) {
        if (row.N == N) return row.kw[band];
    }
    return 0;
}

// K-splits per block. Forced (MT_ML8_3_DECODE_KW or n_splits) wins. Then, unless
// MT_ML8_3_DECODE_FILL is set, the measured table above. Otherwise the fill law: the
// narrowest split count whose block count reaches the target (110 at M<=24, else
// 78), else 4. Clamped to {1,2,4} and to the number of K-slabs.
static int ml83_pick_kw(int N, int M, int n_splits, const ml83_tune& t, int slabs) {
    int kw = t.kw > 0 ? t.kw : n_splits;
    if (kw <= 0 && t.fill <= 0) {
        kw = ml83_table_kw(N, M);
    }
    if (kw <= 0) {
        const int fill = t.fill > 0 ? t.fill : ((M <= 24) ? 110 : 78);
        const int NT = N / 16;
        kw = 4;
        for (int k = 1; k < 4; k <<= 1) {
            const int dwn = ML83_WAVES / k;
            if ((NT + dwn - 1) / dwn >= fill) { kw = k; break; }
        }
    }
    kw = kw >= 4 ? 4 : (kw >= 2 ? 2 : 1);
    while (kw > 1 && kw > slabs) kw >>= 1;
    return kw;
}

template <int GPS, int KW, bool NT>
static void ml83_run(int dtm, dim3 grid, hipStream_t stream, const uint8_t* A, const ml83_grp& grp,
                     const float* a_scale, int M, int N, int K) {
    const dim3 block(ML83_WAVES * 32);
#define ML83_K(DTM_) \
    ml83_decode_kernel<GPS, DTM_, KW, NT><<<grid, block, 0, stream>>>(A, grp, a_scale, M, N, K)
    if (dtm == 1)      { ML83_K(1); }
    else if (dtm == 2) { ML83_K(2); }
    else if (dtm == 3) { ML83_K(3); }
    else               { ML83_K(4); }
#undef ML83_K
}

static void ml83_dispatch(int gps, int kw, bool nt, int dtm, dim3 grid, hipStream_t stream, const uint8_t* A,
                          const ml83_grp& grp, const float* a_scale, int M, int N, int K) {
#define ML83_RUN(GPS_, KW_, NT_) ml83_run<GPS_, KW_, NT_>(dtm, grid, stream, A, grp, a_scale, M, N, K)
#define ML83_BY_NT(GPS_, KW_) \
    do { if (nt) { ML83_RUN(GPS_, KW_, true); } else { ML83_RUN(GPS_, KW_, false); } } while (0)
#define ML83_BY_KW(GPS_) \
    do { \
        if (kw == 4)      { ML83_BY_NT(GPS_, 4); } \
        else if (kw == 2) { ML83_BY_NT(GPS_, 2); } \
        else              { ML83_BY_NT(GPS_, 1); } \
    } while (0)
    if (gps == 2) { ML83_BY_KW(2); } else { ML83_BY_KW(1); }
#undef ML83_BY_KW
#undef ML83_BY_NT
#undef ML83_RUN
}

// Shared launch for the single (G=1) and pair (G=2) entry points. Each group is a
// separate block column (grid.y) with the same K-split, so each group's output is
// identical to a single launch of that group.
static bool ml83_launch(int G, int M, const void* A, const ml83_grp& grp, const float* a_scale, int M_pad,
                        int N, int K, int n_splits, hipStream_t stream) {
    if (G < 1 || G > ML83_MAX_G) return false;
    if (M < 1 || M > 64) return false;
    if (!A || !a_scale) return false;
    if (M_pad < M) return false;
    if (N <= 0 || (N % 16) != 0) return false;
    if (K <= 0 || (K % 64) != 0) return false;
    for (int g = 0; g < G; ++g) {
        if (!grp.B_lo[g] || !grp.B_hi[g] || !grp.lut[g] || !grp.b_scale_g[g] || !grp.C[g]) return false;
    }

    const ml83_tune& t = ml83_env_tune();
    int gps = 1;   // K-groups per slab
    if (t.dbk >= 128 && K % 128 == 0) gps = 2;
    const int slabs = (K / 64) / gps;
    const int kw = ml83_pick_kw(N, M, n_splits, t, slabs);
    const int dwn = ML83_WAVES / kw;
    const int nblk = (N / 16 + dwn - 1) / dwn;
    const int dtm = (M + 15) / 16;

    const dim3 grid(nblk, G, 1);
    ml83_dispatch(gps, kw, t.nt != 0, dtm, grid, stream, (const uint8_t*) A, grp, a_scale, M, N, K);
    return true;
}

extern "C" bool rdna4_gemm_ml83_decode(int M, const void* A, const uint8_t* B_lo, const uint8_t* B_hi,
                                       const uint8_t* lut, float* C_f32, const float* a_scale,
                                       const float* b_scale_g, int M_pad, int N, int K, int n_splits,
                                       hipStream_t stream) {
    ml83_grp grp = {};
    grp.B_lo[0] = B_lo;
    grp.B_hi[0] = B_hi;
    grp.lut[0] = lut;
    grp.b_scale_g[0] = b_scale_g;
    grp.C[0] = C_f32;
    return ml83_launch(1, M, A, grp, a_scale, M_pad, N, K, n_splits, stream);
}

// Pair launch: two GEMMs of identical N and K that share A and a_scale, in one
// kernel launch (grid.y = 2). Each set's output equals rdna4_gemm_ml83_decode
// for that set with the same n_splits.
extern "C" bool rdna4_gemm_ml83_decode_pair_m64(int M, const void* A,
                                                const uint8_t* B_lo0, const uint8_t* B_hi0, const uint8_t* lut0,
                                                float* C0, const float* b_scale0,
                                                const uint8_t* B_lo1, const uint8_t* B_hi1, const uint8_t* lut1,
                                                float* C1, const float* b_scale1,
                                                const float* a_scale, int M_pad, int N, int K, int n_splits,
                                                hipStream_t stream) {
    ml83_grp grp = {};
    grp.B_lo[0] = B_lo0; grp.B_hi[0] = B_hi0; grp.lut[0] = lut0; grp.b_scale_g[0] = b_scale0; grp.C[0] = C0;
    grp.B_lo[1] = B_lo1; grp.B_hi[1] = B_hi1; grp.lut[1] = lut1; grp.b_scale_g[1] = b_scale1; grp.C[1] = C1;
    return ml83_launch(2, M, A, grp, a_scale, M_pad, N, K, n_splits, stream);
}

// Planar (lo [N][K/4], hi [N][K/8]) -> packed layout documented in the header.
extern "C" void rdna4_ml83_decode_pack(const uint8_t* lo_planar, const uint8_t* hi_planar,
                                       uint8_t* lo_packed, uint8_t* hi_packed, int N, int K) {
    const int NT = N / 16, NG = K / 64;
    for (int g = 0; g < NG; ++g) {
        for (int nt = 0; nt < NT; ++nt) {
            for (int lane = 0; lane < 32; ++lane) {
                const int n = nt * 16 + (lane & 15), c = lane >> 4;
                uint32_t D0 = 0, D1 = 0, D2 = 0;
                for (int s = 0; s < 4; ++s) {
                    uint32_t lo16 = 0, hi8 = 0;
                    for (int i = 0; i < 8; ++i) {
                        const int k = g * 64 + 16 * s + 8 * c + i;
                        const uint32_t lo2 = (lo_planar[(size_t) n * (K / 4) + k / 4] >> (2 * (k & 3))) & 3u;
                        const uint32_t hb = (hi_planar[(size_t) n * (K / 8) + k / 8] >> (k & 7)) & 1u;
                        lo16 |= lo2 << (2 * i);
                        hi8 |= hb << i;
                    }
                    if (s < 2) D0 |= lo16 << (16 * s);
                    else       D1 |= lo16 << (16 * (s - 2));
                    D2 |= hi8 << (8 * s);
                }
                const size_t tile = (size_t) g * NT + nt;
                uint8_t* lp = lo_packed + (tile * 32 + lane) * 8;
                uint8_t* hp = hi_packed + (tile * 32 + lane) * 4;
                for (int b = 0; b < 4; ++b) {
                    lp[b] = (uint8_t) (D0 >> (8 * b));
                    lp[4 + b] = (uint8_t) (D1 >> (8 * b));
                    hp[b] = (uint8_t) (D2 >> (8 * b));
                }
            }
        }
    }
}
