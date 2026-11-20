// ml8-moe-gemm.cu -- see ml8-moe-gemm.cuh for layout, numerics and grid.
//
// Structure (one kernel body, two GEMMs, two activation variants):
//   find_tile      wave-wide prefix scan over the expert tile counts; maps blockIdx.x to
//                  (expert, row tile within the expert). Every wave does this redundantly.
//   per wave       one 16-column output tile (plus its up twin for gate_up). The K loop walks
//                  128-K pairs; the next pair's loads are issued one pair ahead in registers.
//                  Inside a pair, each 64-K group is a fresh 4-step WMMA chain (P_g), and the
//                  fold is v = P_even*s_even + P_odd*s_odd; acc += v * as[row, pair] (fp8 only).
//   B feed (fp8)   one plain dword per lane per 16x16 tile (TRFEED lane order). The group's 16-entry
//                  E4M3 LUT sits in 4 uniform dwords; the V_PERM gather (as w4_e4m3 in
//                  r4d_moe.hip) expands the 8 nibbles of the dword into the 8-byte fp8 B fragment.
//   B feed (bf16)  the group's LUT is expanded ONCE per group into two byte planes (lo, hi) of its
//                  16 bf16 entries: 8 uniform dwords. Each nibble dword then gathers 8 bf16 with
//                  the same 3-perm gather on each plane plus 2 interleave perms (see expand_b_bf16).
//   A feed         activations read straight from global (16 rows, L1-resident); the lane's row is
//                  c = lane&15, its k-half h = lane>>4, the same K labelling as B (k = 8h + j).
//
// Per-row numerics do not depend on the tile height: each output element comes from one lane's
// accumulator chain over the same WMMA sequence, so a 32-row prefill tile reuses compute_pair as is.

#include "ml8-moe-gemm.cuh"

#include <hip/hip_runtime.h>
#include <cstdint>

// Belt and braces: every mul+add that matters is written as an explicit __fmaf_rn or a separate
// statement, so the GPU fold matches the host reference (ml8-moe-ref.h) bit for bit.
#pragma clang fp contract(off)

namespace ml8_moe {
namespace {

typedef int   i2v __attribute__((ext_vector_type(2)));   // fp8 A or B fragment: 8 bytes per lane
typedef short v8s __attribute__((ext_vector_type(8)));   // bf16 A or B fragment: 8 bf16 per lane
typedef float f8v __attribute__((ext_vector_type(8)));   // f32 accumulator: 8 slots per lane
typedef float v2f __attribute__((ext_vector_type(2)));   // cvt_pk_f32_fp8 result

constexpr int kLanes = 32;
constexpr int kBlock = kWaves * kLanes;

__device__ __forceinline__ f8v zero8() {
    f8v z;
#pragma unroll
    for (int j = 0; j < 8; ++j) z[j] = 0.0f;
    return z;
}

// v_wmma_f32_16x16x16_fp8_fp8, RDNA4 (gfx12) operand widths.
__device__ __forceinline__ f8v wmma_fp8(i2v a, i2v b, f8v c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
}

// v_wmma_f32_16x16x16_bf16 (gfx12 wave32 form, 128-bit operands: V8f(V8s, V8s, V8f) in
// clang's BuiltinsAMDGPU.inc).
__device__ __forceinline__ f8v wmma_bf16(v8s a, v8s b, f8v c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

template <int TH> __device__ __forceinline__ int tiles_of(int rows) { return (rows + TH - 1) / TH; }

// Wave-wide search for the expert that owns row tile t (tiles numbered expert by expert). Every lane
// of the wave calls this with the same t. Returns false, uniformly, when t >= total tiles.
// Lane L owns experts [L*CH, L*CH+CH). Exactly one lane owns t, and within it exactly one expert.
template <int TH>
__device__ __forceinline__ bool find_tile(const int32_t* __restrict__ off, int n_as, int t, int lane,
                                          int& e_out, int& lt_out) {
    const int CH = (n_as + kLanes - 1) / kLanes;
    const int e0 = lane * CH;
    int my = 0;
    for (int i = 0; i < CH; ++i) {
        const int ee = e0 + i;
        if (ee < n_as) my += tiles_of<TH>(off[ee + 1] - off[ee]);
    }
    int incl = my;
    for (int d = 1; d < kLanes; d <<= 1) {
        const int v = __shfl_up(incl, d, kLanes);
        if (lane >= d) incl += v;
    }
    const int excl  = incl - my;
    const int total = __shfl(incl, kLanes - 1, kLanes);
    if (t >= total) return false;

    int ge = -1, glt = -1;
    if (t >= excl && t < incl) {
        int rem = t - excl;
        for (int i = 0; i < CH; ++i) {
            const int ee = e0 + i;
            if (ee >= n_as) break;
            const int tl = tiles_of<TH>(off[ee + 1] - off[ee]);
            if (rem < tl) { ge = ee; glt = rem; break; }
            rem -= tl;
        }
    }
    for (int m = kLanes / 2; m >= 1; m >>= 1) {
        const int oe  = __shfl_xor(ge, m, kLanes);
        const int olt = __shfl_xor(glt, m, kLanes);
        ge  = oe  > ge  ? oe  : ge;
        glt = olt > glt ? olt : glt;
    }
    e_out  = ge;
    lt_out = glt;
    return true;
}

// Blob base address = arena + off[e]. The offset is read and made wave-uniform (SGPR, no flat
// load); the arena base is a kernel argument and already uniform.
__device__ __forceinline__ const uint8_t* blob_ptr(const uint8_t* __restrict__ arena,
                                                   const int64_t* __restrict__ off, int e) {
    const uint64_t v = (uint64_t)off[e];
    const uint32_t lo = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)v);
    const uint32_t hi = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)(v >> 32));
    return arena + (((uint64_t)hi << 32) | lo);
}

// ---- fp8 B feed -----------------------------------------------------------------------------------
//
// E4M3 LUT gather for one dword of 4 bytes, each holding a 4-bit index in its low nibble (mask
// 0x0F0F0F0F applied by the caller). tab = the 16 E4M3 entries (4 dwords, LUT byte order).
// perm(S0,S1,sel): selector 0..3 picks bytes of S1 (= lo), 4..7 bytes of S0 (= hi); same convention
// as w4_e4m3 in r4d_moe.hip, which is verified there.
__device__ __forceinline__ uint32_t lut_gather4(uint32_t nib, const uint32_t (&tab)[4]) {
    const uint32_t m   = nib & 0x07070707u;
    const uint32_t lo  = __builtin_amdgcn_perm(tab[1], tab[0], m);  // entries 0..7
    const uint32_t hi  = __builtin_amdgcn_perm(tab[3], tab[2], m);  // entries 8..15
    const uint32_t sel = 0x03020100u + ((nib & 0x08080808u) >> 1);
    return __builtin_amdgcn_perm(hi, lo, sel);
}

// The lane's fp8 B fragment from its packed dword: elements k = 8h+0..3 are the low nibbles, 8h+4..7
// the high nibbles (TRFEED lane order), so f[0] = elements 0..3 and f[1] = elements 4..7.
__device__ __forceinline__ i2v expand_b(uint32_t w, const uint32_t (&tab)[4]) {
    i2v f;
    f[0] = (int)lut_gather4(w & 0x0F0F0F0Fu, tab);
    f[1] = (int)lut_gather4((w >> 4) & 0x0F0F0F0Fu, tab);
    return f;
}

__device__ __forceinline__ i2v make_a8(uint2 v) {
    i2v f;
    f[0] = (int)v.x;
    f[1] = (int)v.y;
    return f;
}

// ---- bf16 B feed ----------------------------------------------------------------------------------
//
// Per 64-K group, once: the 16 E4M3 LUT bytes (raw[0..3], 4 dwords) -> 16 f32 via the hardware
// v_cvt_pk_f32_fp8 (2 bytes per call, 8 calls) -> bf16 by taking the top 16 bits. This is exact: every
// E4M3 value has at most 3 significant bits, so the low 16 bits of its f32 are zero and truncation
// is RNE. Then the 16 bf16 entries are split into two byte planes so the nibble gather can work
// on bytes, which is what v_perm does:
//   P[d]  = [bf16(e[2d]) lo, hi, bf16(e[2d+1]) lo, hi]          4 perms (1 per pair)  [8 total]
//   lo[t] = bytes 0,2,4,6 of {P[2t+1]:P[2t]}  = lo bytes of entries 4t..4t+3       [4 perms]
//   hi[t] = bytes 1,3,5,7 of the same           = hi bytes of entries 4t..4t+3      [4 perms]
// Per group and matrix: 8 cvt + 8 + 8 perms, ~24 VALU, amortised over 4 WMMA steps.
__device__ __forceinline__ void build_planes(const uint32_t (&raw)[4], uint32_t (&lo)[4], uint32_t (&hi)[4]) {
    float f[16];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const v2f p0 = __builtin_amdgcn_cvt_pk_f32_fp8(raw[t], false);  // bytes 0,1 of dword t
        const v2f p1 = __builtin_amdgcn_cvt_pk_f32_fp8(raw[t], true);   // bytes 2,3 of dword t
        f[4 * t + 0] = p0.x;
        f[4 * t + 1] = p0.y;
        f[4 * t + 2] = p1.x;
        f[4 * t + 3] = p1.y;
    }
    uint32_t P[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) {
        // S1 = e[2d] (low half), S0 = e[2d+1] (high half); sel 2,3 = S1 bytes 2,3; 6,7 = S0 bytes 2,3.
        P[d] = __builtin_amdgcn_perm(__float_as_uint(f[2 * d + 1]), __float_as_uint(f[2 * d]), 0x07060302u);
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        lo[t] = __builtin_amdgcn_perm(P[2 * t + 1], P[2 * t], 0x06040200u);
        hi[t] = __builtin_amdgcn_perm(P[2 * t + 1], P[2 * t], 0x07050301u);
    }
}

// One byte plane gathered by a 4-bit index: same structure as lut_gather4, with the nibble
// selector (m, sel) computed once by the caller and shared by both planes.
__device__ __forceinline__ uint32_t plane_gather(uint32_t m, uint32_t sel, const uint32_t (&t)[4]) {
    const uint32_t l = __builtin_amdgcn_perm(t[1], t[0], m);
    const uint32_t h = __builtin_amdgcn_perm(t[3], t[2], m);
    return __builtin_amdgcn_perm(h, l, sel);
}

// The lane's bf16 B fragment (8 values) from its nibble dword w. Element s (k = 8h+s) is nibble s:
// elements 0..3 are the low nibbles of w's bytes 0..3, elements 4..7 the high nibbles.
// For each nibble word: 4 VALU selector ops + 6 plane gathers + 2 interleaves = 12 VALU for 4 bf16,
// so 24 VALU per fragment. Output dword j holds elements 2j (low half) and 2j+1 (high half).
__device__ __forceinline__ v8s expand_b_bf16(uint32_t w, const uint32_t (&lo)[4], const uint32_t (&hi)[4]) {
    uint32_t out[4];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint32_t nib = half == 0 ? (w & 0x0F0F0F0Fu) : ((w >> 4) & 0x0F0F0F0Fu);
        const uint32_t m   = nib & 0x07070707u;
        const uint32_t sel = 0x03020100u + ((nib & 0x08080808u) >> 1);
        const uint32_t L   = plane_gather(m, sel, lo);   // lo bytes of elements 4*half+0..3
        const uint32_t H   = plane_gather(m, sel, hi);   // hi bytes of the same
        // [lo0,hi0,lo1,hi1] and [lo2,hi2,lo3,hi3]: selectors 0,4,1,5 and 2,6,3,7 (4..7 = S0 = H).
        out[2 * half]     = __builtin_amdgcn_perm(H, L, 0x05010400u);
        out[2 * half + 1] = __builtin_amdgcn_perm(H, L, 0x07030602u);
    }
    union { uint32_t u[4]; v8s v; } r;
    r.u[0] = out[0]; r.u[1] = out[1]; r.u[2] = out[2]; r.u[3] = out[3];
    return r.v;
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);  // NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

// Activation element type and bytes per element per variant.
template <bool BF16> struct ActOf { typedef uint2 T; };    // fp8: 8 bytes = 8 elements per lane
template <> struct ActOf<true> { typedef uint4 T; };       // bf16: 16 bytes = 8 elements per lane
template <bool BF16> struct EltBytes { static constexpr int v = 1; };
template <> struct EltBytes<true> { static constexpr int v = 2; };

// One kernel body for all variants. MT = 16-row M-tiles per wave (tile height TH = 16*MT).
//   MT = 1: the decode tile. GU: gate and up in the same wave (DUAL).
//   MT > 1, GU: SPLIT. Waves 0-1 compute gate, waves 2-3 compute up, for two 16-col tiles per block.
//   The up waves park their f32 accumulators in LDS; the gate waves run the swiglu epilogue. The
//   per-element arithmetic is unchanged (each element is still one lane's chain).
//   MT > 1, down: four 16-col tiles per block, each wave runs MT M-tiles.
// Per M-tile the lane's A row is src_row(16*m + c). Each B fragment is expanded once per (group, q)
// and reused by all MT WMMAs. The per-row chain (q ascending, groups ascending, same fold) does not
// depend on MT, so MT=1, 2 and 4 agree bit for bit.
// WP_LOCAL_DEVTABLE_WRITETHROUGH: store one loaded weight group (the wave's 4 code dwords per lane, its 16 scales,
// the group's 16 LUT bytes) to the same byte offsets of the fill blob `dst`. Every byte the kernel reads from a blob
// is loaded by exactly one (16-col tile nt, group g, q, lane) of the expert's first row tile, so each is stored once.
template <int K, int N>
__device__ __forceinline__ void wt_store_group(uint8_t* dst, const uint32_t (&w)[4], const uint32_t (&l)[4], float s,
                                               int g, int nt, int lane, int c, int h) {
    constexpr int G = K / 64;
    constexpr uint32_t SC_OFF  = (uint32_t)(N * K / 2);
    constexpr uint32_t LUT_OFF = SC_OFF + (uint32_t)(N * G * 4);
    uint8_t* cp = dst + (size_t)nt * (4 * G) * 128 + lane * 4;
#pragma unroll
    for (int q = 0; q < 4; ++q) *(uint32_t*)(cp + (g * 4 + q) * 128) = w[q];
    if (h == 0) *((float*)(dst + SC_OFF) + (size_t)nt * G * 16 + c + g * 16) = s;
    if (nt == 0 && lane < 4) {
        const uint32_t v = lane == 0 ? l[0] : lane == 1 ? l[1] : lane == 2 ? l[2] : l[3];
        ((uint32_t*)(dst + LUT_OFF))[g * 4 + lane] = v;
    }
}

template <int K, int N, bool GU, bool BF16, int MT, int NBUF, bool WT = false, bool HL = false>
__global__ void __launch_bounds__(kBlock)
ml8_moe_gemm_kernel(const gemm_args a) {
    constexpr int G  = K / 64;          // 64-K groups (one LUT and one weight scale each)
    constexpr int NP = G / 2;           // 128-K pairs
    constexpr int KS = K / 128;
    constexpr int EB = EltBytes<BF16>::v;
    constexpr int TH = 16 * MT;         // rows per expert tile
    constexpr bool SPLIT = GU && MT > 1;
    constexpr bool DUAL  = GU && !SPLIT;
    constexpr int NB = SPLIT ? 2 : kWaves;   // 16-col tiles per block
    typedef typename ActOf<BF16>::T ActT;
    constexpr uint32_t SC_OFF  = (uint32_t)(N * K / 2);
    constexpr uint32_t LUT_OFF = SC_OFF + (uint32_t)(N * G * 4);

    __shared__ float xch[SPLIT ? 2 * MT * 8 * kLanes : 1];   // SPLIT: up accumulators

    const int lane   = threadIdx.x & (kLanes - 1);
    const int wave   = __builtin_amdgcn_readfirstlane((int)(threadIdx.x / kLanes));
    const int c      = lane & 15;   // A row (per M-tile) and output column within the 16-tile
    const int h      = lane >> 4;   // k-half (A and B), and accumulator row half
    const int is_up  = SPLIT ? (wave >> 1) : 0;         // wave-uniform
    const int ntslot = SPLIT ? (wave & 1) : wave;       // 16-col tile index within the block

    int e, lt;
    if (TH == 16 && a.tile_e != nullptr) {
        // Tile list from the route kernel. Block-uniform: every lane reads the same entry.
        if ((int)blockIdx.x >= *a.n_tiles) return;
        e  = a.tile_e[blockIdx.x];
        lt = a.tile_lt[blockIdx.x];
    } else if (!find_tile<TH>(a.off, a.n_as, (int)blockIdx.x, lane, e, lt)) {
        return;   // block-uniform
    }
    e  = __builtin_amdgcn_readfirstlane(e);
    lt = __builtin_amdgcn_readfirstlane(lt);

    const int start  = a.off[e];
    const int cnt    = a.off[e + 1] - start;
    const int row0   = lt * TH;
    const int rows_t = cnt - row0 < TH ? cnt - row0 : TH;   // >= 1 by construction
    const int nt     = blockIdx.y * NB + ntslot;

    const uint8_t* ba = (SPLIT && is_up) ? blob_ptr(a.arena, a.off1, e) : blob_ptr(a.arena, a.off0, e);
    const uint8_t* bb = DUAL ? blob_ptr(a.arena, a.off1, e) : ba;

    // ML8_MOE_HOST_STREAM: host-resident blob (block-uniform: every wave of the block has the same expert). Its LUT
    // (G dwords x4 per matrix) goes to LDS in one cooperative vector load, so the K loop never waits on a scalar
    // PCIe round trip per group.
    __shared__ uint32_t lut_s[HL ? (DUAL ? 2 : 1) * G * 4 : 1];
    bool is_host = false;
    if constexpr (HL) {
        static_assert(MT == 1, "host streaming is for the MT=1 kernels");
        is_host = (uint64_t)((uintptr_t)ba - (uintptr_t)a.arena) >= a.host_arena_bytes;
        if (is_host) {
            const uint32_t* la_g = (const uint32_t*)(ba + LUT_OFF);
            const uint32_t* lb_g = (const uint32_t*)(bb + LUT_OFF);
            for (int i = (int)threadIdx.x; i < G * 4; i += kBlock) {
                lut_s[i] = la_g[i];
                if constexpr (DUAL) lut_s[G * 4 + i] = lb_g[i];
            }
            __syncthreads();
        }
    }

    // WP_LOCAL_DEVTABLE_WRITETHROUGH: fill targets (wave-uniform), first row tile of the expert only.
    uint8_t* wa_dst = nullptr;
    uint8_t* wb_dst = nullptr;
    if constexpr (WT) {
        static_assert(MT == 1, "write-through is for the MT=1 kernels");
        if (lt == 0) {
            const uint64_t v  = (uint64_t)a.fill[e];
            const uint32_t lo = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)v);
            const uint32_t hi = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)(v >> 32));
            const int64_t  f  = (int64_t)(((uint64_t)hi << 32) | lo);
            if (f >= 0) {
                wa_dst = a.fill_arena + f + a.fill_off0;
                if constexpr (DUAL) wb_dst = a.fill_arena + f + a.fill_off1;
            }
        }
    }

    // Source row of tile row r. Rows past the run's end clamp to the last real row; never stored.
    auto src_row = [&](int r) -> int {
        const int rr  = r < rows_t ? r : rows_t - 1;
        const int pos = start + row0 + rr;
        return GU ? a.sorted[pos] / a.top_k : pos;
    };
    int srow[MT];
    const uint8_t* arow[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        srow[m] = src_row(16 * m + c);
        arow[m] = a.aq + (size_t)srow[m] * K * EB + h * 8 * EB;
    }

    const uint8_t*  cpa = ba + (size_t)nt * (4 * G) * 128 + lane * 4;   // tile kt at +kt*128
    const uint8_t*  cpb = bb + (size_t)nt * (4 * G) * 128 + lane * 4;
    const uint32_t* __restrict__ lpa = (const uint32_t*)(ba + LUT_OFF);
    const uint32_t* __restrict__ lpb = (const uint32_t*)(bb + LUT_OFF);
    const float*    sca = (const float*)(ba + SC_OFF) + (size_t)nt * G * 16 + c;
    const float*    scb = (const float*)(bb + SC_OFF) + (size_t)nt * G * 16 + c;

    // Prefetch unit: one 64-K group of weights (B side), double-buffered one group ahead. A is loaded
    // per (group, q, m) right before its WMMA; it is L1/L2-hot and shared by the block's waves.
    struct BG {
        uint32_t wa[4], wb[4];
        uint32_t la[4], lb[4];   // raw LUT dwords, wave-uniform
        float    sa, sb;
        float    asl[BF16 ? 1 : MT];   // fp8: lane c's activation scale per M-tile, pair g/2
    };

    auto load_bg = [&](int g, BG& D) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            D.wa[q] = *(const uint32_t*)(cpa + (g * 4 + q) * 128);
            if constexpr (DUAL) D.wb[q] = *(const uint32_t*)(cpb + (g * 4 + q) * 128);
        }
        if (HL && is_host) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                D.la[k] = lut_s[g * 4 + k];
                if constexpr (DUAL) D.lb[k] = lut_s[G * 4 + g * 4 + k];
            }
        } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                D.la[k] = lpa[g * 4 + k];
                if constexpr (DUAL) D.lb[k] = lpb[g * 4 + k];
            }
        }
        D.sa = sca[g * 16];
        if constexpr (DUAL) D.sb = scb[g * 16];
        if constexpr (!BF16) {
#pragma unroll
            for (int m = 0; m < MT; ++m) D.asl[m] = a.as[(size_t)srow[m] * KS + (g >> 1)];
        }
    };

    float oa[MT][8], ob[MT][8];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int j = 0; j < 8; ++j) { oa[m][j] = 0.0f; ob[m][j] = 0.0f; }

    // Even group's raw P and scales, held until the odd group folds the pair.
    f8v pe_a[MT], pe_b[MT];
    float se_a = 0.0f, se_b = 0.0f;

    // One group: per q, expand the B fragment once, then one WMMA per M-tile (q ascending per row).
    // Even group: stash P. Odd group: fold, groups ascending:
    //   v = fmaf(P_odd, s_odd, P_even*s_even); fp8: acc = fmaf(v, as, acc); bf16: acc = acc + v.
    auto compute_bg = [&](const BG& D, int g, bool odd) {
        if constexpr (WT) {
            if (wa_dst != nullptr) wt_store_group<K, N>(wa_dst, D.wa, D.la, D.sa, g, nt, lane, c, h);
            if constexpr (DUAL) {
                if (wb_dst != nullptr) wt_store_group<K, N>(wb_dst, D.wb, D.lb, D.sb, g, nt, lane, c, h);
            }
        }
        f8v ra[MT], rb[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) { ra[m] = zero8(); rb[m] = zero8(); }
        if constexpr (BF16) {
            uint32_t lo_a[4], hi_a[4], lo_b[4], hi_b[4];
            build_planes(D.la, lo_a, hi_a);
            if constexpr (DUAL) build_planes(D.lb, lo_b, hi_b);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const v8s Bf = expand_b_bf16(D.wa[q], lo_a, hi_a);
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    union { uint4 u; v8s v; } ua;              // bit cast of 8 bf16 A values
                    ua.u = *(const uint4*)(arow[m] + (g * 64 + q * 16) * EB);
                    ra[m] = wmma_bf16(ua.v, Bf, ra[m]);
                }
                if constexpr (DUAL) {
                    const v8s Bg = expand_b_bf16(D.wb[q], lo_b, hi_b);
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        union { uint4 u; v8s v; } ua;
                        ua.u = *(const uint4*)(arow[m] + (g * 64 + q * 16) * EB);
                        rb[m] = wmma_bf16(ua.v, Bg, rb[m]);
                    }
                }
            }
        } else {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const i2v Bf = expand_b(D.wa[q], D.la);
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const i2v af = make_a8(*(const uint2*)(arow[m] + (g * 64 + q * 16) * EB));
                    ra[m] = wmma_fp8(af, Bf, ra[m]);
                }
                if constexpr (DUAL) {
                    const i2v Bg = expand_b(D.wb[q], D.lb);
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        const i2v af = make_a8(*(const uint2*)(arow[m] + (g * 64 + q * 16) * EB));
                        rb[m] = wmma_fp8(af, Bg, rb[m]);
                    }
                }
            }
        }
        if (!odd) {
#pragma unroll
            for (int m = 0; m < MT; ++m) { pe_a[m] = ra[m]; if constexpr (DUAL) pe_b[m] = rb[m]; }
            se_a = D.sa;
            if constexpr (DUAL) se_b = D.sb;
            return;
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float asj = 0.0f;
                if constexpr (!BF16) asj = __shfl(D.asl[m], h * 8 + j, kLanes);   // row 16m+h*8+j
                const float va = __fmaf_rn(ra[m][j], D.sa, pe_a[m][j] * se_a);
                if constexpr (BF16) oa[m][j] = oa[m][j] + va;
                else                oa[m][j] = __fmaf_rn(va, asj, oa[m][j]);
                if constexpr (DUAL) {
                    const float vb = __fmaf_rn(rb[m][j], D.sb, pe_b[m][j] * se_b);
                    if constexpr (BF16) ob[m][j] = ob[m][j] + vb;
                    else                ob[m][j] = __fmaf_rn(vb, asj, ob[m][j]);
                }
            }
        }
    };

    if constexpr (NBUF == 2) {
        // Ping-pong buffers X (even groups) and Y (odd groups); one pair per iteration, no unroll.
        BG X, Y;
        load_bg(0, X);
        load_bg(1, Y);
#pragma unroll 1
        for (int p = 0; p < NP; ++p) {
            compute_bg(X, 2 * p, false);
            if (2 * p + 2 < G) load_bg(2 * p + 2, X);
            compute_bg(Y, 2 * p + 1, true);
            if (2 * p + 3 < G) load_bg(2 * p + 3, Y);
        }
    } else {
        // Four-buffer ring, 3 groups in flight. Group g uses R[g & 3]; its successor load (g + 3)
        // refills R[(g + 3) & 3], which group g - 1 has just released. Groups still run in ascending order.
        static_assert(G >= 3, "ring prefetch needs at least 3 groups");
        BG R[4];
        load_bg(0, R[0]);
        load_bg(1, R[1]);
        load_bg(2, R[2]);
#pragma unroll 1
        for (int p = 0; p < (G + 3) / 4; ++p) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int g = 4 * p + j;
                if (g < G) {
                    compute_bg(R[j], g, (j & 1) != 0);
                    if (g + 3 < G) load_bg(g + 3, R[(j + 3) & 3]);
                }
            }
        }
    }

    // SPLIT: up waves hand their accumulators to the gate waves through LDS, then leave.
    if constexpr (SPLIT) {
        if (is_up) {
#pragma unroll
            for (int m = 0; m < MT; ++m)
#pragma unroll
                for (int j = 0; j < 8; ++j) xch[((ntslot * MT + m) * 8 + j) * kLanes + lane] = oa[m][j];
        }
        __syncthreads();
        if (is_up) return;
    }

    // Epilogue. Accumulator slot j of M-tile m holds row 16m + h*8 + j, column c.
    uint16_t* out = (uint16_t*)a.out;
#pragma unroll
    for (int m = 0; m < MT; ++m) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int rr = 16 * m + h * 8 + j;
            if (rr >= rows_t) continue;
            const int pos = start + row0 + rr;
            const size_t idx = (size_t)pos * N + nt * 16 + c;
            if constexpr (GU) {
                float g = oa[m][j];
                float u;
                if constexpr (DUAL) u = ob[m][j];
                else                u = xch[((ntslot * MT + m) * 8 + j) * kLanes + lane];
                if (a.clamp > 0.0f) {
                    g = fminf(g, a.clamp);
                    u = fminf(fmaxf(u, -a.clamp), a.clamp);
                }
                const float hv = (g / (1.0f + expf(-g))) * u;
                out[idx] = f32_to_bf16_rne(hv);
            } else {
                out[idx] = f32_to_bf16_rne(oa[m][j]);
            }
        }
    }
}

// ---- ML8_MOE_DECODE_V3: split-K decode kernel (bf16 activations, MT=1, tile-list route only) ---------
//
// One block (KW waves) owns one (expert row tile, 16-column tile) work item; wave w runs the K range
// [w*GW, (w+1)*GW) 64-K groups (GW = G/KW, even so every wave keeps the even/odd pair structure) with the
// same per-group math as ml8_moe_gemm_kernel (bf16 B feed, DUAL gate+up for gate_up). The KW partial
// accumulators are summed through LDS in ascending wave order, then the epilogue runs. The only numeric
// change against the baseline kernel is the f32 re-association of the pair sums (K split in KW chunks).
// Work items are numbered tile-major with the column tile fastest, so adjacent blocks read adjacent
// weight bytes; the grid is a grid-stride loop over the n_tiles * N/16 items.
template <int K, int N, bool GU, int KW>
__global__ void __launch_bounds__(KW * kLanes)
ml8_moe_gemm_sk_kernel(const gemm_args a) {
    constexpr int G  = K / 64;
    constexpr int NP = G / 2;
    static_assert(NP % KW == 0, "pairs must split evenly across the K waves");
    constexpr int GW = G / KW;
    constexpr int NT = N / 16;
    constexpr bool DUAL = GU;
    constexpr uint32_t SC_OFF  = (uint32_t)(N * K / 2);
    constexpr uint32_t LUT_OFF = SC_OFF + (uint32_t)(N * G * 4);

    __shared__ float xch[KW * (DUAL ? 2 : 1) * 8 * kLanes];

    const int lane = threadIdx.x & (kLanes - 1);
    const int wave = __builtin_amdgcn_readfirstlane((int)(threadIdx.x / kLanes));
    const int c    = lane & 15;
    const int h    = lane >> 4;
    const int ntiles = *a.n_tiles;
    const int total  = ntiles * NT;

    for (int item = (int)blockIdx.x; item < total; item += (int)gridDim.x) {
        const int ti = item / NT;
        const int nt = item - ti * NT;
        const int e  = __builtin_amdgcn_readfirstlane(a.tile_e[ti]);
        const int lt = __builtin_amdgcn_readfirstlane(a.tile_lt[ti]);
        const int start  = a.off[e];
        const int cnt    = a.off[e + 1] - start;
        const int row0   = lt * 16;
        const int rows_t = cnt - row0 < 16 ? cnt - row0 : 16;

        const uint8_t* ba = blob_ptr(a.arena, a.off0, e);
        const uint8_t* bb = DUAL ? blob_ptr(a.arena, a.off1, e) : ba;
        const int rr0 = c < rows_t ? c : rows_t - 1;
        const int pos0 = start + row0 + rr0;
        const int srow = GU ? a.sorted[pos0] / a.top_k : pos0;
        const uint8_t* arow = a.aq + (size_t)srow * K * 2 + h * 8 * 2;

        const int gs = wave * GW;
        const uint8_t*  cpa = ba + (size_t)nt * (4 * G) * 128 + lane * 4;
        const uint8_t*  cpb = bb + (size_t)nt * (4 * G) * 128 + lane * 4;
        const uint32_t* __restrict__ lpa = (const uint32_t*)(ba + LUT_OFF);
        const uint32_t* __restrict__ lpb = (const uint32_t*)(bb + LUT_OFF);
        const float*    sca = (const float*)(ba + SC_OFF) + (size_t)nt * G * 16 + c;
        const float*    scb = (const float*)(bb + SC_OFF) + (size_t)nt * G * 16 + c;

        struct BG {
            uint32_t wa[4], wb[4];
            uint32_t la[4], lb[4];
            float    sa, sb;
        };
        auto load_bg = [&](int g, BG& D) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                D.wa[q] = *(const uint32_t*)(cpa + (g * 4 + q) * 128);
                if constexpr (DUAL) D.wb[q] = *(const uint32_t*)(cpb + (g * 4 + q) * 128);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                D.la[k] = lpa[g * 4 + k];
                if constexpr (DUAL) D.lb[k] = lpb[g * 4 + k];
            }
            D.sa = sca[g * 16];
            if constexpr (DUAL) D.sb = scb[g * 16];
        };

        float oa[8], ob[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) { oa[j] = 0.0f; ob[j] = 0.0f; }
        f8v pe_a = zero8(), pe_b = zero8();
        float se_a = 0.0f, se_b = 0.0f;

        auto compute_bg = [&](const BG& D, int g, bool odd) {
            f8v ra = zero8(), rb = zero8();
            uint32_t lo_a[4], hi_a[4], lo_b[4], hi_b[4];
            build_planes(D.la, lo_a, hi_a);
            if constexpr (DUAL) build_planes(D.lb, lo_b, hi_b);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                union { uint4 u; v8s v; } ua;
                ua.u = *(const uint4*)(arow + (g * 64 + q * 16) * 2);
                const v8s Bf = expand_b_bf16(D.wa[q], lo_a, hi_a);
                ra = wmma_bf16(ua.v, Bf, ra);
                if constexpr (DUAL) {
                    const v8s Bg = expand_b_bf16(D.wb[q], lo_b, hi_b);
                    rb = wmma_bf16(ua.v, Bg, rb);
                }
            }
            if (!odd) {
                pe_a = ra; pe_b = rb; se_a = D.sa; se_b = D.sb;
                return;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float va = __fmaf_rn(ra[j], D.sa, pe_a[j] * se_a);
                oa[j] = oa[j] + va;
                if constexpr (DUAL) {
                    const float vb = __fmaf_rn(rb[j], D.sb, pe_b[j] * se_b);
                    ob[j] = ob[j] + vb;
                }
            }
        };

        BG R[4];
#pragma unroll
        for (int i = 0; i < 3; ++i)
            if (i < GW) load_bg(gs + i, R[i]);
#pragma unroll
        for (int j = 0; j < GW; ++j) {
            compute_bg(R[j & 3], gs + j, (j & 1) != 0);
            if (j + 3 < GW) load_bg(gs + j + 3, R[(j + 3) & 3]);
        }

        // Cross-wave K reduction, ascending wave order, then the epilogue on wave 0.
        __syncthreads();   // previous item's LDS reads are finished
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            xch[((wave * (DUAL ? 2 : 1) + 0) * 8 + j) * kLanes + lane] = oa[j];
            if constexpr (DUAL) xch[((wave * 2 + 1) * 8 + j) * kLanes + lane] = ob[j];
        }
        __syncthreads();
        if (wave == 0) {
            uint16_t* out = (uint16_t*)a.out;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int rr = h * 8 + j;
                if (rr >= rows_t) continue;
                float g = xch[((0 * (DUAL ? 2 : 1) + 0) * 8 + j) * kLanes + lane];
                float u = DUAL ? xch[((0 * 2 + 1) * 8 + j) * kLanes + lane] : 0.0f;
#pragma unroll
                for (int w = 1; w < KW; ++w) {
                    g = g + xch[((w * (DUAL ? 2 : 1) + 0) * 8 + j) * kLanes + lane];
                    if constexpr (DUAL) u = u + xch[((w * 2 + 1) * 8 + j) * kLanes + lane];
                }
                const size_t idx = (size_t)(start + row0 + rr) * N + nt * 16 + c;
                if constexpr (GU) {
                    if (a.clamp > 0.0f) {
                        g = fminf(g, a.clamp);
                        u = fminf(fmaxf(u, -a.clamp), a.clamp);
                    }
                    const float hv = (g / (1.0f + expf(-g))) * u;
                    out[idx] = f32_to_bf16_rne(hv);
                } else {
                    out[idx] = f32_to_bf16_rne(g);
                }
            }
        }
    }
}

template <int K, int N, bool GU, int KW>
void launch_sk(const gemm_args& a, hipStream_t stream) {
    if (a.S <= 0 || a.tile_e == nullptr) return;
    constexpr int NT = N / 16;
    const int n_nonempty = a.n_as < a.S ? a.n_as : a.S;
    const int ub = (a.S + 15) / 16 + n_nonempty;   // same bound as the route's tile list
    long long blocks = (long long) ub * NT;
    static const long long cap = [] {
        const char* e = getenv("ML8_MOE_V3_GRID");
        const long long v = e != nullptr ? atoll(e) : 0;
        return v > 0 ? v : 4096LL;
    }();
    if (blocks > cap) blocks = cap;
    ml8_moe_gemm_sk_kernel<K, N, GU, KW><<<dim3((unsigned) blocks), dim3(KW * kLanes), 0, stream>>>(a);
}

template <int K, int N, bool GU, bool BF16, int MT>
void launch(const gemm_args& a, hipStream_t stream) {
    static_assert(K % 128 == 0, "K must be a multiple of 128");
    constexpr int TH = 16 * MT;
    constexpr int NB = (GU && MT > 1) ? 2 : kWaves;
    static_assert(N % (16 * NB) == 0, "N must be a multiple of 16*NB");
    // Upper bound on (expert, row-tile) pairs: each nonempty expert adds fewer than S/TH + 1 tiles
    // and there are at most min(n_as, S) nonempty experts, so ceil(S/TH) + min(n_as, S) suffices.
    // Shape-only, so capture-safe; surplus blocks exit in find_tile.
    if (a.S <= 0) return;
    const int n_nonempty = a.n_as < a.S ? a.n_as : a.S;
    const dim3 grid((unsigned)((a.S + TH - 1) / TH + n_nonempty), (unsigned)(N / (16 * NB)));
    if constexpr (MT == 1) {
        // WP_LOCAL_DEVTABLE_WRITETHROUGH (a.fill) and ML8_MOE_HOST_STREAM (a.host_arena_bytes) variants.
        const bool wt = a.fill != nullptr;
        const bool hl = a.host_arena_bytes != 0;
        if (wt || hl) {
#define ML8_LAUNCH_V(NB_, WT_, HL_) ml8_moe_gemm_kernel<K, N, GU, BF16, MT, NB_, WT_, HL_><<<grid, dim3(kBlock), 0, stream>>>(a)
            if (a.deep) {
                if (wt && hl) ML8_LAUNCH_V(4, true, true); else if (wt) ML8_LAUNCH_V(4, true, false); else ML8_LAUNCH_V(4, false, true);
            } else {
                if (wt && hl) ML8_LAUNCH_V(2, true, true); else if (wt) ML8_LAUNCH_V(2, true, false); else ML8_LAUNCH_V(2, false, true);
            }
#undef ML8_LAUNCH_V
            return;
        }
    }
    if (a.deep && MT == 1) {
        ml8_moe_gemm_kernel<K, N, GU, BF16, MT, 4><<<grid, dim3(kBlock), 0, stream>>>(a);
    } else {
        ml8_moe_gemm_kernel<K, N, GU, BF16, MT, 2><<<grid, dim3(kBlock), 0, stream>>>(a);
    }
}

}  // namespace

template <int K, int N, bool BF16, int MT>
void gate_up(const gemm_args& a, hipStream_t stream) {
    launch<K, N, true, BF16, MT>(a, stream);
}

template <int K, int N, bool BF16, int MT>
void down(const gemm_args& a, hipStream_t stream) {
    launch<K, N, false, BF16, MT>(a, stream);
}

template <int K, int N>
void gate_up_fp8_auto(const gemm_args& a, hipStream_t stream) {
    switch (select_mt(a.S, a.n_as)) {
        case 1:  gate_up<K, N, false, 1>(a, stream); break;
        case 2:  gate_up<K, N, false, 2>(a, stream); break;
        default: gate_up<K, N, false, 4>(a, stream); break;
    }
}

template <int K, int N>
void down_fp8_auto(const gemm_args& a, hipStream_t stream) {
    switch (select_mt(a.S, a.n_as)) {
        case 1:  down<K, N, false, 1>(a, stream); break;
        case 2:  down<K, N, false, 2>(a, stream); break;
        default: down<K, N, false, 4>(a, stream); break;
    }
}

static int v3_env(const char* n, int d) { const char* e = getenv(n); return e != nullptr ? atoi(e) : d; }
template <int K, int N> void gate_up_sk(const gemm_args& a, hipStream_t stream) {
    static const int kw = v3_env("ML8_MOE_V3_KWGU", 4);
    switch (kw) {
        case 2:  launch_sk<K, N, true, 2>(a, stream); break;
        case 5:  launch_sk<K, N, true, 5>(a, stream); break;
        case 10: launch_sk<K, N, true, 10>(a, stream); break;
        default: launch_sk<K, N, true, 4>(a, stream); break;
    }
}
template <int K, int N> void down_sk(const gemm_args& a, hipStream_t stream) {
    static const int kw = v3_env("ML8_MOE_V3_KWDN", 5);
    switch (kw) {
        case 1:  launch_sk<K, N, false, 1>(a, stream); break;
        default: launch_sk<K, N, false, 5>(a, stream); break;
    }
}
template void gate_up_sk<2560, 640>(const gemm_args&, hipStream_t);
template void down_sk<640, 2560>(const gemm_args&, hipStream_t);

template void gate_up<2560, 640, false, 1>(const gemm_args&, hipStream_t);
template void gate_up<2560, 640, false, 2>(const gemm_args&, hipStream_t);
template void gate_up<2560, 640, false, 4>(const gemm_args&, hipStream_t);
template void gate_up<2560, 640, true, 1>(const gemm_args&, hipStream_t);
template void down<640, 2560, false, 1>(const gemm_args&, hipStream_t);
template void down<640, 2560, false, 2>(const gemm_args&, hipStream_t);
template void down<640, 2560, false, 4>(const gemm_args&, hipStream_t);
template void down<640, 2560, true, 1>(const gemm_args&, hipStream_t);
template void gate_up_fp8_auto<2560, 640>(const gemm_args&, hipStream_t);
template void down_fp8_auto<640, 2560>(const gemm_args&, hipStream_t);

}  // namespace ml8_moe
