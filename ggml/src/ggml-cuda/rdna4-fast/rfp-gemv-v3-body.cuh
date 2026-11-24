// rfp-gemv-v3-body.cuh -- multi-token WMMA GEMV v3 (IKF_GEMV_V3=1), body form of rfp_gemv_v3_kernel (rfp-gemv.cu).
// Same weight math as rfp_gemv_wmma: exact bf16 weights (e4m3 widened for ML8, group scale applied in f32 after the
// WMMA), x split into bf16 hi + lo, f32 accumulate. Differences from v2:
//   - a block tile is RT 16-row WMMA tiles (RT = 1, 2 or 4, chosen per launch so the grid fills the CUs);
//   - the 8 waves of a block run without barriers in the K loop: wave w owns K steps w, w+8, ... (one 32-K step per
//     chunk of 8 steps). x and weights of V3_DEP chunks are in flight per wave (register rings, no LDS staging);
//   - one barrier pair per block tile (the cross-wave reduction in LDS), then the next tile;
//   - persistent: the block loops over the block tiles of all segments of the launch (tile += gridDim.x).

#pragma once

#include "rfp-gemv-body.cuh"

namespace {

constexpr int V3_THREADS = 256;
constexpr int V3_WAVES   = V3_THREADS / 32;
constexpr int V3_DEP     = 3;                  // chunks of x and weight loads in flight per wave
constexpr int V3_MAXRT   = 4;                  // largest block tile: 4 x 16 rows

// kernel argument (by value: the segment table is read with constant indices only)
struct RfpV3Args {
    rfp_seg seg[RFP_MAX_SEG];
    int     tile_start[RFP_MAX_SEG + 1];      // first block tile of each segment (16 * rt rows per tile)
    int     n_seg;
    int     n_tiles;                          // block tiles of the launch
    int     T;
    int     rt;                               // 16-row WMMA tiles per block tile
};

struct rfp_gemv_v3_lds {
    float red[V3_WAVES][V3_MAXRT * 16][16];   // cross-wave reduction of one block tile
};
static_assert(sizeof(rfp_gemv_v3_lds) <= RFP_LDS_MAX, "rfp_gemv_v3_lds does not fit");

// one block tile (rows [bt*16*RT, +16*RT) of segment sg), full K, all waves; ends with a barrier
template <bool ML8, int RT>
__device__ __forceinline__ void v3_tile(const rfp_seg & sg, int bt, int T, int tid, rfp_gemv_v3_lds & s) {
    const int wave = tid >> 5, lane = tid & 31;
    const int r = lane & 15, h = lane >> 4;   // A: row r of a tile, K half h. B: token r, K half h.
    const int K = sg.K, nst = K / 32, nch = (nst + V3_WAVES - 1) / V3_WAVES;
    const uint8_t * Wb = static_cast<const uint8_t *>(sg.W);

    const uint8_t * wrow[RT];
    const uint16_t * scrow[RT];
    bool rv[RT];
    ik_f8 acc[RT];
    #pragma unroll
    for (int j = 0; j < RT; ++j) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[j][i] = 0.0f;
        const int row = (bt * RT + j) * 16 + r;
        rv[j] = row < sg.rows;
        const size_t rr = rv[j] ? (size_t) row : 0;
        wrow[j] = Wb + rr * K * (ML8 ? 1 : 2);
        if constexpr (ML8) scrow[j] = reinterpret_cast<const uint16_t *>(Wb + (size_t) sg.rows * K) + rr * (K / 32);
        else                scrow[j] = nullptr;
    }

    // lane (r, h) of step st owns the 16 K values st*32 + 16h + [0, 16) of x (token r) and of the weights
    const bool xv_ok = r < T;
    const float * xr = sg.x + (size_t) (xv_ok ? r : 0) * sg.x_ld;

    float4 xq[V3_DEP][4];
    uint4 wq[V3_DEP][RT][ML8 ? 1 : 2];
    float sc[V3_DEP][RT];

    // loads of chunk c into ring slot p; steps past K (and tokens past T, rows past rows) load zero
    auto load = [&](int p, int c) {
        const int st = c * V3_WAVES + wave;
        const bool act = st < nst;
        const int k0 = st * 32 + 16 * h;
        const bool xok = act && xv_ok;
        #pragma unroll
        for (int q = 0; q < 4; ++q) xq[p][q] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (xok) {
            const float4 * xp = reinterpret_cast<const float4 *>(xr + k0);
            #pragma unroll
            for (int q = 0; q < 4; ++q) xq[p][q] = __ldg(xp + q);
        }
        #pragma unroll
        for (int j = 0; j < RT; ++j) {
            sc[p][j] = 1.0f;
            #pragma unroll
            for (int q = 0; q < (ML8 ? 1 : 2); ++q) wq[p][j][q] = make_uint4(0u, 0u, 0u, 0u);
            if (act && rv[j]) {
                if constexpr (ML8) {
                    wq[p][j][0] = __ldg(reinterpret_cast<const uint4 *>(wrow[j] + k0));
                    sc[p][j] = rfpg_h2f(scrow[j][st]);
                } else {
                    wq[p][j][0] = __ldg(reinterpret_cast<const uint4 *>(wrow[j] + (size_t) k0 * 2));
                    wq[p][j][1] = __ldg(reinterpret_cast<const uint4 *>(wrow[j] + (size_t) (k0 + 8) * 2));
                }
            }
        }
    };

    // one step: x of ring slot p times the weights of ring slot p
    auto compute = [&](int p) {
        ik_s8 bhi[2], blo[2];
        #pragma unroll
        for (int ss = 0; ss < 2; ++ss) {
            const float4 a0 = xq[p][2 * ss], a1 = xq[p][2 * ss + 1];
            const float xv[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
            uint32_t hi[4], lo[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint16_t h0 = ik_bf16_rne(xv[2 * q]), h1 = ik_bf16_rne(xv[2 * q + 1]);
                const float r0 = xv[2 * q] - __uint_as_float((uint32_t) h0 << 16);
                const float r1 = xv[2 * q + 1] - __uint_as_float((uint32_t) h1 << 16);
                hi[q] = (uint32_t) h0 | ((uint32_t) h1 << 16);
                lo[q] = (uint32_t) ik_bf16_rne(r0) | ((uint32_t) ik_bf16_rne(r1) << 16);
            }
            bhi[ss] = __builtin_bit_cast(ik_s8, make_uint4(hi[0], hi[1], hi[2], hi[3]));
            blo[ss] = __builtin_bit_cast(ik_s8, make_uint4(lo[0], lo[1], lo[2], lo[3]));
        }
        #pragma unroll
        for (int j = 0; j < RT; ++j) {
            if constexpr (ML8) {
                const uint4 v = wq[p][j][0];
                ik_s8 af[2];
                af[0] = __builtin_bit_cast(ik_s8, make_uint4(ik_e4m3x2_bf16<0>(v.x), ik_e4m3x2_bf16<2>(v.x),
                                                             ik_e4m3x2_bf16<0>(v.y), ik_e4m3x2_bf16<2>(v.y)));
                af[1] = __builtin_bit_cast(ik_s8, make_uint4(ik_e4m3x2_bf16<0>(v.z), ik_e4m3x2_bf16<2>(v.z),
                                                             ik_e4m3x2_bf16<0>(v.w), ik_e4m3x2_bf16<2>(v.w)));
                ik_f8 t;
                #pragma unroll
                for (int i = 0; i < 8; ++i) t[i] = 0.0f;
                #pragma unroll
                for (int ss = 0; ss < 2; ++ss) {
                    t = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af[ss], bhi[ss], t);
                    t = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af[ss], blo[ss], t);
                }
                // D row 8h + i carries the group scale of row 8h + i (held by lane 8h + i)
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[j][i] = fmaf(__shfl(sc[p][j], 8 * h + i, 32), t[i], acc[j][i]);
            } else {
                const ik_s8 af0 = __builtin_bit_cast(ik_s8, wq[p][j][0]);
                const ik_s8 af1 = __builtin_bit_cast(ik_s8, wq[p][j][1]);
                acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af0, bhi[0], acc[j]);
                acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af0, blo[0], acc[j]);
                acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af1, bhi[1], acc[j]);
                acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af1, blo[1], acc[j]);
            }
        }
    };

    // prologue: chunks 0..DEP-1; then each slot is consumed and refilled with the chunk DEP later
    #pragma unroll
    for (int p = 0; p < V3_DEP; ++p) load(p, p);
    for (int c0 = 0; c0 < nch; c0 += V3_DEP) {
        #pragma unroll
        for (int p = 0; p < V3_DEP; ++p) {
            const int c = c0 + p;
            if (c < nch) {
                compute(p);
                load(p, c + V3_DEP);
            }
        }
    }

    // reduce the waves' partial tiles in LDS (fixed order)
    #pragma unroll
    for (int j = 0; j < RT; ++j)
        #pragma unroll
        for (int i = 0; i < 8; ++i) s.red[wave][j * 16 + 8 * h + i][r] = acc[j][i];
    __syncthreads();
    for (int o = tid; o < RT * 16 * 16; o += V3_THREADS) {
        const int row = o >> 4, tok = o & 15, grow = bt * RT * 16 + row;
        if (tok < T && grow < sg.rows) {
            float v = 0.0f;
            #pragma unroll
            for (int w = 0; w < V3_WAVES; ++w) v += s.red[w][row][tok];
            float * yp = sg.y + (size_t) tok * sg.y_ld + grow;
            if (sg.accumulate) *yp += v; else *yp = v;
        }
    }
    __syncthreads();   // s.red is reused by the next block tile
}

// block vb.x of a vb.gx grid: block tiles vb.x, vb.x + gx, ... of the launch (persistent)
template <int RT>
__device__ __forceinline__ void rfp_gemv_v3_body(const RfpV3Args a, const rfp_vb & vb, rfp_gemv_v3_lds & s) {
    for (int tile = vb.x; tile < a.n_tiles; tile += vb.gx) {   // block-uniform
        int si = 0;
        #pragma unroll
        for (int i = 1; i < RFP_MAX_SEG; ++i)
            if (i < a.n_seg && tile >= a.tile_start[i]) si = i;
        rfp_seg sg = a.seg[0];
        int t0 = a.tile_start[0];
        #pragma unroll
        for (int i = 1; i < RFP_MAX_SEG; ++i)
            if (i == si) { sg = a.seg[i]; t0 = a.tile_start[i]; }
        const int bt = tile - t0;
        if (sg.wtype == RFP_W_ML8) v3_tile<true, RT>(sg, bt, a.T, threadIdx.x, s);
        else                       v3_tile<false, RT>(sg, bt, a.T, threadIdx.x, s);
    }
}

} // namespace
