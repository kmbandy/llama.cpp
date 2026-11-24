// rfp-gemv-v4-body.cuh -- IKF_GEMV_V4: row-blocked exact-fp32 scalar GEMV for ML8_FP8 segments, T = 1..16.
// Included by inkling/ik-gemv.cu AFTER ik-gemv-body.cuh (uses its ik_tile, unpack_w, ik_h2f, reduce_group, store_group).
//
// What changes against ikf_gemv_multi_body (ROW mode, ML8):
//   1. R rows per wave (R = 1, 2, 4 chosen per launch on the host, stored per segment in IkfV4Args::rpw). The x
//      loads (fp32, 4x the weight bytes per element) are shared by the R rows: x traffic through L0 / TA per weight
//      byte drops by R. T tokens x R rows accumulators per lane.
//   2. Every weight + scale load of the wave (R rows x all steps of a batch of IK4_SB steps, INCLUDING the K tail
//      step of K = 2304 etc.) is issued before the first FMA. The old row_dot loaded the tail step after the FMAs of
//      the first batch (a second dependent memory round trip per row when K % 512 != 0).
//   3. 2x the bytes in flight per wave for R = 2 (ML8 had half of what BF16 lm_head had per wave: 2.3 KB vs 4.6 KB).
// Numerics: bit-identical to ikf_gemv_multi_scalar (same lane -> chunk map, same per-lane step order, same
// expression s += w0*x0 + w1*x1 + w2*x2 + w3*x3 per float4, acc = fmaf(sc, s, acc), same butterfly reduction order,
// same stores). Segments that are not ML8 ROW mode (BF16 / F32 / GROUP / SPLIT, rpw == 0) run the legacy ik_tile.

#pragma once

#include "../inkling/ik-gemv-body.cuh"

namespace {

constexpr int IK4_SB = 6;                  // steps (32 lanes x 16 B) per load batch: K = 3072 in ONE batch, 2304 -> 5 steps

struct IkfV4Args {
    IkfGemvArgs a;                         // same tile map as the scalar path, except rpw > 0 segments (see below)
    int rpw[IKF_MAX_SEG];                  // rows per wave of the segment (ML8 ROW mode: 1, 2, 4), 0 = legacy tile
};

// tile = 8 waves x R rows. Wave-uniform early exit past sg.rows.
template <int TT, int R>
__device__ __forceinline__ void ik4_ml8_rows(const ikf_seg & sg, int local, int wave, int lane) {
    const int row0 = (local * IK_GEMV_WAVES + wave) * R;
    if (row0 >= sg.rows) return;
    const int K = sg.K, nch = K >> 4, nsteps = (nch + 31) >> 5, x_ld = sg.x_ld;
    const uint8_t * Wb = static_cast<const uint8_t *>(sg.W);
    const uint16_t * scb = reinterpret_cast<const uint16_t *>(Wb + (size_t) sg.rows * K);
    const uint4 * wrow[R];
    const uint16_t * srow[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = min(row0 + r, sg.rows - 1);          // clamped rows read valid memory and are not stored
        wrow[r] = reinterpret_cast<const uint4 *>(Wb + (size_t) rr * K);
        srow[r] = scb + (size_t) rr * (K >> 5);
    }
    float acc[R][TT];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < TT; ++t) acc[r][t] = 0.0f;

    for (int s0 = 0; s0 < nsteps; s0 += IK4_SB) {
        uint4 wv[IK4_SB][R];
        float sc[IK4_SB][R];
        #pragma unroll
        for (int u = 0; u < IK4_SB; ++u) {
            const int c = (s0 + u) * 32 + lane;              // 16 B chunk of the row (16 e4m3 elements)
            if (s0 + u < nsteps && c < nch) {
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    wv[u][r] = __ldg(wrow[r] + c);
                    sc[u][r] = ik_h2f(__ldg(srow[r] + (c >> 1)));   // scale of element 16c = group c / 2
                }
            }
        }
        #pragma unroll
        for (int u = 0; u < IK4_SB; ++u) {
            const int c = (s0 + u) * 32 + lane;
            if (s0 + u < nsteps && c < nch) {
                float w[R][16];
                #pragma unroll
                for (int r = 0; r < R; ++r) unpack_w<IKF_W_ML8>(wv[u][r], w[r]);
                const float * xb = sg.x + (size_t) c * 16;
                #pragma unroll
                for (int t = 0; t < TT; ++t) {
                    const float4 * xp = reinterpret_cast<const float4 *>(xb + (size_t) t * x_ld);
                    float4 a[4];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) a[q] = __ldg(xp + q);
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float s = 0.0f;
                        #pragma unroll
                        for (int q = 0; q < 4; ++q)
                            s += w[r][4 * q] * a[q].x + w[r][4 * q + 1] * a[q].y + w[r][4 * q + 2] * a[q].z + w[r][4 * q + 3] * a[q].w;
                        acc[r][t] = fmaf(sc[u][r], s, acc[r][t]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        reduce_group<TT>(acc[r], 32);
        store_group<TT>(sg, row0 + r, row0 + r < sg.rows, lane, 32, acc[r]);
    }
}

template <int TT>
__device__ __forceinline__ void ikf_gemv_v4_body(const IkfV4Args a4, const rfp_vb & vb, ikf_gemv_multi_lds & s) {
    const int tile = vb.x;
    if (tile >= a4.a.n_tiles) return;                // also the RDNA4 pad block (block-uniform)

    int si = 0;
    #pragma unroll
    for (int i = 1; i < IKF_MAX_SEG; ++i)
        if (i < a4.a.n_seg && tile >= a4.a.tile_start[i]) si = i;

    ikf_seg sg = a4.a.seg[0];
    int seg_tile0 = a4.a.tile_start[0], rpw = a4.rpw[0];
    #pragma unroll
    for (int i = 1; i < IKF_MAX_SEG; ++i)
        if (i == si) { sg = a4.a.seg[i]; seg_tile0 = a4.a.tile_start[i]; rpw = a4.rpw[i]; }

    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int local = tile - seg_tile0;

    if (rpw > 0) {                                   // ML8 ROW mode, row-blocked (block-uniform branch)
        if (rpw == 1)                         ik4_ml8_rows<TT, 1>(sg, local, wave, lane);
        else if (rpw == 2)                    ik4_ml8_rows<TT, 2>(sg, local, wave, lane);
        else {
            if constexpr (TT * 4 <= 32)       ik4_ml8_rows<TT, 4>(sg, local, wave, lane);
            else                              ik4_ml8_rows<TT, 2>(sg, local, wave, lane);   // host never picks R=4 here
        }
        return;
    }
    const int mode = ik_mode(sg.wtype, sg.rows, sg.K);
    if (sg.wtype == IKF_W_BF16)     ik_tile<TT, IKF_W_BF16>(sg, mode, local, tid, lane, wave, s.s_red);
    else if (sg.wtype == IKF_W_ML8) ik_tile<TT, IKF_W_ML8>(sg, mode, local, tid, lane, wave, s.s_red);
    else                            ik_tile<TT, IKF_W_F32>(sg, mode, local, tid, lane, wave, s.s_red);
}

} // namespace
