// ik-gemv-stream.cuh -- IKF_GEMV_STREAM=1: register-resident-x streaming GEMV (used by ik-gemv.cu), T = 1..6.
//
// Work item = one wave. A wave owns one segment and the units wid, wid + nw, wid + 2 nw, ... of it (nw = waves of the
// segment). Unit = one row (ROW / SPLIT segments) or one group of 32 / nch rows (GROUP segments). Neighbouring waves
// read neighbouring rows. No LDS, no barrier: every wave is independent.
//   - x: each lane loads its own chunks once per wave into registers. ROW: chunk c = u * 32 + lane for steps u < NU.
//     GROUP: chunk c = lane % nch. The chunks do not depend on the row, so they stay in registers for all units.
//   - weights: double buffer. The loads of unit i+1 are issued before the FMAs of unit i (depth 2, nontemporal).
//   - per unit: same FMA expression, lane -> chunk map and step order as ik-gemv-body.cuh (ROW / GROUP), butterfly
//     reduction and stores. Results are expected to be bit-identical to the scalar path.
// Register budget per lane: x = 16 * TT * NU floats (ML8), plus 2 weight buffers. Host gate: TT * NU <= 6.
// Host gates (ikf_gemv_multi_stream in ik-gemv.cu): TT * NU <= 6, NU = max ROW steps of the launch.

#pragma once

#include "ik-gemv-body.cuh"

namespace {

constexpr int IKS_TTNU_MAX = 6;      // TT * NU budget (96 fp32 x values per lane at ML8)
constexpr int IKS_WAVES    = 8;      // waves per block

struct IkfStreamArgs {
    ikf_seg seg[IKF_MAX_SEG];
    int     tile_start[IKF_MAX_SEG + 1];   // first block of each segment; [n_seg] = n_tiles
    int     n_seg;
    int     n_tiles;
    int     wave_target;                   // max waves per segment
};

// units of a segment: rows (ROW / SPLIT) or row groups (GROUP). Host and device evaluate the same expression.
__host__ __device__ inline int ik_stream_units(int wtype, int rows, int K) {
    if (ik_mode(wtype, rows, K) == IK_MODE_GROUP) {
        const int rpw = 32 / (K / ik_el(wtype));
        return (rows + rpw - 1) / rpw;
    }
    return rows;
}

// one 16 B weight load, nontemporal (gfx12: expected th:TH_LOAD_NT, see the report)
typedef unsigned int ik_u32x4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 ik_ld_nt16(const void * p) {
    const ik_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const ik_u32x4 *>(const_cast<void *>(p)));
    return make_uint4(v.x, v.y, v.z, v.w);
}

// acc[t] (+)= dot(unpack(wv), xr[t][u]) for one chunk. Same expression as fma_chunk in ik-gemv-body.cuh.
template <int TT, int WT, int NU>
__device__ __forceinline__ void ik_fma_regs(const uint4 & wv, const float4 (&xr)[TT][NU][4], int u, float (&acc)[TT],
                                            float sc) {
    constexpr int EL = ik_wt<WT>::EL;
    float w[EL];
    unpack_w<WT>(wv, w);
    #pragma unroll
    for (int t = 0; t < TT; ++t) {
        float s = 0.0f;
        #pragma unroll
        for (int q = 0; q < EL / 4; ++q) {
            const float4 a = xr[t][u][q];
            s += w[4 * q] * a.x + w[4 * q + 1] * a.y + w[4 * q + 2] * a.z + w[4 * q + 3] * a.w;
        }
        if (WT == IKF_W_ML8) acc[t] = fmaf(sc, s, acc[t]);
        else                 acc[t] += s;
    }
}

// this lane's x chunks for all tokens, held in registers for the whole wave
template <int TT, int WT, int NU, bool G>
__device__ __forceinline__ void ik_load_x(const ikf_seg & sg, int lane, int nch, float4 (&xr)[TT][NU][4]) {
    constexpr int EL = ik_wt<WT>::EL;
    const int nsteps = (nch + 31) >> 5;
    #pragma unroll
    for (int u = 0; u < NU; ++u) {
        const int c = G ? lane % nch : u * 32 + lane;
        const bool ok = G ? (u == 0) : (u < nsteps && c < nch);
        #pragma unroll
        for (int t = 0; t < TT; ++t) {
            const float4 * xp = reinterpret_cast<const float4 *>(sg.x + (size_t) t * sg.x_ld + (size_t) c * EL);
            #pragma unroll
            for (int q = 0; q < EL / 4; ++q)
                xr[t][u][q] = ok ? __ldg(xp + q) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
}

// weight chunks (and ML8 scales) of one unit for this lane, all issued before any FMA
template <int WT, int NU, bool G>
__device__ __forceinline__ void ik_load_unit(const ikf_seg & sg, int unit, int lane, int nch, uint4 (&wv)[NU],
                                             float (&sc)[NU]) {
    constexpr int EL = ik_wt<WT>::EL;
    #pragma unroll
    for (int u = 0; u < NU; ++u) {
        wv[u] = make_uint4(0u, 0u, 0u, 0u);
        sc[u] = 1.0f;
    }
    if (G) {
        const int rpw = 32 / nch;
        const int row = unit * rpw + lane / nch;
        const int c = lane % nch;
        if (row < sg.rows) {
            wv[0] = ik_ld_nt16(wrow_ptr<WT>(sg.W, row, sg.K) + c);
            if (WT == IKF_W_ML8) sc[0] = ik_ml8_scale(sg.W, sg.rows, sg.K, row, c * EL);
        }
    } else {
        const int nsteps = (nch + 31) >> 5;
        const uint4 * wrow = wrow_ptr<WT>(sg.W, unit, sg.K);
        #pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int c = u * 32 + lane;
            if (u < nsteps && c < nch) {
                wv[u] = ik_ld_nt16(wrow + c);
                if (WT == IKF_W_ML8) sc[u] = ik_ml8_scale(sg.W, sg.rows, sg.K, unit, c * EL);
            }
        }
    }
}

// FMAs of one unit and its stores (row, group or chunk sums as in ik-gemv-body.cuh)
template <int TT, int WT, int NU, bool G>
__device__ __forceinline__ void ik_compute_unit(const ikf_seg & sg, int unit, int lane, int nch,
                                                const float4 (&xr)[TT][NU][4], const uint4 (&wv)[NU],
                                                const float (&sc)[NU]) {
    float acc[TT];
    #pragma unroll
    for (int t = 0; t < TT; ++t) acc[t] = 0.0f;
    if (G) {
        const int rpw = 32 / nch;
        const int row = unit * rpw + lane / nch;
        const int c = lane % nch;
        ik_fma_regs<TT, WT, NU>(wv[0], xr, 0, acc, sc[0]);
        reduce_group<TT>(acc, nch);
        store_group<TT>(sg, row, row < sg.rows, c, nch, acc);
    } else {
        const int nsteps = (nch + 31) >> 5;
        #pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int c = u * 32 + lane;
            if (u < nsteps && c < nch) ik_fma_regs<TT, WT, NU>(wv[u], xr, u, acc, sc[u]);
        }
        reduce_group<TT>(acc, 32);
        store_group<TT>(sg, unit, true, lane, 32, acc);
    }
}

// all units of one wave: unit ua computed while unit ub = ua + nw is in flight
template <int TT, int WT, int NU, bool G>
__device__ __forceinline__ void ik_stream_wave(const ikf_seg & sg, int wid, int nw, int units, int lane) {
    constexpr int EL = ik_wt<WT>::EL;
    const int nch = sg.K / EL;
    if (wid >= units) return;                      // wave-uniform
    float4 xr[TT][NU][4];
    uint4 wa[NU], wb[NU];
    float sa[NU], sb[NU];
    int ua = wid;
    ik_load_unit<WT, NU, G>(sg, ua, lane, nch, wa, sa);
    ik_load_x<TT, WT, NU, G>(sg, lane, nch, xr);
    while (true) {
        const int ub = ua + nw;
        if (ub >= units) {
            ik_compute_unit<TT, WT, NU, G>(sg, ua, lane, nch, xr, wa, sa);
            break;
        }
        ik_load_unit<WT, NU, G>(sg, ub, lane, nch, wb, sb);
        ik_compute_unit<TT, WT, NU, G>(sg, ua, lane, nch, xr, wa, sa);
        const int uc = ub + nw;
        if (uc >= units) {
            ik_compute_unit<TT, WT, NU, G>(sg, ub, lane, nch, xr, wb, sb);
            break;
        }
        ik_load_unit<WT, NU, G>(sg, uc, lane, nch, wa, sa);
        ik_compute_unit<TT, WT, NU, G>(sg, ub, lane, nch, xr, wb, sb);
        ua = uc;
    }
}

template <int TT, int WT, int NU>
__device__ __forceinline__ void ik_stream_seg(const ikf_seg & sg, bool is_group, int wid, int nw, int units, int lane) {
    if (is_group) ik_stream_wave<TT, WT, NU, true>(sg, wid, nw, units, lane);
    else          ik_stream_wave<TT, WT, NU, false>(sg, wid, nw, units, lane);
}

} // namespace
