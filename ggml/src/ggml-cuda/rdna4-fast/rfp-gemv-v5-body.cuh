// rfp-gemv-v5-body.cuh -- IKF_GEMV_V5=1 variant of the default WMMA GEMV (ik_wm_tile_old, MODE 0 in rfp-gemv-body.cuh).
// Same math and the same per-accumulator summation order as ik_wm_tile_old, so the output is bit-identical. Two changes
// to the memory pipeline:
//   PF:  the weight stream is double-buffered. The loads of batch b+1 are issued before the compute of batch b, so a
//        wave has its next weights in flight while it converts and multiplies the current ones (old: load, wait, compute).
//   NTL: weight loads are non-temporal (streamed once, evict-first), so the ~21 MB weight stream does not evict the
//        activations, which every block re-reads from L2 at every K step.
// Batches are IK_V5_C = 2 steps (old: 3) so that the second buffer stays within the 6-waves-per-SIMD register budget.
// Launched only from rfp_gemv_wmma (rfp-gemv.cu), and never while recording (the runner has no V5 body).
// Knobs (read once): IKF_GEMV_V5_PF (default 1), IKF_GEMV_V5_NT (default 1).

#pragma once

#include "rfp-gemv-body.cuh"

#include <cstdlib>

namespace {

constexpr int IK_V5_C = 2;   // steps per batch (old: IK_WM_C = 3)

template <bool NTL>
__device__ __forceinline__ uint4 ik_v5_ldw(const uint8_t * p) {
    if constexpr (NTL) return ik_ld_w16_nt(p);
    else               return __ldg(reinterpret_cast<const uint4 *>(p));
}

template <bool ML8, int NT, bool PF, bool NTL>
__device__ __forceinline__ void ik_wm_tile_v5(const rfp_seg & sg, int bt, int T_, int tid,
                                              float * s_red, int kk, int ks, int part0, int ctr_id, int & s_last, float * wm_part, unsigned int * wm_ctr) {
    constexpr int TOKW = 16 * NT;                      // tokens of the block
    constexpr int SR   = 16 + 1;                       // s_red row stride (one 16-token tile, padded)
    const int wave = tid >> 5, lane = tid & 31;
    const int r = lane & 15, h = lane >> 4;            // A: row r of a tile, K half h. B: token r, K half h.
    const int K = sg.K, nst_all = K / 32;
    const int per = (nst_all + ks - 1) / ks;
    const int st_lo = kk * per, nst = min(nst_all, st_lo + per);   // this block's K steps [st_lo, nst)
    ik_f8 acc[NT][IK_WM_RT];
    const uint8_t * wrow[IK_WM_RT];
    const uint16_t * scrow[IK_WM_RT];
    bool rv[IK_WM_RT];
    #pragma unroll
    for (int j = 0; j < IK_WM_RT; ++j) {
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[n][j][i] = 0.0f;
        }
        const int row = (bt * IK_WM_RT + j) * 16 + r;
        rv[j] = row < sg.rows;
        const int rr = rv[j] ? row : 0;
        wrow[j] = static_cast<const uint8_t *>(sg.W) + (size_t) rr * K * (ML8 ? 1 : 2);
        scrow[j] = ML8 ? reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(sg.W) + (size_t) sg.rows * K)
                         + (size_t) rr * (K / 32) : nullptr;
    }
    bool xv_ok[NT];
    const float * xr[NT];
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        xv_ok[n] = n * 16 + r < T_;
        xr[n] = sg.x + (size_t) (xv_ok[n] ? n * 16 + r : 0) * sg.x_ld;
    }

    // weight buffer of one batch: IK_V5_C steps x IK_WM_RT row tiles. [..][0] is the ML8 16-byte group or the first bf16
    // half; [..][1] the second bf16 half (bf16 only).
    struct wbuf {
        uint4 wq[IK_V5_C][IK_WM_RT][2];
        float sc[IK_V5_C][IK_WM_RT];
    };

    // loads of the batch starting at step s0 (steps s0 + c * 8). Inactive steps load zeros (contribute exactly 0).
    auto issue = [&](int s0, wbuf & b) {
        #pragma unroll
        for (int c = 0; c < IK_V5_C; ++c) {
            const int st = s0 + c * RFP_GEMV_WAVES;
            #pragma unroll
            for (int j = 0; j < IK_WM_RT; ++j) {
                b.sc[c][j] = 1.0f;
                b.wq[c][j][0] = make_uint4(0u, 0u, 0u, 0u);
                b.wq[c][j][1] = make_uint4(0u, 0u, 0u, 0u);
                if (st < nst && rv[j]) {
                    const int k0 = st * 32 + 16 * h;
                    if (ML8) {
                        b.wq[c][j][0] = ik_v5_ldw<NTL>(wrow[j] + k0);
                        b.sc[c][j] = rfpg_h2f(scrow[j][st]);
                    } else {
                        b.wq[c][j][0] = ik_v5_ldw<NTL>(wrow[j] + (size_t) k0 * 2);
                        b.wq[c][j][1] = ik_v5_ldw<NTL>(wrow[j] + (size_t) (k0 + 8) * 2);
                    }
                }
            }
        }
    };

    // compute of the batch starting at step s0 from its loaded weights: the activations are loaded here (as in
    // ik_wm_tile_old), then one bf16 hi/lo WMMA pair per 16-K sub-step and row tile.
    auto compute = [&](int s0, const wbuf & b) {
        #pragma unroll
        for (int c = 0; c < IK_V5_C; ++c) {
            const int st = s0 + c * RFP_GEMV_WAVES;
            const bool act = st < nst;
            const int k0 = st * 32 + 16 * h;
            ik_s8 bhi[NT][2], blo[NT][2];
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                #pragma unroll
                for (int ss = 0; ss < 2; ++ss) {
                    float xv[8];
                    if (xv_ok[n] && act) {
                        const float4 * xp = reinterpret_cast<const float4 *>(xr[n] + k0 + 8 * ss);
                        const float4 a0 = __ldg(xp), a1 = __ldg(xp + 1);
                        xv[0] = a0.x; xv[1] = a0.y; xv[2] = a0.z; xv[3] = a0.w;
                        xv[4] = a1.x; xv[5] = a1.y; xv[6] = a1.z; xv[7] = a1.w;
                    } else {
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) xv[e] = 0.0f;
                    }
                    uint32_t hi[4], lo[4];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint16_t h0 = ik_bf16_rne(xv[2 * q]), h1 = ik_bf16_rne(xv[2 * q + 1]);
                        const float r0 = xv[2 * q] - __uint_as_float((uint32_t) h0 << 16);
                        const float r1 = xv[2 * q + 1] - __uint_as_float((uint32_t) h1 << 16);
                        hi[q] = (uint32_t) h0 | ((uint32_t) h1 << 16);
                        lo[q] = (uint32_t) ik_bf16_rne(r0) | ((uint32_t) ik_bf16_rne(r1) << 16);
                    }
                    bhi[n][ss] = __builtin_bit_cast(ik_s8, make_uint4(hi[0], hi[1], hi[2], hi[3]));
                    blo[n][ss] = __builtin_bit_cast(ik_s8, make_uint4(lo[0], lo[1], lo[2], lo[3]));
                }
            }
            #pragma unroll
            for (int j = 0; j < IK_WM_RT; ++j) {
                ik_s8 af[2];
                if (ML8) {
                    const uint4 v = b.wq[c][j][0];
                    af[0] = __builtin_bit_cast(ik_s8, make_uint4(ik_e4m3x2_bf16<0>(v.x), ik_e4m3x2_bf16<2>(v.x),
                                                                 ik_e4m3x2_bf16<0>(v.y), ik_e4m3x2_bf16<2>(v.y)));
                    af[1] = __builtin_bit_cast(ik_s8, make_uint4(ik_e4m3x2_bf16<0>(v.z), ik_e4m3x2_bf16<2>(v.z),
                                                                 ik_e4m3x2_bf16<0>(v.w), ik_e4m3x2_bf16<2>(v.w)));
                    ik_f8 t[NT];
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) t[n][i] = 0.0f;
                        #pragma unroll
                        for (int ss = 0; ss < 2; ++ss) {
                            t[n] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af[ss], bhi[n][ss], t[n]);
                            t[n] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af[ss], blo[n][ss], t[n]);
                        }
                    }
                    // D rows 8h + i: scale of that row (held by lane 8h + i)
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float scl = __shfl(b.sc[c][j], 8 * h + i, 32);
                        #pragma unroll
                        for (int n = 0; n < NT; ++n) acc[n][j][i] = fmaf(scl, t[n][i], acc[n][j][i]);
                    }
                } else {
                    af[0] = __builtin_bit_cast(ik_s8, b.wq[c][j][0]);
                    af[1] = __builtin_bit_cast(ik_s8, b.wq[c][j][1]);
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        #pragma unroll
                        for (int ss = 0; ss < 2; ++ss) {
                            acc[n][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af[ss], bhi[n][ss], acc[n][j]);
                            acc[n][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af[ss], blo[n][ss], acc[n][j]);
                        }
                    }
                }
            }
        }
    };

    constexpr int stride = RFP_GEMV_WAVES * IK_V5_C;   // K steps per wave per batch
    int s0 = st_lo + wave;
    if constexpr (!PF) {
        wbuf b0;
        for (; s0 < nst; s0 += stride) {
            issue(s0, b0);
            compute(s0, b0);
        }
    } else {
        wbuf b0, b1;
        if (s0 < nst) issue(s0, b0);
        for (; s0 < nst; s0 += stride) {
            const int nx = s0 + stride;
            if (nx < nst) issue(nx, b1);               // next batch in flight during this compute
            compute(s0, b0);
            b0 = b1;
        }
    }

    // D: lane holds token r of each N tile n (column r), rows 8h + i of each row tile j. Same reduction as
    // ik_wm_tile_old: the N tiles one at a time through s_red, each output summed over the 8 waves in wave order.
    constexpr int NO = IK_WM_RT * 16 * TOKW;           // outputs of the block: row x token
    float * pp = ks > 1 ? wm_part + ((size_t) part0 + kk) * NO : nullptr;   // this K range's partial (ks > 1)
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        if (n > 0) __syncthreads();                    // tile n-1 fully read before s_red is overwritten
        #pragma unroll
        for (int j = 0; j < IK_WM_RT; ++j)
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                s_red[(wave * IK_WM_RT * 16 + j * 16 + 8 * h + i) * SR + r] = acc[n][j][i];
        __syncthreads();
        for (int o = tid; o < IK_WM_RT * 16 * 16; o += RFP_GEMV_THREADS) {
            const int orow = o / 16, tk = n * 16 + o % 16;   // output row, token
            float v = 0.0f;
            #pragma unroll
            for (int w = 0; w < RFP_GEMV_WAVES; ++w) v += s_red[(w * IK_WM_RT * 16 + orow) * SR + o % 16];
            if (ks > 1) {
                pp[orow * TOKW + tk] = v;
            } else {
                const int grow = bt * IK_WM_RT * 16 + orow;
                if (tk < T_ && grow < sg.rows) {
                    float * yp = sg.y + (size_t) tk * sg.y_ld + grow;
                    if (sg.accumulate) *yp += v; else *yp = v;
                }
            }
        }
    }
    if (ks > 1) {
        // the last arriving block of the tile sums the ks partials in order
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const unsigned int prev = atomicAdd(&wm_ctr[ctr_id], 1u);
            s_last = prev + 1u == (unsigned int) ks;
        }
        __syncthreads();
        if (!s_last) return;
        __threadfence();
        for (int o = tid; o < NO; o += RFP_GEMV_THREADS) {
            const int orow = o / TOKW, tok = o % TOKW;
            const int grow = bt * IK_WM_RT * 16 + orow;
            if (tok < T_ && grow < sg.rows) {
                float v = 0.0f;
                for (int q = 0; q < ks; ++q) v += ((const volatile float *) wm_part)[((size_t) part0 + q) * NO + o];
                float * yp = sg.y + (size_t) tok * sg.y_ld + grow;
                if (sg.accumulate) *yp += v; else *yp = v;
            }
        }
        if (tid == 0) wm_ctr[ctr_id] = 0u;
    }
}

// block -> (segment, row tile, K range), as rfp_gemv_wmma_body_nt; one tile body (no MODE dispatch)
template <int NT, bool PF, bool NTL, class L>
__device__ __forceinline__ void rfp_gemv_wmma_v5_body(const RfpWmmaArgs a, int T, const rfp_vb & vb, L & s) {
    float * const wm_part = a.wm_part ? a.wm_part : ik_wm_part;
    unsigned int * const wm_ctr = a.wm_ctr ? a.wm_ctr : ik_wm_ctr;
    const int blk = vb.x;
    if (blk >= a.n_tiles) return;
    int seg_i = 0;
    #pragma unroll
    for (int i = 1; i < RFP_MAX_SEG; ++i)
        if (i < a.n_seg && blk >= a.tile_start[i]) seg_i = i;
    rfp_seg sg = a.seg[0];
    int b0 = a.tile_start[0], ks = a.ks[0], part0 = a.part0[0], ctr0 = a.ctr0[0];
    #pragma unroll
    for (int i = 1; i < RFP_MAX_SEG; ++i)
        if (i == seg_i) { sg = a.seg[i]; b0 = a.tile_start[i]; ks = a.ks[i]; part0 = a.part0[i]; ctr0 = a.ctr0[i]; }
    const int local = blk - b0, bt = local / ks, kk = local % ks;
    const int pb = part0 + bt * ks, cb = ctr0 + bt;
    if (sg.wtype == RFP_W_ML8) ik_wm_tile_v5<true, NT, PF, NTL>(sg, bt, T, threadIdx.x, s.s_red, kk, ks, pb, cb, s.s_last, wm_part, wm_ctr);
    else                       ik_wm_tile_v5<false, NT, PF, NTL>(sg, bt, T, threadIdx.x, s.s_red, kk, ks, pb, cb, s.s_last, wm_part, wm_ctr);
}

template <int NT, bool PF, bool NTL>
__global__ void __launch_bounds__(RFP_GEMV_THREADS) rfp_gemv_wmma_v5_kernel(const RfpWmmaArgs a, int T) {
    __shared__ rfp_gemv_wmma_lds_nt<NT> s;
    rfp_gemv_wmma_v5_body<NT, PF, NTL>(a, T, rfp_vb_hw(), s);
}

// host side: picks the PF / NT variant from the env knobs (read once per process)
template <int NT>
void rfp_gemv_wmma_v5_launch(unsigned grid, const RfpWmmaArgs & w, int T, hipStream_t st) {
    static const bool pf  = [] { const char * e = getenv("IKF_GEMV_V5_PF"); return !e || atoi(e) != 0; }();
    static const bool ntl = [] { const char * e = getenv("IKF_GEMV_V5_NT"); return !e || atoi(e) != 0; }();
    if (pf && ntl)
        hipLaunchKernelGGL((rfp_gemv_wmma_v5_kernel<NT, true, true>), dim3(grid), dim3(RFP_GEMV_THREADS), 0, st, w, T);
    else if (pf)
        hipLaunchKernelGGL((rfp_gemv_wmma_v5_kernel<NT, true, false>), dim3(grid), dim3(RFP_GEMV_THREADS), 0, st, w, T);
    else if (ntl)
        hipLaunchKernelGGL((rfp_gemv_wmma_v5_kernel<NT, false, true>), dim3(grid), dim3(RFP_GEMV_THREADS), 0, st, w, T);
    else
        hipLaunchKernelGGL((rfp_gemv_wmma_v5_kernel<NT, false, false>), dim3(grid), dim3(RFP_GEMV_THREADS), 0, st, w, T);
}

} // namespace
