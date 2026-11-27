// rfp-gemv-mlp-body.cuh -- IKF_GEMV_MLP=1 variant of the default WMMA GEMV (ik_wm_tile_old, MODE 0 in rfp-gemv-body.cuh),
// T 17..32 (NT = 2) only. Same math and the same per-accumulator summation order as ik_wm_tile_old (each wave visits its
// K steps in ascending order, one WMMA chain per (step, row tile, token tile)), so the output is bit-identical.
//
// Memory pipeline (the point of this variant):
//   - Every load of a batch is issued unconditionally: no per-step branch around the loads. Out-of-range steps and rows
//     read a valid address (the last K step / row 0) and their contribution is zeroed in compute() by a select on the
//     loaded value (weights, activations) and on the scale (1.0, as in MODE 0). A zero weight times a finite x is an
//     exact zero, so the accumulators see the same values as MODE 0.
//   - Weights, group scales and activations of a batch are loaded as raw values: W (uint4 per row tile / half), sc
//     (uint16), x (float4). Conversions (e4m3 -> bf16, x -> bf16 hi/lo, h2f of the scale) run in compute(), so a wave
//     never waits for a load in the issue phase.
//   - Double buffer over batches: the loads of batch b+1 are issued before the compute of batch b. The loads are in
//     order, so compute(b) waits only for the oldest batch: s_wait_loadcnt = number of loads of one batch (12 * C).
//   - The batch is C steps (template, IKF_GEMV_MLP_C, default 1). Loads per batch = 12 C (ML8: W 2C, sc 2C, x 8C; bf16:
//     W 4C, x 8C). The double buffer holds two copies of the raw batch: about 42 VGPR per step for NT = 2, so C = 1 fits
//     the ~200 VGPR budget; C = 2 and C = 3 are instantiated for measurement and will exceed it (see the report).
// Launched only from rfp_gemv_wmma (rfp-gemv.cu), and never while recording (the runner has no MLP body).

#pragma once

#include "rfp-gemv-body.cuh"

#include <cstdlib>

namespace {

// raw loaded values of one batch of C steps (steps s0 + c * RFP_GEMV_WAVES)
template <bool ML8, int C, int RT>
struct ik_mlp_wbuf {
    uint4    w[C][RT][ML8 ? 1 : 2];         // ML8: 16 e4m3 bytes in one uint4; bf16: two 16 B halves
    uint16_t s[C][RT];                      // ML8: raw f16 group scale (converted in compute)
};
template <int NT, int C>
struct ik_mlp_xbuf {
    float4 v[C][NT][2][2];                  // [step][token tile][K sub-step][half of its 8 floats]
};

// RT: 16-row tiles per wave (IK_WM_RT = 2 by default; 4 for ML8 segments with IKF_GEMV_ML8_RT4=1). The activation
// split (x -> bf16 hi + lo, the bulk of the VALU work of a K step) is shared by the RT row tiles of a wave, so RT = 4
// halves it per weight byte. Every row's operands, WMMA order, K split (ks is computed for 32-row tiles by the host
// either way) and reduction order are those of RT = 2: same bits.
template <bool ML8, int NT, int C, int RT = IK_WM_RT>
__device__ __forceinline__ bool ik_wm_tile_mlp(const rfp_seg & sg, int bt, int T_, int tid, float * s_red, int kk, int ks,
                                               int part0, int ctr_id, int & s_last, float * wm_part, unsigned int * wm_ctr) {
    constexpr int TOKW = 16 * NT;                      // tokens of the block
    constexpr int SR   = 16 + 1;                       // s_red row stride (one 16-token tile, padded)
    const int wave = tid >> 5, lane = tid & 31;
    const int r = lane & 15, h = lane >> 4;            // A: row r of a tile, K half h. B: token r, K half h.
    const int K = sg.K, nst_all = K / 32;
    const int per = (nst_all + ks - 1) / ks;
    const int st_lo = kk * per, nst = min(nst_all, st_lo + per);   // this block's K steps [st_lo, nst)
    ik_f8 acc[NT][RT];
    const uint8_t * wrow[RT];
    const uint16_t * scrow[RT];
    bool rv[RT];
    #pragma unroll
    for (int j = 0; j < RT; ++j) {
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[n][j][i] = 0.0f;
        }
        const int row = (bt * RT + j) * 16 + r;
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

    using WB = ik_mlp_wbuf<ML8, C, RT>;
    using XB = ik_mlp_xbuf<NT, C>;

    // all loads of the batch starting at step s0: unconditional. A step past nst_all - 1 reads the last K step (valid
    // address); compute() zeroes its contribution. Raw values only: no conversion and no use here.
    auto issue = [&](int s0, WB & W, XB & X) {
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            const int stc = min(s0 + c * RFP_GEMV_WAVES, nst_all - 1);
            const int k0 = stc * 32 + 16 * h;
            #pragma unroll
            for (int j = 0; j < RT; ++j) {
                if constexpr (ML8) {
                    W.w[c][j][0] = __ldg(reinterpret_cast<const uint4 *>(wrow[j] + k0));
                    W.s[c][j] = __ldg(scrow[j] + stc);
                } else {
                    W.w[c][j][0] = __ldg(reinterpret_cast<const uint4 *>(wrow[j] + (size_t) k0 * 2));
                    W.w[c][j][1] = __ldg(reinterpret_cast<const uint4 *>(wrow[j] + (size_t) (k0 + 8) * 2));
                }
            }
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                #pragma unroll
                for (int ss = 0; ss < 2; ++ss) {
                    const float4 * xp = reinterpret_cast<const float4 *>(xr[n] + k0 + 8 * ss);
                    X.v[c][n][ss][0] = __ldg(xp);
                    X.v[c][n][ss][1] = __ldg(xp + 1);
                }
            }
        }
    };

    // compute of the batch starting at step s0 from its raw values. Same operands and WMMA order as ik_wm_tile_old:
    // masked lanes / steps carry zero weights, zero activations and scale 1.0, which is what MODE 0 feeds for them.
    auto compute = [&](int s0, const WB & W, const XB & X) {
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            const int st = s0 + c * RFP_GEMV_WAVES;
            const bool act = st < nst;
            ik_s8 bhi[NT][2], blo[NT][2];
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                #pragma unroll
                for (int ss = 0; ss < 2; ++ss) {
                    const bool m = xv_ok[n] && act;
                    const float4 a0 = X.v[c][n][ss][0], a1 = X.v[c][n][ss][1];
                    float xv[8];
                    xv[0] = m ? a0.x : 0.0f; xv[1] = m ? a0.y : 0.0f; xv[2] = m ? a0.z : 0.0f; xv[3] = m ? a0.w : 0.0f;
                    xv[4] = m ? a1.x : 0.0f; xv[5] = m ? a1.y : 0.0f; xv[6] = m ? a1.z : 0.0f; xv[7] = m ? a1.w : 0.0f;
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
            for (int j = 0; j < RT; ++j) {
                const bool m = act && rv[j];           // MODE 0: weights and scale of this row are zero / 1.0 unless m
                ik_s8 af[2];
                if constexpr (ML8) {
                    const uint4 raw = W.w[c][j][0];
                    const uint4 v = m ? raw : make_uint4(0u, 0u, 0u, 0u);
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
                    const float scl_own = m ? rfpg_h2f(W.s[c][j]) : 1.0f;
                    // D rows 8h + i: scale of that row (held by lane 8h + i)
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float scl = __shfl(scl_own, 8 * h + i, 32);
                        #pragma unroll
                        for (int n = 0; n < NT; ++n) acc[n][j][i] = fmaf(scl, t[n][i], acc[n][j][i]);
                    }
                } else {
                    const uint4 v0 = m ? W.w[c][j][0] : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 v1 = m ? W.w[c][j][1] : make_uint4(0u, 0u, 0u, 0u);
                    af[0] = __builtin_bit_cast(ik_s8, v0);
                    af[1] = __builtin_bit_cast(ik_s8, v1);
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

    // double buffer over batches: batch A (steps s0, ...) is computed while batch B (s0 + STR, ...) is in flight.
    // Prefetch past nst is harmless (clamped addresses); the compute of a batch that starts at or past nst is skipped.
    constexpr int STR = RFP_GEMV_WAVES * C;            // K steps per wave per batch
    int s0 = st_lo + wave;
    if (s0 < nst) {
        WB wa, wb;
        XB xa, xb;
        issue(s0, wa, xa);
        for (; s0 < nst; s0 += 2 * STR) {
            issue(s0 + STR, wb, xb);
            compute(s0, wa, xa);
            issue(s0 + 2 * STR, wa, xa);
            if (s0 + STR < nst) compute(s0 + STR, wb, xb);
        }
    }

    // D: lane holds token r of each N tile n (column r), rows 8h + i of each row tile j. Same reduction as
    // ik_wm_tile_old: the N tiles one at a time through s_red, each output summed over the 8 waves in wave order.
    constexpr int NO = RT * 16 * TOKW;                 // outputs of the block: row x token
    constexpr int JC = IK_WM_RT;                       // row tiles per s_red pass (s_red holds IK_WM_RT tiles per wave)
    static_assert(RT % JC == 0, "RT must be a multiple of IK_WM_RT");
    // partial slots are 32-row units (IK_WM_RT tiles: NOS floats); a block of RT tiles owns RT / IK_WM_RT consecutive slots
    // per K range. part0 = slot of K range 0 of this tile.
    constexpr int NOS = IK_WM_RT * 16 * TOKW;
    constexpr int SPB = RT / IK_WM_RT;
    float * pp = ks > 1 ? wm_part + ((size_t) part0 + (size_t) kk * SPB) * NOS : nullptr;   // this K range's partial
    #pragma unroll
    for (int n = 0; n < NT; ++n) {
        #pragma unroll
        for (int j0 = 0; j0 < RT; j0 += JC) {
            if (n > 0 || j0 > 0) __syncthreads();      // previous pass fully read before s_red is overwritten
            #pragma unroll
            for (int j = 0; j < JC; ++j)
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    s_red[(wave * JC * 16 + j * 16 + 8 * h + i) * SR + r] = acc[n][j0 + j][i];
            __syncthreads();
            for (int o = tid; o < JC * 16 * 16; o += RFP_GEMV_THREADS) {
                const int orow = j0 * 16 + o / 16, tk = n * 16 + o % 16;   // output row (of the block), token
                float v = 0.0f;
                #pragma unroll
                for (int w = 0; w < RFP_GEMV_WAVES; ++w) v += s_red[(w * JC * 16 + o / 16) * SR + o % 16];
                if (ks > 1) {
                    pp[orow * TOKW + tk] = v;
                } else {
                    const int grow = bt * RT * 16 + orow;
                    if (tk < T_ && grow < sg.rows) {
                        float * yp = sg.y + (size_t) tk * sg.y_ld + grow;
                        if (sg.accumulate) *yp += v; else *yp = v;
                    }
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
        if (!s_last) return false;
        __threadfence();
        for (int o = tid; o < NO; o += RFP_GEMV_THREADS) {
            const int orow = o / TOKW, tok = o % TOKW;
            const int grow = bt * RT * 16 + orow;
            if (tok < T_ && grow < sg.rows) {
                float v = 0.0f;
                for (int q = 0; q < ks; ++q) v += ((const volatile float *) wm_part)[((size_t) part0 + (size_t) q * SPB) * NOS + o];
                float * yp = sg.y + (size_t) tok * sg.y_ld + grow;
                if (sg.accumulate) *yp += v; else *yp = v;
            }
        }
        if (tid == 0) wm_ctr[ctr_id] = 0u;
    }
    return true;   // this block wrote the final outputs of the tile
}

// block -> (segment, row tile, K range), as rfp_gemv_wmma_body_nt MODE 0; one tile body (no MODE dispatch)
// returns true in the block that wrote the final outputs of its tile (seg_o, bt_o: segment, 32-row tile)
template <int NT, int C, bool R4, class L>
__device__ __forceinline__ bool rfp_gemv_wmma_mlp_body(const RfpWmmaArgs a, int T, const rfp_vb & vb, L & s,
                                                       int * seg_o = nullptr, int * bt_o = nullptr) {
    float * const wm_part = a.wm_part ? a.wm_part : ik_wm_part;
    unsigned int * const wm_ctr = a.wm_ctr ? a.wm_ctr : ik_wm_ctr;
    const int blk = vb.x;
    if (blk >= a.n_tiles) return false;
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
    const int pb = part0 + bt * ks, cb = ctr0 + bt;   // RT = IK_WM_RT: one slot per K range
    if (seg_o) { *seg_o = seg_i; *bt_o = bt; }
    if (sg.wtype == RFP_W_ML8) {
        if constexpr (R4) return ik_wm_tile_mlp<true, NT, C, 4>(sg, bt, T, threadIdx.x, s.s_red, kk, ks, part0 + bt * ks * (4 / IK_WM_RT), cb, s.s_last, wm_part, wm_ctr);
        else              return ik_wm_tile_mlp<true, NT, C>(sg, bt, T, threadIdx.x, s.s_red, kk, ks, pb, cb, s.s_last, wm_part, wm_ctr);
    }
    return ik_wm_tile_mlp<false, NT, C>(sg, bt, T, threadIdx.x, s.s_red, kk, ks, pb, cb, s.s_last, wm_part, wm_ctr);
}

template <int NT, int C, bool R4 = false>
__global__ void __launch_bounds__(RFP_GEMV_THREADS) rfp_gemv_wmma_mlp_kernel(const RfpWmmaArgs a, int T) {
    IKF_KST_GUARD(IKF_KST_GEMV_MLP);
    __shared__ rfp_gemv_wmma_lds_nt<NT> s;
    rfp_gemv_wmma_mlp_body<NT, C, R4>(a, T, rfp_vb_hw(), s);
}

// host side: the batch size C from IKF_GEMV_MLP_C (read once per process), 1 by default. C is clamped to 1..3.
template <int NT>
void rfp_gemv_wmma_mlp_launch(unsigned grid, const RfpWmmaArgs & w, int T, hipStream_t st) {
    static const int c = [] { const char * e = getenv("IKF_GEMV_MLP_C"); const int v = e ? atoi(e) : 1; return v < 1 ? 1 : (v > 3 ? 3 : v); }();
    if (w.ml8_rt4) { hipLaunchKernelGGL((rfp_gemv_wmma_mlp_kernel<NT, 1, true>), dim3(grid), dim3(RFP_GEMV_THREADS), 0, st, w, T); return; }
    if (c == 3)      hipLaunchKernelGGL((rfp_gemv_wmma_mlp_kernel<NT, 3>), dim3(grid), dim3(RFP_GEMV_THREADS), 0, st, w, T);
    else if (c == 2) hipLaunchKernelGGL((rfp_gemv_wmma_mlp_kernel<NT, 2>), dim3(grid), dim3(RFP_GEMV_THREADS), 0, st, w, T);
    else             hipLaunchKernelGGL((rfp_gemv_wmma_mlp_kernel<NT, 1>), dim3(grid), dim3(RFP_GEMV_THREADS), 0, st, w, T);
}

} // namespace
