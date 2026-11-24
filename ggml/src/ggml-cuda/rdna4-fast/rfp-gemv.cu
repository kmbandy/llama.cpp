// rfp-gemv.cu -- dense weights on the matrix cores (rfp.h section 1): multi-token WMMA GEMV (T = 2..16, BF16 / ML8
// weights, split-K for low-row segments) and the ML8_FP8 in-place repack / bf16 dequant. Moved from the Inkling-2
// GEMV (ggml-cuda/inkling/ik-gemv.cu), same numerics. The bodies are in rfp-gemv-body.cuh.

#include "rfp.h"
#include "rfp-gemv-body.cuh"
#include "rfp-gemv-v3-body.cuh"
#include "rfp-gemv-v5-body.cuh"
#include "rfp-gemv-mlp-body.cuh"
#include "rfp-prog.h"
#include "rfp-ops.h"
#include "../inkling/ik-small-body.cuh"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace {

// Device ranges of a multi-segment GEMV launch over T tokens. Weights are read-only and are not listed. A launch with
// split-K segments (split_k) uses the shared partial / counter scratch (ik_wm_part, ik_wm_ctr) from slot 0: tagged, so
// two such launches never overlap.
void gemv_segs_rw(rfp_rw & rw, const rfp_seg * segs, int n_seg, int T, bool split_k) {
    for (int i = 0; i < n_seg; ++i) {
        const rfp_seg & sg = segs[i];
        rw.rn(sg.x, (size_t) T * sg.x_ld);
        if (sg.accumulate) rw.rn(sg.y, (size_t) T * sg.y_ld);
        rw.wn(sg.y, (size_t) T * sg.y_ld);
    }
    if (split_k) rw.wt(RFP_TAG_WM_PART).wt(RFP_TAG_WM_CTR);
}

// ---- ML8 repack (GGML_TYPE_ML8_FP8 blocks -> [rows][K] e4m3 | [rows][K/32] fp16) and dequant --------------------
__global__ void rfp_ml8_repack_kernel(const uint8_t * __restrict__ tmp, uint8_t * __restrict__ W, int rows, int K) {
    __shared__ rfp_ml8_repack_lds s;
    rfp_ml8_repack_body(rfp_ml8_repack_args{tmp, W, rows, K}, rfp_vb_hw(), s);
}

__global__ void rfp_ml8_to_bf16_kernel(const uint8_t * __restrict__ W, int rows, int K, uint16_t * __restrict__ w16) {
    __shared__ rfp_ml8_to_bf16_lds s;
    rfp_ml8_to_bf16_body(rfp_ml8_to_bf16_args{W, rows, K, w16}, rfp_vb_hw(), s);
}

// ---- WMMA multi-token GEMV (T = 2..32; NT = ceil(T / 16) token tiles) -----------------------------------------
// MODE: 0 old kernel, 1 / 2 v3 with RT = 4 / 8, 3 old kernel with the f16 path (IKF_GEMV_F16) (one kernel per variant,
// so each one's VGPR is its own)
template <int NT, int MODE>
__global__ void __launch_bounds__(RFP_GEMV_THREADS) rfp_gemv_wmma_kernel(const RfpWmmaArgs a, int T) {
    __shared__ rfp_gemv_wmma_lds_nt<NT> s;
    rfp_gemv_wmma_body_nt<NT, MODE>(a, T, rfp_vb_hw(), s);
}

// mode 3 prologue (IKF_GEMV_F16): x of the ML8 segments to f16, once per launch
__global__ void __launch_bounds__(RFP_GEMV_THREADS) rfp_x16_kernel(const RfpWmmaArgs a, int T) {
    rfp_x16_body(a, T, rfp_vb_hw());
}

// ---- multi-token GEMV v3 (IKF_GEMV_V3=1): body in rfp-gemv-v3-body.cuh -----------------------------------------
template <int RT>
__global__ void __launch_bounds__(V3_THREADS) rfp_gemv_v3_kernel(const RfpV3Args a) {
    __shared__ rfp_gemv_v3_lds s;
    rfp_gemv_v3_body<RT>(a, rfp_vb_hw(), s);
}

// IKF_WO_PMA: body A of ikf_post_mix (ik-small-body.cuh) for the 32 channels of row tile bt, all T tokens, run by the block
// that wrote the tile (ks = 1, or the last arriving block). Lane = channel, wave = tokens t = wave, wave + 8, ... Same
// arithmetic as ikf_post_mix_a_body, except the mix partials: reduced over the 32 lanes of one wave, so body B sums D / 32
// partials (a reordered f32 sum). The old history of a channel is read only here; it is written once, by the segment's
// last token, after every block-wide read (__syncthreads), as body B does it.
__device__ __forceinline__ void ikf_wo_pm_epi(const ikf_pm_p & a, int bt, int T, int tid) {
    const int wave = tid >> 5, lane = tid & 31;
    const int c = bt * 32 + lane;
    const int Lm1 = a.L - 1;
    const float cs = rsqrtf((float) (a.L + 1));
    for (int t = wave; t < T; t += RFP_GEMV_WAVES) {
        const ikf_mix_in m = ikf_mix_tok(a.m, t);
        const int D = m.D, ns = m.ns, nq = m.nq;
        int seq = 0, g0 = 0;
        if (a.ms) { seq = a.ms[t]; g0 = a.ms[IKF_MS_T + t]; }
        const int o = t - g0;
        const bool live = c < D;
        float sv[IKS_MAXS], q[IKS_MAXQ], mg[IKS_MAXQ];
        float tap[IKS_MAXL], lag[IKS_MAXL];
        float xc = 0.0f, rc = 0.0f;
        #pragma unroll
        for (int i = 0; i < IKS_MAXS; ++i) sv[i] = 0.0f;
        #pragma unroll
        for (int j = 0; j < IKS_MAXQ; ++j) { q[j] = 0.0f; mg[j] = 0.0f; }
        const float * hbase = a.st + (size_t) seq * a.conv_seq + (size_t) (a.ch_off + c) * Lm1;
        if (live) {
            xc = ikf_pm_xv(a, t, c, D);
            if (a.res) rc = a.res[(size_t) t * D + c];
            #pragma unroll
            for (int l = 0; l < IKS_MAXL; ++l) {
                tap[l] = 0.0f;
                lag[l] = 0.0f;
                if (l < a.L) {
                    tap[l] = a.w[(size_t) c * a.L + (a.L - 1 - l)];
                    if (l > 0) lag[l] = l <= o ? ikf_pm_xv(a, t - l, c, D) : hbase[Lm1 - (l - o)];
                }
            }
            lag[0] = xc;
            #pragma unroll
            for (int i = 0; i < IKS_MAXS - 1; ++i) {
                if (i < ns - 1) sv[i] = m.s[i][c];
            }
            #pragma unroll
            for (int j = 0; j < IKS_MAXQ; ++j) {
                if (j < nq) {
                    q[j] = m.q[j][c];
                    if (m.msg[j]) mg[j] = m.msg[j][c];
                }
            }
        }
        // stage 1: post conv of the channel (same arithmetic as ikf_post_mix_a_body)
        float zc = 0.0f;
        if (live) {
            float acc = xc;
            #pragma unroll
            for (int l = 0; l < IKS_MAXL; ++l) {
                if (l < a.L) acc += tap[l] * lag[l];
            }
            const float y = acc * cs;
            zc = a.res ? rc + y : y;
            a.z[(size_t) t * D + c] = zc;
            if (a.copy) a.copy[(size_t) t * D + c] = zc;
        }
        #pragma unroll
        for (int i = 0; i < IKS_MAXS; ++i) {
            if (i == ns - 1) sv[i] = zc;
        }
        // IKF_CONV_FOLD: conv steps of prefix o+1 (same window as the post conv)
        if (live && a.cs) {
            float * dst = a.cs + (size_t) seq * a.cs_seq + (size_t) o * a.cs_step + (size_t) (a.ch_off + c) * Lm1;
            #pragma unroll
            for (int l = 0; l < IKS_MAXL - 1; ++l) {
                if (l < Lm1) dst[Lm1 - 1 - l] = lag[l];
            }
        }
        // stage 2: mix partials of the channel, reduced over the 32 lanes (lane L ends with values 4L..4L+3)
        float v[IKS_PM_NV];
        ikf_pm_partial(sv, q, mg, ns, nq, v);
        ikf_rs_step128<16, 64>(v, lane);
        ikf_rs_step128<8, 32>(v, lane);
        ikf_rs_step128<4, 16>(v, lane);
        ikf_rs_step128<2, 8>(v, lane);
        ikf_rs_step128<1, 4>(v, lane);
        #pragma unroll
        for (int k = 0; k < 4; ++k) a.part[((size_t) t * a.npart + bt) * IKS_PM_NV + 4 * lane + k] = v[k];
    }
    __syncthreads();   // every lag read of the old history is done
    if (tid < 32) {
        const int cc = bt * 32 + tid;
        const int D = ikf_mix_tok(a.m, 0).D;
        for (int t = 0; t < T; ++t) {
            int seq = 0, g0 = 0, gn = T;
            if (a.ms) { seq = a.ms[t]; g0 = a.ms[IKF_MS_T + t]; gn = a.ms[2 * IKF_MS_T + t]; }
            if (t - g0 != gn - 1) continue;
            float * hbase = a.st + (size_t) seq * a.conv_seq + (size_t) (a.ch_off + cc) * Lm1;
            #pragma unroll
            for (int k = 0; k < IKS_MAXL - 1; ++k) {
                if (k < Lm1) {
                    const int jj = gn + k;   // as body B: [old history (Lm1) | segment inputs (gn)]
                    hbase[k] = jj < Lm1 ? hbase[jj] : a.x[(size_t) (g0 + jj - Lm1) * D + cc];
                }
            }
        }
    }
}

// one 32-channel tile per block (n_seg = 1, mode 0, ks as the plain launch): the tile GEMV, then ikf_wo_pm_epi by the block
// that wrote the final outputs of the tile
template <int NT>
__global__ void __launch_bounds__(RFP_GEMV_THREADS) rfp_gemv_wmma_pm_kernel(const RfpWmmaArgs a, int T, const ikf_pm_p pm) {
    __shared__ rfp_gemv_wmma_lds_nt<NT> s;
    const rfp_vb vb = rfp_vb_hw();
    if (!rfp_gemv_wmma_body_nt<NT, 0>(a, T, vb, s)) return;
    __syncthreads();
    ikf_wo_pm_epi(pm, (int) vb.x / a.ks[0], T, threadIdx.x);
}

} // namespace

// Block tile height: 16 * rt rows, rt in {4, 2, 1}. Picks the rt that minimizes ceil(tiles / slots) * rt (time model
// of the persistent grid: slots = CUs x IKF_GEMV_V3_BPC resident blocks, ties to the larger rt, which reuses x more).
// Persistent grid = min(tiles, slots). Not recordable in a runner program yet: returns false while recording.
extern "C" bool rfp_gemv_v3(const struct rfp_seg * segs, int n_seg, int T, hipStream_t st) {
    if (n_seg <= 0 || n_seg > RFP_MAX_SEG || T < 2 || T > 16 || !segs) return false;
    if (rfp_rec_active()) return false;
    for (int i = 0; i < n_seg; ++i) {
        const rfp_seg & sg = segs[i];
        const bool ok = (sg.wtype == RFP_W_BF16 || sg.wtype == RFP_W_ML8) && sg.rows > 0 && sg.K > 0 && sg.K % 32 == 0 &&
                        sg.W && sg.x && sg.y && ((uintptr_t) sg.W & 15) == 0 && ((uintptr_t) sg.x & 15) == 0 &&
                        (sg.x_ld & 3) == 0 && sg.x_ld >= sg.K && sg.y_ld >= sg.rows;
        if (!ok) return false;
    }

    static const int bpc = [] { const char * e = getenv("IKF_GEMV_V3_BPC"); return e ? std::max(1, atoi(e)) : 2; }();
    static const int ncu = [] {
        int dev = 0, n = 0;
        if (hipGetDevice(&dev) != hipSuccess || hipDeviceGetAttribute(&n, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess)
            return 64;
        return n > 0 ? n : 64;
    }();
    const int slots = ncu * bpc;
    auto tiles_of = [&](int rt) {
        int t = 0;
        for (int i = 0; i < n_seg; ++i) t += (segs[i].rows + 16 * rt - 1) / (16 * rt);
        return t;
    };
    int rt = 4;
    long best = -1;
    for (int cand : { 4, 2, 1 }) {
        const long cost = (long) ((tiles_of(cand) + slots - 1) / slots) * cand;
        if (best < 0 || cost < best) { best = cost; rt = cand; }
    }

    RfpV3Args a{};
    a.n_seg = n_seg;
    a.T = T;
    a.rt = rt;
    int tiles = 0;
    for (int i = 0; i < n_seg; ++i) {
        a.seg[i] = segs[i];
        a.tile_start[i] = tiles;
        tiles += (segs[i].rows + 16 * rt - 1) / (16 * rt);
    }
    a.tile_start[n_seg] = tiles;
    a.n_tiles = tiles;

    unsigned grid = (unsigned) std::min(tiles, slots);
    if (grid % 256 == 0) grid += 1;                    // RDNA4 grid.x % 256 pad, as the other launches
    switch (rt) {
        case 4:  hipLaunchKernelGGL(rfp_gemv_v3_kernel<4>, dim3(grid), dim3(V3_THREADS), 0, st, a); break;
        case 2:  hipLaunchKernelGGL(rfp_gemv_v3_kernel<2>, dim3(grid), dim3(V3_THREADS), 0, st, a); break;
        default: hipLaunchKernelGGL(rfp_gemv_v3_kernel<1>, dim3(grid), dim3(V3_THREADS), 0, st, a); break;
    }
    return hipGetLastError() == hipSuccess;
}

// impl of rfp_gemv_wmma. pm == null: 1 done, 0 failed (nothing launched on failure before the first launch). pm: the
// IKF_WO_PMA launch (rfp_gemv_wmma_pm): returns -1 before any launch when the shape is not supported (the caller then runs
// the plain path), else 1 / 0 (done / failed). pm is an ikf_pm_p (ik-small-body.cuh).
static int rfp_gemv_wmma_impl(const struct rfp_seg * segs, int n_seg, int T, hipStream_t st, const void * pm) {
    const int nope = pm ? -1 : 0;
    if (n_seg <= 0 || n_seg > RFP_MAX_SEG || T < 2 || T > 32 || !segs) return nope;
    if (pm && rfp_rec_active()) return -1;
    if (!pm) rfp_rec_seg_heavy(st);
    {
        bool ok = true;
        for (int i = 0; i < n_seg && ok; ++i) {
            const rfp_seg & sg = segs[i];
            ok = (sg.wtype == RFP_W_BF16 || sg.wtype == RFP_W_ML8) && sg.rows > 0 && sg.K > 0 && sg.K % 32 == 0 &&
                 (sg.wtype != RFP_W_ML8 || sg.K % 32 == 0) && sg.W && sg.x && sg.y && ((uintptr_t) sg.W & 15) == 0 &&
                 ((uintptr_t) sg.x & 15) == 0 && (sg.x_ld & 3) == 0 && sg.x_ld >= sg.K && sg.y_ld >= sg.rows;
        }
        if (ok) {
            // Default: the previous kernel (blocks of IK_WM_RT*16 rows, waves split K; split K for segments with fewer than
            // RFP_GEMV_MINB (32) row tiles). IKF_GEMV_WM_NEW=1: v3 (the old structure with RT 16-row tiles per block,
            // RFP_GEMV_RT = 4 (default) or 8; RT = 8 only for T <= 16); split K so that each segment gets
            // >= RFP_GEMV_WM_NEW_MINB (128) blocks, each K range >= 4 steps.
            static const bool wm_new = [] { const char * e = getenv("IKF_GEMV_WM_NEW"); return e && atoi(e) == 1; }();
            static const int rt_req = [] { const char * e = getenv("RFP_GEMV_RT"); return e ? atoi(e) : 4; }();
            static const int minb_old = [] { const char * e = getenv("RFP_GEMV_MINB"); return e ? atoi(e) : 32; }();
            static const int minb_new = [] { const char * e = getenv("RFP_GEMV_WM_NEW_MINB"); return e ? atoi(e) : 128; }();
            const int mode = !wm_new ? 0 : ((rt_req == 8 && T <= 16) ? 2 : 1);
            const int rtb = mode == 0 ? IK_WM_RT : (mode == 1 ? 4 : 8);      // 16-row tiles per block
            const int minb = wm_new ? minb_new : minb_old;
            const int br = rtb * 16;                                           // rows per block
            const int ks_div = wm_new ? 4 : RFP_GEMV_WAVES;                    // max K splits: nst / ks_div steps each
            // IKF_GEMV_F16=1: the old kernel (mode 0) runs as mode 3 (f16 path for the ML8 segments). Not while recording:
            // the runner has no prologue. The x of all ML8 segments must fit ik_x16, else mode 0 as before.
            static const bool f16_on = [] { const char * e = getenv("IKF_GEMV_F16"); return e && atoi(e) == 1; }();
            bool f16 = f16_on && mode == 0 && !rfp_rec_active();
            size_t x16_tot = 0;
            if (f16)
                for (int i = 0; i < n_seg; ++i)
                    if (segs[i].wtype == RFP_W_ML8) x16_tot += (size_t) T * segs[i].K;
            if (x16_tot > IK_X16_CAP) f16 = false;
            const int kmode = f16 ? 3 : mode;
            RfpWmmaArgs w{};
            w.n_seg = n_seg;
            w.mode = mode;
            // IKF_GEMV_ML8_RT4=1 (with IKF_GEMV_MLP): the MLP kernel runs ML8 segments in blocks of 4 row tiles (64 rows),
            // sharing the activation split over twice the rows. ks stays that of 32-row tiles, so the K ranges and the
            // per-row sums are unchanged (same bits). Only where the MLP kernel will run (mode 0, T 17..32, no f16 / V5 /
            // post-mix epilogue / runner recording).
            static const bool mlp_env = [] { const char * e = getenv("IKF_GEMV_MLP"); return e && atoi(e) == 1; }();
            static const bool rt4_env = [] { const char * e = getenv("IKF_GEMV_ML8_RT4"); return e && atoi(e) == 1; }();
            static const bool v5_env  = [] { const char * e = getenv("IKF_GEMV_V5"); return e && atoi(e) == 1; }();
            const bool rt4 = rt4_env && mlp_env && !v5_env && mode == 0 && !f16 && T > 16 && !pm && !rfp_rec_active();
            w.ml8_rt4 = rt4 ? 1 : 0;
            int tiles = 0, parts = 0, ctrs = 0, x16_cur = 0;
            size_t part_floats = 0;
            for (int i = 0; i < n_seg; ++i) {
                const bool seg4 = rt4 && segs[i].wtype == RFP_W_ML8;
                const int rt32 = (segs[i].rows + br - 1) / br;               // 32-row tiles: decides ks
                const int rt = seg4 ? (segs[i].rows + 4 * 16 - 1) / (4 * 16) : rt32;
                const int nst = segs[i].K / 32;
                int ks = 1;
                if (minb > 0 && rt32 < minb) ks = std::max(1, std::min(nst / ks_div, (minb + rt32 - 1) / rt32));
                w.x16_off[i] = -1;
                if (f16 && segs[i].wtype == RFP_W_ML8) { w.x16_off[i] = x16_cur; x16_cur += T * segs[i].K; }
                w.seg[i] = segs[i];
                w.tile_start[i] = tiles;
                w.ks[i] = ks;
                w.part0[i] = parts;
                w.ctr0[i] = ctrs;
                tiles += rt * ks;
                if (ks > 1) { parts += rt * ks * (seg4 ? 2 : 1); ctrs += rt; part_floats += (size_t) rt * ks * (seg4 ? 64 : br) * 16 * (T > 16 ? 2 : 1); }
            }
            const int nt = T > 16 ? 2 : 1;                       // 16-token N tiles of the launch
            // partial scratch: v3 at 128-row blocks and a full 4-segment launch needs ~2.2M floats at T 17..32
            if ((size_t) parts * br * 16 * nt > (1u << 22) || part_floats > (1u << 22) || ctrs > 8192) return nope;
            w.tile_start[n_seg] = tiles;
            w.n_tiles = tiles;
            unsigned grid = (unsigned) tiles;
            if (grid % 256 == 0) grid += 1;
            // IKF_GEMV_V5=1 (default off): the old kernel (mode 0) with the batch prefetch and non-temporal weight loads
            // (rfp-gemv-v5-body.cuh). Same numerics. Not while recording: the runner has no V5 body.
            static const bool v5_on = [] { const char * e = getenv("IKF_GEMV_V5"); return e && atoi(e) == 1; }();
            if (pm) {
                // IKF_WO_PMA: one segment, the old kernel without f16 / V5, 32-row tiles, y = x of the post mix
                const ikf_pm_p & p = *static_cast<const ikf_pm_p *>(pm);
                const rfp_seg & sg = segs[0];
                if (n_seg != 1 || mode != 0 || f16 || v5_on || sg.accumulate || sg.rows % 32 != 0 || sg.rows != p.m.D ||
                    sg.y_ld != sg.rows || p.x != sg.y || !p.part || p.npart != sg.rows / 32 || (!p.ms && T > 1)) {
                    static int n_log = 0;
                    if (getenv("IKF_WO_PMA_LOG") && n_log++ < 3)
                        fprintf(stderr, "IKF_WO_PMA reject: T=%d n_seg=%d mode=%d f16=%d v5=%d acc=%d rows=%d D=%d y_ld=%d x==y=%d part=%p npart=%d ms=%p\n",
                                T, n_seg, mode, (int) f16, (int) v5_on, sg.accumulate, sg.rows, p.m.D, sg.y_ld, (int) (p.x == sg.y),
                                (void *) p.part, p.npart, (const void *) p.ms);
                    return -1;
                }
                if (nt == 2) hipLaunchKernelGGL((rfp_gemv_wmma_pm_kernel<2>), dim3(grid), dim3(RFP_GEMV_THREADS), 0, st, w, T, p);
                else         hipLaunchKernelGGL((rfp_gemv_wmma_pm_kernel<1>), dim3(grid), dim3(RFP_GEMV_THREADS), 0, st, w, T, p);
                return hipGetLastError() == hipSuccess ? 1 : 0;
            }
            if (rfp_rec_active() && !rfp_rec_segmented()) {
                const rfp_gemv_wmma_args ra = { w, T };
                rfp_rw rw;
                gemv_segs_rw(rw, segs, n_seg, T, ctrs > 0);
                const size_t lds = sizeof(rfp_gemv_wmma_lds);    // the runner's body takes the NT = 2 struct for both T ranges
                return rfp_rec_emit_rw(RFP_OP_GEMV_WMMA, grid, 1, 1, &ra, sizeof(ra), lds, rw) ? 1 : 0;
            }
            if (f16 && x16_cur > 0) {
                // prologue: x -> f16 (ik_x16) on every call, no memset; the GEMV below runs after it on the same stream
                w.x16_total = x16_cur;
                unsigned pg = (unsigned) ((x16_cur / 4 + RFP_GEMV_THREADS - 1) / RFP_GEMV_THREADS);
                if (pg % 256 == 0) pg += 1;
                hipLaunchKernelGGL(rfp_x16_kernel, dim3(pg), dim3(RFP_GEMV_THREADS), 0, st, w, T);
                if (hipGetLastError() != hipSuccess) return 0;
            }
            if (v5_on && kmode == 0 && !rfp_rec_active()) {
                if (nt == 2) rfp_gemv_wmma_v5_launch<2>(grid, w, T, st);
                else         rfp_gemv_wmma_v5_launch<1>(grid, w, T, st);
                return hipGetLastError() == hipSuccess ? 1 : 0;
            }
            // IKF_GEMV_MLP=1 (default off): the old kernel (mode 0) at T 17..32 with all loads of a batch issued
            // unconditionally and the batch double-buffered (rfp-gemv-mlp-body.cuh; batch size IKF_GEMV_MLP_C, default 1).
            // Same numerics. Not while recording: the runner has no MLP body. Takes the path after V5 if both are set
            // (V5 returns first).
            static const bool mlp_on = [] { const char * e = getenv("IKF_GEMV_MLP"); return e && atoi(e) == 1; }();
            if (mlp_on && kmode == 0 && nt == 2 && !rfp_rec_active()) {
                rfp_gemv_wmma_mlp_launch<2>(grid, w, T, st);
                return hipGetLastError() == hipSuccess ? 1 : 0;
            }
            if (nt == 2) {
                if (kmode == 0)      hipLaunchKernelGGL((rfp_gemv_wmma_kernel<2, 0>), dim3(grid), dim3(RFP_GEMV_THREADS), 0, st, w, T);
                else if (kmode == 3) hipLaunchKernelGGL((rfp_gemv_wmma_kernel<2, 3>), dim3(grid), dim3(RFP_GEMV_THREADS), 0, st, w, T);
                else                 hipLaunchKernelGGL((rfp_gemv_wmma_kernel<2, 1>), dim3(grid), dim3(RFP_GEMV_THREADS), 0, st, w, T);
            } else if (kmode == 0) {
                hipLaunchKernelGGL((rfp_gemv_wmma_kernel<1, 0>), dim3(grid), dim3(RFP_GEMV_THREADS), 0, st, w, T);
            } else if (kmode == 3) {
                hipLaunchKernelGGL((rfp_gemv_wmma_kernel<1, 3>), dim3(grid), dim3(RFP_GEMV_THREADS), 0, st, w, T);
            } else if (mode == 1) {
                hipLaunchKernelGGL((rfp_gemv_wmma_kernel<1, 1>), dim3(grid), dim3(RFP_GEMV_THREADS), 0, st, w, T);
            } else {
                hipLaunchKernelGGL((rfp_gemv_wmma_kernel<1, 2>), dim3(grid), dim3(RFP_GEMV_THREADS), 0, st, w, T);
            }
            return hipGetLastError() == hipSuccess ? 1 : 0;
        }
    }
    return nope;
}

extern "C" bool rfp_gemv_wmma(const struct rfp_seg * segs, int n_seg, int T, hipStream_t st) {
    return rfp_gemv_wmma_impl(segs, n_seg, T, st, nullptr) == 1;
}

// IKF_WO_PMA: rfp_gemv_wmma of one segment (y = x of pm, 32-row tiles) with the post conv + mix epilogue (pm = ikf_pm_p).
// Returns -1 (nothing launched) if not supported, 1 done, 0 failed.
extern "C" int rfp_gemv_wmma_pm(const struct rfp_seg * segs, int n_seg, int T, hipStream_t st, const void * pm) {
    return rfp_gemv_wmma_impl(segs, n_seg, T, st, pm);
}

extern "C" bool rfp_ml8_repack(void * W, int rows, int K, void * tmp, hipStream_t st) {
    if (!W || !tmp || rows <= 0 || K <= 0 || K % 32 != 0) return false;
    const size_t bytes = (size_t) rows * (K / 32) * 34;
    if (hipMemcpyAsync(tmp, W, bytes, hipMemcpyDeviceToDevice, st) != hipSuccess) return false;
    const size_t nb = (size_t) rows * (K / 32);
    hipLaunchKernelGGL(rfp_ml8_repack_kernel, dim3((unsigned) ((nb + 255) / 256)), dim3(256), 0, st,
                       static_cast<const uint8_t *>(tmp), static_cast<uint8_t *>(W), rows, K);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool rfp_ml8_to_bf16(const void * W, int rows, int K, uint16_t * w16, hipStream_t st) {
    if (!W || !w16 || rows <= 0 || K <= 0 || K % 32 != 0) return false;
    const size_t n4 = (size_t) rows * K / 4;
    hipLaunchKernelGGL(rfp_ml8_to_bf16_kernel, dim3((unsigned) ((n4 + 255) / 256)), dim3(256), 0, st,
                       static_cast<const uint8_t *>(W), rows, K, w16);
    return hipGetLastError() == hipSuccess;
}
