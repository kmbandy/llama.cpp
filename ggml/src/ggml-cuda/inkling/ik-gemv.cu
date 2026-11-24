// ik-gemv.cu -- dense projections of the Inkling-2 fast path (contract section 1, inkling-fast.h).
//
// Target: gfx1201 (RDNA4, wave32, HIP). Self-contained: includes only inkling-fast.h, HIP and rocBLAS.
//
// Design of ikf_gemv_multi (decode / verify, T in 1..16; T in 17..32 see ikf_gemv_multi_wide):
//   - One launch for up to IKF_MAX_SEG segments. The host flattens all segments into a tile map. Each segment is
//     one of three modes, derived from (wtype, rows, K) on host AND device (no extra kernarg fields):
//       ROW   (default, rows >= 256 or nch >= 32): a tile is 8 rows, one row per wave. Each wave issues ALL weight
//             loads of its row (up to IK_ROW_UNR steps = 12 x 16 B per lane, one memory round trip for K <= 3072
//             bf16) before the first FMA. The previous 4-deep batches cost 3 dependent round trips at K = 2304.
//       GROUP (nch = K/EL < 32 and a power of two, e.g. K = 64 bf16): a wave covers 32/nch rows, nch lanes per
//             row, one 16 B load per lane, reduction over nch lanes only (K = 64 bf16: 4 rows per wave, 3 shuffles).
//             The old path used 8 of 32 lanes per row and 5 shuffles.
//       SPLIT (rows < 256 and nch >= 32, e.g. the 64-row rank-64 down with K = 4608, the 24-row sink): one block
//             per row. All 8 waves split K (thread-strided 16 B chunks, up to 4 loads in flight per thread), then a
//             wave reduction and an LDS reduction across waves. Gives 8x more waves than rows.
//   - Each weight byte is read once; the T tokens share the weight registers (template on T, so the per-token loop
//     is fully unrolled). x is read through __ldg (L1/L2), f32 accumulate.
//   - Lane t (or the lane of group c == t % G) stores token t (y = or += result).
//   - RDNA4 grid.x % 256 slowdown: if the tile count is a multiple of 256 the grid gets one extra idle block
//     (the kernel returns when blockIdx.x >= n_tiles).
//
// Ported ideas (structure, not code):
//   - maya-inkling-mini src/ik2/ik2_kernels.cu mv_q8p_kernel (K-strided lanes, one wave per row, wave-sum
//     epilogue, conv/alt-input selection by row range) (MIT).
//   - vllm-redshift segment_gemv / _gemv_kernel in models/inkling2-mini/patches/model/0201-inkling2-amd-gfx1201.patch
//     (one program = BN rows x one stream, K in chunks, fp32 accumulate, one final sum) (Apache-2.0/MIT as upstream).
//
// Design of ikf_gemm_bf16 (prefill): x[T][K] f32 is converted to bf16 in the caller workspace, then one
// rocblas_gemm_ex (bf16 x bf16 -> f32, f32 compute) computes y[T][rows] = x . W^T (+ accumulate via beta=1).
// The rocBLAS handle is created lazily per device in a static table on the first call. That first call is NOT
// stream-capturable (handle creation allocates); later calls are stream-ordered and host-sync free from our side.
// rocBLAS may still allocate its internal device workspace on first use per shape; do one warm-up call before capture.

#include "inkling-fast.h"
#include "../rdna4-fast/rfp.h"
#include "ik-gemv-body.cuh"
#include "ik-gemv-stream.cuh"
#include "ik-ml8-quant.cuh"
#include "../rdna4-fast/rfp-gemv-v4-body.cuh"
#include "../rdna4-fast/rfp-prog.h"
#include "ik-ops.h"

#include <mutex>
#include <algorithm>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstdlib>

#include <rocblas/rocblas.h>

static_assert(sizeof(ikf_seg) == sizeof(rfp_seg), "ikf_seg / rfp_seg layout");

namespace {
// ikf_gemv_multi<TT> wrapper (launch config unchanged); the body is ikf_gemv_multi_body in ik-gemv-body.cuh
template <int TT>
__global__ void __launch_bounds__(IK_GEMV_THREADS)
ikf_gemv_multi_kernel(const IkfGemvArgs a) {
    __shared__ ikf_gemv_multi_lds s;
    ikf_gemv_multi_body<TT>(a, rfp_vb_hw(), s);
}

// device ranges of a multi-segment GEMV launch over T tokens: x read, y written (and read when accumulating). The
// weights are read-only and are not listed.
void gemv_multi_rw(rfp_rw & rw, const IkfGemvArgs & a, int T) {
    for (int i = 0; i < a.n_seg; ++i) {
        const auto & sg = a.seg[i];
        rw.rn(sg.x, (size_t) T * sg.x_ld);
        if (sg.accumulate) rw.rn(sg.y, (size_t) T * sg.y_ld);
        rw.wn(sg.y, (size_t) T * sg.y_ld);
    }
}

// IKF_GEMV_STREAM kernel (ik-gemv-stream.cuh): one wave per (segment, unit stride), x in registers, no LDS
template <int TT, int NU>
__global__ void __launch_bounds__(IK_GEMV_THREADS)
ikf_gemv_stream_kernel(const IkfStreamArgs a) {
    const int tile = blockIdx.x;
    if (tile >= a.n_tiles) return;                 // also the RDNA4 pad block (block-uniform)

    int si = 0;
    #pragma unroll
    for (int i = 1; i < IKF_MAX_SEG; ++i)
        if (i < a.n_seg && tile >= a.tile_start[i]) si = i;

    ikf_seg sg = a.seg[0];
    int seg_tile0 = a.tile_start[0];
    #pragma unroll
    for (int i = 1; i < IKF_MAX_SEG; ++i)
        if (i == si) { sg = a.seg[i]; seg_tile0 = a.tile_start[i]; }

    const int lane = threadIdx.x & 31;
    const int wid = (tile - seg_tile0) * IKS_WAVES + (threadIdx.x >> 5);
    const int units = ik_stream_units(sg.wtype, sg.rows, sg.K);
    const int nw = units < a.wave_target ? units : a.wave_target;
    if (wid >= nw) return;                         // wave-uniform; the kernel has no barrier
    const bool is_group = ik_mode(sg.wtype, sg.rows, sg.K) == IK_MODE_GROUP;

    if (sg.wtype == IKF_W_BF16)     ik_stream_seg<TT, IKF_W_BF16, NU>(sg, is_group, wid, nw, units, lane);
    else if (sg.wtype == IKF_W_ML8) ik_stream_seg<TT, IKF_W_ML8, NU>(sg, is_group, wid, nw, units, lane);
    else                            ik_stream_seg<TT, IKF_W_F32, NU>(sg, is_group, wid, nw, units, lane);
}

template <int TT, int NU>
void ikf_gemv_stream_launch(const IkfStreamArgs & a, unsigned grid, hipStream_t st) {
    // only TT * NU <= IKS_TTNU_MAX is instantiated; the host gate guarantees that
    if constexpr (TT * NU <= IKS_TTNU_MAX) {
        hipLaunchKernelGGL((ikf_gemv_stream_kernel<TT, NU>), dim3(grid), dim3(IK_GEMV_THREADS), 0, st, a);
    }
}

template <int TT>
void ikf_gemv_stream_nu(const IkfStreamArgs & a, int nu, unsigned grid, hipStream_t st) {
    switch (nu) {
        case 1: ikf_gemv_stream_launch<TT, 1>(a, grid, st); break;
        case 2: ikf_gemv_stream_launch<TT, 2>(a, grid, st); break;
        case 3: ikf_gemv_stream_launch<TT, 3>(a, grid, st); break;
        case 4: ikf_gemv_stream_launch<TT, 4>(a, grid, st); break;
        case 5: ikf_gemv_stream_launch<TT, 5>(a, grid, st); break;
        default: ikf_gemv_stream_launch<TT, 6>(a, grid, st); break;
    }
}

// IKF_GEMV_V4 kernel (rfp-gemv-v4-body.cuh)
template <int TT>
__global__ void __launch_bounds__(IK_GEMV_THREADS)
ikf_gemv_v4_kernel(const IkfV4Args a) {
    __shared__ ikf_gemv_multi_lds s;
    ikf_gemv_v4_body<TT>(a, rfp_vb_hw(), s);
}

template <int TT>
void launch_gemv_multi(const IkfGemvArgs & a, unsigned grid, hipStream_t st) {
    rfp_rec_seg_heavy(st);
    if (rfp_rec_active() && !rfp_rec_segmented()) {
        rfp_rw rw;
        gemv_multi_rw(rw, a, TT);
        rfp_rec_emit_rw(IK_OP_GEMV1 + (TT - 1), grid, 1, 1, &a, sizeof(a), sizeof(ikf_gemv_multi_lds), rw);
        return;
    }
    hipLaunchKernelGGL(ikf_gemv_multi_kernel<TT>, dim3(grid), dim3(IK_GEMV_THREADS), 0, st, a);
}

// ---- prefill: f32 -> bf16 conversion wrapper; the body is ikf_cvt_x_bf16_body in ik-gemv-body.cuh
__global__ void __launch_bounds__(256) ikf_cvt_x_bf16_kernel(const ikf_cvt_x_bf16_args a) {
    __shared__ ikf_cvt_x_bf16_lds s;
    ikf_cvt_x_bf16_body(a, rfp_vb_hw(), s);
}


// one rocBLAS handle per device, created on first use (not stream-capturable)
constexpr int IK_MAX_DEV = 16;
rocblas_handle g_handle[IK_MAX_DEV] = {};
std::mutex     g_handle_mu;

rocblas_handle get_handle(int dev) {
    std::lock_guard<std::mutex> lk(g_handle_mu);
    if (!g_handle[dev]) {
        if (rocblas_create_handle(&g_handle[dev]) != rocblas_status_success) return nullptr;
    }
    return g_handle[dev];
}

} // namespace

// ================================================================================================================
// ikf_gemv_multi
// ================================================================================================================
bool ikf_gemv_multi_scalar(const struct ikf_seg * segs, int n_seg, int T, hipStream_t st);
// default dispatch: WMMA when it pays, else the scalar path
static bool ikf_gemv_multi_default(const struct ikf_seg * segs, int n_seg, int T, hipStream_t st) {
    // T >= IKF_GEMV_WMMA_T (env, default 2; 0 = off): matrix-core path (rfp_gemv_wmma) for the eligible segments
    static const int wmma_t = [] { const char * e = getenv("IKF_GEMV_WMMA_T"); return e ? atoi(e) : 2; }();
    // IKF_VERIFY_ROUTE_OLD=1: WMMA only when every segment is eligible, else the scalar launch for all (old routing)
    static const bool old_route = [] { const char * e = getenv("IKF_VERIFY_ROUTE_OLD"); return e && atoi(e) == 1; }();
    // Measured on gfx1201 (scratch/inkling/ikf-tests/gemv_bench.cpp, cold weights): the scalar path wins at T <= 3 and
    // on the small segments; WMMA wins from T = 4 on the >= 2048-row segments and from T = 8 on the >= 1024-row ones.
    if (old_route) {
        bool wmma_pays = true;
        for (int i = 0; i < n_seg && wmma_pays; ++i)
            wmma_pays = T >= 4 && segs[i].rows >= (T >= 8 ? 1024 : 2048);
        if (wmma_t > 0 && T >= wmma_t && wmma_pays && rfp_gemv_wmma(reinterpret_cast<const rfp_seg *>(segs), n_seg, T, st)) {
            return true;
        }
        return ikf_gemv_multi_scalar(segs, n_seg, T, st);
    }
    // eligible segments in one WMMA launch, the rest in one scalar launch (disjoint outputs)
    ikf_seg wm[IKF_MAX_SEG], rest[IKF_MAX_SEG];
    int nw = 0, nr = 0;
    for (int i = 0; i < n_seg; ++i) {
        const bool eligible = wmma_t > 0 && T >= wmma_t && T >= 4 && segs[i].rows >= (T >= 8 ? 1024 : 2048);
        if (eligible) wm[nw++] = segs[i];
        else          rest[nr++] = segs[i];
    }
    // rfp_gemv_wmma returns false before any launch, so the fallback below never doubles a launch
    if (nw > 0 && rfp_gemv_wmma(reinterpret_cast<const rfp_seg *>(wm), nw, T, st)) {
        return nr == 0 || ikf_gemv_multi_scalar(rest, nr, T, st);
    }
    return ikf_gemv_multi_scalar(segs, n_seg, T, st);
}

// ---- IKF_GEMV_V4=1 (default off): row-blocked exact scalar path for ML8 ROW segments, any T in 1..16 -------------
// Env knobs: IKF_GEMV_V4_R (max rows per wave 1/2/4, default 2), IKF_GEMV_V4_MINBLK (min blocks of the launch to
// accept R > 1, default 128 = 2 per CU on 64 CUs). Returns false (caller uses the default path) while recording a
// runner program or when a segment fails validation.
bool ikf_gemv_multi_v4(const struct ikf_seg * segs, int n_seg, int T, hipStream_t st) {
    if (n_seg <= 0 || n_seg > IKF_MAX_SEG || T < 1 || T > 16 || !segs) return false;
    if (rfp_rec_active()) return false;
    static const int rmax_env = [] { const char * e = getenv("IKF_GEMV_V4_R"); return e ? atoi(e) : 2; }();
    static const int minblk   = [] { const char * e = getenv("IKF_GEMV_V4_MINBLK"); return e ? atoi(e) : 128; }();
    IkfV4Args a4{};
    IkfGemvArgs & a = a4.a;
    a.n_seg = n_seg;
    for (int i = 0; i < n_seg; ++i) {
        const ikf_seg & sg = segs[i];
        if (sg.wtype != IKF_W_BF16 && sg.wtype != IKF_W_F32 && sg.wtype != IKF_W_ML8) return false;
        if (sg.rows <= 0 || sg.K <= 0 || !sg.W || !sg.x || !sg.y) return false;
        if (sg.K % ik_el(sg.wtype) != 0) return false;
        if (sg.wtype == IKF_W_ML8 && sg.K % 32 != 0) return false;
        if (((uintptr_t) sg.W & 15) != 0 || ((uintptr_t) sg.x & 15) != 0 || (sg.x_ld & 3) != 0 || sg.x_ld < sg.K) return false;
        if (sg.y_ld < sg.rows) return false;
        a.seg[i] = sg;
    }
    // largest R (<= env max, R * T <= 32 accumulators) whose launch still has >= minblk blocks; else 1
    auto build = [&](int R) {
        int tiles = 0;
        for (int i = 0; i < n_seg; ++i) {
            const ikf_seg & sg = segs[i];
            const int mode = ik_mode(sg.wtype, sg.rows, sg.K);
            a.tile_start[i] = tiles;
            if (sg.wtype == IKF_W_ML8 && mode == IK_MODE_ROW) {
                a4.rpw[i] = R;
                tiles += (sg.rows + IK_GEMV_WAVES * R - 1) / (IK_GEMV_WAVES * R);
            } else if (mode == IK_MODE_SPLIT) {
                a4.rpw[i] = 0;
                tiles += sg.rows;
            } else {
                a4.rpw[i] = 0;
                const int nch = sg.K / ik_el(sg.wtype);
                const int rpt = mode == IK_MODE_GROUP ? IK_GEMV_WAVES * (32 / nch) : IK_GEMV_WAVES;
                tiles += (sg.rows + rpt - 1) / rpt;
            }
        }
        a.tile_start[n_seg] = tiles;
        a.n_tiles = tiles;
        return tiles;
    };
    int R = 1;
    for (int cand : { 4, 2 })
        if (cand <= rmax_env && cand * T <= 32 && R == 1 && build(cand) >= minblk) R = cand;
    build(R);
    unsigned grid = (unsigned) a.n_tiles;
    if (grid % 256 == 0) grid += 1;                    // RDNA4 grid.x % 256 pad: one idle block
    switch (T) {
        case 1:  hipLaunchKernelGGL(ikf_gemv_v4_kernel<1>,  dim3(grid), dim3(IK_GEMV_THREADS), 0, st, a4); break;
        case 2:  hipLaunchKernelGGL(ikf_gemv_v4_kernel<2>,  dim3(grid), dim3(IK_GEMV_THREADS), 0, st, a4); break;
        case 3:  hipLaunchKernelGGL(ikf_gemv_v4_kernel<3>,  dim3(grid), dim3(IK_GEMV_THREADS), 0, st, a4); break;
        case 4:  hipLaunchKernelGGL(ikf_gemv_v4_kernel<4>,  dim3(grid), dim3(IK_GEMV_THREADS), 0, st, a4); break;
        case 5:  hipLaunchKernelGGL(ikf_gemv_v4_kernel<5>,  dim3(grid), dim3(IK_GEMV_THREADS), 0, st, a4); break;
        case 6:  hipLaunchKernelGGL(ikf_gemv_v4_kernel<6>,  dim3(grid), dim3(IK_GEMV_THREADS), 0, st, a4); break;
        case 7:  hipLaunchKernelGGL(ikf_gemv_v4_kernel<7>,  dim3(grid), dim3(IK_GEMV_THREADS), 0, st, a4); break;
        case 8:  hipLaunchKernelGGL(ikf_gemv_v4_kernel<8>,  dim3(grid), dim3(IK_GEMV_THREADS), 0, st, a4); break;
        case 9:  hipLaunchKernelGGL(ikf_gemv_v4_kernel<9>,  dim3(grid), dim3(IK_GEMV_THREADS), 0, st, a4); break;
        case 10: hipLaunchKernelGGL(ikf_gemv_v4_kernel<10>, dim3(grid), dim3(IK_GEMV_THREADS), 0, st, a4); break;
        case 11: hipLaunchKernelGGL(ikf_gemv_v4_kernel<11>, dim3(grid), dim3(IK_GEMV_THREADS), 0, st, a4); break;
        case 12: hipLaunchKernelGGL(ikf_gemv_v4_kernel<12>, dim3(grid), dim3(IK_GEMV_THREADS), 0, st, a4); break;
        case 13: hipLaunchKernelGGL(ikf_gemv_v4_kernel<13>, dim3(grid), dim3(IK_GEMV_THREADS), 0, st, a4); break;
        case 14: hipLaunchKernelGGL(ikf_gemv_v4_kernel<14>, dim3(grid), dim3(IK_GEMV_THREADS), 0, st, a4); break;
        case 15: hipLaunchKernelGGL(ikf_gemv_v4_kernel<15>, dim3(grid), dim3(IK_GEMV_THREADS), 0, st, a4); break;
        default: hipLaunchKernelGGL(ikf_gemv_v4_kernel<16>, dim3(grid), dim3(IK_GEMV_THREADS), 0, st, a4); break;
    }
    return hipGetLastError() == hipSuccess;
}

// 16 < T <= 32 (decode / verify): ALL BF16 / ML8 segments in ONE two-tile launch, so each weight is read once and no
// small segment falls back to a scalar 16-token chunk (small segments take split-K in the WMMA launch). Only F32
// segments run in 16-token chunks of the T <= 16 path (the scalar kernels take T <= 16).
// rfp_gemv_wmma refuses before any launch, so a refused WMMA launch leaves every segment to the chunks.
static bool ikf_gemv_multi_wide(const struct ikf_seg * segs, int n_seg, int T, hipStream_t st) {
    static const int wmma_t = [] { const char * e = getenv("IKF_GEMV_WMMA_T"); return e ? atoi(e) : 2; }();
    ikf_seg wm[IKF_MAX_SEG], rest[IKF_MAX_SEG];
    int nw = 0, nr = 0;
    for (int i = 0; i < n_seg; ++i) {
        const bool eligible = wmma_t > 0 && (segs[i].wtype == IKF_W_BF16 || segs[i].wtype == IKF_W_ML8);
        if (eligible) wm[nw++] = segs[i];
        else          rest[nr++] = segs[i];
    }
    const bool wm_done = nw > 0 && rfp_gemv_wmma(reinterpret_cast<const rfp_seg *>(wm), nw, T, st);
    const ikf_seg * r = wm_done ? rest : segs;
    const int nrr = wm_done ? nr : n_seg;
    if (nrr == 0) return true;
    ikf_seg cs[IKF_MAX_SEG];
    for (int t0 = 0; t0 < T; t0 += 16) {
        const int tc = std::min(16, T - t0);
        for (int i = 0; i < nrr; ++i) {
            cs[i] = r[i];
            cs[i].x = r[i].x + (size_t) t0 * r[i].x_ld;
            cs[i].y = r[i].y + (size_t) t0 * r[i].y_ld;
        }
        if (!ikf_gemv_multi(cs, nrr, tc, st)) return false;
    }
    return true;
}

bool ikf_gemv_multi(const struct ikf_seg * segs, int n_seg, int T, hipStream_t st) {
    if (n_seg == 0) return true;
    if (n_seg < 0 || n_seg > IKF_MAX_SEG || T < 1 || T > 32 || !segs) return false;
    if (T > 16) return ikf_gemv_multi_wide(segs, n_seg, T, st);

    static const bool v4_on = [] { const char * e = getenv("IKF_GEMV_V4"); return e && atoi(e) != 0; }();
    if (v4_on && ikf_gemv_multi_v4(segs, n_seg, T, st)) return true;

    // IKF_GEMV_V3=1 (default off): segments with >= IKF_GEMV_V3_MINROWS rows (default 1024) go to rfp_gemv_v3 in one
    // launch, the smaller ones to the default dispatch in a second launch. Segments write disjoint outputs.
    static const bool v3_on = [] { const char * e = getenv("IKF_GEMV_V3"); return e && atoi(e) != 0; }();
    static const int v3_minrows = [] { const char * e = getenv("IKF_GEMV_V3_MINROWS"); return e ? atoi(e) : 1024; }();
    if (v3_on && T >= 2) {
        ikf_seg big[IKF_MAX_SEG], rest[IKF_MAX_SEG];
        int nb = 0, nr = 0;
        for (int i = 0; i < n_seg; ++i) {
            if (segs[i].rows >= v3_minrows) big[nb++] = segs[i];
            else                            rest[nr++] = segs[i];
        }
        if (nb > 0 && rfp_gemv_v3(reinterpret_cast<const rfp_seg *>(big), nb, T, st))
            return nr == 0 || ikf_gemv_multi_default(rest, nr, T, st);
    }
    return ikf_gemv_multi_default(segs, n_seg, T, st);
}

// IKF_GEMV_STREAM=1 (default off): register-resident-x streaming path for T * NU <= 6 (ik-gemv-stream.cuh). One launch for
// all segments. Returns false before any launch when a segment is outside the gates; the caller then runs the scalar path.
// IKF_GEMV_STREAM_WAVES: waves per segment (default 512 = 64 CUs x 8).
static bool ikf_gemv_multi_stream(const struct ikf_seg * segs, int n_seg, int T, hipStream_t st) {
    if (n_seg <= 0 || n_seg > IKF_MAX_SEG || T < 1 || T > IKS_TTNU_MAX || !segs) return false;
    if (rfp_rec_active()) return false;
    static const int wave_target = [] { const char * e = getenv("IKF_GEMV_STREAM_WAVES"); const int v = e ? atoi(e) : 512; return v > 0 ? v : 512; }();
    IkfStreamArgs a{};
    a.n_seg = n_seg;
    a.wave_target = wave_target;
    int blocks = 0, nu_max = 1;
    for (int i = 0; i < n_seg; ++i) {
        const ikf_seg & sg = segs[i];
        if (sg.wtype != IKF_W_BF16 && sg.wtype != IKF_W_F32 && sg.wtype != IKF_W_ML8) return false;
        if (sg.rows <= 0 || sg.K <= 0 || !sg.W || !sg.x || !sg.y) return false;
        const int EL = ik_el(sg.wtype);
        if (sg.K % EL != 0) return false;
        if (sg.wtype == IKF_W_ML8 && sg.K % 32 != 0) return false;
        if (((uintptr_t) sg.W & 15) != 0 || ((uintptr_t) sg.x & 15) != 0 || (sg.x_ld & 3) != 0 || sg.x_ld < sg.K) return false;
        if (sg.y_ld < sg.rows) return false;
        const int mode = ik_mode(sg.wtype, sg.rows, sg.K);
        if (mode != IK_MODE_GROUP) nu_max = std::max(nu_max, (sg.K / EL + 31) / 32);
        a.seg[i] = sg;
        a.tile_start[i] = blocks;
        const int nw = std::min(ik_stream_units(sg.wtype, sg.rows, sg.K), wave_target);
        blocks += (nw + IKS_WAVES - 1) / IKS_WAVES;
    }
    if (T * nu_max > IKS_TTNU_MAX) return false;   // x register budget
    a.tile_start[n_seg] = blocks;
    a.n_tiles = blocks;

    unsigned grid = (unsigned) blocks;
    if (grid % 256 == 0) grid += 1;                    // RDNA4 grid.x % 256 pad: one idle block

    switch (T) {
        case 1: ikf_gemv_stream_nu<1>(a, nu_max, grid, st); break;
        case 2: ikf_gemv_stream_nu<2>(a, nu_max, grid, st); break;
        case 3: ikf_gemv_stream_nu<3>(a, nu_max, grid, st); break;
        case 4: ikf_gemv_stream_nu<4>(a, nu_max, grid, st); break;
        case 5: ikf_gemv_stream_nu<5>(a, nu_max, grid, st); break;
        default: ikf_gemv_stream_nu<6>(a, nu_max, grid, st); break;
    }
    return hipGetLastError() == hipSuccess;
}

// Scalar path only (ROW / GROUP / SPLIT kernels, any T in 1..16). Reference for the WMMA path and the GEMV bench.
bool ikf_gemv_multi_scalar(const struct ikf_seg * segs, int n_seg, int T, hipStream_t st) {
    if (n_seg == 0) return true;
    if (n_seg < 0 || n_seg > IKF_MAX_SEG || T < 1 || T > 16 || !segs) return false;
    static const bool stream_on = [] { const char * e = getenv("IKF_GEMV_STREAM"); return e && atoi(e) != 0; }();
    if (stream_on && T <= 8 && ikf_gemv_multi_stream(segs, n_seg, T, st)) return true;
    IkfGemvArgs a{};
    a.n_seg = n_seg;
    int tiles = 0;
    for (int i = 0; i < n_seg; ++i) {
        const ikf_seg & sg = segs[i];
        if (sg.wtype != IKF_W_BF16 && sg.wtype != IKF_W_F32 && sg.wtype != IKF_W_ML8) return false;
        if (sg.rows <= 0 || sg.K <= 0 || !sg.W || !sg.x || !sg.y) return false;
        const int EL = ik_el(sg.wtype);                // 8 bf16, 4 f32 or 16 e4m3 per 16 B lane load
        if (sg.K % EL != 0) return false;              // rows must be 16 B aligned
        if (sg.wtype == IKF_W_ML8 && sg.K % 32 != 0) return false;
        if (((uintptr_t) sg.W & 15) != 0) return false;
        if (((uintptr_t) sg.x & 15) != 0 || (sg.x_ld & 3) != 0 || sg.x_ld < sg.K) return false;
        if (sg.y_ld < sg.rows) return false;
        a.seg[i] = sg;
        a.tile_start[i] = tiles;
        const int mode = ik_mode(sg.wtype, sg.rows, sg.K);
        if (mode == IK_MODE_SPLIT) {
            tiles += sg.rows;                          // one block per row
        } else {
            const int nch = sg.K / EL;
            const int rows_per_tile = mode == IK_MODE_GROUP ? IK_GEMV_WAVES * (32 / nch) : IK_GEMV_WAVES;
            tiles += (sg.rows + rows_per_tile - 1) / rows_per_tile;
        }
    }
    a.tile_start[n_seg] = tiles;
    a.n_tiles = tiles;

    unsigned grid = (unsigned) tiles;
    if (grid % 256 == 0) grid += 1;                    // RDNA4 grid.x % 256 pad: one idle block

    switch (T) {
        case 1:  launch_gemv_multi<1>(a, grid, st);  break;
        case 2:  launch_gemv_multi<2>(a, grid, st);  break;
        case 3:  launch_gemv_multi<3>(a, grid, st);  break;
        case 4:  launch_gemv_multi<4>(a, grid, st);  break;
        case 5:  launch_gemv_multi<5>(a, grid, st);  break;
        case 6:  launch_gemv_multi<6>(a, grid, st);  break;
        case 7:  launch_gemv_multi<7>(a, grid, st);  break;
        case 8:  launch_gemv_multi<8>(a, grid, st);  break;
        case 9:  launch_gemv_multi<9>(a, grid, st);  break;
        case 10: launch_gemv_multi<10>(a, grid, st); break;
        case 11: launch_gemv_multi<11>(a, grid, st); break;
        case 12: launch_gemv_multi<12>(a, grid, st); break;
        case 13: launch_gemv_multi<13>(a, grid, st); break;
        case 14: launch_gemv_multi<14>(a, grid, st); break;
        case 15: launch_gemv_multi<15>(a, grid, st); break;
        default: launch_gemv_multi<16>(a, grid, st); break;
    }
    return hipGetLastError() == hipSuccess;          // launch-config errors only; no sync
}

// ================================================================================================================
// ikf_gemm_bf16 / ikf_gemm_ws_bytes (prefill)
// ================================================================================================================
size_t ikf_gemm_ws_bytes(int rows, int K, int T_max) {
    (void) rows;
    if (K <= 0 || T_max <= 0) return 0;
    return ((size_t) T_max * (size_t) K * sizeof(uint16_t) + 255) & ~(size_t) 255;
}

bool ikf_gemm_bf16(const void * W, int rows, int K, const float * x, int x_ld, float * y, int y_ld, int T,
                   int accumulate, void * ws, size_t ws_bytes, hipStream_t st) {
    if (!W || !x || !y || !ws || rows <= 0 || K <= 0 || T <= 0) return false;
    if (x_ld < K || y_ld < rows) return false;
    if (ws_bytes < ikf_gemm_ws_bytes(rows, K, T)) return false;
    if (T > IKF_MAX_CHUNK) return false;

    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= IK_MAX_DEV) return false;
    rocblas_handle h = get_handle(dev);
    if (!h) return false;

    // 1. x -> bf16 in the workspace, ld = K
    uint16_t * xb = static_cast<uint16_t *>(ws);
    const size_t n = (size_t) T * K;
    const unsigned blocks = (unsigned) ((n + 255) / 256);
    const ikf_cvt_x_bf16_args cvt_a{x, x_ld, T, K, xb};
    hipLaunchKernelGGL(ikf_cvt_x_bf16_kernel, dim3(blocks), dim3(256), 0, st, cvt_a);

    // 2. Y[T][rows] (row-major, ld y_ld) == column-major rows x T (ld y_ld).
    //    Y = op(W) . Xb with W stored row-major [rows][K] == column-major K x rows (ld K), op = transpose.
    //    Xb column-major K x T (ld K).
    if (rocblas_set_stream(h, st) != rocblas_status_success) return false;
    const float alpha = 1.0f;
    const float beta  = accumulate ? 1.0f : 0.0f;
    const rocblas_status s = rocblas_gemm_ex(h,
        rocblas_operation_transpose, rocblas_operation_none,
        rows, T, K,
        &alpha,
        W, rocblas_datatype_bf16_r, K,
        xb, rocblas_datatype_bf16_r, K,
        &beta,
        y, rocblas_datatype_f32_r, y_ld,
        y, rocblas_datatype_f32_r, y_ld,
        rocblas_datatype_f32_r,
        rocblas_gemm_algo_standard, 0, 0);
    return s == rocblas_status_success;
}

// ================================================================================================================
// W14 prefill entry points (T > 16): the caller converts each distinct x once (ikf_cvt_bf16) and runs one GEMM per
// weight on the converted rows (ikf_gemm_bf16_x16); the router logits use one F32 SGEMM (ikf_gemm_f32).
// ================================================================================================================
// ---- rows wrapper; the body is ikf_cvt_bf16_rows_body in ik-gemv-body.cuh
__global__ void __launch_bounds__(256) ikf_cvt_bf16_rows_kernel(const ikf_cvt_bf16_rows_args a) {
    __shared__ ikf_cvt_bf16_rows_lds s;
    ikf_cvt_bf16_rows_body(a, rfp_vb_hw(), s);
}


bool ikf_cvt_bf16(const float * x, int x_ld, int T, int K, uint16_t * x16, hipStream_t st) {
    if (!x || !x16 || T < 1 || T > IKF_MAX_CHUNK || K < 4 || (K & 3) != 0 || x_ld < K || (x_ld & 3) != 0) return false;
    if (((uintptr_t) x & 15) != 0 || ((uintptr_t) x16 & 7) != 0) return false;
    const int K4 = K / 4;
    const ikf_cvt_bf16_rows_args cvt_a{x, x_ld, K4, x16, K};
    hipLaunchKernelGGL(ikf_cvt_bf16_rows_kernel, dim3((K4 + 255) / 256, T), dim3(256), 0, st, cvt_a);
    return hipGetLastError() == hipSuccess;
}

bool ikf_gemm_bf16_x16(const void * W, int rows, int K, const uint16_t * x16, int x16_ld, float * y, int y_ld, int T,
                       int accumulate, hipStream_t st) {
    if (!W || !x16 || !y || rows <= 0 || K <= 0 || T <= 0 || T > IKF_MAX_CHUNK) return false;
    if (x16_ld < K || y_ld < rows) return false;

    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= IK_MAX_DEV) return false;
    rocblas_handle h = get_handle(dev);
    if (!h) return false;

    if (rocblas_set_stream(h, st) != rocblas_status_success) return false;
    const float alpha = 1.0f;
    const float beta  = accumulate ? 1.0f : 0.0f;
    // same operation as ikf_gemm_bf16 step 2 (y[T][rows] = x16 . W^T), x already converted, ld = x16_ld
    const rocblas_status s = rocblas_gemm_ex(h,
        rocblas_operation_transpose, rocblas_operation_none,
        rows, T, K,
        &alpha,
        W, rocblas_datatype_bf16_r, K,
        x16, rocblas_datatype_bf16_r, x16_ld,
        &beta,
        y, rocblas_datatype_f32_r, y_ld,
        y, rocblas_datatype_f32_r, y_ld,
        rocblas_datatype_f32_r,
        rocblas_gemm_algo_standard, 0, 0);
    return s == rocblas_status_success;
}

// y[T][rows] (+)= x[T][K] . W^T with W F32 [rows][K] (row-major, K contiguous). rocBLAS SGEMM (FP32 SIMT, no
// precision change). Used for the router logits at T > 16.
bool ikf_gemm_f32(const float * W, int rows, int K, const float * x, int x_ld, float * y, int y_ld, int T,
                  int accumulate, hipStream_t st) {
    if (!W || !x || !y || rows <= 0 || K <= 0 || T <= 0 || T > IKF_MAX_CHUNK) return false;
    if (x_ld < K || y_ld < rows) return false;

    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= IK_MAX_DEV) return false;
    rocblas_handle h = get_handle(dev);
    if (!h) return false;

    if (rocblas_set_stream(h, st) != rocblas_status_success) return false;
    const float alpha = 1.0f;
    const float beta  = accumulate ? 1.0f : 0.0f;
    const rocblas_status s = rocblas_sgemm(h,
        rocblas_operation_transpose, rocblas_operation_none,
        rows, T, K,
        &alpha,
        W, K,
        x, x_ld,
        &beta,
        y, y_ld);
    return s == rocblas_status_success;
}

// ================================================================================================================
// ML8 weights: the rfp library implementations (rdna4-fast/rfp-gemv.cu)
// ================================================================================================================
bool ikf_ml8_repack(void * W, int rows, int K, void * tmp, hipStream_t st) { return rfp_ml8_repack(W, rows, K, tmp, st); }
bool ikf_ml8_to_bf16(const void * W, int rows, int K, uint16_t * w16, hipStream_t st) { return rfp_ml8_to_bf16(W, rows, K, w16, st); }
// bf16 [rows][K] -> IKF_W_ML8 layout in dst (rows*K e4m3 bytes, then rows*K/32 fp16 scales). dst: device, rows*K*34/32 bytes.
bool ikf_ml8_quantize_bf16(const void * w, int rows, int K, void * dst, hipStream_t st) {
    if (!w || !dst || rows <= 0 || K <= 0 || K % 32 != 0) return false;
    const size_t n = (size_t) rows * (K / 32);
    const unsigned blocks = (unsigned) ((n + 255) / 256);
    hipLaunchKernelGGL(ikf_ml8_quant_bf16_kernel, dim3(blocks), dim3(256), 0, st, static_cast<const uint16_t *>(w),
                       rows, K, static_cast<uint8_t *>(dst), reinterpret_cast<uint16_t *>(static_cast<uint8_t *>(dst) + (size_t) rows * K));
    return hipGetLastError() == hipSuccess;
}
