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
#include "ik-kstamp.cuh"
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
    IKF_KST_GUARD(IKF_KST_GEMV_MULTI);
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


// one rocBLAS handle per (thread, device), created on first use (not stream-capturable). A handle holds the stream set by
// rocblas_set_stream and its workspace, so two threads (two engines: one per pipeline stream) must not share one.
constexpr int IK_MAX_DEV = 16;

rocblas_handle get_handle(int dev) {
    static thread_local rocblas_handle t_handle[IK_MAX_DEV] = {};
    if (dev < 0 || dev >= IK_MAX_DEV) return nullptr;
    if (!t_handle[dev]) {
        int cur = 0;
        (void) hipGetDevice(&cur);
        (void) hipSetDevice(dev);   // the handle is bound to the device current at creation
        const rocblas_status s = rocblas_create_handle(&t_handle[dev]);
        (void) hipSetDevice(cur);
        if (s != rocblas_status_success) return nullptr;
    }
    return t_handle[dev];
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

// ---- G109 ML8-direct prefill GEMM: y[T][rows] = x16[T][K] . deq(W)^T, W = ML8 dense layout ([rows][K] e4m3 | [rows][K/32] fp16
// scales, rfp_ml8_repack). The weight tile is dequantized in LDS with rfp_ml8_to_bf16's exact arithmetic (bf16 = RNE(e4m3 *
// scale)), so the bf16 weight copy (IKF_W16_CACHE / the w16 scratch dequant launch) is gone. Accumulation: bf16 WMMA 16x16x16,
// k blocks of 16 in order from zero, one accumulator per output (no split-K): the order of rocBLAS's MT*x32 MI16x16x16
// kernels used for these shapes. out16: RNE bf16 output (as ikf_gemm_bf16_x16_o16), accumulate: y = acc + y (one add).
// Block 128 threads = 4 waves, tile MLG_BM weight rows x MLG_BN tokens, wave (wm, wn) = 64 x 64 (4 x 4 WMMA tiles).
typedef short mlg_s8 __attribute__((ext_vector_type(8)));
typedef float mlg_f8 __attribute__((ext_vector_type(8)));
constexpr int MLG_BM = 128, MLG_BN = 128, MLG_BK = 32, MLG_LS = MLG_BK + 8;   // LDS row stride in bf16 (16 B pad)
__device__ __forceinline__ uint16_t mlg_bf16_rne(float f) {
    uint32_t v = __float_as_uint(f);
    v += 0x7fffu + ((v >> 16) & 1u);
    return (uint16_t) (v >> 16);
}
template <bool OUT16, bool ACC>
__global__ void __launch_bounds__(128) ikf_gemm_ml8_x16_k(const uint8_t * __restrict__ W, int rows, int K,
                                                          const uint16_t * __restrict__ x16, int x_ld,
                                                          void * __restrict__ y, int y_ld, int T) {
    __shared__ __attribute__((aligned(16))) uint16_t sa[2][MLG_BM * MLG_LS];
    __shared__ __attribute__((aligned(16))) uint16_t sb[2][MLG_BN * MLG_LS];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, r = lane & 15, h = lane >> 4;
    const int m0 = blockIdx.x * MLG_BM, n0 = blockIdx.y * MLG_BN;
    const int wm = (wave >> 1) * 64, wn = (wave & 1) * 64;
    const uint16_t * __restrict__ scales = reinterpret_cast<const uint16_t *>(W + (size_t) rows * K);
    const int nkb = K / MLG_BK;
    // loader: thread tid owns weight row m0 + tid (32 e4m3 + 1 scale) and token row n0 + tid (32 bf16) of each K slice
    const int arow = m0 + tid, brow = n0 + tid;
    const bool aok = arow < rows, bok = brow < T;
    uint4 ar[2], br[4];
    uint16_t asc = 0;
    auto gload = [&](int kb) {
        const int k0 = kb * MLG_BK;
        if (aok) {
            const uint4 * p = reinterpret_cast<const uint4 *>(W + (size_t) arow * K + k0);
            ar[0] = p[0]; ar[1] = p[1];
            asc = scales[(size_t) arow * (K / 32) + k0 / 32];
        } else {
            ar[0] = ar[1] = make_uint4(0, 0, 0, 0); asc = 0;
        }
        if (bok) {
            const uint4 * p = reinterpret_cast<const uint4 *>(x16 + (size_t) brow * x_ld + k0);
            br[0] = p[0]; br[1] = p[1]; br[2] = p[2]; br[3] = p[3];
        } else {
            br[0] = br[1] = br[2] = br[3] = make_uint4(0, 0, 0, 0);
        }
    };
    auto lstore = [&](int buf) {
        // dequant: the rfp_ml8_to_bf16 arithmetic (f32 e4m3 * f32(scale), RNE to bf16)
        __half hs; __builtin_memcpy(&hs, &asc, sizeof(asc));
        const float sc = __half2float(hs);
        uint32_t wq[8] = { ar[0].x, ar[0].y, ar[0].z, ar[0].w, ar[1].x, ar[1].y, ar[1].z, ar[1].w };
        uint16_t * da = &sa[buf][tid * MLG_LS];
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const uint32_t u = wq[q];
            const float f0 = __builtin_amdgcn_cvt_f32_fp8((int) u, 0) * sc, f1 = __builtin_amdgcn_cvt_f32_fp8((int) u, 1) * sc;
            const float f2 = __builtin_amdgcn_cvt_f32_fp8((int) u, 2) * sc, f3 = __builtin_amdgcn_cvt_f32_fp8((int) u, 3) * sc;
            uint2 o;
            o.x = (uint32_t) mlg_bf16_rne(f0) | ((uint32_t) mlg_bf16_rne(f1) << 16);
            o.y = (uint32_t) mlg_bf16_rne(f2) | ((uint32_t) mlg_bf16_rne(f3) << 16);
            *reinterpret_cast<uint2 *>(da + 4 * q) = o;
        }
        uint4 * db = reinterpret_cast<uint4 *>(&sb[buf][tid * MLG_LS]);
        db[0] = br[0]; db[1] = br[1]; db[2] = br[2]; db[3] = br[3];
    };
    mlg_f8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.0f;
    gload(0);
    lstore(0);
    __syncthreads();
    for (int kb = 0; kb < nkb; ++kb) {
        const int buf = kb & 1;
        if (kb + 1 < nkb) gload(kb + 1);   // next slice in flight while this one computes
#pragma unroll
        for (int ks = 0; ks < MLG_BK / 16; ++ks) {
            mlg_s8 af[4], bf[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)   // A: weight row wm + 16 i + r, k = 16 ks + 8 h + [0, 8)
                af[i] = __builtin_bit_cast(mlg_s8, *reinterpret_cast<const uint4 *>(&sa[buf][(wm + 16 * i + r) * MLG_LS + 16 * ks + 8 * h]));
#pragma unroll
            for (int j = 0; j < 4; ++j)   // B: token wn + 16 j + r
                bf[j] = __builtin_bit_cast(mlg_s8, *reinterpret_cast<const uint4 *>(&sb[buf][(wn + 16 * j + r) * MLG_LS + 16 * ks + 8 * h]));
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af[i], bf[j], acc[i][j]);
        }
        if (kb + 1 < nkb) {
            lstore(buf ^ 1);
            __syncthreads();
        }
    }
    // D lane (r, h): weight rows wm + 16 i + 8 h + [0, 8) of token wn + 16 j + r
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int t = n0 + wn + 16 * j + r;
        if (t >= T) continue;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int rb = m0 + wm + 16 * i + 8 * h;
            if (rb >= rows) continue;
            const int nv = rows - rb < 8 ? rows - rb : 8;
            if (OUT16) {
                uint16_t * yo = reinterpret_cast<uint16_t *>(y) + (size_t) t * y_ld + rb;
                for (int e = 0; e < nv; ++e) yo[e] = mlg_bf16_rne(acc[i][j][e]);
            } else {
                float * yo = reinterpret_cast<float *>(y) + (size_t) t * y_ld + rb;
                if (nv == 8 && (((uintptr_t) yo) & 15) == 0) {
                    float4 v0 = make_float4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
                    float4 v1 = make_float4(acc[i][j][4], acc[i][j][5], acc[i][j][6], acc[i][j][7]);
                    if (ACC) {
                        const float4 o0 = reinterpret_cast<const float4 *>(yo)[0], o1 = reinterpret_cast<const float4 *>(yo)[1];
                        v0.x += o0.x; v0.y += o0.y; v0.z += o0.z; v0.w += o0.w;
                        v1.x += o1.x; v1.y += o1.y; v1.z += o1.z; v1.w += o1.w;
                    }
                    reinterpret_cast<float4 *>(yo)[0] = v0; reinterpret_cast<float4 *>(yo)[1] = v1;
                } else {
                    for (int e = 0; e < nv; ++e) yo[e] = ACC ? acc[i][j][e] + yo[e] : acc[i][j][e];
                }
            }
        }
    }
}

// ---- G111 ML8 prefill GEMM v2, exact weights: y[t][r] = sum_g scale[r][g] * sum_{k in g} e4m3(W[r][k]) * x16[t][k].
// e4m3 -> bf16 is exact (3 mantissa bits), so each 32-wide group is two bf16 WMMAs into a zeroed f32 tile and the group's
// fp16 scale multiplies that partial in f32 (the decode GEMV's math). No bf16 rounding of e4m3 * scale (the w16 path), no
// weight copy. Block 256 threads = 8 waves, tile 128 weight rows x 128 tokens, wave (wr, wt) = 32 rows x 64 tokens
// (2 x 4 WMMA tiles). LDS: e4m3 bytes + f32 scales + bf16 x, double buffered; global loads of slice s + 1 in flight
// during slice s.
constexpr int MLX_BM = 128, MLX_BN = 128, MLX_BK = 32;
constexpr int MLX_AS = MLX_BK + 16;          // LDS row stride of the e4m3 tile (bytes)
constexpr int MLX_BS = MLX_BK + 8;           // LDS row stride of the x tile (bf16)
template <int HI>
__device__ __forceinline__ uint32_t mlx_e4m3x2_bf16(uint32_t u) {
    // two e4m3 bytes (byte 2 HI, 2 HI + 1) -> packed bf16 pair, exact (the f32 value's top half)
    const float a = __builtin_amdgcn_cvt_f32_fp8((int) u, 2 * HI), b = __builtin_amdgcn_cvt_f32_fp8((int) u, 2 * HI + 1);
    return (__float_as_uint(a) >> 16) | (__float_as_uint(b) & 0xffff0000u);
}
template <bool OUT16, bool ACC>
__global__ void __launch_bounds__(256) ikf_gemm_ml8x_k(const uint8_t * __restrict__ W, int rows, int K,
                                                       const uint16_t * __restrict__ x16, int x_ld,
                                                       void * __restrict__ y, int y_ld, int T) {
    __shared__ __attribute__((aligned(16))) uint8_t sa[2][MLX_BM * MLX_AS];
    __shared__ __attribute__((aligned(16))) uint16_t sb[2][MLX_BN * MLX_BS];
    __shared__ float ss[2][MLX_BM];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, r = lane & 15, h = lane >> 4;
    const int m0 = blockIdx.x * MLX_BM, n0 = blockIdx.y * MLX_BN;
    const int wr = (wave >> 1) * 32, wt = (wave & 1) * 64;
    const uint16_t * __restrict__ scales = reinterpret_cast<const uint16_t *>(W + (size_t) rows * K);
    const int nkb = K / MLX_BK;
    // loader: weights: thread tid -> row tid / 2, bytes 16 (tid & 1) .. +16 of the slice; scale by the even thread.
    //         x: thread tid -> token tid / 2, bf16 16 (tid & 1) .. +16 (32 bytes = 2 uint4)
    const int arow = m0 + (tid >> 1), acol = 16 * (tid & 1);
    const int brow = n0 + (tid >> 1), bcol = 16 * (tid & 1);
    const bool aok = arow < rows, bok = brow < T;
    uint4 ar, br0, br1;
    float asc = 0.0f;
    auto gload = [&](int kb) {
        const int k0 = kb * MLX_BK;
        if (aok) {
            ar = *reinterpret_cast<const uint4 *>(W + (size_t) arow * K + k0 + acol);
            if ((tid & 1) == 0) {
                __half hs; const uint16_t sv = scales[(size_t) arow * (K / 32) + k0 / 32];
                __builtin_memcpy(&hs, &sv, sizeof(sv));
                asc = __half2float(hs);
            }
        } else {
            ar = make_uint4(0, 0, 0, 0); asc = 0.0f;
        }
        if (bok) {
            const uint4 * p = reinterpret_cast<const uint4 *>(x16 + (size_t) brow * x_ld + k0 + bcol);
            br0 = p[0]; br1 = p[1];
        } else {
            br0 = br1 = make_uint4(0, 0, 0, 0);
        }
    };
    auto lstore = [&](int buf) {
        *reinterpret_cast<uint4 *>(&sa[buf][(tid >> 1) * MLX_AS + acol]) = ar;
        if ((tid & 1) == 0) ss[buf][tid >> 1] = asc;
        uint4 * db = reinterpret_cast<uint4 *>(&sb[buf][(tid >> 1) * MLX_BS + bcol]);
        db[0] = br0; db[1] = br1;
    };
    mlg_f8 acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.0f;
    gload(0);
    lstore(0);
    __syncthreads();
    for (int kb = 0; kb < nkb; ++kb) {
        const int buf = kb & 1;
        if (kb + 1 < nkb) gload(kb + 1);
        mlg_f8 tmp[2][4];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int e = 0; e < 8; ++e) tmp[i][j][e] = 0.0f;
#pragma unroll
        for (int ks = 0; ks < MLX_BK / 16; ++ks) {
            mlg_s8 af[2], bf[4];
#pragma unroll
            for (int i = 0; i < 2; ++i) {   // A: weight row wr + 16 i + r, k = 16 ks + 8 h + [0, 8): 8 e4m3 bytes -> 8 bf16
                const uint2 q = *reinterpret_cast<const uint2 *>(&sa[buf][(wr + 16 * i + r) * MLX_AS + 16 * ks + 8 * h]);
                const uint4 v = make_uint4(mlx_e4m3x2_bf16<0>(q.x), mlx_e4m3x2_bf16<1>(q.x), mlx_e4m3x2_bf16<0>(q.y), mlx_e4m3x2_bf16<1>(q.y));
                af[i] = __builtin_bit_cast(mlg_s8, v);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j)
                bf[j] = __builtin_bit_cast(mlg_s8, *reinterpret_cast<const uint4 *>(&sb[buf][(wt + 16 * j + r) * MLX_BS + 16 * ks + 8 * h]));
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) tmp[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af[i], bf[j], tmp[i][j]);
        }
        // the group's scale per weight row: D rows 8 h + e of row tile i
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float sc[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) sc[e] = ss[buf][wr + 16 * i + 8 * h + e];
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[i][j][e] = fmaf(tmp[i][j][e], sc[e], acc[i][j][e]);
        }
        if (kb + 1 < nkb) {
            lstore(buf ^ 1);
            __syncthreads();
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int t = n0 + wt + 16 * j + r;
        if (t >= T) continue;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int rb = m0 + wr + 16 * i + 8 * h;
            if (rb >= rows) continue;
            const int nv = rows - rb < 8 ? rows - rb : 8;
            if (OUT16) {
                uint16_t * yo = reinterpret_cast<uint16_t *>(y) + (size_t) t * y_ld + rb;
                for (int e = 0; e < nv; ++e) yo[e] = mlg_bf16_rne(acc[i][j][e]);
            } else {
                float * yo = reinterpret_cast<float *>(y) + (size_t) t * y_ld + rb;
                if (nv == 8 && (((uintptr_t) yo) & 15) == 0) {
                    float4 v0 = make_float4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
                    float4 v1 = make_float4(acc[i][j][4], acc[i][j][5], acc[i][j][6], acc[i][j][7]);
                    if (ACC) {
                        const float4 o0 = reinterpret_cast<const float4 *>(yo)[0], o1 = reinterpret_cast<const float4 *>(yo)[1];
                        v0.x += o0.x; v0.y += o0.y; v0.z += o0.z; v0.w += o0.w;
                        v1.x += o1.x; v1.y += o1.y; v1.z += o1.z; v1.w += o1.w;
                    }
                    reinterpret_cast<float4 *>(yo)[0] = v0; reinterpret_cast<float4 *>(yo)[1] = v1;
                } else {
                    for (int e = 0; e < nv; ++e) yo[e] = ACC ? acc[i][j][e] + yo[e] : acc[i][j][e];
                }
            }
        }
    }
}

// ---- v3: v2's exact math with less VALU per WMMA (RDNA4 WMMA shares the SIMD with VALU): e4m3 -> bf16 once per block at
// the LDS store (not per wave per fragment), the per-group scale fold as packed f32 FMAs on the 8-wide accumulator vectors,
// NOSCALE (timing only): the fold replaced by an add.
constexpr int MLY_AS = MLX_BK + 8;   // bf16 row stride of the converted weight tile
template <bool OUT16, bool ACC, bool NOSCALE>
__global__ void __launch_bounds__(256) ikf_gemm_ml8y_k(const uint8_t * __restrict__ W, int rows, int K,
                                                       const uint16_t * __restrict__ x16, int x_ld,
                                                       void * __restrict__ y, int y_ld, int T) {
    __shared__ __attribute__((aligned(16))) uint16_t sa[2][MLX_BM * MLY_AS];
    __shared__ __attribute__((aligned(16))) uint16_t sb[2][MLX_BN * MLX_BS];
    __shared__ __attribute__((aligned(16))) float ss[2][MLX_BM];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, r = lane & 15, h = lane >> 4;
    const int m0 = blockIdx.x * MLX_BM, n0 = blockIdx.y * MLX_BN;
    const int wr = (wave >> 1) * 32, wt = (wave & 1) * 64;
    const uint16_t * __restrict__ scales = reinterpret_cast<const uint16_t *>(W + (size_t) rows * K);
    const int nkb = K / MLX_BK;
    const int arow = m0 + (tid >> 1), acol = 16 * (tid & 1);
    const int brow = n0 + (tid >> 1), bcol = 16 * (tid & 1);
    const bool aok = arow < rows, bok = brow < T;
    uint4 ar, br0, br1;
    float asc = 0.0f;
    auto gload = [&](int kb) {
        const int k0 = kb * MLX_BK;
        if (aok) {
            ar = *reinterpret_cast<const uint4 *>(W + (size_t) arow * K + k0 + acol);
            if ((tid & 1) == 0) {
                __half hs; const uint16_t sv = scales[(size_t) arow * (K / 32) + k0 / 32];
                __builtin_memcpy(&hs, &sv, sizeof(sv));
                asc = __half2float(hs);
            }
        } else {
            ar = make_uint4(0, 0, 0, 0); asc = 0.0f;
        }
        if (bok) {
            const uint4 * p = reinterpret_cast<const uint4 *>(x16 + (size_t) brow * x_ld + k0 + bcol);
            br0 = p[0]; br1 = p[1];
        } else {
            br0 = br1 = make_uint4(0, 0, 0, 0);
        }
    };
    auto lstore = [&](int buf) {
        // 16 e4m3 -> 16 bf16 (exact), once per block
        uint4 * da = reinterpret_cast<uint4 *>(&sa[buf][(tid >> 1) * MLY_AS + acol]);
        da[0] = make_uint4(mlx_e4m3x2_bf16<0>(ar.x), mlx_e4m3x2_bf16<1>(ar.x), mlx_e4m3x2_bf16<0>(ar.y), mlx_e4m3x2_bf16<1>(ar.y));
        da[1] = make_uint4(mlx_e4m3x2_bf16<0>(ar.z), mlx_e4m3x2_bf16<1>(ar.z), mlx_e4m3x2_bf16<0>(ar.w), mlx_e4m3x2_bf16<1>(ar.w));
        if ((tid & 1) == 0) ss[buf][tid >> 1] = asc;
        uint4 * db = reinterpret_cast<uint4 *>(&sb[buf][(tid >> 1) * MLX_BS + bcol]);
        db[0] = br0; db[1] = br1;
    };
    mlg_f8 acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = (mlg_f8) 0.0f;
    gload(0);
    lstore(0);
    __syncthreads();
    for (int kb = 0; kb < nkb; ++kb) {
        const int buf = kb & 1;
        if (kb + 1 < nkb) gload(kb + 1);
        mlg_f8 tmp[2][4];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) tmp[i][j] = (mlg_f8) 0.0f;
#pragma unroll
        for (int ks = 0; ks < MLX_BK / 16; ++ks) {
            mlg_s8 af[2], bf[4];
#pragma unroll
            for (int i = 0; i < 2; ++i)
                af[i] = __builtin_bit_cast(mlg_s8, *reinterpret_cast<const uint4 *>(&sa[buf][(wr + 16 * i + r) * MLY_AS + 16 * ks + 8 * h]));
#pragma unroll
            for (int j = 0; j < 4; ++j)
                bf[j] = __builtin_bit_cast(mlg_s8, *reinterpret_cast<const uint4 *>(&sb[buf][(wt + 16 * j + r) * MLX_BS + 16 * ks + 8 * h]));
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) tmp[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af[i], bf[j], tmp[i][j]);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (NOSCALE) {
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += tmp[i][j];
            } else {
                const float4 s0 = *reinterpret_cast<const float4 *>(&ss[buf][wr + 16 * i + 8 * h]);
                const float4 s1 = *reinterpret_cast<const float4 *>(&ss[buf][wr + 16 * i + 8 * h + 4]);
                const mlg_f8 sv = { s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w };
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = __builtin_elementwise_fma(tmp[i][j], sv, acc[i][j]);
            }
        }
        if (kb + 1 < nkb) {
            lstore(buf ^ 1);
            __syncthreads();
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int t = n0 + wt + 16 * j + r;
        if (t >= T) continue;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int rb = m0 + wr + 16 * i + 8 * h;
            if (rb >= rows) continue;
            const int nv = rows - rb < 8 ? rows - rb : 8;
            if (OUT16) {
                uint16_t * yo = reinterpret_cast<uint16_t *>(y) + (size_t) t * y_ld + rb;
                for (int e = 0; e < nv; ++e) yo[e] = mlg_bf16_rne(acc[i][j][e]);
            } else {
                float * yo = reinterpret_cast<float *>(y) + (size_t) t * y_ld + rb;
                if (nv == 8 && (((uintptr_t) yo) & 15) == 0) {
                    float4 v0 = make_float4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
                    float4 v1 = make_float4(acc[i][j][4], acc[i][j][5], acc[i][j][6], acc[i][j][7]);
                    if (ACC) {
                        const float4 o0 = reinterpret_cast<const float4 *>(yo)[0], o1 = reinterpret_cast<const float4 *>(yo)[1];
                        v0.x += o0.x; v0.y += o0.y; v0.z += o0.z; v0.w += o0.w;
                        v1.x += o1.x; v1.y += o1.y; v1.z += o1.z; v1.w += o1.w;
                    }
                    reinterpret_cast<float4 *>(yo)[0] = v0; reinterpret_cast<float4 *>(yo)[1] = v1;
                } else {
                    for (int e = 0; e < nv; ++e) yo[e] = ACC ? acc[i][j][e] + yo[e] : acc[i][j][e];
                }
            }
        }
    }
}

// ---- v4 kernel family (G118 tuning sweep): v3's exact math, templated block / wave tile and K slice.
// TM x TN WMMA tiles per wave (16 x 16 each), WGM x WGN waves per block: block tile BM = 16 TM WGM weight rows x BN = 16 TN WGN
// tokens, BK = 32 or 64 (one or two 32-wide scale groups per slice). LDS holds the slice's e4m3 bytes (converted to bf16 at the
// fragment load, exact), the group scales (f32) and the bf16 x rows, double buffered; global loads of slice s + 1 are in
// registers during slice s. Global loads: consecutive threads read consecutive 16-byte chunks of a row (coalesced).
typedef float mlz_f8 __attribute__((ext_vector_type(8)));
template <int TM, int TN, int WGM, int WGN, int BK, bool OUT16, bool ACC, int ABL = 0>
__global__ void __launch_bounds__(32 * WGM * WGN) ikf_mlz_k(const uint8_t * __restrict__ W, int rows, int K,
                                                           const uint16_t * __restrict__ x16, int x_ld,
                                                           void * __restrict__ y, int y_ld, int T) {
    constexpr int NT = 32 * WGM * WGN, BM = 16 * TM * WGM, BN = 16 * TN * WGN, NG = BK / 32;
    constexpr int AS = BK + 16;                    // e4m3 row stride (bytes)
    constexpr int BS = BK + 8;                     // bf16 row stride (elements)
    constexpr int ACH = BM * BK / 16, BCH = BN * BK / 8;   // 16-byte chunks per slice
    constexpr int NA = (ACH + NT - 1) / NT, NB = (BCH + NT - 1) / NT, NS = (BM * NG + NT - 1) / NT;
    __shared__ __attribute__((aligned(16))) uint8_t sa[2][BM * AS];
    __shared__ __attribute__((aligned(16))) uint16_t sb[2][BN * BS];
    __shared__ __attribute__((aligned(16))) float ss[2][BM * NG];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, r = lane & 15, h = lane >> 4;
    const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
    const int wr = (wave / WGN) * (16 * TM), wt = (wave % WGN) * (16 * TN);
    const uint16_t * __restrict__ scales = reinterpret_cast<const uint16_t *>(W + (size_t) rows * K);
    const int nkb = K / BK;
    uint4 ar[NA], br[NB];
    float sr[NS];
    auto gload = [&](int kb) {
        const int k0 = kb * BK;
#pragma unroll
        for (int q = 0; q < NA; ++q) {
            const int c = tid + q * NT, row = c / (BK / 16), col = (c % (BK / 16)) * 16, gr = m0 + row;
            ar[q] = (c < ACH && gr < rows) ? *reinterpret_cast<const uint4 *>(W + (size_t) gr * K + k0 + col) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int q = 0; q < NS; ++q) {
            const int c = tid + q * NT, row = c / NG, g = c % NG, gr = m0 + row;
            float v = 0.0f;
            if (c < BM * NG && gr < rows) {
                __half hs; const uint16_t sv = scales[(size_t) gr * (K / 32) + k0 / 32 + g];
                __builtin_memcpy(&hs, &sv, sizeof(sv));
                v = __half2float(hs);
            }
            sr[q] = v;
        }
#pragma unroll
        for (int q = 0; q < NB; ++q) {
            const int c = tid + q * NT, row = c / (BK / 8), col = (c % (BK / 8)) * 8, gr = n0 + row;
            br[q] = (c < BCH && gr < T) ? *reinterpret_cast<const uint4 *>(x16 + (size_t) gr * x_ld + k0 + col) : make_uint4(0, 0, 0, 0);
        }
    };
    auto lstore = [&](int buf) {
#pragma unroll
        for (int q = 0; q < NA; ++q) {
            const int c = tid + q * NT;
            if (c < ACH) *reinterpret_cast<uint4 *>(&sa[buf][(c / (BK / 16)) * AS + (c % (BK / 16)) * 16]) = ar[q];
        }
#pragma unroll
        for (int q = 0; q < NS; ++q) {
            const int c = tid + q * NT;
            if (c < BM * NG) ss[buf][c] = sr[q];   // [row][group]
        }
#pragma unroll
        for (int q = 0; q < NB; ++q) {
            const int c = tid + q * NT;
            if (c < BCH) *reinterpret_cast<uint4 *>(&sb[buf][(c / (BK / 8)) * BS + (c % (BK / 8)) * 8]) = br[q];
        }
    };
    mlz_f8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = (mlz_f8) 0.0f;
    gload(0);
    lstore(0);
    __syncthreads();
    for (int kb = 0; kb < nkb; ++kb) {
        const int buf = (ABL & 4) ? 0 : (kb & 1);
        if (!(ABL & 4) && !(ABL & 16) && kb + 1 < nkb) gload(kb + 1);   // ABL 16 (timing): no global loads, stores kept
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            mlz_f8 tmp[TM][TN];
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) tmp[i][j] = (mlz_f8) 0.0f;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int kk = 32 * g + 16 * ks + 8 * h;
                mlg_s8 af[TM], bf[TN];
#pragma unroll
                for (int i = 0; i < TM; ++i) {
                    if (ABL & 2) {   // timing ablation: 16 raw bytes as 8 bf16 (no conversion)
                        af[i] = __builtin_bit_cast(mlg_s8, *reinterpret_cast<const uint4 *>(&sa[buf][(wr + 16 * i + r) * AS + (kk & ~15)]));
                    } else {
                    const uint2 q = *reinterpret_cast<const uint2 *>(&sa[buf][(wr + 16 * i + r) * AS + kk]);
                    const uint4 v = make_uint4(mlx_e4m3x2_bf16<0>(q.x), mlx_e4m3x2_bf16<1>(q.x), mlx_e4m3x2_bf16<0>(q.y), mlx_e4m3x2_bf16<1>(q.y));
                    af[i] = __builtin_bit_cast(mlg_s8, v);
                    }
                }
#pragma unroll
                for (int j = 0; j < TN; ++j)
                    bf[j] = __builtin_bit_cast(mlg_s8, *reinterpret_cast<const uint4 *>(&sb[buf][(wt + 16 * j + r) * BS + kk]));
#pragma unroll
                for (int i = 0; i < TM; ++i)
#pragma unroll
                    for (int j = 0; j < TN; ++j) tmp[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af[i], bf[j], tmp[i][j]);
            }
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                if (ABL & 1) {   // timing ablation: no scale fold
#pragma unroll
                    for (int j = 0; j < TN; ++j) acc[i][j] += tmp[i][j];
                    continue;
                }
                mlz_f8 sv;
#pragma unroll
                for (int e = 0; e < 8; ++e) sv[e] = ss[buf][(wr + 16 * i + 8 * h + e) * NG + g];
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = __builtin_elementwise_fma(tmp[i][j], sv, acc[i][j]);
            }
        }
        if (!(ABL & 4) && kb + 1 < nkb) {   // ABL 4 (timing): no global loads / LDS refill / barrier (slice 0 reused)
            lstore(buf ^ 1);
            if (!(ABL & 8)) __syncthreads();   // ABL 8 (timing): no barrier
        }
    }
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int t = n0 + wt + 16 * j + r;
        if (t >= T) continue;
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int rb = m0 + wr + 16 * i + 8 * h;
            if (rb >= rows) continue;
            const int nv = rows - rb < 8 ? rows - rb : 8;
            if (OUT16) {
                uint16_t * yo = reinterpret_cast<uint16_t *>(y) + (size_t) t * y_ld + rb;
                for (int e = 0; e < nv; ++e) yo[e] = mlg_bf16_rne(acc[i][j][e]);
            } else {
                float * yo = reinterpret_cast<float *>(y) + (size_t) t * y_ld + rb;
                if (nv == 8 && (((uintptr_t) yo) & 15) == 0) {
                    float4 v0 = make_float4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
                    float4 v1 = make_float4(acc[i][j][4], acc[i][j][5], acc[i][j][6], acc[i][j][7]);
                    if (ACC) {
                        const float4 o0 = reinterpret_cast<const float4 *>(yo)[0], o1 = reinterpret_cast<const float4 *>(yo)[1];
                        v0.x += o0.x; v0.y += o0.y; v0.z += o0.z; v0.w += o0.w;
                        v1.x += o1.x; v1.y += o1.y; v1.z += o1.z; v1.w += o1.w;
                    }
                    reinterpret_cast<float4 *>(yo)[0] = v0; reinterpret_cast<float4 *>(yo)[1] = v1;
                } else {
                    for (int e = 0; e < nv; ++e) yo[e] = ACC ? acc[i][j][e] + yo[e] : acc[i][j][e];
                }
            }
        }
    }
}
// ---- v5 (G119): the v4 cfg-0 tile with the global loads issued TWO slices ahead (G118 ablation: loads + barrier were 36% of the
// time; one 32-wide slice of compute does not cover the load latency). Two register sets alternate; the loop is unrolled by 2
// so both sets stay in registers. Same exact math (e4m3 -> bf16 at the fragment load, per-group f32 scale fold).
template <int TM, int TN, int WGM, int WGN, bool OUT16, bool ACC>
__global__ void __launch_bounds__(32 * WGM * WGN) ikf_mlw_k(const uint8_t * __restrict__ W, int rows, int K,
                                                           const uint16_t * __restrict__ x16, int x_ld,
                                                           void * __restrict__ y, int y_ld, int T) {
    constexpr int BK = 32;
    constexpr int NT = 32 * WGM * WGN, BM = 16 * TM * WGM, BN = 16 * TN * WGN;
    constexpr int AS = BK + 16, BS = BK + 8;
    constexpr int ACH = BM * BK / 16, BCH = BN * BK / 8;
    constexpr int NA = (ACH + NT - 1) / NT, NB = (BCH + NT - 1) / NT, NS = (BM + NT - 1) / NT;
    __shared__ __attribute__((aligned(16))) uint8_t sa[2][BM * AS];
    __shared__ __attribute__((aligned(16))) uint16_t sb[2][BN * BS];
    __shared__ __attribute__((aligned(16))) float ss[2][BM];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, r = lane & 15, h = lane >> 4;
    const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
    const int wr = (wave / WGN) * (16 * TM), wt = (wave % WGN) * (16 * TN);
    const uint16_t * __restrict__ scales = reinterpret_cast<const uint16_t *>(W + (size_t) rows * K);
    const int nkb = K / BK;
    struct Regs { uint4 a[NA], b[NB]; float s[NS]; };
    auto gload = [&](int kb, Regs & R) {
        const int k0 = kb * BK;
#pragma unroll
        for (int q = 0; q < NA; ++q) {
            const int c = tid + q * NT, row = c / (BK / 16), col = (c % (BK / 16)) * 16, gr = m0 + row;
            R.a[q] = (c < ACH && gr < rows) ? *reinterpret_cast<const uint4 *>(W + (size_t) gr * K + k0 + col) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int q = 0; q < NS; ++q) {
            const int row = tid + q * NT, gr = m0 + row;
            float v = 0.0f;
            if (row < BM && gr < rows) {
                __half hs; const uint16_t sv = scales[(size_t) gr * (K / 32) + k0 / 32];
                __builtin_memcpy(&hs, &sv, sizeof(sv));
                v = __half2float(hs);
            }
            R.s[q] = v;
        }
#pragma unroll
        for (int q = 0; q < NB; ++q) {
            const int c = tid + q * NT, row = c / (BK / 8), col = (c % (BK / 8)) * 8, gr = n0 + row;
            R.b[q] = (c < BCH && gr < T) ? *reinterpret_cast<const uint4 *>(x16 + (size_t) gr * x_ld + k0 + col) : make_uint4(0, 0, 0, 0);
        }
    };
    auto lstore = [&](int buf, const Regs & R) {
#pragma unroll
        for (int q = 0; q < NA; ++q) {
            const int c = tid + q * NT;
            if (c < ACH) *reinterpret_cast<uint4 *>(&sa[buf][(c / (BK / 16)) * AS + (c % (BK / 16)) * 16]) = R.a[q];
        }
#pragma unroll
        for (int q = 0; q < NS; ++q) {
            const int row = tid + q * NT;
            if (row < BM) ss[buf][row] = R.s[q];
        }
#pragma unroll
        for (int q = 0; q < NB; ++q) {
            const int c = tid + q * NT;
            if (c < BCH) *reinterpret_cast<uint4 *>(&sb[buf][(c / (BK / 8)) * BS + (c % (BK / 8)) * 8]) = R.b[q];
        }
    };
    mlz_f8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = (mlz_f8) 0.0f;
    auto compute = [&](int buf) {
        mlz_f8 tmp[TM][TN];
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j) tmp[i][j] = (mlz_f8) 0.0f;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kk = 16 * ks + 8 * h;
            mlg_s8 af[TM], bf[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const uint2 q = *reinterpret_cast<const uint2 *>(&sa[buf][(wr + 16 * i + r) * AS + kk]);
                const uint4 v = make_uint4(mlx_e4m3x2_bf16<0>(q.x), mlx_e4m3x2_bf16<1>(q.x), mlx_e4m3x2_bf16<0>(q.y), mlx_e4m3x2_bf16<1>(q.y));
                af[i] = __builtin_bit_cast(mlg_s8, v);
            }
#pragma unroll
            for (int j = 0; j < TN; ++j)
                bf[j] = __builtin_bit_cast(mlg_s8, *reinterpret_cast<const uint4 *>(&sb[buf][(wt + 16 * j + r) * BS + kk]));
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) tmp[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af[i], bf[j], tmp[i][j]);
        }
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            mlz_f8 sv;
#pragma unroll
            for (int e = 0; e < 8; ++e) sv[e] = ss[buf][wr + 16 * i + 8 * h + e];
#pragma unroll
            for (int j = 0; j < TN; ++j) acc[i][j] = __builtin_elementwise_fma(tmp[i][j], sv, acc[i][j]);
        }
    };
    Regs R0, R1;
    gload(0, R0);
    lstore(0, R0);
    if (nkb > 1) gload(1, R1);
    __syncthreads();
    for (int kb = 0; kb < nkb; kb += 2) {
        // even: compute slice kb (buffer 0); R1 holds kb + 1, R0 is free -> kb + 2
        if (kb + 2 < nkb) gload(kb + 2, R0);
        compute(0);
        if (kb + 1 >= nkb) break;
        lstore(1, R1);
        __syncthreads();
        // odd: compute slice kb + 1 (buffer 1); R0 holds kb + 2, R1 is free -> kb + 3
        if (kb + 3 < nkb) gload(kb + 3, R1);
        compute(1);
        if (kb + 2 >= nkb) break;
        lstore(0, R0);
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int t = n0 + wt + 16 * j + r;
        if (t >= T) continue;
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int rb = m0 + wr + 16 * i + 8 * h;
            if (rb >= rows) continue;
            const int nv = rows - rb < 8 ? rows - rb : 8;
            if (OUT16) {
                uint16_t * yo = reinterpret_cast<uint16_t *>(y) + (size_t) t * y_ld + rb;
                for (int e = 0; e < nv; ++e) yo[e] = mlg_bf16_rne(acc[i][j][e]);
            } else {
                float * yo = reinterpret_cast<float *>(y) + (size_t) t * y_ld + rb;
                if (nv == 8 && (((uintptr_t) yo) & 15) == 0) {
                    float4 v0 = make_float4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
                    float4 v1 = make_float4(acc[i][j][4], acc[i][j][5], acc[i][j][6], acc[i][j][7]);
                    if (ACC) {
                        const float4 o0 = reinterpret_cast<const float4 *>(yo)[0], o1 = reinterpret_cast<const float4 *>(yo)[1];
                        v0.x += o0.x; v0.y += o0.y; v0.z += o0.z; v0.w += o0.w;
                        v1.x += o1.x; v1.y += o1.y; v1.z += o1.z; v1.w += o1.w;
                    }
                    reinterpret_cast<float4 *>(yo)[0] = v0; reinterpret_cast<float4 *>(yo)[1] = v1;
                } else {
                    for (int e = 0; e < nv; ++e) yo[e] = ACC ? acc[i][j][e] + yo[e] : acc[i][j][e];
                }
            }
        }
    }
}
template <int TM, int TN, int WGM, int WGN>
static bool mlw_launch(const uint8_t * w, int rows, int K, const uint16_t * x16, int x_ld, void * y, int y_ld, int T, int accumulate,
                       int out16, hipStream_t st) {
    if (K % 32 != 0) return false;
    constexpr int BM = 16 * TM * WGM, BN = 16 * TN * WGN, NT = 32 * WGM * WGN;
    const dim3 g((unsigned) ((rows + BM - 1) / BM), (unsigned) ((T + BN - 1) / BN));
    if (out16)           hipLaunchKernelGGL((ikf_mlw_k<TM, TN, WGM, WGN, true, false>), g, dim3(NT), 0, st, w, rows, K, x16, x_ld, y, y_ld, T);
    else if (accumulate) hipLaunchKernelGGL((ikf_mlw_k<TM, TN, WGM, WGN, false, true>), g, dim3(NT), 0, st, w, rows, K, x16, x_ld, y, y_ld, T);
    else                 hipLaunchKernelGGL((ikf_mlw_k<TM, TN, WGM, WGN, false, false>), g, dim3(NT), 0, st, w, rows, K, x16, x_ld, y, y_ld, T);
    return hipGetLastError() == hipSuccess;
}

// ---- v6 (G120): 64 x 64 wave tiles (TM = TN = 4, LDS fragment traffic 0.5 per WMMA as rocBLAS's MT128x128 MIWT4) made to fit
// by dropping the per-group partial: before a 32-wide group the accumulator is divided by that group's scale, the two WMMAs
// accumulate onto it, and it is multiplied back (acc = s (acc / s + P)): two f32 roundings per group, no second register
// tile. Activation rows padded to a 16-dword-offset stride against LDS bank conflicts. Block = WGM x WGN waves.
template <int TM, int TN, int WGM, int WGN, int BPAD, bool OUT16, bool ACC>
__global__ void __launch_bounds__(32 * WGM * WGN) ikf_mlv_k(const uint8_t * __restrict__ W, int rows, int K,
                                                           const uint16_t * __restrict__ x16, int x_ld,
                                                           void * __restrict__ y, int y_ld, int T) {
    constexpr int BK = 32;
    constexpr int NT = 32 * WGM * WGN, BM = 16 * TM * WGM, BN = 16 * TN * WGN;
    constexpr int AS = BK + 16, BS = BK + BPAD;
    constexpr int ACH = BM * BK / 16, BCH = BN * BK / 8;
    constexpr int NA = (ACH + NT - 1) / NT, NB = (BCH + NT - 1) / NT, NS = (BM + NT - 1) / NT;
    __shared__ __attribute__((aligned(16))) uint8_t sa[2][BM * AS];
    __shared__ __attribute__((aligned(16))) uint16_t sb[2][BN * BS];
    __shared__ __attribute__((aligned(16))) float ss[2][BM];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, r = lane & 15, h = lane >> 4;
    const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
    const int wr = (wave / WGN) * (16 * TM), wt = (wave % WGN) * (16 * TN);
    const uint16_t * __restrict__ scales = reinterpret_cast<const uint16_t *>(W + (size_t) rows * K);
    const int nkb = K / BK;
    uint4 ar[NA], br[NB];
    float sr[NS];
    auto gload = [&](int kb) {
        const int k0 = kb * BK;
#pragma unroll
        for (int q = 0; q < NA; ++q) {
            const int c = tid + q * NT, row = c / (BK / 16), col = (c % (BK / 16)) * 16, gr = m0 + row;
            ar[q] = (c < ACH && gr < rows) ? *reinterpret_cast<const uint4 *>(W + (size_t) gr * K + k0 + col) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int q = 0; q < NS; ++q) {
            const int row = tid + q * NT, gr = m0 + row;
            float v = 1.0f;   // padding rows: scale 1 (their acc stays 0, no 0 / 0)
            if (row < BM && gr < rows) {
                __half hs; const uint16_t sv = scales[(size_t) gr * (K / 32) + k0 / 32];
                __builtin_memcpy(&hs, &sv, sizeof(sv));
                v = __half2float(hs);
            }
            sr[q] = v;
        }
#pragma unroll
        for (int q = 0; q < NB; ++q) {
            const int c = tid + q * NT, row = c / (BK / 8), col = (c % (BK / 8)) * 8, gr = n0 + row;
            br[q] = (c < BCH && gr < T) ? *reinterpret_cast<const uint4 *>(x16 + (size_t) gr * x_ld + k0 + col) : make_uint4(0, 0, 0, 0);
        }
    };
    auto lstore = [&](int buf) {
#pragma unroll
        for (int q = 0; q < NA; ++q) {
            const int c = tid + q * NT;
            if (c < ACH) *reinterpret_cast<uint4 *>(&sa[buf][(c / (BK / 16)) * AS + (c % (BK / 16)) * 16]) = ar[q];
        }
#pragma unroll
        for (int q = 0; q < NS; ++q) {
            const int row = tid + q * NT;
            if (row < BM) ss[buf][row] = sr[q];
        }
#pragma unroll
        for (int q = 0; q < NB; ++q) {
            const int c = tid + q * NT;
            if (c < BCH) *reinterpret_cast<uint4 *>(&sb[buf][(c / (BK / 8)) * BS + (c % (BK / 8)) * 8]) = br[q];
        }
    };
    mlz_f8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = (mlz_f8) 0.0f;
    gload(0);
    lstore(0);
    __syncthreads();
    for (int kb = 0; kb < nkb; ++kb) {
        const int buf = kb & 1;
        if (kb + 1 < nkb) gload(kb + 1);
        // acc /= s (this group's scale, per weight row)
        mlz_f8 sv[TM];
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            const float4 s0 = *reinterpret_cast<const float4 *>(&ss[buf][wr + 16 * i + 8 * h]);
            const float4 s1 = *reinterpret_cast<const float4 *>(&ss[buf][wr + 16 * i + 8 * h + 4]);
            sv[i] = (mlz_f8) { s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w };
            const mlz_f8 iv = (mlz_f8) 1.0f / sv[i];
#pragma unroll
            for (int j = 0; j < TN; ++j) acc[i][j] *= iv;
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kk = 16 * ks + 8 * h;
            mlg_s8 af[TM], bf[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const uint2 q = *reinterpret_cast<const uint2 *>(&sa[buf][(wr + 16 * i + r) * AS + kk]);
                const uint4 v = make_uint4(mlx_e4m3x2_bf16<0>(q.x), mlx_e4m3x2_bf16<1>(q.x), mlx_e4m3x2_bf16<0>(q.y), mlx_e4m3x2_bf16<1>(q.y));
                af[i] = __builtin_bit_cast(mlg_s8, v);
            }
#pragma unroll
            for (int j = 0; j < TN; ++j)
                bf[j] = __builtin_bit_cast(mlg_s8, *reinterpret_cast<const uint4 *>(&sb[buf][(wt + 16 * j + r) * BS + kk]));
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af[i], bf[j], acc[i][j]);
        }
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int j = 0; j < TN; ++j) acc[i][j] *= sv[i];
        if (kb + 1 < nkb) {
            lstore(buf ^ 1);
            __syncthreads();
        }
    }
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int t = n0 + wt + 16 * j + r;
        if (t >= T) continue;
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int rb = m0 + wr + 16 * i + 8 * h;
            if (rb >= rows) continue;
            const int nv = rows - rb < 8 ? rows - rb : 8;
            if (OUT16) {
                uint16_t * yo = reinterpret_cast<uint16_t *>(y) + (size_t) t * y_ld + rb;
                for (int e = 0; e < nv; ++e) yo[e] = mlg_bf16_rne(acc[i][j][e]);
            } else {
                float * yo = reinterpret_cast<float *>(y) + (size_t) t * y_ld + rb;
                if (nv == 8 && (((uintptr_t) yo) & 15) == 0) {
                    float4 v0 = make_float4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
                    float4 v1 = make_float4(acc[i][j][4], acc[i][j][5], acc[i][j][6], acc[i][j][7]);
                    if (ACC) {
                        const float4 o0 = reinterpret_cast<const float4 *>(yo)[0], o1 = reinterpret_cast<const float4 *>(yo)[1];
                        v0.x += o0.x; v0.y += o0.y; v0.z += o0.z; v0.w += o0.w;
                        v1.x += o1.x; v1.y += o1.y; v1.z += o1.z; v1.w += o1.w;
                    }
                    reinterpret_cast<float4 *>(yo)[0] = v0; reinterpret_cast<float4 *>(yo)[1] = v1;
                } else {
                    for (int e = 0; e < nv; ++e) yo[e] = ACC ? acc[i][j][e] + yo[e] : acc[i][j][e];
                }
            }
        }
    }
}
template <int TM, int TN, int WGM, int WGN, int BPAD>
static bool mlv_launch(const uint8_t * w, int rows, int K, const uint16_t * x16, int x_ld, void * y, int y_ld, int T, int accumulate,
                       int out16, hipStream_t st) {
    if (K % 32 != 0) return false;
    constexpr int BM = 16 * TM * WGM, BN = 16 * TN * WGN, NT = 32 * WGM * WGN;
    const dim3 g((unsigned) ((rows + BM - 1) / BM), (unsigned) ((T + BN - 1) / BN));
    if (out16)           hipLaunchKernelGGL((ikf_mlv_k<TM, TN, WGM, WGN, BPAD, true, false>), g, dim3(NT), 0, st, w, rows, K, x16, x_ld, y, y_ld, T);
    else if (accumulate) hipLaunchKernelGGL((ikf_mlv_k<TM, TN, WGM, WGN, BPAD, false, true>), g, dim3(NT), 0, st, w, rows, K, x16, x_ld, y, y_ld, T);
    else                 hipLaunchKernelGGL((ikf_mlv_k<TM, TN, WGM, WGN, BPAD, false, false>), g, dim3(NT), 0, st, w, rows, K, x16, x_ld, y, y_ld, T);
    return hipGetLastError() == hipSuccess;
}

// ---- v7 (G121): the structure of the tuned hipBLASLt bf16 kernel rocBLAS runs for these shapes on gfx1201
// (Cijk_Alik_Bljk_BSS_..._MT128x128x32_MI16x16x1_..DTVB1..MIWT4_4..PGR2_PLR1..WG32_4_1, disassembled): the activations go
// global -> VGPR directly (no LDS, no barrier for them), only the weights are staged in LDS, 64 x 64 per wave (4 x 4 WMMA
// tiles), one barrier per 32-wide K step, the next step's loads in flight during this one. ML8 specifics, exact math:
// the e4m3 bytes are converted to bf16 once, at the LDS store (exact), and the per-group scale needs no second accumulator
// set: the accumulators carry (sum so far) / s_g of the current group g; at a group change acc *= s_{g-1} / s_g, at the end
// acc *= s_last (one multiply per element per group; the f32 ratio rounding is ~1e-7 relative per group).
// buffer-resource flags for gfx120x (the value CK uses for gfx11/gfx120x, ck/ck.hpp)
#define MLT_RSRC_FLAGS 0x31004000
// two e4m3 bytes (0,1 for HI = false; 2,3 for HI = true) of w -> packed bf16 pair, exact: the bf16 pair is the top half of
// each converted f32. __builtin_amdgcn_perm(S0, S1, sel): selector bytes 0-3 pick from S1, 4-7 from S0. With S0 = b and
// S1 = a, sel 0x07060302 gives low half = a >> 16 and high half = b & 0xffff0000 (same result as mlx_e4m3x2_bf16).
template <bool HI>
__device__ __forceinline__ uint32_t mlt_e4m3_pair_bf16(uint32_t w) {
    const auto p = __builtin_amdgcn_cvt_pk_f32_fp8((int) w, HI);
    return __builtin_amdgcn_perm(__float_as_uint(p[1]), __float_as_uint(p[0]), 0x07060302u);
}
template <int TM, int TN, int WGM, int WGN, bool OUT16, bool ACC, int ABL = 0, bool RPRE = true, bool BSB = false>
__global__ void __launch_bounds__(32 * WGM * WGN) ikf_mlt_k(const uint8_t * __restrict__ W, int rows, int K,
                                                           const uint16_t * __restrict__ x16, int x_ld,
                                                           void * __restrict__ y, int y_ld, int T) {
    constexpr int NT = 32 * WGM * WGN, BM = 16 * TM * WGM, BN = 16 * TN * WGN;
    constexpr int AS = 40;                          // bf16 LDS row stride: 32 + 8 (16-byte fragment reads conflict-free)
    constexpr int ACH = BM * 2;                     // 16-byte e4m3 chunks per K step
    constexpr int NA = (ACH + NT - 1) / NT, NSC = (BM + NT - 1) / NT;
    __shared__ __attribute__((aligned(16))) uint16_t sa[2][BM * AS];
    __shared__ __attribute__((aligned(16))) float ss[2][BM];
    __shared__ __attribute__((aligned(16))) float sfin[BM];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, r = lane & 15, h = lane >> 4;
    const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
    const int wr = (wave / WGN) * (16 * TM), wt = (wave % WGN) * (16 * TN);
    const uint16_t * __restrict__ scales = reinterpret_cast<const uint16_t *>(W + (size_t) rows * K);
    const int nkb = K / 32;
    // buffer resources: the weight bytes (A) and the activation tile (B). Per-thread byte offsets are computed once; the
    // per-step advance goes in the uniform soffset.
    const auto rsA = __builtin_amdgcn_make_buffer_rsrc((void *) W, (short) 0, rows * K, MLT_RSRC_FLAGS);
    const auto rsB = __builtin_amdgcn_make_buffer_rsrc((void *) x16, (short) 0, T * x_ld * 2, MLT_RSRC_FLAGS);
    // A voffsets (rows past the end are clamped to the last one: loaded, never stored)
    int va[NA];
#pragma unroll
    for (int q = 0; q < NA; ++q) {
        const int c = tid + q * NT, row = (c < ACH ? c : 0) >> 1;
        const int gr = m0 + row < rows ? m0 + row : rows - 1;
        va[q] = gr * K + (c & 1) * 16;
    }
    const uint16_t * sp[NSC];
#pragma unroll
    for (int q = 0; q < NSC; ++q) {
        const int row = tid + q * NT, gr = m0 + row < rows ? m0 + row : rows - 1;
        sp[q] = scales + (size_t) (row < BM ? gr : 0) * nkb;
    }
    // B voffsets, bytes: token * x_ld * 2 + 16 h (the ks half adds 32, the step adds 64 through soffset)
    int vb[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int t = n0 + wt + 16 * j + r;
        vb[j] = (t < T ? t : T - 1) * x_ld * 2 + 16 * h;
    }
    uint4 ar[NA];
    uint16_t sraw[NSC];                             // raw fp16 scale bits; converted in lstore_a
    float sprev[NSC];
    auto gload_a = [&](int kb) {
        const int so = kb * 32;
#pragma unroll
        for (int q = 0; q < NA; ++q) {
            const auto v = __builtin_amdgcn_raw_buffer_load_b128(rsA, va[q], so, 0);
            ar[q] = make_uint4(v[0], v[1], v[2], v[3]);
        }
#pragma unroll
        for (int q = 0; q < NSC; ++q) sraw[q] = sp[q][kb];
    };
    // fp16 scale -> f32, zero stand-in, running ratio s_prev / s (first: 1.0), after the WMMAs of the step
    auto lstore_a = [&](int buf, bool first) {
#pragma unroll
        for (int q = 0; q < NA; ++q) {
            const int c = tid + q * NT;
            if (ACH % NT == 0 || c < ACH) {
                const uint4 v = ar[q];
                uint4 * d = reinterpret_cast<uint4 *>(&sa[buf][(c >> 1) * AS + (c & 1) * 16]);
                if constexpr (ABL & 2) {   // ABL 2 (timing): raw bytes, no conversion
                    d[0] = v; d[1] = v;
                } else {
                    const uint4 lo = make_uint4(mlt_e4m3_pair_bf16<false>(v.x), mlt_e4m3_pair_bf16<true>(v.x),
                                                mlt_e4m3_pair_bf16<false>(v.y), mlt_e4m3_pair_bf16<true>(v.y));
                    const uint4 hi = make_uint4(mlt_e4m3_pair_bf16<false>(v.z), mlt_e4m3_pair_bf16<true>(v.z),
                                                mlt_e4m3_pair_bf16<false>(v.w), mlt_e4m3_pair_bf16<true>(v.w));
                    d[0] = lo; d[1] = hi;
                }
            }
        }
#pragma unroll
        for (int q = 0; q < NSC; ++q) {
            const int row = tid + q * NT;
            if (BM % NT == 0 || row < BM) {
                __half hs; const uint16_t sv = sraw[q];
                __builtin_memcpy(&hs, &sv, sizeof(sv));
                const float sr = __half2float(hs);
                const float s = sr != 0.0f ? sr : 0x1p-30f;   // an all-zero group: any nonzero stand-in is exact
                ss[buf][row] = first ? 1.0f : sprev[q] / s;
                sprev[q] = s;
            }
        }
    };
    typedef uint4 mlt_b[TN][2];
    auto gload_b = [&](mlt_b & b, int kb) {
        const int so = kb * 64;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const auto v = __builtin_amdgcn_raw_buffer_load_b128(rsB, vb[j] + 32 * ks, so, 0);
                b[j][ks] = make_uint4(v[0], v[1], v[2], v[3]);
            }
        }
    };
    // one ks half of the B fragments of step kb (BSB)
    auto gload_bk = [&](mlt_b & b, int kb, int ks) {
        const int so = kb * 64;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const auto v = __builtin_amdgcn_raw_buffer_load_b128(rsB, vb[j] + 32 * ks, so, 0);
            b[j][ks] = make_uint4(v[0], v[1], v[2], v[3]);
        }
    };
    mlz_f8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = (mlz_f8) 0.0f;
    mlt_b b0, b1;
    gload_a(0);
    gload_b(b0, 0);
    lstore_a(0, true);
    __syncthreads();
    // group ratio of tile i in LDS buffer buf (ABL 4 (timing): constant ratio, no LDS read)
    auto ratio_of = [&](int buf, int i) {
        if constexpr (ABL & 4) {
            return (mlz_f8) 1.0f;
        } else {
            const float4 r0 = *reinterpret_cast<const float4 *>(&ss[buf][wr + 16 * i + 8 * h]);
            const float4 r1 = *reinterpret_cast<const float4 *>(&ss[buf][wr + 16 * i + 8 * h + 4]);
            mlz_f8 rv = { r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w };
            return rv;
        }
    };
    // RPRE: the ratios of a step are read from LDS right after the barrier that publishes them (no fold work waits on them)
    auto ratios = [&](int buf, mlz_f8 (&rv)[TM]) {
        if constexpr (!(ABL & 1)) {
#pragma unroll
            for (int i = 0; i < TM; ++i) rv[i] = ratio_of(buf, i);
        }
    };
    // one K step on LDS buffer buf. The fold of tile i sits right before its ks = 0 WMMAs, so each multiply has independent
    // WMMA work in front of its consumer. rv: the step's ratios (RPRE); without RPRE they are read at the fold.
    // ld(ks): BSB only, issued after the WMMAs of ks (the last readers of that B half)
    auto mma = [&](int buf, const mlt_b & bc, const mlz_f8 (&rv)[TM], auto && ld) {
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            mlg_s8 af[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i)
                af[i] = *reinterpret_cast<const mlg_s8 *>(&sa[buf][(wr + 16 * i + r) * AS + 16 * ks + 8 * h]);
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                if constexpr (!(ABL & 1)) {   // ABL 1 (timing): no scale fold
                    if (ks == 0) {
                        const mlz_f8 f = RPRE ? rv[i] : ratio_of(buf, i);
#pragma unroll
                        for (int j = 0; j < TN; ++j) acc[i][j] *= f;
                    }
                }
#pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af[i], __builtin_bit_cast(mlg_s8, bc[j][ks]), acc[i][j]);
            }
            if constexpr (BSB) ld(ks);
        }
    };
    // steady state: loads of step kb+1 in flight during step kb, straight-line body, one barrier at the end.
    // rc / rn: ratios of step kb / kb+1 (ping-pong across the unrolled pair)
    // BSB: one B array, step kb+1's B half ks is loaded after the WMMAs of ks in step kb (bn == bc)
    auto step_full = [&](int kb, mlt_b & bc, mlt_b & bn, mlz_f8 (&rc)[TM], mlz_f8 (&rn)[TM]) {
        if constexpr (!(ABL & 16)) gload_a(kb + 1);      // ABL 16 (timing): no A path in the loop
        if constexpr (BSB) {
            mma(kb & 1, bc, rc, [&](int ks) { if constexpr (!(ABL & 8)) gload_bk(bc, kb + 1, ks); });
        } else {
            if constexpr (!(ABL & 8)) gload_b(bn, kb + 1);   // ABL 8 (timing): no B loads in the loop
            mma(kb & 1, bc, rc, [](int) {});
        }
        if constexpr (!(ABL & 16)) {
            lstore_a((kb & 1) ^ 1, false);
            __syncthreads();
        }
        if constexpr (RPRE) ratios((kb & 1) ^ 1, rn);   // step kb+1's ratios, published by the barrier above
    };
    // last step: no loads, no store, no barrier
    auto step_last = [&](int kb, const mlt_b & bc, const mlz_f8 (&rc)[TM]) { mma(kb & 1, bc, rc, [](int) {}); };
    mlt_b & bb = BSB ? b0 : b1;   // B of the odd steps (BSB: the single array)
    mlz_f8 r0[TM], r1[TM];
    if constexpr (RPRE) ratios(0, r0);   // step 0's ratios (all 1.0), after the prologue barrier
    // nkb even and >= 2 (checked by mlt_launch)
    for (int kb = 0; kb < nkb - 2; kb += 2) {
        step_full(kb, b0, bb, r0, r1);
        step_full(kb + 1, bb, b0, r1, r0);
    }
    step_full(nkb - 2, b0, bb, r0, r1);
    step_last(nkb - 1, bb, r1);
#pragma unroll
    for (int q = 0; q < NSC; ++q) {
        const int row = tid + q * NT;
        if (BM % NT == 0 || row < BM) sfin[row] = sprev[q];
    }
    __syncthreads();
    if constexpr (!(ABL & 1)) {   // ABL 1 (timing): no final scale multiply
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            const float4 r0 = *reinterpret_cast<const float4 *>(&sfin[wr + 16 * i + 8 * h]);
            const float4 r1 = *reinterpret_cast<const float4 *>(&sfin[wr + 16 * i + 8 * h + 4]);
            const mlz_f8 rv = { r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w };
#pragma unroll
            for (int j = 0; j < TN; ++j) acc[i][j] *= rv;
        }
    }
#pragma unroll
    for (int j = 0; j < TN; ++j) {
        const int t = n0 + wt + 16 * j + r;
        if (t >= T) continue;
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            const int rb = m0 + wr + 16 * i + 8 * h;
            if (rb >= rows) continue;
            const int nv = rows - rb < 8 ? rows - rb : 8;
            if (OUT16) {
                uint16_t * yo = reinterpret_cast<uint16_t *>(y) + (size_t) t * y_ld + rb;
                if (nv == 8 && (((uintptr_t) yo) & 15) == 0) {
                    uint4 o;
                    o.x = (uint32_t) mlg_bf16_rne(acc[i][j][0]) | ((uint32_t) mlg_bf16_rne(acc[i][j][1]) << 16);
                    o.y = (uint32_t) mlg_bf16_rne(acc[i][j][2]) | ((uint32_t) mlg_bf16_rne(acc[i][j][3]) << 16);
                    o.z = (uint32_t) mlg_bf16_rne(acc[i][j][4]) | ((uint32_t) mlg_bf16_rne(acc[i][j][5]) << 16);
                    o.w = (uint32_t) mlg_bf16_rne(acc[i][j][6]) | ((uint32_t) mlg_bf16_rne(acc[i][j][7]) << 16);
                    *reinterpret_cast<uint4 *>(yo) = o;
                } else {
                    for (int e = 0; e < nv; ++e) yo[e] = mlg_bf16_rne(acc[i][j][e]);
                }
            } else {
                float * yo = reinterpret_cast<float *>(y) + (size_t) t * y_ld + rb;
                if (nv == 8 && (((uintptr_t) yo) & 15) == 0) {
                    float4 v0 = make_float4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
                    float4 v1 = make_float4(acc[i][j][4], acc[i][j][5], acc[i][j][6], acc[i][j][7]);
                    if (ACC) {
                        const float4 o0 = reinterpret_cast<const float4 *>(yo)[0], o1 = reinterpret_cast<const float4 *>(yo)[1];
                        v0.x += o0.x; v0.y += o0.y; v0.z += o0.z; v0.w += o0.w;
                        v1.x += o1.x; v1.y += o1.y; v1.z += o1.z; v1.w += o1.w;
                    }
                    reinterpret_cast<float4 *>(yo)[0] = v0; reinterpret_cast<float4 *>(yo)[1] = v1;
                } else {
                    for (int e = 0; e < nv; ++e) yo[e] = ACC ? acc[i][j][e] + yo[e] : acc[i][j][e];
                }
            }
        }
    }
}
template <int TM, int TN, int WGM, int WGN, bool RPRE = true, bool BSB = false>
static bool mlt_launch(const uint8_t * w, int rows, int K, const uint16_t * x16, int x_ld, void * y, int y_ld, int T, int accumulate,
                       int out16, hipStream_t st) {
    const int nkb = K / 32;
    if (K % 32 != 0 || nkb < 2 || (nkb & 1) != 0) return false;   // the step pairing needs an even nkb >= 2
    constexpr int BM = 16 * TM * WGM, BN = 16 * TN * WGN, NT = 32 * WGM * WGN;
    const dim3 g((unsigned) ((rows + BM - 1) / BM), (unsigned) ((T + BN - 1) / BN));
    if (out16)           hipLaunchKernelGGL((ikf_mlt_k<TM, TN, WGM, WGN, true, false, 0, RPRE, BSB>), g, dim3(NT), 0, st, w, rows, K, x16, x_ld, y, y_ld, T);
    else if (accumulate) hipLaunchKernelGGL((ikf_mlt_k<TM, TN, WGM, WGN, false, true, 0, RPRE, BSB>), g, dim3(NT), 0, st, w, rows, K, x16, x_ld, y, y_ld, T);
    else                 hipLaunchKernelGGL((ikf_mlt_k<TM, TN, WGM, WGN, false, false, 0, RPRE, BSB>), g, dim3(NT), 0, st, w, rows, K, x16, x_ld, y, y_ld, T);
    return hipGetLastError() == hipSuccess;
}
// timing ablations (ABL bits of ikf_mlt_k) on the <4,4,2,4> tile, f32 out, no accumulate
template <int ABL>
static bool mlt_abl_launch(const uint8_t * w, int rows, int K, const uint16_t * x16, int x_ld, void * y, int y_ld, int T,
                           hipStream_t st) {
    const int nkb = K / 32;
    if (K % 32 != 0 || nkb < 2 || (nkb & 1) != 0) return false;   // the step pairing needs an even nkb >= 2
    constexpr int TM = 4, TN = 4, WGM = 2, WGN = 4;
    constexpr int BM = 16 * TM * WGM, BN = 16 * TN * WGN, NT = 32 * WGM * WGN;
    const dim3 g((unsigned) ((rows + BM - 1) / BM), (unsigned) ((T + BN - 1) / BN));
    hipLaunchKernelGGL((ikf_mlt_k<TM, TN, WGM, WGN, false, false, ABL>), g, dim3(NT), 0, st, w, rows, K, x16, x_ld, y, y_ld, T);
    return hipGetLastError() == hipSuccess;
}
// IKF_MLT_CFG (v7 tiles); -1 = per-shape choice
static bool mlt_dispatch(int cfg, const uint8_t * w, int rows, int K, const uint16_t * x16, int x_ld, void * y, int y_ld, int T,
                         int acc, int o16, hipStream_t st) {
    switch (cfg) {
        case 0: return mlt_launch<4, 4, 2, 2>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);   // 128 x 128, 4 waves of 64 x 64
        case 1: return mlt_launch<4, 2, 2, 2>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);   // 128 x 64
        case 2: return mlt_launch<2, 4, 2, 2>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);   // 64 x 128
        case 3: return mlt_launch<2, 2, 2, 2>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);   // 64 x 64
        case 4: return mlt_launch<4, 4, 2, 4>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);   // 128 x 256, 8 waves
        case 5: return mlt_launch<4, 4, 4, 2>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);   // 256 x 128, 8 waves
        case 6: return mlt_launch<2, 2, 1, 2>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);   // 32 x 64, 2 waves
        case 7: return mlt_launch<2, 2, 2, 1>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);   // 64 x 32, 2 waves
        case 8: return mlt_launch<1, 2, 2, 2>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);   // 32 x 64, 4 waves
        // cases 0 and 4 are RPRE = true (the default); 9 / 10 are the same tiles with RPRE = false (ratios read at the fold)
        case 9: return mlt_launch<4, 4, 2, 4, false>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);   // 128 x 256, RPRE off
        case 10: return mlt_launch<4, 4, 2, 2, false>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st); // 128 x 128, RPRE off
        // 20-23: B single buffered (BSB), same tiles as 4 / 0 and 9 / 10
        case 20: return mlt_launch<4, 4, 2, 4, true, true>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);
        case 21: return mlt_launch<4, 4, 2, 4, false, true>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);
        case 22: return mlt_launch<4, 4, 2, 2, true, true>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);
        case 23: return mlt_launch<4, 4, 2, 2, false, true>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);
        case 41: return mlt_abl_launch<1>(w, rows, K, x16, x_ld, y, y_ld, T, st);    // ABL: no scale fold
        case 42: return mlt_abl_launch<2>(w, rows, K, x16, x_ld, y, y_ld, T, st);    // ABL: no fp8 conversion
        case 43: return mlt_abl_launch<7>(w, rows, K, x16, x_ld, y, y_ld, T, st);    // ABL: no scale or conversion
        case 44: return mlt_abl_launch<4>(w, rows, K, x16, x_ld, y, y_ld, T, st);    // ABL: no ratio LDS reads
        case 48: return mlt_abl_launch<8>(w, rows, K, x16, x_ld, y, y_ld, T, st);    // ABL: no B loads in the loop
        case 56: return mlt_abl_launch<16>(w, rows, K, x16, x_ld, y, y_ld, T, st);   // ABL: no A path in the loop
        case 59: return mlt_abl_launch<31>(w, rows, K, x16, x_ld, y, y_ld, T, st);   // ABL: pure WMMA + fragment reads
        default: return false;
    }
}

// v8 (ikf_mls_k): weights are the WMMA N operand, activations the M operand. The accumulator lane then owns one weight row,
// so the per-(row, group) scale is one float per lane per tile (as in CK ck_tile BQuant and llama.cpp MMQ).
// Same staging and step structure as ikf_mlt_k (BSB = false, RPRE = false, ABL = 0). Meant to replace IKF_W16_CACHE.
// FOLD 0: ratio fold as in ikf_mlt_k. FOLD 1: exact, each group's WMMA sum is scaled by its own scale.
template <int TT, int TW, int WGT, int WGW, bool OUT16, bool ACC, int FOLD>
__global__ void __launch_bounds__(32 * WGT * WGW) ikf_mls_k(const uint8_t * __restrict__ W, int rows, int K,
                                                           const uint16_t * __restrict__ x16, int x_ld,
                                                           void * __restrict__ y, int y_ld, int T) {
    static_assert(FOLD == 0 || FOLD == 1, "ikf_mls_k: FOLD must be 0 or 1");
    constexpr int NT = 32 * WGT * WGW, BN = 16 * TT * WGT, BM = 16 * TW * WGW;
    constexpr int AS = 40;                          // bf16 LDS row stride: 32 + 8
    constexpr int ACH = BM * 2;                     // 16-byte e4m3 chunks per K step
    constexpr int NA = (ACH + NT - 1) / NT, NSC = (BM + NT - 1) / NT;
    __shared__ __attribute__((aligned(16))) uint16_t sa[2][BM * AS];
    __shared__ __attribute__((aligned(16))) float ss[FOLD == 0 ? 2 : 1][FOLD == 0 ? BM : 1];
    __shared__ __attribute__((aligned(16))) float sfin[FOLD == 0 ? BM : 1];
    __shared__ __attribute__((aligned(16))) float sc[FOLD == 1 ? 2 : 1][FOLD == 1 ? BM : 1];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, r = lane & 15, h = lane >> 4;
    const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
    const int wt = (wave % WGT) * (16 * TT), wr = (wave / WGT) * (16 * TW);
    const uint16_t * __restrict__ scales = reinterpret_cast<const uint16_t *>(W + (size_t) rows * K);
    const int nkb = K / 32;
    const auto rsA = __builtin_amdgcn_make_buffer_rsrc((void *) W, (short) 0, rows * K, MLT_RSRC_FLAGS);
    const auto rsB = __builtin_amdgcn_make_buffer_rsrc((void *) x16, (short) 0, T * x_ld * 2, MLT_RSRC_FLAGS);
    // A voffsets (rows past the end are clamped to the last one: loaded, never stored)
    int va[NA];
#pragma unroll
    for (int q = 0; q < NA; ++q) {
        const int c = tid + q * NT, row = (c < ACH ? c : 0) >> 1;
        const int gr = m0 + row < rows ? m0 + row : rows - 1;
        va[q] = gr * K + (c & 1) * 16;
    }
    const uint16_t * sp[NSC];
#pragma unroll
    for (int q = 0; q < NSC; ++q) {
        const int row = tid + q * NT, gr = m0 + row < rows ? m0 + row : rows - 1;
        sp[q] = scales + (size_t) (row < BM ? gr : 0) * nkb;
    }
    // B voffsets, bytes: token * x_ld * 2 + 16 h (the ks half adds 32, the step adds 64 through soffset)
    int vb[TT];
#pragma unroll
    for (int i = 0; i < TT; ++i) {
        const int t = n0 + wt + 16 * i + r;
        vb[i] = (t < T ? t : T - 1) * x_ld * 2 + 16 * h;
    }
    uint4 ar[NA];
    uint16_t sraw[NSC];                             // raw fp16 scale bits; converted in lstore_a
    float sprev[NSC];
    auto gload_a = [&](int kb) {
        const int so = kb * 32;
#pragma unroll
        for (int q = 0; q < NA; ++q) {
            if (ACH % NT == 0 || tid + q * NT < ACH) {
                const auto v = __builtin_amdgcn_raw_buffer_load_b128(rsA, va[q], so, 0);
                ar[q] = make_uint4(v[0], v[1], v[2], v[3]);
            }
        }
#pragma unroll
        for (int q = 0; q < NSC; ++q) {
            if (BM % NT == 0 || tid + q * NT < BM) sraw[q] = sp[q][kb];
        }
    };
    // fp16 scale -> f32. FOLD 0: running ratio s_prev / s (first: 1.0). FOLD 1: raw scale into sc.
    auto lstore_a = [&](int buf, bool first) {
#pragma unroll
        for (int q = 0; q < NA; ++q) {
            const int c = tid + q * NT;
            if (ACH % NT == 0 || c < ACH) {
                const uint4 v = ar[q];
                uint4 * d = reinterpret_cast<uint4 *>(&sa[buf][(c >> 1) * AS + (c & 1) * 16]);
                const uint4 lo = make_uint4(mlt_e4m3_pair_bf16<false>(v.x), mlt_e4m3_pair_bf16<true>(v.x),
                                            mlt_e4m3_pair_bf16<false>(v.y), mlt_e4m3_pair_bf16<true>(v.y));
                const uint4 hi = make_uint4(mlt_e4m3_pair_bf16<false>(v.z), mlt_e4m3_pair_bf16<true>(v.z),
                                            mlt_e4m3_pair_bf16<false>(v.w), mlt_e4m3_pair_bf16<true>(v.w));
                d[0] = lo; d[1] = hi;
            }
        }
#pragma unroll
        for (int q = 0; q < NSC; ++q) {
            const int row = tid + q * NT;
            if (BM % NT == 0 || row < BM) {
                __half hs; const uint16_t sv = sraw[q];
                __builtin_memcpy(&hs, &sv, sizeof(sv));
                const float sr = __half2float(hs);
                if constexpr (FOLD == 0) {
                    const float s = sr != 0.0f ? sr : 0x1p-30f;   // an all-zero group: any nonzero stand-in is exact
                    ss[buf][row] = first ? 1.0f : sprev[q] / s;
                    sprev[q] = s;
                } else {
                    sc[buf][row] = sr;                            // zero is fine: the group adds nothing
                }
            }
        }
    };
    typedef uint4 mls_x[TT][2];
    auto gload_b = [&](mls_x & b, int kb) {
        const int so = kb * 64;
#pragma unroll
        for (int i = 0; i < TT; ++i) {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const auto v = __builtin_amdgcn_raw_buffer_load_b128(rsB, vb[i] + 32 * ks, so, 0);
                b[i][ks] = make_uint4(v[0], v[1], v[2], v[3]);
            }
        }
    };
    mlz_f8 acc[TT][TW];
#pragma unroll
    for (int i = 0; i < TT; ++i)
#pragma unroll
        for (int j = 0; j < TW; ++j) acc[i][j] = (mlz_f8) 0.0f;
    // one K step on LDS buffer buf. xc: the activation fragments of this step (direct VGPR loads).
    auto mma = [&](int buf, const mls_x & xc) {
        if constexpr (FOLD == 0) {
            // the ratio of this step, one float per weight tile and lane, before the WMMAs of the step
#pragma unroll
            for (int j = 0; j < TW; ++j) {
                const mlz_f8 f = (mlz_f8) ss[buf][wr + 16 * j + r];
#pragma unroll
                for (int i = 0; i < TT; ++i) acc[i][j] *= f;
            }
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                mlg_s8 wf[TW];
#pragma unroll
                for (int j = 0; j < TW; ++j)
                    wf[j] = *reinterpret_cast<const mlg_s8 *>(&sa[buf][(wr + 16 * j + r) * AS + 16 * ks + 8 * h]);
#pragma unroll
                for (int i = 0; i < TT; ++i)
#pragma unroll
                    for (int j = 0; j < TW; ++j)
                        acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(mlg_s8, xc[i][ks]), wf[j], acc[i][j]);
            }
        } else {
            // per group: WMMA sum of the two K halves, then scaled into acc
            const mlz_f8 zero = (mlz_f8) 0.0f;
#pragma unroll
            for (int j = 0; j < TW; ++j) {
                const float sj = sc[buf][wr + 16 * j + r];
                const mlg_s8 w0 = *reinterpret_cast<const mlg_s8 *>(&sa[buf][(wr + 16 * j + r) * AS + 8 * h]);
                const mlg_s8 w1 = *reinterpret_cast<const mlg_s8 *>(&sa[buf][(wr + 16 * j + r) * AS + 16 + 8 * h]);
#pragma unroll
                for (int i = 0; i < TT; ++i) {
                    mlz_f8 tmp = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(mlg_s8, xc[i][0]), w0, zero);
                    tmp = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(mlg_s8, xc[i][1]), w1, tmp);
                    acc[i][j] = __builtin_elementwise_fma(tmp, (mlz_f8) sj, acc[i][j]);
                }
            }
        }
    };
    // steady state: loads of step kb+1 in flight during step kb, straight-line body, one barrier at the end
    auto step_full = [&](int kb, mls_x & bc, mls_x & bn) {
        gload_a(kb + 1);
        gload_b(bn, kb + 1);
        mma(kb & 1, bc);
        lstore_a((kb & 1) ^ 1, false);
        __syncthreads();
    };
    // last step: no loads, no store, no barrier
    auto step_last = [&](int kb, const mls_x & bc) { mma(kb & 1, bc); };
    mls_x x0, x1;
    gload_a(0);
    gload_b(x0, 0);
    lstore_a(0, true);
    __syncthreads();
    // nkb even and >= 2 (checked by mls_launch)
    for (int kb = 0; kb < nkb - 2; kb += 2) {
        step_full(kb, x0, x1);
        step_full(kb + 1, x1, x0);
    }
    step_full(nkb - 2, x0, x1);
    step_last(nkb - 1, x1);
    if constexpr (FOLD == 0) {
#pragma unroll
        for (int q = 0; q < NSC; ++q) {
            const int row = tid + q * NT;
            if (BM % NT == 0 || row < BM) sfin[row] = sprev[q];
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < TW; ++j) {
            const mlz_f8 f = (mlz_f8) sfin[wr + 16 * j + r];
#pragma unroll
            for (int i = 0; i < TT; ++i) acc[i][j] *= f;
        }
    }
#pragma unroll
    for (int j = 0; j < TW; ++j) {
        const int rr = m0 + wr + 16 * j + r;
        if (rr >= rows) continue;
#pragma unroll
        for (int i = 0; i < TT; ++i) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int t = n0 + wt + 16 * i + 8 * h + e;
                if (t >= T) continue;
                if constexpr (OUT16) {
                    reinterpret_cast<uint16_t *>(y)[(size_t) t * y_ld + rr] = mlg_bf16_rne(acc[i][j][e]);
                } else {
                    float * yo = reinterpret_cast<float *>(y) + (size_t) t * y_ld + rr;
                    if constexpr (ACC) *yo += acc[i][j][e];
                    else *yo = acc[i][j][e];
                }
            }
        }
    }
}
template <int TT, int TW, int WGT, int WGW, int FOLD>
static bool mls_launch(const uint8_t * w, int rows, int K, const uint16_t * x16, int x_ld, void * y, int y_ld, int T, int accumulate,
                       int out16, hipStream_t st) {
    const int nkb = K / 32;
    if (K % 32 != 0 || nkb < 2 || (nkb & 1) != 0) return false;   // the step pairing needs an even nkb >= 2
    constexpr int BN = 16 * TT * WGT, BM = 16 * TW * WGW, NT = 32 * WGT * WGW;
    const dim3 g((unsigned) ((rows + BM - 1) / BM), (unsigned) ((T + BN - 1) / BN));
    if (out16)           hipLaunchKernelGGL((ikf_mls_k<TT, TW, WGT, WGW, true, false, FOLD>), g, dim3(NT), 0, st, w, rows, K, x16, x_ld, y, y_ld, T);
    else if (accumulate) hipLaunchKernelGGL((ikf_mls_k<TT, TW, WGT, WGW, false, true, FOLD>), g, dim3(NT), 0, st, w, rows, K, x16, x_ld, y, y_ld, T);
    else                 hipLaunchKernelGGL((ikf_mls_k<TT, TW, WGT, WGW, false, false, FOLD>), g, dim3(NT), 0, st, w, rows, K, x16, x_ld, y, y_ld, T);
    return hipGetLastError() == hipSuccess;
}
// IKF_MLS_CFG (v8 tiles, TT x TW token/weight tiles per wave, WGT x WGW waves); FOLD 0 = ratio, 1 = exact
static bool mls_dispatch(int cfg, const uint8_t * w, int rows, int K, const uint16_t * x16, int x_ld, void * y, int y_ld, int T,
                         int acc, int o16, hipStream_t st) {
    switch (cfg) {
        case 0: return mls_launch<4, 4, 2, 2, 0>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);
        case 1: return mls_launch<4, 4, 4, 2, 0>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);
        case 2: return mls_launch<4, 4, 2, 4, 0>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);
        case 3: return mls_launch<4, 2, 2, 4, 1>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);
        case 4: return mls_launch<4, 2, 4, 4, 1>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);
        case 5: return mls_launch<4, 4, 2, 2, 1>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);
        case 6: return mls_launch<2, 2, 2, 1, 0>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);
        case 7: return mls_launch<1, 2, 2, 1, 0>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);
        case 8: return mls_launch<2, 1, 2, 2, 0>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);
        case 9: return mls_launch<2, 2, 4, 1, 0>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);
        case 10: return mls_launch<4, 2, 2, 2, 0>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);
        case 11: return mls_launch<2, 2, 2, 2, 1>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);
        default: return false;
    }
}

template <int TM, int TN, int WGM, int WGN, int BK>
static bool mlz_launch(const uint8_t * w, int rows, int K, const uint16_t * x16, int x_ld, void * y, int y_ld, int T, int accumulate,
                       int out16, hipStream_t st) {
    if (K % BK != 0) return false;
    constexpr int BM = 16 * TM * WGM, BN = 16 * TN * WGN, NT = 32 * WGM * WGN;
    const dim3 g((unsigned) ((rows + BM - 1) / BM), (unsigned) ((T + BN - 1) / BN));
    if (out16)           hipLaunchKernelGGL((ikf_mlz_k<TM, TN, WGM, WGN, BK, true, false>), g, dim3(NT), 0, st, w, rows, K, x16, x_ld, y, y_ld, T);
    else if (accumulate) hipLaunchKernelGGL((ikf_mlz_k<TM, TN, WGM, WGN, BK, false, true>), g, dim3(NT), 0, st, w, rows, K, x16, x_ld, y, y_ld, T);
    else                 hipLaunchKernelGGL((ikf_mlz_k<TM, TN, WGM, WGN, BK, false, false>), g, dim3(NT), 0, st, w, rows, K, x16, x_ld, y, y_ld, T);
    return hipGetLastError() == hipSuccess;
}
// IKF_MLG_CFG: the tile configuration of the v4 family (G118 sweep)
static bool mlz_dispatch(int cfg, const uint8_t * w, int rows, int K, const uint16_t * x16, int x_ld, void * y, int y_ld, int T,
                         int acc, int o16, hipStream_t st) {
    switch (cfg) {
        case 0: return mlz_launch<2, 4, 4, 2, 32>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);   // 128 x 128, 8 waves, BK 32
        case 1: return mlz_launch<2, 4, 4, 2, 64>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);   // 128 x 128, 8 waves, BK 64
        case 2: return mlz_launch<4, 2, 2, 4, 64>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);   // 128 x 128, 8 waves (64 x 32)
        case 3: return mlz_launch<2, 4, 2, 2, 64>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);   // 64 x 128, 4 waves
        case 4: return mlz_launch<2, 2, 4, 4, 64>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);   // 128 x 128, 16 waves (32 x 32)
        case 5: return mlz_launch<4, 2, 4, 2, 64>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);   // 256 x 64, 8 waves
        case 6: return mlz_launch<2, 4, 4, 2, 32>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);   // (= 0)
        case 7: return mlz_launch<2, 2, 2, 2, 64>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);   // 64 x 64, 4 waves (small shapes)
        case 8: return mlz_launch<4, 2, 2, 2, 64>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);   // 128 x 64, 4 waves
        case 9: return mlz_launch<2, 4, 4, 1, 64>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);   // 128 x 64, 4 waves (32 x 64)
        case 10: return mlw_launch<2, 4, 4, 2>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);   // v5: 128 x 128, prefetch 2
        case 11: return mlw_launch<2, 2, 4, 4>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);   // v5: 128 x 128, 16 waves
        case 12: return mlw_launch<2, 2, 2, 2>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);   // v5: 64 x 64, 4 waves
        case 13: return mlw_launch<2, 4, 2, 2>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);   // v5: 64 x 128, 4 waves
        case 14: return mlv_launch<4, 4, 2, 2, 8>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);    // v6: 128 x 128, 4 waves 64 x 64
        case 15: return mlv_launch<4, 4, 2, 2, 16>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);   // v6, x row pad 16
        case 16: return mlv_launch<4, 4, 2, 4, 8>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);    // v6: 128 x 256, 8 waves
        case 17: return mlv_launch<4, 4, 4, 2, 8>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);    // v6: 256 x 128, 8 waves
        case 18: return mlv_launch<4, 2, 2, 4, 8>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);    // v6: 128 x 128, 8 waves 64 x 32
        case 19: return mlv_launch<2, 4, 4, 2, 8>(w, rows, K, x16, x_ld, y, y_ld, T, acc, o16, st);    // v6: 128 x 128, 8 waves 32 x 64
        // timing ablations of cfg 0 (plain output only): 21 no fold, 22 no conversion, 24 no loads / barrier, 27 all three
        case 21: case 22: case 23: case 24: case 25: case 26: case 27: case 28: case 36: {
            const dim3 g((unsigned) ((rows + 127) / 128), (unsigned) ((T + 127) / 128));
            switch (cfg - 20) {
                case 1: hipLaunchKernelGGL((ikf_mlz_k<2, 4, 4, 2, 32, false, false, 1>), g, dim3(256), 0, st, w, rows, K, x16, x_ld, y, y_ld, T); break;
                case 2: hipLaunchKernelGGL((ikf_mlz_k<2, 4, 4, 2, 32, false, false, 2>), g, dim3(256), 0, st, w, rows, K, x16, x_ld, y, y_ld, T); break;
                case 3: hipLaunchKernelGGL((ikf_mlz_k<2, 4, 4, 2, 32, false, false, 3>), g, dim3(256), 0, st, w, rows, K, x16, x_ld, y, y_ld, T); break;
                case 4: hipLaunchKernelGGL((ikf_mlz_k<2, 4, 4, 2, 32, false, false, 4>), g, dim3(256), 0, st, w, rows, K, x16, x_ld, y, y_ld, T); break;
                case 5: hipLaunchKernelGGL((ikf_mlz_k<2, 4, 4, 2, 32, false, false, 5>), g, dim3(256), 0, st, w, rows, K, x16, x_ld, y, y_ld, T); break;
                case 6: hipLaunchKernelGGL((ikf_mlz_k<2, 4, 4, 2, 32, false, false, 6>), g, dim3(256), 0, st, w, rows, K, x16, x_ld, y, y_ld, T); break;
                case 7: hipLaunchKernelGGL((ikf_mlz_k<2, 4, 4, 2, 32, false, false, 7>), g, dim3(256), 0, st, w, rows, K, x16, x_ld, y, y_ld, T); break;
                case 8: hipLaunchKernelGGL((ikf_mlz_k<2, 4, 4, 2, 32, false, false, 8>), g, dim3(256), 0, st, w, rows, K, x16, x_ld, y, y_ld, T); break;
                default: hipLaunchKernelGGL((ikf_mlz_k<2, 4, 4, 2, 32, false, false, 16>), g, dim3(256), 0, st, w, rows, K, x16, x_ld, y, y_ld, T); break;
            }
            return hipGetLastError() == hipSuccess;
        }
        default: return false;
    }
}

// W: ML8 dense layout (rfp_ml8_repack); x16: bf16 [T][x_ld]; y: f32 [T][y_ld] (out16 = 0) or bf16 [T][y_ld] (out16 = 1, no
// accumulate). K % 32 == 0, x rows 16-byte aligned.
bool ikf_gemm_ml8_x16(const void * W, int rows, int K, const uint16_t * x16, int x_ld, void * y, int y_ld, int T, int accumulate,
                      int out16, hipStream_t st) {
    if (!W || !x16 || !y || rows <= 0 || K <= 0 || (K % MLG_BK) != 0 || T <= 0 || T > IKF_MAX_CHUNK) return false;
    if (x_ld < K || (x_ld % 8) != 0 || y_ld < rows || (out16 && accumulate)) return false;
    if ((((uintptr_t) x16) & 15) != 0 || (((uintptr_t) W) & 15) != 0) return false;
    const uint8_t * w = (const uint8_t *) W;
    static const int ver = [] { const char * e = getenv("IKF_MLG_V"); return e ? atoi(e) : 3; }();
    static const bool noscale = [] { const char * e = getenv("IKF_MLG_NOSCALE"); return e && atoi(e) == 1; }();   // timing only
    if (ver == 7) {   // v7 (rocBLAS structure), IKF_MLT_CFG
        static const int cfg = [] { const char * e = getenv("IKF_MLT_CFG"); return e ? atoi(e) : 0; }();
        return mlt_dispatch(cfg, w, rows, K, x16, x_ld, y, y_ld, T, accumulate, out16, st);
    }
    if (ver == 8) {   // v8 (ikf_mls_k), IKF_MLS_CFG
        static const int cfg = [] { const char * e = getenv("IKF_MLS_CFG"); return e ? atoi(e) : 0; }();
        return mls_dispatch(cfg, w, rows, K, x16, x_ld, y, y_ld, T, accumulate, out16, st);
    }
    if (ver == 4) {   // v4 family, IKF_MLG_CFG
        static const int cfg = [] { const char * e = getenv("IKF_MLG_CFG"); return e ? atoi(e) : 1; }();
        return mlz_dispatch(cfg, w, rows, K, x16, x_ld, y, y_ld, T, accumulate, out16, st);
    }
    if (ver == 3) {   // exact-weight v3
        const dim3 g3((unsigned) ((rows + MLX_BM - 1) / MLX_BM), (unsigned) ((T + MLX_BN - 1) / MLX_BN));
        if (noscale)         hipLaunchKernelGGL((ikf_gemm_ml8y_k<false, false, true>), g3, dim3(256), 0, st, w, rows, K, x16, x_ld, y, y_ld, T);
        else if (out16)      hipLaunchKernelGGL((ikf_gemm_ml8y_k<true, false, false>), g3, dim3(256), 0, st, w, rows, K, x16, x_ld, y, y_ld, T);
        else if (accumulate) hipLaunchKernelGGL((ikf_gemm_ml8y_k<false, true, false>), g3, dim3(256), 0, st, w, rows, K, x16, x_ld, y, y_ld, T);
        else                 hipLaunchKernelGGL((ikf_gemm_ml8y_k<false, false, false>), g3, dim3(256), 0, st, w, rows, K, x16, x_ld, y, y_ld, T);
        return hipGetLastError() == hipSuccess;
    }
    if (ver == 2) {   // exact-weight v2
        const dim3 g2((unsigned) ((rows + MLX_BM - 1) / MLX_BM), (unsigned) ((T + MLX_BN - 1) / MLX_BN));
        if (out16)           hipLaunchKernelGGL((ikf_gemm_ml8x_k<true, false>), g2, dim3(256), 0, st, w, rows, K, x16, x_ld, y, y_ld, T);
        else if (accumulate) hipLaunchKernelGGL((ikf_gemm_ml8x_k<false, true>), g2, dim3(256), 0, st, w, rows, K, x16, x_ld, y, y_ld, T);
        else                 hipLaunchKernelGGL((ikf_gemm_ml8x_k<false, false>), g2, dim3(256), 0, st, w, rows, K, x16, x_ld, y, y_ld, T);
        return hipGetLastError() == hipSuccess;
    }
    const dim3 grid((unsigned) ((rows + MLG_BM - 1) / MLG_BM), (unsigned) ((T + MLG_BN - 1) / MLG_BN));
    if (out16)           hipLaunchKernelGGL((ikf_gemm_ml8_x16_k<true, false>), grid, dim3(128), 0, st, w, rows, K, x16, x_ld, y, y_ld, T);
    else if (accumulate) hipLaunchKernelGGL((ikf_gemm_ml8_x16_k<false, true>), grid, dim3(128), 0, st, w, rows, K, x16, x_ld, y, y_ld, T);
    else                 hipLaunchKernelGGL((ikf_gemm_ml8_x16_k<false, false>), grid, dim3(128), 0, st, w, rows, K, x16, x_ld, y, y_ld, T);
    return hipGetLastError() == hipSuccess;
}

// ikf_gemm_bf16_x16 with a bf16 output (y16 = RNE(x16 . W^T), f32 accumulate): a GEMM whose only readers are other
// bf16 GEMMs (controller down -> gain/forget) writes their input directly, no ikf_cvt_bf16 between them.
bool ikf_gemm_bf16_x16_o16(const void * W, int rows, int K, const uint16_t * x16, int x16_ld, uint16_t * y16, int y_ld,
                           int T, hipStream_t st) {
    if (!W || !x16 || !y16 || rows <= 0 || K <= 0 || T <= 0 || T > IKF_MAX_CHUNK) return false;
    if (x16_ld < K || y_ld < rows) return false;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= IK_MAX_DEV) return false;
    rocblas_handle h = get_handle(dev);
    if (!h) return false;
    if (rocblas_set_stream(h, st) != rocblas_status_success) return false;
    const float alpha = 1.0f, beta = 0.0f;
    const rocblas_status s = rocblas_gemm_ex(h,
        rocblas_operation_transpose, rocblas_operation_none,
        rows, T, K,
        &alpha,
        W, rocblas_datatype_bf16_r, K,
        x16, rocblas_datatype_bf16_r, x16_ld,
        &beta,
        y16, rocblas_datatype_bf16_r, y_ld,
        y16, rocblas_datatype_bf16_r, y_ld,
        rocblas_datatype_f32_r,
        rocblas_gemm_algo_standard, 0, 0);
    return s == rocblas_status_success;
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

IKF_KST_SETTER(ikf_kst_set_gemv)
