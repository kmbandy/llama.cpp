// rfp-moe.cu -- expert-grouped MoE on the matrix cores (rfp.h section 2), any width D / expert width F, NVFP4 or ML8
// radiance expert blobs, SITU / SwiGLU / GeGLU. Generalized from the Inkling-2 kernel (ggml-cuda/inkling/ik-moe.cu,
// ikw_*), same numerics:
//   A (weights) enter the bf16 WMMA exactly: NVFP4 e2m1 * e4m3 group scale (<= 6 significant bits), ML8 e4m3 (its f32
//   32-K group scale is applied per row after each 32-K pair of WMMAs). B (activations) = bf16 hi + lo (two WMMAs).
//   NVFP4 per-row G multiplier, the activation and the routing weight in f32.
// Work: K1 buckets the (token, slot) pairs by gate pointer (= expert) and converts x to B fragments; K2 (gate/up) and
// K3 (down) are one fused persistent kernel (IKF_MOE_RW_OLD=1: two kernels looping a fixed grid over items = (expert
// group, block of 8 row tiles)): wave = one tile (gate/up: a gate tile and its up tile), taken from a queue in
// (gate/up tiles, then down tiles) order, all K per wave in chunks of RFP_C 16-K groups (weights, scales and B
// fragments of a chunk loaded before its WMMAs); K4 sums the k slots of each token in a fixed order. The bodies are in
// rfp-moe-body.cuh.

#include "rfp.h"
#include "rfp-moe-body.cuh"
#include "rfp-prog.h"
#include "rfp-ops.h"

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdlib>

namespace {

// ---- K1: grouping + x fragments --------------------------------------------------------------------------------
__global__ void __launch_bounds__(RW_THREADS) rw_prep_k(const uint8_t * const * __restrict__ tbl, int P,
                                                        const float * __restrict__ x, int x_ld, int T, int D, int par) {
    __shared__ rw_prep_lds s;
    rw_prep_body(rw_prep_args{tbl, P, x, x_ld, T, D, par}, rfp_vb_hw(), s);
}

// ---- K2: gate/up -------------------------------------------------------------------------------------------------
template <int ET>
__global__ void __launch_bounds__(RW_THREADS) rw_gu_k(const rfp_moe_desc d) {
    __shared__ rw_gu_lds s;
    rw_gu_body<ET>(d, rfp_vb_hw(), s);
}

// ---- K3: down ----------------------------------------------------------------------------------------------------
template <int ET>
__global__ void __launch_bounds__(RW_THREADS) rw_dn_k(const rfp_moe_desc d) {
    __shared__ rw_dn_lds s;
    rw_dn_body<ET>(d, rfp_vb_hw(), s);
}

// ---- K2+K3 fused (direct path): one queue of gate/up and down wave tiles ----------------------------------------
template <int ET>
__global__ void __launch_bounds__(RW_THREADS) rw_moe_k(const rfp_moe_desc d) {
    rw_moe_fused_body<ET>(d);
}

// V2 fused path (IKF_MOE_V2=1): pipelined tiles, pre-split gate/up output (rfp-moe-body.cuh). L: NVFP4 LUT decode.
template <int ET, bool L = false>
__global__ void __launch_bounds__(RW_THREADS) rw_moe2_k(const rfp_moe_desc d) {
    rw_moe2_fused_body<ET, L, false>(d);
}
// IKF_MOE_GU2=1: gate/up items of two row tiles (rw_gu_tile2x2). Same bits.
template <int ET, bool L>
__global__ void __launch_bounds__(RW_THREADS) rw_moe2p_k(const rfp_moe_desc d) {
    rw_moe2_fused_body<ET, L, true>(d);
}

// ---- K4: fixed-order slot sum --------------------------------------------------------------------------------------
__global__ void __launch_bounds__(RW_THREADS) rw_combine_k(float * __restrict__ y, int y_ld, int k, int D, int accumulate) {
    __shared__ rw_combine_lds s;
    rw_combine_body(rw_combine_args{y, y_ld, k, D, accumulate}, rfp_vb_hw(), s);
}

// Device ranges of the four phases of one expert-grouped MoE launch (P = T*k pairs). The expert blob pointer tables and
// the routing weights are read; the x / y activations are read / written; the scratch of the phases (rw_grp_*, rw_xf,
// rw_h, rw_dn) is tagged. Expert weight blobs are read-only and are not listed.
void moe_prep_rw(rfp_rw & rw, const rfp_moe_desc * d, int P) {
    rw.rn(d->gate_ptr, (size_t) P);
    rw.rn(d->x, (size_t) d->T * d->x_ld);
    rw.wt(RFP_TAG_MOE_GRP).wt(RFP_TAG_MOE_XF);
}
void moe_gu_rw(rfp_rw & rw, const rfp_moe_desc * d, int P) {
    rw.rn(d->gate_ptr, (size_t) P);
    if (d->up_ptr) rw.rn(d->up_ptr, (size_t) P);
    rw.rn(d->w, (size_t) P);
    rw.rt(RFP_TAG_MOE_GRP).rt(RFP_TAG_MOE_XF).wt(RFP_TAG_MOE_H);
}
void moe_dn_rw(rfp_rw & rw, const rfp_moe_desc * d, int P) {
    rw.rn(d->down_ptr, (size_t) P);
    rw.rt(RFP_TAG_MOE_GRP).rt(RFP_TAG_MOE_H).wt(RFP_TAG_MOE_DN);
}
void moe_combine_rw(rfp_rw & rw, const rfp_moe_desc * d) {
    rw.rt(RFP_TAG_MOE_DN);
    if (d->accumulate) rw.rn(d->y, (size_t) d->T * d->y_ld);
    rw.wn(d->y, (size_t) d->T * d->y_ld);
}

// A/B switches (host, read once): IKF_MOE_RW_OLD=1 runs the split gate/up and down kernels (four launches, as before);
// IKF_MOE_V2=1 runs the V2 fused path (pipelined tiles, pre-split gate/up output); same numerics as the default.
// IKF_MOE_RW_GRID=<n> sets the persistent grid of the fused path (default 256 blocks of 8 waves).
bool rw_old_path() {
    static const bool old = [] { const char * e = std::getenv("IKF_MOE_RW_OLD"); return e && e[0] == '1'; }();
    return old;
}
int rw_fused_grid() {
    static const int g = [] { const char * e = std::getenv("IKF_MOE_RW_GRID"); const int v = e ? std::atoi(e) : 256; return v > 0 ? v : 256; }();
    return g;
}

bool rw_v2_path() {
    static const bool v2 = [] { const char * e = std::getenv("IKF_MOE_V2"); return e && e[0] == '1'; }();
    return v2;
}

// IKF_MOE_FP4LUT=1 (with IKF_MOE_V2=1): NVFP4 A fragments via rw_frag_a_lut (variant 3); same output bits
bool rw_fp4lut_path() {
    static const bool lut = [] { const char * e = std::getenv("IKF_MOE_FP4LUT"); return e && e[0] == '1'; }();
    return lut;
}

// IKF_PREP_PAR=1: the expert grouping in rw_prep_k uses unrolled independent scans (same member order as the default)
int rw_prep_par() {
    static const int par = [] { const char * e = std::getenv("IKF_PREP_PAR"); return e && e[0] == '1' ? 1 : 0; }();
    return par;
}

// IKF_FOLD_COMBINE (rfp.h): the combine of the last deferred MoE. g_defer is the request for the next call.
struct rw_pend_comb { bool on; float * y; int k, D, T, accumulate; hipStream_t st; };
rw_pend_comb g_pc = {};
bool g_defer = false;

void rw_pend_launch(const rw_pend_comb & c) {
    hipLaunchKernelGGL(rw_combine_k, dim3((c.D + RW_THREADS - 1) / RW_THREADS, c.T), dim3(RW_THREADS), 0, c.st, c.y, c.D,
                       c.k, c.D, c.accumulate);
}

} // namespace

extern "C" bool rfp_moe_defer_next(int on) {
    g_defer = on != 0;
    return true;
}

extern "C" bool rfp_moe_flush_combine(void) {
    if (!g_pc.on) return true;
    const rw_pend_comb c = g_pc;
    g_pc.on = false;
    rw_pend_launch(c);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool rfp_moe_take_fold(const float * y, int D, const float ** dn, int * k) {
    if (!g_pc.on || g_pc.y != y || g_pc.D != D) return false;
    static const float * base = [] {
        void * a = nullptr;
        return hipGetSymbolAddress(&a, HIP_SYMBOL(rw_dn)) == hipSuccess ? (const float *) a : nullptr;
    }();
    if (!base) return false;
    g_pc.on = false;
    *dn = base;
    *k = g_pc.k;
    return true;
}

extern "C" bool rfp_moe_wmma(const struct rfp_moe_desc * d, hipStream_t st) {
    return rfp_moe_wmma_v(d, st, rw_old_path() ? 2 : rw_v2_path() ? (rw_fp4lut_path() ? 3 : 1) : 0);
}

extern "C" bool rfp_moe_wmma_v(const struct rfp_moe_desc * d, hipStream_t st, int variant) {
    const bool defer_req = g_defer;
    g_defer = false;
    if (!d || d->k < 1 || d->k > 16 || d->T < 1 || d->T > RFP_MOE_MAX_T || d->T * d->k > RW_MAXP) return false;
    if (d->D <= 0 || d->F <= 0 || d->D % 128 != 0 || d->F % 128 != 0 || d->D > RFP_MOE_MAX_D || d->F > RFP_MOE_MAX_F) return false;
    if (!d->gate_ptr || !d->down_ptr || !d->x || !d->w || !d->y || d->x_ld < d->D || (d->x_ld & 3) != 0 || d->y_ld < d->D) return false;
    if (d->etype != RFP_E_NVFP4R && d->etype != RFP_E_ML8FP8 && d->etype != RFP_E_NVFP4W) return false;
    const bool w16 = d->etype == RFP_E_NVFP4W;
    if (w16 && variant != 1 && variant != 3) return false;   // the 16-byte layout has V2 kernels only
    if (d->act < RFP_ACT_SITU || d->act > RFP_ACT_GEGLU || (d->act == RFP_ACT_SITU && !(d->act_a > 0.f))) return false;
    const int P = d->T * d->k;
    const dim3 blk(RW_THREADS);
    rfp_rec_seg_heavy(st);
    if (rfp_rec_active() && !rfp_rec_segmented()) {
        if (w16) return false;
        const rw_prep_args pa = { d->gate_ptr, P, d->x, d->x_ld, d->T, d->D, rw_prep_par() };
        const bool nv = d->etype == RFP_E_NVFP4R;
        const rw_combine_args ca = { d->y, d->y_ld, d->k, d->D, d->accumulate };
        rfp_rw r_prep, r_gu, r_dn, r_comb;
        moe_prep_rw(r_prep, d, P);
        moe_gu_rw(r_gu, d, P);
        moe_dn_rw(r_dn, d, P);
        moe_combine_rw(r_comb, d);
        return rfp_rec_emit_rw(RFP_OP_MOE_PREP, 1 + 18, 1, 1, &pa, sizeof(pa), sizeof(rw_prep_lds), r_prep) &&
               rfp_rec_emit_rw(nv ? RFP_OP_MOE_GU_NV : RFP_OP_MOE_GU_ML8, 256, 1, 1, d, sizeof(*d), sizeof(rw_gu_lds), r_gu) &&
               rfp_rec_emit_rw(nv ? RFP_OP_MOE_DN_NV : RFP_OP_MOE_DN_ML8, 256, 1, 1, d, sizeof(*d), sizeof(rw_dn_lds), r_dn) &&
               rfp_rec_emit_rw(RFP_OP_MOE_COMBINE, (d->D + RW_THREADS - 1) / RW_THREADS, d->T, 1, &ca, sizeof(ca),
                               sizeof(rw_combine_lds), r_comb);
    }
    // the scratch (rw_dn) is reused by this call: an older deferred combine runs first
    if (g_pc.on) {
        const rw_pend_comb c = g_pc;
        g_pc.on = false;
        rw_pend_launch(c);
    }
    hipLaunchKernelGGL(rw_prep_k, dim3(1 + 18), blk, 0, st, d->gate_ptr, P, d->x, d->x_ld, d->T, d->D, rw_prep_par());
    const bool nv = d->etype != RFP_E_ML8FP8;
    if (w16) {
        const dim3 fgrid(rw_fused_grid());
        if (variant == 3) hipLaunchKernelGGL((rw_moe2_k<RFP_E_NVFP4W, true>), fgrid, blk, 0, st, *d);
        else              hipLaunchKernelGGL((rw_moe2_k<RFP_E_NVFP4W, false>), fgrid, blk, 0, st, *d);
    } else if (variant != 2) {
        // fused gate/up + down over one wave-tile queue (the queue and the handshake counters are reset by prep)
        const dim3 fgrid(rw_fused_grid());
        if (variant == 1 || variant == 3) {
            // variant 3 = V2 with the NVFP4 LUT decode; ML8 has no LUT path and runs plain V2
            static const bool gu2 = [] { const char * e = getenv("IKF_MOE_GU2"); return e && atoi(e) == 1; }();
            // NVFP4 only, and only for verify-size routing (T * k >= 40: expert unions of ~26..65 in practice):
            // two-tile items halve the activation traffic per weight byte (+6..10% on the bench) but halve the item
            // count, which loses for small unions (T = 1, pools of 8..16) and for ML8 (twice the weight bytes per item)
            if (gu2 && nv && d->T * d->k >= 40 && (d->F / 16) % 2 == 0) {
                if (nv && variant == 3) hipLaunchKernelGGL((rw_moe2p_k<RFP_E_NVFP4R, true>), fgrid, blk, 0, st, *d);
                else if (nv)            hipLaunchKernelGGL((rw_moe2p_k<RFP_E_NVFP4R, false>), fgrid, blk, 0, st, *d);
                else                    hipLaunchKernelGGL((rw_moe2p_k<RFP_E_ML8FP8, false>), fgrid, blk, 0, st, *d);
            } else
            if (nv && variant == 3) hipLaunchKernelGGL((rw_moe2_k<RFP_E_NVFP4R, true>), fgrid, blk, 0, st, *d);
            else if (nv)            hipLaunchKernelGGL((rw_moe2_k<RFP_E_NVFP4R, false>), fgrid, blk, 0, st, *d);
            else                    hipLaunchKernelGGL((rw_moe2_k<RFP_E_ML8FP8, false>), fgrid, blk, 0, st, *d);
        } else {
            if (nv) hipLaunchKernelGGL(rw_moe_k<RFP_E_NVFP4R>, fgrid, blk, 0, st, *d);
            else    hipLaunchKernelGGL(rw_moe_k<RFP_E_ML8FP8>, fgrid, blk, 0, st, *d);
        }
    } else {
        const int grid = 256;   // fixed grid, items read on device
        if (nv) {
            hipLaunchKernelGGL(rw_gu_k<RFP_E_NVFP4R>, dim3(grid), blk, 0, st, *d);
            hipLaunchKernelGGL(rw_dn_k<RFP_E_NVFP4R>, dim3(grid), blk, 0, st, *d);
        } else {
            hipLaunchKernelGGL(rw_gu_k<RFP_E_ML8FP8>, dim3(grid), blk, 0, st, *d);
            hipLaunchKernelGGL(rw_dn_k<RFP_E_ML8FP8>, dim3(grid), blk, 0, st, *d);
        }
    }
    if (defer_req && !rfp_rec_active() && d->accumulate == 0 && d->y_ld == d->D) {
        g_pc = rw_pend_comb{ true, d->y, d->k, d->D, d->T, 0, st };   // combine left to the consumer (rfp.h)
    } else {
        hipLaunchKernelGGL(rw_combine_k, dim3((d->D + RW_THREADS - 1) / RW_THREADS, d->T), blk, 0, st, d->y, d->y_ld, d->k,
                           d->D, d->accumulate);
    }
    return hipGetLastError() == hipSuccess;
}
