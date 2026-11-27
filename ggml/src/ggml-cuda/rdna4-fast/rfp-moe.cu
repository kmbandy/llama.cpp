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
#include "../inkling/ik-kstamp.cuh"
#include "rfp-moe-body.cuh"
#include "rfp-prog.h"
#include "rfp-ops.h"

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>

namespace {

// ---- K1: grouping + x fragments --------------------------------------------------------------------------------
__global__ void __launch_bounds__(RW_THREADS) rw_prep_k(const uint8_t * const * __restrict__ tbl, int P,
                                                        const float * __restrict__ x, int x_ld, int T, int D, int par,
                                                        int skip, const int32_t * drop, int drop_ge,
                                                        unsigned int * ctr, void * ws) {
    IKF_KST_GUARD(IKF_KST_RW_PREP);
    __shared__ rw_prep_lds s;
    rw_prep_body(rw_prep_args{tbl, P, x, x_ld, T, D, par, skip, drop, drop_ge, ctr, ws}, rfp_vb_hw(), s);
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
    IKF_KST_GUARD(IKF_KST_RW_MOE2);
    rw_moe2_fused_body<ET, L, false>(d);
}
// IKF_MOE_GU2=1: gate/up items of two row tiles (rw_gu_tile2x2). Same bits.
template <int ET, bool L>
__global__ void __launch_bounds__(RW_THREADS) rw_moe2p_k(const rfp_moe_desc d) {
    rw_moe2_fused_body<ET, L, true>(d);
}

// ---- K4: fixed-order slot sum --------------------------------------------------------------------------------------
__global__ void __launch_bounds__(RW_THREADS) rw_combine_k(float * __restrict__ y, int y_ld, int k, int D, int accumulate,
                                                           int skip, void * ws) {
    IKF_KST_GUARD(IKF_KST_RW_COMBINE);
    __shared__ rw_combine_lds s;
    rw_combine_body(rw_combine_args{y, y_ld, k, D, accumulate, skip, ws}, rfp_vb_hw(), s);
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
struct rw_pend_comb { bool on; float * y; int k, D, T, accumulate; hipStream_t st; int dev; int skip; void * ws; };   // dev: the producing device; ws: its workspace
// expert split: a launch with a null gate pointer or a drop list runs with skip (dropped slots add nothing)
int skip_of(const rfp_moe_desc * d) { return (d->skip_null || d->drop_ids) ? 1 : 0; }
// Per host thread (one thread per engine): the deferred combine is launched by the thread that deferred it, never by another
// engine's call. The engine's defer / take / flush calls all run on its own thread.
thread_local rw_pend_comb g_pc = {};
thread_local bool g_defer = false;
// IKF_TP=2 streamed exchange request for the next rfp_moe_wmma_v call (rfp_moe_tp_stream_next)
struct rw_tp_req { void * units = nullptr; void * push = nullptr; const unsigned int * base = nullptr; unsigned int e = 0, flags = 0; };
thread_local rw_tp_req g_tp_next;

// Per-stream MoE workspaces (rw_ws), used only after rfp_moe_per_stream_ctr(1) (more than one engine in the process). One
// block per stream, allocated on the stream's device on the first eager call; a failed allocation falls back to the module's
// workspace (the single-engine behaviour, logged). Each entry also has a pinned host copy of the counter block for the abort
// check (rfp_moe_check_abort_async / _read).
bool g_per_stream = false;
std::mutex g_ctr_mtx;
struct rw_ws_ent { void * dev; unsigned int * ctr; unsigned int * host; };
std::map<hipStream_t, rw_ws_ent> g_ctr_tab;
const rw_ws_ent * rw_ws_for_stream(hipStream_t st) {
    if (!g_per_stream) return nullptr;
    std::lock_guard<std::mutex> lk(g_ctr_mtx);
    const auto it = g_ctr_tab.find(st);
    if (it != g_ctr_tab.end()) return &it->second;
    // the block must live on the stream's device: allocate with that device current (not whatever is current here)
    int sdev = -1, cur = -1;
    if (hipStreamGetDevice(st, &sdev) != hipSuccess) { (void) hipGetLastError(); return nullptr; }
    if (hipGetDevice(&cur) != hipSuccess) cur = -1;
    const bool sw = cur >= 0 && cur != sdev;
    if (sw) (void) hipSetDevice(sdev);
    void * p = nullptr;
    void * h = nullptr;
    const hipError_t e = hipMalloc(&p, sizeof(rw_ws));
    const hipError_t eh = e == hipSuccess ? hipHostMalloc(&h, RW_CTR_N * sizeof(unsigned int), 0u) : e;
    if (sw) (void) hipSetDevice(cur);
    if (eh != hipSuccess || !p || !h) {
        (void) hipGetLastError();   // clear the error: the caller falls back to the module's workspace
        if (p) (void) hipFree(p);
        if (h) (void) hipHostFree(h);
        fprintf(stderr, "rfp_moe: MoE workspace allocation failed on device %d (%s): module workspace used\n", sdev,
                eh == hipSuccess ? "null" : hipGetErrorString(eh));
        return nullptr;
    }
    rw_ws_ent ent{ p, (unsigned int *) ((char *) p + offsetof(rw_ws, ctr)), (unsigned int *) h };
    return &(g_ctr_tab[st] = ent);
}

// logs a pending device error without clearing it (the final hipGetLastError of the caller still reports it)
void rw_peek(const char * where, int dev) {
    const hipError_t e = hipPeekAtLastError();
    if (e != hipSuccess) fprintf(stderr, "rfp_moe: %s (device %d): %s\n", where, dev, hipGetErrorString(e));
}

void rw_pend_launch(const rw_pend_comb & c) {
    // the combine runs on the producer's stream, so its device must be current (the caller may be on another device)
    int cur = -1;
    const bool sw = c.dev >= 0 && hipGetDevice(&cur) == hipSuccess && cur != c.dev;
    if (sw) (void) hipSetDevice(c.dev);
    hipLaunchKernelGGL(rw_combine_k, dim3((c.D + RW_THREADS - 1) / RW_THREADS, c.T), dim3(RW_THREADS), 0, c.st, c.y, c.D,
                       c.k, c.D, c.accumulate, c.skip, c.ws);
    if (sw) (void) hipSetDevice(cur);
}

} // namespace

// ---- device-segment token: one FIFO order per device across the engines and the DSpark drafter ----
// rfp_tok_wait enqueues a wait on the device's last recorded event; rfp_tok_record records the caller's stream end and
// publishes it as the device's last event. The table has one host mutex: every call takes it, and the drafter takes it
// (rfp_tok_lock) around its whole enqueue, using the *_nolock forms, so no engine segment is enqueued in the middle of a
// drafter call. Active only with two or more engines (rfp_tok_engines), like the engine's own token.
namespace {
std::mutex g_tok_mtx;
std::map<int, hipEvent_t> g_tok_last;
int g_tok_engines = 0;
// engine-batch lock: held by an engine from the start of a call (decode, sync, rewind, state ops) to its end, so the device
// windows of one engine's call are never enqueued inside another's. Recursive: a call may nest (run_chunk_mb, rewind replay).
std::recursive_mutex g_tok_batch_mtx;
// IKF_TOK_TRACE=1: log every token window edge (stream = the engine's identity) with the device's last event
bool tok_trace_on() {
    static const bool on = [] { const char * e = getenv("IKF_TOK_TRACE"); return e && e[0] == '1'; }();
    return on;
}
}

extern "C" void rfp_tok_engines(int delta) {
    std::lock_guard<std::mutex> lk(g_tok_mtx);
    g_tok_engines += delta;
    if (g_tok_engines < 0) g_tok_engines = 0;
    if (g_tok_engines == 0) {
        for (auto & e : g_tok_last) {
            if (e.second) (void) hipEventDestroy(e.second);
        }
        g_tok_last.clear();
    }
}

extern "C" void rfp_tok_batch_lock(void) {
    g_tok_batch_mtx.lock();
    if (tok_trace_on()) fprintf(stderr, "IKF_TOK batch lock\n");
}
extern "C" void rfp_tok_batch_unlock(void) {
    if (tok_trace_on()) fprintf(stderr, "IKF_TOK batch unlock\n");
    g_tok_batch_mtx.unlock();
}

extern "C" void rfp_tok_lock(void) { g_tok_mtx.lock(); }
extern "C" void rfp_tok_unlock(void) { g_tok_mtx.unlock(); }

extern "C" void rfp_tok_wait_nolock(int dev, hipStream_t st) {
    if (g_tok_engines < 2 || !st) return;
    const auto it = g_tok_last.find(dev);
    if (tok_trace_on()) fprintf(stderr, "IKF_TOK wait dev %d stream %p last %p\n", dev, (void *) st,
                                it != g_tok_last.end() ? (void *) it->second : nullptr);
    if (it != g_tok_last.end() && it->second) {
        const hipError_t e = hipStreamWaitEvent(st, it->second, 0);
        if (e != hipSuccess) { (void) hipGetLastError(); fprintf(stderr, "rfp_tok: wait on device %d failed (%s)\n", dev, hipGetErrorString(e)); }
    }
}

extern "C" void rfp_tok_record_nolock(int dev, hipStream_t st) {
    if (g_tok_engines < 2 || !st) return;
    // the event belongs to the stream's device: create and record with that device current
    int cur = -1;
    if (hipGetDevice(&cur) != hipSuccess) cur = -1;
    const bool sw = cur >= 0 && cur != dev;
    if (sw) (void) hipSetDevice(dev);
    hipEvent_t ev = nullptr;
    hipError_t e = hipEventCreateWithFlags(&ev, hipEventDisableTiming);
    if (e == hipSuccess) e = hipEventRecord(ev, st);
    if (sw) (void) hipSetDevice(cur);
    if (e != hipSuccess) {
        (void) hipGetLastError();
        if (ev) (void) hipEventDestroy(ev);
        fprintf(stderr, "rfp_tok: record on device %d failed (%s)\n", dev, hipGetErrorString(e));
        return;
    }
    hipEvent_t & last = g_tok_last[dev];
    if (tok_trace_on()) fprintf(stderr, "IKF_TOK record dev %d stream %p event %p (replaces %p)\n", dev, (void *) st,
                                (void *) ev, (void *) last);
    if (last) (void) hipEventDestroy(last);   // waits enqueued on it keep it alive on the device: safe
    last = ev;
}

extern "C" void rfp_tok_wait(int dev, hipStream_t st) {
    std::lock_guard<std::mutex> lk(g_tok_mtx);
    rfp_tok_wait_nolock(dev, st);
}

extern "C" void rfp_tok_record(int dev, hipStream_t st) {
    std::lock_guard<std::mutex> lk(g_tok_mtx);
    rfp_tok_record_nolock(dev, st);
}

extern "C" void rfp_moe_per_stream_ctr(int on) {
    g_per_stream = on != 0;
}

// IKF_TP=2: the next rfp_moe_wmma call streams its combined partial as ml16_12 units (rfp_moe_desc.tp_*); units null = off
extern "C" bool rfp_moe_tp_stream_next(void * units, void * push, const unsigned int * base, unsigned int e, unsigned int flags) {
    g_tp_next = rw_tp_req{ units, push, base, e, flags };
    return true;
}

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
    if (rfp_dev_slot() != g_pc.dev) return false;   // the partial sums live on the producing device
    // per device: the address of rw_dn on the current device (a cached address of another device faults)
    static const float * base_tab[RFP_DEV_SLOTS] = {};
    const int dv = rfp_dev_slot();
    if (dv < 0) return false;
    if (!base_tab[dv]) {
        void * a = nullptr;
        if (hipGetSymbolAddress(&a, HIP_SYMBOL(rw_ws_glob)) == hipSuccess) base_tab[dv] = (const float *) ((const char *) a + offsetof(rw_ws, dn));
    }
    const float * base = base_tab[dv];
    if (!base) return false;
    // the deferred down outputs are in the workspace the producing call used (its stream's, or the module's)
    g_pc.on = false;
    *dn = g_pc.ws ? (const float *) ((const char *) g_pc.ws + offsetof(rw_ws, dn)) : base;
    *k = g_pc.k;
    return true;
}

// Abort check of a stream's MoE workspace (several engines only; without a workspace there is nothing to check and the calls
// report 0). rfp_moe_check_abort_async enqueues a copy of the counter block to pinned host memory, then clears the abort word
// on the stream (after the copy). The caller synchronizes the stream, then rfp_moe_check_abort_read returns 1 when the copied
// abort word was set, with the group, its gate/up count and the tile total of the timed-out wait.
extern "C" int rfp_moe_check_abort_async(hipStream_t st) {
    std::lock_guard<std::mutex> lk(g_ctr_mtx);
    const auto it = g_ctr_tab.find(st);
    if (it == g_ctr_tab.end()) return 1;   // no workspace on this stream (no MoE ran eagerly on it): nothing to check
    const rw_ws_ent & e = it->second;
    const hipError_t ec = hipMemcpyAsync(e.host, e.ctr, RW_CTR_N * sizeof(unsigned int), hipMemcpyDeviceToHost, st);
    if (ec != hipSuccess) {
        (void) hipGetLastError();
        fprintf(stderr, "rfp_moe: abort check copy failed on stream (%s)\n", hipGetErrorString(ec));
        return 0;
    }
    const hipError_t em = hipMemsetAsync(e.ctr + RW_CTR_ABORT, 0, sizeof(unsigned int), st);
    const hipError_t et = hipMemsetAsync(e.ctr + RW_CTR_TIMEOUTS, 0, sizeof(unsigned int), st);
    if (em != hipSuccess || et != hipSuccess) {
        (void) hipGetLastError();
        fprintf(stderr, "rfp_moe: abort word clear failed on stream (%s)\n", hipGetErrorString(em != hipSuccess ? em : et));
        return 0;
    }
    return 1;
}

extern "C" int rfp_moe_check_abort_read(hipStream_t st, unsigned int * grp, unsigned int * seen, unsigned int * ntp,
                                        unsigned int * timeouts) {
    std::lock_guard<std::mutex> lk(g_ctr_mtx);
    const auto it = g_ctr_tab.find(st);
    if (it == g_ctr_tab.end() || !it->second.host) return 0;
    const unsigned int * h = it->second.host;
    if (timeouts) *timeouts = h[RW_CTR_TIMEOUTS];
    if (h[RW_CTR_ABORT] == 0u && h[RW_CTR_TIMEOUTS] == 0u) return 0;
    if (grp)  *grp  = h[RW_CTR_DIAG_GRP];
    if (seen) *seen = h[RW_CTR_DIAG_SEEN];
    if (ntp)  *ntp  = h[RW_CTR_DIAG_NTP];
    return 1;
}

extern "C" bool rfp_moe_wmma(const struct rfp_moe_desc * d, hipStream_t st) {
    return rfp_moe_wmma_v(d, st, rw_old_path() ? 2 : rw_v2_path() ? (rw_fp4lut_path() ? 3 : 1) : 0);
}

extern "C" bool rfp_moe_wmma_v(const struct rfp_moe_desc * d, hipStream_t st, int variant) {
    const bool defer_req = g_defer;
    g_defer = false;
    const rw_tp_req tp_req = g_tp_next;
    g_tp_next = rw_tp_req{};
    if (!d) { fprintf(stderr, "rfp_moe: null desc\n"); return false; }
    if (d->k < 1 || d->k > 16 || d->T < 1 || d->T > RFP_MOE_MAX_T || d->T * d->k > RW_MAXP) {
        fprintf(stderr, "rfp_moe: T %d k %d out of range\n", d->T, d->k); return false;
    }
    // F % 64: the V2 fused queue only (rw_tiles2 runs a half chunk at the end of the down K loop); other paths F % 128
    const bool f64_ok = (variant == 1 || variant == 3) && d->F % 64 == 0 && (d->F / 16) % 2 == 0;
    if (d->D <= 0 || d->F <= 0 || d->D % 128 != 0 || (d->F % 128 != 0 && !f64_ok) || d->D > RFP_MOE_MAX_D || d->F > RFP_MOE_MAX_F) {
        fprintf(stderr, "rfp_moe: D %d F %d not supported (variant %d)\n", d->D, d->F, variant); return false;
    }
    if (!d->gate_ptr || !d->down_ptr || !d->x || !d->w || !d->y || d->x_ld < d->D || (d->x_ld & 3) != 0 || d->y_ld < d->D) {
        fprintf(stderr, "rfp_moe: null pointer or bad leading dimension (x_ld %d y_ld %d D %d)\n", d->x_ld, d->y_ld, d->D);
        return false;
    }
    if (d->etype != RFP_E_NVFP4R && d->etype != RFP_E_ML8FP8 && d->etype != RFP_E_NVFP4W) {
        fprintf(stderr, "rfp_moe: etype %d not supported\n", d->etype); return false;
    }
    if (skip_of(d) && rfp_rec_active()) { fprintf(stderr, "rfp_moe: expert split while recording\n"); return false; }
    const bool w16 = d->etype == RFP_E_NVFP4W;
    if (w16 && variant != 1 && variant != 3) { fprintf(stderr, "rfp_moe: 16-byte layout needs variant 1 or 3\n"); return false; }
    if (d->act < RFP_ACT_SITU || d->act > RFP_ACT_GEGLU || (d->act == RFP_ACT_SITU && !(d->act_a > 0.f))) {
        fprintf(stderr, "rfp_moe: activation %d not supported\n", d->act); return false;
    }
    const int P = d->T * d->k;
    // eager launches of a stream take that stream's counter block when several engines run; recorded launches (runner)
    // keep the module's block (the recorded phases carry no counter pointer)
    rfp_moe_desc dd = *d;
    dd.s16 = ml8fp8m_s16_env() ? 1 : 0;   // fixed per process; every reader of this descriptor uses the same widths
    dd.gs = nvfp4r_gs_env() ? 1 : 0;
    if (tp_req.units) {   // streamed exchange: fused V2 queue only, D in whole 192-column chunks
        if ((variant != 1 && variant != 3) || d->D % 192 != 0 || d->D / 192 > 48 || !tp_req.base || rfp_rec_active()) {
            fprintf(stderr, "rfp_moe: streamed exchange needs the fused V2 path and D %% 192 == 0 (variant %d, D %d)\n", variant, d->D);
            return false;
        }
        dd.tp_units = tp_req.units; dd.tp_push = tp_req.push; dd.tp_base = tp_req.base; dd.tp_e = tp_req.e; dd.tp_flags = tp_req.flags;
    }
    if (!rfp_rec_active()) {
        if (const rw_ws_ent * we = rw_ws_for_stream(st)) { dd.ws = we->dev; dd.ctr = we->ctr; }
    }
    d = &dd;
    const dim3 blk(RW_THREADS);
    rfp_rec_seg_heavy(st);
    if (rfp_rec_active() && !rfp_rec_segmented()) {
        if (w16) { fprintf(stderr, "rfp_moe: 16-byte layout cannot be recorded\n"); return false; }
        const rw_prep_args pa = { d->gate_ptr, P, d->x, d->x_ld, d->T, d->D, rw_prep_par(), skip_of(d), d->drop_ids, d->drop_ge,
                                  nullptr, nullptr };
        const bool nv = d->etype == RFP_E_NVFP4R;
        const rw_combine_args ca = { d->y, d->y_ld, d->k, d->D, d->accumulate, skip_of(d), nullptr };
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
    hipLaunchKernelGGL(rw_prep_k, dim3(1 + 18), blk, 0, st, d->gate_ptr, P, d->x, d->x_ld, d->T, d->D, rw_prep_par(),
                       skip_of(d), d->drop_ids, d->drop_ge, d->ctr, d->ws);
    rw_peek("prep launch", rfp_dev_slot());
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
    // deferred combine: accumulate 0 (fold consumers), or accumulate 1 with skip (expert split: device 0 adds its slots onto
    // the partial that device 1 wrote into y; the caller runs rfp_moe_flush_combine once that partial is complete)
    if (d->tp_units) {
        // streamed exchange: the fused queue wrote the combined partial as units; no combine (the receiver decodes)
    } else if (defer_req && !rfp_rec_active() && d->y_ld == d->D && (d->accumulate == 0 || skip_of(d))) {
        g_pc = rw_pend_comb{ true, d->y, d->k, d->D, d->T, d->accumulate, st, rfp_dev_slot(), skip_of(d), d->ws };   // combine left to the consumer (rfp.h)
    } else {
        hipLaunchKernelGGL(rw_combine_k, dim3((d->D + RW_THREADS - 1) / RW_THREADS, d->T), blk, 0, st, d->y, d->y_ld, d->k,
                           d->D, d->accumulate, skip_of(d), d->ws);
    }
    const hipError_t last = hipGetLastError();
    if (last != hipSuccess) {
        fprintf(stderr, "rfp_moe: launch failed (T %d k %d D %d F %d etype %d dev %d): %s\n", d->T, d->k, d->D, d->F,
                d->etype, rfp_dev_slot(), hipGetErrorString(last));
    }
    return last == hipSuccess;
}

IKF_KST_SETTER(rfp_kst_set_moe)
