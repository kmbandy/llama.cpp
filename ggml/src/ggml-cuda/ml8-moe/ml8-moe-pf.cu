// ml8-moe-pf.cu -- lookahead expert prefetch into the staging region (ml8 MoE path, HIP only).
// Per-step pf program, captured once per bind and replayed on the dedicated pf stream:
//   gen latch -> for L = 0..n-2: spin_begin(L) -> logits(L) -> select(L) -> spin_end(L) -> copy(L).
// Hooks (ml8_pf_node_begin / _end) live in ml8-moe-pf-hooks.cu and share ml8_pf::state.
// Protocol and invariants: ~/scratch/decode/pf/stage/SPEC.txt.

#include "ml8-moe-pf.cuh"

#include "ggml-backend-impl.h"
#include "../common.cuh"
#include "../wp-flag-gate.cuh"
#include "../wp-wallclock.cuh"
#include "../wp-wts.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace ml8_pf {

state & g() {
    static state * s = new state();   // leaked on purpose
    return *s;
}

std::mutex & mu() {
    static std::mutex m;
    return m;
}

int layer_of(const void * key) {
    const state & s = g();
    if (!s.bound) {
        return -1;
    }
    const auto it = s.layer_of_key.find(key);
    return it == s.layer_of_key.end() ? -1 : it->second;
}

namespace {

// Restores the caller's current HIP device on scope exit. Host entry points switch to the bound device with
// hipSetDevice; this puts the caller's device back on every return path.
struct device_restore {
    int  saved = 0;
    bool ok    = false;
    device_restore() {
        ok = hipGetDevice(&saved) == hipSuccess;
        if (!ok) {
            (void) hipGetLastError();
        }
    }
    ~device_restore() {
        if (ok) {
            (void) hipSetDevice(saved);
        }
    }
    device_restore(const device_restore &) = delete;
    device_restore & operator=(const device_restore &) = delete;
};

constexpr int kMaxRows = ML8_PF_MAX_ROWS;
constexpr int kWarpMax = 32;   // logits reduction assumes at most 32 lanes per wave

enum { SPIN_OK = 0, SPIN_DISARMED = 1, SPIN_TMO = 2 };

// Boundary restore counter (device u64). Set by bind.
uint64_t * g_restored = nullptr;

__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return __uint_as_float((uint32_t) h << 16);
}

__device__ __forceinline__ void pf_stamp(const dev_ctx & ctx, uint32_t kind, uint64_t t0, uint64_t t1) {
    if (ctx.wts_ring != nullptr) {
        wp_wts_stamp((wp_wts_rec *) ctx.wts_ring, ctx.wts_ctr, ctx.wts_dev | (kind << 8), t0, t1);
    }
}

// Chunks of one candidate over the three roles of the target layer.
__device__ __forceinline__ uint32_t cand_chunks(const ml8_pf_layer_desc & t) {
    uint32_t n = 0;
    for (int r = 0; r < 3; ++r) {
        n += (uint32_t) ((t.role_bytes[r] + ML8_PF_CHUNK_BYTES - 1) / ML8_PF_CHUNK_BYTES);
    }
    return n;
}

// Waits until (sig >> 1) == gen. Gives up when armed reads 0 (SPIN_DISARMED) or after SPIN_MS (SPIN_TMO, counted and
// pushed to the ring). On SPIN_OK the matched word is returned in w. which: 0 = sig_begin, 1 = sig_end.
// spin_limit: timeout in wall_clock64 ticks (callers pass ctx.spin_ticks, or a multiple of it).
__device__ int pf_spin_sig(const dev_ctx & ctx, const uint64_t * sig, uint64_t gen, int L, int which,
                           long long spin_limit, uint64_t & w) {
    const uint64_t t0 = (uint64_t) wall_clock64();
    pf_stamp(ctx, WP_WTS_PF_SPIN_IN, t0, t0);
    int r = SPIN_OK;
    uint32_t sp = 0;
    for (;;) {
        if (armed_load(ctx) == 0) {
            r = SPIN_DISARMED;
            break;
        }
        w = __hip_atomic_load(sig, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        if ((w >> 1) == gen) {
            break;
        }
        if ((long long) wall_clock64() - (long long) t0 > spin_limit) {
            r = SPIN_TMO;
            stat_add(ctx, which == 0 ? ML8_PF_STAT_TMO_BEGIN : ML8_PF_STAT_TMO_END, 1);
            const uint64_t slot = (uint64_t) atomicAdd((unsigned long long *) ctx.tmo_count, 1ull);
            ctx.tmo_ring[slot % ML8_PF_TIMEOUT_RING] = ml8_pf_timeout { gen, L, which };
            break;
        }
        ggml_cuda_flag_gate_backoff(sp);
    }
    pf_stamp(ctx, WP_WTS_PF_SPIN_OUT, t0, (uint64_t) wall_clock64());
    return r;
}

// Drops the candidates of a layer. count_aborted: the candidates were already counted as CANDIDATES by select and will
// not be copied, so each live one is counted as ABORTED here (spin_end). spin_begin passes false: its cand entries are
// stale from the previous step and were already accounted there.
__device__ __forceinline__ void pf_cancel_cands(const ml8_pf_layer_desc & d, int N, const dev_ctx & ctx,
                                                bool count_aborted) {
    for (int c = 0; c < N; ++c) {
        if (count_aborted && d.cand[c] >= 0) {
            stat_add(ctx, ML8_PF_STAT_ABORTED, 1);
        }
        d.cand[c] = -1;
    }
}

// Publisher for candidate c (expert e) of target layer t. Takes the busy bit only while state is open for gen, points
// the three tables at the staged copy, appends e to pub, releases. Own-gen BUSY is transient (another candidate's
// publisher holds it), so it is waited on, bounded by SPIN_MS.
__device__ void pf_publish(const dev_ctx & ctx, const ml8_pf_layer_desc & t, uint64_t gen, int c, int e) {
    if (ctx.no_publish != 0) {
        return;
    }
    const uint64_t want = gen << 2;
    const uint64_t t0 = (uint64_t) wall_clock64();
    uint32_t spins = 0;
    for (;;) {
        const uint64_t w = __hip_atomic_load(t.state, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (w == (want | ML8_PF_GATE_BUSY)) {
            if ((long long) wall_clock64() - (long long) t0 > ctx.spin_ticks) {
                stat_add(ctx, ML8_PF_STAT_REJECTED, 1);
                return;
            }
            ggml_cuda_flag_gate_backoff(spins);
            continue;
        }
        const bool open = (w >> 2) < gen || w == want;
        if (!open) {
            stat_add(ctx, ML8_PF_STAT_REJECTED, 1);
            return;
        }
        if (atomicCAS((unsigned long long *) t.state, (unsigned long long) w,
                      (unsigned long long) (want | ML8_PF_GATE_BUSY)) == (unsigned long long) w) {
            break;
        }
    }
    t.tg[e] = t.stage_base[c] + t.role_off[0];
    t.tu[e] = t.stage_base[c] + t.role_off[1];
    t.td[e] = t.stage_base[c] + t.role_off[2];
    const int32_t n = *t.pub_n;
    t.pub[n] = e;   // n < N <= ML8_PF_MAX_N: at most one entry per candidate
    *t.pub_n = n + 1;
    __threadfence();
    // Release by clearing BUSY only: a gate that closed while BUSY is set must stay closed (never a plain store).
    atomicAnd((unsigned long long *) t.state, (unsigned long long) ~ML8_PF_GATE_BUSY);
    stat_add(ctx, ML8_PF_STAT_PUBLISHED, 1);
    const uint64_t now = (uint64_t) wall_clock64();
    pf_stamp(ctx, WP_WTS_PF_PUB, now, now);
}

// Gen latch: first kernel of the graph. gen_cur = armed (0 turns every later pf kernel into a no-op).
__global__ void pf_gen_kernel(dev_ctx ctx) {
    *ctx.gen_cur = armed_load(ctx);
}

// Wait for sig_begin[L]. Skip bit, timeout or disarm: no prediction from L (rows[L] = 0, cand = -1).
__global__ void pf_spin_begin_kernel(const ml8_pf_layer_desc * __restrict__ dd, int L, dev_ctx ctx) {
    const uint64_t gen = *ctx.gen_cur;
    if (gen == 0) {
        return;
    }
    const ml8_pf_layer_desc & d = dd[L];
    uint64_t w = 0;
    // Layer 0 starts at the step boundary, before the step's compute, so it gets 10x SPIN_MS; disarm still ends it early.
    const long long limit = (L == 0) ? ctx.spin_ticks * 10 : ctx.spin_ticks;
    const int r = pf_spin_sig(ctx, d.sig_begin, gen, L, 0, limit, w);
    if (r == SPIN_OK && (w & ML8_PF_SIG_SKIP) == 0) {
        return;
    }
    if (r != SPIN_DISARMED) {
        stat_add(ctx, ML8_PF_STAT_SKIP_LAYERS, 1);
    }
    ctx.rows[L] = 0;
    pf_cancel_cands(d, ctx.N, ctx, false);
}

// Router logits of layer L+1 for the rows of x_slot[L]. One block per expert.
__global__ void __launch_bounds__(kTpb) pf_logits_kernel(const ml8_pf_layer_desc * __restrict__ dd, int L,
                                                         dev_ctx ctx) {
    __shared__ float s_part[kMaxRows][kTpb / kWarpMax];
    if (*ctx.gen_cur == 0) {
        return;
    }
    const int rows = ctx.rows[L];
    if (rows <= 0) {
        return;
    }
    const ml8_pf_layer_desc & d = dd[L];
    const int e   = blockIdx.x;
    const int tid = threadIdx.x;
    const int K   = d.n_embd;
    const uint16_t * w = (const uint16_t *) d.w_next + (int64_t) e * K;
    const uint16_t * x = (const uint16_t *) d.x_slot;

    float acc[kMaxRows];
#pragma unroll
    for (int t = 0; t < kMaxRows; ++t) {
        acc[t] = 0.f;
    }
    for (int k = tid; k < K; k += kTpb) {
        const float wf = bf16_to_f32(w[k]);
#pragma unroll
        for (int t = 0; t < kMaxRows; ++t) {
            if (t < rows) {
                acc[t] += wf * bf16_to_f32(x[(int64_t) t * K + k]);
            }
        }
    }

    const int lane = tid % warpSize;
    const int wid  = tid / warpSize;
#pragma unroll
    for (int t = 0; t < kMaxRows; ++t) {
        float v = acc[t];
        for (int off = warpSize / 2; off > 0; off >>= 1) {
            v += __shfl_xor(v, off);
        }
        if (lane == 0) {
            s_part[t][wid] = v;
        }
    }
    __syncthreads();
    if (tid < rows) {
        float s = 0.f;
        for (int i = 0; i < kTpb / warpSize; ++i) {
            s += s_part[tid][i];
        }
        d.scratch[(int64_t) tid * d.n_as + e] = s;
    }
}

// Per-row softmax over the experts, score = max over rows. Eligible iff dd[L+1].fill[e] == -1 and score >= MIN_P.
// Top-N by argmax rounds, ties -> lowest id. Writes cand[0..N-1] of L (-1 padded) and resets prog for L+1.
__global__ void __launch_bounds__(kTpb) pf_select_kernel(const ml8_pf_layer_desc * __restrict__ dd, int L,
                                                         dev_ctx ctx) {
    __shared__ float s_score[kMaxAs];
    __shared__ float s_red[kTpb];
    __shared__ int   s_ri[kTpb];
    __shared__ int   s_pick[ML8_PF_MAX_N];
    __shared__ float s_mx;
    __shared__ float s_sum;
    if (*ctx.gen_cur == 0) {
        return;
    }
    const ml8_pf_layer_desc & d = dd[L];
    const ml8_pf_layer_desc & t = dd[L + 1];
    const int tid = threadIdx.x;
    const int n   = d.n_as;
    const int N   = ctx.N;
    const int rows = ctx.rows[L];

    if (rows <= 0) {
        if (tid < N) {
            d.cand[tid] = -1;
            ctx.prog[tid] = cand_prog { 0u, 0u, 0u, 0u };
        }
        return;
    }

    for (int e = tid; e < n; e += kTpb) {
        s_score[e] = 0.f;
    }
    __syncthreads();

    for (int row = 0; row < rows; ++row) {
        const float * lg = d.scratch + (int64_t) row * n;

        float mx = -INFINITY;
        for (int e = tid; e < n; e += kTpb) {
            mx = fmaxf(mx, lg[e]);
        }
        s_red[tid] = mx;
        __syncthreads();
        for (int s = kTpb / 2; s > 0; s >>= 1) {
            if (tid < s) {
                s_red[tid] = fmaxf(s_red[tid], s_red[tid + s]);
            }
            __syncthreads();
        }
        if (tid == 0) {
            s_mx = s_red[0];
        }
        __syncthreads();

        const float m = s_mx;
        float sum = 0.f;
        for (int e = tid; e < n; e += kTpb) {
            sum += expf(lg[e] - m);
        }
        s_red[tid] = sum;
        __syncthreads();
        for (int s = kTpb / 2; s > 0; s >>= 1) {
            if (tid < s) {
                s_red[tid] += s_red[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) {
            s_sum = s_red[0];
        }
        __syncthreads();

        const float inv = 1.f / s_sum;
        for (int e = tid; e < n; e += kTpb) {
            const float p = expf(lg[e] - m) * inv;
            if (p > s_score[e]) {
                s_score[e] = p;
            }
        }
        __syncthreads();
    }

    for (int e = tid; e < n; e += kTpb) {
        const bool free_slot = __hip_atomic_load((int64_t *) (t.fill + e), __ATOMIC_RELAXED,
                                                 __HIP_MEMORY_SCOPE_AGENT) == -1;
        if (!free_slot || s_score[e] < ctx.min_p) {
            s_score[e] = -1.f;
        }
    }
    __syncthreads();

    for (int k = 0; k < N; ++k) {
        float bv = -2.f;
        int   bi = 0x7fffffff;
        for (int e = tid; e < n; e += kTpb) {
            const float v = s_score[e];
            if (v > bv || (v == bv && e < bi)) {
                bv = v;
                bi = e;
            }
        }
        s_red[tid] = bv;
        s_ri[tid]  = bi;
        __syncthreads();
        for (int s = kTpb / 2; s > 0; s >>= 1) {
            if (tid < s) {
                const float ov = s_red[tid + s];
                const int   oi = s_ri[tid + s];
                if (ov > s_red[tid] || (ov == s_red[tid] && oi < s_ri[tid])) {
                    s_red[tid] = ov;
                    s_ri[tid]  = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            const int pick = s_red[0] >= 0.f ? s_ri[0] : -1;
            s_pick[k] = pick;
            if (pick >= 0) {
                s_score[pick] = -1.f;
            }
        }
        __syncthreads();
    }

    if (tid < N) {
        const int pick = s_pick[tid];
        d.cand[tid] = pick;
        // pad of prog[0] doubles as the layer-level "window miss counted" flag (see pf_copy_kernel).
        ctx.prog[tid] = cand_prog { pick >= 0 ? cand_chunks(t) : 0u, 0u, 0u, 0u };
        if (pick >= 0) {
            stat_add(ctx, ML8_PF_STAT_CANDIDATES, 1);
        }
    }
}

// Wait for sig_end[L] (node_end(L) done: link free of L's expert reads). Timeout or disarm: no copy.
// rows[L] == 0 (layer skipped or cancelled): select already left cand[] at -1, so there is nothing to wait for.
__global__ void pf_spin_end_kernel(const ml8_pf_layer_desc * __restrict__ dd, int L, dev_ctx ctx) {
    const uint64_t gen = *ctx.gen_cur;
    if (gen == 0 || ctx.rows[L] <= 0) {
        return;
    }
    const ml8_pf_layer_desc & d = dd[L];
    uint64_t w = 0;
    if (pf_spin_sig(ctx, d.sig_end, gen, L, 1, ctx.spin_ticks, w) == SPIN_OK) {
        return;
    }
    pf_cancel_cands(d, ctx.N, ctx, true);
}

// Runs right after each copy(L). A candidate still listed in cand[] whose chunks did not all complete was not
// published: count it ABORTED. Candidates that completed were published or rejected by their publisher.
__global__ void pf_account_kernel(const ml8_pf_layer_desc * __restrict__ dd, int L, dev_ctx ctx) {
    if (*ctx.gen_cur == 0) {
        return;
    }
    const int c = threadIdx.x;
    if (c >= ctx.N) {
        return;
    }
    const ml8_pf_layer_desc & d = dd[L];
    if (d.cand[c] >= 0 && ctx.prog[c].chunks_done < ctx.prog[c].chunks_total) {
        stat_add(ctx, ML8_PF_STAT_ABORTED, 1);
    }
}

// Copy of all candidates of L into the staging slots of L+1. Work items are (candidate, role, chunk) in candidate
// order, grid-stride over the blocks. Before each chunk the gate of L+1 is checked (block-uniform); a closed gate for
// gen aborts the block's remaining work. The thread that completes the last chunk of a non-aborted candidate
// publishes it.
__global__ void __launch_bounds__(kTpb) pf_copy_kernel(const ml8_pf_layer_desc * __restrict__ dd, int L,
                                                       dev_ctx ctx) {
    __shared__ int s_stop;
    const uint64_t gen = *ctx.gen_cur;
    if (gen == 0 || armed_load(ctx) == 0) {   // A4: disarmed copy never starts (an in-flight one may finish)
        return;
    }
    const ml8_pf_layer_desc & d = dd[L];
    const ml8_pf_layer_desc & t = dd[L + 1];
    const int64_t n = t.n_as;

    uint32_t total = 0;
    for (int c = 0; c < ctx.N; ++c) {
        total += ctx.prog[c].chunks_total;
    }

    for (uint32_t gi = blockIdx.x; gi < total; gi += gridDim.x) {
        int c = 0;
        uint32_t idx = gi;
        while (idx >= ctx.prog[c].chunks_total) {
            idx -= ctx.prog[c].chunks_total;
            ++c;
        }
        const int e = d.cand[c];
        if (e < 0) {
            continue;   // block-uniform: cand is read-only here
        }
        int r = 0;
        for (; r < 2; ++r) {
            const uint32_t nch = (uint32_t) ((t.role_bytes[r] + ML8_PF_CHUNK_BYTES - 1) / ML8_PF_CHUNK_BYTES);
            if (idx < nch) {
                break;
            }
            idx -= nch;
        }
        const int64_t k_off = (int64_t) idx * ML8_PF_CHUNK_BYTES;
        const int64_t rem   = t.role_bytes[r] - k_off;
        const int64_t nbytes = rem < ML8_PF_CHUNK_BYTES ? rem : (int64_t) ML8_PF_CHUNK_BYTES;

        if (threadIdx.x == 0) {
            const uint64_t w = __hip_atomic_load(t.state, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            // A2: closed for gen = same gen and CLOSED set (BUSY may also be set).
            s_stop = ((w >> 2) == gen && (w & ML8_PF_GATE_CLOSED) != 0) ? 1 : 0;
        }
        __syncthreads();
        if (s_stop) {
            if (threadIdx.x == 0) {
                // ABORTED is counted by pf_account_kernel (from cand/chunks_done), not here.
                atomicExch(&ctx.prog[c].aborted, 1u);
                if (atomicExch(&ctx.prog[0].pad, 1u) == 0u) {
                    stat_add(ctx, ML8_PF_STAT_WINDOW_MISS, 1);
                }
            }
            return;   // block-uniform
        }

        const uint4 * src = (const uint4 *) (t.arena + t.home[(int64_t) r * n + e] + k_off);
        uint4 *       dst = (uint4 *) (t.arena + t.stage_base[c] + t.role_off[r] + k_off);
        const int64_t nvec = nbytes / 16;
        for (int64_t i = threadIdx.x; i < nvec; i += kTpb) {
            dst[i] = src[i];
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            const uint32_t done = atomicAdd(&ctx.prog[c].chunks_done, 1u) + 1u;
            if (done == ctx.prog[c].chunks_total &&
                __hip_atomic_load(&ctx.prog[c].aborted, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == 0u) {
                __threadfence();
                pf_publish(ctx, t, gen, c, e);
            }
        }
        __syncthreads();
    }
}

// Boundary: block M handles descriptor M. pub lists are not trusted: every expert entry of tg/tu/td[M] that points into
// one of M's staging slots [stage_base[c], stage_base[c] + slot_bytes) is restored to home and counted. Then pub_n = 0
// and the node_begin grid counter rows[n + M] is zeroed.
__global__ void __launch_bounds__(kTpb) pf_restore_kernel(const ml8_pf_layer_desc * __restrict__ dd, int n,
                                                          uint64_t * restored, dev_ctx ctx) {
    __shared__ unsigned int s_cnt;
    const int M = blockIdx.x;
    if (M >= n) {
        return;
    }
    const ml8_pf_layer_desc & t = dd[M];
    const int64_t na = t.n_as;
    const int N = ctx.N;

    // Bytes spanned by one staging slot (all three roles). Every thread derives the same value.
    int64_t slot_bytes = 0;
    for (int r = 0; r < 3; ++r) {
        const int64_t end = t.role_off[r] + t.role_bytes[r];
        if (end > slot_bytes) {
            slot_bytes = end;
        }
    }

    if (threadIdx.x == 0) {
        s_cnt = 0;
    }
    __syncthreads();

    int64_t * tabs[3] = { t.tg, t.tu, t.td };
    unsigned int local = 0;
    for (int r = 0; r < 3; ++r) {
        for (int e = threadIdx.x; e < na; e += kTpb) {
            const int64_t v = tabs[r][e];
            bool in_stage = false;
            for (int c = 0; c < N; ++c) {
                const int64_t sb = t.stage_base[c];
                if (sb >= 0 && v >= sb && v < sb + slot_bytes) {
                    in_stage = true;
                    break;
                }
            }
            if (in_stage) {
                tabs[r][e] = t.home[(int64_t) r * na + e];
                ++local;
            }
        }
    }
    if (local != 0) {
        atomicAdd(&s_cnt, local);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const unsigned int cnt = s_cnt;
        *t.pub_n = 0;
        ctx.rows[n + M] = 0;
        if (cnt > 0) {
            atomicAdd((unsigned long long *) restored, (unsigned long long) cnt);
            stat_add(ctx, ML8_PF_STAT_SAFETY, (uint64_t) cnt);
        }
    }
}

// ---- host side -------------------------------------------------------------------------------------------------

void * pf_alloc(state & s, size_t bytes) {
    void * p = nullptr;
    if (hipMalloc(&p, bytes) != hipSuccess) {
        (void) hipGetLastError();
        return nullptr;
    }
    (void) hipMemset(p, 0, bytes);
    s.owned.push_back(p);
    return p;
}

// Caller-provided word: zeroed. NULL: allocated (zeroed).
void * pf_word(state & s, void * given, size_t bytes) {
    if (given == nullptr) {
        return pf_alloc(s, bytes);
    }
    (void) hipMemset(given, 0, bytes);
    return given;
}

// Caller-provided buffer: kept as is. NULL: allocated.
void * pf_or_alloc(state & s, void * given, size_t bytes) {
    return given != nullptr ? given : pf_alloc(s, bytes);
}

void pf_release(state & s) {
    device_restore restore_dev;
    if (s.stream != nullptr) {
        (void) hipSetDevice(s.device);
        (void) hipStreamSynchronize(s.stream);
    }
    if (s.exec != nullptr) {
        (void) hipGraphExecDestroy(s.exec);
        s.exec = nullptr;
    }
    if (s.restore_exec != nullptr) {
        (void) hipGraphExecDestroy(s.restore_exec);
        s.restore_exec = nullptr;
    }
    for (void * p : s.owned) {
        (void) hipFree(p);
    }
    s.owned.clear();
    s.layer_of_key.clear();
    s.hd.clear();
    s.dd = nullptr;
    g_restored = nullptr;
    s.bound = false;
}

// Builds the per-step graph on the pf stream. Called outside any compute capture.
bool pf_build(state & s) {
    device_restore restore_dev;
    if (s.exec != nullptr) {
        (void) hipGraphExecDestroy(s.exec);
        s.exec = nullptr;
    }
    const hipStream_t st = s.stream;
    if (hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal) != hipSuccess) {
        return false;
    }
    const dev_ctx ctx = s.ctx;
    pf_gen_kernel<<<1, 1, 0, st>>>(ctx);
    for (int L = 0; L + 1 < s.n; ++L) {
        pf_spin_begin_kernel<<<1, 1, 0, st>>>(s.dd, L, ctx);
        pf_logits_kernel<<<s.n_as, kTpb, 0, st>>>(s.dd, L, ctx);
        pf_select_kernel<<<1, kTpb, 0, st>>>(s.dd, L, ctx);
        pf_spin_end_kernel<<<1, 1, 0, st>>>(s.dd, L, ctx);
        pf_copy_kernel<<<s.params.COPY_WG, kTpb, 0, st>>>(s.dd, L, ctx);
        pf_account_kernel<<<1, ML8_PF_MAX_N, 0, st>>>(s.dd, L, ctx);
    }
    hipGraph_t graph = nullptr;
    if (hipStreamEndCapture(st, &graph) != hipSuccess) {
        return false;
    }
    const hipError_t err = hipGraphInstantiate(&s.exec, graph, nullptr, nullptr, 0);
    (void) hipGraphDestroy(graph);
    if (err != hipSuccess) {
        s.exec = nullptr;
        return false;
    }
    s.built_gen = s.bind_gen;
    return true;
}

// Boundary restore (memset of the counter + pf_restore_kernel) captured as a graph. A direct <<<>>> launch from the
// decode thread at every step boundary corrupts the HIP runtime heap; graph launches do not (bisected 2026-11-21).
bool pf_build_restore(state & s) {
    device_restore restore_dev;
    if (s.restore_exec != nullptr) {
        (void) hipGraphExecDestroy(s.restore_exec);
        s.restore_exec = nullptr;
    }
    if (hipStreamBeginCapture(s.stream, hipStreamCaptureModeThreadLocal) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    (void) hipMemsetAsync(g_restored, 0, sizeof(uint64_t), s.stream);
    pf_restore_kernel<<<s.n, kTpb, 0, s.stream>>>(s.dd, s.n, g_restored, s.ctx);
    hipGraph_t graph = nullptr;
    if (hipStreamEndCapture(s.stream, &graph) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    const hipError_t err = hipGraphInstantiate(&s.restore_exec, graph, nullptr, nullptr, 0);
    (void) hipGraphDestroy(graph);
    if (err != hipSuccess) {
        (void) hipGetLastError();
        s.restore_exec = nullptr;
        return false;
    }
    return true;
}

int bind_fail(int code, int L, const char * why) {
    std::fprintf(stderr, "ml8-pf: bind failed (code %d): %s [desc %d]\n", code, why, L);
    return code;
}

}  // namespace

}  // namespace ml8_pf

// ---- public API -----------------------------------------------------------------------------------------------

int ggml_backend_cuda_ml8_pf_bind(const struct ml8_pf_layer_desc * descs, int n, volatile uint64_t * armed_host,
                                  uint64_t * stats_dev, const struct ml8_pf_params * params) {
    using namespace ml8_pf;
    device_restore restore_dev;
    if (descs == nullptr || n < 2 || armed_host == nullptr || stats_dev == nullptr || params == nullptr) {
        return bind_fail(1, -1, "bad arguments, need >= 2 layers");
    }
    if (params->N < 1 || params->N > ML8_PF_MAX_N || params->COPY_WG < 1 || params->SPIN_MS < 1 ||
        params->MIN_P < 0.f) {
        return bind_fail(2, -1, "params out of range (N, COPY_WG, SPIN_MS, MIN_P)");
    }
    std::lock_guard<std::mutex> lock(mu());
    state & s = g();

    // Validate everything before touching the module state.
    std::vector<ml8_pf_layer_desc> h(descs, descs + n);
    const int N      = params->N;
    const int n_as   = h[0].n_as;
    const int n_embd = h[0].n_embd;
    if (n_as < 1 || n_as > kMaxAs || n_embd < 8 || (n_embd % 8) != 0) {
        return bind_fail(5, 0, "layer 0 n_as/n_embd out of range");
    }
    std::unordered_map<const void *, int> seen;
    for (int L = 0; L < n; ++L) {
        const ml8_pf_layer_desc & x = h[L];
        if (x.key == nullptr) {
            return bind_fail(6, L, "null key");
        }
        if (!seen.emplace(x.key, L).second) {
            return bind_fail(7, L, "duplicate key");
        }
        if (x.n_as != n_as || x.n_embd != n_embd) {
            return bind_fail(8, L, "n_as/n_embd differs from layer 0");
        }
        if (x.fill == nullptr || x.home == nullptr || x.tg == nullptr || x.tu == nullptr || x.td == nullptr ||
            x.arena == nullptr) {
            return bind_fail(10, L, "null fill/home/tg/tu/td or arena");
        }
        if (L >= 1) {
            for (int r = 0; r < 3; ++r) {
                if (x.role_bytes[r] <= 0 || (x.role_bytes[r] % 16) != 0 || (x.role_off[r] % 16) != 0) {
                    return bind_fail(9, L, "role_bytes/role_off not positive 16-byte multiples");
                }
            }
            for (int c = 0; c < N; ++c) {
                if (x.stage_base[c] < 0 || (x.stage_base[c] % 16) != 0) {
                    return bind_fail(9, L, "stage_base[0..N-1] must be >= 0 and 16-byte aligned");
                }
            }
        }
        if (L < n - 1 && x.w_next == nullptr) {
            return bind_fail(10, L, "null w_next");
        }
    }

    // Device: physical ordinal of the arena when it is a device pointer, else the current device.
    int dev = 0;
    (void) hipGetDevice(&dev);
    hipPointerAttribute_t attr = {};
    if (hipPointerGetAttributes(&attr, h[0].arena) == hipSuccess && attr.device >= 0) {
        dev = attr.device;
    } else {
        (void) hipGetLastError();
    }

    if (s.bound) {
        pf_release(s);
    }
    if (s.stream != nullptr && s.device != dev) {
        (void) hipSetDevice(s.device);
        (void) hipStreamDestroy(s.stream);
        s.stream = nullptr;
    }
    if (hipSetDevice(dev) != hipSuccess) {
        (void) hipGetLastError();
        return bind_fail(3, -1, "hipSetDevice failed");
    }
    if (s.stream == nullptr) {
        int least = 0;
        int greatest = 0;
        (void) hipDeviceGetStreamPriorityRange(&least, &greatest);
        if (hipStreamCreateWithPriority(&s.stream, hipStreamNonBlocking, greatest) != hipSuccess) {
            (void) hipGetLastError();
            s.stream = nullptr;
            return bind_fail(4, -1, "pf stream create failed");
        }
    }
    s.device  = dev;
    s.params  = *params;
    s.n       = n;
    s.n_as    = n_as;
    s.n_embd  = n_embd;

    // Device-side view. rows[0, n): rows captured per layer (node_begin writes, a skip zeroes).
    // rows[n + M]: node_begin's grid completion counter for layer M (zeroed; the last block resets it).
    s.ctx = dev_ctx {};
    uint64_t * armed_dev = nullptr;
    if (hipHostGetDevicePointer((void **) &armed_dev, (void *) armed_host, 0) != hipSuccess) {
        (void) hipGetLastError();
        pf_release(s);
        return bind_fail(12, -1, "armed word is not host-mapped");
    }
    s.ctx.armed     = armed_dev;
    s.ctx.stats     = stats_dev;
    s.ctx.rows      = (int32_t *) pf_alloc(s, (size_t) 2 * n * sizeof(int32_t));
    s.ctx.prog      = (cand_prog *) pf_alloc(s, (size_t) ML8_PF_MAX_N * sizeof(cand_prog));
    s.ctx.gen_cur   = (uint64_t *) pf_alloc(s, sizeof(uint64_t));
    s.ctx.tmo_ring  = (ml8_pf_timeout *) pf_alloc(s, (size_t) ML8_PF_TIMEOUT_RING * sizeof(ml8_pf_timeout));
    s.ctx.tmo_count = (uint64_t *) pf_alloc(s, sizeof(uint64_t));
    g_restored      = (uint64_t *) pf_alloc(s, sizeof(uint64_t));
    if (s.ctx.rows == nullptr || s.ctx.prog == nullptr || s.ctx.gen_cur == nullptr || s.ctx.tmo_ring == nullptr ||
        s.ctx.tmo_count == nullptr || g_restored == nullptr) {
        pf_release(s);
        return bind_fail(13, -1, "device allocation failed (rows/prog/gen/timeouts)");
    }
    s.ctx.spin_ticks = (long long) wp_wall_clock_khz(dev) * (long long) params->SPIN_MS;
    s.ctx.min_p      = params->MIN_P;
    s.ctx.N          = N;
    s.ctx.copy_wg    = params->COPY_WG;
    s.ctx.no_publish = params->NO_PUBLISH != 0 ? 1 : 0;
    s.ctx.n          = n;
    wp_wts_rec * wring = nullptr;
    uint32_t *   wctr  = nullptr;
    wp_wts_dev(dev, &wring, &wctr);
    s.ctx.wts_dev  = (uint32_t) dev;
    s.ctx.wts_ring = wring;
    s.ctx.wts_ctr  = wctr;

    // Per-layer words. Owned/given state, pub_n and sig words are zeroed; NULL buffers are allocated.
    for (int L = 0; L < n; ++L) {
        ml8_pf_layer_desc & x = h[L];
        x.state    = (uint64_t *) pf_word(s, x.state, sizeof(uint64_t));
        x.sig_begin = (uint64_t *) pf_word(s, x.sig_begin, sizeof(uint64_t));
        x.sig_end   = (uint64_t *) pf_word(s, x.sig_end, sizeof(uint64_t));
        x.pub       = (int32_t *) pf_word(s, x.pub, ML8_PF_MAX_N * sizeof(int32_t));
        x.pub_n     = (int32_t *) pf_word(s, x.pub_n, sizeof(int32_t));
        x.x_slot    = pf_or_alloc(s, x.x_slot, (size_t) kMaxRows * n_embd * sizeof(uint16_t));
        x.scratch   = (float *) pf_or_alloc(s, x.scratch, (size_t) kMaxRows * n_as * sizeof(float));
        x.cand      = (int32_t *) pf_or_alloc(s, x.cand, (size_t) ML8_PF_MAX_N * sizeof(int32_t));
        if (x.state == nullptr || x.sig_begin == nullptr || x.sig_end == nullptr || x.pub == nullptr ||
            x.pub_n == nullptr || x.x_slot == nullptr || x.scratch == nullptr || x.cand == nullptr) {
            pf_release(s);
            return bind_fail(11, L, "device allocation failed (per-layer words)");
        }
    }

    s.dd = (ml8_pf_layer_desc *) pf_alloc(s, (size_t) n * sizeof(ml8_pf_layer_desc));
    if (s.dd == nullptr || hipMemcpy(s.dd, h.data(), (size_t) n * sizeof(ml8_pf_layer_desc),
                                     hipMemcpyHostToDevice) != hipSuccess) {
        (void) hipGetLastError();
        pf_release(s);
        return bind_fail(14, -1, "descriptor upload failed");
    }
    s.hd = std::move(h);
    s.layer_of_key = std::move(seen);
    s.built_gen = 0;
    s.bind_gen++;
    s.bound = true;
    if (!pf_build_restore(s)) {
        pf_release(s);
        return bind_fail(15, -1, "boundary restore graph build failed");
    }

    const char * hwq = std::getenv("GPU_MAX_HW_QUEUES");
    std::fprintf(stderr,
                 "ml8-pf: stage bound %d layers, device %d, N=%d COPY_WG=%d SPIN_MS=%d MIN_P=%g NO_PUBLISH=%d "
                 "GPU_MAX_HW_QUEUES=%s\n",
                 n, dev, N, params->COPY_WG, params->SPIN_MS, (double) params->MIN_P, s.ctx.no_publish,
                 hwq != nullptr ? hwq : "(unset)");
    return 0;
}

void ggml_backend_cuda_ml8_pf_launch(ggml_backend_t backend, void * after_event) {
    using namespace ml8_pf;
    device_restore restore_dev;
    std::lock_guard<std::mutex> lock(mu());
    state & s = g();
    if (!s.bound) {
        return;
    }
    if (backend != nullptr && ggml_backend_is_cuda(backend)) {
        const auto * cctx = (const ggml_backend_cuda_context *) backend->context;
        if (ggml_backend_cuda_get_physical_device(cctx->device) != s.device) {
            std::fprintf(stderr, "ml8-pf: launch backend device %d != bound physical device %d; using bound\n",
                         cctx->device, s.device);
        }
    }
    (void) hipSetDevice(s.device);
    if (after_event != nullptr) {
        // after_event is a ggml_backend_event_t; its context is the hipEvent_t from ggml-cuda event_new.
        const hipEvent_t ev = (hipEvent_t) ((ggml_backend_event_t) after_event)->context;
        if (hipStreamWaitEvent(s.stream, ev, 0) != hipSuccess) {
            (void) hipGetLastError();
            static bool logged = false;
            if (!logged) {
                logged = true;
                std::fprintf(stderr, "ml8-pf: hipStreamWaitEvent failed; prefetch skipped for this step\n");
            }
            return;   // never run the pf program unordered
        }
    }
    if (s.exec == nullptr || s.built_gen != s.bind_gen) {
        if (!pf_build(s)) {
            std::fprintf(stderr, "ml8-pf: graph build failed; prefetch disabled for this bind\n");
            pf_release(s);
            return;
        }
    }
    (void) hipGraphLaunch(s.exec, s.stream);
}

void ggml_backend_cuda_ml8_pf_drain(ggml_backend_t backend) {
    (void) backend;
    ml8_pf::device_restore restore_dev;
    std::lock_guard<std::mutex> lock(ml8_pf::mu());
    const ml8_pf::state & s = ml8_pf::g();
    if (!s.bound) {
        return;
    }
    (void) hipSetDevice(s.device);
    (void) hipStreamSynchronize(s.stream);
}

int ggml_backend_cuda_ml8_pf_boundary(ggml_backend_t backend) {
    (void) backend;
    using namespace ml8_pf;
    device_restore restore_dev;
    std::lock_guard<std::mutex> lock(mu());
    state & s = g();
    if (!s.bound) {
        return 0;
    }
    (void) hipSetDevice(s.device);
    (void) hipStreamSynchronize(s.stream);
    if (s.restore_exec != nullptr) {
        (void) hipGraphLaunch(s.restore_exec, s.stream);   // memset + pf_restore_kernel, captured at bind
    }
    (void) hipStreamSynchronize(s.stream);
    uint64_t cnt = 0;
    (void) hipMemcpy(&cnt, g_restored, sizeof(cnt), hipMemcpyDeviceToHost);
    return (int) cnt;
}

void ggml_backend_cuda_ml8_pf_unbind(ggml_backend_t backend) {
    (void) backend;
    using namespace ml8_pf;
    device_restore restore_dev;
    std::lock_guard<std::mutex> lock(mu());
    state & s = g();
    if (!s.bound) {
        return;
    }
    (void) hipSetDevice(s.device);
    (void) hipStreamSynchronize(s.stream);
    pf_release(s);   // destroys exec, frees every bind allocation, clears layer_of_key, bound = false
    // Destroy the pf stream too, so no HIP stream from this module outlives unbind. bind recreates it when
    // s.stream == nullptr; with s.device = -1 the bind check "stream exists and s.device != dev" stays false.
    if (s.stream != nullptr) {
        (void) hipStreamDestroy(s.stream);
        s.stream = nullptr;
    }
    s.device = -1;
}

int ggml_backend_cuda_ml8_pf_timeouts(ggml_backend_t backend, struct ml8_pf_timeout out[ML8_PF_TIMEOUT_RING]) {
    (void) backend;
    ml8_pf::device_restore restore_dev;
    std::lock_guard<std::mutex> lock(ml8_pf::mu());
    const ml8_pf::state & s = ml8_pf::g();
    if (!s.bound) {
        return 0;
    }
    (void) hipSetDevice(s.device);
    uint64_t total = 0;
    if (hipMemcpy(&total, s.ctx.tmo_count, sizeof(uint64_t), hipMemcpyDeviceToHost) != hipSuccess) {
        (void) hipGetLastError();
        return 0;
    }
    const int cnt = total < ML8_PF_TIMEOUT_RING ? (int) total : ML8_PF_TIMEOUT_RING;
    if (cnt == 0) {
        return 0;
    }
    ml8_pf_timeout ring[ML8_PF_TIMEOUT_RING];
    (void) hipMemcpy(ring, s.ctx.tmo_ring, sizeof(ring), hipMemcpyDeviceToHost);
    for (int i = 0; i < cnt; ++i) {
        out[i] = ring[(total - (uint64_t) cnt + (uint64_t) i) % ML8_PF_TIMEOUT_RING];
    }
    return cnt;
}

void ggml_backend_cuda_ml8_pf_stats(ggml_backend_t backend, uint64_t out[ML8_PF_STATS_N]) {
    (void) backend;
    ml8_pf::device_restore restore_dev;
    std::lock_guard<std::mutex> lock(ml8_pf::mu());
    const ml8_pf::state & s = ml8_pf::g();
    if (!s.bound) {
        std::memset(out, 0, ML8_PF_STATS_N * sizeof(uint64_t));
        return;
    }
    (void) hipSetDevice(s.device);
    (void) hipMemcpy(out, s.ctx.stats, ML8_PF_STATS_N * sizeof(uint64_t), hipMemcpyDeviceToHost);
}
