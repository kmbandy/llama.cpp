// ml8-moe-pf-hooks.cu -- lookahead expert prefetch, compute-stream hooks (HIP only).
// Implements ml8_pf_node_begin / ml8_pf_node_end (ggml/include/ggml-cuda-ml8-pf.h, internal section).
//   node_begin(M): gate state[M] for the armed generation (closes publishers), copy x_M into x_slot[M] as bf16
//                  when eligible, then write sig_begin[M] after every block of the copy has finished.
//   node_end(M):   count used / unused / admitted / host reads over pub[M] (routing from off), restore every
//                  pub[M] entry to home, clear pub_n[M], then write sig_end[M] (only while armed).
// Restore and stats run regardless of armed; only the gate, copy and signals depend on it.
// Built by the ggml-hip GLOB of ggml-cuda/ml8-moe/*.cu under GGML_HIP_ML8_MOE.

#include "ml8-moe-pf.cuh"

#include "../wp-flag-gate.cuh"
#include "../wp-wallclock.cuh"

#include <cstdint>

namespace {

using ml8_pf::kTpb;
using ml8_pf::dev_ctx;
using ml8_pf::armed_load;
using ml8_pf::stat_add;

// Round to nearest even (same as the parked old-ml8-moe-pf.cu helper).
__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return (uint16_t) ((u >> 16) | 0x40u);
    }
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// Grid of min(1024, ceil(T*n_embd / kTpb)) blocks when do_copy, else 1 block. The gate runs in block 0 thread 0
// (before that block's counter increment, so the last block's sig_begin write is ordered after it).
__global__ void ml8_pf_node_begin_kernel(const ml8_pf_layer_desc * __restrict__ dd, int M,
                                         const float * __restrict__ x, int T, int do_copy, dev_ctx ctx) {
    // One armed read per block, shared by all of its threads. Every block reaches the completion counter below, so the
    // counter cannot desync even when a block has nothing to copy.
    __shared__ uint64_t s_armed;
    if (threadIdx.x == 0) {
        s_armed = armed_load(ctx);
    }
    __syncthreads();
    const uint64_t g = s_armed;
    const bool copy = g != 0 && do_copy;
    const ml8_pf_layer_desc d = dd[M];

    // Gate. Runs even when disarmed: a pf copy latched under gen_cur may still be in flight (disarm mid-step), and it
    // must not publish into M once M's node has begun. Generation to close = armed, else the pf program's latch.
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const uint64_t gg = g != 0 ? g : __hip_atomic_load(ctx.gen_cur, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        if (gg != 0) {
            uint32_t spins = 0;
            const long long t0 = wall_clock64();
            for (;;) {
                const uint64_t w = __hip_atomic_load(d.state, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                if ((w >> 2) > gg || ((w >> 2) == gg && (w & ML8_PF_GATE_CLOSED))) {
                    break;   // newer generation owns the word, or already closed for gg
                }
                if ((w >> 2) == gg && (w & ML8_PF_GATE_BUSY)) {
                    if (wall_clock64() - t0 > ctx.spin_ticks) {
                        // Bounded: force CLOSED, keep BUSY (the publisher's release only clears BUSY, so the word
                        // stays closed). Its entries are complete copies and are listed in pub before release.
                        atomicOr((unsigned long long *) d.state, (unsigned long long) ML8_PF_GATE_CLOSED);
                        stat_add(ctx, ML8_PF_STAT_GATE_SPINS, 1ull << 32);   // high half counts forced closes
                        break;
                    }
                    ggml_cuda_flag_gate_backoff(spins);   // publisher of this generation is mid-update
                    continue;
                }
                const unsigned long long want = (unsigned long long) ((gg << 2) | ML8_PF_GATE_CLOSED);
                if (atomicCAS((unsigned long long *) d.state, (unsigned long long) w, want) ==
                    (unsigned long long) w) {
                    break;
                }
            }
            if (spins != 0) {
                stat_add(ctx, ML8_PF_STAT_GATE_SPINS, spins);
            }
        }
    }
    if (copy) {   // disarmed (g == 0) or ineligible: no copy
        const int64_t total = (int64_t) T * d.n_embd;
        uint16_t * dst = (uint16_t *) d.x_slot;
        for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total;
             i += (int64_t) gridDim.x * blockDim.x) {
            dst[i] = f32_to_bf16_rne(x[i]);
        }
    }

    // All threads of this block finished their copy stores; thread 0 publishes the block's completion. Every block
    // increments the counter. The last block uses its own armed value for the signal (prediction quality only).
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const int t = atomicAdd(ctx.rows + ctx.n + M, 1);
        if (t == (int) gridDim.x - 1) {
            // Last block: every block's copy and (block 0) gate is complete.
            ctx.rows[ctx.n + M] = 0;
            ctx.rows[M] = copy ? T : 0;
            if (g != 0) {
                __threadfence();
                const uint64_t sig = (g << 1) | (copy ? 0ull : ML8_PF_SIG_SKIP);
                __hip_atomic_store(d.sig_begin, sig, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
    }
}

// One block. Scans all experts before any restore (so staged experts count as VRAM reads), then restores the
// pub[M] entries to home. Runs regardless of armed; sig_end is written only while armed.
__global__ void ml8_pf_node_end_kernel(const ml8_pf_layer_desc * __restrict__ dd, int M,
                                       const int32_t * __restrict__ off, dev_ctx ctx) {
    // routed, host_reads, used, unused, admitted (block-local; n_as <= 1024 so 32-bit is enough)
    __shared__ unsigned int sh[5];
    __shared__ uint64_t     s_armed;
    __shared__ int          s_npub;

    const ml8_pf_layer_desc d = dd[M];
    const int n_as = d.n_as;
    const int tid = threadIdx.x;

    if (tid == 0) {
        s_armed = armed_load(ctx);
        // A publisher of M may still hold BUSY (it is rewriting pub/tables). Wait for it to release, bounded by
        // spin_ticks. On timeout proceed: the boundary scan restores anything this census missed.
        uint32_t spins = 0;
        const long long t0 = wall_clock64();
        for (;;) {
            const uint64_t w = __hip_atomic_load(d.state, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            if ((w & ML8_PF_GATE_BUSY) == 0) {
                break;
            }
            if (wall_clock64() - t0 > ctx.spin_ticks) {
                break;
            }
            ggml_cuda_flag_gate_backoff(spins);
        }
        int np = d.pub_n[0];
        if (np < 0) {
            np = 0;
        }
        if (np > ML8_PF_MAX_N) {
            np = ML8_PF_MAX_N;
        }
        s_npub = np;
    }
    if (tid < 5) {
        sh[tid] = 0;
    }
    __syncthreads();
    const int npub = s_npub;

    // Phase 1: host-read census over every expert, before any restore writes tg.
    unsigned int routed = 0;
    unsigned int host   = 0;
    for (int e = tid; e < n_as; e += blockDim.x) {
        if (off[e + 1] > off[e]) {
            ++routed;
            if ((uint64_t) d.tg[e] >= d.arena_bytes) {
                ++host;
            }
        }
    }
    if (routed) {
        atomicAdd(&sh[0], routed);
    }
    if (host) {
        atomicAdd(&sh[1], host);
    }
    __syncthreads();

    // Phase 2: classify published experts and restore them to home.
    unsigned int used = 0, unused = 0, admitted = 0;
    for (int i = tid; i < npub; i += blockDim.x) {
        const int e = d.pub[i];
        if (e < 0 || e >= n_as) {
            continue;
        }
        if (off[e + 1] > off[e]) {
            ++used;
            if (d.fill[e] >= 0) {
                ++admitted;
            }
        } else {
            ++unused;
        }
        d.tg[e] = d.home[e];
        d.tu[e] = d.home[(int64_t) n_as + e];
        d.td[e] = d.home[(int64_t) 2 * n_as + e];
    }
    if (used) {
        atomicAdd(&sh[2], used);
    }
    if (unused) {
        atomicAdd(&sh[3], unused);
    }
    if (admitted) {
        atomicAdd(&sh[4], admitted);
    }
    __syncthreads();

    if (tid == 0) {
        stat_add(ctx, ML8_PF_STAT_ROUTED,      sh[0]);
        stat_add(ctx, ML8_PF_STAT_HOST_READS,  sh[1]);
        stat_add(ctx, ML8_PF_STAT_USED,        sh[2]);
        stat_add(ctx, ML8_PF_STAT_UNUSED,      sh[3]);
        stat_add(ctx, ML8_PF_STAT_ADMITTED,    sh[4]);
        stat_add(ctx, ML8_PF_STAT_NODES,       1);

        atomicExch((int *) d.pub_n, 0);
        __threadfence();
        if (s_armed != 0) {
            __hip_atomic_store(d.sig_end, s_armed << 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

}  // namespace

extern "C" void ml8_pf_node_begin(const void * key, const void * x, int T, int elig, void * stream) {
    ml8_pf::state & s = ml8_pf::g();
    if (!s.bound) {
        return;
    }
    const int M = ml8_pf::layer_of(key);
    if (M < 0) {
        return;
    }
    const bool do_copy = elig && x != nullptr && T >= 1 && T <= ML8_PF_MAX_ROWS && M < s.n - 1;
    int grid = 1;
    if (do_copy) {
        const int64_t total  = (int64_t) T * s.n_embd;
        const int64_t blocks = (total + kTpb - 1) / kTpb;
        grid = blocks > 1024 ? 1024 : (int) blocks;
    }
    ml8_pf_node_begin_kernel<<<grid, kTpb, 0, (hipStream_t) stream>>>(
        s.dd, M, (const float *) x, T, do_copy ? 1 : 0, s.ctx);
}

extern "C" void ml8_pf_node_end(const void * key, const int32_t * off, void * stream) {
    ml8_pf::state & s = ml8_pf::g();
    if (!s.bound) {
        return;
    }
    const int M = ml8_pf::layer_of(key);
    if (M < 0) {
        return;
    }
    ml8_pf_node_end_kernel<<<1, kTpb, 0, (hipStream_t) stream>>>(s.dd, M, off, s.ctx);
}
