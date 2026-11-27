// test-ikf-xdev-layer-bench.cpp -- two-GPU decode LAYER-PASS microbench, 4/4 KV-head split (Inkling 2 Mini shapes).
// Device 0 = R9700, device 1 = RX 9070 XT. Not a ctest test. Needs both GPUs; run it by hand.
//
// One step = 48 layer visits in engine order: prelude 0..5, loop core 6..17 x 3 passes, tail 18..23. Visit kind is
// full attention iff the physical layer % 6 == 5 (GGUF sliding_window_pattern prefix, e2e/rad_v.log): 8 full, 40 SWA.
// One physical layer per kind (SWA, full) of synthetic weights, reused by every visit of that kind.
//
// Modes: single = whole visit on device 0 (24 q heads, 8 kv heads, all experts, ikf_attn).
//        split = device 0: q heads 0..11, kv heads 0..3, experts [0, lo1); device 1: q heads 12..23, kv heads 4..7,
//                experts [lo1, 128); lo1 = 128 - round(moe_split * 128).
//        split-nowire = split with both exchanges skipped (partials used unencoded; x is not the single-card x).
//
// Visit on each card: mix + rmsnorm (ikf_mix_rms, one state), q/rel/sink/gate/k/v projections of its heads
// (ikf_gemv_multi), K/V conv + clip + KV quantize (ikf_attn_prep), attention (ikf_attn; split: ikf_attn_splits +
// ikf_attn_combine_only), WO column slice -> partial P. Exchange 1. Post conv with residual (ikf_post_conv, run on
// both cards on the summed WO output). FFN mix, router (ikf_router, redundant on both cards), expert filter
// (xl_filter_kernel), experts (ikf_moe_wmma for T >= --moe-wmma-t, else ikf_moe_gate_up + ikf_moe_down; W16 blobs,
// SITU beta/lb 4/25) -> partial MO. Exchange 2. Post conv with residual.
// Loop passes (visits 18..41, engine enqueue_layers): ikf_loop_messages at each pass start (bank = previous pass
// output, one state), the stream restarts from PRE (output of visit 5), q/k/v and ffn controllers on every visit
// (ikf_mix_pair, ikf_gemv_multi for down / gain / forget, ikf_ctrl_blend / _blend3), redundant on both cards.
//
// Exchange (ml16_12 wire, inkling/ik-wire.cuh): a partial [T][2304] encodes to T * 300 units of 16 B (12 data bytes,
// seq in word 3). Slot e = 2 * visit + (0 attn, 1 moe) of a step; no slot is reused within a step.
// seq = *sb + e + 1 with *sb = 128 * step (host writes sb before each step, device 0 fine-grained memory).
//   Device 0: encode P -> S0[e] (fine-grained VRAM); poll M1[e] until all units carry seq; decode S0[e] and M1[e].
//   Device 1: encode P -> S1 (local); push S1 -> M1[e] (dev 0 VRAM, 16 B stores); poll S0[e] (bounded spins, error
//             code on timeout); copy to R0 (local); decode R0 and S1.
// Both cards: x sum = dec(partial of dev 0) + dec(partial of dev 1), same order, so x is bit-identical on both cards.
// Poll kernels record their own duration (wall_clock64, 100 MHz) into a per-visit stamp table on their card.
//
// Formats (GGUF Inkling-2-Mini-native-ml8dense.gguf, tensor types): attn q/k/v/gate/rel/output, loop controllers,
// attn_k_conv_proj: ML8_FP8 (ikf_ml8_repack layout); attn_sink_proj: BF16; conv / norm / clip / post_conv: F32;
// experts: NVFP4 (W16) for layers 0..19, ML8_FP8 (ml8fp8_moe_layout.h) for layers 20..23.
// Usage: test-ikf-xdev-layer-bench [--iters N] [--warmup N] [--T list] [--nkv-full list] [--moe-split list]
//                                  [--mode list] [--graph 0|1] [--moe-wmma-t N]
//   --moe-wmma-t N: T >= N runs ikf_moe_wmma (default 1, the decode router config IKF_MOE_WMMA_T=1). The bench sets
//                   IKF_MOE_V2=1, IKF_MOE_FP4LUT=1, RDNA4_NVFP4_W16=1 unless already set (rfp variant 3).
//   defaults: --iters 10 --warmup 2 --T 1,4 --nkv-full 4096,32768,147456 --moe-split 0.25,0.32
//             --mode single,split,split-nowire --graph 1 (one hipGraph per card per step; 0 = eager launches)
//             --wire ml16_12|f32 (exchange codec), --stages 1 (per-stage table), --check 1|2 (one visit /
//             every visit vs single)
//             --xchg basic|fused (fused: one kernel per card per exchange, ml16_12 only)
//             --path fused|unfused (default fused: engine layer() f1 branches with the config-of-record env;
//             unfused: separate mix / post conv / ffn mix / router launches, for A/B)
//
// Output: CSV, one line per (mode, T, nkv_full, moe_split). single does not depend on moe_split: the same measurement
// is printed on every moe_split row. step_ms = median over --iters steps (host clock, both cards synced). Other
// time columns are per-step means over the visits (us, device clock); xchg* = time a poll kernel waited for the
// other card. Exit 3 if a split x is not bit-identical on both cards.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include "../ggml/src/ggml-cuda/inkling/inkling-fast.h"
#include "../ggml/src/ggml-cuda/inkling/ik-wire.cuh"
#include "../ggml/src/ggml-cuda/aiter-integration/rdna4_fp8_gemm/nvfp4_radiance_layout.h"
#include "../ggml/src/ggml-cuda/rdna4-fast/rfp.h"
#include "../ggml/src/ggml-cuda/aiter-integration/rdna4_fp8_gemm/ml8fp8_moe_layout.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

extern "C" int ikf_wo_post_mix(const ikf_seg * segs, int n_seg, const float * x, const float * conv_w, float * conv_state,
                               int ch_offset, int n_ch_state, int L, const float * res, float * z, float * copy,
                               const float * const * states, int n_states, const float * query, int n_q, const float * msg,
                               float * const * mix_out, float * const * normed_out, const float * const * norm_w, float * pair,
                               float eps, const int32_t * ms, size_t conv_seq, int T, int D, float * cs, size_t cs_seq,
                               size_t cs_step, hipStream_t st);

namespace {

// Inkling 2 Mini (GGUF metadata, e2e/rad_v.log): n_embd 2304, 24 q heads, 8 kv heads, head 128, 128 experts top-8,
// expert FFN 1152, relative length 16 / extent 1024, SWA window 1024, short conv L 4, situ beta/lb 4/25,
// expert_weights_scale 8, qk_clip 22.627417, relative_clip 8, log_scale floor 8192 / alpha 0.1, rms eps 1e-6.
constexpr int kD = 2304, kHd = 128, kNhead = 24, kNkv = 8, kNRel = 16, kNConv = 4, kF = 1152;
constexpr int kNExp = 128, kTopK = 8, kWin = 1024, kExtent = 1024, kSwaKv = 4096, kTMax = 16, kKvSc = 2;
constexpr int kVisits = 48, kNX = 2 * kVisits;
constexpr int kBlk = ikf_ml8_layout<kKvSc>::BLK;                  // 164: one 2-head ml8_4 block
constexpr int kUnits = 4 * (kD / 32) + (kD / 32 + 5) / 6;         // 300: ik_wire_row_units(kD)
constexpr int kSlotUnits = kTMax * (kD / 3);      // one exchange slot: max T, larger (f32) wire
constexpr int kPh = 6, kMaxBlk = 64;                   // exchange phases; max blocks per exchange (stamps)
constexpr int kNStage = 14;                                        // stage stamps per visit (see run_visit, stage_stamp)
// engine attention-residual block history (llama-inkling-fast.cpp layer(), enqueue_layers): a push (block) at every visit
// with v % 6 == 0 (attn_res block size 6), nb = np = 1 at each loop-pass start (visits 18, 30), IKF_MAX_STATES - 1 = 7 max
constexpr int kNp = 1;                                             // prelude blocks (the push at visit 0)
constexpr int kAttnBlk = 7;                                        // max attention-residual blocks BS[0..kAttnBlk)
constexpr int kPipeKinds = 2 + kAttnBlk;                           // pipe handoff kinds: x, PRE, BS[0..kAttnBlk)
constexpr int kRank = 64;                                          // loop gate rank (GGUF loop.gate_rank)
constexpr int kCore = 12;                                          // loop core layers (GGUF loop.start 6, end 18)
// engine order: prelude 0..5, passes 1 and 2 (visits 18..41) carry loop messages, tail 42..47 (inkling2-loop, enqueue_layers)
constexpr int kMsgFirst = 18, kMsgEnd = 42;
constexpr size_t kPgu = nvfp4r_packed_bytes(2 * kF, kD);
constexpr size_t kPdn = nvfp4r_packed_bytes(kD, kF);
// ML8_FP8 expert blobs (ml8fp8_moe_layout.h, layers 20..23) and ML8 dense blocks (ik-gemv: [rows][K] e4m3, then [rows][K/32] fp16)
constexpr size_t kPgu8 = ml8fp8m_packed_bytes(2 * kF, kD);
constexpr size_t kPdn8 = ml8fp8m_packed_bytes(kD, kF);
constexpr size_t ml8_bytes(int rows, int K) { return (size_t) rows * K + (size_t) rows * (K / 32) * 2; }
// physical layer of visit v (engine order: prelude 0..5, loop core 6..17 x3, tail 18..23); experts are ML8 for layers >= 20
constexpr int visit_phys(int v) { return v < 6 ? v : (v < 42 ? 6 + (v - 6) % 12 : v - 24); }
constexpr bool visit_ml8(int v) { return visit_phys(v) >= 20; }
constexpr float kEps = 1e-6f, kQkClip = 22.627417f, kRelClip = 8.0f, kLogAlpha = 0.1f, kWScale = 8.0f;
constexpr float kSituBeta = 4.0f, kSituLb = 25.0f;
constexpr int kLogFloor = 8192;
constexpr unsigned kMaxU = 32;                     // units per thread per poll round
constexpr unsigned kSpinLimit = 1u << 26;          // poll rounds before a timeout
constexpr unsigned kErrRemote = 1u, kErrLocal = 2u;
int g_fsplit = 0;       // --fsplit F0 (P8 TP): split mode runs EVERY routed pair on an F slice per card (dev0 [0,F0), dev1 [F0,F))
int g_moe_wmma_t = 1;   // --moe-wmma-t: T >= N -> ikf_moe_wmma, else ikf_moe_gate_up + ikf_moe_down (router config: 1)
int g_wire = 0;         // --wire: 0 ml16_12, 1 f32 (raw f32 words through the same mailbox)
int g_stages = 0;       // --stages 1: per-stage table in the timed run
int g_path = 0;          // --path fused|unfused: 0 engine layer() fused branches (default), 1 unfused
int g_xblocks = 1;       // --xblocks N: blocks per fused exchange (job ranges)
int g_pull = 0;          // --pull copy|direct: dev1 pulls into R0 (copy) or decodes from dev0 S0 (direct)
int g_xchg = 0;         // --xchg basic|fused: 0 basic (5/6 launches per exchange), 1 fused (1 launch)
// launch counting: segment s = launches between stage stamps s-1 and s of the visit being enqueued on device g_dev_now
int g_dev_now = 0;
int g_cur_seg[2] = { 0, 0 };
long long g_cnt[2][kNStage + 1] = {};
#define KLAUNCH(...)                                                                                  \
    do {                                                                                            \
        ++g_cnt[g_dev_now][g_cur_seg[g_dev_now]];                                                   \
        hipLaunchKernelGGL(__VA_ARGS__);                                                            \
    } while (0)
constexpr uint8_t kLut[16] = { 0x00, 0x18, 0x20, 0x24, 0x28, 0x2C, 0x30, 0x32, 0x34, 0x36, 0x38, 0x39, 0x3A, 0x3B, 0x3C, 0x3D };

#define CHECK(x)                                                                                    \
    do {                                                                                            \
        hipError_t e_ = (x);                                                                        \
        if (e_ != hipSuccess) {                                                                     \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e_));              \
            exit(1);                                                                                \
        }                                                                                           \
    } while (0)

#define OK(x)                                                                                       \
    do {                                                                                            \
        ++g_cnt[g_dev_now][g_cur_seg[g_dev_now]]; if (!(x)) {                                                                                 \
            fprintf(stderr, "%s:%d: failed: %s\n", __FILE__, __LINE__, #x);                        \
            exit(1);                                                                                \
        }                                                                                           \
    } while (0)

// device kernels ---------------------------------------------------------------------------------------------------

__device__ __forceinline__ void xl_set_err(unsigned * err, unsigned code, unsigned seq) {
    volatile unsigned * e = err;
    if (e[0] == 0u) {
        e[1] = seq;
        e[0] = code;
    }
}

// Units first, first + stride, ... < n, each polled until its seq word matches. Results in out[k].
template <unsigned NMAX>
__device__ __forceinline__ bool xl_poll(const ik_wire_v4u * base, unsigned first, unsigned stride, unsigned n, unsigned seq,
                                        unsigned * err, unsigned code, ik_wire_v4u (&out)[NMAX]) {
    const unsigned nk = first < n ? (n - first + stride - 1) / stride : 0u;
    bool done[NMAX];
#pragma unroll
    for (unsigned k = 0; k < NMAX; ++k) {
        done[k] = k >= nk;
    }
    for (unsigned spin = 0;; ++spin) {
        bool all = true;
#pragma unroll
        for (unsigned k = 0; k < NMAX; ++k) {
            if (!done[k]) {
                out[k] = *(const volatile ik_wire_v4u *) (base + first + k * stride);
            }
        }
#pragma unroll
        for (unsigned k = 0; k < NMAX; ++k) {
            if (!done[k]) {
                if (out[k][3] == seq) {
                    done[k] = true;
                } else {
                    all = false;
                }
            }
        }
        if (all) {
            return true;
        }
        if (*(const volatile unsigned *) err != 0u) {
            return false;
        }
        if (spin + 1 >= kSpinLimit) {
            xl_set_err(err, code, seq);
            return false;
        }
    }
}

// Waits until n units at base carry seq = *sb + e + 1; copies them to local when local != null. Duration -> *wait.
__global__ void __launch_bounds__(1024) xl_poll_kernel(const ik_wire_v4u * base, ik_wire_v4u * local, unsigned n,
                                                       const unsigned * sb, unsigned e, unsigned * err, unsigned code,
                                                       unsigned long long * wait) {
    const unsigned seq = sb[0] + e + 1u;
    unsigned long long t0 = 0;
    if (threadIdx.x == 0) {
        t0 = wall_clock64();
    }
    ik_wire_v4u v[kMaxU];
    const bool ok = xl_poll<kMaxU>(base, threadIdx.x, blockDim.x, n, seq, err, code, v);
    if (__syncthreads_and(ok ? 1 : 0) == 0) {
        return;
    }
    if (local) {
        for (unsigned k = 0; k < kMaxU; ++k) {
            const unsigned u = threadIdx.x + k * blockDim.x;
            if (u < n) {
                local[u] = v[k];
            }
        }
    }
    if (threadIdx.x == 0) {
        *wait = wall_clock64() - t0;
    }
}

// One block per token row: encode P[row][kD] to kUnits units (seq from sb and e).
__global__ void __launch_bounds__(32) xl_encode_kernel(const float * P, ik_wire_unit * out, const unsigned * sb, unsigned e) {
    const uint32_t seq = sb[0] + e + 1u;
    ik_wire_encode_row(P + (size_t) blockIdx.x * kD, kD, out + (size_t) blockIdx.x * kUnits, seq, threadIdx.x, blockDim.x);
    __threadfence_system();
}

// One block per token row: decode kUnits units to out[row][kD].
__global__ void __launch_bounds__(32) xl_decode_kernel(const ik_wire_unit * in, float * out) {
    ik_wire_decode_row(in + (size_t) blockIdx.x * kUnits, kD, out + (size_t) blockIdx.x * kD, threadIdx.x, blockDim.x);
}

// Copies n units (16 B stores into the peer's memory), then a system fence.
__global__ void xl_push_kernel(const ik_wire_v4u * src, ik_wire_v4u * dst, int n) {
    for (int u = blockIdx.x * blockDim.x + threadIdx.x; u < n; u += gridDim.x * blockDim.x) {
        dst[u] = src[u];
    }
    __threadfence_system();
}

__global__ void xl_sum_kernel(const float * a, const float * b, float * out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        out[i] = a[i] + b[i];
    }
}

__global__ void xl_stamp_kernel(unsigned long long * ts) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *ts = wall_clock64();
    }
}

// Split expert filter: one block of kNExp threads. Owned = routed experts in [lo, hi), listed in expert-id order (block
// scan). Owned pairs keep expert and weight. A non-owned pair takes the r-th owned expert not used by its token, r = its
// ordinal among the token's non-owned slots (distinct per token, deterministic). No owned expert left: expert lo.
// Redirected pairs get weight 0. One thread per pair (T * kTopK <= 32), each scans the owned list (<= kNExp entries).
__global__ void __launch_bounds__(kNExp) xl_filter_kernel(const int32_t * ids, const float * w, int T, int lo, int hi,
                                                         const uint8_t * gu, const uint8_t * dn, const uint8_t ** gp,
                                                         const uint8_t ** dp, float * wo, size_t gst, size_t dst) {
    __shared__ int flag[kNExp];
    __shared__ int sc[kNExp];
    __shared__ int own[kNExp];
    const int e = threadIdx.x;
    const int P = T * kTopK;
    int f = 0;
    for (int p = 0; p < P; ++p) {
        if (ids[p] == e) {
            f = 1;
        }
    }
    f = (f && e >= lo && e < hi) ? 1 : 0;
    flag[e] = f;
    sc[e] = f;
    __syncthreads();
    for (int off = 1; off < kNExp; off <<= 1) {
        const int add = e >= off ? sc[e - off] : 0;
        __syncthreads();
        sc[e] += add;
        __syncthreads();
    }
    const int nown = sc[kNExp - 1];
    if (flag[e]) {
        own[sc[e] - 1] = e;
    }
    __syncthreads();
    if (e < P) {
        const int t = e / kTopK, s = e % kTopK, ex = ids[e];
        if (ex >= lo && ex < hi) {
            gp[e] = gu + (size_t) (ex - lo) * gst;
            dp[e] = dn + (size_t) (ex - lo) * dst;
            wo[e] = w[e];
        } else {
            int r = 0;
            for (int q = 0; q < s; ++q) {
                const int x = ids[t * kTopK + q];
                if (!(x >= lo && x < hi)) {
                    ++r;
                }
            }
            int pick = -1, cnt = 0;
            for (int k = 0; k < nown && pick < 0; ++k) {
                const int c = own[k];
                bool used = false;
                for (int q = 0; q < kTopK; ++q) {
                    used = used || ids[t * kTopK + q] == c;
                }
                if (used) {
                    continue;
                }
                if (cnt == r) {
                    pick = c;
                }
                ++cnt;
            }
            if (pick < 0) {
                pick = lo;
            }
            gp[e] = gu + (size_t) (pick - lo) * gst;
            dp[e] = dn + (size_t) (pick - lo) * dst;
            wo[e] = 0.0f;
        }
    }
}

// f32 wire: one block per token row, 3 floats per unit (kD / 3 units per row), seq in word 3
__global__ void __launch_bounds__(256) xl_encode_f32_kernel(const float * P, ik_wire_unit * out, const unsigned * sb,
                                                           unsigned e) {
    const uint32_t seq = sb[0] + e + 1u;
    const int U = kD / 3;
    for (int u = threadIdx.x; u < U; u += blockDim.x) {
        const float * p = P + (size_t) blockIdx.x * kD + 3 * u;
        *(ik_wire_v4u *) (out + (size_t) blockIdx.x * U + u) =
            (ik_wire_v4u) { __float_as_uint(p[0]), __float_as_uint(p[1]), __float_as_uint(p[2]), seq };
    }
    __threadfence_system();
}

__global__ void __launch_bounds__(256) xl_decode_f32_kernel(const ik_wire_unit * in, float * out) {
    const int U = kD / 3;
    for (int u = threadIdx.x; u < U; u += blockDim.x) {
        const ik_wire_v4u v = *(const volatile ik_wire_v4u *) (in + (size_t) blockIdx.x * U + u);
        float * o = out + (size_t) blockIdx.x * kD + 3 * u;
        o[0] = __uint_as_float(v[0]);
        o[1] = __uint_as_float(v[1]);
        o[2] = __uint_as_float(v[2]);
    }
}

// Fused exchange (ml16_12 only). One launch per card; grid = g_xblocks blocks. Jobs are (row, group of 6 blocks):
// job j = 12 * row + group covers units [25 j, 25 j + 25) and values [192 j, 192 j + 192), so a block owns a contiguous
// job range and needs no cross-block sync. Phase stamps (device clock): p0 start, p1 encoded, p2 pushed, p3 peer units
// seen (poll satisfied), p4 pulled (dev1 copy done, or = p3 for direct / dev0), p5 decoded and summed.
__device__ __forceinline__ void xph_stamp(unsigned long long * xph, int p) {
    if (threadIdx.x == 0) {
        xph[p * kMaxBlk + blockIdx.x] = wall_clock64();
    }
}

// dev 0: encode own jobs into S (dev 1 reads S), poll own unit range of M (dev 1 pushes into it), decode S and M, add
__global__ void __launch_bounds__(256) xl_xchg0_kernel(const float * P, ik_wire_unit * S, const ik_wire_unit * M, float * dA,
                                                       float * dB, float * out, int T, const unsigned * sb, unsigned e,
                                                       unsigned * err, unsigned long long * wait,
                                                       unsigned long long * xph) {
    const unsigned seq = sb[0] + e + 1u;
    const int J = T * 12;
    const int j0 = (int) blockIdx.x * J / (int) gridDim.x, j1 = ((int) blockIdx.x + 1) * J / (int) gridDim.x;
    const unsigned u0 = 25u * (unsigned) j0, nu = 25u * (unsigned) (j1 - j0);
    const int v0 = 192 * j0, nv = 192 * (j1 - j0);
    xph_stamp(xph, 0);
    for (int j = j0 + (int) threadIdx.x; j < j1; j += (int) blockDim.x) {
        ik_wire_encode_group(P + 192 * j, 6, S + 25 * j, seq);
    }
    __threadfence_system();
    __syncthreads();
    xph_stamp(xph, 1);
    xph_stamp(xph, 2);
    unsigned long long t0 = 0;
    if (threadIdx.x == 0) {
        t0 = wall_clock64();
    }
    ik_wire_v4u v[kMaxU];
    const bool ok = xl_poll<kMaxU>((const ik_wire_v4u *) (M + u0), threadIdx.x, blockDim.x, nu, seq, err, kErrLocal, v);
    if (__syncthreads_and(ok ? 1 : 0) == 0) {
        return;
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *wait = wall_clock64() - t0;
    }
    xph_stamp(xph, 3);
    xph_stamp(xph, 4);
    for (int j = j0 + (int) threadIdx.x; j < j1; j += (int) blockDim.x) {
        ik_wire_decode_group(S + 25 * j, 6, dA + 192 * j);
        ik_wire_decode_group(M + 25 * j, 6, dB + 192 * j);
    }
    __syncthreads();
    for (int i = v0 + (int) threadIdx.x; i < v0 + nv; i += (int) blockDim.x) {
        out[i] = dA[i] + dB[i];
    }
    __syncthreads();
    xph_stamp(xph, 5);
}

// dev 1: encode own jobs into S1 (local), push S1 units into M0 (dev 0 VRAM, one 16 B store per unit), poll the peer's
// unit range of S0 (bounded), then decode the peer partial (copy: from the R0 copy; direct: from S0 in the decode loop)
// and S1, and add. Same units and summation order as the basic path.
__global__ void __launch_bounds__(256) xl_xchg1_kernel(const float * P, ik_wire_unit * S1, ik_wire_unit * M0,
                                                       const ik_wire_unit * S0, ik_wire_unit * R0, float * dA, float * dB,
                                                       float * out, int T, const unsigned * sb, unsigned e, unsigned * err,
                                                       unsigned long long * wait, unsigned long long * xph, int direct) {
    const unsigned seq = sb[0] + e + 1u;
    const int J = T * 12;
    const int j0 = (int) blockIdx.x * J / (int) gridDim.x, j1 = ((int) blockIdx.x + 1) * J / (int) gridDim.x;
    const unsigned u0 = 25u * (unsigned) j0, nu = 25u * (unsigned) (j1 - j0);
    const int v0 = 192 * j0, nv = 192 * (j1 - j0);
    xph_stamp(xph, 0);
    for (int j = j0 + (int) threadIdx.x; j < j1; j += (int) blockDim.x) {
        ik_wire_encode_group(P + 192 * j, 6, S1 + 25 * j, seq);
    }
    __syncthreads();
    xph_stamp(xph, 1);
    for (unsigned u = u0 + threadIdx.x; u < u0 + nu; u += blockDim.x) {
        ((ik_wire_v4u *) M0)[u] = ((const ik_wire_v4u *) S1)[u];
    }
    __threadfence_system();
    __syncthreads();
    xph_stamp(xph, 2);
    unsigned long long t0 = 0;
    if (threadIdx.x == 0) {
        t0 = wall_clock64();
    }
    ik_wire_v4u v[kMaxU];
    const bool ok = xl_poll<kMaxU>((const ik_wire_v4u *) (S0 + u0), threadIdx.x, blockDim.x, nu, seq, err, kErrRemote, v);
    if (__syncthreads_and(ok ? 1 : 0) == 0) {
        return;
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *wait = wall_clock64() - t0;
    }
    xph_stamp(xph, 3);
    const ik_wire_unit * src = S0;
    if (!direct) {
        for (unsigned k = 0; k < kMaxU; ++k) {
            const unsigned u = threadIdx.x + k * blockDim.x;
            if (u < nu) {
                ((ik_wire_v4u *) R0)[u0 + u] = v[k];
            }
        }
        __syncthreads();
        src = R0;
    }
    xph_stamp(xph, 4);
    for (int j = j0 + (int) threadIdx.x; j < j1; j += (int) blockDim.x) {
        ik_wire_decode_group(src + 25 * j, 6, dA + 192 * j);
        ik_wire_decode_group(S1 + 25 * j, 6, dB + 192 * j);
    }
    __syncthreads();
    for (int i = v0 + (int) threadIdx.x; i < v0 + nv; i += (int) blockDim.x) {
        out[i] = dA[i] + dB[i];
    }
    __syncthreads();
    xph_stamp(xph, 5);
}

// host helpers -----------------------------------------------------------------------------------------------------

struct Shard {
    int h0, nh, kv0, nkv, e_lo, e_hi;
    int f_n = kF;   // expert F width held by this card (kF = whole experts; < kF = F-split slice, synthetic weights)
};

enum class Mode { kSingle, kSplit, kNowire };

std::vector<std::pair<int, void *>> g_allocs;

void * dev_alloc(int dev, size_t bytes, bool fine = false) {
    CHECK(hipSetDevice(dev));
    void * p = nullptr;
    if (fine) {
        CHECK(hipExtMallocWithFlags(&p, bytes, hipDeviceMallocFinegrained));
    } else {
        CHECK(hipMalloc(&p, bytes));
    }
    CHECK(hipMemset(p, 0, bytes));
    g_allocs.push_back({ dev, p });
    return p;
}

void free_all() {
    for (auto & a : g_allocs) {
        CHECK(hipSetDevice(a.first));
        CHECK(hipFree(a.second));
    }
    g_allocs.clear();
}

template <class T>
T * dev_upload(int dev, const std::vector<T> & v) {
    T * p = (T *) dev_alloc(dev, v.size() * sizeof(T));
    CHECK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    return p;
}

uint8_t * dev_upload_raw(int dev, const uint8_t * src, size_t bytes) {
    uint8_t * p = (uint8_t *) dev_alloc(dev, bytes);
    CHECK(hipMemcpy(p, src, bytes, hipMemcpyHostToDevice));
    return p;
}

float * fbuf(int dev, size_t n) {
    return (float *) dev_alloc(dev, n * sizeof(float));
}

uint16_t f2bf(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    return (uint16_t) u;
}

std::vector<uint16_t> gen_bf16(size_t n, float scale, std::mt19937 & rng) {
    std::uniform_real_distribution<float> d(-scale, scale);
    std::vector<uint16_t> v(n);
    for (auto & x : v) {
        x = f2bf(d(rng));
    }
    return v;
}

std::vector<float> gen_f32(size_t n, float scale, std::mt19937 & rng) {
    std::uniform_real_distribution<float> d(-scale, scale);
    std::vector<float> v(n);
    for (auto & x : v) {
        x = d(rng);
    }
    return v;
}

template <class T>
std::vector<T> rows_of(const std::vector<T> & v, size_t cols, size_t r0, size_t nr) {
    return std::vector<T>(v.begin() + r0 * cols, v.begin() + (r0 + nr) * cols);
}

// [rows][ncols] -> [rows][nc] starting at column c0
template <class T>
std::vector<T> cols_of(const std::vector<T> & v, size_t rows, size_t ncols, size_t c0, size_t nc) {
    std::vector<T> o(rows * nc);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t j = 0; j < nc; ++j) {
            o[r * nc + j] = v[r * ncols + c0 + j];
        }
    }
    return o;
}

// One physical layer of one kind, full shapes (slices are taken per card).
struct HostKind {
    std::vector<uint8_t> wq, wk, wv, wg, wrel, wo, kcv, vcv;             // ML8_FP8 dense blocks
    std::vector<uint16_t> wsink;                                          // BF16
    std::vector<uint8_t> ctrl_down, ctrl_gain, ctrl_forget;              // ML8, 4 controllers (q, k, v, ffn) each
    std::vector<float> qclip, relclip, kconvw, vconvw, relbias, pc_attn, pc_ffn;
    std::vector<float> n_attn, n_q, n_k, n_v, n_ffn, rq_attn, rq_ffn, msgq;
};

struct Host {
    HostKind kind[2];
    std::vector<uint8_t> gate, down;   // NVFP4 expert blobs, all kNExp experts (W16 layout)
    std::vector<uint8_t> gate8, down8; // ML8_FP8 expert blobs (layers 20..23)
    std::vector<float> gate_inp, x0;
};

struct HostCache {
    std::vector<uint8_t> k, v;   // ml8_4 rows of all 8 kv heads (656 B)
};

void fill_expert(uint8_t * base, int N, int K, size_t P, std::mt19937 & rng) {
    std::memset(base, 0, P);
    const size_t soff = nvfp4r_off_s(N, K);
    for (int n = 0; n < N; n++) {
        for (int g = 0; g < K / 16; g++) {
            for (int kk = 0; kk < 16; kk++) {
                const size_t wi = nvfp4r_w16_word(K, n, g, kk);
                const int sh = nvfp4r_w_shift(kk);
                base[wi * 4 + (size_t) (sh >> 3)] |= (uint8_t) ((rng() & 0xFu) << (sh & 7));
            }
        }
    }
    for (int g = 0; g < K / 16; g++) {
        for (int n = 0; n < N; n++) {
            base[soff + nvfp4r_w16_s_index(K, g, n)] = (uint8_t) (rng() & 0x3Fu);
        }
    }
    float * gm = reinterpret_cast<float *>(base + nvfp4r_off_g(N, K));
    for (int n = 0; n < N; n++) {
        gm[n] = 0.5f + (float) (rng() % 1000u) / 1000.f;
    }
}

// random finite e4m3 code (exponent 5..8, no NaN): synthetic weights in the real format
uint8_t e4m3_rand(std::mt19937 & rng) {
    const uint8_t sign = (uint8_t) (rng() & 1u), ex = (uint8_t) (5 + rng() % 4), mant = (uint8_t) (rng() & 7u);
    return (uint8_t) ((sign << 7) | (ex << 3) | mant);
}

// ML8 dense block: [rows][K] e4m3 codes, then [rows][K/32] fp16 scales (the ikf_ml8_repack output layout)
std::vector<uint8_t> gen_ml8(size_t rows, size_t K, std::mt19937 & rng) {
    std::vector<uint8_t> v(rows * K + rows * (K / 32) * 2);
    for (size_t i = 0; i < rows * K; ++i) {
        v[i] = e4m3_rand(rng);
    }
    for (size_t i = 0; i < rows * (K / 32); ++i) {
        const uint16_t b = (uint16_t) (0x2800u | (rng() & 0x3FFu));   // fp16 ~ 2^-5
        memcpy(&v[rows * K + 2 * i], &b, 2);
    }
    return v;
}

// rows [r0, r0 + nr), columns [c0, c0 + nc) of an ML8 dense block with K columns (c0, nc multiples of 32)
std::vector<uint8_t> ml8_slice(const std::vector<uint8_t> & full, size_t rows, size_t K, size_t r0, size_t nr, size_t c0, size_t nc) {
    std::vector<uint8_t> o(nr * nc + nr * (nc / 32) * 2);
    const uint8_t * fs = full.data() + rows * K;
    uint8_t * os = o.data() + nr * nc;
    for (size_t r = 0; r < nr; ++r) {
        memcpy(&o[r * nc], &full[(r0 + r) * K + c0], nc);
        for (size_t g = 0; g < nc / 32; ++g) {
            memcpy(os + (r * (nc / 32) + g) * 2, fs + ((r0 + r) * (K / 32) + c0 / 32 + g) * 2, 2);
        }
    }
    return o;
}

void gen_kind(HostKind & h, bool full, std::mt19937 & rng) {
    const float s = 1.0f / std::sqrt((float) kD);
    h.wq = gen_ml8((size_t) kNhead * kHd, kD, rng);
    h.wk = gen_ml8((size_t) kNkv * kHd, kD, rng);
    h.wv = gen_ml8((size_t) kNkv * kHd, kD, rng);
    h.wg = gen_ml8((size_t) kNhead * kHd, kD, rng);
    h.wrel = gen_ml8((size_t) kNhead * kNRel, kD, rng);
    h.wsink = gen_bf16((size_t) kNhead * kD, s, rng);   // attn_sink_proj is BF16 in the GGUF
    h.wo = gen_ml8((size_t) kD, kNhead * kHd, rng);
    if (full) {
        h.kcv = gen_ml8((size_t) kNkv * kNConv, kD, rng);
        h.vcv = gen_ml8((size_t) kNkv * kNConv, kD, rng);
    }
    h.qclip.assign((size_t) kNhead * kHd, 1.0f);
    h.relclip.assign((size_t) kNhead * kNRel, 1.0f);
    h.kconvw = gen_f32((size_t) kNkv * kHd * kNConv, 0.25f, rng);
    h.vconvw = gen_f32((size_t) kNkv * kHd * kNConv, 0.25f, rng);
    h.relbias = gen_f32((size_t) kExtent * kNRel, 0.1f, rng);
    h.pc_attn = gen_f32((size_t) kD * kNConv, 0.25f, rng);
    h.pc_ffn = gen_f32((size_t) kD * kNConv, 0.25f, rng);
    h.n_attn.assign(kD, 1.0f);
    h.n_q.assign(kD, 1.0f);
    h.n_k.assign(kD, 1.0f);
    h.n_v.assign(kD, 1.0f);
    h.n_ffn.assign(kD, 1.0f);
    h.rq_attn = gen_f32((size_t) 3 * kD, 0.05f, rng);
    if (!full) {
        // SWA: one attn-residual query row, replicated x3 (the engine's qq, layer())
        for (int j = 1; j < 3; ++j) {
            std::copy(h.rq_attn.begin(), h.rq_attn.begin() + kD, h.rq_attn.begin() + (size_t) j * kD);
        }
    }
    h.rq_ffn = gen_f32((size_t) kD, 0.05f, rng);
    // loop controllers: 4 ML8 blocks each (q, k, v, ffn); down [rank][2D], gain / forget [D][rank]
    h.ctrl_down.clear();
    h.ctrl_gain.clear();
    h.ctrl_forget.clear();
    for (int j = 0; j < 4; ++j) {
        const auto d = gen_ml8(kRank, 2 * kD, rng), g = gen_ml8(kD, kRank, rng), f = gen_ml8(kD, kRank, rng);
        h.ctrl_down.insert(h.ctrl_down.end(), d.begin(), d.end());
        h.ctrl_gain.insert(h.ctrl_gain.end(), g.begin(), g.end());
        h.ctrl_forget.insert(h.ctrl_forget.end(), f.begin(), f.end());
    }
    h.msgq = gen_f32((size_t) 4 * kD, 0.05f, rng);
}

// ML8_FP8 expert blob (ml8fp8_moe_layout.h): W[N][K] e4m3 in WMMA fragment order, then fp32 scales g*N + n
void fill_expert8(uint8_t * base, int N, int K, size_t P, std::mt19937 & rng) {
    std::memset(base, 0, P);
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            base[ml8fp8m_w_byte(K, n, k)] = e4m3_rand(rng);
        }
    }
    for (int g = 0; g < K / 32; ++g) {
        for (int n = 0; n < N; ++n) {
            const float f = 0.02f + (float) (rng() % 1000u) / 50000.f;
            memcpy(base + ml8fp8m_off_s(N, K) + 4 * ml8fp8m_s_index(N, g, n), &f, 4);
        }
    }
}

void gen_host(Host & H) {
    std::mt19937 rng(4242);
    gen_kind(H.kind[0], false, rng);
    gen_kind(H.kind[1], true, rng);
    H.gate_inp = gen_f32((size_t) kNExp * kD, 0.05f, rng);
    H.x0 = gen_f32((size_t) kTMax * kD, 1.0f, rng);
    std::mt19937 erng(12345);
    H.gate8.assign((size_t) kNExp * kPgu8, 0);
    H.down8.assign((size_t) kNExp * kPdn8, 0);
    for (int e = 0; e < kNExp; ++e) {
        fill_expert8(H.gate8.data() + (size_t) e * kPgu8, 2 * kF, kD, kPgu8, erng);
        fill_expert8(H.down8.data() + (size_t) e * kPdn8, kD, kF, kPdn8, erng);
    }
    H.gate.assign((size_t) kNExp * kPgu, 0);
    H.down.assign((size_t) kNExp * kPdn, 0);
    for (int e = 0; e < kNExp; ++e) {
        fill_expert(H.gate.data() + (size_t) e * kPgu, 2 * kF, kD, kPgu, erng);
        fill_expert(H.down.data() + (size_t) e * kPdn, kD, kF, kPdn, erng);
    }
}

// ml8_4 KV rows (kNkv/2 blocks of kBlk per row), random index / sign bytes, positive fp16 scales (as the head bench)
std::vector<uint8_t> gen_cache(size_t rows, uint32_t seed) {
    std::mt19937 rng(seed);
    const size_t frow = (size_t) (kNkv / 2) * kBlk;
    std::vector<uint8_t> h(rows * frow);
    for (size_t i = 0; i < h.size() / 4; i++) {
        const uint32_t w = rng();
        memcpy(&h[i * 4], &w, 4);
    }
    for (size_t row = 0; row < rows; row++) {
        for (int b = 0; b < kNkv / 2; b++) {
            uint8_t * blk = h.data() + row * frow + (size_t) b * kBlk;
            for (int s = 0; s < kKvSc; s++) {
                const uint32_t e = 14u + (rng() & 1u);
                const uint32_t m = rng() & 0x3FFu;
                const uint16_t bits = (uint16_t) ((e << 10) | m);
                memcpy(blk + 2 * s, &bits, sizeof(bits));
            }
        }
    }
    return h;
}

// kv heads [kv0, kv0 + nkv) of every row (kv0 and nkv even: whole 2-head blocks)
std::vector<uint8_t> kv_slice(const std::vector<uint8_t> & full, size_t rows, int kv0, int nkv) {
    const size_t frow = (size_t) (kNkv / 2) * kBlk, rb = (size_t) (nkv / 2) * kBlk, off = (size_t) (kv0 / 2) * kBlk;
    std::vector<uint8_t> o(rows * rb);
    for (size_t r = 0; r < rows; ++r) {
        memcpy(&o[r * rb], &full[r * frow + off], rb);
    }
    return o;
}

std::vector<bool> visit_full_kinds() {
    // prelude 0..5, loop core 6..17 three times, tail 18..23; full iff physical layer % 6 == 5
    std::vector<int> layers;
    for (int il = 0; il < 6; ++il) {
        layers.push_back(il);
    }
    for (int p = 0; p < 3; ++p) {
        for (int il = 6; il < 18; ++il) {
            layers.push_back(il);
        }
    }
    for (int il = 18; il < 24; ++il) {
        layers.push_back(il);
    }
    std::vector<bool> full;
    for (int il : layers) {
        full.push_back(il % 6 == 5);
    }
    return full;
}

// device cards -----------------------------------------------------------------------------------------------------

struct Kind {
    int cap = 0;
    uint8_t * kc = nullptr, * vc = nullptr;
    float * conv = nullptr;
    size_t conv_bytes = 0;
    uint8_t * wq = nullptr, * wk = nullptr, * wv = nullptr, * wg = nullptr, * wrel = nullptr;   // ML8_FP8 blocks
    uint16_t * wsink = nullptr;                                                                   // BF16
    uint8_t * wo = nullptr, * kcv = nullptr, * vcv = nullptr;
    float * qclip = nullptr, * relclip = nullptr, * kconvw = nullptr, * vconvw = nullptr, * relbias = nullptr;
    float * pc_attn = nullptr, * pc_ffn = nullptr;
    float * n_attn = nullptr, * n_q = nullptr, * n_k = nullptr, * n_v = nullptr, * n_ffn = nullptr;
    float * rq_attn = nullptr, * rq_ffn = nullptr;
    uint8_t * ctrl_down = nullptr, * ctrl_gain = nullptr, * ctrl_forget = nullptr;   // ML8, [4] blocks each
    float * msgq = nullptr;   // [4][kD] loop message queries
};

// pending FFN post conv of the previous visit (engine pend): the next visit's post mix consumes it, or flush_pend runs it
struct Pend {
    bool on = false;
    bool fold = false;                 // x is a deferred MoE output: its combine is taken by the post mix (rfp_moe_take_fold)
    const float * x = nullptr;         // MoE output (combined, or deferred down outputs when fold)
    const float * w = nullptr;         // ffn_post_conv
    float * st = nullptr;              // conv state of the producing visit's kind
    int ch_off = 0, nch = 0;
    float * res = nullptr;             // post-attention residual Y of the producing visit
    float * out = nullptr;             // Z: the visit's output stream
};

struct Card {
    int dev = 0;
    hipStream_t st = nullptr;
    hipGraphExec_t exec = nullptr;
    Shard sh{};
    int T = 1;
    Kind kind[2];
    Kind vk[kVisits];                  // per-visit KV cache and conv state; weights are the kind's (a copy)
    int32_t * posmb[8] = {};           // P5: per micro-batch positions
    float * yo[8] = {};                // P5: dev1 output of each micro-batch
    // false: the WO post-mix route (ikf_wo_post_mix) is not used on this card. The route caches the address of its
    // __device__ part buffer on the first call (ik-small.cu:737-740, dev0 address); a dev1 launch then faults.
    bool wo_route_pm = true;
    uint8_t * gu = nullptr, * dn = nullptr, * lutk = nullptr, * lutv = nullptr;
    uint8_t * gu8 = nullptr, * dn8 = nullptr;   // ML8_FP8 expert arenas (layers 20..23)
    size_t pgu = kPgu, pdn = kPdn, pgu8 = kPgu8, pdn8 = kPdn8;   // expert strides (F-split: slice strides)
    float * gate = nullptr, * zb = nullptr;
    float * x[2] = { nullptr, nullptr }, * cur = nullptr;
    float * N0 = nullptr, * N1 = nullptr, * N2 = nullptr, * NF = nullptr, * Y = nullptr, * P = nullptr;
    float * WOf = nullptr, * MOp = nullptr, * MOf = nullptr, * dA = nullptr, * dB = nullptr;
    float * Qr = nullptr, * Kr = nullptr, * Vr = nullptr, * Rr = nullptr, * SK = nullptr, * G = nullptr;
    float * KDy = nullptr, * VDy = nullptr, * Qo = nullptr, * Ro = nullptr, * ATT = nullptr, * kvtmp = nullptr;
    float * RL = nullptr, * W = nullptr, * Wf = nullptr, * H = nullptr;   // H: gate_up scratch [T*k][F]
    // loop controllers (pass visits): msg [kCore][4][T][D], q/k/v stacked [3][T][*], ffn single
    float * MSG = nullptr, * Mq = nullptr, * PQ = nullptr, * GTq = nullptr, * GAq = nullptr, * GFq = nullptr;
    float * MF = nullptr, * PF = nullptr, * GTf = nullptr, * GAf = nullptr, * GFf = nullptr, * PRE = nullptr;
    const float * msgq_dev[kCore] = {};   // per core index: query of its kind (host array of device pointers)
    int32_t * pos = nullptr, * RIDS = nullptr;
    int32_t * ms = nullptr;   // multi-sequence table (IKF_MS_T rows of 3): post mix / WO need it for T > 1
    const uint8_t ** GP = nullptr, ** DP = nullptr, ** GPf = nullptr, ** DPf = nullptr;
    void * ws = nullptr;
    size_t ws_bytes = 0;
    unsigned long long * ts = nullptr;   // kVisits * 4: start, end, wait1, wait2 (device clock ticks)
    unsigned long long * stg = nullptr;  // kVisits * kNStage: stage boundaries (device clock ticks)
    Pend pend;
    int mat_visit = -1;                  // visit whose output stream mat_ptr holds after the visit call
    float * mat_ptr = nullptr;
    bool mid_on = false;                 // check paths: capture the output of the visit flushed at a loop-pass start
    int mid_visit = -1;                  // visit index held in mid_host (set by run_visit, cleared by the caller)
    std::vector<float> mid_host;
    float * BSb[kAttnBlk] = {};         // attention-residual block history BS[0..nb) (copies of the visit inputs at pushes)
    int nb = 0;                         // engine nb: blocks in BS for the current pass
    unsigned long long * xph = nullptr;  // kNX * kPh * kMaxBlk: fused exchange phase stamps per block
    unsigned * sb = nullptr, * err = nullptr;
    ik_wire_unit * xs = nullptr;   // dev 0: S0 slots; dev 1: S1 (one slot, local)
    ik_wire_unit * xm = nullptr;   // dev 0: M1 slots (written by dev 1)
    ik_wire_unit * xr = nullptr;   // dev 1: R0 (one slot, local)
};

void build_card(Card & c, int dev, const Shard & sh, int T, int nkv_full, const Host & H, const HostCache (&hc)[2],
                const std::vector<int32_t> & pos, unsigned * sb, unsigned * err, ik_wire_unit * xs0, ik_wire_unit * xm1) {
    CHECK(hipSetDevice(dev));
    c.dev = dev;
    c.sh = sh;
    c.T = T;
    CHECK(hipStreamCreate(&c.st));
    c.sb = sb;
    c.err = err;
    const int nh = sh.nh, nkv = sh.nkv, nk = nkv * kHd, nsconv = 2 * nk + 2 * kD;
    const int ne = sh.e_hi - sh.e_lo;
    if (sh.f_n != kF) {
        // F-split slice of every expert (synthetic: timing and dev0 == dev1 replica identity, not equality with single)
        const int fc = sh.f_n;
        c.pgu = nvfp4r_packed_bytes(2 * fc, kD); c.pdn = nvfp4r_packed_bytes(kD, fc);
        c.pgu8 = ml8fp8m_packed_bytes(2 * fc, kD); c.pdn8 = ml8fp8m_packed_bytes(kD, fc);
        std::mt19937 frng(777 + dev);
        std::vector<uint8_t> g((size_t) ne * c.pgu, 0), d((size_t) ne * c.pdn, 0), g8((size_t) ne * c.pgu8, 0), d8((size_t) ne * c.pdn8, 0);
        // one random blob per tensor, copied to every expert slot (contents do not change the timing)
        fill_expert(g.data(), 2 * fc, kD, c.pgu, frng);
        fill_expert(d.data(), kD, fc, c.pdn, frng);
        fill_expert8(g8.data(), 2 * fc, kD, c.pgu8, frng);
        fill_expert8(d8.data(), kD, fc, c.pdn8, frng);
        for (int e = 1; e < ne; ++e) {
            memcpy(g.data() + (size_t) e * c.pgu, g.data(), c.pgu);
            memcpy(d.data() + (size_t) e * c.pdn, d.data(), c.pdn);
            memcpy(g8.data() + (size_t) e * c.pgu8, g8.data(), c.pgu8);
            memcpy(d8.data() + (size_t) e * c.pdn8, d8.data(), c.pdn8);
        }
        c.gu = dev_upload_raw(dev, g.data(), g.size());
        c.dn = dev_upload_raw(dev, d.data(), d.size());
        c.gu8 = dev_upload_raw(dev, g8.data(), g8.size());
        c.dn8 = dev_upload_raw(dev, d8.data(), d8.size());
    } else {
    c.gu = dev_upload_raw(dev, H.gate.data() + (size_t) sh.e_lo * kPgu, (size_t) ne * kPgu);
    c.dn = dev_upload_raw(dev, H.down.data() + (size_t) sh.e_lo * kPdn, (size_t) ne * kPdn);
    c.gu8 = dev_upload_raw(dev, H.gate8.data() + (size_t) sh.e_lo * kPgu8, (size_t) ne * kPgu8);
    c.dn8 = dev_upload_raw(dev, H.down8.data() + (size_t) sh.e_lo * kPdn8, (size_t) ne * kPdn8);
    }
    {
        std::vector<int32_t> ms((size_t) 3 * IKF_MS_T, 0);   // one sequence: seq 0, first index 0, length T
        for (int t = 0; t < T; ++t) {
            ms[2 * IKF_MS_T + t] = T;
        }
        c.ms = dev_upload(dev, ms);
    }
    c.gate = dev_upload(dev, H.gate_inp);
    c.zb = fbuf(dev, kNExp);
    c.lutk = dev_upload(dev, std::vector<uint8_t>(kLut, kLut + 16));
    c.lutv = dev_upload(dev, std::vector<uint8_t>(kLut, kLut + 16));

    for (int k = 0; k < 2; ++k) {
        const bool full = k == 1;
        const HostKind & h = H.kind[k];
        Kind & K = c.kind[k];
        K.cap = full ? nkv_full : kSwaKv;
        K.conv_bytes = (size_t) nsconv * (kNConv - 1) * sizeof(float);
        K.wq = dev_upload(dev, ml8_slice(h.wq, kNhead * kHd, kD, (size_t) sh.h0 * kHd, (size_t) nh * kHd, 0, kD));
        K.wg = dev_upload(dev, ml8_slice(h.wg, kNhead * kHd, kD, (size_t) sh.h0 * kHd, (size_t) nh * kHd, 0, kD));
        K.wk = dev_upload(dev, ml8_slice(h.wk, kNkv * kHd, kD, (size_t) sh.kv0 * kHd, (size_t) nk, 0, kD));
        K.wv = dev_upload(dev, ml8_slice(h.wv, kNkv * kHd, kD, (size_t) sh.kv0 * kHd, (size_t) nk, 0, kD));
        K.wrel = dev_upload(dev, ml8_slice(h.wrel, kNhead * kNRel, kD, (size_t) sh.h0 * kNRel, (size_t) nh * kNRel, 0, kD));
        K.wsink = dev_upload(dev, rows_of(h.wsink, kD, (size_t) sh.h0, (size_t) nh));
        K.wo = dev_upload(dev, ml8_slice(h.wo, kD, kNhead * kHd, 0, kD, (size_t) sh.h0 * kHd, (size_t) nh * kHd));
        if (full) {
            K.kcv = dev_upload(dev, ml8_slice(h.kcv, kNkv * kNConv, kD, (size_t) sh.kv0 * kNConv, (size_t) nkv * kNConv, 0, kD));
            K.vcv = dev_upload(dev, ml8_slice(h.vcv, kNkv * kNConv, kD, (size_t) sh.kv0 * kNConv, (size_t) nkv * kNConv, 0, kD));
        }
        K.kconvw = dev_upload(dev, rows_of(h.kconvw, kNConv, (size_t) sh.kv0 * kHd, (size_t) nk));
        K.vconvw = dev_upload(dev, rows_of(h.vconvw, kNConv, (size_t) sh.kv0 * kHd, (size_t) nk));
        K.qclip = dev_upload(dev, rows_of(h.qclip, kHd, (size_t) sh.h0, (size_t) nh));
        K.relclip = dev_upload(dev, rows_of(h.relclip, kNRel, (size_t) sh.h0, (size_t) nh));
        K.relbias = dev_upload(dev, h.relbias);
        K.pc_attn = dev_upload(dev, h.pc_attn);
        K.pc_ffn = dev_upload(dev, h.pc_ffn);
        K.n_attn = dev_upload(dev, h.n_attn);
        K.n_q = dev_upload(dev, h.n_q);
        K.n_k = dev_upload(dev, h.n_k);
        K.n_v = dev_upload(dev, h.n_v);
        K.n_ffn = dev_upload(dev, h.n_ffn);
        K.rq_attn = dev_upload(dev, h.rq_attn);
        K.rq_ffn = dev_upload(dev, h.rq_ffn);
        K.ctrl_down = dev_upload(dev, h.ctrl_down);
        K.ctrl_gain = dev_upload(dev, h.ctrl_gain);
        K.ctrl_forget = dev_upload(dev, h.ctrl_forget);
        K.msgq = dev_upload(dev, h.msgq);
    }
    // per-visit KV and conv state (one per visit slot, as the engine): the weights are the kind's
    {
        const std::vector<bool> vfull = visit_full_kinds();
        for (int v = 0; v < kVisits; ++v) {
            const int k = vfull[v] ? 1 : 0;
            Kind & V = c.vk[v];
            V = c.kind[k];
            V.cap = k ? nkv_full : kSwaKv;
            V.kc = dev_upload(dev, kv_slice(hc[k].k, V.cap, sh.kv0, nkv));
            V.vc = dev_upload(dev, kv_slice(hc[k].v, V.cap, sh.kv0, nkv));
            V.conv = (float *) dev_alloc(dev, V.conv_bytes);
        }
    }
    // core index c -> kind: physical layer 6 + c is full iff (6 + c) % 6 == 5
    for (int ci = 0; ci < kCore; ++ci) {
        c.msgq_dev[ci] = c.kind[(6 + ci) % 6 == 5 ? 1 : 0].msgq;
    }

    const size_t fD = (size_t) kTMax * kD;
    c.x[0] = fbuf(dev, fD);
    c.x[1] = fbuf(dev, fD);
    c.cur = c.x[0];
    c.PRE = fbuf(dev, fD);
    for (int i = 0; i < kAttnBlk; ++i) {
        c.BSb[i] = fbuf(dev, (size_t) kTMax * kD);
    }
    // q/k/v normed rows contiguous [3][T][D] (ikf_ctrl_blend3 writes them stacked)
    c.N0 = fbuf(dev, 3 * fD);
    c.N1 = c.N0 + (size_t) T * kD;
    c.N2 = c.N0 + (size_t) 2 * T * kD;
    c.MSG = fbuf(dev, (size_t) kCore * 4 * kTMax * kD);
    c.Mq = fbuf(dev, 3 * fD);
    c.PQ = fbuf(dev, (size_t) 3 * kTMax * 2 * kD);
    c.GTq = fbuf(dev, (size_t) 3 * kTMax * kRank);
    c.GAq = fbuf(dev, 3 * fD);
    c.GFq = fbuf(dev, 3 * fD);
    c.MF = fbuf(dev, fD);
    c.PF = fbuf(dev, (size_t) kTMax * 2 * kD);
    c.GTf = fbuf(dev, (size_t) kTMax * kRank);
    c.GAf = fbuf(dev, fD);
    c.GFf = fbuf(dev, fD);
    c.H = fbuf(dev, (size_t) kTMax * kTopK * kF);
    c.NF = fbuf(dev, fD);
    c.Y = fbuf(dev, fD);
    c.P = fbuf(dev, fD);
    c.WOf = fbuf(dev, fD);
    c.MOp = fbuf(dev, fD);
    c.MOf = fbuf(dev, fD);
    c.dA = fbuf(dev, fD);
    c.dB = fbuf(dev, fD);
    c.Qr = fbuf(dev, (size_t) kTMax * nh * kHd);
    c.Kr = fbuf(dev, (size_t) kTMax * nk);
    c.Vr = fbuf(dev, (size_t) kTMax * nk);
    c.Rr = fbuf(dev, (size_t) kTMax * nh * kNRel);
    c.SK = fbuf(dev, (size_t) kTMax * nh);
    c.G = fbuf(dev, (size_t) kTMax * nh * kHd);
    c.KDy = fbuf(dev, (size_t) kTMax * nkv * kNConv);
    c.VDy = fbuf(dev, (size_t) kTMax * nkv * kNConv);
    c.Qo = fbuf(dev, (size_t) kTMax * nh * kHd);
    c.Ro = fbuf(dev, (size_t) kTMax * nh * kNRel);
    c.ATT = fbuf(dev, (size_t) kTMax * nh * kHd);
    c.kvtmp = fbuf(dev, (size_t) kTMax * 2 * nk);
    c.RL = fbuf(dev, (size_t) kTMax * kNExp);
    c.W = fbuf(dev, (size_t) kTMax * kTopK);
    c.Wf = fbuf(dev, (size_t) kTMax * kTopK);
    c.RIDS = (int32_t *) dev_alloc(dev, (size_t) kTMax * kTopK * sizeof(int32_t));
    c.GP = (const uint8_t **) dev_alloc(dev, (size_t) kTMax * kTopK * sizeof(void *));
    c.DP = (const uint8_t **) dev_alloc(dev, (size_t) kTMax * kTopK * sizeof(void *));
    c.GPf = (const uint8_t **) dev_alloc(dev, (size_t) kTMax * kTopK * sizeof(void *));
    c.DPf = (const uint8_t **) dev_alloc(dev, (size_t) kTMax * kTopK * sizeof(void *));
    c.pos = dev_upload(dev, pos);
    c.ws_bytes = std::max(ikf_attn_ws_bytes(T, nh, kHd, kSwaKv), ikf_attn_ws_bytes(T, nh, kHd, nkv_full));
    c.ws = dev_alloc(dev, c.ws_bytes);
    c.ts = (unsigned long long *) dev_alloc(dev, (size_t) kVisits * 4 * sizeof(unsigned long long));
    c.stg = (unsigned long long *) dev_alloc(dev, (size_t) kVisits * kNStage * sizeof(unsigned long long));
    c.xph = (unsigned long long *) dev_alloc(dev, (size_t) kNX * kPh * kMaxBlk * sizeof(unsigned long long));
    if (dev == 0) {
        c.xs = xs0;
        c.xm = xm1;
    } else {
        c.xs = (ik_wire_unit *) dev_alloc(dev, (size_t) kSlotUnits * sizeof(ik_wire_unit));
        c.xr = (ik_wire_unit *) dev_alloc(dev, (size_t) kSlotUnits * sizeof(ik_wire_unit));
    }
}

ikf_seg mkseg8(const uint8_t * W, int rows, int K, const float * x, int x_ld, float * y, int y_ld) {
    ikf_seg s{};
    s.W = W;
    s.wtype = IKF_W_ML8;
    s.rows = rows;
    s.K = K;
    s.x = x;
    s.x_ld = x_ld;
    s.y = y;
    s.y_ld = y_ld;
    s.accumulate = 0;
    return s;
}

ikf_seg mkseg(const uint16_t * W, int rows, int K, const float * x, int x_ld, float * y, int y_ld) {
    ikf_seg s{};
    s.W = W;
    s.wtype = IKF_W_BF16;
    s.rows = rows;
    s.K = K;
    s.x = x;
    s.x_ld = x_ld;
    s.y = y;
    s.y_ld = y_ld;
    s.accumulate = 0;
    return s;
}

// unit count of one token row on the selected wire
int wire_units() {
    return g_wire ? kD / 3 : kUnits;
}

// decode of units `in` (T rows) to f32 rows `out` on the card's stream
void launch_decode(const Card & c, const ik_wire_unit * in, float * out) {
    if (g_wire) {
        KLAUNCH(xl_decode_f32_kernel, dim3(c.T), dim3(256), 0, c.st, in, out);
    } else {
        KLAUNCH(xl_decode_kernel, dim3(c.T), dim3(32), 0, c.st, in, out);
    }
}

// Exchange of partial P (T rows) between the cards; out = dec(dev 0 partial) + dec(dev 1 partial).
void exchange(Card & c, const Card & o, int e, const float * P, float * out, unsigned long long * wait) {
    const int T = c.T;
    if (g_xchg == 1) {
        const size_t slot = (size_t) e * kSlotUnits;
        unsigned long long * xph = c.xph + (size_t) e * kPh * kMaxBlk;
        if (c.dev == 0) {
            KLAUNCH(xl_xchg0_kernel, dim3(g_xblocks), dim3(256), 0, c.st, P, c.xs + slot,
                    (const ik_wire_unit *) (c.xm + slot), c.dA, c.dB, out, T, c.sb, (unsigned) e, c.err, wait, xph);
        } else {
            KLAUNCH(xl_xchg1_kernel, dim3(g_xblocks), dim3(256), 0, c.st, P, c.xs, o.xm + slot,
                    (const ik_wire_unit *) (o.xs + slot), c.xr, c.dA, c.dB, out, T, c.sb, (unsigned) e, c.err, wait, xph,
                    g_pull);
        }
        return;
    }
    const int n = T * wire_units();
    const size_t slot = (size_t) e * kSlotUnits;
    if (c.dev == 0) {
        if (g_wire) {
            KLAUNCH(xl_encode_f32_kernel, dim3(T), dim3(256), 0, c.st, P, c.xs + slot, c.sb, (unsigned) e);
        } else {
            KLAUNCH(xl_encode_kernel, dim3(T), dim3(32), 0, c.st, P, c.xs + slot, c.sb, (unsigned) e);
        }
        KLAUNCH(xl_poll_kernel, dim3(1), dim3(1024), 0, c.st, (const ik_wire_v4u *) (c.xm + slot),
                (ik_wire_v4u *) nullptr, (unsigned) n, c.sb, (unsigned) e, c.err, kErrLocal, wait);
        launch_decode(c, c.xs + slot, c.dA);
        launch_decode(c, c.xm + slot, c.dB);
    } else {
        if (g_wire) {
            KLAUNCH(xl_encode_f32_kernel, dim3(T), dim3(256), 0, c.st, P, c.xs, c.sb, (unsigned) e);
        } else {
            KLAUNCH(xl_encode_kernel, dim3(T), dim3(32), 0, c.st, P, c.xs, c.sb, (unsigned) e);
        }
        KLAUNCH(xl_push_kernel, dim3((n + 255) / 256), dim3(256), 0, c.st, (const ik_wire_v4u *) c.xs,
                (ik_wire_v4u *) (o.xm + slot), n);
        KLAUNCH(xl_poll_kernel, dim3(1), dim3(1024), 0, c.st, (const ik_wire_v4u *) (o.xs + slot),
                (ik_wire_v4u *) c.xr, (unsigned) n, c.sb, (unsigned) e, c.err, kErrRemote, wait);
        launch_decode(c, c.xr, c.dA);
        launch_decode(c, c.xs, c.dB);
    }
    KLAUNCH(xl_sum_kernel, dim3((T * kD + 255) / 256), dim3(256), 0, c.st, c.dA, c.dB, out, T * kD);
}

// Prints the inputs of the split entry points' guards (ik-attn.cu ikf_xs_args_ok / ikf_xs_geom) and exits.
[[noreturn]] void split_fail(const char * what, const ikf_attn_args & aa, int T, int cap, int ns, int kps) {
    fprintf(stderr,
            "%s failed: T=%d cap=%d is_swa=%d window=%d extent=%d n_head=%d n_head_kv=%d (GQA*kv must equal n_head: %s) "
            "hd=%d n_rel=%d kv_fmt=%d kv_sc=%d kv_hpb=%d kv_split_mult=%d ws=%p ws_bytes=%zu ws_needed=%zu "
            "plan ns=%d kps=%d (ns <= 256 and <= ns_ws required; s_hi=ns)\n",
            what, T, cap, aa.is_swa, aa.window, aa.extent, aa.n_head, aa.n_head_kv,
            aa.n_head == 3 * aa.n_head_kv ? "yes" : "NO", aa.hd, aa.n_rel, aa.kv_fmt, aa.kv_sc, aa.kv_hpb,
            aa.kv_split_mult, aa.ws, aa.ws_bytes, ikf_attn_ws_bytes(T, aa.n_head, aa.hd, cap), ns, kps);
    fprintf(stderr, "  guards not printed: multi/ms/prep, rfp_rec_active(), ikf_t1_v2() (ik-attn.cu ikf_xs_args_ok)\n");
    exit(1);
}

// Split attention for T tokens. The xs entry points take T <= 4 (ik-attn.cu xs args), so the batch runs in chunks of 4
// tokens: q / r / sink / gate / out / pos offset per chunk, the same ws for every chunk (stream order serialises them).
void split_attn(Card & c, const ikf_attn_args & aa, int T, int cap) {
    const int nh = aa.n_head;
    for (int t0 = 0; t0 < T; t0 += 4) {
        const int tc = std::min(4, T - t0);
        ikf_attn_args a = aa;
        a.q = aa.q + (size_t) t0 * nh * kHd;
        a.r = aa.r + (size_t) t0 * nh * kNRel;
        a.sink = aa.sink + (size_t) t0 * nh;
        a.gate = aa.gate + (size_t) t0 * nh * kHd;
        a.out = aa.out + (size_t) t0 * nh * kHd;
        a.pos = aa.pos + t0;
        int nsplit = 0, kps = 0;
        OK(ikf_attn_split_plan_xs(&a, tc, cap, &nsplit, &kps));
        if (!ikf_attn_splits(&a, tc, cap, 0, nsplit, c.st)) {
            split_fail("ikf_attn_splits", a, tc, cap, nsplit, kps);
        }
        if (!ikf_attn_combine_only(&a, tc, cap, c.st)) {
            split_fail("ikf_attn_combine_only", a, tc, cap, nsplit, kps);
        }
    }
}

// stage boundary stamp (device clock) of visit v, stage s
void stage_stamp(Card & c, int v, int s) {
    if (g_stages) {
        hipLaunchKernelGGL(xl_stamp_kernel, dim3(1), dim3(1), 0, c.st, c.stg + v * kNStage + s);
    }
    g_cur_seg[c.dev] = s + 1;
}


// One layer visit on card c (o = the other card). Input c.cur, output the other x buffer; c.cur advances.
void run_visit_unfused(Card & c, const Card & o, Mode mode, int v, bool full) {
    CHECK(hipSetDevice(c.dev));
    g_dev_now = c.dev;
    g_cur_seg[c.dev] = 0;
    Kind & K = c.vk[v];
    const bool swa = !full;
    const int T = c.T, nh = c.sh.nh, nkv = c.sh.nkv, nk = nkv * kHd, nsconv = 2 * nk + 2 * kD;
    const int nq = swa ? 1 : 3;
    const hipStream_t st = c.st;
    unsigned long long * ts = c.ts + 4 * v;
    if (g_stages) {
        hipLaunchKernelGGL(xl_stamp_kernel, dim3(1), dim3(1), 0, st, ts);
    }
    stage_stamp(c, v, 0);

    // loop pass start (visits 18, 30): loop messages from the bank (previous pass output), then the stream restarts
    // from PRE (engine enqueue_layers: "every pass restarts from it")
    const bool msg_visit = v >= kMsgFirst && v < kMsgEnd;
    if (v == kMsgFirst || v == kMsgFirst + kCore) {
        const float * bank[1] = { c.cur };
        OK(ikf_loop_messages(bank, 1, c.msgq_dev, kCore, c.MSG, T, kD, st));
        c.cur = c.PRE;
    }
    float * X = c.cur;
    float * Z = X == c.x[0] ? c.x[1] : c.x[0];
    c.cur = Z;

    // attention block input: plain mix + norm, or (loop passes) the q/k/v controllers of this core layer
    const int core = msg_visit ? (v - kMsgFirst) % kCore : -1;
    const float * msg = msg_visit ? c.MSG + (size_t) core * 4 * T * kD : nullptr;
    if (!msg_visit) {
        const float * states[1] = { X };
        float * nrm[3] = { c.N0, c.N1, c.N2 };
        const float * nw[3] = { swa ? K.n_attn : K.n_q, K.n_k, K.n_v };
        OK(ikf_mix_rms(states, 1, K.rq_attn, nq, nullptr, nrm, nw, kEps, T, kD, st));
    } else {
        const float * states[1] = { X };
        float * mixed[3] = { c.Mq, c.Mq + (size_t) T * kD, c.Mq + (size_t) 2 * T * kD };
        OK(ikf_mix_pair(states, 1, K.rq_attn, 3, msg, mixed, c.PQ, T, kD, st));
        // controllers j = 0..2 (engine control_qkv): down (rank x 2D), then gain / forget (D x rank), stacked
        ikf_seg s1[3];
        for (int j = 0; j < 3; ++j) {
            s1[j] = mkseg8(K.ctrl_down + (size_t) j * ml8_bytes(kRank, 2 * kD), kRank, 2 * kD, c.PQ + (size_t) 2 * j * T * kD, 2 * kD,
                          c.GTq + (size_t) j * T * kRank, kRank);
        }
        OK(ikf_gemv_multi(s1, 3, T, st));
        ikf_seg s2[6];
        for (int j = 0; j < 3; ++j) {
            s2[2 * j] = mkseg8(K.ctrl_gain + (size_t) j * ml8_bytes(kD, kRank), kD, kRank, c.GTq + (size_t) j * T * kRank, kRank,
                              c.GAq + (size_t) j * T * kD, kD);
            s2[2 * j + 1] = mkseg8(K.ctrl_forget + (size_t) j * ml8_bytes(kD, kRank), kD, kRank, c.GTq + (size_t) j * T * kRank, kRank,
                                  c.GFq + (size_t) j * T * kD, kD);
        }
        OK(ikf_gemv_multi(s2, 6, T, st));
        if (swa) {
            OK(ikf_ctrl_blend(c.Mq, msg, c.GAq, c.GFq, nullptr, K.n_attn, c.N0, kEps, 3 * T, kD, st));
        } else {
            const float * nw3[3] = { K.n_q, K.n_k, K.n_v };
            OK(ikf_ctrl_blend3(c.Mq, msg, c.GAq, c.GFq, nullptr, nw3, c.N0, kEps, T, kD, st));
        }
    }

    stage_stamp(c, v, 1);
    // projections of this card's heads (SWA without messages shares one normed input)
    const bool shared = swa && !msg_visit;
    const float * in1 = shared ? c.N0 : c.N1, * in2 = shared ? c.N0 : c.N2;
    ikf_seg sg[8];
    int ns = 0;
    sg[ns++] = mkseg8(K.wq, nh * kHd, kD, c.N0, kD, c.Qr, nh * kHd);
    sg[ns++] = mkseg8(K.wrel, nh * kNRel, kD, c.N0, kD, c.Rr, nh * kNRel);
    sg[ns++] = mkseg(K.wsink, nh, kD, c.N0, kD, c.SK, nh);
    sg[ns++] = mkseg8(K.wg, nh * kHd, kD, c.N0, kD, c.G, nh * kHd);
    sg[ns++] = mkseg8(K.wk, nk, kD, in1, kD, c.Kr, nk);
    sg[ns++] = mkseg8(K.wv, nk, kD, in2, kD, c.Vr, nk);
    if (full) {
        sg[ns++] = mkseg8(K.kcv, nkv * kNConv, kD, in1, kD, c.KDy, nkv * kNConv);
        sg[ns++] = mkseg8(K.vcv, nkv * kNConv, kD, in2, kD, c.VDy, nkv * kNConv);
    }
    OK(ikf_gemv_multi(sg, ns, T, st));
    stage_stamp(c, v, 2);

    // K/V conv, clips, KV quantize into this card's cache rows
    ikf_attn_prep_args pa{};
    pa.q = c.Qr;
    pa.k = c.Kr;
    pa.v = c.Vr;
    pa.r = c.Rr;
    pa.kdyn = full ? c.KDy : nullptr;
    pa.vdyn = full ? c.VDy : nullptr;
    pa.k_conv_w = K.kconvw;
    pa.v_conv_w = K.vconvw;
    pa.q_clip_w = K.qclip;
    pa.rel_clip_w = K.relclip;
    pa.conv_state = K.conv;
    pa.k_cache = K.kc;
    pa.v_cache = K.vc;
    pa.cap = K.cap;
    pa.is_swa = swa ? 1 : 0;
    pa.kv_fmt = IKF_KV_ML8_4;
    pa.k_lut = c.lutk;
    pa.v_lut = c.lutv;
    pa.kv_tmp = c.kvtmp;
    pa.pos = c.pos;
    pa.q_out = c.Qo;
    pa.r_out = c.Ro;
    pa.n_head = nh;
    pa.n_head_kv = nkv;
    pa.hd = kHd;
    pa.n_rel = kNRel;
    pa.L = kNConv;
    pa.qk_clip = kQkClip;
    pa.rel_clip = kRelClip;
    pa.eps_rms = kEps;
    pa.log_scale_alpha = kLogAlpha;
    pa.log_scale_floor = kLogFloor;
    pa.kv_rot = 0;
    pa.kv_sc = kKvSc;
    OK(ikf_attn_prep(&pa, T, st));
    stage_stamp(c, v, 3);

    // attention over this card's heads and its KV slab
    ikf_attn_args aa{};
    aa.q = c.Qo;
    aa.r = c.Ro;
    aa.sink = c.SK;
    aa.gate = c.G;
    aa.rel_bias = K.relbias;
    aa.k_cache = K.kc;
    aa.v_cache = K.vc;
    aa.cap = K.cap;
    aa.is_swa = swa ? 1 : 0;
    aa.window = swa ? kWin : K.cap;
    aa.extent = kExtent;
    aa.kv_fmt = IKF_KV_ML8_4;
    aa.k_lut = c.lutk;
    aa.v_lut = c.lutv;
    aa.pos = c.pos;
    aa.out = c.ATT;
    aa.n_head = nh;
    aa.n_head_kv = nkv;
    aa.hd = kHd;
    aa.n_rel = kNRel;
    aa.scale = 1.0f / std::sqrt((float) kHd);
    aa.ws = c.ws;
    aa.ws_bytes = c.ws_bytes;
    aa.kv_sc = kKvSc;
    aa.seg_all = 1;   // IKF_ATT_FUSE=1 (config of record): every segment has GQA * len <= 16 at T <= 4
    if (mode == Mode::kSingle) {
        OK(ikf_attn(&aa, T, K.cap, st));
    } else {
        // the xs plan applies the SWA n_eff (window + T - 1); ikf_attn_splits rejects s_hi above that count, so
        // ikf_attn_split_plan (full-attention plan, cap keys) is wrong for SWA visits (ik-attn.cu:878-887, 947-960)
        split_attn(c, aa, T, K.cap);
    }

    stage_stamp(c, v, 4);
    // WO column slice of this card's heads -> partial
    ikf_seg wo = mkseg8(K.wo, kD, nh * kHd, c.ATT, nh * kHd, c.P, kD);
    OK(ikf_gemv_multi(&wo, 1, T, st));
    stage_stamp(c, v, 5);
    const float * attn = c.P;
    if (mode == Mode::kSplit) {
        exchange(c, o, 2 * v, c.P, c.WOf, ts + 2);
        attn = c.WOf;
    }
    stage_stamp(c, v, 6);
    OK(ikf_post_conv(attn, K.pc_attn, K.conv, 2 * nk, nsconv, kNConv, X, c.Y, T, kD, st));
    stage_stamp(c, v, 7);

    // FFN input mix, router (both cards), expert filter, experts of this card
    if (!msg_visit) {
        const float * ys[1] = { c.Y };
        float * nfo[1] = { c.NF };
        const float * nfw[1] = { K.n_ffn };
        OK(ikf_mix_rms(ys, 1, K.rq_ffn, 1, nullptr, nfo, nfw, kEps, T, kD, st));
    } else {
        // ffn controller (engine control(), controller j = 3) on the post-conv residual
        const float * fmsg = msg + (size_t) 3 * T * kD;
        const float * ys[1] = { c.Y };
        float * fm[1] = { c.MF };
        OK(ikf_mix_pair(ys, 1, K.rq_ffn, 1, fmsg, fm, c.PF, T, kD, st));
        ikf_seg fd = mkseg8(K.ctrl_down + (size_t) 3 * ml8_bytes(kRank, 2 * kD), kRank, 2 * kD, c.PF, 2 * kD, c.GTf, kRank);
        OK(ikf_gemv_multi(&fd, 1, T, st));
        ikf_seg fg[2] = {
            mkseg8(K.ctrl_gain + (size_t) 3 * ml8_bytes(kD, kRank), kD, kRank, c.GTf, kRank, c.GAf, kD),
            mkseg8(K.ctrl_forget + (size_t) 3 * ml8_bytes(kD, kRank), kD, kRank, c.GTf, kRank, c.GFf, kD),
        };
        OK(ikf_gemv_multi(fg, 2, T, st));
        OK(ikf_ctrl_blend(c.MF, fmsg, c.GAf, c.GFf, nullptr, K.n_ffn, c.NF, kEps, T, kD, st));
    }
    stage_stamp(c, v, 8);
    const bool ml8e = visit_ml8(v);
    const uint8_t * gbase = ml8e ? c.gu8 : c.gu, * dbase = ml8e ? c.dn8 : c.dn;
    const size_t gst = ml8e ? c.pgu8 : c.pgu, dst = ml8e ? c.pdn8 : c.pdn;
    const int etype = ml8e ? IKF_E_ML8FP8 : IKF_E_NVFP4W;
    OK(ikf_router(c.NF, c.gate, c.RL, c.zb, kNExp, kTopK, kWScale, c.RIDS, c.W, gbase, (int64_t) gst, dbase,
                  (int64_t) dst, c.GP, c.DP, T, kD, st));
    stage_stamp(c, v, 9);
    // single: the router's tables and weights directly (engine); split: owned-expert filter (zero weight on redirects)
    const uint8_t ** gpu = c.GP, ** dpu = c.DP;
    float * wu = c.W;
    if (mode != Mode::kSingle && c.sh.f_n == kF) {
        KLAUNCH(xl_filter_kernel, dim3(1), dim3(kNExp), 0, st, c.RIDS, c.W, T, c.sh.e_lo, c.sh.e_hi, gbase, dbase, c.GPf,
                c.DPf, c.Wf, gst, dst);
        gpu = c.GPf;
        dpu = c.DPf;
        wu = c.Wf;
    }
    stage_stamp(c, v, 10);
    // engine dispatch (llama-inkling-fast.cpp:1661-1696): T >= IKF_MOE_WMMA_T -> ikf_moe_wmma (rfp variant 3 under
    // IKF_MOE_V2 + IKF_MOE_FP4LUT), else ikf_moe_gate_up + ikf_moe_down. Expert subsets: filtered tables, weight 0.
    if (g_moe_wmma_t > 0 && T >= g_moe_wmma_t) {
        OK(ikf_moe_wmma(etype, gpu, dpu, c.NF, wu, kTopK, kD, c.sh.f_n, kSituBeta, kSituLb, c.MOp, 0, T, st));
    } else {
        OK(ikf_moe_gate_up(etype, gpu, c.NF, wu, kTopK, kD, c.sh.f_n, kSituBeta, kSituLb, c.H, T, st));
        OK(ikf_moe_down(etype, dpu, c.H, kTopK, c.sh.f_n, kD, c.MOp, 0, T, st));
    }
    stage_stamp(c, v, 11);
    const float * moe = c.MOp;
    if (mode == Mode::kSplit) {
        exchange(c, o, 2 * v + 1, c.MOp, c.MOf, ts + 3);
        moe = c.MOf;
    }
    stage_stamp(c, v, 12);
    OK(ikf_post_conv(moe, K.pc_ffn, K.conv, 2 * nk + kD, nsconv, kNConv, c.Y, Z, T, kD, st));
    stage_stamp(c, v, 13);
    c.mat_visit = v;
    c.mat_ptr = Z;
    if (v == 5) {
        // last prelude visit also writes PRE (engine: the pass restart point)
        CHECK(hipMemcpyAsync(c.PRE, Z, (size_t) T * kD * sizeof(float), hipMemcpyDeviceToDevice, st));
    }
    if (g_stages) {
        hipLaunchKernelGGL(xl_stamp_kernel, dim3(1), dim3(1), 0, st, ts + 1);
    }
}


// ---- fused path (engine layer(), f1 branches; config of record: T32_FIRST, WO_PMA, FOLD_COMBINE, ROUTER_FAST, ATT_FUSE) ----

// Controllers q/k/v on a loop visit: pair rows are already in PQ (post mix or mix_pair), mixed rows in Mq.
void ctrl_qkv_gemv(Card & c, const Kind & K, bool swa, const float * msg) {
    const int T = c.T;
    ikf_seg s1[3];
    for (int j = 0; j < 3; ++j) {
        s1[j] = mkseg8(K.ctrl_down + (size_t) j * ml8_bytes(kRank, 2 * kD), kRank, 2 * kD, c.PQ + (size_t) 2 * j * T * kD, 2 * kD,
                      c.GTq + (size_t) j * T * kRank, kRank);
    }
    OK(ikf_gemv_multi(s1, 3, T, c.st));
    ikf_seg s2[6];
    for (int j = 0; j < 3; ++j) {
        s2[2 * j] = mkseg8(K.ctrl_gain + (size_t) j * ml8_bytes(kD, kRank), kD, kRank, c.GTq + (size_t) j * T * kRank, kRank,
                          c.GAq + (size_t) j * T * kD, kD);
        s2[2 * j + 1] = mkseg8(K.ctrl_forget + (size_t) j * ml8_bytes(kD, kRank), kD, kRank, c.GTq + (size_t) j * T * kRank, kRank,
                              c.GFq + (size_t) j * T * kD, kD);
    }
    OK(ikf_gemv_multi(s2, 6, T, c.st));
    if (swa) {
        OK(ikf_ctrl_blend(c.Mq, msg, c.GAq, c.GFq, nullptr, K.n_attn, c.N0, kEps, 3 * T, kD, c.st));
    } else {
        const float * nw3[3] = { K.n_q, K.n_k, K.n_v };
        OK(ikf_ctrl_blend3(c.Mq, msg, c.GAq, c.GFq, nullptr, nw3, c.N0, kEps, T, kD, c.st));
    }
}

// FFN controller on a loop visit: pair rows in PF (wo_post_mix / post_mix), mixed rows in MF -> NF.
void ctrl_ffn_gemv(Card & c, const Kind & K, const float * fmsg) {
    const int T = c.T;
    ikf_seg fd = mkseg8(K.ctrl_down + (size_t) 3 * ml8_bytes(kRank, 2 * kD), kRank, 2 * kD, c.PF, 2 * kD, c.GTf, kRank);
    OK(ikf_gemv_multi(&fd, 1, T, c.st));
    ikf_seg fg[2] = {
        mkseg8(K.ctrl_gain + (size_t) 3 * ml8_bytes(kD, kRank), kD, kRank, c.GTf, kRank, c.GAf, kD),
        mkseg8(K.ctrl_forget + (size_t) 3 * ml8_bytes(kD, kRank), kD, kRank, c.GTf, kRank, c.GFf, kD),
    };
    OK(ikf_gemv_multi(fg, 2, T, c.st));
    OK(ikf_ctrl_blend(c.MF, fmsg, c.GAf, c.GFf, nullptr, K.n_ffn, c.NF, kEps, T, kD, c.st));
}

// Consumes the pending FFN post conv (ikf_post_mix: post conv + mix, writes the pending output as states[last]).
// Without a pending conv: the plain mix (mix_pair with msg, else mix_rms).
void mix_consume(Card & c, const float * const * states, int ns, const float * query, int nq, const float * msg,
                 float * const * mixed, float * pair, float * const * normed, const float * const * norms) {
    if (c.pend.on) {
        OK(ikf_post_mix_ms(c.pend.x, c.pend.w, c.pend.st, c.pend.ch_off, c.pend.nch, kNConv, c.pend.res, c.pend.out, nullptr,
                        states, ns, query, nq, msg, mixed, normed, norms, pair, kEps, c.ms, (size_t) c.pend.nch * (kNConv - 1),
                        c.T, kD, c.st));
        c.pend.on = false;
        c.pend.fold = false;   // the post mix took the deferred combine
    } else if (msg) {
        OK(ikf_mix_pair(states, ns, query, nq, msg, mixed, pair, c.T, kD, c.st));
    } else {
        OK(ikf_mix_rms(states, ns, query, nq, nullptr, normed, norms, kEps, c.T, kD, c.st));
    }
}

// Runs the pending FFN post conv on its own (pass restart, head, checks). Pending combine first when folded.
void flush_pend(Card & c) {
    if (!c.pend.on) {
        return;
    }
    CHECK(hipSetDevice(c.dev));
    g_dev_now = c.dev;
    if (c.pend.fold) {
        OK(rfp_moe_flush_combine());
        c.pend.fold = false;
    }
    OK(ikf_post_conv_ms(c.pend.x, c.pend.w, c.pend.st, c.pend.ch_off, c.pend.nch, kNConv, c.pend.res, c.pend.out, c.ms,
                        (size_t) c.pend.nch * (kNConv - 1), c.T, kD,
                     c.st));
    c.pend.on = false;
}

// One visit, engine fused order (see report: kernel list per visit). Output stream stays pending in c.cur.
void run_visit_fused(Card & c, const Card & o, Mode mode, int v, bool full) {
    CHECK(hipSetDevice(c.dev));
    g_dev_now = c.dev;
    g_cur_seg[c.dev] = 0;
    Kind & K = c.vk[v];
    const bool swa = !full;
    const int T = c.T, nh = c.sh.nh, nkv = c.sh.nkv, nk = nkv * kHd, nsconv = 2 * nk + 2 * kD;
    const int nq = swa ? 1 : 3;
    const hipStream_t st = c.st;
    const bool single = mode == Mode::kSingle;
    unsigned long long * ts = c.ts + 4 * v;
    if (g_stages) {
        hipLaunchKernelGGL(xl_stamp_kernel, dim3(1), dim3(1), 0, st, ts);
    }
    stage_stamp(c, v, 0);
    c.mat_visit = -1;
    c.mat_ptr = nullptr;

    // loop pass start: the previous pass output is materialised, the bank is that output, the stream restarts at PRE
    const bool msg_visit = v >= kMsgFirst && v < kMsgEnd;
    if (v == kMsgFirst || v == kMsgFirst + kCore) {
        const bool had_pend = c.pend.on;
        flush_pend(c);
        if (had_pend && c.mid_on) {
            // the flushed output of visit v-1 is only valid until this visit writes its buffer: copy it now
            CHECK(hipStreamSynchronize(st));
            c.mid_visit = v - 1;
            c.mid_host.assign((size_t) T * kD, 0.0f);
            CHECK(hipMemcpy(c.mid_host.data(), c.pend.out, c.mid_host.size() * sizeof(float), hipMemcpyDeviceToHost));
        }
        const float * bank[1] = { c.cur };
        OK(ikf_loop_messages(bank, 1, c.msgq_dev, kCore, c.MSG, T, kD, st));
        c.cur = c.PRE;
    }
    float * X = c.cur;
    float * Z = v == 5 ? c.PRE : (X == c.x[0] ? c.x[1] : c.x[0]);
    const int core = msg_visit ? (v - kMsgFirst) % kCore : -1;
    const float * msg = msg_visit ? c.MSG + (size_t) core * 4 * T * kD : nullptr;

    // 1: consume the previous visit's pending post conv + the attention-input mix (q/k/v rows or shared N0)
    if (c.pend.on) {
        c.mat_visit = v - 1;   // this consume writes the previous visit's output stream
        c.mat_ptr = c.pend.out;
    }
    {
        const float * states[1] = { X };
        if (!msg_visit) {
            float * nrm[3] = { c.N0, c.N1, c.N2 };
            const float * nw[3] = { swa ? K.n_attn : K.n_q, K.n_k, K.n_v };
            mix_consume(c, states, 1, K.rq_attn, nq, nullptr, nullptr, nullptr, nrm, nw);
        } else {
            float * mixed[3] = { c.Mq, c.Mq + (size_t) T * kD, c.Mq + (size_t) 2 * T * kD };
            mix_consume(c, states, 1, K.rq_attn, 3, msg, mixed, c.PQ, nullptr, nullptr);
            ctrl_qkv_gemv(c, K, swa, msg);
        }
    }
    stage_stamp(c, v, 1);

    // 2..4: projections, KV prep, attention (same calls as the unfused path)
    // projections of this card's heads (SWA without messages shares one normed input)
    const bool shared = swa && !msg_visit;
    const float * in1 = shared ? c.N0 : c.N1, * in2 = shared ? c.N0 : c.N2;
    ikf_seg sg[8];
    int ns = 0;
    sg[ns++] = mkseg8(K.wq, nh * kHd, kD, c.N0, kD, c.Qr, nh * kHd);
    sg[ns++] = mkseg8(K.wrel, nh * kNRel, kD, c.N0, kD, c.Rr, nh * kNRel);
    sg[ns++] = mkseg(K.wsink, nh, kD, c.N0, kD, c.SK, nh);
    sg[ns++] = mkseg8(K.wg, nh * kHd, kD, c.N0, kD, c.G, nh * kHd);
    sg[ns++] = mkseg8(K.wk, nk, kD, in1, kD, c.Kr, nk);
    sg[ns++] = mkseg8(K.wv, nk, kD, in2, kD, c.Vr, nk);
    if (full) {
        sg[ns++] = mkseg8(K.kcv, nkv * kNConv, kD, in1, kD, c.KDy, nkv * kNConv);
        sg[ns++] = mkseg8(K.vcv, nkv * kNConv, kD, in2, kD, c.VDy, nkv * kNConv);
    }
    OK(ikf_gemv_multi(sg, ns, T, st));
    stage_stamp(c, v, 2);

    // K/V conv, clips, KV quantize into this card's cache rows
    ikf_attn_prep_args pa{};
    pa.q = c.Qr;
    pa.k = c.Kr;
    pa.v = c.Vr;
    pa.r = c.Rr;
    pa.kdyn = full ? c.KDy : nullptr;
    pa.vdyn = full ? c.VDy : nullptr;
    pa.k_conv_w = K.kconvw;
    pa.v_conv_w = K.vconvw;
    pa.q_clip_w = K.qclip;
    pa.rel_clip_w = K.relclip;
    pa.conv_state = K.conv;
    pa.k_cache = K.kc;
    pa.v_cache = K.vc;
    pa.cap = K.cap;
    pa.is_swa = swa ? 1 : 0;
    pa.kv_fmt = IKF_KV_ML8_4;
    pa.k_lut = c.lutk;
    pa.v_lut = c.lutv;
    pa.kv_tmp = c.kvtmp;
    pa.pos = c.pos;
    pa.q_out = c.Qo;
    pa.r_out = c.Ro;
    pa.n_head = nh;
    pa.n_head_kv = nkv;
    pa.hd = kHd;
    pa.n_rel = kNRel;
    pa.L = kNConv;
    pa.qk_clip = kQkClip;
    pa.rel_clip = kRelClip;
    pa.eps_rms = kEps;
    pa.log_scale_alpha = kLogAlpha;
    pa.log_scale_floor = kLogFloor;
    pa.kv_rot = 0;
    pa.kv_sc = kKvSc;
    OK(ikf_attn_prep(&pa, T, st));
    stage_stamp(c, v, 3);

    // attention over this card's heads and its KV slab
    ikf_attn_args aa{};
    aa.q = c.Qo;
    aa.r = c.Ro;
    aa.sink = c.SK;
    aa.gate = c.G;
    aa.rel_bias = K.relbias;
    aa.k_cache = K.kc;
    aa.v_cache = K.vc;
    aa.cap = K.cap;
    aa.is_swa = swa ? 1 : 0;
    aa.window = swa ? kWin : K.cap;
    aa.extent = kExtent;
    aa.kv_fmt = IKF_KV_ML8_4;
    aa.k_lut = c.lutk;
    aa.v_lut = c.lutv;
    aa.pos = c.pos;
    aa.out = c.ATT;
    aa.n_head = nh;
    aa.n_head_kv = nkv;
    aa.hd = kHd;
    aa.n_rel = kNRel;
    aa.scale = 1.0f / std::sqrt((float) kHd);
    aa.ws = c.ws;
    aa.ws_bytes = c.ws_bytes;
    aa.kv_sc = kKvSc;
    aa.seg_all = 1;   // IKF_ATT_FUSE=1 (config of record): every segment has GQA * len <= 16 at T <= 4
    if (mode == Mode::kSingle) {
        OK(ikf_attn(&aa, T, K.cap, st));
    } else {
        // the xs plan applies the SWA n_eff (window + T - 1); ikf_attn_splits rejects s_hi above that count, so
        // ikf_attn_split_plan (full-attention plan, cap keys) is wrong for SWA visits (ik-attn.cu:878-887, 947-960)
        split_attn(c, aa, T, K.cap);
    }

    stage_stamp(c, v, 4);

    // 5: WO. single: ikf_wo_post_mix (WO GEMV + post conv + FFN mix). split: WO partial, exchange, then ikf_post_mix on the
    // summed WO output (post conv + FFN mix; the engine's fused consumer).
    const float * st_states[1] = { c.Y };
    if (single) {
        ikf_seg wo = mkseg8(K.wo, kD, nh * kHd, c.ATT, nh * kHd, c.P, kD);
        float * nfo[1] = { c.NF };
        const float * nfw[1] = { K.n_ffn };
        float * mixed1[1] = { c.MF };
        const size_t cseq = (size_t) nsconv * (kNConv - 1);
        const float * fmsg = msg ? msg + (size_t) 3 * T * kD : nullptr;
        // WO GEMV + post conv + FFN mix in one call; x is the WO buffer (segs[0].y == x), the residual is X
        const int fr = !c.wo_route_pm ? -1 : ikf_wo_post_mix(&wo, 1, c.P, K.pc_attn, K.conv, 2 * nk, nsconv, kNConv, X, c.Y, nullptr, st_states, 1,
                                       K.rq_ffn, 1, fmsg, fmsg ? mixed1 : nullptr, fmsg ? nullptr : nfo, fmsg ? nullptr : nfw,
                                       fmsg ? c.PF : nullptr, kEps, c.ms, cseq, T, kD, nullptr, 0, 0, st);
        OK(fr != 0);
        if (fr > 0) {
            stage_stamp(c, v, 5);
        } else {
            // not on the WMMA route (T < 4, ...): plain GEMV, then the post mix (engine: wo_pma fallback)
            OK(ikf_gemv_multi(&wo, 1, T, st));
            stage_stamp(c, v, 5);
            if (!fmsg) {
                OK(ikf_post_mix_ms(c.P, K.pc_attn, K.conv, 2 * nk, nsconv, kNConv, X, c.Y, nullptr, st_states, 1, K.rq_ffn, 1,
                                   nullptr, nullptr, nfo, nfw, nullptr, kEps, c.ms, cseq, T, kD, st));
            } else {
                OK(ikf_post_mix_ms(c.P, K.pc_attn, K.conv, 2 * nk, nsconv, kNConv, X, c.Y, nullptr, st_states, 1, K.rq_ffn, 1,
                                   fmsg, mixed1, nullptr, nullptr, c.PF, kEps, c.ms, cseq, T, kD, st));
            }
        }
        stage_stamp(c, v, 6);
        stage_stamp(c, v, 7);
    } else {
        ikf_seg wo = mkseg8(K.wo, kD, nh * kHd, c.ATT, nh * kHd, c.P, kD);
        OK(ikf_gemv_multi(&wo, 1, T, st));
        stage_stamp(c, v, 5);
        exchange(c, o, 2 * v, c.P, c.WOf, ts + 2);
        stage_stamp(c, v, 6);
        float * nfo[1] = { c.NF };
        const float * nfw[1] = { K.n_ffn };
        float * mixed1[1] = { c.MF };
        if (!msg_visit) {
            OK(ikf_post_mix_ms(c.WOf, K.pc_attn, K.conv, 2 * nk, nsconv, kNConv, X, c.Y, nullptr, st_states, 1, K.rq_ffn, 1,
                            nullptr, nullptr, nfo, nfw, nullptr, kEps, c.ms, (size_t) nsconv * (kNConv - 1), T, kD, st));
        } else {
            OK(ikf_post_mix_ms(c.WOf, K.pc_attn, K.conv, 2 * nk, nsconv, kNConv, X, c.Y, nullptr, st_states, 1, K.rq_ffn, 1,
                            msg + (size_t) 3 * T * kD, mixed1, nullptr, nullptr, c.PF, kEps, c.ms, (size_t) nsconv * (kNConv - 1), T, kD, st));
        }
        stage_stamp(c, v, 7);
    }
    stage_stamp(c, v, 8);
    if (msg_visit) {
        ctrl_ffn_gemv(c, K, msg + (size_t) 3 * T * kD);
    }

    // 6..8: router, expert filter (split), experts. single + FOLD_COMBINE: the combine is deferred into the next post mix.
    const bool ml8e = visit_ml8(v);
    const uint8_t * gbase = ml8e ? c.gu8 : c.gu, * dbase = ml8e ? c.dn8 : c.dn;
    const size_t gst = ml8e ? c.pgu8 : c.pgu, dst = ml8e ? c.pdn8 : c.pdn;
    const int etype = ml8e ? IKF_E_ML8FP8 : IKF_E_NVFP4W;
    OK(ikf_router(c.NF, c.gate, c.RL, c.zb, kNExp, kTopK, kWScale, c.RIDS, c.W, gbase, (int64_t) gst, dbase, (int64_t) dst,
                  c.GP, c.DP, T, kD, st));
    stage_stamp(c, v, 9);
    const uint8_t ** gpu = c.GP, ** dpu = c.DP;
    float * wu = c.W;
    if (!single && c.sh.f_n == kF) {
        KLAUNCH(xl_filter_kernel, dim3(1), dim3(kNExp), 0, st, c.RIDS, c.W, T, c.sh.e_lo, c.sh.e_hi, gbase, dbase, c.GPf,
                c.DPf, c.Wf, gst, dst);
        gpu = c.GPf;
        dpu = c.DPf;
        wu = c.Wf;
    }
    stage_stamp(c, v, 10);
    bool fold = false;
    if (g_moe_wmma_t > 0 && T >= g_moe_wmma_t) {
        fold = single;
        if (fold) {
            OK(rfp_moe_defer_next(1));
        }
        OK(ikf_moe_wmma(etype, gpu, dpu, c.NF, wu, kTopK, kD, c.sh.f_n, kSituBeta, kSituLb, c.MOp, 0, T, st));
        if (fold) {
            OK(rfp_moe_defer_next(0));
        }
    } else {
        OK(ikf_moe_gate_up(etype, gpu, c.NF, wu, kTopK, kD, c.sh.f_n, kSituBeta, kSituLb, c.H, T, st));
        OK(ikf_moe_down(etype, dpu, c.H, kTopK, c.sh.f_n, kD, c.MOp, 0, T, st));
    }
    stage_stamp(c, v, 11);

    // 9: exchange 2 (split). single: the MoE output (deferred combine) goes to the next visit's post mix.
    const float * moe = c.MOp;
    if (!single) {
        exchange(c, o, 2 * v + 1, c.MOp, c.MOf, ts + 3);
        moe = c.MOf;
    }
    stage_stamp(c, v, 12);

    // 10: this visit's FFN post conv stays pending (consumed by the next visit's mix_consume)
    c.pend.on = true;
    c.pend.fold = fold;
    c.pend.x = moe;
    c.pend.w = K.pc_ffn;
    c.pend.st = K.conv;
    c.pend.ch_off = 2 * nk + kD;
    c.pend.nch = nsconv;
    c.pend.res = c.Y;
    c.pend.out = Z;
    c.cur = Z;
    stage_stamp(c, v, 13);
    if (g_stages) {
        hipLaunchKernelGGL(xl_stamp_kernel, dim3(1), dim3(1), 0, st, ts + 1);
    }
}

// dispatch on --path
void run_visit(Card & c, const Card & o, Mode mode, int v, bool full) {
    // engine block history: the restart at a loop-pass start resets nb to np; a block push (v % 6 == 0) stores the
    // visit's input (the restart reads PRE). The copy runs after the visit body: the input is final by then (the
    // pending post conv of the previous visit is materialised into it in the body).
    const bool restart = v == kMsgFirst || v == kMsgFirst + kCore;
    if (restart) {
        c.nb = kNp;
    }
    const float * in = restart ? c.PRE : c.cur;
    if (g_path == 0) {
        run_visit_fused(c, o, mode, v, full);
    } else {
        run_visit_unfused(c, o, mode, v, full);
    }
    if (v % 6 == 0 && c.nb < kAttnBlk) {
        CHECK(hipSetDevice(c.dev));
        CHECK(hipMemcpyAsync(c.BSb[c.nb], in, (size_t) c.T * kD * sizeof(float), hipMemcpyDeviceToDevice, c.st));
        c.nb++;
    }
}

// per-step reset of the stream chain (host side)
void begin_step(Card & c) {
    c.cur = c.x[0];
    c.nb = 0;
    c.pend.on = false;
    c.pend.fold = false;
    c.mat_visit = -1;
    c.mat_ptr = nullptr;
}

// timing ---------------------------------------------------------------------------------------------------------

struct StepStats {
    double step_ms = 0, vf = 0, vs = 0, d0 = 0, d1 = 0, w1 = 0, w2 = 0, w1b = 0, w2b = 0;
};

// us from device ticks (100 MHz); per-step means over the visits
StepStats stamp_stats(const std::vector<unsigned long long> & t0, const std::vector<unsigned long long> * t1,
                      const std::vector<bool> & full) {
    StepStats s;
    int nf = 0, ns = 0;
    for (int v = 0; v < kVisits; ++v) {
        const double span = (double) (t0[4 * v + 1] - t0[4 * v]) / 100.0;
        const double w1 = (double) t0[4 * v + 2] / 100.0, w2 = (double) t0[4 * v + 3] / 100.0;
        if (full[v]) {
            s.vf += span;
            ++nf;
        } else {
            s.vs += span;
            ++ns;
        }
        s.d0 += span - w1 - w2;
        s.w1 += w1;
        s.w2 += w2;
        if (t1) {
            const std::vector<unsigned long long> & u = *t1;
            const double sp = (double) (u[4 * v + 1] - u[4 * v]) / 100.0;
            const double x1 = (double) u[4 * v + 2] / 100.0, x2 = (double) u[4 * v + 3] / 100.0;
            s.d1 += sp - x1 - x2;
            s.w1b += x1;
            s.w2b += x2;
        }
    }
    s.vf /= nf;
    s.vs /= ns;
    s.d0 /= kVisits;
    s.w1 /= kVisits;
    s.w2 /= kVisits;
    s.d1 /= kVisits;
    s.w1b /= kVisits;
    s.w2b /= kVisits;
    return s;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

struct Result {
    double step_ms = 0, vf = 0, vs = 0, d0 = 0, d1 = 0, w1 = 0, w2 = 0, w1b = 0, w2b = 0;
    std::vector<float> x0, x1;
    bool identical = true;
    int steps = 0;
    double stF[2][kNStage] = {}, stS[2][kNStage] = {};   // mean us per stage, full / SWA visits, [0] dev0 [1] dev1
    double lc[2][kNStage + 1] = {};                       // kernel and ikf launches per visit, per stage segment
    double xph[2][2][kPh] = {};                           // fused exchange phase means (us) [dev][xchg1/2][phase]
    bool has_stamps = false;                              // per-visit device stamps were recorded (--stages 1)
};

void sync_card(const Card & c) {
    CHECK(hipSetDevice(c.dev));
    CHECK(hipStreamSynchronize(c.st));
}

void check_err(unsigned * err) {
    unsigned herr[2] = { 0, 0 };
    CHECK(hipSetDevice(0));
    CHECK(hipMemcpy(herr, err, sizeof(herr), hipMemcpyDeviceToHost));
    if (herr[0] != 0u) {
        fprintf(stderr, "TIMEOUT: poll code %u at seq %u (1 = device 1 waits for device 0, 2 = device 0 waits for device 1)\n",
                herr[0], herr[1]);
        exit(2);
    }
}

std::vector<float> download_f(const Card & c, const float * p, size_t n) {
    std::vector<float> h(n);
    CHECK(hipSetDevice(c.dev));
    CHECK(hipMemcpy(h.data(), p, n * sizeof(float), hipMemcpyDeviceToHost));
    return h;
}

// One configuration: one step per launch, correctness step first (fresh state), then timed steps.
// fused exchange phase durations (us) of exchange e from the per-block stamps: max over blocks per phase
void xph_dur(const std::vector<unsigned long long> & xs, int e, int nb, double dur[kPh]) {
    unsigned long long M[kPh] = {};
    for (int p = 0; p < kPh; ++p) {
        for (int b = 0; b < nb; ++b) {
            M[p] = std::max(M[p], xs[((size_t) e * kPh + p) * kMaxBlk + b]);
        }
    }
    dur[0] = 0.0;
    for (int p = 1; p < kPh; ++p) {
        dur[p] = (double) (M[p] - M[p - 1]) / 100.0;
    }
}

Result run_config(Mode mode, int T, int nkv, double moe_split, int iters, int warmup, bool use_graph, const Host & H,
                  const HostCache (&hc)[2]) {
    const bool split = mode != Mode::kSingle;
    Shard s0{ 0, kNhead, 0, kNkv, 0, kNExp }, s1{};
    if (split) {
        const int n1 = std::min(kNExp, std::max(0, (int) std::lround(moe_split * kNExp)));
        const int lo1 = kNExp - n1;
        s0 = Shard{ 0, kNhead / 2, 0, kNkv / 2, 0, lo1 };
        s1 = Shard{ kNhead / 2, kNhead / 2, kNkv / 2, kNkv / 2, lo1, kNExp };
        if (g_fsplit > 0) {   // P8 F-split: every expert on both cards, F slices [0, F0) and [F0, F)
            s0 = Shard{ 0, kNhead / 2, 0, kNkv / 2, 0, kNExp, g_fsplit };
            s1 = Shard{ kNhead / 2, kNhead / 2, kNkv / 2, kNkv / 2, 0, kNExp, kF - g_fsplit };
        }
    }
    unsigned * sb = (unsigned *) dev_alloc(0, 256, true);
    unsigned * err = (unsigned *) dev_alloc(0, 256, true);
    ik_wire_unit * xs0 = (ik_wire_unit *) dev_alloc(0, (size_t) kNX * kSlotUnits * sizeof(ik_wire_unit), true);
    ik_wire_unit * xm1 = (ik_wire_unit *) dev_alloc(0, (size_t) kNX * kSlotUnits * sizeof(ik_wire_unit), true);
    std::vector<int32_t> pos(T);
    for (int t = 0; t < T; ++t) {
        pos[t] = nkv - T + t;
    }
    Card c0, c1;
    build_card(c0, 0, s0, T, nkv, H, hc, pos, sb, err, xs0, xm1);
    if (split) {
        build_card(c1, 1, s1, T, nkv, H, hc, pos, sb, err, nullptr, nullptr);
    }
    Card * cards[2] = { &c0, &c1 };
    const int ncard = split ? 2 : 1;
    const std::vector<bool> full = visit_full_kinds();

    auto reset = [&](unsigned step) {
        const unsigned base = 128u * step;
        CHECK(hipSetDevice(0));
        CHECK(hipMemcpy(sb, &base, sizeof(base), hipMemcpyHostToDevice));
        for (int i = 0; i < ncard; ++i) {
            Card & c = *cards[i];
            CHECK(hipSetDevice(c.dev));
            CHECK(hipMemcpy(c.x[0], H.x0.data(), (size_t) T * kD * sizeof(float), hipMemcpyHostToDevice));
            for (int k = 0; k < kVisits; ++k) {
                CHECK(hipMemset(c.vk[k].conv, 0, c.vk[k].conv_bytes));
            }
        }
    };
    auto eager = [&]() {
        for (int i = 0; i < ncard; ++i) {
            begin_step(*cards[i]);
        }
        for (int v = 0; v < kVisits; ++v) {
            run_visit(c0, split ? c1 : c0, mode, v, full[v]);
            if (split) {
                run_visit(c1, c0, mode, v, full[v]);
            }
        }
        for (int i = 0; i < ncard; ++i) {
            flush_pend(*cards[i]);   // head: the last visit's FFN post conv (engine flush at the head)
        }
    };
    auto capture = [&](Card & c, const Card & o) {
        CHECK(hipSetDevice(c.dev));
        begin_step(c);
        hipGraph_t g = nullptr;
        CHECK(hipStreamBeginCapture(c.st, hipStreamCaptureModeThreadLocal));
        for (int v = 0; v < kVisits; ++v) {
            run_visit(c, o, mode, v, full[v]);
        }
        flush_pend(c);
        CHECK(hipStreamEndCapture(c.st, &g));
        CHECK(hipGraphInstantiate(&c.exec, g, nullptr, nullptr, 0));
        CHECK(hipGraphDestroy(g));
    };

    Result R;
    // correctness step from the reset state (eager; also initializes the library's lazy state)
    std::memset(g_cnt, 0, sizeof(g_cnt));
    reset(0);
    eager();
    for (int i = 0; i < ncard; ++i) {
        sync_card(*cards[i]);
    }
    check_err(err);
    // launches per visit per stage segment (eager correctness step only; graph capture would count again)
    for (int d = 0; d < ncard; ++d) {
        for (int s = 0; s <= kNStage; ++s) {
            R.lc[d][s] = (double) g_cnt[d][s] / (double) kVisits;
        }
    }
    // final stream buffer of the eager step (the chain is host-tracked, so it is the same for every replay)
    R.x0 = download_f(c0, c0.cur, (size_t) T * kD);
    if (split) {
        R.x1 = download_f(c1, c1.cur, (size_t) T * kD);
        R.identical = std::memcmp(R.x0.data(), R.x1.data(), R.x0.size() * sizeof(float)) == 0;
    }

    if (use_graph) {
        capture(c0, split ? c1 : c0);
        if (split) {
            capture(c1, c0);
        }
    }

    std::vector<double> step_ms;
    std::vector<StepStats> stats;
    std::vector<unsigned long long> t0v((size_t) kVisits * 4), t1v((size_t) kVisits * 4);
    std::vector<unsigned long long> gv((size_t) kVisits * kNStage);
    double accF[2][kNStage] = {}, accS[2][kNStage] = {};
    double accX[2][2][kPh] = {};
    std::vector<unsigned long long> xv((size_t) kNX * kPh * kMaxBlk);
    const double nF = (double) std::count(full.begin(), full.end(), true), nS = (double) kVisits - nF;
    for (int i = 0; i < warmup + iters; ++i) {
        reset((unsigned) i + 1);
        const auto ta = std::chrono::steady_clock::now();
        if (use_graph) {
            if (split) {
                CHECK(hipSetDevice(c1.dev));
                CHECK(hipGraphLaunch(c1.exec, c1.st));
            }
            CHECK(hipSetDevice(c0.dev));
            CHECK(hipGraphLaunch(c0.exec, c0.st));
        } else {
            eager();
        }
        for (int j = 0; j < ncard; ++j) {
            sync_card(*cards[j]);
        }
        const auto tb = std::chrono::steady_clock::now();
        check_err(err);
        if (i < warmup) {
            continue;
        }
        if (g_stages) {
            CHECK(hipSetDevice(0));
            CHECK(hipMemcpy(t0v.data(), c0.ts, t0v.size() * sizeof(unsigned long long), hipMemcpyDeviceToHost));
            if (split) {
                CHECK(hipSetDevice(1));
                CHECK(hipMemcpy(t1v.data(), c1.ts, t1v.size() * sizeof(unsigned long long), hipMemcpyDeviceToHost));
            }
            for (int d = 0; d < ncard; ++d) {
                CHECK(hipSetDevice(cards[d]->dev));
                CHECK(hipMemcpy(gv.data(), cards[d]->stg, gv.size() * sizeof(unsigned long long), hipMemcpyDeviceToHost));
                for (int v = 0; v < kVisits; ++v) {
                    for (int sj = 1; sj < kNStage; ++sj) {
                        const double us = (double) (gv[(size_t) v * kNStage + sj] - gv[(size_t) v * kNStage + sj - 1]) / 100.0;
                        if (full[v]) {
                            accF[d][sj] += us / nF;
                        } else {
                            accS[d][sj] += us / nS;
                        }
                    }
                }
            }
            StepStats s = stamp_stats(t0v, split ? &t1v : nullptr, full);
            s.step_ms = std::chrono::duration<double, std::milli>(tb - ta).count();
            step_ms.push_back(s.step_ms);
            stats.push_back(s);
        } else {
            StepStats s;
            s.step_ms = std::chrono::duration<double, std::milli>(tb - ta).count();
            step_ms.push_back(s.step_ms);
            stats.push_back(s);
        }
        if (g_xchg == 1) {
            for (int d = 0; d < ncard; ++d) {
                CHECK(hipSetDevice(cards[d]->dev));
                CHECK(hipMemcpy(xv.data(), cards[d]->xph, xv.size() * sizeof(unsigned long long), hipMemcpyDeviceToHost));
                for (int e = 0; e < kNX; ++e) {
                    double dur[kPh];
                    xph_dur(xv, e, g_xblocks, dur);
                    for (int ph = 1; ph < kPh; ++ph) {
                        accX[d][e % 2][ph] += dur[ph] / (double) kVisits;
                    }
                }
            }
        }
    }

    for (int d = 0; d < ncard; ++d) {
        for (int s = 1; s < kNStage; ++s) {
            R.stF[d][s] = accF[d][s] / (double) step_ms.size();
            R.stS[d][s] = accS[d][s] / (double) step_ms.size();
        }
    }
    for (int d = 0; d < ncard; ++d) {
        for (int t = 0; t < 2; ++t) {
            for (int ph = 0; ph < kPh; ++ph) {
                R.xph[d][t][ph] = accX[d][t][ph] / (double) step_ms.size();
            }
        }
    }
    R.has_stamps = g_stages != 0;
    R.steps = (int) step_ms.size();
    R.step_ms = median(step_ms);
    auto med_of = [&](double StepStats::*f) {
        std::vector<double> v;
        for (const StepStats & s : stats) {
            v.push_back(s.*f);
        }
        return median(v);
    };
    R.vf = med_of(&StepStats::vf);
    R.vs = med_of(&StepStats::vs);
    R.d0 = med_of(&StepStats::d0);
    R.d1 = med_of(&StepStats::d1);
    R.w1 = med_of(&StepStats::w1);
    R.w2 = med_of(&StepStats::w2);
    R.w1b = med_of(&StepStats::w1b);
    R.w2b = med_of(&StepStats::w2b);

    for (int i = 0; i < ncard; ++i) {
        CHECK(hipSetDevice(cards[i]->dev));
        if (cards[i]->exec) {
            CHECK(hipGraphExecDestroy(cards[i]->exec));
        }
        CHECK(hipStreamDestroy(cards[i]->st));
    }
    free_all();
    return R;
}

double rel_rms(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.empty() || a.size() != b.size()) {
        fprintf(stderr, "rel_rms: missing or mismatched record (%zu vs %zu floats)\n", a.size(), b.size());
        exit(1);
    }
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) b[i] * (double) b[i];
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

void print_row(const char * mode, int T, int nkv, double moe, const Result & r, double rel, const char * ident, bool split) {
    if (!r.has_stamps) {
        printf("%s,%d,%d,%.4f,%.3f,na,na,na,na,na,na,na,na,%.3e,%s,%d\n", mode, T, nkv, moe, r.step_ms, rel, ident, r.steps);
        return;
    }
    if (split) {
        printf("%s,%d,%d,%.4f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.3e,%s,%d\n", mode, T, nkv, moe,
               r.step_ms, r.vf, r.vs, r.d0, r.d1, r.w1, r.w2, r.w1b, r.w2b, rel, ident, r.steps);
    } else {
        printf("%s,%d,%d,%.4f,%.1f,%.1f,%.1f,%.1f,na,na,na,na,na,0,%s,%d\n", mode, T, nkv, moe, r.step_ms, r.vf,
               r.vs, r.d0, ident, r.steps);
    }
}

std::vector<int> parse_list(const char * s, const char * what) {
    std::vector<int> v;
    while (*s) {
        char * end = nullptr;
        const long x = strtol(s, &end, 10);
        if (end == s || x < 1) {
            fprintf(stderr, "bad %s list near '%s'\n", what, s);
            exit(1);
        }
        v.push_back((int) x);
        s = end;
        if (*s == ',') {
            s++;
        } else if (*s != '\0') {
            fprintf(stderr, "bad %s list near '%s'\n", what, s);
            exit(1);
        }
    }
    if (v.empty()) {
        fprintf(stderr, "empty %s list\n", what);
        exit(1);
    }
    return v;
}

std::vector<double> parse_flist(const char * s, const char * what) {
    std::vector<double> v;
    while (*s) {
        char * end = nullptr;
        const double x = strtod(s, &end);
        if (end == s || x < 0.0 || x > 1.0) {
            fprintf(stderr, "bad %s list near '%s'\n", what, s);
            exit(1);
        }
        v.push_back(x);
        s = end;
        if (*s == ',') {
            s++;
        } else if (*s != '\0') {
            fprintf(stderr, "bad %s list near '%s'\n", what, s);
            exit(1);
        }
    }
    if (v.empty()) {
        fprintf(stderr, "empty %s list\n", what);
        exit(1);
    }
    return v;
}

// --check ---------------------------------------------------------------------------------------------------------
// One visit (v) from the same x0 and state: single card vs split cards. Each stage is compared against the matching
// slice of the single card's buffers (q/k/v and attention rows of the heads, WO partial sum, post conv, router,
// MoE partial sum, x). rel > 3e-3 is flagged (ml16_12 wire error is about 1e-3 per exchange).
struct Snap {
    std::vector<float> Qr, Kr, Vr, ATT, P, WOf, Y, NF, W, MOp, MOf, x;
    std::vector<int32_t> ids;
    std::vector<unsigned long long> stg;
};

Snap snap_card(const Card & c, int T) {
    Snap s;
    const int nh = c.sh.nh, nk = c.sh.nkv * kHd;
    s.Qr = download_f(c, c.Qr, (size_t) T * nh * kHd);
    s.Kr = download_f(c, c.Kr, (size_t) T * nk);
    s.Vr = download_f(c, c.Vr, (size_t) T * nk);
    s.ATT = download_f(c, c.ATT, (size_t) T * nh * kHd);
    s.P = download_f(c, c.P, (size_t) T * kD);
    s.WOf = download_f(c, c.WOf, (size_t) T * kD);
    s.Y = download_f(c, c.Y, (size_t) T * kD);
    s.NF = download_f(c, c.NF, (size_t) T * kD);
    s.W = download_f(c, c.W, (size_t) T * kTopK);
    s.MOp = download_f(c, c.MOp, (size_t) T * kD);
    s.MOf = download_f(c, c.MOf, (size_t) T * kD);
    s.x = download_f(c, c.cur, (size_t) T * kD);
    s.ids.resize((size_t) T * kTopK);
    s.stg.resize((size_t) kVisits * kNStage);
    CHECK(hipSetDevice(c.dev));
    CHECK(hipMemcpy(s.ids.data(), c.RIDS, s.ids.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(s.stg.data(), c.stg, s.stg.size() * sizeof(unsigned long long), hipMemcpyDeviceToHost));
    return s;
}

// one visit v from the fresh state (run twice: the second run is reported). Returns one snap per card.
std::vector<Snap> check_run(Mode mode, int T, int nkv, double moe_split, int v, const Host & H, const HostCache (&hc)[2]) {
    const bool split = mode != Mode::kSingle;
    Shard s0{ 0, kNhead, 0, kNkv, 0, kNExp }, s1{};
    if (split) {
        const int n1 = std::min(kNExp, std::max(0, (int) std::lround(moe_split * kNExp)));
        const int lo1 = kNExp - n1;
        s0 = Shard{ 0, kNhead / 2, 0, kNkv / 2, 0, lo1 };
        s1 = Shard{ kNhead / 2, kNhead / 2, kNkv / 2, kNkv / 2, lo1, kNExp };
        if (g_fsplit > 0) {   // P8 F-split: every expert on both cards, F slices [0, F0) and [F0, F)
            s0 = Shard{ 0, kNhead / 2, 0, kNkv / 2, 0, kNExp, g_fsplit };
            s1 = Shard{ kNhead / 2, kNhead / 2, kNkv / 2, kNkv / 2, 0, kNExp, kF - g_fsplit };
        }
    }
    unsigned * sb = (unsigned *) dev_alloc(0, 256, true);
    unsigned * err = (unsigned *) dev_alloc(0, 256, true);
    ik_wire_unit * xs0 = (ik_wire_unit *) dev_alloc(0, (size_t) kNX * kSlotUnits * sizeof(ik_wire_unit), true);
    ik_wire_unit * xm1 = (ik_wire_unit *) dev_alloc(0, (size_t) kNX * kSlotUnits * sizeof(ik_wire_unit), true);
    std::vector<int32_t> pos(T);
    for (int t = 0; t < T; ++t) {
        pos[t] = nkv - T + t;
    }
    Card c0, c1;
    build_card(c0, 0, s0, T, nkv, H, hc, pos, sb, err, xs0, xm1);
    if (split) {
        build_card(c1, 1, s1, T, nkv, H, hc, pos, sb, err, nullptr, nullptr);
    }
    Card * cards[2] = { &c0, &c1 };
    const int ncard = split ? 2 : 1;
    const bool full = visit_full_kinds()[v];
    std::vector<Snap> out;
    for (unsigned rep = 0; rep < 2; ++rep) {
        const unsigned base = 128u * (rep + 1);   // fresh exchange seq per run
        CHECK(hipSetDevice(0));
        CHECK(hipMemcpy(sb, &base, sizeof(base), hipMemcpyHostToDevice));
        for (int i = 0; i < ncard; ++i) {
            Card & c = *cards[i];
            CHECK(hipSetDevice(c.dev));
            CHECK(hipMemcpy(c.x[0], H.x0.data(), (size_t) T * kD * sizeof(float), hipMemcpyHostToDevice));
            for (int k = 0; k < kVisits; ++k) {
                CHECK(hipMemset(c.vk[k].conv, 0, c.vk[k].conv_bytes));
            }
            begin_step(c);
        }
        run_visit(c0, split ? c1 : c0, mode, v, full);
        if (split) {
            run_visit(c1, c0, mode, v, full);
        }
        for (int i = 0; i < ncard; ++i) {
            flush_pend(*cards[i]);
        }
        for (int i = 0; i < ncard; ++i) {
            sync_card(*cards[i]);
        }
        check_err(err);
        out.clear();
        for (int i = 0; i < ncard; ++i) {
            out.push_back(snap_card(*cards[i], T));
        }
    }
    for (int i = 0; i < ncard; ++i) {
        CHECK(hipSetDevice(cards[i]->dev));
        CHECK(hipStreamDestroy(cards[i]->st));
    }
    free_all();
    return out;
}

// rows [t * stride + off, +len) of each of the T rows
std::vector<float> slice_rows(const std::vector<float> & v, size_t stride, size_t off, size_t len, int T) {
    std::vector<float> o;
    o.reserve((size_t) T * len);
    for (int t = 0; t < T; ++t) {
        o.insert(o.end(), v.begin() + t * stride + off, v.begin() + t * stride + off + len);
    }
    return o;
}

void report_stage(const char * name, const std::vector<float> & a, const std::vector<float> & b) {
    double num = 0.0, den = 0.0, mx = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) b[i] * (double) b[i];
        mx = std::max(mx, std::fabs(d));
    }
    const double rel = std::sqrt(num / std::max(den, 1e-30));
    printf("  %-34s rel_rms=%.3e max_abs=%.3e %s\n", name, rel, mx, rel > 3e-3 ? "DIFF" : "ok");
}

double stage_us(const std::vector<unsigned long long> & g, int v, int s) {
    return (double) (g[(size_t) v * kNStage + s] - g[(size_t) v * kNStage + s - 1]) / 100.0;
}

void run_check(int T, int nkv, double moe_split, const Host & H, const HostCache (&hc)[2]) {
    static const char * names[kNStage] = { "start", "mix_norm", "proj", "prep", "attn", "wo", "xchg1", "post1",
                                            "ffn_mix", "router", "filter", "moe", "xchg2", "post2" };
    const std::vector<bool> full = visit_full_kinds();
    for (int v : { 0, 5 }) {
        const std::vector<Snap> S = check_run(Mode::kSingle, T, nkv, moe_split, v, H, hc);
        const std::vector<Snap> P = check_run(Mode::kSplit, T, nkv, moe_split, v, H, hc);
        const Snap & s = S[0];
        const Snap & a = P[0];
        const Snap & b = P[1];
        printf("# check visit %d (%s) T=%d nkv=%d moe_split=%.3f (split vs single, dev0 = heads 0-11, dev1 = heads 12-23)\n",
               v, full[v] ? "full" : "SWA", T, nkv, moe_split);
        // (1) q / k / v rows of each card's heads
        report_stage("(1) q dev0 (heads 0-11)", slice_rows(a.Qr, 12 * kHd, 0, 12 * kHd, T), slice_rows(s.Qr, 24 * kHd, 0, 12 * kHd, T));
        report_stage("(1) q dev1 (heads 12-23)", slice_rows(b.Qr, 12 * kHd, 0, 12 * kHd, T), slice_rows(s.Qr, 24 * kHd, 12 * kHd, 12 * kHd, T));
        report_stage("(1) k dev0 (kv 0-3)", slice_rows(a.Kr, 4 * kHd, 0, 4 * kHd, T), slice_rows(s.Kr, 8 * kHd, 0, 4 * kHd, T));
        report_stage("(1) k dev1 (kv 4-7)", slice_rows(b.Kr, 4 * kHd, 0, 4 * kHd, T), slice_rows(s.Kr, 8 * kHd, 4 * kHd, 4 * kHd, T));
        report_stage("(1) v dev0 (kv 0-3)", slice_rows(a.Vr, 4 * kHd, 0, 4 * kHd, T), slice_rows(s.Vr, 8 * kHd, 0, 4 * kHd, T));
        report_stage("(1) v dev1 (kv 4-7)", slice_rows(b.Vr, 4 * kHd, 0, 4 * kHd, T), slice_rows(s.Vr, 8 * kHd, 4 * kHd, 4 * kHd, T));
        // (2) attention output per head group
        report_stage("(2) attn dev0 (heads 0-11)", slice_rows(a.ATT, 12 * kHd, 0, 12 * kHd, T), slice_rows(s.ATT, 24 * kHd, 0, 12 * kHd, T));
        report_stage("(2) attn dev1 (heads 12-23)", slice_rows(b.ATT, 12 * kHd, 0, 12 * kHd, T), slice_rows(s.ATT, 24 * kHd, 12 * kHd, 12 * kHd, T));
        // (3) WO partials summed (f32, before the wire) vs single WO
        std::vector<float> psum(a.P.size());
        for (size_t i = 0; i < psum.size(); ++i) {
            psum[i] = a.P[i] + b.P[i];
        }
        if (g_path == 1) {
            report_stage("(3) P0 + P1 vs single WO", psum, s.P);
        } else {
            printf("  %-34s n/a (fused single: WO inside ikf_wo_post_mix)\n", "(3) WO sum");
        }
        // (4) post-attention residual stream (conv of the summed WO, + x) on each card
        report_stage("(4) post-attn dev0 vs single", a.Y, s.Y);
        report_stage("(4) post-attn dev1 vs single", b.Y, s.Y);
        report_stage("(4b) ffn mix input dev0 vs single", a.NF, s.NF);
        // (5) router ids and weights
        size_t bad0 = 0, bad1 = 0;
        for (size_t i = 0; i < s.ids.size(); ++i) {
            bad0 += a.ids[i] != s.ids[i];
            bad1 += b.ids[i] != s.ids[i];
        }
        printf("  %-34s mismatched ids: dev0 %zu / %zu, dev1 %zu / %zu\n", "(5) router ids", bad0, s.ids.size(), bad1,
               s.ids.size());
        report_stage("(5) router weights dev0", a.W, s.W);
        report_stage("(5) router weights dev1", b.W, s.W);
        // (6) MoE partial sum vs single MoE, and the exchanged sum
        psum.assign(a.MOp.size(), 0.0f);
        for (size_t i = 0; i < psum.size(); ++i) {
            psum[i] = a.MOp[i] + b.MOp[i];
        }
        report_stage("(6) MO0 + MO1 vs single MoE", psum, s.MOp);
        report_stage("(6b) exchanged MO sum dev0", a.MOf, s.MOp);
        // (7) x after the visit
        report_stage("(7) x dev0 vs single", a.x, s.x);
        report_stage("(7) x dev1 vs single", b.x, s.x);
        report_stage("(7) x dev1 vs dev0", b.x, a.x);
        // timing of the stages, from the second run of each config
        printf("timing visit %d (%s), us per stage: stage, single, dev0, dev1\n", v, full[v] ? "full" : "SWA");
        for (int st = 1; st < kNStage; ++st) {
            printf("  %-10s %9.1f %9.1f %9.1f\n", names[st], stage_us(s.stg, v, st), stage_us(a.stg, v, st),
                   stage_us(b.stg, v, st));
        }
        fflush(stdout);
    }
}

// per-stage table of a timed run: means over visits (us, device clock) and launches per visit
void print_stages(const Result & S, const Result & P) {
    static const char * names[kNStage] = { "start", "mix_norm", "proj", "prep", "attn", "wo", "xchg1", "post1",
                                            "ffn_mix", "router", "filter", "moe", "xchg2", "post2" };
    printf("# stage means over the timed steps (us): SWA visits (40) and full visits (8); launches per visit\n");
    printf("  %-10s | SWA: single   dev0   dev1 | full: single   dev0   dev1 | launches: single  dev0  dev1\n", "stage");
    double tot[6] = {}, totl[3] = {};
    for (int s = 1; s < kNStage; ++s) {
        printf("  %-10s | %12.1f %6.1f %6.1f | %12.1f %6.1f %6.1f | %15.1f %5.1f %5.1f\n", names[s], S.stS[0][s], P.stS[0][s],
               P.stS[1][s], S.stF[0][s], P.stF[0][s], P.stF[1][s], S.lc[0][s], P.lc[0][s], P.lc[1][s]);
        tot[0] += S.stS[0][s];
        tot[1] += P.stS[0][s];
        tot[2] += P.stS[1][s];
        tot[3] += S.stF[0][s];
        tot[4] += P.stF[0][s];
        tot[5] += P.stF[1][s];
        totl[0] += S.lc[0][s];
        totl[1] += P.lc[0][s];
        totl[2] += P.lc[1][s];
    }
    printf("  %-10s | %12.1f %6.1f %6.1f | %12.1f %6.1f %6.1f | %15.1f %5.1f %5.1f\n", "sum", tot[0], tot[1], tot[2], tot[3],
           tot[4], tot[5], totl[0], totl[1], totl[2]);
    fflush(stdout);
}

// fused exchange phases (--xchg fused): mean us per phase, dev0 and dev1, exchange 1 and 2
void print_xph(const Result & P) {
    static const char * names[kPh] = { "start", "encode", "push", "poll", "pull", "decode+sum" };
    printf("# fused exchange phases, mean us (max over blocks per phase; xchg1 / xchg2 per card)\n");
    printf("  %-11s | dev0 xchg1 dev0 xchg2 | dev1 xchg1 dev1 xchg2\n", "phase");
    double t[4] = {};
    for (int ph = 1; ph < kPh; ++ph) {
        printf("  %-11s | %10.1f %10.1f | %10.1f %10.1f\n", names[ph], P.xph[0][0][ph], P.xph[0][1][ph], P.xph[1][0][ph],
               P.xph[1][1][ph]);
        t[0] += P.xph[0][0][ph];
        t[1] += P.xph[0][1][ph];
        t[2] += P.xph[1][0][ph];
        t[3] += P.xph[1][1][ph];
    }
    printf("  %-11s | %10.1f %10.1f | %10.1f %10.1f\n", "sum", t[0], t[1], t[2], t[3]);
    fflush(stdout);
}

// x after every visit (eager, one step from x0) for one mode: x0t[v] dev0 (or single), x1t[v] dev1
void trajectory(Mode mode, int T, int nkv, double moe_split, const Host & H, const HostCache (&hc)[2],
                std::vector<std::vector<float>> & x0t, std::vector<std::vector<float>> & x1t) {
    const bool split = mode != Mode::kSingle;
    Shard s0{ 0, kNhead, 0, kNkv, 0, kNExp }, s1{};
    if (split) {
        const int n1 = std::min(kNExp, std::max(0, (int) std::lround(moe_split * kNExp)));
        const int lo1 = kNExp - n1;
        s0 = Shard{ 0, kNhead / 2, 0, kNkv / 2, 0, lo1 };
        s1 = Shard{ kNhead / 2, kNhead / 2, kNkv / 2, kNkv / 2, lo1, kNExp };
        if (g_fsplit > 0) {   // P8 F-split: every expert on both cards, F slices [0, F0) and [F0, F)
            s0 = Shard{ 0, kNhead / 2, 0, kNkv / 2, 0, kNExp, g_fsplit };
            s1 = Shard{ kNhead / 2, kNhead / 2, kNkv / 2, kNkv / 2, 0, kNExp, kF - g_fsplit };
        }
    }
    unsigned * sb = (unsigned *) dev_alloc(0, 256, true);
    unsigned * err = (unsigned *) dev_alloc(0, 256, true);
    ik_wire_unit * xs0 = (ik_wire_unit *) dev_alloc(0, (size_t) kNX * kSlotUnits * sizeof(ik_wire_unit), true);
    ik_wire_unit * xm1 = (ik_wire_unit *) dev_alloc(0, (size_t) kNX * kSlotUnits * sizeof(ik_wire_unit), true);
    std::vector<int32_t> pos(T);
    for (int t = 0; t < T; ++t) {
        pos[t] = nkv - T + t;
    }
    Card c0, c1;
    build_card(c0, 0, s0, T, nkv, H, hc, pos, sb, err, xs0, xm1);
    if (split) {
        build_card(c1, 1, s1, T, nkv, H, hc, pos, sb, err, nullptr, nullptr);
    }
    Card * cards[2] = { &c0, &c1 };
    const int ncard = split ? 2 : 1;
    const std::vector<bool> full = visit_full_kinds();
    const unsigned base = 128u;
    CHECK(hipSetDevice(0));
    CHECK(hipMemcpy(sb, &base, sizeof(base), hipMemcpyHostToDevice));
    for (int i = 0; i < ncard; ++i) {
        Card & c = *cards[i];
        CHECK(hipSetDevice(c.dev));
        CHECK(hipMemcpy(c.x[0], H.x0.data(), (size_t) T * kD * sizeof(float), hipMemcpyHostToDevice));
        for (int k = 0; k < kVisits; ++k) {
            CHECK(hipMemset(c.vk[k].conv, 0, c.vk[k].conv_bytes));
        }
        begin_step(c);
    }
    x0t.assign(kVisits, {});
    x1t.assign(kVisits, {});
    for (int i = 0; i < ncard; ++i) {
        cards[i]->mid_on = true;
    }
    for (int v = 0; v < kVisits; ++v) {
        for (int i = 0; i < ncard; ++i) {
            cards[i]->mat_visit = -1;
            cards[i]->mid_visit = -1;
        }
        run_visit(c0, split ? c1 : c0, mode, v, full[v]);
        if (split) {
            run_visit(c1, c0, mode, v, full[v]);
        }
        for (int i = 0; i < ncard; ++i) {
            sync_card(*cards[i]);
        }
        check_err(err);
        // the output stream of visit mat_visit is final after this visit (fused: written by the next visit's post mix)
        for (int i = 0; i < ncard; ++i) {
            const Card & c = *cards[i];
            if (c.mat_visit >= 0 && c.mat_visit < kVisits) {
                (i == 0 ? x0t : x1t)[c.mat_visit] = download_f(c, c.mat_ptr, (size_t) T * kD);
            }
            if (c.mid_visit >= 0) {
                (i == 0 ? x0t : x1t)[c.mid_visit] = c.mid_host;
            }
        }
    }
    for (int i = 0; i < ncard; ++i) {
        flush_pend(*cards[i]);
    }
    for (int i = 0; i < ncard; ++i) {
        sync_card(*cards[i]);
        (i == 0 ? x0t : x1t)[kVisits - 1] = download_f(*cards[i], cards[i]->cur, (size_t) T * kD);
    }
    for (int i = 0; i < ncard; ++i) {
        CHECK(hipSetDevice(cards[i]->dev));
        CHECK(hipStreamDestroy(cards[i]->st));
    }
    free_all();
}

// --check 2: rel_rms of x vs single after every visit, for the selected wire
void run_check2(int T, int nkv, double moe_split, const Host & H, const HostCache (&hc)[2]) {
    std::vector<std::vector<float>> s0, s1, p0, p1;
    trajectory(Mode::kSingle, T, nkv, moe_split, H, hc, s0, s1);
    trajectory(Mode::kSplit, T, nkv, moe_split, H, hc, p0, p1);
    const std::vector<bool> full = visit_full_kinds();
    printf("# check 2: x after every visit vs single (eager, one step), wire=%s, T=%d nkv=%d moe_split=%.3f\n",
           g_wire ? "f32" : "ml16_12", T, nkv, moe_split);
    for (int v = 0; v < kVisits; ++v) {
        const bool same = std::memcmp(p0[v].data(), p1[v].data(), p0[v].size() * sizeof(float)) == 0;
        printf("visit %2d %s rel_rms dev0=%.3e dev1=%.3e x_identical=%s\n", v, full[v] ? "full" : "swa ",
               rel_rms(p0[v], s0[v]), rel_rms(p1[v], s0[v]), same ? "yes" : "NO");
    }
    fflush(stdout);
}

// ---- P5: two-card pipeline. dev0 runs visits [0, S) of each micro-batch, dev1 runs visits [S, 48). Micro-batches of
// Tm = 16 / M tokens. Boundary: dev0 flushes the pending FFN post conv, encodes its x (and PRE when S <= 30) as f32
// units (lossless: 3 floats per 16 B unit) into its slot; dev1 polls the slot (bounded, error word), decodes into its
// x / PRE. Slots are per (step, micro-batch, kind): no reuse, so steps can be queued without host sync. Seq base per
// step (device word, 128 * step); the slot seq is base + kind + 1.
struct Pipe {
    Card c0, c1;
    ik_wire_unit * bs0 = nullptr;   // dev0 fine-grained boundary slots: ((step * M + mb) * kPipeKinds + kind) * kSlotUnits
    unsigned * sbarr = nullptr;     // dev0 fine-grained: seq base per step
    float * x0dev = nullptr;        // dev0: the input rows (kTMax x kD)
    int S = 24, M = 2, Tm = 8;
    std::vector<bool> full;
};
struct PipeEv {
    hipEvent_t a0 = nullptr, b0 = nullptr, a1 = nullptr, b1 = nullptr;
};
struct PipeTime {
    double wall_ms = 0, busy0 = 0, busy1 = 0;
};

ik_wire_unit * pipe_slot(const Pipe & p, int step, int m, int kind) {
    return p.bs0 + ((size_t) (step * p.M + m) * kPipeKinds + kind) * kSlotUnits;
}

Pipe build_pipe(int S, int M, int Tm, int nkv, int max_steps, const Host & H, const HostCache (&hc)[2]) {
    Pipe p;
    p.S = S;
    p.M = M;
    p.Tm = Tm;
    p.full = visit_full_kinds();
    const int total = M * Tm;
    const Shard sh{ 0, kNhead, 0, kNkv, 0, kNExp };
    unsigned * err = (unsigned *) dev_alloc(0, 256, true);
    p.sbarr = (unsigned *) dev_alloc(0, (size_t) max_steps * sizeof(unsigned), true);
    std::vector<unsigned> base((size_t) max_steps);
    for (int s = 0; s < max_steps; ++s) {
        base[(size_t) s] = 128u * (unsigned) s;
    }
    CHECK(hipSetDevice(0));
    CHECK(hipMemcpy(p.sbarr, base.data(), base.size() * sizeof(unsigned), hipMemcpyHostToDevice));
    p.bs0 = (ik_wire_unit *) dev_alloc(0, (size_t) max_steps * M * kPipeKinds * kSlotUnits * sizeof(ik_wire_unit), true);
    p.x0dev = fbuf(0, (size_t) kTMax * kD);
    CHECK(hipMemcpy(p.x0dev, H.x0.data(), (size_t) kTMax * kD * sizeof(float), hipMemcpyHostToDevice));
    auto pos_of = [&](int m) {
        std::vector<int32_t> pos((size_t) Tm);
        for (int t = 0; t < Tm; ++t) {
            pos[(size_t) t] = nkv - total + m * Tm + t;
        }
        return pos;
    };
    build_card(p.c0, 0, sh, Tm, nkv, H, hc, pos_of(0), p.sbarr, err, nullptr, nullptr);
    build_card(p.c1, 1, sh, Tm, nkv, H, hc, pos_of(0), p.sbarr, err, nullptr, nullptr);
    p.c1.wo_route_pm = false;   // dev1: WO gemv + ikf_post_mix_ms (the split-mode route), see Card::wo_route_pm
    for (int m = 0; m < M; ++m) {
        p.c0.posmb[m] = dev_upload(0, pos_of(m));
        p.c1.posmb[m] = dev_upload(1, pos_of(m));
        p.c1.yo[m] = fbuf(1, (size_t) Tm * kD);
    }
    return p;
}

void free_pipe(Pipe & p) {
    CHECK(hipSetDevice(0));
    CHECK(hipStreamDestroy(p.c0.st));
    CHECK(hipSetDevice(1));
    CHECK(hipStreamDestroy(p.c1.st));
    free_all();
}

// engine handoff at the cut S, per (step, micro-batch), dev0 -> dev1: x (kind 0), PRE when S <= 30 (kind 1), and the
// nbh attention-residual blocks BS[0..nbh) entering visit S (kinds 2 + i). Same f32 mailbox format for all of them.
void send_handoff(Pipe & p, int m, int step, const unsigned * sbp, int nbh) {
    Card & c0 = p.c0;
    const int Tm = p.Tm, S = p.S;
    CHECK(hipSetDevice(0));
    hipLaunchKernelGGL(xl_encode_f32_kernel, dim3(Tm), dim3(256), 0, c0.st, c0.cur, pipe_slot(p, step, m, 0), sbp, 0u);
    if (S <= 30) {
        hipLaunchKernelGGL(xl_encode_f32_kernel, dim3(Tm), dim3(256), 0, c0.st, c0.PRE, pipe_slot(p, step, m, 1), sbp, 1u);
    }
    for (int i = 0; i < nbh; ++i) {
        hipLaunchKernelGGL(xl_encode_f32_kernel, dim3(Tm), dim3(256), 0, c0.st, c0.BSb[i], pipe_slot(p, step, m, 2 + i), sbp,
                           (unsigned) (2 + i));
    }
}

void recv_handoff(Pipe & p, int m, int step, const unsigned * sbp, int nbh) {
    Card & c1 = p.c1;
    const int Tm = p.Tm, S = p.S;
    (void) m;
    CHECK(hipSetDevice(1));
    hipLaunchKernelGGL(xl_poll_kernel, dim3(1), dim3(1024), 0, c1.st, (const ik_wire_v4u *) pipe_slot(p, step, m, 0),
                       (ik_wire_v4u *) c1.xr, (unsigned) (Tm * (kD / 3)), sbp, 0u, c1.err, kErrRemote, c1.ts);
    hipLaunchKernelGGL(xl_decode_f32_kernel, dim3(Tm), dim3(256), 0, c1.st, (const ik_wire_unit *) c1.xr, c1.x[0]);
    if (S <= 30) {
        hipLaunchKernelGGL(xl_poll_kernel, dim3(1), dim3(1024), 0, c1.st, (const ik_wire_v4u *) pipe_slot(p, step, m, 1),
                           (ik_wire_v4u *) c1.xr, (unsigned) (Tm * (kD / 3)), sbp, 1u, c1.err, kErrRemote, c1.ts);
        hipLaunchKernelGGL(xl_decode_f32_kernel, dim3(Tm), dim3(256), 0, c1.st, (const ik_wire_unit *) c1.xr, c1.PRE);
    }
    for (int i = 0; i < nbh; ++i) {
        hipLaunchKernelGGL(xl_poll_kernel, dim3(1), dim3(1024), 0, c1.st, (const ik_wire_v4u *) pipe_slot(p, step, m, 2 + i),
                           (ik_wire_v4u *) c1.xr, (unsigned) (Tm * (kD / 3)), sbp, (unsigned) (2 + i), c1.err, kErrRemote, c1.ts);
        hipLaunchKernelGGL(xl_decode_f32_kernel, dim3(Tm), dim3(256), 0, c1.st, (const ik_wire_unit *) c1.xr, c1.BSb[i]);
    }
}

// queues steps [step0, step0 + n) without host syncs: per (step, micro-batch) dev0 segment, then dev1 segment
void enqueue_pipe(Pipe & p, int step0, int n, std::vector<PipeEv> & evs) {
    Card & c0 = p.c0, & c1 = p.c1;
    const int Tm = p.Tm, S = p.S, M = p.M;
    for (int s = step0; s < step0 + n; ++s) {
        const unsigned * sbp = p.sbarr + s;
        for (int m = 0; m < M; ++m) {
            PipeEv ev;
            CHECK(hipSetDevice(0));
            CHECK(hipEventCreate(&ev.a0));
            CHECK(hipEventCreate(&ev.b0));
            CHECK(hipEventRecord(ev.a0, c0.st));
            c0.pos = c0.posmb[m];
            CHECK(hipMemcpyAsync(c0.x[0], p.x0dev + (size_t) m * Tm * kD, (size_t) Tm * kD * sizeof(float),
                                 hipMemcpyDeviceToDevice, c0.st));
            begin_step(c0);
            for (int v = 0; v < S; ++v) {
                run_visit(c0, c1, Mode::kSingle, v, p.full[v]);
            }
            flush_pend(c0);
            const int nbh = c0.nb;   // engine nb at the cut (blocks entering visit S)
            send_handoff(p, m, s, sbp, nbh);
            CHECK(hipEventRecord(ev.b0, c0.st));

            CHECK(hipSetDevice(1));
            CHECK(hipEventCreate(&ev.a1));
            CHECK(hipEventCreate(&ev.b1));
            CHECK(hipEventRecord(ev.a1, c1.st));
            recv_handoff(p, m, s, sbp, nbh);
            c1.pos = c1.posmb[m];
            begin_step(c1);
            c1.nb = nbh;
            for (int v = S; v < kVisits; ++v) {
                run_visit(c1, c0, Mode::kSingle, v, p.full[v]);
            }
            flush_pend(c1);
            CHECK(hipSetDevice(1));
            CHECK(hipMemcpyAsync(c1.yo[m], c1.cur, (size_t) Tm * kD * sizeof(float), hipMemcpyDeviceToDevice, c1.st));
            CHECK(hipEventRecord(ev.b1, c1.st));
            evs.push_back(ev);
        }
    }
}

// queues n steps from step0 and waits for both cards: host clock wall time and per-card busy (event pairs per micro-batch)
PipeTime time_pipe(Pipe & p, int step0, int n) {
    std::vector<PipeEv> evs;
    const auto t0 = std::chrono::steady_clock::now();
    enqueue_pipe(p, step0, n, evs);
    CHECK(hipSetDevice(0));
    CHECK(hipStreamSynchronize(p.c0.st));
    CHECK(hipSetDevice(1));
    CHECK(hipStreamSynchronize(p.c1.st));
    const auto t1 = std::chrono::steady_clock::now();
    check_err(p.c0.err);
    PipeTime r;
    r.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    for (const PipeEv & e : evs) {
        float ms = 0.f;
        CHECK(hipEventElapsedTime(&ms, e.a0, e.b0));
        r.busy0 += ms;
        CHECK(hipEventElapsedTime(&ms, e.a1, e.b1));
        r.busy1 += ms;
        CHECK(hipEventDestroy(e.a0));
        CHECK(hipEventDestroy(e.b0));
        CHECK(hipEventDestroy(e.a1));
        CHECK(hipEventDestroy(e.b1));
    }
    return r;
}

// --check pipe: one step of the pipeline vs single mode at T = M * Tm (fresh state, same inputs and positions)
void run_pipe_check(int S, int M, int Tm, int nkv, const Host & H, const HostCache (&hc)[2]) {
    Pipe p = build_pipe(S, M, Tm, nkv, 1, H, hc);
    std::vector<PipeEv> evs;
    enqueue_pipe(p, 0, 1, evs);
    CHECK(hipSetDevice(0));
    CHECK(hipStreamSynchronize(p.c0.st));
    CHECK(hipSetDevice(1));
    CHECK(hipStreamSynchronize(p.c1.st));
    check_err(p.c0.err);
    std::vector<float> x;
    for (int m = 0; m < M; ++m) {
        std::vector<float> ym((size_t) Tm * kD);
        CHECK(hipSetDevice(1));
        CHECK(hipMemcpy(ym.data(), p.c1.yo[m], ym.size() * sizeof(float), hipMemcpyDeviceToHost));
        x.insert(x.end(), ym.begin(), ym.end());
    }
    free_pipe(p);
    const Result ref = run_config(Mode::kSingle, M * Tm, nkv, 0.0, 1, 0, false, H, hc);
    double maxabs = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        maxabs = std::max(maxabs, (double) std::fabs(x[i] - ref.x0[i]));
    }
    printf("# check pipe: S=%d M=%d T_micro=%d nkv=%d: x after 48 visits vs single T=%d: rel_rms=%.3e max_abs=%.3e\n", S, M, Tm,
           nkv, M * Tm, rel_rms(x, ref.x0), maxabs);
    fflush(stdout);
}

// pipeline sweep row: steady-state time per step (wall / n) and per-card busy fraction, vs single references
void run_pipe_sweep(const std::vector<int> & splits, const std::vector<int> & micros, const std::vector<int> & nkvs,
                    int warmup, int iters, bool use_graph, const Host & H) {
    printf("mode,nkv_full,pipe_split,micro,t_micro,pipe_step_ms,busy_dev0,busy_dev1,single_T16_ms,single_Tmicro_x_M_ms,"
           "speedup_vs_single16,steps\n");
    for (int nkv : nkvs) {
        HostCache hc[2];
        hc[0].k = gen_cache(kSwaKv, 777u);
        hc[0].v = gen_cache(kSwaKv, 778u);
        hc[1].k = gen_cache((size_t) nkv, 779u);
        hc[1].v = gen_cache((size_t) nkv, 780u);
        const Result r16 = run_config(Mode::kSingle, kTMax, nkv, 0.0, iters, warmup, use_graph, H, hc);
        for (int M : micros) {
            const int Tm = kTMax / M;
            const Result rt = run_config(Mode::kSingle, Tm, nkv, 0.0, iters, warmup, use_graph, H, hc);
            for (int S : splits) {
                Pipe p = build_pipe(S, M, Tm, nkv, warmup + iters, H, hc);
                time_pipe(p, 0, warmup);
                const PipeTime t = time_pipe(p, warmup, iters);
                const double step = t.wall_ms / iters;
                printf("pipe,%d,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%d\n", nkv, S, M, Tm, step, t.busy0 / t.wall_ms,
                       t.busy1 / t.wall_ms, r16.step_ms, rt.step_ms * M, r16.step_ms / step, iters);
                fflush(stdout);
                free_pipe(p);
            }
        }
    }
}

// --check pipe2: per-visit trace of one pipeline run (eager, a sync after every visit call). out[v] = x after visit v in
// the T order (micro-batch m at rows [m*Tm, (m+1)*Tm)). dev0 records its visits, the flushed x at the handoff (visit S-1),
// and dev1 records the rest. S = 48 keeps every visit on dev0 (control: no handoff except the copy to dev1).
void pipe_traj(int S, int M, int Tm, int nkv, const Host & H, const HostCache (&hc)[2], std::vector<std::vector<float>> & out) {
    Pipe p = build_pipe(S, M, Tm, nkv, 1, H, hc);
    Card & c0 = p.c0, & c1 = p.c1;
    out.assign(kVisits, std::vector<float>((size_t) M * Tm * kD, 0.0f));
    c0.mid_on = c1.mid_on = true;
    auto sync = [&](int dev) {
        CHECK(hipSetDevice(dev));
        CHECK(hipStreamSynchronize(dev == 0 ? c0.st : c1.st));
    };
    auto place = [&](int v, int m, const std::vector<float> & h) {
        if (v < 0 || v >= kVisits || m < 0 || m >= M || h.size() != (size_t) Tm * kD) {
            fprintf(stderr, "pipe_traj: bad record v=%d m=%d floats=%zu\n", v, m, h.size());
            exit(1);
        }
        std::copy(h.begin(), h.end(), out[(size_t) v].begin() + (size_t) m * Tm * kD);
    };
    auto put = [&](int v, int m, const float * ptr, int dev) {
        sync(dev);
        std::vector<float> h((size_t) Tm * kD);
        CHECK(hipSetDevice(dev));
        CHECK(hipMemcpy(h.data(), ptr, h.size() * sizeof(float), hipMemcpyDeviceToHost));
        place(v, m, h);
    };
    for (int m = 0; m < M; ++m) {
        c0.pos = c0.posmb[m];
        CHECK(hipSetDevice(0));
        CHECK(hipMemcpyAsync(c0.x[0], p.x0dev + (size_t) m * Tm * kD, (size_t) Tm * kD * sizeof(float), hipMemcpyDeviceToDevice,
                             c0.st));
        begin_step(c0);
        for (int v = 0; v < S; ++v) {
            run_visit(c0, c1, Mode::kSingle, v, p.full[v]);
            sync(0);
            if (c0.mat_visit >= 0) {
                put(c0.mat_visit, m, c0.mat_ptr, 0);
            }
            if (c0.mid_visit >= 0) {
                place(c0.mid_visit, m, c0.mid_host);
                c0.mid_visit = -1;
            }
        }
        flush_pend(c0);
        sync(0);
        if (S >= 1) {
            put(S - 1, m, c0.cur, 0);
        }
        const int nbh = c0.nb;   // engine nb at the cut (blocks entering visit S)
        send_handoff(p, m, 0, p.sbarr, nbh);
        sync(0);

        recv_handoff(p, m, 0, p.sbarr, nbh);
        sync(1);
        check_err(p.c0.err);
        c1.pos = c1.posmb[m];
        begin_step(c1);
        c1.nb = nbh;
        for (int v = S; v < kVisits; ++v) {
            run_visit(c1, c0, Mode::kSingle, v, p.full[v]);
            sync(1);
            if (c1.mat_visit >= 0) {
                put(c1.mat_visit, m, c1.mat_ptr, 1);
            }
            if (c1.mid_visit >= 0) {
                place(c1.mid_visit, m, c1.mid_host);
                c1.mid_visit = -1;
            }
        }
        flush_pend(c1);
        sync(1);
        put(kVisits - 1, m, c1.cur, 1);
    }
    check_err(p.c0.err);
    free_pipe(p);
}

// rel_rms of the pipeline's x after every visit vs single T = 16 (the same inputs and positions), and the S = 48 control
void run_pipe_check2(int S, int M, int nkv, const Host & H, const HostCache (&hc)[2]) {
    const int Tm = kTMax / M;
    if (M < 1 || Tm * M != kTMax || S < 1 || S > kVisits) {
        fprintf(stderr, "pipe2: need M >= 1 dividing T=%d and 1 <= S <= %d (got S=%d M=%d)\n", kTMax, kVisits, S, M);
        exit(1);
    }
    std::vector<std::vector<float>> s0, s1, pz, cz;
    trajectory(Mode::kSingle, kTMax, nkv, 0.0, H, hc, s0, s1);
    fprintf(stderr, "pipe2: single trajectory done\n");
    pipe_traj(S, M, Tm, nkv, H, hc, pz);
    fprintf(stderr, "pipe2: pipe done (S=%d M=%d)\n", S, M);
    pipe_traj(kVisits, M, Tm, nkv, H, hc, cz);
    fprintf(stderr, "pipe2: control done\n");
    const std::vector<bool> full = visit_full_kinds();
    printf("# check pipe2: S=%d M=%d T_micro=%d nkv=%d; rel_rms of x vs single T=%d after every visit (control: S=48)\n", S, M,
           Tm, nkv, kTMax);
    printf("visit kind | pipe rel_rms | control rel_rms | note\n");
    fflush(stdout);
    for (int v = 0; v < kVisits; ++v) {
        const char * note = v == S - 1 ? "dev0 output (before the handoff)" : v == S ? "first dev1 visit" : "";
        printf("%5d %s | %12.3e | %12.3e | %s\n", v, full[v] ? "full" : "swa ", rel_rms(pz[v], s0[v]), rel_rms(cz[v], s0[v]),
               note);
    }
    fflush(stdout);
}

}  // namespace

int main(int argc, char ** argv) {
    int iters = 10, warmup = 2, graph = 1, check = 0, check_pipe = 0;
    std::vector<int> pipe_splits = { 24 }, micros = { 2 };
    bool want_pipe = false;
    std::vector<int> Ts = { 1, 4 };
    std::vector<int> nkvs = { 4096, 32768, 147456 };
    std::vector<double> moes = { 0.25, 0.32 };
    bool want_single = true, want_split = true, want_nowire = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const bool has_next = i + 1 < argc;
        if (a == "--iters" && has_next) {
            iters = atoi(argv[++i]);
        } else if (a == "--warmup" && has_next) {
            warmup = atoi(argv[++i]);
        } else if (a == "--graph" && has_next) {
            graph = atoi(argv[++i]);
        } else if (a == "--fsplit" && has_next) {
            g_fsplit = atoi(argv[++i]);
            if (g_fsplit != 0 && (g_fsplit % 128 != 0 || g_fsplit < 128 || g_fsplit > kF - 128)) {
                fprintf(stderr, "--fsplit F0 must be 0 or a multiple of 128 in [128, %d]\n", kF - 128);
                return 1;
            }
        } else if (a == "--moe-wmma-t" && has_next) {
            g_moe_wmma_t = atoi(argv[++i]);
        } else if (a == "--check" && has_next) {
            const std::string cv = argv[++i];
            if (cv == "pipe") {
                check_pipe = 1;
            } else if (cv == "pipe2") {
                check_pipe = 2;
            } else {
                check = atoi(cv.c_str());
            }
        } else if (a == "--pipe-split" && has_next) {
            pipe_splits = parse_list(argv[++i], "--pipe-split");
        } else if (a == "--micro" && has_next) {
            micros = parse_list(argv[++i], "--micro");
        } else if (a == "--xchg" && has_next) {
            const std::string x = argv[++i];
            if (x == "basic") {
                g_xchg = 0;
            } else if (x == "fused") {
                g_xchg = 1;
            } else {
                fprintf(stderr, "--xchg accepts basic or fused\n");
                return 1;
            }
        } else if (a == "--xblocks" && has_next) {
            g_xblocks = atoi(argv[++i]);
        } else if (a == "--pull" && has_next) {
            const std::string x = argv[++i];
            if (x == "copy") {
                g_pull = 0;
            } else if (x == "direct") {
                g_pull = 1;
            } else {
                fprintf(stderr, "--pull accepts copy or direct\n");
                return 1;
            }
        } else if (a == "--path" && has_next) {
            const std::string x = argv[++i];
            if (x == "fused") {
                g_path = 0;
            } else if (x == "unfused") {
                g_path = 1;
            } else {
                fprintf(stderr, "--path accepts fused or unfused\n");
                return 1;
            }
        } else if (a == "--stages" && has_next) {
            g_stages = atoi(argv[++i]);
        } else if (a == "--wire" && has_next) {
            const std::string w = argv[++i];
            if (w == "ml16_12") {
                g_wire = 0;
            } else if (w == "f32") {
                g_wire = 1;
            } else {
                fprintf(stderr, "--wire accepts ml16_12 or f32\n");
                return 1;
            }
        } else if (a == "--T" && has_next) {
            Ts = parse_list(argv[++i], "--T");
        } else if (a == "--nkv-full" && has_next) {
            nkvs = parse_list(argv[++i], "--nkv-full");
        } else if (a == "--moe-split" && has_next) {
            moes = parse_flist(argv[++i], "--moe-split");
        } else if (a == "--mode" && has_next) {
            const std::string m = std::string(",") + argv[++i] + ",";
            want_single = m.find(",single,") != std::string::npos;
            want_split = m.find(",split,") != std::string::npos;
            want_nowire = m.find(",split-nowire,") != std::string::npos;
            want_pipe = m.find(",pipe,") != std::string::npos;
            if (!want_single && !want_split && !want_nowire && !want_pipe) {
                fprintf(stderr, "--mode accepts single, split, split-nowire\n");
                return 1;
            }
        } else {
            fprintf(stderr, "usage: %s [--iters N] [--warmup N] [--T list] [--nkv-full list] [--moe-split list] "
                            "[--mode list] [--graph 0|1]\n", argv[0]);
            return 1;
        }
    }
    if (iters < 1 || warmup < 0 || (graph != 0 && graph != 1)) {
        fprintf(stderr, "--iters >= 1, --warmup >= 0, --graph 0|1\n");
        return 1;
    }
    for (int T : Ts) {
        if (T < 1 || T > kTMax) {
            fprintf(stderr, "--T must be in 1..%d\n", kTMax);
            return 1;
        }
    }
    // ikf_moe_wmma -> rfp_moe_wmma picks the variant from these env vars: set the router config's values unless given
    setenv("IKF_MOE_V2", "1", 0);
    setenv("IKF_MOE_FP4LUT", "1", 0);
    setenv("RDNA4_NVFP4_W16", "1", 0);
    if (g_xblocks < 1 || g_xblocks > kMaxBlk) {
        fprintf(stderr, "--xblocks must be in 1..%d\n", kMaxBlk);
        return 1;
    }
    if (g_xchg == 1 && g_wire == 1) {
        fprintf(stderr, "--xchg fused supports --wire ml16_12 only\n");
        return 1;
    }
    if (ik_wire_row_units(kD) != kUnits) {
        fprintf(stderr, "wire unit count mismatch\n");
        return 1;
    }

    int ndev = 0;
    CHECK(hipGetDeviceCount(&ndev));
    if (ndev < 2) {
        fprintf(stderr, "need two devices, found %d\n", ndev);
        return 1;
    }
    for (int d = 0; d < 2; d++) {
        hipDeviceProp_t prop;
        CHECK(hipGetDeviceProperties(&prop, d));
        printf("# dev %d: %s (%s, %d CUs)\n", d, prop.name, prop.gcnArchName, prop.multiProcessorCount);
    }
    int can = 0;
    CHECK(hipDeviceCanAccessPeer(&can, 1, 0));
    const bool single_only = want_single && !want_split && !want_nowire && !want_pipe && !check && !check_pipe;
    if (!can && single_only) {
        // single mode runs on device 0 only: e.g. HIP_VISIBLE_DEVICES=1,0 to time the 9070 alone (the R9700 cannot reach it)
        printf("# device 1 cannot access device 0: single mode only, peer access not enabled\n");
    } else if (!can) {
        fprintf(stderr, "device 1 cannot access device 0\n");
        return 1;
    }
    const hipError_t pe = can ? (hipSetDevice(1), hipDeviceEnablePeerAccess(0, 0)) : hipSuccess;
    if (pe != hipSuccess && pe != hipErrorPeerAccessAlreadyEnabled) {
        fprintf(stderr, "hipDeviceEnablePeerAccess(0) on device 1: %s\n", hipGetErrorString(pe));
        return 1;
    }
    printf("# iters=%d warmup=%d graph=%d ml16_12 wire, %d visits (8 full, 40 SWA), kUnits=%d\n", iters, warmup, graph,
           kVisits, kUnits);
    printf("mode,T,nkv_full,moe_split,step_ms,visit_full_us,visit_swa_us,dev0_us,dev1_us,xchg1_us,xchg2_us,"
           "xchg1_dev1_us,xchg2_dev1_us,rel_rms,x_identical,steps\n");
    fflush(stdout);

    Host H;
    gen_host(H);
    if (check_pipe == 2) {
        const int M = micros[0];
        if (M < 1 || M > 16 || kTMax % M != 0) {
            fprintf(stderr, "--micro must divide %d\n", kTMax);
            return 1;
        }
        HostCache hc[2];
        hc[0].k = gen_cache(kSwaKv, 777u);
        hc[0].v = gen_cache(kSwaKv, 778u);
        hc[1].k = gen_cache((size_t) nkvs[0], 779u);
        hc[1].v = gen_cache((size_t) nkvs[0], 780u);
        run_pipe_check2(pipe_splits[0], M, nkvs[0], H, hc);
        return 0;
    }
    if (check_pipe == 1) {
        for (int M : micros) {
            if (M < 1 || M > 16 || kTMax % M != 0) {
                fprintf(stderr, "--micro must divide %d\n", kTMax);
                return 1;
            }
        }
        HostCache hc[2];
        hc[0].k = gen_cache(kSwaKv, 777u);
        hc[0].v = gen_cache(kSwaKv, 778u);
        hc[1].k = gen_cache((size_t) nkvs[0], 779u);
        hc[1].v = gen_cache((size_t) nkvs[0], 780u);
        run_pipe_check(pipe_splits[0], micros[0], kTMax / micros[0], nkvs[0], H, hc);
        return 0;
    }
    if (want_pipe) {
        for (int M : micros) {
            if (M < 1 || M > 16 || kTMax % M != 0) {
                fprintf(stderr, "--micro must divide %d\n", kTMax);
                return 1;
            }
        }
        run_pipe_sweep(pipe_splits, micros, nkvs, warmup, iters, graph != 0, H);
        return 0;
    }
    if (check) {
        g_stages = 1;
        // --check 1: stage-by-stage single vs split for visit 0 (SWA) and 5 (full), first T / nkv / moe value
        HostCache hc[2];
        hc[0].k = gen_cache(kSwaKv, 777u);
        hc[0].v = gen_cache(kSwaKv, 778u);
        hc[1].k = gen_cache((size_t) nkvs[0], 779u);
        hc[1].v = gen_cache((size_t) nkvs[0], 780u);
        if (check == 2) {
            run_check2(Ts[0], nkvs[0], moes[0], H, hc);
        } else {
            run_check(Ts[0], nkvs[0], moes[0], H, hc);
        }
        return 0;
    }
    bool bad = false;
    const bool use_graph = graph != 0;
    for (int T : Ts) {
        for (int nkv : nkvs) {
            HostCache hc[2];
            hc[0].k = gen_cache(kSwaKv, 777u);
            hc[0].v = gen_cache(kSwaKv, 778u);
            hc[1].k = gen_cache((size_t) nkv, 779u);
            hc[1].v = gen_cache((size_t) nkv, 780u);
            const Result ref = run_config(Mode::kSingle, T, nkv, 0.0, iters, warmup, use_graph, H, hc);
            for (double moe : moes) {
                if (want_single) {
                    print_row("single", T, nkv, moe, ref, 0.0, "na", false);
                    if (g_stages && !want_split) {   // single only: the stage table's single column (dev columns repeat it)
                        printf("# stages (single only) T=%d nkv=%d\n", T, nkv);
                        print_stages(ref, ref);
                    }
                }
                if (want_split) {
                    const Result r = run_config(Mode::kSplit, T, nkv, moe, iters, warmup, use_graph, H, hc);
                    if (!r.identical) {
                        bad = true;
                    }
                    print_row("split", T, nkv, moe, r, rel_rms(r.x0, ref.x0), r.identical ? "yes" : "NO", true);
                    if (g_stages) {
                        printf("# stages T=%d nkv=%d moe_split=%.3f wire=%s\n", T, nkv, moe, g_wire ? "f32" : "ml16_12");
                        print_stages(ref, r);
                        if (g_xchg == 1) {
                            print_xph(r);
                        }
                    }
                }
                if (want_nowire) {
                    const Result r = run_config(Mode::kNowire, T, nkv, moe, iters, warmup, use_graph, H, hc);
                    print_row("split-nowire", T, nkv, moe, r, rel_rms(r.x0, ref.x0), r.identical ? "yes" : "NO", true);
                }
                fflush(stdout);
            }
        }
    }
    if (bad) {
        fprintf(stderr, "split x is not bit-identical on both cards\n");
        return 3;
    }
    return 0;
}
