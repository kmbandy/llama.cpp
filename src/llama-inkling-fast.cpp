// Host engine for the Inkling-2 fast path (arch inkling2_loop). Schedule transcribed from
// src/models/inkling2.cpp (build_layer, build_output) and src/models/inkling2-loop.cpp (graph).
//
// Device work goes to ggml/src/ggml-cuda/inkling/*.cu through ggml_backend_reg_get_proc_address (libllama has no
// HIP headers). The ABI structs below mirror ggml/src/ggml-cuda/inkling/inkling-fast.h; keep them in sync.

#include "llama-inkling-fast.h"

#define IKF_FAIL_NULL do { LLAMA_LOG_ERROR("inkling fast path: step failed at %s:%d\n", __FILE__, __LINE__); return nullptr; } while (0)

#include "llama-batch.h"
#include "llama-context.h"
#include "llama-dspark-fast.h"
#include "llama-dflash2-fast.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"
#include "llama-vocab.h"
#include "models/models.h"

#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <dlfcn.h>
#include <map>
#include <memory>
#include <atomic>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <ucontext.h>

namespace {

constexpr int IKF_MAX_CHUNK   = 4096;  // == IKF_MAX_CHUNK in inkling-fast.h (keep in sync); 2048 -> 4096 (TP2 prefill overlap: 2048-row sub-chunks)
constexpr int IKF_MAX_STATES  = 8;     // == IKF_MAX_STATES in inkling-fast.h
constexpr int IKF_HEAD_GROUP  = 64;    // output rows per LM-head group (bounds the logits scratch)
constexpr int IKF_GRAPH_T_MAX = 16;    // batches 2..IKF_GRAPH_T_MAX are graph-replayed (IKF_GRAPH_MULTI, default on)
constexpr int IKF_MS_T        = 32;    // == IKF_MS_T in inkling-fast.h: table capacity (runtime cap: ikf_t_fast())
constexpr int IKF_GRAPH_KEY_T = IKF_MS_T + 1;   // graph / program key stride: > any graphed Tc and n_out (<= Tc)
constexpr int IKF_MAX_SEQ     = 16;    // sequences one engine serves
constexpr int IKF_SWA_SLACK   = 64;    // IKF_VR_SWASTAGE: SWA ring rows per sequence beyond n_swa (>= max batch rows + 1)
constexpr int IKF_W_BF16      = 0;     // == IKF_W_BF16 in inkling-fast.h
constexpr int IKF_W_F32       = 1;     // == IKF_W_F32 in inkling-fast.h
constexpr int IKF_W_ML8       = 2;     // == IKF_W_ML8 in inkling-fast.h (GGML_TYPE_ML8_FP8 after ikf_ml8_repack)
constexpr int IKF_KV_BF16     = 0;     // == IKF_KV_BF16 in inkling-fast.h
constexpr int IKF_KV_ML8_4    = 1;     // == IKF_KV_ML8_4 in inkling-fast.h
// ML8_4 block bytes for sc fp16 scales per 256-value block (== ikf_ml8_layout<SC>::BLK in inkling-fast.h): 2*sc + 160.
// Row bytes per position per K (or V) = 4 blocks: 656 (sc = 2, default) or 648 (sc = 1, IKF_KV_SCALES=1).
constexpr int ikf_ml8_blk(int sc) { return 2 * sc + 160; }

// IKF_T_MAX (1..IKF_MS_T, default IKF_MS_T): largest batch on the decode path (device MS table, per-token decode
// attention, per-sequence state indexed on device). T <= cap: decode path; T > cap: prefill path (one host sequence,
// GEMM / flash prefill kernels). With IKF_T_MAX=16 the routing is the one the engine had when IKF_MS_T was 16.
// Batches of 17..cap tokens use the per-token decode attention (multi = 1), the prefill GEMM / MoE / router ops (all
// valid for any T) and the unfused post conv + mix (the fused ikf_post_mix has a grid barrier, kept at T <= 16).
static int ikf_t_fast() {
    static const int v = [] {
        const char * e = std::getenv("IKF_T_MAX");
        const int x = e ? std::atoi(e) : IKF_MS_T;
        return std::min(std::max(x, 1), IKF_MS_T);
    }();
    return v;
}

// IKF_WIRE_EMU=none|ml8_4|ml8_6|ml8_8|q8_0|ml16_12|bf16|fp16 (quality emulator, default none): round trip the tensors
// that would cross a link through the wire codec. IKF_WIRE_EMU_PHASE=prefill|decode|both (default prefill): prefill
// = T > ikf_t_fast(), decode = T <= ikf_t_fast(), both = always. IKF_WIRE_EMU_SCOPE=attn|all (default attn),
// IKF_WIRE_EMU_HEADS=first kv head on the far side (default 5: kv heads 5..7, q heads 15..23 of 24).
static int ikf_wire_codec() {
    static const int v = [] {
        const char * e = std::getenv("IKF_WIRE_EMU");
        if (!e || std::strcmp(e, "none") == 0) return 0;
        if (std::strcmp(e, "ml8_4") == 0) return 1;
        if (std::strcmp(e, "ml8_6") == 0) return 2;
        if (std::strcmp(e, "ml8_8") == 0) return 3;
        if (std::strcmp(e, "q8_0") == 0) return 4;
        if (std::strcmp(e, "bf16") == 0) return 5;
        if (std::strcmp(e, "fp16") == 0) return 6;
        if (std::strcmp(e, "ml16_12") == 0) return 7;
        return -1;
    }();
    return v;
}

static const char * ikf_wire_codec_name(int c) {
    static const char * names[] = { "none", "ml8_4", "ml8_6", "ml8_8", "q8_0", "bf16", "fp16", "ml16_12" };
    return c >= 0 && c <= 7 ? names[c] : "invalid";
}

// 0 = prefill, 1 = decode, 2 = both, -1 = invalid
static int ikf_wire_phase() {
    static const int v = [] {
        const char * e = std::getenv("IKF_WIRE_EMU_PHASE");
        if (!e || std::strcmp(e, "prefill") == 0) return 0;
        if (std::strcmp(e, "decode") == 0) return 1;
        if (std::strcmp(e, "both") == 0) return 2;
        return -1;
    }();
    return v;
}

// decode / verify batches run eager (no graph, no runner recording): the emulator launches are not recorded
static bool ikf_wire_eager() {
    return ikf_wire_codec() > 0 && ikf_wire_phase() != 0;
}

// 0 = attn, 1 = all, -1 = invalid
static int ikf_wire_scope() {
    static const int v = [] {
        const char * e = std::getenv("IKF_WIRE_EMU_SCOPE");
        if (!e || std::strcmp(e, "attn") == 0) return 0;
        if (std::strcmp(e, "all") == 0) return 1;
        return -1;
    }();
    return v;
}

static int ikf_wire_heads() {
    static const int v = [] { const char * e = std::getenv("IKF_WIRE_EMU_HEADS"); return e ? std::atoi(e) : 5; }();
    return v;
}

static uint64_t ikf_wire_calls = 0;
struct ikf_wire_report {
    ~ikf_wire_report() {
        if (ikf_wire_calls) fprintf(stderr, "IKF_WIRE_EMU: %llu round-trip calls\n", (unsigned long long) ikf_wire_calls);
    }
};
static ikf_wire_report ikf_wire_report_at_exit;

// IKF_MEM_LOG=1: print VRAM allocation accounting (per call site, engine totals).
static bool ikf_mem_log() {
    static const bool on = [] { const char * e = std::getenv("IKF_MEM_LOG"); return e && std::atoi(e) != 0; }();
    return on;
}

// IKF_VR_ATTROWS (default 512, multiple of 16): rows per full-attention prefill slice under IKF_VR_WSATT
static int vr_attrows() {
    static const int v = [] { const char * e = std::getenv("IKF_VR_ATTROWS"); const int x = e ? std::atoi(e) : 512; return x >= 16 ? (x / 16) * 16 : 512; }();
    return v;
}

// IKF_T32_FIRST=1: verify batches up to 32 tokens are graph-replayed (default 16), fused post conv + mix (IKF_FUSE_T
// default 32) and one router launch (IKF_ROUTER_T32 default 1). Unset = unchanged. Off under IKF_RUNNER (the runner
// records the router only up to IKS_PF_MIN_T tokens).
static bool ikf_t32_first() {
    static const bool v = [] {
        const char * e = std::getenv("IKF_T32_FIRST");
        const char * r = std::getenv("IKF_RUNNER");
        return e && std::atoi(e) == 1 && !(r && std::atoi(r) != 0);
    }();
    return v;
}

// largest batch length that is graph-replayed (multi-token graphs need Tc <= ikf_t_fast() as well)
static int ikf_graph_t_max() {
    return ikf_t32_first() ? IKF_MS_T : IKF_GRAPH_T_MAX;
}

// ---- ABI mirror of inkling-fast.h (layout must match) ----
struct ikf_seg {
    const void * W; int wtype; int rows; int K;
    const float * x; int x_ld;
    float * y; int y_ld;
    int accumulate;
};

struct ikf_attn_prep_args {
    const float * q; const float * k; const float * v; const float * r;
    const float * kdyn; const float * vdyn;
    const float * k_conv_w; const float * v_conv_w; const float * q_clip_w; const float * rel_clip_w;
    float * conv_state;
    void * k_cache; void * v_cache; int cap; int is_swa;
    int kv_fmt; const uint8_t * k_lut; const uint8_t * v_lut; float * kv_tmp;
    const int32_t * pos;
    float * q_out; float * r_out;
    int n_head, n_head_kv, hd, n_rel, L;
    float qk_clip, rel_clip, eps_rms, log_scale_alpha;
    int log_scale_floor;
    int kv_rot;
    int kv_sc;
    const int32_t * ms;
    size_t conv_seq;
    float * cs;              // IKF_CSFOLD: K / V conv steps of this visit, null: none
    size_t cs_seq, cs_step;
    int c1;                  // mirror of inkling-fast.h (IKF_KV_SPILL): > 0: full-layer rows with p >= c1 go to the *_hi buffers
    void * k_hi_cache;       // pre-biased (KS - c1 * ROW), may be peer-mapped dev0 memory
    void * v_hi_cache;
    int cap_hi;              // rows per seq of the hi buffer (n_ctx - c1)
};

struct ikf_attn_args {
    const float * q; const float * r; const float * sink; const float * gate;
    const float * rel_bias;
    const void * k_cache; const void * v_cache; int cap; int is_swa; int window; int extent;
    int kv_fmt; const uint8_t * k_lut; const uint8_t * v_lut;
    const int32_t * pos;
    float * out;
    int n_head, n_head_kv, hd, n_rel;
    float scale;
    void * ws; size_t ws_bytes;
    int kv_sc;
    const int32_t * ms;
    int multi;
    int seg_all;
    int seg_nt;
    const void * prep;       // IKF_ATT_PREPFOLD: ikf_attn_prep_args of this visit, null: none
    int kv_hpb;              // mirror of inkling-fast.h (split entry points only; 0 = default layout)
    int kv_split_mult;       // mirror of inkling-fast.h (kv_hpb 1 only; 0 = auto)
    int k_lo;                // mirror of inkling-fast.h (IKF_KV_SPILL): first key position considered (0 = today)
    int k_hi;                // one past last key position considered; <= 0 = unbounded (today)
    const float * x_acc;     // optional extra partial for the combine: [T][n_head][hd] f32, null = none
    const float * x_ml;      // its (m, l): [T][n_head][2] f32
};

// ---- IKF_PM4=1 (opt-in, default off): replay the batch graphs through libikpm4 ----
// libikpm4 is an HSA tools library (loaded through HSA_TOOLS_LIB before the process starts). It records a graph exec's
// kernel dispatches once and replays them as one PM4 indirect buffer on a private queue. One key per graph exec the
// engine launches: key = mix(device ordinal, exec pointer, gen). gen counts the engine's graph_free calls, so an exec
// address that is freed and reused by a new exec gets a new key (a stale recording is never replayed).
// Per launch, by the library's key state:
//   2 ready      ikpm4_replay on the stream; a replay returning <0 falls back to the plain graph launch
//   0 unknown    (only if `rec`) record_begin, plain graph launch, record_end; -20 (pending) is polled at sync()
//   1 pending    plain graph launch; polled at the engine's sync points until it resolves
//   -1 unusable  plain graph launch
// `rec` is false where the launch shares its host call with other device work (the TP2 worker thread, the TP2 side
// graph): a recording window must hold exactly one launch. Those keys are only replayed once recorded elsewhere.
// Off (IKF_PM4 unset or not 1): setup() returns at once, on is false, and launch() is the plain graph launch.
// IKF_PM4_STAMP (needs IKF_PM4=1; works with IKF_PM4_DEVS=0): a GPU-clock stamp (ikpm4_stamp, 100 MHz) enqueued on
// device index 1's stream around each plain graph launch of that device.
//   1  before and after; pairs are read back by poll() into "plain gpu" (IKF_PM4_LOG=1 report)
//   2  after only; written to a sink slot, never read back
//   3  before only; written to a sink slot, never read back
//   4  no kernel; the same mutex and ring-room check as 1, control for host-side overhead of stamped()
struct ikf_pm4 {
    using init_fn_t = int (*)(int);
    using begin_fn_t = int (*)(uint64_t, void *);
    using end_fn_t = int (*)(uint64_t);
    using replay_fn_t = int (*)(uint64_t, void *);
    using state_fn_t = int (*)(uint64_t);
    using stats_fn_t = void (*)(void);
    init_fn_t init = nullptr;
    begin_fn_t rec_begin = nullptr;
    end_fn_t rec_end = nullptr;
    end_fn_t rec_poll = nullptr;
    state_fn_t key_state = nullptr;
    replay_fn_t replay = nullptr;
    stats_fn_t lib_stats = nullptr;

    // IKF_PM4_LOG=1 timings: host wall time in us of each call kind per arena index (count, sum, max); atomics because the
    // TP2 worker thread launches device 1 too. Spans: host time from the device-1 launch start to the device-0 launch
    // start of a TP2 batch, split by whether device 1 replayed in that span.
    struct tacc {
        std::atomic<uint64_t> n{ 0 }, sum{ 0 }, mx{ 0 };
        void add(uint64_t us) {
            n.fetch_add(1, std::memory_order_relaxed);
            sum.fetch_add(us, std::memory_order_relaxed);
            uint64_t c = mx.load(std::memory_order_relaxed);
            while (us > c && !mx.compare_exchange_weak(c, us, std::memory_order_relaxed)) {}
        }
    };
    tacc t_replay[2], t_plain[2], t_rec[2], span_rep, span_plain;
    std::chrono::steady_clock::time_point span_t0;
    uint64_t span_r0 = 0;

    static uint64_t us_between(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(b - a).count();
    }
    // host time of one call when log is on (f returns int)
    template <class G> int timed(tacc & a, G && f) {
        if (!log) return f();
        const auto t0 = std::chrono::steady_clock::now();
        const int r = f();
        a.add(us_between(t0, std::chrono::steady_clock::now()));
        return r;
    }
    void span_begin(std::chrono::steady_clock::time_point t0) {
        if (!log) return;
        span_t0 = t0;
        span_r0 = replays.load(std::memory_order_relaxed);
    }
    void span_end(std::chrono::steady_clock::time_point t1) {
        if (!log) return;
        const bool rep = replays.load(std::memory_order_relaxed) != span_r0;
        (rep ? span_rep : span_plain).add(us_between(span_t0, t1));
    }

    bool on = false;        // IKF_PM4=1, every symbol resolved, at least one device initialised
    bool log = false;       // IKF_PM4_LOG=1: counters every 1000 batches and at exit
    uint64_t log_every = 1000;  // IKF_PM4_LOG_EVERY=<n>: batches between log reports (values <= 0 keep 1000)
    int  n_dev = 0;
    int  ord[2] = { 0, 0 };         // HIP device ordinals of the engine's arenas (index = arena index)
    bool dev_ok[2] = { false, false };
    uint64_t gen = 0;               // bumped by every engine graph_free (see key())
    uint64_t batches = 0;           // run_graphed calls (main thread only)
    std::vector<uint64_t> pend;     // keys recorded pending, polled by poll() (main thread only)
    std::atomic<uint64_t> launches{ 0 }, replays{ 0 }, replay_fb{ 0 }, rec_started{ 0 }, rec_ready{ 0 }, rec_unusable{ 0 },
                          rec_fail{ 0 };

    // IKF_PM4_STAMP: (before, after) GPU-clock stamp pairs in a hipHostMalloc'd ring of kStampRing pairs. Issued by
    // stamped() (any thread), read back in issue order by stamp_collect() (poll, main thread).
    static constexpr uint64_t kStampRing = 1024;
    using stamp_fn_t = int (*)(void *, uint64_t *);
    using stamp_ring_fn_t = uint64_t * (*)(int);
    stamp_fn_t stamp_call = nullptr;
    stamp_ring_fn_t stamp_ring_alloc = nullptr;
    int  stamp_mode = 0;            // IKF_PM4_STAMP value (1..4, see above)
    bool stamp_on = false;          // IKF_PM4_STAMP in 1..4, symbols resolved, two devices
    uint64_t * stamp_ring = nullptr;
    mutable std::mutex stamp_mtx;
    uint64_t stamp_issued = 0, stamp_done = 0, plain_bad = 0;   // under stamp_mtx
    struct { uint64_t n = 0, sum = 0, mn = UINT64_MAX, mx = 0; } plain_gpu;   // under stamp_mtx; ticks (100 MHz)

    ~ikf_pm4() {
        if (g_exit == this) g_exit = nullptr;
    }

    // resolves the entry points and initialises each device; logs one line when IKF_PM4 is disabled
    void setup(const int * ords, int n) {
        const char * e = std::getenv("IKF_PM4");
        if (!e || std::atoi(e) != 1) return;
        log = [] { const char * l = std::getenv("IKF_PM4_LOG"); return l && std::atoi(l) == 1; }();
        if (const char * le = std::getenv("IKF_PM4_LOG_EVERY"); le && std::atoll(le) > 0) log_every = (uint64_t) std::atoll(le);
        if (!resolve()) return;
        n_dev = std::min(n, 2);
        // IKF_PM4_DEVS=<mask> (default 3): bit d selects engine device index d; other devices never reach the library
        const char * m = std::getenv("IKF_PM4_DEVS");
        const long mask = m && *m ? std::strtol(m, nullptr, 0) : 3;
        for (int d = 0; d < n_dev; ++d) {
            ord[d] = ords[d];
            if (!((mask >> d) & 1)) continue;   // not in the mask: dev_ok stays false, launch() is plain
            dev_ok[d] = init_once(init, ord[d]) == 0;
            if (!dev_ok[d]) LLAMA_LOG_WARN("%s: IKF_PM4: ikpm4_init(device %d) failed: that device runs plain graph launches\n", __func__, ord[d]);
            on = on || dev_ok[d];
        }
        const char * se = std::getenv("IKF_PM4_STAMP");
        stamp_mode = se ? std::atoi(se) : 0;
        stamp_on = stamp_mode >= 1 && stamp_mode <= 4 && n_dev > 1 && resolve_stamp();
        if (!on && !stamp_on) return;
        if (on) LLAMA_LOG_WARN("%s: IKF_PM4=1: batch graphs replayed through libikpm4 (%d device(s))\n", __func__, n_dev);
        if (stamp_on) LLAMA_LOG_WARN("%s: IKF_PM4_STAMP=%d: plain graph launches of device index 1 stamped\n", __func__, stamp_mode);
        if (log) {
            g_exit = this;
            static const bool reg = [] { std::atexit(ikf_pm4::at_exit); return true; }();
            (void) reg;
        }
    }

    // one batch of run_graphed (main thread)
    void tick() {
        if (!on && !stamp_on) return;
        if (++batches % log_every == 0 && log) report("batch");
    }

    // the engine's graph_free: a new key for any exec the allocator may hand out again
    void on_free() { ++gen; }

    // the batch-graph launch of arena index dev; plain() is the engine's api.graph_launch(exec, stream)
    template <class F>
    int launch(int dev, const void * exec, void * s, bool rec, F && plain) {
        if (!on || !exec || dev < 0 || dev >= n_dev || !dev_ok[dev]) return stamped(dev, s, plain);
        launches.fetch_add(1, std::memory_order_relaxed);
        const uint64_t k = key(dev, exec);
        const int state = key_state(k);
        if (state == 2) {
            if (timed(t_replay[dev], [&] { return replay(k, s); }) >= 0) {
                replays.fetch_add(1, std::memory_order_relaxed);
                return 0;
            }
            replay_fb.fetch_add(1, std::memory_order_relaxed);
            return timed(t_plain[dev], [&] { return stamped(dev, s, plain); });
        }
        if (state == 0 && rec) {
            if (timed(t_rec[dev], [&] { return rec_begin(k, s); }) < 0) {   // a record is already active, or refused: plain
                rec_fail.fetch_add(1, std::memory_order_relaxed);
                return timed(t_plain[dev], [&] { return stamped(dev, s, plain); });
            }
            rec_started.fetch_add(1, std::memory_order_relaxed);
            const int r = timed(t_plain[dev], [&] { return stamped(dev, s, plain); });
            const int e = timed(t_rec[dev], [&] { return rec_end(k); });
            if (e == 0) {
                rec_ready.fetch_add(1, std::memory_order_relaxed);
            } else if (e == -20) {
                pend.push_back(k);
            } else {
                rec_unusable.fetch_add(1, std::memory_order_relaxed);
            }
            return r;
        }
        return timed(t_plain[dev], [&] { return stamped(dev, s, plain); });
    }

    // plain graph launch of device index 1 with IKF_PM4_STAMP: a stamp before and after it on stream s. Other devices, or a
    // full ring (kStampRing pairs not yet read back), are the plain launch alone.
    template <class F> int stamped(int dev, void * s, F & plain) {
        if (!stamp_on || dev != 1 || !s) return plain();
        if (stamp_mode == 4) {   // control: same lock and ring-room check, no kernel, nothing reserved
            {
                std::lock_guard<std::mutex> lk(stamp_mtx);
                (void) (stamp_issued - stamp_done < kStampRing);
            }
            return plain();
        }
        if (stamp_mode == 2) {   // after only: sink slot, never collected (no reservation, so the ring never fills)
            const int r = plain();
            stamp_call(s, stamp_ring + 1);
            return r;
        }
        if (stamp_mode == 3) {   // before only: sink slot, never collected
            stamp_call(s, stamp_ring);
            return plain();
        }
        bool got = false;
        uint64_t i = 0;
        {
            std::lock_guard<std::mutex> lk(stamp_mtx);
            if (stamp_issued - stamp_done < kStampRing) {
                i = stamp_issued++;
                got = true;
            }
        }
        if (!got) return plain();
        uint64_t * before = stamp_ring + 2 * (i % kStampRing);
        stamp_call(s, before);
        const int r = plain();
        stamp_call(s, before + 1);
        return r;
    }

    // reads back the stamp pairs completed so far (in issue order; stops at the first incomplete one) into plain_gpu
    void stamp_collect() {
        std::lock_guard<std::mutex> lk(stamp_mtx);
        while (stamp_done < stamp_issued) {
            volatile uint64_t * v = stamp_ring + 2 * (stamp_done % kStampRing);
            const uint64_t b = v[0], a = v[1];
            if (!b || !a) break;
            if (a > b) {
                const uint64_t d = a - b;
                plain_gpu.n++;
                plain_gpu.sum += d;
                plain_gpu.mn = std::min(plain_gpu.mn, d);
                plain_gpu.mx = std::max(plain_gpu.mx, d);
            } else {
                plain_bad++;
            }
            v[0] = 0;
            v[1] = 0;
            ++stamp_done;
        }
    }

    // called at the engine's sync points (main thread): resolves pending recordings without blocking
    void poll() {
        if (stamp_on) stamp_collect();
        if (pend.empty()) return;
        for (size_t i = 0; i < pend.size();) {
            const uint64_t k = pend[i];
            if (rec_poll(k) == -20) {
                ++i;
                continue;
            }
            pend[i] = pend.back();
            pend.pop_back();
            if (key_state(k) == 2) {
                rec_ready.fetch_add(1, std::memory_order_relaxed);
            } else {
                rec_unusable.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }

    void report(const char * why) const {
        fprintf(stderr,
                "IKF_PM4 %s: batches=%llu launches=%llu replays=%llu replay_fallbacks=%llu records_started=%llu "
                "records_ready=%llu records_unusable=%llu records_no_window=%llu pending=%zu\n",
                why, (unsigned long long) batches, (unsigned long long) launches.load(), (unsigned long long) replays.load(),
                (unsigned long long) replay_fb.load(), (unsigned long long) rec_started.load(),
                (unsigned long long) rec_ready.load(), (unsigned long long) rec_unusable.load(),
                (unsigned long long) rec_fail.load(), pend.size());
        if (log) timing_report();
    }
    void timing_report() const {
        auto line = [](const char * what, int d, const tacc & a) {
            const uint64_t n = a.n.load(), sum = a.sum.load();
            fprintf(stderr, "IKF_PM4   %-14s dev%d n=%llu avg=%.1f us max=%llu us\n", what, d, (unsigned long long) n,
                    n ? (double) sum / (double) n : 0.0, (unsigned long long) a.mx.load());
        };
        for (int d = 0; d < n_dev; ++d) {
            line("replay", d, t_replay[d]);
            line("plain", d, t_plain[d]);
            line("record", d, t_rec[d]);
        }
        line("tp2 span rep", 1, span_rep);
        line("tp2 span plain", 1, span_plain);
        if (stamp_on) {
            std::lock_guard<std::mutex> lk(stamp_mtx);
            const double us = 100.0;   // 100 MHz ticks
            fprintf(stderr, "IKF_PM4   plain gpu dev1 n=%llu avg=%.1f us min=%.1f us max=%.1f us bad=%llu\n",
                    (unsigned long long) plain_gpu.n, plain_gpu.n ? (double) plain_gpu.sum / (double) plain_gpu.n / us : 0.0,
                    plain_gpu.n ? (double) plain_gpu.mn / us : 0.0, (double) plain_gpu.mx / us,
                    (unsigned long long) plain_bad);
        }
    }

    static ikf_pm4 * g_exit;
    static void at_exit() {
        if (!g_exit) return;
        g_exit->report("exit");
        if (g_exit->lib_stats) g_exit->lib_stats();
        g_exit = nullptr;
    }

  private:
    uint64_t key(int dev, const void * exec) const {
        auto mix = [](uint64_t x) {
            x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
            return x;
        };
        return mix(reinterpret_cast<uintptr_t>(exec) ^ mix(((uint64_t) (unsigned) ord[dev] << 32) ^ gen));
    }
    // a second engine in the process asks for the same device again: the first answer stands (one init per ordinal)
    static int init_once(init_fn_t fn, int ordinal) {
        static std::map<int, int> rc;
        auto it = rc.find(ordinal);
        if (it != rc.end()) return it->second;
        const int r = fn(ordinal);
        rc[ordinal] = r;
        return r;
    }
    // required = false: an optional symbol; its absence only turns off the feature that needs it
    template <class F> static bool sym(const char * name, F & fp, bool required = true) {
        fp = reinterpret_cast<F>(dlsym(RTLD_DEFAULT, name));
        if (!fp && required) LLAMA_LOG_WARN("%s: IKF_PM4 disabled: %s not found (is libikpm4 loaded through HSA_TOOLS_LIB?)\n", __func__, name);
        if (!fp && !required) LLAMA_LOG_WARN("%s: IKF_PM4_STAMP: %s not found (plain-path stamps off)\n", __func__, name);
        return fp != nullptr;
    }
    bool resolve_stamp() {
        if (!sym("ikpm4_stamp", stamp_call, false) || !sym("ikpm4_stamp_ring", stamp_ring_alloc, false)) return false;
        stamp_ring = stamp_ring_alloc((int) kStampRing);
        if (!stamp_ring) {
            LLAMA_LOG_WARN("%s: IKF_PM4_STAMP: ikpm4_stamp_ring failed (plain-path stamps off)\n", __func__);
            return false;
        }
        return true;
    }
    bool resolve() {
        return sym("ikpm4_init", init) && sym("ikpm4_record_begin", rec_begin) && sym("ikpm4_record_end", rec_end) &&
               sym("ikpm4_record_poll", rec_poll) && sym("ikpm4_key_state", key_state) && sym("ikpm4_replay", replay) &&
               sym("ikpm4_stats", lib_stats);
    }
};
ikf_pm4 * ikf_pm4::g_exit = nullptr;

// Kernel entry points and runtime calls, resolved by name from the device backend. Streams and device
// pointers are passed as void *; the ABI is the same as the hipStream_t / pointer signatures.
struct Api {
    bool (*gemv_multi)(const ikf_seg *, int, int, void *);
    bool (*gemm_bf16)(const void *, int, int, const float *, int, float *, int, int, int, void *, size_t, void *);
    bool (*cvt_bf16)(const float *, int, int, int, uint16_t *, void *) = nullptr;                       // optional (W14)
    bool (*gemm_bf16_x16)(const void *, int, int, const uint16_t *, int, float *, int, int, int, void *) = nullptr;
    bool (*gemm_bf16_x16_o16)(const void *, int, int, const uint16_t *, int, uint16_t *, int, int, void *) = nullptr;
    bool (*ctrl_gfo)(const uint16_t *, int, const uint16_t * const *, const uint16_t * const *, int, const float *, const float *, float *,
                     const float *, const float *, const float *, float *, float, int, int, int, int, void *) = nullptr;
    size_t (*gemm_ws)(int, int, int);
    bool (*mix_rms)(const float * const *, int, const float *, int, float * const *, float * const *,
                    const float * const *, float, int, int, void *);
    bool (*loop_messages)(const float * const *, int, const float * const *, int, float *, int, int, void *);
    bool (*ctrl_pair)(const float *, const float *, float *, int, int, void *);
    bool (*ctrl_blend)(const float *, const float *, const float *, const float *, float *, const float *, float *,
                       float, int, int, void *);
    bool (*mix_pair)(const float * const *, int, const float *, int, const float *, float * const *, float *, int, int, void *);
    bool (*post_mix)(const float *, const float *, float *, int, int, int, const float *, float *, float *,
                     const float * const *, int, const float *, int, const float *, float * const *, float * const *,
                     const float * const *, float *, float, const int32_t *, size_t, int, int, void *);
    bool (*post_mix_cs)(const float *, const float *, float *, int, int, int, const float *, float *, float *,
                        const float * const *, int, const float *, int, const float *, float * const *, float * const *,
                        const float * const *, float *, float, const int32_t *, size_t, int, int, float *, size_t, size_t,
                        void *) = nullptr;   // IKF_CONV_FOLD
    // IKF_WO_PMA: WO GEMV + post conv + mix (ikf_wo_post_mix). Returns -1 with nothing launched when not supported
    int (*wo_post_mix)(const ikf_seg *, int, const float *, const float *, float *, int, int, int, const float *, float *,
                       float *, const float * const *, int, const float *, int, const float *, float * const *,
                       float * const *, const float * const *, float *, float, const int32_t *, size_t, int, int, float *,
                       size_t, size_t, void *) = nullptr;
    bool (*ctrl_blend3)(const float *, const float *, const float *, const float *, float *, const float * const *,
                        float *, float, int, int, void *);
    bool (*router)(const float *, const float *, float *, const float *, int, int, float, int32_t *, float *,
                   const uint8_t *, int64_t, const uint8_t *, int64_t, const uint8_t **, const uint8_t **, int, int, void *);
    bool (*attn_prep)(const ikf_attn_prep_args *, int, void *);
    // IKF_QKV_PREP: the qkv GEMV (one WMMA launch) with the attention prep folded in; -1: not supported, nothing launched
    int (*qkv_prep)(const ikf_seg *, int, const int *, const int *, int, const ikf_attn_prep_args *, void *) = nullptr;
    bool (*gemv_wmma)(const ikf_seg *, int, int, void *) = nullptr;   // rfp_gemv_wmma (IKF_QKV_ALLWMMA / the check)
    bool (*post_conv)(const float *, const float *, float *, int, int, int, const float *, float *, const int32_t *, size_t,
                      int, int, void *);
    bool (*conv_steps)(const float *, int, int, int, int, const float *, size_t, float *, size_t, size_t, const int32_t *,
                       int, void *) = nullptr;
    bool (*conv_steps2)(const float *, const float *, int, int, int, const float *, size_t, float *, size_t, size_t,
                        const int32_t *, int, void *) = nullptr;                                  // IKF_CONV_STEPS1
    bool (*ctrl_fused)(int, const float *, const float *, const float *, float *, float *, float *, const float * const *,
                       const void * const *, const void * const *, const void * const *, int, const float *, float *, int64_t,
                       float, int, int, int, void *) = nullptr;   // IKF_CTRL_FUSED
    bool (*ctrl_fused2)(int, const float *, const float *, const float *, float *, float *, float *, const float * const *,
                       const void * const *, const void * const *, const void * const *, int, const float *, float *, int64_t,
                       float, int, int, int, void *) = nullptr;   // IKF_CTRL_FUSED=2
    bool (*route)(const float *, const float *, int, int, float, int32_t *, float *, const uint8_t *, int64_t,
                  const uint8_t *, int64_t, const uint8_t **, const uint8_t **, int, void *);
    bool (*softcap)(float *, int, int, float, int, void *);
    bool (*attn)(const ikf_attn_args *, int, int, void *);
    size_t (*attn_ws)(int, int, int, int);
    // IKF_KV_SPILL (optional; required when IKF_KV_SPILL_C1 is set, see create): split attention entries (ik-attn.cu)
    bool   (*attn_part1)(const ikf_attn_args *, int, int, void *) = nullptr;
    bool   (*attn_part2)(const ikf_attn_args *, int, int, void *) = nullptr;
    bool   (*attn_partial)(const ikf_attn_args *, int, int, float *, float *, void *) = nullptr;
    size_t (*attn_ws_part)(int, int, int, int) = nullptr;   // ikf_attn_ws_bytes_part (optional: attn_ws)
    // IKF_KV_SPILL flags (required with the spill): device-side store / spin-wait on a 32-bit word of the executing device
    int    (*spill_signal)(unsigned *, const unsigned *, unsigned, void *) = nullptr;                  // *flag = *base + ofs
    int    (*spill_wait)(const unsigned *, const unsigned *, unsigned, unsigned *, void *) = nullptr;  // spin until *flag >= *base + ofs
    bool (*kv_init)(int, int, int, int);
    const uint8_t * (*kv_lut)(int, int);
    bool (*moe_gate_up)(int, const uint8_t * const *, const float *, const float *, int, int, int, float, float,
                        float *, int, void *);
    bool (*moe_down)(int, const uint8_t * const *, const float *, int, int, int, float *, int, int, void *);
    bool (*ml8_repack)(void *, int, int, void *, void *) = nullptr;
    bool   (*rec_begin)(void) = nullptr;            // rfp_rec_begin
    void * (*rec_end)(void) = nullptr;              // rfp_rec_end (rfp_prog *)
    void   (*prog_free)(void *) = nullptr;          // rfp_prog_free
    bool   (*prog_launch)(void *, void *) = nullptr; // ikf_prog_launch (Inkling runner)
    // IKF_RUNNER=2: segmented recording (rfp-prog.h); light segments launch through light_launch (ikf_light_launch)
    bool   (*seg_rec_begin)(bool (*)(const void *, void *)) = nullptr;                // rfp_rec_begin_seg
    bool   (*seg_replay_begin)(const void *, bool (*)(const void *, void *)) = nullptr; // rfp_rec_begin_replay
    bool   (*seg_flush)(void *) = nullptr;                                            // rfp_rec_seg_flush
    void * (*seg_rec_end)(void) = nullptr;                                            // rfp_rec_end_seg (segment list)
    bool   (*seg_replay_end)(void) = nullptr;                                         // rfp_rec_end_replay
    void   (*seg_list_free)(void *) = nullptr;                                        // rfp_seglist_free
    bool   (*light_launch)(const void *, void *) = nullptr;                           // ikf_light_launch
    bool   (*seg_pre)(void *) = nullptr;                                              // ikf_seg_pre (abort check)
    void   (*seg_post)(void *) = nullptr;                                             // ikf_seg_post (abort watch)
    bool (*moe_wmma)(int, const uint8_t * const *, const uint8_t * const *, const float *, const float *, int, int, int,
                     float, float, float *, int, int, void *) = nullptr;
    bool (*ml8_to_bf16)(const void *, int, int, uint16_t *, void *) = nullptr;
    bool (*ml8_quantize)(const void *, int, int, void *, void *) = nullptr;   // IKF_HEAD_ML8: bf16 -> ML8 copy
    bool (*moe_grouped)(int, const uint8_t * const *, const uint8_t * const *, const float *, const float *, int, int, int,
                        float, float, float *, float *, int, int, void *);
    bool (*moe_dedup)(int, const uint8_t * const *, const uint8_t * const *, const float *, const float *, int, int, int,
                      float, float, float *, float *, int, int, void *) = nullptr;   // IKF_MOE_DEDUP
    bool (*embed_norm)(const void *, const int32_t *, const float *, float *, int, int, float, void *);
    bool (*rmsnorm)(const float *, const float *, float *, int, int, float, void *);
    bool (*rmsnorm_cp)(const float *, const float *, float *, int, int, float, float *, void *) = nullptr;   // IKF_FUSE
    bool (*gather)(const float *, const int32_t *, float *, int, int, void *);
    bool (*situ)(const float *, const float *, float *, int64_t, int, float, float, void *);
    bool (*moe_combine)(const float *, float *, int, int, int, int, void *);
    bool (*moe_defer)(int) = nullptr;     // rfp_moe_defer_next (IKF_FOLD_COMBINE)
    bool (*moe_flush)(void) = nullptr;    // rfp_moe_flush_combine (IKF_FOLD_COMBINE)
    int  (*moe_abort_async)(void *) = nullptr;   // rfp_moe_check_abort_async (several engines: MoE queue timeouts)
    int  (*moe_abort_read)(void *, unsigned int *, unsigned int *, unsigned int *, unsigned int *) = nullptr;   // rfp_moe_check_abort_read
    void (*tok_wait)(int, void *) = nullptr;     // rfp_tok_wait: device-segment token (shared with the drafter)
    void (*tok_record)(int, void *) = nullptr;   // rfp_tok_record
    void (*tok_engines)(int) = nullptr;          // rfp_tok_engines (+1 per engine, -1 at its destruction)
    void (*tok_batch_lock)(void) = nullptr;      // rfp_tok_batch_lock / _unlock: engine-call lock (two or more engines)
    void (*tok_batch_unlock)(void) = nullptr;
    void * (*rt_malloc)(size_t);
    int    (*rt_set_device)(int) = nullptr;   // ikf_rt_set_device (optional; two-card pipeline)
    int    (*rt_get_device)(void) = nullptr;  // ikf_rt_get_device (optional)
    // ik-xdev.cu (optional; two-card handoff, IKF_PIPE_SPLIT)
    size_t (*xdev_slot_bytes)(int, int, int) = nullptr;
    void * (*xdev_alloc_slot)(size_t) = nullptr;
    int    (*tp_clk_src)(void *, unsigned long long, void *) = nullptr;                    // ikf_tp_clk_src (IKF_TP_XPH)
    int    (*kst_set[6])(void *) = {};   // IKF_KST ring setters: ikf_kst_set_{small,attn,gemv,xdev}, rfp_kst_set_{moe,gemv}
    int    (*tp_clk_probe)(void *, unsigned long long, int, long long *, void *) = nullptr;  // ikf_tp_clk_probe
    int    (*xdev_send)(const float * const *, int, int, int, void *, unsigned, void *) = nullptr;
    int    (*xdev_recv)(float * const *, int, int, int, const void *, unsigned, unsigned *, void *) = nullptr;
    int    (*xdev_copy_peer)(void *, const void *, size_t, void *) = nullptr;
    // IKF_EXPERT_SPLIT (optional): MoE with skip / drop / defer (ikf_moe_wmma_x) and the device-1 prologue (ikf_xsplit_dev1)
    bool   (*moe_wmma_x)(int, const uint8_t * const *, const uint8_t * const *, const float *, const float *, int, int, int,
                         float, float, float *, int, int, void *, int, const int32_t *, int, int) = nullptr;
    int    (*xs_dev1)(const int32_t *, const float *, const float *, float *, float *, int, size_t, const uint8_t *,
                      const uint8_t *, size_t, size_t, int, const uint8_t **, const uint8_t **, void *) = nullptr;
    int    (*xdev_pull)(float * const *, int, int, int, const void *, void *) = nullptr;   // dev1, no poll
    // IKF_TP (P8a, optional): MoE F-split (ik-xdev.cu): pair tables of one slice, partial encode (dev1), decode + add (dev0)
    int    (*tp_tables)(const int32_t *, const float *, float *, const uint8_t *, const uint8_t *, size_t, size_t, int, int,
                        const uint8_t **, const uint8_t **, void *) = nullptr;
    int    (*tp_encode)(const float *, int, int, void *, unsigned, void *) = nullptr;
    int    (*tp_decode_add)(const void *, float *, int, int, void *) = nullptr;
    size_t (*tp_xchg_units)(int, int) = nullptr;   // IKF_TP=2: ikf_tp_xchg_units / ikf_tp_xchg / ikf_tp_seq_bump (ik-xdev.cu)
    int    (*tp_seq_bump)(unsigned *, unsigned, void *) = nullptr;
    bool   (*moe_tp_stream)(void *, void *, const unsigned *, unsigned, unsigned) = nullptr;   // rfp_moe_tp_stream_next
    int    (*tp_push_agent)(const void *, void *, unsigned, const unsigned *, unsigned, unsigned *, int, void *) = nullptr;
    int    (*tp_recv)(int, const void *, const void *, void *, float *, int, int, const unsigned *, unsigned, unsigned *, int,
                      unsigned long long *, void *) = nullptr;                    // ikf_tp_recv
    int    (*tp_xchg)(int, const float *, void *, void *, const void *, void *, float *, float *, float *, int, int,
                      const unsigned *, unsigned, unsigned *, int, unsigned long long *, void *) = nullptr;
    int    (*tp_xchg_moe)(int, const float *, void *, void *, const void *, void *, float *, float *, float *, int, int,
                          const unsigned *, unsigned, unsigned *, int, unsigned long long *, void *) = nullptr;   // ikf_tp_xchg_moe
    // IKF_TP2_PP (prefill overlap): ikf_tp_pp_enc / ikf_tp_pp_xfer / ikf_tp_pp_dec (ik-xdev.cu)
    int    (*tp_pp_enc)(const float *, void *, int, int, const unsigned *, const float *, int, int, int, unsigned long long *, unsigned, void *) = nullptr;
    int    (*tp_pp_enc_rel)(const float *, void *, int, int, const unsigned *, const float *, int, int, int, unsigned long long *, int, unsigned, void *) = nullptr;
    int    (*tp_pp_xfer)(const void *, void *, const void *, void *, int, int, const unsigned *, unsigned *, int, unsigned long long *, void *) = nullptr;
    int    (*tp_pp_dec)(const void *, const void *, float *, int, int, const unsigned *, unsigned *, int, unsigned long long *, unsigned, void *) = nullptr;
    int    (*rt_enable_peer)(int) = nullptr;   // ikf_rt_enable_peer (optional; two-card pipeline)
    int    (*rt_ptr_device)(const void *) = nullptr;   // ikf_rt_ptr_device (optional; two-card load check)
    int    (*rt_take_last_error)(void) = nullptr;       // ikf_rt_take_last_error (optional; capture diagnostics)
    int    (*rt_stream_capture_status)(void *) = nullptr;
    const char * (*rt_error_name)(int) = nullptr;
    void   (*rt_free)(void *);
    void   (*mem_info)(size_t *, size_t *) = nullptr;   // ikf_rt_mem_info (optional, IKF_MEM_LOG)
    void * (*rt_host_malloc)(size_t);
    void   (*rt_host_free)(void *);
    void * (*stream_create)(void);
    void * (*stream_create_hi)(int *) = nullptr;   // ikf_rt_stream_create_hi (optional)
    // IKF_TP2_PP copy-engine transfers (ik-xdma.cu, optional)
    int    (*dma_init)(void) = nullptr;
    int    (*dma_pool)(int) = nullptr;
    void   (*dma_reset)(void) = nullptr;
    int    (*dma_release)(int, void *) = nullptr;
    int    (*dma_copy)(void *, const void *, size_t, int, int, int) = nullptr;
    void * (*dma_alloc_fine)(int, size_t) = nullptr;
    int    (*dma_prof)(int, unsigned long long *) = nullptr;
    int    (*dma_copy_time)(int, unsigned long long *, unsigned long long *) = nullptr;
    void   (*stream_destroy)(void *);
    int    (*stream_sync)(void *);
    int    (*memcpy)(void *, const void *, size_t, int, void *);
    int    (*memcpy2d)(void *, size_t, const void *, size_t, size_t, size_t, void *) = nullptr;   // optional
    int    (*memset)(void *, int, size_t, void *);
    int    (*graph_begin)(void *);
    void * (*graph_end)(void *);
    int    (*graph_launch)(void *, void *);
    void   (*graph_free)(void *);
    bool   (*radiance_moe)(const float *, int64_t, int64_t, bool, const int *, int, int, int, const void *, int64_t,
                           const float *, float *, int, int, void *, size_t, void *);
    size_t (*radiance_ws)(int, int, int, int, int, int);
    bool   (*ml8_moe)(const float *, int64_t, int64_t, bool, const int *, int, int, int, const void *, int64_t,
                      const float *, float *, int, int, void *, size_t, void *);
    bool   (*ml8_moe_pf)(const float *, int64_t, int64_t, bool, const int *, int, int, int, const void *, int64_t,
                      const float *, float *, int, int, void *, size_t, void *);
    bool   (*radiance_moe_pf_situ)(const float *, const float *, float, float, const int *, int, int, int, const void *, int64_t,
                                   float *, int, int, void *, size_t, void *) = nullptr;   // down GEMM with situ in the quant
    bool   (*radiance_moe_pf)(const float *, int64_t, int64_t, bool, const int *, int, int, int, const void *, int64_t,
                      const float *, float *, int, int, void *, size_t, void *);
    size_t (*ml8_ws)(int, int, int, int, int, int);
    size_t (*pf_ws)(int, int, int, int, int) = nullptr;   // rdna4_nvfp4_radiance_pf_ws_bytes (optional): prefill layout bytes (IKF_VR_WSMOE2)
    // IKF_WIRE_EMU (ik-wire-emu.cu), optional: in-place codec round trip of [rows][len] (row stride, codec, stream)
    bool (*wire_rt)(float *, int, int64_t, int, int, void *) = nullptr;
    // IKF_PREFETCH (ik-prefetch.cu), optional: expert prefetch and the fork/join events
    bool (*pf_prefetch)(const int32_t *, int, int, int, int, int, const uint8_t *, int64_t, int64_t, const uint8_t *,
                        int64_t, int64_t, unsigned *, int, void *) = nullptr;   // (ids, T, stride, N, E, max_e, gu.., dn.., sink, blocks, stream)
    void * (*ev_new)(void) = nullptr;
    void   (*ev_free)(void *) = nullptr;
    bool   (*ev_record)(void *, void *) = nullptr;   // (event, stream)
    bool   (*ev_wait)(void *, void *) = nullptr;     // (event, stream)
    // IKF_GPU_ARGMAX / IKF_PIPE (optional: absent kernels turn the feature off)
    bool   (*argmax_rows)(const float *, int, int, int32_t *, int32_t *, void *) = nullptr;   // (x, n, V, out, tok, stream)
    // WP_SAMPLE_GPU_GUMBEL (optional): (x, V, n, rows, inv_t, keys, ban, n_ban, out, stream)
    bool   (*gumbel_rows)(const float *, int, int, const int32_t *, const float *, const uint64_t *, const int32_t *, int,
                          int32_t *, void *) = nullptr;
    // WP_SAMPLE_FAST_TEMP=3 rejection verify (optional): (x, V, n, rows, inv_t, keys, excl, ban, n_ban, out, stream)
    bool   (*reject_rows)(const float *, int, int, const int32_t *, const float *, const uint64_t *, const int32_t *,
                          const int32_t *, int, float *, void *) = nullptr;
    // IKF_HEAD_SCREEN (optional, ik-screen.cu): exact screened greedy head
    bool   (*scr_build)(const void *, int, int, void *, void *, void *, unsigned *, void *) = nullptr;
    bool   (*scr_xprep)(const float *, int, int, float *, unsigned *, int *, int *, void *) = nullptr;
    bool   (*scr_proxy)(const void *, const void *, const void *, const float *, const float *, int, int, int, float, float,
                        void *, unsigned *, void *) = nullptr;
    bool   (*scr_cand)(const void *, int, int, float, const unsigned *, int *, int *, int *, int *, void *) = nullptr;
    bool   (*scr_gather)(const void *, int, int, const int *, const int *, void *, void *) = nullptr;
    bool   (*scr_argmax)(const float *, int, float, const int *, const int *, const int *, const int *, const float *, int, int *,
                         int *, void *) = nullptr;
    int    (*scr_rp)(void) = nullptr;
    int    (*ev_sync)(void *) = nullptr;             // host wait for an event
    // IKF_CHAIN (optional, ik-chain.cu): device-chained speculative round (A1 accept, A2 build, A3 rewind), the oracle
    // drafter and the runtime helpers of the IKF_CHAIN_BENCH harness. Any missing entry turns the bench off (log line).
    bool   (*hs_push)(const float *, int, int, int, int, void *, void *) = nullptr;
    bool   (*hs_merge)(const float *, int, int, int, const void *, int32_t *, unsigned int *, void *) = nullptr;
    bool   (*hs_reset)(void *) = nullptr;
    bool   (*chain_accept)(const int32_t *, const int32_t *, int32_t *, const int32_t *, int, int, int, int, int32_t *, void *) = nullptr;
    bool   (*chain_build)(const int32_t *, int32_t *, int32_t *, const void *, size_t, uint16_t *, int32_t *, int, int, int, void *) = nullptr;
    bool   (*chain_rewind)(float *, const float *, float *, const int32_t *, size_t, int, int, int, int, void *) = nullptr;
    bool   (*chain_oracle)(int32_t *, const int32_t *, int, int, int, int, int, void *) = nullptr;
    void * (*chain_tev_new)(void) = nullptr;                    // timed event (free with ev_free)
    int    (*chain_tev_ms)(void *, void *, float *) = nullptr;  // (start, end, ms out)
    void * (*chain_host_map)(void *, size_t, int *) = nullptr;  // (host ptr, bytes, mode out) -> mapped host ptr
    void * (*chain_host_devptr)(void *) = nullptr;              // device pointer of a mapped host ptr (current device)
    void   (*chain_host_unmap)(void *, int) = nullptr;
    // sampled chain rounds (optional): stream keys (ctl, seeds, S, W, keys, stream) and the device sampler (logits, ld, n_rows, V,
    // prm, keys, out, stream); struct ChainSamp below has the layout of ikf_samp_params
    bool   (*chain_keys)(const int32_t *, const uint64_t *, int, int, uint64_t *, void *) = nullptr;
    bool   (*chain_sample)(const float *, int64_t, int, int, const void *, const uint64_t *, int32_t *, void *) = nullptr;
    // IKF_CHAIN_LOOKUP (optional, ik-chain.cu): history append after the accept, and the prompt-lookup drafter
    bool   (*chain_hist)(int32_t *, const int32_t *, int32_t *, int32_t *, size_t, int, int, void *) = nullptr;
    bool   (*chain_lookup)(int32_t *, const int32_t *, const int32_t *, size_t, int, int, int, int, int32_t *, const float *, int,
                           void *) = nullptr;
};

template <typename F>
F sym(void * p) {
    return reinterpret_cast<F>(p);
}

// ---- IKF_ROUTE_DUMP=<path> (debug, eager): per decode batch with T in 2..32, the router's top-8 experts of every visit ----
// File records (int32 fields, little endian):
//   visit record:  {step, visit, T} then T rows x 8 expert ids (the router's top-8 of that visit, row = batch row)
//   map record:    {step, -1, T}   then T rows x {seq, pos} (the batch row's sequence and position), written once per batch
// step: 1-based id of the batch, bumped per batch (run_chunk). llama_ikf_route_dump_step() returns the latest id, so the
// server can tag its acceptance lines (<path>.acc) with the verify batch they judge.
static std::atomic<int> g_rd_step{ 0 };   // route dump only; engines on different threads bump it
static FILE * route_dump_file() {
    static FILE * f = [] {
        const char * p = std::getenv("IKF_ROUTE_DUMP");
        return p && *p ? std::fopen(p, "wb") : nullptr;
    }();
    return f;
}
static void route_dump_i32(const int32_t * v, size_t n) {
    if (FILE * f = route_dump_file()) {
        std::fwrite(v, sizeof(int32_t), n, f);
        std::fflush(f);
    }
}

// ---- IKF_ROUTE_LOOKAHEAD=1 and IKF_PREFETCH=N (debug / perf, both off by default) ----
// Predictor: router of visit v+1 applied to visit v's router input NF_v, with top-IKF_PRED_K selection. The route op
// emits its ids in descending score order, so the first m entries are the top-m prediction (m = 8, 10, 12, 16).
// Scratch only: the stream and the model outputs are unchanged.
constexpr int IKF_PRED_K = 16;   // IKS_MAXK of the device router

bool lk_env_on() {
    static const bool on = [] { const char * e = std::getenv("IKF_ROUTE_LOOKAHEAD"); return e && std::atoi(e) != 0; }();
    return on;
}

struct LkBatch {
    bool on = false;                 // IKF_ROUTE_LOOKAHEAD: stats on (graphs and the runner are off)
    int v = 0;                       // visit index inside the current batch
    bool have = false;               // pa holds the prediction for visit v (made at visit v-1)
    std::vector<int> slots;          // visit index -> layer slot, in enqueue order
    float * RL = nullptr, * Wp = nullptr;                  // predictor router logits / weights scratch
    const uint8_t ** GUP = nullptr, ** DNP = nullptr;      // predictor router ptr tables scratch
    int32_t * dPred = nullptr;       // device predictions [visit][IKF_MAX_CHUNK][IKF_PRED_K]
    std::vector<int32_t> pa;         // host copy of the prediction for visit v [T][IKF_PRED_K]
};

constexpr int kLkM[4] = { 8, 10, 12, 16 };   // prediction sizes scored

struct LkPred {
    long n_tok = 0, n_union = 0;
    double mass_tot = 0;
    double ov[4] = {}, ovu[4] = {}, cov[4] = {};               // per prediction size: token overlap, union overlap, mass
    int kmax = 0;
    std::vector<long> hist = std::vector<long>(65, 0);          // top-8 overlap count of each token (clamped to 64)
    std::vector<double> ov_v, ovu_v;                            // per visit index, top-8: token sum, union sum
    std::vector<long> n_v, nu_v;
};

void lk_print(const char * name, const LkPred & p) {
    if (p.n_tok == 0) {
        fprintf(stderr, "IKF_ROUTE_LOOKAHEAD %s: no data\n", name);
        return;
    }
    fprintf(stderr, "IKF_ROUTE_LOOKAHEAD %s: tokens=%ld visit batches=%ld\n", name, p.n_tok, p.n_union);
    for (int mi = 0; mi < 4; ++mi) {
        fprintf(stderr, "  top-%-2d: token overlap |pred & act|/k = %.4f | union overlap = %.4f | weight mass covered = %.4f\n",
                kLkM[mi], p.ov[mi] / (double) p.n_tok, p.ovu[mi] / (double) std::max(1L, p.n_union),
                p.cov[mi] / std::max(1e-30, p.mass_tot));
    }
    fprintf(stderr, "  top-8 per-token overlap distribution (fraction of tokens):\n   ");
    for (int c = p.kmax; c >= 0; --c) {
        fprintf(stderr, " %d/%d=%.4f", c, p.kmax, (double) p.hist[c] / (double) p.n_tok);
    }
    fprintf(stderr, "\n  top-8 per visit (v predicted from v-1; token mean / union mean):\n");
    for (size_t v = 0; v < p.n_v.size(); ++v) {
        if (v == 0 || p.n_v[v] == 0) {
            fprintf(stderr, "   v%02zu n/a\n", v);
            continue;
        }
        fprintf(stderr, "   v%02zu %.4f / %.4f\n", v, p.ov_v[v] / (double) p.n_v[v],
                p.nu_v[v] ? p.ovu_v[v] / (double) p.nu_v[v] : 0.0);
    }
}

struct LkStats {
    LkPred pred;
    ~LkStats() {
        if (pred.n_tok) lk_print("(predictor: router_{v+1} on NF_v, top-16 selection)", pred);
    }
};

LkStats g_lk;

// Scores the predictions P (row stride IKF_PRED_K) against the actual routing A / Wt ([T][k]) of visit vis.
void lk_score(LkPred & p, size_t vis, const int32_t * P, const int32_t * A, const float * Wt, int T, int k, int n_expert) {
    if (k <= 0) return;
    p.kmax = std::max(p.kmax, k);
    if (p.ov_v.size() <= vis) {
        p.ov_v.resize(vis + 1, 0.0); p.ovu_v.resize(vis + 1, 0.0); p.n_v.resize(vis + 1, 0); p.nu_v.resize(vis + 1, 0);
    }
    std::vector<char> au(n_expert, 0);
    std::vector<std::vector<char>> pu(4, std::vector<char>(n_expert, 0));
    for (int t = 0; t < T; ++t) {
        const int32_t * pt = P + (size_t) t * IKF_PRED_K;
        int cnt[4] = { 0, 0, 0, 0 };
        for (int j = 0; j < k; ++j) {
            const int32_t a = A[t * k + j];
            const float w = Wt[t * k + j];
            if (a < 0 || a >= n_expert) continue;
            au[a] = 1;
            p.mass_tot += w;
            for (int mi = 0; mi < 4; ++mi) {
                bool in = false;
                for (int i = 0; i < kLkM[mi] && !in; ++i) in = pt[i] == a;
                if (in) { cnt[mi]++; p.cov[mi] += w; }
            }
        }
        for (int mi = 0; mi < 4; ++mi) {
            for (int i = 0; i < kLkM[mi]; ++i) {
                const int32_t e = pt[i];
                if (e >= 0 && e < n_expert) pu[mi][e] = 1;
            }
            p.ov[mi] += cnt[mi] / (double) k;
        }
        p.hist[std::min(cnt[0], 64)]++;
        p.n_tok++;
        p.ov_v[vis] += cnt[0] / (double) k;
        p.n_v[vis]++;
    }
    long ua = 0;
    for (int e = 0; e < n_expert; ++e) ua += au[e];
    if (ua == 0) return;
    p.n_union++;
    long inter0 = 0;
    for (int mi = 0; mi < 4; ++mi) {
        long inter = 0;
        for (int e = 0; e < n_expert; ++e) inter += au[e] & pu[mi][e];
        p.ovu[mi] += inter / (double) ua;
        if (mi == 0) inter0 = inter;
    }
    p.ovu_v[vis] += inter0 / (double) ua;
    p.nu_v[vis]++;
}

} // namespace

// the split graphs failed once in this process: every later engine takes the eager route
static std::atomic<bool> g_split_graphs_failed{ false };   // read and set by engines on any thread
static std::atomic<bool> g_chain_bench_done{ false };      // IKF_CHAIN_BENCH: the harness ran (or cannot run), once per process

// IKF_PIPE_SPLIT: device-1 copies of model tensors, shared by the engines of the process. Keyed by the source address, the
// device ordinal and the size; refs counts the engines holding the copy, and the last release frees it.
struct Dev1CacheKey {
    const void * src;
    int ord;
    size_t nb;
    bool operator<(const Dev1CacheKey & o) const {
        if (src != o.src) return std::less<const void *>()(src, o.src);
        if (ord != o.ord) return ord < o.ord;
        return nb < o.nb;
    }
};
struct Dev1CacheEnt {
    void * p = nullptr;
    int refs = 0;
};
static std::mutex g_dev1_mtx;   // held across the copy: engines building at the same time wait for each other
static std::map<Dev1CacheKey, Dev1CacheEnt> g_dev1_cache;

// IKF_SEG_TOKEN: process-wide device-segment token. last[ord] is the event of the most recent segment recorded on that device
// by any engine; a new segment waits on it, so with two or more engines their segments run one after another per device.
// Waits and records are enqueued under mu (the enqueue order is the order of the chain). One engine alone: no-op.
struct SegTok {
    std::mutex mu;
    std::map<int, void *> last;
    int engines = 0;
};
static SegTok g_segtok;

// Decode-path failures: every false return of the batch path logs its file:line and the last HIP error (taken once, so the
// number is the error that a failing launch or copy left on the device). Bound at create (api.rt_take_last_error); -1 before.
static int (*g_ikf_rt_last_err)(void) = nullptr;
#define IKF_FALSE_AT() do { LLAMA_LOG_ERROR("inkling fast path: false at %s:%d (rt error %d)\n", __FILE__, __LINE__, \
    g_ikf_rt_last_err ? g_ikf_rt_last_err() : -1); } while (0)

struct llama_inkling_fast::impl {
    using loop_layer = llama_model_inkling2::loop_layer;

    struct Wt {
        const ggml_tensor * t = nullptr;
        int wtype = IKF_W_BF16;
    };

    struct Layer {
        Wt wq, wk, wv, wo, wqkv_gate, attn_rel, attn_sink_proj, attn_k_conv_proj, attn_v_conv_proj;
        Wt gate_inp;
        const ggml_tensor * attn_rel_bias = nullptr, * attn_rel_clip = nullptr, * attn_q_clip = nullptr;
        const ggml_tensor * attn_k_conv = nullptr, * attn_v_conv = nullptr, * attn_post_conv = nullptr;
        const ggml_tensor * ffn_post_conv = nullptr;
        const ggml_tensor * attn_norm = nullptr, * attn_q_inp_norm = nullptr, * attn_k_inp_norm = nullptr;
        const ggml_tensor * attn_v_inp_norm = nullptr;
        const ggml_tensor * attn_res_query = nullptr, * ffn_res_query = nullptr, * ffn_norm = nullptr;
        const ggml_tensor * exp_bias = nullptr;
        const ggml_tensor * gu = nullptr, * dn = nullptr;
        int etype = 0;
        int F = 0, k = 0, n_head = 0, n_head_kv = 0, hd = 0, n_rel = 0, nk = 0, cap = 0;
        bool swa = false;
        void * kc = nullptr, * vc = nullptr;                 // [cap] bf16 or ml8_4 rows (see kv_fmt)
        const uint8_t * lutk = nullptr, * lutv = nullptr;    // ml8_4 LUTs (device) for this visit
        float * conv = nullptr;
        float * qq = nullptr;   // SWA loop mix: attn_res_query row 0 replicated 3x ([3][D]), see layer()
        void * kc_hi = nullptr, * vc_hi = nullptr;   // IKF_KV_SPILL (device-1 full layers): dev0 rows p >= spill_c1, biased
        int cap_hi = 0;                              // rows per seq of kc_hi / vc_hi (n_ctx - spill_c1)
        void * stg_k = nullptr, * stg_v = nullptr;   // IKF_VR_SWASTAGE (SWA visits): one-sequence staging ring, cap_st rows
        int cap_st = 0;
    };

    const llama_model * model = nullptr;
    Api api {};
    void * reg = nullptr;
    void * st  = nullptr;
    std::vector<std::pair<void *, bool>> allocs;   // (ptr, pinned host)
    std::map<int, std::pair<size_t, int>> mem_by_line;   // IKF_MEM_LOG: call line -> (bytes, allocs)
    // Captured graphs of batch bodies keyed by Tc * IKF_GRAPH_KEY_T + n_out (one graph per batch length and
    // output count; the device pointers are fixed, positions and output indices are read on device). nullptr = the
    // capture could not be instantiated: that key runs eagerly.
    std::map<int, void *> graphs;
    // IKF_RUNNER=1: persistent-runner programs (rdna4-fast/rfp-prog.h) recorded instead of graphs, same keys
    std::map<int, void *> progs;
    // IKF_RUNNER=2: segment lists (rfp_seglist, recorded eagerly on the first call of a key) and their captured graphs
    std::map<int, void *> seglists;
    std::map<int, void *> seggraphs;

    int D = 0, V = 0, n_slot = 0, n_phys = 0, start = 0, end = 0, n_passes = 0, len = 0;
    int n_ctx = 0, block = 0, n_swa = 0, nconv = 0, nsconv = 0, n_extent_full = 0, n_expert = 0, gate_rank = 0;
    int chunk = IKF_MAX_CHUNK;       // prefill chunk: max batch T and size of the large per-chunk buffers (IKF_CHUNK)
    int nh_max = 0, hd_max = 0, nkv_max = 0, nk_max = 0, nrel_max = 0, k_max = 0, F_max = 0;
    int log_floor = 1;
    float eps = 1e-6f, qk_clip = 0, rel_clip = 0, log_alpha = 0, situ_beta = 1, situ_lb = 0, softcap = 0, w_scale = 1;
    int nb = 0;      // attention-residual blocks of the current pass in BS
    int bs_n = IKF_MAX_STATES;    // BS slots allocated (IKF_VR_BS): ceil(n_layer / block) + 1, set in create()
    int bank_n = IKF_MAX_STATES;  // BANKS slots (IKF_VR_BANKS): blocks one core loop pushes, set in create()
    bool ready = false;

    // ---- sequences ----
    // Per-sequence device state lives side by side (inkling-fast.h IKF_MS_T): KV rows of sequence s at rows
    // [s*cap, (s+1)*cap) of each visit's cache, conv history at arena conv + s*conv_seq. Batches of T <= IKF_MS_T read the
    // sequence of every token from the device table MS (so one captured graph serves every sequence mix); larger
    // batches are single-sequence and get host-offset pointers (cur_seq).
    int n_seq = 1;
    bool dchunk = false;      // decode-path batch with 16 < T <= cap: dense / router / MoE run in 16-token decode chunks
    int cur_seq = 0;          // sequence of an eager batch with T > IKF_MS_T
    bool cur_multi = false;   // the current batch holds more than one sequence
    bool swa_stage_on = false;   // IKF_VR_SWASTAGE: per-sequence SWA rings are n_swa + IKF_SWA_SLACK rows, prefill uses staging
    bool cur_stage = false;      // the current batch is a single-sequence prefill chunk (T > IKF_MS_T) on the staging rings
    bool cur_segall = false;  // IKF_ATT_FUSE: every segment has GQA * len <= 16 (ikf_attn_args::seg_all, kv heads != 4)
    int cur_segnt = 1;        // shard (4 kv heads) segment tiles NT = ceil(GQA * longest segment / 16), 1..3 (ikf_attn_args::seg_nt)
    bool cur_segfit = false;  // shard: every segment has GQA * len <= 16 * cur_segnt (ikf_attn_args::seg_all, IKF_ATT_FUSE)
    bool cur_spill = false;   // IKF_KV_SPILL: this batch reaches past spill_c1 (set in run_chunk; graph key bit 8)
    // graph / program key bits of the batch shape (the launch set of the attention depends on them)
    // bits 16 / 32: cur_segnt - 1 (launch config of the shard segment kernels), bit 64: cur_segfit (seg_all of the shard)
    int key_mode() const { return (cur_multi ? 1 : 0) + (cur_segall ? 2 : 0) + (rec_steps ? 4 : 0) + (cur_spill ? 8 : 0) +
                                  16 * (cur_segnt - 1) + (cur_segfit ? 64 : 0); }
    int32_t * MS = nullptr;   // device [3][IKF_MS_T] sequence table (see inkling-fast.h)

    std::vector<Layer> L;
    std::vector<loop_layer> loops;   // core loop controllers, index ip - start
    LkBatch lk;                      // IKF_ROUTE_LOOKAHEAD / predictor state (off unless an env var is set)
    bool rd_on = false;              // IKF_ROUTE_DUMP: the batch being run is a dumped verify batch (eager, synced)
    int rd_visit = 0;                // IKF_ROUTE_DUMP: router visit index within the batch (0..visits-1)
    // ---- IKF_GRAPH_CHECK=1 (debug): a graphed batch with Tc > IKF_GRAPH_T_MAX runs twice from the same state: pass 0 =
    // fresh graph capture (checkpoint copies after every visit), pass 1 = eager body. The eager result is the output.
    // Prints the first visit whose checkpoint differs, the LOG rows and the conv state (max abs diff). Needs IKF_RUNNER unset.
    bool gc_on = false;              // checkpoint copies enabled (capture of pass 0, or pass 1)
    int gc_pass = 0;                 // 0 = graph pass, 1 = eager pass
    int gc_vis = 0;                  // visit index within the current pass
    std::vector<int> gc_slot;        // layer slot of each visit
    std::vector<float *> gc_ck[2];   // [pass][visit] checkpoint [IKF_MS_T][D] (rows of the batch in use)
    float * gc_conv0 = nullptr;      // arena 0 conv snapshot before the batch
    bool pf_on = false;              // IKF_PREFETCH: prefetch of the next visit's predicted experts on pf_stream
    bool pf_pending = false;         // a prefetch was forked after the previous visit's MoE and is not yet joined
    bool oracle_on = false;          // IKF_PREFETCH_ORACLE: prefetch of the actual routed experts, main stream
    int pf_n = 0, pf_blocks = 32, or_blocks = 128;   // predicted experts per token; prefetch blocks; oracle blocks
    int64_t pf_max_bytes = 48LL << 20;                // IKF_PREFETCH_MAXB: byte cap per prefetch
    void * pf_stream = nullptr, * ev_fork = nullptr, * ev_join = nullptr;   // ev_join = prefetch done
    unsigned * pf_sink = nullptr;    // dummy store target of the prefetch kernel

    // scratch (T_max rows)
    float *A = nullptr, *B = nullptr, *Y = nullptr, *PRE = nullptr, *MSG = nullptr;
    float *MSG1[2] = {};            // prefill (T > IKF_MS_T): messages of one core layer, double buffer [4][T][D]
    float *BANKS = nullptr;         // prefill: bank snapshot, IKF_MAX_STATES blocks of chunk * D floats
    float *N0 = nullptr, *N1 = nullptr, *N2 = nullptr, *M0 = nullptr, *M1 = nullptr, *M2 = nullptr, *C = nullptr;
    float *Qr = nullptr, *Kr = nullptr, *Vr = nullptr, *KD = nullptr, *VD = nullptr, *Rr = nullptr, *SK = nullptr;
    float *G = nullptr, *Qo = nullptr, *Ro = nullptr, *ATT = nullptr, *WO = nullptr;
    float *PAIR = nullptr, *GT = nullptr, *GA = nullptr, *GF = nullptr;
    float *RL = nullptr, *NF = nullptr, *MF = nullptr, *W = nullptr, *GUP = nullptr, *H = nullptr, *DN = nullptr,
          *MO = nullptr;
    float *HN = nullptr, *HX = nullptr, *LOG = nullptr;
    float *BS[IKF_MAX_STATES] = {};
    int32_t *TOK = nullptr, *POS = nullptr, *IDX = nullptr, *IDX0 = nullptr, *RIDS = nullptr;
    const uint8_t ** GUP_PTR = nullptr, ** DNP_PTR = nullptr;
    int32_t * stage = nullptr;   // pinned host: [TOK | POS | IDX], IKF_MAX_CHUNK each, then the MS table (3*IKF_MS_T)
    // token_embd lives in host memory (llama.cpp keeps the input embedding on the CPU): rows are gathered on the
    // CPU into emb_stage (pinned) and uploaded to EMB [T][D] bf16; embed_norm then reads EMB with identity ids.
    bool emb_host = false;
    uint16_t * emb_stage = nullptr; uint16_t * EMB = nullptr; int32_t * IOTA = nullptr;
    // IKF_PIPE: the embedding table is copied to the device (TE, V-row bf16 of token_embd) so the lookup of a
    // device-fed token needs no host gather; emb_dev selects it for every batch when the table is on the host.
    uint16_t * TE = nullptr;
    bool emb_dev = false;

    // ---- IKF_GPU_ARGMAX / IKF_PIPE state ----
    // gpu_argmax: the greedy id of every output row is computed on device (IDS) and copied D2H asynchronously into
    // ids_ring; the logits stay on device (lazy_*) until llama_get_logits* asks for them. pipe_on (single sequence,
    // T = 1 greedy): the step after a committed one is enqueued before the host reads its input, its input being the
    // device argmax (TOK). pipe_pend: that lookahead step (position sq[0].n_past) is enqueued and not yet validated.
    bool gpu_argmax = false;
    bool pipe_on = false;
    bool pipe_pend = false;
    int  pipe_miss = 0;                 // consecutive lookahead misses (sampled output): see pipe_t1
    int32_t * IDS = nullptr;            // device [IKF_MAX_CHUNK] argmax ids of one batch
    int32_t * ids_ring = nullptr;       // pinned host [2][IKF_MAX_CHUNK]: half h holds ids of the rows of that batch
    void * ev_ids[2] = {};              // recorded behind the ids copy of half h
    void * ev_h2d[2] = {};              // recorded behind the staging upload of half h (reuse guard of the staging)
    float * LOG0 = nullptr;             // LOG as allocated (even positions in pipe mode)
    float * LOG1 = nullptr;             // [V] odd-position logit row (pipe mode): the lookahead never overwrites LOG0
    float * conv_pre = nullptr;         // [conv_seq] conv state before the pending lookahead step (undo)
    int32_t * pipe_stage = nullptr;     // pinned host [2][3*IKF_MS_T + 2*IKF_MAX_CHUNK]: MS | TOK | POS per parity
    float * lazy_src = nullptr;         // LOG rows of the last graphed batch, copied to lazy_dst when requested
    float * lazy_dst = nullptr;
    int     lazy_n = 0;
    int64_t lazy_row0 = 0;              // output row of lazy_src[0] (lazy_dst = logits + lazy_row0 * n_vocab)
    bool    dev_rows_valid = false;     // lazy_src rows still hold this decode call's logits (gumbel_rows); not cleared by materialize
    static constexpr int gum_n = 32;    // gumbel_rows: max rows and max banned ids per call
    int32_t * GUM = nullptr;            // device [gum_n] sampled ids
    int32_t * gum_ring = nullptr;       // pinned host [gum_n]
    static constexpr int rej_stride = 3 + 2 * 16;   // reject_rows out per row: lse, best score, best id, 16 x (l_e, G_e)
    float * REJ = nullptr;              // device [gum_n * rej_stride]
    float * rej_ring = nullptr;         // pinned host [gum_n * rej_stride]
    bool    lazy_on = false;
    bool    ids_ok = false;             // ids of the current decode call are produced (no eager chunk so far)
    int64_t dec_row0 = 0;               // first logit row of the current decode call
    int64_t ids_row0 = 0;               // ids valid for rows [ids_row0, ids_row0 + ids_n) at ids_ring[ids_half * IKF_MAX_CHUNK + row - ids_row0]
    int     ids_n = 0;
    int     ids_half = 0;
    void * ws_gemm = nullptr, * ws_att = nullptr, * ws_moe = nullptr;
    int kv_fmt = IKF_KV_ML8_4;      // IKF_KV env: ml8_4 (default) or bf16
    int kv_sc = 2;                  // ml8_4 fp16 scales per 256-value block: IKF_KV_SCALES 2 (default) or 1 (legacy)
    float * kvtmp = nullptr;        // ml8_4: f32 K|V rows of one prep call [chunk][2*nk_max]
    uint16_t * w16 = nullptr;       // ML8 dense weights: bf16 dequant scratch of one weight (prefill), w16_elems values
    void * head_ml8 = nullptr;      // IKF_HEAD_ML8: ML8 copy of output.weight (rows V), used for n <= IKF_MS_T only
    bool head_host = false;         // output.weight is host memory: head_ml8 is the only head copy, no device head
    // IKF_HEAD_SCREEN (ik-screen.cu): scr_on = the greedy head of eligible calls (scr_eligible) is screened: IDS / scr_ovf come
    // from the screen and LOG is not filled; the logits readers recompute it exactly (screen_ensure_lazy, head_exact).
    bool scr_on = false, scr_check = false;
    float scr_eps = 0.0f;
    void * scr_p4 = nullptr, * scr_s4 = nullptr, * scr_dm = nullptr, * scr_hi = nullptr, * scr_wg = nullptr;
    unsigned * scr_lenc = nullptr, * scr_bad = nullptr;
    int * scr_pool_v = nullptr, * scr_pool_t = nullptr, * scr_pool_n = nullptr, * scr_ovf_pool = nullptr, * scr_ovf = nullptr;
    float * scr_xs = nullptr, * scr_yp = nullptr, * scr_stage = nullptr, * scr_sx = nullptr, * scr_logx = nullptr;
    int32_t * scr_idsx = nullptr, * scr_ovf_ring = nullptr;   // scr_ovf_ring: pinned host [2 * IKF_MAX_CHUNK]
    std::vector<int> scr_gs, scr_gn;                          // per ids ring index: group start / size
    std::vector<uint8_t> scr_grp;                             // per ids ring index: 0 not screened, 1 screened, 2 resolved
    bool scr_lazy = false, scr_lazy_done = false; int scr_lazy_off = 0;
    int64_t scr_nfix = 0, scr_nchk = 0, scr_nbad = 0;
    size_t w16_elems = 0;
    size_t ws_gemm_bytes = 0, ws_att_bytes = 0, ws_moe_bytes = 0;

    // ---- rewind / state (see the design notes in reports/FP-W8.txt) ----
    // Conv history of the visit slots of each arena (one arena per device), so a snapshot is one copy per arena.
    // Snapshot arena: SN_DEC decode-end snapshots then SN_CHK chunk-end snapshots.
    static constexpr int SN_DEC = 16;   // array maximum of the decode-end ring (IKF_SN_DEC sets sn_dec)
    static constexpr int SN_CHK = 2;
    size_t conv_elems = 0;                 // floats of conv history per visit slot
    // Two-card layout (P6b-1). Visit slot il is owned by arenas[owner_dev[il]]; its local index there is loc[il].
    // Arena d holds [n_seq][n_loc * conv_elems] of conv history, [n_seq][SN_DEC + SN_CHK][conv_seq] of snapshots and
    // [n_seq][n_tok][conv_seq] of steps. Sequence s of slot il: conv_seq_ptr(d, s) + loc[il] * conv_elems.
    // The default (no split) has one arena, owner 0 for every slot and loc[il] == il (same layout as before).
    struct DevArena {
        int ord = 0;                       // HIP device ordinal
        int n_loc = 0;                     // visit slots held
        size_t conv_seq = 0;               // floats of conv history per sequence on this arena
        float * conv = nullptr;
        float * snap = nullptr;
        float * steps = nullptr;
        void * st = nullptr;               // stream on ord
    };
    std::vector<DevArena> arenas;
    std::vector<int> owner_dev, loc;       // [n_slot]
    int pipe_S = 0;                        // IKF_PIPE_SPLIT: visit index of the cut (n_slot = no split)
    bool pipe_chk = false;                 // IKF_PIPE_CHECK=1
    bool two_card = false;                 // IKF_PIPE_SPLIT < n_slot: device 1 runs visits [pipe_S, n_slot)
    int view = 0;                          // device of the current members (scratch, stream, tables): 0 or 1
    bool pre_send = false;                 // the handoff carries PRE (a pass restart at or after the cut reads it)
    void * xslot = nullptr;                // handoff slot (fine-grained, device 0)
    unsigned * xerr = nullptr;             // [2] handoff error word: timeout flag, seq (fine-grained, device 0)
    unsigned xseq = 0;                     // seq of the last handoff
    unsigned * xerr_h = nullptr;
    // two-card graphs: device 0's segment (visits [0,S), the send) and device 1's segment (receive, visits [S,48), head, taps)
    // are two graphs; ev_xfer orders them (G0 on st0, event, G1 on device 1's stream)
    std::map<int, void *> graphs0, graphs1;
    ikf_pm4 pm4;                           // IKF_PM4 (off by default): PM4 replay of the graph launches below
    // every engine graph_free goes through here so the PM4 key of a freed exec cannot match a later exec
    void graph_free_(void * e) { pm4.on_free(); api.graph_free(e); }
    // device index dev (arena index) graph launch; rec = may record (see ikf_pm4)
    int graph_launch_(int dev, void * exec, void * s, bool rec = true) {
        return pm4.launch(dev, exec, s, rec, [&] { return api.graph_launch(exec, s); });
    }
    void * cap_exec0 = nullptr;
    int split_cap = 0;          // 1: device-0 segment capturing, 2: device-1 segment capturing
    bool split_graphs = false;
    void * ev_xfer = nullptr;
    void * ev_send = nullptr;      // eager handoff: recorded on device 0 behind the sends, waited on device 1 before the pulls
    bool xdev_spin = false;        // IKF_XDEV_SPIN=1: the bounded poll (ikf_xdev_recv) instead of the event-ordered pull (bench)
    void * ev_h2d_d1 = nullptr;   // device-1 staging guard (two cards): recorded on device 1's stream after its uploads           // pinned host copy of xerr, read after the step's device-0 sync
    bool wchk_done = false;   // IKF_PIPE_DIFF: the device-1 weight checksums ran (once)
    // IKF_PIPE_DIFF stage trace: the first rows of each intermediate of visit V (IKF_PIPE_DIFF_VISIT; default pipe_S, or 42
    // when not split) in the traced chunk. Each record is a tag, whether its words are ints, and its values.
    struct StageRec {
        std::string tag;
        bool is_int;
        std::vector<float> data;
    };
    std::vector<StageRec> stage_rec;
    int diff_visit_id = -1, cur_visit = -1;
    bool stage_on = false;
    int visit_for_stage() const { return diff_visit_id >= 0 ? diff_visit_id : (two_card ? pipe_S : 42); }
    void diff_stage(const char * tag, const void * p, int rows, size_t cols, bool is_int) {
        if (!stage_on || !p || rows <= 0 || cols == 0) return;
        const int r = std::min(rows, 4);
        StageRec rec { tag, is_int, std::vector<float>((size_t) r * cols) };
        if (api.memcpy(rec.data.data(), p, rec.data.size() * sizeof(float), 1, st) != 0) {
            LLAMA_LOG_WARN("IKF_PIPE_DIFF stage %s: copy failed\n", tag);
            return;
        }
        stage_rec.push_back(std::move(rec));
    }
    // IKF_PIPE_DIFF: a head-side record of the traced chunk (not a layer stage)
    void diff_stage_vec(const char * tag, std::vector<float> v) {
        if (diff_active) stage_rec.push_back(StageRec { tag, false, std::move(v) });
    }
    // writes the stage records to IKF_PIPE_DIFF_OUT.stages
    void stage_write() const {
        if (diff_out.empty()) return;
        FILE * f = std::fopen((diff_out + ".stages").c_str(), "wb");
        if (!f) return;
        const int64_t n = (int64_t) stage_rec.size();
        std::fwrite(&n, sizeof(n), 1, f);
        for (const auto & r : stage_rec) {
            const int64_t tl = (int64_t) r.tag.size(), ii = r.is_int ? 1 : 0, nv = (int64_t) r.data.size();
            std::fwrite(&tl, sizeof(tl), 1, f);
            std::fwrite(r.tag.data(), 1, r.tag.size(), f);
            std::fwrite(&ii, sizeof(ii), 1, f);
            std::fwrite(&nv, sizeof(nv), 1, f);
            std::fwrite(r.data.data(), sizeof(float), r.data.size(), f);
        }
        std::fclose(f);
    }
    // compares the stage records with IKF_PIPE_DIFF_REF.stages (same order): max_abs per stage, and the first differing one
    void stage_cmp() const {
        if (diff_ref.empty()) return;
        FILE * f = std::fopen((diff_ref + ".stages").c_str(), "rb");
        if (!f) {
            LLAMA_LOG_WARN("IKF_PIPE_DIFF: no stage reference %s.stages\n", diff_ref.c_str());
            return;
        }
        int64_t n = 0;
        if (std::fread(&n, sizeof(n), 1, f) != 1) {
            std::fclose(f);
            return;
        }
        std::string first;
        for (int64_t i = 0; i < n; ++i) {
            int64_t tl = 0, ii = 0, nv = 0;
            if (std::fread(&tl, sizeof(tl), 1, f) != 1) break;
            std::string tag((size_t) tl, '\0');
            if (std::fread(&tag[0], 1, (size_t) tl, f) != (size_t) tl) break;
            if (std::fread(&ii, sizeof(ii), 1, f) != 1 || std::fread(&nv, sizeof(nv), 1, f) != 1) break;
            std::vector<float> ref((size_t) nv);
            if (std::fread(ref.data(), sizeof(float), ref.size(), f) != ref.size()) break;
            if ((size_t) i >= stage_rec.size() || stage_rec[(size_t) i].tag != tag || stage_rec[(size_t) i].data.size() != ref.size()) {
                LLAMA_LOG_WARN("IKF_PIPE_DIFF stage sequence differs at record %lld (reference '%s', here '%s')\n", (long long) i,
                               tag.c_str(), (size_t) i < stage_rec.size() ? stage_rec[(size_t) i].tag.c_str() : "-");
                break;
            }
            const auto & h = stage_rec[(size_t) i].data;
            if (ii) {
                size_t bad = 0;
                for (size_t k = 0; k < ref.size(); ++k) bad += std::memcmp(&h[k], &ref[k], sizeof(float)) != 0;
                LLAMA_LOG_WARN("IKF_PIPE_DIFF stage %-8s ints: %zu of %zu words differ\n", tag.c_str(), bad, ref.size());
                if (bad && first.empty()) first = tag;
            } else {
                float mx = 0.0f, rmx = 0.0f;
                for (size_t k = 0; k < ref.size(); ++k) {
                    mx = std::max(mx, std::fabs(h[k] - ref[k]));
                    rmx = std::max(rmx, std::fabs(ref[k]));
                }
                LLAMA_LOG_WARN("IKF_PIPE_DIFF stage %-8s max_abs %.6g (ref max_abs %.6g)\n", tag.c_str(), (double) mx, (double) rmx);
                if (mx > 0.0f && first.empty()) first = tag;
            }
        }
        std::fclose(f);
        LLAMA_LOG_WARN("IKF_PIPE_DIFF first differing stage: %s\n", first.empty() ? "none" : first.c_str());
    }
    void * xslot_m = nullptr, * xslot_b = nullptr;   // handoff slots: loop messages (MSG) and the jit pass bank (BANKS)
    // ---- IKF_PIPE_MB (two cards): micro-batches run one after the other (run_chunk_mb) ----
    // Set k: the host stage, the MS | TOK | POS and IDX blocks of each device, and the handoff slots. Set 0 is the set
    // create() allocates (the members hold it between batches); set 1 is the second micro-batch's. use_mb_set(k) swaps a
    // set into the members (view 0) and the device-1 scratch pointers.
    struct MbSet {
        int32_t * stage = nullptr;
        int32_t * MS = nullptr, * IDX = nullptr;     // device 0
        int32_t * MS1 = nullptr, * IDX1 = nullptr;   // device 1
        void * xslot = nullptr, * xslot_m = nullptr, * xslot_b = nullptr;
        unsigned * xerr = nullptr, * xerr_h = nullptr;
    };
    MbSet mb_set[2];
    bool mb_on = false;    // IKF_PIPE_MB=1 on a two-card engine
    bool mb_sub = false;   // the batch being run is one micro-batch of run_chunk_mb (eager, no bookkeeping, no graphs)
    int tap_row0 = 0;      // first tap row of the micro-batch being run (tap_buf offset)
    // IKF_PIPE_DIFF: trace of the first chunk (stream rows after every visit, logits) for split vs single-card runs
    bool diff_on = false, diff_done = false, diff_active = false;   // diff_active: this run_chunk is traced
    int diff_target = -1, diff_calls = 0;   // IKF_PIPE_DIFF_CHUNK: n-th run_chunk call (-1: first with T > 1)
    uint64_t diff_hash = 0;                 // identity of the traced chunk: tokens, sequences, positions at its start
    int diff_tc = 0, diff_nout = 0;
    std::string diff_out, diff_ref;
    std::vector<std::vector<float>> diff_x;   // [visit][diff_rows * D]
    int diff_rows = 0;
    std::vector<float> diff_logits;
    bool no_fuse_post = false;   // IKF_NO_FUSE_POST=1: the FFN post conv is never deferred (same kernels on both sides)
    // A ring slot of SWA layer holds positions [n - cap, n). Positions [q - n_swa + 1, q) are needed by a query at
    // q, so a restore to q is exact iff n - q <= cap - n_swa + 1 (min over the SWA visit slots; see create()).
    int64_t swa_slack = 0;
    llama_pos sync_from = 0;   // sync_memory_append: the memory already holds [0, sync_from) of the sequence
    struct Seq {
        int n_past = 0;
        std::vector<int32_t> hist;         // token id at each position [0, n_past)
        std::vector<int32_t> ends;         // lengths at which a batch (decode step or prefill chunk) ended, increasing
        int32_t snap_pos[SN_DEC + SN_CHK];
        int dec_next = 0, chk_next = 0;
        int32_t step_start = 0, step_len = 0;   // last batch with recorded steps: start position, length (0 = none)
        Seq() { for (int32_t & x : snap_pos) x = -1; }
    };
    std::vector<Seq> sq;
    // Fast rewind (IKF_REWIND_FAST): every batch of 2..n_tok tokens records the conv history after each prefix
    // (step_seq_ptr(d, q, j)), so a rewind inside the last batch of q is one copy (rewind_fast). IKF_REWIND_CHECK=1 also
    // runs the replay and compares the two conv states.
    bool fast_rw = false, fast_chk = false, rec_steps = false;   // rec_steps: the batch being run records its steps
    bool conv_fold = false;   // IKF_CONV_FOLD: WO / MO conv steps written by the post conv + mix (not by ikf_conv_steps)
    bool wo_pma = false;      // IKF_WO_PMA: the WO GEMV runs inside the post conv + mix (ikf_wo_post_mix)
    bool conv_kv = false;     // IKF_CSFOLD: K / V conv steps written by the attention prep (not by ikf_conv_steps / _2)
    bool ctrl_fused_on = false, conv2_on = false, router_t32 = false;
    int ctrl_fused_mode = 0;   // IKF_CTRL_FUSED: 1 (one launch, grid barrier) or 2 (three launches, no barrier)
    // IKF_CTRL_SERIAL (default on; 0 = off; off under IKF_RUNNER): prefill (T > IKF_MS_T) runs the attention controllers q, k, v one
    // at a time, so the controller scratch (M, C, PAIR, GT, GA, GF) is sized for one controller of chunk rows, plus the
    // stack of the decode batches (T <= IKF_MS_T). Decode and the msg == null layers are unchanged.
    bool ctrl_serial = false;
    // controller scratch rows of a set with TS shared rows: 3 stacked controllers (default), or one chunk-sized controller
    // with the decode stack (3 * IKF_MS_T rows) when ctrl_serial
    int ctrl_rows(int TS) const { return ctrl_serial ? std::max(TS, 3 * IKF_MS_T) : 3 * TS; }
    // IKF_CTRL_FUSED, IKF_CONV_STEPS1, IKF_ROUTER_T32 (off under IKF_RUNNER)
    const float * cp_src = nullptr; float * cp_dst = nullptr; int64_t cp_n = 0; bool cp_done = false;   // block push folded into ikf_ctrl_fused
    int n_tok = 0;                         // steps per sequence (IKF_REWIND_STEPS, default ikf_t_fast())
    float * chk_conv = nullptr, * chk_fast = nullptr, * chk_snap = nullptr;   // check scratch

    // whole-sequence state of sequence s on arena d (all slots of that arena)
    float * conv_seq_ptr(int d, int s) const { return arenas[d].conv + (size_t) s * arenas[d].conv_seq; }
    int sn_dec = 8;   // decode-end snapshots per sequence (IKF_SN_DEC, default 8; 1..SN_DEC)
    int sn_tot() const { return sn_dec + SN_CHK; }
    float * snap_seq_ptr(int d, int s, int i) const {
        return arenas[d].snap + ((size_t) s * sn_tot() + i) * arenas[d].conv_seq;
    }
    float * step_seq_ptr(int d, int s, int j) const {
        return arenas[d].steps + ((size_t) s * n_tok + (size_t) (j - 1)) * arenas[d].conv_seq;
    }
    // per-slot pointers: sequence s of visit slot il, and the steps base of slot il (sequence 0)
    float * conv_slot(int s, int il) const { return conv_seq_ptr(owner_dev[il], s) + (size_t) loc[il] * conv_elems; }
    float * steps_at(int il) const { return arenas[owner_dev[il]].steps + (size_t) loc[il] * conv_elems; }
    size_t cseq_of(int il) const { return arenas[owner_dev[il]].conv_seq; }
    // makes device d current before work for it is recorded; no-op without a split
    bool dev_enter(int d) const {
        if (arenas.size() < 2) return true;
        return api.rt_set_device && api.rt_set_device(arenas[d].ord) == 0;
    }
    // IKF_PIPE_CHECK: the current device must own visit slot il before work for it is launched
    bool pipe_assert(int il) const {
        if (!pipe_chk || !api.rt_get_device) return true;
        const int cur = api.rt_get_device();
        if (cur == arenas[owner_dev[il]].ord) return true;
        LLAMA_LOG_ERROR("%s: visit slot %d is owned by device %d, current device is %d\n", __func__, il,
                        arenas[owner_dev[il]].ord, cur);
        return false;
    }
    // ---- P6b-2b: per-device weights and scratch (IKF_PIPE_SPLIT < n_slot only; the forward pass does not run visits on
    // device 1 yet). Device 1 gets shadow tensors: ggml_tensor copies with the source metadata (type, ne, nb, flags) and
    // data pointing at the device-1 copy of the bytes, so the Layer / loop_layer / head fields are read the same way.
    // Device 0 keeps the loader's tensors (L, loops, the head members) and the buffers of create().
    struct Scratch {
        float *A = nullptr, *B = nullptr, *Y = nullptr, *PRE = nullptr, *MSG = nullptr;
        float *MSG1[2] = {};
        float *BANKS = nullptr;
        float *N0 = nullptr, *N1 = nullptr, *N2 = nullptr, *M0 = nullptr, *M1 = nullptr, *M2 = nullptr, *C = nullptr;
        float *Qr = nullptr, *Qo = nullptr, *G = nullptr, *ATT = nullptr, *Kr = nullptr, *Vr = nullptr;
        float *KD = nullptr, *VD = nullptr, *Rr = nullptr, *Ro = nullptr, *SK = nullptr, *WO = nullptr;
        float *PAIR = nullptr, *GT = nullptr, *GA = nullptr, *GF = nullptr;
        float *RL = nullptr, *NF = nullptr, *MF = nullptr, *W = nullptr, *GUP = nullptr, *H = nullptr, *DN = nullptr,
              *MO = nullptr;
        float *HN = nullptr, *HX = nullptr, *LOG = nullptr;
        float *BS[IKF_MAX_STATES] = {};
        int32_t *MS = nullptr, *TOK = nullptr, *POS = nullptr, *IDX = nullptr, *IDX0 = nullptr, *RIDS = nullptr;
        int32_t *IDS = nullptr;                                  // only with gpu_argmax
        const uint8_t ** GUP_PTR = nullptr, ** DNP_PTR = nullptr;
        float *kvtmp = nullptr;                                  // ml8_4 KV only
        uint16_t *w16 = nullptr;                                 // ML8 dense dequant scratch (w16_elems)
        void *ws_gemm = nullptr, *ws_att = nullptr, *ws_moe = nullptr;
        size_t bytes = 0;                                        // device bytes allocated for this set (device 1 only)
    };
    struct DevHead {
        ggml_tensor * output_norm = nullptr, * output_res_query = nullptr;
        ggml_tensor * output = nullptr;   // the bf16 LM head, only when it is device-resident (not head_host)
        void * head_ml8 = nullptr;        // IKF_HEAD_ML8 copy (raw bytes, not a tensor)
    };
    struct DevWeights {
        std::vector<Layer> L;             // [n_slot]: the slots device 1 owns; other entries stay default
        std::vector<loop_layer> loops;    // [len]: the core layers device 1 runs; other entries stay empty
        DevHead head;
        size_t bytes_layers = 0, bytes_loops = 0, bytes_head = 0;
    };
    DevWeights wdev1;
    Scratch scr[2];                                     // [0] = the members above (snapshot), [1] = device 1
    std::vector<std::unique_ptr<ggml_tensor>> shadows;  // owns the shadow tensors of wdev1
    char * qkv_ws = nullptr;                            // qkv_check scratch (debug path), per engine
    size_t qkv_ws_have = 0;
    std::vector<Dev1CacheKey> dev1_held;                // shared device-1 copies this engine holds a reference on

    // the device-0 scratch set as Scratch pointers (create() allocates it through the members)
    Scratch dev0_scratch() const {
        Scratch sc;
        sc.A = A; sc.B = B; sc.Y = Y; sc.PRE = PRE; sc.MSG = MSG;
        sc.MSG1[0] = MSG1[0]; sc.MSG1[1] = MSG1[1]; sc.BANKS = BANKS;
        sc.N0 = N0; sc.N1 = N1; sc.N2 = N2; sc.M0 = M0; sc.M1 = M1; sc.M2 = M2; sc.C = C;
        sc.Qr = Qr; sc.Qo = Qo; sc.G = G; sc.ATT = ATT; sc.Kr = Kr; sc.Vr = Vr; sc.KD = KD; sc.VD = VD;
        sc.Rr = Rr; sc.Ro = Ro; sc.SK = SK; sc.WO = WO; sc.PAIR = PAIR; sc.GT = GT; sc.GA = GA; sc.GF = GF;
        sc.RL = RL; sc.NF = NF; sc.MF = MF; sc.W = W; sc.GUP = GUP; sc.H = H; sc.DN = DN; sc.MO = MO;
        sc.HN = HN; sc.HX = HX; sc.LOG = LOG;
        for (int i = 0; i < IKF_MAX_STATES; ++i) sc.BS[i] = BS[i];
        sc.MS = MS; sc.TOK = TOK; sc.POS = POS; sc.IDX = IDX; sc.IDX0 = IDX0; sc.RIDS = RIDS; sc.IDS = IDS;
        sc.GUP_PTR = GUP_PTR; sc.DNP_PTR = DNP_PTR; sc.kvtmp = kvtmp; sc.w16 = w16;
        sc.ws_gemm = ws_gemm; sc.ws_att = ws_att; sc.ws_moe = ws_moe;
        return sc;
    }
    // copies nb bytes into a new device-1 buffer (zeroed on the device-1 stream first). host_src: the source is host memory.
    // Device-0 sources are read by the device-1 stream (kind 2 = device-to-device; the runtime stages if peer access is off).
    // Bytes a device-0 tensor occupies in its buffer: the backend's allocation size, which covers the packed expert axis of the
    // radiance / ML8 MoE layouts (nb[3] = E*P, past ggml_nbytes) and quantized row padding. Never less than ggml_nbytes.
    static size_t expert_extent(const ggml_tensor * t) {
        size_t n = ggml_nbytes(t);
        if (t->buffer && !ggml_backend_buffer_is_host(t->buffer)) {
            n = std::max(n, ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(t->buffer), t));
        }
        return n;
    }
    // Device-0 bytes go through the host: D2H on the device-0 stream, then H2D on the device-1 stream. No cross-device
    // copy, so no peer access is needed at load time. Host sources are copied directly.
    // shared copy (model tensors): one buffer per (source, device, size) for the process, see g_dev1_cache
    bool dev1_copy_shared(const void * src, size_t nb, bool host_src, void *& out, size_t & bytes) {
        const Dev1CacheKey key { src, arenas[1].ord, nb };
        std::lock_guard<std::mutex> lock(g_dev1_mtx);
        auto it = g_dev1_cache.find(key);
        if (it != g_dev1_cache.end()) {
            it->second.refs++;
            dev1_held.push_back(key);
            out = it->second.p;
            bytes += nb;
            return true;
        }
        std::vector<uint8_t> stage;
        const void * hsrc = src;
        if (!host_src) {
            stage.resize(nb);
            if (!dev_enter(0) || api.memcpy(stage.data(), src, nb, 1, arenas[0].st) != 0) return false;
            hsrc = stage.data();
        }
        if (!dev_enter(1)) return false;
        void * p = api.rt_malloc(nb);   // not in allocs: the cache owns it
        if (!p || api.memset(p, 0, nb, arenas[1].st) != 0 || api.memcpy(p, hsrc, nb, 0, arenas[1].st) != 0 ||
            api.stream_sync(arenas[1].st) != 0) {
            if (p) api.rt_free(p);
            return false;
        }
        g_dev1_cache[key] = Dev1CacheEnt { p, 1 };
        dev1_held.push_back(key);
        out = p;
        bytes += nb;
        return true;
    }
    bool dev1_copy(const void * src, size_t nb, bool host_src, void *& out, size_t & bytes, bool shared = false) {
        if (shared) return dev1_copy_shared(src, nb, host_src, out, bytes);
        std::vector<uint8_t> stage;
        const void * hsrc = src;
        if (!host_src) {
            stage.resize(nb);
            if (!dev_enter(0) || api.memcpy(stage.data(), src, nb, 1, arenas[0].st) != 0) return false;
            hsrc = stage.data();
        }
        out = dalloc_on(1, nb);
        if (!out || !dev_enter(1)) return false;
        if (api.memcpy(out, hsrc, nb, 0, arenas[1].st) != 0 || api.stream_sync(arenas[1].st) != 0) return false;
        bytes += nb;
        return true;
    }
    // device-1 shadow of the tensor t (one copy per tensor: loop passes share their physical layer's tensors)
    bool dev1_shadow(const ggml_tensor * t, ggml_tensor *& out, std::map<const ggml_tensor *, ggml_tensor *> & memo,
                     size_t & bytes, bool shared) {
        out = nullptr;
        if (!t) return true;
        auto it = memo.find(t);
        if (it != memo.end()) {
            out = it->second;
            return true;
        }
        if (!t->buffer || !t->data) return false;
        void * data = nullptr;
        if (!dev1_copy(t->data, expert_extent(t), ggml_backend_buffer_is_host(t->buffer), data, bytes, shared)) return false;
        auto sh = std::make_unique<ggml_tensor>(*t);
        sh->buffer = nullptr;
        sh->data = data;
        out = sh.get();
        shadows.push_back(std::move(sh));
        memo[t] = out;
        return true;
    }
    // builds wdev1: the layers of the slots device 1 owns, the core loop controllers its visits use, and the head.
    // Device-0 weights must be final (ML8 repack, head quantize) when this runs: it syncs the device-0 stream first.
    bool build_dev1_weights() {
        if (arenas.size() != 2 || api.stream_sync(arenas[0].st) != 0) return false;
        std::map<const ggml_tensor *, ggml_tensor *> memo;
        wdev1 = DevWeights();
        DevWeights & w = wdev1;
        bool ok = true;
        // only unmodified model tensors are shared: engine-owned sources (repacks, head copies) keep their own device-1 copy
        std::set<const ggml_tensor *> model_tensors;
        for (const auto & nt : model->tensors_by_name) model_tensors.insert(nt.second);
        auto sh = [&](const ggml_tensor * t, size_t & cnt) -> ggml_tensor * {
            ggml_tensor * o = nullptr;
            ok = dev1_shadow(t, o, memo, cnt, model_tensors.count(t) > 0) && ok;
            return o;
        };
        w.L.assign((size_t) n_slot, Layer());
        for (int il = 0; il < n_slot; ++il) {
            if (owner_dev[il] != 1) continue;
            const Layer & src = L[il];
            Layer & l = w.L[il];
            l = src;   // per-slot state (kc, vc, conv, lut*, qq) already lives on device 1 (create())
            for (Wt * x : { &l.wq, &l.wk, &l.wv, &l.wo, &l.wqkv_gate, &l.attn_rel, &l.attn_sink_proj,
                            &l.attn_k_conv_proj, &l.attn_v_conv_proj, &l.gate_inp }) {
                x->t = sh(x->t, w.bytes_layers);
            }
            l.attn_rel_bias    = sh(src.attn_rel_bias, w.bytes_layers);
            l.attn_rel_clip    = sh(src.attn_rel_clip, w.bytes_layers);
            l.attn_q_clip      = sh(src.attn_q_clip, w.bytes_layers);
            l.attn_k_conv      = sh(src.attn_k_conv, w.bytes_layers);
            l.attn_v_conv      = sh(src.attn_v_conv, w.bytes_layers);
            l.attn_post_conv   = sh(src.attn_post_conv, w.bytes_layers);
            l.ffn_post_conv    = sh(src.ffn_post_conv, w.bytes_layers);
            l.attn_norm        = sh(src.attn_norm, w.bytes_layers);
            l.attn_q_inp_norm  = sh(src.attn_q_inp_norm, w.bytes_layers);
            l.attn_k_inp_norm  = sh(src.attn_k_inp_norm, w.bytes_layers);
            l.attn_v_inp_norm  = sh(src.attn_v_inp_norm, w.bytes_layers);
            l.attn_res_query   = sh(src.attn_res_query, w.bytes_layers);
            l.ffn_res_query    = sh(src.ffn_res_query, w.bytes_layers);
            l.ffn_norm         = sh(src.ffn_norm, w.bytes_layers);
            l.exp_bias         = sh(src.exp_bias, w.bytes_layers);
            l.gu               = sh(src.gu, w.bytes_layers);
            l.dn               = sh(src.dn, w.bytes_layers);
        }
        // loop controllers of the core layers that device-1 visits run (visit v is core when start <= v < start + passes*len)
        w.loops.assign((size_t) len, loop_layer());
        std::vector<bool> need((size_t) len, true);   // a pass restart on device 1 reads every core controller
        for (int c = 0; c < len; ++c) {
            if (!need[(size_t) c]) continue;
            const loop_layer & lp = loops[(size_t) c];
            loop_layer & d = w.loops[(size_t) c];
            d.msg_query = sh(lp.msg_query, w.bytes_loops);
            for (int j = 0; j < (int) (sizeof(d.ctrl_down) / sizeof(d.ctrl_down[0])); ++j) {
                d.ctrl_down[j]   = sh(lp.ctrl_down[j], w.bytes_loops);
                d.ctrl_gain[j]   = sh(lp.ctrl_gain[j], w.bytes_loops);
                d.ctrl_forget[j] = sh(lp.ctrl_forget[j], w.bytes_loops);
            }
        }
        // head: output_norm and output_res_query (read by the head on the head device), the bf16 LM head only when it is
        // device-resident, and the ML8 head copy (IKF_HEAD_ML8) which the decode / verify head uses
        w.head.output_norm       = sh(model->output_norm, w.bytes_head);
        w.head.output_res_query  = sh(model->output_res_query, w.bytes_head);
        if (!head_host) w.head.output = sh(model->output, w.bytes_head);
        if (!ok) return false;
        if (head_ml8) {
            const int K = (int) model->output->ne[0];
            const size_t hb = (size_t) V * K + (size_t) V * (K / 32) * sizeof(uint16_t);
            if (!dev1_copy(head_ml8, hb, false, w.head.head_ml8, w.bytes_head)) return false;
        }
        return dev_enter(1) && api.stream_sync(arenas[1].st) == 0 && dev_enter(0);
    }
    // IKF_VR_WSATT_ALIAS (default off): ws_att is carved from one arena with the stage temporaries that are dead while the
    // attention kernels run. Liveness in layer() under IKF_VR_PPSHARE (stage rows shared by both halves, no per-half
    // offsets; required): N (projection inputs) and M (raw mixes) are consumed before attention; C, PAIR, GA, GF are
    // controller scratch of the q/k/v controllers, and PAIR / GA / GF are rewritten by the FFN controller after WO;
    // GUP, H, DN (MoE) are first written after the router. Not members: GT (controller scratch, left out of the list),
    // MO / NF / MF (live into the post conv and router), GUP while IKF_SCRATCH_ALIAS bit 0 keeps ATT in it.
    static size_t arena_al(size_t b) { return (b + 255) & ~(size_t) 255; }
    // ws_att bytes the attention kernels need (IKF_VR_WSATT: row slices of full layers; else the chunk rows)
    size_t att_need_bytes() const {
        const int nh = nh_max, hd = hd_max, T = chunk;
        const int nkv = std::max(n_ctx, n_swa + chunk);
        static const bool vr_wsatt = [] { const char * e = std::getenv("IKF_VR_WSATT"); return e && std::atoi(e) != 0; }();
        size_t need = 0;
        if (vr_wsatt) {
            const int R = std::min(T, vr_attrows());
            for (int tt : { 1, 2, 4, 8, 16, 24, IKF_MS_T }) need = std::max(need, api.attn_ws(tt, nh, hd, nkv));
            need = std::max(need, api.attn_ws(R, nh, hd, nkv));
            need = std::max(need, api.attn_ws(T, nh, hd, n_swa + chunk));
        } else {
            for (int tt : { 1, 2, 4, 8, 16, 24, IKF_MS_T, T }) need = std::max(need, api.attn_ws(tt, nh, hd, nkv));
        }
        if (spill_c1 > 0) {   // IKF_KV_SPILL: the split plans (falls back to the plain plan size)
            for (int tt : { 1, 2, 4, 8, 16, 24, IKF_MS_T, T }) {
                need = std::max(need, api.attn_ws_part ? api.attn_ws_part(tt, nh, hd, nkv) : api.attn_ws(tt, nh, hd, nkv));
            }
        }
        return need;
    }
    // byte sizes (256-B aligned) of the arena members for TS stage rows, summed: N, M, C, [PAIR], GA, GF, [GUP], H, DN
    size_t arena_members_bytes(int TS, bool al_att, bool al_pair) const {
        const size_t c = (size_t) ctrl_rows(TS) * D * sizeof(float);
        const size_t kf = (size_t) TS * k_max;
        size_t sum = 3 * arena_al(c);                                                  // N, M, C
        if (!al_pair) sum += arena_al(2 * c);                                          // PAIR (ctrl rows x 2D)
        sum += 2 * arena_al(c);                                                        // GA, GF
        if (!al_att) sum += arena_al(kf * 2 * F_max * sizeof(float));                 // GUP
        sum += arena_al(kf * F_max * sizeof(float));                                   // H
        sum += arena_al(kf * D * sizeof(float));                                       // DN
        return sum;
    }
    // arena bytes for this device (0 = no arena): max(member bytes, ws_att need). Needs ws_att_bytes set.
    size_t wsatt_arena_bytes(int TS, bool al_att, bool al_pair) const {
        static const bool want = [] { const char * e = std::getenv("IKF_VR_WSATT_ALIAS"); return e && std::atoi(e) != 0; }();
        if (!want || !ws_att_bytes) return 0;
        if (!vr_ppshare) {
            LLAMA_LOG_WARN("%s: IKF_VR_WSATT_ALIAS ignored: needs IKF_VR_PPSHARE (per-half stage offsets otherwise)\n", __func__);
            return 0;
        }
        return std::max(arena_members_bytes(TS, al_att, al_pair), ws_att_bytes);
    }
    // device-1 scratch set: the buffers create() allocates on device 0 for the forward pass, with the same sizes
    bool alloc_scratch_on(int dv, Scratch & sc) {
        sc = Scratch();
        const int T = chunk;
        auto fa_on = [&](int64_t n) -> float * {
            sc.bytes += (size_t) n * sizeof(float);
            return (float *) dalloc_on(dv, (size_t) n * sizeof(float));
        };
        auto i32_on = [&](size_t n) -> int32_t * {
            sc.bytes += n * sizeof(int32_t);
            return (int32_t *) dalloc_on(dv, n * sizeof(int32_t));
        };
        auto raw_on = [&](size_t n) -> void * {
            sc.bytes += n;
            return dalloc_on(dv, n);
        };
        const int nh = nh_max, hd = hd_max, kv = nk_max, rk = gate_rank, nexp = n_expert, kk = k_max, F = F_max;
        const int TS = vr_ppshare ? ppshare_rows : T;   // IKF_VR_PPSHARE: rows of the shared stage temporaries
        sc.A = fa_on((int64_t) T * D);
        sc.B = fa_on((int64_t) T * D);
        sc.Y = fa_on((int64_t) T * D);
        sc.PRE = fa_on((int64_t) T * D);
        sc.MSG = fa_on((int64_t) std::max(1, len) * 4 * std::min(T, IKF_MS_T) * D);
        if (T > IKF_MS_T) {
            static const bool vr_msg1 = [] { const char * e = std::getenv("IKF_VR_MSG1"); return !e || std::atoi(e) != 0; }();
            sc.MSG1[0] = fa_on((int64_t) 4 * T * D);
            sc.MSG1[1] = vr_msg1 ? sc.MSG1[0] : fa_on((int64_t) 4 * T * D);
            sc.BANKS = fa_on((int64_t) bank_n * T * D);
            if (vr_msg1 && ikf_mem_log()) {
                LLAMA_LOG_WARN("IKF_MEM IKF_VR_MSG1: device %d one MSG1 buffer, %.1f MiB saved\n", dv,
                               4.0 * T * D * sizeof(float) / (1024.0 * 1024.0));
            }
        }
        // G107 IKF_SCRATCH_ALIAS flags first (see create()): they decide which members exist in the attention arena
        static const int scr_alias1 = [] { const char * e = std::getenv("IKF_SCRATCH_ALIAS"); return e ? std::atoi(e) : 0; }();
        const bool al_att = (scr_alias1 & 1) && (int64_t) 4 * nh * hd <= (int64_t) kk * 2 * F;
        const bool al_pair = (scr_alias1 & 2) && (int64_t) 3 * 2 * D <= (int64_t) kk * D;
        // IKF_VR_WSATT_ALIAS (default off, see create()): ws_att and the dead stage members share one arena on this device
        const size_t arena_sz = wsatt_arena_bytes(TS, al_att, al_pair);
        float * arena = nullptr;
        size_t arena_cur = 0;
        if (arena_sz) {
            arena = (float *) dalloc_on(dv, arena_sz);
            if (!arena) return false;
            sc.bytes += arena_sz;
            sc.ws_att = arena;
        }
        auto dead_on = [&](int64_t n) -> float * {
            if (!arena) return fa_on(n);
            float * p = arena + arena_cur / sizeof(float);
            arena_cur += arena_al((size_t) n * sizeof(float));
            return p;
        };
        float * N3 = dead_on((int64_t) ctrl_rows(TS) * D), * MX = dead_on((int64_t) ctrl_rows(TS) * D);
        sc.N0 = N3;
        sc.N1 = ctrl_serial ? N3 : N3 + (size_t) TS * D; sc.N2 = ctrl_serial ? N3 : N3 + (size_t) 2 * TS * D;
        sc.M0 = MX;
        // IKF_CTRL_SERIAL: M1 / M2 are set per call (enqueue_layers: stride T); no 3-stack exists in this set
        sc.M1 = ctrl_serial ? MX : MX + (size_t) TS * D; sc.M2 = ctrl_serial ? MX : MX + (size_t) 2 * TS * D;
        sc.C = dead_on((int64_t) ctrl_rows(TS) * D);
        // G107 IKF_SCRATCH_ALIAS: attention temporaries inside GUP, pair rows inside DN (see create())
        if (!al_att) {
            sc.Qr = fa_on((int64_t) TS * nh * hd);
            sc.Qo = fa_on((int64_t) TS * nh * hd);
            sc.G = fa_on((int64_t) TS * nh * hd);
            sc.ATT = fa_on((int64_t) TS * nh * hd);
        }
        sc.Kr = fa_on((int64_t) TS * kv);
        sc.Vr = fa_on((int64_t) TS * kv);
        sc.KD = fa_on((int64_t) TS * nconv * nkv_max);
        sc.VD = fa_on((int64_t) TS * nconv * nkv_max);
        sc.Rr = fa_on((int64_t) TS * nrel_max * nh);
        sc.Ro = fa_on((int64_t) TS * nrel_max * nh);
        sc.SK = fa_on((int64_t) TS * nh);
        sc.WO = fa_on((int64_t) TS * D);
        if (!al_pair) sc.PAIR = dead_on((int64_t) ctrl_rows(TS) * 2 * D);
        sc.GT = fa_on((int64_t) ctrl_rows(TS) * rk);
        sc.GA = dead_on((int64_t) ctrl_rows(TS) * D);
        sc.GF = dead_on((int64_t) ctrl_rows(TS) * D);
        sc.RL = fa_on((int64_t) TS * nexp);
        sc.NF = fa_on((int64_t) TS * D);
        sc.MF = fa_on((int64_t) TS * D);
        sc.W = fa_on((int64_t) TS * kk);
        sc.GUP = al_att ? fa_on((int64_t) TS * kk * 2 * F) : dead_on((int64_t) TS * kk * 2 * F);   // ATT lives in GUP under al_att
        sc.H = dead_on((int64_t) TS * kk * F);
        sc.DN = dead_on((int64_t) TS * kk * D);
        if (al_att && sc.GUP) {
            const size_t q = (size_t) TS * nh * hd;
            sc.Qr = sc.GUP; sc.Qo = sc.GUP + q; sc.G = sc.GUP + 2 * q; sc.ATT = sc.GUP + 3 * q;
        }
        if (al_pair && sc.DN) sc.PAIR = sc.DN;
        sc.MO = fa_on((int64_t) TS * D);
        sc.HN = fa_on((int64_t) T * D);
        sc.HX = fa_on((int64_t) IKF_HEAD_GROUP * D);
        sc.LOG = fa_on((int64_t) IKF_HEAD_GROUP * V);
        for (int i = 0; i < bs_n; ++i) sc.BS[i] = fa_on((int64_t) T * D);
        sc.MS = i32_on((size_t) 3 * IKF_MS_T + 2 * IKF_MAX_CHUNK);   // MS | TOK | POS, one upload
        sc.TOK = sc.MS ? sc.MS + 3 * IKF_MS_T : nullptr;
        sc.POS = sc.TOK ? sc.TOK + IKF_MAX_CHUNK : nullptr;
        sc.IDX = i32_on((size_t) T);
        sc.IDX0 = i32_on(1);
        sc.RIDS = i32_on((size_t) TS * kk);
        sc.GUP_PTR = (const uint8_t **) raw_on((size_t) TS * kk * sizeof(void *));
        sc.DNP_PTR = (const uint8_t **) raw_on((size_t) TS * kk * sizeof(void *));
        if (kv_fmt == IKF_KV_ML8_4) sc.kvtmp = fa_on((int64_t) TS * 2 * nk_max);
        if (ws_gemm_bytes) sc.ws_gemm = raw_on(ws_gemm_bytes);
        if (ws_att_bytes && !arena) sc.ws_att = raw_on(ws_att_bytes);   // the arena holds it otherwise (sc.ws_att = arena)
        if (arena && ikf_mem_log()) {
            const double MiB = 1024.0 * 1024.0;
            LLAMA_LOG_WARN("IKF_MEM IKF_VR_WSATT_ALIAS: device %d ws_att %.1f MiB in an arena of %.1f MiB, %.1f MiB saved per device\n",
                           dv, ws_att_bytes / MiB, arena_sz / MiB,
                           ((double) arena_members_bytes(TS, al_att, al_pair) + (double) ws_att_bytes - (double) arena_sz) / MiB);
        }
        // IKF_VR_WSMOE (see create()): the MoE workspace lives in H / GUP of this device, no separate buffer
        static const bool vr_wsmoe = [] { const char * e = std::getenv("IKF_VR_WSMOE"); return e && std::atoi(e) != 0; }();
        const bool wsmoe_alias = vr_wsmoe && ws_moe_bytes && wsmoe_alias_fits(TS, F);
        if (ws_moe_bytes && !wsmoe_alias) sc.ws_moe = raw_on(ws_moe_bytes);
        if (w16_elems) {
            sc.w16 = (uint16_t *) raw_on(w16_elems * sizeof(uint16_t));
            if (!sc.w16) return false;
        }
        if (gpu_argmax) sc.IDS = i32_on(IKF_MAX_CHUNK);
        if (vr_ppshare && ikf_mem_log()) {
            LLAMA_LOG_WARN("IKF_MEM IKF_VR_PPSHARE: device %d stage temporaries %d rows (chunk %d), %.1f MiB saved per device\n",
                           dv, TS, T, ppshare_saved_mib(al_att, al_pair));
        }
        if (ctrl_serial && ikf_mem_log()) {
            const double saved = (3.0 * TS - ctrl_rows(TS)) * (7.0 * D + gate_rank) * sizeof(float) / (1024.0 * 1024.0);
            LLAMA_LOG_WARN("IKF_MEM IKF_CTRL_SERIAL: device %d controller scratch %d rows (3 x %d), %.1f MiB saved per device\n",
                           dv, ctrl_rows(TS), TS, saved);
        }
        return sc.A && sc.B && sc.Y && sc.PRE && sc.MSG && sc.N0 && sc.M0 && sc.C && sc.Qr && sc.Kr && sc.KD && sc.Rr &&
               sc.SK && sc.WO && sc.PAIR && sc.GT && sc.GA && sc.GF && sc.RL && sc.NF && sc.MF && sc.W && sc.GUP && sc.H &&
               sc.DN && sc.MO && sc.HN && sc.HX && sc.LOG && sc.BS[bs_n - 1] && sc.MS && sc.TOK && sc.POS &&
               sc.IDX && sc.IDX0 && sc.RIDS && sc.GUP_PTR && sc.DNP_PTR && (kv_fmt != IKF_KV_ML8_4 || sc.kvtmp) &&
               (!w16_elems || sc.w16) && (!gpu_argmax || sc.IDS) && (T <= IKF_MS_T || (sc.MSG1[0] && sc.BANKS)) &&
               dev_enter(0);
    }
    // P6b-2b memory report (IKF_MEM_LOG): free / total per device and the device bytes of each category. Device-0 weights
    // and scratch are loader and create() allocations (see the IKF_MEM line totals), so only device 1 has them here.
    void log_devices() const {
        for (int d = 0; d < (int) arenas.size(); ++d) {
            size_t fr = 0, dt = 0;
            if (dev_enter(d) && api.mem_info) api.mem_info(&fr, &dt);
            size_t kvb = 0, qqb = 0;
            for (int il = 0; il < n_slot; ++il) {
                if (owner_dev[il] != d) continue;
                const Layer & l = L[il];
                kvb += 2 * (size_t) n_seq * (size_t) l.cap * kv_row_bytes(l);
                if (l.qq) qqb += 3 * (size_t) D * sizeof(float);
            }
            const DevArena & a = arenas[d];
            const size_t convb = (size_t) n_seq * a.conv_seq * sizeof(float) * (1 + sn_tot()) +
                                 (a.steps ? (size_t) n_seq * n_tok * a.conv_seq * sizeof(float) : 0);
            const double MiB = 1024.0 * 1024.0;
            std::string wtxt = "loader", stxt = "create()";
            if (d == 1) {
                wtxt = std::to_string((wdev1.bytes_layers + wdev1.bytes_loops + wdev1.bytes_head) / MiB) + " MiB (layers " +
                       std::to_string(wdev1.bytes_layers / MiB) + ", loops " + std::to_string(wdev1.bytes_loops / MiB) +
                       ", head " + std::to_string(wdev1.bytes_head / MiB) + ")";
                stxt = std::to_string(scr[1].bytes / MiB) + " MiB";
            }
            LLAMA_LOG_WARN("IKF_MEM dev%d (ord %d): free %.1f MiB of %.1f MiB | kv %.1f MiB | conv+snap+steps %.1f MiB | "
                           "qq %.2f MiB | weights %s | scratch %s\n",
                           d, a.ord, fr / MiB, dt / MiB, kvb / MiB, convb / MiB, qqb / MiB, wtxt.c_str(), stxt.c_str());
        }
        dev_enter(0);
    }
    // weights of device d: the loader table on device 0, the device-1 table once built (wdev1)
    const std::vector<Layer> & weights_for_device(int dev) const { return dev == 1 && !wdev1.L.empty() ? wdev1.L : L; }
    const Scratch & scratch_for_device(int dev) const { return scr[dev == 1 ? 1 : 0]; }
    // ---- P6b-3: device views and the cut ----
    // The forward pass reads its buffers, stream and weights through the members. set_view(1) swaps in device 1's set
    // (scratch, stream, layer and loop tables, head copy) and set_view(0) swaps device 0's back. No-op without a split.
    static constexpr int kXdevMax = 16;   // max blocks of one handoff (IKF_XDEV_MAX_BLOCKS in ik-xdev.cu)
    // restores the view's device when the scope ends (per-arena work switches the device)
    struct DevScope {
        const impl * p;
        ~DevScope() { p->dev_enter(p->view); }
    };
    const ggml_tensor * head_out() const { return view == 1 && !head_host ? wdev1.head.output : model->output; }
    void apply_scratch(const Scratch & sc) {
        A = sc.A;
        B = sc.B;
        Y = sc.Y;
        PRE = sc.PRE;
        MSG = sc.MSG;
        MSG1[0] = sc.MSG1[0];
        MSG1[1] = sc.MSG1[1];
        BANKS = sc.BANKS;
        N0 = sc.N0;
        N1 = sc.N1;
        N2 = sc.N2;
        M0 = sc.M0;
        M1 = sc.M1;
        M2 = sc.M2;
        C = sc.C;
        Qr = sc.Qr;
        Qo = sc.Qo;
        G = sc.G;
        ATT = sc.ATT;
        Kr = sc.Kr;
        Vr = sc.Vr;
        KD = sc.KD;
        VD = sc.VD;
        Rr = sc.Rr;
        Ro = sc.Ro;
        SK = sc.SK;
        WO = sc.WO;
        PAIR = sc.PAIR;
        GT = sc.GT;
        GA = sc.GA;
        GF = sc.GF;
        RL = sc.RL;
        NF = sc.NF;
        MF = sc.MF;
        W = sc.W;
        GUP = sc.GUP;
        H = sc.H;
        DN = sc.DN;
        MO = sc.MO;
        HN = sc.HN;
        HX = sc.HX;
        LOG = sc.LOG;
        MS = sc.MS;
        TOK = sc.TOK;
        POS = sc.POS;
        IDX = sc.IDX;
        IDX0 = sc.IDX0;
        RIDS = sc.RIDS;
        IDS = sc.IDS;
        GUP_PTR = sc.GUP_PTR;
        DNP_PTR = sc.DNP_PTR;
        kvtmp = sc.kvtmp;
        w16 = sc.w16;
        ws_gemm = sc.ws_gemm;
        ws_att = sc.ws_att;
        ws_moe = sc.ws_moe;
        for (int i = 0; i < IKF_MAX_STATES; ++i) BS[i] = sc.BS[i];
    }
    // IKF_PIPE_DIFF: FNV-1a checksums of the first device-1 slot's weights and head copies against the device-0 buffers they
    // were copied from (the bytes, not the tensor metadata). Prints every mismatch by name. Runs once, on device 0.
    // IKF_PIPE_DIFF: the loop controllers of every core index (msg_query, ctrl_down / gain / forget for q, k, v), device 0
    // against the device-1 copies, full allocation extent. control_qkv reads the k and v controllers of this table.
    void weight_check_loops() {
        auto hash = [](const std::vector<uint8_t> & v) {
            uint64_t h = 1469598103934665603ull;
            for (uint8_t b : v) {
                h ^= b;
                h *= 1099511628211ull;
            }
            return h;
        };
        auto pair = [&](const char * name, const ggml_tensor * ta, const ggml_tensor * tb) {
            if (!ta || !tb) {
                if (ta != tb) LLAMA_LOG_WARN("IKF_PIPE_DIFF loops %s: missing on one device\n", name);
                return;
            }
            const size_t n = expert_extent(ta);
            std::vector<uint8_t> ha(n), hb(n);
            const bool ok0 = dev_enter(0) && api.memcpy(ha.data(), ta->data, n, 1, arenas[0].st) == 0;
            const bool ok1 = dev_enter(1) && api.memcpy(hb.data(), tb->data, n, 1, arenas[1].st) == 0;
            dev_enter(0);
            if (!ok0 || !ok1) {
                LLAMA_LOG_WARN("IKF_PIPE_DIFF loops %s: copy failed\n", name);
                return;
            }
            const uint64_t fa = hash(ha), fb = hash(hb);
            if (fa != fb) {
                LLAMA_LOG_WARN("IKF_PIPE_DIFF loops %-18s %8zu bytes dev0 %016llx dev1 %016llx MISMATCH\n", name, n,
                               (unsigned long long) fa, (unsigned long long) fb);
            }
        };
        for (int c = 0; c < len && c < (int) wdev1.loops.size() && c < (int) loops.size(); ++c) {
            const impl::loop_layer & a = loops[(size_t) c];
            const impl::loop_layer & b = wdev1.loops[(size_t) c];
            char name[64];
            std::snprintf(name, sizeof(name), "c%d msg_query", c);
            pair(name, a.msg_query, b.msg_query);
            for (int j = 0; j < (int) (sizeof(a.ctrl_down) / sizeof(a.ctrl_down[0])); ++j) {   // q, k, v, ffn
                std::snprintf(name, sizeof(name), "c%d down[%d]", c, j);
                pair(name, a.ctrl_down[j], b.ctrl_down[j]);
                std::snprintf(name, sizeof(name), "c%d gain[%d]", c, j);
                pair(name, a.ctrl_gain[j], b.ctrl_gain[j]);
                std::snprintf(name, sizeof(name), "c%d forget[%d]", c, j);
                pair(name, a.ctrl_forget[j], b.ctrl_forget[j]);
            }
        }
        LLAMA_LOG_WARN("IKF_PIPE_DIFF loops: %d core indices checked\n", len);
    }
    void weight_check() {
        wchk_done = true;
        weight_check_loops();
        for (int i = 0; i < n_slot; ++i) {
            if (owner_dev[i] == 1 && !wdev1.L.empty()) weight_check_slot(i);
        }
    }
    void weight_check_slot(int il) {
        auto fnv = [](const std::vector<uint8_t> & v) {
            uint64_t h = 1469598103934665603ull;
            for (uint8_t b : v) {
                h ^= b;
                h *= 1099511628211ull;
            }
            return h;
        };
        auto bytes = [&](const void * p, size_t n, int dv, std::vector<uint8_t> & out) {
            out.resize(n);
            if (!dev_enter(dv)) return false;
            const bool ok = api.memcpy(out.data(), p, n, 1, arenas[dv].st) == 0;
            dev_enter(0);
            return ok;
        };
        auto cmp = [&](const char * name, const void * a, const void * b, size_t na, size_t nb) {
            if (!a && !b) return;
            if (!a || !b || na != nb) {
                LLAMA_LOG_WARN("IKF_PIPE_DIFF weights %s: missing or size differs (%zu vs %zu)\n", name, na, nb);
                return;
            }
            std::vector<uint8_t> ha, hb;
            if (!bytes(a, na, 0, ha) || !bytes(b, nb, 1, hb)) {
                LLAMA_LOG_WARN("IKF_PIPE_DIFF weights %s: copy failed\n", name);
                return;
            }
            const uint64_t fa = fnv(ha), fb = fnv(hb);
            LLAMA_LOG_WARN("IKF_PIPE_DIFF weights %-16s %8zu bytes dev0 %016llx dev1 %016llx %s\n", name, na,
                           (unsigned long long) fa, (unsigned long long) fb, fa == fb ? "same" : "MISMATCH");
        };
        const Layer & a = L[il];
        const Layer & b = wdev1.L[il];
        auto t = [&](const char * name, const ggml_tensor * ta, const ggml_tensor * tb) {
            cmp(name, ta ? ta->data : nullptr, tb ? tb->data : nullptr, ta ? expert_extent(ta) : 0, tb ? expert_extent(tb) : 0);
        };
        LLAMA_LOG_WARN("IKF_PIPE_DIFF weights: device-1 slot %d\n", il);
        t("wq", a.wq.t, b.wq.t);
        t("wk", a.wk.t, b.wk.t);
        t("wv", a.wv.t, b.wv.t);
        t("wo", a.wo.t, b.wo.t);
        t("wqkv_gate", a.wqkv_gate.t, b.wqkv_gate.t);
        t("attn_rel", a.attn_rel.t, b.attn_rel.t);
        t("attn_sink_proj", a.attn_sink_proj.t, b.attn_sink_proj.t);
        t("attn_k_conv_proj", a.attn_k_conv_proj.t, b.attn_k_conv_proj.t);
        t("attn_v_conv_proj", a.attn_v_conv_proj.t, b.attn_v_conv_proj.t);
        t("gate_inp", a.gate_inp.t, b.gate_inp.t);
        t("gu", a.gu, b.gu);
        t("dn", a.dn, b.dn);
        t("attn_norm", a.attn_norm, b.attn_norm);
        t("ffn_norm", a.ffn_norm, b.ffn_norm);
        t("attn_res_query", a.attn_res_query, b.attn_res_query);
        t("ffn_res_query", a.ffn_res_query, b.ffn_res_query);
        t("exp_bias", a.exp_bias, b.exp_bias);
        t("ffn_post_conv", a.ffn_post_conv, b.ffn_post_conv);
        t("attn_post_conv", a.attn_post_conv, b.attn_post_conv);
        t("attn_k_conv", a.attn_k_conv, b.attn_k_conv);
        t("attn_v_conv", a.attn_v_conv, b.attn_v_conv);
        t("attn_q_clip", a.attn_q_clip, b.attn_q_clip);
        t("attn_rel_clip", a.attn_rel_clip, b.attn_rel_clip);
        t("attn_rel_bias", a.attn_rel_bias, b.attn_rel_bias);
        t("attn_q_inp_norm", a.attn_q_inp_norm, b.attn_q_inp_norm);
        t("attn_k_inp_norm", a.attn_k_inp_norm, b.attn_k_inp_norm);
        t("attn_v_inp_norm", a.attn_v_inp_norm, b.attn_v_inp_norm);
        t("output_norm", model->output_norm, wdev1.head.output_norm);
        t("output_res_query", model->output_res_query, wdev1.head.output_res_query);
        // per-call scratch (written before each read): a mismatch here is expected unless the content is produced first
        if (w16 && scr[1].w16) cmp("w16 (scratch)", w16, scr[1].w16, w16_elems * sizeof(uint16_t), scr[1].w16 ? w16_elems * sizeof(uint16_t) : 0);
        if (ws_moe && scr[1].ws_moe) cmp("ws_moe (scratch)", ws_moe, scr[1].ws_moe, ws_moe_bytes, ws_moe_bytes);
        if (head_ml8 && wdev1.head.head_ml8) {
            const int K = (int) model->output->ne[0];
            const size_t hb = (size_t) V * K + (size_t) V * (K / 32) * sizeof(uint16_t);
            cmp("head_ml8", head_ml8, wdev1.head.head_ml8, hb, hb);
        }
        // KV LUTs of the slot: 16 bytes per table, read on each device (the device owning the slot reads its own table)
        for (int wk = 0; wk < 2; ++wk) {
            uint8_t a16[16] = {}, b16[16] = {};
            dev_enter(0);
            const uint8_t * pa = api.kv_lut(il, wk);
            dev_enter(1);
            const uint8_t * pb = api.kv_lut(il, wk);
            const bool ok = pa && pb && api.memcpy(b16, pb, 16, 1, arenas[1].st) == 0;
            dev_enter(0);
            const bool ok0 = pa && api.memcpy(a16, pa, 16, 1, arenas[0].st) == 0;
            if (!ok || !ok0) {
                LLAMA_LOG_WARN("IKF_PIPE_DIFF kv_lut slot %d %s: missing or copy failed (dev0 %p dev1 %p)\n", il, wk ? "v" : "k",
                               (const void *) pa, (const void *) pb);
                continue;
            }
            const bool same = std::memcmp(a16, b16, 16) == 0;
            LLAMA_LOG_WARN("IKF_PIPE_DIFF kv_lut slot %d %s: %s (dev0 %p dev1 %p)\n", il, wk ? "v" : "k", same ? "same" : "MISMATCH",
                           (const void *) pa, (const void *) pb);
        }
    }
    // IKF_PIPE_DIFF: the handoff blocks on device 1 against the device-0 sources (bitwise, and max_abs)
    void handoff_check(const std::vector<std::vector<float>> & href, const float * const * dst, int n, int T, bool pre) {
        for (int k = 0; k < n; ++k) {
            std::vector<float> hd((size_t) T * D);
            if (api.memcpy(hd.data(), dst[k], hd.size() * sizeof(float), 1, st) != 0) {
                LLAMA_LOG_WARN("IKF_PIPE_DIFF handoff block %d: device-1 copy failed\n", k);
                continue;
            }
            float mx = 0.0f;
            size_t diffs = 0;
            for (size_t i = 0; i < hd.size(); ++i) {
                if (std::memcmp(&hd[i], &href[k][i], sizeof(float)) != 0) ++diffs;
                mx = std::max(mx, std::fabs(hd[i] - href[k][i]));
            }
            const char * label = k == 0 ? "x" : (pre && k == 1) ? "PRE" : "BS";
            LLAMA_LOG_WARN("IKF_PIPE_DIFF handoff %-3s block %d: max_abs %.6g, %zu of %zu values differ bitwise\n", label, k, (double) mx,
                           diffs, hd.size());
        }
    }
    bool set_view(int d) {
        if (arenas.size() < 2) return true;
        if (split_cap != 0 && d == view) return true;   // capturing: the device is already current (no hipSetDevice in a capture)
        if (d != view) {
            scr[view] = dev0_scratch();   // the members of the view being left
            std::swap(L, wdev1.L);
            std::swap(loops, wdev1.loops);
            std::swap(head_ml8, wdev1.head.head_ml8);
            apply_scratch(scr[d]);
            st = arenas[d].st;
            view = d;
            if (tp2) std::fill(owner_dev.begin(), owner_dev.end(), d);   // IKF_TP=2: every slot's conv history is on the view's arena
        }
        return dev_enter(d);
    }
    // dev1 side of one handoff (view 1, stream st): a plain pull ordered after the send by ev_send, or the bounded poll.
    bool xdev_take(float * const * out, int n_blocks, int rows, const void * slot, unsigned seq, unsigned * err) {
        if (xdev_spin || !api.xdev_pull) return api.xdev_recv(out, n_blocks, rows, D, slot, seq, err, st) == 0;
        return api.xdev_pull(out, n_blocks, rows, D, slot, st) == 0;
    }
    // The first visit of device 1 (pipe_S). Device 0 flushes its deferred FFN post conv, then sends x (cur), PRE (pre_send)
    // and BS[0..nb) through the handoff slot. Device 1 receives them into its scratch and becomes the view; cur is rebound.
    // P6b-3 cut: the first visit of device 1 (pipe_S). Device 0 flushes its deferred FFN post conv, then sends x (cur), PRE
    // (pre_send) and BS[0..nb) through the handoff slot. A cut inside a pass also sends the pass's loop messages: MSG (non-jit,
    // computed at the pass start on device 0) or the BANKS copies (jit) with the message sources, and qs is refreshed on device 1.
    // Device 1 receives everything into its scratch and becomes the view; cur is rebound.
    bool cut_to_dev1(float *& cur, int T, const float ** qs, const float ** snap, int nsnap, bool msg_on, bool jit_on) {
        if (!set_view(0) || !flush_pend()) return false;
        if (cur != A && cur != B) return false;
        const Scratch & d1 = scr[1];
        const float * src[kXdevMax];
        float * dst[kXdevMax];
        int n = 0;
        float * const x1 = cur == A ? d1.A : d1.B;
        src[n] = cur;
        dst[n++] = x1;
        if (pre_send) {
            src[n] = PRE;
            dst[n++] = d1.PRE;
        }
        for (int i = 0; i < nb; ++i) {
            src[n] = BS[i];
            dst[n++] = d1.BS[i];
        }
        std::vector<std::vector<float>> href;   // device-0 sources of the main handoff (IKF_PIPE_DIFF)
        if (diff_active) {
            if (!wchk_done) weight_check();
            href.resize((size_t) n);
            for (int k = 0; k < n; ++k) {
                href[k].resize((size_t) T * D);
                if (api.memcpy(href[k].data(), src[k], href[k].size() * sizeof(float), 1, st) != 0) return false;
            }
        }
        const unsigned seq = ++xseq;
        if (api.memset(xerr, 0, 2 * sizeof(unsigned), st) != 0) return false;
        if (api.xdev_send(src, n, T, D, xslot, seq, st) != 0) return false;
        // loop messages: MSG holds len*4 blocks of [T][D] (non-jit, T <= IKF_MS_T); the pass bank is gone by now
        const int rm = len * 4 * T;
        unsigned seq_m = 0, seq_b = 0;
        const float * ms[1] = { MSG };
        float * md[1] = { d1.MSG };
        if (msg_on) {
            seq_m = ++xseq;
            if (api.memset(xerr + 2, 0, 2 * sizeof(unsigned), st) != 0) return false;
            if (api.xdev_send(ms, 1, rm, D, xslot_m, seq_m, st) != 0) return false;
        }
        const int nbk = jit_on ? nsnap : 0;
        if (nbk > bank_n) return false;   // the bank copies of this pass need more slots than allocated
        const float * bsrc[IKF_MAX_STATES];
        float * bdst[IKF_MAX_STATES];
        for (int i = 0; i < nbk; ++i) {
            bsrc[i] = snap[i];
            bdst[i] = d1.BANKS + (size_t) i * chunk * D;
        }
        if (nbk > 0) {
            seq_b = ++xseq;
            if (api.memset(xerr + 4, 0, 2 * sizeof(unsigned), st) != 0) return false;
            if (api.xdev_send(bsrc, nbk, T, D, xslot_b, seq_b, st) != 0) return false;
        }
        // the stride members of the stacked q/k/v buffers depend on this call's T (enqueue_layers sets them); the device-1
        // scratch was built for the chunk size, so they are set again here
        if (split_cap == 0 && !api.ev_record(ev_send, arenas[0].st)) return false;   // the sends are queued: device 1 may pull
        if (split_cap == 0) tok_record(0, arenas[0].st);
        if (split_cap == 1) {   // device 0's segment is queued in full (sends included): end its capture here
            cap_exec0 = api.graph_end(st);
            if (!cap_exec0) return false;
            split_cap = 2;
        }
        if (!set_view(1)) return false;
        if (split_cap == 2 && api.graph_begin(arenas[1].st) != 0) return false;
        if (split_cap == 0 && !api.ev_wait(ev_send, arenas[1].st)) return false;
        if (split_cap == 0) tok_wait(1, arenas[1].st);
        N1 = N0 + (size_t) T * D;
        N2 = N0 + (size_t) 2 * T * D;
        M1 = M0 + (size_t) T * D;
        M2 = M0 + (size_t) 2 * T * D;
        if (!xdev_take(dst, n, T, xslot, seq, xerr)) return false;
        if (diff_active) handoff_check(href, dst, n, T, pre_send);
        if (msg_on && !xdev_take(md, 1, rm, xslot_m, seq_m, xerr + 2)) return false;
        if (nbk > 0) {
            if (!xdev_take(bdst, nbk, T, xslot_b, seq_b, xerr + 4)) return false;
            for (int i = 0; i < nbk; ++i) snap[i] = bdst[i];
        }
        if (msg_on || jit_on) {
            for (int c = 0; c < len; ++c) qs[c] = (const float *) loops[c].msg_query->data;   // device-1 controllers
        }
        cur = x1;
        return true;
    }
    size_t kv_row_bytes(const Layer & l) const {
        return kv_fmt == IKF_KV_ML8_4 ? (size_t) l.n_head_kv * l.hd / 256 * ikf_ml8_blk(kv_sc)
                                      : (size_t) l.n_head_kv * l.hd * sizeof(uint16_t);
    }
    std::vector<uint8_t> host_stage;       // host staging for state I/O

    // ---- layer-input taps (see llama_inkling_taps) ----
    // Device scratch [n_tap_slots][chunk][D] f32, slot j = tap ids[j]. The copies are graph nodes of the captured
    // T=1 graph (fixed pointers); rows are scattered to the caller's buffers after the chunk's stream sync.
    float * tapd = nullptr;
    int n_tap_slots = 0;
    uint64_t tap_key = 0;                  // bitmask of the active tap ids
    const float * tap_key_base = nullptr;  // scratch base the active config was built for
    std::vector<uint32_t> tap_ids;         // active ids, ascending
    std::vector<int> tap_of_visit;         // [n_slot] -> tap slot of visit v, or -1
    int tap_hn = -1;                       // tap slot of id n_slot (final normed hidden), or -1
    std::vector<float> host_tap;           // host staging of one tap slot (host mode scatter)

    float * tap_buf(int j) const { return tapd + ((size_t) j * chunk + (size_t) tap_row0) * D; }
    // tap copy into device-0 tap memory; device 1 pushes it with its own stream (ikf_xdev_copy_peer)
    bool tap_push(float * dst, const float * src, size_t bytes) {
        if (view == 1) return api.xdev_copy_peer && api.xdev_copy_peer(dst, src, bytes, st) == 0;
        return api.memcpy(dst, src, bytes, 2, st) == 0;
    }
    // IKF_PIPE_DIFF: the first 64 rows of the stream after visit v, for the traced chunk (diff_active), copied on the current
    // view's stream (kind 1 syncs it). Runs eagerly: the trace is off while graphs are captured (IKF_PIPE_DIFF forces eager).
    // IKF_PIPE_DIFF diagnostics: one line per decode call (the first 64) and per memory operation (the first 1024 lines)
    int diag_lines = 0, diag_calls = 0;
    void diag_op(const char * what, int a, int b) {
        if (!diff_on || diag_lines >= 1024) return;
        ++diag_lines;
        LLAMA_LOG_WARN("IKF_PIPE_DIFF op %s %d %d\n", what, a, b);
    }
    void diag_chunk_begin(const int32_t * tok, const int32_t * tseq, int Tc, size_t n_out) {
        if (!diff_on || diag_calls >= 64) return;
        const int call = diag_calls++;
        const int p0 = sq[tseq[0]].n_past;
        LLAMA_LOG_WARN("IKF_PIPE_DIFF call %d: Tc %d n_out %zu seq %d..%d tok %d..%d pos %d..%d\n", call, Tc, n_out, tseq[0],
                       tseq[Tc - 1], tok[0], tok[Tc - 1], p0, p0 + Tc - 1);
    }
    // the host's view of this call's outputs: the argmax of the host logits rows, and the ids_ring entries the engine returns
    void diag_chunk_end(const float * logits, int n_out, int64_t n_vocab, int64_t row0, int64_t dec0) {
        if (!diff_on || diag_calls == 0 || diag_calls > 64 || n_out <= 0 || !logits) return;
        const int call = diag_calls - 1;
        for (int r = 0; r < std::min(n_out, 8); ++r) {
            const float * row = logits + (size_t) r * n_vocab;
            int64_t best = 0;
            for (int64_t v = 1; v < n_vocab; ++v) {
                if (row[v] > row[best]) best = v;
            }
            const int64_t off = row0 - dec0 + r;
            const int id_ring = (ids_ok && off >= 0 && off < IKF_MAX_CHUNK) ? ids_ring[off] : -1;
            LLAMA_LOG_WARN("IKF_PIPE_DIFF call %d out %d (row %lld): host logits argmax %lld, ids_ring %d (%s, ids_ok %d)\n", call, r,
                           (long long) (row0 + r), (long long) best, id_ring, two_card ? "split: IDS on dev1" : "single",
                           ids_ok ? 1 : 0);
        }
    }
    // IKF_PIPE_DIFF digests: per visit slot, a 64-bit FNV of the slot's conv state (sequence s), its recorded conv steps
    // (sequence s, all steps) and its last 8 KV rows, read on the device that owns the slot. Logged once per call and
    // around the rewind paths. A drift shows as the first (call, slot, buffer) whose digest differs between the two runs.
    static uint64_t diag_fnv(const std::vector<uint8_t> & v) {
        uint64_t h = 1469598103934665603ull;
        for (uint8_t b : v) {
            h ^= b;
            h *= 1099511628211ull;
        }
        return h;
    }
    bool diag_read(std::vector<uint8_t> & out, const void * p, size_t n, int dv) {
        out.resize(n);
        if (!dev_enter(dv)) return false;
        const bool ok = api.memcpy(out.data(), p, n, 1, arenas[dv].st) == 0;   // kind 1 syncs the stream
        dev_enter(view);
        return ok;
    }
    void diag_digest(int s, const char * tag) {
        if (!diff_on || diag_calls == 0 || diag_calls > 64 || s < 0 || s >= n_seq) return;
        const int call = diag_calls - 1;
        for (int il = 0; il < n_slot; ++il) {
            const int dv = owner_dev[il];
            const impl::Layer & l = L[il];
            std::vector<uint8_t> cv, sv, kv;
            const size_t ce = conv_elems * sizeof(float);
            const bool ok_c = diag_read(cv, conv_slot(s, il), ce, dv);
            uint64_t hs = 0;
            bool ok_s = true;
            if (fast_rw && arenas[dv].steps) {
                for (int j = 0; j < n_tok && ok_s; ++j) {
                    const float * row = arenas[dv].steps + ((size_t) s * n_tok + (size_t) j) * arenas[dv].conv_seq + (size_t) loc[il] * conv_elems;
                    ok_s = diag_read(sv, row, ce, dv);
                    hs ^= diag_fnv(sv) + (uint64_t) j * 0x9E3779B97F4A7C15ull;
                }
            }
            const int n_past = sq[s].n_past;
            const size_t rb = kv_row_bytes(l);
            uint64_t hk = 0;
            bool ok_k = true;
            for (int r = std::max(0, n_past - 8); r < n_past && ok_k; ++r) {
                const int row = l.swa ? r % l.cap : r;
                ok_k = diag_read(kv, (const char *) l.kc + (size_t) s * l.cap * rb + (size_t) row * rb, rb, dv);
                hk ^= diag_fnv(kv) + (uint64_t) r * 0x9E3779B97F4A7C15ull;
            }
            float first = 0.0f;
            if (ok_c && cv.size() >= sizeof(float)) std::memcpy(&first, cv.data(), sizeof(float));
            LLAMA_LOG_WARN("IKF_PIPE_DIFF dig call %d %s seq %d slot %d dev %d conv %016llx steps %016llx kv %016llx first %.9g%s\n",
                           call, tag, s, il, dv, (unsigned long long) (ok_c ? diag_fnv(cv) : 0), (unsigned long long) hs,
                           (unsigned long long) hk, (double) first, (ok_c && ok_s && ok_k) ? "" : " (copy failed)");
        }
    }
    void diff_visit(int v, const float * cur, int T) {
        if (!diff_active || v < 0 || v >= n_slot) return;
        const int rows = std::min(T, 64);
        if (diff_x.size() != (size_t) n_slot) diff_x.assign((size_t) n_slot, std::vector<float>());
        diff_rows = rows;
        diff_x[v].resize((size_t) rows * D);
        api.memcpy(diff_x[v].data(), cur, diff_x[v].size() * sizeof(float), 1, st);
    }
    // IKF_PIPE_DIFF: the trace holds the visit outputs, the logits (8 rows at most) and the drafter taps of the active config
    // (first diff_rows rows each). IKF_PIPE_DIFF_OUT gets the trace; with IKF_PIPE_DIFF_REF the max_abs differences against that
    // file are printed per visit, per tap and for the logits. Visits [0, pipe_S) ran on device 0, [pipe_S, n_slot) on device 1.
    void diff_finish(const float * logits, int n_out, int64_t n_vocab) {
        diff_done = true;
        diff_logits.clear();
        if (logits && n_out > 0) diff_logits.assign(logits, logits + (size_t) std::min(n_out, 8) * n_vocab);
        std::vector<int64_t> tap_list;
        std::vector<std::vector<float>> taps;
        if (diff_rows > 0 && !tap_ids.empty() && set_view(0)) {   // tap buffers are device-0 memory
            for (size_t j = 0; j < tap_ids.size(); ++j) {
                std::vector<float> h((size_t) diff_rows * D);
                if (api.memcpy(h.data(), tap_buf((int) j), h.size() * sizeof(float), 1, st) != 0) {
                    LLAMA_LOG_WARN("IKF_PIPE_DIFF: tap %u copy failed\n", (unsigned) tap_ids[j]);
                }
                tap_list.push_back((int64_t) tap_ids[j]);
                taps.push_back(std::move(h));
            }
        }
        if (!diff_out.empty()) {
            if (FILE * f = std::fopen(diff_out.c_str(), "wb")) {
                const int64_t hdr[8] = { (int64_t) diff_x.size(), (int64_t) diff_rows, (int64_t) D,
                                         (int64_t) diff_logits.size(), (int64_t) tap_list.size(), (int64_t) diff_tc,
                                         (int64_t) diff_nout, (int64_t) diff_hash };
                std::fwrite(hdr, sizeof(hdr), 1, f);
                std::fwrite(tap_list.data(), sizeof(int64_t), tap_list.size(), f);
                for (const auto & v : diff_x) std::fwrite(v.data(), sizeof(float), v.size(), f);
                std::fwrite(diff_logits.data(), sizeof(float), diff_logits.size(), f);
                for (const auto & t : taps) std::fwrite(t.data(), sizeof(float), t.size(), f);
                std::fclose(f);
            }
        }
        stage_write();
        if (diff_ref.empty()) return;
        FILE * f = std::fopen(diff_ref.c_str(), "rb");
        if (!f) {
            LLAMA_LOG_WARN("IKF_PIPE_DIFF: cannot read %s\n", diff_ref.c_str());
            return;
        }
        int64_t hdr[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        if (std::fread(hdr, sizeof(hdr), 1, f) != 1 || hdr[0] != (int64_t) diff_x.size() || hdr[1] != diff_rows || hdr[2] != D) {
            LLAMA_LOG_WARN("IKF_PIPE_DIFF: reference layout differs (visits %lld rows %lld D %lld)\n", (long long) hdr[0],
                           (long long) hdr[1], (long long) hdr[2]);
            std::fclose(f);
            return;
        }
        if (hdr[5] != diff_tc || hdr[6] != diff_nout || (uint64_t) hdr[7] != diff_hash) {
            LLAMA_LOG_ERROR("IKF_PIPE_DIFF: the traced chunks differ (reference Tc %lld n_out %lld hash %llx; here Tc %d n_out %d "
                            "hash %llx): not comparable\n", (long long) hdr[5], (long long) hdr[6], (unsigned long long) hdr[7],
                            diff_tc, diff_nout, (unsigned long long) diff_hash);
            std::fclose(f);
            return;
        }
        std::vector<int64_t> rtap((size_t) hdr[4]);
        if (!rtap.empty() && std::fread(rtap.data(), sizeof(int64_t), rtap.size(), f) != rtap.size()) {
            std::fclose(f);
            return;
        }
        if (rtap != tap_list) {
            LLAMA_LOG_WARN("IKF_PIPE_DIFF: tap lists differ (reference %zu taps, here %zu)\n", rtap.size(), tap_list.size());
        }
        int first = -1;
        std::vector<float> ref((size_t) diff_rows * D);
        for (int v = 0; v < (int) diff_x.size(); ++v) {
            if (std::fread(ref.data(), sizeof(float), ref.size(), f) != ref.size()) break;
            float mx = 0.0f, rmx = 0.0f;
            for (size_t i = 0; i < ref.size(); ++i) {
                mx = std::max(mx, std::fabs(diff_x[v][i] - ref[i]));
                rmx = std::max(rmx, std::fabs(ref[i]));
            }
            if (mx > 0.0f && first < 0) first = v;
            LLAMA_LOG_WARN("IKF_PIPE_DIFF visit %2d (dev%d) max_abs %.6g (ref max_abs %.6g)\n", v, v < pipe_S ? 0 : 1,
                           (double) mx, (double) rmx);
        }
        std::vector<float> rl((size_t) hdr[3]);
        if (!rl.empty() && std::fread(rl.data(), sizeof(float), rl.size(), f) == rl.size() && rl.size() == diff_logits.size()) {
            float mx = 0.0f;
            for (size_t i = 0; i < rl.size(); ++i) mx = std::max(mx, std::fabs(diff_logits[i] - rl[i]));
            LLAMA_LOG_WARN("IKF_PIPE_DIFF logits max_abs %.6g over %zu values\n", (double) mx, rl.size());
        }
        for (size_t t = 0; t < rtap.size(); ++t) {
            if (std::fread(ref.data(), sizeof(float), ref.size(), f) != ref.size()) break;
            if (t >= taps.size()) continue;
            float mx = 0.0f, rmx = 0.0f;
            for (size_t i = 0; i < ref.size(); ++i) {
                mx = std::max(mx, std::fabs(taps[t][i] - ref[i]));
                rmx = std::max(rmx, std::fabs(ref[i]));
            }
            const int64_t id = rtap[t];
            LLAMA_LOG_WARN("IKF_PIPE_DIFF tap %lld (%s) max_abs %.6g (ref max_abs %.6g)\n", (long long) id,
                           id == n_slot ? "HN" : id < pipe_S ? "dev0" : "dev1", (double) mx, (double) rmx);
        }
        std::fclose(f);
        LLAMA_LOG_WARN("IKF_PIPE_DIFF first differing visit: %d\n", first);
        stage_cmp();
    }
    int tap_at(int visit) const { return visit >= 0 && visit < (int) tap_of_visit.size() ? tap_of_visit[visit] : -1; }

    // Sets the active tap configuration. A change of the ids or of the scratch base drops the captured graphs
    // (their copies are baked in). Called once per decode() call before any work.
    bool configure_taps(const llama_inkling_taps * taps) {
        std::vector<uint32_t> ids;
        if (taps) ids = taps->ids;
        uint64_t mask = 0;
        for (uint32_t id : ids) {
            if (id > (uint32_t) n_slot || (mask >> id) & 1u) return false;   // out of range or duplicate
            mask |= (uint64_t) 1 << id;
        }
        std::sort(ids.begin(), ids.end());
        const int nt = (int) ids.size();
        if (nt > n_tap_slots) {
            float * nb = fa((int64_t) nt * chunk * D);
            if (!nb) return false;
            tapd = nb;
            n_tap_slots = nt;
        }
        if (mask != tap_key || tapd != tap_key_base) {
            drop_graphs();   // the tap copies are graph nodes with the old ids and scratch base
            tap_key = mask;
            tap_key_base = tapd;
            tap_ids = ids;
            tap_of_visit.assign(n_slot, -1);
            tap_hn = -1;
            for (int j = 0; j < nt; ++j) {
                if (ids[j] == (uint32_t) n_slot) tap_hn = j; else tap_of_visit[ids[j]] = j;
            }
        }
        return true;
    }

    // Scatter the chunk's tap rows (Tc rows of each slot) to the caller's destinations: host rows at rows[t] of
    // host[j], device rows at rows[t] of dev (row stride ids.size()*D, column block j).
    //
    // Split in two so the caller can queue the copies BEFORE the chunk's single stream sync (IKF_TAP_FUSED_SYNC=1,
    // default): issue_taps() only enqueues async copies on the stream, finish_taps() (after the sync) scatters rows
    // of a staged (non-contiguous) host export. The bytes written are identical to the old per-slot copy+sync path.
    bool issue_taps(const llama_inkling_taps & tp, const int64_t * rows, int Tc, bool & staged) {
        staged = false;
        const int nt = (int) tp.ids.size();
        const size_t rowb = (size_t) D * sizeof(float);
        if (tp.dev) {
            const size_t dst_stride = (size_t) nt * rowb;
            for (int j = 0; j < nt; ++j) {
                for (int t = 0; t < Tc;) {
                    // runs of consecutive destination rows: one strided 2D copy per run (was one copy per row: nt*Tc
                    // tiny D2D copies per chunk); per-row copies if the 2D entry is missing or refuses (runner record)
                    int t1 = t + 1;
                    while (t1 < Tc && rows[t1] == rows[t1 - 1] + 1) ++t1;
                    char * dst = (char *) tp.dev + (size_t) rows[t] * dst_stride + (size_t) j * rowb;
                    const float * src = tap_buf(j) + (size_t) t * D;
                    if (!(t1 - t > 1 && api.memcpy2d && api.memcpy2d(dst, dst_stride, src, rowb, rowb, (size_t) (t1 - t), st) == 0)) {
                        for (int u = t; u < t1; ++u) {
                            char * d1 = (char *) tp.dev + (size_t) rows[u] * dst_stride + (size_t) j * rowb;
                            if (api.memcpy(d1, tap_buf(j) + (size_t) u * D, rowb, 2, st) != 0) return false;
                        }
                    }
                    t = t1;
                }
            }
            return true;
        }
        bool contiguous = true;
        for (int t = 1; t < Tc && contiguous; ++t) contiguous = rows[t] == rows[0] + t;
        if (contiguous) {
            // rows land back to back in the caller's buffer: copy straight into it, no staging, no host scatter
            for (int j = 0; j < nt; ++j) {
                if (api.memcpy(tp.host[j] + (size_t) rows[0] * D, tap_buf(j), (size_t) Tc * rowb, 1, st) != 0) return false;
            }
            return true;
        }
        staged = true;
        host_tap.resize((size_t) nt * Tc * D);
        for (int j = 0; j < nt; ++j) {
            if (api.memcpy(host_tap.data() + (size_t) j * Tc * D, tap_buf(j), (size_t) Tc * rowb, 1, st) != 0) return false;
        }
        return true;
    }

    // after the stream sync: host scatter of a staged export
    bool finish_taps(const llama_inkling_taps & tp, const int64_t * rows, int Tc, bool staged) {
        if (!staged) return true;
        const int nt = (int) tp.ids.size();
        const size_t rowb = (size_t) D * sizeof(float);
        for (int j = 0; j < nt; ++j) {
            for (int t = 0; t < Tc; ++t) {
                std::memcpy(tp.host[j] + (size_t) rows[t] * D, host_tap.data() + ((size_t) j * Tc + t) * D, rowb);
            }
        }
        return true;
    }

    // legacy path (IKF_TAP_FUSED_SYNC=0): copy + sync per slot after the chunk sync
    bool write_taps(const llama_inkling_taps & tp, const int64_t * rows, int Tc) {
        const int nt = (int) tp.ids.size();
        const size_t rowb = (size_t) D * sizeof(float);
        if (tp.dev) {
            bool staged = false;
            if (!issue_taps(tp, rows, Tc, staged)) return false;
        } else {
            host_tap.resize((size_t) Tc * D);
            for (int j = 0; j < nt; ++j) {
                if (api.memcpy(host_tap.data(), tap_buf(j), (size_t) Tc * rowb, 1, st) != 0) return false;
                if (api.stream_sync(st) != 0) return false;
                for (int t = 0; t < Tc; ++t) {
                    std::memcpy(tp.host[j] + (size_t) rows[t] * D, host_tap.data() + (size_t) t * D, rowb);
                }
            }
        }
        return api.stream_sync(st) == 0;
    }

    void drop_graphs() {
        for (auto & g : graphs0) {
            if (g.second) graph_free_(g.second);
        }
        graphs0.clear();
        for (auto & g : graphs1) {
            if (g.second) graph_free_(g.second);
        }
        graphs1.clear();
        for (auto & g : graphs1s) {
            if (g.second) graph_free_(g.second);
        }
        graphs1s.clear();
        for (auto & g : graphs) {
            if (g.second) graph_free_(g.second);
        }
        graphs.clear();
        for (auto & g : progs) {
            if (g.second && api.prog_free) api.prog_free(g.second);
        }
        progs.clear();
        for (auto & g : seggraphs) {
            if (g.second) graph_free_(g.second);
        }
        seggraphs.clear();
        for (auto & g : seglists) {
            if (g.second && api.seg_list_free) api.seg_list_free(g.second);
        }
        seglists.clear();
    }

    impl() {
        std::lock_guard<std::mutex> lock(g_segtok.mu);
        g_segtok.engines++;
    }
    // device-segment token (rfp-moe.cu rfp_tok_*, shared with the DSpark drafter): a segment of device d waits on the last
    // recorded event of d, then records its own. The table's host mutex is taken by each call, so the drafter's enqueue (it
    // holds the mutex across its launches) and the engine's enqueues form one FIFO order per device.
    bool tok_counted = false;   // this impl is counted in the module's token table (rfp_tok_engines)
    bool tok_active() const { return api.tok_wait && api.tok_record; }
    // engine-call scope: holds the process-wide batch lock from the call's start to its end (every return path), so this
    // call's device windows are enqueued as one block. Taken only with two or more engines; single-engine: no-op.
    struct batch_scope {
        impl & s;
        bool held = false;
        explicit batch_scope(impl & q) : s(q) {
            if (!s.tok_active() || !s.api.tok_batch_lock || !s.api.tok_batch_unlock) return;
            bool multi = false;
            {
                std::lock_guard<std::mutex> lock(g_segtok.mu);
                multi = g_segtok.engines >= 2;
            }
            if (multi) { s.api.tok_batch_lock(); held = true; }
        }
        ~batch_scope() { if (held) s.api.tok_batch_unlock(); }
    };
    void tok_wait(int d, void * stream) { if (tok_active()) api.tok_wait(arenas[d].ord, stream); }
    void tok_record(int d, void * stream) { if (tok_active()) api.tok_record(arenas[d].ord, stream); }
    void tok_engine_down() {   // the module's table frees its events with the last counted engine
        {
            std::lock_guard<std::mutex> lock(g_segtok.mu);
            --g_segtok.engines;
        }
        if (tok_counted && api.tok_engines) api.tok_engines(-1);
        tok_counted = false;
    }

    ~impl() {
        chain_teardown();   // an open chain session (no-op otherwise), its events
        tp2_par_stop();
        tok_engine_down();
        drop_graphs();
        if (!dev1_held.empty()) {   // release the shared device-1 copies; the last holder frees one
            if (arenas.size() == 2) {
                dev_enter(1);
                api.stream_sync(arenas[1].st);
            }
            std::lock_guard<std::mutex> lock(g_dev1_mtx);
            for (const auto & key : dev1_held) {
                auto it = g_dev1_cache.find(key);
                if (it == g_dev1_cache.end()) continue;
                if (--it->second.refs == 0) {
                    api.rt_free(it->second.p);
                    g_dev1_cache.erase(it);
                }
            }
            dev1_held.clear();
        }
        for (int d = 0; d < 2; ++d) {   // IKF_W16_HOST: per device (the copy stream and events belong to its context)
            W16HDev & D = w16h[d];
            if (D.state == 1) {
                LLAMA_LOG_WARN("IKF_MEM IKF_W16_HOST dev %d teardown: pinned host %.1f MiB, ring %.1f MiB, device bytes saved %.1f MiB, "
                               "prefetch %zu, sync copies %zu, order deviations %zu\n", d, D.used / 1048576.0, D.ring_bytes / 1048576.0,
                               (D.sum > D.ring_bytes ? D.sum - D.ring_bytes : 0) / 1048576.0, D.pref, D.sync, D.dev);
            }
            if (!D.arena && !D.cst && !D.ev_issue) continue;
            dev_enter(d);
            if (D.cst) api.stream_sync(D.cst);   // queued prefetches read the arena: finish them before it is freed
            if (D.arena && api.rt_host_free) api.rt_host_free(D.arena);
            if (api.ev_free) {
                for (void * e : D.evpool) api.ev_free(e);
                for (const auto & kv : D.live) if (kv.second.ev) api.ev_free(kv.second.ev);
                if (D.ev_issue) api.ev_free(D.ev_issue);
            }
            if (D.cst) api.stream_destroy(D.cst);
        }
        for (auto & a : allocs) {
            if (a.second) {
                api.rt_host_free(a.first);
            } else {
                api.rt_free(a.first);
            }
        }
        if (st) api.stream_destroy(st);
        if (pf_stream) api.stream_destroy(pf_stream);
        if (xs_st1) api.stream_destroy(xs_st1);
        if (tp_st1) api.stream_destroy(tp_st1);
        if (api.ev_free) {
            if (ev_fork) api.ev_free(ev_fork);
            if (ev_join) api.ev_free(ev_join);
            if (ev_send) api.ev_free(ev_send);
            if (xs_ev_r) api.ev_free(xs_ev_r);
            if (xs_ev_p) api.ev_free(xs_ev_p);
            if (tp_ev_s) api.ev_free(tp_ev_s);
            if (tp_ev_p) api.ev_free(tp_ev_p);
            for (int h = 0; h < 2; ++h) {
                if (ev_ids[h]) api.ev_free(ev_ids[h]);
                if (ev_h2d[h]) api.ev_free(ev_h2d[h]);
            }
        }
    }

    void * dalloc(size_t n, int line = __builtin_LINE()) { return dalloc_st(n, st, line, view); }

    void * dalloc_st(size_t n, void * strm, int line, int dv = -1) {
        // G105: device-0 allocations come out of the pooled dead expert tails first (not in allocs: the model buffer owns them)
        if (dv == 0 && !pool0.empty()) {
            if (void * q = pool0_take(n)) {
                api.memset(q, 0, n, strm);
                // IKF_MEM key: line * 16 + device (0, 1, 2 = view-relative / unknown) + 8 if pooled
                if (ikf_mem_log()) { auto & m = mem_by_line[line * 16 + 8]; m.first += n; m.second += 1; }
                return q;
            }
        }
        void * p = api.rt_malloc(n);
        if (p) {
            allocs.push_back({ p, false });
            api.memset(p, 0, n, strm);
            if (ikf_mem_log()) {
                auto & m = mem_by_line[line * 16 + (dv >= 0 && dv <= 1 ? dv : 2)];
                m.first += n;
                m.second += 1;
            }
        }
        return p;
    }

    float * fa(int64_t n, int line = __builtin_LINE()) { return (float *) dalloc((size_t) n * sizeof(float), line); }
    // allocation on device dv (zeroed on that device's stream); the same as dalloc when there is no split
    void * dalloc_on(int dv, size_t n, int line = __builtin_LINE()) {
        if (!dev_enter(dv)) return nullptr;
        void * p = dalloc_st(n, arenas[dv].st, line, dv);
        dev_enter(view);   // back to the view: the default allocation path targets the current view device
        return p;
    }

    ikf_seg seg(const Wt & w, int rows, int K, const float * x, int x_ld, float * y, int y_ld, int acc = 0) const {
        ikf_seg s {};
        s.W = w.t->data; s.wtype = w.wtype; s.rows = rows; s.K = K;
        s.x = x; s.x_ld = x_ld; s.y = y; s.y_ld = y_ld; s.accumulate = acc;
        return s;
    }

    static Wt wt(const ggml_tensor * t) {
        Wt w;
        w.t = t;
        w.wtype = t->type == GGML_TYPE_F32 ? IKF_W_F32 : t->type == GGML_TYPE_ML8_FP8 ? IKF_W_ML8 : IKF_W_BF16;
        return w;
    }

    // Dense projections, any T. T <= 16: one multi-GEMV launch. T > 16: BF16 via the prefill GEMM,
    // F32 via 16-row GEMV chunks (no F32 prefill GEMM yet).
    // IKF_QKV_PREP_CHECK=1 (debug, eager): (1) the default qkv route, its GEMV outputs saved; (2) snapshot of the prep's
    // state (layer conv history, K / V cache, conv steps), the single WMMA launch + ikf_attn_prep, GEMV route diff logged,
    // results saved; (3) the snapshot restored, the folded launch (ikf_qkv_prep), its outputs compared bitwise with (2).
    // The state after the call is the fold's (or (2)'s if the fold is not supported). False: a launch failed.
    bool qkv_check(const ikf_seg * segs, int ns, const ikf_seg * qs, int nq, const int * qb, const int * qr,
                   const ikf_attn_prep_args & pa, const Layer & l, float * lconv, void * lkc, void * lvc, bool swa, int T) {
        (void) lconv;   // the layer's history is interleaved in arenas[0].conv: the whole buffer is snapshot
        static int n_chk = 0;
        const size_t cb = (size_t) n_seq * arenas[0].conv_seq * sizeof(float);
        const size_t kb = (size_t) (swa && cur_stage ? 1 : n_seq) * pa.cap * kv_row_bytes(l);
        const size_t sb = pa.cs ? (size_t) n_seq * n_tok * arenas[0].conv_seq * sizeof(float) : 0;
        const size_t qob = (size_t) T * pa.n_head * pa.hd * sizeof(float), rob = (size_t) T * pa.n_head * pa.n_rel * sizeof(float);
        size_t yb = 0;
        for (int i = 0; i < ns; ++i) yb += (size_t) T * segs[i].y_ld * sizeof(float);
        const size_t need = 2 * (cb + 2 * kb + sb) + qob + rob + yb;
        if (need > qkv_ws_have) {   // per engine (was a process-wide static shared by all engines)
            qkv_ws = (char *) api.rt_malloc(need);
            if (qkv_ws) allocs.push_back({ qkv_ws, false });
            qkv_ws_have = qkv_ws ? need : 0;
        }
        char * buf = qkv_ws;
        if (!buf) { LLAMA_LOG_WARN("IKF_QKV_PREP_CHECK fail point 1\n"); return false; }
        char * p = buf;
        auto take = [&](size_t n) { char * r = p; p += n; return r; };
        char * c0 = take(cb), * k0 = take(kb), * v0 = take(kb), * s0 = take(sb);
        char * c1 = take(cb), * k1 = take(kb), * v1 = take(kb), * s1 = take(sb), * q1 = take(qob), * r1 = take(rob);
        char * yd = take(yb);
        float * cs_base = pa.cs ? arenas[0].steps : nullptr;
        auto cp = [&](void * d, const void * src, size_t n) { return n == 0 || api.memcpy(d, src, n, 2, st) == 0; };
        // (1) default route
        if (!cp(c0, arenas[0].conv, cb) || !cp(k0, lkc, kb) || !cp(v0, lvc, kb) || !cp(s0, cs_base, sb)) { LLAMA_LOG_WARN("IKF_QKV_PREP_CHECK fail point 2\n"); return false; }
        if (!dense(const_cast<ikf_seg *>(segs), ns, T)) { LLAMA_LOG_WARN("IKF_QKV_PREP_CHECK fail point 3\n"); return false; }
        {
            size_t o = 0;
            for (int i = 0; i < ns; ++i) { const size_t n = (size_t) T * segs[i].y_ld * sizeof(float); if (!cp(yd + o, segs[i].y, n)) { LLAMA_LOG_WARN("IKF_QKV_PREP_CHECK fail point 4\n"); return false; } o += n; }
        }
        // (2) single WMMA launch + prep (the reference of the fold)
        if (!api.gemv_wmma(qs, nq, T, st) || !api.attn_prep(&pa, T, st)) { LLAMA_LOG_WARN("IKF_QKV_PREP_CHECK fail point 5\n"); return false; }
        if (!cp(c1, arenas[0].conv, cb) || !cp(k1, lkc, kb) || !cp(v1, lvc, kb) || !cp(s1, cs_base, sb) || !cp(q1, pa.q_out, qob) ||
            !cp(r1, pa.r_out, rob)) { LLAMA_LOG_WARN("IKF_QKV_PREP_CHECK fail point 6\n"); return false; }
        api.stream_sync(st);
        const bool log = n_chk++ < 48;
        auto host = [&](const void * d, size_t n) { std::vector<char> h(n); if (n) api.memcpy(h.data(), d, n, 1, st); return h; };
        if (log) {
            std::string msg;
            size_t o = 0;
            static const char * nm[8] = { "q", "rel", "sink", "gate", "k", "v", "kd", "vd" };
            for (int i = 0; i < ns; ++i) {
                const size_t n = (size_t) T * segs[i].y_ld;
                const std::vector<char> a = host(yd + o, n * 4), b = host(segs[i].y, n * 4);
                o += n * 4;
                float mx = 0.0f, ref = 0.0f;
                for (size_t j = 0; j < n; ++j) {
                    const float x = ((const float *) a.data())[j], y = ((const float *) b.data())[j];
                    mx = std::max(mx, std::fabs(x - y)); ref = std::max(ref, std::fabs(x));
                }
                char t[96];
                snprintf(t, sizeof t, " %s %.2g/%.2g", nm[i], mx, ref);
                msg += t;
            }
            LLAMA_LOG_WARN("IKF_QKV_PREP_CHECK route T %d swa %d (maxdiff/maxabs):%s\n", T, swa ? 1 : 0, msg.c_str());
        }
        // (3) the fold on the restored state
        if (!cp(arenas[0].conv, c0, cb) || !cp(lkc, k0, kb) || !cp(lvc, v0, kb) || !cp(cs_base, s0, sb)) { LLAMA_LOG_WARN("IKF_QKV_PREP_CHECK fail point 7\n"); return false; }
        const int r = api.qkv_prep(qs, nq, qb, qr, T, &pa, st);
        if (r == 0) { LLAMA_LOG_WARN("IKF_QKV_PREP_CHECK fail point 8\n"); return false; }
        if (r < 0) {
            if (log) LLAMA_LOG_WARN("IKF_QKV_PREP_CHECK: fold not supported (T %d swa %d)\n", T, swa ? 1 : 0);
            return cp(arenas[0].conv, c1, cb) && cp(lkc, k1, kb) && cp(lvc, v1, kb) && cp(cs_base, s1, sb) && cp(pa.q_out, q1, qob) &&
                   cp(pa.r_out, r1, rob);
        }
        api.stream_sync(st);
        if (log) {
            auto ndiff = [&](const void * d_ref, const void * d_now, size_t n) {
                const std::vector<char> a = host(d_ref, n), b = host(d_now, n);
                size_t c = 0;
                for (size_t j = 0; j < n; ++j) c += a[j] != b[j];
                return c;
            };
            {
                const size_t n = qob / 4;
                const std::vector<char> a = host(q1, qob), b = host(pa.q_out, qob);
                float mx = 0.0f, rel = 0.0f;
                for (size_t j = 0; j < n; ++j) {
                    const float x = ((const float *) a.data())[j], y = ((const float *) b.data())[j];
                    mx = std::max(mx, std::fabs(x - y));
                    if (x != 0.0f) rel = std::max(rel, std::fabs(x - y) / std::fabs(x));
                }
                LLAMA_LOG_WARN("IKF_QKV_PREP_CHECK qo maxabs %.3g maxrel %.3g\n", mx, rel);
            }
            LLAMA_LOG_WARN("IKF_QKV_PREP_CHECK fold T %d swa %d: differing bytes qo %zu ro %zu conv %zu kc %zu vc %zu cs %zu\n", T,
                           swa ? 1 : 0, ndiff(q1, pa.q_out, qob), ndiff(r1, pa.r_out, rob), ndiff(c1, arenas[0].conv, cb),
                           ndiff(k1, lkc, kb), ndiff(v1, lvc, kb), sb ? ndiff(s1, cs_base, sb) : (size_t) 0);
        }
        return true;
    }

    // IKF_W16_CACHE_MB (default 2048 per device, 0 = off): prefill keeps each ML8 dense weight's bf16 dequant (identical to the
    // per-call ml8_to_bf16 into w16) in a per-device cache filled on first use, so later chunks skip the dequant launch.
    std::map<std::pair<int, const void *>, uint16_t *> w16_cache;
    size_t w16_cache_bytes[2] = {};
    bool w16_cache_full[2] = {};
    // IKF_W16_HOST (default on; =0 device cache): the bf16 copies of the devices in IKF_W16_HOST_DEV (bit 0 = device 0,
    // bit 1 = device 1; default 1) live in a pinned host arena per device (cap IKF_W16_CACHE_MB) and are read through a device ring of that
    // device (IKF_W16_RING_MB per device, default 64). First use: dequantize into the w16 scratch, copy it to the arena
    // (async, kind 3), read the ring copy. The request order is recorded over one full prefill chunk (from the first to the
    // second w16_host_chunk_begin); later the next IKF_W16_AHEAD requests (default 6, at most half the ring) are copied on the
    // device's copy stream, one event per region, which the compute stream waits on before the GEMM. The cursor restarts at
    // each chunk. A request that is not resident is copied on the compute stream (in order). A ring region is overwritten only
    // after the compute work queued before the copy is issued and its pending copy. Same bytes as the device cache.
    static int w16h_mask() {
        static const int m = [] {
            const char * e = std::getenv("IKF_W16_HOST_DEV");
            if (e) return std::atoi(e) & 3;
            const char * h = std::getenv("IKF_W16_HOST");
            return h && std::atoi(h) == 0 ? 0 : 1;   // default on, device 0 only; IKF_W16_HOST=0: device cache
        }();
        return m;
    }
    struct W16Host { size_t off, nb; };
    struct W16Ring { size_t off, res; const void * W; void * ev; bool waited; };
    struct W16HDev {
        int state = 0;                        // 0 untried, 1 on, -1 off (setup or an API call failed: device cache path)
        uint8_t * arena = nullptr;
        size_t cap = 0, used = 0, sum = 0;
        bool full_logged = false;
        std::map<const void *, W16Host> map;
        uint8_t * ring = nullptr;
        size_t ring_bytes = 0, head = 0, next = 1;
        std::map<size_t, W16Ring> live;      // ring id -> live region
        std::map<const void *, size_t> id;   // weight -> ring id (live regions only)
        std::deque<size_t> recent;           // ids of the last 8 regions handed out: their GEMMs may still be queued
        std::vector<void *> evpool;
        std::vector<const void *> order;     // recorded request order of one prefill chunk
        bool fixed = false;
        size_t cur = 0, ahead = 6, pass = 0;
        size_t pref = 0, sync = 0, dev = 0;
        void * cst = nullptr, * ev_issue = nullptr;
    };
    W16HDev w16h[2];
    size_t w16h_chunks = 0;                  // prefill chunks begun (w16_host_chunk_begin)
    static size_t al256(size_t n) { return (n + 255) & ~(size_t) 255; }

    // run_chunk hook: a prefill chunk (T > 16, as dense()) starts. Each device's cursor restarts; the order is fixed at the
    // start of the second chunk (the first chunk's requests are the order).
    void w16_host_chunk_begin(int Tc) {
        if (Tc <= 16 || !w16h_mask()) return;
        ++w16h_chunks;
        for (int d = 0; d < 2; ++d) {
            W16HDev & D = w16h[d];
            D.cur = 0;
            if (!D.fixed && w16h_chunks == 2 && !D.order.empty()) {
                D.fixed = true;
                LLAMA_LOG_WARN("IKF_MEM IKF_W16_HOST dev %d: request order fixed over one prefill chunk (%zu requests)\n", d,
                               D.order.size());
            }
        }
    }
    uint16_t * w16h_fail(int dv) {
        LLAMA_LOG_ERROR("%s: IKF_W16_HOST dev %d: a copy or event call failed, the device falls back to the device cache\n",
                        __func__, dv);
        w16h[dv].state = -1;
        return nullptr;
    }
    bool w16h_setup(int dv) {
        W16HDev & D = w16h[dv];
        if (D.state != 0) return D.state > 0;
        D.state = -1;
        static const size_t cap = [] { const char * e = std::getenv("IKF_W16_CACHE_MB"); return (size_t) (e ? std::atoi(e) : 2048) << 20; }();
        static const size_t ring = [] { const char * e = std::getenv("IKF_W16_RING_MB"); return (size_t) (e ? std::atoi(e) : 64) << 20; }();
        static const size_t ahead = [] { const char * e = std::getenv("IKF_W16_AHEAD"); return (size_t) (e ? std::max(0, std::atoi(e)) : 6); }();
        if (!cap || !ring || (dv > 0 && arenas.size() < 2) || !api.rt_host_malloc || !api.rt_host_free || !api.stream_create ||
            !api.ev_new || !api.ev_free || !api.ev_record || !api.ev_wait || !api.memcpy || !dev_enter(dv)) {
            return false;
        }
        D.arena = (uint8_t *) api.rt_host_malloc(cap);
        D.ring = (uint8_t *) dalloc_on(dv, ring);   // device dv (restores the view)
        D.cst = api.stream_create();                 // current device dv: non-blocking copy stream
        D.ev_issue = api.ev_new();
        dev_enter(view);
        if (!D.arena || !D.ring || !D.cst || !D.ev_issue) {
            LLAMA_LOG_WARN("%s: IKF_W16_HOST dev %d: arena / ring / copy stream / event allocation failed\n", __func__, dv);
            return false;
        }
        D.cap = cap;
        D.ring_bytes = ring;
        D.ahead = ahead;
        D.state = 1;
        LLAMA_LOG_WARN("IKF_MEM IKF_W16_HOST dev %d: pinned host arena %.1f MiB, device ring %.1f MiB, ahead %zu\n", dv,
                       cap / 1048576.0, ring / 1048576.0, ahead);
        return true;
    }
    // Ring region of res bytes (circular from the head, wraps to 0). The live regions it overlaps are evicted; false (nothing
    // changed) when one of them is among the recent ones. wait_st (sync copies): the writer waits for the evicted regions'
    // pending copies; null (prefetch on the copy stream): stream order does it.
    bool w16r_alloc(W16HDev & D, size_t res, void * wait_st, size_t & off) {
        if (res > D.ring_bytes) return false;
        size_t cand = D.head;
        if (cand + res > D.ring_bytes) cand = 0;
        std::vector<size_t> victims;
        for (const auto & kv : D.live) {
            const W16Ring & r = kv.second;
            if (r.off < cand + res && cand < r.off + r.res) {
                if (std::find(D.recent.begin(), D.recent.end(), kv.first) != D.recent.end()) return false;
                victims.push_back(kv.first);
            }
        }
        for (size_t v : victims) {
            const W16Ring r = D.live[v];
            if (wait_st && r.ev) api.ev_wait(r.ev, wait_st);
            auto wi = D.id.find(r.W);
            if (wi != D.id.end() && wi->second == v) D.id.erase(wi);
            if (r.ev) D.evpool.push_back(r.ev);
            D.live.erase(v);
        }
        off = cand;
        D.head = cand + res;
        return true;
    }
    void w16r_insert(W16HDev & D, size_t id, size_t off, size_t res, const void * W, void * ev, bool waited) {
        D.live[id] = W16Ring { off, res, W, ev, waited };
        D.id[W] = id;
    }
    // copy on the device's copy stream: 1 issued, 0 no region, -1 failed
    int w16r_prefetch(W16HDev & D, const void * W, const W16Host & h, size_t res) {
        size_t off = 0;
        if (!w16r_alloc(D, res, nullptr, off)) return 0;
        void * ev = nullptr;
        if (!D.evpool.empty()) { ev = D.evpool.back(); D.evpool.pop_back(); } else { ev = api.ev_new(); }
        if (!ev || api.memcpy(D.ring + off, D.arena + h.off, h.nb, 0, D.cst) != 0 || !api.ev_record(ev, D.cst)) {
            return -1;
        }
        w16r_insert(D, D.next++, off, res, W, ev, false);
        D.pref++;
        return 1;
    }
    // copy on the compute stream (ordered after the work queued before it): 1 done, 0 no region, -1 failed
    int w16r_sync(W16HDev & D, const void * W, const W16Host & h, size_t res, size_t & id) {
        size_t off = 0;
        if (!w16r_alloc(D, res, st, off)) return 0;
        if (api.memcpy(D.ring + off, D.arena + h.off, h.nb, 0, st) != 0) return -1;
        id = D.next++;
        w16r_insert(D, id, off, res, W, nullptr, true);
        D.sync++;
        return 1;
    }
    // device dv's w16 copy of W (rows x K), nullptr: dequantize per call. Same bytes as the device cache path.
    uint16_t * w16_host_get(int dv, const void * W, int rows, int K) {
        W16HDev & D = w16h[dv];
        const size_t nb = (size_t) rows * K * sizeof(uint16_t);
        const size_t res = al256(nb);
        // request order: recorded during the first prefill chunk (see w16_host_chunk_begin)
        size_t j = (size_t) -1;
        if (!D.fixed) {
            D.order.push_back(W);
        }
        const size_t N = D.order.size();
        if (D.fixed && N) {
            if (D.order[D.cur] == W) {
                j = D.cur;
            } else {
                for (size_t k = 0; k < N && j == (size_t) -1; ++k) {
                    if (D.order[(D.cur + k) % N] == W) j = (D.cur + k) % N;
                }
                D.dev++;   // off the recorded order: resyncs the cursor (or not in the order at all)
            }
        }
        // first use: dequantize into the device scratch, copy to the pinned arena (stream order: before any later read)
        auto it = D.map.find(W);
        if (it == D.map.end()) {
            if (!w16 || (size_t) rows * K > w16_elems || res > D.ring_bytes) return nullptr;
            if (D.used + res > D.cap) {
                if (!D.full_logged) {
                    D.full_logged = true;
                    LLAMA_LOG_WARN("IKF_MEM IKF_W16_HOST dev %d: pinned arena full at %.0f MiB (further weights dequantized per call)\n",
                                   dv, D.used / 1048576.0);
                }
                return nullptr;
            }
            if (!api.ml8_to_bf16(W, rows, K, w16, st)) return w16h_fail(dv);
            if (api.memcpy(D.arena + D.used, w16, nb, 3, st) != 0) return w16h_fail(dv);
            it = D.map.emplace(W, W16Host { D.used, nb }).first;
            D.used += res;
            D.sum += nb;
        }
        const W16Host h = it->second;
        // ring residency: a prefetched copy waits for its event on the compute stream once; otherwise copy now
        size_t id = 0;
        auto rit = D.id.find(W);
        if (rit != D.id.end()) {
            id = rit->second;
            W16Ring & r = D.live[id];
            if (r.ev && !r.waited) {
                if (!api.ev_wait(r.ev, st)) return w16h_fail(dv);
                r.waited = true;
            }
        } else {
            const int r = w16r_sync(D, W, h, res, id);
            if (r == 0) return nullptr;
            if (r < 0) return w16h_fail(dv);
        }
        const size_t off = D.live[id].off;
        D.recent.push_back(id);
        if (D.recent.size() > 8) D.recent.pop_front();
        // cursor: this request is index j of the recorded order
        if (D.fixed && N && j != (size_t) -1) {
            D.cur = (j + 1) % N;
            if (D.cur == 0 && ++D.pass % 8 == 0) {
                LLAMA_LOG_WARN("IKF_MEM IKF_W16_HOST dev %d: pass %zu: prefetch %zu, sync copies %zu, order deviations %zu, "
                               "pinned %.1f MiB, ring %.1f MiB\n", dv, D.pass, D.pref, D.sync, D.dev, D.used / 1048576.0,
                               D.ring_bytes / 1048576.0);
            }
        }
        if (D.fixed && N) {
            size_t ahead_bytes = 0;
            bool issued = false;
            for (size_t k = 0; k < D.ahead && k < N; ++k) {
                const void * W2 = D.order[(D.cur + k) % N];
                if (W2 == W) continue;
                auto hit = D.map.find(W2);
                if (hit == D.map.end()) continue;
                const size_t r2 = al256(hit->second.nb);
                if (D.id.count(W2)) { ahead_bytes += r2; continue; }
                if (ahead_bytes && ahead_bytes + r2 > D.ring_bytes / 2) break;
                if (!issued) {
                    // the copy stream waits for the compute work queued so far (previous readers of any region it overwrites)
                    if (!api.ev_record(D.ev_issue, st) || !api.ev_wait(D.ev_issue, D.cst)) return w16h_fail(dv);
                    issued = true;
                }
                const int pr = w16r_prefetch(D, W2, hit->second, r2);
                if (pr < 0) return w16h_fail(dv);
                if (pr == 0) break;
                ahead_bytes += r2;
            }
        }
        return reinterpret_cast<uint16_t *>(D.ring + off);
    }

    // IKF_W16_CACHE_MB (default 2048 per device, 0 = off): prefill keeps each ML8 dense weight's bf16 dequant (identical to the
    // per-call ml8_to_bf16 into w16) in a per-device cache filled on first use, so later chunks skip the dequant launch.
    uint16_t * w16_cached(const void * W, int rows, int K) {
        const int dv = view == 1 ? 1 : 0;
        // IKF_W16_DEV1_OFF=1: device 1 keeps no bf16 copy (neither host arena nor device cache); nullptr makes the callers
        // dequantize per call into the w16 scratch (seg_w16), the same bf16 values. Device 0 is unchanged.
        static const bool dev1_off = [] { const char * e = std::getenv("IKF_W16_DEV1_OFF"); return e && std::atoi(e) == 1; }();
        if (dev1_off && dv == 1) return nullptr;
        if (((w16h_mask() >> dv) & 1) && w16h_setup(dv)) return w16_host_get(dv, W, rows, K);
        static const size_t cap = [] { const char * e = std::getenv("IKF_W16_CACHE_MB"); return (size_t) (e ? std::atoi(e) : 2048) << 20; }();
        auto it = w16_cache.find({ dv, W });
        if (it != w16_cache.end()) return it->second;
        const size_t nb = (size_t) rows * (size_t) K * sizeof(uint16_t);
        if (cap == 0 || w16_cache_full[dv] || w16_cache_bytes[dv] + nb > cap) {
            if (cap && !w16_cache_full[dv]) {
                w16_cache_full[dv] = true;
                LLAMA_LOG_WARN("%s: IKF_W16_CACHE device %d full at %.0f MiB (further weights dequantized per call)\n", __func__, dv,
                               w16_cache_bytes[dv] / 1048576.0);
            }
            return nullptr;
        }
        uint16_t * p = (uint16_t *) dalloc_on(view, nb);
        if (!p) { w16_cache_full[dv] = true; return nullptr; }
        if (!api.ml8_to_bf16(W, rows, K, p, st)) return nullptr;
        w16_cache[{ dv, W }] = p;
        w16_cache_bytes[dv] += nb;
        static int said[2] = {};
        if (w16_cache_bytes[dv] >= ((size_t) said[dv] + 1) * (256u << 20)) {
            said[dv] = (int) (w16_cache_bytes[dv] >> 28);
            LLAMA_LOG_WARN("%s: IKF_W16_CACHE device %d: %.0f MiB (%zu weights)\n", __func__, dv, w16_cache_bytes[dv] / 1048576.0,
                           w16_cache.size());
        }
        return p;
    }

    // Controller chain (prefill, T > 16): s1 (down) feeds s2 (gain/forget) only. With IKF_CTRL_O16 (default on) each s1
    // GEMM writes its output in bf16 (RNE, the ikf_cvt_bf16 rounding) into the first half of its own y rows, and the s2
    // GEMMs read it directly: no conversion launch between them. Any other case: dense(s1) then dense(s2).
    const uint16_t * seg_w16(const ikf_seg & s) {
        if (s.wtype == IKF_W_BF16) return (const uint16_t *) s.W;
        if (s.wtype == IKF_W_ML8 && w16 && (size_t) s.rows * s.K <= w16_elems) {
            const uint16_t * wb = w16_cached(s.W, s.rows, s.K);
            if (wb) return wb;
            if (!api.ml8_to_bf16(s.W, s.rows, s.K, w16, st)) {
                LLAMA_LOG_ERROR("%s: ml8_to_bf16 failed: view %d W %p rows %d K %d w16 %p w16_elems %zu\n", __func__, view, s.W,
                                s.rows, s.K, (void *) w16, w16_elems);
                return nullptr;
            }
            return w16;
        }
        LLAMA_LOG_ERROR("%s: no bf16 weight: view %d wtype %d rows %d K %d w16 %p w16_elems %zu\n", __func__, view, s.wtype, s.rows,
                        s.K, (void *) w16, w16_elems);
        return nullptr;
    }
    // Optional fused tail (IKF_CTRL_GFO, default on): s2 = gain/forget pairs of s1 = down (s2[2j], s2[2j+1] read s1[j].y,
    // the s1 outputs contiguous [n1 * T][gate_rank]); instead of the s2 GEMMs + blend, ikf_ctrl_gfo blends into o (= the
    // gain output buffer) and norms into normed. gfo_cur / gfo_msg: rows [n1 * T][D]; nw*/rows_per_j as ctrl_blend*.
    // G97 pair16 (IKF_PAIR16, default on): prefill chunks (T > IKF_MS_T) have the pair producers (ikf_mix_pair, ikf_ctrl_pair)
    // write the controller pair rows as bf16 (bit 0 of the pointer = tag, ik-small-body.cuh ikf_pair_st), read directly by
    // dense_chain's down GEMM: no ikf_cvt_bf16 of the [3T][2D] pair rows. Same RNE rounding as the conversion.
    bool pair16_on(int T) const {
        static const bool on = [] { const char * e = std::getenv("IKF_PAIR16"); return !e || std::atoi(e) != 0; }();
        static const bool o16 = [] { const char * e = std::getenv("IKF_CTRL_O16"); return !e || std::atoi(e) != 0; }();
        static const bool x16 = [] { const char * e = std::getenv("IKF_GEMM_X16"); return !e || std::atoi(e) != 0; }();
        return on && o16 && x16 && T > IKF_MS_T && !dchunk && api.gemm_bf16_x16 && api.gemm_bf16_x16_o16;
    }
    float * pair_out(int T) const { return pair16_on(T) ? (float *) ((uintptr_t) PAIR | 1u) : PAIR; }
    static bool tagged(const void * p) { return ((uintptr_t) p & 1u) != 0; }
    // G99 norm16: the caller asks control_qkv for bf16 normed rows (want_n16, IKF_NORM16 default on); got_n16 = the fused
    // controller tail wrote them (the q/k/v projection inputs are then tagged, read by dense() without a conversion)
    bool want_n16 = false, got_n16 = false;
    struct gfo_tail { const float * cur; const float * msg; float * o; const float * nw[3]; float * normed; int rows_per_j; };
    bool dense_chain(ikf_seg * s1, int n1, ikf_seg * s2, int n2, int T, const gfo_tail * tail = nullptr, bool * tail_done = nullptr) {
        if (tail_done) *tail_done = false;
        static const bool on = [] { const char * e = std::getenv("IKF_CTRL_O16"); return !e || std::atoi(e) != 0; }();
        static const bool x16_on = [] { const char * e = std::getenv("IKF_GEMM_X16"); return !e || std::atoi(e) != 0; }();
        bool ok = on && x16_on && T > 16 && !dchunk && api.cvt_bf16 && api.gemm_bf16_x16 && api.gemm_bf16_x16_o16;
        for (int i = 0; ok && i < n1; ++i) {
            const ikf_seg & s = s1[i];
            ok = (s.wtype == IKF_W_BF16 || (s.wtype == IKF_W_ML8 && w16 && (size_t) s.rows * s.K <= w16_elems)) &&
                 !s.accumulate && (size_t) T * s.K * sizeof(uint16_t) <= ws_gemm_bytes;
        }
        for (int i = 0; ok && i < n2; ++i) {
            const ikf_seg & s = s2[i];
            bool fed = false;
            for (int j = 0; j < n1; ++j) fed = fed || (s.x == s1[j].y && s.K == s1[j].rows && s.x_ld == s1[j].y_ld);
            ok = fed && (s.wtype == IKF_W_BF16 || (s.wtype == IKF_W_ML8 && w16 && (size_t) s.rows * s.K <= w16_elems));
        }
        if (!ok) {
            for (int i = 0; i < n1; ++i) {
                if (tagged(s1[i].x)) {
                    LLAMA_LOG_ERROR("%s: bf16 pair rows (IKF_PAIR16) but the bf16 chain declined (set IKF_PAIR16=0)\n", __func__);
                    { IKF_FALSE_AT(); return false; }
                }
            }
            return dense(s1, n1, T) && dense(s2, n2, T);
        }
        uint16_t * x16 = (uint16_t *) ws_gemm;
        const float * x16_src = nullptr; int x16_K = 0;
        for (int i = 0; i < n1; ++i) {
            const ikf_seg & s = s1[i];
            const uint16_t * xin = x16;
            int xld = s.K;
            if (tagged(s.x)) {
                // pair16: the producer wrote bf16 rows in the first half of each f32 row
                xin = (const uint16_t *) ((uintptr_t) s.x & ~(uintptr_t) 1);
                xld = 2 * s.x_ld;
            } else if (s.x != x16_src || s.K != x16_K) {
                if (!api.cvt_bf16(s.x, s.x_ld, T, s.K, x16, st)) { IKF_FALSE_AT(); return false; }
                x16_src = s.x; x16_K = s.K;
            }
            const uint16_t * wb = seg_w16(s);
            if (!wb) { IKF_FALSE_AT(); return false; }
            // bf16 rows at the f32 row stride (y_ld): row t starts at the f32 row's first byte, no overlap between rows
            if (!api.gemm_bf16_x16_o16(wb, s.rows, s.K, xin, xld, (uint16_t *) s.y, 2 * s.y_ld, T, st)) { IKF_FALSE_AT(); return false; }
        }
        static const bool gfo_on = [] { const char * e = std::getenv("IKF_CTRL_GFO"); return !e || std::atoi(e) != 0; }();
        if (tail && gfo_on && api.ctrl_gfo && n2 == 2 * n1 && n1 <= 3 && s1[0].rows == 64) {
            const uint16_t * wg[3] = {}, * wf[3] = {};
            bool wok = true;
            for (int j = 0; j < n1 && wok; ++j) {
                const ikf_seg & g = s2[2 * j], & f = s2[2 * j + 1];
                wok = g.x == s1[j].y && f.x == s1[j].y && s1[j].y == s1[0].y + (size_t) j * T * s1[0].y_ld &&
                      g.rows == f.rows && g.K == 64 && f.K == 64 && !g.accumulate && !f.accumulate;
                auto w16of = [&](const ikf_seg & q) -> const uint16_t * {
                    if (q.wtype == IKF_W_BF16) return (const uint16_t *) q.W;
                    if (q.wtype == IKF_W_ML8) return w16_cached(q.W, q.rows, q.K);
                    return nullptr;
                };
                if (wok) { wg[j] = w16of(g); wf[j] = w16of(f); wok = wg[j] && wf[j]; }
            }
            if (wok) {
                // declined (shape): the s2 GEMMs below read the same bf16 GT
                if (api.ctrl_gfo((const uint16_t *) s1[0].y, 2 * s1[0].y_ld, wg, wf, n1, tail->cur, tail->msg, tail->o,
                                 tail->nw[0], tail->nw[1], tail->nw[2], tail->normed, eps, n1 * T, n1 > 1 ? T : 0,
                                 tail->rows_per_j, s2[0].rows, st)) {
                    if (tail_done) *tail_done = true;
                    return true;
                }
            }
        }
        for (int i = 0; i < n2; ++i) {
            const ikf_seg & s = s2[i];
            const uint16_t * wb = seg_w16(s);
            if (!wb) { IKF_FALSE_AT(); return false; }
            if (!api.gemm_bf16_x16(wb, s.rows, s.K, (const uint16_t *) s.x, 2 * s.x_ld, s.y, s.y_ld, T, s.accumulate, st)) {
                { IKF_FALSE_AT(); return false; }
            }
        }
        return true;
    }

    bool dense(ikf_seg * segs, int n, int T) {
        for (int i = 0; i < n; ++i) {   // bf16-tagged inputs (G99 norm16) only on the bf16 GEMM branches below
            if (tagged(segs[i].x) && (T <= 16 || dchunk)) { LLAMA_LOG_ERROR("%s: bf16-tagged input on the GEMV path\n", __func__); return false; }
        }
        if (T <= 16) {
            return api.gemv_multi(segs, n, T, st);
        }
        if (dchunk) {
            // IKF_VERIFY_ROUTE_OLD=1: 16-token chunks as before (A/B). Default: one multi-GEMV launch over all T
            // (16 < T <= 32): the WMMA segments read each weight once, ikf_gemv_multi chunks the rest itself.
            static const bool route_old = [] { const char * e = std::getenv("IKF_VERIFY_ROUTE_OLD"); return e && std::atoi(e) == 1; }();
            if (!route_old) return api.gemv_multi(segs, n, T, st);
            // decode path (16 < T <= cap): the same fp32-activation GEMV launches as T <= 16, 16 tokens at a time. Each chunk
            // reads rows [t0, t0+tc) of every x and writes the same rows of every y (disjoint output row ranges).
            ikf_seg cs[8];
            if (n > 8) return false;
            for (int t0 = 0; t0 < T; t0 += 16) {
                const int tc = std::min(16, T - t0);
                for (int i = 0; i < n; ++i) {
                    cs[i] = segs[i];
                    cs[i].x = segs[i].x + (size_t) t0 * segs[i].x_ld;
                    cs[i].y = segs[i].y + (size_t) t0 * segs[i].y_ld;
                }
                if (!api.gemv_multi(cs, n, tc, st)) return false;
            }
            return true;
        }
        // W14: convert each distinct input to bf16 once (segments sharing x reuse it), then one GEMM per weight
        static const bool x16_on = [] { const char * e = std::getenv("IKF_GEMM_X16"); return !e || std::atoi(e) != 0; }();
        const float * x16_src = nullptr; int x16_K = 0;
        for (int i = 0; i < n; ++i) {
            const ikf_seg & s = segs[i];
            if (tagged(s.x) && (s.wtype == IKF_W_BF16 || (s.wtype == IKF_W_ML8 && w16 && (size_t) s.rows * s.K <= w16_elems)) &&
                    api.gemm_bf16_x16) {
                // G99: bf16 rows in the first half of each f32 row (ld = 2 x f32 stride), no conversion
                const uint16_t * xin = (const uint16_t *) ((uintptr_t) s.x & ~(uintptr_t) 1);
                const uint16_t * wb = seg_w16(s);
                if (!wb) return false;
                if (!api.gemm_bf16_x16(wb, s.rows, s.K, xin, 2 * s.x_ld, s.y, s.y_ld, T, s.accumulate, st)) return false;
                continue;
            }
            if (tagged(s.x)) { LLAMA_LOG_ERROR("%s: bf16-tagged input, weight type %d has no bf16 GEMM\n", __func__, s.wtype); return false; }
            if (s.wtype == IKF_W_BF16 && x16_on && api.cvt_bf16 && api.gemm_bf16_x16 &&
                    (size_t) T * s.K * sizeof(uint16_t) <= ws_gemm_bytes) {
                uint16_t * x16 = (uint16_t *) ws_gemm;
                if (s.x != x16_src || s.K != x16_K) {
                    if (!api.cvt_bf16(s.x, s.x_ld, T, s.K, x16, st)) return false;
                    x16_src = s.x; x16_K = s.K;
                }
                if (!api.gemm_bf16_x16(s.W, s.rows, s.K, x16, s.K, s.y, s.y_ld, T, s.accumulate, st)) return false;
                continue;
            }
            if (s.wtype == IKF_W_ML8 && w16 && (size_t) s.rows * s.K <= w16_elems && x16_on && api.cvt_bf16 &&
                    api.gemm_bf16_x16 && (size_t) T * s.K * sizeof(uint16_t) <= ws_gemm_bytes) {
                // ML8 prefill: dequantize the weight to bf16 (w16 scratch), then the bf16 GEMM
                uint16_t * x16 = (uint16_t *) ws_gemm;
                if (s.x != x16_src || s.K != x16_K) {
                    if (!api.cvt_bf16(s.x, s.x_ld, T, s.K, x16, st)) return false;
                    x16_src = s.x; x16_K = s.K;
                }
                const uint16_t * wb = w16_cached(s.W, s.rows, s.K);
                if (!wb) {
                    if (!api.ml8_to_bf16(s.W, s.rows, s.K, w16, st)) return false;
                    wb = w16;
                }
                if (!api.gemm_bf16_x16(wb, s.rows, s.K, x16, s.K, s.y, s.y_ld, T, s.accumulate, st)) return false;
                continue;
            }
            if (s.wtype == IKF_W_BF16) {
                x16_src = nullptr;   // the fallback below reuses ws_gemm
                if (!api.gemm_bf16(s.W, s.rows, s.K, s.x, s.x_ld, s.y, s.y_ld, T, s.accumulate, ws_gemm,
                                   ws_gemm_bytes, st)) {
                    return false;
                }
                continue;
            }
            for (int t0 = 0; t0 < T; t0 += 16) {
                ikf_seg c = s;
                c.x = s.x + (size_t) t0 * s.x_ld;
                c.y = s.y + (size_t) t0 * s.y_ld;
                if (!api.gemv_multi(&c, 1, std::min(16, T - t0), st)) {
                    return false;
                }
            }
        }
        return true;
    }

    // Pending post conv (decode, T == 1): the ffn post conv of the previous visit is not run; it is fused into the
    // next visit's mix (ikf_post_mix) or into the head, or flushed with the plain ikf_post_conv.
    struct pend_pc {
        bool on = false;
        const float * x = nullptr; const float * w = nullptr; float * st = nullptr;
        int ch_off = 0, L = 0; const float * res = nullptr; float * out = nullptr;
        int T = 1;
        float * cs = nullptr; size_t cs_seq = 0, cs_step = 0;   // IKF_CONV_FOLD: conv steps of this site (MO), else null
        size_t cseq = 0;                                         // conv stride of the site's arena
    } pend;

    bool flush_pend() {
        // IKF_FOLD_COMBINE: a deferred MoE combine (pend.x) is run before any reader of pend.x
        if (api.moe_flush && !api.moe_flush()) return false;
        if (!pend.on) return true;
        pend.on = false;
        if (pend.cs) {   // steps not folded into a mix: recorded here, before the history update (pend.x is still MO)
            if (!api.conv_steps(pend.x, D, D, pend.ch_off, nconv, pend.st, pend.cseq, pend.cs, pend.cs_seq, pend.cs_step, MS,
                                pend.T, st)) {
                return false;
            }
            pend.cs = nullptr;
        }
        return api.post_conv(pend.x, pend.w, pend.st, pend.ch_off, nsconv, pend.L, pend.res, pend.out, MS, pend.cseq,
                             pend.T, D, st);
    }

    // fused: pending post conv (z = pend.out, last state) + mix. Clears the pending post conv.
    bool post_mix_pend(const float * const * states, int ns, const float * query, int nq, const float * msg,
                       float * const * mixed, float * pair, float * const * normed, const float * const * norms,
                       float * copy) {
        const bool ok = pend.cs
            ? api.post_mix_cs(pend.x, pend.w, pend.st, pend.ch_off, nsconv, pend.L, pend.res, pend.out, copy, states, ns,
                              query, nq, msg, mixed, normed, norms, pair, eps, MS, pend.cseq, pend.T, D, pend.cs, pend.cs_seq,
                              pend.cs_step, st)
            : api.post_mix(pend.x, pend.w, pend.st, pend.ch_off, nsconv, pend.L, pend.res, pend.out, copy, states, ns, query,
                           nq, msg, mixed, normed, norms, pair, eps, MS, pend.cseq, pend.T, D, st);
        pend.cs = nullptr;
        pend.on = false;
        return ok;
    }

    // ikf_ctrl_fused (mode 1) or ikf_ctrl_fused2 (mode 2); same arguments
    bool run_ctrl_fused(int nc, const float * raw, const float * msg, const float * pair, float * gt, float * out,
                        float * normed, const float * const * norm_w, const void * const * wd, const void * const * wg,
                        const void * const * wf, int wtype, const float * cp_src, float * cp_dst, int64_t cp_n, int T) {
        if (ctrl_fused_mode == 2) {
            return api.ctrl_fused2(nc, raw, msg, pair, gt, out, normed, norm_w, wd, wg, wf, wtype, cp_src, cp_dst, cp_n,
                                   eps, T, D, gate_rank, st);
        }
        return api.ctrl_fused(nc, raw, msg, pair, gt, out, normed, norm_w, wd, wg, wf, wtype, cp_src, cp_dst, cp_n, eps, T,
                              D, gate_rank, st);
    }

    // Weight type (IKF_W_BF16 / IKF_W_ML8) shared by the down / gain / forget tensors of controllers c0..c0+n-1, or -1.
    static int ctrl_wt(const loop_layer & lp, int n, int c0) {
        const ggml_type t0 = lp.ctrl_down[c0]->type;
        const int wt = t0 == GGML_TYPE_BF16 ? IKF_W_BF16 : t0 == GGML_TYPE_ML8_FP8 ? IKF_W_ML8 : -1;
        if (wt < 0) return -1;
        for (int j = c0; j < c0 + n; ++j) {
            const ggml_type tj[3] = { lp.ctrl_down[j]->type, lp.ctrl_gain[j]->type, lp.ctrl_forget[j]->type };
            for (ggml_type t : tj) {
                if (t != t0) return -1;
            }
        }
        return wt;
    }

    // Controller: gate = down(pair(raw, msg)); out = blend(raw, msg, tanh(gain), tanh(forget)); normed = rmsnorm(out).
    // pair_ready: PAIR already holds the pair rows (ikf_mix_pair / ikf_post_mix with pair output).
    bool control(const float * raw, const float * msg, const loop_layer & lp, int c, const float * norm_w,
                 float * normed, int T, bool pair_ready) {
        const int cwt = ctrl_fused_on && T <= IKF_MS_T ? ctrl_wt(lp, 1, c) : -1;
        if (cwt >= 0) {
            // IKF_CTRL_FUSED=1: down, gain/forget, blend and norm in one launch (ikf_ctrl_fused, one controller)
            if (!pair_ready && !api.ctrl_pair(raw, msg, PAIR, T, D, st)) { IKF_FALSE_AT(); return false; }
            const float * nw[1] = { norm_w };
            const void * const wd[1] = { lp.ctrl_down[c]->data };
            const void * const wg[1] = { lp.ctrl_gain[c]->data };
            const void * const wf[1] = { lp.ctrl_forget[c]->data };
            if (run_ctrl_fused(1, raw, msg, PAIR, GT, C, normed, nw, wd, wg, wf, cwt, nullptr, nullptr, 0, T)) {
                return true;
            }
            // declined (no co-resident grid, launch refused): the GEMV path below
        }
        float * const PR = pair_out(T);
        if (!pair_ready && !api.ctrl_pair(raw, msg, PR, T, D, st)) {
            { IKF_FALSE_AT(); return false; }
        }
        ikf_seg s1 = seg(wt(lp.ctrl_down[c]), gate_rank, 2 * D, PR, 2 * D, GT, gate_rank);
        ikf_seg s2[2] = { seg(wt(lp.ctrl_gain[c]), D, gate_rank, GT, gate_rank, GA, D),
                          seg(wt(lp.ctrl_forget[c]), D, gate_rank, GT, gate_rank, GF, D) };
        // want_n16 (IKF_CTRL_SERIAL prefill only; false elsewhere): the tail writes the bf16 tagged rows (got_n16)
        float * const n1 = want_n16 ? (float *) ((uintptr_t) normed | 1u) : normed;
        const gfo_tail tl = { raw, msg, GA, { norm_w, nullptr, nullptr }, n1, 0 };
        bool tdone = false;
        if (!dense_chain(&s1, 1, s2, 2, T, &tl, &tdone)) {
            { IKF_FALSE_AT(); return false; }
        }
        if (tdone) { got_n16 = want_n16; return true; }
        return api.ctrl_blend(raw, msg, GA, GF, nullptr, norm_w, normed, eps, T, D, st);
    }

    // Attention controllers of a loop pass (q, k, v) on stacked batches: raw3 and msg3 are [3][T][D] (controller j at
    // j*T*D), normed3 receives [3][T][D]. Same math as three control() calls. pair and blend are row-wise, so they run
    // once over 3T rows when 3T fits one launch (3T <= IKF_MAX_CHUNK), else once per controller. The down and
    // gain/forget GEMVs take one segment per controller. shared_norm: all three blends use norm_w[0] (SWA attn_norm);
    // otherwise norm_w[j] (full layers: q/k/v input norms), one stacked blend (ikf_ctrl_blend3).
    bool control_qkv(const float * raw3, const float * msg3, const loop_layer & lp, const float * const * norm_w,
                     bool shared_norm, float * normed3, int T, bool pair_ready) {
        const int qwt = ctrl_fused_on && T <= IKF_MS_T ? ctrl_wt(lp, 3, 0) : -1;
        if (qwt >= 0) {
            // IKF_CTRL_FUSED=1: the three controllers in one launch (ikf_ctrl_fused, nc = 3; strides match this layout)
            if (!pair_ready && !api.ctrl_pair(raw3, msg3, PAIR, 3 * T, D, st)) return false;
            const float * nw[3] = { norm_w[0], shared_norm ? norm_w[0] : norm_w[1], shared_norm ? norm_w[0] : norm_w[2] };
            const void * const wd[3] = { lp.ctrl_down[0]->data, lp.ctrl_down[1]->data, lp.ctrl_down[2]->data };
            const void * const wg[3] = { lp.ctrl_gain[0]->data, lp.ctrl_gain[1]->data, lp.ctrl_gain[2]->data };
            const void * const wf[3] = { lp.ctrl_forget[0]->data, lp.ctrl_forget[1]->data, lp.ctrl_forget[2]->data };
            // the block push (cp_src -> cp_dst, set by the visit) runs in this launch; cp_done tells the visit
            const float * src = cp_dst ? cp_src : nullptr;
            float * dst = cp_dst;
            if (run_ctrl_fused(3, raw3, msg3, PAIR, GT, C, normed3, nw, wd, wg, wf, qwt, src, dst, cp_n, T)) {
                cp_done = dst != nullptr;
                return true;
            }
            // declined: the GEMV path below; the visit copies the block push
        }
        const size_t TD = (size_t) T * D;
        const size_t TR = (size_t) T * gate_rank;
        const bool stacked = 3 * T <= IKF_MAX_CHUNK;
        if (!pair_ready) {
            if (stacked) {
                if (!api.ctrl_pair(raw3, msg3, pair_out(T), 3 * T, D, st)) return false;
            } else {
                for (int j = 0; j < 3; ++j) {
                    if (!api.ctrl_pair(raw3 + j * TD, msg3 + j * TD, pair_out(T) + 2 * j * TD, T, D, st)) return false;
                }
            }
        }
        ikf_seg s1[3];
        for (int j = 0; j < 3; ++j) {
            s1[j] = seg(wt(lp.ctrl_down[j]), gate_rank, 2 * D, pair_out(T) + 2 * j * TD, 2 * D, GT + j * TR, gate_rank);
        }
        ikf_seg s2[6];
        for (int j = 0; j < 3; ++j) {
            s2[2 * j]     = seg(wt(lp.ctrl_gain[j]),   D, gate_rank, GT + j * TR, gate_rank, GA + j * TD, D);
            s2[2 * j + 1] = seg(wt(lp.ctrl_forget[j]), D, gate_rank, GT + j * TR, gate_rank, GF + j * TD, D);
        }
        // fused tail: one gfo + one norm launch over the 3T rows (raw3 / msg3 / GT / GA are [3][T][..] in both shapes)
        float * const n3 = want_n16 ? (float *) ((uintptr_t) normed3 | 1u) : normed3;
        const gfo_tail tl = { raw3, msg3, GA, { norm_w[0], shared_norm ? nullptr : norm_w[1], shared_norm ? nullptr : norm_w[2] },
                              n3, shared_norm ? 0 : T };
        bool tdone = false;
        // IKF_CTRL_GFO_NS=0: fused tail only when stacked (3T <= IKF_MAX_CHUNK); default also the per-controller shapes
        static const bool gfo_ns = [] { const char * e = std::getenv("IKF_CTRL_GFO_NS"); return !e || std::atoi(e) != 0; }();
        if (!dense_chain(s1, 3, s2, 6, T, (stacked || gfo_ns) ? &tl : nullptr, &tdone)) return false;
        if (tdone) { got_n16 = want_n16; return true; }
        if (stacked && shared_norm) {
            // out = nullptr: the blended state C has no reader on this path (blend kernels skip a null out)
            return api.ctrl_blend(raw3, msg3, GA, GF, nullptr, norm_w[0], normed3, eps, 3 * T, D, st);
        }
        if (stacked) {
            return api.ctrl_blend3(raw3, msg3, GA, GF, nullptr, norm_w, normed3, eps, T, D, st);
        }
        for (int j = 0; j < 3; ++j) {
            if (!api.ctrl_blend(raw3 + j * TD, msg3 + j * TD, GA + j * TD, GF + j * TD, nullptr, norm_w[j],
                                normed3 + j * TD, eps, T, D, st)) {
                return false;
            }
        }
        return true;
    }

    // ---- IKF_EXPERT_SPLIT (P7a): device 1 holds the experts [xs_lo1, n_expert) of every MoE layer (xs_build). A visit's MoE
    // runs on both devices (xs_moe): device 0 keeps every expert and skips its remote pairs; device 1 computes the remote
    // pairs into a partial that device 0 adds to its own. Eager only. Ordering is by events; no kernel spins.
    static constexpr int XS_TMAX = 32;     // rows of a split visit (RFP_MOE_MAX_T)
    static constexpr int XS_PMAX = 256;    // pairs of a split visit (T * k <= 256; stage: XS_PMAX ids, XS_PMAX weight words)
    bool xs_on = false;
    int xs_lo1 = 0;                        // first expert held by device 1
    int xs_ord0 = 0, xs_ord1 = 1;          // device ordinals of the split
    std::vector<void *> xs_gb1, xs_db1;    // [n_slot] device-1 slices of the gate|up and down blobs (expert xs_lo1 first)
    std::vector<size_t> xs_gst, xs_dst;    // [n_slot] per-expert byte strides of those blobs
    void * xs_st1 = nullptr;               // device-1 stream
    void * xs_ev_r = nullptr;              // device 0: stage and local tables are ready (recorded on its stream)
    void * xs_ev_p = nullptr;              // device 1: the partial is pushed (recorded on its stream)
    const uint8_t ** xs_gp1 = nullptr, ** xs_dp1 = nullptr;   // device 1: pointer tables of its pairs
    float * xs_x1 = nullptr, * xs_w1 = nullptr;               // device 1: activation and routing-weight copies

    // makes split device d current (0 or 1). dev_enter is a no-op without two arenas, so the split uses this
    bool xs_enter(int d) const {
        return api.rt_set_device && api.rt_set_device(d == 0 ? xs_ord0 : xs_ord1) == 0;
    }
    // allocation on split device d (tracked in allocs); device 0 is current afterwards
    void * xs_alloc(int d, size_t nb, int line = __builtin_LINE()) {
        void * p = xs_enter(d) ? api.rt_malloc(nb) : nullptr;
        xs_enter(0);
        if (p) {
            allocs.push_back({ p, false });
            if (ikf_mem_log()) { auto & m = mem_by_line[line * 16 + (d == 0 ? 0 : 1)]; m.first += nb; m.second += 1; }
        }
        return p;
    }
    // device-1 copy of the expert slice [xs_lo1, n_expert) of t (device-0 sources go through the host); out = its address
    bool xs_copy1(const ggml_tensor * t, void *& out) {
        const size_t stride = t->nb[2];
        const size_t nb = (size_t) (n_expert - xs_lo1) * stride;
        const uint8_t * src = (const uint8_t *) t->data + (size_t) xs_lo1 * stride;
        std::vector<uint8_t> stage;
        const void * hsrc = src;
        if (!ggml_backend_buffer_is_host(t->buffer)) {
            stage.resize(nb);
            if (!xs_enter(0) || api.memcpy(stage.data(), src, nb, 1, arenas[0].st) != 0 || api.stream_sync(arenas[0].st) != 0) {
                return false;
            }
            hsrc = stage.data();
        }
        out = xs_alloc(1, nb);
        if (!out || !xs_enter(1) || api.memcpy(out, hsrc, nb, 0, xs_st1) != 0 || api.stream_sync(xs_st1) != 0) return false;
        return xs_enter(0);
    }
    // streams, events, buffers and the device-1 expert slices of every layer (device-0 tensors are final when this runs)
    bool xs_build() {
        if (!xs_on || xs_lo1 < 1 || xs_lo1 >= n_expert || arenas.empty()) return false;
        xs_st1 = xs_enter(1) ? api.stream_create() : nullptr;
        xs_enter(0);
        xs_ev_r = api.ev_new();
        xs_ev_p = xs_enter(1) ? api.ev_new() : nullptr;
        xs_enter(0);
        if (!xs_st1 || !xs_ev_r || !xs_ev_p) return false;
        const size_t fb = (size_t) XS_TMAX * D * sizeof(float);
        xs_gp1 = (const uint8_t **) xs_alloc(1, XS_PMAX * sizeof(void *));
        xs_dp1 = (const uint8_t **) xs_alloc(1, XS_PMAX * sizeof(void *));
        xs_x1 = (float *) xs_alloc(1, fb);
        xs_w1 = (float *) xs_alloc(1, XS_PMAX * sizeof(float));
        if (!xs_gp1 || !xs_dp1 || !xs_x1 || !xs_w1) return false;
        // expert slices; loop passes share their physical layer's tensors, so each tensor is copied once
        std::map<const ggml_tensor *, void *> mg, md;
        xs_gb1.assign((size_t) n_slot, nullptr);
        xs_db1.assign((size_t) n_slot, nullptr);
        xs_gst.assign((size_t) n_slot, 0);
        xs_dst.assign((size_t) n_slot, 0);
        for (int il = 0; il < n_slot; ++il) {
            const Layer & l = L[il];
            if (!l.gu || !l.dn || !l.gu->buffer || !l.dn->buffer) return false;
            xs_gst[il] = l.gu->nb[2];
            xs_dst[il] = l.dn->nb[2];
            auto g = mg.find(l.gu);
            if (g == mg.end()) {
                void * p = nullptr;
                if (!xs_copy1(l.gu, p)) return false;
                g = mg.emplace(l.gu, p).first;
            }
            xs_gb1[il] = g->second;
            auto d = md.find(l.dn);
            if (d == md.end()) {
                void * p = nullptr;
                if (!xs_copy1(l.dn, p)) return false;
                d = md.emplace(l.dn, p).first;
            }
            xs_db1[il] = d->second;
        }
        return true;
    }
    // logs the failed step of a split visit with its HIP error (taken from the sticky state) and the device; returns ok
    bool xs_chk(const char * what, bool ok, int slot, int T) const {
        if (ok) return true;
        const int ec = api.rt_take_last_error ? api.rt_take_last_error() : -1;
        const int dv = api.rt_get_device ? api.rt_get_device() : -2;
        LLAMA_LOG_ERROR("%s: IKF_EXPERT_SPLIT step '%s' failed (visit slot %d, T %d, current device %d, hip error %d: %s)\n",
                        __func__, what, slot, T, dv, ec, (ec > 0 && api.rt_error_name) ? api.rt_error_name(ec) : "none");
        return false;
    }
    // One split visit (eager; device 0 current, st its stream), enqueued in this order: ev_r after the router; device 1 waits
    // for it, its prologue reads device 0's ids, weights and activations and builds its tables and copies, its experts write
    // their partial straight into mo (device-0 memory); device 0 then runs its experts into mo with the remote pairs dropped
    // (deferred combine, accumulate 1), waits for ev_p, and the pending combine adds its slots onto the partial. Device 1
    // is enqueued before device 0's experts so the two overlap. Device 0 is current on return.
    bool xs_moe(int slot, const float * nf, const float * w, const int32_t * rids, const uint8_t * const * gup,
                const uint8_t * const * dnp, float * mo, int T, void * st) {
        const Layer & l = L[slot];
        const int k = l.k, F = l.F, P = T * k;
        if (!xs_chk("preconditions", xs_on && xs_gb1[slot] && xs_db1[slot] && T >= 1 && T <= XS_TMAX && P >= 1 && P <= XS_PMAX,
                    slot, T)) {
            return false;
        }
        bool ok = xs_chk("set device 0", xs_enter(0), slot, T);
        ok = ok && xs_chk("record ev_r (dev0 stream)", api.ev_record(xs_ev_r, st), slot, T);
        bool ok1 = ok && xs_chk("set device 1", xs_enter(1), slot, T);
        ok1 = ok1 && xs_chk("wait ev_r (dev1 stream)", api.ev_wait(xs_ev_r, xs_st1), slot, T);
        ok1 = ok1 && xs_chk("prologue (dev1: ids, weights, x, tables)",
                            api.xs_dev1(rids, w, nf, xs_x1, xs_w1, P, (size_t) T * D, (const uint8_t *) xs_gb1[slot],
                                        (const uint8_t *) xs_db1[slot], xs_gst[slot], xs_dst[slot], xs_lo1, xs_gp1, xs_dp1,
                                        xs_st1) == 0, slot, T);
        ok1 = ok1 && xs_chk("moe_wmma_x (dev1, partial into dev0 mo)",
                            api.moe_wmma_x(l.etype, xs_gp1, xs_dp1, xs_x1, xs_w1, k, D, F, situ_beta, situ_lb, mo, 0, T, xs_st1, 1,
                                           nullptr, 0, 0), slot, T);
        ok1 = ok1 && xs_chk("record ev_p (dev1 stream)", api.ev_record(xs_ev_p, xs_st1), slot, T);
        const bool dev0_back = xs_chk("set device 0 (after dev1)", xs_enter(0), slot, T);
        if (!ok1 || !dev0_back) return false;
        ok = xs_chk("moe_wmma_x (dev0, remote pairs dropped, combine deferred)",
                    api.moe_wmma_x(l.etype, gup, dnp, nf, w, k, D, F, situ_beta, situ_lb, mo, 1, T, st, 1, rids, xs_lo1, 1),
                    slot, T);
        ok = ok && xs_chk("wait ev_p (dev0 stream)", api.ev_wait(xs_ev_p, st), slot, T);
        return ok && xs_chk("combine onto the partial (dev0)", api.moe_flush(), slot, T);
    }

    // ---- IKF_TP (P8a): MoE F-split. Every expert is split along F (its gate|up rows and its down columns) into a device-0
    // slice of F0 columns and a device-1 slice of F - F0. Both cards run every routed pair on their slice (eager, decode-size
    // WMMA visits); device 1's partial goes to device 0 as ml16_12 units and is added onto device 0's partial. The host
    // copies of the experts are repacked once (tp_build); the originals stay in place for prefill and the other visit sizes.
    static constexpr int TP_ALIGN = 128;   // slice widths are whole WMMA column blocks (rfp_moe_wmma: F % 128 == 0)
    bool tp_on = false;
    unsigned tp_side = 0;   // IKF_TP_SIDE mask (debug): TP side effects without the visit path
    std::vector<int> tp_F0;                                // [n_slot] device-0 slice width of the layer
    std::vector<void *> tp_gb0, tp_db0, tp_gb1, tp_db1;   // [n_slot] device blobs (gate|up, down) of each slice
    std::vector<size_t> tp_gs0, tp_ds0, tp_gs1, tp_ds1;   // [n_slot] per-expert strides of those blobs
    void * tp_st1 = nullptr;                              // device-1 stream
    void * tp_ev_s = nullptr;                             // device 0: activations are in the slot (recorded behind the send)
    void * tp_ev_p = nullptr;                             // device 1: the encoded partial is in the slot (recorded on its stream)
    void * tp_slot_in = nullptr;                          // dev0 fine-grained: activations (f32, lossless)
    void * tp_slot_out = nullptr;                         // dev0 fine-grained: device-1 partial (ml16_12)
    unsigned tp_seq = 0;
    const uint8_t ** tp_gp0 = nullptr, ** tp_dp0 = nullptr, ** tp_gp1 = nullptr, ** tp_dp1 = nullptr;   // pair tables per device
    float * tp_x1 = nullptr, * tp_w1 = nullptr, * tp_p1 = nullptr;   // device 1: pulled activations, route weights, partial

    // ---- IKF_TP=2 (P8 G3): shared-residual tensor parallel. Both cards run every visit on the same residual stream:
    // device 0 owns q heads [0, nh/2) and kv heads [0, nkv/2), device 1 the rest (row slices of q / gate / rel / sink / k / v /
    // k,v conv proj, column slice of wo, per-head clip vectors and k / v conv channels), and every NVFP4 expert is F-split
    // (tp_build slices: F0 on device 0, F - F0 on device 1). The ML8 expert layers (20..23) run whole on device 0 (device 1
    // contributes zeros). Two exchanges per visit (after the attention output projection, after the MoE): each card sends its
    // partial as ml16_12 and both add dec(p0) + dec(p1) in the same order (ikf_tp_xchg), so the residual, the mixes, the
    // router and all conv / KV state of the replicated ops stay bit-identical on both cards. Eager, chunks <= 32 rows (every
    // batch on the decode-size kernels). Step order: device 0 embeds and hands the stream to device 1; device 1's whole step
    // is enqueued, then device 0's; the head and drafter run on device 0.
    bool tp2 = false;
    // IKF_KV_SPILL (B1-B2): dev1 full-layer rows p >= spill_c1 live in dev0 memory (Layer::kc_hi / vc_hi). 0 = off.
    // Exchange words on dev0, per sub-chunk (PP A / B; non-PP uses 0) and per visit index (< 128, the tp2 base step):
    // sp_qf (Q: dev1 pushed Qo / Ro) and sp_pf (P: dev0 partial done). sp_qs / sp_rs: dev1 Qo / Ro rows; sp_pa / sp_pm:
    // dev0 partial (acc, m, l) for dev1's heads.
    int spill_c1 = 0;
    unsigned * sp_qf[2] = {}, * sp_pf[2] = {};
    void * sp_qs[2] = {}, * sp_rs[2] = {}, * sp_pa[2] = {}, * sp_pm[2] = {};
    std::vector<char> tp2_split;                     // [n_slot] the layer's experts are F-split (else whole on device 0)
    void * tp2_S0 = nullptr, * tp2_M1 = nullptr;     // device 0 fine-grained: [2 n_slot][units] device-0 partials / device-1 pushes
    void * tp2_S1 = nullptr, * tp2_R0 = nullptr;     // device 1: own encoded partial, pulled device-0 units ([units] each)
    float * tp2_dA[2] = {}, * tp2_dB[2] = {};        // per device: decode scratch [chunk][D]
    unsigned * tp2_base[2] = {}, * tp2_err[2] = {};  // per device: step seq base word, error words [2]
    unsigned * tp2_ring = nullptr;                   // pinned host: seq base of the last 64 steps (async upload sources)
    unsigned * tp2_errh = nullptr;                   // pinned host: [2][2] error words read after the step
    unsigned tp2_last_e = 0;                         // exchange index e of the last launched exchange (diagnostics only)
    unsigned tp2_step = 0;
    size_t tp2_units = 0;                            // units of one exchange slot (chunk rows x D)
    int tp2_nblk = 8;                                // blocks per exchange (IKF_TP_XBLK)
    uint16_t * tp2_emb1 = nullptr;                   // device 1: the step's gathered embedding rows (host embedding, as EMB)
    int32_t * tp2_iota1 = nullptr;                   // device 1: 0 .. chunk-1 (as IOTA)
    const ggml_tensor * tp2_toknorm1 = nullptr;      // device 1: tok_norm
    const ggml_tensor * tp2_onorm1 = nullptr, * tp2_ores1 = nullptr;   // device 1: output_norm / output_res_query (IKF_HEAD_SPLIT)
    // IKF_HEAD_SPLIT=<V0> (default off; TP2 + IKF_HEAD_ML8 + greedy chain rounds): device 0's ML8 head is rewritten in place to
    // [rows 0..V0 | their scales | rows V0..V | their scales] (every ML8 head GEMV then runs as two segments, same per-row
    // results); device 1 holds slice 1. In a greedy chain round (hs_now) device 0 computes only slice 0 and device 1 slice 1
    // + its per-row argmax, pushed to device 0 (hs_rec) and merged there (ikf_hs_merge) into IDS.
    int hs_V0 = 0;
    bool hs_ready = false, hs_tried = false, hs_now = false;
    size_t hs_off1 = 0;            // byte offset of slice 1 in head_ml8
    void * hs_W1 = nullptr;        // device 1: slice 1 (ML8 layout, V - V0 rows)
    void * hs_rec = nullptr;       // device 0 fine-grained: [IKF_HS_MAXR] {value, id, stamp, pad}
    unsigned int * hs_err = nullptr;   // device 0: merge timeouts
    // IKF_HEAD_SPLIT_UNCHAINED=1 (default off, needs IKF_HEAD_SPLIT): greedy graphed verify batches of TP2 also run the split
    // head (one batch at a time, hs_now). Then LOG holds device 0's slice only until hs_fix_full() rebuilds it (materialize,
    // gumbel / reject rows). Device 0's ML8 head keeps every row (hs_setup permutes its layout), so the rebuild is exact.
    bool hs_unch = false;
    bool hs_pend = false;              // LOG rows [0, hs_pend_n) hold slice 0 only; hs_sx holds their normed hidden rows
    int hs_pend_n = 0;
    float * hs_sx = nullptr;           // device 0: normed hidden rows of the pending batch [IKF_MS_T][D]
    bool hs_mrg = false;               // the ids of the last batch came from a split merge (argmax_row checks hs_err)
    unsigned int hs_err_seen = 0;      // merge timeouts already reported
    bool hs_bad = false;               // the last split batch had a merge timeout: its ids are not used (read once per batch)
    bool hs_read = false;              // the logits of the last batch were read (sampling / llama_get_logits): next batch full head
    bool tp2_graph = true;                           // IKF_TP2_GRAPH (default 1): one graph per card per batch
    bool tp2_stream = true;                          // IKF_TP_STREAM=1|2: the MoE streams its partial (no separate encode / push)
    int tp2_stream_mode = 0;                         // 1: device 1 pushes from the MoE; 2: device 1's push agent on a side stream
    char * tp2_S1all = nullptr;                      // mode 2: device-1 local units, [2 n_slot][units]
    void * tp2_side1 = nullptr, * tp2_evf1 = nullptr, * tp2_evj1 = nullptr;   // mode 2: side stream, fork / join events (device 1)
    // mode 2 graphed: a HIP graph replays a forked branch in topological order on one queue, so a push agent captured in
    // device 1's graph can run before the MoE it waits on. The agents are recorded here during the device-1 capture and
    // captured as their own graph on tp2_side1; the seq bump is issued before the fork (the agents read base at start).
    struct Tp2Push { void * units; void * dst; unsigned nu, e; };
    bool tp2_side_cap = false;
    std::vector<Tp2Push> tp2_side_rec;
    std::map<int, void *> graphs1s;
    std::chrono::steady_clock::time_point tp2_t_l1{};   // host time device 1's batch launch returned
    // IKF_TP2_PAR_LAUNCH=1: steady-state device-1 launches run on a worker thread (device 1 current there)
    struct Tp2Job { int ord = 0; void * s1 = nullptr, * side = nullptr, * evf = nullptr, * evj = nullptr; unsigned * base = nullptr;
                    void * exec1 = nullptr, * execs = nullptr; };
    std::thread tp2_par_th;
    std::mutex tp2_par_mtx;
    std::condition_variable tp2_par_cv;
    bool tp2_par_job = false, tp2_par_done = false, tp2_par_quit = false;
    Tp2Job tp2_par_jb;
    int tp2_par_res = 0;
    // IKF_TP_XPH=1 (measurement): exchange phase stamps per card ([2 n_slot][8] wall-clock ticks), accumulated per batch
    unsigned long long * tp2_xph[2] = {};
    std::vector<unsigned long long> tp2_xph_h[2];
    struct Tp2Acc { double v[2][8] = {}; double seg[2][2] = {}; double n = 0, nseg[2][2] = {}, batches = 0, ex_ms[2] = {}, seg_ms[2][2] = {}, span_ms[2] = {};
                    // per exchange type (0 = attention / WO, 1 = MoE): phase sums [type][device][phase], count; step gap per device
                    double vt[2][2][6] = {}, nt[2] = {}, step_ms[2] = {}, nstep = 0;
                    // aligned clocks (dev1 stamps on dev0's clock): per type, dev1-minus-dev0 arrival, |lateness|, dev1 later
                    // count, completion after the later arrival per card; n aligned; clock read round trip
                    double al_late[2] = {}, al_abs[2] = {}, al_d1late[2] = {}, al_done[2][2] = {}, al_n[2] = {}, al_rt = 0, al_cal = 0,
                           al_drift = 0, al_ndrift = 0;
                    // IKF_KST: per device, segment type (0 = before the WO exchange, 1 = before the MoE exchange), kernel id:
                    // duration, gap before it, calls; segments counted
                    double kd[2][2][20] = {}, kg[2][2][20] = {}, kc[2][2][20] = {}, kseg[2][2] = {}; };
    static constexpr size_t KST_N = 16384, KST_BYTES = 16 + KST_N * 16 + KST_N * 4;   // ikf_kst_ring (ik-kstamp.cuh)
    void * tp2_kst[2] = {}; std::vector<uint8_t> tp2_kst_h[2]; unsigned tp2_kst_last[2] = {};
    void * tp2_clk0 = nullptr; long long * tp2_clk1 = nullptr, * tp2_clk_h = nullptr; unsigned long long tp2_clk_gen = 0;
    long long tp2_clk_off = 0; bool tp2_clk_have = false;
    size_t tp2_xall = 0;         // bytes of tp2_S0 / tp2_M1 (each)
    // G114 exchange slot layout on device 0 (IKF_TP2_XRING, default 4 when the half-chunk path is on and no streamed exchange):
    // region A = one slot per exchange for rows <= x_rows_a (decode, short prefill chunks), region B = x_ring chunk-sized
    // slots reused round robin (half-chunk exchanges, larger plain exchanges). 0: one chunk-sized slot per exchange (old).
    int x_ring = 0, x_rows_a = 0;
    size_t x_units_a = 0, x_units_b = 0, x_bytes_a = 0;
    size_t xoff(unsigned e, int T) const {
        if (!x_ring) return (size_t) e * tp2_units * 16u;
        if (T <= x_rows_a) return (size_t) e * x_units_a * 16u;
        return x_bytes_a + (size_t) (e % (unsigned) x_ring) * x_units_b * 16u;
    }
    size_t xoff_pp(unsigned e) const {
        return x_ring ? x_bytes_a + (size_t) (e % (unsigned) x_ring) * x_units_b * 16u : (size_t) e * tp2_units * 16u;
    }
    size_t tp2_inplace_bytes = 0;   // device-0 expert bytes left unused inside the original tensors (slices written in place)
    bool   exps_own = false;        // IKF_TP2_OWNBUF: the expert tensors sit in their own device-0 buffer (ROCm0_EXPS)
    bool   exps_released = false;   // ... and that buffer has been freed (every expert layer was split and copied out)
    size_t exps_freed_bytes = 0;    // its size (IKF_MEM summary)
    bool   dense_released = false;  // IKF_VR_DENSEBUF: the dense attention buffer ("<device>_DENSE") was freed after the cut
    size_t dense_freed_bytes = 0;   // its size (IKF_MEM)
    size_t dense_new0_bytes = 0;    // device-0 copies the cut made of dense tensors (IKF_MEM)
    unsigned long tp2_pk_steps = 0;   // IKF_TP_PK: batches since start (schedules the 64-step buffer clear)
    unsigned long long tp2_xph_prev[2] = {};   // last exchange end of the previous batch, per device clock
    std::map<int, Tp2Acc> tp2_acc;   // by T bucket (1, 2-5, 6-16, 17-32)
    long tp2_batches = 0;
    void tp2_xph_take(int T) {
        const size_t n = (size_t) 2 * n_slot * 8;
        for (int d = 0; d < 2; ++d) {
            tp2_xph_h[d].resize(n);
            if (!dev_enter(d) || api.memcpy(tp2_xph_h[d].data(), tp2_xph[d], n * sizeof(unsigned long long), 1, arenas[d].st) != 0 ||
                api.stream_sync(arenas[d].st) != 0) return;
        }
        dev_enter(view);
        const int bk = T <= 1 ? 1 : T <= 5 ? 5 : T <= 16 ? 16 : T <= 32 ? 32 : 4096;   // 4096: prefill chunks (IKF_TP2_PF)
        Tp2Acc & a = tp2_acc[bk];
        a.batches += 1;
        const int ne = 2 * n_slot;
        bool stepok = true;
        double gg[2] = {};
        for (int d = 0; d < 2; ++d) {
            const unsigned long long * xf = tp2_xph_h[d].data(), * xl = tp2_xph_h[d].data() + (size_t) (ne - 1) * 8;
            if (xl[5] > xf[0]) a.span_ms[d] += (double) (xl[5] - xf[0]) / 1e5;
            // step gap: previous batch's last exchange end -> this batch's first exchange start (head, drafter, host, embed)
            gg[d] = (tp2_xph_prev[d] && xf[0] > tp2_xph_prev[d]) ? (double) (xf[0] - tp2_xph_prev[d]) / 1e5 : -1.0;
            if (gg[d] < 0.0 || gg[d] > 200.0) stepok = false;
            tp2_xph_prev[d] = xl[5];
        }
        if (stepok) { a.step_ms[0] += gg[0]; a.step_ms[1] += gg[1]; a.nstep += 1; }
        // IKF_TP_XPH_CAL=<n>: clock calibration every n batches (default 1; 0 = no aligned stats); between calibrations the
        // last offset is used. The offset change between consecutive calibrations (drift) is accumulated.
        static const int cal_every = [] { const char * e = std::getenv("IKF_TP_XPH_CAL"); return e ? std::atoi(e) : 1; }();
        if (tp2_clk0 && cal_every > 0) {
            bool have = tp2_clk_have;
            if (tp2_batches % cal_every == 0 || !have) {
                const unsigned long long gen = ++tp2_clk_gen;
                const bool okc = dev_enter(0) && api.tp_clk_src(tp2_clk0, gen, arenas[0].st) == 0 &&
                                 dev_enter(1) && api.tp_clk_probe(tp2_clk0, gen, 64, tp2_clk1, arenas[1].st) == 0 &&
                                 api.memcpy(tp2_clk_h, tp2_clk1, 3 * sizeof(long long), 3, arenas[1].st) == 0 &&
                                 api.stream_sync(arenas[1].st) == 0 && dev_enter(0) && api.stream_sync(arenas[0].st) == 0;
                dev_enter(view);
                if (okc && tp2_clk_h[2] > 0) {
                    const long long o = tp2_clk_h[0] - tp2_clk_h[1] / 2;   // dev1 clock - dev0 clock (ticks), +- rt / 2
                    if (have) { const double dd = (double) (o - tp2_clk_off); a.al_drift += dd < 0 ? -dd : dd; a.al_ndrift += 1; }
                    tp2_clk_off = o; tp2_clk_have = true; have = true;
                    a.al_rt += (double) tp2_clk_h[1]; a.al_cal += 1;
                }
            }
            if (have) {
                const long long off = tp2_clk_off;
                for (int e = 0; e < ne; ++e) {
                    const unsigned long long * x0 = tp2_xph_h[0].data() + (size_t) e * 8, * x1 = tp2_xph_h[1].data() + (size_t) e * 8;
                    const long long a0 = (long long) x0[0], a1 = (long long) x1[0] - off;
                    const long long later = a0 > a1 ? a0 : a1;
                    const long long d0 = (long long) x0[5] - later, d1 = ((long long) x1[5] - off) - later;
                    const int ty = e & 1;
                    if (d0 < 0 || d1 < 0 || d0 > 1000000 || d1 > 1000000) continue;   // a stamp outside this batch
                    a.al_late[ty] += (double) (a1 - a0); a.al_abs[ty] += (double) (a1 > a0 ? a1 - a0 : a0 - a1);
                    a.al_d1late[ty] += a1 > a0 ? 1.0 : 0.0;
                    a.al_done[ty][0] += (double) d0; a.al_done[ty][1] += (double) d1; a.al_n[ty] += 1;
                }
            }
        }
        if (tp2_kst[0] && tp2_kst[1]) {   // IKF_KST: this batch's kernels per device, split at the exchanges
            for (int d = 0; d < 2; ++d) {
                if (!dev_enter(d) || api.memcpy(tp2_kst_h[d].data(), tp2_kst[d], KST_BYTES, 1, arenas[d].st) != 0 ||
                    api.stream_sync(arenas[d].st) != 0) break;
                const uint8_t * b = tp2_kst_h[d].data();
                const unsigned cnt = *(const unsigned *) b;
                const unsigned long long (*tt)[2] = (const unsigned long long (*)[2]) (b + 16);
                const unsigned * ids = (const unsigned *) (b + 16 + KST_N * 16);
                const unsigned last = tp2_kst_last[d];
                tp2_kst_last[d] = cnt;
                if (cnt - last > KST_N || cnt == last) continue;
                const unsigned xid = d == 0 ? 14u : 15u;   // IKF_KST_XCHG0 / XCHG1
                int xi = -1;                               // exchanges seen in this batch
                unsigned long long prev_end = 0;
                for (unsigned i = last; i != cnt; ++i) {
                    const unsigned c = i % KST_N, id = ids[c] < 20 ? ids[c] : 0;
                    const unsigned long long t0k = tt[c][0], t1k = tt[c][1];
                    const int ty = (xi + 1) % 2 == 1 ? 1 : 0;   // segment before exchange xi + 1: odd = MoE
                    if (xi >= 0 && prev_end && t0k >= prev_end && t1k >= t0k && t1k - t0k < 10000000ull) {
                        a.kd[d][ty][id] += (double) (t1k - t0k); a.kg[d][ty][id] += (double) (t0k - prev_end); a.kc[d][ty][id] += 1;
                    }
                    if (id == xid) { if (xi >= 0) a.kseg[d][ty] += 1; xi++; }
                    prev_end = t1k;
                }
            }
            dev_enter(view);
        }
        for (int e = 0; e < ne; ++e) {   // per exchange type: segment before it and its phases
            const int ty = e & 1;
            for (int d = 0; d < 2; ++d) {
                const unsigned long long * x = tp2_xph_h[d].data() + (size_t) e * 8;
                auto df = [](unsigned long long hi, unsigned long long lo) { return hi > lo ? (double) (hi - lo) : 0.0; };
                // dev0 stamps 0 1 3 5 (enc, wait, dec); dev1 0 1 2 3 5 (enc, push, wait, dec)
                a.vt[ty][d][0] += df(x[1], x[0]);
                if (d == 0) { a.vt[ty][d][1] += df(x[3], x[1]); a.vt[ty][d][3] += df(x[5], x[3]); }
                else { a.vt[ty][d][1] += df(x[2], x[1]); a.vt[ty][d][2] += df(x[3], x[2]); a.vt[ty][d][3] += df(x[5], x[3]); }
                if (e > 0) {
                    const unsigned long long * pv = tp2_xph_h[d].data() + (size_t) (e - 1) * 8;
                    if (x[0] > pv[5]) a.vt[ty][d][5] += (double) (x[0] - pv[5]);
                }
            }
            a.nt[ty] += 1;
        }
        for (int e = 0; e < ne; ++e) {
            for (int d = 0; d < 2; ++d) {
                const unsigned long long * x = tp2_xph_h[d].data() + (size_t) e * 8;
                if (d == 0) {   // enc p1-p0, wait p3-p1, dec p5-p3, total
                    a.v[0][0] += (double) (x[1] - x[0]); a.v[0][2] += (double) (x[3] - x[1]); a.v[0][4] += (double) (x[5] - x[3]);
                } else {        // enc, push, wait, copy, dec
                    a.v[1][0] += (double) (x[1] - x[0]); a.v[1][1] += (double) (x[2] - x[1]); a.v[1][2] += (double) (x[3] - x[2]);
                    a.v[1][3] += (double) (x[4] - x[3]); a.v[1][4] += (double) (x[5] - x[4]);
                }
                a.v[d][5] += (double) (x[5] - x[0]);
                a.ex_ms[d] += (double) (x[5] - x[0]) / 1e5;
                if (e > 0) {    // compute segment before this exchange (from the previous exchange's end)
                    const unsigned long long * pv = tp2_xph_h[d].data() + (size_t) (e - 1) * 8;
                    if (x[0] > pv[5]) {
                        a.seg[d][e & 1] += (double) (x[0] - pv[5]);
                        a.nseg[d][e & 1] += 1;
                        a.seg_ms[d][e & 1] += (double) (x[0] - pv[5]) / 1e5;
                    }
                }
            }
            a.n += 1;
        }
        ++tp2_batches;
        if (tp2_batches % 50 == 0 || (bk == 4096 && (long) a.batches % 10 == 0)) tp2_xph_print();
    }
    void tp2_xph_print() const {
        for (const auto & kv : tp2_acc) {
            const Tp2Acc & a = kv.second;
            if (a.n == 0) continue;
            const double u = 100.0 * a.n;   // ticks (100 MHz) -> us per exchange
            LLAMA_LOG_WARN("IKF_TP_XPH T<=%d (%.0f batches, us/exchange): dev0 enc %.1f wait %.1f dec %.1f tot %.1f | dev1 enc %.1f push %.1f "
                           "wait %.1f copy %.1f dec %.1f tot %.1f | seg us dev0 attn %.1f moe %.1f, dev1 attn %.1f moe %.1f | per batch ms: "
                           "exch dev0 %.2f dev1 %.2f, compute dev0 %.2f dev1 %.2f, span dev0 %.2f dev1 %.2f\n", kv.first, a.batches,
                           a.v[0][0] / u, a.v[0][2] / u, a.v[0][4] / u, a.v[0][5] / u, a.v[1][0] / u, a.v[1][1] / u, a.v[1][2] / u,
                           a.v[1][3] / u, a.v[1][4] / u, a.v[1][5] / u,
                           a.nseg[0][0] ? a.seg[0][0] / (100.0 * a.nseg[0][0]) : 0.0, a.nseg[0][1] ? a.seg[0][1] / (100.0 * a.nseg[0][1]) : 0.0,
                           a.nseg[1][0] ? a.seg[1][0] / (100.0 * a.nseg[1][0]) : 0.0, a.nseg[1][1] ? a.seg[1][1] / (100.0 * a.nseg[1][1]) : 0.0,
                           a.ex_ms[0] / a.batches, a.ex_ms[1] / a.batches, (a.seg_ms[0][0] + a.seg_ms[0][1]) / a.batches,
                           (a.seg_ms[1][0] + a.seg_ms[1][1]) / a.batches, a.span_ms[0] / a.batches, a.span_ms[1] / a.batches);
            for (int ty = 0; ty < 2; ++ty) {
                if (a.nt[ty] == 0) continue;
                const double u2 = 100.0 * a.nt[ty];
                const double (*q)[6] = a.vt[ty];
                LLAMA_LOG_WARN("IKF_TP_XPH2 T<=%d %s exchange (us each): segment before it dev0 %.1f dev1 %.1f | dev0 enc %.1f wait %.1f dec %.1f | "
                               "dev1 enc %.1f push %.1f wait %.1f dec %.1f\n", kv.first, ty ? "moe" : "wo", q[0][5] / u2, q[1][5] / u2,
                               q[0][0] / u2, q[0][1] / u2, q[0][3] / u2, q[1][0] / u2, q[1][1] / u2, q[1][2] / u2, q[1][3] / u2);
            }
            for (int ty = 0; ty < 2; ++ty) {
                if (a.al_n[ty] == 0) continue;
                const double m = 100.0 * a.al_n[ty];
                if (ty == 0 && a.al_ndrift > 0)
                    LLAMA_LOG_WARN("IKF_TP_XPH3 T<=%d clock: %.0f calibrations, mean |offset change| between calibrations %.2f us\n",
                                   kv.first, a.al_cal, a.al_drift / (100.0 * a.al_ndrift));
                LLAMA_LOG_WARN("IKF_TP_XPH3 T<=%d %s exchange, aligned clocks (%.0f exchanges, clock read rt %.1f us): dev1 arrives later in %.0f%%, "
                               "dev1 - dev0 arrival %+.1f us (mean |diff| %.1f) | after the later arrival: dev0 done +%.1f us, dev1 done +%.1f us\n",
                               kv.first, ty ? "moe" : "wo", a.al_n[ty], a.al_cal ? a.al_rt / (100.0 * a.al_cal) : 0.0,
                               100.0 * a.al_d1late[ty] / a.al_n[ty], a.al_late[ty] / m, a.al_abs[ty] / m, a.al_done[ty][0] / m, a.al_done[ty][1] / m);
            }
            static const char * kname[20] = { "other", "post_mix_sa", "post_mix_sb", "post_mix(1)", "ctrl_blend_pf", "router2",
                                              "attn_prep_fq", "rw_prep", "rw_moe2", "gemv_wmma", "gemv_mlp", "gemv_multi",
                                              "attn_seg_nkv", "attn_combine", "xchg0", "xchg1", "rw_combine", "", "", "" };
            for (int d = 0; d < 2; ++d) {
                for (int ty = 0; ty < 2; ++ty) {
                    const double ns = a.kseg[d][ty];
                    if (ns <= 0) continue;
                    double td = 0, tg = 0;
                    for (int id = 0; id < 20; ++id) { td += a.kd[d][ty][id]; tg += a.kg[d][ty][id]; }
                    std::string line;
                    for (int id = 0; id < 20; ++id) {
                        if (a.kc[d][ty][id] <= 0) continue;
                        char buf[96];
                        snprintf(buf, sizeof(buf), " %s %.2fx %.1f+gap %.1f", kname[id], a.kc[d][ty][id] / ns,
                                 a.kd[d][ty][id] / (100.0 * ns), a.kg[d][ty][id] / (100.0 * ns));
                        line += buf;
                    }
                    LLAMA_LOG_WARN("IKF_KST T<=%d dev%d %s segment (us per segment, %.0f segments): kernels %.1f gaps %.1f |%s\n",
                                   kv.first, d, ty ? "moe" : "wo", ns, td / (100.0 * ns), tg / (100.0 * ns), line.c_str());
                }
            }
            if (a.nstep > 0)
                LLAMA_LOG_WARN("IKF_TP_XPH2 T<=%d step gap (last exchange -> next batch's first, ms/batch over %.0f): dev0 %.2f dev1 %.2f\n",
                               kv.first, a.nstep, a.step_ms[0] / a.nstep, a.step_ms[1] / a.nstep);
        }
    }

    // ---- IKF_TP=2 weight shards ----
    // A shard of tensor t: rows [r0, r0 + nr) of a row-major 2-D tensor (ne[1] rows of ne[0] values), or (kslice) the value
    // columns [k0, k0 + nk) of every row (ML8_FP8 rows of 32-value blocks: whole blocks only). Shadow tensors (owned by
    // `shadows`) carry the source metadata with the shard's ne / nb and data on the shard's device.
    ggml_tensor * tp2_shadow(const ggml_tensor * t, void * data, int64_t ne0, int64_t ne1) {
        auto sh = std::make_unique<ggml_tensor>(*t);
        sh->buffer = nullptr;
        sh->data = data;
        sh->ne[0] = ne0;
        sh->ne[1] = ne1;
        sh->nb[1] = ggml_row_size(t->type, ne0);
        sh->nb[2] = sh->nb[1] * ne1;
        sh->nb[3] = sh->nb[2] * sh->ne[2];
        ggml_tensor * o = sh.get();
        shadows.push_back(std::move(sh));
        return o;
    }
    // raw bytes of a device-0 tensor (before any repack), staged through the host
    bool tp2_read(const ggml_tensor * t, std::vector<uint8_t> & out) {
        out.resize(ggml_nbytes(t));
        if (ggml_backend_buffer_is_host(t->buffer)) { std::memcpy(out.data(), t->data, out.size()); return true; }
        return dev_enter(0) && api.memcpy(out.data(), t->data, out.size(), 1, arenas[0].st) == 0 && api.stream_sync(arenas[0].st) == 0;
    }
    // a host buffer onto device dv (new allocation)
    void * tp2_upload(int dv, const void * host, size_t n) {
        void * p = dalloc_on(dv, n);
        if (!p || !dev_enter(dv) || api.memcpy(p, host, n, 0, arenas[dv].st) != 0 || api.stream_sync(arenas[dv].st) != 0) return nullptr;
        return p;
    }
    struct Tp2Pair { ggml_tensor * t0 = nullptr, * t1 = nullptr; };
    std::map<const ggml_tensor *, Tp2Pair> tp2_memo;
    std::vector<ggml_tensor *> tp2_ml8_dev1;   // device-1 ML8 shards (raw bytes until tp2_build1 repacks them)
    // IKF_VR_DENSEBUF: t sits in the device-0 dense buffer ("<device>_DENSE"), so the cut must not keep a view into it
    static bool dense_buf(const ggml_tensor * t) { return t && t->buffer && llama_dense_buft(ggml_backend_buffer_get_type(t->buffer)); }
    // row split at the half: device 0 = rows [0, ne1/2) (a prefix view of the source, no copy), device 1 = the rest (copy).
    // Dense buffer tensors: device 0 gets its own exact-size copy of its half instead, so the buffer can be freed.
    bool tp2_rows(const ggml_tensor * t, Tp2Pair & r) {
        auto it = tp2_memo.find(t);
        if (it != tp2_memo.end()) { r = it->second; return true; }
        if (!t || t->ne[2] != 1 || t->ne[3] != 1 || t->ne[1] % 2 != 0) return false;
        const int64_t half = t->ne[1] / 2;
        const size_t rb = ggml_row_size(t->type, t->ne[0]);
        std::vector<uint8_t> raw;
        if (!tp2_read(t, raw)) return false;
        void * d1 = tp2_upload(1, raw.data() + (size_t) half * rb, (size_t) half * rb);
        if (!d1) return false;
        if (dense_buf(t)) {
            void * d0 = tp2_upload(0, raw.data(), (size_t) half * rb);
            if (!d0) return false;
            dense_new0_bytes += (size_t) half * rb;
            r.t0 = tp2_shadow(t, d0, t->ne[0], half);
        } else {
            r.t0 = tp2_shadow(t, t->data, t->ne[0], half);
        }
        r.t1 = tp2_shadow(t, d1, t->ne[0], half);
        if (t->type == GGML_TYPE_ML8_FP8) tp2_ml8_dev1.push_back(r.t1);
        tp2_memo[t] = r;
        return dev_enter(0);
    }
    // value-column split at the half (wo: its input is the heads' attention output): both shards are copies
    bool tp2_cols(const ggml_tensor * t, Tp2Pair & r) {
        auto it = tp2_memo.find(t);
        if (it != tp2_memo.end()) { r = it->second; return true; }
        if (!t || t->ne[2] != 1 || t->ne[3] != 1 || t->ne[0] % 64 != 0) return false;
        const int64_t K = t->ne[0], Kh = K / 2, R = t->ne[1];
        const size_t rb = ggml_row_size(t->type, K), hb = ggml_row_size(t->type, Kh);
        if (2 * hb != rb) return false;   // whole blocks on both sides
        std::vector<uint8_t> raw, h0((size_t) R * hb), h1((size_t) R * hb);
        if (!tp2_read(t, raw)) return false;
        for (int64_t i = 0; i < R; ++i) {
            std::memcpy(h0.data() + (size_t) i * hb, raw.data() + (size_t) i * rb, hb);
            std::memcpy(h1.data() + (size_t) i * hb, raw.data() + (size_t) i * rb + hb, hb);
        }
        void * d0 = tp2_upload(0, h0.data(), h0.size()), * d1 = tp2_upload(1, h1.data(), h1.size());
        if (!d0 || !d1) return false;
        if (dense_buf(t)) dense_new0_bytes += h0.size();   // copies already: the original (dense buffer) is freed by tp2_dense_release
        r.t0 = tp2_shadow(t, d0, Kh, R);
        r.t1 = tp2_shadow(t, d1, Kh, R);
        if (t->type == GGML_TYPE_ML8_FP8) tp2_ml8_dev1.push_back(r.t1);
        tp2_memo[t] = r;
        return dev_enter(0);
    }
    std::vector<Layer> tp2_L1;   // device-1 shard tensors of every slot (completed into wdev1.L by tp2_build1)

    // before the dense ML8 repack: cut the per-head shards; device 0's Layer table gets its shard tensors (the repack then
    // repacks them), device 1's are kept in tp2_L1 (repacked on device 1 by tp2_build1)
    bool tp2_cut() {
        tp2_L1.assign((size_t) n_slot, Layer());
        for (int il = 0; il < n_slot; ++il) {
            Layer & l = L[il];
            Layer & l1 = tp2_L1[(size_t) il];
            l1 = l;
            Tp2Pair r;
            auto rows = [&](Wt & w0, Wt & w1) {
                if (!w0.t) return true;
                if (!tp2_rows(w0.t, r)) return false;
                w0.t = r.t0; w1.t = r.t1;
                return true;
            };
            auto rows_t = [&](const ggml_tensor *& t0, const ggml_tensor *& t1) {
                if (!t0) return true;
                if (!tp2_rows(t0, r)) return false;
                t0 = r.t0; t1 = r.t1;
                return true;
            };
            if (!rows(l.wq, l1.wq) || !rows(l.wqkv_gate, l1.wqkv_gate) || !rows(l.attn_rel, l1.attn_rel) ||
                !rows(l.attn_sink_proj, l1.attn_sink_proj) || !rows(l.wk, l1.wk) || !rows(l.wv, l1.wv) ||
                !rows(l.attn_k_conv_proj, l1.attn_k_conv_proj) || !rows(l.attn_v_conv_proj, l1.attn_v_conv_proj) ||
                !rows_t(l.attn_q_clip, l1.attn_q_clip) || !rows_t(l.attn_rel_clip, l1.attn_rel_clip) ||
                !rows_t(l.attn_k_conv, l1.attn_k_conv) || !rows_t(l.attn_v_conv, l1.attn_v_conv)) {
                LLAMA_LOG_ERROR("%s: IKF_TP=2: row shard of visit slot %d failed\n", __func__, il);
                return false;
            }
            if (!tp2_cols(l.wo.t, r)) {
                LLAMA_LOG_ERROR("%s: IKF_TP=2: column shard of wo (visit slot %d) failed\n", __func__, il);
                return false;
            }
            l.wo.t = r.t0; l1.wo.t = r.t1;
        }
        return dev_enter(0);
    }

    // IKF_VR_DENSEBUF: frees the dense buffer ("<device>_DENSE") once nothing reads it. Runs after tp2_cut, the ML8 repacks
    // (they act on the shards) and tp2_build1. Every tensor of the buffer must have an engine copy (tp2_memo) and no engine
    // pointer may still point into it; otherwise the buffer is kept and the reason is logged. Returns true when freed.
    bool tp2_dense_release() {
        std::vector<const ggml_tensor *> dense;
        std::set<ggml_backend_buffer_t> bufs;
        for (const auto & nt : model->tensors_by_name) {
            if (dense_buf(nt.second)) {
                dense.push_back(nt.second);
                bufs.insert(nt.second->buffer);
            }
        }
        if (dense.empty()) return false;
        size_t n_nocopy = 0;
        for (const ggml_tensor * t : dense) {
            if (tp2_memo.find(t) == tp2_memo.end()) n_nocopy++;
        }
        size_t n_ptr = 0;   // engine pointers (the cut fields of every slot, both cards) still on a dense-buffer tensor
        auto chk = [&](const ggml_tensor * t) { if (dense_buf(t)) n_ptr++; };
        auto chkw = [&](const Wt & w) { chk(w.t); };
        for (int il = 0; il < n_slot; ++il) {
            for (const Layer * l : { &L[il], &tp2_L1[il] }) {
                chkw(l->wq); chkw(l->wk); chkw(l->wv); chkw(l->wo); chkw(l->wqkv_gate);
                chkw(l->attn_rel); chkw(l->attn_sink_proj); chkw(l->attn_k_conv_proj); chkw(l->attn_v_conv_proj);
                chk(l->attn_rel_clip); chk(l->attn_q_clip); chk(l->attn_k_conv); chk(l->attn_v_conv);
            }
        }
        if (n_nocopy || n_ptr) {
            LLAMA_LOG_WARN("IKF_MEM IKF_VR_DENSEBUF: dense buffer kept: %zu of %zu tensors without an engine copy, %zu engine pointers "
                           "still on it\n", n_nocopy, dense.size(), n_ptr);
            return false;
        }
        size_t freed = 0;
        for (ggml_backend_buffer_t b : bufs) freed += ggml_backend_buffer_get_size(b);
        if (!llama_model_release_tensor_buffer(*model, dense.front())) {
            LLAMA_LOG_WARN("IKF_MEM IKF_VR_DENSEBUF: dense buffer kept: release refused\n");
            return false;
        }
        dense_released = true;
        dense_freed_bytes = freed;
        LLAMA_LOG_WARN("IKF_MEM IKF_VR_DENSEBUF: device 0 freed %.1f MiB (%zu dense tensors); new device-0 copies %.1f MiB, "
                       "net %.1f MiB\n", freed / 1048576.0, dense.size(), dense_new0_bytes / 1048576.0,
                       ((double) freed - (double) dense_new0_bytes) / 1048576.0);
        return true;
    }

    // after the device-0 repack: device 1's Layer table (shards repacked on device 1, replicated tensors copied, F slices of
    // the experts, its own KV / conv / LUT / query state), its loop controllers, its scratch and the exchange buffers
    // IKF_MEM_LOG: free VRAM on device 0 (G113 bisect)
    void memck0(const char * tag) {
        if (!ikf_mem_log() || !api.mem_info) return;
        const int cur = api.rt_get_device ? api.rt_get_device() : -1;
        if (!dev_enter(0)) return;
        size_t fr = 0, tt = 0;
        api.mem_info(&fr, &tt);
        LLAMA_LOG_WARN("IKF_MEMCK %-28s free %.1f MiB (device 0)\n", tag, fr / 1048576.0);
        if (cur >= 0 && api.rt_set_device) api.rt_set_device(cur);
    }
    // IKF_KV_SPILL (B2, B3; tp2_build1, after the device-0 exchange slots): dev0 rows KS / VS of every device-1 full layer
    // (rows >= spill_c1, peer-visible), the Q / P words and the per-sub-chunk exchange buffers, and the check that dev0's
    // ml8_4 LUTs and rel_bias hold the bytes of dev1's (the dev0 partial reads dev0's copies).
    bool spill_build() {
        if (!dev_enter(0)) return false;
        size_t ks_total = 0;
        int nhm = 0, hdm = 0, nrm = 0;
        for (int il = 0; il < n_slot; ++il) {
            Layer & m = wdev1.L[(size_t) il];
            if (m.swa) continue;
            const Layer & l0 = L[(size_t) il];
            nhm = std::max(nhm, m.n_head);
            hdm = std::max(hdm, m.hd);
            nrm = std::max(nrm, m.n_rel);
            const size_t rb = kv_row_bytes(m);
            const size_t hb = (size_t) n_seq * (size_t) m.cap_hi * rb;
            void * ks = api.xdev_alloc_slot(hb), * vs = api.xdev_alloc_slot(hb);
            if (!ks || !vs) return false;
            allocs.push_back({ ks, false });
            allocs.push_back({ vs, false });
            ks_total += 2 * hb;
            m.kc_hi = (char *) ks - (size_t) spill_c1 * rb;   // biased: row seq * cap_hi + p lands at KS + (seq * cap_hi + p - C1) * rb
            m.vc_hi = (char *) vs - (size_t) spill_c1 * rb;
            if (l0.lutk && m.lutk) {
                const size_t nl = 16;
                std::vector<uint8_t> a(nl), b(nl);
                if (!dev_enter(0) || api.memcpy(a.data(), l0.lutk, nl, 1, arenas[0].st) != 0 ||
                    !dev_enter(1) || api.memcpy(b.data(), m.lutk, nl, 1, arenas[1].st) != 0 || a != b) {
                    LLAMA_LOG_ERROR("%s: IKF_KV_SPILL: K LUT of visit slot %d differs between the devices\n", __func__, il);
                    return false;
                }
            }
            if (m.attn_rel_bias && l0.attn_rel_bias) {
                const size_t nb = ggml_nbytes(l0.attn_rel_bias);
                std::vector<char> a(nb), b(nb);
                if (!dev_enter(0) || api.memcpy(a.data(), l0.attn_rel_bias->data, nb, 1, arenas[0].st) != 0 ||
                    !dev_enter(1) || api.memcpy(b.data(), m.attn_rel_bias->data, nb, 1, arenas[1].st) != 0 || a != b) {
                    LLAMA_LOG_ERROR("%s: IKF_KV_SPILL: rel_bias of visit slot %d differs between the devices\n", __func__, il);
                    return false;
                }
            }
        }
        if (!dev_enter(0)) return false;
        if (nhm == 0) return true;
        auto al256 = [](size_t x) { return (x + 255) & ~(size_t) 255; };
        const size_t qb = al256((size_t) chunk * nhm * hdm * sizeof(float));
        const size_t rbb = al256((size_t) chunk * nhm * nrm * sizeof(float));
        const size_t pmb = al256((size_t) chunk * nhm * 2 * sizeof(float));
        const size_t fb = 128 * sizeof(unsigned);
        for (int c = 0; c < 2; ++c) {
            sp_qs[c] = api.xdev_alloc_slot(qb);
            sp_rs[c] = api.xdev_alloc_slot(rbb);
            sp_pa[c] = api.xdev_alloc_slot(qb);
            sp_pm[c] = api.xdev_alloc_slot(pmb);
            sp_qf[c] = (unsigned *) api.xdev_alloc_slot(fb);
            sp_pf[c] = (unsigned *) api.xdev_alloc_slot(fb);
            if (!sp_qs[c] || !sp_rs[c] || !sp_pa[c] || !sp_pm[c] || !sp_qf[c] || !sp_pf[c]) return false;
            allocs.push_back({ sp_qs[c], false });
            allocs.push_back({ sp_rs[c], false });
            allocs.push_back({ sp_pa[c], false });
            allocs.push_back({ sp_pm[c], false });
            allocs.push_back({ sp_qf[c], false });
            allocs.push_back({ sp_pf[c], false });
            if (api.memset(sp_qf[c], 0, fb, arenas[0].st) != 0 || api.memset(sp_pf[c], 0, fb, arenas[0].st) != 0 ||
                api.stream_sync(arenas[0].st) != 0) {
                return false;
            }
        }
        const double MiB = 1024.0 * 1024.0;
        LLAMA_LOG_WARN("%s: IKF_KV_SPILL: C1 %d rows per sequence on device 1, %d rows on device 0; device 1 KV saved %.1f MiB "
                       "(device 0 KS/VS), exchange %.2f MiB per device 0\n", __func__, spill_c1, n_ctx - spill_c1,
                       ks_total / MiB, (2.0 * (qb + rbb + qb + pmb) + 4.0 * fb) / MiB);
        return true;
    }

    bool tp2_build1() {
        memck0("tp2_build1 start");
        // the device-1 ML8 shards: repacked in place on device 1
        if (!tp2_ml8_dev1.empty()) {
            size_t mx = 0;
            for (const ggml_tensor * t : tp2_ml8_dev1) mx = std::max(mx, ggml_nbytes(t));
            if (!dev_enter(1)) return false;
            void * tmp = api.rt_malloc(mx);
            if (!tmp) return false;
            bool ok = true;
            for (const ggml_tensor * t : tp2_ml8_dev1) {
                ok = ok && api.ml8_repack(t->data, (int) t->ne[1], (int) t->ne[0], tmp, arenas[1].st);
            }
            ok = ok && api.stream_sync(arenas[1].st) == 0;
            api.rt_free(tmp);
            if (!ok || !dev_enter(0)) return false;
        }
        memck0("after dev1 ML8 repack");
        // device-0 expert slices (tp_build: F0 on device 0, F - F0 on device 1, NVFP4 layers only)
        xs_ord0 = arenas[0].ord;
        xs_ord1 = arenas[1].ord;
        // IKF_TP2_MOE=0 (debug): experts stay whole on device 0 for every layer (device 1 contributes zeros)
        static const bool moe_split = [] { const char * e = std::getenv("IKF_TP2_MOE"); return !e || std::atoi(e) != 0; }();
        if (!tp_build(moe_split)) return false;
        tp2_split.assign((size_t) n_slot, 0);
        std::map<const ggml_tensor *, ggml_tensor *> memo;
        std::set<const ggml_tensor *> model_tensors;
        for (const auto & nt : model->tensors_by_name) model_tensors.insert(nt.second);
        bool ok = true;
        size_t bytes = 0;
        auto sh = [&](const ggml_tensor * t) -> ggml_tensor * {
            ggml_tensor * o = nullptr;
            ok = dev1_shadow(t, o, memo, bytes, model_tensors.count(t) > 0) && ok;
            return o;
        };
        auto slice = [&](const ggml_tensor * t, void * data, size_t stride, int rows) {
            auto x = std::make_unique<ggml_tensor>(*t);
            x->buffer = nullptr;
            x->data = data;
            x->ne[1] = rows;
            x->nb[2] = stride;
            x->nb[3] = stride * (size_t) x->ne[2];
            ggml_tensor * o = x.get();
            shadows.push_back(std::move(x));
            return o;
        };
        wdev1 = DevWeights();
        DevWeights & w = wdev1;
        w.L.assign((size_t) n_slot, Layer());
        const bool ml8kv = kv_fmt == IKF_KV_ML8_4;
        for (int il = 0; il < n_slot; ++il) {
            Layer & l0 = L[il];
            Layer & l = w.L[il];
            l = tp2_L1[(size_t) il];   // metadata + device-1 shards (wq, wk, wv, wo, gate, rel, sink, conv proj, clips, k/v conv)
            l.gate_inp.t      = sh(l0.gate_inp.t);
            l.attn_rel_bias   = sh(l0.attn_rel_bias);
            l.attn_post_conv  = sh(l0.attn_post_conv);
            l.ffn_post_conv   = sh(l0.ffn_post_conv);
            l.attn_norm       = sh(l0.attn_norm);
            l.attn_q_inp_norm = sh(l0.attn_q_inp_norm);
            l.attn_k_inp_norm = sh(l0.attn_k_inp_norm);
            l.attn_v_inp_norm = sh(l0.attn_v_inp_norm);
            l.attn_res_query  = sh(l0.attn_res_query);
            l.ffn_res_query   = sh(l0.ffn_res_query);
            l.ffn_norm        = sh(l0.ffn_norm);
            l.exp_bias        = sh(l0.exp_bias);
            if (!ok) return false;
            // experts: F slices (split layers); unsplit layers run on device 0 only (device 1 has no expert weights)
            if (tp_F0[il] > 0) {
                const int F0 = tp_F0[il], F1 = l0.F - F0;
                const ggml_tensor * gu = l0.gu, * dn = l0.dn;
                l0.gu = slice(gu, tp_gb0[il], tp_gs0[il], 2 * F0);
                l0.dn = slice(dn, tp_db0[il], tp_ds0[il], (int) dn->ne[1]);
                l.gu  = slice(gu, tp_gb1[il], tp_gs1[il], 2 * F1);
                l.dn  = slice(dn, tp_db1[il], tp_ds1[il], (int) dn->ne[1]);
                l0.F = F0;
                l.F = F1;
                tp2_split[(size_t) il] = 1;
            } else {
                l.gu = nullptr;
                l.dn = nullptr;
            }
            // per-slot state on device 1 (IKF_KV_SPILL: full layers keep the first spill_c1 rows; the rest is on device 0)
            if (spill_c1 > 0 && !l.swa) {
                l.cap = spill_c1;
                l.cap_hi = n_ctx - spill_c1;
            }
            const size_t kvb = (size_t) n_seq * l.cap * kv_row_bytes(l);
            l.kc = dalloc_on(1, kvb);
            l.vc = dalloc_on(1, kvb);
            l.conv = conv_seq_ptr(1, 0) + (size_t) il * conv_elems;
            if (!l.kc || !l.vc) return false;
            if (l.swa && swa_stage_on) {   // IKF_VR_SWASTAGE: device 1's staging ring of this SWA visit (the copy of dev0's is replaced)
                l.cap_st = n_swa + chunk;
                const size_t sb = (size_t) l.cap_st * kv_row_bytes(l);
                l.stg_k = dalloc_on(1, sb);
                l.stg_v = dalloc_on(1, sb);
                if (!l.stg_k || !l.stg_v) return false;
            }
            if (ml8kv) {
                if (!dev_enter(1)) return false;
                l.lutk = api.kv_lut(il, 0);
                l.lutv = api.kv_lut(il, 1);
                if (!l.lutk || !l.lutv) return false;
            }
            if (l0.qq) {
                std::vector<float> q3((size_t) 3 * D);
                if (!dev_enter(0) || api.memcpy(q3.data(), l0.qq, q3.size() * sizeof(float), 1, arenas[0].st) != 0 ||
                    api.stream_sync(arenas[0].st) != 0) {
                    return false;
                }
                l.qq = (float *) tp2_upload(1, q3.data(), q3.size() * sizeof(float));
                if (!l.qq) return false;
            }
        }
        memck0("after tp_build + layer mirrors");
        // loop controllers (repacked on device 0 already: their bytes are copied as they are)
        w.loops.assign((size_t) len, loop_layer());
        for (int c = 0; c < len; ++c) {
            const loop_layer & lp = loops[(size_t) c];
            loop_layer & d = w.loops[(size_t) c];
            d.msg_query = sh(lp.msg_query);
            for (int j = 0; j < (int) (sizeof(d.ctrl_down) / sizeof(d.ctrl_down[0])); ++j) {
                d.ctrl_down[j]   = sh(lp.ctrl_down[j]);
                d.ctrl_gain[j]   = sh(lp.ctrl_gain[j]);
                d.ctrl_forget[j] = sh(lp.ctrl_forget[j]);
            }
        }
        if (!ok) return false;
        memck0("after loop controllers");
        // scratch and exchange buffers
        if (!alloc_scratch_on(1, scr[1])) return false;
        scr[0] = dev0_scratch();
        memck0("after dev1 scratch");
        tp2_units = api.tp_xchg_units(chunk, D);
        if (!tp2_units) return false;
        const size_t slot_bytes = tp2_units * 16u;
        size_t all = (size_t) 2 * n_slot * slot_bytes;
        {
            static const int xr_env = [] { const char * e = std::getenv("IKF_TP2_XRING"); return e ? std::atoi(e) : 4; }();
            const int sm = [] { const char * e = std::getenv("IKF_TP_STREAM"); return e ? std::atoi(e) : 0; }();
            const int pmin = pp_min();
            if (xr_env >= 2 && pmin > 0 && sm == 0 && pmin < chunk) {
                x_ring = xr_env;
                // IKF_VR_XROWS (default OFF, =1 on): region A holds 32-row slots only (decode / verify T <= 32); prefill chunks
                // with 32 < T <= pmin take a region B ring slot, the same plain-exchange path as T > pmin.
                // Off by default (2026-11-27): the plain exchange's wire seq is the step only (no exchange salt, ik-xdev.cu
                // ikf_tp_xchg*_pk_kernel / tp_recv), while the ping-pong path writes step + e into the same ring slots. A plain
                // 33..pmin-row chunk right after a ping-pong chunk then accepts a slot's stale unit whose salted seq equals its
                // unsalted one (and exchanges e, e + ring of one plain chunk share a slot and a seq), so the receiver decodes
                // the wrong exchange: nondeterministic prefill state (llama-ikf-restore-test --mixed / --G 0, 4096 + 192 rows:
                // seq-0 logits differ by up to ~14 between identical runs). Region A sized for pmin rows keeps every plain
                // exchange on its own unsalted slot (+~200 MiB device 0 at 96 exchanges).
                static const bool vr_xrows = [] { const char * e = std::getenv("IKF_VR_XROWS"); return e && std::atoi(e) != 0; }();
                x_rows_a = vr_xrows ? 32 : std::max(pmin, IKF_MS_T);
                x_units_a = api.tp_xchg_units(x_rows_a, D);
                x_units_b = tp2_units;
                x_bytes_a = (size_t) 2 * n_slot * x_units_a * 16u;
                if (vr_xrows && ikf_mem_log()) {
                    const size_t old_a = (size_t) 2 * n_slot * api.tp_xchg_units(std::max(pmin, IKF_MS_T), D) * 16u;
                    LLAMA_LOG_WARN("IKF_MEM IKF_VR_XROWS: device-0 region A %d rows, %.1f MiB saved\n", x_rows_a,
                                   ((double) old_a - (double) x_bytes_a) / (1024.0 * 1024.0));
                }
                all = x_bytes_a + (size_t) x_ring * x_units_b * 16u;
                // IKF_TP2_XRING_PAD=1 (measurement): ring offsets in the old full-size allocation
                if (const char * pe = std::getenv("IKF_TP2_XRING_PAD"); pe && std::atoi(pe) == 1) all = (size_t) 2 * n_slot * slot_bytes;
                LLAMA_LOG_WARN("%s: IKF_TP2_XRING: device-0 exchange slots %zu MiB each (%d x %d-row slots + %d-slot ring; was %zu MiB)\n",
                               __func__, all >> 20, 2 * n_slot, x_rows_a, x_ring, ((size_t) 2 * n_slot * slot_bytes) >> 20);
            }
        }
        tp2_xall = all;
        tp2_S0 = api.xdev_alloc_slot(all);
        tp2_M1 = api.xdev_alloc_slot(all);
        if (!tp2_S0 || !tp2_M1) return false;
        allocs.push_back({ tp2_S0, false });
        allocs.push_back({ tp2_M1, false });
        memck0("after S0 / M1");
        if (spill_c1 > 0 && !spill_build()) return false;
        tp2_S1 = dalloc_on(1, slot_bytes);
        tp2_R0 = dalloc_on(1, slot_bytes);
        for (int dv = 0; dv < 2; ++dv) {
            tp2_dA[dv] = (float *) dalloc_on(dv, (size_t) chunk * D * sizeof(float));
            tp2_dB[dv] = (float *) dalloc_on(dv, (size_t) chunk * D * sizeof(float));
            tp2_base[dv] = (unsigned *) dalloc_on(dv, 64);
            tp2_err[dv] = (unsigned *) dalloc_on(dv, 64);
            if (!tp2_dA[dv] || !tp2_dB[dv] || !tp2_base[dv] || !tp2_err[dv] || !dev_enter(dv) ||
                api.memset(tp2_base[dv], 0, 64, arenas[dv].st) != 0 || api.memset(tp2_err[dv], 0, 64, arenas[dv].st) != 0 ||
                api.stream_sync(arenas[dv].st) != 0) {
                return false;
            }
        }
        if (!tp2_S1 || !tp2_R0) return false;
        tp2_ring = (unsigned *) api.rt_host_malloc(64 * sizeof(unsigned));
        tp2_errh = (unsigned *) api.rt_host_malloc(4 * sizeof(unsigned));
        if (!tp2_ring || !tp2_errh) return false;
        allocs.push_back({ tp2_ring, true });
        allocs.push_back({ tp2_errh, true });
        if (const char * e = std::getenv("IKF_TP_XBLK")) tp2_nblk = std::min(std::max(std::atoi(e), 1), 64);
        if (const char * e = std::getenv("IKF_TP_XPH"); e && std::atoi(e) == 1) {
            for (int dv = 0; dv < 2; ++dv) {
                tp2_xph[dv] = (unsigned long long *) dalloc_on(dv, (size_t) 2 * n_slot * 8 * sizeof(unsigned long long));
                if (!tp2_xph[dv]) return false;
            }
            if (const char * ke = std::getenv("IKF_KST"); ke && std::atoi(ke) == 1) {   // per-kernel stamps (ik-kstamp.cuh)
                bool all = true;
                for (int i = 0; i < 6; ++i) all = all && api.kst_set[i];
                for (int dv = 0; all && dv < 2; ++dv) {
                    tp2_kst[dv] = dalloc_on(dv, KST_BYTES);
                    if (!tp2_kst[dv] || !dev_enter(dv) || api.memset(tp2_kst[dv], 0, KST_BYTES, arenas[dv].st) != 0 ||
                        api.stream_sync(arenas[dv].st) != 0) { all = false; break; }
                    for (int i = 0; i < 6; ++i) all = all && api.kst_set[i](tp2_kst[dv]) == 0;
                    tp2_kst_h[dv].resize(KST_BYTES);
                }
                if (!dev_enter(0)) return false;
                if (!all) { tp2_kst[0] = tp2_kst[1] = nullptr; LLAMA_LOG_WARN("%s: IKF_KST: setters missing, off\n", __func__); }
                else LLAMA_LOG_WARN("%s: IKF_KST: per-kernel stamps on (both devices)\n", __func__);
            }
            if (api.tp_clk_src && api.tp_clk_probe && api.xdev_alloc_slot) {   // clock alignment (optional)
                tp2_clk0 = api.xdev_alloc_slot(256);
                tp2_clk1 = (long long *) dalloc_on(1, 4 * sizeof(long long));
                tp2_clk_h = (long long *) api.rt_host_malloc(4 * sizeof(long long));
                if (tp2_clk0) allocs.push_back({ tp2_clk0, false });
                if (!tp2_clk0 || !tp2_clk1 || !tp2_clk_h) { tp2_clk0 = nullptr; tp2_clk1 = nullptr; tp2_clk_h = nullptr; }
            }
        }
        memck0("after dA / dB / kst");
        // device 1 embeds the step's tokens itself (host embedding: the gathered rows are uploaded to both cards)
        if (!emb_host || emb_dev || !api.tp_seq_bump) {
            LLAMA_LOG_ERROR("%s: IKF_TP=2 needs the host token embedding (gathered rows) and ikf_tp_seq_bump\n", __func__);
            return false;
        }
        tp2_emb1 = (uint16_t *) dalloc_on(1, (size_t) chunk * D * sizeof(uint16_t));
        {
            std::vector<int32_t> io((size_t) chunk);
            for (int t = 0; t < chunk; ++t) io[(size_t) t] = t;
            tp2_iota1 = (int32_t *) tp2_upload(1, io.data(), io.size() * sizeof(int32_t));
        }
        tp2_toknorm1 = sh(model->tok_norm);
        tp2_onorm1 = sh(model->output_norm);
        tp2_ores1 = sh(model->output_res_query);
        if (!tp2_emb1 || !tp2_iota1 || !tp2_toknorm1 || !ok) return false;
        tp2_graph = [] { const char * e = std::getenv("IKF_TP2_GRAPH"); return !e || std::atoi(e) != 0; }();
        tp2_stream_mode = [] { const char * e = std::getenv("IKF_TP_STREAM"); return e ? std::atoi(e) : 0; }();
        tp2_stream = (tp2_stream_mode == 1 || tp2_stream_mode == 2 || tp2_stream_mode == 3) && api.moe_tp_stream && api.tp_recv &&
                     (tp2_stream_mode != 2 || api.tp_push_agent);
        if (tp2_stream && tp2_stream_mode == 2) {
            tp2_S1all = (char *) dalloc_on(1, (size_t) 2 * n_slot * tp2_units * 16u);
            if (!tp2_S1all || !dev_enter(1)) return false;
            tp2_side1 = api.stream_create();
            tp2_evf1 = api.ev_new();
            tp2_evj1 = api.ev_new();
            if (!tp2_side1 || !tp2_evf1 || !tp2_evj1 || !dev_enter(0)) return false;
        }
        int nsplit = 0;
        for (char c : tp2_split) nsplit += c;
        LLAMA_LOG_WARN("%s: IKF_TP=2: shared-residual tensor parallel on devices %d + %d: heads %d + %d, kv heads %d + %d per card, "
                       "%d of %d visit slots with F-split experts, exchange %zu KiB per slot, %d blocks\n", __func__,
                       arenas[0].ord, arenas[1].ord, L[0].n_head, w.L[0].n_head, L[0].n_head_kv, w.L[0].n_head_kv, nsplit,
                       n_slot, slot_bytes >> 10, tp2_nblk);
        LLAMA_LOG_WARN("%s: IKF_TP=2: device-0 expert slices written in place (%zu MiB of the original expert memory now unused; "
                       "no separate allocation)\n", __func__, tp2_inplace_bytes >> 20);
        // IKF_VR_PPSHARE: a batch above ppshare_rows rows only runs on the ping-pong path when the copy-engine transfer is up
        // (run_visits_tp2 falls back to run_visits otherwise); refuse here rather than fail a prompt later
        if (vr_ppshare && x_ring && !pp_dma_setup()) {
            LLAMA_LOG_ERROR("%s: IKF_VR_PPSHARE: ping-pong prefill cannot be guaranteed (copy-engine transfer unavailable with the "
                            "exchange ring); unset IKF_VR_PPSHARE or fix IKF_TP2_PP_DMA\n", __func__);
            return false;
        }
        return dev_enter(0);
    }

    // streamed MoE exchange of the current visit: request for the next MoE launch (this card's units, device 1's push target)
    bool tp2_stream_arm(int T) {
        const unsigned e = 2u * (unsigned) cur_visit + 1u;
        tp2_last_e = e;
        const size_t off = xoff(e, T);
        if (view == 1 && tp2_stream_mode == 2) {
            // the MoE writes local units (agent fence); the push agent on the side stream forwards them to device 0
            void * units = tp2_S1all + off;
            if (!api.moe_tp_stream(units, nullptr, tp2_base[1], e, 1u)) return false;
            const unsigned nu = (unsigned) ((size_t) T * (D / 192) * 25);
            if (tp2_side_cap) { tp2_side_rec.push_back({ units, (char *) tp2_M1 + off, nu, e }); return true; }
            return api.ev_record(tp2_evf1, st) && api.ev_wait(tp2_evf1, tp2_side1) &&
                   api.tp_push_agent(units, (char *) tp2_M1 + off, nu, tp2_base[1], e, tp2_err[1], 2, tp2_side1) == 0;
        }
        void * units = view == 0 ? (void *) ((char *) tp2_S0 + off) : tp2_S1;
        void * push = view == 0 ? nullptr : (void *) ((char *) tp2_M1 + off);
        return api.moe_tp_stream(units, push, tp2_base[view], e, 0u);
    }
    // receive side of the streamed MoE exchange: out (T x D) = dec(p0) + dec(p1)
    bool tp2_recv(float * out, int T) {
        const unsigned e = 2u * (unsigned) cur_visit + 1u;
        tp2_last_e = e;
        const size_t off = xoff(e, T);
        char * s0 = (char *) tp2_S0 + off, * m1 = (char *) tp2_M1 + off;
        const int r = view == 0
            ? api.tp_recv(0, s0, m1, nullptr, out, T, D, tp2_base[0], e, tp2_err[0], tp2_nblk, tp2_xph[0], st)
            : api.tp_recv(1, tp2_stream_mode == 2 ? (void *) (tp2_S1all + off) : tp2_S1, s0, tp2_R0, out, T, D, tp2_base[1], e,
                          tp2_err[1], tp2_nblk, tp2_xph[1], st);
        if (r != 0) LLAMA_LOG_ERROR("%s: IKF_TP=2 receive launch failed (visit %d, view %d)\n", __func__, cur_visit, view);
        return r == 0;
    }
    // ---- IKF_TP2_PP=1 (prefill overlap; IKF_TP2_PF=1 ml8_4 wire, eager prefill chunks of T >= pp_min rows): each card runs
    // the chunk as two sub-chunks (rows [0, Ta), [Ta, T)) interleaved at the exchanges, so one sub-chunk's link transfer
    // runs while the other computes. Each sub-chunk is a coroutine (ucontext, same host thread: the HIP device, rocBLAS
    // handles and the thread_local MoE state are shared) running run_visits on a row-offset view of the scratch (every
    // row-shaped buffer offset by its multiplicity x Ta rows; one stream, so the shared workspaces hold nothing across a
    // switch). An exchange enqueues the encode (+ device 1's transfer on its side stream), switches to the other
    // sub-chunk, and on return enqueues the decode. Sub-chunk A runs each layer's ops before B (KV, conv state: causal).
    struct PpCtx {
        Scratch sc; int T = 0, r0 = 0; bool done = false; float * cur = nullptr;
        int nb = 0, cur_visit = -1; pend_pc pend; ucontext_t uc; std::vector<char> stack;
    };
    bool pp_on = false;            // inside a sub-chunk coroutine
    const float * pp_fold_dn = nullptr;   // IKF_TP2_PP_FOLD (default 1): the running sub-chunk's MoE slot outputs, combined by
    int pp_fold_k = 0;                    // the MoE exchange's encode (no ikf_moe_combine launch)
    bool pp_ran = false;           // the current batch ran split (pp_stamp_take after the step)
    int pp_cur = 0;                // running sub-chunk
    // IKF_VR_PPSHARE (default off, decided by ppshare_decide in create): the stage temporaries that no yield keeps live are
    // shared by both halves at row offset 0 and sized for ppshare_rows = (chunk + 1) / 2 rows (see pp_view)
    bool vr_ppshare = false;
    int ppshare_rows = 0;
    PpCtx pp_ctx[4];               // [view * 2 + sub]: dev0 A, dev0 B, dev1 A, dev1 B
    // IKF_TP2_PP_IL (default 1): one scheduler runs both cards' sub-chunks interleaved (device 1's part only prepares its
    // coroutines; device 0's part runs all four), so the host enqueues both cards' work from the start of the chunk.
    // G73: enqueueing all of device 1's chunk first left device 0 ~73 ms behind per 4096-row chunk (device 1 waited 15.5 ms per
    // 1024 rows for device 0's halves).
    bool pp_il_pending = false;    // device 1's coroutines are prepared and waiting for device 0's run
    Scratch pp_base[2];            // per view: the view's own scratch members
    float * pp_nm[2][4] = {};      // per view: N1 N2 M1 M2 of the call
    ucontext_t pp_main;
    void * pp_side1 = nullptr;     // device 1: transfer stream
    void * pp_ev[2][2] = {};       // device 1: [sub][0 = encoded, 1 = transferred]
    int pp_xblk = 8;               // transfer blocks (IKF_TP2_PP_XBLK)
    // IKF_TP2_PP_DMA (default 1): the transfer runs on device 1's copy engines (ik-xdma.cu; measured G49: the shader
    // transfer stalls device 1's own kernels 13-20x while it runs). Device 1 executes both copies (device 0 never initiates
    // peer traffic); each copy waits on a ROCr signal released by a one-thread kernel after the producer's encode.
    // Device-1 send / receive buffers are per exchange ([2 n_slot] slots of chunk rows, fine-grained: the receiver polls).
    int pp_dma = -1;               // -1: not decided, 0: shader transfer, 1: copy engines
    char * pp_S1f = nullptr, * pp_R0f = nullptr;
    size_t pp_slot = 0;            // bytes of one exchange slot (ml8_4: 128 B per job, chunk rows)
    int pp_ring = 0;               // G106 IKF_TP2_PP_RING (default 4): device-1 slots reused round robin (0: one per exchange)
    int pp_nsig = 0;               // signals per kind: 2 n_slot exchanges x 2 sub-chunks
    double pp_dma_freq = 0;        // IKF_TP2_PP_STAMP: copy profiling on (HSA timestamp ticks per second)
    struct PpCopyAcc { double n = 0, push_us = 0, pull_us = 0, push_busy = 0, pull_busy = 0, span = 0, idle_push = 0, idle_pull = 0,
                       overlap = 0, rows = 0, bytes = 0; } pp_cacc;
    bool pp_dma_setup() {
        if (pp_dma >= 0) return pp_dma == 1;
        pp_dma = 0;
        static const bool want = [] { const char * e = std::getenv("IKF_TP2_PP_DMA"); return !e || std::atoi(e) != 0; }();
        if (!want) return false;
        if (!api.dma_init || !api.dma_pool || !api.dma_reset || !api.dma_release || !api.dma_copy || !api.dma_alloc_fine) {
            LLAMA_LOG_WARN("%s: IKF_TP2_PP_DMA: copy-engine functions missing, shader transfer\n", __func__);
            return false;
        }
        const int r = api.dma_init();
        pp_nsig = 2 * n_slot * 2;
        pp_slot = (size_t) chunk * (size_t) (D / 192) * 128u;
        // G106: a ring of pp_ring slots instead of one per exchange (2 n_slot): exchange e + R reuses slot e only after its
        // copy and decode are complete (causal chain through the other card's decode), the salted seq rejects stale units
        static const int ring_env = [] { const char * e = std::getenv("IKF_TP2_PP_RING"); return e ? std::atoi(e) : 4; }();
        pp_ring = (ring_env >= 2 && ring_env < 2 * n_slot && 2 * n_slot <= 128) ? ring_env : 0;
        const size_t all = pp_slot * (size_t) (pp_ring > 0 ? pp_ring : 2 * n_slot);
        if (r != 0 || api.dma_pool(4 * pp_nsig) < 4 * pp_nsig ||
            !(pp_S1f = (char *) api.dma_alloc_fine(1, all)) || !(pp_R0f = (char *) api.dma_alloc_fine(1, all)) || !dev_enter(view)) {
            LLAMA_LOG_WARN("%s: IKF_TP2_PP_DMA: setup failed (init %d), shader transfer\n", __func__, r);
            dev_enter(view);
            return false;
        }
        pp_dma = 1;
        static const bool stamp = [] { const char * e = std::getenv("IKF_TP2_PP_STAMP"); return e && std::atoi(e) == 1; }();
        if (stamp && api.dma_prof) { unsigned long long f = 0; if (api.dma_prof(1, &f) == 0) pp_dma_freq = (double) f; }
        LLAMA_LOG_WARN("%s: IKF_TP2_PP_DMA: device-1 copy engines, %d signals, 2 x %.0f MiB fine-grained device-1 slots\n", __func__,
                       4 * pp_nsig, all / 1048576.0);
        return true;
    }
    // IKF_TP2_PP_STAMP=1 (measurement, unprofiled): per device [2 n_slot][2 sub][8] wall-clock stamps of the split exchange
    // kernels (ik-xdev.cu ikf_tp_pp_enc), summed per batch by pp_stamp_take and printed every 10 prefill batches
    unsigned long long * pp_xs[2] = {};
    // host: enqueue ms of device 1's part / device 0's part (body) of eager TP2 prefill batches, wall ms enqueue start ->
    // after the step's sync (error-word read), rows; printed every 10 such batches with IKF_TP2_HOSTT=1 or the stamps
    double pp_host[2] = {}, pp_host_wall = 0, pp_host_rows = 0, pp_host_n = 0, pp_host_prep = 0, pp_host_outside = 0;
    std::chrono::steady_clock::time_point pp_host_entry{}, pp_host_last_done{};
    std::chrono::steady_clock::time_point pp_host_t0{};
    bool pp_host_have = false;
    void pp_host_take(int T) {
        if (!pp_host_have) return;
        pp_host_have = false;
        pp_host_last_done = std::chrono::steady_clock::now();
        pp_host_wall += std::chrono::duration<double, std::milli>(pp_host_last_done - pp_host_t0).count();
        pp_host_rows += T; pp_host_n += 1;
        static const bool on = [] { const char * a = std::getenv("IKF_TP2_HOSTT"), * b = std::getenv("IKF_TP2_PP_STAMP");
                                    return (a && std::atoi(a) == 1) || (b && std::atoi(b) == 1); }();
        if (on && (long) pp_host_n % 10 == 0) {
            const double k = 1024.0 / pp_host_rows;
            LLAMA_LOG_WARN("IKF_TP2_HOSTT %.0f batches, ms per 1024 rows: host enqueue dev1 %.1f dev0 %.1f (sum %.1f) | wall enqueue -> synced %.1f | "
                           "engine prep before enqueue %.1f | outside the engine between batches %.1f\n",
                           pp_host_n, pp_host[0] * k, pp_host[1] * k, (pp_host[0] + pp_host[1]) * k, pp_host_wall * k, pp_host_prep * k,
                           pp_host_outside * k);
        }
    }
    std::vector<unsigned long long> pp_xs_h[2];
    struct PpAcc { double rows = 0, batches = 0, seg[2] = {}, enc[2] = {}, dec[2] = {}, dwait[2] = {}, gap[2] = {}, xfer = 0, push = 0,
                   span[2] = {}, xstart = 0; std::vector<double> gaps[2]; } pp_acc;
    void pp_stamp_take(int T) {
        const size_t n = (size_t) 2 * n_slot * 2 * 8;
        for (int d = 0; d < 2; ++d) {
            pp_xs_h[d].resize(n);
            if (!dev_enter(d) || api.memcpy(pp_xs_h[d].data(), pp_xs[d], n * sizeof(unsigned long long), 1, arenas[d].st) != 0 ||
                api.stream_sync(arenas[d].st) != 0) { dev_enter(view); return; }
        }
        dev_enter(view);
        const int ne = 2 * n_slot;
        PpAcc & a = pp_acc;
        a.rows += T; a.batches += 1;
        auto at = [&](int d, int e, int c, int p) -> double { return (double) pp_xs_h[d][((size_t) e * 2 + c) * 8 + p] / 100.0; };   // us
        for (int d = 0; d < 2; ++d) {
            for (int e = 0; e < ne; ++e) {
                for (int c = 0; c < 2; ++c) {
                    a.enc[d] += at(d, e, c, 1) - at(d, e, c, 0);
                    a.dec[d] += at(d, e, c, 4) - at(d, e, c, 2);
                    a.dwait[d] += at(d, e, c, 3) - at(d, e, c, 2);
                    if (e > 0) a.seg[d] += at(d, e, c, 0) - at(d, e - 1, c, 4);   // the sub-chunk's work between its decode and next encode
                    // stream gap before the decode: after enc(1, e) for sub 0, after enc(0, e + 1) for sub 1 (device 1: the transfer event)
                    double gv = -1.0;
                    if (c == 0) gv = at(d, e, 0, 2) - at(d, e, 1, 1);
                    else if (e + 1 < ne) gv = at(d, e, 1, 2) - at(d, e + 1, 0, 1);
                    if (gv >= 0.0) { a.gap[d] += gv; a.gaps[d].push_back(gv); }
                    if (d == 1) { a.xfer += at(1, e, c, 7) - at(1, e, c, 5); a.push += at(1, e, c, 6) - at(1, e, c, 5);
                                  a.xstart += at(1, e, c, 5) - at(1, e, c, 1); }
                }
            }
            a.span[d] += at(d, ne - 1, 1, 4) - at(d, 0, 0, 0);
        }
        if (pp_dma == 1 && pp_dma_freq > 0 && api.dma_copy_time) {   // SDMA copy timestamps of this batch
            std::vector<std::pair<double, double>> cp[2];   // [0] push, [1] pull: (start, end) us
            for (int e = 0; e < ne; ++e) for (int c = 0; c < 2; ++c) {
                const int ix = e * 2 + c;
                for (int w = 0; w < 2; ++w) {
                    unsigned long long s0 = 0, s1 = 0;
                    if (api.dma_copy_time((2 + w) * pp_nsig + ix, &s0, &s1) == 0 && s1 > s0)
                        cp[w].push_back({ s0 * 1e6 / pp_dma_freq, s1 * 1e6 / pp_dma_freq });
                }
            }
            PpCopyAcc & q = pp_cacc;
            double t0 = 1e300, t1 = 0;
            for (int w = 0; w < 2; ++w) {
                auto & v = cp[w];
                std::sort(v.begin(), v.end());
                double busy = 0, idle = 0;
                for (size_t i = 0; i < v.size(); ++i) {
                    busy += v[i].second - v[i].first;
                    if (i) idle += std::max(0.0, v[i].first - v[i - 1].second);
                    t0 = std::min(t0, v[i].first); t1 = std::max(t1, v[i].second);
                }
                (w ? q.pull_busy : q.push_busy) += busy;
                (w ? q.idle_pull : q.idle_push) += idle;
                q.n += (double) v.size() / 2.0;
            }
            // time both engines are copying at once
            for (const auto & p : cp[0]) for (const auto & u : cp[1]) q.overlap += std::max(0.0, std::min(p.second, u.second) - std::max(p.first, u.first));
            if (t1 > t0) q.span += t1 - t0;
            q.rows += T;
            q.bytes += 2.0 * 128.0 * T * (D / 192) * ne;   // both directions, all exchanges of the batch
        }
        if ((long) a.batches % 10 == 0) {
            if (pp_cacc.rows > 0) {
                const PpCopyAcc & q = pp_cacc;
                const double kq = 1024.0 / q.rows / 1000.0;
                LLAMA_LOG_WARN("IKF_TP2_PP_STAMP SDMA per 1024 rows: push busy %.1f ms, pull busy %.1f ms, both at once %.1f ms, idle between copies "
                               "push %.1f pull %.1f, copy span %.1f ms | mean copy push %.0f us pull %.0f us | link %.2f GB/s while busy\n",
                               q.push_busy * kq, q.pull_busy * kq, q.overlap * kq, q.idle_push * kq, q.idle_pull * kq, q.span * kq,
                               q.push_busy / std::max(1.0, q.n), q.pull_busy / std::max(1.0, q.n),
                               q.bytes / std::max(1.0, (q.push_busy + q.pull_busy - q.overlap)) / 1e3);
            }
            const double k = 1024.0 / a.rows / 1000.0;   // ms per 1024 rows
            LLAMA_LOG_WARN("IKF_TP2_PP_STAMP %.0f batches %.0f rows, ms per 1024 rows | span dev0 %.1f dev1 %.1f | seg dev0 %.1f dev1 %.1f | "
                           "enc %.1f / %.1f | dec %.1f / %.1f (in-kernel wait %.1f / %.1f) | gap before dec %.1f / %.1f | dev1 xfer %.1f "
                           "(push %.1f, start after enc %.1f)\n", a.batches, a.rows, a.span[0] * k, a.span[1] * k, a.seg[0] * k, a.seg[1] * k,
                           a.enc[0] * k, a.enc[1] * k, a.dec[0] * k, a.dec[1] * k, a.dwait[0] * k, a.dwait[1] * k, a.gap[0] * k, a.gap[1] * k, a.xfer * k,
                           a.push * k, a.xstart * k);
            for (int d = 0; d < 2; ++d) {   // the gaps before the decodes: distribution (us) and the share of the largest
                std::vector<double> g = a.gaps[d];
                if (g.empty()) continue;
                std::sort(g.begin(), g.end());
                double top = 0;
                const size_t ntop = std::max<size_t>(1, g.size() / 100);
                for (size_t i = g.size() - ntop; i < g.size(); ++i) top += g[i];
                LLAMA_LOG_WARN("IKF_TP2_PP_STAMP dev%d gap before dec (us): n %zu p50 %.1f p90 %.1f p99 %.1f max %.1f | largest 1%% = %.1f ms per 1024 rows\n",
                               d, g.size(), g[g.size() / 2], g[g.size() * 9 / 10], g[g.size() * 99 / 100], g.back(), top * k);
            }
        }
    }
    static int pp_min() {
        static const int v = [] {
            const char * e = std::getenv("IKF_TP2_PP"), * m = std::getenv("IKF_TP2_PP_MIN");
            if (!e || std::atoi(e) != 1) return 0;
            return m ? std::max(64, std::atoi(m)) : 256;
        }();
        return v;
    }
    // IKF_VR_PPSHARE: device bytes one device saves by sharing the stage temporaries (chunk rows -> ppshare_rows rows).
    // Per row (floats; RIDS 1, GUP_PTR / DNP_PTR 2 each for 8-byte pointers): mirrors the allocation lists in create() and
    // alloc_scratch_on(); the al_* flags are the G107 aliases of those functions.
    double ppshare_saved_mib(bool al_att, bool al_pair) const {
        if (!vr_ppshare) return 0.0;
        const double nh = nh_max, hd = hd_max, d = D, kk = k_max, F = F_max;
        double f = (al_att ? 0.0 : 4.0 * nh * hd) + 2.0 * nk_max + 2.0 * nconv * nkv_max + 2.0 * nrel_max * nh + nh + d +
                   (al_pair ? 0.0 : 6.0 * d) + 3.0 * gate_rank + 6.0 * d + n_expert + 2.0 * d + kk + 2.0 * kk * F + kk * F +
                   kk * d + d + 9.0 * d + (kv_fmt == IKF_KV_ML8_4 ? 2.0 * nk_max : 0.0) + 5.0 * kk;
        return (double) (chunk - ppshare_rows) * f * sizeof(float) / (1024.0 * 1024.0);
    }
    // IKF_VR_PPSHARE (default on; 0 = off): the shared stage temporaries need every batch above ppshare_rows rows to take the
    // ping-pong path. Active only when it does: IKF_TP=2, IKF_TP2_PF=1, IKF_TP2_PP=1 with pp_min <= ppshare_rows, the
    // device-1 transfer kernels, and no streamed exchange (IKF_TP_STREAM=0). Otherwise every buffer keeps its chunk size; the
    // "ignored" warning is printed only when the switch is set explicitly. The copy-engine check (x_ring needs pp_dma_setup)
    // runs at the end of tp2_build1.
    bool ppshare_decide() {
        static const bool want = [] { const char * e = std::getenv("IKF_VR_PPSHARE"); return !e || std::atoi(e) != 0; }();
        static const bool explicit_on = [] { const char * e = std::getenv("IKF_VR_PPSHARE"); return e && std::atoi(e) != 0; }();
        vr_ppshare = false;
        ppshare_rows = 0;
        if (!want) return false;
        static const bool pf = [] { const char * e = std::getenv("IKF_TP2_PF"); return e && std::atoi(e) == 1; }();
        static const int sm = [] { const char * e = std::getenv("IKF_TP_STREAM"); return e ? std::atoi(e) : 0; }();
        // the exchange ring (tp2_build1: x_ring) and the copy-engine transfer it needs (run_visits_tp2: pp_dma_setup)
        static const int xr_env = [] { const char * e = std::getenv("IKF_TP2_XRING"); return e ? std::atoi(e) : 4; }();
        static const bool dma_off = [] { const char * e = std::getenv("IKF_TP2_PP_DMA"); return e && std::atoi(e) == 0; }();
        const bool xr_on = xr_env >= 2 && sm == 0 && pp_min() > 0 && pp_min() < chunk;
        const int ts = (chunk + 1) / 2;
        const int pmin = pp_min();
        const char * why = nullptr;
        if (!tp2) why = "IKF_TP=2 not set";
        else if (!pf) why = "IKF_TP2_PF=1 not set";
        else if (!pmin) why = "IKF_TP2_PP=1 not set";
        else if (pmin > ts) why = "IKF_TP2_PP_MIN above half the chunk";
        else if (!api.tp_pp_enc || !api.tp_pp_xfer || !api.tp_pp_dec) why = "ping-pong kernels missing";
        else if (sm != 0) why = "IKF_TP_STREAM set";
        else if (dma_off && xr_on) why = "IKF_TP2_PP_DMA=0 with the exchange ring (PP would fall back)";
        if (why) {
            if (explicit_on) LLAMA_LOG_WARN("%s: IKF_VR_PPSHARE ignored (%s): full-size stage buffers\n", __func__, why);
            return false;
        }
        vr_ppshare = true;
        ppshare_rows = ts;
        LLAMA_LOG_WARN("%s: IKF_VR_PPSHARE: stage temporaries shared by both halves, %d rows (chunk %d)\n", __func__, ts, chunk);
        return true;
    }
    // the sub-chunk view: rows [r0, r0 + Tc) of every row-shaped buffer (stacked [n][T][w] buffers: offset n w r0).
    // IKF_VR_PPSHARE: the shared stage temporaries (see tp2 notes in create) are not offset: both halves use rows from 0
    Scratch pp_view(const Scratch & b, int r0) const {
        Scratch v = b;
        const size_t r = (size_t) r0, d = (size_t) D;
        const int nh = nh_max, hd = hd_max;
        const bool sh = vr_ppshare;
        auto of = [&](float * p, size_t w) { return p ? p + r * w : nullptr; };
        auto ofs = [&](float * p, size_t w) { return (sh || !p) ? p : p + r * w; };   // shared when IKF_VR_PPSHARE
        auto ofi = [&](auto * p, size_t w) { return (sh || !p) ? p : p + r * w; };   // shared int / pointer tables
        v.A = of(b.A, d); v.B = of(b.B, d); v.Y = of(b.Y, d); v.PRE = of(b.PRE, d);
        v.MSG1[0] = of(b.MSG1[0], 4 * d); v.MSG1[1] = of(b.MSG1[1], 4 * d);
        v.BANKS = of(b.BANKS, d);   // blocks of chunk rows (BANKS + i chunk D): rows r0.. of each block
        const size_t kc = ctrl_serial ? 1 : 3;   // controller rows per chunk row (IKF_CTRL_SERIAL: one controller)
        v.N0 = ofs(b.N0, kc * d); v.M0 = ofs(b.M0, kc * d); v.C = ofs(b.C, kc * d);
        v.N1 = v.N2 = v.M1 = v.M2 = nullptr;   // set per call (N0 + T D, ...)
        v.Qr = ofs(b.Qr, (size_t) nh * hd); v.Qo = ofs(b.Qo, (size_t) nh * hd); v.G = ofs(b.G, (size_t) nh * hd);
        v.ATT = ofs(b.ATT, (size_t) nh * hd);
        v.Kr = ofs(b.Kr, (size_t) nk_max); v.Vr = ofs(b.Vr, (size_t) nk_max);
        v.KD = ofs(b.KD, (size_t) nconv * nkv_max); v.VD = ofs(b.VD, (size_t) nconv * nkv_max);
        v.Rr = ofs(b.Rr, (size_t) nrel_max * nh); v.Ro = ofs(b.Ro, (size_t) nrel_max * nh);
        v.SK = ofs(b.SK, (size_t) nh); v.WO = ofs(b.WO, d);
        v.PAIR = ofs(b.PAIR, 2 * kc * d); v.GT = ofs(b.GT, kc * (size_t) gate_rank); v.GA = ofs(b.GA, kc * d); v.GF = ofs(b.GF, kc * d);
        v.RL = ofs(b.RL, (size_t) n_expert); v.NF = ofs(b.NF, d); v.MF = ofs(b.MF, d); v.W = ofs(b.W, (size_t) k_max);
        v.GUP = ofs(b.GUP, (size_t) k_max * 2 * F_max); v.H = ofs(b.H, (size_t) k_max * F_max); v.DN = ofs(b.DN, (size_t) k_max * d);
        v.MO = ofs(b.MO, d); v.HN = of(b.HN, d);   // HN: the head reads the whole batch, always per row
        for (int i = 0; i < IKF_MAX_STATES; ++i) v.BS[i] = of(b.BS[i], d);
        v.TOK = b.TOK ? b.TOK + r : nullptr; v.POS = b.POS ? b.POS + r : nullptr;
        v.IDX = b.IDX ? b.IDX + r : nullptr;
        v.RIDS = ofi(b.RIDS, (size_t) k_max);
        v.GUP_PTR = ofi(b.GUP_PTR, (size_t) k_max); v.DNP_PTR = ofi(b.DNP_PTR, (size_t) k_max);
        v.kvtmp = ofs(b.kvtmp, 2 * (size_t) nk_max);
        return v;   // shared: MSG (decode size), HX, LOG, MS, IDX0, IDS, w16, workspaces
    }
    // switch the members to view v (from the current view): the current view's own scratch goes back first, so set_view
    // stores the view's base set (not a sub-chunk view) and restores v's
    bool pp_switch_view(int v) {
        if (v == view) return true;
        apply_scratch(pp_base[view]);
        N1 = pp_nm[view][0]; N2 = pp_nm[view][1]; M1 = pp_nm[view][2]; M2 = pp_nm[view][3];
        return set_view(v);
    }
    void pp_enter(int c) {
        PpCtx & x = pp_ctx[c];
        (void) pp_switch_view(c / 2);
        apply_scratch(x.sc);
        N1 = N0 + (size_t) x.T * D; N2 = N0 + (size_t) 2 * x.T * D;
        M1 = M0 + (size_t) x.T * D; M2 = M0 + (size_t) 2 * x.T * D;
        nb = x.nb; pend = x.pend; cur_visit = x.cur_visit;
        pp_cur = c;
    }
    void pp_leave(int c) {
        PpCtx & x = pp_ctx[c];
        x.nb = nb; x.pend = pend; x.cur_visit = cur_visit;
    }
    static void pp_tramp(unsigned lo, unsigned hi, int c) {
        impl * self = (impl *) (((uintptr_t) hi << 32) | (uintptr_t) lo);
        PpCtx & x = self->pp_ctx[c];
        x.cur = self->run_visits(x.T);
        if (x.cur && !self->flush_pend()) x.cur = nullptr;
        x.done = true;
        swapcontext(&x.uc, &self->pp_main);   // never resumed
    }
    // the running sub-chunk yields to the scheduler (inside an exchange, after its encode / transfer were enqueued)
    void pp_yield() {
        const int c = pp_cur;
        swapcontext(&pp_ctx[c].uc, &pp_main);
    }
    float * run_visits_tp2(int T) {
        const int pmin = pp_min();
        {
            static int said = 0;
            if (said < 4 && T > 32) {
                ++said;
                LLAMA_LOG_WARN("%s: IKF_TP2_PP gate: view %d T %d min %d api %d%d%d pend %d\n", __func__, view, T, pmin,
                               api.tp_pp_enc != nullptr, api.tp_pp_xfer != nullptr, api.tp_pp_dec != nullptr, (int) pend.on);
            }
        }
        if (!pmin || T < pmin || !api.tp_pp_enc || !api.tp_pp_xfer || !api.tp_pp_dec ||
            [] { const char * a = std::getenv("IKF_TP2_PF"); return !(a && std::atoi(a) == 1); }() || pend.on) {
            // IKF_VR_PPSHARE: a batch above ppshare_rows rows must not reach the shared buffers without the ping-pong split
            if (vr_ppshare && T > ppshare_rows) {
                LLAMA_LOG_ERROR("%s: IKF_VR_PPSHARE: batch of %d rows needs the ping-pong path (%d rows shared)\n", __func__, T, ppshare_rows);
                IKF_FAIL_NULL;
            }
            return run_visits(T);
        }
        if (x_ring && !pp_dma_setup()) {   // G114: the ring needs the salted copy-engine path
            if (vr_ppshare && T > ppshare_rows) {
                LLAMA_LOG_ERROR("%s: IKF_VR_PPSHARE: copy-engine transfer unavailable for a %d-row batch (%d rows shared)\n", __func__, T, ppshare_rows);
                IKF_FAIL_NULL;
            }
            return run_visits(T);
        }
        static const int xb = [] { const char * e = std::getenv("IKF_TP2_PP_XBLK"); return e ? std::max(1, std::atoi(e)) : 8; }();
        pp_xblk = xb;
        if (view == 1 && !pp_side1) {
            // IKF_TP2_PP_PRIO (default 1): the transfer stream at high priority, so it gets a hardware queue of its own
            // (measured: a normal-priority side stream shared device 1's compute queue and the transfer serialized with it)
            static const bool hi = [] { const char * e = std::getenv("IKF_TP2_PP_PRIO"); return !e || std::atoi(e) != 0; }();
            int pr = 0;
            pp_side1 = (hi && api.stream_create_hi) ? api.stream_create_hi(&pr) : api.stream_create();
            LLAMA_LOG_INFO("%s: IKF_TP2_PP: device-1 transfer stream %s (priority %d)\n", __func__,
                           (hi && api.stream_create_hi) ? "high priority" : "normal priority", pr);
            for (auto & a : pp_ev) for (auto & e : a) e = api.ev_new();
            if (!pp_side1 || !pp_ev[0][0] || !pp_ev[0][1] || !pp_ev[1][0] || !pp_ev[1][1]) {
                LLAMA_LOG_ERROR("%s: IKF_TP2_PP: device-1 stream / events unavailable\n", __func__);
                IKF_FAIL_NULL;
            }
        }
        const Scratch base = dev0_scratch();   // the view's members
        float * const n1 = N1, * const n2 = N2, * const m1 = M1, * const m2 = M2;
        static const bool il = [] { const char * e = std::getenv("IKF_TP2_PP_IL"); return !e || std::atoi(e) != 0; }();
        pp_base[view] = base;
        pp_nm[view][0] = n1; pp_nm[view][1] = n2; pp_nm[view][2] = m1; pp_nm[view][3] = m2;
        static const bool stamp = [] { const char * e = std::getenv("IKF_TP2_PP_STAMP"); return e && std::atoi(e) == 1; }();
        if (stamp && !pp_xs[view]) {
            pp_xs[view] = (unsigned long long *) dalloc_on(view, (size_t) 2 * n_slot * 2 * 8 * sizeof(unsigned long long));
            if (!pp_xs[view] || !dev_enter(view)) IKF_FAIL_NULL;
        }
        pp_ran = true;
        // copy-engine signals back to 1 once per chunk: device 1's part is enqueued first, both cards are drained
        if (view == 1 && pp_dma_setup()) api.dma_reset();
        const int Ta = (T + 1) / 2;
        static const size_t stack_bytes = 8u << 20;
        const int v0 = view;
        for (int sb = 0; sb < 2; ++sb) {
            const int c = 2 * v0 + sb;
            PpCtx & x = pp_ctx[c];
            x.r0 = sb == 0 ? 0 : Ta;
            x.T = sb == 0 ? Ta : T - Ta;
            x.sc = pp_view(base, x.r0);
            x.done = false; x.cur = nullptr; x.nb = nb; x.pend = pend; x.cur_visit = cur_visit;
            if (x.stack.size() != stack_bytes) x.stack.assign(stack_bytes, 0);
            getcontext(&x.uc);
            x.uc.uc_stack.ss_sp = x.stack.data();
            x.uc.uc_stack.ss_size = x.stack.size();
            x.uc.uc_link = nullptr;
            const uintptr_t me = (uintptr_t) this;
            makecontext(&x.uc, (void (*)()) &impl::pp_tramp, 3, (unsigned) (me & 0xffffffffu), (unsigned) (me >> 32), c);
        }
        // interleaved: device 1 only prepares (its part is enqueued first); device 0 runs both cards' coroutines
        if (il && v0 == 1) { pp_il_pending = true; return A; }
        const bool both = il && v0 == 0 && pp_il_pending;
        pp_il_pending = false;
        int order[4], no = 0;
        if (both) { order[no++] = 2; order[no++] = 0; order[no++] = 3; order[no++] = 1; }
        else { order[no++] = 2 * v0; order[no++] = 2 * v0 + 1; }
        pp_on = true;
        bool failed = false;
        auto all_done = [&] { for (int i = 0; i < no; ++i) if (!pp_ctx[order[i]].done) return false; return true; };
        while (!failed && !all_done()) {
            for (int i = 0; i < no && !failed; ++i) {
                const int c = order[i];
                if (pp_ctx[c].done) continue;
                pp_enter(c);
                swapcontext(&pp_main, &pp_ctx[c].uc);
                pp_leave(c);
                if (pp_ctx[c].done && !pp_ctx[c].cur) failed = true;
            }
        }
        pp_on = false;
        bool apart = false;
        if (both) {   // device 1's sub-chunks: back on view 1 with its own scratch, check, then view 0
            if (!pp_switch_view(1)) failed = true;
            apply_scratch(pp_base[1]);
            N1 = pp_nm[1][0]; N2 = pp_nm[1][1]; M1 = pp_nm[1][2]; M2 = pp_nm[1][3];
            const PpCtx & a1 = pp_ctx[2], & b1 = pp_ctx[3];
            if (!failed && (a1.nb != b1.nb || b1.cur != a1.cur + (size_t) Ta * D || a1.pend.on || b1.pend.on)) apart = true;
            nb = a1.nb;
            pend = pend_pc();
            if (!pp_switch_view(0)) failed = true;
        }
        apply_scratch(base);
        N1 = n1; N2 = n2; M1 = m1; M2 = m2;
        if (failed || apart) {
            LLAMA_LOG_ERROR("%s: IKF_TP2_PP: sub-chunk %s (view %d, T %d)\n", __func__, failed ? "failed" : "outputs apart on device 1", view, T);
            IKF_FAIL_NULL;
        }
        const PpCtx & a = pp_ctx[2 * v0], & b = pp_ctx[2 * v0 + 1];
        if (a.nb != b.nb || b.cur != a.cur + (size_t) Ta * D || a.pend.on || b.pend.on) {
            LLAMA_LOG_ERROR("%s: IKF_TP2_PP: sub-chunks ended apart (nb %d / %d, outputs %p / %p)\n", __func__, a.nb, b.nb,
                            (void *) a.cur, (void *) b.cur);
            IKF_FAIL_NULL;
        }
        nb = a.nb;
        pend = pend_pc();
        return a.cur;
    }
    // the exchange of a sub-chunk: units of job j of the sub-chunk at slot + 8 (j + r0 D / 192) units
    bool tp2_xchg_pp(int which, float * P, int T) {
        const PpCtx & x = pp_ctx[pp_cur];
        const int c = pp_cur % 2;   // sub-chunk (A / B) of the running coroutine
        const unsigned e = 2u * (unsigned) cur_visit + (unsigned) which;
        tp2_last_e = e;
        const size_t sub = (size_t) 8 * (size_t) x.r0 * (size_t) (D / 192) * 16u;
        const size_t off = xoff_pp(e) + sub;   // G114: the device-0 ring slot (salted seq) or the per-exchange slot
        char * s0 = (char *) tp2_S0 + off, * m1 = (char *) tp2_M1 + off;
        auto fail = [&](const char * what) {
            LLAMA_LOG_ERROR("%s: IKF_TP2_PP %s failed (visit %d, which %d, view %d, sub %d)\n", __func__, what, cur_visit, which, view, c);
            return false;
        };
        unsigned long long * xs = pp_xs[view] ? pp_xs[view] + ((size_t) e * 2 + (size_t) c) * 8 : nullptr;
        // prefill MoE fold (moe_prefill left its combine to this encode): the slot outputs of this sub-chunk
        const float * fdn = nullptr;
        int fk = 0;
        if (which == 1 && pp_fold_dn) { fdn = pp_fold_dn; fk = pp_fold_k; }
        pp_fold_dn = nullptr;
        if (pp_dma == 1) {
            const int ix = (int) e * 2 + c, dep0 = ix, dep1 = pp_nsig + ix, dpush = 2 * pp_nsig + ix, dpull = 3 * pp_nsig + ix;
            // G106: with the slot ring the wire seq carries the exchange (a reused slot never holds this exchange's seq)
            const unsigned salt = (pp_ring > 0 || x_ring > 0) ? e : 0u;
            const size_t bytes = (size_t) 128 * (size_t) T * (size_t) (D / 192);
            // IKF_TP2_PP_ENCSYS=0 (measurement): the encode ends with an agent-scope fence instead of the system-scope one
            static const int encsys = [] { const char * e = std::getenv("IKF_TP2_PP_ENCSYS"); return (e && std::atoi(e) == 0) ? 0 : 1; }();
            // IKF_TP2_PP_ENCREL (G92): the copy-signal release fused into the encode's last block
            // 0 off, 1 both devices, 2 device 0 only (G92: both = -0.7%: device 1's single end fence lengthens its gap)
            static const int encrel = [] { const char * e = std::getenv("IKF_TP2_PP_ENCREL"); return e ? std::atoi(e) : 0; }();
            // 3: both fused, device 1 without the system fence (fine-grained units, relaxed signal store; G94 measurement)
            const bool frel = api.tp_pp_enc_rel && (encrel == 1 || encrel == 3 || (encrel == 2 && view == 0));
            if (view == 0) {
                if (frel) {
                    if (api.tp_pp_enc_rel(P, s0, T, D, tp2_base[0], fdn, fk, which == 1, encsys, xs, dep0, salt, st) != 0) return fail("encode");
                } else {
                    if (api.tp_pp_enc(P, s0, T, D, tp2_base[0], fdn, fk, which == 1, encsys, xs, salt, st) != 0) return fail("encode");
                    if (api.dma_release(dep0, st) != 0) return fail("release");
                }
                pp_yield();
                if (api.tp_pp_dec(s0, m1, P, T, D, tp2_base[0], tp2_err[0], 1, xs, salt, st) != 0) return fail("decode");
                return true;
            }
            // G106 ring: exchange e uses device-1 slot e % pp_ring (pp_ring 0: one slot per exchange, as before)
            const size_t ri = pp_ring > 0 ? (size_t) (e % (unsigned) pp_ring) : (size_t) e;
            char * s1 = pp_S1f + ri * pp_slot + sub, * r0 = pp_R0f + ri * pp_slot + sub;
            if (frel) {
                if (api.tp_pp_enc_rel(P, s1, T, D, tp2_base[1], fdn, fk, which == 1, encrel == 3 ? 0 : encsys, xs, dep1, salt, st) != 0) return fail("encode");
            } else {
                if (api.tp_pp_enc(P, s1, T, D, tp2_base[1], fdn, fk, which == 1, encsys, xs, salt, st) != 0) return fail("encode");
                if (api.dma_release(dep1, st) != 0) return fail("release");
            }
            if (api.dma_copy(m1, s1, bytes, dep1, dpush, 0) != 0) return fail("copy push");   // device 1 -> device 0 memory
            if (api.dma_copy(r0, s0, bytes, dep0, dpull, 1) != 0) return fail("copy pull");   // device 0 -> device 1 memory
            pp_yield();
            if (api.tp_pp_dec(r0, s1, P, T, D, tp2_base[1], tp2_err[1], 2, xs, salt, st) != 0) return fail("decode");   // poll r0
            return true;
        }
        if (view == 0) {
            if (api.tp_pp_enc(P, s0, T, D, tp2_base[0], fdn, fk, which == 1, 1, xs, 0u, st) != 0) return fail("encode");
            pp_yield();
            if (api.tp_pp_dec(s0, m1, P, T, D, tp2_base[0], tp2_err[0], 1, xs, 0u, st) != 0) return fail("decode");
            return true;
        }
        char * s1 = (char *) tp2_S1 + sub, * r0 = (char *) tp2_R0 + sub;
        if (api.tp_pp_enc(P, s1, T, D, tp2_base[1], fdn, fk, which == 1, 0, xs, 0u, st) != 0) return fail("encode");
        if (!api.ev_record(pp_ev[c][0], st) || !api.ev_wait(pp_ev[c][0], pp_side1)) return fail("encode event");
        if (api.tp_pp_xfer(s1, m1, s0, r0, T, D, tp2_base[1], tp2_err[1], pp_xblk, xs, pp_side1) != 0) return fail("transfer");
        if (!api.ev_record(pp_ev[c][1], pp_side1)) return fail("transfer event");
        pp_yield();
        if (!api.ev_wait(pp_ev[c][1], st)) return fail("transfer wait");
        if (api.tp_pp_dec(r0, s1, P, T, D, tp2_base[1], tp2_err[1], 0, xs, 0u, st) != 0) return fail("decode");
        return true;
    }
    // exchange `which` (0: attention output, 1: MoE output) of the current visit: P (T x D partial, this card) -> P = sum
    // exchange blocks for T rows: IKF_TP_XBLK (default 8) for decode sizes, more for prefill chunks (a block holds at most 64
    // 192-value jobs: ikf_tp_xchg kTpMaxJobs)
    int tp2_blocks(int T) const {
        const int J = T * (D / 192);
        return std::min(std::max(tp2_nblk, (J + 63) / 64), 4096);
    }
    // IKF_TP=2 error report (cold path; both streams already synced by the caller). Reads both devices' exchange error words
    // (ikf_tp_poll / push agent census) and step base words, logs them with the last launched exchange index, then zeroes the
    // error words on both devices so a later timeout is reported with fresh data. Returns false if a read or clear failed.
    bool tp2_err_dump_clear(const char * who, void * st0, void * st1) {
        unsigned w0[16] = {}, w1[16] = {}, b0 = 0, b1 = 0;
        const bool rd = dev_enter(0) && api.memcpy(w0, tp2_err[0], sizeof(w0), 3, st0) == 0 &&
                        api.memcpy(&b0, tp2_base[0], sizeof(b0), 1, st0) == 0 && api.stream_sync(st0) == 0 &&
                        dev_enter(1) && api.memcpy(w1, tp2_err[1], sizeof(w1), 3, st1) == 0 &&
                        api.memcpy(&b1, tp2_base[1], sizeof(b1), 1, st1) == 0 && api.stream_sync(st1) == 0;
        if (rd) {
            LLAMA_LOG_ERROR("%s: IKF_TP=2: %s error words: device 0: code %u seq %u | device 1: code %u seq %u\n", __func__,
                            who, w0[0], w0[1], w1[0], w1[1]);
            LLAMA_LOG_ERROR("%s: IKF_TP=2: step base device 0 %u, device 1 %u (%s), last launched exchange e %u (visit %d)\n", __func__,
                            b0, b1, b0 == b1 ? "equal" : "DESYNC", tp2_last_e, cur_visit);
            for (int dv = 0; dv < 2; ++dv) {
                const unsigned * w = dv == 0 ? w0 : w1;
                LLAMA_LOG_ERROR("%s: IKF_TP=2: device %d err words: unit %u held-tag %u n %u | at-seq %u prev-step %u other %u | "
                                "first missing %u last current %u | 0.5 s later current %u first missing %u\n",
                                __func__, dv, w[2], w[3], w[5], w[6], w[7], w[8], w[9], w[10], w[11], w[12]);
            }
        }
        if (!rd) return false;
        const bool clr = dev_enter(0) && api.memset(tp2_err[0], 0, 64, st0) == 0 && api.stream_sync(st0) == 0 &&
                         dev_enter(1) && api.memset(tp2_err[1], 0, 64, st1) == 0 && api.stream_sync(st1) == 0 && dev_enter(0);
        return clr;
    }
    bool tp2_xchg(int which, float * P, int T) {
        if (pp_on) return tp2_xchg_pp(which, P, T);
        const unsigned e = 2u * (unsigned) cur_visit + (unsigned) which;
        tp2_last_e = e;
        const size_t off = xoff(e, T);   // G114: region A (T <= x_rows_a) or a ring slot (the plain exchange's seq carries e)
        char * s0 = (char *) tp2_S0 + off, * m1 = (char *) tp2_M1 + off;
        // MoE exchange: ikf_tp_xchg_moe folds a pending MoE combine (tp2_fold) into its encode
        auto xf = (which == 1 && api.tp_xchg_moe) ? api.tp_xchg_moe : api.tp_xchg;
        const int nblk = tp2_blocks(T);
        const int r = view == 0
            ? xf(0, P, s0, m1, nullptr, nullptr, tp2_dA[0], tp2_dB[0], P, T, D, tp2_base[0], e, tp2_err[0], nblk, tp2_xph[0], st)
            : xf(1, P, tp2_S1, m1, s0, tp2_R0, tp2_dA[1], tp2_dB[1], P, T, D, tp2_base[1], e, tp2_err[1], nblk, tp2_xph[1], st);
        if (r != 0) LLAMA_LOG_ERROR("%s: IKF_TP=2 exchange launch failed (visit %d, which %d, view %d)\n", __func__, cur_visit, which, view);
        return r == 0;
    }

    // NVFP4R blob sizes (mirrors rdna4_fp8_gemm/nvfp4_radiance_layout.h; N % 16 == 0, K % 64 == 0)
    static constexpr size_t tp_al256(size_t x) { return (x + 255) & ~(size_t) 255; }
    static constexpr size_t tp_off_s(int N, int K) { return (size_t) N * K / 2; }
    static constexpr size_t tp_off_g(int N, int K) { return tp_al256(tp_off_s(N, K) + (size_t) (K / 16) * N); }
    // NVFP4 G: one fp32 per row, or one per expert matrix with RDNA4_NVFP4_G_SCALAR=1 (gs; nvfp4_radiance_layout.h)
    static constexpr size_t tp_pbytes(int N, int K, bool gs) { return tp_al256(tp_off_g(N, K) + 4 * (gs ? (size_t) 1 : (size_t) N)); }
    static bool tp_env_gs() {   // default on (unset); RDNA4_NVFP4_G_SCALAR=0 off
        static const bool on = [] { const char * e = std::getenv("RDNA4_NVFP4_G_SCALAR"); return !e || e[0] != '0'; }();
        return on;
    }
    static bool tp_env_s16() {   // ML8 scales as fp16 (RDNA4_ML8FP8_MOE_S16, default on; ml8fp8_moe_layout.h)
        static const bool on = [] { const char * e = std::getenv("RDNA4_ML8FP8_MOE_S16"); return !e || e[0] != '0'; }();
        return on;
    }

    // width of device 0's slice of an expert of width F: whole 128-column blocks, round(nb / 1.82) of nb = F / 128 blocks
    // (5 of 9 for F = 1152: the R9700 share when the 9070 runs at 0.82 of its speed). IKF_TP_BLK0=<n> overrides the count.
    static int tp_F0_of(int F) {
        if (F <= 0 || F % TP_ALIGN != 0 || F / TP_ALIGN < 2) return 0;
        static const int env_b0 = [] { const char * e = std::getenv("IKF_TP_BLK0"); return e ? std::atoi(e) : 0; }();
        const int nb = F / TP_ALIGN;
        int b0 = env_b0 > 0 ? env_b0 : (int) std::lround(nb / 1.82);
        b0 = std::min(std::max(b0, 1), nb - 1);
        return TP_ALIGN * b0;
    }

    // a layer runs split when its experts are NVFP4R (etype 0) or NVFP4 16-byte lane order (etype 2, RDNA4_NVFP4_W16) and
    // its width gives two whole column blocks. Other layers (ML8_FP8, odd widths) run unsplit on device 0 with full experts.
    static bool tp_layer_ok(const Layer & l) {
        static const bool ml8_split = [] { const char * e = std::getenv("IKF_TP_ML8"); return !e || std::atoi(e) != 0; }();
        const bool tp2_on = [] { const char * e = std::getenv("IKF_TP"); return e && std::atoi(e) == 2; }();
        // IKF_TP=2 also splits the ML8_FP8 expert layers (IKF_TP_ML8=0: whole on device 0)
        return (l.etype == 0 || l.etype == 2 || (l.etype == 1 && tp2_on && ml8_split)) && tp_F0_of(l.F) > 0;
    }

    // ML8_FP8 MoE blob (ml8fp8_moe_layout.h): W = 16x16 tiles of 256 B, tile (n / 16) * (K / 16) + k / 16; S = fp32 at g * N + n
    static constexpr size_t tp_m8_bytes(int N, int K, bool s16) {
        return tp_al256((size_t) N * K + (size_t) (K / 32) * N * (s16 ? 2 : 4));
    }
    static void tp_pack_ml8_gu(const uint8_t * s, uint8_t * d, int D, int F, int g0, int Fc, bool s16) {
        const int Ns = 2 * F, Nd = 2 * Fc, K = D;
        const size_t tws = (size_t) (K / 16) * 256;
        auto src_row = [&](int n) { return n < Fc ? g0 + n : F + g0 + (n - Fc); };
        for (int t = 0; t < Nd / 16; ++t) std::memcpy(d + (size_t) t * tws, s + (size_t) (src_row(16 * t) / 16) * tws, tws);
        const size_t so_s = (size_t) Ns * K, so_d = (size_t) Nd * K, es = s16 ? 2 : 4;   // scale element bytes
        for (int g = 0; g < K / 32; ++g) {
            std::memcpy(d + so_d + es * ((size_t) g * Nd), s + so_s + es * ((size_t) g * Ns + g0), es * (size_t) Fc);
            std::memcpy(d + so_d + es * ((size_t) g * Nd + Fc), s + so_s + es * ((size_t) g * Ns + F + g0), es * (size_t) Fc);
        }
    }
    static void tp_pack_ml8_dn(const uint8_t * s, uint8_t * d, int N, int F, int k0, int Kc, bool s16) {
        const size_t tws = (size_t) (F / 16) * 256, twd = (size_t) (Kc / 16) * 256;
        for (int t = 0; t < N / 16; ++t) std::memcpy(d + (size_t) t * twd, s + (size_t) t * tws + (size_t) (k0 / 16) * 256, twd);
        const size_t es = s16 ? 2 : 4;
        std::memcpy(d + (size_t) N * Kc, s + (size_t) N * F + es * (size_t) (k0 / 32) * N, es * (size_t) (Kc / 32) * N);
    }

    // gate|up blob of one expert (N = 2F rows, K = D) -> the slice [g0, g0 + Fc) of gate and of up (N' = 2 Fc, K = D).
    // W: 16-row tiles of (K / 16) * 128 bytes in both orders. S: default order index g * N + n (group-major over rows);
    // 16-byte order (w16, RDNA4_NVFP4_W16): index ((t * (K / 64) + q) * 16 + r) * 4 + c, i.e. K bytes per 16-row tile.
    // G: one fp32 per row.
    static void tp_pack_gu(const uint8_t * s, uint8_t * d, int D, int F, int g0, int Fc, bool w16, bool gs) {
        const int Ns = 2 * F, Nd = 2 * Fc, K = D;
        const size_t tws = (size_t) (K / 16) * 128;
        auto src_row = [&](int n) { return n < Fc ? g0 + n : F + g0 + (n - Fc); };
        for (int t = 0; t < Nd / 16; ++t) {
            std::memcpy(d + (size_t) t * tws, s + (size_t) (src_row(16 * t) / 16) * tws, tws);
        }
        const size_t so_s = tp_off_s(Ns, K), so_d = tp_off_s(Nd, K);
        if (w16) {
            const size_t sts = (size_t) K;   // S bytes of one 16-row tile
            for (int t = 0; t < Nd / 16; ++t) {
                std::memcpy(d + so_d + (size_t) t * sts, s + so_s + (size_t) (src_row(16 * t) / 16) * sts, sts);
            }
        } else {
            for (int g = 0; g < K / 16; ++g) {
                std::memcpy(d + so_d + (size_t) g * Nd, s + so_s + (size_t) g * Ns + g0, (size_t) Fc);
                std::memcpy(d + so_d + (size_t) g * Nd + Fc, s + so_s + (size_t) g * Ns + F + g0, (size_t) Fc);
            }
        }
        const size_t go_s = tp_off_g(Ns, K), go_d = tp_off_g(Nd, K);
        if (gs) {   // one scalar per expert matrix: both halves carry the same value (the gate|up matrix has one scale2)
            std::memcpy(d + go_d, s + go_s, 4);
        } else {
            std::memcpy(d + go_d, s + go_s + 4 * (size_t) g0, 4 * (size_t) Fc);
            std::memcpy(d + go_d + 4 * (size_t) Fc, s + go_s + 4 * (size_t) (F + g0), 4 * (size_t) Fc);
        }
    }

    // down blob of one expert (N = D rows, K = F) -> the columns [k0, k0 + Kc) (N, K' = Kc); k0 and Kc are multiples of 64.
    // W: the group g0 of a tile starts at byte g0 * 128 in both orders, so the slice is one copy per tile. S: default order
    // is group-major (one copy); 16-byte order is per tile, starting at group g0 * 16 bytes (quads of 4 groups).
    static void tp_pack_dn(const uint8_t * s, uint8_t * d, int N, int F, int k0, int Kc, bool w16, bool gs) {
        const size_t tws = (size_t) (F / 16) * 128, twd = (size_t) (Kc / 16) * 128;
        for (int t = 0; t < N / 16; ++t) {
            std::memcpy(d + (size_t) t * twd, s + (size_t) t * tws + (size_t) (k0 / 16) * 128, twd);
        }
        if (w16) {
            const size_t sts = (size_t) F, std_ = (size_t) Kc;   // S bytes of one 16-row tile: K each way
            for (int t = 0; t < N / 16; ++t) {
                std::memcpy(d + tp_off_s(N, Kc) + (size_t) t * std_, s + tp_off_s(N, F) + (size_t) t * sts + (size_t) (k0 / 16) * 16,
                            std_);
            }
        } else {
            std::memcpy(d + tp_off_s(N, Kc), s + tp_off_s(N, F) + (size_t) (k0 / 16) * N, (size_t) (Kc / 16) * N);
        }
        std::memcpy(d + tp_off_g(N, Kc), s + tp_off_g(N, F), 4 * (gs ? (size_t) 1 : (size_t) N));
    }

    struct TpHalves { void * p0 = nullptr, * p1 = nullptr; size_t s0 = 0, s1 = 0; };

    // both slices of one expert tensor (gu: gate|up, else down) onto device 0 and device 1; F0 = width of the device-0 slice
    bool tp_split(const ggml_tensor * t, bool gu, bool w16, int F, int F0, TpHalves & h, bool ml8 = false) {
        const int F1 = F - F0;
        const bool gs = tp_env_gs(), s16 = tp_env_s16();   // fixed per process: the blob layout of every tensor
        auto pb = [&](int N, int K) { return ml8 ? tp_m8_bytes(N, K, s16) : tp_pbytes(N, K, gs); };
        const size_t ps = gu ? pb(2 * F, D) : pb(D, F);
        h.s0 = gu ? pb(2 * F0, D) : pb(D, F0);
        h.s1 = gu ? pb(2 * F1, D) : pb(D, F1);
        if (!ps || !h.s0 || !h.s1 || t->nb[2] != ps) return false;
        const size_t nb = (size_t) n_expert * ps;
        std::vector<uint8_t> stage;
        const uint8_t * src = (const uint8_t *) t->data;
        void * const st0 = arenas.empty() ? st : arenas[0].st;   // tp_compact_early runs before the arenas exist
        if (!ggml_backend_buffer_is_host(t->buffer)) {
            stage.resize(nb);
            if (!xs_enter(0) || api.memcpy(stage.data(), src, nb, 1, st0) != 0 || api.stream_sync(st0) != 0) return false;
            src = stage.data();
        }
        std::vector<uint8_t> o0((size_t) n_expert * h.s0), o1((size_t) n_expert * h.s1);
        for (int e = 0; e < n_expert; ++e) {
            const uint8_t * se = src + (size_t) e * ps;
            if (ml8 && gu) {
                tp_pack_ml8_gu(se, o0.data() + (size_t) e * h.s0, D, F, 0, F0, s16);
                tp_pack_ml8_gu(se, o1.data() + (size_t) e * h.s1, D, F, F0, F1, s16);
            } else if (ml8) {
                tp_pack_ml8_dn(se, o0.data() + (size_t) e * h.s0, D, F, 0, F0, s16);
                tp_pack_ml8_dn(se, o1.data() + (size_t) e * h.s1, D, F, F0, F1, s16);
            } else if (gu) {
                tp_pack_gu(se, o0.data() + (size_t) e * h.s0, D, F, 0, F0, w16, gs);
                tp_pack_gu(se, o1.data() + (size_t) e * h.s1, D, F, F0, F1, w16, gs);
            } else {
                tp_pack_dn(se, o0.data() + (size_t) e * h.s0, D, F, 0, F0, w16, gs);
                tp_pack_dn(se, o1.data() + (size_t) e * h.s1, D, F, F0, F1, w16, gs);
            }
        }
        // IKF_TP=2: device 0's slices go into the original expert tensor's own memory (compact, n_expert * s0 <= nb bytes):
        // after the split no device-0 path reads the full experts, so a second allocation would keep ~15 GB of dead weights
        // (IKF_TP2_INPLACE=0: separate allocation). The source was staged to the host above, so nothing is read after it is
        // overwritten.
        static const bool inplace_env = [] { const char * e = std::getenv("IKF_TP2_INPLACE"); return !e || std::atoi(e) != 0; }();
        // IKF_TP2_OWNBUF (exps_own): the device-0 half is a fresh allocation, so the expert buffer can be freed after the split
        const bool inplace = tp2 && inplace_env && !exps_own && !ggml_backend_buffer_is_host(t->buffer) && o0.size() <= nb;
        h.p0 = inplace ? (void *) t->data : xs_alloc(0, o0.size());
        if (inplace) tp2_inplace_bytes += nb - o0.size();
        if (!h.p0 || !xs_enter(0) || api.memcpy(h.p0, o0.data(), o0.size(), 0, st0) != 0 ||
            api.stream_sync(st0) != 0) {
            return false;
        }
        if (inplace && tp_defer1) {   // G105: the tail [compact size, nb) is dead from here on: pool it for device-0 allocations
            // absolute 256-byte alignment (the tensor base is only 128-byte aligned; the MoE GEMMs need 256-aligned workspaces)
            char * const base = (char *) t->data, * const end = base + nb;
            char * const lo = (char *) (((uintptr_t) (base + o0.size()) + 255) & ~(uintptr_t) 255);
            if (end > lo && (size_t) (end - lo) >= ((size_t) 1 << 20)) {
                pool0.push_back({ lo, (size_t) (end - lo) });
                pool0_total += (size_t) (end - lo);
            }
        }
        if (tp_defer1) {   // device 1's half waits on the host until tp_build (device 1 is not set up yet)
            tp_pend1[t] = std::move(o1);
            h.p1 = nullptr;
            return xs_enter(0);
        }
        h.p1 = xs_alloc(1, o1.size());
        if (!h.p1 || !xs_enter(1) || api.memcpy(h.p1, o1.data(), o1.size(), 0, tp_st1) != 0 || api.stream_sync(tp_st1) != 0) {
            return false;
        }
        return xs_enter(0);
    }

    // streams, events, slots, pair tables, buffers and the sliced expert blobs of every layer (device-0 tensors are final)
    // restores device 0 as the current device when its scope ends, on every return path
    struct TpDev0Restore {
        const impl * s;
        ~TpDev0Restore() { s->xs_enter(0); }
    };

    // device-0 width of slot il's expert slice (0: not split)
    int tp_f0_slot(int il, bool split) const {
        const Layer & l = L[il];
        int F0 = split && tp_layer_ok(l) ? tp_F0_of(l.F) : 0;
        if (F0 > 0 && l.etype != 1) {   // IKF_TP_ALT=1: device-0 width alternates by physical layer (F0, F0 - 128): average balance
            static const bool alt = [] { const char * e = std::getenv("IKF_TP_ALT"); return e && std::atoi(e) == 1; }();
            const int phys = il < n_phys ? il : start + (il - n_phys) % len;
            if (alt && (phys & 1) && F0 - TP_ALIGN >= TP_ALIGN) F0 -= TP_ALIGN;
        }
        if (F0 > 0 && l.etype == 1) {   // IKF_TP_BLK0_ML8=<n>: device-0 width of the ML8_FP8 expert layers (blocks of 128)
            static const int b8 = [] { const char * e = std::getenv("IKF_TP_BLK0_ML8"); return e ? std::atoi(e) : 0; }();
            if (b8 > 0 && b8 < l.F / TP_ALIGN) F0 = TP_ALIGN * b8;
        }
        if (F0 > 0) {   // IKF_TP_F0 / IKF_TP_F0_ML8=<columns>: device-0 width in columns (multiple of 64; the V2 MoE takes F % 64)
            static const int c0 = [] { const char * e = std::getenv("IKF_TP_F0"); return e ? std::atoi(e) : 0; }();
            static const int c8 = [] { const char * e = std::getenv("IKF_TP_F0_ML8"); return e ? std::atoi(e) : 0; }();
            const int c = l.etype == 1 ? c8 : c0;
            if (c > 0 && c % 64 == 0 && c < l.F && (l.F - c) >= 64) F0 = c;
        }
        return F0;
    }

    // G105 dead-tail pool: IKF_TP=2 compacts device 0's expert slices in place, leaving the tail of every original expert
    // tensor unused. tp_compact_early() does that compaction BEFORE the engine's device-0 allocations (device 1's halves wait
    // on the host until tp_build uploads them), and dalloc_st carves device-0 allocations out of those tails first, so the
    // ~6.8 GB holds the scratch / KV / head instead of being dead weight next to fresh hipMallocs. IKF_TP2_POOL=0: off.
    struct DeadRange { char * p; size_t n; };
    std::vector<DeadRange> pool0;
    size_t pool0_total = 0, pool0_used = 0;
    bool tp_defer1 = false;                                         // tp_split: keep device 1's half on the host
    std::map<const ggml_tensor *, std::vector<uint8_t>> tp_pend1;   // deferred device-1 halves
    std::map<const ggml_tensor *, TpHalves> tp_done;                // tensors already split (by tp_compact_early)
    void * pool0_take(size_t n) {
        const size_t need = (n + 255) & ~(size_t) 255;   // range starts stay 256-byte aligned (absolute): every take is too
        int best = -1;
        for (int i = 0; i < (int) pool0.size(); ++i) {   // best fit: the smallest range that holds it
            if (pool0[i].n >= need && (best < 0 || pool0[i].n < pool0[best].n)) best = i;
        }
        if (best < 0) return nullptr;
        char * p = pool0[(size_t) best].p;
        pool0[(size_t) best].p += need;
        pool0[(size_t) best].n -= need;
        pool0_used += need;
        return p;
    }
    bool tp_compact_early(bool split) {
        tp_defer1 = true;
        for (int il = 0; il < n_slot; ++il) {
            const Layer & l = L[il];
            if (!l.gu || !l.dn || !l.gu->buffer || !l.dn->buffer) { tp_defer1 = false; return false; }
            const int F0 = tp_f0_slot(il, split);
            if (F0 <= 0) continue;
            for (int w = 0; w < 2; ++w) {
                const ggml_tensor * t = w == 0 ? l.gu : l.dn;
                if (tp_done.count(t)) continue;
                TpHalves h;
                if (!tp_split(t, w == 0, l.etype == 2, l.F, F0, h, l.etype == 1)) { tp_defer1 = false; return false; }
                tp_done.emplace(t, h);
            }
        }
        tp_defer1 = false;
        LLAMA_LOG_WARN("%s: IKF_TP2_POOL: %zu tensors compacted early, %.0f MiB of dead expert tails pooled for device-0 allocations "
                       "(%zu ranges)\n", __func__, tp_done.size(), pool0_total / 1048576.0, pool0.size());
        return true;
    }
    // the halves of t: from tp_compact_early (uploading the deferred device-1 half now) or a fresh tp_split
    bool tp_halves(const ggml_tensor * t, bool gu, bool w16, int F, int F0, TpHalves & h, bool ml8) {
        auto it = tp_done.find(t);
        if (it == tp_done.end()) return tp_split(t, gu, w16, F, F0, h, ml8);
        h = it->second;
        if (!h.p1) {
            auto pe = tp_pend1.find(t);
            if (pe == tp_pend1.end() || pe->second.size() != h.s1 * (size_t) n_expert) return false;
            h.p1 = xs_alloc(1, pe->second.size());
            if (!h.p1 || !xs_enter(1) || api.memcpy(h.p1, pe->second.data(), pe->second.size(), 0, tp_st1) != 0 ||
                api.stream_sync(tp_st1) != 0) {
                return false;
            }
            tp_pend1.erase(pe);
            it->second.p1 = h.p1;
            xs_enter(0);
        }
        return true;
    }

    bool tp_build(bool split) {
        if (arenas.empty()) return false;
        const TpDev0Restore dev0_restore{ this };
        tp_st1 = xs_enter(1) ? api.stream_create() : nullptr;
        xs_enter(0);
        tp_ev_s = api.ev_new();
        tp_ev_p = xs_enter(1) ? api.ev_new() : nullptr;
        xs_enter(0);
        if (!tp_st1 || !tp_ev_s || !tp_ev_p) return false;
        const size_t fb = (size_t) XS_TMAX * D * sizeof(float);
        const int nbk = D / 32, units = 4 * nbk + (nbk + 5) / 6;   // ik_wire_row_units(D)
        const size_t in_bytes = api.xdev_slot_bytes ? api.xdev_slot_bytes(1, XS_TMAX, D) : 0;
        tp_slot_in = in_bytes ? api.xdev_alloc_slot(in_bytes) : nullptr;
        tp_slot_out = api.xdev_alloc_slot((size_t) XS_TMAX * units * 16);
        if (!tp_slot_in || !tp_slot_out) return false;
        allocs.push_back({ tp_slot_in, false });
        allocs.push_back({ tp_slot_out, false });
        tp_gp0 = (const uint8_t **) xs_alloc(0, XS_PMAX * sizeof(void *));
        tp_dp0 = (const uint8_t **) xs_alloc(0, XS_PMAX * sizeof(void *));
        tp_gp1 = (const uint8_t **) xs_alloc(1, XS_PMAX * sizeof(void *));
        tp_dp1 = (const uint8_t **) xs_alloc(1, XS_PMAX * sizeof(void *));
        tp_x1 = (float *) xs_alloc(1, fb);
        tp_p1 = (float *) xs_alloc(1, fb);
        tp_w1 = (float *) xs_alloc(1, XS_PMAX * sizeof(float));
        if (!tp_gp0 || !tp_dp0 || !tp_gp1 || !tp_dp1 || !tp_x1 || !tp_p1 || !tp_w1) return false;
        tp_F0.assign((size_t) n_slot, 0);
        tp_gb0.assign((size_t) n_slot, nullptr); tp_db0.assign((size_t) n_slot, nullptr);
        tp_gb1.assign((size_t) n_slot, nullptr); tp_db1.assign((size_t) n_slot, nullptr);
        tp_gs0.assign((size_t) n_slot, 0); tp_ds0.assign((size_t) n_slot, 0);
        tp_gs1.assign((size_t) n_slot, 0); tp_ds1.assign((size_t) n_slot, 0);
        // loop passes share their physical layer's tensors, so each tensor is split once
        std::map<const ggml_tensor *, TpHalves> mg, md;
        for (int il = 0; il < n_slot; ++il) {
            const Layer & l = L[il];
            if (!l.gu || !l.dn || !l.gu->buffer || !l.dn->buffer) return false;
            const int F0 = tp_f0_slot(il, split);
            tp_F0[il] = F0;
            if (F0 <= 0) continue;   // not split: this layer's visits run unsplit on device 0 with the full experts
            auto g = mg.find(l.gu);
            if (g == mg.end()) {
                TpHalves h;
                if (!tp_halves(l.gu, true, l.etype == 2, l.F, F0, h, l.etype == 1)) return false;
                g = mg.emplace(l.gu, h).first;
            }
            tp_gb0[il] = g->second.p0; tp_gb1[il] = g->second.p1; tp_gs0[il] = g->second.s0; tp_gs1[il] = g->second.s1;
            auto d = md.find(l.dn);
            if (d == md.end()) {
                TpHalves h;
                if (!tp_halves(l.dn, false, l.etype == 2, l.F, F0, h, l.etype == 1)) return false;
                d = md.emplace(l.dn, h).first;
            }
            tp_db0[il] = d->second.p0; tp_db1[il] = d->second.p1; tp_ds0[il] = d->second.s0; tp_ds1[il] = d->second.s1;
        }
        return true;
    }

    // logs the failed step of a TP visit with its HIP error (sticky state) and the device; returns ok
    bool tp_chk(const char * what, bool ok, int slot, int T) const {
        if (ok) return true;
        const int ec = api.rt_take_last_error ? api.rt_take_last_error() : -1;
        const int dv = api.rt_get_device ? api.rt_get_device() : -2;
        LLAMA_LOG_ERROR("%s: IKF_TP step '%s' failed (visit slot %d, T %d, current device %d, hip error %d: %s)\n",
                        __func__, what, slot, T, dv, ec, (ec > 0 && api.rt_error_name) ? api.rt_error_name(ec) : "none");
        return false;
    }

    // IKF_TP_DEBUG=2: waits for the stream of a step that enqueued work, so a device fault is reported at that step
    bool tp_step(const char * what, bool ok, void * stream, int dev, int slot, int T) const {
        static const bool sync_on = [] { const char * e = std::getenv("IKF_TP_DEBUG"); return e && std::atoi(e) == 2; }();
        if (ok && sync_on && api.stream_sync(stream) != 0) {
            LLAMA_LOG_ERROR("%s: IKF_TP_DEBUG: step '%s' faulted on device %d (visit slot %d, T %d)\n", __func__, what, dev, slot, T);
            ok = false;
        }
        return tp_chk(what, ok, slot, T);
    }

    // One TP visit (eager; device 0 current, st its stream). Enqueued in this order:
    //   dev0: send the activations to the slot (f32), tables and slice F0 of every pair into mo (accumulate 0), record ev_s.
    //   dev1: wait ev_s, pull the activations, tables and slice F1 into tp_p1, encode tp_p1 (ml16_12) into the dev0 slot,
    //         record ev_p.
    //   dev0: wait ev_p, mo += decode(slot). The sum is always p0 + p1. Device 0 is current on return.
    // No kernel spins: the only cross-device ordering is the two events.
    bool tp_moe(int slot, const float * nf, const float * w, const int32_t * rids, float * mo, int T, void * st) {
        const TpDev0Restore dev0_restore{ this };
        const Layer & l = L[slot];
        const int k = l.k, F = l.F, P = T * k, F0 = tp_F0[slot], F1 = F - F0;
        if (!tp_chk("preconditions", tp_on && tp_gb0[slot] && tp_db0[slot] && tp_gb1[slot] && tp_db1[slot] && T >= 1 &&
                    T <= XS_TMAX && P >= 1 && P <= XS_PMAX && F0 > 0 && F1 > 0, slot, T)) {
            return false;
        }
        const float * blk0[1] = { nf };
        float * blk1[1] = { tp_x1 };
        const unsigned seq = ++tp_seq;
        bool ok = tp_chk("set device 0", xs_enter(0), slot, T);
        ok = ok && tp_step("send activations (dev0 slot)", api.xdev_send(blk0, 1, T, D, tp_slot_in, seq, st) == 0, st, 0, slot, T);
        ok = ok && tp_chk("record ev_s (dev0 stream)", api.ev_record(tp_ev_s, st), slot, T);
        ok = ok && tp_step("tables (dev0)",
                           api.tp_tables(rids, w, nullptr, (const uint8_t *) tp_gb0[slot], (const uint8_t *) tp_db0[slot],
                                         tp_gs0[slot], tp_ds0[slot], n_expert, P, tp_gp0, tp_dp0, st) == 0, st, 0, slot, T);
        ok = ok && tp_step("moe (dev0, F0 columns, into mo)",
                           api.moe_wmma(l.etype, tp_gp0, tp_dp0, nf, w, k, D, F0, situ_beta, situ_lb, mo, 0, T, st), st, 0, slot, T);
        // device 1
        bool ok1 = ok && tp_chk("set device 1", xs_enter(1), slot, T);
        ok1 = ok1 && tp_chk("wait ev_s (dev1 stream)", api.ev_wait(tp_ev_s, tp_st1), slot, T);
        ok1 = ok1 && tp_step("pull activations (dev1)", api.xdev_pull(blk1, 1, T, D, tp_slot_in, tp_st1) == 0, tp_st1, 1, slot, T);
        ok1 = ok1 && tp_step("tables (dev1)",
                             api.tp_tables(rids, w, tp_w1, (const uint8_t *) tp_gb1[slot], (const uint8_t *) tp_db1[slot],
                                           tp_gs1[slot], tp_ds1[slot], n_expert, P, tp_gp1, tp_dp1, tp_st1) == 0, tp_st1, 1, slot, T);
        ok1 = ok1 && tp_step("moe (dev1, F1 columns, partial)",
                             api.moe_wmma(l.etype, tp_gp1, tp_dp1, tp_x1, tp_w1, k, D, F1, situ_beta, situ_lb, tp_p1, 0, T, tp_st1),
                             tp_st1, 1, slot, T);
        ok1 = ok1 && tp_step("encode partial (dev1 -> dev0 slot)", api.tp_encode(tp_p1, T, D, tp_slot_out, seq, tp_st1) == 0, tp_st1, 1,
                             slot, T);
        ok1 = ok1 && tp_chk("record ev_p (dev1 stream)", api.ev_record(tp_ev_p, tp_st1), slot, T);
        const bool dev0_back = tp_chk("set device 0 (after dev1)", xs_enter(0), slot, T);
        if (!ok1 || !dev0_back) return false;
        // device 0: the partial is complete; add it onto mo
        ok = tp_chk("wait ev_p (dev0 stream)", api.ev_wait(tp_ev_p, st), slot, T);
        return ok && tp_step("decode + add partial (dev0)", api.tp_decode_add(tp_slot_out, mo, T, D, st) == 0, st, 0, slot, T);
    }

    // One layer visit. X: input stream, Z: output stream (!= X). msg: pass>0 messages [4][T][D] or null.
    // T == 1: the ffn post conv is deferred (pend) and returned as Z unwritten; the next consumer runs it.
    // IKF_WIRE_EMU: in-place wire-codec round trip of rows [rows][len] (row stride `stride`)
    bool wire_rt(float * x, int rows, int stride, int len) {
        static bool announced = false;
        if (!announced) {
            announced = true;
            static const char * phase_names[] = { "prefill", "decode", "both" };
            fprintf(stderr, "IKF_WIRE_EMU engaged: codec %s scope %s phase %s heads %d eager-decode %d (T_max %d)\n",
                    ikf_wire_codec_name(ikf_wire_codec()), ikf_wire_scope() == 1 ? "all" : "attn",
                    phase_names[ikf_wire_phase()], ikf_wire_heads(), ikf_wire_eager() ? 1 : 0, ikf_t_fast());
        }
        ikf_wire_calls++;
        return api.wire_rt(x, rows, stride, len, ikf_wire_codec(), st);
    }

    // IKF_KV_SPILL, device 1, full layer of a spill batch: this card's Qo / Ro rows to device 0 (sub-chunk buffers), the Q
    // word, the split over keys [0, C1) into ATT's partials (part1), then the device-0 partial (P word) and the merge (part2).
    // aa.prep is null here (the prep ran with c1 before). Words: base + visit + 1 (tp2_base steps by 128 per step).
    bool spill_d1_attn(ikf_attn_args & aa, const Layer & l, const float * qo, const float * ro, int T) {
        if (cur_visit < 0 || cur_visit >= 128) {
            LLAMA_LOG_ERROR("%s: IKF_KV_SPILL: visit %d outside the 128 flag words of a step\n", __func__, cur_visit);
            return false;
        }
        const int sub = pp_on ? (pp_cur & 1) : 0;
        const unsigned vi = (unsigned) cur_visit, ofs = vi + 1u;
        const size_t qb = (size_t) T * aa.n_head * aa.hd * sizeof(float);
        const size_t rbytes = (size_t) T * aa.n_head * aa.n_rel * sizeof(float);
        if (api.xdev_copy_peer(sp_qs[sub], qo, qb, st) != 0 || api.xdev_copy_peer(sp_rs[sub], ro, rbytes, st) != 0) return false;
        if (api.spill_signal(sp_qf[sub] + vi, tp2_base[1], ofs, st) != 0) return false;
        aa.k_lo = 0;
        aa.k_hi = l.cap;   // = spill_c1: keys [0, C1) of this card's rows
        if (!api.attn_part1(&aa, T, l.cap, st)) return false;
        if (pp_on) pp_yield();   // the other sub-chunk enqueues its part1 while the P word is awaited
        if (api.spill_wait(sp_pf[sub] + vi, tp2_base[1], ofs, tp2_err[1], st) != 0) return false;
        aa.x_acc = (const float *) sp_pa[sub];
        aa.x_ml = (const float *) sp_pm[sub];
        return api.attn_part2(&aa, T, l.cap, st);
    }
    // IKF_KV_SPILL, device 0, full layer of a spill batch: the partial over keys [C1, pos] of device 1's heads (rows QS / RS
    // of the sub-chunk, device-0 KS / VS of the visit), then the P word. aa: this card's own attention args (positions,
    // ms, LUTs, rel_bias, ws are the same for both cards). so: the host sequence offset (0 with ms).
    bool spill_d0_partial(const ikf_attn_args & aa, const Layer & l1, int T, size_t so) {
        if (cur_visit < 0 || cur_visit >= 128) {
            LLAMA_LOG_ERROR("%s: IKF_KV_SPILL: visit %d outside the 128 flag words of a step\n", __func__, cur_visit);
            return false;
        }
        const int sub = pp_on ? (pp_cur & 1) : 0;
        const unsigned vi = (unsigned) cur_visit, ofs = vi + 1u;
        if (api.spill_wait(sp_qf[sub] + vi, tp2_base[0], ofs, tp2_err[0], st) != 0) return false;
        const size_t rb = kv_row_bytes(l1);
        ikf_attn_args pa2 = aa;
        pa2.q = (const float *) sp_qs[sub];
        pa2.r = (const float *) sp_rs[sub];
        pa2.sink = nullptr;
        pa2.gate = nullptr;
        pa2.prep = nullptr;
        pa2.k_cache = (const char *) l1.kc_hi + so * (size_t) l1.cap_hi * rb;
        pa2.v_cache = (const char *) l1.vc_hi + so * (size_t) l1.cap_hi * rb;
        pa2.cap = l1.cap_hi;
        pa2.is_swa = 0;
        pa2.k_lo = spill_c1;
        pa2.k_hi = 0;
        pa2.x_acc = nullptr;
        pa2.x_ml = nullptr;
        pa2.out = nullptr;
        if (!api.attn_partial(&pa2, T, l1.cap_hi, (float *) sp_pa[sub], (float *) sp_pm[sub], st)) return false;
        return api.spill_signal(sp_pf[sub] + vi, tp2_base[0], ofs, st) == 0;
    }

    float * layer(int slot, int ip, float * X, float * Z, int T, const float * msg, const loop_layer * lp, int tap = -1) {
        const Layer & l = L[slot];
        if (!pipe_assert(slot)) IKF_FAIL_NULL;
        const size_t cseq = cseq_of(slot);
        float * const conv_dev = arenas[owner_dev[slot]].conv;
        const bool swa = l.swa;
        // IKF_KV_SPILL: full layers of a spill batch; sp_d1 = device 1's prep / part1 / part2, sp_d0 = device 0's partial
        const bool sp_full = cur_spill && !swa;
        const bool sp_d1 = sp_full && view == 1;
        const bool sp_d0 = sp_full && view == 0;
        const int nq = swa ? 1 : 3;
        const int nh = l.n_head, nkv = l.n_head_kv, hd = l.hd, nr = l.n_rel, nk = l.nk;
        const bool push = ip % block == 0;
        // fused post conv + mix (ikf_post_mix, deferred ffn post conv) for every decode-size batch; IKF_FUSE_T=<t>
        // limits it to T <= t (1 = the old T = 1 only behaviour)
        static const int fuse_t = [] { const char * e = std::getenv("IKF_FUSE_T"); return e ? std::atoi(e) : (ikf_t32_first() ? 32 : 16); }();
        // IKF_FUSE=1: launch-count fusions (prelude block push folded into the first norm); unset = unchanged
        static const bool fuse_cp = [] { const char * e = std::getenv("IKF_FUSE"); return e && std::atoi(e) == 1; }();
        const bool f1 = T <= std::min(fuse_t, ikf_t_fast());
        // per-sequence state: decode-size batches index it on device through MS, larger ones are one host sequence
        const bool use_ms = T <= ikf_t_fast();
        // IKF_WIRE_EMU: by phase (prefill = !use_ms, decode = use_ms). attn scope: full layers, q rows and attn output of
        // the remote q heads. all scope: every layer, attention / MoE inputs and outputs (the wire_all blocks below).
        const int wire_ph = ikf_wire_phase();
        const bool wire_pf  = ikf_wire_codec() > 0 && (wire_ph == 2 || (wire_ph == 0 ? !use_ms : use_ms));
        const bool wire_all = wire_pf && ikf_wire_scope() == 1;
        const bool wire_att = wire_pf && !wire_all && !swa;
        const int  wire_q0  = (nkv > 0 ? nh / nkv : 1) * ikf_wire_heads();   // first remote q head
        const int32_t * ms = use_ms ? MS : nullptr;
        const size_t so = use_ms ? 0 : (size_t) cur_seq;
        float * const lconv = l.conv + so * cseq;
        stage_on = diff_active && cur_visit == visit_for_stage();
        if (stage_on) {   // the visit's inputs that are not weights (weights: the checksums)
            diff_stage("conv", lconv, 1, std::min<size_t>(cseq, 4096), false);
            // a KV LUT is 16 bytes (LUT_BYTES in mt_turbo_fp8_lut_registry.cu): 4 words, not 16
            diff_stage("lutk", l.lutk, 1, 4, true);
            diff_stage("lutv", l.lutv, 1, 4, true);
            diff_stage("arq", l.attn_res_query ? l.attn_res_query->data : nullptr, 1, (size_t) D, false);
            diff_stage("qq", l.qq, 3, (size_t) D, false);
            diff_stage("pos", POS, 1, (size_t) T, true);
            diff_stage("ms", MS, 1, (size_t) 3 * IKF_MS_T, true);
            diff_stage("tok", TOK, 1, (size_t) T, true);
            if (msg) diff_stage("msg", msg, 1, (size_t) 4 * D, false);   // this visit's loop message (4 blocks, first row each)
            if (nb > 0) diff_stage("BS0", BS[0], T, (size_t) D, false);   // first attention-residual block
            if (api.rt_ptr_device) {
                LLAMA_LOG_WARN("IKF_PIPE_DIFF visit %d (slot %d) lut devices: k %d v %d, current %d\n", cur_visit, slot,
                               api.rt_ptr_device(l.lutk), api.rt_ptr_device(l.lutv), api.rt_get_device ? api.rt_get_device() : -1);
            }
            if (l.qq && l.attn_res_query) {   // qq rows must be 3x attn_res_query (copied on device 1 through the host)
                std::vector<float> q3((size_t) 3 * D), a1((size_t) D);
                const bool ok = api.memcpy(q3.data(), l.qq, q3.size() * sizeof(float), 1, st) == 0 &&
                                api.memcpy(a1.data(), l.attn_res_query->data, a1.size() * sizeof(float), 1, st) == 0;
                size_t bad = 0;
                for (int j = 0; ok && j < 3; ++j) {
                    bad += std::memcmp(q3.data() + (size_t) j * D, a1.data(), (size_t) D * sizeof(float)) != 0;
                }
                LLAMA_LOG_WARN("IKF_PIPE_DIFF visit %d qq vs 3 x attn_res_query: %zu of 3 rows differ\n", cur_visit, bad);
            }
        }
        // IKF_VR_SWASTAGE: SWA visits of a single-sequence prefill chunk use the staging ring (sequence 0, cap_st rows)
        // (a sub-chunk of <= IKF_MS_T rows reads the MS table, which names cur_seq: the base is biased back by its offset)
        const bool stg = swa && cur_stage;
        const int kcap = stg ? l.cap_st : l.cap;
        const size_t kvo = stg ? 0 : so * (size_t) l.cap * kv_row_bytes(l);
        const size_t stg_bias = stg && use_ms ? (size_t) cur_seq * (size_t) l.cap_st * kv_row_bytes(l) : 0;
        void * const lkc = (char *) (stg ? l.stg_k : l.kc) + kvo - stg_bias;
        void * const lvc = (char *) (stg ? l.stg_v : l.vc) + kvo - stg_bias;
        if (stage_on) {   // the slot's K / V cache words (sequence 0, first rows)
            diff_stage("KV.k", lkc, 1, 64, true);
            diff_stage("KV.v", lvc, 1, 64, true);
        }

        if (pend.on && pend.out != X && !flush_pend()) IKF_FAIL_NULL;

        // SWA layers share one normed input, except on loop passes where the q/k/v controllers make them differ
        const bool shared_in = swa && !msg;
        float * in[3] = { N0, shared_in ? N0 : N1, shared_in ? N0 : N2 };
        bool pushed = false;   // block push already stored by a fused mix
        bool serial_proj = false;   // IKF_CTRL_SERIAL: the q / k / v projections ran with their controllers (no dense below)
        // IKF_CTRL_SERIAL: projection group i (0 q, 1 k, 2 v) of the normed input inp, run right after its controller
        auto serial_group = [&](int i, const float * inp) -> bool {
            ikf_seg gs[4];
            int gn = 0;
            if (i == 0) {   // q group: wq, attn_rel, attn_sink, wqkv_gate (input 0)
                gs[gn++] = seg(l.wq, nh * hd, D, inp, D, Qr, nh * hd);
                gs[gn++] = seg(l.attn_rel, nr * nh, D, inp, D, Rr, nr * nh);
                gs[gn++] = seg(l.attn_sink_proj, nh, D, inp, D, SK, nh);
                gs[gn++] = seg(l.wqkv_gate, nh * hd, D, inp, D, G, nh * hd);
            } else if (i == 1) {   // k group: wk, k conv (input 1)
                gs[gn++] = seg(l.wk, nkv * hd, D, inp, D, Kr, nkv * hd);
                if (!swa) gs[gn++] = seg(l.attn_k_conv_proj, nconv * nkv, D, inp, D, KD, nconv * nkv);
            } else {   // v group: wv, v conv (input 2)
                gs[gn++] = seg(l.wv, nkv * hd, D, inp, D, Vr, nkv * hd);
                if (!swa) gs[gn++] = seg(l.attn_v_conv_proj, nconv * nkv, D, inp, D, VD, nconv * nkv);
            }
            return dense(gs, gn, T);
        };
        // the block push copies this visit's input: fused into the mix when the input is pending (decode)
        float * push_dst = (push && nb < bs_n - 1) ? BS[nb] : nullptr;
        if (l.attn_res_query) {
            const float * states[IKF_MAX_STATES];
            int ns = 0;
            for (int i = 0; i < nb; ++i) states[ns++] = BS[i];
            states[ns++] = X;
            const float * q_query = (const float *) l.attn_res_query->data;
            const bool fuse = f1 && pend.on;
            if (!msg) {
                float * normed[3] = { N0, N1, N2 };
                const float * norms[3] = { swa ? (const float *) l.attn_norm->data : nullptr, nullptr, nullptr };
                if (!swa) {
                    norms[0] = (const float *) l.attn_q_inp_norm->data;
                    norms[1] = (const float *) l.attn_k_inp_norm->data;
                    norms[2] = (const float *) l.attn_v_inp_norm->data;
                }
                if (ctrl_serial && T > IKF_MS_T && !swa) {
                    // IKF_CTRL_SERIAL: the q / k / v inputs one at a time (mix_rms of query i into N0), each with its group
                    serial_proj = true;
                    if (!flush_pend()) IKF_FAIL_NULL;
                    static const bool n16_env_m = [] { const char * e = std::getenv("IKF_NORM16"); return !e || std::atoi(e) != 0; }();
                    const bool n16 = n16_env_m && pair16_on(T) && !wire_all;
                    for (int i = 0; i < 3; ++i) {
                        float * const nn[1] = { n16 ? (float *) ((uintptr_t) N0 | 1u) : N0 };
                        const float * nw[1] = { norms[i] };
                        if (!api.mix_rms(states, ns, q_query + (size_t) i * D, 1, nullptr, nn, nw, eps, T, D, st)) IKF_FAIL_NULL;
                        const float * inp = n16 ? (const float *) ((uintptr_t) N0 | 1u) : N0;
                        if (wire_all && !wire_rt(N0, T, D, D)) IKF_FAIL_NULL;
                        if (!serial_group(i, inp)) IKF_FAIL_NULL;
                    }
                } else if (fuse) {
                    pushed = push && push_dst;
                    if (!post_mix_pend(states, ns, q_query, nq, nullptr, nullptr, nullptr, normed, norms,
                                       push ? push_dst : nullptr)) IKF_FAIL_NULL;
                } else {
                    if (!flush_pend()) IKF_FAIL_NULL;
                    // G101 norm16 for the plain mix: the q/k/v normed rows as bf16 (tag), read by the projections only
                    static const bool n16_env = [] { const char * e = std::getenv("IKF_NORM16"); return !e || std::atoi(e) != 0; }();
                    const size_t td = (size_t) T * D;
                    const bool mn16 = n16_env && pair16_on(T) && !wire_all && N1 == N0 + td && N2 == N0 + 2 * td;
                    float * normed16[3];
                    for (int j = 0; j < 3; ++j) normed16[j] = mn16 ? (float *) ((uintptr_t) normed[j] | 1u) : normed[j];
                    if (!api.mix_rms(states, ns, q_query, nq, nullptr, normed16, norms, eps, T, D, st)) {
                        IKF_FAIL_NULL;
                    }
                    if (mn16) {
                        for (int j = 0; j < 3; ++j) in[j] = (float *) ((uintptr_t) in[j] | 1u);
                    }
                }
            } else {
                // raw mixes of q, k, v stacked as [3][T][D] (M0 is the base) and the pair rows of the controllers
                float * mixed[3] = { M0, M1, M2 };
                const float * qq = swa ? l.qq : q_query;
                const float * norms[3] = {
                    swa ? (const float *) l.attn_norm->data : (const float *) l.attn_q_inp_norm->data,
                    swa ? (const float *) l.attn_norm->data : (const float *) l.attn_k_inp_norm->data,
                    swa ? (const float *) l.attn_norm->data : (const float *) l.attn_v_inp_norm->data,
                };
                // IKF_CTRL_SERIAL (T > IKF_MS_T, so never fused: f1): each controller is mixed, controlled and projected
                // in turn (its raw mix and pair rows in M0 / PAIR), then the projection group of its input follows.
                if (ctrl_serial && T > IKF_MS_T) {
                    serial_proj = true;
                    if (!flush_pend()) IKF_FAIL_NULL;
                    static const bool n16_env_s = [] { const char * e = std::getenv("IKF_NORM16"); return !e || std::atoi(e) != 0; }();
                    const size_t td = (size_t) T * D;
                    const bool n16 = n16_env_s && pair16_on(T) && !wire_all;   // N is one buffer here (no stride check)
                    float * const mixed1[1] = { M0 };
                    for (int i = 0; i < 3; ++i) {
                        const float * msg_i = msg + (size_t) i * td;
                        if (!api.mix_pair(states, ns, qq + (size_t) i * D, 1, msg_i, mixed1, pair_out(T), T, D, st)) IKF_FAIL_NULL;
                        want_n16 = n16;
                        got_n16 = false;
                        if (!control(M0, msg_i, *lp, i, norms[i], N0, T, true)) IKF_FAIL_NULL;
                        want_n16 = false;
                        const float * inp = N0;
                        if (got_n16) inp = (const float *) ((uintptr_t) N0 | 1u);
                        got_n16 = false;
                        if (wire_all && !wire_rt(N0, T, D, D)) IKF_FAIL_NULL;
                        if (!serial_group(i, inp)) IKF_FAIL_NULL;
                    }
                    want_n16 = false;
                } else if (fuse) {
                    pushed = push && push_dst;
                    if (!post_mix_pend(states, ns, qq, 3, msg, mixed, PAIR, nullptr, nullptr,
                                       push ? push_dst : nullptr)) IKF_FAIL_NULL;
                } else {
                    if (!flush_pend()) IKF_FAIL_NULL;
                    if (!api.mix_pair(states, ns, qq, 3, msg, mixed, pair_out(T), T, D, st)) IKF_FAIL_NULL;
                }
                // block push of this visit's input (X is unchanged until the visit output): folded into the fused
                // controller launch when IKF_CTRL_FUSED is on, else copied after it (same order as the push below)
                const bool cp_fold = push && !pushed && nb < bs_n - 1 && ctrl_fused_on;
                if (cp_fold) { cp_src = X; cp_dst = BS[nb]; cp_n = (int64_t) T * D; }
                {
                    static const bool n16_env = [] { const char * e = std::getenv("IKF_NORM16"); return !e || std::atoi(e) != 0; }();
                    const size_t td = (size_t) T * D;
                    want_n16 = n16_env && pair16_on(T) && !wire_all && N1 == N0 + td && N2 == N0 + 2 * td;
                    got_n16 = false;
                }
                const bool qkv_ok = serial_proj || control_qkv(M0, msg, *lp, norms, swa, N0, T, true);
                want_n16 = false;
                if (!qkv_ok) {
                    IKF_FAIL_NULL;
                }
                if (got_n16) {   // bf16 rows: the projection inputs below read them through the tag
                    for (int j = 0; j < 3; ++j) in[j] = (float *) ((uintptr_t) in[j] | 1u);
                    got_n16 = false;
                }
                for (int j = 0; !serial_proj && j < 3; ++j) {   // the q / k / v controller pieces of the traced visit (stage_on guards)
                    diff_stage("M0", M0 + (size_t) j * T * D, 1, (size_t) D, false);
                    diff_stage("PAIR", PAIR + (size_t) 2 * j * T * D, 1, (size_t) D, false);
                    diff_stage("GT", GT + (size_t) j * T * gate_rank, 1, (size_t) gate_rank, false);
                    diff_stage("GA", GA + (size_t) j * T * D, 1, (size_t) D, false);
                    diff_stage("GF", GF + (size_t) j * T * D, 1, (size_t) D, false);
                    diff_stage("N", N0 + (size_t) j * T * D, 1, (size_t) D, false);
                }
                if (cp_dst && !cp_done && api.memcpy(cp_dst, cp_src, (size_t) cp_n * sizeof(float), 2, st) != 0) {
                    IKF_FAIL_NULL;
                }
                cp_dst = nullptr;
                cp_src = nullptr;
                cp_done = false;
                if (cp_fold) pushed = true;
            }
        } else {
            // prelude layer 0: no attention-residual mix, plain RMSNorm of the stream
            if (!flush_pend()) IKF_FAIL_NULL;
            const float * nw0 = (const float *) (swa ? l.attn_norm : l.attn_q_inp_norm)->data;
            if (ctrl_serial && T > IKF_MS_T && !swa) {
                // IKF_CTRL_SERIAL: the three input norms of the stream one at a time into N0, each with its group (the
                // block push is the trailing copy below: pushed stays false)
                serial_proj = true;
                const float * pn[3] = { (const float *) l.attn_q_inp_norm->data, (const float *) l.attn_k_inp_norm->data,
                                        (const float *) l.attn_v_inp_norm->data };
                for (int i = 0; i < 3; ++i) {
                    if (!api.rmsnorm(X, pn[i], N0, T, D, eps, st)) IKF_FAIL_NULL;
                    if (wire_all && !wire_rt(N0, T, D, D)) IKF_FAIL_NULL;
                    if (!serial_group(i, N0)) IKF_FAIL_NULL;
                }
            } else if (fuse_cp && push_dst && api.rmsnorm_cp) {
                // IKF_FUSE: the block push of this visit (a copy of X) is written by the first norm launch
                if (!api.rmsnorm_cp(X, nw0, N0, T, D, eps, push_dst, st)) IKF_FAIL_NULL;
                pushed = true;
            } else if (!api.rmsnorm(X, nw0, N0, T, D, eps, st)) {
                IKF_FAIL_NULL;
            }
            if (!swa && !serial_proj) {
                if (!api.rmsnorm(X, (const float *) l.attn_k_inp_norm->data, N1, T, D, eps, st)) IKF_FAIL_NULL;
                if (!api.rmsnorm(X, (const float *) l.attn_v_inp_norm->data, N2, T, D, eps, st)) IKF_FAIL_NULL;
            }
        }

        diff_stage("N0", N0, T, (size_t) D, false);
        if (!serial_proj) {
            diff_stage("N1", N1, T, (size_t) D, false);
            diff_stage("N2", N2, T, (size_t) D, false);
        }
        // IKF_WIRE_EMU all: attention block input (distinct buffers only: a shared SWA input is one buffer)
        if (wire_all && !serial_proj) {
            if (!wire_rt(in[0], T, D, D)) IKF_FAIL_NULL;
            if (in[1] != in[0] && !wire_rt(in[1], T, D, D)) IKF_FAIL_NULL;
            if (in[2] != in[0] && in[2] != in[1] && !wire_rt(in[2], T, D, D)) IKF_FAIL_NULL;
        }

        // layer-input tap: the stream entering this visit. Materialized here on every path (the fused mix above writes
        // the pending post conv into X), so the copy is ordered after it on the stream.
        if (tap >= 0 && !(tp2 && view == 1) && !tap_push(tap_buf(tap), X, (size_t) T * D * sizeof(float))) IKF_FAIL_NULL;

        ikf_seg segs[8];
        int ns = 0;
        segs[ns++] = seg(l.wq, nh * hd, D, in[0], D, Qr, nh * hd);
        segs[ns++] = seg(l.attn_rel, nr * nh, D, in[0], D, Rr, nr * nh);
        segs[ns++] = seg(l.attn_sink_proj, nh, D, in[0], D, SK, nh);
        segs[ns++] = seg(l.wqkv_gate, nh * hd, D, in[0], D, G, nh * hd);
        // G98: prefill (T > IKF_MS_T) groups the segments by input (k, k conv | v, v conv) so dense() converts each input to bf16
        // once (it reuses only a consecutive same input); decode keeps the old order. Independent outputs: same values.
        static const bool qkv_group = [] { const char * e = std::getenv("IKF_QKV_GROUP"); return !e || std::atoi(e) != 0; }();
        if (qkv_group && !swa && T > IKF_MS_T && !dchunk) {   // not the T <= 32 qkv_prep path below (positional segs[4..7])
            segs[ns++] = seg(l.wk, nkv * hd, D, in[1], D, Kr, nkv * hd);
            segs[ns++] = seg(l.attn_k_conv_proj, nconv * nkv, D, in[1], D, KD, nconv * nkv);
            segs[ns++] = seg(l.wv, nkv * hd, D, in[2], D, Vr, nkv * hd);
            segs[ns++] = seg(l.attn_v_conv_proj, nconv * nkv, D, in[2], D, VD, nconv * nkv);
        } else {
        segs[ns++] = seg(l.wk, nkv * hd, D, in[1], D, Kr, nkv * hd);
        segs[ns++] = seg(l.wv, nkv * hd, D, in[2], D, Vr, nkv * hd);
        if (!swa) {
            segs[ns++] = seg(l.attn_k_conv_proj, nconv * nkv, D, in[1], D, KD, nconv * nkv);
            segs[ns++] = seg(l.attn_v_conv_proj, nconv * nkv, D, in[2], D, VD, nconv * nkv);
        }
        }
        const bool fold_kv = rec_steps && conv_kv && !sp_full;   // IKF_CSFOLD: the prep below writes the K / V steps (not on spill visits)
        ikf_attn_prep_args pa {};
        pa.q = Qr; pa.k = Kr; pa.v = Vr; pa.r = Rr;
        pa.kdyn = swa ? nullptr : KD; pa.vdyn = swa ? nullptr : VD;
        pa.k_conv_w = (const float *) l.attn_k_conv->data; pa.v_conv_w = (const float *) l.attn_v_conv->data;
        pa.q_clip_w = (const float *) l.attn_q_clip->data; pa.rel_clip_w = (const float *) l.attn_rel_clip->data;
        pa.conv_state = lconv;
        pa.k_cache = lkc; pa.v_cache = lvc; pa.cap = kcap; pa.is_swa = swa ? 1 : 0;
        pa.ms = ms; pa.conv_seq = cseq;
        pa.cs = fold_kv ? steps_at(slot) : nullptr;
        pa.cs_seq = (size_t) n_tok * cseq; pa.cs_step = cseq;
        pa.kv_fmt = kv_fmt; pa.k_lut = l.lutk; pa.v_lut = l.lutv; pa.kv_tmp = kvtmp;
        pa.pos = POS;
        pa.q_out = Qo; pa.r_out = Ro;
        pa.n_head = nh; pa.n_head_kv = nkv; pa.hd = hd; pa.n_rel = nr; pa.L = nconv;
        pa.qk_clip = qk_clip; pa.rel_clip = rel_clip; pa.eps_rms = eps; pa.log_scale_alpha = log_alpha;
        pa.log_scale_floor = log_floor;
        // IKF_KV_ROT=1: rotate K (and Q) per head before the ml8_4 quantizer; the LUTs must be fit on rotated K
        static const int kv_rot = [] { const char * e = std::getenv("IKF_KV_ROT"); return e ? std::atoi(e) : 0; }();
        pa.kv_rot = (kv_fmt == IKF_KV_ML8_4) ? kv_rot : 0;
        pa.kv_sc = kv_sc;
        if (sp_d1) {   // IKF_KV_SPILL: full-layer rows p >= spill_c1 are written to device 0 (biased per sequence offset)
            pa.c1 = spill_c1;
            pa.k_hi_cache = (char *) l.kc_hi + so * (size_t) l.cap_hi * kv_row_bytes(l);
            pa.v_hi_cache = (char *) l.vc_hi + so * (size_t) l.cap_hi * kv_row_bytes(l);
            pa.cap_hi = l.cap_hi;
        }
        // IKF_ATT_PREPFOLD: ikf_attn runs the prep (folded into its seg kernel, or as its own launch)
        static const bool pf_env = [] { const char * e = std::getenv("IKF_ATT_PREPFOLD"); return e && std::atoi(e) != 0; }();
        const bool pfold_on = pf_env && !sp_full;   // IKF_KV_SPILL visits: the prep runs as its own launch (c1 routing / split attention)

        // IKF_QKV_PREP=1: the qkv segments in ONE WMMA launch, ordered [KD, VD, rel, k, v, q, sink, gate] (the prep inputs
        // first), with the attention prep folded in (ikf_qkv_prep: the block completing a head runs its prep). The small
        // segments (rel, sink, KD, VD) move from the scalar launch to the WMMA kernel (reordered sums, ~1e-6).
        // IKF_QKV_ALLWMMA=1: the same single launch without the fold, then the prep as usual (numerics reference of the
        // fold). IKF_QKV_PREP_CHECK=1 (debug, eager: IKF_GRAPH_MULTI=0): default route, ALLWMMA + prep, then the fold on the
        // restored state; logs the route diff of the GEMV outputs and the bitwise diff of the fold's outputs.
        static const int qkv_mode = [] {
            const char * c = std::getenv("IKF_QKV_PREP_CHECK"), * p = std::getenv("IKF_QKV_PREP"), * w = std::getenv("IKF_QKV_ALLWMMA");
            return (c && std::atoi(c) == 1) ? 3 : (p && std::atoi(p) == 1) ? 2 : (w && std::atoi(w) == 1) ? 1 : 0;
        }();
        static const bool route_old_q = [] { const char * e = std::getenv("IKF_VERIFY_ROUTE_OLD"); return e && std::atoi(e) == 1; }();
        bool qkv_done = false;
        if (qkv_mode > 0 && T > 16 && T <= 32 && dchunk && !route_old_q && use_ms && !(rec_steps && !fold_kv) && !pfold_on && !sp_full &&
                api.gemv_wmma && api.qkv_prep && slot != dump_slot()) {
            ikf_seg qs[8];
            int qb[8], qr[8], nq = 0;
            auto add = [&](const ikf_seg & g, int b, int r) { qs[nq] = g; qb[nq] = b; qr[nq] = r; nq++; };
            if (!swa) { add(segs[6], nh, nconv); add(segs[7], nh, nconv); }
            add(segs[1], 0, nr);  add(segs[4], nh, hd);  add(segs[5], nh, hd);
            add(segs[0], 0, hd);  add(segs[2], 0, 0);    add(segs[3], 0, 0);
            if (qkv_mode == 1) {
                if (!api.gemv_wmma(qs, nq, T, st)) IKF_FAIL_NULL;
                if (!api.attn_prep(&pa, T, st)) IKF_FAIL_NULL;
                qkv_done = true;
            } else if (qkv_mode == 2) {
                const int r = api.qkv_prep(qs, nq, qb, qr, T, &pa, st);
                if (r == 0) IKF_FAIL_NULL;
                qkv_done = r > 0;
                static bool said = false;
                if (!said) { said = true; LLAMA_LOG_INFO("%s: IKF_QKV_PREP %s (T %d)\n", __func__, qkv_done ? "active" : "not supported", T); }
            } else {
                qkv_done = qkv_check(segs, ns, qs, nq, qb, qr, pa, l, lconv, lkc, lvc, swa, T);
                if (!qkv_done) IKF_FAIL_NULL;
            }
        }
        if (!qkv_done) {
            if (!serial_proj && !dense(segs, ns, T)) IKF_FAIL_NULL;
            diff_stage("Qr", Qr, T, (size_t) nh * hd, false);
            diff_stage("Kr", Kr, T, (size_t) nkv * hd, false);
            diff_stage("Vr", Vr, T, (size_t) nkv * hd, false);
            diff_stage("Rr", Rr, T, (size_t) nr * nh, false);
            diff_stage("SK", SK, T, (size_t) nh, false);
            diff_stage("G", G, T, (size_t) nh * hd, false);
            if (!swa) {
                diff_stage("KD", KD, T, (size_t) nconv * nkv, false);
                diff_stage("VD", VD, T, (size_t) nconv * nkv, false);
            }
            if (rec_steps && !fold_kv) {
                if (conv2_on) {
                    if (!rec_conv2(slot, Kr, Vr, nkv * hd, lconv, T)) IKF_FAIL_NULL;
                } else if (!rec_conv(slot, Kr, nkv * hd, nkv * hd, 0, lconv, T) ||
                           !rec_conv(slot, Vr, nkv * hd, nkv * hd, nkv * hd, lconv, T)) {
                    IKF_FAIL_NULL;
                }
            }
            if (!pfold_on && !api.attn_prep(&pa, T, st)) IKF_FAIL_NULL;
            diff_stage("Qo", Qo, T, (size_t) nh * hd, false);
            diff_stage("Ro", Ro, T, (size_t) nr * nh, false);
        }
        kv_dump(slot, T, nkv * hd);
        if (slot == dump_slot()) { dump("N0", 0, slot, N0, T); dump("N1", 0, slot, N1, T); dump("N2", 0, slot, N2, T); dump("Qo", 0, 0, Qo, T, nh * hd); dump("Ro", 0, 0, Ro, T, nh * nr); dump("SK", 0, 0, SK, T, nh); if (kv_fmt == IKF_KV_BF16) { dump_bf16("Kc", slot, (const uint16_t *) l.kc, T, nkv * hd); dump_bf16("Vc", slot, (const uint16_t *) l.vc, T, nkv * hd); } }

        // IKF_WIRE_EMU attn: remote q heads of Qo (after the prep, before attention)
        if (wire_att && wire_q0 < nh) {
            if (pf_env) {
                LLAMA_LOG_ERROR("%s: IKF_WIRE_EMU does not support IKF_ATT_PREPFOLD\n", __func__);
                IKF_FAIL_NULL;
            }
            if (!wire_rt(Qo + (size_t) wire_q0 * hd, T, nh * hd, (nh - wire_q0) * hd)) IKF_FAIL_NULL;
        }

        ikf_attn_args aa {};
        aa.q = Qo; aa.r = Ro; aa.sink = SK; aa.gate = G;
        aa.rel_bias = (const float *) l.attn_rel_bias->data;
        aa.k_cache = lkc; aa.v_cache = lvc; aa.cap = kcap; aa.is_swa = swa ? 1 : 0;
        aa.ms = ms; aa.multi = (use_ms && (cur_multi || T > 16)) ? 1 : 0;   // T > 16: per-token decode kernels (no WMMA verify kernel past 16)
        // IKF_ATT_FUSE: not on spill visits. Shard (4 kv heads): the segment kernel takes cur_segnt tiles (see ikf_attn_args::seg_nt)
        aa.seg_all = (use_ms && (nkv == 4 ? cur_segfit : cur_segall) && !sp_full) ? 1 : 0;
        aa.seg_nt = nkv == 4 ? cur_segnt : 1;
        aa.prep = pfold_on ? (const void *) &pa : nullptr;
        aa.kv_fmt = kv_fmt; aa.k_lut = l.lutk; aa.v_lut = l.lutv; aa.kv_sc = kv_sc;
        aa.window = swa ? n_swa : n_ctx;
        aa.extent = swa ? n_swa : n_extent_full;
        aa.pos = POS; aa.out = ATT;
        aa.n_head = nh; aa.n_head_kv = nkv; aa.hd = hd; aa.n_rel = nr;
        aa.scale = 1.0f / std::sqrt((float) hd);
        aa.ws = ws_att; aa.ws_bytes = ws_att_bytes;
        // IKF_VR_WSATT (see create): full-attention prefill in row slices. The plan of a full layer depends on n_kv only and
        // every row is independent (per-row pos / q / r / sink / gate / out), so slice rows [r0, r0 + Ts) give the same bits.
        // The prep (pf_env) runs once per call over all rows, so slicing is not used with it; multi-sequence batches neither.
        static const bool vr_wsatt = [] { const char * e = std::getenv("IKF_VR_WSATT"); return e && std::atoi(e) != 0; }();
        if (sp_d1) {
            if (!spill_d1_attn(aa, l, Qo, Ro, T)) IKF_FAIL_NULL;
        } else if (vr_wsatt && !swa && !pfold_on && !aa.multi && !aa.ms && T > vr_attrows()) {
            const int R = vr_attrows();
            for (int r0 = 0; r0 < T; r0 += R) {
                const int Ts = std::min(R, T - r0);
                ikf_attn_args b = aa;
                b.q = Qo + (size_t) r0 * nh * hd;
                b.r = Ro + (size_t) r0 * nh * nr;
                b.sink = SK + (size_t) r0 * nh;
                b.gate = G + (size_t) r0 * nh * hd;
                b.pos = POS + r0;
                b.out = ATT + (size_t) r0 * nh * hd;
                if (!api.attn(&b, Ts, kcap, st)) IKF_FAIL_NULL;
            }
        } else if (!api.attn(&aa, T, kcap, st)) {
            IKF_FAIL_NULL;
        }
        // IKF_KV_SPILL, device 0: partial of device 1's heads over the spill rows, merged on device 1 (its part2)
        if (sp_d0 && !spill_d0_partial(aa, wdev1.L[(size_t) slot], T, so)) IKF_FAIL_NULL;
        diff_stage("ATT", ATT, T, (size_t) nh * hd, false);
        // IKF_WIRE_EMU attn: remote q heads of the attention output (before attn_output)
        if (wire_att && wire_q0 < nh && !wire_rt(ATT + (size_t) wire_q0 * hd, T, nh * hd, (nh - wire_q0) * hd)) IKF_FAIL_NULL;

        ikf_seg wo = seg(l.wo, D, nh * hd, ATT, nh * hd, WO, D);
        if (slot == dump_slot()) dump("ATT", 0, 0, ATT, T, nh * hd);

        // block push: the first layer of a block stores its input and drops the residual
        if (push) {
            if (nb >= bs_n - 1) {
                LLAMA_LOG_ERROR("%s: too many attention-residual blocks for the fast path\n", __func__);
                IKF_FAIL_NULL;
            }
            if (!pushed && api.memcpy(BS[nb], X, (size_t) T * D * sizeof(float), 2, st) != 0) IKF_FAIL_NULL;
            nb++;
        }

        // attention post conv (+residual) and the FFN input mix, optionally controlled by the FFN message
        const float * fstates[IKF_MAX_STATES];
        int nst = 0;
        for (int i = 0; i < nb; ++i) fstates[nst++] = BS[i];
        fstates[nst++] = Y;
        const float * fq = (const float *) l.ffn_res_query->data;
        const float * fmsg = msg ? msg + (size_t) 3 * T * D : nullptr;
        // IKF_CONV_FOLD: the WO steps are written by the post mix below (f1 only); the other paths record them here
        const bool fold_wo = rec_steps && conv_fold && f1;
        float * const wo_cs = fold_wo ? steps_at(slot) : nullptr;
        // IKF_WO_PMA: the WO GEMV runs inside the post conv + mix below (no WO dense launch). -1: not supported for this
        // shape (nothing launched), the dense WO and the plain post mix run as before.
        bool wo_done = false;
        // IKF_WO_PMA_CHECK=1 (debug): run the WO_PMA path into scratch copies (conv state snapshot / restore), then the
        // plain path as usual, and log the max abs difference of Y, the mix outputs and the conv history.
        static const bool pma_check = [] { const char * e = std::getenv("IKF_WO_PMA_CHECK"); return e && std::atoi(e) == 1; }();
        bool pma_cmp = false;
        const size_t conv_bytes = (size_t) n_seq * cseq * sizeof(float);
        static float *pc_cs0 = nullptr, *pc_csp = nullptr, *pc_y = nullptr, *pc_a = nullptr, *pc_b = nullptr;
        const bool pma_chk_t = pma_check && T >= 4 && T <= 32;   // the WO_PMA route needs T >= 4 (eager with IKF_GRAPH_MULTI=0)
        if (pma_chk_t && wo_pma && !pc_cs0) {
            pc_cs0 = (float *) api.rt_malloc(conv_bytes);
            pc_csp = (float *) api.rt_malloc(conv_bytes);
            pc_y = (float *) api.rt_malloc((size_t) 32 * D * sizeof(float));
            pc_a = (float *) api.rt_malloc((size_t) 32 * D * sizeof(float));
            pc_b = (float *) api.rt_malloc((size_t) 3 * 32 * 2 * D * sizeof(float));
        }
        if (wo_pma && f1 && !wire_all && slot != dump_slot() && (!rec_steps || fold_wo)) {
            if (pma_chk_t) api.memcpy(pc_cs0, conv_dev, conv_bytes, 2, st);
            int fr;
            if (!msg) {
                float * normed[1] = { NF };
                const float * nw[1] = { (const float *) l.ffn_norm->data };
                fr = api.wo_post_mix(&wo, 1, WO, (const float *) l.attn_post_conv->data, lconv, 2 * nk, nsconv, nconv,
                                     push ? nullptr : X, Y, nullptr, fstates, nst, fq, 1, nullptr, nullptr, normed, nw,
                                     nullptr, eps, ms, cseq, T, D, wo_cs, (size_t) n_tok * cseq, cseq, st);
            } else {
                float * mixed[1] = { MF };
                fr = api.wo_post_mix(&wo, 1, WO, (const float *) l.attn_post_conv->data, lconv, 2 * nk, nsconv, nconv,
                                     push ? nullptr : X, Y, nullptr, fstates, nst, fq, 1, fmsg, mixed, nullptr, nullptr,
                                     PAIR, eps, ms, cseq, T, D, wo_cs, (size_t) n_tok * cseq, cseq, st);
            }
            if (fr == 0) IKF_FAIL_NULL;
            wo_done = fr > 0;
            if (pma_chk_t && wo_done) {
                api.memcpy(pc_y, Y, (size_t) T * D * sizeof(float), 2, st);
                if (!msg) api.memcpy(pc_a, NF, (size_t) T * D * sizeof(float), 2, st);
                else { api.memcpy(pc_a, MF, (size_t) T * D * sizeof(float), 2, st);
                       api.memcpy(pc_b, PAIR, (size_t) T * 2 * D * sizeof(float), 2, st); }
                api.memcpy(pc_csp, conv_dev, conv_bytes, 2, st);
                api.memcpy(conv_dev, pc_cs0, conv_bytes, 2, st);   // restore: the plain path runs on the same state
                wo_done = false;
                pma_cmp = true;
            }
        }
        if (!wo_done) {
            if (!dense(&wo, 1, T)) IKF_FAIL_NULL;
            diff_stage("WO", WO, T, (size_t) D, false);
            if (slot == dump_slot()) dump("WO", 0, 0, WO, T);
        }
        // IKF_TP=2: this card's heads gave a partial attention output projection; both cards continue with the sum
        if (tp2 && !tp2_xchg(0, WO, T)) IKF_FAIL_NULL;
        // IKF_WIRE_EMU all: attention block output before the residual (post conv) add
        if (wire_all && !wire_rt(WO, T, D, D)) IKF_FAIL_NULL;
        if (rec_steps && !fold_wo && !rec_conv(slot, WO, D, D, 2 * nk, lconv, T)) IKF_FAIL_NULL;
        if (f1) {
            // post conv of the attention output (WO -> Y) fused with the FFN mix
            if (!msg) {
                float * normed[1] = { NF };
                const float * nw[1] = { (const float *) l.ffn_norm->data };
                const bool ok = wo_done ? true : wo_cs
                    ? api.post_mix_cs(WO, (const float *) l.attn_post_conv->data, lconv, 2 * nk, nsconv, nconv,
                                      push ? nullptr : X, Y, nullptr, fstates, nst, fq, 1, nullptr, nullptr, normed, nw,
                                      nullptr, eps, ms, cseq, T, D, wo_cs, (size_t) n_tok * cseq, cseq, st)
                    : api.post_mix(WO, (const float *) l.attn_post_conv->data, lconv, 2 * nk, nsconv, nconv,
                                   push ? nullptr : X, Y, nullptr, fstates, nst, fq, 1, nullptr, nullptr, normed, nw,
                                   nullptr, eps, ms, cseq, T, D, st);
                if (!ok) {
                    IKF_FAIL_NULL;
                }
            } else {
                float * mixed[1] = { MF };
                const bool ok = wo_done ? true : wo_cs
                    ? api.post_mix_cs(WO, (const float *) l.attn_post_conv->data, lconv, 2 * nk, nsconv, nconv,
                                      push ? nullptr : X, Y, nullptr, fstates, nst, fq, 1, fmsg, mixed, nullptr, nullptr,
                                      PAIR, eps, ms, cseq, T, D, wo_cs, (size_t) n_tok * cseq, cseq, st)
                    : api.post_mix(WO, (const float *) l.attn_post_conv->data, lconv, 2 * nk, nsconv, nconv,
                                   push ? nullptr : X, Y, nullptr, fstates, nst, fq, 1, fmsg, mixed, nullptr, nullptr,
                                   PAIR, eps, ms, cseq, T, D, st);
                if (!ok) {
                    IKF_FAIL_NULL;
                }
                if (!control(MF, fmsg, *lp, 3, (const float *) l.ffn_norm->data, NF, T, true)) IKF_FAIL_NULL;
            }
        } else {
            if (!api.post_conv(WO, (const float *) l.attn_post_conv->data, lconv, 2 * nk, nsconv, nconv,
                               push ? nullptr : X, Y, ms, cseq, T, D, st)) {
                IKF_FAIL_NULL;
            }
            if (!msg) {
                float * normed[1] = { NF };
                const float * nw[1] = { (const float *) l.ffn_norm->data };
                if (!api.mix_rms(fstates, nst, fq, 1, nullptr, normed, nw, eps, T, D, st)) IKF_FAIL_NULL;
            } else {
                float * mixed[1] = { MF };
                if (!api.mix_pair(fstates, nst, fq, 1, fmsg, mixed, pair_out(T), T, D, st)) IKF_FAIL_NULL;
                if (!control(MF, fmsg, *lp, 3, (const float *) l.ffn_norm->data, NF, T, true)) IKF_FAIL_NULL;
            }
        }

        if (pma_cmp) {
            static int n_cmp = 0;
            api.stream_sync(st);
            auto maxdiff = [&](const float * dev_a, const float * dev_b, size_t n) {
                std::vector<float> ha(n), hb(n);
                api.memcpy(ha.data(), dev_a, n * sizeof(float), 1, st);
                api.memcpy(hb.data(), dev_b, n * sizeof(float), 1, st);
                float mx = 0.0f; size_t at = 0;
                for (size_t i = 0; i < n; ++i) { const float d = std::fabs(ha[i] - hb[i]); if (d > mx) { mx = d; at = i; } }
                return std::make_pair(mx, at);
            };
            const auto dy = maxdiff(pc_y, Y, (size_t) T * D);
            const auto da = maxdiff(pc_a, msg ? MF : NF, (size_t) T * D);
            const auto db = msg ? maxdiff(pc_b, PAIR, (size_t) T * 2 * D) : std::make_pair(0.0f, (size_t) 0);
            const auto dc = maxdiff(pc_csp, conv_dev, (size_t) n_seq * cseq);
            if (n_cmp++ < 24)
                LLAMA_LOG_WARN("IKF_WO_PMA_CHECK slot %d T %d msg %d: Y %.3g@%zu | %s %.3g@%zu | PAIR %.3g@%zu | conv %.3g@%zu\n",
                               slot, T, msg ? 1 : 0, dy.first, dy.second, msg ? "MF" : "NF", da.first, da.second,
                               db.first, db.second, dc.first, dc.second);
        }
        // IKF_WIRE_EMU all: MoE block input (router and experts)
        if (wire_all && !wire_rt(NF, T, D, D)) IKF_FAIL_NULL;
        const int k = l.k, F = l.F;
        if (slot == dump_slot()) { dump("Y", 0, 0, Y, T); dump("NF", 0, 0, NF, T); }
        // decode path with 16 < T <= cap: the T <= 16 router (per-expert-wave kernel) in 16-token chunks; every chunk
        // writes its own rows of RL / RIDS / W / GUP_PTR / DNP_PTR (row stride n_expert or k). IKF_ROUTER_T32=1: one chunk.
        const int rchunk = (dchunk && !router_t32) ? 16 : T;
        // IKF_TP=2: a layer whose experts are not split runs its MoE whole on device 0; device 1 contributes zeros
        const bool tp2_skip = tp2 && view == 1 && !tp2_split[slot];
        for (int t0 = 0; t0 < T && !tp2_skip; t0 += rchunk) {
            const int tc = std::min(rchunk, T - t0);
            diff_stage("NF", NF, T, (size_t) D, false);
            if (!api.router(NF + (size_t) t0 * D, (const float *) l.gate_inp.t->data, RL + (size_t) t0 * n_expert,
                            l.exp_bias ? (const float *) l.exp_bias->data : nullptr,
                            n_expert, k, w_scale, RIDS + (size_t) t0 * k, W + (size_t) t0 * k, (const uint8_t *) l.gu->data,
                            (int64_t) l.gu->nb[2], (const uint8_t *) l.dn->data, (int64_t) l.dn->nb[2],
                            GUP_PTR + (size_t) t0 * k, DNP_PTR + (size_t) t0 * k, tc, D, st)) {
                IKF_FAIL_NULL;
            }
        }
        // the router outputs of all chunks, and the expert ids its pointer tables hold (expert = (pointer - base) / stride)
        diff_stage("RL", RL, T, (size_t) n_expert, false);
        diff_stage("RIDS", RIDS, T, (size_t) k, true);
        diff_stage("W", W, T, (size_t) k, false);
        if (stage_on) {
            const size_t np = (size_t) T * k;
            std::vector<uint64_t> gp(np), dp(np);
            const bool ok = api.memcpy(gp.data(), GUP_PTR, np * sizeof(uint64_t), 1, st) == 0 &&
                            api.memcpy(dp.data(), DNP_PTR, np * sizeof(uint64_t), 1, st) == 0;
            if (ok) {
                std::vector<float> rec(2 * np);
                const uint64_t gb = (uint64_t) (uintptr_t) l.gu->data, db = (uint64_t) (uintptr_t) l.dn->data;
                for (size_t i = 0; i < np; ++i) {
                    const int32_t ge = (int32_t) ((gp[i] - gb) / (uint64_t) l.gu->nb[2]);
                    const int32_t de = (int32_t) ((dp[i] - db) / (uint64_t) l.dn->nb[2]);
                    std::memcpy(&rec[i], &ge, sizeof(float));
                    std::memcpy(&rec[np + i], &de, sizeof(float));
                }
                stage_rec.push_back(StageRec { "EXID", true, std::move(rec) });
            }
        }
        // IKF_ROUTE_DUMP (eager dumped batch, see run_chunk): this visit's top-8 per row, read back before the MoE
        if (rd_on) {
            static bool rd_warned = false;
            if (k != 8) {
                if (!rd_warned) LLAMA_LOG_WARN("%s: IKF_ROUTE_DUMP needs top-8 routing (k=%d): not dumped\n", __func__, k);
                rd_warned = true;
            } else {
                const size_t na = (size_t) T * k;
                std::vector<int32_t> ids(na);
                if (api.memcpy(ids.data(), RIDS, na * sizeof(int32_t), 1, st) != 0) IKF_FAIL_NULL;
                if (api.stream_sync(st) != 0) IKF_FAIL_NULL;
                const int32_t hdr[3] = { g_rd_step, rd_visit, T };
                route_dump_i32(hdr, 3);
                route_dump_i32(ids.data(), na);
            }
        }
        rd_visit++;
        if ((lk.on || pf_on) && !visit_hook(NF, T, k)) IKF_FAIL_NULL;
        // IKF_ROUTE_STATS=1 (debug, needs eager batches: IKF_GRAPH_MULTI=0): distinct experts per visit for 2..16 tokens
        static const bool route_stats = std::getenv("IKF_ROUTE_STATS") != nullptr;
        if (route_stats && T > 1 && T <= 16) {
            static long n_vis = 0, n_pairs = 0, n_dist = 0;
            static std::vector<int> pass_sets;
            std::vector<int32_t> ids((size_t) T * k);
            api.memcpy(ids.data(), RIDS, ids.size() * sizeof(int32_t), 1, st);
            api.stream_sync(st);
            std::vector<char> seen(n_expert, 0);
            int d = 0;
            for (int32_t e : ids) if (e >= 0 && e < n_expert && !seen[e]) { seen[e] = 1; ++d; }
            n_vis++; n_pairs += (long) ids.size(); n_dist += d;
            if (n_vis % 4800 == 0) {
                fprintf(stderr, "IKF_ROUTE_STATS T=%d: %ld visits, %.2f pairs/visit, %.2f distinct experts/visit\n", T, n_vis,
                               (double) n_pairs / n_vis, (double) n_dist / n_vis);
            }
        }
        // IKF_PREFETCH: join this visit's prefetch (forked after the previous visit's MoE) before its MoE
        if (pf_pending && !pf_join()) IKF_FAIL_NULL;
        // IKF_PREFETCH_ORACLE: this visit's actual routed experts prefetched on the main stream (measurement)
        if (oracle_on && !oracle_prefetch(slot, T, k)) IKF_FAIL_NULL;
        // small multi-token batches (spec verify): the per-(token,slot) matvec re-reads every expert per pair; from
        // T >= IKF_MOE_GROUPED_T (default 0 = off: fails at T=16, ~1% gain at T=8, 2026-11-23) use the expert-grouped radiance kernels, which read each routed expert once
        static const int moe_grouped_t = [] { const char * e = std::getenv("IKF_MOE_GROUPED_T"); return e ? std::atoi(e) : 0; }();
        // IKF_MOE_GRP=<t>: T in [t, 16] runs the expert-grouped GEMV (ikf_moe_grouped: each distinct expert of the batch
        // read once for all its tokens, fp32 activations as the per-pair kernels; multi-sequence decode)
        static const int moe_grp_t = [] { const char * e = std::getenv("IKF_MOE_GRP"); return e ? std::atoi(e) : 0; }();
        // IKF_MOE_WMMA_T=<t> (default 6; 0 = off): T in [t, 16] runs the expert-grouped WMMA MoE (ikf_moe_wmma)
        static const int moe_wmma_t = [] { const char * e = std::getenv("IKF_MOE_WMMA_T"); return e ? std::atoi(e) : 6; }();
        // IKF_MOE_DEDUP=1 (default off): T in [2, 16] runs the expert-dedup MoE (ikf_moe_dedup), ahead of the others
        static const bool moe_dedup_on = [] { const char * e = std::getenv("IKF_MOE_DEDUP"); return e && std::atoi(e) == 1; }();
        // IKF_VERIFY_ROUTE_OLD=1: 16 < T <= cap MoE in 16-token chunks as before (A/B)
        static const bool route_old = [] { const char * e = std::getenv("IKF_VERIFY_ROUTE_OLD"); return e && std::atoi(e) == 1; }();
        // IKF_FOLD_COMBINE=1: the combine of a single WMMA MoE whose output is the deferred ffn post conv (pend.x = MO)
        // is left to the post mix that consumes it (rfp_moe_take_fold). Not with recorded steps (they read MO here), dumps.
        static const bool fold_comb = [] { const char * e = std::getenv("IKF_FOLD_COMBINE"); return e && std::atoi(e) == 1; }();
        // two cards: the last device-0 MoE (visit pipe_S - 1) is never deferred: its consumer runs on device 1
        // IKF_EXPERT_SPLIT: decode-size WMMA visits run their experts on both devices (xs_moe); other sizes stay on device 0
        const bool xs_now = xs_on && api.moe_wmma_x && moe_wmma_t > 0 && T >= moe_wmma_t && T <= XS_TMAX && T * k <= XS_PMAX && !route_old;
        // IKF_TP=1 (P8a): decode-size WMMA visits of split layers run their pairs on both slices of the F split (tp_moe);
        // unsplit layers (tp_F0 == 0) and other sizes take the normal path
        const bool tp_now = tp_on && tp_F0[slot] > 0 && api.moe_wmma && moe_wmma_t > 0 && T >= moe_wmma_t && T <= XS_TMAX && T * k <= XS_PMAX && !route_old;
        const bool defer_mo = fold_comb && f1 && !wire_all && !sp_full && api.moe_defer && api.moe_flush && (!rec_steps || conv_fold) && slot != dump_slot() &&
                              !(two_card && cur_visit == pipe_S - 1) && !xs_now && !tp_now && !tp2;
        // IKF_TP_STREAM=3: only device 0 streams (its MoE emits units as chunks finish); device 1 runs the chunk-major v2 exchange
        const bool tp2_streamed = tp2 && tp2_stream && !tp2_skip && (tp2_stream_mode != 3 || view == 0);
        if (tp2_streamed && !tp2_stream_arm(T)) IKF_FAIL_NULL;
        // IKF_TP=2: the MoE combine is left pending and folded into the MoE exchange's encode (IKF_TP_FOLD=0: off)
        static const bool tp2_fold_env = [] { const char * e = std::getenv("IKF_TP_FOLD"); return !e || std::atoi(e) != 0; }();
        const bool tp2_fold = tp2 && !tp2_streamed && !tp2_skip && tp2_fold_env && api.tp_xchg_moe && api.moe_defer;
        const bool defer_any = defer_mo || tp2_fold;
        if (tp2_skip) {
            if (api.memset(MO, 0, (size_t) T * D * sizeof(float), st) != 0) IKF_FAIL_NULL;
        } else if (tp_now) {
            if (!tp_moe(slot, NF, W, RIDS, MO, T, st)) IKF_FAIL_NULL;
        } else if (xs_now) {
            if (!xs_moe(slot, NF, W, RIDS, GUP_PTR, DNP_PTR, MO, T, st)) IKF_FAIL_NULL;
        } else if (dchunk && !route_old && api.moe_wmma && moe_wmma_t > 0 && T >= moe_wmma_t && T * k <= 256) {
            // decode path with 16 < T <= cap: one expert-grouped WMMA MoE over all T tokens (each routed expert read once)
            if (defer_any) api.moe_defer(1);
            const bool ok_mo = api.moe_wmma(l.etype, GUP_PTR, DNP_PTR, NF, W, k, D, F, situ_beta, situ_lb, MO, 0, T, st);
            if (defer_any) api.moe_defer(0);
            if (!ok_mo) IKF_FAIL_NULL;
        } else if (dchunk) {
            // decode path with 16 < T <= cap: the T <= 16 MoE kernels, one 16-token chunk at a time (tables, activations,
            // route weights, H scratch and outputs are all offset by the chunk's first row)
            for (int t0 = 0; t0 < T; t0 += 16) {
                const int tc = std::min(16, T - t0);
                const uint8_t ** gp = GUP_PTR + (size_t) t0 * k;
                const uint8_t ** dp = DNP_PTR + (size_t) t0 * k;
                float * nf = NF + (size_t) t0 * D, * w = W + (size_t) t0 * k, * mo = MO + (size_t) t0 * D;
                float * h = H + (size_t) t0 * k * F;
                if (api.moe_wmma && moe_wmma_t > 0 && tc >= moe_wmma_t) {
                    if (!api.moe_wmma(l.etype, gp, dp, nf, w, k, D, F, situ_beta, situ_lb, mo, 0, tc, st)) IKF_FAIL_NULL;
                } else {
                    if (!api.moe_gate_up(l.etype, gp, nf, w, k, D, F, situ_beta, situ_lb, h, tc, st)) IKF_FAIL_NULL;
                    if (!api.moe_down(l.etype, dp, h, k, F, D, mo, 0, tc, st)) IKF_FAIL_NULL;
                }
            }
        } else if (moe_dedup_on && api.moe_dedup && T >= 2 && T <= 16 && k <= 8) {
            static bool dedup_announced = false;
            if (!dedup_announced) { dedup_announced = true; fprintf(stderr, "IKF_MOE_DEDUP active\n"); }
            if (!api.moe_dedup(l.etype, GUP_PTR, DNP_PTR, NF, W, k, D, F, situ_beta, situ_lb, H, MO, 0, T, st)) IKF_FAIL_NULL;
        } else if (T <= 16 && api.moe_wmma && moe_wmma_t > 0 && T >= moe_wmma_t) {
            if (defer_any) api.moe_defer(1);
            const bool ok_mo = api.moe_wmma(l.etype, GUP_PTR, DNP_PTR, NF, W, k, D, F, situ_beta, situ_lb, MO, 0, T, st);
            if (defer_any) api.moe_defer(0);
            if (!ok_mo) IKF_FAIL_NULL;
        } else if (T <= 16 && moe_grp_t > 0 && T >= moe_grp_t) {
            if (!api.moe_grouped(l.etype, GUP_PTR, DNP_PTR, NF, W, k, D, F, situ_beta, situ_lb, H, MO, 0, T, st)) IKF_FAIL_NULL;
        } else if (T <= 16 && (T < moe_grouped_t || moe_grouped_t <= 0)) {
            if (!api.moe_gate_up(l.etype, GUP_PTR, NF, W, k, D, F, situ_beta, situ_lb, H, T, st)) IKF_FAIL_NULL;
            if (!api.moe_down(l.etype, DNP_PTR, H, k, F, D, MO, 0, T, st)) IKF_FAIL_NULL;
        } else if (!moe_prefill(l, k, F, T)) {
            IKF_FAIL_NULL;
        }

        // IKF_TP=2: partial MoE output (this card's F slice, or zeros / the whole MoE for unsplit layers) -> the sum
        if (tp2 && !(tp2_streamed ? tp2_recv(MO, T) : tp2_xchg(1, MO, T))) IKF_FAIL_NULL;
        // IKF_WIRE_EMU all: MoE block output before the residual (post conv) add
        if (wire_all && !wire_rt(MO, T, D, D)) IKF_FAIL_NULL;
        if (slot == dump_slot()) dump("MO", 0, 0, MO, T);
        // IKF_PREFETCH: fork the prefetch of the next visit's predicted experts (joined before that visit's MoE)
        if (pf_on && !pf_fork_next(T)) IKF_FAIL_NULL;
        // IKF_CONV_FOLD: the MO steps are written by the deferred post mix (pend.cs); flush_pend records them otherwise
        const bool fold_mo = rec_steps && conv_fold && f1;
        if (rec_steps && !fold_mo && !rec_conv(slot, MO, D, D, 2 * nk + D, lconv, T)) IKF_FAIL_NULL;
        if (f1 && !no_fuse_post) {
            // ffn post conv (+residual Y) is deferred: fused into the next visit's mix or the head
            pend.on = true; pend.cseq = cseq; pend.x = MO; pend.w = (const float *) l.ffn_post_conv->data; pend.st = lconv;
            pend.ch_off = 2 * nk + D; pend.L = nconv; pend.res = Y; pend.out = Z; pend.T = T;
            pend.cs = fold_mo ? steps_at(slot) : nullptr;
            pend.cs_seq = (size_t) n_tok * cseq; pend.cs_step = cseq;
            return Z;
        }
        diff_stage("GUP", GUP, T, (size_t) k * 2 * F, false);   // gate/up output per pair
        diff_stage("DN", DN, T, (size_t) k * D, false);         // down output per pair, before the combine
        diff_stage("MO", MO, T, (size_t) D, false);
        if (!api.post_conv(MO, (const float *) l.ffn_post_conv->data, lconv, 2 * nk + D, nsconv, nconv, Y, Z, ms, cseq,
                           T, D, st)) {
            IKF_FAIL_NULL;
        }
        diff_stage("Z", Z, T, (size_t) D, false);
        return Z;
    }

    int mt_pick(int T) const {
        static const int mt_max1 = [] {
            const char * e = std::getenv("RDNA4_NVFP4_RADIANCE_MT_MAX1");
            const int v = e ? std::atoi(e) : 0;
            return v >= 1 ? v : 255;
        }();
        return T <= mt_max1 ? 1 : 4;
    }

    // IKF_VR_WSMOE: the MoE workspace (both GEMMs, both MT values, both weight types) fits the H region (T * k_max * F * 4 bytes)
    // for every row count 1..T_max; the prefill sub-chunk views use the same H rows, so every call they make is covered
    bool wsmoe_alias_fits(int T_max, int F) {
        for (int t = 1; t <= T_max; ++t) {
            const size_t hb = (size_t) t * k_max * F * sizeof(float);
            for (int mt : { 1, 4 }) {
                const size_t m = std::max({ api.radiance_ws(n_expert, k_max, t, 2 * F, D, mt), api.radiance_ws(n_expert, k_max, t, D, F, mt),
                                            api.ml8_ws(n_expert, k_max, t, 2 * F, D, mt), api.ml8_ws(n_expert, k_max, t, D, F, mt) });
                if (m > hb) return false;
            }
        }
        return true;
    }

    // Prefill MoE (T > 16): radiance grouped GEMMs, SITU with the route weight, top-k combine.
    bool moe_prefill(const Layer & l, int k, int F, int T) {
        const bool nv = l.etype != 1;   // NVFP4 (C1 or W16 order: the radiance kernels read RDNA4_NVFP4_W16 themselves)
        const int mt  = mt_pick(T);
        size_t ws_gu = nv ? api.radiance_ws(n_expert, k, T, 2 * F, D, mt) : api.ml8_ws(n_expert, k, T, 2 * F, D, mt);
        size_t ws_dn = nv ? api.radiance_ws(n_expert, k, T, D, F, mt) : api.ml8_ws(n_expert, k, T, D, F, mt);
    // IKF_VR_WSMOE (no ws_moe buffer, ws_moe == nullptr): gate-up workspace = H (written by SITU after the gate-up GEMM),
        // down workspace = GUP (dead after SITU). The fused SITU down call reads GUP as its input, so it takes H instead.
        static const bool situ_fold = [] { const char * e = std::getenv("IKF_MOE_SITU_FOLD"); return !e || std::atoi(e) != 0; }();
        // large T: the LDS-tiled prefill kernels (port of r9700-stack r9k_moe_4bit_prefill; same blobs and tables)
        static const int pf_min = [] { const char * e = std::getenv("IKF_MOE_PF_T"); return e ? std::atoi(e) : 128; }();
        const bool pf = pf_min >= 0 && T > pf_min;
        // IKF_VR_WSMOE2 (create, default on; 0 = off): the prefill kernels take the prefill layout bytes (gate-up: x broadcast, n_tok rows)
        static const bool vr_wsmoe2 = [] { const char * e = std::getenv("IKF_VR_WSMOE2"); return !e || std::atoi(e) != 0; }();
        if (vr_wsmoe2 && pf && api.pf_ws && api.radiance_moe_pf && api.ml8_moe_pf) {
            ws_gu = api.pf_ws(n_expert, k, T, D, 1);
            ws_dn = api.pf_ws(n_expert, k, T, F, 0);
        }
        const bool pf_fold = nv && pf && situ_fold && api.radiance_moe_pf_situ;
        // alias only when create() / alloc_scratch_on() left ws_moe unallocated (the fit check passed there)
        static const bool vr_wsmoe = [] { const char * e = std::getenv("IKF_VR_WSMOE"); return e && std::atoi(e) != 0; }();
        const bool wsa = vr_wsmoe && !ws_moe && ws_moe_bytes;
        const size_t hb = (size_t) T * k * F * sizeof(float), gb = (size_t) T * k * 2 * F * sizeof(float);
        void * wgu_p = ws_moe, * wdn_p = ws_moe;
        size_t wgu_b = ws_moe_bytes, wdn_b = ws_moe_bytes;
        if (wsa) {
            if (std::max(ws_gu, ws_dn) > hb) {
                LLAMA_LOG_ERROR("%s: IKF_VR_WSMOE: MoE workspace %zu > H region %zu (T=%d)\n", __func__, std::max(ws_gu, ws_dn), hb, T);
                return false;
            }
            wgu_p = H; wgu_b = hb;
            wdn_p = pf_fold ? (void *) H : (void *) GUP; wdn_b = pf_fold ? hb : gb;
        }
        if (ws_gu == 0 || ws_dn == 0 || std::max(ws_gu, ws_dn) > (wsa ? std::min(wgu_b, wdn_b) : ws_moe_bytes)) {
            LLAMA_LOG_ERROR("%s: MoE GEMM workspace unavailable for T=%d\n", __func__, T);
            return false;
        }
        const int64_t gu_stride = (int64_t) l.gu->nb[2], dn_stride = (int64_t) l.dn->nb[2];
        auto MOE_NV = (pf && api.radiance_moe_pf) ? api.radiance_moe_pf : api.radiance_moe;
        auto MOE_ML = (pf && api.ml8_moe_pf) ? api.ml8_moe_pf : api.ml8_moe;
        const bool ok1 = nv
            ? MOE_NV(NF, D * 4, D * 4, true, RIDS, n_expert, k, T, l.gu->data, gu_stride, nullptr, GUP, 2 * F, D, wgu_p, wgu_b, st)
            : MOE_ML(NF, D * 4, D * 4, true, RIDS, n_expert, k, T, l.gu->data, gu_stride, nullptr, GUP, 2 * F, D, wgu_p, wgu_b, st);
        if (!ok1) { LLAMA_LOG_ERROR("%s: gate/up GEMM refused (etype %d, T %d, NF %p GUP %p ws %p %zu)\n", __func__, l.etype, T, (void *) NF, (void *) GUP, wgu_p, wgu_b); return false; }
        // IKF_MOE_SITU_FOLD (default 1): the activation is computed inside the down GEMM's f16 activation quant (no ikf_situ
        // launch, no H round trip; same arithmetic). Falls back when the f16 prefill path is not the active one.
        bool ok2 = false, done2 = false;
        if (pf_fold) {
            done2 = api.radiance_moe_pf_situ(GUP, W, situ_beta, situ_lb, RIDS, n_expert, k, T, l.dn->data, (int64_t) l.dn->nb[2], DN, D,
                                             F, wdn_p, wdn_b, st);
            ok2 = done2;
        }
        if (!done2 && !api.situ(GUP, W, H, (int64_t) T * k, F, situ_beta, situ_lb, st)) { LLAMA_LOG_ERROR("%s: situ refused (etype %d T %d)\n", __func__, l.etype, T); return false; }
        const int64_t row_slot = (int64_t) F * 4, row_tok = (int64_t) k * F * 4;
        if (!done2) ok2 = nv
            ? MOE_NV(H, row_slot, row_tok, false, RIDS, n_expert, k, T, l.dn->data, dn_stride, nullptr, DN, D, F, wdn_p, wdn_b, st)
            : MOE_ML(H, row_slot, row_tok, false, RIDS, n_expert, k, T, l.dn->data, dn_stride, nullptr, DN, D, F, wdn_p, wdn_b, st);
        if (!ok2) { LLAMA_LOG_ERROR("%s: down GEMM refused (etype %d, T %d, done2 %d, H %p DN %p)\n", __func__, l.etype, T, (int) done2, (void *) H, (void *) DN); return false; }
        // IKF_TP=2 overlap: the MoE exchange's encode sums the slot outputs (pp_fold_dn), MO is written by the decode
        static const bool fold = [] { const char * e = std::getenv("IKF_TP2_PP_FOLD"); return !e || std::atoi(e) != 0; }();
        if (pp_on && tp2 && fold) { pp_fold_dn = DN; pp_fold_k = k; return true; }
        return api.moe_combine(DN, MO, T, k, D, 0, st);
    }

    // IKF_DUMP=1 (debug, eager prefill only): after each visit print sum / sum of squares / first values of the
    // last token row, to diff against llama-eval-callback (l_out-<slot>) on the ggml path.
    static int dump_slot() {
        static const int v = [] { const char * e = std::getenv("IKF_DUMP_SLOT"); return e ? std::atoi(e) : 0; }();
        return v;
    }
    void dump(const char * tag, int v, int slot, const float * dptr, int T, int W = 0) {
        static const bool on = std::getenv("IKF_DUMP") != nullptr;
        if (!on || T == 1) return;
        if (W == 0) W = D;
        std::vector<float> h((size_t) T * W);
        api.memcpy(h.data(), dptr, h.size() * sizeof(float), 1, st);
        api.stream_sync(st);
        double sum = 0, sq = 0;
        for (float x : h) { sum += x; sq += (double) x * x; }
        const float * last = h.data() + (size_t) (T - 1) * W;
        if (const char * dir = std::getenv("IKF_FAST_DUMP_DIR")) {
            static int dump_call = 0;
            if (std::strcmp(tag, "embd") == 0) ++dump_call;   // one file set per engine call (IKF_FAST_DUMP_DIR)
            const std::string path = std::string(dir) + "/c" + std::to_string(dump_call) + "-" + tag + "-" + std::to_string(slot) + ".bin";
            if (FILE * f = std::fopen(path.c_str(), "wbx")) { std::fwrite(h.data(), sizeof(float), h.size(), f); std::fclose(f); }
        }
        LLAMA_LOG_WARN("IKF %-6s v=%2d slot=%2d sum=%.6g sq=%.6g last[0..3]=%.5g %.5g %.5g %.5g\n", tag, v, slot, sum, sq,
                       last[0], last[1], last[2], last[3]);
    }

    void dump_bf16(const char * tag, int slot, const uint16_t * dptr, int T, int W) {
        static const bool on = std::getenv("IKF_DUMP") != nullptr;
        if (!on || T == 1) return;
        std::vector<uint16_t> h((size_t) T * W);
        api.memcpy(h.data(), dptr, h.size() * sizeof(uint16_t), 1, st);
        api.stream_sync(st);
        double sum = 0;
        for (uint16_t b : h) { uint32_t u = (uint32_t) b << 16; float f; std::memcpy(&f, &u, 4); sum += f; }
        LLAMA_LOG_WARN("IKF %-6s v= 0 slot=%2d sum=%.6g\n", tag, slot, sum);
    }

    // IKF_KV_DUMP_DIR (calibration, ml8_4 only, T > 1): append this visit's pre-quantization K and V rows as fp16 to
    // <dir>/l<slot>_k.fp16 and l<slot>_v.fp16 ([tokens][C]) for scripts/calibration/fit_centroids_from_dump.py.
    void kv_dump(int slot, int T, int C) {
        static const char * dir = std::getenv("IKF_KV_DUMP_DIR");
        if (!dir || T == 1 || kv_fmt != IKF_KV_ML8_4 || !kvtmp) return;
        std::vector<float> h((size_t) T * 2 * C);
        api.memcpy(h.data(), kvtmp, h.size() * sizeof(float), 1, st);
        api.stream_sync(st);
        std::vector<uint16_t> k((size_t) T * C), v((size_t) T * C);
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < C; ++c) {
                k[(size_t) t * C + c] = ggml_fp32_to_fp16(h[(size_t) t * 2 * C + c]);
                v[(size_t) t * C + c] = ggml_fp32_to_fp16(h[(size_t) t * 2 * C + C + c]);
            }
        }
        for (int w = 0; w < 2; ++w) {
            const std::string path = std::string(dir) + "/l" + std::to_string(slot) + (w ? "_v" : "_k") + ".fp16";
            if (FILE * f = std::fopen(path.c_str(), "ab")) {
                std::fwrite((w ? v : k).data(), sizeof(uint16_t), (size_t) T * C, f);
                std::fclose(f);
            }
        }
    }

    int32_t * pred_of(int v) const { return lk.dPred + (size_t) v * IKF_MAX_CHUNK * IKF_PRED_K; }

    // Router of slot `slot` on x [T][D] with top-IKF_PRED_K selection: ids into `ids` (scratch only).
    bool lk_predict(const float * x, int slot, int32_t * ids, int T) {
        const Layer & ln = L[slot];
        return api.router(x, (const float *) ln.gate_inp.t->data, lk.RL,
                          ln.exp_bias ? (const float *) ln.exp_bias->data : nullptr, n_expert, IKF_PRED_K, w_scale, ids,
                          lk.Wp, (const uint8_t *) ln.gu->data, (int64_t) ln.gu->nb[2], (const uint8_t *) ln.dn->data,
                          (int64_t) ln.dn->nb[2], lk.GUP, lk.DNP, T, D, st);
    }

    // Called after the real router of the current visit (nf = its router input, k = its top-k). Predicts visit v+1 into
    // scratch (no sync). IKF_ROUTE_LOOKAHEAD: reads back this visit's actual routing and the prediction made at visit
    // v-1, scores them and keeps the new prediction (syncs the stream). The prefetch itself is pf_fork_next (after MoE).
    bool visit_hook(const float * nf, int T, int k) {
        const int v = lk.v++;
        const bool has_next = v + 1 < (int) lk.slots.size();
        if (has_next && !lk_predict(nf, lk.slots[v + 1], pred_of(v + 1), T)) return false;
        if (lk.on) {
            const size_t na = (size_t) T * k;
            std::vector<int32_t> act(na);
            std::vector<float> actw(na);
            std::vector<int32_t> nx;
            if (api.memcpy(act.data(), RIDS, na * sizeof(int32_t), 1, st) != 0) return false;
            if (api.memcpy(actw.data(), W, na * sizeof(float), 1, st) != 0) return false;
            if (has_next) {
                nx.resize((size_t) T * IKF_PRED_K);
                if (api.memcpy(nx.data(), pred_of(v + 1), nx.size() * sizeof(int32_t), 1, st) != 0) return false;
            }
            if (api.stream_sync(st) != 0) return false;
            if (lk.have) lk_score(g_lk.pred, v, lk.pa.data(), act.data(), actw.data(), T, k, n_expert);
            lk.have = has_next;
            if (has_next) lk.pa = std::move(nx);
        }
        return true;
    }

    // IKF_PREFETCH, after visit v's MoE (v = lk.v - 1): the side stream prefetches the predicted experts of visit v+1.
    // The main stream joins it right before visit v+1's MoE (pf_join), so the prefetch overlaps only the work between.
    bool pf_fork_next(int T) {
        const int v = lk.v - 1;
        if (v + 1 >= (int) lk.slots.size()) return true;
        const Layer & ln = L[lk.slots[v + 1]];
        const int64_t gb = (int64_t) ln.gu->nb[2], db = (int64_t) ln.dn->nb[2];
        const int64_t per = std::max<int64_t>(1, gb + db);
        const int max_e = (int) std::max<int64_t>(1, std::min<int64_t>(n_expert, pf_max_bytes / per));
        if (!api.ev_record(ev_fork, st) || !api.ev_wait(ev_fork, pf_stream)) return false;
        if (!api.pf_prefetch(pred_of(v + 1), T, IKF_PRED_K, pf_n, n_expert, max_e, (const uint8_t *) ln.gu->data, gb, gb,
                             (const uint8_t *) ln.dn->data, db, db, pf_sink, pf_blocks, pf_stream)) {
            return false;
        }
        if (!api.ev_record(ev_join, pf_stream)) return false;
        pf_pending = true;
        return true;
    }

    // joins the prefetch of the current visit (forked after the previous visit's MoE)
    bool pf_join() {
        pf_pending = false;
        return api.ev_wait(ev_join, st);
    }

    // IKF_PREFETCH_ORACLE: the actual routed experts of this visit (RIDS, [T][k]) prefetched on the main stream, full grid
    bool oracle_prefetch(int slot, int T, int k) {
        const Layer & ln = L[slot];
        const int64_t gb = (int64_t) ln.gu->nb[2], db = (int64_t) ln.dn->nb[2];
        return api.pf_prefetch(RIDS, T, k, k, n_expert, n_expert, (const uint8_t *) ln.gu->data, gb, gb,
                               (const uint8_t *) ln.dn->data, db, db, pf_sink, or_blocks, st);
    }

    // Embedding + all visits. Returns the stream buffer that holds the final stream state.
    float * enqueue_layers(int T) {
        if (!set_view(0)) IKF_FAIL_NULL;
        if (two_card) {   // the eager split's entry state: device 0 current and st the device-0 stream (logged when not)
            const int cur_dev = api.rt_get_device ? api.rt_get_device() : -2;
            if (cur_dev != arenas[0].ord || st != arenas[0].st || split_cap != 0 || view != 0) {
                LLAMA_LOG_WARN("%s: entry state T=%d: device %d (want %d), st ok %d, split_cap %d, view %d, split_graphs %d\n",
                               __func__, T, cur_dev, arenas[0].ord, st == arenas[0].st ? 1 : 0, split_cap, view, split_graphs ? 1 : 0);
            }
        }
        dchunk = T > 16 && T <= ikf_t_fast();
        nb = 0;
        lk.v = 0;
        lk.have = false;
        pf_pending = false;
        // the q/k/v blocks are stacked [3][T][D] with the stride of THIS call's T (control_qkv / mix_pair index
        // them as base + j*T*D), not the allocation's chunk
        N1 = N0 + (size_t) T * D; N2 = N0 + (size_t) 2 * T * D;
        M1 = M0 + (size_t) T * D; M2 = M0 + (size_t) 2 * T * D;
        if (!api.embed_norm(emb_dev ? (const void *) TE : emb_host ? (const void *) EMB : model->tok_embd->data,
                            (emb_host && !emb_dev) ? IOTA : TOK,
                            (const float *) model->tok_norm->data, A, T, D, eps, st)) {
            IKF_FAIL_NULL;
        }
        if (tp2) return tp2_enqueue(T);
        return run_visits(T);
    }

    // IKF_TP=2, device 0's part of a batch (inside body(), capturable): this step's exchange seq base, then the visits.
    // Device 1's part (tp2_dev1_body) is enqueued before body() by run_chunk / run_graphed.
    float * tp2_enqueue(int T) {
        if (api.tp_seq_bump(tp2_base[0], 128u, st) != 0) IKF_FAIL_NULL;
        return run_visits_tp2(T);
    }
    // IKF_TP=2, device 1's part of a batch (view 1 current, no device switch inside: capturable on its stream): seq base,
    // embedding of the step's tokens from its own staging (same rows as device 0's), all visits, the last deferred ffn post
    // conv (conv state). Device 1 has no head.
    bool tp2_dev1_body(int T) {
        if (view != 1) { IKF_FALSE_AT(); return false; }
        if (!tp2_side_cap && api.tp_seq_bump(tp2_base[1], 128u, st) != 0) { IKF_FALSE_AT(); return false; }
        dchunk = T > 16 && T <= ikf_t_fast();
        nb = 0;
        lk.v = 0;
        lk.have = false;
        pf_pending = false;
        N1 = N0 + (size_t) T * D; N2 = N0 + (size_t) 2 * T * D;
        M1 = M0 + (size_t) T * D; M2 = M0 + (size_t) 2 * T * D;
        if (!api.embed_norm(tp2_emb1, tp2_iota1, (const float *) tp2_toknorm1->data, A, T, D, eps, st)) { IKF_FALSE_AT(); return false; }
        float * c1 = run_visits_tp2(T);
        if (!c1) { IKF_FALSE_AT(); return false; }
        if (hs_now) {   // IKF_HEAD_SPLIT: slice 1 of the head on this card, its per-row argmax pushed to device 0
            const int V1 = (int) V - hs_V0;
            ikf_seg sg = {};
            sg.W = hs_W1; sg.wtype = IKF_W_ML8; sg.rows = V1; sg.K = D; sg.x = HN; sg.x_ld = D; sg.y = LOG; sg.y_ld = V1;
            if (!head_prepare(c1, T) || !dense(&sg, 1, T) ||
                (softcap != 0.0f && !api.softcap(LOG, V1, V1, softcap, T, st)) ||
                !api.hs_push(LOG, V1, V1, hs_V0, T, hs_rec, st)) { IKF_FALSE_AT(); return false; }
        } else if (!flush_pend()) { IKF_FALSE_AT(); return false; }
        if (tp2_stream && tp2_stream_mode == 2 && !tp2_side_cap &&
            (!api.ev_record(tp2_evj1, tp2_side1) || !api.ev_wait(tp2_evj1, st))) {
            IKF_FALSE_AT(); return false;   // the push agents of this step are joined into device 1's stream (graph)
        }
        return true;
    }
    // eager: device 1's part on its stream, then back to view 0
    bool tp2_dev1_part(int T) {
        if (!set_view(1)) { IKF_FALSE_AT(); return false; }
        const bool ok = tp2_dev1_body(T);
        return set_view(0) && ok;
    }

    // all visits of one forward pass on the current view, from the embedded stream A
    float * run_visits(int T) {
        float * cur = A;
        auto other = [&](float * p) { return p == A ? B : A; };
        dump("embd", -1, -1, cur, T);
        int visit = 0;
        bool cut_done = false;
        const float * qs[64] = {};                 // pass loop messages: query tensors of the core layers
        const float * snap[IKF_MAX_STATES] = {};   // jit pass bank copies (device of the current view)
        int nsnap = 0;
        bool msg_on = false, jit_on = false;       // the current pass has MSG (non-jit) or BANKS (jit) messages
        // P6b-3: the first visit of device 1 hands the stream over (once per call; cur is rebound)
        auto at_visit = [&](int v) -> bool {
            cur_visit = v;
            if (!two_card || cut_done || v != pipe_S) return true;
            cut_done = true;
            return cut_to_dev1(cur, T, qs, snap, nsnap, msg_on, jit_on);
        };

        // the last prelude visit writes PRE: every pass restarts from it (no copy); the visits never write PRE again
        for (int il = 0; il < start; ++il) {
            if (!at_visit(visit)) IKF_FAIL_NULL;
            cur = layer(il, il, cur, il == start - 1 ? PRE : other(cur), T, nullptr, nullptr, tap_at(visit));
            if (!cur) IKF_FAIL_NULL;
            dump("l_out", visit++, il, cur, T);
            diff_visit(visit - 1, cur, T);
            gc_point(il, cur, T);
        }
        const int np = nb;
        // output of the previous pass (A or B); read only by the next pass's loop_messages, which runs before any write
        const float * bank_out = nullptr;
        // prefill (T > IKF_MS_T): messages per core layer from a snapshot of the bank, right before that layer
        const bool jit_msg = T > IKF_MS_T;
        for (int pass = 0; pass < n_passes; ++pass) {
            if (pass > 0) {
                if (!at_visit(visit)) IKF_FAIL_NULL;
                bank_out = cur;   // the bank output is cur at a restart (also after a cut at this restart)
            }
            // per-pass message state: a cut in this pass hands it over (see cut_to_dev1)
            for (auto & p : snap) p = nullptr;
            nsnap = 0;
            msg_on = false;
            jit_on = false;
            if (pass > 0) {
                // messages of this pass from the previous pass bank: its blocks after the first core block, then its output
                const float * bank[IKF_MAX_STATES];
                int nbk = 0;
                for (int i = np + 1; i < nb; ++i) bank[nbk++] = BS[i];
                bank[nbk++] = bank_out;
                for (int c = 0; c < len; ++c) qs[c] = (const float *) loops[c].msg_query->data;
                if (!flush_pend()) IKF_FAIL_NULL;   // bank_out may be a pending post conv
                if (jit_msg) {
                    // the bank entries are overwritten by this pass: keep a device copy of each
                    if (nbk > bank_n) IKF_FAIL_NULL;
                    for (int i = 0; i < nbk; ++i) {
                        float * dst = BANKS + (size_t) i * chunk * D;
                        if (api.memcpy(dst, bank[i], (size_t) T * D * sizeof(float), 2, st) != 0) IKF_FAIL_NULL;
                        snap[i] = dst;
                    }
                    nsnap = nbk;
                    jit_on = true;
                } else {
                    if (!api.loop_messages(bank, nbk, qs, len, MSG, T, D, st)) IKF_FAIL_NULL;
                    msg_on = true;
                }
                nb = np;
                cur = PRE;
            }
            for (int ip = start; ip < end; ++ip) {
                if (!at_visit(visit)) IKF_FAIL_NULL;
                const int slot = pass == 0 ? ip : n_phys + (pass - 1) * len + (ip - start);
                const float * msg = nullptr;
                if (pass > 0 && jit_msg) {
                    // one core layer; the double buffer keeps the previous layer's messages for its deferred work
                    float * m1 = MSG1[(ip - start) & 1];
                    if (!api.loop_messages(snap, nsnap, &qs[ip - start], 1, m1, T, D, st)) IKF_FAIL_NULL;
                    msg = m1;
                } else if (pass > 0) {
                    msg = MSG + (size_t) (ip - start) * 4 * T * D;
                }
                cur = layer(slot, ip, cur, other(cur), T, msg, pass > 0 ? &loops[ip - start] : nullptr, tap_at(visit));
                if (!cur) IKF_FAIL_NULL;
                dump("l_out", visit++, slot, cur, T);
                diff_visit(visit - 1, cur, T);
                gc_point(slot, cur, T);
            }
            bank_out = cur;
        }
        for (int il = end; il < n_phys; ++il) {
            if (!at_visit(visit)) IKF_FAIL_NULL;
            cur = layer(il, il, cur, other(cur), T, nullptr, nullptr, tap_at(visit));
            if (!cur) IKF_FAIL_NULL;
            dump("l_out", visit++, il, cur, T);
            diff_visit(visit - 1, cur, T);
            gc_point(il, cur, T);
        }
        return cur;
    }

    // Output residual mix + output norm for all T rows into HN (decode: fused with the pending ffn post conv).
    bool head_prepare(float * cur, int T) {
        const float * states[IKF_MAX_STATES];
        int ns = 0;
        for (int i = 0; i < nb; ++i) states[ns++] = BS[i];
        states[ns++] = cur;
        float * normed[1] = { HN };
        const ggml_tensor * hnorm = view == 1 ? (tp2 ? tp2_onorm1 : wdev1.head.output_norm) : model->output_norm;
        const ggml_tensor * hres = view == 1 ? (tp2 ? tp2_ores1 : wdev1.head.output_res_query) : model->output_res_query;
        const float * nw[1] = { (const float *) hnorm->data };
        const float * q = (const float *) hres->data;
        if (T <= ikf_t_fast() && pend.on && pend.out == cur && pend.T == T) {
            return post_mix_pend(states, ns, q, 1, nullptr, nullptr, nullptr, normed, nw, nullptr);
        }
        if (!flush_pend()) return false;
        return api.mix_rms(states, ns, q, 1, nullptr, normed, nw, eps, T, D, st);
    }

    // ---- IKF_HEAD_SCREEN (ik-screen.cu; design notes there). Eligible calls: n <= IKF_MS_T, and the ML8 path of dense() is the
    // gemv_multi path (n <= 16, or dchunk where dense() calls gemv_multi too). The screen writes IDS / scr_ovf, not LOG.
    static constexpr int scr_tc = 16;   // tokens per screen pass (WMMA N)
    bool scr_eligible(int n) const { return scr_on && n >= 1 && n <= IKF_MS_T && (n <= scr_tc || dchunk); }

    // setup at create (after the gpu_argmax block): proxy build from head_ml8, buffers, one sync (finite check). Any failure
    // leaves scr_on false (the default path).
    void screen_setup() {
        const char * e = std::getenv("IKF_HEAD_SCREEN");
        if (!e || std::atoi(e) == 0) return;
        if (!gpu_argmax || pipe_on || !head_ml8 || two_card || !api.scr_build || !api.scr_xprep || !api.scr_proxy ||
                !api.scr_cand || !api.scr_gather || !api.scr_argmax || !api.scr_rp || !api.gemv_multi || !api.memcpy || !api.argmax_rows) {
            LLAMA_LOG_WARN("IKF_HEAD_SCREEN needs IKF_GPU_ARGMAX, IKF_HEAD_ML8 (device ML8 copy of the head), IKF_PIPE off, no two-card split and the screen kernels: off\n");
            return;
        }
        const int rp = api.scr_rp();
        if (rp != 2048 || D % 32 != 0 || V <= 0) { LLAMA_LOG_WARN("IKF_HEAD_SCREEN: unsupported shape: off\n"); return; }
        const int G = D / 32;
        const size_t nb = (size_t) V * G;
        scr_p4 = dalloc((size_t) V * D / 2);
        scr_s4 = dalloc(nb * 2);
        scr_dm = dalloc(nb * 2);
        scr_hi = dalloc((size_t) scr_tc * V * 2);
        scr_lenc = (unsigned *) dalloc(scr_tc * sizeof(unsigned));
        scr_xs = (float *) dalloc((size_t) scr_tc * G * sizeof(float));
        scr_pool_v = (int *) dalloc((size_t) rp * sizeof(int));
        scr_pool_t = (int *) dalloc((size_t) rp * sizeof(int));
        scr_pool_n = (int *) dalloc(sizeof(int));
        scr_ovf_pool = (int *) dalloc(sizeof(int));
        scr_yp = (float *) dalloc((size_t) scr_tc * rp * sizeof(float));
        scr_wg = dalloc((size_t) rp * D + (size_t) rp * G * 2);
        scr_ovf = (int *) dalloc((size_t) IKF_MAX_CHUNK * sizeof(int));
        scr_idsx = (int32_t *) dalloc((size_t) IKF_MS_T * sizeof(int32_t));
        scr_stage = (float *) dalloc((size_t) IKF_MS_T * D * sizeof(float));
        scr_sx = (float *) dalloc((size_t) IKF_MAX_CHUNK * D * sizeof(float));
        scr_logx = (float *) dalloc((size_t) IKF_MS_T * V * sizeof(float));
        scr_bad = (unsigned *) dalloc(sizeof(unsigned));
        scr_ovf_ring = (int32_t *) api.rt_host_malloc((size_t) 2 * IKF_MAX_CHUNK * sizeof(int32_t));
        if (!scr_p4 || !scr_s4 || !scr_dm || !scr_hi || !scr_lenc || !scr_xs || !scr_pool_v || !scr_pool_t || !scr_pool_n ||
                !scr_ovf_pool || !scr_yp || !scr_wg || !scr_ovf || !scr_idsx || !scr_stage || !scr_sx || !scr_logx || !scr_bad ||
                !scr_ovf_ring) {
            LLAMA_LOG_WARN("IKF_HEAD_SCREEN: buffer allocation failed: off\n");
            return;
        }
        allocs.push_back({ scr_ovf_ring, true });
        scr_gs.assign(IKF_MAX_CHUNK, 0);
        scr_gn.assign(IKF_MAX_CHUNK, 0);
        scr_grp.assign(IKF_MAX_CHUNK, 0);
        const unsigned zero = 0;
        unsigned bad = 1;
        if (api.memcpy(scr_bad, &zero, sizeof(zero), 0, st) != 0 ||
                !api.scr_build(head_ml8, (int) V, D, scr_p4, scr_s4, scr_dm, scr_bad, st) || api.stream_sync(st) != 0 ||
                api.memcpy(&bad, scr_bad, sizeof(bad), 1, st) != 0 || bad != 0) {
            LLAMA_LOG_WARN("IKF_HEAD_SCREEN: proxy build failed or a scale / bound is not finite in f16: off\n");
            return;
        }
        int eps_log2 = 10;   // eps = 2^-10 * sum_g (7 s4 + DM) X_g (see ik-screen.cu; IKF_HEAD_SCREEN_EPS=9 for the worst case)
        if (const char * ee = std::getenv("IKF_HEAD_SCREEN_EPS")) eps_log2 = std::atoi(ee);
        scr_eps = std::ldexp(1.0f, -eps_log2);
        const char * ec = std::getenv("IKF_HEAD_SCREEN_CHECK");
        scr_check = ec && std::atoi(ec) != 0;
        scr_on = true;
        LLAMA_LOG_INFO("%s: IKF_HEAD_SCREEN=1: exact screened greedy head (eps 2^-%d, check %d)\n", __func__, eps_log2, scr_check ? 1 : 0);
    }

    // IKF_HEAD_SPLIT setup (create, before any graph): split layout of device 0's ML8 head (in place), slice 1 on device 1,
    // the record buffer and the error counter. false: left off (nothing changed unless the in-place rewrite was reached).
    bool hs_setup() {
        hs_tried = true;
        const char * e = std::getenv("IKF_HEAD_SPLIT");
        const int v0 = e ? std::atoi(e) : 0;
        if (!tp2 || !head_ml8 || scr_on || !gpu_argmax || !api.hs_push || !api.hs_merge || !api.hs_reset || !api.xdev_alloc_slot ||
                !tp2_onorm1 || !tp2_ores1 || v0 < 64 || v0 % 64 != 0 || v0 > (int) V - 64 || (D % 32) != 0) {
            LLAMA_LOG_WARN("IKF_HEAD_SPLIT=%d: needs IKF_TP=2, IKF_HEAD_ML8, IKF_GPU_ARGMAX, no screen, V0 a multiple of 64 in "
                           "[64, V - 64]: off\n", v0);
            return false;
        }
        const size_t R = (size_t) D, SC = (size_t) (D / 32) * sizeof(uint16_t), Vs = (size_t) V, V0 = (size_t) v0, V1 = Vs - V0;
        const size_t tot = Vs * R + Vs * SC;
        std::vector<uint8_t> h(tot), o(tot);
        if (!dev_enter(0) || api.memcpy(h.data(), head_ml8, tot, 1, arenas[0].st) != 0) return false;
        size_t q = 0;
        std::memcpy(o.data() + q, h.data(), V0 * R); q += V0 * R;
        std::memcpy(o.data() + q, h.data() + Vs * R, V0 * SC); q += V0 * SC;
        const size_t off1 = q;
        std::memcpy(o.data() + q, h.data() + V0 * R, V1 * R); q += V1 * R;
        std::memcpy(o.data() + q, h.data() + Vs * R + V0 * SC, V1 * SC);
        void * w1 = tp2_upload(1, o.data() + off1, tot - off1);
        if (!dev_enter(0) || !w1) { LLAMA_LOG_WARN("IKF_HEAD_SPLIT: device-1 slice allocation failed: off\n"); return false; }
        void * rec = api.xdev_alloc_slot(64 * 16);
        unsigned int * err = (unsigned int *) dalloc_on(0, sizeof(unsigned int));
        std::vector<uint8_t> z(64 * 16, 0);
        if (!rec || !err || !dev_enter(0) || api.memcpy(rec, z.data(), z.size(), 0, arenas[0].st) != 0 ||
                api.memcpy(err, z.data(), sizeof(unsigned int), 0, arenas[0].st) != 0 ||
                api.memcpy(head_ml8, o.data(), tot, 0, arenas[0].st) != 0 || api.stream_sync(arenas[0].st) != 0) {
            LLAMA_LOG_ERROR("IKF_HEAD_SPLIT: device-0 rewrite failed\n");
            return false;
        }
        const char * eu = std::getenv("IKF_HEAD_SPLIT_UNCHAINED");
        if (eu && std::atoi(eu) == 1) {
            hs_sx = (float *) dalloc_on(0, sizeof(float) * (size_t) IKF_MS_T * (size_t) D);
            hs_unch = hs_sx != nullptr;
            if (!hs_unch) LLAMA_LOG_WARN("IKF_HEAD_SPLIT_UNCHAINED: scratch allocation failed: off\n");
        }
        hs_off1 = off1; hs_W1 = w1; hs_rec = rec; hs_err = err; hs_V0 = v0; hs_ready = true;
        LLAMA_LOG_WARN("IKF_HEAD_SPLIT: head rows [0, %d) on device 0, [%d, %d) on device 1 (%.1f MiB), greedy chain rounds\n",
                       v0, v0, (int) V, (double) (tot - off1) / 1048576.0);
        return true;
    }

    // ML8 head GEMV of n rows x into y [n][ld]: one segment, or the two IKF_HEAD_SPLIT slices (only0: slice 0, columns [0, V0))
    bool head_ml8_dense(const float * x, int n, float * y, int ld, bool only0) {
        ikf_seg sg[2] = {};
        int ns = 1;
        sg[0].W = head_ml8; sg[0].wtype = IKF_W_ML8; sg[0].rows = hs_ready ? hs_V0 : (int) V; sg[0].K = D;
        sg[0].x = x; sg[0].x_ld = D; sg[0].y = y; sg[0].y_ld = ld;
        if (hs_ready && !only0) {
            sg[1] = sg[0];
            sg[1].W = (const uint8_t *) head_ml8 + hs_off1; sg[1].rows = (int) V - hs_V0; sg[1].y = y + hs_V0;
            ns = 2;
        }
        return dense(sg, ns, n);
    }

    // exact dense head of n rows (what head_logits does without the screen): y [n][V], softcapped
    bool head_exact(const float * x, int n, float * y) {
        if (head_host) {   // same chunking as the host branch of head_logits (IKF_MS_T rows per dense() call)
            for (int r0 = 0; r0 < n; r0 += IKF_MS_T) {
                const int rows = std::min(IKF_MS_T, n - r0);
                float * yr = y + (size_t) r0 * V;
                if (!head_ml8_dense(x + (size_t) r0 * D, rows, yr, V, false)) return false;
                if (softcap != 0.0f && !api.softcap(yr, V, V, softcap, rows, st)) return false;
            }
            return true;
        }
        if (head_ml8 && n <= IKF_MS_T) {
            if (!head_ml8_dense(x, n, y, V, false)) return false;
        } else {
            ikf_seg s = seg(wt(head_out()), V, D, x, D, y, V);
            if (!dense(&s, 1, n)) return false;
        }
        if (softcap != 0.0f && !api.softcap(y, V, V, softcap, n, st)) return false;
        return true;
    }

    // screened greedy ids of n rows (x [n][D]): IDS[0..n) and scr_ovf[0..n) (device). The rows are staged (scr_stage) so the
    // graph captures a fixed source and the engine can copy them into scr_sx after the batch.
    bool screen_head(const float * x, int n) {
        if (api.memcpy(scr_stage, x, (size_t) n * D * sizeof(float), 2, st) != 0) return false;
        const int rp = api.scr_rp();
        for (int c0 = 0; c0 < n; c0 += scr_tc) {
            const int Tc = std::min(scr_tc, n - c0);
            const float * xc = scr_stage + (size_t) c0 * D;
            if (!api.scr_xprep(xc, Tc, D, scr_xs, scr_lenc, scr_pool_n, scr_ovf_pool, st)) return false;
            if (!api.scr_proxy(scr_p4, scr_s4, scr_dm, xc, scr_xs, (int) V, D, Tc, softcap, scr_eps, scr_hi, scr_lenc, st)) return false;
            if (!api.scr_cand(scr_hi, (int) V, Tc, softcap, scr_lenc, scr_pool_v, scr_pool_t, scr_pool_n, scr_ovf_pool, st)) return false;
            if (!api.scr_gather(head_ml8, (int) V, D, scr_pool_v, scr_pool_n, scr_wg, st)) return false;
            // exact pool: the same gemv_multi path the full head takes for this T (rows padded to rp: WMMA / ROW modes, no split-K)
            ikf_seg gs{};
            gs.W = scr_wg; gs.wtype = IKF_W_ML8; gs.rows = rp; gs.K = D;
            gs.x = xc; gs.x_ld = D; gs.y = scr_yp; gs.y_ld = rp; gs.accumulate = 0;
            if (!api.gemv_multi(&gs, 1, Tc, st)) return false;
            if (!api.scr_argmax(scr_yp, Tc, softcap, scr_pool_v, scr_pool_t, scr_pool_n, scr_ovf_pool, scr_xs, D, IDS + c0,
                                scr_ovf + c0, st)) return false;
        }
        return true;
    }

    // after a screened head call of rows [off, off + n) of the ids ring: keep their x rows (for the exact recompute) and the
    // overflow flags (D2H async: the caller records the ids event after this)
    bool scr_after_head(int off, int n) {
        if (off < 0 || n < 1 || off + n > IKF_MAX_CHUNK) return false;
        if (api.memcpy(scr_sx + (size_t) off * D, scr_stage, (size_t) n * D * sizeof(float), 2, st) != 0) return false;
        if (api.memcpy(scr_ovf_ring + off, scr_ovf, (size_t) n * sizeof(int), 3, st) != 0) return false;
        for (int k = off; k < off + n; ++k) {
            scr_gs[k] = off;
            scr_gn[k] = n;
            scr_grp[k] = 1;
        }
        return true;
    }

    // ids ring index k (screened): recompute its group exactly when its row overflowed (or always, IKF_HEAD_SCREEN_CHECK), and
    // write the exact ids back to the ring. Synchronous on the stream; called at id consumption (argmax_row).
    bool screen_resolve(int k) {
        if (k < 0 || k >= IKF_MAX_CHUNK || scr_grp[k] != 1) return true;   // not screened, or resolved already
        const bool flagged = scr_ovf_ring[k] != 0;
        if (!flagged && !scr_check) return true;
        const int gs = scr_gs[k], gn = scr_gn[k];
        std::vector<int32_t> was((size_t) gn);
        std::memcpy(was.data(), ids_ring + gs, (size_t) gn * sizeof(int32_t));
        if (!head_exact(scr_sx + (size_t) gs * D, gn, scr_logx)) return false;
        if (!api.argmax_rows(scr_logx, gn, (int) V, scr_idsx, nullptr, st)) return false;
        if (api.memcpy(ids_ring + gs, scr_idsx, (size_t) gn * sizeof(int32_t), 1, st) != 0) return false;
        if (flagged) {
            scr_nfix++;
            if ((scr_nfix & 255) == 1) LLAMA_LOG_WARN("IKF_HEAD_SCREEN: pool overflow or non-finite input: %lld rows recomputed exactly\n", (long long) scr_nfix);
        }
        if (scr_check) {
            scr_nchk++;
            for (int i = 0; i < gn; ++i) {
                if (was[i] != ids_ring[gs + i]) {
                    scr_nbad++;
                    if (scr_nbad <= 16) {
                        LLAMA_LOG_WARN("IKF_HEAD_SCREEN_CHECK: id mismatch row %d: screened %d exact %d (group %d rows, flagged %d)\n",
                                       gs + i, (int) was[i], (int) ids_ring[gs + i], gn, flagged ? 1 : 0);
                    }
                }
            }
        }
        for (int r = gs; r < gs + gn; ++r) {
            scr_ovf_ring[r] = 0;
            scr_grp[r] = 2;
        }
        return true;
    }

    // logits of the held batch (lazy_src) when the screen did not fill them: exact head from the saved x rows
    bool screen_ensure_lazy() {
        if (!scr_lazy || !lazy_on || scr_lazy_done) return true;
        if (!head_exact(scr_sx + (size_t) scr_lazy_off * D, lazy_n, lazy_src)) return false;
        scr_lazy_done = true;
        return true;
    }

    // LM head on x rows (n) into LOG [n][V], softcapped.
    bool head_logits(const float * x, int n) {
        if (scr_eligible(n) && head_ml8) return screen_head(x, n);   // ids / overflow flags only (IKF_HEAD_SCREEN)
        if (head_host) {   // host head: only the ML8 copy, in chunks of IKF_MS_T rows
            for (int r0 = 0; r0 < n; r0 += IKF_MS_T) {
                const int rows = std::min(IKF_MS_T, n - r0);
                float * y = LOG + (size_t) r0 * V;
                const bool o0 = hs_now && view == 0;
                if (!head_ml8_dense(x + (size_t) r0 * D, rows, y, V, o0)) return false;
                if (softcap != 0.0f && !api.softcap(y, o0 ? hs_V0 : (int) V, V, softcap, rows, st)) return false;
            }
            return true;
        }
        if (head_ml8 && n <= IKF_MS_T) {   // decode / verify: the ML8 copy (prefill groups keep the bf16 head)
            const bool o0 = hs_now && view == 0;   // IKF_HEAD_SPLIT chain round: device 0's slice only
            if (!head_ml8_dense(x, n, LOG, V, o0)) return false;
            if (softcap != 0.0f && !api.softcap(LOG, o0 ? hs_V0 : (int) V, V, softcap, n, st)) return false;
            return true;
        }
        ikf_seg s = seg(wt(head_out()), V, D, x, D, LOG, V);
        if (!dense(&s, 1, n)) return false;
        if (softcap != 0.0f && !api.softcap(LOG, V, V, softcap, n, st)) return false;
        return true;
    }

    // LM head for n selected rows (device idx) into LOG [n][V], softcapped.
    bool head_group(int n, const int32_t * idx) {
        if (!api.gather(HN, idx, HX, n, D, st)) return false;
        return head_logits(HX, n);
    }

    // One decode token (T = 1) over the staged TOK/POS; the graph body.
    bool step_t1(bool with_head, bool hn_for_groups) {
        float * cur = enqueue_layers(1);
        if (!cur) return false;
        // the final normed hidden (tap n_layer) is every row's HN, with or without outputs. hn_for_groups: the eager head
        // groups of run_chunk gather their rows from HN, so it is needed even without a tap (split: head on device 1)
        if (with_head || tap_hn >= 0 || hn_for_groups) {
            if (!head_prepare(cur, 1)) return false;
            if (tap_hn >= 0 && !tap_push(tap_buf(tap_hn), HN, (size_t) D * sizeof(float))) return false;
        }
        if (with_head) {
            return head_logits(HN, 1);   // HN is row 0 (T = 1): no gather
        }
        return flush_pend();
    }

    // Device work of one batch: embedding, all visits, layer taps, and the LM head of n_out rows when head_inside
    // (T > 1: rows gathered by device IDX[0..n_out), already uploaded; T == 1: HN row 0). Host-sync free and reads
    // positions from POS, so it is capturable. Host bookkeeping (n_past, hist, snapshots) stays in run_chunk.
    bool body(int Tc, int n_out, bool head_inside) {
        if (Tc == 1) {
            // eager chunks (head_inside false) take their head from run_chunk's head groups: one head pass, not two
            return step_t1(head_inside && n_out == 1, !head_inside && n_out > 0);
        }
        float * cur = enqueue_layers(Tc);
        if (!cur) return false;
        if ((n_out > 0 || tap_hn >= 0) && !head_prepare(cur, Tc)) return false;
        if (!flush_pend()) return false;   // no head: the last visit's deferred ffn post conv (conv state) still runs
        if (tap_hn >= 0 && !tap_push(tap_buf(tap_hn), HN, (size_t) Tc * D * sizeof(float))) return false;
        if (head_inside && n_out > 0) return head_group(n_out, IDX);
        return true;
    }

    // IKF_RUNNER=2: heavy kernels stay graph nodes, the light ops between them run as one light runner launch per segment.
    // The first call of a key runs the step eagerly with the segments recorded (that run is the step's result); later
    // calls replay the step as one graph (captured on the second call).
    bool run_segmented(int Tc, int n_out) {
        if (!(api.seg_rec_begin && api.seg_replay_begin && api.seg_flush && api.seg_rec_end && api.seg_replay_end &&
              api.seg_list_free && api.light_launch && api.seg_pre && api.seg_post && api.graph_begin)) {
            LLAMA_LOG_ERROR("%s: IKF_RUNNER=2 needs the segmented runner entry points\n", __func__);
            { IKF_FALSE_AT(); return false; }
        }
        const int key = (Tc * IKF_GRAPH_KEY_T + n_out) * 128 + key_mode();
        if (!api.seg_pre(st)) { IKF_FALSE_AT(); return false; }
        auto lit = seglists.find(key);
        if (lit == seglists.end()) {
            if (!api.seg_rec_begin(api.light_launch)) { IKF_FALSE_AT(); return false; }
            const bool ok = body(Tc, n_out, true);
            const bool fok = api.seg_flush(st);
            void * list = api.seg_rec_end();
            api.seg_post(st);
            if (!ok || !fok || !list) {
                if (list) api.seg_list_free(list);
                LLAMA_LOG_ERROR("%s: segmented recording failed (T=%d, outputs=%d)\n", __func__, Tc, n_out);
                { IKF_FALSE_AT(); return false; }
            }
            seglists.emplace(key, list);
            LLAMA_LOG_DEBUG("%s: recorded segmented program T=%d outputs=%d\n", __func__, Tc, n_out);
            return ok;
        }
        void * list = lit->second;
        // one step of the segments: the light phases are dropped (REPLAY) and each segment launches as it ends
        auto replay = [&]() -> bool {
            if (!api.seg_replay_begin(list, api.light_launch)) { IKF_FALSE_AT(); return false; }
            bool ok = body(Tc, n_out, true);
            ok = api.seg_flush(st) && ok;
            return api.seg_replay_end() && ok;
        };
        auto git = seggraphs.find(key);
        if (git == seggraphs.end()) {
            if (api.graph_begin(st) != 0) {
                const bool ok = replay();
                api.seg_post(st);
                return ok;
            }
            const bool okc = replay();
            void * exec = api.graph_end(st);
            if (!okc) {
                if (exec) graph_free_(exec);
                LLAMA_LOG_ERROR("%s: segmented graph capture failed (T=%d, outputs=%d)\n", __func__, Tc, n_out);
                { IKF_FALSE_AT(); return false; }
            }
            git = seggraphs.emplace(key, exec).first;
            if (!exec) {
                LLAMA_LOG_WARN("%s: segmented graph instantiation failed (T=%d, outputs=%d); eager\n", __func__, Tc, n_out);
                const bool ok = replay();
                api.seg_post(st);
                return ok;
            }
        }
        if (!git->second) {
            const bool ok = replay();
            api.seg_post(st);
            return ok;
        }
        const bool ok = graph_launch_(0, git->second, st) == 0;
        api.seg_post(st);
        return ok;
    }

    // ---- IKF_GRAPH_CHECK (debug, see the members above) ----
    // checkpoint of the visit output cur [T][D] (device copy; a graph node when captured)
    void gc_point(int slot, const float * cur, int T) {
        if (!gc_on) return;
        const int v = gc_vis++;
        if (v >= (int) gc_ck[gc_pass].size()) return;
        gc_slot[v] = slot;
        api.memcpy(gc_ck[gc_pass][v], cur, (size_t) T * D * sizeof(float), 2, st);
    }

    // buffers of the check, allocated before any capture (dalloc is not a capture-time operation)
    bool gc_ensure() {
        if (!gc_ck[0].empty()) return true;
        const int nv = start + n_passes * (end - start) + (n_phys - end);
        if (nv <= 0) { IKF_FALSE_AT(); return false; }
        for (int p = 0; p < 2; ++p) {
            gc_ck[p].assign(nv, nullptr);
            for (auto & x : gc_ck[p]) {
                x = fa((int64_t) IKF_MS_T * D);
                if (!x) { IKF_FALSE_AT(); return false; }
            }
        }
        gc_slot.assign(nv, -1);
        gc_conv0 = fa((int64_t) n_seq * (int64_t) arenas[0].conv_seq);
        return gc_conv0 != nullptr;
    }

    static double gc_maxabs(const float * a, const float * b, size_t n) {
        double m = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double d = std::fabs((double) a[i] - (double) b[i]);
            if (!(d <= m)) m = d;   // NaN-propagating
        }
        return m;
    }

    // Graph pass (fresh capture) then eager pass from the same conv state. Leaves the eager result in LOG and arena 0 conv.
    bool gc_check(int Tc, int n_out) {
        if (!gc_ensure()) {
            fprintf(stderr, "IKF_GRAPH_CHECK: buffers unavailable, batch not checked\n");
            return run_graphed(Tc, n_out);
        }
        const int key = ((Tc * IKF_GRAPH_KEY_T + n_out) * 128 + key_mode()) * 2 + (LOG == LOG1 && LOG1 ? 1 : 0);
        const size_t cn = (size_t) n_seq * arenas[0].conv_seq;
        const size_t lg_n = (size_t) n_out * V;
        const size_t row = (size_t) Tc * D;
        if (api.stream_sync(st) != 0) { IKF_FALSE_AT(); return false; }
        if (api.memcpy(gc_conv0, arenas[0].conv, cn * sizeof(float), 2, st) != 0) { IKF_FALSE_AT(); return false; }

        // pass 0: fresh graph (drop the cached one so the capture includes the checkpoint copies)
        auto drop = [&]() {
            auto it = graphs.find(key);
            if (it != graphs.end()) {
                if (it->second) graph_free_(it->second);
                graphs.erase(it);
            }
        };
        drop();
        gc_pass = 0; gc_vis = 0; gc_on = true;
        const bool ok_g = run_graphed(Tc, n_out);
        gc_on = false;
        drop();
        if (!ok_g || api.stream_sync(st) != 0) { IKF_FALSE_AT(); return false; }
        const int nv = gc_vis;
        std::vector<float> lg_g(lg_n), cv_g(cn);
        if (lg_n && api.memcpy(lg_g.data(), LOG, lg_n * sizeof(float), 1, st) != 0) { IKF_FALSE_AT(); return false; }
        if (api.memcpy(cv_g.data(), arenas[0].conv, cn * sizeof(float), 1, st) != 0) { IKF_FALSE_AT(); return false; }
        if (api.stream_sync(st) != 0) { IKF_FALSE_AT(); return false; }

        // pass 1: eager body from the snapshot (same inputs, same key)
        if (api.memcpy(arenas[0].conv, gc_conv0, cn * sizeof(float), 2, st) != 0) { IKF_FALSE_AT(); return false; }
        gc_pass = 1; gc_vis = 0; gc_on = true;
        const bool ok_e = body(Tc, n_out, true);
        gc_on = false;
        if (!ok_e || api.stream_sync(st) != 0) { IKF_FALSE_AT(); return false; }
        std::vector<float> lg_e(lg_n), cv_e(cn);
        if (lg_n && api.memcpy(lg_e.data(), LOG, lg_n * sizeof(float), 1, st) != 0) { IKF_FALSE_AT(); return false; }
        if (api.memcpy(cv_e.data(), arenas[0].conv, cn * sizeof(float), 1, st) != 0) { IKF_FALSE_AT(); return false; }
        if (api.stream_sync(st) != 0) { IKF_FALSE_AT(); return false; }

        // report
        std::vector<float> a(row), b(row);
        int first = -1, n_bad = 0;
        double first_d = 0.0, worst_d = 0.0;
        int worst_v = -1;
        for (int v = 0; v < nv; ++v) {
            if (api.memcpy(a.data(), gc_ck[0][v], row * sizeof(float), 1, st) != 0) { IKF_FALSE_AT(); return false; }
            if (api.memcpy(b.data(), gc_ck[1][v], row * sizeof(float), 1, st) != 0) { IKF_FALSE_AT(); return false; }
            if (api.stream_sync(st) != 0) { IKF_FALSE_AT(); return false; }
            const double d = gc_maxabs(a.data(), b.data(), row);
            if (d > 0.0) {
                ++n_bad;
                if (first < 0) { first = v; first_d = d; }
                if (d > worst_d || worst_v < 0) { worst_d = d; worst_v = v; }
            }
        }
        const double lg_d = gc_maxabs(lg_g.data(), lg_e.data(), lg_n);
        const double cv_d = gc_maxabs(cv_g.data(), cv_e.data(), cn);
        if (first >= 0) {
            fprintf(stderr, "IKF_GRAPH_CHECK T=%d out=%d: FIRST DIFF visit=%d slot=%d max_abs=%.9g | differing visits=%d/%d worst visit=%d max_abs=%.9g\n",
                    Tc, n_out, first, gc_slot[first], first_d, n_bad, nv, worst_v, worst_d);
        } else {
            fprintf(stderr, "IKF_GRAPH_CHECK T=%d out=%d: visits identical (%d)\n", Tc, n_out, nv);
        }
        fprintf(stderr, "IKF_GRAPH_CHECK T=%d out=%d: logits max_abs=%.9g conv_state max_abs=%.9g\n", Tc, n_out, lg_d, cv_d);
        return true;
    }

    // Runs body(Tc, n_out) through its graph, captured on first use. Capture records without executing, so a graph
    // that cannot be instantiated runs the body eagerly (and that key stays eager).
    // two-card batch: capture (device 0 segment on st, device 1 segment after the cut's switch) on the first call of a key,
    // then replay G0 on device 0, an event on device 0's stream, and G1 on device 1 after the wait. A failed capture runs the
    // batch eagerly (once logged) and routes the later batches eagerly.
    bool run_split_graphed(int Tc, int n_out, int key) {
        if (!graphs0.count(key) || !graphs1.count(key)) {
            if (!set_view(0) || api.graph_begin(st) != 0) return split_fallback(Tc, n_out);
            split_cap = 1;
            const bool okc = body(Tc, n_out, true);
            const bool cap1 = split_cap == 2;
            split_cap = 0;
            if (!okc) split_diag("body", Tc, n_out);   // the captures are still open here: their status is read
            void * e1 = nullptr;
            if (cap1) {
                e1 = api.graph_end(arenas[1].st);   // device 1 is current: the cut switched to it
            } else {
                void * x = api.graph_end(st);       // the device-0 capture is still open: close it (device 0 is current)
                if (x) graph_free_(x);
            }
            if (!okc || !cap1 || !e1 || !cap_exec0) {
                if (e1) graph_free_(e1);
                if (cap_exec0) graph_free_(cap_exec0);
                cap_exec0 = nullptr;
                return split_fallback(Tc, n_out);
            }
            graphs0[key] = cap_exec0;
            graphs1[key] = e1;
            cap_exec0 = nullptr;
        }
        if (!set_view(0)) return split_fail("view 0", __LINE__);
        tok_wait(0, st);
        if (graph_launch_(0, graphs0[key], st) != 0) return split_fail("graph launch G0", __LINE__);
        tok_record(0, st);
        if (!api.ev_record(ev_xfer, st)) return split_fail("event record", __LINE__);
        if (!set_view(1)) return split_fail("view 1", __LINE__);
        if (!api.ev_wait(ev_xfer, arenas[1].st)) return split_fail("event wait", __LINE__);
        tok_wait(1, arenas[1].st);
        if (graph_launch_(1, graphs1[key], arenas[1].st) != 0) return split_fail("graph launch G1", __LINE__);
        tok_record(1, arenas[1].st);
        return true;   // the view stays on device 1 for the outputs' copies
    }
    // two-card: a failed call logs its line and the sticky error name (single-card: silent, the same false as before)
    bool split_fail(const char * what, int line) {
        if (!two_card) { IKF_FALSE_AT(); return false; }
        const int ec = api.rt_take_last_error ? api.rt_take_last_error() : -1;
        LLAMA_LOG_ERROR("llama-inkling-fast.cpp:%d two-card %s failed: last error %d (%s)\n", line, what, ec,
                        ec > 0 && api.rt_error_name ? api.rt_error_name(ec) : "none");
        { IKF_FALSE_AT(); return false; }
    }
    // logs the sticky error (cleared by the read) and the capture status of both streams
    void split_diag(const char * what, int Tc, int n_out) {
        const int ec = api.rt_take_last_error ? api.rt_take_last_error() : -1;
        const int c0 = api.rt_stream_capture_status ? api.rt_stream_capture_status(arenas[0].st) : -1;
        const int c1 = api.rt_stream_capture_status ? api.rt_stream_capture_status(arenas[1].st) : -1;
        LLAMA_LOG_ERROR("%s: two-card graph %s failed (T=%d outputs=%d): last error %d (%s), capture status dev0 %d dev1 %d\n",
                        __func__, what, Tc, n_out, ec, ec && api.rt_error_name ? api.rt_error_name(ec) : "none", c0, c1);
    }
    // the eager run of a batch whose split capture failed; the failed attempt's deferred state is dropped first. The split
    // graphs are disabled for the rest of the process after this (and the sticky error is cleared before the eager run).
    bool split_fallback(int Tc, int n_out) {
        LLAMA_LOG_WARN("%s: two-card graph capture failed (T=%d, outputs=%d): batches run eagerly from now on\n", __func__, Tc, n_out);
        g_split_graphs_failed = true;
        split_graphs = false;
        if (api.rt_take_last_error) (void) api.rt_take_last_error();
        split_cap = 0;
        pend.on = false;
        nb = 0;
        if (!set_view(0)) { IKF_FALSE_AT(); return false; }
        return body(Tc, n_out, true);
    }
    // device 1's launches of one steady-state batch (the same calls as the serial path below); runs on the worker
    int tp2_dev1_launch(const Tp2Job & j) {
        if (!api.rt_set_device || api.rt_set_device(j.ord) != 0) return -1;
        if (!j.execs) return graph_launch_(1, j.exec1, j.s1, false);
        const bool okf = api.tp_seq_bump(j.base, 128u, j.s1) == 0 && api.ev_record(j.evf, j.s1) &&
                         api.ev_wait(j.evf, j.side) && graph_launch_(1, j.execs, j.side, false) == 0;
        int r = okf ? graph_launch_(1, j.exec1, j.s1, false) : -1;
        if (r == 0 && (!api.ev_record(j.evj, j.side) || !api.ev_wait(j.evj, j.s1))) r = -1;
        return r;
    }
    void tp2_par_loop() {
        std::unique_lock<std::mutex> lk(tp2_par_mtx);
        for (;;) {
            tp2_par_cv.wait(lk, [this] { return tp2_par_job || tp2_par_quit; });
            if (!tp2_par_job) return;
            const Tp2Job j = tp2_par_jb;
            lk.unlock();
            const int r = tp2_dev1_launch(j);
            lk.lock();
            tp2_par_res = r;
            tp2_par_job = false;
            tp2_par_done = true;
            tp2_par_cv.notify_all();
        }
    }
    void tp2_par_post(const Tp2Job & j) {
        std::lock_guard<std::mutex> lk(tp2_par_mtx);
        if (!tp2_par_th.joinable()) tp2_par_th = std::thread([this] { tp2_par_loop(); });
        tp2_par_jb = j;
        tp2_par_job = true;
        tp2_par_done = false;
        tp2_par_cv.notify_all();
    }
    int tp2_par_wait() {
        std::unique_lock<std::mutex> lk(tp2_par_mtx);
        tp2_par_cv.wait(lk, [this] { return tp2_par_done; });
        return tp2_par_res;
    }
    void tp2_par_stop() {
        if (!tp2_par_th.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(tp2_par_mtx);
            tp2_par_quit = true;
        }
        tp2_par_cv.notify_all();
        tp2_par_th.join();
    }
    // steady state only (both graphs of key exist): device 1 on the worker, device 0's launch here, then join
    bool run_tp2_par(int key) {
        Tp2Job j;
        j.ord = arenas[1].ord;
        j.s1 = arenas[1].st;
        j.side = tp2_side1;
        j.evf = tp2_evf1;
        j.evj = tp2_evj1;
        j.base = tp2_base[1];
        j.exec1 = graphs1.find(key)->second;
        auto gs = graphs1s.find(key);
        j.execs = gs != graphs1s.end() ? gs->second : nullptr;
        if (!set_view(0)) { IKF_FALSE_AT(); return false; }
        tp2_par_post(j);
        tp2_t_l1 = std::chrono::steady_clock::now();
        const bool okg = graph_launch_(0, graphs.find(key)->second, st, false) == 0;
        const int r1 = tp2_par_wait();
        if (r1 != 0) { IKF_FALSE_AT(); return false; }
        return okg;
    }
    bool run_graphed(int Tc, int n_out) {
        pm4.tick();
        static const int runner_mode = [] { const char * e = std::getenv("IKF_RUNNER"); return e ? std::atoi(e) : 0; }();
        if (runner_mode == 2 && !rd_on) return run_segmented(Tc, n_out);
        if (runner_mode == 1 && !rd_on && api.rec_begin && api.prog_launch) {
            const int key = (Tc * IKF_GRAPH_KEY_T + n_out) * 128 + key_mode();
            auto it = progs.find(key);
            static const bool trace = std::getenv("IKF_RUNNER_TRACE") != nullptr;
            if (it == progs.end()) {
                if (trace) fprintf(stderr, "IKF_RUNNER: recording T=%d out=%d\n", Tc, n_out);
                if (!api.rec_begin()) { IKF_FALSE_AT(); return false; }
                const bool ok = body(Tc, n_out, true);
                void * prog = api.rec_end();
                if (trace) fprintf(stderr, "IKF_RUNNER: recorded ok=%d prog=%p\n", (int) ok, prog);
                if (!ok || !prog) {
                    if (prog) api.prog_free(prog);
                    LLAMA_LOG_ERROR("%s: runner program recording failed (T=%d, outputs=%d)\n", __func__, Tc, n_out);
                    { IKF_FALSE_AT(); return false; }
                }
                it = progs.emplace(key, prog).first;
                LLAMA_LOG_DEBUG("%s: recorded runner program T=%d outputs=%d\n", __func__, Tc, n_out);
            }
            if (trace) fprintf(stderr, "IKF_RUNNER: launch\n");
            const bool lok = api.prog_launch(it->second, st);
            if (trace) { const int sr = api.stream_sync(st); fprintf(stderr, "IKF_RUNNER: launched ok=%d sync=%d\n", (int) lok, sr); }
            return lok;
        }
        // the sequence mix is device data (MS), but a multi-sequence batch takes the per-token attention kernel.
        // The LOG row parity (IKF_PIPE: LOG1 for odd positions) is part of the key: the head writes LOG at capture.
        const int key0 = ((Tc * IKF_GRAPH_KEY_T + n_out) * 128 + key_mode()) * 2 + (LOG == LOG1 && LOG1 ? 1 : 0);
        const int key = hs_now ? -key0 - 1 : key0;   // IKF_HEAD_SPLIT rounds: their own graphs on both cards
        if (two_card) return run_split_graphed(Tc, n_out, key);
        static const bool tp2_par = [] { const char * e = std::getenv("IKF_TP2_PAR_LAUNCH"); return e && std::atoi(e) == 1; }();
        if (tp2 && tp2_par) {
            auto g1p = graphs1.find(key);
            auto g0p = graphs.find(key);
            if (g1p != graphs1.end() && g1p->second && g0p != graphs.end() && g0p->second) return run_tp2_par(key);
        }
        if (tp2) {   // IKF_TP=2: device 1's graph (its part of the batch) on its stream, then device 0's below
            auto g1 = graphs1.find(key);
            if (g1 == graphs1.end()) {
                if (!set_view(1)) { IKF_FALSE_AT(); return false; }
                void * exec1 = nullptr;
                bool ok1 = false;
                const bool side = tp2_stream && tp2_stream_mode == 2;
                tp2_side_cap = side;
                tp2_side_rec.clear();
                if (api.graph_begin(st) == 0) {
                    ok1 = tp2_dev1_body(Tc);
                    exec1 = api.graph_end(st);
                }
                tp2_side_cap = false;
                void * execs = nullptr;
                if (ok1 && exec1 && side) {   // the push agents of this batch shape, in visit order, on the side stream
                    ok1 = false;
                    if (api.graph_begin(tp2_side1) == 0) {
                        bool oks = true;
                        for (const Tp2Push & r : tp2_side_rec) {
                            oks = oks && api.tp_push_agent(r.units, r.dst, r.nu, tp2_base[1], r.e, tp2_err[1], 2, tp2_side1) == 0;
                        }
                        execs = api.graph_end(tp2_side1);
                        ok1 = oks && execs;
                    }
                }
                if (!set_view(0)) { IKF_FALSE_AT(); return false; }
                if (!ok1 || !exec1) {
                    if (exec1) graph_free_(exec1);
                    if (execs) graph_free_(execs);
                    LLAMA_LOG_ERROR("%s: IKF_TP=2: device-1 graph capture failed (T=%d, outputs=%d)\n", __func__, Tc, n_out);
                    { IKF_FALSE_AT(); return false; }
                }
                g1 = graphs1.emplace(key, exec1).first;
                if (execs) graphs1s[key] = execs;
            }
            if (!set_view(1)) { IKF_FALSE_AT(); return false; }
            int r1 = 0;
            const auto tl0 = std::chrono::steady_clock::now();
            pm4.span_begin(tl0);
            auto gs = graphs1s.find(key);
            if (gs != graphs1s.end()) {   // bump, fork the agents, device 1's graph, join
                const bool okf = api.tp_seq_bump(tp2_base[1], 128u, st) == 0 && api.ev_record(tp2_evf1, st) &&
                                 api.ev_wait(tp2_evf1, tp2_side1) && graph_launch_(1, gs->second, tp2_side1, false) == 0;
                r1 = okf ? graph_launch_(1, g1->second, st, false) : -1;
                if (r1 == 0 && (!api.ev_record(tp2_evj1, tp2_side1) || !api.ev_wait(tp2_evj1, st))) r1 = -1;
            } else {
                r1 = graph_launch_(1, g1->second, st);
            }
            {   // host time of device 1's launches (bump + fork + side graph + graph + join): a stall here holds device 0
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
                if (ms > 20.0) LLAMA_LOG_WARN("%s: IKF_TP=2: device-1 launch took %.1f ms on the host (T=%d)\n", __func__, ms, Tc);
            }
            tp2_t_l1 = std::chrono::steady_clock::now();
            if (!set_view(0) || r1 != 0) { IKF_FALSE_AT(); return false; }
        }
        auto it = graphs.find(key);
        const auto tc0 = std::chrono::steady_clock::now();
        if (tp2) pm4.span_end(tc0);   // IKF_PM4_LOG: device-1 launch start to device-0 launch start
        if (tp2) {   // host gap between device 1's launch and the start of device 0's capture / launch
            const double ms = std::chrono::duration<double, std::milli>(tc0 - tp2_t_l1).count();
            if (ms > 20.0) LLAMA_LOG_WARN("%s: IKF_TP=2: %.1f ms between device-1 launch and device-0 (T=%d)\n", __func__, ms, Tc);
        }
        if (it == graphs.end()) {
            if (api.graph_begin(st) != 0) {
                return body(Tc, n_out, true);
            }
            const bool okc = body(Tc, n_out, true);
            void * exec = api.graph_end(st);
            if (!okc) {
                if (exec) graph_free_(exec);
                LLAMA_LOG_ERROR("%s: graph capture failed (T=%d, outputs=%d)\n", __func__, Tc, n_out);
                { IKF_FALSE_AT(); return false; }
            }
            it = graphs.emplace(key, exec).first;
            if (tp2) {
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
                if (ms > 20.0) LLAMA_LOG_WARN("%s: IKF_TP=2: device-0 capture took %.1f ms (T=%d, device 1 already launched)\n", __func__, ms, Tc);
            }
            if (!exec) {
                LLAMA_LOG_WARN("%s: graph instantiation failed (T=%d, outputs=%d); eager\n", __func__, Tc, n_out);
                return body(Tc, n_out, true);
            }
            LLAMA_LOG_DEBUG("%s: captured batch graph T=%d outputs=%d\n", __func__, Tc, n_out);
        }
        if (!it->second) {
            return body(Tc, n_out, true);
        }
        const auto tg0 = std::chrono::steady_clock::now();
        const bool okg = graph_launch_(0, it->second, st) == 0;
        if (tp2) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
            if (ms > 20.0) LLAMA_LOG_WARN("%s: IKF_TP=2: device-0 launch took %.1f ms on the host (T=%d)\n", __func__, ms, Tc);
        }
        return okg;
    }

    // ---- IKF_PIPE_MB (two cards) ----
    // Allocates set 1 (host stage, device MS | TOK | POS and IDX on both devices, handoff slots) and records set 0 from the
    // members. Called by create() after the device-1 scratch exists.
    bool mb_setup() {
        if (!two_card || !scr[1].MS || !scr[1].IDX) { IKF_FALSE_AT(); return false; }
        MbSet & a = mb_set[0];
        a.stage = stage;
        a.MS = MS;
        a.IDX = IDX;
        a.MS1 = scr[1].MS;
        a.IDX1 = scr[1].IDX;
        a.xslot = xslot;
        a.xslot_m = xslot_m;
        a.xslot_b = xslot_b;
        a.xerr = xerr;
        a.xerr_h = xerr_h;

        MbSet & b = mb_set[1];
        int32_t * sa = (int32_t *) api.rt_host_malloc((size_t) (3 * IKF_MS_T + 3 * IKF_MAX_CHUNK) * sizeof(int32_t));
        if (!sa) { IKF_FALSE_AT(); return false; }
        allocs.push_back({ sa, true });
        std::memset(sa, 0, (size_t) 3 * IKF_MS_T * sizeof(int32_t));
        b.stage = sa + 3 * IKF_MS_T;
        const size_t nms = (size_t) (3 * IKF_MS_T + 2 * IKF_MAX_CHUNK) * sizeof(int32_t);
        const size_t nidx = (size_t) chunk * sizeof(int32_t);
        b.MS = (int32_t *) dalloc_on(0, nms);
        b.IDX = (int32_t *) dalloc_on(0, nidx);
        b.MS1 = (int32_t *) dalloc_on(1, nms);
        b.IDX1 = (int32_t *) dalloc_on(1, nidx);
        const size_t xb = api.xdev_slot_bytes(IKF_MAX_STATES + 1, chunk, D);
        const size_t xbm = api.xdev_slot_bytes(1, len * 4 * IKF_MS_T, D);
        const size_t xbb = api.xdev_slot_bytes(IKF_MAX_STATES, chunk, D);
        b.xslot = xb ? api.xdev_alloc_slot(xb) : nullptr;
        b.xerr = (unsigned *) api.xdev_alloc_slot(6 * sizeof(unsigned));
        b.xslot_m = xbm ? api.xdev_alloc_slot(xbm) : nullptr;
        b.xslot_b = xbb ? api.xdev_alloc_slot(xbb) : nullptr;
        b.xerr_h = (unsigned *) api.rt_host_malloc(6 * sizeof(unsigned));
        if (!b.MS || !b.IDX || !b.MS1 || !b.IDX1 || !b.xslot || !b.xerr || !b.xslot_m || !b.xslot_b || !b.xerr_h) { IKF_FALSE_AT(); return false; }
        allocs.push_back({ b.xerr_h, true });
        return true;
    }
    // Makes set k the members' tables and handoff slots. Called with view 0 (the device-1 scratch pointers are updated too).
    void use_mb_set(int k) {
        const MbSet & m = mb_set[k];
        stage = m.stage;
        MS = m.MS;
        TOK = MS + 3 * IKF_MS_T;
        POS = TOK + IKF_MAX_CHUNK;
        IDX = m.IDX;
        scr[0].MS = MS;
        scr[0].TOK = TOK;
        scr[0].POS = POS;
        scr[0].IDX = IDX;
        scr[1].MS = m.MS1;
        scr[1].TOK = m.MS1 + 3 * IKF_MS_T;
        scr[1].POS = scr[1].TOK + IKF_MAX_CHUNK;
        scr[1].IDX = m.IDX1;
        xslot = m.xslot;
        xslot_m = m.xslot_m;
        xslot_b = m.xslot_b;
        xerr = m.xerr;
        xerr_h = m.xerr_h;
    }
    // A batch is split when IKF_PIPE_MB is on, it holds >= 2 sequence segments, and rel (its output rows) is strictly
    // ascending so each micro-batch owns a contiguous run of logits rows. The debug traces, the lookahead and the route dump
    // keep the whole batch.
    bool mb_applicable(const int32_t * tseq, int Tc, const std::vector<int32_t> & rel) const {
        if (!mb_on || mb_sub || diff_on || lk.on || route_dump_file() != nullptr) return false;
        int nseg = 0;
        for (int t = 0; t < Tc; ++t) nseg += (t == 0 || tseq[t] != tseq[t - 1]) ? 1 : 0;
        if (nseg < 2) return false;
        for (size_t k = 0; k < rel.size(); ++k) {
            if (rel[k] < 0 || rel[k] >= Tc || (k > 0 && rel[k] <= rel[k - 1])) return false;
        }
        return true;
    }
    // One batch as two micro-batches, A (the first segments) then B, run one after the other through run_chunk (mb_sub).
    // A uses set 0 and tap rows [0, TA); B uses set 1 and tap rows [TA, Tc). Each has its own segments, positions, head rows
    // (rel rebased to its start; logits rows row0 and row0 + nA) and device tables. Bookkeeping runs once per sequence here,
    // after both; a batch split this way records no steps (step_len 0: no fast rewind across it).
    bool run_chunk_mb(const int32_t * tok, const int32_t * tseq, int Tc, const std::vector<int32_t> & rel, float * logits,
                      int64_t n_vocab, int64_t row0, const llama_inkling_taps * taps, const int64_t * rows) {
        std::vector<int> seg0;
        for (int t = 0; t < Tc; ++t) {
            if (t == 0 || tseq[t] != tseq[t - 1]) seg0.push_back(t);
        }
        const int nseg = (int) seg0.size();
        seg0.push_back(Tc);
        int h = 1;   // the segment boundary nearest the middle of the batch
        for (int g = 2; g < nseg; ++g) {
            if (std::abs(2 * seg0[g] - Tc) < std::abs(2 * seg0[h] - Tc)) h = g;
        }
        const int TA = seg0[h], TB = Tc - TA;
        int nA = 0;
        while (nA < (int) rel.size() && rel[nA] < TA) ++nA;
        const std::vector<int32_t> relA(rel.begin(), rel.begin() + nA);
        std::vector<int32_t> relB;
        for (size_t k = (size_t) nA; k < rel.size(); ++k) relB.push_back(rel[k] - TA);

        struct MbReset {   // the members go back to set 0 and tap row 0 whatever the outcome
            impl * p;
            ~MbReset() {
                p->mb_sub = false;
                p->tap_row0 = 0;
                p->use_mb_set(0);
            }
        } mb_reset{ this };
        if (!set_view(0)) { IKF_FALSE_AT(); return false; }
        mb_sub = true;
        use_mb_set(0);
        tap_row0 = 0;
        if (!run_chunk(tok, tseq, TA, relA, logits, n_vocab, row0, taps, rows)) { IKF_FALSE_AT(); return false; }
        use_mb_set(1);
        tap_row0 = TA;
        if (!run_chunk(tok + TA, tseq + TA, TB, relB, logits, n_vocab, row0 + nA, taps, rows ? rows + TA : nullptr)) { IKF_FALSE_AT(); return false; }
        for (int g = 0; g < nseg; ++g) {   // per sequence, as run_chunk: positions, history, batch end, snapshot
            Seq & q = sq[tseq[seg0[g]]];
            const int n = seg0[g + 1] - seg0[g];
            q.step_start = q.n_past;
            q.step_len = 0;
            q.n_past += n;
            q.hist.insert(q.hist.end(), tok + seg0[g], tok + seg0[g + 1]);
            if (q.ends.empty() || q.ends.back() != q.n_past) q.ends.push_back(q.n_past);
            save_snap(tseq[seg0[g]], n > 1);
        }
        return true;
    }

    // rows of one sequence's SWA ring with IKF_VR_SWASTAGE on (the ring holds the last cap rows of the sequence)
    int swa_seq_cap() const { return n_swa + IKF_SWA_SLACK; }
    // IKF_MEM line: per-sequence SWA ring, staging ring and MiB saved, per device (K and V)
    void swa_stage_log() const {
        if (!swa_stage_on) return;
        const double MiB = 1024.0 * 1024.0;
        for (int d = 0; d < (int) arenas.size(); ++d) {
            const std::vector<Layer> & tab = tp2 ? (d == 1 ? wdev1.L : L) : L;
            double seq_b = 0, stg_b = 0, old_b = 0;
            for (int il = 0; il < n_slot; ++il) {
                if (!tp2 && owner_dev[il] != d) continue;
                const Layer & l = tab[(size_t) il];
                if (!l.swa || !l.stg_k) continue;
                const double rb = (double) kv_row_bytes(l);
                seq_b += 2.0 * l.cap * rb;
                stg_b += 2.0 * l.cap_st * rb;
                old_b += 2.0 * (n_swa + chunk) * rb;
            }
            const double saved_b = (double) n_seq * (old_b - seq_b) - stg_b;
            LLAMA_LOG_WARN("IKF_MEM SWASTAGE dev%d: per-seq ring %.1f MiB (%d rows, was %d) | staging %.1f MiB (%d rows) | "
                           "saved %.1f MiB (n_seq %d)\n", d, seq_b / MiB, swa_seq_cap(), n_swa + chunk, stg_b / MiB, n_swa + chunk,
                           saved_b / MiB, n_seq);
        }
    }
    // IKF_VR_SWASTAGE: moves the SWA rows of sequence s at positions [a, b) between its ring (slot p % cap) and the staging
    // ring (slot p % cap_st) of every SWA visit, on each card's stream. in: ring -> staging; else staging -> ring.
    bool swa_stage_move(int s, int32_t a, int32_t b, bool in) {
        if (b <= a) return true;
        auto move_layer = [&](const Layer & l, int d) -> bool {
            if (!l.swa || !l.stg_k || !l.stg_v || !l.kc || !l.vc) return true;
            const size_t rb = kv_row_bytes(l);
            if (!dev_enter(d)) return false;
            void * const sd = arenas[d].st;
            char * const rk = (char *) l.kc + (size_t) s * l.cap * rb;
            char * const rv = (char *) l.vc + (size_t) s * l.cap * rb;
            for (int32_t p = a; p < b; ) {
                const int32_t ri = p % l.cap, gi = p % l.cap_st;
                const int32_t n = std::min<int32_t>({ b - p, l.cap - ri, l.cap_st - gi });
                const size_t nb = (size_t) n * rb;
                char * const gk = (char *) l.stg_k + (size_t) gi * rb;
                char * const gv = (char *) l.stg_v + (size_t) gi * rb;
                char * const sk = rk + (size_t) ri * rb;
                char * const sv = rv + (size_t) ri * rb;
                if (in) {
                    if (api.memcpy(gk, sk, nb, 2, sd) != 0 || api.memcpy(gv, sv, nb, 2, sd) != 0) return false;
                } else {
                    if (api.memcpy(sk, gk, nb, 2, sd) != 0 || api.memcpy(sv, gv, nb, 2, sd) != 0) return false;
                }
                p += n;
            }
            return true;
        };
        bool ok = true;
        for (int il = 0; ok && il < n_slot; ++il) {
            if (!L[il].swa) continue;
            if (tp2) {   // both cards hold their own shard of every SWA visit
                ok = move_layer(L[il], 0) && move_layer(wdev1.L[(size_t) il], 1);
            } else {
                ok = move_layer(L[il], owner_dev[il]);
            }
        }
        return dev_enter(view) && ok;
    }

    // ---- one batch (T <= IKF_MAX_CHUNK) ----
    // tok / tseq: Tc token ids and their sequences. The tokens of one sequence are contiguous (a segment) and continue
    // at that sequence's n_past. More than one segment needs Tc <= IKF_MS_T. rel: chunk-relative rows that want logits,
    // in order; logits row row0 + k <- rel[k]. Per segment: appends the tokens to the sequence's hist, advances its
    // n_past, records the batch end and snapshots its conv history. The batch end is the only point where a rewind
    // may restore (replaying the recorded batches of one sequence reproduces its state; a batch shared with other
    // sequences replays alone, which can differ in the last bits of the T-dependent kernels).
    bool run_chunk(const int32_t * tok, const int32_t * tseq, int Tc, const std::vector<int32_t> & rel, float * logits,
                   int64_t n_vocab, int64_t row0, const llama_inkling_taps * taps = nullptr, const int64_t * rows = nullptr) {
        pp_host_entry = std::chrono::steady_clock::now();   // IKF_TP2_HOSTT: host time outside the engine / engine prep
        const int n_out = (int) rel.size();
        // the SWA ring (cap = n_swa + chunk) and the chunk buffers hold at most chunk rows per batch
        if (Tc > chunk) {
            LLAMA_LOG_ERROR("%s: batch of %d tokens exceeds the chunk size %d (IKF_CHUNK)\n", __func__, Tc, chunk);
            { IKF_FALSE_AT(); return false; }
        }
        w16_host_chunk_begin(Tc);   // IKF_W16_HOST: the request order is recorded over one prefill chunk
        if (mb_applicable(tseq, Tc, rel)) return run_chunk_mb(tok, tseq, Tc, rel, logits, n_vocab, row0, taps, rows);
        const auto t_chunk0 = std::chrono::steady_clock::now();   // DSPARK_STEP_TIMING
        diag_chunk_begin(tok, tseq, Tc, rel.size());
        // two-card split: the batch starts and ends on device 0 (set_view); the guard restores it on every return
        struct ViewReset {
            impl * p;
            ~ViewReset() { p->set_view(0); }
        } view_reset{ this };
        if (!set_view(0)) { IKF_FALSE_AT(); return false; }
        tok_wait(0, arenas[0].st);
        diff_active = diff_on && !diff_done && (diff_target < 0 ? Tc > 1 : diff_calls == diff_target);
        diff_calls++;
        if (diff_active) {
            uint64_t hsh = 1469598103934665603ull;
            for (int t = 0; t < Tc; ++t) {
                const uint64_t parts[3] = { (uint64_t) (uint32_t) tok[t], (uint64_t) (uint32_t) tseq[t],
                                            (uint64_t) (uint32_t) sq[tseq[t]].n_past };
                for (uint64_t x : parts) {
                    hsh ^= x;
                    hsh *= 1099511628211ull;
                }
            }
            diff_hash = hsh;
            diff_tc = Tc;
            diff_nout = (int) rel.size();
            stage_rec.clear();
        }
        // segments
        int seg0[IKF_MS_T + 1];
        int nseg = 0;
        for (int t = 0; t < Tc; ++t) {
            if (t == 0 || tseq[t] != tseq[t - 1]) {
                if (nseg == IKF_MS_T) {
                    LLAMA_LOG_ERROR("%s: too many sequence segments in one batch\n", __func__);
                    { IKF_FALSE_AT(); return false; }
                }
                seg0[nseg++] = t;
            }
        }
        seg0[nseg] = Tc;
        if (nseg > 1 && Tc > ikf_t_fast()) {
            LLAMA_LOG_ERROR("%s: a multi-sequence batch is limited to %d tokens\n", __func__, ikf_t_fast());
            { IKF_FALSE_AT(); return false; }
        }
        for (int g = 0; g < nseg; ++g) {
            for (int h = 0; h < g; ++h) {
                if (tseq[seg0[h]] == tseq[seg0[g]]) {
                    LLAMA_LOG_ERROR("%s: sequence %d is not contiguous in the batch\n", __func__, tseq[seg0[g]]);
                    { IKF_FALSE_AT(); return false; }
                }
            }
            const int q = tseq[seg0[g]];
            if (q < 0 || q >= n_seq || sq[q].n_past + (seg0[g + 1] - seg0[g]) > n_ctx) {
                LLAMA_LOG_ERROR("%s: sequence %d out of range or its context of %d tokens exceeded\n", __func__, q, n_ctx);
                { IKF_FALSE_AT(); return false; }
            }
        }
        cur_seq = tseq[0];
        cur_multi = nseg > 1;
        cur_stage = swa_stage_on && !cur_multi && Tc > IKF_MS_T;
        struct StageReset {   // the staging flag is per batch
            impl * p;
            ~StageReset() { p->cur_stage = false; }
        } stage_reset{ this };
        // IKF_KV_SPILL (B5): the batch runs the spill split when a sequence reaches past spill_c1 (rows >= spill_c1 are in dev0)
        cur_spill = false;
        for (int g = 0; g < nseg && spill_c1 > 0; ++g) {
            if (sq[tseq[seg0[g]]].n_past + (seg0[g + 1] - seg0[g]) > spill_c1) cur_spill = true;
        }
        {
            // IKF_ATT_FUSE: the segment WMMA kernel covers a segment when GQA * len <= 16 (GQA = 3)
            static const bool fuse_on = [] { const char * e = std::getenv("IKF_ATT_FUSE"); return e && std::atoi(e) != 0; }();
            cur_segall = cur_multi && fuse_on;
            for (int g = 0; g < nseg && cur_segall; ++g) {
                if (3 * (seg0[g + 1] - seg0[g]) > 16) cur_segall = false;
            }
        }
        // longest segment (one sequence's rows in this batch): the kernels write its steps 0..len-1 (t - g0), stride n_tok
        int max_seg = 0;
        for (int g = 0; g < nseg; ++g) max_seg = std::max(max_seg, seg0[g + 1] - seg0[g]);
        {
            // IKF_ATT_NKV_MT (default on): shard segment kernel with NT = ceil(GQA * max_seg / 16) query tiles per kv head (1..3),
            // so segments of up to 16 * NT / GQA rows take it (no per-token fallback). Off (IKF_ATT_NKV_MT=0), or the debug
            // kernels (IKF_ATT_ABL / IKF_ATT_DIRECT), or the rfp runner (IKF_RUNNER): NT = 1 as before.
            static const bool nkv_mt = [] { const char * e = std::getenv("IKF_ATT_NKV_MT"); return !(e && std::atoi(e) == 0); }();
            static const bool dbg = [] {
                const char * a = std::getenv("IKF_ATT_ABL"), * d = std::getenv("IKF_ATT_DIRECT"), * r = std::getenv("IKF_RUNNER");
                return (a && std::atoi(a) != 0) || (d && std::atoi(d) != 0) || (r && std::atoi(r) != 0);
            }();
            static const bool fuse_env = [] { const char * e = std::getenv("IKF_ATT_FUSE"); return e && std::atoi(e) != 0; }();
            const int rows = 3 * max_seg;   // GQA rows per token (IKF_GQA)
            cur_segnt  = (cur_multi && nkv_mt && !dbg) ? std::min(std::max((rows + 15) / 16, 1), 3) : 1;
            cur_segfit = cur_multi && fuse_env && rows <= 16 * cur_segnt;
        }
        rec_steps = fast_rw && Tc >= 2 && Tc <= ikf_t_fast() && max_seg <= n_tok;
        // IKF_ROUTE_DUMP: verify-size batches are dumped (eager: the route reads need the host, so no graphs or runner)
        rd_on = Tc >= 2 && Tc <= 32 && route_dump_file() != nullptr;
        rd_visit = 0;
        if (rd_on) {
            g_rd_step++;
        }

        // IKF_GPU_ARGMAX leaves uploads in flight after this call: the staging is rewritten below, so its last upload
        // must have run. The logits of the previous graphed batch of this decode call are copied before LOG is reused.
        if (gpu_argmax && ev_h2d[0] && api.ev_sync(ev_h2d[0]) != 0) { IKF_FALSE_AT(); return false; }
        if (gpu_argmax && (two_card || tp2) && ev_h2d_d1 && api.ev_sync(ev_h2d_d1) != 0) return split_fail("staging wait (device 1)", __LINE__);
        dev_rows_valid = false;   // this batch overwrites LOG
        if (lazy_on && !materialize()) { IKF_FALSE_AT(); return false; }
        LOG = LOG0;
        scr_lazy = false;
        scr_lazy_done = false;

        int32_t * sms = stage - 3 * IKF_MS_T;   // MS table, right before TOK in the stage (and on the device)
        for (int g = 0; g < nseg; ++g) {
            const int q = tseq[seg0[g]];
            for (int t = seg0[g]; t < seg0[g + 1]; ++t) {
                stage[t] = tok[t];
                stage[IKF_MAX_CHUNK + t] = sq[q].n_past + (t - seg0[g]);
                if (Tc <= ikf_t_fast()) {
                    sms[t] = q;
                    sms[IKF_MS_T + t] = seg0[g];
                    sms[2 * IKF_MS_T + t] = seg0[g + 1] - seg0[g];
                }
            }
        }
        if (rd_on) {   // IKF_ROUTE_DUMP map record: row -> (seq, pos), positions as staged above
            const int32_t hdr[3] = { g_rd_step, -1, Tc };
            route_dump_i32(hdr, 3);
            for (int t = 0; t < Tc; ++t) {
                const int32_t sp[2] = { (int32_t) tseq[t], stage[IKF_MAX_CHUNK + t] };
                route_dump_i32(sp, 2);
            }
        }
        // MS, TOK and POS are one device block (MS | TOK | POS): one upload
        if (api.memcpy(MS, sms, (size_t) (3 * IKF_MS_T + IKF_MAX_CHUNK + Tc) * sizeof(int32_t), 0, st) != 0) { IKF_FALSE_AT(); return false; }
        if (two_card || tp2) {   // device 1 reads the same MS | TOK | POS block from its own copy
            const size_t nms = (size_t) (3 * IKF_MS_T + IKF_MAX_CHUNK + Tc) * sizeof(int32_t);
            if (!set_view(1) || api.memcpy(MS, sms, nms, 0, st) != 0) { IKF_FALSE_AT(); return false; }
            if (gpu_argmax && ev_h2d_d1 && !api.ev_record(ev_h2d_d1, st)) return split_fail("staging guard (MS, device 1)", __LINE__);
            if (!set_view(0)) { IKF_FALSE_AT(); return false; }
        }
        if (emb_host && !emb_dev) {
            const size_t row = (size_t) D * sizeof(uint16_t);
            const char * base = (const char *) model->tok_embd->data;
            for (int t = 0; t < Tc; ++t) {
                std::memcpy((char *) emb_stage + t * row, base + (size_t) tok[t] * model->tok_embd->nb[1], row);
            }
            api.memcpy(EMB, emb_stage, (size_t) Tc * row, 0, st);
            if (tp2) {   // IKF_TP=2: device 1 embeds the same rows (its staging guard covers this copy too)
                if (!set_view(1) || api.memcpy(tp2_emb1, emb_stage, (size_t) Tc * row, 0, st) != 0) { IKF_FALSE_AT(); return false; }
                if (gpu_argmax && ev_h2d_d1 && !api.ev_record(ev_h2d_d1, st)) { IKF_FALSE_AT(); return false; }
                if (!set_view(0)) { IKF_FALSE_AT(); return false; }
            }
        }
        if (gpu_argmax) {
            if (!api.ev_record(ev_h2d[0], st)) { IKF_FALSE_AT(); return false; }   // staging reuse guard (see above)
        }

        // IKF_VR_SWASTAGE: the window rows before this chunk (the query at p0 reads [p0 - n_swa + 1, p0)) go to the staging rings
        // (positions from the same stage table the kernels read; the copies are queued before any visit of this batch)
        const int32_t p0 = stage[IKF_MAX_CHUNK];
        if (cur_stage && !swa_stage_move(cur_seq, std::max<int32_t>(0, p0 - (n_swa - 1)), p0, true)) { IKF_FALSE_AT(); return false; }

        // graphed: decode (T = 1) always; verify-size batches (2..ikf_graph_t_max()) unless IKF_GRAPH_MULTI=0 or a debug
        // dump (host reads inside the body) is on. Graphed batches gather their head rows on device (IDX, uploaded
        // before the launch) and return LOG rows 0..n_out-1 to the caller.
        static const bool multi_on = [] { const char * e = std::getenv("IKF_GRAPH_MULTI"); return !e || std::strcmp(e, "0") != 0; }();
        static const bool dbg_on = std::getenv("IKF_DUMP") != nullptr || std::getenv("IKF_KV_DUMP_DIR") != nullptr;
        // two cards: graphs for verify-size batches only (Tc > 1); single-token batches run eagerly
        const bool graphed = !xs_on && !tp_on && !(tp2 && !tp2_graph) && !(tp_side & 0x1) && !mb_sub && (!two_card || (split_graphs && n_out <= IKF_HEAD_GROUP && Tc > 1)) && !diff_on && !lk.on && !rd_on && !ikf_wire_eager() && (Tc == 1 || (multi_on && !dbg_on && Tc <= std::min(ikf_graph_t_max(), ikf_t_fast())));   // graphs bake the MS-table form: decode path only
        if (graphed) {
            if (Tc > 1 && n_out > 0) {
                for (int g = 0; g < n_out; ++g) {
                    stage[2 * IKF_MAX_CHUNK + g] = rel[g];
                }
                if (two_card && !set_view(1)) return split_fail("view 1 (IDX)", __LINE__);
                if (api.memcpy(IDX, stage + 2 * IKF_MAX_CHUNK, (size_t) n_out * sizeof(int32_t), 0, st) != 0) return split_fail("IDX upload", __LINE__);
                // the IDX upload reads stage too: re-record the staging guard behind it (the next call waits on it
                // before rewriting stage; the guard recorded after the MS upload does not cover this copy)
                if (gpu_argmax && two_card && !api.ev_record(ev_h2d_d1, st)) return split_fail("staging guard (IDX, device 1)", __LINE__);
                if (gpu_argmax && !two_card && !api.ev_record(ev_h2d[0], st)) { IKF_FALSE_AT(); return false; }
            }
            static const bool gc_env = [] { const char * e = std::getenv("IKF_GRAPH_CHECK"); return e && std::atoi(e) == 1; }();
            const bool gc_here = gc_env && Tc > IKF_GRAPH_T_MAX;
            // IKF_HEAD_SPLIT_UNCHAINED: a greedy graphed TP2 batch whose rows are all outputs, in order, runs the split head of
            // the chain rounds (device 1 slice + push inside the graph, device 0 slice + merge below). Other batches: full head.
            bool rel_id = n_out == Tc;
            for (int g = 0; rel_id && g < n_out; ++g) rel_id = rel[g] == g;
            // a batch whose predecessor's logits were read (sampled requests) keeps the full head: no rebuild cost for them
            const bool hs_u = hs_unch && hs_ready && tp2 && gpu_argmax && Tc > 1 && n_out > 0 && rel_id && !gc_here && !pipe_on &&
                              !hs_read;
            hs_read = false;
            hs_now = hs_u;
            const bool ran_g = gc_here ? gc_check(Tc, n_out) : run_graphed(Tc, n_out);
            hs_now = false;
            if (!ran_g) return two_card ? split_fail("graph batch", __LINE__) : false;
            if (!hs_u) hs_pend = false;   // LOG is written in full by this batch
            if (gpu_argmax && n_out > 0) {
                // greedy ids of these rows: async D2H behind the batch, no sync. The logits are not copied here: they
                // are copied when llama_get_logits* asks (materialize), or when the next batch needs LOG.
                const int64_t off = row0 - dec_row0;
                const bool scr = scr_eligible((int) n_out);   // the head of this graph was the screen (IDS, not LOG)
                if (scr && !scr_after_head((int) off, (int) n_out)) return split_fail("screen rows", __LINE__);
                hs_mrg = hs_u;
                hs_bad = false;
                if (hs_u) {
                    // the merge always runs (device 1 pushed its rows; its stamps must be consumed), even without ids below.
                    // The normed rows are kept for hs_fix_full (LOG holds slice 0 only until then).
                    if (!api.hs_merge(LOG, V, hs_V0, (int) n_out, hs_rec, IDS, hs_err, arenas[0].st) ||
                            api.memcpy(hs_sx, HX, (size_t) n_out * D * sizeof(float), 2, arenas[0].st) != 0) {
                        return split_fail("head merge", __LINE__);
                    }
                    hs_pend = true;
                    hs_pend_n = (int) n_out;
                }
                if (ids_ok && off >= 0 && off + n_out <= IKF_MAX_CHUNK) {
                    if (!scr && !hs_u && !api.argmax_rows(LOG, n_out, (int) n_vocab, IDS, nullptr, st)) return split_fail("argmax", __LINE__);
                    if (api.memcpy(ids_ring + off, IDS, (size_t) n_out * sizeof(int32_t), 3, st) != 0) return split_fail("ids copy", __LINE__);
                    if (!api.ev_record(ev_ids[0], st)) return split_fail("ids event", __LINE__);
                    ids_half = 0;
                    ids_row0 = dec_row0;
                    ids_n    = (int) (off + n_out);
                } else {
                    ids_ok = false;
                    ids_n  = 0;
                }
                if (two_card) {   // split: the head rows are on device 1 and are copied now (a lazy copy would run later, on
                    // device 0's view, from device-1 memory)
                    if (api.memcpy(logits + row0 * n_vocab, LOG, (size_t) n_out * n_vocab * sizeof(float), 1, st) != 0) {
                        return split_fail("logits copy", __LINE__);
                    }
                } else {
                    lazy_src = LOG;
                    lazy_dst = logits + row0 * n_vocab;
                    lazy_n   = n_out;
                    lazy_row0 = row0;
                    lazy_on  = true;
                    dev_rows_valid = true;
                    scr_lazy = scr;
                    scr_lazy_off = (int) off;
                    scr_lazy_done = false;
                }
            } else if (n_out > 0 && api.memcpy(logits + row0 * n_vocab, LOG, (size_t) n_out * n_vocab * sizeof(float), 1, st) != 0) {
                return split_fail("logits copy", __LINE__);
            }
        } else {
            // eager head groups: greedy ids per group on device; one group's logits stay on device (lazy) as well
            hs_mrg = false;     // the split head is graphed batches only (IKF_HEAD_SPLIT_UNCHAINED)
            hs_bad = false;
            hs_pend = false;    // LOG is written in full by the groups below
            const int64_t off = row0 - dec_row0;
            const bool ids_here = gpu_argmax && ids_ok && n_out > 0 && off >= 0 && off + n_out <= IKF_MAX_CHUNK;
            const bool lazy_here = ids_here && n_out <= IKF_HEAD_GROUP && !two_card;
            if (n_out > 0 && !ids_here) {
                ids_ok = false;   // the ids of this decode call would have a gap: no ids from here on
                ids_n  = 0;
            }
            const auto th0 = std::chrono::steady_clock::now();
            if (tp2 && Tc > 32) {
                pp_host_prep += std::chrono::duration<double, std::milli>(th0 - pp_host_entry).count();
                if (pp_host_last_done.time_since_epoch().count() != 0) {   // within a request only (gaps between requests > 500 ms)
                    const double o = std::chrono::duration<double, std::milli>(pp_host_entry - pp_host_last_done).count();
                    if (o < 500.0) pp_host_outside += o;
                }
            }
            if (tp2 && !tp2_dev1_part(Tc)) { IKF_FALSE_AT(); return false; }
            const auto th1 = std::chrono::steady_clock::now();
            if (!body(Tc, n_out, false)) { IKF_FALSE_AT(); return false; }
            if (tp2 && Tc > 32) {   // host enqueue time of the eager TP2 prefill batch (pp_stamp_take / IKF_TP2_HOSTT)
                const auto th2 = std::chrono::steady_clock::now();
                pp_host[0] += std::chrono::duration<double, std::milli>(th1 - th0).count();
                pp_host[1] += std::chrono::duration<double, std::milli>(th2 - th1).count();
                pp_host_t0 = th0;
                pp_host_have = true;
            }
            // LM head for the chunk outputs, in groups (eager: T > ikf_graph_t_max() or graphs off)
            for (int g0 = 0; n_out > 0 && g0 < n_out; g0 += IKF_HEAD_GROUP) {
                const int n = std::min(IKF_HEAD_GROUP, n_out - g0);
                // a later group rewrites stage while the previous group's IDX upload may still be queued: drain first
                if (g0 > 0 && api.stream_sync(st) != 0) { IKF_FALSE_AT(); return false; }
                for (int g = 0; g < n; ++g) {
                    stage[2 * IKF_MAX_CHUNK + g] = rel[g0 + g];
                }
                if (api.memcpy(IDX, stage + 2 * IKF_MAX_CHUNK, (size_t) n * sizeof(int32_t), 0, st) != 0) { IKF_FALSE_AT(); return false; }
                if (!head_group(n, IDX)) { IKF_FALSE_AT(); return false; }
                const bool scr = scr_eligible(n);
                if (scr && !scr_after_head((int) off + g0, n)) { IKF_FALSE_AT(); return false; }
                if (diff_active && !scr) {   // the head rows of the traced chunk: LOG and HX (first row each) against the copied logits
                    std::vector<float> lg((size_t) n_vocab), hx((size_t) D);
                    if (api.memcpy(lg.data(), LOG, lg.size() * sizeof(float), 1, st) == 0 &&
                        api.memcpy(hx.data(), HX, hx.size() * sizeof(float), 1, st) == 0) {
                        diff_stage_vec("LOG", std::move(lg));
                        diff_stage_vec("HX", std::move(hx));
                    }
                }
                if (ids_here) {
                    if (!scr && !api.argmax_rows(LOG, n, (int) n_vocab, IDS, nullptr, st)) { IKF_FALSE_AT(); return false; }
                    if (api.memcpy(ids_ring + off + g0, IDS, (size_t) n * sizeof(int32_t), 3, st) != 0) { IKF_FALSE_AT(); return false; }
                }
                if (!lazy_here) {
                    if (scr && !head_exact(scr_sx + (size_t) (off + g0) * D, n, LOG)) { IKF_FALSE_AT(); return false; }
                    const int64_t row = row0 + g0;
                    if (api.memcpy(logits + row * n_vocab, LOG, (size_t) n * n_vocab * sizeof(float), 1, st) != 0) {
                        { IKF_FALSE_AT(); return false; }
                    }
                }
            }
            if (ids_here) {
                if (!api.ev_record(ev_ids[0], st)) { IKF_FALSE_AT(); return false; }
                ids_half = 0;
                ids_row0 = dec_row0;
                ids_n    = (int) (off + n_out);
            }
            if (lazy_here) {
                scr_lazy = scr_eligible((int) n_out);
                scr_lazy_off = (int) off;
                scr_lazy_done = false;
                lazy_src = LOG;
                lazy_dst = logits + row0 * n_vocab;
                lazy_n   = n_out;
                lazy_row0 = row0;
                lazy_on  = true;
                dev_rows_valid = true;
            }
        }
        // IKF_VR_SWASTAGE: the rows the sequence ring keeps after this chunk, queued behind its visits on each card's stream
        if (cur_stage) {
            const int32_t p1 = p0 + Tc;
            if (!swa_stage_move(cur_seq, std::max<int32_t>({ 0, p1 - swa_seq_cap(), p0 - (n_swa - 1) }), p1, false)) { IKF_FALSE_AT(); return false; }
        }
        tok_record(two_card ? 1 : 0, two_card ? arenas[1].st : arenas[0].st);   // the batch's last device segment
        static const bool tap_fused = [] { const char * e = std::getenv("IKF_TAP_FUSED_SYNC"); return !e || std::atoi(e) != 0; }();
        static const bool step_timing = [] { const char * e = std::getenv("DSPARK_STEP_TIMING"); return e && std::atoi(e) != 0; }();
        const bool have_taps = taps && !taps->ids.empty() && rows;
        const auto t_sync0 = step_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
        bool taps_staged = false;
        if (have_taps && tap_fused && !two_card) {
            // tap export copies ride in the same stream segment as the logits readback: one sync for both
            if (!issue_taps(*taps, rows, Tc, taps_staged)) { IKF_FALSE_AT(); return false; }
        }
        // IKF_GPU_ARGMAX, graphed batch, no taps: nothing host-side is read here (ids and logits are copied by event or
        // on request), so the batch is not drained; every later host read of device data is stream-ordered.
        const bool no_drain = gpu_argmax && graphed && n_out > 0 && !have_taps && !two_card;
        // several engines: the MoE fused-queue abort words of this batch are copied before the drain and read after it
        // (a timed-out queue wait leaves the batch's MoE output invalid; the batch fails with a log line)
        bool moe_chk = false;
        {
            std::lock_guard<std::mutex> lock(g_segtok.mu);
            moe_chk = g_segtok.engines >= 2 && api.moe_abort_async && api.moe_abort_read;
        }
        if (moe_chk) {
            if (!api.moe_abort_async(arenas[0].st)) { IKF_FALSE_AT(); return false; }
            if (two_card && !api.moe_abort_async(arenas[1].st)) { IKF_FALSE_AT(); return false; }
        }
        if ((!no_drain || moe_chk) && api.stream_sync(st) != 0) { IKF_FALSE_AT(); return false; }
        if (moe_chk) {
            if (api.stream_sync(arenas[0].st) != 0 || (two_card && api.stream_sync(arenas[1].st) != 0)) { IKF_FALSE_AT(); return false; }
            for (int dv = 0; dv < (two_card ? 2 : 1); ++dv) {
                unsigned int g = 0, n = 0, ntp = 0, to = 0;
                if (api.moe_abort_read(arenas[dv].st, &g, &n, &ntp, &to)) {
                    // to: the MoE queue waits of this batch that timed out (2 s each); the batch's MoE output is invalid
                    if (to > 0) {
                        LLAMA_LOG_WARN("%s: MoE fused queue wait timeouts this batch: %u (device %d, last: group %u, %u/%u gate/up tiles)\n",
                                       __func__, to, arenas[dv].ord, g, n, ntp);
                    }
                    LLAMA_LOG_ERROR("%s: MoE fused queue timeout (group %u, %u/%u gate/up tiles done) on device %d: batch failed\n",
                                    __func__, g, n, ntp, arenas[dv].ord);
                    { IKF_FALSE_AT(); return false; }
                }
            }
        }
        if (tp2) {   // IKF_TP=2: both cards' exchange error words (async copies into pinned memory, one sync each; a timed-out wait fails the batch)
            if (!dev_enter(1) || api.memcpy(tp2_errh + 2, tp2_err[1], 2 * sizeof(unsigned), 3, arenas[1].st) != 0 ||
                !dev_enter(0) || api.memcpy(tp2_errh, tp2_err[0], 2 * sizeof(unsigned), 3, arenas[0].st) != 0 ||
                api.stream_sync(arenas[0].st) != 0 || !dev_enter(1) || api.stream_sync(arenas[1].st) != 0 || !dev_enter(0)) {
                LLAMA_LOG_ERROR("%s: IKF_TP=2: device drain / error word read failed\n", __func__);
                { IKF_FALSE_AT(); return false; }
            }
            if (tp2_errh[0] != 0 || tp2_errh[2] != 0) {
                LLAMA_LOG_ERROR("%s: IKF_TP=2: exchange wait timed out (device 0: code %u seq %u, device 1: code %u seq %u)\n",
                                __func__, tp2_errh[0], tp2_errh[1], tp2_errh[2], tp2_errh[3]);
                // diagnostics: both devices' error words and step bases (then the words are zeroed for the next batch), and both MoE queues
                (void) tp2_err_dump_clear("batch", arenas[0].st, arenas[1].st);
                {
                    for (int dv = 0; dv < 2 && api.moe_abort_async && api.moe_abort_read; ++dv) {
                        unsigned int g = 0, n = 0, ntp = 0, to = 0;
                        if (!dev_enter(dv) || !api.moe_abort_async(arenas[dv].st) || api.stream_sync(arenas[dv].st) != 0) continue;
                        const int r = api.moe_abort_read(arenas[dv].st, &g, &n, &ntp, &to);
                        LLAMA_LOG_ERROR("%s: IKF_TP=2: device %d MoE queue: abort %d timeouts %u (group %u, %u/%u)\n",
                                        __func__, dv, r, to, g, n, ntp);
                    }
                    (void) dev_enter(0);
                }
                { IKF_FALSE_AT(); return false; }
            }
            if (tp2_xph[0]) tp2_xph_take(Tc);
            if (pp_ran && pp_xs[0] && pp_xs[1]) pp_stamp_take(Tc);
            if (Tc > 32) pp_host_take(Tc);
            pp_ran = false;
            // IKF_TP_PK=1 (packed wire, 8-bit seq = step mod 256): before every 64th step both exchange buffers (device-0
            // memory) are set to a byte no step of the next 127 uses, so a unit untouched for 256 steps cannot alias. Both
            // cards are drained here (the error-word read above), so no exchange is in flight.
            static const bool pk = [] {   // must match ik-xdev.cu (packed wire default on, IKF_TP_PK=0 off, off when streaming)
                const char * a = std::getenv("IKF_TP_PK"), * b = std::getenv("IKF_TP_STREAM");
                return !(a && std::atoi(a) == 0) && !(b && std::atoi(b) != 0);
            }();
            if (pk && (++tp2_pk_steps % 64) == 63) {
                unsigned b0 = 0;
                if (!dev_enter(0) || api.memcpy(&b0, tp2_base[0], sizeof(unsigned), 1, arenas[0].st) != 0 ||
                    api.stream_sync(arenas[0].st) != 0) { IKF_FALSE_AT(); return false; }
                const int v = (int) ((((b0 >> 7) + 1u) + 128u) & 0xffu);   // next step's seq8 + 128
                if (api.memset(tp2_S0, v, tp2_xall, arenas[0].st) != 0 || api.memset(tp2_M1, v, tp2_xall, arenas[0].st) != 0 ||
                    api.stream_sync(arenas[0].st) != 0) { IKF_FALSE_AT(); return false; }
                // IKF_TP2_PP_DMA: device 1's receive slots are seq-polled too
                if (pp_R0f && (!dev_enter(1) || api.memset(pp_R0f, v, pp_slot * (size_t) (pp_ring > 0 ? pp_ring : 2 * n_slot), arenas[1].st) != 0 ||
                               api.stream_sync(arenas[1].st) != 0)) { IKF_FALSE_AT(); return false; }
                if (!dev_enter(view)) { IKF_FALSE_AT(); return false; }
            }
        }
        const auto t_sync1 = step_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
        if (two_card) {   // handoff flags: async copy into pinned memory on device 0 (no sync here)
            if (!set_view(0) || api.memcpy(xerr_h, xerr, 6 * sizeof(unsigned), 3, st) != 0) { IKF_FALSE_AT(); return false; }
        }
        if (have_taps) {
            if (two_card && !set_view(0)) { IKF_FALSE_AT(); return false; }   // device-0 tap buffers, after both streams drained
            if (two_card) {   // one export after the drain: all tap rows staged, one sync (write_taps syncs per slot)
                bool staged = false;
                if (!issue_taps(*taps, rows, Tc, staged) || api.stream_sync(st) != 0 || !finish_taps(*taps, rows, Tc, staged)) {
                    { IKF_FALSE_AT(); return false; }
                }
            } else if (tap_fused ? !finish_taps(*taps, rows, Tc, taps_staged) : !write_taps(*taps, rows, Tc)) {
                { IKF_FALSE_AT(); return false; }
            }
        }
        if (two_card) {   // the flag copy (issued above) is complete once device 0 has drained: the taps sync covered it
            if (!have_taps && api.stream_sync(st) != 0) { IKF_FALSE_AT(); return false; }
            for (int k = 0; k < 3; ++k) {
                if (xerr_h[2 * k] != 0) {
                    LLAMA_LOG_ERROR("%s: two-card handoff %d timed out (seq %u)\n", __func__, k, xerr_h[2 * k + 1]);
                    { IKF_FALSE_AT(); return false; }
                }
            }
        }
        if (diff_active && have_taps && rows) {   // what the drafter reads: the first delivered row of each host tap
            for (size_t j = 0; j < taps->host.size() && j < taps->ids.size(); ++j) {
                std::vector<float> row((size_t) D, 0.0f);
                if (taps->host[j]) std::memcpy(row.data(), taps->host[j] + (size_t) rows[0] * D, row.size() * sizeof(float));
                stage_rec.push_back(StageRec { "DRAFT" + std::to_string(taps->ids[j]), false, std::move(row) });
            }
        }
        if (diff_active) {
            diff_finish(logits, n_out, n_vocab);
            diff_active = false;
        }
        if (step_timing) {
            const auto t_end = std::chrono::steady_clock::now();
            auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
                return std::chrono::duration<double, std::milli>(b - a).count();
            };
            fprintf(stderr, "DSPARK_STEP_TIMING engine Tc=%d n_out=%d taps=%d fused=%d | enqueue_to_sync_done_ms=%.3f (stream_sync=%.3f) tap_post_ms=%.3f\n",
                    Tc, n_out, have_taps ? (int) taps->ids.size() : 0, (int) tap_fused,
                    ms(t_chunk0, t_sync1), ms(t_sync0, t_sync1), ms(t_sync1, t_end));
        }

        diag_chunk_end(logits, n_out, n_vocab, row0, dec_row0);
        for (int g = 0; !mb_sub && g < nseg; ++g) {   // a micro-batch leaves the bookkeeping to run_chunk_mb
            Seq & q = sq[tseq[seg0[g]]];
            const int n = seg0[g + 1] - seg0[g];
            q.step_start = q.n_past;
            q.step_len = rec_steps ? n : 0;
            q.n_past += n;
            q.hist.insert(q.hist.end(), tok + seg0[g], tok + seg0[g + 1]);
            if (q.ends.empty() || q.ends.back() != q.n_past) q.ends.push_back(q.n_past);
            save_snap(tseq[seg0[g]], n > 1);
        }
        if (diff_on) {
            for (int g = 0; g < nseg; ++g) diag_digest(tseq[seg0[g]], "end");
        }
        return true;
    }

    // ---- IKF_GPU_ARGMAX / IKF_PIPE ----

    // Copies the held logit rows (lazy_src) to the caller's buffer on request. Synchronous (kind 1) on the stream.
    // IKF_HEAD_SPLIT_UNCHAINED: rebuilds the full LOG of the pending split batch (device 0, all head rows) from hs_sx
    bool hs_fix_full() {
        hs_read = true;   // a sampler reads LOG: the next batch skips the split (its full head would be computed twice)
        if (!hs_pend) return true;
        if (!set_view(0) || !head_exact(hs_sx, hs_pend_n, LOG)) return false;
        hs_pend = false;
        return true;
    }

    bool materialize() {
        if (!lazy_on) return true;
        if (!hs_fix_full()) return false;
        if (!screen_ensure_lazy()) return false;
        lazy_on = false;
        return api.memcpy(lazy_dst, lazy_src, (size_t) lazy_n * V * sizeof(float), 1, st) == 0;
    }

    // Drops the pending lookahead step (IKF_PIPE). Its KV rows lie at positions >= n_past: they are masked for every
    // query of the committed length and overwritten by the next real step. Its conv update is undone from conv_pre,
    // the state before the lookahead was enqueued (which is the state at n_past).
    void pipe_undo() {
        if (!pipe_pend) return;
        api.memcpy(conv_seq_ptr(0, 0), conv_pre, arenas[0].conv_seq * sizeof(float), 2, st);
        pipe_pend = false;
    }

    // One T = 1 step of sequence 0 at position pos, enqueued without a host sync. fed: the input token is the device
    // TOK (the argmax of the previous step, written in stream order), so only POS is uploaded; otherwise tok is
    // uploaded with the MS table. The step's greedy id goes to ids_ring[(pos & 1) * IKF_MAX_CHUNK] and its logit row
    // is LOG of the same parity (LOG0 / LOG1), so the lookahead never overwrites the row of the step being sampled.
    bool t1_launch(int pos, int32_t tok, bool fed) {
        const int par = pos & 1;
        const size_t slot_n = (size_t) 3 * IKF_MS_T + 2 * IKF_MAX_CHUNK;   // MS | TOK | POS: the device block's layout
        int32_t * sl = pipe_stage + (size_t) par * slot_n;
        if (ev_h2d[par] && api.ev_sync(ev_h2d[par]) != 0) { IKF_FALSE_AT(); return false; }   // this slot's previous upload has run
        if (!fed) {
            sl[0] = 0; sl[IKF_MS_T] = 0; sl[2 * IKF_MS_T] = 1;           // one segment of one token, sequence 0
            sl[3 * IKF_MS_T] = tok;
        }
        sl[3 * IKF_MS_T + IKF_MAX_CHUNK] = pos;
        if (fed) {
            if (api.memcpy(POS, sl + 3 * IKF_MS_T + IKF_MAX_CHUNK, sizeof(int32_t), 0, st) != 0) { IKF_FALSE_AT(); return false; }
        } else {
            if (api.memcpy(MS, sl, (3 * IKF_MS_T + IKF_MAX_CHUNK + 1) * sizeof(int32_t), 0, st) != 0) { IKF_FALSE_AT(); return false; }
        }
        if (!api.ev_record(ev_h2d[par], st)) { IKF_FALSE_AT(); return false; }
        LOG = par ? LOG1 : LOG0;
        if (!(ikf_wire_eager() ? body(1, 1, true) : run_graphed(1, 1))) { IKF_FALSE_AT(); return false; }
        // greedy id of the row, and the device feed of the next step (TOK[0]: the graph has already read its input)
        if (!api.argmax_rows(LOG, 1, V, IDS, TOK, st)) { IKF_FALSE_AT(); return false; }
        if (api.memcpy(ids_ring + (size_t) par * IKF_MAX_CHUNK, IDS, sizeof(int32_t), 3, st) != 0) { IKF_FALSE_AT(); return false; }
        return api.ev_record(ev_ids[par], st);
    }

    // IKF_PIPE: one decode call of sequence 0 at position pos (== n_past) with input x; its logits are row out_row.
    // A pending lookahead step is kept when x is the greedy id of the last committed step (the device fed it); otherwise
    // it is undone and the step relaunched with x. The step is then committed (host bookkeeping as run_chunk), and the
    // next step is enqueued with the device argmax as its input before this call returns.
    bool pipe_t1(int pos, int32_t x, int64_t out_row, float * logits, int64_t n_vocab_) {
        bool fed = false;
        if (pipe_pend) {
            const int hp = (pos - 1) & 1;   // the committed step (pos - 1)
            if (api.ev_sync(ev_ids[hp]) != 0) { IKF_FALSE_AT(); return false; }
            pm4.poll();
            const int32_t prev = ids_ring[(size_t) hp * IKF_MAX_CHUNK];
            if (prev == x) {
                fed = true;
                pipe_miss = 0;
            } else {
                // a sampled (non-greedy) stream misses every time and would pay two steps per token: after a run of
                // misses the pipeline turns off for this engine (the logits path is exact without it)
                pipe_undo();
                if (++pipe_miss >= 8) {
                    pipe_on = false;
                    LLAMA_LOG_INFO("%s: IKF_PIPE off: %d consecutive lookahead misses (sampled output)\n", __func__, pipe_miss);
                }
            }
        }
        cur_seq   = 0;
        cur_multi = false;
        cur_segall = false;
        cur_segnt = 1;
        cur_segfit = false;
        rec_steps = false;
        if (!fed && !t1_launch(pos, x, false)) { IKF_FALSE_AT(); return false; }
        // commit the step at pos (its input is x)
        Seq & q = sq[0];
        q.step_start = q.n_past;
        q.step_len   = 0;
        q.n_past    += 1;
        q.hist.push_back(x);
        if (q.ends.empty() || q.ends.back() != q.n_past) q.ends.push_back(q.n_past);
        save_snap(0, false);
        pipe_pend = false;
        // outputs of the committed step: its id (argmax_row) and its logits (lazy, from its parity's LOG row)
        const int par = pos & 1;
        ids_half = par;
        ids_row0 = out_row;
        ids_n    = 1;
        lazy_src = par ? LOG1 : LOG0;
        lazy_dst = logits + out_row * n_vocab_;
        lazy_n   = 1;
        lazy_row0 = out_row;
        lazy_on  = true;
        dev_rows_valid = true;
        // lookahead: the conv state before it is the state now (after pos); its input is the device argmax of pos
        if (pipe_on && pos + 1 < n_ctx) {
            if (api.memcpy(conv_pre, conv_seq_ptr(0, 0), arenas[0].conv_seq * sizeof(float), 2, st) != 0) { IKF_FALSE_AT(); return false; }
            if (!t1_launch(pos + 1, 0, true)) { IKF_FALSE_AT(); return false; }
            pipe_pend = true;
        }
        return true;
    }

    // Conv history snapshot of sequence s at its current length. Decode-step ends go to the SN_DEC ring, prefill-chunk
    // ends to the SN_CHK ring (a 512-token chunk end is otherwise evicted by the next 16 decode steps).
    void save_snap(int s, bool is_chunk) {
        DevScope dscope{ this };
        Seq & q = sq[s];
        int idx;
        if (is_chunk) {
            idx = sn_dec + q.chk_next;
            q.chk_next = (q.chk_next + 1) % SN_CHK;
        } else {
            idx = q.dec_next;
            q.dec_next = (q.dec_next + 1) % sn_dec;
        }
        q.snap_pos[idx] = q.n_past;
        for (int dv = 0; dv < (int) arenas.size(); ++dv) {
            dev_enter(dv);
            api.memcpy(snap_seq_ptr(dv, s, idx), conv_seq_ptr(dv, s), arenas[dv].conv_seq * sizeof(float), 2, arenas[dv].st);
        }
    }

    void reset_seq(int s) {
        diag_op("reset_seq", s, 0);
        DevScope dscope{ this };
        Seq & q = sq[s];
        q.n_past = 0;
        q.hist.clear();
        q.ends.clear();
        for (int i = 0; i < sn_tot(); ++i) q.snap_pos[i] = -1;
        q.step_len = 0;
        for (int dv = 0; dv < (int) arenas.size(); ++dv) {
            dev_enter(dv);
            if (arenas[dv].conv) api.memset(conv_seq_ptr(dv, s), 0, arenas[dv].conv_seq * sizeof(float), arenas[dv].st);
        }
    }

    void reset_state() {
        diag_op("reset_state", 0, 0);
        pipe_pend = false;   // the reset below rewrites the conv state; the lookahead is dropped with it
        lazy_on   = false;
        ids_n     = 0;
        for (int s = 0; s < n_seq; ++s) reset_seq(s);
        for (int dv = 0; dv < (int) arenas.size(); ++dv) {
            dev_enter(dv);
            api.stream_sync(arenas[dv].st);
        }
        dev_enter(view);
    }

    // Records the conv history after each token of the batch for one conv site of visit slot (T <= n_tok, ms table).
    // Called before the op that updates that site's history; x is the site's input [T][ld].
    // K and V sites of one visit (same C, slot) in one launch (IKF_CONV_STEPS1=1).
    bool rec_conv2(int slot, const float * x0, const float * x1, int C, const float * lconv, int T) {
        const size_t cs = cseq_of(slot);
        return api.conv_steps2(x0, x1, C, C, nconv, lconv, cs, steps_at(slot), (size_t) n_tok * cs, cs, MS, T, st);
    }

    bool rec_conv(int slot, const float * x, int ld, int C, int ch_off, const float * lconv, int T) {
        const size_t cs = cseq_of(slot);
        return api.conv_steps(x, ld, C, ch_off, nconv, lconv, cs, steps_at(slot), (size_t) n_tok * cs, cs, MS, T, st);
    }

    // Fast path: p inside the last recorded batch of s, and the SWA rings still hold [p - n_swa + 1, p) (the same
    // check as rewind_replay: n_past - p <= swa_slack). KV rows >= p are overwritten by later tokens, as on replay.
    bool fast_ok(int s, int32_t p) const {
        const Seq & q = sq[s];
        return fast_rw && q.step_len >= 2 && p > q.step_start && p <= q.step_start + q.step_len &&
               (int64_t) q.n_past - p <= swa_slack;
    }

    // Conv state after p tokens of the last batch of s: one copy of the recorded step. No replay, no KV work.
    bool rewind_fast(int s, int32_t p) {
        diag_digest(s, "before-rewind_fast");
        diag_op("rewind_fast", s, p);
        DevScope dscope{ this };
        Seq & q = sq[s];
        static const bool step_timing = [] { const char * e = std::getenv("DSPARK_STEP_TIMING"); return e && std::atoi(e) != 0; }();
        const auto t0 = std::chrono::steady_clock::now();
        const int32_t N = q.n_past;
        for (int dv = 0; dv < (int) arenas.size(); ++dv) {
            dev_enter(dv);
            if (api.memcpy(conv_seq_ptr(dv, s), step_seq_ptr(dv, s, p - q.step_start), arenas[dv].conv_seq * sizeof(float), 2,
                           arenas[dv].st) != 0) {
                { IKF_FALSE_AT(); return false; }
            }
        }
        q.n_past = p;
        q.hist.resize(p);
        while (!q.ends.empty() && q.ends.back() > p) q.ends.pop_back();
        if (q.ends.empty() || q.ends.back() != p) q.ends.push_back(p);
        for (int i = 0; i < sn_tot(); ++i) {
            if (q.snap_pos[i] > p) q.snap_pos[i] = -1;
        }
        save_snap(s, false);
        if (step_timing) {
            if (api.stream_sync(st) != 0) { IKF_FALSE_AT(); return false; }
            const double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            fprintf(stderr, "DSPARK_STEP_TIMING engine rewind_fast seq=%d %d->%d dt=%.3f\n", s, (int) N, (int) p, dt);
        }
        return true;
    }

    // IKF_REWIND_CHECK: runs the fast path and the replay from the same state, prints how far their conv states differ,
    // and keeps the replay result (the reference behaviour).
    bool rewind_checked(int s, int32_t p) {
        const size_t cb = arenas[0].conv_seq * sizeof(float);
        const Seq saved = sq[s];
        if (api.memcpy(chk_conv, conv_seq_ptr(0, s), cb, 2, st) != 0 ||
            api.memcpy(chk_snap, snap_seq_ptr(0, s, 0), sn_tot() * cb, 2, st) != 0) {
            { IKF_FALSE_AT(); return false; }
        }
        if (!rewind_fast(s, p)) { IKF_FALSE_AT(); return false; }
        if (api.memcpy(chk_fast, conv_seq_ptr(0, s), cb, 2, st) != 0) { IKF_FALSE_AT(); return false; }
        sq[s] = saved;
        if (api.memcpy(conv_seq_ptr(0, s), chk_conv, cb, 2, st) != 0 ||
            api.memcpy(snap_seq_ptr(0, s, 0), chk_snap, sn_tot() * cb, 2, st) != 0) {
            { IKF_FALSE_AT(); return false; }
        }
        const bool ok = rewind_replay(s, p);
        std::vector<float> hf(arenas[0].conv_seq), hr(arenas[0].conv_seq);
        if (api.stream_sync(st) != 0 || api.memcpy(hf.data(), chk_fast, cb, 1, st) != 0 ||
            api.memcpy(hr.data(), conv_seq_ptr(0, s), cb, 1, st) != 0 || api.stream_sync(st) != 0) {
            { IKF_FALSE_AT(); return false; }
        }
        double max_abs = 0.0;
        size_t n_bit = 0;
        for (size_t i = 0; i < arenas[0].conv_seq; ++i) {
            if (std::memcmp(&hf[i], &hr[i], sizeof(float)) != 0) n_bit++;
            max_abs = std::max(max_abs, (double) std::fabs(hf[i] - hr[i]));
        }
        fprintf(stderr, "IKF_REWIND_CHECK seq=%d %d->%d step=%d max_abs_diff=%.9g bit_diff=%zu of %zu\n", s, (int) saved.n_past,
                (int) p, (int) (p - saved.step_start), max_abs, n_bit, arenas[0].conv_seq);
        return ok;
    }

    bool rewind(int s, int32_t p) {
        diag_digest(s, "before-rewind");
        diag_op("rewind", s, p);
        pipe_undo();   // IKF_PIPE: a pending lookahead step is not part of the committed state
        if (p >= 0 && p < sq[s].n_past && fast_ok(s, p)) {
            return fast_chk ? rewind_checked(s, p) : rewind_fast(s, p);
        }
        return rewind_replay(s, p);
    }

    // Exact rewind of sequence s to p (0 <= p < n_past). Picks the largest snapshot at q <= p that the SWA rings still
    // cover (n_past - q <= swa_slack; q = 0 is the zero state and always valid), restores its conv history, and replays
    // the recorded batch boundaries in (q, p] with the same kernel path and T as the original run.
    bool rewind_replay(int s, int32_t p) {
        DevScope dscope{ this };
        Seq & sqs = sq[s];
        const int32_t N = sqs.n_past;
        if (p < 0 || p > N) { IKF_FALSE_AT(); return false; }
        if (p == N) return true;

        int32_t q = 0;
        int qi = -1;
        for (int i = 0; i < sn_tot(); ++i) {
            const int32_t c = sqs.snap_pos[i];
            if (c > 0 && c <= p && c > q && (int64_t) N - c <= swa_slack) {
                q = c;
                qi = i;
            }
        }
        if (qi >= 0) {
            for (int dv = 0; dv < (int) arenas.size(); ++dv) {
                dev_enter(dv);
                api.memcpy(conv_seq_ptr(dv, s), snap_seq_ptr(dv, s, qi), arenas[dv].conv_seq * sizeof(float), 2, arenas[dv].st);
            }
        } else {
            for (int dv = 0; dv < (int) arenas.size(); ++dv) {
                dev_enter(dv);
                api.memset(conv_seq_ptr(dv, s), 0, arenas[dv].conv_seq * sizeof(float), arenas[dv].st);
            }
        }
        if (p > 0 && qi >= 0) {
            LLAMA_LOG_DEBUG("%s: inkling fast rewind seq %d %d -> %d: conv snapshot at %d, replaying %d tokens\n", __func__, s, N, p, q, p - q);
        } else if (p > 0) {
            LLAMA_LOG_INFO("%s: inkling fast rewind seq %d %d -> %d: no usable snapshot, full re-prefill of %d tokens\n", __func__, s, N, p, p);
        }

        // the replay tokens and the recorded boundaries in (q, p]; everything after q is discarded
        std::vector<int32_t> tail(sqs.hist.begin() + q, sqs.hist.begin() + p);
        std::vector<int32_t> bnd;
        for (int32_t e : sqs.ends) {
            if (e > q && e < p) bnd.push_back(e);
        }
        bnd.push_back(p);
        for (int i = 0; i < sn_tot(); ++i) {
            if (sqs.snap_pos[i] > q) sqs.snap_pos[i] = -1;
        }
        sqs.hist.resize(q);
        while (!sqs.ends.empty() && sqs.ends.back() > q) sqs.ends.pop_back();
        sqs.n_past = q;

        std::vector<int32_t> tseq((size_t) IKF_MAX_CHUNK, s);
        int32_t start = q;
        for (int32_t e : bnd) {
            while (start < e) {
                const int Tc = std::min<int>(chunk, e - start);
                if (!run_chunk(tail.data() + (start - q), tseq.data(), Tc, {}, nullptr, 0, 0)) { IKF_FALSE_AT(); return false; }
                start += Tc;
            }
        }
        return sq[s].n_past == p;
    }

    // ---- IKF_CHAIN_BENCH=N (M1 harness of the device-chained speculative round; default off) ----
    // Once per process, after the first verify batch that ran graphed on two cards (IKF_TP=2, IKF_GPU_ARGMAX, IKF_REWIND_FAST)
    // with every segment W >= 2 rows and every row an output, the engine runs N rounds of S slots x W rows three ways from the
    // state S0 the batch left (conv / snapshots / steps of the batch's sequences on both cards, the host sequence state):
    //   A (truth)     host-driven rounds whose drafts are arbitrary, collecting each slot's greedy continuation (N*W tokens);
    //   B (reference) host-driven rounds through run_chunk / argmax ids / host accept / rewind (the current path), with the
    //                 oracle drafts below, synced every round;
    //   C (chained)   the same N rounds enqueued back to back: ikf_chain_accept / _rewind / _oracle / _build and the
    //                 cross-card events, no host sync until the end (the ids, n_acc and positions come back in one ring).
    // B and C must agree bit for bit (ids rows, n_acc and positions per round and slot, final conv digests per card). S0 is
    // restored after each pass and before the call returns, with the batch's logit rows and ids, so the caller (server)
    // continues as if the bench had not run.
    // IKF_CHAIN_BENCH_DFT=1 (with the above): pass C drafts with the real drafter (llama_dspark_chain_*, attached by the server)
    // instead of the oracle. Its committed tokens are checked against the truth stream (ids[i] == truth[P - P0 + 1 + i] for
    // i <= n_acc); B and C accept differently, so the B-vs-C comparison is skipped. Off (default): unchanged.
    // Oracle drafts of round r, slot s: draft i = truth[P - P0 + 1 + i] (truth[0] is the anchor at the base position P0);
    // draft k = hash(r, s) % W is replaced by (truth + 1) % V, and k == W - 1 (no such draft) leaves the round uncorrupted,
    // so roughly one round in W accepts every draft. Passes B and C use the same rule (chain_corrupt_k == ikf_chain_hash).
    // Limits (N is clamped, with a log line): N <= 63, so pass C stays inside one 64-step IKF_TP_PK window (host-driven
    // padding batches, S0 restored after each, move the step counter past the next buffer clear first when needed: pass C
    // never runs the per-step drain or the clear); N*W + 2W <= swa_slack, so the SWA ring rows any rewind of S0 needs are
    // never overwritten (the passes write positions >= the S0 length only); positions stay below n_ctx and IKF_KV_SPILL_C1.
    // Embedding rows: pass C gathers them on device from the host token table mapped zero-copy (hipHostRegister in place,
    // falling back to a pinned mapped copy); no per-round host gather.
    static constexpr int CH_CTL = 32, CH_SEQ = 0, CH_P = 1, CH_NACC = 2, CH_BONUS = 3, CH_ANCH = 4, CH_SNAP = 5, CH_SNAPN = 6,
                         CH_BASE = 7, CH_DRAFT = 8, CH_LKA = 17, CH_LKT = 18;   // CTL row layout (ik-chain.cu IKF_CH_*: keep in sync)
    bool chain_bench_logged = false;
    static int chain_bench_rounds() {
        static const int n = [] { const char * e = std::getenv("IKF_CHAIN_BENCH"); return e ? std::max(0, std::atoi(e)) : 0; }();
        return n;
    }
    // ik-chain.cu ikf_chain_hash (keep in sync): corrupted draft index of (round r, slot s)
    static int chain_corrupt_k(int r, int s, int W) {
        uint32_t x = (uint32_t) r * 0x9E3779B1u ^ ((uint32_t) s + 1u) * 0x85EBCA77u;
        x ^= x >> 15;
        x *= 0x2C1B3C6Du;
        x ^= x >> 12;
        x *= 0x297A2D39u;
        x ^= x >> 15;
        return (int) (x % (uint32_t) W);
    }
    // the drafts of a slot whose next anchor is at P (base P0, truth stream tr), round r, slot s (W - 1 ids)
    void chain_oracle_host(const std::vector<int32_t> & tr, int32_t P, int32_t P0, int r, int s, int W, int32_t * d) const {
        const int off = P - P0;
        const int k = chain_corrupt_k(r, s, W);
        for (int i = 0; i < W - 1; ++i) {
            const int q = off + 1 + i;
            int32_t v = q >= 0 && q < (int) tr.size() ? tr[(size_t) q] : 0;
            if (i == k) v = (int32_t) (((uint32_t) v + 1u) % (uint32_t) V);
            d[i] = v;
        }
    }
    // greedy accept of one slot (common_sampler_sample_and_accept_n): drafts tok[1..W), ids[0..W)
    int chain_accept_host(const int32_t * tok, const int32_t * ids, int W) const {
        for (int i = 0; i < W - 1; ++i) {
            if (tok[1 + i] != ids[i] || (model->vocab.is_eog(ids[i]) && i + 1 < W - 1)) return i;
        }
        return W - 1;
    }

    // Host Seq state after N device-chained rounds (pass C). Per slot and round, with p0 = rec P, n = rec n_acc, p1 = p0 + 1 + n:
    //  - run_chunk (7548-7553) + rewind_fast (7750-7759) give: step_start = p0, step_len = W (rec_steps), n_past = p1,
    //    hist = old hist[0..p0) + batch tokens tok[0..n] (n + 1 tokens: anchor, accepted drafts). Same as the host result.
    //  - ends: drop entries > p0, add p1 (run_chunk pushes p0 + W, rewind_fast cuts it back to p1).
    //  - snapshot: the chain writes one snapshot per round, at ring index dec_next (ik-chain.cu A1: SNAP = SNAPN, SNAPN + 1),
    //    holding the state at p1 (A3 rewind). Set snap_pos[idx] = p1, cut snap_pos > p1 (rewind_fast 7756-7757).
    //  - host path NOT mirrored: run_chunk's verify save (save_snap(s, n > 1), 7553) writes an SN_CHK entry at p0 + W every
    //    round and advances chk_next; the device writes no SN_CHK entry. Rewind-only host decode saves (save_snap(s, false) in
    //    rewind_fast) advance dec_next only when n < W - 1; the device advances it every round. So the ring indices differ and
    //    chk_next is left unchanged. The valid positions match when the ring does not wrap over a valid entry.
    // No device copy: conv and the snapshot are already on the device. Pass C never touched sq, so sq is the S0 state on entry.
    // Returns false (partial update) when a record does not continue the host state (positions or hist length).
    bool chain_commit_host(const std::vector<int> & seqs, const int32_t * rec, const int32_t * btok_rec, int N, int S, int W) {
        const int RW = W + 2;   // record per (round, slot): n_acc, P, ids[W]
        for (int s = 0; s < S; ++s) {
            Seq & x = sq[(size_t) seqs[(size_t) s]];
            for (int r = 0; r < N; ++r) {
                const int32_t * rc = rec + ((size_t) r * S + s) * RW;
                const int n = rc[0];
                const int32_t p0 = rc[1];
                if (n < 0 || n > W - 1 || p0 != x.n_past || (int32_t) x.hist.size() != p0) {
                    LLAMA_LOG_WARN("IKF_CHAIN_BENCH chain_commit_host: round %d slot %d: record n_acc %d P %d does not continue host "
                                   "state n_past %d hist %zu\n", r, s, n, (int) p0, x.n_past, x.hist.size());
                    return false;
                }
                const int32_t p1 = p0 + 1 + n;
                const int32_t * bt = btok_rec + (size_t) r * S * W + (size_t) s * W;   // batch tokens of round r, slot s
                x.step_start = p0;
                x.step_len = rec_steps ? W : 0;   // run_chunk 7549: n = W rows of the verify batch
                x.hist.resize(p0);
                x.hist.insert(x.hist.end(), bt, bt + n + 1);
                x.n_past = p1;
                while (!x.ends.empty() && x.ends.back() > p0) x.ends.pop_back();
                if (x.ends.empty() || x.ends.back() != p1) x.ends.push_back(p1);
                const int idx = x.dec_next;   // device SNAPN (ik-chain.cu A1); advances once per round
                x.dec_next = (idx + 1) % sn_dec;
                x.snap_pos[idx] = p1;
                for (int i = 0; i < sn_tot(); ++i) {
                    if (i != idx && x.snap_pos[i] > p1) x.snap_pos[i] = -1;
                }
            }
        }
        return true;
    }

    // Why the batch cannot start the bench (nullptr: eligible). fatal: it never can in this engine.
    // Engine-wide reasons the chain cannot run (permanent for this engine; nullptr: ok). Shared by the bench and the session.
    const char * chain_engine_block() const {
        if (!tp2 || arenas.size() != 2) return "needs IKF_TP=2 (two cards)";
        if (!tp2_graph) return "needs IKF_TP2_GRAPH on";
        if (!gpu_argmax || !IDS || !ids_ring) return "needs IKF_GPU_ARGMAX=1";
        if (!fast_rw) return "needs IKF_REWIND_FAST=1";
        if (scr_on) return "IKF_HEAD_SCREEN is on (no LOG rows)";
        if (pipe_on) return "IKF_PIPE is on";
        if (!api.chain_accept || !api.chain_build || !api.chain_rewind || !api.chain_oracle || !api.chain_tev_new ||
            !api.chain_tev_ms || !api.chain_host_map || !api.chain_host_devptr || !api.chain_host_unmap) {
            return "ik-chain.cu entry points missing from the proc table";
        }
        if (!api.ev_new || !api.ev_free || !api.ev_record || !api.ev_wait || !api.ev_sync) return "event entry points missing";
        if (!model->tok_embd || ggml_row_size(model->tok_embd->type, D) != (size_t) D * sizeof(uint16_t) ||
            model->tok_embd->ne[0] != D) {
            return "token table is not 16-bit rows";
        }
        {
            const char * e = std::getenv("IKF_RUNNER");
            if (e && std::atoi(e) != 0) return "IKF_RUNNER is set";
        }
        {
            std::lock_guard<std::mutex> lock(g_segtok.mu);
            if (g_segtok.engines >= 2) return "more than one engine";
        }
        return nullptr;
    }
    // run_chunk's graphed predicate for a TP2 verify batch of Tc rows (transient: the next batch may pass)
    const char * chain_graph_block(int Tc) const {
        static const bool multi_on = [] { const char * e = std::getenv("IKF_GRAPH_MULTI"); return !e || std::strcmp(e, "0") != 0; }();
        static const bool dbg_on = std::getenv("IKF_DUMP") != nullptr || std::getenv("IKF_KV_DUMP_DIR") != nullptr;
        if (xs_on || tp_on || (tp_side & 0x1) || mb_sub || diff_on || lk.on || rd_on || ikf_wire_eager() || !multi_on || dbg_on ||
            Tc < 2 || Tc > std::min(ikf_graph_t_max(), ikf_t_fast())) {
            return "batch not graphed";
        }
        return nullptr;
    }
    // the batch's shape and the held state of the last decode (transient). W: verify rows per segment.
    const char * chain_state_block(int Tc, int W) const {
        if (W < 2 || W > n_tok || W - 1 > CH_CTL - CH_DRAFT || Tc % W != 0) return "segment length out of range";
        if (!rec_steps || cur_spill || cur_stage) return "batch recorded no steps or ran the spill / staging split";
        if (LOG != LOG0 || !ids_ok || ids_n != Tc || ids_half != 0 || ids_row0 != dec_row0) return "ids of the batch not held";
        return nullptr;
    }

    const char * chain_bench_block(const int32_t * tseq, int Tc, const std::vector<uint32_t> & out, int & W, bool & fatal) const {
        fatal = true;
        if (const char * why = chain_engine_block()) return why;
        // transient: this batch's shape (the next one may do)
        fatal = false;
        if (const char * why = chain_graph_block(Tc)) return why;
        if ((int) out.size() != Tc) return "not every row is an output";
        for (int k = 0; k < Tc; ++k) {
            if ((int) out[(size_t) k] != k) return "output rows are not 0..T-1";
        }
        W = 0;
        for (int t = 0, g0 = 0; t <= Tc; ++t) {
            if (t == Tc || (t > 0 && tseq[t] != tseq[t - 1])) {
                if (W == 0) W = t - g0;
                if (t - g0 != W) return "segments of different lengths";
                g0 = t;
            }
        }
        return chain_state_block(Tc, W);
    }

    // ---- chain session: the engine side of the device-chained speculative round, driven round by round (llama_inkling_fast's
    // chain_begin / chain_step / chain_read / chain_end). The split of pass C's loop: chain_begin enqueues the drafts of round 0
    // (chain_prep(0)) and the device-1 build; chain_step(r) enqueues verify r, accept r (record entry r % CH_RING: device REC,
    // then a D2H copy to the pinned ring, then the event), rewind on device 0, and then the drafts of round r + 1 and the
    // device-1 rewind / build. That is pass C's order exactly (prep0(r+1) follows the rewind, side1 follows prep0).
    // Drafter rounds: session round r is drafter chain round r + off. A chain round k injects the verify window of round k - 1
    // and drafts round k. Session round 0 has no window to inject (the host path injected the batch's window), so with
    // off = 0 its chain round 0 is draft only (llama_dspark_chain_round: r == 0 skips the inject). Pass C's S0 window is not
    // injected by the host path, so the bench (inject_first) runs chain round 1 first, with NACC = W - 1 and Pd = n_past - W,
    // which is pass C's convention. Without inject_first, Pd = n_past and NACC is left 0.
    // The host never waits inside chain_step. The records of round r are copied out by chain_read (in order); chain_step
    // refuses to run ahead of the reads (round r + 1 - CH_RING must be read before the enqueue that would overwrite it).
    static constexpr int CH_RING = 8;
    // sampler of one slot (chain_set_sampling); the device rows use the ikf_samp_params layout (ik-chain.cu)
    struct ChainSampSlot {
        bool set = false;
        float temp = 0.0f, top_p = 1.0f, min_p = 0.0f;
        int32_t top_k = 1;
        uint64_t seed = 0;
    };
    struct ChainSampDev {
        float temp, top_p, min_p;
        int32_t top_k;
    };
    static constexpr int CH_SAMP_ROWS = 32;   // ikf_chain_sample: rows per call (IKF_SAMP_MAX_ROWS)
    static constexpr int CH_SAMP_V    = 32 * 8192;   // ikf_chain_sample: V <= IKF_SAMP_NB * IKF_SAMP_SLICE
    static constexpr int CH_LK_CAP    = 64;          // ikf_chain_lookup: IKF_CH_LK_CAP (longest backward match, min_match bound)
    std::vector<ChainSampSlot> chs_samp;   // chain_set_sampling: slots of the next session (cleared at chain_close)

    struct ChainSess {
        bool open = false;
        bool sampled = false;  // a slot has temp > 0: the rounds draw with ikf_chain_sample (chain_draw)
        bool inject_first = false;
        int S = 0, W = 0, Tc = 0, R = 0, off = 0;
        int next = 0;          // rounds enqueued (verify batches run)
        int read = 0;          // rounds read by chain_read (their host copies are in hrec / hdrf)
        bool failed = false;   // an enqueue failed: the session can only be ended
        std::vector<int> seqs;
        std::vector<int32_t> Pb;              // n_past of each slot at begin (the anchor positions)
        std::vector<int32_t> Pd;              // drafter boundary of each slot (llama_dspark_chain_commit base)
        std::vector<int32_t> anch0;           // anchors at begin (the next token when no round ran)
        std::vector<int32_t> hrec, hdrf;      // host copies of every read round: records (S x (W+2)), batch tokens (S x W)
        int n_eog = 0;
        size_t emb_stride = 0;                // token table row stride (bytes)
        const void * emb_d[2] = {};           // token table, mapped for each card
        void * emb_map = nullptr;
        int emb_mode = 0;
        llama_dspark_chain * dchain = nullptr;
        bool dfl = false;                     // the drafter is DFlash2 (llama_dflash2_chain_round; no drafter commit)
        ggml_tensor * tap = nullptr;          // target layer-input tap buffer (device 0)
        size_t tap_row = 0;
        // device and pinned buffers: allocated once, reused by every session (owned by allocs; events by evs)
        int32_t * CTL0 = nullptr, * DFT0 = nullptr, * EOG0 = nullptr, * RECD = nullptr;   // device 0
        int32_t * RECH = nullptr, * DRFH = nullptr;                                       // pinned host rings
        ChainSampDev * SPRM = nullptr;                                                    // device 0, sampled sessions only
        uint64_t * SEED = nullptr, * KEYS = nullptr;
        // IKF_CHAIN_LOOKUP (DFlash2 sessions only): prompt-lookup drafts from the committed history of the ring sequences
        bool lk = false;                                      // this session looks up its drafts (chain_begin)
        bool lk_priced = false;                               // IKF_CHAIN_LOOKUP_PRICED: lookup drafts compete with the drafter's probabilities
        int lk_n = 0, lk_min = 0;                             // key length (tokens before the anchor), least backward match
        int32_t * LTH = nullptr, * LLEN = nullptr, * LKC = nullptr;   // device 0: history [4][n_ctx], lengths [4], counters [2]
        void * evA = nullptr, * evD = nullptr, * evB0 = nullptr, * evC1 = nullptr;
        void * evR[CH_RING] = {};
        std::vector<void *> evs;
        // engine state the session sets (restored by chain_release)
        bool lazy_on = false, cur_stage = false;
    };
    ChainSess chs;
    int chs_last_err = 0;   // class of the last chain_end: 0 ok, 1 target/device failed, 2 only the drafter commit failed

    // one-time device and pinned allocations of the session (sizes: S x (W+2) <= 2 IKF_MAX_CHUNK, S x W <= IKF_MAX_CHUNK,
    // S <= IKF_MAX_CHUNK / 2). Events are created on the device that waits on them.
    bool chain_alloc() {
        if (!api.rt_host_malloc || !api.xdev_alloc_slot) return false;
        const size_t ctl_b = (size_t) (IKF_MAX_CHUNK / 2) * CH_CTL * sizeof(int32_t);
        const size_t rec_b = (size_t) CH_RING * 2 * IKF_MAX_CHUNK * sizeof(int32_t);
        const size_t drf_b = (size_t) CH_RING * IKF_MAX_CHUNK * sizeof(int32_t);
        if (!chs.CTL0) chs.CTL0 = (int32_t *) api.xdev_alloc_slot(ctl_b);   // fine-grained device 0: device 1 reads it in place
        if (!chs.DFT0 && dev_enter(0)) chs.DFT0 = (int32_t *) dalloc_on(0, IKF_MAX_CHUNK * sizeof(int32_t));
        if (!chs.EOG0 && dev_enter(0)) chs.EOG0 = (int32_t *) dalloc_on(0, 256 * sizeof(int32_t));
        if (!chs.RECD && dev_enter(0)) chs.RECD = (int32_t *) dalloc_on(0, rec_b);
        if (!chs.RECH) {
            chs.RECH = (int32_t *) api.rt_host_malloc(rec_b);
            if (chs.RECH) allocs.push_back({ (void *) chs.RECH, true });
        }
        if (!chs.DRFH) {
            chs.DRFH = (int32_t *) api.rt_host_malloc(drf_b);
            if (chs.DRFH) allocs.push_back({ (void *) chs.DRFH, true });
        }
        auto ev = [&](int dv) -> void * {
            if (!dev_enter(dv)) return nullptr;
            void * e = api.ev_new();
            if (e) chs.evs.push_back(e);
            return e;
        };
        if (!chs.evA) chs.evA = ev(0);
        if (!chs.evD) chs.evD = ev(0);
        if (!chs.evB0) chs.evB0 = ev(0);
        if (!chs.evC1) chs.evC1 = ev(1);
        for (int k = 0; k < CH_RING; ++k) if (!chs.evR[k]) chs.evR[k] = ev(0);
        dev_enter(view);
        bool all = chs.CTL0 && chs.DFT0 && chs.EOG0 && chs.RECD && chs.RECH && chs.DRFH && chs.evA && chs.evD && chs.evB0 && chs.evC1;
        for (int k = 0; k < CH_RING; ++k) all = all && chs.evR[k];
        return all;
    }

    // frees the drafter chain and the token table mapping (chain_finish on the server path, the release of a bench session)
    void chain_free_drafter() {
        if (chs.dchain) {
            dev_enter(0);
            llama_dspark_chain_free(chs.dchain);
            chs.dchain = nullptr;
        }
        if (chs.emb_map) {
            api.chain_host_unmap(chs.emb_map, chs.emb_mode);
            chs.emb_map = nullptr;
        }
    }

    // restores the engine flags the session set and closes it (device view back)
    void chain_close() {
        lazy_on = chs.lazy_on;
        cur_stage = chs.cur_stage;
        chs.open = false;
        chs.sampled = false;
        chs.dfl = false;
        chs.lk = false;
        chs.lk_priced = false;
        chs_samp.clear();
        dev_enter(view);
    }

    // sampled rounds: stream keys of the batch rows (before the accept moves P), then the device draw of the rows into IDS
    bool chain_draw(void * st0) {
        return api.chain_keys(chs.CTL0, chs.SEED, chs.S, chs.W, chs.KEYS, st0) &&
               api.chain_sample(LOG, V, chs.Tc, V, chs.SPRM, chs.KEYS, IDS, st0);
    }

    // sampled session: per row the params of its slot (greedy slots: top-1), per slot the seed. Device buffers are allocated on
    // first use (greedy sessions never allocate them). Uploads complete before return.
    bool chain_samp_upload(int S, int W) {
        if (!chs.SPRM) chs.SPRM = (ChainSampDev *) dalloc_on(0, CH_SAMP_ROWS * sizeof(ChainSampDev));
        if (!chs.SEED) chs.SEED = (uint64_t *) dalloc_on(0, (size_t) (IKF_MAX_CHUNK / 2) * sizeof(uint64_t));
        if (!chs.KEYS) chs.KEYS = (uint64_t *) dalloc_on(0, (size_t) IKF_MAX_CHUNK * sizeof(uint64_t));
        if (!chs.SPRM || !chs.SEED || !chs.KEYS) return false;
        std::vector<ChainSampDev> prm((size_t) S * W);
        std::vector<uint64_t> seed((size_t) S);
        for (int s = 0; s < S; ++s) {
            const ChainSampSlot g = (size_t) s < chs_samp.size() ? chs_samp[(size_t) s] : ChainSampSlot{};
            seed[(size_t) s] = g.seed;
            for (int i = 0; i < W; ++i) {
                prm[(size_t) s * W + i] = g.set && g.temp > 0.0f ? ChainSampDev{ g.temp, g.top_p, g.min_p, g.top_k }
                                                                  : ChainSampDev{ 0.0f, 1.0f, 0.0f, 1 };
            }
        }
        void * st0 = arenas[0].st;
        return dev_enter(0) && api.memcpy(chs.SPRM, prm.data(), prm.size() * sizeof(ChainSampDev), 0, st0) == 0 &&
               api.memcpy(chs.SEED, seed.data(), seed.size() * sizeof(uint64_t), 0, st0) == 0 && api.stream_sync(st0) == 0;
    }

    // IKF_CHAIN_LOOKUP: device history of the ring sequences [4][n_ctx], their lengths and the counters; allocated once (false
    // when the allocation or the lookup kernels are missing)
    bool chain_lookup_alloc() {
        if (!api.chain_hist || !api.chain_lookup || n_ctx <= 0) return false;
        if (!chs.LTH && dev_enter(0)) chs.LTH = (int32_t *) dalloc_on(0, (size_t) 4 * n_ctx * sizeof(int32_t));
        if (!chs.LLEN && dev_enter(0)) chs.LLEN = (int32_t *) dalloc_on(0, 4 * sizeof(int32_t));
        if (!chs.LKC && dev_enter(0)) chs.LKC = (int32_t *) dalloc_on(0, 2 * sizeof(int32_t));
        dev_enter(view);
        return chs.LTH && chs.LLEN && chs.LKC;
    }

    // IKF_CHAIN_LOOKUP: at session begin, the committed history [0, n_past) of each slot's sequence (host hist, one H2D copy per
    // slot), the lengths (= n_past) and the counters (zeroed). Sequences are ring sequences 0..3 (DFlash2 check in chain_begin).
    bool chain_lookup_seed() {
        void * st0 = arenas[0].st;
        int32_t len_h[4] = { 0, 0, 0, 0 };
        if (!dev_enter(0)) return false;
        for (int s = 0; s < chs.S; ++s) {
            const Seq & x = sq[(size_t) chs.seqs[(size_t) s]];
            if (x.n_past < 0 || (int32_t) x.hist.size() != x.n_past || x.n_past > n_ctx) return false;
            len_h[chs.seqs[(size_t) s]] = x.n_past;
            if (x.n_past > 0 && api.memcpy(chs.LTH + (size_t) chs.seqs[(size_t) s] * n_ctx, x.hist.data(),
                                           (size_t) x.n_past * sizeof(int32_t), 0, st0) != 0) {
                return false;
            }
        }
        const int32_t zero[2] = { 0, 0 };
        return api.memcpy(chs.LLEN, len_h, sizeof(len_h), 0, st0) == 0 &&
               api.memcpy(chs.LKC, zero, sizeof(zero), 0, st0) == 0 && api.stream_sync(st0) == 0;
    }

    // ends the session's resources and restores the engine flags it set (also the begin failure path)
    void chain_release() {
        chain_free_drafter();
        chain_close();
    }

    // destructor: an open session is released, every session event is freed
    void chain_teardown() {
        if (chs.open) chain_release();
        else chain_free_drafter();
        if (api.ev_free) {
            for (void * e : chs.evs) api.ev_free(e);
        }
        chs.evs.clear();
        chs.evA = chs.evD = chs.evB0 = chs.evC1 = nullptr;
        for (void *& e : chs.evR) e = nullptr;
    }

    // drafts of round p (drafter chain round p + off) and the device-0 batch of round p: the tap export (p > 0: the taps of verify
    // p - 1 into the drafter's buffer, as pass C's prep0), the drafter round, the build; the batch tokens go to the pinned ring
    // entry p % CH_RING (D2H, kind 3); evB0 behind them
    bool chain_prep(int p, bool draft = true) {
        void * st0 = arenas[0].st;
        if (!dev_enter(0)) return false;
        const int S = chs.S, W = chs.W, Tc = chs.Tc;
        const size_t rowb = (size_t) D * sizeof(float);
        const int nt = (int) (chs.tap_row / rowb);
        bool tx = nt == n_tap_slots && api.memcpy2d != nullptr;
        for (int j = 0; tx && p > 0 && j < nt; ++j) {
            tx = api.memcpy2d((char *) chs.tap->data + (size_t) j * rowb, chs.tap_row, tap_buf(j), rowb, rowb, (size_t) Tc, st0) == 0;
        }
        if (!tx) {
            LLAMA_LOG_WARN("IKF_CHAIN session: tap export failed (slots %d, engine %d) at round %d\n", nt, n_tap_slots, p);
            return false;
        }
        const size_t k = (size_t) (p % CH_RING);
        if (chs.dfl) {   // DFlash2: context write of the verified batch rows, then (draft) the drafts into the CTL draft words
            llama_dflash2_chain_round_args ra{};
            ra.S = S; ra.W = W;
            ra.ctl = chs.CTL0; ra.ctl_stride = CH_CTL; ra.ctl_seq = CH_SEQ; ra.ctl_p = CH_P; ra.ctl_anch = CH_ANCH;
            ra.ctl_draft = CH_DRAFT;
            ra.taps = (const float *) chs.tap->data; ra.taps_ld = (int32_t) (chs.tap_row / sizeof(float));
            ra.batch_pos = POS;
            ra.emb = (const uint16_t *) chs.emb_d[0]; ra.emb_stride = (int64_t) (chs.emb_stride / sizeof(uint16_t));
            ra.draft = draft;
            ra.ev_wait = chs.evA; ra.ev_done = chs.evD;
            bool okd = api.ev_record(chs.evA, st0) && llama_dflash2_chain_round(ra) && dev_enter(0) && api.ev_wait(chs.evD, st0);
            // IKF_CHAIN_LOOKUP: the n-gram drafts of the slots whose history matches overwrite the drafter's draft words (before the
            // build reads them); the history is current through the accept of the previous round (chain_step)
            if (okd && draft && chs.lk) {
                // IKF_CHAIN_LOOKUP_PRICED: the drafter's row probabilities of this round (device 0, after evD); null = unpriced
                const float * pr = chs.lk_priced ? llama_dflash2_chain_prob(0) : nullptr;
                okd = (!chs.lk_priced || pr) &&
                      api.chain_lookup(chs.CTL0, chs.LTH, chs.LLEN, (size_t) n_ctx, S, W, chs.lk_n, chs.lk_min, chs.LKC, pr,
                                       LLAMA_DFLASH2_CHAIN_PROB_LD, st0);
            }
            if (okd && draft) {
                okd = api.chain_build(chs.CTL0, MS, IDX, chs.emb_d[0], chs.emb_stride, EMB, chs.DFT0, S, W, D, st0) &&
                      api.memcpy(chs.DRFH + k * Tc, chs.DFT0, (size_t) Tc * sizeof(int32_t), 3, st0) == 0;
            }
            return okd && api.ev_record(chs.evB0, st0);
        }
        return api.ev_record(chs.evA, st0) && llama_dspark_chain_round(chs.dchain, p + chs.off, chs.evA, chs.evD) &&
               api.ev_wait(chs.evD, st0) &&
               api.chain_build(chs.CTL0, MS, IDX, chs.emb_d[0], chs.emb_stride, EMB, chs.DFT0, S, W, D, st0) &&
               api.memcpy(chs.DRFH + k * Tc, chs.DFT0, (size_t) Tc * sizeof(int32_t), 3, st0) == 0 &&
               api.ev_record(chs.evB0, st0);
    }

    // device 1 of one round (pass C's side1): after evB0 its rewind (CTL0 as accepted) and its build; evC1 behind them
    bool chain_side1(bool rw, bool build) {
        void * st1 = arenas[1].st;
        bool r1 = dev_enter(1) && api.ev_wait(chs.evB0, st1);
        if (r1 && rw) {
            r1 = api.chain_rewind(arenas[1].conv, arenas[1].steps, arenas[1].snap, chs.CTL0, arenas[1].conv_seq, n_tok, sn_tot(),
                                  chs.W, chs.S, st1);
        }
        if (r1 && build) {
            r1 = api.chain_build(chs.CTL0, scr[1].MS, nullptr, chs.emb_d[1], chs.emb_stride, tp2_emb1, nullptr, chs.S, chs.W, D, st1);
        }
        r1 = r1 && api.ev_record(chs.evC1, st1);
        return dev_enter(0) && r1;
    }

    // Starts a session from the state the last decode left: a graphed two-card verify batch of S x W rows, held ids (the
    // anchors are the batch's last id of each slot, seqs[s] at n_past). max_rounds: rounds wanted (clamped to 63, to the SWA
    // and n_ctx limits, and to the IKF_TP_PK window: no 64-step buffer clear inside the session). inject_first: bench only (see
    // above). false (logged) with the engine restored when a precondition fails.
    // Server path (inject_first false): the anchors are any token (the server's sampled ids). The caller guarantees: the last
    // decode was the S x W verify batch of these seqs in this order, its accept / rewind is applied (n_past = committed
    // length), and the drafter injected that batch and rolled back to n_past. chain_finish must follow the previous session.
    bool chain_begin(const int32_t * seqs_in, const int32_t * anchors, int S, int W, bool inject_first = false, int max_rounds = 62) {
        if (chs.open || chs.dchain) {
            LLAMA_LOG_WARN("IKF_CHAIN session: begin refused: a session is open or its drafter chain is not finished\n");
            return false;
        }
        if (!seqs_in || !anchors || S < 1 || W < 2 || S * W > IKF_MAX_CHUNK) return false;
        if (const char * why = chain_engine_block()) {
            LLAMA_LOG_WARN("IKF_CHAIN session: begin refused: %s\n", why);
            return false;
        }
        const int Tc = S * W;
        if (const char * why = chain_graph_block(Tc)) {
            LLAMA_LOG_WARN("IKF_CHAIN session: begin refused: %s\n", why);
            return false;
        }
        if (const char * why = chain_state_block(Tc, W)) {
            LLAMA_LOG_WARN("IKF_CHAIN session: begin refused: %s\n", why);
            return false;
        }
        // IKF_CHAIN_MIN_CTX=<n> (default 0 = off): single-slot sessions below position n are refused (debug log, every tick).
        // Checked before any allocation or engine change; multi-slot sessions are not gated.
        static const int min_ctx = [] { const char * e = std::getenv("IKF_CHAIN_MIN_CTX"); return e ? std::atoi(e) : 0; }();
        if (S == 1 && min_ctx > 0 && seqs_in[0] >= 0 && seqs_in[0] < (int) sq.size() && sq[(size_t) seqs_in[0]].n_past < min_ctx) {
            LLAMA_LOG_DEBUG("IKF_CHAIN session: begin refused: seq %d position %d below IKF_CHAIN_MIN_CTX %d\n", (int) seqs_in[0],
                            (int) sq[(size_t) seqs_in[0]].n_past, min_ctx);
            return false;
        }
        if (!chain_alloc()) {
            LLAMA_LOG_WARN("IKF_CHAIN session: begin refused: device or pinned allocation failed\n");
            return false;
        }
        if (hs_ready && (!dev_enter(1) || !api.hs_reset(arenas[1].st) || !dev_enter(0) || !api.hs_reset(arenas[0].st))) {
            LLAMA_LOG_WARN("IKF_CHAIN session: begin refused: IKF_HEAD_SPLIT stamp reset failed\n");
            return false;
        }
        if (api.ev_sync(ev_ids[0]) != 0) { IKF_FALSE_AT(); return false; }
        std::vector<int> seqs((size_t) S);
        int32_t pmax = 0;
        for (int s = 0; s < S; ++s) {
            const int q = seqs_in[s];
            if (q < 0 || q >= (int) sq.size() || sq[(size_t) q].n_past < W) {
                LLAMA_LOG_WARN("IKF_CHAIN session: begin refused: slot %d seq %d has no batch\n", s, q);
                return false;
            }
            if (inject_first && anchors[s] != ids_ring[s * W + W - 1]) {
                LLAMA_LOG_WARN("IKF_CHAIN session: begin refused: slot %d anchor %d is not the batch's last id %d\n", s, (int) anchors[s],
                               (int) ids_ring[s * W + W - 1]);
                return false;
            }
            for (int t = 0; t < s; ++t) {
                if (seqs[(size_t) t] == q) {
                    LLAMA_LOG_WARN("IKF_CHAIN session: begin refused: seq %d twice\n", q);
                    return false;
                }
            }
            seqs[(size_t) s] = q;
            pmax = std::max(pmax, sq[(size_t) q].n_past);
        }
        // rounds: the bench's limits (SWA slack, n_ctx, spill) and the IKF_TP_PK window (no buffer clear inside the session)
        int R = std::min(max_rounds, 63);
        // SWA slack: only the bench restores the start state after the session (the rounds' own rewinds stay inside one batch)
        if (inject_first && swa_slack < INT64_MAX) R = (int) std::min<int64_t>(R, (swa_slack - 2 * W) / W);
        R = std::min(R, (n_ctx - pmax - W) / W);
        if (spill_c1 > 0) R = std::min(R, (spill_c1 - pmax - W) / W);
        static const bool pk = [] {   // as run_chunk and the bench (packed wire default on, IKF_TP_PK=0 off, off when streaming)
            const char * a = std::getenv("IKF_TP_PK"), * b = std::getenv("IKF_TP_STREAM");
            return !(a && std::atoi(a) == 0) && !(b && std::atoi(b) != 0);
        }();
        if (pk) {   // the first step count k with (steps + k) % 64 == 63 must lie beyond the session
            const int m = (int) (tp2_pk_steps % 64);
            R = std::min(R, m <= 62 ? 62 - m : 63);
        }
        if (R < 1) {
            LLAMA_LOG_WARN("IKF_CHAIN session: begin refused: no room for a round (S0 length %d, W %d, swa_slack %lld, n_ctx %d, "
                           "spill %d, IKF_TP_PK step %lu)\n", (int) pmax, W, (long long) swa_slack, n_ctx, spill_c1,
                           (unsigned long) tp2_pk_steps);
            return false;
        }

        // sampled session (some slot has temp > 0): needs the device sampler binds and its row / vocab limits
        bool sampled = false;
        for (int s = 0; s < S && s < (int) chs_samp.size(); ++s) {
            sampled = sampled || (chs_samp[(size_t) s].set && chs_samp[(size_t) s].temp > 0.0f);
        }
        if (sampled && (!api.chain_keys || !api.chain_sample || Tc > CH_SAMP_ROWS || V > CH_SAMP_V)) {
            LLAMA_LOG_WARN("IKF_CHAIN session: begin refused: sampled slots need ikf_chain_sample / ikf_chain_keys "
                           "(rows %d <= %d, V %d <= %d)\n", Tc, CH_SAMP_ROWS, V, CH_SAMP_V);
            return false;
        }

        // from here the engine is changed: chain_release restores it
        chs.lazy_on = lazy_on;
        chs.cur_stage = cur_stage;
        chs.sampled = sampled;
        chs.inject_first = inject_first;
        chs.off = inject_first ? 1 : 0;
        chs.S = S; chs.W = W; chs.Tc = Tc; chs.R = R;
        chs.next = 0; chs.read = 0; chs.failed = false;
        chs.seqs = seqs;
        chs.Pb.assign((size_t) S, 0);
        for (int s = 0; s < S; ++s) chs.Pb[(size_t) s] = sq[(size_t) seqs[(size_t) s]].n_past;
        chs.anch0.assign(anchors, anchors + S);
        chs.hrec.assign((size_t) R * S * (W + 2), 0);
        chs.hdrf.assign((size_t) R * Tc, 0);
        chs.open = true;
        lazy_on = false;
        cur_stage = false;
        auto fail = [&](const char * what) -> bool {
            LLAMA_LOG_WARN("IKF_CHAIN session: begin failed: %s (engine restored)\n", what);
            chain_release();
            return false;
        };

        tok_wait(0, arenas[0].st);
        if (!set_view(0)) return fail("set_view");

        // the token table, read by both cards (zero-copy mapping, as the bench)
        const size_t tb_bytes = ggml_nbytes(model->tok_embd);
        if (!dev_enter(0)) return fail("device 0");
        chs.emb_map = api.chain_host_map(model->tok_embd->data, tb_bytes, &chs.emb_mode);
        if (!chs.emb_map) return fail("token table mapping");
        for (int dv = 0; dv < 2; ++dv) {
            if (!dev_enter(dv)) return fail("device for the token table");
            chs.emb_d[dv] = api.chain_host_devptr(chs.emb_map);
            if (!chs.emb_d[dv]) return fail("token table device pointer");
        }
        dev_enter(0);
        chs.emb_stride = model->tok_embd->nb[1];

        // the drafter's layer-input tap buffer and the token table (as the bench's IKF_CHAIN_BENCH_DFT)
        llama_context * ctx_tgt = nullptr, * ctx_dft = nullptr;
        const bool att_dsp = llama_dspark_chain_get(&ctx_tgt, &ctx_dft) && ctx_tgt && ctx_dft;
        const bool att_dfl = !att_dsp && llama_dflash2_chain_get(&ctx_tgt, &ctx_dft) && ctx_tgt && ctx_dft;
        const bool attached = att_dsp || att_dfl;
        chs.dfl = att_dfl;
        if (att_dfl) {   // DFlash2: slot s is ring sequence s; at most 7 drafts, 4 slots, 32 rows
            bool okd = S <= 4 && W - 1 <= 7 && Tc <= 32 && !inject_first;
            for (int s = 0; okd && s < S; ++s) okd = seqs[(size_t) s] >= 0 && seqs[(size_t) s] < 4;   // ring sequences 0..3
            if (!okd) {
                LLAMA_LOG_WARN("IKF_CHAIN session: DFlash2: S=%d W=%d Tc=%d seqs %d %d %d %d\n", S, W, Tc, S > 0 ? seqs[0] : -1,
                               S > 1 ? seqs[1] : -1, S > 2 ? seqs[2] : -1, S > 3 ? seqs[3] : -1);
                return fail("DFlash2 chain needs ring sequences 0..3, S <= 4, W <= 8");
            }
        }
        // IKF_CHAIN_LOOKUP=1 (default off): prompt-lookup drafts, DFlash2 sessions only. Key length IKF_CHAIN_LOOKUP_N (default 3),
        // least backward match IKF_CHAIN_LOOKUP_MIN (default 3, at most IKF_CH_LK_CAP). Unset: no allocation, no launch.
        static const bool lk_env = [] { const char * e = std::getenv("IKF_CHAIN_LOOKUP"); return e && std::atoi(e) == 1; }();
        static const int lk_n_env = [] { const char * e = std::getenv("IKF_CHAIN_LOOKUP_N"); return e ? std::atoi(e) : 3; }();
        static const int lk_min_env = [] { const char * e = std::getenv("IKF_CHAIN_LOOKUP_MIN"); return e ? std::atoi(e) : 3; }();
        // IKF_CHAIN_LOOKUP_PRICED=1 (default off, needs IKF_CHAIN_LOOKUP=1): a lookup draft replaces the drafter's only when its
        // expected accepted count beats the drafter's (ikf_chain_lookup_k). Unset: the plain rule.
        static const bool lkp_env = [] { const char * e = std::getenv("IKF_CHAIN_LOOKUP_PRICED"); return e && std::atoi(e) == 1; }();
        chs.lk = false;
        chs.lk_priced = false;
        if (lk_env && att_dfl) {
            chs.lk = chain_lookup_alloc();
            if (!chs.lk) LLAMA_LOG_WARN("IKF_CHAIN session: IKF_CHAIN_LOOKUP off (kernels or device buffers missing)\n");
            chs.lk_n = std::min(16, std::max(1, lk_n_env));
            chs.lk_min = std::min(CH_LK_CAP, std::max(1, lk_min_env));
            chs.lk_priced = chs.lk && lkp_env;
        }
        chs.tap = attached ? ctx_tgt->get_layer_inp_dev() : nullptr;
        chs.tap_row = chs.tap ? chs.tap->nb[1] : 0;
        const bool shape = chs.tap && chs.tap->type == GGML_TYPE_F32 && chs.tap->data && chs.tap->ne[1] >= Tc &&
                           (int64_t) chs.tap_row == chs.tap->ne[0] * (int64_t) sizeof(float);
        const bool bf16 = model->tok_embd->type == GGML_TYPE_BF16 && model->tok_embd->nb[1] % sizeof(uint16_t) == 0;
        if (!attached || !shape || !bf16) return fail("drafter not attached, no layer-input tap rows, or token table not bf16");

        // EOG ids (the accept's stop rule)
        std::vector<int32_t> eog;
        for (uint32_t t = 0; t < model->vocab.n_tokens(); ++t) {
            if (model->vocab.is_eog((llama_token) t)) eog.push_back((int32_t) t);
        }
        if (eog.size() > 256) return fail("more than 256 EOG ids");
        chs.n_eog = (int) eog.size();

        // CTL rows of the session's first round (pass C's init; NACC only with inject_first)
        const size_t ctl_b = (size_t) S * CH_CTL * sizeof(int32_t);
        std::vector<int32_t> hctl((size_t) S * CH_CTL, 0);
        for (int s = 0; s < S; ++s) {
            int32_t * c = hctl.data() + (size_t) s * CH_CTL;
            c[CH_SEQ] = seqs[(size_t) s];
            c[CH_P] = chs.Pb[(size_t) s];
            c[CH_BONUS] = c[CH_ANCH] = anchors[s];
            if (inject_first) c[CH_NACC] = W - 1;
            c[CH_SNAPN] = sq[(size_t) seqs[(size_t) s]].dec_next;
            c[CH_BASE] = chs.Pb[(size_t) s];
            c[CH_LKA] = c[CH_LKT] = 0;   // priced lookup counters (ikf_chain_hist)
        }
        void * st0 = arenas[0].st;
        if (!dev_enter(0) || api.memcpy(chs.CTL0, hctl.data(), ctl_b, 0, st0) != 0 ||
            (!eog.empty() && api.memcpy(chs.EOG0, eog.data(), eog.size() * sizeof(int32_t), 0, st0) != 0) ||
            api.stream_sync(st0) != 0) {
            return fail("CTL / EOG upload");
        }
        if (sampled && !chain_samp_upload(S, W)) return fail("sampler rows upload");

        // the drafter chain: Pd = n_past of each slot (less W with inject_first: the window that chain round 1 injects)
        std::vector<int32_t> dseq((size_t) S), dPd((size_t) S), dring((size_t) S);
        for (int s = 0; s < S; ++s) {
            dseq[(size_t) s] = seqs[(size_t) s];
            dPd[(size_t) s] = chs.Pb[(size_t) s] - (inject_first ? W : 0);
            dring[(size_t) s] = llama_dspark_chain_ring_slot((llama_seq_id) seqs[(size_t) s], (llama_pos) (dPd[(size_t) s] - 1));
        }
        chs.Pd = dPd;
        llama_dspark_chain_cfg cfg{};
        cfg.S = S;
        cfg.W = W;
        cfg.rounds = R + chs.off;
        cfg.seq = dseq.data();
        cfg.Pd = dPd.data();
        cfg.ring_slot0 = dring.data();
        cfg.ctl = chs.CTL0;
        cfg.emb_bf16 = (const uint16_t *) chs.emb_d[0];
        cfg.emb_stride_elems = chs.emb_stride / sizeof(uint16_t);
        cfg.stream = nullptr;
        dev_enter(0);
        if (!chs.dfl) {
            chs.dchain = llama_dspark_chain_setup(cfg);
            if (!chs.dchain) return fail("drafter chain setup");
        }

        // IKF_CHAIN_LOOKUP: the committed history the lookup of round 0 keys on (positions [0, n_past) of each slot)
        if (chs.lk && !chain_lookup_seed()) return fail("lookup history upload");
        // round 0's drafts and the device-1 build (pass C's prep0(0) and side1(false, true))
        if (!chain_prep(0) || !chain_side1(false, true)) return fail("round 0 drafts");
        return true;
    }

    // Enqueues one round (round r = rounds enqueued so far): verify, argmax, wait for device 1's copy, accept (REC ring entry),
    // D2H of the record, rewind on device 0; then the drafts of round r + 1 (if any) and the device-1 rewind / build. Never
    // waits on the host. false: past the session's rounds, the host has not read a round the ring would overwrite, or an
    // enqueue failed (then the session can only be ended).
    bool chain_step() {
        if (!chs.open || chs.failed) return false;
        const int r = chs.next;
        if (r >= chs.R) return false;
        const bool more = r + 1 < chs.R;
        const int need = r + 1 - CH_RING + (more ? 1 : 0);   // rounds below need are read: their ring entries are free
        if (chs.read < need) {
            LLAMA_LOG_WARN("IKF_CHAIN session: step %d refused: round %d must be read first\n", r, need - 1);
            return false;
        }
        void * st0 = arenas[0].st;
        const size_t k = (size_t) (r % CH_RING);
        const size_t rec_n = (size_t) chs.S * (chs.W + 2);
        hs_now = hs_ready && !chs.sampled && chs.Tc <= 64;
        bool ok = run_graphed(chs.Tc, chs.Tc) && set_view(0);
        const bool hs_round = hs_now;
        hs_now = false;
        ok = ok && (chs.sampled ? chain_draw(st0)
                    : hs_round ? api.hs_merge(LOG, V, hs_V0, chs.Tc, hs_rec, IDS, hs_err, st0)
                               : api.argmax_rows(LOG, chs.Tc, V, IDS, nullptr, st0)) &&
             api.ev_wait(chs.evC1, st0) &&   // device 1 has copied CTL0 of the previous round: the accept may rewrite it
             api.chain_accept(IDS, chs.DFT0, chs.CTL0, chs.EOG0, chs.n_eog, chs.S, chs.W, sn_dec, chs.RECD + k * rec_n, st0) &&
             // IKF_CHAIN_LOOKUP: the committed tokens of this round (anchor + accepted drafts) join the device history
             (!chs.lk || api.chain_hist(chs.CTL0, chs.DFT0, chs.LTH, chs.LLEN, (size_t) n_ctx, chs.S, chs.W, st0)) &&
             api.memcpy(chs.RECH + k * rec_n, chs.RECD + k * rec_n, rec_n * sizeof(int32_t), 3, st0) == 0 &&
             api.ev_record(chs.evR[k], st0) &&
             api.chain_rewind(arenas[0].conv, arenas[0].steps, arenas[0].snap, chs.CTL0, arenas[0].conv_seq, n_tok, sn_tot(), chs.W,
                              chs.S, st0);
        ok = ok && (more ? chain_prep(r + 1) : chs.dfl ? chain_prep(r + 1, false) : api.ev_record(chs.evB0, st0));
        ok = ok && chain_side1(true, more);
        if (!ok) {
            chs.failed = true;
            LLAMA_LOG_WARN("IKF_CHAIN session: step %d failed (device enqueue)\n", r);
            return false;
        }
        ++chs.next;
        return true;
    }

    // Waits for round r (r == chs.read: in order; r < chs.read: again, while the ring still holds it) and returns its records
    // (S x (W+2) ints) and batch tokens (S x W ints) from the pinned ring. Also copies them to hrec / hdrf for chain_end.
    bool chain_read(int r, const int32_t ** rec, const int32_t ** btok) {
        if (!chs.open || r < 0 || r >= chs.next || r < chs.next - CH_RING || r > chs.read) return false;
        const size_t k = (size_t) (r % CH_RING);
        const size_t rec_n = (size_t) chs.S * (chs.W + 2);
        const size_t tok_n = (size_t) chs.Tc;
        if (r == chs.read) {
            if (api.ev_sync(chs.evR[k]) != 0) { IKF_FALSE_AT(); return false; }
            std::memcpy(chs.hrec.data() + (size_t) r * rec_n, chs.RECH + k * rec_n, rec_n * sizeof(int32_t));
            std::memcpy(chs.hdrf.data() + (size_t) r * tok_n, chs.DRFH + k * tok_n, tok_n * sizeof(int32_t));
            chs.read = r + 1;
        }
        *rec = chs.RECH + k * rec_n;
        *btok = chs.DRFH + k * tok_n;
        return true;
    }

    // Exports the target layer-input taps of the last verify (device 0 tap buffer) into the drafter's buffer, as chain_prep does
    // before a drafter round. Only the last verify needs it: chain_prep(p) exports verify p - 1.
    bool chain_tap_export() {
        void * st0 = arenas[0].st;
        if (!dev_enter(0)) return false;
        const size_t rowb = (size_t) D * sizeof(float);
        const int nt = (int) (chs.tap_row / rowb);
        bool tx = nt == n_tap_slots && api.memcpy2d != nullptr;
        for (int j = 0; tx && j < nt; ++j) {
            tx = api.memcpy2d((char *) chs.tap->data + (size_t) j * rowb, chs.tap_row, tap_buf(j), rowb, rowb, (size_t) chs.Tc, st0) == 0;
        }
        if (!tx) {
            LLAMA_LOG_WARN("IKF_CHAIN session: tap export failed (slots %d, engine %d) after the last round\n", nt, n_tap_slots);
        }
        return tx;
    }

    // Server path, after chain_commit_host: the drafter takes the last verify window (export, flush) and the committed tokens of
    // every slot (llama_dspark_chain_commit, base at Pd). The drafter chain stays alive until chain_finish.
    bool chain_commit_drafter() {
        if (!chs.dchain) return false;
        // IKF_CHAIN_TEST_FAIL_COMMIT=N (test only): the N-th drafter commit fails, to exercise the server's class-2 fallback
        static const int fail_at = [] { const char * e = std::getenv("IKF_CHAIN_TEST_FAIL_COMMIT"); return e ? std::atoi(e) : 0; }();
        static int n_commit = 0;
        if (fail_at > 0 && ++n_commit == fail_at) {
            LLAMA_LOG_WARN("IKF_CHAIN session: drafter commit failure injected (IKF_CHAIN_TEST_FAIL_COMMIT=%d)\n", fail_at);
            return false;
        }
        void * st0 = arenas[0].st;
        if (!chain_tap_export() || !dev_enter(0) || !api.ev_record(chs.evA, st0) ||
            !llama_dspark_chain_flush(chs.dchain, chs.evA, chs.evD) || api.ev_sync(chs.evD) != 0) {
            LLAMA_LOG_WARN("IKF_CHAIN session: drafter flush failed\n");
            return false;
        }
        std::vector<int32_t> P((size_t) chs.S);
        std::vector<const int32_t *> toks((size_t) chs.S);
        for (int s = 0; s < chs.S; ++s) {
            const Seq & x = sq[(size_t) chs.seqs[(size_t) s]];
            P[(size_t) s] = x.n_past;
            if (x.n_past < chs.Pd[(size_t) s] || (int32_t) x.hist.size() != x.n_past) {
                LLAMA_LOG_WARN("IKF_CHAIN session: drafter commit: slot %d has no committed tokens\n", s);
                return false;
            }
            toks[(size_t) s] = x.hist.data() + chs.Pd[(size_t) s];
        }
        if (!llama_dspark_chain_commit(chs.dchain, P.data(), toks.data(), nullptr)) {
            LLAMA_LOG_WARN("IKF_CHAIN session: drafter commit failed\n");
            return false;
        }
        return true;
    }

    // rounds the open session can still step (0 when closed or failed)
    int chain_rounds_left() const {
        return chs.open && !chs.failed ? chs.R - chs.next : 0;
    }

    // Drains both cards and the drafter, reads the rounds not yet read, checks the exchange and the drafter error words, commits
    // the host state of all rounds (chain_commit_host: sq), counts the steps for IKF_TP_PK, and restores the engine's flags.
    // Bench (inject_first): also releases the drafter chain and the token table mapping. Server path: the drafter takes the last
    // window and the committed tokens (chain_commit_drafter) and stays alive for chain_finish. out_npast (optional, S ints):
    // committed n_past per slot. out_anchor (optional, S ints): the next token to feed per slot (the bonus of the last round,
    // not in KV yet; the begin anchor when no round ran; -1 when the state did not check out).
    // false: a round or the state did not check out (sq may then be partially committed).
    bool chain_end(int32_t * out_npast, int32_t * out_anchor = nullptr) {
        if (!chs.open) {
            chs_last_err = 1;
            return false;
        }
        void * st0 = arenas[0].st, * st1 = arenas[1].st;
        using eclk = std::chrono::steady_clock;
        auto ems = [](eclk::time_point a, eclk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        const auto te0 = eclk::now();
        const bool synced = dev_enter(0) && api.stream_sync(st0) == 0 && dev_enter(1) && api.stream_sync(st1) == 0 && dev_enter(0);
        const auto te1 = eclk::now();
        bool ok = synced && !chs.failed;
        if (synced) {   // the exchange error words of the rounds (as pass C)
            if (!dev_enter(1) || api.memcpy(tp2_errh + 2, tp2_err[1], 2 * sizeof(unsigned), 3, st1) != 0 || !dev_enter(0) ||
                api.memcpy(tp2_errh, tp2_err[0], 2 * sizeof(unsigned), 3, st0) != 0 || api.stream_sync(st0) != 0 || !dev_enter(1) ||
                api.stream_sync(st1) != 0 || !dev_enter(0)) {
                ok = false;
            } else if (tp2_errh[0] != 0 || tp2_errh[2] != 0) {
                ok = false;
                LLAMA_LOG_ERROR("IKF_CHAIN session: exchange wait timed out (device 0: code %u seq %u, device 1: code %u seq %u)\n",
                                tp2_errh[0], tp2_errh[1], tp2_errh[2], tp2_errh[3]);
                (void) tp2_err_dump_clear("IKF_CHAIN session", st0, st1);
            }
        }
        if (synced && hs_ready) {   // IKF_HEAD_SPLIT merge timeouts of this session (an id was taken from device 0's slice alone)
            unsigned int he = 0;
            const unsigned int zero = 0;
            if (api.memcpy(&he, hs_err, sizeof(he), 1, st0) != 0 || api.memcpy(hs_err, &zero, sizeof(zero), 0, st0) != 0 ||
                api.stream_sync(st0) != 0) {
                ok = false;
            } else if (he != 0) {
                ok = false;
                LLAMA_LOG_ERROR("IKF_CHAIN session: IKF_HEAD_SPLIT: %u head merge wait(s) timed out\n", he);
            }
        }
        // the unread rounds: still in the ring (chain_step keeps the unread rounds within CH_RING of the newest)
        for (int r = chs.read; ok && r < chs.next; ++r) {
            const int32_t * a = nullptr, * b = nullptr;
            ok = chain_read(r, &a, &b);
        }
        const int32_t derr = synced && chs.dchain ? llama_dspark_chain_err(chs.dchain) : 0;
        if (derr != 0) {
            ok = false;
            LLAMA_LOG_WARN("IKF_CHAIN session: drafter chain error word %d\n", (int) derr);
        }
        const auto te2 = eclk::now();
        if (ok) ok = chain_commit_host(chs.seqs, chs.hrec.data(), chs.hdrf.data(), chs.next, chs.S, chs.W);
        const bool tgt_ok = ok;   // the target state is committed (out_anchor is valid)
        if (ok) tp2_pk_steps += (unsigned long) chs.next;
        const auto te3 = eclk::now();
        // no round ran: the taps still hold the batch the drafter injected before the session, nothing to commit
        if (ok && !chs.inject_first && chs.next > 0 && !chs.dfl) ok = chain_commit_drafter();
        chs_last_err = ok ? 0 : (tgt_ok ? 2 : 1);
        const auto te4 = eclk::now();
        if (synced && chs.lk) {   // IKF_CHAIN_LOOKUP: slot-rounds whose drafts came from the history (the device counters)
            int32_t lkc[2] = { 0, 0 };
            if (dev_enter(0) && api.memcpy(lkc, chs.LKC, sizeof(lkc), 1, st0) == 0 && api.stream_sync(st0) == 0) {
                LLAMA_LOG_WARN("IKF_CHAIN_LOOKUP: %d of %d slot-rounds drafted from the history (%d length mismatches)\n", (int) lkc[0],
                               chs.next * chs.S, (int) lkc[1]);
            }
        }
        if (!chs.inject_first) {
            LLAMA_LOG_WARN("IKF_CHAIN session: end timing: drain %.1f ms, reads+errs %.1f ms, commit host %.1f ms, commit drafter %.1f ms\n",
                           ems(te0, te1), ems(te1, te2), ems(te2, te3), ems(te3, te4));
        }
        if (out_npast) {
            for (int s = 0; s < chs.S; ++s) out_npast[s] = sq[(size_t) chs.seqs[(size_t) s]].n_past;
        }
        if (out_anchor) {
            const size_t rec_n = (size_t) chs.S * (chs.W + 2);
            for (int s = 0; s < chs.S; ++s) {
                if (!tgt_ok) {
                    out_anchor[s] = -1;
                } else if (chs.next == 0) {
                    out_anchor[s] = chs.anch0[(size_t) s];
                } else {
                    const int32_t * rc = chs.hrec.data() + (size_t) (chs.next - 1) * rec_n + (size_t) s * (chs.W + 2);
                    out_anchor[s] = rc[2 + rc[0]];   // ids[n_acc]: the bonus token of the last round
                }
            }
        }
        if (synced) tok_record(0, st0);
        if (!ok) LLAMA_LOG_WARN("IKF_CHAIN session: end: the session did not complete (%d of %d rounds read)\n", chs.read, chs.next);
        if (chs.inject_first) {
            chain_release();
        } else {
            chain_close();   // the drafter chain stays for chain_finish
        }
        return ok;
    }

    // Server path, after the caller adopted every slot (common_speculative_chain_adopt): frees the drafter chain and the token
    // table mapping. false while a session is open.
    bool chain_finish() {
        if (chs.open) return false;
        chain_free_drafter();
        chs_samp.clear();
        dev_enter(view);
        return true;
    }

    // chain_set_sampling (public): the sampler of slot `slot` of the next session. temp <= 0 is greedy (top-1, as argmax_rows).
    bool chain_set_sampling(int slot, float temp, int top_k, float top_p, float min_p, uint64_t seed) {
        if (chs.open || slot < 0 || slot >= IKF_MAX_CHUNK / 2 || !(temp >= 0.0f) || !std::isfinite(temp)) return false;
        if (temp > 0.0f && (top_k < 1 || top_k > 128 || !(top_p > 0.0f && top_p <= 1.0f) || !(min_p >= 0.0f && min_p < 1.0f))) {
            return false;
        }
        if ((int) chs_samp.size() <= slot) chs_samp.resize((size_t) slot + 1);
        chs_samp[(size_t) slot] = { true, temp, top_p, min_p, top_k, seed };
        return true;
    }

    // Entry from decode: checks the batch, runs the bench once. false only when S0 could not be restored (engine state lost).
    bool chain_bench_try(const int32_t * tseq, int Tc, const std::vector<uint32_t> & out, float * logits) {
        int W = 0;
        bool fatal = false;
        const char * why = chain_bench_block(tseq, Tc, out, W, fatal);
        if (why) {
            if (fatal) {
                LLAMA_LOG_WARN("IKF_CHAIN_BENCH: off: %s\n", why);
                g_chain_bench_done = true;
            } else if (!chain_bench_logged && Tc >= 2) {
                LLAMA_LOG_WARN("IKF_CHAIN_BENCH: waiting for an eligible verify batch (this one: %s)\n", why);
                chain_bench_logged = true;
            }
            return true;
        }
        // IKF_CHAIN_BENCH_SKIP=K: let K eligible batches pass first (the server's deferred drafter catch-up of the prompt
        // tail runs after the first sampled token, so the drafter is only current a few rounds in)
        static const int skip = [] { const char * e = std::getenv("IKF_CHAIN_BENCH_SKIP"); return e ? std::max(0, std::atoi(e)) : 0; }();
        static int seen = 0;
        if (seen < skip) { ++seen; return true; }
        bool expected = false;
        if (!g_chain_bench_done.compare_exchange_strong(expected, true)) return true;
        return chain_bench(tseq, Tc, W, logits);
    }

    bool chain_bench(const int32_t * tseq, int Tc, int W, float * logits) {
        const int S = Tc / W;
        DevScope dscope{ this };
        // ---- limits: N ----
        int N = std::min(chain_bench_rounds(), 63);
        std::vector<int> seqs((size_t) S);
        std::vector<int32_t> Pb((size_t) S);   // base position of each slot (the S0 length)
        int32_t pmax = 0;
        for (int s = 0; s < S; ++s) {
            seqs[(size_t) s] = tseq[s * W];
            Pb[(size_t) s] = sq[(size_t) seqs[(size_t) s]].n_past;
            pmax = std::max(pmax, Pb[(size_t) s]);
        }
        if (swa_slack < INT64_MAX) N = (int) std::min<int64_t>(N, (swa_slack - 2 * W) / W);
        N = std::min(N, (n_ctx - pmax - W) / W);
        if (spill_c1 > 0) N = std::min(N, (spill_c1 - pmax - W) / W);
        if (N < 1) {
            LLAMA_LOG_WARN("IKF_CHAIN_BENCH: no room for one round (swa_slack %lld, n_ctx %d, spill_c1 %d, S0 length %d, W %d): off\n",
                           (long long) swa_slack, n_ctx, spill_c1, (int) pmax, W);
            return true;
        }
        if (N != chain_bench_rounds()) {
            LLAMA_LOG_WARN("IKF_CHAIN_BENCH: %d rounds asked, %d run (<= 63 for one IKF_TP_PK window, N*W + 2W <= swa_slack %lld, "
                           "positions < n_ctx / spill_c1)\n", chain_bench_rounds(), N, (long long) swa_slack);
        }
        const int L = N * W;   // truth tokens per slot
        LLAMA_LOG_WARN("IKF_CHAIN_BENCH: start: %d rounds, %d slots x W %d (T %d), S0 lengths %d..%d\n", N, S, W, Tc,
                       (int) *std::min_element(Pb.begin(), Pb.end()), (int) pmax);

        // ---- bench buffers (freed at the end) ----
        std::vector<std::pair<void *, int>> bufs;   // device allocations (pointer, device)
        auto bmal = [&](int dv, size_t n) -> void * {
            if (!dev_enter(dv)) return nullptr;
            void * p = api.rt_malloc(n);
            if (p) bufs.push_back({ p, dv });
            return p;
        };
        std::vector<void *> evs;
        auto bev = [&](int dv, bool timed) -> void * {
            if (!dev_enter(dv)) return nullptr;
            void * e = timed ? api.chain_tev_new() : api.ev_new();
            if (e) evs.push_back(e);
            return e;
        };
        void * emb_map = nullptr;
        int emb_mode = 0;
        // IKF_CHAIN_BENCH_DFT=1 (pass C drafts with the drafter chain; default off, dft_on stays false)
        static const bool dft_env = [] { const char * e = std::getenv("IKF_CHAIN_BENCH_DFT"); return e && std::atoi(e) == 1; }();
        bool dft_on = false;
        llama_dspark_chain * dchain = nullptr;
        ggml_tensor * tap = nullptr;     // target's layer-input tap buffer (device 0, F32, one row of tap_row bytes per token)
        size_t tap_row = 0;
        void * tap_save = nullptr;       // bench copy of the tap rows 0..Tc-1 (the S0 batch)
        std::vector<int32_t> dseq((size_t) S), dPd((size_t) S), dring((size_t) S);
        bool ok = true;      // bench steps succeeded (a false here ends the bench, S0 is still restored)
        bool state_ok = true;
        auto release = [&]() {
            for (int dv = 0; dv < 2; ++dv) {
                dev_enter(dv);
                api.stream_sync(arenas[dv].st);
            }
            for (void * e : evs) api.ev_free(e);
            for (auto & b : bufs) {
                dev_enter(b.second);
                api.rt_free(b.first);
            }
            if (emb_map) api.chain_host_unmap(emb_map, emb_mode);
            dev_enter(view);
        };

        // ---- S0: per card, per slot: conv | snapshots | steps; the batch's logit rows and ids; host state ----
        const size_t per0 = (size_t) (1 + sn_tot() + n_tok);
        float * bk[2] = {};
        for (int dv = 0; dv < 2 && ok; ++dv) {
            bk[dv] = (float *) bmal(dv, (size_t) S * per0 * arenas[dv].conv_seq * sizeof(float));
            ok = bk[dv] != nullptr;
        }
        float * log_bk = ok ? (float *) bmal(0, (size_t) Tc * V * sizeof(float)) : nullptr;
        ok = ok && log_bk;
        if (!ok) {
            LLAMA_LOG_WARN("IKF_CHAIN_BENCH: S0 backup allocation failed (%.1f MiB per card): off\n",
                           (double) S * per0 * arenas[0].conv_seq * sizeof(float) / (1024.0 * 1024.0));
            release();
            return true;
        }
        LLAMA_LOG_WARN("IKF_CHAIN_BENCH: S0 backup %.1f / %.1f MiB (device 0 / 1) + logits %.1f MiB\n",
                       (double) S * per0 * arenas[0].conv_seq * 4 / 1048576.0, (double) S * per0 * arenas[1].conv_seq * 4 / 1048576.0,
                       (double) Tc * V * 4 / 1048576.0);
        // the copy of one card's S0 in (dir 0) or out (dir 1)
        auto s0_copy = [&](int dv, int dir) -> bool {
            if (!dev_enter(dv)) return false;
            const size_t cs = arenas[dv].conv_seq, cb = cs * sizeof(float);
            for (int s = 0; s < S; ++s) {
                const int q = seqs[(size_t) s];
                float * b = bk[dv] + (size_t) s * per0 * cs;
                void * a[3] = { conv_seq_ptr(dv, q), snap_seq_ptr(dv, q, 0), step_seq_ptr(dv, q, 1) };
                const size_t nb[3] = { cb, (size_t) sn_tot() * cb, (size_t) n_tok * cb };
                size_t o = 0;
                for (int k = 0; k < 3; ++k) {
                    void * dst = dir == 0 ? (void *) (b + o) : a[k];
                    const void * src = dir == 0 ? a[k] : (const void *) (b + o);
                    if (api.memcpy(dst, src, nb[k], 2, arenas[dv].st) != 0) return false;
                    o += nb[k] / sizeof(float);
                }
            }
            return api.stream_sync(arenas[dv].st) == 0;
        };
        // the bench overwrites the batch's ids, logits and these fields; restored at the end
        if (api.ev_sync(ev_ids[0]) != 0) {
            release();
            { IKF_FALSE_AT(); return false; }
        }
        const std::vector<int32_t> ids0(ids_ring, ids_ring + Tc);
        std::vector<Seq> sq0((size_t) S);
        for (int s = 0; s < S; ++s) sq0[(size_t) s] = sq[(size_t) seqs[(size_t) s]];
        struct Fields {
            float * lazy_src, * lazy_dst; int lazy_n; int64_t lazy_row0; bool lazy_on, dev_rows_valid, scr_lazy, scr_lazy_done;
            int scr_lazy_off; bool ids_ok; int64_t dec_row0, ids_row0; int ids_n, ids_half;
            int cur_seq; bool cur_multi, cur_segall, rec_steps, cur_spill; int cur_segnt; bool cur_segfit;
        };
        const Fields f0 { lazy_src, lazy_dst, lazy_n, lazy_row0, lazy_on, dev_rows_valid, scr_lazy, scr_lazy_done, scr_lazy_off, ids_ok,
                          dec_row0, ids_row0, ids_n, ids_half, cur_seq, cur_multi, cur_segall, rec_steps, cur_spill, cur_segnt, cur_segfit };
        state_ok = s0_copy(0, 0) && s0_copy(1, 0) && dev_enter(0) &&
                   api.memcpy(log_bk, LOG0, (size_t) Tc * V * sizeof(float), 2, arenas[0].st) == 0 && api.stream_sync(arenas[0].st) == 0;
        if (!state_ok) {
            LLAMA_LOG_ERROR("IKF_CHAIN_BENCH: S0 save failed\n");
            release();
            { IKF_FALSE_AT(); return false; }
        }
        // IKF_CHAIN_BENCH_DFT: the drafter reads the target's layer-input taps of the S0 batch, which passes A/B overwrite. Save
        // rows 0..Tc-1 (device 0, D2D = api.memcpy kind 2); restored before the chain setup and at the end (the server injects
        // the S0 window from them). Any problem turns the DFT mode off (pass C then uses the oracle).
        if (dft_env) {
            llama_context * ctx_tgt = nullptr, * ctx_dft = nullptr;
            const bool attached = llama_dspark_chain_get(&ctx_tgt, &ctx_dft) && ctx_tgt && ctx_dft;
            tap = attached ? ctx_tgt->get_layer_inp_dev() : nullptr;
            tap_row = tap ? tap->nb[1] : 0;
            const bool shape = tap && tap->type == GGML_TYPE_F32 && tap->data && tap->ne[1] >= Tc &&
                               (int64_t) tap_row == tap->ne[0] * (int64_t) sizeof(float);
            const bool bf16 = model->tok_embd->type == GGML_TYPE_BF16 && model->tok_embd->nb[1] % sizeof(uint16_t) == 0;
            if (!attached || !shape || !bf16) {
                LLAMA_LOG_WARN("IKF_CHAIN_BENCH_DFT: off (%s): pass C drafts with the oracle\n",
                               !attached ? "drafter not attached" : !shape ? "no layer-input tap rows for the batch" : "token table is not bf16");
            } else {
                tap_save = bmal(0, (size_t) Tc * tap_row);
                dft_on = tap_save && dev_enter(0) &&
                         api.memcpy(tap_save, tap->data, (size_t) Tc * tap_row, 2, arenas[0].st) == 0 && api.stream_sync(arenas[0].st) == 0;
                if (!dft_on) LLAMA_LOG_WARN("IKF_CHAIN_BENCH_DFT: off: layer-input tap save failed\n");
            }
        }
        auto tap_restore = [&]() -> bool {
            return dft_on && dev_enter(0) && api.memcpy(tap->data, tap_save, (size_t) Tc * tap_row, 2, arenas[0].st) == 0 &&
                   api.stream_sync(arenas[0].st) == 0;
        };
        lazy_on = false;   // the passes' run_chunk must not copy LOG into the caller's buffer
        auto restore = [&]() -> bool {
            for (int s = 0; s < S; ++s) sq[(size_t) seqs[(size_t) s]] = sq0[(size_t) s];
            return s0_copy(0, 1) && s0_copy(1, 1) && dev_enter(view);
        };
        // conv digest of the slots' sequences on card dv (FNV-1a 64 over the bytes, slot order)
        std::vector<float> hbuf;
        auto digest = [&](int dv, uint64_t & h) -> bool {
            h = 1469598103934665603ull;
            const size_t cs = arenas[dv].conv_seq;
            hbuf.resize(cs);
            for (int s = 0; s < S; ++s) {
                if (!host_get(hbuf.data(), conv_seq_ptr(dv, seqs[(size_t) s]), cs * sizeof(float), dv)) return false;
                const unsigned char * b = (const unsigned char *) hbuf.data();
                for (size_t i = 0; i < cs * sizeof(float); ++i) {
                    h ^= b[i];
                    h *= 1099511628211ull;
                }
            }
            return dev_enter(view);
        };

        // ---- one host-driven round (passes A, B and the padding): run_chunk, ids, host accept, rewind ----
        std::vector<int32_t> btseq((size_t) Tc), brel((size_t) Tc), btok((size_t) Tc), bids((size_t) Tc);
        for (int t = 0; t < Tc; ++t) {
            btseq[(size_t) t] = seqs[(size_t) (t / W)];
            brel[(size_t) t] = t;
        }
        auto host_round = [&](bool accept, std::vector<int> & nacc) -> bool {
            lazy_on = false;
            ids_ok = true;
            dec_row0 = 0;
            if (!run_chunk(btok.data(), btseq.data(), Tc, brel, logits, V, 0)) return false;
            if (!ids_ok || ids_n != Tc || api.ev_sync(ev_ids[0]) != 0) return false;
            std::memcpy(bids.data(), ids_ring, (size_t) Tc * sizeof(int32_t));
            if (!accept) return true;
            nacc.assign((size_t) S, 0);
            for (int s = 0; s < S; ++s) {
                const int q = seqs[(size_t) s];
                const int n = chain_accept_host(btok.data() + (size_t) s * W, bids.data() + (size_t) s * W, W);
                nacc[(size_t) s] = n;
                const int32_t p = sq[(size_t) q].n_past - W + 1 + n;   // the batch started at n_past - W
                if (p < sq[(size_t) q].n_past && !rewind(q, p)) return false;
            }
            return true;
        };
        using clk = std::chrono::steady_clock;
        auto ms_since = [](clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); };
        std::vector<int32_t> anc((size_t) S), P((size_t) S);
        std::vector<int> nacc;

        // ---- pass A: truth ----
        std::vector<std::vector<int32_t>> truth((size_t) S);
        int ra = 0;
        double ta = 0.0;
        if (ok) {
            state_ok = restore();
            ok = state_ok;
            for (int s = 0; s < S; ++s) {
                anc[(size_t) s] = ids0[(size_t) (s * W + W - 1)];   // the target's id after the batch's last row
                P[(size_t) s] = Pb[(size_t) s];
                truth[(size_t) s].assign(1, anc[(size_t) s]);
            }
            auto short_of = [&]() {
                for (int s = 0; s < S; ++s) if ((int) truth[(size_t) s].size() < L) return true;
                return false;
            };
            while (ok && short_of() && ra < L) {
                for (int s = 0; s < S; ++s) {
                    btok[(size_t) (s * W)] = anc[(size_t) s];
                    for (int i = 1; i < W; ++i) btok[(size_t) (s * W + i)] = (int32_t) (((uint32_t) anc[(size_t) s] + (uint32_t) i) % (uint32_t) V);
                }
                const auto t0 = clk::now();
                ok = host_round(true, nacc);
                ta += ms_since(t0);
                for (int s = 0; ok && s < S; ++s) {
                    const int n = nacc[(size_t) s];
                    for (int i = 0; i <= n; ++i) truth[(size_t) s].push_back(bids[(size_t) (s * W + i)]);   // accepted drafts + bonus
                    anc[(size_t) s] = bids[(size_t) (s * W + n)];
                    P[(size_t) s] += 1 + n;
                }
                ++ra;
            }
            for (int s = 0; s < S; ++s) truth[(size_t) s].resize((size_t) L, 0);
            LLAMA_LOG_WARN("IKF_CHAIN_BENCH pass A (truth): %s, %d host-driven rounds, %d truth tokens per slot, %.3f ms/round (host wall)\n",
                           ok ? "ok" : "FAILED", ra, L, ra ? ta / ra : 0.0);
        }

        // ---- pass B: host-driven reference with the oracle drafts ----
        const int RW = W + 2;   // record per (round, slot): n_acc, P, ids row
        std::vector<int32_t> recB((size_t) N * S * RW, -1), recC((size_t) N * S * RW, -2);
        uint64_t dB[2] = {}, dC[2] = {};
        std::vector<uint64_t> dBr;   // per round, per card
        double tb = 0.0;
        int accB = 0;
        if (ok) {
            state_ok = restore();
            ok = state_ok;
            for (int s = 0; s < S; ++s) {
                anc[(size_t) s] = ids0[(size_t) (s * W + W - 1)];
                P[(size_t) s] = Pb[(size_t) s];
            }
            for (int r = 0; ok && r < N; ++r) {
                for (int s = 0; s < S; ++s) {
                    btok[(size_t) (s * W)] = anc[(size_t) s];
                    chain_oracle_host(truth[(size_t) s], P[(size_t) s], Pb[(size_t) s], r, s, W, btok.data() + (size_t) s * W + 1);
                }
                const auto t0 = clk::now();
                ok = host_round(true, nacc);
                tb += ms_since(t0);
                for (int s = 0; ok && s < S; ++s) {
                    int32_t * rc = recB.data() + ((size_t) r * S + s) * RW;
                    rc[0] = nacc[(size_t) s];
                    rc[1] = P[(size_t) s];
                    std::memcpy(rc + 2, bids.data() + (size_t) s * W, (size_t) W * sizeof(int32_t));
                    accB += nacc[(size_t) s];
                    anc[(size_t) s] = bids[(size_t) (s * W + nacc[(size_t) s])];
                    P[(size_t) s] += 1 + nacc[(size_t) s];
                }
                uint64_t h0 = 0, h1 = 0;
                ok = ok && digest(0, h0) && digest(1, h1);   // outside the round timing
                dBr.push_back(h0);
                dBr.push_back(h1);
            }
            if (ok) {
                dB[0] = dBr[dBr.size() - 2];
                dB[1] = dBr[dBr.size() - 1];
            }
            LLAMA_LOG_WARN("IKF_CHAIN_BENCH pass B (host-driven reference): %s, %d rounds, %d of %d drafts accepted, %.3f ms/round "
                           "(host wall, synced per round), conv digests %016llx / %016llx\n", ok ? "ok" : "FAILED", N, accB, N * S * (W - 1),
                           N ? tb / N : 0.0, (unsigned long long) dB[0], (unsigned long long) dB[1]);
        }

        // ---- IKF_TP_PK window: pass C must not reach the 64-step exchange buffer clear (padding batches, S0 restored after each) ----
        if (ok) {
            static const bool pk = [] {   // as run_chunk (packed wire default on, IKF_TP_PK=0 off, off when streaming)
                const char * a = std::getenv("IKF_TP_PK"), * b = std::getenv("IKF_TP_STREAM");
                return !(a && std::atoi(a) == 0) && !(b && std::atoi(b) != 0);
            }();
            const int pad = pk ? (int) ((63 - (int) (tp2_pk_steps % 64) + 64) % 64) : 0;
            bool need = false;
            for (int k = 1; pk && k <= N; ++k) need = need || ((tp2_pk_steps + (unsigned long) k) % 64) == 63;
            for (int i = 0; need && ok && i < pad; ++i) {
                state_ok = restore();
                ok = state_ok;
                for (int s = 0; s < S; ++s) {
                    btok[(size_t) (s * W)] = ids0[(size_t) (s * W + W - 1)];
                    for (int j = 1; j < W; ++j) btok[(size_t) (s * W + j)] = btok[(size_t) (s * W)];
                }
                ok = ok && host_round(false, nacc);
            }
            if (need) LLAMA_LOG_WARN("IKF_CHAIN_BENCH: %d padding batches to pass the IKF_TP_PK buffer clear before pass C\n", pad);
        }

        // ---- pass C: device-chained ----
        int32_t * DRF0 = nullptr;   // DFT mode: the verify batch tokens of each chained round (device 0), replayed by pass D
        double tc_wall = 0.0, tc_enq = 0.0;
        float tc_dev = 0.0f;
        int accC = 0;
        bool c_err = false;
        std::vector<int32_t> drf;   // DFT mode: the batch tokens of every chained round (host copy of DRF0), for chain_commit_host and pass D
        if (ok) {
            state_ok = restore();
            ok = state_ok;
            // token table readable by both cards
            const size_t tb_bytes = ggml_nbytes(model->tok_embd);
            dev_enter(0);
            emb_map = api.chain_host_map(model->tok_embd->data, tb_bytes, &emb_mode);
            const void * emb_d[2] = {};
            for (int dv = 0; dv < 2 && emb_map; ++dv) {
                dev_enter(dv);
                emb_d[dv] = api.chain_host_devptr(emb_map);
            }
            if (!emb_map || !emb_d[0] || !emb_d[1]) {
                LLAMA_LOG_WARN("IKF_CHAIN_BENCH: token table mapping failed (%.1f MiB)\n", (double) tb_bytes / 1048576.0);
                ok = false;
            } else {
                LLAMA_LOG_WARN("IKF_CHAIN_BENCH: token table %.1f MiB read zero-copy by both cards: %s\n", (double) tb_bytes / 1048576.0,
                               emb_mode == 1 ? "hipHostRegister in place" : emb_mode == 3 ? "already pinned host memory" :
                                                                                            "pinned mapped host copy");
            }
            const size_t emb_stride = model->tok_embd->nb[1];
            // device buffers: CTL per card, the batch tokens, truth, EOG ids, the round records (device 0)
            std::vector<int32_t> eog;
            for (uint32_t t = 0; t < model->vocab.n_tokens(); ++t) {
                if (model->vocab.is_eog((llama_token) t)) eog.push_back((int32_t) t);
            }
            if (eog.size() > 256) {
                LLAMA_LOG_WARN("IKF_CHAIN_BENCH: %zu EOG ids (max 256)\n", eog.size());
                ok = false;
            }
            const size_t ctl_b = (size_t) S * CH_CTL * sizeof(int32_t);
            // CTL0 is device-0 fine-grained memory (the TP exchange's allocator) so device 1's kernels read it directly: a
            // hipMemcpyAsync from device-0 memory on device 1's stream segfaults in HIP on this pair (9070 small BAR, no
            // peer mapping). Not freed (the slot allocator has no free; once per process).
            int32_t * CTL0 = ok && api.xdev_alloc_slot ? (int32_t *) api.xdev_alloc_slot(ctl_b) : nullptr;
            int32_t * CTL1 = ok ? (int32_t *) bmal(1, ctl_b) : nullptr;
            int32_t * DFT0 = ok ? (int32_t *) bmal(0, (size_t) Tc * sizeof(int32_t)) : nullptr;
            int32_t * TRU0 = ok ? (int32_t *) bmal(0, (size_t) S * L * sizeof(int32_t)) : nullptr;
            int32_t * EOG0 = ok ? (int32_t *) bmal(0, std::max<size_t>(eog.size(), 1) * sizeof(int32_t)) : nullptr;
            int32_t * REC0 = ok ? (int32_t *) bmal(0, recC.size() * sizeof(int32_t)) : nullptr;
            if (ok && dft_on) DRF0 = (int32_t *) bmal(0, (size_t) N * Tc * sizeof(int32_t));
            void * evB0 = ok ? bev(0, false) : nullptr;   // device 0: the round's CTL0 (accept + oracle) and its batch are ready
            void * evC1 = ok ? bev(1, false) : nullptr;   // device 1: its CTL1 copy of CTL0 has been taken
            void * tevA = ok ? bev(0, true) : nullptr, * tevB = ok ? bev(0, true) : nullptr;
            ok = ok && CTL0 && CTL1 && DFT0 && TRU0 && EOG0 && REC0 && evB0 && evC1 && tevA && tevB && (!dft_on || DRF0);
            std::vector<int32_t> hctl((size_t) S * CH_CTL, 0), htru((size_t) S * L);
            for (int s = 0; s < S; ++s) {
                int32_t * c = hctl.data() + (size_t) s * CH_CTL;
                const int q = seqs[(size_t) s];
                c[CH_SEQ] = q;
                c[CH_P] = Pb[(size_t) s];
                c[CH_BONUS] = c[CH_ANCH] = ids0[(size_t) (s * W + W - 1)];
                if (dft_on) c[CH_NACC] = W - 1;   // the first chain round injects the S0 window (positions Pb-W .. Pb-1)
                c[CH_SNAPN] = sq[(size_t) q].dec_next;
                c[CH_BASE] = Pb[(size_t) s];
                std::memcpy(htru.data() + (size_t) s * L, truth[(size_t) s].data(), (size_t) L * sizeof(int32_t));
            }
            void * st0 = arenas[0].st, * st1 = arenas[1].st;
            ok = ok && dev_enter(0) && api.memcpy(CTL0, hctl.data(), ctl_b, 0, st0) == 0 &&
                 api.memcpy(TRU0, htru.data(), htru.size() * sizeof(int32_t), 0, st0) == 0 &&
                 (eog.empty() || api.memcpy(EOG0, eog.data(), eog.size() * sizeof(int32_t), 0, st0) == 0) &&
                 api.stream_sync(st0) == 0;
            // the batch flags of this shape (the graph key: run_chunk set them for the S0 batch)
            cur_seq = f0.cur_seq; cur_multi = f0.cur_multi; cur_segall = f0.cur_segall; rec_steps = f0.rec_steps;
            cur_spill = f0.cur_spill; cur_segnt = f0.cur_segnt; cur_segfit = f0.cur_segfit; cur_stage = false;
            LOG = LOG0;
            ok = ok && set_view(0);
            // IKF_CHAIN_BENCH_DFT: the drafter chain. Setup is one-time, before the timed rounds. A warm-up round (the first
            // async drafter call does one-time weight work) injects the S0 window and writes the draft words of CTL0; both are
            // idempotent for these inputs (same cells, same taps), but CTL0 and the taps are re-uploaded after it anyway.
            void * evA = nullptr, * evD = nullptr;
            if (ok && dft_on) {
                evA = bev(0, false);
                evD = bev(0, false);
                for (int s = 0; s < S; ++s) {
                    dseq[(size_t) s] = seqs[(size_t) s];
                    dPd[(size_t) s] = Pb[(size_t) s] - W;
                    dring[(size_t) s] = llama_dspark_chain_ring_slot((llama_seq_id) seqs[(size_t) s], (llama_pos) (dPd[(size_t) s] - 1));
                }
                llama_dspark_chain_cfg cfg{};
                cfg.S = S;
                cfg.W = W;
                cfg.rounds = N + 1;   // chain rounds 1..N are used (round r+1 injects the window of verify r)
                cfg.seq = dseq.data();
                cfg.Pd = dPd.data();
                cfg.ring_slot0 = dring.data();
                cfg.ctl = CTL0;
                cfg.emb_bf16 = (const uint16_t *) emb_d[0];
                cfg.emb_stride_elems = emb_stride / sizeof(uint16_t);
                cfg.stream = nullptr;
                dchain = dev_enter(0) && evA && evD ? llama_dspark_chain_setup(cfg) : nullptr;
                if (!dchain) {
                    LLAMA_LOG_WARN("IKF_CHAIN_BENCH_DFT: drafter chain setup failed (unsupported config)\n");
                    ok = false;
                }
                // IKF_CHAIN_BENCH_NOWARM=1: no warm-up round (diagnostic: is the first drafter call equal to a repeated one?)
                static const bool nowarm = [] { const char * e = std::getenv("IKF_CHAIN_BENCH_NOWARM"); return e && std::atoi(e) != 0; }();
                const bool w_tap = ok && tap_restore();
                const bool w_rec = w_tap && api.ev_record(evA, st0);
                const bool w_run = w_rec && (nowarm || llama_dspark_chain_round(dchain, 1, evA, evD));
                const bool w_syn = w_run && (nowarm || api.ev_sync(evD) == 0);
                if (ok && !w_syn) LLAMA_LOG_WARN("IKF_CHAIN_BENCH_DFT: warm-up failed (tap %d rec %d round %d sync %d)\n", w_tap, w_rec, w_run, w_syn);
                ok = ok && w_syn;
                ok = ok && dev_enter(0) && api.memcpy(CTL0, hctl.data(), ctl_b, 0, st0) == 0 && tap_restore();
                if (ok && dchain) {
                    const int32_t e = llama_dspark_chain_err(dchain);
                    if (e != 0) LLAMA_LOG_WARN("IKF_CHAIN_BENCH_DFT: warm-up prep error word %d\n", e);
                }
                if (ok) LLAMA_LOG_WARN("IKF_CHAIN_BENCH_DFT: drafter chain set up for %d rounds, warm-up round synced\n", N + 1);
            }
            const int sn_d = sn_dec, sn_t = sn_tot();
            // device 0: the round's drafts (drafter chain round r+1, or the oracle), then the batch (MS | TOK | POS, IDX, EMB,
            // DFT0); evB0 behind it
            auto prep0 = [&](int r) {
                if (dft_on) {
                    // the graphed verify writes its taps into the engine tap scratch (tap_buf); the host path exports them
                    // to the drafter's buffer after the drain (issue_taps). Here: the same 2D copies on st0, before the drafter
                    const size_t rowb = (size_t) D * sizeof(float);
                    const int nt = (int) (tap_row / rowb);
                    bool tx = nt == n_tap_slots && api.memcpy2d != nullptr;
                    // prep0(0) runs before the first chained verify: the buffer holds the restored S0 batch taps then
                    for (int j = 0; tx && r > 0 && j < nt; ++j) {
                        tx = api.memcpy2d((char *) tap->data + (size_t) j * rowb, tap_row, tap_buf(j), rowb, rowb, (size_t) Tc, st0) == 0;
                    }
                    if (!tx) LLAMA_LOG_WARN("IKF_CHAIN_BENCH_DFT: tap export failed (slots %d, engine %d)\n", nt, n_tap_slots);
                    return tx && api.ev_record(evA, st0) && llama_dspark_chain_round(dchain, r + 1, evA, evD) && api.ev_wait(evD, st0) &&
                           api.chain_build(CTL0, MS, IDX, emb_d[0], emb_stride, EMB, DFT0, S, W, D, st0) &&
                           api.memcpy(DRF0 + (size_t) r * Tc, DFT0, (size_t) Tc * sizeof(int32_t), 2, st0) == 0 &&
                           api.ev_record(evB0, st0);
                }
                return api.chain_oracle(CTL0, TRU0, L, r, S, W, V, st0) &&
                       api.chain_build(CTL0, MS, IDX, emb_d[0], emb_stride, EMB, DFT0, S, W, D, st0) && api.ev_record(evB0, st0);
            };
            // device 1: after evB0 its rewind and batch read CTL0 in place; evC1 behind them (device 0 waits on it before the next accept)
            auto side1 = [&](bool rw, bool build) {
                bool r1 = dev_enter(1) && api.ev_wait(evB0, st1);   // device 1 reads CTL0 in place (fine-grained, device 0)
                if (r1 && rw) r1 = api.chain_rewind(arenas[1].conv, arenas[1].steps, arenas[1].snap, CTL0, arenas[1].conv_seq, n_tok, sn_t, W, S, st1);
                if (r1 && build) r1 = api.chain_build(CTL0, scr[1].MS, nullptr, emb_d[1], emb_stride, tp2_emb1, nullptr, S, W, D, st1);
                r1 = r1 && api.ev_record(evC1, st1);
                return dev_enter(0) && r1;
            };
            tok_wait(0, st0);
            const auto t0 = clk::now();
            ok = ok && api.ev_record(tevA, st0) && prep0(0) && side1(false, true);
            for (int r = 0; ok && r < N; ++r) {
                ok = run_graphed(Tc, Tc) && set_view(0);   // device 1's graph, then device 0's (each after its batch inputs)
                ok = ok && api.argmax_rows(LOG, Tc, V, IDS, nullptr, st0) &&
                     api.ev_wait(evC1, st0) &&   // device 1 has copied CTL0 for this round: the accept may rewrite it
                     api.chain_accept(IDS, DFT0, CTL0, EOG0, (int) eog.size(), S, W, sn_d, REC0 + (size_t) r * S * RW, st0) &&
                     api.chain_rewind(arenas[0].conv, arenas[0].steps, arenas[0].snap, CTL0, arenas[0].conv_seq, n_tok, sn_t, W, S, st0);
                ok = ok && (r + 1 < N ? prep0(r + 1) : api.ev_record(evB0, st0));
                ok = ok && side1(true, r + 1 < N);
            }
            ok = ok && api.ev_wait(evC1, st0) && api.ev_record(tevB, st0);
            tc_enq = ms_since(t0);
            const bool synced = dev_enter(0) && api.stream_sync(st0) == 0 && dev_enter(1) && api.stream_sync(st1) == 0 && dev_enter(0);
            tc_wall = ms_since(t0);
            ok = ok && synced;
            tok_record(0, st0);
            if (ok) tp2_pk_steps += (unsigned long) N;   // the step counter of the IKF_TP_PK clear (run_chunk's, per batch)
            ok = ok && api.chain_tev_ms(tevA, tevB, &tc_dev) == 0;
            // the exchange error words of the pass (read once, after it)
            if (synced) {
                if (!dev_enter(1) || api.memcpy(tp2_errh + 2, tp2_err[1], 2 * sizeof(unsigned), 3, st1) != 0 ||
                    !dev_enter(0) || api.memcpy(tp2_errh, tp2_err[0], 2 * sizeof(unsigned), 3, st0) != 0 ||
                    api.stream_sync(st0) != 0 || !dev_enter(1) || api.stream_sync(st1) != 0 || !dev_enter(0)) {
                    ok = false;
                } else if (tp2_errh[0] != 0 || tp2_errh[2] != 0) {
                    c_err = true;
                    LLAMA_LOG_ERROR("IKF_CHAIN_BENCH pass C: exchange wait timed out (device 0: code %u seq %u, device 1: code %u seq %u)\n",
                                    tp2_errh[0], tp2_errh[1], tp2_errh[2], tp2_errh[3]);
                    (void) tp2_err_dump_clear("IKF_CHAIN_BENCH pass C", st0, st1);
                }
            }
            ok = ok && !c_err && api.memcpy(recC.data(), REC0, recC.size() * sizeof(int32_t), 1, st0) == 0 && digest(0, dC[0]) && digest(1, dC[1]);
            if (ok && dft_on) {
                drf.resize((size_t) N * Tc);
                ok = dev_enter(0) && api.memcpy(drf.data(), DRF0, drf.size() * sizeof(int32_t), 1, arenas[0].st) == 0;
            }
            for (int i = 0; ok && i < N * S; ++i) accC += recC[(size_t) i * RW];
            LLAMA_LOG_WARN("IKF_CHAIN_BENCH pass C (device-chained): %s, %d rounds, %d of %d drafts accepted, %.3f ms/round host wall "
                           "(enqueue %.3f), %.3f ms/round device (hipEvent), conv digests %016llx / %016llx\n", ok ? "ok" : "FAILED", N,
                           accC, N * S * (W - 1), tc_wall / N, tc_enq / N, (double) tc_dev / N, (unsigned long long) dC[0],
                           (unsigned long long) dC[1]);
        }

        // ---- DFT mode: host Seq state the chain leaves (sq is still the S0 state here), compared with the host path after pass D ----
        std::vector<Seq> sqC;
        bool cmt_ok = false;
        if (ok && dft_on) {
            cmt_ok = chain_commit_host(seqs, recC.data(), drf.data(), N, S, W);
            for (int s = 0; s < S; ++s) sqC.push_back(sq[(size_t) seqs[(size_t) s]]);
        }

        // ---- drafter chain: error word, then free (pass C is over; the drafter's last work is ordered before st0's sync) ----
        int32_t dft_err = 0;
        if (dchain) {
            dft_err = ok ? llama_dspark_chain_err(dchain) : 0;
            dev_enter(0);
            llama_dspark_chain_free(dchain);
            dchain = nullptr;
        }

        // ---- compare B vs C (oracle mode); DFT mode: committed tokens vs the truth stream ----
        if (ok && dft_on) {
            int mr = -1, ms = -1, mi = -1;
            int32_t ex = 0, gt = 0;
            long long acc = 0, unchecked = 0, bad_n = 0;
            for (int r = 0; r < N; ++r) {
                for (int s = 0; s < S; ++s) {
                    const int32_t * rc = recC.data() + ((size_t) r * S + s) * RW;   // n_acc, P, ids[W]
                    const int n = rc[0];
                    acc += n;
                    if (n < 0 || n > W - 1) { ++bad_n; continue; }
                    for (int i = 0; i <= n && mr < 0; ++i) {   // ids[i] for i <= n_acc: accepted drafts and the bonus
                        const long long q = (long long) (rc[1] - Pb[(size_t) s]) + 1 + i;
                        if (q < 0 || q >= L) { ++unchecked; continue; }
                        const int32_t e = truth[(size_t) s][(size_t) q];
                        if (rc[2 + i] != e) { mr = r; ms = s; mi = i; ex = e; gt = rc[2 + i]; }
                    }
                }
            }
            const double ms_round = tc_wall / N;
            const double tok_round = (double) acc / N + S;   // (accepted + N*S) / N
            LLAMA_LOG_WARN("IKF_CHAIN_BENCH DFT stats: %.3f mean accepted drafts per round per slot (%lld of %d), %.3f tokens per round "
                           "(%d slots), %.3f ms/round (host wall), %.1f tokens/s, %lld token checks past the truth stream, chain err %d\n",
                           (double) acc / ((double) N * S), acc, N * S * (W - 1), tok_round, S, ms_round,
                           ms_round > 0.0 ? tok_round / ms_round * 1000.0 : 0.0, unchecked, (int) dft_err);
            if (dft_err != 0) {
                LLAMA_LOG_WARN("IKF_CHAIN_BENCH FAIL (DFT): drafter chain error word %d (prep detected out-of-range)\n", (int) dft_err);
            } else if (bad_n) {
                LLAMA_LOG_WARN("IKF_CHAIN_BENCH FAIL (DFT): %lld rounds with an accepted count out of range\n", bad_n);
            } else if (mr >= 0) {
                LLAMA_LOG_WARN("IKF_CHAIN_BENCH note (DFT): truth stream differs: first mismatch round %d slot %d (seq %d) i %d: expected %d got %d\n", mr, ms,
                               seqs[(size_t) ms], mi, ex, gt);
            } else {
                LLAMA_LOG_WARN("IKF_CHAIN_BENCH DFT ok: %d rounds x %d slots, committed tokens match the truth stream\n", N, S);
            }
        } else if (ok) {
            static const char * fld[2] = { "n_acc", "P" };
            int mr = -1, ms = -1, mk = -1;
            for (int r = 0; mr < 0 && r < N; ++r) {
                for (int s = 0; mr < 0 && s < S; ++s) {
                    for (int k = 0; k < RW; ++k) {
                        const size_t i = ((size_t) r * S + s) * RW + k;
                        if (recB[i] != recC[i]) { mr = r; ms = s; mk = k; break; }
                    }
                }
            }
            if (mr >= 0) {
                const size_t i = ((size_t) mr * S + ms) * RW + mk;
                char what[32];
                if (mk < 2) snprintf(what, sizeof(what), "%s", fld[mk]);
                else snprintf(what, sizeof(what), "ids[%d]", mk - 2);
                LLAMA_LOG_WARN("IKF_CHAIN_BENCH FAIL: first mismatch round %d slot %d (seq %d) %s: B %d C %d\n", mr, ms,
                               seqs[(size_t) ms], what, recB[i], recC[i]);
            } else if (dB[0] != dC[0] || dB[1] != dC[1]) {
                LLAMA_LOG_WARN("IKF_CHAIN_BENCH FAIL: rounds identical, final conv digests differ (device 0 %s, device 1 %s)\n",
                               dB[0] == dC[0] ? "same" : "differs", dB[1] == dC[1] ? "same" : "differs");
            } else {
                LLAMA_LOG_WARN("IKF_CHAIN_BENCH PASS: %d rounds x %d slots bit-identical (ids, n_acc, positions, conv on both cards); "
                               "B %.3f vs C %.3f ms/round (host wall), C device %.3f ms/round\n", N, S, tb / N, tc_wall / N, (double) tc_dev / N);
            }
        } else {
            LLAMA_LOG_WARN("IKF_CHAIN_BENCH FAIL: the bench did not complete%s\n", c_err ? " (pass C exchange timeout)" : "");
        }

        // ---- DFT mode: host-driven replay of a batch-token table (pass B's structure), used by pass D (pass C's drafts) and pass F
        // (the session's drafts). btoks holds N rounds of Tc batch tokens (round r at r * Tc, slot s at s * W). From S0: one host
        // round per round with the given drafts (anchors from the host), its rows (n_acc, P, ids) into rec_out, the conv digests
        // after each round (the last round's into dig_out), the bench seqs' host state after the last round into sq_out, and the
        // round time (host wall, excluding the digests) into ms_out. The first round whose chained anchor differs from the host
        // anchor is left in anc_mr / anc_ms (-1 = none) for the caller to report.
        int anc_mr = -1, anc_ms = -1;
        auto replay = [&](const std::vector<int32_t> & btoks, std::vector<int32_t> & rec_out, uint64_t dig_out[2],
                          std::vector<Seq> & sq_out, double & ms_out) -> bool {
            rec_out.assign((size_t) N * S * RW, -1);
            dig_out[0] = 0;
            dig_out[1] = 0;
            sq_out.clear();
            ms_out = 0.0;
            anc_mr = -1;
            anc_ms = -1;
            std::vector<uint64_t> dr_all;
            double tms = 0.0;
            state_ok = restore();
            bool rok = state_ok;
            for (int s = 0; s < S; ++s) {
                anc[(size_t) s] = ids0[(size_t) (s * W + W - 1)];
                P[(size_t) s] = Pb[(size_t) s];
            }
            for (int r = 0; rok && r < N; ++r) {
                for (int s = 0; s < S; ++s) {
                    const int32_t * dr = btoks.data() + (size_t) r * Tc + (size_t) s * W;   // the chained batch of round r, slot s
                    if (dr[0] != anc[(size_t) s] && anc_mr < 0) {
                        anc_mr = r;
                        anc_ms = s;
                    }
                    btok[(size_t) (s * W)] = anc[(size_t) s];
                    std::memcpy(btok.data() + (size_t) s * W + 1, dr + 1, (size_t) (W - 1) * sizeof(int32_t));
                }
                const auto t0 = clk::now();
                rok = host_round(true, nacc);
                tms += ms_since(t0);
                for (int s = 0; rok && s < S; ++s) {
                    int32_t * rc = rec_out.data() + ((size_t) r * S + s) * RW;
                    rc[0] = nacc[(size_t) s];
                    rc[1] = P[(size_t) s];
                    std::memcpy(rc + 2, bids.data() + (size_t) s * W, (size_t) W * sizeof(int32_t));
                    anc[(size_t) s] = bids[(size_t) (s * W + nacc[(size_t) s])];
                    P[(size_t) s] += 1 + nacc[(size_t) s];
                }
                uint64_t h0 = 0, h1 = 0;
                rok = rok && digest(0, h0) && digest(1, h1);   // outside the round timing
                dr_all.push_back(h0);
                dr_all.push_back(h1);
            }
            if (rok && dr_all.size() >= 2) {
                dig_out[0] = dr_all[dr_all.size() - 2];
                dig_out[1] = dr_all[dr_all.size() - 1];
                for (int s = 0; s < S; ++s) sq_out.push_back(sq[(size_t) seqs[(size_t) s]]);
            }
            ms_out = tms;
            return rok;
        };

        // ---- DFT mode: pass D replays the chained drafts on the host path (pass B's structure) and compares with pass C ----
        if (ok && dft_on) {
            std::vector<int32_t> recD;
            uint64_t dD[2] = {};
            std::vector<Seq> sqD;
            double td = 0.0;
            ok = replay(drf, recD, dD, sqD, td);
            int accD = 0;
            for (size_t i = 0; i < recD.size(); i += RW) accD += std::max(0, recD[i]);
            if (anc_mr >= 0) {
                LLAMA_LOG_WARN("IKF_CHAIN_BENCH pass D: chained anchor differs from the host anchor (round %d slot %d); "
                               "its drafts are replayed anyway\n", anc_mr, anc_ms);
            }
            LLAMA_LOG_WARN("IKF_CHAIN_BENCH pass D (host-driven replay of the chained drafts): %s, %d rounds, %d of %d drafts accepted, "
                           "%.3f ms/round (host wall, synced per round), conv digests %016llx / %016llx\n", ok ? "ok" : "FAILED", N, accD,
                           N * S * (W - 1), N ? td / N : 0.0, (unsigned long long) dD[0], (unsigned long long) dD[1]);
            if (ok) {
                static const char * fld[2] = { "n_acc", "P" };
                int mr = -1, ms = -1, mk = -1;
                for (int r = 0; mr < 0 && r < N; ++r) {
                    for (int s = 0; mr < 0 && s < S; ++s) {
                        for (int k = 0; k < RW; ++k) {
                            const size_t i = ((size_t) r * S + s) * RW + k;
                            if (recD[i] != recC[i]) { mr = r; ms = s; mk = k; break; }
                        }
                    }
                }
                if (mr >= 0) {
                    const size_t i = ((size_t) mr * S + ms) * RW + mk;
                    char what[32];
                    if (mk < 2) snprintf(what, sizeof(what), "%s", fld[mk]);
                    else snprintf(what, sizeof(what), "ids[%d]", mk - 2);
                    LLAMA_LOG_WARN("IKF_CHAIN_BENCH DFT FAIL: first mismatch round %d slot %d (seq %d) %s: D %d C %d\n", mr, ms,
                                   seqs[(size_t) ms], what, recD[i], recC[i]);
                } else if (dD[0] != dC[0] || dD[1] != dC[1]) {
                    LLAMA_LOG_WARN("IKF_CHAIN_BENCH DFT FAIL: rounds identical, final conv digests differ (device 0 %s, device 1 %s)\n",
                                   dD[0] == dC[0] ? "same" : "differs", dD[1] == dC[1] ? "same" : "differs");
                } else {
                    LLAMA_LOG_WARN("IKF_CHAIN_BENCH DFT PASS: %d rounds x %d slots bit-identical (replay of the chained drafts: ids, n_acc, "
                                   "positions, conv on both cards); C %.3f ms/round vs D (host-driven) %.3f ms/round\n", N, S,
                                   tc_wall / N, td / N);
                }
            } else {
                LLAMA_LOG_WARN("IKF_CHAIN_BENCH DFT FAIL: pass D did not complete\n");
            }
        }

        // ---- DFT mode: chain_commit_host (sqC) vs the host path after pass D (sqD): n_past, hist, ends, step, valid snapshots ----
        if (dft_on && cmt_ok) {
            if (!ok) {
                LLAMA_LOG_WARN("IKF_CHAIN_BENCH chain_commit_host: not compared (pass D did not complete)\n");
            } else {
                std::vector<Seq> sqD;
                for (int s = 0; s < S; ++s) sqD.push_back(sq[(size_t) seqs[(size_t) s]]);
                auto snap_set = [](const Seq & x) {
                    std::vector<int32_t> v;
                    for (int32_t p : x.snap_pos) if (p != -1) v.push_back(p);
                    std::sort(v.begin(), v.end());
                    return v;
                };
                char m[256] = "";
                auto same = [&](int s) -> bool {
                    const Seq & a = sqC[(size_t) s], & b = sqD[(size_t) s];
                    const int q = seqs[(size_t) s];
                    if (a.n_past != b.n_past) {
                        snprintf(m, sizeof(m), "n_past slot %d (seq %d): C %d D %d", s, q, a.n_past, b.n_past);
                        return false;
                    }
                    if (a.hist != b.hist) {
                        size_t i = 0;
                        while (i < a.hist.size() && i < b.hist.size() && a.hist[i] == b.hist[i]) ++i;
                        snprintf(m, sizeof(m), "hist slot %d (seq %d): size C %zu D %zu, first difference at %zu", s, q, a.hist.size(),
                                 b.hist.size(), i);
                        return false;
                    }
                    if (a.ends != b.ends) {
                        size_t i = 0;
                        while (i < a.ends.size() && i < b.ends.size() && a.ends[i] == b.ends[i]) ++i;
                        snprintf(m, sizeof(m), "ends slot %d (seq %d): size C %zu D %zu, first difference at %zu", s, q, a.ends.size(),
                                 b.ends.size(), i);
                        return false;
                    }
                    if (a.step_start != b.step_start) {
                        snprintf(m, sizeof(m), "step_start slot %d (seq %d): C %d D %d", s, q, (int) a.step_start, (int) b.step_start);
                        return false;
                    }
                    if (a.step_len != b.step_len) {
                        snprintf(m, sizeof(m), "step_len slot %d (seq %d): C %d D %d", s, q, (int) a.step_len, (int) b.step_len);
                        return false;
                    }
                    const std::vector<int32_t> va = snap_set(a), vb = snap_set(b);
                    if (va != vb) {
                        size_t i = 0;
                        while (i < va.size() && i < vb.size() && va[i] == vb[i]) ++i;
                        snprintf(m, sizeof(m), "valid snapshot positions slot %d (seq %d): C %zu D %zu, sorted first difference at index %zu "
                                 "(C %d D %d, -1 = none)", s, q, va.size(), vb.size(), i, i < va.size() ? (int) va[i] : -1,
                                 i < vb.size() ? (int) vb[i] : -1);
                        return false;
                    }
                    return true;
                };
                bool eq = true;
                for (int s = 0; eq && s < S; ++s) eq = same(s);
                if (eq) {
                    LLAMA_LOG_WARN("IKF_CHAIN_BENCH chain_commit_host: match\n");
                } else {
                    LLAMA_LOG_WARN("IKF_CHAIN_BENCH chain_commit_host: MISMATCH %s\n", m);
                }
            }
        }

        // ---- pass E (dft_on only): the session API (chain_begin / chain_step / chain_read / chain_end) from S0 with pass C's
        // convention (inject_first, N rounds). Records, batch tokens, conv digests and the host state after chain_end must equal
        // pass C's. The IKF_TP_PK window is padded as pass C pads it, and the session starts from the same flags and ids as C.
        bool okE = ok && dft_on;
        std::vector<int32_t> recE((size_t) N * S * RW, -3), drfE((size_t) N * Tc, -3);
        uint64_t dE[2] = {};
        std::vector<Seq> sqE;
        double tE_wall = 0.0, tE_read = 0.0;
        if (okE) {
            static const bool pkE = [] {   // as pass C
                const char * a = std::getenv("IKF_TP_PK"), * b = std::getenv("IKF_TP_STREAM");
                return !(a && std::atoi(a) == 0) && !(b && std::atoi(b) != 0);
            }();
            const int padE = pkE ? (int) ((63 - (int) (tp2_pk_steps % 64) + 64) % 64) : 0;
            bool needE = false;
            for (int k = 1; pkE && k <= N; ++k) needE = needE || ((tp2_pk_steps + (unsigned long) k) % 64) == 63;
            for (int i = 0; needE && okE && i < padE; ++i) {
                okE = restore();
                for (int s = 0; s < S; ++s) {
                    btok[(size_t) (s * W)] = ids0[(size_t) (s * W + W - 1)];
                    for (int j = 1; j < W; ++j) btok[(size_t) (s * W + j)] = btok[(size_t) (s * W)];
                }
                okE = okE && host_round(false, nacc);
            }
            // S0 again, with the batch's ids in ids_ring and its flags (chain_begin reads them, pass C sets them the same way)
            okE = okE && restore() && tap_restore();
            std::memcpy(ids_ring, ids0.data(), (size_t) Tc * sizeof(int32_t));
            ids_ok = f0.ids_ok; dec_row0 = f0.dec_row0; ids_row0 = f0.ids_row0; ids_n = f0.ids_n; ids_half = f0.ids_half;
            cur_seq = f0.cur_seq; cur_multi = f0.cur_multi; cur_segall = f0.cur_segall; rec_steps = f0.rec_steps;
            cur_spill = f0.cur_spill; cur_segnt = f0.cur_segnt; cur_segfit = f0.cur_segfit; cur_stage = false;
            LOG = LOG0;
            lazy_on = false;
            std::vector<int32_t> sE((size_t) S), aE((size_t) S), nE((size_t) S, -1);
            for (int s = 0; s < S; ++s) {
                sE[(size_t) s] = seqs[(size_t) s];
                aE[(size_t) s] = ids0[(size_t) (s * W + W - 1)];
            }
            okE = okE && chain_begin(sE.data(), aE.data(), S, W, true, N);
            // the reads: round r - 1 after the enqueue of round r, then the last one
            auto read_one = [&](int r) -> bool {
                const int32_t * rp = nullptr, * bp = nullptr;
                const auto tr = clk::now();
                const bool rk = chain_read(r, &rp, &bp);
                tE_read += ms_since(tr);
                if (!rk) return false;
                std::memcpy(recE.data() + (size_t) r * S * RW, rp, (size_t) S * RW * sizeof(int32_t));
                std::memcpy(drfE.data() + (size_t) r * Tc, bp, (size_t) Tc * sizeof(int32_t));
                return true;
            };
            const auto tE0 = clk::now();
            for (int r = 0; okE && r < N; ++r) {
                okE = chain_step();
                if (okE && r > 0) okE = read_one(r - 1);
            }
            if (okE) okE = read_one(N - 1);
            if (chs.open) {
                const bool endE = chain_end(nE.data());
                okE = okE && endE;
            }
            tE_wall = ms_since(tE0);
            if (okE) {
                okE = digest(0, dE[0]) && digest(1, dE[1]);
                for (int s = 0; s < S; ++s) sqE.push_back(sq[(size_t) seqs[(size_t) s]]);
            }
        }
        if (okE) {
            // first difference against pass C: records, batch tokens, conv digests, host state (n_past, hist, ends, steps, snapshots)
            char m[256] = "";
            size_t bi = recE.size();
            for (size_t i = 0; i < recE.size(); ++i) {
                if (recE[i] != recC[i]) { bi = i; break; }
            }
            {   // diagnostic: the first batch-token (draft) difference, independent of the record comparison
                size_t d0 = drfE.size();
                for (size_t i = 0; i < drfE.size(); ++i) {
                    if (drfE[i] != drf[i]) { d0 = i; break; }
                }
                if (d0 < drfE.size()) {
                    LLAMA_LOG_WARN("IKF_CHAIN_BENCH pass E note: first batch-token difference round %d row %d: E %d C %d\n",
                                   (int) (d0 / Tc), (int) (d0 % Tc), drfE[d0], drf[d0]);
                } else {
                    LLAMA_LOG_WARN("IKF_CHAIN_BENCH pass E note: batch tokens (anchors + drafts) identical to pass C\n");
                }
            }
            if (bi < recE.size()) {
                const int r = (int) (bi / ((size_t) S * RW)), s = (int) ((bi / RW) % S), k = (int) (bi % RW);
                if (k < 2) snprintf(m, sizeof(m), "round %d slot %d (seq %d) %s: E %d C %d", r, s, seqs[(size_t) s], k == 0 ? "n_acc" : "P",
                                    recE[bi], recC[bi]);
                else snprintf(m, sizeof(m), "round %d slot %d (seq %d) ids[%d]: E %d C %d", r, s, seqs[(size_t) s], k - 2, recE[bi], recC[bi]);
            } else {
                size_t di = drfE.size();
                for (size_t i = 0; i < drfE.size(); ++i) {
                    if (drfE[i] != drf[i]) { di = i; break; }
                }
                if (di < drfE.size()) {
                    snprintf(m, sizeof(m), "batch tokens round %d row %d (slot %d): E %d C %d", (int) (di / Tc), (int) (di % Tc),
                             (int) ((di % Tc) / W), drfE[di], drf[di]);
                } else if (dE[0] != dC[0] || dE[1] != dC[1]) {
                    snprintf(m, sizeof(m), "conv digests differ (device 0 %s, device 1 %s)", dE[0] == dC[0] ? "same" : "differs",
                             dE[1] == dC[1] ? "same" : "differs");
                } else {
                    for (int s = 0; s < S && m[0] == '\0'; ++s) {
                        const Seq & a = sqC[(size_t) s], & b = sqE[(size_t) s];
                        const int q = seqs[(size_t) s];
                        if (a.n_past != b.n_past) snprintf(m, sizeof(m), "n_past slot %d (seq %d): C %d E %d", s, q, a.n_past, b.n_past);
                        else if (a.hist != b.hist) snprintf(m, sizeof(m), "hist slot %d (seq %d): size C %zu E %zu", s, q, a.hist.size(), b.hist.size());
                        else if (a.ends != b.ends) snprintf(m, sizeof(m), "ends slot %d (seq %d): size C %zu E %zu", s, q, a.ends.size(), b.ends.size());
                        else if (a.step_start != b.step_start || a.step_len != b.step_len)
                            snprintf(m, sizeof(m), "step slot %d (seq %d): start C %d E %d, len C %d E %d", s, q, (int) a.step_start,
                                     (int) b.step_start, (int) a.step_len, (int) b.step_len);
                        else {
                            std::vector<int32_t> va, vb;
                            for (int32_t p : a.snap_pos) if (p != -1) va.push_back(p);
                            for (int32_t p : b.snap_pos) if (p != -1) vb.push_back(p);
                            std::sort(va.begin(), va.end());
                            std::sort(vb.begin(), vb.end());
                            if (va != vb) snprintf(m, sizeof(m), "valid snapshot positions slot %d (seq %d): C %zu E %zu", s, q, va.size(), vb.size());
                        }
                    }
                }
            }
            LLAMA_LOG_WARN("IKF_CHAIN_BENCH pass E (session API): ok, %d rounds x %d slots, %.3f ms/round (host wall, first step to "
                           "chain_end), %.3f ms/round host read (chain_read), conv digests %016llx / %016llx\n", N, S,
                           tE_wall / N, tE_read / N, (unsigned long long) dE[0], (unsigned long long) dE[1]);
            if (m[0] == '\0') {
                LLAMA_LOG_WARN("IKF_CHAIN_BENCH pass E note: records, batch tokens, conv digests and host state identical to pass C\n");
            } else {
                LLAMA_LOG_WARN("IKF_CHAIN_BENCH pass E note: differs from pass C (drafter is not bit-deterministic between calls; "
                               "informational, not a failure): %s\n", m);
            }
        } else if (dft_on) {
            LLAMA_LOG_WARN("IKF_CHAIN_BENCH pass E (session API): FAILED (the session did not complete%s)\n",
                           !ok ? ": pass C or D did not complete" : "");
            LLAMA_LOG_WARN("IKF_CHAIN_BENCH SESSION FAIL: the session did not complete\n");
        }

        // ---- pass F (dft_on only): the session's own drafts (drfE) replayed host-driven from S0 (restore) must equal the session ----
        if (okE) {
            std::vector<int32_t> recF;
            uint64_t dF[2] = {};
            std::vector<Seq> sqF;
            double tF = 0.0;
            const bool okF = replay(drfE, recF, dF, sqF, tF);
            if (anc_mr >= 0) {
                LLAMA_LOG_WARN("IKF_CHAIN_BENCH pass F: session anchor differs from the host anchor (round %d slot %d); "
                               "its drafts are replayed anyway\n", anc_mr, anc_ms);
            }
            int accF = 0;
            for (size_t i = 0; i < recF.size(); i += RW) accF += std::max(0, recF[i]);
            char mf[256] = "";
            if (okF) {
                size_t bf = recF.size();
                for (size_t i = 0; i < recF.size(); ++i) {
                    if (recF[i] != recE[i]) { bf = i; break; }
                }
                if (bf < recF.size()) {
                    const int r = (int) (bf / ((size_t) S * RW)), s = (int) ((bf / RW) % S), k = (int) (bf % RW);
                    if (k < 2) snprintf(mf, sizeof(mf), "round %d slot %d (seq %d) %s: F %d E %d", r, s, seqs[(size_t) s],
                                        k == 0 ? "n_acc" : "P", recF[bf], recE[bf]);
                    else snprintf(mf, sizeof(mf), "round %d slot %d (seq %d) ids[%d]: F %d E %d", r, s, seqs[(size_t) s], k - 2,
                                  recF[bf], recE[bf]);
                } else if (dF[0] != dE[0] || dF[1] != dE[1]) {
                    snprintf(mf, sizeof(mf), "conv digests differ (device 0 %s, device 1 %s)", dF[0] == dE[0] ? "same" : "differs",
                             dF[1] == dE[1] ? "same" : "differs");
                } else {
                    for (int s = 0; s < S && mf[0] == '\0'; ++s) {
                        const Seq & a = sqE[(size_t) s], & b = sqF[(size_t) s];
                        const int q = seqs[(size_t) s];
                        if (a.n_past != b.n_past) snprintf(mf, sizeof(mf), "n_past slot %d (seq %d): E %d F %d", s, q, a.n_past, b.n_past);
                        else if (a.hist != b.hist) snprintf(mf, sizeof(mf), "hist slot %d (seq %d): size E %zu F %zu", s, q, a.hist.size(), b.hist.size());
                        else if (a.ends != b.ends) snprintf(mf, sizeof(mf), "ends slot %d (seq %d): size E %zu F %zu", s, q, a.ends.size(), b.ends.size());
                        else if (a.step_start != b.step_start || a.step_len != b.step_len)
                            snprintf(mf, sizeof(mf), "step slot %d (seq %d): start E %d F %d, len E %d F %d", s, q, (int) a.step_start,
                                     (int) b.step_start, (int) a.step_len, (int) b.step_len);
                    }
                }
            }
            const bool passF = okF && mf[0] == '\0';
            LLAMA_LOG_WARN("IKF_CHAIN_BENCH pass F (host-driven replay of the session's drafts): %s, %d rounds, %d of %d drafts accepted, "
                           "%.3f ms/round (host wall, synced per round), conv digests %016llx / %016llx\n", passF ? "ok" : "FAILED", N, accF,
                           N * S * (W - 1), N ? tF / N : 0.0, (unsigned long long) dF[0], (unsigned long long) dF[1]);
            if (passF) {
                LLAMA_LOG_WARN("IKF_CHAIN_BENCH SESSION PASS: %d rounds x %d slots bit-identical to the host-driven replay; "
                               "session %.3f ms/round (host wall), %.3f ms/round host read\n", N, S, tE_wall / N, tE_read / N);
            } else if (!okF) {
                LLAMA_LOG_WARN("IKF_CHAIN_BENCH SESSION FAIL: pass F did not complete\n");
            } else {
                LLAMA_LOG_WARN("IKF_CHAIN_BENCH SESSION FAIL: %s\n", mf);
            }
        }

        // ---- back to S0 for the caller ----
        state_ok = restore() && (!dft_on || tap_restore()) && dev_enter(0) &&
                   api.memcpy(LOG0, log_bk, (size_t) Tc * V * sizeof(float), 2, arenas[0].st) == 0 &&
                   api.stream_sync(arenas[0].st) == 0;
        std::memcpy(ids_ring, ids0.data(), (size_t) Tc * sizeof(int32_t));
        lazy_src = f0.lazy_src; lazy_dst = f0.lazy_dst; lazy_n = f0.lazy_n; lazy_row0 = f0.lazy_row0; lazy_on = f0.lazy_on;
        dev_rows_valid = f0.dev_rows_valid; scr_lazy = f0.scr_lazy; scr_lazy_done = f0.scr_lazy_done; scr_lazy_off = f0.scr_lazy_off;
        ids_ok = f0.ids_ok; dec_row0 = f0.dec_row0; ids_row0 = f0.ids_row0; ids_n = f0.ids_n; ids_half = f0.ids_half;
        cur_seq = f0.cur_seq; cur_multi = f0.cur_multi; cur_segall = f0.cur_segall; rec_steps = f0.rec_steps; cur_spill = f0.cur_spill;
        cur_segnt = f0.cur_segnt; cur_segfit = f0.cur_segfit; cur_stage = false;
        LOG = LOG0;
        release();
        state_ok = state_ok && set_view(0);
        if (!state_ok) {
            LLAMA_LOG_ERROR("IKF_CHAIN_BENCH: S0 restore failed: engine state lost\n");
            { IKF_FALSE_AT(); return false; }
        }
        return true;
    }

    // ---- state blob ----
    bool host_get(void * dst_host, const void * src_dev, size_t n, int dv = 0) {
        return dev_enter(dv) && api.memcpy(dst_host, src_dev, n, 1, arenas[dv].st) == 0 && api.stream_sync(arenas[dv].st) == 0;
    }
};

// ---- create / methods ----

std::unique_ptr<llama_inkling_fast> llama_inkling_fast::create(const llama_model & model, uint32_t n_ctx, uint32_t n_batch,
                                                               uint32_t n_seq) {
    (void) n_batch;
    const char * env = std::getenv("RDNA4_INKLING_FAST");
    if (!env || std::strcmp(env, "1") != 0) {
        return nullptr;
    }
    if (model.arch != LLM_ARCH_INKLING2_LOOP) {
        return nullptr;   // e.g. the DSpark drafter context: not an error
    }
    std::unique_ptr<llama_inkling_fast> self(new llama_inkling_fast());
    self->p.reset(new impl());
    auto fail = [&](const char * why) {
        LLAMA_LOG_ERROR("%s: inkling fast path disabled: %s\n", __func__, why);
        if (self->p && self->p->exps_released) {   // the expert buffer is gone: the generic graph would read freed weights
            GGML_ABORT("%s: %s (IKF_TP2_OWNBUF: the expert buffer was already released)", __func__, why);
        }
        if (self->p && self->p->dense_released) {   // IKF_VR_DENSEBUF: same for the dense attention buffer
            GGML_ABORT("%s: %s (IKF_VR_DENSEBUF: the dense attention buffer was already released)", __func__, why);
        }
        if (std::getenv("IKF_PIPE_SPLIT")) {   // the split is an explicit request: no silent fallback to the generic path
            LLAMA_LOG_ERROR("%s: IKF_PIPE_SPLIT is set: aborting\n", __func__);
            std::abort();
        }
        return std::unique_ptr<llama_inkling_fast>();
    };

    if (!model.tok_embd || !model.tok_embd->buffer) {
        return fail("token embedding is not loaded");
    }
    if (!model.output || !model.output->buffer) {
        return fail("output head is not loaded");
    }
    // token_embd is allowed on the host (handled by a CPU row gather); a host lm head needs its ML8 copy
    const ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(model.output->buffer);
    const bool host_head = ggml_backend_buft_is_host(buft);
    const char * e_h8 = std::getenv("IKF_HEAD_ML8");
    if (host_head && (!e_h8 || std::atoi(e_h8) == 0)) {
        return fail("output.weight on the host needs IKF_HEAD_ML8=1");
    }
    // the device comes from the lm head, or from output_norm (a device tensor) when the head is on the host
    const ggml_tensor * dev_w = host_head ? model.output_norm : model.output;
    if (!dev_w || !dev_w->buffer) {
        return fail("no device weight to take the backend from");
    }
    const ggml_backend_buffer_type_t dbuft = ggml_backend_buffer_get_type(dev_w->buffer);
    if (ggml_backend_buft_is_host(dbuft)) {
        return fail("weights are on the host");
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(dbuft);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (!reg) {
        return fail("no backend registry for the weight device");
    }

    impl & s = *self->p;
    s.model = &model;
    s.reg = reg;
    s.head_host = host_head;

    auto get = [&](const char * name) { return ggml_backend_reg_get_proc_address(reg, name); };
#define IKF_BIND(field, type, name)                                  \
    do {                                                             \
        void * fp = get(name);                                       \
        if (!fp) return fail("kernel missing: " name);               \
        s.api.field = sym<type>(fp);                                 \
    } while (0)
    IKF_BIND(gemv_multi, bool (*)(const ikf_seg *, int, int, void *), "ikf_gemv_multi");
    IKF_BIND(gemm_bf16, bool (*)(const void *, int, int, const float *, int, float *, int, int, int, void *, size_t, void *), "ikf_gemm_bf16");
    if (void * fp = get("ikf_cvt_bf16")) s.api.cvt_bf16 = sym<bool (*)(const float *, int, int, int, uint16_t *, void *)>(fp);
    if (void * fp = get("rfp_rec_begin")) s.api.rec_begin = sym<bool (*)(void)>(fp);
    if (void * fp = get("rfp_rec_end")) s.api.rec_end = sym<void * (*)(void)>(fp);
    if (void * fp = get("rfp_prog_free")) s.api.prog_free = sym<void (*)(void *)>(fp);
    if (void * fp = get("ikf_prog_launch")) s.api.prog_launch = sym<bool (*)(void *, void *)>(fp);
    if (void * fp = get("rfp_rec_begin_seg")) s.api.seg_rec_begin = sym<bool (*)(bool (*)(const void *, void *))>(fp);
    if (void * fp = get("rfp_rec_begin_replay")) s.api.seg_replay_begin = sym<bool (*)(const void *, bool (*)(const void *, void *))>(fp);
    if (void * fp = get("rfp_rec_seg_flush")) s.api.seg_flush = sym<bool (*)(void *)>(fp);
    if (void * fp = get("rfp_rec_end_seg")) s.api.seg_rec_end = sym<void * (*)(void)>(fp);
    if (void * fp = get("rfp_rec_end_replay")) s.api.seg_replay_end = sym<bool (*)(void)>(fp);
    if (void * fp = get("rfp_seglist_free")) s.api.seg_list_free = sym<void (*)(void *)>(fp);
    if (void * fp = get("ikf_light_launch")) s.api.light_launch = sym<bool (*)(const void *, void *)>(fp);
    if (void * fp = get("ikf_seg_pre")) s.api.seg_pre = sym<bool (*)(void *)>(fp);
    if (void * fp = get("ikf_seg_post")) s.api.seg_post = sym<void (*)(void *)>(fp);
    if (void * fp = get("ikf_qkv_prep")) s.api.qkv_prep = sym<int (*)(const ikf_seg *, int, const int *, const int *, int, const ikf_attn_prep_args *, void *)>(fp);
    if (void * fp = get("rfp_gemv_wmma")) s.api.gemv_wmma = sym<bool (*)(const ikf_seg *, int, int, void *)>(fp);
    if (void * fp = get("ikf_moe_dedup")) s.api.moe_dedup = sym<bool (*)(int, const uint8_t * const *, const uint8_t * const *, const float *, const float *, int, int, int, float, float, float *, float *, int, int, void *)>(fp);
    if (void * fp = get("ikf_moe_wmma")) s.api.moe_wmma = sym<bool (*)(int, const uint8_t * const *, const uint8_t * const *, const float *, const float *, int, int, int, float, float, float *, int, int, void *)>(fp);
    if (void * fp = get("ikf_ml8_repack")) s.api.ml8_repack = sym<bool (*)(void *, int, int, void *, void *)>(fp);
    if (void * fp = get("ikf_expert_prefetch")) s.api.pf_prefetch = sym<bool (*)(const int32_t *, int, int, int, int, int, const uint8_t *, int64_t, int64_t, const uint8_t *, int64_t, int64_t, unsigned *, int, void *)>(fp);
    if (void * fp = get("ikf_event_new")) s.api.ev_new = sym<void * (*)(void)>(fp);
    if (void * fp = get("ikf_event_free")) s.api.ev_free = sym<void (*)(void *)>(fp);
    if (void * fp = get("ikf_event_record")) s.api.ev_record = sym<bool (*)(void *, void *)>(fp);
    if (void * fp = get("ikf_event_wait")) s.api.ev_wait = sym<bool (*)(void *, void *)>(fp);
    if (void * fp = get("ikf_argmax_rows")) s.api.argmax_rows = sym<bool (*)(const float *, int, int, int32_t *, int32_t *, void *)>(fp);
    // IKF_CHAIN (optional; null = the chain bench is off, logged when IKF_CHAIN_BENCH asks for it)
    if (void * fp = get("ikf_hs_push")) s.api.hs_push = sym<bool (*)(const float *, int, int, int, int, void *, void *)>(fp);
    if (void * fp = get("ikf_hs_merge")) s.api.hs_merge = sym<bool (*)(const float *, int, int, int, const void *, int32_t *, unsigned int *, void *)>(fp);
    if (void * fp = get("ikf_hs_reset")) s.api.hs_reset = sym<bool (*)(void *)>(fp);
    if (void * fp = get("ikf_chain_accept")) s.api.chain_accept = sym<bool (*)(const int32_t *, const int32_t *, int32_t *, const int32_t *, int, int, int, int, int32_t *, void *)>(fp);
    if (void * fp = get("ikf_chain_build")) s.api.chain_build = sym<bool (*)(const int32_t *, int32_t *, int32_t *, const void *, size_t, uint16_t *, int32_t *, int, int, int, void *)>(fp);
    if (void * fp = get("ikf_chain_rewind")) s.api.chain_rewind = sym<bool (*)(float *, const float *, float *, const int32_t *, size_t, int, int, int, int, void *)>(fp);
    if (void * fp = get("ikf_chain_oracle")) s.api.chain_oracle = sym<bool (*)(int32_t *, const int32_t *, int, int, int, int, int, void *)>(fp);
    if (void * fp = get("ikf_chain_tev_new")) s.api.chain_tev_new = sym<void * (*)(void)>(fp);
    if (void * fp = get("ikf_chain_tev_ms")) s.api.chain_tev_ms = sym<int (*)(void *, void *, float *)>(fp);
    if (void * fp = get("ikf_chain_host_map")) s.api.chain_host_map = sym<void * (*)(void *, size_t, int *)>(fp);
    if (void * fp = get("ikf_chain_host_devptr")) s.api.chain_host_devptr = sym<void * (*)(void *)>(fp);
    if (void * fp = get("ikf_chain_host_unmap")) s.api.chain_host_unmap = sym<void (*)(void *, int)>(fp);
    if (void * fp = get("ikf_chain_keys")) s.api.chain_keys = sym<bool (*)(const int32_t *, const uint64_t *, int, int, uint64_t *, void *)>(fp);
    if (void * fp = get("ikf_chain_hist")) s.api.chain_hist = sym<bool (*)(int32_t *, const int32_t *, int32_t *, int32_t *, size_t, int, int, void *)>(fp);
    if (void * fp = get("ikf_chain_lookup")) s.api.chain_lookup = sym<bool (*)(int32_t *, const int32_t *, const int32_t *, size_t, int, int, int, int, int32_t *, const float *, int, void *)>(fp);
    if (void * fp = get("ikf_chain_sample")) {
        s.api.chain_sample = sym<bool (*)(const float *, int64_t, int, int, const void *, const uint64_t *, int32_t *, void *)>(fp);
    }
    if (void * fp = get("ikf_gumbel_rows")) s.api.gumbel_rows = sym<bool (*)(const float *, int, int, const int32_t *, const float *, const uint64_t *, const int32_t *, int, int32_t *, void *)>(fp);
    if (void * fp = get("ikf_reject_rows")) s.api.reject_rows = sym<bool (*)(const float *, int, int, const int32_t *, const float *, const uint64_t *, const int32_t *, const int32_t *, int, float *, void *)>(fp);
    if (void * fp = get("ikf_rt_event_sync")) s.api.ev_sync = sym<int (*)(void *)>(fp);
    if (void * fp = get("ikf_ml8_to_bf16")) s.api.ml8_to_bf16 = sym<bool (*)(const void *, int, int, uint16_t *, void *)>(fp);
    if (void * fp = get("ikf_ml8_quantize_bf16")) s.api.ml8_quantize = sym<bool (*)(const void *, int, int, void *, void *)>(fp);
    if (void * fp = get("ikf_gemm_bf16_x16")) s.api.gemm_bf16_x16 = sym<bool (*)(const void *, int, int, const uint16_t *, int, float *, int, int, int, void *)>(fp);
    if (void * fp = get("ikf_ctrl_gfo")) s.api.ctrl_gfo = sym<bool (*)(const uint16_t *, int, const uint16_t * const *, const uint16_t * const *, int, const float *, const float *, float *,
                     const float *, const float *, const float *, float *, float, int, int, int, int, void *)>(fp);
    if (void * fp = get("ikf_gemm_bf16_x16_o16")) s.api.gemm_bf16_x16_o16 = sym<bool (*)(const void *, int, int, const uint16_t *, int, uint16_t *, int, int, void *)>(fp);
    IKF_BIND(gemm_ws, size_t (*)(int, int, int), "ikf_gemm_ws_bytes");
    IKF_BIND(mix_rms, bool (*)(const float * const *, int, const float *, int, float * const *, float * const *, const float * const *, float, int, int, void *), "ikf_mix_rms");
    IKF_BIND(loop_messages, bool (*)(const float * const *, int, const float * const *, int, float *, int, int, void *), "ikf_loop_messages");
    IKF_BIND(ctrl_pair, bool (*)(const float *, const float *, float *, int, int, void *), "ikf_ctrl_pair");
    IKF_BIND(ctrl_blend, bool (*)(const float *, const float *, const float *, const float *, float *, const float *, float *, float, int, int, void *), "ikf_ctrl_blend");
    IKF_BIND(mix_pair, bool (*)(const float * const *, int, const float *, int, const float *, float * const *, float *, int, int, void *), "ikf_mix_pair");
    IKF_BIND(post_mix, bool (*)(const float *, const float *, float *, int, int, int, const float *, float *, float *, const float * const *, int, const float *, int, const float *, float * const *, float * const *, const float * const *, float *, float, const int32_t *, size_t, int, int, void *), "ikf_post_mix_ms");
    if (void * fp = get("ikf_wo_post_mix")) s.api.wo_post_mix = sym<int (*)(const ikf_seg *, int, const float *, const float *, float *, int, int, int, const float *, float *, float *, const float * const *, int, const float *, int, const float *, float * const *, float * const *, const float * const *, float *, float, const int32_t *, size_t, int, int, float *, size_t, size_t, void *)>(fp);   // IKF_WO_PMA (optional)
    if (void * fp = get("ikf_post_mix_cs")) s.api.post_mix_cs = sym<bool (*)(const float *, const float *, float *, int, int, int, const float *, float *, float *, const float * const *, int, const float *, int, const float *, float * const *, float * const *, const float * const *, float *, float, const int32_t *, size_t, int, int, float *, size_t, size_t, void *)>(fp);   // IKF_CONV_FOLD (optional)
    IKF_BIND(ctrl_blend3, bool (*)(const float *, const float *, const float *, const float *, float *, const float * const *, float *, float, int, int, void *), "ikf_ctrl_blend3");
    IKF_BIND(router, bool (*)(const float *, const float *, float *, const float *, int, int, float, int32_t *, float *, const uint8_t *, int64_t, const uint8_t *, int64_t, const uint8_t **, const uint8_t **, int, int, void *), "ikf_router");
    IKF_BIND(attn_prep, bool (*)(const ikf_attn_prep_args *, int, void *), "ikf_attn_prep");
    IKF_BIND(post_conv, bool (*)(const float *, const float *, float *, int, int, int, const float *, float *, const int32_t *, size_t, int, int, void *), "ikf_post_conv_ms");
    if (void * fp = get("ikf_conv_steps")) s.api.conv_steps = sym<bool (*)(const float *, int, int, int, int, const float *, size_t, float *, size_t, size_t, const int32_t *, int, void *)>(fp);
    if (void * fp = get("ikf_conv_steps2")) s.api.conv_steps2 = sym<bool (*)(const float *, const float *, int, int, int, const float *, size_t, float *, size_t, size_t, const int32_t *, int, void *)>(fp);
    if (void * fp = get("ikf_ctrl_fused2")) s.api.ctrl_fused2 = sym<bool (*)(int, const float *, const float *, const float *, float *, float *, float *, const float * const *, const void * const *, const void * const *, const void * const *, int, const float *, float *, int64_t, float, int, int, int, void *)>(fp);
    if (void * fp = get("ikf_ctrl_fused")) s.api.ctrl_fused = sym<bool (*)(int, const float *, const float *, const float *, float *, float *, float *, const float * const *, const void * const *, const void * const *, const void * const *, int, const float *, float *, int64_t, float, int, int, int, void *)>(fp);
    IKF_BIND(route, bool (*)(const float *, const float *, int, int, float, int32_t *, float *, const uint8_t *, int64_t, const uint8_t *, int64_t, const uint8_t **, const uint8_t **, int, void *), "ikf_route");
    IKF_BIND(softcap, bool (*)(float *, int, int, float, int, void *), "ikf_softcap");
    // IKF_HEAD_SCREEN (optional): absent kernels turn the screen off (screen_setup)
    if (void * fp = get("ikfs_build")) s.api.scr_build = sym<bool (*)(const void *, int, int, void *, void *, void *, unsigned *, void *)>(fp);
    if (void * fp = get("ikfs_xprep")) s.api.scr_xprep = sym<bool (*)(const float *, int, int, float *, unsigned *, int *, int *, void *)>(fp);
    if (void * fp = get("ikfs_proxy")) s.api.scr_proxy = sym<bool (*)(const void *, const void *, const void *, const float *, const float *, int, int, int, float, float, void *, unsigned *, void *)>(fp);
    if (void * fp = get("ikfs_cand")) s.api.scr_cand = sym<bool (*)(const void *, int, int, float, const unsigned *, int *, int *, int *, int *, void *)>(fp);
    if (void * fp = get("ikfs_gather")) s.api.scr_gather = sym<bool (*)(const void *, int, int, const int *, const int *, void *, void *)>(fp);
    if (void * fp = get("ikfs_argmax")) s.api.scr_argmax = sym<bool (*)(const float *, int, float, const int *, const int *, const int *, const int *, const float *, int, int *, int *, void *)>(fp);
    if (void * fp = get("ikfs_rp")) s.api.scr_rp = sym<int (*)(void)>(fp);
    IKF_BIND(attn, bool (*)(const ikf_attn_args *, int, int, void *), "ikf_attn");
    IKF_BIND(attn_ws, size_t (*)(int, int, int, int), "ikf_attn_ws_bytes");
    // IKF_KV_SPILL (optional here; create refuses IKF_KV_SPILL_C1 when one is missing)
    if (void * fp = get("ikf_attn_part1")) s.api.attn_part1 = sym<bool (*)(const ikf_attn_args *, int, int, void *)>(fp);
    if (void * fp = get("ikf_attn_part2")) s.api.attn_part2 = sym<bool (*)(const ikf_attn_args *, int, int, void *)>(fp);
    if (void * fp = get("ikf_attn_partial")) s.api.attn_partial = sym<bool (*)(const ikf_attn_args *, int, int, float *, float *, void *)>(fp);
    if (void * fp = get("ikf_attn_ws_bytes_part")) s.api.attn_ws_part = sym<size_t (*)(int, int, int, int)>(fp);
    if (void * fp = get("ikf_spill_signal")) s.api.spill_signal = sym<int (*)(unsigned *, const unsigned *, unsigned, void *)>(fp);
    if (void * fp = get("ikf_spill_wait")) s.api.spill_wait = sym<int (*)(const unsigned *, const unsigned *, unsigned, unsigned *, void *)>(fp);
    IKF_BIND(kv_init, bool (*)(int, int, int, int), "ikf_kv_init");
    IKF_BIND(kv_lut, const uint8_t * (*)(int, int), "ikf_kv_lut");
    IKF_BIND(moe_gate_up, bool (*)(int, const uint8_t * const *, const float *, const float *, int, int, int, float, float, float *, int, void *), "ikf_moe_gate_up");
    IKF_BIND(moe_down, bool (*)(int, const uint8_t * const *, const float *, int, int, int, float *, int, int, void *), "ikf_moe_down");
    IKF_BIND(moe_grouped, bool (*)(int, const uint8_t * const *, const uint8_t * const *, const float *, const float *, int, int, int, float, float, float *, float *, int, int, void *), "ikf_moe_grouped");
    {
        const char * kvenv = std::getenv("IKF_KV");
        if (kvenv && std::strcmp(kvenv, "bf16") == 0) {
            s.kv_fmt = IKF_KV_BF16;
        } else if (!kvenv || !*kvenv || std::strcmp(kvenv, "ml8_4") == 0) {
            s.kv_fmt = IKF_KV_ML8_4;
        } else {
            return fail("IKF_KV must be ml8_4 (default) or bf16");
        }
        const char * scenv = std::getenv("IKF_KV_SCALES");
        if (!scenv || !*scenv || std::strcmp(scenv, "2") == 0) {
            s.kv_sc = 2;      // one fp16 scale per 128-value kv head: 164-B blocks, 656-B rows
        } else if (std::strcmp(scenv, "1") == 0) {
            s.kv_sc = 1;      // legacy: one fp16 scale per 256 values: 162-B blocks, 648-B rows
        } else {
            return fail("IKF_KV_SCALES must be 2 (default) or 1");
        }
    }
    IKF_BIND(embed_norm, bool (*)(const void *, const int32_t *, const float *, float *, int, int, float, void *), "ikf_embed_norm");
    IKF_BIND(rmsnorm, bool (*)(const float *, const float *, float *, int, int, float, void *), "ikf_rmsnorm");
    if (void * fp = get("ikf_rmsnorm_cp")) s.api.rmsnorm_cp = sym<bool (*)(const float *, const float *, float *, int, int, float, float *, void *)>(fp);
    IKF_BIND(gather, bool (*)(const float *, const int32_t *, float *, int, int, void *), "ikf_gather_rows");
    IKF_BIND(situ, bool (*)(const float *, const float *, float *, int64_t, int, float, float, void *), "ikf_situ");
    IKF_BIND(moe_combine, bool (*)(const float *, float *, int, int, int, int, void *), "ikf_moe_combine");
    if (void * fp = get("rfp_moe_defer_next")) s.api.moe_defer = sym<bool (*)(int)>(fp);
    if (void * fp = get("rfp_moe_flush_combine")) s.api.moe_flush = sym<bool (*)(void)>(fp);
    if (void * fp = get("rfp_moe_check_abort_async")) s.api.moe_abort_async = sym<int (*)(void *)>(fp);
    if (void * fp = get("rfp_moe_check_abort_read")) s.api.moe_abort_read = sym<int (*)(void *, unsigned int *, unsigned int *, unsigned int *, unsigned int *)>(fp);
    if (void * fp = get("rfp_tok_wait")) s.api.tok_wait = sym<void (*)(int, void *)>(fp);
    if (void * fp = get("rfp_tok_record")) s.api.tok_record = sym<void (*)(int, void *)>(fp);
    if (void * fp = get("rfp_tok_batch_lock")) s.api.tok_batch_lock = sym<void (*)(void)>(fp);
    if (void * fp = get("rfp_tok_batch_unlock")) s.api.tok_batch_unlock = sym<void (*)(void)>(fp);
    if (void * fp = get("rfp_tok_engines")) {
        s.api.tok_engines = sym<void (*)(int)>(fp);
        s.api.tok_engines(1);
        s.tok_counted = true;
    }
    if (void * fp = get("rfp_moe_per_stream_ctr")) {
        // more than one engine in this process (this one included): the fused MoE queue counters become per stream
        auto f = sym<void (*)(int)>(fp);
        std::lock_guard<std::mutex> lock(g_segtok.mu);
        if (f && g_segtok.engines >= 2) f(1);
    }
    IKF_BIND(rt_malloc, void * (*)(size_t), "ikf_rt_malloc");
    if (void * fp = get("ikf_rt_set_device")) s.api.rt_set_device = sym<int (*)(int)>(fp);
    if (void * fp = get("ikf_rt_get_device")) s.api.rt_get_device = sym<int (*)(void)>(fp);
    if (void * fp = get("ikf_xdev_slot_bytes")) s.api.xdev_slot_bytes = sym<size_t (*)(int, int, int)>(fp);
    if (void * fp = get("ikf_xdev_alloc_slot")) s.api.xdev_alloc_slot = sym<void * (*)(size_t)>(fp);
    if (void * fp = get("ikf_xdev_send")) {
        s.api.xdev_send = sym<int (*)(const float * const *, int, int, int, void *, unsigned, void *)>(fp);
    }
    if (void * fp = get("ikf_xdev_recv")) {
        s.api.xdev_recv = sym<int (*)(float * const *, int, int, int, const void *, unsigned, unsigned *, void *)>(fp);
    }
    if (void * fp = get("ikf_xdev_copy_peer")) s.api.xdev_copy_peer = sym<int (*)(void *, const void *, size_t, void *)>(fp);
    if (void * fp = get("ikf_moe_wmma_x")) {
        s.api.moe_wmma_x = sym<bool (*)(int, const uint8_t * const *, const uint8_t * const *, const float *, const float *, int,
                                        int, int, float, float, float *, int, int, void *, int, const int32_t *, int, int)>(fp);
    }
    if (void * fp = get("ikf_xsplit_dev1")) {
        s.api.xs_dev1 = sym<int (*)(const int32_t *, const float *, const float *, float *, float *, int, size_t, const uint8_t *,
                                    const uint8_t *, size_t, size_t, int, const uint8_t **, const uint8_t **, void *)>(fp);
    }
    if (void * fp = get("ikf_xdev_pull")) s.api.xdev_pull = sym<int (*)(float * const *, int, int, int, const void *, void *)>(fp);
    if (void * fp = get("ikf_tp_tables")) {
        s.api.tp_tables = sym<int (*)(const int32_t *, const float *, float *, const uint8_t *, const uint8_t *, size_t, size_t,
                                      int, int, const uint8_t **, const uint8_t **, void *)>(fp);
    }
    if (void * fp = get("ikf_tp_encode")) s.api.tp_encode = sym<int (*)(const float *, int, int, void *, unsigned, void *)>(fp);
    if (void * fp = get("ikf_tp_xchg_units")) s.api.tp_xchg_units = sym<size_t (*)(int, int)>(fp);
    if (void * fp = get("ikf_tp_seq_bump")) s.api.tp_seq_bump = sym<int (*)(unsigned *, unsigned, void *)>(fp);
    if (void * fp = get("rfp_moe_tp_stream_next")) s.api.moe_tp_stream = sym<bool (*)(void *, void *, const unsigned *, unsigned, unsigned)>(fp);
    if (void * fp = get("ikf_tp_push_agent")) s.api.tp_push_agent = sym<int (*)(const void *, void *, unsigned, const unsigned *, unsigned, unsigned *, int, void *)>(fp);
    if (void * fp = get("ikf_tp_recv")) s.api.tp_recv = sym<int (*)(int, const void *, const void *, void *, float *, int, int, const unsigned *, unsigned, unsigned *, int, unsigned long long *, void *)>(fp);
    if (void * fp = get("ikf_tp_xchg")) s.api.tp_xchg = sym<int (*)(int, const float *, void *, void *, const void *, void *, float *, float *, float *, int, int, const unsigned *, unsigned, unsigned *, int, unsigned long long *, void *)>(fp);
    {
        const char * kn[6] = { "ikf_kst_set_small", "ikf_kst_set_attn", "ikf_kst_set_gemv", "ikf_kst_set_xdev", "rfp_kst_set_moe", "rfp_kst_set_gemv" };
        for (int i = 0; i < 6; ++i) if (void * fp = get(kn[i])) s.api.kst_set[i] = sym<int (*)(void *)>(fp);
    }
    if (void * fp = get("ikf_tp_clk_src")) s.api.tp_clk_src = sym<int (*)(void *, unsigned long long, void *)>(fp);
    if (void * fp = get("ikf_tp_clk_probe")) s.api.tp_clk_probe = sym<int (*)(void *, unsigned long long, int, long long *, void *)>(fp);
    if (void * fp = get("ikf_tp_xchg_moe")) s.api.tp_xchg_moe = sym<int (*)(int, const float *, void *, void *, const void *, void *, float *, float *, float *, int, int, const unsigned *, unsigned, unsigned *, int, unsigned long long *, void *)>(fp);
    if (void * fp = get("ikf_rt_stream_create_hi")) s.api.stream_create_hi = sym<void * (*)(int *)>(fp);
    if (void * fp = get("ikf_dma_init")) s.api.dma_init = sym<int (*)(void)>(fp);
    if (void * fp = get("ikf_dma_pool")) s.api.dma_pool = sym<int (*)(int)>(fp);
    if (void * fp = get("ikf_dma_reset")) s.api.dma_reset = sym<void (*)(void)>(fp);
    if (void * fp = get("ikf_dma_release")) s.api.dma_release = sym<int (*)(int, void *)>(fp);
    if (void * fp = get("ikf_dma_copy")) s.api.dma_copy = sym<int (*)(void *, const void *, size_t, int, int, int)>(fp);
    if (void * fp = get("ikf_dma_alloc_fine")) s.api.dma_alloc_fine = sym<void * (*)(int, size_t)>(fp);
    if (void * fp = get("ikf_dma_prof")) s.api.dma_prof = sym<int (*)(int, unsigned long long *)>(fp);
    if (void * fp = get("ikf_dma_copy_time")) s.api.dma_copy_time = sym<int (*)(int, unsigned long long *, unsigned long long *)>(fp);
    if (void * fp = get("ikf_tp_pp_enc")) s.api.tp_pp_enc = sym<int (*)(const float *, void *, int, int, const unsigned *, const float *, int, int, int, unsigned long long *, unsigned, void *)>(fp);
    if (void * fp = get("ikf_tp_pp_enc_rel")) s.api.tp_pp_enc_rel = sym<int (*)(const float *, void *, int, int, const unsigned *, const float *, int, int, int, unsigned long long *, int, unsigned, void *)>(fp);
    if (void * fp = get("ikf_tp_pp_xfer")) s.api.tp_pp_xfer = sym<int (*)(const void *, void *, const void *, void *, int, int, const unsigned *, unsigned *, int, unsigned long long *, void *)>(fp);
    if (void * fp = get("ikf_tp_pp_dec")) s.api.tp_pp_dec = sym<int (*)(const void *, const void *, float *, int, int, const unsigned *, unsigned *, int, unsigned long long *, unsigned, void *)>(fp);
    if (void * fp = get("ikf_tp_decode_add")) s.api.tp_decode_add = sym<int (*)(const void *, float *, int, int, void *)>(fp);
    if (void * fp = get("ikf_rt_enable_peer")) s.api.rt_enable_peer = sym<int (*)(int)>(fp);
    if (void * fp = get("ikf_rt_ptr_device")) s.api.rt_ptr_device = sym<int (*)(const void *)>(fp);
    if (void * fp = get("ikf_rt_take_last_error")) s.api.rt_take_last_error = sym<int (*)(void)>(fp);
    g_ikf_rt_last_err = s.api.rt_take_last_error;
    if (void * fp = get("ikf_rt_stream_capture_status")) s.api.rt_stream_capture_status = sym<int (*)(void *)>(fp);
    if (void * fp = get("ikf_rt_error_name")) s.api.rt_error_name = sym<const char * (*)(int)>(fp);
    if (void * fp = get("ikf_rt_mem_info")) s.api.mem_info = sym<void (*)(size_t *, size_t *)>(fp);
    IKF_BIND(rt_free, void (*)(void *), "ikf_rt_free");
    IKF_BIND(rt_host_malloc, void * (*)(size_t), "ikf_rt_host_malloc");
    IKF_BIND(rt_host_free, void (*)(void *), "ikf_rt_host_free");
    IKF_BIND(stream_create, void * (*)(void), "ikf_rt_stream_create");
    IKF_BIND(stream_destroy, void (*)(void *), "ikf_rt_stream_destroy");
    IKF_BIND(stream_sync, int (*)(void *), "ikf_rt_stream_sync");
    IKF_BIND(memcpy, int (*)(void *, const void *, size_t, int, void *), "ikf_rt_memcpy");
    if (void * fp = get("ikf_rt_memcpy2d")) s.api.memcpy2d = sym<int (*)(void *, size_t, const void *, size_t, size_t, size_t, void *)>(fp);
    IKF_BIND(memset, int (*)(void *, int, size_t, void *), "ikf_rt_memset");
    IKF_BIND(graph_begin, int (*)(void *), "ikf_rt_graph_begin");
    IKF_BIND(graph_end, void * (*)(void *), "ikf_rt_graph_end");
    IKF_BIND(graph_launch, int (*)(void *, void *), "ikf_rt_graph_launch");
    IKF_BIND(graph_free, void (*)(void *), "ikf_rt_graph_free");
    IKF_BIND(radiance_moe, bool (*)(const float *, int64_t, int64_t, bool, const int *, int, int, int, const void *, int64_t, const float *, float *, int, int, void *, size_t, void *), "rdna4_gemm_nvfp4_radiance_moe");
    IKF_BIND(radiance_ws, size_t (*)(int, int, int, int, int, int), "rdna4_nvfp4_radiance_moe_ws_bytes");
    IKF_BIND(ml8_moe, bool (*)(const float *, int64_t, int64_t, bool, const int *, int, int, int, const void *, int64_t, const float *, float *, int, int, void *, size_t, void *), "rdna4_gemm_ml8fp8_moe");
    // optional: LDS-tiled prefill MoE kernels (used for T > IKF_MOE_PF_T, default 128)
    if (void * fp = get("rdna4_gemm_nvfp4_radiance_moe_prefill_situ")) s.api.radiance_moe_pf_situ = sym<bool (*)(const float *, const float *, float, float, const int *, int, int, int, const void *, int64_t, float *, int, int, void *, size_t, void *)>(fp);
    if (void * fp = get("rdna4_gemm_nvfp4_radiance_moe_prefill")) s.api.radiance_moe_pf = sym<bool (*)(const float *, int64_t, int64_t, bool, const int *, int, int, int, const void *, int64_t, const float *, float *, int, int, void *, size_t, void *)>(fp);
    if (void * fp = get("rdna4_nvfp4_radiance_pf_ws_bytes")) s.api.pf_ws = sym<size_t (*)(int, int, int, int, int)>(fp);
    if (void * fp = get("rdna4_gemm_ml8fp8_moe_prefill")) s.api.ml8_moe_pf = sym<bool (*)(const float *, int64_t, int64_t, bool, const int *, int, int, int, const void *, int64_t, const float *, float *, int, int, void *, size_t, void *)>(fp);
    if (void * fp = get("ikf_wire_roundtrip")) s.api.wire_rt = sym<bool (*)(float *, int, int64_t, int, int, void *)>(fp);
    if (ikf_wire_codec() < 0 || ikf_wire_scope() < 0 || ikf_wire_phase() < 0) {
        return fail("IKF_WIRE_EMU must be none|ml8_4|ml8_6|ml8_8|q8_0|ml16_12|bf16|fp16, IKF_WIRE_EMU_SCOPE attn|all, IKF_WIRE_EMU_PHASE prefill|decode|both");
    }
    if (ikf_wire_codec() > 0 && !s.api.wire_rt) return fail("IKF_WIRE_EMU needs ikf_wire_roundtrip");
    IKF_BIND(ml8_ws, size_t (*)(int, int, int, int, int, int), "rdna4_ml8fp8_moe_ws_bytes");
#undef IKF_BIND

    if (ikf_mem_log()) {
        size_t fr = 0, dt = 0;
        if (s.api.mem_info) s.api.mem_info(&fr, &dt);
        LLAMA_LOG_WARN("IKF_MEM engine init start: free %.1f MiB\n", (double) fr / (1024.0 * 1024.0));
    }

    // ---- model checks and layer table ----
    const auto & hp = model.hparams;
    const auto & m  = static_cast<const llama_model_inkling2_loop &>(model);

    auto need_f32 = [&](const ggml_tensor * t, const char * what, int il) {
        if (!t || t->type != GGML_TYPE_F32) {
            LLAMA_LOG_ERROR("%s: inkling fast path needs F32 %s (layer %d)\n", __func__, what, il);
            { IKF_FALSE_AT(); return false; }
        }
        return true;
    };
    auto need_dense = [&](const ggml_tensor * t, const char * what, int il) {
        if (!t || (t->type != GGML_TYPE_BF16 && t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_ML8_FP8)) {
            LLAMA_LOG_ERROR("%s: inkling fast path needs BF16/F32 %s (layer %d)\n", __func__, what, il);
            { IKF_FALSE_AT(); return false; }
        }
        return true;
    };

    s.D           = (int) hp.n_embd;
    s.V           = (int) hp.n_vocab_unpadded;
    s.n_slot      = (int) hp.n_layer();
    s.n_phys      = (int) m.n_phys;
    s.start       = (int) m.core_start;
    s.end         = (int) m.core_end;
    s.n_passes    = (int) m.n_passes;
    s.len         = s.end - s.start;
    s.n_ctx       = (int) n_ctx;
    if (n_seq < 1 || n_seq > (uint32_t) IKF_MAX_SEQ) {
        LLAMA_LOG_WARN("%s: inkling fast path serves 1..%d sequences (asked %u); disabled\n", __func__, IKF_MAX_SEQ, n_seq);
        return nullptr;
    }
    s.n_seq       = (int) n_seq;
    s.block       = (int) hp.attn_res_block_size;
    s.n_swa       = (int) hp.n_swa;
    s.nconv       = (int) hp.n_shortconv_l_cache;
    s.nsconv      = (int) hp.n_sconv_channels;
    s.n_extent_full = (int) hp.n_relative_extent;
    s.n_expert    = (int) hp.n_expert;
    s.gate_rank   = (int) m.gate_rank;
    s.eps         = hp.f_norm_rms_eps;
    s.qk_clip     = hp.f_qk_clip;
    s.rel_clip    = hp.f_relative_clip;
    s.log_alpha   = hp.f_log_scale_alpha;
    s.log_floor   = (int) hp.n_log_scale_floor;
    s.situ_beta   = hp.situ_beta;
    s.situ_lb     = hp.situ_linear_beta;
    s.softcap     = hp.f_final_logit_softcapping;
    s.w_scale     = hp.expert_weights_scale;

    if (s.start <= 0 || s.end <= s.start || s.n_passes < 1 || s.len <= 0 || s.n_slot < s.n_phys || s.len > 64) {
        return fail("unsupported loop layout");
    }
    if (s.nconv < 2 || s.block <= 0 || s.n_swa <= 0 || s.n_ctx <= 0 || s.D <= 0) {
        return fail("unsupported model dimensions");
    }
    // VRAM (IKF_VR_BS, default on; IKF_VR_BANKS, default on, =0 off: measured no prefill regression). A batch pushes once per physical
    // layer il with il % block == 0: the prelude (il < start), each pass (ip in [start, end)) and the tail (il >= end). A
    // pass restart resets nb to the prelude count, so the peak nb is the total over the physical layers, which is
    // #{il < n_phys : il % block == 0} (24 layers, block 6: 4). One spare slot keeps the push guard (nb < bs_n - 1) as before.
    // (The count used to come from n_slot, i.e. visits, which overstated it.) BANKS: a pass's jit bank holds the pushes of one
    // core loop (+ bank_out when none), so it needs max(1, pushes in [start, end)) slots. Off: IKF_MAX_STATES as before.
    {
        static const bool vr_bs = [] { const char * e = std::getenv("IKF_VR_BS"); return !e || std::atoi(e) != 0; }();
        static const bool vr_bk = [] { const char * e = std::getenv("IKF_VR_BANKS"); return !e || std::atoi(e) != 0; }();
        if (vr_bs) {
            int P = 0;
            for (int il = 0; il < s.n_phys; ++il) if (il % s.block == 0) ++P;
            s.bs_n = std::min(IKF_MAX_STATES, std::max(2, P + 1));
        }
        if (vr_bk) {
            int P = 0;
            for (int ip = s.start; ip < s.end; ++ip) if (ip % s.block == 0) ++P;
            s.bank_n = std::min(IKF_MAX_STATES, std::max(1, P));
        }
    }

    // IKF_CHUNK=n: prefill chunk (clamped to 64..IKF_MAX_CHUNK, rounded down to a multiple of 32). Unset = IKF_MAX_CHUNK.
    if (const char * e_ck = std::getenv("IKF_CHUNK")) {
        s.chunk = std::min(std::max(std::atoi(e_ck), 64), IKF_MAX_CHUNK) / 32 * 32;
        LLAMA_LOG_INFO("%s: IKF_CHUNK=%d\n", __func__, s.chunk);
    }
    // IKF_TP=2 (P8 G3): shared-residual tensor parallel; every batch runs on the decode-size kernels (chunks <= IKF_MS_T rows)
    s.tp2 = [] { const char * e = std::getenv("IKF_TP"); return e && std::atoi(e) == 2; }();
    if (s.tp2) {
        // IKF_TP2_PF=1: prefill chunks run TP2 at full size (IKF_CHUNK) on the prefill kernels; else every batch on the
        // decode-size kernels (chunks <= IKF_MS_T rows)
        static const bool tp2_pf = [] { const char * e = std::getenv("IKF_TP2_PF"); return e && std::atoi(e) == 1; }();
        if (!tp2_pf) s.chunk = std::min(s.chunk, IKF_MS_T);
        LLAMA_LOG_INFO("%s: IKF_TP=2: chunk %d%s\n", __func__, s.chunk, tp2_pf ? " (IKF_TP2_PF: prefill TP)" : "");
    }
    // IKF_VR_SWASTAGE (default 1): per-sequence SWA rings hold n_swa + IKF_SWA_SLACK rows; single-sequence prefill chunks
    // (T > IKF_MS_T) run on one staging ring of n_swa + chunk rows per SWA visit. Off (or chunk <= IKF_MS_T): the old layout.
    {
        const char * e_ss = std::getenv("IKF_VR_SWASTAGE");
        s.swa_stage_on = (!e_ss || std::atoi(e_ss) != 0) && s.chunk > IKF_MS_T;
    }
    // IKF_SN_DEC (default 8, was 16): decode-end conv snapshots per sequence. A rewind of k <= n-max + 1 tokens needs at most
    // k + 1 of them (one per batch end in the last k tokens, plus the one before); deeper rewinds replay from older state.
    {
        const char * e_sn = std::getenv("IKF_SN_DEC");
        if (e_sn) s.sn_dec = std::min(std::max(std::atoi(e_sn), 1), impl::SN_DEC);
    }

    // IKF_KV_SPILL_C1 (B1): device 1's full-layer rows p >= C1 live in device 0 memory (tp2 only; off when out of range)
    if (const char * e_sp = std::getenv("IKF_KV_SPILL_C1"); e_sp && std::atoi(e_sp) > 0) {
        const int c1 = std::atoi(e_sp) / 4096 * 4096;
        if (!s.tp2) {
            LLAMA_LOG_WARN("%s: IKF_KV_SPILL_C1 needs IKF_TP=2: feature off\n", __func__);
        } else if (c1 <= 0 || c1 >= s.n_ctx) {
            LLAMA_LOG_WARN("%s: IKF_KV_SPILL_C1=%s: 0 < C1 < n_ctx (%d) not met after rounding to 4096: feature off\n", __func__,
                           e_sp, s.n_ctx);
        } else {
            const char * e_run = std::getenv("IKF_RUNNER");
            if (!s.api.attn_part1 || !s.api.attn_part2 || !s.api.attn_partial || !s.api.spill_signal || !s.api.spill_wait ||
                !s.api.xdev_copy_peer) {
                return fail("IKF_KV_SPILL_C1: kernels missing (ikf_attn_part1 / ikf_attn_part2 / ikf_attn_partial, ikf_spill_signal / "
                            "ikf_spill_wait, ikf_xdev_copy_peer)");
            }
            // IKF_RUNNER records the visit ops in a runner program; the split kernels and the peer / flag launches of a spill
            // visit are not recorded there. IKF_WIRE_EMU rounds Qo / ATT per remote head on each card; that emulation does not
            // model the spill copy / merge, so its output would not be comparable.
            if ((e_run && std::atoi(e_run) != 0) || ikf_wire_codec() != 0) {
                return fail("IKF_KV_SPILL_C1 is not supported with IKF_RUNNER or IKF_WIRE_EMU");
            }
            s.spill_c1 = c1;
            LLAMA_LOG_WARN("%s: IKF_KV_SPILL_C1: C1 %d (requested %s), device 1 full layers keep %d rows, the rest on device 0\n",
                           __func__, c1, e_sp, c1);
        }
    }

    s.ppshare_decide();   // IKF_VR_PPSHARE: before any scratch is sized (create and tp2_build1)
    {   // IKF_CTRL_SERIAL (default off; off under IKF_RUNNER): before any scratch is sized
        const char * e_cs = std::getenv("IKF_CTRL_SERIAL"), * e_rn = std::getenv("IKF_RUNNER");
        s.ctrl_serial = (!e_cs || std::atoi(e_cs) != 0) && !(e_rn && std::atoi(e_rn) != 0);
    }
    s.loops.assign(m.loop_layers.begin(), m.loop_layers.end());
    s.L.resize(s.n_slot);
    for (int il = 0; il < s.n_slot; ++il) {
        const llama_layer & ll = model.layers[il];
        impl::Layer & l = s.L[il];
        l.swa = hp.is_swa(il);
        l.n_head = (int) hp.n_head(il);
        l.n_head_kv = (int) hp.n_head_kv(il);
        l.hd = (int) hp.n_embd_head_k(il);
        l.nk = l.hd * l.n_head_kv;
        l.n_rel = (int) hp.n_relative;
        l.k = (int) hp.n_expert_used(il);
        l.F = (int) (ll.ffn_gate_up_exps ? ll.ffn_gate_up_exps->ne[1] / 2 : 0);

        if (!need_dense(ll.wq, "attn_q", il) || !need_dense(ll.wk, "attn_k", il) || !need_dense(ll.wv, "attn_v", il) ||
            !need_dense(ll.wo, "attn_out", il) || !need_dense(ll.wqkv_gate, "attn_gate", il) ||
            !need_dense(ll.attn_rel, "attn_rel", il) || !need_dense(ll.attn_sink_proj, "attn_sink", il)) {
            return fail("unsupported dense weight type");
        }
        l.wq = impl::wt(ll.wq); l.wk = impl::wt(ll.wk); l.wv = impl::wt(ll.wv); l.wo = impl::wt(ll.wo);
        l.wqkv_gate = impl::wt(ll.wqkv_gate); l.attn_rel = impl::wt(ll.attn_rel);
        l.attn_sink_proj = impl::wt(ll.attn_sink_proj);
        l.attn_rel_bias = ll.attn_rel_bias; l.attn_rel_clip = ll.attn_rel_clip; l.attn_q_clip = ll.attn_q_clip;
        l.attn_k_conv = ll.attn_k_conv; l.attn_v_conv = ll.attn_v_conv; l.attn_post_conv = ll.attn_post_conv;
        l.ffn_post_conv = ll.ffn_post_conv; l.attn_norm = ll.attn_norm; l.attn_q_inp_norm = ll.attn_q_inp_norm;
        l.attn_k_inp_norm = ll.attn_k_inp_norm; l.attn_v_inp_norm = ll.attn_v_inp_norm;
        l.attn_res_query = ll.attn_res_query; l.ffn_res_query = ll.ffn_res_query; l.ffn_norm = ll.ffn_norm;
        if (!l.swa) {
            if (!need_dense(ll.attn_k_conv_proj, "k_conv_proj", il) || !need_dense(ll.attn_v_conv_proj, "v_conv_proj", il)) {
                return fail("unsupported dense weight type");
            }
            l.attn_k_conv_proj = impl::wt(ll.attn_k_conv_proj);
            l.attn_v_conv_proj = impl::wt(ll.attn_v_conv_proj);
        }
        if (!need_f32(ll.attn_rel_bias, "attn_rel_bias", il) || !need_f32(ll.attn_rel_clip, "attn_rel_clip", il) ||
            !need_f32(ll.attn_q_clip, "attn_q_clip", il) || !need_f32(ll.attn_k_conv, "attn_k_conv", il) ||
            !need_f32(ll.attn_v_conv, "attn_v_conv", il) || !need_f32(ll.attn_post_conv, "attn_post_conv", il) ||
            !need_f32(ll.ffn_post_conv, "ffn_post_conv", il) || !need_f32(ll.ffn_norm, "ffn_norm", il) ||
            !need_f32(ll.ffn_res_query, "ffn_res_query", il) || !need_f32(ll.ffn_gate_inp, "ffn_gate_inp", il)) {
            return fail("unsupported F32 tensor type");
        }
        if (l.swa) {
            if (!need_f32(ll.attn_norm, "attn_norm", il)) return fail("unsupported F32 tensor type");
        } else if (!need_f32(ll.attn_q_inp_norm, "q_inp_norm", il) || !need_f32(ll.attn_k_inp_norm, "k_inp_norm", il) ||
                   !need_f32(ll.attn_v_inp_norm, "v_inp_norm", il)) {
            return fail("unsupported F32 tensor type");
        }
        if (il > 0 && !need_f32(ll.attn_res_query, "attn_res_query", il)) return fail("unsupported F32 tensor type");
        l.gate_inp = impl::wt(ll.ffn_gate_inp);
        l.exp_bias = ll.ffn_exp_probs_b;
        if (l.exp_bias && !need_f32(l.exp_bias, "exp_probs_b", il)) return fail("unsupported F32 tensor type");

        const ggml_tensor * gu = ll.ffn_gate_up_exps, * dn = ll.ffn_down_exps;
        if (!gu || !dn || !gu->buffer || !dn->buffer) {
            return fail("expert tensors are missing");
        }
        const bool nv = (gu->flags & GGML_TENSOR_FLAG_NVFP4_RADIANCE) && (dn->flags & GGML_TENSOR_FLAG_NVFP4_RADIANCE);
        const bool ml = (gu->flags & GGML_TENSOR_FLAG_ML8_FP8_MOE) && (dn->flags & GGML_TENSOR_FLAG_ML8_FP8_MOE);
        if (!nv && !ml) {
            return fail("experts must be loaded in the radiance packed layouts (RDNA4_NVFP4_RADIANCE=1 or RDNA4_ML8FP8_MOE=1)");
        }
        // RDNA4_NVFP4_W16=1: the repack wrote the NVFP4 experts in the 16-byte lane order (etype 2, IKF_E_NVFP4W)
        static const bool nv_w16 = [] { const char * e = std::getenv("RDNA4_NVFP4_W16"); return e && e[0] == '1'; }();
        l.etype = nv ? (nv_w16 ? 2 : 0) : 1;
        l.gu = gu;
        l.dn = dn;

        if (s.tp2) {   // per-card head shard: q heads [0, nh/2) and kv heads [0, nkv/2) on device 0, the rest on device 1
            if (l.n_head % 2 != 0 || l.n_head_kv % 2 != 0 || l.n_head % l.n_head_kv != 0) return fail("IKF_TP=2: head counts not splittable");
            l.n_head /= 2;
            l.n_head_kv /= 2;
            l.nk = l.hd * l.n_head_kv;
        }
        l.cap = l.swa ? (s.swa_stage_on ? s.swa_seq_cap() : s.n_swa + s.chunk) : s.n_ctx;
        s.nh_max  = std::max(s.nh_max, l.n_head);
        s.hd_max  = std::max(s.hd_max, l.hd);
        s.nkv_max = std::max(s.nkv_max, l.n_head_kv);
        s.nk_max  = std::max(s.nk_max, l.nk);
        s.nrel_max = std::max(s.nrel_max, l.n_rel);
        s.k_max   = std::max(s.k_max, l.k);
        s.F_max   = std::max(s.F_max, l.F);
    }

    if (s.tp2) s.nsconv = 2 * s.nk_max + 2 * s.D;   // conv channels of a shard: its K and V channels, then the two post convs
    for (int c = 0; c < s.len; ++c) {
        if (!need_f32(s.loops[c].msg_query, "loop msg_query", s.start + c)) return fail("unsupported loop tensor type");
    }
    if (!need_dense(model.output, "output", -1) || !need_f32(model.output_norm, "output_norm", -1) ||
        !need_f32(model.output_res_query, "output_res_query", -1) || !need_f32(model.tok_norm, "tok_norm", -1)) {
        return fail("unsupported head tensor type");
    }
    if (model.tok_embd->type != GGML_TYPE_BF16) {
        return fail("token embedding must be BF16");
    }
    for (int c = 0; c < s.len; ++c) {
        const llama_model_inkling2::loop_layer & lp = s.loops[c];
        for (int j = 0; j < 4; ++j) {
            if (!need_dense(lp.ctrl_down[j], "ctrl_down", s.start + c) || !need_dense(lp.ctrl_gain[j], "ctrl_gain", s.start + c) ||
                !need_dense(lp.ctrl_forget[j], "ctrl_forget", s.start + c)) {
                return fail("unsupported controller tensor type");
            }
        }
    }

    // ---- stream, scratch, state ----
    // the current device is whatever the backend init of the last visible device left: pin the main device (0, or the
    // first IKF_PIPE_DEVS ordinal) before any stream or buffer of the engine is created
    {
        int d_main = 0;
        if (const char * e = std::getenv("IKF_PIPE_DEVS"); e && *e) std::sscanf(e, "%d", &d_main);
        if (s.api.rt_set_device) {
            if (const char * e = std::getenv("IKF_TP_DEBUG"); e && *e) {
                LLAMA_LOG_WARN("%s: current device %d before pinning main device %d\n", __func__,
                               s.api.rt_get_device ? s.api.rt_get_device() : -2, d_main);
            }
            if (s.api.rt_set_device(d_main) != 0) return fail("main device selection failed");
        }
    }
    s.st = s.api.stream_create();
    if (!s.st) return fail("stream creation failed");
    // IKF_MEM_LOG: free VRAM on the current device at create() checkpoints (G113 bisect of untracked device-0 memory)
    auto memck = [&](const char * tag) {
        if (!ikf_mem_log() || !s.api.mem_info) return;
        size_t fr = 0, tt = 0;
        s.api.mem_info(&fr, &tt);
        LLAMA_LOG_WARN("IKF_MEMCK %-28s free %.1f MiB (current device)\n", tag, fr / 1048576.0);
    };
    memck("after stream");
    // G105: IKF_TP=2 compacts device 0's expert slices before any device-0 allocation, so the dead tails are reused
    if (s.tp2 && !std::getenv("IKF_PIPE_DEVS")) {
        static const bool pool_on = [] { const char * e = std::getenv("IKF_TP2_POOL"); return !e || std::atoi(e) != 0; }();
        static const bool inplace_on = [] { const char * e = std::getenv("IKF_TP2_INPLACE"); return !e || std::atoi(e) != 0; }();
        static const bool moe_split = [] { const char * e = std::getenv("IKF_TP2_MOE"); return !e || std::atoi(e) != 0; }();
        // IKF_TP2_OWNBUF: the experts are in their own device-0 buffer (ROCm0_EXPS, llama-model-loader.cpp): once every
        // expert layer is split and copied out, that buffer is freed (instead of keeping 6.8 GB of compacted-out tails)
        const ggml_tensor * own_any = nullptr;   // a tensor of the expert buffer (the first split layer's gate|up)
        for (int il = 0; il < s.n_slot && !own_any; ++il) {
            if (s.tp_f0_slot(il, moe_split) > 0) own_any = s.L[il].gu;
        }
        s.exps_own = own_any && own_any->buffer &&
                     std::strcmp(ggml_backend_buft_name(ggml_backend_buffer_get_type(own_any->buffer)), "ROCm0_EXPS") == 0;
        if (pool_on && inplace_on && !s.tp_compact_early(moe_split)) return fail("IKF_TP2_POOL: early expert compaction failed");
        if (s.exps_own) {
            bool all_split = pool_on && inplace_on && !s.tp_done.empty();   // every expert tensor was copied out by tp_compact_early
            for (int il = 0; il < s.n_slot && all_split; ++il) {
                all_split = s.tp_f0_slot(il, moe_split) > 0;
            }
            if (!all_split) {
                if (!(pool_on && inplace_on)) {
                    LLAMA_LOG_WARN("%s: IKF_TP2_OWNBUF: expert compaction not run (IKF_TP2_POOL / IKF_TP2_INPLACE off), buffer kept\n", __func__);
                } else {
                    LLAMA_LOG_WARN("%s: IKF_TP2_OWNBUF: not all expert layers split, buffer kept\n", __func__);
                }
            } else {
                s.exps_freed_bytes = ggml_backend_buffer_get_size(own_any->buffer);
                if (!llama_model_release_tensor_buffer(*s.model, own_any)) {
                    return fail("IKF_TP2_OWNBUF: expert buffer release refused");
                }
                s.exps_released = true;
                LLAMA_LOG_WARN("%s: IKF_TP2_OWNBUF: expert buffer freed (%.0f MiB)\n", __func__, s.exps_freed_bytes / 1048576.0);
            }
        }
    }

    const int T = s.chunk, D = s.D;
    const int nh = s.nh_max, hd = s.hd_max, kv = s.nk_max, rk = s.gate_rank, nexp = s.n_expert;
    const int kk = s.k_max, F = s.F_max;
    const int TS = s.vr_ppshare ? s.ppshare_rows : T;   // IKF_VR_PPSHARE: rows of the shared stage temporaries

    memck("after early compaction");
    s.A = s.fa((int64_t) T * D); s.B = s.fa((int64_t) T * D); s.Y = s.fa((int64_t) T * D);
    s.PRE = s.fa((int64_t) T * D);
    // messages: decode / verify size; prefill (T > IKF_MS_T) computes them one core layer at a time (see the pass loop)
    s.MSG = s.fa((int64_t) std::max(1, s.len) * 4 * std::min(T, IKF_MS_T) * D);
    if (T > IKF_MS_T) {
        // IKF_VR_MSG1 (default on, =0 off): one MSG1 buffer, MSG1[1] aliases it (saves one 4*T*D float buffer per device)
        static const bool vr_msg1 = [] { const char * e = std::getenv("IKF_VR_MSG1"); return !e || std::atoi(e) != 0; }();
        s.MSG1[0] = s.fa((int64_t) 4 * T * D);
        s.MSG1[1] = vr_msg1 ? s.MSG1[0] : s.fa((int64_t) 4 * T * D);
        s.BANKS = s.fa((int64_t) s.bank_n * T * D);
        if (vr_msg1 && ikf_mem_log()) {
            LLAMA_LOG_WARN("IKF_MEM IKF_VR_MSG1: one MSG1 buffer, %.1f MiB saved per device\n",
                           4.0 * T * D * sizeof(float) / (1024.0 * 1024.0));
        }
    }
    // q/k/v blocks stacked as [3][T][D] so one row-wise launch covers all three controllers (see control_qkv)
    // G107 IKF_SCRATCH_ALIAS flags first: they decide which members exist when the attention arena is planned below
    static const int scr_alias = [] { const char * e = std::getenv("IKF_SCRATCH_ALIAS"); return e ? std::atoi(e) : 0; }();
    const bool al_att = (scr_alias & 1) && (int64_t) 4 * nh * hd <= (int64_t) kk * 2 * F;
    const bool al_pair = (scr_alias & 2) && (int64_t) 3 * 2 * D <= (int64_t) kk * D;
    // IKF_VR_WSATT_ALIAS (default off): ws_att and the dead stage temporaries (N, M, C, PAIR, GA, GF, GUP, H, DN; see
    // arena_members_bytes) share one arena, members carved in order at 256-B offsets. ws_att is the arena base.
    s.ws_att_bytes = s.att_need_bytes();
    const size_t arena_sz = s.wsatt_arena_bytes(TS, al_att, al_pair);
    float * arena = nullptr;
    size_t arena_cur = 0;
    if (arena_sz) {
        arena = (float *) s.dalloc(arena_sz);
        if (!arena) return fail("IKF_VR_WSATT_ALIAS: arena allocation");
        s.ws_att = arena;
    }
    auto dead_fa = [&](int64_t n) -> float * {
        if (!arena) return s.fa(n);
        float * p = arena + arena_cur / sizeof(float);
        arena_cur += s.arena_al((size_t) n * sizeof(float));
        return p;
    };
    float * N3 = dead_fa((int64_t) s.ctrl_rows(TS) * D), * MX = dead_fa((int64_t) s.ctrl_rows(TS) * D);
    s.N0 = N3; s.N1 = s.ctrl_serial ? N3 : N3 + (size_t) TS * D; s.N2 = s.ctrl_serial ? N3 : N3 + (size_t) 2 * TS * D;
    s.M0 = MX; s.M1 = s.ctrl_serial ? MX : MX + (size_t) TS * D; s.M2 = s.ctrl_serial ? MX : MX + (size_t) 2 * TS * D;
    s.C = dead_fa((int64_t) s.ctrl_rows(TS) * D);
    // G107 (IKF_SCRATCH_ALIAS, default on): the attention temporaries (Qr, Qo, G, ATT) live inside GUP and the controller pair
    // rows inside DN (set below, after GUP / DN). A visit's attention and controllers finish before its MoE writes GUP / DN,
    // the MoE's outputs are consumed (encode / combine) before the next visit's controllers; decode never writes GUP / DN.
    // bit 0: attention temporaries in GUP, bit 1: pair rows in DN (G107: p128k md5 differs with both -> default OFF while bisected)
    if (!al_att) {
        s.Qr = s.fa((int64_t) TS * nh * hd); s.Qo = s.fa((int64_t) TS * nh * hd); s.G = s.fa((int64_t) TS * nh * hd);
        s.ATT = s.fa((int64_t) TS * nh * hd);
    }
    s.Kr = s.fa((int64_t) TS * s.nk_max); s.Vr = s.fa((int64_t) TS * s.nk_max);
    s.KD = s.fa((int64_t) TS * s.nconv * s.nkv_max); s.VD = s.fa((int64_t) TS * s.nconv * s.nkv_max);
    s.Rr = s.fa((int64_t) TS * s.nrel_max * nh); s.Ro = s.fa((int64_t) TS * s.nrel_max * nh);
    s.SK = s.fa((int64_t) TS * nh);
    s.WO = s.fa((int64_t) TS * D);
    // controller scratch: 3 stacked controllers (attention q/k/v); the FFN controller uses the first T rows
    if (!al_pair) s.PAIR = dead_fa((int64_t) s.ctrl_rows(TS) * 2 * D);
    s.GT = s.fa((int64_t) s.ctrl_rows(TS) * rk); s.GA = dead_fa((int64_t) s.ctrl_rows(TS) * D);
    s.GF = dead_fa((int64_t) s.ctrl_rows(TS) * D);
    if (s.ctrl_serial && ikf_mem_log()) {
        const double saved = (3.0 * TS - s.ctrl_rows(TS)) * (7.0 * D + rk) * sizeof(float) / (1024.0 * 1024.0);
        LLAMA_LOG_WARN("IKF_MEM IKF_CTRL_SERIAL: device 0 controller scratch %d rows (3 x %d), %.1f MiB saved per device\n",
                       s.ctrl_rows(TS), TS, saved);
    }
    s.RL = s.fa((int64_t) TS * nexp); s.NF = s.fa((int64_t) TS * D); s.MF = s.fa((int64_t) TS * D);
    s.W = s.fa((int64_t) TS * kk);
    s.GUP = al_att ? s.fa((int64_t) TS * kk * 2 * F) : dead_fa((int64_t) TS * kk * 2 * F);   // GUP holds ATT under al_att: live
    s.H = dead_fa((int64_t) TS * kk * F);
    s.DN = dead_fa((int64_t) TS * kk * D); s.MO = s.fa((int64_t) TS * D);
    if (al_att && s.GUP) {
        const size_t q = (size_t) TS * nh * hd;
        s.Qr = s.GUP; s.Qo = s.GUP + q; s.G = s.GUP + 2 * q; s.ATT = s.GUP + 3 * q;
    }
    if (al_pair && s.DN) s.PAIR = s.DN;
    if (s.vr_ppshare && ikf_mem_log()) {
        LLAMA_LOG_WARN("IKF_MEM IKF_VR_PPSHARE: device 0 stage temporaries %d rows (chunk %d), %.1f MiB saved per device\n",
                       TS, T, s.ppshare_saved_mib(al_att, al_pair));
    }
    s.HN = s.fa((int64_t) T * D); s.HX = s.fa((int64_t) IKF_HEAD_GROUP * D);
    s.LOG = s.fa((int64_t) IKF_HEAD_GROUP * s.V);
    for (int i = 0; i < s.bs_n; ++i) s.BS[i] = s.fa((int64_t) T * D);
    if (ikf_mem_log()) {
        const double MiB = 1024.0 * 1024.0;
        const double bs_saved = (double) (IKF_MAX_STATES - s.bs_n) * T * D * sizeof(float);
        const double bk_saved = s.BANKS ? (double) (IKF_MAX_STATES - s.bank_n) * T * D * sizeof(float) : 0.0;
        LLAMA_LOG_WARN("IKF_MEM IKF_VR_BS: BS slots %d -> %d, %.1f MiB saved per device (IKF_VR_BANKS: BANKS slots %d -> %d, %.1f MiB per device)\n",
                       IKF_MAX_STATES, s.bs_n, bs_saved / MiB, IKF_MAX_STATES, s.bank_n, bk_saved / MiB);
    }
    s.MS = (int32_t *) s.dalloc((size_t) (3 * IKF_MS_T + 2 * IKF_MAX_CHUNK) * sizeof(int32_t));   // MS | TOK | POS, one upload
    s.TOK = s.MS ? s.MS + 3 * IKF_MS_T : nullptr;
    s.POS = s.TOK ? s.TOK + IKF_MAX_CHUNK : nullptr;
    s.IDX = (int32_t *) s.dalloc((size_t) T * sizeof(int32_t));
    s.IDX0 = (int32_t *) s.dalloc(sizeof(int32_t));
    s.RIDS = (int32_t *) s.dalloc((size_t) TS * kk * sizeof(int32_t));
    s.GUP_PTR = (const uint8_t **) s.dalloc((size_t) TS * kk * sizeof(void *));
    s.DNP_PTR = (const uint8_t **) s.dalloc((size_t) TS * kk * sizeof(void *));
    // IKF_ROUTE_LOOKAHEAD=1 (stats; graphs and the runner off), IKF_PREFETCH=N (expert prefetch on a side stream, joined
    // before the next visit's MoE) and IKF_PREFETCH_ORACLE=1 (actual routed experts prefetched on the main stream).
    // Read once here, so graph capture sees a fixed structure.
    {
        const char * e_pf = std::getenv("IKF_PREFETCH");
        const int pfn = e_pf ? std::atoi(e_pf) : 0;
        const char * e_or = std::getenv("IKF_PREFETCH_ORACLE");
        bool pf = pfn > 0;
        bool oracle = e_or && std::atoi(e_or) != 0;
        const bool prefetch_api = s.api.pf_prefetch && s.api.ev_new && s.api.ev_free && s.api.ev_record && s.api.ev_wait;
        if (pf && (pfn > IKF_PRED_K || s.n_expert > 256 || !prefetch_api)) {
            LLAMA_LOG_WARN("%s: IKF_PREFETCH=%d unavailable (needs 1..%d, <= 256 experts, ik-prefetch.cu); off\n", __func__,
                           pfn, IKF_PRED_K);
            pf = false;
        }
        if (oracle && (s.n_expert > 256 || !s.api.pf_prefetch)) {
            LLAMA_LOG_WARN("%s: IKF_PREFETCH_ORACLE unavailable (needs <= 256 experts, ik-prefetch.cu); off\n", __func__);
            oracle = false;
        }
        for (int il = 0; (pf || oracle) && il < s.n_slot; ++il) {
            if (s.exps_released) {   // the expert buffer is gone: data is the sentinel (llama_model_release_tensor_buffer)
                break;
            }
            const impl::Layer & l = s.L[il];
            if (l.gu->nb[2] % 16 != 0 || l.dn->nb[2] % 16 != 0 || ((uintptr_t) l.gu->data) % 16 != 0 ||
                ((uintptr_t) l.dn->data) % 16 != 0) {
                LLAMA_LOG_WARN("%s: IKF_PREFETCH / ORACLE off: expert tensors not 16-byte aligned\n", __func__);
                pf = false;
                oracle = false;
                break;
            }
        }
        if (lk_env_on() || pf) {
            s.lk.on = lk_env_on();
            for (int il = 0; il < s.start; ++il) s.lk.slots.push_back(il);
            for (int pass = 0; pass < s.n_passes; ++pass) {
                for (int ip = s.start; ip < s.end; ++ip) {
                    s.lk.slots.push_back(pass == 0 ? ip : s.n_phys + (pass - 1) * s.len + (ip - s.start));
                }
            }
            for (int il = s.end; il < s.n_phys; ++il) s.lk.slots.push_back(il);
            const size_t nvis = s.lk.slots.size();
            s.lk.RL = s.fa((int64_t) T * nexp);
            s.lk.Wp = s.fa((int64_t) T * IKF_PRED_K);
            s.lk.GUP = (const uint8_t **) s.dalloc((size_t) T * IKF_PRED_K * sizeof(void *));
            s.lk.DNP = (const uint8_t **) s.dalloc((size_t) T * IKF_PRED_K * sizeof(void *));
            s.lk.dPred = (int32_t *) s.dalloc(nvis * IKF_MAX_CHUNK * IKF_PRED_K * sizeof(int32_t));
            if (!s.lk.RL || !s.lk.Wp || !s.lk.GUP || !s.lk.DNP || !s.lk.dPred) {
                return fail("IKF_ROUTE_LOOKAHEAD / IKF_PREFETCH scratch allocation failed");
            }
        }
        if (pf || oracle) {
            const char * e_blk = std::getenv("IKF_PREFETCH_BLOCKS");
            const char * e_mb = std::getenv("IKF_PREFETCH_MAXB");
            s.pf_blocks = std::min(256, std::max(1, e_blk ? std::atoi(e_blk) : 32));
            s.or_blocks = std::min(256, std::max(1, e_blk ? std::atoi(e_blk) : 128));
            if (e_mb && std::atoi(e_mb) > 0) s.pf_max_bytes = (int64_t) std::atoi(e_mb) << 20;
            s.pf_sink = (unsigned *) s.dalloc(4096 * sizeof(unsigned));
            if (!s.pf_sink) return fail("IKF_PREFETCH sink allocation failed");
        }
        if (pf) {
            s.pf_on = true;
            s.pf_n = pfn;
            s.pf_stream = s.api.stream_create();
            s.ev_fork = s.api.ev_new();
            s.ev_join = s.api.ev_new();
            if (!s.pf_stream || !s.ev_fork || !s.ev_join) return fail("IKF_PREFETCH setup failed");
            LLAMA_LOG_INFO("%s: IKF_PREFETCH=%d experts/token, %d prefetch blocks, cap %lld MiB, side stream\n", __func__,
                           pfn, s.pf_blocks, (long long) (s.pf_max_bytes >> 20));
        }
        if (oracle) {
            s.oracle_on = true;
            LLAMA_LOG_INFO("%s: IKF_PREFETCH_ORACLE=1: actual routed experts prefetched on the main stream, %d blocks\n",
                           __func__, s.or_blocks);
        }
        if (s.lk.on) {
            LLAMA_LOG_WARN("%s: IKF_ROUTE_LOOKAHEAD=1: graphs and the runner are off, routing stats go to stderr\n",
                           __func__);
        }
    }
    if (!s.A || !s.B || !s.Y || !s.PRE || !s.MSG || !N3 || !MX || !s.N0 || !s.N1 || !s.N2 || !s.M0 || !s.M1 || !s.M2 ||
        !s.C || !s.Qr || !s.Qo || !s.G || !s.ATT || !s.Kr || !s.Vr || !s.KD || !s.VD || !s.Rr || !s.Ro || !s.SK ||
        !s.WO || !s.PAIR || !s.GT || !s.GA || !s.GF || !s.RL || !s.NF || !s.MF || !s.W || !s.GUP || !s.H || !s.DN ||
        !s.MO || !s.HN || !s.HX || !s.LOG || !s.TOK || !s.POS || !s.IDX || !s.IDX0 || !s.RIDS || !s.GUP_PTR ||
        !s.DNP_PTR || (T > IKF_MS_T && (!s.MSG1[0] || !s.MSG1[1] || !s.BANKS))) {
        return fail("device allocation failed");
    }
    int32_t * stage_all = (int32_t *) s.api.rt_host_malloc((size_t) (3 * IKF_MS_T + 3 * IKF_MAX_CHUNK) * sizeof(int32_t));
    if (!stage_all) return fail("pinned host allocation failed");
    s.allocs.push_back({ stage_all, true });
    std::memset(stage_all, 0, (size_t) 3 * IKF_MS_T * sizeof(int32_t));
    s.stage = stage_all + 3 * IKF_MS_T;   // the MS table sits right before TOK (run_chunk)

    s.emb_host = ggml_backend_buft_is_host(ggml_backend_buffer_get_type(model.tok_embd->buffer));
    if (s.emb_host) {
        s.EMB  = (uint16_t *) s.dalloc((size_t) T * D * sizeof(uint16_t));
        s.IOTA = (int32_t *) s.dalloc((size_t) T * sizeof(int32_t));
        s.emb_stage = (uint16_t *) s.api.rt_host_malloc((size_t) T * D * sizeof(uint16_t));
        if (!s.EMB || !s.IOTA || !s.emb_stage) return fail("embedding staging allocation failed");
        s.allocs.push_back({ s.emb_stage, true });
        for (int t = 0; t < T; ++t) s.stage[t] = t;
        s.api.memcpy(s.IOTA, s.stage, (size_t) T * sizeof(int32_t), 0, s.st);
        if (s.api.stream_sync(s.st) != 0) return fail("embedding staging init failed");
    }

    // workspaces, sized for the largest shape and both radiance MT values
    s.ws_gemm_bytes = 0;
    for (int rows : { nh * hd, s.nkv_max * hd, s.nrel_max * nh, s.V, nh, D, rk, s.nconv * s.nkv_max }) {
        for (int K : { D, rk, 2 * D, nh * hd }) {
            s.ws_gemm_bytes = std::max(s.ws_gemm_bytes, s.api.gemm_ws(rows, K, T));
        }
    }
    if (s.ws_gemm_bytes) s.ws_gemm = s.dalloc(s.ws_gemm_bytes);
    // ws_att: sized by att_need_bytes() above; its own allocation unless the IKF_VR_WSATT_ALIAS arena holds it
    if (s.ws_att_bytes && !arena) s.ws_att = s.dalloc(s.ws_att_bytes);
    if (arena) {
        const double MiB = 1024.0 * 1024.0;
        const size_t mem = s.arena_members_bytes(TS, al_att, al_pair);
        LLAMA_LOG_WARN("%s: IKF_VR_WSATT_ALIAS: device 0 ws_att %.1f MiB in an arena of %.1f MiB (dead stage members %.1f MiB), "
                       "%.1f MiB saved per device\n", __func__, s.ws_att_bytes / MiB, arena_sz / MiB, mem / MiB,
                       ((double) mem + (double) s.ws_att_bytes - (double) arena_sz) / MiB);
    }
    for (int mt : { 1, 4 }) {
        const size_t a1 = s.api.radiance_ws(nexp, kk, T, 2 * F, D, mt), a2 = s.api.radiance_ws(nexp, kk, T, D, F, mt);
        const size_t b1 = s.api.ml8_ws(nexp, kk, T, 2 * F, D, mt), b2 = s.api.ml8_ws(nexp, kk, T, D, F, mt);
        s.ws_moe_bytes = std::max({ s.ws_moe_bytes, a1, a2, b1, b2 });
    }
    // IKF_VR_WSMOE2 (default on; 0 = off): size ws_moe by the real need of each call. Calls run at most TS rows (ppshare_rows with
    // IKF_VR_PPSHARE, else T). With the prefill kernels (pf path, T > IKF_MOE_PF_T) the gate-up broadcasts x (activation
    // rows = TS, not TS * k) and the down GEMM needs TS * k rows of K = F, both from rdna4_nvfp4_radiance_pf_ws_bytes;
    // the decode-style layout is only used for T <= IKF_MOE_PF_T.
    {
        static const bool vr_wsmoe2 = [] { const char * e = std::getenv("IKF_VR_WSMOE2"); return !e || std::atoi(e) != 0; }();
        static const int pf_min_env = [] { const char * e = std::getenv("IKF_MOE_PF_T"); return e ? std::atoi(e) : 128; }();
        const bool pf_sz = vr_wsmoe2 && pf_min_env >= 0 && s.api.pf_ws && s.api.radiance_moe_pf && s.api.ml8_moe_pf;
        if (pf_sz) {
            const int TS_mo = s.vr_ppshare ? s.ppshare_rows : T;
            const int TD = std::min(TS_mo, pf_min_env);
            size_t old_ws = 0;
            for (int mt : { 1, 4 }) {
                old_ws = std::max({ old_ws, s.api.radiance_ws(nexp, kk, T, 2 * F, D, mt), s.api.radiance_ws(nexp, kk, T, D, F, mt),
                                    s.api.ml8_ws(nexp, kk, T, 2 * F, D, mt), s.api.ml8_ws(nexp, kk, T, D, F, mt) });
            }
            size_t nw = 0;
            for (int mt : { 1, 4 }) {
                nw = std::max({ nw, s.api.radiance_ws(nexp, kk, TD, 2 * F, D, mt), s.api.radiance_ws(nexp, kk, TD, D, F, mt),
                                s.api.ml8_ws(nexp, kk, TD, 2 * F, D, mt), s.api.ml8_ws(nexp, kk, TD, D, F, mt) });
            }
            nw = std::max({ nw, s.api.pf_ws(nexp, kk, TS_mo, D, 1), s.api.pf_ws(nexp, kk, TS_mo, F, 0) });
            if (nw == 0) return fail("IKF_VR_WSMOE2: MoE workspace size 0");
            if (ikf_mem_log()) {
                LLAMA_LOG_WARN("IKF_MEM IKF_VR_WSMOE2: ws_moe %.1f -> %.1f MiB (rows %d, decode rows %d), %.1f MiB saved per device\n",
                               old_ws / 1048576.0, nw / 1048576.0, TS_mo, TD, ((double) old_ws - (double) nw) / 1048576.0);
            }
            s.ws_moe_bytes = nw;
        }
    }
    // IKF_VR_WSMOE=1 (default off): no ws_moe buffer; moe_prefill runs the MoE workspace in H (gate-up) and GUP (down).
    // Aliased only when the workspace fits the H region for every row count T <= chunk (prefill sub-chunk views included);
    // otherwise the separate allocation is made.
    static const bool vr_wsmoe = [] { const char * e = std::getenv("IKF_VR_WSMOE"); return e && std::atoi(e) != 0; }();
    const bool wsmoe_alias = vr_wsmoe && s.ws_moe_bytes && s.wsmoe_alias_fits(TS, F);
    if (wsmoe_alias) {
        if (ikf_mem_log()) {
            LLAMA_LOG_WARN("IKF_MEM IKF_VR_WSMOE: ws_moe %.1f MiB not allocated per device\n", s.ws_moe_bytes / 1048576.0);
        }
    } else if (s.ws_moe_bytes) {
        if (vr_wsmoe) {
            LLAMA_LOG_WARN("%s: IKF_VR_WSMOE: workspace does not fit the H region for every T, separate ws_moe allocation\n", __func__);
        }
        s.ws_moe = s.dalloc(s.ws_moe_bytes);
    }

    // ml8_4 KV: LUT registry (fingerprint arch inkling2_loop, n_layer = visit slots) and the f32 prep scratch.
    // Layout per visit: [cap][4] blocks x ikf_ml8_blk(kv_sc) B for K, then the same for V (656 B per position for kv_sc 2,
    // 648 for kv_sc 1). bf16: [cap][nkv][hd].
    if (s.kv_fmt == IKF_KV_ML8_4) {
        for (int il = 0; il < s.n_slot; ++il) {
            const impl::Layer & l = s.L[il];
            if (l.hd != 128 || (l.n_head_kv * l.hd) % 256 != 0) {
                return fail("ml8_4 KV needs head_dim 128 and n_head_kv*head_dim a multiple of 256 (IKF_KV=bf16 otherwise)");
            }
        }
        if (!s.api.kv_init(s.n_slot, s.D, 128, s.nkv_max)) {
            return fail("ml8_4 KV LUT registry unavailable (IKF_KV=bf16 selects bf16 KV)");
        }
        s.kvtmp = s.fa((int64_t) TS * 2 * s.nk_max);
        if (!s.kvtmp) return fail("KV scratch allocation failed");
    }

    // two-card slot map (P6b-1). Visits: prelude [0, start), passes (visit = start + p*len + k; slot = ip for pass 0,
    // n_phys + (p-1)*len + k after), tail (visit = start + n_passes*len + (il - end)). Visits < S run on dev 0.
    s.conv_elems = (size_t) (s.nconv - 1) * s.nsconv;
    {
        std::vector<int> visit_of((size_t) s.n_slot, -1);
        for (int il = 0; il < s.start; ++il) visit_of[il] = il;
        for (int p = 0; p < s.n_passes; ++p) {
            for (int k = 0; k < s.len; ++k) {
                visit_of[p == 0 ? s.start + k : s.n_phys + (p - 1) * s.len + k] = s.start + p * s.len + k;
            }
        }
        for (int il = s.end; il < s.n_phys; ++il) visit_of[il] = s.start + s.n_passes * s.len + (il - s.end);
        for (int v : visit_of) {
            if (v < 0 || v >= s.n_slot) return fail("visit slot map is inconsistent");
        }
        int S = s.n_slot;
        if (const char * e = std::getenv("IKF_PIPE_SPLIT"); e && *e) {
            S = std::atoi(e);
            if (S <= 0 || S > s.n_slot) return fail("IKF_PIPE_SPLIT must be in 1..n_slot");
        }
        int ords[2] = { 0, 1 };
        if (const char * e = std::getenv("IKF_PIPE_DEVS"); e && *e && std::sscanf(e, "%d,%d", &ords[0], &ords[1]) != 2) {
            return fail("IKF_PIPE_DEVS must be D0,D1");
        }
        s.pipe_S = S;
        s.pipe_chk = [] { const char * e = std::getenv("IKF_PIPE_CHECK"); return e && std::atoi(e) == 1; }();
        const int ndev = (S < s.n_slot || s.tp2) ? 2 : 1;
        if (s.tp2 && S < s.n_slot) return fail("IKF_TP=2 and IKF_PIPE_SPLIT are exclusive");
        s.owner_dev.assign((size_t) s.n_slot, 0);
        s.loc.assign((size_t) s.n_slot, 0);
        memck("after scratch / before arenas");
        s.arenas.assign((size_t) ndev, impl::DevArena());
        for (int il = 0; il < s.n_slot; ++il) {
            const int dv = visit_of[il] < S ? 0 : 1;
            s.owner_dev[il] = dv;
            s.loc[il] = s.arenas[dv].n_loc++;
            if (s.tp2) s.arenas[1].n_loc++;   // IKF_TP=2: both cards hold every slot (same local index)
        }
        for (int dv = 0; dv < ndev; ++dv) {
            s.arenas[dv].ord = ords[dv];
            s.arenas[dv].conv_seq = (size_t) s.arenas[dv].n_loc * s.conv_elems;
        }
        s.arenas[0].st = s.st;
        s.two_card = ndev == 2 && !s.tp2;
        if (!s.tp2 && s.two_card != (s.arenas.size() == 2)) return fail("two-card layout: arena count does not match the split");
        for (int il = 0; il < s.n_slot; ++il) {
            if (s.owner_dev[il] != 0 && !s.two_card) return fail("visit slot owned by device 1 without a two-card layout");
        }
        if (s.two_card) {
            if (!s.api.xdev_slot_bytes || !s.api.xdev_alloc_slot || !s.api.xdev_send || !s.api.xdev_recv ||
                !s.api.xdev_copy_peer) {
                return fail("IKF_PIPE_SPLIT needs the ikf_xdev_* entries (ggml-cuda inkling ik-xdev.cu)");
            }
            // a pass restart at or after the cut reads PRE, which device 0 wrote when the cut is past the prelude
            bool restart1 = false;
            for (int p = 1; p < s.n_passes; ++p) restart1 = restart1 || s.start + p * s.len >= S;
            s.pre_send = restart1 && S >= s.start;
            const size_t xb = s.api.xdev_slot_bytes(IKF_MAX_STATES + 1, s.chunk, s.D);
            s.xslot = xb ? s.api.xdev_alloc_slot(xb) : nullptr;
            s.xerr = (unsigned *) s.api.xdev_alloc_slot(6 * sizeof(unsigned));   // three handoffs: main, MSG, BANKS
            const size_t xbm = s.api.xdev_slot_bytes(1, s.len * 4 * IKF_MS_T, s.D);
            const size_t xbb = s.api.xdev_slot_bytes(IKF_MAX_STATES, s.chunk, s.D);
            s.xslot_m = xbm ? s.api.xdev_alloc_slot(xbm) : nullptr;
            s.xslot_b = xbb ? s.api.xdev_alloc_slot(xbb) : nullptr;
            if (!s.xslot || !s.xerr || !s.xslot_m || !s.xslot_b) return fail("two-card handoff buffer allocation failed");
            s.xerr_h = (unsigned *) s.api.rt_host_malloc(6 * sizeof(unsigned));
            if (!s.xerr_h) return fail("two-card handoff flag buffer allocation failed");
            s.allocs.push_back({ s.xerr_h, true });
            // every weight the engine reads through a device pointer must sit on device arenas[0].ord. The loader splits the
            // layers over the visible devices unless told not to (--split-mode none --main-gpu 0).
            if (!s.api.rt_ptr_device) return fail("IKF_PIPE_SPLIT needs ikf_rt_ptr_device (ik-engine-misc.cu)");
            {
                const int d0 = s.arenas[0].ord;
                const ggml_tensor * bad_t = nullptr;
                int bad_dev = -1;
                auto chk = [&](const ggml_tensor * t) {
                    if (bad_t || !t) return;
                    const int d = s.api.rt_ptr_device(t->data);
                    if (d != d0) {
                        bad_t = t;
                        bad_dev = d;
                    }
                };
                for (const impl::Layer & l : s.L) {
                    for (const impl::Wt * w : { &l.wq, &l.wk, &l.wv, &l.wo, &l.wqkv_gate, &l.attn_rel, &l.attn_sink_proj,
                                                &l.attn_k_conv_proj, &l.attn_v_conv_proj, &l.gate_inp }) {
                        chk(w->t);
                    }
                    if (!s.exps_released) {   // released expert tensors point at the sentinel buffer: not checked
                        chk(l.gu);
                        chk(l.dn);
                    }
                    chk(l.attn_norm);
                    chk(l.ffn_norm);
                    chk(l.attn_res_query);
                    chk(l.ffn_res_query);
                    chk(l.exp_bias);
                    chk(l.ffn_post_conv);
                    chk(l.attn_post_conv);
                }
                for (const impl::loop_layer & lp : s.loops) {
                    chk(lp.msg_query);
                    for (const ggml_tensor * c : lp.ctrl_down) chk(c);
                    for (const ggml_tensor * c : lp.ctrl_gain) chk(c);
                    for (const ggml_tensor * c : lp.ctrl_forget) chk(c);
                }
                chk(model.output_norm);
                chk(model.output_res_query);
                chk(model.tok_norm);
                if (!host_head) chk(model.output);
                if (model.tok_embd && model.tok_embd->buffer && !ggml_backend_buffer_is_host(model.tok_embd->buffer)) {
                    chk(model.tok_embd);
                }
                if (bad_t) {
                    LLAMA_LOG_ERROR("%s: tensor '%s' (data %p) is on device %d, the two-card split needs device %d: the loader "
                                    "split the model over the visible devices; start the server with --split-mode none --main-gpu 0\n",
                                    __func__, bad_t->name, (const void *) bad_t->data, bad_dev, d0);
                    return fail("model weights are not all on the split's device 0");
                }
            }
            // device 1 reads device-0 memory (handoff slot, loader weights, query copies): peer access 1 -> 0 is required
            if (!s.api.rt_enable_peer || !s.dev_enter(1)) return fail("IKF_PIPE_SPLIT needs ikf_rt_enable_peer and set_device");
            const int peer10 = s.api.rt_enable_peer(s.arenas[0].ord);
            if (!s.dev_enter(0)) return fail("device switch failed");
            if (peer10 < 0) return fail("peer access device 1 -> device 0 refused by the runtime");
            const int peer01 = s.api.rt_enable_peer(s.arenas[1].ord);   // informational: device 0 -> 1 is not needed
            LLAMA_LOG_WARN("%s: peer access 1 -> 0 enabled (%s); 0 -> 1 %s\n", __func__, peer10 == 1 ? "already" : "new",
                           peer01 == 0 ? "enabled" : peer01 == 1 ? "already enabled" : "refused");
            if (s.lk.on || s.pf_on || s.oracle_on) {
                LLAMA_LOG_WARN("%s: IKF_PIPE_SPLIT: IKF_PREFETCH, IKF_PREFETCH_ORACLE and lookahead off\n", __func__);
            }
            s.lk.on = false;
            s.pf_on = false;
            s.oracle_on = false;
            LLAMA_LOG_WARN("%s: IKF_PIPE_SPLIT=%d: device 0 runs visits [0, %d), device 1 [%d, %d); eager, no graphs\n",
                           __func__, S, S, S, s.n_slot);
        }
        // IKF_EXPERT_SPLIT=<f> (P7a): the experts [n_expert - round(f * n_expert), n_expert) of every MoE layer run on device 1
        // (xs_build copies them, xs_moe runs them). Device 0 keeps every expert. Eager only; exclusive with IKF_PIPE_SPLIT.
        if (const char * e = std::getenv("IKF_EXPERT_SPLIT"); e && *e) {
            const double f = std::atof(e);
            const int n1 = (int) (f * s.n_expert + 0.5);
            if (s.two_card) return fail("IKF_EXPERT_SPLIT and IKF_PIPE_SPLIT are exclusive");
            if (!(f > 0.0) || f >= 1.0 || n1 < 1 || n1 >= s.n_expert) {
                return fail("IKF_EXPERT_SPLIT must be a fraction in (0, 1) that leaves at least one expert on each device");
            }
            if (!s.api.moe_wmma_x || !s.api.xs_dev1 || !s.api.moe_flush || !s.api.ev_new || !s.api.ev_record || !s.api.ev_wait ||
                !s.api.rt_set_device || !s.api.rt_enable_peer || !s.api.stream_create || !s.api.memcpy) {
                return fail("IKF_EXPERT_SPLIT needs ikf_xsplit_dev1 and ikf_moe_wmma_x (ggml-cuda inkling), rfp_moe_flush_combine, and the event, device and peer calls");
            }
            s.xs_ord0 = s.arenas[0].ord;
            s.xs_ord1 = ords[1];
            s.xs_lo1 = s.n_expert - n1;
            s.xs_on = true;
            // device 1 reads device-0 memory (activations, stage): peer access 1 -> 0 is required
            if (!s.xs_enter(1)) return fail("IKF_EXPERT_SPLIT: device switch failed");
            const int peer10 = s.api.rt_enable_peer(s.xs_ord0);
            if (!s.xs_enter(0)) return fail("IKF_EXPERT_SPLIT: device switch failed");
            if (peer10 < 0) return fail("IKF_EXPERT_SPLIT: peer access device 1 -> device 0 refused by the runtime");
            if (s.lk.on || s.pf_on || s.oracle_on) {
                LLAMA_LOG_WARN("%s: IKF_EXPERT_SPLIT: IKF_PREFETCH, IKF_PREFETCH_ORACLE and lookahead off\n", __func__);
            }
            s.lk.on = false;
            s.pf_on = false;
            s.oracle_on = false;
            LLAMA_LOG_WARN("%s: IKF_EXPERT_SPLIT=%s: device %d holds experts [%d, %d) of every MoE layer; eager, no graphs\n",
                           __func__, e, s.xs_ord1, s.xs_lo1, s.n_expert);
        }
        // IKF_TP=1 (P8a): MoE F-split across both cards (tp_build repacks the experts; tp_moe runs every routed pair on both
        // slices and exchanges the partial as ml16_12). Split layers: NVFP4 (default or 16-byte order); other layers stay
        // unsplit on device 0. Exclusive with the two-card pipeline and P7a. No eligible layer: IKF_TP is left off (warning).
        if (const char * e = std::getenv("IKF_TP"); e && *e && std::atoi(e) == 1) {
            if (s.two_card) return fail("IKF_TP and IKF_PIPE_SPLIT are exclusive");
            if (s.xs_on) return fail("IKF_TP and IKF_EXPERT_SPLIT are exclusive");
            if (!s.api.moe_wmma || !s.api.tp_tables || !s.api.tp_encode || !s.api.tp_decode_add || !s.api.xdev_send ||
                !s.api.xdev_pull || !s.api.xdev_alloc_slot || !s.api.xdev_slot_bytes || !s.api.ev_new || !s.api.ev_record ||
                !s.api.ev_wait || !s.api.rt_set_device || !s.api.rt_enable_peer || !s.api.stream_create || !s.api.memcpy ||
                !s.api.stream_sync) {
                return fail("IKF_TP needs ikf_tp_* and ikf_xdev_* (ggml-cuda inkling), ikf_moe_wmma, and the event, device and peer calls");
            }
            int n_split = 0;
            for (int il = 0; il < s.n_slot; ++il) {
                n_split += impl::tp_layer_ok(s.L[il]) ? 1 : 0;
            }
            if (n_split == 0) {
                LLAMA_LOG_WARN("%s: IKF_TP: no MoE layer is splittable (NVFP4 with F a multiple of 128, F >= 256): off\n", __func__);
            } else {
            LLAMA_LOG_WARN("%s: IKF_TP: %d of %d MoE layers split (the others run unsplit on device 0)\n", __func__, n_split, s.n_slot);
            s.xs_ord0 = s.arenas[0].ord;   // device-ordinal pair for xs_enter (the same two devices as IKF_EXPERT_SPLIT)
            s.xs_ord1 = ords[1];
            s.tp_on = true;
            // device 1 reads device-0 memory (activations, route ids and weights): peer access 1 -> 0 is required
            if (!s.xs_enter(1)) return fail("IKF_TP: device switch failed");
            const int peer10 = s.api.rt_enable_peer(s.xs_ord0);
            if (!s.xs_enter(0)) return fail("IKF_TP: device switch failed");
            if (peer10 < 0) return fail("IKF_TP: peer access device 1 -> device 0 refused by the runtime");
            if (s.lk.on || s.pf_on || s.oracle_on) {
                LLAMA_LOG_WARN("%s: IKF_TP: IKF_PREFETCH, IKF_PREFETCH_ORACLE and lookahead off\n", __func__);
            }
            s.lk.on = false;
            s.pf_on = false;
            s.oracle_on = false;
            LLAMA_LOG_WARN("%s: IKF_TP=%s: MoE F-split over devices %d (columns [0, F0)) and %d (the rest); eager, no graphs\n",
                           __func__, e, s.xs_ord0, s.xs_ord1);
            }
        }
        if (s.tp2) {
            if (s.xs_on) return fail("IKF_TP=2 and IKF_EXPERT_SPLIT are exclusive");
            if (!s.api.tp_xchg || !s.api.tp_xchg_units || !s.api.xdev_send || !s.api.xdev_pull || !s.api.xdev_alloc_slot ||
                !s.api.ev_new || !s.api.ev_record || !s.api.ev_wait || !s.api.rt_enable_peer || !s.api.ml8_repack ||
                !s.api.memset || !s.api.rt_host_malloc) {
                return fail("IKF_TP=2 needs ikf_tp_xchg and the ikf_xdev_* / event / peer calls (ggml-cuda inkling)");
            }
            if (!s.dev_enter(1)) return fail("IKF_TP=2: device switch failed");
            const int peer10 = s.api.rt_enable_peer(s.arenas[0].ord);
            if (!s.dev_enter(0)) return fail("IKF_TP=2: device switch failed");
            if (peer10 < 0) return fail("IKF_TP=2: peer access device 1 -> device 0 refused by the runtime");
            s.lk.on = false;
            s.pf_on = false;
            s.oracle_on = false;
            LLAMA_LOG_WARN("%s: IKF_TP=2: eager, chunk %d, lookahead / prefetch off\n", __func__, s.chunk);
        }
        // IKF_TP_SIDE=<mask> (debug, bisect): TP's side effects with no visit using TP. Bits: 0x1 graphs off, 0x2 lookahead and
        // prefetch off, 0x4 peer access 1 -> 0, 0x8 TP streams, events and slots, 0x10 also the expert slices, 0x20 no prefill pp.
        if (const char * e = std::getenv("IKF_TP_SIDE"); e && *e) {
            const unsigned mask = (unsigned) std::strtoul(e, nullptr, 0);
            if (mask & ~0x3Fu) return fail("IKF_TP_SIDE: unknown bit");
            if (s.two_card) return fail("IKF_TP_SIDE and IKF_PIPE_SPLIT are exclusive");
            s.tp_side = mask;
            s.xs_ord0 = s.arenas[0].ord;
            s.xs_ord1 = ords[1];
            if (mask & 0x2) {
                s.lk.on = false;
                s.pf_on = false;
                s.oracle_on = false;
            }
            if (mask & 0x4) {
                if (!s.xs_enter(1)) return fail("IKF_TP_SIDE: device switch failed");
                const int peer10 = s.api.rt_enable_peer(s.xs_ord0);
                if (!s.xs_enter(0)) return fail("IKF_TP_SIDE: device switch failed");
                if (peer10 < 0) return fail("IKF_TP_SIDE: peer access device 1 -> device 0 refused by the runtime");
            }
            LLAMA_LOG_WARN("%s: IKF_TP_SIDE=0x%x: TP side effects applied, no visit uses TP\n", __func__, mask);
        }
    }
    // conv history arena (one block per device, all of its visit slots) and its snapshot ring
    for (int dv = 0; dv < (int) s.arenas.size(); ++dv) {
        impl::DevArena & a = s.arenas[dv];
        if (dv > 0) {
            if (!s.dev_enter(dv)) return fail("device switch failed");
            a.st = s.api.stream_create();
            if (!a.st) return fail("stream creation failed");
        }
        a.conv  = (float *) s.dalloc_on(dv, (size_t) s.n_seq * a.conv_seq * sizeof(float));
        a.snap  = (float *) s.dalloc_on(dv, (size_t) s.n_seq * s.sn_tot() * a.conv_seq * sizeof(float));
        if (!a.conv || !a.snap) return fail("conv state allocation failed");
    }
    if (!s.dev_enter(0)) return fail("device switch failed");
    s.sq.assign((size_t) s.n_seq, impl::Seq());

    // fast rewind (IKF_REWIND_FAST, default off): step arena of n_tok conv histories per sequence. The four conv sites
    // (K and V of attn prep, attn post conv, ffn post conv) must cover every channel of a visit.
    {
        const char * e_fast = std::getenv("IKF_REWIND_FAST");
        const char * e_chk  = std::getenv("IKF_REWIND_CHECK");
        const char * e_run  = std::getenv("IKF_RUNNER");
        s.fast_rw = e_fast && std::atoi(e_fast) != 0 && !(e_run && std::atoi(e_run) != 0) && s.api.conv_steps != nullptr;
        // the runner records the visit ops: the new paths stay off under IKF_RUNNER (their kernels are not recorded)
        const bool no_run = !(e_run && std::atoi(e_run) != 0);
        const char * e_cf = std::getenv("IKF_CTRL_FUSED");
        const char * e_c1 = std::getenv("IKF_CONV_STEPS1");
        const char * e_r3 = std::getenv("IKF_ROUTER_T32");
        if (!e_r3 && ikf_t32_first() && no_run) {
            // the backend reads IKF_ROUTER_T32 on its first router launch (ikf_router_tmax): set it before that
#if defined(_WIN32)
            _putenv_s("IKF_ROUTER_T32", "1");
#else
            setenv("IKF_ROUTER_T32", "1", 0);
#endif
            e_r3 = "1";
        }
        const int cfm = e_cf ? std::atoi(e_cf) : 0;
        s.ctrl_fused_mode = no_run && s.api.ctrl_fused != nullptr && (cfm == 1 || (cfm == 2 && s.api.ctrl_fused2 != nullptr)) ? cfm : 0;
        s.ctrl_fused_on = s.ctrl_fused_mode != 0;
        s.conv2_on      = e_c1 && std::atoi(e_c1) == 1 && s.fast_rw && s.api.conv_steps2 != nullptr;
        s.router_t32    = e_r3 && std::atoi(e_r3) == 1 && no_run;
        for (int il = 0; il < s.n_slot && s.fast_rw; ++il) {
            if (2 * s.L[il].nk + 2 * s.D != s.nsconv) s.fast_rw = false;
        }
        // IKF_REWIND_STEPS=<n>: step slots per sequence, clamped to [2, ikf_t_fast()]; unset: ikf_t_fast()
        const char * e_rs = std::getenv("IKF_REWIND_STEPS");
        const int rs = e_rs ? std::min(std::max(std::atoi(e_rs), 2), ikf_t_fast()) : ikf_t_fast();
        if (s.fast_rw) {
            s.n_tok = rs;
            for (int dv = 0; dv < (int) s.arenas.size(); ++dv) {
                impl::DevArena & a = s.arenas[dv];
                a.steps = (float *) s.dalloc_on(dv, (size_t) s.n_seq * s.n_tok * a.conv_seq * sizeof(float));
            }
            s.fast_rw = s.arenas[0].steps != nullptr;
        }
        if (e_rs) {
            LLAMA_LOG_INFO("%s: IKF_REWIND_STEPS=%d (steps arena %.1f MiB)\n", __func__, rs,
                           s.fast_rw ? (double) s.n_seq * rs * s.arenas[0].conv_seq * sizeof(float) / (1024.0 * 1024.0) : 0.0);
        }
        {
            const char * e_fold = std::getenv("IKF_CONV_FOLD");   // WO / MO conv steps from the post conv + mix
            s.conv_fold = e_fold && std::atoi(e_fold) == 1 && s.fast_rw && s.api.post_mix_cs != nullptr;
            const char * e_wo = std::getenv("IKF_WO_PMA");   // WO GEMV + post conv + mix in one launch pair
            s.wo_pma = e_wo && std::atoi(e_wo) == 1 && s.fast_rw && s.api.wo_post_mix != nullptr && !s.tp2;   // TP: WO partial exchanged first
        }
        {
            const char * e_ckv = std::getenv("IKF_CSFOLD");   // K / V conv steps from the attention prep
            s.conv_kv = e_ckv && std::atoi(e_ckv) == 1 && s.fast_rw;
        }
        s.fast_chk = s.fast_rw && e_chk && std::atoi(e_chk) != 0 && !s.two_card;
        if (s.fast_chk) {
            s.chk_conv = s.fa((int64_t) s.arenas[0].conv_seq);
            s.chk_fast = s.fa((int64_t) s.arenas[0].conv_seq);
            s.chk_snap = s.fa((int64_t) s.sn_tot() * (int64_t) s.arenas[0].conv_seq);
            s.fast_chk = s.chk_conv && s.chk_fast && s.chk_snap;
        }
        if (e_fast && std::atoi(e_fast) != 0) {
            LLAMA_LOG_INFO("%s: inkling fast rewind %s (steps %zu MiB, check %d)\n", __func__, s.fast_rw ? "on" : "off",
                           s.fast_rw ? (size_t) s.n_seq * s.n_tok * s.arenas[0].conv_seq * sizeof(float) >> 20 : (size_t) 0,
                           (int) s.fast_chk);
        }
    }
    // SWA ring slack: a restore to q is exact iff n_past - q <= cap - n_swa + 1 (see impl::rewind)
    s.swa_slack = INT64_MAX;
    for (int il = 0; il < s.n_slot; ++il) {
        if (s.L[il].swa) s.swa_slack = std::min<int64_t>(s.swa_slack, (int64_t) s.L[il].cap - s.n_swa + 1);
    }

    // per-visit KV and conv state; SWA attention-residual query replicated x3 (the stacked q/k/v mix of a loop pass)
    for (int il = 0; il < s.n_slot; ++il) {
        impl::Layer & l = s.L[il];
        const bool ml8 = s.kv_fmt == IKF_KV_ML8_4;
        const size_t kvb = (size_t) s.n_seq * l.cap * s.kv_row_bytes(l);   // [n_seq][cap] rows
        (void) ml8;
        const int dv = s.owner_dev[il];
        l.kc = s.dalloc_on(dv, kvb);
        l.vc = s.dalloc_on(dv, kvb);
        l.conv = s.conv_slot(0, il);
        if (!l.kc || !l.vc) {
            return fail("KV or conv state allocation failed");
        }
        if (l.swa && s.swa_stage_on) {   // IKF_VR_SWASTAGE: one-sequence staging ring of this SWA visit
            l.cap_st = s.n_swa + s.chunk;
            const size_t sb = (size_t) l.cap_st * s.kv_row_bytes(l);
            l.stg_k = s.dalloc_on(dv, sb);
            l.stg_v = s.dalloc_on(dv, sb);
            if (!l.stg_k || !l.stg_v) return fail("SWA staging ring allocation failed");
        }
        if (ml8) {
            if (!s.dev_enter(dv)) return fail("device switch failed");
            l.lutk = s.api.kv_lut(il, 0);
            l.lutv = s.api.kv_lut(il, 1);
            if (!l.lutk || !l.lutv) return fail("ml8_4 KV LUT missing for a visit slot");
            if (!s.dev_enter(0)) return fail("device switch failed");
        }
        if (l.swa && l.attn_res_query) {
            l.qq = (float *) s.dalloc_on(dv, (size_t) 3 * D * sizeof(float));
            if (!l.qq) return fail("query replication allocation failed");
            // the query row is read on device 0 and written on device dv through the host (no cross-device copy)
            std::vector<float> qrow((size_t) D);
            if (!s.dev_enter(0) ||
                s.api.memcpy(qrow.data(), l.attn_res_query->data, (size_t) D * sizeof(float), 1, s.arenas[0].st) != 0) {
                return fail("query replication failed");
            }
            if (!s.dev_enter(dv)) return fail("device switch failed");
            for (int j = 0; j < 3; ++j) {
                if (s.api.memcpy(l.qq + (size_t) j * D, qrow.data(), (size_t) D * sizeof(float), 0, s.arenas[dv].st) != 0) {
                    return fail("query replication failed");
                }
            }
            if (s.api.stream_sync(s.arenas[dv].st) != 0 || !s.dev_enter(0)) return fail("query replication failed");
        }
    }
    if (!s.dev_enter(0)) return fail("device switch failed");
    if (s.api.stream_sync(s.st) != 0) return fail("state init failed");

    // ML8_FP8 dense weights (ml8-8): repacked in place once per tensor into the IKF_W_ML8 layout (same bytes; the
    // ggml path cannot read them afterwards, so a process uses them through the fast path only). Loop passes share
    // the physical layer's tensors, hence the process-wide set.
    if (!s.dev_enter(0)) return fail("device switch failed");   // the repacks are device-0 work (the two-card block left it)
    if (s.tp2 && !s.tp2_cut()) return fail("IKF_TP=2: weight shards failed");
    {
        static std::mutex mu;
        static std::set<const void *> done;
        std::vector<const ggml_tensor *> ml8;
        auto add = [&](const ggml_tensor * t) {
            if (t && t->type == GGML_TYPE_ML8_FP8 && std::find(ml8.begin(), ml8.end(), t) == ml8.end()) ml8.push_back(t);
        };
        for (const impl::Layer & l : s.L) {
            for (const impl::Wt * w : { &l.wq, &l.wk, &l.wv, &l.wo, &l.wqkv_gate, &l.attn_rel, &l.attn_sink_proj,
                                        &l.attn_k_conv_proj, &l.attn_v_conv_proj }) {
                add(w->t);
            }
        }
        for (const auto & lp : s.loops) {
            for (int j = 0; j < 4; ++j) { add(lp.ctrl_down[j]); add(lp.ctrl_gain[j]); add(lp.ctrl_forget[j]); }
        }
        if (!s.head_host) add(model.output);   // host head: no device repack (its ML8 copy is made below)
        if (!ml8.empty()) {
            if (!s.api.ml8_repack || !s.api.ml8_to_bf16) return fail("ML8_FP8 dense weights need ikf_ml8_repack / ikf_ml8_to_bf16");
            size_t max_bytes = 0;
            for (const ggml_tensor * t : ml8) {
                max_bytes = std::max(max_bytes, ggml_nbytes(t));
                if (t != model.output) s.w16_elems = std::max<size_t>(s.w16_elems, (size_t) t->ne[0] * t->ne[1]);
            }
            std::lock_guard<std::mutex> lk(mu);
            void * tmp = s.api.rt_malloc(max_bytes);
            if (!tmp) return fail("ML8 repack scratch allocation failed");
            if (ikf_mem_log()) {
                LLAMA_LOG_WARN("IKF_MEM repack tmp %zu bytes\n", max_bytes);
                memck("before ML8 repack");
            }
            int n_new = 0;
            for (const ggml_tensor * t : ml8) {
                if (t->ne[0] % 32 != 0 || t->ne[2] != 1 || t->ne[3] != 1) {
                    s.api.rt_free(tmp);
                    return fail("ML8_FP8 dense weight shape not supported");
                }
                if (done.count(t->data)) continue;
                if (!s.api.ml8_repack(t->data, (int) t->ne[1], (int) t->ne[0], tmp, s.st)) {
                    s.api.rt_free(tmp);
                    LLAMA_LOG_ERROR("%s: ML8 repack of '%s' failed: buffer %s, data %p, %lld bytes, rows %lld, K %lld, current device %d, "
                                    "pointer device %d\n", __func__, t->name, t->buffer ? ggml_backend_buffer_name(t->buffer) : "none",
                                    (const void *) t->data, (long long) ggml_nbytes(t), (long long) t->ne[1], (long long) t->ne[0],
                                    s.api.rt_get_device ? s.api.rt_get_device() : -1,
                                    s.api.rt_ptr_device ? s.api.rt_ptr_device(t->data) : -2);
                    return fail("ML8 repack failed");
                }
                done.insert(t->data);
                ++n_new;
            }
            const int rc = s.api.stream_sync(s.st);
            s.api.rt_free(tmp);
            if (rc != 0) return fail("ML8 repack failed");
            if (s.w16_elems) {
                s.w16 = (uint16_t *) s.dalloc(s.w16_elems * sizeof(uint16_t));
                if (!s.w16) return fail("ML8 dequant scratch allocation failed");
            }
            LLAMA_LOG_INFO("%s: inkling fast path: %zu ML8_FP8 dense weights (%d repacked now)\n", __func__, ml8.size(), n_new);
        }
    }

    // IKF_HEAD_ML8=1 (default off): ML8 copy of the bf16 LM head for decode / verify (head_logits, n <= IKF_MS_T).
    // output.weight stays bf16 (DSpark drafter, shortlist gather). Extra device bytes: rows*K + rows*K/32*2.
    if (const char * e = std::getenv("IKF_HEAD_ML8"); e && std::atoi(e) != 0) {
        const ggml_tensor * ho = model.output;
        if (ho->type != GGML_TYPE_BF16 || ho->ne[0] % 32 != 0 || ho->ne[1] < s.V || ho->ne[2] != 1 || ho->ne[3] != 1) {
            if (s.head_host) return fail("IKF_HEAD_ML8: host output.weight must be bf16 with K % 32 == 0 and rows >= V");
            LLAMA_LOG_WARN("%s: IKF_HEAD_ML8 ignored: output.weight must be bf16 with K %% 32 == 0 and rows >= V\n", __func__);
        } else {
            const int K = (int) ho->ne[0];
            const size_t bytes = (size_t) s.V * K + (size_t) s.V * (K / 32) * sizeof(uint16_t);
            memck("before head");
            s.head_ml8 = s.dalloc(bytes);
            if (!s.head_ml8 || !s.api.ml8_quantize) {
                return fail("IKF_HEAD_ML8: ML8 head copy failed");
            }
            if (s.head_host) {
                // host head (G114): staged and quantized in row chunks through one small device temporary (was the whole
                // 883 MB bf16 head staged at once; the HIP runtime kept that freed block, so it stayed resident). ML8
                // blocks are per 32 values of a row, so chunked quantization writes the same bytes: each chunk's e4m3
                // rows and fp16 scale rows are copied to their places in the [V][K] e4m3 | [V][K/32] fp16 layout.
                const int CR = 8192;
                const size_t chb = (size_t) CR * K * sizeof(uint16_t), chq = (size_t) CR * K + (size_t) CR * (K / 32) * sizeof(uint16_t);
                char * tmp = (char *) s.api.rt_malloc(chb + chq);
                if (!tmp) return fail("IKF_HEAD_ML8: host head staging allocation failed");
                bool ok = true;
                for (int r0 = 0; ok && r0 < s.V; r0 += CR) {
                    const int cr = std::min(CR, s.V - r0);
                    char * qd = tmp + chb;
                    uint8_t * hq = (uint8_t *) s.head_ml8;
                    ok = s.api.memcpy(tmp, (const char *) ho->data + (size_t) r0 * ho->nb[1], (size_t) cr * K * sizeof(uint16_t), 0, s.st) == 0 &&
                         s.api.ml8_quantize(tmp, cr, K, qd, s.st) &&
                         s.api.memcpy(hq + (size_t) r0 * K, qd, (size_t) cr * K, 2, s.st) == 0 &&
                         s.api.memcpy(hq + (size_t) s.V * K + (size_t) r0 * (K / 32) * sizeof(uint16_t), qd + (size_t) cr * K,
                                      (size_t) cr * (K / 32) * sizeof(uint16_t), 2, s.st) == 0;
                }
                const int rc = s.api.stream_sync(s.st);
                s.api.rt_free(tmp);
                if (!ok || rc != 0) {
                    return fail("IKF_HEAD_ML8: ML8 head copy failed");
                }
            } else if (!s.api.ml8_quantize(ho->data, s.V, K, s.head_ml8, s.st) || s.api.stream_sync(s.st) != 0) {
                return fail("IKF_HEAD_ML8: ML8 head copy failed");
            }
            LLAMA_LOG_INFO("%s: inkling fast path: LM head copy in ML8 (%zu bytes, decode/verify)\n", __func__, bytes);
        }
    }

    {
        const char * e_d = std::getenv("IKF_PIPE_DIFF");
        s.diff_on = e_d && std::atoi(e_d) != 0;
        const char * e_o = std::getenv("IKF_PIPE_DIFF_OUT");
        s.diff_out = e_o && *e_o ? e_o : "ikf_pipe_diff.bin";
        const char * e_r = std::getenv("IKF_PIPE_DIFF_REF");
        if (e_r && *e_r) s.diff_ref = e_r;
        const char * e_c = std::getenv("IKF_PIPE_DIFF_CHUNK");
        if (e_c && *e_c) s.diff_target = std::atoi(e_c);
        const char * e_v = std::getenv("IKF_PIPE_DIFF_VISIT");   // the traced visit (both runs must use the same value)
        if (e_v && *e_v) s.diff_visit_id = std::atoi(e_v);
        const char * e_nf = std::getenv("IKF_NO_FUSE_POST");
        s.no_fuse_post = e_nf && std::atoi(e_nf) != 0;
        if (s.diff_on) {
            LLAMA_LOG_WARN("%s: IKF_PIPE_DIFF: eager on both sides (no graphs, no lookahead)%s\n", __func__,
                           s.no_fuse_post ? "" : "; set IKF_NO_FUSE_POST=1 on both sides for an exact trace");
        }
    }
    // IKF_GPU_ARGMAX / IKF_PIPE (off unless the flag is set and the kernels are present; the logits path is the fallback).
    // IKF_PIPE adds the one-step lookahead for a single sequence; its token_embd copy lets the lookup run on device.
    s.LOG0 = s.LOG;
    {
        const char * e_am = std::getenv("IKF_GPU_ARGMAX");
        const char * e_pp = std::getenv("IKF_PIPE");
        const char * e_rn = std::getenv("IKF_RUNNER");
        const bool want_am = e_am && std::atoi(e_am) != 0;
        const bool want_pp = e_pp && std::atoi(e_pp) != 0 && !s.two_card && !s.diff_on && !s.xs_on && !s.tp_on && !(s.tp_side & 0x20) && !s.tp2;
        if (s.two_card && e_pp && std::atoi(e_pp) != 0) LLAMA_LOG_WARN("%s: IKF_PIPE is off under IKF_PIPE_SPLIT\n", __func__);
        const bool runner  = e_rn && std::atoi(e_rn) != 0;
        const bool am_ok   = s.api.argmax_rows && s.api.ev_sync && s.api.ev_new && s.api.ev_record && s.api.ev_free &&
                             !runner && !s.lk.on && !s.pf_on && !s.oracle_on;
        if ((want_am || want_pp) && !am_ok) {
            LLAMA_LOG_WARN("%s: IKF_GPU_ARGMAX / IKF_PIPE ignored (kernels or events missing, or runner / route / prefetch debug on)\n", __func__);
        } else if (want_am) {
            s.IDS      = (int32_t *) s.dalloc((size_t) IKF_MAX_CHUNK * sizeof(int32_t));
            s.ids_ring = (int32_t *) s.api.rt_host_malloc((size_t) 2 * IKF_MAX_CHUNK * sizeof(int32_t));
            if (!s.IDS || !s.ids_ring) return fail("argmax buffer allocation failed");
            s.allocs.push_back({ s.ids_ring, true });
            std::memset(s.ids_ring, 0, (size_t) 2 * IKF_MAX_CHUNK * sizeof(int32_t));
            for (int h = 0; h < 2; ++h) {
                s.dev_enter(s.two_card ? 1 : 0);   // the ids event is recorded on the device-1 stream under the split
                s.ev_ids[h] = s.api.ev_new();
                s.dev_enter(0);
                s.ev_h2d[h] = s.api.ev_new();
                if (!s.ev_ids[h] || !s.ev_h2d[h]) return fail("argmax event allocation failed");
            }
            if (s.two_card || s.tp2) {   // device 1's staging guard: the event lives on device 1 (recorded on its stream)
                s.dev_enter(1);
                s.ev_h2d_d1 = s.api.ev_new();
                s.dev_enter(0);
                if (!s.ev_h2d_d1) return fail("argmax event allocation failed");
            }
            if (s.api.gumbel_rows) {
                s.GUM     = (int32_t *) s.dalloc((size_t) impl::gum_n * sizeof(int32_t));
                s.gum_ring = (int32_t *) s.api.rt_host_malloc((size_t) impl::gum_n * sizeof(int32_t));
                if (!s.GUM || !s.gum_ring) return fail("gumbel buffer allocation failed");
                s.allocs.push_back({ s.gum_ring, true });
            }
            if (s.api.reject_rows) {
                s.REJ      = (float *) s.dalloc((size_t) impl::gum_n * impl::rej_stride * sizeof(float));
                s.rej_ring = (float *) s.api.rt_host_malloc((size_t) impl::gum_n * impl::rej_stride * sizeof(float));
                if (!s.REJ || !s.rej_ring) return fail("reject buffer allocation failed");
                s.allocs.push_back({ s.rej_ring, true });
            }
            s.gpu_argmax = true;
            LLAMA_LOG_INFO("%s: IKF_GPU_ARGMAX=1: greedy ids on device, logits copied on request\n", __func__);
            if (want_pp) {
                if (s.n_seq != 1) {
                    LLAMA_LOG_WARN("%s: IKF_PIPE is single-sequence only (n_seq %d): off\n", __func__, s.n_seq);
                } else {
                    const size_t slot_n = (size_t) 3 * IKF_MS_T + 2 * IKF_MAX_CHUNK;
                    s.LOG1      = s.fa((int64_t) s.V);
                    s.conv_pre  = s.fa((int64_t) s.arenas[0].conv_seq);
                    s.pipe_stage = (int32_t *) s.api.rt_host_malloc(2 * slot_n * sizeof(int32_t));
                    if (!s.LOG1 || !s.conv_pre || !s.pipe_stage) return fail("pipe buffer allocation failed");
                    s.allocs.push_back({ s.pipe_stage, true });
                    std::memset(s.pipe_stage, 0, 2 * slot_n * sizeof(int32_t));
                    if (s.emb_host) {
                        const size_t nb = ggml_nbytes(model.tok_embd);
                        s.TE = (uint16_t *) s.dalloc(nb);
                        if (!s.TE || s.api.memcpy(s.TE, model.tok_embd->data, nb, 0, s.st) != 0 || s.api.stream_sync(s.st) != 0) {
                            return fail("token_embd device copy failed");
                        }
                        s.emb_dev = true;
                    }
                    s.pipe_on = true;
                    LLAMA_LOG_INFO("%s: IKF_PIPE=1: one-step greedy lookahead (token_embd copied to device: %s)\n", __func__,
                                   s.emb_dev ? "yes" : "no, already device-resident");
                }
            }
        } else if (want_pp) {
            LLAMA_LOG_WARN("%s: IKF_PIPE needs IKF_GPU_ARGMAX=1: off\n", __func__);
        }
    }

    // IKF_PM4=1 (default off): libikpm4 init for each device the engine runs on (arena ordinals)
    {
        const int pm4_ords[2] = { s.arenas[0].ord, s.arenas.size() > 1 ? s.arenas[1].ord : 0 };
        s.pm4.setup(pm4_ords, (int) s.arenas.size());
    }

    // IKF_HEAD_SCREEN=1 (default off): exact screened greedy head (ik-screen.cu), after the gpu_argmax / pipe decisions
    s.screen_setup();

    // P6b-2b: device-1 weights and scratch (split only; the default path skips this block). Device-0 buffers are final here:
    // the ML8 repacks and the head copy above are synced on the device-0 stream.
    if (s.two_card) {
        const char * e_eg = std::getenv("IKF_PIPE_EAGER");
        s.split_graphs = !(e_eg && std::atoi(e_eg) == 1) && !g_split_graphs_failed && !s.diff_on && s.api.ev_new && s.api.ev_record && s.api.ev_wait &&
                         s.api.graph_begin && s.api.graph_end && s.api.graph_launch && s.api.graph_free;
        if (s.split_graphs) {
            s.ev_xfer = s.api.ev_new();
            if (!s.ev_xfer) s.split_graphs = false;
        }
        LLAMA_LOG_WARN("%s: two-card batch graphs %s\n", __func__, s.split_graphs ? "on (device 0 segment, device 1 segment)" : "off (eager)");
        s.ev_send = s.api.ev_new();
        if (!s.ev_send) return fail("two-card handoff event allocation failed");
        s.xdev_spin = [] { const char * e = std::getenv("IKF_XDEV_SPIN"); return e && std::atoi(e) == 1; }();
        if (!s.api.xdev_pull) {
            LLAMA_LOG_WARN("%s: ikf_xdev_pull missing: the bounded poll is used\n", __func__);
            s.xdev_spin = true;
        }
    }
    if (s.pipe_S < s.n_slot && s.arenas.size() == 2) {
        if (!s.build_dev1_weights()) return fail("device 1 weight copy failed");
        if (!s.alloc_scratch_on(1, s.scr[1])) return fail("device 1 scratch allocation failed");
        s.scr[0] = s.dev0_scratch();
        if (!s.dev_enter(0)) return fail("device switch failed");
        if (ikf_mem_log()) s.log_devices();
    }

    if (s.tp2) {
        memck("before tp2_build1");
        if (!s.tp2_build1()) return fail("IKF_TP=2: device-1 weights, state or exchange buffers failed");
        if (!s.dev_enter(0)) return fail("device switch failed");
        if (s.tp2_dense_release()) memck("after dense buffer release");   // IKF_VR_DENSEBUF (no-op when off)
        memck("after tp2_build1 (dev0)");
        if (!s.dev_enter(0)) return fail("device switch failed");
        if (ikf_mem_log()) s.log_devices();
    }
    if (ikf_mem_log()) s.swa_stage_log();
    if (s.xs_on && !s.xs_build()) return fail("IKF_EXPERT_SPLIT: device-1 expert copies or buffers failed");
    if (s.tp_on && !s.tp_build(true)) return fail("IKF_TP: slice buffers, slots or expert copies failed");
    if (s.tp2 && std::getenv("IKF_HEAD_SPLIT")) s.hs_setup();
    if (!s.tp_on && (s.tp_side & 0x18) && !s.tp_build((s.tp_side & 0x10) != 0)) return fail("IKF_TP_SIDE: TP buffers failed");

    if (s.two_card) {   // IKF_PIPE_MB=1: second micro-batch set (set 0 is the create() set)
        const char * e_mb = std::getenv("IKF_PIPE_MB");
        s.mb_on = e_mb && std::atoi(e_mb) == 1;
        if (s.mb_on && !s.mb_setup()) return fail("IKF_PIPE_MB: micro-batch buffer allocation failed");
        if (s.mb_on) LLAMA_LOG_WARN("%s: IKF_PIPE_MB=1: batches of >= 2 sequences run as two micro-batches (eager)\n", __func__);
    }

    if (s.two_card && s.api.rt_take_last_error) {   // a sticky error left by create() would fail the first launch: log and clear it
        const int ec = s.api.rt_take_last_error();
        if (ec != 0) {
            LLAMA_LOG_WARN("%s: create() left HIP error %d (%s): cleared\n", __func__, ec,
                           s.api.rt_error_name ? s.api.rt_error_name(ec) : "?");
        }
    }
    if (ikf_mem_log()) {
        size_t fr = 0, dt = 0;
        if (s.api.mem_info) s.api.mem_info(&fr, &dt);
        LLAMA_LOG_WARN("IKF_MEM engine init end: free %.1f MiB\n", (double) fr / (1024.0 * 1024.0));
        std::vector<std::pair<size_t, int>> rows;   // (bytes, line), sorted by bytes below
        size_t tot = 0;
        for (const auto & kv : s.mem_by_line) {
            rows.push_back({ kv.second.first, kv.first });
            tot += kv.second.first;
        }
        std::sort(rows.begin(), rows.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
        for (const auto & r : rows) {
            const auto & e = s.mem_by_line.at(r.second);
            const int key = r.second, ln = key / 16, dvk = key % 8, pooled = (key % 16) >= 8;
            LLAMA_LOG_WARN("IKF_MEM line %d dev %s%s: %.1f MiB in %d allocs\n", ln, dvk == 2 ? "?" : (dvk == 0 ? "0" : "1"),
                           pooled ? " (pooled)" : "", (double) e.first / (1024.0 * 1024.0), e.second);
        }
        LLAMA_LOG_WARN("IKF_MEM engine total %.1f MiB\n", (double) tot / (1024.0 * 1024.0));
        if (s.exps_released) {
            LLAMA_LOG_WARN("IKF_MEM expert buffer (ROCm0_EXPS) freed: %.1f MiB\n", (double) s.exps_freed_bytes / (1024.0 * 1024.0));
        }
        {
            size_t by[3] = {}, pooled = 0;
            for (const auto & kv : s.mem_by_line) { if ((kv.first % 16) >= 8) pooled += kv.second.first; else by[kv.first % 8 < 3 ? kv.first % 8 : 2] += kv.second.first; }
            LLAMA_LOG_WARN("IKF_MEM by device: dev0 hipMalloc %.1f MiB | dev1 hipMalloc %.1f MiB | view-relative %.1f MiB | dev0 pooled %.1f MiB "
                           "(pool %.1f of %.1f MiB used)\n", by[0] / 1048576.0, by[1] / 1048576.0, by[2] / 1048576.0, pooled / 1048576.0,
                           s.pool0_used / 1048576.0, s.pool0_total / 1048576.0);
        }
        if (s.api.mem_info) {
            size_t fr2 = 0, dt2 = 0;
            s.api.mem_info(&fr2, &dt2);
            LLAMA_LOG_WARN("IKF_MEM device free %.1f MiB of %.1f MiB\n", (double) fr2 / (1024.0 * 1024.0),
                           (double) dt2 / (1024.0 * 1024.0));
        }
    }

    s.ready = true;
    LLAMA_LOG_INFO("%s: inkling fast path ready: %d visits, %d passes, %d-token chunks, %d sequence(s) x n_ctx %d, kv %s\n", __func__,
                   s.n_slot, s.n_passes, s.chunk, s.n_seq, s.n_ctx,
                   s.kv_fmt == IKF_KV_ML8_4 ? (s.kv_sc == 1 ? "ml8_4 (1 scale/256, 162 B blocks)" : "ml8_4 (2 scales/256, 164 B blocks)") : "bf16");
    (void) n_batch;
    self->p->ready = true;
    return self;
}

llama_inkling_fast::llama_inkling_fast() = default;
llama_inkling_fast::~llama_inkling_fast() = default;

void llama_inkling_fast::reset() {
    p->reset_state();
}

bool llama_inkling_fast::gpu_argmax() const {
    return p->gpu_argmax;
}

void llama_inkling_fast::begin_decode() {
    p->lazy_on = false;   // the previous call's logits are not readable any more
    p->dev_rows_valid = false;
    p->ids_n   = 0;
    p->hs_mrg  = false;
    p->hs_bad  = false;
}

// WP_SAMPLE_GPU_GUMBEL: sampled ids of the held logit rows rows[k] (output rows), at temperature 1/inv_t[k]
// WP_GUMBEL_STATS=1: gumbel_rows counters, logged every 1024 calls
namespace {

enum ikf_gum_reason : int {
    GUM_OK = 0,
    GUM_NOT_GPU_ARGMAX,
    GUM_NOT_DEV_VALID,
    GUM_NO_KERNEL,
    GUM_BAD_N,
    GUM_ROW_OUT_OF_RANGE,
    GUM_LAUNCH_FAIL,
    GUM_COPY_FAIL,
    GUM_NO_CANDIDATE,
    GUM_N_REASONS,
};

static bool ikf_gum_stats_on() {
    static const bool on = [] {
        const char * e = getenv("WP_GUMBEL_STATS");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

struct ikf_gum_counters {
    int    calls = 0, ok = 0;
    int    fails[GUM_N_REASONS] = {};
    double us = 0.0;
};
static ikf_gum_counters g_ikf_gum, g_ikf_rej;

// one call per gumbel_rows; reason is set on every false return, us covers launch + copy + stream sync
struct ikf_gum_stats_scope {
    const bool on = ikf_gum_stats_on();
    bool   rej    = false;   // reject_rows counters and log prefix
    int    reason = GUM_OK;
    double us     = 0.0;

    ~ikf_gum_stats_scope() {
        if (!on) {
            return;
        }
        auto & g = rej ? g_ikf_rej : g_ikf_gum;
        g.calls++;
        g.us += us;
        if (reason == GUM_OK) {
            g.ok++;
        } else {
            g.fails[reason]++;
        }
        if (g.calls % 1024 == 0) {
            LLAMA_LOG_INFO("%s calls=%d ok=%d us_per_call=%.1f fails: not_gpu_argmax=%d not_dev_valid=%d "
                           "no_kernel=%d bad_n=%d row_out_of_range=%d launch_fail=%d copy_fail=%d no_candidate=%d\n",
                           rej ? "IKF_REJECT_STATS" : "IKF_GUMBEL_STATS", g.calls, g.ok, g.us / g.calls, g.fails[GUM_NOT_GPU_ARGMAX], g.fails[GUM_NOT_DEV_VALID],
                           g.fails[GUM_NO_KERNEL], g.fails[GUM_BAD_N], g.fails[GUM_ROW_OUT_OF_RANGE],
                           g.fails[GUM_LAUNCH_FAIL], g.fails[GUM_COPY_FAIL], g.fails[GUM_NO_CANDIDATE]);
        }
    }
};

} // namespace

bool llama_inkling_fast::gumbel_rows(const int64_t * rows, int n, const float * inv_t, const uint64_t * keys, const int32_t * ban,
                                     int n_ban, int32_t * out) {
    ikf_gum_stats_scope st;
    impl & s = *p;
    impl::batch_scope bscope(s);   // two or more engines: the whole call is one enqueue block (IKF_TOK_TRACE)
    if (!s.gpu_argmax) {
        st.reason = GUM_NOT_GPU_ARGMAX;
        return false;
    }
    if (!s.hs_fix_full()) { IKF_FALSE_AT(); return false; }   // IKF_HEAD_SPLIT_UNCHAINED: sampling reads the full LOG
    if (!s.dev_rows_valid) {
        st.reason = GUM_NOT_DEV_VALID;
        return false;
    }
    if (!s.api.gumbel_rows) {
        st.reason = GUM_NO_KERNEL;
        return false;
    }
    if (n <= 0 || n > impl::gum_n || n_ban < 0 || n_ban > impl::gum_n) {
        st.reason = GUM_BAD_N;
        return false;
    }
    int32_t loc[impl::gum_n];
    for (int k = 0; k < n; ++k) {
        if (rows[k] < s.lazy_row0 || rows[k] >= s.lazy_row0 + s.lazy_n) {
            st.reason = GUM_ROW_OUT_OF_RANGE;
            return false;
        }
        loc[k] = (int32_t) (rows[k] - s.lazy_row0);
    }
    if (!s.screen_ensure_lazy()) {
        { IKF_FALSE_AT(); }
        st.reason = GUM_LAUNCH_FAIL;
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (!s.api.gumbel_rows(s.lazy_src, s.V, n, loc, inv_t, keys, ban, n_ban, s.GUM, s.st)) {
        { IKF_FALSE_AT(); }
        st.reason = GUM_LAUNCH_FAIL;
        return false;
    }
    if (s.api.memcpy(s.gum_ring, s.GUM, (size_t) n * sizeof(int32_t), 3, s.st) != 0 || s.api.stream_sync(s.st) != 0) {
        { IKF_FALSE_AT(); }
        st.reason = GUM_COPY_FAIL;
        return false;
    }
    if (st.on) {
        st.us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    }
    for (int k = 0; k < n; ++k) {
        if (s.gum_ring[k] < 0) {
            st.reason = GUM_NO_CANDIDATE;   // no finite candidate: the caller takes the CPU path
            return false;
        }
        out[k] = s.gum_ring[k];
    }
    return true;
}

// WP_SAMPLE_FAST_TEMP=3 rejection verify: out receives n * impl::rej_stride floats (layout at ikf_reject_k1)
bool llama_inkling_fast::reject_rows(const int64_t * rows, int n, const float * inv_t, const uint64_t * keys, const int32_t * excl,
                                     const int32_t * ban, int n_ban, float * out) {
    ikf_gum_stats_scope st;
    st.rej = true;
    impl & s = *p;
    impl::batch_scope bscope(s);   // two or more engines: the whole call is one enqueue block (IKF_TOK_TRACE)
    if (!s.gpu_argmax) {
        st.reason = GUM_NOT_GPU_ARGMAX;
        return false;
    }
    if (!s.hs_fix_full()) { IKF_FALSE_AT(); return false; }   // IKF_HEAD_SPLIT_UNCHAINED: sampling reads the full LOG
    if (!s.dev_rows_valid) {
        st.reason = GUM_NOT_DEV_VALID;
        return false;
    }
    if (!s.api.reject_rows) {
        st.reason = GUM_NO_KERNEL;
        return false;
    }
    if (n <= 0 || n > impl::gum_n || n_ban < 0 || n_ban > impl::gum_n) {
        st.reason = GUM_BAD_N;
        return false;
    }
    int32_t loc[impl::gum_n];
    for (int k = 0; k < n; ++k) {
        if (rows[k] < s.lazy_row0 || rows[k] >= s.lazy_row0 + s.lazy_n) {
            st.reason = GUM_ROW_OUT_OF_RANGE;
            return false;
        }
        loc[k] = (int32_t) (rows[k] - s.lazy_row0);
    }
    const size_t n_out = (size_t) n * impl::rej_stride;
    if (!s.screen_ensure_lazy()) {
        { IKF_FALSE_AT(); }
        st.reason = GUM_LAUNCH_FAIL;
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (!s.api.reject_rows(s.lazy_src, s.V, n, loc, inv_t, keys, excl, ban, n_ban, s.REJ, s.st)) {
        { IKF_FALSE_AT(); }
        st.reason = GUM_LAUNCH_FAIL;
        return false;
    }
    if (s.api.memcpy(s.rej_ring, s.REJ, n_out * sizeof(float), 3, s.st) != 0 || s.api.stream_sync(s.st) != 0) {
        { IKF_FALSE_AT(); }
        st.reason = GUM_COPY_FAIL;
        return false;
    }
    if (st.on) {
        st.us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    }
    std::memcpy(out, s.rej_ring, n_out * sizeof(float));
    return true;
}

bool llama_inkling_fast::materialize_logits() {
    impl::batch_scope bscope(*p);   // two or more engines: the whole call is one enqueue block (IKF_TOK_TRACE)
    return p->materialize();
}

bool llama_inkling_fast::sync() {
    impl::batch_scope bscope(*p);   // two or more engines: the whole call is one enqueue block (IKF_TOK_TRACE)
    if (p->ids_n <= 0) {
        return true;
    }
    const bool ok_sync = p->api.ev_sync(p->ev_ids[p->ids_half]) == 0;
    p->pm4.poll();   // IKF_PM4: pending recordings of finished batches
    return ok_sync;
}

bool llama_inkling_fast::argmax_row(int64_t row, int32_t * id) {
    impl & s = *p;
    impl::batch_scope bscope(s);   // two or more engines: the whole call is one enqueue block (IKF_TOK_TRACE)
    if (!s.gpu_argmax || s.ids_n <= 0 || row < s.ids_row0 || row >= s.ids_row0 + s.ids_n) {
        return false;
    }
    if (s.api.ev_sync(s.ev_ids[s.ids_half]) != 0) {
        { IKF_FALSE_AT(); return false; }
    }
    if (s.hs_mrg) {   // IKF_HEAD_SPLIT_UNCHAINED: read the merge timeout count once per batch; a timeout -> the caller reads logits
        unsigned int e = 0;
        if (s.api.memcpy(&e, s.hs_err, sizeof e, 1, s.arenas[0].st) != 0) { IKF_FALSE_AT(); return false; }
        s.hs_mrg = false;
        s.hs_bad = e != s.hs_err_seen;
        s.hs_err_seen = e;
    }
    if (s.hs_bad) return false;
    if (s.scr_on && !s.screen_resolve((int) (row - s.ids_row0))) {
        { IKF_FALSE_AT(); return false; }
    }
    *id = s.ids_ring[(size_t) s.ids_half * IKF_MAX_CHUNK + (size_t) (row - s.ids_row0)];
    return true;
}

// IKF_ROUTE_DUMP: id of the latest dumped batch (0 before the first); see the route-dump note above
LLAMA_API int llama_ikf_route_dump_step(void) {
    return g_rd_step;
}

int llama_inkling_fast::n_seq() const {
    return p->n_seq;
}

llama_pos llama_inkling_fast::n_past(llama_seq_id seq) const {
    return seq >= 0 && seq < p->n_seq ? p->sq[seq].n_past : 0;
}

bool llama_inkling_fast::sync_to(llama_seq_id seq, llama_pos q) {
    impl & s = *p;
    impl::batch_scope bscope(s);   // two or more engines: the whole call is one enqueue block (IKF_TOK_TRACE)
    s.diag_digest(seq, "before-sync_to");
    s.diag_op("sync_to", seq, q);
    s.pipe_undo();
    if (seq < 0 || seq >= s.n_seq) { IKF_FALSE_AT(); return false; }
    if (q < 0 || q > s.sq[seq].n_past) { IKF_FALSE_AT(); return false; }
    if (q == s.sq[seq].n_past) return true;
    return s.rewind(seq, q);
}

bool llama_inkling_fast::seq_cp(llama_seq_id src, llama_seq_id dst) {
    impl & s = *p;
    impl::batch_scope bscope(s);   // two or more engines: the whole call is one enqueue block (IKF_TOK_TRACE)
    s.diag_op("seq_cp", src, dst);
    impl::DevScope dscope{ &s };
    s.pipe_undo();
    if (src < 0 || src >= s.n_seq || dst < 0 || dst >= s.n_seq) { IKF_FALSE_AT(); return false; }
    if (src == dst) return true;
    const impl::Seq & a = s.sq[src];
    // KV rows: full slots hold positions [0, n_past), SWA rings the first min(n_past, cap) slots
    for (int il = 0; il < s.n_slot; ++il) {
        const impl::Layer & l = s.L[il];
        const size_t rb = s.kv_row_bytes(l);
        const size_t nrows = l.swa ? (size_t) std::min<int64_t>(a.n_past, l.cap) : (size_t) a.n_past;
        if (nrows == 0) continue;
        const size_t so = (size_t) src * l.cap * rb, d = (size_t) dst * l.cap * rb;
        const int od = s.owner_dev[il];
        s.dev_enter(od);
        if (s.api.memcpy((char *) l.kc + d, (const char *) l.kc + so, nrows * rb, 2, s.arenas[od].st) != 0 ||
            s.api.memcpy((char *) l.vc + d, (const char *) l.vc + so, nrows * rb, 2, s.arenas[od].st) != 0) {
            { IKF_FALSE_AT(); return false; }
        }
    }
    if (s.tp2) {   // IKF_TP=2: device 1's KV shards (its Layer table is wdev1.L while view 0 is current)
        if (s.view != 0 && !s.set_view(0)) { IKF_FALSE_AT(); return false; }
        for (int il = 0; il < s.n_slot; ++il) {
            const impl::Layer & l = s.wdev1.L[il];
            const size_t rb = s.kv_row_bytes(l);
            // IKF_KV_SPILL: device 1 holds cap = spill_c1 rows of a full layer (the rest is on device 0, copied below)
            const size_t nrows = l.swa || s.spill_c1 > 0 ? (size_t) std::min<int64_t>(a.n_past, l.cap) : (size_t) a.n_past;
            if (nrows == 0) continue;
            const size_t so = (size_t) src * l.cap * rb, d = (size_t) dst * l.cap * rb;
            s.dev_enter(1);
            if (s.api.memcpy((char *) l.kc + d, (const char *) l.kc + so, nrows * rb, 2, s.arenas[1].st) != 0 ||
                s.api.memcpy((char *) l.vc + d, (const char *) l.vc + so, nrows * rb, 2, s.arenas[1].st) != 0) {
                { IKF_FALSE_AT(); return false; }
            }
            if (s.spill_c1 > 0 && !l.swa && a.n_past > s.spill_c1) {   // rows [spill_c1, n_past) in device 0 (biased pointers)
                const size_t hn = (size_t) (a.n_past - s.spill_c1) * rb;
                const size_t hs = (size_t) src * l.cap_hi * rb + (size_t) s.spill_c1 * rb;
                const size_t hd = (size_t) dst * l.cap_hi * rb + (size_t) s.spill_c1 * rb;
                s.dev_enter(0);
                if (s.api.memcpy((char *) l.kc_hi + hd, (const char *) l.kc_hi + hs, hn, 2, s.arenas[0].st) != 0 ||
                    s.api.memcpy((char *) l.vc_hi + hd, (const char *) l.vc_hi + hs, hn, 2, s.arenas[0].st) != 0 ||
                    s.api.stream_sync(s.arenas[0].st) != 0) {
                    { IKF_FALSE_AT(); return false; }
                }
            }
        }
    }
    for (int dv = 0; dv < (int) s.arenas.size(); ++dv) {
        s.dev_enter(dv);
        const size_t cb = s.arenas[dv].conv_seq * sizeof(float);
        if (s.api.memcpy(s.conv_seq_ptr(dv, dst), s.conv_seq_ptr(dv, src), cb, 2, s.arenas[dv].st) != 0 ||
            s.api.memcpy(s.snap_seq_ptr(dv, dst, 0), s.snap_seq_ptr(dv, src, 0), (size_t) s.sn_tot() * cb,
                         2, s.arenas[dv].st) != 0 ||
            s.api.stream_sync(s.arenas[dv].st) != 0) {
            { IKF_FALSE_AT(); return false; }
        }
    }
    s.sq[dst] = a;
    s.sq[dst].step_len = 0;   // the steps of src are not copied
    return true;
}

bool llama_inkling_fast::decode(const llama_ubatch & ub, const std::vector<uint32_t> & out_tokens, float * logits,
                                int64_t n_vocab, int64_t out_row0, const llama_inkling_taps * taps) {
    impl & s = *p;
    impl::batch_scope bscope(s);   // two or more engines: the whole call is one enqueue block (IKF_TOK_TRACE)
    // DSPARK_STEP_TIMING: phase clock for the pre-chunk work of this call (the per-chunk engine line is in run_chunk)
    static const bool step_timing_dec = [] { const char * e = std::getenv("DSPARK_STEP_TIMING"); return e && std::atoi(e) != 0; }();
    auto dec_ms = [](std::chrono::steady_clock::time_point a) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
    };
    const auto t_dec0 = std::chrono::steady_clock::now();
    if (!ub.token || ub.n_tokens == 0) {
        LLAMA_LOG_ERROR("%s: inkling fast path needs token input\n", __func__);
        { IKF_FALSE_AT(); return false; }
    }
    if (n_vocab != s.V) {
        LLAMA_LOG_ERROR("%s: vocabulary size mismatch\n", __func__);
        { IKF_FALSE_AT(); return false; }
    }
    const int Tall = (int) ub.n_tokens;
    // single device (no split): every decode call starts on the main device, as create() pinned it
    if (!s.two_card && s.api.rt_set_device && s.api.rt_set_device(s.arenas[0].ord) != 0) {
        LLAMA_LOG_ERROR("%s: main device selection failed\n", __func__);
        { IKF_FALSE_AT(); return false; }
    }
    if (s.tp_on && std::getenv("IKF_TP_DEBUG")) {
        LLAMA_LOG_WARN("%s: IKF_TP_DEBUG: %d tokens, current device %d\n", __func__, Tall,
                       s.api.rt_get_device ? s.api.rt_get_device() : -2);
    }

    // IKF_GPU_ARGMAX / IKF_PIPE: this call starts a new set of outputs (the previous ids and lazy logits are not
    // readable any more: the context calls begin_decode per llama_decode, the engine per ubatch). A pending lookahead
    // step survives only for the exact continuation: one token at n_past, its output wanted, one sequence, no taps.
    const bool pipe_call = s.pipe_on && Tall == 1 && out_tokens.size() == 1 && out_tokens[0] == 0 && s.n_seq == 1 &&
                           (!ub.seq_id || !ub.seq_id[0] || ub.seq_id[0][0] == 0) && (!ub.n_seq_id || ub.n_seq_id[0] == 1) &&
                           !(taps && !taps->ids.empty()) && ub.pos[0] >= 0;
    if (s.pipe_pend && !(pipe_call && ub.pos[0] == s.sq[0].n_past)) {
        s.pipe_undo();
    }
    s.dec_row0 = out_row0;
    s.ids_ok   = s.gpu_argmax;

    // sequence of every token; one sequence per token, the tokens of a sequence contiguous with contiguous positions
    std::vector<int32_t> tseq((size_t) Tall);
    std::vector<int> segs;   // segment starts
    for (int i = 0; i < Tall; ++i) {
        const llama_seq_id q = ub.seq_id ? ub.seq_id[i][0] : 0;
        if ((ub.n_seq_id && ub.n_seq_id[i] != 1) || q < 0 || q >= s.n_seq) {
            LLAMA_LOG_ERROR("%s: token %d: the fast path needs exactly one sequence in [0, %d) per token\n", __func__, i, s.n_seq);
            { IKF_FALSE_AT(); return false; }
        }
        tseq[i] = q;
        if (i == 0 || q != tseq[i - 1]) {
            segs.push_back(i);
        } else if (ub.pos[i] != ub.pos[i - 1] + 1) {
            LLAMA_LOG_ERROR("%s: non-contiguous positions in ubatch\n", __func__);
            { IKF_FALSE_AT(); return false; }
        }
    }
    segs.push_back(Tall);
    for (size_t g = 0; g + 1 < segs.size(); ++g) {
        const int i0 = segs[g], n = segs[g + 1] - i0, q = tseq[i0];
        for (size_t h = 0; h < g; ++h) {
            if (tseq[segs[h]] == q) {
                LLAMA_LOG_ERROR("%s: sequence %d is split in the ubatch\n", __func__, q);
                { IKF_FALSE_AT(); return false; }
            }
        }
        const llama_pos p0 = ub.pos[i0];
        if (p0 < 0) {
            LLAMA_LOG_ERROR("%s: negative position\n", __func__);
            { IKF_FALSE_AT(); return false; }
        }
        // a start below n_past is a rewind (exact, see impl::rewind); pos 0 is the reset case of the same mechanism
        if (p0 < s.sq[q].n_past) {
            const int32_t n_before = s.sq[q].n_past;
            const auto t_rw = std::chrono::steady_clock::now();
            const bool rw_ok = s.rewind(q, p0);
            if (step_timing_dec) {
                fprintf(stderr, "DSPARK_STEP_TIMING engine rewind seq=%d %d->%d dt=%.3f\n", (int) q, (int) n_before, (int) p0, dec_ms(t_rw));
            }
            if (!rw_ok) {
                LLAMA_LOG_ERROR("%s: rewind of sequence %d to %d failed\n", __func__, q, (int) p0);
                { IKF_FALSE_AT(); return false; }
            }
        }
        if (p0 != s.sq[q].n_past) {
            LLAMA_LOG_ERROR("%s: sequence %d positions must continue at %d (got %d)\n", __func__, q, s.sq[q].n_past, (int) p0);
            { IKF_FALSE_AT(); return false; }
        }
        if (s.sq[q].n_past + n > s.n_ctx) {
            LLAMA_LOG_ERROR("%s: sequence %d: per-sequence context of %d tokens exceeded\n", __func__, q, s.n_ctx);
            { IKF_FALSE_AT(); return false; }
        }
    }

    if (step_timing_dec) {
        fprintf(stderr, "DSPARK_STEP_TIMING engine prep(validate+segments+rewinds) Tall=%d dt=%.3f\n", Tall, dec_ms(t_dec0));
    }
    const auto t_cfg0 = std::chrono::steady_clock::now();
    const bool use_taps = taps != nullptr && !taps->ids.empty();
    if (use_taps) {
        if (taps->rows.size() < ub.n_tokens || (!taps->dev && taps->host.size() != taps->ids.size())) {
            LLAMA_LOG_ERROR("%s: tap destinations do not match the ubatch\n", __func__);
            { IKF_FALSE_AT(); return false; }
        }
        if (!s.configure_taps(taps)) {
            LLAMA_LOG_ERROR("%s: tap configuration rejected\n", __func__);
            { IKF_FALSE_AT(); return false; }
        }
    } else if (!s.configure_taps(nullptr)) {
        { IKF_FALSE_AT(); return false; }
    }
    if (step_timing_dec) {
        fprintf(stderr, "DSPARK_STEP_TIMING engine configure_taps taps=%d dt=%.3f\n", use_taps ? (int) taps->ids.size() : 0, dec_ms(t_cfg0));
    }

    if (pipe_call && s.pipe_on) {
        return s.pipe_t1(ub.pos[0], ub.token[0], out_row0, logits, n_vocab);
    }

    // chunks in ubatch order: whole segments packed while they fit the decode cap (ikf_t_fast) tokens (one multi-sequence batch); a
    // longer segment runs alone in chunks of up to s.chunk (IKF_CHUNK)
    std::vector<std::pair<int, int>> chunks;   // [c0, c1)
    const int tcap = ikf_t_fast();   // decode-path cap (runtime IKF_T_MAX)
    for (size_t g = 0; g + 1 < segs.size();) {
        const int i0 = segs[g], n = segs[g + 1] - i0;
        if (n > tcap) {
            for (int c0 = i0; c0 < i0 + n; c0 += s.chunk) chunks.push_back({ c0, std::min(i0 + n, c0 + s.chunk) });
            ++g;
            continue;
        }
        size_t h = g + 1;
        while (h + 1 < segs.size() && segs[h + 1] - i0 <= tcap && segs[h + 1] - segs[h] <= tcap) ++h;
        chunks.push_back({ i0, segs[h] });
        g = h;
    }

    size_t next_out = 0;
    for (const auto & ch : chunks) {
        const int c0 = ch.first, Tc = ch.second - ch.first;

        // outputs of this chunk: chunk-relative rows, and their global logit rows start at out_row0 + next_out
        size_t k1 = next_out;
        while (k1 < out_tokens.size() && (int) out_tokens[k1] < c0 + Tc) ++k1;
        std::vector<int32_t> rel;
        for (size_t k = next_out; k < k1; ++k) rel.push_back((int32_t) (out_tokens[k] - c0));

        if (!s.run_chunk(ub.token + c0, tseq.data() + c0, Tc, rel, logits, n_vocab, out_row0 + (int64_t) next_out,
                         use_taps ? taps : nullptr, use_taps ? taps->rows.data() + c0 : nullptr)) {
            { IKF_FALSE_AT(); return false; }
        }
        next_out = k1;
    }
    // IKF_CHAIN_BENCH=N (M1 harness, default off): once per process, on the first eligible verify batch (a single chunk; see
    // impl::chain_bench). The engine state, logits and ids of this call are restored before returning.
    if (impl::chain_bench_rounds() > 0 && !g_chain_bench_done.load() && chunks.size() == 1 && out_row0 == s.dec_row0) {
        if (!s.chain_bench_try(tseq.data(), Tall, out_tokens, logits)) { IKF_FALSE_AT(); return false; }
    }
    if (step_timing_dec) {
        fprintf(stderr, "DSPARK_STEP_TIMING engine decode total chunks=%d dt=%.3f\n", (int) chunks.size(), dec_ms(t_dec0));
    }
    return true;
}

// IKF_CHAIN session (see impl::chain_begin): the server's rounds, one call each
bool llama_inkling_fast::chain_begin(const int32_t * seqs, const int32_t * anchors, int S, int W) {
    return p->chain_begin(seqs, anchors, S, W);
}

bool llama_inkling_fast::chain_set_sampling(int slot, float temp, int top_k, float top_p, float min_p, uint64_t seed) {
    return p->chain_set_sampling(slot, temp, top_k, top_p, min_p, seed);
}

bool llama_inkling_fast::chain_step() {
    return p->chain_step();
}

bool llama_inkling_fast::chain_read(int r, const int32_t ** rec, const int32_t ** btok) {
    return p->chain_read(r, rec, btok);
}

bool llama_inkling_fast::chain_end(int32_t * out_npast, int32_t * out_anchor) {
    return p->chain_end(out_npast, out_anchor);
}

int llama_inkling_fast::chain_last_error() const {
    return p->chs_last_err;
}

bool llama_inkling_fast::chain_finish() {
    return p->chain_finish();
}

int llama_inkling_fast::chain_rounds_left() const {
    return p->chain_rounds_left();
}

// ---- state blob ----

namespace {

constexpr uint32_t IKF_STATE_MAGIC   = 0x53464b49u;   // 'IKFS'
constexpr uint32_t IKF_STATE_VERSION = 3;

struct ikf_state_hdr {
    uint32_t magic, version, kv_fmt, n_slot, n_ctx, D, nsconv, nconv, n_swa, n_ends;
    int32_t  n_past;
    uint32_t reserved;
    uint32_t tp2, spill_c1;
    uint32_t partial;
};

struct ikf_state_slot {
    uint32_t cap, is_swa, rowbytes, nrows;   // nrows: used KV rows (see llama_inkling_fast::state_write)
};

} // namespace

// v3 blob: the device-0 parts as in v1, then under IKF_TP=2 the device-1 slot table, device-1 KV, spill rows and conv.
// partial (checkpoints): the K/V rows of non-SWA layers and the spill rows are omitted; SWA rings and conv are kept.
bool llama_inkling_fast::state_write(llama_io_write_i & io, bool dry, llama_seq_id seq, bool partial) {
    impl & s = *p;
    impl::batch_scope bscope(s);   // two or more engines: the whole call is one enqueue block (IKF_TOK_TRACE)
    impl::DevScope dscope{ &s };
    s.pipe_undo();
    if (s.tp2 && s.view != 0 && !s.set_view(0)) {
        LLAMA_LOG_ERROR("%s: device 0 view switch failed\n", __func__);
        return false;
    }
    const bool ml8 = s.kv_fmt == IKF_KV_ML8_4;
    if (seq < 0 || seq >= s.n_seq) {
        LLAMA_LOG_ERROR("%s: sequence %d out of range\n", __func__, seq);
        return false;
    }
    const impl::Seq & q = s.sq[seq];
    if ((int64_t) q.hist.size() != q.n_past) {
        LLAMA_LOG_ERROR("%s: token history out of sync\n", __func__);
        return false;
    }

    ikf_state_hdr h {};
    h.magic = IKF_STATE_MAGIC; h.version = IKF_STATE_VERSION; h.kv_fmt = (uint32_t) s.kv_fmt;
    h.n_slot = (uint32_t) s.n_slot; h.n_ctx = (uint32_t) s.n_ctx; h.D = (uint32_t) s.D;
    h.nsconv = (uint32_t) s.nsconv; h.nconv = (uint32_t) s.nconv; h.n_swa = (uint32_t) s.n_swa;
    h.n_ends = (uint32_t) q.ends.size(); h.n_past = q.n_past;
    h.reserved = ml8 ? (uint32_t) s.kv_sc : 0u;   // ml8_4 scales per block (rejects a blob from the other layout)
    h.tp2 = s.tp2 ? 1u : 0u; h.spill_c1 = (uint32_t) s.spill_c1;
    h.partial = partial ? 1u : 0u;
    io.write(&h, sizeof(h));

    std::vector<ikf_state_slot> sl(s.n_slot);
    for (int il = 0; il < s.n_slot; ++il) {
        const impl::Layer & l = s.L[il];
        const uint32_t rowbytes = ml8 ? (uint32_t) ((size_t) l.n_head_kv * l.hd / 256 * ikf_ml8_blk(s.kv_sc))
                                      : (uint32_t) ((size_t) l.n_head_kv * l.hd * sizeof(uint16_t));
        // the used rows are the prefix [0, nrows): full slots by position, SWA rings by slot (= position % cap)
        const uint32_t nrows = l.swa ? (uint32_t) std::min<int64_t>(q.n_past, l.cap) : (uint32_t) q.n_past;
        sl[il] = { (uint32_t) l.cap, l.swa ? 1u : 0u, rowbytes, nrows };
    }
    io.write(sl.data(), sl.size() * sizeof(ikf_state_slot));
    std::vector<ikf_state_slot> sl1(s.tp2 ? s.n_slot : 0);   // IKF_TP=2: device 1 layer table (wdev1.L)
    for (int il = 0; il < (int) sl1.size(); ++il) {
        const impl::Layer & l = s.wdev1.L[il];
        const uint32_t rowbytes = (uint32_t) s.kv_row_bytes(l);
        // IKF_KV_SPILL: device 1 holds cap = spill_c1 rows of a full layer (the rest is on device 0)
        const uint32_t nrows = (l.swa || s.spill_c1 > 0) ? (uint32_t) std::min<int64_t>(q.n_past, l.cap) : (uint32_t) q.n_past;
        sl1[il] = { (uint32_t) l.cap, l.swa ? 1u : 0u, rowbytes, nrows };
    }
    if (!sl1.empty()) io.write(sl1.data(), sl1.size() * sizeof(ikf_state_slot));
    if (q.n_past > 0) io.write(q.hist.data(), (size_t) q.n_past * sizeof(int32_t));
    if (!q.ends.empty()) io.write(q.ends.data(), q.ends.size() * sizeof(int32_t));

    auto put = [&](int dv, const void * dev, size_t n) -> bool {
        if (n == 0) return true;
        if (dry) {
            io.write(nullptr, n);
            return true;
        }
        s.host_stage.resize(n);
        if (!s.host_get(s.host_stage.data(), dev, n, dv)) return false;
        io.write(s.host_stage.data(), n);
        return true;
    };
    for (int il = 0; il < s.n_slot; ++il) {
        const impl::Layer & l = s.L[il];
        const bool skip_kv = partial && !l.swa;   // partial: full-attention rows are not checkpointed
        const size_t nb = skip_kv ? 0 : (size_t) sl[il].nrows * sl[il].rowbytes;
        const size_t ko = (size_t) seq * l.cap * sl[il].rowbytes;
        if (!put(s.owner_dev[il], (const char *) l.kc + ko, nb) || !put(s.owner_dev[il], (const char *) l.vc + ko, nb) ||
            !put(s.owner_dev[il], l.conv + (size_t) seq * s.cseq_of(il), s.conv_elems * sizeof(float))) {
            LLAMA_LOG_ERROR("%s: device-to-host copy failed while writing state\n", __func__);
            return false;
        }
    }
    for (int il = 0; il < (int) sl1.size(); ++il) {
        const impl::Layer & l = s.wdev1.L[il];
        const size_t rb = sl1[il].rowbytes;
        const bool skip_kv = partial && !l.swa;   // partial: full-attention rows are not checkpointed
        const size_t nb = skip_kv ? 0 : (size_t) sl1[il].nrows * rb;
        const size_t ko = (size_t) seq * l.cap * rb;
        const bool spill = s.spill_c1 > 0 && !l.swa && q.n_past > s.spill_c1;
        const bool spill_w = spill && !partial;   // spill rows belong to non-SWA layers, skipped in partial blobs
        const size_t hn = spill ? (size_t) (q.n_past - s.spill_c1) * rb : 0;
        const size_t hs = (size_t) seq * l.cap_hi * rb + (size_t) s.spill_c1 * rb;   // biased pointer (device 0)
        if (!put(1, (const char *) l.kc + ko, nb) || !put(1, (const char *) l.vc + ko, nb) ||
            (spill_w && (!put(0, (const char *) l.kc_hi + hs, hn) || !put(0, (const char *) l.vc_hi + hs, hn))) ||
            !put(1, l.conv + (size_t) seq * s.arenas[1].conv_seq, s.conv_elems * sizeof(float))) {
            LLAMA_LOG_ERROR("%s: device-to-host copy failed while writing state\n", __func__);
            return false;
        }
    }
    return true;
}

bool llama_inkling_fast::state_read(llama_io_read_i & io, llama_seq_id seq, llama_pos * n_out, bool partial) {
    impl & s = *p;
    impl::batch_scope bscope(s);   // two or more engines: the whole call is one enqueue block (IKF_TOK_TRACE)
    impl::DevScope dscope{ &s };
    s.pipe_undo();
    if (s.tp2 && s.view != 0 && !s.set_view(0)) {
        LLAMA_LOG_ERROR("%s: device 0 view switch failed\n", __func__);
        return false;
    }
    if (seq < 0 || seq >= s.n_seq) {
        LLAMA_LOG_ERROR("%s: sequence %d out of range\n", __func__, seq);
        return false;
    }
    const bool ml8 = s.kv_fmt == IKF_KV_ML8_4;
    auto bad = [&](const char * why) {
        LLAMA_LOG_ERROR("%s: inkling state rejected: %s\n", __func__, why);
        return false;
    };

    ikf_state_hdr h {};
    io.read(&h, sizeof(h));
    if (h.magic != IKF_STATE_MAGIC)        return bad("bad magic");
    if (h.version != IKF_STATE_VERSION)    return bad("unsupported version");
    if (h.kv_fmt != (uint32_t) s.kv_fmt || h.n_slot != (uint32_t) s.n_slot || h.n_ctx != (uint32_t) s.n_ctx ||
        h.D != (uint32_t) s.D || h.nsconv != (uint32_t) s.nsconv || h.nconv != (uint32_t) s.nconv ||
        h.n_swa != (uint32_t) s.n_swa) {
        return bad("engine shape differs (model, context size or KV format)");
    }
    if (h.reserved != (ml8 ? (uint32_t) s.kv_sc : 0u)) return bad("ml8_4 scales per block differ (IKF_KV_SCALES)");
    if (h.tp2 != (s.tp2 ? 1u : 0u) || h.spill_c1 != (uint32_t) s.spill_c1) return bad("TP=2 layout differs");
    if (h.partial != (partial ? 1u : 0u)) return bad("partial flag differs");
    if (h.n_past < 0 || h.n_past > s.n_ctx || h.n_ends > (uint32_t) h.n_past) return bad("length");

    std::vector<ikf_state_slot> sl(s.n_slot);
    io.read(sl.data(), sl.size() * sizeof(ikf_state_slot));
    for (int il = 0; il < s.n_slot; ++il) {
        const impl::Layer & l = s.L[il];
        const uint32_t rowbytes = ml8 ? (uint32_t) ((size_t) l.n_head_kv * l.hd / 256 * ikf_ml8_blk(s.kv_sc))
                                      : (uint32_t) ((size_t) l.n_head_kv * l.hd * sizeof(uint16_t));
        const uint32_t nrows = l.swa ? (uint32_t) std::min<int64_t>(h.n_past, l.cap) : (uint32_t) h.n_past;
        if (sl[il].cap != (uint32_t) l.cap || sl[il].is_swa != (l.swa ? 1u : 0u) || sl[il].rowbytes != rowbytes ||
            sl[il].nrows != nrows) {
            return bad("visit slot layout differs");
        }
    }
    std::vector<ikf_state_slot> sl1(s.tp2 ? s.n_slot : 0);
    if (!sl1.empty()) io.read(sl1.data(), sl1.size() * sizeof(ikf_state_slot));
    for (int il = 0; il < (int) sl1.size(); ++il) {
        const impl::Layer & l = s.wdev1.L[il];
        const uint32_t rowbytes = (uint32_t) s.kv_row_bytes(l);
        const uint32_t nrows = (l.swa || s.spill_c1 > 0) ? (uint32_t) std::min<int64_t>(h.n_past, l.cap) : (uint32_t) h.n_past;
        if (sl1[il].cap != (uint32_t) l.cap || sl1[il].is_swa != (l.swa ? 1u : 0u) || sl1[il].rowbytes != rowbytes ||
            sl1[il].nrows != nrows) {
            return bad("device-1 slot layout differs");
        }
    }

    std::vector<int32_t> hist((size_t) h.n_past);
    if (h.n_past > 0) io.read(hist.data(), hist.size() * sizeof(int32_t));
    for (int32_t t : hist) {
        if (t < 0 || t >= s.V) return bad("token id out of range");
    }
    std::vector<int32_t> ends(h.n_ends);
    if (h.n_ends > 0) io.read(ends.data(), ends.size() * sizeof(int32_t));
    for (size_t i = 0; i < ends.size(); ++i) {
        if (ends[i] <= 0 || ends[i] > h.n_past || (i > 0 && ends[i] <= ends[i - 1])) return bad("batch list");
    }
    if (!ends.empty() && ends.back() != h.n_past) return bad("batch list does not end at the length");

    if (partial) {
        // a partial blob is the state at h.n_past of a sequence whose history starts with hist; the rest of the
        // current sequence (full-attention rows) is kept, so it must actually be a continuation of that history
        const impl::Seq & cur = s.sq[seq];
        if (cur.n_past < h.n_past || (int64_t) cur.hist.size() < h.n_past ||
            !std::equal(hist.begin(), hist.end(), cur.hist.begin())) {
            return bad("partial state is not a prefix of the current sequence");
        }
    }

    // from here on the device state is overwritten; any failure leaves the engine empty
    try {
        if (!partial) s.reset_seq(seq);   // a partial restore keeps n_past and the full-attention rows
        for (int il = 0; il < s.n_slot; ++il) {
            const impl::Layer & l = s.L[il];
            const bool skip_kv = partial && !l.swa;   // partial: full-attention rows are not in the blob
            const size_t nb = skip_kv ? 0 : (size_t) sl[il].nrows * sl[il].rowbytes;
            const size_t nc = s.conv_elems * sizeof(float);
            for (int which = 0; which < 3; ++which) {
                const size_t n = which < 2 ? nb : nc;
                if (n == 0) continue;
                s.host_stage.resize(n);
                io.read(s.host_stage.data(), n);
                const size_t ko = (size_t) seq * l.cap * sl[il].rowbytes;
                void * dev = which == 0 ? (void *) ((char *) l.kc + ko) : which == 1 ? (void *) ((char *) l.vc + ko)
                                        : (void *) (l.conv + (size_t) seq * s.cseq_of(il));
                const int dvi = s.owner_dev[il];
                if (!s.dev_enter(dvi) || s.api.memcpy(dev, s.host_stage.data(), n, 0, s.arenas[dvi].st) != 0 ||
                    s.api.stream_sync(s.arenas[dvi].st) != 0) {
                    throw std::runtime_error("host-to-device copy failed");
                }
            }
        }
        if (s.tp2) {   // device-1 parts in the write order (see state_write)
            auto h2d = [&](int dv, void * dev, size_t n) {
                if (n == 0) return;
                s.host_stage.resize(n);
                io.read(s.host_stage.data(), n);
                if (!s.dev_enter(dv) || s.api.memcpy(dev, s.host_stage.data(), n, 0, s.arenas[dv].st) != 0 ||
                    s.api.stream_sync(s.arenas[dv].st) != 0) {
                    throw std::runtime_error("host-to-device copy failed");
                }
            };
            for (int il = 0; il < (int) sl1.size(); ++il) {
                const impl::Layer & l = s.wdev1.L[il];
                const size_t rb = sl1[il].rowbytes;
                const bool skip_kv = partial && !l.swa;
                const size_t nb = skip_kv ? 0 : (size_t) sl1[il].nrows * rb;
                const size_t ko = (size_t) seq * l.cap * rb;
                const bool spill = s.spill_c1 > 0 && !l.swa && h.n_past > s.spill_c1 && !partial;
                const size_t hn = spill ? (size_t) (h.n_past - s.spill_c1) * rb : 0;
                const size_t hs = (size_t) seq * l.cap_hi * rb + (size_t) s.spill_c1 * rb;   // biased pointer (device 0)
                h2d(1, (char *) l.kc + ko, nb);
                h2d(1, (char *) l.vc + ko, nb);
                if (spill) {
                    h2d(0, (char *) l.kc_hi + hs, hn);
                    h2d(0, (char *) l.vc_hi + hs, hn);
                }
                h2d(1, l.conv + (size_t) seq * s.arenas[1].conv_seq, s.conv_elems * sizeof(float));
            }
        }
        if (partial) {   // as reset_seq does: snapshots taken beyond the restored point are no longer valid
            impl::Seq & q = s.sq[seq];
            for (int i = 0; i < s.sn_tot(); ++i) q.snap_pos[i] = -1;
        }
    } catch (...) {
        s.reset_seq(seq);
        s.api.stream_sync(s.st);
        throw;
    }

    impl::Seq & q = s.sq[seq];
    q.n_past = h.n_past;
    q.step_len = 0;
    q.hist = std::move(hist);
    q.ends = std::move(ends);
    *n_out = h.n_past;
    return true;
}

bool llama_inkling_fast::sync_memory(llama_memory_i * mem, const llama_vocab & vocab, uint32_t n_batch,
                                     uint32_t n_ubatch, uint32_t n_pos_per_embd, llama_seq_id seq) {
    return sync_memory_len(mem, vocab, n_batch, n_ubatch, n_pos_per_embd, seq, n_past(seq));
}

bool llama_inkling_fast::sync_memory_append(llama_memory_i * mem, const llama_vocab & vocab, uint32_t n_batch,
                                            uint32_t n_ubatch, uint32_t n_pos_per_embd, llama_seq_id seq, llama_pos from) {
    if (from <= 0) return sync_memory(mem, vocab, n_batch, n_ubatch, n_pos_per_embd, seq);
    p->sync_from = from;
    return sync_memory_len(mem, vocab, n_batch, n_ubatch, n_pos_per_embd, seq, n_past(seq));
}

bool llama_inkling_fast::sync_memory_len(llama_memory_i * mem, const llama_vocab & vocab, uint32_t n_batch,
                                         uint32_t n_ubatch, uint32_t n_pos_per_embd, llama_seq_id seq, llama_pos len) {
    impl & s = *p;
    impl::batch_scope bscope(s);   // two or more engines: the whole call is one enqueue block (IKF_TOK_TRACE)
    if (!mem) return len == 0;
    if (seq < 0 || seq >= s.n_seq) return false;
    if (len < 0 || len > s.sq[seq].n_past) return false;
    const std::vector<int32_t> & hist = s.sq[seq].hist;
    // metadata only: the memory is no_alloc, so clearing the sequence and the cell bookkeeping of init_batch / apply
    // are the same calls decode() makes, with the engine's own tokens and positions
    // from > 0 (sync_memory_append): the memory already holds positions [0, from) of seq as the engine has them; add the rest
    const llama_pos from = s.sync_from;
    s.sync_from = 0;
    if (from > 0) {
        if (from > len || mem->seq_pos_max(seq) + 1 != from) return false;
    } else if (s.n_seq == 1) {
        mem->clear(false);
    } else if (!mem->seq_rm(seq, -1, -1)) {
        return false;
    }
    const uint32_t n = (uint32_t) len;
    const uint32_t chunk = std::max<uint32_t>(1, std::min(n_batch, n_ubatch));
    for (uint32_t done = (uint32_t) std::max<llama_pos>(0, from); done < n;) {
        const uint32_t k = std::min(n - done, chunk);
        llama_batch_ext batch(k, 0, 0, s.n_seq, mem, vocab.n_tokens(), n_pos_per_embd);
        for (uint32_t i = 0; i < k; ++i) {
            const int32_t idx = batch.add_token(seq);
            llama_pos pos = (llama_pos) (done + i);
            if (idx < 0 || !batch.set_token_id(idx, hist[done + i]) || !batch.set_token_pos(idx, &pos)) {
                LLAMA_LOG_ERROR("%s: failed to build the memory batch\n", __func__);
                return false;
            }
        }
        llama_batch_allocr balloc(n_pos_per_embd);
        if (!balloc.init(batch, vocab, false)) {
            LLAMA_LOG_ERROR("%s: memory batch rejected\n", __func__);
            return false;
        }
        llama_memory_context_ptr mctx = mem->init_batch(balloc, n_ubatch, false);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: memory could not take the restored positions\n", __func__);
            return false;
        }
        do {
            if (!mctx->apply()) return false;
        } while (mctx->next());
        done += k;
    }
    return true;
}
