// wp-local-provider.cpp - pipe_local_experts::provider backed by wp_expert_pool::ExpertPool.
//
// Owns, in the spine process, the routed experts that the placement assigns to WP_LOCAL_EXPERT_OWNER.
// One ExpertPool (one arena on WP_LOCAL_EXPERT_DEVICE) serves every moe_v1 layer.
//
// Ordering (no host sync on the compute stream):
//  - prepare(): ExpertPool::ensure_resident() makes the page-in copy events a GPU-side wait of
//    compute_backend (ggml_backend_event_wait), then enqueues the three offset-table writes on
//    compute_backend (ggml_backend_tensor_set_async). When compute_backend cannot reach the expert GPU
//    (table_writer), those writes go on the expert device's backend and compute_backend waits on an event.
//    The masked node is enqueued after prepare().
//  - Offset tables: k_offset_slots sets per layer, one per issue slot (row group * 2 + chunk). Each node
//    reads the set of its own slot, so a later prepare on another slot never overwrites it. A write is
//    enqueued on the compute stream, so it runs after every node enqueued before it. That is safe only if
//    prepare(il, slot, k+1) is not called before node(il, slot, k) is enqueued. outstanding_slot_overlap
//    counts the violations.
//  - Host shadow for the tables is overwritten by the next prepare; the async H2D from pageable
//    memory has already consumed it when the call returns.
//  - release(): ExpertPool records one last-use event on compute_backend after the consumer and fences
//    the slots; the copy stream waits on it before overwriting a released slot (no host sync).
// Every pool call is serialised by mu_ (the pool is single-driver); prepare may run on the issue thread.
// WP_ASYNC_ISSUE_DECODE: a decode publish prepare (see decode_publish_pending) puts its page-in waits, table writes and
// the gate flag on the pool backend's copy stream instead of compute, because the gate spins on compute.

#include "wp-expert-pool.h"
#include "wp-peer.h"
#include "wp-local-ring.h"

#include "pipe-local-experts.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda-ml8-pf.h"
#include "ggml.h"
#include "gguf.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <array>
#include <chrono>
#include <cctype>
#include <condition_variable>
#include <deque>
#include <thread>

#if defined(GGML_USE_HIP)
#include <hip/hip_runtime.h>
#endif

// Weak references MUST be extern "C" (the .cu definitions have C linkage; a C++ declaration here mangles the name, the
// pointer resolves to null and every copy-stream call silently fell back to the compute stream).
extern "C" {
bool ggml_backend_cuda_wp_copy_tensor_async(ggml_backend_t, ggml_tensor *, const void *, size_t, size_t)
    __attribute__((weak));
bool ggml_backend_cuda_wp_copy_stream_record_event(ggml_backend_t, ggml_backend_event_t) __attribute__((weak));
bool ggml_backend_cuda_wp_copy_stream_record_event_at(ggml_backend_t, ggml_backend_event_t, const char *) __attribute__((weak));
bool ggml_backend_cuda_wp_event_query(ggml_backend_event_t) __attribute__((weak));
size_t ggml_backend_cuda_wp_copy_ring_dump(char *, size_t, int) __attribute__((weak));
size_t ggml_backend_cuda_wp_stream_dump(char *, size_t) __attribute__((weak));
void ggml_backend_cuda_wp_stream_note_backend(ggml_backend_t, const char *) __attribute__((weak));
size_t wp_evict_diag_dump(char *, size_t) __attribute__((weak));
void ggml_wp_gate_host_release(const void * flag, uint64_t generation) __attribute__((weak));
bool ggml_wp_gate_host_mode(void) __attribute__((weak));
bool ggml_wp_gate_compute_blocker(ggml_backend_t backend, int ms) __attribute__((weak));
// WP_LOCAL_PHASED (ggml-cuda, wp-ml8-phased.cuh): static per-(layer, slot) binding of the host-coherent phase words the
// phased GGML_OP_ML8_MOE_FFN node reads at run time (graph-capturable).
void ggml_backend_cuda_wp_phase_bind(int32_t key, const uint64_t * want, const uint64_t * have, const int32_t * late,
                                     const int64_t * tables, const int32_t * tabs_valid, int32_t n_expert)
    __attribute__((weak));
bool ggml_backend_cuda_wp_copy_stream_write_value(ggml_backend_t backend, uint64_t * flag, uint64_t value)
    __attribute__((weak));
// WP_LOCAL_PHASED_RESIDENT: static per-key pinned set (device mask + ring offset tables) and the in-op gate words.
void ggml_backend_cuda_wp_phase_bind_resident(int32_t key, const int32_t * pinned_mask, const int64_t * off_gate,
                                              const int64_t * off_up, const int64_t * off_down) __attribute__((weak));
void ggml_backend_cuda_wp_phase_bind_gate(int32_t key, const uint64_t * flag, const uint64_t * gen_done, uint64_t * fail,
                                          int32_t timeout_ms) __attribute__((weak));
// WP_LOCAL_PHASED_STAGES: copy-progress word + per-key stage data.
void ggml_backend_cuda_wp_phase_bind_stages(int32_t key, const uint64_t * prog, const uint64_t * expect,
                                            const int32_t * stage_of, int32_t n_stages) __attribute__((weak));
// WP_LOCAL_DEVTABLE_WRITETHROUGH (ml8-moe-op.cu): per-layer write-through state, keyed by the gate table's device address.
void ggml_backend_cuda_wp_wt_bind(const void * off_gate_key, int64_t * fill, const int64_t * pool, const int32_t * vict,
                                  int32_t * ctl, const int64_t * home, int64_t * tg, int64_t * tu, int64_t * td,
                                  const int64_t * role_off) __attribute__((weak));
// WP_LOCAL_PF_STAGE (ml8-moe-pf.cu): API declared in ggml-cuda-ml8-pf.h; weak so a build without the op turns the knob off.
int  ggml_backend_cuda_ml8_pf_bind(const struct ml8_pf_layer_desc * descs, int n, volatile uint64_t * armed_host,
                                   uint64_t * stats_dev, const struct ml8_pf_params * params) __attribute__((weak));
void ggml_backend_cuda_ml8_pf_launch(ggml_backend_t backend, void * after_event) __attribute__((weak));
int  ggml_backend_cuda_ml8_pf_boundary(ggml_backend_t backend) __attribute__((weak));
void ggml_backend_cuda_ml8_pf_drain(ggml_backend_t backend) __attribute__((weak));
int  ggml_backend_cuda_ml8_pf_timeouts(ggml_backend_t backend, struct ml8_pf_timeout out[ML8_PF_TIMEOUT_RING]) __attribute__((weak));
void ggml_backend_cuda_ml8_pf_stats(ggml_backend_t backend, uint64_t out[ML8_PF_STATS_N]) __attribute__((weak));
void ggml_backend_cuda_ml8_pf_unbind(ggml_backend_t backend) __attribute__((weak));
}
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>

// WP_ASYNC_DECODE_LOG=1 diagnostics (read once; off = one bool check). One "ADL " line per event on stderr.
static bool adl_on() {
    static const bool on = [] {
        const char * e = std::getenv("WP_ASYNC_DECODE_LOG");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

static uint64_t adl_us() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// WP_ASYNC_GATE_DIAG=1 (read once): per-gate prepare/SIGNAL counters and a GATE_DIAG line every 200 steps (step_boundary).
static bool gate_diag_on() {
    static const bool on = [] {
        const char * e = std::getenv("WP_ASYNC_GATE_DIAG");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

// Under async decode only, default on (WP_ASYNC_DECODE_GEN_HOST=0 = A/B opt-out, read once): prepare_signal writes the
// host generation it is given (the dispatcher's decode_gen_ count, advanced once per execution of the gate). The device
// snapshot gen_done + 1 is one ahead after a timed-out execution (the SIGNAL still ran), which made every later gate
// pass before its prepare. Without async decode the snapshot is written, as before.
static bool gen_host_env_on() {
    static const bool on = [] {
        const char * e = std::getenv("WP_ASYNC_DECODE_GEN_HOST");
        return e == nullptr || e[0] != '0';
    }();
    return on;
}

static bool gen_host_on() {
    return pipe_local_experts::async_decode_active() && gen_host_env_on();
}

// Decode gates only: their timeout is capped here (async decode only). Other gates keep the timeout they were given.
static constexpr int32_t k_decode_gate_timeout_cap_ms = 2000;

// WP_ASYNC_DECODE_HOST_FLAG (read once; default on under async decode with a device gate mode, =0 = old path for A/B):
// the device gates poll a word in host-pinned coherent memory (words[4] of the gate) instead of a device I64 tensor, and
// prepare_signal never queues a flag copy. A publisher thread stores the generation into that word once an event
// recorded on the pool copy stream after this prepare's page-ins / table writes has completed (same confirm as the host
// latch mode). Old path (=0): an 8-byte H2D into device memory on the copy stream, polled by the spinning gate with a
// system-scope load. Live failure of the old path: GATE_TIMEOUT expect=N observed=N-1 last_written=N, i.e. the host had
// written N but the gate never saw it within 2 s (the DMA write into VRAM is not ordered against / visible to a resident
// kernel's polling of that line; host mode, which never uses that copy, ran clean on the same build).
static bool host_flag_env_on() {
    static const bool on = [] {
        const char * e = std::getenv("WP_ASYNC_DECODE_HOST_FLAG");
        return e == nullptr || e[0] != '0';
    }();
    return on;
}

// Words per decode gate in decode_block_: [0] gen_done, [1] consumed, [2] fail, [3] flag copy source (old path),
// [4] host flag (WP_ASYNC_DECODE_HOST_FLAG), [5..7] pad (one 64-byte line per gate: no false sharing between gates).
static constexpr size_t k_gate_words = 8;
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <set>
#include <string>
#include <utility>
#include <vector>

// Mapped coherent host-pinned words for the decode gates (HIP build; weak so a non-HIP build links without it).
extern "C" void * ggml_backend_cuda_host_alloc_coherent(size_t size) __attribute__((weak));
extern "C" void   ggml_backend_cuda_host_free_coherent(void * ptr) __attribute__((weak));

namespace {

using wp_expert_pool::ExpertPool;
using wp_expert_pool::LayerRotation;
using wp_expert_pool::OffsetTables;
using wp_expert_pool::Token;

static_assert(wp_expert_pool::kOffsetSlots == pipe_local_experts::k_total_offset_slots,
              "offset slot counts must match");

const char * env_or_null(const char * name) {
    const char * v = std::getenv(name);
    return v != nullptr && v[0] != '\0' ? v : nullptr;
}

// Plain decimal. Unset or empty = def.
uint64_t env_u64_or(const char * name, uint64_t def) {
    const char * v = env_or_null(name);
    if (v == nullptr) {
        return def;
    }
    char * end = nullptr;
    const unsigned long long n = std::strtoull(v, &end, 10);
    if (end == v || *end != '\0') {
        throw std::runtime_error(std::string(name) + ": not a number");
    }
    return (uint64_t) n;
}

// Positive decimal (floating point). Unset or empty = def.
double env_f64_or(const char * name, double def) {
    const char * v = env_or_null(name);
    if (v == nullptr) {
        return def;
    }
    char * end = nullptr;
    const double d = std::strtod(v, &end);
    if (end == v || *end != '\0' || !(d > 0.0)) {
        throw std::runtime_error(std::string(name) + ": not a positive number");
    }
    return d;
}

// Plain bytes, or a binary K/M/G suffix. Unset = 0.
uint64_t parse_bytes_env(const char * name) {
    const char * v = env_or_null(name);
    if (v == nullptr) {
        return 0;
    }
    char * end = nullptr;
    const unsigned long long n = std::strtoull(v, &end, 10);
    if (end == v) {
        throw std::runtime_error(std::string(name) + ": not a number");
    }
    uint64_t mul = 1;
    if (*end == 'k' || *end == 'K') { mul = 1ull << 10; ++end; }
    else if (*end == 'm' || *end == 'M') { mul = 1ull << 20; ++end; }
    else if (*end == 'g' || *end == 'G') { mul = 1ull << 30; ++end; }
    if (*end != '\0') {
        throw std::runtime_error(std::string(name) + ": trailing characters");
    }
    return (uint64_t) n * mul;
}

// WP_LOCAL_PREP_TIMERS_EVERY=N: print the ensure_resident timers every N prepares (0/unset = shutdown only).
uint64_t prep_timers_every() {
    static const uint64_t n = env_u64_or("WP_LOCAL_PREP_TIMERS_EVERY", 0);
    return n;
}

// WP_LOCAL_RING_LEND=1 (default off): decode page-ins may use the reserved ring slots while the ring is idle.
bool ring_lend_knob() {
    static const bool on = [] {
        const char * v = env_or_null("WP_LOCAL_RING_LEND");
        return v != nullptr && std::string(v) == "1";
    }();
    return on;
}

// WP_LOCAL_RING_SHARE=1 (default off): the ring's slots are decode write-through cache slots while no ring node runs.
bool ring_share_knob() {
    static const bool on = [] {
        const char * v = env_or_null("WP_LOCAL_RING_SHARE");
        return v != nullptr && std::string(v) == "1";
    }();
    return on;
}

struct OffsetSet {
    ggml_tensor * gate = nullptr;
    ggml_tensor * up   = nullptr;
    ggml_tensor * down = nullptr;
};

struct LayerState {
    std::vector<uint8_t>  owned;          // [n_expert], 1 = placement-owned and paged
    std::vector<int>      owned_list;     // ascending ids of the owned experts
    size_t                n_owned = 0;
    ggml_tensor *         arena   = nullptr;
    OffsetSet             off[pipe_local_experts::k_total_offset_slots];   // one table set per issue slot
    ggml_tensor *         mask    = nullptr;   // I32 [n_expert], device
    LayerRotation         rot;
};

// WP_ASYNC_ISSUE_DECODE=1 with WP_ASYNC_ISSUE_GPU=1 (default off, read once): decode gates for the local nodes.
static bool decode_gate_knob() {
    static const bool on = [] {
        const char * g = env_or_null("WP_ASYNC_ISSUE_GPU");
        const char * d = env_or_null("WP_ASYNC_ISSUE_DECODE");
        return g != nullptr && std::string(g) == "1" && d != nullptr && std::string(d) == "1";
    }();
    return on;
}

class wp_local_provider final : public pipe_local_experts::provider {
public:
    wp_local_provider(std::unique_ptr<ExpertPool> pool, std::string owner, std::string device_name,
                      int slots) :
        pool_(std::move(pool)), owner_(std::move(owner)), device_name_(std::move(device_name)),
        slots_(slots) {
        probe_peers();
        const int n_expert = pool_->n_expert();
        const std::vector<int> layers = pool_->moe_layers();

        // Decode gates: one I64 flag per (layer, slot) in device memory, allocated with the mask buffer below.
        // WP_LOCAL_DEVTABLE: no decode gates at all (every decode publish node reads the static device tables).
        const bool decode_on = !pipe_local_experts::devtable_knob() && decode_gate_knob() &&
                               ggml_backend_cuda_host_alloc_coherent != nullptr && !layers.empty();
        const size_t n_decode = decode_on ? layers.size() * (size_t) pipe_local_experts::k_total_offset_slots : 0;
        ggml_init_params params = {
            /* .mem_size = */ ggml_tensor_overhead() * (2 * layers.size() + 5 + n_decode) + 4096,
            /* .mem_base = */ nullptr,
            /* .no_alloc = */ true,
        };
        ctx_ = ggml_init(params);
        if (ctx_ == nullptr) {
            throw std::runtime_error("wp_local_provider: failed to allocate tensor metadata");
        }

        // Arena: one I8 view of the pool's single arena buffer (no allocation, non-owning).
        ggml_backend_buffer_t arena_buf = pool_->arena_buffer();
        if (arena_buf == nullptr) {
            throw std::runtime_error("wp_local_provider: pool has no arena buffer");
        }
        ggml_tensor * arena = ggml_new_tensor_1d(ctx_, GGML_TYPE_I8, (int64_t) pool_->arena_bytes());
        if (ggml_backend_tensor_alloc(arena_buf, arena, ggml_backend_buffer_get_base(arena_buf)) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("wp_local_provider: failed to view the arena");
        }
        arena_ = arena;

        for (int il : layers) {
            LayerState & L = layers_[il];
            L.owned.assign((size_t) n_expert, 0);
            for (int e : pool_->owned_experts(il)) {
                L.owned[(size_t) e] = 1;
                L.owned_list.push_back(e);
                ++L.n_owned;
            }
            L.mask = ggml_new_tensor_1d(ctx_, GGML_TYPE_I32, n_expert);
            for (int slot = 0; slot < pipe_local_experts::k_total_offset_slots; ++slot) {
                const OffsetTables tables = pool_->offset_tables(il, slot);
                L.off[slot] = OffsetSet{ tables.off_gate, tables.off_up, tables.off_down };
            }
            if (decode_on) {
                for (int slot = 0; slot < pipe_local_experts::k_total_offset_slots; ++slot) {
                    decode_gates_[{ il, slot }].flag = ggml_new_tensor_1d(ctx_, GGML_TYPE_I64, 1);
                }
            }
            L.arena    = arena_;
            L.rot      = pool_->rotation(il);
            owned_pages_ += L.n_owned;
            if (L.n_owned > 0) {
                ++local_layers_;
            }
        }

        if (decode_on) {
            // 4 KB scratch for the startup copy-stream self-test (allocated with the masks below).
            selftest_ = ggml_new_tensor_1d(ctx_, GGML_TYPE_I8, 4096);
        }

        if (!layers.empty()) {
            ggml_backend_dev_t dev = ggml_backend_get_device(pool_->backend());
            mask_buf_ = ggml_backend_alloc_ctx_tensors_from_buft(ctx_, ggml_backend_dev_buffer_type(dev));
            if (mask_buf_ == nullptr) {
                throw std::runtime_error("wp_local_provider: failed to allocate ownership masks");
            }
            if (!decode_gates_.empty()) {
                // Per gate, k_gate_words host-pinned words: [0] gen_done (SIGNAL adds 1), [1] consumed (SIGNAL adds 1),
                // [2] fail (GATE latches on timeout), [3] gen source of prepare_signal's device write, [4] host flag.
                const size_t n_words = decode_gates_.size() * k_gate_words;
                decode_block_ = static_cast<uint64_t *>(ggml_backend_cuda_host_alloc_coherent(n_words * sizeof(uint64_t)));
                if (decode_block_ == nullptr) {
                    decode_gates_.clear();   // no words: the graph keeps the CPU issue path for every decode issue
                } else {
                    for (size_t i = 0; i < n_words; ++i) {
                        decode_block_[i] = 0;
                    }
                    size_t g = 0;
                    const uint64_t zero = 0;
                    for (auto & kv : decode_gates_) {
                        kv.second.words = decode_block_ + k_gate_words * g++;
                        ggml_backend_tensor_set(kv.second.flag, &zero, 0, sizeof(zero));
                    }
                }
            }
            for (int il : layers) {
                const LayerState & L = layers_.at(il);
                std::vector<int32_t> host((size_t) n_expert, 0);
                for (int e = 0; e < n_expert; ++e) {
                    host[(size_t) e] = L.owned[(size_t) e] ? 1 : 0;
                }
                ggml_backend_tensor_set(L.mask, host.data(), 0, host.size() * sizeof(int32_t));
            }
        }

        const char * ring_env = env_or_null("WP_LOCAL_EXPERT_RING");
        if (ring_env != nullptr && std::string(ring_env) == "1") {
            init_ring(layers);
        }
        init_phase(layers);
        if (pipe_local_experts::devtable_knob()) {
            init_devtable(layers);
        } else if (pipe_local_experts::local_mover_knob()) {
            std::fprintf(stderr, "wp_local_provider: WP_LOCAL_MOVER needs WP_LOCAL_DEVTABLE=1; mover OFF\n");
        }
        if (dyn_knob_ && !dyn_on_) {
            std::fprintf(stderr, "wp_local_provider: WP_LOCAL_DYN_PIN=1 needs WP_LOCAL_EXPERT_RING=1; "
                          "dynamic pinning is OFF\n");
        }
        // WP_ASYNC_ISSUE_DECODE host gate (GGML_CUDA_FLAG_GATE_MODE=host): prepare_signal confirms on the host and releases.
        gate_host_ = !decode_gates_.empty() && ggml_wp_gate_host_mode != nullptr && ggml_wp_gate_host_mode() &&
                     ggml_backend_cuda_wp_copy_stream_record_event != nullptr &&
                     ggml_backend_cuda_wp_event_query != nullptr && ggml_wp_gate_host_release != nullptr;
        // Device gate modes: host-written flag word + publisher thread (WP_ASYNC_DECODE_HOST_FLAG, default on).
        host_flag_ = !decode_gates_.empty() && !gate_host_ && host_flag_env_on() &&
                     ggml_backend_cuda_wp_copy_stream_record_event != nullptr &&
                     ggml_backend_cuda_wp_event_query != nullptr;
        if (!decode_gates_.empty()) {
            async_decode_selftest();
            watch_thread_ = std::thread([this] { copy_watch_main(); });
        }
        if (host_flag_) {
            pub_thread_ = std::thread([this] { pub_main(); });
            std::fprintf(stderr, "wp_local_provider: decode gates poll a host-written flag (WP_ASYNC_DECODE_HOST_FLAG=1, "
                         "publisher thread confirms the copy stream)\n");
        }
        if (gate_host_) {
            std::fprintf(stderr, "wp_local_provider: decode gates use the host latch (GGML_CUDA_FLAG_GATE_MODE=host)\n");
        }
        // WP_EXPERT_VICTIM_RESERVE=N: the pool's victim reserve is refilled by this thread after every prepare, under mu_
        // (off the path from the routing readback to the first page-in H2D of the next prepare).
        if (env_u64_or("WP_EXPERT_VICTIM_RESERVE", 0) != 0) {
            refill_thread_ = std::thread([this] { refill_main(); });
            std::fprintf(stderr, "wp_local_provider: WP_EXPERT_VICTIM_RESERVE=%llu: victims pre-selected after each "
                         "prepare (needs WP_EXPERT_BATCH_VICTIM=1)\n",
                         (unsigned long long) env_u64_or("WP_EXPERT_VICTIM_RESERVE", 0));
        }
    }

    void refill_main() {
        std::unique_lock<std::mutex> lk(refill_mu_);
        while (!refill_stop_) {
            refill_cv_.wait(lk, [this] { return refill_stop_ || refill_req_; });
            if (refill_stop_) {
                break;
            }
            refill_req_ = false;
            lk.unlock();
            {
                std::lock_guard<std::mutex> lock(mu_);
                pool_->refill_victim_reserve();
            }
            lk.lock();
        }
    }
    void refill_request() {
        if (!refill_thread_.joinable()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(refill_mu_);
            refill_req_ = true;
        }
        refill_cv_.notify_one();
    }
    void refill_stop() {
        if (!refill_thread_.joinable()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(refill_mu_);
            refill_stop_ = true;
        }
        refill_cv_.notify_all();
        refill_thread_.join();
        std::fprintf(stderr, "wp_local_provider: WP_EXPERT_VICTIM_RESERVE batches_from_reserve=%llu fallback_scans=%llu "
                     "busy_candidates=%llu\n",
                     (unsigned long long) pool_->victim_reserve_used(),
                     (unsigned long long) pool_->victim_reserve_missed(),
                     (unsigned long long) pool_->victim_reserve_busy());
    }

    ~wp_local_provider() override {
        refill_stop();
        pub_stop();
        copy_watch_stop();
        if (pool_) {
            // Drop prediction pins nobody consumed before the pool goes away (no GPU work reads them).
            for (auto & kv : pred_pins_) {
                for (const PredPin & p : kv.second) {
                    pool_->release(p.t, pool_->backend());
                }
            }
            pred_pins_.clear();
            const wp_expert_pool::Stats st = pool_->stats();
            const std::string prep = wp_expert_pool::prep_timers_summary();
            std::string dyn;   // WP_LOCAL_DYN_PIN counters: printed only when the feature is active
            if (dyn_on_) {
                char buf[192];
                std::snprintf(buf, sizeof buf, " dyn_pin_passes=%llu dyn_pin_swaps=%llu dyn_pin_d2h=%llu "
                              "dyn_pin_skipped=%llu",
                              (unsigned long long) n_dyn_pin_passes_, (unsigned long long) n_dyn_pin_swaps_,
                              (unsigned long long) n_dyn_pin_d2h_, (unsigned long long) n_dyn_pin_skipped_);
                dyn = buf;
            }
            if (st.n_zc != 0 || st.n_zc_refused != 0) {
                std::fprintf(stderr, "wp_local_provider: zerocopy_miss n_zc=%llu fill_accepted=%llu refused=%llu\n",
                             (unsigned long long) st.n_zc, (unsigned long long) st.n_zc_fill,
                             (unsigned long long) st.n_zc_refused);
            }
            std::string rsx;
            if (ring_share_) {
                char rb[160];
                std::snprintf(rb, sizeof(rb), " ring_share_lends=%llu returns=%llu evicted=%llu lend_ms=%.1f",
                              (unsigned long long) rs_lends_, (unsigned long long) rs_returns_,
                              (unsigned long long) rs_evicted_, rs_lend_ms_);
                rsx = rb;
            }
            std::fprintf(stderr, "wp_local_provider: shutdown prepares=%llu empty=%llu slot_overlap=%llu "
                          "ensure=%llu experts_requested=%llu resident_hit=%llu pagein=%llu host_hit=%llu "
                          "bytes_h2d=%llu prefetch_calls=%llu prefetch_submitted=%llu prefetch_hit=%llu "
                          "prefetch_evicted=%llu prefetch_no_budget=%llu prefetch_errors=%llu "
                          "pred_prefetch_calls=%llu pred_prefetch_submitted=%llu "
                          "pred_pin_calls=%llu pred_pin_tokens=%llu pred_pin_pagein=%llu pred_pin_errors=%llu "
                          "pred_pin_replaced=%llu pred_pin_consumed=%llu pred_cover_req=%llu pred_cover_hit=%llu "
                          "pred_none_at_prepare=%llu "
                          "ring_lend_dropped=%llu ring_lend_reclaims=%llu%s "
                          "live=%llu%s%s\n",
                          (unsigned long long) n_prepare_, (unsigned long long) n_prepare_empty_,
                          (unsigned long long) n_slot_overlap_,
                          (unsigned long long) st.n_ensure, (unsigned long long) st.n_experts_requested,
                          (unsigned long long) st.n_resident_hit, (unsigned long long) st.n_pagein,
                          (unsigned long long) st.n_host_hit, (unsigned long long) st.bytes_h2d,
                          (unsigned long long) n_prefetch_calls_, (unsigned long long) st.n_prefetch_submitted,
                          (unsigned long long) st.n_prefetch_hit, (unsigned long long) st.n_prefetch_evicted,
                          (unsigned long long) n_prefetch_no_budget_, (unsigned long long) n_prefetch_errors_,
                          (unsigned long long) n_pred_prefetch_calls_, (unsigned long long) n_pred_prefetch_submitted_,
                          (unsigned long long) pred_pin_calls_, (unsigned long long) pred_pin_tokens_,
                          (unsigned long long) st.n_pred_pin_pagein, (unsigned long long) pred_pin_errors_,
                          (unsigned long long) pred_pin_replaced_, (unsigned long long) pred_pin_consumed_,
                          (unsigned long long) pred_cover_req_, (unsigned long long) pred_cover_hit_,
                          (unsigned long long) pred_none_at_prepare_,
                          (unsigned long long) st.n_ring_lend_dropped, (unsigned long long) ring_lend_reclaims_, rsx.c_str(),
                          (unsigned long long) st.n_live_tokens, dyn.c_str(), prep.c_str());
        }
        live_.clear();
        if (phase_blocks_ != nullptr) {
            std::fprintf(stderr, "wp_local_provider: WP_LOCAL_PHASED prepares_phased=%llu (async %llu) fallback=%llu\n",
                         (unsigned long long) n_phased_, (unsigned long long) n_phased_async_,
                         (unsigned long long) n_phase_fallback_);
            if (stage_blocks_ != nullptr) {
                std::fprintf(stderr, "wp_local_provider: WP_LOCAL_PHASED_STAGES=%d staged_prepares=%llu copy_progress=%llu\n",
                             (int) n_stages_, (unsigned long long) n_staged_prep_,
                             (unsigned long long) __atomic_load_n(copy_prog_, __ATOMIC_ACQUIRE));
                pool_->set_copy_progress_word(nullptr);
                ggml_backend_cuda_host_free_coherent(stage_blocks_);
                ggml_backend_cuda_host_free_coherent(copy_prog_);
                stage_blocks_ = nullptr;
                copy_prog_    = nullptr;
            }
            ggml_backend_cuda_host_free_coherent(phase_blocks_);
            phase_blocks_ = nullptr;
        }
        if (phase_tables_ != nullptr) {
            ggml_backend_cuda_host_free_coherent(phase_tables_);
            phase_tables_ = nullptr;
        }
        pfs_shutdown();     // WP_LOCAL_PF_STAGE: the prefetch program reads and writes the tables, so it stops first
        mover_shutdown();   // WP_LOCAL_DEVTABLE_CACHE: settles in-flight copies/fences before the tables and the pool go
        if (dt_on_) {
            std::fprintf(stderr, "wp_local_provider: WP_LOCAL_DEVTABLE prepares_skipped=%llu\n",
                         (unsigned long long) n_dt_skipped_.load());
        }
        for (auto & kv : spine_ha_) {
            if (kv.second.buf != nullptr) {
                ggml_backend_buffer_free(kv.second.buf);
            }
            if (kv.second.ctx != nullptr) {
                ggml_free(kv.second.ctx);
            }
        }
        spine_ha_.clear();
        if (dt_buf_ != nullptr) {
            ggml_backend_buffer_free(dt_buf_);
            dt_buf_ = nullptr;
        }
        if (dt_ctx_ != nullptr) {
            ggml_free(dt_ctx_);
            dt_ctx_ = nullptr;
        }
        if (res_buf_ != nullptr) {
            ggml_backend_buffer_free(res_buf_);
            res_buf_ = nullptr;
        }
        if (res_ctx_ != nullptr) {
            ggml_free(res_ctx_);
            res_ctx_ = nullptr;
        }
        if (decode_block_ != nullptr) {
            ggml_backend_cuda_host_free_coherent(decode_block_);
            decode_block_ = nullptr;
        }
        copy_events_free();
        pool_.reset();
        ring_.reset();   // stops the pager thread before its arena and tables are freed (the pager never touches the pool)
        if (ring_off_buf_ != nullptr) {
            ggml_backend_buffer_free(ring_off_buf_);
        }
        if (ring_ctx_ != nullptr) {
            ggml_free(ring_ctx_);
        }
        if (mask_buf_ != nullptr) {
            ggml_backend_buffer_free(mask_buf_);
        }
        if (ctx_ != nullptr) {
            ggml_free(ctx_);
        }
    }

    // ---- WP_LOCAL_PHASED: host-coherent phase words per (layer, slot), bound once to the phased node ----
    static constexpr int k_phase_max_late = 64;
    struct PhaseBlk {
        uint64_t want;                      // host: generation this prepare's late pass needs
        uint64_t have;                      // copy stream (hipStreamWriteValue64): generation whose copies landed
        int32_t  late[1 + k_phase_max_late]; // [0] = n late (-1 all late, -2 no wait), [1..n] expert ids
        int32_t  tabs_valid;                // 1: this execution's offset tables are in the host tables (async)
        int32_t  pad[10];                   // 320 bytes per block
    };
    // WP_LOCAL_PHASED_STAGES=G (2..4, default off; needs WP_LOCAL_PHASED=1, compute-stream prepares only): the late
    // experts are ordered by when their page-in lands (copy-progress word the pool's copy stream advances after every
    // page-in); the first G-1 get a stage each, the rest the last stage. The node runs stage s's tiles as soon as the
    // progress word passes expect[s], the last stage after the usual have >= want. Same tiles, same kernels: the output
    // is bit-identical, only the launch order changes.
    static constexpr int k_max_stages = 4;
    struct StageBlk {
        uint64_t expect[k_max_stages];      // [s] progress value for stage s (s < G-1); 0 = no wait
        int32_t  stage_of[k_phase_max_late]; // stage of late[1 + j]
    };
    static int32_t stages_knob() {
        static const int32_t n = [] {
            const char * e = std::getenv("WP_LOCAL_PHASED_STAGES");
            const int v = e != nullptr ? std::atoi(e) : 0;
            return (int32_t) (v >= 2 ? std::min(v, (int) k_max_stages) : 0);
        }();
        return n;
    }
    StageBlk * stage_blk(int il, int slot) {
        if (stage_blocks_ == nullptr) {
            return nullptr;
        }
        const auto it = phase_index_.find(pipe_local_experts::phase_key(il, slot));
        return it == phase_index_.end() ? nullptr : stage_blocks_ + it->second;
    }
    PhaseBlk * phase_blk(int il, int slot) {
        if (phase_blocks_ == nullptr) {
            return nullptr;
        }
        const auto it = phase_index_.find(pipe_local_experts::phase_key(il, slot));
        return it == phase_index_.end() ? nullptr : phase_blocks_ + it->second;
    }
    // WP_LOCAL_PHASED_ASYNC: host tables of (il, slot), only for host-flag decode gates (the gate is then raised directly).
    int64_t * phase_async_tables(int il, int slot) {
        if (phase_tables_ == nullptr || !host_flag_ || gate_host_) {
            return nullptr;
        }
        const auto it = phase_tab_index_.find(pipe_local_experts::phase_key(il, slot));
        return it == phase_tab_index_.end() ? nullptr : phase_tables_ + it->second;
    }
    void init_phase(const std::vector<int> & layers) {
        if (!pipe_local_experts::phased_knob() || ggml_backend_cuda_wp_phase_bind == nullptr ||
            ggml_backend_cuda_host_alloc_coherent == nullptr || layers.empty()) {
            if (pipe_local_experts::phased_knob()) {
                std::fprintf(stderr, "wp_local_provider: WP_LOCAL_PHASED=1 but the HIP phase hooks are missing; OFF\n");
            }
            return;
        }
        const size_t n = layers.size() * (size_t) pipe_local_experts::k_total_offset_slots;
        phase_blocks_ = static_cast<PhaseBlk *>(ggml_backend_cuda_host_alloc_coherent(n * sizeof(PhaseBlk)));
        if (phase_blocks_ == nullptr) {
            std::fprintf(stderr, "wp_local_provider: WP_LOCAL_PHASED: coherent alloc failed; OFF\n");
            return;
        }
        std::memset((void *) phase_blocks_, 0, n * sizeof(PhaseBlk));
        // WP_LOCAL_PHASED_ASYNC=1: host-coherent offset tables for the first context's slots (async decode).
        const char * ae = std::getenv("WP_LOCAL_PHASED_ASYNC");
        const size_t ne = (size_t) pool_->n_expert();
        if (ae != nullptr && ae[0] == '1') {
            const size_t nt = layers.size() * (size_t) pipe_local_experts::k_offset_slots;
            phase_tables_ = static_cast<int64_t *>(ggml_backend_cuda_host_alloc_coherent(nt * 3 * ne * sizeof(int64_t)));
            if (phase_tables_ == nullptr) {
                std::fprintf(stderr, "wp_local_provider: WP_LOCAL_PHASED_ASYNC: coherent alloc failed; OFF\n");
            } else {
                std::memset((void *) phase_tables_, 0, nt * 3 * ne * sizeof(int64_t));
            }
        }
        // WP_LOCAL_PHASED_STAGES: progress word (handed to the pool) and one StageBlk per phase block.
        if (stages_knob() >= 2 && ggml_backend_cuda_wp_phase_bind_stages != nullptr) {
            copy_prog_    = static_cast<uint64_t *>(ggml_backend_cuda_host_alloc_coherent(64));
            stage_blocks_ = static_cast<StageBlk *>(ggml_backend_cuda_host_alloc_coherent(n * sizeof(StageBlk)));
            if (copy_prog_ == nullptr || stage_blocks_ == nullptr) {
                std::fprintf(stderr, "wp_local_provider: WP_LOCAL_PHASED_STAGES: coherent alloc failed; OFF\n");
                copy_prog_    = nullptr;
                stage_blocks_ = nullptr;
            } else {
                std::memset((void *) copy_prog_, 0, 64);
                std::memset((void *) stage_blocks_, 0, n * sizeof(StageBlk));
                n_stages_ = stages_knob();
                pool_->set_copy_progress_word(copy_prog_);
                std::fprintf(stderr, "wp_local_provider: WP_LOCAL_PHASED_STAGES=%d: late experts run in landing order\n",
                             (int) n_stages_);
            }
        } else if (stages_knob() >= 2) {
            std::fprintf(stderr, "wp_local_provider: WP_LOCAL_PHASED_STAGES set but the HIP stage hook is missing; OFF\n");
        }
        size_t i = 0;
        size_t t = 0;
        for (int il : layers) {
            for (int slot = 0; slot < pipe_local_experts::k_total_offset_slots; ++slot, ++i) {
                PhaseBlk & b = phase_blocks_[i];
                if (stage_blocks_ != nullptr) {
                    StageBlk & sb = stage_blocks_[i];
                    ggml_backend_cuda_wp_phase_bind_stages(pipe_local_experts::phase_key(il, slot), copy_prog_, sb.expect,
                                                           sb.stage_of, n_stages_);
                }
                b.late[0] = -2;
                const int32_t key = pipe_local_experts::phase_key(il, slot);
                phase_index_[key] = i;
                int64_t * tabs = nullptr;
                if (phase_tables_ != nullptr && slot < pipe_local_experts::k_offset_slots) {
                    tabs = phase_tables_ + t * 3 * ne;
                    phase_tab_index_[key] = t * 3 * ne;
                    ++t;
                }
                ggml_backend_cuda_wp_phase_bind(key, &b.want, &b.have, b.late, tabs, &b.tabs_valid, (int32_t) ne);
            }
        }
        std::fprintf(stderr, "wp_local_provider: WP_LOCAL_PHASED=1: %zu phase blocks bound (device-flag late wait)\n", n);
        init_phase_resident(layers);
    }

    // WP_LOCAL_PHASED_RESIDENT=1 (needs WP_LOCAL_PHASED_ASYNC=1 and the ring): the pinned-in-place experts of each layer
    // (ring hot list) as a device mask, bound with the ring's static offset tables. The decode node computes them right
    // after routing, before its gate. Pinned pages never move during decode; WP_LOCAL_DYN_PIN changes them only at a
    // step boundary (GPU idle), where dyn_write_tables rewrites the mask too.
    bool res_on_ = false;
    ggml_context *        res_ctx_ = nullptr;
    ggml_backend_buffer_t res_buf_ = nullptr;
    std::map<int, ggml_tensor *> res_mask_;
    void write_res_mask(int il) {
        const auto it = res_mask_.find(il);
        if (it == res_mask_.end()) {
            return;
        }
        std::vector<int32_t> m((size_t) pool_->n_expert(), 0);
        for (int e : ring_plan_.hot_list[(size_t) il]) {
            m[(size_t) e] = 1;
        }
        ggml_backend_tensor_set(it->second, m.data(), 0, m.size() * sizeof(int32_t));
    }
    void init_phase_resident(const std::vector<int> & layers) {
        const char * re = std::getenv("WP_LOCAL_PHASED_RESIDENT");
        if (re == nullptr || re[0] != '1') {
            return;
        }
        if (!ring_ || phase_tables_ == nullptr || ggml_backend_cuda_wp_phase_bind_resident == nullptr ||
            ggml_backend_cuda_wp_phase_bind_gate == nullptr) {
            std::fprintf(stderr, "wp_local_provider: WP_LOCAL_PHASED_RESIDENT=1 needs WP_LOCAL_EXPERT_RING=1, "
                         "WP_LOCAL_PHASED_ASYNC=1 and the HIP hooks; OFF\n");
            return;
        }
        ggml_init_params params = {
            /* .mem_size = */ ggml_tensor_overhead() * (layers.size() + 4) + 1024,
            /* .mem_base = */ nullptr,
            /* .no_alloc = */ true,
        };
        res_ctx_ = ggml_init(params);
        for (int il : layers) {
            if (ring_tensors_.count(il) != 0) {
                res_mask_[il] = ggml_new_tensor_1d(res_ctx_, GGML_TYPE_I32, pool_->n_expert());
            }
        }
        res_buf_ = ggml_backend_alloc_ctx_tensors_from_buft(
            res_ctx_, ggml_backend_dev_buffer_type(ggml_backend_get_device(pool_->backend())));
        if (res_buf_ == nullptr) {
            std::fprintf(stderr, "wp_local_provider: WP_LOCAL_PHASED_RESIDENT: mask alloc failed; OFF\n");
            return;
        }
        size_t n_pinned = 0;
        for (auto & kv : res_mask_) {
            const int il = kv.first;
            write_res_mask(il);
            n_pinned += ring_plan_.hot_list[(size_t) il].size();
            const RingTensors & rt = ring_tensors_.at(il);
            for (int slot = 0; slot < pipe_local_experts::k_offset_slots; ++slot) {
                ggml_backend_cuda_wp_phase_bind_resident(pipe_local_experts::phase_key(il, slot),
                                                         (const int32_t *) kv.second->data, (const int64_t *) rt.gate->data,
                                                         (const int64_t *) rt.up->data, (const int64_t *) rt.down->data);
            }
        }
        res_on_ = true;
        std::fprintf(stderr, "wp_local_provider: WP_LOCAL_PHASED_RESIDENT=1: %zu layers, %zu pinned experts computed "
                     "before the decode gate\n", res_mask_.size(), n_pinned);
    }

    // ---- WP_LOCAL_DEVTABLE: per-layer device expert tables ([L][3][n_expert] I64, one contiguous device tensor) ----
    // Entry = arena-relative offset of the expert's role blob: a pinned VRAM slot, a mover cache slot
    // (WP_LOCAL_DEVTABLE_CACHE), or the expert's pinned host-arena blob read in place. Contents change only at
    // devtable_step(), by a stream-ordered write on the compute stream between two steps' work.
    bool                                        dt_on_  = false;
    ggml_context *                              dt_ctx_ = nullptr;
    ggml_backend_buffer_t                       dt_buf_ = nullptr;
    ggml_tensor *                               dt_all_ = nullptr;   // I64 [L * 3 * ne]
    std::map<int, std::array<ggml_tensor *, 3>> dt_;                 // layer -> views of dt_all_ (gate, up, down)
    std::map<int, int>                          dt_lidx_;            // layer -> table index (immutable after init)
    std::vector<int>                            dt_layers_;          // table index -> layer
    int                                         dt_ne_ = 0;
    std::atomic<uint64_t>                       n_dt_skipped_{ 0 };
    std::vector<int64_t>                        dt_shadow_;          // [L][3][ne] host copy of the device tables
    std::vector<int64_t>                        dt_home_;            // [L][3][ne] host-blob entries (demotion target)

    // ---- WP_LOCAL_DEVTABLE_CACHE: the mover (radiance heat.h / planner.h / mover.h, single graph thread) ----
    enum : uint8_t { DT_NONE = 0, DT_PINNED = 1, DT_HOST = 2, DT_HOST_FIXED = 3 };   // FIXED: not copyable to a slot
    struct DtSrc {
        const void * src = nullptr;
        uint64_t     bytes = 0;
        uint64_t     role_off[3] = { 0, 0, 0 };
    };
    struct CSlot {
        uint64_t off  = 0;
        int8_t   st   = 0;     // 0 free, 1 copying, 2 resident (published), 3 quarantined, 4 handed out empty (wt), 5 lent to ring
        int32_t  unit = -1;    // li * ne + expert
    };
    struct MvBatch {
        ggml_backend_event_t ev = nullptr;
        std::vector<int32_t> slots;
    };
    std::atomic<bool>                        mv_on_{ false };
    float                                    mv_decay_ = 0.95f, mv_hyst_ = 1.25f, mv_gain_ = 1.5f, mv_cap_ = 512.0f;
    int                                      mv_moves_ = 64;
    size_t                                   mv_turnover_ = 192;
    std::vector<uint8_t>                     dt_kind_;    // [L][ne]
    std::vector<int32_t>                     dt_cslot_;   // [L][ne] cache slot holding the unit (published), -1 none
    std::vector<uint8_t>                     dt_busy_;    // [L][ne] promotion in flight
    std::vector<float>                       dt_heat_;    // [L][ne]
    std::vector<DtSrc>                       dt_src_;     // [L][ne]
    std::unique_ptr<std::atomic<uint32_t>[]> dt_cnt_;     // [L][ne] routing histogram of the current step
    std::vector<CSlot>                       cslots_;
    std::vector<int32_t>                     cfree_;
    // WP_LOCAL_RING_SHARE
    bool                                     ring_share_ = false;   // knob on and init succeeded
    bool                                     ring_share_verify_ = false;   // WP_LOCAL_RING_SHARE_VERIFY=1
    bool                                     ring_lent_  = true;    // cslots_[rs_lo_ .. rs_lo_+rs_n_) are st==5 (owned by the ring)
    bool                                     ring_used_  = false;   // a ring commit with work ran since the last devtable_step
    size_t                                   rs_lo_ = 0, rs_n_ = 0;
    ggml_backend_t                           mv_compute_ = nullptr; // compute stream of the last devtable_step
    uint64_t                                 rs_lends_ = 0, rs_returns_ = 0, rs_evicted_ = 0;
    double                                   rs_lend_ms_ = 0.0;
    std::deque<MvBatch>                      mv_copies_;  // promotions in flight (pool copy stream), oldest first
    std::deque<MvBatch>                      mv_fences_;  // quarantined slots behind a compute-stream fence
    int64_t *                                mv_stage_[2] = { nullptr, nullptr };
    ggml_backend_event_t                     mv_stage_ev_[2] = { nullptr, nullptr };
    int                                      mv_stage_i_ = 0;
    std::vector<uint8_t>                     mv_dirty_;   // [L]
    struct MvStats {
        uint64_t steps = 0, promotions = 0, demotions = 0, published = 0, refused = 0, starved = 0, uploads = 0;
        uint64_t routed = 0, routed_pinned = 0, routed_cache = 0;            // selections (row x expert)
        uint64_t distinct = 0, distinct_pinned = 0, distinct_cache = 0;      // distinct experts per (layer, step)
        uint64_t host_bytes = 0;                                             // blob bytes of the host-read ones
    } mvs_;
    bool                                     mv_multi_logged_ = false;
    // ---- WP_LOCAL_DEVTABLE_WRITETHROUGH: admit-on-miss through the kernel's own host reads, per-layer LRU victims ----
    bool                                     wt_knob_ = false;    // requested (tensors allocated)
    bool                                     wt_on_   = false;    // bound and running
    bool                                     wt_all_  = false;    // WP_LOCAL_DEVTABLE_WT_ALL: pinned experts are evictable
    // Victims are safe because every node of a layer runs on one stream in graph order (the claim's table flip is
    // stream-ordered before any later reader). GGML_CUDA_GRAPH_OPT runs graph branches on extra streams: no victims then.
    std::atomic<bool>                        wt_multi_{ false };
    size_t                                   wt_Q_    = 0;        // pool entries per layer and step
    ggml_tensor *                            wt_fill_ = nullptr;  // I64 [L * ne]
    ggml_tensor *                            wt_pool_ = nullptr;  // I64 [L * Q] slot bases
    ggml_tensor *                            wt_vict_ = nullptr;  // I32 [L * Q] resident expert of that slot, -1 empty
    ggml_tensor *                            wt_ctl_  = nullptr;  // I32 [L * (2 + 2Q)]
    ggml_tensor *                            wt_home_ = nullptr;  // I64 [L * 3 * ne] in-place host entries
    std::vector<int64_t>                     wt_fill_h_;          // host shadow of wt_fill_
    std::vector<int64_t>                     wt_pool_h_;
    std::vector<int32_t>                     wt_vict_h_;
    std::vector<int32_t>                     wt_ctl_h_;           // [L * (2 + 2Q)]: read back / uploaded
    struct WtHand { int32_t si; int32_t victim; };             // victim: unit (li * ne + e), -1 = empty slot
    std::vector<std::vector<WtHand>>         wt_hand_;            // [L] entries handed out this step
    std::vector<uint64_t>                    wt_stamp_;           // [L][ne] last step the unit was routed or filled
    // ---- WP_LOCAL_DEVTABLE_WT_PINNED: pinned experts evictable once a background reader has a host copy of them ----
    bool                                     lz_on_ = false;
    uint64_t                                 lz_budget_ = 0;       // bytes of droppable backfill copies
    std::vector<uint8_t>                     dt_has_host_;         // [U] a host copy exists (entries could go home)
    std::vector<uint8_t>                     lz_state_;            // [U] 0 none, 1 queued/reading, 2 held (droppable)
    std::vector<uint8_t>                     wt_home_dirty_;       // [L] device home table needs this layer
    uint64_t                                 lz_held_bytes_ = 0;
    uint64_t                                 lz_inflight_ = 0;
    uint64_t                                 lz_unit_bytes_ = 0;   // estimate for queued reads
    struct LzResult {
        int32_t  u = -1;
        bool     ok = false, disk = false;
        const void * src = nullptr;
        uint64_t bytes = 0;
        uint64_t role_off[3] = { 0, 0, 0 };
        int64_t  home[3] = { 0, 0, 0 };
    };
    std::mutex                               lz_mu_;
    std::condition_variable                  lz_cv_;
    std::deque<int32_t>                      lz_queue_;
    std::vector<LzResult>                    lz_done_;
    bool                                     lz_stop_ = false;
    std::thread                              lz_thread_;
    struct LzStats {
        uint64_t queued = 0, disk_reads = 0, tier_hits = 0, failed = 0, bytes_read = 0, drops = 0;
        uint64_t blocked = 0, blocked_budget = 0, landed = 0, host_bytes_max = 0;
        std::chrono::steady_clock::time_point t0{};
        bool     started = false;
    } lzs_;
    struct WtStats {
        uint64_t fills = 0, evictions = 0, exhausted = 0, rejected = 0, skipped = 0, empty_used = 0;
        uint64_t claims = 0, handed = 0, exhausted_steps = 0, claims_max = 0;
        uint64_t late_steps = 0, late_exhausted = 0, late_handed = 0, late_claims = 0;   // steps > 64 (warm)
    } wts_;
    // ---- WP_LOCAL_STEP_STATS=1: per decode step counters (host side, no extra syncs) ----
    static constexpr uint64_t kWssWindow = 32;
    struct WssSnap { uint64_t distinct, dv, host_bytes, fills, evictions; };
    struct WssWin {
        uint64_t n = 0, dist = 0, hits = 0, host = 0, fills = 0, evi = 0;
        uint64_t dist_max = 0, hits_max = 0, host_max = 0, fills_max = 0, evi_max = 0;
        uint64_t lmax_sum = 0, lmax_max = 0;   // busiest layer's host reads per step
        double   mb = 0.0, mb_max = 0.0;
    };
    bool                                     wss_on_ = false;
    std::vector<uint32_t>                    wss_host_li_;   // [L] host reads of this step (credit_step)
    WssSnap                                  wss_prev_{ 0, 0, 0, 0, 0 };
    WssWin                                   wss_w_;

    // ---- WP_LOCAL_PF_STAGE=1: lookahead expert prefetch into a reserved staging region (ml8-moe-pf, ggml-cuda-ml8-pf.h).
    // The 2N staging slots come from the pool before the cache claim (same slot size, so role offsets match the cache).
    // The prefetch device program writes only tg/tu/td of the target layer and its own state; never fill, pool, vict, ctl.
    bool                                     pfs_want_ = false;        // requested and every check so far passed
    bool                                     pfs_on_   = false;        // bound; one program is launched per step
    bool                                     pfs_reserve_only_ = false;
    bool                                     pfs_verify_ = false;
    bool                                     pfs_no_publish_ = false;
    int32_t                                  pfs_N_ = 10, pfs_spin_ms_ = 20, pfs_copy_wg_ = 16;
    float                                    pfs_min_p_ = 0.0f;
    std::string                              pfs_router_path_;
    std::vector<int64_t>                     pfs_stage_off_;           // [2N] arena offsets: parity * N + c
    uint64_t                                 pfs_slot_bytes_ = 0;      // capacity of each reserved slot (cache slot size)
    int64_t                                  wt_ro_[3] = { 0, 0, 0 };  // write-through role offsets inside a slot
    volatile uint64_t *                      pfs_armed_ = nullptr;     // host-mapped generation word (0 = disarmed)
    uint64_t                                 pfs_gen_ = 0;
    uint64_t *                               pfs_stats_ = nullptr;     // device u64 [ML8_PF_STATS_N]
    ggml_context *                           pfs_ctx_ = nullptr;
    ggml_backend_buffer_t                    pfs_buf_ = nullptr;
    ggml_tensor *                            pfs_stats_t_ = nullptr;
    ggml_tensor *                            pfs_router_ = nullptr;    // bf16 [L][n_as][n_embd]; slot t = router of table index t
    ggml_backend_event_t                     pfs_ev_ = nullptr;        // compute-stream event after the table upload (reused)
    ggml_backend_t                           pfs_be_ = nullptr;        // compute stream seen at the last step boundary
    uint64_t                                 pfs_safety_ = 0;          // entries restored by the step boundary (must be 0)
    uint64_t                                 pfs_disarms_ = 0;
    uint64_t                                 pfs_launches_ = 0;
    std::atomic<bool>                        pfs_disarm_latch_{ false };  // a build disarmed since the last launch
    bool                                     pfs_bound_ = false;       // ml8_pf_bind succeeded; released only by unbind
    ggml_backend_t                           pfs_bind_be_ = nullptr;   // unbind target when no boundary ran yet
    bool                                     pfs_ref_set_ = false;     // reference expert layout captured in pfs_setup
    uint64_t                                 pfs_ref_bytes_ = 0;       // reference unit (first DT_HOST) blob bytes
    uint64_t                                 pfs_ref_role_off_[3] = { 0, 0, 0 };
    std::vector<std::array<uint64_t, 3>>     pfs_tmo_seen_;            // {gen, layer, which} of ring entries already logged

    static uint16_t pfs_bf16(float f) {
        uint32_t u;
        std::memcpy(&u, &f, sizeof u);
        if ((u & 0x7fffffffu) > 0x7f800000u) {
            return (uint16_t) ((u >> 16) | 0x40u);
        }
        u += 0x7fffu + ((u >> 16) & 1u);   // round to nearest even
        return (uint16_t) (u >> 16);
    }

    void pfs_parse_env() {
        const auto is1 = [](const char * n) {
            const char * v = std::getenv(n);
            return v != nullptr && v[0] == '1' && v[1] == '\0';
        };
        pfs_want_ = is1("WP_LOCAL_PF_STAGE");
        if (!pfs_want_) {
            return;
        }
        if (!wt_knob_) {
            std::fprintf(stderr, "wp_local_provider: WP_LOCAL_PF_STAGE=1 needs WP_LOCAL_DEVTABLE_WRITETHROUGH=1; OFF\n");
            pfs_want_ = false;
            return;
        }
        const char * rp = env_or_null("WP_LOCAL_PREFETCH_ROUTER_GGUF");
        if (rp == nullptr) {
            std::fprintf(stderr, "wp_local_provider: WP_LOCAL_PF_STAGE=1 needs WP_LOCAL_PREFETCH_ROUTER_GGUF; OFF\n");
            pfs_want_ = false;
            return;
        }
        pfs_router_path_  = rp;
        pfs_N_            = (int32_t) std::min<uint64_t>(std::max<uint64_t>(env_u64_or("WP_LOCAL_PF_STAGE_N", 10), 1), 16);
        pfs_min_p_        = env_f32("WP_LOCAL_PF_STAGE_MIN_P", 0.0f);
        pfs_spin_ms_      = (int32_t) std::max<uint64_t>(1, env_u64_or("WP_LOCAL_PF_STAGE_SPIN_MS", 20));
        pfs_copy_wg_      = (int32_t) std::max<uint64_t>(1, env_u64_or("WP_LOCAL_PF_STAGE_COPY_WG", 16));
        pfs_verify_       = is1("WP_LOCAL_PF_STAGE_VERIFY");
        pfs_reserve_only_ = is1("WP_LOCAL_PF_STAGE_RESERVE_ONLY");
        pfs_no_publish_   = is1("WP_LOCAL_PF_STAGE_NO_PUBLISH");
    }

    // Logs why the feature is off and frees what it allocated. Only called before the program is bound.
    void pfs_off(const char * why) {
        std::fprintf(stderr, "wp_local_provider: WP_LOCAL_PF_STAGE=1: %s; OFF\n", why);
        pfs_want_ = false;
        pfs_release();
    }

    // Frees everything the feature allocated. If bound, the program's hooks and descriptors point into that memory, so
    // unbind (drains the pf stream, frees the bind's allocations) comes first. Only shutdown and pfs_off reach here.
    void pfs_release() {
        if (pfs_bound_) {
            ggml_backend_cuda_ml8_pf_unbind(pfs_be_ != nullptr ? pfs_be_ : pfs_bind_be_);
            pfs_bound_ = false;
        }
        pfs_on_ = false;
        if (pfs_armed_ != nullptr) {
            ggml_backend_cuda_host_free_coherent((void *) pfs_armed_);
            pfs_armed_ = nullptr;
        }
        if (pfs_ev_ != nullptr) {
            ggml_backend_event_free(pfs_ev_);
            pfs_ev_ = nullptr;
        }
        if (pfs_buf_ != nullptr) {
            ggml_backend_buffer_free(pfs_buf_);
            pfs_buf_ = nullptr;
        }
        if (pfs_ctx_ != nullptr) {
            ggml_free(pfs_ctx_);
            pfs_ctx_ = nullptr;
        }
        pfs_stats_   = nullptr;
        pfs_stats_t_ = nullptr;
        pfs_router_ = nullptr;
    }

    // Claims the 2N staging slots from the pool, before the cache claim (same capacity: max_bytes). The pool has no
    // give-back for devcache_claim, so a short claim turns the feature off (the slots it did return stay out of the pool).
    void pfs_reserve(uint64_t max_bytes, uint64_t keep) {
        const size_t want = 2 * (size_t) pfs_N_;
        const std::vector<uint64_t> offs = pool_->devcache_claim(want, (size_t) keep, max_bytes);
        if (offs.size() != want) {
            std::fprintf(stderr, "wp_local_provider: WP_LOCAL_PF_STAGE=1: the pool gave %zu of %zu staging slots and has no "
                         "give-back; the %zu given stay out of the cache too; OFF\n", offs.size(), want, offs.size());
            pfs_want_ = false;
            return;
        }
        pfs_stage_off_.assign(offs.size(), 0);
        for (size_t i = 0; i < offs.size(); ++i) {
            pfs_stage_off_[i] = (int64_t) offs[i];
        }
        pfs_slot_bytes_ = max_bytes;
        std::fprintf(stderr, "wp_local_provider: WP_LOCAL_PF_STAGE=1: reserved %zu staging slots of %.2f MB (pool keep %llu) "
                     "before the cache claim\n", want, (double) (want * max_bytes) / 1048576.0, (unsigned long long) keep);
    }

    // Router weights (F32 in the GGUF, [n_embd][n_as] per layer) of table indices 1..L-1 as bf16 at out[t * ne * n_embd].
    // Index 0 stays zero. On failure *why names the problem.
    bool pfs_load_routers(const std::vector<int> & layers, size_t ne, std::vector<uint16_t> & out, size_t & n_embd,
                          const char ** why) {
        gguf_init_params gp{};
        gp.no_alloc = true;
        gp.ctx      = nullptr;
        gguf_context * gc = gguf_init_from_file(pfs_router_path_.c_str(), gp);
        if (gc == nullptr) {
            *why = "cannot read WP_LOCAL_PREFETCH_ROUTER_GGUF";
            return false;
        }
        const int fd = ::open(pfs_router_path_.c_str(), O_RDONLY);
        bool ok = fd >= 0;
        if (!ok) {
            *why = "cannot open WP_LOCAL_PREFETCH_ROUTER_GGUF";
        }
        std::vector<int64_t> tid(layers.size(), -1);
        n_embd = 0;
        for (size_t t = 1; ok && t < layers.size(); ++t) {
            char name[64];
            std::snprintf(name, sizeof name, "blk.%d.ffn_gate_inp.weight", layers[t]);
            const int64_t id = gguf_find_tensor(gc, name);
            if (id < 0 || gguf_get_tensor_type(gc, id) != GGML_TYPE_F32) {
                ok  = false;
                *why = "router tensor missing or not F32";
                break;
            }
            const size_t sz = gguf_get_tensor_size(gc, id);
            if (sz == 0 || sz % (4 * ne) != 0 || (n_embd != 0 && sz / (4 * ne) != n_embd)) {
                ok  = false;
                *why = "router tensor shape does not match the expert count";
                break;
            }
            n_embd = sz / (4 * ne);
            tid[t] = id;
        }
        if (ok) {
            out.assign(layers.size() * ne * n_embd, 0);
            std::vector<float> wf(ne * n_embd);
            const size_t data_off = gguf_get_data_offset(gc);
            const size_t nbytes   = ne * n_embd * sizeof(float);
            for (size_t t = 1; ok && t < layers.size(); ++t) {
                const size_t base = data_off + gguf_get_tensor_offset(gc, tid[t]);
                size_t done = 0;
                while (done < nbytes) {
                    const ssize_t r = ::pread(fd, (char *) wf.data() + done, nbytes - done, (off_t) (base + done));
                    if (r <= 0) {
                        break;
                    }
                    done += (size_t) r;
                }
                if (done != nbytes) {
                    ok  = false;
                    *why = "router weight read failed";
                    break;
                }
                uint16_t * dst = out.data() + t * ne * n_embd;
                for (size_t i = 0; i < wf.size(); ++i) {
                    dst[i] = pfs_bf16(wf[i]);
                }
            }
        }
        if (fd >= 0) {
            ::close(fd);
        }
        gguf_free(gc);
        return ok;
    }

    // Called after init_writethrough. Builds one descriptor per bound layer, loads the routers, binds the program.
    void pfs_setup() {
        if (!pfs_want_) {
            return;
        }
        if (!wt_on_) {
            pfs_off("write-through is not on (the reserved staging slots are lost to the cache)");
            return;
        }
        if (pfs_reserve_only_) {
            std::fprintf(stderr, "wp_local_provider: WP_LOCAL_PF_STAGE_RESERVE_ONLY=1: %zu staging slots reserved, nothing "
                         "bound or armed; cache slots %zu\n", pfs_stage_off_.size(), cslots_.size());
            pfs_want_ = false;
            pfs_release();
            return;
        }
        if (wt_multi_.load()) {
            pfs_off("GGML_CUDA_GRAPH_OPT multi-stream is on");
            return;
        }
        if (ggml_backend_cuda_ml8_pf_bind == nullptr || ggml_backend_cuda_ml8_pf_launch == nullptr ||
            ggml_backend_cuda_ml8_pf_boundary == nullptr || ggml_backend_cuda_ml8_pf_drain == nullptr ||
            ggml_backend_cuda_ml8_pf_timeouts == nullptr || ggml_backend_cuda_ml8_pf_stats == nullptr ||
            ggml_backend_cuda_host_alloc_coherent == nullptr || arena_ == nullptr) {
            pfs_off("the ML8 prefetch op or the arena is missing");
            return;
        }
        const size_t L = dt_layers_.size(), ne = (size_t) dt_ne_, N = (size_t) pfs_N_;
        if (L < 2) {
            pfs_off("fewer than two MoE layers");
            return;
        }
        for (size_t li = 0; li + 1 < L; ++li) {
            if (dt_layers_[li + 1] != dt_layers_[li] + 1) {
                pfs_off("MoE layers are not consecutive");
                return;
            }
        }
        // Role sizes: the blob's roles split it at their offsets (sorted); the last role runs to the blob end.
        size_t u0 = dt_kind_.size();
        for (size_t u = 0; u < dt_kind_.size(); ++u) {
            if (dt_kind_[u] == DT_HOST) {
                u0 = u;
                break;
            }
        }
        if (u0 == dt_kind_.size()) {
            pfs_off("no copyable host experts");
            return;
        }
        // Uniform expert blobs: every host-resident unit must share the reference unit's bytes and role offsets, since
        // the staging slots and the per-role descriptors are sized and placed once for the whole layer set.
        pfs_ref_bytes_ = dt_src_[u0].bytes;
        for (int r = 0; r < 3; ++r) {
            pfs_ref_role_off_[r] = dt_src_[u0].role_off[r];
        }
        pfs_ref_set_ = true;
        for (size_t u = u0 + 1; u < dt_kind_.size(); ++u) {
            if (dt_kind_[u] != DT_HOST) {
                continue;
            }
            const DtSrc & s = dt_src_[u];
            bool same = s.bytes == pfs_ref_bytes_;
            for (int r = 0; r < 3; ++r) {
                same = same && s.role_off[r] == pfs_ref_role_off_[r];
            }
            if (!same) {
                std::fprintf(stderr, "wp_local_provider: WP_LOCAL_PF_STAGE: non-uniform expert blob: unit %zu (layer %d "
                             "expert %zu) bytes %llu role_off [%llu %llu %llu] vs reference unit %zu bytes %llu role_off "
                             "[%llu %llu %llu]\n", u, dt_layers_[u / ne], u % ne, (unsigned long long) s.bytes,
                             (unsigned long long) s.role_off[0], (unsigned long long) s.role_off[1],
                             (unsigned long long) s.role_off[2], u0, (unsigned long long) pfs_ref_bytes_,
                             (unsigned long long) pfs_ref_role_off_[0], (unsigned long long) pfs_ref_role_off_[1],
                             (unsigned long long) pfs_ref_role_off_[2]);
                pfs_off("non-uniform expert blob");
                return;
            }
        }
        int64_t rb[3] = { 0, 0, 0 };
        {
            const DtSrc & s0 = dt_src_[u0];
            int order[3] = { 0, 1, 2 };
            std::sort(order, order + 3, [&s0](int a, int b) { return s0.role_off[a] < s0.role_off[b]; });
            for (int k = 0; k < 3; ++k) {
                const int r = order[k];
                const uint64_t end = k < 2 ? s0.role_off[order[k + 1]] : s0.bytes;
                if (end <= s0.role_off[r] || end > s0.bytes || (int64_t) s0.role_off[r] != wt_ro_[r]) {
                    pfs_off("expert role layout is not a split of the blob");
                    return;
                }
                rb[r] = (int64_t) (end - s0.role_off[r]);
            }
        }
        std::vector<uint16_t> rw;
        size_t n_embd = 0;
        const char * why = "";
        if (!pfs_load_routers(dt_layers_, ne, rw, n_embd, &why)) {
            pfs_off(why);
            return;
        }
        ggml_init_params ip = { ggml_tensor_overhead() * 4 + 1024, nullptr, true };
        pfs_ctx_ = ggml_init(ip);
        if (pfs_ctx_ == nullptr) {
            pfs_off("metadata alloc failed");
            return;
        }
        pfs_router_  = ggml_new_tensor_1d(pfs_ctx_, GGML_TYPE_I8, (int64_t) (L * ne * n_embd * 2));
        pfs_stats_t_ = ggml_new_tensor_1d(pfs_ctx_, GGML_TYPE_I64, ML8_PF_STATS_N);
        pfs_buf_ = ggml_backend_alloc_ctx_tensors_from_buft(
            pfs_ctx_, ggml_backend_dev_buffer_type(ggml_backend_get_device(pool_->backend())));
        if (pfs_buf_ == nullptr) {
            pfs_off("device alloc failed");
            return;
        }
        ggml_backend_tensor_set(pfs_router_, rw.data(), 0, rw.size() * sizeof(uint16_t));
        {
            const std::vector<uint64_t> z(ML8_PF_STATS_N, 0);
            ggml_backend_tensor_set(pfs_stats_t_, z.data(), 0, z.size() * sizeof(uint64_t));
        }
        pfs_stats_ = (uint64_t *) pfs_stats_t_->data;
        pfs_armed_ = (volatile uint64_t *) ggml_backend_cuda_host_alloc_coherent(sizeof(uint64_t));
        if (pfs_armed_ == nullptr) {
            pfs_off("host coherent alloc failed");
            return;
        }
        *pfs_armed_ = 0;

        // One descriptor per bound layer M = dt_layers_[li]. Target fields are M's own; w_next is the router of M+1.
        std::vector<ml8_pf_layer_desc> d(L);
        for (size_t li = 0; li < L; ++li) {
            ml8_pf_layer_desc & D = d[li];
            D = ml8_pf_layer_desc{};
            const std::array<ggml_tensor *, 3> & tt = dt_.at(dt_layers_[li]);
            D.key      = tt[0]->data;
            D.fill     = (const int64_t *) wt_fill_->data + li * ne;
            D.home     = (const int64_t *) wt_home_->data + li * 3 * ne;
            D.tg       = (int64_t *) tt[0]->data;
            D.tu       = (int64_t *) tt[1]->data;
            D.td       = (int64_t *) tt[2]->data;
            for (int r = 0; r < 3; ++r) {
                D.role_off[r]   = wt_ro_[r];
                D.role_bytes[r] = rb[r];
            }
            for (int c = 0; c < ML8_PF_MAX_N; ++c) {
                D.stage_base[c] = -1;
            }
            for (size_t c = 0; c < N; ++c) {
                D.stage_base[c] = pfs_stage_off_[(li % 2) * N + c];
            }
            if (li + 1 < L) {
                D.w_next = (const char *) pfs_router_->data + (li + 1) * ne * n_embd * 2;
            }
            D.arena       = (const uint8_t *) arena_->data;
            D.arena_bytes = (uint64_t) ggml_nbytes(arena_);   // the op's host_arena_bytes (ml8-moe-op.cu)
            D.n_as        = (int32_t) ne;
            D.n_embd      = (int32_t) n_embd;
        }
        ml8_pf_params P = {};
        P.N           = pfs_N_;
        P.MIN_P       = pfs_min_p_;
        P.SPIN_MS     = pfs_spin_ms_;
        P.COPY_WG     = pfs_copy_wg_;
        P.NO_PUBLISH  = pfs_no_publish_ ? 1 : 0;
        if (ggml_backend_cuda_ml8_pf_bind(d.data(), (int) L, pfs_armed_, pfs_stats_, &P) != 0) {
            pfs_off("ggml_backend_cuda_ml8_pf_bind failed");
            return;
        }
        pfs_bound_   = true;
        pfs_bind_be_ = pool_->backend();
        pfs_on_ = true;
        std::fprintf(stderr, "wp_local_provider: WP_LOCAL_PF_STAGE=1: staging prefetch ON: N=%d SPIN_MS=%d COPY_WG=%d "
                     "MIN_P=%.3f NO_PUBLISH=%d stage slots 2N=%zu (%.2f MB) cache slots %zu router %.2f MB\n",
                     (int) pfs_N_, (int) pfs_spin_ms_, (int) pfs_copy_wg_, (double) pfs_min_p_, (int) (pfs_no_publish_ ? 1 : 0),
                     2 * N, (double) (2 * N * pfs_slot_bytes_) / 1048576.0, cslots_.size(),
                     (double) (L * ne * n_embd * 2) / 1048576.0);
    }

    // Step boundary, compute stream synchronized: disarm, restore anything a pub list still holds (counted), verify.
    void pfs_boundary(ggml_backend_t compute) {
        pfs_be_ = compute;
        *pfs_armed_ = 0;
        const int n = ggml_backend_cuda_ml8_pf_boundary(compute);
        if (n > 0) {
            pfs_safety_ += (uint64_t) n;
        }
        if (pfs_verify_) {
            pfs_verify();   // may stop the feature
        }
        if (pfs_on_ && mvs_.steps % 2000 == 0) {
            pfs_stats_print("step");
        }
    }

    // Device tables against the host mirror, for layers the mover has not touched since its last upload.
    void pfs_verify() {
        const size_t L = dt_layers_.size(), ne = (size_t) dt_ne_, per = 3 * ne;
        std::vector<int64_t> dv(L * per);
        ggml_backend_tensor_get(dt_all_, dv.data(), 0, dv.size() * sizeof(int64_t));
        size_t bad = 0;
        for (size_t li = 0; li < L; ++li) {
            if (mv_dirty_[li] != 0) {
                continue;
            }
            for (size_t i = li * per; i < (li + 1) * per; ++i) {
                if (dv[i] != dt_shadow_[i]) {
                    if (bad < 4) {
                        std::fprintf(stderr, "wp_local_provider: WP_LOCAL_PF_STAGE_VERIFY: layer %zu entry %zu device %lld "
                                     "host %lld\n", li, i, (long long) dv[i], (long long) dt_shadow_[i]);
                    }
                    ++bad;
                }
            }
        }
        if (bad != 0) {
            pfs_stop("verify: device tables differ from the host mirror");
        }
    }

    // F2 after setup: a (re)assigned dt_src_[u] must keep the reference layout, or the prefetch stops.
    void pfs_check_src(size_t u) {
        if (!pfs_on_ || !pfs_ref_set_ || u >= dt_src_.size()) {
            return;
        }
        const DtSrc & s = dt_src_[u];
        bool same = s.bytes == pfs_ref_bytes_;
        for (int r = 0; r < 3; ++r) {
            same = same && s.role_off[r] == pfs_ref_role_off_[r];
        }
        if (!same) {
            std::fprintf(stderr, "wp_local_provider: WP_LOCAL_PF_STAGE: unit %zu (layer %d expert %zu) bytes %llu vs "
                         "reference %llu, role_off differ or bytes differ\n", u, dt_layers_[u / (size_t) dt_ne_],
                         u % (size_t) dt_ne_, (unsigned long long) s.bytes, (unsigned long long) pfs_ref_bytes_);
            pfs_stop("non-uniform expert blob");
        }
    }

    // Arms the generation and launches the program after this step's table upload (compute stream order).
    void pfs_launch(ggml_backend_t compute) {
        if (!pfs_on_ || compute == nullptr) {
            return;
        }
        if (pfs_disarm_latch_.exchange(false)) {   // a build disarmed since the last launch: stay disarmed this step
            return;
        }
        if (pfs_ev_ == nullptr) {
            pfs_ev_ = ggml_backend_event_new(ggml_backend_get_device(compute));
            if (pfs_ev_ == nullptr) {
                pfs_stop("no backend event");
                return;
            }
        }
        ggml_backend_event_record(pfs_ev_, compute);
        *pfs_armed_ = ++pfs_gen_;
        ++pfs_launches_;
        ggml_backend_cuda_ml8_pf_launch(compute, (void *) pfs_ev_);
    }

    // Stops the program: disarm, drain and restore (boundary), log the reason and the final stats. Idempotent.
    void pfs_stop(const char * why) {
        if (!pfs_on_) {
            return;
        }
        pfs_on_ = false;
        if (pfs_armed_ != nullptr) {
            *pfs_armed_ = 0;
        }
        if (pfs_be_ != nullptr) {
            const int n = ggml_backend_cuda_ml8_pf_boundary(pfs_be_);
            if (n > 0) {
                pfs_safety_ += (uint64_t) n;
            }
            pfs_stats_print("final");
        }
        std::fprintf(stderr, "wp_local_provider: WP_LOCAL_PF_STAGE off: %s\n", why);
    }

    // One stats line (cumulative since bind) and any spin timeouts not logged before.
    void pfs_stats_print(const char * tag) {
        if (pfs_be_ == nullptr) {
            return;
        }
        uint64_t d[ML8_PF_STATS_N] = {};
        ggml_backend_cuda_ml8_pf_stats(pfs_be_, d);
        const double hpn = d[ML8_PF_STAT_NODES] != 0 ? (double) d[ML8_PF_STAT_HOST_READS] / (double) d[ML8_PF_STAT_NODES] : 0.0;
        const double usp = d[ML8_PF_STAT_PUBLISHED] != 0 ? (double) d[ML8_PF_STAT_USED] / (double) d[ML8_PF_STAT_PUBLISHED] : 0.0;
        std::fprintf(stderr, "wp_local_provider: WP_LOCAL_PF_STAGE %s step %llu: candidates=%llu published=%llu used=%llu "
                     "unused=%llu admitted=%llu aborted=%llu rejected=%llu skip_layers=%llu tmo_begin=%llu tmo_end=%llu "
                     "gate_spins=%llu host_reads=%llu routed=%llu nodes=%llu safety=%llu window_miss=%llu "
                     "host_reads/node=%.3f used/published=%.3f disarms=%llu launches=%llu\n",
                     tag, (unsigned long long) mvs_.steps,
                     (unsigned long long) d[ML8_PF_STAT_CANDIDATES], (unsigned long long) d[ML8_PF_STAT_PUBLISHED],
                     (unsigned long long) d[ML8_PF_STAT_USED], (unsigned long long) d[ML8_PF_STAT_UNUSED],
                     (unsigned long long) d[ML8_PF_STAT_ADMITTED], (unsigned long long) d[ML8_PF_STAT_ABORTED],
                     (unsigned long long) d[ML8_PF_STAT_REJECTED], (unsigned long long) d[ML8_PF_STAT_SKIP_LAYERS],
                     (unsigned long long) d[ML8_PF_STAT_TMO_BEGIN], (unsigned long long) d[ML8_PF_STAT_TMO_END],
                     (unsigned long long) d[ML8_PF_STAT_GATE_SPINS], (unsigned long long) d[ML8_PF_STAT_HOST_READS],
                     (unsigned long long) d[ML8_PF_STAT_ROUTED], (unsigned long long) d[ML8_PF_STAT_NODES],
                     (unsigned long long) pfs_safety_, (unsigned long long) d[ML8_PF_STAT_WINDOW_MISS], hpn, usp,
                     (unsigned long long) pfs_disarms_, (unsigned long long) pfs_launches_);
        ml8_pf_timeout ring[ML8_PF_TIMEOUT_RING] = {};
        const int n = ggml_backend_cuda_ml8_pf_timeouts(pfs_be_, ring);
        std::vector<std::array<uint64_t, 3>> now;
        int n_new = 0;
        int last_new = -1;
        for (int i = 0; i < n && i < ML8_PF_TIMEOUT_RING; ++i) {
            const std::array<uint64_t, 3> key = { ring[i].gen, (uint64_t) (uint32_t) ring[i].layer,
                                                  (uint64_t) (uint32_t) ring[i].which };
            now.push_back(key);
            if (std::find(pfs_tmo_seen_.begin(), pfs_tmo_seen_.end(), key) == pfs_tmo_seen_.end()) {
                ++n_new;
                last_new = i;
            }
        }
        if (n_new > 0) {
            std::fprintf(stderr, "wp_local_provider: WP_LOCAL_PF_STAGE spin timeouts: %d new (last gen=%llu layer=%d which=%s)\n",
                         n_new, (unsigned long long) ring[last_new].gen, (int) ring[last_new].layer,
                         ring[last_new].which == 0 ? "sig_begin" : "sig_end");
        }
        pfs_tmo_seen_ = now;
    }

    // Any pf_disarm(): a build whose local node cannot use prefetch. Store 0 at once; the next launch stays disarmed.
    void pf_disarm() override {
        ++pfs_disarms_;
        pfs_disarm_latch_.store(true, std::memory_order_release);   // latch first: a launch after this stays disarmed
        if (pfs_armed_ != nullptr) {
            *pfs_armed_ = 0;   // volatile host-mapped word, read by the GPU
        }
    }

    void pfs_shutdown() {
        pfs_stop("shutdown");
        pfs_release();
    }

    static float env_f32(const char * name, float def) {
        const char * v = std::getenv(name);
        return (v != nullptr && v[0] != '\0') ? (float) std::atof(v) : def;
    }

    void init_devtable(const std::vector<int> & layers) {
        if (dyn_on_) {
            // A re-pin swap moves pinned pages; the static tables would then point at a reused slot.
            dyn_on_ = false;
            std::fprintf(stderr, "wp_local_provider: WP_LOCAL_DEVTABLE=1: WP_LOCAL_DYN_PIN is OFF (pinned slots must not move)\n");
        }
        const int ne = pool_->n_expert();
        dt_ne_ = ne;
        for (int il : layers) {
            if (has_layer(il)) {
                dt_lidx_[il] = (int) dt_layers_.size();
                dt_layers_.push_back(il);
            }
        }
        if (dt_layers_.empty()) {
            return;
        }
        const size_t L = dt_layers_.size();
        ggml_init_params params = {
            /* .mem_size = */ ggml_tensor_overhead() * (3 * L + 8) + 1024,
            /* .mem_base = */ nullptr,
            /* .no_alloc = */ true,
        };
        dt_ctx_ = ggml_init(params);
        if (dt_ctx_ == nullptr) {
            throw std::runtime_error("WP_LOCAL_DEVTABLE: tensor metadata alloc failed");
        }
        dt_all_ = ggml_new_tensor_1d(dt_ctx_, GGML_TYPE_I64, (int64_t) (L * 3 * (size_t) ne));
        {
            const char * we = std::getenv("WP_LOCAL_DEVTABLE_WRITETHROUGH");
            wt_knob_ = we != nullptr && we[0] == '1' && we[1] == '\0';
        }
        const bool mover_knob = pipe_local_experts::local_mover_knob();
        if (mover_knob && wt_knob_) {
            std::fprintf(stderr, "wp_local_provider: WP_LOCAL_MOVER=1: WP_LOCAL_DEVTABLE_WRITETHROUGH is ignored\n");
            wt_knob_ = false;
        }
        if (wt_knob_) {
            wt_Q_    = (size_t) std::max<uint64_t>(1, env_u64_or("WP_LOCAL_DEVTABLE_WT_LAYER_POOL", 32));
            pfs_parse_env();
            const char * wa = std::getenv("WP_LOCAL_DEVTABLE_WT_ALL");
            wt_all_  = wa != nullptr && wa[0] == '1' && wa[1] == '\0';
            const char * wl = std::getenv("WP_LOCAL_DEVTABLE_WT_PINNED");
            lz_on_   = !wt_all_ && wl != nullptr && wl[0] == '1' && wl[1] == '\0';
            lz_budget_ = parse_bytes_env("WP_LOCAL_DEVTABLE_BACKFILL_BYTES");
            if (lz_budget_ == 0) {
                lz_budget_ = 6ull << 30;
            }
            wt_fill_ = ggml_new_tensor_1d(dt_ctx_, GGML_TYPE_I64, (int64_t) (L * (size_t) ne));
            wt_pool_ = ggml_new_tensor_1d(dt_ctx_, GGML_TYPE_I64, (int64_t) (L * wt_Q_));
            wt_vict_ = ggml_new_tensor_1d(dt_ctx_, GGML_TYPE_I32, (int64_t) (L * wt_Q_));
            wt_ctl_  = ggml_new_tensor_1d(dt_ctx_, GGML_TYPE_I32, (int64_t) (L * (2 + 2 * wt_Q_)));
            wt_home_ = ggml_new_tensor_1d(dt_ctx_, GGML_TYPE_I64, (int64_t) (L * 3 * (size_t) ne));
        }
        for (size_t li = 0; li < L; ++li) {
            std::array<ggml_tensor *, 3> t{};
            for (int r = 0; r < 3; ++r) {
                t[(size_t) r] = ggml_view_1d(dt_ctx_, dt_all_, ne, ((li * 3 + (size_t) r) * (size_t) ne) * sizeof(int64_t));
            }
            dt_[dt_layers_[li]] = t;
        }
        dt_buf_ = ggml_backend_alloc_ctx_tensors_from_buft(
            dt_ctx_, ggml_backend_dev_buffer_type(ggml_backend_get_device(pool_->backend())));
        if (dt_buf_ == nullptr) {
            throw std::runtime_error("WP_LOCAL_DEVTABLE: device table alloc failed");
        }
        ExpertPool::DevtableCounts counts;
        dt_shadow_.assign(L * 3 * (size_t) ne, 0);   // non-owned experts are masked out by the node; never read
        for (size_t li = 0; li < L; ++li) {
            int64_t * b = dt_shadow_.data() + li * 3 * (size_t) ne;
            pool_->devtable_entries(dt_layers_[li], b, b + ne, b + 2 * (size_t) ne, counts, wt_all_);
        }
        dt_home_ = dt_shadow_;
        ggml_backend_tensor_set(dt_all_, dt_shadow_.data(), 0, dt_shadow_.size() * sizeof(int64_t));
        dt_on_ = true;
        std::fprintf(stderr, "wp_local_provider: WP_LOCAL_DEVTABLE=1: %zu layers, %llu experts in pinned VRAM slots, "
                     "%llu read in place from pinned host RAM (%llu read from disk at init); decode nodes with "
                     "n_tokens <= %lld (and decode publishes) use them, no prepare/gate\n",
                     L, (unsigned long long) counts.vram, (unsigned long long) counts.host,
                     (unsigned long long) counts.host_read, (long long) pipe_local_experts::devtable_max_tokens());
        const char * ce = std::getenv("WP_LOCAL_DEVTABLE_CACHE");
        if (wt_knob_) {
            wt_fill_h_.assign(L * (size_t) ne, -2);
            ggml_backend_tensor_set(wt_fill_, wt_fill_h_.data(), 0, wt_fill_h_.size() * sizeof(int64_t));
            wt_ctl_h_.assign(L * (2 + 2 * wt_Q_), 0);
            ggml_backend_tensor_set(wt_ctl_, wt_ctl_h_.data(), 0, wt_ctl_h_.size() * sizeof(int32_t));
            wt_pool_h_.assign(L * wt_Q_, -1);
            ggml_backend_tensor_set(wt_pool_, wt_pool_h_.data(), 0, wt_pool_h_.size() * sizeof(int64_t));
            wt_vict_h_.assign(L * wt_Q_, -1);
            ggml_backend_tensor_set(wt_vict_, wt_vict_h_.data(), 0, wt_vict_h_.size() * sizeof(int32_t));
            wt_hand_.assign(L, {});
            init_mover();   // WRITETHROUGH implies the cache
        } else if (mover_knob || (ce != nullptr && ce[0] == '1' && ce[1] == '\0')) {
            init_mover();
        }
    }

    void init_mover() {
        if (ggml_backend_cuda_wp_copy_tensor_async == nullptr || ggml_backend_cuda_wp_copy_stream_record_event == nullptr ||
            ggml_backend_cuda_wp_event_query == nullptr || ggml_backend_cuda_host_alloc_coherent == nullptr) {
            std::fprintf(stderr, "wp_local_provider: WP_LOCAL_DEVTABLE_CACHE=1 needs the HIP copy-stream hooks; OFF\n");
            return;
        }
        const bool mk = pipe_local_experts::local_mover_knob();
        mv_decay_    = env_f32(mk ? "WP_LOCAL_MOVER_DECAY" : "WP_LOCAL_DEVTABLE_DECAY", 0.95f);
        mv_hyst_     = env_f32(mk ? "WP_LOCAL_MOVER_HYSTERESIS" : "WP_LOCAL_DEVTABLE_HYSTERESIS", 1.25f);
        mv_gain_     = env_f32(mk ? "WP_LOCAL_MOVER_MIN_GAIN" : "WP_LOCAL_DEVTABLE_MIN_GAIN", 1.5f);
        mv_cap_      = env_f32("WP_LOCAL_DEVTABLE_CREDIT_CAP", 512.0f);
        mv_moves_    = (int) env_u64_or(mk ? "WP_LOCAL_MOVER_MAX_SWAPS" : "WP_LOCAL_DEVTABLE_MOVES", 64);
        mv_turnover_ = (size_t) env_u64_or("WP_LOCAL_DEVTABLE_TURNOVER", 3 * (uint64_t) mv_moves_);
        const int    ne = dt_ne_;
        const size_t L  = dt_layers_.size();
        const size_t U  = L * (size_t) ne;
        dt_kind_.assign(U, DT_NONE);
        dt_cslot_.assign(U, -1);
        dt_busy_.assign(U, 0);
        dt_heat_.assign(U, 0.0f);
        dt_src_.assign(U, DtSrc{});
        mv_dirty_.assign(L, 0);
        dt_cnt_.reset(new std::atomic<uint32_t>[U]);
        for (size_t u = 0; u < U; ++u) {
            dt_cnt_[u].store(0, std::memory_order_relaxed);
        }
        uint64_t max_bytes = 0;
        size_t n_movable = 0;
        const uint64_t ab = (uint64_t) pool_->arena_bytes();
        struct PinnedRes { uint64_t off; int32_t u; };
        std::vector<PinnedRes> pinned_res;
        for (size_t li = 0; li < L; ++li) {
            const int il = dt_layers_[li];
            const LayerState & Ls = layer(il);
            for (int e = 0; e < ne; ++e) {
                if (!Ls.owned[(size_t) e]) {
                    continue;
                }
                const size_t u = li * (size_t) ne + (size_t) e;
                DtSrc s;
                int64_t home[3] = { 0, 0, 0 };
                int64_t pinned_off = -1;
                if (pool_->devtable_host_page(il, e, &s.src, &s.bytes, s.role_off, home, &pinned_off)) {
                    dt_kind_[u] = DT_HOST;
                    dt_src_[u]  = s;
                    max_bytes   = std::max(max_bytes, s.bytes);
                    ++n_movable;
                    if (pinned_off >= 0) {
                        // WP_LOCAL_DEVTABLE_WT_ALL: a pinned page with a host copy is an ordinary cache resident of its
                        // own slot (entries already point there); eviction sends it to its host blob.
                        for (int r = 0; r < 3; ++r) {
                            dt_home_[(li * 3 + (size_t) r) * (size_t) ne + (size_t) e] = home[r];
                        }
                        pinned_res.push_back({ (uint64_t) pinned_off, (int32_t) u });
                    }
                } else {
                    // A pinned slot lies inside the arena; a host blob that cannot be copied byte-for-byte does not
                    // (its wrapped offset falls outside [0, arena_bytes)) and stays read in place.
                    const int64_t h = dt_home_[(li * 3) * (size_t) ne + (size_t) e];
                    dt_kind_[u] = (h >= 0 && (uint64_t) h < ab) ? DT_PINNED : DT_HOST_FIXED;
                }
            }
        }
        dt_has_host_.assign(U, 0);
        for (size_t u = 0; u < U; ++u) {
            dt_has_host_[u] = dt_kind_[u] == DT_HOST ? 1 : 0;
        }
        if (lz_on_) {
            // Pinned experts become cache residents of their own slots, evictable once a host copy has been read.
            lz_state_.assign(U, 0);
            for (size_t li = 0; li < L; ++li) {
                const int il = dt_layers_[li];
                for (const wp_expert_pool::OwnedPage & op : pool_->owned_pages(il)) {
                    const size_t u = li * (size_t) ne + (size_t) op.expert;
                    if (op.expert < 0 || op.expert >= ne || dt_kind_[u] != DT_PINNED || op.resident_offset < 0 ||
                        op.device_size != op.size) {
                        continue;
                    }
                    dt_kind_[u] = DT_HOST;
                    DtSrc s;
                    s.bytes = op.size;
                    for (int r = 0; r < 3; ++r) {
                        s.role_off[r] = op.role_off[r];
                    }
                    dt_src_[u] = s;
                    lz_unit_bytes_ = std::max(lz_unit_bytes_, op.size);
                    pinned_res.push_back({ (uint64_t) op.resident_offset, (int32_t) u });
                }
            }
        }
        if (n_movable == 0) {
            std::fprintf(stderr, "wp_local_provider: WP_LOCAL_DEVTABLE_CACHE: no copyable host experts; OFF\n");
            return;
        }
        const uint64_t want = env_u64_or("WP_LOCAL_DEVTABLE_CACHE_SLOTS", UINT64_MAX);
        const uint64_t keep = env_u64_or("WP_LOCAL_DEVTABLE_POOL_KEEP", ring_ ? 0 : 1024);
        if (pfs_want_) {
            pfs_reserve(max_bytes, keep);   // staging slots first: the cache takes what is left
        }
        const std::vector<uint64_t> offs =
            pool_->devcache_claim((size_t) std::min<uint64_t>(want, n_movable), (size_t) keep, max_bytes);
        if (offs.empty()) {
            std::fprintf(stderr, "wp_local_provider: WP_LOCAL_DEVTABLE_CACHE: the pool has no free slots to give "
                         "(WP_LOCAL_DEVTABLE_POOL_KEEP=%llu); OFF\n", (unsigned long long) keep);
            return;
        }
        cslots_.resize(offs.size());
        for (size_t i = 0; i < offs.size(); ++i) {
            cslots_[i].off = offs[i];
            cfree_.push_back((int32_t) (offs.size() - 1 - i));   // pop_back hands out slot 0 first
        }
        for (const PinnedRes & pr : pinned_res) {
            CSlot cs;
            cs.off  = pr.off;
            cs.st   = 2;
            cs.unit = pr.u;
            dt_cslot_[(size_t) pr.u] = (int32_t) cslots_.size();
            cslots_.push_back(cs);
        }
        if (ring_share_knob()) {
            const char * why = nullptr;
            const wp_expert_pool::RingRegion rg = ring_ ? pool_->ring_region() : wp_expert_pool::RingRegion{};
            if (!ring_)                                 why = "WP_LOCAL_EXPERT_RING is off";
            else if (!wt_knob_)                         why = "needs WP_LOCAL_DEVTABLE_WRITETHROUGH=1";
            else if (lz_on_)                            why = "incompatible with WP_LOCAL_DEVTABLE_WT_PINNED";
            else if (ring_lend_knob())                  why = "incompatible with WP_LOCAL_RING_LEND";
            else if (rg.count <= 0)                     why = "no ring region";
            else if (max_bytes > rg.slot_bytes)         why = "expert blob larger than a ring slot";
            if (why != nullptr) {
                std::fprintf(stderr, "wp_local_provider: WP_LOCAL_RING_SHARE=1: %s; OFF\n", why);
            } else {
                rs_lo_ = cslots_.size();
                rs_n_  = (size_t) rg.count;
                for (size_t k = 0; k < rs_n_; ++k) {
                    CSlot cs;
                    cs.off  = rg.first_offset + (uint64_t) k * rg.slot_bytes;
                    cs.st   = 5;      // lent: not on cfree_, not a resident
                    cs.unit = -1;
                    cslots_.push_back(cs);
                }
                ring_share_ = true;
                ring_lent_  = true;
                const char * vv = env_or_null("WP_LOCAL_RING_SHARE_VERIFY");
                ring_share_verify_ = vv != nullptr && std::string(vv) == "1";
                if ((uint64_t) pipe_local_experts::devtable_max_tokens() + 1 < ring_min_tokens_) {
                    std::fprintf(stderr, "wp_local_provider: WP_LOCAL_RING_SHARE=1: WP_LOCAL_DEVTABLE_MAX_TOKENS + 1 < "
                                 "WP_LOCAL_EXPERT_RING_MIN_TOKENS: tokens in the gap take the ids path\n");
                }
                std::fprintf(stderr, "wp_local_provider: WP_LOCAL_RING_SHARE=1: %zu ring slots join the write-through cache "
                             "(lent to the ring until the first step without ring work); %zu cache slots + %zu lendable\n",
                             rs_n_, rs_lo_, rs_n_);
            }
        }
        const size_t stage_bytes = (dt_shadow_.size() + (wt_knob_ ? wt_fill_h_.size() + 2 * wt_pool_h_.size() +
                                                                    wt_ctl_h_.size() + dt_home_.size() + 8 : 0)) *
                                   sizeof(int64_t);
        for (int i = 0; i < 2; ++i) {
            mv_stage_[i] = static_cast<int64_t *>(ggml_backend_cuda_host_alloc_coherent(stage_bytes));
            if (mv_stage_[i] == nullptr) {
                throw std::runtime_error("WP_LOCAL_DEVTABLE_CACHE: staging alloc failed");
            }
        }
        if (wt_knob_) {
            init_writethrough();
            pfs_setup();
        }
        if (!wt_on_) {
            ring_share_ = false;   // WP_LOCAL_RING_SHARE: no write-through, the ring keeps its slots (st 5, unused)
        }
        mv_on_.store(true, std::memory_order_release);
        std::fprintf(stderr, "wp_local_provider: WP_LOCAL_DEVTABLE_CACHE=1: %zu cache slots (pool keeps %llu), %zu movable "
                     "experts; decay %.3f hysteresis %.2f min-gain %.2f credit-cap %.0f moves/step %d turnover %zu\n",
                     cslots_.size(), (unsigned long long) keep, n_movable, (double) mv_decay_, (double) mv_hyst_,
                     (double) mv_gain_, (double) mv_cap_, mv_moves_, mv_turnover_);
    }

    void init_writethrough() {
        if (ggml_backend_cuda_wp_wt_bind == nullptr) {
            std::fprintf(stderr, "wp_local_provider: WP_LOCAL_DEVTABLE_WRITETHROUGH=1 needs the HIP ML8 op; LFU mover instead\n");
            return;
        }
        // The kernel stores each fill at base + role offset with one offset per role for the whole layer set.
        const size_t ne = (size_t) dt_ne_;
        int64_t ro[3] = { -1, -1, -1 };
        for (size_t u = 0; u < dt_kind_.size(); ++u) {
            if (dt_kind_[u] != DT_HOST) {
                continue;
            }
            for (int r = 0; r < 3; ++r) {
                const int64_t v = (int64_t) dt_src_[u].role_off[r];
                if (ro[r] < 0) {
                    ro[r] = v;
                } else if (ro[r] != v) {
                    std::fprintf(stderr, "wp_local_provider: WP_LOCAL_DEVTABLE_WRITETHROUGH: role offsets differ between "
                                 "experts; LFU mover instead\n");
                    return;
                }
            }
        }
        if (ro[0] < 0) {
            return;
        }
        for (int r = 0; r < 3; ++r) {
            wt_ro_[r] = ro[r];
        }
        ggml_backend_tensor_set(wt_home_, dt_home_.data(), 0, dt_home_.size() * sizeof(int64_t));
        const size_t W = 2 + 2 * wt_Q_;
        for (size_t li = 0; li < dt_layers_.size(); ++li) {
            const int il = dt_layers_[li];
            const std::array<ggml_tensor *, 3> & t = dt_.at(il);
            ggml_backend_cuda_wp_wt_bind(t[0]->data, (int64_t *) wt_fill_->data + li * ne,
                                         (const int64_t *) wt_pool_->data + li * wt_Q_,
                                         (const int32_t *) wt_vict_->data + li * wt_Q_,
                                         (int32_t *) wt_ctl_->data + li * W,
                                         (const int64_t *) wt_home_->data + li * 3 * ne,
                                         (int64_t *) t[0]->data, (int64_t *) t[1]->data, (int64_t *) t[2]->data, ro);
        }
        wt_stamp_.assign(dt_kind_.size(), 0);
        {
            const char * go = std::getenv("GGML_CUDA_GRAPH_OPT");
            wt_multi_.store(go != nullptr && go[0] != '\0' && std::strcmp(go, "0") != 0);
        }
        wt_home_dirty_.assign(dt_layers_.size(), 0);
        if (lz_on_) {
            if (lz_unit_bytes_ == 0) {
                lz_unit_bytes_ = 3u << 20;
            }
            lz_thread_ = std::thread([this] { lz_main(); });
            std::fprintf(stderr, "wp_local_provider: WP_LOCAL_DEVTABLE_WT_PINNED=1: pinned experts evictable once a "
                         "background read has put a host copy in RAM (backfill budget %.2f GiB)\n",
                         (double) lz_budget_ / (double) (1ull << 30));
        }
        {
            const char * ss = std::getenv("WP_LOCAL_STEP_STATS");
            wss_on_ = ss != nullptr && std::strcmp(ss, "1") == 0;
            wss_host_li_.assign(dt_layers_.size(), 0);
        }
        wt_on_ = true;
        std::fprintf(stderr, "wp_local_provider: WP_LOCAL_DEVTABLE_WRITETHROUGH=1: misses fill a VRAM slot from the "
                     "kernel's own host reads; per-layer LRU victims (%zu entries/layer/step) over %zu slots%s\n", wt_Q_,
                     cslots_.size(), wt_all_ ? " (pinned experts evictable: WP_LOCAL_DEVTABLE_WT_ALL)" : "");
    }

    // WP_LOCAL_DEVTABLE_WT_PINNED background reader: host copies of pinned-origin experts (NVMe -> host tier when the
    // tier lacks them). Never touches the device or a table; results are applied at the next step boundary.
    void lz_main() {
        std::unique_lock<std::mutex> lk(lz_mu_);
        while (!lz_stop_) {
            lz_cv_.wait(lk, [this] { return lz_stop_ || !lz_queue_.empty(); });
            if (lz_stop_) {
                break;
            }
            const int32_t u = lz_queue_.front();
            lz_queue_.pop_front();
            lk.unlock();
            LzResult r;
            r.u = u;
            const size_t ne = (size_t) dt_ne_;
            const int il = dt_layers_[(size_t) u / ne];
            const int e  = (int) ((size_t) u % ne);
            try {
                r.ok = pool_->devtable_backfill(il, e, &r.src, &r.bytes, r.role_off, r.home, &r.disk, 2000);
            } catch (const std::exception &) {
                r.ok = false;
            }
            lk.lock();
            lz_done_.push_back(r);
        }
    }
    void lz_stop() {
        if (!lz_thread_.joinable()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(lz_mu_);
            lz_stop_ = true;
        }
        lz_cv_.notify_all();
        lz_thread_.join();
    }
    // Step boundary, graph thread: land finished reads, then keep held + in-flight copies within the budget by dropping
    // copies of experts that are VRAM-resident right now (hottest first; they are re-read when they turn cold again).
    void lz_boundary() {
        if (!lz_on_) {
            return;
        }
        if (!lzs_.started) {
            lzs_.started = true;
            lzs_.t0 = std::chrono::steady_clock::now();
        }
        std::vector<LzResult> done;
        {
            std::lock_guard<std::mutex> lk(lz_mu_);
            done.swap(lz_done_);
        }
        const size_t ne = (size_t) dt_ne_;
        for (const LzResult & r : done) {
            const size_t u = (size_t) r.u;
            lz_inflight_ -= std::min(lz_inflight_, lz_unit_bytes_);
            if (!r.ok) {
                lz_state_[u] = 0;
                ++lzs_.failed;
                continue;
            }
            const size_t li = u / ne, e = u % ne;
            dt_has_host_[u] = 1;
            lz_state_[u]    = 2;
            dt_src_[u].src   = r.src;
            dt_src_[u].bytes = r.bytes;
            for (int k = 0; k < 3; ++k) {
                dt_src_[u].role_off[k] = r.role_off[k];
                dt_home_[(li * 3 + (size_t) k) * ne + e] = r.home[k];
            }
            pfs_check_src(u);   // WP_LOCAL_DEVTABLE_WT_PINNED backfill: new bytes/role_off must match the reference
            wt_home_dirty_[li] = 1;
            lz_held_bytes_ += r.bytes;
            ++lzs_.landed;
            if (r.disk) {
                ++lzs_.disk_reads;
                lzs_.bytes_read += r.bytes;
            } else {
                ++lzs_.tier_hits;
            }
        }
        if (lz_held_bytes_ + lz_inflight_ > lz_budget_) {
            struct D { uint64_t t; size_t u; };
            std::vector<D> cand;
            for (size_t u = 0; u < lz_state_.size(); ++u) {
                if (lz_state_[u] == 2 && dt_cslot_[u] >= 0) {
                    cand.push_back({ wt_stamp_.empty() ? 0 : wt_stamp_[u], u });
                }
            }
            std::sort(cand.begin(), cand.end(), [](const D & a, const D & b) { return a.t != b.t ? a.t > b.t : a.u < b.u; });
            for (const D & d : cand) {
                if (lz_held_bytes_ + lz_inflight_ <= lz_budget_) {
                    break;
                }
                pool_->devtable_release_host(dt_layers_[d.u / ne], (int) (d.u % ne));
                dt_has_host_[d.u] = 0;
                lz_state_[d.u]    = 0;
                lz_held_bytes_   -= std::min(lz_held_bytes_, dt_src_[d.u].bytes);
                dt_src_[d.u].src  = nullptr;
                ++lzs_.drops;
            }
        }
        lzs_.host_bytes_max = std::max(lzs_.host_bytes_max, pool_->host_tier_resident_bytes());
    }
    // A cold resident without a host copy: queue its background read if the budget allows. Graph thread.
    void lz_request(size_t u) {
        if (lz_state_[u] != 0) {
            return;
        }
        if (lz_held_bytes_ + lz_inflight_ + lz_unit_bytes_ > lz_budget_) {
            ++lzs_.blocked_budget;
            return;
        }
        lz_state_[u] = 1;
        lz_inflight_ += lz_unit_bytes_;
        ++lzs_.queued;
        {
            std::lock_guard<std::mutex> lk(lz_mu_);
            lz_queue_.push_back((int32_t) u);
        }
        lz_cv_.notify_one();
    }

    // Histogram credit (heat, LRU stamps, hit statistics). Graph thread.
    void credit_step(bool ring_step) {
        const size_t ne = (size_t) dt_ne_;
        const size_t L  = dt_layers_.size();
        thread_local std::vector<uint32_t> cnt;
        cnt.resize(ne);
        for (size_t li = 0; li < L; ++li) {
            uint64_t total = 0;
            const size_t u0 = li * ne;
            for (size_t e = 0; e < ne; ++e) {
                cnt[e] = dt_cnt_[u0 + e].exchange(0, std::memory_order_relaxed);
                total += cnt[e];
            }
            const float w = (mv_cap_ > 0.0f && (float) total > mv_cap_) ? mv_cap_ / (float) total : 1.0f;
            for (size_t e = 0; e < ne; ++e) {
                const size_t u = u0 + e;
                const uint8_t k = dt_kind_[u];
                if (k == DT_NONE) {
                    continue;
                }
                if (cnt[e] != 0) {
                    // Placement this step's kernels read (published entries; a fill or promotion in flight is host).
                    mvs_.routed += cnt[e];
                    ++mvs_.distinct;
                    if (k == DT_PINNED) {
                        mvs_.routed_pinned += cnt[e];
                        ++mvs_.distinct_pinned;
                    } else if (dt_cslot_[u] >= 0) {
                        mvs_.routed_cache += cnt[e];
                        ++mvs_.distinct_cache;
                    } else {
                        mvs_.host_bytes += dt_src_[u].bytes;
                        if (wss_on_) {
                            ++wss_host_li_[li];
                        }
                    }
                    if (!wt_stamp_.empty() && !ring_step) {   // a ring (prefill) step does not flatten the LRU order
                        wt_stamp_[u] = mvs_.steps;
                    }
                }
                if (k == DT_HOST) {
                    dt_heat_[u] = dt_heat_[u] * mv_decay_ + (float) cnt[e] * w;
                }
            }
        }
    }

    // One table/fill/pool upload on the compute stream from the staging buffer, then the quarantine fence.
    void upload_step(ggml_backend_t compute, MvBatch & fence, bool wt) {
        const size_t ne = (size_t) dt_ne_;
        const size_t L  = dt_layers_.size();
        size_t lo = L, hi = 0;
        for (size_t li = 0; li < L; ++li) {
            if (mv_dirty_[li]) {
                lo = std::min(lo, li);
                hi = li + 1;
                mv_dirty_[li] = 0;
            }
        }
        if (lo < hi || wt) {
            const int si = mv_stage_i_;
            mv_stage_i_ ^= 1;
            if (mv_stage_ev_[si] != nullptr) {
                ggml_backend_event_synchronize(mv_stage_ev_[si]);   // the write that last used this buffer
            } else {
                mv_stage_ev_[si] = copy_event_acquire();
            }
            int64_t * st = mv_stage_[si];
            ggml_backend_t wr = table_writer(compute);   // expert-device writes: compute, or the expert device's backend
            if (lo < hi) {
                const size_t off   = lo * 3 * ne;
                const size_t count = (hi - lo) * 3 * ne;
                std::memcpy(st + off, dt_shadow_.data() + off, count * sizeof(int64_t));
                ggml_backend_tensor_set_async(wr, dt_all_, st + off, off * sizeof(int64_t), count * sizeof(int64_t));
            }
            if (wt) {
                int64_t * f = st + dt_shadow_.size();
                std::memcpy(f, wt_fill_h_.data(), wt_fill_h_.size() * sizeof(int64_t));
                ggml_backend_tensor_set_async(wr, wt_fill_, f, 0, wt_fill_h_.size() * sizeof(int64_t));
                int64_t * pool = f + wt_fill_h_.size();
                std::memcpy(pool, wt_pool_h_.data(), wt_pool_h_.size() * sizeof(int64_t));
                ggml_backend_tensor_set_async(wr, wt_pool_, pool, 0, wt_pool_h_.size() * sizeof(int64_t));
                int32_t * vict = (int32_t *) (pool + wt_pool_h_.size());
                std::memcpy(vict, wt_vict_h_.data(), wt_vict_h_.size() * sizeof(int32_t));
                ggml_backend_tensor_set_async(wr, wt_vict_, vict, 0, wt_vict_h_.size() * sizeof(int32_t));
                int32_t * ctl = vict + wt_vict_h_.size() + 2;
                std::memcpy(ctl, wt_ctl_h_.data(), wt_ctl_h_.size() * sizeof(int32_t));
                ggml_backend_tensor_set_async(wr, wt_ctl_, ctl, 0, wt_ctl_h_.size() * sizeof(int32_t));
                // WP_LOCAL_DEVTABLE_WT_PINNED: home entries of backfilled pinned-origin experts (before any claim reads them).
                size_t hlo = L, hhi = 0;
                for (size_t li = 0; li < wt_home_dirty_.size(); ++li) {
                    if (wt_home_dirty_[li]) {
                        hlo = std::min(hlo, li);
                        hhi = li + 1;
                        wt_home_dirty_[li] = 0;
                    }
                }
                if (hlo < hhi) {
                    int64_t * hm = (int64_t *) (ctl + wt_ctl_h_.size() + 2);
                    const size_t off = hlo * 3 * ne, cnt = (hhi - hlo) * 3 * ne;
                    std::memcpy(hm + off, dt_home_.data() + off, cnt * sizeof(int64_t));
                    ggml_backend_tensor_set_async(wr, wt_home_, hm + off, off * sizeof(int64_t), cnt * sizeof(int64_t));
                }
            }
            order_compute_after(wr, compute);
            ggml_backend_event_record(mv_stage_ev_[si], compute);
            ++mvs_.uploads;
        }
        if (!fence.slots.empty()) {
            fence.ev = copy_event_acquire();
            ggml_backend_event_record(fence.ev, compute);   // after the table write: later kernels read the host blob
            mv_fences_.push_back(std::move(fence));
        }
    }

    // WP_LOCAL_DEVTABLE_WRITETHROUGH step. The compute stream is synchronized first (free under WP_ASYNC_ISSUE_DECODE,
    // whose end_decode already did it): every claim, victim retirement and fill of this step has landed.
    // mover_step_wt step 2, also run by ring_share_lend: adopt this step's device claims into the host mirror.
    void wt_reconcile() {
        const size_t ne = (size_t) dt_ne_;
        const size_t L  = dt_layers_.size();
        const size_t W  = 2 + 2 * wt_Q_;
        // 2. This step's claims: entry i of layer li went to expert ctl[2 + 2i] (-1 = skipped) and retired victim ctl[3 + 2i].
        ggml_backend_tensor_get(wt_ctl_, wt_ctl_h_.data(), 0, wt_ctl_h_.size() * sizeof(int32_t));
        for (size_t li = 0; li < L; ++li) {
            std::vector<WtHand> & hand = wt_hand_[li];
            const int32_t * c = wt_ctl_h_.data() + li * W;
            const uint64_t claims = (uint64_t) std::max(c[1], 0);
            const size_t   used   = std::min(hand.size(), (size_t) claims);
            wts_.claims += claims;
            wts_.handed += hand.size();
            wts_.claims_max = std::max(wts_.claims_max, claims);
            if (claims > hand.size()) {
                const uint64_t over = claims - hand.size();
                wts_.exhausted += over;
                ++wts_.exhausted_steps;
                if (mvs_.steps > 64) {
                    wts_.late_exhausted += over;
                }
            }
            if (mvs_.steps > 64) {
                wts_.late_handed += hand.size();
                wts_.late_claims += claims;
            }
            for (size_t i = 0; i < hand.size(); ++i) {
                const WtHand & h = hand[i];
                CSlot & cs = cslots_[(size_t) h.si];
                const int32_t ce = i < used ? c[2 + 2 * i] : -1;
                if (ce < 0) {
                    if (i < used) {
                        ++wts_.skipped;
                    }
                    if (h.victim < 0) {   // an unused empty slot goes back to the free list; a kept victim stays
                        cs.st   = 0;
                        cs.unit = -1;
                        cfree_.push_back(h.si);
                    }
                    continue;
                }
                if (h.victim >= 0) {      // the claim pointed the victim at its host blob on the device; mirror it
                    dt_cslot_[(size_t) h.victim] = -1;
                    dt_set_home((size_t) h.victim);
                    ++wts_.evictions;
                } else {
                    ++wts_.empty_used;
                }
                const size_t u = li * ne + (size_t) ce;
                if ((size_t) ce < ne && dt_kind_[u] == DT_HOST && dt_cslot_[u] < 0) {
                    cs.st   = 2;
                    cs.unit = (int32_t) u;
                    dt_cslot_[u] = h.si;
                    dt_set_slot(u, cs.off);
                    wt_stamp_[u] = mvs_.steps;
                    ++wts_.fills;
                } else {
                    ++wts_.rejected;   // cannot happen: the fill table marks those -2; keep the slot empty
                    cs.st   = 0;
                    cs.unit = -1;
                    cfree_.push_back(h.si);
                }
            }
            hand.clear();
        }
    }

    // mover_step_wt steps 3-4 and the table upload, also run by ring_share_lend.
    void wt_plan_and_upload(ggml_backend_t compute) {
        const size_t ne = (size_t) dt_ne_;
        const size_t L  = dt_layers_.size();
        const size_t W  = 2 + 2 * wt_Q_;
        // 3. Next step's pools: empty slots first (any layer may take them), then the layer's least recently used
        //    residents. Victims stay resident and readable until a claim actually retires them. A resident without a
        //    host copy (pinned origin, WP_LOCAL_DEVTABLE_WT_PINNED) cannot leave yet: its read is queued instead.
        thread_local std::vector<std::vector<std::pair<uint64_t, int32_t>>> res;
        res.resize(L);
        for (auto & v : res) {
            v.clear();
        }
        const bool victims = !wt_multi_.load(std::memory_order_relaxed);
        if (victims) {
            for (size_t si = 0; si < cslots_.size(); ++si) {
                if (cslots_[si].st == 2) {
                    const size_t u = (size_t) cslots_[si].unit;
                    res[u / ne].push_back({ wt_stamp_[u], (int32_t) si });
                }
            }
        }
        for (size_t li = 0; li < L; ++li) {
            std::vector<WtHand> & hand = wt_hand_[li];
            while (hand.size() < wt_Q_ && !cfree_.empty()) {
                const int32_t si = cfree_.back();
                cfree_.pop_back();
                cslots_[(size_t) si].st = 4;   // handed out empty
                hand.push_back({ si, -1 });
            }
            std::vector<std::pair<uint64_t, int32_t>> & r = res[li];
            const size_t want = wt_Q_ - hand.size();
            // Look a little past the victims needed so cold copy-less residents get their reads queued early.
            const size_t scan = std::min(r.size(), lz_on_ ? 4 * want + 8 : want);
            if (scan > 0) {
                std::partial_sort(r.begin(), r.begin() + (std::ptrdiff_t) scan, r.end());
                for (size_t k = 0; k < scan; ++k) {
                    const int32_t si = r[k].second;
                    const size_t  u  = (size_t) cslots_[(size_t) si].unit;
                    if (!dt_has_host_[u]) {
                        lz_request(u);
                        if (hand.size() < wt_Q_) {
                            ++lzs_.blocked;
                        }
                        continue;
                    }
                    if (hand.size() < wt_Q_) {
                        hand.push_back({ si, (int32_t) u });   // victim as unit (li * ne + expert)
                    }
                }
            }
            int32_t * c = wt_ctl_h_.data() + li * W;
            c[0] = (int32_t) hand.size();
            c[1] = 0;
            for (size_t i = 0; i < wt_Q_; ++i) {
                wt_pool_h_[li * wt_Q_ + i] = i < hand.size() ? (int64_t) cslots_[(size_t) hand[i].si].off : -1;
                wt_vict_h_[li * wt_Q_ + i] =
                    (i < hand.size() && hand[i].victim >= 0) ? (int32_t) ((size_t) hand[i].victim % ne) : -1;
            }
        }
        // 4. Fill table: -1 for host experts that may fill, -2 for everything else.
        for (size_t u = 0; u < wt_fill_h_.size(); ++u) {
            wt_fill_h_[u] = (dt_kind_[u] == DT_HOST && dt_cslot_[u] < 0) ? -1 : -2;
        }
        MvBatch none;
        upload_step(compute, none, true);
    }

    void mover_step_wt(ggml_backend_t compute) {
        ggml_backend_synchronize(compute);
        ++mvs_.steps;
        if (pfs_on_) {
            pfs_boundary(compute);   // before any table write of this step: nothing stays staged
        }
        // 1. Hit statistics and LRU stamps against the placement this step's kernels started from (before publishing).
        credit_step(ring_used_);
        wt_reconcile();
        if (mvs_.steps > 64) {
            ++wts_.late_steps;
        }
        if (wss_on_) {
            wss_record();
        }
        // WP_LOCAL_DEVTABLE_WT_PINNED: land background reads, keep the backfill copies within budget.
        lz_boundary();
        if (ring_share_) {                       // WP_LOCAL_RING_SHARE: give the slots back when no ring work ran
            if (ring_lent_ && !ring_used_ && ring_share_may_return()) {
                ring_share_return();
            }
            ring_used_ = false;
        }
        wt_plan_and_upload(compute);
        if (ring_share_verify_ && ring_lent_) {
            ring_share_verify();   // before the pf launch: the program is disarmed here
        }
        pfs_launch(compute);   // ordered after this step's table upload on the compute stream
    }

    // WP_LOCAL_RING_SHARE: may the lent ring slots go back to the cache? Graph thread, compute already synced.
    // Never while the ring can still touch them.
    bool ring_share_may_return() {
        std::lock_guard<std::mutex> lk(mu_);   // ring_gen_/pending_ are guarded by mu_ (step_boundary does the same)
        return pending_.empty() && ring_idle() && *ring_->fail_latch() == 0 && !ring_->failed();
    }
    void ring_share_return() {
        size_t n = 0;
        for (size_t k = 0; k < rs_n_; ++k) {
            CSlot & cs = cslots_[rs_lo_ + k];
            cs.st   = 0;
            cs.unit = -1;
            cfree_.push_back((int32_t) (rs_lo_ + k));
            ++n;
        }
        ring_lent_ = false;
        ++rs_returns_;
        std::fprintf(stderr, "wp_local_provider: RING_SHARE return #%llu step=%llu: %zu ring slots -> cache free pool "
                     "(cache %zu slots, free %zu)\n", (unsigned long long) rs_returns_, (unsigned long long) mvs_.steps,
                     n, cslots_.size() - rs_n_, cfree_.size());
    }
    // ring_commit(), mu_ held, graph thread, ring work pending. Idempotent while lent.
    void ring_share_lend() {
        if (!ring_share_) {
            return;
        }
        ring_used_ = true;   // keeps the slots lent through the next devtable_step
        if (ring_lent_) {
            return;
        }
        if (pipe_local_experts::multi_context_seen() || mv_compute_ == nullptr || !mv_on_.load()) {
            pending_.clear();   // as the other ring_commit throw paths: no ring work is left pending
            throw std::runtime_error("WP_LOCAL_RING_SHARE: ring commit while the cache owns the ring slots and the cache "
                                     "cannot be fenced (several contexts or no step boundary); run one context");
        }
        const auto t0 = std::chrono::steady_clock::now();
        ggml_backend_t c = mv_compute_;
        if (pfs_armed_ != nullptr) {
            *pfs_armed_ = 0;
        }
        ggml_backend_synchronize(c);
        if (pfs_on_) {
            pfs_boundary(c);   // restore BEFORE touching the shadow
        }
        wt_reconcile();
        size_t evicted = 0, empty = 0;
        for (size_t k = 0; k < rs_n_; ++k) {
            CSlot & cs = cslots_[rs_lo_ + k];
            if (cs.st == 2) {   // resident: point it back to its host blob
                const size_t u = (size_t) cs.unit;
                dt_cslot_[u] = -1;
                dt_set_home(u);   // shadow := home, mv_dirty_[li] = 1
                ++evicted;
            } else {
                ++empty;          // st 0 (free). st 4 cannot remain after wt_reconcile().
            }
            cs.st   = 5;
            cs.unit = -1;
        }
        cfree_.erase(std::remove_if(cfree_.begin(), cfree_.end(),
                     [&](int32_t si) { return (size_t) si >= rs_lo_ && (size_t) si < rs_lo_ + rs_n_; }), cfree_.end());
        ring_lent_ = true;
        wt_plan_and_upload(c);   // pools/vict/ctl/fill rebuilt without the range, uploaded (stream ordered)
        if (ring_share_verify_) {
            ring_share_verify();
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ++rs_lends_;
        rs_evicted_ += evicted;
        rs_lend_ms_ += ms;
        std::fprintf(stderr, "wp_local_provider: RING_SHARE lend #%llu step=%llu: evicted %zu residents, %zu empty/free, "
                     "cache now %zu slots (free %zu), %.2f ms\n", (unsigned long long) rs_lends_,
                     (unsigned long long) mvs_.steps, evicted, empty, cslots_.size() - rs_n_, cfree_.size(), ms);
    }
    // WP_LOCAL_RING_SHARE_VERIFY=1: while lent, the device tables, fill, pool and victim tables equal the host mirror,
    // and nothing points into the lent range. A mismatch aborts (correctness gate, not a soft-off).
    void ring_share_verify() {
        ggml_backend_synchronize(mv_compute_);
        const size_t L = dt_layers_.size(), ne = (size_t) dt_ne_;
        const long long lo = (long long) cslots_[rs_lo_].off;
        const long long hi = (long long) (cslots_[rs_lo_ + rs_n_ - 1].off + pool_->ring_region().slot_bytes);
        size_t bad = 0;
        auto report = [&bad](const char * what, size_t i, long long dev, long long host) {
            if (bad < 4) {
                std::fprintf(stderr, "wp_local_provider: WP_LOCAL_RING_SHARE_VERIFY: %s at %zu: device %lld host %lld\n",
                             what, i, dev, host);
            }
            ++bad;
        };
        std::vector<int64_t> dv(L * 3 * ne);
        ggml_backend_tensor_get(dt_all_, dv.data(), 0, dv.size() * sizeof(int64_t));
        for (size_t i = 0; i < dv.size(); ++i) {
            if (dv[i] != dt_shadow_[i]) {
                report("table != host mirror", i, (long long) dv[i], (long long) dt_shadow_[i]);
            }
            if (dv[i] >= lo && dv[i] < hi) {
                report("table entry in lent range", i, (long long) dv[i], lo);
            }
        }
        std::vector<int64_t> fv(wt_fill_h_.size());
        ggml_backend_tensor_get(wt_fill_, fv.data(), 0, fv.size() * sizeof(int64_t));
        for (size_t i = 0; i < fv.size(); ++i) {
            if (fv[i] != wt_fill_h_[i]) {
                report("fill != host mirror", i, (long long) fv[i], (long long) wt_fill_h_[i]);
            }
        }
        std::vector<int64_t> pv(wt_pool_h_.size());
        ggml_backend_tensor_get(wt_pool_, pv.data(), 0, pv.size() * sizeof(int64_t));
        for (size_t i = 0; i < pv.size(); ++i) {
            if (pv[i] != wt_pool_h_[i]) {
                report("pool != host mirror", i, (long long) pv[i], (long long) wt_pool_h_[i]);
            }
            if (pv[i] >= lo && pv[i] < hi) {
                report("pool slot in lent range", i, (long long) pv[i], lo);
            }
        }
        for (size_t k = 0; k < rs_n_; ++k) {
            if (cslots_[rs_lo_ + k].st != 5) {
                report("lent slot not owned by ring", k, (long long) cslots_[rs_lo_ + k].st, 5);
            }
        }
        for (size_t u = 0; u < dt_cslot_.size(); ++u) {
            const int32_t s = dt_cslot_[u];
            if (s >= 0 && (size_t) s >= rs_lo_ && (size_t) s < rs_lo_ + rs_n_) {
                report("unit resident in lent range", u, (long long) s, -1);
            }
        }
        if (bad != 0) {
            std::fprintf(stderr, "wp_local_provider: WP_LOCAL_RING_SHARE_VERIFY: %zu mismatches; aborting\n", bad);
            std::abort();
        }
    }

    // WP_LOCAL_STEP_STATS: one window record per decode step. Deltas of the credit_step / wt_ctl_ counters; logs
    // every kWssWindow steps (mean and max per step, per-layer host reads).
    void wss_record() {
        const uint64_t dv   = mvs_.distinct_pinned + mvs_.distinct_cache;
        const uint64_t dist = mvs_.distinct - wss_prev_.distinct;
        const uint64_t hits = dv - wss_prev_.dv;
        const uint64_t host = dist - hits;
        const uint64_t fill = wts_.fills - wss_prev_.fills;
        const uint64_t evi  = wts_.evictions - wss_prev_.evictions;
        const double   mb   = (double) (mvs_.host_bytes - wss_prev_.host_bytes) / 1e6;
        wss_prev_ = { mvs_.distinct, dv, mvs_.host_bytes, wts_.fills, wts_.evictions };
        uint64_t lmax = 0;
        for (uint32_t & c : wss_host_li_) {
            lmax = std::max<uint64_t>(lmax, c);
            c = 0;
        }
        WssWin & w = wss_w_;
        ++w.n;
        w.dist += dist;
        w.hits += hits;
        w.host += host;
        w.fills += fill;
        w.evi += evi;
        w.mb += mb;
        w.dist_max  = std::max(w.dist_max, dist);
        w.hits_max  = std::max(w.hits_max, hits);
        w.host_max  = std::max(w.host_max, host);
        w.fills_max = std::max(w.fills_max, fill);
        w.evi_max   = std::max(w.evi_max, evi);
        w.mb_max    = std::max(w.mb_max, mb);
        w.lmax_sum += lmax;
        w.lmax_max  = std::max(w.lmax_max, lmax);
        if (w.n < kWssWindow) {
            return;
        }
        const double n  = (double) w.n;
        const double nl = n * (double) wss_host_li_.size();
        std::fprintf(stderr, "wp_local_step_stats: steps=%llu distinct local experts/step mean %.1f max %llu | "
                     "vram hits mean %.1f max %llu (pinned+cache) | host reads mean %.1f max %llu | host MB/step "
                     "mean %.2f max %.2f | hit rate %.1f%% | fills mean %.1f max %llu | evictions mean %.1f max %llu\n",
                     (unsigned long long) mvs_.steps, (double) w.dist / n, (unsigned long long) w.dist_max,
                     (double) w.hits / n, (unsigned long long) w.hits_max, (double) w.host / n,
                     (unsigned long long) w.host_max, w.mb / n, w.mb_max,
                     w.dist ? 100.0 * (double) w.hits / (double) w.dist : 0.0, (double) w.fills / n,
                     (unsigned long long) w.fills_max, (double) w.evi / n, (unsigned long long) w.evi_max);
        std::fprintf(stderr, "wp_local_step_stats: per-layer host reads mean %.3f per layer-step (L=%zu); busiest "
                     "layer per step mean %.2f max %llu\n",
                     nl > 0.0 ? (double) w.host / nl : 0.0, wss_host_li_.size(), (double) w.lmax_sum / n,
                     (unsigned long long) w.lmax_max);
        w = WssWin{};
    }

    void mover_shutdown() {
        lz_stop();
        if (lz_on_) {
            const double secs = lzs_.started
                ? std::chrono::duration<double>(std::chrono::steady_clock::now() - lzs_.t0).count() : 0.0;
            std::fprintf(stderr, "wp_local_provider: WP_LOCAL_DEVTABLE_WT_PINNED backfill: queued=%llu landed=%llu "
                         "(NVMe reads %llu = %.1f MB, %.2f reads/s, %.1f MB/s; already in RAM %llu) failed=%llu "
                         "drops=%llu held=%.2f GiB of %.2f GiB; victims blocked waiting for backfill=%llu "
                         "(budget-blocked %llu); host tier now %.2f GiB (max %.2f GiB)\n",
                         (unsigned long long) lzs_.queued, (unsigned long long) lzs_.landed,
                         (unsigned long long) lzs_.disk_reads, (double) lzs_.bytes_read / 1e6,
                         secs > 0 ? (double) lzs_.disk_reads / secs : 0.0,
                         secs > 0 ? (double) lzs_.bytes_read / 1e6 / secs : 0.0, (unsigned long long) lzs_.tier_hits,
                         (unsigned long long) lzs_.failed, (unsigned long long) lzs_.drops,
                         (double) lz_held_bytes_ / (double) (1ull << 30), (double) lz_budget_ / (double) (1ull << 30),
                         (unsigned long long) lzs_.blocked, (unsigned long long) lzs_.blocked_budget,
                         (double) pool_->host_tier_resident_bytes() / (double) (1ull << 30),
                         (double) lzs_.host_bytes_max / (double) (1ull << 30));
        }
        if (!cslots_.empty()) {
            const auto pct = [](uint64_t a, uint64_t b) { return b ? 100.0 * (double) a / (double) b : 0.0; };
            const double st = mvs_.steps ? (double) mvs_.steps : 1.0;
            const uint64_t dv = mvs_.distinct_pinned + mvs_.distinct_cache;
            std::fprintf(stderr, "wp_local_provider: WP_LOCAL_DEVTABLE_CACHE steps=%llu promotions=%llu published=%llu "
                         "demotions=%llu refused=%llu starved=%llu uploads=%llu slots=%zu\n",
                         (unsigned long long) mvs_.steps, (unsigned long long) mvs_.promotions,
                         (unsigned long long) mvs_.published, (unsigned long long) mvs_.demotions,
                         (unsigned long long) mvs_.refused, (unsigned long long) mvs_.starved,
                         (unsigned long long) mvs_.uploads, cslots_.size());
            if (wt_on_) {
                std::fprintf(stderr, "wp_local_provider: WP_LOCAL_DEVTABLE_WRITETHROUGH fills=%llu (%.1f/step) "
                             "evictions=%llu (victims retired) empty_slots_used=%llu victims_skipped=%llu "
                             "pool_exhausted=%llu rejected=%llu entries/layer=%zu%s\n",
                             (unsigned long long) wts_.fills, (double) wts_.fills / st,
                             (unsigned long long) wts_.evictions, (unsigned long long) wts_.empty_used,
                             (unsigned long long) wts_.skipped, (unsigned long long) wts_.exhausted,
                             (unsigned long long) wts_.rejected, wt_Q_,
                             wt_multi_.load() ? " MULTI-NODE LAYERS: victims off, empty slots only" : "");
                const double ls = wts_.late_steps ? (double) wts_.late_steps : 1.0;
                std::fprintf(stderr, "wp_local_provider: WP_LOCAL_DEVTABLE_WRITETHROUGH pool: claims/step %.1f "
                             "(max per layer-step %llu) handed/step %.1f, layer-steps exhausted %llu; warm (step > 64): "
                             "claims/step %.1f unfilled misses/step %.1f over %llu steps\n",
                             (double) wts_.claims / st, (unsigned long long) wts_.claims_max, (double) wts_.handed / st,
                             (unsigned long long) wts_.exhausted_steps, (double) wts_.late_claims / ls,
                             (double) wts_.late_exhausted / ls, (unsigned long long) wts_.late_steps);
            }
            std::fprintf(stderr, "wp_local_provider: WP_LOCAL_DEVTABLE_CACHE hit: distinct experts per step %.1f = "
                         "vram %.1f (pinned %.1f + cache %.1f) + host %.1f -> vram_hit %.1f%%; selections vram_hit %.1f%% "
                         "(pinned %.1f%%, cache %.1f%%); host reads %.1f MB/step\n",
                         (double) mvs_.distinct / st, (double) dv / st, (double) mvs_.distinct_pinned / st,
                         (double) mvs_.distinct_cache / st, (double) (mvs_.distinct - dv) / st, pct(dv, mvs_.distinct),
                         pct(mvs_.routed_pinned + mvs_.routed_cache, mvs_.routed), pct(mvs_.routed_pinned, mvs_.routed),
                         pct(mvs_.routed_cache, mvs_.routed),
                         (double) mvs_.host_bytes / 1e6 / st);
        }
        mv_on_.store(false, std::memory_order_release);
        for (std::deque<MvBatch> * q : { &mv_copies_, &mv_fences_ }) {
            for (MvBatch & b : *q) {
                if (b.ev != nullptr) {
                    ggml_backend_event_synchronize(b.ev);
                    copy_event_release(b.ev);
                }
            }
            q->clear();
        }
        for (int i = 0; i < 2; ++i) {
            if (mv_stage_ev_[i] != nullptr) {
                ggml_backend_event_synchronize(mv_stage_ev_[i]);
                copy_event_release(mv_stage_ev_[i]);
                mv_stage_ev_[i] = nullptr;
            }
            if (mv_stage_[i] != nullptr) {
                ggml_backend_cuda_host_free_coherent(mv_stage_[i]);
                mv_stage_[i] = nullptr;
            }
        }
    }

    bool wants_routing() const override { return mv_on_.load(std::memory_order_relaxed); }

    void note_routing(int il, const int32_t * ids, int64_t n) override {
        if (!mv_on_.load(std::memory_order_relaxed)) {
            return;
        }
        const auto it = dt_lidx_.find(il);
        if (it == dt_lidx_.end()) {
            return;
        }
        std::atomic<uint32_t> * c = dt_cnt_.get() + (size_t) it->second * (size_t) dt_ne_;
        for (int64_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            if (e >= 0 && e < dt_ne_) {
                c[e].fetch_add(1, std::memory_order_relaxed);
            }
        }
    }

    // Table entries of unit u (li * ne + e) from a slot offset (cache) or from home (host blob).
    void dt_set_slot(size_t u, uint64_t slot_off) {
        const size_t li = u / (size_t) dt_ne_, e = u % (size_t) dt_ne_;
        for (int r = 0; r < 3; ++r) {
            dt_shadow_[(li * 3 + (size_t) r) * (size_t) dt_ne_ + e] = (int64_t) (slot_off + dt_src_[u].role_off[r]);
        }
        mv_dirty_[li] = 1;
    }
    void dt_set_home(size_t u) {
        const size_t li = u / (size_t) dt_ne_, e = u % (size_t) dt_ne_;
        for (int r = 0; r < 3; ++r) {
            const size_t q = (li * 3 + (size_t) r) * (size_t) dt_ne_ + e;
            dt_shadow_[q] = dt_home_[q];
        }
        mv_dirty_[li] = 1;
    }

    void devtable_step(ggml_backend_t compute) override {
        if (!mv_on_.load(std::memory_order_acquire)) {
            pfs_stop("mover off");   // no-op unless the prefetch is on; leaves nothing staged
            return;
        }
        if (compute == nullptr) {
            return;
        }
        mv_compute_ = compute;   // WP_LOCAL_RING_SHARE: the stream the lend/return fence on
        if (pipe_local_experts::multi_context_seen()) {
            // Several contexts read the same tables from their own streams: one compute-stream fence cannot cover them.
            pfs_stop("several contexts seen");
            if (!mv_multi_logged_) {
                mv_multi_logged_ = true;
                std::fprintf(stderr, "wp_local_provider: WP_LOCAL_DEVTABLE_CACHE: several contexts; placement frozen\n");
            }
            return;
        }
        try {
            if (wt_on_) {
                mover_step_wt(compute);
            } else {
                mover_step(compute);
            }
        } catch (const std::exception & e) {
            std::fprintf(stderr, "wp_local_provider: WP_LOCAL_DEVTABLE_CACHE: mover failed (%s); placement frozen\n",
                         e.what());
            pfs_stop("mover failed");
            mv_on_.store(false, std::memory_order_release);
        }
    }

    void mover_step(ggml_backend_t compute) {
        ++mvs_.steps;
        // 1. Credit this step's histogram (heat.cpp: decay every position, then credit; the credit cap scales the
        //    whole histogram of a layer, so a prefill chunk cannot swamp decode's ranking).
        credit_step(false);
        // 2. Publish promotions whose copy landed. The compute stream also waits on the (complete) copy event, so the
        //    next step's kernels are ordered after the DMA by the runtime, not only by the host query.
        while (!mv_copies_.empty() && ggml_backend_cuda_wp_event_query(mv_copies_.front().ev)) {
            MvBatch & b = mv_copies_.front();
            ggml_backend_event_wait(compute, b.ev);
            for (int32_t si : b.slots) {
                CSlot & cs = cslots_[(size_t) si];
                const size_t u = (size_t) cs.unit;
                cs.st = 2;
                dt_busy_[u]  = 0;
                dt_cslot_[u] = si;
                dt_set_slot(u, cs.off);
                ++mvs_.published;
            }
            copy_event_release(b.ev);
            mv_copies_.pop_front();
        }
        // 3. Quarantined slots whose fence passed: every launch that could name them has retired.
        while (!mv_fences_.empty() && ggml_backend_cuda_wp_event_query(mv_fences_.front().ev)) {
            MvBatch & b = mv_fences_.front();
            for (int32_t si : b.slots) {
                cslots_[(size_t) si].st   = 0;
                cslots_[(size_t) si].unit = -1;
                cfree_.push_back(si);
            }
            copy_event_release(b.ev);
            mv_fences_.pop_front();
        }
        // 4. Plan (heat.cpp step): the `moves` hottest host units against the `moves` coldest cache residents.
        struct R { float h; int32_t u; };
        thread_local std::vector<R> hot, cold;
        hot.clear();
        cold.clear();
        const size_t k = (size_t) std::max(mv_moves_, 0);
        for (size_t u = 0; u < dt_kind_.size(); ++u) {
            if (dt_kind_[u] == DT_HOST && dt_cslot_[u] < 0 && !dt_busy_[u] && dt_heat_[u] >= mv_gain_) {
                hot.push_back({ dt_heat_[u], (int32_t) u });
            }
        }
        for (size_t si = 0; si < cslots_.size(); ++si) {
            // A resident without a host copy (WP_LOCAL_DEVTABLE_WT_PINNED origin) has nowhere to go: never demoted here.
            if (cslots_[si].st == 2 && dt_has_host_[(size_t) cslots_[si].unit]) {
                cold.push_back({ dt_heat_[(size_t) cslots_[si].unit], (int32_t) si });
            }
        }
        const auto hotter = [](const R & a, const R & b) { return a.h != b.h ? a.h > b.h : a.u < b.u; };
        const auto colder = [](const R & a, const R & b) { return a.h != b.h ? a.h < b.h : a.u < b.u; };
        const size_t nh = std::min(k, hot.size());
        const size_t nc = std::min(k, cold.size());
        std::partial_sort(hot.begin(), hot.begin() + (std::ptrdiff_t) nh, hot.end(), hotter);
        std::partial_sort(cold.begin(), cold.begin() + (std::ptrdiff_t) nc, cold.end(), colder);
        MvBatch copies, fence;
        size_t ci = 0;
        for (size_t i = 0; i < nh; ++i) {
            const R & H = hot[i];
            bool demoted = false;
            // Keep `turnover` free slots: past that, a promotion is paid for by demoting the coldest resident, and
            // only when the candidate beats it by the guard (ratio + additive floor).
            if (cfree_.size() < mv_turnover_ && ci < nc) {
                const R & C = cold[ci];
                if (H.h >= cold[ci].h * mv_hyst_ + mv_gain_) {
                    CSlot & cs = cslots_[(size_t) C.u];
                    const size_t cu = (size_t) cs.unit;
                    dt_cslot_[cu] = -1;
                    dt_set_home(cu);   // published below; the slot stays readable until its fence passes
                    cs.st = 3;
                    fence.slots.push_back(C.u);
                    ++ci;
                    ++mvs_.demotions;
                    demoted = true;
                } else {
                    ++mvs_.refused;
                }
            }
            if (cfree_.empty()) {
                if (!demoted) {
                    ++mvs_.starved;
                    break;
                }
                continue;   // the demotion frees a slot after its quarantine; this unit waits for a later step
            }
            const int32_t si = cfree_.back();
            cfree_.pop_back();
            CSlot & cs = cslots_[(size_t) si];
            const DtSrc & s = dt_src_[(size_t) H.u];
            if (!ggml_backend_cuda_wp_copy_tensor_async(pool_->backend(), arena_, s.src, (size_t) cs.off, (size_t) s.bytes)) {
                cfree_.push_back(si);
                throw std::runtime_error("copy-stream H2D refused");
            }
            cs.st   = 1;
            cs.unit = H.u;
            dt_busy_[(size_t) H.u] = 1;
            copies.slots.push_back(si);
            ++mvs_.promotions;
        }
        if (!copies.slots.empty()) {
            copies.ev = copy_event_record();
            if (copies.ev == nullptr) {
                throw std::runtime_error("copy-stream event record failed");
            }
            mv_copies_.push_back(std::move(copies));
        }
        // 5. Publish: one stream-ordered table write (dirty layer range), then the quarantine fence.
        upload_step(compute, fence, false);
    }

    size_t owned_pages() const { return owned_pages_; }
    size_t local_layers() const { return local_layers_; }
    const std::string & owner() const { return owner_; }
    const std::string & device_name() const { return device_name_; }
    int slots() const { return slots_; }
    size_t arena_bytes() const { return pool_->arena_bytes(); }

    bool has_layer(int il) const override {
        const auto it = layers_.find(il);
        return it != layers_.end() && it->second.n_owned > 0;
    }

    // Ring mode: prefill-sized nodes (n_tokens >= WP_LOCAL_EXPERT_RING_MIN_TOKENS) use the static ring and need no
    // host ids. Decode-sized nodes keep the ids path on the pool arena.
    // WP_LOCAL_DEVTABLE: decode-sized nodes read the static device tables and need no host ids either.
    bool needs_ids() const override { return true; }
    bool needs_ids_for(int64_t n_tokens) const override {
        if (dt_on_ && n_tokens <= pipe_local_experts::devtable_max_tokens()) {
            return false;
        }
        return !(ring_ && n_tokens >= (int64_t) ring_min_tokens_);
    }
    // A context without the ring token pages prefill-sized nodes through the ordinary local prepare path.
    bool needs_ids_for(int64_t n_tokens, bool ring_granted) const override {
        if (dt_on_ && n_tokens <= pipe_local_experts::devtable_max_tokens()) {
            return false;
        }
        return !(ring_ && ring_granted && n_tokens >= (int64_t) ring_min_tokens_);
    }

    // Process-wide ring token (see pipe-local-experts.h). One context at a time owns the ring: pending_, plan_,
    // ring_gen_, the pager queue, the per-slot consumed counters and the gen_done/flag gates all assume a single
    // consumer sequence. Never blocks: a context that cannot take the token now falls back to the non-ring path.
    // The token is released when the owner's batch has been issued, but handed to another context only after the
    // device consumed every committed generation (ring_idle) and any lent slots were taken back.
    bool ring_try_acquire(const void * owner, int64_t n_tokens) override {
        if (!ring_ || n_tokens < (int64_t) ring_min_tokens_) {
            return false;
        }
        std::lock_guard<std::mutex> tl(ring_tok_mu_);
        if (ring_owner_ == owner) {
            ring_owner_released_ = false;
            return true;
        }
        if (ring_owner_ != nullptr && !ring_owner_released_) {
            return false;   // another context is still building or running its ring pass
        }
        // mu_ guards ring_gen_ / lending_ / pool state; never wait for it (a prepare may hold it for a page-in).
        std::unique_lock<std::mutex> lock(mu_, std::try_to_lock);
        if (!lock.owns_lock() || !ring_idle() || *ring_->fail_latch() != 0 || ring_->failed()) {
            return false;
        }
        if (lending_) {   // lent slots must be back before the ring copies into them
            try {
                pool_->set_ring_lend(false);
                pool_->ring_reclaim();   // throws when a lent slot is pinned by a decode in flight
                lending_ = false;
                ++ring_lend_reclaims_;
            } catch (const std::exception &) {
                return false;
            }
        }
        ring_owner_          = owner;
        ring_owner_released_ = false;
        return true;
    }
    void ring_release(const void * owner) override {
        std::lock_guard<std::mutex> tl(ring_tok_mu_);
        if (ring_owner_ == owner) {
            ring_owner_released_ = true;
        }
    }
    bool ring_active() const override { return ring_ != nullptr; }

    // Build-time bracket. A graph result's arms are its plan: ring_build_begin drops its plan (a rebuilt graph is not
    // reusable until it commits), ring_commit remembers the committed plan, ring_rearm_last restores it for a reuse.
    // `granted`: this batch's context holds the ring token. Without it these touch no ring state (pending_ belongs to
    // the token holder); mu_ makes plan_/pending_ safe against another context's prepare and commit.
    void ring_build_begin(const void * key, bool granted) override {
        std::lock_guard<std::mutex> lock(mu_);
        if (granted) {
            pending_.clear();   // arms of a graph that never ran are dropped
        }
        plan_.erase(key);
        if (granted) {
            ring_denied_keys_.erase(key);
        } else {
            ring_denied_keys_.insert(key);   // built without the ring: rebuilt when a later batch gets the token
        }
    }
    bool ring_rearm_last(const void * key, bool granted) override {
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = plan_.find(key);
        if (it == plan_.end()) {
            return false;
        }
        if (!granted) {
            return it->second.empty();   // a ring plan cannot run without the token: rebuild on the non-ring path
        }
        if (ring_denied_keys_.count(key) != 0) {
            return false;   // built without the ring, the token is held now: rebuild to use it
        }
        pending_.clear();
        for (const auto & kv : it->second) {
            pending_[kv.first] = Pending{ kv.second, true };
        }
        return true;
    }
    // Driver thread. Hands back the copy sources of completed ring copies, then resolves the copy source of every
    // streamed page of the committed layers (host tier borrow, else a pinned VRAM slot). A page in neither place
    // fails the commit; the sources already resolved in this commit are released first.
    // Generation: one per committed execution of a layer (ring_gen_ + 1), assigned only when the request is queued.
    void ring_commit(const void * key, bool granted) override {
        // mu_: WP_LOCAL_PREDICT_PIN prefetches reach the pool from the predictor thread under mu_; the ring commit
        // touches the same pool, so it must hold mu_ too. Prediction pins are stale once a ring (prefill) batch runs.
        std::lock_guard<std::mutex> lock(mu_);
        for (auto & kv : pred_pins_) {
            for (const PredPin & p : kv.second) {
                pool_->release(p.t, pool_->backend());
            }
        }
        pred_pins_.clear();
        for (const auto & rel : ring_->take_released()) {
            pool_->release_ring_source(rel.layer, rel.expert, rel.src);
        }
        if (!granted) {
            // No ring token: this graph has no ring consumers. pending_ and the ring generations belong to the token
            // holder, and a ring failure is not this context's error (its graph does not wait on the ring).
            plan_[key].clear();
            return;
        }
        // a reused graph skips ring_arm(), so the failure check runs here for both paths
        if (*ring_->fail_latch() != 0 || ring_->failed()) {
            pending_.clear();
            throw std::runtime_error("WP_LOCAL_EXPERT_RING: the ring pager or a device gate failed");
        }
        // the layer's last consumer must be armed, else gen_done never advances and the next gate waits forever
        for (const auto & kv : pending_) {
            if (!kv.second.last_armed) {
                pending_.clear();
                throw std::runtime_error("WP_LOCAL_EXPERT_RING: layer " + std::to_string(kv.first) +
                                         " has ring consumers but its last consumer is not armed");
            }
        }
        if (!pending_.empty()) {
            ring_share_lend();   // WP_LOCAL_RING_SHARE: the cache gives the ring slots up before any ring copy is queued
        }
        // WP_LOCAL_RING_LEND: take back the lent reserved slots before any ring source is resolved or copied into them.
        // A refused reclaim throws here (the commit fails; nothing was copied).
        if (lending_ && !pending_.empty()) {   // only a commit with ring work reclaims (decode graphs commit too)
            pool_->set_ring_lend(false);
            lending_ = false;
            pool_->ring_reclaim();
            ++ring_lend_reclaims_;
        }
        struct Work {
            int layer;
            uint64_t gen;
            uint64_t consumers;
            std::vector<wp_expert_pool::ExpertPool::RingSource> srcs;
            std::vector<int> experts;
        };
        std::vector<Work> work;
        try {
            for (const auto & kv : pending_) {
                work.push_back(Work{ kv.first, ring_gen_[kv.first] + 1, kv.second.consumers, {},
                                     ring_plan_.stream_list[(size_t) kv.first] });
                Work & w = work.back();
                for (int e : w.experts) {
                    wp_expert_pool::ExpertPool::RingSource s = pool_->resolve_ring_source(kv.first, e);
                    if (s.kind == 2) {
                        throw std::runtime_error("WP_LOCAL_EXPERT_RING: layer " + std::to_string(kv.first) +
                                                 " expert " + std::to_string(e) +
                                                 " is neither in the host tier nor pinned in VRAM");
                    }
                    w.srcs.push_back(s);
                }
            }
        } catch (...) {
            for (const Work & w : work) {
                for (size_t i = 0; i < w.srcs.size(); ++i) {
                    pool_->release_ring_source(w.layer, w.experts[i], w.srcs[i]);
                }
            }
            pending_.clear();
            throw;
        }
        std::map<int, uint64_t> plan;
        for (Work & w : work) {
            ring_->request(w.layer, w.gen, w.consumers, std::move(w.srcs));
            ring_gen_[w.layer] = w.gen;
            plan[w.layer] = w.consumers;
        }
        plan_[key] = std::move(plan);
        pending_.clear();
    }

    // Build time only. Consumer count per layer (lanes x chunks) is taken at commit; the generation is not (see
    // ring_commit). gen_done is the same for every arm of a layer; only the last arm's SIGNAL advances it.
    pipe_local_experts::ring_bind ring_arm(int il, int64_t n_tokens, bool last, bool granted) override {
        if (!ring_ || !granted || n_tokens < (int64_t) ring_min_tokens_) {
            return {};
        }
        std::lock_guard<std::mutex> lock(mu_);   // pending_ is read by prepare()/step_boundary() under mu_
        if (*ring_->fail_latch() != 0 || ring_->failed()) {
            throw std::runtime_error("WP_LOCAL_EXPERT_RING: the ring pager or a device gate failed");
        }
        Pending & pe = pending_[il];
        ++pe.consumers;
        pe.last_armed = pe.last_armed || last;
        const RingTensors & rt = ring_tensors_.at(il);
        pipe_local_experts::ring_bind b;
        b.gen_done   = ring_->gen_done(il);
        b.flag       = ring_->flag(il);
        b.consumed   = ring_->consumed(il % ring_plan_.ring_slots);
        b.timeout_ms = ring_timeout_ms_;
        b.fail       = ring_->fail_latch();
        b.arena      = rt.arena;
        b.off_gate   = rt.gate;
        b.off_up     = rt.up;
        b.off_down   = rt.down;
        return b;
    }

    ggml_tensor * arena(int il) override { return layer(il).arena; }
    ggml_tensor * off_gate(int il, int slot) override { return off_set(il, slot).gate; }
    ggml_tensor * off_up(int il, int slot) override { return off_set(il, slot).up; }
    ggml_tensor * off_down(int il, int slot) override { return off_set(il, slot).down; }
    ggml_tensor * mask(int il) override { return layer(il).mask; }
    ggml_tensor * h_a_gu(int il) override { return layer(il).rot.h_a_gu; }
    ggml_tensor * h_a_dn(int il) override { return layer(il).rot.h_a_dn; }
    ggml_tensor * h_a_gu_spine(int il, ggml_backend_t spine) override {
        ggml_tensor * src = layer(il).rot.h_a_gu;
        if (src == nullptr || spine == nullptr) {
            return nullptr;
        }
        std::lock_guard<std::mutex> lk(spine_ha_mu_);
        SpineHa & m = spine_ha_[il];
        if (m.t == nullptr) {
            ggml_init_params ip = {
                /* .mem_size = */ ggml_tensor_overhead() * 2,
                /* .mem_base = */ nullptr,
                /* .no_alloc = */ true,
            };
            m.ctx = ggml_init(ip);
            m.t   = m.ctx != nullptr ? ggml_new_tensor_2d(m.ctx, GGML_TYPE_F32, 5, 5) : nullptr;
            m.buf = m.t != nullptr ? ggml_backend_alloc_ctx_tensors(m.ctx, spine) : nullptr;
            if (m.buf == nullptr) {
                throw std::runtime_error("WP_LINK_CODEC_A: spine h_a alloc failed");
            }
            float tmp[25];
            ggml_backend_tensor_get(src, tmp, 0, sizeof(tmp));
            ggml_backend_tensor_set(m.t, tmp, 0, sizeof(tmp));
        }
        return m.t;
    }
    bool devtable(int il, ggml_tensor ** gate, ggml_tensor ** up, ggml_tensor ** down) override {
        if (!dt_on_) {
            return false;
        }
        const auto it = dt_.find(il);
        if (it == dt_.end()) {
            return false;
        }
        *gate = it->second[0];
        *up   = it->second[1];
        *down = it->second[2];
        return true;
    }
    // Same rule as prepare()'s devtable early return (~2165): tables active for il and (decode publish or size rule).
    bool devtable_prepare_noop(int il, int64_t n_tokens, bool decode_publish) const override {
        return dt_on_ && dt_.find(il) != dt_.end() &&
               (decode_publish || n_tokens <= pipe_local_experts::devtable_max_tokens());
    }

    pipe_local_experts::layer_consts consts(int il) const override {
        const LayerRotation & r = layer_const(il).rot;
        pipe_local_experts::layer_consts c;
        c.n_ff     = r.n_ff;
        c.rot_a_gu = r.rot_a_gu;
        c.rot_b_gu = r.rot_b_gu;
        c.rot_a_dn = r.rot_a_dn;
        c.rot_b_dn = r.rot_b_dn;
        c.rot_kind_gu = r.rot_kind_gu;
        c.rot_kind_dn = r.rot_kind_dn;
        return c;
    }

    ggml_backend_dev_t device() const override {
        return ggml_backend_get_device(pool_->backend());
    }

    // WP_PREP_STAMPS=<file> (diagnostics, default off): per prepare, CLOCK_BOOTTIME and CLOCK_MONOTONIC ns at entry,
    // after ensure_resident and at exit, appended as text lines "il slot n_late boot_entry boot_ens boot_exit mono_entry"
    // (flushed every 1024 prepares, so a killed server keeps them). Correlate with a rocprofiler trace to split the
    // router -> first page-in gap into host scheduling (router end -> entry) and planning (entry -> first H2D).
    struct PrepStamp {
        int32_t  il, slot, n_late;
        uint64_t b0, b1, b2, m0;
    };
    static uint64_t clk_ns(clockid_t c) {
        timespec ts{};
        clock_gettime(c, &ts);
        return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
    }
    static FILE * stamps_file() {
        static FILE * f = [] {
            const char * e = std::getenv("WP_PREP_STAMPS");
            return (e != nullptr && e[0] != '\0') ? std::fopen(e, "w") : (FILE *) nullptr;
        }();
        return f;
    }
    std::vector<PrepStamp> stamps_;   // mu_
    void stamps_flush() {
        FILE * f = stamps_file();
        if (f == nullptr) {
            return;
        }
        for (const PrepStamp & p : stamps_) {
            std::fprintf(f, "%d %d %d %llu %llu %llu %llu\n", p.il, p.slot, p.n_late, (unsigned long long) p.b0,
                         (unsigned long long) p.b1, (unsigned long long) p.b2, (unsigned long long) p.m0);
        }
        std::fflush(f);
        stamps_.clear();
    }

    void prepare(int il, uint64_t key, int slot, const int32_t * ids, int64_t n_expert_used, int64_t n_tokens,
                 ggml_backend_t compute_backend) override {
        // WP_LOCAL_DEVTABLE: the node of this prepare reads the static device tables (same rule as the graph:
        // decode-sized, or a decode publish). Nothing to make resident, pin or write; the paired release() is a no-op.
        if (dt_on_ && (n_tokens <= pipe_local_experts::devtable_max_tokens() ||
                       pipe_local_experts::tl_async_decode_prepare)) {
            n_dt_skipped_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        const bool stamping = stamps_file() != nullptr;
        PrepStamp stamp{ il, slot, -3, stamping ? clk_ns(CLOCK_BOOTTIME) : 0, 0, 0,
                         stamping ? clk_ns(CLOCK_MONOTONIC) : 0 };
        // WP_LOCAL_PHASED: until this prepare hands its waits to the node, the node of (il, slot) must not wait at all
        // (late[0] = -2): every non-phased path below keeps its waits on the compute stream / copy stream as before.
        PhaseBlk * const pb = phase_blk(il, slot);
        if (pb != nullptr) {
            __atomic_store_n(&pb->late[0], (int32_t) -2, __ATOMIC_RELEASE);
            __atomic_store_n(&pb->tabs_valid, (int32_t) 0, __ATOMIC_RELEASE);
        }
        if (ring_ && n_tokens >= (int64_t) ring_min_tokens_ && !pipe_local_experts::multi_context_seen()) {
            // prefill in ring mode: no residency decision (needs_ids_for() == false). With several contexts a context
            // without the ring token reaches here for prefill-sized batches and needs the ordinary prepare.
            return;
        }
        std::lock_guard<std::mutex> lock(mu_);
        const LayerState & L = layer(il);
        check_slot(slot);
        // Decode publish (WP_ASYNC_ISSUE_DECODE): the gate of (il, slot) spins on the compute stream, so nothing here may
        // be queued on compute. Page-ins, tables and the flag then all go on the pool's copy stream.
        const bool async = decode_publish_pending(il, slot);
        const std::pair<int, uint64_t> k{ il, key };
        if (live_.find(k) != live_.end()) {
            throw std::logic_error("wp_local_provider: duplicate prepare key");
        }
        // WP_LOCAL_RING_LEND: lend the reserved ring slots to decode while no ring work is outstanding. Idle = for every
        // layer the ring committed, the device has consumed every committed generation (gen_done >= ring_gen_), read
        // with an acquire load of the host-pinned coherent counter (RingPager::gen_done). Otherwise: no lending.
        // WP_LOCAL_DYN_PIN: a 'step' is a prepare of the lowest local layer. The re-pin pass runs before the lend block
        // (it needs lending off; it reclaims lent slots itself).
        // WP_ASYNC_ISSUE_DECODE: the poller's prepare does no pool maintenance; step_boundary() does it instead.
        if (dyn_on_ && il == dyn_lowest_layer_ && !pipe_local_experts::tl_async_decode_prepare) {
            ++dyn_step_;
            if (dyn_step_ >= dyn_next_pass_ && pending_.empty() && ring_idle() &&
                !pipe_local_experts::multi_context_seen()) {   // a re-pin swaps pages another context's decode may read
                dyn_next_pass_ = dyn_step_ + dyn_every_;
                const bool tl_async = pipe_local_experts::tl_async_decode_prepare;
                ggml_backend_t dyn_be = tl_async ? pool_->backend() : table_writer(compute_backend);
                dyn_repin_pass(dyn_be);
                if (!tl_async) {
                    order_compute_after(dyn_be, compute_backend);
                }
            }
        }
        if (lending_ && pipe_local_experts::multi_context_seen()) {
            // A second context exists: stop lending (lent pages stay valid; the ring token acquire reclaims them).
            pool_->set_ring_lend(false);
        }
        if (ring_ && ring_lend_knob() && !lending_ && !pipe_local_experts::multi_context_seen() &&
            !pipe_local_experts::tl_async_decode_prepare) {
            if (ring_idle()) {
                pool_->set_ring_lend(true);
                lending_ = true;
            }
        }
        ++n_prepare_;
        if (prep_timers_every() != 0 && n_prepare_ % prep_timers_every() == 0) {
            const std::string prep = wp_expert_pool::prep_timers_summary();
            if (!prep.empty()) {
                std::fprintf(stderr, "wp_local_provider: after %llu prepares:%s\n",
                             (unsigned long long) (n_prepare_ - 1), prep.c_str());
            }
        }
        if (outstanding_[{ il, slot }] > 0) {
            ++n_slot_overlap_;
        }

        // Distinct local experts of this chunk. Non-local and out-of-range ids are skipped.
        const int n_expert = pool_->n_expert();
        // WP_DECODE_HOST_OPT=1: per-thread scratch instead of two heap vectors per call; `seen` is cleared by walking the
        // picked experts, so the reset is O(experts) like the fill.
        static const bool host_opt = [] {
            const char * v = std::getenv("WP_DECODE_HOST_OPT");
            return v != nullptr && v[0] == '1';
        }();
        thread_local std::vector<int>     experts_tl;
        thread_local std::vector<uint8_t> seen_tl;
        std::vector<int>     experts_loc;
        std::vector<uint8_t> seen_loc;
        std::vector<int> &     experts = host_opt ? experts_tl : experts_loc;
        std::vector<uint8_t> & seen    = host_opt ? seen_tl : seen_loc;
        experts.clear();
        if (seen.size() != (size_t) n_expert) {
            seen.assign((size_t) n_expert, 0);
        }
        const int64_t n = (ids != nullptr && n_tokens > 0) ? n_expert_used * n_tokens : 0;
        for (int64_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            if (e < 0 || e >= n_expert || !L.owned[(size_t) e] || seen[(size_t) e]) {
                continue;
            }
            seen[(size_t) e] = 1;
            experts.push_back((int) e);
        }
        if (host_opt) {
            for (int e : experts) {
                seen[(size_t) e] = 0;
            }
        }
        if (experts.empty()) {
            ++n_prepare_empty_;
            return;   // nothing pinned; the paired release() is a no-op
        }

        // Throws before taking any pin (the pool only records the token on success).
        Token token = 0;
        // WP_LOCAL_PHASED: single context only (one phase block per (il, slot)). Compute-stream prepare (CPU issue), or
        // WP_LOCAL_PHASED_ASYNC: the decode publish prepare of a host-flag gate, with host-coherent tables.
        const bool phased = pb != nullptr && !async && compute_backend != nullptr &&
                            !pipe_local_experts::multi_context_seen();
        int64_t * const htab = async ? phase_async_tables(il, slot) : nullptr;
        const bool phased_async = htab != nullptr && !pipe_local_experts::multi_context_seen();
        std::vector<ggml_backend_event_t> phase_events;
        std::vector<int>                  phase_late;
        std::vector<uint64_t>             phase_late_seq;   // WP_LOCAL_PHASED_STAGES (parallel to phase_late)
        StageBlk * const sbk = stage_blk(il, slot);
        // Expert-device writes of this prepare (offset tables, page-in waits): compute when it reaches the expert GPU.
        ggml_backend_t const wb = table_writer(compute_backend);
        try {
            token = pool_->ensure_resident(il, experts, async ? compute_backend : wb, slot, (int) n_tokens, async,
                                           phased ? &phase_events : nullptr,
                                           (phased || phased_async) ? &phase_late : nullptr,
                                           phased_async ? htab : nullptr,
                                           (phased && sbk != nullptr) ? &phase_late_seq : nullptr);
        } catch (const std::exception &) {
            if (gate_diag_on()) {
                dump_live_by_origin("ensure_resident failed");
            }
            throw;
        }
        if (stamping) {
            stamp.b1 = clk_ns(CLOCK_BOOTTIME);
            stamp.n_late = (int32_t) phase_late.size();
        }
        live_.emplace(k, Live{ token, slot, pipe_local_experts::tl_prep_origin, il });
        ++outstanding_[{ il, slot }];
        if (dyn_on_) {
            // Decayed count per (layer, expert): value at dyn_step_ is c * 2^(-(now - t) / halflife), then + 1.
            std::vector<DynCount> & cnt = dyn_count_[il];
            for (int e : experts) {
                DynCount & d = cnt[(size_t) e];
                d.c = dyn_value(d, dyn_step_) + 1.0;
                d.t = dyn_step_;
            }
        }
        // Prediction pins of this layer (WP_LOCAL_PREDICT_PIN). ensure_resident above already pinned every expert
        // this prepare uses, so dropping the prediction pins now cannot evict them. The wait on the prediction's
        // copies is enqueued here: on compute, or on the copy stream in the decode gate path (async).
        const auto pp = pred_pins_.find(il);
        const bool pp_had_pred = pp != pred_pins_.end();
        std::vector<int> pred_experts;
        if (pp_had_pred && (phased || phased_async)) {
            for (const PredPin & p : pp->second) {
                pred_experts.insert(pred_experts.end(), p.experts.begin(), p.experts.end());
            }
        }
        if (pp == pred_pins_.end()) {
            ++pred_none_at_prepare_;
        } else {
            // Diagnostics: how many of this prepare's distinct experts appear in the consumed prediction(s).
            std::vector<uint8_t> predicted((size_t) n_expert, 0);
            for (const PredPin & p : pp->second) {
                for (int e : p.experts) {
                    predicted[(size_t) e] = 1;
                }
            }
            pred_cover_req_ += experts.size();
            for (int e : experts) {
                pred_cover_hit_ += predicted[(size_t) e];
            }
            for (const PredPin & p : pp->second) {
                pool_->wait_token_copies(p.t, async ? pool_->backend() : wb);
                pool_->release(p.t, async ? nullptr : compute_backend);
                ++pred_pin_consumed_;
            }
            pred_pins_.erase(pp);
        }
        if (!async && !phased) {
            order_compute_after(wb, compute_backend);   // the node reads the tables and pages written on wb
        }
        if (phased || phased_async) {
            // The late pass of the node spins until have >= want. `have` is written by the pool's copy stream after
            // everything this prepare queued there (page-ins, in-flight hits, prediction waits: every event in
            // phase_events was recorded on that in-order stream). Predicted experts may still be in flight: late.
            if (pp_had_pred) {
                for (int e : pred_experts) {
                    if (std::find(phase_late.begin(), phase_late.end(), e) == phase_late.end() &&
                        std::find(experts.begin(), experts.end(), e) != experts.end()) {
                        phase_late.push_back(e);
                    }
                }
            }
            const uint64_t want = pb->want + 1;
            bool armed = false;
            if (ggml_backend_cuda_wp_copy_stream_write_value != nullptr) {
                const int32_t n = phase_late.size() > (size_t) k_phase_max_late ? -1 : (int32_t) phase_late.size();
                if (sbk == nullptr) {
                    for (int32_t i = 0; i < n; ++i) {
                        pb->late[1 + i] = (int32_t) phase_late[(size_t) i];
                    }
                } else {
                    // WP_LOCAL_PHASED_STAGES: late list in landing order; the first n_stages_-1 experts with a known
                    // progress value get a stage each, everything else (unknown value, prediction pins) the last one.
                    const bool seq_ok = phased && phase_late_seq.size() <= phase_late.size();
                    std::vector<size_t> ord(phase_late.size());
                    for (size_t j = 0; j < ord.size(); ++j) {
                        ord[j] = j;
                    }
                    auto seq_of = [&](size_t j) -> uint64_t {
                        const uint64_t q = (seq_ok && j < phase_late_seq.size()) ? phase_late_seq[j] : 0;
                        return q == 0 ? UINT64_MAX : q;
                    };
                    std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return seq_of(a) < seq_of(b); });
                    for (int s2 = 0; s2 < k_max_stages; ++s2) {
                        sbk->expect[s2] = 0;
                    }
                    int next = 0;
                    for (int32_t i = 0; i < n; ++i) {
                        const size_t j = ord[(size_t) i];
                        const uint64_t q = seq_of(j);
                        int32_t st = n_stages_ - 1;
                        if (q != UINT64_MAX && next < n_stages_ - 1) {
                            st = next;
                            sbk->expect[next] = q;
                            ++next;
                        }
                        pb->late[1 + i]  = (int32_t) phase_late[j];
                        sbk->stage_of[i] = st;
                    }
                    if (next > 0) {
                        ++n_staged_prep_;
                    }
                }
                __atomic_store_n(&pb->want, want, __ATOMIC_RELEASE);
                if (ggml_backend_cuda_wp_copy_stream_write_value(pool_->backend(), &pb->have, want)) {
                    if (phased_async) {
                        __atomic_store_n(&pb->tabs_valid, (int32_t) 1, __ATOMIC_RELEASE);
                    }
                    __atomic_store_n(&pb->late[0], n, __ATOMIC_RELEASE);
                    armed = true;
                    ++n_phased_;
                    if (phased_async) {
                        ++n_phased_async_;
                        phase_async_armed_.insert({ il, slot });   // prepare_signal raises the gate at once
                    }
                }
            }
            if (!armed) {
                if (phased_async) {
                    // Tables went to the host block only: a node without the late flag still reads them, after its gate,
                    // which stays on the old (copy-stream event) path in prepare_signal. Everything is then landed.
                    __atomic_store_n(&pb->tabs_valid, (int32_t) 1, __ATOMIC_RELEASE);
                } else {
                    for (ggml_backend_event_t ev : phase_events) {
                        ggml_backend_event_wait(compute_backend, ev);   // late[0] stays -2: the node does not wait
                    }
                }
                ++n_phase_fallback_;
            }
        }
        prefetch_next(il, n_tokens);
        refill_request();   // WP_EXPERT_VICTIM_RESERVE (no-op when off)
        if (stamping) {
            stamp.b2 = clk_ns(CLOCK_BOOTTIME);
            stamps_.push_back(stamp);
            if (stamps_.size() >= 1024) {
                stamps_flush();
            }
        }
    }

    // ---- WP_ASYNC_ISSUE_DECODE copy-stream events: host gate confirm, startup self-test, watchdog ----
    // Event pool: CUDA events from the pool backend. ev_free_ and watch_ are guarded by watch_mu_.
    ggml_backend_event_t copy_event_acquire() {
        {
            std::lock_guard<std::mutex> lk(watch_mu_);
            if (!ev_free_.empty()) {
                ggml_backend_event_t ev = ev_free_.back();
                ev_free_.pop_back();
                return ev;
            }
        }
        return ggml_backend_event_new(ggml_backend_get_device(pool_->backend()));
    }

    void copy_event_release(ggml_backend_event_t ev) {
        std::lock_guard<std::mutex> lk(watch_mu_);
        ev_free_.push_back(ev);
    }

    // Records one event on the WP copy stream after everything enqueued there so far. nullptr on failure.
    ggml_backend_event_t copy_event_record() {
        if (ggml_backend_cuda_wp_copy_stream_record_event == nullptr) {
            return nullptr;
        }
        ggml_backend_event_t ev = copy_event_acquire();
        if (ev == nullptr) {
            return nullptr;
        }
        if (!(ggml_backend_cuda_wp_copy_stream_record_event_at != nullptr
                  ? ggml_backend_cuda_wp_copy_stream_record_event_at(pool_->backend(), ev, "lp_copy_event_record")
                  : ggml_backend_cuda_wp_copy_stream_record_event(pool_->backend(), ev))) {
            copy_event_release(ev);
            return nullptr;
        }
        return ev;
    }

    // Hands an outstanding event to the watchdog, which owns it until the event completes.
    void copy_watch_add(ggml_backend_event_t ev, const char * kind, int il, int slot, uint64_t gen, uint64_t t_rec_us) {
        std::lock_guard<std::mutex> lk(watch_mu_);
        if (watch_.size() >= 4096) {
            ++watch_dropped_;
            ev_free_.push_back(ev);   // bounded: an event beyond the cap is not tracked (it is reused, not queried)
            return;
        }
        watch_.push_back(CopyWatch{ ev, kind, il, slot, gen, t_rec_us, false });
        watch_cv_.notify_one();
    }

    // Watchdog thread: polls the outstanding events every 5 ms (non-blocking hipEventQuery). An event incomplete for
    // more than 50 ms is logged once per incident (WP_ASYNC_GATE_DIAG=1), and again when it clears.
    void copy_watch_main() {
        std::unique_lock<std::mutex> lk(watch_mu_);
        while (!watch_stop_) {
            if (watch_.empty()) {
                watch_cv_.wait(lk, [this] { return watch_stop_ || !watch_.empty(); });
                continue;
            }
            lk.unlock();
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            lk.lock();
            const uint64_t now = adl_us();
            for (size_t i = 0; i < watch_.size();) {
                CopyWatch & w = watch_[i];
                if (ggml_backend_cuda_wp_event_query(w.ev)) {
                    if (w.logged && gate_diag_on()) {
                        std::fprintf(stderr, "COPY_STREAM_CLEARED kind=%s layer=%d slot=%d gen=%llu waited_ms=%.1f\n",
                                     w.kind, w.il, w.slot, (unsigned long long) w.gen,
                                     (double) (now - w.t_rec_us) / 1000.0);
                    }
                    ev_free_.push_back(w.ev);
                    watch_.erase(watch_.begin() + (std::ptrdiff_t) i);
                    continue;
                }
                if (!w.logged && now - w.t_rec_us > 50000) {
                    w.logged = true;
                    if (gate_diag_on()) {
                        std::fprintf(stderr, "COPY_STREAM_WATCH kind=%s layer=%d slot=%d gen=%llu age_ms=%.1f\n",
                                     w.kind, w.il, w.slot, (unsigned long long) w.gen,
                                     (double) (now - w.t_rec_us) / 1000.0);
                    }
                }
                ++i;
            }
        }
    }

    // WP_ASYNC_DECODE_HOST_FLAG publisher. Entries are events on the single in-order pool copy stream, so they complete in
    // FIFO order and only the head is polled. While work is queued the thread spins with yield (latency matters: the gate
    // of this (layer, slot) is usually already waiting); idle, it sleeps on the cv. The store is monotone (max), so a
    // resynchronised generation (end_decode after a timeout) never moves the flag backwards.
    void pub_main() {
        std::unique_lock<std::mutex> lk(pub_mu_);
        while (!pub_stop_) {
            if (pub_q_.empty()) {
                pub_cv_.wait(lk, [this] { return pub_stop_ || !pub_q_.empty(); });
                continue;
            }
            PubEntry e = pub_q_.front();
            lk.unlock();
            if (!ggml_backend_cuda_wp_event_query(e.ev)) {
                const uint64_t now = adl_us();
                if (now - e.t_us > 200000 && pub_stall_logged_ != e.t_us) {
                    pub_stall_logged_ = e.t_us;
                    std::fprintf(stderr, "COPY_STREAM_STALL (host flag) layer=%d slot=%d gen=%llu waited_ms=%llu\n", e.il,
                                 e.slot, (unsigned long long) e.value, (unsigned long long) ((now - e.t_us) / 1000));
                }
                std::this_thread::yield();
                lk.lock();
                continue;
            }
            uint64_t cur = __atomic_load_n(e.word, __ATOMIC_ACQUIRE);
            while (cur < e.value &&
                   !__atomic_compare_exchange_n(e.word, &cur, e.value, false, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {
            }
            if (adl_on()) {
                std::fprintf(stderr, "ADL %llu host_flag_publish il=%d slot=%d gen=%llu lat_us=%llu\n",
                             (unsigned long long) adl_us(), e.il, e.slot, (unsigned long long) e.value,
                             (unsigned long long) (adl_us() - e.t_us));
            }
            copy_event_release(e.ev);
            lk.lock();
            pub_q_.pop_front();
        }
    }

    void pub_stop() {
        {
            std::lock_guard<std::mutex> lk(pub_mu_);
            pub_stop_ = true;
        }
        pub_cv_.notify_all();
        if (pub_thread_.joinable()) {
            pub_thread_.join();
        }
        std::lock_guard<std::mutex> lk(pub_mu_);
        for (const PubEntry & e : pub_q_) {
            copy_event_release(e.ev);
        }
        pub_q_.clear();
    }

    void copy_watch_stop() {
        {
            std::lock_guard<std::mutex> lk(watch_mu_);
            watch_stop_ = true;
        }
        watch_cv_.notify_all();
        if (watch_thread_.joinable()) {
            watch_thread_.join();
        }
    }

    // Called after the watchdog has stopped and before the pool (and its CUDA context) is released.
    void copy_events_free() {
        std::lock_guard<std::mutex> lk(watch_mu_);
        for (const CopyWatch & w : watch_) {
            ggml_backend_event_free(w.ev);
        }
        watch_.clear();
        for (ggml_backend_event_t ev : ev_free_) {
            ggml_backend_event_free(ev);
        }
        ev_free_.clear();
    }

    // HOST gate mode. No flag copy: the copy stream has to finish this prepare's page-ins and table writes before the
    // latch is raised. Bounded wait (200 ms, yield-polled). On a stall nothing is released: the gate times out and the
    // step fails through the latched-failure path, and the watchdog tracks the event until it completes.
    void publish_host_gate(int il, int slot, const void * key, uint64_t value) {
        static std::atomic<uint64_t> n_record_fail{ 0 };
        constexpr uint64_t kStallUs = 200000;
        ggml_backend_event_t ev = copy_event_record();
        if (ev == nullptr) {
            const uint64_t n = ++n_record_fail;
            if (n <= 16 || n % 1000 == 0) {
                std::fprintf(stderr, "wp_local_provider: COPY_STREAM_RECORD_FAILED layer=%d slot=%d gen=%llu "
                             "(no release; gate times out) n=%llu\n", il, slot, (unsigned long long) value,
                             (unsigned long long) n);
            }
            return;
        }
        const uint64_t t0 = adl_us();
        bool done = ggml_backend_cuda_wp_event_query(ev);
        while (!done && adl_us() - t0 < kStallUs) {
            std::this_thread::yield();
            done = ggml_backend_cuda_wp_event_query(ev);
        }
        if (done) {
            copy_event_release(ev);
            ggml_wp_gate_host_release(key, value);
            return;
        }
        std::fprintf(stderr, "COPY_STREAM_STALL layer=%d slot=%d gen=%llu waited_ms=%llu\n", il, slot,
                     (unsigned long long) value, (unsigned long long) ((adl_us() - t0) / 1000));
        if (gate_diag_on() && ggml_backend_cuda_wp_copy_ring_dump != nullptr) {
            // Every op recently enqueued on the copy stream (from 2 before the oldest pending marker), then slot
            // evictions / victim demotes, so the stall can be tied to the first eviction.
            static char ring[24576];
            if (ggml_backend_cuda_wp_copy_ring_dump(ring, sizeof(ring), 64) > 0) {
                std::fprintf(stderr, "COPY_STREAM_STALL copy-stream ring:\n%s", ring);
            }
            if (ggml_backend_cuda_wp_stream_dump != nullptr) {
                static char sbuf[12288];
                if (ggml_backend_cuda_wp_stream_dump(sbuf, sizeof(sbuf)) > 0) {
                    std::fprintf(stderr, "COPY_STREAM_STALL streams:\n%s", sbuf);
                }
            }
            if (wp_evict_diag_dump != nullptr) {
                char evbuf[2048];
                if (wp_evict_diag_dump(evbuf, sizeof(evbuf)) > 0) {
                    std::fprintf(stderr, "COPY_STREAM_STALL evictions:\n%s", evbuf);
                }
            }
        }
        copy_watch_add(ev, "page-in/table", il, slot, value, t0);
    }

    // Startup self-test (WP_ASYNC_ISSUE_DECODE). A host sleep holds the compute stream for kBlockMs. Then a 4 KB H2D and
    // an event go on the copy stream. Independent streams finish well before the blocker ends. If the copy completes only
    // after it (> 50 ms), the copy stream is serialized behind compute: async decode is turned off for the session.
    void async_decode_selftest() {
        constexpr int kBlockMs = 100;
        ggml_backend_t be = pool_->backend();
        if (selftest_ == nullptr || ggml_wp_gate_compute_blocker == nullptr ||
            ggml_backend_cuda_wp_copy_tensor_async == nullptr || ggml_backend_cuda_wp_event_query == nullptr) {
            std::fprintf(stderr, "WP copy stream self-test: skipped (no CUDA/HIP copy-stream hooks)\n");
            return;
        }
        ggml_backend_event_t ev = copy_event_acquire();
        if (ev == nullptr) {
            std::fprintf(stderr, "WP copy stream self-test: skipped (no event)\n");
            return;
        }
        // Pinned source: a pageable async copy would be staged by the runtime and could itself serialize behind the blocker,
        // making the self-test report a blocked copy stream that is really a pageable-copy artifact.
        void * host_pinned = ggml_backend_cuda_host_alloc_coherent != nullptr ? ggml_backend_cuda_host_alloc_coherent(4096) : nullptr;
        std::vector<uint8_t> host_fallback;
        if (host_pinned == nullptr) {
            host_fallback.assign(4096, 0);
        }
        const void * host_src = host_pinned != nullptr ? host_pinned : (const void *) host_fallback.data();
        const uint64_t t0 = adl_us();
        bool ok = ggml_wp_gate_compute_blocker(be, kBlockMs) &&
                  ggml_backend_cuda_wp_copy_tensor_async(be, selftest_, host_src, 0, 4096) &&
                  ggml_backend_cuda_wp_copy_stream_record_event(be, ev);
        bool done = false;
        while (ok && !(done = ggml_backend_cuda_wp_event_query(ev))) {
            if (adl_us() - t0 > 2000000) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        const double lat_ms = (double) (adl_us() - t0) / 1000.0;
        ggml_backend_synchronize(be);   // the blocker has retired before any graph runs
        if (host_pinned != nullptr && ggml_backend_cuda_host_free_coherent != nullptr) {
            ggml_backend_cuda_host_free_coherent(host_pinned);
        }
        copy_event_release(ev);
        if (!ok || !done) {
            std::fprintf(stderr, "WP copy stream self-test: copy did not complete (enqueue=%d done=%d); "
                         "async decode left on\n", (int) ok, (int) done);
            return;
        }
        std::fprintf(stderr, "WP copy stream self-test: 4 KB H2D + event after a %d ms compute blocker, "
                     "latency %.2f ms\n", kBlockMs, lat_ms);
        if (gate_diag_on() && ggml_backend_cuda_wp_stream_note_backend != nullptr && ggml_backend_cuda_wp_stream_dump != nullptr) {
            // Which pair the self-test measured (pool backend's compute stream + its WP copy stream). Production gates
            // park the spine backend's compute stream instead (gate_host entries, registered at the first gate).
            ggml_backend_cuda_wp_stream_note_backend(be, "selftest_pool");
            static char sbuf[12288];
            if (ggml_backend_cuda_wp_stream_dump(sbuf, sizeof(sbuf)) > 0) {
                std::fprintf(stderr, "WP copy stream self-test streams:\n%s", sbuf);
            }
        }
        if (lat_ms > 50.0) {
            std::fprintf(stderr, "WP copy stream is blocked by compute work; async decode disabled\n");
            pipe_local_experts::g_async_decode_blocked.store(true, std::memory_order_relaxed);
        }
    }

    // WP_ASYNC_ISSUE_DECODE: the gate words are fixed after the constructor, so the bind is lock-free.
    bool decode_gate_bind(int il, int slot, pipe_local_experts::decode_gate & out) override {
        // Body in a lambda so the bind result can be logged on every path (WP_ASYNC_DECODE_LOG).
        const bool bound = [&]() -> bool {
        const auto it = decode_gates_.find({ il, slot });
        if (it == decode_gates_.end() || it->second.words == nullptr) {
            return false;
        }
        out.flag       = host_flag_ ? it->second.words + 4 : static_cast<uint64_t *>(it->second.flag->data);
        out.gen_done   = it->second.words + 0;
        out.consumed   = it->second.words + 1;
        out.fail       = it->second.words + 2;
        out.timeout_ms = std::min<int32_t>(ring_timeout_ms_, k_decode_gate_timeout_cap_ms);
        if (out.flag == nullptr) {
            return false;
        }
        // WP_LOCAL_PHASED_RESIDENT: the phased node waits on this gate itself, after its pinned experts. Only for gates
        // whose prepare raises the flag early (host-flag mode with host tables).
        if (res_on_ && host_flag_ && !gate_host_ && phase_async_tables(il, slot) != nullptr) {
            ggml_backend_cuda_wp_phase_bind_gate(pipe_local_experts::phase_key(il, slot), out.flag, out.gen_done,
                                                 out.fail, out.timeout_ms);
            out.internal_gate = true;
        }
        // A graph with this gate was built: its publish prepare (poller) follows, until prepare_signal() clears this.
        it->second.pending.store(true, std::memory_order_release);
        return true;
        }();
        if (adl_on()) {
            std::fprintf(stderr, "ADL %llu decode_gate_bind il=%d slot=%d result=%d\n",
                         (unsigned long long) adl_us(), il, slot, (int) bound);
        }
        return bound;
    }

    // The flag write goes on the pool's copy stream, after prepare()'s page-ins and table writes on that same stream, so
    // the stream order makes them visible before the flag. Nothing is queued on compute_backend: the gate of this
    // (layer, slot) may already be spinning there. The source word is host-pinned; the caller does not write it again
    // until the device has run this copy (the next gen of the same gate follows the previous local node in stream order).
    void prepare_signal(int il, int slot, uint64_t gen, ggml_backend_t compute_backend) override {
        if (adl_on()) {
            std::fprintf(stderr, "ADL %llu prepare_signal il=%d slot=%d gen=%llu\n", (unsigned long long) adl_us(), il,
                         slot, (unsigned long long) gen);
        }
        const auto it = decode_gates_.find({ il, slot });
        if (it == decode_gates_.end() || it->second.words == nullptr || compute_backend == nullptr) {
            return;
        }
        if (gate_diag_on() && ggml_backend_cuda_wp_stream_note_backend != nullptr) {
            // The gate's backend (spine) vs the poller's copy backend (pool): registered once per stream (deduplicated).
            ggml_backend_cuda_wp_stream_note_backend(compute_backend, "gate_backend");
            ggml_backend_cuda_wp_stream_note_backend(pool_->backend(), "poller_pool");
        }
        std::lock_guard<std::mutex> lock(mu_);
        DecodeGate & G = it->second;
        const uint64_t now_us = adl_us();
        // The fail word is NOT consumed here: a timed-out execution latches it and the dispatcher reads it at end_decode
        // (decode_gates_take_failures), so the failure fails that llama_decode instead of being cleared silently.
        // The gate admits flag >= gen_done + 1. gen_done (words[0]) is advanced by the device SIGNAL on every execution
        // of this layer's gated local node. Default (gen_host_on): write the host generation, which the dispatcher advances
        // once per execution, so it does not depend on how far the GPU has progressed when this prepare runs. The snapshot
        // (gen_done + 1, WP_ASYNC_DECODE_GEN_HOST=0 only) is one ahead after a timed-out execution and then passes the gate
        // before its prepare.
        const uint64_t snapshot = __atomic_load_n(G.words + 0, __ATOMIC_ACQUIRE) + 1;
        const uint64_t value    = gen_host_on() ? gen : snapshot;
        uint64_t * src = G.words + 3;
        *src = value;
        G.n_prepares.fetch_add(1, std::memory_order_relaxed);
        G.last_host_gen.store(gen, std::memory_order_relaxed);
        G.last_snapshot.store(snapshot, std::memory_order_relaxed);
        G.last_written.store(value, std::memory_order_relaxed);
        G.last_prepare_us.store(now_us, std::memory_order_relaxed);
        if (gate_host_) {
            // Host mode: no device flag copy. The latch is keyed by the same flag pointer the gate op was built with.
            publish_host_gate(il, slot, it->second.flag->data, value);
        } else if (host_flag_ && phase_async_armed_.erase({ il, slot }) != 0) {
            // WP_LOCAL_PHASED_ASYNC: this prepare's tables and late list are in host-coherent memory already and its late
            // experts are covered by the late flag the copy stream writes. Release the gate now (monotone store).
            uint64_t * w = G.words + 4;
            uint64_t cur = __atomic_load_n(w, __ATOMIC_ACQUIRE);
            while (cur < value && !__atomic_compare_exchange_n(w, &cur, value, false, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {
            }
            if (adl_on()) {
                std::fprintf(stderr, "ADL %llu host_flag_publish_early il=%d slot=%d gen=%llu\n",
                             (unsigned long long) adl_us(), il, slot, (unsigned long long) value);
            }
        } else if (host_flag_) {
            // WP_ASYNC_DECODE_HOST_FLAG: nothing is queued for the flag. An event after this prepare's copy-stream work is
            // handed to the publisher, which stores `value` into words[4] once it completes. The poller does not wait.
            ggml_backend_event_t ev = copy_event_record();
            if (ev == nullptr) {
                static std::atomic<uint64_t> n_fail{ 0 };
                const uint64_t n = ++n_fail;
                if (n <= 16 || n % 1000 == 0) {
                    std::fprintf(stderr, "wp_local_provider: COPY_STREAM_RECORD_FAILED layer=%d slot=%d gen=%llu "
                                 "(no publish; gate times out) n=%llu\n", il, slot, (unsigned long long) value,
                                 (unsigned long long) n);
                }
            } else {
                {
                    std::lock_guard<std::mutex> lk(pub_mu_);
                    pub_q_.push_back(PubEntry{ ev, G.words + 4, value, il, slot, now_us });
                }
                pub_cv_.notify_one();
            }
        } else {
            if (ggml_backend_cuda_wp_copy_tensor_async == nullptr ||
                !ggml_backend_cuda_wp_copy_tensor_async(pool_->backend(), it->second.flag, src, 0, sizeof(uint64_t))) {
                ggml_backend_tensor_set_async(pool_->backend(), it->second.flag, src, 0, sizeof(uint64_t));
            }
            if (gate_diag_on()) {
                // Watchdog: an event after the page-ins, table writes and flag copy of this prepare.
                if (ggml_backend_event_t ev = copy_event_record()) {
                    copy_watch_add(ev, "page-in/table/flag", il, slot, value, adl_us());
                }
            }
        }
        it->second.pending.store(false, std::memory_order_release);
    }

    // WP_ASYNC_DECODE_EARLY_RELEASE: the gate words are fixed after the constructor (decode_block_ is never reallocated), so
    // the lookup is lock-free. The caller acquire-loads the word.
    const uint64_t * decode_gen_done_word(int il, int slot) const override {
        const auto it = decode_gates_.find({ il, slot });
        return it == decode_gates_.end() ? nullptr : it->second.words;
    }

    // WP_ASYNC_ISSUE_DECODE: dispatcher's end_decode (after the compute stream is synchronized). Every gate whose fail word
    // is set timed out: its local node ran on unprepared expert tables. Clears the word, reports (il, slot, gen_done).
    void decode_gates_take_failures(std::vector<decode_gate_failure> & out) override {
        std::lock_guard<std::mutex> lock(mu_);
        for (auto & kv : decode_gates_) {
            DecodeGate & G = kv.second;
            if (G.words == nullptr) {
                continue;
            }
            const uint64_t f = __atomic_exchange_n(G.words + 2, (uint64_t) 0, __ATOMIC_ACQ_REL);
            if (f == 0) {
                continue;
            }
            decode_gate_failure e;
            e.layer    = kv.first.first;
            e.slot     = kv.first.second;
            e.gen_done = __atomic_load_n(G.words + 0, __ATOMIC_ACQUIRE);
            e.fail     = f;
            out.push_back(e);
            static std::atomic<uint64_t> n_to{ 0 };
            const uint64_t n = ++n_to;
            if (n <= 64 || n % 100 == 0) {
                // fail = expect<<32 | observed | bit63 (k_wp_flag_gate encoding).
                std::fprintf(stderr, "GATE_TIMEOUT il=%d slot=%d expect=%llu observed=%llu gen_done_now=%llu "
                             "last_written=%llu host_flag=%llu host_gen_last=%llu snapshot_last=%llu n=%llu\n", e.layer, e.slot,
                             (unsigned long long) ((f >> 32) & 0x7fffffffull), (unsigned long long) (f & 0xffffffffull),
                             (unsigned long long) e.gen_done, (unsigned long long) G.words[3],
                             (unsigned long long) __atomic_load_n(G.words + 4, __ATOMIC_ACQUIRE),
                             (unsigned long long) G.last_host_gen.load(std::memory_order_relaxed),
                             (unsigned long long) G.last_snapshot.load(std::memory_order_relaxed),
                             (unsigned long long) n);
            }
        }
    }

    // True between decode_gate_bind() of (il, slot) and its prepare_signal(): the prepare in between is the poller's
    // publish prepare. Sync prepares (prefill, CPU issue) of the same (il, slot) see false and keep compute ordering.
    bool decode_publish_pending(int il, int slot) const {
        const auto it = decode_gates_.find({ il, slot });
        (void) it;
        return pipe_local_experts::tl_async_decode_prepare && decode_gates_.find({ il, slot }) != decode_gates_.end();
    }

    void release(int il, uint64_t key, ggml_backend_t compute_backend) override {
        std::lock_guard<std::mutex> lock(mu_);
        const auto it = live_.find({ il, key });
        if (it == live_.end()) {
            return;
        }
        const Live live = it->second;
        live_.erase(it);
        --outstanding_[{ il, live.slot }];
        // WP_ASYNC_ISSUE_DECODE: the poller releases the PREVIOUS step's pins of this (layer, slot); that step's GPU
        // work is complete (its publish of this step only exists after the previous step's graph finished). A fence
        // recorded on the compute stream now would sit behind the gate that is spinning for this very prepare, and a
        // copy-stream page-in into the released slot would wait on it until the gate times out. Fence on the copy
        // stream instead (already satisfied).
        pool_->release(live.token, pipe_local_experts::tl_async_decode_prepare ? nullptr : compute_backend);
    }

private:
    // WP_LOCAL_EXPERT_RING=1: static hot set + per-layer prefill ring, arena and offset tables built once.
    // Replaces the arena and the offset tables of every layer; the pool's own arena is unused in this mode,
    // so WP_LOCAL_EXPERT_SLOTS should be small. Throws on any failure (the caller decides).
    // WP_LOCAL_EXPERT_RING=1: the ring lives inside the pool's arena (ExpertPool ring reservation, R * S slots).
    // Pinned pages are used in place; every other owned page streams from the host tier into ring slot L % R.
    // Replaces nothing for decode: the pool arena and the per-chunk tables stay as they are.
    void init_ring(const std::vector<int> & layers) {
        const int R = (int) env_u64_or("WP_LOCAL_RING_SLOTS", 4);
        const uint64_t S = pool_->ring_slot_pages();   // configured or auto (see ExpertPool::create)
        if (S == 0) {
            throw std::runtime_error("WP_LOCAL_EXPERT_RING: the pool did not size the ring slots");
        }
        ring_timeout_ms_ = (int32_t) env_u64_or("WP_LOCAL_RING_TIMEOUT_MS", 10000);
        ring_min_tokens_ = env_u64_or("WP_LOCAL_EXPERT_RING_MIN_TOKENS", 512);
        const int n_expert = pool_->n_expert();

        const wp_expert_pool::RingRegion region = pool_->ring_region();
        if (region.count != R * (int) S) {
            throw std::runtime_error("WP_LOCAL_EXPERT_RING: the pool reserved " + std::to_string(region.count) +
                                     " ring slots, expected WP_LOCAL_RING_SLOTS * WP_LOCAL_RING_SLOT_PAGES = " +
                                     std::to_string(R * (int) S));
        }

        int n_layer = 0;
        for (int il : layers) {
            n_layer = std::max(n_layer, il + 1);
        }
        std::vector<std::vector<wp_expert_pool::OwnedPage>> pages((size_t) n_layer);
        size_t n_pinned = 0;
        for (int il : layers) {
            if (layer(il).n_owned > 0) {
                pages[(size_t) il] = pool_->owned_pages(il);
                for (const auto & pg : pages[(size_t) il]) {
                    n_pinned += pg.resident_offset >= 0 ? 1 : 0;
                }
            }
        }
        if (n_pinned + (size_t) region.count > (size_t) pool_->total_slots()) {
            throw std::runtime_error("WP_LOCAL_EXPERT_RING: pinned pages (" + std::to_string(n_pinned) +
                                     ") + ring slots (" + std::to_string(region.count) + ") exceed the pool's " +
                                     std::to_string(pool_->total_slots()) +
                                     " slots; set WP_EXPERT_PIN_MAX_SLOTS lower (3800 for 5500 total)");
        }
        // region.slot_bytes is the arena slot stride (alignment included); copies still move one page.
        ring_plan_ = wp_local_ring::build_plan(pages, n_expert, R, S, region.first_offset, region.slot_bytes);

        // Static offset tables: one I64 [n_expert] per (layer, role), on the pool's device.
        ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(ggml_backend_get_device(pool_->backend()));
        ggml_init_params params = {
            /* .mem_size = */ ggml_tensor_overhead() * (3 * (size_t) n_layer + 4) + 1024,
            /* .mem_base = */ nullptr,
            /* .no_alloc = */ true,
        };
        ring_ctx_ = ggml_init(params);
        if (ring_ctx_ == nullptr) {
            throw std::runtime_error("WP_LOCAL_EXPERT_RING: cannot allocate table metadata");
        }
        std::vector<ggml_tensor *> tabs((size_t) n_layer * 3, nullptr);
        for (int il : layers) {
            if (layer(il).n_owned == 0) {
                continue;
            }
            for (int r = 0; r < 3; ++r) {
                tabs[(size_t) il * 3 + r] = ggml_new_tensor_1d(ring_ctx_, GGML_TYPE_I64, n_expert);
            }
        }
        ring_off_buf_ = ggml_backend_alloc_ctx_tensors_from_buft(ring_ctx_, buft);
        if (ring_off_buf_ == nullptr) {
            throw std::runtime_error("WP_LOCAL_EXPERT_RING: cannot allocate offset tables");
        }
        for (int il : layers) {
            if (layer(il).n_owned == 0) {
                continue;
            }
            for (int r = 0; r < 3; ++r) {
                ggml_backend_tensor_set(tabs[(size_t) il * 3 + r],
                                        ring_plan_.offsets.data() + ring_plan_.offset_index(il, r, 0),
                                        0, (size_t) n_expert * sizeof(int64_t));
            }
            // The ring reads the pool arena (one buffer), so the arena tensor is the pool's own view.
            ring_tensors_[il] = RingTensors{ arena_, tabs[(size_t) il * 3 + 0], tabs[(size_t) il * 3 + 1],
                                             tabs[(size_t) il * 3 + 2] };
        }

        const int dev_index = wp_hip_ordinal_of(ggml_backend_get_device(pool_->backend()));
        if (dev_index < 0) {
            throw std::runtime_error("wp_local_provider: ring: no HIP ordinal for expert device " + device_name_ +
                                     " (no PCI bus id match)");
        }
        ring_ =std::make_unique<wp_local_ring::RingPager>(
            dev_index, (char *) ggml_backend_buffer_get_base(pool_->arena_buffer()), pool_.get(), ring_plan_, pages,
            (uint64_t) ring_timeout_ms_);
        ring_->start();
        if (dyn_knob_) {
            init_dyn_pin(pages, n_expert);
        }
        const size_t total = (size_t) pool_->total_slots();
        std::fprintf(stderr, "wp_local_provider: ring mode pinned_in_place=%zu ring_slots=%d slot_pages=%llu "
                      "ring_offset=%llu budget: pinned %zu + ring %llu + churn %zu = total %zu\n",
                      n_pinned, R, (unsigned long long) ring_plan_.ring_slot_pages,
                      (unsigned long long) ring_plan_.ring_region_offset, n_pinned,
                      (unsigned long long) (R * ring_plan_.ring_slot_pages),
                      total - n_pinned - (size_t) (R * ring_plan_.ring_slot_pages), total);
    }

    // WP_LOCAL_DYN_PIN decayed decode count of one (layer, expert): value at step t, lazily decayed on read.
    struct DynCount {
        double   c = 0.0;
        uint64_t t = 0;
    };

    // WP_LOCAL_DYN_PIN (ring mode only). Keeps the owned pages (role offsets), the per-(layer, expert) counters, and
    // the first pass point. Called at the end of init_ring.
    void init_dyn_pin(const std::vector<std::vector<wp_expert_pool::OwnedPage>> & pages, int n_expert) {
        ring_pages_ = pages;
        dyn_lowest_layer_ = -1;
        for (const auto & kv : layers_) {   // ascending
            if (kv.second.n_owned == 0) {
                continue;
            }
            if (dyn_lowest_layer_ < 0) {
                dyn_lowest_layer_ = kv.first;
            }
            dyn_count_[kv.first].assign((size_t) n_expert, DynCount{});
        }
        dyn_next_pass_ = dyn_every_;
        dyn_on_ = dyn_lowest_layer_ >= 0;
    }

    // Ring idle: the device has consumed every committed generation (gen_done >= ring_gen_). Acquire load.
    // Step boundary (see pipe-local-experts.h): the GPU is idle and no decode pins are held.
    void step_boundary() override {
        std::lock_guard<std::mutex> lock(mu_);
        // WP_ASYNC_GATE_DIAG=1: one line per 200 steps. Called after the step's GPU sync, so for every gate
        // prepares == gen_done (device SIGNAL count) unless a prepare was skipped or a SIGNAL is missing.
        if (gate_diag_on() && ++gate_diag_steps_ % 200 == 0) {
            uint64_t n_prep = 0, n_done = 0, n_mismatch = 0;
            int first_il = -1, first_slot = -1;
            uint64_t first_prep = 0, first_done = 0, first_host = 0, first_snap = 0;
            for (auto & kv : decode_gates_) {
                if (kv.second.words == nullptr) {
                    continue;
                }
                const uint64_t prep = kv.second.n_prepares.load(std::memory_order_relaxed);
                const uint64_t done = __atomic_load_n(kv.second.words + 0, __ATOMIC_ACQUIRE);
                n_prep += prep;
                n_done += done;
                if (prep != done) {
                    if (n_mismatch == 0) {
                        first_il = kv.first.first;
                        first_slot = kv.first.second;
                        first_prep = prep;
                        first_done = done;
                        first_host = kv.second.last_host_gen.load(std::memory_order_relaxed);
                        first_snap = kv.second.last_snapshot.load(std::memory_order_relaxed);
                    }
                    ++n_mismatch;
                }
            }
            std::fprintf(stderr, "GATE_DIAG steps=%llu gates=%zu prepares=%llu gen_done=%llu mismatch_gates=%llu "
                         "first_mismatch il=%d slot=%d prepares=%llu gen_done=%llu last_host_gen=%llu last_snapshot=%llu\n",
                         (unsigned long long) gate_diag_steps_, decode_gates_.size(), (unsigned long long) n_prep,
                         (unsigned long long) n_done, (unsigned long long) n_mismatch, first_il, first_slot,
                         (unsigned long long) first_prep, (unsigned long long) first_done,
                         (unsigned long long) first_host, (unsigned long long) first_snap);
        }
        try {
            // WP_ASYNC_ISSUE_DECODE: drop the pins whose compute-stream release was deferred (GPU synced, no fence).
            pool_->flush_deferred_releases();
            if (dyn_on_) {
                ++dyn_step_;
                if (dyn_step_ >= dyn_next_pass_ && pending_.empty() && ring_idle() &&
                    !pipe_local_experts::multi_context_seen()) {
                    dyn_next_pass_ = dyn_step_ + dyn_every_;
                    dyn_repin_pass(pool_->backend());
                    ggml_backend_synchronize(pool_->backend());   // the pass's copies complete before the next step
                }
            }
            if (ring_ && ring_lend_knob() && !lending_ && !pipe_local_experts::multi_context_seen() && ring_idle()) {
                pool_->set_ring_lend(true);
                lending_ = true;
            }
        } catch (const std::exception & e) {
            std::fprintf(stderr, "wp_local_provider: step_boundary failed: %s\n", e.what());
        }
    }

    bool ring_idle() const {
        for (const auto & kv : ring_gen_) {
            const uint64_t * done = ring_->gen_done(kv.first);
            if (done == nullptr || __atomic_load_n(done, __ATOMIC_ACQUIRE) < kv.second) {
                return false;
            }
        }
        return true;
    }

    // Decayed value of a counter at step `now` (lazy exponential decay, half-life WP_LOCAL_DYN_PIN_HALFLIFE).
    double dyn_value(const DynCount & d, uint64_t now) const {
        if (d.c <= 0.0) {
            return 0.0;
        }
        return d.c * std::exp2(-(double) (now - d.t) / dyn_halflife_);
    }

    uint64_t dyn_role_off(int il, int e, int r) const {
        for (const wp_expert_pool::OwnedPage & pg : ring_pages_.at((size_t) il)) {
            if (pg.expert == e) {
                return pg.role_off[r];
            }
        }
        throw std::logic_error("wp_local_provider: dyn pin: expert has no owned page");
    }

    // WP_LOCAL_DYN_PIN: one re-pin pass over every local layer. Called from prepare() with mu_ held, the ring idle and
    // no ring work pending. Any error turns the feature off for the rest of the run (decode keeps working).
    void dyn_repin_pass(ggml_backend_t compute) {
        try {
            ++n_dyn_pin_passes_;
            for (const auto & kv : layers_) {
                if (kv.second.n_owned > 0) {
                    dyn_repin_layer(kv.first, compute);
                }
            }
        } catch (const std::exception & e) {
            dyn_on_ = false;
            std::fprintf(stderr, "wp_local_provider: WP_LOCAL_DYN_PIN disabled after error: %s\n", e.what());
        }
    }

    // Pairs the k-th coldest pinned expert with the k-th hottest streamed one; a swap needs
    // count(b) > WP_LOCAL_DYN_PIN_RATIO * count(a). The lists are sorted, so the first failing pair ends the layer.
    void dyn_repin_layer(int il, ggml_backend_t compute) {
        const std::vector<int> & hot = ring_plan_.hot_list[(size_t) il];
        const std::vector<int> & stream = ring_plan_.stream_list[(size_t) il];
        if (hot.empty() || stream.empty()) {
            return;
        }
        const std::vector<DynCount> & cnt = dyn_count_.at(il);
        std::vector<std::pair<double, int>> cold;   // pinned, ascending by count
        std::vector<std::pair<double, int>> warm;   // streamed, descending by count
        for (int e : hot) {
            cold.emplace_back(dyn_value(cnt[(size_t) e], dyn_step_), e);
        }
        for (int e : stream) {
            warm.emplace_back(dyn_value(cnt[(size_t) e], dyn_step_), e);
        }
        std::sort(cold.begin(), cold.end(), [](const std::pair<double, int> & x, const std::pair<double, int> & y) {
            return x.first != y.first ? x.first < y.first : x.second < y.second;
        });
        std::sort(warm.begin(), warm.end(), [](const std::pair<double, int> & x, const std::pair<double, int> & y) {
            return x.first != y.first ? x.first > y.first : x.second < y.second;
        });
        uint64_t swaps = 0;
        for (size_t k = 0; k < cold.size() && k < warm.size() && swaps < dyn_maxswap_; ++k) {
            if (!(warm[k].first > dyn_ratio_ * cold[k].first)) {
                break;
            }
            if (dyn_swap(il, cold[k].second, warm[k].second, compute)) {
                ++swaps;
            }
        }
        if (swaps > 0) {
            dyn_write_tables(il);
        }
    }

    // One swap in layer `il`: pinned `a` leaves VRAM (its bytes stay pinned in the host tier as the ring source),
    // streamed `b` becomes pinned in place. Every throwing lookup runs before the first pool step, so a failure
    // never leaves b pinned without a plan entry. false = nothing changed.
    bool dyn_swap(int il, int a, int b, ggml_backend_t compute) {
        std::vector<int> & hot = ring_plan_.hot_list[(size_t) il];
        std::vector<int> & stream = ring_plan_.stream_list[(size_t) il];
        const auto ia = std::find(hot.begin(), hot.end(), a);
        const auto ib = std::find(stream.begin(), stream.end(), b);
        if (ia == hot.end() || ib == stream.end()) {
            ++n_dyn_pin_skipped_;
            return false;
        }
        uint64_t role_a[3] = { dyn_role_off(il, a, 0), dyn_role_off(il, a, 1), dyn_role_off(il, a, 2) };
        uint64_t role_b[3] = { dyn_role_off(il, b, 0), dyn_role_off(il, b, 1), dyn_role_off(il, b, 2) };
        if (!pool_->dyn_demote(il, a)) {
            ++n_dyn_pin_skipped_;
            return false;
        }
        ++n_dyn_pin_d2h_;
        uint64_t off_b = 0;
        // Lent ring slots must not become the pinned home of b: lending is off for the promotion only (no reclaim),
        // so the victim selector cannot pick a reserved slot. The previous lend state is restored right after.
        const bool lend_was_on = lending_;
        if (lend_was_on) {
            pool_->set_ring_lend(false);
        }
        const bool promoted = pool_->dyn_promote(il, b, compute, &off_b);
        if (lend_was_on) {
            pool_->set_ring_lend(true);
        }
        if (!promoted) {
            pool_->dyn_drop_host(il, a);
            ++n_dyn_pin_skipped_;
            return false;
        }
        if (!pool_->dyn_unpin(il, a)) {
            // a stays pinned with a pinned host copy: the plan below still streams it correctly, only the pin count differs.
            std::fprintf(stderr, "wp_local_provider: dyn pin: could not unpin layer %d expert %d\n", il, a);
        }
        // a takes b's ring position: the streamed list keeps its order, so the ring copy index is unchanged.
        *ib = a;
        *ia = b;
        for (int r = 0; r < 3; ++r) {
            const size_t ob = ring_plan_.offset_index(il, r, b);
            const size_t oa = ring_plan_.offset_index(il, r, a);
            const int64_t ring_pos = ring_plan_.offsets[ob] - (int64_t) role_b[r];
            ring_plan_.offsets[oa] = ring_pos + (int64_t) role_a[r];
            ring_plan_.offsets[ob] = (int64_t) (off_b + role_b[r]);
        }
        ring_->set_stream_list(il, stream);
        ++n_dyn_pin_swaps_;
        return true;
    }

    // Rewrites the three device offset tables of one layer from the plan (same pattern as init_ring).
    void dyn_write_tables(int il) {
        const RingTensors & rt = ring_tensors_.at(il);
        ggml_tensor * tabs[3] = { rt.gate, rt.up, rt.down };
        const size_t bytes = (size_t) pool_->n_expert() * sizeof(int64_t);
        for (int r = 0; r < 3; ++r) {
            ggml_backend_tensor_set(tabs[r], ring_plan_.offsets.data() + ring_plan_.offset_index(il, r, 0), 0, bytes);
        }
        write_res_mask(il);   // WP_LOCAL_PHASED_RESIDENT (no-op when off)
    }

    // Peer matrix over the GPU devices ggml enumerates (probed once, at construction). peer_ok_[i][j]: device i can
    // access device j over P2P (hipDeviceCanAccessPeer). A failed query counts as no access.
    void probe_peers() {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                peer_dev_.push_back(d);
                peer_ord_.push_back(wp_hip_ordinal_of(d));
            }
        }
        const size_t n = peer_dev_.size();
        peer_ok_.assign(n, std::vector<bool>(n, false));
        peer_enabled_.assign(n, std::vector<int8_t>(n, 0));
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < n; ++j) {
                if (i == j) {
                    peer_ok_[i][j] = true;
                } else {
                    peer_ok_[i][j] = wp_dev_can_access(peer_dev_[i], peer_dev_[j]);
                }
            }
        }
        std::fprintf(stderr, "wp_local_provider: peer access (row can access column):\n");
        for (size_t i = 0; i < n; ++i) {
            std::fprintf(stderr, "  %s hip=%d:", ggml_backend_dev_name(peer_dev_[i]), peer_ord_[i]);
            for (size_t j = 0; j < n; ++j) {
                std::fprintf(stderr, " %d", peer_ok_[i][j] ? 1 : 0);
            }
            std::fprintf(stderr, "\n");
        }
    }

    // True when writes into the expert device's memory may be issued on `compute`: no compute backend, a host-side
    // compute backend, the expert device itself, or a GPU that can reach the expert GPU over P2P.
    bool compute_reaches_expert(ggml_backend_t compute) const {
        if (compute == nullptr) {
            return true;
        }
        ggml_backend_dev_t dc = ggml_backend_get_device(compute);
        ggml_backend_dev_t dp = ggml_backend_get_device(pool_->backend());
        if (dc == dp || ggml_backend_dev_type(dc) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            return true;
        }
        int i = -1, j = -1;
        for (size_t k = 0; k < peer_dev_.size(); ++k) {
            i = peer_dev_[k] == dc ? (int) k : i;
            j = peer_dev_[k] == dp ? (int) k : j;
        }
        return i >= 0 && j >= 0 && peer_ok_[(size_t) i][(size_t) j];
    }

    int peer_index(ggml_backend_dev_t d) const {
        for (size_t k = 0; k < peer_dev_.size(); ++k) {
            if (peer_dev_[k] == d) {
                return (int) k;
            }
        }
        return -1;
    }

    // Writes from compute into expert memory need P2P compute -> expert. Enables it once per pair (hipDeviceEnablePeerAccess
    // on the compute ordinal; already-enabled counts as success). false = not available; peer_enabled_ caches the result.
    bool ensure_peer_enabled(ggml_backend_dev_t dc, ggml_backend_dev_t dp) {
        const int i = peer_index(dc), j = peer_index(dp);
        if (i < 0 || j < 0 || peer_ord_[(size_t) i] < 0 || peer_ord_[(size_t) j] < 0) {
            return false;
        }
        if (peer_ord_[(size_t) i] == peer_ord_[(size_t) j]) {
            return true;   // same physical GPU: no P2P needed
        }
        std::lock_guard<std::mutex> lk(peer_mu_);
        int8_t & st = peer_enabled_[(size_t) i][(size_t) j];
        if (st != 0) {
            return st > 0;
        }
        st = -1;
#if defined(GGML_USE_HIP)
        int prev = 0;
        if (hipGetDevice(&prev) != hipSuccess || hipSetDevice(peer_ord_[(size_t) i]) != hipSuccess) {
            (void) hipGetLastError();
            return false;
        }
        const hipError_t e = hipDeviceEnablePeerAccess(peer_ord_[(size_t) j], 0);
        st = (e == hipSuccess || e == hipErrorPeerAccessAlreadyEnabled) ? 1 : -1;
        (void) hipGetLastError();   // clears the sticky error (already enabled is success)
        (void) hipSetDevice(prev);
#endif
        if (st < 0) {
            std::fprintf(stderr, "wp_local_provider: cannot enable peer access %s -> %s; expert writes go on the expert device\n",
                         ggml_backend_dev_name(dc), ggml_backend_dev_name(dp));
        }
        return st > 0;
    }

    // Backend that issues writes into the expert device's memory: compute when it reaches the expert GPU (peer access
    // ensured), otherwise the expert device's own backend. The caller orders compute after those writes (order_compute_after).
    ggml_backend_t table_writer(ggml_backend_t compute) {
        if (!compute_reaches_expert(compute)) {
            return pool_->backend();
        }
        if (compute == nullptr) {
            return nullptr;
        }
        ggml_backend_dev_t dc = ggml_backend_get_device(compute);
        ggml_backend_dev_t dp = ggml_backend_get_device(pool_->backend());
        if (dc == dp || ggml_backend_dev_type(dc) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            return compute;
        }
        return ensure_peer_enabled(dc, dp) ? compute : pool_->backend();
    }

    // Makes `compute` wait for the work queued so far on `writer` (no-op when both are the same backend).
    void order_compute_after(ggml_backend_t writer, ggml_backend_t compute) {
        if (writer == nullptr || compute == nullptr || writer == compute) {
            return;
        }
        ggml_backend_event_t ev = copy_event_acquire();
        if (ev == nullptr) {
            ggml_backend_synchronize(writer);   // no event: host waits, so compute cannot read early
            return;
        }
        ggml_backend_event_record(ev, writer);
        ggml_backend_event_wait(compute, ev);
        copy_event_release(ev);
    }

    // Prefill only (n_tokens >= WP_LOCAL_PREFETCH_MIN_TOKENS): page in the next local layer's owned experts
    // while this layer computes. Budget = min(WP_LOCAL_PREFETCH_MAX_PAGES, unpinned slots); unpinned_slots()
    // already excludes every pin of a live prepare, so the prefetch never takes a pinned slot. Hottest first,
    // then ascending id. Called with mu_ held. Failure is non-fatal: the prepare has pinned its own pages.
    void prefetch_next(int il, int64_t n_tokens) {
        if (prefetch_max_pages_ == 0 || n_tokens < (int64_t) prefetch_min_tokens_) {
            return;
        }
        auto next = layers_.upper_bound(il);
        while (next != layers_.end() && next->second.n_owned == 0) {
            ++next;
        }
        if (next == layers_.end()) {
            return;
        }
        const int nl = next->first;
        const size_t budget = std::min<size_t>((size_t) prefetch_max_pages_, pool_->unpinned_slots());
        if (budget == 0) {
            ++n_prefetch_no_budget_;
            return;
        }
        std::vector<std::pair<uint64_t, int>> cand;
        cand.reserve(next->second.owned_list.size());
        for (int e : next->second.owned_list) {
            cand.emplace_back(pool_->heat(nl, e), e);
        }
        std::stable_sort(cand.begin(), cand.end(),
                         [](const std::pair<uint64_t, int> & a, const std::pair<uint64_t, int> & b) {
                             return a.first > b.first;
                         });
        std::vector<int> experts;
        for (size_t i = 0; i < cand.size() && i < budget; ++i) {
            experts.push_back(cand[i].second);
        }
        try {
            ++n_prefetch_calls_;
            pool_->prefetch(nl, experts, 1);   // accepted count is in the pool stats (n_prefetch_submitted)
        } catch (const std::exception & e) {
            ++n_prefetch_errors_;
            if (n_prefetch_errors_ <= 4) {
                std::fprintf(stderr, "wp_local_provider: prefetch layer %d failed: %s\n", nl, e.what());
            }
        }
    }

    // WP_PREDICT_ALL_LAYERS stats line source (read on the graph thread between steps; counters are graph-thread owned).
    void predict_stats(uint64_t & cover_req, uint64_t & cover_hit, uint64_t & none_at_prepare,
                       uint64_t & pf_hit) const override {
        cover_req      = pred_cover_req_;
        cover_hit      = pred_cover_hit_;
        none_at_prepare = pred_none_at_prepare_;
        pf_hit         = pool_ ? pool_->stats().n_prefetch_hit : 0;
    }

    // Predictor prefetch (pipe_local_experts::provider). Callable from any predictor thread (WP_PREDICT_THREADS > 1):
    // every body below runs under mu_, which also serialises it with prepare() and the other predictor threads.
    // The layers_ map is only mutated during init, before any predictor thread starts, so has_layer() reads it unlocked.
    size_t prefetch_experts(int il, const std::vector<int32_t> & experts) override {
        if (dt_on_) {
            return 0;   // WP_LOCAL_DEVTABLE: decode never pages in on the critical path; nothing to prefetch for
        }
        std::lock_guard<std::mutex> lock(mu_);
        try {
            const auto it = layers_.find(il);
            if (it == layers_.end()) {
                return 0;
            }
            const LayerState & L = it->second;
            const int n_expert = pool_->n_expert();
            std::vector<uint8_t> seen((size_t) n_expert, 0);
            std::vector<int> list;
            for (int32_t e : experts) {
                if (e < 0 || e >= n_expert || !L.owned[(size_t) e] || seen[(size_t) e]) {
                    continue;
                }
                seen[(size_t) e] = 1;
                list.push_back(e);
            }
            const size_t cap = std::min<size_t>((size_t) predict_prefetch_max_, pool_->unpinned_slots());
            if (list.size() > cap) {
                list.resize(cap);
            }
            if (list.empty()) {
                return 0;
            }
            if (pred_pin_on_) {
                // Keep at most one pending prediction per layer. The older one was never consumed by a prepare,
                // so no GPU work reads its slots: releasing it on the backend is safe.
                ++pred_pin_calls_;
                auto & pins = pred_pins_[il];
                for (const PredPin & old : pins) {
                    pool_->release(old.t, pool_->backend());
                    ++pred_pin_replaced_;
                }
                pins.clear();
                try {
                    const wp_expert_pool::Token t = pool_->prefetch_pin(il, list);
                    pins.push_back(PredPin{ t, list });
                    ++pred_pin_tokens_;
                } catch (...) {
                    ++pred_pin_errors_;
                    return 0;
                }
                return list.size();
            }
            ++n_pred_prefetch_calls_;
            const size_t n = pool_->prefetch(il, list, 1);
            n_pred_prefetch_submitted_ += n;
            return n;
        } catch (...) {
            ++n_prefetch_errors_;
            return 0;
        }
    }

    const LayerState & layer(int il) const {
        const auto it = layers_.find(il);
        if (it == layers_.end()) {
            throw std::invalid_argument("wp_local_provider: layer is not moe_v1");
        }
        return it->second;
    }
    LayerState & layer(int il) {
        return const_cast<LayerState &>(static_cast<const wp_local_provider *>(this)->layer(il));
    }
    const LayerState & layer_const(int il) const { return layer(il); }

    static void check_slot(int slot) {
        if (slot < 0 || slot >= pipe_local_experts::k_total_offset_slots) {
            throw std::invalid_argument("wp_local_provider: offset slot out of range");
        }
    }
    const OffsetSet & off_set(int il, int slot) const {
        check_slot(slot);
        return layer(il).off[slot];
    }

    std::unique_ptr<ExpertPool>  pool_;
    std::unique_ptr<wp_local_ring::RingPager> ring_;   // non-null only in ring mode (WP_LOCAL_EXPERT_RING=1)
    wp_local_ring::Plan          ring_plan_;
    ggml_context *               ring_ctx_ = nullptr;
    ggml_backend_buffer_t        ring_off_buf_ = nullptr;
    struct RingTensors {
        ggml_tensor * arena = nullptr;
        ggml_tensor * gate  = nullptr;
        ggml_tensor * up    = nullptr;
        ggml_tensor * down  = nullptr;
    };
    struct Pending {
        uint64_t consumers = 0;      // arms of the layer in the graph being built
        bool     last_armed = false; // one of them is the layer's last consumer (its SIGNAL advances gen_done)
    };
    std::map<int, RingTensors>   ring_tensors_;
    std::map<int, uint64_t>      ring_gen_;          // last generation committed per layer (monotone)
    // Process-wide ring token (ring_try_acquire/ring_release). Owner = the dispatcher of the context that may arm and
    // commit ring work; released = its batch was issued, the token moves once the ring is idle.
    // WP_LINK_CODEC_A=fp8: per-layer mirror of h_a_gu on the spine GPU (built on first use, graph build thread).
    struct SpineHa {
        ggml_context *        ctx = nullptr;
        ggml_backend_buffer_t buf = nullptr;
        ggml_tensor *         t   = nullptr;
    };
    std::mutex                   spine_ha_mu_;
    std::map<int, SpineHa>       spine_ha_;
    std::mutex                   ring_tok_mu_;
    const void *                 ring_owner_ = nullptr;
    bool                         ring_owner_released_ = false;
    std::set<const void *>       ring_denied_keys_;   // graph results last built without the ring token (mu_)
    std::map<int, Pending>       pending_;           // arms of the graph being built, per layer
    // committed consumer count per layer, per graph result (key); what ring_rearm_last restores
    std::map<const void *, std::map<int, uint64_t>> plan_;
    uint64_t                     ring_min_tokens_ = 512;
    int32_t                      ring_timeout_ms_ = 10000;
    std::string                  owner_;
    std::string                  device_name_;
    std::vector<ggml_backend_dev_t> peer_dev_;             // GPU devices (probe_peers)
    std::vector<int>             peer_ord_;                // their HIP ordinals, -1 = unknown
    std::vector<std::vector<bool>> peer_ok_;               // peer_ok_[i][j]: device i reaches device j
    std::vector<std::vector<int8_t>> peer_enabled_;        // ensure_peer_enabled: 0 unknown, 1 enabled, -1 failed
    std::mutex                   peer_mu_;
    int                          slots_ = 0;
    ggml_context *               ctx_ = nullptr;
    ggml_backend_buffer_t        mask_buf_ = nullptr;
    ggml_tensor *                arena_ = nullptr;
    std::map<int, LayerState>    layers_;
    // WP_ASYNC_ISSUE_DECODE: per (layer, slot) gate. flag = device I64 [1]; words = 4 words of decode_block_.
    struct DecodeGate {
        ggml_tensor * flag  = nullptr;
        uint64_t *    words = nullptr;
        std::atomic<bool> pending{ false };   // set by decode_gate_bind, cleared by prepare_signal
        // WP_ASYNC_GATE_DIAG counters (written by prepare_signal on the poller, read by step_boundary on the graph thread).
        std::atomic<uint64_t> n_prepares{ 0 };       // prepare_signal calls for this gate
        std::atomic<uint64_t> last_host_gen{ 0 };    // gen argument of the latest prepare_signal
        std::atomic<uint64_t> last_snapshot{ 0 };    // value of gen_done + 1 read by the latest prepare_signal
        std::atomic<uint64_t> last_written{ 0 };     // value actually written to the flag by the latest prepare_signal
        std::atomic<uint64_t> last_prepare_us{ 0 };  // steady-clock time of the latest prepare_signal
    };
    std::map<std::pair<int, int>, DecodeGate>   decode_gates_;
    uint64_t                                    gate_diag_steps_ = 0;   // step_boundary calls (diag rate limit)
    uint64_t *                                  decode_block_ = nullptr;   // host-pinned coherent, freed in ~
    size_t                       owned_pages_ = 0;
    size_t                       local_layers_ = 0;

    std::mutex                                 mu_;
    // WP_ASYNC_ISSUE_DECODE copy-stream events (see copy_event_acquire / copy_watch_main).
    bool                                       gate_host_ = false;    // GGML_CUDA_FLAG_GATE_MODE=host
    bool                                       host_flag_ = false;    // WP_ASYNC_DECODE_HOST_FLAG (device gate modes)
    struct PubEntry {
        ggml_backend_event_t ev;
        uint64_t *           word;    // words[4] of the gate
        uint64_t             value;
        int                  il;
        int                  slot;
        uint64_t             t_us;
    };
    std::mutex                                 pub_mu_;
    std::condition_variable                    pub_cv_;
    std::deque<PubEntry>                       pub_q_;       // guarded by pub_mu_
    bool                                       pub_stop_ = false;
    uint64_t                                   pub_stall_logged_ = 0;   // publisher thread only
    std::thread                                pub_thread_;
    ggml_tensor *                              selftest_ = nullptr;   // 4 KB scratch for async_decode_selftest()
    struct CopyWatch {
        ggml_backend_event_t ev;
        const char *         kind;
        int                  il;
        int                  slot;
        uint64_t             gen;
        uint64_t             t_rec_us;
        bool                 logged;
    };
    std::mutex                                 watch_mu_;
    std::condition_variable                    watch_cv_;
    std::vector<CopyWatch>                     watch_;        // outstanding events (guarded by watch_mu_)
    std::vector<ggml_backend_event_t>          ev_free_;      // reusable events (guarded by watch_mu_)
    uint64_t                                   watch_dropped_ = 0;
    bool                                       watch_stop_ = false;
    std::thread                                watch_thread_;
    struct Live {
        Token token;
        int   slot;
        int   origin;   // pipe_local_experts::prep_origin of the prepare (diagnostics)
        int   layer;
    };
    // WP_ASYNC_GATE_DIAG=1: on an ensure_resident failure, print the live prepares by origin and by layer.
    void dump_live_by_origin(const char * why) const {
        static const char * const names[pipe_local_experts::PREP_ORIGIN_COUNT] = {
            "sync_cpu", "decode_early", "decode_pinkey" };
        uint64_t by_origin[pipe_local_experts::PREP_ORIGIN_COUNT] = {};
        std::map<int, uint64_t> by_layer;
        for (const auto & kv : live_) {
            const int o = kv.second.origin;
            if (o >= 0 && o < pipe_local_experts::PREP_ORIGIN_COUNT) {
                ++by_origin[o];
            }
            ++by_layer[kv.second.layer];
        }
        std::fprintf(stderr, "LIVE_PREP_DUMP %s: live=%zu", why, live_.size());
        for (int o = 0; o < pipe_local_experts::PREP_ORIGIN_COUNT; ++o) {
            std::fprintf(stderr, " %s=%llu", names[o], (unsigned long long) by_origin[o]);
        }
        std::fprintf(stderr, " | by_layer:");
        for (const auto & kv : by_layer) {
            std::fprintf(stderr, " L%d=%llu", kv.first, (unsigned long long) kv.second);
        }
        std::fprintf(stderr, "\n");
    }
    std::map<std::pair<int, uint64_t>, Live>   live_;
    std::map<std::pair<int, int>, int>         outstanding_;   // (layer, slot) -> prepares not yet released
    uint64_t                                   n_prepare_ = 0;
    uint64_t                                   n_prepare_empty_ = 0;
    PhaseBlk *                                 phase_blocks_ = nullptr;   // WP_LOCAL_PHASED (coherent host memory)
    std::thread                                refill_thread_;            // WP_EXPERT_VICTIM_RESERVE
    std::mutex                                 refill_mu_;
    std::condition_variable                    refill_cv_;
    bool                                       refill_req_  = false;
    bool                                       refill_stop_ = false;
    StageBlk *                                 stage_blocks_ = nullptr;   // WP_LOCAL_PHASED_STAGES (coherent, parallel)
    uint64_t *                                 copy_prog_    = nullptr;   // WP_LOCAL_PHASED_STAGES progress word
    int32_t                                    n_stages_     = 0;
    uint64_t                                   n_staged_prep_ = 0;        // prepares with >= 1 early-landing stage
    std::map<int32_t, size_t>                  phase_index_;
    uint64_t                                   n_phased_ = 0;
    uint64_t                                   n_phased_async_ = 0;
    std::set<std::pair<int, int>>              phase_async_armed_;   // mu_: armed async prepares awaiting prepare_signal
    int64_t *                                  phase_tables_ = nullptr;   // WP_LOCAL_PHASED_ASYNC (coherent host)
    std::map<int32_t, size_t>                  phase_tab_index_;
    uint64_t                                   n_phase_fallback_ = 0;
    uint64_t                                   n_slot_overlap_ = 0;
    // WP_LOCAL_RING_LEND (default off): decode lends the reserved ring slots to the pool. lending_ is true while the
    // pool has them lent; ring_commit reclaims them before any ring copy.
    bool                                       lending_ = false;
    uint64_t                                   ring_lend_reclaims_ = 0;
    // WP_LOCAL_PREFETCH_MIN_TOKENS (256): prepares with fewer tokens do not prefetch.
    // WP_LOCAL_PREFETCH_MAX_PAGES (300): per-prepare page cap; 0 turns prefetch off.
    uint64_t                                   prefetch_min_tokens_ = env_u64_or("WP_LOCAL_PREFETCH_MIN_TOKENS", 256);
    uint64_t                                   prefetch_max_pages_  = env_u64_or("WP_LOCAL_PREFETCH_MAX_PAGES", 300);
    uint64_t                                   n_prefetch_calls_ = 0;
    uint64_t                                   n_prefetch_no_budget_ = 0;
    uint64_t                                   n_prefetch_errors_ = 0;
    // WP_LOCAL_PREDICT_PREFETCH_MAX (48): per-call cap of prefetch_experts(); the pool's unpinned slots cap it too.
    uint64_t                                   predict_prefetch_max_ = env_u64_or("WP_LOCAL_PREDICT_PREFETCH_MAX", 48);
    uint64_t                                   n_pred_prefetch_calls_ = 0;
    uint64_t                                   n_pred_prefetch_submitted_ = 0;
    // WP_LOCAL_PREDICT_PIN=1 (default off, read once): prefetch_experts() pins and starts copies via
    // ExpertPool::prefetch_pin() instead of the speculative prefetch. At most one pending token per layer.
    const bool                                 pred_pin_on_ = env_u64_or("WP_LOCAL_PREDICT_PIN", 0) != 0;
    struct PredPin {
        wp_expert_pool::Token   t;
        std::vector<int>        experts;   // the list passed to prefetch_pin()
    };
    std::map<int, std::vector<PredPin>>        pred_pins_;   // layer -> pending prediction pins (mu_)
    uint64_t                                   pred_pin_calls_ = 0;
    uint64_t                                   pred_pin_tokens_ = 0;
    uint64_t                                   pred_pin_errors_ = 0;
    uint64_t                                   pred_pin_replaced_ = 0;     // released in prefetch_experts (not consumed)
    uint64_t                                   pred_pin_consumed_ = 0;     // tokens consumed by prepare
    uint64_t                                   pred_cover_req_ = 0;        // distinct experts requested by consuming prepares
    uint64_t                                   pred_cover_hit_ = 0;        // of those, present in the consumed prediction(s)
    uint64_t                                   pred_none_at_prepare_ = 0;  // prepares (pin on) with no pending prediction
    // WP_LOCAL_DYN_PIN (default off, read once). Active only in ring mode (dyn_on_, set by init_dyn_pin).
    const bool                                 dyn_knob_ = env_u64_or("WP_LOCAL_DYN_PIN", 0) != 0;
    const uint64_t                             dyn_every_ = env_u64_or("WP_LOCAL_DYN_PIN_EVERY", 10);
    const double                               dyn_halflife_ = env_f64_or("WP_LOCAL_DYN_PIN_HALFLIFE", 200.0);
    const uint64_t                             dyn_maxswap_ = env_u64_or("WP_LOCAL_DYN_PIN_MAXSWAP", 8);
    const double                               dyn_ratio_ = env_f64_or("WP_LOCAL_DYN_PIN_RATIO", 1.5);
    bool                                       dyn_on_ = false;
    int                                        dyn_lowest_layer_ = -1;   // steps are the prepares of this layer
    uint64_t                                   dyn_step_ = 0;
    uint64_t                                   dyn_next_pass_ = 0;
    std::map<int, std::vector<DynCount>>       dyn_count_;               // [layer][expert]
    std::vector<std::vector<wp_expert_pool::OwnedPage>> ring_pages_;     // role offsets, set by init_dyn_pin
    uint64_t                                   n_dyn_pin_passes_ = 0;
    uint64_t                                   n_dyn_pin_swaps_ = 0;
    uint64_t                                   n_dyn_pin_d2h_ = 0;
    uint64_t                                   n_dyn_pin_skipped_ = 0;
};

std::unique_ptr<wp_local_provider> make_from_env() {
    const char * manifest   = env_or_null("WP_LOCAL_EXPERT_MANIFEST");
    const char * descriptor = env_or_null("WP_LOCAL_EXPERT_DESCRIPTOR");
    const char * slots_s    = env_or_null("WP_LOCAL_EXPERT_SLOTS");
    const char * placement  = env_or_null("WP_LOCAL_EXPERT_PLACEMENT");
    const char * owner      = env_or_null("WP_LOCAL_EXPERT_OWNER");
    if (manifest == nullptr || descriptor == nullptr || slots_s == nullptr ||
            placement == nullptr || owner == nullptr) {
        throw std::runtime_error(
            "WP_LOCAL_EXPERT_OWNER requires WP_LOCAL_EXPERT_MANIFEST, WP_LOCAL_EXPERT_DESCRIPTOR, "
            "WP_LOCAL_EXPERT_SLOTS and WP_LOCAL_EXPERT_PLACEMENT");
    }
    const int slots = std::atoi(slots_s);
    if (slots <= 0) {
        throw std::runtime_error("WP_LOCAL_EXPERT_SLOTS must be a positive integer");
    }
    const char * device = env_or_null("WP_LOCAL_EXPERT_DEVICE");
    const char * pdef   = env_or_null("WP_LOCAL_EXPERT_PLACEMENT_DEFAULT");

    // No device name is hardcoded: with one GPU in the process that GPU is the expert device; with several the
    // choice is config (WP_LOCAL_EXPERT_DEVICE), since which GPU may host the arena depends on the P2P direction.
    std::string device_default;
    if (device == nullptr) {
        std::vector<std::string> gpus;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                gpus.push_back(ggml_backend_dev_name(d));
            }
        }
        if (gpus.size() != 1) {
            std::string list;
            for (const std::string & g : gpus) {
                list += (list.empty() ? "" : ", ") + g;
            }
            throw std::runtime_error("WP_LOCAL_EXPERT_DEVICE is required unless exactly one GPU is visible (found " +
                                     std::to_string(gpus.size()) + ": " + list + ")");
        }
        device_default = gpus[0];
    }

    wp_expert_pool::Config cfg;
    cfg.manifest         = manifest;
    cfg.descriptor       = descriptor;
    cfg.device           = device != nullptr ? std::string(device) : device_default;
    cfg.slots            = slots;
    cfg.host_tier_bytes  = parse_bytes_env("WP_LOCAL_EXPERT_HOST_TIER_BYTES");   // 0 = WP_EXPERT_HOST_TIER_BYTES
    cfg.placement_file   = placement;
    cfg.placement_owner  = owner;
    cfg.placement_default = pdef != nullptr && std::string(pdef) == "1";
    const char * ring_env = env_or_null("WP_LOCAL_EXPERT_RING");
    if (ring_env != nullptr && std::string(ring_env) == "1") {
        cfg.ring_slots           = env_u64_or("WP_LOCAL_RING_SLOTS", 4);
        cfg.ring_slot_pages      = env_u64_or("WP_LOCAL_RING_SLOT_PAGES", 0);   // 0 = auto (pool computes it)
        cfg.ring_slot_margin     = env_u64_or("WP_LOCAL_RING_SLOT_MARGIN", 8);
    }

    std::unique_ptr<ExpertPool> pool = ExpertPool::create(cfg);
    std::unique_ptr<wp_local_provider> p(new wp_local_provider(std::move(pool), owner, cfg.device, slots));
    std::fprintf(stderr, "wp_local_provider: owner=%s device=%s slots=%d owned_pages=%zu local_layers=%zu "
                  "arena_bytes=%zu\n",
                  p->owner().c_str(), p->device_name().c_str(), p->slots(), p->owned_pages(),
                  p->local_layers(), p->arena_bytes());
    return p;
}

std::unique_ptr<wp_local_provider> g_provider;

} // namespace

namespace wp_expert_pool {

bool install_local_provider_from_env() {
    if (env_or_null("WP_LOCAL_EXPERT_OWNER") == nullptr) {
        return false;
    }
    if (g_provider) {
        return true;
    }
    g_provider = make_from_env();
    pipe_local_experts::set_provider(g_provider.get());
    return true;
}

} // namespace wp_expert_pool
