// wp-expert-pool.h - in-process expert slot pool for one owner shard (moe_v1 layout).
// Builds no ggml graph. The spine computes local experts with ggml_ml8_moe_ffn itself.
// Implementation: wp-expert-worker.cpp, namespace wp_expert_pool. Single driver thread.

#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace wp_expert_pool {

struct Config {
    std::filesystem::path manifest;                 // shard manifest (worker --manifest)
    std::filesystem::path descriptor;               // descriptor (worker --descriptor)
    std::string           device;                   // ggml device name (WP_LOCAL_EXPERT_DEVICE); must be a GPU the compute GPU can reach
    int                   slots = 0;                // resident expert slots
    uint64_t              host_tier_bytes = 0;      // 0 = WP_EXPERT_HOST_TIER_BYTES env
    std::filesystem::path placement_file;           // empty = no placement file
    std::string           placement_owner;          // required with placement_file
    bool                  placement_default = false;
    // WP_LOCAL_EXPERT_RING: R ring slots of S pages each, carved out of this pool's arena (ring_slots = 0: no ring,
    // and the pool is constructed exactly as before). ring_slot_pages = 0 computes S from the pin file, the pin
    // budget, the class cap and the placement (see ExpertPool::create), plus ring_slot_margin pages.
    uint64_t              ring_slots = 0;
    uint64_t              ring_slot_pages = 0;
    uint64_t              ring_slot_margin = 8;
};

// Contiguous ring region inside the pool's single arena buffer (ExpertPool::ring_region()).
struct RingRegion {
    uint64_t first_offset = 0;   // byte offset from the arena base
    uint64_t slot_bytes   = 0;   // bytes per slot (one expert page)
    int      count        = 0;   // slots
};

struct Stats {
    uint64_t n_ensure = 0;              // ensure_resident calls
    uint64_t n_experts_requested = 0;   // experts passed to ensure_resident
    uint64_t n_resident_hit = 0;        // already resident, no page-in
    uint64_t n_pagein = 0;              // page-ins issued by ensure_resident
    uint64_t n_host_hit = 0;            // page-ins served from the host RAM tier
    uint64_t bytes_h2d = 0;             // bytes issued H2D by ensure_resident
    uint64_t n_prefetch_submitted = 0;  // speculative page-ins accepted by prefetch
    uint64_t n_prefetch_refused = 0;    // prefetch calls refused (cap or empty)
    uint64_t n_spec_pageins = 0;        // speculative page-ins completed
    uint64_t n_prefetch_hit = 0;        // prefetched pages a demand later used (landed, then promoted)
    uint64_t n_prefetch_evicted = 0;    // prefetched pages evicted before any demand use
    uint64_t n_live_tokens = 0;         // ensure_resident tokens not yet released
    uint64_t n_pred_pin = 0;            // prefetch_pin calls that returned a token
    uint64_t n_pred_pin_pagein = 0;     // page-ins issued by prefetch_pin
    uint64_t n_ring_lend_dropped = 0;   // valid pages dropped from reserved ring slots by ring_reclaim (WP_LOCAL_RING_LEND)
    uint64_t n_zc = 0;                  // WP_LOCAL_ZEROCOPY_MISS: misses served by pointing the kernel at pinned host memory
    uint64_t n_zc_fill = 0;             // zero-copy misses for which an async VRAM fill was accepted
    uint64_t n_zc_refused = 0;          // misses that could not go zero-copy (not RAM-resident / unmappable / size / cap) and paged in
};

// Offset-table sets per layer (one per in-flight issue op: slot = row group * 2 + chunk). Must equal
// pipe_local_experts::k_offset_slots.
constexpr int kOffsetSlots = 32;   // = pipe_local_experts::k_total_offset_slots (4 contexts x 8)

// Device tables, I64 [n_expert], indexed by GLOBAL expert id.
// Value = byte offset of the expert's role blob from the arena base.
// Entries for experts not requested by the last ensure_resident of the same slot are stale; the router masks them.
struct OffsetTables {
    ggml_tensor * off_gate = nullptr;
    ggml_tensor * off_up   = nullptr;
    ggml_tensor * off_down = nullptr;
};

// Pin-set handle from ensure_resident. 0 is invalid.
using Token = uint64_t;

// One owned routed-expert page of a moe_v1 layer, for the ring pager (ExpertPool::owned_pages). The blob bytes
// [offset, offset + size) are the device image when device_size == size (raw moe_v1, no radiance repack).
struct OwnedPage {
    int      expert = -1;
    std::string blob;
    uint64_t offset = 0;
    uint64_t size = 0;
    uint64_t device_size = 0;
    uint64_t role_off[3] = { 0, 0, 0 };   // device offset of gate, up, down inside the page image
    uint64_t heat = 0;
    // Pinned (resident in the pool arena at pool creation): byte offset of the page image in the arena. -1 = not.
    int64_t  resident_offset = -1;
};

// Per-layer rotation data from the expert files (the spine does not load routed-expert sidecars).
struct LayerRotation {
    int n_ff = 0;
    int rot_a_gu = 1, rot_b_gu = 1, rot_a_dn = 1, rot_b_dn = 1;
    // GGML_ML8_ROTATION_KIND_*. Block-hadamard (2) needs op_params[10/11] = 2 on the ML8 node.
    int rot_kind_gu = 0, rot_kind_dn = 0;
    ggml_tensor * h_a_gu = nullptr;     // resident Kronecker factor (kind 1), else nullptr
    ggml_tensor * h_a_dn = nullptr;
};

class ExpertPool {
public:
    // Same config and env path as the worker (Worker ctor). Throws std::runtime_error.
    static std::unique_ptr<ExpertPool> create(const Config & cfg);

    ~ExpertPool();
    ExpertPool(const ExpertPool &) = delete;
    ExpertPool & operator=(const ExpertPool &) = delete;

    // Single moe_v1 arena device buffer. Non-owning.
    ggml_backend_buffer_t arena_buffer() const;
    // Pool backend. Its copy stream records the page-in events.
    ggml_backend_t backend() const;

    int  n_expert() const;
    int  n_embd() const;                // all moe_v1 layers must match
    int  n_ff() const;
    bool layer_is_moe_v1(int layer) const;

    // Throws if the layer is not moe_v1 or slot is out of range. Valid for the pool lifetime.
    OffsetTables offset_tables(int layer, int slot) const;

    // Page in and pin `experts` of `layer`. Host waits for reads only.
    // Enqueues on `compute`: waits for the copy events, then the offset-table update.
    // Writes the offset tables of `slot` only. Put the layer's ggml_ml8_moe_ffn after this call on the same compute stream.
    // n_tokens > 1 marks a prefill ubatch.
    // WP_LOCAL_ZEROCOPY_MISS=1 (default off; sync compute-stream decode only, n_tokens <= WP_LOCAL_ZEROCOPY_MAX_TOKENS,
    // default 4): an expert that is not in a VRAM slot but is RAM-resident in the host arena gets table entries that
    // point the kernel straight at the pinned host blobs (arena-relative offset = host_dev_ptr - arena_base, wrapping
    // int64; the kernel adds it back). No page-in is awaited for it. An async VRAM fill (spec page-in) is queued for
    // reuse unless WP_LOCAL_ZEROCOPY_FILL=0. The host entries stay borrowed until release() fences them on `compute`.
    // copy_stream: the waits and the table writes go on the pool backend's copy stream instead of `compute`
    // (`compute` may then be nullptr). Used by the decode gate path, where `compute` holds a spinning gate.
    // WP_LOCAL_PHASED (phase_events != nullptr, compute-stream path only, ignored with copy_stream): NO wait is enqueued on
    // `compute`. The events that wait would have used are appended to *phase_events (valid until release(token)), and
    // the experts of `experts` that are not safe to read before those waits (page-ins of this call, hits on a copy still
    // in flight) are appended to *phase_late. The caller must make the consumer wait on every event before it reads a
    // late expert (the phased GGML_OP_ML8_MOE_FFN does it mid-op). Table writes are enqueued on `compute` as usual.
    Token ensure_resident(int layer, const std::vector<int> & experts,
                          ggml_backend_t compute, int slot, int n_tokens = 1, bool copy_stream = false,
                          std::vector<ggml_backend_event_t> * phase_events = nullptr,
                          std::vector<int> * phase_late = nullptr,
                          int64_t * host_tables = nullptr,
                          std::vector<uint64_t> * phase_late_seq = nullptr);
    // phase_late_seq (WP_LOCAL_PHASED_STAGES, compute-stream phased path): parallel to *phase_late, the copy-progress
    // value after which that expert has landed (0 = unknown: wait for all of this call's copies).
    // WP_LOCAL_PHASED_STAGES: host-coherent word the pool's copy stream advances (hipStreamWriteValue64, monotone) after
    // every copy-stream page-in. nullptr = off. Set once, before any prepare.
    void set_copy_progress_word(uint64_t * word);
    // WP_EXPERT_VICTIM_RESERVE=N (default off): pre-select the victims of the next demand batch (call off the critical
    // path, serialized with ensure_resident). Counters: demand batches served from the reserve / that rescanned.
    void     refill_victim_reserve();
    uint64_t victim_reserve_used() const;
    uint64_t victim_reserve_missed() const;
    uint64_t victim_reserve_busy() const;   // candidates skipped at take time (consumer fence / copy pending)
    // host_tables (WP_LOCAL_PHASED async, copy_stream only): [3][n_expert] host-coherent offset tables (gate, up, down).
    // The entries of `experts` are written there instead of to the device tables of `slot`, and phase_late gets the
    // experts not safe to read before the copy-stream work of this call (page-ins, in-flight hits).

    // Pin and page in `experts` of `layer` without touching any compute stream (no offset tables, no compute waits).
    // Returns a Token held in the live set (0 if nothing needed paging and nothing was pinned is NOT allowed: always return a valid token
    // when experts is non-empty, so the caller can release it). Host waits for reads only (same as ensure_resident).
    Token prefetch_pin(int layer, const std::vector<int> & experts);
    // Make `compute` wait for the copies of a prefetch_pin token (no-op for an unknown token).
    void wait_token_copies(Token token, ggml_backend_t compute);

    // Speculative page-ins. depth > 0 is a layer-ahead submit. Returns accepted count.
    size_t prefetch(int layer, const std::vector<int> & experts, uint32_t depth = 0);

    // Slots no pin holds (live ensure_resident pins are excluded). Upper bound for a prefetch budget.
    size_t unpinned_slots() const;
    // Demand/LFU heat of an expert page (seeded from the pin file). Ordering hint for prefetch.
    uint64_t heat(int layer, int expert) const;

    // Drops the pins. No host sync: records one last-use event on `compute` after the consumer and
    // fences every released slot on it; the copy stream waits on that fence before overwriting a slot.
    // `compute` must be on arena_buffer()'s device.
    void release(Token token, ggml_backend_t compute);
    // WP_ASYNC_ISSUE_DECODE: drops the pins that release() deferred (a compute-stream release with async decode on
    // records no fence). Call only after the compute backend is synchronized. Provider step_boundary() calls it.
    void flush_deferred_releases();

    // Moe_v1 layers of the catalog, ascending.
    std::vector<int> moe_layers() const;
    // Experts of `layer` this pool's placement owns (and has a page for), ascending.
    std::vector<int> owned_experts(int layer) const;
    // Same set as owned_experts(), with the file location and device layout of each page. Throws if not moe_v1.
    std::vector<OwnedPage> owned_pages(int layer) const;
    // Ring region reserved at construction (count 0 when no ring was requested).
    RingRegion ring_region() const;
    // S: pages per ring slot as reserved (configured or computed in create()). 0 without a ring.
    uint64_t ring_slot_pages() const;
    // Slots in the arena (usable, after pads).
    int total_slots() const;
    // WP_LOCAL_RING_LEND: let decode page-ins use the reserved ring slots as cache slots (off by default).
    void set_ring_lend(bool on);
    // Before a ring (prefill) commit: invalidates every page held in a reserved slot. Returns the number dropped.
    // Throws std::runtime_error (nothing changed) if a reserved slot is pinned.
    size_t ring_reclaim();
    // Host-tier borrow of one page's raw bytes (device image), for the ring copy. Holds the page until
    // release_page(). false if the page is not resident. Non-const: takes the host arena lock.
    bool borrow_page(int layer, int expert, const void ** src, uint64_t * handle);
    void release_page(int layer, int expert, uint64_t handle);

    // WP_LOCAL_DYN_PIN re-pin swap steps (provider mu_ held, ring idle). A swap of cold pinned `a` for hot streamed `b`:
    //   dyn_demote(a) -> dyn_promote(b) -> dyn_unpin(a); on a failed promote: dyn_drop_host(a).
    // dyn_demote: copies a pinned, idle slot into a pinned host-tier entry (the slot stays pinned). Never evicts.
    bool dyn_demote(int layer, int expert);
    // dyn_promote: pages b into an evictable slot and pins it; drops b's host-tier copy. *arena_offset = slot offset.
    bool dyn_promote(int layer, int expert, ggml_backend_t compute, uint64_t * arena_offset);
    // dyn_unpin: a's slot becomes an ordinary cache slot. Its host-tier copy stays pinned (ring source).
    bool dyn_unpin(int layer, int expert);
    // Rollback of dyn_demote: drops the host-tier copy of a page whose slot stays pinned.
    void dyn_drop_host(int layer, int expert);

    // Ring copy source of one streamed page, resolved on the pool's driver thread (ring commit).
    // kind 0: host-tier borrow (src/handle). kind 1: VRAM slot pinned for the copy (slot/offset, arena-relative).
    // kind 2: in neither place. Release with release_ring_source() once the copy has completed.
    struct RingSource {
        int         kind   = 2;
        const void * src   = nullptr;
        uint64_t    handle = 0;
        size_t      slot   = 0;
        uint64_t    offset = 0;
    };
    RingSource resolve_ring_source(int layer, int expert);
    void       release_ring_source(int layer, int expert, const RingSource & s);
    // WP_LOCAL_DEVTABLE: static device-table entries of every owned expert of `layer` (arrays of n_expert(); entries of
    // experts not owned are left untouched). A page pinned in a VRAM slot gets its slot offset (+ role device offset);
    // every other owned page is made RAM-resident in the host tier (read from its blob if needed), borrowed for the
    // pool's lifetime (never evicted) and gets the arena-relative offset of its device-mapped pinned host blob
    // (wrapping int64, as WP_LOCAL_ZEROCOPY_MISS). Call before any prepare. Throws std::runtime_error on any failure
    // (host tier full, unmappable host arena, radiance layout, misaligned blob).
    struct DevtableCounts {
        uint64_t vram = 0;        // entries pointing at a pinned VRAM slot
        uint64_t host = 0;        // entries pointing at a pinned host blob
        uint64_t host_read = 0;   // of those, pages read from disk into the host tier here
    };
    // host_for_pinned (WP_LOCAL_DEVTABLE_WT_ALL): pinned pages get a host copy borrowed too (their entries stay on
    // the slot), so the mover can evict them like any cache resident.
    void devtable_entries(int layer, int64_t * gate, int64_t * up, int64_t * down, DevtableCounts & counts,
                          bool host_for_pinned = false);
    // WP_LOCAL_DEVTABLE_CACHE: the pinned host image of a page devtable_entries() borrowed, when it can be copied
    // byte-for-byte into a VRAM slot (host image == device image). role_off: device offset of gate, up, down in it.
    // home: the arena-relative in-place host entries (gate, up, down); pinned_off: its pinned slot offset or -1.
    bool devtable_host_page(int layer, int expert, const void ** src, uint64_t * bytes, uint64_t role_off[3],
                            int64_t home[3], int64_t * pinned_off) const;
    // WP_LOCAL_DEVTABLE_CACHE: takes up to max_n idle arena slots (capacity >= min_capacity) away from the pool for good,
    // leaving it `keep` of them. Returns their arena byte offsets. Call before any prepare.
    std::vector<uint64_t> devcache_claim(size_t max_n, size_t keep, uint64_t min_capacity);
    // WP_LOCAL_DEVTABLE_WT_PINNED (background reader thread; thread-safe against the graph thread): borrows a host copy
    // of a pinned-origin page, reading it from its blob into the host tier when absent (*read_disk). Waits at most
    // timeout_ms for tier room. false = not possible now (no room, read error, not copyable, already held).
    bool devtable_backfill(int layer, int expert, const void ** src, uint64_t * bytes, uint64_t role_off[3],
                           int64_t home[3], bool * read_disk, uint64_t timeout_ms);
    // Drops a devtable_backfill copy (the tier may evict it). Only for a page no device table points at.
    void devtable_release_host(int layer, int expert);
    uint64_t host_tier_resident_bytes() const;

    // Rotation data for `layer` (rot_kind_* and h_a per role). Throws if the layer is not moe_v1.
    LayerRotation rotation(int layer) const;
    size_t arena_bytes() const;

    Stats stats() const;

private:
    ExpertPool();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// WP_LOCAL_PREP_TIMERS=1 (default off): cumulative ensure_resident phase timers as one line (count/ms per
// phase), with a leading space. Empty string when the knob is off.
std::string prep_timers_summary();

// Installs a wp_local_provider built from WP_LOCAL_EXPERT_* env (wp-local-provider.cpp) as the
// process-global pipe_local_experts provider. No-op (returns false) unless WP_LOCAL_EXPERT_OWNER is set.
// Call before the model and context (and so the graphs) are created. Throws std::runtime_error.
bool install_local_provider_from_env();

} // namespace wp_expert_pool
