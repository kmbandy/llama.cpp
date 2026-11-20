// wp-local-ring.h - prefill ring for the local expert provider (WP_LOCAL_EXPERT_RING=1, default off).
//
// Layout inside the POOL's arena (one buffer, so the ML8 node takes one arena tensor): the hot set is the set of
// pages the pool pins in VRAM (used in place, never moved while pinned), and the ring is R x S slots carved out
// of the arena at pool construction (ExpertPool ring reservation). Streamed pages of layer L go to ring slot
// L % R. Offsets are fixed at load (Plan::offsets). The pager copies a layer's streamed pages from the host tier
// on its copy stream and posts a device flag; the consumer's SIGNAL node releases the slot. No host ids.
// Prefill only: decode needs the ids path, which this layout does not provide.
//
// Source of the copies: the pool's host tier (every owned page is resident there at startup), borrowed per page
// and released when the copy's event completes. No disk reads, no staging buffers.
//
// Pure planning (build_plan) has no GPU dependency. RingPager is HIP-only (stub elsewhere).

#pragma once

#include "wp-expert-pool.h"

#include <cstdint>
#include <vector>

namespace wp_local_ring {

struct Plan {
    int      n_layer = 0;            // layer ids are [0, n_layer); layers without pages stay empty
    int      n_expert = 0;
    int      ring_slots = 0;         // R
    uint64_t page_bytes = 0;         // P, bytes copied per expert page (all three roles)
    uint64_t slot_stride = 0;        // bytes between consecutive arena slots (>= P; alignment padding included)
    uint64_t ring_slot_pages = 0;    // S: slot pages per ring slot (the reserved region holds R * S)
    uint64_t ring_region_offset = 0; // byte offset of the ring region inside the pool arena
    std::vector<std::vector<int>>   hot_list;      // [layer] pinned expert ids (used in place), ascending
    std::vector<std::vector<int>>   stream_list;   // [layer] streamed expert ids (owned, not pinned), ascending
    // [layer][role][expert] byte offset from the pool arena base to the role blob. 0 for experts not owned.
    std::vector<int64_t>            offsets;

    size_t offset_index(int layer, int role, int expert) const {
        return ((size_t) layer * 3 + (size_t) role) * (size_t) n_expert + (size_t) expert;
    }
    uint64_t ring_base(int layer) const {
        return ring_region_offset + (uint64_t) (layer % ring_slots) * ring_slot_pages * slot_stride;
    }
};

// pages[layer] = owned pages of that layer (ExpertPool::owned_pages), ascending expert. Pages with
// resident_offset >= 0 are pinned in the pool arena and used in place. The others stream into ring slot
// layer % R at ring_region_offset. Throws on mixed page sizes, device_size != size, a streamed layer larger
// than S, or a pinned page overlapping the ring region.
Plan build_plan(const std::vector<std::vector<wp_expert_pool::OwnedPage>> & pages, int n_expert,
                int ring_slots, uint64_t ring_slot_pages, uint64_t ring_region_offset, uint64_t slot_stride);

// Host-side pager. request() is called on commit; the thread is the only user of the copy stream.
class RingPager {
public:
    // arena_base: device base of the arena (Plan layout). pool: source of the host-tier pages (must outlive
    // the pager). timeout_ms: bound on a slot wait before the pager fails.
    RingPager(int device, char * arena_base, wp_expert_pool::ExpertPool * pool, const Plan & plan,
              const std::vector<std::vector<wp_expert_pool::OwnedPage>> & pages, uint64_t timeout_ms);
    ~RingPager();
    RingPager(const RingPager &) = delete;
    RingPager & operator=(const RingPager &) = delete;

    void start();

    // Queue the streamed pages of `layer` for generation gen (>= 1, non-decreasing per layer). consumers: number of
    // SIGNAL nodes that consume this generation (all arms of the layer in the committed graph).
    // srcs: one resolved copy source per stream_list[layer] entry, in order (ExpertPool::resolve_ring_source, driver
    // thread). The pager copies from them and hands the pins/borrows back through take_released().
    void request(int layer, uint64_t gen, uint64_t consumers,
                 std::vector<wp_expert_pool::ExpertPool::RingSource> srcs);

    // Copy sources whose copies have completed; the driver thread releases them (ExpertPool::release_ring_source).
    struct Released {
        int layer;
        int expert;
        wp_expert_pool::ExpertPool::RingSource src;
    };
    std::vector<Released> take_released();

    // WP_LOCAL_DYN_PIN: replaces the streamed list of `layer` (same length; entry i is ring slot position i). Only
    // while no request of the layer is queued or copying (the provider checks the ring is idle).
    void set_stream_list(int layer, const std::vector<int> & list);

    uint64_t *  flag(int layer) const;          // device uint64: last generation copied for layer
    uint64_t *  consumed(int ring_slot) const;  // host-pinned uint64: SIGNAL count of the slot (cumulative)
    uint64_t *  fail_latch() const;             // host-pinned uint64: 1 once a device GATE timed out or the pager failed
    uint64_t *  gen_done(int layer) const;      // host-pinned coherent uint64: committed executions of layer (device SIGNAL + 1)
    bool        failed() const;

    void stop();   // drains the queue, joins the thread. Idempotent.

private:
    struct Impl;
    Impl * impl_ = nullptr;
};

} // namespace wp_local_ring
