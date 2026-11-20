#pragma once

// HostTier - optional pinned/pageable host RAM cache for weight pages.
//
// Enabled only when WP_HOST_BUDGET_BYTES > 0. The allocator bookkeeping is
// plain C++: exact-size free lists, a bump high-water cursor, and an LRU over
// resident page indices. Backend-specific allocation is confined to init() /
// shutdown() so the slab/LRU behavior is unit-testable without a GPU.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace wp {

class GpuTransport;

class HostTier {
public:
    HostTier() = default;
    ~HostTier();

    HostTier(const HostTier &)             = delete;
    HostTier & operator=(const HostTier &) = delete;

    // hip_ordinal: HIP/CUDA device ordinal (not a ggml backend-device index)
    bool init(size_t budget_bytes, int hip_ordinal, GpuTransport * transport = nullptr);
    void shutdown();

    // Opaque identifier for one specific entry generation. Assigned when the
    // entry is created (store() / store_from_device()) and never reused, so
    // it distinguishes the exact instance a borrow() call saw from any later
    // entry that happens to reuse the same page_idx (e.g. after an
    // erase()+re-store() while the original was still borrowed). release()
    // uses it to decrement the exact generation the caller borrowed, never a
    // different one that happens to share the page_idx.
    using BorrowHandle = uint64_t;
    static constexpr BorrowHandle kInvalidBorrowHandle = 0;

    // `speculative` marks this entry as a PREDICTION rather than a page the
    // GPU has actually used. Only the host prefetcher passes true.
    //
    // Without this distinction the tier keeps one flat LRU in which a
    // mispredicted prefetch that lands sits at the MRU end -- ahead of a
    // victim page the GPU demonstrably touched -- and evicts it. The
    // confidence gate (WP_HOST_PREFETCH_MIN_CONF) limits how many bad
    // predictions get IN, but cannot change their priority once resident.
    // This is structurally the same defect as VRAM gate 3 (2026-07-27), where
    // harvest promoted every speculative page the instant its read landed.
    //
    // Landing is NOT use: a speculative entry is promoted to non-speculative
    // only by a genuine demand hit in lookup()/borrow(). Enable the
    // eviction-order half with set_speculative_tier(true).
    bool store(int page_idx, const void * src_bytes, size_t n, bool speculative = false);
    // Copy a resident page into caller-owned storage. The copy is completed
    // while holding mu_, so a concurrent store/erase cannot reclaim the arena
    // slot before the caller consumes the bytes. `n` must equal the page size.
    bool lookup(int page_idx, void * dst_bytes, size_t n);

    // Zero-copy borrow: hand back a pointer directly into the arena instead
    // of copying. `n` must equal the page size, exactly as lookup() requires.
    // On a hit, increments the entry's borrow refcount (so eviction skips it
    // until every borrow is released), touches the LRU (same as lookup()),
    // and returns that entry's generation handle in `handle_out`. Returns
    // false on any miss (absent page or size mismatch); `src_out` and
    // `handle_out` are left untouched in that case and the caller must fall
    // through to a fresh read exactly as a lookup() miss does today.
    //
    // Every successful borrow() MUST be paired with a release() of the
    // SAME (page_idx, handle) pair -- the pointer handed back is only valid
    // for the arena's lifetime while that specific borrow is outstanding.
    // See release() below and the borrow/release design at
    // docs/superpowers/specs/2026-07-25-hosttier-zerocopy-promotion-design.md.
    bool borrow(int page_idx, const void ** src_out, size_t n, BorrowHandle * handle_out);

    // Release a borrow taken by borrow(). `handle` must be the exact value
    // borrow() returned; it disambiguates the entry to decrement from any
    // OTHER entry that may now occupy the same page_idx (a re-store() while
    // the original was still borrowed creates a new, distinguishable
    // generation -- see erase_resident_()/pending_ below). Decrements that
    // entry's borrow refcount; if it reaches zero and the entry was retired
    // while borrowed, completes the deferred slot reclamation now. A stale or
    // already-fully-released handle is a no-op.
    void release(int page_idx, BorrowHandle handle);

    // Store a page whose bytes live in DEVICE memory (D2H copy into the arena).
    // The exclusive victim path: a VRAM slot being evicted is moved to RAM.
    // Returns false if the tier is disabled or the copy fails.
    bool store_from_device(int page_idx, const void * device_bytes, size_t n);

    // How to copy device bytes into the arena. MUST be set by the owner when
    // the pool is anything other than a raw-addressable HIP/CUDA allocation:
    // a Vulkan pool "pointer" is a sentinel base plus an offset, so the
    // built-in hipMemcpy fallback would issue a device copy from an address
    // that does not exist. With no reader set and no HIP/CUDA build,
    // store_from_device refuses rather than guessing.
    //
    // page_idx is the tier key for the page being stored, and the reader MUST
    // resolve which device memory to read from IT, not from src_device: on
    // Vulkan every standalone buffer's base is the SAME sentinel, so
    // src_device collides across slots and pointer-matching D2H's whichever
    // slot happens to match first. That exact bug shipped 604-of-605 wrong
    // pages per run on a Vulkan device (2026-08-06, WP_EXPERT_TIER_VERIFY).
    // src_device is retained for raw-addressable pools and sanity checks.
    using DeviceReader = std::function<bool(
        void * dst_host, const void * src_device, size_t n, int page_idx)>;
    void set_device_reader(DeviceReader reader) { device_reader_ = std::move(reader); }

    // Remove a page from the tier (used when it is promoted back to VRAM, so a
    // page never lives in both tiers).
    void erase(int page_idx);

    // When on, evict_one_lru_() drains the speculative tier before touching
    // any victim entry. Off by default so the tier stays byte-identical.
    void   set_speculative_tier(bool on);

    // *** RESERVE part of the arena for speculative landings. ***
    //
    // set_speculative_tier() only fixes eviction ORDER, and order is no help
    // when the arena is already full of victims: acquire_slot_ then evicts a
    // victim to seat a prediction (or fails), so a demand-heavy run drives
    // speculative residency to zero and prefetch lands nothing. That is
    // exactly what the sliced rig measured -- host_landed stuck at 0 against a
    // 3 GiB tier saturated by demand experts.
    //
    // With a non-zero spec budget the arena is HARD-PARTITIONED by bytes:
    // speculative entries may occupy at most spec_budget_bytes, victims at
    // most budget - spec_budget. Neither can starve the other, so a landing
    // always has somewhere to go and a victim is never evicted by a guess.
    // 0 (default) keeps the single shared pool and the old behaviour.
    //
    // A promotion (a guess a demand hit confirmed) moves those bytes from the
    // speculative side to the victim side, which can leave the victim side
    // transiently over its cap; the next victim store evicts it back down.
    void   set_spec_budget(size_t spec_budget_bytes);
    size_t spec_budget_bytes() const;
    size_t spec_used_bytes()   const;
    size_t   speculative_count()          const;
    uint64_t speculative_evicted_unused() const;  // predictions thrown away unused
    uint64_t speculative_promotions()     const;  // predictions a demand hit confirmed

    bool   is_initialized() const;
    size_t budget_bytes()   const;
    size_t used_bytes()     const;
    size_t high_water()     const;
    size_t resident_count() const;
    bool   backend_pinned() const;
    bool   mlocked()        const;
    bool   contains(int page_idx) const;

private:
    struct Resident {
        size_t       offset       = 0;
        size_t       bytes        = 0;
        int          borrow_count = 0;  // outstanding borrow()s; blocks eviction while > 0
        BorrowHandle gen          = kInvalidBorrowHandle;  // this entry's generation id
        bool         speculative  = false; // prefetched prediction, not yet demand-used
    };

    // Which side of the partition an eviction may take from. Any preserves
    // the historic behaviour (spec-first when set_speculative_tier is on).
    enum class EvictScope { Any, SpecOnly, VictimOnly };

    bool acquire_slot_(int page_idx, size_t n, bool speculative, size_t & offset_out);
    bool evict_one_lru_(EvictScope scope = EvictScope::Any);
    size_t spec_cap_() const;      // bytes speculative entries may hold
    size_t victim_cap_() const;    // bytes victim entries may hold
    size_t victim_bytes_() const;  // used_bytes_ - spec_bytes_, floored at 0
    void erase_resident_(int page_idx);
    void promote_(Resident & r);   // demand hit clears speculative; landing does not
    void touch_lru_(int page_idx);
    void reclaim_(const Resident & r);

    uint8_t * arena_       = nullptr;
    size_t    budget_bytes_ = 0;
    size_t    used_bytes_   = 0;
    size_t    high_water_   = 0;
    bool      backend_pinned_ = false;
    GpuTransport * transport_ = nullptr;
    bool      transport_pinned_ = false;
    DeviceReader device_reader_;
    bool      mlocked_        = false;

    // Speculative (prefetched-but-unused) sub-tier. spec_count_ is maintained
    // incrementally at every site that can create, promote, or remove a
    // speculative entry.
    bool      spec_tier_      = false;
    size_t    spec_count_     = 0;
    // Reservation. spec_budget_ == 0 means one shared pool (historic).
    // spec_bytes_ is maintained at every site that creates, promotes, evicts
    // or erases a speculative entry -- the same discipline as spec_count_.
    size_t    spec_budget_    = 0;
    size_t    spec_bytes_     = 0;
    uint64_t  spec_evicted_unused_ = 0;
    uint64_t  spec_promotions_     = 0;

    // Monotonically increasing, never reused. Assigned to a new Resident's
    // `gen` at the moment it is created (store()/store_from_device()), so a
    // re-stored page's entry is a distinguishably different generation from
    // whatever this page_idx's previous entry was.
    BorrowHandle next_gen_ = kInvalidBorrowHandle + 1;

    std::unordered_map<int, Resident> resident_;
    std::unordered_map<size_t, std::vector<size_t>> free_lists_;
    // LRU order: front = least recently used, back = most recently used.
    // lru_pos_ gives O(1) access to a page's node so touch/erase never scan.
    std::list<int> lru_;
    std::unordered_map<int, std::list<int>::iterator> lru_pos_;
    // Entries retired (erase()'d, or displaced by a re-store of the same
    // page_idx) while still borrowed. Removed from resident_/lru_ immediately
    // -- so contains() goes false and a re-store gets a fresh slot with no
    // aliasing -- but their arena slot is withheld from free_lists_ until
    // every outstanding borrow_count on them is released(). Keyed by the
    // entry's OWN generation handle, not by page_idx: page_idx can collide
    // with whatever new entry now occupies resident_[page_idx], but a
    // generation handle never does, which is exactly what lets release()
    // find the exact entry a borrow() call saw with no ambiguity.
    std::unordered_map<BorrowHandle, Resident> pending_;
    mutable std::mutex mu_;
};

}  // namespace wp
