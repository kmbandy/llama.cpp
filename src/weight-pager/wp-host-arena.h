#pragma once

// HostArena - fixed-stride pinned host RAM tier for weight pages.
//
// Replaces wp-host-tier's variable-size free-list arena with a fixed-stride
// slot allocator: every entry is exactly `entry_bytes` (the largest catalog
// page size), so there is no fragmentation and no free-list bucketing --
// slot N's address is always base + N * entry_bytes within its chunk. This
// is pure C++ bookkeeping; the caller supplies the allocator/deallocator so
// the slab/LRU/state-machine behavior is unit-testable without a GPU (the
// pinned host allocation itself is a later task's concern).
//
// State machine per entry: Free -> Reading -> Resident -> Free. A page is
// reserved (Free -> Reading) by begin_read(), which hands back a pointer to
// write into; finish_read() lands it (-> Resident) or discards it (-> Free)
// depending on whether the read succeeded. Resident entries are read via
// borrow()/release(), which do NOT change state -- they just refcount so an
// outstanding borrow blocks eviction.
//
// Two LRU lists partition Resident, unpinned entries: `spec_lru_` holds
// speculative (prefetched-but-unused) entries, `lru_` holds demand entries.
// Eviction always drains spec_lru_ first so a misprediction never displaces
// a page the caller actually demanded. Pinned entries live in neither list
// (pin() removes the entry from its LRU) so LRU eviction never considers
// them. Reading entries are also in neither list.
//
// freq_admission only: a third list, `reject_lru_`, holds demand landings
// that lost the admission comparison in admit_landed_locked_ (2026-09-25
// revision -- see the block comment above that function in the .cpp). These
// pages are genuinely resident (a caller can still borrow() one; a hit
// promotes it into lru_ exactly like a confirmed speculative page promotes
// out of spec_lru_) but disposable: eviction drains reject_lru_ ahead of
// lru_ (after spec_lru_), so a rejected landing's own eventual replacement
// almost never has to touch a page that actually won admission. Empty and
// unused whenever freq_admission is false.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace wp {

class HostArena {
public:
    using Handle = uint64_t;                       // entry generation, never reused
    static constexpr Handle kInvalidHandle = 0;
    enum class State : uint8_t { Free, Reading, Resident };

    struct Config {
        size_t budget_bytes    = 0;    // total arena bytes (rounded DOWN to whole entries)
        size_t entry_bytes     = 0;    // fixed stride = largest catalog page size
        size_t chunk_bytes     = (size_t) 1 << 30;   // allocation granularity
        int    spec_frac_pct   = 25;   // max % of entries that may be speculative
        int    pinned_cap_pct  = 90;   // max % of entries that may be pinned
        int    read_inflight_max = 16; // max entries in Reading at once
        // Retention cap, separate from budget_bytes: a release()/finish_read()
        // that leaves a Resident, unborrowed, unpinned entry pool over this
        // many bytes trims LRU (speculative first) down to it, in the same
        // locked call. 0 (default) frees an entry the instant nothing holds
        // it -- the pre-arena StagingPool behaviour, byte-for-byte. Pinned
        // bytes never count against this cap.
        size_t tier_bytes      = 0;
        // Frequency-gated admission (WP_HOST_TIER_POLICY=freq_admit in the
        // worker). Default false: byte-for-byte the plain-LRU behaviour
        // above. See the block comment above admit_landed_locked_() in the
        // .cpp for the policy itself and why plain LRU gets ~0 hit rate on
        // a cyclic sweep bigger than the tier.
        bool   freq_admission  = false;
        // Count-min sketch shape backing freq_admission. sketch_width_ is
        // per-row counters (rows fixed at kSketchRows); ~0 memory either way
        // (4 * 65536 bytes at the default) but exposed for the unit tests
        // to exercise aging on a small sketch without a slow test.
        size_t sketch_width    = 65536;
        // WP_HOST_TIER_POLICY=lfu in the worker. Default false: byte-for-byte
        // plain LRU. When true, the demand lru_ eviction step picks the
        // LOWEST sketch estimate among the first lfu_sample evictable
        // entries from the LRU (oldest) end instead of the front, for ALL
        // demand traffic (prefill and decode); admission is never gated
        // (every landing is MRU as in plain LRU). Shares freq_admission's
        // sketch, recorded at the same demand-access points; mutually
        // exclusive with freq_admission at the worker's env parse.
        bool   lfu_eviction    = false;
        size_t lfu_sample      = 16;
        // Sketch aging period override (records between halvings) for lfu.
        // 0 = the default derived in init() (max(8 * entries, 4096)).
        uint64_t lfu_age_period = 0;
        // WP_HOST_TIER_PROTECT_DEMAND in the worker. Default false: byte-
        // for-byte unchanged (see test_freq_admission_off_speculative_can_
        // still_evict_demand). When true, narrows a SPECULATIVE begin_read's
        // reservation-time eviction fallback to EvictScope::SpecOrReject
        // (never Any) EVEN WHEN freq_admission IS OFF -- i.e. it is the same
        // fix begin_read_locked_'s "THE BUG THE LIVE 2026-09-25 RUN FOUND"
        // comment already applies, just no longer coupled to freq_admission.
        // Motivation: under continuous prefetch (WP_PREFILL_LAYER_AHEAD=1 +
        // WP_EXPERT_SPEC_PAGEIN=1, the live production config -- see
        // a local worker-launch script), spec_lru_ churns constantly and
        // routinely empties for a moment; with freq_admission off (its
        // default) that fallback is EvictScope::Any, which evicts from lru_
        // (the DEMAND list) -- an unconfirmed speculative guess evicting a
        // CONFIRMED, possibly-about-to-be-reused demand page. That silently
        // caps n_host_hit near 0 regardless of tier size or admission
        // policy, independent of the freq_admission-specific thrashing
        // admit_landed_locked_ addresses. This knob fixes ONLY the
        // reservation-time eviction scope; it does not gate WHERE a landed
        // page goes (admit_landed_locked_ / insert_mru_locked_ are
        // untouched), so a demand page still lands and evicts plain-LRU as
        // before -- this only stops a *speculative* reservation from being
        // the one to evict it.
        bool   protect_demand_from_spec = false;
        // WP_EXPERT_CPU_TIER_PF_QUARANTINE in the worker. Default false:
        // byte-for-byte the behaviour above (spec_frac_pct cap on LANDED
        // speculative bytes). When true, every speculative reservation is a
        // "quarantined" entry: it counts against pf_quarantine_pct of the
        // tier from begin_read() onward (Reading included, so N concurrent
        // prefetch readers cannot overshoot the cap by their in-flight
        // count), it lands in spec_lru_ (cold end of eviction order, oldest
        // first), and once the quarantine is full a new speculative
        // reservation can only evict the oldest evictable quarantined entry
        // (never a confirmed page) or is refused. A demand borrow()/pin()
        // confirms the entry out of the quarantine.
        bool   pf_quarantine     = false;
        int    pf_quarantine_pct = 10;   // % of the tier (tier_bytes/entry_bytes, else all entries)
        // WP_HOST_ARENA_SPEC_PROTECT_PCT in the worker. Default 0 = off,
        // byte-for-byte the eviction order above (spec_lru_ is ALWAYS the first
        // victim of every eviction, including the ones a DEMAND landing or the
        // tier_bytes trim triggers). Under continuous prefetch with a full arena
        // that makes every landing -- ~60 demand page-ins per decode step on
        // one large model -- evict the oldest unconfirmed speculative entry, so a
        // prefetched page lives only a few landings (measured: 86% of landed
        // prefetches evicted unused). When > 0, a DEMAND-driven eviction (a
        // non-speculative begin_read, or the tier_bytes trim) skips spec_lru_
        // while the landed-speculative population is <= this % of the arena's
        // entries and takes the reject_lru_/lru_ victim instead, i.e. a fixed
        // protected speculative segment. A speculative reservation still
        // recycles spec entries first (and spec_frac_pct still caps the total),
        // and a demand eviction falls back to spec_lru_ if nothing else is
        // evictable, so this can never refuse a demand read that would have
        // succeeded. Only changes which RAM-arena page is resident.
        int    spec_protect_pct  = 0;
        // WP_HOST_TIER_POLICY=hybrid in the worker. Default false: byte-for-
        // byte the eviction order above. When true, every victim choice that
        // would take the FRONT of spec_lru_ or lru_ instead samples the first
        // hybrid_sample evictable entries from that list (LRU order) and
        // evicts the lowest key = 0.5 * recency_rank + 0.5 * score_rank, where
        // both ranks are percentiles within the sample (higher = keep;
        // recency_rank = LRU position, score_rank = count of sampled entries
        // with a strictly lower score). Ties keep the older entry, so a flat
        // score table degrades exactly to LRU. reject_lru_ is unchanged.
        // hybrid_score(page_idx) returns the router score for a page (higher
        // = keep); null means every page scores 0 (pure LRU).
        bool   hybrid_eviction = false;
        size_t hybrid_sample   = 16;
        std::function<float(int)> hybrid_score;
    };
    // alloc(bytes) returns 4096-aligned memory or nullptr; free(ptr, bytes).
    using Allocator   = std::function<void *(size_t)>;
    using Deallocator = std::function<void(void *, size_t)>;

    HostArena() = default;
    ~HostArena();
    HostArena(const HostArena &) = delete;
    HostArena & operator=(const HostArena &) = delete;

    // Allocates ceil(budget/chunk) chunks; a failed chunk stops growth (shrink,
    // never fallback to a different allocator). Returns false only if zero
    // entries fit. Idempotent: second call returns is_initialized().
    bool init(const Config & cfg, Allocator alloc, Deallocator dealloc);
    void shutdown();
    bool is_initialized() const;

    // --- read path (miss) ---
    // Reserve an entry for `page_idx` and mark it Reading. Evicts LRU if no
    // Free entry (never a Reading, borrowed, or pinned entry; speculative
    // entries first). Fails if: page already Reading/Resident (caller must
    // borrow()), read_inflight_max reached, speculative && spec cap full and
    // no speculative victim, or nothing evictable.
    bool begin_read(int page_idx, bool speculative, void ** data_out, Handle * handle_out);
    // Blocking variant: waits (up to timeout_ms total) instead of failing
    // immediately when begin_read() would refuse for capacity reasons
    // (inflight cap, or nothing evictable right now). Every release() and
    // finish_read() call wakes waiters, so this succeeds as soon as ANY
    // reader thread -- of this batch or another -- frees an entry, which is
    // what lets one batch's page count exceed read_inflight_max: readers
    // claim, read, and release concurrently rather than every page of a
    // batch being reserved up front. Returns false only after timeout_ms
    // elapses with the request still refused.
    bool begin_read_wait(int page_idx, bool speculative, void ** data_out,
                         Handle * handle_out, uint64_t timeout_ms);
    // Tri-state variant for a DEMAND caller that will borrow() on a hit:
    //   Reserved -- the entry is Reading, owned by the caller (as begin_read).
    //   Present  -- the page is Resident (already, or after waiting for a
    //               concurrent Reading of it -- another connection's demand
    //               read or a speculative landing -- to finish_read()): the
    //               caller must borrow() it. NEVER read the page again.
    //   Timeout  -- capacity refusal persisted for the whole timeout_ms, or
    //               the concurrent read never landed in time. timeout_ms is an
    //               absolute deadline from the call, not per retry.
    // A concurrent read that fails (finish_read ok=false) frees the entry, and
    // this call then reserves it for the caller (Reserved) instead.
    enum class Reserve : uint8_t { Reserved, Present, Timeout };
    Reserve reserve_wait(int page_idx, bool speculative, void ** data_out,
                         Handle * handle_out, uint64_t timeout_ms);
    // ok=true: Reading -> Resident. ok=false: Reading -> Free (bytes discarded),
    // regardless of keep_borrowed. keep_borrowed=true (ok=true only) hands the
    // caller ONE outstanding borrow atomically with the landing -- `handle` is
    // still the borrow token, ever_borrowed is set, and the entry cannot be
    // evicted until a matching release(page_idx, handle) drops it back to
    // zero. This is what lets a reader thread land a page and an in-flight
    // async H2D read from it survive a concurrent eviction elsewhere in the
    // arena: the caller holds the entry for the copy's whole lifetime instead
    // of racing a lazily-fenced buffer-reuse check. Applies the tier_bytes
    // trim afterward either way (an entry landing over the cap while NOT
    // held still trims other entries down to it). Stale handle: no-op.
    // prefill_hint: true iff this page-in belongs to a prefill request
    // (n_tokens > 1 at the worker -- see PageIn::prefill in
    // wp-expert-worker.cpp). Only consulted when cfg_.freq_admission is set
    // and the entry is a non-speculative demand landing; see
    // admit_landed_locked_() in the .cpp for why decode (prefill_hint=false)
    // is deliberately never gated -- gating it regressed decode's own hit
    // rate relative to plain LRU in the docs/dev/sim-host-tier.py trials
    // (freq_admit vs freq_admit_phase), because decode's legitimate,
    // already-LRU-friendly reuse doesn't need or benefit from an admission
    // filter, and gating it only slows how fast the cache tracks it.
    void finish_read(int page_idx, Handle handle, bool ok, bool keep_borrowed = false,
                     bool prefill_hint = false);

    // --- hit path ---
    // Resident only. Increments borrow count, touches LRU, clears
    // `speculative` (a demand hit confirms a prediction) unless
    // demand=false. Returns false on miss or if the entry is Reading.
    // prefill_hint: same meaning as finish_read()'s -- true iff this access
    // belongs to a prefill request. 2026-09-25: live traffic is
    // overwhelmingly layer-ahead SPECULATIVE reads (WP_PREFILL_LAYER_AHEAD),
    // which land Resident-but-speculative and only become genuine lru_
    // residents THROUGH THIS FUNCTION's spec->demand promotion on their
    // first real reference -- a landing that finish_read()/
    // admit_landed_locked_() never sees at all (it already happened,
    // silently, as a speculative landing). Under freq_admission, that
    // promotion is admission-gated here exactly like a fresh demand landing
    // is gated in admit_landed_locked_ -- see the .cpp for why, and why an
    // un-gated promotion path made the whole policy a no-op in production
    // (ram_evictions_lru tracked ram_lookups almost 1:1, ~0 hit rate) even
    // though the demand-landing gate alone looked correct in isolation.
    // promoted_tag_out (optional): set to -1, or to the spec tag when this
    // borrow promoted a still-speculative (prefetched, unused) entry.
    bool borrow(int page_idx, const void ** src_out, Handle * handle_out, bool demand = true,
               bool prefill_hint = false, int * promoted_tag_out = nullptr);
    // WP_RAM_HIT_INLINE: hit-only, never-waiting borrow. Succeeds only when
    // page_idx is Resident right now, and then does exactly what borrow()
    // does. Never reserves (no begin_read), never waits, never evicts. On
    // false nothing is borrowed and no lookup counter moves, so the caller
    // can fall back to the reader path without double counting a miss.
    bool try_borrow(int page_idx, const void ** src_out, Handle * handle_out, bool demand = true,
                    bool prefill_hint = false, int * promoted_tag_out = nullptr);
    // WP_WORKER_TWO_IN_FLIGHT (S5): one-lock, never-waiting borrow-or-reserve
    // for a lookahead acquisition. Hit: a demand borrow (handle = borrow token,
    // same accounting as borrow()). Reserved: the entry is Reading and owned by
    // the caller exactly as begin_read() (finish_read(keep_borrowed) hands back
    // one borrow). Refused: nothing reserved or borrowed, nothing waited on; the
    // caller declines. Only the existing lookup/refusal counters can tick.
    enum class TryAcquire : uint8_t { Hit, Reserved, Refused };
    TryAcquire try_acquire_nonblocking(int page_idx, const void ** src_out, void ** data_out,
                                       Handle * handle_out, int * promoted_tag_out = nullptr);
    void release(int page_idx, Handle handle);

    // --- exclusive victim tier (WP_HOST_TIER_VICTIM in the worker) ---
    // Free `page_idx`'s entry as soon as nothing holds it: now if it is
    // Resident, unborrowed and unpinned, otherwise at the release() or
    // finish_read() that leaves it so. The worker marks a page once its VRAM
    // slot has the bytes, so the arena keeps only pages VRAM has evicted
    // (demoted by D2H) instead of shadowing what VRAM already holds.
    void mark_drop(int page_idx);
    uint64_t drops() const;   // entries freed through mark_drop

    // --- speculative outcome tags ---
    // A caller-defined byte attached to a speculative entry (by page and
    // handle, so a stale landing cannot tag its successor). When the entry
    // leaves the speculative side, the matching per-tag counter counts it:
    // spec_used_tag on a promotion, spec_unused_tag on an unused eviction.
    // The worker encodes hint distance and a "demand got there first" bit.
    void set_spec_tag(int page_idx, Handle handle, uint8_t tag);
    // Called (under the arena lock; must not call back into the arena) when a
    // speculative entry is evicted before any borrow used it.
    using UnusedEvictHook = void (*)(int page_idx, uint8_t tag);
    void set_unused_evict_hook(UnusedEvictHook hook) { unused_evict_hook_ = hook; }
    uint64_t spec_used_tag(uint8_t tag) const;
    uint64_t spec_unused_tag(uint8_t tag) const;

    // --- pinning (coding hot set) ---
    // Marks a Resident entry pinned (LRU skips it). Fails if not Resident or
    // pinned cap reached. The cap is pinned_cap_pct of the TIER entries
    // (tier_bytes / entry_bytes) only -- the read_inflight_max in-flight
    // entries are never pinnable, so a pin set cannot starve readers.
    bool pin(int page_idx);
    void unpin(int page_idx);

    // --- introspection ---
    State  state_of(int page_idx) const;   // Free if unknown
    bool   is_resident(int page_idx) const;
    size_t entry_bytes()     const;
    size_t tier_bytes()      const;   // Config::tier_bytes (retention cap)
    size_t entry_count()     const;
    size_t resident_count()  const;
    size_t resident_bytes()  const;
    size_t pinned_bytes()    const;
    size_t spec_bytes()      const;
    size_t reading_count()   const;
    size_t chunk_count()     const;
    uint64_t evictions()             const;   // total, all three lists combined
    uint64_t spec_evicted_unused()   const;
    uint64_t spec_promotions()       const;
    uint64_t begin_read_refusals()   const;  // inflight cap / nothing evictable
    // freq_admission only: demand landings placed in reject_lru_ instead of
    // lru_ because the incoming page's sketch estimate lost to the current
    // lru_ victim's. Always 0 when the policy is off. This is the
    // "admission rejects" counter -- how many landings were judged not
    // worth displacing a real resident for.
    uint64_t admission_cold_landed() const;
    // Eviction breakdown by source list, so a live run can show WHERE the
    // churn is landing: evictions_spec() + evictions_reject() +
    // evictions_lru() == evictions(). Under freq_admission, once the
    // resident set stabilises, evictions_lru() should approach 0 -- the
    // whole point of reject_lru_ is that repeat rejected/disposable
    // landings absorb the eviction traffic instead of real residents.
    uint64_t evictions_spec()   const;
    uint64_t evictions_reject() const;
    uint64_t evictions_lru()    const;
    // lfu_eviction only: demand lru_ evictions where the lowest-frequency
    // pick was NOT the LRU-front evictable entry (the policy actually
    // changed the choice). Always 0 when the policy is off.
    uint64_t evictions_lfu_nonfront() const;
    // hybrid_eviction only (all 0 when off). ram_evictions_hybrid: victims
    // chosen by the hybrid rule (spec_lru_ or lru_ front). _nontail: of
    // those, victims that were not the oldest evictable entry in the list.
    // admissions_dropped_hybrid: speculative reservations refused because the
    // incoming page's key was below the victim's key.
    uint64_t evictions_hybrid() const;
    uint64_t evictions_hybrid_nontail() const;
    uint64_t admissions_dropped_hybrid() const;
    // Sketch aging period in effect (0 when no sketch is allocated).
    uint64_t sketch_period() const;
    // freq_admission only: a demand hit promoted an entry out of
    // reject_lru_ into lru_ (parallel to spec_promotions()).
    uint64_t reject_promotions() const;
    // freq_admission only: of spec_promotions() (borrow()'s spec->demand
    // promotions), how many LOST the admission comparison and were routed
    // into reject_lru_ instead of lru_ -- the counter proving the
    // promotion-path gate (added 2026-09-25, see borrow()'s prefill_hint
    // comment) is actually engaging on the traffic that matters. Always 0
    // when the policy is off, and always 0 for a decode-hinted (prefill_hint
    // =false) promotion, same phase split as admission_cold_landed().
    uint64_t spec_promotions_rejected() const;
    // Proof-of-lookup counters, unconditional (not freq_admission-gated):
    // every borrow() call is one cache lookup attempt (the only lookup path
    // -- the demand pagein path is currently the only caller). Added
    // 2026-09-25 after a live run measured n_host_hit=0 with no way to tell
    // whether the lookup was ever reached at all; see the block comment
    // above begin_read_locked_'s speculative-eviction branch in the .cpp for
    // what was actually wrong (a separate bug, not this counter's fault, but
    // this pair is what would have made it visible immediately instead of
    // needing a live-vs-simulator diff).
    uint64_t lookups()      const;   // every borrow() call, hit or miss
    uint64_t lookup_hits()  const;   // borrow() calls that found the page Resident

    // pf_quarantine only (all 0 when off). quar_resident() is a gauge: landed,
    // still-unconfirmed entries. quar_confirmed(): demand borrow()/pin() on a
    // quarantined entry. quar_evicted_unused(): quarantined entries evicted
    // with no borrow ever. quar_skipped_full(): speculative reservations
    // refused because the quarantine was full and nothing in it was evictable.
    size_t   quar_resident()       const;
    size_t   quar_reserved()       const;   // quar_resident + Reading quarantined
    size_t   quar_cap_entries()    const;
    uint64_t quar_confirmed()      const;
    uint64_t quar_evicted_unused() const;
    uint64_t quar_skipped_full()   const;


private:
    // Which LRU list (if any) currently holds this entry. Pinned and Reading
    // entries are in neither (None); a Resident entry is in exactly one of
    // spec_lru_ (speculative) or lru_ (demand) unless it is pinned.
    enum class ListLoc : uint8_t { None, Lru, SpecLru, RejectLru };

    struct Entry {
        int      page_idx     = -1;
        State    state        = State::Free;
        int      borrows      = 0;
        bool     speculative  = false;
        bool     pinned       = false;
        bool     drop_when_idle = false;  // mark_drop(): free on the last release
        uint8_t  tag          = 0;        // set_spec_tag(); reset by begin_read
        bool     quar          = false;   // pf_quarantine: counted in quar_n_ (Reading or unconfirmed Resident)
        bool     ever_borrowed = false;   // set by any borrow() (demand or peek), reset
                                           // when the entry becomes Reading again; an
                                           // eviction while still speculative only counts
                                           // as "unused" (spec_evicted_unused_) when false
        Handle   gen          = kInvalidHandle;
        uint8_t * data        = nullptr;
        ListLoc  loc          = ListLoc::None;
        std::list<size_t>::iterator lru_pos;   // valid iff loc != None
    };

    struct Chunk {
        uint8_t * base  = nullptr;
        size_t    bytes = 0;
    };

    // Which side of the partition an eviction may take from. Any scans
    // spec_lru_, then reject_lru_, then falls back to lru_ last; SpecOnly
    // restricts the victim to spec_lru_; SpecOrReject scans spec_lru_ then
    // reject_lru_ but never falls back to lru_. SpecOnly/SpecOrReject exist
    // for a speculative begin_read that needs a victim under freq_admission
    // -- it must not steal room from a demand page (lru_) just to seat a
    // guess, but it MAY take a reject_lru_ entry (already judged disposable
    // by admission, so no worse a victim than another speculative one).
    //
    // Eviction is a scan: walk the applicable list(s) from the front,
    // skipping a borrowed entry IN PLACE (it is neither removed nor
    // reordered, so a later attempt sees it in the same spot), and evict the
    // first unborrowed entry found in the highest-priority list that has
    // one. Refuse only when every list in scope is exhausted without
    // finding one. This keeps eviction order exactly LRU order within each
    // list, and reject_lru_/spec_lru_ ahead of lru_ across lists.
    enum class EvictScope { Any, SpecOnly, SpecOrReject };

    // gate_page >= 0 (a speculative reservation under hybrid_eviction): if the
    // hybrid victim's key is above the incoming page's key, nothing is evicted,
    // returns false and admissions_dropped_hybrid_ is bumped.
    bool     evict_one_locked_(EvictScope scope, bool for_demand = false, int gate_page = -1);
    // Caller holds mu_. Hybrid choice over the first hybrid_sample evictable
    // entries of `list`. Fills idx/key of the victim; if incoming_page >= 0 also
    // the incoming key (recency rank 0: a speculative page has no demand
    // recency). Returns false if the list has no evictable entry.
    bool     hybrid_pick_locked_(const std::list<size_t> & list, size_t & idx_out,
                                 double & key_out, bool & nontail_out,
                                 int incoming_page, double * incoming_key_out) const;
    void     trim_to_tier_cap_locked_();
    // Caller holds mu_. Frees a Resident, unborrowed, unpinned entry flagged
    // drop_when_idle; returns whether it did.
    bool     drop_if_idle_locked_(size_t idx);
    // Caller holds mu_. Shared body of begin_read()/begin_read_wait().
    bool     begin_read_locked_(int page_idx, bool speculative, void ** data_out, Handle * handle_out);
    bool     borrow_locked_(int page_idx, const void ** src_out, Handle * handle_out, bool demand,
                            bool prefill_hint, int * promoted_tag_out);
    void     remove_from_list_locked_(size_t idx);
    void     insert_mru_locked_(size_t idx, ListLoc loc);
    void     touch_locked_(size_t idx);
    size_t   spec_cap_entries_() const;
    size_t   quar_cap_entries_() const;
    // Caller holds mu_. Drops e out of the quarantine count (no-op if it is not in it).
    void     quar_clear_locked_(Entry & e);
    size_t   pinned_cap_entries_() const;

    // --- frequency sketch (freq_admission only) -----------------------------
    // Count-min sketch, kSketchRows independent hashes over sketch_width_
    // counters each. Persists across eviction (unlike Entry::borrows, which
    // resets to 0 the instant an entry frees) -- that persistence is the
    // whole point: it is what lets a page that was evicted many sweeps ago
    // still outbid a first-time page at the next admission decision. See
    // admit_landed_locked_() in the .cpp for how it is used.
    static constexpr int kSketchRows = 4;
    void     sketch_record_locked_(int page_idx);
    uint32_t sketch_estimate_locked_(int page_idx) const;
    size_t   sketch_lane_locked_(int page_idx, int row) const;
    // Called from finish_read()'s ok==true branch instead of a bare
    // insert_mru_locked_ call when cfg_.freq_admission is set.
    void     admit_landed_locked_(size_t idx, bool prefill_hint);
    // Caller holds mu_. Shared admission test: does `page_idx` fail to beat
    // the weakest currently resident page (reject_lru_'s own front if it
    // has anything, else lru_'s front; false -- never loses -- if both are
    // empty, nothing to compare against)? Tie goes to the incumbent (loses).
    // Used by admit_landed_locked_ (a freshly read demand page) AND by
    // borrow()'s spec->demand promotion (an already-resident speculative
    // page's first real reference) -- both are "should this page hold
    // genuine lru_ standing" decisions under freq_admission, and must use
    // the identical comparison or one path becomes a backdoor around the
    // other (see borrow()'s prefill_hint comment for why this was missed
    // the first time: it looked like only admit_landed_locked_ needed it).
    bool     loses_admission_locked_(int page_idx) const;

    mutable std::mutex mu_;
    // Notified by every release() and finish_read() (both outcomes) -- the
    // only two calls that can turn a not-evictable entry into an evictable
    // or free one. Backs begin_read_wait().
    std::condition_variable cv_;

    Config   cfg_;
    Allocator   alloc_;
    Deallocator dealloc_;
    bool     initialized_ = false;

    std::vector<Chunk>  chunks_;
    std::vector<Entry>  entries_;
    std::vector<size_t> free_;                       // indices of Free entries
    std::unordered_map<int, size_t> by_page_;         // page_idx -> entry index (Reading|Resident)

    // LRU order: front = least recently used, back = most recently used.
    std::list<size_t> lru_;
    std::list<size_t> spec_lru_;
    std::list<size_t> reject_lru_;   // freq_admission only; see the .h banner comment

    Handle next_gen_ = kInvalidHandle + 1;

    size_t   resident_count_ = 0;
    size_t   resident_bytes_ = 0;
    size_t   pinned_bytes_   = 0;
    size_t   spec_bytes_     = 0;
    size_t   reading_count_  = 0;

    uint64_t evictions_           = 0;
    uint64_t evictions_spec_      = 0;
    uint64_t evictions_reject_    = 0;
    uint64_t evictions_lru_       = 0;
    uint64_t evictions_lfu_nonfront_ = 0;
    uint64_t evictions_hybrid_       = 0;
    uint64_t evictions_hybrid_nontail_ = 0;
    uint64_t admissions_dropped_hybrid_ = 0;
    uint64_t spec_evicted_unused_ = 0;
    uint64_t spec_promotions_     = 0;
    uint64_t reject_promotions_   = 0;
    uint64_t spec_promotions_rejected_ = 0;
    uint64_t begin_read_refusals_ = 0;
    uint64_t admission_cold_landed_ = 0;
    uint64_t lookups_     = 0;
    uint64_t lookup_hits_ = 0;
    uint64_t drops_       = 0;
    size_t   quar_n_                = 0;   // quarantined entries, Reading + unconfirmed Resident
    uint64_t quar_confirmed_        = 0;
    uint64_t quar_evicted_unused_   = 0;
    uint64_t quar_skipped_full_     = 0;
    UnusedEvictHook unused_evict_hook_ = nullptr;
    uint64_t spec_used_by_tag_[256]   = {};
    uint64_t spec_unused_by_tag_[256] = {};

    // Sketch storage: kSketchRows * cfg_.sketch_width counters, row r's
    // lane at r * cfg_.sketch_width + (hash % cfg_.sketch_width). Empty
    // (never allocated) when cfg_.freq_admission is false.
    std::vector<uint8_t> sketch_;
    uint64_t             sketch_ops_    = 0;
    uint64_t             sketch_period_ = 0;   // halve all counters every this many records
};

// Per-page EWMA router score for WP_HOST_TIER_POLICY=hybrid. Indexed by the
// arena page index (cache_id). update_layer() is called once per MoE layer per
// decode step with that step's per-expert summary; alpha = 1 - 2^(-1/halflife)
// so a score's weight halves every `halflife` updates of its layer. Pages
// absent from a summary are passed explicitly with x = 0 so they still decay.
// Thread-safe: score() is called under the arena lock, update_layer() from the
// request path, and this lock is never held while calling into the arena.
class HostScoreTable {
public:
    void reset(size_t n_pages, double halflife_steps) {
        std::lock_guard<std::mutex> lock(mu_);
        score_.assign(n_pages, 0.0f);
        alpha_ = halflife_steps > 0.0 ? 1.0 - std::pow(2.0, -1.0 / halflife_steps) : 1.0;
    }
    // pages[i] receives x[i] (already normalised to [0,1]); n entries.
    void update_layer(const int * pages, const float * x, size_t n) {
        std::lock_guard<std::mutex> lock(mu_);
        for (size_t i = 0; i < n; ++i) {
            const int p = pages[i];
            if (p < 0 || (size_t) p >= score_.size()) continue;
            score_[p] = (float) (alpha_ * score_[p] + (1.0 - alpha_) * x[i]);
        }
    }
    float score(int page_idx) const {
        std::lock_guard<std::mutex> lock(mu_);
        if (page_idx < 0 || (size_t) page_idx >= score_.size()) return 0.0f;
        return score_[page_idx];
    }
    size_t size() const { std::lock_guard<std::mutex> lock(mu_); return score_.size(); }
private:
    mutable std::mutex mu_;
    std::vector<float> score_;
    double alpha_ = 1.0;
};

// WP_HOST_TIER_SCORE_FROM_REQ: the u8 per-expert summary for one layer, built
// from one dispatch request's routing weights. Output index i is expert
// (expert_first + i), covering n_experts experts. For each listed expert,
// m_e = max over its tokens of the routing weight; score = round(m_e / M * 255)
// where M = max m_e over the served experts in the request (negatives clamp to
// 0). Experts outside [expert_first, expert_first + n_experts) are ignored
// entirely (not in M, not in the output); unlisted experts are 0.
// `weights[k]` points at n_tokens floats for assignment k.
struct RouteAssignmentView {
    int32_t             expert_id;
    const float *       weights;
    size_t              n_tokens;
};
inline std::vector<uint8_t> request_scores_from_routes(
        const RouteAssignmentView * routes, size_t n_routes,
        int32_t expert_first, size_t n_experts) {
    std::vector<uint8_t> out(n_experts, 0);
    std::vector<float> max_e(n_routes, 0.0f);
    std::vector<int64_t> idx(n_routes, -1);
    float max_all = 0.0f;
    for (size_t k = 0; k < n_routes; ++k) {
        const int64_t i = (int64_t) routes[k].expert_id - (int64_t) expert_first;
        if (i < 0 || (size_t) i >= n_experts) continue;
        float m = 0.0f;
        for (size_t t = 0; t < routes[k].n_tokens; ++t) {
            m = std::max(m, routes[k].weights[t]);
        }
        idx[k] = i;
        max_e[k] = m;
        max_all = std::max(max_all, m);
    }
    if (!(max_all > 0.0f)) {
        return out;
    }
    for (size_t k = 0; k < n_routes; ++k) {
        if (idx[k] < 0) continue;
        const float s = std::round(max_e[k] / max_all * 255.0f);
        out[(size_t) idx[k]] = (uint8_t) std::min(255.0f, std::max(0.0f, s));
    }
    return out;
}

}  // namespace wp
