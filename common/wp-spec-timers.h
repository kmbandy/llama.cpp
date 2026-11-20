// MAD-LAB WP_SPEC_TIMERS=1: host-side phase timers for the speculative-decoding loop.
//
// Header-only, env-gated (default off: each scope is one bool check and no clock read).
// Every WP_SPEC_TIMERS_EVERY (default 32) draft steps, step_done() logs the mean
// microseconds per call and per step for each phase that fired since the last report,
// then resets the accumulators. Counters are atomic because stream B's decode runs on
// its own thread (see stream_b_thread_ in tools/server/server-context.cpp).
//
// Phase map: one timer per phase in common_speculative_impl (see the phase names below).

#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace wp_spec_timers {

enum phase_id : int {
    PH_DRAFT_HINT = 0,    // draft(): llama_expert_prefetch_hint block (before the drafter decode)
    PH_DRAFT_NOISE,       // draft(): stochastic Gumbel noise fill + llama_dspark_set_noise (host RNG over vocab)
    PH_DRAFT_DECODE,      // draft(): llama_decode(ctx_dft, block) call (launch + graph build/alloc + batch upload)
    PH_DRAFT_LATTICE,     // draft(): llama_get_embeddings_nextn(ctx_dft) (ctx sync + nextn D2H)
    PH_DRAFT_SELECT,      // draft(): CPU walk of the selector lattice (argmax over top_k per position)
    PH_DRAFT_SAMPLE,      // draft(): common_sampler_sample on drafter logits (non-lattice drafters only)
    PH_INJECT_GATHER,     // process(): llama_get_embeddings_layer_inp per target tap + host memcpy into batch_inject
    PH_INJECT_DECODE,     // process(): llama_decode(ctx_dft, batch_inject) feature injection (H2D + launch)
    PH_SETUP_PER_SLOT,    // pre_decode(): per-slot draft setup (spec_ckpt update, get_state, prompt copy)
    PH_VERIFY_CLONE,      // post_decode(): common_sampler_clone(slot.smpl) per speculating slot
    PH_VERIFY_SAMPLE,     // post_decode(): common_sampler_sample_and_accept_n* over the verify rows
    PH_SAMPLE_SYNC,       // common_sampler_sample(): llama_synchronize(ctx)
    PH_SAMPLE_SETLOGITS,  // common_sampler_sample(): set_logits (full-vocab D2H-read + candidate fill)
    PH_SAMPLE_CHAIN,      // common_sampler_sample(): CPU sampler chain over the candidates
    PH_SPEC_ACCEPT,       // post_decode(): common_speculative_accept (impl bookkeeping)
    PH_ROLLBACK_RESTORE,  // post_decode(): checkpoint restore on partial acceptance (tgt + dft load)
    PH_COUNT
};

inline const char * phase_name(int p) {
    static const char * names[PH_COUNT] = {
        "draft_hint", "draft_noise", "draft_decode", "draft_lattice_sync", "draft_select",
        "draft_sample", "inject_gather", "inject_decode", "setup_per_slot", "verify_clone",
        "verify_sample", "sample_sync", "sample_setlogits", "sample_chain", "spec_accept",
        "rollback_restore",
    };
    return names[p];
}

struct acc {
    std::atomic<uint64_t> ns[PH_COUNT];
    std::atomic<uint64_t> n[PH_COUNT];
    std::atomic<uint64_t> steps;
};

inline acc & state() {
    static acc a;
    return a;
}

inline bool enabled() {
    static const bool on = [] {
        const char * e = std::getenv("WP_SPEC_TIMERS");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

inline uint64_t every() {
    static const uint64_t n = [] {
        const char * e = std::getenv("WP_SPEC_TIMERS_EVERY");
        const long v = e != nullptr ? std::strtol(e, nullptr, 10) : 0;
        return v > 0 ? (uint64_t) v : (uint64_t) 32;
    }();
    return n;
}

// RAII scope: accumulates wall time into phase `p` when WP_SPEC_TIMERS=1.
struct scope {
    const int p;
    const bool on;
    const std::chrono::steady_clock::time_point t0;

    explicit scope(int phase) :
        p(phase),
        on(enabled()),
        t0(on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point()) {}

    ~scope() {
        if (!on) {
            return;
        }
        const auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0).count();
        state().ns[p].fetch_add((uint64_t) dt, std::memory_order_relaxed);
        state().n[p].fetch_add(1, std::memory_order_relaxed);
    }
};

// Call once per draft step (one pre_decode() tick with drafting slots). Every N steps,
// prints mean us/call and us/step per phase that fired, then resets the accumulators.
inline void step_done() {
    if (!enabled()) {
        return;
    }
    acc & a = state();
    const uint64_t s = a.steps.fetch_add(1, std::memory_order_relaxed) + 1;
    if (s % every() != 0) {
        return;
    }
    const double n_steps = (double) every();
    std::fprintf(stderr, "WP_SPEC_TIMERS steps=%llu (window of %llu)\n",
            (unsigned long long) s, (unsigned long long) every());
    for (int p = 0; p < PH_COUNT; ++p) {
        const uint64_t n  = a.n[p].exchange(0, std::memory_order_relaxed);
        const uint64_t ns = a.ns[p].exchange(0, std::memory_order_relaxed);
        if (n == 0) {
            continue;
        }
        std::fprintf(stderr, "WP_SPEC_TIMERS   %-18s calls/step=%7.2f mean_us/call=%10.2f us/step=%10.2f\n",
                phase_name(p),
                (double) n / n_steps,
                (double) ns / 1e3 / (double) n,
                (double) ns / 1e3 / n_steps);
    }
    std::fflush(stderr);
}

} // namespace wp_spec_timers
