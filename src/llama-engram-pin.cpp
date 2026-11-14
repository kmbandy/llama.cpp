#include "llama-engram-pin.h"

#include "llama-impl.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>

#if defined(__linux__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

llama_engram_pin_cache::llama_engram_pin_cache(llama_engram_pin_config c) : cfg(c) {
#if defined(__linux__) || defined(__APPLE__)
    const long ps = sysconf(_SC_PAGESIZE);
    page = (uintptr_t) (ps > 0 ? ps : 4096);
#endif
}

llama_engram_pin_cache::~llama_engram_pin_cache() {
    {
        std::lock_guard<std::mutex> lock(q_mu);
        stop = true;
    }
    q_cv.notify_all();
    if (worker.joinable()) {
        worker.join();
    }
}

size_t llama_engram_pin_env_budget_bytes(const char * env_name, size_t default_mb) {
    const char * e = std::getenv(env_name);
    const size_t mb = e && e[0] ? (size_t) std::strtoull(e, nullptr, 10) : default_mb;
    return mb * 1048576;
}

size_t llama_engram_pin_cache::budget_pages(bool prefill) const {
    return (prefill ? cfg.prefill_budget_bytes : cfg.decode_budget_bytes) / page;
}

void llama_engram_pin_cache::rows_to_pages(const llama_row_span & span, const int32_t * rows, size_t n, std::vector<uintptr_t> & out) const {
    const uintptr_t base = (uintptr_t) span.base;
    for (size_t i = 0; i < n; ++i) {
        const int32_t r = rows[i];
        if (r < 0 || (int64_t) r >= span.n_rows || span.row_bytes == 0) {
            continue;
        }
        const uintptr_t start = base + (uintptr_t) r * span.row_bytes;
        for (uintptr_t pg = start / page; pg <= (start + span.row_bytes - 1) / page; ++pg) {
            out.push_back(pg * page);
        }
    }
}

void llama_engram_pin_cache::touch_rows(const llama_row_span & span, const int32_t * rows, size_t n, bool prefill, const char * what) {
    std::vector<uintptr_t> pages;
    pages.reserve(n);
    rows_to_pages(span, rows, n, pages);
    touch_pages(std::move(pages), prefill, what);
}

// mark pages most recently used, pin the new ones, unpin past the budget (LRU tail first).
// Pins are queued before unpins, so a page both added and evicted here ends up unpinned.
void llama_engram_pin_cache::touch_pages(std::vector<uintptr_t> pages, bool prefill, const char * what) {
    std::sort(pages.begin(), pages.end());
    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());

    const size_t budget = budget_pages(prefill);
    std::vector<uintptr_t> to_pin, to_unpin;
    size_t n_resident = 0;
    {
        std::lock_guard<std::mutex> lock(mu);
        for (uintptr_t pg : pages) {
            auto it = where.find(pg);
            if (it != where.end()) {
                lru.splice(lru.begin(), lru, it->second);
            } else {
                lru.push_front(pg);
                where.emplace(pg, lru.begin());
                to_pin.push_back(pg);
            }
        }
        while (lru.size() > budget) {
            const uintptr_t pg = lru.back();
            lru.pop_back();
            where.erase(pg);
            to_unpin.push_back(pg);
        }
        n_resident = lru.size();
    }
    const size_t n_pin = to_pin.size(), n_unpin = to_unpin.size();
    enqueue(true,  std::move(to_pin));
    enqueue(false, std::move(to_unpin));
    if (n_logged.fetch_add(1) < 12) {
        LLAMA_LOG_WARN("%s: %s (%s): %zu pages touched, +%zu pinned, -%zu unpinned, %.1f / %.1f MiB pinned\n",
                cfg.log_tag, what, prefill ? "prefill" : "decode", pages.size(), n_pin, n_unpin,
                n_resident * page / 1048576.0, budget * page / 1048576.0);
    }
}

void llama_engram_pin_cache::enqueue(bool pin, std::vector<uintptr_t> && pages) {
    if (pages.empty()) {
        return;
    }
    std::sort(pages.begin(), pages.end());
    {
        std::lock_guard<std::mutex> lock(q_mu);
        if (!started) {
            started = true;
            worker = std::thread([this] { worker_main(); });
        }
        jobs.emplace_back(pin, std::move(pages));
        n_busy++;
    }
    q_cv.notify_one();
}

void llama_engram_pin_cache::worker_main() {
    for (;;) {
        std::pair<bool, std::vector<uintptr_t>> job;
        {
            std::unique_lock<std::mutex> lock(q_mu);
            q_cv.wait(lock, [&] { return stop || !jobs.empty(); });
            if (jobs.empty()) {
                return; // stop requested and the queue is drained
            }
            job = std::move(jobs.front());
            jobs.pop_front();
        }
        run_job(job.first, job.second);
        {
            std::lock_guard<std::mutex> lock(q_mu);
            n_busy--;
        }
        idle_cv.notify_all();
    }
}

void llama_engram_pin_cache::wait_idle() {
    std::unique_lock<std::mutex> lock(q_mu);
    idle_cv.wait(lock, [&] { return n_busy == 0; });
}

// merge adjacent pages into runs; a failed mlock falls back to MADV_WILLNEED on that run
void llama_engram_pin_cache::run_job(bool pin, const std::vector<uintptr_t> & pages) {
#if defined(__linux__) || defined(__APPLE__)
    auto do_mlock   = [&](const void * a, size_t l) { return cfg.mlock_fn   ? cfg.mlock_fn(a, l)   : mlock(a, l); };
    auto do_munlock = [&](const void * a, size_t l) { return cfg.munlock_fn ? cfg.munlock_fn(a, l) : munlock(a, l); };
    auto do_madvise = [&](void * a, size_t l, int adv) { return cfg.madvise_fn ? cfg.madvise_fn(a, l, adv) : madvise(a, l, adv); };

    size_t i = 0, n_fail = 0, n_adv = 0;
    int err = 0;
    while (i < pages.size()) {
        size_t j = i + 1;
        while (j < pages.size() && pages[j] == pages[j - 1] + page) {
            ++j;
        }
        void * addr = (void *) pages[i];
        const size_t len = (j - i) * page;
        s_pin_runs++;
        if ((pin ? do_mlock(addr, len) : do_munlock(addr, len)) != 0) {
            ++n_fail;
            err = errno;
            if (pin && cfg.madvise_fallback) {
                do_madvise(addr, len, MADV_WILLNEED);
                ++n_adv;
            }
        }
        i = j;
    }

    if (n_fail > 0) {
        if (pin) {
            s_mlock_fail += n_fail;
        }
        if (pin && cfg.madvise_fallback) {
            s_madvise_runs += n_adv;
            if (!fallback_logged.exchange(true)) {
                LLAMA_LOG_WARN("%s: mlock failed (%s); advising MADV_WILLNEED instead (raise RLIMIT_MEMLOCK to pin). Logged once.\n",
                        cfg.log_tag, strerror(err));
            }
        } else if (n_logged.fetch_add(1) < 8) {
            LLAMA_LOG_WARN("%s: %zu %s failures (%s)\n", cfg.log_tag, n_fail, pin ? "mlock" : "munlock", strerror(err));
        }
    }
#else
    GGML_UNUSED(pin);
    GGML_UNUSED(pages);
#endif
}

size_t llama_engram_pin_cache::resident_pages() const {
    std::lock_guard<std::mutex> lock(mu);
    return lru.size();
}

llama_engram_pin_stats llama_engram_pin_cache::stats() const {
    llama_engram_pin_stats s;
    s.n_pin_runs     = s_pin_runs.load();
    s.n_mlock_fail   = s_mlock_fail.load();
    s.n_madvise_runs = s_madvise_runs.load();
    return s;
}

void llama_prompt_hint::set(llama_seq_id seq, const llama_token * toks, size_t n) {
    std::lock_guard<std::mutex> lock(mu);
    seq_id = n > 0 ? seq : -1;
    tokens.assign(toks, toks + (toks ? n : 0));
}

void llama_prompt_hint_next_window(llama_prompt_hint & hint, llama_seq_id seq,
                                   llama_pos p_first, llama_pos p_last,
                                   llama_token t_first, llama_token t_last,
                                   int64_t n_tok, int64_t n_prev, llama_prompt_window & out) {
    out = llama_prompt_window{};

    std::lock_guard<std::mutex> lock(hint.mu);
    const auto & toks = hint.tokens;
    const int64_t n = (int64_t) toks.size();
    if (hint.seq_id != seq || n == 0 || p_first < 0 || p_last < p_first || p_last >= n ||
        toks[(size_t) p_first] != t_first || toks[(size_t) p_last] != t_last) {
        return;
    }
    out.prefill  = true;
    out.w_start  = (int64_t) p_last + 1;
    out.w_end    = std::min<int64_t>(n, out.w_start + n_tok);
    out.win_base = std::max<int64_t>(0, out.w_start - n_prev);
    if (out.w_start < out.w_end) {
        out.win.assign(toks.begin() + out.win_base, toks.begin() + out.w_end);
    }
}
