#pragma once

// Model-agnostic pinned LRU page cache for host-mapped, row-gathered tables (DeepSeek-4.1 engram
// tables, Qwen3.8 PLE table). Factored out of the DS4.1 engram pin cache in src/models/deepseek41.cpp.
//
// A gather whose pages are not resident faults them in synchronously from NVMe. Under memory
// pressure plain page cache (and MADV_WILLNEED) gets evicted before the gather reads it, so the
// pages a step reads are mlock()ed in one LRU cache instead. mlock/munlock run on one background
// thread in submission order. Only residency changes; the indices and the gather are unchanged.
//
// If mlock fails (no RLIMIT_MEMLOCK / no CAP_IPC_LOCK) and madvise_fallback is set, the failed run
// is advised with MADV_WILLNEED instead and a single log line says so.

#include "llama.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <list>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

// A row-indexed host table: row r occupies [base + r*row_bytes, base + (r+1)*row_bytes).
// For a ggml tensor pass data, nb[1] (row stride, so padded ML8_4 rows are covered) and ne[1].
struct llama_row_span {
    const void * base      = nullptr;
    size_t       row_bytes = 0;
    int64_t      n_rows    = 0;
};

struct llama_engram_pin_config {
    // prefix of the log lines
    const char * log_tag = "engram pin cache";

    // LRU budgets in bytes; prefill is used while a prompt ubatch of the hinted sequence runs,
    // decode otherwise. Setting a smaller budget trims the LRU tail on the next touch.
    size_t prefill_budget_bytes = size_t(800) << 20;
    size_t decode_budget_bytes  = size_t(200) << 20;

    // on mlock failure: MADV_WILLNEED the failed run and log once. false = warn-only (legacy path)
    bool madvise_fallback = true;

    // test hooks; nullptr = the libc call
    int (*mlock_fn)(const void * addr, size_t len)              = nullptr;
    int (*munlock_fn)(const void * addr, size_t len)            = nullptr;
    int (*madvise_fn)(void * addr, size_t len, int advice)      = nullptr;
};

// budget in bytes from an environment variable holding MiB; default_mb when unset or empty
size_t llama_engram_pin_env_budget_bytes(const char * env_name, size_t default_mb);

struct llama_engram_pin_stats {
    size_t n_pin_runs      = 0;   // contiguous page runs passed to mlock
    size_t n_mlock_fail    = 0;   // runs whose mlock failed
    size_t n_madvise_runs  = 0;   // failed runs advised with MADV_WILLNEED instead
};

class llama_engram_pin_cache {
public:
    explicit llama_engram_pin_cache(llama_engram_pin_config cfg);
    // drains the queued mlock/munlock jobs, then stops and joins the worker
    ~llama_engram_pin_cache();

    llama_engram_pin_cache(const llama_engram_pin_cache &) = delete;
    llama_engram_pin_cache & operator=(const llama_engram_pin_cache &) = delete;

    // page-start addresses overlapped by the given rows (unsorted, may repeat); out-of-range rows skipped
    void rows_to_pages(const llama_row_span & span, const int32_t * rows, size_t n, std::vector<uintptr_t> & out) const;

    // mark the pages of these rows most recently used, pin the new ones, unpin past the budget
    void touch_rows(const llama_row_span & span, const int32_t * rows, size_t n, bool prefill, const char * what);

    // same for explicit page addresses (sorted and deduplicated here)
    void touch_pages(std::vector<uintptr_t> pages, bool prefill, const char * what);

    // blocks until every queued mlock/munlock job has run
    void wait_idle();

    size_t resident_pages() const;
    size_t page_size() const { return page; }
    llama_engram_pin_stats stats() const;

private:
    size_t budget_pages(bool prefill) const;
    void enqueue(bool pin, std::vector<uintptr_t> && pages);
    void worker_main();
    void run_job(bool pin, const std::vector<uintptr_t> & pages);

    llama_engram_pin_config cfg;
    uintptr_t page = 4096;

    // LRU: front = most recently used
    mutable std::mutex mu;
    std::list<uintptr_t> lru;
    std::unordered_map<uintptr_t, std::list<uintptr_t>::iterator> where;

    // background worker (lazily started, joined in the destructor)
    std::mutex q_mu;
    std::condition_variable q_cv;
    std::condition_variable idle_cv;
    std::deque<std::pair<bool, std::vector<uintptr_t>>> jobs; // (pin?, sorted pages)
    size_t n_busy = 0;      // queued + running jobs, under q_mu
    bool   started = false; // under q_mu
    bool   stop    = false; // under q_mu
    std::thread worker;

    std::atomic<int>  n_logged{0};
    std::atomic<bool> fallback_logged{false};
    std::atomic<size_t> s_pin_runs{0}, s_mlock_fail{0}, s_madvise_runs{0};
};

// The prompt registered for one sequence, indexed by position (llama_set_prompt_hint).
struct llama_prompt_hint {
    std::mutex               mu;
    llama_seq_id             seq_id = -1;
    std::vector<llama_token> tokens;

    // n == 0 clears the hint
    void set(llama_seq_id seq, const llama_token * toks, size_t n);
};

// The hint's view of the NEXT ubatch after a ubatch covering positions [p_first, p_last] of the
// hinted sequence. prefill is true only when the ubatch is a prompt ubatch of the hinted sequence
// (both end tokens match the hint at their positions). Then [w_start, w_end) is the next window
// (empty at the end of the prompt) and win holds the hint tokens from win_base = max(0, w_start - n_prev)
// up to w_end, so at(p) is the token at absolute position p for win_base <= p < w_end.
struct llama_prompt_window {
    bool    prefill  = false;
    int64_t w_start  = 0;
    int64_t w_end    = 0;
    int64_t win_base = 0;
    std::vector<llama_token> win;

    llama_token at(int64_t p) const { return win[(size_t) (p - win_base)]; }
};

void llama_prompt_hint_next_window(llama_prompt_hint & hint, llama_seq_id seq,
                                   llama_pos p_first, llama_pos p_last,
                                   llama_token t_first, llama_token t_last,
                                   int64_t n_tok, int64_t n_prev, llama_prompt_window & out);
