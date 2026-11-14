// CPU-only unit test for the model-agnostic pinned LRU page cache (src/llama-engram-pin.h).
// Uses an anonymous mmap as the table and injected mlock/munlock/madvise hooks, no model.

#include "testing.h"

#include "llama-engram-pin.h"

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>

// hook recording: the cache calls these from its worker thread
static std::mutex g_mu;
static std::vector<uintptr_t> g_pinned;     // mlock addresses, in call order
static std::vector<uintptr_t> g_unpinned;   // munlock addresses, in call order
static std::vector<int>       g_advice;     // madvise advice values
static bool                   g_fail_mlock = false;

// the cache merges adjacent pages into one call per run, so each hook call records every page it covers
static void record_pages(std::vector<uintptr_t> & out, const void * addr, size_t len) {
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    for (size_t k = 0; k < len / page; ++k) {
        out.push_back((uintptr_t) addr + k * page);
    }
}

static int hook_mlock(const void * addr, size_t len) {
    std::lock_guard<std::mutex> lock(g_mu);
    record_pages(g_pinned, addr, len);
    if (g_fail_mlock) {
        errno = ENOMEM;
        return -1;
    }
    return 0;
}

static int hook_munlock(const void * addr, size_t len) {
    std::lock_guard<std::mutex> lock(g_mu);
    record_pages(g_unpinned, addr, len);
    return 0;
}

static int hook_madvise(void *, size_t, int advice) {
    std::lock_guard<std::mutex> lock(g_mu);
    g_advice.push_back(advice);
    return 0;
}

static void reset_hooks(bool fail_mlock) {
    std::lock_guard<std::mutex> lock(g_mu);
    g_pinned.clear();
    g_unpinned.clear();
    g_advice.clear();
    g_fail_mlock = fail_mlock;
}

template <typename T>
static std::vector<T> snapshot(std::vector<T> & v) {
    std::lock_guard<std::mutex> lock(g_mu);
    return v;
}

static int g_warn_count = 0;
static void log_counter(ggml_log_level level, const char * text, void *) {
    (void) level;
    if (std::strstr(text, "mlock failed") != nullptr) {
        g_warn_count++;
    }
}

struct anon_map {
    char * base = nullptr;
    size_t len  = 0;
    anon_map(size_t n) : len(n) {
        void * p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        base = p == MAP_FAILED ? nullptr : (char *) p;
    }
    ~anon_map() {
        if (base) {
            munmap(base, len);
        }
    }
};

static llama_engram_pin_config hooked_cfg(size_t page, size_t prefill_pages, size_t decode_pages) {
    llama_engram_pin_config cfg;
    cfg.log_tag              = "test pin";
    cfg.prefill_budget_bytes = prefill_pages * page;
    cfg.decode_budget_bytes  = decode_pages * page;
    cfg.mlock_fn   = hook_mlock;
    cfg.munlock_fn = hook_munlock;
    cfg.madvise_fn = hook_madvise;
    return cfg;
}

static void check_lru_order(testing & t) {
    llama_engram_pin_cache probe(llama_engram_pin_config{});
    const size_t page = probe.page_size();
    anon_map map(16 * page);
    t.assert_true("anonymous map", map.base != nullptr);
    if (!map.base) {
        return;
    }
    auto pg = [&](size_t k) { return (uintptr_t) (map.base + k * page); };

    reset_hooks(false);
    {
        llama_engram_pin_cache cache(hooked_cfg(page, 3, 3));
        cache.touch_pages({ pg(0) }, true, "A");
        cache.touch_pages({ pg(1) }, true, "B");
        cache.touch_pages({ pg(2) }, true, "C");
        cache.wait_idle();
        t.assert_equal("no eviction below budget", (size_t) 0, snapshot(g_unpinned).size());

        cache.touch_pages({ pg(3) }, true, "D");   // [D C B A] -> evicts A
        cache.touch_pages({ pg(1) }, true, "B2");  // refresh B -> [B D C]
        cache.touch_pages({ pg(4) }, true, "E");   // [E B D C] -> evicts C
        cache.wait_idle();
        auto un = snapshot(g_unpinned);
        t.assert_true("evicted in LRU order A then C", un.size() == 2 && un[0] == pg(0) && un[1] == pg(2));
        t.assert_equal("resident after eviction", (size_t) 3, cache.resident_pages());
    }
}

static void check_budget_trim(testing & t) {
    llama_engram_pin_cache probe(llama_engram_pin_config{});
    const size_t page = probe.page_size();
    anon_map map(16 * page);
    if (!map.base) {
        t.assert_true("anonymous map", false);
        return;
    }
    auto pg = [&](size_t k) { return (uintptr_t) (map.base + k * page); };

    reset_hooks(false);
    llama_engram_pin_cache cache(hooked_cfg(page, 5, 2));
    for (size_t k = 0; k < 5; ++k) {
        cache.touch_pages({ pg(k) }, true, "prefill");
    }
    cache.wait_idle();
    t.assert_equal("prefill fills to its budget", (size_t) 5, cache.resident_pages());

    // entering decode: the next touch trims to the decode budget, LRU tail first
    cache.touch_pages({ pg(5) }, false, "decode");
    cache.wait_idle();
    t.assert_equal("decode trims to decode budget", (size_t) 2, cache.resident_pages());
    auto un = snapshot(g_unpinned);
    t.assert_equal("four pages unpinned by the trim", (size_t) 4, un.size());
    t.assert_true("oldest page unpinned first", !un.empty() && un[0] == pg(0));
}

static void check_mlock_fallback(testing & t) {
    llama_engram_pin_cache probe(llama_engram_pin_config{});
    const size_t page = probe.page_size();
    anon_map map(16 * page);
    if (!map.base) {
        t.assert_true("anonymous map", false);
        return;
    }
    auto pg = [&](size_t k) { return (uintptr_t) (map.base + k * page); };

    // three non-adjacent pages -> three runs, each mlock fails
    reset_hooks(true);
    g_warn_count = 0;
    llama_log_set(log_counter, nullptr);
    {
        llama_engram_pin_cache cache(hooked_cfg(page, 8, 8));
        cache.touch_pages({ pg(0), pg(2), pg(4) }, true, "fallback");
        cache.touch_pages({ pg(6) }, true, "fallback2");
        cache.wait_idle();
        auto st = cache.stats();
        t.assert_equal("mlock failures counted per run", (size_t) 4, st.n_mlock_fail);
        t.assert_equal("failed runs advised", (size_t) 4, st.n_madvise_runs);
        auto adv = snapshot(g_advice);
        t.assert_true("advice is MADV_WILLNEED", adv.size() == 4 && adv[0] == MADV_WILLNEED);
    }
    llama_log_set(nullptr, nullptr);
    t.assert_equal("fallback logged once", 1, g_warn_count);

    // madvise_fallback off: failure is counted, nothing is advised
    reset_hooks(true);
    {
        auto cfg = hooked_cfg(page, 8, 8);
        cfg.madvise_fallback = false;
        llama_engram_pin_cache cache(cfg);
        cache.touch_pages({ pg(0) }, true, "warn-only");
        cache.wait_idle();
        t.assert_true("warn-only path does not advise", snapshot(g_advice).empty());
    }
}

static void check_row_pages(testing & t) {
    llama_engram_pin_cache probe(llama_engram_pin_config{});
    const size_t page = probe.page_size();
    anon_map map(8 * page);
    if (!map.base) {
        t.assert_true("anonymous map", false);
        return;
    }
    // padded rows: a 200-byte stride (not a page multiple) with row 20 out of range
    const llama_row_span span{ map.base, 200, 10 };
    const int32_t rows[] = { 0, 1, 20, -1, 3 };
    std::vector<uintptr_t> out;
    probe.rows_to_pages(span, rows, 5, out);
    // rows 0,1,3 start at 0,200,600: all inside page 0
    t.assert_true("rows 0,1,3 all on page 0", out.size() == 3 && out[0] == (uintptr_t) map.base && out[2] == (uintptr_t) map.base);

    // a 6000-byte row (padded ML8 style) crosses a page boundary
    const llama_row_span wide{ map.base, 6000, 4 };
    const int32_t wrow[] = { 1 };
    out.clear();
    probe.rows_to_pages(wide, wrow, 1, out);
    t.assert_true("row 1 of 6000B spans pages 1 and 2", out.size() == 2 &&
        out[0] == (uintptr_t) (map.base + 1 * page) && out[1] == (uintptr_t) (map.base + 2 * page));
}

static void check_prompt_window(testing & t) {
    llama_prompt_hint hint;
    std::vector<llama_token> toks(10);
    for (int i = 0; i < 10; ++i) {
        toks[i] = 100 + i;
    }
    hint.set(7, toks.data(), toks.size());

    llama_prompt_window w;
    llama_prompt_hint_next_window(hint, 7, 0, 3, 100, 103, 4, 3, w);
    t.assert_true("prompt ubatch matches", w.prefill);
    t.assert_equal("next window start", (int64_t) 4, w.w_start);
    t.assert_equal("next window end", (int64_t) 8, w.w_end);
    t.assert_equal("look-back base", (int64_t) 1, w.win_base);
    t.assert_equal("token at 4", (llama_token) 104, w.at(4));

    llama_prompt_hint_next_window(hint, 7, 0, 3, 100, 999, 4, 3, w);
    t.assert_true("token mismatch disables hint", !w.prefill);

    llama_prompt_hint_next_window(hint, 8, 0, 3, 100, 103, 4, 3, w);
    t.assert_true("other sequence disables hint", !w.prefill);

    llama_prompt_hint_next_window(hint, 7, 8, 9, 108, 109, 4, 3, w);
    t.assert_true("end of prompt: empty window", w.prefill && w.w_start == w.w_end);
}

static void check_shutdown(testing & t) {
    llama_engram_pin_cache probe(llama_engram_pin_config{});
    const size_t page = probe.page_size();
    anon_map map(16 * page);
    if (!map.base) {
        t.assert_true("anonymous map", false);
        return;
    }
    reset_hooks(false);
    {
        // jobs are still queued when the destructor runs: it must drain them and join
        llama_engram_pin_cache cache(hooked_cfg(page, 4, 4));
        for (size_t k = 0; k < 8; ++k) {
            cache.touch_pages({ (uintptr_t) (map.base + k * page) }, true, "shutdown");
        }
    }
    // 8 pins and 4 unpins by eviction; all ran before the destructor returned
    t.assert_equal("queued jobs drained on destruction", (size_t) 8, snapshot(g_pinned).size());
    t.assert_equal("trim unpins drained on destruction", (size_t) 4, snapshot(g_unpinned).size());

    // a cache that never touched anything never starts a worker and destructs at once
    { llama_engram_pin_cache idle(hooked_cfg(page, 4, 4)); }
    t.assert_true("idle cache destructs", true);
}

static void check_env_budget(testing & t) {
    setenv("TEST_ENGRAM_PIN_MB", "3", 1);
    t.assert_equal("env budget in MiB", (size_t) 3 << 20, llama_engram_pin_env_budget_bytes("TEST_ENGRAM_PIN_MB", 800));
    unsetenv("TEST_ENGRAM_PIN_MB");
    t.assert_equal("unset env uses default", (size_t) 800 << 20, llama_engram_pin_env_budget_bytes("TEST_ENGRAM_PIN_MB", 800));
}
#endif

int main() {
    testing t;
#if defined(__linux__) || defined(__APPLE__)
    t.test("rows_to_pages", [&] (testing & t) { check_row_pages(t); });
    t.test("lru_order", [&] (testing & t) { check_lru_order(t); });
    t.test("budget_trim", [&] (testing & t) { check_budget_trim(t); });
    t.test("mlock_fallback", [&] (testing & t) { check_mlock_fallback(t); });
    t.test("prompt_window", [&] (testing & t) { check_prompt_window(t); });
    t.test("shutdown", [&] (testing & t) { check_shutdown(t); });
    t.test("env_budget", [&] (testing & t) { check_env_budget(t); });
#else
    t.test("skipped on this platform", [&] (testing & t) { t.skip("mlock/madvise pin cache is POSIX-only"); });
#endif
    return t.summary();
}
