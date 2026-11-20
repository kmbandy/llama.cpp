// WP_SPINE_SPAN_TRACE=1 (default OFF): spine-side interval timeline. Same record
// layout, TSV columns and CLOCK_REALTIME stamps as the worker span trace
// (WP_WORKER_SPAN_TRACE in tools/wp-expert-worker/wp-expert-worker.cpp), so
// the offline merger (scratch/timeline/tl_merge.py) can join both sides on one clock.
//
// Off = every hook is one test of g_span_on (latched at static init).
// Records go to a preallocated ring (calloc'd only when on). Flushed from the
// recording thread at 90% full (try-lock, never blocks), and at exit (atexit).
// WP_SPINE_SPAN_FILE default: wp-spine-span.<pid>.tsv in the current directory.
//
// Two record families share the ring:
//   MARK / SPAN: zero-width or overlay records (may overlap other records).
//   STATE (S_*): per-thread contiguous tiling. Each thread's time between
//     first state call and end_thread() is cut into S_ spans with no gaps.
//     A transition closes the open span and opens the next. Scope restores the
//     enclosing state on exit (nested phases inside a CPU split, for example).
//   ROLE: one per recording thread, aux = role id (names in the TSV header).
//
// Record fields: kind, layer, page_layer, seq, tid, t0, t1, aux.
//   layer / seq: request layer and wire seq_id where known (-1 / 0 otherwise).
//     S_SPLIT_* / S_SYNC / S_SCHED: seq = scheduler split id (0xFFFFFFFF = none).
//   aux: per kind, see the comment on each kind below.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

#include <time.h>
#include <unistd.h>

namespace pipe_span {

enum span_kind : uint8_t {
    // MARK / SPAN records (not tiled).
    K_MARK_SPLIT_LAUNCHED = 1,  // zero width: graph thread, split launch returned (seq=split, aux=1 GPU / 0 CPU)
    K_RA_JOB              = 2,  // recv-ahead job span on a reader thread (seq=wire seq_id, layer, aux=worker index)

    // STATE records (tiling). Kinds >= 32.
    S_GRAPH_PREP = 32,   // graph compute entry until the first split begins (alloc, setup)
    S_SPLIT_PREP,        // split begin: input staging / copies (seq=split, aux=1 GPU / 0 CPU)
    S_SPLIT_LAUNCH,      // ggml_backend_graph_compute_async of one split (seq=split, aux=1 GPU / 0 CPU)
    S_SCHED,             // scheduler host work between splits and after launch (seq=split)
    S_SYNC,              // host blocked on backend / event sync (seq=split or 0xFFFFFFFF, aux=1 GPU / 0 CPU)
    S_ISS_DRAIN,         // issue op: wait_drain + failure check (layer, seq, aux=group)
    S_ISS_IO_LOCK,       // issue op: io_mutex_ acquire
    S_ISS_ACT,           // issue op: activation copy and chunk assignment (make_assignments)
    S_ISS_HINTS,         // issue op: predicted-hint flush / prefetch / enqueue_prediction
    S_ISS_PLAN,          // issue op: begin_dispatch (plan, encode, frame enqueue; excludes S_ISS_ENQ and pool)
    S_ISS_SCORE,         // issue op: score summary frame
    S_ISS_ENQUEUE,       // issue op: post-send hints and wait_enqueue (reader job post)
    S_ISS_ENQ,           // enqueue_frame into a socket writer queue (seq, aux=payload bytes)
    S_ISS_OTHER,         // issue op bookkeeping not covered above
    S_ISS_POST,          // graph thread, WP_ISSUE_OFFLOAD: drain + copy activations/experts/weights into the job + post
    S_ISS_JOIN,          // graph thread, WP_ISSUE_OFFLOAD: wait op blocked until its context's issue job has run
    S_WAIT_LOCK,         // wait op: io_mutex_ acquire (aux=group)
    S_WAIT_BLOCK,        // wait op: finish_dispatch (remote wait; includes fold inside the dispatcher)
    S_WAIT_UNPACK,       // wait op: copy result into dst / zero-copy slot (aux=group)
    S_WAIT_OTHER,        // wait op bookkeeping
    S_RA_IDLE,           // reader thread: waiting for a job
    S_RA_RECV,           // reader thread: pipe_recv_frame of one chunk (seq, layer, aux=worker index)
    S_RA_DECODE,         // reader thread: pipe_decode_expert_partial_chunk
    S_RA_COPY,           // reader thread: validate and scatter chunk into job output
    S_RA_BOOK,           // reader thread: job bookkeeping and publish
    S_WR_IDLE,           // socket writer: waiting for a frame
    S_WR_SEND,           // socket writer: pipe_send_frame (seq, layer, aux=payload bytes)
    S_WR_BOOK,           // socket writer: writer log
    S_POOL_IDLE,         // pool thread: waiting for a task
    S_POOL_TASK,         // pool thread: one parallel_for range (aux=range length)
    S_POOL_WAIT,         // caller thread: waiting for pool ranges to finish (aux=ranges pending)
    S_ROLE = 63,         // thread role record, aux = role id
    // Local-expert (WP_LOCAL_EXPERT_OWNER) states, numbered after S_ROLE (63 is taken).
    S_ISS_LOCAL_PREP = 64,  // issue op: local provider prepare (ExpertPool::ensure_resident, incl. prefetch submit); seq=0, aux=group
    S_WAIT_LOCAL_REL = 65,  // local release (wait op, or a stale prepare's release): ExpertPool::release; aux=group (-1 none)
};

enum role_id : int64_t {
    ROLE_GRAPH = 1,       // graph compute thread (spine decode / ggml scheduler)
    ROLE_RA_READER = 2,   // recv-ahead reader (reader_loop)
    ROLE_WRITER = 3,      // socket writer (writer_loop)
    ROLE_POOL = 4,        // parallel_for pool worker
    ROLE_WAIT_BG = 5,     // background wait thread (wait_bg_loop)
    ROLE_ISSUE = 6,       // WP_ISSUE_OFFLOAD issue thread (issue_loop): runs the issue op body in job order
};

// Scheduler event ids passed by ggml (ggml_backend_sched_span_hook_t, ggml-backend.h).
enum sched_event : int {
    SCHED_SPLIT_BEGIN = 1,
    SCHED_LAUNCH_BEGIN = 2,
    SCHED_LAUNCHED = 3,
    SCHED_SYNC_BEGIN = 4,
    SCHED_SYNC_END = 5,
};

inline const char * kind_name(uint8_t k) {
    switch (k) {
        case K_MARK_SPLIT_LAUNCHED: return "MARK_SPLIT_LAUNCHED";
        case K_RA_JOB:              return "RA_JOB";
        case S_GRAPH_PREP:          return "S_GRAPH_PREP";
        case S_SPLIT_PREP:          return "S_SPLIT_PREP";
        case S_SPLIT_LAUNCH:        return "S_SPLIT_LAUNCH";
        case S_SCHED:               return "S_SCHED";
        case S_SYNC:                return "S_SYNC";
        case S_ISS_DRAIN:           return "S_ISS_DRAIN";
        case S_ISS_IO_LOCK:         return "S_ISS_IO_LOCK";
        case S_ISS_ACT:             return "S_ISS_ACT";
        case S_ISS_HINTS:           return "S_ISS_HINTS";
        case S_ISS_PLAN:            return "S_ISS_PLAN";
        case S_ISS_SCORE:           return "S_ISS_SCORE";
        case S_ISS_ENQUEUE:         return "S_ISS_ENQUEUE";
        case S_ISS_ENQ:             return "S_ISS_ENQ";
        case S_ISS_OTHER:           return "S_ISS_OTHER";
        case S_ISS_POST:            return "S_ISS_POST";
        case S_ISS_JOIN:            return "S_ISS_JOIN";
        case S_WAIT_LOCK:           return "S_WAIT_LOCK";
        case S_WAIT_BLOCK:          return "S_WAIT_BLOCK";
        case S_WAIT_UNPACK:         return "S_WAIT_UNPACK";
        case S_WAIT_OTHER:          return "S_WAIT_OTHER";
        case S_RA_IDLE:             return "S_RA_IDLE";
        case S_RA_RECV:             return "S_RA_RECV";
        case S_RA_DECODE:           return "S_RA_DECODE";
        case S_RA_COPY:             return "S_RA_COPY";
        case S_RA_BOOK:             return "S_RA_BOOK";
        case S_WR_IDLE:             return "S_WR_IDLE";
        case S_WR_SEND:             return "S_WR_SEND";
        case S_WR_BOOK:             return "S_WR_BOOK";
        case S_POOL_IDLE:           return "S_POOL_IDLE";
        case S_POOL_TASK:           return "S_POOL_TASK";
        case S_POOL_WAIT:           return "S_POOL_WAIT";
        case S_ROLE:                return "ROLE";
        case S_ISS_LOCAL_PREP:      return "S_ISS_LOCAL_PREP";
        case S_WAIT_LOCAL_REL:      return "S_WAIT_LOCAL_REL";
        default:                    return "?";
    }
}

struct rec {
    uint8_t  kind;
    int16_t  layer;
    int16_t  page_layer;
    uint32_t seq;
    uint32_t tid;
    int64_t  t0_ns;
    int64_t  t1_ns;
    int64_t  aux;
};

struct ring {
    static constexpr size_t kCap = size_t(1) << 22;   // 4M records
    rec *                 buf = nullptr;
    FILE *                f = nullptr;
    std::atomic<uint64_t> idx{0};        // next record index
    std::atomic<uint64_t> flushed{0};    // records [0, flushed) are on disk
    std::atomic<uint64_t> dropped{0};    // records lost to a full, unflushed ring
    std::atomic<uint32_t> next_tid{1};
    std::mutex            flush_mu;
};

inline ring * g_ring = nullptr;

inline int64_t now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (int64_t) ts.tv_sec * 1000000000LL + (int64_t) ts.tv_nsec;
}

// Writes records [flushed, idx) that are complete. block=false: skip if another
// thread is already flushing (a recording thread must never wait on I/O).
inline void flush(bool block) {
    ring * r = g_ring;
    if (r == nullptr) { return; }
    std::unique_lock<std::mutex> lk(r->flush_mu, std::defer_lock);
    if (block) { lk.lock(); } else if (!lk.try_lock()) { return; }
    const uint64_t hi = r->idx.load(std::memory_order_acquire);
    uint64_t lo = r->flushed.load(std::memory_order_relaxed);
    if (hi - lo > ring::kCap) { lo = hi - ring::kCap; }
    for (uint64_t i = lo; i < hi; ++i) {
        const rec & x = r->buf[i % ring::kCap];
        if (x.kind == 0) { continue; }
        std::fprintf(r->f, "%s\t%d\t%d\t%u\t%u\t%lld\t%lld\t%lld\n",
                     kind_name(x.kind), (int) x.layer, (int) x.page_layer,
                     (unsigned) x.seq, (unsigned) x.tid, (long long) x.t0_ns,
                     (long long) x.t1_ns, (long long) x.aux);
    }
    r->flushed.store(hi, std::memory_order_relaxed);
    if (block) {
        std::fprintf(r->f, "# dropped %llu\n",
                     (unsigned long long) r->dropped.load(std::memory_order_relaxed));
    }
    std::fflush(r->f);
}

inline bool init() {
    const char * e = std::getenv("WP_SPINE_SPAN_TRACE");
    if (e == nullptr || e[0] != '1') { return false; }
    std::string path;
    if (const char * p = std::getenv("WP_SPINE_SPAN_FILE"); p != nullptr && p[0] != '\0') {
        path = p;
    } else {
        path = "wp-spine-span." + std::to_string((long) ::getpid()) + ".tsv";
    }
    ring * r = new ring();   // intentionally leaked: used by detached threads
    r->buf = static_cast<rec *>(std::calloc(ring::kCap, sizeof(rec)));
    r->f   = r->buf != nullptr ? std::fopen(path.c_str(), "w") : nullptr;
    if (r->f == nullptr) {
        std::fprintf(stderr, "WP_SPINE_SPAN_TRACE: cannot open %s; trace disabled\n", path.c_str());
        std::free(r->buf);
        delete r;
        return false;
    }
    std::fprintf(r->f, "kind_name\tlayer\tpage_layer\tseq\ttid\tt0_ns\tt1_ns\taux\n");
    std::fprintf(r->f, "# roles: 1=GRAPH 2=RA_READER 3=WRITER 4=POOL 5=WAIT_BG 6=ISSUE\n");
    std::fprintf(r->f, "# aux: MARK_SPLIT_LAUNCHED/S_SPLIT_*/S_SYNC: 1=GPU 0=CPU; RA_JOB: worker index;"
                       " S_RA_RECV: worker index; S_WR_SEND/S_ISS_ENQ: payload bytes;"
                       " S_POOL_TASK: range length; S_ISS_*/S_WAIT_*: expert group (-1 none)\n");
    g_ring = r;
    std::atexit([] { flush(true); });
    std::fprintf(stderr, "spine: WP_SPINE_SPAN_TRACE on, writing %s\n", path.c_str());
    return true;
}

// Latched once (dynamic init). Read as a plain bool on every hot path.
inline const bool g_span_on = init();
inline bool on() { return g_span_on; }

// Explicit interval [t0, t1] in CLOCK_REALTIME ns (MARK / SPAN records).
inline void span(uint8_t kind, int layer, uint32_t seq, int64_t t0, int64_t t1, int64_t aux,
                 int page_layer = -1) {
    if (!g_span_on) { return; }
    ring * r = g_ring;
    static thread_local uint32_t tid = 0;
    if (tid == 0) { tid = r->next_tid.fetch_add(1, std::memory_order_relaxed); }
    const uint64_t i  = r->idx.fetch_add(1, std::memory_order_relaxed);
    const uint64_t fl = r->flushed.load(std::memory_order_relaxed);
    if (i - fl >= ring::kCap) {
        r->dropped.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    rec & x = r->buf[i % ring::kCap];
    x.layer      = (int16_t) layer;
    x.page_layer = (int16_t) page_layer;
    x.seq        = seq;
    x.tid        = tid;
    x.t0_ns      = t0;
    x.t1_ns      = t1;
    x.aux        = aux;
    std::atomic_thread_fence(std::memory_order_release);
    x.kind       = kind;                  // written last: 0 means "not yet"
    if (i - fl >= ring::kCap / 10 * 9) { flush(false); }
}

// Thread state, tiled per thread. last_t is the start of the open span.
struct tls_state {
    uint8_t  kind = 0;
    int16_t  layer = -1;
    uint32_t seq = 0;
    int64_t  aux = 0;
    int64_t  last_t = 0;
    bool     active = false;
};
inline thread_local tls_state g_st;

// Close the open span at t (never backwards) and open `kind` at t.
inline void switch_at(uint8_t kind, int layer, uint32_t seq, int64_t aux, int64_t t) {
    tls_state & s = g_st;
    if (s.active) {
        if (t < s.last_t) { t = s.last_t; }
        if (t > s.last_t) { span(s.kind, s.layer, s.seq, s.last_t, t, s.aux); }
    }
    s.kind = kind; s.layer = (int16_t) layer; s.seq = seq; s.aux = aux; s.last_t = t; s.active = true;
}

// Open a new state now (closes the previous one now).
inline void set_state(uint8_t kind, int layer, uint32_t seq, int64_t aux = 0) {
    if (!g_span_on) { return; }
    switch_at(kind, layer, seq, aux, now_ns());
}

// Close the open state now and stop tiling on this thread until the next set_state().
inline void end_thread() {
    if (!g_span_on) { return; }
    tls_state & s = g_st;
    if (s.active) {
        const int64_t t = now_ns();
        if (t > s.last_t) { span(s.kind, s.layer, s.seq, s.last_t, t, s.aux); }
    }
    s.active = false;
}

// Zero-width record at now.
inline void mark(uint8_t kind, int layer, uint32_t seq, int64_t aux) {
    if (!g_span_on) { return; }
    const int64_t t = now_ns();
    span(kind, layer, seq, t, t, aux);
}

// RAII state: enter sets the state; exit restores the enclosing state exactly.
struct Scope {
    tls_state saved;
    bool      on;
    Scope(uint8_t kind, int layer, uint32_t seq, int64_t aux = 0) : on(g_span_on) {
        if (on) {
            saved = g_st;
            set_state(kind, layer, seq, aux);
        }
    }
    ~Scope() {
        if (on) {
            const int64_t t = now_ns();
            switch_at(saved.kind, saved.layer, saved.seq, saved.aux, t);
            if (!saved.active) { g_st.active = false; }
        }
    }
    Scope(const Scope &) = delete;
    Scope & operator=(const Scope &) = delete;
};

// Thread lifetime: writes the ROLE record, closes the thread's last state on exit.
struct ThreadGuard {
    bool on;
    explicit ThreadGuard(int64_t role) : on(g_span_on) {
        if (on) { mark(S_ROLE, -1, 0, role); }
    }
    ~ThreadGuard() {
        if (on) { end_thread(); }
    }
    ThreadGuard(const ThreadGuard &) = delete;
    ThreadGuard & operator=(const ThreadGuard &) = delete;
};

// Scheduler split hook body (ggml_backend_sched_span_hook_t). Maps ggml events to states.
inline void sched_event(int ev, int split_id, int n_splits, int is_gpu) {
    if (!g_span_on) { return; }
    (void) n_splits;
    const uint32_t seq = split_id < 0 ? 0xFFFFFFFFu : (uint32_t) split_id;
    switch (ev) {
        case SCHED_SPLIT_BEGIN:   set_state(S_SPLIT_PREP, -1, seq, is_gpu); break;
        case SCHED_LAUNCH_BEGIN:  set_state(S_SPLIT_LAUNCH, -1, seq, is_gpu); break;
        case SCHED_LAUNCHED:      mark(K_MARK_SPLIT_LAUNCHED, -1, seq, is_gpu); set_state(S_SCHED, -1, seq, is_gpu); break;
        case SCHED_SYNC_BEGIN:    set_state(S_SYNC, -1, seq, is_gpu); break;
        case SCHED_SYNC_END:      set_state(S_SCHED, -1, seq, is_gpu); break;
        default:                  break;
    }
}

}  // namespace pipe_span
