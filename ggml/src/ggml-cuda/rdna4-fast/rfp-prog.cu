// rfp-prog.cu -- program recorder of the persistent runner (rfp-prog.h).

#include "rfp-prog.h"
#include "rfp-runner.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct rfp_prog {
    rfp_phase * d_phases = nullptr;
    char *      d_args   = nullptr;
    int         n        = 0;
    size_t      lds      = 0;
    int         dev      = -1;   // rfp_dev_slot() at build time
};

struct rfp_seglist {
    std::vector<rfp_prog *> progs;   // segment programs of one step, in launch order (owned)
};

namespace {

struct rec_state {
    bool active = false;
    std::vector<rfp_phase> phases;
    std::vector<size_t>    arg_off;   // offset of each phase's args in the arena (args pointer patched at upload)
    std::vector<char>      arena;
    std::vector<char>      forced;    // per phase: rfp_rec_no_barrier was called on it
    size_t                 lds = 0;
    // barrier epoch: the ranges read / written by the phases since the last barrier (any two of them may overlap in time)
    std::vector<rfp_rng>   ep_r, ep_w;
};

thread_local rec_state g_rec;

// segmented recording (rfp-prog.h): RECORD builds and launches each light segment, REPLAY launches stored ones
enum seg_mode { SEG_OFF = 0, SEG_RECORD, SEG_REPLAY };
struct seg_state {
    int mode = SEG_OFF;
    rfp_seg_launch_fn launch = nullptr;
    std::vector<rfp_prog *> progs;   // RECORD: built programs (owned); REPLAY: the stored ones (borrowed)
    size_t next = 0;                 // REPLAY: next stored program
    bool cur = false;                // REPLAY: the open segment has phases
    bool failed = false;
};
thread_local seg_state g_seg;

constexpr size_t RFP_ARG_ALIGN = 16;

bool env_flag(const char * name) {
    const char * e = std::getenv(name);
    return e && std::atoi(e) != 0;
}

bool overlap(const rfp_rng & a, const rfp_rng & b) {
    if (!a.p || !b.p || !a.bytes || !b.bytes) return false;
    const uintptr_t a0 = (uintptr_t) a.p, b0 = (uintptr_t) b.p;
    return a0 < b0 + b.bytes && b0 < a0 + a.bytes;
}

bool overlaps_any(const rfp_rng & r, const std::vector<rfp_rng> & v) {
    for (const rfp_rng & e : v) {
        if (overlap(r, e)) return true;
    }
    return false;
}

// Close the epoch: the phases recorded so far complete before the next phase starts (barrier after the last phase).
// A phase the caller marked independent (rfp_rec_no_barrier) keeps its missing barrier unless force is set.
void close_epoch(bool force) {
    if (!g_rec.phases.empty() && (force || !g_rec.forced.back())) g_rec.phases.back().barrier_after = 1;
    g_rec.ep_r.clear();
    g_rec.ep_w.clear();
}

// Append one phase (no barrier decision here). Returns false on a bad recording.
bool push_phase(int op, unsigned int gx, unsigned int gy, unsigned int gz, const void * args, size_t args_size,
                size_t lds_bytes) {
    rfp_phase ph = {};
    ph.op = op; ph.gx = (int) gx; ph.gy = (int) gy; ph.gz = (int) gz;
    ph.barrier_after = 0;
    const size_t off = (g_rec.arena.size() + RFP_ARG_ALIGN - 1) / RFP_ARG_ALIGN * RFP_ARG_ALIGN;
    g_rec.arena.resize(off + args_size);
    if (args_size) std::memcpy(g_rec.arena.data() + off, args, args_size);
    g_rec.phases.push_back(ph);
    g_rec.arg_off.push_back(off);
    g_rec.forced.push_back(0);
    if (lds_bytes > g_rec.lds) g_rec.lds = lds_bytes;
    return true;
}

} // namespace

extern "C" bool rfp_rec_begin(void) {
    if (g_rec.active) return false;
    g_rec = rec_state();
    g_rec.active = true;
    return true;
}

extern "C" bool rfp_rec_active(void) { return g_rec.active; }

// No range information: barrier before and after this phase.
extern "C" bool rfp_rec_emit(int op, unsigned int gx, unsigned int gy, unsigned int gz, const void * args,
                             size_t args_size, size_t lds_bytes) {
    if (!g_rec.active) return false;
    if (g_seg.mode == SEG_REPLAY) { g_seg.cur = true; return true; }
    close_epoch(true);
    push_phase(op, gx, gy, gz, args, args_size, lds_bytes);
    g_rec.phases.back().barrier_after = 1;
    return true;
}

extern "C" bool rfp_rec_emit_ranges(int op, unsigned int gx, unsigned int gy, unsigned int gz, const void * args,
                                    size_t args_size, size_t lds_bytes, const rfp_rng * rd, int n_rd,
                                    const rfp_rng * wr, int n_wr) {
    if (!g_rec.active) return false;
    if (g_seg.mode == SEG_REPLAY) { g_seg.cur = true; return true; }
    if (n_rd < 0 || n_wr < 0 || (n_rd == 0 && n_wr == 0)) return rfp_rec_emit(op, gx, gy, gz, args, args_size, lds_bytes);
    // RAW: a read of an epoch write. WAR / WAW: a write of an epoch read or write.
    bool dep = false;
    for (int i = 0; i < n_rd && !dep; ++i) dep = overlaps_any(rd[i], g_rec.ep_w);
    for (int i = 0; i < n_wr && !dep; ++i) dep = overlaps_any(wr[i], g_rec.ep_r) || overlaps_any(wr[i], g_rec.ep_w);
    if (dep) close_epoch(false);
    push_phase(op, gx, gy, gz, args, args_size, lds_bytes);
    for (int i = 0; i < n_rd; ++i) g_rec.ep_r.push_back(rd[i]);
    for (int i = 0; i < n_wr; ++i) g_rec.ep_w.push_back(wr[i]);
    return true;
}

extern "C" void rfp_rec_no_barrier(void) {
    if (g_rec.active && !g_rec.phases.empty()) {
        g_rec.phases.back().barrier_after = 0;
        g_rec.forced.back() = 1;
    }
}

extern "C" void rfp_rec_abort(void) {
    g_rec = rec_state();
    if (g_seg.mode == SEG_RECORD) {
        for (rfp_prog * p : g_seg.progs) rfp_prog_free(p);
    }
    g_seg = seg_state();
}

namespace {

// Upload one recorded phase list as a program. Consumes r.
rfp_prog * build_prog(rec_state & r) {
    if (r.phases.empty()) return nullptr;

    if (env_flag("RFP_REC_ALL_BARRIERS")) {
        for (rfp_phase & ph : r.phases) ph.barrier_after = 1;
    }
    if (env_flag("RFP_REC_STATS")) {
        int nb = 0;
        for (const rfp_phase & ph : r.phases) nb += ph.barrier_after ? 1 : 0;
        std::fprintf(stderr, "RFP_REC_STATS: phases=%d barriers=%d%s\n", (int) r.phases.size(), nb,
                     g_seg.mode == SEG_RECORD ? " (segment)" : "");
    }

    const int dev = rfp_dev_slot();
    if (dev < 0) return nullptr;
    rfp_prog * p = new rfp_prog();
    p->n = (int) r.phases.size();
    p->lds = r.lds;
    p->dev = dev;
    if (hipMalloc(&p->d_args, r.arena.size() ? r.arena.size() : 16) != hipSuccess ||
        hipMalloc(&p->d_phases, r.phases.size() * sizeof(rfp_phase)) != hipSuccess) {
        rfp_prog_free(p);
        return nullptr;
    }
    for (size_t i = 0; i < r.phases.size(); ++i) r.phases[i].args = p->d_args + r.arg_off[i];
    if ((r.arena.size() && hipMemcpy(p->d_args, r.arena.data(), r.arena.size(), hipMemcpyHostToDevice) != hipSuccess) ||
        hipMemcpy(p->d_phases, r.phases.data(), r.phases.size() * sizeof(rfp_phase), hipMemcpyHostToDevice) != hipSuccess) {
        rfp_prog_free(p);
        return nullptr;
    }
    return p;
}

extern "C" rfp_prog * rfp_rec_end(void) {
    if (!g_rec.active) return nullptr;
    rec_state r = std::move(g_rec);
    g_rec = rec_state();
    return build_prog(r);
}

// Launch (or, in RECORD, build and launch) the open segment. Caller holds an active recording.
bool seg_flush(void * stream) {
    if (g_seg.mode == SEG_REPLAY) {
        if (!g_seg.cur) return true;
        g_seg.cur = false;
        if (g_seg.next >= g_seg.progs.size()) { g_seg.failed = true; return false; }
        if (!g_seg.launch(g_seg.progs[g_seg.next++], stream)) { g_seg.failed = true; return false; }
        return true;
    }
    if (g_rec.phases.empty()) return true;
    g_rec.phases.back().barrier_after = 0;   // the kernel boundary orders the segment end
    rec_state r = std::move(g_rec);
    g_rec = rec_state();
    g_rec.active = true;
    rfp_prog * p = build_prog(r);
    if (!p) { g_seg.failed = true; return false; }
    g_seg.progs.push_back(p);
    if (!g_seg.launch(p, stream)) { g_seg.failed = true; return false; }
    return true;
}

} // namespace

extern "C" bool rfp_rec_begin_seg(rfp_seg_launch_fn fn) {
    if (g_rec.active || !fn) return false;
    g_rec = rec_state();
    g_rec.active = true;
    g_seg = seg_state();
    g_seg.mode = SEG_RECORD;
    g_seg.launch = fn;
    return true;
}

extern "C" bool rfp_rec_begin_replay(const rfp_seglist * list, rfp_seg_launch_fn fn) {
    if (g_rec.active || !list || !fn) return false;
    g_rec = rec_state();
    g_rec.active = true;
    g_seg = seg_state();
    g_seg.mode = SEG_REPLAY;
    g_seg.launch = fn;
    g_seg.progs = list->progs;
    return true;
}

extern "C" bool rfp_rec_segmented(void) { return g_seg.mode != SEG_OFF; }

extern "C" void rfp_rec_seg_heavy(void * stream) {
    if (g_seg.mode != SEG_OFF) (void) seg_flush(stream);
}

extern "C" bool rfp_rec_seg_flush(void * stream) {
    return g_seg.mode == SEG_OFF || seg_flush(stream);
}

extern "C" rfp_seglist * rfp_rec_end_seg(void) {
    if (g_seg.mode != SEG_RECORD) return nullptr;
    const bool ok = !g_seg.failed;
    rfp_seglist * list = nullptr;
    if (ok) {
        list = new rfp_seglist();
        list->progs = std::move(g_seg.progs);
    } else {
        for (rfp_prog * p : g_seg.progs) rfp_prog_free(p);
    }
    g_rec = rec_state();
    g_seg = seg_state();
    return list;
}

extern "C" bool rfp_rec_end_replay(void) {
    const bool ok = g_seg.mode == SEG_REPLAY && !g_seg.failed && !g_seg.cur && g_seg.next == g_seg.progs.size();
    g_rec = rec_state();
    g_seg = seg_state();
    return ok;
}

extern "C" void rfp_seglist_free(rfp_seglist * list) {
    if (!list) return;
    for (rfp_prog * p : list->progs) rfp_prog_free(p);
    delete list;
}

extern "C" const void * rfp_prog_phases(const rfp_prog * p) { return p ? p->d_phases : nullptr; }

extern "C" int rfp_prog_device(const rfp_prog * p) { return p ? p->dev : -1; }

extern "C" int rfp_dev_slot(void) {
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= RFP_DEV_SLOTS) return -1;
    return dev;
}

extern "C" int rfp_prog_n_phases(const rfp_prog * p) { return p ? p->n : 0; }
extern "C" size_t rfp_prog_lds(const rfp_prog * p) { return p ? p->lds : 0; }
extern "C" void rfp_prog_free(rfp_prog * p) {
    if (!p) return;
    if (p->d_args) (void) hipFree(p->d_args);
    if (p->d_phases) (void) hipFree(p->d_phases);
    delete p;
}
