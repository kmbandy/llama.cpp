// rfp-prog.h -- program recording for the persistent runner (rfp-runner.cuh).
//
// Kernel launch sites of the library and of the model kernels go through RFP_LAUNCH. Normally it launches the kernel
// (the old path, unchanged). While a program is being recorded on the calling host thread (rfp_rec_begin /
// rfp_rec_end), it instead appends a phase {op, virtual grid = launch grid, copy of the args struct} to the program.
// A model engine records its per-shape decode body once (where it used to capture a hipGraph) and replays the program
// with its runner.
//
// Barrier elision. The runner lets consecutive phases overlap: a block may start phase p+1 while other blocks are
// still in phase p, so a grid barrier is needed only between phases that touch the same memory. A call site that knows
// the device ranges of its phase passes them (rfp_rec_emit_rw / rfp_rw). The recorder keeps the union of the ranges
// read and written since the last barrier (the "epoch"). A new phase that reads a range written in the epoch, or writes
// a range read or written in the epoch (RAW / WAR / WAW), closes the epoch: barrier_after of the previous phase is set.
// A phase without range information (rfp_rec_emit, RFP_LAUNCH) is conservative: barrier before and after it.
// Environment: RFP_REC_STATS=1 prints the phase and barrier counts at rfp_rec_end; RFP_REC_ALL_BARRIERS=1 puts a barrier
// after every phase (the old behaviour, for A/B checks).
//
// Host-only header (no device code).

#pragma once

#include <hip/hip_runtime.h>
#include <stddef.h>
#include <stdint.h>

// Names of body-internal __device__ scratch and counters that phases read or write (rfp_rw::rt / wt). Each translation
// unit holds its own copy of such a variable, but the runner executes every phase with the copy of the TU that holds
// the bodies, and the recording TU cannot take its address. A tag is therefore a 1-byte range at a small integer (never
// a device pointer): two phases that name the same tag conflict. Counter users are tagged too, so the "last block
// of the segment does X" logic of two phases can never interleave.
enum rfp_scratch_tag {
    RFP_TAG_MOE_GRP = 1,    // rfp-moe-body.cuh rw_grp_n / rw_grp_cnt / rw_grp_mem (MoE prep -> gate/up, down)
    RFP_TAG_MOE_XF,         // rw_xf (MoE prep -> gate/up)
    RFP_TAG_MOE_H,          // rw_h (gate/up -> down)
    RFP_TAG_MOE_DN,         // rw_dn (down -> combine)
    RFP_TAG_WM_PART,        // rfp-gemv-body.cuh ik_wm_part (split-K partials of one GEMV launch)
    RFP_TAG_WM_CTR,         // ik_wm_ctr (split-K arrival counters of one GEMV launch)
    RFP_TAG_PREP_CTR,       // ik-small-body.cuh ikf_prep_ctr (attention prep history counters)
    RFP_TAG_PC_CTR,         // ikf_pc_ctr (post conv history counters)
    RFP_TAG_PM,             // ikf_pm_arr / ikf_pm_dep / ikf_pm_part (post mix A -> B)
    RFP_TAG_MIX_PART,       // ikf_mix_part (two-kernel mix: partials -> outputs)
    RFP_TAG_RT_CTR,         // ikf_rt_ctr (router token counters)
};
#define RFP_TAG(id) ((const void *) (uintptr_t) (id))

#ifdef __cplusplus
extern "C" {
#endif

typedef struct rfp_prog rfp_prog;   // opaque: phases + args arena, uploaded to device memory by rfp_rec_end

// Device memory range (bytes from p). Used for overlap tests only, never dereferenced here. An over-approximated range
// is safe (it may add barriers); an under-approximated range is a correctness bug.
typedef struct rfp_rng { const void * p; size_t bytes; } rfp_rng;

// Start recording on this host thread. Fails if a recording is already active.
bool rfp_rec_begin(void);
// Is a recording active on this thread?
bool rfp_rec_active(void);
// Append a phase with NO range information (conservative: barrier before and after it). Used by RFP_LAUNCH.
bool rfp_rec_emit(int op, unsigned int gx, unsigned int gy, unsigned int gz, const void * args, size_t args_size,
                  size_t lds_bytes);
// Append a phase with its ranges (n_rd / n_wr >= 1 entries; see rfp_rw below for the C++ builder).
bool rfp_rec_emit_ranges(int op, unsigned int gx, unsigned int gy, unsigned int gz, const void * args, size_t args_size,
                         size_t lds_bytes, const rfp_rng * rd, int n_rd, const rfp_rng * wr, int n_wr);
// Mark the last recorded phase as independent of the next one: its barrier_after is cleared and the dependency check
// will not set it again (the caller asserts the independence).
void rfp_rec_no_barrier(void);
// Stop recording; uploads the program (device memory). Returns null if nothing was recorded or on failure.
rfp_prog * rfp_rec_end(void);
// Discard an active recording.
void rfp_rec_abort(void);

// Device view for a model's launch function.
const void * rfp_prog_phases(const rfp_prog * p);   // const rfp_phase * (device)
int          rfp_prog_n_phases(const rfp_prog * p);
size_t       rfp_prog_lds(const rfp_prog * p);       // largest lds_bytes recorded
void         rfp_prog_free(rfp_prog * p);
// Per-device tables of the fast engine are indexed by this slot: the ordinal of the current device, -1 when it is
// outside [0, RFP_DEV_SLOTS) (unsupported). Host side only.
#define RFP_DEV_SLOTS 16
int          rfp_dev_slot(void);
// Slot of the device a program was recorded on (its device pointers are valid there only); -1 for null.
int          rfp_prog_device(const rfp_prog * p);

// ---- segmented recording (IKF_RUNNER=2) --------------------------------------------------------------------------------
// Heavy ops (GEMV, MoE, attention) are not phases: each one is launched as a normal kernel on the stream. The light ops
// between two heavy ops form one segment = one program. Every heavy launch site calls rfp_rec_seg_heavy(stream) first
// (it ends the open segment: the segment program is passed to the launch callback), and skips its phase recording while
// rfp_rec_segmented() is true. Stream ops that are not phases (memcpy, memset) call rfp_rec_seg_heavy too.
//   RECORD: the step runs eagerly; each segment is built and launched through fn (on the given stream). The list of the
//           built segments is the result of rfp_rec_end_seg.
//   REPLAY: the step runs on a stream under capture; light phases are dropped and each segment ends with fn(stored
//           program, stream) in the same order as in RECORD. rfp_rec_end_replay checks that every segment was launched.
typedef struct rfp_seglist rfp_seglist;   // opaque: the segment programs of one step
typedef bool (*rfp_seg_launch_fn)(const rfp_prog * prog, void * stream);

bool rfp_rec_begin_seg(rfp_seg_launch_fn fn);
bool rfp_rec_begin_replay(const rfp_seglist * list, rfp_seg_launch_fn fn);
bool rfp_rec_segmented(void);                 // a segmented recording or replay is active on this thread
void rfp_rec_seg_heavy(void * stream);        // end the open light segment (no-op unless segmented)
bool rfp_rec_seg_flush(void * stream);        // end the open light segment at the end of a step
rfp_seglist * rfp_rec_end_seg(void);          // RECORD: stop; null on failure
bool rfp_rec_end_replay(void);                // REPLAY: stop; false if the segment count does not match the list
void rfp_seglist_free(rfp_seglist * list);

#ifdef __cplusplus
}

// Launch or record. KERNEL is the wrapper kernel taking the args struct by value (256 threads per block).
#define RFP_LAUNCH(OP, KERNEL, GRID, STREAM, ARGS, LDS_BYTES)                                                     \
    do {                                                                                                         \
        const dim3 rfp_g_ = (GRID);                                                                              \
        if (rfp_rec_active()) {                                                                                  \
            rfp_rec_emit((OP), rfp_g_.x, rfp_g_.y, rfp_g_.z, &(ARGS), sizeof(ARGS), (LDS_BYTES));                \
        } else {                                                                                                 \
            hipLaunchKernelGGL(KERNEL, rfp_g_, dim3(256), 0, (STREAM), (ARGS));                                  \
        }                                                                                                        \
    } while (0)

// Builder of the ranges of one phase. r / w add a read / write range (null or empty ranges are ignored). rn / wn take an
// element count of T. Up to RFP_RNG_MAX ranges per direction; beyond that, or when cons() is called, the phase is
// emitted conservatively.
#define RFP_RNG_MAX 32
struct rfp_rw {
    rfp_rng rd[RFP_RNG_MAX];
    int     nr = 0;
    rfp_rng wr[RFP_RNG_MAX];
    int     nw = 0;
    bool    conservative = false;

    rfp_rw & r(const void * p, size_t bytes) { add(rd, nr, p, bytes); return *this; }
    rfp_rw & w(const void * p, size_t bytes) { add(wr, nw, p, bytes); return *this; }
    template <class T> rfp_rw & rn(const T * p, size_t n) { return r(p, n * sizeof(T)); }
    template <class T> rfp_rw & wn(T * p, size_t n) { return w(p, n * sizeof(T)); }
    rfp_rw & rt(int tag) { return r(RFP_TAG(tag), 1); }
    rfp_rw & wt(int tag) { return w(RFP_TAG(tag), 1); }
    rfp_rw & cons() { conservative = true; return *this; }

private:
    void add(rfp_rng * v, int & n, const void * p, size_t bytes) {
        if (!p || !bytes) return;
        if (n >= RFP_RNG_MAX) { conservative = true; return; }
        v[n].p = p;
        v[n].bytes = bytes;
        ++n;
    }
};

// Append a phase with the ranges of rw (conservative if rw says so or declares no range at all).
inline bool rfp_rec_emit_rw(int op, unsigned int gx, unsigned int gy, unsigned int gz, const void * args,
                            size_t args_size, size_t lds_bytes, const rfp_rw & rw) {
    if (rw.conservative || (rw.nr == 0 && rw.nw == 0)) return rfp_rec_emit(op, gx, gy, gz, args, args_size, lds_bytes);
    return rfp_rec_emit_ranges(op, gx, gy, gz, args, args_size, lds_bytes, rw.rd, rw.nr, rw.wr, rw.nw);
}
#endif
