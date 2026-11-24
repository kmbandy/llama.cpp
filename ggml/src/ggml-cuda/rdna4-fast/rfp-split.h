// rfp-split.h -- host-side helpers to split one recorded runner program into per-class kernel launches.
//
// A program (vector of rfp_phase, recorded on the host) is cut into segments of consecutive phases whose ops map to
// the same class. Each class has its own runner instantiation (rfp_runner_k<Dispatch>) with its own register budget
// and block count; a segment runs as one launch, and the kernel boundary between two segments replaces the grid
// barrier. Not wired into any launch path yet.
//
// Launch sketch (ikf_prog_launch, per program; one Dispatch type per class):
//
//     static const rfp_class_launcher cls[] = {
//         { &rfp_split_launch<LightDispatch>, /*blocks=*/ nb_light, lds_light },
//         { &rfp_split_launch<MoeDispatch>,   /*blocks=*/ nb_moe,   lds_moe   },
//         ...
//     };
//     const auto segs = rfp_split_segments(h_phases, class_of);   // h_phases: host copy of the program
//     rfp_split_run(segs, d_phases, cls, st);                      // d_phases: device copy, same indexing
//
// Per segment: nb = cls[seg.cls].blocks. Each segment is a cooperative launch (rfp_runner_launch_coop), so the runtime
// rejects a grid larger than the class's co-resident limit (hipErrorCooperativeLaunchTooLarge); the limit is probed
// on the host as ikf_prog_launch does (rfp_runner_occupancy gives the occupancy-API upper bound, then step down).
// rfp_runner_k reads its start generation from rfp_g_release, so consecutive launches on one stream keep the barrier
// generation consistent. A phase with barrier_after inside a segment still needs its in-kernel grid barrier; the
// last phase of a segment does not need one (the kernel boundary orders it).

#pragma once

#include "rfp-runner.cuh"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <vector>

// one run of consecutive phases that share a class
struct rfp_segment {
    int first_phase;   // index of the first phase in the program
    int n_phases;      // number of phases in the run
    int cls;           // class returned by class_of for these phases
};

// one launcher per class: the Dispatch-specific rfp_split_launch<Dispatch> with its block count and dynamic LDS
struct rfp_class_launcher {
    bool (*launch)(const rfp_phase * phases, int n_phases, int nblocks, size_t lds, hipStream_t st);
    int blocks;
    size_t lds;
};

// Splits the phase list into segments of consecutive same-class phases. NOP phases (RFP_OP_NOP) join the segment
// they fall in; they do not start a new one. Returns an empty vector for an empty program.
inline std::vector<rfp_segment> rfp_split_segments(const std::vector<rfp_phase> & ph, int (*class_of)(int op)) {
    std::vector<rfp_segment> segs;
    int cur_cls = -1;
    for (int i = 0; i < (int) ph.size(); ++i) {
        const int op = ph[i].op;
        if (op == RFP_OP_NOP && !segs.empty()) {
            segs.back().n_phases++;
            continue;
        }
        const int c = class_of(op);
        if (segs.empty() || c != cur_cls) {
            segs.push_back(rfp_segment{ i, 1, c });
            cur_cls = c;
        } else {
            segs.back().n_phases++;
        }
    }
    return segs;
}

// One runner launch of one class: rfp_runner_k<Dispatch> over a contiguous sub-program (phase indices restart at 0),
// cooperative so that co-residency is checked by the runtime.
template <typename Dispatch>
inline bool rfp_split_launch(const rfp_phase * phases, int n_phases, int nblocks, size_t lds, hipStream_t st) {
    if (nblocks < 1) return false;
    return rfp_runner_launch_coop<Dispatch>(phases, n_phases, (unsigned int) nblocks, lds, st) == hipSuccess;
}

// Runs the segments in order, one launch each. `phases` is the device copy of the program; a segment starts at
// phases + seg.first_phase. Returns false on the first failed launch (the caller owns the abort/timeout check).
inline bool rfp_split_run(const std::vector<rfp_segment> & segs, const rfp_phase * phases,
                          const rfp_class_launcher * cls, hipStream_t st) {
    for (const rfp_segment & s : segs) {
        const rfp_class_launcher & L = cls[s.cls];
        if (!L.launch(phases + s.first_phase, s.n_phases, L.blocks, L.lds, st)) return false;
    }
    return true;
}
