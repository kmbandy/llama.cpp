#pragma once

// gdn-glue.cu: exact batching of consecutive F32 GGML_OP_CPY nodes with different shapes (the qwen4exp GatedDeltaNet
// state write-back: conv state, recurrent state, replay log rows). Enabled by WP_GDN_GLUE_FUSE=1 (default off).

#include "common.cuh"

struct ggml_cuda_gdn_glue_cpy_seg {
    const char * src;
    char *       dst;
    int64_t      ne[4];    // element counts, equal on both sides
    int64_t      snb[4];   // src byte strides, snb[0] == sizeof(float)
    int64_t      dnb[4];   // dst byte strides, dnb[0] == sizeof(float)
    int64_t      n;        // elements in this segment
    int64_t      src_ext;  // byte extent of the source view, from src
    int64_t      dst_ext;  // byte extent of the destination view, from dst
};

#define GGML_CUDA_GDN_GLUE_MAX_SEG 4

struct ggml_cuda_gdn_glue_cpy_group {
    ggml_cuda_gdn_glue_cpy_seg seg[GGML_CUDA_GDN_GLUE_MAX_SEG];
    int     n_seg;
    int64_t total;
};

// Matches GGML_OP_CPY nodes cgraph->nodes[i..] that are F32 -> F32 copies of equal element layout whose destinations
// are pairwise disjoint (no copy writes what another copy of the group reads or writes). Destinations that are views of
// one buffer are proven disjoint element-exactly (gdn_glue_dst_disjoint); otherwise their byte extents must not overlap.
// Sources are only read, so they may overlap each other. Returns the number of nodes
// after i that were covered by the launch (0 if no group of at least two copies starts at i) and launches it.
// stream_busy (computed by the caller): the graph has concurrent stream regions (stream_context().concurrent_events
// non-empty) or a phased side stream has an unjoined read (wp_phase::pending() non-empty). The batch skips the loop's
// per-node fork/join and join_for bookkeeping, so it is declined while stream_busy holds.
int ggml_cuda_try_gdn_glue_cpy_group(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i,
                                     bool stream_busy);
