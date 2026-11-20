#include "common.cuh"

// GGML_OP_WP_ISSUE_PUBLISH (HIP only): copies one layer's remote-issue inputs (packed I8 carrier, selected ids,
// weights) from device memory into a host-mapped coherent ring entry, then bumps a device-resident epoch and
// release-stores it into the ready word the host poller watches. Only dst[0] (F32) is zeroed: the op's sole
// reader is a one-element ordering-edge view, so the rest of dst is never read.
//
// op srcs:   [0] I8  [row bytes, n_tokens] packed carrier (device)
//            [1] I32 [n_expert_used, n_tokens] selected ids (device)
//            [2] F32 [1, n_expert_used, n_tokens] weights (device)
// op_params: seven pointer-sized words, in this order (all persistent for the life of the graph):
//            ring_packed, ring_ids, ring_wts (host-mapped), dev_seq (device u64), ready (host-mapped u64),
//            ctrl (host-mapped ggml_wait_ctrl; .expect is written by the device before ready),
//            tag (uint64 by value; if != 0 the device stores tag and n_tokens into ctrl->pad[3] / pad[4]).
void ggml_cuda_op_wp_issue_publish(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Launcher on raw pointers (the op calls this; also usable from tests). Two kernel launches on `stream`:
// a vectorized grid-stride copy, then a single-thread signal (optional header stores when tag != 0, fence,
// ++*dev_seq, ctrl->expect, fence, ready).
void wp_issue_publish_launch(cudaStream_t stream,
                             const uint8_t * packed, int64_t packed_bytes,
                             const int32_t * ids, int64_t ids_count,
                             const float * wts, int64_t wts_count,
                             uint8_t * ring_packed, int32_t * ring_ids, float * ring_wts,
                             float * dst, int64_t dst_n,
                             uint64_t * dev_seq, uint64_t * ready, ggml_wait_ctrl * ctrl,
                             uint64_t tag, int64_t n_tokens);
