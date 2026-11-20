#pragma once
// GGML_HIP_P2P_INITIATOR: GPU-driven one-directional peer copies for cross-device split inputs (see xdev-p2p.cu).

#include "common.cuh"

#if defined(GGML_USE_HIP)

#define GGML_HIP_XDEV_MAX_DEVICES 16

enum ggml_hip_xdev_dir {
    GGML_HIP_XDEV_NONE = 0,  // no peer path: caller keeps its existing route
    GGML_HIP_XDEV_PUSH = 1,  // source device writes the destination (kernel on the source stream)
    GGML_HIP_XDEV_PULL = 2,  // destination device reads the source (kernel on the destination stream)
};

bool ggml_hip_p2p_initiator_enabled();

// Direction for a copy src_dev -> dst_dev (physical devices). Enables peer access on first use.
ggml_hip_xdev_dir ggml_hip_p2p_initiator_dir(int src_dev, int dst_dev);

// One copy kernel on exec_dev's `stream`. push: exec_dev is the source device; pull: the destination device.
void ggml_hip_p2p_copy_launch(int exec_dev, hipStream_t stream, const void * src, void * dst, size_t nbytes, bool push);

// GGML_HIP_P2P_BATCH=1 (needs GGML_HIP_P2P_INITIATOR=1): queue instead of launching; one multi-segment kernel and
// one event pair per (src_dev, dst_dev, direction, streams) group. Flushed before every graph compute / synchronize.
bool ggml_hip_p2p_batch_enabled();
void ggml_hip_p2p_batch_queue(int src_dev, int dst_dev, hipStream_t src_stream, hipStream_t dst_stream,
                              const void * src, void * dst, size_t nbytes, bool push);
void ggml_hip_p2p_batch_flush();

#endif // GGML_USE_HIP
