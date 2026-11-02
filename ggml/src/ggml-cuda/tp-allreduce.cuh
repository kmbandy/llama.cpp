#include "common.cuh"

// GGML_OP_TP_ALLREDUCE: 2-process tensor-parallel allreduce (rank 0 + rank 1).
// Exchange goes through a POSIX shm region both processes map. Small payloads use a spin
// kernel (graph-capturable); payloads >= GGML_TP_DMA_MIN_BYTES use the copy engine (eager only).
// See tp-allreduce.cu for the protocol.
bool ggml_cuda_tp_allreduce_supported(const ggml_tensor * op);
void ggml_cuda_op_tp_allreduce(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// true if this op takes the copy-engine path (not graph-capturable); the graph builder keeps its graph eager.
bool ggml_cuda_tp_allreduce_is_eager_only(const ggml_tensor * op);

// Deferred mode (rolling scheduler), exported through the backend registry proc-address table as
// "ggml_backend_cuda_tp_ar_set_deferred" and "ggml_backend_cuda_tp_ar_finish".
//
//  set_deferred(slot): slot in {0,1}: ARs launched from THIS host thread from now on are deferred into
//    pending queue `slot` (only their tx/rx work is enqueued; the compute stream is not waited).
//    slot = -1: immediate mode (default).
//  finish(slot): for each pending AR of queue `slot`, in launch order, the compute stream waits for it and
//    writes its out tensor; the queue is cleared. Out tensors must not be read before finish(slot).
//
// Contract: the ORDER of AR launches (eager and deferred, both queues) must be identical on both ranks,
// because the shm protocol is sequence-numbered. The src tensor of a deferred AR must not be overwritten
// before finish(). At most one unfinished DMA AR per staging parity: launching a third one forces the
// oldest to unpack early (on the compute stream). Deferred ARs must not be launched while the stream is
// capturing a graph, and finish(slot) must be called before a graph capture.
void ggml_backend_cuda_tp_ar_set_deferred(int slot);
void ggml_backend_cuda_tp_ar_finish(int slot);
