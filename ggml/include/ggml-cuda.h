#pragma once

#include "ggml.h"
#include "ggml-backend.h"

// Fork-local declarations below must sit inside the extern "C" block: their
// call sites bind them as weak extern "C" symbols (unmangled names).
#ifdef  __cplusplus
extern "C" {
#endif

// Fork-local weight-pager copy-stream hooks. These return false when the
// feature is unavailable or has permanently disarmed after a runtime error.
GGML_BACKEND_API bool ggml_backend_cuda_wp_copy_stream_enabled(ggml_backend_t backend);
GGML_BACKEND_API bool ggml_backend_cuda_wp_copy_tensor_async(ggml_backend_t backend, ggml_tensor * tensor,
                                                             const void * data, size_t offset, size_t size);
GGML_BACKEND_API bool ggml_backend_cuda_wp_copy_stream_record_event(ggml_backend_t backend,
                                                                    ggml_backend_event_t event);
// Makes the wp copy stream wait GPU-side on `event` (cudaStreamWaitEvent); no host sync. The event
// may have been recorded on another backend's stream on the same device. False if backend is not
// CUDA/HIP, the event is null, or the copy stream cannot be created.
GGML_BACKEND_API bool ggml_backend_cuda_wp_copy_stream_wait_event(ggml_backend_t backend,
                                                                  ggml_backend_event_t event);
// Stream-ordered 64-bit write on the wp copy stream (hipStreamWriteValue64), after the copies already enqueued by
// ggml_backend_cuda_wp_copy_tensor_async. `flag` must be device-visible (host-pinned coherent). Used by the
// WP_FLAG_GATE stress harness to publish a gate flag from the copy queue. HIP only. False if backend is not
// CUDA/HIP, the copy stream is not enabled, or the write failed.
GGML_BACKEND_API bool ggml_backend_cuda_wp_copy_stream_write_value(ggml_backend_t backend, uint64_t * flag,
                                                                   uint64_t value);
// Non-blocking poll of a copy event (cudaEventQuery). True once the work before it has completed.
GGML_BACKEND_API bool ggml_backend_cuda_wp_event_query(ggml_backend_event_t event);
// WP_LOCAL_ZEROCOPY_MISS: device-visible address of pinned host memory (same value under unified addressing).
// False if the runtime cannot map `host` for device access.
GGML_BACKEND_API bool ggml_backend_cuda_wp_host_dev_ptr(const void * host, void ** dev);
// WP_ASYNC_GATE_DIAG=1: text of the last `n` (<=16) copy-stream enqueues, newest first (kind, bytes, src pinned?, age).
GGML_BACKEND_API size_t ggml_backend_cuda_wp_copy_ring_dump(char * out, size_t cap, int n);
// WP_ASYNC_GATE_DIAG=1: registry of WP-relevant streams (role, owning context, device, index, priority, busy/idle now).
GGML_BACKEND_API size_t ggml_backend_cuda_wp_stream_dump(char * out, size_t cap);
// WP_ASYNC_GATE_DIAG=1: register `backend`'s current compute stream and its WP copy stream as "<role>.compute" /
// "<role>.wp_copy". No-op for non-CUDA backends or with the diag off.
GGML_BACKEND_API void ggml_backend_cuda_wp_stream_note_backend(ggml_backend_t backend, const char * role);
// Same as ggml_backend_cuda_wp_copy_stream_record_event / _wait_event, with a call-site label for the diag ring.
GGML_BACKEND_API bool ggml_backend_cuda_wp_copy_stream_record_event_at(ggml_backend_t backend, ggml_backend_event_t event,
                                                                       const char * site);
GGML_BACKEND_API bool ggml_backend_cuda_wp_copy_stream_wait_event_at(ggml_backend_t backend, ggml_backend_event_t event,
                                                                     const char * site);
// Synchronous D2H of tensor bytes [offset, offset+size) into host memory on a
// per-thread NON-BLOCKING stream, so it neither waits on nor is ordered with
// the legacy stream the compute graph uses. Safe from worker reader threads.
GGML_BACKEND_API bool ggml_backend_cuda_wp_d2h(ggml_backend_t backend, const ggml_tensor * tensor,
                                               void * dst, size_t offset, size_t size);
// Synchronous H2D of `size` host bytes into tensor->data + offset, on a per-thread
// NON-BLOCKING stream (same stream scheme as wp_d2h). Returns once the copy has
// retired. Used by the expert worker's reader threads for page-in uploads.
GGML_BACKEND_API bool ggml_backend_cuda_wp_reader_copy(ggml_backend_t backend, ggml_tensor * tensor,
                                                       const void * data, size_t offset, size_t size);
// Live hipGraph/cudaGraph counters for this backend's CUDA device. False if
// backend is not CUDA/HIP. Used by the worker 5s banner; atexit is SIGKILL'd.
GGML_BACKEND_API bool ggml_backend_cuda_wp_graph_counts(
        ggml_backend_t backend,
        uint64_t * captures, uint64_t * replays, uint64_t * fallbacks,
        uint64_t * cap_newkey, uint64_t * cap_lru);
// Process-wide count of ML8_3 gate/up pair launches (LLAMA_ML8_PAIR_GEMM graph fusion).
// Debug/test observability only; LLAMA_ML8_3_PAIR_LOG=1 additionally logs each launch.
GGML_BACKEND_API int64_t ggml_backend_cuda_ml8_3_pair_fused_count(void);
// Process-wide count of ML8_3 rotation->mul_mat fused launches (ML8_APPLY_ROTATION folded into
// ML8_MUL_MAT). Debug/test observability only.
GGML_BACKEND_API int64_t ggml_backend_cuda_ml8_3_rot_fused_count(void);
// Process-wide count of radiance producer fusions detected (MT_ML8_4_RADIANCE_FUSE): pattern 0 = A
// (ADD/RMS_NORM/MUL/FP8_QUANT_ROT -> ML8_MUL_MAT consumers), 1 = B(split) (GLU(swiglu) -> FP8_QUANT_ROT
// -> ML8_MUL_MAT), 2 = C (GDN output gated norm -> FP8_QUANT_ROT -> ML8_MUL_MAT), 3 = qrot scratch->node
// redirects taken (MT_ML8_4_RADIANCE_REDIRECT, default on). Any other value -> 0.
// Weight-type agnostic; the test diffs it around a graph run. Debug/test observability only.
GGML_BACKEND_API int64_t ggml_backend_cuda_ml8_radiance_fused_count(int pattern);

// MT_ML8_FP8_RADIANCE offline conversion (tools/ml8-radiance-convert). plan: true iff the weight is
// eligible by name/shape/env; sizes wq/ws in bytes; in_place = wq+ws fits the trfeed storage.
// aux_provide: host bytes of a padded pre-converted weight (wq+ws), by weight name, used at upload.
// convert: raw GGUF ML8_FP8 bytes -> radiance wq+ws on `device` (out must hold wq+ws bytes).
// preconverted_note: CUDA set_tensor hook for GGML_TENSOR_FLAG_ML8_RADIANCE_PRE tensors.
GGML_BACKEND_API bool ggml_cuda_ml8_fp8_radiance_offline_plan(const struct ggml_tensor * w, size_t * wq_bytes, size_t * ws_bytes, bool * in_place);
GGML_BACKEND_API bool ggml_cuda_ml8_fp8_radiance_offline_convert(int device, const struct ggml_tensor * w, const void * raw, void * out);
GGML_BACKEND_API void ggml_cuda_ml8_fp8_radiance_aux_provide(const char * name, const void * host, size_t bytes);
GGML_BACKEND_API void ggml_cuda_ml8_fp8_radiance_preconverted_note(const struct ggml_tensor * w);
// Process-wide count of ML8_4 gate/up pair launches (LLAMA_ML8_PAIR_GEMM, decode-v2 m64 kernel).
GGML_BACKEND_API int64_t ggml_backend_cuda_ml8_4_pair_fused_count(void);
GGML_BACKEND_API int64_t ggml_backend_cuda_ml8_3_ffn_swiglu_fused_count(void);
// PRINT-ONLY diagnostic: dumps the internal-AllReduce pipeline's host-side
// state (call_count, pool slot/token, spin-watchdog fields, etc.) to stderr.
// No-op if no internal-AllReduce pipeline was ever created in this process
// (e.g. non-TP runs, or TP running the meta/NCCL backend instead). Defined
// in ggml-cuda.cu, thin wrapper over allreduce.cu's ggml_cuda_ar_dump_state.
GGML_BACKEND_API void ggml_backend_cuda_ar_dump_state(const char * reason);

// Pack host f32 into the ml8-4 AllReduce wire layout on the current device.
// ne must be a multiple of 32. False if the device pack cannot run.
GGML_BACKEND_API bool ggml_cuda_expert_wire_pack_ml8_4(const float * src, void * dst, int64_t ne);
// Same as above; timing (nullable) receives host-side wall times (see allreduce.cu).
struct ggml_cuda_ml8_pack_timing;
GGML_BACKEND_API bool ggml_cuda_expert_wire_pack_ml8_4_timed(const float * src, void * dst, int64_t ne,
                                                             struct ggml_cuda_ml8_pack_timing * timing);
// Same pack, but src is already on the current device. Downloads only the
// 18-byte blocks. False if the pointer is not device memory.
GGML_BACKEND_API bool ggml_cuda_expert_wire_pack_ml8_4_device(const float * src, void * dst, int64_t ne);
// src is device f32; writes ne bf16 bits (ggml_compute_fp32_to_bf16 rounding) into h_dst (pinned or
// pageable host). Downloads 2 bytes per value. False if it cannot run (caller falls back to f32 D2H).
GGML_BACKEND_API bool ggml_cuda_expert_result_bf16_device(const float * d_src, uint16_t * h_dst, int64_t ne);
// Upload a packed ml8_4 wire activation (ne values) and dequantize it into device f32 dst on the
// backend's compute stream, zeroing pad_bytes after it. False if it cannot run (caller falls back).
GGML_BACKEND_API bool ggml_backend_cuda_expert_wire_unpack_ml8_4_to(ggml_backend_t backend, const void * packed,
                                                                    float * dst, int64_t ne, size_t pad_bytes);
// WP_WORKER_CHUNK_PIPELINE: enqueue-only ml8_4 pack + D2H on the backend's compute stream, then record done_event.
GGML_BACKEND_API bool ggml_cuda_expert_wire_pack_ml8_4_enqueue(ggml_backend_t backend, const float * d_src,
                                                               void * d_scratch, void * h_dst, int64_t ne,
                                                               void * done_event);
// Event helpers for the same pipeline (create / free / record on compute stream / host wait).
// WP_WORKER_RESULT_ZEROCOPY: pack straight into pinned host memory (h_dst_dev = device-visible address) and then write
// `seq` to flag_dev (pinned, 4 bytes). No device scratch, D2H copy or event; the host polls the flag.
GGML_BACKEND_API bool ggml_cuda_expert_wire_pack_ml8_4_enqueue_zc(ggml_backend_t backend, const float * d_src,
                                                                  void * h_dst_dev, void * flag_dev, int64_t ne,
                                                                  uint32_t seq);
// Spin on cudaEventQuery for up to spin_ns, then fall back to the blocking wait.
GGML_BACKEND_API bool   ggml_backend_cuda_pipe_event_wait_spin(void * ev, uint64_t spin_ns);
GGML_BACKEND_API void * ggml_backend_cuda_pipe_event_new(void);
GGML_BACKEND_API void   ggml_backend_cuda_pipe_event_free(void * ev);
GGML_BACKEND_API bool   ggml_backend_cuda_pipe_event_record(ggml_backend_t backend, void * ev);
GGML_BACKEND_API bool   ggml_backend_cuda_pipe_event_wait(void * ev);

#ifdef GGML_USE_HIP
#define GGML_CUDA_NAME "ROCm"
#define GGML_CUBLAS_NAME "hipBLAS"
#elif defined(GGML_USE_MUSA)
#define GGML_CUDA_NAME "MUSA"
#define GGML_CUBLAS_NAME "muBLAS"
#else
#define GGML_CUDA_NAME "CUDA"
#define GGML_CUBLAS_NAME "cuBLAS"
#endif
#define GGML_CUDA_MAX_DEVICES       16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_cuda_init(int device);

// In-process expert engine gate (ggml-cuda.cu). enter/exit bracket one external
// job; enter waits while a graph capture is open, and a non-exempt capture begin
// waits while an external job is in flight. set_capture_exempt marks a backend
// whose own capture IS the external job (the engine's worker backends).
GGML_BACKEND_API void ggml_backend_cuda_external_work_enter(void);
GGML_BACKEND_API void ggml_backend_cuda_external_work_exit(void);
GGML_BACKEND_API void ggml_backend_cuda_set_capture_exempt(ggml_backend_t backend, bool exempt);
GGML_BACKEND_API bool ggml_backend_cuda_capture_open(void);

GGML_BACKEND_API bool ggml_backend_is_cuda(ggml_backend_t backend);

// device buffer
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device);
// IKF_TP=2 expert alias of device's default buffer type ("<name>_EXPS", same device and iface); nullptr if device is invalid
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type_exps_alias(int device);
// IKF_VR_DENSEBUF: "<device>_DENSE" alias of the default buffer type (same device and iface as the _EXPS alias)
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type_dense_alias(int device);
// device buffer of `buft` whose one contiguous VA range is backed by physical chunks of `chunk` bytes
// (HIP only; nullptr on failure or other builds). Lets TTM evict one chunk instead of the whole buffer.
GGML_BACKEND_API ggml_backend_buffer_t ggml_backend_cuda_alloc_chunked_buffer(ggml_backend_buffer_type_t buft, size_t size, size_t chunk);

// conduct allreduce operation between devices
GGML_BACKEND_API bool ggml_backend_cuda_allreduce_tensor(ggml_backend_t * backends, struct ggml_tensor ** tensors, size_t n_backends);

// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type(void);

// Mapped+coherent host-pinned allocation for the GGML_OP_WAIT_ADD slot/flag
// handshake. HIP only; returns NULL on other builds or on failure.
GGML_BACKEND_API void * ggml_backend_cuda_host_alloc_coherent(size_t size);
GGML_BACKEND_API void   ggml_backend_cuda_host_free_coherent(void * ptr);

// WP_DISPATCH_DEVICE_PLANE: same-GPU HIP IPC for expert dispatch slots. HIP only; every helper returns
// false (or 0) on other builds. handle64 points at 64 bytes (hipIpcMemHandle_t).
// ipc_get_handle: export a device allocation (base pointer of a ggml buffer, plain hipMalloc).
GGML_BACKEND_API bool ggml_backend_cuda_devplane_ipc_get_handle(void * ptr, void * handle64);
// ipc_open: map an exported allocation of another process into `device`; *ptr_out is the local device pointer.
GGML_BACKEND_API bool ggml_backend_cuda_devplane_ipc_open(const void * handle64, int device, void ** ptr_out);
GGML_BACKEND_API bool ggml_backend_cuda_devplane_ipc_close(void * ptr);
// pci_bus_id: "dddd:bb:dd.f" for a device; compared across processes to decide same-GPU.
GGML_BACKEND_API bool ggml_backend_cuda_devplane_pci_bus_id(int device, char * out, size_t out_size);
// CUDA/HIP device index of a backend, or -1 when `backend` is not a CUDA/HIP backend (or on other builds).
GGML_BACKEND_API int ggml_backend_cuda_devplane_backend_device(ggml_backend_t backend);
// true when GGML_CUDA_ENABLE_UNIFIED_MEMORY is on; slot allocation must then be refused.
GGML_BACKEND_API bool ggml_backend_cuda_devplane_unified_memory(void);
// Async device-to-device copy / zero fill on the backend's compute stream (stream-ordered with its graph).
GGML_BACKEND_API bool ggml_backend_cuda_devplane_copy_async(ggml_backend_t backend, void * dst, const void * src, size_t bytes);
GGML_BACKEND_API bool ggml_backend_cuda_devplane_zero_async(ggml_backend_t backend, void * dst, size_t bytes);

GGML_BACKEND_API int  ggml_backend_cuda_get_device_count(void);
// ggml (possibly virtual, GGML_CUDA_DEVICES) device id -> physical HIP/CUDA ordinal, for raw runtime calls; -1 if out of range
GGML_BACKEND_API int  ggml_backend_cuda_get_physical_device(int device);
GGML_BACKEND_API void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size);
GGML_BACKEND_API void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total);

GGML_BACKEND_API bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size);
GGML_BACKEND_API void ggml_backend_cuda_unregister_host_buffer(void * buffer);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_cuda_reg(void);

// rdna4 radiance MXFP4 weight packing (gfx1201 only). packed_bytes returns the packed size of one [N, K]
// matrix (ggml_row_size(MXFP4,K)*N + N), or 0 if the shape is unsupported. repack converts ggml block_mxfp4
// rows at src_blocks_dev into the packed layout at dst_packed_dev (device pointers, must not alias), on the
// backend's stream. Returns false if the device is not gfx1201 or the shape is unsupported.
GGML_BACKEND_API bool   ggml_backend_cuda_mxfp4_radiance_repack(ggml_backend_t backend, const void * src_blocks_dev,
                                                               void * dst_packed_dev, int64_t N, int64_t K);
GGML_BACKEND_API size_t ggml_backend_cuda_mxfp4_radiance_packed_bytes(int64_t N, int64_t K);
// Exact inverse of repack: radiance packed matrix at packed_dev -> ggml block_mxfp4 rows at dst_blocks_dev
// (ggml_row_size(MXFP4,K)*N bytes, must not alias packed_dev), on the backend's compute stream.
GGML_BACKEND_API bool   ggml_backend_cuda_mxfp4_radiance_unpack(ggml_backend_t backend, const void * packed_dev,
                                                               void * dst_blocks_dev, int64_t N, int64_t K);
// true if backend is a CUDA/HIP device with radiance MXFP4 kernels compiled in and it is gfx1201.
GGML_BACKEND_API bool   ggml_backend_cuda_mxfp4_radiance_available(ggml_backend_t backend);
// In-place radiance repack of one worker slot role. role_dev holds stock block_mxfp4 bytes (stock_bytes = N*row_size(K));
// on success it holds packed_bytes(N,K) radiance bytes. scratch_dev (>= stock_bytes, no overlap) is clobbered.
// Enqueued on the backend's WP copy stream when enabled (ordered after prior WP copies), else on the compute
// stream. host_wait blocks until the stream drains. Returns false if nothing was enqueued (treat as fatal).
GGML_BACKEND_API bool   ggml_backend_cuda_wp_mxfp4_radiance_stage(ggml_backend_t backend, void * role_dev,
                                                                 void * scratch_dev, size_t stock_bytes,
                                                                 int64_t N, int64_t K, bool host_wait);

// Worker slot unpack (inverse of the stage above) for D2H of a packed role: unpacks role_dev (packed) into
// scratch_dev (>= stock_bytes, no overlap) as stock block_mxfp4 bytes. Safe from any thread: runs on a per-thread
// non-blocking stream and always blocks until done (host_wait is ignored).
GGML_BACKEND_API bool   ggml_backend_cuda_wp_mxfp4_radiance_unstage(ggml_backend_t backend, const void * role_dev,
                                                                   void * scratch_dev, size_t stock_bytes,
                                                                   int64_t N, int64_t K, bool host_wait);
// Reader-thread repack (after a host-synchronized H2D of the stock role bytes): in place, per-thread stream and
// device scratch, safe to call from several reader threads at once, returns after the packed bytes are on the device.
GGML_BACKEND_API bool   ggml_backend_cuda_wp_mxfp4_radiance_stage_reader(ggml_backend_t backend, void * role_dev,
                                                                        size_t stock_bytes, int64_t N, int64_t K);

// HIP: flush deferred multi-input cross-device stages (no-op on CUDA/non-batch).
// Call before WP eval_cb / any consumer that must see staged activations.
GGML_BACKEND_API void ggml_backend_cuda_xdev_batch_flush(void);

// Wait only for work queued on the backend compute stream.
GGML_BACKEND_API bool ggml_backend_cuda_synchronize_compute(ggml_backend_t backend);

// WP_WORKER_FUSED_DECODE (expert worker, HIP gfx12 ml8 MoE builds only). Side channel for ONE GGML_OP_ML8_MOE_FFN node
// whose op_params[13] == 1. The op then (1) dequantizes its input x straight from `packed_x` (ml8_4 wire blocks)
// inside the first rotation kernel instead of reading the f32 x tensor, and (2) replaces the route-combine + bf16->f32
// cast + ml8_4 wire pack with one kernel that writes the f32 result (result_f32), the packed result (packed_out) and,
// if flag != NULL, a completion flag. All pointers are device-visible addresses. The sink is one-shot: the op
// consumes it and a node with op_params[13] == 1 aborts if none is armed. Such a node is never CUDA-graph captured.
typedef struct ggml_backend_cuda_moe_fused_sink {
    const void * packed_x;     // ml8_4 wire blocks of x [T][n_embd] (18 B per 32 values)
    float *      result_f32;   // [T][n_embd] f32: bf16-rounded op result, as the unfused cast would write it
    void *       packed_out;   // [T*n_embd/32] ml8_4 wire blocks of result_f32
    uint32_t *   flag;         // optional: written with `seq` after every packed block is visible (zero-copy host flag)
    uint32_t *   counter;      // device u32, zero on entry (required with flag); the kernel re-zeroes it
    uint32_t     seq;
} ggml_backend_cuda_moe_fused_sink;

// Arms the sink for the next fused op on this backend's context. False if the build has no ml8 MoE op.
GGML_BACKEND_API bool ggml_backend_cuda_moe_fused_set(ggml_backend_t backend, const ggml_backend_cuda_moe_fused_sink * sink);
// True if the fused decode path applies to a [T] token op with top_k routed experts (small route path, fuse launch on).
GGML_BACKEND_API bool ggml_backend_cuda_moe_fused_ok(ggml_backend_t backend, int T, int top_k, int n_as);
// Stream-ordered D2H of `nbytes` from device d_src into pinned h_dst, then record done_event (nullable).
GGML_BACKEND_API bool ggml_cuda_expert_wire_d2h_enqueue(ggml_backend_t backend, const void * d_src, void * h_dst,
                                                        size_t nbytes, void * done_event);

#ifdef  __cplusplus
}
#endif
