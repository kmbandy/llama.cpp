#pragma once

#include "ggml.h"
#include "ggml-alloc.h"

#ifdef GGML_BACKEND_SHARED
#    if defined(_WIN32) && !defined(__MINGW32__)
#        ifdef GGML_BACKEND_BUILD
#            define GGML_BACKEND_API __declspec(dllexport) extern
#        else
#            define GGML_BACKEND_API __declspec(dllimport) extern
#        endif
#    else
#        define GGML_BACKEND_API __attribute__ ((visibility ("default"))) extern
#    endif
#else
#    define GGML_BACKEND_API extern
#endif

#ifdef  __cplusplus
extern "C" {
#endif

    typedef struct ggml_backend_buffer_type * ggml_backend_buffer_type_t;
    typedef struct ggml_backend_buffer * ggml_backend_buffer_t;
    typedef struct ggml_backend_event * ggml_backend_event_t;
    typedef struct ggml_backend * ggml_backend_t;
    typedef void * ggml_backend_graph_plan_t;
    typedef struct ggml_backend_reg * ggml_backend_reg_t;
    typedef struct ggml_backend_device * ggml_backend_dev_t;


    //
    // Backend buffer type
    //

    GGML_API const char *          ggml_backend_buft_name            (ggml_backend_buffer_type_t buft);
    GGML_API ggml_backend_buffer_t ggml_backend_buft_alloc_buffer    (ggml_backend_buffer_type_t buft, size_t size);
    GGML_API ggml_backend_buffer_t ggml_backend_buft_alloc_buffer_n  (ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors);
    GGML_API size_t                ggml_backend_buft_get_alignment   (ggml_backend_buffer_type_t buft);
    GGML_API size_t                ggml_backend_buft_get_max_size    (ggml_backend_buffer_type_t buft);
    GGML_API size_t                ggml_backend_buft_get_alloc_size  (ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor);
    GGML_API size_t                ggml_backend_buft_get_alloc_size_n(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors);
    GGML_API bool                  ggml_backend_buft_is_host         (ggml_backend_buffer_type_t buft);
    GGML_API ggml_backend_dev_t    ggml_backend_buft_get_device      (ggml_backend_buffer_type_t buft);

    //
    // Backend buffer
    //

    enum ggml_backend_buffer_usage {
        GGML_BACKEND_BUFFER_USAGE_ANY = 0,
        GGML_BACKEND_BUFFER_USAGE_WEIGHTS = 1,
        GGML_BACKEND_BUFFER_USAGE_COMPUTE = 2,
    };

    GGML_API const char *                   ggml_backend_buffer_name          (ggml_backend_buffer_t buffer);
    GGML_API void                           ggml_backend_buffer_free          (ggml_backend_buffer_t buffer);
    GGML_API void *                         ggml_backend_buffer_get_base      (ggml_backend_buffer_t buffer);
    GGML_API size_t                         ggml_backend_buffer_get_size      (ggml_backend_buffer_t buffer);
    GGML_API enum ggml_status               ggml_backend_buffer_init_tensor   (ggml_backend_buffer_t buffer, struct ggml_tensor * tensor);
    GGML_API size_t                         ggml_backend_buffer_get_alignment (ggml_backend_buffer_t buffer);
    GGML_API size_t                         ggml_backend_buffer_get_max_size  (ggml_backend_buffer_t buffer);
    GGML_API size_t                         ggml_backend_buffer_get_alloc_size(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor);
    GGML_API void                           ggml_backend_buffer_clear         (ggml_backend_buffer_t buffer, uint8_t value);
    GGML_API bool                           ggml_backend_buffer_is_host       (ggml_backend_buffer_t buffer);
    GGML_API void                           ggml_backend_buffer_set_usage     (ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage);
    GGML_API enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage     (ggml_backend_buffer_t buffer);
    GGML_API ggml_backend_buffer_type_t     ggml_backend_buffer_get_type      (ggml_backend_buffer_t buffer);
    GGML_API void                           ggml_backend_buffer_reset         (ggml_backend_buffer_t buffer);

    // tensor copy between different backends
    GGML_API void ggml_backend_tensor_copy  (const struct ggml_tensor * src, struct ggml_tensor * dst);
    GGML_API void ggml_backend_tensor_copy_n(const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors);

    //
    // Backend (stream)
    //

    GGML_API ggml_guid_t  ggml_backend_guid(ggml_backend_t backend);
    GGML_API const char * ggml_backend_name(ggml_backend_t backend);
    GGML_API void         ggml_backend_free(ggml_backend_t backend);

    GGML_API ggml_backend_buffer_type_t ggml_backend_get_default_buffer_type(ggml_backend_t backend);
    GGML_API ggml_backend_buffer_t      ggml_backend_alloc_buffer(ggml_backend_t backend, size_t size);
    GGML_API size_t                     ggml_backend_get_alignment(ggml_backend_t backend);
    GGML_API size_t                     ggml_backend_get_max_size(ggml_backend_t backend);

    GGML_API void ggml_backend_tensor_set_async   (ggml_backend_t backend,       struct ggml_tensor * tensor, const void * data, size_t offset, size_t size);
    GGML_API void ggml_backend_tensor_get_async   (ggml_backend_t backend, const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size);
    GGML_API void ggml_backend_tensor_set_2d_async(ggml_backend_t backend,       struct ggml_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
    GGML_API void ggml_backend_tensor_get_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);

    // "offset" refers to the offset in tensor->data for setting/getting data
    GGML_API void ggml_backend_tensor_set   (      struct ggml_tensor * tensor, const void * data, size_t offset, size_t size);
    GGML_API void ggml_backend_tensor_get   (const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size);
    GGML_API void ggml_backend_tensor_set_2d(      struct ggml_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
    GGML_API void ggml_backend_tensor_get_2d(const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
    GGML_API void ggml_backend_tensor_set_n (      struct ggml_tensor * const * tensors, const void * data, const size_t * offsets, const size_t * sizes, const size_t * data_offsets, size_t n_tensors);
    GGML_API void ggml_backend_tensor_get_n (const struct ggml_tensor * const * tensors,       void * data, const size_t * offsets, const size_t * sizes, const size_t * data_offsets, size_t n_tensors);
    GGML_API void ggml_backend_tensor_memset(      struct ggml_tensor * tensor,     uint8_t value, size_t offset, size_t size);

    GGML_API void ggml_backend_synchronize(ggml_backend_t backend);

    GGML_API ggml_backend_graph_plan_t ggml_backend_graph_plan_create(ggml_backend_t backend, struct ggml_cgraph * cgraph);
    GGML_API void                      ggml_backend_graph_plan_free  (ggml_backend_t backend, ggml_backend_graph_plan_t plan);

    GGML_API enum ggml_status ggml_backend_graph_plan_compute (ggml_backend_t backend, ggml_backend_graph_plan_t plan);
    GGML_API enum ggml_status ggml_backend_graph_compute      (ggml_backend_t backend, struct ggml_cgraph * cgraph);
    GGML_API enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend, struct ggml_cgraph * cgraph);

    // NOTE: will be removed, use device version instead
    GGML_API bool ggml_backend_supports_op(ggml_backend_t backend, const struct ggml_tensor * op);
    GGML_API bool ggml_backend_supports_buft(ggml_backend_t backend, ggml_backend_buffer_type_t buft);
    GGML_API bool ggml_backend_offload_op(ggml_backend_t backend, const struct ggml_tensor * op);

    // asynchronous copy
    // the copy is performed after all the currently queued operations in backend_src
    // backend_dst will wait for the copy to complete before performing other operations
    // automatic fallback to sync copy if async is not supported
    GGML_API void ggml_backend_tensor_copy_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const struct ggml_tensor * src, struct ggml_tensor * dst);

    GGML_API ggml_backend_dev_t ggml_backend_get_device(ggml_backend_t backend);

    //
    // Events
    //

    GGML_API ggml_backend_event_t ggml_backend_event_new(ggml_backend_dev_t device);
    GGML_API void                 ggml_backend_event_free(ggml_backend_event_t event);
    GGML_API void                 ggml_backend_event_record(ggml_backend_event_t event, ggml_backend_t backend);
    GGML_API void                 ggml_backend_event_synchronize(ggml_backend_event_t event);
    GGML_API void                 ggml_backend_event_wait(ggml_backend_t backend, ggml_backend_event_t event);

    //
    // Backend device
    //

    enum ggml_backend_dev_type {
        // CPU device using system memory
        GGML_BACKEND_DEVICE_TYPE_CPU,
        // GPU device using dedicated memory
        GGML_BACKEND_DEVICE_TYPE_GPU,
        // integrated GPU device using host memory
        GGML_BACKEND_DEVICE_TYPE_IGPU,
        // accelerator devices intended to be used together with the CPU backend (e.g. BLAS or AMX)
        GGML_BACKEND_DEVICE_TYPE_ACCEL,
        // "meta" device wrapping multiple other devices for tensor parallelism
        GGML_BACKEND_DEVICE_TYPE_META,
    };

    // functionality supported by the device
    struct ggml_backend_dev_caps {
        // asynchronous operations
        bool async;
        // pinned host buffer
        bool host_buffer;
        // creating buffers from host ptr
        bool buffer_from_host_ptr;
        // event synchronization
        bool events;
        // mmap is supported for loading
        bool mmap_support;
        // set_tensor_async from host memory can be ordered with the graph computation and can therefore be faster than a blocking write
        bool fast_async_host_input;
    };

    // all the device properties
    struct ggml_backend_dev_props {
        // device name
        const char * name;
        // device description
        const char * description;
        // device free memory in bytes
        size_t memory_free;
        // device total memory in bytes
        size_t memory_total;
        // device type
        enum ggml_backend_dev_type type;
        // device id
        //   for PCI devices, this should be the lower-case PCI bus id formatted as "domain:bus:device.function" (e.g. "0000:c1:00.0")
        //   if the id is unknown, this should be NULL
        const char * device_id;
        // device capabilities
        struct ggml_backend_dev_caps caps;
    };

    GGML_API const char *                  ggml_backend_dev_name(ggml_backend_dev_t device);
    GGML_API const char *                  ggml_backend_dev_description(ggml_backend_dev_t device);
    GGML_API void                          ggml_backend_dev_memory(ggml_backend_dev_t device, size_t * free, size_t * total);
    GGML_API enum ggml_backend_dev_type    ggml_backend_dev_type(ggml_backend_dev_t device);
    GGML_API void                          ggml_backend_dev_get_props(ggml_backend_dev_t device, struct ggml_backend_dev_props * props);
    GGML_API ggml_backend_reg_t            ggml_backend_dev_backend_reg(ggml_backend_dev_t device);
    GGML_API ggml_backend_t                ggml_backend_dev_init(ggml_backend_dev_t device, const char * params);
    GGML_API ggml_backend_buffer_type_t    ggml_backend_dev_buffer_type(ggml_backend_dev_t device);
    GGML_API ggml_backend_buffer_type_t    ggml_backend_dev_host_buffer_type(ggml_backend_dev_t device);
    GGML_API ggml_backend_buffer_t         ggml_backend_dev_buffer_from_host_ptr(ggml_backend_dev_t device, void * ptr, size_t size, size_t max_tensor_size);

    GGML_API bool                          ggml_backend_dev_supports_op(ggml_backend_dev_t device, const struct ggml_tensor * op);
    GGML_API bool                          ggml_backend_dev_supports_buft(ggml_backend_dev_t device, ggml_backend_buffer_type_t buft);
    GGML_API bool                          ggml_backend_dev_offload_op(ggml_backend_dev_t device, const struct ggml_tensor * op);

    //
    // Backend (reg)
    //

    GGML_API const char *       ggml_backend_reg_name(ggml_backend_reg_t reg);
    GGML_API size_t             ggml_backend_reg_dev_count(ggml_backend_reg_t reg);
    GGML_API ggml_backend_dev_t ggml_backend_reg_dev_get(ggml_backend_reg_t reg, size_t index);
    GGML_API void *             ggml_backend_reg_get_proc_address(ggml_backend_reg_t reg, const char * name);

    // Common functions that may be obtained using ggml_backend_reg_get_proc_address

    // Context management and operations for faster communication between backends, used for tensor parallelism (meta backend)
    typedef void * (*ggml_backend_comm_init_t)(ggml_backend_t * backends, size_t n_backends);

    // Builds the communicator for the case where each rank is a separate process, so a process
    // owns one backend of the communicator rather than all of them.
    //
    // The caller provides bootstrap_callback, which moves bytes between the ranks before the
    // communicator exists. Each rank passes size bytes in send_buf, and recv_buf receives
    // world_size * size bytes in rank order. The backend decides what to exchange and how many
    // times to call it, and every rank must make the same calls in the same order.
    // comm_init_rank blocks until all world_size ranks have joined.
    typedef bool   (*ggml_backend_comm_bootstrap_callback)(void * user_data, const void * send_buf, void * recv_buf, size_t size);
    typedef void * (*ggml_backend_comm_init_rank_t)(ggml_backend_t backend, int rank, int world_size, ggml_backend_comm_bootstrap_callback bootstrap_callback, void * bootstrap_callback_data);

    typedef void   (*ggml_backend_comm_free_t)(void * comm_ctx);
    typedef bool   (*ggml_backend_comm_allreduce_tensor_t)(void * comm_ctx, struct ggml_tensor ** tensors);
    // Split AllReduce used by the meta backend to overlap two ubatches: begin() enqueues the wire transfer on the
    // comm context's side streams and returns immediately, end() makes the compute streams wait for the peer data
    // and applies the same in-place sum as the blocking call.  i_op selects one of GGML_BACKEND_COMM_MAX_OPS
    // independent op slots; an op slot must be ended before it is begun again, and at most GGML_BACKEND_COMM_MAX_OPS
    // ops may be in flight.  begin() returns false when the comm context cannot serve the call in split form
    // (the caller then reduces the tensors with the blocking call instead); end() after a begin() that returned
    // true is always valid, and a no-op when the whole reduce already ran inside begin().
    #define GGML_BACKEND_COMM_MAX_OPS 2
    typedef bool   (*ggml_backend_comm_allreduce_begin_t)(void * comm_ctx, struct ggml_tensor ** tensors, int i_op);
    typedef bool   (*ggml_backend_comm_allreduce_end_t)(void * comm_ctx, int i_op);

    // Select the backend's current compute stream by small integer index (0 == default). Used by
    // the meta backend (WP_META_SLOT_STREAMS) so that each rolling tensor-parallel overlap slot
    // (see ggml_backend_sched_graph_compute_async_meta_begin/_step/_end) dispatches its kernels,
    // AllReduce included, on its own stream instead of sharing the device's single default stream
    // with the other slot. Backends without multiple streams (or that don't support this) simply
    // don't export it from get_proc_address; the caller must treat a null lookup as "stays on
    // stream 0" and not assume every backend honors this. Not intended for general use outside the
    // meta backend's slot-dispatch hook.
    typedef void   (*ggml_backend_set_stream_no_t)(ggml_backend_t backend, int stream_no);

    // Split buffer type for tensor parallelism (old)
    typedef ggml_backend_buffer_type_t   (*ggml_backend_split_buffer_type_t)(int main_device, const float * tensor_split);
    // Set the number of threads for the backend
    typedef void                         (*ggml_backend_set_n_threads_t)(ggml_backend_t backend, int n_threads);
    // Get additional buffer types provided by the device (returns a NULL-terminated array)
    typedef ggml_backend_buffer_type_t * (*ggml_backend_dev_get_extra_bufts_t)(ggml_backend_dev_t device);
    // Set the abort callback for the backend
    typedef void                         (*ggml_backend_set_abort_callback_t)(ggml_backend_t backend, ggml_abort_callback abort_callback, void * abort_callback_data);
    // Get a list of feature flags supported by the backend (returns a NULL-terminated array)
    struct ggml_backend_feature {
        const char * name;
        const char * value;
    };
    typedef struct ggml_backend_feature * (*ggml_backend_get_features_t)(ggml_backend_reg_t reg);

    //
    // Backend registry
    //

    GGML_API void ggml_backend_register(ggml_backend_reg_t reg);

    GGML_API void ggml_backend_device_register(ggml_backend_dev_t device);

    // Backend (reg) enumeration
    GGML_API size_t             ggml_backend_reg_count(void);
    GGML_API ggml_backend_reg_t ggml_backend_reg_get(size_t index);
    GGML_API ggml_backend_reg_t ggml_backend_reg_by_name(const char * name);

    // Device enumeration
    GGML_API size_t             ggml_backend_dev_count(void);
    GGML_API ggml_backend_dev_t ggml_backend_dev_get(size_t index);
    GGML_API ggml_backend_dev_t ggml_backend_dev_by_name(const char * name);
    GGML_API ggml_backend_dev_t ggml_backend_dev_by_type(enum ggml_backend_dev_type type);

    // Direct backend (stream) initialization
    // = ggml_backend_dev_init(ggml_backend_dev_by_name(name), params)
    GGML_API ggml_backend_t ggml_backend_init_by_name(const char * name, const char * params);
    // = ggml_backend_dev_init(ggml_backend_dev_by_type(type), params)
    GGML_API ggml_backend_t ggml_backend_init_by_type(enum ggml_backend_dev_type type, const char * params);
    // = ggml_backend_dev_init(ggml_backend_dev_by_type(GPU) OR ggml_backend_dev_by_type(CPU), NULL)
    GGML_API ggml_backend_t ggml_backend_init_best(void);

    // Load a backend from a dynamic library and register it
    GGML_API ggml_backend_reg_t ggml_backend_load(const char * path);
    // Unload a backend if loaded dynamically and unregister it
    GGML_API void               ggml_backend_unload(ggml_backend_reg_t reg);
    // Load all known backends from dynamic libraries
    GGML_API void               ggml_backend_load_all(void);
    GGML_API void               ggml_backend_load_all_from_path(const char * dir_path);

    //
    // Backend scheduler
    //

    // The backend scheduler allows for multiple backend devices to be used together
    // Handles compute buffer allocation, assignment of tensors to backends, and copying of tensors between backends
    // The backends are selected based on:
    // - the backend that supports the operation
    // - the location of the pre-allocated tensors (e.g. the weights)
    /*
      Example usage:

        // operations that use tensors allocated in a buffer with USAGE_WEIGHTS will be assigned
        // preferably to run on the same backend as the buffer
        ggml_backend_buffer_set_usage(buf_weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        sched = ggml_backend_sched_new({backend_gpu, backend_gpu2, backend_cpu}, NULL, num_backends, GGML_DEFAULT_GRAPH_SIZE, false, true);

        // initialize buffers from a max size graph (optional)
        reserve_graph = build_graph(sched, max_batch_size);

        // manually assign nodes to a backend (optional, should not be needed in most cases)
        struct ggml_tensor * node = ggml_mul_mat(ctx, ...);
        ggml_backend_sched_set_tensor_backend(sched, node, backend_gpu);

        ggml_backend_sched_reserve(sched, reserve_graph);

        // compute
        graph = build_graph(sched); // the graph and its tensors are single-use in terms of allocation, multi-use in terms of computation
        for (int i = 0; i < 10; ++i) {
            ggml_backend_sched_graph_compute(sched, graph); // on the first iteration the graph is allocated automatically
        }

        // if there are graph inputs:
        graph = build_graph(sched); // get a new graph that is not allocated (the metadata for the old graph is freed once ggml_free is called)
        ggml_backend_sched_reset(sched); // clear the allocation of the previous graph
        ggml_backend_sched_alloc_graph(sched, graph); // explicitly allocate the new graph but do not execute it
        ggml_backend_tensor_set(input_tensor, ...); // copy data to the newly allocated graph tensors
        ggml_backend_sched_graph_compute(sched, graph); // execute the graph

        // as an alternative to the above it is also possible to assign the inputs to a dedicated context and
        // allocate them statically via ggml_backend_alloc_ctx_tensors
    }
    */

    typedef struct ggml_backend_sched * ggml_backend_sched_t;

    // Evaluation callback for each node in the graph (set with ggml_backend_sched_set_eval_callback)
    // when ask == true, the scheduler wants to know if the user wants to observe this node
    // this allows the scheduler to batch nodes together in order to evaluate them in a single call
    //
    // when ask == false, the scheduler is passing the node tensor to the user for observation
    // if the user returns false, the scheduler will cancel the graph compute
    //
    typedef bool (*ggml_backend_sched_eval_callback)(struct ggml_tensor * t, bool ask, void * user_data);

    // Called once before and once after each scheduler split is submitted.
    // The callback does not change split construction or synchronize a backend.
    typedef void (*ggml_backend_sched_split_callback)(const char * backend_name,
                                                      const struct ggml_cgraph * graph,
                                                      int split_id,
                                                      int n_splits,
                                                      bool before,
                                                      void * user_data);

    // Callback while copying input weights of a split
    // if the user returns false the scheduler simply copies the entire weight
    // the callback is called only for input weights in host buffers
    // the callback is called after all non-weight inputs of the split have been copied
    // `src` is the tensor in the previous split
    // `dst` is the copy of `src` in the split
    // `graph` is the compute graph of the split
    typedef bool (*ggml_backend_sched_copy_callback)(ggml_backend_t backend, const struct ggml_tensor * src, struct ggml_tensor * dst, struct ggml_cgraph * graph, void * user_data);

    // Callback when the buffers reserved for a graph are not sufficient and have to be reserved again
    // it happens on the graph allocation path and costs a synchronization of the backends
    // `sched` is the scheduler
    // `graph` is the compute graph being allocated
    // `backend_ids_changed` is true if the backend assignment of the graph nodes changed since the last allocation
    // `graph_size_changed` is true if the graph size changed since the last allocation
    typedef void (*ggml_backend_sched_realloc_callback)(ggml_backend_sched_t sched, struct ggml_cgraph * graph, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // Initialize a backend scheduler, backends with low index are given priority over backends with high index
    GGML_API ggml_backend_sched_t ggml_backend_sched_new(ggml_backend_t * backends, ggml_backend_buffer_type_t * bufts, int n_backends, size_t graph_size, bool parallel, bool op_offload);
    GGML_API void                 ggml_backend_sched_free(ggml_backend_sched_t sched);

    // Initialize backend buffers from a measure graph
    GGML_API void                 ggml_backend_sched_reserve_size(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph, size_t * sizes);
    GGML_API bool                 ggml_backend_sched_reserve(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph); // returns success

    GGML_API int                  ggml_backend_sched_get_n_backends(ggml_backend_sched_t sched);
    GGML_API ggml_backend_t       ggml_backend_sched_get_backend(ggml_backend_sched_t sched, int i);

    // Get the number of splits of the last graph
    GGML_API int                  ggml_backend_sched_get_n_splits(ggml_backend_sched_t sched);
    GGML_API int                  ggml_backend_sched_get_n_copies(ggml_backend_sched_t sched);

    GGML_API ggml_backend_buffer_type_t ggml_backend_sched_get_buffer_type(ggml_backend_sched_t sched, ggml_backend_t backend);
    GGML_API size_t                     ggml_backend_sched_get_buffer_size(ggml_backend_sched_t sched, ggml_backend_t backend);

    GGML_API void                 ggml_backend_sched_set_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node, ggml_backend_t backend);
    GGML_API ggml_backend_t       ggml_backend_sched_get_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node);

    // Split graph without allocating it
    GGML_API void                 ggml_backend_sched_split_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph);

    // Allocate and compute graph on the backend scheduler
    GGML_API bool                 ggml_backend_sched_alloc_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph); // returns success
    GGML_API enum ggml_status     ggml_backend_sched_graph_compute(ggml_backend_sched_t sched, struct ggml_cgraph * graph);
    GGML_API enum ggml_status     ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched, struct ggml_cgraph * graph);
    GGML_API enum ggml_status     ggml_backend_sched_graph_compute_async_pair(
            ggml_backend_sched_t sched_a, struct ggml_cgraph * graph_a,
            ggml_backend_sched_t sched_b, struct ggml_cgraph * graph_b);
    // Stepwise execution for a single Meta scheduler split. This is used by the
    // gated ubatch overlap path to replace a finished graph without draining
    // the other graph's final reduce.
    GGML_API bool                 ggml_backend_sched_graph_compute_async_meta_supported(ggml_backend_sched_t sched);
    // Index of the single overlap-enabled Meta split, or -1 when the graph cannot
    // be stepped (no Meta split, more than one, callbacks installed, not allocated).
    // Diagnostic only -- _supported() is (index >= 0).
    GGML_API int                  ggml_backend_sched_graph_compute_async_meta_split(ggml_backend_sched_t sched);
    GGML_API enum ggml_status     ggml_backend_sched_graph_compute_async_meta_begin(
            ggml_backend_sched_t sched, struct ggml_cgraph * graph, size_t i_slot, size_t * n_steps);
    GGML_API enum ggml_status     ggml_backend_sched_graph_compute_async_meta_step(
            ggml_backend_sched_t sched, size_t i_slot, int i_op, bool * pending, bool * finished);
    GGML_API enum ggml_status     ggml_backend_sched_graph_compute_async_meta_end(
            ggml_backend_sched_t sched, size_t i_slot, int i_op);

    // Segmented execution of the single split that holds the GGML_OP_TP_ALLREDUCE nodes (shard TP,
    // rolling overlap). Usage per allocated graph:
    //   n = _setup(sched)            -> number of segments, or -1 (unsupported: no AR split, several AR
    //                                   splits, callbacks installed, or the CUDA TP hooks are missing)
    //   _begin(sched)                -> runs the splits before the AR split, copies the AR split's inputs
    //   _step(sched, slot, &fin)     -> computes the next segment (sets the deferred AR slot first)
    //   _end(sched, slot)            -> finishes the AR of the slot's last segment; after the last
    //                                   segment, runs the splits after the AR split
    //   _defer_off(sched)            -> clears the deferred AR slot
    GGML_API int                  ggml_backend_sched_graph_compute_async_segments_setup(ggml_backend_sched_t sched);
    GGML_API enum ggml_status     ggml_backend_sched_graph_compute_async_segments_begin(ggml_backend_sched_t sched);
    GGML_API enum ggml_status     ggml_backend_sched_graph_compute_async_segments_step(
            ggml_backend_sched_t sched, size_t i_slot, bool * finished);
    GGML_API enum ggml_status     ggml_backend_sched_graph_compute_async_segments_end(
            ggml_backend_sched_t sched, size_t i_slot);
    GGML_API void                 ggml_backend_sched_graph_compute_async_segments_defer_off(ggml_backend_sched_t sched);
    GGML_API void                 ggml_backend_sched_synchronize(ggml_backend_sched_t sched);

    // Reset all assignments and allocators - must be called before changing the node backends or allocating a new graph.
    // This in effect deallocates all tensors that were previously allocated and leaves them with dangling pointers.
    // The correct way to use this API is to discard the deallocated tensors and create new ones.
    GGML_API void                 ggml_backend_sched_reset(ggml_backend_sched_t sched);

    // Set a callback to be called for each resulting node during graph compute
    GGML_API void                 ggml_backend_sched_set_eval_callback(ggml_backend_sched_t sched, ggml_backend_sched_eval_callback callback, void * user_data);

    // Set a callback at the existing scheduler split boundaries.
    GGML_API void                 ggml_backend_sched_set_split_callback(ggml_backend_sched_t sched, ggml_backend_sched_split_callback callback, void * user_data);

    // Process-wide timing hook for the single-schedule split loop (NULL = off, one branch per call).
    // ev: 1 split begin, 2 launch begin, 3 launch returned, 4 sync begin, 5 sync end.
    // split_id is -1 for a sync outside a split. is_gpu: 1 if the split or synced backend is not CPU.
    enum ggml_sched_span_event {
        GGML_SCHED_SPAN_SPLIT_BEGIN   = 1,
        GGML_SCHED_SPAN_LAUNCH_BEGIN  = 2,
        GGML_SCHED_SPAN_LAUNCHED      = 3,
        GGML_SCHED_SPAN_SYNC_BEGIN    = 4,
        GGML_SCHED_SPAN_SYNC_END      = 5,
    };
    typedef void (*ggml_backend_sched_span_hook_t)(int ev, int split_id, int n_splits, int is_gpu);
    GGML_API void                 ggml_backend_sched_set_span_hook(ggml_backend_sched_span_hook_t hook);

    // Set a callback to be called when the inputs weights of a split are being copied
    GGML_API void                 ggml_backend_sched_set_copy_callback(ggml_backend_sched_t sched, ggml_backend_sched_copy_callback callback, void * user_data);

    // Set a callback to be called when the compute buffers of a graph are being reallocated
    GGML_API void                 ggml_backend_sched_set_realloc_callback(ggml_backend_sched_t sched, ggml_backend_sched_realloc_callback callback, void * user_data);

    //
    // Meta backend
    //

#define GGML_BACKEND_META_MAX_DEVICES 16

    enum ggml_backend_meta_split_axis {
        // tensor split by tensor dimensions:
        GGML_BACKEND_SPLIT_AXIS_0 = 0,
        GGML_BACKEND_SPLIT_AXIS_1 = 1,
        GGML_BACKEND_SPLIT_AXIS_2 = 2,
        GGML_BACKEND_SPLIT_AXIS_3 = 3,

        GGML_BACKEND_SPLIT_AXIS_MIRRORED = 10, // all values on all backends
        GGML_BACKEND_SPLIT_AXIS_PARTIAL  = 11, // each backend has a partial sum
        GGML_BACKEND_SPLIT_AXIS_NONE     = 98, // the entire data is on a single device, effectively running without parallelization

        // for internal bookkeeping only:
        GGML_BACKEND_SPLIT_AXIS_UNKNOWN = 99,
    };
    GGML_API const char * ggml_backend_meta_split_axis_name(enum ggml_backend_meta_split_axis split_axis);

    struct ggml_backend_meta_split_state {
        enum ggml_backend_meta_split_axis axis;

        // for tensors with axis >= 0 && axis < GGML_MAX_DIMS:
        //   - each device has a slice of the tensor along the split axis
        //   - most tensors have n_segments == 1 and a contiguous slice of the tensor data
        //   - some tensors have an inhomogenenous data layout along the split axis,
        //     those tensors are divided into segments which are each individually split across devices
        //     (this usually happens when multiple tensors are fused into a single one)
        //   - ne has one entry per segment and device and that segment repeats nr times,
        //     in total when accounting for repetitions the segments add up to ggml_tensor::ne for that axis,
        //     the outer/inner loops are over segments/devices like [seg0_dev0_r0, seg0_dev1_r0, seg0_dev0_r1, seg0_dev1_r1, seg1_dev0_r0, seg1_dev1_r0],
        //   - for example, a transformer may have a fused QKV matrix rather than 3 matrices, those would be 3 separate segments
        //     that each need to be split individually across devices so that each device gets a slice of Q, K, and V,
        //     the Q matrix can be larger than the K and V matrices so this can either be expressed as 3 segments or as 2 segments
        //     where the segment for K/V repeats twice
        // for tensors with axis == MIRRORED || axis == PARTIAL || axis == NONE:
        //   - n_segments == 1
        //   - nr[0] == 1
        // for tensors with axis == NONE:
        //   - ne[i] is nonzero if and only if the ith device holds the data
        int64_t  ne[16*GGML_BACKEND_META_MAX_DEVICES];
        uint32_t nr[16];
        uint32_t n_segments;
    };

    // function to assign split states for statically allocated tensors, compute tensor split states will be assigned to be compatible:
    typedef struct ggml_backend_meta_split_state(*ggml_backend_meta_get_split_state_t)(const struct ggml_tensor * tensor, void * userdata);

    // create a new meta device from "simple" devices, meta buffer type/buffer/backend is then derived from this:
    // TODO: this looks a bit strange - a backend API creates a device. I think we should try
    //       express this as a backend registry functionality instead
    GGML_API ggml_backend_dev_t ggml_backend_meta_device(
        ggml_backend_dev_t * devs, size_t n_devs, ggml_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud);

    // Update a single int32 op_param slot on `tensor` AFTER graph build (e.g. from an
    // llm_graph_input_*::set_input() override), and have the value reach the tensor(s)
    // that actually execute the op.
    //
    // Background: ggml_backend_meta_buffer_init_tensor() memcpy's op_params from a meta
    // tensor into its per-device "simple" clones exactly once, at tensor-init time (graph
    // build / (re)allocation) -- see ggml-backend-meta.cpp. A graph that is later reused
    // across ubatches (same shape, no rebuild) never re-runs that copy, so plain
    // `tensor->op_params[i] = v` on the meta tensor only updates the (unused-by-compute)
    // meta tensor itself and is silently lost for every subsequent call on a reused graph.
    // This function additionally re-propagates the write to every already-materialized
    // per-device simple tensor for `tensor`, so op_params fields that are meant to carry a
    // host-known value that changes call-to-call (unlike op_params fields that describe the
    // model/shape and are correctly captured once) stay live across graph reuse.
    //
    // If `tensor->buffer` is not a meta buffer this just does `tensor->op_params[i] = v`.
    GGML_API void ggml_backend_meta_buffer_set_op_param_i32(struct ggml_tensor * tensor, int i, int32_t v);

    // MAD-LAB (pinned-host MTP draft handoff -- see llama-context.cpp's
    // nextn_stage_pinned* members and draft-handoff-device-0912.txt): narrow
    // public accessors for the per-physical-device pieces behind a meta
    // backend/tensor. These already had external linkage in
    // ggml-backend-meta.cpp (used internally there and, for the first two,
    // by llama-model.cpp) but were never declared here; declaring them lets
    // a caller reach device 0's own simple backend/tensor for a MIRRORED
    // activation tensor (every device already holds the full rows after the
    // final AllReduce) directly -- bypassing the Meta wrapper, which has no
    // event support (event_new/event_record are nullptr, "Not
    // implemented"), so a real CUDA/HIP event can be recorded on the exact
    // backend/stream the D2H copy runs on.
    GGML_API bool           ggml_backend_is_meta(ggml_backend_t backend);
    GGML_API bool           ggml_backend_buffer_is_meta(ggml_backend_buffer_t buffer);
    GGML_API size_t         ggml_backend_meta_n_backends(ggml_backend_t meta_backend);
    GGML_API ggml_backend_t ggml_backend_meta_simple_backend(ggml_backend_t meta_backend, size_t index);
    // Returns the per-device "simple" clone of `tensor` (index in [0, ggml_backend_meta_n_backends)),
    // or nullptr if that clone has not been materialized for the tensor yet (e.g. queried
    // before the owning graph has been built/allocated at least once).
    GGML_API struct ggml_tensor * ggml_backend_meta_get_simple_tensor(const struct ggml_tensor * tensor, size_t index);

    // MAD-LAB (WP_DFLASH_BORROW_META, dflash-borrow-meta-0912.txt): given a tensor
    // that is pre-allocated in a Meta buffer, find the per-device index (suitable
    // for ggml_backend_meta_get_simple_tensor()) whose simple buffer's underlying
    // device is `dev`, or -1 if no device in the split matches or `tensor->buffer`
    // is not a meta buffer.
    //
    // This is a device *lookup*, not a correctness check: for a MIRRORED tensor
    // (e.g. token_embd.weight, which the split-state rules in llama-model.cpp
    // never assign a per-tensor pattern to and which therefore falls to the
    // MIRRORED catch-all) every index holds the full tensor, so the index found
    // here is directly usable as a zero-copy stand-in for the meta tensor on that
    // device's own scheduler. For a tensor split along a real axis (e.g.
    // output.weight, split AXIS_1 == the vocab dimension for every non-DSV4 arch --
    // see the `pattern_output_weight` branch in llama_meta_device_get_split_state())
    // the tensor returned by ggml_backend_meta_get_simple_tensor() at the found
    // index is only that device's SHARD, not the full tensor -- callers MUST NOT
    // use this to bypass a split tensor's meta dispatch, only a mirrored one.
    GGML_API int ggml_backend_meta_find_device_index_for_tensor(const struct ggml_tensor * tensor, ggml_backend_dev_t dev);

    // Rank-windowed variant, for tensor parallelism spanning more than one process/host.
    //
    // The split-state callback is expected to describe a WORLD of `n_world` devices, i.e. the
    // ggml_backend_meta_split_state::ne array it returns is indexed [segment*n_world + world_device].
    // This process owns only the contiguous window [rank_first, rank_first + n_devs) of that world
    // and allocates/computes only those slices; the remaining world devices exist in the split
    // state so that every process derives an IDENTICAL global row map, identical per-node split
    // states and therefore an identical subgraph sequence.
    //
    // ggml_backend_meta_device(devs, n, cb, ud) == ggml_backend_meta_device_ranked(devs, n, n, 0, cb, ud),
    // and with n_world == n_devs && rank_first == 0 every code path below is byte-identical to it.
    //
    // The cross-process sum of the per-rank partial reductions is NOT performed here.
    GGML_API ggml_backend_dev_t ggml_backend_meta_device_ranked(
        ggml_backend_dev_t * devs, size_t n_devs, size_t n_world, size_t rank_first,
        ggml_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud);

    // Size of the world this meta device belongs to, and the index of its first local device in it.
    GGML_API size_t ggml_backend_meta_dev_n_world   (ggml_backend_dev_t meta_dev);
    GGML_API size_t ggml_backend_meta_dev_rank_first(ggml_backend_dev_t meta_dev);

    // True when this backend is a meta backend (device type GGML_BACKEND_DEVICE_TYPE_META).
    GGML_API bool ggml_backend_meta_is_meta(ggml_backend_t backend);

    // Local simple backend count / world size / first local world index of a meta backend.
    GGML_API size_t ggml_backend_meta_n_local   (ggml_backend_t meta_backend);
    GGML_API size_t ggml_backend_meta_n_world   (ggml_backend_t meta_backend);
    GGML_API size_t ggml_backend_meta_rank_first(ggml_backend_t meta_backend);

    // Cross-host reduce hook.
    //
    // Called at every reduce point AFTER the local (intra-process) reduce has completed and BEFORE
    // the next subgraph runs. `data` holds this rank's partial sum as `n_values` contiguous f32
    // values in host memory; on return it must hold the sum over ALL ranks, computed in an order
    // that is fixed and identical on every rank. Return false to abort the graph.
    //
    // The buffer handed to the callback is owned by the meta backend, is allocated once from the
    // simple backend's host (pinned, where available) buffer type, and is reused for every call.
    //
    // Installed by the host application so that ggml keeps no dependency on a transport. With no
    // reducer installed the meta backend behaves exactly as it did before this hook existed.
    typedef bool (*ggml_backend_meta_cross_host_reduce_t)(void * ud, float * data, size_t n_values);
    GGML_API void ggml_backend_meta_set_cross_host_reduce(
        ggml_backend_t meta_backend, ggml_backend_meta_cross_host_reduce_t reduce, void * ud);

    // WP_TP_TRACE=1 only: publish the width of the ubatch currently being processed so that the
    // meta backend's trace lines can be correlated with the host's per-decode trace. The value is
    // stored in a plain global and read by nothing except those lines; calling this is a no-op
    // when the trace is off, and not calling it at all simply prints n_tokens=0.
    GGML_API void ggml_backend_meta_trace_set_ubatch(int32_t n_tokens);

    //
    // Utils
    //

    struct ggml_backend_graph_copy {
        ggml_backend_buffer_t buffer;
        struct ggml_context * ctx_allocated;
        struct ggml_context * ctx_unallocated;
        struct ggml_cgraph * graph;
    };

    // Copy a graph to a different backend
    GGML_API struct ggml_backend_graph_copy ggml_backend_graph_copy(ggml_backend_t backend, struct ggml_cgraph * graph);
    GGML_API void                           ggml_backend_graph_copy_free(struct ggml_backend_graph_copy copy);

    typedef bool (*ggml_backend_eval_callback)(int node_index, struct ggml_tensor * t1, struct ggml_tensor * t2, void * user_data);

    // Compare the output of two backends
    GGML_API bool ggml_backend_compare_graph_backend(ggml_backend_t backend1, ggml_backend_t backend2, struct ggml_cgraph * graph, ggml_backend_eval_callback callback, void * user_data, struct ggml_tensor const * const * test_nodes, size_t num_test_nodes);

    // Tensor initialization
    GGML_API enum ggml_status ggml_backend_tensor_alloc(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, void * addr);
    GGML_API enum ggml_status ggml_backend_view_init(struct ggml_tensor * tensor);

    // CPU buffer types are always available
    GGML_API ggml_backend_buffer_t      ggml_backend_cpu_buffer_from_ptr(void * ptr, size_t size);
    GGML_API ggml_backend_buffer_type_t ggml_backend_cpu_buffer_type(void);

    // Host-side phase timing, LLAMA_HOST_PHASE=1 (default off). Every LLAMA_HOST_PHASE_EVERY
    // (default 16) llama_context::decode() calls, one summary line goes to stderr with the mean
    // ms per decode call of each phase. Phases nest: DECODE > UBATCH > {BUILD, REUSE, SPLIT,
    // ALLOC, SET_INPUTS, COMPUTE > CUDA_GRAPH > CUDA_NODES > CUDA_FUSE}, plus SYNC and OUTPUT.
    enum ggml_host_phase {
        GGML_HOST_PHASE_DECODE,      // llama_context::decode, one per call (drives the summary)
        GGML_HOST_PHASE_UBATCH,      // llama_context::process_ubatch
        GGML_HOST_PHASE_BUILD,       // model.build_graph
        GGML_HOST_PHASE_REUSE,       // graph_params + llm_graph_result::can_reuse
        GGML_HOST_PHASE_SPLIT,       // ggml_backend_sched_split_graph
        GGML_HOST_PHASE_ALLOC,       // ggml_backend_sched_alloc_splits
        GGML_HOST_PHASE_SET_INPUTS,  // llm_graph_result::set_inputs
        GGML_HOST_PHASE_COMPUTE,     // ggml_backend_sched_compute_splits (backend dispatch loop)
        GGML_HOST_PHASE_CUDA_GRAPH,  // ggml_backend_cuda_graph_compute, whole call
        GGML_HOST_PHASE_CUDA_NODES,  // per-node dispatch loop (ggml_cuda_graph_evaluate_and_capture)
        GGML_HOST_PHASE_CUDA_FUSE,   // ggml_cuda_try_fuse, summed over nodes
        GGML_HOST_PHASE_SYNC,        // ggml_backend_sched_synchronize (explicit GPU wait)
        GGML_HOST_PHASE_SPLIT_SYNC,  // waits inside compute_splits (event/backend sync between splits)
        GGML_HOST_PHASE_OUTPUT,      // decode output readback (extract_ubatch), incl. implicit GPU wait
        GGML_HOST_PHASE_COUNT,
    };

    GGML_API bool    ggml_host_phase_enabled(void);
    GGML_API void    ggml_host_phase_add(enum ggml_host_phase phase, int64_t dur_us);

#ifdef  __cplusplus
    // RAII timer: adds the scope's wall time to `phase`. Costs one cached bool check when off.
    struct ggml_host_phase_scope {
        enum ggml_host_phase phase;
        int64_t              t0;
        explicit ggml_host_phase_scope(enum ggml_host_phase p) : phase(p), t0(ggml_host_phase_enabled() ? ggml_time_us() : 0) {}
        ~ggml_host_phase_scope() { if (t0 != 0) { ggml_host_phase_add(phase, ggml_time_us() - t0); } }
        ggml_host_phase_scope(const ggml_host_phase_scope &) = delete;
        ggml_host_phase_scope & operator=(const ggml_host_phase_scope &) = delete;
    };
#endif

#ifdef  __cplusplus
}
#endif
