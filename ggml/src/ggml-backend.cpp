// Note: porting this file to C++ is a work in progress

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-impl.h"

#include <assert.h>
#include <atomic>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <process.h>
#define wp_st_getpid() _getpid()
#else
#include <unistd.h>
#define wp_st_getpid() getpid()
#endif
#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// Optional HIP multi-input stage flush (defined in ggml-cuda.cu when ROCm linked).
// Weak so CPU-only builds still link.
extern "C" void ggml_backend_cuda_xdev_batch_flush(void) __attribute__((weak));
extern "C" bool ggml_backend_cuda_synchronize_compute(ggml_backend_t backend) __attribute__((weak));

// LLAMA_HOST_PHASE: see enum ggml_host_phase in ggml-backend.h. Accumulators are process-wide
// atomics because the phases run in libggml-cuda and libllama as well as here.
static const char * const ggml_host_phase_names[GGML_HOST_PHASE_COUNT] = {
    "decode", "ubatch", "build", "reuse", "split", "alloc", "set_inputs", "compute",
    "cuda_graph", "cuda_nodes", "cuda_fuse", "sync", "split_sync", "output",
};
static std::atomic<int64_t> ggml_host_phase_sum_us[GGML_HOST_PHASE_COUNT];
static std::atomic<int64_t> ggml_host_phase_calls[GGML_HOST_PHASE_COUNT];

bool ggml_host_phase_enabled(void) {
    static const bool on = [] {
        const char * e = getenv("LLAMA_HOST_PHASE");
        return e != nullptr && e[0] != '\0' && strcmp(e, "0") != 0;
    }();
    return on;
}

static int ggml_host_phase_every(void) {
    static const int every = [] {
        const char * e = getenv("LLAMA_HOST_PHASE_EVERY");
        const int v = e != nullptr ? atoi(e) : 16;
        return v > 0 ? v : 16;
    }();
    return every;
}

void ggml_host_phase_add(enum ggml_host_phase phase, int64_t dur_us) {
    ggml_host_phase_sum_us[phase].fetch_add(dur_us, std::memory_order_relaxed);
    const int64_t n = ggml_host_phase_calls[phase].fetch_add(1, std::memory_order_relaxed) + 1;
    if (phase != GGML_HOST_PHASE_DECODE || n % ggml_host_phase_every() != 0) {
        return;
    }
    // one line per window: mean ms per decode call for every phase, then reset the window
    fprintf(stderr, "host-phase n=%d ms/decode:", ggml_host_phase_every());
    for (int i = 0; i < GGML_HOST_PHASE_COUNT; ++i) {
        const int64_t sum = ggml_host_phase_sum_us[i].exchange(0, std::memory_order_relaxed);
        ggml_host_phase_calls[i].store(0, std::memory_order_relaxed);
        fprintf(stderr, " %s=%.3f", ggml_host_phase_names[i], sum / 1000.0 / ggml_host_phase_every());
    }
    fprintf(stderr, "\n");
    fflush(stderr);
}

#ifdef __APPLE__
#include <sys/types.h>
#include <sys/sysctl.h>
#endif


// backend buffer type

const char * ggml_backend_buft_name(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_name(buft);
}

ggml_backend_buffer_t ggml_backend_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    GGML_ASSERT(buft);
    if (size == 0) {
        // return a dummy buffer for zero-sized allocations
        return ggml_backend_buffer_init(buft, {}, NULL, 0);
    }
    return buft->iface.alloc_buffer(buft, size);
}

// shared planning logic for allocating a list of tensors into one or more buffers of the given type
struct ggml_backend_buft_alloc_buffer_n_plan_item {
    size_t size;  // total bytes for this buffer
    int    first; // first tensor index (inclusive)
    int    last;  // last tensor index (exclusive)
};

using ggml_backend_buft_alloc_buffer_n_plan_t = std::vector<ggml_backend_buft_alloc_buffer_n_plan_item>;

static ggml_backend_buft_alloc_buffer_n_plan_t ggml_backend_buft_alloc_buffer_n_plan(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    ggml_backend_buft_alloc_buffer_n_plan_t plan;

    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    const size_t max_size  = ggml_backend_buft_get_max_size(buft);

    size_t cur_buf_size = 0;
    int    first        = 0;

    for (int i = 0; i < n_tensors; i++) {
        size_t this_size = 0;
        struct ggml_tensor * t = tensors[i];
        if (t->data == NULL && t->view_src == NULL) {
            this_size = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), alignment);
        }

        // flush the current buffer if adding this tensor would exceed max_size
        if (cur_buf_size > 0 && (cur_buf_size + this_size) > max_size) {
            plan.push_back({ cur_buf_size, first, i });
            cur_buf_size = this_size;
            first        = i;
        } else {
            cur_buf_size += this_size;
        }
    }

    if (cur_buf_size > 0) {
        plan.push_back({ cur_buf_size, first, n_tensors });
    }

    return plan;
}

// default implementation of alloc_buffer_n
// allocates tensors from a list into one or more buffers of the given type
static ggml_backend_buffer_t ggml_backend_buft_alloc_buffer_n_default(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const ggml_backend_buft_alloc_buffer_n_plan_t plan = ggml_backend_buft_alloc_buffer_n_plan(buft, tensors, n_tensors);

    std::vector<ggml_backend_buffer_t> buffers;
    buffers.reserve(plan.size());

    for (const ggml_backend_buft_alloc_buffer_n_plan_item & item : plan) {
        ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, item.size);
        if (buffer == NULL) {
            GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(buft), item.size);
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            return NULL;
        }

        struct ggml_tallocr tallocr = ggml_tallocr_new(buffer);

        // allocate tensors in the current buffer
        struct ggml_tensor * t_failed = NULL;
        for (int j = item.first; j < item.last; j++) {
            struct ggml_tensor * t = tensors[j];
            if (t->data == NULL) {
                if (t->view_src == NULL) {
                    if (ggml_tallocr_alloc(&tallocr, t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                } else if (t->buffer == NULL) {
                    if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                }
            } else {
                if (t->view_src != NULL && t->buffer == NULL) {
                    // view of a pre-allocated tensor
                    if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                }
            }
        }
        if (t_failed != NULL) {
            GGML_LOG_ERROR("%s: failed to initialize tensor %s\n", __func__, t_failed->name);
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            ggml_backend_buffer_free(buffer);
            return NULL;
        }

        buffers.push_back(buffer);
    }

    if (buffers.empty()) {
        return NULL;
    }

    if (buffers.size() == 1) {
        return buffers[0];
    }

    return ggml_backend_multi_buffer_alloc_buffer(buffers.data(), buffers.size());
}

// default implementation of get_alloc_size_n
// returns the total size that alloc_buffer_n_default would allocate for the given tensors
static size_t ggml_backend_buft_get_alloc_size_n_default(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const ggml_backend_buft_alloc_buffer_n_plan_t plan = ggml_backend_buft_alloc_buffer_n_plan(buft, tensors, n_tensors);

    size_t total = 0;
    for (const ggml_backend_buft_alloc_buffer_n_plan_item & item : plan) {
        total += item.size;
    }
    return total;
}

ggml_backend_buffer_t ggml_backend_buft_alloc_buffer_n(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    GGML_ASSERT(buft);
    if (buft->iface.alloc_buffer_n) {
        return buft->iface.alloc_buffer_n(buft, tensors, n_tensors);
    }
    return ggml_backend_buft_alloc_buffer_n_default(buft, tensors, n_tensors);
}

size_t ggml_backend_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_alignment(buft);
}

size_t ggml_backend_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    // get_max_size is optional, defaults to SIZE_MAX
    if (buft->iface.get_max_size) {
        return buft->iface.get_max_size(buft);
    }
    return SIZE_MAX;
}

size_t ggml_backend_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    GGML_ASSERT(buft);
    // get_alloc_size is optional, defaults to ggml_nbytes
    if (buft->iface.get_alloc_size) {
        size_t size = buft->iface.get_alloc_size(buft, tensor);
        assert(size >= ggml_nbytes(tensor));

        // [TAG_ALLOC_SIZE_EXPAND]
        // if you hit this assert, update ggml_backend_op_alloc_size_may_expand() accordingly
        GGML_ASSERT(size <= ggml_nbytes(tensor) ||
                    ggml_op_is_empty(tensor->op) ||
                    ggml_is_quantized(tensor->type) || // [TAG_ALLOC_SIZE_EXPAND]
                    ggml_op_alloc_size_may_expand(tensor->op));

        return size;
    }
    return ggml_nbytes(tensor);
}

size_t ggml_backend_buft_get_alloc_size_n(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    GGML_ASSERT(buft);
    if (buft->iface.get_alloc_size_n) {
        return buft->iface.get_alloc_size_n(buft, tensors, n_tensors);
    }
    return ggml_backend_buft_get_alloc_size_n_default(buft, tensors, n_tensors);
}

bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    if (buft->iface.is_host) {
        return buft->iface.is_host(buft);
    }
    return false;
}

ggml_backend_dev_t ggml_backend_buft_get_device(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->device;
}

// backend buffer

ggml_backend_buffer_t ggml_backend_buffer_init(
               ggml_backend_buffer_type_t buft,
        struct ggml_backend_buffer_i      iface,
               void *                     context,
               size_t                     size) {
    ggml_backend_buffer_t buffer = new ggml_backend_buffer {
        /* .interface = */ iface,
        /* .buft      = */ buft,
        /* .context   = */ context,
        /* .size      = */ size,
        /* .usage     = */ GGML_BACKEND_BUFFER_USAGE_ANY
    };

    return buffer;
}

const char * ggml_backend_buffer_name(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_name(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_free(ggml_backend_buffer_t buffer) {
    if (buffer == NULL) {
        return;
    }

    if (buffer->iface.free_buffer != NULL) {
        buffer->iface.free_buffer(buffer);
    }
    delete buffer;
}

size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->size;
}

void * ggml_backend_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    // get_base is optional if the buffer is zero-sized
    if (!ggml_backend_buffer_is_meta(buffer) && buffer->size == 0) {
        return NULL;
    }

    // FIXME JG: a multi_buffer has a non-zero size, according to the above comment get_base is not optional,
    //     I don't know whether the above comment is correct
    if (!buffer->iface.get_base) {
        return NULL;
    }

    void * base = buffer->iface.get_base(buffer);

    GGML_ASSERT(base != NULL && "backend buffer base cannot be NULL");

    return base;
}

enum ggml_status ggml_backend_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    GGML_ASSERT(buffer);
    // init_tensor is optional
    if (buffer->iface.init_tensor) {
        return buffer->iface.init_tensor(buffer, tensor);
    }
    return GGML_STATUS_SUCCESS;
}

void ggml_backend_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    // clear is optional if the buffer is zero-sized
    if (buffer->size == 0) {
        return;
    }

    buffer->iface.clear(buffer, value);
}

size_t ggml_backend_buffer_get_alignment(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_alignment(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_max_size(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_max_size(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_alloc_size(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor) {
    return ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(buffer), tensor);
}

bool ggml_backend_buffer_is_host(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_is_host(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    buffer->usage = usage;

    // FIXME: add a generic callback to the buffer interface
    if (ggml_backend_buffer_is_multi_buffer(buffer)) {
        ggml_backend_multi_buffer_set_usage(buffer, usage);
    } else if (ggml_backend_buffer_is_meta(buffer)) {
        ggml_backend_meta_buffer_set_usage(buffer, usage);
    }
}

enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->usage;
}

ggml_backend_buffer_type_t ggml_backend_buffer_get_type(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->buft;
}

void ggml_backend_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    if (buffer->iface.reset) {
        buffer->iface.reset(buffer);
    }
}

bool ggml_backend_buffer_copy_tensor(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    ggml_backend_buffer_t dst_buf = dst->view_src ? dst->view_src->buffer : dst->buffer;
    if (dst_buf->iface.cpy_tensor) {
        return dst_buf->iface.cpy_tensor(dst_buf, src, dst);
    }
    return false;
}

// backend

ggml_guid_t ggml_backend_guid(ggml_backend_t backend) {
    if (backend == NULL) {
        return NULL;
    }
    return backend->guid;
}

const char * ggml_backend_name(ggml_backend_t backend) {
    if (backend == NULL) {
        return "NULL";
    }
    return backend->iface.get_name(backend);
}

void ggml_backend_free(ggml_backend_t backend) {
    if (backend == NULL) {
        return;
    }

    backend->iface.free(backend);
}

ggml_backend_buffer_type_t ggml_backend_get_default_buffer_type(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_buffer_type(backend->device);
}

ggml_backend_buffer_t ggml_backend_alloc_buffer(ggml_backend_t backend, size_t size) {
    return ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), size);
}

size_t ggml_backend_get_alignment(ggml_backend_t backend) {
    return ggml_backend_buft_get_alignment(ggml_backend_get_default_buffer_type(backend));
}

size_t ggml_backend_get_max_size(ggml_backend_t backend) {
    return ggml_backend_buft_get_max_size(ggml_backend_get_default_buffer_type(backend));
}

template <typename cb_get_buffer>
static void ggml_backend_tensor_buft_groups(size_t n_tensors, cb_get_buffer && get_buffer, std::vector<std::vector<size_t>> & groups) {
    std::unordered_map<ggml_backend_buffer_type_t, size_t> buft_idx;
    groups.clear();
    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t buf = get_buffer(i);
        auto it = buft_idx.find(buf->buft);
        if (it == buft_idx.end()) {
            buft_idx[buf->buft] = groups.size();
            groups.emplace_back();
        }
        groups[buft_idx[buf->buft]].push_back(i);
    }
}

static bool ggml_backend_tensor_batch_is_2d(
        const struct ggml_tensor * const * tensors,
        const size_t * offsets,
        const size_t * sizes,
        const size_t * data_offsets,
        size_t n_tensors,
        size_t * base_offset,
        size_t * size,
        size_t * stride_tensor,
        size_t * stride_data) {
    if (n_tensors <= 1) {
        return false;
    }

    const struct ggml_tensor * tensor = tensors[0];
    const size_t size0 = sizes[0];

    if (size0 == 0 || offsets[1] < offsets[0] || data_offsets[1] < data_offsets[0]) {
        return false;
    }

    const size_t stride_tensor0 = offsets[1] - offsets[0];
    const size_t stride_data0   = data_offsets[1] - data_offsets[0];

    for (size_t i = 1; i < n_tensors; i++) {
        if (tensors[i] != tensor || sizes[i] != size0) {
            return false;
        }
        if (offsets[i] != offsets[0] + i*stride_tensor0 || data_offsets[i] != data_offsets[0] + i*stride_data0) {
            return false;
        }
    }

    *base_offset   = offsets[0];
    *size          = size0;
    *stride_tensor = stride_tensor0;
    *stride_data   = stride_data0;

    return true;
}

void ggml_backend_tensor_set_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    if (backend->iface.set_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_set(tensor, data, offset, size);
    } else {
        backend->iface.set_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_get_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    if (backend->iface.get_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(tensor, data, offset, size);
    } else {
        backend->iface.get_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_set_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (n_copies <= 1 || backend->iface.set_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set_async(backend, tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");
    backend->iface.set_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (n_copies <= 1 || backend->iface.get_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get_async(backend, tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");
    backend->iface.get_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_set(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    buf->iface.set_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_get(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    buf->iface.get_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_set_2d(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (n_copies <= 1 || buf->iface.set_tensor_2d == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set(tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    buf->iface.set_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (n_copies <= 1 || buf->iface.get_tensor_2d == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get(tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    buf->iface.get_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_set_n(struct ggml_tensor * const * tensors, const void * data,
        const size_t * offsets, const size_t * sizes, const size_t * data_offsets, size_t n_tensors) {
    if (n_tensors == 0) {
        return;
    }

    std::vector<const void *> data_ptrs(n_tensors);
    for (size_t i = 0; i < n_tensors; i++) {
        data_ptrs[i] = (const char *) data + data_offsets[i];
    }

    ggml_backend_buffer_t buf = NULL;
    bool same_buft = true;

    for (size_t i = 0; i < n_tensors; i++) {
        GGML_ASSERT(tensors[i] != NULL);
        ggml_backend_buffer_t tensor_buf = tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        GGML_ASSERT(tensor_buf != NULL && "tensor buffer not set");
        GGML_ASSERT(tensors[i]->data != NULL && "tensor not allocated");
        GGML_ASSERT(offsets[i] + sizes[i] <= ggml_nbytes(tensors[i]) && "tensor write out of bounds");

        if (buf == NULL) {
            buf = tensor_buf;
        } else if (buf->buft != tensor_buf->buft) {
            same_buft = false;
        }
    }

    if (same_buft && buf->iface.set_tensor_n != NULL) {
        buf->iface.set_tensor_n(buf, tensors, data_ptrs.data(), offsets, sizes, n_tensors);
        return;
    }

    if (!same_buft) {
        std::vector<std::vector<size_t>> groups;
        ggml_backend_tensor_buft_groups(n_tensors, [&](size_t i) {
            return tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        }, groups);

        for (size_t g = 0; g < groups.size(); g++) {
            std::vector<ggml_tensor *> g_tensors;
            std::vector<size_t> g_offsets;
            std::vector<size_t> g_sizes;
            std::vector<size_t> g_data_offsets;
            g_tensors.reserve(groups[g].size());
            g_offsets.reserve(groups[g].size());
            g_sizes.reserve(groups[g].size());
            g_data_offsets.reserve(groups[g].size());

            for (size_t i : groups[g]) {
                g_tensors.push_back(tensors[i]);
                g_offsets.push_back(offsets[i]);
                g_sizes.push_back(sizes[i]);
                g_data_offsets.push_back(data_offsets[i]);
            }

            ggml_backend_tensor_set_n(g_tensors.data(), data, g_offsets.data(), g_sizes.data(), g_data_offsets.data(), g_tensors.size());
        }
        return;
    }

    size_t base_offset = 0, size = 0, stride_tensor = 0, stride_data = 0;
    if (ggml_backend_tensor_batch_is_2d(tensors, offsets, sizes, data_offsets, n_tensors,
                &base_offset, &size, &stride_tensor, &stride_data)) {
        ggml_backend_tensor_set_2d(tensors[0], data_ptrs[0], base_offset, size,
                n_tensors, stride_tensor, stride_data);
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_tensor_set(tensors[i], data_ptrs[i], offsets[i], sizes[i]);
    }
}

void ggml_backend_tensor_get_n(const struct ggml_tensor * const * tensors, void * data,
        const size_t * offsets, const size_t * sizes, const size_t * data_offsets, size_t n_tensors) {
    if (n_tensors == 0) {
        return;
    }

    std::vector<void *> data_ptrs(n_tensors);
    for (size_t i = 0; i < n_tensors; i++) {
        data_ptrs[i] = (char *) data + data_offsets[i];
    }

    ggml_backend_buffer_t buf = NULL;
    bool same_buft = true;

    for (size_t i = 0; i < n_tensors; i++) {
        GGML_ASSERT(tensors[i] != NULL);
        ggml_backend_buffer_t tensor_buf = tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        GGML_ASSERT(tensor_buf != NULL && "tensor buffer not set");
        GGML_ASSERT(tensors[i]->data != NULL && "tensor not allocated");
        GGML_ASSERT(offsets[i] + sizes[i] <= ggml_nbytes(tensors[i]) && "tensor read out of bounds");

        if (buf == NULL) {
            buf = tensor_buf;
        } else if (buf->buft != tensor_buf->buft) {
            same_buft = false;
        }
    }

    if (same_buft && buf->iface.get_tensor_n != NULL) {
        buf->iface.get_tensor_n(buf, tensors, data_ptrs.data(), offsets, sizes, n_tensors);
        return;
    }

    if (!same_buft) {
        std::vector<std::vector<size_t>> groups;
        ggml_backend_tensor_buft_groups(n_tensors, [&](size_t i) {
            return tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        }, groups);

        for (size_t g = 0; g < groups.size(); g++) {
            std::vector<const ggml_tensor *> g_tensors;
            std::vector<size_t> g_offsets;
            std::vector<size_t> g_sizes;
            std::vector<size_t> g_data_offsets;
            g_tensors.reserve(groups[g].size());
            g_offsets.reserve(groups[g].size());
            g_sizes.reserve(groups[g].size());
            g_data_offsets.reserve(groups[g].size());

            for (size_t i : groups[g]) {
                g_tensors.push_back(tensors[i]);
                g_offsets.push_back(offsets[i]);
                g_sizes.push_back(sizes[i]);
                g_data_offsets.push_back(data_offsets[i]);
            }

            ggml_backend_tensor_get_n(g_tensors.data(), data, g_offsets.data(), g_sizes.data(), g_data_offsets.data(), g_tensors.size());
        }
        return;
    }

    size_t base_offset = 0, size = 0, stride_tensor = 0, stride_data = 0;
    if (ggml_backend_tensor_batch_is_2d(tensors, offsets, sizes, data_offsets, n_tensors,
                &base_offset, &size, &stride_tensor, &stride_data)) {
        ggml_backend_tensor_get_2d(tensors[0], data_ptrs[0], base_offset, size,
                n_tensors, stride_tensor, stride_data);
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_tensor_get(tensors[i], data_ptrs[i], offsets[i], sizes[i]);
    }
}

void ggml_backend_tensor_memset(struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    if (size == 0) {
        return;
    }

    GGML_ASSERT(buf != NULL && "tensor buffer not set");
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    if (buf->iface.memset_tensor == NULL) {
        GGML_ASSERT(buf->iface.set_tensor != NULL && "memset not implemented by backend buffer");

        // fallback: write the value in chunks with set_tensor
        const std::vector<uint8_t> chunk(std::min(size, (size_t) 1024*1024), value);
        for (size_t chunk_offset = 0; chunk_offset < size; chunk_offset += chunk.size()) {
            ggml_backend_tensor_set(tensor, chunk.data(), offset + chunk_offset, std::min(size - chunk_offset, chunk.size()));
        }
        return;
    }

    buf->iface.memset_tensor(buf, tensor, value, offset, size);
}

void ggml_backend_synchronize(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    if (backend->iface.synchronize == NULL) {
        return;
    }

    backend->iface.synchronize(backend);
}

ggml_backend_graph_plan_t ggml_backend_graph_plan_create(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_create != NULL);

    return backend->iface.graph_plan_create(backend, cgraph);
}

void ggml_backend_graph_plan_free(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_free != NULL);

    backend->iface.graph_plan_free(backend, plan);
}

enum ggml_status ggml_backend_graph_plan_compute(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_compute != NULL);

    return backend->iface.graph_plan_compute(backend, plan);
}

enum ggml_status ggml_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    enum ggml_status err = ggml_backend_graph_compute_async(backend, cgraph);
    ggml_backend_synchronize(backend);
    return err;
}

enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    return backend->iface.graph_compute(backend, cgraph);
}

bool ggml_backend_supports_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_op(backend->device, op);
}

bool ggml_backend_supports_buft(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_buft(backend->device, buft);
}

bool ggml_backend_offload_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_offload_op(backend->device, op);
}

ggml_backend_dev_t ggml_backend_get_device(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return backend->device;
}

// backend copy

void ggml_backend_tensor_copy(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    if (ggml_backend_buffer_is_host(src->buffer)) {
        ggml_backend_tensor_set(dst, src->data, 0, ggml_nbytes(src));
    } else if (ggml_backend_buffer_is_host(dst->buffer)) {
        ggml_backend_tensor_get(src, dst->data, 0, ggml_nbytes(src));
    } else if (!ggml_backend_buffer_copy_tensor(src, dst)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: warning: slow copy from %s to %s\n", __func__, ggml_backend_buffer_name(src->buffer), ggml_backend_buffer_name(dst->buffer));
#endif // NDEBUG
        size_t nbytes = ggml_nbytes(src);
        void * data = malloc(nbytes);
        ggml_backend_tensor_get(src, data, 0, nbytes);
        ggml_backend_tensor_set(dst, data, 0, nbytes);
        free(data);
    }
}

void ggml_backend_tensor_copy_n(const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    if (n_tensors == 0) {
        return;
    }

    for (size_t i = 0; i < n_tensors; ++i) {
        GGML_ASSERT(ggml_are_same_layout(srcs[i], dsts[i]) && "cannot copy tensors with different layouts");
    }

    ggml_backend_buffer_t buf = dsts[0]->view_src ? dsts[0]->view_src->buffer : dsts[0]->buffer;
    bool same_buft = true;
    for (size_t i = 0; i < n_tensors; ++i) {
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        if (dst_buf->buft != buf->buft) {
            same_buft = false;
            break;
        }
    }

    // if cpy_tensor_n returns false, it must not have performed any copies
    if (same_buft && buf->iface.cpy_tensor_n != NULL) {
        if (buf->iface.cpy_tensor_n(buf, srcs, dsts, n_tensors)) {
            return;
        }
    }

    if (!same_buft) {
        std::vector<std::vector<size_t>> groups;
        ggml_backend_tensor_buft_groups(n_tensors, [&](size_t i) {
            return dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        }, groups);

        for (size_t g = 0; g < groups.size(); g++) {
            std::vector<const ggml_tensor *> g_srcs;
            std::vector<ggml_tensor *> g_dsts;
            g_srcs.reserve(groups[g].size());
            g_dsts.reserve(groups[g].size());

            for (size_t i : groups[g]) {
                g_srcs.push_back(srcs[i]);
                g_dsts.push_back(dsts[i]);
            }

            ggml_backend_tensor_copy_n(g_srcs.data(), g_dsts.data(), g_srcs.size());
        }
        return;
    }

    for (size_t i = 0; i < n_tensors; ++i) {
        ggml_backend_tensor_copy(srcs[i], dsts[i]);
    }
}

void ggml_backend_tensor_copy_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    GGML_ASSERT(backend_dst);
    if (backend_dst->iface.cpy_tensor_async != NULL) {
        if (backend_dst->iface.cpy_tensor_async(backend_src, backend_dst, src, dst)) {
            return;
        }
    }

    // an async copy would normally happen after all the queued operations on both backends are completed
    // to simulate the same behavior, we need to synchronize both backends first, and do a blocking copy
    ggml_backend_synchronize(backend_src);
    ggml_backend_synchronize(backend_dst);
    ggml_backend_tensor_copy(src, dst);
}

// events

ggml_backend_event_t ggml_backend_event_new(ggml_backend_dev_t device) {
    // null device is allowed for the transition period to the device interface
    if (device == NULL || device->iface.event_new == NULL) {
        return NULL;
    }
    return device->iface.event_new(device);
}

void ggml_backend_event_free(ggml_backend_event_t event) {
    if (event == NULL) {
        return;
    }
    event->device->iface.event_free(event->device, event);
}

void ggml_backend_event_record(ggml_backend_event_t event, ggml_backend_t backend) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_record != NULL);

    backend->iface.event_record(backend, event);
}

void ggml_backend_event_synchronize(ggml_backend_event_t event) {
    GGML_ASSERT(event);
    GGML_ASSERT(event->device->iface.event_synchronize);

    event->device->iface.event_synchronize(event->device, event);
}

void ggml_backend_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_wait != NULL);

    backend->iface.event_wait(backend, event);
}

static void ggml_backend_graph_optimize(ggml_backend_t backend, struct ggml_cgraph * cgraph, struct ggml_backend_graph_optimize_params * params) {
    GGML_ASSERT(backend);
    if (backend->iface.graph_optimize != NULL) {
        backend->iface.graph_optimize(backend, cgraph, params);
    }
}

// Backend device

const char * ggml_backend_dev_name(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_name(device);
}

const char * ggml_backend_dev_description(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_description(device);
}

void ggml_backend_dev_memory(ggml_backend_dev_t device, size_t * free, size_t * total) {
    GGML_ASSERT(device);
    device->iface.get_memory(device, free, total);
}

enum ggml_backend_dev_type ggml_backend_dev_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_type(device);
}

void ggml_backend_dev_get_props(ggml_backend_dev_t device, struct ggml_backend_dev_props * props) {
    GGML_ASSERT(device);
    memset(props, 0, sizeof(*props));
    device->iface.get_props(device, props);
}

ggml_backend_reg_t ggml_backend_dev_backend_reg(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->reg;
}

ggml_backend_t ggml_backend_dev_init(ggml_backend_dev_t device, const char * params) {
    GGML_ASSERT(device);
    return device->iface.init_backend(device, params);
}

ggml_backend_buffer_type_t ggml_backend_dev_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_buffer_type(device);
}

ggml_backend_buffer_type_t ggml_backend_dev_host_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    if (device->iface.get_host_buffer_type == NULL) {
        return NULL;
    }

    return device->iface.get_host_buffer_type(device);
}

ggml_backend_buffer_t ggml_backend_dev_buffer_from_host_ptr(ggml_backend_dev_t device, void * ptr, size_t size, size_t max_tensor_size) {
    GGML_ASSERT(device);
    return device->iface.buffer_from_host_ptr(device, ptr, size, max_tensor_size);
}

bool ggml_backend_dev_supports_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    return device->iface.supports_op(device, op);
}

bool ggml_backend_dev_supports_buft(ggml_backend_dev_t device, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(device);
    return device->iface.supports_buft(device, buft);
}

bool ggml_backend_dev_offload_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    if (device->iface.offload_op != NULL) {
        return device->iface.offload_op(device, op);
    }

    return false;
}

// Backend (reg)

const char * ggml_backend_reg_name(ggml_backend_reg_t reg) {
    GGML_ASSERT(reg);
    return reg->iface.get_name(reg);
}

size_t ggml_backend_reg_dev_count(ggml_backend_reg_t reg) {
    GGML_ASSERT(reg);
    return reg->iface.get_device_count(reg);
}

ggml_backend_dev_t ggml_backend_reg_dev_get(ggml_backend_reg_t reg, size_t index) {
    GGML_ASSERT(reg);
    return reg->iface.get_device(reg, index);
}

void * ggml_backend_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_ASSERT(reg);
    if (!reg->iface.get_proc_address) {
        return NULL;
    }
    return reg->iface.get_proc_address(reg, name);
}

// multi-buffer buffer

struct ggml_backend_multi_buffer_context {
    ggml_backend_buffer_t * buffers;
    size_t n_buffers;
};

static void ggml_backend_multi_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_free(ctx->buffers[i]);
    }

    free(ctx->buffers);
    free(ctx);
}

static void ggml_backend_multi_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_clear(ctx->buffers[i], value);
    }
}

static const struct ggml_backend_buffer_i ggml_backend_multi_buffer_i = {
    /* .free_buffer     = */ ggml_backend_multi_buffer_free_buffer,
    /* .get_base        = */ NULL,
    /* .init_tensor     = */ NULL,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ NULL,
    /* .get_tensor      = */ NULL,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_multi_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

ggml_backend_buffer_t ggml_backend_multi_buffer_alloc_buffer(ggml_backend_buffer_t * buffers, size_t n_buffers) {
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) malloc(sizeof(struct ggml_backend_multi_buffer_context));
    ctx->n_buffers = n_buffers;
    ctx->buffers = (ggml_backend_buffer_t *) malloc(n_buffers * sizeof(ggml_backend_buffer_t));

    GGML_ASSERT(ctx->buffers != NULL);

    size_t total_size = 0;
    for (size_t i = 0; i < n_buffers; i++) {
        ctx->buffers[i] = buffers[i];
        total_size += ggml_backend_buffer_get_size(buffers[i]);
    }

    return ggml_backend_buffer_init(buffers[0]->buft, ggml_backend_multi_buffer_i, ctx, total_size);
}

bool ggml_backend_buffer_is_multi_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->iface.free_buffer == ggml_backend_multi_buffer_free_buffer;
}

void ggml_backend_multi_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    GGML_ASSERT(ggml_backend_buffer_is_multi_buffer(buffer));
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_set_usage(ctx->buffers[i], usage);
    }
}

// creates a copy of the tensor with the same memory layout
static struct ggml_tensor * ggml_dup_tensor_layout(struct ggml_context * ctx, const struct ggml_tensor * tensor) {
    struct ggml_tensor * dup = ggml_dup_tensor(ctx, tensor);
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        dup->nb[i] = tensor->nb[i];
    }
    return dup;
}

static bool ggml_is_view_op(enum ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

// Coalesce multi-view residual staging: HC post creates hc*hc stream views of the
// same residual parent; without this each view is a separate cross-device copy.
// GGML_SCHED_VIEW_COALESCE=0 disables. Optional GGML_SCHED_VIEW_COALESCE_MAX (bytes)
// caps parent size (default 4 MiB) so huge weight views never expand.
static bool ggml_sched_view_coalesce_enabled(void) {
    static const int on = []() {
        const char * e = getenv("GGML_SCHED_VIEW_COALESCE");
        if (e == nullptr || e[0] == '\0') {
            return 1; // default ON
        }
        return strcmp(e, "0") != 0 ? 1 : 0;
    }();
    return on != 0;
}

static size_t ggml_sched_view_coalesce_max_bytes(void) {
    static const size_t max_b = []() -> size_t {
        const char * e = getenv("GGML_SCHED_VIEW_COALESCE_MAX");
        if (e == nullptr || e[0] == '\0') {
            return (size_t) 4 * 1024 * 1024;
        }
        return (size_t) strtoull(e, nullptr, 10);
    }();
    return max_b;
}

// ---- WP scheduler knobs (all default OFF = upstream behaviour) --------------
//
// Cached once: these are read from the per-split hot loop in
// ggml_backend_sched_compute_splits(), which runs for every split of every
// token, so a getenv() per call would itself be the cost being measured.

// WP_SCHED_COPY_DEBUG=1 re-enables the "token_embd" split-input copy tracing in
// ggml_backend_sched_compute_splits(). Default OFF. When it was unconditional
// the predicate cost a strstr() over every split input of every split of every
// token, and a match additionally forced a full ggml_backend_synchronize() plus
// two device reads and three fprintf()s -- a hard GPU stall per token. Purely
// diagnostic: it only reads and prints, so gating it cannot change any result.
static bool wp_sched_copy_debug_enabled(void) {
    static const int on = []() {
        const char * e = getenv("WP_SCHED_COPY_DEBUG");
        return (e != nullptr && e[0] != '\0' && strcmp(e, "0") != 0) ? 1 : 0;
    }();
    return on != 0;
}

// GGML_SCHED_CPU_SPLIT_EVENT_SYNC=1: a CPU split whose input was produced on a GPU waits on that
// producing split's completion event instead of a full synchronize of the source backend. Default OFF.
static bool wp_sched_cpu_split_event_sync_enabled(void) {
    static const bool on = []() {
        const char * e = getenv("GGML_SCHED_CPU_SPLIT_EVENT_SYNC");
        return e != nullptr && e[0] != '\0' && strcmp(e, "0") != 0;
    }();
    return on;
}

// WP_SCHED_MERGE_WEIGHT_CUT=1 suppresses the "a weight src lives on another,
// incompatible backend -> start a new split" heuristic in pass 5. That rule
// exists only so ggml-alloc can reuse the memory of previously offloaded
// weights; it cuts a split WITHOUT a backend change, so every time it fires it
// adds one split to every token. Suppressing it merges those neighbours back
// together: identical nodes, identical order, identical backends -- only the
// grouping and hence the weight-staging buffer reuse changes. Default OFF
// because the trade is more staging memory for fewer splits.
static bool wp_sched_merge_weight_cut_enabled(void) {
    static const int on = []() {
        const char * e = getenv("WP_SCHED_MERGE_WEIGHT_CUT");
        return (e != nullptr && e[0] != '\0' && strcmp(e, "0") != 0) ? 1 : 0;
    }();
    return on != 0;
}

// WP_SCHED_SPLIT_DUMP=1 prints the split table once per ggml_backend_sched_split_graph()
// call: one line per split with backend, node range, input count and the op/name
// of its first and last node. This is how you read the ACTUAL per-MoE-layer
// backend-transition pattern (GPU -> CPU issue -> GPU shexp -> CPU wait -> GPU)
// off a live decode instead of inferring it. Default OFF, and split_graph only
// runs on a graph rebuild, so this is not a per-token cost even when on.
// WP_SCHED_EARLY_START=1 (default off): pass 5 cuts a GPU split right before the first node that needs an input
// copied from ANOTHER GPU, when >= 3 input-free nodes precede it. The leading part then has no cross-GPU input to
// wait for, so it runs on its stream while the other GPU is still producing (e.g. the 9070's shared expert while the
// R9700 computes the routed experts); only the trailing part waits for the copy. Same nodes, same order: no math change.
static bool wp_sched_early_start_enabled(void) {
    static const int on = []() {
        const char * e = getenv("WP_SCHED_EARLY_START");
        return (e != nullptr && e[0] == '1') ? 1 : 0;
    }();
    return on != 0;
}

static bool wp_sched_split_dump_enabled(void) {
    static const int on = []() {
        const char * e = getenv("WP_SCHED_SPLIT_DUMP");
        return (e != nullptr && e[0] != '\0' && strcmp(e, "0") != 0) ? 1 : 0;
    }();
    return on != 0;
}

// WP_SPLIT_STATS=1 measures scheduler work for a complete split compute. The
// disabled path only checks this cached flag. WP_SPLIT_STATS_EVERY controls
// the print period in forwards (default 256, 0 disables periodic prints).
static bool wp_sched_split_stats_enabled(void) {
    static const int on = []() {
        const char * e = getenv("WP_SPLIT_STATS");
        return (e != nullptr && e[0] != '\0' && strcmp(e, "0") != 0) ? 1 : 0;
    }();
    return on != 0;
}

// WP_SCHED_PINNED_D2H=0 restores the generic blocking GPU-to-host copy for
// scheduler inputs. Default ON uses the producer compute stream when the CPU
// input copy is allocated in that GPU's pinned host buffer.
static bool wp_sched_pinned_d2h_enabled(void) {
    static const int on = []() {
        const char * e = getenv("WP_SCHED_PINNED_D2H");
        return (e == nullptr || e[0] == '\0' || strcmp(e, "0") != 0) ? 1 : 0;
    }();
    return on != 0;
}

// WP_DECODE_FEWER_SYNCS=1 (default OFF): remove redundant per-layer GPU<->host synchronizations in the decode
// split loop. Implies WP_SCHED_ASYNC_H2D=1 and WP_SKIP_REPLAY_DRAIN=1 (each still overridable by setting it
// explicitly), and defers the full-backend "input_cpy is free" sync of a GPU split until an input needs it
// (inputs taking the stream-ordered async H2D are enqueued behind everything already on the compute stream).
static bool wp_sched_fewer_syncs(void) {
    static const bool on = [] {
        const char * e = getenv("WP_DECODE_FEWER_SYNCS");
        return e != NULL && e[0] != '\0' && strcmp(e, "0") != 0;
    }();
    return on;
}

// WP_SCHED_ASYNC_H2D (default OFF, 1 enables): host-resident split outputs
// (CPU split -> next GPU split) go H2D with cudaMemcpyAsync on the consumer's
// stream from a pinned staging arena instead of the blocking set_tensor path.
static bool wp_sched_async_h2d_enabled(void) {
    static const int on = []() {
        const char * e = getenv("WP_SCHED_ASYNC_H2D");
        if (wp_sched_fewer_syncs() && (e == nullptr || e[0] == '\0')) {
            return 1;
        }
        return (e != nullptr && e[0] != '\0' && strcmp(e, "0") != 0) ? 1 : 0;
    }();
    return on != 0;
}

// WP_SCHED_XGPU_NO_DRAIN=1 (default OFF): a GPU split whose input comes from ANOTHER GPU skips the full host
// drain of its backend before the input copy. Only valid when the cross-device copy orders itself on the GPUs
// (GGML_HIP_P2P_INITIATOR=1: a push makes the source stream wait for the destination stream first; a pull runs on
// the destination stream after an event on the source stream). Host-resident and same-device inputs still drain.
static bool wp_sched_xgpu_no_drain(void) {
    static const bool on = [] {
        const char * e = getenv("WP_SCHED_XGPU_NO_DRAIN");
        return e != NULL && e[0] == '1' && e[1] == '\0';
    }();
    return on;
}
static uint64_t wp_sched_split_stats_every(void) {
    static const uint64_t every = []() {
        const char * e = getenv("WP_SPLIT_STATS_EVERY");
        if (e == nullptr) {
            return (uint64_t) 256;
        }
        const long v = atol(e);
        return v >= 0 ? (uint64_t) v : (uint64_t) 256;
    }();
    return every;
}

static uint64_t wp_sched_time_ns(void) {
    return (uint64_t) ggml_time_us() * 1000;
}

struct wp_sched_split_stats {
    uint64_t n_splits;
    uint64_t n_backend_switches;
    uint64_t n_sync_calls;
    uint64_t ns_sync_total;
    uint64_t n_event_waits;
    uint64_t ns_event_wait_total;
    uint64_t n_copy_tensors;
    uint64_t ns_copy_total;
    uint64_t n_copy_pinned_d2h;
    uint64_t ns_copy_pinned_d2h;
    uint64_t n_copy_pageable_d2h;
    uint64_t ns_copy_pageable_d2h;
    uint64_t n_syncs_elided;
    uint64_t n_copy_async_h2d;
    uint64_t n_graph_entries;
    uint64_t ns_graph_entry_total;
};

struct wp_sched_split_stats_totals {
    std::atomic<uint64_t> n_forwards{0};
    std::atomic<uint64_t> n_splits{0};
    std::atomic<uint64_t> n_backend_switches{0};
    std::atomic<uint64_t> n_sync_calls{0};
    std::atomic<uint64_t> ns_sync_total{0};
    std::atomic<uint64_t> n_event_waits{0};
    std::atomic<uint64_t> ns_event_wait_total{0};
    std::atomic<uint64_t> n_copy_tensors{0};
    std::atomic<uint64_t> ns_copy_total{0};
    std::atomic<uint64_t> n_copy_pinned_d2h{0};
    std::atomic<uint64_t> ns_copy_pinned_d2h{0};
    std::atomic<uint64_t> n_copy_pageable_d2h{0};
    std::atomic<uint64_t> ns_copy_pageable_d2h{0};
    std::atomic<uint64_t> n_syncs_elided{0};
    std::atomic<uint64_t> n_copy_async_h2d{0};
    std::atomic<uint64_t> n_graph_entries{0};
    std::atomic<uint64_t> ns_graph_entry_total{0};
};

static wp_sched_split_stats_totals g_wp_sched_split_stats;

static void wp_sched_split_stats_print(void) {
    const uint64_t n_forwards = g_wp_sched_split_stats.n_forwards.load(std::memory_order_relaxed);
    const uint64_t n_splits = g_wp_sched_split_stats.n_splits.load(std::memory_order_relaxed);
    const uint64_t n_backend_switches = g_wp_sched_split_stats.n_backend_switches.load(std::memory_order_relaxed);
    const uint64_t n_sync_calls = g_wp_sched_split_stats.n_sync_calls.load(std::memory_order_relaxed);
    const uint64_t ns_sync_total = g_wp_sched_split_stats.ns_sync_total.load(std::memory_order_relaxed);
    const uint64_t n_event_waits = g_wp_sched_split_stats.n_event_waits.load(std::memory_order_relaxed);
    const uint64_t ns_event_wait_total = g_wp_sched_split_stats.ns_event_wait_total.load(std::memory_order_relaxed);
    const uint64_t n_copy_tensors = g_wp_sched_split_stats.n_copy_tensors.load(std::memory_order_relaxed);
    const uint64_t ns_copy_total = g_wp_sched_split_stats.ns_copy_total.load(std::memory_order_relaxed);
    const uint64_t n_copy_pinned_d2h = g_wp_sched_split_stats.n_copy_pinned_d2h.load(std::memory_order_relaxed);
    const uint64_t ns_copy_pinned_d2h = g_wp_sched_split_stats.ns_copy_pinned_d2h.load(std::memory_order_relaxed);
    const uint64_t n_copy_pageable_d2h = g_wp_sched_split_stats.n_copy_pageable_d2h.load(std::memory_order_relaxed);
    const uint64_t ns_copy_pageable_d2h = g_wp_sched_split_stats.ns_copy_pageable_d2h.load(std::memory_order_relaxed);
    const uint64_t n_syncs_elided = g_wp_sched_split_stats.n_syncs_elided.load(std::memory_order_relaxed);
    const uint64_t n_graph_entries = g_wp_sched_split_stats.n_graph_entries.load(std::memory_order_relaxed);
    const uint64_t ns_graph_entry_total = g_wp_sched_split_stats.ns_graph_entry_total.load(std::memory_order_relaxed);

    static std::atomic<uint64_t> last_n_forwards{0};
    static std::atomic<uint64_t> last_n_splits{0};
    static std::atomic<uint64_t> last_n_backend_switches{0};
    static std::atomic<uint64_t> last_n_sync_calls{0};
    static std::atomic<uint64_t> last_ns_sync_total{0};
    static std::atomic<uint64_t> last_n_event_waits{0};
    static std::atomic<uint64_t> last_ns_event_wait_total{0};
    static std::atomic<uint64_t> last_n_copy_tensors{0};
    static std::atomic<uint64_t> last_ns_copy_total{0};
    static std::atomic<uint64_t> last_n_copy_pinned_d2h{0};
    static std::atomic<uint64_t> last_ns_copy_pinned_d2h{0};
    static std::atomic<uint64_t> last_n_copy_pageable_d2h{0};
    static std::atomic<uint64_t> last_ns_copy_pageable_d2h{0};
    static std::atomic<uint64_t> last_n_syncs_elided{0};
    static std::atomic<uint64_t> last_n_graph_entries{0};
    static std::atomic<uint64_t> last_ns_graph_entry_total{0};

    const uint64_t interval_n_forwards = n_forwards - last_n_forwards.exchange(n_forwards, std::memory_order_relaxed);
    const uint64_t interval_n_splits = n_splits - last_n_splits.exchange(n_splits, std::memory_order_relaxed);
    const uint64_t interval_n_backend_switches = n_backend_switches - last_n_backend_switches.exchange(n_backend_switches, std::memory_order_relaxed);
    const uint64_t interval_n_sync_calls = n_sync_calls - last_n_sync_calls.exchange(n_sync_calls, std::memory_order_relaxed);
    const uint64_t interval_ns_sync_total = ns_sync_total - last_ns_sync_total.exchange(ns_sync_total, std::memory_order_relaxed);
    const uint64_t interval_n_event_waits = n_event_waits - last_n_event_waits.exchange(n_event_waits, std::memory_order_relaxed);
    const uint64_t interval_ns_event_wait_total = ns_event_wait_total - last_ns_event_wait_total.exchange(ns_event_wait_total, std::memory_order_relaxed);
    const uint64_t interval_n_copy_tensors = n_copy_tensors - last_n_copy_tensors.exchange(n_copy_tensors, std::memory_order_relaxed);
    const uint64_t interval_ns_copy_total = ns_copy_total - last_ns_copy_total.exchange(ns_copy_total, std::memory_order_relaxed);
    const uint64_t interval_n_copy_pinned_d2h = n_copy_pinned_d2h - last_n_copy_pinned_d2h.exchange(n_copy_pinned_d2h, std::memory_order_relaxed);
    const uint64_t interval_ns_copy_pinned_d2h = ns_copy_pinned_d2h - last_ns_copy_pinned_d2h.exchange(ns_copy_pinned_d2h, std::memory_order_relaxed);
    const uint64_t interval_n_copy_pageable_d2h = n_copy_pageable_d2h - last_n_copy_pageable_d2h.exchange(n_copy_pageable_d2h, std::memory_order_relaxed);
    const uint64_t interval_ns_copy_pageable_d2h = ns_copy_pageable_d2h - last_ns_copy_pageable_d2h.exchange(ns_copy_pageable_d2h, std::memory_order_relaxed);
    const uint64_t interval_n_syncs_elided = n_syncs_elided - last_n_syncs_elided.exchange(n_syncs_elided, std::memory_order_relaxed);
    const uint64_t interval_n_graph_entries = n_graph_entries - last_n_graph_entries.exchange(n_graph_entries, std::memory_order_relaxed);
    const uint64_t interval_ns_graph_entry_total = ns_graph_entry_total - last_ns_graph_entry_total.exchange(ns_graph_entry_total, std::memory_order_relaxed);

    fprintf(stderr, "wp split-stats: forwards=%llu splits=%llu switches=%llu sync_calls=%llu ns_sync_total=%llu "
            "event_waits=%llu ns_event_wait_total=%llu copy_tensors=%llu ns_copy_total=%llu "
            "copy_pinned_d2h=%llu ns_copy_pinned_d2h=%llu copy_pageable_d2h=%llu ns_copy_pageable_d2h=%llu syncs_elided=%llu "
            "async_h2d=%llu graph_entries=%llu ns_graph_entry_total=%llu interval(forwards=%llu splits=%llu switches=%llu "
            "sync_calls=%llu ns_sync_total=%llu event_waits=%llu ns_event_wait_total=%llu "
            "copy_tensors=%llu ns_copy_total=%llu copy_pinned_d2h=%llu ns_copy_pinned_d2h=%llu "
            "copy_pageable_d2h=%llu ns_copy_pageable_d2h=%llu syncs_elided=%llu graph_entries=%llu ns_graph_entry_total=%llu)\n",
            (unsigned long long) n_forwards, (unsigned long long) n_splits,
            (unsigned long long) n_backend_switches, (unsigned long long) n_sync_calls,
            (unsigned long long) ns_sync_total, (unsigned long long) n_event_waits,
            (unsigned long long) ns_event_wait_total, (unsigned long long) n_copy_tensors,
            (unsigned long long) ns_copy_total, (unsigned long long) n_copy_pinned_d2h,
            (unsigned long long) ns_copy_pinned_d2h, (unsigned long long) n_copy_pageable_d2h,
            (unsigned long long) ns_copy_pageable_d2h, (unsigned long long) n_syncs_elided,
            (unsigned long long) g_wp_sched_split_stats.n_copy_async_h2d.load(std::memory_order_relaxed),
            (unsigned long long) n_graph_entries,
            (unsigned long long) ns_graph_entry_total,
            (unsigned long long) interval_n_forwards, (unsigned long long) interval_n_splits,
            (unsigned long long) interval_n_backend_switches, (unsigned long long) interval_n_sync_calls,
            (unsigned long long) interval_ns_sync_total, (unsigned long long) interval_n_event_waits,
            (unsigned long long) interval_ns_event_wait_total, (unsigned long long) interval_n_copy_tensors,
            (unsigned long long) interval_ns_copy_total, (unsigned long long) interval_n_copy_pinned_d2h,
            (unsigned long long) interval_ns_copy_pinned_d2h, (unsigned long long) interval_n_copy_pageable_d2h,
            (unsigned long long) interval_ns_copy_pageable_d2h, (unsigned long long) interval_n_syncs_elided,
            (unsigned long long) interval_n_graph_entries,
            (unsigned long long) interval_ns_graph_entry_total);
}

static void wp_sched_split_stats_add(const wp_sched_split_stats & stats) {
    g_wp_sched_split_stats.n_splits.fetch_add(stats.n_splits, std::memory_order_relaxed);
    g_wp_sched_split_stats.n_backend_switches.fetch_add(stats.n_backend_switches, std::memory_order_relaxed);
    g_wp_sched_split_stats.n_sync_calls.fetch_add(stats.n_sync_calls, std::memory_order_relaxed);
    g_wp_sched_split_stats.ns_sync_total.fetch_add(stats.ns_sync_total, std::memory_order_relaxed);
    g_wp_sched_split_stats.n_event_waits.fetch_add(stats.n_event_waits, std::memory_order_relaxed);
    g_wp_sched_split_stats.ns_event_wait_total.fetch_add(stats.ns_event_wait_total, std::memory_order_relaxed);
    g_wp_sched_split_stats.n_copy_tensors.fetch_add(stats.n_copy_tensors, std::memory_order_relaxed);
    g_wp_sched_split_stats.ns_copy_total.fetch_add(stats.ns_copy_total, std::memory_order_relaxed);
    g_wp_sched_split_stats.n_copy_pinned_d2h.fetch_add(stats.n_copy_pinned_d2h, std::memory_order_relaxed);
    g_wp_sched_split_stats.ns_copy_pinned_d2h.fetch_add(stats.ns_copy_pinned_d2h, std::memory_order_relaxed);
    g_wp_sched_split_stats.n_copy_pageable_d2h.fetch_add(stats.n_copy_pageable_d2h, std::memory_order_relaxed);
    g_wp_sched_split_stats.ns_copy_pageable_d2h.fetch_add(stats.ns_copy_pageable_d2h, std::memory_order_relaxed);
    g_wp_sched_split_stats.n_syncs_elided.fetch_add(stats.n_syncs_elided, std::memory_order_relaxed);
    g_wp_sched_split_stats.n_copy_async_h2d.fetch_add(stats.n_copy_async_h2d, std::memory_order_relaxed);
    g_wp_sched_split_stats.n_graph_entries.fetch_add(stats.n_graph_entries, std::memory_order_relaxed);
    g_wp_sched_split_stats.ns_graph_entry_total.fetch_add(stats.ns_graph_entry_total, std::memory_order_relaxed);

    const uint64_t every = wp_sched_split_stats_every();
    const uint64_t n_forwards = g_wp_sched_split_stats.n_forwards.fetch_add(1, std::memory_order_relaxed) + 1;
    if (every != 0 && n_forwards % every == 0) {
        wp_sched_split_stats_print();
    }
}

static bool wp_sched_copy_uses_pinned_host(
        ggml_backend_t producer,
        const struct ggml_tensor * src,
        const struct ggml_tensor * dst) {
    if (ggml_backend_dev_type(ggml_backend_get_device(producer)) != GGML_BACKEND_DEVICE_TYPE_GPU) {
        return false;
    }

    ggml_backend_buffer_t src_buffer = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t dst_buffer = dst->view_src ? dst->view_src->buffer : dst->buffer;
    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(producer));

    return src_buffer != NULL && dst_buffer != NULL && host_buft != NULL &&
           ggml_backend_supports_buft(producer, ggml_backend_buffer_get_type(src_buffer)) &&
           ggml_backend_buffer_get_type(dst_buffer) == host_buft;
}

static bool wp_sched_copy_to_pinned_host_async(
        ggml_backend_t producer,
        const struct ggml_tensor * src,
        const struct ggml_tensor * dst) {
    return wp_sched_pinned_d2h_enabled() && producer->iface.get_tensor_async != NULL &&
           wp_sched_copy_uses_pinned_host(producer, src, dst);
}

// WP_SCHED_SINGLE_D2H_SYNC (default ON, 0 disables): queue every pinned D2H
// input copy of a split asynchronously and do ONE compute-stream sync per
// producer backend before the CPU consumer split runs, instead of one
// cudaStreamSynchronize per input (router x/ids/weights each paid a full host
// round trip, ~3 per MoE layer).
static bool wp_sched_single_d2h_sync_enabled(void) {
    static const int on = []() {
        const char * e = getenv("WP_SCHED_SINGLE_D2H_SYNC");
        return (e == nullptr || e[0] == '\0' || strcmp(e, "0") != 0) ? 1 : 0;
    }();
    return on != 0;
}

// Root parent + absolute byte offset for a (possibly multi-level) view.
static const struct ggml_tensor * ggml_sched_view_root(const struct ggml_tensor * t, size_t * abs_offs) {
    size_t offs = 0;
    while (t && t->view_src) {
        offs += t->view_offs;
        t = t->view_src;
    }
    if (abs_offs) {
        *abs_offs = offs;
    }
    return t;
}

// scheduler

#ifndef GGML_SCHED_MAX_BACKENDS
#define GGML_SCHED_MAX_BACKENDS 16
#endif

#ifndef GGML_SCHED_MAX_SPLIT_INPUTS
#define GGML_SCHED_MAX_SPLIT_INPUTS 30
#endif

#ifndef GGML_SCHED_MAX_COPIES
#define GGML_SCHED_MAX_COPIES 4
#endif

struct ggml_backend_sched_split {
    int backend_id;
    int i_start;
    int i_end;
    struct ggml_tensor ** inputs;
    int n_inputs;
    int inputs_capacity;
    // graph view of this split
    struct ggml_cgraph graph;
};

static bool wp_sched_hip_graphs_env(void) {
    static const bool v = [] {
        const char * e = getenv("WP_HIP_GRAPHS");
        return e != NULL && strcmp(e, "1") == 0;
    }();
    return v;
}

static bool wp_sched_split_starts_with_wait_add(const struct ggml_backend_sched_split * split) {
    for (int i = 0; i < split->graph.n_nodes; ++i) {
        const struct ggml_tensor * node = split->graph.nodes[i];
        if (node == NULL || ggml_is_view_op(node->op)) {
            continue;
        }
        return node->op == GGML_OP_WAIT_ADD;
    }
    return false;
}

// WP_SKIP_REPLAY_DRAIN=1 (default off): with WP_HIP_GRAPHS the drain before a WAIT_ADD-led split exists only so a
// graph CAPTURE sees an idle stream. When the backend reports it will replay a cached graph for this split (no
// capture, no property update, warmup done) the drain is skipped; stream order + the run-time WAIT_ADD flag poll
// already order everything, exactly as in the non-HIP-graphs path above. Conservative: any doubt => drain.
static bool wp_sched_split_will_replay(ggml_backend_t backend, struct ggml_backend_sched_split * split) {
    static const bool enabled = [] {
        const char * e = getenv("WP_SKIP_REPLAY_DRAIN");
        if (wp_sched_fewer_syncs() && e == NULL) {
            return true;
        }
        return e != NULL && e[0] == '1';
    }();
    if (!enabled) {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) {
        return false;
    }
    typedef bool (*will_replay_t)(ggml_backend_t, struct ggml_cgraph *);
    // resolved once per reg; sched backends of one reg share the same symbol
    static thread_local ggml_backend_reg_t cached_reg = nullptr;
    static thread_local will_replay_t      cached_fn  = nullptr;
    if (cached_reg != reg) {
        cached_reg = reg;
        cached_fn  = (will_replay_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_wp_split_will_replay");
    }
    return cached_fn != nullptr && cached_fn(backend, &split->graph);
}

struct ggml_backend_sched {
    bool is_reset; // true if the scheduler has been reset since the last graph split
    bool is_alloc;

    int n_backends;

    ggml_backend_t backends[GGML_SCHED_MAX_BACKENDS];
    ggml_backend_buffer_type_t bufts[GGML_SCHED_MAX_BACKENDS];
    ggml_gallocr_t galloc;

    // hash map of the nodes in the graph
    struct ggml_hash_set  hash_set;
    int                 * hv_tensor_backend_ids;   // [hash_set.size]
    struct ggml_tensor ** hv_tensor_copies;        // [hash_set.size][n_backends][n_copies]
    bool                * hv_tensor_requires_copy; // [hash_set.size] decides if input needs to be copied to each split

    int * node_backend_ids; // [graph_size]
    int * leaf_backend_ids; // [graph_size]

    int * prev_node_backend_ids; // [graph_size]
    int * prev_leaf_backend_ids; // [graph_size]

    // copy of the graph with modified inputs
    struct ggml_cgraph graph;

    // graph splits
    struct ggml_backend_sched_split * splits;
    int n_splits;
    int splits_capacity;

    // pipeline parallelism support
    int n_copies;
    int cur_copy;
    int next_copy;
    ggml_backend_event_t events[GGML_SCHED_MAX_BACKENDS][GGML_SCHED_MAX_COPIES];

    // GGML_SCHED_CPU_SPLIT_EVENT_SYNC: completion event of each split, indexed by split id (lazily created)
    ggml_backend_event_t * split_done_events;
    int                    split_done_events_cap;

    // Pinned host staging for user-input copies, one per copy index (see
    // ggml_backend_sched_compute_runner::stage_user_input). n_copies > 1 only.
    ggml_backend_buffer_t input_staging[GGML_SCHED_MAX_COPIES];
    size_t                input_staging_size[GGML_SCHED_MAX_COPIES];

    // Pinned host arena for async H2D of CPU-split outputs (WP_SCHED_ASYNC_H2D),
    // one per backend. Slices are bump-allocated per compute and never reused
    // within a compute; reuse across computes is gated by wp_h2d_dirty (a
    // compute-stream sync before the first overwrite). See wp_sched_async_h2d.
    ggml_backend_buffer_t wp_h2d_arena[GGML_SCHED_MAX_BACKENDS];
    size_t                wp_h2d_arena_size[GGML_SCHED_MAX_BACKENDS];
    bool                  wp_h2d_dirty[GGML_SCHED_MAX_BACKENDS];
    struct ggml_tensor ** graph_inputs;
    int n_graph_inputs;
    int graph_inputs_capacity;

    // Segmented execution of the one split that holds the GGML_OP_TP_ALLREDUCE nodes (shard
    // tensor-parallel rolling overlap; see ggml_backend_sched_graph_compute_async_segments_*).
    // seg_bounds[k] is the exclusive end node index of segment k within that split's graph.
    int    seg_split;            // split index, valid after _setup()
    int    seg_n;                // number of segments, 0 = not set up
    int    seg_next;             // next segment to compute
    bool   seg_pending;          // the last computed segment ends in an AR whose finish is outstanding
    bool   seg_post_done;        // splits after seg_split have run for this graph
    int  * seg_bounds;
    int    seg_bounds_capacity;
    void * seg_tp_set_deferred;  // ggml_backend_cuda_tp_ar_set_deferred (proc address)
    void * seg_tp_finish;        // ggml_backend_cuda_tp_ar_finish (proc address)

    struct ggml_context * ctx;

    ggml_backend_sched_eval_callback callback_eval;
    void * callback_eval_user_data;
    ggml_backend_sched_split_callback callback_split;
    void * callback_split_user_data;

    ggml_backend_sched_copy_callback callback_copy;
    void * callback_copy_user_data;

    ggml_backend_sched_realloc_callback callback_realloc;
    void * callback_realloc_user_data;

    char * context_buffer;
    size_t context_buffer_size;

    bool op_offload;

    int debug;

    // graph size of the current and the previous scheduling, used by the realloc callback and for debugging
    // graph reallocations [GGML_SCHED_DEBUG_REALLOC]
    // ref: https://github.com/ggml-org/llama.cpp/pull/17617
    int graph_size;
    int prev_graph_size;

    int debug_realloc;

    // inputs of the next split read from the backend of the current split before it computes, see ggml_backend_sched_prefetch_inputs
    ggml_backend_event_t prefetch_events[GGML_SCHED_MAX_BACKENDS]; // created on first use, NULL if the backend has no events
    bool                 prefetch_tried [GGML_SCHED_MAX_BACKENDS];

    // backends that take host inputs with set_tensor_async, see ggml_backend_dev_caps
    bool fast_async_host_input[GGML_SCHED_MAX_BACKENDS];
    struct ggml_tensor * prefetched[GGML_SCHED_MAX_SPLIT_INPUTS];
    int n_prefetched;
    int prefetch_split;     // the split that reads the prefetched inputs
    int prefetch_backend_id; // the backend that copies them
};

#define hash_id(tensor) ggml_hash_find_or_insert(&sched->hash_set, tensor)
#define tensor_backend_id(tensor) sched->hv_tensor_backend_ids[hash_id(tensor)]
#define tensor_id_copy(id, backend_id, copy_id) sched->hv_tensor_copies[(id) * sched->n_backends * sched->n_copies + (backend_id) * sched->n_copies + (copy_id)]
#define tensor_copy(tensor, backend_id, copy_id) tensor_id_copy(hash_id(tensor), backend_id, copy_id)

static void ggml_backend_sched_split_inputs_grow(struct ggml_backend_sched_split * split) {
    int new_cap = GGML_SCHED_MAX_SPLIT_INPUTS;
    if (split->inputs_capacity > 0) {
        new_cap = 2*split->inputs_capacity;
        GGML_LOG_DEBUG("%s: increasing split inputs capacity from %d to %d\n", __func__, split->inputs_capacity, new_cap);
    }
    auto * pnew = (struct ggml_tensor **) realloc((void *) split->inputs, new_cap * sizeof(struct ggml_tensor *));
    if (pnew == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, new_cap * sizeof(struct ggml_tensor *));
        GGML_ABORT("failed to grow split inputs container");
    }
    split->inputs = pnew;
    split->inputs_capacity = new_cap;
}

static void ggml_backend_sched_graph_inputs_grow(ggml_backend_sched_t sched) {
    int new_cap = GGML_SCHED_MAX_SPLIT_INPUTS;
    if (sched->graph_inputs_capacity > 0) {
        new_cap = 2*sched->graph_inputs_capacity;
        GGML_LOG_DEBUG("%s: increasing graph inputs capacity from %d to %d\n", __func__, sched->graph_inputs_capacity, new_cap);
    }
    auto * pnew = (struct ggml_tensor **) realloc((void *) sched->graph_inputs, new_cap * sizeof(struct ggml_tensor *));
    if (pnew == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, new_cap * sizeof(struct ggml_tensor *));
        GGML_ABORT("failed to grow graph inputs container");
    }
    sched->graph_inputs = pnew;
    sched->graph_inputs_capacity = new_cap;
}

// returns the priority of the backend, lower id is higher priority
static int ggml_backend_sched_backend_id(ggml_backend_sched_t sched, ggml_backend_t backend) {
    for (int i = 0; i < sched->n_backends; i++) {
        if (sched->backends[i] == backend) {
            return i;
        }
    }
    return -1;
}

static int ggml_backend_sched_backend_from_buffer(ggml_backend_sched_t sched, const struct ggml_tensor * tensor, const struct ggml_tensor * op) {
    ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    if (buffer == NULL) {
        return -1;
    }

    // find highest prio backend that supports the buffer type and the op
    for (int i = 0; i < sched->n_backends; i++) {
        if (ggml_backend_supports_buft(sched->backends[i], buffer->buft) &&
            ggml_backend_supports_op(sched->backends[i], op)) {
            return i;
        }
    }

#ifndef NDEBUG
    GGML_LOG_DEBUG("%s: warning: no backend supports op %s with a weight with buffer type %s used in tensor %s, the weight will need to be copied\n",
        __func__, ggml_op_desc(tensor), ggml_backend_buffer_name(buffer), tensor->name);
#endif

    return -1;
}

#if 0
#define GGML_SCHED_MAX_SPLITS_DEBUG 4096
static char causes[GGML_DEFAULT_GRAPH_SIZE*16 + GGML_SCHED_MAX_SPLITS_DEBUG*GGML_SCHED_MAX_SPLIT_INPUTS][128]; // debug only
#define SET_CAUSE(node, ...) sprintf(causes[hash_id(node)], __VA_ARGS__)
#define GET_CAUSE(node) causes[hash_id(node)]
#else
#define SET_CAUSE(node, ...)
#define GET_CAUSE(node) ""
#endif

// returns the backend that should be used for the node based on the current locations
static int ggml_backend_sched_backend_id_from_cur(ggml_backend_sched_t sched, struct ggml_tensor * tensor) {
    // assign pre-allocated nodes to their backend
    int cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor, tensor);
    if (cur_backend_id != -1) {
        SET_CAUSE(tensor, "1.dst");
        return cur_backend_id;
    }

    // view_src
    if (tensor->view_src != NULL) {
        cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor->view_src, tensor);
        if (cur_backend_id != -1) {
            SET_CAUSE(tensor, "1.vsrc");
            return cur_backend_id;
        }
    }

    if (tensor->buffer || (tensor->view_src && tensor->view_src->buffer)) {
        // since the tensor is pre-allocated, it cannot be moved to another backend
        ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        GGML_ABORT("pre-allocated tensor (%s) in a buffer (%s) that cannot run the operation (%s)", tensor->name, ggml_backend_buffer_name(buffer), ggml_op_name(tensor->op));
    }

    // graph input
    if (tensor->flags & GGML_TENSOR_FLAG_INPUT) {
        cur_backend_id = sched->n_backends - 1; // last backend (assumed CPU)
        SET_CAUSE(tensor, "1.inp");
        return cur_backend_id;
    }

    // operations with weights are preferably run on the same backend as the weights
    // TODO: there are exceptions (see below) - not an ideal solution
    bool allow = true;

    // skip ROPE since the rope freqs tensor is too small to choose a backend based on it
    allow = allow && tensor->op != GGML_OP_ROPE;

    // skip FLASH_ATTN_EXT since the sinks tensor is too small to choose a based based on it
    allow = allow && tensor->op != GGML_OP_FLASH_ATTN_EXT;

    if (allow) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            const struct ggml_tensor * src = tensor->src[i];
            if (src == NULL) {
                continue;
            }
            if (src->buffer != NULL && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                int src_backend_id = ggml_backend_sched_backend_from_buffer(sched, src, tensor);
                // check if a backend with higher prio wants to offload the op
                if (sched->op_offload && src_backend_id == sched->n_backends - 1 && ggml_backend_buffer_is_host(src->buffer)) {
                    for (int b = 0; b < src_backend_id; b++) {
                        if (ggml_backend_supports_op(sched->backends[b], tensor) && ggml_backend_offload_op(sched->backends[b], tensor)) {
                            SET_CAUSE(tensor, "1.off");
                            return b;
                        }
                    }
                }
                SET_CAUSE(tensor, "1.wgt%d", i);
                return src_backend_id;
            }
        }
    }

    return -1;
}

static char * fmt_size(size_t size) {
    static char buffer[128];
    if (size >= 1024*1024) {
        snprintf(buffer, sizeof(buffer), "%zuM", size/1024/1024);
    } else {
        snprintf(buffer, sizeof(buffer), "%zuK", size/1024);
    }
    return buffer;
}

static void ggml_backend_sched_print_assignments(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    int cur_split = 0;
    for (int i = 0; i < graph->n_nodes; i++) {
        if (cur_split < sched->n_splits && i == sched->splits[cur_split].i_start) {
            ggml_backend_t split_backend = sched->backends[sched->splits[cur_split].backend_id];
            GGML_LOG_DEBUG("\n## SPLIT #%d: %s # %d inputs", cur_split, ggml_backend_name(split_backend),
                sched->splits[cur_split].n_inputs);
            for (int j = 0; j < sched->splits[cur_split].n_inputs; j++) {
                if (j == 0) {
                    GGML_LOG_DEBUG(": ");
                }
                GGML_LOG_DEBUG("[%s (%5.5s)] ", sched->splits[cur_split].inputs[j]->name,
                    fmt_size(ggml_nbytes(sched->splits[cur_split].inputs[j])));
            }
            GGML_LOG_DEBUG("\n");
            cur_split++;
        }
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        if (sched->debug > 1) {
            ggml_backend_t tensor_backend = ggml_backend_sched_get_tensor_backend(sched, node);
            GGML_LOG_DEBUG("node #%3d (%10.10s): %20.20s (%5.5s) [%5.5s %8.8s] use=%d,c=%d:", i, ggml_op_desc(node), node->name,
                fmt_size(ggml_nbytes(node)), tensor_backend ? ggml_backend_name(tensor_backend) : "NULL", GET_CAUSE(node),
                graph->use_counts[ggml_hash_find(&graph->visited_hash_set, node)], node->flags & GGML_TENSOR_FLAG_COMPUTE ? 1 : 0);
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                ggml_backend_t src_backend = ggml_backend_sched_get_tensor_backend(sched, src);
                GGML_LOG_DEBUG(" %20.20s (%5.5s) [%5.5s %8.8s]", src->name,
                    fmt_size(ggml_nbytes(src)), src_backend ? ggml_backend_name(src_backend) : "NULL", GET_CAUSE(src));
            }
            GGML_LOG_DEBUG("\n");
        }
    }
}

static bool ggml_backend_sched_buffer_supported(ggml_backend_sched_t sched, struct ggml_tensor * t, int backend_id) {
    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    ggml_backend_buffer_type_t buft = NULL;

    if (buf) {
        // the tensor is already allocated
        buft = buf->buft;
    } else {
        // see if the tensor already has a backend assigned, and use the buffer type of that backend
        int tensor_backend_id = tensor_backend_id(t);
        if (tensor_backend_id == -1 && t->view_src) {
            tensor_backend_id = tensor_backend_id(t->view_src);
        }
        if (tensor_backend_id != -1) {
            buft = sched->bufts[tensor_backend_id];
        }
    }

    return buft != NULL && ggml_backend_supports_buft(sched->backends[backend_id], buft);
}

static void ggml_backend_sched_set_if_supported(ggml_backend_sched_t sched, struct ggml_tensor * node, int cur_backend_id, int * node_backend_id) {
    if (ggml_backend_supports_op(sched->backends[cur_backend_id], node)) {
        *node_backend_id = cur_backend_id;
        SET_CAUSE(node, "2.sup");
    }
}

// assigns backends to ops and splits the graph into subgraphs that can be computed on the same backend
void ggml_backend_sched_split_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    // reset splits
    sched->n_splits = 0;
    sched->n_graph_inputs = 0;
    sched->is_reset = false;

    struct ggml_init_params params = {
        /* .mem_size =   */ sched->context_buffer_size,
        /* .mem_buffer = */ sched->context_buffer,
        /* .no_alloc =   */ true
    };

    ggml_free(sched->ctx);

    sched->ctx = ggml_init(params);
    if (sched->ctx == NULL) {
        GGML_ABORT("%s: failed to initialize context\n", __func__);
    }

    graph->uid = ggml_graph_next_uid();

    // pass 1: assign backends to ops with pre-allocated inputs
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        int * leaf_backend_id = &tensor_backend_id(leaf);
        // do not overwrite user assignments
        if (*leaf_backend_id == -1) {
            *leaf_backend_id = ggml_backend_sched_backend_id_from_cur(sched, leaf);
        }
    }

    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * node_backend_id = &tensor_backend_id(node);
        // do not overwrite user assignments
        if (*node_backend_id == -1) {
            *node_backend_id = ggml_backend_sched_backend_id_from_cur(sched, node);

#if 0
            // src
            if (node->op == GGML_OP_NONE) {
                continue;
            }

            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                int * src_backend_id = &tensor_backend_id(src);
                if (*src_backend_id == -1) {
                    *src_backend_id = ggml_backend_sched_backend_id_from_cur(sched, src);
                }
            }
#endif
        }
    }

    // pass 2: expand current backend assignments
    // assign the same backend to adjacent nodes
    // expand gpu backends (i.e. non last prio) up and down, ignoring cpu (the lowest priority backend)
    // thus, cpu will never be used unless weights are on cpu, or there are no gpu ops between cpu ops
    // ops unsupported by the backend being expanded will be left unassigned so that they can be assigned later when the locations of its inputs are known
    // expand gpu down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand gpu up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }

    // pass 3: upgrade nodes to higher prio backends with compatible buffer types
    // if the tensor is already in the same buffer type (*) as another higher priority backend, we should move it there
    // however, we also need to verify that the sources are in compatible buffer types
    // (*) the actual requirement is more relaxed, the buffer type of the backend should be supported by all the users of this tensor further down the graph
    // however, this is slow to verify, so we have a more strict requirement that the buffer type is the same
    // this is not uncommon since multiple backends can use host memory, with the same buffer type (eg. BLAS and CPU)
    // additionally, set remaining unassigned nodes to the backend with the most supported inputs
    // only nodes that could not be assigned during expansion due to the backend not supporting the op should be unassigned at this point
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        int * node_backend_id = &tensor_backend_id(node);
        if (*node_backend_id == -1) {
            // unassigned node: find the backend with the most supported inputs
            int n_supported_best = -1;
            for (int b = 0; b < sched->n_backends; b++) {
                if (ggml_backend_supports_op(sched->backends[b], node)) {
                    int n_supported = 0;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if ((tensor_backend_id(src) != -1 || tensor_backend_id(src->view_src) != -1) && ggml_backend_sched_buffer_supported(sched, src, b)) {
                            n_supported++;
                        }
                    }
                    if (n_supported > n_supported_best) {
                        n_supported_best = n_supported;
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.best");
                    }
                }
            }
        } else {
            // assigned node: upgrade to higher prio backend if possible
            for (int b = 0; b < *node_backend_id; b++) {
                if (sched->bufts[b] == sched->bufts[*node_backend_id] && ggml_backend_supports_op(sched->backends[b], node)) {
                    bool supported = true;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if (!ggml_backend_sched_buffer_supported(sched, src, b)) {
                            supported = false;
                            break;
                        }
                    }
                    if (supported) {
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.upg");
                        break;
                    }
                }
            }
        }
    }

    // pass 4: assign backends to remaining src from dst and view_src
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * cur_backend_id = &tensor_backend_id(node);
        if (node->view_src != NULL && *cur_backend_id == -1) {
            *cur_backend_id = tensor_backend_id(node->view_src);
            SET_CAUSE(node, "4.vsrc");
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            int * src_backend_id = &tensor_backend_id(src);
            if (*src_backend_id == -1) {
                if (src->view_src != NULL) {
                    // views are always on the same backend as the source
                    *src_backend_id = tensor_backend_id(src->view_src);
                    SET_CAUSE(src, "4.vsrc");
                } else {
                    *src_backend_id = *cur_backend_id;
                    SET_CAUSE(src, "4.cur");
                }
            }
        }
        // if the node is still unassigned, assign it to the first backend that supports it
        for (int b = 0; b < sched->n_backends && *cur_backend_id == -1; b++) {
            ggml_backend_sched_set_if_supported(sched, node, b, cur_backend_id);
        }
        GGML_ASSERT(*cur_backend_id != -1);
    }

    // pass 5: split graph, find tensors that need to be copied
    {
        int i_split = 0;
        struct ggml_backend_sched_split * split = &sched->splits[0];
        // find the backend of the first split, skipping view ops
        int i = 0;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (!ggml_is_view_op(node->op)) {
                split->backend_id = tensor_backend_id(node);
                break;
            }
        }
        split->i_start = 0;
        split->n_inputs = 0;
        int cur_backend_id = split->backend_id;
        bool split_has_nodes = false;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];

            if (ggml_is_view_op(node->op)) {
                continue;
            }

            const int node_backend_id = tensor_backend_id(node);

            GGML_ASSERT(node_backend_id != -1); // all nodes should be assigned by now, this can happen if there is no CPU fallback

            // check if we should start a new split based on the sources of the current node
            // this also applies to a split without inputs, e.g. one that follows a split that only writes to a host buffer
            bool need_new_split = false;
            if (node_backend_id == cur_backend_id && split_has_nodes) {
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    struct ggml_tensor * src = node->src[j];
                    if (src == NULL) {
                        continue;
                    }
                    // check if a weight is on a different and incompatible backend
                    // by starting a new split, the memory of the previously offloaded weights can be reused
                    if (!wp_sched_merge_weight_cut_enabled() &&
                        src->buffer != NULL && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                        int src_backend_id = tensor_backend_id(src);
                        if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id)) {
                            need_new_split = true;
                            break;
                        }
                    }
                }
            }

            // WP_SCHED_EARLY_START: see wp_sched_early_start_enabled()
            if (!need_new_split && wp_sched_early_start_enabled() && node_backend_id == cur_backend_id &&
                split->n_inputs == 0 && i - split->i_start >= 3 &&
                ggml_backend_dev_type(ggml_backend_get_device(sched->backends[cur_backend_id])) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    struct ggml_tensor * src = node->src[j];
                    if (src == NULL || (node->op == GGML_OP_WAIT_ADD && j == 1)) {
                        continue;
                    }
                    const int sb = sched->hv_tensor_backend_ids[hash_id(src)];
                    if (sb >= 0 && sb != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id) &&
                        ggml_backend_dev_type(ggml_backend_get_device(sched->backends[sb])) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                        need_new_split = true;
                        break;
                    }
                }
            }

            if (node_backend_id != cur_backend_id || need_new_split) {
                split->i_end = i;
                i_split++;
                if (i_split >= sched->splits_capacity) {
                    int old_cap = sched->splits_capacity;
                    sched->splits_capacity *= 2;
                    sched->splits = (ggml_backend_sched_split *)
                        realloc(sched->splits, sched->splits_capacity * sizeof(struct ggml_backend_sched_split));
                    GGML_ASSERT(sched->splits != NULL);
                    for (int k = old_cap; k < sched->splits_capacity; k++) {
                        memset(&sched->splits[k], 0, sizeof(struct ggml_backend_sched_split));
                    }
                }
                split = &sched->splits[i_split];
                split->backend_id = node_backend_id;
                split->i_start = i;
                split->n_inputs = 0;
                cur_backend_id = node_backend_id;
            }
            split_has_nodes = true;

            // find inputs that are not on the same backend
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                // GGML_OP_WAIT_ADD src[1] is a pure ordering edge (the CPU wait node
                // that folded the partial into the pinned slot); the data is read
                // from the slot by pointer, so it must NOT be copied to this backend.
                if (node->op == GGML_OP_WAIT_ADD && j == 1) {
                    continue;
                }

                size_t src_id = hash_id(src);
                const int src_backend_id = sched->hv_tensor_backend_ids[src_id];
                GGML_ASSERT(src_backend_id != -1); // all inputs should be assigned by now

                if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id)) {
                    // create a copy of the input in the split's backend
                    if (tensor_id_copy(src_id, cur_backend_id, 0) == NULL) {
                        ggml_backend_t backend = sched->backends[cur_backend_id];

                        // Prefer staging the view root once; rebind this src as a
                        // view into the parent copy (HC residual stream views).
                        size_t view_abs_offs = 0;
                        const struct ggml_tensor * root =
                            (src->view_src && ggml_sched_view_coalesce_enabled())
                                ? ggml_sched_view_root(src, &view_abs_offs)
                                : nullptr;
                        const size_t root_bytes = root ? ggml_nbytes(root) : 0;
                        bool coalesce =
                            root != nullptr &&
                            root != src &&
                            root_bytes > 0 &&
                            root_bytes <= ggml_sched_view_coalesce_max_bytes() &&
                            view_abs_offs + ggml_nbytes(src) <= root_bytes;

                        if (coalesce) {
                            const size_t root_id = hash_id(const_cast<struct ggml_tensor *>(root));
                            const int root_backend_id = sched->hv_tensor_backend_ids[root_id];
                            // Root must live on the same device as this view.
                            if (root_backend_id != src_backend_id ||
                                ggml_backend_sched_buffer_supported(
                                    sched, const_cast<struct ggml_tensor *>(root), cur_backend_id)) {
                                coalesce = false;
                            }
                        }

                        if (coalesce) {
                            const size_t root_id = hash_id(const_cast<struct ggml_tensor *>(root));
                            if (tensor_id_copy(root_id, cur_backend_id, 0) == NULL) {
                                for (int c = 0; c < sched->n_copies; c++) {
                                    struct ggml_tensor * parent_cpy =
                                        ggml_dup_tensor_layout(sched->ctx, root);
                                    ggml_format_name(parent_cpy, "%s#%s#p%d",
                                        ggml_backend_name(backend), root->name, c);
                                    if (sched->n_copies > 1) {
                                        ggml_set_input(parent_cpy);
                                        ggml_set_output(parent_cpy);
                                    }
                                    tensor_id_copy(root_id, cur_backend_id, c) = parent_cpy;
                                    SET_CAUSE(parent_cpy, "4.cpy.p");
                                }
                                int n_inputs = split->n_inputs++;
                                if (n_inputs >= split->inputs_capacity) {
                                    ggml_backend_sched_split_inputs_grow(split);
                                }
                                split->inputs[n_inputs] = const_cast<struct ggml_tensor *>(root);
                            }
                            for (int c = 0; c < sched->n_copies; c++) {
                                struct ggml_tensor * parent_cpy =
                                    tensor_id_copy(root_id, cur_backend_id, c);
                                // Pin the parent, whether staged just above or reused from an earlier
                                // split: consumers reference only the #v view copies, which are not
                                // graph nodes, so ggml-alloc never counts a use of the parent and would
                                // hand its memory to a later node while a view is still to be read (a
                                // DFlash draft's token ids overwritten by an FP8_QUANT_ROT output).
                                // Bounded by GGML_SCHED_VIEW_COALESCE_MAX per parent.
                                ggml_set_input(parent_cpy);
                                ggml_set_output(parent_cpy);
                                struct ggml_tensor * view_cpy =
                                    ggml_dup_tensor_layout(sched->ctx, src);
                                // Real view into the staged parent (no second xdev copy).
                                view_cpy->view_src  = parent_cpy;
                                view_cpy->view_offs = view_abs_offs;
                                view_cpy->data      = nullptr;
                                view_cpy->buffer    = nullptr;
                                view_cpy->op        = GGML_OP_VIEW;
                                ggml_format_name(view_cpy, "%s#%s#v%d",
                                    ggml_backend_name(backend), src->name, c);
                                if (sched->n_copies > 1) {
                                    // the staged parent is the input; a VIEW cannot be one (ggml_set_input asserts op == NONE)
                                    ggml_set_output(view_cpy);
                                }
                                tensor_id_copy(src_id, cur_backend_id, c) = view_cpy;
                                SET_CAUSE(view_cpy, "4.cpy.v");
                            }
                        }

                        if (!coalesce) {
                            for (int c = 0; c < sched->n_copies; c++) {
                                struct ggml_tensor * tensor_copy = ggml_dup_tensor_layout(sched->ctx, src);
                                ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), src->name, c);
                                if (sched->n_copies > 1) {
                                    ggml_set_input(tensor_copy);
                                    ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                                }
                                tensor_id_copy(src_id, cur_backend_id, c) = tensor_copy;
                                SET_CAUSE(tensor_copy, "4.cpy");
                            }
                            int n_inputs = split->n_inputs++;
                            if (n_inputs >= split->inputs_capacity) {
                                ggml_backend_sched_split_inputs_grow(split);
                            }
                            split->inputs[n_inputs] = src;
                        }
                    }
                    // inputs of nodes that are not computed (e.g. the unselected branches of ggml_build_forward_select)
                    // stay in the split so that the allocation does not change, but they do not need to be copied
                    if (node->flags & GGML_TENSOR_FLAG_COMPUTE) {
                        sched->hv_tensor_requires_copy[src_id] = true;
                        // a coalesced view (see above) is read from its staged parent, which is the split input:
                        // the parent has to be copied too, or the view reads stale / uninitialized memory
                        const struct ggml_tensor * view_cpy = tensor_id_copy(src_id, cur_backend_id, 0);
                        if (view_cpy != NULL && view_cpy->view_src != NULL && src->view_src != NULL) {
                            sched->hv_tensor_requires_copy[hash_id(const_cast<struct ggml_tensor *>(ggml_sched_view_root(src, NULL)))] = true;
                        }
                    }
                    node->src[j] = tensor_id_copy(src_id, cur_backend_id, sched->cur_copy);
                }
            }
        }
        split->i_end = graph->n_nodes;
        sched->n_splits = i_split + 1;
    }

    // WP_SCHED_SPLIT_DUMP=1: emit the split table -- see wp_sched_split_dump_enabled().
    if (wp_sched_split_dump_enabled()) {
        fprintf(stderr, "[wp_splits] n_nodes=%d n_splits=%d\n", graph->n_nodes, sched->n_splits);   // stderr: router-node drops ggml INFO
        for (int s = 0; s < sched->n_splits; s++) {
            const struct ggml_backend_sched_split * sp = &sched->splits[s];
            const struct ggml_tensor * first =
                (sp->i_start >= 0 && sp->i_start < graph->n_nodes) ? graph->nodes[sp->i_start] : NULL;
            const struct ggml_tensor * last =
                (sp->i_end   >  0 && sp->i_end   <= graph->n_nodes) ? graph->nodes[sp->i_end - 1] : NULL;
            fprintf(stderr, "[wp_splits] %4d %-8s nodes[%5d,%5d) n=%4d inputs=%2d first=%-18s %-28s last=%-18s %s\n",
                          s,
                          ggml_backend_name(sched->backends[sp->backend_id]),
                          sp->i_start, sp->i_end, sp->i_end - sp->i_start, sp->n_inputs,
                          first ? ggml_op_name(first->op) : "-", first ? first->name : "-",
                          last  ? ggml_op_name(last->op)  : "-", last  ? last->name  : "-");
            for (int j = 0; j < sp->n_inputs; j++) {   // input tensors (copied at split start) and where they were produced
                const struct ggml_tensor * in = sp->inputs[j];
                ggml_backend_t ib = ggml_backend_sched_get_tensor_backend(sched, (struct ggml_tensor *) in);
                fprintf(stderr, "[wp_splits]        in %-6s %-30s from %s\n", ggml_op_name(in->op), in->name, ib ? ggml_backend_name(ib) : "?");
            }
        }
    }

    if (sched->debug) {
        ggml_backend_sched_print_assignments(sched, graph);
    }

    // pass 6: collect all input tensors into graph_inputs
    //         this includes inputs not consumed by any node (e.g. the embeddings input of a text-only batch) so that
    //         the graph composition does not depend on which inputs are used, which would otherwise cause graph
    //         reallocations when switching between different types of batches [GGML_SCHED_DEBUG_REALLOC]
    if (sched->n_copies > 1) {
        for (int i = 0; i < graph->n_leafs; i++) {
            struct ggml_tensor * leaf = graph->leafs[i];
            if ((leaf->flags & GGML_TENSOR_FLAG_INPUT) == 0) {
                continue;
            }

            const size_t leaf_id = hash_id(leaf);
            const int leaf_backend_id = tensor_backend_id(leaf);
            GGML_ASSERT(leaf_backend_id != -1); // all leafs should be assigned by now

            if (tensor_id_copy(leaf_id, leaf_backend_id, 0) == NULL) {
                ggml_backend_t backend = sched->backends[leaf_backend_id];
                for (int c = 0; c < sched->n_copies; c++) {
                    struct ggml_tensor * tensor_copy;
                    if (c == sched->cur_copy) {
                        tensor_copy = leaf; // use the original tensor as the current copy
                    } else {
                        tensor_copy = ggml_dup_tensor_layout(sched->ctx, leaf);
                        ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), leaf->name, c);
                    }
                    ggml_set_input(tensor_copy);
                    ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                    tensor_id_copy(leaf_id, leaf_backend_id, c) = tensor_copy;
                    SET_CAUSE(tensor_copy, "6.cpy");
                }
            }

            int n_graph_inputs = sched->n_graph_inputs++;
            if (n_graph_inputs >= sched->graph_inputs_capacity) {
                ggml_backend_sched_graph_inputs_grow(sched);
            }
            sched->graph_inputs[n_graph_inputs] = leaf;
        }
    }

    // swap node_backend_ids and leaf _backend_ids with prevs
    {
        int * tmp = sched->node_backend_ids;
        sched->node_backend_ids = sched->prev_node_backend_ids;
        sched->prev_node_backend_ids = tmp;

        tmp = sched->leaf_backend_ids;
        sched->leaf_backend_ids = sched->prev_leaf_backend_ids;
        sched->prev_leaf_backend_ids = tmp;
    }

    // optimize the split graphs and collect the allocation dependencies and scratch tensors added by the backends
    // this needs to happen before we make graph_copy, so they are in sync
    // TODO: this may create many small allocations in the scheduler, restructure to use a flat array
    struct optimize_state {
        ggml_context * ctx;
        // node -> tensors kept allocated until the node has been computed
        std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> alloc_deps;
        // node -> scratch tensors allocated before the node is computed
        std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> scratch;
    } opt_state;
    opt_state.ctx = sched->ctx;

    struct ggml_backend_graph_optimize_params opt_params = {
        /* .add_alloc_dep = */ [](void * user_data, ggml_tensor * tensor, ggml_tensor * until) {
            auto & state = *(optimize_state *) user_data;
            std::vector<ggml_tensor *> & keep = state.alloc_deps[until];
            if (std::find(keep.begin(), keep.end(), tensor) == keep.end()) {
                keep.push_back(tensor);
            }
        },
        /* .add_scratch   = */ [](void * user_data, size_t nbytes, ggml_tensor * first, ggml_tensor * last) {
            auto & state = *(optimize_state *) user_data;
            GGML_ASSERT(nbytes > 0);
            ggml_tensor * t = ggml_new_tensor_1d(state.ctx, GGML_TYPE_I8, (int64_t) nbytes);
            std::vector<ggml_tensor *> & first_scratch = state.scratch[first];
            ggml_format_name(t, "scratch-%zu (%s)", first_scratch.size(), first->name);
            first_scratch.push_back(t);
            // the scratch tensor has no other users, the dep at `last` is what frees it
            state.alloc_deps[last].push_back(t);
            return t;
        },
        /* .user_data     = */ &opt_state,
    };

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];
        split->graph = ggml_graph_view(graph, split->i_start, split->i_end);

        ggml_backend_graph_optimize(sched->backends[split->backend_id], &split->graph, &opt_params);
    }

    const auto & alloc_deps = opt_state.alloc_deps;

    // each dep is added to graph_copy as a GGML_OP_NONE node with the kept tensors as srcs
    int n_dep_nodes = 0;
    for (const auto & it : alloc_deps) {
        n_dep_nodes += (it.second.size() + GGML_MAX_SRC - 1) / GGML_MAX_SRC;
    }

    // each scratch tensor is added to graph_copy as a GGML_OP_NONE node right before its first user
    // scratch tensors not yet added to graph_copy
    std::unordered_set<ggml_tensor *> scratch_pending;
    for (const auto & it : opt_state.scratch) {
        scratch_pending.insert(it.second.begin(), it.second.end());
    }
    const int n_scratch_nodes = (int) scratch_pending.size();

    int total_inputs = sched->n_graph_inputs;
    for (int i = 0; i < sched->n_splits; i++) {
        total_inputs += sched->splits[i].n_inputs;
    }
    int graph_size = std::max(graph->n_nodes, graph->n_leafs) + total_inputs * 2 * sched->n_copies + n_dep_nodes + n_scratch_nodes;

    // remember the actual graph_size for performing reallocation checks later
    sched->prev_graph_size = sched->graph_size;
    sched->graph_size = graph_size;

    if (sched->graph.size < graph_size) {
        sched->graph.size = graph_size;
        sched->graph.nodes = (ggml_tensor **) realloc(sched->graph.nodes, graph_size * sizeof(struct ggml_tensor *));
        sched->graph.leafs = (ggml_tensor **) realloc(sched->graph.leafs, graph_size * sizeof(struct ggml_tensor *));
        GGML_ASSERT(sched->graph.nodes != NULL);
        GGML_ASSERT(sched->graph.leafs != NULL);
    }
    sched->graph.n_nodes = 0;
    sched->graph.n_leafs = 0;

    struct ggml_cgraph * graph_copy = &sched->graph;

    int n_dep_nodes_added = 0;

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];

        // add inputs to the graph copy so that they are allocated by ggml-alloc at the start of the split
        for (int j = 0; j < split->n_inputs; j++) {
            assert(graph_copy->size > (graph_copy->n_nodes + 1));

            struct ggml_tensor * input = split->inputs[j];
            const size_t input_id = hash_id(input);
            struct ggml_tensor * input_cpy = tensor_id_copy(input_id, split->backend_id, sched->cur_copy);

            // add a dependency to the input source so that it is not freed before the copy is done
            struct ggml_tensor * input_dep = ggml_view_tensor(sched->ctx, input);
            input_dep->src[0] = input;
            sched->node_backend_ids[graph_copy->n_nodes] = sched->hv_tensor_backend_ids[input_id];
            graph_copy->nodes[graph_copy->n_nodes++] = input_dep;

            // add a dependency to the input copy so that it is allocated at the start of the split
            sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
            graph_copy->nodes[graph_copy->n_nodes++] = input_cpy;
        }

        for (int j = split->i_start; j < split->i_end; j++) {
            // add the scratch tensors first so that they are allocated before this node is computed
            if (!scratch_pending.empty()) {
                auto it = opt_state.scratch.find(graph->nodes[j]);
                if (it != opt_state.scratch.end()) {
                    for (ggml_tensor * t : it->second) {
                        assert(graph_copy->size > graph_copy->n_nodes);
                        sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
                        graph_copy->nodes[graph_copy->n_nodes++] = t;
                        scratch_pending.erase(t);
                    }
                }
            }

            assert(graph_copy->size > graph_copy->n_nodes);
            sched->node_backend_ids[graph_copy->n_nodes] = tensor_backend_id(graph->nodes[j]);
            graph_copy->nodes[graph_copy->n_nodes++] = graph->nodes[j];

            if (alloc_deps.empty()) {
                continue;
            }

            // add a dependency node so that the kept tensors are not freed before this node is computed
            auto it = alloc_deps.find(graph->nodes[j]);
            if (it != alloc_deps.end()) {
                const std::vector<ggml_tensor *> & keep = it->second;
                for (size_t k = 0; k < keep.size(); k += GGML_MAX_SRC) {
                    struct ggml_tensor * dep = ggml_view_tensor(sched->ctx, keep[k]);
                    for (size_t s = 0; s < GGML_MAX_SRC && k + s < keep.size(); s++) {
                        // a scratch tensor freed before it was allocated: its `last` comes before its `first`
                        GGML_ASSERT(scratch_pending.count(keep[k + s]) == 0 && "add_scratch: last is before first");
                        dep->src[s] = keep[k + s];
                    }
                    assert(graph_copy->size > graph_copy->n_nodes);
                    sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
                    graph_copy->nodes[graph_copy->n_nodes++] = dep;
                    n_dep_nodes_added++;
                }
            }
        }
    }

    // a mismatch means a backend added a dep with an `until` tensor that is not a node of the optimized graph
    GGML_ASSERT(n_dep_nodes_added == n_dep_nodes);
    // a scratch tensor left over means a backend passed a `first` tensor that is not a node of the optimized graph
    GGML_ASSERT(scratch_pending.empty() && "add_scratch: first is not a node of the graph");

    if (sched->n_copies > 1) {
        // add input copies as leafs so that they are allocated first
        for (int i = 0; i < sched->n_graph_inputs; i++) {
            struct ggml_tensor * input = sched->graph_inputs[i];
            size_t id = hash_id(input);
            int backend_id = tensor_backend_id(input);
            for (int c = 0; c < sched->n_copies; c++) {
                struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                assert(graph_copy->size > graph_copy->n_leafs);
                graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
            }
        }

        for (int i = 0; i < sched->n_splits; i++) {
            struct ggml_backend_sched_split * split = &sched->splits[i];
            int backend_id = split->backend_id;
            for (int j = 0; j < split->n_inputs; j++) {
                struct ggml_tensor * input = split->inputs[j];
                size_t id = hash_id(input);
                for (int c = 0; c < sched->n_copies; c++) {
                    struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                    sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                    assert(graph_copy->size > graph_copy->n_leafs);
                    graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
                }
            }
        }
    }

    // add leafs from the original graph
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        sched->leaf_backend_ids[graph_copy->n_leafs] = tensor_backend_id(leaf);
        assert(graph_copy->size > graph_copy->n_leafs);
        graph_copy->leafs[graph_copy->n_leafs++] = leaf;
    }

    // set ids for all splits
    for (int i = 0; i < sched->n_splits; ++i) {
        sched->splits[i].graph.uid = ggml_graph_next_uid();
    }
}

static bool ggml_backend_sched_alloc_splits(ggml_backend_sched_t sched) {
    bool backend_ids_changed = false;
    for (int i = 0; i < sched->graph.n_nodes; i++) {
        if (sched->node_backend_ids[i] != sched->prev_node_backend_ids[i] &&
            sched->bufts[sched->node_backend_ids[i]] != sched->bufts[sched->prev_node_backend_ids[i]]) {
            backend_ids_changed = true;
            break;
        }
    }
    if (!backend_ids_changed) {
        for (int i = 0; i < sched->graph.n_leafs; i++) {
            if (sched->leaf_backend_ids[i] != sched->prev_leaf_backend_ids[i] &&
                sched->bufts[sched->leaf_backend_ids[i]] != sched->bufts[sched->prev_leaf_backend_ids[i]]) {
                backend_ids_changed = true;
                break;
            }
        }
    }

    // allocate graph
    if (backend_ids_changed || !ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: failed to allocate graph, reserving (backend_ids_changed = %d)\n", __func__, backend_ids_changed);
#endif

        // a reallocation with an unchanged graph size means that the previous reservation was not sufficient
        const bool graph_size_changed = sched->prev_graph_size != sched->graph_size;

        if (sched->callback_realloc != NULL) {
            sched->callback_realloc(sched, &sched->graph, backend_ids_changed, graph_size_changed, sched->callback_realloc_user_data);
        }

        if (sched->debug_realloc > 0) {
            // we are interested only in situations where the graph was reallocated even though its size remained the same [GGML_SCHED_DEBUG_REALLOC]
            // example: https://github.com/ggml-org/llama.cpp/pull/17143
            const bool unexpected = !backend_ids_changed && !graph_size_changed;

            if (unexpected || sched->debug_realloc > 1) {
                GGML_ABORT("%s: unexpected graph reallocation (graph size = %d, nodes = %d, leafs = %d), debug_realloc = %d\n", __func__,
                        sched->graph_size, sched->graph.n_nodes, sched->graph.n_leafs, sched->debug_realloc);
            }
        }

        // the re-allocation may cause the split inputs to be moved to a different address
        // synchronize without ggml_backend_sched_synchronize to avoid changing cur_copy
        for (int i = 0; i < sched->n_backends; i++) {
            ggml_backend_synchronize(sched->backends[i]);
        }

        if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
            GGML_LOG_ERROR("%s: failed to reserve graph buffers\n", __func__);
            return false;
        }
        if (!ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
            GGML_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            return false;
        }
    }

    return true;
}

// Async H2D for a host-resident split input (e.g. the CPU expert-sum / `issued`
// outputs consumed by the next GPU split), n_copies == 1 only.
//
// The data is memcpy'd into a pinned arena slice and enqueued with
// set_tensor_async on the consumer's own compute stream, so it is
// stream-ordered after the work already queued there and before the split's
// kernels, instead of the blocking null-stream cudaMemcpy of
// buffer set_tensor (device-wide drain on ROCm).
//
// Lifetime of the slice: slices are bump-allocated from *off, which restarts at
// 0 every compute, so a slice is never rewritten within one compute. Across
// computes the first stage of a compute (*off == 0) calls drain() (a compute
// stream sync) if any slice was enqueued since the last drain, so the host
// never overwrites a slice whose DMA could still be pending. Source memory
// (the CPU tensor) is fully consumed by the memcpy before return.
// Returns false (caller falls back to the blocking copy) when not applicable.
template<typename DrainFn>
static bool wp_sched_async_h2d(
        ggml_backend_sched_t sched, int split_backend_id,
        const struct ggml_tensor * input, struct ggml_tensor * input_cpy,
        size_t * off, DrainFn && drain) {
    if (!wp_sched_async_h2d_enabled() || sched->n_copies > 1) {
        return false;
    }
    ggml_backend_t split_backend = sched->backends[split_backend_id];
    if (split_backend->iface.set_tensor_async == NULL ||
        ggml_backend_dev_type(ggml_backend_get_device(split_backend)) != GGML_BACKEND_DEVICE_TYPE_GPU) {
        return false;
    }
    if (input->data == NULL || input->buffer == NULL || !ggml_backend_buffer_is_host(input->buffer) ||
        !ggml_is_contiguous(input) || input_cpy->buffer == NULL) {
        return false;
    }
    const size_t nbytes = ggml_nbytes(input);
    const size_t max_arena = 16u * 1024 * 1024;
    if (nbytes == 0 || nbytes > max_arena / 4) {
        return false;
    }
    const size_t align = 256;
    const size_t start = (*off + align - 1) / align * align;
    if (start + nbytes > max_arena) {
        return false;
    }
    ggml_backend_buffer_t & arena = sched->wp_h2d_arena[split_backend_id];
    if (arena == NULL) {
        ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(split_backend->device);
        if (host_buft == NULL) {
            return false;
        }
        arena = ggml_backend_buft_alloc_buffer(host_buft, max_arena);
        if (arena == NULL) {
            return false;
        }
        sched->wp_h2d_arena_size[split_backend_id] = ggml_backend_buffer_get_size(arena);
    }
    if (start + nbytes > sched->wp_h2d_arena_size[split_backend_id]) {
        return false;
    }
    if (*off == 0 && sched->wp_h2d_dirty[split_backend_id]) {
        drain();
        sched->wp_h2d_dirty[split_backend_id] = false;
    }
    char * stage = (char *) ggml_backend_buffer_get_base(arena) + start;
    memcpy(stage, input->data, nbytes);
    ggml_backend_tensor_set_async(split_backend, input_cpy, stage, 0, nbytes);
    sched->wp_h2d_dirty[split_backend_id] = true;
    *off = start + nbytes;
    return true;
}

static bool ggml_backend_sched_is_host_weight(const struct ggml_tensor * t) {
    return t->buffer != NULL &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

// WP_DECODE_FEWER_SYNCS: true when the input copy of a GPU split will (very likely) take the stream-ordered async
// H2D path of the compute-splits loop: same preconditions as wp_sched_async_h2d (a failure there falls back to a path
// that settles the deferred sync first), restricted to non-weight host inputs (weights go through callback_copy).
static bool wp_sched_async_h2d_likely(ggml_backend_sched_t sched, int split_backend_id,
        struct ggml_tensor * input, const struct ggml_tensor * input_cpy) {
    if (!wp_sched_async_h2d_enabled() || sched->n_copies > 1 || (sched->callback_copy != NULL && ggml_backend_sched_is_host_weight(input))) {
        return false;
    }
    ggml_backend_t split_backend = sched->backends[split_backend_id];
    return split_backend->iface.set_tensor_async != NULL &&
        ggml_backend_dev_type(ggml_backend_get_device(split_backend)) == GGML_BACKEND_DEVICE_TYPE_GPU &&
        input->data != NULL && input->buffer != NULL && ggml_backend_buffer_is_host(input->buffer) &&
        !ggml_backend_sched_is_host_weight(input) && ggml_is_contiguous(input) && input_cpy->buffer != NULL &&
        ggml_backend_sched_get_tensor_backend(sched, input) != split_backend;
}

// the inputs of the next split that are computed on the backend of this split before it, and copied to host memory,
// are copied before this split computes, so that the next split waits for these copies instead of this split
// e.g. a CPU split runs while a GPU split computes, if it reads only the results of the earlier splits
static void ggml_backend_sched_prefetch_inputs(ggml_backend_sched_t sched, int split_id) {
    sched->n_prefetched = 0;
    if (split_id + 1 >= sched->n_splits) {
        return;
    }
    struct ggml_backend_sched_split * split = &sched->splits[split_id];
    struct ggml_backend_sched_split * next  = &sched->splits[split_id + 1];
    const int backend_id = split->backend_id;
    ggml_backend_t backend = sched->backends[backend_id];
    if (backend->iface.get_tensor_async == NULL) {
        return;
    }

    for (int i = 0; i < next->n_inputs && sched->n_prefetched < GGML_SCHED_MAX_SPLIT_INPUTS; i++) {
        struct ggml_tensor * input = next->inputs[i];
        if ((input->flags & GGML_TENSOR_FLAG_INPUT) || tensor_backend_id(input) != backend_id) {
            continue;
        }
        struct ggml_tensor * input_cpy = tensor_copy(input, next->backend_id, sched->cur_copy);
        if (input_cpy->buffer == NULL || !ggml_backend_buffer_is_host(input_cpy->buffer)) {
            continue;
        }

        // only results of earlier splits, the copy callback of this split runs later and can write other tensors (e.g. the MoE cache)
        const struct ggml_tensor * base = input->view_src ? input->view_src : input;
        if (base->buffer == NULL || ggml_backend_buffer_get_usage(base->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            continue;
        }

        // not if this split computes or writes the input
        bool written = false;
        for (int j = 0; j < split->graph.n_nodes && !written; j++) {
            const struct ggml_tensor * node = split->graph.nodes[j];
            written = !ggml_is_view_op(node->op) && (node == base || node->view_src == base);
        }
        if (written) {
            continue;
        }

        if (!sched->prefetch_tried[backend_id]) {
            sched->prefetch_tried[backend_id]  = true;
            sched->prefetch_events[backend_id] = ggml_backend_event_new(backend->device);
        }
        if (sched->prefetch_events[backend_id] == NULL) {
            return;
        }

        ggml_backend_tensor_get_async(backend, input, input_cpy->data, 0, ggml_nbytes(input));
        sched->prefetched[sched->n_prefetched++] = input;
    }

    if (sched->n_prefetched > 0) {
        sched->prefetch_split      = split_id + 1;
        sched->prefetch_backend_id = backend_id;
        ggml_backend_event_record(sched->prefetch_events[backend_id], backend);
    }
}

// true if input was prefetched by ggml_backend_sched_prefetch_inputs() before the previous split
// (then the copy is already in flight and only has to be waited for)
static bool ggml_backend_sched_input_prefetched(ggml_backend_sched_t sched, const struct ggml_backend_sched_split * split, const struct ggml_tensor * input) {
    if (sched->n_prefetched == 0 || split != &sched->splits[sched->prefetch_split]) {
        return false;
    }
    for (int i = 0; i < sched->n_prefetched; i++) {
        if (sched->prefetched[i] == input) {
            ggml_backend_event_synchronize(sched->prefetch_events[sched->prefetch_backend_id]);
            return true;
        }
    }
    return false;
}


// true if a source of the split's nodes is placed on backend_id, i.e. the split may read that backend's outputs
// in place (no input copy, hence no event wait) and therefore depends on its async work
static bool wp_sched_split_reads_backend(ggml_backend_sched_t sched, const struct ggml_backend_sched_split * split, int backend_id) {
    for (int i = 0; i < split->graph.n_nodes; ++i) {
        const struct ggml_tensor * node = split->graph.nodes[i];
        if (node == NULL || ggml_is_view_op(node->op)) {   // view ops run no kernel and read nothing
            continue;
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            struct ggml_tensor * src = node->src[j];
            if (src != NULL && sched->hv_tensor_backend_ids[hash_id(src)] == backend_id) {
                return true;
            }
        }
    }
    return false;
}

// true if a node of the split reads, in place, a non-weight tensor whose memory is of buffer type buft -- the only way a
// split on another backend can still be using memory that the allocator may hand to a split allocating from buft
static const struct ggml_tensor * wp_dbg_hit_node = nullptr, * wp_dbg_hit_src = nullptr;   // debug: last offending pair
static bool wp_sched_split_reads_buft(const struct ggml_backend_sched_split * split, ggml_backend_buffer_type_t buft) {
    for (int i = 0; i < split->graph.n_nodes; ++i) {
        const struct ggml_tensor * node = split->graph.nodes[i];
        if (node == NULL || ggml_is_view_op(node->op)) {   // view ops run no kernel and read nothing
            continue;
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            const struct ggml_tensor * base = src->view_src ? src->view_src : src;
            if (base->buffer != NULL && ggml_backend_buffer_get_usage(base->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                ggml_backend_buffer_get_type(base->buffer) == buft) {
                wp_dbg_hit_node = node; wp_dbg_hit_src = src;
                return true;
            }
        }
    }
    return false;
}

template<bool collect_split_stats>
struct ggml_backend_sched_compute_runner {
    ggml_backend_sched_t sched;
    wp_sched_split_stats split_stats = {};
    int prev_backend_id = -1;
    int unsynced_backend_id = -1;

    explicit ggml_backend_sched_compute_runner(ggml_backend_sched_t sched) : sched(sched) {
        if constexpr (collect_split_stats) {
            split_stats.n_splits = sched->n_splits;
        }
    }

    // User-input copies. ggml_backend_tensor_copy() lands in the buffer's
    // synchronous set_tensor (on CUDA/HIP a null-stream cudaMemcpy), which on
    // ROCm waits for the whole device to drain: with the rolling TP loop that
    // was a 1.2 s stall per slot boundary followed by ~30 ms of host work with
    // an empty GPU (TPPHASE prepare_meta, 2026-09-17). With n_copies > 1 the
    // user's data is consumed immediately into a pinned host staging slot
    // (one per copy index, protected by the same completion event that guards
    // input_cpy) and the H2D copy goes async on the split backend's own
    // stream, so it queues behind the in-flight graphs instead of draining
    // them. WP_SCHED_SYNC_INPUTS=1 restores the synchronous copy for A/B.
    size_t staging_used = 0;
    size_t h2d_off = 0; // wp_sched_async_h2d arena cursor, restarts per compute (runner is per compute)

    bool stage_user_input(int split_backend_id, const struct ggml_tensor * input, struct ggml_tensor * input_cpy) {
        static const bool disabled = getenv("WP_SCHED_SYNC_INPUTS") != NULL;
        ggml_backend_t split_backend = sched->backends[split_backend_id];
        if (disabled || sched->n_copies <= 1 || split_backend->iface.set_tensor_async == NULL) {
            return false;
        }
        if (!ggml_is_contiguous(input) || input->data == NULL || input->buffer == NULL || !ggml_backend_buffer_is_host(input->buffer)) {
            return false;
        }
        static const bool dbg = getenv("WP_TP_PHASE") != NULL;
        const int64_t d0 = dbg ? ggml_time_us() : 0;
        // host-side wait for the graph that last used copy index cur_copy: it
        // is what makes staging[cur_copy] and input_cpy free to overwrite
        sync_backend(split_backend_id);
        const int64_t d1 = dbg ? ggml_time_us() : 0;
        struct dbg_t { bool on; int64_t d0, d1; const ggml_tensor * in; ~dbg_t() { if (on) { const int64_t d2 = ggml_time_us(); if (d2 - d0 > 20000) fprintf(stderr, "TPPHASE stage %s sync_us=%lld copy_us=%lld\n", in->name, (long long) (d1 - d0), (long long) (d2 - d1)); } } } dbgg { dbg, d0, d1, input };
        const size_t nbytes = ggml_nbytes(input);
        if (nbytes == 0) {
            return true; // e.g. inp_out_ids with no outputs: nothing to copy, and the sync path would drain the device for it
        }
        const size_t align  = 256;
        const size_t off    = (staging_used + align - 1) / align * align;
        const int    c      = sched->cur_copy;
        if (sched->input_staging[c] == NULL || sched->input_staging_size[c] < off + nbytes) {
            ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(split_backend->device);
            if (host_buft == NULL) {
                return false;
            }
            // Grow (never shrink). The slot's previous contents are no longer
            // read: sync_backend() above waited for the graph that last used
            // this copy index. Keep headroom so regrowth is rare.
            const size_t want = (off + nbytes) * 2 + 1024 * 1024;
            ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(host_buft, want);
            if (buf == NULL) {
                return false;
            }
            if (sched->input_staging[c] != NULL) {
                ggml_backend_buffer_free(sched->input_staging[c]);
            }
            sched->input_staging[c]      = buf;
            sched->input_staging_size[c] = ggml_backend_buffer_get_size(buf);
        }
        char * stage = (char *) ggml_backend_buffer_get_base(sched->input_staging[c]) + off;
        memcpy(stage, input->data, nbytes);
        ggml_backend_tensor_set_async(split_backend, input_cpy, stage, 0, nbytes);
        staging_used = off + nbytes;
        return true;
    }

    void sync_backend(int backend_id) {
        if (backend_id < 0) {
            return;
        }
        uint64_t sync_start = 0;
        if constexpr (collect_split_stats) {
            sync_start = wp_sched_time_ns();
        }
        if (sched->events[backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_synchronize(sched->events[backend_id][sched->cur_copy]);
        } else {
            ggml_backend_synchronize(sched->backends[backend_id]);
        }
        if constexpr (collect_split_stats) {
            ++split_stats.n_sync_calls;
            split_stats.ns_sync_total += wp_sched_time_ns() - sync_start;
        }
    }

    void synchronize_backend(ggml_backend_t backend) {
        uint64_t sync_start = 0;
        if constexpr (collect_split_stats) {
            sync_start = wp_sched_time_ns();
        }
        ggml_backend_synchronize(backend);
        if constexpr (collect_split_stats) {
            ++split_stats.n_sync_calls;
            split_stats.ns_sync_total += wp_sched_time_ns() - sync_start;
        }
    }

    void synchronize_compute_stream(ggml_backend_t backend) {
        uint64_t sync_start = 0;
        if constexpr (collect_split_stats) {
            sync_start = wp_sched_time_ns();
        }
        if (!ggml_backend_cuda_synchronize_compute || !ggml_backend_cuda_synchronize_compute(backend)) {
            ggml_backend_synchronize(backend);
        }
        if constexpr (collect_split_stats) {
            ++split_stats.n_sync_calls;
            split_stats.ns_sync_total += wp_sched_time_ns() - sync_start;
        }
    }

    enum ggml_status prepare(int split_id) {
        struct ggml_backend_sched_split * split = &sched->splits[split_id];
        int split_backend_id = split->backend_id;
        ggml_backend_t split_backend = sched->backends[split_backend_id];
        bool split_backend_ready_for_input_copies = false;
        std::vector<ggml_backend_t> pending_d2h_sync;

        if constexpr (collect_split_stats) {
            if (prev_backend_id >= 0 && prev_backend_id != split_backend_id) {
                ++split_stats.n_backend_switches;
            }
        }

        // HIP graph capture needs an idle stream. Overlap wait with shexp, then
        // drain the GPU before the next split that actually uses that backend.
        // WP_WAIT_ZEROCOPY: a split that starts with GGML_OP_WAIT_ADD consumes the
        // host-folded partial straight from pinned memory (stream-ordered after the
        // in-flight shexp), so the drain is only needed for HIP graph capture.
        if (unsynced_backend_id >= 0 && split_backend_id == unsynced_backend_id) {
            // the deferred drain exists only so a HIP graph CAPTURE sees an idle stream: drain iff HIP graphs are on and
            // this split will capture (not replay). Previously gated on "split starts with WAIT_ADD" (old-layout proxy).
            if (wp_sched_hip_graphs_env() && !wp_sched_split_will_replay(sched->backends[split_backend_id], split)) {
                sync_backend(unsynced_backend_id);
            }
            unsynced_backend_id = -1;
        }

        // ensure the previous split's async work has completed before we start
        // this split, the allocator may have reused buffer regions across splits
        // (#26040). That reuse needs both splits to allocate from the same buffer
        // type (sched->bufts) and this split to read the previous backend's data.
        // Otherwise skip the blocking sync and defer the drain to the next split
        // on prev_backend_id (HIP graph capture needs an idle stream there).
        if (split->n_inputs == 0 && prev_backend_id >= 0 && prev_backend_id != split_backend_id) {
            if (sched->bufts[prev_backend_id] != sched->bufts[split_backend_id] &&
                !wp_sched_split_reads_backend(sched, split, prev_backend_id) &&
                !(split > sched->splits && wp_sched_split_reads_buft(split - 1, sched->bufts[split_backend_id])) &&   // nor prev reading ours in place
                (unsynced_backend_id < 0 || unsynced_backend_id == prev_backend_id)) {
                unsynced_backend_id = prev_backend_id;
            } else {
                if (wp_sched_split_dump_enabled()) {   // debug: why the 0-input cross-backend split syncs (runner path)
                    static int n_dbg = 0;
                    if (n_dbg++ < 12) {
                        fprintf(stderr, "[wp_sync_why/runner] split=%d same_buft=%d reads_prev=%d prev_reads_cur=%d pending=%d\n",
                            (int) (split - sched->splits), sched->bufts[prev_backend_id] == sched->bufts[split_backend_id],
                            wp_sched_split_reads_backend(sched, split, prev_backend_id),
                            split > sched->splits && wp_sched_split_reads_buft(split - 1, sched->bufts[split_backend_id]),
                            unsynced_backend_id >= 0 && unsynced_backend_id != prev_backend_id);
                    }
                }
                sync_backend(prev_backend_id);
                if (unsynced_backend_id == prev_backend_id) {
                    unsynced_backend_id = -1;
                }
            }
        }

        // copy the input tensors to the split backend
        static const bool tp_phase_dbg = getenv("WP_TP_PHASE") != NULL;
        char dbg_line[1024]; size_t dbg_len = 0; int64_t dbg_t0 = tp_phase_dbg ? ggml_time_us() : 0;
        dbg_line[0] = 0;
        // the weights in host memory are copied last, so that the copy callback can read the other inputs of the split
        for (int pass = 0; pass < 2; pass++) {
            if (pass == 1) {
                // after the copies of pass 0, which may read host memory reused by the copies of the next split
                // before the weights, whose copy callback may queue large uploads
                ggml_backend_sched_prefetch_inputs(sched, split_id);
            }
            for (int input_id = 0; input_id < split->n_inputs; input_id++) {
            if (ggml_backend_sched_is_host_weight(split->inputs[input_id]) != (pass == 1) ||
                !sched->hv_tensor_requires_copy[hash_id(split->inputs[input_id])]) {
                continue;
            }
            // already copied by ggml_backend_sched_prefetch_inputs() during the previous split: wait for it only
            if (ggml_backend_sched_input_prefetched(sched, split, split->inputs[input_id])) {
                continue;
            }
            uint64_t copy_start;
            bool copy_pinned_d2h = false;
            bool copy_pageable_d2h = false;
            if constexpr (collect_split_stats) {
                copy_start = wp_sched_time_ns();
                ++split_stats.n_copy_tensors;
            }
            ggml_backend_t input_backend = ggml_backend_sched_get_tensor_backend(sched, split->inputs[input_id]);
            struct ggml_tensor * input = split->inputs[input_id];
            struct ggml_tensor * input_cpy = tensor_copy(input, split_backend_id, sched->cur_copy);
            const int64_t dbg_ti = tp_phase_dbg ? ggml_time_us() : 0;
            struct dbg_guard_t { bool on; int64_t t; const ggml_tensor * in; char * line; size_t * len; ggml_backend_t ib;
                ~dbg_guard_t() { if (on && *len < 900) *len += snprintf(line + *len, 1024 - *len, " %s[%s%s,%s]=%lld", in->name,
                    (in->flags & GGML_TENSOR_FLAG_INPUT) ? "I" : "-", (in->buffer && ggml_backend_buffer_is_host(in->buffer)) ? "h" : "d",
                    ggml_backend_name(ib), (long long) (ggml_time_us() - t)); } } dbg_guard { tp_phase_dbg, dbg_ti, input, dbg_line, &dbg_len, input_backend };

            if (input->flags & GGML_TENSOR_FLAG_INPUT) {
                // inputs from the user must be copied immediately to prevent the user overwriting the data before the copy is done
                if (!stage_user_input(split_backend_id, input, input_cpy)) {
                    sync_backend(split_backend_id);
                    ggml_backend_tensor_copy(input, input_cpy);
                }
            } else {
                // wait for the split backend to finish using the input before overwriting it
                if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                    uint64_t event_wait_start;
                    if constexpr (collect_split_stats) {
                        event_wait_start = wp_sched_time_ns();
                    }
                    ggml_backend_event_wait(split_backend, sched->events[split_backend_id][sched->cur_copy]);
                    if constexpr (collect_split_stats) {
                        ++split_stats.n_event_waits;
                        split_stats.ns_event_wait_total += wp_sched_time_ns() - event_wait_start;
                    }
                } else if (!split_backend_ready_for_input_copies &&
                           !(wp_sched_xgpu_no_drain() && input_backend != split_backend &&
                             ggml_backend_dev_type(ggml_backend_get_device(input_backend)) == GGML_BACKEND_DEVICE_TYPE_GPU &&
                             ggml_backend_dev_type(ggml_backend_get_device(split_backend)) == GGML_BACKEND_DEVICE_TYPE_GPU)) {
                    synchronize_backend(split_backend);
                    split_backend_ready_for_input_copies = true;
                } else if constexpr (collect_split_stats) {
                    ++split_stats.n_syncs_elided;
                }

                // the copy callback (set by the user) may copy only part of a host weight, e.g. the used MoE experts
                // (selective expert copying moved out of the scheduler upstream, #29943)
                if (sched->callback_copy != NULL && ggml_backend_sched_is_host_weight(input) &&
                    sched->callback_copy(split_backend, input, input_cpy, &split->graph, sched->callback_copy_user_data)) {
                    // copied by the callback
                } else {
                    // try async copy, but if not possible, we can still use a sync copy without synchronizing the dst backend, since we handle the synchronization here with multiple copies and events
                    // TODO: add public function to facilitate this, since applications do not have direct access to the backend interface
                    // WP_SCHED_COPY_DEBUG only -- see wp_sched_copy_debug_enabled().
                    // The cached flag is checked first so the strstr() (and, on a
                    // match, the synchronize + device reads + fprintf) is entirely
                    // absent from the default per-split-input hot path.
                    bool dbg = wp_sched_copy_debug_enabled() &&
                               input && input->name[0] && strstr(input->name, "token_embd") != nullptr;
                    if (dbg) {
                        fprintf(stderr, "[sched_copy] %s ENTER: src data=%p buf=%p host=%d -> dst data=%p buf=%p host=%d size=%zu\n",
                                input->name, input->data, (void*)input->buffer,
                                input->buffer ? (int)ggml_backend_buffer_is_host(input->buffer) : -1,
                                input_cpy->data, (void*)input_cpy->buffer,
                                input_cpy->buffer ? (int)ggml_backend_buffer_is_host(input_cpy->buffer) : -1,
                                ggml_nbytes(input));
                    }
                    if (wp_sched_copy_to_pinned_host_async(input_backend, input, input_cpy)) {
                        ggml_backend_tensor_get_async(input_backend, input, input_cpy->data, 0, ggml_nbytes(input));
                        if (wp_sched_single_d2h_sync_enabled()) {
                            // deferred: one sync after the input loop (consumer is a
                            // CPU split that only runs after prepare returns)
                            if (std::find(pending_d2h_sync.begin(), pending_d2h_sync.end(), input_backend) == pending_d2h_sync.end()) {
                                pending_d2h_sync.push_back(input_backend);
                            }
                        } else {
                            synchronize_compute_stream(input_backend);
                        }
                        copy_pinned_d2h = true;
                        if constexpr (collect_split_stats) {
                            ++split_stats.n_syncs_elided;
                        }
                    } else if (wp_sched_async_h2d_enabled() && input->buffer != NULL && ggml_backend_buffer_is_host(input->buffer) &&
                               (synchronize_backend(input_backend),
                                wp_sched_async_h2d(sched, split_backend_id, input, input_cpy, &h2d_off,
                                                   [&] { synchronize_compute_stream(split_backend); }))) {
                        // CPU-split output -> GPU split: pinned staging + async H2D on
                        // the consumer's stream (see wp_sched_async_h2d)
                        if constexpr (collect_split_stats) {
                            ++split_stats.n_copy_async_h2d;
                            ++split_stats.n_syncs_elided;
                        }
                    } else if (input->buffer != NULL && ggml_backend_buffer_is_host(input->buffer) &&
                               (synchronize_backend(input_backend), stage_user_input(split_backend_id, input, input_cpy))) {
                        // host-resident input (e.g. produced by a CPU split): staged
                        // through pinned memory and copied on the split backend's own
                        // stream instead of the synchronous tensor_copy -- see
                        // stage_user_input
                    } else if (!split_backend->iface.cpy_tensor_async || !split_backend->iface.cpy_tensor_async(input_backend, split_backend, input, input_cpy)) {
                        if (dbg) fprintf(stderr, "[sched_copy] %s: SYNC path\n", input->name);
                        synchronize_backend(input_backend);
                        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                            sync_backend(split_backend_id);
                        } else if constexpr (collect_split_stats) {
                            ++split_stats.n_syncs_elided;
                        }
                        ggml_backend_tensor_copy(input, input_cpy);
                        copy_pageable_d2h =
                            ggml_backend_dev_type(ggml_backend_get_device(input_backend)) == GGML_BACKEND_DEVICE_TYPE_GPU &&
                            ggml_backend_dev_type(ggml_backend_get_device(split_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU &&
                            !wp_sched_copy_uses_pinned_host(input_backend, input, input_cpy);
                    } else if (dbg) {
                        fprintf(stderr, "[sched_copy] %s: ASYNC submitted\n", input->name);
                    }
                    if (dbg) {
                        synchronize_backend(split_backend);
                        unsigned char sb[16] = {0}, db[16] = {0};
                        ggml_backend_tensor_get(input,     sb, 0, 16);
                        ggml_backend_tensor_get(input_cpy, db, 0, 16);
                        fprintf(stderr, "[sched_copy] %s SRC:", input->name);
                        for (int i = 0; i < 16; ++i) fprintf(stderr, " %02x", sb[i]);
                        fprintf(stderr, "\n[sched_copy] %s DST:", input->name);
                        for (int i = 0; i < 16; ++i) fprintf(stderr, " %02x", db[i]);
                        fprintf(stderr, "\n");
                    }
                }
            }
            if constexpr (collect_split_stats) {
                const uint64_t copy_elapsed = wp_sched_time_ns() - copy_start;
                split_stats.ns_copy_total += copy_elapsed;
                if (copy_pinned_d2h) {
                    ++split_stats.n_copy_pinned_d2h;
                    split_stats.ns_copy_pinned_d2h += copy_elapsed;
                }
                if (copy_pageable_d2h) {
                    ++split_stats.n_copy_pageable_d2h;
                    split_stats.ns_copy_pageable_d2h += copy_elapsed;
                }
            }
            }
        }

        for (ggml_backend_t pending : pending_d2h_sync) {
            synchronize_compute_stream(pending);
        }
        pending_d2h_sync.clear();

        if (tp_phase_dbg && ggml_time_us() - dbg_t0 > 30000) {
            fprintf(stderr, "TPPHASE prepare split=%d backend=%s total_us=%lld inputs:%s\n", split_id, ggml_backend_name(split_backend),
                    (long long) (ggml_time_us() - dbg_t0), dbg_line);
        }

        // Complete deferred HIP multi-input stages after all split inputs are
        // queued and BEFORE eval_cb / graph_compute (WP ensure must see staged
        // activations). No-op when weak symbol is absent or batch is empty.
        if (ggml_backend_cuda_xdev_batch_flush) {
            ggml_backend_cuda_xdev_batch_flush();
        }


        return GGML_STATUS_SUCCESS;
    }

    enum ggml_status compute_one(int split_id) {
        struct ggml_backend_sched_split * split = &sched->splits[split_id];
        const int split_backend_id = split->backend_id;
        ggml_backend_t split_backend = sched->backends[split_backend_id];
        if (sched->callback_split) {
            sched->callback_split(ggml_backend_name(split_backend), &split->graph,
                                  split_id, sched->n_splits, true,
                                  sched->callback_split_user_data);
        }

        if (!sched->callback_eval) {
            bool measure_graph_entry = false;
            uint64_t graph_entry_start;
            if constexpr (collect_split_stats) {
                measure_graph_entry = ggml_backend_dev_type(ggml_backend_get_device(split_backend)) != GGML_BACKEND_DEVICE_TYPE_CPU;
                if (measure_graph_entry) {
                    graph_entry_start = wp_sched_time_ns();
                }
            }
            enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);
            if constexpr (collect_split_stats) {
                if (measure_graph_entry) {
                    ++split_stats.n_graph_entries;
                    split_stats.ns_graph_entry_total += wp_sched_time_ns() - graph_entry_start;
                }
            }
            if (ec != GGML_STATUS_SUCCESS) {
                return ec;
            }
        } else {
            // similar to ggml_backend_compare_graph_backend
            for (int j0 = 0; j0 < split->graph.n_nodes; j0++) {
                struct ggml_tensor * t = split->graph.nodes[j0];

                // check if the user needs data from this node
                bool need = sched->callback_eval(t, true, sched->callback_eval_user_data);

                int j1 = j0;

                // determine the range [j0, j1] of nodes that can be computed together
                while (!need && j1 < split->graph.n_nodes - 1) {
                    t = split->graph.nodes[++j1];
                    need = sched->callback_eval(t, true, sched->callback_eval_user_data);
                }

                struct ggml_cgraph gv = ggml_graph_view(&split->graph, j0, j1 + 1);

                enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &gv);
                if (ec != GGML_STATUS_SUCCESS) {
                    return ec;
                }

                // TODO: pass backend to the callback, then the user can decide if they want to synchronize
                synchronize_backend(split_backend);

                if (need && !sched->callback_eval(t, false, sched->callback_eval_user_data)) {
                    break;
                }

                j0 = j1;
            }
        }

        if (sched->callback_split) {
            sched->callback_split(ggml_backend_name(split_backend), &split->graph,
                                  split_id, sched->n_splits, false,
                                  sched->callback_split_user_data);
        }

        // record the event of this split
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_record(sched->events[split_backend_id][sched->cur_copy], split_backend);
        }

        prev_backend_id = split_backend_id;

        return GGML_STATUS_SUCCESS;
    }

    enum ggml_status compute_pair(ggml_backend_sched_compute_runner & other, int split_id) {
        struct ggml_backend_sched_split * split = &sched->splits[split_id];
        struct ggml_backend_sched_split * split_other = &other.sched->splits[split_id];
        ggml_backend_t backend = sched->backends[split->backend_id];
        ggml_backend_t backend_other = other.sched->backends[split_other->backend_id];
        const bool can_pair = sched->callback_eval == nullptr && sched->callback_split == nullptr &&
            other.sched->callback_eval == nullptr && other.sched->callback_split == nullptr &&
            backend == backend_other && ggml_backend_is_meta(backend) &&
            ggml_backend_meta_overlap_enabled(backend);

        if (!can_pair) {
            const enum ggml_status status = compute_one(split_id);
            return status == GGML_STATUS_SUCCESS ? other.compute_one(split_id) : status;
        }

        bool measure_graph_entry = false;
        uint64_t graph_entry_start = 0;
        if constexpr (collect_split_stats) {
            measure_graph_entry = ggml_backend_dev_type(ggml_backend_get_device(backend)) != GGML_BACKEND_DEVICE_TYPE_CPU;
            if (measure_graph_entry) {
                graph_entry_start = wp_sched_time_ns();
            }
        }
        const enum ggml_status status = ggml_backend_meta_graph_compute_pair(
                backend, &split->graph, &split_other->graph);
        if constexpr (collect_split_stats) {
            if (measure_graph_entry) {
                split_stats.n_graph_entries += 2;
                split_stats.ns_graph_entry_total += wp_sched_time_ns() - graph_entry_start;
            }
        }
        if (status != GGML_STATUS_SUCCESS) {
            return status;
        }

        if (sched->events[split->backend_id][sched->cur_copy] != nullptr) {
            ggml_backend_event_record(sched->events[split->backend_id][sched->cur_copy], backend);
        }
        if (other.sched->events[split_other->backend_id][other.sched->cur_copy] != nullptr) {
            ggml_backend_event_record(other.sched->events[split_other->backend_id][other.sched->cur_copy], backend_other);
        }
        prev_backend_id = split->backend_id;
        other.prev_backend_id = split_other->backend_id;
        return GGML_STATUS_SUCCESS;
    }

    void finish() {
        if constexpr (collect_split_stats) {
            wp_sched_split_stats_add(split_stats);
        }
    }
};

// ---- WP_SPLIT_TRACE (default OFF) ------------------------------------------
// Per-split timeline of the single-schedule path (ggml_backend_sched_compute_splits
// -> ggml_backend_sched_compute_splits_impl). The pair/meta runner
// (ggml_backend_sched_compute_runner) is NOT instrumented: it is only used by
// ggml_backend_sched_graph_compute_async_pair and the meta overlap API.
//
// WP_SPLIT_TRACE=1 enables it (read once, cached). Records go into a preallocated
// ring: no I/O on the hot path. The ring is written as TSV at graph end every 16
// graphs, when the ring is full, and at process exit. Output file:
// WP_SPLIT_TRACE_FILE (default /tmp/wp-split-trace.<pid>.tsv). Timestamps are
// CLOCK_MONOTONIC ns; each graph has one G row with a CLOCK_REALTIME anchor.
// Row kinds: graph (G), split (S), event (E: sync / copy / wait leaf, attributed
// to the split via graph_seq+split). E rows are leaves, so durations do not nest.

enum wp_st_kind : uint8_t { WP_ST_GRAPH = 0, WP_ST_SPLIT = 1, WP_ST_EVENT = 2 };

enum wp_st_ev : uint8_t {
    WP_STE_NONE            = 0,
    WP_STE_SYNC_PREV       = 1,  // S: top-of-split sync_backend(previous split backend)
    WP_STE_SYNC_UNSYNCED   = 2,  // S: top-of-split drain of a deferred (unsynced) backend
    WP_STE_DEFER_UNSYNCED  = 3,  // S: dispatch-wait split, drain deferred to the next split
    WP_STE_ELIDED_WAITADD  = 4,  // S: drain skipped (split starts with WAIT_ADD)
    WP_STE_SYNC_EVENT      = 5,  // E: sync_backend in input path (event sync)
    WP_STE_SYNC_BACKEND    = 6,  // E: synchronize_backend (full ggml_backend_synchronize)
    WP_STE_SYNC_STREAM     = 7,  // E: synchronize_compute_stream
    WP_STE_D2H_PENDING     = 8,  // E: deferred pinned-D2H stream sync before launch
    WP_STE_EVENT_WAIT      = 9,  // E: ggml_backend_event_wait (GPU-side, host call time)
    WP_STE_COPY_BLOCK      = 10, // E: ggml_backend_tensor_copy (blocking)
    WP_STE_COPY_D2H_ASYNC  = 11, // E: ggml_backend_tensor_get_async (pinned D2H submit)
    WP_STE_COPY_XFER_ASYNC = 12, // E: iface.cpy_tensor_async submit
    WP_STE_XDEV_FLUSH      = 13, // E: ggml_backend_cuda_xdev_batch_flush
};

static const char * const wp_st_ev_names[] = {
    "-", "sync_prev", "sync_unsynced", "defer_unsynced", "elided_waitadd", "sync_event",
    "sync_backend", "sync_compute_stream", "d2h_pending_sync", "event_wait", "copy_blocking",
    "copy_d2h_async", "copy_xfer_async", "xdev_flush",
};

struct wp_st_rec {
    uint64_t    t[4];          // S: begin, sync_done, inputs_done, launch_done; E: [0]=start [1]=end; G: [0]=mono [1]=realtime
    uint64_t    sched;
    uint32_t    graph_seq;
    int32_t     split;
    int32_t     n_splits;
    int32_t     n_nodes;
    int32_t     layer_first;
    int32_t     layer_last;
    int32_t     aux;           // E: backend id or input index; S/G: -1
    uint8_t     kind;
    uint8_t     event;
    const char * op_first;
    const char * op_last;
    char        backend[16];
    char        name_first[40];
    char        name_last[40];
};

struct wp_st_cur {
    uint32_t graph_seq;
    uint64_t sched;
    int32_t  split;
};

struct wp_st_state {
    wp_st_rec * ring;
    size_t      cap;
    size_t      n;
    FILE *      f;
    uint32_t    graph_seq;
    char        path[512];
};

static wp_st_state g_wp_st = {};

static uint64_t wp_st_now(void) {
#ifdef _WIN32
    return (uint64_t) ggml_time_us() * 1000;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
#endif
}

static uint64_t wp_st_realtime_ns(void) {
#ifdef _WIN32
    return 0;
#else
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
#endif
}

static const char * wp_st_s(const char * s) {
    return (s != nullptr && s[0] != '\0') ? s : "-";
}

static void wp_st_flush(void) {
    if (g_wp_st.ring == nullptr || g_wp_st.n == 0) {
        return;
    }
    if (g_wp_st.f == nullptr) {
        g_wp_st.f = fopen(g_wp_st.path, "w");
        if (g_wp_st.f == nullptr) {
            g_wp_st.n = 0;
            return;
        }
        setvbuf(g_wp_st.f, nullptr, _IOFBF, 1 << 20);
        fputs("kind\tgraph_seq\tsched\tsplit\tn_splits\tbackend\tn_nodes\tlayer_first\top_first\tname_first"
              "\tlayer_last\top_last\tname_last\tevent\tt_begin_ns\tt_sync_done_ns\tt_inputs_done_ns"
              "\tt_launch_done_ns\tt_end_ns\taux\trealtime_anchor_ns\n", g_wp_st.f);
    }
    FILE * f = g_wp_st.f;
    for (size_t i = 0; i < g_wp_st.n; ++i) {
        const wp_st_rec & r = g_wp_st.ring[i];
        if (r.kind == WP_ST_GRAPH) {
            fprintf(f, "graph\t%u\t%llx\t-1\t%d\t-\t0\t-1\t-\t-\t-1\t-\t-\t-\t%llu\t0\t0\t0\t0\t-1\t%llu\n",
                    r.graph_seq, (unsigned long long) r.sched, r.n_splits,
                    (unsigned long long) r.t[0], (unsigned long long) r.t[1]);
        } else if (r.kind == WP_ST_SPLIT) {
            fprintf(f, "split\t%u\t%llx\t%d\t%d\t%s\t%d\t%d\t%s\t%s\t%d\t%s\t%s\t%s\t%llu\t%llu\t%llu\t%llu\t0\t-1\t0\n",
                    r.graph_seq, (unsigned long long) r.sched, r.split, r.n_splits,
                    wp_st_s(r.backend), r.n_nodes, r.layer_first, wp_st_s(r.op_first), wp_st_s(r.name_first),
                    r.layer_last, wp_st_s(r.op_last), wp_st_s(r.name_last), wp_st_ev_names[r.event],
                    (unsigned long long) r.t[0], (unsigned long long) r.t[1],
                    (unsigned long long) r.t[2], (unsigned long long) r.t[3]);
        } else {
            fprintf(f, "event\t%u\t%llx\t%d\t0\t-\t0\t-1\t-\t-\t-1\t-\t-\t%s\t%llu\t0\t0\t0\t%llu\t%d\t0\n",
                    r.graph_seq, (unsigned long long) r.sched, r.split, wp_st_ev_names[r.event],
                    (unsigned long long) r.t[0], (unsigned long long) r.t[1], r.aux);
        }
    }
    g_wp_st.n = 0;
}

static void wp_st_atexit(void) {
    wp_st_flush();
    if (g_wp_st.f != nullptr) {
        fclose(g_wp_st.f);
        g_wp_st.f = nullptr;
    }
}

static wp_st_rec * wp_st_next(void) {
    if (g_wp_st.n == g_wp_st.cap) {
        wp_st_flush(); // ring full: the only I/O this path can do
    }
    wp_st_rec * r = &g_wp_st.ring[g_wp_st.n++];
    memset(r, 0, sizeof(*r));
    r->layer_first = -1;
    r->layer_last  = -1;
    r->aux         = -1;
    return r;
}

static bool wp_split_trace_enabled(void) {
    static const int on = []() {
        const char * e = getenv("WP_SPLIT_TRACE");
        if (e == nullptr || e[0] == '\0' || strcmp(e, "0") == 0) {
            return 0;
        }
        const char * p = getenv("WP_SPLIT_TRACE_FILE");
        if (p != nullptr && p[0] != '\0') {
            snprintf(g_wp_st.path, sizeof(g_wp_st.path), "%s", p);
        } else {
            snprintf(g_wp_st.path, sizeof(g_wp_st.path), "/tmp/wp-split-trace.%d.tsv", (int) wp_st_getpid());
        }
        g_wp_st.cap  = (size_t) 1 << 17;
        g_wp_st.ring = (wp_st_rec *) malloc(g_wp_st.cap * sizeof(wp_st_rec));
        if (g_wp_st.ring == nullptr) {
            return 0;
        }
        atexit(wp_st_atexit);
        return 1;
    }();
    return on != 0;
}

// Layer tag: trailing "-<int>" of a tensor name, -1 if none. wp_spine_dispatch_issue
// names carry "-<layer>-<chunk>", so their layer is the first integer.
static int32_t wp_st_layer_tag(const char * name) {
    if (strncmp(name, "wp_spine_dispatch_issue-", 24) == 0) {
        return atoi(name + 24);
    }
    const char * d = strrchr(name, '-');
    if (d == nullptr || d[1] == '\0') {
        return -1;
    }
    for (const char * p = d + 1; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            return -1;
        }
    }
    return atoi(d + 1);
}

static void wp_st_graph_rec(const wp_st_cur & c, int n_splits) {
    wp_st_rec * r = wp_st_next();
    r->kind     = WP_ST_GRAPH;
    r->graph_seq = c.graph_seq;
    r->sched    = c.sched;
    r->n_splits = n_splits;
    r->split    = -1;
    r->t[0]     = wp_st_now();
    r->t[1]     = wp_st_realtime_ns();
}

static void wp_st_event_rec(const wp_st_cur & c, uint8_t ev, uint64_t t0, uint64_t t1, int32_t aux) {
    wp_st_rec * r = wp_st_next();
    r->kind      = WP_ST_EVENT;
    r->event     = ev;
    r->graph_seq = c.graph_seq;
    r->sched     = c.sched;
    r->split     = c.split;
    r->t[0]      = t0;
    r->t[1]      = t1;
    r->aux       = aux;
}

static void wp_st_split_rec(const wp_st_cur & c, const struct ggml_backend_sched_split * split, int n_splits,
                            ggml_backend_t backend, uint8_t top_sync,
                            uint64_t t_begin, uint64_t t_sync, uint64_t t_inputs, uint64_t t_launch) {
    wp_st_rec * r = wp_st_next();
    r->kind      = WP_ST_SPLIT;
    r->event     = top_sync;
    r->graph_seq = c.graph_seq;
    r->sched     = c.sched;
    r->split     = c.split;
    r->n_splits  = n_splits;
    r->n_nodes   = split->graph.n_nodes;
    r->t[0] = t_begin;
    r->t[1] = t_sync;
    r->t[2] = t_inputs;
    r->t[3] = t_launch;
    snprintf(r->backend, sizeof(r->backend), "%s", ggml_backend_name(backend));
    for (int i = 0; i < split->graph.n_nodes; ++i) {
        const struct ggml_tensor * node = split->graph.nodes[i];
        if (node == nullptr || ggml_is_view_op(node->op)) {
            continue;
        }
        r->op_first = ggml_op_name(node->op);
        snprintf(r->name_first, sizeof(r->name_first), "%s", node->name);
        r->layer_first = wp_st_layer_tag(node->name);
        break;
    }
    for (int i = split->graph.n_nodes - 1; i >= 0; --i) {
        const struct ggml_tensor * node = split->graph.nodes[i];
        if (node == nullptr || ggml_is_view_op(node->op)) {
            continue;
        }
        r->op_last = ggml_op_name(node->op);
        snprintf(r->name_last, sizeof(r->name_last), "%s", node->name);
        r->layer_last = wp_st_layer_tag(node->name);
        break;
    }
}

// WP_SPINE_SPAN_TRACE hook (ggml_backend_sched_set_span_hook). Set once before compute starts.
static ggml_backend_sched_span_hook_t g_sched_span_hook = nullptr;

void ggml_backend_sched_set_span_hook(ggml_backend_sched_span_hook_t hook) {
    g_sched_span_hook = hook;
}

static inline void ggml_sched_span(int ev, int split_id, int n_splits, ggml_backend_t backend) {
    if (g_sched_span_hook != nullptr) {
        const int is_gpu = backend != nullptr &&
                           ggml_backend_dev_type(ggml_backend_get_device(backend)) != GGML_BACKEND_DEVICE_TYPE_CPU;
        g_sched_span_hook(ev, split_id, n_splits, is_gpu ? 1 : 0);
    }
}

template<bool collect_split_stats>
static enum ggml_status ggml_backend_sched_compute_splits_impl(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    struct ggml_backend_sched_split * splits = sched->splits;
    wp_sched_split_stats split_stats;
    if constexpr (collect_split_stats) {
        memset(&split_stats, 0, sizeof(split_stats));
        split_stats.n_splits = sched->n_splits;
    }

    int prev_backend_id = -1;
    int unsynced_backend_id = -1;
    int span_split = -1; // split id for the WP_SPINE_SPAN_TRACE sync events
    size_t h2d_off = 0; // wp_sched_async_h2d arena cursor, restarts per compute

    // GGML_SCHED_CPU_SPLIT_EVENT_SYNC: tensor -> id of the non-CPU split that computed it, this call only
    const bool split_event_sync = wp_sched_cpu_split_event_sync_enabled();
    std::unordered_map<const struct ggml_tensor *, int> split_producer;
    if (split_event_sync && sched->split_done_events_cap < sched->n_splits) {
        ggml_backend_event_t * evs = (ggml_backend_event_t *) realloc(sched->split_done_events, sched->n_splits * sizeof(ggml_backend_event_t));
        GGML_ASSERT(evs != NULL);
        for (int i = sched->split_done_events_cap; i < sched->n_splits; i++) {
            evs[i] = NULL;
        }
        sched->split_done_events = evs;
        sched->split_done_events_cap = sched->n_splits;
    }

    // WP_SPLIT_TRACE: one cached branch per call; every trace action below is
    // under `if (trace)`, so the default path is unchanged.
    const bool trace = wp_split_trace_enabled();
    wp_st_cur st = { 0, (uint64_t) (uintptr_t) sched, -1 };
    if (trace) {
        st.graph_seq = ++g_wp_st.graph_seq;
        wp_st_graph_rec(st, sched->n_splits);
    }
    auto trace_ev = [&](uint8_t ev, uint64_t t0, int32_t aux) {
        wp_st_event_rec(st, ev, t0, wp_st_now(), aux);
    };

    auto sync_backend = [&](int backend_id, uint8_t ev = WP_STE_SYNC_EVENT) {
        if (backend_id < 0) {
            return;
        }
        const ggml_host_phase_scope host_phase(GGML_HOST_PHASE_SPLIT_SYNC);
        uint64_t sync_start;
        if constexpr (collect_split_stats) {
            sync_start = wp_sched_time_ns();
        }
        const uint64_t tr_start = trace ? wp_st_now() : 0;
        ggml_sched_span(GGML_SCHED_SPAN_SYNC_BEGIN, span_split, sched->n_splits, sched->backends[backend_id]);
        if (sched->events[backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_synchronize(sched->events[backend_id][sched->cur_copy]);
        } else {
            ggml_backend_synchronize(sched->backends[backend_id]);
        }
        ggml_sched_span(GGML_SCHED_SPAN_SYNC_END, span_split, sched->n_splits, sched->backends[backend_id]);
        if (trace) {
            trace_ev(ev, tr_start, backend_id);
        }
        if constexpr (collect_split_stats) {
            ++split_stats.n_sync_calls;
            split_stats.ns_sync_total += wp_sched_time_ns() - sync_start;
        }
    };

    // User inputs (host buffers) go through a pinned staging slot and an async H2D on the split backend's own
    // stream instead of ggml_backend_tensor_copy, whose synchronous set_tensor (a null-stream cudaMemcpy on
    // CUDA/HIP) drains the device per input: ~25 us each on ROCm, ~22 per speculative-decode step. The backend
    // is synchronized once per compute before its first staged input -- that is what frees the staging slot
    // (and input_cpy) the previous compute's copies read. WP_SCHED_STAGE_INPUTS=0 restores the copy.
    int    staged_synced_backend = -1;
    size_t staging_used          = 0;
    auto stage_input = [&](int split_backend_id, const struct ggml_tensor * input, struct ggml_tensor * input_cpy) -> bool {
        static const bool on = [] { const char * e = getenv("WP_SCHED_STAGE_INPUTS"); return e == NULL || e[0] != '0'; }();
        ggml_backend_t split_backend = sched->backends[split_backend_id];
        if (!on || split_backend->iface.set_tensor_async == NULL || !ggml_is_contiguous(input) || input->data == NULL ||
                input->buffer == NULL || !ggml_backend_buffer_is_host(input->buffer) || input_cpy->buffer == NULL ||
                ggml_backend_buffer_is_host(input_cpy->buffer)) {
            return false;
        }
        const size_t nbytes = ggml_nbytes(input);
        if (staged_synced_backend != split_backend_id) {
            sync_backend(split_backend_id, WP_STE_SYNC_EVENT);
            staged_synced_backend = split_backend_id;
        }
        if (nbytes == 0) {
            return true;
        }
        const size_t align = 256;
        const size_t off   = (staging_used + align - 1) / align * align;
        const int    c     = sched->cur_copy;
        if (sched->input_staging[c] == NULL || sched->input_staging_size[c] < off + nbytes) {
            ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(split_backend->device);
            if (host_buft == NULL) {
                return false;
            }
            // grow (never shrink): the backend was synchronized above, so the old slot is no longer read; but
            // copies staged earlier in THIS compute may still be in flight from it, so wait for them first
            if (staging_used > 0) {
                ggml_backend_synchronize(split_backend);
            }
            ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(host_buft, (off + nbytes) * 2 + 1024 * 1024);
            if (buf == NULL) {
                return false;
            }
            if (sched->input_staging[c] != NULL) {
                ggml_backend_buffer_free(sched->input_staging[c]);
            }
            sched->input_staging[c]      = buf;
            sched->input_staging_size[c] = ggml_backend_buffer_get_size(buf);
        }
        char * stage = (char *) ggml_backend_buffer_get_base(sched->input_staging[c]) + off;
        memcpy(stage, input->data, nbytes);
        ggml_backend_tensor_set_async(split_backend, input_cpy, stage, 0, nbytes);
        staging_used = off + nbytes;
        return true;
    };

    auto synchronize_backend = [&](ggml_backend_t backend, uint8_t ev = WP_STE_SYNC_BACKEND) {
        const ggml_host_phase_scope host_phase(GGML_HOST_PHASE_SPLIT_SYNC);
        uint64_t sync_start;
        if constexpr (collect_split_stats) {
            sync_start = wp_sched_time_ns();
        }
        const uint64_t tr_start = trace ? wp_st_now() : 0;
        ggml_sched_span(GGML_SCHED_SPAN_SYNC_BEGIN, span_split, sched->n_splits, backend);
        ggml_backend_synchronize(backend);
        ggml_sched_span(GGML_SCHED_SPAN_SYNC_END, span_split, sched->n_splits, backend);
        if (trace) {
            trace_ev(ev, tr_start, -1);
        }
        if constexpr (collect_split_stats) {
            ++split_stats.n_sync_calls;
            split_stats.ns_sync_total += wp_sched_time_ns() - sync_start;
        }
    };

    auto synchronize_compute_stream = [&](ggml_backend_t backend, uint8_t ev = WP_STE_SYNC_STREAM) {
        const ggml_host_phase_scope host_phase(GGML_HOST_PHASE_SPLIT_SYNC);
        uint64_t sync_start;
        if constexpr (collect_split_stats) {
            sync_start = wp_sched_time_ns();
        }
        const uint64_t tr_start = trace ? wp_st_now() : 0;
        ggml_sched_span(GGML_SCHED_SPAN_SYNC_BEGIN, span_split, sched->n_splits, backend);
        if (!ggml_backend_cuda_synchronize_compute || !ggml_backend_cuda_synchronize_compute(backend)) {
            ggml_backend_synchronize(backend);
        }
        ggml_sched_span(GGML_SCHED_SPAN_SYNC_END, span_split, sched->n_splits, backend);
        if (trace) {
            trace_ev(ev, tr_start, -1);
        }
        if constexpr (collect_split_stats) {
            ++split_stats.n_sync_calls;
            split_stats.ns_sync_total += wp_sched_time_ns() - sync_start;
        }
    };

    for (int split_id = 0; split_id < sched->n_splits; split_id++) {
        struct ggml_backend_sched_split * split = &splits[split_id];
        int split_backend_id = split->backend_id;
        ggml_backend_t split_backend = sched->backends[split_backend_id];
        bool split_backend_ready_for_input_copies = false;
        std::vector<ggml_backend_t> pending_d2h_sync;
        // WP_DECODE_FEWER_SYNCS: the "input_cpy is free" sync was skipped for stream-ordered inputs; settle it before
        // any input that is NOT stream-ordered (callback copy, peer copy, blocking copy).
        bool ready_deferred = false;
        auto settle_ready = [&]() {
            if (ready_deferred) {
                ready_deferred = false;
                synchronize_backend(split_backend);
                split_backend_ready_for_input_copies = true;
            }
        };

        // WP_SPLIT_TRACE per-split timestamps (see wp_st_split_rec)
        uint64_t tr_begin = 0, tr_sync = 0, tr_inputs = 0, tr_launch = 0;
        uint8_t  tr_top_sync = WP_STE_NONE;
        st.split = split_id;
        span_split = split_id;
        ggml_sched_span(GGML_SCHED_SPAN_SPLIT_BEGIN, split_id, sched->n_splits, split_backend);
        if (trace) {
            tr_begin = wp_st_now();
        }

        if constexpr (collect_split_stats) {
            if (prev_backend_id >= 0 && prev_backend_id != split_backend_id) {
                ++split_stats.n_backend_switches;
            }
        }

        // HIP graph capture needs an idle stream. Overlap wait with shexp, then
        // drain the GPU before the next split that actually uses that backend.
        // WP_WAIT_ZEROCOPY: a split that starts with GGML_OP_WAIT_ADD consumes the
        // host-folded partial straight from pinned memory (stream-ordered after the
        // in-flight shexp), so the drain is only needed for HIP graph capture.
        if (unsynced_backend_id >= 0 && split_backend_id == unsynced_backend_id) {
            // drain iff HIP graphs are on and this split will capture (see the runner path above)
            if (wp_sched_hip_graphs_env() && !wp_sched_split_will_replay(split_backend, split)) {
                sync_backend(unsynced_backend_id, WP_STE_SYNC_UNSYNCED);
                tr_top_sync = WP_STE_SYNC_UNSYNCED;
            } else {
                tr_top_sync = WP_STE_ELIDED_WAITADD;
            }
            unsynced_backend_id = -1;
        }

        // ensure the previous split's async work has completed before we start
        // this split, the allocator may have reused buffer regions across splits
        // (#26040). That reuse needs both splits to allocate from the same buffer
        // type (sched->bufts) and this split to read the previous backend's data.
        // Otherwise skip the blocking sync and defer the drain to the next split
        // on prev_backend_id (HIP graph capture needs an idle stream there).
        if (split->n_inputs == 0 && prev_backend_id >= 0 && prev_backend_id != split_backend_id) {
            if (sched->bufts[prev_backend_id] != sched->bufts[split_backend_id] &&
                !wp_sched_split_reads_backend(sched, split, prev_backend_id) &&
                !(split > sched->splits && wp_sched_split_reads_buft(split - 1, sched->bufts[split_backend_id])) &&   // nor prev reading ours in place
                (unsynced_backend_id < 0 || unsynced_backend_id == prev_backend_id)) {
                unsynced_backend_id = prev_backend_id;
                tr_top_sync = WP_STE_DEFER_UNSYNCED;
            } else {
            if (wp_sched_split_dump_enabled()) {   // debug: why the 0-input cross-backend split syncs
                static int n_dbg = 0;
                if (n_dbg++ < 12) {
                    if (wp_dbg_hit_node) fprintf(stderr, "[wp_sync_why]   prev node %s (%s) reads %s (%s, view_src=%s)\n", wp_dbg_hit_node->name, ggml_op_name(wp_dbg_hit_node->op), wp_dbg_hit_src->name, ggml_op_name(wp_dbg_hit_src->op), wp_dbg_hit_src->view_src ? wp_dbg_hit_src->view_src->name : "-");
                    fprintf(stderr, "[wp_sync_why] split=%d prev=%s cur=%s same_buft=%d reads_prev=%d prev_reads_cur=%d pending=%d\n",
                        (int) (split - sched->splits), ggml_backend_name(sched->backends[prev_backend_id]), ggml_backend_name(split_backend),
                        sched->bufts[prev_backend_id] == sched->bufts[split_backend_id],
                        wp_sched_split_reads_backend(sched, split, prev_backend_id),
                        split > sched->splits && wp_sched_split_reads_buft(split - 1, sched->bufts[split_backend_id]),
                        unsynced_backend_id >= 0 && unsynced_backend_id != prev_backend_id);
                }
            }

                sync_backend(prev_backend_id, WP_STE_SYNC_PREV);
                tr_top_sync = WP_STE_SYNC_PREV;
                if (unsynced_backend_id == prev_backend_id) {
                    unsynced_backend_id = -1;
                }
            }
        }

        if (trace) {
            tr_sync = wp_st_now();
        }

        // copy the input tensors to the split backend
        // the weights in host memory are copied last, so that the copy callback can read the other inputs of the split
        for (int pass = 0; pass < 2; pass++) {
            if (pass == 1) {
                // after the copies of pass 0, which may read host memory reused by the copies of the next split
                // before the weights, whose copy callback may queue large uploads
                ggml_backend_sched_prefetch_inputs(sched, split_id);
            }
            for (int input_id = 0; input_id < split->n_inputs; input_id++) {
            if (ggml_backend_sched_is_host_weight(split->inputs[input_id]) != (pass == 1) ||
                !sched->hv_tensor_requires_copy[hash_id(split->inputs[input_id])]) {
                continue;
            }
            // already copied by ggml_backend_sched_prefetch_inputs() during the previous split: wait for it only
            if (ggml_backend_sched_input_prefetched(sched, split, split->inputs[input_id])) {
                continue;
            }
            uint64_t copy_start;
            bool copy_pinned_d2h = false;
            bool copy_pageable_d2h = false;
            if constexpr (collect_split_stats) {
                copy_start = wp_sched_time_ns();
                ++split_stats.n_copy_tensors;
            }
            ggml_backend_t input_backend = ggml_backend_sched_get_tensor_backend(sched, split->inputs[input_id]);
            struct ggml_tensor * input = split->inputs[input_id];
            struct ggml_tensor * input_cpy = tensor_copy(input, split_backend_id, sched->cur_copy);
            // WP_SPLIT_TRACE: time the async-copy submit; same predicate as before
            auto try_cpy_async = [&]() -> bool {
                settle_ready();
                if (!split_backend->iface.cpy_tensor_async) {
                    return false;
                }
                const uint64_t tr_cpy = trace ? wp_st_now() : 0;
                const bool ok = split_backend->iface.cpy_tensor_async(input_backend, split_backend, input, input_cpy);
                if (trace) {
                    trace_ev(WP_STE_COPY_XFER_ASYNC, tr_cpy, input_id);
                }
                return ok;
            };

            if (input->flags & GGML_TENSOR_FLAG_INPUT) {
                // inputs from the user must be copied immediately to prevent the user overwriting the data before the copy is done
                const uint64_t tr_copy = trace ? wp_st_now() : 0;
                if (!stage_input(split_backend_id, input, input_cpy)) {
                    sync_backend(split_backend_id, WP_STE_SYNC_EVENT);
                    ggml_backend_tensor_copy(input, input_cpy);
                }
                if (trace) {
                    trace_ev(WP_STE_COPY_BLOCK, tr_copy, input_id);
                }
            } else {
                // wait for the split backend to finish using the input before overwriting it
                if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                    uint64_t event_wait_start;
                    if constexpr (collect_split_stats) {
                        event_wait_start = wp_sched_time_ns();
                    }
                    const uint64_t tr_wait = trace ? wp_st_now() : 0;
                    ggml_backend_event_wait(split_backend, sched->events[split_backend_id][sched->cur_copy]);
                    if (trace) {
                        trace_ev(WP_STE_EVENT_WAIT, tr_wait, split_backend_id);
                    }
                    if constexpr (collect_split_stats) {
                        ++split_stats.n_event_waits;
                        split_stats.ns_event_wait_total += wp_sched_time_ns() - event_wait_start;
                    }
                } else if (!split_backend_ready_for_input_copies &&
                           !(wp_sched_xgpu_no_drain() && input_backend != split_backend &&
                             ggml_backend_dev_type(ggml_backend_get_device(input_backend)) == GGML_BACKEND_DEVICE_TYPE_GPU &&
                             ggml_backend_dev_type(ggml_backend_get_device(split_backend)) == GGML_BACKEND_DEVICE_TYPE_GPU)) {
                    if (wp_sched_fewer_syncs() && wp_sched_async_h2d_likely(sched, split_backend_id, input, input_cpy)) {
                        ready_deferred = true;   // settled lazily by the first non-stream-ordered input
                        if constexpr (collect_split_stats) {
                            ++split_stats.n_syncs_elided;
                        }
                    } else {
                        ready_deferred = false;
                        synchronize_backend(split_backend);
                        split_backend_ready_for_input_copies = true;
                    }
                } else if constexpr (collect_split_stats) {
                    ++split_stats.n_syncs_elided;
                }

                // the copy callback (set by the user) may copy only part of a host weight, e.g. the used MoE experts
                // (selective expert copying moved out of the scheduler upstream, #29943)
                // GGML_SCHED_CPU_SPLIT_EVENT_SYNC: CPU split reading a GPU-produced input waits on the producing split only
                ggml_backend_event_t producer_ev = NULL;
                if (split_event_sync && input_backend != split_backend &&
                        ggml_backend_dev_type(ggml_backend_get_device(split_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU &&
                        ggml_backend_dev_type(ggml_backend_get_device(input_backend)) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                    auto it = split_producer.find(input);
                    if (it != split_producer.end()) {
                        producer_ev = sched->split_done_events[it->second];
                    }
                }

                if (producer_ev != NULL) {
                    const uint64_t tr_copy = trace ? wp_st_now() : 0;
                    ggml_sched_span(GGML_SCHED_SPAN_SYNC_BEGIN, span_split, sched->n_splits, input_backend);
                    ggml_backend_event_synchronize(producer_ev);
                    ggml_sched_span(GGML_SCHED_SPAN_SYNC_END, span_split, sched->n_splits, input_backend);
                    // plain tensor copy: CUDA/HIP get_tensor copies on cudaStreamPerThread and waits only for that copy,
                    // whereas get_tensor_async would queue on the compute stream behind every later split
                    ggml_backend_tensor_copy(input, input_cpy);
                    if (trace) {
                        trace_ev(WP_STE_COPY_BLOCK, tr_copy, input_id);
                    }
                    copy_pageable_d2h =
                        ggml_backend_dev_type(ggml_backend_get_device(input_backend)) == GGML_BACKEND_DEVICE_TYPE_GPU &&
                        !wp_sched_copy_uses_pinned_host(input_backend, input, input_cpy);
                } else if (sched->callback_copy != NULL && ggml_backend_sched_is_host_weight(input) &&
                    (settle_ready(), true) &&
                    sched->callback_copy(split_backend, input, input_cpy, &split->graph, sched->callback_copy_user_data)) {
                    // copied by the callback
                } else {
                    // try async copy, but if not possible, we can still use a sync copy without synchronizing the dst backend, since we handle the synchronization here with multiple copies and events
                    // TODO: add public function to facilitate this, since applications do not have direct access to the backend interface
                    // WP_SCHED_COPY_DEBUG only -- see wp_sched_copy_debug_enabled().
                    // The cached flag is checked first so the strstr() (and, on a
                    // match, the synchronize + device reads + fprintf) is entirely
                    // absent from the default per-split-input hot path.
                    bool dbg = wp_sched_copy_debug_enabled() &&
                               input && input->name[0] && strstr(input->name, "token_embd") != nullptr;
                    if (dbg) {
                        fprintf(stderr, "[sched_copy] %s ENTER: src data=%p buf=%p host=%d -> dst data=%p buf=%p host=%d size=%zu\n",
                                input->name, input->data, (void*)input->buffer,
                                input->buffer ? (int)ggml_backend_buffer_is_host(input->buffer) : -1,
                                input_cpy->data, (void*)input_cpy->buffer,
                                input_cpy->buffer ? (int)ggml_backend_buffer_is_host(input_cpy->buffer) : -1,
                                ggml_nbytes(input));
                    }
                    if (wp_sched_copy_to_pinned_host_async(input_backend, input, input_cpy)) {
                        const uint64_t tr_d2h = trace ? wp_st_now() : 0;
                        ggml_backend_tensor_get_async(input_backend, input, input_cpy->data, 0, ggml_nbytes(input));
                        if (trace) {
                            trace_ev(WP_STE_COPY_D2H_ASYNC, tr_d2h, input_id);
                        }
                        if (wp_sched_single_d2h_sync_enabled()) {
                            // deferred: one sync after the input loop (consumer is a
                            // CPU split that only runs after prepare returns)
                            if (std::find(pending_d2h_sync.begin(), pending_d2h_sync.end(), input_backend) == pending_d2h_sync.end()) {
                                pending_d2h_sync.push_back(input_backend);
                            }
                        } else {
                            synchronize_compute_stream(input_backend);
                        }
                        copy_pinned_d2h = true;
                        if constexpr (collect_split_stats) {
                            ++split_stats.n_syncs_elided;
                        }
                    } else if (wp_sched_async_h2d_enabled() && input->buffer != NULL && ggml_backend_buffer_is_host(input->buffer) &&
                               (synchronize_backend(input_backend),
                                wp_sched_async_h2d(sched, split_backend_id, input, input_cpy, &h2d_off,
                                                   [&] { synchronize_compute_stream(split_backend); }))) {
                        // CPU-split output -> GPU split: pinned staging + async H2D on
                        // the consumer's stream (see wp_sched_async_h2d)
                        if constexpr (collect_split_stats) {
                            ++split_stats.n_copy_async_h2d;
                            ++split_stats.n_syncs_elided;
                        }
                    } else if (!try_cpy_async()) {
                        if (dbg) fprintf(stderr, "[sched_copy] %s: SYNC path\n", input->name);
                        synchronize_backend(input_backend);
                        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                            sync_backend(split_backend_id);
                        } else if constexpr (collect_split_stats) {
                            ++split_stats.n_syncs_elided;
                        }
                        const uint64_t tr_copy = trace ? wp_st_now() : 0;
                        ggml_backend_tensor_copy(input, input_cpy);
                        if (trace) {
                            trace_ev(WP_STE_COPY_BLOCK, tr_copy, input_id);
                        }
                        copy_pageable_d2h =
                            ggml_backend_dev_type(ggml_backend_get_device(input_backend)) == GGML_BACKEND_DEVICE_TYPE_GPU &&
                            ggml_backend_dev_type(ggml_backend_get_device(split_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU &&
                            !wp_sched_copy_uses_pinned_host(input_backend, input, input_cpy);
                    } else if (dbg) {
                        fprintf(stderr, "[sched_copy] %s: ASYNC submitted\n", input->name);
                    }
                    if (dbg) {
                        synchronize_backend(split_backend);
                        unsigned char sb[16] = {0}, db[16] = {0};
                        ggml_backend_tensor_get(input,     sb, 0, 16);
                        ggml_backend_tensor_get(input_cpy, db, 0, 16);
                        fprintf(stderr, "[sched_copy] %s SRC:", input->name);
                        for (int i = 0; i < 16; ++i) fprintf(stderr, " %02x", sb[i]);
                        fprintf(stderr, "\n[sched_copy] %s DST:", input->name);
                        for (int i = 0; i < 16; ++i) fprintf(stderr, " %02x", db[i]);
                        fprintf(stderr, "\n");
                    }
                }
            }
            if constexpr (collect_split_stats) {
                const uint64_t copy_elapsed = wp_sched_time_ns() - copy_start;
                split_stats.ns_copy_total += copy_elapsed;
                if (copy_pinned_d2h) {
                    ++split_stats.n_copy_pinned_d2h;
                    split_stats.ns_copy_pinned_d2h += copy_elapsed;
                }
                if (copy_pageable_d2h) {
                    ++split_stats.n_copy_pageable_d2h;
                    split_stats.ns_copy_pageable_d2h += copy_elapsed;
                }
            }
            }
        }

        for (ggml_backend_t pending : pending_d2h_sync) {
            synchronize_compute_stream(pending, WP_STE_D2H_PENDING);
        }
        pending_d2h_sync.clear();

        // Complete deferred HIP multi-input stages after all split inputs are
        // queued and BEFORE eval_cb / graph_compute (WP ensure must see staged
        // activations). No-op when weak symbol is absent or batch is empty.
        if (ggml_backend_cuda_xdev_batch_flush) {
            const uint64_t tr_flush = trace ? wp_st_now() : 0;
            ggml_backend_cuda_xdev_batch_flush();
            if (trace) {
                trace_ev(WP_STE_XDEV_FLUSH, tr_flush, -1);
            }
        }
        if (trace) {
            tr_inputs = wp_st_now();
        }

        if (sched->callback_split) {
            sched->callback_split(ggml_backend_name(split_backend), &split->graph,
                                  split_id, sched->n_splits, true,
                                  sched->callback_split_user_data);
        }

        ggml_sched_span(GGML_SCHED_SPAN_LAUNCH_BEGIN, split_id, sched->n_splits, split_backend);
        if (!sched->callback_eval) {
            bool measure_graph_entry = false;
            uint64_t graph_entry_start;
            if constexpr (collect_split_stats) {
                measure_graph_entry = ggml_backend_dev_type(ggml_backend_get_device(split_backend)) != GGML_BACKEND_DEVICE_TYPE_CPU;
                if (measure_graph_entry) {
                    graph_entry_start = wp_sched_time_ns();
                }
            }
            enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);
            if constexpr (collect_split_stats) {
                if (measure_graph_entry) {
                    ++split_stats.n_graph_entries;
                    split_stats.ns_graph_entry_total += wp_sched_time_ns() - graph_entry_start;
                }
            }
            if (ec != GGML_STATUS_SUCCESS) {
                return ec;
            }
        } else {
            // similar to ggml_backend_compare_graph_backend
            for (int j0 = 0; j0 < split->graph.n_nodes; j0++) {
                struct ggml_tensor * t = split->graph.nodes[j0];

                // check if the user needs data from this node
                bool need = sched->callback_eval(t, true, sched->callback_eval_user_data);

                int j1 = j0;

                // determine the range [j0, j1] of nodes that can be computed together
                while (!need && j1 < split->graph.n_nodes - 1) {
                    t = split->graph.nodes[++j1];
                    need = sched->callback_eval(t, true, sched->callback_eval_user_data);
                }

                struct ggml_cgraph gv = ggml_graph_view(&split->graph, j0, j1 + 1);

                enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &gv);
                if (ec != GGML_STATUS_SUCCESS) {
                    return ec;
                }

                // TODO: pass backend to the callback, then the user can decide if they want to synchronize
                synchronize_backend(split_backend);

                if (need && !sched->callback_eval(t, false, sched->callback_eval_user_data)) {
                    break;
                }

                j0 = j1;
            }
        }

        ggml_sched_span(GGML_SCHED_SPAN_LAUNCHED, split_id, sched->n_splits, split_backend);
        if (trace) {
            tr_launch = wp_st_now();
        }

        if (sched->callback_split) {
            sched->callback_split(ggml_backend_name(split_backend), &split->graph,
                                  split_id, sched->n_splits, false,
                                  sched->callback_split_user_data);
        }

        // record the event of this split
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_record(sched->events[split_backend_id][sched->cur_copy], split_backend);
        }

        // GGML_SCHED_CPU_SPLIT_EVENT_SYNC: completion event of a GPU split and the tensors it computes
        if (split_event_sync && ggml_backend_dev_type(ggml_backend_get_device(split_backend)) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            ggml_backend_event_t & done_ev = sched->split_done_events[split_id];
            if (done_ev == NULL) {
                done_ev = ggml_backend_event_new(split_backend->device);
            }
            if (done_ev != NULL) {
                ggml_backend_event_record(done_ev, split_backend);
                for (int j = 0; j < split->graph.n_nodes; j++) {
                    split_producer[split->graph.nodes[j]] = split_id;
                }
            }
        }

        if (trace) {
            wp_st_split_rec(st, split, sched->n_splits, split_backend, tr_top_sync,
                            tr_begin, tr_sync, tr_inputs, tr_launch);
        }

        prev_backend_id = split_backend_id;
    }

    if constexpr (collect_split_stats) {
        wp_sched_split_stats_add(split_stats);
    }

    if (trace && (st.graph_seq % 16) == 0) {
        wp_st_flush();
    }

    return GGML_STATUS_SUCCESS;
}


template<bool collect_split_stats>
static enum ggml_status ggml_backend_sched_compute_splits_pair_impl(
        ggml_backend_sched_t sched_a, ggml_backend_sched_t sched_b) {
    if (sched_a->n_splits != sched_b->n_splits || sched_a->n_backends != sched_b->n_backends) {
        enum ggml_status status = ggml_backend_sched_compute_splits_impl<collect_split_stats>(sched_a);
        if (status != GGML_STATUS_SUCCESS) {
            return status;
        }
        return ggml_backend_sched_compute_splits_impl<collect_split_stats>(sched_b);
    }

    ggml_backend_sched_compute_runner<collect_split_stats> runner_a(sched_a);
    ggml_backend_sched_compute_runner<collect_split_stats> runner_b(sched_b);
    for (int split_id = 0; split_id < sched_a->n_splits; ++split_id) {
        if (runner_a.prepare(split_id) != GGML_STATUS_SUCCESS ||
            runner_b.prepare(split_id) != GGML_STATUS_SUCCESS) {
            return GGML_STATUS_FAILED;
        }
        const enum ggml_status status = runner_a.compute_pair(runner_b, split_id);
        if (status != GGML_STATUS_SUCCESS) {
            return status;
        }
    }
    runner_a.finish();
    runner_b.finish();
    return GGML_STATUS_SUCCESS;
}

static enum ggml_status ggml_backend_sched_compute_splits(ggml_backend_sched_t sched) {
    const ggml_host_phase_scope phase(GGML_HOST_PHASE_COMPUTE);
    return wp_sched_split_stats_enabled()
        ? ggml_backend_sched_compute_splits_impl<true>(sched)
        : ggml_backend_sched_compute_splits_impl<false>(sched);
}

ggml_backend_sched_t ggml_backend_sched_new(
        ggml_backend_t * backends,
        ggml_backend_buffer_type_t * bufts,
        int n_backends,
        size_t graph_size,
        bool parallel,
        bool op_offload) {
    GGML_ASSERT(n_backends > 0);
    GGML_ASSERT(n_backends <= GGML_SCHED_MAX_BACKENDS);
    GGML_ASSERT(ggml_backend_dev_type(ggml_backend_get_device(backends[n_backends - 1])) == GGML_BACKEND_DEVICE_TYPE_CPU);

    struct ggml_backend_sched * sched = (ggml_backend_sched *) calloc(1, sizeof(struct ggml_backend_sched));

    const char * GGML_SCHED_DEBUG = getenv("GGML_SCHED_DEBUG");
    sched->debug = GGML_SCHED_DEBUG ? atoi(GGML_SCHED_DEBUG) : 0;

    sched->debug_realloc = 0;
#ifdef GGML_SCHED_NO_REALLOC
    sched->debug_realloc = 1;
#endif
    const char * GGML_SCHED_DEBUG_REALLOC = getenv("GGML_SCHED_DEBUG_REALLOC");
    sched->debug_realloc = GGML_SCHED_DEBUG_REALLOC ? atoi(GGML_SCHED_DEBUG_REALLOC) : sched->debug_realloc;

    sched->n_backends = n_backends;
    sched->n_copies = parallel ? GGML_SCHED_MAX_COPIES : 1;

    // initialize hash table
    // FIXME: needs to be size*2 to account for leafs (do it in graph_split instead)
    sched->hash_set    = ggml_hash_set_new(graph_size);
    sched->hv_tensor_backend_ids   = (int *) malloc(sched->hash_set.size * sizeof(sched->hv_tensor_backend_ids[0]));
    sched->hv_tensor_copies        = (ggml_tensor **) malloc(sched->hash_set.size * sched->n_backends * sched->n_copies * sizeof(struct ggml_tensor *));
    sched->hv_tensor_requires_copy = (bool *) malloc(sched->hash_set.size * sizeof(sched->hv_tensor_requires_copy[0]));

    const size_t ggml_sched_max_splits = graph_size; // at most there is one split for each node in the graph
    const size_t nodes_size = graph_size + ggml_sched_max_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2;
    sched->node_backend_ids = (int *) calloc(nodes_size, sizeof(sched->node_backend_ids[0]));
    sched->leaf_backend_ids = (int *) calloc(nodes_size, sizeof(sched->leaf_backend_ids[0]));
    sched->prev_node_backend_ids = (int *) calloc(nodes_size, sizeof(sched->prev_node_backend_ids[0]));
    sched->prev_leaf_backend_ids = (int *) calloc(nodes_size, sizeof(sched->prev_leaf_backend_ids[0]));

    sched->graph_size      = 0;
    sched->prev_graph_size = 0;

    sched->context_buffer_size = ggml_sched_max_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2*sizeof(struct ggml_tensor) + ggml_graph_overhead_custom(graph_size, false);
    sched->context_buffer = (char *) malloc(sched->context_buffer_size);

    const int initial_splits_capacity = 16;
    sched->splits = (ggml_backend_sched_split *) calloc(initial_splits_capacity, sizeof(sched->splits[0]));
    sched->splits_capacity = initial_splits_capacity;

    sched->graph_inputs_capacity = GGML_SCHED_MAX_SPLIT_INPUTS;
    sched->graph_inputs = (struct ggml_tensor **) calloc(sched->graph_inputs_capacity, sizeof(struct ggml_tensor *));

    for (int b = 0; b < n_backends; b++) {
        sched->backends[b] = backends[b];
        sched->bufts[b] = bufts ? bufts[b] : ggml_backend_get_default_buffer_type(backends[b]);
        GGML_ASSERT(ggml_backend_supports_buft(backends[b], sched->bufts[b]));

        struct ggml_backend_dev_props props;
        ggml_backend_dev_get_props(ggml_backend_get_device(backends[b]), &props);
        sched->fast_async_host_input[b] = props.caps.fast_async_host_input && backends[b]->iface.set_tensor_async != NULL && !ggml_backend_is_meta(backends[b]);

        if (sched->n_copies > 1) {
            for (int c = 0; c < sched->n_copies; c++) {
                sched->events[b][c] = ggml_backend_event_new(backends[b]->device);
            }
        }
    }

    sched->galloc = ggml_gallocr_new_n(sched->bufts, n_backends);
    sched->op_offload = op_offload;

    ggml_backend_sched_reset(sched);

    return sched;
}

void ggml_backend_sched_free(ggml_backend_sched_t sched) {
    if (sched == NULL) {
        return;
    }
    for (int b = 0; b < sched->n_backends; b++) {
        for (int c = 0; c < sched->n_copies; c++) {
            ggml_backend_event_free(sched->events[b][c]);
        }
        ggml_backend_event_free(sched->prefetch_events[b]);
    }
    for (int i = 0; i < sched->split_done_events_cap; i++) {
        ggml_backend_event_free(sched->split_done_events[i]);
    }
    free(sched->split_done_events);
    for (int c = 0; c < GGML_SCHED_MAX_COPIES; c++) {
        if (sched->input_staging[c] != NULL) {
            ggml_backend_buffer_free(sched->input_staging[c]);
        }
    }
    for (int b = 0; b < GGML_SCHED_MAX_BACKENDS; b++) {
        if (sched->wp_h2d_arena[b] != NULL) {
            ggml_backend_buffer_free(sched->wp_h2d_arena[b]);
        }
    }
    free(sched->seg_bounds);
    ggml_gallocr_free(sched->galloc);
    ggml_free(sched->ctx);
    ggml_hash_set_free(&sched->hash_set);
    for (int i = 0; i < sched->splits_capacity; i++) {
        free(sched->splits[i].inputs);
    }
    free(sched->splits);
    free(sched->graph_inputs);
    free(sched->hv_tensor_backend_ids);
    free(sched->hv_tensor_copies);
    free(sched->hv_tensor_requires_copy);
    free(sched->node_backend_ids);
    free(sched->leaf_backend_ids);
    free(sched->prev_node_backend_ids);
    free(sched->prev_leaf_backend_ids);
    free(sched->context_buffer);
    free(sched->graph.nodes);
    free(sched->graph.leafs);
    free(sched);
}

void ggml_backend_sched_reset(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    // reset state for the next run
    if (!sched->is_reset) {
        ggml_hash_set_reset(&sched->hash_set);
        memset(sched->hv_tensor_backend_ids,  -1, sched->hash_set.size * sizeof(sched->hv_tensor_backend_ids[0]));
        memset(sched->hv_tensor_copies,        0, sched->hash_set.size * sched->n_backends * sched->n_copies * sizeof(struct ggml_tensor *));
        memset(sched->hv_tensor_requires_copy, 0, sched->hash_set.size * sizeof(sched->hv_tensor_requires_copy[0]));
        sched->is_reset = true;
    }
    sched->is_alloc = false;
}

void ggml_backend_sched_reserve_size(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph, size_t * sizes) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= measure_graph->n_nodes + measure_graph->n_leafs);
    GGML_ASSERT(sizes);

    ggml_backend_sched_reset(sched);

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    ggml_gallocr_reserve_n_size(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids, sizes);
}

bool ggml_backend_sched_reserve(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= measure_graph->n_nodes + measure_graph->n_leafs);

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
        return false;
    }

    ggml_backend_sched_reset(sched);

    return true;
}

bool ggml_backend_sched_alloc_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= graph->n_nodes + graph->n_leafs);
    GGML_ASSERT(!sched->is_alloc);

    sched->cur_copy = sched->next_copy;
    sched->next_copy = (sched->next_copy + 1) % sched->n_copies;

    {
        const ggml_host_phase_scope phase(GGML_HOST_PHASE_SPLIT);
        ggml_backend_sched_split_graph(sched, graph);
    }

    const ggml_host_phase_scope phase(GGML_HOST_PHASE_ALLOC);
    if (!ggml_backend_sched_alloc_splits(sched)) {
        return false;
    }

    sched->is_alloc = true;

    return true;
}

enum ggml_status ggml_backend_sched_graph_compute(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    enum ggml_status err = ggml_backend_sched_graph_compute_async(sched, graph);
    ggml_backend_sched_synchronize(sched);
    return err;
}

enum ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    if (!sched->is_reset && !sched->is_alloc) {
        ggml_backend_sched_reset(sched);
    }

    if (!sched->is_alloc) {
        if (!ggml_backend_sched_alloc_graph(sched, graph)) {
            return GGML_STATUS_ALLOC_FAILED;
        }
    }

    return ggml_backend_sched_compute_splits(sched);
}

enum ggml_status ggml_backend_sched_graph_compute_async_pair(
        ggml_backend_sched_t sched_a, struct ggml_cgraph * graph_a,
        ggml_backend_sched_t sched_b, struct ggml_cgraph * graph_b) {
    GGML_ASSERT(sched_a);
    GGML_ASSERT(sched_b);
    GGML_ASSERT(sched_a != sched_b);

    auto prepare = [](ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
        if (!sched->is_reset && !sched->is_alloc) {
            ggml_backend_sched_reset(sched);
        }
        if (!sched->is_alloc && !ggml_backend_sched_alloc_graph(sched, graph)) {
            return GGML_STATUS_ALLOC_FAILED;
        }
        return GGML_STATUS_SUCCESS;
    };

    enum ggml_status status = prepare(sched_a, graph_a);
    if (status != GGML_STATUS_SUCCESS) {
        return status;
    }
    status = prepare(sched_b, graph_b);
    if (status != GGML_STATUS_SUCCESS) {
        return status;
    }

    return wp_sched_split_stats_enabled()
        ? ggml_backend_sched_compute_splits_pair_impl<true>(sched_a, sched_b)
        : ggml_backend_sched_compute_splits_pair_impl<false>(sched_a, sched_b);
}

// Index of the ONE split that runs on an overlap-enabled meta backend, or -1.
//
// The stepped (rolling) entry points below drive a single split's subgraphs one
// AllReduce boundary at a time.  They used to require sched->n_splits == 1,
// which is not what a real llama.cpp graph looks like: a fully offloaded
// Qwen3.8-27B under -sm tensor reserves TWO splits (the meta split plus a small
// non-meta one), so the "supported" test returned false on every ubatch and the
// rolling driver silently took its degenerate fallback.  The paired entry point
// never had this problem -- ggml_backend_sched_compute_splits_pair_impl walks
// all splits and only pairs the ones that are meta-on-meta.  Match that: locate
// the meta split, run the splits before/after it normally, and step only it.
//
// More than one meta split cannot be stepped (there is a single next_subgraph
// cursor per graph slot), so that case still reports unsupported.
static int ggml_backend_sched_meta_overlap_split(ggml_backend_sched_t sched) {
    if (sched == nullptr || !sched->is_alloc || sched->n_splits < 1 ||
            sched->callback_eval != nullptr || sched->callback_split != nullptr) {
        return -1;
    }

    int i_split_meta = -1;
    for (int i = 0; i < sched->n_splits; i++) {
        ggml_backend_t backend = sched->backends[sched->splits[i].backend_id];
        if (!ggml_backend_is_meta(backend) || !ggml_backend_meta_overlap_enabled(backend)) {
            continue;
        }
        if (i_split_meta >= 0) {
            return -1;
        }
        i_split_meta = i;
    }
    return i_split_meta;
}

bool ggml_backend_sched_graph_compute_async_meta_supported(ggml_backend_sched_t sched) {
    return ggml_backend_sched_meta_overlap_split(sched) >= 0;
}

int ggml_backend_sched_graph_compute_async_meta_split(ggml_backend_sched_t sched) {
    return ggml_backend_sched_meta_overlap_split(sched);
}

enum ggml_status ggml_backend_sched_graph_compute_async_meta_begin(
        ggml_backend_sched_t sched, struct ggml_cgraph * graph, size_t i_slot, size_t * n_steps) {
    GGML_ASSERT(sched);
    GGML_ASSERT(graph);
    GGML_ASSERT(n_steps);

    static const bool tp_phase = getenv("WP_TP_PHASE") != nullptr;
    const int64_t t0 = tp_phase ? ggml_time_us() : 0;
    if (!sched->is_reset && !sched->is_alloc) {
        ggml_backend_sched_reset(sched);
    }
    if (!sched->is_alloc && !ggml_backend_sched_alloc_graph(sched, graph)) {
        return GGML_STATUS_ALLOC_FAILED;
    }
    const int64_t t1 = tp_phase ? ggml_time_us() : 0;
    const int i_split_meta = ggml_backend_sched_meta_overlap_split(sched);
    if (i_split_meta < 0) {
        return GGML_STATUS_FAILED;
    }

    // Splits ahead of the meta split are ordinary work (they feed it); run them
    // exactly as ggml_backend_sched_compute_splits would, on one runner so the
    // backend-switch bookkeeping matches the sequential path.
    ggml_backend_sched_compute_runner<false> runner(sched);
    for (int split_id = 0; split_id < i_split_meta; split_id++) {
        ggml_status status = runner.prepare(split_id);
        if (status != GGML_STATUS_SUCCESS) {
            return status;
        }
        status = runner.compute_one(split_id);
        if (status != GGML_STATUS_SUCCESS) {
            return status;
        }
    }
    const int64_t t2 = tp_phase ? ggml_time_us() : 0;

    const ggml_status status = runner.prepare(i_split_meta);
    if (status != GGML_STATUS_SUCCESS) {
        return status;
    }
    const int64_t t3 = tp_phase ? ggml_time_us() : 0;

    ggml_backend_t backend = sched->backends[sched->splits[i_split_meta].backend_id];
    const ggml_status st = ggml_backend_meta_graph_compute_step_begin(backend, &sched->splits[i_split_meta].graph, i_slot, n_steps);
    if (tp_phase) {
        const int bid = sched->splits[i_split_meta].backend_id;
        fprintf(stderr, "TPPHASE sched_begin slot=%zu n_splits=%d i_split_meta=%d n_copies=%d cur_copy=%d event=%p n_inputs=%d alloc_us=%lld pre_splits_us=%lld prepare_meta_us=%lld step_begin_us=%lld\n",
                i_slot, sched->n_splits, i_split_meta, sched->n_copies, sched->cur_copy, (void *) sched->events[bid][sched->cur_copy],
                sched->splits[i_split_meta].n_inputs,
                (long long) (t1 - t0), (long long) (t2 - t1), (long long) (t3 - t2), (long long) (ggml_time_us() - t3));
    }
    return st;
}

enum ggml_status ggml_backend_sched_graph_compute_async_meta_step(
        ggml_backend_sched_t sched, size_t i_slot, int i_op, bool * pending, bool * finished) {
    GGML_ASSERT(pending);
    GGML_ASSERT(finished);

    const int i_split_meta = ggml_backend_sched_meta_overlap_split(sched);
    GGML_ASSERT(i_split_meta >= 0);

    const int backend_id = sched->splits[i_split_meta].backend_id;
    ggml_backend_t backend = sched->backends[backend_id];
    const ggml_status status = ggml_backend_meta_graph_compute_step(backend, i_slot, i_op, pending, finished);
    if (status != GGML_STATUS_SUCCESS) {
        return status;
    }
    if (!*finished) {
        return GGML_STATUS_SUCCESS;
    }

    if (sched->events[backend_id][sched->cur_copy] != nullptr) {
        ggml_backend_event_record(sched->events[backend_id][sched->cur_copy], backend);
    }

    // The meta split is complete (its last subgraph carries no AllReduce, and
    // the caller ends the previous one before this step), so any splits that
    // consume its output can now run.  This happens on the same call that
    // reports "finished", i.e. immediately before the driver extracts this
    // sub-batch's outputs -- the same position the paired path runs them in.
    if (i_split_meta + 1 < sched->n_splits) {
        ggml_backend_sched_compute_runner<false> runner(sched);
        runner.prev_backend_id = backend_id;
        for (int split_id = i_split_meta + 1; split_id < sched->n_splits; split_id++) {
            ggml_status split_status = runner.prepare(split_id);
            if (split_status != GGML_STATUS_SUCCESS) {
                return split_status;
            }
            split_status = runner.compute_one(split_id);
            if (split_status != GGML_STATUS_SUCCESS) {
                return split_status;
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

enum ggml_status ggml_backend_sched_graph_compute_async_meta_end(
        ggml_backend_sched_t sched, size_t i_slot, int i_op) {
    const int i_split_meta = ggml_backend_sched_meta_overlap_split(sched);
    GGML_ASSERT(i_split_meta >= 0);
    ggml_backend_t backend = sched->backends[sched->splits[i_split_meta].backend_id];
    return ggml_backend_meta_graph_compute_step_end(backend, i_slot, i_op);
}

// ---- Segmented execution (shard tensor-parallel rolling overlap) -------------------------------
//
// A graph whose GGML_OP_TP_ALLREDUCE nodes all sit in ONE split (the shard TP model: each rank is an
// ordinary single-device model, so the whole graph is one GPU split) is computed in segments. Segment
// k covers the split's nodes (previous AR, AR_k]; the last segment also carries any tail after the
// final AR. Each segment is a node range of the split graph computed with ggml_graph_view on the split
// backend, so the stream order is exactly the node order. Segment steps for two schedulers (A and B)
// can be interleaved by the caller: a deferred AR launched by A's segment k is finished (host wait for
// the peer) only after B's segment k has been enqueued. The deferred slot is passed to the CUDA backend
// before each segment via ggml_backend_cuda_tp_ar_set_deferred(slot); the finish is
// ggml_backend_cuda_tp_ar_finish(slot). Both hooks come from the backend registry; without them the
// segmented path is unsupported and _setup() returns -1.

typedef void (*ggml_backend_tp_ar_set_deferred_fn)(int slot);
typedef void (*ggml_backend_tp_ar_finish_fn)(int slot);

static int ggml_backend_sched_tp_segment_split(ggml_backend_sched_t sched) {
    if (sched == nullptr || !sched->is_alloc || sched->n_splits < 1 ||
            sched->callback_eval != nullptr || sched->callback_split != nullptr) {
        return -1;
    }
    int i_split = -1;
    for (int i = 0; i < sched->n_splits; i++) {
        const struct ggml_cgraph * g = &sched->splits[i].graph;
        bool has_ar = false;
        for (int j = 0; j < g->n_nodes && !has_ar; j++) {
            has_ar = g->nodes[j]->op == GGML_OP_TP_ALLREDUCE;
        }
        if (!has_ar) {
            continue;
        }
        if (i_split >= 0) {
            return -1; // AR nodes in more than one split: not segmentable
        }
        i_split = i;
    }
    return i_split;
}

int ggml_backend_sched_graph_compute_async_segments_setup(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    sched->seg_n = 0;
    sched->seg_next = 0;
    sched->seg_pending = false;
    sched->seg_post_done = false;

    const int i_split = ggml_backend_sched_tp_segment_split(sched);
    if (i_split < 0) {
        return -1;
    }
    ggml_backend_t backend = sched->backends[sched->splits[i_split].backend_id];
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) {
        return -1;
    }
    void * set_deferred = ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_tp_ar_set_deferred");
    void * finish       = ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_tp_ar_finish");
    if (set_deferred == nullptr || finish == nullptr) {
        return -1;
    }

    const struct ggml_cgraph * g = &sched->splits[i_split].graph;
    if (sched->seg_bounds_capacity < g->n_nodes + 1) {
        const int cap = g->n_nodes + 1;
        int * bounds = (int *) realloc(sched->seg_bounds, cap * sizeof(int));
        if (bounds == nullptr) {
            return -1;
        }
        sched->seg_bounds = bounds;
        sched->seg_bounds_capacity = cap;
    }

    int n = 0;
    for (int j = 0; j < g->n_nodes; j++) {
        if (g->nodes[j]->op == GGML_OP_TP_ALLREDUCE) {
            sched->seg_bounds[n++] = j + 1;
        }
    }
    if (n == 0) {
        return -1;
    }
    if (sched->seg_bounds[n - 1] < g->n_nodes) {
        sched->seg_bounds[n++] = g->n_nodes; // tail after the last AR: its own segment, no AR
    }

    sched->seg_split = i_split;
    sched->seg_n = n;
    sched->seg_tp_set_deferred = set_deferred;
    sched->seg_tp_finish = finish;
    return n;
}

enum ggml_status ggml_backend_sched_graph_compute_async_segments_begin(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    GGML_ASSERT(sched->seg_n > 0 && "ggml_backend_sched_graph_compute_async_segments_setup() first");

    // Splits ahead of the AR split are ordinary work (they feed it).
    ggml_backend_sched_compute_runner<false> runner(sched);
    for (int split_id = 0; split_id < sched->seg_split; split_id++) {
        ggml_status status = runner.prepare(split_id);
        if (status != GGML_STATUS_SUCCESS) {
            return status;
        }
        status = runner.compute_one(split_id);
        if (status != GGML_STATUS_SUCCESS) {
            return status;
        }
    }
    // Copies this split's inputs; the segments are computed later, one by one.
    const ggml_status status = runner.prepare(sched->seg_split);
    if (status != GGML_STATUS_SUCCESS) {
        return status;
    }
    sched->seg_next = 0;
    sched->seg_pending = false;
    sched->seg_post_done = false;
    return GGML_STATUS_SUCCESS;
}

enum ggml_status ggml_backend_sched_graph_compute_async_segments_step(
        ggml_backend_sched_t sched, size_t i_slot, bool * finished) {
    GGML_ASSERT(sched);
    GGML_ASSERT(finished);
    GGML_ASSERT(sched->seg_next < sched->seg_n);

    struct ggml_backend_sched_split * split = &sched->splits[sched->seg_split];
    ggml_backend_t backend = sched->backends[split->backend_id];

    const int i0 = sched->seg_next == 0 ? 0 : sched->seg_bounds[sched->seg_next - 1];
    const int i1 = sched->seg_bounds[sched->seg_next];
    GGML_ASSERT(i1 > i0);

    ((ggml_backend_tp_ar_set_deferred_fn) sched->seg_tp_set_deferred)((int) i_slot);
    struct ggml_cgraph gv = ggml_graph_view(&split->graph, i0, i1);
    const enum ggml_status status = ggml_backend_graph_compute_async(backend, &gv);
    if (status != GGML_STATUS_SUCCESS) {
        return status;
    }

    sched->seg_pending = split->graph.nodes[i1 - 1]->op == GGML_OP_TP_ALLREDUCE;
    sched->seg_next++;
    *finished = sched->seg_next == sched->seg_n;
    return GGML_STATUS_SUCCESS;
}

enum ggml_status ggml_backend_sched_graph_compute_async_segments_end(ggml_backend_sched_t sched, size_t i_slot) {
    GGML_ASSERT(sched);
    GGML_ASSERT(sched->seg_n > 0);

    // Finish the AR launched by this slot's last segment (the peer rank's partial sum must be in).
    if (sched->seg_pending) {
        ((ggml_backend_tp_ar_finish_fn) sched->seg_tp_finish)((int) i_slot);
        sched->seg_pending = false;
    }

    // Once every segment is enqueued and the AR is finished, the splits that consume the AR split's
    // output can run, in the same order as the normal path.
    if (sched->seg_next == sched->seg_n && !sched->seg_post_done) {
        sched->seg_post_done = true;
        const int i_split = sched->seg_split;
        const int backend_id = sched->splits[i_split].backend_id;
        if (sched->events[backend_id][sched->cur_copy] != nullptr) {
            ggml_backend_event_record(sched->events[backend_id][sched->cur_copy], sched->backends[backend_id]);
        }
        if (i_split + 1 < sched->n_splits) {
            ggml_backend_sched_compute_runner<false> runner(sched);
            runner.prev_backend_id = backend_id;
            for (int split_id = i_split + 1; split_id < sched->n_splits; split_id++) {
                ggml_status status = runner.prepare(split_id);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
                status = runner.compute_one(split_id);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

void ggml_backend_sched_graph_compute_async_segments_defer_off(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    if (sched->seg_tp_set_deferred != nullptr) {
        ((ggml_backend_tp_ar_set_deferred_fn) sched->seg_tp_set_deferred)(-1);
    }
}

void ggml_backend_sched_synchronize(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    const ggml_host_phase_scope phase(GGML_HOST_PHASE_SYNC);
    for (int i = 0; i < sched->n_backends; i++) {
        ggml_sched_span(GGML_SCHED_SPAN_SYNC_BEGIN, -1, sched->n_splits, sched->backends[i]);
        ggml_backend_synchronize(sched->backends[i]);
        ggml_sched_span(GGML_SCHED_SPAN_SYNC_END, -1, sched->n_splits, sched->backends[i]);
    }
    if (!sched->is_alloc) {
        // if the graph is not already allocated, always use copy 0 after a synchronization
        // this ensures that during generation the same copy is used every time,
        // which avoids changes in the graph that could cause CUDA or other graphs to be disabled
        sched->next_copy = 0;
    }
}

void ggml_backend_sched_set_eval_callback(ggml_backend_sched_t sched, ggml_backend_sched_eval_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_eval = callback;
    sched->callback_eval_user_data = user_data;
}

void ggml_backend_sched_set_split_callback(ggml_backend_sched_t sched, ggml_backend_sched_split_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_split = callback;
    sched->callback_split_user_data = user_data;
}

void ggml_backend_sched_set_copy_callback(ggml_backend_sched_t sched, ggml_backend_sched_copy_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_copy = callback;
    sched->callback_copy_user_data = user_data;
}

void ggml_backend_sched_set_realloc_callback(ggml_backend_sched_t sched, ggml_backend_sched_realloc_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_realloc = callback;
    sched->callback_realloc_user_data = user_data;
}

int ggml_backend_sched_get_n_splits(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_splits;
}

int ggml_backend_sched_get_n_copies(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_copies;
}

int ggml_backend_sched_get_n_backends(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_backends;
}

ggml_backend_t ggml_backend_sched_get_backend(ggml_backend_sched_t sched, int i) {
    GGML_ASSERT(sched);
    GGML_ASSERT(i >= 0 && i < sched->n_backends);
    return sched->backends[i];
}

ggml_backend_buffer_type_t ggml_backend_sched_get_buffer_type(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return sched->bufts[backend_index];
}

size_t ggml_backend_sched_get_buffer_size(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return ggml_gallocr_get_buffer_size(sched->galloc, backend_index);
}

void ggml_backend_sched_set_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);
    tensor_backend_id(node) = backend_index;
    SET_CAUSE(node, "usr");
    sched->is_reset = false;
}

ggml_backend_t ggml_backend_sched_get_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node) {
    GGML_ASSERT(sched);
    int backend_index = tensor_backend_id(node);
    if (backend_index == -1) {
        return NULL;
    }
    return sched->backends[backend_index];
}

// utils

bool ggml_op_alloc_size_may_expand(enum ggml_op op) {
    switch (op) {
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_CUMSUM:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_FP8_QUANT_ROT: // ggml-cuda pads a per-row output to 16 rows for its TILED layout
        case GGML_OP_ARGMAX:
        case GGML_OP_CONV_2D:
            return true;
        default:
            return false;
    }
}

enum ggml_status ggml_backend_view_init(struct ggml_tensor * tensor) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->view_src != NULL);
    GGML_ASSERT(tensor->view_src->buffer != NULL);
    GGML_ASSERT(tensor->view_src->data != NULL);

    tensor->buffer = tensor->view_src->buffer;
    tensor->data = (char *)tensor->view_src->data + tensor->view_offs;
    return ggml_backend_buffer_init_tensor(tensor->buffer, tensor);
}

enum ggml_status ggml_backend_tensor_alloc(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, void * addr) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->data == NULL);
    GGML_ASSERT(tensor->view_src == NULL);
    GGML_ASSERT(addr >= ggml_backend_buffer_get_base(buffer));
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer) ||
        (char *) addr + ggml_backend_buffer_get_alloc_size(buffer, tensor) <=
        (char *) ggml_backend_buffer_get_base(buffer) + ggml_backend_buffer_get_size(buffer));

    tensor->buffer = buffer;
    tensor->data = addr;
    return ggml_backend_buffer_init_tensor(buffer, tensor);
}

static struct ggml_tensor * graph_copy_dup_tensor(struct ggml_hash_set hash_set, struct ggml_tensor ** node_copies,
    struct ggml_context * ctx_allocated, struct ggml_context * ctx_unallocated, struct ggml_tensor * src) {

    GGML_ASSERT(src != NULL);
    GGML_ASSERT(src->data && "graph must be allocated");

    size_t id = ggml_hash_insert(&hash_set, src);
    if (id == GGML_HASHSET_ALREADY_EXISTS) {
        return node_copies[ggml_hash_find(&hash_set, src)];
    }

    struct ggml_tensor * dst = ggml_dup_tensor_layout(src->data && !src->view_src ? ctx_allocated : ctx_unallocated, src);
    if (src->view_src != NULL) {
        dst->view_src = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, src->view_src);
        dst->view_offs = src->view_offs;
    }
    dst->op = src->op;
    dst->flags = src->flags;
    memcpy(dst->op_params, src->op_params, sizeof(dst->op_params));
    ggml_set_name(dst, src->name);

    // copy src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        dst->src[i] = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, s);
    }

    node_copies[id] = dst;
    return dst;
}

static void graph_copy_init_tensor(struct ggml_hash_set * hash_set, struct ggml_tensor ** node_copies, bool * node_init, struct ggml_tensor * src) {
    size_t id = ggml_hash_find(hash_set, src);
    if (node_init[id]) {
        return;
    }
    node_init[id] = true;

    struct ggml_tensor * dst = node_copies[id];
    if (dst->view_src != NULL) {
        graph_copy_init_tensor(hash_set, node_copies, node_init, src->view_src);
        enum ggml_status status = ggml_backend_view_init(dst);
        GGML_ASSERT(status == GGML_STATUS_SUCCESS);
    }
    else {
        ggml_backend_tensor_copy(src, dst);
    }

    // init src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        graph_copy_init_tensor(hash_set, node_copies, node_init, s);
    }
}

struct ggml_backend_graph_copy ggml_backend_graph_copy(ggml_backend_t backend, struct ggml_cgraph * graph) {
    GGML_ASSERT(graph);
    struct ggml_hash_set hash_set = ggml_hash_set_new(graph->visited_hash_set.size);
    struct ggml_tensor ** node_copies = (ggml_tensor **) calloc(hash_set.size, sizeof(node_copies[0])); // NOLINT
    bool * node_init = (bool *) calloc(hash_set.size, sizeof(node_init[0]));

    struct ggml_init_params params = {
        /* .mem_size   = */ ggml_tensor_overhead()*hash_set.size + ggml_graph_overhead_custom(graph->size, false),
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ true
    };

    struct ggml_context * ctx_allocated = ggml_init(params);
    struct ggml_context * ctx_unallocated = ggml_init(params);

    if (ctx_allocated == NULL || ctx_unallocated == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate context for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    // dup nodes
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, node);
    }

    // allocate nodes
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx_allocated, backend);
    if (buffer == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    //printf("copy buffer size: %zu MB\n", ggml_backend_buffer_get_size(buffer) / 1024 / 1024);

    // copy data and init views
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_init_tensor(&hash_set, node_copies, node_init, node);
    }

    // build graph copy
    struct ggml_cgraph * graph_copy = ggml_new_graph_custom(ctx_allocated, graph->size, false);
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct ggml_tensor * node_copy = node_copies[ggml_hash_find(&hash_set, node)];
        graph_copy->nodes[i] = node_copy;
    }
    graph_copy->n_nodes = graph->n_nodes;

    ggml_hash_set_free(&hash_set);
    free(node_copies);
    free(node_init);

    return {
        /* .buffer           = */ buffer,
        /* .ctx_allocated    = */ ctx_allocated,
        /* .ctx_unallocated  = */ ctx_unallocated,
        /* .graph            = */ graph_copy,
    };
}

void ggml_backend_graph_copy_free(struct ggml_backend_graph_copy copy) {
    ggml_backend_buffer_free(copy.buffer);
    ggml_free(copy.ctx_allocated);
    ggml_free(copy.ctx_unallocated);
}

bool ggml_backend_compare_graph_backend(ggml_backend_t backend1, ggml_backend_t backend2, struct ggml_cgraph * graph, ggml_backend_eval_callback callback, void * user_data, struct ggml_tensor const * const * test_nodes, size_t num_test_nodes) {
    struct ggml_backend_graph_copy copy = ggml_backend_graph_copy(backend2, graph);
    if (copy.buffer == NULL) {
        return false;
    }

    struct ggml_cgraph * g1 = graph;
    struct ggml_cgraph * g2 = copy.graph;

    assert(g1->n_nodes == g2->n_nodes);

    if (num_test_nodes != 0) {
        GGML_ASSERT(test_nodes);
        // Compute the whole graph and only test the output for specific tensors
        ggml_backend_graph_compute(backend1, g1);
        ggml_backend_graph_compute(backend2, g2);

        bool verified = false;
        for (int i = 0; i < g1->n_nodes; i++) {
            for (size_t j = 0; j < num_test_nodes; ++j) {
                if (g1->nodes[i] == test_nodes[j]) {
                    callback(i, g1->nodes[i], g2->nodes[i], user_data);
                    verified = true;
                }
            }
        }
        GGML_ASSERT(verified);
    } else {
        for (int i = 0; i < g1->n_nodes; i++) {
            struct ggml_tensor * t1 = g1->nodes[i];
            struct ggml_tensor * t2 = g2->nodes[i];

            assert(t1->op == t2->op && ggml_are_same_layout(t1, t2));

            struct ggml_cgraph g1v = ggml_graph_view(g1, i, i + 1);
            struct ggml_cgraph g2v = ggml_graph_view(g2, i, i + 1);

            ggml_backend_graph_compute(backend1, &g1v);
            ggml_backend_graph_compute(backend2, &g2v);

            if (ggml_is_view_op(t1->op)) {
                continue;
            }

            // compare results, calculate rms etc
            if (!callback(i, t1, t2, user_data)) {
                break;
            }
        }
    }
    ggml_backend_graph_copy_free(copy);

    return true;
}

// CPU backend - buffer

static void * ggml_backend_cpu_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    uintptr_t data = (uintptr_t)buffer->context;

    // align the buffer
    if (data % TENSOR_ALIGNMENT != 0) {
        data = GGML_PAD(data, TENSOR_ALIGNMENT);
    }

    return (void *)data;
}

static void ggml_backend_cpu_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_aligned_free(buffer->context, buffer->size);
}

static void ggml_backend_cpu_buffer_memset_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memset((char *)tensor->data + offset, value, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy((char *)tensor->data + offset, data, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy(data, (const char *)tensor->data + offset, size);

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cpu_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(src);
    if (ggml_backend_buffer_is_host(src->buffer)) {
        memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    memset(buffer->context, value, buffer->size);
}

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_i = {
    /* .free_buffer     = */ ggml_backend_cpu_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_from_ptr_i = {
    /* .free_buffer     = */ NULL, // ptr is not owned by the buffer, so it does not need to be freed
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

// CPU backend buffer type

// this buffer type is defined here to make it available to all backends

static const char * ggml_backend_cpu_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t ggml_backend_cpu_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * data = ggml_aligned_malloc(size);

    if (data == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer of size %zu\n", __func__, size);
        return NULL;
    }

    return ggml_backend_buffer_init(buft, ggml_backend_cpu_buffer_i, data, size);
}

static size_t ggml_backend_cpu_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return TENSOR_ALIGNMENT;

    GGML_UNUSED(buft);
}

static bool ggml_backend_cpu_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return true;

    GGML_UNUSED(buft);
}

ggml_backend_buffer_type_t ggml_backend_cpu_buffer_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name            = */ ggml_backend_cpu_buffer_type_get_name,
            /* .alloc_buffer        = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size      = */ NULL, // defaults to ggml_nbytes
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

static const char * ggml_backend_cpu_buffer_from_ptr_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU_Mapped";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_t ggml_backend_cpu_buffer_from_ptr_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name            = */ ggml_backend_cpu_buffer_from_ptr_type_get_name,
            /* .alloc_buffer        = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size      = */ NULL, // defaults to ggml_nbytes
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

ggml_backend_buffer_t ggml_backend_cpu_buffer_from_ptr(void * ptr, size_t size) {
    GGML_ASSERT((uintptr_t)ptr % TENSOR_ALIGNMENT == 0 && "buffer pointer must be aligned");
    return ggml_backend_buffer_init(ggml_backend_cpu_buffer_from_ptr_type(), ggml_backend_cpu_buffer_from_ptr_i, ptr, size);
}
