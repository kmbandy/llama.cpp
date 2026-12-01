#pragma once

// CUDA graph capture and concurrent stream state, only needed by ggml-cuda.cu and fusion.cu

#include "common.cuh"

#include <algorithm>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef USE_CUDA_GRAPH
// cudaGraphExecUpdate keeps stale kernel cluster dims (cuBLAS sm90), re-instantiate when they change
// TODO: add a test, fails on H100 (driver 590.48.01, CUDA runtime 12.9.79, cuBLAS 12.9.1.4) for F16 MUL_MAT with
//       ne01 1200 <-> 1040 (k=768, n=1024) between graph updates, see https://github.com/ggml-org/llama.cpp/pull/31284
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
#define USE_CUDA_GRAPH_CLUSTER_CHECK
#endif

#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
// cluster dims of a clustered kernel node
struct ggml_cuda_graph_cluster {
    size_t   node;
    uint32_t x, y, z;

    bool operator==(const ggml_cuda_graph_cluster & other) const {
        return node == other.node && x == other.x && y == other.y && z == other.z;
    }
};
#endif

struct ggml_cuda_graph_instance {
    cudaGraphExec_t handle = nullptr;
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
    std::vector<ggml_cuda_graph_cluster> clusters;
#endif

    operator cudaGraphExec_t() const { return handle; }
};
#endif // USE_CUDA_GRAPH

#ifdef USE_CUDA_GRAPH
// vram-budget: per-device HIP-graph-exec accounting lives in
// ggml_cuda_wp_graph_counters (ggml-cuda.cu), which is not visible from this
// header. These accessors keep the counters in one place while letting
// ggml_cuda_graph's destructor and ggml_backend_cuda_context::cuda_graph()/
// ggml_cuda_graph_retire() update them. Defined in ggml-cuda.cu.
void ggml_cuda_graph_wp_live_inc(int device);
void ggml_cuda_graph_wp_live_dec(int device);
void ggml_cuda_graph_wp_exec_bytes_sub(int device, size_t bytes);
#endif // USE_CUDA_GRAPH

struct ggml_cuda_graph {
#ifdef USE_CUDA_GRAPH
    ~ggml_cuda_graph() {
        // MAD-XXX (2026-09-11): by the time this destructor runs, any
        // outstanding replay of `instances` must already be complete -- see
        // last_launch_event below and ggml_backend_cuda_context::
        // ggml_cuda_graph_retire()/drain_retired(), which are the only paths
        // that erase()/destroy a cache entry. This destructor itself performs
        // NO synchronization; it is only safe to run here because the caller
        // already guaranteed the event fired (or synced).
        // vram-budget: return this exec's tracked share of the per-device
        // budget before touching the runtime. exec_bytes is zeroed by the
        // HIP recapture destroy site (ggml-cuda.cu) after it already
        // subtracted, so this is a no-op there (no double subtraction).
        if (exec_bytes != 0) {
            ggml_cuda_graph_wp_exec_bytes_sub(device, exec_bytes);
            exec_bytes = 0;
        }
        if (!instances.empty()) {
            for (ggml_cuda_graph_instance & instance : instances) {
                // vram-budget: does the runtime return the exec's device memory on destroy?
                size_t fb = 0, fa = 0, tot = 0; int dev = -1;
                (void) cudaGetDevice(&dev);
                (void) cudaMemGetInfo(&fb, &tot);
                CUDA_CHECK(cudaGraphExecDestroy(instance.handle));
                (void) cudaMemGetInfo(&fa, &tot);
                if (ggml_cuda_wp_vram_log_enabled()) {
                    fprintf(stderr, "wp vram-budget: graph_exec_destroy freed %.1f MiB on device %d (free after %.1f MiB)\n",
                            (fa > fb ? fa - fb : 0) / 1048576.0, dev, fa / 1048576.0);
                }
            }
        } else {
            // vram-budget: entry retired with no exec -- nothing to return here
            if (ggml_cuda_wp_vram_log_enabled()) {
                int dev = -1;
                (void) cudaGetDevice(&dev);
                fprintf(stderr, "wp vram-budget: graph_dtor no-instance on device %d (graph=%s)\n", dev, graph != nullptr ? "yes" : "null");
            }
        }
        if (graph != nullptr) {
            CUDA_CHECK(cudaGraphDestroy(graph));
        }
        if (last_launch_event != nullptr) {
            CUDA_CHECK(cudaEventDestroy(last_launch_event));
        }
    }
    // the ggml graph is captured as a series of CUDA graphs, so the GPU can run one chunk while the next is enqueued.
    // fork: in single-exec mode (GGML_CUDA_GRAPH_CHUNK_SIZE=0, the HIP default) there is exactly one instance
    std::vector<ggml_cuda_graph_instance> instances;
    // fork: the captured cudaGraph_t, kept next to its exec in single-exec mode only (HIP's GraphExec is not
    // independent of the Graph it was instantiated from). nullptr in chunked mode (upstream destroys it after instantiate).
    cudaGraph_t graph = nullptr;
    // Recorded on `cuda_ctx->stream()` immediately after every cudaGraphLaunch
    // of an instance (ggml-cuda.cu). Lets an evictor tell "safe to destroy now"
    // from "a replay may still be running on the device" without a host sync
    // on the common (query-only) path. nullptr until the first launch.
    cudaEvent_t last_launch_event = nullptr;
    // vram-budget: device this graph belongs to (set once, at cache insert,
    // by ggml_backend_cuda_context::cuda_graph()) and the measured
    // hipGraphInstantiate delta for its exec (set at the instantiate site in
    // ggml-cuda.cu). Together these let the destructor return this graph's
    // share of ggml_cuda_wp_graph_counters::exec_bytes_live without needing
    // cudaGetDevice() (unreliable once the graph outlives its capture site,
    // e.g. in the retired list) or a device parameter threaded through.
    int device = -1;
    size_t exec_bytes = 0;
    size_t num_nodes = 0;
    std::vector<cudaGraphNode_t> nodes;
    std::vector<int> node_types;
    bool addr_patchable = false;
    bool disable_due_to_gpu_arch = false;
    bool warmup_complete = false;
    enum capture_reason : uint8_t {
        CAPTURE_NEWKEY,
        CAPTURE_TTL,
        CAPTURE_LRU,
        CAPTURE_TOPO,
        CAPTURE_ADDR_STRICT,
        CAPTURE_ADDR_PATCH,
        CAPTURE_OTHER,
    } capture_reason = CAPTURE_NEWKEY;
    uint64_t uid = 0;
    int64_t last_used_time = 0;
    struct node_properties {
        ggml_tensor node;
        void *   node_src_data_ptrs[GGML_MAX_SRC];
        int64_t  node_src_ne[GGML_MAX_SRC][GGML_MAX_DIMS];
        size_t   node_src_nb[GGML_MAX_SRC][GGML_MAX_DIMS];
    };
    std::vector<node_properties> node_props;

    // wp hip-graphs churn: A/B/A flip detection (always-on, no budget cost).
    // last_recap_data0 is the data pointer of the first differing node at the
    // most recent recapture; recap_prev2_data0 is that same value from two
    // recaptures back. If the NEW pointer at this recapture equals
    // recap_prev2_data0, the address flipped back to a value seen two
    // recaptures ago (A->B->A), which is what a caller-side ping-pong buffer
    // swap looks like. recap_flips is the per-entry count of that; see
    // ggml_cuda_wp_graph_counters::recap_flip (ggml-cuda.cu) for the
    // per-device aggregate.
    const void * last_recap_data0 = nullptr;
    const void * recap_prev2_data0 = nullptr;
    uint32_t     recap_flips = 0;

    bool is_enabled() const {
        static const bool disable_cuda_graphs_due_to_env = (getenv("GGML_CUDA_DISABLE_GRAPHS") != nullptr);
        return !(disable_due_to_gpu_arch || disable_cuda_graphs_due_to_env || ggml_cuda_pool_debug_enabled());
    }
#endif
};

struct ggml_cuda_concurrent_event {
    std::vector<cudaEvent_t> join_events;
    cudaEvent_t              fork_event = nullptr;

    int                                          n_streams = 0;
    std::unordered_map<const ggml_tensor *, int> stream_mapping;

    // Original order of nodes in this concurrent region (before interleaving)
    // Used to restore grouping for fusion within streams
    std::vector<const ggml_tensor *> original_order;

    const ggml_tensor * join_node;

    ggml_cuda_concurrent_event() = default;

    ggml_cuda_concurrent_event(const ggml_cuda_concurrent_event &) = delete;
    ggml_cuda_concurrent_event & operator=(const ggml_cuda_concurrent_event &) = delete;

    explicit ggml_cuda_concurrent_event(int n_streams) : n_streams(n_streams) {
        join_events.resize(n_streams);

        for (size_t i = 0; i < join_events.size(); ++i) {
            CUDA_CHECK(cudaEventCreateWithFlags(&join_events[i], cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventCreateWithFlags(&fork_event, cudaEventDisableTiming));
    }

    ggml_cuda_concurrent_event(ggml_cuda_concurrent_event && other) noexcept
    : join_events(std::move(other.join_events))
    , fork_event(other.fork_event)
    , n_streams(other.n_streams)
    , stream_mapping(std::move(other.stream_mapping))
    , original_order(std::move(other.original_order))
    , join_node(other.join_node) {
        other.fork_event = nullptr;
    }

    // 1. check if any branches write to overlapping memory ranges (except the join node)
    // 2. check whether all srcs are either within the branch or outside the nodes covered by ggml_cuda_concurrent_event
    // we assume all nodes have the same buffer
    bool is_valid() const {
        std::vector<std::vector<std::pair<int64_t, int64_t>>> write_ranges;
        write_ranges.resize(n_streams);

        // get join_node's memory range to exclude from overlap checking.
        // multiple nodes can use join_node's buffer; we synchronize on the join node.
        const ggml_tensor * join_t     = join_node->view_src ? join_node->view_src : join_node;
        const int64_t       join_start = (int64_t) join_t->data;
        const int64_t       join_end   = join_start + ggml_nbytes(join_t);

        for (const auto & [tensor, stream] : stream_mapping) {
            const ggml_tensor * t = tensor->view_src ? tensor->view_src : tensor;
            const int64_t       t_start = (int64_t) t->data;
            const int64_t       t_end   = t_start + ggml_nbytes(t);

            // skip tensors that overlap with join_node's buffer.
            if ((t_start <= join_start && join_start < t_end) || (join_start <= t_start && t_start < join_end)) {
                continue;
            }

            // concurrent streams begin from 1
            write_ranges[stream - 1].emplace_back(t_start, t_end);
        }

        for (int i = 0; i < n_streams; ++i) {
            // sorts first by start then by end of write range
            std::sort(write_ranges[i].begin(), write_ranges[i].end());
        }

        bool writes_overlap = false;
        bool dependent_srcs = false;
        for (const auto & [tensor, stream] : stream_mapping) {
            const ggml_tensor * t = tensor->view_src ? tensor->view_src : tensor;
            const int64_t       t_start = (int64_t) t->data;
            const int64_t       t_end   = t_start + ggml_nbytes(t);

            // skip tensors that overlap with join_node's buffer
            if ((t_start <= join_start && join_start < t_end) || (join_start <= t_start && t_start < join_end)) {
                continue;
            }

            // check if this buffer's write data overlaps with another stream's
            std::pair<int64_t, int64_t> data_range = std::make_pair(t_start, t_end);
            for (int i = 0; i < n_streams; ++i) {
                if (i == stream - 1) {
                    continue;
                }
                auto it = std::lower_bound(write_ranges[i].begin(), write_ranges[i].end(), data_range);

                if (it != write_ranges[i].end()) {
                    const std::pair<int64_t, int64_t> & other = *it;

                    // std::lower_bound returns the first element where other >= data_range (lexicographically).
                    // This guarantees other.first >= data_range.first.
                    // Therefore, overlap occurs iff other.first < data_range.second
                    // (i.e., the other range starts before this range ends).
                    if (other.first < data_range.second) {
                        GGML_LOG_DEBUG("Writes overlap for %s", tensor->name);
                        writes_overlap = true;
                        break;
                    }
                }
            }

            //check if all srcs are either in branch or don't have a branch
            for (int i = 0; i < GGML_MAX_SRC; ++i) {
                if (!tensor->src[i]) {
                    continue;
                }

                auto it = stream_mapping.find(tensor->src[i]);

                if (it == stream_mapping.end()) {
                    continue;
                }

                if (it->second != stream) {
                    dependent_srcs = true;
                    break;
                }
            }

            if (dependent_srcs || writes_overlap) {
                break;
            }
        }

        return !writes_overlap && !dependent_srcs;
    }

    ~ggml_cuda_concurrent_event() {
        if (fork_event != nullptr) {
            CUDA_CHECK(cudaEventDestroy(fork_event));
        }
        for (cudaEvent_t e : join_events) {
            if (e != nullptr) {
                CUDA_CHECK(cudaEventDestroy(e));
            }
        }
    }
};

struct ggml_cuda_stream_context {
    std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> concurrent_events;

    void reset() {
        concurrent_events.clear();
    }
};
